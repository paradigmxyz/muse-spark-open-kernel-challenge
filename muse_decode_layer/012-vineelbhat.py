# okc: problem=muse_decode_layer
"""Bundled from layer_v31.py and its kernels. C++ comments and the code the default settings never compile or run are stripped (harness/bundle_min.py)."""
import math
import os
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import re
import concurrent.futures
import sys
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNorm
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
import types
ktrace = types.SimpleNamespace(SRC=r"""
#define KT_START() do {} while (0)
#define KT_WAITED(slot) do {} while (0)
#define KT_END(slot) do {} while (0)

""", CPP=r"""""")
edge = types.SimpleNamespace(SRC=r"""
#define EDK(k, i) do {} while (0)
#define EDKC(k, i) do {} while (0)
#define EDK0(k) do {} while (0)
#define ED(i) EDK(0, i)
#define ED0() EDK0(0)
#define EDC(i) EDKC(0, i)

""", CPP=r"""""")
_H0 = r"""__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }"""
_H1 = r"""__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }"""
_H2 = r"""__device__ __forceinline__ void mbar_arrive(uint32_t a) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}"""
_H3 = r"""template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }"""
_H4 = r"""__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory");
}"""
_H5 = r"""__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }"""
_H6 = r"""__device__ __forceinline__ void mbar_wait(uint32_t a, int parity) {
	asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
							 :: "r"(a), "r"(parity) : "memory");
}"""
_H7 = r"""__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
							 :: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}"""
_H8 = r"""__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
	return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}"""
_H9 = r"""__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }"""
_H10 = r"""__device__ __forceinline__ void mbar_wait(uint32_t a, int parity) {
	asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}"""
_H11 = r"""static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
	static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
	if (!fn) {
		cudaDriverEntryPointQueryResult q;
		cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), cudaEnableDefault, &q);
	}
	return fn;
}"""
_H12 = r"""__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}"""
_H13 = r"""__device__ __forceinline__ void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }"""
_H14 = r"""template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, int cluster,
											 Args... args) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = grid;
	cfg.blockDim = block;
	cfg.dynamicSmemBytes = smem;
	cfg.stream = st;
	cudaLaunchAttribute attr[2];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	int n = 1;
	cfg.attrs = attr;
	cfg.numAttrs = n;
	cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}"""
_H15 = r"""__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n)); }"""
_H16 = r"""__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
							 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}"""
_H17 = r"""__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}"""
_H18 = r"""__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }"""
_H19 = r"""__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }"""
_H20 = r"""template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = grid;
	cfg.blockDim = block;
	cfg.dynamicSmemBytes = smem;
	cfg.stream = st;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 1;
	cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}"""
_H21 = r"""__device__ __forceinline__ uint32_t half_hi(uint32_t v) {
	uint32_t r;
	asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};}" : "=r"(r) : "r"(v));
	return r;
}"""
_H22 = r"""__device__ __forceinline__ uint32_t half_lo(uint32_t v) {
	uint32_t r;
	asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};}" : "=r"(r) : "r"(v));
	return r;
}"""
_H23 = r"""__device__ __forceinline__ void plan_header_store(int* plan, const PlanHdr& h, int lane) {
	plan[lane] = h.cnt;
	plan[NE + lane] = h.off;
	plan[ORD + lane] = h.ord;
	plan[2 * NE + 1 + lane] = h.i1;
	plan[3 * NE + 2 + lane] = h.i2;
	if (lane == 31) {
		plan[2 * NE] = h.n0;
		plan[3 * NE + 1] = h.n1;
		plan[4 * NE + 2] = h.n2;
		plan[TICKET_HDR] = 0;
	}
	if (lane == 0) plan[KSF] = h.ksf;
}"""
_H24 = r"""__device__ __forceinline__ int wg_pos(int col) {
	const int r = col & 63, i = 2 * (r >> 4) + (r & 1), j = (r >> 2) & 3, h = (r >> 1) & 1;
	return (col & ~63) + 16 * j + 8 * h + i;
}"""
_H25 = r"""__device__ __forceinline__ uint32_t imad_lo(uint32_t a, uint32_t b, uint32_t c) {
	uint32_t r;
	asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
	return r;
}"""
_H26 = r"""__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
																				 uint32_t b0, uint32_t b1) {
	asm volatile(
			"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}"""
_H27 = r"""__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
	uint32_t r;
	asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
	return r;
}"""
_H28 = r"""__device__ __forceinline__ uint32_t word_of(const uint4& v, int j) {
	return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}"""
_H29 = r"""__device__ __forceinline__ void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
							 :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}"""
_H30 = r"""struct InScatter {
	const __nv_bfloat16* p;
	size_t pstride;
	const float* w2p;
	const int *ids, *rank, *local_start;
	const float* weights;
	int* fill;
	int *route_token, *token_route;
	float* route_w;
	int nparts, rstride, T, tokg, ipg1, ipg2, pick_wr, tail_e;
	int early;
};"""

# ---- attn.py as okc_attn
okc_attn_FUSED1_MIN_BATCH = 16
okc_attn_CUDA_SRC_T = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

KTRACE_SRC
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, int cluster,
Args... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = block;
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
int n = 1;
if (cluster > 1) {
attr[1].id = cudaLaunchAttributeClusterDimension;
attr[1].val.clusterDim.x = cluster;
attr[1].val.clusterDim.y = 1;
attr[1].val.clusterDim.z = 1;
n = 2;
}
cfg.attrs = attr;
cfg.numAttrs = n;
cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

constexpr int HQ = 16, HKV = 2, HD = 64, GROUP = 8, KT = 64;

struct SplitRange { int b, j, k0, k1, seq, mark, n; bool ok; int b2, j2, k12, seq2, mark2, n2; bool two; };
#define A1_BR 8
template <int L>
__device__ __forceinline__ SplitRange split_range_big(const int* __restrict__ seq_lens, int window, int split_keys,
int nsplit) {
SplitRange r;
r.ok = true;
r.two = false;
const int B = gridDim.y, lane = threadIdx.x & 31;
const int c = blockIdx.y * gridDim.x + blockIdx.x;
int sq[A1_BR], n[A1_BR], q1[A1_BR], z1[A1_BR];
int S = 0, Z = 0;
#pragma unroll
for (int i = 0; i < A1_BR; i++) {
if (32 * i >= B) break;
const int b = lane + 32 * i;
sq[i] = b < B ? seq_lens[b] : 0;
n[i] = b < B ? sq[i] + L - (window ? max(0, sq[i] - window + 1) : 0) : 0;
int x = n[i], z = n[i] > 0;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int vx = __shfl_up_sync(0xffffffffu, x, o), vz = __shfl_up_sync(0xffffffffu, z, o);
if (lane >= o) {
x += vx;
z += vz;
}
}
q1[i] = S + x;
z1[i] = Z + z;
S += __shfl_sync(0xffffffffu, x, 31);
Z += __shfl_sync(0xffffffffu, z, 31);
}
const long long cp = max(0, -split_keys - Z);
int f_prev = 0, b = -1, sb = 0, nb = 0, seq = 0, pe = 0;
#pragma unroll
for (int i = 0; i < A1_BR; i++) {
if (32 * i >= B) break;
const int f1 = (int)(cp * q1[i] / max(S, 1));
int f0 = __shfl_up_sync(0xffffffffu, f1, 1);
if (lane == 0) f0 = f_prev;
f_prev = __shfl_sync(0xffffffffu, f1, 31);
const int has = n[i] > 0, st = z1[i] - has + f0, s = min(nsplit, has + f1 - f0);
const unsigned m = __ballot_sync(0xffffffffu, has && c >= st && c < st + s);
if (b < 0 && m) {
const int l = __ffs(m) - 1;
b = l + 32 * i;
sb = __shfl_sync(0xffffffffu, s, l);
nb = __shfl_sync(0xffffffffu, n[i], l);
seq = __shfl_sync(0xffffffffu, sq[i], l);
pe = __shfl_sync(0xffffffffu, st, l);
}
}
if (b < 0) {
r.ok = false;
return r;
}
const int lo = window ? max(0, seq - window + 1) : 0;
const int ks = ((nb + sb - 1) / sb + KT - 1) / KT * KT;
r.b = b;
r.j = c - pe;
r.seq = seq;
r.k0 = lo + r.j * ks;
r.k1 = min(seq + L, r.k0 + ks);
r.mark = r.j == sb - 1 ? sb : nsplit;
r.n = sb;
return r;
}
template <int L, int BAL, bool FL = false>
__device__ __forceinline__ SplitRange split_range(const int* __restrict__ seq_lens, int window, int split_keys,
int nsplit) {
SplitRange r;
r.ok = true;
r.two = false;
if constexpr (!BAL) {
const int sk = split_keys & ~(1 << 30);
r.b = blockIdx.y;
r.j = blockIdx.x;
r.seq = seq_lens[r.b];
const int lo = window ? max(0, r.seq - window + 1) : 0;
r.k0 = lo + r.j * sk;
r.k1 = (split_keys >> 30) & 1 && r.j == nsplit - 1 ? r.seq + L : min(r.seq + L, r.k0 + sk);
r.mark = nsplit;
r.n = nsplit;
return r;
}
if constexpr (BAL == 2) return split_range_big<L>(seq_lens, window, split_keys, nsplit);
const int B = gridDim.y, lane = threadIdx.x & 31;
const int c = blockIdx.y * gridDim.x + blockIdx.x;
const int sq = lane < B ? seq_lens[lane] : 0;
const int n = lane < B ? sq + L - (window ? max(0, sq - window + 1) : 0) : 0;
if (FL && L == 1 && window == 0 && ((-split_keys >> 29) & 1)) {
const int C = -split_keys & 0xFFFF, D = (-split_keys >> 16) & 0xFF;
const int t = (n + KT - 1) / KT;
int Pt = t;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int v = __shfl_up_sync(0xffffffffu, Pt, o);
if (lane >= o) Pt += v;
}
const int P0 = Pt - t, T = __shfl_sync(0xffffffffu, Pt, 31);
const int Tc = T + D * (__popc(__ballot_sync(0xffffffffu, t > 0)) - 1), V0 = P0 + D * lane;
auto cta = [&](int x) { return (int)(((long long)(x + 1) * C + Tc - 1) / Tc) - 1; };
const int clo = cta(V0), ns = cta(V0 + t - 1) - clo + 1;
if (__all_sync(0xffffffffu, t == 0 || (t * C >= Tc && ns <= nsplit))) {
auto tile_at = [&](int x) {
const int bx = 31 - __clz(__ballot_sync(0xffffffffu, t > 0 && V0 <= x));
return __shfl_sync(0xffffffffu, P0, bx) + min(__shfl_sync(0xffffffffu, t, bx), x - __shfl_sync(0xffffffffu, V0, bx));
};
const int U0 = tile_at((int)((long long)c * Tc / C)), U1 = tile_at((int)((long long)(c + 1) * Tc / C));
const int b = 31 - __clz(__ballot_sync(0xffffffffu, t > 0 && P0 <= U0));
const int Pb = __shfl_sync(0xffffffffu, P0, b), tb = __shfl_sync(0xffffffffu, t, b);
const int cl = __shfl_sync(0xffffffffu, clo, b), nsb = __shfl_sync(0xffffffffu, ns, b);
r.ok = U0 < U1;
r.b = b;
r.seq = __shfl_sync(0xffffffffu, sq, b);
r.j = c - cl;
r.k0 = (U0 - Pb) * KT;
r.k1 = min(__shfl_sync(0xffffffffu, n, b), (min(U1, Pb + tb) - Pb) * KT);
r.n = nsb;
r.mark = r.j == nsb - 1 ? nsb : nsplit;
if (U1 > Pb + tb) {
const int b2 = min(b + 1, 31), ns2 = __shfl_sync(0xffffffffu, ns, b2);
r.two = true;
r.b2 = b2;
r.seq2 = __shfl_sync(0xffffffffu, sq, b2);
r.j2 = c - __shfl_sync(0xffffffffu, clo, b2);
r.k12 = min(__shfl_sync(0xffffffffu, n, b2), (U1 - __shfl_sync(0xffffffffu, P0, b2)) * KT);
r.mark2 = r.j2 == ns2 - 1 ? ns2 : nsplit;
r.n2 = ns2;
}
return r;
}
split_keys = -C;
}
int S = n;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) S += __shfl_xor_sync(0xffffffffu, S, o);
const long long cp = -split_keys, num = cp * n;
const int fl = (int)(num / S), rem = (int)(num % S);
int R = fl;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) R += __shfl_xor_sync(0xffffffffu, R, o);
R = (int)cp - R;
int rank = 0;
for (int j = 0; j < 32; j++) {
const int rj = __shfl_sync(0xffffffffu, rem, j);
rank += j < B && (rj > rem || (rj == rem && j < lane));
}
const int s = n > 0 ? min(nsplit, max(1, fl + (rank < R ? 1 : 0))) : 0;
int P = s;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int v = __shfl_up_sync(0xffffffffu, P, o);
if (lane >= o) P += v;
}
const int Pe = P - s;
const unsigned m = __ballot_sync(0xffffffffu, s > 0 && c >= Pe && c < P);
if (!m) {
r.ok = false;
return r;
}
const int b = __ffs(m) - 1;
const int sb = __shfl_sync(0xffffffffu, s, b), nb = __shfl_sync(0xffffffffu, n, b);
r.b = b;
r.j = c - __shfl_sync(0xffffffffu, Pe, b);
r.seq = __shfl_sync(0xffffffffu, sq, b);
const int lo = window ? max(0, r.seq - window + 1) : 0;
const int ks = ((nb + sb - 1) / sb + KT - 1) / KT * KT;
r.k0 = lo + r.j * ks;
r.k1 = min(r.seq + L, r.k0 + ks);
r.mark = r.j == sb - 1 ? sb : nsplit;
r.n = sb;
return r;
}
template <int L>
__device__ __forceinline__ void bal_row(const int* __restrict__ seq_lens, int window, int split_keys, int nsplit, int* row) {
const int B = gridDim.y, lane = threadIdx.x & 31;
const int sq = lane < B ? seq_lens[lane] : 0;
const int lo = window ? max(0, sq - window + 1) : 0;
const int n = lane < B ? sq + L - lo : 0;
int S = n;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) S += __shfl_xor_sync(0xffffffffu, S, o);
const long long cp = -split_keys, num = cp * n;
const int fl = (int)(num / S), rem = (int)(num % S);
int R = fl;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) R += __shfl_xor_sync(0xffffffffu, R, o);
R = (int)cp - R;
int rank = 0;
for (int j = 0; j < 32; j++) {
const int rj = __shfl_sync(0xffffffffu, rem, j);
rank += j < B && (rj > rem || (rj == rem && j < lane));
}
const int s = n > 0 ? min(nsplit, max(1, fl + (rank < R ? 1 : 0))) : 0;
int P = s;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int v = __shfl_up_sync(0xffffffffu, P, o);
if (lane >= o) P += v;
}
row[0] = P - s;
row[1] = s;
row[2] = s > 0 ? ((n + s - 1) / s + KT - 1) / KT * KT : 0;
row[3] = lo;
row[4] = sq;
}
constexpr int QKV = (2 * HQ + 2 * HKV) * HD;

__device__ __forceinline__ uint8_t to_e4m3(float v) {
return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

#define L2PF_THREADS 4
struct PrefetchList { const char* p[3]; unsigned long long n[3]; unsigned long long total; };

__global__ void __launch_bounds__(32) l2pf_kernel(PrefetchList pf) {
PDL_TRIGGER();
constexpr unsigned long long PIECE = 65536;
const unsigned long long n = gridDim.x * blockDim.x;
for (unsigned long long off = ((unsigned long long)threadIdx.x * gridDim.x + blockIdx.x) * PIECE; off < pf.total;
off += n * PIECE) {
unsigned long long o = off;
int r = 0;
while (r < 2 && o >= pf.n[r]) o -= pf.n[r++];
const unsigned long long left = pf.n[r] - o;
const uint32_t len = (uint32_t)(left < PIECE ? left : PIECE) & ~15u;
if (len) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(pf.p[r] + o), "r"(len) : "memory");
}
}

#define VST(k) do {} while (0)
#define VST_SM() do {} while (0)
#define VPT(k) do {} while (0)
#define CBR(slot) do {} while (0)
#define BT(k, slot) do {} while (0)
#define BT_SM(k, slot) do {} while (0)
#define FQC(slot, dep) do {} while (0)
constexpr int PREP_FT_NP = 16;
template <int N>
__device__ __forceinline__ unsigned long long* prep_ft_smem() {
__shared__ __align__(128) unsigned long long b[N * 128 + 1];
return b;
}
template <bool PARTS, bool G4, bool FT = false>
__device__ __forceinline__ void prep_body(const void* __restrict__ qkv_in, int nparts, size_t pstride,
__nv_bfloat16* __restrict__ qkv16, const int64_t* __restrict__ pos,
const int64_t* __restrict__ cache_loc, const float* __restrict__ inv_freq,
const float* __restrict__ k_scale, const float* __restrict__ v_scale,
uint8_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
int rope, PrefetchList pf, int* __restrict__ sig, int sig_target,
int* __restrict__ rst, int nrst) {
const int t = blockIdx.x, c = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
PDL_TRIGGER();
KT_START();
BT(0, 0);
VPT(0);
unsigned long long* fts = nullptr;
float ft_sn = 0.f, ft_cs = 1.f, ft_sc = 1.f;
int64_t ft_loc = 0;
if constexpr (FT) {
fts = prep_ft_smem<PREP_FT_NP>();
if (threadIdx.x == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
:: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(fts + PREP_FT_NP * 128))) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (c < 5 && rope && !(c == 4 && warp >= 2)) sincosf((float)pos[t] * inv_freq[lane], &ft_sn, &ft_cs);
if (c == 4) {
ft_loc = cache_loc[t];
ft_sc = 1.f / (warp >= 2 ? *v_scale : *k_scale);
}
__syncthreads();
}
if (sig) {
if (threadIdx.x == 0) {
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(sig) : "memory");
if (v >= sig_target) break;
__nanosleep(64);
}
}
__syncthreads();
} else {
PDL_WAIT();
}
KT_WAITED(0);
BT(0, 1);
VPT(1);
if (rst != nullptr && t == 0 && c == 0)
for (int i = threadIdx.x; i < nrst; i += blockDim.x) rst[i] = -1;
if constexpr (G4) {
if (c == 5) {
const float* in = reinterpret_cast<const float*>(qkv_in) + (size_t)t * QKV + 1280 + warp * 64 + 2 * lane;
float2 u[4][4];
#pragma unroll
for (int q = 0; q < 4; q++)
#pragma unroll
for (int p = 0; p < 4; p++) u[q][p] = __ldcg(reinterpret_cast<const float2*>(in + q * 256 + p * pstride));
#pragma unroll
for (int q = 0; q < 4; q++) {
float2 v = make_float2(0.f, 0.f);
#pragma unroll
for (int p = 0; p < 4; p++) {
v.x += u[q][p].x;
v.y += u[q][p].y;
}
*reinterpret_cast<__nv_bfloat162*>(qkv16 + (size_t)t * QKV + 1280 + q * 256 + warp * 64 + 2 * lane) =
__floats2bfloat162_rn(v.x, v.y);
}
return;
}
}
const int col = c < 4 ? c * 256 + warp * 64 : c == 4 ? HQ * HD + warp * 64 : 1280 + (c - 5) * 256 + warp * 64;
float x0, x1;
if constexpr (PARTS) {
float* in = const_cast<float*>(reinterpret_cast<const float*>(qkv_in)) + (size_t)t * QKV + col + 2 * lane;
const int np = nparts < 0 ? -nparts : nparts;
float2 v = make_float2(0.f, 0.f);
#define PREP_BATCH 8
if constexpr (FT) {
const uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(fts + PREP_FT_NP * 128));
if (threadIdx.x == 0) {
const float* row = reinterpret_cast<const float*>(qkv_in) + (size_t)t * QKV + (col - warp * 64);
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(np * 1024) : "memory");
for (int p = 0; p < np; p++)
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];"
:: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(fts + p * 128))), "l"(row + p * pstride),
"r"(mb) : "memory");
}
asm volatile("{\n.reg .pred p;\nPFTW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra PFTW_%=;\n}\n"
:: "r"(mb) : "memory");
for (int p = 0; p < np; p++) {
const float2 u = reinterpret_cast<const float2*>(fts + p * 128)[threadIdx.x];
v.x += u.x;
v.y += u.y;
}
} else
for (int p0 = 0; p0 < np; p0 += PREP_BATCH) {
float2 u[PREP_BATCH];
#pragma unroll
for (int i = 0; i < PREP_BATCH; i++)
u[i] = p0 + i < np ? __ldcg(reinterpret_cast<const float2*>(in + (p0 + i) * pstride)) : make_float2(0.f, 0.f);
#pragma unroll
for (int i = 0; i < PREP_BATCH; i++) {
v.x += u[i].x;
v.y += u[i].y;
}
}
if (nparts < 0)
for (int p = 0; p < np; p++) *reinterpret_cast<float2*>(in + p * pstride) = make_float2(0.f, 0.f);
if (sig) {
__syncthreads();
if (threadIdx.x == 0 && atomicAdd(sig + 1, 1) == (int)(gridDim.x * gridDim.y) - 1) {
sig[0] = 0;
sig[1] = 0;
}
}
BT(0, 2);
VPT(2);
const __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
*reinterpret_cast<__nv_bfloat162*>(qkv16 + (size_t)t * QKV + col + 2 * lane) = h;
x0 = __bfloat162float(h.x);
x1 = __bfloat162float(h.y);
} else {
const __nv_bfloat162 h = reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(qkv_in) + (size_t)t * QKV + col)[lane];
x0 = __bfloat162float(h.x);
x1 = __bfloat162float(h.y);
}
if (c >= 5) return;
const bool is_v = c == 4 && warp >= 2;
if (!is_v) {
float ss = x0 * x0 + x1 * x1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float r = rsqrtf(ss / HD + 1e-5f);
x0 *= r;
x1 *= r;
if (rope) {
float sn = ft_sn, cs = ft_cs;
if constexpr (!FT) {
const float ang = (float)pos[t] * inv_freq[lane];
sincosf(ang, &sn, &cs);
}
const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
x0 = y0;
x1 = y1;
}
}
if (c < 4) {
const int h = c * 4 + warp;
const uint16_t pk = (uint16_t)to_e4m3(x0) | ((uint16_t)to_e4m3(x1) << 8);
reinterpret_cast<uint16_t*>(q8 + ((size_t)t * HQ + h) * HD)[lane] = pk;
} else {
const size_t dst = (size_t)(FT ? ft_loc : cache_loc[t]) * HKV * HD + (warp & 1) * HD;
const float sc = FT ? ft_sc : 1.f / (is_v ? *v_scale : *k_scale);
const uint16_t pk = (uint16_t)to_e4m3(x0 * sc) | ((uint16_t)to_e4m3(x1 * sc) << 8);
reinterpret_cast<uint16_t*>((is_v ? vc : kc) + dst)[lane] = pk;
}
BT(0, 3);
VPT(3);
KT_END(0);
}
template <bool PARTS>
__global__ void __launch_bounds__(128) prep_kernel(const void* __restrict__ qkv_in, int nparts, size_t pstride,
__nv_bfloat16* __restrict__ qkv16, const int64_t* __restrict__ pos,
const int64_t* __restrict__ cache_loc, const float* __restrict__ inv_freq,
const float* __restrict__ k_scale, const float* __restrict__ v_scale,
uint8_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
int rope, PrefetchList pf, int* __restrict__ sig, int sig_target,
int* __restrict__ rst = nullptr, int nrst = 0) {
prep_body<PARTS, false>(qkv_in, nparts, pstride, qkv16, pos, cache_loc, inv_freq, k_scale, v_scale, q8, kc, vc, rope, pf,
sig, sig_target, rst, nrst);
}
__global__ void __launch_bounds__(128, 12) prep_g4_kernel(const void* __restrict__ qkv_in, int nparts, size_t pstride,
__nv_bfloat16* __restrict__ qkv16, const int64_t* __restrict__ pos,
const int64_t* __restrict__ cache_loc, const float* __restrict__ inv_freq,
const float* __restrict__ k_scale, const float* __restrict__ v_scale,
uint8_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
int rope, PrefetchList pf, int* __restrict__ sig, int sig_target,
int* __restrict__ rst, int nrst) {
prep_body<true, true>(qkv_in, nparts, pstride, qkv16, pos, cache_loc, inv_freq, k_scale, v_scale, q8, kc, vc, rope, pf,
sig, sig_target, rst, nrst);
}
__global__ void __launch_bounds__(128) prep_ft_kernel(const void* __restrict__ qkv_in, int nparts, size_t pstride,
__nv_bfloat16* __restrict__ qkv16, const int64_t* __restrict__ pos,
const int64_t* __restrict__ cache_loc, const float* __restrict__ inv_freq,
const float* __restrict__ k_scale, const float* __restrict__ v_scale,
uint8_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
int rope, PrefetchList pf, int* __restrict__ sig, int sig_target,
int* __restrict__ rst, int nrst) {
prep_body<true, false, true>(qkv_in, nparts, pstride, qkv16, pos, cache_loc, inv_freq, k_scale, v_scale, q8, kc, vc, rope,
pf, sig, sig_target, rst, nrst);
}

__device__ __forceinline__ uint64_t wg_desc(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(1024 >> 4) << 16) | ((uint64_t)(128 >> 4) << 32);
}
__device__ __forceinline__ void wg_qk_ss(float* d, uint64_t adesc, uint64_t bdesc) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "l"(adesc), "l"(bdesc), "r"(1));
}
""" + _H5 + r"""
__device__ __forceinline__ void wg_commit_wait() {
	asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
	asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
}
__device__ __forceinline__ void keepf(float& v) { asm volatile("" : "+f"(v) :: "memory"); }
__device__ __forceinline__ void keepu(uint32_t& v) { asm volatile("" : "+r"(v) :: "memory"); }
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t addr) {
	return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint64_t wg_desc_sw64(uint32_t addr) {
	return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
	uint16_t lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void wg_pv72(float* d, float* l, const uint32_t* a, uint64_t desc) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
				"+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
__device__ __forceinline__ void mma_fp8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm volatile(
			"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void wg_qk8(float* d, uint64_t adesc, uint64_t bdesc, int accumulate) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(adesc), "l"(bdesc), "r"(accumulate));
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm volatile(
			"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
							 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ float ex2f(float x) {
	float y;
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
	__half2 h = __floats2half2_rn(a, b);
	return *reinterpret_cast<uint32_t*>(&h);
}
""" + _H0 + r"""
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp16_hint(uint32_t dst, const void* src, uint64_t pol) {
	asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol));
}
""" + _H1 + r"""
""" + _H3 + r"""
""" + _H4 + r"""
""" + _H2 + r"""
""" + _H6 + r"""
__device__ __forceinline__ void cp_mbar_arrive(uint32_t a) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory");
}

template <int L>
struct AttnSmem {
static constexpr int MT = L <= 2 ? 1 : L <= 4 ? 2 : 4;
static constexpr int KSUB = 4 / MT;
static constexpr int KW = KT / KSUB;
static constexpr int NW = 8;
#define A1_STAGES 4
#define A1_V16PAD 24
static constexpr int STAGES = L == 1 ? A1_STAGES : 4;
static constexpr int KROW = HKV * HD + 16;
static constexpr int KBYTES = KT * KROW;
static constexpr int V16ROW = HD + 8;
static constexpr int V16HEAD = KT * V16ROW + A1_V16PAD;
static constexpr int V16BYTES = HKV * V16HEAD * 2;
static constexpr int PENT = KT + 1;
static constexpr int PBYTES = ((PENT * 4 + 15) / 16) * 16;
static constexpr int PAHEAD = 2 * (STAGES - 1);
static constexpr int PRING = 2 * STAGES - 1;
static constexpr int QSM = STAGES * 2 * KBYTES + V16BYTES + PRING * PBYTES;
static constexpr int bytes = QSM + 1024;
};

template <int L>
__global__ void __launch_bounds__(256, 2) attend_kernel(
const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
const int* __restrict__ page_table, int max_pages, int pshift, const int* __restrict__ seq_lens, int window,
float scale_log2, int split_keys, float* __restrict__ o_part, float* __restrict__ ml_part, int nsplit) {
using SM = AttnSmem<L>;
const int pmask = (1 << pshift) - 1;
constexpr int MT = SM::MT, KSUB = SM::KSUB, KW = SM::KW, NT = 256, STAGES = SM::STAGES;
extern __shared__ __align__(16) unsigned char smem[];
const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
const int b = blockIdx.y, split = blockIdx.x;
PDL_TRIGGER();
PDL_WAIT();
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int h = warp & 1, mt = (warp >> 1) % MT, ksl = (warp >> 1) / MT;
const int seq = seq_lens[b];
const int kv_len = seq + L;
const int lo = window ? max(0, seq - window + 1) : 0;
const int k0 = lo + split * split_keys;
const int k1 = min(kv_len, k0 + split_keys);
if (k0 >= k1) {
if (tid < HQ * L) {
float* ml = ml_part + (((size_t)b * nsplit + split) * HQ * L + tid) * 2;
ml[0] = -INFINITY;
ml[1] = 0.f;
}
return;
}
const int ntile = (k1 - k0 + KT - 1) / KT;
const int* pt = page_table + (size_t)b * max_pages;
const uint32_t pring = sbase + STAGES * 2 * SM::KBYTES + SM::V16BYTES;
const int* pring_p = reinterpret_cast<const int*>(smem + STAGES * 2 * SM::KBYTES + SM::V16BYTES);

uint32_t qa[2][4];
{
const int ra = mt * 16 + g, rb = ra + 8;
const bool va = ra < 8 * L, vb = rb < 8 * L;
const uint8_t* qa_row = q8 + (((size_t)b * L + (va ? ra / 8 : 0)) * HQ + h * GROUP + ra % 8) * HD;
const uint8_t* qb_row = q8 + (((size_t)b * L + (vb ? rb / 8 : 0)) * HQ + h * GROUP + rb % 8) * HD;
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
qa[kk][0] = va ? *reinterpret_cast<const uint32_t*>(qa_row + kk * 32 + 4 * q) : 0u;
qa[kk][1] = vb ? *reinterpret_cast<const uint32_t*>(qb_row + kk * 32 + 4 * q) : 0u;
qa[kk][2] = va ? *reinterpret_cast<const uint32_t*>(qa_row + kk * 32 + 16 + 4 * q) : 0u;
qa[kk][3] = vb ? *reinterpret_cast<const uint32_t*>(qb_row + kk * 32 + 16 + 4 * q) : 0u;
}
}
const int pa = seq + (mt * 16 + g) / 8, pb = seq + (mt * 16 + g + 8) / 8;
const int loa = window ? pa - window + 1 : 0, lob = window ? pb - window + 1 : 0;

auto issue_pages = [&](int tile) {
if (tile < ntile && tid < SM::PENT) {
const int first = (k0 + tile * KT) >> pshift;
const int last = (min(k1, k0 + tile * KT + KT) - 1) >> pshift;
const int e = first + tid;
if (e <= last) {
const uint32_t dst = pring + (tile % SM::PRING) * SM::PBYTES + tid * 4;
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(pt + e));
}
}
};
const int my_key = tid >> 3, my_seg = tid & 7;
const uint8_t* kseg = kc + my_seg * 16;
const uint8_t* vseg = vc + my_seg * 16;
const uint32_t my_dst = sbase + my_key * SM::KROW + my_seg * 16;
auto issue_kv = [&](int tile) {
if (tile < ntile) {
const uint32_t kdst = my_dst + (tile % STAGES) * 2 * SM::KBYTES;
const int* ring = pring_p + (tile % SM::PRING) * (SM::PBYTES / 4);
const int kt0 = k0 + tile * KT, first = kt0 >> pshift;
#pragma unroll
for (int r = 0; r < 2; r++) {
const int kpos = min(kt0 + my_key + 32 * r, k1 - 1);
const uint32_t prow = (uint32_t)((ring[(kpos >> pshift) - first] << pshift) + (kpos & pmask));
const size_t off = (size_t)prow * (HKV * HD);
cp16(kdst + 32 * r * SM::KROW, kseg + off);
cp16(kdst + 32 * r * SM::KROW + SM::KBYTES, vseg + off);
}
}
};
#pragma unroll
for (int s = 0; s < SM::PAHEAD; s++) issue_pages(s);
cp_commit();
cp_wait<0>();
__syncthreads();
#pragma unroll
for (int s = 0; s < STAGES - 1; s++) {
issue_kv(s);
cp_commit();
}

float m_a = -1e30f, m_b = -1e30f, l_a = 0.f, l_b = 0.f;
float acc[8][4];
#pragma unroll
for (int n = 0; n < 8; n++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[n][i] = 0.f;
const uint32_t v16 = sbase + STAGES * 2 * SM::KBYTES;
__half* v16p = reinterpret_cast<__half*>(smem + STAGES * 2 * SM::KBYTES);

for (int tile = 0; tile < ntile; tile++) {
const int stage = tile % STAGES;
cp_wait<STAGES - 2>();
__syncthreads();
issue_pages(tile + SM::PAHEAD);
issue_kv(tile + STAGES - 1);
cp_commit();
const unsigned char* ks = smem + stage * 2 * SM::KBYTES;
const unsigned char* vs8 = ks + SM::KBYTES;
for (int s = tid; s < KT * 8; s += NT) {
const int key = s >> 3, seg = s & 7;
const uint4 raw = *reinterpret_cast<const uint4*>(vs8 + key * SM::KROW + seg * 16);
const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
uint32_t hv[8];
#pragma unroll
for (int i = 0; i < 4; i++) {
__half2_raw lo2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[i] & 0xFFFF), __NV_E4M3);
__half2_raw hi2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[i] >> 16), __NV_E4M3);
hv[2 * i] = *reinterpret_cast<uint32_t*>(&lo2);
hv[2 * i + 1] = *reinterpret_cast<uint32_t*>(&hi2);
}
__half* dst = v16p + ((size_t)(seg >> 2) * SM::V16HEAD + (size_t)key * SM::V16ROW) + (seg & 3) * 16;
reinterpret_cast<uint4*>(dst)[0] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
reinterpret_cast<uint4*>(dst)[1] = make_uint4(hv[4], hv[5], hv[6], hv[7]);
}
constexpr int NN = KW / 8;
float s[NN][4];
#pragma unroll
for (int n = 0; n < NN; n++) {
#pragma unroll
for (int i = 0; i < 4; i++) s[n][i] = 0.f;
const unsigned char* krow = ks + (ksl * KW + n * 8 + g) * SM::KROW + h * HD;
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + kk * 32 + 4 * q);
const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + kk * 32 + 16 + 4 * q);
mma_fp8(s[n], qa[kk], b0, b1);
}
}
const int kbase = k0 + tile * KT + ksl * KW;
#pragma unroll
for (int n = 0; n < NN; n++)
#pragma unroll
for (int i = 0; i < 4; i++) s[n][i] *= scale_log2;
if (kbase < lo + L || kbase + KW > seq) {
#pragma unroll
for (int n = 0; n < NN; n++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int kp = kbase + n * 8 + 2 * q + (i & 1);
const int pq = i >= 2 ? pb : pa, lq = i >= 2 ? lob : loa;
if (kp >= k1 || kp > pq || kp < lq) s[n][i] = -INFINITY;
}
}
float mx_a = m_a, mx_b = m_b;
#pragma unroll
for (int n = 0; n < NN; n++) {
mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
}
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, o));
mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, o));
}
const float ca = exp2f(m_a - mx_a), cb = exp2f(m_b - mx_b);
m_a = mx_a;
m_b = mx_b;
l_a *= ca;
l_b *= cb;
#pragma unroll
for (int n = 0; n < 8; n++) {
acc[n][0] *= ca; acc[n][1] *= ca; acc[n][2] *= cb; acc[n][3] *= cb;
}
uint32_t pf[NN / 2][4];
#pragma unroll
for (int n = 0; n < NN; n++) {
const float p0 = exp2f(s[n][0] - m_a), p1 = exp2f(s[n][1] - m_a);
const float p2 = exp2f(s[n][2] - m_b), p3 = exp2f(s[n][3] - m_b);
l_a += p0 + p1;
l_b += p2 + p3;
pf[n >> 1][(n & 1) * 2 + 0] = pack_h2(p0, p1);
pf[n >> 1][(n & 1) * 2 + 1] = pack_h2(p2, p3);
}
__syncthreads();
#pragma unroll
for (int kk = 0; kk < NN / 2; kk++) {
#pragma unroll
for (int np = 0; np < 4; np++) {
const int mi = lane >> 3, r = lane & 7;
const int key = ksl * KW + kk * 16 + (mi & 1) * 8 + r, dim = np * 16 + (mi >> 1) * 8;
uint32_t bv[4];
ldsm_x4_t(bv, v16 + ((uint32_t)h * SM::V16HEAD + (uint32_t)key * SM::V16ROW + dim) * 2);
mma_f16(acc[2 * np], pf[kk], bv[0], bv[1]);
mma_f16(acc[2 * np + 1], pf[kk], bv[2], bv[3]);
}
}
}
cp_wait<0>();
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
l_a += __shfl_xor_sync(0xffffffffu, l_a, o);
l_b += __shfl_xor_sync(0xffffffffu, l_b, o);
}
const int ra = mt * 16 + g, rb = ra + 8;
if constexpr (KSUB > 1) {
__syncthreads();
float* park = reinterpret_cast<float*>(smem);
if (ksl > 0) {
float* d = park + ((((ksl - 1) * HKV + h) * MT + mt) * 32 + lane) * 36;
d[0] = m_a; d[1] = l_a; d[2] = m_b; d[3] = l_b;
#pragma unroll
for (int n = 0; n < 8; n++)
#pragma unroll
for (int i = 0; i < 4; i++) d[4 + n * 4 + i] = acc[n][i];
}
__syncthreads();
if (ksl > 0) return;
#pragma unroll
for (int sl = 1; sl < KSUB; sl++) {
const float* d = park + ((((sl - 1) * HKV + h) * MT + mt) * 32 + lane) * 36;
const float ma = fmaxf(m_a, d[0]), mb = fmaxf(m_b, d[2]);
const float wa0 = exp2f(m_a - ma), wa1 = exp2f(d[0] - ma);
const float wb0 = exp2f(m_b - mb), wb1 = exp2f(d[2] - mb);
l_a = l_a * wa0 + d[1] * wa1;
l_b = l_b * wb0 + d[3] * wb1;
#pragma unroll
for (int n = 0; n < 8; n++) {
acc[n][0] = acc[n][0] * wa0 + d[4 + n * 4 + 0] * wa1;
acc[n][1] = acc[n][1] * wa0 + d[4 + n * 4 + 1] * wa1;
acc[n][2] = acc[n][2] * wb0 + d[4 + n * 4 + 2] * wb1;
acc[n][3] = acc[n][3] * wb0 + d[4 + n * 4 + 3] * wb1;
}
m_a = ma;
m_b = mb;
}
}
const size_t base = ((size_t)b * nsplit + split) * HQ * L;
if (ra < 8 * L) {
const int idx = (ra / 8) * HQ + h * GROUP + ra % 8;
float* o = o_part + (base + idx) * HD;
#pragma unroll
for (int n = 0; n < 8; n++) *reinterpret_cast<float2*>(o + n * 8 + 2 * q) = make_float2(acc[n][0], acc[n][1]);
if (q == 0) { ml_part[(base + idx) * 2] = m_a <= -1e29f ? -INFINITY : m_a; ml_part[(base + idx) * 2 + 1] = l_a; }
}
if (rb < 8 * L) {
const int idx = (rb / 8) * HQ + h * GROUP + rb % 8;
float* o = o_part + (base + idx) * HD;
#pragma unroll
for (int n = 0; n < 8; n++) *reinterpret_cast<float2*>(o + n * 8 + 2 * q) = make_float2(acc[n][2], acc[n][3]);
if (q == 0) { ml_part[(base + idx) * 2] = m_b <= -1e29f ? -INFINITY : m_b; ml_part[(base + idx) * 2 + 1] = l_b; }
}
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
uint32_t r;
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
return r;
}
__device__ __forceinline__ void ldsm_x4_t2(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

#define A1_EARLY 1
#define A1_W0 0
#define FQ_PRE 1
#define FQ_WG 1
#define FQ_TRIG_LATE 1
#define FQ_FAST 1
#define FQ_GQ 1
#define FQ_ST 1
#define FQ_WS 2
#define FQ_WSS 5
#define FQ_PM 1
#define FQ_QP 1
#define FQ_PAD 0
#define FQ_M2 0
#define FQ_QPT 16
#define FQ_QPCX 8

#define A1_VREG 1
#define A1_WG 0
#define A1_BLOCKS 2
#define WST(k) do {} while (0)
#define WSTV(k, v) do {} while (0)
#define WSTN() 0ull
#define WS_NOPART 0
#define WS_PST(p, v) do { const float2 v_ = (v); if (!WS_NOPART || v_.x == 1.2345f) *reinterpret_cast<float2*>(p) = v_; } while (0)
template <int L>
__device__ __forceinline__ void ws_merge_rows(int b, int j, int sb, int nsplit, const float* __restrict__ o_part,
const float* __restrict__ ml_part, const __nv_bfloat16* __restrict__ qkv16,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
int warp, int nwarps, int lane, int bar = 0, int nthr = 0,
float* red = nullptr) {
constexpr int R = HQ * L;
const int r0 = j * R / sb, r1 = (j + 1) * R / sb;
const size_t p0 = (size_t)b * nsplit * R;
const float vs = *v_scale;
if (red != nullptr && sb > 32 && gridDim.y == 1) {
for (int idx = r0; idx < r1; idx++) {
float m = -INFINITY, den = 0.f, o0 = 0.f, o1 = 0.f;
for (int s0 = warp; s0 < sb; s0 += 16 * nwarps) {
float2 ml[16], ov[16];
#pragma unroll
for (int i = 0; i < 16; i++) {
const int sp = s0 + i * nwarps;
if (sp < sb) {
const size_t pi = p0 + (size_t)sp * R + idx;
ml[i] = __ldcg(reinterpret_cast<const float2*>(ml_part + pi * 2));
ov[i] = __ldcg(reinterpret_cast<const float2*>(o_part + pi * HD + 2 * lane));
} else {
ml[i] = make_float2(-INFINITY, 0.f);
ov[i] = make_float2(0.f, 0.f);
}
}
float mn = m;
#pragma unroll
for (int i = 0; i < 16; i++) mn = fmaxf(mn, ml[i].x);
if (mn != -INFINITY) {
const float a = exp2f(m - mn);
den *= a;
o0 *= a;
o1 *= a;
#pragma unroll
for (int i = 0; i < 16; i++)
if (ml[i].x != -INFINITY) {
const float w = exp2f(ml[i].x - mn);
den += w * ml[i].y;
o0 += w * ov[i].x;
o1 += w * ov[i].y;
}
m = mn;
}
}
WST(5);
red[warp * 68 + 2 * lane] = o0;
red[warp * 68 + 2 * lane + 1] = o1;
if (lane == 0) {
red[warp * 68 + 64] = m;
red[warp * 68 + 65] = den;
}
asm volatile("bar.sync %0, %1;" :: "r"(bar), "r"(nthr) : "memory");
if (warp == 0) {
float M = -INFINITY;
for (int w = 0; w < nwarps; w++) M = fmaxf(M, red[w * 68 + 64]);
float D = 0.f, a0 = 0.f, a1 = 0.f;
for (int w = 0; w < nwarps; w++) {
const float mw = red[w * 68 + 64];
if (mw != -INFINITY) {
const float sc = exp2f(mw - M);
D += sc * red[w * 68 + 65];
a0 += sc * red[w * 68 + 2 * lane];
a1 += sc * red[w * 68 + 2 * lane + 1];
}
}
const int t = b * L + idx / HQ, head = idx % HQ;
const float2 g = __bfloat1622float2(
*reinterpret_cast<const __nv_bfloat162*>(qkv16 + (size_t)t * QKV + (HQ + 2 * HKV) * HD + head * HD + 2 * lane));
a0 *= vs / D;
a1 *= vs / D;
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
const float r = rsqrtf(ss / HD + 1e-5f);
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * HQ * HD + head * HD + 2 * lane) =
__floats2bfloat162_rn(a0 * r / (1.f + expf(-g.x)), a1 * r / (1.f + expf(-g.y)));
}
asm volatile("bar.sync %0, %1;" :: "r"(bar), "r"(nthr) : "memory");
}
return;
}
for (int idx = r0 + warp; idx < r1; idx += nwarps) {
const int jt = idx / HQ, head = idx % HQ, t = b * L + jt;
const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv16 + (size_t)t * QKV + (HQ + 2 * HKV) * HD + head * HD + 2 * lane);
float M = -INFINITY, den = 0.f, o0 = 0.f, o1 = 0.f;
for (int s0 = 0; s0 < sb; s0 += 8) {
float2 ml[8], ov[8];
#pragma unroll
for (int i = 0; i < 8; i++) {
if (s0 + i < sb) {
const size_t pi = p0 + (size_t)(s0 + i) * R + idx;
ml[i] = __ldcg(reinterpret_cast<const float2*>(ml_part + pi * 2));
ov[i] = __ldcg(reinterpret_cast<const float2*>(o_part + pi * HD + 2 * lane));
} else {
ml[i] = make_float2(-INFINITY, 0.f);
ov[i] = make_float2(0.f, 0.f);
}
}
float mn = M;
#pragma unroll
for (int i = 0; i < 8; i++) mn = fmaxf(mn, ml[i].x);
if (mn != -INFINITY) {
const float a = exp2f(M - mn);
den *= a;
o0 *= a;
o1 *= a;
#pragma unroll
for (int i = 0; i < 8; i++) {
const float w = exp2f(ml[i].x - mn);
den += w * ml[i].y;
o0 += ml[i].x == -INFINITY ? 0.f : w * ov[i].x;
o1 += ml[i].x == -INFINITY ? 0.f : w * ov[i].y;
}
M = mn;
}
}
o0 *= vs / den;
o1 *= vs / den;
float ss = o0 * o0 + o1 * o1;
#pragma unroll
for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
const float r = rsqrtf(ss / HD + 1e-5f);
const float2 g = __bfloat1622float2(g2);
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * HQ * HD + head * HD + 2 * lane) =
__floats2bfloat162_rn(o0 * r / (1.f + expf(-g.x)), o1 * r / (1.f + expf(-g.y)));
}
}
template <int L = 8>
__device__ __forceinline__ void ws_merge(unsigned* mctr, int b, int j, int sb, int nsplit, const float* o_part,
const float* ml_part, const __nv_bfloat16* qkv16, const float* v_scale,
__nv_bfloat16* out, int bar, int nthr, float* red = nullptr) {
const int tid = threadIdx.x;
__threadfence();
asm volatile("bar.sync %0, %1;" :: "r"(bar), "r"(nthr) : "memory");
if (tid == 0) {
atomicAdd(mctr + 2 * b, 1u);
unsigned c;
for (;;) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(c) : "l"(mctr + 2 * b) : "memory");
if ((int)c >= sb) break;
__nanosleep(100);
}
}
asm volatile("bar.sync %0, %1;" :: "r"(bar), "r"(nthr) : "memory");
WST(3);
if (tid == 0) VST(7);
ws_merge_rows<L>(b, j, sb, nsplit, o_part, ml_part, qkv16, v_scale, out, tid >> 5, nthr >> 5, tid & 31, bar, nthr, red);
asm volatile("bar.sync %0, %1;" :: "r"(bar), "r"(nthr) : "memory");
WST(4);
if (tid == 0) VST(8);
if (tid == 0 && atomicAdd(mctr + 2 * b + 1, 1u) == (unsigned)sb - 1) {
mctr[2 * b] = 0u;
mctr[2 * b + 1] = 0u;
}
}

template <int CX>
struct A1Smem {
using SM = AttnSmem<1>;
static constexpr int v16 = (CX > 0 || !A1_VREG || A1_WG) ? SM::V16BYTES : 0;
static constexpr int bytes = CX > 0 || !A1_VREG || A1_WG ? SM::bytes : SM::STAGES * 2 * SM::KBYTES + SM::PRING * SM::PBYTES;
static constexpr int fl_bytes = bytes + 32;
static constexpr int red_bytes = fl_bytes + 4096;
};
#define A1_TRIG_LATE 1
#define WS_TRIG_LATE 0
#define A1_STEAL 0
#define ST_TAIL 24
#define ST_LOOK 8
#define ST_MIN 6
struct StealArgs {
unsigned* word;
int* nextra;
float* o_ex;
float* ml_ex;
int E;
};
__device__ __forceinline__ int st_g0(int ntile) { return min(ntile, max(ntile - ST_TAIL, 3 + ST_LOOK)); }
__device__ __forceinline__ int st_ce(unsigned w, int ntile) { return (w & 0xFFFFu) == 0xFFFFu ? st_g0(ntile) : (int)(w & 0xFFFFu); }
__device__ __forceinline__ int st_cap(unsigned w, int ntile) { return (w >> 16) == 0xFFFFu ? ntile : min(ntile, (int)(w >> 16)); }

struct FqArgs {
const float* qkvp;
int nparts;
size_t pstride;
const int64_t* pos;
const int64_t* cache_loc;
const float* inv_freq;
const float* k_scale;
const float* v_scale;
uint8_t* kc;
uint8_t* vc;
int rope;
};

template <int CX>
__device__ __forceinline__ int fq_lo(int r) { return r * HQ / CX; }
template <int CX>
__device__ __forceinline__ int fq_own(int head) { return (head * CX + CX - 1) / HQ; }

template <int NP>
struct FqLdT { float2 w[NP], gw[NP]; long long pos, cl; float invf, sc; };
template <int N> struct FqIck { static constexpr int value = N; };
template <int CX, int NP>
__device__ __forceinline__ void fq_ld(const FqArgs& fq, int b, int rank, int u, int lane, FqLdT<NP>& L) {
const int q0 = fq_lo<CX>(rank), nq = fq_lo<CX>(rank + 1) - q0;
const bool isq = u < nq;
const float* in = fq.qkvp + (size_t)b * QKV + (isq ? (q0 + u) * HD : HQ * HD + (u - nq) * HD) + 2 * lane;
const float* gin = fq.qkvp + (size_t)b * QKV + (HQ + 2 * HKV) * HD + (q0 + u) * HD + 2 * lane;
#pragma unroll
for (int i = 0; i < NP; i++) {
L.w[i] = i < fq.nparts ? __ldcg(reinterpret_cast<const float2*>(in + (size_t)i * fq.pstride)) : make_float2(0.f, 0.f);
L.gw[i] = FQ_GQ && isq && i < fq.nparts ? __ldcg(reinterpret_cast<const float2*>(gin + (size_t)i * fq.pstride))
: make_float2(0.f, 0.f);
}
L.pos = fq.rope ? fq.pos[b] : 0;
L.invf = fq.rope ? fq.inv_freq[lane] : 0.f;
L.cl = isq ? 0 : fq.cache_loc[b];
L.sc = isq ? 1.f : (u - nq >= HKV ? *fq.v_scale : *fq.k_scale);
}
template <int CX, int NP>
__device__ __forceinline__ void fq_fin(const FqArgs& fq, int rank, int u, int lane, const FqLdT<NP>& L, unsigned char* qdst,
unsigned char* kv8s, float* gsm) {
const int q0 = fq_lo<CX>(rank), nq = fq_lo<CX>(rank + 1) - q0;
const bool isq = u < nq;
const int kvi = u - nq, npad = (fq.nparts + 7) & ~7;
float2 v = make_float2(0.f, 0.f), gv = make_float2(0.f, 0.f);
#pragma unroll
for (int i = 0; i < NP; i++)
if (i < npad) {
v.x += L.w[i].x;
v.y += L.w[i].y;
gv.x += L.gw[i].x;
gv.y += L.gw[i].y;
}
if (FQ_GQ && isq) {
const __nv_bfloat162 gb = __floats2bfloat162_rn(gv.x, gv.y);
gsm[u * HD + 2 * lane] = __bfloat162float(gb.x);
gsm[u * HD + 2 * lane + 1] = __bfloat162float(gb.y);
}
const __nv_bfloat162 hb = __floats2bfloat162_rn(v.x, v.y);
float x0 = __bfloat162float(hb.x), x1 = __bfloat162float(hb.y);
const bool is_v = !isq && kvi >= HKV;
if (!is_v) {
float ss = x0 * x0 + x1 * x1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float r = rsqrtf(ss / HD + 1e-5f);
x0 *= r;
x1 *= r;
if (fq.rope) {
const float ang = (float)L.pos * L.invf;
float sn, cs;
sincosf(ang, &sn, &cs);
const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
x0 = y0;
x1 = y1;
}
}
if (isq) {
reinterpret_cast<uint16_t*>(qdst + u * HD)[lane] = (uint16_t)to_e4m3(x0) | ((uint16_t)to_e4m3(x1) << 8);
} else {
const float sc = 1.f / L.sc;
const uint16_t pk = (uint16_t)to_e4m3(x0 * sc) | ((uint16_t)to_e4m3(x1 * sc) << 8);
const size_t dst = (size_t)L.cl * HKV * HD + (kvi & 1) * HD;
reinterpret_cast<uint16_t*>((is_v ? fq.vc : fq.kc) + dst)[lane] = pk;
reinterpret_cast<uint16_t*>(kv8s + (is_v ? HKV * HD : 0) + (kvi & 1) * HD)[lane] = pk;
}
}

template <int CX>
__device__ __forceinline__ void fq_push(const unsigned char* stg, uint32_t qs_s, uint32_t mb_s, int rank) {
const int q0 = fq_lo<CX>(rank), per = (fq_lo<CX>(rank + 1) - q0) * 4;
const int tid = threadIdx.x;
if (tid < per * CX) {
const int peer = tid / per, i = tid % per, u = i >> 2, ch = i & 3;
const uint4 d = *reinterpret_cast<const uint4*>(stg + u * HD + ch * 16);
uint32_t rd, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(qs_s + (q0 + u) * HD + ch * 16), "r"(peer));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(mb_s), "r"(peer));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(rd), "r"(d.x), "r"(d.y), "r"(d.z), "r"(d.w), "r"(rb) : "memory");
}
}

template <int CX>
__device__ __forceinline__ void fq_push_qw(const unsigned char* stg, uint32_t qw_s, uint32_t mb_s, int rank, int u,
int lane) {
const int hg = fq_lo<CX>(rank) + u, ch = lane / CX, peer = lane % CX;
if (lane >= 4 * CX) return;
const uint4 d = *reinterpret_cast<const uint4*>(stg + u * HD + ch * 16);
uint32_t rd, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
: "=r"(rd)
: "r"(qw_s + (hg / GROUP) * 512 + ch * 128 + (hg % GROUP) * 16), "r"(peer));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(mb_s), "r"(peer));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(rd), "r"(d.x), "r"(d.y), "r"(d.z), "r"(d.w), "r"(rb) : "memory");
}

constexpr int FQ_NQ = 4;
constexpr int FQ_MBF = 2320, FQ_MBE = 2384, FQ_MBU = 2448, FQ_MBL = 2456, FQ_MB2 = 2464;
constexpr int FQ_QS = 0, FQ_STG = 1024, FQ_KV = 2048, FQ_MBQ = 2304, FQ_MBM = 2312, FQ_RB = 2560,
FQ_RML = FQ_RB + 8 * FQ_NQ * HD * 4, FQ_GATE = FQ_RML + 8 * FQ_NQ * 8, FQ_SS = FQ_GATE + 4 * HD * 4;
constexpr int FQ_QW = 12288;
constexpr int fq_region() { return FQ_WG ? FQ_QW + HQ * HD : AttnSmem<1>::V16BYTES; }
constexpr int fq_smem() {
return FQ_WG ? 1024 + (FQ_WS ? FQ_WSS : AttnSmem<1>::STAGES) * 2 * KT * HKV * HD + fq_region() +
AttnSmem<1>::PRING * AttnSmem<1>::PBYTES
: AttnSmem<1>::bytes;
}
static_assert(FQ_SS + 32 <= AttnSmem<1>::V16BYTES && FQ_SS + 32 <= FQ_QW && FQ_QW + HQ * HD <= AttnSmem<1>::V16BYTES,
"FQ shared memory");

template <int CX>
__device__ __forceinline__ void fq_merge(const FqArgs& fq, int b, int rank, const float* sp, unsigned char* fqs,
uint32_t fqs_s, __nv_bfloat16* __restrict__ out) {
static_assert((HQ + CX - 1) / CX <= FQ_NQ && CX <= 8, "fq_merge: receive slots");
const int q0 = fq_lo<CX>(rank), nq = fq_lo<CX>(rank + 1) - q0;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
constexpr bool M2 = FQ_M2;
const uint32_t mbm = fqs_s + FQ_MBM, mb2 = fqs_s + FQ_MB2;
const float vsc = *fq.v_scale;
{
const int dt = warp & 3, g = lane >> 2, od = g & 1;
const float* pa = sp + ((warp >> 2) * 32 + lane) * 20;
float4 ml = *reinterpret_cast<const float4*>(pa), a = *reinterpret_cast<const float4*>(pa + 4 + 4 * dt);
#pragma unroll
for (int sl = 1; sl < 4; sl++) {
const float* dd = pa + sl * HKV * 32 * 20;
const float4 dm = *reinterpret_cast<const float4*>(dd), da = *reinterpret_cast<const float4*>(dd + 4 + 4 * dt);
const float n0 = fmaxf(ml.x, dm.x), n1 = fmaxf(ml.z, dm.z);
const float a0 = exp2f(ml.x - n0), b0 = exp2f(dm.x - n0), a1 = exp2f(ml.z - n1), b1 = exp2f(dm.z - n1);
ml.y = ml.y * a0 + dm.y * b0;
ml.w = ml.w * a1 + dm.w * b1;
a.x = a.x * a0 + da.x * b0;
a.y = a.y * a1 + da.y * b1;
a.z = a.z * a0 + da.z * b0;
a.w = a.w * a1 + da.w * b1;
ml.x = n0;
ml.z = n1;
}
const float r0 = __shfl_xor_sync(0xffffffffu, od ? a.x : a.y, 4), r1 = __shfl_xor_sync(0xffffffffu, od ? a.z : a.w, 4);
const int head = (warp >> 2) * GROUP + 2 * (lane & 3) + od, own = fq_own<CX>(head), i = head - fq_lo<CX>(own);
const int piece = 4 * dt + (g >> 1);
const uint4 d = od ? make_uint4(__float_as_uint(r0), __float_as_uint(r1), __float_as_uint(a.y), __float_as_uint(a.w))
: make_uint4(__float_as_uint(a.x), __float_as_uint(a.z), __float_as_uint(r0), __float_as_uint(r1));
uint32_t rd, rb;
const uint32_t mbg = M2 && i >= (fq_lo<CX>(own + 1) - fq_lo<CX>(own) + 1) / 2 ? mb2 : mbm;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(fqs_s + FQ_RB + ((rank * FQ_NQ + i) * HD + piece * 4) * 4), "r"(own));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(mbg), "r"(own));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(rd), "r"(d.x), "r"(d.y), "r"(d.z), "r"(d.w), "r"(rb) : "memory");
const float mm = od ? ml.z : ml.x, ll = od ? ml.w : ml.y;
if (dt == 0 && g < 2) {
const uint2 ml = make_uint2(__float_as_uint(mm <= -1e29f ? -INFINITY : mm), __float_as_uint(ll));
const int o2 = own, i2 = i;
const uint32_t mbg2 = M2 && i2 >= (fq_lo<CX>(o2 + 1) - fq_lo<CX>(o2) + 1) / 2 ? mb2 : mbm;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(fqs_s + FQ_RML + (rank * FQ_NQ + i2) * 8), "r"(o2));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(mbg2), "r"(o2));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
:: "r"(rd), "r"(ml.x), "r"(ml.y), "r"(rb) : "memory");
}
}
BT(1, 0);
float* gsm = reinterpret_cast<float*>(fqs + FQ_GATE);
if (!FQ_GQ && warp < nq) {
const float* in = fq.qkvp + (size_t)b * QKV + (HQ + 2 * HKV) * HD + (q0 + warp) * HD + 2 * lane;
const int np = fq.nparts, npad = (np + 7) & ~7;
float2 v = make_float2(0.f, 0.f);
for (int p0 = 0; p0 < np; p0 += 16) {
float2 w[16];
#pragma unroll
for (int i = 0; i < 16; i++)
w[i] = p0 + i < np ? __ldcg(reinterpret_cast<const float2*>(in + (size_t)(p0 + i) * fq.pstride))
: make_float2(0.f, 0.f);
#pragma unroll
for (int i = 0; i < 16; i++)
if (p0 + i < npad) {
v.x += w[i].x;
v.y += w[i].y;
}
}
const __nv_bfloat162 hb = __floats2bfloat162_rn(v.x, v.y);
gsm[warp * HD + 2 * lane] = __bfloat162float(hb.x);
gsm[warp * HD + 2 * lane + 1] = __bfloat162float(hb.y);
}
BT(1, 1);
const int nha = (nq + 1) >> 1;
if (!M2 || tid < nha * HD)
asm volatile("{\n.reg .pred p;\nFQM_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra FQM_%=;\n}\n"
:: "r"(mbm) : "memory");
else if (tid < nq * HD)
asm volatile("{\n.reg .pred p;\nFQM2_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra FQM2_%=;\n}\n"
:: "r"(mb2) : "memory");
BT(1, 2);
if (tid < nq * HD) {
const int i = tid >> 6, d = tid & 63;
const float* rbuf = reinterpret_cast<const float*>(fqs + FQ_RB);
const float* rml = reinterpret_cast<const float*>(fqs + FQ_RML);
float mn = -INFINITY;
#pragma unroll
for (int j = 0; j < CX; j++) mn = fmaxf(mn, rml[(j * FQ_NQ + i) * 2]);
float den = 0.f, o = 0.f;
#pragma unroll
for (int j = 0; j < CX; j++) {
const float m = rml[(j * FQ_NQ + i) * 2], w = exp2f(m - mn);
den += w * rml[(j * FQ_NQ + i) * 2 + 1];
o += m == -INFINITY ? 0.f : w * rbuf[(j * FQ_NQ + i) * HD + d];
}
o *= vsc / den;
float ss = o * o;
#pragma unroll
for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
float* s_ss = reinterpret_cast<float*>(fqs + FQ_SS);
if (lane == 0) s_ss[warp] = ss;
if (M2 && tid >= nha * HD)
asm volatile("bar.sync 4, %0;" :: "r"((nq - nha) * HD) : "memory");
else
asm volatile("bar.sync 1, %0;" :: "r"((M2 ? nha : nq) * HD) : "memory");
ss = s_ss[warp & ~1] + s_ss[(warp & ~1) + 1];
const float r = rsqrtf(ss / HD + 1e-5f);
out[(size_t)b * HQ * HD + (q0 + i) * HD + d] = __float2bfloat16(o * r / (1.f + expf(-gsm[i * HD + d])));
}
BT(1, 3);
}

#define CF2_CH 8
#define A1_RGT 88.f
__device__ __forceinline__ void a1_red_add(const float (&acc)[4][4], float m0, float l0, float m1, float l1, int ha, int hb,
int g, int b, unsigned mine, unsigned n_keys, float* __restrict__ wacc,
float* __restrict__ wl, int* flags, unsigned rcnt, float* own,
float* __restrict__ o_part, float* __restrict__ ml_part, int nsplit,
unsigned* __restrict__ cnt, int ofs = 32) {
const bool in0 = m0 <= -1e29f || fabsf(m0) <= A1_RGT, in1 = m1 <= -1e29f || fabsf(m1) <= A1_RGT;
const float f0 = m0 <= -1e29f ? 0.f : exp2f(m0), f1 = m1 <= -1e29f ? 0.f : exp2f(m1);
if (threadIdx.x == 0) flags[6] = rcnt + mine == n_keys;
WSTV(6, WSTN());
WSTV(7, 0ull);
WSTV(8, 0ull);
WSTV(9, 0ull);
uint32_t oor;
asm volatile("{\n.reg .pred p, q;\nsetp.eq.u32 q, %1, 0;\nbar.red.or.pred p, 1, 64, q;\nselp.u32 %0, 1, 0, p;\n}"
: "=r"(oor) : "r"((uint32_t)(in0 && in1)) : "memory");
if (threadIdx.x == 0) flags[8] = (int)oor;
if (oor) {
const float mm0 = m0 <= -1e29f ? -INFINITY : m0, mm1 = m1 <= -1e29f ? -INFINITY : m1;
if (flags[6]) {
#pragma unroll
for (int d = 0; d < 4; d++) {
own[ha * HD + d * 16 + 2 * g] = acc[d][0];
own[hb * HD + d * 16 + 2 * g] = acc[d][1];
own[ha * HD + d * 16 + 2 * g + 1] = acc[d][2];
own[hb * HD + d * 16 + 2 * g + 1] = acc[d][3];
}
if (g == 0) {
own[HQ * HD + ha] = l0;
own[HQ * HD + hb] = l1;
own[HQ * HD + HQ + ha] = mm0;
own[HQ * HD + HQ + hb] = mm1;
}
return;
}
if (threadIdx.x == 0) flags[9] = (int)atomicAdd(cnt + ofs + b, 1u);
asm volatile("bar.sync 1, 64;" ::: "memory");
const size_t sl = (size_t)b * nsplit + flags[9];
float* op = o_part + sl * HQ * HD;
#pragma unroll
for (int d = 0; d < 4; d++) {
op[ha * HD + d * 16 + 2 * g] = acc[d][0];
op[hb * HD + d * 16 + 2 * g] = acc[d][1];
op[ha * HD + d * 16 + 2 * g + 1] = acc[d][2];
op[hb * HD + d * 16 + 2 * g + 1] = acc[d][3];
}
if (g == 0) {
*reinterpret_cast<float2*>(ml_part + (sl * HQ + ha) * 2) = make_float2(mm0, l0);
*reinterpret_cast<float2*>(ml_part + (sl * HQ + hb) * 2) = make_float2(mm1, l1);
}
return;
}
if (flags[6]) {
#pragma unroll
for (int d = 0; d < 4; d++) {
own[ha * HD + d * 16 + 2 * g] = acc[d][0] * f0;
own[hb * HD + d * 16 + 2 * g] = acc[d][1] * f1;
own[ha * HD + d * 16 + 2 * g + 1] = acc[d][2] * f0;
own[hb * HD + d * 16 + 2 * g + 1] = acc[d][3] * f1;
}
if (g == 0) {
own[HQ * HD + ha] = l0 * f0;
own[HQ * HD + hb] = l1 * f1;
}
return;
}
float* wa = wacc + (size_t)b * HQ * HD;
const bool odd = g & 1;
#pragma unroll
for (int d = 0; d < 4; d++) {
const float s0 = odd ? acc[d][0] : acc[d][1], s1 = odd ? acc[d][2] : acc[d][3];
const float r0 = __shfl_xor_sync(0xffffffffu, s0, 4), r1 = __shfl_xor_sync(0xffffffffu, s1, 4);
float* p = wa + (odd ? hb : ha) * HD + d * 16 + 2 * g - (odd ? 2 : 0);
const float f = odd ? f1 : f0;
const float x0 = odd ? r0 : acc[d][0], x1 = odd ? r1 : acc[d][2], x2 = odd ? acc[d][1] : r0, x3 = odd ? acc[d][3] : r1;
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(x0 * f), "f"(x1 * f), "f"(x2 * f),
"f"(x3 * f) : "memory");
}
if (g == 0) {
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(wl + b * HQ + ha), "f"(l0 * f0) : "memory");
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(wl + b * HQ + hb), "f"(l1 * f1) : "memory");
}
}

template <int MRG>
__device__ __forceinline__ void a1_mrg_finish(int b, unsigned inc, unsigned total, int nsplit, const float* __restrict__ o_part,
const float* __restrict__ ml_part, float* __restrict__ wacc,
float* __restrict__ wl, unsigned* __restrict__ cnt,
const __nv_bfloat16* __restrict__ qkv16, const float* __restrict__ v_scale,
__nv_bfloat16* __restrict__ out, int* flags, const float* own, int ofs = 32) {
__syncthreads();
if constexpr (MRG == 2) {
WSTV(6, WSTN());
WSTV(7, 0ull);
WSTV(8, 0ull);
WSTV(9, 0ull);
}
const bool sure = MRG == 1 && flags[6];
if (!sure) {
if (threadIdx.x == 0) {
unsigned old;
asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(cnt + b), "r"(inc) : "memory");
flags[7] = old + inc == total;
}
WSTV(7, WSTN());
__syncthreads();
if (!flags[7]) return;
}
WSTV(9, sure ? 2ull : 1ull);
const int head = threadIdx.x >> 4, k = threadIdx.x & 15, d0 = 4 * k;
const float vs = *v_scale;
const uint2 graw = *reinterpret_cast<const uint2*>(qkv16 + (size_t)b * QKV + (HQ + 2 * HKV) * HD + head * HD + d0);
float o[4];
if constexpr (MRG == 1) {
float* wa = wacc + (size_t)b * HQ * HD + head * HD + d0;
float4 a4 = __ldcg(reinterpret_cast<const float4*>(wa));
float lv = __ldcg(wl + b * HQ + head);
const int novf = __ldcg(reinterpret_cast<const int*>(cnt) + ofs + b);
const bool own_slot = sure && flags[8];
if (novf > 0 || own_slot) {
if (sure && !own_slot) {
const float4 o4 = *reinterpret_cast<const float4*>(own + head * HD + d0);
a4.x += o4.x;
a4.y += o4.y;
a4.z += o4.z;
a4.w += o4.w;
lv += own[HQ * HD + head];
}
float M = lv > 0.f ? 0.f : -INFINITY;
for (int i = 0; i < novf; i++) M = fmaxf(M, __ldcg(ml_part + (((size_t)b * nsplit + i) * HQ + head) * 2));
if (own_slot) M = fmaxf(M, own[HQ * HD + HQ + head]);
const float w0 = lv > 0.f ? exp2f(-M) : 0.f;
float den = lv * w0;
a4.x *= w0;
a4.y *= w0;
a4.z *= w0;
a4.w *= w0;
for (int i = -1; i < novf; i++) {
float mi, li;
float4 oi;
if (i < 0) {
if (!own_slot) continue;
mi = own[HQ * HD + HQ + head];
li = own[HQ * HD + head];
oi = *reinterpret_cast<const float4*>(own + head * HD + d0);
} else {
const size_t sl = (size_t)b * nsplit + i;
const float2 ml = __ldcg(reinterpret_cast<const float2*>(ml_part + (sl * HQ + head) * 2));
mi = ml.x;
li = ml.y;
oi = __ldcg(reinterpret_cast<const float4*>(o_part + (sl * HQ + head) * HD + d0));
}
if (mi == -INFINITY) continue;
const float w = exp2f(mi - M);
den += w * li;
a4.x += w * oi.x;
a4.y += w * oi.y;
a4.z += w * oi.z;
a4.w += w * oi.w;
}
lv = den;
} else if (sure) {
const float4 o4 = *reinterpret_cast<const float4*>(own + head * HD + d0);
a4.x += o4.x;
a4.y += o4.y;
a4.z += o4.z;
a4.w += o4.w;
lv += own[HQ * HD + head];
}
const float sc = vs / lv;
o[0] = a4.x * sc;
o[1] = a4.y * sc;
o[2] = a4.z * sc;
o[3] = a4.w * sc;
*reinterpret_cast<float4*>(wa) = make_float4(0.f, 0.f, 0.f, 0.f);
if (k == 0) wl[b * HQ + head] = 0.f;
} else {
static_assert(16 % CF2_CH == 0, "a1_mrg_finish: whole batches in a staged round");
float* so = const_cast<float*>(own);
float* sm = so + 16 * HQ * HD;
const uint32_t so_s = static_cast<uint32_t>(__cvta_generic_to_shared(so));
const uint32_t sm_s = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
const int t = threadIdx.x;
float M = -INFINITY, den = 0.f;
o[0] = o[1] = o[2] = o[3] = 0.f;
for (int base = 0; base < nsplit; base += 16) {
const int nload = min(16, (int)total - base);
if (nload > 0) {
const float* go = o_part + ((size_t)b * nsplit + base) * HQ * HD;
const float* gm = ml_part + ((size_t)b * nsplit + base) * HQ * 2;
for (int i = 0; i < nload; i++) cp16(so_s + (i * HQ * HD + 4 * t) * 4, go + i * HQ * HD + 4 * t);
if (t < nload * 8) cp16(sm_s + 16 * t, gm + 4 * t);
cp_commit();
cp_wait<0>();
}
__syncthreads();
#pragma unroll
for (int h0 = 0; h0 < 16; h0 += CF2_CH) {
if (base + h0 >= nsplit) break;
float mn = M;
#pragma unroll
for (int i = h0; i < h0 + CF2_CH; i++) mn = fmaxf(mn, base + i < (int)total ? sm[(i * HQ + head) * 2] : -INFINITY);
if (mn != -INFINITY) {
const float a = exp2f(M - mn);
den *= a;
#pragma unroll
for (int e = 0; e < 4; e++) o[e] *= a;
#pragma unroll
for (int i = h0; i < h0 + CF2_CH; i++) {
const bool in = base + i < (int)total;
const float2 ml = in ? *reinterpret_cast<const float2*>(sm + (i * HQ + head) * 2) : make_float2(-INFINITY, 0.f);
const float4 ov = in ? *reinterpret_cast<const float4*>(so + (i * HQ + head) * HD + d0) : make_float4(0.f, 0.f, 0.f, 0.f);
const float w = exp2f(ml.x - mn);
den += w * ml.y;
o[0] += ml.x == -INFINITY ? 0.f : w * ov.x;
o[1] += ml.x == -INFINITY ? 0.f : w * ov.y;
o[2] += ml.x == -INFINITY ? 0.f : w * ov.z;
o[3] += ml.x == -INFINITY ? 0.f : w * ov.w;
}
M = mn;
}
}
__syncthreads();
}
const float sc = vs / den;
#pragma unroll
for (int e = 0; e < 4; e++) o[e] *= sc;
}
float v[4];
#pragma unroll
for (int e = 0; e < 4; e++) v[e] = o[e] * o[e];
#pragma unroll
for (int m = 4; m >= 1; m >>= 1)
#pragma unroll
for (int e = 0; e < 4; e++) v[e] += __shfl_xor_sync(0xffffffffu, v[e], m);
float hsum = v[0] + v[2];
{
const float t1 = v[1] + v[3];
hsum = hsum + t1;
}
const float other = __shfl_xor_sync(0xffffffffu, hsum, 8);
const float ss = k < 8 ? hsum + other : other + hsum;
const float r = rsqrtf(ss / HD + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint2 ob;
__nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ob);
#pragma unroll
for (int e = 0; e < 4; e++) {
const float gv = __bfloat162float(e & 1 ? g2[e >> 1].y : g2[e >> 1].x);
oh[e] = __float2bfloat16(o[e] * r / (1.f + expf(-gv)));
}
*reinterpret_cast<uint2*>(out + (size_t)b * HQ * HD + head * HD + d0) = ob;
WSTV(8, WSTN());
if (threadIdx.x == 0) cnt[b] = 0u;
if (MRG == 1 && threadIdx.x == 0) cnt[ofs + b] = 0u;
}

#define A1_ABS 0
template <bool P1, int BAL, int CX = 0, bool FL = false, int MRG = 0, bool WGR = false, bool QPY = true>
#define A1_BOUNDS __launch_bounds__(CX > 1 && FQ_WS ? 256 + 32 * FQ_WS : 256, A1_BLOCKS)
__global__ void A1_BOUNDS attend1_kernel(
const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
const int* __restrict__ page_table, int max_pages, int pshift_arg, const int* __restrict__ seq_lens, int window,
float scale_log2, int split_keys, float* __restrict__ o_part, float* __restrict__ ml_part, int nsplit,
const __nv_bfloat16* __restrict__ qkv16, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ mout,
unsigned* __restrict__ mctr, FqArgs fq, StealArgs st) {
using SM = AttnSmem<1>;
constexpr bool WS = FQ_WS && CX > 1;
constexpr bool RING = WS;
constexpr int NT = 256, STAGES = RING ? FQ_WSS : SM::STAGES, KSUB = 4;
static_assert(CX == 0 || (!BAL && !A1_WG && A1_VREG && A1_EARLY), "attend1 FQ: row splits, V from the fp8 tile");
static_assert(!WS || (FQ_PM && STAGES <= 8), "attend1 FQ_WS: the merge without CTA barriers, 8 slots");
const int pshift = P1 ? 0 : pshift_arg;
const int pmask = (1 << pshift) - 1;
constexpr bool RED = MRG == 1;
extern __shared__ __align__(16) unsigned char smem_raw[];
static_assert(!WGR || (CX == 0 && (MRG == 1 || MRG == 2) && !A1_WG && A1_VREG), "attend1 WGR: the RED instances");
constexpr bool SW = (CX > 0 || WGR) && FQ_WG;
constexpr bool QP = FQ_QP && QPY && CX > 1 && SW && (FQ_ST & 1);
constexpr bool M2 = FQ_M2 && CX > 1;
constexpr int KB_ = SW ? KT * HKV * HD : SM::KBYTES, KR_ = SW ? HKV * HD : SM::KROW;
const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
const uint32_t sbase = SW ? (sraw + 1023u) & ~1023u : sraw;
unsigned char* smem = smem_raw + (sbase - sraw);
const SplitRange sr = split_range<1, BAL, FL>(seq_lens, window, split_keys, nsplit);
const bool trig_late = (A1_TRIG_LATE && CX == 0 && gridDim.y == 1) || (CX > 0 && FQ_TRIG_LATE);
if (!trig_late) PDL_TRIGGER();
unsigned char* fqs = smem + STAGES * 2 * KB_;
const uint32_t fqs_s = sbase + STAGES * 2 * KB_, mb_s = fqs_s + FQ_MBQ;
int rank = 0;
if constexpr (CX > 1) {
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
if (threadIdx.x == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb_s));
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fqs_s + FQ_MBM));
if constexpr (M2) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fqs_s + FQ_MB2));
if constexpr (RING) {
for (int s = 0; s < STAGES; s++) {
mbar_init(fqs_s + FQ_MBF + 8 * s, WS ? 33 * FQ_WS : NT + 8);
mbar_init(fqs_s + FQ_MBE + 8 * s, 8);
}
mbar_init(fqs_s + FQ_MBU, 1);
if constexpr (QP) mbar_init(fqs_s + FQ_MBL, 8);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb_s), "r"(HQ * HD) : "memory");
const int nq = fq_lo<CX>(rank + 1) - fq_lo<CX>(rank);
if constexpr (M2) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fqs_s + FQ_MBM), "r"(CX * ((nq + 1) / 2) * (HD + 2) * 4) : "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fqs_s + FQ_MB2), "r"(CX * (nq - (nq + 1) / 2) * (HD + 2) * 4) : "memory");
} else {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fqs_s + FQ_MBM), "r"(CX * nq * (HD + 2) * 4) : "memory");
}
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}
if (!sr.ok) return;
int b = sr.b;
const int split = sr.j;
KT_START();
WST(0);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int h = SW ? warp >> 2 : warp & 1, ksl = SW ? warp & 3 : warp >> 1;
int seq = sr.seq;
int kv_len = seq + 1;
int k0 = sr.k0, k1 = sr.k1;
if (!RED && tid < HQ)
for (int sl = sr.mark; sl < nsplit; sl++) {
float* ml = ml_part + (((size_t)b * nsplit + sl) * HQ + tid) * 2;
ml[0] = -INFINITY;
ml[1] = 0.f;
}
if constexpr (FL) {
if (threadIdx.x == 0) {
int* fl = reinterpret_cast<int*>(smem + A1Smem<CX>::bytes);
fl[0] = sr.two;
fl[1] = sr.b2;
fl[2] = sr.j2;
fl[3] = sr.k12;
fl[4] = sr.seq2;
if (MRG == 2) fl[5] = sr.n2;
}
}
if (!RED && FL && sr.two && tid < HQ)
for (int sl = sr.mark2; sl < nsplit; sl++) {
float* ml = ml_part + (((size_t)sr.b2 * nsplit + sl) * HQ + tid) * 2;
ml[0] = -INFINITY;
ml[1] = 0.f;
}
if (CX == 0 && k0 >= k1) {
if constexpr (RED) return;
if (tid < HQ) {
float* ml = ml_part + (((size_t)b * nsplit + split) * HQ + tid) * 2;
ml[0] = -INFINITY;
ml[1] = 0.f;
}
if constexpr (MRG == 2) {
PDL_WAIT();
a1_mrg_finish<2>(b, 1u, (unsigned)sr.n, nsplit, o_part, ml_part, st.o_ex, st.ml_ex, mctr, qkv16, v_scale, mout,
reinterpret_cast<int*>(smem + A1Smem<CX>::bytes), reinterpret_cast<float*>(smem));
return;
}
if (mctr != nullptr) {
PDL_WAIT();
ws_merge<1>(mctr, b, split, sr.n, nsplit, o_part, ml_part, qkv16, v_scale, mout, 0, blockDim.x,
reinterpret_cast<float*>(smem));
}
return;
}
const bool owner = CX > 0 && k0 < k1 && k1 == kv_len;
int ntile = (k1 - k0 + KT - 1) / KT;
int ntl = ntile;
const int* pt = page_table + (size_t)b * max_pages;
const bool steal = BAL && A1_STEAL && st.word != nullptr && CX == 0 && mctr == nullptr;
const int c_self = blockIdx.y * gridDim.x + blockIdx.x;
__shared__ int s_gr[2], s_job[4], s_red[16], s_tab[32][5];
unsigned w_loc = 0xFFFFFFFFu, w_exp = 0u, w_new = 0u, r_cas = 0u;
int granted = 0, t_cas = 0;
bool pend = false;
int slot = 0;
float* o_dst = o_part + ((size_t)b * nsplit + split) * HQ * HD;
float* ml_dst = ml_part + ((size_t)b * nsplit + split) * HQ * 2;
if constexpr (BAL && A1_STEAL) {
if (steal) {
if (warp == 0) {
int row[5];
bal_row<1>(seq_lens, window, split_keys, nsplit, row);
if (lane < gridDim.y)
#pragma unroll
for (int i = 0; i < 5; i++) s_tab[lane][i] = row[i];
}
if (tid == 0) {
granted = st_g0(ntile);
s_gr[0] = granted;
}
}
}
constexpr int REG_ = CX > 0 ? fq_region() : SW ? HQ * HD : A1Smem<CX>::v16;
const uint32_t pring = sbase + STAGES * 2 * KB_ + REG_;
const int* pring_p = reinterpret_cast<const int*>(smem + STAGES * 2 * KB_ + REG_);
auto issue_pages = [&](int tile) {
if (tile < ntile && tid < SM::PENT) {
const int first = (k0 + tile * KT) >> pshift;
const int last = (min(k1, k0 + tile * KT + KT) - 1) >> pshift;
const int e = first + tid;
if (e <= last) {
const uint32_t dst = pring + (tile % SM::PRING) * SM::PBYTES + tid * 4;
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(pt + e));
}
}
};
const int my_key = tid >> 3, my_seg = tid & 7;
const uint8_t* kseg = kc + my_seg * 16;
const uint8_t* vseg = vc + my_seg * 16;
const uint32_t my_dst = sbase + my_key * KR_ + (SW ? (my_seg ^ (my_key & 7)) : my_seg) * 16;
auto fill_new = [&](int tile) {
const int jn = seq - (k0 + tile * KT);
unsigned char* st = smem + (tile % STAGES) * 2 * KB_;
for (int i = tid; i < (KT - jn) * 16; i += NT) {
const int row = jn + (i >> 4), seg = i & 15;
*reinterpret_cast<uint4*>(st + (seg >> 3) * KB_ + row * KR_ + (SW ? ((seg & 7) ^ (row & 7)) : (seg & 7)) * 16) =
*reinterpret_cast<const uint4*>(fqs + FQ_KV + seg * 16);
}
};
uint64_t kvpol = 0;
if constexpr (CX == 0) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(kvpol));
#define A1_CP(d, s) (CX == 0 ? cp16_hint(d, s, kvpol) : cp16(d, s))
auto issue_kv = [&](int tile, int mode = 0) {
if (tile < ntl) {
const uint32_t kdst = my_dst + (tile % STAGES) * 2 * KB_;
const int* ring = pring_p + (tile % SM::PRING) * (SM::PBYTES / 4);
const int kt0 = k0 + tile * KT, first = kt0 >> pshift;
if constexpr (CX > 0) {
if (owner && tile == ntile - 1 && tile >= STAGES - 1) fill_new(tile);
}
#pragma unroll
for (int r = 0; r < 2; r++) {
const int kpos = min(kt0 + my_key + 32 * r, k1 - 1);
if ((mode == 1 && kpos >= seq) || (mode == 2 && kpos < seq) || (CX > 0 && kpos >= seq)) continue;
const uint32_t prow = (uint32_t)((ring[(kpos >> pshift) - first] << pshift) + (kpos & pmask));
const size_t off = (size_t)prow * (HKV * HD);
A1_CP(kdst + 32 * r * KR_, kseg + off);
A1_CP(kdst + 32 * r * KR_ + KB_, vseg + off);
}
}
};
constexpr int PRE_WS = FQ_PRE;
if constexpr (WS) {
if (warp >= 8) {
constexpr int NPW = FQ_WS > 0 ? FQ_WS : 1, KPW = KT / NPW;
const int pw = warp - 8;
int* ent = const_cast<int*>(pring_p);
const int nk = k1 - k0, nold = min(nk, seq - k0);
for (int i = tid - 256; i < nold; i += 32 * NPW) ent[i] = __ldg(pt + k0 + i);
if constexpr (NPW > 1) asm volatile("bar.sync 3, %0;" :: "n"(32 * NPW) : "memory");
else __syncwarp();
const int r4 = lane >> 3, s8 = lane & 7;
const uint32_t fb = fqs_s + FQ_MBF, eb = fqs_s + FQ_MBE;
#pragma unroll 1
for (int t = 0; t < ntile; t++) {
const int s = t % STAGES;
if (t >= STAGES) {
mbar_wait(eb + 8 * s, ((t / STAGES) - 1) & 1);
}
if (t == PRE_WS) mbar_wait(fqs_s + (QP ? FQ_MBL : FQ_MBU), 0);
const uint32_t st = sbase + s * 2 * KB_;
bool has_new = false;
#pragma unroll
for (int j = 0; j < KPW / 4; j++) {
const int key = KPW * pw + 4 * j + r4, idx = min(t * KT + key, nk - 1);
const uint32_t off = key * KR_ + ((s8 ^ (key & 7)) << 4);
if (idx < nold) {
const size_t row = (size_t)ent[idx] * (HKV * HD) + s8 * 16;
cp16(st + off, kc + row);
cp16(st + KB_ + off, vc + row);
} else {
has_new = true;
}
}
cp_mbar_arrive(fb + 8 * s);
if (__any_sync(0xffffffffu, has_new)) {
if (QP || t < PRE_WS) mbar_wait(fqs_s + FQ_MBU, 0);
const int jn = seq - (k0 + t * KT);
for (int i = lane; i < (KT - jn) * 16; i += 32) {
const int row = jn + (i >> 4), seg = i & 15;
if (row < KPW * pw || row >= KPW * pw + KPW) continue;
*reinterpret_cast<uint4*>(smem + s * 2 * KB_ + (seg >> 3) * KB_ + row * KR_ + ((seg & 7) ^ (row & 7)) * 16) =
*reinterpret_cast<const uint4*>(fqs + FQ_KV + seg * 16);
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__syncwarp();
if (lane == 0) mbar_arrive(fb + 8 * s);
}
asm volatile("cp.async.wait_all;" ::: "memory");
return;
}
}
if constexpr (!RING) {
#pragma unroll
for (int s = 0; s < SM::PAHEAD; s++) issue_pages(s);
cp_commit();
cp_wait<0>();
__syncthreads();
if (CX > 0) BT(0, 0);
}
constexpr int PRE = CX > 0 ? FQ_PRE : STAGES - 1;
if constexpr (!RING) {
#pragma unroll
for (int s = 0; s < PRE; s++) {
issue_kv(s, 1);
cp_commit();
}
if (CX > 0) BT(0, 1);
}
PDL_WAIT();
KT_WAITED(1);
WST(1);
if constexpr (CX > 0) {
const int nq_ = fq_lo<CX>(rank + 1) - fq_lo<CX>(rank), nu_ = nq_ + (owner ? 2 * HKV : 0);
auto qround = [&](auto npc) {
constexpr int NP = decltype(npc)::value;
FqLdT<NP> L;
if (warp < nu_) fq_ld<CX, NP>(fq, b, rank, warp, lane, L);
if constexpr (QP && WS) {
float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
if (warp < nu_) {
#pragma unroll
for (int i = 0; i < NP; i += 2) {
a0 += L.w[i].x + L.gw[i].y;
a1 += L.w[i].y + L.gw[i].x;
a2 += L.w[i + 1].x + L.gw[i + 1].y;
a3 += L.w[i + 1].y + L.gw[i + 1].x;
}
}
asm volatile("" ::"f"(a0 + a1 + a2 + a3));
if (lane == 0) mbar_arrive(fqs_s + FQ_MBL);
}
if constexpr (QP) {
if (warp < nq_) {
fq_fin<CX, NP>(fq, rank, warp, lane, L, fqs + FQ_STG, fqs + FQ_KV, reinterpret_cast<float*>(fqs + FQ_GATE));
__syncwarp();
fq_push_qw<CX>(fqs + FQ_STG, fqs_s + FQ_QW, mb_s, rank, warp, lane);
}
if (owner && warp >= nq_ && warp < nu_)
fq_fin<CX, NP>(fq, rank, warp, lane, L, fqs + FQ_STG, fqs + FQ_KV, reinterpret_cast<float*>(fqs + FQ_GATE));
} else if (warp < nu_) {
fq_fin<CX, NP>(fq, rank, warp, lane, L, CX > 1 ? fqs + FQ_STG : fqs, fqs + FQ_KV,
reinterpret_cast<float*>(fqs + FQ_GATE));
}
};
{
if (fq.nparts <= 8) qround(FqIck<8>{});
else qround(FqIck<16>{});
}
if constexpr (WS) {
asm volatile("bar.sync 2, 256;" ::: "memory");
if (tid == 0) mbar_arrive(fqs_s + FQ_MBU);
} else {
__syncthreads();
}
WST(3);
if constexpr (CX > 1 && !QP) fq_push<CX>(fqs + FQ_STG, fqs_s + FQ_QS, mb_s, rank);
if constexpr (!WS) {
#pragma unroll
for (int s = PRE; s < STAGES - 1; s++) {
issue_kv(s, 1);
cp_commit();
}
}
if (!WS && owner && ntile - 1 < STAGES - 1) fill_new(ntile - 1);
if constexpr (CX > 1)
asm volatile("{\n.reg .pred p;\nFQW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra FQW_%=;\n}\n"
:: "r"(mb_s) : "memory");
if constexpr (SW && !QP) {
if (tid < HQ * 4) {
const int head = tid >> 2, ch = tid & 3;
*reinterpret_cast<uint4*>(fqs + FQ_QW + (head / GROUP) * 512 + ch * 128 + (head % GROUP) * 16) =
*reinterpret_cast<const uint4*>(fqs + FQ_QS + head * HD + ch * 16);
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
} else {
#pragma unroll
for (int s = 0; s < STAGES - 1; s++) issue_kv(s, 2);
cp_commit();
if (!A1_W0 || k1 == kv_len) cp_wait<0>();
__syncthreads();
}
WST(2);
if (trig_late) PDL_TRIGGER();
const bool wide = !MRG && mctr != nullptr && sr.n > 32 && gridDim.y == 1;
for (int job = 0;; job++) {
if (job > 0) {
#pragma unroll
for (int s = 0; s < SM::PAHEAD; s++) issue_pages(s);
cp_commit();
cp_wait<0>();
__syncthreads();
#pragma unroll
for (int s = 0; s < STAGES - 1; s++) {
issue_kv(s);
cp_commit();
}
}
if constexpr (SW && CX == 0) {
if (tid < HQ * 4) {
const int head = tid >> 2, ch = tid & 3;
*reinterpret_cast<uint4*>(fqs + (head / GROUP) * 512 + ch * 128 + (head % GROUP) * 16) =
*reinterpret_cast<const uint4*>(q8 + ((size_t)b * HQ + head) * HD + ch * 16);
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
uint32_t qb[2][2];
if constexpr (!(SW && CX == 0)) {
const uint8_t* qrow = CX > 0 ? fqs + (h * GROUP + g) * HD : q8 + ((size_t)b * HQ + h * GROUP + g) * HD;
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
qb[kk][0] = *reinterpret_cast<const uint32_t*>(qrow + kk * 32 + 4 * q);
qb[kk][1] = *reinterpret_cast<const uint32_t*>(qrow + kk * 32 + 16 + 4 * q);
}
}
float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
float acc[4][4];
#pragma unroll
for (int d = 0; d < 4; d++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[d][i] = 0.f;
const uint32_t v16 = sbase + STAGES * 2 * SM::KBYTES;
__half* v16p = reinterpret_cast<__half*>(smem + STAGES * 2 * SM::KBYTES);
for (int tile = 0; tile < ntile; tile++) {
const int stage = tile % STAGES;
if constexpr (RING) mbar_wait(fqs_s + FQ_MBF + 8 * stage, (tile / STAGES) & 1);
else cp_wait<STAGES - 2>();
if constexpr (SW) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
if constexpr (!RING) __syncthreads();
if (CX > 0 && tile == 0) BT(0, 2);
if (CX > 0 && tile == ntile - 1) BT(0, 3);
FQC(0, 0.f);
if constexpr (!RING) {
issue_pages(tile + SM::PAHEAD);
issue_kv(tile + STAGES - 1);
cp_commit();
}
FQC(1, 0.f);
const unsigned char* ks = smem + stage * 2 * KB_;
const unsigned char* vs8 = ks + KB_;
float sc[4] = {0.f, 0.f, 0.f, 0.f};
if constexpr (SW) {
const uint32_t kb0 = sbase + stage * 2 * KB_ + h * HD, qb0 = fqs_s + (CX > 0 ? FQ_QW : 0) + h * 512;
const uint64_t qdesc = (uint64_t)0 | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(128 >> 4) << 32);
wg_fence();
wg_qk8(sc, wg_desc_sw128(kb0), qdesc | ((qb0 >> 4) & 0x3FFF), 0);
wg_qk8(sc, wg_desc_sw128(kb0 + 32), qdesc | (((qb0 + 256) >> 4) & 0x3FFF), 1);
wg_commit_wait();
#pragma unroll
for (int i = 0; i < 4; i++) keepf(sc[i]);
} else {
const unsigned char* kra = ks + (ksl * 16 + g) * SM::KROW + h * HD;
const unsigned char* krb = kra + 8 * SM::KROW;
uint32_t a2[2][4];
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
uint32_t* a = a2[kk];
a[0] = *reinterpret_cast<const uint32_t*>(kra + kk * 32 + 4 * q);
a[1] = *reinterpret_cast<const uint32_t*>(krb + kk * 32 + 4 * q);
a[2] = *reinterpret_cast<const uint32_t*>(kra + kk * 32 + 16 + 4 * q);
a[3] = *reinterpret_cast<const uint32_t*>(krb + kk * 32 + 16 + 4 * q);
mma_fp8(sc, a, qb[kk][0], qb[kk][1]);
}
}
FQC(2, sc[0] + sc[1] + sc[2] + sc[3]);
const int kbase = k0 + tile * KT + ksl * 16;
#pragma unroll
for (int i = 0; i < 4; i++) sc[i] *= scale_log2;
if (kbase + 16 > k1) {
if (kbase + g >= k1) { sc[0] = -INFINITY; sc[1] = -INFINITY; }
if (kbase + g + 8 >= k1) { sc[2] = -INFINITY; sc[3] = -INFINITY; }
}
if constexpr (CX > 0 && FQ_FAST) {
if ((!A1_ABS || tile == 0) && __any_sync(0xffffffffu, fmaxf(sc[0], sc[2]) > m0 + 8.f || fmaxf(sc[1], sc[3]) > m1 + 8.f)) {
float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
}
mx0 = fmaxf(mx0, m0);
mx1 = fmaxf(mx1, m1);
const float c0 = ex2f(m0 - mx0), c1 = ex2f(m1 - mx1);
l0 *= c0;
l1 *= c1;
#pragma unroll
for (int d = 0; d < 4; d++) {
acc[d][0] *= c0; acc[d][1] *= c1; acc[d][2] *= c0; acc[d][3] *= c1;
}
m0 = mx0;
m1 = mx1;
}
FQC(3, m0 + m1);
} else if (!A1_ABS || tile == 0) {
float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
}
mx0 = fmaxf(mx0, m0);
mx1 = fmaxf(mx1, m1);
if (__any_sync(0xffffffffu, mx0 != m0 || mx1 != m1)) {
const float c0 = ex2f(m0 - mx0), c1 = ex2f(m1 - mx1);
l0 *= c0;
l1 *= c1;
#pragma unroll
for (int d = 0; d < 4; d++) {
acc[d][0] *= c0; acc[d][1] *= c1; acc[d][2] *= c0; acc[d][3] *= c1;
}
m0 = mx0;
m1 = mx1;
}
}
const float p0 = ex2f(sc[0] - m0), p1 = ex2f(sc[1] - m1), p2 = ex2f(sc[2] - m0), p3 = ex2f(sc[3] - m1);
l0 += p0 + p2;
l1 += p1 + p3;
const uint32_t pb0 = movtrans(pack_h2(p0, p1)), pb1 = movtrans(pack_h2(p2, p3));
FQC(4, __uint_as_float(pb0 ^ pb1));
#pragma unroll
for (int d2 = 0; d2 < 2; d2++) {
const int mi = lane >> 3, r = lane & 7;
const int key = ksl * 16 + (mi & 1) * 8 + r;
uint32_t vr[4];
if constexpr (SW) {
const int vch = 4 * h + 2 * d2 + (mi >> 1);
ldsm_x4_t2(vr, static_cast<uint32_t>(__cvta_generic_to_shared(vs8)) + key * KR_ + ((vch ^ (key & 7)) << 4));
} else {
ldsm_x4_t2(vr, static_cast<uint32_t>(__cvta_generic_to_shared(vs8)) + key * SM::KROW + h * HD + (2 * d2 + (mi >> 1)) * 16);
}
#pragma unroll
for (int dd = 0; dd < 2; dd++) {
const uint32_t r0 = vr[2 * dd], r1 = vr[2 * dd + 1];
uint32_t va[4];
const uint32_t sel[2] = {0x3320u, 0x3331u};
#pragma unroll
for (int i = 0; i < 4; i++) {
const uint32_t pr = __byte_perm(i < 2 ? r0 : r1, 0u, sel[i & 1]) & 0xFFFFu;
__half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pr, __NV_E4M3);
va[i] = *reinterpret_cast<uint32_t*>(&h2);
}
mma_f16(acc[2 * d2 + dd], va, pb0, pb1);
}
}
FQC(5, acc[0][0] + acc[1][1] + acc[2][2] + acc[3][3]);
if constexpr (RING) {
__syncwarp();
if (lane == 0) mbar_arrive(fqs_s + FQ_MBE + 8 * stage);
}
}
cp_wait<0>();
unsigned rcnt = 0;
if constexpr (RED) {
if (tid == 0) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(rcnt) : "l"(mctr + b) : "memory");
}
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) {
l0 += __shfl_xor_sync(0xffffffffu, l0, o);
l1 += __shfl_xor_sync(0xffffffffu, l1, o);
}
WST(4);
if constexpr (WS) asm volatile("bar.sync 2, 256;" ::: "memory");
else __syncthreads();
float* park = reinterpret_cast<float*>(smem);
constexpr bool PM = FQ_PM && CX > 1;
if (ksl > 0 || PM) {
float* dd = park + (((PM ? ksl : ksl - 1) * HKV + h) * 32 + lane) * 20;
dd[0] = m0; dd[1] = l0; dd[2] = m1; dd[3] = l1;
#pragma unroll
for (int d = 0; d < 4; d++)
#pragma unroll
for (int i = 0; i < 4; i++) dd[4 + d * 4 + i] = acc[d][i];
}
if constexpr (WS) asm volatile("bar.sync 2, 256;" ::: "memory");
else __syncthreads();
const int* fl = reinterpret_cast<const int*>(smem + A1Smem<CX>::bytes);
if (CX == 0 && ksl > 0 && !wide && !steal && !MRG && !(FL && job == 0 && fl[0])) return;
float* sp = reinterpret_cast<float*>(smem + 16384);
if (ksl == 0 && !PM) {
#pragma unroll
for (int sl = 1; sl < KSUB; sl++) {
const float* dd = park + (((sl - 1) * HKV + h) * 32 + lane) * 20;
const float n0 = fmaxf(m0, dd[0]), n1 = fmaxf(m1, dd[2]);
const float a0 = exp2f(m0 - n0), b0 = exp2f(dd[0] - n0), a1 = exp2f(m1 - n1), b1 = exp2f(dd[2] - n1);
l0 = l0 * a0 + dd[1] * b0;
l1 = l1 * a1 + dd[3] * b1;
#pragma unroll
for (int d = 0; d < 4; d++) {
acc[d][0] = acc[d][0] * a0 + dd[4 + d * 4 + 0] * b0;
acc[d][1] = acc[d][1] * a1 + dd[4 + d * 4 + 1] * b1;
acc[d][2] = acc[d][2] * a0 + dd[4 + d * 4 + 2] * b0;
acc[d][3] = acc[d][3] * a1 + dd[4 + d * 4 + 3] * b1;
}
m0 = n0;
m1 = n1;
}
const int ha = h * GROUP + 2 * q, hb = ha + 1;
if constexpr (RED) {
a1_red_add(acc, m0, l0, m1, l1, ha, hb, g, b, (unsigned)(k1 - k0), (unsigned)kv_len, st.o_ex, st.ml_ex,
reinterpret_cast<int*>(smem + A1Smem<CX>::bytes), rcnt, reinterpret_cast<float*>(smem), o_part, ml_part,
nsplit, mctr, BAL == 2 ? (int)gridDim.y : 32);
} else {
#pragma unroll
for (int d = 0; d < 4; d++) {
const int r0 = A1_VREG ? 2 * g : g, r1 = A1_VREG ? 2 * g + 1 : g + 8;
{
float* op = CX > 0 ? sp : o_dst;
op[ha * HD + d * 16 + r0] = acc[d][0];
op[hb * HD + d * 16 + r0] = acc[d][1];
op[ha * HD + d * 16 + r1] = acc[d][2];
op[hb * HD + d * 16 + r1] = acc[d][3];
}
}
if (g == 0) {
float* mp = CX > 0 ? sp + HQ * HD : ml_dst;
mp[ha * 2] = m0 <= -1e29f ? -INFINITY : m0;
mp[ha * 2 + 1] = l0;
mp[hb * 2] = m1 <= -1e29f ? -INFINITY : m1;
mp[hb * 2 + 1] = l1;
}
}
}
if constexpr (MRG > 0)
a1_mrg_finish<MRG>(b, RED ? (unsigned)(k1 - k0) : 1u, RED ? (unsigned)kv_len : (unsigned)(job == 0 ? sr.n : fl[5]),
nsplit, o_part, ml_part, st.o_ex, st.ml_ex, mctr, qkv16, v_scale, mout,
reinterpret_cast<int*>(smem + A1Smem<CX>::bytes), reinterpret_cast<float*>(smem),
BAL == 2 ? (int)gridDim.y : 32);
if (FL && job == 0 && fl[0]) {
__syncthreads();
b = fl[1];
seq = fl[4];
kv_len = seq + 1;
k0 = 0;
k1 = fl[3];
ntile = ntl = (k1 + KT - 1) / KT;
pt = page_table + (size_t)b * max_pages;
o_dst = o_part + ((size_t)b * nsplit + fl[2]) * HQ * HD;
ml_dst = ml_part + ((size_t)b * nsplit + fl[2]) * HQ * 2;
continue;
}
if constexpr (BAL && A1_STEAL) {
if (steal) {
__syncthreads();
const int total = gridDim.x * gridDim.y, B = gridDim.y;
auto locate = [&](int c, int& vb, int& vk0, int& vk1) {
vb = -1;
for (int r = 0; r < B; r++)
if (c >= s_tab[r][0] && c < s_tab[r][0] + s_tab[r][1]) vb = r;
if (vb >= 0) {
vk0 = s_tab[vb][3] + (c - s_tab[vb][0]) * s_tab[vb][2];
vk1 = min(s_tab[vb][4] + 1, vk0 + s_tab[vb][2]);
}
};
int best = 0, bestc = -1;
for (int c = tid; c < total; c += NT) {
int vb, vk0 = 0, vk1 = 0;
locate(c, vb, vk0, vk1);
if (c == c_self || vb < 0 || vk0 >= vk1) continue;
const int vn = (vk1 - vk0 + KT - 1) / KT;
unsigned w;
asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(w) : "l"(st.word + c) : "memory");
const int rem = st_cap(w, vn) - st_ce(w, vn);
if (rem > best) { best = rem; bestc = c; }
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
const int ob = __shfl_xor_sync(0xffffffffu, best, o), oc = __shfl_xor_sync(0xffffffffu, bestc, o);
if (ob > best || (ob == best && oc > bestc)) { best = ob; bestc = oc; }
}
if (lane == 0) { s_red[warp] = best; s_red[8 + warp] = bestc; }
__syncthreads();
if (tid == 0) {
best = 0;
bestc = -1;
for (int w8 = 0; w8 < 8; w8++)
if (s_red[w8] > best) { best = s_red[w8]; bestc = s_red[8 + w8]; }
s_job[0] = -1;
if (best >= ST_MIN) {
int vb, vk0 = 0, vk1 = 0;
locate(bestc, vb, vk0, vk1);
const int vn = (vk1 - vk0 + KT - 1) / KT;
const int sl = atomicAdd(st.nextra + vb, 1) + 1;
if (sl < st.E) {
int jk0 = 0, jk1 = 0;
unsigned* wp = st.word + bestc;
unsigned w;
asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(w) : "l"(wp) : "memory");
for (int tries = 0; tries < 4; tries++) {
const int ce = st_ce(w, vn), cap = st_cap(w, vn);
if (cap - ce < ST_MIN) break;
const int lim = ce + (cap - ce + 1) / 2;
const unsigned old = atomicCAS(wp, w, (w & 0xFFFFu) | ((unsigned)lim << 16));
if (old == w) {
jk0 = vk0 + lim * KT;
jk1 = min(vk1, vk0 + cap * KT);
break;
}
w = old;
}
s_job[0] = vb;
s_job[1] = jk0;
s_job[2] = jk1;
s_job[3] = sl;
}
}
}
__syncthreads();
if (s_job[0] >= 0) {
b = s_job[0];
k0 = s_job[1];
k1 = s_job[2];
slot = s_job[3];
seq = s_tab[b][4];
kv_len = seq + 1;
ntile = k0 < k1 ? (k1 - k0 + KT - 1) / KT : 0;
ntl = ntile;
pt = page_table + (size_t)b * max_pages;
o_dst = st.o_ex + ((size_t)b * st.E + slot) * HQ * HD;
ml_dst = st.ml_ex + ((size_t)b * st.E + slot) * HQ * 2;
__syncthreads();
continue;
}
}
}
break;
}
if constexpr (CX > 1) {
float* sp = reinterpret_cast<float*>(smem + (FQ_PM ? 0 : 16384));
fq_merge<CX>(fq, b, rank, sp, fqs, fqs_s, mout);
WST(5);
KT_END(1);
return;
}
if (wide) ws_merge<1>(mctr, b, split, sr.n, nsplit, o_part, ml_part, qkv16, v_scale, mout, 0, blockDim.x,
reinterpret_cast<float*>(smem));
else if (!MRG && mctr != nullptr) ws_merge<1>(mctr, b, split, sr.n, nsplit, o_part, ml_part, qkv16, v_scale, mout, 1, 64);
WST(5);
KT_END(1);
}

#define CB_TRIG_LATE 0
#define CB_CH 8
#define CB_LB 1024
__global__ void __launch_bounds__(CB_LB) combine_kernel(const float* __restrict__ o_part, const float* __restrict__ ml_part,
int nsplit, int L, const __nv_bfloat16* __restrict__ qkv,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out) {
const int t = blockIdx.x, head = blockIdx.y, b = t / L, j = t % L;
const int d = threadIdx.x & 63, grp = threadIdx.x >> 6, ngrp = blockDim.x >> 6;
const bool trig_late = CB_TRIG_LATE == 2 || (CB_TRIG_LATE && gridDim.x == 1);
if (!trig_late) PDL_TRIGGER();
KT_START();
BT(1, 0);
BT_SM(1, 2);
PDL_WAIT();
KT_WAITED(2);
BT(1, 1);
CBR(0);
int rnd = 0;
const int idx = j * HQ + head;
const size_t stride = (size_t)HQ * L, p0 = (size_t)b * nsplit * stride + idx;
__shared__ float s_m[16], s_o[16][64], s_den[16], s_ss[2];
float M = -INFINITY, den = 0.f, o = 0.f;
const float gv = threadIdx.x < 64 ? __bfloat162float(qkv[(size_t)t * QKV + (HQ + 2 * HKV) * HD + head * HD + d]) : 0.f;
for (int s0 = grp; s0 < nsplit; s0 += CB_CH * ngrp) {
float2 ml[CB_CH];
float ov[CB_CH];
#pragma unroll
for (int i = 0; i < CB_CH; i++) {
const int s = s0 + i * ngrp;
if (s < nsplit) {
const size_t pi = p0 + s * stride;
ml[i] = *reinterpret_cast<const float2*>(ml_part + pi * 2);
ov[i] = o_part[pi * HD + d];
} else {
ml[i] = make_float2(-INFINITY, 0.f);
ov[i] = 0.f;
}
}
float mn = M;
#pragma unroll
for (int i = 0; i < CB_CH; i++) mn = fmaxf(mn, ml[i].x);
if (mn != -INFINITY) {
const float a = exp2f(M - mn);
den *= a;
o *= a;
#pragma unroll
for (int i = 0; i < CB_CH; i++) {
const float w = exp2f(ml[i].x - mn);
den += w * ml[i].y;
o += ml[i].x == -INFINITY ? 0.f : w * ov[i];
}
M = mn;
}
rnd++;
CBR(rnd < 5 ? rnd : 5);
}
if (d == 0) s_m[grp] = M;
__syncthreads();
if (trig_late) PDL_TRIGGER();
float Mall = -INFINITY;
for (int g = 0; g < ngrp; g++) Mall = fmaxf(Mall, s_m[g]);
const float sc = M == -INFINITY ? 0.f : exp2f(M - Mall);
den *= sc;
o *= sc;
s_o[grp][d] = o;
if (d == 0) s_den[grp] = den;
__syncthreads();
if (threadIdx.x >= 64) return;
den = 0.f;
o = 0.f;
for (int g = 0; g < ngrp; g++) {
den += s_den[g];
o += s_o[g][d];
}
CBR(6);
o *= *v_scale / den;
float ss = o * o;
#pragma unroll
for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
if ((d & 31) == 0) s_ss[d >> 5] = ss;
asm volatile("bar.sync 1, 64;");
ss = s_ss[0] + s_ss[1];
const float r = rsqrtf(ss / HD + 1e-5f);
out[(size_t)t * HQ * HD + head * HD + d] = __float2bfloat16(o * r / (1.f + expf(-gv)));
KT_END(2);
BT(1, 3);
CBR(7);
}

__global__ void __launch_bounds__(1024) combine_few_kernel(const float* __restrict__ o_part,
const float* __restrict__ ml_part, int nsplit, int L,
const __nv_bfloat16* __restrict__ qkv,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out) {
const int t = blockIdx.x, b = t / L, j = t % L, head = threadIdx.x >> 6, d = threadIdx.x & 63;
const int idx = j * HQ + head;
PDL_TRIGGER();
PDL_WAIT();
const size_t stride = (size_t)HQ * L, p0 = (size_t)b * nsplit * stride + idx;
float M = -INFINITY;
#pragma unroll 8
for (int s = 0; s < nsplit; s++) M = fmaxf(M, ml_part[(p0 + s * stride) * 2]);
float den = 0.f, o = 0.f;
#pragma unroll 8
for (int s = 0; s < nsplit; s++) {
const size_t pi = p0 + s * stride;
const float m = ml_part[pi * 2];
if (m != -INFINITY) {
const float w = exp2f(m - M);
den += w * ml_part[pi * 2 + 1];
o += w * o_part[pi * HD + d];
}
}
o *= *v_scale / den;
float ss = o * o;
#pragma unroll
for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
__shared__ float s_ss[32];
if ((threadIdx.x & 31) == 0) s_ss[threadIdx.x >> 5] = ss;
__syncthreads();
ss = s_ss[(threadIdx.x >> 5) & ~1] + s_ss[((threadIdx.x >> 5) & ~1) + 1];
const float r = rsqrtf(ss / HD + 1e-5f);
const float gv = __bfloat162float(qkv[(size_t)t * QKV + (HQ + 2 * HKV) * HD + head * HD + d]);
out[(size_t)t * HQ * HD + head * HD + d] = __float2bfloat16(o * r / (1.f + expf(-gv)));
}

#define COMBINE_FEW2 1
__global__ void __launch_bounds__(256) combine_few2_kernel(const float* __restrict__ o_part,
const float* __restrict__ ml_part, int nsplit, int L,
const __nv_bfloat16* __restrict__ qkv,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
const float* __restrict__ gp, int gnp, size_t gps,
const float* __restrict__ o_ex = nullptr,
const float* __restrict__ ml_ex = nullptr,
const int* __restrict__ nextra = nullptr, int E = 0) {
const int t = blockIdx.x, b = t / L, j = t % L, head = blockIdx.y * 4 + (threadIdx.x >> 6), d = threadIdx.x & 63;
const int idx = j * HQ + head;
PDL_TRIGGER();
KT_START();
BT(1, 0);
PDL_WAIT();
KT_WAITED(2);
BT(1, 1);
float gv;
if (gp != nullptr) {
const float* in = gp + (size_t)t * QKV + (HQ + 2 * HKV) * HD + head * HD + d;
const int npad = (gnp + 7) & ~7;
float s = 0.f;
for (int p0 = 0; p0 < gnp; p0 += 16) {
float w[16];
#pragma unroll
for (int i = 0; i < 16; i++) w[i] = p0 + i < gnp ? __ldcg(in + (size_t)(p0 + i) * gps) : 0.f;
#pragma unroll
for (int i = 0; i < 16; i++)
if (p0 + i < npad) s += w[i];
}
gv = __bfloat162float(__float2bfloat16_rn(s));
} else {
gv = __bfloat162float(qkv[(size_t)t * QKV + (HQ + 2 * HKV) * HD + head * HD + d]);
}
const size_t stride = (size_t)HQ * L, p0 = (size_t)b * nsplit * stride + idx;
float2 mle[4];
float ove[4];
int ne = 0;
if (o_ex != nullptr) {
ne = min(E, __ldcg(nextra + b) + 1);
#pragma unroll
for (int i = 0; i < 4; i++)
if (i < E) {
const size_t pi = ((size_t)b * E + i) * HQ + head;
mle[i] = __ldcg(reinterpret_cast<const float2*>(ml_ex + pi * 2));
ove[i] = __ldcg(o_ex + pi * HD + d);
}
}
float M = -INFINITY, den = 0.f, o = 0.f;
for (int s0 = 0; s0 < nsplit; s0 += CF2_CH) {
float2 ml[CF2_CH];
float ov[CF2_CH];
#pragma unroll
for (int i = 0; i < CF2_CH; i++) {
if (s0 + i < nsplit) {
const size_t pi = p0 + (size_t)(s0 + i) * stride;
ml[i] = *reinterpret_cast<const float2*>(ml_part + pi * 2);
ov[i] = o_part[pi * HD + d];
} else {
ml[i] = make_float2(-INFINITY, 0.f);
ov[i] = 0.f;
}
}
float mn = M;
#pragma unroll
for (int i = 0; i < CF2_CH; i++) mn = fmaxf(mn, ml[i].x);
if (mn != -INFINITY) {
const float a = exp2f(M - mn);
den *= a;
o *= a;
#pragma unroll
for (int i = 0; i < CF2_CH; i++) {
const float w = exp2f(ml[i].x - mn);
den += w * ml[i].y;
o += ml[i].x == -INFINITY ? 0.f : w * ov[i];
}
M = mn;
}
}
if (ne > 0) {
float mn = M;
#pragma unroll
for (int i = 0; i < 4; i++)
if (i < ne) mn = fmaxf(mn, mle[i].x);
if (mn != -INFINITY) {
const float a = exp2f(M - mn);
den *= a;
o *= a;
#pragma unroll
for (int i = 0; i < 4; i++)
if (i < ne && mle[i].x != -INFINITY) {
const float w = exp2f(mle[i].x - mn);
den += w * mle[i].y;
o += w * ove[i];
}
M = mn;
}
}
BT(1, 2);
o *= *v_scale / den;
float ss = o * o;
#pragma unroll
for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
__shared__ float s_ss[8];
if ((threadIdx.x & 31) == 0) s_ss[threadIdx.x >> 5] = ss;
__syncthreads();
ss = s_ss[(threadIdx.x >> 5) & ~1] + s_ss[((threadIdx.x >> 5) & ~1) + 1];
const float r = rsqrtf(ss / HD + 1e-5f);
out[(size_t)t * HQ * HD + head * HD + d] = __float2bfloat16(o * r / (1.f + expf(-gv)));
BT(1, 3);
KT_END(2);
}

void prep(torch::Tensor qkv, int64_t nparts, torch::Tensor qkv16, torch::Tensor pos, torch::Tensor cache_loc,
torch::Tensor inv_freq, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q8, torch::Tensor kc,
torch::Tensor vc, bool rope, std::vector<int64_t> prefetch, int64_t cblocks, c10::optional<torch::Tensor> sig,
int64_t sig_target, c10::optional<torch::Tensor> rst) {
auto stream = c10::cuda::getCurrentCUDAStream();
PrefetchList pf = {};
for (int r = 0; r < 3 && 2 * r + 1 < (int)prefetch.size(); r++) {
pf.p[r] = reinterpret_cast<const char*>(prefetch[2 * r]);
pf.n[r] = (unsigned long long)prefetch[2 * r + 1];
pf.total += pf.n[r];
}
const bool parts = qkv.scalar_type() == torch::kFloat32;
const int T = pos.size(0);
TORCH_CHECK(cblocks != 6 || (parts && nparts == 4 && !sig.has_value()), "prep: cblocks 6 needs 4 partials and no sig");
TORCH_CHECK(cblocks != 25 || (parts && nparts != 0 && std::abs(nparts) <= PREP_FT_NP && !sig.has_value()),
"prep: cblocks 25 needs 1 to PREP_FT_NP partials and no sig");
auto* k = parts ? (cblocks == 6 ? prep_g4_kernel : cblocks == 25 ? prep_ft_kernel : prep_kernel<true>) : prep_kernel<false>;
if (cblocks == 25) cblocks = 9;
launch_pdl(k, dim3(T, parts ? (int)cblocks : 5), dim3(128), 0, stream, 1, (const void*)qkv.data_ptr(), (int)nparts, (size_t)T * QKV,
reinterpret_cast<__nv_bfloat16*>(qkv16.data_ptr()), (const int64_t*)pos.data_ptr<int64_t>(),
(const int64_t*)cache_loc.data_ptr<int64_t>(), (const float*)inv_freq.data_ptr<float>(),
(const float*)k_scale.data_ptr<float>(), (const float*)v_scale.data_ptr<float>(),
reinterpret_cast<uint8_t*>(q8.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()),
reinterpret_cast<uint8_t*>(vc.data_ptr()), rope ? 1 : 0, pf,
sig.has_value() ? sig->data_ptr<int>() : (int*)nullptr, (int)sig_target,
rst.has_value() ? rst->data_ptr<int>() : (int*)nullptr, rst.has_value() ? (int)rst->numel() : 0);
if (pf.total) launch_pdl(l2pf_kernel, dim3(132), dim3(L2PF_THREADS), 0, stream, 1, pf);
}

#define WG_LAZY 8.f

extern __shared__ __align__(128) unsigned char smem[];

#define WS_STAGES 4
#define WS_PW 2
#define WS_ROWS 1
#define WS_SW128 1
#define WS_PVT 0
struct WsSmem {
static constexpr int STAGES = WS_STAGES;
static constexpr int KSTAGE = HKV * KT * HD;
static constexpr int VTHEAD = KT * HD + 512;
static constexpr int VSTAGE = WS_PVT == 1 ? HKV * VTHEAD : WS_PVT == 2 ? KT * HKV * HD + HKV * VTHEAD : KT * HKV * HD;
static constexpr int VTOFF = WS_PVT == 2 ? KSTAGE + KT * HKV * HD : KSTAGE;
static __host__ __device__ constexpr int rawrow(int key) { return WS_PVT == 1 ? (key < 32 ? key * 128 : VTHEAD + (key - 32) * 128) : key * 128; }
static constexpr int STAGE = KSTAGE + VSTAGE;
static constexpr int V16BYTES = WS_PVT ? 0 : 2 * HKV * KT * HD * 2;
static constexpr int QBYTES = HKV * 64 * HD;
static constexpr int ONES = (STAGES * STAGE + V16BYTES + QBYTES + 2 * STAGES * 8 + 127) / 128 * 128;
static constexpr int bytes = ONES + 256;
};

#define WS_PIPE 0
#define WS_EARLY 1
#define WS_F8PV 1
#define WS_F8H2 0
#define WS_PTRAW 1
#define WS_PVASYNC 0
#define WS_PCHK 0
struct ClPart { static constexpr int OSTR = 68; static constexpr int OBYTES = 2 * 64 * OSTR * 4; };
#define CLT(k) do {} while (0)
template <int CL>
__device__ __forceinline__ void cl_merge(uint32_t sbase, int b, const __nv_bfloat16* __restrict__ qkv16,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out) {
constexpr int L = 8, R = (128 + CL - 1) / CL, NR = (R * 16 + 319) / 320;
const int tid = threadIdx.x, p = tid & 15;
uint32_t j;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(j));
uint2 gw[NR];
const float vs = *v_scale;
#pragma unroll
for (int k = 0; k < NR; k++) {
const int rr = (tid >> 4) + k * (blockDim.x >> 4), row = (int)j * R + rr;
if (rr < R && row < 128) {
const int h = row >> 6, r = row & 63, t = b * L + (r >> 3), head = h * GROUP + (r & 7);
gw[k] = *reinterpret_cast<const uint2*>(qkv16 + (size_t)t * QKV + (HQ + 2 * HKV) * HD + head * HD + 4 * p);
}
}
CLT(1);
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
CLT(2);
#pragma unroll
for (int k = 0; k < NR; k++) {
const int rr = (tid >> 4) + k * (blockDim.x >> 4), row = (int)j * R + rr;
if (!(rr < R && row < 128)) break;
const int h = row >> 6, r = row & 63;
const uint32_t oaddr = sbase + ((h * 64 + r) * ClPart::OSTR + 4 * p) * 4, maddr = sbase + ClPart::OBYTES + (h * 64 + r) * 8;
float2 ml[CL];
float4 ov[CL];
#pragma unroll
for (int c = 0; c < CL; c++) {
uint32_t pm;
asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(pm) : "r"(maddr), "r"(c));
asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];" : "=f"(ml[c].x), "=f"(ml[c].y) : "r"(pm));
}
#pragma unroll
for (int c = 0; c < CL; c++) {
uint32_t pa;
asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(pa) : "r"(oaddr), "r"(c));
asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(ov[c].x), "=f"(ov[c].y), "=f"(ov[c].z), "=f"(ov[c].w) : "r"(pa));
}
float M = -INFINITY;
#pragma unroll
for (int c = 0; c < CL; c++) M = fmaxf(M, ml[c].x);
float den = 0.f;
float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < CL; c++) {
const bool live = ml[c].x != -INFINITY;
const float w = live ? exp2f(ml[c].x - M) : 0.f;
den += w * ml[c].y;
o.x += live ? w * ov[c].x : 0.f; o.y += live ? w * ov[c].y : 0.f;
o.z += live ? w * ov[c].z : 0.f; o.w += live ? w * ov[c].w : 0.f;
}
const float sc = vs / den;
o.x *= sc; o.y *= sc; o.z *= sc; o.w *= sc;
float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
#pragma unroll
for (int kk = 8; kk > 0; kk >>= 1) ss += __shfl_xor_sync(0xFFFFu << (tid & 16), ss, kk);
const float rn = rsqrtf(ss / 64 + 1e-5f);
const int token = r >> 3, head = h * GROUP + (r & 7), t = b * L + token;
const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[k].x));
const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[k].y));
const __nv_bfloat162 r01 = __floats2bfloat162_rn(o.x * rn / (1.f + __expf(-g01.x)), o.y * rn / (1.f + __expf(-g01.y)));
const __nv_bfloat162 r23 = __floats2bfloat162_rn(o.z * rn / (1.f + __expf(-g23.x)), o.w * rn / (1.f + __expf(-g23.y)));
uint2 res;
res.x = *reinterpret_cast<const uint32_t*>(&r01);
res.y = *reinterpret_cast<const uint32_t*>(&r23);
*reinterpret_cast<uint2*>(out + (size_t)t * HQ * HD + head * HD + 4 * p) = res;
}
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
CLT(3);
}

template <bool BAL, int CL = 0>
__global__ void __launch_bounds__(256 + 32 * WS_PW, 2) attend_ws_kernel(
const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
const int* __restrict__ page_table, int max_pages, int pshift, const int* __restrict__ seq_lens, int window,
float scale_log2, int split_keys, float* __restrict__ o_part, float* __restrict__ ml_part, int nsplit,
const __nv_bfloat16* __restrict__ qkv16 = nullptr, const float* __restrict__ v_scale = nullptr,
__nv_bfloat16* __restrict__ cl_out = nullptr, unsigned* __restrict__ mctr = nullptr) {
using SM = WsSmem;
constexpr int L = 8, STAGES = SM::STAGES;
static_assert(CL == 0 || (WS_F8PV && !WS_PIPE && !BAL && STAGES * SM::STAGE >= ClPart::OBYTES + 128 * 8),
"cluster merge: the default verify path, partials in the ring");
const int pmask = (1 << pshift) - 1;
extern __shared__ __align__(128) unsigned char smem[];
const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
SplitRange sr;
if constexpr (CL > 0) {
CLT(0);
sr.ok = true;
sr.b = blockIdx.y;
sr.j = blockIdx.x;
sr.seq = seq_lens[sr.b];
const int lo_ = max(0, sr.seq - window + 1), nt = (sr.seq + L - lo_ + KT - 1) / KT;
sr.k0 = lo_ + KT * (sr.j * nt / CL);
sr.k1 = min(sr.seq + L, lo_ + KT * ((sr.j + 1) * nt / CL));
sr.mark = nsplit;
sr.n = CL;
} else {
sr = split_range<L, BAL>(seq_lens, window, split_keys, nsplit);
}
const bool trig_late = WS_TRIG_LATE && CL == 0 && gridDim.y == 1;
if (!trig_late) PDL_TRIGGER();
KT_START();
WST(0);
if (threadIdx.x == 0) { VST(0); VST_SM(); }
if (!sr.ok) return;
const int b = sr.b, split = sr.j;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int seq = sr.seq;
const int kv_len = seq + L;
const int lo = window ? max(0, seq - window + 1) : 0;
const int k0 = sr.k0, k1 = sr.k1;
if (CL == 0 && tid < HQ * L)
for (int sl = sr.mark; sl < nsplit; sl++) {
float* ml = ml_part + (((size_t)b * nsplit + sl) * HQ * L + tid) * 2;
ml[0] = -INFINITY;
ml[1] = 0.f;
}
if (k0 >= k1) {
PDL_WAIT();
if constexpr (CL > 0) {
if (tid < 128)
asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(sbase + ClPart::OBYTES + tid * 8), "f"(-INFINITY), "f"(0.f) : "memory");
cl_merge<CL>(sbase, b, qkv16, v_scale, cl_out);
return;
}
if (tid < HQ * L) {
float* ml = ml_part + (((size_t)b * nsplit + split) * HQ * L + tid) * 2;
ml[0] = -INFINITY;
ml[1] = 0.f;
}
if (mctr != nullptr) ws_merge(mctr, b, split, sr.n, nsplit, o_part, ml_part, qkv16, v_scale, cl_out, 0, blockDim.x,
reinterpret_cast<float*>(smem));
return;
}
const int ntile = (k1 - k0 + KT - 1) / KT;
const uint32_t v16 = sbase + STAGES * SM::STAGE;
const uint32_t qs0 = v16 + SM::V16BYTES;
const uint32_t full0 = qs0 + SM::QBYTES, empty0 = full0 + STAGES * 8;
if (tid == 0) {
#pragma unroll
for (int s = 0; s < STAGES; s++) {
mbar_init(full0 + 8 * s, 32 * WS_PW);
mbar_init(empty0 + 8 * s, 8);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();

if (warp >= 8) {
const int* pt = page_table + (size_t)b * max_pages;
auto row_of = [&](int kpos) { return (int)__ldg(pt + (kpos >> pshift)); };
constexpr int AHEAD = 3;
int ra[AHEAD], rb[AHEAD];
#pragma unroll
for (int a = 0; a < AHEAD; a++) {
const int kt = k0 + a * KT;
ra[a] = a < ntile ? row_of(min(kt + lane, k1 - 1)) : 0;
rb[a] = a < ntile ? row_of(min(kt + lane + 32, k1 - 1)) : 0;
}
const int kl = lane & 7, sg = lane >> 3;
bool waited = !WS_EARLY;
static_assert(WS_ROWS && WS_SW128 && AHEAD == 3, "WS_PTRAW: the default gather layout, three page slots");
auto tile = [&](int t, int& pa, int& pb) {
const int s = t % STAGES;
if (!waited && min(k1, k0 + (t + 1) * KT) > seq) {
PDL_WAIT();
waited = true;
if (warp == 8 && lane == 0) VST(10);
}
const int ktc = k0 + t * KT;
const int cra = (pa << pshift) + (min(ktc + lane, k1 - 1) & pmask);
const int crb = (pb << pshift) + (min(ktc + lane + 32, k1 - 1) & pmask);
if (t + AHEAD < ntile) {
const int kt = ktc + AHEAD * KT;
pa = row_of(min(kt + lane, k1 - 1));
pb = row_of(min(kt + lane + 32, k1 - 1));
}
if (t >= STAGES) mbar_wait(empty0 + 8 * s, ((t / STAGES) - 1) & 1);
const uint32_t st = sbase + s * SM::STAGE;
const int r4 = lane >> 3, s8 = lane & 7;
#pragma unroll
for (int j = (warp - 8) * (16 / WS_PW); j < (warp - 7) * (16 / WS_PW); j++) {
const int key = 4 * j + r4;
const int row = __shfl_sync(0xffffffffu, j < 8 ? cra : crb, key & 31);
const size_t off = (size_t)row * (HKV * HD) + s8 * 16;
cp16(st + key * 128 + ((s8 ^ (key & 7)) << 4), kc + off);
cp16(st + SM::KSTAGE + key * 128 + ((s8 ^ (key & 7)) << 4), vc + off);
}
cp_mbar_arrive(full0 + 8 * s);
};
for (int t = 0; t < ntile; t += 3) {
tile(t, ra[0], rb[0]);
if (t + 1 < ntile) tile(t + 1, ra[1], rb[1]);
if (t + 2 < ntile) tile(t + 2, ra[2], rb[2]);
}
(void)kl; (void)sg;
cp_wait<0>();
if (warp == 8 && lane == 0) VST(11);
if constexpr (CL > 0) cl_merge<CL>(sbase, b, qkv16, v_scale, cl_out);
return;
}
PDL_WAIT();
KT_WAITED(3);
WST(1);
if (threadIdx.x == 0) VST(1);

const int h = warp >> 2, mt = warp & 3, wtid = tid & 127;
const uint32_t qs = qs0 + h * (64 * HD);
#pragma unroll
for (int i = 0; i < 2; i++) {
const int pc = wtid + 128 * i, r = pc >> 2, kb = pc & 3;
const uint8_t* src = q8 + (((size_t)b * L + r / 8) * HQ + h * GROUP + r % 8) * HD + kb * 16;
cp16(qs + (kb * 8 + (r >> 3)) * 128 + (r & 7) * 16, src);
}
cp_commit();
cp_wait<0>();
if (tid == 0) VST(2);
if (trig_late) PDL_TRIGGER();
const int pa = seq + (mt * 16 + g) / 8, pb = seq + (mt * 16 + g + 8) / 8;
const int loa = window ? pa - window + 1 : 0, lob = window ? pb - window + 1 : 0;
float m_a = -1e30f, m_b = -1e30f, l_a = 0.f, l_b = 0.f;
float acc[32];
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
float lsum[4] = {0.f, 0.f, 0.f, 0.f};
const uint32_t my_v16 = v16 + h * (2 * KT * HD * 2);
static_assert(WS_SW128 && !WS_PIPE && !(WS_PVT && (WS_PVASYNC || WS_PCHK || WS_F8H2 || !WS_PTRAW)), "WS_F8PV reads the 128B-swizzled stages in the sequential loop");
asm volatile("st.shared.v2.u32 [%0], {%1, %1};" :: "r"(my_v16 + (wtid >> 6) * 8192 + 4096 + (wtid & 63) * 8), "r"(0x38383838u) : "memory");
for (int tile = 0; tile < ntile; tile++) {
const int stage = tile % STAGES;
mbar_wait(full0 + 8 * stage, (tile / STAGES) & 1);
if (tid == 0 && tile == 0) VST(3);
if (tid == 0 && tile == ntile - 1) VST(4);
const uint32_t st = sbase + stage * SM::STAGE;
const uint32_t vbuf = my_v16 + (tile & 1) * (KT * HD * 2);
const unsigned char* vs8 = smem + stage * SM::STAGE + SM::KSTAGE;
{
const int vwq = warp & 3, vw = lane >> 2, vq = lane & 3;
const uint32_t vsrc = sbase + stage * SM::STAGE + SM::KSTAGE + (16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128;
(void)vs8;
#pragma unroll
for (int u = 0; u < 2; u++) {
uint32_t r[4];
ldsm_x4_t2(r, vsrc + (((4 * h + 2 * u + (lane >> 4)) ^ (lane & 7)) << 4));
const uint32_t wv[4] = {__byte_perm(r[0], r[1], 0x6420), __byte_perm(r[0], r[1], 0x7531),
__byte_perm(r[2], r[3], 0x6420), __byte_perm(r[2], r[3], 0x7531)};
#pragma unroll
for (int e = 0; e < 4; e++) {
const int n = 32 * u + 16 * (e >> 1) + 2 * vw + (e & 1);
asm volatile("st.shared.b32 [%0], %1;" :: "r"(vbuf + n * 64 + ((vwq ^ ((n >> 1) & 3)) << 4) + 4 * vq), "r"(wv[e]) : "memory");
}
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
bar_sync(1 + h, 128);
float s[32];
#pragma unroll
for (int i = 0; i < 32; i++) {
s[i] = 0.f;
keepf(s[i]);
}
const uint32_t kbase_s = st + h * (KT * HD);
wg_fence();
wg_qk_ss(s, wg_desc(qs), wg_desc_sw128(st + h * 64));
wg_qk_ss(s, wg_desc(qs + 2 * 1024), wg_desc_sw128(st + h * 64 + 32));
wg_commit_wait();
#pragma unroll
for (int i = 0; i < 32; i++) keepf(s[i]);
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * stage);
const int kbase = k0 + tile * KT;
if (kbase < lo + L || kbase + KT > seq) {
#pragma unroll
for (int n = 0; n < 8; n++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int kp = kbase + n * 8 + 2 * q + (i & 1);
const int pq = i >= 2 ? pb : pa, lq = i >= 2 ? lob : loa;
if (kp >= k1 || kp > pq || kp < lq) s[4 * n + i] = -INFINITY;
}
}
uint32_t pf[4][4];
{
auto rescale = [&]() {
float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
for (int n = 0; n < 8; n++) {
mx_a = fmaxf(mx_a, fmaxf(s[4 * n], s[4 * n + 1]));
mx_b = fmaxf(mx_b, fmaxf(s[4 * n + 2], s[4 * n + 3]));
}
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, o));
mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, o));
}
mx_a *= scale_log2;
mx_b *= scale_log2;
if (mx_a > m_a + WG_LAZY) {
const float ca = ex2f(m_a - mx_a);
m_a = mx_a;
l_a *= ca;
lsum[0] *= ca;
lsum[1] *= ca;
#pragma unroll
for (int n = 0; n < 8; n++) { acc[4 * n] *= ca; acc[4 * n + 1] *= ca; }
}
if (mx_b > m_b + WG_LAZY) {
const float cb = ex2f(m_b - mx_b);
m_b = mx_b;
l_b *= cb;
lsum[2] *= cb;
lsum[3] *= cb;
#pragma unroll
for (int n = 0; n < 8; n++) { acc[4 * n + 2] *= cb; acc[4 * n + 3] *= cb; }
}
};
rescale();
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
float pv[16];
#pragma unroll
for (int i = 0; i < 16; i++) {
pv[i] = ex2f(fmaf(s[16 * kk + i], scale_log2, (i & 2) ? -m_b : -m_a));
}
pf[kk][0] = e4m3x4(pv[0], pv[1], pv[4], pv[5]);
pf[kk][1] = e4m3x4(pv[2], pv[3], pv[6], pv[7]);
pf[kk][2] = e4m3x4(pv[8], pv[9], pv[12], pv[13]);
pf[kk][3] = e4m3x4(pv[10], pv[11], pv[14], pv[15]);
}
}
#pragma unroll
for (int i = 0; i < 32; i++) keepf(acc[i]);
#pragma unroll
for (int kk = 0; kk < 4; kk++)
#pragma unroll
for (int i = 0; i < 4; i++) keepu(pf[kk][i]);
wg_fence();
wg_pv72(acc, lsum, pf[0], wg_desc_sw64(vbuf));
wg_pv72(acc, lsum, pf[1], wg_desc_sw64(vbuf) + 2);
wg_commit_wait();
#pragma unroll
for (int i = 0; i < 32; i++) keepf(acc[i]);
#pragma unroll
for (int i = 0; i < 4; i++) keepf(lsum[i]);
#pragma unroll
for (int kk = 0; kk < 4; kk++)
#pragma unroll
for (int i = 0; i < 4; i++) keepu(pf[kk][i]);
}
WST(2);
if (tid == 0) VST(5);
l_a = lsum[0];
l_b = lsum[2];
const int ra = mt * 16 + g, rb = ra + 8;
if constexpr (CL > 0) {
asm volatile("bar.sync 4, 256;" ::: "memory");
const uint32_t oa = sbase + ((h * 64 + ra) * ClPart::OSTR) * 4, ob = sbase + ((h * 64 + rb) * ClPart::OSTR) * 4;
#pragma unroll
for (int n = 0; n < 8; n++) {
asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(oa + (n * 8 + 2 * q) * 4), "f"(acc[4 * n]), "f"(acc[4 * n + 1]) : "memory");
asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(ob + (n * 8 + 2 * q) * 4), "f"(acc[4 * n + 2]), "f"(acc[4 * n + 3]) : "memory");
}
if (q == 0) {
asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(sbase + ClPart::OBYTES + (h * 64 + ra) * 8),
"f"(m_a <= -1e29f ? -INFINITY : m_a), "f"(l_a) : "memory");
asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(sbase + ClPart::OBYTES + (h * 64 + rb) * 8),
"f"(m_b <= -1e29f ? -INFINITY : m_b), "f"(l_b) : "memory");
}
cl_merge<CL>(sbase, b, qkv16, v_scale, cl_out);
return;
}
const size_t base = ((size_t)b * nsplit + split) * HQ * L;
{
const int idx = (ra / 8) * HQ + h * GROUP + ra % 8;
float* o = o_part + (base + idx) * HD;
#pragma unroll
for (int n = 0; n < 8; n++) WS_PST(o + n * 8 + 2 * q, make_float2(acc[4 * n], acc[4 * n + 1]));
if (q == 0) { ml_part[(base + idx) * 2] = m_a <= -1e29f ? -INFINITY : m_a; ml_part[(base + idx) * 2 + 1] = l_a; }
}
{
const int idx = (rb / 8) * HQ + h * GROUP + rb % 8;
float* o = o_part + (base + idx) * HD;
#pragma unroll
for (int n = 0; n < 8; n++) WS_PST(o + n * 8 + 2 * q, make_float2(acc[4 * n + 2], acc[4 * n + 3]));
if (q == 0) { ml_part[(base + idx) * 2] = m_b <= -1e29f ? -INFINITY : m_b; ml_part[(base + idx) * 2 + 1] = l_b; }
}
if (tid == 0) VST(6);
if (mctr != nullptr) ws_merge(mctr, b, split, sr.n, nsplit, o_part, ml_part, qkv16, v_scale, cl_out, 5, 256,
reinterpret_cast<float*>(smem));
KT_END(3);
}

extern __shared__ __align__(128) unsigned char smem[];

extern __shared__ __align__(128) unsigned char smem[];

extern __shared__ __align__(128) unsigned char smem[];

#define COMBINE_FEW_MIN_T 8
#define ATTN_WS 1

extern __shared__ __align__(128) unsigned char smem[];

template <int L>
void attend_l(const uint8_t* q8, const uint8_t* kc, const uint8_t* vc, const int* pt, int max_pages, int pshift,
const int* seq_lens, int window, float scale_log2, int split_keys, float* o_part, float* ml_part,
int nsplit, int B, cudaStream_t stream) {
using SM = AttnSmem<L>;
static bool init = false;
if (!init) {
cudaFuncSetAttribute(attend_kernel<L>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM::bytes);
cudaFuncSetAttribute(attend1_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::bytes);
cudaFuncSetAttribute(attend1_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::bytes);
cudaFuncSetAttribute(attend1_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::bytes);
cudaFuncSetAttribute(attend1_kernel<true, true, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::fl_bytes);
cudaFuncSetAttribute(attend1_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::bytes);
cudaFuncSetAttribute(attend_ws_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, WsSmem::bytes);
cudaFuncSetAttribute(attend_ws_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, WsSmem::bytes);
init = true;
}
TORCH_CHECK(split_keys > 0 || B <= 32, "attend: balanced splits for up to 32 requests");
const int ctas = split_keys < 0 ? ((-split_keys >> 29) & 1 ? -split_keys & 0xFFFF : -split_keys) : 0;
dim3 grid(split_keys < 0 ? (ctas + B - 1) / B + 1 : nsplit, B);
if (L == 8 && ATTN_WS) {
launch_pdl(split_keys < 0 ? attend_ws_kernel<true> : attend_ws_kernel<false>, grid, dim3(256 + 32 * WS_PW), WsSmem::bytes, stream, 1, q8, kc, vc, pt, max_pages, pshift, seq_lens,
window, scale_log2, split_keys, o_part, ml_part, nsplit, (const __nv_bfloat16*)nullptr, (const float*)nullptr,
(__nv_bfloat16*)nullptr, (unsigned*)nullptr);
return;
}
if (L == 1) {
const bool flat = split_keys < 0 && pshift == 0 && ((-split_keys >> 29) & 1);
auto a1 = flat ? attend1_kernel<true, true, 0, true>
: split_keys < 0 ? (pshift == 0 ? attend1_kernel<true, true> : attend1_kernel<false, true>)
: (pshift == 0 ? attend1_kernel<true, false> : attend1_kernel<false, false>);
launch_pdl(a1, grid, dim3(256), flat ? A1Smem<0>::fl_bytes : A1Smem<0>::bytes, stream, 1, q8, kc, vc, pt, max_pages, pshift, seq_lens,
window, scale_log2, split_keys, o_part, ml_part, nsplit, (const __nv_bfloat16*)nullptr,
(const float*)nullptr, (__nv_bfloat16*)nullptr, (unsigned*)nullptr, FqArgs{}, StealArgs{});
return;
}
launch_pdl(attend_kernel<L>, grid, dim3(256), SM::bytes, stream, 1, q8, kc, vc, pt, max_pages, pshift, seq_lens, window,
scale_log2, split_keys, o_part, ml_part, nsplit);
}

struct Fused1Extra {
static constexpr int Q8 = HQ * HD;
static constexpr int KV8 = 2 * HKV * HD;
static constexpr int bytes = Q8 + KV8 + 16;
};
template <bool PARTS>
__global__ void __launch_bounds__(256, A1_BLOCKS) attend1_fused_kernel(
const void* __restrict__ qkv_in, int nparts, size_t pstride, const int64_t* __restrict__ pos, const int64_t* __restrict__ cache_loc,
const float* __restrict__ inv_freq, const float* __restrict__ k_scale, const float* __restrict__ v_scale,
uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ page_table, int max_pages, int pshift,
const int* __restrict__ seq_lens, int window, int rope, float scale_log2, int split_keys, float* __restrict__ o_part,
float* __restrict__ ml_part, int nsplit, int* __restrict__ counters, __nv_bfloat16* __restrict__ out) {
using SM = AttnSmem<1>;
using EX = Fused1Extra;
constexpr int NT = 256, STAGES = SM::STAGES, KSUB = 4;
const int pmask = (1 << pshift) - 1;
extern __shared__ __align__(16) unsigned char smem[];
const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
uint8_t* q8s = smem + SM::bytes;
uint8_t* kv8s = q8s + EX::Q8;
int* s_ticket = reinterpret_cast<int*>(kv8s + EX::KV8);
const int b = blockIdx.y, split = blockIdx.x;
PDL_TRIGGER();
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int h = warp & 1, ksl = warp >> 1;
const int seq = seq_lens[b];
const int kv_len = seq + 1;
const int lo = window ? max(0, seq - window + 1) : 0;
const int k0 = lo + split * split_keys;
const int k1 = min(kv_len, k0 + split_keys);
const bool any = k0 < k1;
const int ntile = any ? (k1 - k0 + KT - 1) / KT : 0;
const int* pt = page_table + (size_t)b * max_pages;
const uint32_t pring = sbase + STAGES * 2 * SM::KBYTES + SM::V16BYTES;
const int* pring_p = reinterpret_cast<const int*>(smem + STAGES * 2 * SM::KBYTES + SM::V16BYTES);
auto issue_pages = [&](int tile) {
if (tile < ntile && tid < SM::PENT) {
const int first = (k0 + tile * KT) >> pshift;
const int last = (min(k1, k0 + tile * KT + KT) - 1) >> pshift;
const int e = first + tid;
if (e <= last) {
const uint32_t dst = pring + (tile % SM::PRING) * SM::PBYTES + tid * 4;
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(pt + e));
}
}
};
const int my_key = tid >> 3, my_seg = tid & 7;
const uint8_t* kseg = kc + my_seg * 16;
const uint8_t* vseg = vc + my_seg * 16;
const uint32_t my_dst = sbase + my_key * SM::KROW + my_seg * 16;
auto issue_kv = [&](int tile) {
if (tile < ntile) {
const uint32_t kdst = my_dst + (tile % STAGES) * 2 * SM::KBYTES;
const int* ring = pring_p + (tile % SM::PRING) * (SM::PBYTES / 4);
const int kt0 = k0 + tile * KT, first = kt0 >> pshift;
#pragma unroll
for (int r = 0; r < 2; r++) {
const int kpos = min(kt0 + my_key + 32 * r, k1 - 1);
const uint32_t prow = (uint32_t)((ring[(kpos >> pshift) - first] << pshift) + (kpos & pmask));
const size_t off = (size_t)prow * (HKV * HD);
cp16(kdst + 32 * r * SM::KROW, kseg + off);
cp16(kdst + 32 * r * SM::KROW + SM::KBYTES, vseg + off);
}
}
};
#pragma unroll
for (int s = 0; s < SM::PAHEAD; s++) issue_pages(s);
cp_commit();
cp_wait<0>();
__syncthreads();
#pragma unroll
for (int s = 0; s < STAGES - 1; s++) {
issue_kv(s);
cp_commit();
}
PDL_WAIT();
{
const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(qkv_in) + (size_t)b * QKV;
const float* prow = reinterpret_cast<const float*>(qkv_in) + (size_t)b * QKV;
const float p = (float)pos[b];
#pragma unroll
for (int it = 0; it < 3; it++) {
const int pi = tid + NT * it;
if (pi >= 640) break;
const int col = 2 * pi;
float x0, x1;
if constexpr (PARTS) {
x0 = 0.f;
x1 = 0.f;
#pragma unroll 4
for (int pp = 0; pp < nparts; pp++) {
const float2 v = *reinterpret_cast<const float2*>(prow + pp * pstride + col);
x0 += v.x;
x1 += v.y;
}
x0 = __bfloat162float(__float2bfloat16(x0));
x1 = __bfloat162float(__float2bfloat16(x1));
} else {
const __nv_bfloat162 hv = *reinterpret_cast<const __nv_bfloat162*>(row + col);
x0 = __bfloat162float(hv.x);
x1 = __bfloat162float(hv.y);
}
const bool is_v = pi >= 576;
if (!is_v) {
float ss = x0 * x0 + x1 * x1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float r = rsqrtf(ss / HD + 1e-5f);
x0 *= r;
x1 *= r;
if (rope) {
float sn, cs;
sincosf(p * inv_freq[pi & 31], &sn, &cs);
const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
x0 = y0;
x1 = y1;
}
}
if (pi < 512) {
reinterpret_cast<uint16_t*>(q8s)[pi] = (uint16_t)to_e4m3(x0) | ((uint16_t)to_e4m3(x1) << 8);
} else {
const float sc = 1.f / (is_v ? *v_scale : *k_scale);
reinterpret_cast<uint16_t*>(kv8s)[pi - 512] = (uint16_t)to_e4m3(x0 * sc) | ((uint16_t)to_e4m3(x1 * sc) << 8);
}
}
}
__syncthreads();
if (any && k1 == kv_len && tid < 16) {
const size_t dst = (size_t)cache_loc[b] * HKV * HD + (tid & 7) * 16;
*reinterpret_cast<uint4*>((tid < 8 ? kc : vc) + dst) = *reinterpret_cast<const uint4*>(kv8s + (tid >> 3) * 128 + (tid & 7) * 16);
}
float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
float acc[4][4];
#pragma unroll
for (int d = 0; d < 4; d++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[d][i] = 0.f;
if (any) {
uint32_t qb[2][2];
{
const uint8_t* qrow = q8s + (h * GROUP + g) * HD;
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
qb[kk][0] = *reinterpret_cast<const uint32_t*>(qrow + kk * 32 + 4 * q);
qb[kk][1] = *reinterpret_cast<const uint32_t*>(qrow + kk * 32 + 16 + 4 * q);
}
}
const uint32_t v16 = sbase + STAGES * 2 * SM::KBYTES;
__half* v16p = reinterpret_cast<__half*>(smem + STAGES * 2 * SM::KBYTES);
for (int tile = 0; tile < ntile; tile++) {
const int stage = tile % STAGES;
cp_wait<STAGES - 2>();
__syncthreads();
issue_pages(tile + SM::PAHEAD);
issue_kv(tile + STAGES - 1);
cp_commit();
unsigned char* ks = smem + stage * 2 * SM::KBYTES;
unsigned char* vs8 = ks + SM::KBYTES;
const int jn = seq - (k0 + tile * KT);
if (jn >= 0 && jn < KT) {
if (tid < 16)
*reinterpret_cast<uint4*>((tid < 8 ? ks : vs8) + jn * SM::KROW + (tid & 7) * 16) =
*reinterpret_cast<const uint4*>(kv8s + (tid >> 3) * 128 + (tid & 7) * 16);
__syncthreads();
}
#pragma unroll
for (int s = tid; s < KT * 8; s += NT) {
const int key = s >> 3, seg = s & 7;
const uint4 raw = *reinterpret_cast<const uint4*>(vs8 + key * SM::KROW + seg * 16);
const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
uint32_t hv[8];
#pragma unroll
for (int i = 0; i < 4; i++) {
__half2_raw lo2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[i] & 0xFFFF), __NV_E4M3);
__half2_raw hi2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[i] >> 16), __NV_E4M3);
hv[2 * i] = *reinterpret_cast<uint32_t*>(&lo2);
hv[2 * i + 1] = *reinterpret_cast<uint32_t*>(&hi2);
}
__half* dst = v16p + ((size_t)(seg >> 2) * SM::V16HEAD + (size_t)key * SM::V16ROW) + (seg & 3) * 16;
reinterpret_cast<uint4*>(dst)[0] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
reinterpret_cast<uint4*>(dst)[1] = make_uint4(hv[4], hv[5], hv[6], hv[7]);
}
float sc[4] = {0.f, 0.f, 0.f, 0.f};
{
const unsigned char* kra = ks + (ksl * 16 + g) * SM::KROW + h * HD;
const unsigned char* krb = kra + 8 * SM::KROW;
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
uint32_t a[4];
a[0] = *reinterpret_cast<const uint32_t*>(kra + kk * 32 + 4 * q);
a[1] = *reinterpret_cast<const uint32_t*>(krb + kk * 32 + 4 * q);
a[2] = *reinterpret_cast<const uint32_t*>(kra + kk * 32 + 16 + 4 * q);
a[3] = *reinterpret_cast<const uint32_t*>(krb + kk * 32 + 16 + 4 * q);
mma_fp8(sc, a, qb[kk][0], qb[kk][1]);
}
}
const int kbase = k0 + tile * KT + ksl * 16;
#pragma unroll
for (int i = 0; i < 4; i++) sc[i] *= scale_log2;
if (kbase + 16 > k1) {
if (kbase + g >= k1) { sc[0] = -INFINITY; sc[1] = -INFINITY; }
if (kbase + g + 8 >= k1) { sc[2] = -INFINITY; sc[3] = -INFINITY; }
}
float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
}
mx0 = fmaxf(mx0, m0);
mx1 = fmaxf(mx1, m1);
if (__any_sync(0xffffffffu, mx0 != m0 || mx1 != m1)) {
const float c0 = ex2f(m0 - mx0), c1 = ex2f(m1 - mx1);
l0 *= c0;
l1 *= c1;
#pragma unroll
for (int d = 0; d < 4; d++) {
acc[d][0] *= c0; acc[d][1] *= c1; acc[d][2] *= c0; acc[d][3] *= c1;
}
m0 = mx0;
m1 = mx1;
}
const float p0 = ex2f(sc[0] - m0), p1 = ex2f(sc[1] - m1), p2 = ex2f(sc[2] - m0), p3 = ex2f(sc[3] - m1);
l0 += p0 + p2;
l1 += p1 + p3;
const uint32_t pb0 = movtrans(pack_h2(p0, p1)), pb1 = movtrans(pack_h2(p2, p3));
__syncthreads();
#pragma unroll
for (int d = 0; d < 4; d++) {
const int mi = lane >> 3, r = lane & 7;
const int key = ksl * 16 + (mi >> 1) * 8 + r, dim = d * 16 + (mi & 1) * 8;
uint32_t va[4];
ldsm_x4_t2(va, v16 + ((uint32_t)h * SM::V16HEAD + (uint32_t)key * SM::V16ROW + dim) * 2);
mma_f16(acc[d], va, pb0, pb1);
}
}
cp_wait<0>();
}
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) {
l0 += __shfl_xor_sync(0xffffffffu, l0, o);
l1 += __shfl_xor_sync(0xffffffffu, l1, o);
}
__syncthreads();
float* park = reinterpret_cast<float*>(smem);
if (ksl > 0) {
float* dd = park + (((ksl - 1) * HKV + h) * 32 + lane) * 20;
dd[0] = m0; dd[1] = l0; dd[2] = m1; dd[3] = l1;
#pragma unroll
for (int d = 0; d < 4; d++)
#pragma unroll
for (int i = 0; i < 4; i++) dd[4 + d * 4 + i] = acc[d][i];
}
__syncthreads();
if (ksl == 0) {
#pragma unroll
for (int sl = 1; sl < KSUB; sl++) {
const float* dd = park + (((sl - 1) * HKV + h) * 32 + lane) * 20;
const float n0 = fmaxf(m0, dd[0]), n1 = fmaxf(m1, dd[2]);
const float a0 = exp2f(m0 - n0), b0 = exp2f(dd[0] - n0), a1 = exp2f(m1 - n1), b1 = exp2f(dd[2] - n1);
l0 = l0 * a0 + dd[1] * b0;
l1 = l1 * a1 + dd[3] * b1;
#pragma unroll
for (int d = 0; d < 4; d++) {
acc[d][0] = acc[d][0] * a0 + dd[4 + d * 4 + 0] * b0;
acc[d][1] = acc[d][1] * a1 + dd[4 + d * 4 + 1] * b1;
acc[d][2] = acc[d][2] * a0 + dd[4 + d * 4 + 2] * b0;
acc[d][3] = acc[d][3] * a1 + dd[4 + d * 4 + 3] * b1;
}
m0 = n0;
m1 = n1;
}
const size_t base = ((size_t)b * nsplit + split) * HQ;
const int ha = h * GROUP + 2 * q, hb = ha + 1;
#pragma unroll
for (int d = 0; d < 4; d++) {
o_part[(base + ha) * HD + d * 16 + g] = acc[d][0];
o_part[(base + hb) * HD + d * 16 + g] = acc[d][1];
o_part[(base + ha) * HD + d * 16 + g + 8] = acc[d][2];
o_part[(base + hb) * HD + d * 16 + g + 8] = acc[d][3];
}
if (g == 0) {
ml_part[(base + ha) * 2] = m0 <= -1e29f ? -INFINITY : m0;
ml_part[(base + ha) * 2 + 1] = l0;
ml_part[(base + hb) * 2] = m1 <= -1e29f ? -INFINITY : m1;
ml_part[(base + hb) * 2 + 1] = l1;
}
}
__threadfence();
__syncthreads();
if (tid == 0) *s_ticket = atomicAdd(counters + b, 1);
__syncthreads();
if (*s_ticket != nsplit - 1) return;
__threadfence();
const int head = tid >> 4, d0 = (tid & 15) * 4;
float M = -INFINITY, den = 0.f, o4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
for (int s = 0; s < nsplit; s++) {
const size_t pi = ((size_t)b * nsplit + s) * HQ + head;
const float2 ml = __ldcg(reinterpret_cast<const float2*>(ml_part + pi * 2));
const float4 ovr = __ldcg(reinterpret_cast<const float4*>(o_part + pi * HD + d0));
const float4 ov = ml.x == -INFINITY ? make_float4(0.f, 0.f, 0.f, 0.f) : ovr;
const float n = fmaxf(M, ml.x);
if (n != -INFINITY) {
const float a = exp2f(M - n), w = exp2f(ml.x - n);
den = den * a + w * ml.y;
o4[0] = o4[0] * a + w * ov.x; o4[1] = o4[1] * a + w * ov.y; o4[2] = o4[2] * a + w * ov.z; o4[3] = o4[3] * a + w * ov.w;
M = n;
}
}
const float f = *v_scale / den;
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 4; i++) {
o4[i] *= f;
ss += o4[i] * o4[i];
}
#pragma unroll
for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float rr = rsqrtf(ss / HD + 1e-5f);
const size_t goff = (size_t)b * QKV + (HQ + 2 * HKV) * HD + head * HD + d0;
float gv[4];
if constexpr (PARTS) {
float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
for (int pp = 0; pp < nparts; pp++) {
const float4 v = __ldcg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(qkv_in) + pp * pstride + goff));
a4.x += v.x; a4.y += v.y; a4.z += v.z; a4.w += v.w;
}
gv[0] = __bfloat162float(__float2bfloat16(a4.x));
gv[1] = __bfloat162float(__float2bfloat16(a4.y));
gv[2] = __bfloat162float(__float2bfloat16(a4.z));
gv[3] = __bfloat162float(__float2bfloat16(a4.w));
} else {
const __nv_bfloat16* gate = reinterpret_cast<const __nv_bfloat16*>(qkv_in) + goff;
#pragma unroll
for (int i = 0; i < 4; i++) gv[i] = __bfloat162float(gate[i]);
}
uint32_t pk[2];
#pragma unroll
for (int i = 0; i < 2; i++) {
const float g0 = gv[2 * i], g1 = gv[2 * i + 1];
__nv_bfloat162 r2 = __floats2bfloat162_rn(o4[2 * i] * rr / (1.f + expf(-g0)), o4[2 * i + 1] * rr / (1.f + expf(-g1)));
pk[i] = *reinterpret_cast<uint32_t*>(&r2);
}
*reinterpret_cast<uint2*>(out + (size_t)b * HQ * HD + head * HD + d0) = make_uint2(pk[0], pk[1]);
if (tid == 0) counters[b] = 0;
}

void attend_fused1(torch::Tensor qkv, int64_t nparts, torch::Tensor pos, torch::Tensor cache_loc, torch::Tensor inv_freq,
torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor kc, torch::Tensor vc,
torch::Tensor page_table, int64_t page, torch::Tensor seq_lens, int64_t window, bool rope,
double scale_log2, int64_t split_keys, torch::Tensor o_part, torch::Tensor ml_part, int64_t nsplit,
torch::Tensor counters, torch::Tensor out) {
auto stream = c10::cuda::getCurrentCUDAStream();
const int B = seq_lens.size(0), max_pages = page_table.size(1);
int pshift = 0;
while ((1 << pshift) < page) pshift++;
constexpr int smem = AttnSmem<1>::bytes + Fused1Extra::bytes;
const bool parts = qkv.scalar_type() == torch::kFloat32;
auto* k = parts ? attend1_fused_kernel<true> : attend1_fused_kernel<false>;
static bool init[2] = {false, false};
if (!init[parts]) {
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
init[parts] = true;
}
launch_pdl(k, dim3(nsplit, B), dim3(256), smem, stream, 1,
(const void*)qkv.data_ptr(), parts ? (int)nparts : 0, (size_t)B * QKV, (const int64_t*)pos.data_ptr<int64_t>(),
(const int64_t*)cache_loc.data_ptr<int64_t>(), (const float*)inv_freq.data_ptr<float>(),
(const float*)k_scale.data_ptr<float>(), (const float*)v_scale.data_ptr<float>(),
reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
page_table.data_ptr<int>(), max_pages, pshift, seq_lens.data_ptr<int>(), (int)window, rope ? 1 : 0,
(float)scale_log2, (int)split_keys, o_part.data_ptr<float>(), ml_part.data_ptr<float>(), (int)nsplit,
counters.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

void attend(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, int64_t page,
torch::Tensor seq_lens, int64_t L, int64_t window, double scale_log2, int64_t split_keys,
torch::Tensor o_part, torch::Tensor ml_part, int64_t nsplit) {
auto stream = c10::cuda::getCurrentCUDAStream();
const int B = seq_lens.size(0), max_pages = page_table.size(1);
int pshift = 0;
while ((1 << pshift) < page) pshift++;
TORCH_CHECK((1 << pshift) == page, "attend: page size must be a power of two");
const auto* q = reinterpret_cast<const uint8_t*>(q8.data_ptr());
const auto* k = reinterpret_cast<const uint8_t*>(kc.data_ptr());
const auto* v = reinterpret_cast<const uint8_t*>(vc.data_ptr());
switch (L) {
#define CASE(n) case n: attend_l<n>(q, k, v, page_table.data_ptr<int>(), max_pages, pshift, seq_lens.data_ptr<int>(), window, (float)scale_log2, split_keys, o_part.data_ptr<float>(), ml_part.data_ptr<float>(), nsplit, B, stream); break;
CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
default: TORCH_CHECK(false, "attend: q_len 1..8");
}
}

void attend1_red(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens,
double scale_log2, int64_t split_keys, torch::Tensor o_part, torch::Tensor ml_part, int64_t nsplit,
torch::Tensor qkv16, torch::Tensor v_scale, torch::Tensor out, torch::Tensor wacc, torch::Tensor wl,
torch::Tensor cnt, int64_t mode) {
auto stream = c10::cuda::getCurrentCUDAStream();
const int B = seq_lens.size(0), max_pages = page_table.size(1);
const bool wgr = mode == 5 || mode == 6;
mode &= 3;
const bool flat = (-split_keys >> 29) & 1, big = B > 32;
TORCH_CHECK(split_keys < 0 && (B <= 32 || (wgr && !flat && B <= 32 * A1_BR)) && wacc.numel() >= B * HQ * HD &&
wl.numel() >= B * HQ && cnt.numel() >= B && (mode == 1 || mode == 2),
"attend1_red: balanced / flat splits, up to 32 requests (up to 32 A1_BR balanced on WGR), mode 1 or 2 (5: 1, 6: 2 on WGR)");
TORCH_CHECK(cnt.numel() >= (big ? 2 * B : 32 + B) && o_part.size(1) == nsplit,
"attend1_red A1_RG: counts [32 + B] (2 B past 32 requests), slots [B][nsplit]");
auto a1 = big ? (mode == 1 ? attend1_kernel<true, 2, 0, false, 1, true> : attend1_kernel<true, 2, 0, false, 2, true>)
: mode == 1 ? (wgr ? (flat ? attend1_kernel<true, true, 0, true, 1, true>
: attend1_kernel<true, true, 0, false, 1, true>)
: (flat ? attend1_kernel<true, true, 0, true, 1> : attend1_kernel<true, true, 0, false, 1>))
: (wgr ? (flat ? attend1_kernel<true, true, 0, true, 2, true>
: attend1_kernel<true, true, 0, false, 2, true>)
: (flat ? attend1_kernel<true, true, 0, true, 2> : attend1_kernel<true, true, 0, false, 2>));
static bool init = false, init_wg = false;
if (wgr && !init_wg) {
cudaFuncSetAttribute(attend1_kernel<true, true, 0, true, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::red_bytes + 1024);
cudaFuncSetAttribute(attend1_kernel<true, true, 0, false, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::red_bytes + 1024);
cudaFuncSetAttribute(attend1_kernel<true, true, 0, true, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::red_bytes + 1024);
cudaFuncSetAttribute(attend1_kernel<true, true, 0, false, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::red_bytes + 1024);
init_wg = true;
}
static bool init_big = false;
if (big && !init_big) {
cudaFuncSetAttribute(attend1_kernel<true, 2, 0, false, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::red_bytes + 1024);
cudaFuncSetAttribute(attend1_kernel<true, 2, 0, false, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::red_bytes + 1024);
init_big = true;
}
if (!init) {
cudaFuncSetAttribute(attend1_kernel<true, true, 0, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::red_bytes);
cudaFuncSetAttribute(attend1_kernel<true, true, 0, false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::red_bytes);
cudaFuncSetAttribute(attend1_kernel<true, true, 0, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::red_bytes);
cudaFuncSetAttribute(attend1_kernel<true, true, 0, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, A1Smem<0>::red_bytes);
init = true;
}
const int ctas = flat ? -split_keys & 0xFFFF : -split_keys;
dim3 grid((ctas + B - 1) / B + 1, B);
StealArgs st{};
st.o_ex = wacc.data_ptr<float>();
st.ml_ex = wl.data_ptr<float>();
launch_pdl(a1, grid, dim3(256), A1Smem<0>::red_bytes + (wgr ? 1024 : 0), stream, 1, reinterpret_cast<const uint8_t*>(q8.data_ptr()),
reinterpret_cast<const uint8_t*>(kc.data_ptr()), reinterpret_cast<const uint8_t*>(vc.data_ptr()),
page_table.data_ptr<int>(), max_pages, 0, seq_lens.data_ptr<int>(), 0, (float)scale_log2, (int)split_keys,
o_part.data_ptr<float>(), ml_part.data_ptr<float>(), (int)nsplit,
reinterpret_cast<const __nv_bfloat16*>(qkv16.data_ptr()), v_scale.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), reinterpret_cast<unsigned*>(cnt.data_ptr<int>()), FqArgs{}, st);
}

template <int CX, bool QPY>
static void attend1_fq_launch(dim3 grid, cudaStream_t stream, const int* pt, int max_pages, const int* sl, int window,
float scale_log2, int split_keys, float* o, float* ml, int nsplit, const FqArgs& fa,
__nv_bfloat16* out) {
static int occ_padded = -2;
static const bool pad_dbg = FQ_PAD && getenv("FQ_PAD_DEBUG");
int pad = FQ_PAD;
if (occ_padded == -2 || pad_dbg) {
cudaFuncSetAttribute(attend1_kernel<true, false, CX, false, 0, false, QPY>, cudaFuncAttributeMaxDynamicSharedMemorySize,
fq_smem() + pad);
occ_padded = -1;
}
const size_t smem = fq_smem() + (FQ_PAD && (int)grid.y <= occ_padded ? pad : 0);
launch_pdl(attend1_kernel<true, false, CX, false, 0, false, QPY>, grid, dim3(FQ_WS && CX > 1 ? 256 + 32 * FQ_WS : 256), smem, stream, CX, (const uint8_t*)nullptr,
(const uint8_t*)fa.kc, (const uint8_t*)fa.vc, pt, max_pages, 0, sl, window, scale_log2, split_keys, o, ml,
nsplit, (const __nv_bfloat16*)nullptr, (const float*)nullptr, out, (unsigned*)nullptr, fa, StealArgs{});
}

void attend1_fq(torch::Tensor qkvp, int64_t nparts, torch::Tensor pos, torch::Tensor cache_loc, torch::Tensor inv_freq,
torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
int64_t page, torch::Tensor seq_lens, int64_t window, bool rope, double scale_log2, int64_t split_keys,
torch::Tensor o_part, torch::Tensor ml_part, int64_t nsplit, int64_t cx, torch::Tensor out) {
auto stream = c10::cuda::getCurrentCUDAStream();
const int B = seq_lens.size(0), T = pos.size(0), max_pages = page_table.size(1);
TORCH_CHECK(page == 1 && T == B && split_keys > 0 && nsplit == cx && nparts > 0 && (!(FQ_ST & 1) || nparts <= 16) && (!FQ_WS || split_keys <= 448) &&
qkvp.scalar_type() == torch::kFloat32, "attend1_fq");
__nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
FqArgs fa{qkvp.data_ptr<float>(), (int)nparts, (size_t)T * QKV, pos.data_ptr<int64_t>(), cache_loc.data_ptr<int64_t>(),
inv_freq.data_ptr<float>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), rope ? 1 : 0};
const dim3 grid(nsplit, B);
const int* pt = page_table.data_ptr<int>();
const int* sl = seq_lens.data_ptr<int>();
float* o = o_part.data_ptr<float>();
float* ml = ml_part.data_ptr<float>();
const bool qpy = FQ_QP && T >= FQ_QPT && (FQ_QPCX == 0 || cx == FQ_QPCX);
#define FQ_LAUNCH(c)                                                                                                       \
do {                                                                                                                     \
if (qpy) attend1_fq_launch<c, true>(grid, stream, pt, max_pages, sl, (int)window, (float)scale_log2, (int)split_keys,   \
o, ml, (int)nsplit, fa, ob);                                                       \
else attend1_fq_launch<c, false>(grid, stream, pt, max_pages, sl, (int)window, (float)scale_log2, (int)split_keys, o,  \
ml, (int)nsplit, fa, ob);                                                             \
} while (0)
switch (cx) {
case 6: FQ_LAUNCH(6); break;
case 4: FQ_LAUNCH(4); break;
case 8: FQ_LAUNCH(8); break;
default: TORCH_CHECK(false, "attend1_fq: cluster size 4, 6 or 8");
}
#undef FQ_LAUNCH
const cudaError_t e = cudaPeekAtLastError();
TORCH_CHECK(e == cudaSuccess, "attend1_fq launch: ", cudaGetErrorString(e));
}

int64_t attend1_fq_occ(int64_t cx) {
auto occ = [](auto kern, int c) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, fq_smem());
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(c, 32);
cfg.blockDim = dim3(FQ_WS ? 256 + 32 * FQ_WS : 256);
cfg.dynamicSmemBytes = fq_smem();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = c;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
int n = -1;
cudaOccupancyMaxActiveClusters(&n, kern, &cfg);
return (int64_t)n;
};
auto occ2 = [&](auto k1, auto k2, int c) { return std::min(occ(k1, c), occ(k2, c)); };
if (cx == 4) return occ2(attend1_kernel<true, false, 4, false, 0, false, true>,
attend1_kernel<true, false, 4, false, 0, false, false>, 4);
if (cx == 6) return occ2(attend1_kernel<true, false, 6, false, 0, false, true>,
attend1_kernel<true, false, 6, false, 0, false, false>, 6);
if (cx == 8) return occ2(attend1_kernel<true, false, 8, false, 0, false, true>,
attend1_kernel<true, false, 8, false, 0, false, false>, 8);
return -1;
}

void attend_merge(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, int64_t page,
torch::Tensor seq_lens, int64_t window, double scale_log2, int64_t split_keys, torch::Tensor o_part,
torch::Tensor ml_part, int64_t nsplit, torch::Tensor qkv16, torch::Tensor v_scale, torch::Tensor out,
torch::Tensor mctr) {
auto stream = c10::cuda::getCurrentCUDAStream();
const int B = seq_lens.size(0), max_pages = page_table.size(1);
int pshift = 0;
while ((1 << pshift) < page) pshift++;
TORCH_CHECK((1 << pshift) == page && (split_keys > 0 || B <= 32) && mctr.numel() >= 2 * B, "attend_merge");
static int cap = 0;
if (cap == 0) {
cudaFuncSetAttribute(attend_ws_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, WsSmem::bytes);
cudaFuncSetAttribute(attend_ws_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, WsSmem::bytes);
int dev, sms, n;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, attend_ws_kernel<true>, 256 + 32 * WS_PW, WsSmem::bytes);
cap = n * sms;
}
TORCH_CHECK((split_keys < 0 ? -split_keys : nsplit * B) <= cap, "attend_merge: every split must be resident at once");
const int ctas = split_keys < 0 ? ((-split_keys >> 29) & 1 ? -split_keys & 0xFFFF : -split_keys) : 0;
dim3 grid(split_keys < 0 ? (ctas + B - 1) / B + 1 : nsplit, B);
launch_pdl(split_keys < 0 ? attend_ws_kernel<true> : attend_ws_kernel<false>, grid, dim3(256 + 32 * WS_PW), WsSmem::bytes, stream, 1,
reinterpret_cast<const uint8_t*>(q8.data_ptr()), reinterpret_cast<const uint8_t*>(kc.data_ptr()),
reinterpret_cast<const uint8_t*>(vc.data_ptr()), page_table.data_ptr<int>(), max_pages, pshift,
seq_lens.data_ptr<int>(), (int)window, (float)scale_log2, (int)split_keys, o_part.data_ptr<float>(),
ml_part.data_ptr<float>(), (int)nsplit, reinterpret_cast<const __nv_bfloat16*>(qkv16.data_ptr()),
v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
reinterpret_cast<unsigned*>(mctr.data_ptr<int>()));
}

#define COMBINE_FEW 40
#define COMBINE_MAXGRP 8
void combine(torch::Tensor o_part, torch::Tensor ml_part, int64_t nsplit, int64_t L, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out) {
auto stream = c10::cuda::getCurrentCUDAStream();
if (COMBINE_FEW2 && nsplit <= COMBINE_FEW && qkv.size(0) > COMBINE_FEW_MIN_T) {
launch_pdl(combine_few2_kernel, dim3(qkv.size(0), HQ / 4), dim3(256), 0, stream, 1, (const float*)o_part.data_ptr<float>(),
(const float*)ml_part.data_ptr<float>(), (int)nsplit, (int)L, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
(const float*)v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
(const float*)nullptr, 0, (size_t)0, (const float*)nullptr, (const float*)nullptr, (const int*)nullptr, 0);
return;
}
if (nsplit <= COMBINE_FEW && qkv.size(0) > COMBINE_FEW_MIN_T) {
launch_pdl(combine_few_kernel, dim3(qkv.size(0)), dim3(1024), 0, stream, 1, (const float*)o_part.data_ptr<float>(),
(const float*)ml_part.data_ptr<float>(), (int)nsplit, (int)L, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
(const float*)v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
return;
}
int ngrp = 1;
while (ngrp < COMBINE_MAXGRP && ngrp < nsplit) ngrp *= 2;
launch_pdl(combine_kernel, dim3(qkv.size(0), HQ), dim3(64 * ngrp), 0, stream, 1, (const float*)o_part.data_ptr<float>(),
(const float*)ml_part.data_ptr<float>(), (int)nsplit, (int)L, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
(const float*)v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}
"""
okc_attn_CUDA_SRC = okc_attn_CUDA_SRC_T.replace('KTRACE_SRC', ktrace.SRC)
okc_attn_CPP_SRC = r"""
void prep(torch::Tensor qkv, int64_t nparts, torch::Tensor qkv16, torch::Tensor pos, torch::Tensor cache_loc,
					torch::Tensor inv_freq, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q8, torch::Tensor kc,
					torch::Tensor vc, bool rope, std::vector<int64_t> prefetch, int64_t cblocks, c10::optional<torch::Tensor> sig,
					int64_t sig_target, c10::optional<torch::Tensor> rst);
void attend(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, int64_t page,
						torch::Tensor seq_lens, int64_t L, int64_t window, double scale_log2, int64_t split_keys,
						torch::Tensor o_part, torch::Tensor ml_part, int64_t nsplit);
void combine(torch::Tensor o_part, torch::Tensor ml_part, int64_t nsplit, int64_t L, torch::Tensor qkv,
						 torch::Tensor v_scale, torch::Tensor out);
void attend_merge(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, int64_t page,
									torch::Tensor seq_lens, int64_t window, double scale_log2, int64_t split_keys, torch::Tensor o_part,
									torch::Tensor ml_part, int64_t nsplit, torch::Tensor qkv16, torch::Tensor v_scale, torch::Tensor out,
									torch::Tensor mctr);
void attend1_red(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens,
								 double scale_log2, int64_t split_keys, torch::Tensor o_part, torch::Tensor ml_part, int64_t nsplit,
								 torch::Tensor qkv16, torch::Tensor v_scale, torch::Tensor out, torch::Tensor wacc, torch::Tensor wl,
								 torch::Tensor cnt, int64_t mode);
void attend_fused1(torch::Tensor qkv, int64_t nparts, torch::Tensor pos, torch::Tensor cache_loc, torch::Tensor inv_freq,
									 torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor kc, torch::Tensor vc,
									 torch::Tensor page_table, int64_t page, torch::Tensor seq_lens, int64_t window, bool rope,
									 double scale_log2, int64_t split_keys, torch::Tensor o_part, torch::Tensor ml_part, int64_t nsplit,
									 torch::Tensor counters, torch::Tensor out);
void attend1_fq(torch::Tensor qkvp, int64_t nparts, torch::Tensor pos, torch::Tensor cache_loc, torch::Tensor inv_freq,
								torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
								int64_t page, torch::Tensor seq_lens, int64_t window, bool rope, double scale_log2, int64_t split_keys,
								torch::Tensor o_part, torch::Tensor ml_part, int64_t nsplit, int64_t cx, torch::Tensor out);
int64_t attend1_fq_occ(int64_t cx);
""" + ktrace.CPP
okc_attn__ext = None
okc_attn_HQ_, okc_attn_HKV_ = (16, 2)
def okc_attn_module():
	global okc_attn__ext
	if okc_attn__ext is None:
		okc_attn__ext = load_inline(name='okc_attn_v38' + '', cpp_sources=okc_attn_CPP_SRC, cuda_sources=okc_attn_CUDA_SRC, functions=['prep', 'attend', 'combine', 'attend_fused1', 'attend_merge', 'attend1_red', 'attend1_fq', 'attend1_fq_occ'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', *''.split(), *['-DA1_RG=1']])
	return okc_attn__ext
okc_attn_WS_MERGE_MAXS = 32
okc_attn_A1_FQ = 8
okc_attn_A1_FQ_T = (9, 32)
okc_attn_A1_BIG = 256
okc_attn_A1_SLOTS = 264
okc_attn_A1_FLAT = 8
okc_attn_A1_FLAT_MAXPER = 11
okc_attn_PREP_G4 = 256
class okc_attn_Attention:

	def __init__(self, device, rope_theta=500000.0, head_dim=64, target_ctas=264):
		self.mod = okc_attn_module()
		self.inv_freq = (1.0 / rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)).to(device)
		self.inv_freq_host = self.inv_freq.cpu()
		self.target = target_ctas
		self.target1 = int(target_ctas)
		self.target = int(target_ctas)
		self.vs_target = int(self.target)
		self.ds_target = int(self.target1)
		self.ds_target_at = [(*map(int, r.split('-')), int(v)) for r, v in (x.split(':') for x in '9-16:128,17-32:192'.replace('+', ',').split(',') if x)]
		self.vsplit = int(64)
		self.fsplit = int(1024)
		self.fsplit1 = int(640)
		self.fsplitv1 = int(512)
		self.dsplit = int(64)
		self.bal = '1'
		self.bufs = {}

	def plan(self, B, L, max_keys, window=0):
		ds = next((v for lo, hi, v in self.ds_target_at if lo <= B <= hi), self.ds_target)
		per_req = max(1, ((ds if window else self.target1) if L == 1 else self.vs_target if window else self.target) // B)
		floor = ((self.fsplitv1 if L > 1 else self.fsplit1) if B == 1 else self.fsplit) if max_keys > 4096 else self.vsplit if L > 1 else self.dsplit
		split = max(floor, -(-max_keys // per_req))
		split = -(-split // 64) * 64
		return (split, -(-max_keys // split))

	@staticmethod
	def big(B, L, window, page):
		return 32 < B <= min(okc_attn_A1_BIG, 256) and L == 1 and (not window) and (page == 1) and True

	def fq_cluster(self, B, bufs):
		if 'fq_cx' not in bufs:
			n = bufs['nsplit']
			ok = n in (4, 6, 8) and n <= okc_attn_A1_FQ and (B <= self.mod.attend1_fq_occ(n))
			bufs['fq_cx'] = n if ok else 0
		return bufs['fq_cx']

	@staticmethod
	def _g4(qkv, nparts):
		return qkv.dtype == torch.float32 and nparts == 4 and (qkv.shape[1] >= okc_attn_PREP_G4)

	def __call__(self, qkv, data, cfg, nparts=1, prefetch=None, gate=None, after_prep=None, partials=False, qg=None):
		B, L = (cfg['batch'], cfg['q_len'])
		T = B * L
		window = cfg['window']
		page = cfg['page_size']
		if window and L == 8 and (page == 1) and (gate is None) and (not partials):
			c = okc_vsa_cluster_for(B, qkv.dtype == torch.float32)
			if c:
				out = torch.empty(T, 16 * 64, dtype=torch.bfloat16, device=qkv.device)
				sl2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * math.log2(math.e) * float(cfg['kv_scale'])
				if qg is not None:
					okc_vsa_module_qg().vsa_qg(qkv, nparts, data['positions'], data['cache_loc'], self.inv_freq_host, data['k_scale'], data['v_scale'], data['k_cache'].view(torch.uint8), data['v_cache'].view(torch.uint8), data['page_table'], data['seq_lens'], window, bool(cfg['rope_theta']), sl2, out, c, qg)
					return out
				if qg is None and okc_vsh_applies(B, qkv.dtype == torch.float32, window):
					okc_vsh_module().vsh(qkv, nparts, self.inv_freq_host, data['k_scale'], data['v_scale'], data['k_cache'].view(torch.uint8), data['v_cache'].view(torch.uint8), data['page_table'], data['seq_lens'], window, bool(cfg['rope_theta']), sl2, out)
					return out
				okc_vsa_module().vsa(qkv, nparts, data['positions'], data['cache_loc'], self.inv_freq_host, data['k_scale'], data['v_scale'], data['k_cache'].view(torch.uint8), data['v_cache'].view(torch.uint8), data['page_table'], data['seq_lens'], window, bool(cfg['rope_theta']), sl2, out, c)
				return out
		max_keys = data['page_table'].shape[1] * page if not window else window + L - 1
		key = (B, L, window, max_keys)
		bufs = self.bufs.get(key)
		if bufs is None:
			split, nsplit = self.plan(B, L, max_keys, window)
			if self.bal in ('1', 'decode') and (not window) and (1 < B <= 32) and (L == 1 or (L == 8 and self.bal == '1')):
				ctas = self.target1 if L == 1 else self.target
				per = -(-ctas // B)
				split, nsplit = (-ctas, max(per + per // 4 + 2, min(ctas, okc_attn_A1_SLOTS)))
				if L == 1 and page == 1 and (per <= okc_attn_A1_FLAT_MAXPER) and True:
					split = -(ctas | okc_attn_A1_FLAT << 16 | 1 << 29)
			elif self.big(B, L, window, page) and gate is None and (not partials):
				ctas = self.target1 * min(8, B // 32)
				per = -(-ctas // B)
				split, nsplit = (-ctas, max(per + per // 4 + 2, min(ctas, max(32, 4096 // B))))
			dev = qkv.device
			bufs = {'split': split, 'nsplit': nsplit, 'ptot': nsplit, 'q8': torch.empty(T, 16, 64, dtype=torch.uint8, device=dev), 'qkv16': torch.empty(T, 2304, dtype=torch.bfloat16, device=dev), 'o': torch.empty(B, nsplit, 16 * L, 64, dtype=torch.float32, device=dev), 'ml': torch.empty(B, nsplit, 16 * L, 2, dtype=torch.float32, device=dev)}
			self.bufs[key] = bufs
		kc, vc = (data['k_cache'], data['v_cache'])
		scale_log2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * math.log2(math.e) * float(cfg['kv_scale'])
		if L == 1 and (qkv.dtype == torch.bfloat16 or False) and (B >= okc_attn_FUSED1_MIN_BATCH) and window:
			if 'counters' not in bufs:
				bufs['counters'] = torch.zeros(B, dtype=torch.int32, device=qkv.device)
			out = torch.empty(T, 16 * 64, dtype=torch.bfloat16, device=qkv.device)
			self.mod.attend_fused1(qkv, nparts, data['positions'], data['cache_loc'], self.inv_freq, data['k_scale'], data['v_scale'], kc.view(torch.uint8), vc.view(torch.uint8), data['page_table'], page, data['seq_lens'], window, bool(cfg['rope_theta']), scale_log2, bufs['split'], bufs['o'], bufs['ml'], bufs['nsplit'], bufs['counters'], out)
			return out
		cx = self.fq_cluster(B, bufs) if L == 1 and okc_attn_A1_FQ_T[0] <= T <= okc_attn_A1_FQ_T[1] and (nparts > 0) and (qkv.dtype == torch.float32) and (gate is None) and (page == 1) and (bufs['split'] > 0) else 0
		if cx:
			out = torch.empty(T, 16 * 64, dtype=torch.bfloat16, device=qkv.device)
			sl2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * math.log2(math.e) * float(cfg['kv_scale'])
			self.mod.attend1_fq(qkv, nparts, data['positions'], data['cache_loc'], self.inv_freq, data['k_scale'], data['v_scale'], kc.view(torch.uint8), vc.view(torch.uint8), data['page_table'], page, data['seq_lens'], window, bool(cfg['rope_theta']), sl2, bufs['split'], bufs['o'], bufs['ml'], bufs['nsplit'], cx, out)
			return out
		steal = False
		ft = L == 1 and (not window) and (page == 1) and (1 < B <= 32) and (bufs['split'] < 0) and (not partials) and (qkv.dtype == torch.float32) and (0 < abs(nparts) <= 16)
		self.mod.prep(qkv, nparts, bufs['qkv16'], data['positions'], data['cache_loc'], self.inv_freq, data['k_scale'], data['v_scale'], bufs['q8'], kc.view(torch.uint8), vc.view(torch.uint8), bool(cfg['rope_theta']), prefetch or [], 5 if gate else 6 if self._g4(qkv, nparts) else 25 if ft else 9, gate.get('sig') if gate else None, gate.get('target', 0) if gate else 0, None)
		if after_prep is not None:
			after_prep()
		if gate and gate.get('inf'):
			if not bufs.get('ginf'):
				bufs['qkv16'][:, (okc_attn_HQ_ + 2 * okc_attn_HKV_) * 64:] = float('inf')
				bufs['ginf'] = True
		elif gate:
			with torch.cuda.stream(gate['stream']):
				gate['fill'](bufs['qkv16'])
		if qkv.dtype == torch.float32:
			qkv = bufs['qkv16']
		scale_log2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * math.log2(math.e)
		scale_log2 *= float(cfg['kv_scale'])
		cl = 0
		if L == 1 and (not window) and (page == 1) and (1 < B <= 32 or self.big(B, L, window, page)) and (bufs['split'] < 0) and (not gate) and (not partials) and True:
			if 'red_acc' not in bufs:
				bufs['red_acc'] = torch.zeros(B, 16, 64, dtype=torch.float32, device=qkv.device)
				bufs['red_l'] = torch.zeros(B, 16, dtype=torch.float32, device=qkv.device)
				bufs['red_cnt'] = torch.zeros(2 * B if B > 32 else 64, dtype=torch.int32, device=qkv.device)
			out = torch.empty(T, 16 * 64, dtype=torch.bfloat16, device=qkv.device)
			self.mod.attend1_red(bufs['q8'], kc.view(torch.uint8), vc.view(torch.uint8), data['page_table'], data['seq_lens'], scale_log2, bufs['split'], bufs['o'], bufs['ml'], bufs['nsplit'], qkv, data['v_scale'], out, bufs['red_acc'], bufs['red_l'], bufs['red_cnt'], 5)
			return out
		if bufs['split'] < 0 and B > 32:
			raise RuntimeError('attention: balanced splits past 32 requests run on attend1_red only')
		b1m = False
		if L == 8 and (not window) and (2 <= B <= 32):
			if 'va3_ws' not in bufs:
				bufs['va3_o'], bufs['va3_ml'], bufs['va3_ws'] = okc_vattn_buffers(B, qkv.device)
			if gate and (not gate.get('inf')):
				torch.cuda.current_stream().wait_stream(gate['stream'])
			out = torch.empty(T, 16 * 64, dtype=torch.bfloat16, device=qkv.device)
			okc_vattn_module().vattend3(bufs['q8'], kc.view(torch.uint8), vc.view(torch.uint8), data['page_table'], page, data['seq_lens'], scale_log2, okc_vattn_CTAS, bufs['va3_o'], bufs['va3_ml'], qkv, data['v_scale'], out, bufs['va3_ws'])
			return out
		if L == 8 and (True if not window and bufs['split'] < 0 else bufs['nsplit'] <= okc_attn_WS_MERGE_MAXS if window else False):
			if 'mctr' not in bufs:
				bufs['mctr'] = torch.zeros(2 * B, dtype=torch.int32, device=qkv.device)
			out = torch.empty(T, 16 * 64, dtype=torch.bfloat16, device=qkv.device)
			self.mod.attend_merge(bufs['q8'], kc.view(torch.uint8), vc.view(torch.uint8), data['page_table'], page, data['seq_lens'], window, scale_log2, bufs['split'], bufs['o'], bufs['ml'], bufs['nsplit'], qkv, data['v_scale'], out, bufs['mctr'])
			return out
		self.mod.attend(bufs['q8'], kc.view(torch.uint8), vc.view(torch.uint8), data['page_table'], page, data['seq_lens'], L, window, scale_log2, bufs['split'], bufs['o'], bufs['ml'], bufs['nsplit'])
		if partials:
			return (bufs['o'], bufs['ml'], bufs['ptot'], qkv)
		out = torch.empty(T, 16 * 64, dtype=torch.bfloat16, device=qkv.device)
		if gate and (not gate.get('inf')):
			torch.cuda.current_stream().wait_stream(gate['stream'])
		self.mod.combine(bufs['o'], bufs['ml'], bufs['ptot'], L, qkv, data['v_scale'], out)
		return out

# ---- vattn.py as okc_vattn
okc_vattn_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define VA_NOPDL 0
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = block;
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = VA_NOPDL ? 0 : 1;
cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

constexpr int HQ = 16, HKV = 2, HD = 64, GROUP = 8, KT = 64, L = 8;
constexpr int QKV = (2 * HQ + 2 * HKV) * HD;

#define VTR(k) do {} while (0)

struct SplitRange { int b, j, k0, k1, seq, mark, n; bool ok; };
__device__ __forceinline__ SplitRange split_range(const int* __restrict__ seq_lens, int split_keys, int nsplit) {
SplitRange r;
r.ok = true;
const int B = gridDim.y, lane = threadIdx.x & 31;
const int c = blockIdx.y * gridDim.x + blockIdx.x;
const int sq = lane < B ? seq_lens[lane] : 0;
const int n = lane < B ? sq + L : 0;
int S = n;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) S += __shfl_xor_sync(0xffffffffu, S, o);
const long long cp = -split_keys, num = cp * n;
const int fl = (int)(num / S), rem = (int)(num % S);
int R = fl;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) R += __shfl_xor_sync(0xffffffffu, R, o);
R = (int)cp - R;
int rank = 0;
for (int j = 0; j < 32; j++) {
const int rj = __shfl_sync(0xffffffffu, rem, j);
rank += j < B && (rj > rem || (rj == rem && j < lane));
}
const int s = n > 0 ? min(nsplit, max(1, fl + (rank < R ? 1 : 0))) : 0;
int P = s;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int v = __shfl_up_sync(0xffffffffu, P, o);
if (lane >= o) P += v;
}
const int Pe = P - s;
const unsigned m = __ballot_sync(0xffffffffu, s > 0 && c >= Pe && c < P);
if (!m) {
r.ok = false;
return r;
}
const int b = __ffs(m) - 1;
const int sb = __shfl_sync(0xffffffffu, s, b), nb = __shfl_sync(0xffffffffu, n, b);
r.b = b;
r.j = c - __shfl_sync(0xffffffffu, Pe, b);
r.seq = __shfl_sync(0xffffffffu, sq, b);
const int ks = ((nb + sb - 1) / sb + KT - 1) / KT * KT;
r.k0 = r.j * ks;
r.k1 = min(r.seq + L, r.k0 + ks);
r.mark = r.j == sb - 1 ? sb : nsplit;
r.n = sb;
return r;
}

__device__ __forceinline__ uint64_t wg_desc(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(1024 >> 4) << 16) | ((uint64_t)(128 >> 4) << 32);
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint64_t wg_desc_sw64(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
#define D32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define O32(d) "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
__device__ __forceinline__ void wg_qk_ss(float* d, uint64_t adesc, uint64_t bdesc, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " D32 ", %32, %33, p, 1, 1;\n}\n"
: O32(d) : "l"(adesc), "l"(bdesc), "r"(acc));
}
__device__ __forceinline__ void wg_qk_h(uint32_t* d, uint64_t adesc, uint64_t bdesc, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
: "l"(adesc), "l"(bdesc), "r"(acc));
}
__device__ __forceinline__ void wg_pv72(float* d, float* l, const uint32_t* a, uint64_t desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: O32(d), "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void keepf(float& v) { asm volatile("" : "+f"(v) :: "memory"); }
__device__ __forceinline__ void keepu(uint32_t& v) { asm volatile("" : "+r"(v) :: "memory"); }
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float ex2f(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
return y;
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
uint32_t d;
asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
return d;
}
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
uint32_t d;
asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
return d;
}
__device__ __forceinline__ uint32_t hex2(uint32_t a) {
uint32_t d;
asm("ex2.approx.f16x2 %0, %1;" : "=r"(d) : "r"(a));
return d;
}
#define V3_PC1 0x39A039A0u
#define V3_PC2 0x33AD33ADu
__device__ __forceinline__ uint32_t hex2_poly(uint32_t x) {
uint32_t r, nf, f, p, y;
asm("max.f16x2 %0, %1, %2;" : "=r"(x) : "r"(x), "r"(0xCB80CB80u));
asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(0x66006600u));
asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(nf) : "r"(r), "r"(0x66006600u));
asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(f) : "r"(x), "r"(nf));
asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(f), "r"(V3_PC2), "r"(V3_PC1));
asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x3C003C00u));
const uint32_t e = r * 1024u - (0x65F165F1u << 10);
asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(y) : "r"(p), "r"(e));
return y;
}
__device__ __forceinline__ bool hgt2_any(uint32_t a, uint32_t b) {
uint32_t r;
asm("{\n.reg .pred p, q;\nsetp.gt.f16x2 p|q, %1, %2;\nor.pred p, p, q;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(r) : "r"(a), "r"(b));
return r != 0;
}
__device__ __forceinline__ bool vote_any_v(bool p) {
uint32_t r;
asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nvote.sync.any.pred q, p, 0xffffffff;\nselp.u32 %0, 1, 0, q;\n}"
: "=r"(r) : "r"((uint32_t)p));
return r != 0;
}
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t a) {
uint16_t d;
asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(a));
return d;
}
__device__ __forceinline__ uint32_t f2h2(float lo, float hi) {
__half2 h = __floats2half2_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float2 h2f2(uint32_t v) {
return __half22float2(*reinterpret_cast<__half2*>(&v));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, int parity) {
asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
:: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t a, int parity) {
uint32_t r;
asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(r) : "r"(a), "r"(parity) : "memory");
return r != 0;
}
__device__ __forceinline__ void cp_mbar_arrive(uint32_t a) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory");
}

__device__ __forceinline__ void merge_rows(int b, int j, int sb, int nsplit, const float* __restrict__ o_part,
const float* __restrict__ ml_part, const __nv_bfloat16* __restrict__ qkv16,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
int warp, int nwarps, int lane) {
constexpr int R = HQ * L;
const int r0 = j * R / sb, r1 = (j + 1) * R / sb;
const size_t p0 = (size_t)b * nsplit * R;
const float vs = *v_scale;
for (int idx = r0 + warp; idx < r1; idx += nwarps) {
const int jt = idx / HQ, head = idx % HQ, t = b * L + jt;
const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv16 + (size_t)t * QKV + (HQ + 2 * HKV) * HD + head * HD + 2 * lane);
float M = -INFINITY, den = 0.f, o0 = 0.f, o1 = 0.f;
for (int s0 = 0; s0 < sb; s0 += 8) {
float2 ml[8], ov[8];
#pragma unroll
for (int i = 0; i < 8; i++) {
if (s0 + i < sb) {
const size_t pi = p0 + (size_t)(s0 + i) * R + idx;
ml[i] = __ldcg(reinterpret_cast<const float2*>(ml_part + pi * 2));
ov[i] = __ldcg(reinterpret_cast<const float2*>(o_part + pi * HD + 2 * lane));
} else {
ml[i] = make_float2(-INFINITY, 0.f);
ov[i] = make_float2(0.f, 0.f);
}
}
float mn = M;
#pragma unroll
for (int i = 0; i < 8; i++) mn = fmaxf(mn, ml[i].x);
if (mn != -INFINITY) {
const float a = exp2f(M - mn);
den *= a;
o0 *= a;
o1 *= a;
#pragma unroll
for (int i = 0; i < 8; i++) {
const float w = exp2f(ml[i].x - mn);
den += w * ml[i].y;
o0 += ml[i].x == -INFINITY ? 0.f : w * ov[i].x;
o1 += ml[i].x == -INFINITY ? 0.f : w * ov[i].y;
}
M = mn;
}
}
o0 *= vs / den;
o1 *= vs / den;
float ss = o0 * o0 + o1 * o1;
#pragma unroll
for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
const float r = rsqrtf(ss / HD + 1e-5f);
const float2 g = __bfloat1622float2(g2);
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * HQ * HD + head * HD + 2 * lane) =
__floats2bfloat162_rn(o0 * r / (1.f + expf(-g.x)), o1 * r / (1.f + expf(-g.y)));
}
}
__device__ __forceinline__ void merge(unsigned* mctr, int b, int j, int sb, int nsplit, const float* o_part,
const float* ml_part, const __nv_bfloat16* qkv16, const float* v_scale,
__nv_bfloat16* out, int bar, int nthr) {
const int tid = threadIdx.x;
__threadfence();
asm volatile("bar.sync %0, %1;" :: "r"(bar), "r"(nthr) : "memory");
if (tid == 0) {
atomicAdd(mctr + 2 * b, 1u);
unsigned c;
for (;;) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(c) : "l"(mctr + 2 * b) : "memory");
if ((int)c >= sb) break;
__nanosleep(100);
}
}
asm volatile("bar.sync %0, %1;" :: "r"(bar), "r"(nthr) : "memory");
VTR(3);
merge_rows(b, j, sb, nsplit, o_part, ml_part, qkv16, v_scale, out, tid >> 5, nthr >> 5, tid & 31);
asm volatile("bar.sync %0, %1;" :: "r"(bar), "r"(nthr) : "memory");
if (tid == 0 && atomicAdd(mctr + 2 * b + 1, 1u) == (unsigned)sb - 1) {
mctr[2 * b] = 0u;
mctr[2 * b + 1] = 0u;
}
VTR(4);
}

#define V3_SC 8
#define V3_C 4
#define V3_MB 8
#define V3_MAXSLOT 48
#define V3_HCAP 32
#define V3_STAGES 4
#define V3_PW 2
#define V3_Q0C 1
#define V3_ABL 0
#define V3_PMASK 0
#define V3_VT1 0
#define V3_DET 0
struct V3Ws { static constexpr int CNT = 0, NSLOT = 32, DONE = 64, MCNT = 96, EXITC = 97, MEMB = 128, INTS = 160; };
struct V3Meta { int b, kbase, seq, flags, slot, segtiles, pad0, pad1; };
constexpr int V3_NEW = 1, V3_LAST = 2, V3_END = 4;
#ifndef V3_PMAP
#define V3_PMAP 0
#endif
struct V3Smem {
static constexpr int STAGES = V3_STAGES;
static constexpr int KSTAGE = KT * 128;
static constexpr int STAGE = 2 * KSTAGE;
static constexpr int VT = 72 * 64;
static constexpr int VTOFF = STAGES * STAGE;
static constexpr int QOFF = VTOFF + (V3_VT1 || V3_VTL ? 2 : 4) * VT;
static constexpr int METAOFF = QOFF + 2 * HKV * 64 * HD;
static constexpr int ROWOFF = METAOFF + STAGES * 32;
#if V3_PMAP
static constexpr int BAROFF = ROWOFF + STAGES * 256;
#else
static constexpr int BAROFF = ROWOFF + STAGES * 128;
#endif
static constexpr int bytes = BAROFF + (2 * STAGES + 4) * 8 + 16;
};
__device__ __forceinline__ void merge_rows2(int b, int r0, int r1, int ns, int maxslot, const float* __restrict__ o_part,
const float* __restrict__ ml_part, const __nv_bfloat16* __restrict__ qkv16,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
int warp, int nwarps, int lane, int first = -1) {
constexpr int R = HQ * L;
const size_t p0 = first >= 0 ? (size_t)first * R : (size_t)b * maxslot * R;
const float vs = *v_scale;
for (int idx = r0 + warp; idx < r1; idx += nwarps) {
const int jt = idx / HQ, head = idx % HQ, t = b * L + jt;
const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv16 + (size_t)t * QKV + (HQ + 2 * HKV) * HD + head * HD + 2 * lane);
float M = -INFINITY, den = 0.f, o0 = 0.f, o1 = 0.f;
for (int s0 = 0; s0 < ns; s0 += V3_MB) {
float2 ml[V3_MB], ov[V3_MB];
#pragma unroll
for (int i = 0; i < V3_MB; i++) {
if (s0 + i < ns) {
const size_t pi = p0 + (size_t)(s0 + i) * R + idx;
ml[i] = __ldcg(reinterpret_cast<const float2*>(ml_part + pi * 2));
ov[i] = __ldcg(reinterpret_cast<const float2*>(o_part + pi * HD + 2 * lane));
} else {
ml[i] = make_float2(-INFINITY, 0.f);
ov[i] = make_float2(0.f, 0.f);
}
}
float mn = M;
#pragma unroll
for (int i = 0; i < V3_MB; i++) mn = fmaxf(mn, ml[i].x);
if (mn != -INFINITY) {
const float a = exp2f(M - mn);
den *= a;
o0 *= a;
o1 *= a;
#pragma unroll
for (int i = 0; i < V3_MB; i++) {
const float w = exp2f(ml[i].x - mn);
den += w * ml[i].y;
o0 += ml[i].x == -INFINITY ? 0.f : w * ov[i].x;
o1 += ml[i].x == -INFINITY ? 0.f : w * ov[i].y;
}
M = mn;
}
}
o0 *= vs / den;
o1 *= vs / den;
float ss = o0 * o0 + o1 * o1;
#pragma unroll
for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
const float r = rsqrtf(ss / HD + 1e-5f);
const float2 g = __bfloat1622float2(g2);
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * HQ * HD + head * HD + 2 * lane) =
__floats2bfloat162_rn(o0 * r / (1.f + expf(-g.x)), o1 * r / (1.f + expf(-g.y)));
}
}
__device__ __forceinline__ void merge_rows4(int b, int r0, int r1, int ns, int maxslot, const float* __restrict__ o_part,
const float* __restrict__ ml_part, const __nv_bfloat16* __restrict__ qkv16,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
int warp, int lane, int first, uint32_t win, const float* winp,
uint32_t mlw, const float* mlp) {
constexpr int R = HQ * L;
const int nrow = (r1 - r0 - warp + 7) / 8;
if (nrow <= 0) return;
if (nrow > 2) {
merge_rows2(b, r0, r1, ns, maxslot, o_part, ml_part, qkv16, v_scale, out, warp, 8, lane, first);
return;
}
const size_t p0 = first >= 0 ? (size_t)first * R : (size_t)b * maxslot * R;
const float vs = *v_scale;
const int cs = 32 / nrow;
__nv_bfloat162 g2[2];
float M[2], den[2], o0[2], o1[2];
#pragma unroll
for (int j = 0; j < 2; j++) {
if (j < nrow) {
const int idx = r0 + warp + 8 * j, jt = idx / HQ, head = idx % HQ, t = b * L + jt;
g2[j] = *reinterpret_cast<const __nv_bfloat162*>(qkv16 + (size_t)t * QKV + (HQ + 2 * HKV) * HD + head * HD + 2 * lane);
}
M[j] = -INFINITY;
den[j] = o0[j] = o1[j] = 0.f;
}
for (int c0 = 0; c0 < ns; c0 += cs) {
const int nc = min(cs, ns - c0);
#pragma unroll
for (int j = 0; j < 2; j++) {
if (j >= nrow) break;
const size_t rowi = p0 + (size_t)c0 * R + r0 + warp + 8 * j;
for (int s = lane >> 4; s < nc; s += 2)
cp16(win + (j * cs + s) * 256 + (lane & 15) * 16, o_part + (rowi + (size_t)s * R) * HD + (lane & 15) * 4);
if (lane < nc)
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(mlw + (j * cs + lane) * 8),
"l"(ml_part + (rowi + (size_t)lane * R) * 2) : "memory");
}
asm volatile("cp.async.commit_group;" ::: "memory");
cp_wait<0>();
__syncwarp();
#pragma unroll
for (int j = 0; j < 2; j++) {
if (j >= nrow) break;
for (int s0 = 0; s0 < nc; s0 += V3_MB) {
float2 ml[V3_MB], ov[V3_MB];
#pragma unroll
for (int i = 0; i < V3_MB; i++) {
const int s = s0 + i;
if (s < nc) {
ml[i] = *reinterpret_cast<const float2*>(mlp + (j * cs + s) * 2);
ov[i] = *reinterpret_cast<const float2*>(winp + (j * cs + s) * 64 + 2 * lane);
} else {
ml[i] = make_float2(-INFINITY, 0.f);
ov[i] = make_float2(0.f, 0.f);
}
}
float mn = M[j];
#pragma unroll
for (int i = 0; i < V3_MB; i++) mn = fmaxf(mn, ml[i].x);
if (mn != -INFINITY) {
const float a = exp2f(M[j] - mn);
den[j] *= a;
o0[j] *= a;
o1[j] *= a;
#pragma unroll
for (int i = 0; i < V3_MB; i++) {
const float w = exp2f(ml[i].x - mn);
den[j] += w * ml[i].y;
o0[j] += ml[i].x == -INFINITY ? 0.f : w * ov[i].x;
o1[j] += ml[i].x == -INFINITY ? 0.f : w * ov[i].y;
}
M[j] = mn;
}
}
}
__syncwarp();
}
#pragma unroll
for (int j = 0; j < 2; j++) {
if (j >= nrow) break;
const int idx = r0 + warp + 8 * j, jt = idx / HQ, head = idx % HQ, t = b * L + jt;
const float x0 = o0[j] * (vs / den[j]), x1 = o1[j] * (vs / den[j]);
float ss = x0 * x0 + x1 * x1;
#pragma unroll
for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
const float r = rsqrtf(ss / HD + 1e-5f);
const float2 g = __bfloat1622float2(g2[j]);
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * HQ * HD + head * HD + 2 * lane) =
__floats2bfloat162_rn(x0 * r / (1.f + expf(-g.x)), x1 * r / (1.f + expf(-g.y)));
}
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
int v;
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ int det_lo(int c, int nd, int tot) { return c >= nd ? tot : (int)((long long)tot * c / nd); }
__device__ __forceinline__ int det_cta(int x, int nd, int tot) {
return (int)(((long long)(x + 1) * nd + tot - 1) / tot) - 1;
}
__device__ __noinline__ void va3_merge(int B, int tid, int warp, int lane, int nctas, int rpi, int per, int items,
int* sitem, const int* __restrict__ seq_lens, int* __restrict__ ws,
const float* __restrict__ o_part, const float* __restrict__ ml_part,
const __nv_bfloat16* __restrict__ qkv16, const float* __restrict__ v_scale,
__nv_bfloat16* __restrict__ out, uint32_t sbase, unsigned char* smem) {
int exitv = 0;
for (int it0 = blockIdx.x;; it0 += nctas) {
if (tid == 0) {
const int it = it0 < items ? it0 : -1;
if (it >= 0) {
const int b = it / per;
const int sqb = seq_lens[b], T = (sqb + L + KT - 1) / KT;
int d;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(d) : "l"(ws + V3Ws::DONE + b) : "memory");
if (d >= T) break;
__nanosleep(64);
}
}
sitem[0] = it;
sitem[1] = it >= 0 ? ld_relaxed(ws + V3Ws::NSLOT + it / per) : 0;
}
bar_sync(5, 256);
const int it = sitem[0], ns = sitem[1], first = V3_DET ? sitem[2] : -1;
bar_sync(5, 256);
if (it < 0) break;
const int b = it / per, r0 = (it % per) * rpi;
VTR(3);
merge_rows4(b, r0, r0 + rpi, ns, V3_MAXSLOT, o_part, ml_part, qkv16, v_scale, out, warp, lane, first,
sbase + warp * 8192, reinterpret_cast<const float*>(smem + warp * 8192),
sbase + V3Smem::QOFF + warp * 2048, reinterpret_cast<const float*>(smem + V3Smem::QOFF + warp * 2048));
if (it0 + nctas >= items) break;
}
if (tid == 0) {
__threadfence();
exitv = atomicAdd(ws + V3Ws::EXITC, 1);
}
if (tid == 0 && exitv == nctas - 1) {
for (int i = 0; i < V3Ws::INTS; i++) ws[i] = 0;
}
}
__global__ void __launch_bounds__(256 + 32 * V3_PW, 2) va3_kernel(
const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
const int* __restrict__ page_table, int max_pages, int pshift, const int* __restrict__ seq_lens, int B,
float scale_log2, float* __restrict__ o_part, float* __restrict__ ml_part,
const __nv_bfloat16* __restrict__ qkv16, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
int* __restrict__ ws) {
using SM = V3Smem;
constexpr int S = SM::STAGES, SC = V3_SC, C = V3_C;
const int pmask = (1 << pshift) - 1;
extern __shared__ __align__(1024) unsigned char smem[];
const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
VTR(0);
PDL_TRIGGER();
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const uint32_t full0 = sbase + SM::BAROFF, empty0 = full0 + S * 8, qfull0 = empty0 + S * 8, qempty0 = qfull0 + 16;
V3Meta* meta = reinterpret_cast<V3Meta*>(smem + SM::METAOFF);
if (tid == 0) {
#pragma unroll
for (int s = 0; s < S; s++) {
#if V3_PMAP
static_assert(V3_PW == 2, "separate mapper and copy warps");
mbar_init(full0 + 8 * s, 33);
#else
mbar_init(full0 + 8 * s, 32 * V3_PW + 1);
#endif
mbar_init(empty0 + 8 * s, 8);
}
for (int k = 0; k < 2; k++) {
mbar_init(qfull0 + 8 * k, 32);
mbar_init(qempty0 + 8 * k, 8);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();

int* rowsm = reinterpret_cast<int*>(smem + SM::ROWOFF);
if (warp == 9) {
const int r4 = lane >> 3, s8 = lane & 7;
const uint8_t *lpk, *lpv;
asm("mov.b64 %0, %1;" : "=l"(lpk) : "l"(kc + s8 * 16));
asm("mov.b64 %0, %1;" : "=l"(lpv) : "l"(vc + s8 * 16));
const uint32_t lpd0 = 128 * r4 + ((s8 ^ r4) << 4), lpd1 = 128 * r4 + ((s8 ^ (r4 + 4)) << 4);
#pragma unroll 1
for (int u = 0;; u++) {
const int s = u % S;
bar_sync(3, 64);
if (meta[s].flags & V3_END) {
cp_mbar_arrive(full0 + 8 * s);
break;
}
#if V3_PMAP
const int cra = rowsm[s * 64 + lane];
const int crb = rowsm[s * 64 + 32 + lane];
#else
const int crb = rowsm[s * 32 + lane];
#endif
const uint32_t st = sbase + s * SM::STAGE;
#pragma unroll
#if V3_PMAP
for (int j = 0; j < 16; j++) {
const uint32_t row = (uint32_t)__shfl_sync(0xffffffffu, j < 8 ? cra : crb, (4 * j + r4) & 31);
#else
for (int j = 8; j < 16; j++) {
const uint32_t row = (uint32_t)__shfl_sync(0xffffffffu, crb, (4 * j + r4) & 31);
#endif
const uint32_t d = st + 512 * j + ((j & 1) ? lpd1 : lpd0);
cp16(d, lpk + (size_t)row * (HKV * HD));
cp16(d + SM::KSTAGE, lpv + (size_t)row * (HKV * HD));
}
cp_mbar_arrive(full0 + 8 * s);
}
cp_wait<0>();
return;
}
if (warp == 8) {
const int sq = lane < B ? seq_lens[lane] : 0;
const int T = lane < B ? (sq + L + KT - 1) / KT : 0;
const int nctas = gridDim.x, c = blockIdx.x;
const int n = lane < B ? sq + L : 0;
int Ssum = n;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) Ssum += __shfl_xor_sync(0xffffffffu, Ssum, o);
int Sx = n;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int v = __shfl_up_sync(0xffffffffu, Sx, o);
if (lane >= o) Sx += v;
}
const int share = (int)((long long)nctas * Sx / Ssum) - (int)((long long)nctas * (Sx - n) / Ssum);
const int sb = n > 0 ? min(V3_HCAP, max(1, share)) : 0;
int P = sb;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int v = __shfl_up_sync(0xffffffffu, P, o);
if (lane >= o) P += v;
}
const unsigned hm = __ballot_sync(0xffffffffu, sb > 0 && c >= P - sb && c < P);
const int dyn0 = max(0, min(P, nctas) - min(P - sb, nctas)) * SC;
int home = hm ? __ffs(hm) - 1 : 0;
const int jrank = hm ? c - (__shfl_sync(0xffffffffu, P, home) - __shfl_sync(0xffffffffu, sb, home)) : 0;
int cb = home, ct = jrank * SC, ct1 = min(__shfl_sync(0xffffffffu, T, home), (jrank + 1) * SC);
if (!hm) ct = ct1 = 0;
bool waited = false, pend_ok = false, alive = true, tail = false, dry = !hm;
int pend = 0, pendk = 0;
auto wait_pdl = [&]() {
if (!waited) {
PDL_WAIT();
waited = true;
}
};
auto issue_claim = [&](int k) {
wait_pdl();
if (lane == 0) pend = atomicAdd(ws + V3Ws::CNT + home, k);
pendk = k;
pend_ok = true;
};
auto next_tile = [&](int& b, int& tt) -> bool {
while (ct >= ct1) {
if (!alive) return false;
int t0 = -1, k = C, Th = 0;
if (!dry) {
if (!pend_ok) issue_claim(tail ? 1 : C);
t0 = __shfl_sync(0xffffffffu, dyn0, home) + __shfl_sync(0xffffffffu, pend, 0);
k = pendk;
Th = __shfl_sync(0xffffffffu, T, home);
pend_ok = false;
}
if (t0 < 0 || t0 >= Th) {
dry = true;
t0 = -1;
wait_pdl();
unsigned full_ = 0u;
for (;;) {
const int left = lane < B && !((full_ >> lane) & 1) ? T - dyn0 - ld_relaxed(ws + V3Ws::CNT + lane) : -1;
int bl = left, bi = lane;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
const int ol = __shfl_xor_sync(0xffffffffu, bl, o), oi = __shfl_xor_sync(0xffffffffu, bi, o);
if (ol > bl || (ol == bl && oi < bi)) { bl = ol; bi = oi; }
}
if (bl <= 0) break;
int mb = 0;
if (lane == 0) mb = atomicAdd(ws + V3Ws::MEMB + bi, 1);
if (__shfl_sync(0xffffffffu, mb, 0) + __shfl_sync(0xffffffffu, sb, bi) >= V3_MAXSLOT) {
full_ |= 1u << bi;
continue;
}
k = bl > V3_EG * max(1, __shfl_sync(0xffffffffu, sb, bi)) ? C : 2;
int cc = 0;
if (lane == 0) cc = atomicAdd(ws + V3Ws::CNT + bi, k);
cc = __shfl_sync(0xffffffffu, cc, 0) + __shfl_sync(0xffffffffu, dyn0, bi);
if (cc < __shfl_sync(0xffffffffu, T, bi)) {
home = bi;
t0 = cc;
Th = __shfl_sync(0xffffffffu, T, bi);
dry = false;
break;
}
}
if (t0 < 0) {
alive = false;
return false;
}
}
cb = home;
ct = t0;
ct1 = min(Th, t0 + k);
issue_claim(Th - ct1 <= V3_EG * max(1, __shfl_sync(0xffffffffu, sb, home)) ? 2 : C);
}
b = cb;
tt = ct++;
return true;
};
const int* ptb = page_table;
auto row_of = [&](int b, int kpos) { return (int)__ldg(ptb + (size_t)b * max_pages + (kpos >> pshift)); };
constexpr int AH = V3_AH;
int lb[AH], lt[AH], la[AH], lbb[AH];
auto fill = [&](int i) {
int b = -1, tt = 0;
if (next_tile(b, tt)) {
const int sqb = __shfl_sync(0xffffffffu, sq, b), k1 = sqb + L, kt = tt * KT;
la[i] = row_of(b, min(kt + lane, k1 - 1));
lbb[i] = row_of(b, min(kt + lane + 32, k1 - 1));
}
lb[i] = b;
lt[i] = tt;
};
#pragma unroll
for (int i = 0; i < AH - 1; i++) fill(i);
if (lane == 0) *reinterpret_cast<volatile int*>(smem + SM::BAROFF + (2 * S + 4) * 8 + 8) = lb[0];
asm volatile("bar.arrive 4, 288;" ::: "memory");
int prev_b = -1, kseg = -1, segstart = 0, slot = 0;
bool q0pending = false;
const int r4 = lane >> 3, s8 = lane & 7;
const uint8_t *lpk, *lpv;
asm("mov.b64 %0, %1;" : "=l"(lpk) : "l"(kc + s8 * 16));
asm("mov.b64 %0, %1;" : "=l"(lpv) : "l"(vc + s8 * 16));
const uint32_t lpd0 = 128 * r4 + ((s8 ^ r4) << 4), lpd1 = 128 * r4 + ((s8 ^ (r4 + 4)) << 4);
auto load_q = [&](int b, int k) {
const uint32_t qb = sbase + SM::QOFF + (k & 1) * (HKV * 64 * HD);
const uint8_t* src = q8 + (size_t)b * L * HQ * HD;
#pragma unroll
for (int x = 0; x < 16; x++) {
const int o = (x * 32 + lane) * 16, tok = o >> 10, head = (o >> 6) & 15, kb = (o >> 4) & 3;
const int hh = head >> 3, r = tok * 8 + (head & 7);
cp16(qb + hh * (64 * HD) + (kb * 8 + (r >> 3)) * 128 + (r & 7) * 16, src + o);
}
cp_mbar_arrive(qfull0 + 8 * (k & 1));
};
int q0b = 0;
auto step = [&](int u, int i) -> bool {
fill((i + AH - 1) % AH);
const int b = lb[i], s = u % S;
if (q0pending && (waited || u >= S - 1 || b < 0 || b != prev_b ||
lt[i] * KT + KT > __shfl_sync(0xffffffffu, sq, b < 0 ? 0 : b))) {
wait_pdl();
load_q(q0b, 0);
q0pending = false;
}
if (u >= S) mbar_wait(empty0 + 8 * s, ((u / S) - 1) & 1);
if (b < 0) {
if (lane == 0) meta[s].flags = V3_END;
bar_sync(3, 64);
#if V3_PMAP
#else
cp_mbar_arrive(full0 + 8 * s);
#endif
if (lane == 0) mbar_arrive(full0 + 8 * s);
return false;
}
const int tt = lt[i], sqb = __shfl_sync(0xffffffffu, sq, b), k1 = sqb + L, ktc = tt * KT;
int flags = 0;
if (b != prev_b) {
flags |= V3_NEW;
kseg++;
segstart = u;
if (kseg == 0) {
q0pending = !V3_Q0C;
q0b = b;
} else {
wait_pdl();
if (kseg >= 2) mbar_wait(qempty0 + 8 * (kseg & 1), ((kseg >> 1) - 1) & 1);
load_q(b, kseg);
}
}
if (lb[(i + 1) % AH] != b) {
flags |= V3_LAST;
wait_pdl();
if (lane == 0) slot = atomicAdd(ws + V3Ws::NSLOT + b, 1);
slot = __shfl_sync(0xffffffffu, slot, 0);
}
if (ktc + KT > sqb) wait_pdl();
if (q0pending && waited) {
load_q(q0b, 0);
q0pending = false;
}
if (lane == 0) {
meta[s].b = b;
meta[s].kbase = ktc;
meta[s].seq = sqb;
meta[s].flags = flags;
meta[s].slot = slot;
meta[s].segtiles = u - segstart + 1;
}
const int cra = (la[i] << pshift) + (min(ktc + lane, k1 - 1) & pmask);
const int crb = (lbb[i] << pshift) + (min(ktc + lane + 32, k1 - 1) & pmask);
const uint32_t st = sbase + s * SM::STAGE;
#if V3_PMAP
rowsm[s * 64 + lane] = cra;
rowsm[s * 64 + 32 + lane] = crb;
#else
rowsm[s * 32 + lane] = crb;
#endif
bar_sync(3, 64);
#if V3_PMAP
constexpr int JN = 0;
#else
constexpr int JN = 8;
#endif
#pragma unroll
for (int j = 0; j < JN; j++) {
const uint32_t row = (uint32_t)__shfl_sync(0xffffffffu, j < 8 ? cra : crb, (4 * j + r4) & 31);
const uint32_t d = st + 512 * j + ((j & 1) ? lpd1 : lpd0);
cp16(d, lpk + (size_t)row * (HKV * HD));
cp16(d + SM::KSTAGE, lpv + (size_t)row * (HKV * HD));
}
#if V3_PMAP
#else
cp_mbar_arrive(full0 + 8 * s);
#endif
if (lane == 0) mbar_arrive(full0 + 8 * s);
prev_b = b;
return true;
};
static_assert(AH == 4 || V3_S1, "the producer loop is unrolled by the lookahead");
#pragma unroll 1
for (int u = 0;; u++) {
if (!step(u, 0)) break;
#pragma unroll
for (int k = 0; k < AH - 1; k++) {
lb[k] = lb[k + 1];
lt[k] = lt[k + 1];
la[k] = la[k + 1];
lbb[k] = lbb[k + 1];
}
}
cp_wait<0>();
return;
}

const int h = warp >> 2, mt = warp & 3, wtid = tid & 127;
const uint32_t vt0 = sbase + SM::VTOFF + h * SM::VT;
if (wtid < 64) asm volatile("st.shared.v2.u32 [%0], {%1, %1};" :: "r"(vt0 + 4096 + wtid * 8), "r"(0x38383838u) : "memory");
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
bar_sync(1 + h, 128);
float m_a = -1e30f, m_b = -1e30f;
float acc[32];
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
float lsum[4] = {0.f, 0.f, 0.f, 0.f};
const uint32_t c2 = f2h2(scale_log2, scale_log2);
uint32_t nma = f2h2(1e4f, 1e4f), nmb = nma;
const float inv_scale = 1.f / scale_log2;
uint32_t thr = 0xFC00FC00u;
const int vw = lane >> 2, vq = lane & 3;
const uint32_t vsrc0 = SM::KSTAGE + (16 * mt + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128;
const uint32_t vsoff0 = vsrc0 + (((4 * h + 0 + (lane >> 4)) ^ (lane & 7)) << 4);
const uint32_t vsoff1 = vsrc0 + (((4 * h + 2 + (lane >> 4)) ^ (lane & 7)) << 4);
const uint32_t vdoff = 64 * 2 * vw + ((mt ^ (vw & 3)) << 4) + 4 * vq;
const int ra = mt * 16 + g, rb = ra + 8;
{
bar_sync(4, 288);
const int b0 = *reinterpret_cast<volatile int*>(smem + SM::BAROFF + (2 * S + 4) * 8 + 8);
PDL_WAIT();
if (b0 >= 0) {
const uint32_t qs = sbase + SM::QOFF + h * (64 * HD);
#pragma unroll
for (int x = 0; x < 2; x++) {
const int pc = wtid + 128 * x, r = pc >> 2, kb = pc & 3;
cp16(qs + (kb * 8 + (r >> 3)) * 128 + (r & 7) * 16, q8 + (((size_t)b0 * L + r / 8) * HQ + h * GROUP + r % 8) * HD + kb * 16);
}
asm volatile("cp.async.commit_group;");
cp_wait<0>();
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
bar_sync(1 + h, 128);
}
int kseg = -1;
uint64_t qd0 = 0, qd1 = 0;
bool did = false;
bool vt_ready = false;
#pragma unroll 1
for (int u = 0;; u++) {
const int stage = u % S;
mbar_wait(full0 + 8 * stage, (u / S) & 1);
const int4 m0 = *reinterpret_cast<const int4*>(&meta[stage]);
const int2 m1 = *reinterpret_cast<const int2*>(&meta[stage].slot);
const int b = m0.x, kbase = m0.y, seq = m0.z, flags = m0.w;
if (flags & V3_END) {
break;
}
if (!did) {
VTR(1);
did = true;
}
if (flags & V3_NEW) {
kseg++;
if (!V3_Q0C || kseg > 0) mbar_wait(qfull0 + 8 * (kseg & 1), ((kseg - V3_Q0C) >> 1) & 1);
const uint32_t qs = sbase + SM::QOFF + (kseg & 1) * (HKV * 64 * HD) + h * (64 * HD);
qd0 = wg_desc(qs);
qd1 = wg_desc(qs + 2 * 1024);
}
const uint32_t st = sbase + stage * SM::STAGE;
const uint32_t vbuf = vt0 + (V3_VT1 || V3_VTL ? 0 : (u & 1) * SM::VT);
auto build_vt = [&](uint32_t sst, uint32_t vb) {
uint32_t r0[4], r1[4];
ldsm_x4_t(r0, sst + vsoff0);
ldsm_x4_t(r1, sst + vsoff1);
const uint32_t vd = vb + vdoff;
const uint32_t w0[4] = {__byte_perm(r0[0], r0[1], 0x6420), __byte_perm(r0[0], r0[1], 0x7531),
__byte_perm(r0[2], r0[3], 0x6420), __byte_perm(r0[2], r0[3], 0x7531)};
const uint32_t w1[4] = {__byte_perm(r1[0], r1[1], 0x6420), __byte_perm(r1[0], r1[1], 0x7531),
__byte_perm(r1[2], r1[3], 0x6420), __byte_perm(r1[2], r1[3], 0x7531)};
#pragma unroll
for (int e = 0; e < 4; e++) {
asm volatile("st.shared.b32 [%0], %1;" :: "r"(vd + 64 * (16 * (e >> 1) + (e & 1))), "r"(w0[e]) : "memory");
asm volatile("st.shared.b32 [%0], %1;" :: "r"(vd + 64 * (32 + 16 * (e >> 1) + (e & 1))), "r"(w1[e]) : "memory");
}
};
uint32_t sh[16];
#pragma unroll
for (int i = 0; i < 16; i++) {
sh[i] = 0u;
keepu(sh[i]);
}
if (!(V3_ABL & 2)) {
wg_fence();
wg_qk_h(sh, qd0, wg_desc_sw128(st + h * 64), 0);
wg_qk_h(sh, qd1, wg_desc_sw128(st + h * 64 + 32), 1);
wg_commit();
wg_wait<0>();
} else {
#pragma unroll
for (int x = 0; x < 16; x++) sh[x] = 0x3C003C00u ^ (u * 0x00010001u) ^ x;
}
#pragma unroll
for (int i = 0; i < 16; i++) keepu(sh[i]);
__syncwarp();
if (lane == 0) {
if (flags & V3_LAST) mbar_arrive(qempty0 + 8 * (kseg & 1));
}
if (kbase + KT > seq) {
const int pa = seq + ra / 8, pb = seq + rb / 8;
#pragma unroll
for (int nn = 0; nn < 8; nn++)
#pragma unroll
for (int r = 0; r < 2; r++) {
const int kp = kbase + nn * 8 + 2 * q, pq = r ? pb : pa;
const uint32_t lo = kp > pq ? 0xFC00u : 0u, hi = kp + 1 > pq ? 0xFC000000u : 0u;
const uint32_t keep = (lo ? 0u : 0xFFFFu) | (hi ? 0u : 0xFFFF0000u);
sh[2 * nn + r] = (sh[2 * nn + r] & keep) | lo | hi;
}
}
uint32_t pf[2][4];
{
const uint32_t mxa = hmax2(hmax2(hmax2(sh[0], sh[2]), hmax2(sh[4], sh[6])), hmax2(hmax2(sh[8], sh[10]), hmax2(sh[12], sh[14])));
const uint32_t mxb = hmax2(hmax2(hmax2(sh[1], sh[3]), hmax2(sh[5], sh[7])), hmax2(hmax2(sh[9], sh[11]), hmax2(sh[13], sh[15])));
uint32_t mx = hmax2(__byte_perm(mxa, mxb, 0x5410), __byte_perm(mxa, mxb, 0x7632));
if (__any_sync(0xffffffffu, hgt2_any(mx, thr))) {
mx = hmax2(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
mx = hmax2(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
const float2 mxf = h2f2(mx);
const float nxa = mxf.x * scale_log2, nxb = mxf.y * scale_log2;
if (nxa > m_a) {
nma = f2h2(8.f - nxa, 8.f - nxa);
const float mn = 8.f - h2f2(nma).x, ca = ex2f(m_a - mn);
m_a = mn;
lsum[0] *= ca;
lsum[1] *= ca;
#pragma unroll
for (int nn = 0; nn < 8; nn++) { acc[4 * nn] *= ca; acc[4 * nn + 1] *= ca; }
}
if (nxb > m_b) {
nmb = f2h2(8.f - nxb, 8.f - nxb);
const float mn = 8.f - h2f2(nmb).x, cb = ex2f(m_b - mn);
m_b = mn;
lsum[2] *= cb;
lsum[3] *= cb;
#pragma unroll
for (int nn = 0; nn < 8; nn++) { acc[4 * nn + 2] *= cb; acc[4 * nn + 3] *= cb; }
}
thr = f2h2(m_a * inv_scale, m_b * inv_scale);
}
uint32_t e8[16];
#pragma unroll
for (int i = 0; i < 16; i++) {
const uint32_t xa = hfma2(sh[i], c2, (i & 1) ? nmb : nma);
const bool poly = V3_PMASK ? (V3_PMASK >> i) & 1
: V3_PEXP > 8 ? (i & 1) || (i >> 1) < V3_PEXP - 8 : (i & 1) && (i >> 1) < V3_PEXP;
e8[i] = (V3_ABL & 8) ? (sh[i] ^ nma) & 0xFFFFu : e4m3x2_h2(poly ? hex2_poly(xa) : hex2(xa));
}
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
pf[kk][0] = e8[8 * kk] | (e8[8 * kk + 2] << 16);
pf[kk][1] = e8[8 * kk + 1] | (e8[8 * kk + 3] << 16);
pf[kk][2] = e8[8 * kk + 4] | (e8[8 * kk + 6] << 16);
pf[kk][3] = e8[8 * kk + 5] | (e8[8 * kk + 7] << 16);
}
}
#pragma unroll
for (int i = 0; i < 32; i++) keepf(acc[i]);
#pragma unroll
for (int kk = 0; kk < 2; kk++)
#pragma unroll
for (int i = 0; i < 4; i++) keepu(pf[kk][i]);
{
build_vt(st, vbuf);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
bar_sync(1 + h, 128);
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * stage);
}
{
wg_fence();
wg_pv72(acc, lsum, pf[0], wg_desc_sw64(vbuf));
wg_pv72(acc, lsum, pf[1], wg_desc_sw64(vbuf) + 2);
wg_commit();
wg_wait<0>();
}
#pragma unroll
for (int i = 0; i < 32; i++) keepf(acc[i]);
#pragma unroll
for (int i = 0; i < 4; i++) keepf(lsum[i]);
if (flags & V3_LAST) {
const int slot = m1.x, segtiles = m1.y;
const size_t base = (V3_DET ? (size_t)slot : (size_t)b * V3_MAXSLOT + slot) * HQ * L;
#pragma unroll
for (int r = 0; r < 2; r++) {
const int row = r ? rb : ra, idx = (row / 8) * HQ + h * GROUP + row % 8;
float* o = o_part + (base + idx) * HD;
#pragma unroll
for (int nn = 0; nn < 8; nn++)
*reinterpret_cast<float2*>(o + nn * 8 + 2 * q) = make_float2(acc[4 * nn + 2 * r], acc[4 * nn + 2 * r + 1]);
const float mm = r ? m_b : m_a;
if (q == 0) *reinterpret_cast<float2*>(ml_part + (base + idx) * 2) = make_float2(mm <= -1e29f ? -INFINITY : mm, lsum[2 * r]);
}
__threadfence();
bar_sync(5, 256);
if (tid == 0) atomicAdd(ws + V3Ws::DONE + b, segtiles);
m_a = m_b = -1e30f;
nma = nmb = f2h2(1e4f, 1e4f);
thr = 0xFC00FC00u;
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
#pragma unroll
for (int i = 0; i < 4; i++) lsum[i] = 0.f;
}
}
VTR(2);
{
const int nctas = gridDim.x;
int rpi = (128 * B + nctas - 1) / nctas;
rpi = rpi <= 1 ? 1 : rpi <= 2 ? 2 : rpi <= 4 ? 4 : rpi <= 8 ? 8 : rpi <= 16 ? 16 : rpi <= 32 ? 32 : rpi <= 64 ? 64 : 128;
const int per = 128 / rpi, items = B * per;
int* sitem = reinterpret_cast<int*>(smem + SM::BAROFF + (2 * S + 4) * 8);
va3_merge(B, tid, warp, lane, nctas, rpi, per, items, sitem, seq_lens, ws, o_part, ml_part, qkv16, v_scale, out,
sbase, smem);
}
}

template <typename K>
static int resident(K kern, int threads, int smem) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
int dev, sms, n;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, threads, smem);
return n * sms;
}

void vattend(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, int64_t page,
torch::Tensor seq_lens, double scale_log2, int64_t ctas, torch::Tensor o_part, torch::Tensor ml_part,
int64_t nsplit, torch::Tensor qkv16, torch::Tensor v_scale, torch::Tensor out, torch::Tensor mctr,
int64_t variant) {
TORCH_CHECK(false, "vattend: build with -DVA_EXP=1");
}

void vattend3(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, int64_t page,
torch::Tensor seq_lens, double scale_log2, int64_t ctas, torch::Tensor o_part, torch::Tensor ml_part,
torch::Tensor qkv16, torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws) {
auto stream = c10::cuda::getCurrentCUDAStream();
const int B = seq_lens.size(0), max_pages = page_table.size(1);
int pshift = 0;
while ((1 << pshift) < page) pshift++;
TORCH_CHECK((1 << pshift) == page && B <= 32 && ws.numel() >= V3Ws::INTS, "vattend3");
static int cap = 0;
if (cap == 0) cap = resident(va3_kernel, 256 + 32 * V3_PW, V3Smem::bytes);
const int n = (int)std::min<int64_t>(ctas, cap);
const int64_t slots = V3_DET ? (int64_t)n + B : (int64_t)B * V3_MAXSLOT;
TORCH_CHECK(o_part.numel() >= slots * HQ * L * HD && ml_part.numel() >= slots * HQ * L * 2, "vattend3: o_part");
launch_pdl(va3_kernel, dim3(n), dim3(256 + 32 * V3_PW), V3Smem::bytes, stream,
reinterpret_cast<const uint8_t*>(q8.data_ptr()), reinterpret_cast<const uint8_t*>(kc.data_ptr()),
reinterpret_cast<const uint8_t*>(vc.data_ptr()), page_table.data_ptr<int>(), max_pages, pshift,
seq_lens.data_ptr<int>(), B, (float)scale_log2, o_part.data_ptr<float>(), ml_part.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(qkv16.data_ptr()), v_scale.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), ws.data_ptr<int>());
}
void vattend4(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, int64_t page,
torch::Tensor seq_lens, double scale_log2, int64_t ctas, torch::Tensor o_part, torch::Tensor ml_part,
torch::Tensor qkv16, torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws) {
TORCH_CHECK(false, "vattend4: build with -DVA_EXP=1");
}
torch::Tensor vtrace() {
auto t = torch::zeros({1024, 6}, torch::dtype(torch::kInt64));
return t;
}
torch::Tensor vprof(bool reset) {
auto t = torch::zeros({2, 16}, torch::dtype(torch::kInt64));
return t;
}

std::vector<int64_t> vocc(int64_t variant) {
TORCH_CHECK(variant == 3, "vocc: build with -DVA_EXP=1 for the other variants");
const void* k = (const void*)va3_kernel;
const int smem = V3Smem::bytes, thr = 256 + 32 * V3_PW;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
int n = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, thr, smem);
cudaFuncAttributes fa;
cudaFuncGetAttributes(&fa, k);
return {n, fa.numRegs, (int64_t)fa.localSizeBytes, smem};
}
"""
okc_vattn_CPP_SRC = r"""
void vattend(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, int64_t page,
						 torch::Tensor seq_lens, double scale_log2, int64_t ctas, torch::Tensor o_part, torch::Tensor ml_part,
						 int64_t nsplit, torch::Tensor qkv16, torch::Tensor v_scale, torch::Tensor out, torch::Tensor mctr,
						 int64_t variant);
torch::Tensor vprof(bool reset);
torch::Tensor vtrace();
std::vector<int64_t> vocc(int64_t variant);
void vattend3(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, int64_t page,
							torch::Tensor seq_lens, double scale_log2, int64_t ctas, torch::Tensor o_part, torch::Tensor ml_part,
							torch::Tensor qkv16, torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws);
void vattend4(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, int64_t page,
							torch::Tensor seq_lens, double scale_log2, int64_t ctas, torch::Tensor o_part, torch::Tensor ml_part,
							torch::Tensor qkv16, torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws);
"""
okc_vattn__ext = None
okc_vattn__mapped_ext = None
okc_vattn__dispatch = None
okc_vattn_EG = 6
okc_vattn_AH = 3
okc_vattn_PEXP = 3
def okc_vattn__build(pmap=False):
	flags = ''.replace(',', ' ').split()
	return load_inline(name='okc_vattn_pm1_' + ('map' if pmap else 'base') + '' + '', cpp_sources=okc_vattn_CPP_SRC, cuda_sources=okc_vattn_CUDA_SRC, functions=['vattend3'], extra_cflags=['-fno-gnu-unique'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '-Xcompiler=-fno-gnu-unique', *flags, *(['-DV3_PMAP=1'] if pmap else []), *[], *['-DV3_VTL=1'], *['-DV3_S1=1'], *[f'-DV3_EG={okc_vattn_EG}'], *['-DV3_M1=1'], *['-DV3_LP=1'], *[f'-DV3_AH={okc_vattn_AH}'], *[f'-DV3_PEXP={okc_vattn_PEXP}']])
class okc_vattn__MapperDispatch:

	def __init__(self, base, mapped):
		self.base = base
		self.mapped = mapped

	def vattend3(self, *args):
		mod = self.mapped if args[3].shape[0] > 16 else self.base
		return mod.vattend3(*args)

	def __getattr__(self, name):
		return getattr(self.base, name)
def okc_vattn_module():
	global okc_vattn__ext, okc_vattn__mapped_ext, okc_vattn__dispatch
	if okc_vattn__ext is None:
		okc_vattn__ext = okc_vattn__build()
	if okc_vattn__mapped_ext is None:
		okc_vattn__mapped_ext = okc_vattn__build(True)
	if okc_vattn__dispatch is None:
		okc_vattn__dispatch = okc_vattn__MapperDispatch(okc_vattn__ext, okc_vattn__mapped_ext)
	return okc_vattn__dispatch
	return okc_vattn__ext
okc_vattn_MAXSLOT = 48
okc_vattn_CTAS = 264
def okc_vattn_buffers(B, device):
	shape = (B, okc_vattn_MAXSLOT)
	return (torch.empty(*shape, 16 * 8, 64, dtype=torch.float32, device=device), torch.empty(*shape, 16 * 8, 2, dtype=torch.float32, device=device), torch.zeros(160, dtype=torch.int32, device=device))

# ---- vsa.py as okc_vsa
okc_vsa_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define VSA_P32 1
#define VSA_LAZY 0.f
#define VSA_LPROBE 0
#define VSA_LOOPREP 1
#define VSA_SZERO 0
#define VSA_QRED 0
#define VSA_GMP 0
#define VSA_GMD 1
#define VSA_QGATE 99
#ifndef VSA_QG
#define VSA_QG 0
#endif
#define VT_(k) do {} while (0)
#define VTT(k, t) do {} while (0)
#define VCLK(k, dep) do {} while (0)

namespace {
constexpr int HQ = 16, HKV = 2, HD = 64, KT = 64, L = 8, QKV = 2304, GROUP = 8;
constexpr int KSTAGE = 8192, VTH = 4608, STAGE = KSTAGE + 2 * VTH;
__host__ __device__ constexpr int vraw(int key) { return KSTAGE + (key < 32 ? key * 128 : VTH + (key - 32) * 128); }
constexpr int PRW = 272, OB = 256;

template <int C, int S, int MODE>
struct Geo {
static constexpr int ROWS = MODE == 2 ? 128 : (128 + C - 1) / C;
static constexpr int NTMAX = (33 + C - 1) / C;
static constexpr int OFF_Q = S * STAGE;
static constexpr int OFF_G = OFF_Q + 8192;
static constexpr int OFF_E = OFF_G + (MODE == 2 ? 0 : ROWS * 256);
static constexpr int OFF_N = OFF_E + NTMAX * KT * 4;
static constexpr int OFF_X = OFF_N + 2048;
static constexpr int OFF_R = OFF_X + 512;
static constexpr int OFF_B = OFF_R + 2048;
static constexpr int OFF_TOK = OFF_B + (3 * S + 4 + C) * 8;
static constexpr int OFF_P = (OFF_TOK + 8 + 15) / 16 * 16;
static constexpr int SMEM = OFF_P + (MODE == 3 ? C * ROWS * PRW : 0);
static_assert(128 * PRW * 2 <= S * STAGE, "the partials (staged, or a parity's f32 rows) fit in the stages");
};

__device__ __forceinline__ void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t a, int parity) {
asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_mbar_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async16(uint32_t raddr, uint4 d, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(raddr), "r"(d.x), "r"(d.y), "r"(d.z), "r"(d.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint8_t to_e4m3(float v) { return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }

__device__ __forceinline__ uint64_t wg_desc(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(1024 >> 4) << 16) | ((uint64_t)(128 >> 4) << 32);
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint64_t wg_desc_sw64(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wg_qk_ss(float* d, uint64_t adesc, uint64_t bdesc) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "l"(adesc), "l"(bdesc), "r"(1));
}
__device__ __forceinline__ void wg_pv72(float* d, float* l, const uint32_t* a, uint64_t desc) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
"+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
__device__ __forceinline__ void wg_pv64(float* d, const uint32_t* a, uint64_t desc) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
__device__ __forceinline__ void wg_qk_ss_d(float* d, uint64_t adesc, uint64_t bdesc, int accumulate) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "l"(adesc), "l"(bdesc), "r"(accumulate));
}
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit_wait() {
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
}
__device__ __forceinline__ void keepf(float& v) { asm volatile("" : "+f"(v) :: "memory"); }
__device__ __forceinline__ void keepu(uint32_t& v) { asm volatile("" : "+r"(v) :: "memory"); }
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void wg_qk_h(uint32_t* d, uint64_t adesc, uint64_t bdesc, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
: "l"(adesc), "l"(bdesc), "r"(acc));
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ uint32_t hex2(uint32_t a) { uint32_t d; asm("ex2.approx.f16x2 %0, %1;" : "=r"(d) : "r"(a)); return d; }
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t a) { uint16_t d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(a)); return d; }
__device__ __forceinline__ uint32_t f2h2(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ float2 h2f2(uint32_t v) { return __half22float2(*reinterpret_cast<__half2*>(&v)); }
__device__ __forceinline__ float ex2f(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
return y;
}
__device__ __forceinline__ void ldsm_x4_t2(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
}

struct VsaArgs {
const void* qkv;
int nparts;
size_t pstride;
const int64_t* pos;
const int64_t* cache_loc;
float inv_freq[32];
const float* k_scale;
const float* v_scale;
uint8_t* kc;
uint8_t* vc;
const int* page_table;
int max_pages;
const int* seq_lens;
int window, rope;
float scale_log2;
__nv_bfloat16* out;
#if VSA_QG
unsigned* qg;
#endif
};

#if VSA_QG
__device__ __noinline__ void qg_spin(const unsigned* p, unsigned target) {
unsigned v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
if (v >= target) return;
unsigned long long t0;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
for (;;) {
__nanosleep(64);
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
if (v >= target) break;
unsigned long long t1;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
if (t1 - t0 > 1000000000ull) {
atomicAdd(const_cast<unsigned*>(p) + 4, 1u);
__trap();
}
}
}
__device__ __noinline__ void qg_passed(unsigned* qg, unsigned ctas) {
if (atomicAdd(qg + 3, 1u) == ctas - 1) {
qg[0] = 0u;
qg[1] = 0u;
qg[3] = 0u;
__threadfence();
}
}
#endif

template <int C>
__device__ __forceinline__ int tile_start(int c, int nt) { return c * (nt / C) + min(c, nt % C); }
template <int C>
__device__ __forceinline__ int tile_owner(int ti, int nt) {
int c = 0;
#pragma unroll
for (int k = 1; k < C; k++) c += (tile_start<C>(k, nt) <= ti);
return c;
}

template <int C>
__device__ __forceinline__ int tile_owner_row(int R) {
int c = 0;
#pragma unroll
for (int k = 1; k < C; k++) c += (k * 128 / C <= R);
return c;
}

__device__ unsigned int g_vsa_cnt[1024];
__device__ unsigned int g_vsa_ep[1024];
__device__ __align__(16) unsigned char g_vsa_part[512 * 128 * PRW];

template <int C, int S, int WG, bool PARTS, int MODE>
__global__ void __launch_bounds__(128 * WG + 32 * (WG / 2 * 2), WG == 2 ? 2 : 1) vsa_kernel(const __grid_constant__ VsaArgs A) {
constexpr bool PUSH = MODE == 1 || MODE == 3, GM = MODE == 2, DED = MODE == 3;
using G = Geo<C, S, MODE>;
constexpr int NC = 128 * WG, NPW = WG / 2 * 2, NT = NC + 32 * NPW, MPP = NC / 8;
extern __shared__ __align__(1024) unsigned char smem[];
const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if VSA_QG
unsigned qv0 = 0u;
if (tid == NC / 2) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(qv0) : "l"(A.qg) : "memory");
#endif
const int b = blockIdx.y;
uint32_t rk_ = blockIdx.x;
if constexpr (!GM) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rk_));
const int rank = (int)rk_;
asm volatile("griddepcontrol.launch_dependents;");
const int r0 = GM ? 0 : rank * 128 / C, nrow = GM ? 128 : (rank + 1) * 128 / C - r0;

const int seq = A.seq_lens[b];
const int lo = A.window ? max(0, seq - A.window + 1) : 0, n = seq + L - lo, nt = (n + KT - 1) / KT;
const int t0 = tile_start<C>(rank, nt), ntile = tile_start<C>(rank + 1, nt) - t0;
const int k0 = lo + t0 * KT, k1 = min(seq + L, k0 + ntile * KT);
const int oend = min(k1, seq);
const uint32_t land0 = sb + G::OFF_B, full0 = land0 + 8 * S, empty0 = full0 + 8 * S, bar_q = empty0 + 8 * S, bar_n = bar_q + 8,
bar_m = bar_n + 8;
if (tid == 0) {
for (int s = 0; s < S; s++) {
mbar_init(land0 + 8 * s, NC / 2 + 1);
mbar_init(full0 + 8 * s, 1);
mbar_init(empty0 + 8 * s, 8);
}
mbar_init(bar_q, GM ? NC / 2 : 1);
mbar_init(bar_n, GM ? NC / 2 : 1);
mbar_init(bar_m, 1);
mbar_init(bar_m + 8 + 8 * C, NPW);
for (int c = 0; c < C; c++) {
mbar_init(bar_m + 8 + 8 * c, 1);
if (PUSH) mbar_expect(bar_m + 8 + 8 * c, 8);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
if (!GM) {
mbar_expect(bar_q, 128 * HD);
int nn = 0;
for (int t = 0; t < L; t++) nn += seq + t >= k0 && seq + t < k1;
mbar_expect(bar_n, nn * 4 * HD);
}
if (PUSH) mbar_expect(bar_m, (VSA_P32 ? C - 1 : C) * nrow * (OB + 8));
}

constexpr int NI = NC / 2, NP = NC - NI, UPP = NP / 8;
const bool prep = tid >= NI && tid < NC;
int* ent = reinterpret_cast<int*>(smem + G::OFF_E);
float* xin = reinterpret_cast<float*>(smem + G::OFF_X);
const int K0 = GM ? 4 * min(max(k0 - seq, 0), L) : rank * 32 / C,
nkv = GM ? 4 * min(max(k1 - seq, 0), L) - K0 : (rank + 1) * 32 / C - K0;
const int nu = nrow + nkv;
constexpr int KVMAX = GM ? 32 : (32 + C - 1) / C;
constexpr int P = (G::ROWS + KVMAX + UPP - 1) / UPP;
const int j = lane & 7, grp = (tid - NI) >> 3;
float4 acc4[P][PARTS ? 8 : 1];
int crow[P];
float rsc = 1.f;
if (!prep) {
constexpr int NG = NI + 32 * NPW;
const int it = tid < NI ? tid : tid - NC + NI;
const int* pt = A.page_table + (size_t)b * A.max_pages;
constexpr int NE = (G::NTMAX * KT + NG - 1) / NG;
int e[NE];
#pragma unroll
for (int i = 0; i < NE; i++) e[i] = k0 + i * NG + it < oend ? __ldg(pt + k0 + i * NG + it) : 0;
for (int i = it; i < S * 2 * 32; i += NG)
*reinterpret_cast<uint4*>(smem + (i >> 6) * STAGE + KSTAGE + ((i >> 5) & 1) * VTH + 4096 + (i & 31) * 16) =
make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
#pragma unroll
for (int i = 0; i < NE; i++)
if (i * NG + it < G::NTMAX * KT) ent[i * NG + it] = e[i];
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
bar_sync(4, NG);
if (tid == 0) VT_(13);
} else {
#if VSA_QG
if (tid == NI && qv0 < 80u) qg_spin(A.qg + 0, 80u);
asm volatile("bar.sync 9, %0;" :: "n"(NP) : "memory");
#else
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
if (tid == NI) VT_(1);
const int pt_ = tid - NI;
#pragma unroll
for (int p = 0; p < P; p++) {
const int u = grp + UPP * p;
if (u >= nrow && u < nu) {
const int kvu = K0 + u - nrow;
crow[p] = A.page_table[(size_t)b * A.max_pages + seq + (kvu >> 2)];
rsc = (kvu >> 1) & 1 ? *A.v_scale : *A.k_scale;
}
}
#pragma unroll
for (int p = 0; p < P; p++) {
const int u = grp + UPP * p;
int tok = 0, col = 0;
if (u < nu) {
if (u < nrow) {
const int R = r0 + u, h = R >> 6, r = R & 63;
tok = r >> 3;
col = (h * GROUP + (r & 7)) * HD;
} else {
const int kvu = K0 + u - nrow;
tok = kvu >> 2;
col = HQ * HD + ((kvu >> 1) & 1) * HKV * HD + (kvu & 1) * HD;
}
}
const size_t off = (size_t)(b * L + tok) * QKV + col + 8 * j;
if constexpr (PARTS) {
#pragma unroll
for (int i = 0; i < 4; i++)
#pragma unroll
for (int hf = 0; hf < 2; hf++)
acc4[p][2 * i + hf] = u < nu && i < A.nparts
? __ldcg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(A.qkv) + off + i * A.pstride) + hf)
: make_float4(0.f, 0.f, 0.f, 0.f);
} else {
const uint4 w = u < nu ? __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(A.qkv) + off)) : make_uint4(0, 0, 0, 0);
acc4[p][0] = make_float4(__uint_as_float(w.x), __uint_as_float(w.y), __uint_as_float(w.z), __uint_as_float(w.w));
}
}
if (tid == NI) VT_(14);
if (A.rope)
for (int i = pt_; i < 256; i += NP) {
float sn, cs;
sincosf((float)(seq + (i >> 5)) * A.inv_freq[i & 31], &sn, &cs);
reinterpret_cast<float2*>(smem + G::OFF_R)[i] = make_float2(cs, sn);
}
if (tid == NI) VT_(17);
}
if constexpr (!GM) cl_arrive_relaxed();
auto issue = [&](int t, int i0, int nthr) {
const int s = t % S, kb = k0 + t * KT;
const uint32_t st = sb + s * STAGE;
if (kb < oend) {
for (int i = i0; i < 1024; i += nthr) {
const int row = i >> 3, ch = i & 7, key = row & 63, kp = kb + key;
if (kp >= seq && kp < k1) continue;
const int e = ent[min(kp, oend - 1) - k0];
cp16(st + (row >= 64 ? vraw(key) : key * 128) + ((ch ^ (key & 7)) << 4), (row >= 64 ? A.vc : A.kc) + (size_t)e * (HKV * HD) + ch * 16);
}
}
cp_mbar_arrive(land0 + 8 * s);
};
const int first = min(S, ntile);

if (warp >= NC / 32) {
const int pw = warp - NC / 32;
auto finish = [&](int t, int cnt) {
const int s = t % S, kb = k0 + t * KT;
const int na = max(kb, seq), nb = min(kb + KT, k1);
if (na < nb) {
mbar_wait(bar_n, 0);
for (int i = lane; i < (nb - na) * 16; i += 32) {
const int kp = na + (i >> 4), c = i & 15, isv = c >> 3, ch = c & 7, key = kp - kb;
const uint4 d = *reinterpret_cast<const uint4*>(smem + G::OFF_N + (kp - seq) * 256 + isv * 128 + ch * 16);
*reinterpret_cast<uint4*>(smem + s * STAGE + (isv ? vraw(key) : key * 128) + ((ch ^ (key & 7)) << 4)) = d;
}
}
if (kb >= oend)
for (int i = lane; i < (kb + KT - max(k1, kb)) * 16; i += 32) {
const int key = max(k1, kb) - kb + (i >> 4), c = i & 15;
*reinterpret_cast<uint4*>(smem + s * STAGE + (c >> 3 ? vraw(key) : key * 128) + (c & 7) * 16) = make_uint4(0, 0, 0, 0);
}
__syncwarp();
if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(land0 + 8 * s), "r"(cnt) : "memory");
mbar_wait(land0 + 8 * s, (t / S) & 1);
if (lane == 0) VTT(0, t);
const uint32_t vb = sb + s * STAGE;
const int vw = lane >> 2, vq = lane & 3;
uint32_t r[8][2][4];
#pragma unroll
for (int k = 0; k < 8; k++) {
const int hh = k >> 2, vwq = k & 3, key = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
#pragma unroll
for (int u = 0; u < 2; u++) ldsm_x4_t2(r[k][u], vb + vraw(key) + (((4 * hh + 2 * u + (lane >> 4)) ^ (lane & 7)) << 4));
}
#pragma unroll
for (int k = 0; k < 8; k++)
#pragma unroll
for (int u = 0; u < 2; u++)
#pragma unroll
for (int i = 0; i < 4; i++) keepu(r[k][u][i]);
__syncwarp();
#pragma unroll
for (int k = 0; k < 8; k++) {
const int hh = k >> 2, vwq = k & 3;
const uint32_t vt = vb + KSTAGE + hh * VTH;
#pragma unroll
for (int u = 0; u < 2; u++) {
const uint32_t* q4 = r[k][u];
const uint32_t wv[4] = {__byte_perm(q4[0], q4[1], 0x6420), __byte_perm(q4[0], q4[1], 0x7531),
__byte_perm(q4[2], q4[3], 0x6420), __byte_perm(q4[2], q4[3], 0x7531)};
{
const int e = lane >> 3, nn = 32 * u + 16 * (e >> 1) + 2 * (lane & 7) + (e & 1);
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
:: "r"(vt + nn * 64 + ((vwq ^ ((nn >> 1) & 3)) << 4)), "r"(wv[0]), "r"(wv[1]), "r"(wv[2]), "r"(wv[3])
: "memory");
}
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) { mbar_arrive(full0 + 8 * s); VTT(1, t); }
};
for (int t = pw; t < first; t += NPW) finish(t, 1);
for (int t = S + ((pw - S % NPW) % NPW + NPW) % NPW; t < ntile; t += NPW) {
mbar_wait(empty0 + 8 * (t % S), ((t / S) - 1) & 1);
issue(t, lane, 32);
finish(t, NC / 2 + 1 - 32);
}
if constexpr (!GM) {
if (warp == NC / 32 && lane == 0) VT_(21);
#if VSA_QG
if (warp == NC / 32 && lane == 0) qg_spin(A.qg + 1, 32u);
asm volatile("bar.sync 10, %0;" :: "n"(32 * NPW) : "memory");
#else
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
const int pt8 = (warp - NC / 32) * 4 + (lane >> 3), jg = lane & 7;
for (int i = pt8; i < nrow; i += NPW * 4) {
const int R = r0 + i, hh = R >> 6, r = R & 63;
const size_t off = (size_t)(b * L + (r >> 3)) * QKV + (HQ + 2 * HKV) * HD + (hh * GROUP + (r & 7)) * HD + 8 * jg;
float xg[8];
if constexpr (PARTS) {
float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
for (int pi = 0; pi < A.nparts; pi++) {
const float4 a0 = __ldcg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(A.qkv) + off + pi * A.pstride));
const float4 a1 = __ldcg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(A.qkv) + off + pi * A.pstride) + 1);
v0.x += a0.x; v0.y += a0.y; v0.z += a0.z; v0.w += a0.w;
v1.x += a1.x; v1.y += a1.y; v1.z += a1.z; v1.w += a1.w;
}
const float f8[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
for (int e = 0; e < 8; e++) xg[e] = __bfloat162float(__float2bfloat16_rn(f8[e]));
} else {
const uint4 w = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(A.qkv) + off));
const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[e]));
xg[2 * e] = f.x;
xg[2 * e + 1] = f.y;
}
}
float4* gd = reinterpret_cast<float4*>(smem + G::OFF_G + i * 256 + 32 * jg);
gd[0] = make_float4(__fdividef(1.f, 1.f + __expf(-xg[0])), __fdividef(1.f, 1.f + __expf(-xg[1])),
__fdividef(1.f, 1.f + __expf(-xg[2])), __fdividef(1.f, 1.f + __expf(-xg[3])));
gd[1] = make_float4(__fdividef(1.f, 1.f + __expf(-xg[4])), __fdividef(1.f, 1.f + __expf(-xg[5])),
__fdividef(1.f, 1.f + __expf(-xg[6])), __fdividef(1.f, 1.f + __expf(-xg[7])));
}
if (warp == NC / 32 && lane == 0) VT_(20);
if (warp == NC / 32 && lane == 0) xin[66] = *A.v_scale;
__syncwarp();
if (lane == 0) mbar_arrive(bar_m + 8 + 8 * C);
cl_wait();
cl_arrive();
cl_wait();
if (!PUSH) {
cl_arrive();
cl_wait();
}
#if VSA_QG
if (warp == NC / 32 && lane == 0) qg_passed(A.qg, gridDim.x * gridDim.y);
#endif
}
return;
}
if (!prep) {
constexpr int KPT = 64 / (NI / 8);
for (int t = 0; t < first; t++) {
if (t == VSA_QGATE) mbar_wait(bar_q, 0);
const int s = t % S, kb = k0 + t * KT, ch = tid & 7;
if (kb < oend) {
int e[KPT], kp[KPT];
#pragma unroll
for (int i = 0; i < KPT; i++) {
kp[i] = kb + (tid >> 3) + (NI / 8) * i;
e[i] = ent[min(kp[i], oend - 1) - k0];
}
#pragma unroll
for (int i = 0; i < 2 * KPT; i++) {
const int key = (tid >> 3) + (NI / 8) * (i % KPT), k = kp[i % KPT];
if (k >= seq && k < k1) continue;
cp16(sb + s * STAGE + (i >= KPT ? vraw(key) : key * 128) + ((ch ^ (key & 7)) << 4),
(i >= KPT ? A.vc : A.kc) + (size_t)e[i % KPT] * (HKV * HD) + ch * 16);
}
}
cp_mbar_arrive(land0 + 8 * s);
}
if (tid == 0 && !VSA_LPROBE) VT_(11);
if constexpr (!GM) cl_wait();
} else {
float x[P][8];
#pragma unroll
for (int p = 0; p < P; p++) {
if constexpr (PARTS) {
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float4 a = acc4[p][2 * i + hf];
v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
}
const __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y), h1 = __floats2bfloat162_rn(v.z, v.w);
x[p][4 * hf] = __bfloat162float(h0.x); x[p][4 * hf + 1] = __bfloat162float(h0.y);
x[p][4 * hf + 2] = __bfloat162float(h1.x); x[p][4 * hf + 3] = __bfloat162float(h1.y);
}
} else {
#pragma unroll
for (int e = 0; e < 4; e++) {
const uint32_t w = __float_as_uint(e == 0 ? acc4[p][0].x : e == 1 ? acc4[p][0].y : e == 2 ? acc4[p][0].z : acc4[p][0].w);
const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
x[p][2 * e] = a.x; x[p][2 * e + 1] = a.y;
}
}
}
bar_sync(5, NP);
if (tid == NI) VT_(2);
if constexpr (!GM) cl_wait();
if (tid == NI) VT_(12);
const uint32_t qs0 = sb + G::OFF_Q;
#pragma unroll
for (int p = 0; p < P; p++) {
const int u = grp + UPP * p;
const bool on = u < nu;
const bool isq = u < nrow, isg = false, iskv = u >= nrow;
const int kvu = K0 + u - nrow, isv = iskv && ((kvu >> 1) & 1);
int tok = 0;
if (on) tok = isq ? ((r0 + u) & 63) >> 3 : kvu >> 2;
float* xx = x[p];
if (on && isg) {
float sg[8];
#pragma unroll
for (int e = 0; e < 8; e++) sg[e] = __fdividef(1.f, 1.f + __expf(-xx[e]));
float4* gd = reinterpret_cast<float4*>(smem + G::OFF_G + (u - nrow) * 256 + 32 * j);
gd[0] = make_float4(sg[0], sg[1], sg[2], sg[3]);
gd[1] = make_float4(sg[4], sg[5], sg[6], sg[7]);
}
float a4[4];
#pragma unroll
for (int e = 0; e < 4; e++) a4[e] = xx[2 * e] * xx[2 * e] + xx[2 * e + 1] * xx[2 * e + 1];
float ss;
if (VSA_QRED && __all_sync(0xffffffffu, !on || isq || isv)) {
ss = (a4[0] + a4[2]) + (a4[1] + a4[3]);
#pragma unroll
for (int o = 4; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
} else {
#pragma unroll
for (int o = 4; o > 0; o >>= 1)
#pragma unroll
for (int e = 0; e < 4; e++) a4[e] += __shfl_xor_sync(0xffffffffu, a4[e], o);
ss = (a4[0] + a4[2]) + (a4[1] + a4[3]);
}
if (on && !isg && !isv) {
const float rr = rsqrtf(ss / HD + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; e++) xx[e] *= rr;
if (A.rope) {
const float4* rt = reinterpret_cast<const float4*>(smem + G::OFF_R) + tok * 16 + 2 * j;
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const float4 r = rt[hf];
float y0 = xx[4 * hf] * r.x - xx[4 * hf + 1] * r.y, y1 = xx[4 * hf] * r.y + xx[4 * hf + 1] * r.x;
xx[4 * hf] = y0; xx[4 * hf + 1] = y1;
y0 = xx[4 * hf + 2] * r.z - xx[4 * hf + 3] * r.w; y1 = xx[4 * hf + 2] * r.w + xx[4 * hf + 3] * r.z;
xx[4 * hf + 2] = y0; xx[4 * hf + 3] = y1;
}
}
}
float sc = 1.f;
if (iskv) sc = 1.f / rsc;
uint32_t w[2];
#pragma unroll
for (int hf = 0; hf < 2; hf++)
w[hf] = (uint32_t)to_e4m3(xx[4 * hf] * sc) | ((uint32_t)to_e4m3(xx[4 * hf + 1] * sc) << 8) |
((uint32_t)to_e4m3(xx[4 * hf + 2] * sc) << 16) | ((uint32_t)to_e4m3(xx[4 * hf + 3] * sc) << 24);
uint4 d = make_uint4(w[0], w[1], 0u, 0u);
if constexpr (!GM) {
const uint32_t p0 = __shfl_xor_sync(0xffffffffu, w[0], 1), p1 = __shfl_xor_sync(0xffffffffu, w[1], 1);
d = (j & 1) ? make_uint4(p0, p1, w[0], w[1]) : make_uint4(w[0], w[1], p0, p1);
}
if (!on || isg) continue;
const int kb = j >> 1;
if (isq) {
const int R = r0 + u, h = R >> 6, r = R & 63;
const uint32_t dst = qs0 + h * 4096 + (kb * 8 + (r >> 3)) * 128 + (r & 7) * 16;
{
for (int peer = j & 1; peer < C; peer += 2) st_async16(mapa(dst, peer), d, mapa(bar_q, peer));
}
} else {
const int hk = kvu & 1;
*reinterpret_cast<uint2*>((isv ? A.vc : A.kc) + (size_t)crow[p] * (HKV * HD) + hk * HD + 8 * j) = make_uint2(w[0], w[1]);
if (GM || (j & 1) == 0) {
const uint32_t dst = sb + G::OFF_N + tok * 256 + isv * 128 + hk * 64 + kb * 16;
{
const int own = tile_owner<C>((seq + tok - lo) / KT, nt);
st_async16(mapa(dst, own), d, mapa(bar_n, own));
}
}
}
}
if (tid == NI) VT_(3);
}

const int h = (warp >> 2) & 1, par = warp >> 3, mt = warp & 3, g = lane >> 2, q = lane & 3;
const uint32_t qs = sb + G::OFF_Q + h * 4096;
mbar_wait(bar_q, 0);
if (tid == 0) VT_(4);
const int pa = seq + (mt * 16 + g) / 8, pb = seq + (mt * 16 + g + 8) / 8;
const int loa = A.window ? pa - A.window + 1 : 0, lob = A.window ? pb - A.window + 1 : 0;
float m_a = -1e30f, m_b = -1e30f;
float acc[32];
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
float lsum[4] = {0.f, 0.f, 0.f, 0.f};
const float scale_log2 = A.scale_log2;
constexpr int rep_ = 0;
for (int tile = par; tile < ntile; tile += WG / 2) {
const int stage = tile % S;
VCLK(0, acc[0]);
if (rep_ == 0) mbar_wait(full0 + 8 * stage, (tile / S) & 1);
if ((tid & 255) == 0 && tid < NC) VTT(2, tile);
VCLK(1, acc[0]);
if (tid == 0 && tile == 0) VT_(5);
if (tid == 0 && tile + WG / 2 >= ntile) VT_(6);
const uint32_t st = sb + stage * STAGE;
const uint32_t vbuf = st + KSTAGE + h * VTH;
VCLK(2, acc[0]);
uint32_t pf[2][4];
float s[32];
wg_fence();
wg_qk_ss_d(s, wg_desc(qs), wg_desc_sw128(st + h * 64), VSA_SZERO);
wg_qk_ss_d(s, wg_desc(qs + 2 * 1024), wg_desc_sw128(st + h * 64 + 32), 1);
wg_commit_wait();
#pragma unroll
for (int i = 0; i < 32; i++) keepf(s[i]);
VCLK(3, s[31]);
const int kbase = k0 + tile * KT;
if (kbase < lo + L || kbase + KT > seq) {
const int a_lo = loa - kbase - 2 * q, a_hi = min(pa, k1 - 1) - kbase - 2 * q;
const int b_lo = lob - kbase - 2 * q, b_hi = min(pb, k1 - 1) - kbase - 2 * q;
#pragma unroll
for (int nn = 0; nn < 8; nn++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int c = nn * 8 + (i & 1);
const bool vis = i >= 2 ? (c >= b_lo && c <= b_hi) : (c >= a_lo && c <= a_hi);
s[4 * nn + i] = vis ? s[4 * nn + i] : -INFINITY;
}
}
{
float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
for (int nn = 0; nn < 8; nn++) {
mx_a = fmaxf(mx_a, fmaxf(s[4 * nn], s[4 * nn + 1]));
mx_b = fmaxf(mx_b, fmaxf(s[4 * nn + 2], s[4 * nn + 3]));
}
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, o));
mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, o));
}
mx_a *= scale_log2;
mx_b *= scale_log2;
if (mx_a > m_a + VSA_LAZY) {
const float ca = ex2f(m_a - mx_a);
m_a = mx_a;
lsum[0] *= ca;
lsum[1] *= ca;
#pragma unroll
for (int nn = 0; nn < 8; nn++) { acc[4 * nn] *= ca; acc[4 * nn + 1] *= ca; }
}
if (mx_b > m_b + VSA_LAZY) {
const float cb = ex2f(m_b - mx_b);
m_b = mx_b;
lsum[2] *= cb;
lsum[3] *= cb;
#pragma unroll
for (int nn = 0; nn < 8; nn++) { acc[4 * nn + 2] *= cb; acc[4 * nn + 3] *= cb; }
}
VCLK(4, m_a + m_b);
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
float pv[16];
#pragma unroll
for (int i = 0; i < 16; i++) {
pv[i] = ex2f(fmaf(s[16 * kk + i], scale_log2, (i & 2) ? 8.f - m_b : 8.f - m_a));
}
#pragma unroll
for (int i = 0; i < 16; i++) lsum[(i & 2) ? 2 : 0] += pv[i];
pf[kk][0] = e4m3x4(pv[0], pv[1], pv[4], pv[5]);
pf[kk][1] = e4m3x4(pv[2], pv[3], pv[6], pv[7]);
pf[kk][2] = e4m3x4(pv[8], pv[9], pv[12], pv[13]);
pf[kk][3] = e4m3x4(pv[10], pv[11], pv[14], pv[15]);
}
}
#pragma unroll
for (int i = 0; i < 32; i++) keepf(acc[i]);
#pragma unroll
for (int kk = 0; kk < 2; kk++)
#pragma unroll
for (int i = 0; i < 4; i++) keepu(pf[kk][i]);
VCLK(5, __uint_as_float(pf[1][3]));
wg_fence();
wg_pv64(acc, pf[0], wg_desc_sw64(vbuf));
wg_pv64(acc, pf[1], wg_desc_sw64(vbuf) + 2);
wg_commit_wait();
__syncwarp();
if (lane == 0 && rep_ == VSA_LOOPREP - 1) mbar_arrive(empty0 + 8 * stage);
#pragma unroll
for (int i = 0; i < 32; i++) keepf(acc[i]);
#pragma unroll
for (int i = 0; i < 4; i++) keepf(lsum[i]);
VCLK(6, acc[31]);
}
if (tid == 0) VT_(7);
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
lsum[0] += __shfl_xor_sync(0xffffffffu, lsum[0], o);
lsum[2] += __shfl_xor_sync(0xffffffffu, lsum[2], o);
}

const int ra = mt * 16 + g, rb = ra + 8;
if (tid == 4 * 32 * (WG / 2)) VT_(19);
constexpr bool GMP = GM && WG == 4 && VSA_GMP;
if constexpr (WG == 4 && !GMP) {
bar_sync(3, NC);
float* fr = reinterpret_cast<float*>(smem);
if (par == 1) {
#pragma unroll
for (int nn = 0; nn < 8; nn++) {
*reinterpret_cast<float2*>(fr + (h * 64 + ra) * 68 + nn * 8 + 2 * q) = make_float2(acc[4 * nn], acc[4 * nn + 1]);
*reinterpret_cast<float2*>(fr + (h * 64 + rb) * 68 + nn * 8 + 2 * q) = make_float2(acc[4 * nn + 2], acc[4 * nn + 3]);
}
if (q == 0) {
*reinterpret_cast<float2*>(fr + (h * 64 + ra) * 68 + 64) = make_float2(m_a, lsum[0]);
*reinterpret_cast<float2*>(fr + (h * 64 + rb) * 68 + 64) = make_float2(m_b, lsum[2]);
}
}
bar_sync(3, NC);
if (tid == 0) VT_(18);
if (par == 0) {
const float2 pa2 = *reinterpret_cast<const float2*>(fr + (h * 64 + ra) * 68 + 64);
const float2 pb2 = *reinterpret_cast<const float2*>(fr + (h * 64 + rb) * 68 + 64);
const float Ma = fmaxf(m_a, pa2.x), Mb = fmaxf(m_b, pb2.x);
const float ca = ex2f(m_a - Ma), da = ex2f(pa2.x - Ma), cb = ex2f(m_b - Mb), db = ex2f(pb2.x - Mb);
#pragma unroll
for (int nn = 0; nn < 8; nn++) {
const float2 oa = *reinterpret_cast<const float2*>(fr + (h * 64 + ra) * 68 + nn * 8 + 2 * q);
const float2 ob = *reinterpret_cast<const float2*>(fr + (h * 64 + rb) * 68 + nn * 8 + 2 * q);
acc[4 * nn] = acc[4 * nn] * ca + oa.x * da;
acc[4 * nn + 1] = acc[4 * nn + 1] * ca + oa.y * da;
acc[4 * nn + 2] = acc[4 * nn + 2] * cb + ob.x * db;
acc[4 * nn + 3] = acc[4 * nn + 3] * cb + ob.y * db;
}
lsum[0] = lsum[0] * ca + pa2.y * da;
lsum[2] = lsum[2] * cb + pb2.y * db;
m_a = Ma;
m_b = Mb;
}
}
if constexpr (GM) {
constexpr int NPAR = GMP ? 2 : 1;
static_assert(!GMP || VSA_GMD, "split parities: the distributed merge");
unsigned char* gpart = g_vsa_part + (size_t)((b * C + rank) * NPAR + (GMP ? par : 0)) * 128 * PRW;
if (GMP || par == 0) {
const float ia = lsum[0] > 0.f ? 1.f / lsum[0] : 0.f, ib = lsum[2] > 0.f ? 1.f / lsum[2] : 0.f;
uint32_t va[8], vb2[8];
#pragma unroll
for (int nn = 0; nn < 8; nn++) {
const __half2 ha = __floats2half2_rn(acc[4 * nn] * ia, acc[4 * nn + 1] * ia);
const __half2 hb = __floats2half2_rn(acc[4 * nn + 2] * ib, acc[4 * nn + 3] * ib);
va[nn] = *reinterpret_cast<const uint32_t*>(&ha);
vb2[nn] = *reinterpret_cast<const uint32_t*>(&hb);
}
#pragma unroll
for (int m = 1; m <= 2; m <<= 1) {
const bool up = q & m;
#pragma unroll
for (int blk = 0; blk < 8; blk += 4)
#pragma unroll
for (int n0 = 0; n0 < 4; n0++) {
if (n0 & m) continue;
const int a = blk + n0, c = blk + (n0 | m);
const uint32_t sa = up ? va[a] : va[c], sb3 = up ? vb2[a] : vb2[c];
const uint32_t ra2 = __shfl_xor_sync(0xffffffffu, sa, m), rb2 = __shfl_xor_sync(0xffffffffu, sb3, m);
if (up) { va[a] = ra2; vb2[a] = rb2; } else { va[c] = ra2; vb2[c] = rb2; }
}
}
#pragma unroll
for (int rr2 = 0; rr2 < 2; rr2++) {
unsigned char* row = gpart + (h * 64 + (rr2 ? rb : ra)) * PRW;
const uint32_t* v = rr2 ? vb2 : va;
*reinterpret_cast<uint4*>(row + 16 * q) = make_uint4(v[0], v[1], v[2], v[3]);
*reinterpret_cast<uint4*>(row + 16 * (q + 4)) = make_uint4(v[4], v[5], v[6], v[7]);
if (q == 0) {
const float mm = rr2 ? m_b : m_a;
*reinterpret_cast<float2*>(row + 128) = make_float2(mm <= -1e29f ? -INFINITY : mm, lsum[rr2 ? 2 : 0]);
}
}
}
bar_sync(3, NC);
if (tid == 0) {
VT_(12);
unsigned int e0, old;
asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(e0) : "l"(g_vsa_ep + b) : "memory");
asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(g_vsa_cnt + b) : "memory");
VT_(15);
if (old == C - 1) {
g_vsa_cnt[b] = 0;
asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(g_vsa_ep + b), "r"(e0 + 1) : "memory");
} else {
unsigned int e;
do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(e) : "l"(g_vsa_ep + b) : "memory");
while (e == e0);
}
}
bar_sync(3, NC);
if (tid == 0) VT_(16);
{
constexpr int TPR = 16, DPT = 4;
const int g0 = rank * 128 / C, nown = (rank + 1) * 128 / C - g0, jj = tid % TPR;
const float vs = *A.v_scale;
for (int i0 = 0; i0 < nown; i0 += NC / TPR) {
const int i = i0 + tid / TPR;
const bool on = i < nown;
const int R = g0 + min(i, nown - 1), hh = R >> 6, r = R & 63, t = b * L + (r >> 3), head = hh * GROUP + (r & 7);
float2 ml[C * NPAR];
uint2 ov[C * NPAR];
#pragma unroll
for (int s2 = 0; s2 < C * NPAR; s2++) {
const unsigned char* row = g_vsa_part + ((size_t)(b * C * NPAR + s2) * 128 + R) * PRW;
ml[s2] = __ldcg(reinterpret_cast<const float2*>(row + 128));
ov[s2] = __ldcg(reinterpret_cast<const uint2*>(row + 8 * jj));
}
const uint2 gw = __ldcg(reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(A.qkv) +
(size_t)t * QKV + (HQ + 2 * HKV) * HD + head * HD + DPT * jj));
const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw.x));
const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw.y));
const float xg[4] = {g01.x, g01.y, g23.x, g23.y};
float mn = -INFINITY, den = 0.f, o[DPT] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int s2 = 0; s2 < C * NPAR; s2++) mn = fmaxf(mn, ml[s2].x);
#pragma unroll
for (int s2 = 0; s2 < C * NPAR; s2++) {
const float w = ml[s2].x != -INFINITY ? ex2f(ml[s2].x - mn) * ml[s2].y : 0.f;
den += w;
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ov[s2].x));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ov[s2].y));
o[0] = fmaf(w, f0.x, o[0]);
o[1] = fmaf(w, f0.y, o[1]);
o[2] = fmaf(w, f1.x, o[2]);
o[3] = fmaf(w, f1.y, o[3]);
}
const float sc = vs / den;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < DPT; e++) {
o[e] *= sc;
ss += o[e] * o[e];
}
#pragma unroll
for (int k = TPR / 2; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
if (!on) continue;
const float rr = rsqrtf(ss / HD + 1e-5f);
uint32_t res[2];
#pragma unroll
for (int e = 0; e < 2; e++) {
const float s0 = __fdividef(1.f, 1.f + __expf(-xg[2 * e])), s1 = __fdividef(1.f, 1.f + __expf(-xg[2 * e + 1]));
const __nv_bfloat162 x2 = __floats2bfloat162_rn(o[2 * e] * rr * s0, o[2 * e + 1] * rr * s1);
res[e] = *reinterpret_cast<const uint32_t*>(&x2);
}
*reinterpret_cast<uint2*>(A.out + (size_t)t * HQ * HD + head * HD + DPT * jj) = make_uint2(res[0], res[1]);
}
}
if (tid == 0) {
VT_(8);
VT_(10);
}
return;
} else {
const uint32_t pbase = DED ? sb + G::OFF_P : sb + (WG == 4 ? 128 * 272 : 0);
static_assert(DED || (WG == 4 ? 128 * 272 : 0) + (PUSH ? C * G::ROWS : 128) * PRW <= S * STAGE, "partials in the ring");
if (PUSH && !DED) {
if (WG == 2) bar_sync(3, NC);
if (tid < C)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b64 [%0], %1, [%2];"
:: "r"(mapa(sb + G::OFF_TOK, tid)), "l"(0ull), "r"(mapa(bar_m + 8 + 8 * rank, tid)) : "memory");
}
if (par == 0) {
const float ia = lsum[0] > 0.f ? 1.f / lsum[0] : 0.f, ib = lsum[2] > 0.f ? 1.f / lsum[2] : 0.f;
uint32_t va[8], vb2[8];
#pragma unroll
for (int nn = 0; nn < 8; nn++) {
const __half2 ha = __floats2half2_rn(acc[4 * nn] * ia, acc[4 * nn + 1] * ia);
const __half2 hb = __floats2half2_rn(acc[4 * nn + 2] * ib, acc[4 * nn + 3] * ib);
va[nn] = *reinterpret_cast<const uint32_t*>(&ha);
vb2[nn] = *reinterpret_cast<const uint32_t*>(&hb);
}
if constexpr (PUSH) {
#pragma unroll
for (int rr2 = 0; rr2 < 2; rr2++) {
const int R = h * 64 + (rr2 ? rb : ra), own = tile_owner_row<C>(R);
const uint32_t dst = pbase + (rank * G::ROWS + R - own * 128 / C) * PRW, rbar = mapa(bar_m, own);
if (!DED) mbar_wait(bar_m + 8 + 8 * own, 0);
const float iv = rr2 ? ib : ia;
const bool odd = q & 1, self = own == rank;
#pragma unroll
for (int k = 0; k < 4; k++) {
const int ne = 2 * k, no = 2 * k + 1;
const float e0 = acc[4 * ne + 2 * rr2] * iv, e1 = acc[4 * ne + 2 * rr2 + 1] * iv;
const float o0 = acc[4 * no + 2 * rr2] * iv, o1 = acc[4 * no + 2 * rr2 + 1] * iv;
const float s0 = __shfl_xor_sync(0xffffffffu, odd ? e0 : o0, 1), s1 = __shfl_xor_sync(0xffffffffu, odd ? e1 : o1, 1);
const int nn = odd ? no : ne;
const float a0 = odd ? s0 : e0, a1 = odd ? s1 : e1, b0 = odd ? o0 : s0, b1 = odd ? o1 : s1;
if (self)
asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
:: "r"(dst + (nn * 8 + 4 * (q >> 1)) * 4), "f"(a0), "f"(a1), "f"(b0), "f"(b1) : "memory");
else
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(mapa(dst + (nn * 8 + 4 * (q >> 1)) * 4, own)), "f"(a0), "f"(a1), "f"(b0), "f"(b1),
"r"(rbar) : "memory");
}
if (q == 0) {
const float mm = rr2 ? m_b : m_a, ll = lsum[rr2 ? 2 : 0];
if (self)
asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(dst + OB), "f"(mm <= -1e29f ? -INFINITY : mm), "f"(ll) : "memory");
else
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
:: "r"(mapa(dst + OB, own)), "f"(mm <= -1e29f ? -INFINITY : mm), "f"(ll), "r"(rbar) : "memory");
}
}
} else
if constexpr (PUSH) {
#pragma unroll
for (int m = 1; m <= 2; m <<= 1) {
const bool up = q & m;
#pragma unroll
for (int blk = 0; blk < 8; blk += 4)
#pragma unroll
for (int n0 = 0; n0 < 4; n0++) {
if (n0 & m) continue;
const int a = blk + n0, c = blk + (n0 | m);
const uint32_t sa = up ? va[a] : va[c], sb3 = up ? vb2[a] : vb2[c];
const uint32_t ra2 = __shfl_xor_sync(0xffffffffu, sa, m), rb2 = __shfl_xor_sync(0xffffffffu, sb3, m);
if (up) { va[a] = ra2; vb2[a] = rb2; } else { va[c] = ra2; vb2[c] = rb2; }
}
}
#pragma unroll
for (int rr2 = 0; rr2 < 2; rr2++) {
const int R = h * 64 + (rr2 ? rb : ra), own = tile_owner_row<C>(R);
const uint32_t dst = pbase + (rank * G::ROWS + R - own * 128 / C) * PRW, rbar = mapa(bar_m, own);
if (!DED) mbar_wait(bar_m + 8 + 8 * own, 0);
const uint32_t* v = rr2 ? vb2 : va;
st_async16(mapa(dst + 16 * q, own), make_uint4(v[0], v[1], v[2], v[3]), rbar);
st_async16(mapa(dst + 16 * (q + 4), own), make_uint4(v[4], v[5], v[6], v[7]), rbar);
if (q == 0) {
const float mm = rr2 ? m_b : m_a, ll = lsum[rr2 ? 2 : 0];
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
:: "r"(mapa(dst + 128, own)), "f"(mm <= -1e29f ? -INFINITY : mm), "f"(ll), "r"(rbar) : "memory");
}
}
} else {
if (WG == 2) bar_sync(3, NC);
#pragma unroll
for (int nn = 0; nn < 8; nn++) {
asm volatile("st.shared.b32 [%0], %1;" :: "r"(pbase + (h * 64 + ra) * PRW + (nn * 8 + 2 * q) * 2), "r"(va[nn]) : "memory");
asm volatile("st.shared.b32 [%0], %1;" :: "r"(pbase + (h * 64 + rb) * PRW + (nn * 8 + 2 * q) * 2), "r"(vb2[nn]) : "memory");
}
if (q == 0) {
asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(pbase + (h * 64 + ra) * PRW + 128), "f"(m_a <= -1e29f ? -INFINITY : m_a), "f"(lsum[0]) : "memory");
asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(pbase + (h * 64 + rb) * PRW + 128), "f"(m_b <= -1e29f ? -INFINITY : m_b), "f"(lsum[2]) : "memory");
}
}
} else if (!PUSH && WG == 2) {
bar_sync(3, NC);
}
if (VSA_P32 && PUSH) bar_sync(3, NC);
if (tid == 0) VT_(15);
{
cl_arrive();
mbar_wait(bar_m, 0);
}
if (tid == 0) VT_(16);
mbar_wait(bar_m + 8 + 8 * C, 0);
const float vs = xin[66];
if constexpr (PUSH) {
constexpr int TPR = WG == 4 ? 16 : 8, DPT = 64 / TPR, RPP = NC / TPR;
const int jj = tid % TPR;
for (int i0 = 0; i0 < nrow; i0 += RPP) {
const int i = i0 + tid / TPR;
const bool on = i < nrow;
const int ii = min(i, G::ROWS - 1), R = min(r0 + i, 127), hh = R >> 6, r = R & 63, t = b * L + (r >> 3), head = hh * GROUP + (r & 7);
const unsigned char* rb0 = smem + (pbase - sb) + ii * PRW;
float2 ml[C];
float ovf[C][DPT];
#pragma unroll
for (int s2 = 0; s2 < C; s2++) {
ml[s2] = *reinterpret_cast<const float2*>(rb0 + s2 * G::ROWS * PRW + OB);
#pragma unroll
for (int e4 = 0; e4 < DPT / 4; e4++) {
const float4 w = *reinterpret_cast<const float4*>(rb0 + s2 * G::ROWS * PRW + 4 * DPT * jj + 16 * e4);
ovf[s2][4 * e4] = w.x; ovf[s2][4 * e4 + 1] = w.y; ovf[s2][4 * e4 + 2] = w.z; ovf[s2][4 * e4 + 3] = w.w;
}
}
float mn = -INFINITY, den = 0.f, o[DPT];
#pragma unroll
for (int e = 0; e < DPT; e++) o[e] = 0.f;
#pragma unroll
for (int s2 = 0; s2 < C; s2++) mn = fmaxf(mn, ml[s2].x);
#pragma unroll
for (int s2 = 0; s2 < C; s2++) {
const float w = ml[s2].x != -INFINITY ? ex2f(ml[s2].x - mn) * ml[s2].y : 0.f;
den += w;
#pragma unroll
for (int e = 0; e < DPT; e++) o[e] = fmaf(w, ovf[s2][e], o[e]);
}
const float sc = vs / den;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < DPT; e++) {
o[e] *= sc;
ss += o[e] * o[e];
}
#pragma unroll
for (int k = TPR / 2; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
if (!on) continue;
const float rr = rsqrtf(ss / HD + 1e-5f);
const float* gp = reinterpret_cast<const float*>(smem + G::OFF_G + i * 256) + DPT * jj;
uint32_t res[DPT / 2];
#pragma unroll
for (int e = 0; e < DPT / 2; e++) {
const __nv_bfloat162 x2 = __floats2bfloat162_rn(o[2 * e] * rr * gp[2 * e], o[2 * e + 1] * rr * gp[2 * e + 1]);
res[e] = *reinterpret_cast<const uint32_t*>(&x2);
}
__nv_bfloat16* dst = A.out + (size_t)t * HQ * HD + head * HD + DPT * jj;
if constexpr (DPT == 4) *reinterpret_cast<uint2*>(dst) = make_uint2(res[0], res[1]);
else *reinterpret_cast<uint4*>(dst) = make_uint4(res[0], res[1], res[2], res[3]);
}
} else
for (int i0 = 0; i0 < nrow; i0 += MPP) {
const int i = i0 + (tid >> 3);
const bool on = i < nrow;
const int ii = min(i, G::ROWS - 1), R = min(r0 + i, 127), hh = R >> 6, r = R & 63, t = b * L + (r >> 3), head = hh * GROUP + (r & 7);
float2 mlj = make_float2(-INFINITY, 0.f);
uint4 ov[8];
if constexpr (PUSH) {
if (j < C) mlj = *reinterpret_cast<const float2*>(smem + (pbase - sb) + (j * G::ROWS + ii) * PRW + 128);
#pragma unroll
for (int s2 = 0; s2 < 8; s2++)
ov[s2] = s2 < C ? *reinterpret_cast<const uint4*>(smem + (pbase - sb) + (s2 * G::ROWS + ii) * PRW + 16 * j) : make_uint4(0, 0, 0, 0);
} else {
const uint32_t row = pbase + R * PRW;
if (j < C) asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];" : "=f"(mlj.x), "=f"(mlj.y) : "r"(mapa(row + 128, j)));
#pragma unroll
for (int s2 = 0; s2 < 8; s2++) {
if (s2 < C)
asm volatile("ld.shared::cluster.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(ov[s2].x), "=r"(ov[s2].y), "=r"(ov[s2].z), "=r"(ov[s2].w)
: "r"(mapa(row + 16 * j, s2)));
else
ov[s2] = make_uint4(0, 0, 0, 0);
}
}
float2 ml[8];
#pragma unroll
for (int s2 = 0; s2 < 8; s2++) {
ml[s2].x = __shfl_sync(0xffffffffu, mlj.x, (lane & ~7) + s2);
ml[s2].y = __shfl_sync(0xffffffffu, mlj.y, (lane & ~7) + s2);
}
float mn = -INFINITY, den = 0.f;
float o[8];
#pragma unroll
for (int e = 0; e < 8; e++) o[e] = 0.f;
#pragma unroll
for (int s2 = 0; s2 < 8; s2++) mn = fmaxf(mn, ml[s2].x);
if (mn != -INFINITY) {
#pragma unroll
for (int s2 = 0; s2 < 8; s2++) {
const bool live = s2 < C && ml[s2].x != -INFINITY;
const float w = live ? exp2f(ml[s2].x - mn) * ml[s2].y : 0.f;
den += w;
const uint32_t hv[4] = {ov[s2].x, ov[s2].y, ov[s2].z, ov[s2].w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hv[e]));
o[2 * e] += w * f.x;
o[2 * e + 1] += w * f.y;
}
}
}
const float sc = vs / den;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) {
o[e] *= sc;
ss += o[e] * o[e];
}
#pragma unroll
for (int k = 4; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
if (!on) continue;
const float rr = rsqrtf(ss / HD + 1e-5f);
const float4* gp = reinterpret_cast<const float4*>(smem + G::OFF_G + i * 256 + 32 * j);
const float4 g0 = gp[0], g1 = gp[1];
const float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
uint32_t res[4];
#pragma unroll
for (int e = 0; e < 4; e++) {
const __nv_bfloat162 a = __floats2bfloat162_rn(o[2 * e] * rr * gg[2 * e], o[2 * e + 1] * rr * gg[2 * e + 1]);
res[e] = *reinterpret_cast<const uint32_t*>(&a);
}
*reinterpret_cast<uint4*>(A.out + (size_t)t * HQ * HD + head * HD + 8 * j) = make_uint4(res[0], res[1], res[2], res[3]);
}
if (tid == 0) VT_(8);
if (!PUSH) cl_arrive();
cl_wait();
}
}

template <int C, int S, int WG, bool PARTS, int MODE>
static cudaLaunchConfig_t vsa_cfg(int B, cudaStream_t st, cudaLaunchAttribute* attr) {
auto k = vsa_kernel<C, S, WG, PARTS, MODE>;
static bool init = false;
if (!init) {
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, Geo<C, S, MODE>::SMEM);
if (MODE != 2) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
init = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(C, B);
cfg.blockDim = dim3(128 * WG + 32 * (WG / 2 * 2));
cfg.dynamicSmemBytes = Geo<C, S, MODE>::SMEM;
cfg.stream = st;
int na = 0;
attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[na++].val.programmaticStreamSerializationAllowed = 1;
if (MODE != 2) {
attr[na].id = cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x = C;
attr[na].val.clusterDim.y = 1;
attr[na++].val.clusterDim.z = 1;
}
cfg.attrs = attr;
cfg.numAttrs = na;
return cfg;
}
template <int C, int S, int WG, bool PARTS, int MODE>
static int occ_of() {
{
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = vsa_cfg<C, S, WG, PARTS, MODE>(32, 0, attr);
int n = 0;
cfg.attrs = attr + 1;
cfg.numAttrs = 1;
cudaOccupancyMaxActiveClusters(&n, vsa_kernel<C, S, WG, PARTS, MODE>, &cfg);
return n;
}
}
template <int C, int S, int WG, bool PARTS, int MODE>
static void launch(const VsaArgs& a, int B, cudaStream_t st) {
{
TORCH_CHECK(MODE != 2 || B * C * 2 <= 512, "vsa: MODE 2 partials buffer");
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = vsa_cfg<C, S, WG, PARTS, MODE>(B, st, attr);
cudaLaunchKernelEx(&cfg, vsa_kernel<C, S, WG, PARTS, MODE>, a);
}
}

#define VSA_CASES(X) X(6, 6, 4, 1) X(7, 5, 2, 1)

int64_t vsa_occ(int64_t code, bool parts) {
#define OCC(c, s, w, p) if (code == c * 1000 + s * 100 + w * 10 + p) return parts ? occ_of<c, s, w, true, p>() : occ_of<c, s, w, false, p>();
VSA_CASES(OCC)
#undef OCC
return 0;
}

static void vsa_go(torch::Tensor qkv, int64_t nparts, torch::Tensor pos, torch::Tensor cache_loc, torch::Tensor inv_freq,
torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
torch::Tensor seq_lens, int64_t window, bool rope, double scale_log2, torch::Tensor out, int64_t C,
unsigned* qg) {
const int B = seq_lens.size(0), T = pos.size(0);
const bool parts = qkv.scalar_type() == torch::kFloat32;
TORCH_CHECK(T == 8 * B && (!parts || (nparts >= 1 && nparts <= 4)), "vsa: 8 tokens a request, up to 4 partials");
VsaArgs a;
a.qkv = qkv.data_ptr();
a.nparts = parts ? (int)nparts : 0;
a.pstride = (size_t)T * 2304;
a.pos = pos.data_ptr<int64_t>();
a.cache_loc = cache_loc.data_ptr<int64_t>();
TORCH_CHECK(inv_freq.device().is_cpu() && inv_freq.numel() == 32, "vsa: inv_freq on the host");
for (int i = 0; i < 32; i++) a.inv_freq[i] = inv_freq.data_ptr<float>()[i];
a.k_scale = k_scale.data_ptr<float>();
a.v_scale = v_scale.data_ptr<float>();
a.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
a.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
a.page_table = page_table.data_ptr<int>();
a.max_pages = page_table.size(1);
a.seq_lens = seq_lens.data_ptr<int>();
a.window = (int)window;
a.rope = rope ? 1 : 0;
a.scale_log2 = (float)scale_log2;
a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
#if VSA_QG
TORCH_CHECK(qg != nullptr && C == 6641, "vsa: VSA_QG builds run configuration 6641 behind qxr.py");
a.qg = qg;
#else
TORCH_CHECK(qg == nullptr, "vsa: qg words need a VSA_QG build");
#endif
auto st = c10::cuda::getCurrentCUDAStream();
#define LAUNCH(c, s, w, p) if (C == c * 1000 + s * 100 + w * 10 + p) { if (parts) launch<c, s, w, true, p>(a, B, st); else launch<c, s, w, false, p>(a, B, st); return; }
VSA_CASES(LAUNCH)
#undef LAUNCH
TORCH_CHECK(false, "vsa: configuration");
}
void vsa(torch::Tensor qkv, int64_t nparts, torch::Tensor pos, torch::Tensor cache_loc, torch::Tensor inv_freq,
torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
torch::Tensor seq_lens, int64_t window, bool rope, double scale_log2, torch::Tensor out, int64_t C) {
vsa_go(qkv, nparts, pos, cache_loc, inv_freq, k_scale, v_scale, kc, vc, page_table, seq_lens, window, rope, scale_log2, out,
C, nullptr);
}
void vsa_qg(torch::Tensor qkv, int64_t nparts, torch::Tensor pos, torch::Tensor cache_loc, torch::Tensor inv_freq,
torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
torch::Tensor seq_lens, int64_t window, bool rope, double scale_log2, torch::Tensor out, int64_t C,
torch::Tensor ctl) {
TORCH_CHECK(ctl.numel() >= 16 + 256 && ctl.scalar_type() == torch::kInt32, "vsa_qg: ctl int32 [16 + 256]");
vsa_go(qkv, nparts, pos, cache_loc, inv_freq, k_scale, v_scale, kc, vc, page_table, seq_lens, window, rope, scale_log2, out,
C, reinterpret_cast<unsigned*>(ctl.data_ptr()));
}
"""
okc_vsa_CPP_SRC = r"""
int64_t vsa_occ(int64_t C, bool parts);
void vsa(torch::Tensor qkv, int64_t nparts, torch::Tensor pos, torch::Tensor cache_loc, torch::Tensor inv_freq,
				 torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
				 torch::Tensor seq_lens, int64_t window, bool rope, double scale_log2, torch::Tensor out, int64_t C);
void vsa_qg(torch::Tensor qkv, int64_t nparts, torch::Tensor pos, torch::Tensor cache_loc, torch::Tensor inv_freq,
						torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
						torch::Tensor seq_lens, int64_t window, bool rope, double scale_log2, torch::Tensor out, int64_t C,
						torch::Tensor ctl);
"""
okc_vsa__ext = None
okc_vsa__ext_qg = None
def okc_vsa_module():
	global okc_vsa__ext
	if okc_vsa__ext is None:
		okc_vsa__ext = load_inline(name='okc_vsa' + '', cpp_sources=okc_vsa_CPP_SRC, cuda_sources=okc_vsa_CUDA_SRC, functions=['vsa_occ', 'vsa', 'vsa_qg'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', *''.replace(',', ' ').split()])
	return okc_vsa__ext
def okc_vsa_module_qg():
	global okc_vsa__ext_qg
	if okc_vsa__ext_qg is None:
		okc_vsa__ext_qg = load_inline(name='okc_vsa_qg' + '', cpp_sources=okc_vsa_CPP_SRC, cuda_sources=okc_vsa_CUDA_SRC, functions=['vsa_occ', 'vsa', 'vsa_qg'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '-DVSA_QG=1', '-Xcompiler', '-fno-gnu-unique', *''.replace(',', ' ').split()])
	return okc_vsa__ext_qg
okc_vsa_CLUSTER = [(*map(int, r.split('-')), int(v)) for r, v in (x.split(':') for x in '5-16:6641,17-32:7521'.replace('+', ',').split(',') if x)]
okc_vsa__occ = {}
def okc_vsa_cluster_for(B, parts):
	c = next((v for lo, hi, v in okc_vsa_CLUSTER if lo <= B <= hi), 0)
	if not c:
		return 0
	if (c, parts) not in okc_vsa__occ:
		okc_vsa__occ[c, parts] = okc_vsa_module().vsa_occ(c, parts)
	return c if B <= okc_vsa__occ[c, parts] else 0

# ---- vsh.py as okc_vsh
okc_vsh_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define VSH_FLY 6

namespace {
constexpr int HQ = 16, HKV = 2, HD = 64, KT = 64, L = 8, QKV = 2304, GROUP = 8;
constexpr int NTMAX = 17;
constexpr int KB = 4096, TSTAGE = 2 * KB;
constexpr int NCW = 16, NPW = 4, NC = 32 * NCW, NT = NC + 32 * NPW;
constexpr int PRW = 272;
constexpr int OFF_Q = NTMAX * TSTAGE;
constexpr int OFF_W = OFF_Q + 4096;
constexpr int OFF_RX = OFF_W + 4 * 64 * 8;
constexpr int OFF_G = OFF_RX + 32 * PRW;
constexpr int OFF_E = OFF_G + 32 * 256;
constexpr int OFF_N = OFF_E + NTMAX * KT * 4;
constexpr int OFF_R = OFF_N + 1024;
constexpr int OFF_B = OFF_R + 2048;
constexpr int SMEM = OFF_B + (2 * NTMAX + 4) * 8;
static_assert(SMEM <= 227 * 1024, "one CTA an SM");

__device__ __forceinline__ void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t a, int parity) {
asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_mbar_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async16(uint32_t raddr, uint4 d, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(raddr), "r"(d.x), "r"(d.y), "r"(d.z), "r"(d.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint8_t to_e4m3(float v) { return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ uint64_t wg_desc(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(1024 >> 4) << 16) | ((uint64_t)(128 >> 4) << 32);
}
__device__ __forceinline__ uint64_t wg_desc_sw64(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wg_qk_ss_d(float* d, uint64_t adesc, uint64_t bdesc, int accumulate) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "l"(adesc), "l"(bdesc), "r"(accumulate));
}
__device__ __forceinline__ void wg_pv64(float* d, const uint32_t* a, uint64_t desc) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit_wait() {
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
}
__device__ __forceinline__ void keepf(float& v) { asm volatile("" : "+f"(v) :: "memory"); }
__device__ __forceinline__ void keepu(uint32_t& v) { asm volatile("" : "+r"(v) :: "memory"); }
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float ex2f(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
return y;
}
__device__ __forceinline__ void ldsm_x4_t2(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t sw64(int row, int ch) { return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4)); }
}

struct VshArgs {
const void* qkv;
int nparts;
size_t pstride;
float inv_freq[32];
const float* k_scale;
const float* v_scale;
uint8_t* kc;
uint8_t* vc;
const int* page_table;
int max_pages;
const int* seq_lens;
int window, rope;
float scale_log2;
__nv_bfloat16* out;
};

template <bool PARTS>
__global__ void __launch_bounds__(NT, 1) vsh_kernel(const __grid_constant__ VshArgs A) {
extern __shared__ __align__(1024) unsigned char smem[];
const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int rank = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
asm volatile("griddepcontrol.launch_dependents;");
const int seq = A.seq_lens[b];
const uint32_t land0 = sb + OFF_B, full0 = land0 + 8 * NTMAX, bar_q = full0 + 8 * NTMAX, bar_n = bar_q + 8, bar_rx = bar_n + 8,
bar_g = bar_rx + 8;
if (tid == 0) {
for (int t = 0; t < NTMAX; t++) {
mbar_init(land0 + 8 * t, 32);
mbar_init(full0 + 8 * t, 1);
}
mbar_init(bar_q, 1);
mbar_init(bar_n, 1);
mbar_init(bar_rx, 1);
mbar_init(bar_g, 2);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
const int lo = max(0, seq - A.window + 1), ks = lo + (seq - lo + 1) / 2;
const int k0 = rank ? ks : lo, k1 = rank ? seq + L : ks, ntile = (k1 - k0 + KT - 1) / KT;
const int oend = min(k1, seq);
if (tid == 0) {
mbar_expect(bar_q, 64 * HD);
int nn = 0;
for (int t = 0; t < L; t++) nn += seq + t >= k0 && seq + t < k1;
mbar_expect(bar_n, nn * 2 * HD);
mbar_expect(bar_rx, 32 * (256 + 8));
}
cl_arrive_relaxed();
int* ent = reinterpret_cast<int*>(smem + OFF_E);

if (warp >= NCW) {
const int pw = warp - NCW;
if (pw < 2) {
const int it = tid - NC;
const int* pt = A.page_table + (size_t)b * A.max_pages;
int e[NTMAX];
#pragma unroll
for (int i = 0; i < NTMAX; i++) e[i] = k0 + i * 64 + it < oend ? __ldg(pt + k0 + i * 64 + it) : 0;
#pragma unroll
for (int i = 0; i < NTMAX; i++) ent[i * 64 + it] = e[i];
bar_sync(3, 64);
const int ch = lane & 3, kq = lane >> 2;
const uint8_t* kc = A.kc + h * HD + ch * 16;
const uint8_t* vc = A.vc + h * HD + ch * 16;
for (int t = pw; t < ntile; t += 2) {
const int kb = k0 + t * KT;
const uint32_t st = sb + t * TSTAGE;
if (t >= VSH_FLY) mbar_wait(land0 + 8 * (t - VSH_FLY), 0);
if (kb < oend) {
#pragma unroll
for (int i = 0; i < 8; i++) {
const int key = kq + 8 * i, kp = kb + key;
if (kp >= seq && kp < k1) continue;
const size_t eo = (size_t)ent[min(kp, oend - 1) - k0] * (HKV * HD);
const uint32_t so = sw64(key, ch);
cp16(st + so, kc + eo);
cp16(st + KB + so, vc + eo);
}
}
cp_mbar_arrive(land0 + 8 * t);
}
asm volatile("griddepcontrol.wait;" ::: "memory");
const int jg = lane & 7;
for (int i = it >> 3; i < 32; i += 8) {
const int R = 32 * rank + i;
const size_t off = (size_t)(b * L + (R >> 3)) * QKV + (HQ + 2 * HKV) * HD + (h * GROUP + (R & 7)) * HD + 8 * jg;
float xg[8];
if constexpr (PARTS) {
float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
for (int pi = 0; pi < A.nparts; pi++) {
const float4 a0 = __ldcg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(A.qkv) + off + pi * A.pstride));
const float4 a1 = __ldcg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(A.qkv) + off + pi * A.pstride) + 1);
v0.x += a0.x; v0.y += a0.y; v0.z += a0.z; v0.w += a0.w;
v1.x += a1.x; v1.y += a1.y; v1.z += a1.z; v1.w += a1.w;
}
const float f8[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
for (int e2 = 0; e2 < 8; e2++) xg[e2] = __bfloat162float(__float2bfloat16_rn(f8[e2]));
} else {
const uint4 w = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(A.qkv) + off));
const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
for (int e2 = 0; e2 < 4; e2++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[e2]));
xg[2 * e2] = f.x;
xg[2 * e2 + 1] = f.y;
}
}
float4* gd = reinterpret_cast<float4*>(smem + OFF_G + i * 256 + 32 * jg);
gd[0] = make_float4(__fdividef(1.f, 1.f + __expf(-xg[0])), __fdividef(1.f, 1.f + __expf(-xg[1])),
__fdividef(1.f, 1.f + __expf(-xg[2])), __fdividef(1.f, 1.f + __expf(-xg[3])));
gd[1] = make_float4(__fdividef(1.f, 1.f + __expf(-xg[4])), __fdividef(1.f, 1.f + __expf(-xg[5])),
__fdividef(1.f, 1.f + __expf(-xg[6])), __fdividef(1.f, 1.f + __expf(-xg[7])));
}
__syncwarp();
if (lane == 0) mbar_arrive(bar_g);
} else {
for (int t = pw - 2; t < ntile; t += 2) {
const int kb = k0 + t * KT;
const uint32_t st = sb + t * TSTAGE;
mbar_wait(land0 + 8 * t, 0);
const int na = max(kb, seq), nb = min(kb + KT, k1);
if (na < nb) {
mbar_wait(bar_n, 0);
for (int i = lane; i < (nb - na) * 8; i += 32) {
const int kp = na + (i >> 3), isv = (i >> 2) & 1, c = i & 3, key = kp - kb;
const uint4 d = *reinterpret_cast<const uint4*>(smem + OFF_N + (kp - seq) * 128 + isv * 64 + c * 16);
*reinterpret_cast<uint4*>(smem + t * TSTAGE + isv * KB + sw64(key, c)) = d;
}
}
if (kb >= oend)
for (int i = lane; i < (kb + KT - max(k1, kb)) * 8; i += 32) {
const int key = max(k1, kb) - kb + (i >> 3), c = i & 7;
*reinterpret_cast<uint4*>(smem + t * TSTAGE + (c >> 2) * KB + sw64(key, c & 3)) = make_uint4(0, 0, 0, 0);
}
__syncwarp();
const uint32_t vb = st + KB;
uint32_t r[4][2][4];
#pragma unroll
for (int k = 0; k < 4; k++) {
const int key = 16 * k + 8 * ((lane >> 3) & 1) + (lane & 7);
#pragma unroll
for (int u = 0; u < 2; u++) ldsm_x4_t2(r[k][u], vb + sw64(key, 2 * u + (lane >> 4)));
}
#pragma unroll
for (int k = 0; k < 4; k++)
#pragma unroll
for (int u = 0; u < 2; u++)
#pragma unroll
for (int i = 0; i < 4; i++) keepu(r[k][u][i]);
__syncwarp();
#pragma unroll
for (int k = 0; k < 4; k++) {
#pragma unroll
for (int u = 0; u < 2; u++) {
const uint32_t* q4 = r[k][u];
const uint32_t wv[4] = {__byte_perm(q4[0], q4[1], 0x6420), __byte_perm(q4[0], q4[1], 0x7531),
__byte_perm(q4[2], q4[3], 0x6420), __byte_perm(q4[2], q4[3], 0x7531)};
const int e = lane >> 3, nn = 32 * u + 16 * (e >> 1) + 2 * (lane & 7) + (e & 1);
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
:: "r"(vb + nn * 64 + ((k ^ ((nn >> 1) & 3)) << 4)), "r"(wv[0]), "r"(wv[1]), "r"(wv[2]), "r"(wv[3])
: "memory");
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive(full0 + 8 * t);
}
}
cl_wait();
cl_arrive_relaxed();
cl_wait();
return;
}

const int j = lane & 7, grp = tid >> 3;
const bool pu = grp < 40;
const bool isq = grp < 32, iskv = !isq;
const int kvu = 8 * rank + grp - 32, tok = isq ? (32 * rank + grp) >> 3 : kvu >> 1, isv = iskv && (kvu & 1);
cl_wait();
int crow = 0;
float rsc = 1.f;
if (pu && iskv) {
crow = A.page_table[(size_t)b * A.max_pages + seq + tok];
rsc = isv ? *A.v_scale : *A.k_scale;
}
if (!pu && A.rope)
for (int i = tid - 320; i < 256; i += NC - 320) {
float sn, cs;
sincosf((float)(seq + (i >> 5)) * A.inv_freq[i & 31], &sn, &cs);
reinterpret_cast<float2*>(smem + OFF_R)[i] = make_float2(cs, sn);
}
asm volatile("griddepcontrol.wait;" ::: "memory");
float x[8];
if (pu) {
const int col = isq ? (h * GROUP + ((32 * rank + grp) & 7)) * HD : HQ * HD + isv * HKV * HD + h * HD;
const size_t off = (size_t)(b * L + tok) * QKV + col + 8 * j;
if constexpr (PARTS) {
float4 a4[8];
#pragma unroll
for (int i = 0; i < 4; i++)
#pragma unroll
for (int hf = 0; hf < 2; hf++)
a4[2 * i + hf] = i < A.nparts
? __ldcg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(A.qkv) + off + i * A.pstride) + hf)
: make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float4 a = a4[2 * i + hf];
v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
}
const __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y), h1 = __floats2bfloat162_rn(v.z, v.w);
x[4 * hf] = __bfloat162float(h0.x); x[4 * hf + 1] = __bfloat162float(h0.y);
x[4 * hf + 2] = __bfloat162float(h1.x); x[4 * hf + 3] = __bfloat162float(h1.y);
}
} else {
const uint4 w = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(A.qkv) + off));
const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[e]));
x[2 * e] = a.x; x[2 * e + 1] = a.y;
}
}
}
bar_sync(1, NC);
const uint32_t qs = sb + OFF_Q;
if (pu) {
float a4[4];
#pragma unroll
for (int e = 0; e < 4; e++) a4[e] = x[2 * e] * x[2 * e] + x[2 * e + 1] * x[2 * e + 1];
#pragma unroll
for (int o = 4; o > 0; o >>= 1)
#pragma unroll
for (int e = 0; e < 4; e++) a4[e] += __shfl_xor_sync(0xffffffffu, a4[e], o);
const float ss = (a4[0] + a4[2]) + (a4[1] + a4[3]);
if (!isv) {
const float rr = rsqrtf(ss / HD + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; e++) x[e] *= rr;
if (A.rope) {
const float4* rt = reinterpret_cast<const float4*>(smem + OFF_R) + tok * 16 + 2 * j;
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const float4 r = rt[hf];
float y0 = x[4 * hf] * r.x - x[4 * hf + 1] * r.y, y1 = x[4 * hf] * r.y + x[4 * hf + 1] * r.x;
x[4 * hf] = y0; x[4 * hf + 1] = y1;
y0 = x[4 * hf + 2] * r.z - x[4 * hf + 3] * r.w; y1 = x[4 * hf + 2] * r.w + x[4 * hf + 3] * r.z;
x[4 * hf + 2] = y0; x[4 * hf + 3] = y1;
}
}
}
const float sc = iskv ? 1.f / rsc : 1.f;
uint32_t w[2];
#pragma unroll
for (int hf = 0; hf < 2; hf++)
w[hf] = (uint32_t)to_e4m3(x[4 * hf] * sc) | ((uint32_t)to_e4m3(x[4 * hf + 1] * sc) << 8) |
((uint32_t)to_e4m3(x[4 * hf + 2] * sc) << 16) | ((uint32_t)to_e4m3(x[4 * hf + 3] * sc) << 24);
const uint32_t p0 = __shfl_xor_sync(0xffffffffu, w[0], 1), p1 = __shfl_xor_sync(0xffffffffu, w[1], 1);
const uint4 d = (j & 1) ? make_uint4(p0, p1, w[0], w[1]) : make_uint4(w[0], w[1], p0, p1);
const int kb = j >> 1;
if (isq) {
const int r = 32 * rank + grp;
const uint32_t dst = qs + (kb * 8 + (r >> 3)) * 128 + (r & 7) * 16;
st_async16(mapa(dst, j & 1), d, mapa(bar_q, j & 1));
} else {
*reinterpret_cast<uint2*>((isv ? A.vc : A.kc) + (size_t)crow * (HKV * HD) + h * HD + 8 * j) = make_uint2(w[0], w[1]);
if ((j & 1) == 0) {
const int own = seq + tok >= ks;
st_async16(mapa(sb + OFF_N + tok * 128 + isv * 64 + kb * 16, own), d, mapa(bar_n, own));
}
}
}

const int wg = warp >> 2, mt = warp & 3, g = lane >> 2, q = lane & 3;
mbar_wait(bar_q, 0);
const int pa = seq + (mt * 16 + g) / 8, pb = seq + (mt * 16 + g + 8) / 8;
const int loa = pa - A.window + 1, lob = pb - A.window + 1;
float m_a = -1e30f, m_b = -1e30f, la = 0.f, lb = 0.f;
float acc[32];
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
const float scale_log2 = A.scale_log2;
for (int tile = wg; tile < ntile; tile += 4) {
const uint32_t st = sb + tile * TSTAGE, vbuf = st + KB;
mbar_wait(full0 + 8 * tile, 0);
float s[32];
wg_fence();
wg_qk_ss_d(s, wg_desc(qs), wg_desc_sw64(st), 0);
wg_qk_ss_d(s, wg_desc(qs + 2 * 1024), wg_desc_sw64(st + 32), 1);
wg_commit_wait();
#pragma unroll
for (int i = 0; i < 32; i++) keepf(s[i]);
const int kbase = k0 + tile * KT;
if (kbase < lo + L || kbase + KT > oend) {
const int a_lo = loa - kbase - 2 * q, a_hi = min(pa, k1 - 1) - kbase - 2 * q;
const int b_lo = lob - kbase - 2 * q, b_hi = min(pb, k1 - 1) - kbase - 2 * q;
#pragma unroll
for (int nn = 0; nn < 8; nn++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int c = nn * 8 + (i & 1);
const bool vis = i >= 2 ? (c >= b_lo && c <= b_hi) : (c >= a_lo && c <= a_hi);
s[4 * nn + i] = vis ? s[4 * nn + i] : -INFINITY;
}
}
uint32_t pf[2][4];
{
float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
for (int nn = 0; nn < 8; nn++) {
mx_a = fmaxf(mx_a, fmaxf(s[4 * nn], s[4 * nn + 1]));
mx_b = fmaxf(mx_b, fmaxf(s[4 * nn + 2], s[4 * nn + 3]));
}
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, o));
mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, o));
}
mx_a *= scale_log2;
mx_b *= scale_log2;
if (mx_a > m_a) {
const float ca = ex2f(m_a - mx_a);
m_a = mx_a;
la *= ca;
#pragma unroll
for (int nn = 0; nn < 8; nn++) { acc[4 * nn] *= ca; acc[4 * nn + 1] *= ca; }
}
if (mx_b > m_b) {
const float cb = ex2f(m_b - mx_b);
m_b = mx_b;
lb *= cb;
#pragma unroll
for (int nn = 0; nn < 8; nn++) { acc[4 * nn + 2] *= cb; acc[4 * nn + 3] *= cb; }
}
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
float pv[16];
#pragma unroll
for (int i = 0; i < 16; i++) pv[i] = ex2f(fmaf(s[16 * kk + i], scale_log2, (i & 2) ? 8.f - m_b : 8.f - m_a));
#pragma unroll
for (int i = 0; i < 16; i++) {
if (i & 2) lb += pv[i];
else la += pv[i];
}
pf[kk][0] = e4m3x4(pv[0], pv[1], pv[4], pv[5]);
pf[kk][1] = e4m3x4(pv[2], pv[3], pv[6], pv[7]);
pf[kk][2] = e4m3x4(pv[8], pv[9], pv[12], pv[13]);
pf[kk][3] = e4m3x4(pv[10], pv[11], pv[14], pv[15]);
}
}
#pragma unroll
for (int i = 0; i < 32; i++) keepf(acc[i]);
#pragma unroll
for (int kk = 0; kk < 2; kk++)
#pragma unroll
for (int i = 0; i < 4; i++) keepu(pf[kk][i]);
wg_fence();
wg_pv64(acc, pf[0], wg_desc_sw64(vbuf));
wg_pv64(acc, pf[1], wg_desc_sw64(vbuf) + 2);
wg_commit_wait();
#pragma unroll
for (int i = 0; i < 32; i++) keepf(acc[i]);
keepf(la);
keepf(lb);
}
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
la += __shfl_xor_sync(0xffffffffu, la, o);
lb += __shfl_xor_sync(0xffffffffu, lb, o);
}

{
unsigned char* pw = smem + wg * TSTAGE;
const float ia = la > 0.f ? __fdividef(1.f, la) : 0.f, ib = lb > 0.f ? __fdividef(1.f, lb) : 0.f;
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const int r = mt * 16 + g + 8 * hf;
const float iv = hf ? ib : ia;
#pragma unroll
for (int nn = 0; nn < 8; nn++)
*reinterpret_cast<__half2*>(pw + r * 128 + ((nn ^ g) << 4) + 4 * q) =
__floats2half2_rn(acc[4 * nn + 2 * hf] * iv, acc[4 * nn + 2 * hf + 1] * iv);
if (q == 0) reinterpret_cast<float2*>(smem + OFF_W)[wg * 64 + r] = make_float2(hf ? m_b : m_a, hf ? lb : la);
}
}
bar_sync(2, NC);
const int r = tid >> 3, jj = tid & 7;
float o[8], M = -1e30f, l = 0.f;
{
float2 ml[4];
uint4 ov[4];
#pragma unroll
for (int w = 0; w < 4; w++) {
ml[w] = reinterpret_cast<const float2*>(smem + OFF_W)[w * 64 + r];
ov[w] = *reinterpret_cast<const uint4*>(smem + w * TSTAGE + r * 128 + ((jj ^ (r & 7)) << 4));
}
#pragma unroll
for (int w = 0; w < 4; w++) M = fmaxf(M, ml[w].x);
#pragma unroll
for (int e = 0; e < 8; e++) o[e] = 0.f;
#pragma unroll
for (int w = 0; w < 4; w++) {
const float c = ex2f(ml[w].x - M) * ml[w].y;
l += c;
const uint32_t hv[4] = {ov[w].x, ov[w].y, ov[w].z, ov[w].w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hv[e]));
o[2 * e] = fmaf(c, f.x, o[2 * e]);
o[2 * e + 1] = fmaf(c, f.y, o[2 * e + 1]);
}
}
const float il = l > 0.f ? __fdividef(1.f, l) : 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) o[e] *= il;
}
const float mown = M <= -1e29f ? -INFINITY : M;
if ((r >> 5) != rank) {
const int peer = rank ^ 1;
const uint32_t rbar = mapa(bar_rx, peer), dst = mapa(sb + OFF_RX + (r & 31) * PRW + 32 * jj, peer);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "f"(o[0]), "f"(o[1]), "f"(o[2]), "f"(o[3]), "r"(rbar) : "memory");
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst + 16), "f"(o[4]), "f"(o[5]), "f"(o[6]), "f"(o[7]), "r"(rbar) : "memory");
if (jj == 0)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
:: "r"(mapa(sb + OFF_RX + (r & 31) * PRW + 256, peer)), "f"(mown), "f"(l), "r"(rbar) : "memory");
} else {
const float vs = *A.v_scale;
mbar_wait(bar_rx, 0);
mbar_wait(bar_g, 0);
const unsigned char* rx = smem + OFF_RX + (r & 31) * PRW;
const float2 mlp = *reinterpret_cast<const float2*>(rx + 256);
const float4 p0 = *reinterpret_cast<const float4*>(rx + 32 * jj), p1 = *reinterpret_cast<const float4*>(rx + 32 * jj + 16);
const float op[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
const float mn = fmaxf(mown, mlp.x);
const float wo = mown != -INFINITY ? ex2f(mown - mn) * l : 0.f, wp = mlp.x != -INFINITY ? ex2f(mlp.x - mn) * mlp.y : 0.f;
const float sc = __fdividef(vs, wo + wp);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) {
o[e] = fmaf(wo, o[e], wp * op[e]) * sc;
ss += o[e] * o[e];
}
#pragma unroll
for (int k = 1; k < 8; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
const float rr = rsqrtf(ss / HD + 1e-5f);
const float4* gp = reinterpret_cast<const float4*>(smem + OFF_G + (r & 31) * 256 + 32 * jj);
const float4 g0 = gp[0], g1 = gp[1];
const float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
uint32_t res[4];
#pragma unroll
for (int e = 0; e < 4; e++) {
const __nv_bfloat162 x2 = __floats2bfloat162_rn(o[2 * e] * rr * gg[2 * e], o[2 * e + 1] * rr * gg[2 * e + 1]);
res[e] = *reinterpret_cast<const uint32_t*>(&x2);
}
asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"
:: "l"(A.out + (size_t)(b * L + (r >> 3)) * HQ * HD + (h * GROUP + (r & 7)) * HD + 8 * jj), "r"(res[0]),
"r"(res[1]), "r"(res[2]), "r"(res[3]) : "memory");
}
cl_arrive_relaxed();
cl_wait();
}

static cudaLaunchConfig_t vsh_cfg_(const void* k, int B, cudaStream_t st, cudaLaunchAttribute* attr) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(2, 2, B);
cfg.blockDim = dim3(NT);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = st;
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
attr[1].id = cudaLaunchAttributeClusterDimension;
attr[1].val.clusterDim.x = 2;
attr[1].val.clusterDim.y = 1;
attr[1].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 2;
return cfg;
}
template <bool PARTS>
static void vsh_init() {
static bool init = false;
if (!init) {
cudaFuncSetAttribute(vsh_kernel<PARTS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
init = true;
}
}
int64_t vsh_occ(bool parts) {
cudaLaunchAttribute attr[2];
int n = 0;
if (parts) {
vsh_init<true>();
cudaLaunchConfig_t cfg = vsh_cfg_((const void*)vsh_kernel<true>, 32, 0, attr);
cfg.attrs = attr + 1;
cfg.numAttrs = 1;
cudaOccupancyMaxActiveClusters(&n, vsh_kernel<true>, &cfg);
} else {
vsh_init<false>();
cudaLaunchConfig_t cfg = vsh_cfg_((const void*)vsh_kernel<false>, 32, 0, attr);
cfg.attrs = attr + 1;
cfg.numAttrs = 1;
cudaOccupancyMaxActiveClusters(&n, vsh_kernel<false>, &cfg);
}
return n;
}
void vsh(torch::Tensor qkv, int64_t nparts, torch::Tensor inv_freq, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens, int64_t window, bool rope,
double scale_log2, torch::Tensor out) {
const int B = seq_lens.size(0), T = out.size(0);
const bool parts = qkv.scalar_type() == torch::kFloat32;
TORCH_CHECK(T == 8 * B && B <= 64 && (!parts || (nparts >= 1 && nparts <= 4)), "vsh: 8 tokens a request, up to 4 partials");
TORCH_CHECK(window > 0 && window <= 2048, "vsh: a sliding window of at most 2048 keys");
VshArgs a;
a.qkv = qkv.data_ptr();
a.nparts = parts ? (int)nparts : 0;
a.pstride = (size_t)T * 2304;
TORCH_CHECK(inv_freq.device().is_cpu() && inv_freq.numel() == 32, "vsh: inv_freq on the host");
for (int i = 0; i < 32; i++) a.inv_freq[i] = inv_freq.data_ptr<float>()[i];
a.k_scale = k_scale.data_ptr<float>();
a.v_scale = v_scale.data_ptr<float>();
a.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
a.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
a.page_table = page_table.data_ptr<int>();
a.max_pages = page_table.size(1);
a.seq_lens = seq_lens.data_ptr<int>();
a.window = (int)window;
a.rope = rope ? 1 : 0;
a.scale_log2 = (float)scale_log2;
a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
auto st = c10::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[2];
if (parts) {
vsh_init<true>();
cudaLaunchConfig_t cfg = vsh_cfg_((const void*)vsh_kernel<true>, B, st, attr);
cudaLaunchKernelEx(&cfg, vsh_kernel<true>, a);
} else {
vsh_init<false>();
cudaLaunchConfig_t cfg = vsh_cfg_((const void*)vsh_kernel<false>, B, st, attr);
cudaLaunchKernelEx(&cfg, vsh_kernel<false>, a);
}
}
"""
okc_vsh_CPP_SRC = r"""
int64_t vsh_occ(bool parts);
void vsh(torch::Tensor qkv, int64_t nparts, torch::Tensor inv_freq, torch::Tensor k_scale, torch::Tensor v_scale,
				 torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens, int64_t window, bool rope,
				 double scale_log2, torch::Tensor out);
"""
okc_vsh__ext = None
def okc_vsh_module():
	global okc_vsh__ext
	if okc_vsh__ext is None:
		okc_vsh__ext = load_inline(name='okc_vsh' + '', cpp_sources=okc_vsh_CPP_SRC, cuda_sources=okc_vsh_CUDA_SRC, functions=['vsh_occ', 'vsh'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', *''.replace(',', ' ').split()])
	return okc_vsh__ext
okc_vsh_RANGE = (17, 32)
okc_vsh__occ = {}
def okc_vsh_applies(B, parts, window):
	if not okc_vsh_RANGE[0] <= B <= okc_vsh_RANGE[1] or not 0 < window <= 2048:
		return False
	if parts not in okc_vsh__occ:
		okc_vsh__occ[parts] = okc_vsh_module().vsh_occ(parts)
	return 2 * B <= okc_vsh__occ[parts]

# ---- qxr.py as okc_qxr
okc_qxr_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <map>
#include <tuple>

constexpr int T = 128, K = 8192, NQKV = 2304, KP = 4, NKB = K / KP / 64;
constexpr int NQ = 1280, QT = NQ / 64 * KP, GT = (NQKV - NQ) / 128 * KP;
constexpr int SLOT_Q = 24576, S_Q = 8, SLOT_G = 32768, S_G = 6, RING = 196608;
constexpr int NTHR = 160;
constexpr int SMEM = 1024 + RING + 256;
constexpr int CLAIM0 = 16;
struct Roles { short r[256]; };

""" + _H13 + r"""
__device__ __forceinline__ void mbar_inval(uint32_t a) { asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
""" + _H12 + r"""
""" + _H9 + r"""
""" + _H10 + r"""
__device__ __forceinline__ void mbar_arrive_if(uint32_t a, bool c) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(a), "r"((uint32_t)c) : "memory");
}
""" + _H8 + r"""
""" + _H7 + r"""
__device__ __forceinline__ unsigned long long gtime() {
unsigned long long t;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
return t;
}
WGMMA_SRC
template <int N> __device__ __forceinline__ void wgmma_t(float* d, uint64_t da, uint64_t db, int sc);
template <> __device__ __forceinline__ void wgmma_t<64>(float* d, uint64_t da, uint64_t db, int sc) { wgmma_n64(d, da, db, sc); }
template <> __device__ __forceinline__ void wgmma_t<128>(float* d, uint64_t da, uint64_t db, int sc) { wgmma_n128(d, da, db, sc); }

#define QS(i) do {} while (0)
#define QSV(i, v) do {} while (0)

__device__ __forceinline__ void init_ring(uint32_t bar0, int ns) {
for (int i = 0; i < ns; i++) {
mbar_init(bar0 + 8 * i, 1);
mbar_init(bar0 + 64 + 8 * i, 4);
}
}

template <int R, int SLOT, int SS>
__device__ __forceinline__ void produce(uint32_t sb, uint32_t bar0, const CUtensorMap* xm, const CUtensorMap* wm, int row, int part,
int depth, int first) {
const uint32_t fbar = bar0, ebar = bar0 + 64;
for (int g = 0; g < NKB; g++) {
const int s = g % SS;
if (g >= SS) mbar_wait(ebar + 8 * s, (g / SS - 1) & 1);
if (g < first && g >= depth) {
const int h = g - depth;
mbar_wait(ebar + 8 * (h % SS), (h / SS) & 1);
}
mbar_expect(fbar + 8 * s, 16384 + R * 128);
const int k = (part * NKB + g) * 64;
tma2(sb + s * SLOT, xm, k, 0, fbar + 8 * s);
tma2(sb + s * SLOT + 16384, wm, k, row, fbar + 8 * s);
}
}

template <int R>
__device__ __forceinline__ void store(const float (&acc0)[R / 2], const float (&acc1)[R / 2], float* __restrict__ out, int col0,
int part, int wl, int lane) {
float* o = out + (size_t)part * T * NQKV + col0 + 2 * (lane & 3);
#pragma unroll
for (int a = 0; a < 2; a++) {
const int t = a * 64 + 16 * wl + (lane >> 2);
#pragma unroll
for (int j = 0; j < R / 8; j++)
#pragma unroll
for (int h = 0; h < 2; h++) {
const float* acc = a ? acc1 : acc0;
*reinterpret_cast<float2*>(o + (size_t)(t + 8 * h) * NQKV + 8 * j) = make_float2(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
}
}
}

template <int R, int SLOT, int SS>
__device__ __forceinline__ bool consume(uint32_t sb, uint32_t bar0, float* __restrict__ out, int col0, int part, int wl, int lane,
bool first_tile, volatile int* s_tile) {
const uint32_t fbar = bar0, ebar = bar0 + 64;
float acc0[R / 2], acc1[R / 2];
#pragma unroll 1
for (int g = 0; g < NKB; g++) {
const int s = g % SS;
mbar_wait(fbar + 8 * s, (g / SS) & 1);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
const uint64_t da = desc_sw128(sb + s * SLOT), da1 = desc_sw128(sb + s * SLOT + 8192), db = desc_sw128(sb + s * SLOT + 16384);
#pragma unroll
for (int kk = 0; kk < 4; kk++) wgmma_t<R>(acc0, da + 2 * kk, db + 2 * kk, (g | kk) ? 1 : 0);
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
mbar_arrive_if(ebar + 8 * ((g + SS - 1) % SS), g > 0 && lane == 0);
#pragma unroll
for (int kk = 0; kk < 4; kk++) wgmma_t<R>(acc1, da1 + 2 * kk, db + 2 * kk, (g | kk) ? 1 : 0);
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
mbar_arrive_if(ebar + 8 * ((NKB - 1) % SS), lane == 0);
bool own = true;
if (first_tile) {
mbar_wait(bar0 + 128, 0);
own = s_tile[1];
}
if (own) store<R>(acc0, acc1, out, col0, part, wl, lane);
return own;
}

__global__ void __launch_bounds__(NTHR, 1) qxr_kernel(const __grid_constant__ Roles role, const __grid_constant__ CUtensorMap w64,
const __grid_constant__ CUtensorMap w128,
const __grid_constant__ CUtensorMap xmap, float* __restrict__ out,
int* __restrict__ ctl, int gdepth, int gfirst) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)), sb = (sraw + 1023) & ~1023u;
const uint32_t bar0 = sb + RING, cbar = bar0 + 128;
volatile int* s_tile = reinterpret_cast<volatile int*>(smem_raw + (bar0 + 144 - sraw));
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
asm volatile("griddepcontrol.launch_dependents;");
QS(0);
unsigned smid;
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
int t = role.r[smid & 255];
if (tid == 0) {
init_ring(bar0, t >= QT ? S_G : S_Q);
mbar_init(cbar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
for (int pass = 0; pass < 2; pass++) {
if (warp == 4) {
if (lane == 0) {
int won = 1;
if (t >= QT) {
const int u = t - QT;
produce<128, SLOT_G, S_G>(sb, bar0, &xmap, &w128, NQ + 128 * (u / KP), u % KP, gdepth, gfirst);
} else if (t >= 0) {
produce<64, SLOT_Q, S_Q>(sb, bar0, &xmap, &w64, 64 * (t / KP), t % KP, S_Q, 0);
}
if (pass == 0) {
won = atomicCAS(ctl + CLAIM0 + (smid & 255), 0, 1) == 0;
QS(1);
int nxt = -1;
if (!won) {
for (int sm = 0; sm < 256 && nxt == -1; sm++)
if (role.r[sm] != -2 && atomicCAS(ctl + CLAIM0 + sm, 0, 1) == 0) nxt = role.r[sm] >= 0 ? role.r[sm] : -2;
}
s_tile[1] = won;
s_tile[2] = nxt;
mbar_arrive(cbar);
}
}
__syncwarp();
} else {
bool own = true;
if (t >= QT) {
const int u = t - QT;
own = consume<128, SLOT_G, S_G>(sb, bar0, out, NQ + 128 * (u / KP), u % KP, warp, lane, pass == 0, s_tile);
} else if (t >= 0) {
own = consume<64, SLOT_Q, S_Q>(sb, bar0, out, 64 * (t / KP), t % KP, warp, lane, pass == 0, s_tile);
}
if (t >= 0) {
if (pass == 0) QS(3);
if (own) {
__threadfence();
asm volatile("bar.sync 1, 128;" ::: "memory");
if (tid == 0) {
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(ctl + (t >= QT ? 1 : 0)) : "memory");
QS(4);
QSV(7, t);
}
}
}
}
if (pass == 1) break;
mbar_wait(cbar, 0);
if (s_tile[1] || s_tile[2] < 0) break;
t = s_tile[2];
asm volatile("bar.sync 2, 160;" ::: "memory");
if (tid == 0) {
for (int i = 0; i < 8; i++) {
mbar_inval(bar0 + 8 * i);
mbar_inval(bar0 + 64 + 8 * i);
}
init_ring(bar0, t >= QT ? S_G : S_Q);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("bar.sync 2, 160;" ::: "memory");
}
__syncthreads();
if (tid == 0) {
QS(5);
QSV(6, smid);
if (atomicAdd(ctl + 2, 1) == 131) {
int4* c4 = reinterpret_cast<int4*>(ctl + CLAIM0);
#pragma unroll 1
for (int i = 0; i < 256 / 4; i++) c4[i] = make_int4(0, 0, 0, 0);
ctl[2] = 0;
__threadfence();
}
}
}

""" + _H11 + r"""

static const CUtensorMap& tmap(const void* p, int rows, int cols, int box_cols, int box_rows) {
static std::map<std::tuple<const void*, int, int, int, int>, CUtensorMap> cache;
auto key = std::make_tuple(p, rows, cols, box_cols, box_rows);
auto it = cache.find(key);
if (it != cache.end()) return it->second;
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
cuuint32_t es[2] = {1, 1};
CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return cache.emplace(key, m).first->second;
}

static Roles g_roles;
static bool g_roles_set = false;
static const void* g_roles_ptr = nullptr;
void qxr_roles(torch::Tensor role) {
auto h = role.to(torch::kCPU).contiguous();
TORCH_CHECK(h.numel() >= 256 && h.scalar_type() == torch::kInt16, "qxr_roles: int16 [256]");
for (int i = 0; i < 256; i++) g_roles.r[i] = h.data_ptr<int16_t>()[i];
g_roles_set = true;
g_roles_ptr = role.data_ptr();
}

void qxr_init() {
static bool set = false;
if (!set) {
cudaFuncSetAttribute(qxr_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
set = true;
}
}

void qxr(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor role, torch::Tensor ctl, int64_t gdepth,
int64_t gfirst) {
TORCH_CHECK(x.size(0) == T && x.size(1) == K && W.size(0) == NQKV && W.size(1) == K && out.numel() == (int64_t)KP * T * NQKV &&
x.is_contiguous() && W.is_contiguous() && out.is_contiguous() && out.scalar_type() == torch::kFloat32 &&
role.numel() >= 256 && role.scalar_type() == torch::kInt16 && ctl.numel() >= CLAIM0 + 256 &&
ctl.scalar_type() == torch::kInt32 && gdepth >= 1 && gdepth <= S_G, "qxr: shapes");
TORCH_CHECK(g_roles_set && g_roles_ptr == role.data_ptr(), "qxr: qxr_roles(role) first (outside capture)");
qxr_init();
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(132);
cfg.blockDim = dim3(NTHR);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = c10::cuda::getCurrentCUDAStream();
cfg.numAttrs = 0;
const auto e = cudaLaunchKernelEx(&cfg, qxr_kernel, g_roles, tmap(W.data_ptr(), NQKV, K, 64, 64),
tmap(W.data_ptr(), NQKV, K, 64, 128), tmap(x.data_ptr(), T, K, 64, T),
reinterpret_cast<float*>(out.data_ptr()), reinterpret_cast<int*>(ctl.data_ptr()),
(int)gdepth, (int)gfirst);
TORCH_CHECK(e == cudaSuccess, "qxr launch: ", cudaGetErrorString(e));
}
"""
okc_qxr_STAMP_SRC = r"""
"""
okc_qxr_MAP_SRC = r"""
__global__ void qxr_map_kernel(int* out, int spin) {
unsigned s;
asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
if (threadIdx.x == 0) out[blockIdx.x] = (int)s;
const unsigned long long t0 = gtime();
while (gtime() - t0 < (unsigned long long)spin) {}
}
torch::Tensor qxr_domains(int64_t reps) {
cudaFuncSetAttribute(qxr_map_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
cudaFuncSetAttribute(qxr_map_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
int par[256];
for (int i = 0; i < 256; i++) par[i] = i;
auto find = [&](int x) { while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; } return x; };
bool seen[256] = {};
int* d;
cudaMalloc(&d, 132 * sizeof(int));
const int cls[6] = {16, 12, 8, 6, 4, 2};
for (int ci = 0; ci < 6; ci++) {
const int cl = cls[ci], n = 132 / cl * cl;
for (int r = 0; r < reps; r++) {
cudaMemset(d, 0xff, 132 * sizeof(int));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(n);
cfg.blockDim = dim3(32);
cfg.dynamicSmemBytes = 200 * 1024;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = cl;
at[0].val.clusterDim.y = 1;
at[0].val.clusterDim.z = 1;
cfg.attrs = at;
cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, qxr_map_kernel, d, 20000);
int h[132];
cudaMemcpy(h, d, n * sizeof(int), cudaMemcpyDeviceToHost);
for (int c = 0; c < n / cl; c++) {
const int a = h[c * cl];
if (a < 0 || a > 255) continue;
seen[a] = true;
for (int j = 1; j < cl; j++) {
const int b = h[c * cl + j];
if (b < 0 || b > 255) continue;
seen[b] = true;
par[find(b)] = find(a);
}
}
}
}
cudaFree(d);
auto out = torch::full({256}, -1, torch::dtype(torch::kInt32));
int* o = out.data_ptr<int>();
for (int s = 0; s < 256; s++)
if (seen[s]) {
const int rt = find(s);
int mn = s;
for (int u = 0; u < 256; u++)
if (seen[u] && find(u) == rt && u < mn) mn = u;
o[s] = mn;
}
return out;
}
"""
okc_qxr_CPP = r"""void qxr(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor role, torch::Tensor ctl, int64_t gdepth, int64_t gfirst); void qxr_init(); void qxr_roles(torch::Tensor role); torch::Tensor qxr_domains(int64_t reps);"""
okc_qxr__ext = {}
def okc_qxr_module(flags=''):
	flags = ' '.join(flags.replace(',', ' ').split())
	if flags not in okc_qxr__ext:
		tag = ''.join((c for c in flags if c.isalnum()))[:40]
		src = okc_qxr_CUDA_SRC.replace('WGMMA_SRC', okc_o_pre__wgmma(64) + okc_o_pre__wgmma(128))
		okc_qxr__ext[flags] = load_inline(name='okc_qxr' + tag, cpp_sources=okc_qxr_CPP, cuda_sources=src + okc_qxr_STAMP_SRC + okc_qxr_MAP_SRC, functions=['qxr', 'qxr_init', 'qxr_roles', 'qxr_domains'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '-lineinfo', '-Xcompiler', '-fno-gnu-unique', *flags.split()])
	return okc_qxr__ext[flags]
def okc_qxr_roles(clusters=16, size=6, reps=32):
	dom = okc_qxr_module().qxr_domains(reps).tolist()
	groups = {}
	for s, d in enumerate(dom):
		if d >= 0:
			groups.setdefault(d, []).append(s)
	if len([s for s in dom if s >= 0]) != 132:
		return None
	need, vsa_sms, gate_sms = (clusters, [], [])
	for g in sorted(groups.values(), key=lambda v: (-len(v), v[0])):
		take = min(need, len(g) // size)
		need -= take
		if take:
			vsa_sms.append(g[:take * size])
		gate_sms += g[take * size:]
	if need > 0 or len(gate_sms) < 32 or sum((len(v) for v in vsa_sms)) < 80:
		return None
	quota = [0] * len(vsa_sms)
	for _ in range(80):
		d = min((i for i in range(len(vsa_sms)) if quota[i] < len(vsa_sms[i])), key=lambda i: (quota[i], -len(vsa_sms[i])))
		quota[d] += 1
	qkv = [s for v, q in zip(vsa_sms, quota) for s in v[:q]]
	gates = sorted(gate_sms)[:32]
	role = [-2] * 256
	for s, d in enumerate(dom):
		if d >= 0:
			role[s] = -1
	for t, s in enumerate(qkv):
		role[s] = t
	for t, s in enumerate(gates):
		role[s] = 80 + t
	return (torch.tensor(role, dtype=torch.int16, device='cuda'), qkv, gates)

# ---- dense.py as okc_dense
okc_dense_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <stdint.h>

#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
""" + _H14 + r"""

__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
	asm volatile(
			"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
""" + _H1 + r"""
""" + _H3 + r"""
""" + _H15 + r"""

KTRACE_SRC
__device__ __forceinline__ float2 tt_coef(const float* sums, const unsigned* cnt, int grid, int t) {
const unsigned c = __ldcg(cnt);
const int par = (int)((c / (unsigned)grid + 1u) & 1u);
const float4 tot = __ldcg(reinterpret_cast<const float4*>(sums + par * 64 + t * 4));
const float ra = rsqrtf(tot.x / 8192.f + 1e-8f);
const float rs = rsqrtf((tot.y + 2.f * ra * tot.z + ra * ra * tot.w) / 8192.f + 1e-5f);
return make_float2(ra, rs);
}
template <int NT, int STAGES, bool TL = false>
__global__ void __launch_bounds__(256, 2) dense_kernel(const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ x,
float* __restrict__ out, int M, int N, int ncols, int K, int KS, int fold, size_t pstride,
const float* __restrict__ tt_sums = nullptr,
const unsigned* __restrict__ tt_cnt = nullptr, int tt_grid = 0) {
constexpr int WR = 2 * NT, WK = 4 / NT, TG = 8 * NT, XROW = 72;
constexpr int WSLOT = 4 * 32 * 16;
constexpr int XSLOT = WK * TG * XROW * 2;
extern __shared__ __align__(16) unsigned char smem_raw[];
float (*red)[WK > 1 ? WK - 1 : 1][NT][32][4] =
reinterpret_cast<float (*)[WK > 1 ? WK - 1 : 1][NT][32][4]>(smem_raw + STAGES * (8 * WSLOT + XSLOT));
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int wr = warp % WR, kp = warp / WR;
const int li = wr * 32 + lane;
const int KCH = K / 64;
const int chk = KCH / KS / WK;
const int rowblocks = N / (16 * WR);
const int items = rowblocks * KS;
const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
const uint32_t w_dst = smem_base + warp * WSLOT + lane * 16;
const unsigned char* w_rd = smem_raw + warp * WSLOT + lane * 16;
const unsigned char* x_rd = smem_raw + 8 * WSLOT * STAGES + ((kp * TG + g) * XROW + 16 * q) * 2;
constexpr int XSEG = TG * 8;
constexpr int XPER = (XSEG + 32 * WR - 1) / (32 * WR);
if constexpr (!TL) PDL_TRIGGER();
KT_START();
if (blockIdx.x < items && lane == 0) {
const int rb = blockIdx.x % rowblocks, ks = blockIdx.x / rowblocks;
const uint4* w0 = W + ((size_t)(rb * WR + wr) * KCH + (ks * WK + kp) * chk) * 128;
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(w0), "r"(chk * 2048) : "memory");
}
PDL_WAIT();
if constexpr (TL) PDL_TRIGGER();
KT_WAITED(0);

for (int item = blockIdx.x; item < items; item += gridDim.x) {
const int rb = item % rowblocks, ks = item / rowblocks;
const int rg = rb * WR + wr;
const int c0 = (ks * WK + kp) * chk;
const uint4* wsrc = W + ((size_t)rg * KCH + c0) * 128 + lane;
const __nv_bfloat16* xsrc[XPER];
uint32_t xdst[XPER];
int xn[XPER];
#pragma unroll
for (int s = 0; s < XPER; s++) {
const int seg = li + s * 32 * WR, tok = seg >> 3, sg = seg & 7;
xn[s] = (seg < XSEG && tok < M) ? 16 : 0;
xsrc[s] = x + (size_t)(tok < M ? tok : 0) * K + c0 * 64 + sg * 8;
xdst[s] = smem_base + 8 * WSLOT * STAGES + ((kp * TG + (seg < XSEG ? tok : 0)) * XROW + sg * 8) * 2;
}
auto issue = [&](int c, int slot) {
if (c < chk) {
const uint4* ws = wsrc + c * 128;
#pragma unroll
for (int j = 0; j < 4; j++)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(w_dst + slot * 8 * WSLOT + j * 512), "l"(ws + j * 32));
#pragma unroll
for (int s = 0; s < XPER; s++)
if (li + s * 32 * WR < XSEG)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(xdst[s] + slot * XSLOT), "l"(xsrc[s] + c * 64), "r"(xn[s]));
}
cp_commit();
};
#pragma unroll
for (int s = 0; s < STAGES - 1; s++) issue(s, s);
float acc[NT][4];
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[t][i] = 0.f;
const int ntiles = (M + 7) >> 3;
for (int c = 0; c < chk; c++) {
cp_wait<STAGES - 2>();
bar_sync(1 + kp, WR * 32);
issue(c + STAGES - 1, (c + STAGES - 1) % STAGES);
const int slot = c % STAGES;
const unsigned char* xs = x_rd + slot * XSLOT;
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint4 a = *reinterpret_cast<const uint4*>(w_rd + slot * 8 * WSLOT + j * 512);
#pragma unroll
for (int t = 0; t < NT; t++) {
if (t < ntiles) {
const uint2 b = *reinterpret_cast<const uint2*>(xs + (t * 8 * XROW + 4 * j) * 2);
mma16816(acc[t], a, b.x, b.y);
}
}
}
}
cp_wait<0>();
if constexpr (WK > 1) {
if (kp > 0) {
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) red[wr][kp - 1][t][lane][i] = acc[t][i];
}
__syncthreads();
if (kp == 0) {
#pragma unroll
for (int p = 0; p < WK - 1; p++)
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[t][i] += red[wr][p][t][lane][i];
}
}
if (kp == 0 && tt_sums) {
if constexpr (NT >= 2) {
#pragma unroll
for (int t = 0; t < NT / 2; t++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int m = t * 8 + 2 * q + e;
const float2 c = tt_coef(tt_sums, tt_cnt, tt_grid, m);
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
const int i = 2 * hh + e;
int n = rg * 16 + g + 8 * hh;
int part = ks;
if (n >= fold) { n -= fold; part += KS; }
out[part * pstride + (size_t)m * ncols + n] = c.y * (acc[t][i] + c.x * acc[t + NT / 2][i]);
}
}
}
} else if (kp == 0) {
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) {
int n = rg * 16 + g + 8 * (i >> 1);
const int m = t * 8 + 2 * q + (i & 1);
int part = ks;
if (n >= fold) { n -= fold; part += KS; }
if (m < M) {
if (pstride) out[part * pstride + (size_t)m * ncols + n] = acc[t][i];
else atomicAdd(out + (size_t)m * ncols + n, acc[t][i]);
}
}
}
__syncthreads();
}
KT_END(0);
}

#define DENSE_STAGES 4
template <int NT>
void launch(const uint4* W, const __nv_bfloat16* x, float* out, int M, int N, int K, int KS, int fold, int ncols,
size_t pstride, cudaStream_t stream, const float* tt_sums = nullptr, const unsigned* tt_cnt = nullptr,
int tt_grid = 0) {
constexpr int STAGES = DENSE_STAGES, WK = 4 / NT, TG = 8 * NT;
const int smem = STAGES * (8 * 4 * 32 * 16 + WK * TG * 72 * 2) + 4 * (2 * NT) * (WK > 1 ? WK - 1 : 1) * NT * 32 * 4;
const char* rt1 = getenv("OKC_RT1");
auto k = (!rt1 || atoi(rt1)) && M > 8 && fold == 256 && pstride ? dense_kernel<NT, STAGES, true> : dense_kernel<NT, STAGES>;
static int grid = 0;
if (grid == 0) {
cudaFuncSetAttribute(dense_kernel<NT, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(dense_kernel<NT, STAGES, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
int dev, sms, occ;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, 256, smem);
grid = sms * occ;
}
const int items = N / (16 * 2 * NT) * KS;
launch_pdl(k, dim3(items < grid ? items : grid), dim3(256), smem, stream, 1, W, x, out, M, N, ncols, K, KS, fold, pstride,
tt_sums, tt_cnt, tt_grid);
}

void dense(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t N, int64_t KS, int64_t fold, bool parts) {
const int M = x.size(0), K = x.size(1), ncols = out.size(-1);
const size_t pstride = parts ? (size_t)M * ncols : 0;
auto stream = c10::cuda::getCurrentCUDAStream();
const auto* w = reinterpret_cast<const uint4*>(W.data_ptr());
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
float* o = out.data_ptr<float>();
if (M <= 8) launch<1>(w, xp, o, M, N, K, KS, fold, ncols, pstride, stream);
else if (M <= 16) launch<2>(w, xp, o, M, N, K, KS, fold, ncols, pstride, stream);
else launch<4>(w, xp, o, M, N, K, KS, fold, ncols, pstride, stream);
}
"""
okc_dense_CPP_SRC = r"""void dense(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t N, int64_t KS, int64_t fold, bool parts);""" + ktrace.CPP
okc_dense__ext = None
def okc_dense_module():
	global okc_dense__ext
	if okc_dense__ext is None:
		okc_dense__ext = load_inline(name='okc_dense_v3' + '', cpp_sources=okc_dense_CPP_SRC, cuda_sources=okc_dense_CUDA_SRC.replace('KTRACE_SRC', ktrace.SRC), functions=['dense'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', *''.split()])
	return okc_dense__ext
def okc_dense_prepare_weight(w):
	N, K = w.shape
	t = w.view(N // 16, 2, 8, K // 64, 4, 4, 2, 2)
	t = t.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()
	return t.view(torch.int32).reshape(N // 16, K // 64, 4, 32, 4)
def okc_dense_splits(N, K, M, target=300):
	nt = 1 if M <= 8 else 2 if M <= 16 else 4
	rowblocks = N // (32 * nt)
	wk = 4 // nt
	ks = 1
	while rowblocks * ks * 2 <= target and K // 64 // (ks * 2) // wk >= 2:
		ks *= 2
	return ks

# ---- dense_c.py as okc_dense_c
def okc_dense_c_compress(w):
	N, K = w.shape
	bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
	e = bits >> 7 & 255
	hist = torch.bincount(e.flatten(), minlength=256)
	e0 = max(range(0, 242), key=lambda s: int(hist[s:s + 15].sum()))
	code = (e - e0).clamp(0, 15)
	decoded = (bits & 32768 | code + e0 << 7 | bits & 127).to(torch.int16).view(torch.bfloat16)
	delta = (w.float() - decoded.float()).contiguous()
	sm = (bits >> 8 & 128 | bits & 127).to(torch.int16).view(torch.bfloat16)
	smp = okc_dense_prepare_weight(sm).view(torch.int16).reshape(N // 16, K // 64, 4, 32, 8).to(torch.int32) & 255
	cdp = okc_dense_prepare_weight(code.to(torch.int16).view(torch.bfloat16)).view(torch.int16).reshape(N // 16, K // 64, 4, 32, 8)
	cdp = cdp.to(torch.int64)
	smb = smp.to(torch.uint8).permute(0, 1, 3, 2, 4).reshape(N // 16, K // 64, 32, 32)
	words = torch.zeros(N // 16, K // 64, 4, 32, dtype=torch.int64, device=w.device)
	for r in range(4):
		words |= cdp[..., 2 * r] << 4 * r
		words |= cdp[..., 2 * r + 1] << 16 + 4 * r
	words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
	cwb = words.permute(0, 1, 3, 2).contiguous().view(torch.uint8).reshape(N // 16, K // 64, 32, 16)
	packed = torch.cat([smb, cwb], dim=-1).contiguous()
	nz = (delta != 0).nonzero()
	n_idx, k_idx = (nz[:, 0], nz[:, 1])
	key = n_idx // 16 * (K // 64) + k_idx // 64
	order = torch.argsort(key)
	key, n_idx, k_idx = (key[order], n_idx[order], k_idx[order])
	cofs = torch.zeros(N // 16 * (K // 64) + 1, dtype=torch.int32, device=w.device)
	cofs[1:] = torch.cumsum(torch.bincount(key, minlength=N // 16 * (K // 64)), 0).to(torch.int32)
	cpos = (n_idx % 16 * 64 + k_idx % 64).to(torch.int32).contiguous()
	cval = delta[n_idx, k_idx].contiguous()
	if cpos.numel() == 0:
		cpos = torch.zeros(1, dtype=torch.int32, device=w.device)
		cval = torch.zeros(1, dtype=torch.float32, device=w.device)
	return {'W': packed, 'e0': e0, 'cofs': cofs, 'cpos': cpos, 'cval': cval}

# ---- dense_t.py as okc_dense_t
okc_dense_t_CBLK = 128
def okc_dense_t_relayout(c, N, rgw):
	W = c['W'][:N // 16]
	NG, KCH = W.shape[:2]
	rb = 8 * rgw
	tiles = W.reshape(NG // rb, rb, KCH, 32 * 48).permute(0, 2, 1, 3).reshape(NG // rb, KCH, rb * 32 * 48)
	cnt = (c['cofs'][1:] - c['cofs'][:-1])[:NG * KCH].long()
	tile_of = torch.repeat_interleave(torch.arange(NG * KCH, device=W.device), cnt)
	rg, ch = (tile_of // KCH, tile_of % KCH)
	stage = rg // rb * KCH + ch
	order = torch.argsort(stage, stable=True)
	stage, rg = (stage[order], rg[order])
	pos = c['cpos'][:tile_of.numel()][order].long() | rg % rb << 10
	val = c['cval'][:tile_of.numel()][order]
	nst = NG // rb * KCH
	scount = torch.bincount(stage, minlength=nst)
	assert int(scount.max()) <= okc_dense_t_CBLK // 8 - 1, 'too many corrections in a stage'
	first = torch.cumsum(scount, 0) - scount
	slot = torch.arange(stage.numel(), device=W.device) - first[stage] + 1
	blk = torch.zeros(nst, okc_dense_t_CBLK // 8, 2, dtype=torch.int32, device=W.device)
	key = torch.unique(stage * rb + rg % rb)
	mask = torch.zeros(nst, dtype=torch.int64, device=W.device)
	mask.index_add_(0, key // rb, torch.ones_like(key) << key % rb)
	blk[:, 0, 0] = (scount | mask << 8).int()
	blk[:, 0, 1] = c['e0'] << 7 | c['e0'] << 23
	blk[stage, slot, 0] = pos.int()
	blk[stage, slot, 1] = val.view(torch.int32)
	blk = blk.view(torch.uint8).view(NG // rb, KCH, okc_dense_t_CBLK)
	return torch.cat([tiles, blk], dim=-1).contiguous()
def okc_dense_t_splits(N, K, rgw, slots=264):
	rowblocks = N // (16 * 8 * rgw)
	return max(1, min(K // 64, slots // rowblocks))

# ---- dense_x.py as okc_dense_x
okc_dense_x_CUDA_SRC_T = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <map>
#include <tuple>
#include <algorithm>

#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
static bool g_nopdl = false;
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = block;
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = g_nopdl ? 0 : 1;
cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}
""" + _H16 + r"""
""" + _H13 + r"""
""" + _H9 + r"""
""" + _H12 + r"""
""" + _H10 + r"""
""" + _H17 + r"""
#define DX_E0 4
#define DX_E0X 1
#define DX_E0_SKIP 2
__device__ __forceinline__ void bulk_g2s_w(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar) {
uint64_t pol;
asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_x(uint32_t dst, const CUtensorMap* map, int col, uint32_t mbar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(dst), "l"(map), "r"(col), "r"(0), "r"(mbar) : "memory");
}
__device__ __noinline__ void dx_e0(const uint8_t* L, int rowblocks, int KCH, int KS, int ne, uint32_t sb, uint32_t fu0,
uint32_t slotb, uint32_t xst, uint32_t wst, const CUtensorMap* xm) {
const int rb = (int)blockIdx.x % rowblocks, ks = (int)blockIdx.x / rowblocks;
const int c0 = ks * KCH / KS;
ne = min(ne, (ks + 1) * KCH / KS - c0);
for (int p = 0; p < ne; p++) {
mbar_expect(fu0 + 8 * p, wst + xst);
bulk_g2s_w(sb + p * slotb + xst, L + ((size_t)rb * KCH + c0 + p) * wst, wst, fu0 + 8 * p);
}
if (xm) {
PDL_WAIT();
for (int p = 0; p < ne; p++) tma_x(sb + p * slotb, xm, (c0 + p) * 64, fu0 + 8 * p);
}
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int R>
__device__ __forceinline__ uint32_t decode(uint32_t sm_lo, uint32_t sm_hi, uint32_t code, uint32_t e0x2) {
const uint32_t src = R < 2 ? sm_lo : sm_hi;
const uint32_t rep = __byte_perm(src, 0u, (R & 1) ? 0x3322u : 0x1100u);
const uint32_t c = R == 0 ? code << 7 : R == 1 ? code << 3 : R == 2 ? code >> 1 : code >> 5;
return (rep & 0x807F807Fu) + (c & 0x07800780u) + e0x2;
}
#define DX_LEAN 0
KTRACE_SRC
#define DXC(k) do {} while (0)
#define DXR(k) do {} while (0)
#define DX_SYN -1
#define DX_ACC2 0
constexpr int TILE = DX_SYN >= 0 ? 32 * 44 : 32 * 48;
constexpr int CBLK = 128;
#define DX_BULKOUT 0
#define DX_RFP 1
#define RFXT(k) do {} while (0)
#define DX_MINB4 3
__device__ __forceinline__ uint64_t dx_desc_sw128(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void dx_wg_rs(float* d, const uint32_t* a, uint64_t desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"{%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
__device__ __forceinline__ void dx_fence_acc(float* d) {
#pragma unroll
for (int i = 0; i < 16; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}

struct DxSeg2 {
const uint8_t* L;
float* out;
int rowblocks, KS, ncols;
size_t pstride;
int* sig;
int ga;
};

struct DxRoute {
const float* bias;
int* ids;
float* weights;
float mult, eps;
int P, disc;
};

struct DxRF {
const float* w;
const float* x;
unsigned long long* part;
const unsigned* epoch;
int T;
__nv_bfloat16* X;
const float* w2p;
float* ssp;
int* tick;
int RP, wk;
};

#define DX_RF_STR1(x) #x

#ifndef DX_RF_ASYNC
#define DX_RF_ASYNC 0
#endif
#define DX_RF_NATIVE 1
__device__ __forceinline__ void rf_hmma(float* d,const uint32_t* a,const uint32_t* b){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
template<int N>
__device__ __forceinline__ void rf_expand(float2 x,uint32_t* v){
#pragma unroll
for(int i=0;i<N;i++){
__nv_bfloat162 h=__floats2bfloat162_rn(x.x,x.y);v[i]=*reinterpret_cast<uint32_t*>(&h);
x.x-=__bfloat162float(h.x);x.y-=__bfloat162float(h.y);
}
}
__device__ __forceinline__ int rf_native_index(int row,int col){
return (col>>3)*128+row*8+(col&7);
}
__device__ __noinline__ void rf_native(float* w,const float* x,int warp,int lane,unsigned long long* dst,unsigned ep){
constexpr int N=2, PITCH=10;
const int g=lane>>2,q=lane&3;
float d[4]={};
#pragma unroll
for(int tile=0;tile<4;tile++){
const int k=warp*64+tile*16+2*q;
uint32_t a[N][4],b[N][2];
#pragma unroll
for(int i=0;i<4;i++){
uint32_t v[N];rf_expand<N>(*reinterpret_cast<const float2*>(w+rf_native_index(g+8*(i&1),k+8*(i>>1))),v);
#pragma unroll
for(int n=0;n<N;n++)a[n][i]=v[n];
}
#pragma unroll
for(int i=0;i<2;i++){
uint32_t v[N];rf_expand<N>(*reinterpret_cast<const float2*>(x+g*512+k+8*i),v);
#pragma unroll
for(int n=0;n<N;n++)b[n][i]=v[n];
}
#pragma unroll
for(int n=0;n<N;n++)
#pragma unroll
for(int m=0;m<N;m++)rf_hmma(d,a[n],b[m]);
}
asm volatile("barrier.sync 13,256;" ::: "memory");
#pragma unroll
for(int r=0;r<2;r++)
#pragma unroll
for(int t=0;t<2;t++)w[warp*(16*PITCH)+(g+8*r)*PITCH+2*q+t]=d[2*r+t];
asm volatile("barrier.sync 13,256;" ::: "memory");
if(lane<16){
float acc[8];
#pragma unroll
for(int j=0;j<8;j++)acc[j]=w[j*(16*PITCH)+lane*PITCH+warp];
#pragma unroll
for(int step=4;step;step>>=1)
#pragma unroll
for(int j=0;j<step;j++)acc[j]+=acc[j+step];
const unsigned long long word=((unsigned long long)ep<<32)|__float_as_uint(acc[0]);
asm volatile("st.relaxed.gpu.global.u64 [%0],%1;"::"l"(dst+warp*256+lane),"l"(word):"memory");
}
}

template<int WARPS>
__device__ __noinline__ void rf_native_parallel(float* w,const float* x,int warp,int lane,
unsigned long long* dst,unsigned ep){
static_assert(WARPS==2 || WARPS==4 || WARPS==8);
const int g=lane>>2,q=lane&3;
float d[4]={};
#pragma unroll 1
for(int tile=0;tile<32/WARPS;tile++){
const int k=warp*(512/WARPS)+tile*16+2*q;
uint32_t a[2][4],b[2][2];
#pragma unroll
for(int i=0;i<4;i++){
uint32_t v[2];rf_expand<2>(*reinterpret_cast<const float2*>(w+rf_native_index(g+8*(i&1),k+8*(i>>1))),v);
#pragma unroll
for(int j=0;j<2;j++)a[j][i]=v[j];
}
#pragma unroll
for(int i=0;i<2;i++){
const int ix=g*512+k+8*i;
uint32_t v[2];rf_expand<2>(*reinterpret_cast<const float2*>(x+ix),v);
#pragma unroll
for(int j=0;j<2;j++)b[j][i]=v[j];
}
#pragma unroll
for(int n=0;n<2;n++)
#pragma unroll
for(int m=0;m<2;m++)rf_hmma(d,a[n],b[m]);
}
asm volatile("barrier.sync 13,%0;"::"n"(WARPS*32):"memory");
#pragma unroll
for(int r=0;r<2;r++)
#pragma unroll
for(int t=0;t<2;t++)w[warp*160+(g+8*r)*10+2*q+t]=d[2*r+t];
asm volatile("barrier.sync 13,%0;"::"n"(WARPS*32):"memory");
#pragma unroll
for(int i=warp*32+lane;i<128;i+=WARPS*32){
const int token=i>>4,expert=i&15;float acc[WARPS];
#pragma unroll
for(int j=0;j<WARPS;j++)acc[j]=w[j*160+expert*10+token];
#pragma unroll
for(int step=WARPS/2;step;step>>=1)
#pragma unroll
for(int j=0;j<step;j++)acc[j]+=acc[j+step];
const unsigned long long word=((unsigned long long)ep<<32)|__float_as_uint(acc[0]);
asm volatile("st.relaxed.gpu.global.u64 [%0],%1;"::"l"(dst+token*256+expert),"l"(word):"memory");
}
}

int64_t rf_native_layout(){return DX_RF_NATIVE?8:0;}

__device__ __forceinline__ void rf_math(const float4* w4, const float4* x4, int T, int warp, int lane,
unsigned long long* dst, unsigned ep) {
if(T==8){
rf_native(const_cast<float*>(reinterpret_cast<const float*>(w4)),
reinterpret_cast<const float*>(x4),warp,lane,dst,ep);
return;
}
float acc[2][8];
#pragma unroll
for (int r = 0; r < 2; r++)
#pragma unroll
for (int t = 0; t < 8; t++) acc[r][t] = 0.f;
#pragma unroll
for (int p = 0; p < 4; p++) {
const float4 w0 = w4[(2 * warp) * 128 + p * 32 + lane], w1 = w4[(2 * warp + 1) * 128 + p * 32 + lane];
#pragma unroll
for (int t = 0; t < 8; t++) {
if (t < T) {
const float4 xv = x4[t * 128 + p * 32 + lane];
acc[0][t] += w0.x * xv.x + w0.y * xv.y + w0.z * xv.z + w0.w * xv.w;
acc[1][t] += w1.x * xv.x + w1.y * xv.y + w1.z * xv.z + w1.w * xv.w;
}
}
}
float mine = 0.f;
#pragma unroll
for (int r = 0; r < 2; r++)
#pragma unroll
for (int t = 0; t < 8; t++) {
float v = acc[r][t];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 2 * t + r) mine = v;
}
if (lane < 2 * T) {
const unsigned long long word = ((unsigned long long)ep << 32) | __float_as_uint(mine);
asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(dst + (size_t)(lane >> 1) * 256 + 2 * warp + (lane & 1)),
"l"(word) : "memory");
}
}

template <int NT, int S, int RGW, int FMT, bool RT = false, int SKM = 0, bool RF = false>
__global__ void __launch_bounds__(288+(RF?DX_RF_ASYNC*32:0), RF&&DX_RF_ASYNC?2:(NT==4?DX_MINB4:3)) dx_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ L,
float* __restrict__ out, int M, int N, int ncols, int K, int KS,
size_t pstride, int D, int PREW, int slot_id, float scale,
int fold, const float* __restrict__ rbscale, const DxSeg2 seg2,
int nbig, const DxRoute rt, const DxRF rf) {
static_assert(!RF || (NT == 1 && SKM == 0 && !RT && !DX_LEAN), "the router piece: up to 8 tokens, items");
static_assert(FMT == 0 || RGW == 1, "format B stages hold 8 tiles");
static_assert(!DX_BULKOUT || RGW == 1, "bulk outputs: one row group a warp");
constexpr int WST = 8 * RGW * TILE + CBLK;
constexpr int XST = 8 * NT * 128;
constexpr int SLOTB = (XST + WST + 1023) / 1024 * 1024;
extern __shared__ __align__(1024) unsigned char smem_raw[];
__shared__ __align__(8) uint64_t s_bar[2 * S + 1 + RF];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int KCH = K / 64;
const int rowblocks = N / (128 * RGW);
const int itemsb = nbig * (KS + 1), items0 = itemsb + (rowblocks - nbig) * KS, items = items0 + seg2.rowblocks * seg2.KS;
auto slice = [&](int item, const uint8_t*& Li, int& rb, int& ks, int& kso) {
if (item < itemsb) {
Li = L; rb = item % nbig; ks = item / nbig; kso = KS + 1;
} else if (item < items0) {
const int j = item - itemsb;
Li = L; rb = nbig + j % (rowblocks - nbig); ks = j / (rowblocks - nbig); kso = KS;
} else {
const int j = item - items0;
Li = seg2.L; rb = j % seg2.rowblocks; ks = j / seg2.rowblocks; kso = seg2.KS;
}
};
constexpr bool skm = SKM >= 1;
const int TOT = rowblocks * KCH;
constexpr bool prm = SKM == 2;
const int G = gridDim.x, GA = prm ? (seg2.ga > 0 ? seg2.ga : G) : 1;
const int TA = prm ? seg2.rowblocks * KCH : 0;
auto astart = [&](int j) { return (int)((long long)min(j, GA) * TA / GA); };
auto bstart = [&](int j) { return prm ? (int)((long long)j * (TA + TOT) / G) - astart(j) : (int)((long long)j * TOT / G); };
const int a_lo = astart(blockIdx.x), a_hi = astart(blockIdx.x + 1);
const int s_lo = skm ? bstart(blockIdx.x) : 0;
const int s_hi = skm ? bstart(blockIdx.x + 1) : 0;
const int nA = a_hi > a_lo ? (a_hi - 1) / KCH - a_lo / KCH + 1 : 0;
auto piece = [&](int i, const uint8_t*& Li, int& rb, int& c_lo, int& c_hi, int& part, bool& first) -> bool {
if (i < nA) {
const int g0 = (a_lo / KCH + i) * KCH;
rb = g0 / KCH;
c_lo = max(a_lo, g0) - g0;
c_hi = min(a_hi, g0 + KCH) - g0;
part = 0;
Li = seg2.L;
first = false;
return true;
}
i -= nA;
if (skm) {
const int g0 = (s_lo / KCH + i) * KCH;
if (g0 >= s_hi) return false;
rb = g0 / KCH;
c_lo = max(s_lo, g0) - g0;
c_hi = min(s_hi, g0 + KCH) - g0;
int lo = (int)(((long long)(g0 + 1) * G + TOT - 1) / TOT) - 1;
if (prm) {
int hi = G - 1;
lo = 0;
while (lo < hi) {
const int mid = (lo + hi + 1) >> 1;
if (bstart(mid) <= g0) lo = mid; else hi = mid - 1;
}
}
part = (int)blockIdx.x - lo;
Li = L;
first = true;
return true;
}
const int item = blockIdx.x + i * gridDim.x;
if (item >= items) return false;
int ks, kso;
slice(item, Li, rb, ks, kso);
c_lo = ks * KCH / kso;
c_hi = (ks + 1) * KCH / kso;
part = ks;
first = item < items0;
return true;
};
const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
const uint32_t sb = (sraw + 1023) & ~1023u;
unsigned char* sbase = smem_raw + (sb - sraw);
const uint32_t fu0 = static_cast<uint32_t>(__cvta_generic_to_shared(s_bar)), em0 = fu0 + 8 * S;
if (tid == 256) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
if (tid == 0) {
for (int s = 0; s < S; s++) {
mbar_init(fu0 + 8 * s, 1);
mbar_init(em0 + 8 * s, 8);
}
mbar_init(fu0 + 16 * S, 8);
if (RF) mbar_init(fu0 + 16 * S + 8, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
if constexpr (SKM == 0 && !RF && !RT && NT >= 2) {
if ((int)blockIdx.x < items && slot_id != DX_E0_SKIP && nbig == 0 && seg2.rowblocks == 0)
dx_e0(L, rowblocks, KCH, KS, min(PREW, DX_E0), sb, fu0, SLOTB, XST, WST, DX_E0X && slot_id == 0 ? &xmap : nullptr);
}
}
PDL_TRIGGER();
KT_START();
DXC(0);
__syncthreads();
#if DX_RF_ASYNC
if constexpr(RF){
if(warp>=9){
if(rf.T==8){
const unsigned ep=*reinterpret_cast<const volatile unsigned*>(rf.epoch);
PDL_WAIT();
mbar_wait(fu0+16*S+8,0);
rf_native_parallel<DX_RF_ASYNC>(
reinterpret_cast<float*>(sbase+S*SLOTB),reinterpret_cast<const float*>(sbase+S*SLOTB+32768),
warp-9,lane,rf.part+(size_t)(blockIdx.x&15)*rf.T*256+(blockIdx.x>>4)*16,ep);
}
return;
}
}
#endif
if (warp == 8) {
if (prm && lane == 1) {
if (nA > 0) mbar_wait(fu0 + 16 * S, 0);
DXR(1);
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(seg2.sig) : "memory");
DXR(2);
return;
}
if (lane != 0) return;
int c_first;
{
const uint8_t* Lf;
int rbf, chf, cl, pf;
bool ff;
piece(0, Lf, rbf, cl, chf, pf, ff);
c_first = cl;
}
int n = 0, x0 = 0;
bool waited = false;
const uint32_t rfb = fu0 + 16 * S + 8, rfs = sb + S * SLOTB;
auto rf_post = [&]() {
if constexpr (RF) {
const int kr = blockIdx.x & 15;
for (int t = 0; t < rf.T; t++) bulk_g2s(rfs + 32768 + t * 2048, rf.x + (size_t)t * 8192 + kr * 512, 2048, rfb);
}
};
if constexpr (RF) {
mbar_expect(rfb, 32768 + rf.T * 2048);
bulk_g2s_w(rfs, rf.w + (size_t)blockIdx.x * 8192, 32768, rfb);
}
auto issue_x = [&](int sl, int c) {
tma_x(sb + sl * SLOTB, &xmap, c * 64, fu0 + 8 * sl);
};
for (int it = SKM ? 0 : (int)blockIdx.x;; it += SKM ? 1 : (int)gridDim.x) {
const uint8_t* Li;
int rb, c_lo, c_hi;
if constexpr (SKM > 0) {
int part;
bool first;
if (!piece(it, Li, rb, c_lo, c_hi, part, first)) break;
} else {
if (it >= items) break;
int ks, kso;
slice(it, Li, rb, ks, kso);
c_lo = ks * KCH / kso;
c_hi = (ks + 1) * KCH / kso;
}
int c_e = c_lo;
if constexpr (SKM == 0 && !RF && !RT && NT >= 2) {
if (it == (int)blockIdx.x && slot_id != DX_E0_SKIP && nbig == 0 && seg2.rowblocks == 0) {
c_e += min(min(PREW, DX_E0), c_hi - c_lo);
n += c_e - c_lo;
if (DX_E0X && slot_id == 0) x0 = c_e - c_lo;
}
}
for (int c = c_e; c < c_hi; c++, n++) {
const int slot = n % S;
if (!waited && n >= PREW) {
PDL_WAIT();
rf_post();
waited = true;
for (int p = x0; p < n; p++) issue_x(p, !skm ? c_first + p : p < a_hi - a_lo ? (a_lo + p) % KCH : (s_lo + p - (a_hi - a_lo)) % KCH);
}
if (n >= S) mbar_wait(em0 + 8 * slot, ((n / S) - 1) & 1);
if (waited && n >= D) mbar_wait(fu0 + 8 * ((n - D) % S), ((n - D) / S) & 1);
mbar_expect(fu0 + 8 * slot, WST + XST);
bulk_g2s_w(sb + slot * SLOTB + XST, Li + ((size_t)rb * KCH + c) * WST, WST, fu0 + 8 * slot);
if (waited) issue_x(slot, c);
}
}
if (!waited) {
PDL_WAIT();
rf_post();
for (int p = x0; p < n; p++) issue_x(p, !skm ? c_first + p : p < a_hi - a_lo ? (a_lo + p) % KCH : (s_lo + p - (a_hi - a_lo)) % KCH);
}
return;
}
int xo[NT][2];
#pragma unroll
for (int t = 0; t < NT; t++) {
const int r = t * 8 + g;
xo[t][0] = r * 128 + (((2 * q) ^ (r & 7)) << 4);
xo[t][1] = r * 128 + (((2 * q + 1) ^ (r & 7)) << 4);
}
unsigned rf_ep = 0;
if constexpr (RF) rf_ep = *reinterpret_cast<const volatile unsigned*>(rf.epoch);
PDL_WAIT();
KT_WAITED(slot_id);
DXC(1);
if constexpr (RF) {
if(!DX_RF_ASYNC || rf.T!=8){
mbar_wait(fu0 + 16 * S + 8, 0);
DXC(4);
rf_math(reinterpret_cast<const float4*>(sbase + S * SLOTB), reinterpret_cast<const float4*>(sbase + S * SLOTB + 32768),
rf.T, warp, lane, rf.part + (size_t)(blockIdx.x & 15) * rf.T * 256 + (blockIdx.x >> 4) * 16, rf_ep);
}
}
int n = 0;
for (int it = SKM ? 0 : (int)blockIdx.x;; it += SKM ? 1 : (int)gridDim.x) {
const uint8_t* Li;
int rb, c_lo, c_hi, ks;
bool first;
if constexpr (SKM > 0) {
if (!piece(it, Li, rb, c_lo, c_hi, ks, first)) break;
} else {
if (it >= items) break;
int kso;
slice(it, Li, rb, ks, kso);
c_lo = ks * KCH / kso;
c_hi = (ks + 1) * KCH / kso;
first = it < items0;
}
const int pi = it;
const int chk = c_hi - c_lo;
const bool apiece = prm && !first;
const float isc = (first || apiece) && rbscale && (apiece || !prm) ? __ldg(rbscale + rb) : apiece ? 1.f : scale;
const bool folded = apiece ? rb * 128 * RGW >= seg2.KS : first && rb * 128 * RGW >= fold;
const int orow0 = folded ? rb * 128 * RGW - (apiece ? seg2.KS : fold) : rb * 128 * RGW;
const bool redm = (skm && nbig == 0) || apiece;
float* const obase = apiece ? seg2.out : skm && nbig == 0 ? out
: first ? out + (size_t)(folded ? ks + KS : ks) * pstride : seg2.out + (size_t)ks * seg2.pstride;
const int oncols = first ? ncols : seg2.ncols;
float acc[RGW][NT][4];
#pragma unroll
for (int r = 0; r < RGW; r++)
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[r][t][i] = 0.f;
if constexpr (FMT == 1 && RGW == 1 && NT == 4 && SKM == 0 && !RT && !RF && !DX_ACC2 && DX_SYN < 0 && !DX_BULKOUT) {
for (int c = 0; c < chk; c++, n++) {
const int slot = n % S, ph = (n / S) & 1;
mbar_wait(fu0 + 8 * slot, ph);
const uint32_t sl = sb + (uint32_t)slot * SLOTB;
const unsigned char* wp = sbase + slot * SLOTB + XST + warp * TILE + lane * 48;
const uint4 sm0 = *reinterpret_cast<const uint4*>(wp), sm1 = *reinterpret_cast<const uint4*>(wp + 16);
const uint4 cw = *reinterpret_cast<const uint4*>(wp + 32);
uint32_t af[4][4];
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint32_t lo = j == 0 ? sm0.x : j == 1 ? sm0.z : j == 2 ? sm1.x : sm1.z;
const uint32_t hi = j == 0 ? sm0.y : j == 1 ? sm0.w : j == 2 ? sm1.y : sm1.w;
const uint32_t code = j == 0 ? cw.x : j == 1 ? cw.y : j == 2 ? cw.z : cw.w;
const uint32_t ha = (code & 0x87878787u) | 0x38383838u;
const uint32_t hb = (__funnelshift_r(code, code, 4) & 0x87878787u) | 0x38383838u;
af[j][0] = __byte_perm(lo, ha, 0x5140u);
af[j][1] = __byte_perm(lo, ha, 0x7362u);
af[j][2] = __byte_perm(hi, hb, 0x5140u);
af[j][3] = __byte_perm(hi, hb, 0x7362u);
}
{
const uint32_t cba = sl + XST + 8 * TILE;
uint32_t h0, h1;
asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(h0), "=r"(h1) : "r"(cba));
if ((h0 >> (8 + warp)) & 1) {
const int e_lo = 1 + ((h1 >> (4 * warp)) & 15);
const int e_hi = 1 + (warp == 7 ? (h0 & 0xFF) : ((h1 >> (4 * warp + 4)) & 15));
for (int e = e_lo; e < e_hi; e++) {
uint32_t pw, vw;
asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(pw), "=r"(vw) : "r"(cba + 8 * e));
const uint32_t row = (pw >> 6) & 15, col = pw & 63;
const bool mine = lane == (int)(4 * (row & 7) + ((col & 7) >> 1));
const int jj = (int)(col >> 4), rr = (int)(2 * ((col >> 3) & 1) + (row >> 3));
const uint32_t sel = (col & 1) ? 0x5410u : 0x3254u;
#pragma unroll
for (int j = 0; j < 4; j++)
#pragma unroll
for (int k = 0; k < 4; k++) {
const uint32_t pv = __byte_perm(af[j][k], vw, sel);
af[j][k] = (mine && jj == j && rr == k) ? pv : af[j][k];
}
}
}
}
const uint64_t bd = dx_desc_sw128(sl);
float* d = &acc[0][0][0];
dx_fence_acc(d);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for (int j = 0; j < 4; j++) dx_wg_rs(d, af[j], bd + 2 * j);
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
dx_fence_acc(d);
__syncwarp();
if (lane == 0) mbar_arrive(em0 + 8 * slot);
}
} else
for (int c = 0; c < chk; c++, n++) {
const int slot = n % S, ph = (n / S) & 1;
mbar_wait(fu0 + 8 * slot, ph);
const unsigned char* xs = sbase + slot * SLOTB;
const unsigned char* ws = xs + XST;
const int* cb = reinterpret_cast<const int*>(ws + 8 * RGW * TILE);
const uint32_t h0 = static_cast<uint32_t>(cb[0]), h1 = static_cast<uint32_t>(cb[1]);
uint4 xc[NT][2];
#pragma unroll
for (int t = 0; t < NT; t++) {
xc[t][0] = *reinterpret_cast<const uint4*>(xs + xo[t][0]);
if (NT < 4) xc[t][1] = *reinterpret_cast<const uint4*>(xs + xo[t][1]);
}
#pragma unroll
for (int r = 0; r < RGW; r++) {
const int tile = warp * RGW + r;
const unsigned char* wp = ws + tile * TILE + lane * 48;
const uint4 sm0 = *reinterpret_cast<const uint4*>(wp), sm1 = *reinterpret_cast<const uint4*>(wp + 16);
const uint4 cw = *reinterpret_cast<const uint4*>(wp + 32);
#pragma unroll
for (int j = 0; j < 4; j++) {
if (NT == 4 && j == 2) {
#pragma unroll
for (int t = 0; t < NT; t++) xc[t][1] = *reinterpret_cast<const uint4*>(xs + xo[t][1]);
}
const uint32_t lo = j == 0 ? sm0.x : j == 1 ? sm0.z : j == 2 ? sm1.x : sm1.z;
const uint32_t hi = j == 0 ? sm0.y : j == 1 ? sm0.w : j == 2 ? sm1.y : sm1.w;
const uint32_t code = j == 0 ? cw.x : j == 1 ? cw.y : j == 2 ? cw.z : cw.w;
uint32_t a0, a1, a2, a3;
if constexpr (FMT == 1) {
const uint32_t ha = (code & 0x87878787u) | 0x38383838u;
const uint32_t hb = (__funnelshift_r(code, code, 4) & 0x87878787u) | 0x38383838u;
a0 = __byte_perm(lo, ha, 0x5140u);
a1 = __byte_perm(lo, ha, 0x7362u);
a2 = __byte_perm(hi, hb, 0x5140u);
a3 = __byte_perm(hi, hb, 0x7362u);
} else {
a0 = decode<0>(lo, hi, code, h1);
a1 = decode<1>(lo, hi, code, h1);
a2 = decode<2>(lo, hi, code, h1);
a3 = decode<3>(lo, hi, code, h1);
}
#pragma unroll
for (int t = 0; t < NT; t++) {
const uint4& xv = xc[t][j >> 1];
mma16816(acc[r][t], a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
}
}
if ((h0 >> (8 + tile)) & 1) {
const int e_lo = FMT == 1 ? 1 + ((h1 >> (4 * tile)) & 15) : 1;
const int e_hi = FMT == 1 ? 1 + (tile == 7 ? (h0 & 0xFF) : ((h1 >> (4 * tile + 4)) & 15)) : 1 + (h0 & 0xFF);
for (int e = e_lo; e < e_hi; e++) {
const int p = cb[2 * e];
const float dv = __int_as_float(cb[2 * e + 1]);
const int row = (p >> 6) & 15, col = p & 63;
if ((FMT == 1 || (p >> 10) == tile) && (row & 7) == g) {
const bool upper = row >= 8;
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const int m = t * 8 + 2 * q + e2;
const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(
xs + m * 128 + ((((col >> 3) ^ (m & 7))) << 4)) + (col & 7);
const float v = dv * __bfloat162float(*xp);
if (upper) acc[r][t][2 + e2] += v;
else acc[r][t][e2] += v;
}
}
}
}
}
__syncwarp();
if (lane == 0) mbar_arrive(em0 + 8 * slot);
}
if (!RF) DXC(4);
if (redm && RGW == 1) {
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
const float v0 = acc[0][t][2 * hh] * isc, v1 = acc[0][t][2 * hh + 1] * isc;
const int b = g & 3;
float o[4];
#pragma unroll
for (int k = 0; k < 4; k++) {
const int src = ((g & ~3) + k) * 4 + q;
const float a0 = __shfl_sync(0xffffffffu, v0, src), a1 = __shfl_sync(0xffffffffu, v1, src);
o[k] = (b & 1) ? a1 : a0;
}
const int m = t * 8 + 2 * q + (b & 1);
const int nn = orow0 + warp * 16 + 8 * hh + (g & ~3);
if (b < 2 && m < M)
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(obase + (size_t)m * oncols + nn),
"f"(o[0]), "f"(o[1]), "f"(o[2]), "f"(o[3]) : "memory");
}
} else
#pragma unroll
for (int r = 0; r < RGW; r++) {
const int rg = warp * RGW + r;
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int nn = orow0 + rg * 16 + g + 8 * (i >> 1);
const int m = t * 8 + 2 * q + (i & 1);
if (m < M) {
const float v = FMT == 1 ? acc[r][t][i] * isc : acc[r][t][i];
if (redm) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(obase + (size_t)m * oncols + nn), "f"(v) : "memory");
else obase[(size_t)m * oncols + nn] = v;
}
}
}
if (apiece && pi == nA - 1) {
__syncwarp();
if (lane == 0) mbar_arrive(fu0 + 16 * S);
if (tid == 0) DXR(0);
}
if (skm && !apiece && nbig > 0 && c_hi == KCH) {
for (int pz = ks + 1; pz < nbig; pz++)
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int m = t * 8 + 2 * q + (i & 1);
if (m < M) out[(size_t)pz * pstride + (size_t)m * ncols + orow0 + warp * 16 + g + 8 * (i >> 1)] = 0.f;
}
}
if (first && seg2.sig && !prm) {
named_sync(1, 256);
if (tid == 0) {
__threadfence();
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(seg2.sig) : "memory");
}
}
if constexpr (RF) {
if (rf.X || (DX_RFP && rf.ssp)) {
__shared__ int s_rfx_last;
const int t = warp, col = orow0 + 4 * lane;
const float4 w4 = t < M ? __ldg(reinterpret_cast<const float4*>(rf.w2p + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
named_sync(1, 256);
if (tid == 0) {
RFXT(0);
__threadfence();
RFXT(1);
const bool last = (atomicAdd(rf.tick + rb, 1) & 7) == 7;
if (last) __threadfence();
s_rfx_last = last;
RFXT(2);
}
named_sync(1, 256);
if (s_rfx_last) {
if (t < M) {
float4 a[8];
#pragma unroll
for (int k = 0; k < 8; k++) a[k] = __ldcg(reinterpret_cast<const float4*>(out + (size_t)k * pstride + (size_t)t * ncols + col));
float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int k = 0; k < 8; k++) {
v[0] += a[k].x;
v[1] += a[k].y;
v[2] += a[k].z;
v[3] += a[k].w;
}
if (tid == 0) RFXT(3);
if (!rf.X) {
*reinterpret_cast<float4*>(rf.ssp + (size_t)t * 4096 + col) = make_float4(v[0], v[1], v[2], v[3]);
} else
{
const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0] * w4.x, v[1] * w4.y);
const __nv_bfloat162 h1 = __floats2bfloat162_rn(v[2] * w4.z, v[3] * w4.w);
const int kc = col >> 6, c = (col >> 3) & 7, chk = 64 / rf.wk;
__nv_bfloat16* dst = rf.X + (((size_t)(kc % chk) * rf.RP + t) * rf.wk + kc / chk) * 64 + ((c ^ (t & 7)) << 3) + (col & 4);
*reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
float ssq = __fmaf_rn(v[3], v[3], __fmaf_rn(v[2], v[2], __fmaf_rn(v[1], v[1], __fmul_rn(v[0], v[0]))));
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
if (lane == 0) rf.ssp[t * 32 + rb] = ssq;
}
}
if (tid == 0) RFXT(4);
}
}
}
}
if constexpr (RT) {
const int nr = items0 < M ? items0 : M;
if ((int)blockIdx.x < nr) {
int* sig = seg2.sig;
if (tid == 0) {
int cnt;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(cnt) : "l"(sig) : "memory");
if (cnt >= items0) break;
__nanosleep(64);
}
}
named_sync(1, 256);
float* s_key = reinterpret_cast<float*>(sbase);
float* s_sc = s_key + 256;
float* r_key = s_sc + 256;
int* r_idx = reinterpret_cast<int*>(r_key + 64);
int* s_sel = r_idx + 64;
const int e = tid;
const float be = __ldg(rt.bias + e);
for (int t = blockIdx.x; t < M; t += nr) {
float l[4] = {0.f, 0.f, 0.f, 0.f};
for (int p0 = 0; p0 < rt.P; p0 += 32) {
float v[32];
#pragma unroll
for (int k = 0; k < 32; k++)
v[k] = p0 + k < rt.P ? __ldcg(out + (size_t)(p0 + k) * pstride + (size_t)t * ncols + e) : 0.f;
#pragma unroll
for (int k = 0; k < 32; k++) l[k & 3] += v[k];
}
const float logit = (l[0] + l[1]) + (l[2] + l[3]);
const float score = 1.f / (1.f + expf(-logit * rt.mult));
const float key = score + be;
s_key[e] = key;
s_sc[e] = score;
named_sync(1, 256);
if (rt.disc)
for (int i = e; i < rt.P * 8; i += 256)
asm volatile("discard.global.L2 [%0], 128;" :: "l"(out + (size_t)(i >> 3) * pstride + (size_t)t * ncols + 32 * (i & 7)) : "memory");
{
const float4* wk = reinterpret_cast<const float4*>(s_key + warp * 32);
int r = 0;
#pragma unroll
for (int j = 0; j < 8; j++) {
const float4 o = wk[j];
r += ((o.x > key) | ((o.x == key) & (4 * j < lane))) + ((o.y > key) | ((o.y == key) & (4 * j + 1 < lane))) +
((o.z > key) | ((o.z == key) & (4 * j + 2 < lane))) + ((o.w > key) | ((o.w == key) & (4 * j + 3 < lane)));
}
if (r < 8) { r_key[warp * 8 + r] = key; r_idx[warp * 8 + r] = e; }
}
named_sync(1, 256);
if (e < 64) {
const float k = r_key[e];
const int i = r_idx[e];
int r = 0;
#pragma unroll
for (int j = 0; j < 16; j++) {
const float4 o = reinterpret_cast<const float4*>(r_key)[j];
const int4 oi = reinterpret_cast<const int4*>(r_idx)[j];
r += ((o.x > k) | ((o.x == k) & (oi.x < i))) + ((o.y > k) | ((o.y == k) & (oi.y < i))) +
((o.z > k) | ((o.z == k) & (oi.z < i))) + ((o.w > k) | ((o.w == k) & (oi.w < i)));
}
if (r < 8) s_sel[r] = i;
}
named_sync(1, 256);
if (warp == 0) {
float sum = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) sum += s_sc[s_sel[k]];
if (lane < 8) {
const int pick = s_sel[lane];
rt.ids[t * 8 + lane] = pick;
rt.weights[t * 8 + lane] = s_sc[pick] / (sum + rt.eps);
}
}
named_sync(1, 256);
}
if (tid == 0) {
__threadfence();
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(sig + 1) : "memory");
}
}
}
DXC(5);
KT_END(slot_id);
}

""" + _H11 + r"""

static const CUtensorMap& xmap_for(const void* x, int M, int K, int rows) {
static std::map<std::tuple<const void*, int, int, int>, CUtensorMap> cache;
auto key = std::make_tuple(x, M, K, rows);
auto it = cache.find(key);
if (it != cache.end()) return it->second;
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
cuuint64_t strides[1] = {(cuuint64_t)K * 2};
cuuint32_t box[2] = {64, (cuuint32_t)rows};
cuuint32_t es[2] = {1, 1};
CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return cache.emplace(key, m).first->second;
}

template <int NT, int S, int RGW, int FMT, bool RT = false, int SKM = 0, bool RF = false>
void launch(const __nv_bfloat16* x, const uint8_t* L, float* out, int M, int N, int K, int KS, int ncols, size_t pstride,
int D, int PREW, int per_sm, int slot_id, float scale, int fold, const float* rbscale, DxSeg2 seg2,
int nbig, cudaStream_t stream, int skgrid = 0, DxRoute rt = DxRoute{}, DxRF rf = DxRF{}) {
constexpr int WST = 8 * RGW * TILE + CBLK;
constexpr int XST = 8 * NT * 128;
constexpr int SLOTB = (XST + WST + 1023) / 1024 * 1024;
const int smem0 = S * SLOTB + 1024 + (RF ? 32768 + 8 * 2048 : 0);
const int smem = per_sm > 0 ? std::max(smem0, 233472 / (per_sm + 1) - 1024 + 16) : smem0;
auto k = dx_kernel<NT, S, RGW, FMT, RT, SKM, RF>;
static decltype(k) kc = nullptr;
static int sms = 0, occ = 0;
if (kc != k) {
kc = k;
cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
TORCH_CHECK(e == cudaSuccess, "dense_x: smem opt-in failed: ", cudaGetErrorString(e));
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, 288+(RF?DX_RF_ASYNC*32:0), smem0);
TORCH_CHECK(occ > 0, "dense_x: no CTA fits (smem ", smem0, ")");
}
int grid = sms * (per_sm > 0 && per_sm < occ ? per_sm : occ);
const CUtensorMap& xm = xmap_for(x, M, K, 8 * NT);
int items = N / (128 * RGW) * KS + nbig + seg2.rowblocks * seg2.KS;
TORCH_CHECK(PREW <= S, "dense_x: PREW > S");
if (KS == 0) {
TORCH_CHECK(skgrid > 0 && RGW == 1 && (seg2.rowblocks ? nbig > 0 && seg2.sig && fold >= N
: nbig == 0 || (fold >= N && !rbscale)), "dense_x: stream-K");
grid = items = skgrid;
if (PREW > N / 128 * (K / 64) / skgrid) PREW = N / 128 * (K / 64) / skgrid;
} else if (PREW > K / 64 / (KS + (nbig ? 1 : 0))) PREW = K / 64 / (KS + (nbig ? 1 : 0));
if (seg2.rowblocks && PREW > K / 64 / seg2.KS) PREW = K / 64 / seg2.KS;
TORCH_CHECK(!seg2.sig || items <= grid, "dense_x: a signalling launch must fit one wave");
TORCH_CHECK(!RF || (items == 256 && grid >= 256 && rf.T == M && M <= 8), "dense_xrf: 256 items in one wave, <= 8 tokens");
if (D <= 0 || D > S) D = S;
launch_pdl(k, dim3(items < grid ? items : grid), dim3(288+(RF?DX_RF_ASYNC*32:0)), smem, stream, xm, L, out, M, N, ncols, K, KS, pstride, D,
PREW, slot_id, scale, fold, rbscale, seg2, nbig, rt, rf);
}

__global__ void __launch_bounds__(256) dx_colsum_kernel(const float* __restrict__ p, int nparts, int ncols,
__nv_bfloat16* __restrict__ out, int ldo, int col0, int T,
int sigm, int* __restrict__ done) {
PDL_TRIGGER();
PDL_WAIT();
const int t = blockIdx.x;
const size_t pstride = (size_t)T * ncols;
for (int c = threadIdx.x * 4; c < ncols; c += blockDim.x * 4) {
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
for (int q = 0; q < nparts; q++) {
const float4 v = __ldcg(reinterpret_cast<const float4*>(p + q * pstride + (size_t)t * ncols + c));
a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
}
if (sigm) {
a.x = 1.f / (1.f + expf(-__bfloat162float(__float2bfloat16(a.x))));
a.y = 1.f / (1.f + expf(-__bfloat162float(__float2bfloat16(a.y))));
a.z = 1.f / (1.f + expf(-__bfloat162float(__float2bfloat16(a.z))));
a.w = 1.f / (1.f + expf(-__bfloat162float(__float2bfloat16(a.w))));
}
__nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * ldo + col0 + c);
o[0] = __floats2bfloat162_rn(a.x, a.y);
o[1] = __floats2bfloat162_rn(a.z, a.w);
}
if (done) {
__syncthreads();
if (threadIdx.x == 0) {
__threadfence();
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(done) : "memory");
}
}
}

void dx_colsum(torch::Tensor p, int64_t nparts, torch::Tensor out, int64_t col0, int64_t sigm,
c10::optional<torch::Tensor> done) {
const int T = p.size(1), ncols = p.size(2);
launch_pdl(dx_colsum_kernel, dim3(T), dim3(256), 0, c10::cuda::getCurrentCUDAStream(), (const float*)p.data_ptr<float>(),
(int)nparts, ncols, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)out.size(-1), (int)col0, T,
(int)sigm, done.has_value() ? done->data_ptr<int>() : (int*)nullptr);
}

static void dense_x_impl(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t KS, int64_t cfg,
double scale, int64_t fold, c10::optional<torch::Tensor> rbscale, DxSeg2 seg2,
DxRoute rt = DxRoute{}) {
const float* rbs = rbscale.has_value() ? rbscale->data_ptr<float>() : nullptr;
const int fo = fold > 0 ? (int)fold : (int)N;
const int M = x.size(0), K = x.size(1), ncols = out.size(-1);
TORCH_CHECK(M <= 32 && x.stride(1) == 1 && x.stride(0) == K, "dense_x: contiguous x of at most 32 rows");
const size_t pstride = (size_t)M * ncols;
auto stream = c10::cuda::getCurrentCUDAStream();
const auto* l = L.data_ptr<uint8_t>();
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
float* o = out.data_ptr<float>();
const int S = cfg & 0xFF, D = (cfg >> 8) & 0xFF, PREW = (cfg >> 16) & 0xFF, per_sm = (cfg >> 24) & 0xF;
const int slot = (cfg >> 28) & 0xF, rgw = (cfg >> 32) & 0xF, fmt = (cfg >> 36) & 0xF;
const int nbig = (cfg >> 44) & 0xFFF;
const int skg = (int)((cfg >> 56) & 0x7F) * 4;
TORCH_CHECK(KS > 0 || (out.dim() == 3 ? out.size(0) >= nbig : nbig == 0), "dense_x: stream-K partials vs out");
g_nopdl = (cfg >> 40) & 1;
const float sc = (float)scale;
if (rt.ids) {
TORCH_CHECK(fmt == 1 && S == 4 && M > 8 && nbig == 0 && seg2.sig, "dense_x2r: format B, S 4, 9-32 tokens, no nbig");
if (M <= 16) launch<2, 4, 1, 1, true>(xp, l, o, M, N, K, KS, ncols, pstride, D, PREW, per_sm, slot, sc, fo, rbs, seg2, 0, stream, 0, rt);
else launch<4, 4, 1, 1, true>(xp, l, o, M, N, K, KS, ncols, pstride, D, PREW, per_sm, slot, sc, fo, rbs, seg2, 0, stream, 0, rt);
g_nopdl = false;
return;
}
#define DX_GO(NT_, R_, F_)                                                                                            \
do {                                                                                                                \
if (S == 3) launch<NT_, 3, R_, F_>(xp, l, o, M, N, K, KS, ncols, pstride, D, PREW, per_sm, slot, sc, fo, rbs, seg2, nbig, stream, skg);      \
else if (S == 4) launch<NT_, 4, R_, F_>(xp, l, o, M, N, K, KS, ncols, pstride, D, PREW, per_sm, slot, sc, fo, rbs, seg2, nbig, stream, skg); \
else if (S == 6) launch<NT_, 6, R_, F_>(xp, l, o, M, N, K, KS, ncols, pstride, D, PREW, per_sm, slot, sc, fo, rbs, seg2, nbig, stream, skg); \
else if (S == 8 && F_ == 1) launch<NT_, 8, R_, 1>(xp, l, o, M, N, K, KS, ncols, pstride, D, PREW, per_sm, slot, sc, fo, rbs, seg2, nbig, stream, skg); \
else TORCH_CHECK(false, "dense_x: S in 3, 4, 6 (8: format B)");                                                   \
} while (0)
#define DX_SK(NT_, K_)                                                                                                \
do {                                                                                                                \
if (S == 4) launch<NT_, 4, 1, 1, false, K_>(xp, l, o, M, N, K, KS, ncols, pstride, D, PREW, per_sm, slot, sc, fo, rbs, seg2, nbig, stream, skg); \
else if (S == 6 && K_ == 1) launch<NT_, 6, 1, 1, false, 1>(xp, l, o, M, N, K, KS, ncols, pstride, D, PREW, per_sm, slot, sc, fo, rbs, seg2, nbig, stream, skg); \
else TORCH_CHECK(false, "dense_x: stream-K S in 4, 6 (router first: 4)");                                        \
} while (0)
if (fmt == 1 && KS == 0 && seg2.rowblocks) {
TORCH_CHECK(M > 8, "dense_x: the router first at 9-32 tokens");
if (M <= 16) DX_SK(2, 2); else DX_SK(4, 2);
} else if (fmt == 1 && KS == 0) {
if (M <= 8) DX_SK(1, 1); else if (M <= 16) DX_SK(2, 1); else DX_SK(4, 1);
} else if (fmt == 1) {
TORCH_CHECK(rgw == 1, "dense_x: format B needs rgw 1");
if (M <= 8) DX_GO(1, 1, 1); else if (M <= 16) DX_GO(2, 1, 1); else DX_GO(4, 1, 1);
} else {
TORCH_CHECK(rgw == 1, "dense_x: rgw 1 only");
if (M <= 8) DX_GO(1, 1, 0); else if (M <= 16) DX_GO(2, 1, 0); else DX_GO(4, 1, 0);
}
#undef DX_GO
#undef DX_SK
g_nopdl = false;
}

void dense_x(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t KS, int64_t cfg, double scale,
int64_t fold, c10::optional<torch::Tensor> rbscale) {
dense_x_impl(x, L, out, N, KS, cfg, scale, fold, rbscale, DxSeg2{nullptr, nullptr, 0, 1, 1, 0, nullptr, 0});
}

void dense_xrf(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t KS, int64_t cfg, double scale,
torch::Tensor h32, torch::Tensor wrf, torch::Tensor part, torch::Tensor epoch) {
const int M = x.size(0), K = x.size(1), ncols = out.size(-1);
TORCH_CHECK(M <= 8 && x.stride(0) == K && h32.size(0) == M && h32.size(1) == 8192 && wrf.numel() == 256 * 8192 &&
part.numel() == 16 * M * 256 && part.scalar_type() == torch::kInt64, "dense_xrf: shapes");
const int S = cfg & 0xFF, D = (cfg >> 8) & 0xFF, PREW = (cfg >> 16) & 0xFF, per_sm = (cfg >> 24) & 0xF;
const int slot = (cfg >> 28) & 0xF;
TORCH_CHECK(S == 4 && PREW >= 1 && ((cfg >> 36) & 0xF) == 1 && ((cfg >> 44) & 0xFFF) == 0,
"dense_xrf: format B, S 4, a wait inside the first item, no nbig");
g_nopdl = (cfg >> 40) & 1;
DxRF rf{wrf.data_ptr<float>(), h32.data_ptr<float>(), reinterpret_cast<unsigned long long*>(part.data_ptr<int64_t>()),
reinterpret_cast<const unsigned*>(epoch.data_ptr<int>()), M};
launch<1, 4, 1, 1, false, 0, true>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), L.data_ptr<uint8_t>(),
out.data_ptr<float>(), M, N, K, KS, ncols, (size_t)M * ncols, D, PREW, per_sm, slot,
(float)scale, (int)N, nullptr, DxSeg2{nullptr, nullptr, 0, 1, 1, 0, nullptr, 0}, 0,
c10::cuda::getCurrentCUDAStream(), 0, DxRoute{}, rf);
g_nopdl = false;
}

void dense_xrf_x(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t KS, int64_t cfg, double scale,
torch::Tensor h32, torch::Tensor wrf, torch::Tensor part, torch::Tensor epoch, torch::Tensor X,
torch::Tensor w2p, torch::Tensor ssp, torch::Tensor tick, int64_t wk) {
const int M = x.size(0), K = x.size(1), ncols = out.size(-1);
TORCH_CHECK(M <= 8 && x.stride(0) == K && h32.size(0) == M && h32.size(1) == 8192 && wrf.numel() == 256 * 8192 &&
part.numel() == 16 * M * 256 && part.scalar_type() == torch::kInt64, "dense_xrf_x: shapes");
TORCH_CHECK(KS == 8 && N == 4096 && ncols == 4096 && out.is_contiguous() && w2p.numel() == 4096 &&
ssp.numel() >= M * 32 && tick.numel() >= 32 && tick.scalar_type() == torch::kInt32 && wk > 0 && 64 % wk == 0 &&
X.scalar_type() == torch::kBFloat16 && X.size(1) >= M, "dense_xrf_x: 8 K parts of 4096 columns, X's TOK8 rows");
const int S = cfg & 0xFF, D = (cfg >> 8) & 0xFF, PREW = (cfg >> 16) & 0xFF, per_sm = (cfg >> 24) & 0xF;
const int slot = (cfg >> 28) & 0xF;
TORCH_CHECK(S == 4 && PREW >= 1 && ((cfg >> 36) & 0xF) == 1 && ((cfg >> 44) & 0xFFF) == 0,
"dense_xrf_x: format B, S 4, a wait inside the first item, no nbig");
g_nopdl = (cfg >> 40) & 1;
DxRF rf{wrf.data_ptr<float>(), h32.data_ptr<float>(), reinterpret_cast<unsigned long long*>(part.data_ptr<int64_t>()),
reinterpret_cast<const unsigned*>(epoch.data_ptr<int>()), M, reinterpret_cast<__nv_bfloat16*>(X.data_ptr()),
w2p.data_ptr<float>(), ssp.data_ptr<float>(), tick.data_ptr<int>(), (int)X.size(1), (int)wk};
launch<1, 4, 1, 1, false, 0, true>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), L.data_ptr<uint8_t>(),
out.data_ptr<float>(), M, N, K, KS, ncols, (size_t)M * ncols, D, PREW, per_sm, slot,
(float)scale, (int)N, nullptr, DxSeg2{nullptr, nullptr, 0, 1, 1, 0, nullptr, 0}, 0,
c10::cuda::getCurrentCUDAStream(), 0, DxRoute{}, rf);
g_nopdl = false;
}

void dense_xrf_p(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t KS, int64_t cfg, double scale,
torch::Tensor h32, torch::Tensor wrf, torch::Tensor part, torch::Tensor epoch, torch::Tensor p,
torch::Tensor w2p, torch::Tensor tick) {
const int M = x.size(0), K = x.size(1), ncols = out.size(-1);
TORCH_CHECK(M <= 8 && x.stride(0) == K && h32.size(0) == M && h32.size(1) == 8192 && wrf.numel() == 256 * 8192 &&
part.numel() == 16 * M * 256 && part.scalar_type() == torch::kInt64, "dense_xrf_p: shapes");
TORCH_CHECK(KS == 8 && N == 4096 && ncols == 4096 && out.is_contiguous() && w2p.numel() == 4096 && p.is_contiguous() &&
p.scalar_type() == torch::kFloat32 && p.numel() == (int64_t)M * 4096 && tick.numel() >= 32 &&
tick.scalar_type() == torch::kInt32, "dense_xrf_p: 8 K parts of 4096 columns, p [M][4096] FP32");
const int S = cfg & 0xFF, D = (cfg >> 8) & 0xFF, PREW = (cfg >> 16) & 0xFF, per_sm = (cfg >> 24) & 0xF;
const int slot = (cfg >> 28) & 0xF;
TORCH_CHECK(S == 4 && PREW >= 1 && ((cfg >> 36) & 0xF) == 1 && ((cfg >> 44) & 0xFFF) == 0,
"dense_xrf_p: format B, S 4, a wait inside the first item, no nbig");
g_nopdl = (cfg >> 40) & 1;
DxRF rf{wrf.data_ptr<float>(), h32.data_ptr<float>(), reinterpret_cast<unsigned long long*>(part.data_ptr<int64_t>()),
reinterpret_cast<const unsigned*>(epoch.data_ptr<int>()), M, nullptr, w2p.data_ptr<float>(), p.data_ptr<float>(),
tick.data_ptr<int>(), 1, 1};
launch<1, 4, 1, 1, false, 0, true>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), L.data_ptr<uint8_t>(),
out.data_ptr<float>(), M, N, K, KS, ncols, (size_t)M * ncols, D, PREW, per_sm, slot,
(float)scale, (int)N, nullptr, DxSeg2{nullptr, nullptr, 0, 1, 1, 0, nullptr, 0}, 0,
c10::cuda::getCurrentCUDAStream(), 0, DxRoute{}, rf);
g_nopdl = false;
}

void dense_xpr(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t cfg, double scale,
torch::Tensor Lr, torch::Tensor rlog, int64_t rfold, torch::Tensor rscale, torch::Tensor rdy, int64_t ga) {
const int M = x.size(0);
DxSeg2 s2{Lr.data_ptr<uint8_t>(), rlog.data_ptr<float>(), (int)(Lr.size(0)), (int)rfold, (int)rlog.size(-1),
(size_t)M * rlog.size(-1), rdy.data_ptr<int>(), (int)ga};
TORCH_CHECK(((cfg >> 44) & 0xFFF) > 0 && rscale.numel() == Lr.size(0), "dense_xpr: partials, scales");
dense_x_impl(x, L, out, N, 0, cfg, scale, 0, rscale, s2);
}

void dense_x2(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t KS, int64_t cfg, double scale,
torch::Tensor L2, torch::Tensor out2, int64_t N2, int64_t KS2, c10::optional<torch::Tensor> sig) {
const int M = x.size(0);
DxSeg2 s2{L2.data_ptr<uint8_t>(), out2.data_ptr<float>(), (int)(N2 / 128), (int)KS2, (int)out2.size(-1),
(size_t)M * out2.size(-1), sig.has_value() ? sig->data_ptr<int>() : nullptr, 0};
dense_x_impl(x, L, out, N, KS, cfg, scale, 0, c10::nullopt, s2);
}

void dense_x2r(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t KS, int64_t cfg, torch::Tensor rbscale,
torch::Tensor L2, torch::Tensor out2, int64_t N2, int64_t KS2, double scale, torch::Tensor sig,
torch::Tensor bias, double mult, double eps, torch::Tensor ids, torch::Tensor weights, int64_t disc) {
const int M = x.size(0);
TORCH_CHECK(out.size(-1) == 256 && out.size(0) >= 2 * KS, "dense_x2r: router partials [2 KS][T][256]");
DxSeg2 s2{L2.data_ptr<uint8_t>(), out2.data_ptr<float>(), (int)(N2 / 128), (int)KS2, (int)out2.size(-1),
(size_t)M * out2.size(-1), sig.data_ptr<int>()};
DxRoute rt{bias.data_ptr<float>(), ids.data_ptr<int>(), weights.data_ptr<float>(), (float)mult, (float)eps, (int)(2 * KS), (int)disc};
dense_x_impl(x, L, out, 512, KS, cfg, scale, 256, rbscale, s2, rt);
}
"""
okc_dense_x_CUDA_SRC = okc_dense_x_CUDA_SRC_T.replace('KTRACE_SRC', ktrace.SRC)
okc_dense_x_CPP_SRC = r"""int64_t rf_native_layout(); void dense_x(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t KS, int64_t cfg, double scale, int64_t fold, c10::optional<torch::Tensor> rbscale);void dense_x2(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t KS, int64_t cfg, double scale, torch::Tensor L2, torch::Tensor out2, int64_t N2, int64_t KS2, c10::optional<torch::Tensor> sig);void dense_xpr(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t cfg, double scale, torch::Tensor Lr, torch::Tensor rlog, int64_t rfold, torch::Tensor rscale, torch::Tensor rdy, int64_t ga);void dense_xrf(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t KS, int64_t cfg, double scale, torch::Tensor h32, torch::Tensor wrf, torch::Tensor part, torch::Tensor epoch);void dense_xrf_p(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t KS, int64_t cfg, double scale, torch::Tensor h32, torch::Tensor wrf, torch::Tensor part, torch::Tensor epoch, torch::Tensor p, torch::Tensor w2p, torch::Tensor tick);void dense_xrf_x(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N, int64_t KS, int64_t cfg, double scale, torch::Tensor h32, torch::Tensor wrf, torch::Tensor part, torch::Tensor epoch, torch::Tensor X, torch::Tensor w2p, torch::Tensor ssp, torch::Tensor tick, int64_t wk);void dense_x2r(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t KS, int64_t cfg, torch::Tensor rbscale, torch::Tensor L2, torch::Tensor out2, int64_t N2, int64_t KS2, double scale, torch::Tensor sig, torch::Tensor bias, double mult, double eps, torch::Tensor ids, torch::Tensor weights, int64_t disc); void dx_colsum(torch::Tensor p, int64_t nparts, torch::Tensor out, int64_t col0, int64_t sigm, c10::optional<torch::Tensor> done);""" + ktrace.CPP
okc_dense_x__ext = None
def okc_dense_x_module():
	global okc_dense_x__ext
	if okc_dense_x__ext is None:
		_nu = '0' == '1'
		okc_dense_x__ext = load_inline(name='okc_dense_x' + '', cpp_sources=okc_dense_x_CPP_SRC, cuda_sources=okc_dense_x_CUDA_SRC, functions=['rf_native_layout', 'dense_x', 'dense_x2', 'dense_xpr', 'dense_xrf', 'dense_xrf_x', 'dense_xrf_p', 'dx_colsum'], extra_cflags=['-fno-gnu-unique'] if _nu else [], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', *(['-Xcompiler=-fno-gnu-unique'] if _nu else []), *['-DDX_WG=1'], *''.split()])
	return okc_dense_x__ext
def okc_dense_x_cfg(S=4, D=2, prew=None, per_sm=0, slot=0, rgw=1, fmt=1, nopdl=0, nbig=0, skgrid=0):
	prew = S if prew is None else prew
	assert skgrid % 4 == 0 and skgrid < 512
	return S | D << 8 | prew << 16 | per_sm << 24 | slot << 28 | rgw << 32 | fmt << 36 | nopdl << 40 | nbig << 44 | skgrid // 4 << 56
okc_dense_x_splits = okc_dense_t_splits
okc_dense_x_A_EXP = 112
okc_dense_x_CBLK = 128
def okc_dense_x_compress_b(w):
	N, K = w.shape
	bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
	e = bits >> 7 & 255
	hist = torch.bincount(e.flatten(), minlength=256)
	e0 = max(range(1, 240), key=lambda s: int(hist[s:s + 16].sum()))
	c = (e - e0).clamp(0, 15)
	sgn = bits >> 15 & 1
	dec = (sgn << 15 | c + okc_dense_x_A_EXP << 7 | bits & 127).to(torch.int16).view(torch.bfloat16).float() * 2.0 ** (e0 - okc_dense_x_A_EXP)
	delta = (w.float() - dec).contiguous()
	v = sgn << 12 | c << 8 | (c & 1) << 7 | bits & 127
	fr = okc_dense_prepare_weight(v.to(torch.int16).view(torch.bfloat16)).view(torch.int16)
	fr = fr.reshape(N // 16, K // 64, 4, 32, 8).to(torch.int64) & 65535
	low, sg, ch = (fr & 255, fr >> 12 & 1, (fr >> 8 & 15) >> 1)
	l0 = low[..., 0] | low[..., 1] << 8 | low[..., 2] << 16 | low[..., 3] << 24
	l1 = low[..., 4] | low[..., 5] << 8 | low[..., 6] << 16 | low[..., 7] << 24
	hw = torch.zeros_like(l0)
	for k in range(4):
		hw |= sg[..., k] << 8 * k + 7 | ch[..., k] << 8 * k
		hw |= sg[..., 4 + k] << (8 * k + 11) % 32 | ch[..., 4 + k] << 8 * k + 4
	words = torch.stack([l0[:, :, 0], l1[:, :, 0], l0[:, :, 1], l1[:, :, 1], l0[:, :, 2], l1[:, :, 2], l0[:, :, 3], l1[:, :, 3], hw[:, :, 0], hw[:, :, 1], hw[:, :, 2], hw[:, :, 3]], dim=-1)
	words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous()
	packed = words.view(torch.uint8).reshape(N // 16, K // 64, 32, 48)
	nz = (delta != 0).nonzero()
	n_idx, k_idx = (nz[:, 0], nz[:, 1])
	vals = delta[n_idx, k_idx]
	dn = dec[n_idx, k_idx].double()
	bad = dn + vals.double() != w[n_idx, k_idx].double()
	rec = dec.double()
	rec[n_idx[~bad], k_idx[~bad]] += vals[~bad].double()
	if bool(bad.any()):
		bn, bk = (n_idx[bad], k_idx[bad])
		rec[bn, bk] = w[bn, bk].double()
		vals = torch.where(bad, -dec[n_idx, k_idx], vals)
		n_idx, k_idx = (torch.cat([n_idx, bn]), torch.cat([k_idx, bk]))
		vals = torch.cat([vals, w[bn, bk].float()])
	assert bool((rec == w.double()).all()), 'format B: corrections not exact'
	key = n_idx // 16 * (K // 64) + k_idx // 64
	order = torch.argsort(key, stable=True)
	key, n_idx, k_idx, vals = (key[order], n_idx[order], k_idx[order], vals[order])
	cofs = torch.zeros(N // 16 * (K // 64) + 1, dtype=torch.int32, device=w.device)
	cofs[1:] = torch.cumsum(torch.bincount(key, minlength=N // 16 * (K // 64)), 0).to(torch.int32)
	cpos = (n_idx % 16 * 64 + k_idx % 64).to(torch.int32).contiguous()
	assert e0 <= okc_dense_x_A_EXP, 'format B: corrections are scaled up by 2^(112 - e0), exact only for e0 <= 112'
	cval = (vals * 2.0 ** (okc_dense_x_A_EXP - e0)).contiguous()
	return {'W': packed, 'e0': e0, 'cofs': cofs, 'cpos': cpos, 'cval': cval, 'scale': 2.0 ** (e0 - okc_dense_x_A_EXP), 'fmt': 1}
def okc_dense_x_compress_wg(w):
	K = w.shape[1]
	i = torch.arange(64, device=w.device)
	p64 = 16 * (i // 4 % 4) + 2 * (i // 16) + 8 * (i // 2 % 2) + i % 2
	v = w[:, (torch.arange(K // 64, device=w.device)[:, None] * 64 + p64[None, :]).flatten()].contiguous()
	c = okc_dense_x_compress_b(v)
	nt = c['cofs'].numel() - 1
	tile = torch.repeat_interleave(torch.arange(nt, device=w.device), (c['cofs'][1:] - c['cofs'][:-1]).long())
	cp = c['cpos'][:tile.numel()].long()
	idx = torch.unique((tile // (K // 64) * 16 + cp // 64) * K + tile % (K // 64) * 64 + cp % 64)
	n, k = (idx // K, idx % K)
	key = n // 16 * (K // 64) + k // 64
	order = torch.argsort(key, stable=True)
	n, k, key = (n[order], k[order], key[order])
	vals = (v[n, k].float() * 2.0 ** (okc_dense_x_A_EXP - c['e0'])).to(torch.bfloat16)
	assert bool((vals.float() * 2.0 ** (c['e0'] - okc_dense_x_A_EXP) == v[n, k].float()).all()), 'compress_wg: entries not exact'
	c['cofs'] = torch.zeros(nt + 1, dtype=torch.int32, device=w.device)
	c['cofs'][1:] = torch.cumsum(torch.bincount(key, minlength=nt), 0).to(torch.int32)
	c['cpos'] = (n % 16 * 64 + p64[k % 64]).to(torch.int32).contiguous()
	c['cval'] = (vals.view(torch.int16).to(torch.int32) & 65535).contiguous().view(torch.float32)
	return c
def okc_dense_x_relayout_b(c, N):
	W = c['W'][:N // 16]
	NG, KCH = W.shape[:2]
	rb = 8
	tiles = W.reshape(NG // rb, rb, KCH, 32 * 48).permute(0, 2, 1, 3).reshape(NG // rb, KCH, rb * 32 * 48)
	cnt = (c['cofs'][1:] - c['cofs'][:-1])[:NG * KCH].long()
	tile_of = torch.repeat_interleave(torch.arange(NG * KCH, device=W.device), cnt)
	rg, ch = (tile_of // KCH, tile_of % KCH)
	stage = rg // rb * KCH + ch
	order = torch.argsort(stage * rb + rg % rb, stable=True)
	stage, rg = (stage[order], rg[order])
	pos = c['cpos'][:tile_of.numel()][order].long() | rg % rb << 10
	val = c['cval'][:tile_of.numel()][order]
	nst = NG // rb * KCH
	scount = torch.bincount(stage, minlength=nst)
	assert int(scount.max()) <= okc_dense_x_CBLK // 8 - 1, 'too many corrections in a stage'
	first = torch.cumsum(scount, 0) - scount
	slot = torch.arange(stage.numel(), device=W.device) - first[stage] + 1
	blk = torch.zeros(nst, okc_dense_x_CBLK // 8, 2, dtype=torch.int32, device=W.device)
	tcount = torch.bincount(stage * rb + rg % rb, minlength=nst * rb).view(nst, rb)
	tstart = torch.cumsum(tcount, 1) - tcount
	mask = ((tcount > 0).long() << torch.arange(rb, device=W.device)).sum(1)
	starts = (tstart.long() << 4 * torch.arange(rb, device=W.device)).sum(1)
	blk[:, 0, 0] = (scount | mask << 8).int()
	blk[:, 0, 1] = torch.where(starts >= 2 ** 31, starts - 2 ** 32, starts).int()
	blk[stage, slot, 0] = pos.int()
	blk[stage, slot, 1] = val.view(torch.int32)
	blk = blk.view(torch.uint8).view(NG // rb, KCH, okc_dense_x_CBLK)
	return torch.cat([tiles, blk], dim=-1).contiguous()
def okc_dense_x_stack_b(mats, wg=False):
	cs = [(okc_dense_x_compress_wg if wg else okc_dense_x_compress_b)(m.contiguous()) for m in mats]
	L = torch.cat([okc_dense_x_relayout_b(c, c['W'].shape[0] * 16) for c in cs], dim=0).contiguous()
	sc = torch.cat([torch.full((c['W'].shape[0] // 8,), c['scale'], dtype=torch.float32, device=L.device) for c in cs])
	return (L, sc)
def okc_dense_x_xs_parts(N, K, G):
	KCH, R = (K // 64, N // 128)
	TOT = R * KCH
	cnt = [0] * R
	for j in range(G):
		lo, hi = (j * TOT // G, (j + 1) * TOT // G)
		for rb in range(lo // KCH, (hi - 1) // KCH + 1):
			cnt[rb] += 1
	return max(cnt)
def okc_dense_x_pr_parts(N, K, G, TA=0, GA=0):
	KCH, R = (K // 64, N // 128)
	TOT = R * KCH
	GA = GA or G

	def bstart(j):
		a = min(j, GA) * TA // GA if TA else 0
		return j * (TA + TOT) // G - a if TA else j * TOT // G
	cnt = [0] * R
	for j in range(G):
		lo, hi = (bstart(j), bstart(j + 1))
		assert hi >= lo
		if hi > lo:
			for rb in range(lo // KCH, (hi - 1) // KCH + 1):
				cnt[rb] += 1
	return max(cnt)

# ---- dense_w.py as okc_dense_w
def okc_dense_w_splits(N, K, slots=132, rows=128):
	return max(1, min(K // 64, slots // (N // rows)))

# ---- o_pre.py as okc_o_pre
def okc_o_pre__wgmma(n):
	regs = n // 2
	outs = ','.join((f'%{i}' for i in range(regs)))
	cons = ', '.join((f'"+f"(d[{i}])' for i in range(regs)))
	return f'\n__device__ __forceinline__ void wgmma_n{n}(float* d, uint64_t da, uint64_t db, int scale_d) {{\n  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{regs + 2}, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, %{regs}, %{regs + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n               : {cons}\n               : "l"(da), "l"(db), "r"(scale_d));\n}}\n'
okc_o_pre_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <map>
#include <tuple>

#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
""" + _H20 + r"""
""" + _H16 + r"""
""" + _H13 + r"""
""" + _H12 + r"""
""" + _H10 + r"""
""" + _H17 + r"""

constexpr int K = 1024, KCH = K / 64, RG = 4, TILE = 2048, CTA_BYTES = RG * KCH * TILE;
#define OPRE_NOOUT 0
#define OPRE_2CH 0
#define OPRE_NOW 0
#define OPRE_NT4P 0
#define OPRE_MINB 1
#define OPRE_EDG_PRE 4
#define OPRE_WGST 0
#define OPRE_LATEN 4
#define OPRE_PACE 8

KTRACE_SRC
#define OPT(slot) do {} while (0)
#define OPT_SM(slot) do {} while (0)

__device__ __forceinline__ uint4 gate_mul(uint4 a, uint4 b) {
uint4 r;
__nv_bfloat162 t;
t = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a.x), *reinterpret_cast<__nv_bfloat162*>(&b.x)); r.x = *reinterpret_cast<uint32_t*>(&t);
t = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a.y), *reinterpret_cast<__nv_bfloat162*>(&b.y)); r.y = *reinterpret_cast<uint32_t*>(&t);
t = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a.z), *reinterpret_cast<__nv_bfloat162*>(&b.z)); r.z = *reinterpret_cast<uint32_t*>(&t);
t = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a.w), *reinterpret_cast<__nv_bfloat162*>(&b.w)); r.w = *reinterpret_cast<uint32_t*>(&t);
return r;
}

__device__ __forceinline__ void gate_wait(const int* sig, int target) {
if (threadIdx.x == 0) {
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(sig) : "memory");
if (v >= target) break;
__nanosleep(64);
}
}
__syncthreads();
}
__device__ __forceinline__ void gate_done(int* sig) {
__syncthreads();
if (threadIdx.x == 0 && atomicAdd(sig + 1, 1) == (int)gridDim.x - 1) {
sig[0] = 0;
sig[1] = 0;
}
}

template <int PACE>
__global__ void __launch_bounds__(256, OPRE_MINB) o_pre_kernel(const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ x,
int M, __nv_bfloat16* __restrict__ out, int N,
const __nv_bfloat16* __restrict__ gate, int* __restrict__ gsig) {
extern __shared__ __align__(128) unsigned char smem[];
constexpr int PIECES = PACE & 15, BURST = PACE & 16, XSM = PACE & 32;
constexpr int LATEB = PACE & 128;
constexpr bool WREG = PACE & 256, ZPG = PACE & 2048;
constexpr int XPR = ZPG ? 2 * K + 16 : 2 * K;
static_assert(!WREG || (XSM && BURST), "o_pre WREG: the paced, x-in-smem form");
static_assert(!ZPG || XSM, "o_pre ZPG: x in smem");
__shared__ __align__(8) uint64_t s_bar[XSM ? 10 : BURST ? 9 : (PACE < 8 || PACE >= 32) ? 8 : 1];
uint4* s_x = reinterpret_cast<uint4*>(smem + CTA_BYTES);
__shared__ float s_red[4][32][4];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int rgl = warp & 3, kh = warp >> 2;
const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
const unsigned char* src = reinterpret_cast<const unsigned char*>(W) + (size_t)blockIdx.x * CTA_BYTES;
PDL_TRIGGER();
KT_START();
OPT(0);
OPT_SM(4);
uint32_t bar;
auto issue = [&](int i) {
const uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[i]));
mbar_expect(b, CTA_BYTES / 8);
bulk_g2s(sb + i * (CTA_BYTES / 8), src + i * (CTA_BYTES / 8), CTA_BYTES / 8, b);
};
if constexpr (BURST) {
bar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[2 * rgl + kh]));
if (tid == 0) {
for (int i = 0; i < 8; i++) mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[i])), 1);
if (XSM) mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[XSM ? 9 : 0])), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
const int pin = (LATEB && (int)blockIdx.x >= (int)gridDim.x - OPRE_LATEN) ? 8 : PIECES;
for (int i = 0; i < pin; i++) issue(i);
*reinterpret_cast<int*>(&s_bar[BURST ? 8 : 0]) = pin;
}
__syncthreads();
if (warp == 7 && lane == 0) {
for (int k = 0; k < 8; k++) {
mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[k])), 0);
const int i = atomicAdd(reinterpret_cast<int*>(&s_bar[BURST ? 8 : 0]), 1);
if (i >= 8) break;
issue(i);
}
}
__syncwarp();
} else if constexpr (PACE < 8 || PACE >= 32) {
constexpr int PIN = PACE < 8 ? PACE : PIECES;
const int piece = 2 * rgl + kh;
bar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[piece]));
if (tid == 0) {
for (int i = 0; i < 8; i++) mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[i])), 1);
if (XSM) mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[XSM ? 9 : 0])), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
for (int i = 0; i < PIN; i++) {
const uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[i]));
mbar_expect(b, CTA_BYTES / 8);
bulk_g2s(sb + i * (CTA_BYTES / 8), src + i * (CTA_BYTES / 8), CTA_BYTES / 8, b);
}
}
__syncthreads();
mbar_wait(bar, 0);
if (lane == 0 && piece + PIN < 8) {
const int i = piece + PIN;
const uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[i]));
mbar_expect(b, CTA_BYTES / 8);
bulk_g2s(sb + i * (CTA_BYTES / 8), src + i * (CTA_BYTES / 8), CTA_BYTES / 8, b);
}
} else {
bar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[0]));
if (tid == 0) {
mbar_init(bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect(bar, CTA_BYTES);
#pragma unroll
for (int i = 0; i < 8; i++) bulk_g2s(sb + i * (CTA_BYTES / 8), src + i * (CTA_BYTES / 8), CTA_BYTES / 8, bar);
}
__syncthreads();
}
uint4 wreg[WREG ? 8 : 1][WREG ? 4 : 1];
if constexpr (WREG) {
mbar_wait(bar, 0);
const unsigned char* wr0 = smem + ((size_t)rgl * KCH + kh * 8) * TILE + lane * 16;
#pragma unroll
for (int c = 0; c < 8; c++)
#pragma unroll
for (int j = 0; j < 4; j++) wreg[c][j] = *reinterpret_cast<const uint4*>(wr0 + c * TILE + j * 512);
}
PDL_WAIT();
if constexpr (XSM) {
if (tid == 0) {
const uint32_t xbar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[XSM ? 9 : 0]));
asm volatile("fence.proxy.async.global;" ::: "memory");
mbar_expect(xbar, ZPG ? M * XPR : M * K * 2);
bulk_g2s(sb + CTA_BYTES, x, ZPG ? M * XPR : M * K * 2, xbar);
}
}
if constexpr (BURST) {
int* next = reinterpret_cast<int*>(&s_bar[BURST ? 8 : 0]);
if (tid == 0)
for (int i = atomicAdd(next, 1); i < 8; i = atomicAdd(next, 1)) issue(i);
}
KT_WAITED(1);
OPT(1);
if constexpr (WREG) {
const bool on = g < M;
mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[XSM ? 9 : 0])), 0);
const uint4* xs = reinterpret_cast<const uint4*>(smem + CTA_BYTES + (on ? g : 0) * XPR + (kh * 8 * 64 + 16 * q) * 2);
OPT(5);
OPT(2);
float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int c = 0; c < 8; c++) {
const uint4 x0 = on ? xs[c * 8] : make_uint4(0, 0, 0, 0), x1 = on ? xs[c * 8 + 1] : make_uint4(0, 0, 0, 0);
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint4& a = wreg[c][j];
const uint4& xv = (j >> 1) ? x1 : x0;
mma16816((j & 1) ? acc2 : acc, a.x, a.y, a.z, a.w, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
}
}
#pragma unroll
for (int i = 0; i < 4; i++) acc[i] += acc2[i];
if (kh == 1) {
#pragma unroll
for (int i = 0; i < 4; i++) s_red[rgl][lane][i] = acc[i];
}
__syncthreads();
OPT(6);
if (kh == 0) {
const int rg = blockIdx.x * RG + rgl;
#pragma unroll
for (int i = 0; i < 4; i++) {
const float v = acc[i] + s_red[rgl][lane][i];
const int n = rg * 16 + g + 8 * (i >> 1), m = 2 * q + (i & 1);
if (m < M && (!OPRE_NOOUT || v == 1.2345f)) out[(size_t)m * N + n] = __float2bfloat16(v);
}
}
KT_END(1);
OPT(3);
return;
}
uint4 xb[8][2];
const bool on = g < M;
const __nv_bfloat16* xr = x + (size_t)(on ? g : 0) * K + kh * 8 * 64 + 16 * q;
if constexpr (XSM) {
mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[XSM ? 9 : 0])), 0);
const uint4* xs = ZPG ? reinterpret_cast<const uint4*>(smem + CTA_BYTES + (on ? g : 0) * XPR + (kh * 8 * 64 + 16 * q) * 2)
: s_x + (xr - x) / 8;
#pragma unroll
for (int c = 0; c < 8; c++) {
xb[c][0] = on ? xs[c * 8] : make_uint4(0, 0, 0, 0);
xb[c][1] = on ? xs[c * 8 + 1] : make_uint4(0, 0, 0, 0);
}
} else {
#pragma unroll
for (int c = 0; c < 8; c++) {
xb[c][0] = on ? __ldcg(reinterpret_cast<const uint4*>(xr + c * 64)) : make_uint4(0, 0, 0, 0);
xb[c][1] = on ? __ldcg(reinterpret_cast<const uint4*>(xr + c * 64 + 8)) : make_uint4(0, 0, 0, 0);
}
}
if (gate) {
gate_wait(gsig, M);
if (on) {
const __nv_bfloat16* gr = gate + (xr - x);
#pragma unroll
for (int c = 0; c < 8; c++) {
xb[c][0] = gate_mul(xb[c][0], __ldcg(reinterpret_cast<const uint4*>(gr + c * 64)));
xb[c][1] = gate_mul(xb[c][1], __ldcg(reinterpret_cast<const uint4*>(gr + c * 64 + 8)));
}
}
gate_done(gsig);
}
mbar_wait(bar, 0);
OPT(2);
float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
const unsigned char* wrow = smem + ((size_t)rgl * KCH + kh * 8) * TILE + lane * 16;
#pragma unroll
for (int c = 0; c < 8; c++) {
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint4 a = *reinterpret_cast<const uint4*>(wrow + c * TILE + j * 512);
const uint4& xv = xb[c][j >> 1];
mma16816((j & 1) ? acc2 : acc, a.x, a.y, a.z, a.w, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
}
}
#pragma unroll
for (int i = 0; i < 4; i++) acc[i] += acc2[i];
if (kh == 1) {
#pragma unroll
for (int i = 0; i < 4; i++) s_red[rgl][lane][i] = acc[i];
}
__syncthreads();
OPT(6);
if (kh == 0) {
const int rg = blockIdx.x * RG + rgl;
#pragma unroll
for (int i = 0; i < 4; i++) {
const float v = acc[i] + s_red[rgl][lane][i];
const int n = rg * 16 + g + 8 * (i >> 1), m = 2 * q + (i & 1);
if (m < M && (!OPRE_NOOUT || v == 1.2345f)) out[(size_t)m * N + n] = __float2bfloat16(v);
}
}
KT_END(1);
OPT(3);
}

extern __shared__ __align__(128) unsigned char smem[];

#define OPRE_HALF 0
extern __shared__ __align__(128) unsigned char smem[];

constexpr int XROW = 2 * K + 16;
struct TT {
const float* stream;
const float* alpha;
const float* beta;
const float* w1p;
__nv_bfloat16* xx;
float* xx32;
float* sums;
unsigned* cnt;
};
template <int NT, bool TTM = false>
__global__ void __launch_bounds__(256, 1) o_pre_nt_kernel(const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ x,
int M, __nv_bfloat16* __restrict__ out, int N, TT tt = {},
const __nv_bfloat16* __restrict__ gate = nullptr,
int* __restrict__ gsig = nullptr) {
extern __shared__ __align__(128) unsigned char smem[];
__shared__ __align__(8) uint64_t s_bar[OPRE_PACE < 8 ? 8 : 1];
__shared__ float s_red[4][32][4 * NT];
__shared__ float s_sum[TTM ? 8 * NT : 1][4];
__shared__ int s_par;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int rgl = warp & 3, kh = warp >> 2;
const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
const unsigned char* src = reinterpret_cast<const unsigned char*>(W) + (size_t)blockIdx.x * CTA_BYTES;
unsigned char* xs = smem + CTA_BYTES;
PDL_TRIGGER();
KT_START();
OPT(0);
const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar[0]));
if (tid == 0) {
mbar_init(bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect(bar, OPRE_NOW ? 0 : CTA_BYTES);
#pragma unroll
for (int i = 0; i < 8; i++)
bulk_g2s(sb + i * (CTA_BYTES / 8), src + i * (CTA_BYTES / 8), CTA_BYTES / 8, bar);
}
float t_sv[TTM ? NT : 1][4], t_al[2], t_be[2], t_w[2];
if constexpr (TTM) {
if (tid < 8 * NT * 4) s_sum[tid >> 2][tid & 3] = 0.f;
if (tid == 0) {
const int par = (int)((atomicAdd(tt.cnt, 0u) / gridDim.x) & 1u);
s_par = par;
if (blockIdx.x == 0)
for (int i = 0; i < 16 * 4; i++) tt.sums[(par ^ 1) * 64 + i] = 0.f;
}
const int rg = blockIdx.x * RG + rgl;
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
const int n = rg * 16 + g + 8 * hh;
t_al[hh] = tt.alpha[n];
t_be[hh] = tt.beta[n];
t_w[hh] = tt.w1p[n];
}
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int n = rg * 16 + g + 8 * (i >> 1), m = t * 8 + 2 * q + (i & 1);
t_sv[t][i] = (kh == 0 && m < M) ? tt.stream[(size_t)m * N + n] : 0.f;
}
}
__syncthreads();
PDL_WAIT();
KT_WAITED(0);
OPT(1);
{
constexpr int PER = 8 * NT * 128 / 256;
uint4 v[PER];
#pragma unroll
for (int i = 0; i < PER; i++) {
const int pi = tid + 256 * i, row = pi >> 7, col = pi & 127;
v[i] = row < M ? __ldcg(reinterpret_cast<const uint4*>(x + (size_t)row * K) + col) : make_uint4(0, 0, 0, 0);
}
if (gate) {
gate_wait(gsig, M);
#pragma unroll
for (int i = 0; i < PER; i++) {
const int pi = tid + 256 * i, row = pi >> 7, col = pi & 127;
if (row < M) v[i] = gate_mul(v[i], __ldcg(reinterpret_cast<const uint4*>(gate + (size_t)row * K) + col));
}
gate_done(gsig);
}
#pragma unroll
for (int i = 0; i < PER; i++) {
const int pi = tid + 256 * i, row = pi >> 7, col = pi & 127;
*reinterpret_cast<uint4*>(xs + row * XROW + col * 16) = v[i];
}
}
OPT(6);
__syncthreads();
mbar_wait(bar, 0);
OPT(7);
OPT(2);
constexpr int TP = NT == 4 && OPRE_NT4P ? 2 : NT;
const unsigned char* wrow = smem + ((size_t)rgl * KCH + kh * 8) * TILE + lane * 16;
#pragma unroll 1
for (int t0 = 0; t0 < NT; t0 += TP) {
float acc[TP][4], acc2[OPRE_2CH ? TP : 1][4];
#pragma unroll
for (int t = 0; t < TP; t++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[t][i] = 0.f;
#pragma unroll
for (int t = 0; t < (OPRE_2CH ? TP : 1); t++)
#pragma unroll
for (int i = 0; i < 4; i++) acc2[t][i] = 0.f;
#pragma unroll
for (int c = 0; c < 8; c++) {
uint4 xb[TP][2];
#pragma unroll
for (int t = 0; t < TP; t++) {
const unsigned char* xr = xs + ((t0 + t) * 8 + g) * XROW + (kh * 8 + c) * 128 + 32 * q;
xb[t][0] = *reinterpret_cast<const uint4*>(xr);
xb[t][1] = *reinterpret_cast<const uint4*>(xr + 16);
}
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint4 a = *reinterpret_cast<const uint4*>(wrow + c * TILE + j * 512);
#pragma unroll
for (int t = 0; t < TP; t++) {
const uint4& xv = xb[t][j >> 1];
mma16816(OPRE_2CH && (c & 1) ? acc2[OPRE_2CH ? t : 0] : acc[t], a.x, a.y, a.z, a.w, (j & 1) ? xv.z : xv.x,
(j & 1) ? xv.w : xv.y);
}
}
}
if (OPRE_2CH)
#pragma unroll
for (int t = 0; t < TP; t++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[t][i] += acc2[OPRE_2CH ? t : 0][i];
OPT(4);
if (kh == 1) {
#pragma unroll
for (int t = 0; t < TP; t++)
#pragma unroll
for (int i = 0; i < 4; i++) s_red[rgl][lane][4 * t + i] = acc[t][i];
}
__syncthreads();
OPT(5);
if (kh == 0) {
const int rg = blockIdx.x * RG + rgl;
#pragma unroll
for (int tl = 0; tl < TP; tl++) {
const int t = t0 + tl;
float sm[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float v = acc[tl][i] + s_red[rgl][lane][4 * tl + i];
const int n = rg * 16 + g + 8 * (i >> 1), m = t * 8 + 2 * q + (i & 1);
const __nv_bfloat16 vb = __float2bfloat16(v);
if (m < M && (!OPRE_NOOUT || v == 1.2345f)) out[(size_t)m * N + n] = vb;
if constexpr (TTM) {
if (m < M) {
const float af = __bfloat162float(vb), u = t_al[i >> 1] * t_sv[t][i], xb = t_be[i >> 1] * af;
const float u1 = u * t_w[i >> 1], x1 = xb * t_w[i >> 1];
tt.xx[(size_t)m * N + n] = __float2bfloat16(u1);
tt.xx[(size_t)(M + m) * N + n] = __float2bfloat16(x1);
if (tt.xx32) {
tt.xx32[(size_t)m * N + n] = u1;
tt.xx32[(size_t)(M + m) * N + n] = x1;
}
float* sp = sm[i & 1];
sp[0] += af * af;
sp[1] += u * u;
sp[2] += u * xb;
sp[3] += xb * xb;
}
}
}
if constexpr (TTM) {
#pragma unroll
for (int e = 0; e < 2; e++)
#pragma unroll
for (int c = 0; c < 4; c++) {
float v = sm[e][c];
v += __shfl_xor_sync(0xffffffffu, v, 4);
v += __shfl_xor_sync(0xffffffffu, v, 8);
v += __shfl_xor_sync(0xffffffffu, v, 16);
if (g == 0) atomicAdd(&s_sum[t * 8 + 2 * q + e][c], v);
}
}
}
}
if (t0 + TP < NT) __syncthreads();
}
if constexpr (TTM) {
__syncthreads();
if (tid < M * 4) atomicAdd(tt.sums + s_par * 64 + tid, s_sum[tid >> 2][tid & 3]);
__syncthreads();
if (tid == 0) {
__threadfence();
atomicAdd(tt.cnt, 1u);
}
}
OPT(3);
KT_END(0);
}

extern __shared__ __align__(128) unsigned char smem[];

template <int RG>
__global__ void __launch_bounds__(256, 1) res_proj_kernel(const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ x,
int M, int N, int Kd, int KP, __nv_bfloat16* __restrict__ out16,
float* __restrict__ outp) {
constexpr int WPR = 8 / RG, MAXC = 8;
extern __shared__ __align__(128) unsigned char smem[];
__shared__ __align__(8) uint64_t s_bar;
__shared__ float s_red[8][32][4];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int rgl = warp % RG, ws = warp / RG;
const int kch = Kd / 64, KC = kch / KP, cpw = KC / WPR;
const int rgb = blockIdx.x / KP, kp = blockIdx.x % KP;
const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar));
PDL_TRIGGER();
KT_START();
if (tid == 0) {
mbar_init(bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect(bar, RG * KC * TILE);
for (int r = 0; r < RG; r++)
bulk_g2s(sb + r * KC * TILE, reinterpret_cast<const unsigned char*>(W) + ((size_t)(rgb * RG + r) * kch + kp * KC) * TILE,
KC * TILE, bar);
}
__syncthreads();
PDL_WAIT();
KT_WAITED(2);
const int c0 = ws * cpw;
uint4 xb[MAXC][2];
const bool on = g < M;
const __nv_bfloat16* xr = x + (size_t)(on ? g : 0) * Kd + (kp * KC + c0) * 64 + 16 * q;
#pragma unroll
for (int c = 0; c < MAXC; c++) {
const bool ok = on && c < cpw;
xb[c][0] = ok ? __ldca(reinterpret_cast<const uint4*>(xr + c * 64)) : make_uint4(0, 0, 0, 0);
xb[c][1] = ok ? __ldca(reinterpret_cast<const uint4*>(xr + c * 64 + 8)) : make_uint4(0, 0, 0, 0);
}
mbar_wait(bar, 0);
KT_WAITED(3);
float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
const unsigned char* wrow = smem + ((size_t)rgl * KC + c0) * TILE + lane * 16;
#pragma unroll
for (int c = 0; c < MAXC; c++) {
if (c < cpw) {
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint4 a = *reinterpret_cast<const uint4*>(wrow + c * TILE + j * 512);
const uint4& xv = xb[c][j >> 1];
mma16816((j & 1) ? acc2 : acc, a.x, a.y, a.z, a.w, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
}
}
}
#pragma unroll
for (int i = 0; i < 4; i++) s_red[warp][lane][i] = acc[i] + acc2[i];
__syncthreads();
if (ws == 0) {
const int rg = rgb * RG + rgl;
#pragma unroll
for (int i = 0; i < 4; i++) {
float v = 0.f;
for (int w2 = 0; w2 < WPR; w2++) v += s_red[w2 * RG + rgl][lane][i];
const int n = rg * 16 + g + 8 * (i >> 1), m = 2 * q + (i & 1);
if (m < M) {
if (KP == 1) out16[(size_t)m * N + n] = __float2bfloat16(v);
else outp[((size_t)kp * M + m) * N + n] = v;
}
}
}
KT_END(2);
KT_END(3);
}

void res_proj(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t N, int64_t KP, int64_t RG) {
const int M = x.size(0), Kd = x.size(1);
const int KC = Kd / 64 / KP;
TORCH_CHECK(M <= 8 && N % (16 * RG) == 0 && KC % (8 / RG) == 0 && KC / (8 / RG) <= 8, "res_proj: shape");
const int smem = RG * KC * TILE;
const bool parts = KP > 1;
auto st = c10::cuda::getCurrentCUDAStream();
auto* o16 = parts ? nullptr : reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
float* op = parts ? out.data_ptr<float>() : nullptr;
const auto* w = reinterpret_cast<const uint4*>(W.data_ptr());
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
#define RP_GO(R)                                                                                         \
do {                                                                                                   \
static int set = 0;                                                                                  \
if (set < smem) { cudaFuncSetAttribute(res_proj_kernel<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set = smem; } \
launch_pdl(res_proj_kernel<R>, dim3(N / (16 * R) * KP), dim3(256), smem, st, w, xp, M, (int)N, Kd, (int)KP, o16, op); \
} while (0)
if (RG == 1) RP_GO(1); else if (RG == 2) RP_GO(2); else RP_GO(4);
#undef RP_GO
}

#define RT_SKIP 1
#define RTT(k) do {} while (0)
template <int RG>
__global__ void __launch_bounds__(256, 1) res_rt_kernel(const uint4* __restrict__ W, const float* y, const float* route_w,
const int* token_route, const __nv_bfloat16* __restrict__ post_w,
float* P, float* ssq) {
constexpr int KP = 4 * RG, Kd = 4096, KQ = Kd / KP, KC = KQ / 64, WPR = 8 / RG, CPW = KC / WPR, TOPK = 8;
static_assert(CPW == 2, "two chunks a warp");
extern __shared__ __align__(128) unsigned char smem[];
__shared__ __align__(8) uint64_t s_bar;
__shared__ float s_ss[8][TOPK], s_rw[TOPK];
__shared__ int s_r[TOPK], s_r2[TOPK];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int rgb = blockIdx.x / KP, kp = blockIdx.x % KP, rgl = warp % RG, ws = warp / RG;
const int c0 = ws * CPW, col0 = kp * KQ + c0 * 64 + 16 * q;
const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar));
PDL_TRIGGER();
KT_START();
if (tid == 0) {
mbar_init(bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect(bar, RG * KC * TILE);
for (int r = 0; r < RG; r++)
bulk_g2s(sb + r * KC * TILE, reinterpret_cast<const unsigned char*>(W) + ((size_t)(rgb * RG + r) * (Kd / 64) + kp * KC) * TILE,
KC * TILE, bar);
}
if (tid < TOPK) s_r[tid] = __ldcg(token_route + tid);
float w[CPW][16];
#pragma unroll
for (int c = 0; c < CPW; c++)
#pragma unroll
for (int h = 0; h < 2; h++) {
const uint4 u = *reinterpret_cast<const uint4*>(post_w + col0 + 64 * c + 8 * h);
const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&uw[e]);
w[c][8 * h + 2 * e] = 1.f + __low2float(b2);
w[c][8 * h + 2 * e + 1] = 1.f + __high2float(b2);
}
}
__syncthreads();
PDL_WAIT();
KT_WAITED(4);
RTT(0);
if (tid < TOPK) {
s_r2[tid] = __ldcg(token_route + tid);
s_rw[tid] = s_r[tid] >= 0 ? __ldcg(route_w + s_r[tid]) : 0.f;
}
float4 v[CPW][4];
for (;;) {
const float* yr = y + (size_t)max(s_r[g], 0) * Kd + col0;
const bool live = !RT_SKIP || s_r[g] >= 0;
#pragma unroll
for (int c = 0; c < CPW; c++)
#pragma unroll
for (int e = 0; e < 4; e++)
v[c][e] = live ? reinterpret_cast<const float4*>(yr + 64 * c + 4 * e)[0] : make_float4(0.f, 0.f, 0.f, 0.f);
__syncthreads();
bool same = true;
#pragma unroll
for (int k = 0; k < TOPK; k++) same &= s_r[k] == s_r2[k];
if (same) break;
__syncthreads();
if (tid < TOPK) {
s_r[tid] = s_r2[tid];
s_rw[tid] = s_r2[tid] >= 0 ? __ldcg(route_w + s_r2[tid]) : 0.f;
}
__syncthreads();
}
RTT(1);
uint4 xb[CPW][2];
float ss = 0.f;
#pragma unroll
for (int c = 0; c < CPW; c++) {
float p[16];
#pragma unroll
for (int e = 0; e < 4; e++) {
p[4 * e] = v[c][e].x * w[c][4 * e];
p[4 * e + 1] = v[c][e].y * w[c][4 * e + 1];
p[4 * e + 2] = v[c][e].z * w[c][4 * e + 2];
p[4 * e + 3] = v[c][e].w * w[c][4 * e + 3];
}
uint32_t pk[8];
#pragma unroll
for (int e = 0; e < 8; e++) {
ss += p[2 * e] * p[2 * e] + p[2 * e + 1] * p[2 * e + 1];
__nv_bfloat162 b2 = __floats2bfloat162_rn(p[2 * e], p[2 * e + 1]);
pk[e] = *reinterpret_cast<uint32_t*>(&b2);
}
xb[c][0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
xb[c][1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
}
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
if (q == 0 && rgl == 0) s_ss[ws][g] = ss;
mbar_wait(bar, 0);
float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
const unsigned char* wrow = smem + ((size_t)rgl * KC + c0) * TILE + lane * 16;
#pragma unroll
for (int c = 0; c < CPW; c++) {
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint4 a = *reinterpret_cast<const uint4*>(wrow + c * TILE + j * 512);
const uint4& xv = xb[c][j >> 1];
mma16816((j & 1) ? acc2 : acc, a.x, a.y, a.z, a.w, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
}
}
RTT(2);
__syncthreads();
float (*s_red)[32][4] = reinterpret_cast<float (*)[32][4]>(smem);
#pragma unroll
for (int i = 0; i < 4; i++) s_red[warp][lane][i] = acc[i] + acc2[i];
__syncthreads();
if (rgb == 0 && tid < TOPK) {
float a = 0.f;
for (int w8 = 0; w8 < WPR; w8++) a += s_ss[w8][tid];
ssq[kp * TOPK + tid] = a;
}
if (ws == 0) {
const int N = gridDim.x / KP * 16 * RG;
#pragma unroll
for (int h = 0; h < 2; h++) {
float s0 = 0.f, s1 = 0.f;
for (int w8 = 0; w8 < WPR; w8++) {
s0 += s_red[w8 * RG + rgl][lane][2 * h];
s1 += s_red[w8 * RG + rgl][lane][2 * h + 1];
}
*reinterpret_cast<float2*>(P + (((size_t)kp * 2 + (q >> 1)) * N + (rgb * RG + rgl) * 16 + g + 8 * h) * 4 + 2 * (q & 1)) =
make_float2(s0 * s_rw[2 * q], s1 * s_rw[2 * q + 1]);
}
}
KT_END(4);
RTT(3);
}

void res_rt(torch::Tensor y, torch::Tensor W, torch::Tensor token_route, torch::Tensor route_w, torch::Tensor post_w,
torch::Tensor P, torch::Tensor ssq) {
const int N = P.size(2), KP = P.size(0);
TORCH_CHECK(y.size(1) == 4096 && N % 64 == 0 && (KP == 4 || KP == 8 || KP == 16) && P.size(1) == 2 && P.size(3) == 4 &&
ssq.numel() == KP * 8, "res_rt: one token, 8 routes, 4 / 8 / 16 K parts");
constexpr int smem = 16 * TILE;
auto go = [&](auto kern, int R) {
static int set[5] = {0, 0, 0, 0, 0};
if (!set[R]) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
set[R] = 1;
}
launch_pdl(kern, dim3(N / (16 * R) * 4 * R), dim3(256), smem, c10::cuda::getCurrentCUDAStream(),
reinterpret_cast<const uint4*>(W.data_ptr()), (const float*)y.data_ptr<float>(),
(const float*)route_w.data_ptr<float>(), (const int*)token_route.data_ptr<int>(),
reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()), P.data_ptr<float>(), ssq.data_ptr<float>());
};
if (KP == 4) go(res_rt_kernel<1>, 1);
else if (KP == 8) go(res_rt_kernel<2>, 2);
else go(res_rt_kernel<4>, 4);
}

""" + _H8 + r"""
""" + _H5 + r"""
""" + _H18 + r"""
""" + _H19 + r"""
WGMMA_SRC
template <int NN>
__global__ void __launch_bounds__(256, 1) o_pre_wg_kernel(const unsigned char* __restrict__ W,
const __nv_bfloat16* __restrict__ x, int M,
__nv_bfloat16* __restrict__ out, int N) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
__shared__ __align__(8) uint64_t s_bar;
const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)), sb = (sraw + 1023) & ~1023u;
unsigned char* smem = smem_raw + (sb - sraw);
const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar));
const unsigned char* src = W + (size_t)blockIdx.x * CTA_BYTES;
unsigned char* xs = smem + CTA_BYTES;
float* red = reinterpret_cast<float*>(smem + CTA_BYTES + 16 * NN * 128);
constexpr int RS = OPRE_WGST ? NN + 4 : NN;
PDL_TRIGGER();
KT_START();
OPT(0);
if (tid == 0) {
mbar_init(bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect(bar, CTA_BYTES);
#pragma unroll
for (int i = 0; i < 8; i++) bulk_g2s(sb + i * (CTA_BYTES / 8), src + i * (CTA_BYTES / 8), CTA_BYTES / 8, bar);
}
PDL_WAIT();
KT_WAITED(0);
OPT(1);
{
constexpr int PER = NN * 128 / 256;
uint4 v[PER];
#pragma unroll
for (int i = 0; i < PER; i++) {
const int pi = tid + 256 * i, row = pi >> 7, cc = pi & 127;
v[i] = row < M ? __ldcg(reinterpret_cast<const uint4*>(x + (size_t)row * K) + cc) : make_uint4(0, 0, 0, 0);
}
#pragma unroll
for (int i = 0; i < PER; i++) {
const int pi = tid + 256 * i, row = pi >> 7, cc = pi & 127;
*reinterpret_cast<uint4*>(xs + (cc >> 3) * (NN * 128) + row * 128 + (((cc & 7) ^ (row & 7)) << 4)) = v[i];
}
}
OPT(6);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncthreads();
mbar_wait(bar, 0);
OPT(7);
OPT(2);
float acc[NN / 2];
#pragma unroll
for (int i = 0; i < NN / 2; i++) acc[i] = 0.f;
wg_fence();
#pragma unroll
for (int k8 = 0; k8 < 8; k8++) {
const int kt = wg * 8 + k8;
const uint64_t da = desc_sw128(sb + kt * 8192), db = desc_sw128(sb + CTA_BYTES + kt * (NN * 128));
#pragma unroll
for (int kk = 0; kk < 4; kk++) {
if constexpr (NN == 32) wgmma_n32(acc, da + 2 * kk, db + 2 * kk, (k8 | kk) ? 1 : 0);
else wgmma_n16(acc, da + 2 * kk, db + 2 * kk, (k8 | kk) ? 1 : 0);
}
}
wg_commit();
wg_wait0();
OPT(4);
if (wg == 1)
#pragma unroll
for (int i = 0; i < NN / 2; i++)
red[(warp * 16 + g + 8 * ((i >> 1) & 1)) * RS + 8 * (i >> 2) + 2 * q + (i & 1)] = acc[i];
__syncthreads();
OPT(5);
if constexpr (OPRE_WGST) {
__nv_bfloat16* st = reinterpret_cast<__nv_bfloat16*>(xs);
if (wg == 0)
#pragma unroll
for (int i = 0; i < NN / 2; i++) {
const int row = warp * 16 + g + 8 * ((i >> 1) & 1), t = 8 * (i >> 2) + 2 * q + (i & 1);
st[t * 64 + row] = __float2bfloat16(acc[i] + red[row * RS + t]);
}
__syncthreads();
const int t = tid >> 3, c = tid & 7;
if (t < M)
*reinterpret_cast<uint4*>(out + (size_t)t * N + blockIdx.x * 64 + c * 8) = reinterpret_cast<const uint4*>(st)[t * 8 + c];
} else if (wg == 0) {
#pragma unroll
for (int i = 0; i < NN / 2; i++) {
const int row = warp * 16 + g + 8 * ((i >> 1) & 1), t = 8 * (i >> 2) + 2 * q + (i & 1);
const float v = acc[i] + red[row * RS + t];
if (t < M) out[(size_t)t * N + blockIdx.x * 64 + row] = __float2bfloat16(v);
}
}
OPT(3);
KT_END(0);
}

template <int NN, int PRE>
__device__ __forceinline__ void o_pre_sk_body(const unsigned char* __restrict__ W, int M,
__nv_bfloat16* __restrict__ out, int N,
const CUtensorMap& xmap) {
extern __shared__ __align__(1024) unsigned char sk_smem[];
constexpr int XB = 8 * NN * 128, RB = NN * 128;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(sk_smem));
if (sb & 1023) __trap();
const uint32_t xs = sb + 65536, rv = xs + XB, wb0 = rv + RB, xb = wb0 + 32, rb = xb + 8;
uint32_t rank;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
const int nb = blockIdx.x >> 1;
const unsigned char* src = W + (size_t)nb * CTA_BYTES + rank * 65536;
PDL_TRIGGER();
KT_START();
OPT(0);
if (tid == 0) {
for (int i = 0; i < 6; i++) mbar_init(wb0 + 8 * i, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
if (tid == 0) {
mbar_expect(xb, XB);
mbar_expect(rb, RB);
#pragma unroll
for (int i = 0; i < 4; i++) {
mbar_expect(wb0 + 8 * i, 16384);
if (i < PRE) bulk_g2s(sb + i * 16384, src + i * 16384, 16384, wb0 + 8 * i);
}
}
PDL_WAIT();
KT_WAITED(0);
OPT(1);
if (tid < 8)
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(xs + tid * (NN * 128)), "l"(reinterpret_cast<uint64_t>(&xmap)), "r"((int)(rank * 8 + tid) * 64), "r"(0),
"r"(xb) : "memory");
if constexpr (PRE < 4) {
if (tid == 0) {
#pragma unroll
for (int i = PRE; i < 4; i++) bulk_g2s(sb + i * 16384, src + i * 16384, 16384, wb0 + 8 * i);
}
}
mbar_wait(xb, 0);
OPT(6);
float acc[NN / 2];
#pragma unroll
for (int i = 0; i < NN / 2; i++) acc[i] = 0.f;
#pragma unroll
for (int k8 = 0; k8 < 8; k8++) {
if ((k8 & 1) == 0) {
mbar_wait(wb0 + 8 * (k8 >> 1), 0);
wg_fence();
}
const uint64_t da = desc_sw128(sb + k8 * 8192), db = desc_sw128(xs + k8 * (NN * 128));
#pragma unroll
for (int kk = 0; kk < 4; kk++) {
if constexpr (NN == 32) wgmma_n32(acc, da + 2 * kk, db + 2 * kk, (k8 | kk) ? 1 : 0);
else wgmma_n16(acc, da + 2 * kk, db + 2 * kk, (k8 | kk) ? 1 : 0);
}
if (k8 & 1) {
wg_commit();
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
}
wg_wait0();
OPT(7);
OPT(4);
const bool keep = (warp >> 1) == (int)rank;
const int slot = ((warp & 1) * 32 + lane) * (NN / 2) * 4;
if (!keep) {
uint32_t ra, rm;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(rv + slot), "r"(rank ^ 1u));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rm) : "r"(rb), "r"(rank ^ 1u));
#pragma unroll
for (int j = 0; j < NN / 8; j++)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(ra + 16 * j), "r"(__float_as_uint(acc[4 * j])), "r"(__float_as_uint(acc[4 * j + 1])),
"r"(__float_as_uint(acc[4 * j + 2])), "r"(__float_as_uint(acc[4 * j + 3])), "r"(rm) : "memory");
OPT(5);
} else {
mbar_wait(rb, 0);
OPT(5);
const float* r = reinterpret_cast<const float*>(sk_smem + 65536 + XB + slot);
float o[NN / 2];
#pragma unroll
for (int j = 0; j < NN / 8; j++) {
const float4 v = reinterpret_cast<const float4*>(r)[j];
o[4 * j] = v.x; o[4 * j + 1] = v.y; o[4 * j + 2] = v.z; o[4 * j + 3] = v.w;
}
#pragma unroll
for (int i = 0; i < NN / 2; i++) {
const int row = warp * 16 + g + 8 * ((i >> 1) & 1), t = 8 * (i >> 2) + 2 * q + (i & 1);
const float v = rank == 0 ? acc[i] + o[i] : o[i] + acc[i];
if (t < M) out[(size_t)t * N + nb * 64 + row] = __float2bfloat16(v);
}
}
OPT(3);
KT_END(0);
}

template <int NN>
__global__ void __launch_bounds__(128, 1) o_pre_sk_kernel(const unsigned char* __restrict__ W, int M,
__nv_bfloat16* __restrict__ out, int N,
const __grid_constant__ CUtensorMap xmap) {
o_pre_sk_body<NN, OPRE_EDG_PRE>(W, M, out, N, xmap);
}

template <int NN>
__global__ void __launch_bounds__(128, 1) o_pre_sk_kernel_p2(const unsigned char* __restrict__ W, int M,
__nv_bfloat16* __restrict__ out, int N,
const __grid_constant__ CUtensorMap xmap) {
o_pre_sk_body<NN, 2>(W, M, out, N, xmap);
}

""" + _H11 + r"""

static const CUtensorMap& x_map(const void* p, int rows, int box_rows) {
static std::map<std::tuple<const void*, int, int>, CUtensorMap> cache;
auto key = std::make_tuple(p, rows, box_rows);
auto it = cache.find(key);
if (it != cache.end()) return it->second;
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)K * 2};
cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
cuuint32_t es[2] = {1, 1};
CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return cache.emplace(key, m).first->second;
}

static void o_pre_wg_impl(const torch::Tensor& x, const torch::Tensor& W, const torch::Tensor& out, int pre) {
const int M = x.size(0), N = out.size(1);
TORCH_CHECK(M <= 32 && x.size(1) == K && N % 64 == 0 && W.numel() * W.element_size() == (int64_t)N * K * 2,
"o_pre_wg: up to 32 rows of 1024");
const int smem16 = 1024 + CTA_BYTES + 16 * 16 * 128 + 64 * (16 + (OPRE_WGST ? 4 : 0)) * 4,
smem32 = 1024 + CTA_BYTES + 16 * 32 * 128 + 64 * (32 + (OPRE_WGST ? 4 : 0)) * 4;
auto st = c10::cuda::getCurrentCUDAStream();
const auto* w = reinterpret_cast<const unsigned char*>(W.data_ptr());
const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
{
const CUtensorMap& xm = x_map(xp, M, M > 16 ? 32 : 16);
auto go = [&](auto kern, int nn, int* set) {
const int smem = 65536 + 8 * nn * 128 + nn * 128 + 48;
if (!set[nn == 32]) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
set[nn == 32] = 1;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(N / 64 * 2);
cfg.blockDim = dim3(128);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
attr[1].id = cudaLaunchAttributeClusterDimension;
attr[1].val.clusterDim.x = 2;
attr[1].val.clusterDim.y = 1;
attr[1].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 2;
cudaLaunchKernelEx(&cfg, kern, w, M, op, N, xm);
};
static int set4[2] = {0, 0}, set2[2] = {0, 0};
if (pre == 2) {
if (M > 16) go(o_pre_sk_kernel_p2<32>, 32, set2);
else go(o_pre_sk_kernel_p2<16>, 16, set2);
} else if (M > 16) go(o_pre_sk_kernel<32>, 32, set4);
else go(o_pre_sk_kernel<16>, 16, set4);
return;
}
static bool set = false;
if (M > 16) launch_pdl(o_pre_wg_kernel<32>, dim3(N / 64), dim3(256), smem32, st, w, xp, M, op, N);
else launch_pdl(o_pre_wg_kernel<16>, dim3(N / 64), dim3(256), smem16, st, w, xp, M, op, N);
}

void o_pre_wg(torch::Tensor x, torch::Tensor W, torch::Tensor out) { o_pre_wg_impl(x, W, out, 4); }

void o_pre_wg_pre2(torch::Tensor x, torch::Tensor W, torch::Tensor out) { o_pre_wg_impl(x, W, out, 2); }

template <int NT, bool TTM = false>
static void o_pre_nt(torch::Tensor x, torch::Tensor W, torch::Tensor out, int M, int N, TT tt = {},
const __nv_bfloat16* gate = nullptr, int* gsig = nullptr) {
constexpr int smem = CTA_BYTES + 8 * NT * XROW;
static bool set = false;
if (!set) {
cudaFuncSetAttribute(o_pre_nt_kernel<NT, TTM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
set = true;
}
launch_pdl(o_pre_nt_kernel<NT, TTM>, dim3(N / 64), dim3(256), smem, c10::cuda::getCurrentCUDAStream(),
reinterpret_cast<const uint4*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), M,
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), N, tt, gate, gsig);
}

template <int PACE>
static void o_pre_launch(const torch::Tensor& x, const torch::Tensor& W, torch::Tensor& out, int M, int N,
const __nv_bfloat16* gp, int* gs) {
constexpr int SMEM = CTA_BYTES + ((PACE & 32) && PACE >= 16 ? 8 * K * 2 + ((PACE & 2048) ? 8 * 16 : 0) : 0);
TORCH_CHECK(!((PACE & 32) && PACE >= 16) || M <= 8, "o_pre: x through shared memory up to 8 rows");
TORCH_CHECK(!(PACE & 256) || !gp, "o_pre: no gate with the register-resident W form");
TORCH_CHECK(!(PACE & 2048) || x.stride(0) == K + 8, "o_pre: x's rows K + 8 apart (pace + 2048)");
static bool set = false;
if (!set) {
cudaFuncSetAttribute(o_pre_kernel<PACE>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
set = true;
}
launch_pdl(o_pre_kernel<PACE>, dim3(N / 64), dim3(256), SMEM, c10::cuda::getCurrentCUDAStream(),
reinterpret_cast<const uint4*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), M,
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), N, gp, gs);
}

void o_pre(torch::Tensor x, torch::Tensor W, torch::Tensor out, c10::optional<torch::Tensor> gate,
c10::optional<torch::Tensor> gsig, int64_t pace) {
const int M = x.size(0), N = out.size(1);
TORCH_CHECK(M <= 32 && x.size(1) == K && N % 64 == 0, "o_pre: up to 32 rows of 1024");
const __nv_bfloat16* gp = gate.has_value() ? reinterpret_cast<const __nv_bfloat16*>(gate->data_ptr()) : nullptr;
int* gs = gsig.has_value() ? gsig->data_ptr<int>() : nullptr;
TORCH_CHECK(!gp || gs, "o_pre: a gate needs its counters");
if (M > 16) return o_pre_nt<4>(x, W, out, M, N, TT{}, gp, gs);
if (M > 8) return o_pre_nt<2>(x, W, out, M, N, TT{}, gp, gs);
TORCH_CHECK(!(OPRE_HALF && gp), "o_pre: no gate with OPRE_HALF");
if (pace == 4) return o_pre_launch<4>(x, W, out, M, N, gp, gs);
if (pace == 2) return o_pre_launch<2>(x, W, out, M, N, gp, gs);
if (pace == 2482) return o_pre_launch<2482>(x, W, out, M, N, gp, gs);
if (pace == 50) return o_pre_launch<50>(x, W, out, M, N, gp, gs);
o_pre_launch<OPRE_PACE>(x, W, out, M, N, gp, gs);
}
"""
okc_o_pre_CPP_SRC = r"""void o_pre(torch::Tensor x, torch::Tensor W, torch::Tensor out, c10::optional<torch::Tensor> gate, c10::optional<torch::Tensor> gsig, int64_t pace);""" + ktrace.CPP + r"""void res_proj(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t N, int64_t KP, int64_t RG);void res_rt(torch::Tensor y, torch::Tensor W, torch::Tensor token_route, torch::Tensor route_w, torch::Tensor post_w, torch::Tensor P, torch::Tensor ssq);void o_pre_wg(torch::Tensor x, torch::Tensor W, torch::Tensor out);void o_pre_wg_pre2(torch::Tensor x, torch::Tensor W, torch::Tensor out);"""
okc_o_pre__ext = None
def okc_o_pre_module():
	global okc_o_pre__ext
	if okc_o_pre__ext is None:
		okc_o_pre__ext = load_inline(name='okc_o_pre1' + 'v1s' + '', cpp_sources=okc_o_pre_CPP_SRC, cuda_sources=okc_o_pre_CUDA_SRC.replace('KTRACE_SRC', ktrace.SRC).replace('WGMMA_SRC', okc_o_pre__wgmma(16) + okc_o_pre__wgmma(32)), functions=['o_pre', 'res_proj', 'o_pre_wg', 'o_pre_wg_pre2'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', *['-DOPRE_V1S=1'], *''.split()])
	return okc_o_pre__ext
def okc_o_pre_prepare(w):
	return okc_dense_prepare_weight(w.contiguous())
def okc_o_pre_prepare_wg(w):
	N = w.shape[0]
	t = w.contiguous().view(N // 64, 64, 16, 8, 8).permute(0, 2, 1, 3, 4)
	r = torch.arange(64, device=w.device)
	idx = (torch.arange(8, device=w.device)[None, :] ^ r[:, None] % 8).view(1, 1, 64, 8, 1).expand(N // 64, 16, 64, 8, 8)
	return torch.gather(t, 3, idx).contiguous().view(-1)

# ---- v1_route.py as okc_v1_route
okc_v1_route_CPP_SRC = r"""
void run(torch::Tensor,torch::Tensor,torch::Tensor,double,double,torch::Tensor,torch::Tensor,
				 torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
				 std::vector<int64_t>,int64_t);
"""
okc_v1_route_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

struct RouteGeom { int tokg, ipg1, ipg2, wr, tail, tailks, ts, tailnone, ord, done, maxg, ksf, ticket, fdb, nfdb; };
template<int MAIL>
__global__ void __launch_bounds__(256,4) route_kernel(
const unsigned long long* partial,unsigned* epoch,const float* bias,float mult,float eps,
int* ids,float* weights,const int* local_start,int* plan,int* route_token,float* route_w,
int* token_route,float* ss,unsigned long long* mailbox,RouteGeom g) {
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,t=blockIdx.x;
const int ls=*local_start;
const float be=bias[tid];
const unsigned ep=*reinterpret_cast<const volatile unsigned*>(epoch);
asm volatile("griddepcontrol.wait;" ::: "memory");
const unsigned mail_ep=ep^(MAIL==2?0x80000000u:0u);
unsigned long long words[16];
#pragma unroll
for(int k=0;k<16;k++)asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(words[k]):"l"(partial+k*2048+t*256+tid):"memory");
unsigned miss=0;
#pragma unroll
for(int k=0;k<16;k++)miss|=((unsigned)(words[k]>>32)!=ep)<<k;
while(miss){
__nanosleep(128);
#pragma unroll
for(int k=0;k<16;k++)if((miss>>k)&1)asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(words[k]):"l"(partial+k*2048+t*256+tid):"memory");
#pragma unroll
for(int k=0;k<16;k++)if(((miss>>k)&1)&&(unsigned)(words[k]>>32)==ep)miss&=~(1u<<k);
}
float groups[4];
#pragma unroll
for(int q=0;q<4;q++)groups[q]=(__uint_as_float((unsigned)words[q])+__uint_as_float((unsigned)words[q+4]))+
(__uint_as_float((unsigned)words[q+8])+__uint_as_float((unsigned)words[q+12]));
const float logit=((groups[0]+groups[1])+groups[2])+groups[3];
__syncthreads();
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
__shared__ __align__(16) float skey[256],score[256],ckey[64];
__shared__ __align__(16) int cidx[64];
__shared__ int sel[8],pick[8],last;
__shared__ float pw[8];
const float sc=1.f/(1.f+expf(-logit*mult)),key=sc+be;
skey[tid]=key;score[tid]=sc;
__syncthreads();
const float4* wk=reinterpret_cast<const float4*>(skey+warp*32);
int rank=0;
#pragma unroll
for(int j=0;j<8;j++){
const float4 o=wk[j];
rank+=((o.x>key)|((o.x==key)&(4*j<lane)))+((o.y>key)|((o.y==key)&(4*j+1<lane)))+
((o.z>key)|((o.z==key)&(4*j+2<lane)))+((o.w>key)|((o.w==key)&(4*j+3<lane)));
}
if(rank<8){ckey[warp*8+rank]=key;cidx[warp*8+rank]=tid;}
__syncthreads();
if(tid<64){
const float k=ckey[tid];const int idx=cidx[tid];int r=0;
#pragma unroll
for(int j=0;j<16;j++){
const float4 o=reinterpret_cast<const float4*>(ckey)[j];
const int4 oi=reinterpret_cast<const int4*>(cidx)[j];
r+=((o.x>k)|((o.x==k)&(oi.x<idx)))+((o.y>k)|((o.y==k)&(oi.y<idx)))+
((o.z>k)|((o.z==k)&(oi.z<idx)))+((o.w>k)|((o.w==k)&(oi.w<idx)));
}
if(r<8)sel[r]=idx;
}
__syncthreads();
if(tid<32){
float sum=0.f;
#pragma unroll
for(int k=0;k<8;k++)sum+=score[sel[k]];
if(lane<8){
const int p=sel[lane];const float w=score[p]/(sum+eps);
ids[t*8+lane]=p;weights[t*8+lane]=w;pick[lane]=p;pw[lane]=w;
if constexpr(MAIL){
auto* dst=MAIL==2?const_cast<unsigned long long*>(partial)+t*256:mailbox+t*16;
const unsigned long long a=((unsigned long long)mail_ep<<32)|(unsigned)p;
const unsigned long long b=((unsigned long long)mail_ep<<32)|__float_as_uint(w);
asm volatile("st.relaxed.gpu.global.u64 [%0],%1;"::"l"(dst+lane*2),"l"(a):"memory");
asm volatile("st.relaxed.gpu.global.u64 [%0],%1;"::"l"(dst+lane*2+1),"l"(b):"memory");
}
}
if constexpr(!MAIL)__threadfence();
}
__syncthreads();
int mine=0;float mine_w=0;
{
if(t!=0)return;
if(tid<64){
const auto* src=MAIL==2?partial+(tid/8)*256+(tid%8)*2:mailbox+tid*2;
unsigned long long a,b;
asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(a):"l"(src):"memory");
asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(b):"l"(src+1):"memory");
while((unsigned)(a>>32)!=mail_ep||(unsigned)(b>>32)!=mail_ep){
__nanosleep(128);
if((unsigned)(a>>32)!=mail_ep)asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(a):"l"(src):"memory");
if((unsigned)(b>>32)!=mail_ep)asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(b):"l"(src+1):"memory");
}
mine=(int)(unsigned)a;mine_w=__uint_as_float((unsigned)b);
}
__syncthreads();
}
if(tid==0)*epoch=ep+1;
__shared__ int count[32],off[33],ord[32],total;
if(tid<32)count[tid]=0;
if(tid<4)plan[131+tid]=0;
for(int r=tid;r<g.maxg;r+=256)plan[g.done+r]=0;
if(g.fdb>=0)for(int r=tid;r<g.nfdb;r+=256)plan[g.fdb+r]=0;
__syncthreads();
if constexpr(!MAIL)if(tid<64){mine=__ldcg(ids+tid);mine_w=__ldcg(weights+tid);}
const int le=(mine-ls)&255;
if(tid<64&&le<32)atomicAdd(count+le,1);
__syncthreads();
if(tid<32){
const int c=count[tid];int r=0;
for(int j=0;j<32;j++)r+=count[j]>c||(count[j]==c&&j<tid);
ord[r]=tid;
}
__syncthreads();
if(tid<32){
const int cnt=count[lane],pad=(cnt+7)&~7,ordered=ord[lane];
const int groups=(count[ordered]+g.tokg-1)/g.tokg;
const int active=__popc(__ballot_sync(0xffffffffu,cnt>0));
const int ksf=g.tail?(g.tailnone?32:max(0,active-g.tail)):0;
const int own2=groups*g.ipg2*(g.tail&&lane>=ksf?2:1);
int i0=pad,i1=groups*g.ipg1,i2=own2;
#pragma unroll
for(int o=1;o<32;o<<=1){
const int a=__shfl_up_sync(0xffffffffu,i0,o),b=__shfl_up_sync(0xffffffffu,i1,o),c=__shfl_up_sync(0xffffffffu,i2,o);
if(lane>=o){i0+=a;i1+=b;i2+=c;}
}
off[lane]=i0-pad;if(lane==31)total=i0;
plan[lane]=cnt;plan[32+lane]=i0-pad;plan[g.ord+lane]=ordered;
plan[65+lane]=i1-groups*g.ipg1;plan[98+lane]=i2-own2;
if(lane==31){plan[64]=i0;plan[97]=i1;plan[130]=i2;plan[g.ticket]=0;}
if(lane==0){plan[133]=g.wr;plan[g.ksf]=ksf;}
}
__syncthreads();
if(tid==0){__threadfence();asm volatile("st.release.gpu.global.u32 [%0],1;"::"l"(plan+g.ksf+1):"memory");}
for(int r=tid;r<total;r+=256){route_token[r]=-1;ss[r]=0.f;}
__syncthreads();
if(tid<64){
int r=-1;
if(le<32){r=off[le]+tid/8;route_token[r]=tid/8;route_w[r]=mine_w;ss[r]=0.f;}
token_route[tid]=r;
}
__syncthreads();
}
void run(torch::Tensor partial,torch::Tensor epoch,torch::Tensor bias,double mult,double eps,
torch::Tensor ids,torch::Tensor weights,torch::Tensor local_start,torch::Tensor plan,
torch::Tensor route_token,torch::Tensor route_w,torch::Tensor token_route,torch::Tensor ss,
std::vector<int64_t> geom,int64_t pdl){
TORCH_CHECK(ids.size(0)==8&&geom.size()==15&&geom[6]==0,"verify-1, FU_TS=0 only");
RouteGeom g;for(int i=0;i<15;i++)reinterpret_cast<int*>(&g)[i]=(int)geom[i];
cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(8);cfg.blockDim=dim3(256);cfg.stream=c10::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attrs[2];int n=0;
if(pdl){attrs[n].id=cudaLaunchAttributeProgrammaticStreamSerialization;attrs[n++].val.programmaticStreamSerializationAllowed=1;}
cfg.attrs=attrs;cfg.numAttrs=n;
auto k=route_kernel<2>;
auto err=cudaLaunchKernelEx(&cfg,k,reinterpret_cast<const unsigned long long*>(partial.data_ptr<int64_t>()),
reinterpret_cast<unsigned*>(epoch.data_ptr<int>()),bias.data_ptr<float>(),(float)mult,(float)eps,
ids.data_ptr<int>(),weights.data_ptr<float>(),local_start.data_ptr<int>(),plan.data_ptr<int>(),
route_token.data_ptr<int>(),route_w.data_ptr<float>(),token_route.data_ptr<int>(),ss.data_ptr<float>(),reinterpret_cast<unsigned long long*>(partial.data_ptr<int64_t>()),g);
TORCH_CHECK(err==cudaSuccess,cudaGetErrorString(err));
}
"""
okc_v1_route__ext = None
def okc_v1_route_module():
	global okc_v1_route__ext
	if okc_v1_route__ext is None:
		okc_v1_route__ext = load_inline(name='okc_v1_route' + '', cpp_sources=okc_v1_route_CPP_SRC, cuda_sources=okc_v1_route_CUDA_SRC, functions=['run'], extra_cflags=['-fno-gnu-unique'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '-lineinfo', '-Xcompiler=-fno-gnu-unique', *''.split()])
	return okc_v1_route__ext

# ---- v1_rf.py as okc_v1_rf
okc_v1_rf_CPP_SRC = r"""
int64_t rf_native_layout();
void dense_xrf_x(torch::Tensor x, torch::Tensor L, torch::Tensor out, int64_t N,
								 int64_t KS, int64_t cfg, double scale, torch::Tensor h32,
								 torch::Tensor wrf, torch::Tensor part, torch::Tensor epoch,
								 torch::Tensor X, torch::Tensor w2p, torch::Tensor ssp,
								 torch::Tensor tick, int64_t wk);
"""
okc_v1_rf__ext = None
def okc_v1_rf_module():
	global okc_v1_rf__ext
	if okc_v1_rf__ext is None:
		okc_v1_rf__ext = load_inline(name='okc_v1_rf' + '', cpp_sources=okc_v1_rf_CPP_SRC, cuda_sources=okc_dense_x_CUDA_SRC, functions=['rf_native_layout', 'dense_xrf_x'], extra_cflags=['-fno-gnu-unique'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '-Xcompiler=-fno-gnu-unique', '-DDX_RF_ASYNC=4', *['-DDX_WG=1'], *''.split()])
	return okc_v1_rf__ext

# ---- dense_ws.py as okc_dense_ws
def okc_dense_ws_relayout(c, N, M, KS):
	nt = 1 if M <= 8 else 2 if M <= 16 else 4
	wr, wk = (2 * nt, 4 // nt)
	W = c['W'][:N // 16]
	NG, KCH = W.shape[:2]
	chk = KCH // KS // wk
	t = W.reshape(NG // wr, wr, KS, chk, wk, 32 * 48)
	return t.permute(0, 2, 3, 4, 1, 5).contiguous()

# ---- fused.py as okc_fused
okc_fused_CUDA_SRC_T = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdio>
#include <cstdlib>
#include <cooperative_groups.h>
#include <tuple>
#include <type_traits>
namespace cg = cooperative_groups;

KTRACE_SRC
#define KT_PH(slot) do {} while (0)
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
static int g_csp_next = 0;
static int csp_rows(int T) {
int lo = 17, hi = 32, p = 2;
if (const char* v = getenv("OKC_CSP_ROWS")) {
lo = 0, hi = -1, p = 0;
sscanf(v, "%d-%d:%d", &lo, &hi, &p);
}
return T >= lo && T <= hi ? p : 0;
}
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, int cluster,
Args... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = block;
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[3];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
int n = 1;
if (cluster > 1) {
attr[1].id = cudaLaunchAttributeClusterDimension;
attr[1].val.clusterDim.x = cluster;
attr[1].val.clusterDim.y = 1;
attr[1].val.clusterDim.z = 1;
n = 2;
if (g_csp_next) {
attr[2].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
attr[2].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)g_csp_next;
n = 3;
}
}
cfg.attrs = attr;
cfg.numAttrs = n;
cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

#define PRE_ROWS_PER_SM 2
#define BND_P16 0
#define BND_WARM 0
#define FB_P4 1
#define FB_S1PRE 1
#define FB_S1PRE_MAX 32
template <typename T> __device__ __forceinline__ void load8(const T* p, float* v);
template <> __device__ __forceinline__ void load8<float>(const float* p, float* v) {
const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
template <> __device__ __forceinline__ void load8<__nv_bfloat16>(const __nv_bfloat16* p, float* v) {
const uint4 r = *reinterpret_cast<const uint4*>(p);
const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const __nv_bfloat162 h = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
v[2 * i] = __bfloat162float(h.x);
v[2 * i + 1] = __bfloat162float(h.y);
}
}
__device__ __forceinline__ void store8_bf16(__nv_bfloat16* p, const float* v) {
uint32_t w[4];
#pragma unroll
for (int i = 0; i < 4; i++) {
__nv_bfloat162 h = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
w[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(p) = make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ void store8_f32(float* p, const float* v) {
reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

template <int NTHR>
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
__syncthreads();
if (lane == 0) red[warp] = v;
__syncthreads();
float s = lane < NTHR / 32 ? red[lane] : 0.f;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
return s;
}

template <typename TIN>
__device__ __forceinline__ void load_row16(const TIN* in, size_t pstride, int ncols, int t, int n, float* v) {
float u[16][8];
#pragma unroll
for (int k = 0; k < 16; k++) load8<TIN>(in + k * pstride + (size_t)t * ncols + n, u[k]);
#pragma unroll
for (int i = 0; i < 8; i++) {
float a = 0.f;
#pragma unroll
for (int k = 0; k < 16; k++) a += u[k][i];
v[i] = a;
}
}

template <typename TIN>
__device__ __forceinline__ void load_row(const TIN* in, int nparts, size_t pstride, int ncols, int t, int n, float* v) {
#pragma unroll
for (int i = 0; i < 8; i++) v[i] = 0.f;
if (n >= ncols) return;
for (int p = 0; p < nparts; p++) {
float u[8];
load8<TIN>(in + p * pstride + (size_t)t * ncols + n, u);
#pragma unroll
for (int i = 0; i < 8; i++) v[i] += u[i];
}
}

template <int NTHR>
__device__ __forceinline__ float4 block_sum4(float4 v, float4* red) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
v.x += __shfl_xor_sync(0xffffffffu, v.x, o);
v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
v.z += __shfl_xor_sync(0xffffffffu, v.z, o);
v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
}
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
if (lane == 0) red[warp] = v;
__syncthreads();
float4 s = lane < NTHR / 32 ? red[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
s.x += __shfl_xor_sync(0xffffffffu, s.x, o);
s.y += __shfl_xor_sync(0xffffffffu, s.y, o);
s.z += __shfl_xor_sync(0xffffffffu, s.z, o);
s.w += __shfl_xor_sync(0xffffffffu, s.w, o);
}
return s;
}

constexpr int CLUSTER = 8;

template <int NTHR, int CL>
__device__ __forceinline__ float cluster_sum(float v, float* red, float* slot) {
v = block_sum<NTHR>(v, red);
if constexpr (CL == 1) return v;
cg::cluster_group cluster = cg::this_cluster();
if (threadIdx.x == 0) *slot = v;
cluster.sync();
float s = 0.f;
#pragma unroll
for (int r = 0; r < CL; r++) s += *cluster.map_shared_rank(slot, r);
cluster.sync();
return s;
}

#define BND_PUSH 1
static_assert(!(BND_PUSH && BND_WARM), "BND_PUSH reduces once a launch");
#define BND_SLOT(T) PushSlots<CL>

template <int CL>
struct PushSlots {
float4 v[CL];
uint64_t bar;
};

template <int CL>
__device__ __forceinline__ void push_init(PushSlots<CL>* p) {
if constexpr (CL > 1) {
if (threadIdx.x == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"((uint32_t)__cvta_generic_to_shared(&p->bar)));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}
}

template <int CL>
__device__ __forceinline__ float4 push_sum(float4 v, PushSlots<CL>* p) {
const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&p->bar);
if (threadIdx.x == 0) {
uint32_t me;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(me));
const uint32_t sl = (uint32_t)__cvta_generic_to_shared(&p->v[0]) + 16 * me;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(16 * CL) : "memory");
#pragma unroll
for (int r = 0; r < CL; r++) {
uint32_t rs, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rs) : "r"(sl), "r"(r));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(r));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(rs), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
}
}
asm volatile("{\n.reg .pred p;\nPW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra PW_%=;\n}\n"
:: "r"(bar) : "memory");
float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int r = 0; r < CL; r++) {
const float4 o = p->v[r];
s.x += o.x; s.y += o.y; s.z += o.z; s.w += o.w;
}
return s;
}

template <int NTHR, int CL>
__device__ __forceinline__ float cluster_sum(float v, float* red, PushSlots<CL>* p) {
v = block_sum<NTHR>(v, red);
if constexpr (CL == 1) return v;
return push_sum<CL>(make_float4(v, 0.f, 0.f, 0.f), p).x;
}

template <int NTHR, int CL>
__device__ __forceinline__ float4 cluster_sum4(float4 v, float4* red, float4* slot) {
v = block_sum4<NTHR>(v, red);
if constexpr (CL == 1) return v;
cg::cluster_group cluster = cg::this_cluster();
if (threadIdx.x == 0) *slot = v;
cluster.sync();
float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int r = 0; r < CL; r++) {
const float4 o = *cluster.map_shared_rank(slot, r);
s.x += o.x; s.y += o.y; s.z += o.z; s.w += o.w;
}
return s;
}

template <int NTHR, int CL>
__device__ __forceinline__ float4 cluster_sum4(float4 v, float4* red, PushSlots<CL>* p) {
v = block_sum4<NTHR>(v, red);
if constexpr (CL == 1) return v;
return push_sum<CL>(v, p);
}

template <typename TIN, int CL, int TL = 0>
__global__ void __launch_bounds__(128 * CLUSTER / CL) attn_boundary_kernel(
const TIN* __restrict__ a, int nparts, size_t pstride, const float* __restrict__ stream,
const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ w1p,
float* __restrict__ s1_out, __nv_bfloat16* __restrict__ h_out, float* __restrict__ h32_out) {
constexpr int H = 8192;
__shared__ float4 red[32];
__shared__ BND_SLOT(float4) slot;
const int t = blockIdx.x / CL, r = blockIdx.x % CL, n = r * (H / CL) + threadIdx.x * 8;
if constexpr (TL == 0) PDL_TRIGGER();
KT_START();
float al[8], be[8], w[8], sv[8];
load8<float>(alpha + n, al);
load8<float>(beta + n, be);
load8<float>(w1p + n, w);
load8<float>(stream + (size_t)t * H + n, sv);
push_init<CL>(&slot);
#pragma unroll 1
for (int pass = BND_WARM ? 0 : 1; pass < 2; pass++) {
const bool dry = pass == 0;
if (!dry) {
PDL_WAIT();
KT_WAITED(0);
}
float av[8];
if (BND_P16 && nparts == 16) load_row16<TIN>(a, pstride, H, t, n, av);
else load_row<TIN>(a, nparts, pstride, H, t, n, av);
float4 sums = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int i = 0; i < 8; i++) {
const float u = al[i] * sv[i], x = be[i] * av[i];
sums.x += av[i] * av[i];
sums.y += u * u;
sums.z += u * x;
sums.w += x * x;
}
if constexpr (TL == 1) PDL_TRIGGER();
if (!dry) KT_PH(20);
sums = cluster_sum4<128 * CLUSTER / CL, CL>(sums, red, &slot);
if (!dry) KT_PH(21);
const float ra = rsqrtf(sums.x / H + 1e-8f);
const float rs = rsqrtf((sums.y + 2.f * ra * sums.z + ra * ra * sums.w) / H + 1e-5f);
float s1[8], h[8];
#pragma unroll
for (int i = 0; i < 8; i++) {
s1[i] = al[i] * sv[i] + be[i] * av[i] * ra;
h[i] = s1[i] * rs * w[i];
}
if (!dry) {
store8_f32(s1_out + (size_t)t * H + n, s1);
store8_bf16(h_out + (size_t)t * H + n, h);
if (h32_out) store8_f32(h32_out + (size_t)t * H + n, h);
KT_PH(22);
}
}
KT_END(0);
}

template <typename TIN, int CL>
__global__ void __launch_bounds__(64 * CLUSTER / CL) pre_expert_kernel(
const TIN* __restrict__ p, int nparts, size_t pstride, int rstride, const float* __restrict__ w2p,
__nv_bfloat16* __restrict__ x) {
constexpr int D = 4096;
__shared__ float red[32];
__shared__ BND_SLOT(float) slot;
const int t = blockIdx.x / CL, r = blockIdx.x % CL, n = r * (D / CL) + threadIdx.x * 8;
PDL_TRIGGER();
KT_START();
float w[8];
load8<float>(w2p + n, w);
push_init<CL>(&slot);
#pragma unroll 1
for (int pass = BND_WARM ? 0 : 1; pass < 2; pass++) {
const bool dry = pass == 0;
if (!dry) {
PDL_WAIT();
KT_WAITED(1);
}
float v[8];
load_row<TIN>(p, nparts, pstride, rstride, t, n, v);
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += v[i] * v[i];
const float rr = rsqrtf(cluster_sum<64 * CLUSTER / CL, CL>(ss, red, &slot) / D + 1e-5f);
#pragma unroll
for (int i = 0; i < 8; i++) v[i] *= rr * w[i];
if (!dry) store8_bf16(x + (size_t)t * D + n, v);
}
KT_END(1);
}

template <typename TIN, int CL>
__global__ void __launch_bounds__(64 * CLUSTER / CL) pre_expert_scp_kernel(
const TIN* __restrict__ p, int nparts, size_t pstride, int rstride, const float* __restrict__ w2p,
int* tags, __nv_bfloat16* __restrict__ X, int RP, int wk) {
constexpr int D = 4096, KCHX = D / 64;
__shared__ float red[32];
__shared__ BND_SLOT(float) slot;
__shared__ int s_rt[8];
const int t = blockIdx.x / CL, r = blockIdx.x % CL, n = r * (D / CL) + threadIdx.x * 8;
PDL_TRIGGER();
float w[8];
load8<float>(w2p + n, w);
push_init<CL>(&slot);
PDL_WAIT();
float v[8];
load_row<TIN>(p, nparts, pstride, rstride, t, n, v);
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += v[i] * v[i];
const float rr = rsqrtf(cluster_sum<64 * CLUSTER / CL, CL>(ss, red, &slot) / D + 1e-5f);
#pragma unroll
for (int i = 0; i < 8; i++) v[i] *= rr * w[i];
uint32_t u[4];
#pragma unroll
for (int m = 0; m < 4; m++) {
const __nv_bfloat162 h2 = __floats2bfloat162_rn(v[2 * m], v[2 * m + 1]);
u[m] = *reinterpret_cast<const uint32_t*>(&h2);
}
if (threadIdx.x < 8) {
const int* tp = tags + t * 8 + threadIdx.x;
int tv;
for (;;) {
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(tv) : "l"(tp) : "memory");
if (tv) break;
__nanosleep(32);
}
s_rt[threadIdx.x] = tv - 2;
}
__syncthreads();
const int kc = n >> 6, c = (n >> 3) & 7, chk = KCHX / wk;
#pragma unroll
for (int j = 0; j < 8; j++) {
const int rt = s_rt[j];
if (rt < 0) continue;
*reinterpret_cast<uint4*>(X + (((size_t)(kc % chk) * RP + rt) * wk + kc / chk) * 64 + ((c ^ (rt & 7)) << 3)) =
make_uint4(u[0], u[1], u[2], u[3]);
}
}

template <typename TIN, int CL>
__global__ void __launch_bounds__(128 * CLUSTER / CL) ffn_boundary_kernel(
const TIN* __restrict__ f, int nparts, size_t pstride, int ncols, const float* __restrict__ s1,
const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ w3p,
const float* __restrict__ w4p, float* __restrict__ s2_out, __nv_bfloat16* __restrict__ out, int s1_pre) {
constexpr int H = 8192;
__shared__ float4 red[32];
__shared__ BND_SLOT(float4) slot;
const int t = blockIdx.x / CL, r = blockIdx.x % CL, n = r * (H / CL) + threadIdx.x * 8;
PDL_TRIGGER();
KT_START();
float fv[8], sv[8], w[8], w4[8], al[8], be[8];
load8<float>(w3p + n, w);
load8<float>(w4p + n, w4);
load8<float>(alpha + n, al);
load8<float>(beta + n, be);
if (s1_pre) {
const float4 a = __ldcg(reinterpret_cast<const float4*>(s1 + (size_t)t * H + n));
const float4 b = __ldcg(reinterpret_cast<const float4*>(s1 + (size_t)t * H + n) + 1);
sv[0] = a.x; sv[1] = a.y; sv[2] = a.z; sv[3] = a.w; sv[4] = b.x; sv[5] = b.y; sv[6] = b.z; sv[7] = b.w;
}
push_init<CL>(&slot);
#pragma unroll 1
for (int pass = BND_WARM ? 0 : 1; pass < 2; pass++) {
const bool dry = pass == 0;
if (!dry) {
PDL_WAIT();
KT_WAITED(2);
}
if (FB_P4 && nparts == 4 && n < ncols) {
float u[4][8];
#pragma unroll
for (int p = 0; p < 4; p++) load8<TIN>(f + p * pstride + (size_t)t * ncols + n, u[p]);
#pragma unroll
for (int i = 0; i < 8; i++) fv[i] = ((u[0][i] + u[1][i]) + u[2][i]) + u[3][i];
} else {
load_row<TIN>(f, nparts, pstride, ncols, t, n, fv);
}
if (!s1_pre) load8<float>(s1 + (size_t)t * H + n, sv);
float4 sums = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int i = 0; i < 8; i++) {
fv[i] *= w[i];
const float u = al[i] * sv[i], x = be[i] * fv[i];
sums.x += fv[i] * fv[i];
sums.y += u * u;
sums.z += u * x;
sums.w += x * x;
}
sums = cluster_sum4<128 * CLUSTER / CL, CL>(sums, red, &slot);
const float rf = rsqrtf(sums.x / H + 1e-8f);
const float r2 = rsqrtf((sums.y + 2.f * rf * sums.z + rf * rf * sums.w) / H + 1e-5f);
float s2[8], o[8];
#pragma unroll
for (int i = 0; i < 8; i++) {
s2[i] = al[i] * sv[i] + be[i] * fv[i] * rf;
o[i] = s2[i] * r2 * w4[i];
}
if (!dry) {
store8_f32(s2_out + (size_t)t * H + n, s2);
store8_bf16(out + (size_t)t * H + n, o);
}
}
KT_END(2);
}

#define BND_RC_NT 512
__device__ __forceinline__ float4 ldbf4(const __nv_bfloat16* p) {
const uint2 r = __ldcg(reinterpret_cast<const uint2*>(p));
const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void stbf4(__nv_bfloat16* p, float a, float b, float c, float d) {
const __nv_bfloat162 x = __floats2bfloat162_rn(a, b), y = __floats2bfloat162_rn(c, d);
*reinterpret_cast<uint2*>(p) = make_uint2(*reinterpret_cast<const uint32_t*>(&x), *reinterpret_cast<const uint32_t*>(&y));
}
static int g_ab_pw = 0;
void set_ab_pw(int64_t v) { g_ab_pw = (int)v; }
template <int NT, int PW>
__global__ void __launch_bounds__(NT, 1) attn_boundary_pw(
const __nv_bfloat16* __restrict__ a, const float* __restrict__ stream, const float* __restrict__ alpha,
const float* __restrict__ beta, const float* __restrict__ w1p, float* __restrict__ s1_out,
__nv_bfloat16* __restrict__ h_out, int T) {
constexpr int H = 8192, C = H / 4 / NT;
__shared__ float4 red[NT / 32];
PDL_TRIGGER();
const int t = blockIdx.x;
float4 sv[C], av[C], al[C], be[C], wv[C];
#pragma unroll
for (int c = 0; c < C; c++) {
al[c] = __ldca(reinterpret_cast<const float4*>(alpha) + threadIdx.x + NT * c);
be[c] = __ldca(reinterpret_cast<const float4*>(beta) + threadIdx.x + NT * c);
wv[c] = __ldca(reinterpret_cast<const float4*>(w1p) + threadIdx.x + NT * c);
if (PW >= 2) sv[c] = __ldcg(reinterpret_cast<const float4*>(stream + (size_t)t * H) + threadIdx.x + NT * c);
}
PDL_WAIT();
#pragma unroll
for (int c = 0; c < C; c++) {
if (PW < 2) sv[c] = __ldcg(reinterpret_cast<const float4*>(stream + (size_t)t * H) + threadIdx.x + NT * c);
av[c] = ldbf4(a + (size_t)t * H + (threadIdx.x + NT * c) * 4);
}
float4 sums = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < C; c++) {
const float* S = &sv[c].x;
const float* A = &av[c].x;
const float* AL = &al[c].x;
const float* BE = &be[c].x;
#pragma unroll
for (int i = 0; i < 4; i++) {
const float u = AL[i] * S[i], x = BE[i] * A[i];
sums.x += A[i] * A[i];
sums.y += u * u;
sums.z += u * x;
sums.w += x * x;
}
}
sums = block_sum4<NT>(sums, red);
const float ra = rsqrtf(sums.x / H + 1e-8f);
const float rs = rsqrtf((sums.y + 2.f * ra * sums.z + ra * ra * sums.w) / H + 1e-5f);
#pragma unroll
for (int c = 0; c < C; c++) {
const int n = (threadIdx.x + NT * c) * 4;
const float4 w = wv[c];
const float* S = &sv[c].x;
const float* A = &av[c].x;
const float* AL = &al[c].x;
const float* BE = &be[c].x;
float s1[4];
#pragma unroll
for (int i = 0; i < 4; i++) s1[i] = AL[i] * S[i] + BE[i] * A[i] * ra;
*reinterpret_cast<float4*>(s1_out + (size_t)t * H + n) = make_float4(s1[0], s1[1], s1[2], s1[3]);
stbf4(h_out + (size_t)t * H + n, s1[0] * rs * w.x, s1[1] * rs * w.y, s1[2] * rs * w.z, s1[3] * rs * w.w);
}
}

static int g_ab_p2 = 0;
void set_ab_p2(int64_t v) { g_ab_p2 = (int)v; }
template <int NT>
__global__ void __launch_bounds__(NT, 1) attn_boundary_p2(
const __nv_bfloat16* __restrict__ a, const float* __restrict__ stream, const float* __restrict__ alpha,
const float* __restrict__ beta, const float* __restrict__ w1p, float* __restrict__ s1_out,
__nv_bfloat16* __restrict__ h_out, int T) {
constexpr int H = 8192, C = H / 4 / NT;
extern __shared__ __align__(128) float ss[];
__shared__ __align__(8) uint64_t mbar;
__shared__ float4 red0[NT / 32], red1[NT / 32];
PDL_TRIGGER();
const int t0 = blockIdx.x, t1 = blockIdx.x + gridDim.x;
const bool two = t1 < T;
const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
auto copy_s = [&]() {
const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(ss));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"((two ? 2 : 1) * H * 4) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(stream + (size_t)t0 * H), "r"(H * 4), "r"(bar) : "memory");
if (two)
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst + H * 4), "l"(stream + (size_t)t1 * H), "r"(H * 4), "r"(bar) : "memory");
};
if (threadIdx.x == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
copy_s();
}
float4 av0[C], av1[C], al[C], be[C], wv[C];
#pragma unroll
for (int c = 0; c < C; c++) {
al[c] = __ldca(reinterpret_cast<const float4*>(alpha) + threadIdx.x + NT * c);
be[c] = __ldca(reinterpret_cast<const float4*>(beta) + threadIdx.x + NT * c);
wv[c] = __ldca(reinterpret_cast<const float4*>(w1p) + threadIdx.x + NT * c);
}
__syncthreads();
PDL_WAIT();
#pragma unroll
for (int c = 0; c < C; c++) {
av0[c] = ldbf4(a + (size_t)t0 * H + (threadIdx.x + NT * c) * 4);
av1[c] = two ? ldbf4(a + (size_t)t1 * H + (threadIdx.x + NT * c) * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
}
asm volatile("{\n.reg .pred p;\nP2W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra P2W_%=;\n}\n"
:: "r"(bar) : "memory");
const float4* sv0 = reinterpret_cast<const float4*>(ss);
const float4* sv1 = sv0 + H / 4;
float4 sums0 = make_float4(0.f, 0.f, 0.f, 0.f), sums1 = sums0;
#pragma unroll
for (int c = 0; c < C; c++) {
const float4 s0 = sv0[threadIdx.x + NT * c], s1v = sv1[threadIdx.x + NT * c];
const float* AL = &al[c].x;
const float* BE = &be[c].x;
const float* S0 = &s0.x;
const float* A0 = &av0[c].x;
const float* S1 = &s1v.x;
const float* A1 = &av1[c].x;
#pragma unroll
for (int i = 0; i < 4; i++) {
const float u = AL[i] * S0[i], x = BE[i] * A0[i];
sums0.x += A0[i] * A0[i];
sums0.y += u * u;
sums0.z += u * x;
sums0.w += x * x;
}
#pragma unroll
for (int i = 0; i < 4; i++) {
const float u = AL[i] * S1[i], x = BE[i] * A1[i];
sums1.x += A1[i] * A1[i];
sums1.y += u * u;
sums1.z += u * x;
sums1.w += x * x;
}
}
sums0 = block_sum4<NT>(sums0, red0);
sums1 = block_sum4<NT>(sums1, red1);
#pragma unroll
for (int r = 0; r < 2; r++) {
if (r == 1 && !two) break;
const float4 sm = r ? sums1 : sums0;
const int t = r ? t1 : t0;
const float4* sv = r ? sv1 : sv0;
const float ra = rsqrtf(sm.x / H + 1e-8f);
const float rs = rsqrtf((sm.y + 2.f * ra * sm.z + ra * ra * sm.w) / H + 1e-5f);
#pragma unroll
for (int c = 0; c < C; c++) {
const int n = (threadIdx.x + NT * c) * 4;
const float4 w = wv[c];
const float4 s4 = sv[threadIdx.x + NT * c];
const float* S = &s4.x;
const float* A = r ? &av1[c].x : &av0[c].x;
const float* AL = &al[c].x;
const float* BE = &be[c].x;
float s1[4];
#pragma unroll
for (int i = 0; i < 4; i++) s1[i] = __fmaf_rn(__fmul_rn(BE[i], A[i]), ra, __fmul_rn(AL[i], S[i]));
*reinterpret_cast<float4*>(s1_out + (size_t)t * H + n) = make_float4(s1[0], s1[1], s1[2], s1[3]);
stbf4(h_out + (size_t)t * H + n, s1[0] * rs * w.x, s1[1] * rs * w.y, s1[2] * rs * w.z, s1[3] * rs * w.w);
}
}
}

template <int NT, int PW>
__global__ void __launch_bounds__(NT, 1) attn_boundary_pw_r(
const __nv_bfloat16* __restrict__ a, const float* __restrict__ stream, const float* __restrict__ alpha,
const float* __restrict__ beta, const float* __restrict__ w1p, float* __restrict__ ra_out,
__nv_bfloat16* __restrict__ h_out, int T) {
constexpr int H = 8192, C = H / 4 / NT;
__shared__ float4 red[NT / 32];
PDL_TRIGGER();
const int t = blockIdx.x;
float4 sv[C], av[C], al[C], be[C], wv[C];
#pragma unroll
for (int c = 0; c < C; c++) {
al[c] = __ldca(reinterpret_cast<const float4*>(alpha) + threadIdx.x + NT * c);
be[c] = __ldca(reinterpret_cast<const float4*>(beta) + threadIdx.x + NT * c);
wv[c] = __ldca(reinterpret_cast<const float4*>(w1p) + threadIdx.x + NT * c);
if (PW >= 2) sv[c] = __ldcg(reinterpret_cast<const float4*>(stream + (size_t)t * H) + threadIdx.x + NT * c);
}
PDL_WAIT();
#pragma unroll
for (int c = 0; c < C; c++) {
if (PW < 2) sv[c] = __ldcg(reinterpret_cast<const float4*>(stream + (size_t)t * H) + threadIdx.x + NT * c);
av[c] = ldbf4(a + (size_t)t * H + (threadIdx.x + NT * c) * 4);
}
float4 sums = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < C; c++) {
const float* S = &sv[c].x;
const float* A = &av[c].x;
const float* AL = &al[c].x;
const float* BE = &be[c].x;
#pragma unroll
for (int i = 0; i < 4; i++) {
const float u = AL[i] * S[i], x = BE[i] * A[i];
sums.x += A[i] * A[i];
sums.y += u * u;
sums.z += u * x;
sums.w += x * x;
}
}
sums = block_sum4<NT>(sums, red);
const float ra = rsqrtf(sums.x / H + 1e-8f);
const float rs = rsqrtf((sums.y + 2.f * ra * sums.z + ra * ra * sums.w) / H + 1e-5f);
if (threadIdx.x == 0) ra_out[t] = ra;
#pragma unroll
for (int c = 0; c < C; c++) {
const int n = (threadIdx.x + NT * c) * 4;
const float4 w = wv[c];
const float* S = &sv[c].x;
const float* A = &av[c].x;
const float* AL = &al[c].x;
const float* BE = &be[c].x;
float s1[4];
#pragma unroll
for (int i = 0; i < 4; i++) s1[i] = __fmaf_rn(__fmul_rn(BE[i], A[i]), ra, __fmul_rn(AL[i], S[i]));
stbf4(h_out + (size_t)t * H + n, s1[0] * rs * w.x, s1[1] * rs * w.y, s1[2] * rs * w.z, s1[3] * rs * w.w);
}
}

#define FRC 1
__device__ __forceinline__ float4 bf4(uint2 r) {
const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
return make_float4(a.x, a.y, b.x, b.y);
}
struct FrcVec {
float4 w3[4], al[4], be[4], w4[4];
};
__device__ __forceinline__ void frc_vec(FrcVec& v, const float* w3p, const float* alpha, const float* beta,
const float* w4p, int x) {
#pragma unroll
for (int c = 0; c < 4; c++) {
v.w3[c] = __ldca(reinterpret_cast<const float4*>(w3p) + x + 512 * c);
v.al[c] = __ldca(reinterpret_cast<const float4*>(alpha) + x + 512 * c);
v.be[c] = __ldca(reinterpret_cast<const float4*>(beta) + x + 512 * c);
v.w4[c] = __ldca(reinterpret_cast<const float4*>(w4p) + x + 512 * c);
}
}
template <int N, bool ROWS>
__device__ __forceinline__ void frc_init(uint32_t bs) {
if (threadIdx.x == 0) {
#pragma unroll
for (int r = 0; r < (ROWS ? 2 * N : N); r++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bs + 8 * r));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
for (int r = 0; r < N; r++)
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bs + 8 * r), "r"(256) : "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void frc_wait(uint32_t b) {
asm volatile("{\n.reg .pred p;\nFW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra FW_%=;\n}\n"
:: "r"(b) : "memory");
}
__device__ __forceinline__ float4 frc_sums(const float4* sv, const uint2* fr, const FrcVec& v) {
float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < 4; c++) {
const float4 fv = bf4(fr[c]);
const float F0[4] = {fv.x, fv.y, fv.z, fv.w};
const float* W3 = &v.w3[c].x;
const float* S = &sv[c].x;
const float* AL = &v.al[c].x;
const float* BE = &v.be[c].x;
#pragma unroll
for (int i = 0; i < 4; i++) {
const float F = __fmul_rn(F0[i], W3[i]), u = __fmul_rn(AL[i], S[i]), xx = __fmul_rn(BE[i], F);
s.x = __fmaf_rn(F, F, s.x);
s.y = __fmaf_rn(u, u, s.y);
s.z = __fmaf_rn(u, xx, s.z);
s.w = __fmaf_rn(xx, xx, s.w);
}
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
s.x += __shfl_xor_sync(0xffffffffu, s.x, o);
s.y += __shfl_xor_sync(0xffffffffu, s.y, o);
s.z += __shfl_xor_sync(0xffffffffu, s.z, o);
s.w += __shfl_xor_sync(0xffffffffu, s.w, o);
}
return s;
}
__device__ __forceinline__ void frc_push(float4 s, float4* leaf, int m, uint32_t bar) {
const int lane = threadIdx.x & 31;
if (lane < 2) {
uint32_t rs, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rs) : "r"((uint32_t)__cvta_generic_to_shared(leaf + m)), "r"(lane));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(lane));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(rs), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w), "r"(rb) : "memory");
}
}
__device__ __forceinline__ void frc_out(const float4* sv, const uint2* fr, const FrcVec& v, const float4* leaf, int x,
float* __restrict__ s2_out, __nv_bfloat16* __restrict__ out) {
constexpr int H = 8192;
const int lane = threadIdx.x & 31;
float4 s = lane < 16 ? leaf[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
s.x += __shfl_xor_sync(0xffffffffu, s.x, o);
s.y += __shfl_xor_sync(0xffffffffu, s.y, o);
s.z += __shfl_xor_sync(0xffffffffu, s.z, o);
s.w += __shfl_xor_sync(0xffffffffu, s.w, o);
}
const float rf = rsqrtf(s.x / H + 1e-8f);
const float r2 = rsqrtf((s.y + 2.f * rf * s.z + rf * rf * s.w) / H + 1e-5f);
#pragma unroll
for (int c = 0; c < 4; c++) {
const int n = (x + 512 * c) * 4;
const float4 fv = bf4(fr[c]);
const float F0[4] = {fv.x, fv.y, fv.z, fv.w};
const float* W3 = &v.w3[c].x;
const float* S = &sv[c].x;
const float* AL = &v.al[c].x;
const float* BE = &v.be[c].x;
const float* W4 = &v.w4[c].x;
float o2[4], ob[4];
#pragma unroll
for (int i = 0; i < 4; i++) {
const float F = __fmul_rn(F0[i], W3[i]), u = __fmul_rn(AL[i], S[i]), xx = __fmul_rn(BE[i], F);
o2[i] = __fmaf_rn(xx, rf, u);
ob[i] = __fmul_rn(__fmul_rn(o2[i], r2), W4[i]);
}
*reinterpret_cast<float4*>(s2_out + n) = make_float4(o2[0], o2[1], o2[2], o2[3]);
stbf4(out + n, ob[0], ob[1], ob[2], ob[3]);
}
}

__global__ void __launch_bounds__(256, 1) ffn_boundary_cl(
const __nv_bfloat16* __restrict__ f, const float* __restrict__ s1, const float* __restrict__ alpha,
const float* __restrict__ beta, const float* __restrict__ w3p, const float* __restrict__ w4p,
float* __restrict__ s2_out, __nv_bfloat16* __restrict__ out, int T) {
constexpr int H = 8192;
__shared__ float4 leaf[2][16];
__shared__ __align__(8) uint64_t bar[2];
PDL_TRIGGER();
KT_START();
uint32_t rk;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rk));
const int m = 8 * rk + (threadIdx.x >> 5), x = 32 * m + (threadIdx.x & 31), row0 = blockIdx.x / 2 * 2;
const uint32_t bs = (uint32_t)__cvta_generic_to_shared(&bar[0]);
frc_init<2, false>(bs);
FrcVec v;
frc_vec(v, w3p, alpha, beta, w4p, x);
uint32_t fd = 0;
if (threadIdx.x < 128 && row0 + (threadIdx.x >> 6) < T) {
const int q = threadIdx.x & 63;
asm volatile("ld.global.cg.L2::256B.b32 %0, [%1];" : "=r"(fd)
: "l"(s1 + (size_t)(row0 + (threadIdx.x >> 6)) * H + 1024 * rk + 2048 * (q >> 4) + 64 * (q & 15))
: "memory");
}
PDL_WAIT();
KT_WAITED(2);
float4 sv[2][4];
uint2 fr[2][4];
#pragma unroll
for (int j = 0; j < 2; j++) {
const int t = row0 + j;
#pragma unroll
for (int c = 0; c < 4; c++) {
sv[j][c] = t < T ? __ldcg(reinterpret_cast<const float4*>(s1 + (size_t)t * H) + x + 512 * c) : make_float4(0.f, 0.f, 0.f, 0.f);
fr[j][c] = t < T ? __ldcg(reinterpret_cast<const uint2*>(f + (size_t)t * H) + x + 512 * c) : make_uint2(0u, 0u);
}
}
const float4 a = frc_sums(sv[0], fr[0], v);
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
frc_push(a, leaf[0], m, bs);
frc_push(frc_sums(sv[1], fr[1], v), leaf[1], m, bs + 8);
#pragma unroll
for (int j = 0; j < 2; j++) {
frc_wait(bs + 8 * j);
if (row0 + j < T) frc_out(sv[j], fr[j], v, leaf[j], x, s2_out + (size_t)(row0 + j) * H, out + (size_t)(row0 + j) * H);
}
if (T < 0) s2_out[threadIdx.x] = __uint_as_float(fd);
KT_END(2);
}
__global__ void __launch_bounds__(256, 1) ffn_boundary_ct(
const __nv_bfloat16* __restrict__ f, const float* __restrict__ s1, const float* __restrict__ alpha,
const float* __restrict__ beta, const float* __restrict__ w3p, const float* __restrict__ w4p,
float* __restrict__ s2_out, __nv_bfloat16* __restrict__ out, int T, int rc) {
constexpr int H = 8192, RB = 24576;
extern __shared__ __align__(128) unsigned char frc_sm[];
__shared__ float4 leaf[4][16];
__shared__ __align__(8) uint64_t bar[8];
PDL_TRIGGER();
KT_START();
uint32_t rk;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rk));
const int m = 8 * rk + (threadIdx.x >> 5), x = 32 * m + (threadIdx.x & 31), xl = x - 256 * rk;
const int row0 = blockIdx.x / 2 * rc, nr = min(rc, T - row0);
const uint32_t bs = (uint32_t)__cvta_generic_to_shared(&bar[0]), sb = (uint32_t)__cvta_generic_to_shared(frc_sm);
frc_init<4, true>(bs);
__syncthreads();
FrcVec v;
frc_vec(v, w3p, alpha, beta, w4p, x);
PDL_WAIT();
KT_WAITED(2);
if (threadIdx.x == 0) {
for (int r = 0; r < nr; r++) {
const uint32_t b = bs + 32 + 8 * r;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(RB) : "memory");
const size_t o = (size_t)(row0 + r) * H + 1024 * rk;
#pragma unroll
for (int c = 0; c < 4; c++) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(sb + r * RB + 4096 * c), "l"(s1 + o + 2048 * c), "r"(4096), "r"(b) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(sb + r * RB + 16384 + 2048 * c), "l"(f + o + 2048 * c), "r"(2048), "r"(b) : "memory");
}
}
}
auto row = [&](int r, float4* sv, uint2* fr) {
frc_wait(bs + 32 + 8 * r);
#pragma unroll
for (int c = 0; c < 4; c++) {
sv[c] = reinterpret_cast<const float4*>(frc_sm + r * RB + 4096 * c)[xl];
fr[c] = reinterpret_cast<const uint2*>(frc_sm + r * RB + 16384 + 2048 * c)[xl];
}
};
for (int i = 0; i <= nr; i++) {
if (i < nr) {
float4 sv[4];
uint2 fr[4];
row(i, sv, fr);
const float4 a = frc_sums(sv, fr, v);
if (i == 0) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
frc_push(a, leaf[i], m, bs + 8 * i);
}
if (i > 0) {
float4 sv[4];
uint2 fr[4];
row(i - 1, sv, fr);
frc_wait(bs + 8 * (i - 1));
const size_t t = row0 + i - 1;
frc_out(sv, fr, v, leaf[i - 1], x, s2_out + t * H, out + t * H);
}
}
KT_END(2);
}
__device__ __forceinline__ void frc_s1(float4* sv, const uint2* ar, const float4* al1, const float4* be1, float ra) {
#pragma unroll
for (int c = 0; c < 4; c++) {
const float4 av = bf4(ar[c]);
const float A[4] = {av.x, av.y, av.z, av.w};
float* S = &sv[c].x;
const float* AL = &al1[c].x;
const float* BE = &be1[c].x;
#pragma unroll
for (int i = 0; i < 4; i++) S[i] = __fmaf_rn(__fmul_rn(BE[i], A[i]), ra, __fmul_rn(AL[i], S[i]));
}
}
__global__ void __launch_bounds__(256, 1) ffn_boundary_cl_r(
const __nv_bfloat16* __restrict__ f, const float* __restrict__ stream, const __nv_bfloat16* __restrict__ a,
const float* __restrict__ ra, const float* __restrict__ alpha1, const float* __restrict__ beta1,
const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ w3p,
const float* __restrict__ w4p, float* __restrict__ s2_out, __nv_bfloat16* __restrict__ out, int T) {
constexpr int H = 8192;
__shared__ float4 leaf[2][16];
__shared__ __align__(8) uint64_t bar[2];
PDL_TRIGGER();
uint32_t rk;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rk));
const int m = 8 * rk + (threadIdx.x >> 5), x = 32 * m + (threadIdx.x & 31), row0 = blockIdx.x / 2 * 2;
const uint32_t bs = (uint32_t)__cvta_generic_to_shared(&bar[0]);
frc_init<2, false>(bs);
FrcVec v;
frc_vec(v, w3p, alpha, beta, w4p, x);
float4 al1[4], be1[4];
#pragma unroll
for (int c = 0; c < 4; c++) {
al1[c] = __ldca(reinterpret_cast<const float4*>(alpha1) + x + 512 * c);
be1[c] = __ldca(reinterpret_cast<const float4*>(beta1) + x + 512 * c);
}
uint32_t fd = 0;
if (threadIdx.x < 192 && row0 + (threadIdx.x < 64 ? threadIdx.x >> 5 : (threadIdx.x - 64) >> 6) < T) {
const int q = threadIdx.x & 63;
const char* p = threadIdx.x < 64
? reinterpret_cast<const char*>(a + (size_t)(row0 + (threadIdx.x >> 5)) * H + 1024 * rk + 2048 * ((q & 31) >> 3) + 128 * (q & 7))
: reinterpret_cast<const char*>(stream + (size_t)(row0 + ((threadIdx.x - 64) >> 6)) * H + 1024 * rk + 2048 * (q >> 4) + 64 * (q & 15));
asm volatile("ld.global.cg.L2::256B.b32 %0, [%1];" : "=r"(fd) : "l"(p) : "memory");
}
PDL_WAIT();
float4 sv[2][4];
uint2 fr[2][4], ar[2][4];
float rr[2];
#pragma unroll
for (int j = 0; j < 2; j++) {
const int t = row0 + j;
rr[j] = t < T ? __ldcg(ra + t) : 0.f;
#pragma unroll
for (int c = 0; c < 4; c++) {
sv[j][c] = t < T ? __ldcg(reinterpret_cast<const float4*>(stream + (size_t)t * H) + x + 512 * c) : make_float4(0.f, 0.f, 0.f, 0.f);
ar[j][c] = t < T ? __ldcg(reinterpret_cast<const uint2*>(a + (size_t)t * H) + x + 512 * c) : make_uint2(0u, 0u);
fr[j][c] = t < T ? __ldcg(reinterpret_cast<const uint2*>(f + (size_t)t * H) + x + 512 * c) : make_uint2(0u, 0u);
}
}
#pragma unroll
for (int j = 0; j < 2; j++) frc_s1(sv[j], ar[j], al1, be1, rr[j]);
const float4 s0 = frc_sums(sv[0], fr[0], v);
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
frc_push(s0, leaf[0], m, bs);
frc_push(frc_sums(sv[1], fr[1], v), leaf[1], m, bs + 8);
#pragma unroll
for (int j = 0; j < 2; j++) {
frc_wait(bs + 8 * j);
if (row0 + j < T) frc_out(sv[j], fr[j], v, leaf[j], x, s2_out + (size_t)(row0 + j) * H, out + (size_t)(row0 + j) * H);
}
if (T < 0) s2_out[threadIdx.x] = __uint_as_float(fd);
}

template <typename TIN>
__global__ void __launch_bounds__(512, 2) pre_expert_rows(const TIN* __restrict__ p, int nparts, size_t pstride,
int rstride, const float* __restrict__ w2p,
__nv_bfloat16* __restrict__ x, int T) {
constexpr int D = 4096;
__shared__ float red[32];
const int n = threadIdx.x * 8;
PDL_TRIGGER();
KT_START();
float w[8];
load8<float>(w2p + n, w);
PDL_WAIT();
KT_WAITED(1);
int t = blockIdx.x;
float v[8], vn[8];
if (t < T) load_row<TIN>(p, nparts, pstride, rstride, t, n, v);
for (; t < T; t += gridDim.x) {
const int tn = t + gridDim.x;
if (tn < T) load_row<TIN>(p, nparts, pstride, rstride, tn, n, vn);
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += v[i] * v[i];
const float rr = rsqrtf(block_sum<512>(ss, red) / D + 1e-5f);
#pragma unroll
for (int i = 0; i < 8; i++) v[i] *= rr * w[i];
store8_bf16(x + (size_t)t * D + n, v);
#pragma unroll
for (int i = 0; i < 8; i++) v[i] = vn[i];
}
KT_END(1);
}

#define ROWS_T 64
static int sm_count() {
static int n = 0;
if (!n) {
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
}
return n;
}

#define ROWCL_MID 4
#define ROWCL_BIG 8
#define ROWCL_SMALL 8
static int row_cluster(int T) { return T <= 16 ? ROWCL_SMALL : T <= 64 ? ROWCL_MID : ROWCL_BIG; }

#define ROWS(kern, thr8, ...)                                                                                   \
g_csp_next = csp_rows((int)T);                                                                                \
switch (cl) {                                                                                                 \
case 8: launch_pdl(kern<TIN, 8>, dim3(T * 8), dim3(thr8), 0, st, 8, __VA_ARGS__); break;                    \
case 4: launch_pdl(kern<TIN, 4>, dim3(T * 4), dim3(thr8 * 2), 0, st, 4, __VA_ARGS__); break;                \
case 2: launch_pdl(kern<TIN, 2>, dim3(T * 2), dim3(thr8 * 4), 0, st, 2, __VA_ARGS__); break;                \
default: launch_pdl(kern<TIN, 1>, dim3(T), dim3(thr8 * 8), 0, st, 1, __VA_ARGS__); break;                   \
}                                                                                                             \
g_csp_next = 0;

#define DISPATCH(tensor, ...)                                              \
if (tensor.scalar_type() == torch::kFloat32) { using TIN = float; __VA_ARGS__; } \
else { using TIN = __nv_bfloat16; __VA_ARGS__; }

void attn_boundary(torch::Tensor a, int64_t nparts, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
torch::Tensor w1p, torch::Tensor s1, torch::Tensor h, c10::optional<torch::Tensor> h32) {
const int T = stream.size(0), cl = row_cluster(T);
auto st = c10::cuda::getCurrentCUDAStream();
const size_t pstride = (size_t)T * 8192;
float* h32p = h32.has_value() ? h32->data_ptr<float>() : nullptr;
DISPATCH(a, {
const TIN* ap = reinterpret_cast<const TIN*>(a.data_ptr());
auto* hp = reinterpret_cast<__nv_bfloat16*>(h.data_ptr());
if (T > ROWS_T && !h32p) {
constexpr bool bf = std::is_same<TIN, __nv_bfloat16>::value;
TORCH_CHECK(nparts == 1 && bf && T <= 264 && (T <= 132 ? g_ab_pw : g_ab_p2),
"attn_boundary above ROWS_T tokens: BF16 a in one part, at most 264 tokens, OKC_AB_PW (65-132) / "
"OKC_AB_P2 (133-264) on (the _rc / _rows fallbacks were removed)");
auto args = std::make_tuple(reinterpret_cast<const __nv_bfloat16*>(ap), (const float*)stream.data_ptr<float>(),
(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
(const float*)w1p.data_ptr<float>(), s1.data_ptr<float>(), hp, T);
std::apply([&](auto... x) {
if (T > 132) {
auto k = attn_boundary_p2<BND_RC_NT>;
static bool set = false;
if (!set) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 8192 * 4); set = true; }
launch_pdl(k, dim3((T + 1) / 2), dim3(BND_RC_NT), 2 * 8192 * 4, st, 1, x...);
} else if (g_ab_pw >= 2) launch_pdl(attn_boundary_pw<BND_RC_NT, 2>, dim3(T), dim3(BND_RC_NT), 0, st, 1, x...);
else launch_pdl(attn_boundary_pw<BND_RC_NT, 1>, dim3(T), dim3(BND_RC_NT), 0, st, 1, x...);
}, args);
return;
}
ROWS(attn_boundary_kernel, 128, ap, (int)nparts, pstride, (const float*)stream.data_ptr<float>(),
(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(), (const float*)w1p.data_ptr<float>(),
s1.data_ptr<float>(), hp, h32p);
});
}

void pre_expert(torch::Tensor p, int64_t nparts, torch::Tensor w2p, torch::Tensor x, int64_t rstride) {
const int T = x.size(0), cl = row_cluster(T);
auto st = c10::cuda::getCurrentCUDAStream();
DISPATCH(p, {
const TIN* pp = reinterpret_cast<const TIN*>(p.data_ptr());
auto* xp = reinterpret_cast<__nv_bfloat16*>(x.data_ptr());
if (T > ROWS_T) {
launch_pdl(pre_expert_rows<TIN>, dim3(std::min(T, PRE_ROWS_PER_SM * sm_count())), dim3(512), 0, st, 1, pp, (int)nparts,
(size_t)T * rstride, (int)rstride, (const float*)w2p.data_ptr<float>(), xp, T);
return;
}
ROWS(pre_expert_kernel, 64, pp, (int)nparts, (size_t)T * rstride, (int)rstride, (const float*)w2p.data_ptr<float>(), xp);
});
}

void pre_expert_scp(torch::Tensor p, int64_t nparts, torch::Tensor w2p, int64_t rstride, torch::Tensor tags,
torch::Tensor X, int64_t wk, int64_t T_) {
const int T = (int)T_, cl = row_cluster(T);
auto st = c10::cuda::getCurrentCUDAStream();
TORCH_CHECK(T <= 32 && tags.numel() >= 257 && tags.scalar_type() == torch::kInt32, "pre_expert_scp: up to 32 tokens");
DISPATCH(p, {
const TIN* pp = reinterpret_cast<const TIN*>(p.data_ptr());
ROWS(pre_expert_scp_kernel, 64, pp, (int)nparts, (size_t)T * rstride, (int)rstride, (const float*)w2p.data_ptr<float>(),
tags.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(X.data_ptr()), (int)X.size(1), (int)wk);
});
}

void ffn_boundary(torch::Tensor f, int64_t nparts, int64_t ncols, torch::Tensor s1, torch::Tensor alpha,
torch::Tensor beta, torch::Tensor w3p, torch::Tensor w4p, torch::Tensor s2, torch::Tensor out) {
const int T = s1.size(0), cl = row_cluster(T);
auto st = c10::cuda::getCurrentCUDAStream();
DISPATCH(f, {
const TIN* fp = reinterpret_cast<const TIN*>(f.data_ptr());
auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
if (T > ROWS_T) {
constexpr bool bf = std::is_same<TIN, __nv_bfloat16>::value;
TORCH_CHECK(FRC && T <= 256 && nparts == 1 && ncols == 8192 && bf,
"ffn_boundary above ROWS_T tokens: FRC, BF16 f of 8192 columns in one part, at most 256 tokens "
"(the _rc / _rows fallbacks were removed)");
auto args = std::make_tuple(reinterpret_cast<const __nv_bfloat16*>(fp), (const float*)s1.data_ptr<float>(),
(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
(const float*)w3p.data_ptr<float>(), (const float*)w4p.data_ptr<float>(),
s2.data_ptr<float>(), op, T);
std::apply([&](auto... x) {
if (T <= 128) {
launch_pdl(ffn_boundary_cl, dim3((T + 1) / 2 * 2), dim3(256), 0, st, 2, x...);
} else {
constexpr int SM = 116 * 1024;
static bool set = false;
if (!set) {
cudaFuncSetAttribute(ffn_boundary_ct, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
set = true;
}
const int rc = (T + 65) / 66;
launch_pdl(ffn_boundary_ct, dim3((T + rc - 1) / rc * 2), dim3(256), SM, st, 2, x..., rc);
}
}, args);
return;
}
ROWS(ffn_boundary_kernel, 128, fp, (int)nparts, (size_t)T * ncols, (int)ncols,
(const float*)s1.data_ptr<float>(), (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
(const float*)w3p.data_ptr<float>(), (const float*)w4p.data_ptr<float>(), s2.data_ptr<float>(), op,
(int)(FB_S1PRE && T <= FB_S1PRE_MAX));
});
}

void attn_boundary_r(torch::Tensor a, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta, torch::Tensor w1p,
torch::Tensor ra, torch::Tensor h) {
const int T = stream.size(0);
TORCH_CHECK(a.scalar_type() == torch::kBFloat16 && a.size(0) == T && ra.numel() >= T && T > 64 && T <= 128,
"attn_boundary_r: 65-128 tokens, BF16 a");
auto st = c10::cuda::getCurrentCUDAStream();
auto args = std::make_tuple(reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), (const float*)stream.data_ptr<float>(),
(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
(const float*)w1p.data_ptr<float>(), ra.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(h.data_ptr()), T);
std::apply([&](auto... x) {
if (g_ab_pw >= 2) {
launch_pdl(attn_boundary_pw_r<BND_RC_NT, 2>, dim3(T), dim3(BND_RC_NT), 0, st, 1, x...);
} else {
launch_pdl(attn_boundary_pw_r<BND_RC_NT, 1>, dim3(T), dim3(BND_RC_NT), 0, st, 1, x...);
}
}, args);
}
void ffn_boundary_r(torch::Tensor f, torch::Tensor stream, torch::Tensor a, torch::Tensor ra, torch::Tensor alpha1,
torch::Tensor beta1, torch::Tensor alpha, torch::Tensor beta, torch::Tensor w3p, torch::Tensor w4p,
torch::Tensor s2, torch::Tensor out) {
const int T = stream.size(0);
TORCH_CHECK(FRC && f.scalar_type() == torch::kBFloat16 && f.size(0) == T && f.size(1) == 8192 && T > 64 && T <= 128,
"ffn_boundary_r: 65-128 tokens, BF16 f of 8192 columns");
auto st = c10::cuda::getCurrentCUDAStream();
auto args = std::make_tuple(reinterpret_cast<const __nv_bfloat16*>(f.data_ptr()), (const float*)stream.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), (const float*)ra.data_ptr<float>(),
(const float*)alpha1.data_ptr<float>(), (const float*)beta1.data_ptr<float>(),
(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
(const float*)w3p.data_ptr<float>(), (const float*)w4p.data_ptr<float>(), s2.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T);
std::apply([&](auto... x) { launch_pdl(ffn_boundary_cl_r, dim3((T + 1) / 2 * 2), dim3(256), 0, st, 2, x...); }, args);
}
"""
okc_fused_CUDA_SRC = okc_fused_CUDA_SRC_T.replace('KTRACE_SRC', ktrace.SRC)
okc_fused_CPP_SRC = r"""
void attn_boundary(torch::Tensor a, int64_t nparts, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
									 torch::Tensor w1p, torch::Tensor s1, torch::Tensor h, c10::optional<torch::Tensor> h32);
void set_ab_pw(int64_t v);
void set_ab_p2(int64_t v);
void pre_expert(torch::Tensor p, int64_t nparts, torch::Tensor w2p, torch::Tensor x, int64_t rstride);
void pre_expert_scp(torch::Tensor p, int64_t nparts, torch::Tensor w2p, int64_t rstride, torch::Tensor tags, torch::Tensor X, int64_t wk, int64_t T);
void ffn_boundary(torch::Tensor f, int64_t nparts, int64_t ncols, torch::Tensor s1, torch::Tensor alpha,
									torch::Tensor beta, torch::Tensor w3p, torch::Tensor w4p, torch::Tensor s2, torch::Tensor out);
void attn_boundary_r(torch::Tensor a, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta, torch::Tensor w1p,
										 torch::Tensor ra, torch::Tensor h);
void ffn_boundary_r(torch::Tensor f, torch::Tensor stream, torch::Tensor a, torch::Tensor ra, torch::Tensor alpha1,
										torch::Tensor beta1, torch::Tensor alpha, torch::Tensor beta, torch::Tensor w3p, torch::Tensor w4p,
										torch::Tensor s2, torch::Tensor out);
""" + ktrace.CPP
okc_fused__mods = {}
def okc_fused_module(tag=''):
	name = 'okc_fused_v8' + '' + tag
	if name not in okc_fused__mods:
		okc_fused__mods[name] = load_inline(name=name, cpp_sources=okc_fused_CPP_SRC, cuda_sources=okc_fused_CUDA_SRC, functions=['attn_boundary', 'set_ab_pw', 'set_ab_p2', 'pre_expert', 'pre_expert_scp', 'ffn_boundary', 'attn_boundary_r', 'ffn_boundary_r'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', *(['-Xcompiler', '-fno-gnu-unique'] if tag else []), *''.split()])
	return okc_fused__mods[name]
def okc_fused_residual_coefficients(gate, temperature=0.3, eps=0.001):
	w = gate.float() / temperature
	beta = torch.sigmoid(w)
	alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=eps))
	return (alpha.contiguous(), beta.contiguous())

# ---- moe_v30.py as okc_moe
okc_moe_D = 4096
okc_moe_NE = 32
okc_moe_TOPK = 8
okc_moe_MAXG = 256
okc_moe_TRTAG = 1456
okc_moe_DEQ_MODE = 0
okc_moe__SSD = False
okc_moe_FD = True
okc_moe_DQ_ROT = 1
okc_moe_DQ_MC = 1
def okc_moe__wgmma_rs2_src():
	out = [r"""template <int N, bool ACC> __device__ __forceinline__ void wgmma_rs2(float* d, const uint32_t* a, uint64_t desc);"""]
	for n in range(8, 72, 8):
		nd = n // 2
		regs = ','.join((f'%{i}' for i in range(nd)))
		outs = ', '.join((f'"+f"(d[{i}])' for i in range(nd)))
		for acc in (0, 1):
			out.append(f"""template <> __device__ __forceinline__ void wgmma_rs2<{n}, {('true' if acc else 'false')}>(float* d, const uint32_t* a, uint64_t desc) {{\n  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, {acc}, 1, 1, 0;\\n"\n      : {outs}\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}}""")
	out.append(r"""template <int N, bool ACC> __device__ __forceinline__ void wgmma_rs3(float* d, const uint32_t* a, uint32_t lo);""")
	for n in range(8, 72, 8):
		nd = n // 2
		regs = ','.join((f'%{i}' for i in range(nd)))
		outs = ', '.join((f'"+f"(d[{i}])' for i in range(nd)))
		for acc in (0, 1):
			out.append(f"""template <> __device__ __forceinline__ void wgmma_rs3<{n}, {('true' if acc else 'false')}>(float* d, const uint32_t* a, uint32_t lo) {{\n  asm volatile("{{\\n.reg .b64 dd;\\n.reg .b32 hh;\\nmov.b32 hh, %{nd + 5};\\nmov.b64 dd, {{%{nd + 4}, hh}};\\n"\n      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, dd, {acc}, 1, 1, 0;\\n}}\\n"\n      : {outs}\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "n"(0x40000040));\n}}""")
	return '\n'.join(out) + '\n'
okc_moe_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include <algorithm>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#define FU_M16 1
#define FU_LP 1
#define FU_EW 1
#define FU_EWN 2
#define FU_FD 1
#define FU_DIS 1
#include <type_traits>

#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
""" + _H14 + r"""

constexpr int D = 4096;
constexpr int NE = 32;
constexpr int TOPK = 8;
constexpr int KCH = D / 64;
constexpr int RG13 = 2 * D / 16;
constexpr int RG2 = D / 16;
constexpr int NWARP = 4;
#define PLAN_THREADS 1024
constexpr int DONE = 4 * NE + 8, MAXG = 256;
constexpr int ORD = DONE + MAXG + 8;
constexpr int FDB = ORD + NE;
#define FU_TAIL_NONE 0
constexpr int KSF = DONE + MAXG + 1;
constexpr int RDY = DONE + MAXG + 2, RDYC = DONE + MAXG + 3;
constexpr int TAILCTR = DONE + MAXG + 4, TAILGO = DONE + MAXG + 5;
constexpr int TICKET_HDR = DONE + MAXG;
constexpr int TRTAG = FDB + 4 * MAXG, TRERR = TRTAG + 256;
struct PlanHdr { int cnt, off, ord, i1, i2, n0, n1, n2, ksf; };
#define FU_WG4_ALT 1
__device__ __forceinline__ PlanHdr plan_header_vals(int cnt, int lane, int tokg, int ipg1, int ipg2, int pick_wr,
																										int tail_e) {
	int k = cnt * 32 + 31 - lane;
#pragma unroll
	for (int size = 2; size <= 32; size <<= 1)
#pragma unroll
		for (int stride = size >> 1; stride > 0; stride >>= 1) {
			const int o = __shfl_xor_sync(0xffffffffu, k, stride);
			k = (((lane & stride) == 0) == ((lane & size) == 0)) ? min(k, o) : max(k, o);
		}
	k = __shfl_sync(0xffffffffu, k, 31 - lane);
	if (FU_WG4_ALT && tokg == 64 && !tail_e) {
		const int n = __popc(__ballot_sync(0xffffffffu, cnt > 0));
		k = __shfl_sync(0xffffffffu, k, lane >= n ? lane : (lane & 1) ? n - 1 - (lane >> 1) : lane >> 1);
	}
	const int le = 31 - (k & 31);
	const int pad = pick_wr ? (cnt + 7) & ~7 : cnt;
	const int groups = ((k >> 5) + tokg - 1) / tokg;
	const int active = __popc(__ballot_sync(0xffffffffu, cnt > 0));
	const int ksf = tail_e ? (FU_TAIL_NONE ? NE : max(0, active - tail_e)) : 0;
	const int own2 = groups * ipg2 * (tail_e && lane >= ksf ? 2 : 1);
	int i0 = pad, i1 = groups * ipg1, i2 = own2;
#pragma unroll
	for (int o = 1; o < 32; o <<= 1) {
		const int v0 = __shfl_up_sync(0xffffffffu, i0, o), v1 = __shfl_up_sync(0xffffffffu, i1, o);
		const int v2 = __shfl_up_sync(0xffffffffu, i2, o);
		if (lane >= o) { i0 += v0; i1 += v1; i2 += v2; }
	}
	PlanHdr h;
	h.cnt = cnt;
	h.off = i0 - pad;
	h.ord = le;
	h.i1 = i1 - groups * ipg1;
	h.i2 = i2 - own2;
	h.n0 = __shfl_sync(0xffffffffu, i0, 31);
	h.n1 = __shfl_sync(0xffffffffu, i1, 31);
	h.n2 = __shfl_sync(0xffffffffu, i2, 31);
	h.ksf = ksf;
	return h;
}
""" + _H23 + r"""
""" + _H30 + r"""
static InScatter g_isc{};
#define FU_TAILK 0
#define FU_TS 0
#define FU_ROT 0
#define FU_TSDIAG 0
#define GATHER_CTAS 0
#define FU_TSL 0
#define FU_TH 96
#define FU_TH3 1
#define FU_THNT(nt) ((nt) == 2 || (FU_TH3 && (nt) == 3))
#define FU_RH 1
#define FU_RDYE 1
#define FU_RDY 0
#define FU_EARLY1 1
#define FU_RH2 1
#define FU_RH2_N 64
#define FU_RH2_NT 1
#define FU_LPEF 1

#define FU_RT 1
#define FU_TOK8 1
#define FU_E1N 4
#define FU_DEC1 0
__device__ __forceinline__ unsigned char* fu_pt_smem() {
	__shared__ unsigned char t[128];
	return t;
}
#define FU_TAIL1 0
constexpr int CH_PER_WARP = KCH / NWARP;

__device__ __forceinline__ uint32_t scale_pair(uint32_t word, uint32_t sel) {
	uint32_t b = __byte_perm(word, 0u, sel);
	return (b << 4) + 0x73007300u;
}

""" + _H27 + r"""

""" + _H26 + r"""

""" + _H25 + r"""
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t* a, const uint32_t*) {
	constexpr uint32_t M = 0x81C081C0u;
	a[0] = bmul(q & M, sg);
	a[1] = bmul(__funnelshift_l(q, q, 13) & M, sg8);
	a[2] = bmul(__funnelshift_l(q, q, 10) & M, sg);
	a[3] = bmul(imad_lo(q & 0x001B001Bu, 0x1084u, 0u) & M, sg8);
}

""" + _H28 + r"""

#define FU_HSEL 1
""" + _H22 + r"""
""" + _H21 + r"""

__global__ void prep_kernel(const int* __restrict__ topk_ids, const float* __restrict__ topk_w,
const int* __restrict__ local_start, int T, int* __restrict__ plan,
int* __restrict__ route_token, float* __restrict__ route_w,
int* __restrict__ token_route, float* __restrict__ ss, int tokg, int ipg1, int ipg2,
int pick_wr = 0
, int tag = 0
, int rdyp = 0
) {
__shared__ int s_count[NE], s_off[NE + 1], s_cur[NE];
int tid = threadIdx.x;
if (rdyp) {
PDL_TRIGGER();
PDL_WAIT();
}
if (tid < NE) { s_count[tid] = 0; s_cur[tid] = 0; }
if (tid < 4) plan[4 * NE + 3 + tid] = 0;
for (int i = tid; i < MAXG; i += blockDim.x) plan[DONE + i] = 0;
for (int i = tid; i < 4 * MAXG; i += blockDim.x) plan[FDB + i] = 0;
__syncthreads();
int ls = *local_start;
int n = T * TOPK;
for (int i = tid; i < n; i += blockDim.x) {
int e = (topk_ids[i] - ls) & 255;
if (e < NE) atomicAdd(&s_count[e], 1);
}
__syncthreads();
__shared__ int s_ord[NE];
if (tid < NE) {
const int c = s_count[tid];
int r = 0;
for (int j = 0; j < NE; j++) r += s_count[j] > c || (s_count[j] == c && j < tid);
s_ord[r] = tid;
}
__syncthreads();
if (tid < 32) {
const int lane = tid;
const int cnt = s_count[lane];
const int pad = pick_wr ? (cnt + 7) & ~7 : cnt;
const int le = s_ord[lane];
const int groups = (s_count[le] + tokg - 1) / tokg;
const int own2 = groups * ipg2;
int i0 = pad, i1 = groups * ipg1, i2 = own2;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int v0 = __shfl_up_sync(0xffffffffu, i0, o), v1 = __shfl_up_sync(0xffffffffu, i1, o);
const int v2 = __shfl_up_sync(0xffffffffu, i2, o);
if (lane >= o) { i0 += v0; i1 += v1; i2 += v2; }
}
s_off[lane] = i0 - pad;
plan[lane] = cnt;
plan[NE + lane] = i0 - pad;
plan[ORD + lane] = le;
plan[2 * NE + 1 + lane] = i1 - groups * ipg1;
plan[3 * NE + 2 + lane] = i2 - own2;
if (lane == 31) {
plan[2 * NE] = i0;
plan[3 * NE + 1] = i1;
plan[4 * NE + 2] = i2;
s_cur[0] = i0;
}
if (lane == 0 && pick_wr) plan[4 * NE + 5] = pick_wr;
}
__syncthreads();
if (rdyp && tid == 0) {
__threadfence();
asm volatile("st.release.gpu.global.b32 [%0], 1;" :: "l"(plan + RDY) : "memory");
}
{
const int slots = s_cur[0];
__syncthreads();
if (tid < NE) s_cur[tid] = 0;
if (pick_wr)
for (int r = tid; r < slots; r += blockDim.x) route_token[r] = -1;
__syncthreads();
}
for (int i = tid; i < n; i += blockDim.x) {
int e = (topk_ids[i] - ls) & 255;
int r = -1;
if (e < NE) {
r = s_off[e] + atomicAdd(&s_cur[e], 1);
route_token[r] = i / TOPK;
route_w[r] = topk_w[i];
ss[r] = 0.f;
}
token_route[i] = r;
if (tag) asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(plan + TRTAG + i), "r"(r + 2) : "memory");
}
}

""" + _H15 + r"""

extern __shared__ __align__(128) unsigned char smem_raw[];

#define PS_T(i, k) do {} while (0)
#define PS_TA(i, k) do {} while (0)

__global__ void __launch_bounds__(256) finalize_kernel(const float* __restrict__ y, const float* __restrict__ ss,
const float* __restrict__ route_w,
const int* __restrict__ token_route,
const __nv_bfloat16* __restrict__ post_w,
__nv_bfloat16* __restrict__ out, size_t ystride, int tks) {
const int t = blockIdx.x, n = blockIdx.y * 1024 + threadIdx.x * 4;
PDL_TRIGGER();
{
__shared__ int s_r[TOPK], s_r2[TOPK];
__shared__ float s_c[TOPK];
if (threadIdx.x < TOPK) s_r[threadIdx.x] = __ldcg(token_route + t * TOPK + threadIdx.x);
const float w0 = 1.f + __bfloat162float(post_w[n]), w1 = 1.f + __bfloat162float(post_w[n + 1]);
const float w2 = 1.f + __bfloat162float(post_w[n + 2]), w3 = 1.f + __bfloat162float(post_w[n + 3]);
__syncthreads();
PDL_WAIT();
float rw = 0.f, sq = 0.f;
if (threadIdx.x < TOPK) {
s_r2[threadIdx.x] = __ldcg(token_route + t * TOPK + threadIdx.x);
const int r = s_r[threadIdx.x];
if (r >= 0) {
rw = __ldcg(route_w + r);
sq = __ldcg(ss + r);
}
}
float4 v[TOPK];
for (;;) {
#pragma unroll
for (int k = 0; k < TOPK; k++)
v[k] = s_r[k] >= 0 ? __ldcg(reinterpret_cast<const float4*>(y + (size_t)s_r[k] * D + n)) : make_float4(0.f, 0.f, 0.f, 0.f);
__syncthreads();
bool same = true;
#pragma unroll
for (int k = 0; k < TOPK; k++) same &= s_r[k] == s_r2[k];
if (same) break;
__syncthreads();
if (threadIdx.x < TOPK) {
const int r = s_r2[threadIdx.x];
s_r[threadIdx.x] = r;
rw = r >= 0 ? __ldcg(route_w + r) : 0.f;
sq = r >= 0 ? __ldcg(ss + r) : 0.f;
}
__syncthreads();
}
if (threadIdx.x < TOPK) s_c[threadIdx.x] = s_r[threadIdx.x] >= 0 ? rw * rsqrtf(sq / D + 1e-8f) : 0.f;
__syncthreads();
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int k = 0; k < TOPK; k++) {
if (s_r[k] < 0) continue;
const float c = s_c[k];
acc.x += c * v[k].x; acc.y += c * v[k].y; acc.z += c * v[k].z; acc.w += c * v[k].w;
}
__nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x * w0, acc.y * w1);
__nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z * w2, acc.w * w3);
uint2 pk;
pk.x = *reinterpret_cast<uint32_t*>(&o0);
pk.y = *reinterpret_cast<uint32_t*>(&o1);
*reinterpret_cast<uint2*>(out + (size_t)t * D + n) = pk;
return;
}
PDL_WAIT();
__shared__ int s_r[TOPK];
__shared__ float s_c[TOPK];
if (threadIdx.x < TOPK) {
const int r = token_route[t * TOPK + threadIdx.x];
s_r[threadIdx.x] = r;
s_c[threadIdx.x] = r >= 0 ? route_w[r] * rsqrtf(ss[r] / D + 1e-8f) : 0.f;
}
__syncthreads();
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int s = 0; s < TOPK; s++) {
const int r = s_r[s];
if (r < 0) continue;
float4 v = *reinterpret_cast<const float4*>(y + (size_t)r * D + n);
const float c = s_c[s];
acc.x += c * v.x; acc.y += c * v.y; acc.z += c * v.z; acc.w += c * v.w;
}
const float w0 = 1.f + __bfloat162float(post_w[n]), w1 = 1.f + __bfloat162float(post_w[n + 1]);
const float w2 = 1.f + __bfloat162float(post_w[n + 2]), w3 = 1.f + __bfloat162float(post_w[n + 3]);
__nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x * w0, acc.y * w1);
__nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z * w2, acc.w * w3);
uint2 pk;
pk.x = *reinterpret_cast<uint32_t*>(&o0);
pk.y = *reinterpret_cast<uint32_t*>(&o1);
*reinterpret_cast<uint2*>(out + (size_t)t * D + n) = pk;
}
template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);
template <> __device__ __forceinline__ void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t desc) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t desc) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<24>(float* d, const uint32_t* a, uint64_t desc) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
"wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t desc) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}

//@WGMMA_RS2@
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
""" + _H18 + r"""
""" + _H19 + r"""
template <int N>
__device__ __forceinline__ void wg_waitn() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

""" + _H24 + r"""

extern __shared__ __align__(128) unsigned char smem_raw[];

extern __shared__ __align__(128) unsigned char smem_raw[];

constexpr int NEXP = 256, TICKET = DONE + MAXG;
#define RPT(k) do {} while (0)
#define RP_WARM 0
#define RP_WIDE 16
#define RP_ONE 1
#define RP_ONE_MAXP 1
#define RP_WIDE8 8
#define RP_WIDE_T 64
#define RP_WIDE_TMAX 128
#define RP_MAXR 8
#define RP_WPT_T 0
template <bool BATCH, bool WPT = false, bool PONLY = false, bool ONE = false, bool TAG = false>
__global__ void __launch_bounds__(1024) route_plan_kernel(
float* partial, int nparts_in, int T, size_t pstride, int tstride, const float* __restrict__ bias,
float mult, float eps,
int* ids, float* weights, const int* __restrict__ local_start, int* plan, int* __restrict__ route_token,
float* __restrict__ route_w, int* __restrict__ token_route, float* __restrict__ ss, int tokg, int ipg1, int ipg2,
int pick_wr, int lo_off, int tail_e, int warm, unsigned* rdy, int rdy_n
) {
const int tid = threadIdx.x, e = tid & 255, grp = tid >> 8, warp = e >> 5, lane = e & 31;
const bool zero_after = nparts_in < 0;
const int nparts = zero_after ? -nparts_in : nparts_in;
const int tstep = rdy_n > 0 ? gridDim.x : T;
int t = blockIdx.x;
const int ng = blockDim.x >> 8;
__shared__ float s_logit[ONE ? 8 : 4][NEXP];
__shared__ __align__(16) float c_key[64];
__shared__ __align__(16) int c_idx[64];
__shared__ int s_last;
__shared__ int s_pick[ONE ? 8 * TOPK : TOPK];
__shared__ float s_pw[ONE ? 8 * TOPK : TOPK];
if constexpr (!TAG) PDL_TRIGGER();
RPT(0);
const int ls = *local_start;
const float be = bias[e];
unsigned tag_ep = 0;
if constexpr (TAG) tag_ep = *reinterpret_cast<const volatile unsigned*>(rdy);
#pragma unroll 1
for (int pass = RP_WARM && warm ? 0 : 1; pass < 2; pass++) {
const bool dry = pass == 0;
if (!dry) {
if (PONLY) {
if (rdy != nullptr && rdy_n == 1) {
if (tid == 0) {
unsigned f;
for (;;) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(f) : "l"(rdy + 2) : "memory");
if (f) break;
__nanosleep(64);
}
rdy[2] = 0u;
}
__syncthreads();
} else {
PDL_WAIT();
if (rdy != nullptr && tid == 0) asm volatile("st.release.gpu.global.u32 [%0], 1;" :: "l"(rdy) : "memory");
}
} else if (rdy_n > 0) {
if (tid == 0) {
unsigned c;
for (;;) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(c) : "l"(rdy) : "memory");
if ((int)c >= rdy_n) break;
__nanosleep(64);
}
}
__syncthreads();
} else {
PDL_WAIT();
}
}
RPT(1);
if constexpr (PONLY) {
} else if constexpr (ONE) {
if (!dry) {
float* s_lg = &s_logit[0][0];
for (int i0 = tid; i0 < T * NEXP; i0 += 2 * blockDim.x) {
float v[2][16];
#pragma unroll
for (int h = 0; h < 2; h++) {
const int i = i0 + h * blockDim.x, tt = i / NEXP, ee = i % NEXP;
#pragma unroll
for (int k = 0; k < 16; k++) {
const float* pe = partial + (size_t)k * pstride + (size_t)tt * tstride + ee;
v[h][k] = i < T * NEXP && k < nparts ? __ldcg(pe) + (lo_off ? __ldcg(pe + lo_off) : 0.f) : 0.f;
}
}
#pragma unroll
for (int h = 0; h < 2; h++) {
const int i = i0 + h * blockDim.x;
float l[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int k = 0; k < 16; k++) l[k & 3] += v[h][k];
if (i < T * NEXP) s_lg[i] = (l[0] + l[1]) + (l[2] + l[3]);
if (zero_after && i < T * NEXP)
for (int k = 0; k < nparts; k++) partial[(size_t)k * pstride + (size_t)(i / NEXP) * tstride + i % NEXP] = 0.f;
}
}
__syncthreads();
if (warp < T && grp == 0) {
const int wt = warp;
float key[8], sc[8];
#pragma unroll
for (int j = 0; j < 8; j++) {
sc[j] = 1.f / (1.f + expf(-s_lg[wt * NEXP + lane + 32 * j] * mult));
key[j] = sc[j] + bias[lane + 32 * j];
}
unsigned used = 0u;
int pick = 0;
float psc = 0.f, sum = 0.f;
#pragma unroll 1
for (int k = 0; k < TOPK; k++) {
float bk = -INFINITY;
int bi = 1 << 30;
#pragma unroll
for (int j = 0; j < 8; j++)
if (!((used >> j) & 1u) && key[j] > bk) { bk = key[j]; bi = lane + 32 * j; }
#pragma unroll
for (int o = 16; o >= 1; o >>= 1) {
const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
if (ok > bk || (ok == bk && oi < bi)) { bk = ok; bi = oi; }
}
float mine = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) mine = j == (bi >> 5) ? sc[j] : mine;
const float sp = __shfl_sync(0xffffffffu, mine, bi & 31);
if ((bi & 31) == lane) used |= 1u << (bi >> 5);
if (lane == k) { pick = bi; psc = sp; }
sum += sp;
}
if (lane < TOPK) {
const float wv = psc / (sum + eps);
ids[wt * TOPK + lane] = pick;
weights[wt * TOPK + lane] = wv;
s_pick[wt * TOPK + lane] = pick;
s_pw[wt * TOPK + lane] = wv;
}
}
__syncthreads();
}
} else if constexpr (WPT) {
const int wt = blockIdx.x * (blockDim.x >> 5) + (tid >> 5), ln = tid & 31;
if (wt < T && !dry) {
float key[8], sc[8];
#pragma unroll
for (int j0 = 0; j0 < 8; j0 += 4) {
float hv[4][4], lv[4][4];
#pragma unroll
for (int j = 0; j < 4; j++)
#pragma unroll
for (int pp = 0; pp < 4; pp++) {
const float* pe = partial + (size_t)pp * pstride + (size_t)wt * tstride + ln + 32 * (j0 + j);
hv[j][pp] = pp < nparts ? __ldcg(pe) : 0.f;
lv[j][pp] = pp < nparts && lo_off ? __ldcg(pe + lo_off) : 0.f;
}
#pragma unroll
for (int j = 0; j < 4; j++) {
const float logit = ((hv[j][0] + lv[j][0]) + (hv[j][1] + lv[j][1])) + ((hv[j][2] + lv[j][2]) + (hv[j][3] + lv[j][3]));
sc[j0 + j] = 1.f / (1.f + expf(-logit * mult));
key[j0 + j] = sc[j0 + j] + bias[ln + 32 * (j0 + j)];
}
}
unsigned used = 0u;
int pick = 0;
float psc = 0.f, sum = 0.f;
#pragma unroll 1
for (int k = 0; k < TOPK; k++) {
float bk = -INFINITY;
int bi = 1 << 30;
#pragma unroll
for (int j = 0; j < 8; j++)
if (!((used >> j) & 1u) && key[j] > bk) { bk = key[j]; bi = ln + 32 * j; }
#pragma unroll
for (int o = 16; o >= 1; o >>= 1) {
const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
if (ok > bk || (ok == bk && oi < bi)) { bk = ok; bi = oi; }
}
float mine = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) mine = j == (bi >> 5) ? sc[j] : mine;
const float sp = __shfl_sync(0xffffffffu, mine, bi & 31);
if ((bi & 31) == ln) used |= 1u << (bi >> 5);
if (ln == k) { pick = bi; psc = sp; }
sum += sp;
}
if (ln < TOPK) {
ids[wt * TOPK + ln] = pick;
weights[wt * TOPK + ln] = psc / (sum + eps);
__threadfence();
}
}
__syncthreads();
} else {
for (t = blockIdx.x; t < T; t += tstep) {
float l[4] = {0.f, 0.f, 0.f, 0.f};
float tag_logit = 0.f;
if constexpr (TAG) {
const unsigned long long* pw = reinterpret_cast<const unsigned long long*>(partial) + (size_t)t * NEXP + e;
const int nw = ng == 4 ? 4 : 16, wstep = ng == 4 ? 4 : 1, w0 = ng == 4 ? grp : 0;
unsigned long long w[16];
#pragma unroll
for (int k = 0; k < 16; k++)
if (k < nw)
asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(w[k]) : "l"(pw + (size_t)(w0 + wstep * k) * T * NEXP) : "memory");
unsigned miss = 0;
#pragma unroll
for (int k = 0; k < 16; k++)
if (k < nw && !dry) miss |= ((unsigned)(w[k] >> 32) != tag_ep) << k;
while (miss) {
__nanosleep(128);
#pragma unroll
for (int k = 0; k < 16; k++)
if ((miss >> k) & 1u)
asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(w[k]) : "l"(pw + (size_t)(w0 + wstep * k) * T * NEXP) : "memory");
#pragma unroll
for (int k = 0; k < 16; k++)
if (((miss >> k) & 1u) && (unsigned)(w[k] >> 32) == tag_ep) miss &= ~(1u << k);
}
if (ng == 4) {
#pragma unroll
for (int k = 0; k < 4; k++) l[k] = __uint_as_float((unsigned)w[k]);
} else {
float g[4];
#pragma unroll
for (int q = 0; q < 4; q++)
g[q] = (__uint_as_float((unsigned)w[q]) + __uint_as_float((unsigned)w[q + 4])) +
(__uint_as_float((unsigned)w[q + 8]) + __uint_as_float((unsigned)w[q + 12]));
tag_logit = ((g[0] + g[1]) + g[2]) + g[3];
}
} else
for (int p0 = grp; p0 < nparts; p0 += 16 * ng) {
float v[16];
#pragma unroll
for (int k = 0; k < 16; k++) {
const int pp = p0 + k * ng;
const float* pe = partial + (size_t)pp * pstride + (size_t)t * tstride + e;
v[k] = pp < nparts && !dry ? *pe + (lo_off ? pe[lo_off] : 0.f) : 0.f;
}
if (zero_after && !dry) {
#pragma unroll
for (int k = 0; k < 16; k++)
if (p0 + k * ng < nparts) partial[(size_t)(p0 + k * ng) * pstride + (size_t)t * tstride + e] = 0.f;
}
#pragma unroll
for (int k = 0; k < 16; k++) l[k & 3] += v[k];
}
s_logit[grp][e] = TAG && ng == 1 ? tag_logit : (l[0] + l[1]) + (l[2] + l[3]);
RPT(2);
__syncthreads();
if constexpr (TAG) {
if (!dry) PDL_TRIGGER();
}
__shared__ __align__(16) float s_key[NEXP], s_sc[NEXP];
__shared__ int s_sel[TOPK];
float key = 0.f;
if (grp == 0) {
float logit = s_logit[0][e];
for (int i = 1; i < ng; i++) logit += s_logit[i][e];
const float score = 1.f / (1.f + expf(-logit * mult));
key = score + be;
s_key[e] = key;
s_sc[e] = score;
}
__syncthreads();
if (grp == 0) {
const float4* wk = reinterpret_cast<const float4*>(s_key + warp * 32);
int r = 0;
#pragma unroll
for (int j = 0; j < 8; j++) {
const float4 o = wk[j];
r += ((o.x > key) | ((o.x == key) & (4 * j < lane))) + ((o.y > key) | ((o.y == key) & (4 * j + 1 < lane))) +
((o.z > key) | ((o.z == key) & (4 * j + 2 < lane))) + ((o.w > key) | ((o.w == key) & (4 * j + 3 < lane)));
}
if (r < TOPK) { c_key[warp * 8 + r] = key; c_idx[warp * 8 + r] = e; }
}
__syncthreads();
RPT(3);
if (tid < 64) {
const float k = c_key[tid];
const int i = c_idx[tid];
int r = 0;
#pragma unroll
for (int j = 0; j < 16; j++) {
const float4 o = reinterpret_cast<const float4*>(c_key)[j];
const int4 oi = reinterpret_cast<const int4*>(c_idx)[j];
r += ((o.x > k) | ((o.x == k) & (oi.x < i))) + ((o.y > k) | ((o.y == k) & (oi.y < i))) +
((o.z > k) | ((o.z == k) & (oi.z < i))) + ((o.w > k) | ((o.w == k) & (oi.w < i)));
}
if (r < TOPK) s_sel[r] = i;
}
RPT(9);
__syncthreads();
RPT(10);
if (tid < 32) {
float sum = 0.f;
#pragma unroll
for (int k = 0; k < TOPK; k++) sum += s_sc[s_sel[k]];
if (lane < TOPK) {
const int pick = s_sel[lane];
const float w = s_sc[pick] / (sum + eps);
if (!dry) {
ids[t * TOPK + lane] = pick;
weights[t * TOPK + lane] = w;
}
s_pick[lane] = pick;
s_pw[lane] = w;
}
RPT(11);
if (T > 1) __threadfence();
}
__syncthreads();
}
}
if (!PONLY && !ONE && T > 1 && !dry) {
if (tid == 0) s_last = atomicAdd(plan + TICKET, 1) == (rdy_n > 0 || WPT ? (int)gridDim.x : T) - 1;
__syncthreads();
if (!s_last) {
if (rdy_n > 0) PDL_WAIT();
return;
}
__threadfence();
if (rdy_n > 0 && tid == 0) *rdy = 0u;
}
if (TAG && !dry && tid == 0) *rdy = tag_ep + 1u;
RPT(4);
__shared__ int s_count[NE], s_off[NE + 1], s_cur[NE];
if (tid < NE) { s_count[tid] = 0; s_cur[tid] = 0; }
if (tid < 4 && !dry) plan[4 * NE + 3 + tid] = 0;
for (int i = tid; i < MAXG && !dry; i += blockDim.x) plan[DONE + i] = 0;
for (int i = tid; i < 4 * MAXG && !dry; i += blockDim.x) plan[FDB + i] = 0;
__syncthreads();
const int n = T * TOPK;
constexpr int MR = BATCH ? RP_MAXR : 1;
int lev[MR];
float wv[MR];
if constexpr (BATCH) {
#pragma unroll
for (int k = 0; k < MR; k++) {
const int i = tid + k * blockDim.x;
lev[k] = i < n ? (__ldcg(ids + i) - ls) & 255 : 255;
wv[k] = i < n ? __ldcg(weights + i) : 0.f;
}
#pragma unroll
for (int k = 0; k < MR; k++)
if (lev[k] < NE) atomicAdd(&s_count[lev[k]], 1);
} else {
for (int i = tid; i < n; i += blockDim.x) {
const int le = ((T == 1 || ONE ? s_pick[i] : __ldcg(ids + i)) - ls) & 255;
if (le < NE) atomicAdd(&s_count[le], 1);
}
}
__syncthreads();
RPT(5);
__shared__ int s_ord[NE];
if (tid < NE) {
const int c = s_count[tid];
int r = 0;
for (int j = 0; j < NE; j++) r += s_count[j] > c || (s_count[j] == c && j < tid);
s_ord[r] = tid;
}
__syncthreads();
RPT(6);
__shared__ int s_tot;
static_assert(NE == 32, "one lane per local expert");
if (tid < 32) {
const int cnt = s_count[lane];
const int pad = pick_wr ? (cnt + 7) & ~7 : cnt;
const int le = s_ord[lane];
const int groups = (s_count[le] + tokg - 1) / tokg;
const int active = __popc(__ballot_sync(0xffffffffu, cnt > 0));
const int ksf = tail_e ? (FU_TAIL_NONE ? NE : max(0, active - tail_e)) : 0;
const int own2 = groups * ipg2 * (tail_e && lane >= ksf ? 2 : 1);
int i0 = pad, i1 = groups * ipg1, i2 = own2;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int v0 = __shfl_up_sync(0xffffffffu, i0, o), v1 = __shfl_up_sync(0xffffffffu, i1, o);
const int v2 = __shfl_up_sync(0xffffffffu, i2, o);
if (lane >= o) { i0 += v0; i1 += v1; i2 += v2; }
}
s_off[lane] = i0 - pad;
if (lane == 31) s_tot = i0;
if (!dry) {
plan[lane] = cnt;
plan[NE + lane] = i0 - pad;
plan[ORD + lane] = le;
plan[2 * NE + 1 + lane] = i1 - groups * ipg1;
plan[3 * NE + 2 + lane] = i2 - own2;
if (lane == 31) {
plan[2 * NE] = i0;
plan[3 * NE + 1] = i1;
plan[4 * NE + 2] = i2;
plan[TICKET] = 0;
}
if (lane == 0 && pick_wr) plan[4 * NE + 5] = pick_wr;
if (lane == 0) plan[KSF] = ksf;
}
}
__syncthreads();
RPT(7);
if ((FU_RDY || T == 1 || (TAG && FU_EARLY1)) && tid == 0 && !dry) {
__threadfence();
asm volatile("st.release.gpu.global.b32 [%0], 1;" :: "l"(plan + RDY) : "memory");
}
const bool tok8 = TAG && FU_TOK8 && rdy_n < 0;
if (pick_wr) {
for (int r = tid; r < s_tot && !dry; r += blockDim.x) {
route_token[r] = -1;
if (tok8) ss[r] = 0.f;
}
__syncthreads();
}
if constexpr (BATCH) {
#pragma unroll
for (int k = 0; k < MR; k++) {
const int i = tid + k * blockDim.x;
if (i >= n) break;
int r = -1;
if (lev[k] < NE) {
r = s_off[lev[k]] + atomicAdd(&s_cur[lev[k]], 1);
if (!dry) {
route_token[r] = i / TOPK;
route_w[r] = wv[k];
ss[r] = 0.f;
}
}
if (!dry) token_route[i] = r;
}
} else {
for (int i = tid; i < n; i += blockDim.x) {
const int le = ((T == 1 || ONE ? s_pick[i] : __ldcg(ids + i)) - ls) & 255;
int r = -1;
if (le < NE) {
r = s_off[le] + (tok8 ? i / TOPK : atomicAdd(&s_cur[le], 1));
if (!dry) {
route_token[r] = i / TOPK;
route_w[r] = T == 1 || ONE ? s_pw[i] : __ldcg(weights + i);
ss[r] = 0.f;
}
}
if (!dry) token_route[i] = r;
}
}
RPT(8);
__syncthreads();
}
if (PONLY && rdy != nullptr && rdy_n == 1) {
PDL_WAIT();
if (tid == 0) asm volatile("st.release.gpu.global.u32 [%0], 1;" :: "l"(rdy) : "memory");
return;
}
if (rdy_n > 0) PDL_WAIT();
}

void route_plan(torch::Tensor partial, int64_t nparts, torch::Tensor bias, double mult, double eps, torch::Tensor ids,
torch::Tensor weights, torch::Tensor local_start, torch::Tensor plan, torch::Tensor route_token,
torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss, int64_t pstride, int64_t tstride) {
const int T = ids.size(0);
const int nt = T <= 8 ? 1 : T <= 64 ? 2 : 4;
const int lo_off = (int)(tstride >> 32);
tstride &= 0xffffffffll;
auto stream = c10::cuda::getCurrentCUDAStream();
const bool batch = T > 64;
const int threads = std::abs(nparts) > (T <= 8 ? RP_WIDE8 : RP_WIDE) || (T > RP_WIDE_T && T <= RP_WIDE_TMAX) ? 1024 : 256;
TORCH_CHECK(!batch || T * TOPK <= RP_MAXR * threads, "route_plan: too many routes for RP_MAXR");
const bool wpt = RP_WPT_T && T >= RP_WPT_T && T * TOPK <= RP_MAXR * 256 && nparts <= 4;
const bool one = RP_ONE && T >= 2 && T <= 8 && std::abs(nparts) <= RP_ONE_MAXP;
launch_pdl(one ? route_plan_kernel<false, false, false, true>
: wpt ? route_plan_kernel<true, true> : batch ? route_plan_kernel<true> : route_plan_kernel<false>,
dim3(one ? 1 : wpt ? (T + 7) / 8 : T), dim3(one ? 1024 : wpt ? 256 : threads), 0, stream, 1,
partial.data_ptr<float>(), (int)nparts, T, pstride ? (size_t)pstride : (size_t)T * NEXP, tstride ? (int)tstride : NEXP,
bias.data_ptr<float>(), (float)mult, (float)eps, ids.data_ptr<int>(),
weights.data_ptr<float>(), local_start.data_ptr<int>(), plan.data_ptr<int>(), route_token.data_ptr<int>(),
route_w.data_ptr<float>(), token_route.data_ptr<int>(), ss.data_ptr<float>(), 8 * nt, D / (16 * nt), D / (32 * nt), 0,
lo_off, 0, 1, nullptr, 0
);
}

void moe_plan(torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor local_start, torch::Tensor plan,
torch::Tensor route_token, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss) {
const int T = topk_ids.size(0);
const int nt = T <= 8 ? 1 : T <= 64 ? 2 : 4;
auto stream = c10::cuda::getCurrentCUDAStream();
prep_kernel<<<1, PLAN_THREADS, 0, stream>>>(topk_ids.data_ptr<int>(), topk_w.data_ptr<float>(),
local_start.data_ptr<int>(), T, plan.data_ptr<int>(),
route_token.data_ptr<int>(), route_w.data_ptr<float>(),
token_route.data_ptr<int>(), ss.data_ptr<float>(), 8 * nt,
D / (16 * nt), D / (32 * nt));
}
""" + _H4 + r"""
""" + _H2 + r"""
""" + _H12 + r"""
__device__ __forceinline__ bool mbar_test(uint32_t a, int parity) {
	uint32_t ok;
	asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
							 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
	return ok;
}

#define FU_WD_START
#define FU_WD_CHECK
#define FU_GINW 1
#define BND2_PU 1
#define FU_PFENCE 1
__device__ __forceinline__ void fu_war_fence(bool refill) {
	if (FU_PFENCE == 1 ? refill : FU_PFENCE == 2 ? refill && blockIdx.x == 0xffffffffu : false)
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void fu_war_cfence() {
}
""" + _H6 + r"""
""" + _H17 + r"""

__device__ __forceinline__ uint64_t l2_evict_first() {
	uint64_t pol;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
	return pol;
}
""" + _H29 + r"""

extern __shared__ __align__(128) unsigned char smem_raw[];

#define FU_NT3_D1 1
__host__ __device__ constexpr int fu_dnb(int nt) { return FU_NT3_D1 && nt == 3 ? 1 : 2; }
#define FU_NT3B 1
#define FU_BSTEP 0
__device__ unsigned g_fphase[512][16][8];
#define FU_NOWAIT 0
#define FU_SC4 0
#define FU_ISC_SC 1
#define FU_ISC_FLAGS 0
#define FU_R10_PREW 1
#define FU_W4E_PREW 1
#define FU_ISC_SLEEP 64
#define FU_ISC_IP 3
#define FU_ISC_GATE 1
#define FU_SC 0
#define FU_STG 0
#define FU_CW 0
#define FU_EW1 4
#define FU_P18 0
#define BND2_LEAN 1
template <bool GATED, int NT, int WR, int STAGES, int KS = 1, int SLOTB = 0, bool FAT = false, bool EW = false>
__device__ __forceinline__ void fused_consume(const unsigned char* smem_raw, uint32_t full0, uint32_t empty0, int& n,
int e, int rb, int rbase, int m, int RP, float gsc,
__nv_bfloat16* __restrict__ inter_k, float* __restrict__ y,
float* __restrict__ ss, const __nv_bfloat16* __restrict__ post_w,
float* red_base, int kh = 0, size_t ystride = 0, int* cnt = nullptr,
uint32_t ew_full = 0, int nst_rt = 0, uint32_t ew_prev = 0,
int ew_prev_par = 0, int rh = 0
, bool rt_gated = GATED
) {
constexpr int WK = 8 / WR;
constexpr int CHK = KCH / WK / KS;
constexpr int WPART = WR * 1152, XPART = 8 * NT * 128;
constexpr int SLOT = SLOTB ? SLOTB : WK * (WPART + XPART);
constexpr bool P18 = FU_P18 && EW && (FU_P18 == 1 || WR == 4);
constexpr bool LEAN = BND2_LEAN && EW && !P18 && !FU_CW;
static_assert(!P18 || STAGES % 2 == 0, "FU_P18: an even ring");
constexpr int CT = FAT ? 512 : 256, KP = FAT ? 2 * WK : WK, SPG = FAT ? STAGES / 2 : STAGES;
static_assert(!FAT || (KS == 1 && STAGES % 2 == 0), "FAT: one K part a down item, an even ring");
const int tid = threadIdx.x, warp = (tid >> 5) & 7, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int grp = FAT ? tid >> 8 : 0;
const int wr = warp % WR, kp = warp / WR, kpf = kp + grp * WK;
float (*red)[KP > 1 ? KP - 1 : 1][2][NT][32][4] = reinterpret_cast<float (*)[KP > 1 ? KP - 1 : 1][2][NT][32][4]>(red_base);
constexpr bool EW1 = EW && ((FU_EW1 >> (NT - 1)) & 1);
const bool DN = !GATED && !(EW1 && rt_gated);
const bool HM = FU_RH && DN && WR == 4;
const bool HM2 = FU_RH2 && DN && WR == 2;
const int blk = HM ? ((wr >> 1) << 2) + (kp << 1) + (wr & 1) : HM2 ? (wr << 2) + kp : kp * WR + wr;
const unsigned char* w_rd = smem_raw + blk * 1152 + lane * 16;
const unsigned char* s_rd = smem_raw + blk * 1152 + 1024 + lane * 2;
const unsigned char* x_rd = smem_raw + 9216 + (HM && rh ? ((wr >> 1) << 11) + kp * 128 : HM2 && rh ? (wr << 12) + kp * 128 : kp * 128);
const int ntiles = (m + 7) >> 3;
int xo[NT][2];
#pragma unroll
for (int t = 0; t < NT; t++) {
const int key = (rbase + t * 8 + g) & 7;
xo[t][0] = (t * 8 + g) * WK * 128 + (((2 * q) ^ key) << 4);
xo[t][1] = (t * 8 + g) * WK * 128 + (((2 * q + 1) ^ key) << 4);
}
float acc[2][NT][4];
#pragma unroll
for (int a = 0; a < 2; a++)
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[a][t][i] = 0.f;
constexpr bool KADD = FU_TS && NT == 2 && KS > 1;
const int nlim = EW && nst_rt ? nst_rt : CHK;
auto run = [&](auto nte_c) {
constexpr int NTE = decltype(nte_c)::value;
for (int cg = 0; cg < nlim; cg += STAGES) {
const int ph = (static_cast<uint32_t>(n + cg) / STAGES) & 1;
#pragma unroll
for (int uu = 0; uu < SPG; uu++) {
const int u = FAT ? 2 * uu + grp : uu;
const int k = n + cg + u;
if constexpr (LEAN) mbar_wait(full0 + 8 * u, ph);
else if (cg + u > 0 && (!P18 || !(u & 1))) mbar_wait(full0 + 8 * (P18 ? u >> 1 : u), (k / STAGES) & 1);
const int so = P18 ? (u >> 1) * 2 * SLOT + (u & 1) * 9216 : u * SLOT;
const int sx = P18 ? (u >> 1) * 2 * SLOT + 9216 + (u & 1) * (SLOT - 9216) : u * SLOT;
const uint32_t emp = empty0 + 8 * (P18 ? u >> 1 : u);
const bool rel = !P18 || (u & 1);
const uint4 wv0 = *reinterpret_cast<const uint4*>(w_rd + so);
const uint4 wv1 = *reinterpret_cast<const uint4*>(w_rd + so + 512);
const uint32_t s0 = *reinterpret_cast<const uint16_t*>(s_rd + so);
const uint32_t s1 = *reinterpret_cast<const uint16_t*>(s_rd + so + 64);
if constexpr (NTE == 8 || (FU_BSTEP && NTE == 4) || (FU_NT3B && NT == 3 && NTE == 3)) {
const uint32_t va = scale_pair(s0, 0x4140u), vb = scale_pair(s1, 0x4140u);
const uint32_t sg[2] = {FU_HSEL ? half_lo(va) : scale_pair(s0, 0x4040u), FU_HSEL ? half_lo(vb) : scale_pair(s1, 0x4040u)};
const uint32_t sg8[2] = {FU_HSEL ? half_hi(va) : scale_pair(s0, 0x4141u), FU_HSEL ? half_hi(vb) : scale_pair(s1, 0x4141u)};
#pragma unroll
for (int j = 0; j < 4; j++) {
uint32_t af[2][4];
#pragma unroll
for (int a = 0; a < 2; a++) dequant(word_of(a ? wv1 : wv0, j), sg[a], sg8[a], af[a], nullptr);
#pragma unroll
for (int t = 0; t < NTE; t++) {
const uint2 bb = *reinterpret_cast<const uint2*>(x_rd + sx + xo[t][j >> 1] + (j & 1) * 8);
mma16816(acc[0][t], af[0][0], af[0][1], af[0][2], af[0][3], bb.x, bb.y);
mma16816(acc[1][t], af[1][0], af[1][1], af[1][2], af[1][3], bb.x, bb.y);
}
}
if (rel) fu_war_cfence();
if constexpr (LEAN) mbar_arrive(emp);
else
{
__syncwarp();
if (lane == 0 && rel) mbar_arrive(emp);
}
continue;
}
uint4 xb[NTE][2];
#pragma unroll
for (int t = 0; t < NTE; t++) {
xb[t][0] = *reinterpret_cast<const uint4*>(x_rd + sx + xo[t][0]);
xb[t][1] = *reinterpret_cast<const uint4*>(x_rd + sx + xo[t][1]);
}
if (rel) fu_war_cfence();
if constexpr (LEAN) mbar_arrive(emp);
else
{
__syncwarp();
if (lane == 0 && rel) mbar_arrive(emp);
}
const uint32_t va = scale_pair(s0, 0x4140u), vb = scale_pair(s1, 0x4140u);
const uint32_t sg[2] = {FU_HSEL ? half_lo(va) : scale_pair(s0, 0x4040u), FU_HSEL ? half_lo(vb) : scale_pair(s1, 0x4040u)};
const uint32_t sg8[2] = {FU_HSEL ? half_hi(va) : scale_pair(s0, 0x4141u), FU_HSEL ? half_hi(vb) : scale_pair(s1, 0x4141u)};
#pragma unroll
for (int j = 0; j < 4; j++) {
#pragma unroll
for (int a = 0; a < 2; a++) {
uint32_t af[4];
dequant(word_of(a ? wv1 : wv0, j), sg[a], sg8[a], af, nullptr);
#pragma unroll
for (int t = 0; t < NTE; t++) {
const uint4& x = xb[t][j >> 1];
mma16816(acc[a][t], af[0], af[1], af[2], af[3], (j & 1) ? x.z : x.x, (j & 1) ? x.w : x.y);
}
}
}
}
}
};
if constexpr (NT == 1) run(std::integral_constant<int, 1>{});
else if constexpr (NT == 2) {
if (ntiles == 1) run(std::integral_constant<int, 1>{});
else run(std::integral_constant<int, 2>{});
} else if constexpr (NT == 3) {
if (ntiles == 1) run(std::integral_constant<int, 1>{});
else if (ntiles == 2) run(std::integral_constant<int, 2>{});
else run(std::integral_constant<int, 3>{});
} else if constexpr (NT == 4) {
if (ntiles == 1) run(std::integral_constant<int, 1>{});
else if (ntiles == 2) run(std::integral_constant<int, 2>{});
else if (ntiles == 3) run(std::integral_constant<int, 3>{});
else run(std::integral_constant<int, 4>{});
} else {
if (ntiles == 1) run(std::integral_constant<int, 1>{});
else if (ntiles == 2) run(std::integral_constant<int, 2>{});
else if (ntiles <= 4) run(std::integral_constant<int, 4>{});
else run(std::integral_constant<int, 8>{});
}
n += nlim;
if constexpr (EW) {
static_assert(KS == 1 && !FAT, "FU_EW: whole items");
float4* d = reinterpret_cast<float4*>(red_base) + warp * (2 * NT * 32) + lane;
if constexpr (fu_dnb(NT) == 1) {
if (ew_prev) mbar_wait(ew_prev, ew_prev_par);
}
#pragma unroll
for (int a = 0; a < 2; a++)
#pragma unroll
for (int t = 0; t < NT; t++) d[(a * NT + t) * 32] = make_float4(acc[a][t][0], acc[a][t][1], acc[a][t][2], acc[a][t][3]);
__syncwarp();
if (lane == 0) mbar_arrive(ew_full);
return;
}
if constexpr (KP > 1) {
if (kpf > 0) {
#pragma unroll
for (int a = 0; a < 2; a++)
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) red[wr][kpf - 1][a][t][lane][i] = acc[a][t][i];
}
bar_sync(1, CT);
}
if (kpf == 0) {
if constexpr (KP > 1) {
#pragma unroll
for (int p = 0; p < KP - 1; p++)
#pragma unroll
for (int a = 0; a < 2; a++)
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[a][t][i] += red[wr][p][a][t][lane][i];
}
const int pr = rb * WR + wr;
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int row = g + 8 * (i >> 1);
const int tok = t * 8 + 2 * q + (i & 1);
if (tok < m) {
const int r = rbase + tok;
if (GATED) {
const float hg = acc[0][t][i] * gsc, hu = acc[1][t][i] * gsc;
const int col = pr * 16 + row, kc = col >> 6;
inter_k[(((size_t)(kc % CHK) * RP + r) * WK + kc / CHK) * 64 + ((((col >> 3) & 7) ^ (r & 7)) << 3) +
(col & 7)] = __float2bfloat16(hg * __frcp_rn(1.f + __expf(-hg)) * hu);
} else {
float* yr = y + kh * ystride + (size_t)r * D + pr * 32 + row;
yr[0] = acc[0][t][i] * gsc;
yr[16] = acc[1][t][i] * gsc;
}
}
}
}
if constexpr (!GATED && KS > 1 && !KADD) {
__shared__ int s_last;
__threadfence();
bar_sync(1, 256);
if (tid == 0) s_last = (atomicAdd(cnt, 1) + 1) % KS == 0;
bar_sync(1, 256);
if (!s_last) return;
__threadfence();
if (kp == 0) {
const int pr = rb * WR + wr;
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int row = g + 8 * (i >> 1);
const int tok = t * 8 + 2 * q + (i & 1);
acc[0][t][i] *= gsc;
acc[1][t][i] *= gsc;
if (tok < m) {
float* yr = y + (size_t)(rbase + tok) * D + pr * 32 + row;
#pragma unroll
for (int o = 0; o < KS; o++)
if (o != kh) {
acc[0][t][i] += __ldcg(yr + o * ystride);
acc[1][t][i] += __ldcg(yr + o * ystride + 16);
}
yr[0] = acc[0][t][i];
yr[16] = acc[1][t][i];
}
}
gsc = 1.f;
}
}
if (kpf == 0) {
const int pr = rb * WR + wr;
if (GATED) {
asm volatile("fence.proxy.async.global;" ::: "memory");
} else if (!KADD) {
const int ga = 2 * pr;
const float pw[4] = {1.f + __bfloat162float(post_w[ga * 16 + g]), 1.f + __bfloat162float(post_w[ga * 16 + g + 8]),
1.f + __bfloat162float(post_w[ga * 16 + 16 + g]), 1.f + __bfloat162float(post_w[ga * 16 + 24 + g])};
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const float v0 = acc[0][t][e2] * gsc * pw[0], v1 = acc[0][t][e2 + 2] * gsc * pw[1];
const float v2 = acc[1][t][e2] * gsc * pw[2], v3 = acc[1][t][e2 + 2] * gsc * pw[3];
float p = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
const int tok = t * 8 + 2 * q + e2;
if (g == 0 && tok < m) atomicAdd(&ss[rbase + tok], p);
}
}
}
if (GATED || KP > 1) bar_sync(1, CT);
}

#define FU_EWB 0
struct EwItem { int e, rb, rbase, m, gid, gated; float gsc; int kh, sp; };
__device__ __forceinline__ int* fu_rh_smem() {
__shared__ int t[4];
return t;
}
struct DiscardList { const char* p[8]; unsigned long long n[8]; int cnt; };
static DiscardList g_dis{};
#define FU_EWS 4
static_assert(!FU_EWS || !FU_EWB, "FU_EWS stages in the FU_EWB 0 layout");
template <int NT, int WR, int EWN = 1, bool SSD = false, bool RTS = false, bool RH = false>
__device__ __forceinline__ void fused_ew(const float4* dump, unsigned char* stg, uint32_t ewf0, uint32_t ewe0,
const EwItem* s_ewit, __nv_bfloat16* __restrict__ inter_k, int RP,
float* __restrict__ y, float* __restrict__ ss,
const __nv_bfloat16* __restrict__ post_w, int* done,
unsigned long long* fdbits, int ewi = 0, size_t ystride = 0,
int* kcnt = nullptr, int tks = 1, uint32_t ewst0 = 0, float* pfb = nullptr,
float4 rq0 = float4{}, float4 rq1 = float4{}, bool rton = false) {
constexpr int WK = 8 / WR, CHK = KCH / WK, DUMP = 8 * 2 * NT * 32, WPE = WR / EWN;
static_assert(WR % EWN == 0, "FU_EWN: row warps split evenly");
constexpr bool THK = FU_TH > 0 && !FU_TS && FU_THNT(NT) && WR == 4 && !RH;
static_assert(!RH || ((WR == 4 || WR == 2) && EWN == 2), "FU_RH: two epilogue warps");
const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
auto ew_sync = [&]() { if constexpr (EWN > 1) asm volatile("bar.sync 3, %0;" :: "n"(32 * EWN) : "memory"); };
static_assert(!RTS || NT == 1, "FU_RT: the one-tile instance");
float rta = 1.f, rtb = 1.f;
bool rtd = false;
for (int k = 0;; k++) {
const int b = k & 1;
bool pf_ok = false;
mbar_wait(ewf0 + 8 * b, (k >> 1) & 1);
const EwItem it = s_ewit[b];
if (it.gated < 0) break;
if constexpr (RH && WR == 2) {
const int irh = fu_rh_smem()[2 + b];
if (irh) {
const float4* d = dump + (fu_dnb(NT) == 1 ? 0 : b) * DUMP + lane;
const int m = it.m;
const float gsc = it.gsc;
float* st = reinterpret_cast<float*>(stg);
const int h = irh - 1, r0 = h * 32 + ewi * 16, base = it.rb * WR * 32 + r0;
const float pw0 = 1.f + __bfloat162float(post_w[base + g]), pw1 = 1.f + __bfloat162float(post_w[base + g + 8]);
float4 a0 = d[(0 * 2 + ewi) * NT * 32];
#pragma unroll
for (int w = 1; w < 8; w++) {
const float4 u0 = d[(w * 2 + ewi) * NT * 32];
a0.x += u0.x; a0.y += u0.y; a0.z += u0.z; a0.w += u0.w;
}
const float v0[4] = {a0.x * gsc, a0.y * gsc, a0.z * gsc, a0.w * gsc};
#pragma unroll
for (int i = 0; i < 4; i++) {
const int tok = 2 * q + (i & 1), row = g + 8 * (i >> 1);
if (tok < m) st[tok * (WR * 32) + r0 + row] = v0[i];
}
float pv[2];
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
if constexpr (SSD) {
const float x0 = __fmul_rn(v0[e2], pw0), x1 = __fmul_rn(v0[e2 + 2], pw1);
float v = __fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1));
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
pv[e2] = v;
} else {
const float x0 = v0[e2] * pw0, x1 = v0[e2 + 2] * pw1;
float v = x0 * x0 + x1 * x1;
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (g == 0 && 2 * q + e2 < m) atomicAdd(&ss[it.rbase + 2 * q + e2], v);
}
}
if constexpr (SSD) {
__shared__ float s_rhss2[2][4];
if (ewi == 1 && g == 0) {
s_rhss2[0][q] = pv[0];
s_rhss2[1][q] = pv[1];
}
__syncwarp();
ew_sync();
if (ewi == 0 && g == 0) {
#pragma unroll
for (int e2 = 0; e2 < 2; e2++)
if (2 * q + e2 < m)
ss[(size_t)(it.rbase + 2 * q + e2) * ((128 / WR) * EWN) + it.rb * EWN + h] = __fadd_rn(pv[e2], s_rhss2[e2][q]);
}
} else {
__syncwarp();
ew_sync();
}
for (int p2 = ewi * 32 + lane; p2 < m * 8; p2 += 64) {
const int tok = p2 >> 3, j = h * 8 + (p2 & 7);
*reinterpret_cast<float4*>(y + (size_t)(it.rbase + tok) * D + it.rb * WR * 32 + j * 4) =
*reinterpret_cast<const float4*>(st + tok * (WR * 32) + j * 4);
}
__syncwarp();
ew_sync();
if (lane == 0) mbar_arrive(ewe0 + 8 * b);
continue;
}
}
if constexpr (RH && WR == 4) {
const int irh = fu_rh_smem()[2 + b];
if (irh) {
const float4* d = dump + (fu_dnb(NT) == 1 ? 0 : b) * DUMP + lane;
const int m = it.m;
const float gsc = it.gsc;
float* st = reinterpret_cast<float*>(stg);
const int h = irh - 1, wr = 2 * h + ewi, base = (it.rb * WR + wr) * 32;
const float pw0 = 1.f + __bfloat162float(post_w[base + g]), pw1 = 1.f + __bfloat162float(post_w[base + g + 8]);
const float pw2 = 1.f + __bfloat162float(post_w[base + 16 + g]), pw3 = 1.f + __bfloat162float(post_w[base + 24 + g]);
float4 a0 = d[(ewi * 2 + 0) * NT * 32], a1 = d[(ewi * 2 + 1) * NT * 32];
#pragma unroll
for (int kk = 1; kk < 4; kk++) {
const float4 u0 = d[((ewi + 2 * kk) * 2 + 0) * NT * 32], u1 = d[((ewi + 2 * kk) * 2 + 1) * NT * 32];
a0.x += u0.x; a0.y += u0.y; a0.z += u0.z; a0.w += u0.w;
a1.x += u1.x; a1.y += u1.y; a1.z += u1.z; a1.w += u1.w;
}
const float v0[4] = {a0.x * gsc, a0.y * gsc, a0.z * gsc, a0.w * gsc};
const float v1[4] = {a1.x * gsc, a1.y * gsc, a1.z * gsc, a1.w * gsc};
#pragma unroll
for (int i = 0; i < 4; i++) {
const int tok = 2 * q + (i & 1), row = g + 8 * (i >> 1);
if (tok < m) {
st[tok * (WR * 32) + wr * 32 + row] = v0[i];
st[tok * (WR * 32) + wr * 32 + 16 + row] = v1[i];
}
}
float pv[2];
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
if constexpr (SSD) {
const float x0 = __fmul_rn(v0[e2], pw0), x1 = __fmul_rn(v0[e2 + 2], pw1);
const float x2 = __fmul_rn(v1[e2], pw2), x3 = __fmul_rn(v1[e2 + 2], pw3);
float v = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)), __fmul_rn(x2, x2)), __fmul_rn(x3, x3));
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
pv[e2] = v;
} else {
const float x0 = v0[e2] * pw0, x1 = v0[e2 + 2] * pw1, x2 = v1[e2] * pw2, x3 = v1[e2 + 2] * pw3;
float v = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (g == 0 && 2 * q + e2 < m) atomicAdd(&ss[it.rbase + 2 * q + e2], v);
}
}
if constexpr (SSD) {
__shared__ float s_rhss[2][4];
if (ewi == 1 && g == 0) {
s_rhss[0][q] = pv[0];
s_rhss[1][q] = pv[1];
}
__syncwarp();
ew_sync();
if (ewi == 0 && g == 0) {
#pragma unroll
for (int e2 = 0; e2 < 2; e2++)
if (2 * q + e2 < m)
ss[(size_t)(it.rbase + 2 * q + e2) * ((128 / WR) * EWN) + it.rb * EWN + h] = __fadd_rn(pv[e2], s_rhss[e2][q]);
}
} else {
__syncwarp();
ew_sync();
}
for (int p2 = ewi * 32 + lane; p2 < m * 16; p2 += 64) {
const int tok = p2 >> 4, j = h * 16 + (p2 & 15);
*reinterpret_cast<float4*>(y + (size_t)(it.rbase + tok) * D + it.rb * WR * 32 + j * 4) =
*reinterpret_cast<const float4*>(st + tok * (WR * 32) + j * 4);
}
__syncwarp();
ew_sync();
if (lane == 0) mbar_arrive(ewe0 + 8 * b);
continue;
}
}
const float4* d = dump + (fu_dnb(NT) == 1 ? 0 : b) * DUMP + lane;
const int m = it.m;
const float gsc = it.gsc;
if constexpr (RTS) {
if (it.gated && !rtd && rton) {
const float sl = (((((((rq0.x + rq0.y) + rq0.z) + rq0.w) + rq1.x) + rq1.y) + rq1.z) + rq1.w);
const int b0 = lane & ~3;
const float s0 = __shfl_sync(0xffffffffu, sl, b0), s1 = __shfl_sync(0xffffffffu, sl, b0 + 1);
const float s2 = __shfl_sync(0xffffffffu, sl, b0 + 2), s3 = __shfl_sync(0xffffffffu, sl, b0 + 3);
const float rtl = rsqrtf((((s0 + s1) + s2) + s3) / 4096 + 1e-5f);
rta = __shfl_sync(0xffffffffu, rtl, 8 * q);
rtb = __shfl_sync(0xffffffffu, rtl, 8 * q + 4);
rtd = true;
}
}
const float gsa = RTS ? gsc * rta : gsc, gsb = RTS ? gsc * rtb : gsc;
if (it.gated) {
__nv_bfloat16* st = reinterpret_cast<__nv_bfloat16*>(stg);
#pragma unroll
for (int wj = 0; wj < WPE; wj++)
#pragma unroll
for (int t = 0; t < NT; t++) {
const int wr = ewi * WPE + wj;
if (t * 8 >= m) continue;
float4 gs = d[((wr * 2 + 0) * NT + t) * 32], us = d[((wr * 2 + 1) * NT + t) * 32];
#pragma unroll
for (int kp = 1; kp < WK; kp++) {
const float4 a = d[(((kp * WR + wr) * 2 + 0) * NT + t) * 32], u = d[(((kp * WR + wr) * 2 + 1) * NT + t) * 32];
gs.x += a.x; gs.y += a.y; gs.z += a.z; gs.w += a.w;
us.x += u.x; us.y += u.y; us.z += u.z; us.w += u.w;
}
const float gv[4] = {gs.x, gs.y, gs.z, gs.w}, uv[4] = {us.x, us.y, us.z, us.w};
if constexpr ((FU_EWS >> (NT - 1)) & 1) {
float hv4[4];
#pragma unroll
for (int i = 0; i < 4; i++) {
const float sc = RTS ? ((i & 1) ? gsb : gsa) : gsc;
const float hg = gv[i] * sc, hu = uv[i] * sc;
float ex, rc;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(hg * -1.4426950408889634f));
asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(1.f + ex));
hv4[i] = hg * rc * hu;
}
#pragma unroll
for (int i = 0; i < 4; i++) {
const int tok = t * 8 + 2 * q + (i & 1), row = g + 8 * (i >> 1);
if (tok < m) st[tok * (WR * 16) + wr * 16 + row] = __float2bfloat16(hv4[i]);
}
continue;
}
#pragma unroll
for (int i = 0; i < 4; i++) {
const int tok = t * 8 + 2 * q + (i & 1), row = g + 8 * (i >> 1);
if (tok < m) {
const float sc = RTS ? ((i & 1) ? gsb : gsa) : gsc;
const float hg = gv[i] * sc, hu = uv[i] * sc;
const __nv_bfloat16 hv = __float2bfloat16(__fdividef(hg, 1.f + __expf(-hg)) * hu);
st[tok * (WR * 16) + wr * 16 + row] = hv;
}
}
}
__syncwarp();
ew_sync();
for (int p = ewi * 32 + lane; p < m * 2 * WR; p += 32 * EWN) {
constexpr int PPR = WR * 2;
const int tok = p / PPR, pc = p % PPR, r = it.rbase + tok;
const int col0 = it.rb * WR * 16 + pc * 8, kc = col0 >> 6, c16 = (col0 >> 3) & 7;
const size_t row = FU_FD ? ((size_t)(kc / WK) * RP + r) * WK + kc % WK : ((size_t)(kc % CHK) * RP + r) * WK + kc / CHK;
*reinterpret_cast<uint4*>(inter_k + row * 64 + ((c16 ^ (r & 7)) << 3)) =
*reinterpret_cast<const uint4*>(st + tok * (WR * 16) + pc * 8);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
__syncwarp();
ew_sync();
if (ewi == 0 && lane == 0) {
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(done + it.gid) : "memory");
asm volatile("red.release.gpu.global.or.b64 [%0], %1;" :: "l"(fdbits + 2 * it.gid + (it.rb >> 6)),
"l"(1ull << (it.rb & 63)) : "memory");
}
} else {
float* st = reinterpret_cast<float*>(stg);
constexpr int F4 = WR * 8;
auto ssd_store = [&]() {
constexpr int NSLOT = (128 / WR) * EWN;
#pragma unroll
for (int t = 0; t < NT; t++) {
if (t * 8 >= m) continue;
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const int tok = t * 8 + 2 * q + e2;
float pv = 0.f;
#pragma unroll
for (int wj = 0; wj < WPE; wj++) {
const int wr = ewi * WPE + wj;
const int base = (it.rb * WR + wr) * 32;
const float* sr = st + tok * (WR * 32) + wr * 32;
const float x0 = __fmul_rn(sr[g], 1.f + __bfloat162float(post_w[base + g]));
const float x1 = __fmul_rn(sr[g + 8], 1.f + __bfloat162float(post_w[base + g + 8]));
const float x2 = __fmul_rn(sr[16 + g], 1.f + __bfloat162float(post_w[base + 16 + g]));
const float x3 = __fmul_rn(sr[24 + g], 1.f + __bfloat162float(post_w[base + 24 + g]));
pv = __fadd_rn(pv, __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)), __fmul_rn(x2, x2)),
__fmul_rn(x3, x3)));
}
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) pv = __fadd_rn(pv, __shfl_xor_sync(0xffffffffu, pv, o));
if (g == 0 && tok < m) ss[(size_t)(it.rbase + tok) * NSLOT + it.rb * EWN + ewi] = pv;
}
}
};
float p[NT][2];
#pragma unroll
for (int t = 0; t < NT; t++) p[t][0] = p[t][1] = 0.f;
#pragma unroll
for (int wj = 0; wj < WPE; wj++) {
const int wr = ewi * WPE + wj;
const int base = (it.rb * WR + wr) * 32;
const float pw0 = 1.f + __bfloat162float(post_w[base + g]), pw1 = 1.f + __bfloat162float(post_w[base + g + 8]);
const float pw2 = 1.f + __bfloat162float(post_w[base + 16 + g]), pw3 = 1.f + __bfloat162float(post_w[base + 24 + g]);
#pragma unroll
for (int t = 0; t < NT; t++) {
if (t * 8 >= m) continue;
float4 a0 = d[((wr * 2 + 0) * NT + t) * 32], a1 = d[((wr * 2 + 1) * NT + t) * 32];
#pragma unroll
for (int kp = 1; kp < WK; kp++) {
const float4 u0 = d[(((kp * WR + wr) * 2 + 0) * NT + t) * 32], u1 = d[(((kp * WR + wr) * 2 + 1) * NT + t) * 32];
a0.x += u0.x; a0.y += u0.y; a0.z += u0.z; a0.w += u0.w;
a1.x += u1.x; a1.y += u1.y; a1.z += u1.z; a1.w += u1.w;
}
float v0[4] = {a0.x * gsc, a0.y * gsc, a0.z * gsc, a0.w * gsc};
float v1[4] = {a1.x * gsc, a1.y * gsc, a1.z * gsc, a1.w * gsc};
if (THK && pf_ok) {
#pragma unroll
for (int i = 0; i < 4; i++) {
const int tok = t * 8 + 2 * q + (i & 1), row = g + 8 * (i >> 1);
if (tok < m) {
v0[i] += pfb[tok * (WR * 32) + wr * 32 + row];
v1[i] += pfb[tok * (WR * 32) + wr * 32 + 16 + row];
}
}
}
#pragma unroll
for (int i = 0; i < 4; i++) {
const int tok = t * 8 + 2 * q + (i & 1), row = g + 8 * (i >> 1);
if (tok < m) {
st[tok * (WR * 32) + wr * 32 + row] = v0[i];
st[tok * (WR * 32) + wr * 32 + 16 + row] = v1[i];
}
}
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
{
const float x0 = v0[e2] * pw0, x1 = v0[e2 + 2] * pw1, x2 = v1[e2] * pw2, x3 = v1[e2 + 2] * pw3;
p[t][e2] += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
}
}
}
}
#pragma unroll
for (int t = 0; t < NT; t++)
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
float v = p[t][e2];
if constexpr (SSD) {
const int tok = t * 8 + 2 * q + e2;
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
if (g == 0 && tok < m && t * 8 < m && (!it.sp || pf_ok))
ss[(size_t)(it.rbase + tok) * ((128 / WR) * EWN) + it.rb * EWN + ewi] = v;
} else {
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
const int tok = t * 8 + 2 * q + e2;
if (g == 0 && tok < m && (!it.sp || pf_ok)) atomicAdd(&ss[it.rbase + tok], v);
}
}
__syncwarp();
ew_sync();
if constexpr (FU_TSL || (FU_TAIL1 && NT == 1) || THK) {
if (pf_ok && ewi == 0 && lane == 0)
asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(kcnt + it.gid * (128 / WR) + it.rb) : "memory");
if (it.sp && FU_TSL != 3 && !pf_ok) {
int* const kc = kcnt + it.gid * (128 / WR) + it.rb;
int last = 0;
if (!last) {
for (int p2 = ewi * 32 + lane; p2 < m * F4; p2 += 32 * EWN) {
const int tok = p2 / F4, j = p2 % F4;
__stcg(reinterpret_cast<float4*>(y + it.kh * ystride + (size_t)(it.rbase + tok) * D + it.rb * WR * 32 + j * 4),
*reinterpret_cast<const float4*>(st + tok * (WR * 32) + j * 4));
}
__threadfence();
ew_sync();
if (ewi == 0 && lane == 0) last = (atomicAdd(kc, 1) + 1) % tks == 0;
{
last = __shfl_sync(0xffffffffu, last, 0);
}
}
if (last) {
__threadfence();
static_assert(F4 <= 32 && 32 % F4 == 0, "a token's pieces within one warp");
constexpr int TB = 4;
const int np = m * F4;
for (int base = ewi * 32; base < np; base += 32 * EWN * TB) {
float4 u[TB];
#pragma unroll
for (int i = 0; i < TB; i++) {
const int pc = base + i * 32 * EWN + lane;
u[i] = make_float4(0.f, 0.f, 0.f, 0.f);
if (pc < np) {
const size_t off = (size_t)(it.rbase + pc / F4) * D + it.rb * WR * 32 + (pc % F4) * 4;
for (int o = 0; o < tks; o++)
if (o != it.kh) {
const float4 w = __ldcg(reinterpret_cast<const float4*>(y + o * ystride + off));
u[i].x += w.x; u[i].y += w.y; u[i].z += w.z; u[i].w += w.w;
}
}
}
#pragma unroll
for (int i = 0; i < TB; i++) {
const int pc = base + i * 32 * EWN + lane;
if (base + i * 32 * EWN >= np) break;
float pp = 0.f;
if (pc < np) {
const int tok = pc / F4, j = pc % F4;
float4 v = *reinterpret_cast<const float4*>(st + tok * (WR * 32) + j * 4);
v.x += u[i].x; v.y += u[i].y; v.z += u[i].z; v.w += u[i].w;
__stcg(reinterpret_cast<float4*>(y + (size_t)(it.rbase + tok) * D + it.rb * WR * 32 + j * 4), v);
if constexpr (SSD) *reinterpret_cast<float4*>(st + tok * (WR * 32) + j * 4) = v;
const int col = it.rb * WR * 32 + j * 4;
const float w0 = 1.f + __bfloat162float(post_w[col]), w1 = 1.f + __bfloat162float(post_w[col + 1]);
const float w2 = 1.f + __bfloat162float(post_w[col + 2]), w3 = 1.f + __bfloat162float(post_w[col + 3]);
pp = v.x * w0 * v.x * w0 + v.y * w1 * v.y * w1 + v.z * w2 * v.z * w2 + v.w * w3 * v.w * w3;
}
#pragma unroll
for (int o = 1; o < F4; o <<= 1) pp += __shfl_xor_sync(0xffffffffu, pp, o);
if constexpr (!SSD)
if (pc < np && lane % F4 == 0) atomicAdd(&ss[it.rbase + pc / F4], pp);
}
}
}
ew_sync();
__syncwarp();
if (lane == 0) mbar_arrive(ewe0 + 8 * b);
continue;
}
}
for (int p2 = ewi * 32 + lane; p2 < m * F4; p2 += 32 * EWN) {
const int tok = p2 / F4, j = p2 % F4;
*reinterpret_cast<float4*>(y + (pf_ok ? 0 : it.kh) * ystride + (size_t)(it.rbase + tok) * D + it.rb * WR * 32 + j * 4) =
*reinterpret_cast<const float4*>(st + tok * (WR * 32) + j * 4);
}
}
__syncwarp();
ew_sync();
if (lane == 0) mbar_arrive(ewe0 + 8 * b);
}
}

#define FU_CLAIM 2
#define FU_YLD 96
#define FU_PREFETCH 0
#define FU_EARLY 0
#define FU_INTERLEAVE 0
#define FU_GIN_R 1024
#define FU_GIN 1
#define FU_EF 0
__device__ long long g_ftrace[512][24][6];
#define FU_TWAIT(STMT, K, F) STMT
#define FU_CLK(v)
#define FU_PADD(K, V)

#define FU_DEC 3
#define FU_TAILPF 0
#define FU_PFW 0
#define FU_EXACT 0
static_assert(!(FU_SC4 && FU_EXACT), "FU_SC4: every CTA takes its block index's item");
#define FU_WG2_UNROLL 1
constexpr int kWg2Unroll = FU_WG2_UNROLL;

template <int NT, int WR, int STAGES, int KS>
__device__ __noinline__ int fused_consume_kpart(const unsigned char* smem_raw, uint32_t full0, uint32_t empty0, int n,
int e, int rb, int rbase, int m, int RP, float gsc,
__nv_bfloat16* __restrict__ inter_k, float* __restrict__ y,
float* __restrict__ ss, const __nv_bfloat16* __restrict__ post_w,
float* red_base, int kh, size_t ystride, int* cnt) {
fused_consume<false, NT, WR, STAGES, KS>(smem_raw, full0, empty0, n, e, rb, rbase, m, RP, gsc, inter_k, y, ss, post_w,
red_base, kh, ystride, cnt);
return n;
}

#define FU_WG4_SC 4

#define FU_WG4_V2 1
#define FU_WG4_G4 1
#define FU_WG4_MR 0
#define FU_WG4_NB 2
#define FU_WG4_ER 1
#define FU_WG4_GC 1
constexpr int FU_WG4_THREADS = FU_WG4_MR ? 640 : 544;
#define FU_WG4_NNS 0
#define FU_WG4_RT 0
#define FU_WG4_FS 0
#define FU_WG4_EPX 0

__device__ __forceinline__ float (*wg4_ssr())[2][64] {
__shared__ float s_ssr[4][2][64];
return s_ssr;
}
template <bool GATED, int STAGES>
__device__ __forceinline__ void fused_consume_wg4c(const unsigned char* ring, uint32_t ring_s, uint32_t full0,
uint32_t empty0, int& n, int rb, int rbase, int m, int RP,
float gsc, __nv_bfloat16* __restrict__ inter_k,
float* __restrict__ y, float* __restrict__ ss,
const __nv_bfloat16* __restrict__ post_w, int* done_g, int*& pend,
bool gated_rt = GATED) {
const bool gt = FU_WG4_RT ? gated_rt : GATED;
float (*s_ssr)[2][64] = wg4_ssr();
constexpr int SC = FU_WG4_SC, CHK = KCH / SC, WB = 9216 * SC, SLOT = SC * (9216 + 64 * 128);
constexpr int GS = FU_WG4_G4 ? 4 : 2, NG = 4 / GS, NB = FU_WG4_NB, GC = FU_WG4_GC;
constexpr bool OWN = NB == 1 || FU_WG4_ER;
static_assert(GC == 1 || (NG == 1 && SC % GC == 0), "commit groups of whole chunks");
static_assert((SC * NG / GC) % NB == 0, "a stage's commit groups cycle through the buffers");
const int tid = threadIdx.x, wq = tid >> 7, w = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int pair = 2 * wq + (w & 1), half = w >> 1;
const unsigned char* w_rd = ring + pair * 1152 + half * 512 + lane * 16;
const unsigned char* s_rd = ring + pair * 1152 + 1024 + half * 64 + lane * 2;
const int ntiles = (m + 7) >> 3;
float acc[32];
if (!gt) asm volatile("prefetch.global.L1 [%0];" :: "l"(post_w + (rb * 8 + pair) * 32 + half * 16 + g));
const int u0 = __shfl_sync(0xffffffffu, n % STAGES, 0), ph0 = __shfl_sync(0xffffffffu, (n / STAGES) & 1, 0);
auto run = [&](auto n_c) {
constexpr int NN = decltype(n_c)::value;
uint32_t af[NB][GC * GS][4];
int u = u0, ph = ph0, up = 0;
auto body = [&](auto first_c, int so, uint64_t ds, int rel, int cur) {
constexpr bool FIRST = decltype(first_c)::value;
#pragma unroll
for (int i = 0; i < SC; i++) {
FU_CLK(c0);
const uint4 wv = *reinterpret_cast<const uint4*>(w_rd + so + i * 9216);
const uint32_t s0 = *reinterpret_cast<const uint16_t*>(s_rd + so + i * 9216);
const uint32_t sv = scale_pair(s0, 0x4140u);
const uint32_t sg = FU_HSEL ? half_lo(sv) : scale_pair(s0, 0x4040u), sg8 = FU_HSEL ? half_hi(sv) : scale_pair(s0, 0x4141u);
#pragma unroll
for (int h = 0; h < NG; h++) {
const int gi = (i * NG + h) / GC, ab = gi % NB, ci = i % GC;
#pragma unroll
for (int j = 0; j < GS; j++) {
dequant(word_of(wv, h * GS + j), sg, sg8, af[ab][ci * GS + j], nullptr);
}
FU_CLK(c1);
FU_PADD(0, c1 - c0);
if (ci == GC - 1) {
wg_fence();
FU_CLK(c1f);
FU_PADD(4, c1f - c1);
#pragma unroll
for (int c = 0; c < GC; c++)
#pragma unroll
for (int j = 0; j < GS; j++) {
const uint64_t d = ds + (uint64_t)((i - GC + 1 + c) * 512 + 2 * (h * GS + j));
if (FIRST && gi == 0 && c == 0 && j == 0) wgmma_rs2<NN, false>(acc, af[0][0], d);
else wgmma_rs2<NN, true>(acc, af[ab][c * GS + j], d);
}
wg_commit();
FU_CLK(c2);
FU_PADD(1, c2 - c1);
const bool last = i == SC - 1 && h == NG - 1;
if (OWN && last) wg_waitn<0>();
else wg_waitn<NB - 1>();
FU_CLK(c3);
FU_PADD(2, c3 - c2);
if (OWN ? last : (!FIRST && gi == NB - 2)) {
fu_war_cfence();
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * (OWN ? cur : rel));
}
if (FIRST && gi == 0 && pend) {
if ((tid & 127) == 0) {
__threadfence();
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(pend) : "memory");
}
pend = nullptr;
}
}
}
}
};
auto stage = [&](auto first_c) {
FU_CLK(w0);
FU_TWAIT(mbar_wait(full0 + 8 * u, ph), n / CHK, 6);
FU_CLK(w1);
FU_PADD(3, w1 - w0);
const int so = u * SLOT;
body(first_c, so,
(0x40000040ull << 32) | __shfl_sync(0xffffffffu, (((ring_s + so + WB) >> 4) & 0x3FFF) | (1u << 16), 0), up, u);
up = u;
if (++u == STAGES) {
u = 0;
ph ^= 1;
}
};
stage(std::true_type{});
#pragma unroll 1
for (int c = 1; c < CHK; c++) stage(std::false_type{});
if (!OWN) {
wg_wait0();
fu_war_cfence();
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * up);
}
};
if (FU_WG4_NNS == 0 && ntiles == 1) run(std::integral_constant<int, 8>{});
else if (FU_WG4_NNS <= 1 && ntiles <= 2) run(std::integral_constant<int, 16>{});
else if (FU_WG4_NNS == 0 && ntiles == 3) run(std::integral_constant<int, 24>{});
else if (FU_WG4_NNS <= 2 && ntiles <= 4) run(std::integral_constant<int, 32>{});
else if (FU_WG4_NNS == 0 && ntiles <= 6) run(std::integral_constant<int, 48>{});
else run(std::integral_constant<int, 64>{});
n += CHK;
FU_CLK(e0);
const int pr = rb * 8 + pair;
if (gt) {
const int col = pr * 16 + half * 8 + g, pos = wg_pos(col) & 63;
#pragma unroll
for (int t = 0; t < 8; t++)
if (t < ntiles)
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const int tok = t * 8 + 2 * q + e2;
if (tok < m) {
const int r = rbase + tok;
const float hg = acc[4 * t + e2] * gsc, hu = acc[4 * t + 2 + e2] * gsc;
const __nv_bfloat16 hv = __float2bfloat16(FU_WG4_FS ? __fdividef(hg, 1.f + __expf(-hg)) * hu
: hg * __frcp_rn(1.f + __expf(-hg)) * hu);
inter_k[((size_t)(col >> 6) * RP + r) * 64 + (((pos >> 3) ^ (r & 7)) << 3) + (pos & 7)] = hv;
}
}
{
asm volatile("fence.proxy.async.global;" ::: "memory");
bar_sync(2 + wq, 128);
}
pend = done_g;
} else {
const int ob = pr * 32 + half * 16;
const float pw0 = 1.f + __bfloat162float(post_w[ob + g]), pw1 = 1.f + __bfloat162float(post_w[ob + g + 8]);
#pragma unroll
for (int t = 0; t < 8; t++)
if (t < ntiles)
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const int tok = t * 8 + 2 * q + e2;
const float v0 = acc[4 * t + e2] * gsc, v1 = acc[4 * t + e2 + 2] * gsc;
if (tok < m && !(FU_WG4_EPX & 1)) {
float* yr = y + (size_t)(rbase + tok) * D + ob;
yr[g] = v0;
yr[g + 8] = v1;
}
float p = v0 * pw0 * v0 * pw0 + v1 * pw1 * v1 * pw1;
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
if (g == 0 && tok < m) atomicAdd(&s_ssr[wq][(n / CHK) & 1][tok], p);
}
bar_sync(2 + wq, 128);
if ((tid & 127) < m) {
float* sp = &s_ssr[wq][(n / CHK) & 1][tid & 127];
atomicAdd(&ss[rbase + (tid & 127)], *sp);
*sp = 0.f;
}
}
FU_CLK(e1);
FU_PADD(5, e1 - e0);
}

#define FU_FAT 0
__host__ __device__ constexpr bool fu_fat(bool wg, int ks, bool tq) { return FU_FAT && !wg && ks == 1 && !tq; }
#define FU_NT_MID 3
__host__ __device__ constexpr bool fu_ew(int nt, int wr, bool wg, int ks, bool tq, bool w4) {
return FU_EW && !w4 && !wg && (ks == 1 || (FU_TS && nt == 2) || (FU_TAIL1 && nt == 1 && ks == 2) ||
(FU_TH && !FU_TS && FU_THNT(nt) && wr == 4 && ks == 2)) && !tq &&
!fu_fat(wg, ks, tq) && (wr == 2 || wr == 4) && (nt <= 2 || (FU_NT_MID == 3 && nt == 3));
}
__host__ __device__ constexpr bool fu_rdye(int nt, bool w4, int xs) { return FU_RDYE && (xs & 4) && !w4 && nt >= 2; }
__host__ __device__ constexpr bool fu_rdyj(int nt, bool w4, int xs) { return (xs & 16) && !w4 && nt >= 2; }
__host__ __device__ constexpr bool fu_rdyx(int nt, bool w4, int xs) { return fu_rdye(nt, w4, xs) || fu_rdyj(nt, w4, xs); }
__host__ __device__ constexpr bool fu_early1(int nt, int wr, bool wg, int ks, bool tq, bool w4, int xs) {
return FU_EARLY1 && nt == 1 && (xs & 1) && fu_ew(nt, wr, wg, ks, tq, w4);
}
__host__ __device__ constexpr bool fu_tok8(int nt, int wr, bool wg, int ks, bool tq, bool w4, int xs) {
return FU_TOK8 && (xs & 2) && fu_early1(nt, wr, wg, ks, tq, w4, xs);
}

template <int NT, int WR, int STAGES, bool WG = false, int KS = 1, bool TQ = false, bool W4 = false, int XS = 0>
__device__ __forceinline__ void fused_body(
const uint8_t* __restrict__ W13c, const float* __restrict__ G13, const uint8_t* __restrict__ W2c,
const float* __restrict__ G2, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* inter_k, int RP, int* plan,
float* __restrict__ y, float* __restrict__ ss, const __nv_bfloat16* __restrict__ post_w, size_t ystride,
int* __restrict__ kcnt, const __nv_bfloat16* __restrict__ xg = nullptr, const int* __restrict__ route_token = nullptr,
const DiscardList& dis = DiscardList{}, bool early = false, const InScatter& isc = InScatter{},
const float* __restrict__ rt_ss = nullptr) {
constexpr bool FAT = !W4 && fu_fat(WG, KS, TQ);
constexpr int CT = FAT || W4 ? 512 : 256, CWARPS = CT / 32;
static_assert(!W4 || (NT == 8 && WR == 8 && KS == 1 && !WG && !TQ), "FU_WG4: 64-token groups of WR 8 stages");
constexpr int WK = 8 / WR, TG = 8 * NT;
constexpr int IPG1 = 256 / WR, IPG2 = 128 / WR;
constexpr int CHK = KCH / WK;
constexpr int WPART = WR * 1152, XPART = TG * 128;
constexpr int SCP = W4 ? FU_WG4_SC : 1, CHKP = CHK / SCP;
constexpr int SLOT = W4 ? SCP * (9216 + XPART)
: FU_RH2 && (FU_RH2_NT & 1) && WR == 2 && NT == 1 && !WG && KS == 1 ? 9216 + 2 * WK * XPART
: WK * (WPART + XPART);
static_assert(W4 || CHK % STAGES == 0, "the chunk loop is unrolled by the ring depth");
extern __shared__ __align__(128) unsigned char smem_raw[];
__shared__ __align__(8) uint64_t s_bar[2 * STAGES];
__shared__ int s_item[STAGES];
__shared__ int s_cnt[NE], s_off[NE], s_i1[NE + 1], s_i2[NE + 1], s_ord[NE];
constexpr bool EWK = fu_ew(NT, WR, WG, KS, TQ, W4);
static_assert(!EWK || FU_LP == 1, "FU_EW needs the lean producer (FU_LP=1)");
constexpr bool RHK4 = FU_RH && FU_TH > 0 && !FU_TS && EWK && FU_THNT(NT) && WR == 4 && KS == 2;
constexpr bool RH2 = FU_RH2 && EWK && WR == 2 && (NT == 1 || NT == 2) && (FU_RH2_NT & NT) && KS == 1 && !WG && !W4 && !TQ;
constexpr bool RHK = RHK4 || RH2;
constexpr bool THK = FU_TH > 0 && !FU_TS && EWK && FU_THNT(NT) && WR == 4 && KS == 2 && !RHK4;
__shared__ EwItem s_ewit[EWK ? 2 : 1];
__shared__ __align__(8) uint64_t s_ewbar[4];
__shared__ __align__(8) uint64_t s_xbar;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const uint32_t sb0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
const uint32_t sb = WG || W4 ? (sb0 + 1023) & ~1023u : sb0;
const unsigned char* ring = smem_raw + (sb - sb0);
const uint32_t full0 = static_cast<uint32_t>(__cvta_generic_to_shared(s_bar)), empty0 = full0 + 8 * STAGES;
const uint32_t ewf0 = static_cast<uint32_t>(__cvta_generic_to_shared(s_ewbar)), ewe0 = ewf0 + 16;
const uint32_t ewst0 = THK ? sb + STAGES * SLOT + (fu_dnb(NT) * 8 * 2 * NT * 32 * 4 + 2 * 8 * NT * WR * 32) * 4 : 0u;
if (tid == 0) {
for (int s = 0; s < STAGES; s++) {
mbar_init(full0 + 8 * s, 1);
mbar_init(empty0 + 8 * s, W4 ? 16 : BND2_LEAN && EWK && !(FU_P18 && (FU_P18 == 1 || WR == 4)) && !FU_CW ? 256 : 8);
}
if (XS && W4) mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&s_xbar)), 1);
if constexpr (EWK) {
mbar_init(ewf0, 8);
mbar_init(ewf0 + 8, 8);
mbar_init(ewe0, FU_EWN);
mbar_init(ewe0 + 8, FU_EWN);
if (THK) {
mbar_init(ewst0, 1);
mbar_init(ewst0 + 8, 1);
}
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (W4 && tid < 512) (&wg4_ssr()[0][0][0])[tid] = 0.f;
const bool insc = W4 && XS == 1;
constexpr int IP = FU_ISC_IP;
uint4 ipa[IP];
int ile = NE, irk = -1;
float iwt = 0.f;
auto isc_load = [&](int t) {
const int n8 = tid * 8, ls = *isc.local_start;
if (tid < TOPK) {
ile = (__ldcg(isc.ids + t * TOPK + tid) - ls) & 255;
irk = __ldcg(isc.rank + t * TOPK + tid);
iwt = __ldcg(isc.weights + t * TOPK + tid);
}
#pragma unroll
for (int q = 0; q < IP; q++)
ipa[q] = q < isc.nparts ? __ldcg(reinterpret_cast<const uint4*>(isc.p + q * isc.pstride + (size_t)t * isc.rstride + n8))
: make_uint4(0u, 0u, 0u, 0u);
};
const bool hfill = W4 && (XS == 1 || (XS == 2 && isc.fill != nullptr));
__shared__ int s_fill_last;
if (hfill) {
if (isc.early) {
if (tid == 0) {
int v;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(plan + RDY) : "memory");
if (v) break;
__nanosleep(32);
}
if (atomicAdd(plan + RDYC, 1) == (int)gridDim.x - 1) {
plan[RDYC] = 0;
plan[RDY] = 0;
}
}
__syncthreads();
} else {
PDL_WAIT();
if (insc && warp != 0 && tid < CT && (int)blockIdx.x < isc.T) isc_load(blockIdx.x);
}
PS_T(blockIdx.x, 0);
if (warp == 0) {
const int fc = __ldcg(isc.fill + lane);
if (!insc && lane == 0)
s_fill_last = atomicAdd(isc.fill + 32, 1) == (int)gridDim.x - 1;
const PlanHdr h = plan_header_vals(fc, lane, isc.tokg, isc.ipg1, isc.ipg2, isc.pick_wr, isc.tail_e);
s_cnt[lane] = h.cnt;
s_off[lane] = h.off;
s_i1[lane] = h.i1;
s_i2[lane] = h.i2;
s_ord[lane] = h.ord;
if (lane == 0) {
s_i1[NE] = h.n1;
s_i2[NE] = h.n2;
}
if (blockIdx.x == 0) plan_header_store(plan, h, lane);
if (insc && !isc.early && (int)blockIdx.x < isc.T) isc_load(blockIdx.x);
}
} else {
if (tid < NE) {
s_cnt[tid] = __ldcg(plan + tid);
if constexpr (RHK) {
const unsigned b1 = __ballot_sync(0xffffffffu, s_cnt[tid] > 0 && s_cnt[tid] <= 8);
if (tid == 0) fu_rh_smem()[0] = __popc(b1);
}
s_off[tid] = __ldcg(plan + NE + tid);
s_i1[tid] = __ldcg(plan + 2 * NE + 1 + tid);
s_i2[tid] = __ldcg(plan + 3 * NE + 2 + tid);
s_ord[tid] = __ldcg(plan + ORD + tid);
}
if (tid == 0) {
s_i1[NE] = __ldcg(plan + 3 * NE + 1);
s_i2[NE] = __ldcg(plan + 4 * NE + 2);
}
}
__syncthreads();
if (W4) PS_T(blockIdx.x, 6);
constexpr bool D1 = FU_DEC1 && NT == 1 && !W4 && !WG && !FU_INTERLEAVE;
int* done = plan + DONE;
struct Item { int e, rb, rbase, m, gid, kh, ks; bool gated, sp; };
int drh = 0;
constexpr bool DEC = EWK || (W4 ? (FU_DEC & 1) : NT == 1 ? (FU_DEC & 2) : (FU_DEC & 4));
__shared__ Item s_it[DEC ? STAGES : 1];
constexpr bool TAILK = FU_TAILK && NT >= 4 && !WG;
int th = THK ? min(FU_TH, s_i2[NE]) : 0;
if constexpr (RHK) th = min(RH2 ? FU_RH2_N : FU_TH, fu_rh_smem()[0] * IPG2);
const int ksf = THK || RHK ? s_i2[NE] - th : (KS > 1 || TAILK) ? __ldcg(plan + KSF) : 0;
const int total1 = s_i1[NE];
const int total = total1 + (TAILK && !TQ ? s_i2[ksf] : s_i2[NE]) + th, tbase = TAILK || TQ ? total1 + s_i2[ksf] : 0;
auto decode1 = [&](auto item) {
const unsigned char* s_pt = fu_pt_smem();
Item it;
it.gated = item < total1;
const int* io = it.gated ? s_i1 : s_i2;
if (!it.gated) item -= total1;
const int p = s_pt[(it.gated ? 0 : 64) + (item >> 6)];
it.ks = it.gated || p < ksf ? 1 : KS;
it.sp = KS > 1 && p >= ksf;
const int e = s_ord[p];
const int rr = item - io[p];
it.e = e;
it.rb = KS > 1 ? rr >> (it.ks - 1) : rr;
it.kh = KS > 1 ? rr & (it.ks - 1) : 0;
it.m = fu_tok8(NT, WR, WG, KS, TQ, W4, XS) ? TG : min(TG, s_cnt[e]);
it.rbase = s_off[e];
it.gid = s_i1[p] / IPG1;
return it;
};
auto decode = [&](int item) {
Item it;
it.gated = item < total1;
const int* io = it.gated ? s_i1 : s_i2;
if (!it.gated) item -= total1;
int tkh = 0;
if (THK && !it.gated && item >= ksf) {
const int r = item - ksf;
tkh = r >= th;
item = ksf + r - tkh * th;
}
if constexpr (RHK) {
drh = 0;
if (!it.gated && item >= ksf) {
const int r = item - ksf;
drh = 1 + (r & 1);
item = ksf + (r >> 1);
}
}
int p = 0;
while (io[p + 1] <= item) p++;
int ipg;
if constexpr (THK || RHK) {
it.ks = !it.gated && item >= ksf ? 2 : 1;
it.sp = THK && it.ks > 1;
ipg = it.gated ? IPG1 : IPG2;
} else {
it.ks = it.gated || p < ksf ? 1 : KS;
it.sp = KS > 1 && p >= ksf;
ipg = it.gated ? IPG1 : IPG2 * it.ks;
}
const int e = s_ord[p];
const int rel = item - io[p];
const int grp = rel / ipg;
const int rr = rel - grp * ipg;
it.e = e;
if constexpr (THK || RHK) {
it.rb = rr;
it.kh = tkh;
} else {
it.rb = rr / it.ks;
it.kh = rr % it.ks;
}
it.m = fu_tok8(NT, WR, WG, KS, TQ, W4, XS) ? TG : min(TG, s_cnt[e] - grp * TG);
it.rbase = s_off[e] + grp * TG;
it.gid = s_i1[p] / IPG1 + grp;
return it;
};

int* const gcnt = plan + 4 * NE + 6;
auto X_w = [&](int r, int kc, int c) {
return const_cast<__nv_bfloat16*>(X) + (((size_t)(kc % CHK) * RP + r) * WK + kc / CHK) * 64 + ((c ^ (r & 7)) << 3);
};
auto wait_gather = [&]() {
FU_WD_START;
const bool flag = FU_ISC_FLAGS && W4 && isc.p != nullptr;
int* const wv = flag ? plan + FDB + 64 * (blockIdx.x & 15) : gcnt;
const int tgt = flag ? 1 : (int)gridDim.x;
for (;;) {
FU_WD_CHECK;
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(wv) : "memory");
if (v >= tgt) break;
__nanosleep(W4 ? FU_ISC_SLEEP : 64);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
if (W4) PS_TA(blockIdx.x, 9);
};
auto order = [&](int k) -> int {
return k;
};
float* const ew_dump = reinterpret_cast<float*>(const_cast<unsigned char*>(ring) + STAGES * SLOT);
if constexpr (EWK) {
if (warp > CWARPS && warp <= CWARPS + FU_EWN) {
const int ewi = warp - CWARPS - 1;
PDL_WAIT();
for (int j = 0; j < dis.cnt; j++) {
const unsigned long long lines = dis.n[j] >> 7;
for (unsigned long long i = (blockIdx.x * FU_EWN + ewi) * 32ull + lane; i < lines; i += gridDim.x * 32ull * FU_EWN)
asm volatile("discard.global.L2 [%0], 128;" :: "l"(dis.p[j] + (i << 7)) : "memory");
}
constexpr bool RTS = fu_tok8(NT, WR, WG, KS, TQ, W4, XS);
float4 rq0{}, rq1{};
if constexpr (RTS) {
PDL_WAIT();
if (rt_ss) {
rq0 = __ldcg(reinterpret_cast<const float4*>(rt_ss) + 2 * lane);
rq1 = __ldcg(reinterpret_cast<const float4*>(rt_ss) + 2 * lane + 1);
}
}
fused_ew<NT, WR, FU_EWN, MF_SSD && (XS & 8), RTS, RHK>(reinterpret_cast<const float4*>(ew_dump),
reinterpret_cast<unsigned char*>(ew_dump + fu_dnb(NT) * 8 * 2 * NT * 32 * 4), ewf0, ewe0,
s_ewit, inter_k, RP, y, ss, post_w, done, reinterpret_cast<unsigned long long*>(plan + FDB),
ewi, ystride, kcnt, KS, ewst0, ew_dump + fu_dnb(NT) * 8 * 2 * NT * 32 * 4 + TG * WR * 32,
rq0, rq1, rt_ss != nullptr);
return;
}
}
constexpr bool LPOK = !W4 && !WG && (KS == 1 || EWK) && !TQ && !FAT && SCP == 1 && !FU_ROT && !FU_TSDIAG && !FU_PFW &&
!FU_EF && !FU_TAILPF && !FU_PREFETCH;
constexpr bool P18 = FU_P18 && EWK && (FU_P18 == 1 || WR == 4);
static_assert(!P18 || (LPOK && !FU_EARLY && !fu_rdyx(NT, W4, XS) && STAGES % 2 == 0), "FU_P18: the lean producer, an even ring");
if constexpr (LPOK) {
if (warp == CWARPS) {
constexpr bool WW = FU_LP == 2;
if (!WW && lane != 0) return;
const bool lead = !WW || lane == 0;
const uint64_t pol_w = FU_LPEF ? l2_evict_first() : 0ull;
auto wcopy = [&](uint32_t dst, const char* src, uint32_t bytes, uint32_t bar) {
bulk_g2s_ef(dst, src, bytes, bar, pol_w);
};
int* const ctr = plan + 4 * NE + 3;
bool acts_ok = !FU_EARLY && !fu_early1(NT, WR, WG, KS, TQ, W4, XS) && !fu_rdyx(NT, W4, XS) && !xg;
const int cbase = FU_SC ? (int)gridDim.x : 0;
uint32_t ywid;
asm volatile("mov.u32 %0, %%warpid;" : "=r"(ywid));
auto claim = [&](int cur) -> int {
if (ywid >= 12 && cur >= total - FU_YLD) {
atomicAdd(ctr + 1, 1);
return total;
}
return cbase + atomicAdd(ctr, 1);
};
int nxt = 0;
if (lead) nxt = atomicAdd(ctr, 1);
if (WW) nxt = __shfl_sync(0xffffffffu, nxt, 0);
uint32_t n = 0;
for (;;) {
const int item = order(nxt);
if (item >= total) {
if (!acts_ok && !xg) PDL_WAIT();
if (n >= STAGES) mbar_wait(empty0, ((n / STAGES) - 1) & 1);
if (lead) {
s_item[0] = -1;
mbar_arrive(full0);
}
break;
}
const Item it = [&]() { if constexpr (D1) return decode1(item); else return decode(item); }();
#define FU_PW(STMT, V) STMT
const bool early = !acts_ok && it.gated && n == 0;
if (!acts_ok && !early) {
if (xg) wait_gather();
else PDL_WAIT();
acts_ok = true;
}
bool ready = it.gated || FU_NOWAIT;
constexpr bool FD = FU_FD && EWK;
unsigned long long fm0 = 0, fm1 = 0;
const unsigned long long* fb = reinterpret_cast<const unsigned long long*>(plan + FDB) + 2 * it.gid;
constexpr int GPS = FD ? 32 / (WR * WR) : 1;
if (!ready && !FD) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + it.gid) : "memory");
if (v >= IPG1) {
asm volatile("fence.proxy.async.global;" ::: "memory");
ready = true;
}
}
const int nst = CHK / it.ks, s0 = it.kh * nst;
const size_t xstep = (size_t)RP * WK * 128;
const char* wp = reinterpret_cast<const char*>(it.gated ? W13c : W2c) +
((size_t)it.e * ((it.gated ? 256 : 128) / WR) + it.rb) * CHK * 9216 + (size_t)s0 * 9216;
constexpr bool TOK = fu_tok8(NT, WR, WG, KS, TQ, W4, XS);
const char* xp = reinterpret_cast<const char*>(it.gated ? X : inter_k) +
(size_t)(TOK && it.gated ? 0 : it.rbase) * WK * 128 + s0 * xstep;
const uint32_t xbytes = ((it.m + 7) >> 3) * 8 * WK * 128, tx = 9216 + xbytes;
const int cpos = nst > FU_CLAIM ? nst - FU_CLAIM : 0;
static_assert(!RHK || (!P18 && STAGES == 4 && CHK % 8 == 0), "FU_RH: two stages a slot of a four-slot ring");
if constexpr (RHK) {
const int irh = drh;
if (irh) {
const char* wq = wp + (irh - 1) * 4608;
constexpr uint32_t XB = 8 * WK * 128;
for (int c = 0; c < nst; c += STAGES, n += STAGES) {
const uint32_t par = ((n / STAGES) - 1) & 1;
#pragma unroll
for (int u = 0; u < STAGES; u++) {
if (c + u == cpos && lead) nxt = claim(nxt);
const uint32_t full = full0 + 8 * u, dst = sb + u * SLOT;
if (n >= STAGES) mbar_wait(empty0 + 8 * u, par);
fu_war_fence(n >= STAGES);
if (c + u == 0 && lead) {
s_item[0] = item;
s_it[0] = it;
fu_rh_smem()[1] = irh;
}
if (lead) {
mbar_expect(full, 9216 + 2 * XB);
wcopy(dst, wq, 4608, full);
wcopy(dst + 4608, wq + 9216, 4608, full);
}
wq += 18432;
if constexpr (FD) {
if (!ready) {
const int b0 = (c + u) * 2 * GPS;
const unsigned long long need = ((1ull << (2 * GPS)) - 1) << (b0 & 63);
if (((b0 < 64 ? fm0 : fm1) & need) != need) {
FU_WD_START;
for (;;) {
asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(fm0) : "l"(fb) : "memory");
if (IPG1 > 64) asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(fm1) : "l"(fb + 1) : "memory");
if (((b0 < 64 ? fm0 : fm1) & need) == need) break;
__nanosleep(64);
FU_WD_CHECK;
}
asm volatile("fence.proxy.async.global;" ::: "memory");
}
}
} else if (c + u == 0 && !ready) {
FU_WD_START;
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + it.gid) : "memory");
if (v >= IPG1) break;
__nanosleep(64);
FU_WD_CHECK;
}
asm volatile("fence.proxy.async.global;" ::: "memory");
ready = true;
}
if (lead) {
bulk_g2s(dst + 9216, xp, XB, full);
bulk_g2s(dst + 9216 + XB, xp + xstep, XB, full);
}
xp += 2 * xstep;
}
}
if (WW) nxt = __shfl_sync(0xffffffffu, nxt, 0);
continue;
}
}
int c0 = 0;
if (early) {
if (lead) {
s_item[0] = item;
if constexpr (DEC) s_it[0] = it;
if constexpr (RHK) fu_rh_smem()[1] = 0;
}
constexpr bool XI = fu_rdyx(NT, W4, XS);
constexpr int PRE = fu_early1(NT, WR, WG, KS, TQ, W4, XS) && FU_E1N < STAGES ? FU_E1N : XI ? 1 : STAGES;
#pragma unroll
for (int u = 0; u < PRE; u++)
if (lead) {
mbar_expect(full0 + 8 * u, tx);
wcopy(sb + u * SLOT, wp + (size_t)u * 9216, 9216, full0 + 8 * u);
}
if (xg) wait_gather();
else PDL_WAIT();
acts_ok = true;
#pragma unroll
for (int u = PRE; u < STAGES; u++)
if (lead && !XI) {
mbar_expect(full0 + 8 * u, tx);
wcopy(sb + u * SLOT, wp + (size_t)u * 9216, 9216, full0 + 8 * u);
}
#pragma unroll
for (int u = 0; u < STAGES; u++)
if (lead) {
if (XI && u >= PRE) {
mbar_expect(full0 + 8 * u, tx);
wcopy(sb + u * SLOT, wp + (size_t)u * 9216, 9216, full0 + 8 * u);
}
bulk_g2s(sb + u * SLOT + 9216, xp + u * xstep, xbytes, full0 + 8 * u);
}
wp += (size_t)STAGES * 9216;
xp += STAGES * xstep;
c0 = STAGES;
n += STAGES;
}
for (int c = c0; c < nst; c += STAGES, n += STAGES) {
const uint32_t par = ((n / STAGES) - 1) & 1;
#pragma unroll
for (int u = 0; u < STAGES; u++) {
if (c + u == cpos && lead) {
nxt = claim(nxt);
}
const uint32_t full = full0 + 8 * (P18 ? u >> 1 : u);
const uint32_t dst = P18 ? sb + (u >> 1) * 2 * SLOT + (u & 1) * 9216 : sb + u * SLOT;
const uint32_t dstx = P18 ? sb + (u >> 1) * 2 * SLOT + 18432 + (u & 1) * (SLOT - 9216) : dst + 9216;
if ((BND2_PU & 1 || n >= STAGES) && (!P18 || !(u & 1))) FU_PW(mbar_wait(empty0 + 8 * (P18 ? u >> 1 : u), par), pw_empty);
fu_war_fence((BND2_PU & 1 || n >= STAGES) && (!P18 || !(u & 1)));
if (c + u == 0 && lead) {
s_item[0] = item;
if constexpr (DEC) s_it[0] = it;
if constexpr (RHK) fu_rh_smem()[1] = 0;
}
if (lead && (!P18 || !(u & 1))) {
mbar_expect(full, P18 ? 2 * tx : tx);
wcopy(dst, wp, P18 ? 18432 : 9216, full);
}
wp += 9216;
if constexpr (FD) {
if (!ready) {
const int b0 = (s0 + c + u) * GPS;
const unsigned long long need = (GPS >= 64 ? ~0ull : ((1ull << GPS) - 1)) << (b0 & 63);
if (((b0 < 64 ? fm0 : fm1) & need) != need) {
FU_WD_START;
for (;;) {
asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(fm0) : "l"(fb) : "memory");
if (IPG1 > 64) asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(fm1) : "l"(fb + 1) : "memory");
if (((b0 < 64 ? fm0 : fm1) & need) == need) break;
__nanosleep(64);
FU_WD_CHECK;
}
asm volatile("fence.proxy.async.global;" ::: "memory");
}
}
}
if (!FD && c + u == 0 && !ready) {
FU_WD_START;
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + it.gid) : "memory");
if (v >= IPG1) break;
__nanosleep(64);
FU_WD_CHECK;
}
asm volatile("fence.proxy.async.global;" ::: "memory");
ready = true;
}
if (lead) bulk_g2s(dstx, xp, xbytes, full);
xp += xstep;
}
}
#undef FU_PW
if (WW) nxt = __shfl_sync(0xffffffffu, nxt, 0);
}
return;
}
}
if (FU_WG4_MR && W4 ? warp >= CWARPS : warp == CWARPS) {
if (lane != 0) return;
int* const ctr = TQ ? plan + TAILCTR : plan + 4 * NE + 3;
int n = 0;
bool acts_ok = TQ || (!FU_EARLY && !early && !xg && !insc && !(hfill && isc.early));
const bool xgw = xg || insc;
const uint64_t pol_ef = l2_evict_first();
(void)pol_ef;
const int cbase = W4 && (FU_SC4 || (insc && FU_ISC_SC)) && !TQ ? (int)gridDim.x : 0;
int nxt = cbase ? (int)blockIdx.x : atomicAdd(ctr, 1);
if (W4) PS_TA(blockIdx.x, 7);
for (;;) {
const int item = TQ ? tbase + nxt : order(nxt);
if (item >= total) {
if (!acts_ok && !(XS ? xgw : xg != nullptr)) PDL_WAIT();
const int slot = n % STAGES;
if (n >= STAGES) mbar_wait(empty0 + 8 * slot, ((n / STAGES) - 1) & 1);
s_item[slot] = -1;
mbar_arrive(full0 + 8 * slot);
break;
}
const Item it = decode(item);
#define FU_PW(STMT, V) STMT
bool ready = it.gated && acts_ok;
if (!it.gated && !acts_ok) {
if (XS ? xgw : xg != nullptr) wait_gather();
else PDL_WAIT();
acts_ok = true;
}
if (!ready && acts_ok && !it.gated) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + it.gid) : "memory");
if (v >= IPG1 * (W4 ? 4 : 1)) {
asm volatile("fence.proxy.async.global;" ::: "memory");
ready = true;
}
}
auto wait_ready = [&]() {
if (!acts_ok) {
if (XS ? xgw : xg != nullptr) wait_gather();
else PDL_WAIT();
acts_ok = true;
return;
}
FU_WD_START;
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + it.gid) : "memory");
if (v >= IPG1 * (W4 ? 4 : 1)) break;
__nanosleep(64);
FU_WD_CHECK;
}
asm volatile("fence.proxy.async.global;" ::: "memory");
};
const uint8_t* wsrc = (it.gated ? W13c : W2c) + ((size_t)it.e * ((it.gated ? 256 : 128) / WR) + it.rb) * CHK * 9216;
const __nv_bfloat16* xsrc = (it.gated ? X : inter_k) + (size_t)it.rbase * WK * 64;
const uint32_t xbytes = ((it.m + 7) >> 3) * 8 * WK * 128;
const int nst = it.gated ? CHKP : CHKP / it.ks;
if (!it.gated) {
wsrc += (size_t)it.kh * nst * 9216 * SCP;
xsrc += (size_t)it.kh * nst * SCP * RP * WK * 64;
}
constexpr bool dx = false, dw = false;
auto copy_x = [&](uint32_t sdst, int cs, uint32_t bar) {
if (dx) return;
#pragma unroll
for (int j = 0; j < SCP; j++)
bulk_g2s(sdst + 9216 * SCP + j * XPART, xsrc + (size_t)(cs * SCP + j) * RP * WK * 64, xbytes, bar);
};
const int n0 = n;
auto rs = [&](int c) { return c; };
int pend = 0;
for (int c = 0; c < nst; c++, n++) {
if (c == (nst > FU_CLAIM ? nst - FU_CLAIM : 0)) nxt = atomicAdd(ctr, 1) + cbase;
const int slot = n % STAGES;
if (n >= STAGES) FU_PW(FU_TWAIT(mbar_wait(empty0 + 8 * slot, ((n / STAGES) - 1) & 1), n0 / CHKP, 7), pw_empty);
fu_war_fence(n >= STAGES);
s_item[slot] = item;
if constexpr (DEC) s_it[slot] = it;
const uint32_t full = full0 + 8 * slot, dst = sb + slot * SLOT;
if (W4 && n == 0 && !acts_ok &&
((early && !FU_W4E_PREW) || (hfill && !insc && isc.early && !FU_R10_PREW))) {
PDL_WAIT();
acts_ok = true;
ready = it.gated;
}
if (FU_ISC_GATE == 1 && insc && !isc.early && n == 0)
mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&s_xbar)), 0);
mbar_expect(full, ((dw ? 0 : 9216) + (dx ? 0 : xbytes)) * SCP);
if (!dw) bulk_g2s(dst, wsrc + (size_t)rs(c) * 9216 * SCP, 9216 * SCP, full);
if (!ready) {
if ((FU_PREFETCH || !acts_ok) && c < STAGES - 1) {
pend++;
continue;
}
FU_PW(wait_ready(), pw_ready);
ready = true;
for (int p = 0; p < pend; p++) {
const int ps = (n0 + p) % STAGES;
copy_x(sb + ps * SLOT, rs(p), full0 + 8 * ps);
}
pend = 0;
}
copy_x(dst, rs(c), full);
}
if (pend) {
FU_PW(wait_ready(), pw_ready);
for (int p = 0; p < pend; p++) {
const int ps = (n0 + p) % STAGES;
copy_x(sb + ps * SLOT, rs(p), full0 + 8 * ps);
}
}
#undef FU_PW
}
return;
}

float* red_base = reinterpret_cast<float*>(const_cast<unsigned char*>(ring) + STAGES * SLOT);
if (FU_EARLY || fu_early1(NT, WR, WG, KS, TQ, W4, XS) || fu_rdyx(NT, W4, XS) || early || (hfill && !insc && isc.early) ||
(FU_GINW && xg != nullptr))
PDL_WAIT();
if constexpr (fu_rdyj(NT, W4, XS)) {
if (blockIdx.x == 0 && tid < 256) plan[TRTAG + tid] = 0;
}
if (hfill && !insc && tid == 0 && s_fill_last) {
for (int e = 0; e < 33; e++) isc.fill[e] = 0;
}
if (insc && isc.early) {
PDL_WAIT();
if ((int)blockIdx.x < isc.T) isc_load(blockIdx.x);
}
if (insc) {
__shared__ float s_red[CWARPS];
__shared__ int s_rr[TOPK];
const int n8 = tid * 8, kc = n8 >> 6, c = (n8 >> 3) & 7;
if (blockIdx.x == 0 && isc.pick_wr && tid < 8 * NE) {
const int e = tid >> 3, k = tid & 7, cnt = s_cnt[e];
if (cnt + k < ((cnt + 7) & ~7)) isc.route_token[s_off[e] + cnt + k] = -1;
}
float w[8];
{
const float4 a = *reinterpret_cast<const float4*>(isc.w2p + n8), b = *reinterpret_cast<const float4*>(isc.w2p + n8 + 4);
w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}
for (int t = blockIdx.x; t < isc.T; t += gridDim.x) {
float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
const int le = ile, rk = irk;
const float wt = iwt;
#pragma unroll
for (int q = 0; q < IP; q++) {
const uint32_t w4[4] = {ipa[q].x, ipa[q].y, ipa[q].z, ipa[q].w};
#pragma unroll
for (int m = 0; m < 4; m++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[m]));
v[2 * m] += f.x;
v[2 * m + 1] += f.y;
}
}
for (int q = IP; q < isc.nparts; q++) {
const uint4 a = __ldcg(reinterpret_cast<const uint4*>(isc.p + q * isc.pstride + (size_t)t * isc.rstride + n8));
const uint32_t w4[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
for (int m = 0; m < 4; m++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[m]));
v[2 * m] += f.x;
v[2 * m + 1] += f.y;
}
}
if (t + (int)gridDim.x < isc.T) isc_load(t + gridDim.x);
float sq = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) sq += v[i] * v[i];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
if (lane == 0) s_red[warp] = sq;
if (tid < TOPK) {
int r = -1;
if (le < NE) {
r = s_off[le] + rk;
isc.route_token[r] = t;
isc.route_w[r] = wt;
ss[r] = 0.f;
}
isc.token_route[t * TOPK + tid] = r;
s_rr[tid] = r;
}
bar_sync(1, CT);
float tot = 0.f;
#pragma unroll
for (int i = 0; i < CWARPS; i++) tot += s_red[i];
const float rr = rsqrtf(tot / D + 1e-5f);
uint32_t u[4];
#pragma unroll
for (int m = 0; m < 4; m++) {
const __nv_bfloat162 h2 = __floats2bfloat162_rn(v[2 * m] * rr * w[2 * m], v[2 * m + 1] * rr * w[2 * m + 1]);
u[m] = *reinterpret_cast<const uint32_t*>(&h2);
}
#pragma unroll 1
for (int j = 0; j < TOPK; j++) {
const int r = s_rr[j];
if (r < 0) continue;
__nv_bfloat16* base = const_cast<__nv_bfloat16*>(X) + ((size_t)kc * RP + r) * 64;
#pragma unroll
for (int m = 0; m < 4; m++) {
const int wi = 4 * c + m;
*reinterpret_cast<uint32_t*>(base + (((wi & 7) ^ (r & 7)) << 3) + 2 * (wi >> 3)) = u[m];
}
}
bar_sync(1, CT);
}
__threadfence();
asm volatile("fence.proxy.async.global;" ::: "memory");
bar_sync(1, CT);
if (tid == 0) {
int* const gc = plan + 4 * NE + 6;
PS_T(blockIdx.x, 8);
mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&s_xbar)));
if (atomicAdd(gc, 1) == (int)gridDim.x - 1) {
for (int e = 0; e < 33; e++) isc.fill[e] = 0;
if (FU_ISC_FLAGS) {
__threadfence();
#pragma unroll
for (int g = 0; g < 16; g++)
asm volatile("st.relaxed.gpu.global.b32 [%0], 1;" :: "l"(plan + FDB + 64 * g) : "memory");
}
}
}
}
if (xg) {
const int nroutes = plan[2 * NE];
if constexpr (W4) {
for (int i = blockIdx.x * CT + tid; i < nroutes * (D / 64); i += gridDim.x * CT) {
const int r = i / (D / 64), kc = i % (D / 64);
const int t = route_token[r];
if (t < 0) continue;
const uint4* src = reinterpret_cast<const uint4*>(xg + (size_t)t * D + kc * 64);
uint32_t w[32];
#pragma unroll
for (int m = 0; m < 8; m++) {
const uint4 v = src[m];
w[4 * m] = v.x; w[4 * m + 1] = v.y; w[4 * m + 2] = v.z; w[4 * m + 3] = v.w;
}
__nv_bfloat16* dst = const_cast<__nv_bfloat16*>(X) + ((size_t)kc * RP + r) * 64;
#pragma unroll
for (int b = 0; b < 8; b++)
*reinterpret_cast<uint4*>(dst + ((b ^ (r & 7)) << 3)) = make_uint4(w[b], w[8 + b], w[16 + b], w[24 + b]);
}
} else {
for (int r = blockIdx.x; r < nroutes; r += gridDim.x) {
const int t = route_token[r];
if (t < 0) continue;
for (int i = tid; i < D / 8; i += CT) {
const int kc = i >> 3, c = i & 7;
*reinterpret_cast<uint4*>(X_w(r, kc, c)) = *reinterpret_cast<const uint4*>(xg + (size_t)t * D + i * 8);
}
}
}
__threadfence();
asm volatile("fence.proxy.async.global;" ::: "memory");
bar_sync(1, CT);
if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(gcnt) : "memory");
}
int n = 0;
int ew_k = 0;
int* pend4 = nullptr;
for (;;) {
if (W4 && FU_WG4_V2 && pend4 && !mbar_test(full0 + 8 * (n % STAGES), (n / STAGES) & 1)) {
if ((tid & 127) == 0) {
__threadfence();
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(pend4) : "memory");
}
pend4 = nullptr;
}
mbar_wait(full0 + 8 * (n % STAGES), (n / STAGES) & 1);
const int item = s_item[n % STAGES];
if (item < 0) break;
const Item it = DEC ? s_it[n % STAGES] : decode(item);
int irh = 0;
if constexpr (RHK) irh = it.gated ? 0 : fu_rh_smem()[1];
if constexpr (W4 && FU_WG4_SC > 1 && FU_WG4_V2) {
if (it.gated)
fused_consume_wg4c<true, STAGES>(ring, sb, full0, empty0, n, it.rb, it.rbase, it.m, RP, G13[it.e], inter_k, y,
ss, post_w, done + it.gid, pend4);
else
fused_consume_wg4c<false, STAGES>(ring, sb, full0, empty0, n, it.rb, it.rbase, it.m, RP, G2[it.e], inter_k, y,
ss, post_w, nullptr, pend4);
} else if constexpr (EWK) {
const int b = ew_k & 1;
if (ew_k >= 2) mbar_wait(ewe0 + 8 * b, ((ew_k >> 1) - 1) & 1);
if (tid == 0) {
s_ewit[b] = EwItem{it.e, it.rb, it.rbase, it.m, it.gid, it.gated ? 1 : 0, it.gated ? G13[it.e] : G2[it.e], it.kh,
it.sp ? 1 : 0};
if constexpr (RHK) fu_rh_smem()[2 + b] = irh;
if (THK) mbar_arrive(ewst0 + 8 * b);
}
float* const db = ew_dump + (fu_dnb(NT) == 1 ? 0 : b) * (8 * 2 * NT * 32 * 4);
const uint32_t ewp = fu_dnb(NT) == 1 && ew_k >= 1 ? ewe0 + 8 * ((ew_k - 1) & 1) : 0u;
const int ewpp = ((ew_k - 1) >> 1) & 1;
if constexpr ((FU_EW1 >> (NT - 1)) & 1)
fused_consume<false, NT, WR, STAGES, 1, SLOT, false, true>(ring, full0, empty0, n, it.e, it.rb, it.rbase, it.m, RP,
1.f, inter_k, y, ss, post_w, db, 0, 0, nullptr, ewf0 + 8 * b,
it.gated ? 0 : CHK / it.ks, ewp, ewpp, irh, it.gated);
else
if (it.gated)
fused_consume<true, NT, WR, STAGES, 1, SLOT, false, true>(ring, full0, empty0, n, it.e, it.rb, it.rbase, it.m, RP,
1.f, inter_k, y, ss, post_w, db, 0, 0, nullptr, ewf0 + 8 * b,
0, ewp, ewpp);
else
fused_consume<false, NT, WR, STAGES, 1, SLOT, false, true>(ring, full0, empty0, n, it.e, it.rb, it.rbase, it.m, RP,
1.f, inter_k, y, ss, post_w, db, 0, 0, nullptr, ewf0 + 8 * b,
CHK / it.ks, ewp, ewpp, irh);
ew_k++;
} else {
if (it.gated) {
fused_consume<true, NT, WR, STAGES, 1, 0, FAT>(ring, full0, empty0, n, it.e, it.rb, it.rbase, it.m, RP, G13[it.e],
inter_k, y, ss, post_w, red_base);
if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(done + it.gid) : "memory");
} else if (KS > 1 && it.ks > 1) {
if constexpr (KS > 1)
n = fused_consume_kpart<NT, WR, STAGES, KS>(ring, full0, empty0, n, it.e, it.rb, it.rbase, it.m, RP, G2[it.e],
inter_k, y, ss, post_w, red_base, it.kh, ystride,
kcnt + it.gid * IPG2 + it.rb);
} else {
fused_consume<false, NT, WR, STAGES, 1, 0, FAT>(ring, full0, empty0, n, it.e, it.rb, it.rbase, it.m, RP, G2[it.e],
inter_k, y, ss, post_w, red_base);
}
}
}
if (W4 && pend4 && (tid & 127) == 0) {
__threadfence();
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(pend4) : "memory");
}
if constexpr (EWK) {
const int b = ew_k & 1;
if (ew_k >= 2) mbar_wait(ewe0 + 8 * b, ((ew_k >> 1) - 1) & 1);
if (tid == 0) {
s_ewit[b].gated = -1;
if (THK) mbar_arrive(ewst0 + 8 * b);
}
__syncwarp();
if (lane == 0) mbar_arrive(ewf0 + 8 * b);
}
}

#define FU_NT4_BLOCKS 2
#define FU_NT2_BLOCKS 2
#define FU_NT8_BLOCKS 1
#define FU_WG_BLOCKS 2
constexpr int WR_SLOT = 4 * NE + 5;

template <int NT, int WR, int STAGES, bool WG, int KS, bool TQ = false, bool W4 = false, int XS = 0>
__global__ void __launch_bounds__(W4 ? FU_WG4_THREADS : fu_fat(WG, KS, TQ) ? 544 : fu_ew(NT, WR, WG, KS, TQ, W4) ? 288 + 32 * FU_EWN : 288, W4 || fu_fat(WG, KS, TQ) ? 1 : NT == 8 ? FU_NT8_BLOCKS : WG ? FU_WG_BLOCKS : NT == 2 ? FU_NT2_BLOCKS : NT == 4 ? FU_NT4_BLOCKS : 2) moe_fused_kernel(
const uint8_t* __restrict__ W13c, const uint8_t* __restrict__ W2c, const float* __restrict__ G13,
const float* __restrict__ G2, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* inter_k, int RP, int* plan,
float* __restrict__ y, float* __restrict__ ss, const __nv_bfloat16* __restrict__ post_w, size_t ystride,
int* __restrict__ kcnt, const __nv_bfloat16* __restrict__ xg, const int* __restrict__ route_token, DiscardList dis,
int w4e, InScatter isc
, const float* __restrict__ rt_ss
) {
PDL_TRIGGER();
if (W4) PS_T(blockIdx.x, 4);
if (XS == 2 && W4 && w4e) {
if (threadIdx.x == 0) {
int v;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(plan + RDY) : "memory");
if (v) break;
__nanosleep(32);
}
if (atomicAdd(plan + RDYC, 1) == (int)gridDim.x - 1) {
plan[RDYC] = 0;
plan[RDY] = 0;
}
}
__syncthreads();
}
if constexpr ((XS & 32) != 0) {
if (threadIdx.x == 0) {
int v;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(plan + RDY) : "memory");
if (v) break;
__nanosleep(32);
}
if (atomicAdd(plan + RDYC, 1) == (int)gridDim.x - 1) {
plan[RDYC] = 0;
plan[RDY] = 0;
}
}
__syncthreads();
}
if constexpr (fu_rdye(NT, W4, XS)) {
if (threadIdx.x == 0) {
int v;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(plan + RDY) : "memory");
if (v) break;
__nanosleep(32);
}
}
__syncthreads();
}
if constexpr (fu_early1(NT, WR, WG, KS, TQ, W4, XS)) {
if (threadIdx.x == 0) {
int v;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(plan + RDY) : "memory");
if (v) break;
__nanosleep(32);
}
if (atomicAdd(plan + RDYC, 1) == (int)gridDim.x - 1) {
plan[RDYC] = 0;
plan[RDY] = 0;
}
}
__syncthreads();
}
if constexpr (!TQ) {
if (!fu_early1(NT, WR, WG, KS, TQ, W4, XS) && !fu_rdyx(NT, W4, XS) &&
!(W4 && (XS == 1 || (XS == 2 && (w4e || isc.fill)))))
PDL_WAIT();
}
if (W4) PS_T(blockIdx.x, 5);
fused_body<NT, WR, STAGES, WG, KS, TQ, W4, XS>(W13c, G13, W2c, G2, X, inter_k, RP, plan, y, ss, post_w, ystride, kcnt,
xg, route_token, dis, XS == 2 && W4 && w4e, isc, rt_ss);
if constexpr (fu_rdye(NT, W4, XS)) {
if (threadIdx.x == 0 && atomicAdd(plan + RDYC, 1) == (int)gridDim.x - 1) {
plan[RDYC] = 0;
plan[RDY] = 0;
}
}
}

__global__ void __launch_bounds__(256) gather_fused_kernel(const __nv_bfloat16* __restrict__ x,
const int* __restrict__ route_token,
int* __restrict__ plan, __nv_bfloat16* __restrict__ X,
int RP, int wg, int rdy) {
PDL_TRIGGER();
PDL_WAIT();
if (rdy && blockIdx.x == 0 && threadIdx.x == 0) {
__threadfence();
asm volatile("st.release.gpu.global.b32 [%0], 1;" :: "l"(plan + RDY) : "memory");
}
const int nr = plan[2 * NE];
const int wk = 8 / plan[WR_SLOT], chk = KCH / wk;
for (int r = blockIdx.x; r < nr; r += gridDim.x) {
const int t = route_token[r];
if (t < 0) continue;
if (wg) {
for (int kc = threadIdx.x; kc < D / 64; kc += blockDim.x) {
const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)t * D + kc * 64);
uint32_t w[32];
#pragma unroll
for (int m = 0; m < 8; m++) {
const uint4 v = src[m];
w[4 * m] = v.x; w[4 * m + 1] = v.y; w[4 * m + 2] = v.z; w[4 * m + 3] = v.w;
}
__nv_bfloat16* dst = X + ((size_t)kc * RP + r) * 64;
#pragma unroll
for (int b = 0; b < 8; b++)
*reinterpret_cast<uint4*>(dst + ((b ^ (r & 7)) << 3)) = make_uint4(w[b], w[8 + b], w[16 + b], w[24 + b]);
}
continue;
}
for (int n = threadIdx.x; n < D / 8; n += blockDim.x) {
const int kc = n >> 3, c = n & 7;
*reinterpret_cast<uint4*>(X + (((size_t)(kc % chk) * RP + r) * wk + kc / chk) * 64 + ((c ^ (r & 7)) << 3)) =
*reinterpret_cast<const uint4*>(x + (size_t)t * D + n * 8);
}
}
}

extern __shared__ __align__(16) unsigned char xs_sm[];

static int g_x_prefilled = 0;
static int g_w4e = 0;
void moe_w4_early(int64_t v) { g_w4e = (int)v; }
static int g_rdye = 0;
static int g_rdye_on = 0;
void moe_rdye(int64_t on) { g_rdye_on = (int)on; }
static int g_pxv = 0;
static int g_pxv_on = 0;
void moe_pxv(int64_t on) { g_pxv_on = (int)on; }
int64_t moe_pxv_armed() { return g_pxv; }
static int g_rdyp = 0;
static int g_rdyp_on = 0;
void moe_rdyp(int64_t on) {
TORCH_CHECK(!on || FU_RDYP, "moe_rdyp: this moe_v30 build has no FU_RDYP");
g_rdyp_on = (int)on;
}
static int g_e1 = 0;
static const float* g_rt_ss = nullptr;
void moe_e1(int64_t v) { g_e1 = (int)v; }
int64_t moe_tok8() { return FU_EARLY1 && FU_TOK8; }
void moe_x_prefilled(int64_t on) { g_x_prefilled = (int)on; }

#define FU_WR1 2
#define FU_WR4 8
#define FU_ST 4

#define FU_WR16 2
#define FU_WG 0
#define FU_WG_NT 4
#define FU_ST_WG 8
#define FU_TAIL_E 0
#define FU_KS1 1
#define FU_KS2 1
#define FU_KS4 1
constexpr int fu_ks(int nt) { return nt == 1 ? FU_KS1 : nt == 2 ? FU_KS2 : FU_KS4; }
#define FU_TS2 FU_TS
constexpr int fu_tsw(int wr) { return wr == 2 ? FU_TS2 : FU_TS; }
constexpr int fu_tks(int wr) { return FU_TS && KCH * wr / 8 > fu_tsw(wr) ? KCH * wr / 8 / fu_tsw(wr) : 1; }

#define FU_WR64 4
#define FU_CARVE 100

template <int NT, int WR, bool WGX = FU_WG && WR == 8 && NT >= FU_WG_NT>
void launch_fused(const uint8_t* w13c, const float* g13, const uint8_t* w2c, const float* g2, const __nv_bfloat16* xb,
const int* route_token, int* plan, __nv_bfloat16* X, __nv_bfloat16* inter_k, int RP, int R, float* y,
float* ss, const __nv_bfloat16* post_w, size_t ystride, int* kcnt, cudaStream_t stream) {
constexpr int WK = 8 / WR, TG = 8 * NT;
constexpr bool WG = WGX;
constexpr int KS = WG ? 1 : (FU_TAIL_E && NT >= 4 && fu_ks(NT) == 1) ? 2 : (FU_TS && NT == 2) ? fu_tks(WR)
: (FU_TH && FU_THNT(NT) && WR == 4) ? 2
: (FU_TAIL1 && NT == 1) ? 2 : fu_ks(NT);
static_assert(KS == 1 || (KCH / WK / KS) % FU_ST == 0, "a K part is a whole number of ring rounds");
constexpr bool FAT = fu_fat(WG, KS, false);
constexpr bool EW = fu_ew(NT, WR, WG, KS, false, false);
constexpr int ST = WG ? FU_ST_WG : FAT ? 2 * FU_ST : FU_ST, KP = FAT ? 2 * WK : WK, THREADS = FAT ? 544 : EW ? 288 + 32 * FU_EWN : 288;
constexpr int SLOTR = FU_RH2 && (FU_RH2_NT & 1) && WR == 2 && NT == 1 && !WG && KS == 1 ? 9216 + 2 * WK * 8 * 128
: 9216 + TG * WK * 128;
const int smem = ST * SLOTR +
(EW ? fu_dnb(NT) * 8 * 2 * NT * 32 * 16 + TG * WR * 32 * 4 + (FU_TH && !FU_TS && FU_THNT(NT) && WR == 4 && KS == 2 ? TG * WR * 32 * 4 + 32 : 0)
: KP > 1 ? WR * (KP - 1) * 2 * NT * 32 * 4 * 4 : 0) +
(WG ? 1024 : 0);
const int xs = FU_EARLY1 && NT == 1 && g_e1 ? (FU_TOK8 && g_e1 == 2 ? 3 : 1) : 0;
g_e1 = 0;
const bool rdye = g_rdye != 0;
g_rdye = 0;
const bool pxv = g_pxv != 0;
g_pxv = 0;
TORCH_CHECK(!pxv || (NT >= 2 && EW && g_x_prefilled), "PXV: armed for a launch that is not the XS 16 path");
auto k = moe_fused_kernel<NT, WR, ST, WG, KS>;
if constexpr (NT == 1 && FU_EARLY1) {
if (xs == 1) k = moe_fused_kernel<NT, WR, ST, WG, KS, false, false, 1>;
}
if constexpr (NT == 1 && FU_EARLY1 && FU_TOK8) {
if (xs == 3) k = moe_fused_kernel<NT, WR, ST, WG, KS, false, false, 3>;
}
if constexpr (FU_RDYE && NT >= 2 && EW) {
if (rdye) k = moe_fused_kernel<NT, WR, ST, WG, KS, false, false, 4>;
}
if constexpr (NT >= 2 && EW) {
if (pxv) k = moe_fused_kernel<NT, WR, ST, WG, KS, false, false, 16>;
}
const bool rdyp = g_rdyp != 0;
g_rdyp = 0;
TORCH_CHECK(!rdyp || pxv, "T3: armed for a launch that is not the PXV path");
if constexpr (NT >= 2 && EW) {
if (rdyp) k = moe_fused_kernel<NT, WR, ST, WG, KS, false, false, 48>;
}
constexpr bool s1 = false;
static int ctas_v[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
static int ctas_rp[2] = {0, 0};
int& ctas = rdyp ? ctas_rp[s1 ? 1 : 0] : ctas_v[pxv ? 10 + (s1 ? 1 : 0) : (rdye ? 4 : xs) + (s1 ? 5 : 0)];
if (ctas == 0) {
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
const char* cv = getenv("OKC_FU_CARVE");
const int carve = cv ? atoi(cv) : (NT == 2 || NT == 3) && WR == 4 ? FU_CARVE : -1;
if (carve >= 0) cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
int dev, sms, o;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k, THREADS, smem);
ctas = sms * o;
if (const char* cc = getenv("OKC_FU_CTAS")) ctas = std::max(1, std::min(ctas, atoi(cc)));
}
const bool GIN = FU_GIN && !WG && R >= FU_GIN_R && !g_x_prefilled;
TORCH_CHECK(!rdye || (NT >= 2 && EW && !GIN && !g_x_prefilled), "FU_RDYE: armed for a launch that is not the XS 4 path");
if (!GIN && !g_x_prefilled)
launch_pdl(gather_fused_kernel, dim3(GATHER_CTAS ? std::min(R + 8 * NE, GATHER_CTAS) : R + 8 * NE), dim3(256), 0,
stream, 1, xb, route_token, plan, X, RP, (int)WG, (int)rdye);
TORCH_CHECK(xs == 3 || !g_rt_ss, "moe_set_rt: the sums of squares are for the FU_TOK8 instance");
const float* rts = g_rt_ss;
g_rt_ss = nullptr;
#define FU_RT_ARG , rts
#define FU_RT_NONE , (const float*)nullptr
launch_pdl(k, dim3(ctas), dim3(THREADS), smem, stream, 1, w13c, w2c, g13, g2, (const __nv_bfloat16*)X, inter_k, RP, plan,
y, ss, post_w, ystride, kcnt, GIN ? xb : (const __nv_bfloat16*)nullptr, GIN ? route_token : (const int*)nullptr,
g_dis, 0, InScatter{} FU_RT_ARG);
}

#define FU_WG4 1
#define FU_WG4_T 65
#define FU_WG4_GIN 0
#define FU_WG4_ST (FU_WG4_SC > 1 ? 3 : 8)
void launch_wg4(const uint8_t* w13c, const float* g13, const uint8_t* w2c, const float* g2, const __nv_bfloat16* xb,
const int* route_token, int* plan, __nv_bfloat16* X, __nv_bfloat16* inter_k, int RP, int R, float* y,
float* ss, const __nv_bfloat16* post_w, size_t ystride, int* kcnt, cudaStream_t stream) {
constexpr int ST = FU_WG4_ST;
const int smem = ST * FU_WG4_SC * (9216 + 64 * 128) + (FU_WG4_SC > 1 ? 0 : 8 * 32 * 32 * 4) + 1024;
const int xs = g_isc.p ? 1 : (g_w4e && g_x_prefilled) || g_isc.fill ? 2 : 0;
auto k = xs == 1 ? moe_fused_kernel<8, 8, ST, false, 1, false, true, 1>
: xs == 2 ? moe_fused_kernel<8, 8, ST, false, 1, false, true, 2> : moe_fused_kernel<8, 8, ST, false, 1, false, true>;
static int ctas[3] = {0, 0, 0};
if (ctas[xs] == 0) {
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
int dev, sms, o;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k, FU_WG4_THREADS, smem);
TORCH_CHECK(o >= 1, "FU_WG4: the kernel does not fit an SM");
ctas[xs] = sms * o;
}
const bool GIN = FU_WG4_GIN && !g_x_prefilled;
if (!g_x_prefilled && !GIN)
launch_pdl(gather_fused_kernel, dim3(GATHER_CTAS ? std::min(R + 8 * NE, GATHER_CTAS) : R + 8 * NE), dim3(256), 0,
stream, 1, xb, route_token, plan, X, RP, 1, 0);
launch_pdl(k, dim3(ctas[xs]), dim3(FU_WG4_THREADS), smem, stream, 1, w13c, w2c, g13, g2, (const __nv_bfloat16*)X, inter_k, RP, plan,
y, ss, post_w, ystride, kcnt, GIN ? xb : (const __nv_bfloat16*)nullptr, GIN ? route_token : (const int*)nullptr,
g_dis, g_w4e && g_x_prefilled ? 1 : 0, g_isc FU_RT_NONE);
g_w4e = 0;
g_isc = InScatter{};
}
static bool fused_w4(int T) {
static int t4 = -1;
if (t4 < 0) {
const char* e = getenv("OKC_WG4_T");
t4 = e ? atoi(e) : FU_WG4 ? FU_WG4_T : 0;
}
return t4 > 0 && T >= t4;
}

static int fused_wr(int T) { return fused_w4(T) ? 8 : T <= 8 ? FU_WR1 : T <= 16 ? FU_WR16 : T <= 64 ? FU_WR64 : FU_WR4; }
#define FU_NT_BIG 4
static int fused_nt(int T) { return fused_w4(T) ? 8 : T <= 8 ? 1 : T <= 16 ? 2 : T <= 64 ? FU_NT_MID : FU_NT_BIG; }
static int fused_ks(int T) { return fused_w4(T) || (FU_WG && fused_wr(T) == 8 && fused_nt(T) >= FU_WG_NT) ? 1 : fu_ks(fused_nt(T)); }
static int fused_tail(int T) {
const int e = FU_TAIL_E ? FU_TAIL_E : FU_TAILK;
return e && fused_nt(T) >= 4 && fused_ks(T) == 1 && !FU_WG ? e : 0;
}
void moe_insc(torch::Tensor p, int64_t nparts, int64_t rstride, torch::Tensor w2p, torch::Tensor ids, torch::Tensor weights,
torch::Tensor rank, torch::Tensor local_start, torch::Tensor fill, torch::Tensor route_token,
torch::Tensor route_w, torch::Tensor token_route, int64_t early) {
const int T = ids.size(0);
TORCH_CHECK(p.scalar_type() == torch::kBFloat16 && fill.numel() >= 33 && fused_w4(T) && !FU_TS && fused_wr(T) == 8,
"moe_insc");
InScatter c{};
c.p = reinterpret_cast<const __nv_bfloat16*>(p.data_ptr());
c.pstride = (size_t)T * rstride;
c.w2p = w2p.data_ptr<float>();
c.ids = ids.data_ptr<int>();
c.rank = rank.data_ptr<int>();
c.local_start = local_start.data_ptr<int>();
c.weights = weights.data_ptr<float>();
c.fill = fill.data_ptr<int>();
c.route_token = route_token.data_ptr<int>();
c.token_route = token_route.data_ptr<int>();
c.route_w = route_w.data_ptr<float>();
c.nparts = (int)nparts;
c.rstride = (int)rstride;
c.T = T;
c.tokg = 8 * fused_nt(T);
c.ipg1 = 256 / fused_wr(T);
c.ipg2 = 128 / fused_wr(T) * fused_ks(T);
c.pick_wr = fused_wr(T);
c.tail_e = fused_tail(T);
c.early = (int)early;
g_isc = c;
}

void route_plan_fused(torch::Tensor partial, int64_t nparts, torch::Tensor bias, double mult, double eps,
torch::Tensor ids, torch::Tensor weights, torch::Tensor local_start, torch::Tensor plan,
torch::Tensor route_token, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss,
int64_t pstride, int64_t tstride) {
const int T = ids.size(0);
const int lo_off = (int)(tstride >> 32);
tstride &= 0xffffffffll;
auto stream = c10::cuda::getCurrentCUDAStream();
const bool batch = T > 64;
const int threads = nparts > RP_WIDE || (T > RP_WIDE_T && T <= RP_WIDE_TMAX) ? 1024 : 256;
TORCH_CHECK(!batch || T * TOPK <= RP_MAXR * threads, "route_plan: too many routes for RP_MAXR");
const bool wpt = RP_WPT_T && T >= RP_WPT_T && T * TOPK <= RP_MAXR * 256 && nparts <= 4;
const bool one = RP_ONE && T >= 2 && T <= 8 && std::abs(nparts) <= RP_ONE_MAXP;
launch_pdl(one ? route_plan_kernel<false, false, false, true>
: wpt ? route_plan_kernel<true, true> : batch ? route_plan_kernel<true> : route_plan_kernel<false>,
dim3(one ? 1 : wpt ? (T + 7) / 8 : T), dim3(one ? 1024 : wpt ? 256 : threads), 0, stream, 1,
partial.data_ptr<float>(), (int)nparts, T, pstride ? (size_t)pstride : (size_t)T * NEXP, tstride ? (int)tstride : NEXP,
bias.data_ptr<float>(), (float)mult, (float)eps, ids.data_ptr<int>(), weights.data_ptr<float>(),
local_start.data_ptr<int>(), plan.data_ptr<int>(), route_token.data_ptr<int>(), route_w.data_ptr<float>(),
token_route.data_ptr<int>(), ss.data_ptr<float>(), 8 * fused_nt(T), 256 / fused_wr(T),
128 / fused_wr(T) * fused_ks(T), fused_wr(T), lo_off, fused_tail(T), 1, nullptr, 0
);
}

void route_plan_tag(torch::Tensor partial, torch::Tensor epoch, int64_t fused, torch::Tensor bias, double mult,
double eps, torch::Tensor ids, torch::Tensor weights, torch::Tensor local_start, torch::Tensor plan,
torch::Tensor route_token, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss,
int64_t pdl, int64_t threads, int64_t tok) {
const int T = ids.size(0);
TORCH_CHECK(threads == 256 || threads == 1024, "route_plan_tag: 256 or 1024 threads");
TORCH_CHECK(!tok || (FU_TOK8 && fused && T == 8), "route_plan_tag: token slots need FU_TOK8, the fused MoE, 8 tokens");
TORCH_CHECK(T <= 8 && partial.numel() == 16 * T * NEXP && partial.scalar_type() == torch::kInt64, "route_plan_tag");
const int nt = T <= 8 ? 1 : T <= 64 ? 2 : 4;
auto stream = c10::cuda::getCurrentCUDAStream();
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(T);
cfg.blockDim = dim3((unsigned)threads);
cfg.stream = stream;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = pdl ? 1 : 0;
cudaLaunchKernelEx(&cfg, route_plan_kernel<false, false, false, false, true>,
reinterpret_cast<float*>(partial.data_ptr<int64_t>()), 16, T, (size_t)T * NEXP, NEXP,
bias.data_ptr<float>(), (float)mult, (float)eps, ids.data_ptr<int>(), weights.data_ptr<float>(),
local_start.data_ptr<int>(), plan.data_ptr<int>(), route_token.data_ptr<int>(), route_w.data_ptr<float>(),
token_route.data_ptr<int>(), ss.data_ptr<float>(),
fused ? 8 * fused_nt(T) : 8 * nt, fused ? 256 / fused_wr(T) : D / (16 * nt),
fused ? 128 / fused_wr(T) * fused_ks(T) : D / (32 * nt), fused ? fused_wr(T) : 0, 0, fused ? fused_tail(T) : 0, 1,
reinterpret_cast<unsigned*>(epoch.data_ptr<int>()), tok ? -1 : 0
);
}

std::vector<int64_t> plan_geom(int64_t T) {
return {8 * fused_nt((int)T), 256 / fused_wr((int)T), 128 / fused_wr((int)T) * fused_ks((int)T), fused_wr((int)T),
fused_tail((int)T), fu_tks(fused_wr((int)T)), FU_TS, FU_TAIL_NONE, ORD, DONE, MAXG, KSF, TICKET,
FU_FD ? FDB : -1, 4 * MAXG};
}

void moe_plan_fused(torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor local_start, torch::Tensor plan,
torch::Tensor route_token, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss) {
const int T = topk_ids.size(0);
auto stream = c10::cuda::getCurrentCUDAStream();
TORCH_CHECK(g_rdye == 0, "FU_RDYE: the previous plan-ready flag was not consumed");
TORCH_CHECK(g_pxv == 0, "PXV: the previous tagged plan was not consumed");
g_pxv = g_pxv_on && T >= 9 && T <= 32 && !fused_w4(T);
g_rdye = FU_RDYE && g_rdye_on && T >= 9 && T <= 64 && !fused_w4(T) && !g_pxv;
g_rdye_on = 0;
g_pxv_on = 0;
TORCH_CHECK(g_rdyp == 0, "T3: the previous plan-ready launch was not consumed");
g_rdyp = FU_RDYP && g_rdyp_on && g_pxv;
g_rdyp_on = 0;
if (g_rdyp) {
launch_pdl(prep_kernel, dim3(1), dim3(PLAN_THREADS), 0, stream, 1, (const int*)topk_ids.data_ptr<int>(),
(const float*)topk_w.data_ptr<float>(), (const int*)local_start.data_ptr<int>(), T, plan.data_ptr<int>(),
route_token.data_ptr<int>(), route_w.data_ptr<float>(), token_route.data_ptr<int>(), ss.data_ptr<float>(),
8 * fused_nt(T), 256 / fused_wr(T), 128 / fused_wr(T) * fused_ks(T), fused_wr(T)
, g_pxv, 1);
return;
}
prep_kernel<<<1, PLAN_THREADS, 0, stream>>>(topk_ids.data_ptr<int>(), topk_w.data_ptr<float>(),
local_start.data_ptr<int>(), T, plan.data_ptr<int>(),
route_token.data_ptr<int>(), route_w.data_ptr<float>(),
token_route.data_ptr<int>(), ss.data_ptr<float>(), 8 * fused_nt(T),
256 / fused_wr(T), 128 / fused_wr(T) * fused_ks(T), fused_wr(T)
, g_pxv);
}

__global__ void moe_tail_pf_kernel(const int* __restrict__ plan, const char* __restrict__ p, size_t n) {
constexpr size_t PIECE = 65536;
PDL_TRIGGER();
if (threadIdx.x == 0) {
const int total = plan[3 * NE + 1] + plan[4 * NE + 2];
const int* ctr = plan + 4 * NE + 3;
for (;;) {
int v;
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory");
int vy;
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(vy) : "l"(ctr + 1) : "memory");
v += vy;
if (v >= total) break;
__nanosleep(256);
}
for (size_t off = (size_t)blockIdx.x * PIECE; off < n; off += (size_t)gridDim.x * PIECE) {
const uint32_t len = (uint32_t)(n - off < PIECE ? n - off : PIECE) & ~15u;
if (len) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p + off), "r"(len) : "memory");
}
}
PDL_WAIT();
}
int64_t moe_set_rt(torch::Tensor s) {
g_rt_ss = s.numel() ? s.data_ptr<float>() : nullptr;
return FU_RT;
}
static const char* g_tail_pf = nullptr;
static size_t g_tail_pf_bytes = 0;
void moe_set_discard(std::vector<torch::Tensor> ts) {
DiscardList d{};
for (auto& t : ts) {
if (d.cnt == 8) break;
d.p[d.cnt] = reinterpret_cast<const char*>(t.data_ptr());
d.n[d.cnt] = (unsigned long long)t.numel() * t.element_size();
d.cnt++;
}
g_dis = d;
}
void moe_set_tail_prefetch(torch::Tensor w, int64_t bytes) {
g_tail_pf = bytes > 0 ? reinterpret_cast<const char*>(w.data_ptr()) : nullptr;
g_tail_pf_bytes = bytes > 0 ? (size_t)bytes : 0;
}

void moe_run_fused(torch::Tensor x, std::vector<torch::Tensor> w13c, torch::Tensor g13, std::vector<torch::Tensor> w2c,
torch::Tensor g2, torch::Tensor post_w, torch::Tensor plan, torch::Tensor route_token,
torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss, torch::Tensor X,
torch::Tensor inter_k, torch::Tensor y, torch::Tensor out, torch::Tensor kcnt) {
const int T = x.size(0);
const int nt = fused_nt(T);
const int RP = X.size(1), R = T * TOPK;
auto stream = c10::cuda::getCurrentCUDAStream();
const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto* pX = reinterpret_cast<__nv_bfloat16*>(X.data_ptr());
auto* pI = reinterpret_cast<__nv_bfloat16*>(inter_k.data_ptr());
auto* ppw = reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr());
const int wr = fused_wr(T), li = wr == 2 ? 0 : wr == 4 ? 1 : 2;
TORCH_CHECK(!FU_FD || fused_w4(T) || wr == 8 || fu_ew(nt, wr, false, 1, false, false),
"FU_FD: interleaved down weights need an FU_EW instance");
TORCH_CHECK(!fused_w4(T) || FU_WG4_SC == 1 || w13c.size() > 3, "FU_WG4: prepare() built no interleaved w13 (OKC_WG4_T)");
const uint8_t* pw13 = w13c[fused_w4(T) && FU_WG4_SC > 1 ? 3 : li].data_ptr<uint8_t>();
const uint8_t* pw2 = w2c[li].data_ptr<uint8_t>();
const size_t ystride = (size_t)(R + 8 * NE) * D;
TORCH_CHECK((size_t)y.numel() >= ystride * (fused_tail(T) ? (fused_nt(T) == 2 ? 1 : 2)
: FU_TH && !FU_TS && FU_THNT(fused_nt(T)) && fused_wr(T) == 4 ? 2 : fused_ks(T)),
"y holds the down GEMM's K parts");
#define FU_ARGS pw13, g13.data_ptr<float>(), pw2, g2.data_ptr<float>(), xb, route_token.data_ptr<int>(), \
plan.data_ptr<int>(), pX, pI, RP, R, y.data_ptr<float>(), ss.data_ptr<float>(), ppw, ystride, kcnt.data_ptr<int>(), stream
#define FU_CASE(NTV, WRV) if (nt == NTV && wr == WRV) { launch_fused<NTV, WRV>(FU_ARGS); } else
if (fused_w4(T)) launch_wg4(FU_ARGS); else
FU_CASE(1, 2) FU_CASE(1, 4) FU_CASE(2, 2) FU_CASE(2, 4) FU_CASE(2, 8) FU_CASE(4, 4) FU_CASE(4, 8) FU_CASE(8, 8)
FU_CASE(3, 4)
TORCH_CHECK(false, "fused geometry");
#undef FU_CASE
#undef FU_ARGS
g_x_prefilled = 0;
if (g_tail_pf)
launch_pdl(moe_tail_pf_kernel, dim3(132), dim3(32), 0, stream, 1, (const int*)plan.data_ptr<int>(), g_tail_pf,
g_tail_pf_bytes);
const int tks = FU_EW && !FU_TSL && fused_tail(T) && fused_nt(T) == 2 ? fu_tks(fused_wr(T)) : 1;
launch_pdl(finalize_kernel, dim3(T, 4), dim3(256), 0, stream, 1, (const float*)y.data_ptr<float>(),
(const float*)ss.data_ptr<float>(), (const float*)route_w.data_ptr<float>(),
(const int*)token_route.data_ptr<int>(), ppw, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), ystride,
tks);
}

extern __shared__ __align__(128) unsigned char smem_raw[];

#define TN_SMEM_X 0
constexpr int TN_RED = 2 * 3 * 2 * 32 * 4 * 4;
extern __shared__ __align__(128) unsigned char smem_raw[];

static const uint8_t* g_t1h13 = nullptr;
static const uint8_t* g_t1h2 = nullptr;
static const float* g_t1pacc = nullptr;
static const float* g_t1pw = nullptr;
void moe_set_t1h(torch::Tensor w13h, torch::Tensor w2h) {
g_t1h13 = w13h.numel() ? w13h.data_ptr<uint8_t>() : nullptr;
g_t1h2 = w2h.numel() ? w2h.data_ptr<uint8_t>() : nullptr;
}

"""
okc_moe_CUDA_SRC = okc_moe_CUDA_SRC.replace('//@WGMMA_RS2@', okc_moe__wgmma_rs2_src())
okc_moe_CPP_SRC = r"""
void route_plan_tag(torch::Tensor partial, torch::Tensor epoch, int64_t fused, torch::Tensor bias, double mult,
										double eps, torch::Tensor ids, torch::Tensor weights, torch::Tensor local_start, torch::Tensor plan,
										torch::Tensor route_token, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss,
										int64_t pdl, int64_t threads, int64_t tok);
void route_plan_fused(torch::Tensor partial, int64_t nparts, torch::Tensor bias, double mult, double eps,
											torch::Tensor ids, torch::Tensor weights, torch::Tensor local_start, torch::Tensor plan,
											torch::Tensor route_token, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss,
											int64_t pstride, int64_t tstride);
void moe_rdye(int64_t on);
void moe_pxv(int64_t on);
void moe_rdyp(int64_t on);
int64_t moe_pxv_armed();
void moe_plan_fused(torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor local_start, torch::Tensor plan,
										torch::Tensor route_token, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss);
void moe_run_fused(torch::Tensor x, std::vector<torch::Tensor> w13c, torch::Tensor g13, std::vector<torch::Tensor> w2c,
									 torch::Tensor g2, torch::Tensor post_w, torch::Tensor plan, torch::Tensor route_token,
									 torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss, torch::Tensor X,
									 torch::Tensor inter_k, torch::Tensor y, torch::Tensor out, torch::Tensor kcnt);
void moe_set_tail_prefetch(torch::Tensor w, int64_t bytes);
void moe_w4_early(int64_t v);
void moe_e1(int64_t v);
int64_t moe_tok8(); int64_t moe_set_rt(torch::Tensor s);
void moe_insc(torch::Tensor p, int64_t nparts, int64_t rstride, torch::Tensor w2p, torch::Tensor ids, torch::Tensor weights,
							torch::Tensor rank, torch::Tensor local_start, torch::Tensor fill, torch::Tensor route_token,
							torch::Tensor route_w, torch::Tensor token_route, int64_t early);
void moe_set_t1h(torch::Tensor w13h, torch::Tensor w2h);
void moe_x_prefilled(int64_t on);
void moe_set_discard(std::vector<torch::Tensor> ts);
std::vector<int64_t> plan_geom(int64_t T);
void moe_plan(torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor local_start, torch::Tensor plan,
							torch::Tensor route_token, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss);
void route_plan(torch::Tensor partial, int64_t nparts, torch::Tensor bias, double mult, double eps, torch::Tensor ids,
								torch::Tensor weights, torch::Tensor local_start, torch::Tensor plan, torch::Tensor route_token,
								torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss, int64_t pstride, int64_t tstride);
"""
okc_moe__ext = None
okc_moe_MOE_EARLY = 0
okc_moe_MOE_QUEUE = 1
def okc_moe__module():
	global okc_moe__ext
	if okc_moe__ext is None:
		t3 = '1' == '1'
		okc_moe__ext = load_inline(name='okc_moe_v30' + '' + '_mc' + '' + ('_rp' if t3 else ''), cpp_sources=okc_moe_CPP_SRC, cuda_sources=okc_moe_CUDA_SRC, functions=['moe_plan', 'route_plan', 'moe_plan_fused', 'moe_rdye', 'moe_pxv', 'moe_pxv_armed', 'moe_rdyp', 'moe_run_fused', 'moe_set_tail_prefetch', 'moe_w4_early', 'moe_e1', 'moe_tok8', 'moe_set_rt', 'moe_insc', 'moe_set_t1h', 'route_plan_fused', 'moe_x_prefilled', 'moe_set_discard', 'plan_geom', 'route_plan_tag'], extra_cuda_cflags=[f'-DDEQ_MODE={okc_moe_DEQ_MODE}', f'-DDQ_ROT={okc_moe_DQ_ROT}', *[f'-DDQ_MC={okc_moe_DQ_MC}'], f'-DMOE_EARLY={okc_moe_MOE_EARLY}', f'-DMOE_QUEUE={okc_moe_MOE_QUEUE}', *[f'-DMF_SSD={int(okc_moe__SSD)}'], *''.split(), *(['-DFU_RDYP=1'] if t3 else []), '-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '--expt-relaxed-constexpr'], verbose=False)
	return okc_moe__ext
okc_moe__BITS = {0: (15, 8, 7, 6), 1: (12, 5, 4, 3), 2: (9, 2, 1, 0), 3: (10, 14, 13, 11)}
okc_moe__BITS32_MC = {0: ((15, 8, 7, 6), (31, 24, 23, 22)), 1: ((2, 27, 26, 25), (18, 11, 10, 9)), 2: ((5, 30, 29, 28), (21, 14, 13, 12)), 3: ((3, 1, 0, 4), (19, 17, 16, 20))}
def okc_moe__bit_pos(p, half):
	return okc_moe__BITS32_MC[p][half]
def okc_moe__tile_layout():
	lane_of = torch.empty(16, 64, dtype=torch.long)
	word_of = torch.empty(16, 64, dtype=torch.long)
	pair_of = torch.empty(16, 64, dtype=torch.long)
	half_of = torch.empty(16, 64, dtype=torch.long)
	for lane in range(32):
		g, q = (lane // 4, lane % 4)
		for j in range(4):
			for p in range(4):
				for second in range(2):
					row = g + 8 * (p & 1)
					col = 16 * q + 4 * j + 2 * (p >> 1) + second
					lane_of[row, col], word_of[row, col], pair_of[row, col], half_of[row, col] = (lane, j, p, second)
	return (lane_of, word_of, pair_of, half_of)
def okc_moe__encode_scales(sf):
	v = sf.float()
	zero = v == 0
	safe = torch.where(zero, torch.ones_like(v), v)
	ex = torch.floor(torch.log2(safe))
	man = torch.round((safe / torch.exp2(ex) - 1.0) * 8.0)
	carry = man >= 8
	ex = torch.where(carry, ex + 1, ex)
	man = torch.where(carry, torch.zeros_like(man), man)
	code = (ex + 16).to(torch.int32) << 3 | man.to(torch.int32)
	assert int(code.min()) >= 0 and int(code.max()) <= 255
	return (code.to(torch.uint8), zero)
def okc_moe_repack(w, sf, gs):
	E, N, K2 = w.shape
	K = 2 * K2
	dev = w.device
	codes = torch.stack((w & 15, w >> 4), dim=-1).reshape(E, N, K).to(torch.int32)
	sc, zero = okc_moe__encode_scales(sf)
	if bool(zero.any()):
		codes = codes.view(E, N, K // 16, 16).masked_fill(zero[..., None], 0).view(E, N, K)
	lane_of, word_of, pair_of, half_of = (t.to(dev) for t in okc_moe__tile_layout())
	bits = torch.tensor([okc_moe__BITS[p] for p in range(4)], dtype=torch.int32, device=dev)
	tiles = codes.view(E, N // 16, 16, K // 64, 64).permute(0, 1, 3, 2, 4)
	words = torch.zeros(E, N // 16, K // 64, 32, 4, dtype=torch.int64, device=dev)
	for r in range(16):
		for c in range(64):
			v = tiles[..., r, c].to(torch.int64)
			p, half = (int(pair_of[r, c]), int(half_of[r, c]))
			s_bit, e1_bit, e0_bit, m_bit = okc_moe__bit_pos(p, half)
			val = (v >> 3 & 1) << s_bit | (v >> 2 & 1) << e1_bit | (v >> 1 & 1) << e0_bit | (v & 1) << m_bit
			words[..., int(lane_of[r, c]), int(word_of[r, c])] |= val
	packed = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous()
	scales = sc.view(E, N // 16, 2, 8, K // 64, 4).permute(0, 1, 4, 3, 5, 2).contiguous()
	return (packed, scales, (gs.float() * 128.0).contiguous())
def okc_moe__slice_layout():
	lane_of = torch.empty(16, 32, dtype=torch.long)
	step_of = torch.empty(16, 32, dtype=torch.long)
	pair_of = torch.empty(16, 32, dtype=torch.long)
	half_of = torch.empty(16, 32, dtype=torch.long)
	for lane in range(32):
		g, q = (lane // 4, lane % 4)
		for s in range(2):
			for p in range(4):
				for second in range(2):
					row = g + 8 * (p & 1)
					col = 16 * s + 2 * q + 8 * (p >> 1) + second
					lane_of[row, col], step_of[row, col], pair_of[row, col], half_of[row, col] = (lane, s, p, second)
	return (lane_of, step_of, pair_of, half_of)
def okc_moe_slice_w2(w, sf):
	E, N, K2 = w.shape
	K = 2 * K2
	dev = w.device
	codes = torch.stack((w & 15, w >> 4), dim=-1).reshape(E, N, K).to(torch.int32)
	sc, zero = okc_moe__encode_scales(sf)
	if bool(zero.any()):
		codes = codes.view(E, N, K // 16, 16).masked_fill(zero[..., None], 0).view(E, N, K)
	lane_of, step_of, pair_of, half_of = okc_moe__slice_layout()
	tiles = codes.view(E, N // 16, 16, K // 32, 32)
	words = torch.zeros(E, N // 16, K // 32, 32, 2, dtype=torch.int64, device=dev)
	for r in range(16):
		for c in range(32):
			v = tiles[:, :, r, :, c].to(torch.int64)
			p, half = (int(pair_of[r, c]), int(half_of[r, c]))
			s_bit, e1_bit, e0_bit, m_bit = okc_moe__bit_pos(p, half)
			val = (v >> 3 & 1) << s_bit | (v >> 2 & 1) << e1_bit | (v >> 1 & 1) << e0_bit | (v & 1) << m_bit
			words[:, :, :, int(lane_of[r, c]), int(step_of[r, c])] |= val
	wb = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).view(torch.uint8)
	wb = wb.reshape(E, N // 16, K // 32, 256)
	s5 = sc.view(E, N // 16, 2, 8, K // 32, 2)
	sb = s5.permute(0, 1, 4, 3, 2, 5).reshape(E, N // 16, K // 32, 32)
	tile = torch.cat([wb, sb], dim=-1)
	return tile.view(E, 8, 32, K // 32, 288).permute(0, 3, 1, 2, 4).contiguous()
def okc_moe_t1_halves(w13s, w2s):
	E = w13s.shape[0]
	g = w13s.view(E, 128, 16, 4, 2, 1152).permute(0, 1, 4, 3, 2, 5).reshape(E, 128, 2, 64, 1152)
	w13h = g.view(E, 128, 2, 8, 8, 1152).permute(0, 1, 2, 4, 3, 5).contiguous()
	t = w2s.view(E, 128, 8, 32, 288)
	wd = t[..., :256].view(E, 128, 8, 32, 32, 2, 4)
	sc = t[..., 256:].view(E, 128, 8, 32, 8, 4)
	halves = [torch.cat([wd[..., h, :].reshape(E, 128, 8, 32, 128), torch.stack([sc[..., h], sc[..., 2 + h]], dim=-1).reshape(E, 128, 8, 32, 16)], dim=-1).reshape(E, 128, 4, 64, 144) for h in (0, 1)]
	return (w13h, torch.stack(halves, dim=2).contiguous())
def okc_moe_stage_layout(packed, scales, gated, wr=8, inter=False):
	E, NG, KC = packed.shape[:3]
	w = packed.view(torch.uint8).view(E, NG, KC, 512)
	sc = scales.view(E, NG, KC, 64)
	dev = packed.device
	ta = torch.arange(NG // 2, device=dev) if gated else torch.arange(0, NG, 2, device=dev)
	tb = ta + NG // 2 if gated else ta + 1
	pairs = torch.cat([w[:, ta], w[:, tb], sc[:, ta], sc[:, tb]], dim=-1)
	P = pairs.shape[1]
	wk = 8 // wr
	if inter:
		return pairs.view(E, P // wr, wr, KC // wk, wk, 1152).permute(0, 1, 3, 4, 2, 5).contiguous()
	return pairs.view(E, P // wr, wr, wk, KC // wk, 1152).permute(0, 1, 4, 3, 2, 5).contiguous()
def okc_moe_prepare(weights, t1=True):
	mod = okc_moe__module()
	dev = weights['w13'].device
	start, count = (0, okc_moe_NE)
	w13, s13, g13 = okc_moe_repack(weights['w13'][start:start + count], weights['w13_sf'][start:start + count], weights['w13_gs'][start:start + count])
	w2, s2, g2 = okc_moe_repack(weights['w2'][start:start + count], weights['w2_sf'][start:start + count], weights['w2_gs'][start:start + count])
	sms = torch.cuda.get_device_properties(dev).multi_processor_count
	w13c, w2c = (okc_moe_stage_layout(w13, s13, True), okc_moe_stage_layout(w2, s2, False))
	w13f = [okc_moe_stage_layout(w13, s13, True, wr) for wr in (2, 4, 8)]

	def wg4_copy():
		base = torch.arange(okc_moe_D, device=dev).view(okc_moe_D // 8, 8)
		perm = torch.cat([base, base + okc_moe_D], dim=1).reshape(-1)
		w13i, s13i, _ = okc_moe_repack(weights['w13'][start:start + count][:, perm], weights['w13_sf'][start:start + count][:, perm], weights['w13_gs'][start:start + count])
		w13f.append(okc_moe_stage_layout(w13i, s13i, False, 8))
	w2f = [okc_moe_stage_layout(w2, s2, False, wr, inter=okc_moe_FD) for wr in (2, 4, 8)]
	E, nrb, nst = w2f[1].shape[:3]
	w2f[1] = w2f[1].view(E, nrb, nst, 2, 2, 2, 1152).permute(0, 1, 2, 4, 3, 5, 6).contiguous()
	E, nrb, nst = w2f[0].shape[:3]
	w2f[0] = w2f[0].view(E, nrb, nst, 4, 2, 1152).permute(0, 1, 2, 4, 3, 5).contiguous()
	none = torch.empty(0, dtype=torch.uint8, device=dev)
	w2s = okc_moe_slice_w2(weights['w2'][start:start + count], weights['w2_sf'][start:start + count]) if t1 else none
	t1h = okc_moe_t1_halves(w13f[0], w2s) if t1 else (none, none)
	mod.moe_set_t1h(*t1h)
	torch.cuda.synchronize()
	return {'mod': mod, 'w13': w13, 's13': s13, 'g13': g13, 'w2': w2, 's2': s2, 'g2': g2, 'w13c': w13c, 'w2c': w2c, 'w13f': w13f, 'w2f': w2f, 'w2s': w2s, 't1h': t1h, 'post_w': weights['post_norm_w'].contiguous(), 'grid': 4 * sms, 'bufs': {}, 'wg4_copy': wg4_copy}
def okc_moe_finish(state):
	if state.get('wg4_copy'):
		state.pop('wg4_copy')()
		torch.cuda.synchronize()
def okc_moe__buffers(state, T, dev, arena=None):
	bufs = state['bufs'].get(T)
	if bufs is None:
		R = T * okc_moe_TOPK

		def mk(*shape, dtype, zero):
			if arena is not None:
				return arena.empty(*shape, dtype=dtype, zero=zero)
			return (torch.zeros if zero else torch.empty)(*shape, dtype=dtype, device=dev)
		i32, f32, bf16 = (torch.int32, torch.float32, torch.bfloat16)
		bufs = {'plan': mk(4 * okc_moe_NE + 8 + 256 + 8 + okc_moe_NE + 4 * okc_moe_MAXG + 264, dtype=i32, zero=True), 'route_token': mk(R + 8 * okc_moe_NE, dtype=i32, zero=True), 'route_w': mk(R + 8 * okc_moe_NE, dtype=f32, zero=True), 'token_route': mk(R, dtype=i32, zero=True), 'ss': mk((R + 8 * okc_moe_NE) * 1, dtype=f32, zero=True), 'xp': mk(T, okc_moe_D, dtype=bf16, zero=False), 'inter': mk(R, okc_moe_D, dtype=bf16, zero=False), 'y': mk(4 * (R + 8 * okc_moe_NE), okc_moe_D, dtype=f32, zero=False), 'kcnt': mk(okc_moe_MAXG * 64, dtype=i32, zero=True), 'yz': mk(R + 8 * okc_moe_NE, okc_moe_D, dtype=f32, zero=True), 'ecnt': mk(okc_moe_NE, dtype=i32, zero=True), 'local_start': mk(1, dtype=i32, zero=True), 'X': mk(okc_moe_D // 64, R + 8 * okc_moe_NE + 32, 64, dtype=bf16, zero=False), 'inter_k': mk(okc_moe_D // 64, R + 8 * okc_moe_NE + 32, 64, dtype=bf16, zero=False)}
		state['bufs'][T] = bufs
	return bufs

# ---- moe_t1u.py as okc_moe_t1u
okc_moe_t1u_D = 4096
okc_moe_t1u_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define U_ST 8
#define U_CAP 2
#define U_UPLAN 1
static_assert(U_CAP <= 4, "U_UPLAN issues the first unit's first U_CAP stages straight from the plan words");
#define U_CPG 1
#define U_EXCL 1
#define U_LEANP 1
#define U_PFENCE 1
#define U_TPS 32
#define U_TCAP 2
#define U_TAIL 1

constexpr int D = 4096, NE = 32;
constexpr int DONE = 4 * NE + 8, MAXG = 256, ORD = DONE + MAXG + 8, RDY = DONE + MAXG + 2, RDYC = DONE + MAXG + 3;
constexpr int STG = 18432, NCW = 16, NB = 4, NTHR = 608;
constexpr int GU_U = 256, DN_U = 128;
constexpr int TL_CTAS = 128, TL_STG = 16384, TL_NST = 4, TL_H = 8192, TL_SW = 132;
constexpr size_t TBW = 8 * D / 2 + 8 * DN_U + TL_CTAS * 4;
struct UTail {
const uint8_t* tw;
const __nv_bfloat16* post_w;
const float* route_w;
const float *s1, *alpha, *beta, *w3p, *w4p;
float* s2;
__nv_bfloat16* out;
unsigned long long* yt;
unsigned long long* sq;
unsigned long long* sm;
};

#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")

#define UT(k) do {} while (0)

""" + _H4 + r"""
""" + _H2 + r"""
""" + _H12 + r"""
""" + _H6 + r"""
""" + _H17 + r"""
""" + _H29 + r"""
__device__ __forceinline__ void u_war_fence(bool refill) {
	if (U_PFENCE == 1 ? refill : U_PFENCE == 2 ? refill && blockIdx.x == 0xffffffffu : false)
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
""" + _H0 + r"""
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
	return v;
}
""" + _H27 + r"""
""" + _H26 + r"""
""" + _H25 + r"""
""" + _H28 + r"""
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
uint32_t v;
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
return v;
}
__device__ __forceinline__ void mma16816z(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
: "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ void extract(uint32_t q, uint32_t* a) {
constexpr uint32_t M = 0x81C081C0u;
a[0] = q & M;
a[1] = __funnelshift_l(q, q, 13) & M;
a[2] = __funnelshift_l(q, q, 10) & M;
a[3] = imad_lo(q & 0x001B001Bu, 0x1084u, 0u) & M;
}
template <int K>
__device__ __forceinline__ float fscale(uint32_t w, uint32_t bias) {
uint32_t b;
if constexpr (K == 0) b = (w << 20) & 0x0ff00000u;
else if constexpr (K == 1) b = (w << 12) & 0x0ff00000u;
else if constexpr (K == 2) b = (w << 4) & 0x0ff00000u;
else b = (w >> 4) & 0x0ff00000u;
return __uint_as_float(b | bias);
}

__device__ __forceinline__ void unit_of(int u, int E, bool& dn, int& k, int& rp) {
if (u < GU_U * E) {
dn = false;
k = u / GU_U;
rp = u % GU_U;
} else {
dn = true;
k = (u - GU_U * E) / DN_U;
rp = (u - GU_U * E) % DN_U;
}
}

__shared__ float s_tss[8], s_tsq[16][8], s_trw[8], s_tu[64], s_tb[64], s_tw3[64], s_tw4[64], s_tsum[4][4];
__device__ __noinline__ void u_tail_cons(const unsigned long long* yt, const unsigned long long* sq, unsigned long long* sm,
float* s2o, __nv_bfloat16* outo, uint32_t sb, uint32_t full0, int ui, int E,
unsigned tag, int b, int cw, int lane) {
const int g = lane >> 2, q = lane & 3;
const unsigned long long tagw = (unsigned long long)tag << 32;
auto rdy = [&](const ulonglong2& w) { return (unsigned)(w.x >> 32) == tag && (unsigned)(w.y >> 32) == tag; };
auto ld2 = [](ulonglong2& w, const ulonglong2* a) {
asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(w.x), "=l"(w.y) : "l"(a));
};
bar_sync(8, NCW * 32);
const uint32_t stg0 = sb + ((ui + 1) & 1) * 4 * STG;
constexpr uint32_t SRS = 32 * 8;
const uint32_t stw = stg0 + cw * 8 * TL_SW * 4, sred = stg0 + NCW * 8 * TL_SW * 4;
for (int j0 = 0; j0 < 2 * E; j0 += 4) {
ulonglong2 pv[4];
const ulonglong2* src = reinterpret_cast<const ulonglong2*>(yt);
auto at = [&](int j) {
const int pi = lane + 32 * (j0 + j);
return src + (size_t)(pi >> 6) * (D / 4) + cw * 64 + (pi & 63);
};
#pragma unroll
for (int j = 0; j < 4; j++)
if (j0 + j < 2 * E) ld2(pv[j], at(j));
for (;;) {
bool ok = true;
#pragma unroll
for (int j = 0; j < 4; j++) ok &= j0 + j >= 2 * E || rdy(pv[j]);
if (__all_sync(0xffffffffu, ok)) break;
__nanosleep(U_TPS);
#pragma unroll
for (int j = 0; j < 4; j++) {
if (j0 + j < 2 * E && !rdy(pv[j])) ld2(pv[j], at(j));
}
}
#pragma unroll
for (int j = 0; j < 4; j++)
if (j0 + j < 2 * E) {
const int pi = lane + 32 * (j0 + j);
asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(stw + ((pi >> 6) * TL_SW + 2 * (pi & 63)) * 4),
"r"((uint32_t)pv[j].x), "r"((uint32_t)pv[j].y) : "memory");
}
}
if (cw < E) {
ulonglong2 qv[2];
const ulonglong2* src = reinterpret_cast<const ulonglong2*>(sq + (size_t)cw * DN_U) + 2 * lane;
ld2(qv[0], src);
ld2(qv[1], src + 1);
for (;;) {
const bool r0 = rdy(qv[0]), r1 = rdy(qv[1]);
if (__all_sync(0xffffffffu, r0 && r1)) break;
__nanosleep(U_TPS);
if (!r0) ld2(qv[0], src);
if (!r1) ld2(qv[1], src + 1);
}
float ss = __uint_as_float((uint32_t)qv[0].x) + __uint_as_float((uint32_t)qv[0].y) + __uint_as_float((uint32_t)qv[1].x) +
__uint_as_float((uint32_t)qv[1].y);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) s_tss[cw] = ss;
}
__syncwarp();
{
const uint32_t tn = 4u * (uint32_t)ui + (cw >> 2), tslot = tn % U_ST;
mbar_wait(full0 + 8 * tslot, (tn / U_ST) & 1);
const uint32_t wb = sb + tslot * STG + (cw & 3) * 4096 + lane * 8, ra = stw + (g * TL_SW + q) * 4;
const bool live = g < E;
float c[4];
#pragma unroll
for (int s = 0; s < 16; s++) {
uint32_t b0, b1;
asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(wb + s * 256));
const uint32_t a0 = live ? lds32(ra + 32 * s) : 0u, a2 = live ? lds32(ra + 32 * s + 16) : 0u;
if (s == 0) mma16816z(c, a0, 0u, a2, 0u, b0, b1);
else mma16816(c, a0, 0u, a2, 0u, b0, b1);
}
asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(sred + cw * SRS + lane * 8), "f"(c[0]), "f"(c[1]) : "memory");
}
bar_sync(8, NCW * 32);
if (cw >= 4) return;
float fv = 0.f;
float4 own = make_float4(0.f, 0.f, 0.f, 0.f);
if (cw == 0) {
float c0 = 0.f, c1 = 0.f;
#pragma unroll
for (int w = 0; w < NCW; w++) {
float a, d;
asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(a), "=f"(d) : "r"(sred + w * SRS + lane * 8));
c0 += a;
c1 += d;
}
bar_sync(9, 64);
float t0 = 0.f, t1 = 0.f;
if (g < E) {
const float rw = s_trw[g], rs = rsqrtf(s_tss[g] / 4096.f + 1e-8f);
t0 = (c0 * rw) * rs;
t1 = (c1 * rw) * rs;
}
#pragma unroll
for (int o = 4; o < 32; o <<= 1) {
t0 += __shfl_xor_sync(0xffffffffu, t0, o);
t1 += __shfl_xor_sync(0xffffffffu, t1, o);
}
const float fa = __shfl_sync(0xffffffffu, t0, (lane & 7) >> 1), fb = __shfl_sync(0xffffffffu, t1, (lane & 7) >> 1);
fv = lane < 8 ? ((lane & 1) ? fb : fa) * s_tw3[lane] : 0.f;
float4 sums;
{
const float u = s_tu[lane], x = s_tb[lane] * fv, u2 = s_tu[lane + 32];
sums = make_float4(fv * fv, u * u + u2 * u2, u * x, x * x);
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
sums.x += __shfl_xor_sync(0xffffffffu, sums.x, o);
sums.y += __shfl_xor_sync(0xffffffffu, sums.y, o);
sums.z += __shfl_xor_sync(0xffffffffu, sums.z, o);
sums.w += __shfl_xor_sync(0xffffffffu, sums.w, o);
}
own = sums;
if (lane < 4) {
const float v = lane == 0 ? sums.x : lane == 1 ? sums.y : lane == 2 ? sums.z : sums.w;
asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(sm + (size_t)b * 4 + lane),
"l"(tagw | (unsigned long long)__float_as_uint(v)) : "memory");
}
}
{
ulonglong2 sv[2];
const ulonglong2* src = reinterpret_cast<const ulonglong2*>(sm) + 2 * (32 * cw + lane);
ld2(sv[0], src);
ld2(sv[1], src + 1);
for (;;) {
const bool r0 = rdy(sv[0]), r1 = rdy(sv[1]);
if (__all_sync(0xffffffffu, r0 && r1)) break;
__nanosleep(U_TPS);
if (!r0) ld2(sv[0], src);
if (!r1) ld2(sv[1], src + 1);
}
float4 t = make_float4(__uint_as_float((uint32_t)sv[0].x), __uint_as_float((uint32_t)sv[0].y),
__uint_as_float((uint32_t)sv[1].x), __uint_as_float((uint32_t)sv[1].y));
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
t.x += __shfl_xor_sync(0xffffffffu, t.x, o);
t.y += __shfl_xor_sync(0xffffffffu, t.y, o);
t.z += __shfl_xor_sync(0xffffffffu, t.z, o);
t.w += __shfl_xor_sync(0xffffffffu, t.w, o);
}
if (lane == 0) {
s_tsum[cw][0] = t.x;
s_tsum[cw][1] = t.y;
s_tsum[cw][2] = t.z;
s_tsum[cw][3] = t.w;
}
}
bar_sync(10, 128);
if (cw != 0) return;
float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int w = 0; w < 4; w++) {
tot.x += s_tsum[w][0];
tot.y += s_tsum[w][1];
tot.z += s_tsum[w][2];
tot.w += s_tsum[w][3];
}
const float rf = rsqrtf(tot.x / TL_H + 1e-8f);
const float r2 = rsqrtf((tot.y + 2.f * rf * tot.z + rf * rf * tot.w) / TL_H + 1e-5f);
#pragma unroll
for (int h = 0; h < 2; h++) {
const int i = lane + 32 * h, col = i < 8 ? 8 * b + i : 1024 + 56 * b + (i - 8);
const float s2 = s_tu[i] + s_tb[i] * (h == 0 ? fv : 0.f) * rf;
s2o[col] = s2;
outo[col] = __float2bfloat16(s2 * r2 * s_tw4[i]);
}
}

#define U_BOUNDS __maxnreg__(64)
template <bool PKM>
__global__ void U_BOUNDS moe_t1u_kernel(const uint8_t* __restrict__ W13, const float* __restrict__ G13,
const uint8_t* __restrict__ W2, const float* __restrict__ G2,
const __nv_bfloat16* __restrict__ x, const int* __restrict__ plan,
float* __restrict__ y, unsigned long long* __restrict__ inter,
unsigned* __restrict__ ctl, const float* __restrict__ pacc,
const float* __restrict__ pw, const unsigned long long* __restrict__ upl
, const UTail ut
) {
extern __shared__ __align__(128) unsigned char smem_raw[];
float* const s_part = reinterpret_cast<float*>(smem_raw + U_ST * STG);
__nv_bfloat16* const s_int = reinterpret_cast<__nv_bfloat16*>(smem_raw + U_ST * STG + NB * NCW * 32 * 4);
__nv_bfloat16* const s_x = s_int + 2 * D;
__shared__ __align__(8) uint64_t s_bar[2 * U_ST + 2];
__shared__ int s_ord[NE], s_off[NE], s_E;
__shared__ unsigned s_tag;
__shared__ __align__(16) uint4 s_zero[2];
__shared__ float s_g13[NE], s_g2[NE], s_pss[NCW];
const bool tl = ut.tw != nullptr && blockIdx.x < TL_CTAS;
const bool tly = ut.tw != nullptr;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
const uint32_t full0 = static_cast<uint32_t>(__cvta_generic_to_shared(s_bar)), empty0 = full0 + 8 * U_ST;
const uint32_t plan_bar = full0 + 16 * U_ST, x_bar = plan_bar + 8;
const uint32_t s_inta = static_cast<uint32_t>(__cvta_generic_to_shared(s_int));
const uint32_t s_xa = static_cast<uint32_t>(__cvta_generic_to_shared(s_x));
const int G = gridDim.x, b = blockIdx.x;
const bool upw = PKM && (U_UPLAN == 2 || upl);
unsigned long long w = 0;
unsigned c0 = 0, c1 = 0, c2 = 0, c3 = 0;
if (upw && warp == 0) {
asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3) : "l"(ctl)
: "memory");
asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w) : "l"(upl + lane) : "memory");
}
if (tid < 2) s_zero[tid] = make_uint4(0u, 0u, 0u, 0u);
if (tid == 0) {
for (int s = 0; s < U_ST; s++) {
mbar_init(full0 + 8 * s, 1);
mbar_init(empty0 + 8 * s, NCW);
}
mbar_init(plan_bar, 1);
mbar_init(x_bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
PDL_TRIGGER();
__syncthreads();

if (warp == 0) {
if (lane == 0) UT(13);
unsigned tag, ptag = 0;
int E;
int n0 = 0;
if (upw) {
(void)c0;
(void)c3;
while (!__all_sync(0xffffffffu, (unsigned)(w >> 32) != c2)) {
__nanosleep(32);
if ((unsigned)(w >> 32) == c2) asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w) : "l"(upl + lane) : "memory");
}
if (lane == 0) UT(1);
ptag = (unsigned)(w >> 32);
tag = c1 + 1u;
E = __popc(__ballot_sync(0xffffffffu, ((w >> 8) & 0xff) > 0));
const unsigned m0 = __ballot_sync(0xffffffffu, ((int)w & 0xff) == 0);
if (E > 0) {
n0 = U_CAP;
if (lane == 0) {
const uint64_t pol0 = [] { uint64_t p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }();
const uint8_t* src0 = W13 + ((size_t)(__ffs(m0) - 1) * GU_U + b) * 4 * STG;
#pragma unroll
for (int s0 = 0; s0 < U_CAP; s0++) {
mbar_expect(full0 + 8 * s0, STG);
bulk_g2s_ef(sb + s0 * STG, src0 + (size_t)s0 * STG, STG, full0 + 8 * s0, pol0);
}
UT(2);
}
}
s_ord[(int)w & (NE - 1)] = lane;
s_off[lane] = (int)(w >> 16) & 0xffff;
} else
{
if (lane == 0) {
int v;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(plan + RDY) : "memory");
if (v) break;
__nanosleep(32);
}
UT(1);
}
__syncwarp();
const int o = __ldcg(plan + ORD + lane), cn = __ldcg(plan + lane), off = __ldcg(plan + NE + lane);
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(tag) : "l"(ctl + 1) : "memory");
tag += 1u;
const unsigned act = __ballot_sync(0xffffffffu, __shfl_sync(0xffffffffu, cn, o & (NE - 1)) > 0);
E = ~act ? __ffs(~act) - 1 : NE;
s_ord[lane] = o;
s_off[lane] = off;
}
if (lane == 0) {
s_E = E;
s_tag = tag;
}
__syncwarp();
if (lane != 0) return;
UT(12);
mbar_arrive(plan_bar);
const int U = (GU_U + DN_U) * E;
const uint64_t pol = [] { uint64_t p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }();
int n = n0, nland = 0;
for (int u = b; u < U; u += G) {
bool dn;
int k, rp;
unit_of(u, E, dn, k, rp);
const int e = s_ord[k];
const uint8_t* src = dn ? W2 + ((size_t)e * DN_U + rp) * 4 * STG : W13 + ((size_t)e * GU_U + rp) * 4 * STG;
for (int s = u == b ? n0 : 0; s < 4; s++, n++) {
const uint32_t un = (uint32_t)n, slot = un % U_ST;
if (un >= U_ST) mbar_wait(empty0 + 8 * slot, ((un / U_ST) - 1) & 1);
u_war_fence(un >= U_ST);
mbar_expect(full0 + 8 * slot, STG);
if (un >= U_CAP) mbar_wait(full0 + 8 * ((un - U_CAP) % U_ST), ((un - U_CAP) / U_ST) & 1);
(void)nland;
bulk_g2s_ef(sb + slot * STG, src + (size_t)s * STG, STG, full0 + 8 * slot, pol);
}
if (u == b && atomicAdd(const_cast<int*>(plan) + RDYC, 1) == G - 1) {
const_cast<int*>(plan)[RDYC] = 0;
if (upw) ctl[2] = ptag;
else
const_cast<int*>(plan)[RDY] = 0;
ctl[1] = tag;
}
}
if (tl) {
static_assert(U_LEANP && U_CPG && TL_STG <= STG, "U_TAIL: the lean producer and U_CPG's ring");
const uint8_t* src = ut.tw + (size_t)b * TL_NST * TL_STG;
for (int s = 0; s < TL_NST; s++, n++) {
const uint32_t un = (uint32_t)n, slot = un % U_ST;
static_assert(U_TCAP <= U_CAP, "U_TCAP");
mbar_wait(full0 + 8 * ((un - U_TCAP) % U_ST), ((un - U_TCAP) / U_ST) & 1);
if (un >= U_ST) mbar_wait(empty0 + 8 * slot, ((un / U_ST) - 1) & 1);
u_war_fence(un >= U_ST);
mbar_expect(full0 + 8 * slot, TL_STG);
bulk_g2s_ef(sb + slot * STG, src + (size_t)s * TL_STG, TL_STG, full0 + 8 * slot, pol);
}
}
if (b >= U && atomicAdd(const_cast<int*>(plan) + RDYC, 1) == G - 1) {
const_cast<int*>(plan)[RDYC] = 0;
if (upw) ctl[2] = ptag;
else
const_cast<int*>(plan)[RDY] = 0;
ctl[1] = tag;
}
UT(9);
return;
}

if (warp == 1) {
s_g13[lane] = G13[lane];
s_g2[lane] = G2[lane];
__syncwarp();
PDL_WAIT();
UT(3);
if (lane == 0) {
if (PKM) {
mbar_expect(x_bar, D * 4);
bulk_g2s(s_inta, pacc, D * 4, x_bar);
} else {
mbar_expect(x_bar, D * 2);
bulk_g2s(s_xa, x, D * 2, x_bar);
}
}
if (tl) {
for (int i = lane; i < 64; i += 32) {
const int c = i < 8 ? 8 * b + i : 1024 + 56 * b + (i - 8);
s_tu[i] = ut.alpha[c] * __ldcg(ut.s1 + c);
s_tb[i] = ut.beta[c];
s_tw3[i] = ut.w3p[c];
s_tw4[i] = ut.w4p[c];
}
mbar_wait(plan_bar, 0);
if (lane < s_E) s_trw[lane] = __ldcg(ut.route_w + s_off[s_ord[lane]]);
bar_arrive(9, 64);
}
bar_sync(6, NTHR - 32);
return;
}

if (warp == 2) {
mbar_wait(x_bar, 0);
mbar_wait(plan_bar, 0);
const int E = s_E;
const unsigned long long tagw = (unsigned long long)s_tag << 32;
const int U = (GU_U + DN_U) * E;
int ui = 0;
for (int u = b; u < U; u += G, ui++) {
bool dn;
int k, rp;
unit_of(u, E, dn, k, rp);
float tpw = 0.f;
if (tly && dn) tpw = 1.f + __bfloat162float(ut.post_w[rp * 32 + lane]);
bar_sync(1 + ui % NB, (NCW + 1) * 32);
const float* pp = s_part + (ui % NB) * NCW * 32 + lane;
float v = 0.f;
#pragma unroll
for (int w = 0; w < NCW; w++) v += pp[w * 32];
const int e = s_ord[k];
if (dn) {
if (tly) {
const float p = (v * s_g2[e]) * tpw, pn = __shfl_down_sync(0xffffffffu, p, 1);
float ss = p * p;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const __nv_bfloat162 p2 = __floats2bfloat162_rn(p, pn);
if (!(lane & 1))
asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(ut.yt + (size_t)k * (D / 2) + rp * 16 + (lane >> 1)),
"l"(tagw | (unsigned long long)*reinterpret_cast<const uint32_t*>(&p2)) : "memory");
if (lane == 0)
asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(ut.sq + (size_t)k * DN_U + rp),
"l"(tagw | (unsigned long long)__float_as_uint(ss)) : "memory");
} else
y[(size_t)s_off[e] * D + rp * 32 + lane] = v * s_g2[e];
} else {
const float u_ = __shfl_down_sync(0xffffffffu, v, 16);
const float hg = v * s_g13[e], hu = u_ * s_g13[e];
const float h = hg * __frcp_rn(1.f + __expf(-hg)) * hu;
const __nv_bfloat16 hb = __float2bfloat16(h);
const unsigned short hs = *reinterpret_cast<const unsigned short*>(&hb);
const unsigned nb = __shfl_down_sync(0xffffffffu, (unsigned)hs, 1);
if (lane < 16 && !(lane & 1))
asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(inter + (size_t)k * (D / 2) + rp * 8 + (lane >> 1)),
"l"(tagw | (unsigned long long)hs | ((unsigned long long)nb << 16)) : "memory");
}
}
bar_sync(6, NTHR - 32);
return;
}

const int cw = warp - 3;
float pwr[8];
if (PKM) {
const float4* p4 = reinterpret_cast<const float4*>(pw) + 2 * (tid - 96);
const float4 a0 = __ldg(p4), a1 = __ldg(p4 + 1);
pwr[0] = a0.x; pwr[1] = a0.y; pwr[2] = a0.z; pwr[3] = a0.w; pwr[4] = a1.x; pwr[5] = a1.y; pwr[6] = a1.z; pwr[7] = a1.w;
}
mbar_wait(x_bar, 0);
if (PKM) {
const int t = tid - 96;
const float4* pp = reinterpret_cast<const float4*>(s_int) + 2 * t;
const float4 a0 = pp[0], a1 = pp[1];
const float pv[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += pv[i] * pv[i];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) s_pss[cw] = ss;
bar_sync(4, NCW * 32);
float tot = 0.f;
#pragma unroll
for (int w = 0; w < NCW; w++) tot += s_pss[w];
const float rr = rsqrtf(tot / (float)D + 1e-5f);
__nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(s_x + 8 * t);
#pragma unroll
for (int i = 0; i < 4; i++) {
__nv_bfloat162 v2 = __floats2bfloat162_rn(pv[2 * i] * rr * pwr[2 * i], pv[2 * i + 1] * rr * pwr[2 * i + 1]);
reinterpret_cast<uint32_t*>(o2)[i] = bmul(*reinterpret_cast<uint32_t*>(&v2), 0x62806280u);
}
bar_sync(4, NCW * 32);
}
else {
uint4* xp = reinterpret_cast<uint4*>(s_x) + (tid - 96);
uint4 v = *xp;
v.x = bmul(v.x, 0x62806280u);
v.y = bmul(v.y, 0x62806280u);
v.z = bmul(v.z, 0x62806280u);
v.w = bmul(v.w, 0x62806280u);
*xp = v;
bar_sync(4, NCW * 32);
}
mbar_wait(plan_bar, 0);
const int E = s_E;
const unsigned tag = s_tag;
const int U = (GU_U + DN_U) * E;
const uint32_t blk = sb + cw * 1152 + lane * 16, sblk = sb + cw * 1152 + 1024 + lane * 2;
const uint32_t sblk4 = sb + cw * 1152 + 1024 + 8 * g + 4 * (q & 1) + (q >= 2 ? 64 : 0);
const uint32_t s_za = static_cast<uint32_t>(__cvta_generic_to_shared(s_zero));
const uint32_t xst_a = g == q ? 16 * 128 : 0, xst_b = g == q + 4 ? 16 * 128 : 0;
(void)sblk;
const int ch0 = 16 * (lane >> 4) + cw, el = lane & 15;
ulonglong2 pf0 = make_ulonglong2(0, 0), pf1 = make_ulonglong2(0, 0);
int pf_k = -1, have_k = -1;
auto fetch = [&](int k, ulonglong2& w, int ch) {
const ulonglong2* src = reinterpret_cast<const ulonglong2*>(inter) + (size_t)k * (D / 4) + ch * 16 + el;
asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(w.x), "=l"(w.y) : "l"(src));
};
auto ready = [&](const ulonglong2& w) { return (unsigned)(w.x >> 32) == tag && (unsigned)(w.y >> 32) == tag; };
int ui = 0;
for (int u = b; u < U; u += G, ui++) {
bool dn;
int k, rp;
unit_of(u, E, dn, k, rp);
uint32_t bsrc = s_xa;
if (dn) {
if (k != have_k) {
if (pf_k != k) {
fetch(k, pf0, ch0);
fetch(k, pf1, ch0 + 32);
}
for (;;) {
const bool r0 = ready(pf0), r1 = ready(pf1);
if (__all_sync(0xffffffffu, r0 && r1)) break;
__nanosleep(32);
if (!r0) fetch(k, pf0, ch0);
if (!r1) fetch(k, pf1, ch0 + 32);
}
uint32_t* dst = reinterpret_cast<uint32_t*>(s_int + (k & 1) * D);
constexpr uint32_t HS = 0x52805280u;
dst[ch0 * 32 + 2 * el] = bmul((uint32_t)pf0.x, HS);
dst[ch0 * 32 + 2 * el + 1] = bmul((uint32_t)pf0.y, HS);
dst[(ch0 + 32) * 32 + 2 * el] = bmul((uint32_t)pf1.x, HS);
dst[(ch0 + 32) * 32 + 2 * el + 1] = bmul((uint32_t)pf1.y, HS);
__syncwarp();
have_k = k;
pf_k = -1;
}
bsrc = s_inta + (k & 1) * D * 2;
}
if (u + G < U) {
bool dn2;
int k2, rp2;
unit_of(u + G, E, dn2, k2, rp2);
if (dn2 && k2 != have_k && k2 != pf_k) {
fetch(k2, pf0, ch0);
fetch(k2, pf1, ch0 + 32);
pf_k = k2;
}
}
const uint32_t xa_a = g == q ? bsrc + cw * 128 + 32 * q : s_za, xa_b = g == q + 4 ? bsrc + cw * 128 + 32 * q : s_za;
const uint32_t fb = dn ? 0x60000000u : 0x50000000u;
float acc[2] = {0.f, 0.f};
const uint32_t base = (ui & 1) * 4, pr = (ui >> 1) & 1;
#pragma unroll
for (int s = 0; s < 4; s++) {
const uint32_t so = (base + s) * STG;
mbar_wait(full0 + 8 * (base + s), pr);
const uint4 wv0 = lds128(blk + so), wv1 = lds128(blk + so + 512);
const uint32_t sw = lds32(sblk4 + so);
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * (base + s));
uint4 xv[2], yv[2];
xv[0] = lds128(xa_a + s * xst_a);
xv[1] = lds128(xa_a + s * xst_a + 16);
yv[0] = lds128(xa_b + s * xst_b);
yv[1] = lds128(xa_b + s * xst_b + 16);
float d[4];
#pragma unroll
for (int jj = 0; jj < 4; jj++)
#pragma unroll
for (int a = 0; a < 2; a++) {
uint32_t af[4];
extract(word_of(a ? wv1 : wv0, jj), af);
const uint4& x4 = a ? yv[jj >> 1] : xv[jj >> 1];
if (jj == 0 && a == 0) mma16816z(d, af[0], af[1], af[2], af[3], x4.x, x4.y);
else mma16816(d, af[0], af[1], af[2], af[3], (jj & 1) ? x4.z : x4.x, (jj & 1) ? x4.w : x4.y);
}
acc[0] = fmaf(d[0], fscale<0>(sw, fb), acc[0]);
acc[0] = fmaf(d[1], fscale<2>(sw, fb), acc[0]);
acc[1] = fmaf(d[2], fscale<1>(sw, fb), acc[1]);
acc[1] = fmaf(d[3], fscale<3>(sw, fb), acc[1]);
}
{
const float r0 = acc[0] + __shfl_down_sync(0xffffffffu, acc[0], 1);
const float r1 = acc[1] + __shfl_down_sync(0xffffffffu, acc[1], 1);
if (!(q & 1)) {
float* pp = s_part + (ui % NB) * NCW * 32 + cw * 32 + 16 * (q >> 1);
pp[g] = r0;
pp[g + 8] = r1;
}
}
__syncwarp();
bar_arrive(1 + ui % NB, (NCW + 1) * 32);
}
if (tl) u_tail_cons(ut.yt, ut.sq, ut.sm, ut.s2, ut.out, sb, full0, ui, E, tag, b, cw, lane);
bar_sync(6, NTHR - 32);
}

static int g_ctas = 0, g_excl = 0;
int64_t u_excl(int64_t foreign) {
if (!U_EXCL || foreign <= 0) {
g_excl = 0;
return 0;
}
int dev, per_sm, rsv, optin;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
cudaDeviceGetAttribute(&rsv, cudaDevAttrReservedSharedMemoryPerBlock, dev);
cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
cudaFuncAttributes fa;
cudaFuncGetAttributes(&fa, moe_t1u_kernel<true>);
const int smem = U_ST * STG + NB * NCW * 32 * 4 + 3 * D * 2;
const int pad = (per_sm - (smem + (int)fa.sharedSizeBytes + rsv) - ((int)foreign + rsv) + 1 + 1023) / 1024 * 1024;
g_excl = std::max(0, std::min(pad, optin - smem - (int)fa.sharedSizeBytes));
cudaFuncSetAttribute(moe_t1u_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem + g_excl);
return g_excl;
}
void moe_run_t1u(torch::Tensor x, torch::Tensor w13u, torch::Tensor g13, torch::Tensor w2u, torch::Tensor g2,
torch::Tensor plan, torch::Tensor y, torch::Tensor inter, torch::Tensor ctl, torch::Tensor pacc,
torch::Tensor pw, torch::Tensor upl) {
const bool pkm = pacc.numel() > 0;
TORCH_CHECK(U_UPLAN != 2 || !pkm || upl.numel() >= 32, "moe_t1u: U_UPLAN 2 reads the plan only from pk's words");
const int smem = U_ST * STG + NB * NCW * 32 * 4 + 3 * D * 2;
if (g_ctas == 0) {
cudaFuncSetAttribute(moe_t1u_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(moe_t1u_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem + g_excl);
int dev, sms;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
g_ctas = sms;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(g_ctas);
cfg.blockDim = dim3(NTHR);
cfg.dynamicSmemBytes = smem + (pkm ? g_excl : 0);
cfg.stream = c10::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
auto kern = pkm ? moe_t1u_kernel<true> : moe_t1u_kernel<false>;
cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w13u.data_ptr<uint8_t>(), (const float*)g13.data_ptr<float>(),
(const uint8_t*)w2u.data_ptr<uint8_t>(), (const float*)g2.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (const int*)plan.data_ptr<int>(),
y.data_ptr<float>(), reinterpret_cast<unsigned long long*>(inter.data_ptr()),
reinterpret_cast<unsigned*>(ctl.data_ptr()), pkm ? (const float*)pacc.data_ptr<float>() : nullptr,
pkm ? (const float*)pw.data_ptr<float>() : nullptr,
U_UPLAN && pkm && upl.numel() > 0 ? reinterpret_cast<const unsigned long long*>(upl.data_ptr()) : nullptr
, UTail{}
);
}
void moe_run_t1u_tail(torch::Tensor x, torch::Tensor w13u, torch::Tensor g13, torch::Tensor w2u, torch::Tensor g2,
torch::Tensor plan, torch::Tensor y, torch::Tensor inter, torch::Tensor ctl, torch::Tensor pacc,
torch::Tensor pw, torch::Tensor upl, torch::Tensor tw, torch::Tensor post_w, torch::Tensor route_w,
torch::Tensor s1, torch::Tensor alpha, torch::Tensor beta, torch::Tensor w3p, torch::Tensor w4p,
torch::Tensor s2, torch::Tensor out, torch::Tensor tbuf) {
const bool pkm = pacc.numel() > 0;
TORCH_CHECK(U_UPLAN != 2 || !pkm || upl.numel() >= 32, "moe_t1u: U_UPLAN 2 reads the plan only from pk's words");
TORCH_CHECK(tw.numel() == (int64_t)TL_CTAS * TL_NST * TL_STG && post_w.numel() == D && s1.numel() == TL_H &&
alpha.numel() == TL_H && beta.numel() == TL_H && w3p.numel() == TL_H && w4p.numel() == TL_H &&
s2.numel() == TL_H && out.numel() == TL_H && tbuf.numel() >= (int64_t)TBW &&
s1.dtype() == torch::kFloat32 && s2.dtype() == torch::kFloat32 && out.dtype() == torch::kBFloat16,
"moe_run_t1u_tail: one token, the 1024-row unpooler slice");
const int smem = U_ST * STG + NB * NCW * 32 * 4 + 3 * D * 2;
if (g_ctas == 0) {
cudaFuncSetAttribute(moe_t1u_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(moe_t1u_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem + g_excl);
int dev, sms;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
g_ctas = sms;
}
TORCH_CHECK(g_ctas >= TL_CTAS, "moe_run_t1u_tail: needs 128 CTAs");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(g_ctas);
cfg.blockDim = dim3(NTHR);
cfg.dynamicSmemBytes = smem;
cfg.stream = c10::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
unsigned long long* tb = reinterpret_cast<unsigned long long*>(tbuf.data_ptr());
const UTail ut{(const uint8_t*)tw.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()),
(const float*)route_w.data_ptr<float>(), (const float*)s1.data_ptr<float>(),
(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
(const float*)w3p.data_ptr<float>(), (const float*)w4p.data_ptr<float>(), s2.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), tb, tb + 8 * D / 2, tb + 8 * D / 2 + 8 * DN_U};
auto kern = pkm ? moe_t1u_kernel<true> : moe_t1u_kernel<false>;
cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w13u.data_ptr<uint8_t>(), (const float*)g13.data_ptr<float>(),
(const uint8_t*)w2u.data_ptr<uint8_t>(), (const float*)g2.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (const int*)plan.data_ptr<int>(),
y.data_ptr<float>(), reinterpret_cast<unsigned long long*>(inter.data_ptr()),
reinterpret_cast<unsigned*>(ctl.data_ptr()), pkm ? (const float*)pacc.data_ptr<float>() : nullptr,
pkm ? (const float*)pw.data_ptr<float>() : nullptr,
U_UPLAN && pkm && upl.numel() > 0 ? reinterpret_cast<const unsigned long long*>(upl.data_ptr()) : nullptr,
ut);
}
int64_t u_tail() { return U_TAIL; }
int64_t u_upl() { return U_UPLAN; }
"""
okc_moe_t1u_CPP_SRC = r"""
void moe_run_t1u(torch::Tensor x, torch::Tensor w13u, torch::Tensor g13, torch::Tensor w2u, torch::Tensor g2,
								 torch::Tensor plan, torch::Tensor y, torch::Tensor inter, torch::Tensor ctl, torch::Tensor pacc,
								 torch::Tensor pw, torch::Tensor upl);
void moe_run_t1u_tail(torch::Tensor x, torch::Tensor w13u, torch::Tensor g13, torch::Tensor w2u, torch::Tensor g2,
											torch::Tensor plan, torch::Tensor y, torch::Tensor inter, torch::Tensor ctl, torch::Tensor pacc,
											torch::Tensor pw, torch::Tensor upl, torch::Tensor tw, torch::Tensor post_w, torch::Tensor route_w,
											torch::Tensor s1, torch::Tensor alpha, torch::Tensor beta, torch::Tensor w3p, torch::Tensor w4p,
											torch::Tensor s2, torch::Tensor out, torch::Tensor tbuf);
int64_t u_tail();
int64_t u_upl();
int64_t u_excl(int64_t foreign);
"""
okc_moe_t1u__ext = None
def okc_moe_t1u_module():
	global okc_moe_t1u__ext
	if okc_moe_t1u__ext is None:
		okc_moe_t1u__ext = load_inline(name='okc_moe_t1u' + '_mc' + '', cpp_sources=okc_moe_t1u_CPP_SRC, cuda_sources=okc_moe_t1u_CUDA_SRC, functions=['moe_run_t1u', 'moe_run_t1u_tail', 'u_tail', 'u_upl', 'u_excl'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '-maxrregcount=64', *['-DDQ_MC=1'], *''.split()])
	return okc_moe_t1u__ext
def okc_moe_t1u_layouts(w13, s13, w2, s2):
	out = []
	for packed, scales, gated in ((w13, s13, True), (w2, s2, False)):
		E, NG, KC = packed.shape[:3]
		w = packed.view(torch.uint8).view(E, NG, KC, 512)
		sc = scales.view(E, NG, KC, 64)
		dev = packed.device
		ta = torch.arange(NG // 2, device=dev) if gated else torch.arange(0, NG, 2, device=dev)
		tb = ta + NG // 2 if gated else ta + 1
		out.append(torch.cat([w[:, ta], w[:, tb], sc[:, ta], sc[:, tb]], dim=-1).view(E, NG // 2, 4, 16, 1152).contiguous())
	return out
def okc_moe_t1u_tail_layout(w):
	assert w.shape == (1024, okc_moe_t1u_D) and w.dtype == torch.bfloat16
	t = w.contiguous().view(128, 8, 16, 16, 2, 4, 2)
	return t.permute(0, 2, 3, 1, 5, 4, 6).contiguous().view(torch.uint8).view(-1)
def okc_moe_t1u_tail_scratch(dev):
	return torch.zeros(8 * okc_moe_t1u_D // 2 + 8 * 128 + 128 * 4, dtype=torch.int64, device=dev)
def okc_moe_t1u_buffers(dev):
	return (torch.zeros(8 * okc_moe_t1u_D // 2, dtype=torch.int64, device=dev), torch.zeros(4, dtype=torch.int32, device=dev))

# ---- vg.py as okc_vg
def okc_vg__wgmma(n):
	regs = n // 2
	outs = ','.join((f'%{i}' for i in range(regs)))
	cons = ', '.join((f'"+f"(d[{i}])' for i in range(regs)))
	return f'\n__device__ __forceinline__ void wgmma_n{n}(float* d, uint64_t da, uint64_t db, int scale_d) {{\n  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{regs + 2}, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, %{regs}, %{regs + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n               : {cons}\n               : "l"(da), "l"(db), "r"(scale_d));\n}}\n'
def okc_vg__wgmma_rs(n):
	regs = n // 2
	outs = ','.join((f'%{i}' for i in range(regs)))
	cons = ', '.join((f'"+f"(d[{i}])' for i in range(regs)))
	return f'\n__device__ __forceinline__ void wgmma_rs_n{n}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db, int scale_d) {{\n  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{regs + 5}, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{%{regs}, %{regs + 1}, %{regs + 2}, %{regs + 3}}}, %{regs + 4}, p, 1, 1, 0;\\n}}\\n"\n               : {cons}\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(scale_d));\n}}\n'
okc_vg_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <map>
#include <tuple>
EDGE_SRC

#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#ifndef VG_PLAN66
#define VG_PLAN66 0
#endif
#ifndef VG_PREW128
#define VG_PREW128 0
#endif
#ifndef VG_PREW256
#define VG_PREW256 0
#endif
#ifndef VG_RT2
#define VG_RT2 0
#endif
#ifndef VG_RTK
#define VG_RTK 0
#endif
#ifndef VG_RHL
#define VG_RHL 0
#endif
#ifndef VG_RSIG
#define VG_RSIG 0
#endif
#define VG_MODE 0
#define VG_LOCALREL 0
#define VG_CLX 0
#define VG_FB 0
#define VG_FBS 0
#define VG_FB128 0
#define VG_NW 8
#define VG_NX 4
#define VG_XW(TN) (VG_FB128 && (TN) == 128 ? 32 : 0)
#define VG_EXPECT 0
#define VG_FIX 0
#define VG_FIXCAP 32
#define VG_SMR 0
#define VG_SMRP 56
static_assert(!VG_SMR || (VG_SMR % 8 == 0 && VG_SMRP % 8 == 0 && VG_SMRP >= 24 && 2 * VG_SMR + VG_SMRP <= 3 * 168),
"VG_SMR: 2 consumer + 1 producer warps an SMSP share 3 x 168 registers a lane");
#define VG_PDONE done
#define VG_LB 0
#define VG_RINGC 0
#define PFW(i, v) ((void)0)
__device__ __forceinline__ unsigned long long pf_clk() {
return 0;
}
#define VG_STAGES256 4
#ifndef VG_STAGES128
#define VG_STAGES128 6
#endif

""" + _H13 + r"""
""" + _H9 + r"""
""" + _H12 + r"""
""" + _H10 + r"""
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t mbar, uint64_t pol) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
							 :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(mbar), "l"(pol) : "memory");
}
""" + _H8 + r"""
""" + _H5 + r"""
""" + _H18 + r"""
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void keepf(float& x) { asm volatile("" : "+f"(x)); }
""" + okc_vg__wgmma(128) + okc_vg__wgmma(256) + okc_vg__wgmma_rs(128) + okc_vg__wgmma_rs(256) + r"""
__host__ __device__ __forceinline__ int64_t vg_lo(int64_t c, int64_t U, int64_t G) { return c * U / G; }
__host__ __device__ __forceinline__ int vg_cta_of(int64_t u, int64_t U, int64_t G) { return (int)(((u + 1) * G + U - 1) / U - 1); }

struct VgRoute {
const float* bias;
int* ids;
float* weights;
unsigned* routed;
unsigned* done;
float mult, eps;
int T, rdy_n;
int ps, P, rstride, RP, wg;
const __nv_bfloat16* planes;
const float* w2p;
const int* local_start;
int *plan, *route_token, *token_route;
float *route_w, *ss;
__nv_bfloat16* X;
unsigned* gbar;
int g[13];
int ep;
int* fill;
int* rank;
int red;
};
#define VG_EP_NOFENCE 1
#define VG_PLANCALL 0
#define VG_RW 2
static_assert(!VG_RT2 || VG_RW == 2, "VG_RT2 splits a token over two routing warps");
__device__ __noinline__ void vg_plan_header(const VgRoute rt, int lane) {
constexpr int NE = 32;
const int tokg = rt.g[0], ipg1 = rt.g[1], ipg2 = rt.g[2], pick_wr = rt.g[3], tail_e = rt.g[4];
const int tail_none = rt.g[7], ORD = rt.g[8], DONE = rt.g[9], MAXG = rt.g[10], KSF = rt.g[11], TICKET = rt.g[12];
const int RDY = KSF + 1;
__threadfence();
const int cnt = __ldcg(rt.fill + lane);
int k = cnt * 32 + 31 - lane;
#pragma unroll
for (int size = 2; size <= 32; size <<= 1)
#pragma unroll
for (int stride = size >> 1; stride > 0; stride >>= 1) {
const int o = __shfl_xor_sync(0xffffffffu, k, stride);
k = (((lane & stride) == 0) == ((lane & size) == 0)) ? min(k, o) : max(k, o);
}
k = __shfl_sync(0xffffffffu, k, 31 - lane);
const int le = 31 - (k & 31);
const int pad = pick_wr ? (cnt + 7) & ~7 : cnt;
const int groups = ((k >> 5) + tokg - 1) / tokg;
const int active = __popc(__ballot_sync(0xffffffffu, cnt > 0));
const int ksf = tail_e ? (tail_none ? NE : max(0, active - tail_e)) : 0;
const int own2 = groups * ipg2 * (tail_e && lane >= ksf ? 2 : 1);
int i0 = pad, i1 = groups * ipg1, i2 = own2;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int v0 = __shfl_up_sync(0xffffffffu, i0, o), v1 = __shfl_up_sync(0xffffffffu, i1, o);
const int v2 = __shfl_up_sync(0xffffffffu, i2, o);
if (lane >= o) { i0 += v0; i1 += v1; i2 += v2; }
}
int* plan = rt.plan;
plan[lane] = cnt;
plan[NE + lane] = i0 - pad;
plan[ORD + lane] = le;
plan[2 * NE + 1 + lane] = i1 - groups * ipg1;
plan[3 * NE + 2 + lane] = i2 - own2;
if (lane == 31) {
plan[2 * NE] = i0;
plan[3 * NE + 1] = i1;
plan[4 * NE + 2] = i2;
plan[TICKET] = 0;
}
if (lane == 0) plan[KSF] = ksf;
if (lane < 4) plan[4 * NE + 3 + lane] = 0;
for (int i = lane; i < MAXG; i += 32) plan[DONE + i] = 0;
rt.fill[lane] = 0;
if (rt.ep < 3) return;
__threadfence();
__syncwarp();
if (lane == 0) asm volatile("st.release.gpu.global.b32 [%0], 1;" :: "l"(plan + RDY) : "memory");
}

template <bool PLANCALL>
__device__ __forceinline__ void vg_route_tokens(const VgRoute rt, const float* __restrict__ out32, int P32,
unsigned* rdy, int rw, int lane, float* xch) {
const int ls = rt.ep ? *rt.local_start : 0;
#if VG_RT2
float bs[8];
#pragma unroll
for (int j = 0; j < 8; j++) bs[j] = __ldg(rt.bias + 128 * (j >> 2) + 4 * lane + (j & 3));
const bool split = rt.T <= (int)gridDim.x;
#endif
if (lane == 0) {
unsigned c;
for (;;) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(c) : "l"(rdy) : "memory");
if ((int)c >= rt.rdy_n) break;
__nanosleep(64);
}
}
__syncwarp();
#if VG_RT2 || VG_RHL
constexpr int RWID = VG_RHL ? 256 : 512, PB = VG_RHL ? 8 : 4;
const size_t pstride = (size_t)rt.T * RWID;
auto load_terms = [&](int t, int p0, int pe, float (&tm)[PB][8]) {
float4 hv[PB][2];
#pragma unroll
for (int k = 0; k < PB; k++)
#pragma unroll
for (int h = 0; h < 2; h++) {
const float* q = out32 + (size_t)(p0 + k) * pstride + (size_t)t * RWID + 128 * h + 4 * lane;
const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
hv[k][h] = p0 + k < pe ? __ldcg(reinterpret_cast<const float4*>(q)) : z;
}
#pragma unroll
for (int k = 0; k < PB; k++)
#pragma unroll
for (int h = 0; h < 2; h++) {
tm[k][4 * h + 0] = hv[k][h].x;
tm[k][4 * h + 1] = hv[k][h].y;
tm[k][4 * h + 2] = hv[k][h].z;
tm[k][4 * h + 3] = hv[k][h].w;
}
};
auto discard = [&](int t, int p0, int p1) {
__syncwarp();
if (lane < RWID / 32)
for (int p = p0; p < p1; p++)
asm volatile("discard.global.L2 [%0], 128;" :: "l"(out32 + (size_t)p * pstride + (size_t)t * RWID + 32 * lane) : "memory");
};
if (split) {
const int t = blockIdx.x, hp = P32 / 2;
if (t < rt.T && rw == 1) {
for (int p0 = hp; p0 < P32; p0 += PB) {
float tm[PB][8];
load_terms(t, p0, P32, tm);
#pragma unroll
for (int k = 0; k < PB; k++)
if (p0 + k < P32)
#pragma unroll
for (int j = 0; j < 8; j++) xch[((p0 + k - hp) * 8 + j) * 32 + lane] = tm[k][j];
}
discard(t, hp, P32);
asm volatile("bar.arrive 8, 64;" ::: "memory");
}
}
const int pend = split ? P32 / 2 : P32;
for (int t = rw * gridDim.x + blockIdx.x; t < rt.T && !(split && rw == 1); t += VG_RW * gridDim.x) {
float l4[8][4];
#pragma unroll
for (int j = 0; j < 8; j++)
#pragma unroll
for (int k = 0; k < 4; k++) l4[j][k] = 0.f;
for (int p0 = 0; p0 < pend; p0 += PB) {
float tm[PB][8];
load_terms(t, p0, pend, tm);
#pragma unroll
for (int k = 0; k < PB; k++)
if (p0 + k < pend)
#pragma unroll
for (int j = 0; j < 8; j++) l4[j][(p0 + k) & 3] += tm[k][j];
}
if (split) {
asm volatile("bar.sync 8, 64;" ::: "memory");
for (int p = P32 / 2; p < P32; p++)
#pragma unroll
for (int j = 0; j < 8; j++) l4[j][p & 3] += xch[((p - P32 / 2) * 8 + j) * 32 + lane];
}
discard(t, 0, pend);
#else
const size_t pstride = (size_t)rt.T * 512;
for (int t = rw * gridDim.x + blockIdx.x; t < rt.T; t += VG_RW * gridDim.x) {
float l4[8][4];
#pragma unroll
for (int j = 0; j < 8; j++)
#pragma unroll
for (int k = 0; k < 4; k++) l4[j][k] = 0.f;
for (int p0 = 0; p0 < P32; p0 += 4) {
float4 hv[4][2], lv[4][2];
#pragma unroll
for (int k = 0; k < 4; k++)
#pragma unroll
for (int h = 0; h < 2; h++) {
const float* pe = out32 + (size_t)(p0 + k) * pstride + (size_t)t * 512 + 128 * h + 4 * lane;
const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
hv[k][h] = p0 + k < P32 ? __ldcg(reinterpret_cast<const float4*>(pe)) : z;
lv[k][h] = p0 + k < P32 ? __ldcg(reinterpret_cast<const float4*>(pe + 256)) : z;
}
#pragma unroll
for (int k = 0; k < 4; k++)
#pragma unroll
for (int h = 0; h < 2; h++) {
l4[4 * h + 0][k] += hv[k][h].x + lv[k][h].x;
l4[4 * h + 1][k] += hv[k][h].y + lv[k][h].y;
l4[4 * h + 2][k] += hv[k][h].z + lv[k][h].z;
l4[4 * h + 3][k] += hv[k][h].w + lv[k][h].w;
}
}
__syncwarp();
if (lane < 16)
for (int p = 0; p < P32; p++)
asm volatile("discard.global.L2 [%0], 128;" :: "l"(out32 + (size_t)p * pstride + (size_t)t * 512 + 32 * lane) : "memory");
#endif
float key[8], sc[8];
#pragma unroll
for (int j = 0; j < 8; j++) {
const float logit = (l4[j][0] + l4[j][1]) + (l4[j][2] + l4[j][3]);
sc[j] = 1.f / (1.f + expf(-logit * rt.mult));
#if VG_RT2
key[j] = sc[j] + bs[j];
#else
key[j] = sc[j] + __ldg(rt.bias + 128 * (j >> 2) + 4 * lane + (j & 3));
#endif
}
unsigned used = 0u;
int pick = 0;
float psc = 0.f, sum = 0.f;
#pragma unroll 1
for (int k = 0; k < 8; k++) {
float bk = -INFINITY;
int bi = 1 << 30;
#pragma unroll
for (int j = 0; j < 8; j++)
if (!((used >> j) & 1u) && key[j] > bk) { bk = key[j]; bi = 128 * (j >> 2) + 4 * lane + (j & 3); }
#if VG_RTK
{
unsigned u = __float_as_uint(bk + 0.f);
u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
const unsigned mu = __reduce_max_sync(0xffffffffu, u);
bi = (int)__reduce_min_sync(0xffffffffu, u == mu ? (unsigned)bi : 0xffffffffu);
}
#else
#pragma unroll
for (int o = 16; o >= 1; o >>= 1) {
const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
if (ok > bk || (ok == bk && oi < bi)) { bk = ok; bi = oi; }
}
#endif
const int bj = ((bi >> 7) << 2) | (bi & 3), bl = (bi >> 2) & 31;
float mine = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) mine = j == bj ? sc[j] : mine;
const float sp = __shfl_sync(0xffffffffu, mine, bl);
if (bl == lane) used |= 1u << bj;
if (lane == k) { pick = bi; psc = sp; }
sum += sp;
}
if (lane < 8) {
rt.ids[t * 8 + lane] = pick;
rt.weights[t * 8 + lane] = psc / (sum + rt.eps);
if (rt.ep) {
const int le = (pick - ls) & 255;
rt.rank[t * 8 + lane] = le < 32 ? atomicAdd(rt.fill + le, 1) : -1;
}
}
}
if (!(VG_EP_NOFENCE && (rt.ep == 1 || rt.ep == 4))) __threadfence();
__syncwarp();
int last = 0;
if (lane == 0 && atomicAdd(rt.routed, 1u) == VG_RW * gridDim.x - 1) {
last = 1;
*rdy = 0u;
*rt.routed = 0u;
if (rt.done) {
__threadfence();
asm volatile("st.release.gpu.global.u32 [%0], 1;" :: "l"(rt.done) : "memory");
}
}
if ((rt.ep == 1 || rt.ep == 4) && __shfl_sync(0xffffffffu, last, 0)) {
constexpr int NE = 32;
const int DONE = rt.g[9], MAXG = rt.g[10];
if (lane < 4) rt.plan[4 * NE + 3 + lane] = 0;
for (int i = lane; i < MAXG; i += 32) rt.plan[DONE + i] = 0;
if (lane < 16) rt.plan[rt.g[8] + NE + 64 * lane] = 0;
if (rt.ep == 4) {
__threadfence();
__syncwarp();
if (lane == 0) asm volatile("st.release.gpu.global.b32 [%0], 1;" :: "l"(rt.plan + rt.g[11] + 1) : "memory");
}
}
if ((rt.ep == 2 || rt.ep == 3) && __shfl_sync(0xffffffffu, last, 0)) {
if constexpr (PLANCALL) vg_plan_header(rt, lane);
else __trap();
}
}

__device__ __noinline__ void vg_plan_scatter(const VgRoute rt) {
constexpr int NE = 32, TOPK = 8, D = 4096, KCH = D / 64;
const int tokg = rt.g[0], ipg1 = rt.g[1], ipg2 = rt.g[2], pick_wr = rt.g[3], tail_e = rt.g[4], tail_ks = rt.g[5];
const int fu_ts = rt.g[6], tail_none = rt.g[7], ORD = rt.g[8], DONE = rt.g[9], MAXG = rt.g[10], KSF = rt.g[11];
const int TICKET = rt.g[12];
__shared__ int s_count[NE], s_pre[2][NE], s_off[NE], s_ord[NE], s_r[2][TOPK], s_pos[NE], s_ksf;
__shared__ float red[32];
const int tid = threadIdx.x, lane = tid & 31, nthr = blockDim.x, T = rt.T;
const int tk[2] = {(int)blockIdx.x, (int)(blockIdx.x + gridDim.x)};
if (tid < NE) { s_count[tid] = 0; s_pre[0][tid] = 0; s_pre[1][tid] = 0; }
__syncthreads();
const int ls = *rt.local_start, n = T * TOPK;
for (int i = tid; i < n; i += nthr) {
const int le = (__ldcg(rt.ids + i) - ls) & 255;
if (le < NE) {
atomicAdd(&s_count[le], 1);
if (i < tk[0] * TOPK) atomicAdd(&s_pre[0][le], 1);
if (i < tk[1] * TOPK) atomicAdd(&s_pre[1][le], 1);
}
}
__syncthreads();
if (tid < NE) {
const int cn = s_count[tid];
int r = 0;
for (int j = 0; j < NE; j++) r += s_count[j] > cn || (s_count[j] == cn && j < tid);
s_ord[r] = tid;
}
__syncthreads();
if (tid < 32) {
const int cnt = s_count[lane];
const int pad = pick_wr ? (cnt + 7) & ~7 : cnt;
const int le = s_ord[lane];
const int groups = (s_count[le] + tokg - 1) / tokg;
const int active = __popc(__ballot_sync(0xffffffffu, cnt > 0));
const int ksf = tail_e ? (tail_none ? NE : max(0, active - tail_e)) : 0;
int own2;
if (fu_ts) {
own2 = groups * ipg2 * (tail_e && lane >= ksf ? tail_ks : 1);
s_pos[le] = lane;
if (lane == 0) s_ksf = tokg == 16 && tail_e ? ksf : NE;
} else {
own2 = groups * ipg2 * (tail_e && lane >= ksf ? 2 : 1);
}
int i0 = pad, i1 = groups * ipg1, i2 = own2;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int v0 = __shfl_up_sync(0xffffffffu, i0, o), v1 = __shfl_up_sync(0xffffffffu, i1, o);
const int v2 = __shfl_up_sync(0xffffffffu, i2, o);
if (lane >= o) { i0 += v0; i1 += v1; i2 += v2; }
}
s_off[lane] = i0 - pad;
if (blockIdx.x == 0) {
int* plan = rt.plan;
plan[lane] = cnt;
plan[NE + lane] = i0 - pad;
plan[ORD + lane] = le;
plan[2 * NE + 1 + lane] = i1 - groups * ipg1;
plan[3 * NE + 2 + lane] = i2 - own2;
if (lane == 31) {
plan[2 * NE] = i0;
plan[3 * NE + 1] = i1;
plan[4 * NE + 2] = i2;
plan[TICKET] = 0;
}
if (lane == 0 && pick_wr) plan[4 * NE + 5] = pick_wr;
if (lane == 0) plan[KSF] = ksf;
}
}
__syncthreads();
for (int k = 0; k < 2; k++) {
const int t = tk[k];
if (tid < TOPK) {
int r = -1;
if (t < T) {
const int i = t * TOPK + tid, le = (__ldcg(rt.ids + i) - ls) & 255;
if (le < NE) {
r = s_off[le] + s_pre[k][le];
rt.route_token[r] = t;
rt.route_w[r] = __ldcg(rt.weights + i);
rt.ss[r] = fu_ts && s_pos[le] >= s_ksf ? -1.f : 0.f;
}
rt.token_route[i] = r;
}
s_r[k][tid] = r;
}
}
if (blockIdx.x == 0) {
if (tid < 4) rt.plan[4 * NE + 3 + tid] = 0;
for (int i = tid; i < MAXG; i += nthr) rt.plan[DONE + i] = 0;
if (pick_wr && tid < 8 * NE) {
const int e = tid >> 3, kk = tid & 7, cnt = s_count[e];
if (cnt + kk < ((cnt + 7) & ~7)) rt.route_token[s_off[e] + cnt + kk] = -1;
}
}
__syncthreads();
const int wk = 8 / pick_wr, chk = KCH / wk;
for (int k = 0; k < 2; k++) {
const int t = tk[k];
if (t >= T) break;
float v[2][8], w[2][8];
float sq = 0.f;
#pragma unroll
for (int c2 = 0; c2 < 2; c2++) {
const int n8 = (tid + c2 * nthr) * 8;
#pragma unroll
for (int e = 0; e < 8; e++) { v[c2][e] = 0.f; w[c2][e] = 0.f; }
if (n8 < D) {
for (int q = 0; q < rt.P; q++) {
const uint4 a = __ldcg(reinterpret_cast<const uint4*>(rt.planes + ((size_t)q * T + t) * rt.rstride + n8));
const uint32_t w4[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
for (int m = 0; m < 4; m++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[m]));
v[c2][2 * m] += f.x;
v[c2][2 * m + 1] += f.y;
}
}
const float4 a = *reinterpret_cast<const float4*>(rt.w2p + n8), b = *reinterpret_cast<const float4*>(rt.w2p + n8 + 4);
w[c2][0] = a.x; w[c2][1] = a.y; w[c2][2] = a.z; w[c2][3] = a.w; w[c2][4] = b.x; w[c2][5] = b.y; w[c2][6] = b.z; w[c2][7] = b.w;
#pragma unroll
for (int e = 0; e < 8; e++) sq += v[c2][e] * v[c2][e];
}
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
if (lane == 0) red[tid >> 5] = sq;
__syncthreads();
float tot = 0.f;
for (int i = 0; i < (nthr >> 5); i++) tot += red[i];
__syncthreads();
const float rr = rsqrtf(tot / D + 1e-5f);
#pragma unroll
for (int c2 = 0; c2 < 2; c2++) {
const int n8 = (tid + c2 * nthr) * 8;
if (n8 >= D) continue;
const int kc = n8 >> 6, c = (n8 >> 3) & 7;
uint32_t u[4];
#pragma unroll
for (int m = 0; m < 4; m++) {
const __nv_bfloat162 h2 = __floats2bfloat162_rn(v[c2][2 * m] * rr * w[c2][2 * m], v[c2][2 * m + 1] * rr * w[c2][2 * m + 1]);
u[m] = *reinterpret_cast<const uint32_t*>(&h2);
}
#pragma unroll 1
for (int j = 0; j < TOPK; j++) {
const int r = s_r[k][j];
if (r < 0) continue;
if (!rt.wg) {
*reinterpret_cast<uint4*>(rt.X + (((size_t)(kc % chk) * rt.RP + r) * wk + kc / chk) * 64 + ((c ^ (r & 7)) << 3)) =
make_uint4(u[0], u[1], u[2], u[3]);
} else {
__nv_bfloat16* base = rt.X + ((size_t)kc * rt.RP + r) * 64;
#pragma unroll
for (int m = 0; m < 4; m++) {
const int wi = 4 * c + m;
*reinterpret_cast<uint32_t*>(base + (((wi & 7) ^ (r & 7)) << 3) + 2 * (wi >> 3)) = u[m];
}
}
}
}
}
}

template <int TN, int STAGES, int C>
__global__ void __launch_bounds__(VG_LB ? VG_LB : VG_SMR ? 384 : 288 + 32 * VG_RW + VG_XW(TN), 1) vg_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap xmap,
const __grid_constant__ CUtensorMap omap, int N, int K, int P,
const int* __restrict__ tab, float* __restrict__ out32, int nbf, int P32,
unsigned* __restrict__ rdy, const uint8_t* __restrict__ fbL, float fbscale,
VgRoute rt) {
constexpr int BM = 128, ABYTES = VG_FB ? 13312 : BM * 128, BBYTES = TN * 128, SBYTES = ABYTES + BBYTES, NACC = TN / 2;
constexpr int ALOAD = VG_FB ? 12416 : ABYTES;
constexpr int BSLICE = BBYTES / C, HALF = TN / 2 * 128;
extern __shared__ __align__(1024) unsigned char smem_raw[];
const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
const uint32_t sbase = (sraw + 1023) & ~1023u;
constexpr int NB = STAGES, RING = STAGES * SBYTES;
const uint32_t stage_out = sbase + RING, full0 = stage_out + 2 * HALF, empty0 = full0 + 8 * NB;
const uint32_t abuf = (empty0 + 8 * NB + 1023) & ~1023u;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
ED0();
unsigned long long pf[4] = {0, 0, 0, 0}, pq = 0;
uint32_t cr = 0;
if constexpr (C > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
#if VG_PLAN66
const int physical_cl = blockIdx.x / C;
const int cl = TN == 256 && C == 2
? (physical_cl < 5 ? physical_cl : physical_cl < 10 ? physical_cl + 28
: physical_cl < 38 ? physical_cl - 5 : physical_cl) : physical_cl;
#else
const int cl = blockIdx.x / C;
#endif
const int KB = K / 64;
const int64_t U = (int64_t)(N / BM / C) * KB, G = gridDim.x / C;
const int NG = N / BM / C;
const int64_t ua0 = __ldg(tab + cl), ua1 = __ldg(tab + cl + 1);
const int64_t ub0 = __ldg(tab + G + 1 + cl), ub1 = __ldg(tab + G + 1 + cl + 1);
const int na = (int)(ua1 - ua0);
auto unit = [&](int i) -> int64_t { return i < na ? ua0 + i : ub0 + (i - na); };
if (tid == 0) {
for (int s = 0; s < NB; s++) {
mbar_init(full0 + 8 * s, 1);
mbar_init(empty0 + 8 * s, VG_LOCALREL ? 8 : 8 * C);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if constexpr (C > 1) {
asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
} else {
__syncthreads();
}
PDL_TRIGGER();
if (tid == 0) ED(6);
if (warp >= 9 && (!VG_SMR || (rt.ids && warp - 9 < VG_RW))) {
#if VG_RSIG
if (warp == 9 && na > 0) {
asm volatile("bar.sync 9, 288;" ::: "memory");
if (lane == 0) {
__threadfence();
asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(rdy) : "memory");
}
__syncwarp();
}
#endif
#if VG_RT2
float* xch = reinterpret_cast<float*>(smem_raw + (((empty0 + 8 * NB + 127) & ~127u) - sraw));
#else
float* xch = nullptr;
#endif
vg_route_tokens<VG_PLANCALL || TN != 128>(rt, out32, P32, rdy, warp - 9, lane, xch);
goto VG_PDONE;
}
if (warp == 8) {
if (lane == 0) {
uint64_t pw, px;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&wmap)) : "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
constexpr uint32_t EXP = (VG_MODE == 3 ? ALOAD : ALOAD + BBYTES);
auto load_a = [&](int s, int64_t u) {
const int rb128 = (int)((u / KB) * C + cr);
tma2d(sbase + s * SBYTES, &wmap, (int)(u % KB) * 64, rb128 * BM, full0 + 8 * s, pw);
};
constexpr int PREW = (TN == 128 && VG_PREW128 > 0) ? VG_PREW128 : (TN == 256 && VG_PREW256 > 0) ? VG_PREW256 : STAGES;
const int n = na + (int)(ub1 - ub0), pre = n < PREW ? n : PREW;
auto load_b = [&](int s, int64_t u) {
const uint32_t dst = sbase + s * SBYTES + ABYTES + cr * BSLICE;
if constexpr (C > 1) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5, %6;"
:: "r"(dst), "l"(reinterpret_cast<uint64_t>(&xmap)), "r"((int)(u % KB) * 64), "r"((int)cr * (TN / C)),
"r"(full0 + 8 * s), "h"((uint16_t)((1 << C) - 1)), "l"(px) : "memory");
} else {
tma2d(dst, &xmap, (int)(u % KB) * 64, 0, full0 + 8 * s, px);
}
};
for (int i = 0; i < pre; i++) {
const int64_t u = unit(i);
mbar_expect(full0 + 8 * i, EXP);
load_a(i, u);
}
PDL_WAIT();
ED(1);
for (int i = 0; i < pre; i++) load_b(i, unit(i));
for (int i = pre; i < n; i++) {
const int s = i % STAGES;
const int64_t u = unit(i);
const unsigned long long p0 = pf_clk();
mbar_wait(empty0 + 8 * s, ((i / STAGES) - 1) & 1);
pq += pf_clk() - p0;
mbar_expect(full0 + 8 * s, EXP);
load_a(s, u);
load_b(s, u);
}
PFW(15, pq);
}
goto VG_PDONE;
}
{
const int wg = warp >> 2, wi = warp & 3, g = lane >> 2, q = lane & 3;
float acc[NACC];
int i = 0;
bool pending = false;
const int nunits = (int)((ua1 - ua0) + (ub1 - ub0));
auto release = [&](int s) {
if (s < 0) return;
if (lane == 0) {
if constexpr (C > 1 && !VG_LOCALREL) {
#pragma unroll
for (int p = 0; p < C; p++)
asm volatile("{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\n"
"mbarrier.arrive.shared::cluster.b64 _, [ra];\n}\n"
:: "r"(empty0 + 8 * s), "r"(p) : "memory");
} else {
mbar_arrive(empty0 + 8 * s);
}
}
};
for (int rg = 0; rg < 2; rg++) {
const int64_t u0 = rg ? ub0 : ua0, u1 = rg ? ub1 : ua1;
for (int64_t sb = u0; sb < u1;) {
const int gr = (int)(sb / KB), r = gr * C + (int)cr;
const int64_t se = (int64_t)(gr + 1) * KB < u1 ? (int64_t)(gr + 1) * KB : u1;
for (int64_t u = sb; u < se; u++, i++) {
const int s = i % STAGES;
const unsigned long long p0 = pf_clk();
mbar_wait(full0 + 8 * s, (i / STAGES) & 1);
pf[0] += pf_clk() - p0;
if (i == 0 && tid == 0) { ED(2); EDC(9); }
const uint32_t st = sbase + s * SBYTES;
const uint64_t db = desc_sw128(st + ABYTES);
const uint64_t da = desc_sw128(st + wg * 64 * 128);
wg_fence();
#pragma unroll
for (int kk = 0; kk < 4; kk++) {
if constexpr (TN == 256) wgmma_n256(acc, da + 2 * kk, db + 2 * kk, (u > sb || kk > 0) ? 1 : 0);
else wgmma_n128(acc, da + 2 * kk, db + 2 * kk, (u > sb || kk > 0) ? 1 : 0);
}
wg_commit();
const unsigned long long p1 = pf_clk();
wg_wait<0>();
pf[2] += pf_clk() - p1;
release(VG_RELAX && i >= nunits - STAGES ? -1 : s);
}
wg_wait<0>();
#pragma unroll
for (int j = 0; j < NACC; j++) keepf(acc[j]);
if (tid == 0) {
ED(3);
EDC(10);
if (rg == 0 && sb == ua0 && na > 0) ED(8);
PFW(11, pf[0]); PFW(12, pf[1]); PFW(13, pf[2]); PFW(14, pf[3]);
}
if (r * BM < nbf) {
#if VG_PLAN66
const int c0 = __ldg(tab + 2 * (G + 1) + gr), plane = __ldg(tab + 2 * (G + 1) + 2 * NG + cl), n32 = nbf;
#else
const int c0 = __ldg(tab + 2 * (G + 1) + gr), plane = cl - c0, n32 = nbf;
#endif
#if VG_RHL
float* oh = out32 + (size_t)plane * TN * 256 + r * 64 + wg * 32 + wi * 8 + g;
#pragma unroll
for (int j = 0; j < TN / 8; j++)
#pragma unroll
for (int e = 0; e < 2; e++) oh[(size_t)(8 * j + 2 * q + e) * 256] = acc[4 * j + e] + acc[4 * j + 2 + e];
if (plane == 0) {
const int cnt = __ldg(tab + 2 * (G + 1) + NG + gr);
for (int pz = cnt; pz < P32; pz++) {
float* oz = out32 + (size_t)pz * TN * 256 + r * 64 + wg * 32 + wi * 8 + g;
for (int t = q; t < TN; t += 4) oz[(size_t)t * 256] = 0.f;
}
}
(void)n32;
#else
float* o = out32 + (size_t)plane * TN * n32 + r * BM + wg * 64 + wi * 16 + g;
#pragma unroll
for (int j = 0; j < TN / 8; j++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int t = 8 * j + 2 * q + e;
o[(size_t)t * n32] = acc[4 * j + e];
o[(size_t)t * n32 + 8] = acc[4 * j + 2 + e];
}
if (plane == 0) {
const int cnt = __ldg(tab + 2 * (G + 1) + NG + gr);
for (int pz = cnt; pz < P32; pz++) {
float* oz = out32 + (size_t)pz * TN * n32 + r * BM + wg * 64 + wi * 16 + g;
#pragma unroll 4
for (int t = q; t < TN; t += 4) {
oz[(size_t)t * n32] = 0.f;
oz[(size_t)t * n32 + 8] = 0.f;
}
}
}
#endif
} else {
const int c0 = __ldg(tab + 2 * (G + 1) + gr), plane = cl - c0;
const uint32_t stg = stage_out + wg * HALF;
const int wtid = tid & 127, m = lane >> 3;
auto drain = [&]() {
if (pending) {
if (wtid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
asm volatile("bar.sync %0, 128;" :: "r"(1 + wg) : "memory");
}
};
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
drain();
#pragma unroll
for (int jj = 0; jj < TN / 16; jj += 2) {
const int j = hf * (TN / 16) + jj;
uint32_t rr[4];
#pragma unroll
for (int k = 0; k < 4; k++) {
__nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * j + 2 * k], acc[4 * j + 2 * k + 1]);
rr[k] = *reinterpret_cast<uint32_t*>(&v);
}
const int tok = 8 * (jj + (m >> 1)) + (lane & 7), c = 2 * wi + (m & 1);
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
:: "r"(stg + tok * 128 + ((c ^ (tok & 7)) << 4)), "r"(rr[0]), "r"(rr[1]), "r"(rr[2]), "r"(rr[3]) : "memory");
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync %0, 128;" :: "r"(1 + wg) : "memory");
if (wtid == 0) {
if (rt.red)
asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group [%0, {%1, %2}], [%3];"
:: "l"(reinterpret_cast<uint64_t>(&omap)), "r"(r * BM - nbf + wg * 64), "r"(hf * (TN / 2)), "r"(stg) : "memory");
else
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"(reinterpret_cast<uint64_t>(&omap)), "r"(r * BM - nbf + wg * 64), "r"(plane * TN + hf * (TN / 2)), "r"(stg) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
pending = true;
}
if (plane == 0 && !rt.red) {
const int cnt = __ldg(tab + 2 * (G + 1) + NG + gr);
if (cnt < P) {
drain();
for (int b = wtid * 16; b < HALF; b += 128 * 16)
asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(stg + b), "r"(0) : "memory");
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync %0, 128;" :: "r"(1 + wg) : "memory");
if (wtid == 0) {
for (int pz = cnt; pz < P; pz++)
for (int hf = 0; hf < 2; hf++)
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"(reinterpret_cast<uint64_t>(&omap)), "r"(r * BM - nbf + wg * 64), "r"(pz * TN + hf * (TN / 2)), "r"(stg) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
}
}
}
sb = se;
}
#if VG_RSIG
if (rg == 0 && u1 > u0 && rdy != nullptr && rt.ids)
asm volatile("bar.arrive 9, 288;" ::: "memory");
if (rg == 0 && u1 > u0 && rdy != nullptr && !rt.ids) {
#else
if (rg == 0 && u1 > u0 && rdy != nullptr) {
#endif
__threadfence();
asm volatile("bar.sync 3, 256;" ::: "memory");
if (tid == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(rdy) : "memory");
}
}
if ((tid & 127) == 0) {
if (rt.ps) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
else asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
if (tid == 0) ED(4);
}
done:
__syncwarp();
if (tid == 0) ED(5);
if (rt.ps) {
asm volatile("fence.proxy.async.global;" ::: "memory");
__threadfence();
__syncthreads();
if (threadIdx.x == 0) {
atomicAdd(rt.gbar, 1u);
unsigned c;
for (;;) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(c) : "l"(rt.gbar) : "memory");
if (c >= gridDim.x) break;
__nanosleep(64);
}
}
__syncthreads();
if constexpr (VG_PLANCALL || TN != 128) vg_plan_scatter(rt);
else __trap();
__syncthreads();
if (threadIdx.x == 0 && atomicAdd(rt.gbar + 1, 1u) == gridDim.x - 1) {
rt.gbar[0] = 0u;
rt.gbar[1] = 0u;
}
}
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), cudaEnableDefault, &q);
}
return fn;
}

#define VG_PROM 2
static CUtensorMap make_map(const void* p, int rows, int K, int box_rows) {
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)K * 2};
cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
cuuint32_t es[2] = {1, 1};
CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, (CUtensorMapL2promotion)VG_PROM,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return m;
}

static const CUtensorMap& cached_map(const void* p, int rows, int K, int box_rows) {
static std::map<std::tuple<const void*, int, int, int>, CUtensorMap> cache;
auto key = std::make_tuple(p, rows, K, box_rows);
auto it = cache.find(key);
if (it != cache.end()) return it->second;
return cache.emplace(key, make_map(p, rows, K, box_rows)).first->second;
}

template <int TN, int STAGES>
static int vg_smem() {
constexpr int SBYTES = (VG_FB ? 13312 : 128 * 128) + TN * 128, NB = VG_XW(TN) ? VG_NW + VG_NX : STAGES;
return (VG_XW(TN) ? NB * 16384 : STAGES * SBYTES) + TN * 128 + 16 * NB + 1024 + (VG_FBS ? 1024 + 4 * 8192 : 0) +
(VG_RT2 && TN == 128 ? 8192 + 128 : 0) + (VG_FIX == 5 && TN == 128 ? VG_FIXCAP * 264 + 256 : 0);
}

template <int TN, int STAGES, int C>
static void launch(const CUtensorMap& wm, const CUtensorMap& xm, const CUtensorMap& om, int N, int K, int P, const int* tab,
float* out32, int nbf, int P32, unsigned* rdy, const uint8_t* fbL, float fbscale, int grid, cudaStream_t st,
VgRoute rt = VgRoute{}) {
const int smem = vg_smem<TN, STAGES>();
auto k = vg_kernel<TN, STAGES, C>;
static bool init = false;
if (!init) {
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
if (C > 1) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
init = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid / C * C);
cfg.blockDim = dim3(VG_SMR ? 384 : (rt.ids ? 288 + 32 * VG_RW : 288) + VG_XW(TN));
TORCH_CHECK(!VG_LB || (int)cfg.blockDim.x <= VG_LB, "vg: VG_LB below the CTA's threads (routing on?)");
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
attr[1].id = cudaLaunchAttributeClusterDimension;
attr[1].val.clusterDim.x = (C == 1 && VG_CLX) ? VG_CLX : C;
attr[1].val.clusterDim.y = 1;
attr[1].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 2;
cudaError_t e = cudaLaunchKernelEx(&cfg, k, wm, xm, om, N, K, P, tab, out32, nbf, P32, rdy, fbL, fbscale, rt);
TORCH_CHECK(e == cudaSuccess, "vg launch: ", cudaGetErrorString(e));
}

static torch::Tensor g_fbL;
static double g_fbs = 1.0;
void vg_set_fb(torch::Tensor L, double s) {
g_fbL = L;
g_fbs = s;
}
static torch::Tensor g_fb128L;
static double g_fb128s = 1.0;
static const void* g_fb128W = nullptr;
static torch::Tensor g_fixofs, g_fixent;
void vg_set_fix(torch::Tensor ofs, torch::Tensor ent) {
g_fixofs = ofs;
g_fixent = ent;
}
void vg_set_fb128(torch::Tensor L, double s, torch::Tensor W) {
g_fb128L = L;
g_fb128s = s;
g_fb128W = W.data_ptr();
}

static void vg_impl(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor tab, int64_t grid, int64_t C,
c10::optional<torch::Tensor> out32, c10::optional<torch::Tensor> rdy, c10::optional<torch::Tensor> fbL,
double fbscale, VgRoute rt) {
const int T = x.size(0), K = x.size(1), N = W.size(0), P = out.size(0), nbf = N - out.size(2);
TORCH_CHECK(N % (128 * C) == 0 && K % 64 == 0 && (T == 128 || T == 256) && nbf % (128 * C) == 0 && nbf >= 0);
TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.size(1) == T);
TORCH_CHECK(nbf == 0 || (out32.has_value() && out32->size(1) == T && out32->size(2) == (VG_RHL ? nbf / 2 : nbf)));
TORCH_CHECK(!VG_RHL || nbf == 0 || rt.ep, "vg: VG_RHL's router planes are read by vg_route_ep's routing only");
const CUtensorMap& wm = cached_map(W.data_ptr(), N, K, 128);
const CUtensorMap& xm = cached_map(x.data_ptr(), T, K, T / C);
const CUtensorMap& om = cached_map(out.data_ptr(), P * T, N - nbf, T / 2);
float* o32 = nbf ? out32->data_ptr<float>() : nullptr;
const int P32 = nbf ? out32->size(0) : 0;
TORCH_CHECK(!VG_RT2 || !rt.ids || T > 128 || P32 <= 16, "vg: VG_RT2's exchange holds 16 planes");
unsigned* rp = rdy.has_value() ? reinterpret_cast<unsigned*>(rdy->data_ptr<int>()) : nullptr;
TORCH_CHECK(!VG_FB || fbL.has_value(), "vg: VG_FB needs the format-B layout");
const uint8_t* fl = fbL.has_value() ? fbL->data_ptr<uint8_t>() : nullptr;
auto st = c10::cuda::getCurrentCUDAStream();
TORCH_CHECK(tab.numel() == 2 * (grid / C + 1) + 2 * (N / 128 / C) + (VG_PLAN66 ? grid / C : 0)
&& tab.scalar_type() == torch::kInt32);
#define VG_CASE(TV, SV, CV) if (T == TV && C == CV) launch<TV, SV, CV>(wm, xm, om, N, K, P, tab.data_ptr<int>(), o32, nbf, P32, rp, fl, (float)fbscale, (int)grid, st, rt); else
VG_CASE(256, VG_STAGES256, 1) VG_CASE(256, VG_STAGES256, 2) VG_CASE(256, VG_STAGES256, 4)
VG_CASE(128, VG_STAGES128, 1) VG_CASE(128, VG_STAGES128, 2) VG_CASE(128, VG_STAGES128, 4)
TORCH_CHECK(false, "vg: no instance");
#undef VG_CASE
}

void vg(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor tab, int64_t grid, int64_t C,
c10::optional<torch::Tensor> out32, c10::optional<torch::Tensor> rdy, c10::optional<torch::Tensor> fbL,
double fbscale) {
vg_impl(x, W, out, tab, grid, C, out32, rdy, fbL, fbscale, VgRoute{});
}

void vg_route_ps(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor tab, int64_t grid, int64_t C,
torch::Tensor out32, torch::Tensor rdy, int64_t rdy_n, torch::Tensor bias, double mult, double eps,
torch::Tensor ids, torch::Tensor weights, torch::Tensor routed, torch::Tensor w2p,
torch::Tensor local_start, torch::Tensor plan, torch::Tensor route_token, torch::Tensor route_w,
torch::Tensor token_route, torch::Tensor ss, torch::Tensor X, int64_t wg, std::vector<int64_t> geom,
torch::Tensor gbar) {
TORCH_CHECK(out32.size(2) == 512 && ids.size(0) == x.size(0) && ids.size(1) == 8 && bias.numel() == 256 &&
geom.size() >= 13 && out.size(2) == 4096 && grid / C * C <= 132);
TORCH_CHECK(VG_PLANCALL || x.size(0) != 128, "vg_route_ps at 128 tokens needs -DVG_PLANCALL=1");
VgRoute rt{bias.data_ptr<float>(), ids.data_ptr<int>(), weights.data_ptr<float>(),
reinterpret_cast<unsigned*>(routed.data_ptr<int>()), nullptr, (float)mult, (float)eps, (int)x.size(0),
(int)rdy_n};
rt.ps = 1;
rt.P = (int)out.size(0);
rt.rstride = (int)out.size(2);
rt.RP = (int)X.size(1);
rt.wg = (int)wg;
rt.planes = reinterpret_cast<const __nv_bfloat16*>(out.data_ptr());
rt.w2p = w2p.data_ptr<float>();
rt.local_start = local_start.data_ptr<int>();
rt.plan = plan.data_ptr<int>();
rt.route_token = route_token.data_ptr<int>();
rt.token_route = token_route.data_ptr<int>();
rt.route_w = route_w.data_ptr<float>();
rt.ss = ss.data_ptr<float>();
rt.X = reinterpret_cast<__nv_bfloat16*>(X.data_ptr());
rt.gbar = reinterpret_cast<unsigned*>(gbar.data_ptr<int>());
for (int i = 0; i < 13; i++) rt.g[i] = (int)geom[i];
vg_impl(x, W, out, tab, grid, C, out32, rdy, c10::nullopt, 1.0, rt);
}

void vg_route(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor tab, int64_t grid, int64_t C,
torch::Tensor out32, torch::Tensor rdy, int64_t rdy_n, torch::Tensor bias, double mult, double eps,
torch::Tensor ids, torch::Tensor weights, torch::Tensor routed, c10::optional<torch::Tensor> done) {
TORCH_CHECK(out32.size(2) == 512 && ids.size(0) == x.size(0) && ids.size(1) == 8 && bias.numel() == 256);
VgRoute rt{bias.data_ptr<float>(), ids.data_ptr<int>(), weights.data_ptr<float>(),
reinterpret_cast<unsigned*>(routed.data_ptr<int>()),
done.has_value() ? reinterpret_cast<unsigned*>(done->data_ptr<int>()) : nullptr,
(float)mult, (float)eps, (int)x.size(0), (int)rdy_n};
vg_impl(x, W, out, tab, grid, C, out32, rdy, c10::nullopt, 1.0, rt);
}

void vg_route_ep(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor tab, int64_t grid, int64_t C,
torch::Tensor out32, torch::Tensor rdy, int64_t rdy_n, torch::Tensor bias, double mult, double eps,
torch::Tensor ids, torch::Tensor weights, torch::Tensor routed, torch::Tensor local_start,
torch::Tensor plan, torch::Tensor fill, torch::Tensor rank, std::vector<int64_t> geom, int64_t mode,
int64_t red) {
TORCH_CHECK(out32.size(2) == (VG_RHL ? 256 : 512) && ids.size(0) == x.size(0) && ids.size(1) == 8 && bias.numel() == 256 &&
geom.size() >= 13 && geom[6] == 0 && rank.numel() == ids.numel() && fill.numel() >= 32);
VgRoute rt{bias.data_ptr<float>(), ids.data_ptr<int>(), weights.data_ptr<float>(),
reinterpret_cast<unsigned*>(routed.data_ptr<int>()), nullptr, (float)mult, (float)eps, (int)x.size(0),
(int)rdy_n};
rt.ep = (int)mode;
rt.red = (int)red;
TORCH_CHECK(VG_PLANCALL || x.size(0) != 128 || (mode != 2 && mode != 3),
"vg_route_ep modes 2 / 3 at 128 tokens need -DVG_PLANCALL=1");
TORCH_CHECK(!red || out.size(0) == 1, "vg_route_ep: red needs one plane");
rt.local_start = local_start.data_ptr<int>();
rt.plan = plan.data_ptr<int>();
rt.fill = fill.data_ptr<int>();
rt.rank = rank.data_ptr<int>();
for (int i = 0; i < 13; i++) rt.g[i] = (int)geom[i];
vg_impl(x, W, out, tab, grid, C, out32, rdy, c10::nullopt, 1.0, rt);
}

template <int TN, int STAGES, int C>
static int max_clusters() {
const int smem = vg_smem<TN, STAGES>();
auto k = vg_kernel<TN, STAGES, C>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
if (C > 1) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(132 / C * C);
cfg.blockDim = dim3(288 + VG_XW(TN));
cfg.dynamicSmemBytes = smem;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
int n = 0;
cudaError_t e = cudaOccupancyMaxActiveClusters(&n, k, &cfg);
TORCH_CHECK(e == cudaSuccess, "max clusters: ", cudaGetErrorString(e));
return n;
}

torch::Tensor vg_trace() {
auto t = torch::empty({1024, 12}, torch::dtype(torch::kInt64));
return t;
}

int64_t vg_max_clusters(int64_t T, int64_t C) {
if (T == 256) return C == 1 ? max_clusters<256, VG_STAGES256, 1>() : C == 2 ? max_clusters<256, VG_STAGES256, 2>() : max_clusters<256, VG_STAGES256, 4>();
return C == 1 ? max_clusters<128, VG_STAGES128, 1>() : C == 2 ? max_clusters<128, VG_STAGES128, 2>() : max_clusters<128, VG_STAGES128, 4>();
}

std::vector<int64_t> vg_planes(int64_t N, int64_t K, int64_t grid, int64_t C) {
const int64_t KB = K / 64, U = (N / 128 / C) * KB, G = grid / C;
std::vector<int64_t> r;
for (int64_t b = 0; b < N / 128; b++) {
const int64_t gb = b / C;
r.push_back(vg_cta_of((gb + 1) * KB - 1, U, G) - vg_cta_of(gb * KB, U, G) + 1);
}
return r;
}
"""
okc_vg_CPP_SRC = r"""
#include <torch/extension.h>
void vg(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor tab, int64_t grid, int64_t C,
c10::optional<torch::Tensor> out32, c10::optional<torch::Tensor> rdy, c10::optional<torch::Tensor> fbL,
double fbscale);
void vg_route(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor tab, int64_t grid, int64_t C,
torch::Tensor out32, torch::Tensor rdy, int64_t rdy_n, torch::Tensor bias, double mult, double eps,
torch::Tensor ids, torch::Tensor weights, torch::Tensor routed, c10::optional<torch::Tensor> done);
void vg_route_ep(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor tab, int64_t grid, int64_t C,
torch::Tensor out32, torch::Tensor rdy, int64_t rdy_n, torch::Tensor bias, double mult, double eps,
torch::Tensor ids, torch::Tensor weights, torch::Tensor routed, torch::Tensor local_start,
torch::Tensor plan, torch::Tensor fill, torch::Tensor rank, std::vector<int64_t> geom, int64_t mode,
int64_t red);
void vg_route_ps(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor tab, int64_t grid, int64_t C,
torch::Tensor out32, torch::Tensor rdy, int64_t rdy_n, torch::Tensor bias, double mult, double eps,
torch::Tensor ids, torch::Tensor weights, torch::Tensor routed, torch::Tensor w2p,
torch::Tensor local_start, torch::Tensor plan, torch::Tensor route_token, torch::Tensor route_w,
torch::Tensor token_route, torch::Tensor ss, torch::Tensor X, int64_t wg, std::vector<int64_t> geom,
torch::Tensor gbar);
std::vector<int64_t> vg_planes(int64_t N, int64_t K, int64_t grid, int64_t C);
void vg_set_fb(torch::Tensor L, double s);
void vg_set_fb128(torch::Tensor L, double s, torch::Tensor W);
void vg_set_fix(torch::Tensor ofs, torch::Tensor ent);
int64_t vg_max_clusters(int64_t T, int64_t C);
torch::Tensor vg_trace();
"""
okc_vg__mods = {}
def okc_vg_plan(N, K, G, C, E=2, nr=0, Gr=0, Er=None):
	KB, NG = (K // 64, N // 128 // C)
	U, Ur = (NG * KB, nr * KB)
	Er = E if Er is None else Er
	a = [0] * (G + 1)
	if nr:
		for c in range(G + 1):
			a[c] = Ur * min(c, Gr) // Gr
	cost0 = [a[c + 1] - a[c] + (Er if a[c + 1] > a[c] else 0) for c in range(G)]

	def fill(M):
		b, u = ([Ur], Ur)
		for c in range(G):
			cost, segs = (cost0[c], 1 if cost0[c] else 0)
			while u < U:
				take = min((u // KB + 1) * KB, U) - u
				extra = E if segs else 0
				if cost + extra + take <= M:
					cost += extra + take
					u += take
					segs += 1
				else:
					rem = M - cost - extra
					if rem > 0:
						u += rem
					break
			b.append(u)
		return b
	lo, hi = (max(cost0 + [-(-(U - Ur + sum(cost0)) // G)]), U + E * G + KB)
	while lo < hi:
		mid = (lo + hi) // 2
		if fill(mid)[-1] >= U:
			hi = mid
		else:
			lo = mid + 1
	b = fill(lo)
	first, cnt = ([], [])
	for gr in range(NG):
		rng = a if gr < nr else b
		f = next((c for c in range(G) if rng[c + 1] > gr * KB))
		last = next((c for c in range(G) if rng[c + 1] > (gr + 1) * KB - 1))
		first.append(f)
		cnt.append(last - f + 1)
	return (a + b + first + cnt, max(cnt[:nr]) if nr else 0, max(cnt[nr:]))
okc_vg_A_EXP = 112
def okc_vg__prepare_nat(w):
	N, K = w.shape
	t = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)
	t = t.permute(0, 3, 4, 2, 6, 5, 1, 7).contiguous()
	return t.view(torch.int32).reshape(N // 16, K // 64, 4, 32, 4)
def okc_vg_compress_b(w):
	N, K = w.shape
	bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
	e = bits >> 7 & 255
	hist = torch.bincount(e.flatten(), minlength=256)
	e0 = max(range(1, 240), key=lambda s: int(hist[s:s + 16].sum()))
	c = (e - e0).clamp(0, 15)
	sgn = bits >> 15 & 1
	dec = (sgn << 15 | c + okc_vg_A_EXP << 7 | bits & 127).to(torch.int16).view(torch.bfloat16).float() * 2.0 ** (e0 - okc_vg_A_EXP)
	delta = (w.float() - dec).contiguous()
	v = sgn << 12 | c << 8 | (c & 1) << 7 | bits & 127
	fr = okc_vg__prepare_nat(v.to(torch.int16).view(torch.bfloat16)).view(torch.int16)
	fr = fr.reshape(N // 16, K // 64, 4, 32, 8).to(torch.int64) & 65535
	low, sg, ch = (fr & 255, fr >> 12 & 1, (fr >> 8 & 15) >> 1)
	l0 = low[..., 0] | low[..., 1] << 8 | low[..., 2] << 16 | low[..., 3] << 24
	l1 = low[..., 4] | low[..., 5] << 8 | low[..., 6] << 16 | low[..., 7] << 24
	hw = torch.zeros_like(l0)
	for k in range(4):
		hw |= sg[..., k] << 8 * k + 7 | ch[..., k] << 8 * k
		hw |= sg[..., 4 + k] << (8 * k + 11) % 32 | ch[..., 4 + k] << 8 * k + 4
	words = torch.stack([l0[:, :, 0], l1[:, :, 0], l0[:, :, 1], l1[:, :, 1], l0[:, :, 2], l1[:, :, 2], l0[:, :, 3], l1[:, :, 3], hw[:, :, 0], hw[:, :, 1], hw[:, :, 2], hw[:, :, 3]], dim=-1)
	words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous()
	packed = words.view(torch.uint8).reshape(N // 16, K // 64, 32, 48)
	nz = (delta != 0).nonzero()
	n_idx, k_idx = (nz[:, 0], nz[:, 1])
	key = n_idx // 16 * (K // 64) + k_idx // 64
	order = torch.argsort(key, stable=True)
	key, n_idx, k_idx = (key[order], n_idx[order], k_idx[order])
	cofs = torch.zeros(N // 16 * (K // 64) + 1, dtype=torch.int32, device=w.device)
	cofs[1:] = torch.cumsum(torch.bincount(key, minlength=N // 16 * (K // 64)), 0).to(torch.int32)
	cpos = (n_idx % 16 * 64 + k_idx % 64).to(torch.int32).contiguous()
	cval = delta[n_idx, k_idx].contiguous()
	return {'W': packed, 'e0': e0, 'cofs': cofs, 'cpos': cpos, 'cval': cval, 'scale': 2.0 ** (e0 - okc_vg_A_EXP), 'fmt': 1}
def okc_vg_fix_b128(c, w):
	K = w.shape[1]
	cnt = (c['cofs'][1:] - c['cofs'][:-1]).long()
	key = torch.repeat_interleave(torch.arange(cnt.numel(), device=w.device), cnt)
	pos = c['cpos'][:key.numel()].long()
	rg, row, k = (key // (K // 64), pos // 64, key % (K // 64) * 64 + pos % 64)
	wt = w[rg * 16 + row, k]
	ws = (wt.float() / c['scale']).bfloat16()
	assert torch.equal(ws.float() * c['scale'], wt.float()), 'VG_FIX: a corrected weight is not exact in the decoded scale'
	bits = wt.contiguous().view(torch.int16).long() & 65535
	cc = ((bits >> 7 & 255) - c['e0']).clamp(0, 15)
	ds = bits >> 15 << 15 | cc + okc_vg_A_EXP << 7 | bits & 127
	ent = torch.stack([k << 4 | row, ws.contiguous().view(torch.int16).long() & 65535 | ds << 16], 1)
	ent = torch.where(ent >= 2 ** 31, ent - 2 ** 32, ent).int().contiguous()
	return (c['cofs'].int().contiguous(), ent)
def okc_vg_relayout_b128(c, w):
	N, K = w.shape
	W = c['W'][:N // 16]
	NG, KCH = W.shape[:2]
	cnt = (c['cofs'][1:] - c['cofs'][:-1])[:NG * KCH].long()
	if int(cnt.max()) > 4:
		return None
	key = torch.repeat_interleave(torch.arange(NG * KCH, device=w.device), cnt)
	rank = torch.arange(key.numel(), device=w.device) - c['cofs'][:-1].long()[key]
	rg, ch = (key // KCH, key % KCH)
	pos = c['cpos'][:key.numel()].long()
	row, col = (pos // 64, pos % 64)
	wt = w[rg * 16 + row, ch * 64 + col].float()
	ws = (wt / c['scale']).bfloat16()
	assert torch.equal(ws.float() * c['scale'], wt), 'format B: a corrected weight is not exact in the decoded scale'
	ent = 1 << 31 | (row & 7) * 4 + ((col & 7) >> 1) << 21 | (col & 1) << 20 | (col >> 4) * 4 + (row >> 3) + 2 * (col >> 3 & 1) << 16 | ws.view(torch.int16).long() & 65535 | (cnt[key] > rank + 1).long() << 30
	blk = torch.zeros(NG // 8, KCH, 8, 4, dtype=torch.int64, device=w.device)
	blk[rg // 8, ch, rg % 8, rank] = ent
	blk = torch.where(blk >= 2 ** 31, blk - 2 ** 32, blk).int().view(torch.uint8).view(NG // 8, KCH, 128)
	tiles = W.reshape(NG // 8, 8, KCH, 1536).permute(0, 2, 1, 3).reshape(NG // 8, KCH, 8 * 1536)
	return torch.cat([tiles, blk], dim=-1).contiguous()
okc_vg__plans = {}
def okc_vg_plan_tensor(N, K, G, C, E=2, device='cuda', nr=0, Gr=0, Er=None):
	key = (N, K, G, C, E, nr, Gr, Er)
	if key not in okc_vg__plans:
		tab, P32, P = okc_vg_plan(N, K, G, C, E, nr, Gr, Er)
		okc_vg__plans[key] = (torch.tensor(tab, dtype=torch.int32, device=device), P32, P)
	return okc_vg__plans[key]
okc_vg__mods = {}
def okc_vg_module(flags=''):
	flags = flags or ''
	if not any(('-D' + key in flags for key in ('VG_RELAX', 'VG_FB', 'VG_MODE'))):
		flags += ' -DVG_RELAX=1 -DVG_ENDREAD=1 -Xcompiler -fno-gnu-unique'
	if flags not in okc_vg__mods:
		import hashlib
		tag = hashlib.md5((okc_vg_CUDA_SRC + flags).encode()).hexdigest()[:8]
		okc_vg__mods[flags] = load_inline(name='okc_vg_' + tag, cpp_sources=okc_vg_CPP_SRC + edge.CPP, cuda_sources=okc_vg_CUDA_SRC.replace('EDGE_SRC', edge.SRC), functions=['vg', 'vg_route', 'vg_route_ep', 'vg_route_ps', 'vg_max_clusters', 'vg_set_fb128', 'vg_set_fix'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '-lineinfo', *flags.split()], extra_ldflags=['-lcuda'])
	return okc_vg__mods[flags]

# ---- vg66.py as okc_vg66
def okc_vg66_plan(T=256):
	assert T in (128, 256)
	a, b = ([0], [256])
	first, count = ([0, 10], [10, 10])
	planes = []
	for half in range(2):
		for g in range(8):
			router = [12, 0, 0, 0] if g else [15, 15, 14, 0, 0]
			pooler = [20, 36, 36, 36] if g else [18, 18, 19, 36, 37]
			if T == 128:
				router = [13, 0, 0, 0] if g else [12, 12, 13, 0, 0]
				pooler = [19, 36, 36, 37] if g else [20, 20, 18, 35, 35]
			first.append(len(a) - 1)
			count.append(len(pooler))
			for ru, pu in zip(router, pooler):
				planes.append(sum((p >= 0 for p in planes)) % 10 if ru else -1)
				a.append(a[-1] + ru)
				b.append(b[-1] + pu)
	assert len(a) == 67 and a[-1] == 256 and (b[-1] == 2304)
	return a + b + first + count + planes
okc_vg66__plans = {}
def okc_vg66_plan_tensor(device, T=256):
	key = (device, T)
	if key not in okc_vg66__plans:
		okc_vg66__plans[key] = torch.tensor(okc_vg66_plan(T), dtype=torch.int32, device=device)
	return (okc_vg66__plans[key], 10, 5)
def okc_vg66_module(flags=''):
	return okc_vg_module(flags + ' -DVG_PLAN66=1 -Xcompiler -fno-gnu-unique')

# ---- pk.py as okc_pk
okc_pk_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define PKD(k) do { if (A.dbg && threadIdx.x == 0) asm volatile("st.relaxed.sys.global.b32 [%0], %1;" :: "l"(A.dbg + 4 * blockIdx.x), "r"(k) : "memory"); } while (0)
#define PKT(k) PKD(100 + (k))
#define PKX() do {} while (0)
#define PKS(n) do {} while (0)
#define PK_PXF 1
#define PK_NG 0
#define PK_POLL_NS 200
#define PK_UPLAN 1
#define PK_CL 1
#define PK_CMAX 128
#define PK2 0
#ifndef PK_FULL
#define PK_FULL 0
#endif
#define PKF_NS 10
#define PKF_KVW 0
#define PKF_MG 1
#define PKF_KVH 1
namespace {
constexpr int H = 8192, HQ = 16, HD = 64;
constexpr int STG = 12416;
constexpr int RSTG = 8192;
#define PK_NRT(o0, o1) (PK_RPK ? (16 * ((o1) - (o0)) + 11) / 12 : 2 * ((o1) - (o0)))
constexpr int NSLOT = PK2 ? 11 : PK_FULL ? PKF_NS : 12;
constexpr int NQKV = 80 * 16, NGATE = 64 * 16, NOT = 512;
constexpr int NATT = 16;
constexpr int KROW = 80;
constexpr int KMAX = 256;
constexpr int LL_QKV = 0;
constexpr int LL_ATT = LL_QKV + 144 * 4 * 16;
constexpr int LL_Z = LL_ATT + 2 * 8 * 8 * 66;
constexpr int LL_SC = LL_Z + 16 * 32;
constexpr int LL_H = LL_SC + 160 * 4;
constexpr int LL_WORDS = LL_H + 128 * 32;
constexpr int LL_P = LL_WORDS + 1536, LL_PSS = LL_P + 4096, LL_PLAN = LL_PSS + 128, LL_INT = LL_PLAN + 32,
LL_YP = LL_INT + 8 * 128 * 16, LL_YS = LL_YP + 8 * 128 * 16, LL_S1 = LL_YS + 8 * 128,
LL_SUM = LL_S1 + 1024, LL_WORDS2 = LL_SUM + 512;
constexpr int LL_UPL = LL_WORDS + 1536;
constexpr int LL_PLL = LL_UPL + 32;
constexpr int LL_ATTF = LL_PLL + 4096;
constexpr int LL_ZF = LL_ATTF + 16 * 160 * 34;
constexpr int MSTG = 9216, USTG = 8192;
constexpr int NOG = 128;
constexpr int R_CTA = 1;
constexpr int NC = 16;
#define PK_NP 2
#define PK_RPK 1
#define PK_LGDET 0
#define PK_DMX_KVE 1
#define PK_DMX_RF 2
#define PK_RF_FIRST 4
#define PK_DMX_LGC 8
#define PK_LEAN2 (!PK2)
#define PK_NP_FROM 8
static_assert(PK_NP == 1 || (PK_NP == 2 && !PK2 && NSLOT % 2 == 0), "PK_NP 2 needs an even ring and PK2 off");
constexpr int NTHR = 32 * (NC + 2 + (PK_NP - 1));
constexpr int RING_BYTES = NSLOT * STG;
constexpr int SX_OFF = RING_BYTES;
constexpr int AUX_OFF = SX_OFF + H * 2;
constexpr int FCH = 128, FBUF = FCH * 256, PTCAP = 640;
constexpr int F_PT = 2 * FBUF, F_Q8 = F_PT + PTCAP * 4, F_KN = F_Q8 + 1024, F_VN = F_KN + 128;
constexpr int AUX_FULL = 40960 + (12 - PKF_NS) * STG > F_VN + 128 ? 40960 + (12 - PKF_NS) * STG : F_VN + 128;
constexpr int AUX_BYTES = PK2 ? 49152 : PK_FULL ? AUX_FULL : 40960;
static_assert(!PK_FULL || F_VN + 128 <= AUX_BYTES, "PK_FULL's attention buffers");
constexpr int CL_OFF = AUX_OFF + AUX_BYTES;
constexpr int CL_BLK = 128 + 8 * PK_CMAX;
constexpr int SMEM_DYN = CL_OFF + (PK_CL ? 128 + CL_BLK : 0);
constexpr int NR = NC + (PK_CL ? 1 : 0);

struct PkArgs {
const uint8_t* Lqkv;
const uint8_t* Lo;
const float* Lr;
const uint8_t* Lp;
float qkv_scale, o_scale, p_scale;
float* p_out;
int* dbg;
const __nv_bfloat16* x;
const float* s;
const float* a1;
const float* b1;
const float* w1p;
const int64_t* pos;
const int64_t* cache_loc;
const int* seq_lens;
const int* page_table;
int pshift, window, rope, D, Dq, Dp;
int Dp0;
#if PK_FULL
int pf;
#endif
uint8_t* kc;
uint8_t* vc;
const float* k_scale;
const float* v_scale;
const float* inv_freq;
float scale_log2;
float* s1_out;
__nv_bfloat16* h_out;
float* logits;
unsigned long long* ll;
int* ctl;
const float* bias;
const int* local_start;
float mult, eps;
int* ids;
float* wts;
int* plan;
int* route_token;
float* route_w;
int* token_route;
float* ss;
const uint8_t* w13;
int moe_grid;
const uint8_t* w2l;
const uint8_t* wu;
const float* g13;
const float* g2;
const __nv_bfloat16* post_w;
const float* w2p;
const float* a2;
const float* b2;
const float* w3p;
const float* w4p;
float* s2_out;
__nv_bfloat16* out;
int Dm;
const uint8_t* cblk;
unsigned long long* upl;
};

__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory");
}
#define PK_PLL 0
#define PK_FRC 0
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
:: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void bar_c() { asm volatile("bar.sync 1, %0;" :: "n"(NC * 32) : "memory"); }
__device__ __forceinline__ void bar_ch() { asm volatile("bar.sync 3, %0;" :: "n"(NC * 32 + 32) : "memory"); }
__device__ __forceinline__ void bar_ch_arrive() { asm volatile("bar.arrive 3, %0;" :: "n"(NC * 32 + 32) : "memory"); }
__device__ __forceinline__ int bar_c_and(int v) {
int r;
asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nbar.red.and.pred q, 1, %2, p;\nselp.u32 %0, 1, 0, q;\n}\n"
: "=r"(r) : "r"(v), "n"(NC * 32) : "memory");
return r;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_fp8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
uint32_t r;
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
return r;
}
__device__ __forceinline__ void ldsm_x4_t2(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t fp8x2_h2(uint32_t v) {
__half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v, __NV_E4M3);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
__half2 h = __floats2half2_rn(a, b);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float ex2f(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
return y;
}
__device__ __forceinline__ uint8_t to_e4m3(float v) { return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16(v)); }

__device__ __forceinline__ void ll_put(unsigned long long* p, uint32_t data, uint32_t tag) {
const unsigned long long w = ((unsigned long long)tag << 32) | data;
asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ unsigned long long ll_ld(const unsigned long long* p) {
unsigned long long w;
asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w) : "l"(p) : "memory");
return w;
}
template <int N>
__device__ __forceinline__ void ll_get(const unsigned long long* base, const int* idx, uint32_t* out, uint32_t tag,
int sleep_ns = PK_POLL_NS) {
unsigned need = 0;
#pragma unroll
for (int i = 0; i < N; i++)
if (idx[i] >= 0) need |= 1u << i;
for (int rounds = 0; need; rounds++) {
if (rounds) __nanosleep(sleep_ns);
unsigned long long w[N];
#pragma unroll
for (int i = 0; i < N; i++)
if (need >> i & 1) w[i] = ll_ld(base + idx[i]);
#pragma unroll
for (int i = 0; i < N; i++)
if ((need >> i & 1) && (uint32_t)(w[i] >> 32) == tag) {
out[i] = (uint32_t)w[i];
need &= ~(1u << i);
}
}
}

template <int N>
__device__ __forceinline__ void ll_get2(const unsigned long long* base, const int* idx, uint32_t* out, uint32_t tag,
int sleep_ns = PK_POLL_NS) {
unsigned need = 0;
#pragma unroll
for (int i = 0; i < N; i++)
if (idx[i] >= 0) need |= 1u << i;
for (int rounds = 0; need; rounds++) {
if (rounds) __nanosleep(sleep_ns);
unsigned long long w[2 * N];
#pragma unroll
for (int i = 0; i < N; i++)
if (need >> i & 1)
asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];" : "=l"(w[2 * i]), "=l"(w[2 * i + 1]) : "l"(base + idx[i]) : "memory");
#pragma unroll
for (int i = 0; i < N; i++)
if ((need >> i & 1) && (uint32_t)(w[2 * i] >> 32) == tag && (uint32_t)(w[2 * i + 1] >> 32) == tag) {
out[2 * i] = (uint32_t)w[2 * i];
out[2 * i + 1] = (uint32_t)w[2 * i + 1];
need &= ~(1u << i);
}
}
}

template <int N>
__device__ __forceinline__ int ll_get_n(const unsigned long long* base, const int* idx, uint32_t* out, uint32_t tag, unsigned long long* tlast) {
unsigned need = 0;
#pragma unroll
for (int i = 0; i < N; i++)
if (idx[i] >= 0) need |= 1u << i;
int rounds = 0;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tlast[2]));
for (bool first = true; need; first = false) {
if (!first) __nanosleep(PK_POLL_NS);
unsigned long long w[N];
#pragma unroll
for (int i = 0; i < N; i++)
if (need >> i & 1) w[i] = ll_ld(base + idx[i]);
#pragma unroll
for (int i = 0; i < N; i++)
if ((need >> i & 1) && (uint32_t)(w[i] >> 32) == tag) {
out[i] = (uint32_t)w[i];
need &= ~(1u << i);
}
rounds++;
unsigned long long t_;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));
if (rounds == 1) tlast[0] = t_;
tlast[1] = t_;
}
return rounds;
}
__device__ __forceinline__ int sh_lo(int S, int c, int G) { return (int)((unsigned)(S * c) / (unsigned)G); }
__device__ __forceinline__ int sh_owner(int S, int s, int G) { return (int)((unsigned)((s + 1) * G - 1) / (unsigned)S); }
__device__ __forceinline__ int att_cta(int i, int G) { return i * G / NATT; }

__device__ __forceinline__ void fmtb_main(const unsigned char* stage, int w, const __nv_bfloat16* xc, int lane, float* acc,
float* acc2) {
const int g = lane >> 2, q = lane & 3;
const unsigned char* wp = stage + w * 1536 + lane * 48;
const uint4 sm0 = *reinterpret_cast<const uint4*>(wp), sm1 = *reinterpret_cast<const uint4*>(wp + 16);
const uint4 cw = *reinterpret_cast<const uint4*>(wp + 32);
uint32_t k38;
asm("mov.b32 %0, 0x38383838;" : "=r"(k38));
uint4 xa = make_uint4(0, 0, 0, 0), xb = xa;
if (g == 0) {
xa = *reinterpret_cast<const uint4*>(xc + 16 * q);
xb = *reinterpret_cast<const uint4*>(xc + 16 * q + 8);
}
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint32_t lo = j == 0 ? sm0.x : j == 1 ? sm0.z : j == 2 ? sm1.x : sm1.z;
const uint32_t hi = j == 0 ? sm0.y : j == 1 ? sm0.w : j == 2 ? sm1.y : sm1.w;
const uint32_t code = j == 0 ? cw.x : j == 1 ? cw.y : j == 2 ? cw.z : cw.w;
uint32_t ha, hb;
asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(ha) : "r"(code), "r"(k38));
asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hb) : "r"(__funnelshift_r(code, code, 4)), "r"(k38));
const uint32_t a0 = __byte_perm(lo, ha, 0x5140u), a1 = __byte_perm(lo, ha, 0x7362u);
const uint32_t a2 = __byte_perm(hi, hb, 0x5140u), a3 = __byte_perm(hi, hb, 0x7362u);
const uint4& xv = j < 2 ? xa : xb;
mma16816((j & 1) ? acc2 : acc, a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
}
}
__device__ __forceinline__ uint32_t sc_pair(uint32_t word, uint32_t sel) {
const uint32_t b = __byte_perm(word, 0u, sel);
return (b << 4) + 0x73007300u;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
uint32_t r;
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
return r;
}
__device__ __forceinline__ uint32_t imad_lo4(uint32_t a, uint32_t b) {
uint32_t r;
asm("mad.lo.u32 %0, %1, %2, 0;" : "=r"(r) : "r"(a), "r"(b));
return r;
}
__device__ __forceinline__ uint32_t hlo(uint32_t v) {
uint32_t r;
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};}" : "=r"(r) : "r"(v));
return r;
}
__device__ __forceinline__ uint32_t hhi(uint32_t v) {
uint32_t r;
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};}" : "=r"(r) : "r"(v));
return r;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t* a) {
constexpr uint32_t M = 0x81C081C0u;
a[0] = bmul2(q & M, sg);
a[1] = bmul2(__funnelshift_l(q, q, 13) & M, sg8);
a[2] = bmul2(__funnelshift_l(q, q, 10) & M, sg);
a[3] = bmul2(imad_lo4(q & 0x001B001Bu, 0x1084u) & M, sg8);
}
__device__ __forceinline__ void fp4_block(const unsigned char* blk, const __nv_bfloat16* xc, int lane, float (*acc)[4]) {
const int g = lane >> 2, q = lane & 3;
const uint4 w0 = *reinterpret_cast<const uint4*>(blk + lane * 16);
const uint4 w1 = *reinterpret_cast<const uint4*>(blk + 512 + lane * 16);
const uint32_t s0 = *reinterpret_cast<const uint16_t*>(blk + 1024 + lane * 2);
const uint32_t s1 = *reinterpret_cast<const uint16_t*>(blk + 1088 + lane * 2);
uint4 xa = make_uint4(0, 0, 0, 0), xb = xa;
if (g == 0) {
xa = *reinterpret_cast<const uint4*>(xc + 16 * q);
xb = *reinterpret_cast<const uint4*>(xc + 16 * q + 8);
}
const uint32_t va = sc_pair(s0, 0x4140u), vb = sc_pair(s1, 0x4140u);
const uint32_t sg[2] = {hlo(va), hlo(vb)}, sg8[2] = {hhi(va), hhi(vb)};
#pragma unroll
for (int jj = 0; jj < 4; jj++)
#pragma unroll
for (int a = 0; a < 2; a++) {
const uint4& wv = a ? w1 : w0;
const uint32_t word = jj == 0 ? wv.x : jj == 1 ? wv.y : jj == 2 ? wv.z : wv.w;
uint32_t af[4];
dq4(word, sg[a], sg8[a], af);
const uint4& xv = jj < 2 ? xa : xb;
mma16816(acc[a], af[0], af[1], af[2], af[3], (jj & 1) ? xv.z : xv.x, (jj & 1) ? xv.w : xv.y);
}
}
__device__ __forceinline__ void fmtb_corr(const unsigned char* stage, int w, const __nv_bfloat16* xc, int lane, float* acc) {
const int g = lane >> 2, q = lane & 3;
const int* cb = reinterpret_cast<const int*>(stage + 8 * 1536);
const uint32_t h0 = static_cast<uint32_t>(cb[0]), h1 = static_cast<uint32_t>(cb[1]);
if ((h0 >> (8 + w)) & 1) {
const int e_lo = 1 + ((h1 >> (4 * w)) & 15);
const int e_hi = 1 + (w == 7 ? (h0 & 0xFF) : ((h1 >> (4 * w + 4)) & 15));
for (int e = e_lo; e < e_hi; e++) {
const int p = cb[2 * e];
const int row = (p >> 6) & 15, col = p & 63;
if (q == 0 && (row & 7) == g) {
const float dv = __int_as_float(cb[2 * e + 1]) * __bfloat162float(xc[col]);
if (row >= 8) acc[2] += dv;
else acc[0] += dv;
}
}
}
}
}

constexpr int P_NE = 32, P_DONE = 4 * P_NE + 8, P_MAXG = 256, P_TICKET = P_DONE + P_MAXG, P_KSF = P_DONE + P_MAXG + 1,
P_RDY = P_DONE + P_MAXG + 2, P_ORD = P_DONE + P_MAXG + 8;
struct RouteArgs {
int* ids;
float* wts;
int* plan;
int* route_token;
float* route_w;
int* token_route;
float* ss;
unsigned long long* ll;
uint32_t tag;
unsigned long long* upl;
};
__device__ __noinline__ void route_and_plan(const RouteArgs A, const float* lg, float* key, float* sc,
const float* bias, int ls, float mult, float eps, int tid) {
#define RPC(k) do {} while (0)
RPC(0);
__shared__ int s_pick[8];
__shared__ float s_psc[8];
if (tid < 256) {
const float v = 1.f / (1.f + expf(-lg[tid] * mult));
sc[tid] = v;
key[tid] = v + bias[tid];
}
bar_c();
RPC(1);
__shared__ __align__(16) float c_key[64];
__shared__ __align__(16) int c_idx[64];
if (tid < 256) {
const int lane = tid & 31, w = tid >> 5;
const float k = key[tid];
const float4* wk = reinterpret_cast<const float4*>(key + w * 32);
int r = 0;
#pragma unroll
for (int j = 0; j < 8; j++) {
const float4 o = wk[j];
r += ((o.x > k) | ((o.x == k) & (4 * j < lane))) + ((o.y > k) | ((o.y == k) & (4 * j + 1 < lane))) +
((o.z > k) | ((o.z == k) & (4 * j + 2 < lane))) + ((o.w > k) | ((o.w == k) & (4 * j + 3 < lane)));
}
if (r < 8) {
c_key[w * 8 + r] = k;
c_idx[w * 8 + r] = tid;
}
}
bar_c();
if (tid < 64) {
const float k = c_key[tid];
const int i = c_idx[tid];
int r = 0;
#pragma unroll
for (int j = 0; j < 16; j++) {
const float4 o = reinterpret_cast<const float4*>(c_key)[j];
const int4 oi = reinterpret_cast<const int4*>(c_idx)[j];
r += ((o.x > k) | ((o.x == k) & (oi.x < i))) + ((o.y > k) | ((o.y == k) & (oi.y < i))) +
((o.z > k) | ((o.z == k) & (oi.z < i))) + ((o.w > k) | ((o.w == k) & (oi.w < i)));
}
if (r < 8) {
s_pick[r] = i;
s_psc[r] = sc[i];
}
}
bar_c();
RPC(2);
if (tid < 32 && A.plan != nullptr) {
const int lane = tid;
const int pick = lane < 8 ? s_pick[lane] : 0;
const float psc = lane < 8 ? s_psc[lane] : 0.f;
float sum = psc;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
const float wv = psc / (sum + eps);
const int le = lane < 8 ? ((pick - ls) & 255) : 255;
unsigned has = 0u;
#pragma unroll
for (int k = 0; k < 8; k++) {
const int lk = __shfl_sync(0xffffffffu, le, k);
if (lk < P_NE) has |= 1u << lk;
}
const int cnt = (has >> lane) & 1;
const unsigned lt = (1u << lane) - 1u;
const int nloc = __popc(has);
const int pos = cnt ? __popc(has & lt) : nloc + __popc(~has & lt);
if (A.upl) ll_put(A.upl + lane, (uint32_t)pos | (uint32_t)cnt << 8 | (uint32_t)__popc(has & lt) << 16, A.tag);
int* plan = A.plan;
plan[P_ORD + pos] = lane;
const int i0 = __popc(has & (lt | (1u << lane)));
const int gpos = pos < nloc ? 1 : 0;
(void)gpos;
const int g_at = lane < nloc ? 1 : 0;
const int i1 = 256 * min(lane + 1, nloc), i2 = 128 * min(lane + 1, nloc);
plan[lane] = cnt;
plan[P_NE + lane] = i0 - cnt;
plan[2 * P_NE + 1 + lane] = i1 - g_at * 256;
plan[3 * P_NE + 2 + lane] = i2 - g_at * 128;
if (lane == 31) {
plan[2 * P_NE] = i0;
plan[3 * P_NE + 1] = i1;
plan[4 * P_NE + 2] = i2;
plan[P_TICKET] = 0;
}
if (lane < 4) plan[4 * P_NE + 3 + lane] = 0;
if (lane == 0) plan[P_KSF] = 0;
const int off = __shfl_sync(0xffffffffu, i0 - cnt, le & 31);
if (A.ll) {
unsigned m = has;
for (int i = 0; i < (lane & 7); i++) m &= m - 1u;
const int ek = m ? __ffs(m) - 1 : 0;
float wk = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) {
const int lj = __shfl_sync(0xffffffffu, le, j);
const float wj = __shfl_sync(0xffffffffu, wv, j);
if (m && lj == ek) wk = wj;
}
if (lane == 0) ll_put(A.ll + LL_PLAN, (uint32_t)nloc, A.tag);
if (lane < 8) {
ll_put(A.ll + LL_PLAN + 1 + lane, (uint32_t)ek, A.tag);
ll_put(A.ll + LL_PLAN + 9 + lane, __float_as_uint(wk), A.tag);
}
}
if (lane < 8) {
A.ids[lane] = pick;
A.wts[lane] = wv;
int r = -1;
if (le < P_NE) {
r = off;
A.route_token[r] = 0;
A.route_w[r] = wv;
A.ss[r] = 0.f;
}
A.token_route[lane] = r;
}
__syncwarp();
RPC(3);
if (lane == 0 && !A.upl) {
__threadfence();
RPC(4);
asm volatile("st.release.gpu.global.b32 [%0], 1;" :: "l"(plan + P_RDY) : "memory");
RPC(5);
}
}
}

struct FmtbOut {
float* out;
unsigned long long* ll;
float scale;
uint32_t tag;
int kind, o0, rank, GS;
};
__device__ __noinline__ void cl_pass(uint32_t bblk, uint32_t bstart, uint32_t par, const int* hd, int k,
const int2* ent, int t_first, const __nv_bfloat16* xact, float* dst, int lane,
bool arrive) {
mbar_wait(bblk, par);
mbar_wait(bstart, par);
const int n = hd[k], m = hd[4 + k];
const int2* ce = ent + hd[8 + k];
const int2* cg = reinterpret_cast<const int2* const*>(hd + 16)[k];
for (int i = lane; i < n; i += 32) {
const int2 e = i < m ? ce[i] : __ldg(cg + i);
atomicAdd(dst + ((e.x >> 17) - t_first) * (NR * 16) + ((e.x >> 13) & 15),
__int_as_float(e.y) * __bfloat162float(xact[e.x & 8191]));
}
__syncwarp();
if (arrive) bar_ch_arrive();
}
__device__ __noinline__ void fmtb_phase(int s_lo, int s_hi, int gsh, const __nv_bfloat16* xact, int nring,
uint32_t full0, uint32_t empty0, float (*s_red)[NR][16], const FmtbOut o) {
extern __shared__ __align__(128) unsigned char smem[];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int wg = warp >> 3, wl = warp & 7, kind = o.kind;
PKS(8 * kind);
const int t_first = s_lo >> gsh, nt = ((s_hi - 1) >> gsh) - t_first + 1;
for (int i = tid; i < nt * 16 * NR; i += NC * 32) (&s_red[0][0][0])[i] = 0.f;
bar_c();
if (PK_CL && tid == 0) mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(smem + CL_OFF)) + 8 + 8 * kind);
const int s_first = s_lo + ((wg - nring) & 1);
int n = nring + (s_first - s_lo);
int rs = n % NSLOT, rp = (n / NSLOT) & 1;
int s = s_first;
if (PK_FRC & 2 ? __builtin_expect(gsh == 1, 0) : gsh == 1) {
const __nv_bfloat16* xa = xact + ((s_first & 1) * 8 + wl) * 64;
for (; s + 2 < s_hi; s += 4) {
int rb = rs + 2, pb = rp;
if (rb >= NSLOT) { rb -= NSLOT; pb ^= 1; }
float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f}, b0[4] = {0.f, 0.f, 0.f, 0.f},
b1[4] = {0.f, 0.f, 0.f, 0.f};
mbar_wait(full0 + 8 * rs, rp);
mbar_wait(full0 + 8 * rb, pb);
fmtb_main(smem + rs * STG, wl, xa, lane, a0, a1);
fmtb_main(smem + rb * STG, wl, xa, lane, b0, b1);
__syncwarp();
if (lane == 0) {
mbar_arrive(empty0 + 8 * rs);
mbar_arrive(empty0 + 8 * rb);
}
if (q == 0) {
const int t = (s >> 1) - t_first;
s_red[t][warp][g] = a0[0] + a1[0];
s_red[t][warp][g + 8] = a0[2] + a1[2];
s_red[t + 1][warp][g] = b0[0] + b1[0];
s_red[t + 1][warp][g + 8] = b0[2] + b1[2];
}
rs = rb + 2;
rp = pb;
if (rs >= NSLOT) { rs -= NSLOT; rp ^= 1; }
}
}
while (s < s_hi) {
const int tile = s >> gsh, s_end = min(s_hi, (tile + 1) << gsh);
float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
for (; s < s_end; s += 2) {
const __nv_bfloat16* xa = xact + ((s & ((1 << gsh) - 1)) * 8 + wl) * 64;
const unsigned char* st = smem + rs * STG;
mbar_wait(full0 + 8 * rs, rp);
fmtb_main(st, wl, xa, lane, a0, a1);
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * rs);
rs += 2;
if (rs >= NSLOT) {
rs -= NSLOT;
rp ^= 1;
}
}
if (q == 0) {
s_red[tile - t_first][warp][g] = a0[0] + a1[0];
s_red[tile - t_first][warp][g + 8] = a0[2] + a1[2];
}
}
PKS(8 * kind + 3);
bar_ch();
PKS(8 * kind + 4);
float pss = 0.f;
for (int i = tid; i < nt * 16; i += NC * 32) {
float v = 0.f;
#pragma unroll
for (int w = 0; w < NR; w++) v += s_red[i >> 4][w][i & 15];
const int tile = t_first + (i >> 4), row = i & 15;
if (kind == 2) {
o.out[(tile - o.o0) * 16 + row] = bfr(v * o.scale);
} else if (kind == 3) {
const float pv_ = v * o.scale;
o.out[tile * 16 + row] = pv_;
} else {
const int S = kind ? NGATE : NQKV;
const int part = o.rank - sh_owner(S, (tile - (kind ? 80 : 0)) * 16, o.GS);
ll_put(o.ll + LL_QKV + (tile * 4 + part) * 16 + row, __float_as_uint(v * o.scale), o.tag);
}
}
if (PK2 && kind == 3 && warp == 0) {
#pragma unroll
for (int k = 16; k > 0; k >>= 1) pss += __shfl_xor_sync(0xffffffffu, pss, k);
if (lane == 0) ll_put(o.ll + LL_PSS + blockIdx.x, __float_as_uint(pss), o.tag);
}
bar_c();
PKS(8 * kind + 5);
}

__global__ void __launch_bounds__(NTHR, 1) pk_kernel(const PkArgs A) {
extern __shared__ __align__(128) unsigned char smem[];
__shared__ __align__(8) unsigned long long s_full[NSLOT], s_empty[NSLOT], s_xbar, s_hbar;
__shared__ float s_red[4][NR][16];
__shared__ __align__(16) __nv_bfloat16 s_z[1024];
__shared__ float s_qkv[640];
__shared__ __align__(16) uint8_t s_q8[8 * 64];
__shared__ __align__(16) uint8_t s_knew[64], s_vnew[64];
__shared__ float s_a[64], s_h[64], s_s1[64];
__shared__ __align__(16) __nv_bfloat16 s_hb[64];
__shared__ __align__(16) float s_lg[4][256];
__shared__ float s_sum[NC][4];
__shared__ float s_tot[4];
__shared__ float s_ss[2];
__shared__ float s_par[8];
__shared__ long long s_loc, s_pos64;
__shared__ int s_seq;
__shared__ float s_invf[32];
__shared__ float s_ra1[64], s_rb1[64], s_rw1[64], s_rs[64];
__shared__ int s_pt[KMAX];
#if PK_FULL
__shared__ uint32_t s_fpf[NC];
#endif
#if PK_FULL && (PKF_KVW || PKF_KVH)
__shared__ __align__(8) unsigned long long s_kvf[2], s_kve[2];
#endif
__shared__ volatile int s_hold;
__shared__ __align__(8) unsigned long long s_p1bar;
__shared__ __align__(8) unsigned long long s_p0dr;
__shared__ int s_last, s_ls;
__shared__ float s_bias[256];
const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
__nv_bfloat16* s_x = reinterpret_cast<__nv_bfloat16*>(smem + SX_OFF);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int wg = warp >> 3, wl = warp & 7, gt = tid & 255;
const int G = gridDim.x, c = blockIdx.x;
PKT(0);
const uint32_t tag = (uint32_t)__ldcg(A.ctl) + 1u;
const RouteArgs rargs = {A.ids, A.wts, A.plan, A.route_token, A.route_w, A.token_route, A.ss, PK2 ? A.ll : nullptr, tag, A.upl};
unsigned long long* ll = A.ll;
int att = -1;
#define PK_SLIM 1
#if PK_SLIM && !PK_FULL
const int ia = (int)((unsigned)(NATT * c + G - 1) / (unsigned)G);
if (ia < NATT && ia * G < NATT * (c + 1)) att = ia;
#else
for (int i = 0; i < NATT; i++)
if (att_cta(i, G) == c) att = i;
#endif
const int NS = NSLOT;
const uint32_t full0 = static_cast<uint32_t>(__cvta_generic_to_shared(s_full));
const uint32_t empty0 = static_cast<uint32_t>(__cvta_generic_to_shared(s_empty));
const uint32_t xbar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_xbar));
const uint32_t hbar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_hbar));
#define PK_EARLY 4
if (warp == NC && lane == 0) {
mbar_init(xbar, 1);
for (int k = 0; k < PK_EARLY; k++) mbar_init(full0 + 8 * k, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xbar), "r"(H * 2) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(sb + SX_OFF), "l"(A.x), "r"(H * 2), "r"(xbar) : "memory");
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
const int q0e = sh_lo(NQKV, c, G);
for (int k = 0; k < PK_EARLY; k++) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full0 + 8 * k), "r"(STG) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(sb + k * STG), "l"(A.Lqkv + (size_t)(q0e + k) * STG), "r"(STG), "r"(full0 + 8 * k), "l"(pol)
: "memory");
}
}
if (tid == 0) {
s_hold = 0;
mbar_init(hbar, 1);
mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&s_p1bar)), 1);
mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&s_p0dr)), 1);
{
const uint32_t clb = static_cast<uint32_t>(__cvta_generic_to_shared(smem + CL_OFF));
for (int k = 0; k < 6; k++) mbar_init(clb + 8 * k, 1);
}
for (int i = 0; i < NSLOT; i++) {
if (i >= PK_EARLY) mbar_init(full0 + 8 * i, 1);
mbar_init(empty0 + 8 * i, 8);
}
#if PK_FULL && (PKF_KVW || PKF_KVH)
for (int b = 0; b < 2; b++) {
mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&s_kvf[b])), 64);
mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&s_kve[b])), NC);
}
#endif
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("griddepcontrol.launch_dependents;");
__syncthreads();
const int q0 = sh_lo(NQKV, c, G), q1 = sh_lo(NQKV, c + 1, G);
#if PK_SLIM && !PK_FULL
const int nb = min(ia, NATT);
#else
int nb = 0;
for (int i = 0; i < NATT; i++) nb += att_cta(i, G) < c;
#endif
const int GG = PK_FULL ? G : G - NATT, grank = PK_FULL ? c : att >= 0 ? -1 : c - nb;
const int g0 = att >= 0 && !PK_FULL ? 0 : sh_lo(NGATE, grank, GG), g1 = att >= 0 && !PK_FULL ? 0 : sh_lo(NGATE, grank + 1, GG);
const bool has_o = c < NOG;
const int o0 = has_o ? 4 * c : 0, o1 = has_o ? 4 * c + 4 : 0;
const int npool = has_o ? 32 : 0;
const int nst = (q1 - q0) + (g1 - g0) + 2 * (o1 - o0) + PK_NRT(o0, o1) + npool;

if (warp == NC + 1) {
const uint32_t clb = static_cast<uint32_t>(__cvta_generic_to_shared(smem + CL_OFF));
if (lane == 0) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(clb), "r"(CL_BLK) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(clb + 128), "l"(A.cblk + (size_t)c * CL_BLK), "r"(CL_BLK), "r"(clb) : "memory");
}
unsigned char* cl = smem + CL_OFF;
float* cdst = &s_red[0][NC][0];
if (lane == 0) {
reinterpret_cast<int2*>(cl + 48)[0] = make_int2(0, 0);
int* dh = reinterpret_cast<int*>(cl + 56);
dh[0] = 1;
dh[4] = 1;
dh[8] = 0;
}
__syncwarp();
cl_pass(clb + 40, clb + 40, 1, reinterpret_cast<const int*>(cl + 56), 0, reinterpret_cast<const int2*>(cl + 48),
0, reinterpret_cast<const __nv_bfloat16*>(cl + 48), cdst, lane, false);
auto corr = [&](int k, int s_lo, int s_hi, int gsh, const __nv_bfloat16* xact) {
if (s_lo < s_hi)
cl_pass(clb, clb + 8 + 8 * k, 0, reinterpret_cast<const int*>(cl + 128), k,
reinterpret_cast<const int2*>(cl + 256), s_lo >> gsh, xact, cdst, lane, true);
};
if (lane == 0 && !has_o && c != G - R_CTA)
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(A.ctl + 2) : "memory");
corr(0, q0, q1, 4, s_x);
corr(1, NQKV + g0, NQKV + g1, 4, s_x);
corr(2, 2 * o0, 2 * o1, 1, s_z);
if (lane == 0 && has_o) {
mbar_wait(hbar, 0);
asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 1024;"
:: "l"(A.logits + (size_t)(c % PK_DMX_LGC) * 256), "r"((uint32_t)__cvta_generic_to_shared(&s_lg[0][0])) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
asm volatile("fence.proxy.async.global;" ::: "memory");
__threadfence();
atomicAdd(A.ctl + 2, 1);
}
__syncwarp();
corr(3, 32 * c, has_o ? 32 * c + 32 : 32 * c, 4, s_x);
PKX();
return;
}
if (warp == NC || (PK_NP > 1 && warp == NC + 2)) {
const int pp = warp == NC ? 0 : 1;
{
{
static_assert(!PK2 && PK_NP == 2 && PK_NP_FROM >= 0 && PK_EARLY > 0, "PK_LEAN2 needs pk's default layout");
const int e_q = q1 - q0, e_g = e_q + (g1 - g0), e_o = e_g + 2 * (o1 - o0), nrt = PK_NRT(o0, o1), e_p = e_o + nrt;
const int s2 = npool > PK_NP_FROM ? e_p + PK_NP_FROM : nst;
const uint32_t p1bar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_p1bar));
const uint32_t p0dr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_p0dr));
bool dr = false;
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
int n, psl, pph, dsl, dph, nl, infl;
if (pp == 0) {
n = PK_EARLY; psl = PK_EARLY; pph = 0; dsl = 0; dph = 0; nl = 0; infl = PK_EARLY;
} else {
n = s2 + 1; psl = n % NS; pph = (n / NS) & 1; dsl = psl; dph = pph; nl = n; infl = 0;
#if PK_FULL && (PKF_KVW || PKF_KVH)
{
const int sq = __ldg(A.seq_lens), per = (sq + G) / G, k0 = c * per, nk = max(0, min(per, sq + 1 - k0));
const int nch = (nk + FCH - 1) / FCH, pmask = (1 << A.pshift) - 1, sg = lane & 7;
const uint32_t kvf = static_cast<uint32_t>(__cvta_generic_to_shared(s_kvf));
const uint32_t kve = static_cast<uint32_t>(__cvta_generic_to_shared(s_kve));
int pe[4];
auto ld_pe = [&](int ch) {
#pragma unroll
for (int m = 0; m < 4; m++) {
const int i = ch * FCH + 32 * m + lane;
pe[m] = i < nk ? __ldg(A.page_table + ((k0 + i) >> A.pshift)) : 0;
}
};
if (nch > 0) ld_pe(0);
#pragma unroll 1
for (int ch = 0; ch < (PKF_KVH ? min(nch, 2) : nch); ch++) {
if (ch >= 2) mbar_wait(kve + 8 * (ch & 1), ((ch - 2) >> 1) & 1);
const uint32_t kd = sb + AUX_OFF + (ch & 1) * FBUF, vd = kd + FCH * 128;
#pragma unroll
for (int m = 0; m < 4; m++) {
const int pm = pe[m];
#pragma unroll 2
for (int jj = 0; jj < 8; jj++) {
const int kk = 32 * m + 4 * jj + (lane >> 3), i = ch * FCH + kk;
const int e = __shfl_sync(0xffffffffu, pm, kk & 31);
const uint32_t so = kk * 128 + 16 * (sg ^ (kk & 7));
if (i < nk && k0 + i < sq) {
const size_t prow = ((size_t)e << A.pshift) + ((k0 + i) & pmask);
cp16(kd + so, A.kc + prow * 128 + 16 * sg);
cp16(vd + so, A.vc + prow * 128 + 16 * sg);
} else if (i >= nk) {
asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(kd + so), "r"(0) : "memory");
asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(vd + so), "r"(0) : "memory");
}
}
}
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(kvf + 8 * (ch & 1)) : "memory");
mbar_arrive(kvf + 8 * (ch & 1));
if (ch + 1 < nch) ld_pe(ch + 1);
}
}
#endif
if (n < nst) mbar_wait(p1bar, 0);
}
const int nr1 = max(0, nrt - 1), rlast = (16 * (o1 - o0) - 12 * nr1) * 1024;
uint32_t xin = pp;
int seg = pp == 0 ? 0 : 6;
#pragma unroll 1
for (; seg < 7; seg++) {
const unsigned char* src;
int end, st = 1, cap = A.D;
uint32_t bytes = STG;
if (seg == 0) {
end = e_q; src = A.Lqkv + (size_t)(q0 + n) * STG; cap = 2;
} else if (seg == 1) {
end = e_g; src = A.Lqkv + (size_t)(NQKV + g0 + (n - e_q)) * STG;
} else if (seg == 2) {
end = e_o; src = A.Lo + (size_t)(2 * o0 + (n - e_g)) * STG;
} else if (seg <= 4) {
static_assert(PK_RPK, "PK_LEAN2 issues PK_RPK's router stages");
end = seg == 3 ? e_o + nr1 : e_p; bytes = seg == 3 ? 12 * 1024 : rlast;
src = reinterpret_cast<const unsigned char*>(A.Lr) + (size_t)(16 * o0 + 12 * (n - e_o)) * 1024;
} else {
if (seg == 6 && pp == 0 && n < nst)
asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
:: "r"(p1bar) : "memory");
end = seg == 5 ? s2 : nst; st = seg == 5 ? 1 : 2; cap = seg == 5 ? A.Dp0 : max(1, pp == 0 ? (A.Dp + 1) / 2 : A.Dp / 2);
src = A.Lp + (size_t)(32 * c + (n - e_p)) * STG;
}
const int sstride = seg == 3 ? 12 * 1024 : st * STG;
#pragma unroll 1
for (; n < end; n += st, src += sstride) {
if (!xin) {
asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(xin) : "r"(xbar) : "memory");
if (xin) cap = A.Dq;
}
if (seg == 6 && !dr) {
if (pp == 1) {
if (n >= s2 + NS - A.Dp0) {
mbar_wait(p0dr, 0);
dr = true;
}
} else {
uint32_t ok = 1;
#pragma unroll 1
while (nl < s2 && ok) {
asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(full0 + 8 * dsl), "r"(dph) : "memory");
ok = __shfl_sync(0xffffffffu, ok, 0);
if (ok) {
if (++dsl >= NS) { dsl -= NS; dph ^= 1; }
nl++;
infl--;
}
}
if (nl >= s2) {
asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
:: "r"(p0dr) : "memory");
dr = true;
}
}
}
constexpr bool fen = true;
if (n >= NS) mbar_wait(empty0 + 8 * psl, pph ^ 1);
#pragma unroll 1
while (infl >= cap) {
mbar_wait(full0 + 8 * dsl, dph);
const int d = nl >= s2 ? 2 : 1;
if ((dsl += d) >= NS) { dsl -= NS; dph ^= 1; }
nl += d;
infl--;
}
infl++;
if (PK_PXF && fen) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n"
"@P mbarrier.arrive.expect_tx.shared::cta.b64 _, [%3], %2;\n"
"@P cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n}\n"
:: "r"(sb + psl * STG), "l"(src), "r"(bytes), "r"(full0 + 8 * psl), "l"(pol) : "memory");
if ((psl += st) >= NS) { psl -= NS; pph ^= 1; }
}
xin = 1;
}
if (pp == 0 && !dr && s2 + 1 < nst) {
#pragma unroll 1
while (nl < s2) {
mbar_wait(full0 + 8 * dsl, dph);
if (++dsl >= NS) { dsl -= NS; dph ^= 1; }
nl++;
infl--;
}
asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
:: "r"(p0dr) : "memory");
}
}
}
#define PK_MPF 0
PKX();
return;
}

{
auto cpa4 = [&](void* dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src));
};
auto cpa8 = [&](void* dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src));
};
if (tid == 0) cpa8(&s_pos64, A.pos);
if (tid == 1) cpa8(&s_loc, A.cache_loc);
if (tid == 2) cpa4(&s_par[1], A.k_scale);
if (tid == 3) cpa4(&s_par[2], A.v_scale);
if (tid >= 32 && tid < 64) cpa4(&s_invf[tid - 32], A.inv_freq + tid - 32);
if (tid >= 256) cpa4(&s_bias[tid - 256], A.bias + tid - 256);
if (tid == 4) cpa4(&s_ls, A.local_start);
const int nr_ = 16 * (o1 - o0), r_ = tid & 63;
if (r_ < nr_ && tid >= 64 && tid < 320) {
const int which = (tid - 64) >> 6;
float* dst = which == 0 ? s_ra1 : which == 1 ? s_rb1 : which == 2 ? s_rw1 : s_rs;
const float* src = which == 0 ? A.a1 : which == 1 ? A.b1 : which == 2 ? A.w1p : A.s;
cpa4(dst + r_, src + 16 * o0 + r_);
}
asm volatile("cp.async.commit_group;");
}
const int seq = __ldg(A.seq_lens);
#if PK_FULL
int k0, nk;
int* const s_ptF = reinterpret_cast<int*>(smem + AUX_OFF + F_PT);
uint8_t* const s_q8F = smem + AUX_OFF + F_Q8;
uint8_t* const s_knF = smem + AUX_OFF + F_KN;
uint8_t* const s_vnF = smem + AUX_OFF + F_VN;
{
const int n = seq + 1, per = (n + G - 1) / G;
k0 = c * per;
nk = max(0, min(per, n - k0));
for (int i = tid; i < (PKF_KVW ? 0 : min(nk, PTCAP)); i += NC * 32)
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(s_ptF + i))),
"l"(A.page_table + ((k0 + i) >> A.pshift)));
asm volatile("cp.async.commit_group;");
}
auto f_row = [&](int i) {
const int pe = i < PTCAP ? s_ptF[i] : __ldg(A.page_table + ((k0 + i) >> A.pshift));
return ((size_t)pe << A.pshift) + ((k0 + i) & ((1 << A.pshift) - 1));
};
auto f_issue = [&](int ch) {
if (ch * FCH < nk) {
const int pt = (warp >> 3) * 32 + lane, sg = pt & 7;
#pragma unroll
for (int j = 0; j < 2; j++) {
const int kk = 16 * (warp & 7) + 8 * j + (pt >> 3), i = ch * FCH + kk;
unsigned char* kb = smem + AUX_OFF + (ch & 1) * FBUF + kk * 128;
unsigned char* vb = kb + FCH * 128;
if (i < nk && k0 + i < seq) {
const size_t prow = f_row(i);
const uint32_t kd = static_cast<uint32_t>(__cvta_generic_to_shared(kb)), vd = kd + FCH * 128;
cp16(kd + 16 * (sg ^ (kk & 7)), A.kc + prow * 128 + 16 * sg);
cp16(vd + 16 * (sg ^ (kk & 7)), A.vc + prow * 128 + 16 * sg);
} else if (i >= nk) {
reinterpret_cast<uint4*>(kb)[sg] = make_uint4(0, 0, 0, 0);
reinterpret_cast<uint4*>(vb)[sg] = make_uint4(0, 0, 0, 0);
}
}
}
asm volatile("cp.async.commit_group;");
};
#else
const int kh = att >= 0 ? att / 8 : 0, aj = att >= 0 ? att % 8 : 0;
int k0 = 0, nk = 0;
unsigned char* Ks = smem + AUX_OFF;
unsigned char* Vs = Ks + KMAX * KROW;
if (att >= 0) {
const int lo = A.window ? max(0, seq - A.window + 1) : 0;
const int n = seq + 1 - lo, per = (n + 7) / 8;
k0 = lo + aj * per;
nk = max(0, min(per, seq + 1 - k0));
if (tid < nk && k0 + tid < seq)
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(s_pt + tid))),
"l"(A.page_table + ((k0 + tid) >> A.pshift)));
asm volatile("cp.async.commit_group;");
if (tid >= nk && tid < KMAX) {
#pragma unroll
for (int sgm = 0; sgm < 4; sgm++) {
reinterpret_cast<uint4*>(Ks + tid * KROW)[sgm] = make_uint4(0, 0, 0, 0);
reinterpret_cast<uint4*>(Vs + tid * KROW)[sgm] = make_uint4(0, 0, 0, 0);
}
}
}
#endif

int nring = 0;
auto run_fmtb = [&](int s_lo, int s_hi, int gsh, const __nv_bfloat16* xact, int kind) {
if (s_lo >= s_hi) return;
const FmtbOut o = {kind == 2 ? s_a : A.p_out, ll, kind == 2 ? A.o_scale : kind == 3 ? A.p_scale : A.qkv_scale, tag,
kind, o0, kind ? grank : c, kind ? GG : G};
fmtb_phase(s_lo, s_hi, gsh, xact, nring, full0, empty0, s_red, o);
nring += s_hi - s_lo;
};
auto row_idx = [&](int row, int S, int tb, int GS, int* idx) {
const int tile = row >> 4, r = row & 15;
const int s_first = (tile - tb) * 16;
const int cf = sh_owner(S, s_first, GS), cl = sh_owner(S, s_first + 15, GS);
#pragma unroll
for (int p = 0; p < 4; p++) idx[p] = cf + p <= cl ? LL_QKV + (tile * 4 + p) * 16 + r : -1;
};

#if PK_DMX_KVE && !PK_FULL
if (att >= 0) {
asm volatile("cp.async.wait_group 0;" ::: "memory");
if (tid < nk && k0 + tid < seq) {
const int pmask = (1 << A.pshift) - 1;
const int prow = (s_pt[tid] << A.pshift) + ((k0 + tid) & pmask);
const uint8_t* ksrc = A.kc + (size_t)prow * 128 + kh * 64;
const uint8_t* vsrc = A.vc + (size_t)prow * 128 + kh * 64;
const uint32_t kd = static_cast<uint32_t>(__cvta_generic_to_shared(Ks + tid * KROW));
const uint32_t vd = static_cast<uint32_t>(__cvta_generic_to_shared(Vs + tid * KROW));
#pragma unroll
for (int sgm = 0; sgm < 4; sgm++) {
cp16(kd + 16 * sgm, ksrc + 16 * sgm);
cp16(vd + 16 * sgm, vsrc + 16 * sgm);
}
}
asm volatile("cp.async.commit_group;");
}
#endif
mbar_wait(xbar, 0);
PKT(1);
run_fmtb(q0, q1, 4, s_x, 0);
PKT(2);
asm volatile("cp.async.wait_group 0;" ::: "memory");
bar_c();

#if PK_FULL
{
#define FCK(k, dep) do {} while (0)
const bool has_new = seq >= k0 && seq < k0 + nk;
#pragma unroll 1
for (int hr = warp; hr < (has_new ? 20 : 16); hr += NC) {
const float pos = (float)s_pos64;
int idx[4];
row_idx(hr * 64 + 2 * lane, NQKV, 0, G, idx);
uint32_t d[8];
#pragma unroll
for (int i = 0; i < 8; i++) d[i] = 0;
ll_get2<4>(ll, idx, d, tag);
if (hr < NC) PKT(3);
const float x0 = bfr(__uint_as_float(d[0]) + __uint_as_float(d[2]) + __uint_as_float(d[4]) + __uint_as_float(d[6]));
const float x1 = bfr(__uint_as_float(d[1]) + __uint_as_float(d[3]) + __uint_as_float(d[5]) + __uint_as_float(d[7]));
float y0 = x0, y1 = x1;
if (hr < 18) {
float ss = x0 * x0 + x1 * x1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float rr = rsqrtf(ss / HD + 1e-5f);
y0 = x0 * rr;
y1 = x1 * rr;
if (A.rope) {
float sn, cs;
sincosf(pos * s_invf[lane], &sn, &cs);
const float u0 = y0 * cs - y1 * sn, u1 = y0 * sn + y1 * cs;
y0 = u0;
y1 = u1;
}
}
if (hr < 16) {
reinterpret_cast<uint16_t*>(s_q8F + hr * 64)[lane] = (uint16_t)to_e4m3(y0) | ((uint16_t)to_e4m3(y1) << 8);
} else {
const float sc = 1.f / s_par[hr < 18 ? 1 : 2];
reinterpret_cast<uint16_t*>(hr < 18 ? s_knF + 64 * (hr - 16) : s_vnF + 64 * (hr - 18))[lane] =
(uint16_t)to_e4m3(y0 * sc) | ((uint16_t)to_e4m3(y1 * sc) << 8);
}
}
bar_c();
PKT(16);
const int kh = warp >> 3, tw = warp & 7;
uint32_t qb[2][2];
{
const uint8_t* qrow = s_q8F + (8 * kh + g) * 64;
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
qb[kk][0] = *reinterpret_cast<const uint32_t*>(qrow + kk * 32 + 4 * q);
qb[kk][1] = *reinterpret_cast<const uint32_t*>(qrow + kk * 32 + 16 + 4 * q);
}
}
float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
float oacc[4][4];
#pragma unroll
for (int d = 0; d < 4; d++)
#pragma unroll
for (int i = 0; i < 4; i++) oacc[d][i] = 0.f;
const int nch = (nk + FCH - 1) / FCH;
#pragma unroll 1
for (int ch = 0; ch < nch; ch++) {
if (ch < 2) {
mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&s_kvf[ch])), 0);
} else
{
asm volatile("cp.async.wait_group 1;" ::: "memory");
asm volatile("bar.sync %0, 64;" :: "r"(4 + tw) : "memory");
}
FCK(0, 0.f);
unsigned char* Kb = smem + AUX_OFF + (ch & 1) * FBUF;
unsigned char* Vb = Kb + FCH * 128;
if (has_new && seq - k0 >= ch * FCH && seq - k0 < ch * FCH + FCH) {
const int kk = seq - k0 - ch * FCH;
if (tw == kk >> 4) {
if (kh == 0 && lane < 16)
reinterpret_cast<uint4*>((lane < 8 ? Kb : Vb) + kk * 128)[(lane & 7) ^ (kk & 7)] =
reinterpret_cast<const uint4*>(lane < 8 ? s_knF : s_vnF)[lane & 7];
asm volatile("bar.sync %0, 64;" :: "r"(4 + tw) : "memory");
}
}
const int base = ch * FCH + tw * 16;
if (base < nk) {
const unsigned char* kra = Kb + (tw * 16 + g) * 128;
const unsigned char* krb = kra + 8 * 128;
float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
const int s0 = (kh * 4 + kk * 2) ^ g, s1 = (kh * 4 + kk * 2 + 1) ^ g;
uint32_t a[4];
a[0] = *reinterpret_cast<const uint32_t*>(kra + 16 * s0 + 4 * q);
a[1] = *reinterpret_cast<const uint32_t*>(krb + 16 * s0 + 4 * q);
a[2] = *reinterpret_cast<const uint32_t*>(kra + 16 * s1 + 4 * q);
a[3] = *reinterpret_cast<const uint32_t*>(krb + 16 * s1 + 4 * q);
mma_fp8(sc, a, qb[kk][0], qb[kk][1]);
}
#pragma unroll
for (int i = 0; i < 4; i++) sc[i] *= A.scale_log2;
FCK(1, sc[3]);
if (base + g >= nk) { sc[0] = -INFINITY; sc[1] = -INFINITY; }
if (base + g + 8 >= nk) { sc[2] = -INFINITY; sc[3] = -INFINITY; }
float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
}
const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
const float a0 = ex2f(m0 - mn0), a1 = ex2f(m1 - mn1);
FCK(2, a1);
m0 = mn0;
m1 = mn1;
const float p0 = ex2f(sc[0] - m0), p1 = ex2f(sc[1] - m1), p2 = ex2f(sc[2] - m0), p3 = ex2f(sc[3] - m1);
l0 = l0 * a0 + p0 + p2;
l1 = l1 * a1 + p1 + p3;
#pragma unroll
for (int d = 0; d < 4; d++) {
oacc[d][0] *= a0;
oacc[d][2] *= a0;
oacc[d][1] *= a1;
oacc[d][3] *= a1;
}
FCK(3, l1 + p3);
const uint32_t pb0 = movtrans(pack_h2(p0, p1)), pb1 = movtrans(pack_h2(p2, p3));
#pragma unroll
for (int d2 = 0; d2 < 2; d2++) {
const int mi = lane >> 3, r = lane & 7;
const int key = tw * 16 + (mi & 1) * 8 + r;
uint32_t vr[4];
ldsm_x4_t2(vr, static_cast<uint32_t>(__cvta_generic_to_shared(Vb)) + key * 128 + ((kh * 4 + 2 * d2 + (mi >> 1)) ^ r) * 16);
#pragma unroll
for (int dd = 0; dd < 2; dd++) {
const uint32_t r0 = vr[2 * dd], r1 = vr[2 * dd + 1];
uint32_t va[4];
const uint32_t sel[2] = {0x3320u, 0x3331u};
#pragma unroll
for (int i = 0; i < 4; i++) {
const uint32_t pr = __byte_perm(i < 2 ? r0 : r1, 0u, sel[i & 1]) & 0xFFFFu;
__half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pr, __NV_E4M3);
va[i] = *reinterpret_cast<uint32_t*>(&h2);
}
mma_f16(oacc[2 * d2 + dd], va, pb0, pb1);
}
}
FCK(4, oacc[3][3]);
}
asm volatile("bar.sync %0, 64;" :: "r"(4 + tw) : "memory");
FCK(5, 0.f);
f_issue(ch + 2);
FCK(6, 0.f);
}
#undef FCK
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) {
l0 += __shfl_xor_sync(0xffffffffu, l0, o);
l1 += __shfl_xor_sync(0xffffffffu, l1, o);
}
PKT(22);
bar_c();
float* park = reinterpret_cast<float*>(smem + AUX_OFF);
{
float* pa = park + warp * 544 + (2 * q) * 68;
float* pb = pa + 68;
#pragma unroll
for (int t = 0; t < 4; t++) {
*reinterpret_cast<float2*>(pa + 16 * t + 2 * g) = make_float2(oacc[t][0], oacc[t][2]);
*reinterpret_cast<float2*>(pb + 16 * t + 2 * g) = make_float2(oacc[t][1], oacc[t][3]);
}
if (g == 0) {
*reinterpret_cast<float2*>(pa + 64) = make_float2(m0, l0);
*reinterpret_cast<float2*>(pb + 64) = make_float2(m1, l1);
}
}
bar_c();
{
const int khm = tid >> 8, h8 = (tid >> 5) & 7, d2 = tid & 31;
const float* ph = park + khm * 8 * 544 + h8 * 68;
float2 ml[8];
float M = -1e30f;
#pragma unroll
for (int w = 0; w < 8; w++) {
ml[w] = *reinterpret_cast<const float2*>(ph + w * 544 + 64);
M = fmaxf(M, ml[w].x);
}
float l = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
for (int w = 0; w < 8; w++) {
const float e = exp2f(ml[w].x - M);
const float2 ov = *reinterpret_cast<const float2*>(ph + w * 544 + 2 * d2);
l += e * ml[w].y;
o0 += e * ov.x;
o1 += e * ov.y;
}
const float il = l > 0.f ? 1.f / l : 0.f;
unsigned long long* pw = ll + LL_ATTF + ((8 * khm + h8) * 160 + c) * 34;
const __half2 hv = __floats2half2_rn(o0 * il, o1 * il);
ll_put(pw + 2 + d2, *reinterpret_cast<const uint32_t*>(&hv), tag);
if (d2 == 0) ll_put(pw, __float_as_uint(M <= -1e29f ? -INFINITY : M), tag);
if (d2 == 1) ll_put(pw + 1, __float_as_uint(l), tag);
}
if (has_new && warp == 1 && lane < 16) {
uint8_t* base_ = lane < 8 ? A.kc : A.vc;
reinterpret_cast<uint4*>(base_ + (size_t)s_loc * 128)[lane & 7] = reinterpret_cast<const uint4*>(lane < 8 ? s_knF : s_vnF)[lane & 7];
}
}
#else
if (att >= 0) {
asm volatile("cp.async.wait_group 0;" ::: "memory");
if (!PK_DMX_KVE && tid < nk && k0 + tid < seq) {
const int pmask = (1 << A.pshift) - 1;
const int prow = (s_pt[tid] << A.pshift) + ((k0 + tid) & pmask);
const uint8_t* ksrc = A.kc + (size_t)prow * 128 + kh * 64;
const uint8_t* vsrc = A.vc + (size_t)prow * 128 + kh * 64;
const uint32_t kd = static_cast<uint32_t>(__cvta_generic_to_shared(Ks + tid * KROW));
const uint32_t vd = static_cast<uint32_t>(__cvta_generic_to_shared(Vs + tid * KROW));
#pragma unroll
for (int sgm = 0; sgm < 4; sgm++) {
cp16(kd + 16 * sgm, ksrc + 16 * sgm);
cp16(vd + 16 * sgm, vsrc + 16 * sgm);
}
}
asm volatile("cp.async.commit_group;");
{
int idx[8];
uint32_t d[8];
#pragma unroll
for (int k = 0; k < 2; k++) {
const int r = tid + 512 * k;
const int row = r < 512 ? kh * 512 + r : r < 576 ? 1024 + kh * 64 + (r - 512) : 1152 + kh * 64 + (r - 576);
if (r < 640) row_idx(row, NQKV, 0, G, idx + 4 * k);
else idx[4 * k] = idx[4 * k + 1] = idx[4 * k + 2] = idx[4 * k + 3] = -1;
}
#pragma unroll
for (int i = 0; i < 8; i++) d[i] = 0;
ll_get<8>(ll, idx, d, tag);
#pragma unroll
for (int k = 0; k < 2; k++)
if (tid + 512 * k < 640)
s_qkv[tid + 512 * k] = bfr(__uint_as_float(d[4 * k]) + __uint_as_float(d[4 * k + 1]) +
__uint_as_float(d[4 * k + 2]) + __uint_as_float(d[4 * k + 3]));
}
bar_c();
PKT(3);
if (warp < 10) {
const float pos = (float)s_pos64;
const float x0 = s_qkv[warp * 64 + 2 * lane], x1 = s_qkv[warp * 64 + 2 * lane + 1];
float y0 = x0, y1 = x1;
if (warp < 9) {
float ss = x0 * x0 + x1 * x1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float rr = rsqrtf(ss / HD + 1e-5f);
y0 = x0 * rr;
y1 = x1 * rr;
if (A.rope) {
float sn, cs;
sincosf(pos * s_invf[lane], &sn, &cs);
const float u0 = y0 * cs - y1 * sn, u1 = y0 * sn + y1 * cs;
y0 = u0;
y1 = u1;
}
}
if (warp < 8) {
reinterpret_cast<uint16_t*>(s_q8 + warp * 64)[lane] = (uint16_t)to_e4m3(y0) | ((uint16_t)to_e4m3(y1) << 8);
} else {
const float sc = 1.f / s_par[warp == 8 ? 1 : 2];
reinterpret_cast<uint16_t*>(warp == 8 ? s_knew : s_vnew)[lane] =
(uint16_t)to_e4m3(y0 * sc) | ((uint16_t)to_e4m3(y1 * sc) << 8);
}
}
PKT(16);
asm volatile("cp.async.wait_group 0;" ::: "memory");
bar_c();
PKT(18);
const bool has_new = seq >= k0 && seq < k0 + nk;
if (has_new) {
if (tid < 4) {
reinterpret_cast<uint4*>(Ks + (seq - k0) * KROW)[tid] = reinterpret_cast<const uint4*>(s_knew)[tid];
reinterpret_cast<uint4*>(Vs + (seq - k0) * KROW)[tid] = reinterpret_cast<const uint4*>(s_vnew)[tid];
}
bar_c();
}
uint32_t qb[2][2];
{
const uint8_t* qrow = s_q8 + g * 64;
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
qb[kk][0] = *reinterpret_cast<const uint32_t*>(qrow + kk * 32 + 4 * q);
qb[kk][1] = *reinterpret_cast<const uint32_t*>(qrow + kk * 32 + 16 + 4 * q);
}
}
float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
float oacc[4][4];
#pragma unroll
for (int d = 0; d < 4; d++)
#pragma unroll
for (int i = 0; i < 4; i++) oacc[d][i] = 0.f;
const int base = warp * 16;
if (base < nk) {
const unsigned char* kra = Ks + (base + g) * KROW;
const unsigned char* krb = kra + 8 * KROW;
float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
uint32_t a[4];
a[0] = *reinterpret_cast<const uint32_t*>(kra + kk * 32 + 4 * q);
a[1] = *reinterpret_cast<const uint32_t*>(krb + kk * 32 + 4 * q);
a[2] = *reinterpret_cast<const uint32_t*>(kra + kk * 32 + 16 + 4 * q);
a[3] = *reinterpret_cast<const uint32_t*>(krb + kk * 32 + 16 + 4 * q);
mma_fp8(sc, a, qb[kk][0], qb[kk][1]);
}
#pragma unroll
for (int i = 0; i < 4; i++) sc[i] *= A.scale_log2;
if (base + g >= nk) { sc[0] = -INFINITY; sc[1] = -INFINITY; }
if (base + g + 8 >= nk) { sc[2] = -INFINITY; sc[3] = -INFINITY; }
float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
}
m0 = mx0;
m1 = mx1;
const float p0 = ex2f(sc[0] - m0), p1 = ex2f(sc[1] - m1), p2 = ex2f(sc[2] - m0), p3 = ex2f(sc[3] - m1);
l0 = p0 + p2;
l1 = p1 + p3;
const uint32_t pb0 = movtrans(pack_h2(p0, p1)), pb1 = movtrans(pack_h2(p2, p3));
#pragma unroll
for (int d2 = 0; d2 < 2; d2++) {
const int mi = lane >> 3, r = lane & 7;
const int key = base + (mi & 1) * 8 + r;
uint32_t vr[4];
ldsm_x4_t2(vr, static_cast<uint32_t>(__cvta_generic_to_shared(Vs)) + key * KROW + (2 * d2 + (mi >> 1)) * 16);
#pragma unroll
for (int dd = 0; dd < 2; dd++) {
const uint32_t r0 = vr[2 * dd], r1 = vr[2 * dd + 1];
uint32_t va[4];
const uint32_t sel[2] = {0x3320u, 0x3331u};
#pragma unroll
for (int i = 0; i < 4; i++) {
const uint32_t pr = __byte_perm(i < 2 ? r0 : r1, 0u, sel[i & 1]) & 0xFFFFu;
__half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pr, __NV_E4M3);
va[i] = *reinterpret_cast<uint32_t*>(&h2);
}
mma_f16(oacc[2 * d2 + dd], va, pb0, pb1);
}
}
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) {
l0 += __shfl_xor_sync(0xffffffffu, l0, o);
l1 += __shfl_xor_sync(0xffffffffu, l1, o);
}
}
bar_c();
PKT(22);
float* park = reinterpret_cast<float*>(Ks);
{
float* pa = park + warp * 544 + (2 * q) * 68;
float* pb = pa + 68;
#pragma unroll
for (int t = 0; t < 4; t++) {
*reinterpret_cast<float2*>(pa + 16 * t + 2 * g) = make_float2(oacc[t][0], oacc[t][2]);
*reinterpret_cast<float2*>(pb + 16 * t + 2 * g) = make_float2(oacc[t][1], oacc[t][3]);
}
if (g == 0) {
*reinterpret_cast<float2*>(pa + 64) = make_float2(m0, l0);
*reinterpret_cast<float2*>(pb + 64) = make_float2(m1, l1);
}
}
bar_c();
{
const int h = tid >> 6, d = tid & 63;
const float* ph = park + h * 68;
float2 ml[NC];
float M = -1e30f;
#pragma unroll
for (int w = 0; w < NC; w++) {
ml[w] = *reinterpret_cast<const float2*>(ph + w * 544 + 64);
M = fmaxf(M, ml[w].x);
}
float l = 0.f, o = 0.f;
#pragma unroll
for (int w = 0; w < NC; w++) {
const float e = exp2f(ml[w].x - M);
l += e * ml[w].y;
o += e * ph[w * 544 + d];
}
unsigned long long* pw = ll + LL_ATT + ((kh * 8 + aj) * 8 + h) * 66;
ll_put(pw + 2 + d, __float_as_uint(o), tag);
if (d == 0) ll_put(pw, __float_as_uint(M <= -1e29f ? -INFINITY : M), tag);
if (d == 1) ll_put(pw + 1, __float_as_uint(l), tag);
}
if (has_new && warp == 1 && lane < 8) {
const size_t dst = (size_t)s_loc * 128 + kh * 64;
uint8_t* base_ = lane < 4 ? A.kc : A.vc;
const uint8_t* src = lane < 4 ? s_knew : s_vnew;
reinterpret_cast<uint4*>(base_ + dst)[lane & 3] = reinterpret_cast<const uint4*>(src)[lane & 3];
}
}
#endif
PKT(4);

run_fmtb(NQKV + g0, NQKV + g1, 4, s_x, 1);
PKT(5);

#if PK_FULL
if (has_o) {
const int hq = c >> 3, dg = c & 7;
float* s_cm = reinterpret_cast<float*>(smem + AUX_OFF);
float* s_cl = s_cm + 160;
float* s_co = s_cl + 160;
float* s_cp = s_co + 160 * 8;
{
const int sp = tid / 3, wh = tid - 3 * sp;
int idx[1] = {tid < 3 * G ? LL_ATTF + (hq * 160 + sp) * 34 + 4 * dg * (wh != 0) + 2 * wh : -1};
uint32_t v[2] = {0, 0};
ll_get2<1>(ll, idx, v, tag);
if (idx[0] >= 0) {
if (wh == 0) {
s_cm[sp] = __uint_as_float(v[0]);
s_cl[sp] = __uint_as_float(v[1]);
} else {
const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v[0]));
const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v[1]));
*reinterpret_cast<float4*>(s_co + sp * 8 + 4 * (wh - 1)) = make_float4(a.x, a.y, b.x, b.y);
}
}
int gidx[1] = {-1};
uint32_t gv[1] = {0};
if (tid >= 480) {
int gi[4];
row_idx(1280 + hq * 64 + 8 * dg + ((tid - 480) >> 2), NGATE, 80, GG, gi);
const int pp = tid & 3;
gidx[0] = pp == 0 ? gi[0] : pp == 1 ? gi[1] : pp == 2 ? gi[2] : gi[3];
}
ll_get<1>(ll, gidx, gv, tag);
if (tid >= 480) s_lg[0][tid - 480] = gidx[0] >= 0 ? __uint_as_float(gv[0]) : 0.f;
}
bar_c();
PKT(21);
if (tid < 256) {
float M = -INFINITY;
for (int sp = lane; sp < G; sp += 32) M = fmaxf(M, s_cm[sp]);
#pragma unroll
for (int k = 16; k > 0; k >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, k));
const int d = tid & 7, sg = tid >> 3;
float den = 0.f, o = 0.f;
if (M != -INFINITY)
#pragma unroll
for (int i = 0; i < 5; i++) {
const int sp = sg + 32 * i;
if (sp < G) {
const float mj = s_cm[sp];
if (mj != -INFINITY) {
const float w = exp2f(mj - M) * s_cl[sp];
den += w;
o += w * s_co[sp * 8 + d];
}
}
}
o += __shfl_xor_sync(0xffffffffu, o, 8);
den += __shfl_xor_sync(0xffffffffu, den, 8);
o += __shfl_xor_sync(0xffffffffu, o, 16);
den += __shfl_xor_sync(0xffffffffu, den, 16);
if (lane < 8) {
s_cp[warp * 9 + d] = o;
if (d == 0) s_cp[warp * 9 + 8] = den;
}
}
bar_c();
if (tid < 8) {
const int d = tid;
float den = 0.f, o = 0.f;
#pragma unroll
for (int j = 0; j < (PKF_MG ? 8 : 32); j++) {
o += s_cp[j * 9 + d];
den += s_cp[j * 9 + 8];
}
const float a = o * (s_par[2] / den);
float ss = a * a;
#pragma unroll
for (int k = 4; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffu, ss, k);
const float* gp = &s_lg[0][4 * d];
const float gate = bfr(gp[0] + gp[1] + gp[2] + gp[3]);
unsigned long long* zw = ll + LL_ZF + (hq * 8 + dg) * 10;
ll_put(zw + d, __float_as_uint(a / (1.f + __expf(-gate))), tag);
if (d == 0) ll_put(zw + 8, __float_as_uint(ss), tag);
if (d == 1) ll_put(zw + 9, 0u, tag);
PKT(6);
}
}
#else
if (att >= 0) {
float* s_cmb = s_qkv;
const int hq = att;
{
int idx[2] = {LL_ATT + ((kh * 8 + (tid >> 6)) * 8 + aj) * 66 + 2 + (tid & 63), -1};
if (tid < 16) idx[1] = LL_ATT + ((kh * 8 + (tid >> 1)) * 8 + aj) * 66 + (tid & 1);
int gi[4];
if (tid >= 256 && tid < 512) {
row_idx(1280 + hq * 64 + ((tid - 256) >> 2), NGATE, 80, GG, gi);
const int pp = tid & 3;
idx[1] = pp == 0 ? gi[0] : pp == 1 ? gi[1] : pp == 2 ? gi[2] : gi[3];
}
uint32_t v[2] = {0, 0};
ll_get<2>(ll, idx, v, tag);
s_cmb[tid] = __uint_as_float(v[0]);
if (tid < 16) s_cmb[512 + tid] = __uint_as_float(v[1]);
if (tid >= 256 && tid < 512) s_lg[0][tid - 256] = idx[1] >= 0 ? __uint_as_float(v[1]) : 0.f;
}
bar_c();
PKT(21);
if (tid < 64) {
const int d = tid;
float M = -INFINITY;
#pragma unroll
for (int j = 0; j < 8; j++) M = fmaxf(M, s_cmb[512 + 2 * j]);
float den = 0.f, o = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) {
const float mj = s_cmb[512 + 2 * j];
if (mj != -INFINITY) {
const float w = exp2f(mj - M);
den += w * s_cmb[512 + 2 * j + 1];
o += w * s_cmb[j * 64 + d];
}
}
o *= s_par[2] / den;
float ss = o * o;
#pragma unroll
for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
if (lane == 0) s_ss[warp] = ss;
asm volatile("bar.sync 2, 64;" ::: "memory");
ss = s_ss[0] + s_ss[1];
const float rr = rsqrtf(ss / HD + 1e-5f);
const float* gp = &s_lg[0][4 * d];
const float gate = bfr(gp[0] + gp[1] + gp[2] + gp[3]);
const float zv = o * rr / (1.f + __expf(-gate));
const float zn = __shfl_down_sync(0xffffffffu, zv, 1);
if ((d & 1) == 0) {
__nv_bfloat162 pr = __floats2bfloat162_rn(zv, zn);
ll_put(ll + LL_Z + hq * 32 + d / 2, *reinterpret_cast<uint32_t*>(&pr), tag);
}
PKT(6);
}
}
#endif

if (has_o) {
#if PK_FULL
{
float* s_zf = reinterpret_cast<float*>(smem + AUX_OFF + 8192);
int idx[2];
uint32_t v[4] = {0, 0, 0, 0};
#pragma unroll
for (int k = 0; k < 2; k++) idx[k] = tid + 512 * k < 640 ? LL_ZF + 2 * (tid + 512 * k) : -1;
ll_get2<2>(ll, idx, v, tag);
#pragma unroll
for (int k = 0; k < 2; k++)
if (idx[k] >= 0) *reinterpret_cast<uint2*>(s_zf + 2 * (tid + 512 * k)) = make_uint2(v[2 * k], v[2 * k + 1]);
bar_c();
const int h = tid >> 5, d2 = tid & 31;
float ss = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) ss += s_zf[(h * 8 + j) * 10 + 8];
const float rr = rsqrtf(ss / HD + 1e-5f);
const float* u = s_zf + (h * 8 + (d2 >> 2)) * 10 + ((2 * d2) & 7);
reinterpret_cast<__nv_bfloat162*>(s_z)[tid] = __floats2bfloat162_rn(u[0] * rr, u[1] * rr);
}
#else
{
int idx[1] = {LL_Z + tid};
uint32_t v[1] = {0};
ll_get<1>(ll, idx, v, tag);
reinterpret_cast<uint32_t*>(s_z)[tid] = v[0];
}
#endif
bar_c();
PKT(7);

PKT(20);
run_fmtb(2 * o0, 2 * o1, 1, s_z, 2);
PKT(8);
const int nrow = 16 * (o1 - o0);
{
float4 sums = make_float4(0.f, 0.f, 0.f, 0.f);
if (tid < nrow) {
const float av = s_a[tid], u = s_ra1[tid] * s_rs[tid], v = s_rb1[tid] * av;
sums = make_float4(av * av, u * u, u * v, v * v);
}
if (warp < 2) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
sums.x += __shfl_xor_sync(0xffffffffu, sums.x, o);
sums.y += __shfl_xor_sync(0xffffffffu, sums.y, o);
sums.z += __shfl_xor_sync(0xffffffffu, sums.z, o);
sums.w += __shfl_xor_sync(0xffffffffu, sums.w, o);
}
if (lane == 0) {
s_sum[warp][0] = sums.x; s_sum[warp][1] = sums.y; s_sum[warp][2] = sums.z; s_sum[warp][3] = sums.w;
}
asm volatile("bar.sync 2, 64;" ::: "memory");
if (tid < 4) ll_put(ll + LL_SC + c * 4 + tid, __float_as_uint(s_sum[0][tid] + s_sum[1][tid]), tag);
}
}
PKS(46);
static_assert(PK_RPK, "PK_DMX_RF needs PK_RPK's 12-row router stages");
__shared__ float s_hu[64], s_hv[64];
float rfu = 0.f, rfv = 0.f;
const int rf_nr = PK_NRT(o0, o1);
int rf_k = (wg - nring) & 1;
int rf_rs = (nring + rf_k) % NS, rf_rp = ((nring + rf_k) / NS) & 1;
auto rf_stage = [&]() {
mbar_wait(full0 + 8 * rf_rs, rf_rp);
const float* st = reinterpret_cast<const float*>(smem + rf_rs * STG);
const float* hu = s_hu + 12 * rf_k;
const float* hv = s_hv + 12 * rf_k;
const int nrw = min(12, nrow - 12 * rf_k);
float vu = 0.f, vv = 0.f;
if (nrw == 12) {
float w[12];
#pragma unroll
for (int i = 0; i < 12; i++) w[i] = st[i * 256 + gt];
#pragma unroll
for (int i = 0; i < 12; i++) {
vu += w[i] * hu[i];
vv += w[i] * hv[i];
}
} else {
#pragma unroll
for (int i = 0; i < 12; i++)
if (i < nrw) {
const float w = st[i * 256 + gt];
vu += w * hu[i];
vv += w * hv[i];
}
}
rfu += vu;
rfv += vv;
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * rf_rs);
rf_rs += 2;
if (rf_rs >= NS) {
rf_rs -= NS;
rf_rp ^= 1;
}
rf_k += 2;
};
{
if (tid < nrow) {
s_hu[tid] = s_rw1[tid] * (s_ra1[tid] * s_rs[tid]);
s_hv[tid] = s_rw1[tid] * (s_rb1[tid] * s_a[tid]);
}
bar_c();
const int nfirst = PK_DMX_RF == 2 ? min(rf_nr, PK_RF_FIRST) : rf_nr;
while (rf_k < nfirst) rf_stage();
}
PKS(47);
{
int idx[2] = {tid < 4 * NOG ? LL_SC + tid : -1, tid + NC * 32 < 4 * NOG ? LL_SC + tid + NC * 32 : -1};
uint32_t v[2] = {0, 0};
ll_get<2>(ll, idx, v, tag);
PKS(48);
float x = __uint_as_float(v[0]) + __uint_as_float(v[1]);
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
if (lane < 4) s_sum[warp][lane] = x;
bar_c();
if (tid < 4) {
float v2 = 0.f;
#pragma unroll
for (int w = 0; w < NC; w++) v2 += s_sum[w][tid];
s_tot[tid] = v2;
}
bar_c();
PKT(9);
const float ra = rsqrtf(s_tot[0] / H + 1e-8f);
const float rs = rsqrtf((s_tot[1] + 2.f * ra * s_tot[2] + ra * ra * s_tot[3]) / H + 1e-5f);
float h = 0.f;
if (tid < nrow) {
const float s1 = s_ra1[tid] * s_rs[tid] + s_rb1[tid] * s_a[tid] * ra;
s_s1[tid] = s1;
h = s1 * rs * s_rw1[tid];
s_h[tid] = h;
}
if (tid < nrow) s_hb[tid] = __float2bfloat16(h);
bar_c();
if (tid < nrow / 2) {
__nv_bfloat162 pr = __halves2bfloat162(s_hb[2 * tid], s_hb[2 * tid + 1]);
ll_put(ll + LL_H + c * 32 + tid, *reinterpret_cast<uint32_t*>(&pr), tag);
}
PKT(10);
}

{
float ra0 = 0.f, ra1 = 0.f;
const int o = gt & 127, rh = gt >> 7;
const int nr = PK_NRT(o0, o1);
const int k_first = (wg - nring) & 1;
int n = nring + k_first;
int rs = n % NS, rp = (n / NS) & 1;
{
while (rf_k < rf_nr) rf_stage();
{
const float ra = rsqrtf(s_tot[0] / H + 1e-8f);
ra0 = rsqrtf((s_tot[1] + 2.f * ra * s_tot[2] + ra * ra * s_tot[3]) / H + 1e-5f) * (rfu + ra * rfv);
(void)o; (void)rh; (void)rs; (void)rp;
}
nring += rf_nr;
}
PKT(11);
s_lg[wg * 2][gt] = ra0;
s_lg[wg * 2 + 1][gt] = 0.f;
bar_c();
if (tid < 256) s_lg[0][tid] += s_lg[1][tid] + s_lg[2][tid] + s_lg[3][tid];
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
bar_c();
if (tid == 0) mbar_arrive(hbar);
if (tid < nrow) {
A.s1_out[16 * o0 + tid] = s_s1[tid];
A.h_out[16 * o0 + tid] = __float2bfloat16(s_h[tid]);
}
}
}
PKT(12);

if (c == G - R_CTA) {
{
if (tid < 256) s_lg[1][tid] = 0.f;
bar_c();
int* scr = reinterpret_cast<int*>(ll + LL_WORDS);
RouteArgs dry = {scr, reinterpret_cast<float*>(scr + 16), scr + 32, scr + 1024, reinterpret_cast<float*>(scr + 1088),
scr + 1152, reinterpret_cast<float*>(scr + 1168), nullptr, 0u};
route_and_plan(dry, &s_lg[1][0], &s_lg[2][0], &s_lg[3][0], s_bias, s_ls, A.mult, A.eps, tid);
bar_c();
}
if (tid == 0) {
int v;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(A.ctl + 2) : "memory");
if (v >= G - 1) break;
__nanosleep(100);
}
A.ctl[2] = 0;
A.ctl[0] = (int)tag;
}
bar_c();
if (tid < 256) {
float v[PK_DMX_LGC];
#pragma unroll
for (int j = 0; j < PK_DMX_LGC; j++) v[j] = __ldcg(A.logits + j * 256 + tid);
float sum = v[0];
#pragma unroll
for (int j = 1; j < PK_DMX_LGC; j++) sum += v[j];
s_lg[1][tid] = sum;
#pragma unroll
for (int j = 0; j < PK_DMX_LGC; j++) A.logits[j * 256 + tid] = 0.f;
}
bar_c();
PKT(17);
route_and_plan(rargs, &s_lg[1][0], &s_lg[2][0], &s_lg[3][0], s_bias, s_ls, A.mult, A.eps, tid);
PKT(19);
} else if (has_o) {
{
int idx[8];
uint32_t v[8];
#pragma unroll
for (int k = 0; k < 8; k++) idx[k] = LL_H + tid + NC * 32 * k;
if (!PK_NG) ll_get<8>(ll, idx, v, tag);
#pragma unroll
for (int k = 0; k < 8; k++)
if (!PK_NG) reinterpret_cast<uint32_t*>(s_x)[tid + NC * 32 * k] = v[k];
}
bar_c();
PKT(13);
run_fmtb(32 * c, 32 * c + 32, 4, s_x, 3);
PKT(14);
}

PKT(15);
PKX();
}

static int* g_dbg_host = nullptr;
static int* g_dbg_dev = nullptr;
void pk_front(torch::Tensor Lqkv, torch::Tensor Lo, torch::Tensor Lr, double qkv_scale, double o_scale, torch::Tensor x,
torch::Tensor s, torch::Tensor a1, torch::Tensor b1, torch::Tensor w1p, torch::Tensor pos,
torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table, int64_t page, int64_t window,
int64_t rope, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor inv_freq, double scale_log2, torch::Tensor s1_out, torch::Tensor h_out,
torch::Tensor logits, torch::Tensor ll, torch::Tensor ctl, int64_t D, int64_t Dq, torch::Tensor bias,
torch::Tensor local_start, torch::Tensor ids, torch::Tensor wts, torch::Tensor plan,
torch::Tensor route_token, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss,
torch::Tensor Lp, double p_scale, torch::Tensor p_out, torch::Tensor w13, std::vector<torch::Tensor> t2,
int64_t Dm, std::vector<torch::Tensor> corr) {
TORCH_CHECK(corr.size() == 7, "pk: the correction lists (offsets, entries) of Lqkv, Lo, Lp, and the CTA blocks");
PkArgs A;
A.w13 = w13.numel() ? w13.data_ptr<uint8_t>() : nullptr;
TORCH_CHECK(!PK2 || (t2.size() == 12 && A.w13), "pk: PK2 builds need the MoE / unpooler / boundary tensors");
A.w2l = PK2 ? t2[0].data_ptr<uint8_t>() : nullptr;
A.wu = PK2 ? reinterpret_cast<const uint8_t*>(t2[1].data_ptr()) : nullptr;
A.g13 = PK2 ? t2[2].data_ptr<float>() : nullptr;
A.g2 = PK2 ? t2[3].data_ptr<float>() : nullptr;
A.post_w = PK2 ? reinterpret_cast<const __nv_bfloat16*>(t2[4].data_ptr()) : nullptr;
A.w2p = PK2 ? t2[5].data_ptr<float>() : nullptr;
A.a2 = PK2 ? t2[6].data_ptr<float>() : nullptr;
A.b2 = PK2 ? t2[7].data_ptr<float>() : nullptr;
A.w3p = PK2 ? t2[8].data_ptr<float>() : nullptr;
A.w4p = PK2 ? t2[9].data_ptr<float>() : nullptr;
A.s2_out = PK2 ? t2[10].data_ptr<float>() : nullptr;
A.out = PK2 ? reinterpret_cast<__nv_bfloat16*>(t2[11].data_ptr()) : nullptr;
A.Dm = (int)(Dm & 0xffff);
TORCH_CHECK(!((Dm >> 16) & 1) || (!PK2 && !PK_MPF), "pk: the plan words are for moe_t1u (PK2 off, PK_MPF polls P_RDY)");
A.upl = (Dm >> 16) & 1 ? reinterpret_cast<unsigned long long*>(ll.data_ptr<int64_t>()) + LL_UPL : nullptr;
A.Lqkv = Lqkv.data_ptr<uint8_t>();
A.Lo = Lo.data_ptr<uint8_t>();
A.Lr = Lr.data_ptr<float>();
A.qkv_scale = (float)qkv_scale;
A.o_scale = (float)o_scale;
A.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
A.s = s.data_ptr<float>();
A.a1 = a1.data_ptr<float>();
A.b1 = b1.data_ptr<float>();
A.w1p = w1p.data_ptr<float>();
A.pos = pos.data_ptr<int64_t>();
A.cache_loc = cache_loc.data_ptr<int64_t>();
A.seq_lens = seq_lens.data_ptr<int>();
A.page_table = page_table.data_ptr<int>();
int ps = 0;
while ((1 << ps) < page) ps++;
A.pshift = ps;
A.window = (int)window;
A.rope = (int)rope;
#if PK_LEAN2 && PK_FULL
A.D = (int)(D & 0xffff);
A.Dp0 = (int)((D >> 16) & 0xff) ? (int)((D >> 16) & 0xff) : A.D;
A.pf = (int)(D >> 24);
#elif PK_LEAN2
A.D = (int)(D & 0xffff);
A.Dp0 = (int)(D >> 16) ? (int)(D >> 16) : A.D;
#else
#endif
A.Dq = (int)(Dq & 0xffff);
A.Dp = (int)(Dq >> 16) ? (int)(Dq >> 16) : A.Dq;
A.bias = bias.data_ptr<float>();
A.local_start = local_start.data_ptr<int>();
A.mult = 0.1767766952966369f;
A.eps = 1e-15f;
A.ids = ids.data_ptr<int>();
A.wts = wts.data_ptr<float>();
A.plan = plan.data_ptr<int>();
A.route_token = route_token.data_ptr<int>();
A.route_w = route_w.data_ptr<float>();
A.token_route = token_route.data_ptr<int>();
A.ss = ss.data_ptr<float>();
A.Lp = Lp.data_ptr<uint8_t>();
A.cblk = corr[6].data_ptr<uint8_t>();
A.p_scale = (float)p_scale;
A.p_out = p_out.data_ptr<float>();
A.dbg = g_dbg_dev;
A.kc = kc.data_ptr<uint8_t>();
A.vc = vc.data_ptr<uint8_t>();
A.k_scale = k_scale.data_ptr<float>();
A.v_scale = v_scale.data_ptr<float>();
A.inv_freq = inv_freq.data_ptr<float>();
A.scale_log2 = (float)scale_log2;
A.s1_out = s1_out.data_ptr<float>();
A.h_out = reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr());
A.logits = logits.data_ptr<float>();
A.ll = reinterpret_cast<unsigned long long*>(ll.data_ptr<int64_t>());
A.ctl = ctl.data_ptr<int>();
static int nsm = 0;
if (!nsm) {
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, x.device().index());
cudaFuncSetAttribute(pk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_DYN);
}
TORCH_CHECK(nsm <= 160, "pk: at most 160 SMs");
TORCH_CHECK(!PK_CL || (corr[6].size(0) == nsm && corr[6].size(1) == CL_BLK), "pk: correction blocks built for another grid or PK_CMAX");
A.moe_grid = 2 * nsm;
{
cudaError_t e = cudaGetLastError();
TORCH_CHECK(e == cudaSuccess, "pk: before launch: ", cudaGetErrorString(e));
}
pk_kernel<<<nsm, NTHR, SMEM_DYN, c10::cuda::getCurrentCUDAStream()>>>(A);
{
cudaError_t e = cudaGetLastError();
TORCH_CHECK(e == cudaSuccess, "pk: launch: ", cudaGetErrorString(e));
}
}

int64_t pk_ll_words() { return PK2 ? LL_WORDS2 : PK_FULL ? LL_ZF + 16 * 8 * 10 : LL_WORDS + 1536 + (PK_UPLAN || PK_PLL ? 32 : 0) + (PK_PLL ? 4096 : 0); }
int64_t pk_upl_off() { return PK_UPLAN && !PK2 ? LL_UPL : -1; }
static_assert(!(PK_LGDET && PK_DMX_LGC), "PK_DMX_LGC is the board path's");
int64_t pk_rpk() { return PK_RPK | 4; }
"""
okc_pk_CPP_SRC = r"""
void pk_front(torch::Tensor Lqkv, torch::Tensor Lo, torch::Tensor Lr, double qkv_scale, double o_scale, torch::Tensor x,
							torch::Tensor s, torch::Tensor a1, torch::Tensor b1, torch::Tensor w1p, torch::Tensor pos,
							torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table, int64_t page, int64_t window,
							int64_t rope, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
							torch::Tensor inv_freq, double scale_log2, torch::Tensor s1_out, torch::Tensor h_out,
							torch::Tensor logits, torch::Tensor ll, torch::Tensor ctl, int64_t D, int64_t Dq, torch::Tensor bias,
							torch::Tensor local_start, torch::Tensor ids, torch::Tensor wts, torch::Tensor plan,
							torch::Tensor route_token, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss,
							torch::Tensor Lp, double p_scale, torch::Tensor p_out, torch::Tensor w13, std::vector<torch::Tensor> t2,
							int64_t Dm, std::vector<torch::Tensor> corr);
int64_t pk_ll_words();
int64_t pk_upl_off();
int64_t pk_rpk();
"""
okc_pk__ext = None
def okc_pk_module():
	global okc_pk__ext
	if okc_pk__ext is None:
		okc_pk__ext = load_inline(name='okc_pk_v1' + '' + '' + '_mc', cpp_sources=okc_pk_CPP_SRC, cuda_sources=okc_pk_CUDA_SRC, functions=['pk_front', 'pk_ll_words', 'pk_upl_off', 'pk_rpk'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', *''.split(), *[], *['-DDQ_MC=1']])
	return okc_pk__ext
okc_pk__ext_f = None
okc_pk_FULL = True
def okc_pk_module_full():
	global okc_pk__ext_f
	if okc_pk__ext_f is None:
		xf = ''.split()
		okc_pk__ext_f = load_inline(name='okc_pk_v1_full' + '' + ''.join((f.lower().replace('-dpkf_', '_').replace('=', '') for f in xf)) + '' + '_mc', cpp_sources=okc_pk_CPP_SRC, cuda_sources=okc_pk_CUDA_SRC, functions=['pk_front', 'pk_ll_words', 'pk_upl_off', 'pk_rpk'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '-DPK_FULL=1', *xf, *''.split(), *[], *['-DDQ_MC=1']])
	return okc_pk__ext_f
okc_pk_CBLK = 128
def okc_pk_relayout_tm(c):
	W = c['W']
	NG, KCH = W.shape[:2]
	G8 = KCH // 8
	tiles = W.reshape(NG, G8, 8 * 32 * 48)
	cnt = (c['cofs'][1:] - c['cofs'][:-1])[:NG * KCH].long()
	key = torch.repeat_interleave(torch.arange(NG * KCH, device=W.device), cnt)
	t, ch = (key // KCH, key % KCH)
	stage, w = (t * G8 + ch // 8, ch % 8)
	order = torch.argsort(stage * 8 + w, stable=True)
	stage, w = (stage[order], w[order])
	pos = c['cpos'][:key.numel()][order].long() | w << 10
	val = c['cval'][:key.numel()][order]
	nst = NG * G8
	scount = torch.bincount(stage, minlength=nst)
	assert int(scount.max()) <= okc_pk_CBLK // 8 - 1, 'too many corrections in a stage'
	first = torch.cumsum(scount, 0) - scount
	slot = torch.arange(stage.numel(), device=W.device) - first[stage] + 1
	blk = torch.zeros(nst, okc_pk_CBLK // 8, 2, dtype=torch.int32, device=W.device)
	tcount = torch.bincount(stage * 8 + w, minlength=nst * 8).view(nst, 8)
	tstart = torch.cumsum(tcount, 1) - tcount
	mask = ((tcount > 0).long() << torch.arange(8, device=W.device)).sum(1)
	starts = (tstart.long() << 4 * torch.arange(8, device=W.device)).sum(1)
	blk[:, 0, 0] = (scount | mask << 8).int()
	blk[:, 0, 1] = torch.where(starts >= 2 ** 31, starts - 2 ** 32, starts).int()
	blk[stage, slot, 0] = pos.int()
	blk[stage, slot, 1] = val.view(torch.int32)
	blk = blk.view(torch.uint8).view(NG, G8, okc_pk_CBLK)
	return torch.cat([tiles, blk], dim=-1).contiguous()
def okc_pk_corr_lists(c):
	W = c['W']
	NG, KCH = W.shape[:2]
	G8 = KCH // 8
	cnt = (c['cofs'][1:] - c['cofs'][:-1])[:NG * KCH].long()
	key = torch.repeat_interleave(torch.arange(NG * KCH, device=W.device), cnt)
	t, ch = (key // KCH, key % KCH)
	p = c['cpos'][:key.numel()].long()
	word = t << 17 | p >> 6 << 13 | ch * 64 + (p & 63)
	stage = t * G8 + ch // 8
	order = torch.argsort(stage, stable=True)
	off = torch.zeros(NG * G8 + 1, dtype=torch.int32, device=W.device)
	off[1:] = torch.cumsum(torch.bincount(stage, minlength=NG * G8), 0).to(torch.int32)
	ent = torch.stack([word[order].to(torch.int32), c['cval'][:key.numel()][order].contiguous().view(torch.int32)], 1)
	if ent.shape[0] == 0:
		ent = torch.zeros(1, 2, dtype=torch.int32, device=W.device)
	return [off.contiguous(), ent.contiguous()]
def okc_pk__cmax():
	m = re.search('-DPK_CMAX=(\\d+)', '')
	return int(m.group(1)) if m else 128
def okc_pk_cta_ranges(G, full=False):
	NQKV, NGATE, NATT, NOG = (80 * 16, 64 * 16, 16, 128)
	att = {i * G // NATT for i in range(NATT)}
	out = []
	for c in range(G):
		q = (NQKV * c // G, NQKV * (c + 1) // G)
		if full:
			gr = (NQKV + NGATE * c // G, NQKV + NGATE * (c + 1) // G)
		elif c in att:
			gr = (NQKV, NQKV)
		else:
			rank, GG = (c - sum((1 for a in att if a < c)), G - NATT)
			gr = (NQKV + NGATE * rank // GG, NQKV + NGATE * (rank + 1) // GG)
		o = (8 * c, 8 * c + 8) if c < NOG else (0, 0)
		pl = (32 * c, 32 * c + 32) if c < NOG else (32 * c, 32 * c)
		out.append([q, gr, o, pl])
	return out
def okc_pk_corr_blocks(lists, G, cmax, full=False):
	blk = torch.zeros(G, 128 + 8 * cmax, dtype=torch.uint8)
	offs = [lists[2 * i].cpu() for i in range(3)]
	ents = [lists[2 * i + 1] for i in range(3)]
	ents_h = [e.cpu() for e in ents]
	for c, rng in enumerate(okc_pk_cta_ranges(G, full)):
		hdr = torch.zeros(16, dtype=torch.int32)
		ptr = torch.zeros(4, dtype=torch.int64)
		body = []
		base = 0
		for k, (lo, hi) in enumerate(rng):
			li = 0 if k < 2 else k - 1
			e0, e1 = (int(offs[li][lo]), int(offs[li][hi])) if hi > lo else (0, 0)
			n = e1 - e0
			m = min(n, cmax - base)
			hdr[k], hdr[4 + k], hdr[8 + k] = (n, m, base)
			ptr[k] = ents[li].data_ptr() + 8 * e0
			body.append(ents_h[li][e0:e0 + m])
			base += m
		hdr[12] = G
		blk[c, :64] = hdr.view(torch.uint8)
		blk[c, 64:96] = ptr.view(torch.uint8)
		e = torch.cat(body).contiguous().view(torch.uint8).flatten()
		blk[c, 128:128 + e.numel()] = e
	return blk.to(ents[0].device)
def okc_pk__corr(lists, device, full=False):
	G = torch.cuda.get_device_properties(torch.device(device)).multi_processor_count
	return lists + [okc_pk_corr_blocks(lists, G, okc_pk__cmax(), full)]
def okc_pk_prepare(weights, device):
	mod = okc_pk_module()
	cq = okc_dense_x_compress_b(weights['qkv_gate'].contiguous())
	co = okc_dense_x_compress_b(weights['o'].contiguous())
	cp = okc_dense_x_compress_b(weights['pooler'].contiguous())
	Lqkv, Lo, Lp = (okc_pk_relayout_tm(cq), okc_pk_relayout_tm(co), okc_pk_relayout_tm(cp))
	R = weights['router'].float()
	Lr = R.t().contiguous().view(512, 16, 2, 128).permute(0, 2, 1, 3).contiguous()
	Lr2 = R.t().contiguous()
	mod_f = okc_pk_module_full()
	full = {'mod_f': mod_f, 'corr_f': okc_pk__corr(okc_pk_corr_lists(cq) + okc_pk_corr_lists(co) + okc_pk_corr_lists(cp), device, True)}
	return {'mod': mod, **full, 'Lqkv': Lqkv, 'Lo': Lo, 'Lr': Lr, 'Lr2': Lr2, 'Lp': Lp, 'qkv_scale': cq['scale'], 'o_scale': co['scale'], 'corr': okc_pk__corr(okc_pk_corr_lists(cq) + okc_pk_corr_lists(co) + okc_pk_corr_lists(cp), device), 'p_scale': cp['scale'], 'w2p': (1.0 + weights['pre_expert_norm'].float()).contiguous(), 'll': torch.zeros(max(mod.pk_ll_words(), mod_f.pk_ll_words()), dtype=torch.int64, device=device), 'ctl': torch.zeros(4, dtype=torch.int32, device=device), **({'lgslots': torch.zeros(128 * 256, dtype=torch.float32, device=device)} if mod.pk_rpk() & 4 else {}), 'p': torch.zeros(4096, dtype=torch.float32, device=device)}
okc_pk_D_INFLIGHT = 3
okc_pk_DQ_INFLIGHT = 3
okc_pk_DP_INFLIGHT = 8
okc_pk_DP0_INFLIGHT = 0
okc_pk_PKF_PF = 0
okc_pk_DM_INFLIGHT = 6
def okc_pk_run(st, x, s, a1, b1, w1p, data, cfg, inv_freq, scale_log2, s1_out, h_out, logits, route, w13=None, outs=None, upl=False):
	bias, ids, wts, plan, route_token, route_w, token_route, ss = route
	full = not cfg['window'] and 'mod_f' in st
	(st['mod_f'] if full else st['mod']).pk_front(st['Lqkv'], st['Lo'], st['Lr2'] if st['mod'].pk_rpk() else st['Lr'], st['qkv_scale'], st['o_scale'], x, s, a1, b1, w1p, data['positions'], data['cache_loc'], data['seq_lens'], data['page_table'], cfg['page_size'], cfg['window'], int(bool(cfg['rope_theta'])), data['k_cache'].view(torch.uint8), data['v_cache'].view(torch.uint8), data['k_scale'], data['v_scale'], inv_freq, scale_log2, s1_out, h_out, st['lgslots'] if st['mod'].pk_rpk() & 4 else logits, st['ll'], st['ctl'], okc_pk_D_INFLIGHT | okc_pk_DP0_INFLIGHT << 16 | (okc_pk_PKF_PF << 24 if full else 0), okc_pk_DQ_INFLIGHT | okc_pk_DP_INFLIGHT << 16, bias, data['local_start'], ids, wts, plan, route_token, route_w, token_route, ss, st['Lp'], st['p_scale'], st['p'], w13 if w13 is not None else st['p'][:0].view(torch.uint8), [], okc_pk_DM_INFLIGHT | int(bool(upl)) << 16, st['corr_f'] if full else st['corr'])

# ---- v1a1.py as okc_v1a1
okc_v1a1_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define V1A_TRIG 1
#define V1A_NOX 0
#define V1A_XGEN 0
#define V1A_PRE 1
#define V1T(k) do {} while (0)

namespace {
constexpr int HQ = 16, HKV = 2, HD = 64, QKV = 2304, L = 8, CX = 8, NT = 256;
constexpr int NCTA = 128;
constexpr int KCAP = 272;
constexpr int PROW = KCAP + 8;
constexpr int XS = 320;
constexpr int XB = 192;
constexpr int PRB = 68;
constexpr int OFF_K = 0, OFF_V = OFF_K + KCAP * 64, OFF_P = OFF_V + KCAP * 64, OFF_XS = OFF_P + L * PROW * 2,
OFF_XR = OFF_XS + XS, OFF_ST = OFF_XR + L * XB, OFF_PR = OFF_ST + L * PRB * 4, OFF_RED = OFF_PR + CX * PRB * 4,
OFF_BAR = OFF_RED + 2 * 8 * L * 4, SMEM = OFF_BAR + 16;
static_assert(SMEM + 128 <= 50 * 1024, "v1a shared memory: a CTA must fit beside the qkv projection's (132 KB carveout)");
static_assert(KCAP * 4 <= L * PRB * 4, "page entries staged in the partial buffer");

__device__ __forceinline__ void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, int parity) {
asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async16(uint32_t raddr, uint4 d, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(raddr), "r"(d.x), "r"(d.y), "r"(d.z), "r"(d.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void l2_prefetch(const void* src, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t two) {
uint32_t r;
asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(r) : "r"(two));
return r;
}
__device__ __forceinline__ uint8_t to_e4m3(float v) { return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ uint32_t lds_u8(uint32_t a) { uint32_t v; asm("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ uint32_t lds_u32(uint32_t a) { uint32_t v; asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ uint32_t kv_at(int j, int byte) { return j * 64 + ((((byte >> 4) ^ (j >> 1)) & 3) << 4) + (byte & 15); }
}

struct V1aArgs {
const float* qkvp;
int nparts;
size_t pstride;
const int64_t* pos;
const int64_t* cache_loc;
const float* inv_freq;
const float* k_scale;
const float* v_scale;
uint8_t* kc;
uint8_t* vc;
const int* page_table;
const int* seq_lens;
int window, rope;
float scale_log2;
__nv_bfloat16* z;
const unsigned char* wpf;
};

__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(256, 2) v1a_kernel(const __grid_constant__ V1aArgs A) {
extern __shared__ __align__(128) unsigned char smem_raw[];
const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
const uint32_t sb = (sraw + 127) & ~127u;
unsigned char* sm = smem_raw + (sb - sraw);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
const int h = blockIdx.x >> 3, hk = h >> 3;
uint32_t r_;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r_));
const int r = (int)r_;
const uint32_t bar_x = sb + OFF_BAR, bar_p = bar_x + 8;
V1T(0);
if (tid == 0) {
mbar_init(bar_x, V1A_XGEN ? (XB / 16) * CX : 1);
mbar_init(bar_p, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect(bar_x, L * XB);
mbar_expect(bar_p, CX * PRB * 4);
}
const int seq = A.seq_lens[0];
const int lo = A.window ? max(0, seq - A.window + 1) : 0, n = seq + L - lo;
const int k0 = lo + r * n / CX, k1 = lo + (r + 1) * n / CX, nk = k1 - k0;
const int nold = max(0, min(k1, seq) - k0);
{
int* rows = reinterpret_cast<int*>(sm + OFF_ST);
const int e0 = tid < nold ? __ldg(A.page_table + k0 + tid) : 0;
const int e1 = tid + NT < nold ? __ldg(A.page_table + k0 + tid + NT) : 0;
rows[tid] = e0;
if (tid + NT < KCAP) rows[tid + NT] = e1;
__syncthreads();
for (int i = tid; i < nold * 8; i += NT) {
const int j = i >> 3, part = i & 7;
const uint8_t* src = (part < 4 ? A.kc : A.vc) + (size_t)rows[j] * (HKV * HD) + hk * HD + (part & 3) * 16;
cp16(sb + (part < 4 ? OFF_K : OFF_V) + kv_at(j, (part & 3) * 16), src);
}
}
cp_commit();
for (int i = tid; i < (KCAP - nk) * 8; i += NT) {
const int j = nk + (i >> 3), w = i & 7;
*reinterpret_cast<uint4*>(sm + (w < 4 ? OFF_K : OFF_V) + j * 64 + (w & 3) * 16) = make_uint4(0, 0, 0, 0);
}
for (int i = tid; i < L * PROW * 2 / 16; i += NT) reinterpret_cast<uint4*>(sm + OFF_P)[i] = make_uint4(0, 0, 0, 0);
const int ti = V1A_NOX ? warp : r;
float ksc = 0.f, vsc = 0.f, ang = 0.f;
int64_t cloc = 0;
{
ksc = __ldg(A.k_scale);
vsc = __ldg(A.v_scale);
if (A.rope) ang = (float)__ldg(A.pos + ti) * __ldg(A.inv_freq + lane);
cloc = __ldg(A.cache_loc + ti);
}
__nv_bfloat16* const zptr = A.z;
static_assert(V1A_PRE && !V1A_NOX, "V1A_LU: the default units path");
float sn_pre = 0.f, cs_pre = 1.f;
if (A.rope) sincosf(ang, &sn_pre, &cs_pre);
const float rksc = 1.f / ksc, rvsc = 1.f / vsc;
cp_wait_all();
__syncthreads();
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
if (V1A_TRIG == 1) asm volatile("griddepcontrol.launch_dependents;");
V1T(1);
if (warp < 4) {
const int col = warp == 0 ? h * HD : warp == 1 ? HQ * HD + hk * HD : warp == 2 ? (HQ + HKV) * HD + hk * HD
: (HQ + 2 * HKV) * HD + h * HD;
const float* in = A.qkvp + (size_t)r * QKV + col + 2 * lane;
const int np = A.nparts;
float2 v = make_float2(0.f, 0.f);
for (int p0 = 0; p0 < np; p0 += V1A_NB) {
float2 u[V1A_NB];
#pragma unroll
for (int i = 0; i < V1A_NB; i++)
u[i] = p0 + i < np ? __ldcg(reinterpret_cast<const float2*>(in + (size_t)(p0 + i) * (L * QKV))) : make_float2(0.f, 0.f);
#pragma unroll
for (int i = 0; i < V1A_NB; i++) {
v.x += u[i].x;
v.y += u[i].y;
}
}
const __nv_bfloat162 hb = __floats2bfloat162_rn(v.x, v.y);
float x0 = __bfloat162float(hb.x), x1 = __bfloat162float(hb.y);
unsigned char* xs = sm + OFF_XS;
if (warp == 3) {
*reinterpret_cast<__nv_bfloat162*>(xs + 192 + 4 * lane) = hb;
} else {
if (warp < 2) {
float ss = x0 * x0 + x1 * x1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float rr = rsqrtf(ss / HD + 1e-5f);
x0 *= rr;
x1 *= rr;
if (A.rope) {
const float sn = sn_pre, cs = cs_pre;
const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
x0 = y0;
x1 = y1;
}
}
const float sc = warp == 0 ? 1.f : (warp == 2 ? rvsc : rksc);
const uint16_t pk = (uint16_t)to_e4m3(x0 * sc) | ((uint16_t)to_e4m3(x1 * sc) << 8);
*reinterpret_cast<uint16_t*>(xs + warp * 64 + 2 * lane) = pk;
if (warp > 0 && (h & 7) == 0) {
const size_t dst = (size_t)(V1A_PRE ? cloc : A.cache_loc[r]) * (HKV * HD) + hk * HD;
reinterpret_cast<uint16_t*>((warp == 2 ? A.vc : A.kc) + dst)[lane] = pk;
}
}
}
__syncthreads();
V1T(2);
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (tid < (XB / 16) * CX) {
const int peer = tid / (XB / 16), pc = tid % (XB / 16);
const uint4 d = *reinterpret_cast<const uint4*>(sm + OFF_XS + pc * 16);
st_async16(mapa(sb + OFF_XR + r * XB + pc * 16, peer), d, mapa(bar_x, peer));
}
mbar_wait(bar_x, 0);
V1T(3);
const int jn0 = max(0, seq - k0);
for (int i = tid; i < (nk - jn0) * 8; i += NT) {
const int j = jn0 + (i >> 3), part = i & 7, t = k0 + j - seq;
*reinterpret_cast<uint4*>(sm + (part < 4 ? OFF_K : OFF_V) + kv_at(j, (part & 3) * 16)) =
*reinterpret_cast<const uint4*>(sm + OFF_XR + t * XB + (part < 4 ? 64 : 128) + (part & 3) * 16);
}
cp_wait_all();
__syncthreads();
V1T(4);
float* red = reinterpret_cast<float*>(sm + OFF_RED);
constexpr int MT = (KCAP / 8 + 7) / 8;
float s[MT][2];
const int ntile = (nk + 7) >> 3;
{
const uint32_t krow = sb + OFF_K + g * 64;
const uint32_t kc0 = kv_at(g, 4 * q) - g * 64, kc1 = kv_at(g, 16 + 4 * q) - g * 64;
const uint32_t kc2 = kv_at(g, 32 + 4 * q) - g * 64, kc3 = kv_at(g, 48 + 4 * q) - g * 64;
const uint32_t qa = sb + OFF_XR + g * XB;
const uint32_t a00 = lds_u32(qa + 4 * q), a02 = lds_u32(qa + 16 + 4 * q);
const uint32_t a10 = lds_u32(qa + 32 + 4 * q), a12 = lds_u32(qa + 48 + 4 * q);
float m = -INFINITY;
const uint32_t q0l = e4m3x2_to_f16x2(a00), q0h = e4m3x2_to_f16x2(a00 >> 16), q2l = e4m3x2_to_f16x2(a02),
q2h = e4m3x2_to_f16x2(a02 >> 16), q4l = e4m3x2_to_f16x2(a10), q4h = e4m3x2_to_f16x2(a10 >> 16),
q6l = e4m3x2_to_f16x2(a12), q6h = e4m3x2_to_f16x2(a12 >> 16);
{
const int jhi = min(nk, seq + g - k0 + 1), jlo = A.window ? seq + g - A.window - k0 : (-2147483647 - 1);
float c2[MT][2];
#pragma unroll
for (int i = 0; i < MT; i++) {
c2[i][0] = c2[i][1] = 0.f;
if (V1A_SQ == 2 || i < MT - 1 || warp + 8 * i < ntile) {
const uint32_t kb = krow + (warp + 8 * i) * 512;
const uint32_t b0 = lds_u32(kb + kc0), b1 = lds_u32(kb + kc1), b2 = lds_u32(kb + kc2), b3 = lds_u32(kb + kc3);
float r1[4] = {0.f, 0.f, 0.f, 0.f}, r2[4] = {0.f, 0.f, 0.f, 0.f};
mma_f16(r1, q0l, 0u, q2l, 0u, e4m3x2_to_f16x2(b0), e4m3x2_to_f16x2(b1));
mma_f16(r1, q0h, 0u, q2h, 0u, e4m3x2_to_f16x2(b0 >> 16), e4m3x2_to_f16x2(b1 >> 16));
mma_f16(r2, q4l, 0u, q6l, 0u, e4m3x2_to_f16x2(b2), e4m3x2_to_f16x2(b3));
mma_f16(r2, q4h, 0u, q6h, 0u, e4m3x2_to_f16x2(b2 >> 16), e4m3x2_to_f16x2(b3 >> 16));
#pragma unroll
for (int e = 0; e < 2; e++) {
c2[i][e] += r1[e];
c2[i][e] += r2[e];
}
}
}
#pragma unroll
for (int i = 0; i < MT; i++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int j = (warp + 8 * i) * 8 + 2 * q + e;
s[i][e] = j < jhi && j > jlo ? c2[i][e] * A.scale_log2 : -INFINITY;
m = fmaxf(m, s[i][e]);
}
}
m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
if (q == 0) red[warp * L + g] = m;
}
__syncthreads();
V1T(5);
float M = -INFINITY;
#pragma unroll
for (int w = 0; w < 8; w++) M = fmaxf(M, red[w * L + g]);
{
__half* Pr = reinterpret_cast<__half*>(sm + OFF_P) + g * PROW;
float l = 0.f;
#pragma unroll
for (int i = 0; i < MT; i++) {
const int tile = warp + 8 * i;
if (tile < ntile) {
const float p0 = M == -INFINITY ? 0.f : exp2f(s[i][0] - M), p1 = M == -INFINITY ? 0.f : exp2f(s[i][1] - M);
const __half2 ph = __floats2half2_rn(p0, p1);
*reinterpret_cast<__half2*>(Pr + tile * 8 + 2 * q) = ph;
l += __low2float(ph) + __high2float(ph);
}
}
l += __shfl_xor_sync(0xffffffffu, l, 1);
l += __shfl_xor_sync(0xffffffffu, l, 2);
if (q == 0) red[64 + warp * L + g] = l;
}
__syncthreads();
V1T(6);
float* st = reinterpret_cast<float*>(sm + OFF_ST);
if (warp == 0 && q == 0) {
float l = 0.f;
#pragma unroll
for (int w = 0; w < 8; w++) l += red[64 + w * L + g];
st[g * PRB] = M;
st[g * PRB + 1] = l;
}
{
float cc[4] = {0.f, 0.f, 0.f, 0.f};
const int ksteps = (nk + 15) >> 4;
const uint32_t pa = sb + OFF_P + g * PROW * 2;
const int dim = 8 * warp + g;
const uint32_t vb = sb + OFF_V + kv_at(2 * q, dim);
#pragma unroll 4
for (int ks = 0; ks < ksteps; ks++) {
const int k = ks * 16 + 2 * q;
const uint32_t va = vb + ks * 1024;
const uint32_t b0 = e4m3x2_to_f16x2(lds_u8(va) | (lds_u8(va + 64) << 8));
const uint32_t b1 = e4m3x2_to_f16x2(lds_u8(va + 512) | (lds_u8(va + 576) << 8));
mma_f16(cc, lds_u32(pa + k * 2), 0u, lds_u32(pa + (k + 8) * 2), 0u, b0, b1);
}
st[g * PRB + 2 + 8 * warp + 2 * q] = cc[0];
st[g * PRB + 3 + 8 * warp + 2 * q] = cc[1];
}
__syncthreads();
V1T(7);
if (tid < CX * PRB / 4) {
const int peer = tid / (PRB / 4), pc = tid % (PRB / 4);
const uint4 d = *reinterpret_cast<const uint4*>(sm + OFF_ST + peer * PRB * 4 + pc * 16);
st_async16(mapa(sb + OFF_PR + (r * PRB) * 4 + pc * 16, peer), d, mapa(bar_p, peer));
}
if (warp != 0) return;
const __nv_bfloat162 gbm = *reinterpret_cast<const __nv_bfloat162*>(sm + OFF_XS + 192 + 4 * lane);
const float gd0 = 1.f + __expf(-__bfloat162float(gbm.x)), gd1 = 1.f + __expf(-__bfloat162float(gbm.y));
mbar_wait(bar_p, 0);
V1T(8);
{
const float* pr = reinterpret_cast<const float*>(sm + OFF_PR);
float Mx = -INFINITY;
#pragma unroll
for (int j = 0; j < CX; j++) Mx = fmaxf(Mx, pr[j * PRB]);
float den = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
for (int j = 0; j < CX; j++) {
const float* rw = pr + j * PRB;
const float m = rw[0];
const float w = exp2f(m - Mx);
den += w * rw[1];
o0 += w * rw[2 + 2 * lane];
o1 += w * rw[3 + 2 * lane];
}
const float sc = (V1A_PRE ? vsc : *A.v_scale) / den;
o0 *= sc;
o1 *= sc;
float ss = o0 * o0 + o1 * o1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float rn = rsqrtf(ss / HD + 1e-5f);
const __nv_bfloat162 gb = *reinterpret_cast<const __nv_bfloat162*>(sm + OFF_XS + 192 + 4 * lane);
const float g0 = __bfloat162float(gb.x), g1 = __bfloat162float(gb.y);
constexpr int ZS = HQ * HD + 8;
reinterpret_cast<__nv_bfloat162*>(A.z + (size_t)r * ZS + h * HD)[lane] =
__floats2bfloat162_rn(o0 * rn / (1.f + __expf(-g0)), o1 * rn / (1.f + __expf(-g1)));
}
V1T(9);
}

void v1a(torch::Tensor qkvp, int64_t nparts, torch::Tensor pos, torch::Tensor cache_loc, torch::Tensor inv_freq,
torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
torch::Tensor seq_lens, int64_t window, bool rope, double scale_log2, torch::Tensor z, torch::Tensor wpf) {
TORCH_CHECK(wpf.numel() * wpf.element_size() == (int64_t)NCTA * 131072, "v1a: o_pre's weights (16.8 MB)");
TORCH_CHECK(pos.size(0) == L && seq_lens.size(0) == 1 && qkvp.scalar_type() == torch::kFloat32 && nparts > 0 &&
z.numel() == L * (HQ * HD + (V1A_ZPS ? 8 : 0)) && z.scalar_type() == torch::kBFloat16,
"v1a: batch 1, 8 tokens (z rows padded with V1A_ZPS)");
static bool set = false;
if (!set) {
cudaFuncSetAttribute(v1a_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM + 128);
set = true;
}
V1aArgs a{qkvp.data_ptr<float>(), (int)nparts, (size_t)L * QKV, pos.data_ptr<int64_t>(), cache_loc.data_ptr<int64_t>(),
inv_freq.data_ptr<float>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
page_table.data_ptr<int>(), seq_lens.data_ptr<int>(), (int)window, rope ? 1 : 0, (float)scale_log2,
reinterpret_cast<__nv_bfloat16*>(z.data_ptr()), reinterpret_cast<const unsigned char*>(wpf.data_ptr())};
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(NCTA);
cfg.blockDim = dim3(NT);
cfg.dynamicSmemBytes = SMEM + 128;
cfg.stream = c10::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, v1a_kernel, a);
const cudaError_t e = cudaPeekAtLastError();
TORCH_CHECK(e == cudaSuccess, "v1a launch: ", cudaGetErrorString(e));
}
"""
okc_v1a1_CPP_SRC = r"""
void v1a(torch::Tensor qkvp, int64_t nparts, torch::Tensor pos, torch::Tensor cache_loc, torch::Tensor inv_freq,
				 torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
				 torch::Tensor seq_lens, int64_t window, bool rope, double scale_log2, torch::Tensor z, torch::Tensor wpf);
"""
okc_v1a1__ext = None
okc_v1a1_LEAN = '2'
def okc_v1a1_module():
	global okc_v1a1__ext
	if okc_v1a1__ext is None:
		okc_v1a1__ext = load_inline(name='okc_v1a1' + {'0': '', '1': 'ln', '2': 'ln2'}[okc_v1a1_LEAN] + 'zp' + '', cpp_sources=okc_v1a1_CPP_SRC, cuda_sources=okc_v1a1_CUDA_SRC, functions=['v1a'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', *['-DV1A_LU=1', '-DV1A_NB=8', '-DV1A_NK=1'], *['-DV1A_SQ=3', '-DV1A_MG=1'], *['-DV1A_ZPS=1'], *''.split()])
	return okc_v1a1__ext

# ---- moe_w5.py as okc_moe_w5
def okc_moe_w5__wgmma_src():
	out = [r"""template <int N, bool ACC> __device__ __forceinline__ void wgmma_rs2(float* d, const uint32_t* a, uint64_t desc);"""]
	for n in range(8, 104, 8):
		nd = n // 2
		regs = ','.join((f'%{i}' for i in range(nd)))
		outs = ', '.join((f'"+f"(d[{i}])' for i in range(nd)))
		for acc in (0, 1):
			out.append(f"""template <> __device__ __forceinline__ void wgmma_rs2<{n}, {('true' if acc else 'false')}>(float* d, const uint32_t* a, uint64_t desc) {{\n  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, {acc}, 1, 1, 0;\\n"\n      : {outs}\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}}""")
	out.append(r"""template <int N> __device__ __forceinline__ void wgmma_rs2p(float* d, const uint32_t* a, uint64_t desc, int sd);""")
	for n in range(8, 104, 8):
		nd = n // 2
		regs = ','.join((f'%{i}' for i in range(nd)))
		outs = ', '.join((f'"+f"(d[{i}])' for i in range(nd)))
		out.append(f'template <> __device__ __forceinline__ void wgmma_rs2p<{n}>(float* d, const uint32_t* a, uint64_t desc, int sd) {{\n  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 5}, 0;\\n"\n      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, p, 1, 1, 0;\\n}}\\n"\n      : {outs}\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));\n}}')
	out.append(r"""""")
	out.append('#if W5_MPAIR && !W5_SAMEX')
	out.append(r"""template <int N> __device__ __forceinline__ void wgmma_rs_pair(float* d, const uint32_t* a, uint64_t desc, int nt);""")
	for hi, lo in ((16, 8), (32, 24), (64, 48)):
		nd = hi // 2
		outs = ', '.join((f'"+f"(d[{i}])' for i in range(nd)))
		ins = ', '.join([*(f'"r"(a[{i}])' for i in range(16)), *(f'"l"(desc + {2 * j})' for j in range(4)), '"r"(nt)'])
		lines = ['{', '.reg .pred small;', f'setp.le.s32 small, %{nd + 20}, {lo // 8};', '@small bra.uni MP_SMALL;']
		for n in (hi, lo):
			if n == lo:
				lines.extend(['bra.uni MP_END;', 'MP_SMALL:'])
			regs = ','.join((f'%{i}' for i in range(n // 2)))
			for j in range(4):
				av = ','.join((f'%{nd + 4 * j + i}' for i in range(4)))
				lines.append(f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{av}}}, %{nd + 16 + j}, 1, 1, 1, 0;')
			lines.append('PAIR_COMMIT')
		lines.extend(['MP_END:', '}'])
		literal = ''.join(('" W5_PAIR_COMMIT "' if line == 'PAIR_COMMIT' else line + '\\n' for line in lines))
		out.append(f'template <> __device__ __forceinline__ void wgmma_rs_pair<{hi}>(float* d, const uint32_t* a, uint64_t desc, int nt) {{\n  asm volatile("{literal}" : {outs} : {ins});\n}}')
	out.append('#endif')
	out.append('#if W5_MPAIR_DESC && W5_MPAIR && !W5_SAMEX')
	out.append(r"""template <int N, uint32_t DH> __device__ __forceinline__ void wgmma_rs_pair_low(float* d, const uint32_t* a, uint32_t desc, int nt);""")
	for hi, lo in ((16, 8), (32, 24), (64, 48)):
		nd = hi // 2
		outs = ', '.join((f'"+f"(d[{i}])' for i in range(nd)))
		ins = ', '.join([*(f'"r"(a[{i}])' for i in range(16)), '"r"(desc)', '"r"(nt)'])
		for dh in (1073742080, 1073741888):
			seq = ['{', '.reg .pred small;', '.reg .b64 md;', f'setp.le.s32 small, %{nd + 17}, {lo // 8};', '@small bra.uni MP_SMALL;']
			for n in (hi, lo):
				if n == lo:
					seq += ['bra.uni MP_END;', 'MP_SMALL:']
				seq.append(f'mov.b64 md, {{%{nd + 16}, 0x{dh:08x}}};')
				regs = ','.join((f'%{i}' for i in range(n // 2)))
				for j in range(4):
					if j:
						seq.append('add.u64 md, md, 2;')
					av = ','.join((f'%{nd + 4 * j + i}' for i in range(4)))
					seq.append(f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{av}}}, md, 1, 1, 1, 0;')
				seq.append('PAIR_COMMIT')
			seq += ['MP_END:', '}']
			seq_literal = ''.join(('" W5_PAIR_COMMIT "' if line == 'PAIR_COMMIT' else line + '\\n' for line in seq))
			lines = ['{', '.reg .pred small;', '.reg .b32 dl;', '.reg .b64 md<4>;']
			for j in range(4):
				lines += [f'add.u32 dl, %{nd + 16}, {2 * j};', f'mov.b64 md{j}, {{dl, 0x{dh:08x}}};']
			lines += [f'setp.le.s32 small, %{nd + 17}, {lo // 8};', '@small bra.uni MP_SMALL;']
			for n in (hi, lo):
				if n == lo:
					lines += ['bra.uni MP_END;', 'MP_SMALL:']
				regs = ','.join((f'%{i}' for i in range(n // 2)))
				for j in range(4):
					av = ','.join((f'%{nd + 4 * j + i}' for i in range(4)))
					lines.append(f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{av}}}, md{j}, 1, 1, 1, 0;')
				lines.append('PAIR_COMMIT')
			lines += ['MP_END:', '}']
			literal = ''.join(('" W5_PAIR_COMMIT "' if line == 'PAIR_COMMIT' else line + '\\n' for line in lines))
			out.append(f'template <> __device__ __forceinline__ void wgmma_rs_pair_low<{hi}, 0x{dh:08x}u>(float* d, const uint32_t* a, uint32_t desc, int nt) {{\n#if W5_MPAIR_DESC == 2\n  asm volatile("{seq_literal}" : {outs} : {ins});\n#else\n  asm volatile("{literal}" : {outs} : {ins});\n#endif\n}}')
	out.append('#endif')
	return '\n'.join(out) + '\n'
okc_moe_w5_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cstdint>
#include <cstring>
#include <type_traits>

#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
""" + _H20 + r"""

constexpr int D = 4096, NE = 32, TOPK = 8, KCH = D / 64;
constexpr int DONE = 4 * NE + 8, MAXG = 256, ORD = DONE + MAXG + 8;
#define W5_SC 4
#define W5_LST 0
#define W5_LAD 0
constexpr int SC = W5_SC, CHKP = KCH / SC, ST = W5_LST && !W5_LAD ? 2 : 12 / W5_SC;
#define W5_SPRE 0
#define W5_SPRE_NMAX 0
#define W5_RBASE 0
#ifndef W5_SPEX
#define W5_SPEX 0
#endif
#define W5_SPEX_SCALE 1
#ifndef W5_SPEX_TMA
#define W5_SPEX_TMA 0
#endif
#define W5_SPEX_POST 0
#ifndef W5_SPEX_META
#define W5_SPEX_META 0
#endif
#ifndef W5_SPEX_BPART
#define W5_SPEX_BPART 0
#endif
#define W5_DNTB 0
#if W5_SPEX_TMA
struct __align__(64) W5ScaleMaps { CUtensorMap maps[4]; };
#endif
#if W5_SPEX
struct W5Sparse {
	const uint4* records;
	const uint2* ranges;
	const uint32_t* items;
	const float* norm_weight;
	int scale8;
	uint32_t mask[48];
};
__device__ __forceinline__ bool w5_sparse_has(const W5Sparse& spx, int item) {
	return (spx.mask[item >> 5] >> (item & 31)) & 1u;
}
#endif
#define W5_STRIPE 0
constexpr int WCB = W5_SPEX_TMA ? 9216 : W5_SPEX ? 8960 : W5_RBASE == 10 ? 10240 : W5_RBASE >= 9 ? 9216 : W5_RBASE ? 10240 : W5_SPRE && !W5_SPRE_NMAX ? 8960 : 9216;
constexpr int WPAIR = W5_SPEX || (W5_SPRE && !W5_SPRE_NMAX) ? 1120 : 1152;
constexpr int WB = WCB * SC, SLOT = SC * (WCB + 64 * 128);
#define W5_XST 0
constexpr int XST = W5_XST ? W5_XST : ST;
constexpr int WSTEP = W5_LST ? 8 * (WCB + 32 * 128) : W5_XST ? WB : SLOT;
constexpr int XR_BYTES = SC * 64 * 128;
constexpr int RING_BYTES = W5_LAD ? 2 * WSTEP : W5_XST ? ST * WB + XST * XR_BYTES : ST * WSTEP;
constexpr int IPG1 = 32, IPG2 = 16, TG = 64;
constexpr int CWARPS = 16, THREADS = 640;
#define W5_WIDE 80
#define W5_XH (W5_WIDE != 0)
#define W5_WXP 0
constexpr int TGD = W5_WIDE ? 128 : 64;
__device__ __forceinline__ int w5_groups(int c, int tokg) {
	return W5_WIDE ? (c > W5_WIDE ? 1 + (c - W5_WIDE + tokg - 1) / tokg : c > 0) : (c + tokg - 1) / tokg;
}
#ifndef W5_SAMEX
#define W5_SAMEX 0
#endif
#ifndef W5_DTYPE
#define W5_DTYPE (W5_BPART && W5_SAMEX)
#endif
#define W5_FIN_B 4
__device__ __forceinline__ float4 w5_y_load4(const float* y, size_t off) {
	return __ldcg(reinterpret_cast<const float4*>(y + off));
}
#if W5_DTYPE
using DumpPair = uint32_t;
__device__ __forceinline__ DumpPair dump_pack(float2 v) {
	const __nv_bfloat162 p = __floats2bfloat162_rn(v.x, v.y);
	return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ float2 dump_unpack(uint32_t p) {
	return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p));
}
__device__ __forceinline__ void dump_ld4(const DumpPair* p, float2* v) {
	const uint4 a = __ldcg(reinterpret_cast<const uint4*>(p));
	v[0] = dump_unpack(a.x); v[1] = dump_unpack(a.y);
	v[2] = dump_unpack(a.z); v[3] = dump_unpack(a.w);
}
__device__ __forceinline__ void dump_ld2(const DumpPair* p, float2* v) {
	const uint2 a = __ldcg(reinterpret_cast<const uint2*>(p));
	v[0] = dump_unpack(a.x); v[1] = dump_unpack(a.y);
}
#else
using DumpPair = float2;
__device__ __forceinline__ DumpPair dump_pack(float2 v) { return v; }
#endif
__device__ __forceinline__ void dump_store(DumpPair* dst, float x, float y) {
	__stcg(dst, dump_pack(make_float2(x,y)));
}
constexpr int DUMP_LINES = sizeof(DumpPair);
constexpr int DUMP_FLOAT4S = 128 * sizeof(DumpPair) / 16;
constexpr int EPS = 132;
#define W5_L2F 2048
#define W5_L2F_TMAX 256
#define W5_L2F_NT 512
__device__ const uint8_t* g_w5l2f = nullptr;
__device__ int g_w5l2fq[3];
#define W5_EB 1
#define W5_EF 1
#define W5_SX_LDP (W5_SPEX ? 80 : 0)
#define W5_SX_LDM 3
#define W5_XGATE 1
#define W5_GRDY 0
#define W5_PGATE 0
#define W5_PRE 1
#define W5_XL 1
#ifndef W5_SITC0
#define W5_SITC0 0
#endif
#define W5_W0L 0
#ifndef W5_EF2
#define W5_EF2 0
#endif
#ifndef W5_ZACC
#define W5_ZACC W5_DTYPE
#endif
#define W5_ONEV 0
#define W5_WREL 1
#define W5_PKW 0
#define W5_PKG 4
#define W5_PK_WIDE 0
#define W5_PKN 0
#define W5_GUF 0
#define W5_SGU 0
#define W5_SGU_PAD 0
#define W5_DY 0
#define W5_GU_RCP(x) __frcp_rn(x)
#define W5_FENCE_PX() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define W5_NOSTREAM 0
#define W5_SSD 1
constexpr size_t SSD_OFF = (size_t)256 * 64 * 128 * 2 - 40960;
#ifndef W5_PDH
#define W5_PDH 0
#endif
#define W5_B2 1
#ifndef W5_RDL
#define W5_RDL 0
#endif
#ifndef W5_TAIL
#define W5_TAIL 0
#endif
#ifndef W5_LQF
#define W5_LQF 0
#endif
#ifndef W5_TAILR
#define W5_TAILR 0
#endif
#define W5_EPI 1

""" + _H27 + r"""
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t* a) {
	constexpr uint32_t M = 0x81C081C0u;
	a[0] = bmul(q & M, sg);
	a[1] = bmul(__funnelshift_l(q, q, 13) & M, sg8);
	a[2] = bmul(__funnelshift_l(q, q, 10) & M, sg);
	uint32_t t;
	asm("{.reg .b32 m;\n and.b32 m, %1, 0x001B001B;\n mul.lo.u32 m, m, 0x1084;\n and.b32 %0, m, 0x81C081C0;}" : "=r"(t) : "r"(q));
	a[3] = bmul(t, sg8);
}
__device__ __forceinline__ uint32_t scale_pair(uint32_t word, uint32_t sel) {
	return (__byte_perm(word, 0u, sel) << 4) + 0x73007300u;
}
""" + _H22 + r"""
""" + _H21 + r"""
__device__ __forceinline__ uint32_t word_of(const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }
""" + _H5 + r"""
""" + _H18 + r"""
template <int N> __device__ __forceinline__ void wg_waitn() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
""" + _H13 + r"""
""" + _H9 + r"""
__device__ __forceinline__ void mbar_arrive_n(uint32_t a, uint32_t n) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(n) : "memory");
}
""" + _H12 + r"""
__device__ int g_w5wd[4];
__device__ volatile int* g_w5prog;
#define PROG(i, v) do {} while (0)
__device__ volatile int* g_w5wdp;
__device__ __forceinline__ void mbar_wait(uint32_t a, int parity, int where = 0) {
	asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
							 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ size_t xl_off(int kc, int r, int RP) {
	return ((((size_t)(kc >> 2) * (RP >> 3) + (r >> 3)) * 4 + (kc & 3)) * 8 + (r & 7)) * 64;
}
__device__ __forceinline__ size_t xw_off(int kc, int r, int RP, int rb, int nt) {
	return (((size_t)(kc >> 2) * (RP >> 3) + (rb >> 3)) * 4 + ((kc >> 1) & 1) * 2 * nt + ((r - rb) >> 3) * 2 + (kc & 1)) * 512 +
				 (r & 7) * 64;
}
""" + _H17 + r"""
""" + _H29 + r"""
""" + _H0 + r"""
""" + _H24 + r"""
""" + okc_moe_w5__wgmma_src() + (r"""
__device__ long long g_w5tr[132][26][6];
#define W5_PST(K, J)
#ifndef W5_MR
#define W5_MR 0
#endif
#ifndef W5_MRP
#define W5_MRP 56
#endif
#if W5_MR
static_assert(4 * W5_MR + W5_MRP <= 480, "W5 register redistribution exceeds its CTA pool");
#endif
#ifndef W5_GLU
#define W5_GLU 0
#endif
#ifndef W5_LDP
#define W5_LDP 0
#endif
#define W5_PRBD 0
#define W5_STGN 2
constexpr int STGA = W5_STGN > 0 ? W5_STGN : 1;
#define W5_STGW 0
constexpr int STGR = W5_STGW ? 11 : 3;
__device__ long long g_w5stg[132][STGA][STGR][16];

constexpr int TICKET_HDR = DONE + MAXG, KSF = DONE + MAXG + 1, RDY = DONE + MAXG + 2, RDYC = DONE + MAXG + 3;
#define W5_ISC_IP 3
""" + _H30 + r"""
struct PlanHdr { int cnt, off, ord, i1, i2, n0, n1, n2, ksf, i2s, ps; };
__device__ __forceinline__ PlanHdr plan_header_vals(int cnt, int lane, int tokg, int ipg1, int ipg2, int pick_wr) {
	int k = cnt * 32 + 31 - lane;
#pragma unroll
	for (int size = 2; size <= 32; size <<= 1)
#pragma unroll
		for (int stride = size >> 1; stride > 0; stride >>= 1) {
			const int o = __shfl_xor_sync(0xffffffffu, k, stride);
			k = (((lane & stride) == 0) == ((lane & size) == 0)) ? min(k, o) : max(k, o);
		}
	k = __shfl_sync(0xffffffffu, k, 31 - lane);
	PlanHdr h;
	if (tokg == 64) {
		const int n = __popc(__ballot_sync(0xffffffffu, cnt > 0));
		k = __shfl_sync(0xffffffffu, k, lane >= n ? lane : (lane & 1) ? n - 1 - (lane >> 1) : lane >> 1);
	}
	const int le = 31 - (k & 31);
	const int pad = pick_wr ? (cnt + 7) & ~7 : cnt;
	const int groups = w5_groups(k >> 5, tokg);
	const int own2 = groups * ipg2;
	int i0 = pad, i1 = groups * ipg1, i2 = own2;
#pragma unroll
	for (int o = 1; o < 32; o <<= 1) {
		const int v0 = __shfl_up_sync(0xffffffffu, i0, o), v1 = __shfl_up_sync(0xffffffffu, i1, o);
		const int v2 = __shfl_up_sync(0xffffffffu, i2, o);
		if (lane >= o) { i0 += v0; i1 += v1; i2 += v2; }
	}
	h.cnt = cnt;
	h.off = i0 - pad;
	h.ord = le;
	h.i1 = i1 - groups * ipg1;
	h.i2 = i2 - own2;
	h.n0 = __shfl_sync(0xffffffffu, i0, 31);
	h.n1 = __shfl_sync(0xffffffffu, i1, 31);
	h.n2 = __shfl_sync(0xffffffffu, i2, 31);
	h.ksf = 0;
	return h;
}
""" + _H23 + r"""

#ifndef W5_ROWS
#define W5_ROWS 0
#endif
#if W5_ROWS && W5_SAMEX
static_assert(W5_ROWS == 2 || W5_ROWS == 4, "W5_ROWS: 2 or 4 row blocks a warp");
__device__ __forceinline__ void w5r_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void w5r_ldm(uint32_t* b, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
}
template <int MB>
__device__ __forceinline__ void w5_rows_math(float* acc, const unsigned char* ring, uint32_t full, uint32_t empty,
uint32_t we, int n, int nst, int itemk) {
const int warp = __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0), lane = threadIdx.x & 31;
const uint32_t sb = uint32_t(__cvta_generic_to_shared(ring));
#pragma unroll
for (int j = 0; j < 4 * MB; ++j) acc[j] = 0.f;
int u = n % ST, ph = (n / ST) & 1;
#pragma unroll 1
for (int st = 0; st < nst; ++st) {
mbar_wait(full + 8 * u, ph, 5);
const uint32_t xbase = sb + u * SLOT + WB;
#pragma unroll
for (int c = 0; c < SC; ++c) {
uint4 q[MB];
uint32_t sf[MB];
#pragma unroll
for (int r = 0; r < MB; ++r) {
const int vw = warp * MB + r, pair = 2 * (vw >> 2) + (vw & 1), half = (vw & 3) >> 1;
const unsigned char* p = ring + u * SLOT + c * WCB + pair * WPAIR;
q[r] = *reinterpret_cast<const uint4*>(p + half * 512 + lane * 16);
sf[r] = scale_pair(*reinterpret_cast<const uint16_t*>(p + 1024 + half * 64 + lane * 2), 0x4140u);
}
if (c == SC - 1) {
__syncwarp();
if (lane == 0) mbar_arrive_n(we + 8 * u, MB);
}
uint32_t bf[8];
const uint32_t off = xbase + c * 1024 + (lane & 7) * 128;
w5r_ldm(bf, off + (((lane >> 3) * 16) ^ ((lane & 7) * 16)));
w5r_ldm(bf + 4, off + ((64 + (lane >> 3) * 16) ^ ((lane & 7) * 16)));
uint32_t all[4][MB][4];
#pragma unroll
for (int j = 0; j < 4; ++j) {
#pragma unroll
for (int r = 0; r < MB; ++r) dequant(word_of(q[r], j), half_lo(sf[r]), half_hi(sf[r]), all[j][r]);
}
#pragma unroll
for (int j = 0; j < 4; ++j) {
#pragma unroll
for (int r = 0; r < MB; ++r) w5r_mma(acc + 4 * r, all[j][r], bf[2 * j], bf[2 * j + 1]);
}
}
__syncwarp();
if (lane == 0) mbar_arrive_n(empty + 8 * u, MB);
if (++u == ST) {
u = 0;
ph ^= 1;
}
}
}
#endif
struct Item {
int e, rb, rbase, m, gid, part, sid;
bool gated;
};
#define W5_DQ 2
constexpr int DQ = W5_DQ;

#if W5_TAIL
#if W5_SPEX == 2
template <int XS, bool SX>
__device__ __forceinline__ void w5_sparse_tail(const Item it, const DumpPair* dump,
const __nv_bfloat16* inter_k, int RP,
const W5Sparse& spx, int ct) {
const int block = it.e * 16 + it.rb;
if (w5_sparse_has(spx, 1024 + block)) {
const int rowbase = 262144 + block * 256;
const uint32_t begin = __ldg(spx.ranges + rowbase).x;
const uint32_t end = __ldg(spx.ranges + rowbase + 255).y;
#pragma unroll 1
for (uint32_t first = begin; first < end;) {
const uint4 head = __ldg(spx.records + first);
const int row = head.w;
const uint2 range = __ldg(spx.ranges + rowbase + row);
const int lc = (row >> 5) * 16 + ((row >> 4) & 1) * 8 + (row & 7);
#pragma unroll 1
for (int tok = ct; tok < it.m; tok += 512) {
const int r = it.rbase + tok;
uint32_t* dst = const_cast<DumpPair*>(dump) + tok * 128 + lc;
const uint32_t original = __ldcg(dst), shift = ((row >> 3) & 1) * 16;
float value = __uint_as_float(((original >> shift) & 0xffffu) << 16);
#pragma unroll 1
for (uint32_t idx = range.x; idx < range.y; ++idx) {
const uint4 ex = __ldg(spx.records + idx);
const int kbase = ex.z & 65535;
if (it.part >= 0 && ((kbase >= 2048) != (it.part > 0))) continue;
const uint32_t sbf = ((ex.z >> 16) << 4) + (XS == 1 && SX ? 0x7180u : 0x7300u);
const int kc = kbase >> 6;
const size_t xo = XS == 1 && W5_XH && it.m > TG ? xw_off(kc, r, RP, it.rbase, (it.m + 7) >> 3) :
XS == 1 && W5_XL ? xl_off(kc, r, RP) : ((size_t)kc * RP + r) * 64;
float correction = 0.f;
#pragma unroll 1
for (int j = 0; j < 16; ++j) {
const uint32_t code = ((j < 8 ? ex.x : ex.y) >> (4 * (j & 7))) & 15;
const uint32_t bits = ((code & 8) << 12) | ((code & 7) << 6);
const uint16_t wb = bmul(bits | (bits << 16), sbf | (sbf << 16));
const float weight = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&wb));
const int pos = wg_pos((kbase & 63) + j);
const int xp = (((pos >> 3) ^ (r & 7)) << 3) + (pos & 7);
correction = fmaf(weight, __bfloat162float(__ldg(inter_k + xo + xp)), correction);
}
value += correction;
}
const __nv_bfloat16 corrected = __float2bfloat16_rn(value);
const uint32_t bits = *reinterpret_cast<const uint16_t*>(&corrected);
__stcg(dst, (original & ~(0xffffu << shift)) | (bits << shift));
}
first = range.y;
}
__threadfence_block();
bar_sync(2, 512);
}
}
#endif
__device__ __forceinline__ void w5_tail_down(const Item it, const DumpPair* dump, float* __restrict__ y, DumpPair* __restrict__ scr,
int* __restrict__ sctl, const __nv_bfloat16* __restrict__ post_w, float gsc,
int ct, int* s_flag) {
const int lane = ct & 31, cw = ct >> 5;
const DumpPair* add = nullptr;
if (it.part >= 0) {
int* const cnt = sctl + it.sid;
int* const flag = sctl + MAXG + it.sid;
DumpPair* const sp = scr + (size_t)it.sid * TGD * 128;
if (ct == 0) {
int old;
asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
*s_flag = old;
}
bar_sync(2, 512);
if (*s_flag == 0) {
#pragma unroll 1
for (int i = ct; i < it.m * DUMP_FLOAT4S; i += 512)
__stcg(reinterpret_cast<float4*>(sp) + i, __ldcg(reinterpret_cast<const float4*>(dump) + i));
bar_sync(2, 512);
if (ct == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flag), "r"(1) : "memory");
const char* base = reinterpret_cast<const char*>(dump);
#pragma unroll 1
for (int i = ct; i < ((it.m + 7) & ~7) * DUMP_LINES; i += 512) asm volatile("discard.global.L2 [%0], 128;" :: "l"(base + i * 128) : "memory");
return;
}
if (ct == 0) {
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
if (v) break;
__nanosleep(32);
}
*cnt = 0;
*flag = 0;
}
bar_sync(2, 512);
add = sp;
}
auto ld4 = [&](int tok, int lc, float2* v) {
dump_ld4(dump + tok * 128 + lc, v);
if (add) {
float2 b[4]; dump_ld4(add + tok * 128 + lc, b);
#pragma unroll
for (int j = 0; j < 4; j++) { v[j].x += b[j].x; v[j].y += b[j].y; }
}
};
const int ob = it.rb * 256;
float pw[8];
{
const uint4 p = *reinterpret_cast<const uint4*>(post_w + ob + 8 * lane);
const uint32_t pp[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pp[i]));
pw[2 * i] = 1.f + f.x;
pw[2 * i + 1] = 1.f + f.y;
}
}
const int row0 = 8 * lane, pr = row0 >> 5, hf = (row0 >> 4) & 1, w8 = (row0 >> 3) & 1;
const int lc0 = pr * 16 + hf * 8;
#pragma unroll 1
for (int tok = cw; tok < it.m; tok += CWARPS) {
float2 d[8];
ld4(tok, lc0, d);
ld4(tok, lc0 + 4, d + 4);
float v[8];
#pragma unroll
for (int c = 0; c < 8; c++) v[c] = (w8 ? d[c].y : d[c].x) * gsc;
float* yr = y + (size_t)(it.rbase + tok) * D + ob + row0;
*reinterpret_cast<float4*>(yr) = make_float4(v[0], v[1], v[2], v[3]);
*reinterpret_cast<float4*>(yr + 4) = make_float4(v[4], v[5], v[6], v[7]);
float p = 0.f;
#pragma unroll
for (int c = 0; c < 8; c++) p += (v[c] * pw[c]) * (v[c] * pw[c]);
#pragma unroll
for (int o = 16; o; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
if (lane == 0) reinterpret_cast<float*>(scr)[SSD_OFF + (size_t)(it.rbase + tok) * 16 + it.rb] = p;
}
bar_sync(2, 512);
{
const int lines = ((it.m + 7) & ~7) * DUMP_LINES;
const char* base = reinterpret_cast<const char*>(dump);
#pragma unroll 1
for (int i = ct; i < lines; i += 512) asm volatile("discard.global.L2 [%0], 128;" :: "l"(base + i * 128) : "memory");
if (add) {
const char* pb = reinterpret_cast<const char*>(add);
#pragma unroll 1
for (int i = ct; i < lines; i += 512) asm volatile("discard.global.L2 [%0], 128;" :: "l"(pb + i * 128) : "memory");
}
}
}
#endif

template <int XS
#if W5_SPEX
, bool SX = true
#endif
>
__global__ void __launch_bounds__(THREADS, 1) w5_kernel(
const uint8_t* __restrict__ W13c, const float* __restrict__ G13, const uint8_t* __restrict__ W2c,
const float* __restrict__ G2, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* inter_k, int RP, int* plan,
float* __restrict__ y, float* __restrict__ ss, const __nv_bfloat16* __restrict__ post_w, DumpPair* __restrict__ scr,
int* __restrict__ sctl, int nsplit, DumpPair* __restrict__ dscr, const InScatter isc
#if W5_SPEX
, const __grid_constant__ W5Sparse spx
#endif
#if W5_SPEX_TMA
, const __grid_constant__ W5ScaleMaps sx_maps
#endif
) {
constexpr int PH = 0;
PDL_TRIGGER();
constexpr int WIDE = XS == 1 ? W5_WIDE : 0;
#if W5_SPEX
static_assert(!W5_RBASE && !W5_SPRE && !W5_PKW && !W5_LAD && !W5_LST && !W5_XST && W5_SC == 4 &&
W5_WREL == 1 && !W5_GUF && !W5_SGU && !W5_DY && W5_PKG == 4 && W5_EPI && !W5_NOSTREAM,
"sparse scales preserve the ordinary producer and helper protocol");
static_assert(W5_SPEX == 1 || !W5_DTYPE || W5_SPEX_BPART,
"BF16 sparse partials need the paired-half correction path");
static_assert(!W5_SPEX_BPART || (W5_SPEX == 2 && W5_DTYPE == 1 && !W5_SAMEX),
"compact sparse partials are a verify16 BF16 dump specialization");
constexpr bool spex_scale8 = XS == 1 && SX;
static_assert(W5_SPEX == 2, "launch metadata uses the helper-corrected sparse format");
#endif
#if W5_SPEX_TMA
static_assert(W5_SPEX == 2 && !W5_STRIPE, "scale tensor maps use the helper-corrected compact format");
#endif
extern __shared__ __align__(128) unsigned char smem_raw[];
__shared__ __align__(8) uint64_t s_bar[2 * ST + 2 * DQ + (W5_WREL == 1 ? ST : W5_WREL == 2 ? 2 * ST * SC : 0)];
__shared__ Item s_eit[DQ];
__shared__ int s_old;
#if W5_TAIL
__shared__ int s_old2;
#endif
#if W5_TAILR
__shared__ int s_tail;
#endif
__shared__ Item s_it[ST];
__shared__ int s_item[ST];
__shared__ int s_cnt[NE], s_off[NE], s_i1[NE + 1], s_i2[NE + 1], s_ord[NE];
__shared__ uint8_t s_gp[MAXG];
__shared__ int s_eend;
__shared__ __align__(8) uint64_t s_xbar;
__shared__ int s_fc, s_edone;

const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const uint32_t sb0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
const uint32_t sb = (sb0 + 1023) & ~1023u;
unsigned char* ring = smem_raw + (sb - sb0);
const uint32_t full0 = static_cast<uint32_t>(__cvta_generic_to_shared(s_bar)), empty0 = full0 + 8 * ST,
dfull0 = full0 + 16 * ST, dfree0 = dfull0 + 8 * DQ, wempty0 = dfree0 + 8 * DQ,
wfull0 = wempty0 + 8 * ST * SC;
DumpPair* const dump0 = dscr + (size_t)blockIdx.x * DQ * TGD * 128;
if (tid == 0) {
for (int s = 0; s < ST; s++) {
mbar_init(full0 + 8 * s, 1);
mbar_init(empty0 + 8 * s, CWARPS);
mbar_init(wempty0 + 8 * s, CWARPS);
for (int j = 0; W5_WREL == 2 && j < SC; j++) {
mbar_init(wempty0 + 8 * (s * SC + j), CWARPS);
mbar_init(wfull0 + 8 * (s * SC + j), 1);
}
}
for (int e = 0; e < DQ; e++) {
mbar_init(dfull0 + 8 * e, CWARPS);
mbar_init(dfree0 + 8 * e, 1);
}
if (XS == 1) mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&s_xbar)), 1);

s_eend = 0x7fffffff;
#if W5_TAILR
s_tail = 0;
#endif
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
constexpr int IP = W5_ISC_IP;
uint4 ipa[IP];
int ile = NE, irk = -1;
float iwt = 0.f;
auto isc_load = [&](int t) {
const int n8 = tid * 8, ls = *isc.local_start;
if (tid < TOPK) {
ile = (__ldcg(isc.ids + t * TOPK + tid) - ls) & 255;
irk = __ldcg(isc.rank + t * TOPK + tid);
iwt = __ldcg(isc.weights + t * TOPK + tid);
}
#pragma unroll
for (int qq = 0; qq < IP; qq++)
ipa[qq] = qq < isc.nparts ? __ldcg(reinterpret_cast<const uint4*>(isc.p + qq * isc.pstride + (size_t)t * isc.rstride + n8))
: make_uint4(0u, 0u, 0u, 0u);
};
#define W5_ISC_LOAD(T0) do { if ((T0) < isc.T) isc_load(T0); } while (0)
if (XS == 1 && PH != 2) {
if (isc.early) {
if (tid == 0) {
int v;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(plan + RDY) : "memory");
if (v) break;
__nanosleep(32);
}
if (atomicAdd(plan + RDYC, 1) == (int)gridDim.x - 1) {
plan[RDYC] = 0;
plan[RDY] = 0;
}
}
__syncthreads();
} else {
PDL_WAIT();
if (warp < CWARPS && (W5_W0L || warp != 0)) W5_ISC_LOAD((int)blockIdx.x);
}
if (warp == (W5_W0L ? CWARPS + 1 : 0)) {
const PlanHdr h = plan_header_vals(__ldcg(isc.fill + lane), lane, isc.tokg, isc.ipg1, isc.ipg2, isc.pick_wr);
s_cnt[lane] = h.cnt;
s_off[lane] = h.off;
s_i1[lane] = h.i1;
s_i2[lane] = h.i2;
s_ord[lane] = h.ord;
{
const int nx = __shfl_down_sync(0xffffffffu, h.i1, 1), g1 = (unsigned)(lane == 31 ? h.n1 : nx) / IPG1;
for (int g = (unsigned)h.i1 / IPG1; g < g1; g++) s_gp[g] = lane;
}
if (lane == 0) {
s_i1[NE] = h.n1;
s_i2[NE] = h.n2;
}
if (blockIdx.x == 0) {
plan_header_store(plan, h, lane);
if constexpr (PH == 1) { if (lane == 0) plan[4 * NE + 7] = 0; }
}
if (!W5_W0L && !isc.early) W5_ISC_LOAD((int)blockIdx.x);
}
} else {
PDL_WAIT();
if constexpr (PH == 2) asm volatile("fence.proxy.async.global;" ::: "memory");
if (tid < NE) {
s_cnt[tid] = __ldcg(plan + tid);
s_off[tid] = __ldcg(plan + NE + tid);
s_i1[tid] = __ldcg(plan + 2 * NE + 1 + tid);
s_i2[tid] = __ldcg(plan + 3 * NE + 2 + tid);
s_ord[tid] = __ldcg(plan + ORD + tid);
const int g1 = (unsigned)__ldcg(plan + 2 * NE + 2 + tid) / IPG1;
for (int g = (unsigned)s_i1[tid] / IPG1; g < g1; g++) s_gp[g] = tid;
}
if (tid == 0) {
s_i1[NE] = __ldcg(plan + 3 * NE + 1);
s_i2[NE] = __ldcg(plan + 4 * NE + 2);
}
}
if (threadIdx.x == 0) s_edone = 0;
__syncthreads();
int* const done = plan + DONE;
const int total1 = s_i1[NE], total = total1 + s_i2[NE];
const int nsp = PH == 1 ? 0 : min(nsplit, s_i2[NE]);
const int tickets = PH == 1 ? total1 : total + nsp;
auto decode = [&](int item, int* phg = nullptr, int* phd = nullptr) {
Item it;
it.part = -1;
it.sid = 0;
it.gated = PH ? PH == 1 : item < total1;
const int* io = it.gated ? s_i1 : s_i2;
if (!it.gated) item -= total1;
int p = 0;
static_assert(IPG1 == 32 && IPG2 == 16, "W5_B2 shifts");
const int sh = it.gated ? 5 : 4;
p = s_gp[item >> sh];
const int e = s_ord[p];
const int rel = item - io[p];
#if W5_SAMEX
const int ng = (io[p + 1] - io[p]) >> sh;
const int grp = rel % ng, rb = rel / ng;
const int gid = (io[p] >> sh) + grp;
#else
const int grp = rel >> sh, rb = rel & ((1 << sh) - 1);
const int gid = item >> sh;
#endif
it.e = e;
it.rb = rb;
(void)phg;
(void)phd;
const int left = s_cnt[e] - grp * TG;
it.m = WIDE && left <= WIDE ? left : min(TG, left);
it.rbase = s_off[e] + grp * TG;
it.gid = gid;
return it;
};

#if W5_MR
if (warp >= CWARPS) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(W5_MRP));
#endif
if (warp == CWARPS) {
if (lane != 0) return;
int* const ctr = plan + 4 * NE + (PH == 2 ? 7 : 3);
int n = 0;
int nxt = atomicAdd(ctr, 1);
uint64_t pol_ef;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
#if W5_EF2
const uint64_t pol_first = pol_ef;
uint64_t pol_keep;
asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_keep));
#endif
bool acts_ok = XS != 1 || PH == 2;
auto wait_acts = [&]() {
if (!isc.early) PDL_WAIT();
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(plan + 4 * NE + 6) : "memory");
if (v >= (int)gridDim.x) break;
__nanosleep(64);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
acts_ok = true;
};
#define W5_WAIT_X(IT) wait_acts()
int ph_g = 0, ph_d = 0;
for (;;) {
const int ticket = nxt + (PH == 2 ? total1 : 0);
PROG(1, ticket);
if (ticket >= tickets) {
PROG(2, 4);
const int slot = n % ST;
if (n >= ST) mbar_wait((W5_XST ? wempty0 : empty0) + 8 * slot, ((n / ST) - 1) & 1, 1);
s_item[slot] = -1;
mbar_arrive(full0 + 8 * slot);
break;
}
W5_PST(pk_tr, 0);
const int js = ticket - (total - nsp);
const int item = js < 0 ? ticket : total - nsp + (js >> 1);
Item it = decode(item, W5_PDH ? &ph_g : nullptr, W5_PDH ? &ph_d : nullptr);
if (js >= 0) {
it.part = js & 1;
it.sid = js >> 1;
}
W5_PST(pk_tr, 1);
const bool wide = WIDE && it.m > TG;
const int nst = (it.part < 0 ? CHKP : CHKP / 2) << wide, cs0 = (it.part > 0 ? CHKP / 2 : 0) << wide;
#if W5_EF2
pol_ef = s_cnt[it.e] > (WIDE ? WIDE : TG) ? pol_keep : pol_first;
#endif
#define W5_KC(c) (cs0 + (c))
bool ready = PH == 2 || (it.gated && acts_ok);
if (!it.gated && !acts_ok) wait_acts();
if (!ready && !it.gated && !W5_RDL) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + it.gid) : "memory");
if (v >= IPG1) {
asm volatile("fence.proxy.async.global;" ::: "memory");
ready = true;
}
}
W5_PST(pk_tr, 2);
#if W5_SPEX_TMA
constexpr int copy_wcb = WCB;
const int sx_row = it.e * (it.gated ? 32 : 16) + it.rb;
const CUtensorMap* sx_map = sx_maps.maps + (it.gated ? 0 : 2) + wide;
#elif W5_STRIPE
#elif W5_RBASE
#elif W5_SPRE && W5_SPRE_NMAX
#else
constexpr int copy_wcb = WCB;
const uint8_t* wsrc = (it.gated ? W13c : W2c) + ((size_t)it.e * (it.gated ? 32 : 16) + it.rb) * KCH * WCB;
#endif
const __nv_bfloat16* xsrc = (it.gated ? X : inter_k) + (size_t)it.rbase * 64;
const uint32_t xbytes = ((it.m + 7) >> 3) * 8 * 128;
const int n0 = n;
int pend = 0;
auto copy_x = [&](uint32_t sdst, int cs, uint32_t bar, int nn) {
if (W5_WREL && nn >= XST) {
mbar_wait(empty0 + 8 * (nn % XST), ((nn / XST) - 1) & 1, 2);
W5_FENCE_PX();
}
if (WIDE && wide && W5_XH)
bulk_g2s(sdst + WB, (it.gated ? X : inter_k) + xl_off((cs * 2) & ~3, it.rbase, RP) + (cs & 1) * xbytes, 2 * xbytes, bar);
else if (WIDE && wide && W5_WXP)
bulk_g2s(sdst + WB, (it.gated ? X : inter_k) + xl_off(cs * 2, it.rbase, RP), 2 * xbytes, bar);
else if (WIDE && wide) {
for (int t = 0; t < (it.m + 7) >> 3; t++)
bulk_g2s(sdst + WB + t * 2048, (it.gated ? X : inter_k) + xl_off(cs * 2, it.rbase + 8 * t, RP), 2048, bar);
} else if (XS == 1)
bulk_g2s(sdst + WB, (it.gated ? X : inter_k) + xl_off(cs * SC, it.rbase, RP), SC * xbytes, bar);
else
#pragma unroll
for (int j = 0; j < SC; j++)
bulk_g2s(sdst + WB + j * 8192, xsrc + (size_t)(cs * SC + j) * RP * 64, xbytes, bar);
};
for (int c = 0; c < nst; c++, n++) {
if (c == nst - 2) nxt = atomicAdd(ctr, 1);
const int slot = n % ST;
PROG(0, n);
PROG(2, 1);
if (n >= ST) {
mbar_wait((W5_WREL ? wempty0 : empty0) + 8 * slot, ((n / ST) - 1) & 1, 2);
W5_FENCE_PX();
}
PROG(2, 3);
if (!W5_SITC0 || c == 0) {
s_item[slot] = item;
s_it[slot] = it;
}
if (XS == 1 && PH != 2 && W5_XGATE && (W5_PGATE || !isc.early) && n == 0)
mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&s_xbar)), 0);
const uint32_t full = full0 + 8 * slot;
const uint32_t dst = sb + slot * WSTEP;
mbar_expect(full, (W5_NOSTREAM || W5_WREL == 2 ? xbytes : copy_wcb + xbytes) * (wide ? 2 : SC));
#if W5_NOSTREAM
#elif W5_SPEX_TMA
const int sx_z = sx_row * KCH + W5_KC(c) * (wide ? 2 : SC);
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %2, %3}], [%4], %5;"
:: "r"(dst), "l"(sx_map), "r"(0), "r"(sx_z), "r"(full), "l"(pol_ef) : "memory");
#elif W5_STRIPE
#elif W5_RBASE
#elif W5_SPRE && W5_SPRE_NMAX
#elif W5_LST
#elif W5_WREL == 2
#elif W5_EF
if (wide) bulk_g2s_ef(dst, wsrc + (size_t)W5_KC(c) * (WB / 2), WB / 2, full, pol_ef);
else bulk_g2s_ef(dst, wsrc + (size_t)W5_KC(c) * WB, WB, full, pol_ef);
#else
#endif
if (!ready) {
if (c < W5_PRE - 1) {
pend++;
continue;
}
PROG(2, 2);
if (it.gated) {
W5_WAIT_X(it);
} else {
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + it.gid) : "memory");
if (v >= IPG1) break;
__nanosleep(64);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
}
ready = true;
for (int p = 0; p < pend; p++) {
const int ps = (n0 + p) % ST;
copy_x(sb + ps * WSTEP, W5_KC(p), full0 + 8 * ps, n0 + p);
}
pend = 0;
}
copy_x(dst, W5_KC(c), full, n);
}
if (pend) {
if (it.gated) {
W5_WAIT_X(it);
} else {
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + it.gid) : "memory");
if (v >= IPG1) break;
__nanosleep(64);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
}
for (int p = 0; p < pend; p++) {
const int ps = (n0 + p) % ST;
copy_x(sb + ps * WSTEP, W5_KC(p), full0 + 8 * ps, n0 + p);
}
}
}
return;
}

if (warp > CWARPS) {
const int et = tid - (CWARPS + 1) * 32, ew = warp - CWARPS - 1;
for (int k = 0;; k++) {
const int e = k % DQ;
if (et == 0) { PROG(6, k); PROG(7, 1); }
mbar_wait(dfull0 + 8 * e, (k / DQ) & 1, 3);
if (et == 0) PROG(7, 2);
if (k == s_eend) break;
Item it = s_eit[e];
const DumpPair* dump = dump0 + (size_t)e * TGD * 128;
const DumpPair* add = nullptr;
#if W5_SPEX == 2
const int sx_block = it.e * (it.gated ? 32 : 16) + it.rb;
if (w5_sparse_has(spx, (it.gated ? 0 : 1024) + sx_block)) {
const int sx_rowbase = (it.gated ? 0 : 262144) + sx_block * 256;
const uint32_t sx_begin = __ldg(spx.ranges + sx_rowbase).x;
const uint32_t sx_end = __ldg(spx.ranges + sx_rowbase + 255).y;
const __nv_bfloat16* src = it.gated ? X : inter_k;
#pragma unroll 1
for (uint32_t first = sx_begin; first < sx_end;) {
const uint4 head = __ldg(spx.records + first);
const int row = head.w;
const uint2 range = __ldg(spx.ranges + sx_rowbase + row);
const int lc = (row >> 5) * 16 + ((row >> 4) & 1) * 8 + (row & 7);
#pragma unroll 1
for (int tok = et; tok < it.m; tok += 96) {
const int r = it.rbase + tok;
uint32_t* dst = const_cast<DumpPair*>(dump) + tok * 128 + lc;
const uint32_t original = __ldcg(dst), shift = ((row >> 3) & 1) * 16;
float value = __uint_as_float(((original >> shift) & 0xffffu) << 16);
#pragma unroll 1
for (uint32_t eidx = range.x; eidx < range.y; ++eidx) {
const uint4 ex = __ldg(spx.records + eidx);
const int kbase = ex.z & 65535;
if (it.part >= 0 && ((kbase >= 2048) != (it.part > 0))) continue;
const uint32_t sbf = ((ex.z >> 16) << 4) + (spex_scale8 ? 0x7180u : 0x7300u);
const int kc = kbase >> 6;
const size_t xo = XS == 1 && W5_XH && it.m > TG ? xw_off(kc, r, RP, it.rbase, (it.m + 7) >> 3) :
XS == 1 && W5_XL ? xl_off(kc, r, RP) : ((size_t)kc * RP + r) * 64;
float correction = 0.f;
#pragma unroll 1
for (int j = 0; j < 16; ++j) {
const uint32_t code = ((j < 8 ? ex.x : ex.y) >> (4 * (j & 7))) & 15;
const uint32_t bits = ((code & 8) << 12) | ((code & 7) << 6);
const uint16_t wb = bmul(bits | (bits << 16), sbf | (sbf << 16));
const float weight = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&wb));
const int pos = wg_pos((kbase & 63) + j);
const int xp = (((pos >> 3) ^ (r & 7)) << 3) + (pos & 7);
correction = fmaf(weight, __bfloat162float(__ldg(src + xo + xp)), correction);
}
value += correction;
}
const __nv_bfloat16 corrected = __float2bfloat16_rn(value);
const uint32_t bits = *reinterpret_cast<const uint16_t*>(&corrected);
__stcg(dst, (original & ~(0xffffu << shift)) | (bits << shift));
}
first = range.y;
}
__threadfence_block();
bar_sync(1, 96);
}
#endif
const float gsc = it.gated ? G13[it.e] : G2[it.e];
bool skip = false;
if (it.part >= 0) {
int* const cnt = sctl + it.sid;
int* const flag = sctl + MAXG + it.sid;
DumpPair* const sp = scr + (size_t)it.sid * TGD * 128;
if (et == 0) {
int old;
asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
s_old = old;
}
bar_sync(1, 96);
if (s_old == 0) {
for (int i = et; i < it.m * DUMP_FLOAT4S; i += 96)
__stcg(reinterpret_cast<float4*>(sp) + i, __ldcg(reinterpret_cast<const float4*>(dump) + i));
bar_sync(1, 96);
if (et == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flag), "r"(1) : "memory");
skip = true;
} else {
if (et == 0) {
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
if (v) break;
__nanosleep(32);
}
*cnt = 0;
*flag = 0;
}
bar_sync(1, 96);
add = sp;
}
}
auto ld4 = [&](int tok, int lc, float2* v) {
#if W5_DTYPE
dump_ld4(dump + tok * 128 + lc, v);
if (add) {
float2 b[4]; dump_ld4(add + tok * 128 + lc, b);
#pragma unroll
for (int j = 0; j < 4; j++) { v[j].x += b[j].x; v[j].y += b[j].y; }
}
#else
const float4 a0 = __ldcg(reinterpret_cast<const float4*>(dump + tok * 128 + lc));
const float4 a1 = __ldcg(reinterpret_cast<const float4*>(dump + tok * 128 + lc + 2));
v[0] = make_float2(a0.x, a0.y); v[1] = make_float2(a0.z, a0.w);
v[2] = make_float2(a1.x, a1.y); v[3] = make_float2(a1.z, a1.w);
if (add) {
const float4 b0 = __ldcg(reinterpret_cast<const float4*>(add + tok * 128 + lc));
const float4 b1 = __ldcg(reinterpret_cast<const float4*>(add + tok * 128 + lc + 2));
v[0].x += b0.x; v[0].y += b0.y; v[1].x += b0.z; v[1].y += b0.w;
v[2].x += b1.x; v[2].y += b1.y; v[3].x += b1.z; v[3].y += b1.w;
}
#endif
};
auto ld2 = [&](int tok, int lc, float2* v) {
#if W5_DTYPE
dump_ld2(dump + tok * 128 + lc, v);
if (add) {
float2 b[2]; dump_ld2(add + tok * 128 + lc, b);
#pragma unroll
for (int j = 0; j < 2; j++) { v[j].x += b[j].x; v[j].y += b[j].y; }
}
#else
const float4 a0 = __ldcg(reinterpret_cast<const float4*>(dump + tok * 128 + lc));
v[0] = make_float2(a0.x, a0.y); v[1] = make_float2(a0.z, a0.w);
if (add) {
const float4 b0 = __ldcg(reinterpret_cast<const float4*>(add + tok * 128 + lc));
v[0].x += b0.x; v[0].y += b0.y; v[1].x += b0.z; v[1].y += b0.w;
}
#endif
};
if (skip) {
} else if (it.gated) {
{
const int jobs = it.m * 16;
constexpr int EB = W5_EB;
for (int jb0 = et; jb0 < jobs; jb0 += 96 * EB) {
float2 v[EB][8];
#pragma unroll
for (int b = 0; b < EB; b++) {
const int jb = min(jb0 + 96 * b, jobs - 1);
const int tok = jb >> 4, ch = (jb >> 3) & 1, u = jb & 7, j = u >> 1, h = u & 1;
{
#pragma unroll
for (int i = 0; i < 4; i++) ld2(tok, ch * 64 + 16 * i + 4 * j + 2 * h, v[b] + 2 * i);
}
}
#pragma unroll
for (int b = 0; b < EB; b++) {
const int jb = jb0 + 96 * b;
if (jb >= jobs) break;
const int tok = jb >> 4, ch = (jb >> 3) & 1, u = jb & 7;
const int r = it.rbase + tok;
uint32_t pk[4];
#pragma unroll
for (int i = 0; i < 8; i += 2) {
float o[2];
#pragma unroll
for (int c = 0; c < 2; c++) {
const float hg = v[b][i + c].x * gsc, hu = v[b][i + c].y * gsc;
o[c] = hg * W5_GU_RCP(1.f + __expf(-hg)) * hu;
}
const __nv_bfloat162 bb = __floats2bfloat162_rn(o[0], o[1]);
pk[i >> 1] = *reinterpret_cast<const uint32_t*>(&bb);
#if W5_SPEX
if constexpr (spex_scale8 && !W5_SPEX_POST) pk[i >> 1] = bmul(pk[i >> 1], 0x41004100u);
#endif
}
const int col = it.rb * 128 + ch * 64;
const size_t xo = W5_XH && XS == 1 && it.m > TG ? xw_off(2 * it.rb + ch, r, RP, it.rbase, (it.m + 7) >> 3)
: XS == 1 ? (((size_t)(it.rb >> 1) * (RP >> 3) + (r >> 3)) * 4 + 2 * (it.rb & 1) + ch) * 512 + (r & 7) * 64
: ((size_t)(col >> 6) * RP + r) * 64;
*reinterpret_cast<uint4*>(inter_k + xo + ((u ^ (r & 7)) << 3)) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
}
}
}
asm volatile("fence.proxy.async.global;" ::: "memory");
bar_sync(1, 96);
if (et == 0) {
__threadfence();
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(done + it.gid) : "memory");
}
} else {
const int ob = it.rb * 256;
float pw[8];
{
const uint4 p = *reinterpret_cast<const uint4*>(post_w + ob + 8 * lane);
const uint32_t pp[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pp[i]));
pw[2 * i] = 1.f + f.x;
pw[2 * i + 1] = 1.f + f.y;
}
}
const int row0 = 8 * lane, pr = row0 >> 5, hf = (row0 >> 4) & 1, w8 = (row0 >> 3) & 1;
const int lc0 = pr * 16 + hf * 8;
constexpr int TB = W5_DNTB && !W5_SAMEX ? W5_DNTB : W5_EB;
for (int tok0 = ew; tok0 < it.m; tok0 += 3 * TB) {
float2 d[TB][8];
{
#pragma unroll
for (int b = 0; b < TB; b++) {
const int tok = min(tok0 + 3 * b, it.m - 1);
ld4(tok, lc0, d[b]);
ld4(tok, lc0 + 4, d[b] + 4);
}
}
#pragma unroll
for (int b = 0; b < TB; b++) {
const int tok = tok0 + 3 * b;
if (tok >= it.m) break;
float v[8];
#pragma unroll
for (int c = 0; c < 8; c++)
v[c] = (w8 ? d[b][c].y : d[b][c].x) * gsc;
{
float* yr = y + (size_t)(it.rbase + tok) * D + ob + row0;
*reinterpret_cast<float4*>(yr) = make_float4(v[0], v[1], v[2], v[3]);
*reinterpret_cast<float4*>(yr + 4) = make_float4(v[4], v[5], v[6], v[7]);
}
float p = 0.f;
#pragma unroll
for (int c = 0; c < 8; c++) p += (v[c] * pw[c]) * (v[c] * pw[c]);
#pragma unroll
for (int o = 16; o; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
if (lane == 0) reinterpret_cast<float*>(scr)[SSD_OFF + (size_t)(it.rbase + tok) * 16 + it.rb] = p;
}
}
}
bar_sync(1, 96);
{
const int lines = ((it.m + 7) & ~7) *
DUMP_LINES;
const char* base = reinterpret_cast<const char*>(dump);
for (int i = et; i < lines; i += 96) asm volatile("discard.global.L2 [%0], 128;" :: "l"(base + i * 128) : "memory");
if (add) {
const char* pb = reinterpret_cast<const char*>(add);
for (int i = et; i < lines; i += 96) asm volatile("discard.global.L2 [%0], 128;" :: "l"(pb + i * 128) : "memory");
}
bar_sync(1, 96);
}
if (et == 0) mbar_arrive(dfree0 + 8 * e);
if (et == 0) PROG(7, 3);
}
if (et == 0) *reinterpret_cast<volatile int*>(&s_edone) = 1;
return;
}

#if W5_MR
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(W5_MR));
#endif
const int wq = tid >> 7, w = (tid >> 5) & 3, g = lane >> 2, q = lane & 3;
const int pair = 2 * wq + (w & 1), half = w >> 1;
const unsigned char* w_rd = ring + pair * WPAIR + half * 512 + lane * 16;
#if W5_SPEX
const unsigned char* s_rd = ring + pair * 1120 + 1024 + half * 44 + (lane / 3) * 4;
const int s_rot = (36 - 5 * (lane % 3)) & 31;
#elif W5_SPRE
#else
const unsigned char* s_rd = ring + pair * WPAIR + 1024 + half * 64 + lane * 2;
#endif
if (XS == 1 && PH != 2) {
if (isc.early) {
PDL_WAIT();
W5_ISC_LOAD((int)blockIdx.x);
}
__shared__ float s_red[CWARPS];
__shared__ int s_rr[TOPK];
__shared__ int s_ro[TOPK], s_rh[TOPK];
const int n8 = tid * 8, kc = n8 >> 6, c8 = (n8 >> 3) & 7;
const size_t xl_kc = ((size_t)(kc >> 2) * (RP >> 3) * 4 + (kc & 3)) * 512;
if (blockIdx.x == 0 && isc.pick_wr && tid < 8 * NE) {
const int e = tid >> 3, kk = tid & 7, cnt = s_cnt[e];
if (cnt + kk < ((cnt + 7) & ~7)) isc.route_token[s_off[e] + cnt + kk] = -1;
}
float wn[8];
{
const float4 a = *reinterpret_cast<const float4*>(isc.w2p + n8), b = *reinterpret_cast<const float4*>(isc.w2p + n8 + 4);
wn[0] = a.x; wn[1] = a.y; wn[2] = a.z; wn[3] = a.w; wn[4] = b.x; wn[5] = b.y; wn[6] = b.z; wn[7] = b.w;
}
for (int t = blockIdx.x; t < isc.T; t += gridDim.x) {
float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
const int le = ile, rk = irk;
const float wt = iwt;
#pragma unroll
for (int qq = 0; qq < IP; qq++) {
const uint32_t w4[4] = {ipa[qq].x, ipa[qq].y, ipa[qq].z, ipa[qq].w};
#pragma unroll
for (int mm = 0; mm < 4; mm++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[mm]));
v[2 * mm] += f.x;
v[2 * mm + 1] += f.y;
}
}
for (int qq = IP; qq < isc.nparts; qq++) {
const uint4 a = __ldcg(reinterpret_cast<const uint4*>(isc.p + qq * isc.pstride + (size_t)t * isc.rstride + n8));
const uint32_t w4[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
for (int mm = 0; mm < 4; mm++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[mm]));
v[2 * mm] += f.x;
v[2 * mm + 1] += f.y;
}
}
if (t + (int)gridDim.x < isc.T) isc_load(t + gridDim.x);
float sq = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) sq += v[i] * v[i];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
if (lane == 0) s_red[warp] = sq;
if (tid < TOPK) {
int r = -1;
if (le < NE) {
r = s_off[le] + rk;
isc.route_token[r] = t;
isc.route_w[r] = wt;
ss[r] = 0.f;
}
isc.token_route[t * TOPK + tid] = r;
s_rr[tid] = r;
if (r >= 0) {
const int cnt = s_cnt[le], ls = TG * (w5_groups(cnt, TG) - 1);
const bool wd = rk >= ls && cnt - ls > TG;
const int rb = s_off[le] + ls, nt = (cnt - ls + 7) >> 3;
s_ro[tid] = wd ? (rb >> 3) * 2048 + ((r - rb) >> 3) * 1024 + (r & 7) * 64 : ((r >> 3) * 32 + (r & 7)) * 64;
s_rh[tid] = wd ? (nt - 1) * 1024 : 0;
}
}
bar_sync(2, 512);
float tot = 0.f;
#pragma unroll
for (int i = 0; i < CWARPS; i++) tot += s_red[i];
const float rr = rsqrtf(tot / D + 1e-5f);
uint32_t uu[4];
#pragma unroll
for (int mm = 0; mm < 4; mm++) {
const __nv_bfloat162 h2 = __floats2bfloat162_rn(v[2 * mm] * rr * wn[2 * mm], v[2 * mm + 1] * rr * wn[2 * mm + 1]);
uu[mm] = *reinterpret_cast<const uint32_t*>(&h2);
#if W5_SPEX
if constexpr (spex_scale8 && !W5_SPEX_POST) uu[mm] = bmul(uu[mm], 0x41004100u);
#endif
}
{
const int p = c8 >> 1;
#pragma unroll
for (int bit = 0; bit < 2; bit++) {
const int m = 1 << bit;
const bool hi = (p >> bit) & 1;
#pragma unroll
for (int e = 0; e < 4; e++) {
if (e & m) continue;
const uint32_t send = hi ? uu[e] : uu[e | m];
const uint32_t got = __shfl_xor_sync(0xffffffffu, send, 2 << bit);
if (hi) uu[e] = got;
else uu[e | m] = got;
}
}
}
const int rj = s_rr[lane & 7];
const int roj = s_ro[lane & 7], rhj = s_rh[lane & 7];
unsigned rm = __ballot_sync(0xffffffffu, lane < TOPK && rj >= 0);
while (rm) {
const int r = __shfl_sync(0xffffffffu, rj, __ffs(rm) - 1);
const int ro = __shfl_sync(0xffffffffu, roj, __ffs(rm) - 1), rh = __shfl_sync(0xffffffffu, rhj, __ffs(rm) - 1);
rm &= rm - 1;
if (r < 0) continue;
__nv_bfloat16* base = const_cast<__nv_bfloat16*>(X) + xl_kc + ro + ((kc >> 1) & 1) * rh;
*reinterpret_cast<uint4*>(base + ((((c8 & 1) * 4 + (c8 >> 1)) ^ (r & 7)) << 3)) = make_uint4(uu[0], uu[1], uu[2], uu[3]);
}
bar_sync(2, 512);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
bar_sync(2, 512);
if (tid == 0) {
int* const gc = plan + 4 * NE + 6;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(gc) : "memory");
mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&s_xbar)));
if (old == (int)gridDim.x - 1)
for (int e = 0; e < 33; e++) isc.fill[e] = 0;
}
}
int n = 0, k = 0;
#if W5_TAILR
int l2f_rank = 0;
#endif
for (;; k++) {
const int qk = k;
const int u0 = n % ST;
if (tid == 0) { PROG(3, n); PROG(4, k); PROG(5, 1); }
mbar_wait(full0 + 8 * u0, (n / ST) & 1, 4);
const int item = s_item[u0];
if (item < 0) {
if (qk >= DQ) mbar_wait(dfree0 + 8 * (qk % DQ), ((qk / DQ) - 1) & 1, 7);
if (tid == 0) s_eend = qk;
bar_sync(2, 512);
if (w == 0 && lane == 0) mbar_arrive_n(dfull0 + 8 * (qk % DQ), 4);
break;
}
Item it = s_it[u0];
const int ntiles = (it.m + 7) >> 3;
const bool wide = WIDE && ntiles > 8;
const int nst = (it.part < 0 ? CHKP : CHKP / 2) << wide;
float acc[WIDE ? WIDE / 2 : 32];
#if W5_ROWS && W5_SAMEX
const bool row_mode = XS == 1 && ntiles == 1;
#endif
auto run = [&](auto n_c, auto w_c) {
constexpr int NN = decltype(n_c)::value;
constexpr bool WI = decltype(w_c)::value;
constexpr bool LONG = XS == 1 && W5_LST > 0 && NN <= W5_LST;
constexpr int SCI = WI ? 2 : LONG ? 8 : SC, NBI = WI ? 1 : 2;
constexpr int BC = WCB;
const unsigned char* wc_rd = w_rd;
uint32_t af[NBI][4][4];
int u = u0, ph = (n / ST) & 1;
int cur_sd = 0;
auto body = [&](auto first_c, auto last_c, int so, uint64_t ds, int cur) {
constexpr bool FIRST = decltype(first_c)::value, LAST = decltype(last_c)::value;
const int curx = cur;
if constexpr ((W5_PKW || W5_PKG != 4) && (!WI || W5_PK_WIDE) && (W5_PKN == 0 || NN <= W5_PKN)) {
constexpr int GS = W5_PKG, NB = 2;
static_assert(GS == 2 || GS == 4, "packed lookahead group width");
static_assert(SCI % 2 == 0, "packed lookahead uses pairs of chunks");
uint4 pq[SCI];
uint32_t ps[SCI];
uint32_t pa[NB][GS][4];
if constexpr (W5_PKW == 1) {
#pragma unroll
for (int i = 0; i < SCI; i++) {
pq[i] = *reinterpret_cast<const uint4*>(w_rd + so + i * WCB);
ps[i] = *reinterpret_cast<const uint16_t*>(s_rd + so + i * WCB);
}
__syncwarp();
if (lane == 0) mbar_arrive(wempty0 + 8 * cur);
}
#pragma unroll
for (int i = 0; i < SCI; i++) {
if constexpr (W5_PKW == 2) {
if (i % 2 == 0) {
#pragma unroll
for (int z = 0; z < 2; z++) {
pq[i + z] = *reinterpret_cast<const uint4*>(w_rd + so + (i + z) * WCB);
ps[i + z] = *reinterpret_cast<const uint16_t*>(s_rd + so + (i + z) * WCB);
}
if (i == SCI - 2) {
__syncwarp();
if (lane == 0) mbar_arrive(wempty0 + 8 * cur);
}
}
} else {
pq[i] = *reinterpret_cast<const uint4*>(w_rd + so + i * WCB);
ps[i] = *reinterpret_cast<const uint16_t*>(s_rd + so + i * WCB);
}
const uint32_t sv = scale_pair(ps[i], 0x4140u);
const uint32_t sg = half_lo(sv), sg8 = half_hi(sv);
#pragma unroll
for (int h = 0; h < 4 / GS; h++) {
const int ab = (i * (4 / GS) + h) % NB;
#pragma unroll
for (int j = 0; j < GS; j++) dequant(word_of(pq[i], h * GS + j), sg, sg8, pa[ab][j]);
{
if (i == SCI - 1 && h == 4 / GS - 1) {
__syncwarp();
if (lane == 0) mbar_arrive(wempty0 + 8 * cur);
}
}
wg_fence();
#pragma unroll
for (int j = 0; j < GS; j++) {
const uint64_t d = ds + (uint64_t)(i * (W5_XL && XS == 1 ? 64 : 512) + 2 * (h * GS + j));
if (FIRST && i == 0 && h == 0 && j == 0) wgmma_rs2<NN, false>(acc, pa[ab][j], d);
else wgmma_rs2<NN, true>(acc, pa[ab][j], d);
}
wg_commit();
if (i == SCI - 1 && h == 4 / GS - 1) wg_waitn<0>();
else wg_waitn<1>();
}
}
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * curx);
} else {
#if W5_LDP
static_assert(W5_WREL != 2 && !W5_SPEX && !W5_RBASE && !W5_SPRE, "W5_LDP: a chunk's codes are read before the previous chunk's wait");
uint4 wv_n = *reinterpret_cast<const uint4*>(w_rd + so);
uint32_t s0_n = *reinterpret_cast<const uint16_t*>(s_rd + so);
#endif
#if W5_SX_LDP && !W5_SAMEX
static_assert(W5_SPEX && W5_WREL == 1 && !W5_LDP && !W5_RBASE && !W5_SPRE &&
W5_SX_LDM >= 1 && W5_SX_LDM <= 3,
"compact lookahead uses the ordinary complete weight stage and early release");
constexpr bool SX_LDP = NN <= W5_SX_LDP;
uint4 sx_wv_n;
uint32_t sx_sw_n;
if constexpr (SX_LDP && (W5_SX_LDM & 1))
sx_wv_n = *reinterpret_cast<const uint4*>(wc_rd + so);
if constexpr (SX_LDP && (W5_SX_LDM & 2))
sx_sw_n = *reinterpret_cast<const uint32_t*>(s_rd + so);
#endif
#pragma unroll
for (int i = 0; i < SCI; i++) {
#if W5_LDP
const uint4 wv = wv_n;
const uint32_t s0 = s0_n;
const uint32_t sv = scale_pair(s0, 0x4140u);
#else
#if W5_SX_LDP && !W5_SAMEX
uint4 wv;
if constexpr (SX_LDP && (W5_SX_LDM & 1)) wv = sx_wv_n;
else wv = *reinterpret_cast<const uint4*>(wc_rd + so + i * BC);
#else
const uint4 wv = *reinterpret_cast<const uint4*>(wc_rd + so + i * BC);
#endif
#if W5_SPEX
uint32_t sw;
if constexpr (SX_LDP && (W5_SX_LDM & 2)) sw = sx_sw_n;
else sw = *reinterpret_cast<const uint32_t*>(s_rd + so + i * BC);
uint32_t sv;
if constexpr (spex_scale8) {
asm("{.reg .b32 v; shf.l.wrap.b32 v, %1, %1, %2; lop3.b32 %0, v, 0x01f001f0, 0x7c007c00, 0xea;}"
: "=r"(sv) : "r"(sw), "r"(s_rot));
} else {
sv = (__funnelshift_l(sw, sw, s_rot) & 0x01f001f0u) + 0x7d807d80u;
}
#elif W5_RBASE
#elif W5_SPRE
#else
const uint32_t s0 = *reinterpret_cast<const uint16_t*>(s_rd + so + i * WCB);
const uint32_t sv = scale_pair(s0, 0x4140u);
#endif
#endif
const uint32_t sg = half_lo(sv), sg8 = half_hi(sv);
const int ab = NBI == 2 ? i & 1 : 0;
#pragma unroll
for (int j = 0; j < 4; j++) dequant(word_of(wv, j), sg, sg8, af[ab][j]);
if (i == SCI - 1) {
__syncwarp();
if (lane == 0) mbar_arrive(wempty0 + 8 * cur);
}
{
wg_fence();
{
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint64_t d = ds + (uint64_t)((W5_PRBD >= 2 ? 0 : i * (W5_XL && XS == 1 ? 64 : 512)) + (W5_PRBD ? 0 : 2 * j));
if (FIRST && i == 0 && j == 0) wgmma_rs2<NN, false>(acc, af[0][0], d);
else wgmma_rs2<NN, true>(acc, af[ab][j], d);
}
}
wg_commit();
#if W5_LDP
if (i + 1 < SCI) {
wv_n = *reinterpret_cast<const uint4*>(w_rd + so + (i + 1) * 9216);
s0_n = *reinterpret_cast<const uint16_t*>(s_rd + so + (i + 1) * 9216);
}
#endif
#if W5_SX_LDP && !W5_SAMEX
if constexpr (SX_LDP) {
if (i + 1 < SCI) {
sx_wv_n = *reinterpret_cast<const uint4*>(wc_rd + so + (i + 1) * BC);
sx_sw_n = *reinterpret_cast<const uint32_t*>(s_rd + so + (i + 1) * BC);
}
}
#endif
{
if (i == SCI - 1 || NBI == 1) wg_waitn<0>();
else wg_waitn<1>();
if (i == SCI - 1) {
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * curx);
}
}
}
}
}
};
#if W5_GLU
static_assert(!W5_LAD && !W5_LST && !W5_XST && ST * SLOT + 4096 < (1 << 18), "W5_GLU: the ring must end below 256 KB");
const uint64_t ds0 = ((WI ? 0x40000080ull : W5_XL && XS == 1 ? 0x40000100ull : 0x40000040ull) << 32) |
__shfl_sync(0xffffffffu, (((sb + WB) >> 4) & 0x3FFF) | (1u << 16), 0);
#endif
auto stage = [&](auto first_c, auto last_c) {
mbar_wait(full0 + 8 * u, ph, 5);
const int so = u * WSTEP;
const int xo = so + WB;
#if W5_GLU
body(first_c, last_c, so, ds0 + (uint64_t)(u * (SLOT >> 4)), u);
#else
body(first_c, last_c, so,
((WI ? 0x40000080ull : W5_XL && XS == 1 ? 0x40000100ull : 0x40000040ull) << 32) |
__shfl_sync(0xffffffffu, (((sb + xo) >> 4) & 0x3FFF) | (1u << 16), 0), u);
#endif
if (++u == ST) {
u = 0;
ph ^= 1;
}
};
#if W5_ONEV
#elif W5_ZACC
#pragma unroll
for (int i = 0; i < NN / 2; i++) acc[i] = 0.f;
const int nend = nst + 1;
#pragma unroll 1
for (int c = 1; c < nend; c++) stage(std::false_type{}, std::false_type{});
#else
stage(std::true_type{}, std::false_type{});
#pragma unroll 1
for (int c = 1; c < nst; c++) stage(std::false_type{}, std::false_type{});
#endif
};
constexpr std::false_type nw{};
auto wrun = [&](auto n_c) {
constexpr int NN = decltype(n_c)::value;
#pragma unroll
for (int i = 32; i < (WIDE ? NN / 2 : 32); i++) acc[i] = 0.f;
run(n_c, std::true_type{});
const int e = qk % DQ;
if (qk >= DQ) mbar_wait(dfree0 + 8 * e, ((qk / DQ) - 1) & 1, 6);
DumpPair* dump = dump0 + (size_t)e * TGD * 128;
const int lc = pair * 16 + half * 8 + g;
#pragma unroll
for (int t = 8; t < (WIDE ? NN / 8 : 8); t++) {
if (t >= ntiles) break;
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) dump_store(&dump[(t * 8 + 2 * q + e2) * 128 + lc], acc[4 * t + e2], acc[4 * t + 2 + e2]);
}
};
if (WIDE && wide) {
if (WIDE == 96 && ntiles > 10) wrun(std::integral_constant<int, WIDE == 96 ? 96 : 80>{});
else wrun(std::integral_constant<int, 80>{});
} else
#if W5_ROWS && W5_SAMEX
if (row_mode) {
if (warp < CWARPS / W5_ROWS) w5_rows_math<W5_ROWS>(acc, ring, full0, empty0, wempty0, n, nst, k);
bar_sync(2, 512);
} else
#endif
if (ntiles == 1) run(std::integral_constant<int, 8>{}, nw);
else if (ntiles <= 2) run(std::integral_constant<int, 16>{}, nw);
else if (ntiles == 3) run(std::integral_constant<int, 24>{}, nw);
else if (ntiles <= 4) run(std::integral_constant<int, 32>{}, nw);
else if (ntiles <= 6) run(std::integral_constant<int, 48>{}, nw);
else run(std::integral_constant<int, 64>{}, nw);
n += nst;
if (tid == 0) PROG(5, 3);
{
const int e = qk % DQ;
if (qk >= DQ) mbar_wait(dfree0 + 8 * e, ((qk / DQ) - 1) & 1, 6);
DumpPair* dump = dump0 + (size_t)e * TGD * 128;
const int lc = pair * 16 + half * 8 + g;
{
#if W5_ROWS && W5_SAMEX
if (row_mode) {
if (warp < CWARPS / W5_ROWS) {
#pragma unroll
for (int r = 0; r < W5_ROWS; ++r) {
const int vw = warp * W5_ROWS + r, vlc = (2 * (vw >> 2) + (vw & 1)) * 16 + ((vw & 3) >> 1) * 8 + g;
#pragma unroll
for (int e2 = 0; e2 < 2; ++e2) dump_store(&dump[(2 * q + e2) * 128 + vlc], acc[4 * r + e2], acc[4 * r + 2 + e2]);
}
}
} else
#endif
{
#pragma unroll
for (int t = 0; t < 8; t++) {
if (t >= ntiles) break;
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) dump_store(&dump[(t * 8 + 2 * q + e2) * 128 + lc], acc[4 * t + e2], acc[4 * t + 2 + e2]);
}
}
}
if (tid == 0) s_eit[e] = it;
#if W5_TAIL
if (!it.gated) {
mbar_wait(full0 + 8 * (n % ST), (n / ST) & 1, 4);
if (s_item[n % ST] < 0) {
if (tid == 0) {
s_eend = qk;
s_tail = 1;
l2f_rank = atomicAdd(g_w5l2fq + 1, 1);
}
bar_sync(2, 512);
if (w == 0 && lane == 0) mbar_arrive_n(dfull0 + 8 * e, 4);
#if W5_SPEX == 2
w5_sparse_tail<XS, SX>(it, dump, inter_k, RP, spx, tid);
#endif
w5_tail_down(it, dump, y, scr, sctl, post_w, G2[it.e], tid, &s_old2);
break;
}
}
#endif
__syncwarp();
if (lane == 0) mbar_arrive(dfull0 + 8 * e);
}
if (tid == 0) PROG(5, 4);
}
if (const uint8_t* base = PH != 1 && isc.T <= W5_L2F_TMAX ? g_w5l2f : nullptr) {
constexpr int LPR = W5_L2F / 256;
constexpr int CHUNKS = 8192 * LPR / W5_L2F_NT;
int acc = 0;
for (;;) {
#if W5_TAILR
if (tid == 0)
s_fc = (s_tail ? l2f_rank >= (int)gridDim.x - W5_TAILR : *reinterpret_cast<volatile int*>(&s_edone)) ? CHUNKS
: atomicAdd(g_w5l2fq, 1);
#else
if (tid == 0) s_fc = *reinterpret_cast<volatile int*>(&s_edone) ? CHUNKS : atomicAdd(g_w5l2fq, 1);
#endif
bar_sync(2, 512);
const int c = s_fc;
bar_sync(2, 512);
if (c >= CHUNKS) break;
if (tid < W5_L2F_NT) {
const int i = c * W5_L2F_NT + tid, r = i / LPR;
int v;
#ifdef W5_L2F_BLK
asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];" : "=r"(v) : "l"(base + (size_t)(i / (LPR * 64)) * 524288 + (i % (LPR * 64)) * 256));
#else
asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];" : "=r"(v) : "l"(base + (size_t)r * 8192 + (i - r * LPR) * 256));
#endif
acc ^= v;
}
}
if (acc == 0x7fedcba9) g_w5l2fq[2] = acc;
#if !W5_LQF
if (tid == 0 && atomicAdd(g_w5l2fq + 1, 1) == (int)gridDim.x - 1) {
g_w5l2fq[0] = 0;
g_w5l2fq[1] = 0;
}
#endif
}
}

__global__ void __launch_bounds__(256) w5_finalize_kernel(int* __restrict__ gz, __nv_bfloat16* __restrict__ zp, int zstride,
const float* __restrict__ y, const float* __restrict__ ss,
const float* __restrict__ route_w,
const int* __restrict__ token_route,
const __nv_bfloat16* __restrict__ post_w,
__nv_bfloat16* __restrict__ out) {
const int t = blockIdx.x, n = blockIdx.y * 1024 + threadIdx.x * 4;
PDL_TRIGGER();
__shared__ int s_r[TOPK], s_r2[TOPK];
__shared__ float s_c[TOPK];
if (threadIdx.x < TOPK) s_r[threadIdx.x] = __ldcg(token_route + t * TOPK + threadIdx.x);
const float w0 = 1.f + __bfloat162float(post_w[n]), w1 = 1.f + __bfloat162float(post_w[n + 1]);
const float w2 = 1.f + __bfloat162float(post_w[n + 2]), w3 = 1.f + __bfloat162float(post_w[n + 3]);
__syncthreads();
PDL_WAIT();
if (gz != nullptr && t == 0 && blockIdx.y == 0 && threadIdx.x < 4 * NE) gz[threadIdx.x] = 0;
#if W5_L2F && W5_LQF
if (t == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
g_w5l2fq[0] = 0;
g_w5l2fq[1] = 0;
}
#endif
if (zp != nullptr)
*reinterpret_cast<uint2*>(zp + (size_t)t * zstride + n) = make_uint2(0u, 0u);
float rw = 0.f, sq = 0.f;
if (threadIdx.x < TOPK) {
s_r2[threadIdx.x] = __ldcg(token_route + t * TOPK + threadIdx.x);
const int r = s_r[threadIdx.x];
if (r >= 0) {
rw = __ldcg(route_w + r);
sq = 0.f;
#pragma unroll
for (int b4 = 0; b4 < 4; b4++) {
const float4 q4 = __ldcg(reinterpret_cast<const float4*>(ss + (size_t)r * 16) + b4);
sq = (((sq + q4.x) + q4.y) + q4.z) + q4.w;
}
}
}
float4 v[TOPK];
for (;;) {
#pragma unroll
for (int k = 0; k < TOPK; k++)
v[k] = s_r[k] >= 0 ? w5_y_load4(y, (size_t)s_r[k] * D + n) : make_float4(0.f, 0.f, 0.f, 0.f);
__syncthreads();
bool same = true;
#pragma unroll
for (int k = 0; k < TOPK; k++) same &= s_r[k] == s_r2[k];
if (same) break;
__syncthreads();
if (threadIdx.x < TOPK) {
const int r = s_r2[threadIdx.x];
s_r[threadIdx.x] = r;
rw = r >= 0 ? __ldcg(route_w + r) : 0.f;
sq = r >= 0 ? __ldcg(ss + r) : 0.f;
}
__syncthreads();
}
if (threadIdx.x < TOPK) {
s_c[threadIdx.x] = s_r[threadIdx.x] >= 0 ? rw * rsqrtf(sq / D + 1e-8f) : 0.f;
}
__syncthreads();
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int k = 0; k < TOPK; k++) {
if (s_r[k] < 0) continue;
const float c = s_c[k];
acc.x += c * v[k].x; acc.y += c * v[k].y; acc.z += c * v[k].z; acc.w += c * v[k].w;
}
__syncthreads();
{
const int k = threadIdx.x >> 5, l = threadIdx.x & 31;
if (s_r[k] >= 0)
asm volatile("discard.global.L2 [%0], 128;" :: "l"(y + (size_t)s_r[k] * D + blockIdx.y * 1024 + l * 32) : "memory");
}
__nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x * w0, acc.y * w1);
__nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z * w2, acc.w * w3);
uint2 pk;
pk.x = *reinterpret_cast<uint32_t*>(&o0);
pk.y = *reinterpret_cast<uint32_t*>(&o1);
*reinterpret_cast<uint2*>(out + (size_t)t * D + n) = pk;
}

#ifndef W5_FIN_C8
#define W5_FIN_C8 0
#endif
#if W5_FIN_C8
__global__ void __launch_bounds__(256, W5_FIN_B) w5_finalize_c8_kernel(int* __restrict__ gz, __nv_bfloat16* __restrict__ zp,
int zstride, const float* __restrict__ y,
const float* __restrict__ ss,
const float* __restrict__ route_w,
const int* __restrict__ token_route,
const __nv_bfloat16* __restrict__ post_w,
__nv_bfloat16* __restrict__ out) {
constexpr int NB = 4;
const int t = blockIdx.x, tid = threadIdx.x, n0 = blockIdx.y * 2048 + tid * 4;
constexpr int NH = 1024;
PDL_TRIGGER();
__shared__ int s_r[TOPK], s_r2[TOPK], s_l[TOPK], s_nl;
__shared__ float s_c[TOPK];
if (tid < 32) {
const int r = tid < TOPK ? __ldcg(token_route + t * TOPK + tid) : -1;
if (tid < TOPK) s_r[tid] = r;
const unsigned m = __ballot_sync(0xffffffffu, r >= 0);
if (r >= 0) s_l[__popc(m & ((1u << tid) - 1u))] = tid;
if (tid == 0) s_nl = __popc(m);
}
float w[8];
#pragma unroll
for (int h = 0; h < 2; h++) {
const uint2 p = *reinterpret_cast<const uint2*>(post_w + n0 + NH * h);
const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
w[4 * h] = 1.f + a.x; w[4 * h + 1] = 1.f + a.y; w[4 * h + 2] = 1.f + b.x; w[4 * h + 3] = 1.f + b.y;
}
__syncthreads();
PDL_WAIT();
if (gz != nullptr && t == 0 && blockIdx.y == 0 && tid < 4 * NE) gz[tid] = 0;
if (t == 0 && blockIdx.y == 0 && tid == 0) {
g_w5l2fq[0] = 0;
g_w5l2fq[1] = 0;
}
if (zp != nullptr) {
*reinterpret_cast<uint2*>(zp + (size_t)t * zstride + n0) = make_uint2(0u, 0u);
*reinterpret_cast<uint2*>(zp + (size_t)t * zstride + n0 + NH) = make_uint2(0u, 0u);
}
float4 acc[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
for (;;) {
float rw = 0.f, sq = 0.f;
int r2 = 0;
if (tid < TOPK) {
r2 = __ldcg(token_route + t * TOPK + tid);
const int r = s_r[tid];
if (r >= 0) {
rw = __ldcg(route_w + r);
sq = 0.f;
#pragma unroll
for (int b4 = 0; b4 < 4; b4++) {
const float4 q4 = __ldcg(reinterpret_cast<const float4*>(ss + (size_t)r * 16) + b4);
sq = (((sq + q4.x) + q4.y) + q4.z) + q4.w;
}
}
}
const int nl = s_nl;
float4 v[NB][2];
#pragma unroll
for (int j = 0; j < NB; j++) {
const int r = j < nl ? s_r[s_l[j]] : -1;
const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
v[j][0] = r >= 0 ? w5_y_load4(y, (size_t)r * D + n0) : z;
v[j][1] = r >= 0 ? w5_y_load4(y, (size_t)r * D + n0 + 1024) : z;
}
if (tid < TOPK) s_r2[tid] = r2;
__syncthreads();
bool same = true;
#pragma unroll
for (int k = 0; k < TOPK; k++) same &= s_r[k] == s_r2[k];
if (!same) {
__syncthreads();
if (tid < 32) {
const int r = tid < TOPK ? s_r2[tid] : -1;
if (tid < TOPK) s_r[tid] = r;
const unsigned m = __ballot_sync(0xffffffffu, r >= 0);
if (r >= 0) s_l[__popc(m & ((1u << tid) - 1u))] = tid;
if (tid == 0) s_nl = __popc(m);
}
__syncthreads();
continue;
}
if (tid < TOPK) {
s_c[tid] = s_r[tid] >= 0 ? rw * rsqrtf(sq / D + 1e-8f) : 0.f;
}
__syncthreads();
#pragma unroll
for (int j = 0; j < NB; j++) {
if (j >= nl) break;
const float c = s_c[s_l[j]];
acc[0].x += c * v[j][0].x; acc[0].y += c * v[j][0].y; acc[0].z += c * v[j][0].z; acc[0].w += c * v[j][0].w;
acc[1].x += c * v[j][1].x; acc[1].y += c * v[j][1].y; acc[1].z += c * v[j][1].z; acc[1].w += c * v[j][1].w;
}
for (int j0 = NB; j0 < nl; j0 += NB) {
#pragma unroll
for (int j = 0; j < NB; j++) {
const int r = j0 + j < nl ? s_r[s_l[j0 + j]] : -1;
const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
v[j][0] = r >= 0 ? w5_y_load4(y, (size_t)r * D + n0) : z;
v[j][1] = r >= 0 ? w5_y_load4(y, (size_t)r * D + n0 + 1024) : z;
}
#pragma unroll
for (int j = 0; j < NB; j++) {
if (j0 + j >= nl) break;
const float c = s_c[s_l[j0 + j]];
acc[0].x += c * v[j][0].x; acc[0].y += c * v[j][0].y; acc[0].z += c * v[j][0].z; acc[0].w += c * v[j][0].w;
acc[1].x += c * v[j][1].x; acc[1].y += c * v[j][1].y; acc[1].z += c * v[j][1].z; acc[1].w += c * v[j][1].w;
}
}
break;
}
__syncthreads();
{
const int k = tid >> 5, l = tid & 31;
if (s_r[k] >= 0) {
const float* yr = y + (size_t)s_r[k] * D + blockIdx.y * 2048 + l * 32;
asm volatile("discard.global.L2 [%0], 128;" :: "l"(yr) : "memory");
asm volatile("discard.global.L2 [%0], 128;" :: "l"(yr + 1024) : "memory");
}
}
#pragma unroll
for (int h = 0; h < 2; h++) {
const __nv_bfloat162 a = __floats2bfloat162_rn(acc[h].x * w[4 * h], acc[h].y * w[4 * h + 1]);
const __nv_bfloat162 b = __floats2bfloat162_rn(acc[h].z * w[4 * h + 2], acc[h].w * w[4 * h + 3]);
*reinterpret_cast<uint2*>(out + (size_t)t * D + n0 + NH * h) =
make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
}
#endif

static InScatter g_isc{};
#if W5_SPEX_TMA
static W5ScaleMaps g_sx_maps{};
static bool g_sx_maps_set = false;
torch::Tensor w5_sparse_maps(std::vector<torch::Tensor> weights, int padded) {
TORCH_CHECK(weights.size() == 2 && (padded == 0 || padded == 1), "w5: sparse tensor-map geometry");
auto out = torch::empty({(int64_t)sizeof(W5ScaleMaps)}, torch::dtype(torch::kUInt8).device(torch::kCPU));
TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 63) == 0, "w5: tensor-map alignment");
auto* maps = reinterpret_cast<CUtensorMap*>(out.data_ptr());
for (int kind = 0; kind < 2; ++kind) for (int wide = 0; wide < 2; ++wide) {
const auto& w = weights[kind];
const uint64_t rows = padded ? 72 : 70, chunks = (kind == 0 ? 1024 : 512) * KCH;
TORCH_CHECK(w.is_cuda() && w.scalar_type() == torch::kUInt8 && w.is_contiguous() &&
w.numel() == rows * 128 * chunks, "w5: sparse tensor-map weight dimensions");
const uint64_t dims[3] = {16, rows, chunks}, strides[2] = {128, rows * 128};
const uint32_t box[3] = {16, 72, wide ? 2u : 4u}, step[3] = {1, 1, 1};
CUresult result = cuTensorMapEncodeTiled(maps + kind * 2 + wide, CU_TENSOR_MAP_DATA_TYPE_UINT64,
3, w.data_ptr(), dims, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(result == CUDA_SUCCESS, "w5: sparse tensor-map encode error ", (int)result);
}
return out;
}
void w5_sparse_maps_set(torch::Tensor maps) {
TORCH_CHECK(maps.device().is_cpu() && maps.nbytes() == sizeof(g_sx_maps), "w5: sparse tensor maps");
std::memcpy(&g_sx_maps, maps.data_ptr(), sizeof(g_sx_maps));
g_sx_maps_set = true;
}
#endif
#if W5_SPEX
static W5Sparse g_sparse{};
void w5_sparse_set(torch::Tensor records, torch::Tensor ranges, torch::Tensor items,
torch::Tensor norm, int64_t scale8) {
TORCH_CHECK(records.is_cuda() && records.scalar_type() == torch::kInt32 && records.numel() % 4 == 0 &&
ranges.is_cuda() && ranges.scalar_type() == torch::kInt32 && ranges.numel() == 393216 * 2 &&
items.device().is_cpu() && items.scalar_type() == torch::kInt32 && items.numel() == 112,
"w5: sparse scale metadata");
g_sparse.records = reinterpret_cast<const uint4*>(records.data_ptr());
g_sparse.ranges = reinterpret_cast<const uint2*>(ranges.data_ptr());
g_sparse.items = reinterpret_cast<const uint32_t*>(items.data_ptr());
g_sparse.norm_weight = norm.data_ptr<float>();
g_sparse.scale8 = (int)scale8;
std::memcpy(g_sparse.mask, items.data_ptr(), sizeof(g_sparse.mask));
}
#endif
static __nv_bfloat16* g_zero_p = nullptr;
static int g_zero_stride = 0;
void w5_insc(torch::Tensor p, int64_t nparts, int64_t rstride, torch::Tensor w2p, torch::Tensor ids, torch::Tensor weights,
torch::Tensor rank, torch::Tensor local_start, torch::Tensor fill, torch::Tensor route_token,
torch::Tensor route_w, torch::Tensor token_route, int64_t early, int64_t zero) {
const int T = ids.size(0);
TORCH_CHECK(p.scalar_type() == torch::kBFloat16 && fill.numel() >= 33 && (!zero || nparts == 1), "w5_insc");
InScatter c{};
c.p = reinterpret_cast<const __nv_bfloat16*>(p.data_ptr());
c.pstride = (size_t)T * rstride;
c.w2p = w2p.data_ptr<float>();
c.ids = ids.data_ptr<int>();
c.rank = rank.data_ptr<int>();
c.local_start = local_start.data_ptr<int>();
c.weights = weights.data_ptr<float>();
c.fill = fill.data_ptr<int>();
c.route_token = route_token.data_ptr<int>();
c.token_route = token_route.data_ptr<int>();
c.route_w = route_w.data_ptr<float>();
c.nparts = (int)nparts;
c.rstride = (int)rstride;
c.T = T;
c.tokg = TG;
c.ipg1 = IPG1;
c.ipg2 = IPG2;
c.pick_wr = 8;
c.tail_e = 0;
c.early = (int)early;
g_zero_p = zero ? reinterpret_cast<__nv_bfloat16*>(p.data_ptr()) : nullptr;
g_zero_stride = (int)rstride;
g_isc = c;
}
void w5_run(torch::Tensor w13c, torch::Tensor g13, torch::Tensor w2c, torch::Tensor g2, torch::Tensor post_w,
torch::Tensor plan, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss, torch::Tensor X,
torch::Tensor inter_k, torch::Tensor y, torch::Tensor out, torch::Tensor scr, torch::Tensor sctl,
int64_t nsplit, torch::Tensor dscr) {
TORCH_CHECK(dscr.numel() >= 132 * DQ * TGD * 128 * 2, "w5: dump scratch");
TORCH_CHECK(nsplit <= MAXG && (size_t)nsplit * TGD * 128 * 2 <= (W5_SSD ? SSD_OFF : (size_t)scr.numel()) && sctl.numel() >= 2 * MAXG + 4 * NE, "w5: split buffers");
const int T = out.size(0);
const int RP = X.size(1);
auto stream = c10::cuda::getCurrentCUDAStream();
const int smem = RING_BYTES + 1024 + W5_SGU_PAD;
const int xs = g_isc.p ? 1 : 0;
#if W5_SPEX_TMA
TORCH_CHECK(g_sx_maps_set, "w5: prepare_sparse_tma and w5_sparse_maps_set are required");
#endif
#if W5_SPEX
TORCH_CHECK(g_sparse.items != nullptr, "w5: prepare_sparse and w5_sparse_set are required");
const W5Sparse spx = g_sparse;
const bool sx = W5_SPEX_SCALE && xs && spx.scale8 && g_isc.w2p == spx.norm_weight;
auto k = xs ? (sx ? w5_kernel<1, true> : w5_kernel<1, false>) : w5_kernel<0, false>;
static int ctas[3] = {0, 0, 0};
const int ci = xs + int(sx);
#else
auto k = xs ? w5_kernel<1> : w5_kernel<0>;
static int ctas[2] = {0, 0};
const int ci = xs;
#endif
if (ctas[ci] == 0) {
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
int dev, sms, o;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k, THREADS, smem);
TORCH_CHECK(o >= 1, "w5: the kernel does not fit an SM");
ctas[ci] = sms;
}
launch_pdl(k, dim3(ctas[ci]), dim3(THREADS), smem, stream, w13c.data_ptr<uint8_t>(), g13.data_ptr<float>(),
w2c.data_ptr<uint8_t>(), g2.data_ptr<float>(), (const __nv_bfloat16*)X.data_ptr(),
(__nv_bfloat16*)inter_k.data_ptr(), RP, plan.data_ptr<int>(), y.data_ptr<float>(), ss.data_ptr<float>(),
(const __nv_bfloat16*)post_w.data_ptr(), reinterpret_cast<DumpPair*>(scr.data_ptr<float>()),
sctl.data_ptr<int>(), (int)nsplit, reinterpret_cast<DumpPair*>(dscr.data_ptr<float>()), g_isc
#if W5_SPEX
, spx
#endif
#if W5_SPEX_TMA
, g_sx_maps
#endif
);
g_isc = InScatter{};
#if W5_SPEX_TMA
g_sx_maps_set = false;
#endif
#if W5_SPEX
g_sparse = W5Sparse{};
#endif
const float* const ssf = W5_SSD ? scr.data_ptr<float>() + SSD_OFF : ss.data_ptr<float>();
TORCH_CHECK(!W5_SSD || scr.numel() >= (int64_t)SSD_OFF + (int64_t)RP * 16, "w5: W5_SSD slots");
int* const gz = W5_GRDY && xs ? sctl.data_ptr<int>() + 2 * MAXG : nullptr;
__nv_bfloat16* const zp = xs ? g_zero_p : nullptr;
g_zero_p = nullptr;
#if W5_FIN_C8
if (T > 128)
launch_pdl(w5_finalize_c8_kernel, dim3(T, 2), dim3(256), 0, stream, gz, zp, g_zero_stride,
(const float*)y.data_ptr<float>(), ssf, (const float*)route_w.data_ptr<float>(),
(const int*)token_route.data_ptr<int>(), (const __nv_bfloat16*)post_w.data_ptr(), (__nv_bfloat16*)out.data_ptr());
else
#endif
launch_pdl(w5_finalize_kernel, dim3(T, 4), dim3(256), 0, stream, gz, zp, g_zero_stride, (const float*)y.data_ptr<float>(),
ssf, (const float*)route_w.data_ptr<float>(),
(const int*)token_route.data_ptr<int>(), (const __nv_bfloat16*)post_w.data_ptr(),
(__nv_bfloat16*)out.data_ptr());
}

static int* g_progh = nullptr;
torch::Tensor w5_prog_read() {
if (!g_progh) {
cudaHostAlloc((void**)&g_progh, 132 * 8 * 4, cudaHostAllocMapped);
for (int i = 0; i < 132 * 8; i++) g_progh[i] = -1;
int* dp;
cudaHostGetDevicePointer((void**)&dp, g_progh, 0);
cudaMemcpyToSymbol(g_w5prog, &dp, sizeof(dp));
}
auto t = torch::empty({132, 8}, torch::dtype(torch::kInt32));
for (int i = 0; i < 132 * 8; i++) t.data_ptr<int>()[i] = ((volatile int*)g_progh)[i];
return t;
}
static int* g_wdh = nullptr;
torch::Tensor w5_wd_read() {
if (!g_wdh) {
cudaHostAlloc((void**)&g_wdh, 64, cudaHostAllocMapped);
for (int i = 0; i < 16; i++) g_wdh[i] = -1;
int* dp;
cudaHostGetDevicePointer((void**)&dp, g_wdh, 0);
cudaMemcpyToSymbol(g_w5wdp, &dp, sizeof(dp));
}
auto t = torch::empty({5}, torch::dtype(torch::kInt32));
for (int i = 0; i < 5; i++) t.data_ptr<int>()[i] = ((volatile int*)g_wdh)[i];
return t;
}
torch::Tensor w5_stg_read() {
auto t = torch::empty({132, STGA, STGR, 16}, torch::dtype(torch::kInt64));
cudaMemcpyFromSymbol(t.data_ptr<int64_t>(), g_w5stg, sizeof(long long) * 132 * STGA * STGR * 16);
static long long z[132][STGA][STGR][16] = {};
cudaMemcpyToSymbol(g_w5stg, z, sizeof(z));
return t;
}
torch::Tensor w5_trace_read() {
auto t = torch::empty({132, 26, 6}, torch::dtype(torch::kInt64));
cudaMemcpyFromSymbol(t.data_ptr<int64_t>(), g_w5tr, sizeof(long long) * 132 * 26 * 6);
return t;
}
void w5_l2f_set(torch::Tensor w) {
TORCH_CHECK(w.numel() * w.element_size() == 8192LL * 8192, "w5_l2f_set: the unpooler's [8192, 4096] bf16 weights");
const uint8_t* p = reinterpret_cast<const uint8_t*>(w.data_ptr());
int z[3] = {0, 0, 0};
cudaMemcpyToSymbol(g_w5l2f, &p, sizeof(p));
cudaMemcpyToSymbol(g_w5l2fq, z, sizeof(z));
}
void w5_trace_clear() {
static long long z[132][26][6] = {};
cudaMemcpyToSymbol(g_w5tr, z, sizeof(z));
}
torch::Tensor w5_ck_read() {
auto t = torch::zeros({132, 344}, torch::dtype(torch::kInt64));
return t;
}
""")
okc_moe_w5_CPP_SRC = r"""
#include <torch/extension.h>
void w5_run(torch::Tensor w13c, torch::Tensor g13, torch::Tensor w2c, torch::Tensor g2, torch::Tensor post_w,
torch::Tensor plan, torch::Tensor route_w, torch::Tensor token_route, torch::Tensor ss, torch::Tensor X,
torch::Tensor inter_k, torch::Tensor y, torch::Tensor out, torch::Tensor scr, torch::Tensor sctl,
int64_t nsplit, torch::Tensor dscr);
torch::Tensor w5_trace_read();
void w5_trace_clear();
void w5_l2f_set(torch::Tensor w);
torch::Tensor w5_wd_read();
void w5_insc(torch::Tensor p, int64_t nparts, int64_t rstride, torch::Tensor w2p, torch::Tensor ids, torch::Tensor weights,
torch::Tensor rank, torch::Tensor local_start, torch::Tensor fill, torch::Tensor route_token,
torch::Tensor route_w, torch::Tensor token_route, int64_t early, int64_t zero);
torch::Tensor w5_prog_read();
torch::Tensor w5_stg_read();
torch::Tensor w5_ck_read();
torch::Tensor w5_rbase_maps(std::vector<torch::Tensor> weights);
void w5_rbase_set(torch::Tensor maps, torch::Tensor formats, torch::Tensor offsets, torch::Tensor norm, int64_t scale8);
void w5_sparse_set(torch::Tensor records, torch::Tensor ranges, torch::Tensor items, torch::Tensor norm, int64_t scale8);
torch::Tensor w5_stripe_maps(std::vector<torch::Tensor> weights, int group);
void w5_stripe_set(torch::Tensor maps);
torch::Tensor w5_sparse_maps(std::vector<torch::Tensor> weights, int padded);
void w5_sparse_maps_set(torch::Tensor maps);
"""
okc_moe_w5__ext = {}
def okc_moe_w5_module(flags=''):
	flags = ' '.join(('' + ' ' + flags).replace(',', ' ').split())
	if okc_moe_w5__spre_requested(flags, 'W5_STRIPE_DYN'):
		flags = ' '.join((f for f in flags.split() if not f.startswith(('-DW5_STRIPE_G=', '-DW5_STRIPE_ALLOC='))))
	if okc_moe_w5__spre_requested(flags, 'W5_SPEX_TMA'):
		flags = ' '.join((f for f in flags.split() if not f.startswith(('-DW5_SPEX_GPAD=', '-DW5_SPEX_ALLOC='))))
	if not any((f.startswith('-DW5_BPART=') for f in flags.split())):
		flags = ('-DW5_BPART=' + '1' + ' ' + flags).strip()
	flags = ('-DDQ_MC=1 ' + flags).strip()
	if flags not in okc_moe_w5__ext:
		tag = ''.join((c for c in flags if c.isalnum()))[:40] + hashlib.md5(flags.encode()).hexdigest()[:8]
		rebase = bool(okc_moe_w5__spre_requested(flags, 'W5_RBASE'))
		sparse = bool(okc_moe_w5__spre_requested(flags, 'W5_SPEX'))
		striped = bool(okc_moe_w5__spre_requested(flags, 'W5_STRIPE'))
		sparse_tma = bool(okc_moe_w5__spre_requested(flags, 'W5_SPEX_TMA'))
		okc_moe_w5__ext[flags] = load_inline(name='okc_moe_w5' + tag + '', cpp_sources=okc_moe_w5_CPP_SRC, cuda_sources=okc_moe_w5_CUDA_SRC, functions=['w5_run', 'w5_trace_read', 'w5_trace_clear', 'w5_wd_read', 'w5_prog_read', 'w5_insc', 'w5_l2f_set', 'w5_stg_read', 'w5_ck_read'] + (['w5_rbase_maps', 'w5_rbase_set'] if rebase else []) + (['w5_sparse_set'] if sparse else []) + (['w5_sparse_maps', 'w5_sparse_maps_set'] if sparse_tma else []) + (['w5_stripe_maps', 'w5_stripe_set'] if striped else []), extra_cuda_cflags=[*flags.split(), '-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '--expt-relaxed-constexpr'], extra_ldflags=['-lcuda'] if rebase or striped or sparse_tma else [], verbose=False)
	return okc_moe_w5__ext[flags]
okc_moe_w5_SPLIT = 66
def okc_moe_w5_set_l2f(w, flags=''):
	okc_moe_w5_module(flags).w5_l2f_set(w)
def okc_moe_w5__spre_requested(flags, key='W5_SPRE'):
	value = 0
	for flag in ('' + ' ' + flags).replace(',', ' ').split():
		if flag.startswith('-D' + key + '='):
			value = int(flag.split('=', 1)[1])
	return value
def okc_moe_w5__sparse_scale_pack(source):
	bitpos = (((15, 8, 7, 6), (31, 24, 23, 22)), ((2, 27, 26, 25), (18, 11, 10, 9)), ((5, 30, 29, 28), (21, 14, 13, 12)), ((3, 1, 0, 4), (19, 17, 16, 20)))
	raw = source.view(torch.uint8).reshape(-1, 64, 8, 1152)
	sf = raw[..., 1024:].reshape(-1, 64, 8, 2, 32, 2).to(torch.int32)
	bad = (sf < 168) | (sf > 199)
	ix = bad.nonzero()
	rb, kc, pair, half, lane, side = ix.unbind(-1)
	row = rb * 256 + pair * 32 + half * 16 + lane // 4 + 8 * side
	kbase = kc * 64 + lane % 4 * 16
	order = (row * 256 + kbase // 16).argsort()
	row, kbase = (row[order], kbase[order])
	rb, kc, pair, half, lane, side = (v[order] for v in (rb, kc, pair, half, lane, side))
	words = raw[..., :1024].contiguous().view(torch.int32).reshape(-1, 64, 8, 2, 32, 4)
	ew = words[rb, kc, pair, half, lane].to(torch.int64) & 4294967295
	codes = []
	for j in range(16):
		p0, second = (2 * (j % 4 // 2), j % 2)
		code = torch.zeros_like(row)
		for role in range(4):
			bit0, bit1 = (bitpos[p0][second][role], bitpos[p0 + 1][second][role])
			shift = torch.where(side == 0, bit0, bit1)
			code |= (ew[:, j // 4] >> shift & 1) << 3 - role
		codes.append(code)
	packed_codes = []
	for h in (0, 8):
		packed_codes.append(sum((codes[h + j] << 4 * j for j in range(8))))
	original_sf = sf[rb, kc, pair, half, lane, side].to(torch.int64)
	records = torch.stack((packed_codes[0], packed_codes[1], kbase | original_sf << 16, row % 256), dim=-1).to(torch.int32).contiguous()
	count = torch.bincount(row, minlength=raw.shape[0] * 256)
	end = count.cumsum(0)
	ranges = torch.stack((end - count, end), dim=-1).to(torch.int32).contiguous()
	items = (count.reshape(-1, 256).sum(-1) != 0).to(torch.int32)
	masks = [sum((1 << bit for p in (s, s + 2) for v in bitpos[p] for bit in v)) for s in (0, 1)]
	clear = bad[..., 0].to(torch.int64) * masks[0] | bad[..., 1].to(torch.int64) * masks[1]
	dense_words = (words.to(torch.int64) & ~clear[..., None]).to(torch.int32)
	delta = (sf - 168).clamp(0, 31)
	delta = torch.cat((delta, torch.zeros_like(delta[..., :1, :])), dim=-2)
	delta = delta.reshape(-1, 64, 8, 2, 11, 3, 2)
	shift = torch.arange(3, device=source.device, dtype=torch.int32) * 5
	fields = (delta[..., 0] << shift | delta[..., 1] << shift + 16).sum(-1).to(torch.int32)
	compact = torch.zeros((*raw.shape[:-1], 1120), device=source.device, dtype=torch.uint8)
	compact[..., :1024].copy_(dense_words.contiguous().view(torch.uint8).reshape(*raw.shape[:-1], 1024))
	compact[..., 1024:1112].copy_(fields.contiguous().view(torch.uint8).reshape(*raw.shape[:-1], 88))
	compact[..., 1112:1116].copy_(torch.tensor([0, 124, 0, 124], device=source.device, dtype=torch.uint8))
	return (compact, records, ranges, items, bool((sf <= 198).all()))
def okc_moe_w5_prepare_sparse(st, norm_weight):
	prepared = [okc_moe_w5__sparse_scale_pack(s) for s in (st['w13f'][3], st['w2f'][2])]
	a, b = prepared
	ranges = torch.cat((a[2], b[2] + a[1].shape[0]))
	bounded = bool(torch.isfinite(norm_weight).all() and (norm_weight.abs() <= 256).all() and torch.isfinite(st['g13']).all() and (st['g13'].abs() <= 256).all() and a[4] and b[4])
	post_bounded = bounded and bool(torch.isfinite(st['g2']).all() and (st['g2'].abs() <= 256).all() and torch.isfinite(st['post_w']).all() and (st['post_w'].abs() <= 256).all())
	records = torch.cat((a[1], b[1]))
	if not records.numel():
		records = torch.zeros((1, 4), device=norm_weight.device, dtype=torch.int32)
	items = torch.cat((a[3], b[3]))
	shift = torch.arange(32, device=norm_weight.device, dtype=torch.int64)
	mask = (items.bool().to(torch.int64).reshape(48, 32) << shift).sum(-1).to(torch.int32)
	metadata = torch.cat((mask, st['g13'].view(torch.int32), st['g2'].view(torch.int32))).cpu().contiguous()
	st['w5_sparse'] = {'weights': (a[0], b[0]), 'records': records, 'ranges': ranges, 'items': items, 'metadata': metadata, 'norm': norm_weight, 'scale8': int(bounded), 'post8': int(post_bounded)}
	return (bounded, [a[1].shape[0], b[1].shape[0]])
def okc_moe_w5_prepare_sparse_tma(st, flags):
	pad = okc_moe_w5__spre_requested(flags, 'W5_SPEX_GPAD')
	allocation = okc_moe_w5__spre_requested(flags, 'W5_SPEX_ALLOC')
	if pad not in (0, 1) or allocation not in (0, 1):
		raise ValueError('unsupported sparse tensor-map control')
	key = (pad, allocation)
	if key not in st.setdefault('w5_sparse_tma', {}):
		weights = st['w5_sparse']['weights']
		if pad:
			expanded = []
			for w in weights:
				p = torch.zeros((w.numel() // 8960, 9216), dtype=torch.uint8, device=w.device)
				p[:, :8960].copy_(w.reshape(-1, 8960))
				expanded.append(p)
			weights = tuple(expanded)
		if allocation:
			moved = []
			for w in weights:
				p = torch.empty(w.numel() + 128, dtype=torch.uint8, device=w.device)
				v = p[128:].reshape_as(w)
				v.copy_(w)
				moved.append(v)
			weights = tuple(moved)
		maps = okc_moe_w5_module(flags).w5_sparse_maps(list(weights), pad)
		st['w5_sparse_tma'][key] = (weights, maps)
	return key
def okc_moe_w5_run(st, b, out, flags='', nsplit=None):
	if 'w5_scr' not in st:
		st['w5_scr'] = torch.empty(256 * 64 * 128 * 2, dtype=torch.float32, device=out.device)
		st['w5_sctl'] = torch.zeros(2 * 256 + 128, dtype=torch.int32, device=out.device)
		st['w5_dscr'] = torch.empty(132 * 4 * 64 * 128 * 2, dtype=torch.float32, device=out.device)
	sctl = st['w5_sctl']
	if okc_moe_w5__spre_requested(flags, 'W5_NRED'):
		if 'w5_nctl' not in st:
			st['w5_nctl'] = torch.zeros(2 * 256 + 128 + 256 * 8 + 8 * 32 + 32, dtype=torch.int32, device=out.device)
		sctl = st['w5_nctl']
	w13, w2 = (st['w13f'][3], st['w2f'][2])
	spre = okc_moe_w5__spre_requested(flags)
	if spre:
		spre_key = 'w5_spre_mixed' if okc_moe_w5__spre_requested(flags, 'W5_SPRE_NMAX') else 'w5_spre'
		if st.get(spre_key) is None or (spre == 2 and st.get('w5_spre_base_chunks', 1) != 64):
			flags += ' -UW5_SPRE -DW5_SPRE=0'
		else:
			w13, w2 = st[spre_key]
	rb_pair_key = 'w5_rbase_pairpad' if okc_moe_w5__spre_requested(flags, 'W5_RBASE') == 10 else 'w5_rbase_pair'
	if okc_moe_w5__spre_requested(flags, 'W5_RBASE') >= 9 and st[rb_pair_key].get('fallback'):
		flags += ' -UW5_RBASE -DW5_RBASE=8'
	mod = okc_moe_w5_module(flags)
	if okc_moe_w5__spre_requested(flags, 'W5_STRIPE'):
		key = (okc_moe_w5__spre_requested(flags, 'W5_STRIPE'), okc_moe_w5__spre_requested(flags, 'W5_STRIPE_G') or 4)
		if okc_moe_w5__spre_requested(flags, 'W5_STRIPE_DYN'):
			key += (okc_moe_w5__spre_requested(flags, 'W5_STRIPE_ALLOC'),)
		(w13, w2), maps = st['w5_stripe'][key]
		mod.w5_stripe_set(maps)
	if okc_moe_w5__spre_requested(flags, 'W5_SPEX'):
		spx = st['w5_sparse']
		w13, w2 = spx['weights']
		scale8 = spx['scale8'] and (not okc_moe_w5__spre_requested(flags, 'W5_SPEX_POST') or spx['post8'])
		items = spx['metadata'] if okc_moe_w5__spre_requested(flags, 'W5_SPEX_META') else spx['items']
		mod.w5_sparse_set(spx['records'], spx['ranges'], items, spx['norm'], scale8)
		if okc_moe_w5__spre_requested(flags, 'W5_SPEX_TMA'):
			key = (okc_moe_w5__spre_requested(flags, 'W5_SPEX_GPAD'), okc_moe_w5__spre_requested(flags, 'W5_SPEX_ALLOC'))
			(w13, w2), maps = st['w5_sparse_tma'][key]
			mod.w5_sparse_maps_set(maps)
	if okc_moe_w5__spre_requested(flags, 'W5_RBASE'):
		key = rb_pair_key if okc_moe_w5__spre_requested(flags, 'W5_RBASE') >= 9 else 'w5_rbase_xor' if okc_moe_w5__spre_requested(flags, 'W5_RBASE') >= 8 else 'w5_rbase'
		rb = st[key]
		mod.w5_rbase_set(rb['maps'], rb['formats'], rb['offsets'], rb['norm'], rb['scale8'])
	mod.w5_run(w13, st['g13'], w2, st['g2'], st['post_w'], b['plan'], b['route_w'], b['token_route'], b['ss'], b['X'], b['inter_k'], b['y'], out, st['w5_scr'], sctl, okc_moe_w5_SPLIT if nsplit is None else nsplit, st['w5_dscr'])

# ---- fa1.py as okc_fa1
okc_fa1_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define FA_DSM_BF16 1
#define FA_GLOBAL_BF16 1
#define FA_FOLD8 0
#define FA_FOLD1 0
#define FA_S8 (FA_FOLD8 ? 3 : 4)
#define FA_S1 4
#define FA_TRIG 1
#define FA_PEXP 4
#define FA_NPW8 8
#define FA_NCW1 8
#define FA_NPW1 (FA_NCW1 == 16 ? 8 : 16)
#define FA_MERGE8 2
#define FA_MERGE1 2
#define FA_CLB 0
#define FA_PRE8 4
#define FA_ENTP8 1
#define FA_NFIN8 8
#define FA_NFIN1 4
#define FA_FIN2 0
#define FA_WPACE 1
#define FA_SENT 1
#define FA_SENTV 0xFFFFFFFFu
#define FA_SPIN 200
#define FA_ABL 0
#define FA_MABS 0
#define PCLK(v) do {} while (0)
#define PACC(k) do {} while (0)
#define FA_RGO 1
#define FA_NOFIN8 0

#define FA_COMPACT8 (FA_MERGE8 == 2 && !FA_NOFIN8 && !FA_FOLD8)

namespace {
constexpr int HQ = 16, HKV = 2, HD = 64, GROUP = 8, KT = 64, QKV = 2304, CX = 8, NCL = 15, NCTA = NCL * CX;
constexpr int STAGE = 2 * KT * 128, KSTAGE = KT * 128;
constexpr int OK = 1024, OKCH = OK / 64, OTILE = 2048, OBLK = 4 * OKCH * OTILE;
constexpr int ZOFF = 16384;
constexpr int VT = 72 * 64;
constexpr int PRW = 68;
constexpr int ECAP = 1024;

template <int L>
struct Cfg {
static constexpr int NCW = L == 8 ? 16 : FA_NCW1, NPW = L == 8 ? FA_NPW8 : FA_NPW1, NT = 32 * (NCW + NPW);
static constexpr int KPW = KT / NPW;
static constexpr int REGS = 80, PREG = 32, CREG = L == 8 || NCW == 16 ? 104 : 112;
static_assert(NCW * 32 * CREG + NPW * 32 * PREG <= NT * REGS && NT * REGS <= 65536 && KPW % 4 == 0, "warps");
};

template <int L>
struct Smem {
static constexpr int PRW = L == 8 && FA_COMPACT8 && FA_DSM_BF16 ? 36 : 68;

static constexpr bool FOLD = L == 8 ? FA_FOLD8 : FA_FOLD1;
static constexpr int S = L == 8 ? FA_S8 : FA_S1;
static constexpr int R = 16 * L;
static constexpr int RING = 0;
static constexpr int VTO = S * STAGE;
static constexpr int QO = VTO + (L == 8 ? 8 * VT : 0);
static constexpr int NEWO = QO + (L == 8 ? 2 * 64 * HD : HQ * HD);
static constexpr int ENTO = NEWO + L * 256;
static constexpr int RCVD = ENTO + ECAP * 4;
static constexpr int BARO = RCVD + (FA_CLB ? 0 : R * PRW * 4);
static constexpr int WO = (BARO + (2 * S + 8) * 8 + 16 + 1023) / 1024 * 1024;
static constexpr int bytes = FOLD ? WO + OBLK : BARO + (2 * S + 8) * 8 + 16;
static_assert(bytes <= 232448, "227 KB of shared memory");
static constexpr int MERGE = L == 8 ? FA_MERGE8 : FA_MERGE1;
static_assert(!FOLD || MERGE == 2, "the fold runs after the two-level merge");
static constexpr int STG = 0, CMB = R * PRW * 4;
static constexpr int RCV = FA_CLB ? R * PRW * 4 : RCVD;
static_assert(!FA_CLB || RCV + R * PRW * 4 <= NEWO, "the merge's receive buffer");
static_assert(CMB + 36 * 256 * 4 <= NEWO && CMB + 20 * 7 * 2 * 32 * 4 <= NEWO, "merge buffers inside the ring / V^T / Q");
};

__device__ __forceinline__ void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t a, int parity) {
asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_mbar_arrive(uint32_t a) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async16(uint32_t raddr, uint4 d, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(raddr), "r"(d.x), "r"(d.y), "r"(d.z), "r"(d.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint8_t to_e4m3(float v) { return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }

__device__ __forceinline__ uint64_t wg_desc(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(1024 >> 4) << 16) | ((uint64_t)(128 >> 4) << 32);
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint64_t wg_desc_sw64(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wg_qk_h(uint32_t* d, uint64_t adesc, uint64_t bdesc, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
: "l"(adesc), "l"(bdesc), "r"(acc));
}
#define O32(d) "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
__device__ __forceinline__ void wg_pv72(float* d, float* l, const uint32_t* a, uint64_t desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: O32(d), "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
__device__ __forceinline__ void wg_qk8(float* d, uint64_t adesc, uint64_t bdesc, int accumulate) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(adesc), "l"(bdesc), "r"(accumulate));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void keepf(float& v) { asm volatile("" : "+f"(v) :: "memory"); }
__device__ __forceinline__ float2 ld_rlx2(const float* p) {
float2 v;
asm volatile("ld.relaxed.gpu.global.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory");
return v;
}

__device__ __forceinline__ uint32_t partial_bf16(float2 v) {
uint32_t word;
asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(word) : "f"(v.x), "f"(v.y));
return word;
}
__device__ __forceinline__ float2 partial_float(uint32_t word) {
return make_float2(__uint_as_float(word << 16), __uint_as_float(word & 0xffff0000u));
}
template<bool COMPACT>
__device__ __forceinline__ void partial_shared_store(float* row, int dim, float2 v) {
if constexpr (COMPACT) reinterpret_cast<uint32_t*>(row)[dim / 2] = partial_bf16(v);
else *reinterpret_cast<float2*>(row + dim) = v;
}
template<bool COMPACT>
__device__ __forceinline__ float2 partial_shared_load(const float* row, int dim) {
if constexpr (COMPACT) return partial_float(reinterpret_cast<const uint32_t*>(row)[dim / 2]);
else return *reinterpret_cast<const float2*>(row + dim);
}
template<bool COMPACT>
__device__ __forceinline__ void partial_global_store(float* row, int dim, float2 v) {
if constexpr (COMPACT) __stcg(reinterpret_cast<uint32_t*>(row) + dim / 2, partial_bf16(v));
else __stcg(reinterpret_cast<float2*>(row + dim), v);
}
template<bool COMPACT, bool POLL>
__device__ __forceinline__ float2 partial_global_load(const float* row, int dim) {
if constexpr (COMPACT) {
uint32_t word;
const uint32_t* ptr = reinterpret_cast<const uint32_t*>(row) + dim / 2;
if constexpr (POLL) asm volatile("ld.relaxed.gpu.global.b32 %0,[%1];" : "=r"(word) : "l"(ptr) : "memory");
else word = __ldcg(ptr);
return partial_float(word);
} else if constexpr (POLL) return ld_rlx2(row + dim);
else return __ldcg(reinterpret_cast<const float2*>(row + dim));
}
template<bool COMPACT>
__device__ __forceinline__ void partial_global_rearm(float* row, int dim, float2 sentinel) {
if constexpr (COMPACT) __stcg(reinterpret_cast<uint32_t*>(row) + dim / 2, uint32_t(FA_SENTV));
else __stcg(reinterpret_cast<float2*>(row + dim), sentinel);
}

__device__ __forceinline__ void keepu(uint32_t& v) { asm volatile("" : "+r"(v) :: "memory"); }
__device__ __forceinline__ float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
uint32_t d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ uint32_t hex2(uint32_t a) { uint32_t d; asm("ex2.approx.f16x2 %0, %1;" : "=r"(d) : "r"(a)); return d; }
__device__ __forceinline__ bool vote_any_v(bool p) {
uint32_t r;
asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nvote.sync.any.pred q, p, 0xffffffff;\nselp.u32 %0, 1, 0, q;\n}"
: "=r"(r) : "r"((uint32_t)p));
return r != 0;
}
__device__ __forceinline__ uint32_t hex2_poly(uint32_t x) {
uint32_t r, nf, f, p, y;
asm("max.f16x2 %0, %1, %2;" : "=r"(x) : "r"(x), "r"(0xCB80CB80u));
asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(0x66006600u));
asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(nf) : "r"(r), "r"(0x66006600u));
asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(f) : "r"(x), "r"(nf));
asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(f), "r"(0x33AD33ADu), "r"(0x39A039A0u));
asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x3C003C00u));
const uint32_t e = r * 1024u - (0x65F165F1u << 10);
asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(y) : "r"(p), "r"(e));
return y;
}
__device__ __forceinline__ bool hgt2_any(uint32_t a, uint32_t b) {
uint32_t r;
asm("{\n.reg .pred p, q;\nsetp.gt.f16x2 p|q, %1, %2;\nor.pred p, p, q;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(r) : "r"(a), "r"(b));
return r != 0;
}
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t a) { uint16_t d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(a)); return d; }
__device__ __forceinline__ uint32_t f2h2(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ float2 h2f2(uint32_t v) { return __half22float2(*reinterpret_cast<__half2*>(&v)); }
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x) { uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ uint32_t pack_h2(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }
}

struct FaArgs {
const float* qkvp;
int nparts;
size_t pstride;
const int64_t* cache_loc;
const float* k_scale;
const float* v_scale;
uint8_t* kc;
uint8_t* vc;
const int* page_table;
const int* seq_lens;
int mkeys;
float scale_log2;
__nv_bfloat16* z;
float* part;
int* cnt;
const unsigned char* wpf;
size_t wbytes;
__nv_bfloat16* o;
};

#define FAT(k) do {} while (0)
#define FATP(k) do {} while (0)

template <int DH>
__device__ __forceinline__ void fin_gate(float2* gv, const float* gsrc, int nparts, size_t pstride) {
#pragma unroll
for (int d = 0; d < DH; d++) gv[d] = make_float2(0.f, 0.f);
for (int p0 = 0; p0 < nparts; p0 += 8) {
float2 gp[8][DH];
#pragma unroll
for (int p = 0; p < 8; p++)
#pragma unroll
for (int d = 0; d < DH; d++)
gp[p][d] = p0 + p < nparts ? __ldcg(reinterpret_cast<const float2*>(gsrc + (size_t)(p0 + p) * pstride + 2 * d)) : make_float2(0.f, 0.f);
#pragma unroll
for (int p = 0; p < 8; p++)
#pragma unroll
for (int d = 0; d < DH; d++) { gv[d].x += gp[p][d].x; gv[d].y += gp[p][d].y; }
}
}
template <int DH, int LPR>
__device__ __forceinline__ void fin_tail(__nv_bfloat162* zv, float2* o, float den, const float2* gv, float vsc);
template <int DH, int LPR>
__device__ __forceinline__ void fin_merge(__nv_bfloat162* zv, const float2* ml, const float2 (*ov)[DH], const float2* gv, float vsc) {
float mx = -INFINITY;
#pragma unroll
for (int j = 0; j < NCL; j++) mx = fmaxf(mx, ml[j].x);
float den = 0.f;
float2 o[DH];
#pragma unroll
for (int d = 0; d < DH; d++) o[d] = make_float2(0.f, 0.f);
#pragma unroll
for (int j = 0; j < NCL; j++) {
const float w = FA_MABS ? 1.f : ml[j].x == -INFINITY ? 0.f : exp2f(ml[j].x - mx);
den += w * ml[j].y;
#pragma unroll
for (int d = 0; d < DH; d++) {
o[d].x += w * ov[j][d].x;
o[d].y += w * ov[j][d].y;
}
}
fin_tail<DH, LPR>(zv, o, den, gv, vsc);
}
template <int DH, int LPR>
__device__ __forceinline__ void fin_tail(__nv_bfloat162* zv, float2* o, float den, const float2* gv, float vsc) {
const float sc = vsc / den;
float ss = 0.f;
#pragma unroll
for (int d = 0; d < DH; d++) {
o[d].x *= sc;
o[d].y *= sc;
ss += __fmaf_rn(o[d].y, o[d].y, __fmul_rn(o[d].x, o[d].x));
}
#pragma unroll
for (int k = LPR / 2; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
const float rn = rsqrtf(ss / HD + 1e-5f);
#pragma unroll
for (int d = 0; d < DH; d++) {
const float g0 = __bfloat162float(__float2bfloat16_rn(gv[d].x)), g1 = __bfloat162float(__float2bfloat16_rn(gv[d].y));
zv[d] = __floats2bfloat162_rn(o[d].x * rn / (1.f + __expf(-g0)), o[d].y * rn / (1.f + __expf(-g1)));
}
}

template <int L>
__global__ void __cluster_dims__(8, 1, 1) __maxnreg__(Cfg<L>::REGS) fa1_kernel(const __grid_constant__ FaArgs A) {
using SM = Smem<L>;
using CF = Cfg<L>;
constexpr bool DSM16 = L == 8 && FA_COMPACT8 && FA_DSM_BF16;
constexpr bool GLOBAL16 = L == 8 && FA_COMPACT8 && FA_GLOBAL_BF16;
constexpr int SPRW = SM::PRW, SMD = DSM16 ? 32 : 64;
constexpr int PRW = GLOBAL16 ? 36 : 68, GMD = GLOBAL16 ? 32 : 64;
constexpr int R = SM::R, NT = CF::NT, NCW = CF::NCW, NPW = CF::NPW, KPW = CF::KPW, S = SM::S;
extern __shared__ __align__(1024) unsigned char smem_raw[];
const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
const uint32_t sb = (sraw + 1023) & ~1023u;
unsigned char* sm = smem_raw + (sb - sraw);
if (SM::bytes + 1024 > 232448 && sb != sraw) __trap();
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
uint32_t r_;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r_));
const int r = (int)r_, c = blockIdx.x;
const bool last = c == NCTA - 1, lastcl = c / CX == NCL - 1;
const uint32_t full0 = sb + SM::BARO, empty0 = full0 + 8 * S, qbar = empty0 + 8 * S, nbar = qbar + 8, mbar = nbar + 8, wbar = mbar + 8, zbar = wbar + 8, ubar = zbar + 8;
FAT(0);
if (tid == 0) {
for (int s = 0; s < S; s++) {
mbar_init(full0 + 8 * s, NPW * 33);
mbar_init(empty0 + 8 * s, 8);
}
mbar_init(qbar, 1);
mbar_init(nbar, 1);
mbar_init(mbar, 1);
mbar_init(wbar, 1);
mbar_init(zbar, 1);
mbar_init(ubar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect(qbar, R * HD);
if (SM::MERGE == 2) mbar_expect(mbar, R * SPRW * 4);
if (last) mbar_expect(nbar, L * 256);
}
const int M = A.mkeys;
const int k0 = (int)((long long)c * M / NCTA), k1 = (int)((long long)(c + 1) * M / NCTA);
const int seq = __ldg(A.seq_lens);
const float ksc = __ldg(A.k_scale), vsc = __ldg(A.v_scale);
const int kst = last ? min(k0, seq) : k0, ken = last ? seq + L : min(k1, seq);
const int nkeys = max(0, ken - kst), nold = last ? seq - kst : nkeys;
const int ntile = (nkeys + KT - 1) / KT;
if (SM::FOLD && tid == 32 && c < 32)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(A.wpf + (size_t)(120 + c / 4) * OBLK + (c % 4) * OKCH * OTILE),
"r"(OKCH * OTILE) : "memory");
int* ent = reinterpret_cast<int*>(sm + SM::ENTO);
constexpr bool ENTP = L == 8 && FA_ENTP8;
if (!ENTP)
for (int i = tid; i < nold; i += NT) ent[i] = __ldg(A.page_table + kst + i);
__syncthreads();
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

if (warp >= NCW) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(CF::PREG));
const int pw = warp - NCW, r4 = lane >> 3, s8 = lane & 7;
if constexpr (ENTP) {
constexpr int EPT = (ECAP + NPW * 32 - 1) / (NPW * 32);
int ev[EPT];
#pragma unroll
for (int k = 0; k < EPT; k++) {
const int i = tid - NCW * 32 + k * NPW * 32;
ev[k] = i < nold ? __ldg(A.page_table + kst + i) : 0;
}
#pragma unroll
for (int k = 0; k < EPT; k++) {
const int i = tid - NCW * 32 + k * NPW * 32;
if (i < nold) ent[i] = ev[k];
}
bar_sync(11, NPW * 32);
} else {
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}
int wnext = 0;
auto issue_w = [&](int n) {
if (SM::FOLD && pw == 0 && lane == 0) {
if (wnext == 0) mbar_expect(wbar, OBLK);
for (int k = 0; k < n && wnext < OBLK / 16384; k++, wnext++)
bulk_g2s(sb + SM::WO + wnext * 16384, A.wpf + (size_t)c * OBLK + wnext * 16384, 16384, wbar);
}
};
#pragma unroll 1
for (int t = 0; t < ntile; t++) {
const int s = t % S;
if (t >= S) mbar_wait(empty0 + 8 * s, ((t / S) - 1) & 1);
if (t == (L == 8 ? FA_PRE8 : S) && t < S) mbar_wait(ubar, 0);
if (t >= S) issue_w(FA_WPACE);
const uint32_t st = sb + SM::RING + s * STAGE;
bool zf = false, has_new = false;
#pragma unroll
for (int j = 0; j < KPW / 4; j++) {
const int key = KPW * pw + 4 * j + r4, idx = t * KT + key;
const int row = idx < nold ? ent[idx] : (idx < nkeys ? -1 : -2);
const uint32_t off = key * 128 + ((s8 ^ (key & 7)) << 4);
if (row >= 0) {
cp16(st + off, A.kc + (size_t)row * (HKV * HD) + s8 * 16);
cp16(st + KSTAGE + off, A.vc + (size_t)row * (HKV * HD) + s8 * 16);
} else if (row == -2) {
asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(st + KSTAGE + off), "r"(0) : "memory");
zf = true;
} else {
has_new = true;
}
}
cp_mbar_arrive(full0 + 8 * s);
if (__any_sync(0xffffffffu, has_new)) {
mbar_wait(nbar, 0);
for (int i = lane; i < L * 16; i += 32) {
const int tt = i >> 4, part = (i >> 3) & 1, ch = i & 7;
const int key = nold + tt - t * KT;
if (key >= KPW * pw && key < KPW * pw + KPW)
*reinterpret_cast<uint4*>(sm + SM::RING + s * STAGE + part * KSTAGE + key * 128 + ((ch ^ (key & 7)) << 4)) =
*reinterpret_cast<const uint4*>(sm + SM::NEWO + tt * 256 + part * 128 + ch * 16);
}
zf = true;
}
if (zf) fence_async();
__syncwarp();
if (lane == 0) mbar_arrive(full0 + 8 * s);
if (t == S - 1) FATP(1);
}
issue_w(OBLK / 16384);
if constexpr (ENTP) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
FATP(15);
bar_sync(12, NT);
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CF::REGS));
} else {
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CF::CREG));
if (FA_RGO) asm volatile("bar.arrive 12, %0;" :: "n"(NT) : "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
FAT(2);
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
{
const int slot = tid >> 4, j = tid & 15;
const int tok = L == 8 ? r : 0;
int col = -1, kind = 0;
if (L == 8 ? slot < 16 : slot < 2) col = (L == 8 ? slot : 2 * r + slot) * HD;
if (lastcl) {
const int u = L == 8 ? slot - 16 : (slot == 2 && r < 4 ? r : -1);
if (u >= 0 && u < 4) { kind = u < 2 ? 1 : 2; col = (HQ + (u < 2 ? 0 : HKV)) * HD + (u & 1) * HD; }
}
const float* in = A.qkvp + (size_t)tok * QKV + 4 * j;
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p0 = 0; p0 < A.nparts; p0 += 8) {
float4 w[8];
#pragma unroll
for (int i = 0; i < 8; i++)
w[i] = p0 + i < A.nparts && col >= 0 ? __ldcg(reinterpret_cast<const float4*>(in + col + (size_t)(p0 + i) * A.pstride))
: make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int i = 0; i < 8; i++) { v.x += w[i].x; v.y += w[i].y; v.z += w[i].z; v.w += w[i].w; }
}
FAT(3);
if (L == 8 && FA_PRE8 < S) {
bar_sync(9, NCW * 32);
if (tid == 0) mbar_arrive(ubar);
}
const __nv_bfloat162 ba = __floats2bfloat162_rn(v.x, v.y), bb = __floats2bfloat162_rn(v.z, v.w);
const float y0 = __low2float(ba), y1 = __high2float(ba), y2 = __low2float(bb), y3 = __high2float(bb);
float ss = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
#pragma unroll
for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float sc = kind == 2 ? 1.f / vsc : kind == 1 ? rsqrtf(ss / HD + 1e-5f) / ksc : rsqrtf(ss / HD + 1e-5f);
const uint32_t w0 = (uint32_t)to_e4m3(y0 * sc) | ((uint32_t)to_e4m3(y1 * sc) << 8) | ((uint32_t)to_e4m3(y2 * sc) << 16) |
((uint32_t)to_e4m3(y3 * sc) << 24);
const uint32_t w1 = __shfl_down_sync(0xffffffffu, w0, 1), w2 = __shfl_down_sync(0xffffffffu, w0, 2),
w3 = __shfl_down_sync(0xffffffffu, w0, 3);
const int ch = j >> 2;
if ((j & 3) == 0 && col >= 0) {
const uint4 d = make_uint4(w0, w1, w2, w3);
if (kind == 0) {
const int hq = col / HD;
const uint32_t dst = L == 8 ? sb + SM::QO + (hq >> 3) * 4096 + (ch * 8 + r) * 128 + (hq & 7) * 16
: sb + SM::QO + (hq >> 3) * 512 + ch * 128 + (hq & 7) * 16;
#pragma unroll
for (int pr = 0; pr < CX; pr++) st_async16(mapa(dst, pr), d, mapa(qbar, pr));
} else {
const int hk = (col / HD - HQ) & 1, isv = kind == 2;
const size_t dst = (size_t)A.cache_loc[tok] * (HKV * HD) + hk * HD + ch * 16;
*reinterpret_cast<uint4*>((isv ? A.vc : A.kc) + dst) = d;
st_async16(mapa(sb + SM::NEWO + tok * 256 + isv * 128 + hk * HD + ch * 16, CX - 1), d, mapa(nbar, CX - 1));
}
}
}
if (FA_TRIG == 1) asm volatile("griddepcontrol.launch_dependents;");
mbar_wait(qbar, 0);
fence_async();
FAT(4);
if constexpr (L == 8) {
const int wg = warp >> 2, h = wg >> 1, par = wg & 1, mt = warp & 3, wtid = tid & 127;
const uint32_t vt0 = sb + SM::VTO + wg * 2 * VT;
asm volatile("st.shared.v2.u32 [%0], {%1, %1};" :: "r"(vt0 + (wtid >> 6) * VT + 4096 + (wtid & 63) * 8), "r"(0x38383838u) : "memory");
float m_a = -1e30f, m_b = -1e30f;
float acc[32];
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
float lsum[4] = {0.f, 0.f, 0.f, 0.f};
float lf[2] = {0.f, 0.f};
const float scale_log2 = A.scale_log2;
const uint32_t c2 = f2h2(scale_log2, scale_log2);
uint32_t nma = f2h2(1e4f, 1e4f), nmb = nma;
const float inv_scale = 1.f / scale_log2;
uint32_t thr = 0xFC00FC00u;
const int vw = lane >> 2, vq = lane & 3;
const uint32_t vsrc0 = KSTAGE + (16 * mt + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128;
const uint32_t vsoff0 = vsrc0 + (((4 * h + 0 + (lane >> 4)) ^ (lane & 7)) << 4);
const uint32_t vsoff1 = vsrc0 + (((4 * h + 2 + (lane >> 4)) ^ (lane & 7)) << 4);
const uint32_t vdoff = 64 * 2 * vw + ((mt ^ (vw & 3)) << 4) + 4 * vq;
const int ra = mt * 16 + g, rb = ra + 8;
const int lim_all = nold;
const int pa = (last ? lim_all + ra / 8 + 1 : lim_all) - 1, pb = (last ? lim_all + rb / 8 + 1 : lim_all) - 1;
const uint32_t qs = sb + SM::QO + h * 4096;
const uint64_t qd0 = wg_desc(qs), qd1 = wg_desc(qs + 2 * 1024);
#pragma unroll 1
for (int t = par; t < ntile; t += 2) {
const int stage = t % S;
const uint32_t st = sb + stage * STAGE;
const uint32_t vbuf = vt0 + ((t >> 1) & 1) * VT;
PCLK(c0);
mbar_wait(full0 + 8 * stage, (t / S) & 1);
if (t == 0) FAT(5);
PCLK(c1); PACC(0);
if (!(FA_ABL & 4)) {
uint32_t r0[4], r1[4];
ldsm_x4_t(r0, st + vsoff0);
ldsm_x4_t(r1, st + vsoff1);
const uint32_t vd = vbuf + vdoff;
const uint32_t x0[4] = {__byte_perm(r0[0], r0[1], 0x6420), __byte_perm(r0[0], r0[1], 0x7531),
__byte_perm(r0[2], r0[3], 0x6420), __byte_perm(r0[2], r0[3], 0x7531)};
const uint32_t x1[4] = {__byte_perm(r1[0], r1[1], 0x6420), __byte_perm(r1[0], r1[1], 0x7531),
__byte_perm(r1[2], r1[3], 0x6420), __byte_perm(r1[2], r1[3], 0x7531)};
#pragma unroll
for (int e = 0; e < 4; e++) {
asm volatile("st.shared.b32 [%0], %1;" :: "r"(vd + 64 * (16 * (e >> 1) + (e & 1))), "r"(x0[e]) : "memory");
asm volatile("st.shared.b32 [%0], %1;" :: "r"(vd + 64 * (32 + 16 * (e >> 1) + (e & 1))), "r"(x1[e]) : "memory");
}
}
PCLK(c0); PACC(1);
fence_async();
bar_sync(1 + wg, 128);
PCLK(c1); PACC(2);
uint32_t sh[16];
#pragma unroll
for (int i = 0; i < 16; i++) { sh[i] = 0u; keepu(sh[i]); }
wg_fence();
wg_qk_h(sh, qd0, wg_desc_sw128(st + h * 64), 0);
wg_qk_h(sh, qd1, wg_desc_sw128(st + h * 64 + 32), 1);
wg_commit();
wg_wait0();
#pragma unroll
for (int i = 0; i < 16; i++) keepu(sh[i]);
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * stage);
PCLK(c0); PACC(3);
const int kbase = t * KT;
if (kbase + KT > lim_all) {
#pragma unroll
for (int nn = 0; nn < 8; nn++)
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
const int kp = kbase + nn * 8 + 2 * q, pq = rr ? pb : pa;
const uint32_t lo = kp > pq ? 0xFC00u : 0u, hi = kp + 1 > pq ? 0xFC000000u : 0u;
const uint32_t keep = (lo ? 0u : 0xFFFFu) | (hi ? 0u : 0xFFFF0000u);
sh[2 * nn + rr] = (sh[2 * nn + rr] & keep) | lo | hi;
}
}
uint32_t pf[2][4];
{
const uint32_t mxa = hmax2(hmax2(hmax2(sh[0], sh[2]), hmax2(sh[4], sh[6])), hmax2(hmax2(sh[8], sh[10]), hmax2(sh[12], sh[14])));
const uint32_t mxb = hmax2(hmax2(hmax2(sh[1], sh[3]), hmax2(sh[5], sh[7])), hmax2(hmax2(sh[9], sh[11]), hmax2(sh[13], sh[15])));
uint32_t mx = hmax2(__byte_perm(mxa, mxb, 0x5410), __byte_perm(mxa, mxb, 0x7632));
{
mx = hmax2(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
mx = hmax2(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
const float2 mxf = h2f2(mx);
const float nxa = mxf.x * scale_log2, nxb = mxf.y * scale_log2;
const bool ua = nxa > m_a, ub = nxb > m_b;
const uint32_t na2 = f2h2(8.f - nxa, 8.f - nxa), nb2 = f2h2(8.f - nxb, 8.f - nxb);
nma = ua ? na2 : nma;
nmb = ub ? nb2 : nmb;
const float mna = ua ? 8.f - h2f2(na2).x : m_a, mnb = ub ? 8.f - h2f2(nb2).x : m_b;
const float ca = ua ? ex2f(m_a - mna) : 1.f, cb = ub ? ex2f(m_b - mnb) : 1.f;
m_a = mna;
m_b = mnb;
lf[0] *= ca;
lf[1] *= cb;
lsum[0] *= ca;
lsum[1] *= ca;
lsum[2] *= cb;
lsum[3] *= cb;
#pragma unroll
for (int nn = 0; nn < 8; nn++) {
acc[4 * nn] *= ca;
acc[4 * nn + 1] *= ca;
acc[4 * nn + 2] *= cb;
acc[4 * nn + 3] *= cb;
}
}
if (false) {
mx = hmax2(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
mx = hmax2(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
const float2 mxf = h2f2(mx);
const float nxa = mxf.x * scale_log2, nxb = mxf.y * scale_log2;
if (nxa > m_a) {
nma = f2h2(8.f - nxa, 8.f - nxa);
const float mn = 8.f - h2f2(nma).x, ca = ex2f(m_a - mn);
m_a = mn;
lf[0] *= ca;
lsum[0] *= ca;
lsum[1] *= ca;
#pragma unroll
for (int nn = 0; nn < 8; nn++) { acc[4 * nn] *= ca; acc[4 * nn + 1] *= ca; }
}
if (nxb > m_b) {
nmb = f2h2(8.f - nxb, 8.f - nxb);
const float mn = 8.f - h2f2(nmb).x, cb = ex2f(m_b - mn);
m_b = mn;
lf[1] *= cb;
lsum[2] *= cb;
lsum[3] *= cb;
#pragma unroll
for (int nn = 0; nn < 8; nn++) { acc[4 * nn + 2] *= cb; acc[4 * nn + 3] *= cb; }
}
thr = f2h2(m_a * inv_scale, m_b * inv_scale);
}
PCLK(c1); PACC(4);
uint32_t e8[16];
#pragma unroll
for (int i = 0; i < 16; i++) {
const uint32_t xa = hfma2(sh[i], c2, (i & 1) ? nmb : nma);
const bool poly = FA_PEXP > 8 ? (i & 1) || (i >> 1) < FA_PEXP - 8 : (i & 1) && (i >> 1) < FA_PEXP;
const uint32_t xe = poly ? hex2_poly(xa) : hex2(xa);
const float2 xf = h2f2(xe);
lf[i & 1] += xf.x + xf.y;
e8[i] = e4m3x2_h2(xe);
}
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
pf[kk][0] = e8[8 * kk] | (e8[8 * kk + 2] << 16);
pf[kk][1] = e8[8 * kk + 1] | (e8[8 * kk + 3] << 16);
pf[kk][2] = e8[8 * kk + 4] | (e8[8 * kk + 6] << 16);
pf[kk][3] = e8[8 * kk + 5] | (e8[8 * kk + 7] << 16);
}
PCLK(c0); PACC(5);
}
#pragma unroll
for (int i = 0; i < 32; i++) keepf(acc[i]);
#pragma unroll
for (int kk = 0; kk < 2; kk++)
#pragma unroll
for (int i = 0; i < 4; i++) keepu(pf[kk][i]);
wg_fence();
wg_pv72(acc, lsum, pf[0], wg_desc_sw64(vbuf));
wg_pv72(acc, lsum, pf[1], wg_desc_sw64(vbuf) + 2);
wg_commit();
wg_wait0();
#pragma unroll
for (int i = 0; i < 32; i++) keepf(acc[i]);
#pragma unroll
for (int i = 0; i < 4; i++) keepf(lsum[i]);
PCLK(c1); PACC(6);
}
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
float lt = lf[rr];
lt += __shfl_xor_sync(0xffffffffu, lt, 1);
lt += __shfl_xor_sync(0xffffffffu, lt, 2);
lsum[2 * rr] = lt;
}
FAT(6);
bar_sync(9, NCW * 32);
FAT(12);
float* cmb = reinterpret_cast<float*>(sm + SM::CMB) + (h * 4 + mt) * 32 + lane;
constexpr int CS = 256;
if (par == 1) {
cmb[0] = m_a; cmb[CS] = m_b; cmb[2 * CS] = lsum[0]; cmb[3 * CS] = lsum[2];
#pragma unroll
for (int i = 0; i < 32; i++) cmb[(4 + i) * CS] = acc[i];
}
bar_sync(9, NCW * 32);
FAT(13);
if (par == 0) {
float pv[36];
#pragma unroll
for (int i = 0; i < 36; i++) pv[i] = cmb[i * CS];
const float pma = pv[0], pmb = pv[1];
const float na = fmaxf(m_a, pma), nb = fmaxf(m_b, pmb);
const float a0 = ex2f(m_a - na), a1 = ex2f(pma - na), b0 = ex2f(m_b - nb), b1 = ex2f(pmb - nb);
const float la = lsum[0] * a0 + pv[2] * a1, lb = lsum[2] * b0 + pv[3] * b1;
float* stg = reinterpret_cast<float*>(sm + SM::STG);
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
const int row = rr ? rb : ra, i = (row >> 3) * 16 + h * GROUP + (row & 7);
const float x = rr ? b0 : a0, y = rr ? b1 : a1;
#pragma unroll
for (int nn = 0; nn < 8; nn++)
partial_shared_store<DSM16>(stg + i * SPRW, nn * 8 + 2 * q,
make_float2(acc[4 * nn + 2 * rr] * x + pv[4 + 4 * nn + 2 * rr] * y, acc[4 * nn + 2 * rr + 1] * x + pv[4 + 4 * nn + 2 * rr + 1] * y));
const float mm = rr ? nb : na;
if (q == 0) *reinterpret_cast<float2*>(stg + i * SPRW + SMD) = make_float2(mm <= -1e29f ? -INFINITY : mm, rr ? lb : la);
}
}
} else {
const int dwg = warp >> 2, h = NCW == 16 ? dwg >> 1 : dwg, dpar = NCW == 16 ? dwg & 1 : 0, ksl = warp & 3;
const uint32_t qb0 = sb + SM::QO + h * 512;
const uint64_t qdesc = (uint64_t)0 | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(128 >> 4) << 32);
const float scale_log2 = A.scale_log2;
const int lim = nold + (last ? 1 : 0);
float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
float acc[4][4];
#pragma unroll
for (int d = 0; d < 4; d++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[d][i] = 0.f;
#pragma unroll 1
for (int u = dpar; u < ntile; u += NCW / 8) {
const int stage = u % S;
mbar_wait(full0 + 8 * stage, (u / S) & 1);
if (u == 0) FAT(5);
fence_async();
const uint32_t st = sb + stage * STAGE;
float sc[4] = {0.f, 0.f, 0.f, 0.f};
wg_fence();
wg_qk8(sc, wg_desc_sw128(st + h * 64), qdesc | ((qb0 >> 4) & 0x3FFF), 0);
wg_qk8(sc, wg_desc_sw128(st + h * 64 + 32), qdesc | (((qb0 + 256) >> 4) & 0x3FFF), 1);
wg_commit();
wg_wait0();
#pragma unroll
for (int i = 0; i < 4; i++) keepf(sc[i]);
const int kb = u * KT + ksl * 16;
#pragma unroll
for (int i = 0; i < 4; i++) sc[i] *= scale_log2;
if (kb + 16 > lim) {
if (kb + g >= lim) { sc[0] = -INFINITY; sc[1] = -INFINITY; }
if (kb + g + 8 >= lim) { sc[2] = -INFINITY; sc[3] = -INFINITY; }
}
float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
}
mx0 = fmaxf(mx0, m0);
mx1 = fmaxf(mx1, m1);
if (__any_sync(0xffffffffu, mx0 != m0 || mx1 != m1)) {
const float c0 = ex2f(m0 - mx0), c1 = ex2f(m1 - mx1);
l0 *= c0;
l1 *= c1;
#pragma unroll
for (int d = 0; d < 4; d++) { acc[d][0] *= c0; acc[d][1] *= c1; acc[d][2] *= c0; acc[d][3] *= c1; }
m0 = mx0;
m1 = mx1;
}
const float p0 = ex2f(sc[0] - m0), p1 = ex2f(sc[1] - m1), p2 = ex2f(sc[2] - m0), p3 = ex2f(sc[3] - m1);
l0 += p0 + p2;
l1 += p1 + p3;
const uint32_t pb0 = movtrans(pack_h2(p0, p1)), pb1 = movtrans(pack_h2(p2, p3));
#pragma unroll
for (int d2 = 0; d2 < 2; d2++) {
const int mi = lane >> 3, rw = lane & 7;
const int key = ksl * 16 + (mi & 1) * 8 + rw;
const int vch = 4 * h + 2 * d2 + (mi >> 1);
uint32_t vr[4];
ldsm_x4_t(vr, st + KSTAGE + key * 128 + ((vch ^ (key & 7)) << 4));
#pragma unroll
for (int dd = 0; dd < 2; dd++) {
const uint32_t q0r = vr[2 * dd], q1r = vr[2 * dd + 1];
uint32_t va[4];
const uint32_t sel[2] = {0x3320u, 0x3331u};
#pragma unroll
for (int i = 0; i < 4; i++) {
const uint32_t pr = __byte_perm(i < 2 ? q0r : q1r, 0u, sel[i & 1]) & 0xFFFFu;
__half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pr, __NV_E4M3);
va[i] = *reinterpret_cast<uint32_t*>(&h2);
}
mma_f16(acc[2 * d2 + dd], va, pb0, pb1);
}
}
__syncwarp();
if (lane == 0) mbar_arrive(empty0 + 8 * stage);
}
FAT(6);
#pragma unroll
for (int o = 4; o <= 16; o <<= 1) {
l0 += __shfl_xor_sync(0xffffffffu, l0, o);
l1 += __shfl_xor_sync(0xffffffffu, l1, o);
}
bar_sync(9, NCW * 32);
constexpr int PS = (NCW / 2 - 1) * HKV * 32;
float* park = reinterpret_cast<float*>(sm + SM::CMB);
const int slice = dpar * 4 + ksl;
if (slice > 0) {
float* dd = park + ((slice - 1) * HKV + h) * 32 + lane;
dd[0] = m0; dd[PS] = l0; dd[2 * PS] = m1; dd[3 * PS] = l1;
#pragma unroll
for (int d = 0; d < 4; d++)
#pragma unroll
for (int i = 0; i < 4; i++) dd[(4 + d * 4 + i) * PS] = acc[d][i];
}
bar_sync(9, NCW * 32);
if (slice == 0) {
float pv[NCW / 2 - 1][20];
#pragma unroll
for (int sl = 1; sl < NCW / 2; sl++)
#pragma unroll
for (int i = 0; i < 20; i++) pv[sl - 1][i] = park[i * PS + ((sl - 1) * HKV + h) * 32 + lane];
#pragma unroll
for (int sl = 1; sl < NCW / 2; sl++) {
const float* dd = pv[sl - 1];
const float n0 = fmaxf(m0, dd[0]), n1 = fmaxf(m1, dd[2]);
const float a0 = exp2f(m0 - n0), b0 = exp2f(dd[0] - n0), a1 = exp2f(m1 - n1), b1 = exp2f(dd[2] - n1);
l0 = l0 * a0 + dd[1] * b0;
l1 = l1 * a1 + dd[3] * b1;
#pragma unroll
for (int d = 0; d < 4; d++) {
acc[d][0] = acc[d][0] * a0 + dd[4 + d * 4 + 0] * b0;
acc[d][1] = acc[d][1] * a1 + dd[4 + d * 4 + 1] * b1;
acc[d][2] = acc[d][2] * a0 + dd[4 + d * 4 + 2] * b0;
acc[d][3] = acc[d][3] * a1 + dd[4 + d * 4 + 3] * b1;
}
m0 = n0;
m1 = n1;
}
float* stg = reinterpret_cast<float*>(sm + SM::STG);
const int ha = h * GROUP + 2 * q, hb = ha + 1;
#pragma unroll
for (int d = 0; d < 4; d++) {
stg[ha * PRW + d * 16 + 2 * g] = acc[d][0];
stg[hb * PRW + d * 16 + 2 * g] = acc[d][1];
stg[ha * PRW + d * 16 + 2 * g + 1] = acc[d][2];
stg[hb * PRW + d * 16 + 2 * g + 1] = acc[d][3];
}
if (g == 0) {
stg[ha * PRW + 64] = m0 <= -1e29f ? -INFINITY : m0;
stg[ha * PRW + 65] = l0;
stg[hb * PRW + 64] = m1 <= -1e29f ? -INFINITY : m1;
stg[hb * PRW + 65] = l1;
}
}
}
FAT(14);
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(CF::REGS));
}

if constexpr (SM::MERGE == 2) {
{
constexpr int RO = R / CX, NFIN = L == 8 ? FA_NFIN8 : FA_NFIN1, RF = R / NFIN, NW = NT / 32, NOFIN = L == 8 ? FA_NOFIN8 : 0;
static_assert(R % NFIN == 0 && (RF <= NW || (RF <= 2 * NW && RF % 2 == 0)), "finalizer rows");
__syncthreads();
FAT(7);
{
const float* stg = reinterpret_cast<const float*>(sm + SM::STG);
#pragma unroll 1
for (int pc = tid; pc < R * (SPRW / 4); pc += NT) {
const int i = pc / (SPRW / 4), w = pc % (SPRW / 4), own = i / RO;
const uint4 d = *reinterpret_cast<const uint4*>(stg + i * SPRW + 4 * w);
st_async16(mapa(sb + SM::RCV + ((r * RO + i % RO) * SPRW + 4 * w) * 4, own), d, mapa(mbar, own));
}
}
mbar_wait(mbar, 0);
FAT(8);
{
const float* rcv = reinterpret_cast<const float*>(sm + SM::RCV);
if (warp < RO) {
float mx = -INFINITY;
#pragma unroll
for (int j = 0; j < CX; j++) mx = fmaxf(mx, rcv[(j * RO + warp) * SPRW + SMD]);
float den = 0.f;
float2 o = make_float2(0.f, 0.f);
#pragma unroll
for (int j = 0; j < CX; j++) {
const float* rw = rcv + (j * RO + warp) * SPRW;
const float m = rw[SMD];
const float w = FA_MABS ? 1.f : m == -INFINITY ? 0.f : exp2f(m - mx);
den += w * rw[SMD + 1];
const float2 v = partial_shared_load<DSM16>(rw, 2 * lane);
o.x += w * v.x;
o.y += w * v.y;
}
const int ri = r * RO + warp;
float* dst = NOFIN == 1 ? A.part + ((size_t)(ri / RF) * NCL * RF + (c / CX) * RF + ri % RF) * PRW
: A.part + ((size_t)(c / CX) * R + r * RO + warp) * PRW;
partial_global_store<GLOBAL16>(dst, 2 * lane, o);
if (lane == 0) __stcg(reinterpret_cast<float2*>(dst + GMD), make_float2(mx, den));
}
}
constexpr bool SENT = FA_SENT && !SM::FOLD;
static_assert(!(SENT && FA_FIN2), "a second finalize pass would wait on rows the first re-armed");
if (!SENT) {
__syncthreads();
if (tid == 0) {
__threadfence();
atomicAdd(A.cnt, 1);
}
}
FAT(9);
if ((NOFIN == 1 || c >= NFIN) && !SM::FOLD) return;
if (c < NFIN) {
#pragma unroll 1
for (int it = 0; it < (FA_FIN2 ? 2 : 1); it++) {
if (!SENT && it == 0) {
if (tid == 0) {
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(A.cnt) : "memory");
if (v >= NCTA) break;
__nanosleep(FA_SPIN);
}
}
__syncthreads();
FAT(10);
}
{
constexpr int LPR = RF > NW ? 16 : 32, RPW = 32 / LPR, DPL = HD / LPR, DH = DPL / 2;
const int rl = warp * RPW + lane / LPR, ll = lane % LPR;
if (rl < RF) {
const int rw = c * RF + rl, tok = L == 8 ? rw >> 4 : 0, hq = L == 8 ? rw & 15 : rw;
float2 gv[DH];
fin_gate<DH>(gv, A.qkvp + (size_t)tok * QKV + (HQ + 2 * HKV) * HD + hq * HD + DPL * ll, A.nparts, A.pstride);
float2 ml[NCL], ov[NCL][DH];
if (SENT) {
for (;;) {
bool ok = true;
#pragma unroll
for (int j = 0; j < NCL; j++) {
const float* src = A.part + ((size_t)j * R + rw) * PRW;
ml[j] = ld_rlx2(src + GMD);
#pragma unroll
for (int d = 0; d < DH; d++) ov[j][d] = partial_global_load<GLOBAL16, true>(src, DPL * ll + 2 * d);
}
#pragma unroll
for (int j = 0; j < NCL; j++) {
ok = ok && __float_as_uint(ml[j].x) != FA_SENTV;
#pragma unroll
for (int d = 0; d < DH; d++) ok = ok && __float_as_uint(ov[j][d].x) != (GLOBAL16 ? (uint32_t(FA_SENTV) << 16) : uint32_t(FA_SENTV));
}
if (__all_sync(0xffffffffu, ok)) break;
__nanosleep(FA_SPIN);
}
FAT(10);
const float2 sv = make_float2(__uint_as_float(FA_SENTV), __uint_as_float(FA_SENTV));
#pragma unroll
for (int j = 0; j < NCL; j++) {
float* dst = A.part + ((size_t)j * R + rw) * PRW;
#pragma unroll
for (int d = 0; d < DH; d++) partial_global_rearm<GLOBAL16>(dst, DPL * ll + 2 * d, sv);
if (ll == 0) __stcg(reinterpret_cast<float2*>(dst + GMD), sv);
}
} else {
#pragma unroll
for (int j = 0; j < NCL; j++) {
const float* src = A.part + ((size_t)j * R + rw) * PRW;
ml[j] = __ldcg(reinterpret_cast<const float2*>(src + GMD));
#pragma unroll
for (int d = 0; d < DH; d++) ov[j][d] = partial_global_load<GLOBAL16, false>(src, DPL * ll + 2 * d);
}
}
__nv_bfloat162 zv[DH];
fin_merge<DH, LPR>(zv, ml, ov, gv, vsc);
__nv_bfloat16* zd = A.z + (size_t)tok * HQ * HD + hq * HD + DPL * ll;
{
*reinterpret_cast<__nv_bfloat162*>(zd) = zv[0];
}
}
}
}
__syncthreads();
FAT(11);
if (!SM::FOLD) {
if (!SENT && tid == 0 && atomicAdd(A.cnt + 1, 1) == NFIN - 1) { A.cnt[0] = 0; A.cnt[1] = 0; }
return;
}
if (tid == 0) {
__threadfence();
atomicAdd(A.cnt + 1, 1);
}
}
if constexpr (SM::FOLD) {
if (tid == 0) {
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(A.cnt + 1) : "memory");
if (v >= NFIN) break;
__nanosleep(FA_SPIN);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
mbar_expect(zbar, L * OK * 2);
bulk_g2s(sb + ZOFF, A.z, L * OK * 2, zbar);
}
__syncthreads();
FAT(12);
#pragma unroll 1
for (int it = 0; it < (FA_FIN2 ? 2 : 1); it++) {
float* ored = reinterpret_cast<float*>(sm);
const bool ex = c < 32;
if (warp < 16) {
const int rgl = warp & 3, kq = warp >> 2;
const bool on = g < L;
uint4 xb[4][2], xe[2], we[4];
if (ex) {
const unsigned char* src = A.wpf + (size_t)(120 + c / 4) * OBLK + ((c % 4) * OKCH + warp) * OTILE + lane * 16;
#pragma unroll
for (int j = 0; j < 4; j++) we[j] = __ldcg(reinterpret_cast<const uint4*>(src + j * 512));
}
mbar_wait(zbar, 0);
if (it == FA_FIN2) FAT(16);
const unsigned char* xr = sm + ZOFF + (on ? g : 0) * OK * 2 + 32 * q;
#pragma unroll
for (int cc = 0; cc < 4; cc++) {
const int ch = kq * 4 + cc;
xb[cc][0] = on ? *reinterpret_cast<const uint4*>(xr + ch * 128) : make_uint4(0, 0, 0, 0);
xb[cc][1] = on ? *reinterpret_cast<const uint4*>(xr + ch * 128 + 16) : make_uint4(0, 0, 0, 0);
}
if (ex) {
xe[0] = on ? *reinterpret_cast<const uint4*>(xr + warp * 128) : make_uint4(0, 0, 0, 0);
xe[1] = on ? *reinterpret_cast<const uint4*>(xr + warp * 128 + 16) : make_uint4(0, 0, 0, 0);
}
mbar_wait(wbar, 0);
if (it == FA_FIN2) FAT(17);
float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
const unsigned char* wrow = sm + SM::WO + (rgl * OKCH + kq * 4) * OTILE + lane * 16;
#pragma unroll
for (int cc = 0; cc < 4; cc++)
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint4 a = *reinterpret_cast<const uint4*>(wrow + cc * OTILE + j * 512);
const uint4& xv = xb[cc][j >> 1];
mma_bf16((j & 1) ? acc2 : acc, a.x, a.y, a.z, a.w, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
}
#pragma unroll
for (int i = 0; i < 4; i++) acc[i] += acc2[i];
if (kq > 0)
#pragma unroll
for (int i = 0; i < 4; i++) ored[(((kq - 1) * 4 + rgl) * 32 + lane) * 4 + i] = acc[i];
if (ex) {
float e1[4] = {0.f, 0.f, 0.f, 0.f}, e2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint4& xv = xe[j >> 1];
mma_bf16((j & 1) ? e2 : e1, we[j].x, we[j].y, we[j].z, we[j].w, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
}
#pragma unroll
for (int i = 0; i < 4; i++) ored[1536 + (warp * 32 + lane) * 4 + i] = e1[i] + e2[i];
}
if (it == FA_FIN2) { float t_ = acc[0] + acc[1] + acc[2] + acc[3]; keepf(t_); FAT(18); }
__syncwarp();
bar_sync(10, 512);
if (it == FA_FIN2) FAT(19);
if (kq == 0) {
#pragma unroll
for (int i = 0; i < 4; i++) {
float v = acc[i];
#pragma unroll
for (int k = 1; k < 4; k++) v += ored[(((k - 1) * 4 + rgl) * 32 + lane) * 4 + i];
const int n = (c * 4 + rgl) * 16 + g + 8 * (i >> 1), m = 2 * q + (i & 1);
if (m < L) A.o[(size_t)m * 8192 + n] = __float2bfloat16_rn(v);
}
}
if (ex && warp == 4) {
#pragma unroll
for (int i = 0; i < 4; i++) {
float v = 0.f;
#pragma unroll
for (int w = 0; w < 16; w++) v += ored[1536 + (w * 32 + lane) * 4 + i];
const int n = 7680 + 16 * c + g + 8 * (i >> 1), m = 2 * q + (i & 1);
if (m < L) A.o[(size_t)m * 8192 + n] = __float2bfloat16_rn(v);
}
}
}
}
FAT(13);
if (tid == 0 && atomicAdd(A.cnt + 2, 1) == NCTA - 1) { A.cnt[0] = 0; A.cnt[1] = 0; A.cnt[2] = 0; }
}
return;
}
} else {
__syncthreads();
{
const float4* s4 = reinterpret_cast<const float4*>(sm + SM::STG);
float4* d4 = reinterpret_cast<float4*>(A.part + (size_t)c * R * PRW);
#pragma unroll 1
for (int i = tid; i < R * PRW / 4; i += NT) __stcg(d4 + i, s4[i]);
}
__syncthreads();
FAT(7);
if (tid == 0) {
__threadfence();
atomicAdd(A.cnt, 1);
}
const int nr = (c < R) + (c + NCTA < R);
if (nr == 0) {
if (tid == 0 && atomicAdd(A.cnt + 1, 1) == NCTA - 1) { A.cnt[0] = 0; A.cnt[1] = 0; }
return;
}
FAT(8);
if (tid == 0) {
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(A.cnt) : "memory");
if (v >= NCTA) break;
__nanosleep(FA_SPIN);
}
}
__syncthreads();
FAT(9);
{
constexpr int NW = NT / 32, PJ = NCTA / NW;
static_assert(NCTA % NW == 0, "partials a warp");
float2 ml[2][PJ], ov[2][PJ];
#pragma unroll
for (int rr = 0; rr < 2; rr++)
#pragma unroll
for (int k = 0; k < PJ; k++) {
const float* src = A.part + ((size_t)(warp + NW * k) * R + c + NCTA * rr) * PRW;
const bool on = rr < nr;
ml[rr][k] = on ? __ldcg(reinterpret_cast<const float2*>(src + 64)) : make_float2(-INFINITY, 0.f);
ov[rr][k] = on ? __ldcg(reinterpret_cast<const float2*>(src + 2 * lane)) : make_float2(0.f, 0.f);
}
float2 gv = make_float2(0.f, 0.f);
if (warp < nr) {
const int rw = c + NCTA * warp, tok = L == 8 ? rw >> 4 : 0, hq = L == 8 ? rw & 15 : rw;
const float* gsrc = A.qkvp + (size_t)tok * QKV + (HQ + 2 * HKV) * HD + hq * HD + 2 * lane;
for (int p0 = 0; p0 < A.nparts; p0 += 8) {
float2 gp[8];
#pragma unroll
for (int p = 0; p < 8; p++) gp[p] = p0 + p < A.nparts ? __ldcg(reinterpret_cast<const float2*>(gsrc + (size_t)(p0 + p) * A.pstride)) : make_float2(0.f, 0.f);
#pragma unroll
for (int p = 0; p < 8; p++) { gv.x += gp[p].x; gv.y += gp[p].y; }
}
}
FAT(10);
float* red = reinterpret_cast<float*>(sm);
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
if (rr < nr) {
float mw = -INFINITY;
#pragma unroll
for (int k = 0; k < PJ; k++) mw = fmaxf(mw, ml[rr][k].x);
float den = 0.f;
float2 o = make_float2(0.f, 0.f);
#pragma unroll
for (int k = 0; k < PJ; k++) {
const float w = ml[rr][k].x == -INFINITY ? 0.f : exp2f(ml[rr][k].x - mw);
den += w * ml[rr][k].y;
o.x += w * ov[rr][k].x;
o.y += w * ov[rr][k].y;
}
float* dst = red + (rr * NW + warp) * 66;
*reinterpret_cast<float2*>(dst + 2 * lane) = o;
if (lane == 0) { dst[64] = mw; dst[65] = den; }
}
}
__syncthreads();
if (warp < nr) {
const float* src = red + warp * NW * 66;
float mx = -INFINITY;
#pragma unroll
for (int w = 0; w < NW; w++) mx = fmaxf(mx, src[w * 66 + 64]);
float den = 0.f;
float2 o = make_float2(0.f, 0.f);
#pragma unroll
for (int w = 0; w < NW; w++) {
const float m = src[w * 66 + 64];
const float wt = m == -INFINITY ? 0.f : exp2f(m - mx);
den += wt * src[w * 66 + 65];
const float2 vv = *reinterpret_cast<const float2*>(src + w * 66 + 2 * lane);
o.x += wt * vv.x;
o.y += wt * vv.y;
}
const float sc = vsc / den;
o.x *= sc;
o.y *= sc;
float ss = o.x * o.x + o.y * o.y;
#pragma unroll
for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
const float rn = rsqrtf(ss / HD + 1e-5f);
const float g0 = __bfloat162float(__float2bfloat16_rn(gv.x)), g1 = __bfloat162float(__float2bfloat16_rn(gv.y));
const int rw = c + NCTA * warp, tok = L == 8 ? rw >> 4 : 0, hq = L == 8 ? rw & 15 : rw;
*reinterpret_cast<__nv_bfloat162*>(A.z + (size_t)tok * HQ * HD + hq * HD + 2 * lane) =
__floats2bfloat162_rn(o.x * rn / (1.f + __expf(-g0)), o.y * rn / (1.f + __expf(-g1)));
}
}
}
FAT(11);
if (tid == 0 && atomicAdd(A.cnt + 1, 1) == NCTA - 1) { A.cnt[0] = 0; A.cnt[1] = 0; }
}

template <int L>
static void fa1_launch(const FaArgs& a, cudaStream_t st) {
constexpr int smem = Smem<L>::bytes + (Smem<L>::bytes + 1024 <= 232448 ? 1024 : 0);
static bool set = false;
if (!set) {
cudaFuncSetAttribute(fa1_kernel<L>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
set = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(NCTA);
cfg.blockDim = dim3(Cfg<L>::NT);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, fa1_kernel<L>, a);
const cudaError_t e = cudaPeekAtLastError();
TORCH_CHECK(e == cudaSuccess, "fa1 launch: ", cudaGetErrorString(e));
}

void fa1(torch::Tensor qkvp, int64_t nparts, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens, double scale_log2,
torch::Tensor z, torch::Tensor part, torch::Tensor cnt, c10::optional<torch::Tensor> wpf,
c10::optional<torch::Tensor> o) {
const int L = (int)cache_loc.size(0), mkeys = (int)page_table.size(1) - L;
TORCH_CHECK((L == 1 || L == 8) && seq_lens.size(0) == 1 && page_table.size(0) == 1 && nparts > 0 && nparts <= 16 &&
qkvp.scalar_type() == torch::kFloat32 && z.numel() == L * HQ * HD && part.numel() >= NCTA * 16 * L * PRW &&
cnt.numel() >= 3 && mkeys / NCTA + 2 <= ECAP, "fa1: batch 1, 1 or 8 tokens, page size 1, keys a CTA");
TORCH_CHECK(!(L == 8 ? FA_FOLD8 : FA_FOLD1) || (wpf && o && wpf->numel() * wpf->element_size() == 128 * (int64_t)OBLK &&
o->numel() == (int64_t)L * 8192), "fa1 (fold): o_pre's weights and the output");
FaArgs a{qkvp.data_ptr<float>(), (int)nparts, (size_t)L * QKV, cache_loc.data_ptr<int64_t>(), k_scale.data_ptr<float>(),
v_scale.data_ptr<float>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
page_table.data_ptr<int>(), seq_lens.data_ptr<int>(), mkeys, (float)scale_log2,
reinterpret_cast<__nv_bfloat16*>(z.data_ptr()), part.data_ptr<float>(), cnt.data_ptr<int>(),
wpf ? reinterpret_cast<const unsigned char*>(wpf->data_ptr()) : nullptr,
wpf ? (size_t)(wpf->numel() * wpf->element_size()) : 0,
o ? reinterpret_cast<__nv_bfloat16*>(o->data_ptr()) : nullptr};
cudaStream_t st = c10::cuda::getCurrentCUDAStream();
if (L == 8) fa1_launch<8>(a, st); else fa1_launch<1>(a, st);
}

"""
okc_fa1_CPP_SRC = r"""
void fa1(torch::Tensor qkvp, int64_t nparts, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale,
				 torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens, double scale_log2,
				 torch::Tensor z, torch::Tensor part, torch::Tensor cnt, c10::optional<torch::Tensor> wpf,
				 c10::optional<torch::Tensor> o);
"""
okc_fa1_NCL, okc_fa1_CX = (15, 8)
okc_fa1__ext = None
def okc_fa1_module():
	global okc_fa1__ext
	if okc_fa1__ext is None:
		okc_fa1__ext = load_inline(name='okc_fa1' + '', cpp_sources=okc_fa1_CPP_SRC, cuda_sources=okc_fa1_CUDA_SRC, functions=['fa1'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', *''.replace(',', ' ').split()])
	return okc_fa1__ext
def okc_fa1_fits(max_keys, L):
	return (max_keys - L) // (okc_fa1_NCL * okc_fa1_CX) + 2 <= 1024
def okc_fa1_buffers(L, device):
	return (torch.empty(L, 1024, dtype=torch.bfloat16, device=device), torch.full((okc_fa1_NCL * okc_fa1_CX * 16 * L * 68,), -1, dtype=torch.int32, device=device).view(torch.float32), torch.zeros(4, dtype=torch.int32, device=device))
def okc_fa1_fold(L):
	flags = ''.replace(' ', '')
	if L == 8:
		return 'FA_FOLD8=1' in flags
	return 'FA_FOLD1=1' in flags

# ---- wo.py as okc_wo
okc_wo_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <map>
#include <tuple>

constexpr int K = 1024, KT = K / 64, WBYTES = 64 * K * 2;
constexpr int WP = 8, WINFL = 3;

""" + _H13 + r"""
""" + _H12 + r"""
""" + _H9 + r"""
""" + _H10 + r"""
""" + _H8 + r"""
WGMMA_SRC

template <int T> struct Geo {
static constexpr int XT = T * 128;
static constexpr int S = T == 128 ? 6 : 3;
static constexpr int BAR = WBYTES + S * XT;
static constexpr int SMEM = 1024 + BAR + 8 * (WP + 2 * S);
};

template <int T, int NW, int W>
__device__ __forceinline__ void wo_finish(float* acc, unsigned char* ring, uint32_t xs, const CUtensorMap& omap) {
constexpr int H = T / 2 / NW;
const int tid = threadIdx.x, tl = tid & 127, lane = tid & 31, wl = (tid >> 5) & 3, m = lane >> 3, k = lane & 7;
if constexpr (NW == 2) {
float* red = reinterpret_cast<float*>(ring);
#pragma unroll
for (int r = 0; r < H / 32; r++) {
#pragma unroll
for (int i = 0; i < 32; i++) red[((W ^ 1) * 32 + i) * 128 + tl] = acc[(W ^ 1) * H + 32 * r + i];
asm volatile("bar.sync 1, 256;" ::: "memory");
float o[32];
#pragma unroll
for (int i = 0; i < 32; i++) o[i] = red[(W * 32 + i) * 128 + tl];
#pragma unroll
for (int i = 0; i < 32; i++) acc[W * H + 32 * r + i] += o[i];
asm volatile("bar.sync 1, 256;" ::: "memory");
}
}
const uint32_t st = xs + (NW == 2 ? 64 * 128 * 4 : 0);
#pragma unroll
for (int j = W * T / 8 / NW; j < (W + 1) * T / 8 / NW; j += 2) {
const int t = 8 * (j + (m >> 1)) + k, c = 2 * wl + (m & 1);
uint32_t r[4];
#pragma unroll
for (int e = 0; e < 4; e++) {
__nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * j + 2 * e], acc[4 * j + 2 * e + 1]);
r[e] = *reinterpret_cast<uint32_t*>(&v);
}
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
:: "r"(st + t * 128 + (((c ^ t) & 7) << 4)), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync 1, %0;" :: "n"(128 * NW) : "memory");
if (tid == 0) {
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"(reinterpret_cast<uint64_t>(&omap)), "r"((int)blockIdx.x * 64), "r"(0), "r"(st) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
}

template <int T, int NW>
__global__ void __launch_bounds__(128 * NW + 64, 1) wo_kernel(const unsigned char* __restrict__ W,
const __grid_constant__ CUtensorMap xmap,
const __grid_constant__ CUtensorMap omap) {
using G = Geo<T>;
extern __shared__ __align__(1024) unsigned char smem_raw[];
const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)), sb = (sraw + 1023) & ~1023u;
const uint32_t xs = sb + WBYTES, wbar = sb + G::BAR, fbar = wbar + 8 * WP, ebar = fbar + 8 * G::S;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
asm volatile("griddepcontrol.launch_dependents;");
if (tid == 128 * NW) {
for (int i = 0; i < WP; i++) mbar_init(wbar + 8 * i, 1);
for (int i = 0; i < G::S; i++) {
mbar_init(fbar + 8 * i, 1);
mbar_init(ebar + 8 * i, 4);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (warp == 4 * NW) {
if (lane == 0) {
const unsigned char* src = W + (size_t)blockIdx.x * WBYTES;
for (int i = 0; i < WP; i++) {
if (i >= WINFL) mbar_wait(wbar + 8 * (i - WINFL), 0);
mbar_expect(wbar + 8 * i, WBYTES / WP);
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(sb + i * (WBYTES / WP)), "l"(src + i * (WBYTES / WP)), "r"(WBYTES / WP), "r"(wbar + 8 * i)
: "memory");
}
}
return;
}
if (warp == 4 * NW + 1) {
if (lane == 0) {
asm volatile("griddepcontrol.wait;" ::: "memory");
for (int kt = 0; kt < KT; kt++) {
const int s = kt % G::S;
if (kt >= G::S) mbar_wait(ebar + 8 * s, (kt / G::S - 1) & 1);
mbar_expect(fbar + 8 * s, G::XT);
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(xs + s * G::XT), "l"(reinterpret_cast<uint64_t>(&xmap)), "r"(kt * 64), "r"(0), "r"(fbar + 8 * s)
: "memory");
}
}
return;
}
const int wg = tid >> 7;
float acc[T / 2];
#pragma unroll
for (int i = 0; i < T / 2; i++) acc[i] = 0.f;
#pragma unroll 1
for (int j = 0; j < KT / NW; j++) {
const int kt = NW * j + wg, s = kt % G::S;
mbar_wait(wbar + 8 * (kt / (KT / WP)), 0);
mbar_wait(fbar + 8 * s, (kt / G::S) & 1);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
const uint64_t da = desc_sw128(sb + kt * 8192), db = desc_sw128(xs + s * G::XT);
#pragma unroll
for (int kk = 0; kk < 4; kk++) {
if constexpr (T == 256) wgmma_n256(acc, da + 2 * kk, db + 2 * kk, (j | kk) ? 1 : 0);
else wgmma_n128(acc, da + 2 * kk, db + 2 * kk, (j | kk) ? 1 : 0);
}
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
if constexpr (NW == 1) {
if (kt > 0) {
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
if (lane == 0) mbar_arrive(ebar + 8 * ((kt - 1) % G::S));
}
} else {
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
if (lane == 0) mbar_arrive(ebar + 8 * s);
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
asm volatile("bar.sync 1, %0;" :: "n"(128 * NW) : "memory");
if constexpr (NW == 1) wo_finish<T, 1, 0>(acc, smem_raw + (xs - sraw), xs, omap);
else if (wg == 0) wo_finish<T, 2, 0>(acc, smem_raw + (xs - sraw), xs, omap);
else wo_finish<T, 2, 1>(acc, smem_raw + (xs - sraw), xs, omap);
}

""" + _H11 + r"""

static const CUtensorMap& tmap(const void* p, int rows, int cols) {
static std::map<std::tuple<const void*, int, int>, CUtensorMap> cache;
auto key = std::make_tuple(p, rows, cols);
auto it = cache.find(key);
if (it != cache.end()) return it->second;
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
cuuint32_t box[2] = {64, (cuuint32_t)rows};
cuuint32_t es[2] = {1, 1};
CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return cache.emplace(key, m).first->second;
}

template <int T, int NW>
static void go(const unsigned char* w, const void* xp, void* op, int N, cudaStream_t st) {
static bool set = false;
if (!set) {
cudaFuncSetAttribute(wo_kernel<T, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, Geo<T>::SMEM);
set = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(N / 64);
cfg.blockDim = dim3(128 * NW + 64);
cfg.dynamicSmemBytes = Geo<T>::SMEM;
cfg.stream = st;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, wo_kernel<T, NW>, w, tmap(xp, T, K), tmap(op, T, N));
}

void wo(torch::Tensor x, torch::Tensor W, torch::Tensor out) {
const int M = x.size(0), N = out.size(1);
TORCH_CHECK((M == 128 || M == 256) && x.size(1) == K && x.is_contiguous() && out.is_contiguous() && out.size(0) == M &&
x.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16 &&
N % 64 == 0 && W.numel() * W.element_size() == (int64_t)N * K * 2, "wo: 128 or 256 rows of 1024");
auto st = c10::cuda::getCurrentCUDAStream();
const auto* w = reinterpret_cast<const unsigned char*>(W.data_ptr());
if (M == 128) go<128, 2>(w, x.data_ptr(), out.data_ptr(), N, st);
else go<256, 1>(w, x.data_ptr(), out.data_ptr(), N, st);
}
"""
okc_wo__ext = None
def okc_wo_module():
	global okc_wo__ext
	if okc_wo__ext is None:
		okc_wo__ext = load_inline(name='okc_wo1' + '', cpp_sources=r"""void wo(torch::Tensor x, torch::Tensor W, torch::Tensor out);""", cuda_sources=okc_wo_CUDA_SRC.replace('WGMMA_SRC', okc_o_pre__wgmma(128) + okc_o_pre__wgmma(256)), functions=['wo'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20'])
	return okc_wo__ext

# ---- up.py as okc_up
okc_up_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <map>
#include <tuple>

constexpr int K = 4096, NS = K / 128, T = 128, YT = T * 128;
constexpr int WS = 6, YS = 4;
constexpr int XOFF = WS * 16384, BAR = XOFF + YS * 2 * YT, SMEM = 1024 + BAR + 16 * (WS + YS);

""" + _H13 + r"""
""" + _H12 + r"""
""" + _H9 + r"""
""" + _H10 + r"""
""" + _H8 + r"""
""" + _H7 + r"""
WGMMA_SRC

template <int W>
__device__ __forceinline__ void up_finish(float* acc, unsigned char* ring, uint32_t xs, const CUtensorMap& omap) {
constexpr int H = T / 4;
const int tid = threadIdx.x, tl = tid & 127, lane = tid & 31, wl = (tid >> 5) & 3, m = lane >> 3, k = lane & 7;
float* red = reinterpret_cast<float*>(ring);
#pragma unroll
for (int r = 0; r < H / 32; r++) {
#pragma unroll
for (int i = 0; i < 32; i++) red[((W ^ 1) * 32 + i) * 128 + tl] = acc[(W ^ 1) * H + 32 * r + i];
asm volatile("bar.sync 1, 256;" ::: "memory");
float o[32];
#pragma unroll
for (int i = 0; i < 32; i++) o[i] = red[(W * 32 + i) * 128 + tl];
#pragma unroll
for (int i = 0; i < 32; i++) acc[W * H + 32 * r + i] += o[i];
asm volatile("bar.sync 1, 256;" ::: "memory");
}
const uint32_t st = xs + 64 * 128 * 4;
#pragma unroll
for (int j = W * T / 16; j < (W + 1) * T / 16; j += 2) {
const int t = 8 * (j + (m >> 1)) + k, c = 2 * wl + (m & 1);
uint32_t r[4];
#pragma unroll
for (int e = 0; e < 4; e++) {
__nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * j + 2 * e], acc[4 * j + 2 * e + 1]);
r[e] = *reinterpret_cast<uint32_t*>(&v);
}
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
:: "r"(st + t * 128 + (((c ^ t) & 7) << 4)), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync 1, 256;" ::: "memory");
if (tid == 0) {
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"(reinterpret_cast<uint64_t>(&omap)), "r"((int)blockIdx.x * 64), "r"(0), "r"(st) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
}

__global__ void __launch_bounds__(384, 1) up_kernel(const unsigned char* __restrict__ w,
const __grid_constant__ CUtensorMap xmap,
const __grid_constant__ CUtensorMap omap) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)), sb = (sraw + 1023) & ~1023u;
const uint32_t xs = sb + XOFF, wf = sb + BAR, we = wf + 8 * WS, yf = we + 8 * WS, ye = yf + 8 * YS;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
asm volatile("griddepcontrol.launch_dependents;");
if (tid == 256) {
for (int i = 0; i < WS; i++) {
mbar_init(wf + 8 * i, 1);
mbar_init(we + 8 * i, 8);
}
for (int i = 0; i < YS; i++) {
mbar_init(yf + 8 * i, 1);
mbar_init(ye + 8 * i, 8);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (warp == 8 || warp == 9) {
if (lane == 0) {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
const unsigned char* src = w + (size_t)blockIdx.x * NS * 16384;
int slot = warp - 8, ph = 0;
for (int s = warp - 8; s < NS; s += 2) {
if (s >= WS) mbar_wait(we + 8 * slot, ph ^ 1);
mbar_expect(wf + 8 * slot, 16384);
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], 16384, [%2], %3;"
:: "r"(sb + slot * 16384), "l"(src + (size_t)s * 16384), "r"(wf + 8 * slot), "l"(pol) : "memory");
if ((slot += 2) >= WS) {
slot -= WS;
ph ^= 1;
}
}
}
return;
}
if (warp == 10 || warp == 11) {
if (lane == 0) {
asm volatile("griddepcontrol.wait;" ::: "memory");
int slot = warp - 10, ph = 0;
for (int s = warp - 10; s < NS; s += 2) {
if (s >= YS) mbar_wait(ye + 8 * slot, ph ^ 1);
mbar_expect(yf + 8 * slot, 2 * YT);
tma2(xs + slot * 2 * YT, &xmap, s * 128, 0, yf + 8 * slot);
tma2(xs + slot * 2 * YT + YT, &xmap, s * 128 + 64, 0, yf + 8 * slot);
if ((slot += 2) >= YS) {
slot -= YS;
ph ^= 1;
}
}
}
return;
}
const int wg = tid >> 7;
float acc[T / 2];
#pragma unroll
for (int i = 0; i < T / 2; i++) acc[i] = 0.f;
int ws = 0, wph = 0, ys = 0, yph = 0, pws = 0, pys = 0;
#pragma unroll 1
for (int s = 0; s < NS; s++) {
mbar_wait(wf + 8 * ws, wph);
mbar_wait(yf + 8 * ys, yph);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
const uint64_t da = desc_sw128(sb + ws * 16384 + wg * 8192), db = desc_sw128(xs + ys * 2 * YT + wg * YT);
#pragma unroll
for (int kk = 0; kk < 4; kk++) wgmma_n128(acc, da + 2 * kk, db + 2 * kk, (s | kk) ? 1 : 0);
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
if (s > 0) {
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
if (lane == 0) {
mbar_arrive(we + 8 * pws);
mbar_arrive(ye + 8 * pys);
}
}
pws = ws;
pys = ys;
if (++ws == WS) {
ws = 0;
wph ^= 1;
}
if (++ys == YS) {
ys = 0;
yph ^= 1;
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
asm volatile("bar.sync 1, 256;" ::: "memory");
if (wg == 0) up_finish<0>(acc, smem_raw + (xs - sraw), xs, omap);
else up_finish<1>(acc, smem_raw + (xs - sraw), xs, omap);
}

""" + _H11 + r"""

static const CUtensorMap& tmap(const void* p, int cols) {
static std::map<std::tuple<const void*, int>, CUtensorMap> cache;
auto key = std::make_tuple(p, cols);
auto it = cache.find(key);
if (it != cache.end()) return it->second;
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)T};
cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
cuuint32_t box[2] = {64, (cuuint32_t)T};
cuuint32_t es[2] = {1, 1};
CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return cache.emplace(key, m).first->second;
}

void up(torch::Tensor x, torch::Tensor W, torch::Tensor out) {
const int N = out.size(1);
TORCH_CHECK(x.size(0) == T && x.size(1) == K && x.is_contiguous() && out.size(0) == T && out.is_contiguous() &&
N % 64 == 0 && W.numel() * W.element_size() == (int64_t)N * K * 2 && x.scalar_type() == torch::kBFloat16 &&
out.scalar_type() == torch::kBFloat16, "up: 128 rows of 4096, prepare()'s weights");
static bool set = false;
if (!set) {
cudaFuncSetAttribute(up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
set = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(N / 64);
cfg.blockDim = dim3(384);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = c10::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, up_kernel, reinterpret_cast<const unsigned char*>(W.data_ptr()), tmap(x.data_ptr(), K),
tmap(out.data_ptr(), N));
}
"""
okc_up__ext = None
def okc_up_module():
	global okc_up__ext
	if okc_up__ext is None:
		okc_up__ext = load_inline(name='okc_up1' + '', cpp_sources=r"""void up(torch::Tensor x, torch::Tensor W, torch::Tensor out);""", cuda_sources=okc_up_CUDA_SRC.replace('WGMMA_SRC', okc_o_pre__wgmma(128)), functions=['up'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20'])
	return okc_up__ext
def okc_up_prepare(w):
	N, K = w.shape
	t = w.contiguous().view(N // 64, 64, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
	r = torch.arange(64, device=w.device)
	idx = (torch.arange(8, device=w.device)[None, :] ^ r[:, None] % 8).view(1, 1, 64, 8, 1).expand(N // 64, K // 64, 64, 8, 8)
	return torch.gather(t, 3, idx).contiguous().view(-1)

# ---- gx.py as okc_gx
okc_gx_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <map>
#include <tuple>
EDGE_SRC

#define GX_S 7
#ifndef GX_S1PF
#define GX_S1PF 0
#endif
constexpr int NTHR = 192;
constexpr int ST = 32768;
constexpr int SMEM = 1024 + GX_S * ST + 16 * GX_S + (GX_S1PF ? 8 : 0);

__device__ __forceinline__ void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, int parity) {
asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive_if(uint32_t a, bool c) {
asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(a), "r"((uint32_t)c) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
WGMMA_SRC

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NTHR, 1) gx_kernel(const __grid_constant__ CUtensorMap wmap,
const __grid_constant__ CUtensorMap xmap,
const __grid_constant__ CUtensorMap omap,
#if GX_S1PF
int nkb, const char* __restrict__ pf) {
#else
int nkb) {
#endif
extern __shared__ __align__(1024) unsigned char smem_raw[];
const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)), sb = (sraw + 1023) & ~1023u;
const uint32_t fbar = sb + GX_S * ST, ebar = fbar + 8 * GX_S;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
uint32_t rank;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
asm volatile("griddepcontrol.launch_dependents;");
EDK0(0);
const int tile = blockIdx.x >> 1;
if (tid == 128) {
for (int i = 0; i < GX_S; i++) {
mbar_init(fbar + 8 * i, 2);
mbar_init(ebar + 8 * i, 4);
}
if (GX_S1PF) mbar_init(ebar + 8 * GX_S, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (warp == 4) {
if (lane == 0) {
for (int kb = 0; kb < nkb; kb++) {
const int s = kb % GX_S;
if (kb >= GX_S) mbar_wait(ebar + 8 * s, (kb / GX_S - 1) & 1);
mbar_expect(fbar + 8 * s, 16384);
tma2(sb + s * ST, &wmap, kb * 64, tile * 128, fbar + 8 * s);
}
#if GX_S1PF
{
const uint32_t pb = ebar + 8 * GX_S;
mbar_expect(pb, 2 * ST);
for (int i = 0; i < 2; i++) {
const int v = nkb + 1 + i, s = v % GX_S;
mbar_wait(ebar + 8 * s, (v / GX_S - 1) & 1);
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(sb + s * ST), "l"(pf + (size_t)blockIdx.x * 2 * ST + i * ST), "r"(ST), "r"(pb) : "memory");
}
mbar_wait(pb, 0);
}
#endif
}
return;
}
if (warp == 5) {
if (lane == 0) {
asm volatile("griddepcontrol.wait;" ::: "memory");
EDK(0, 1);
for (int kb = 0; kb < nkb; kb++) {
const int s = kb % GX_S;
if (kb >= GX_S) mbar_wait(ebar + 8 * s, (kb / GX_S - 1) & 1);
mbar_expect(fbar + 8 * s, 16384);
tma2(sb + s * ST + 16384, &xmap, kb * 64, 128 * rank, fbar + 8 * s);
}
}
return;
}
const int wt = tid & 127, wl = wt >> 5;
float acc0[64], acc1[64];
#pragma unroll 1
for (int kb = 0; kb < nkb; kb++) {
const int s = kb % GX_S;
mbar_wait(fbar + 8 * s, (kb / GX_S) & 1);
if (kb == 0 && tid == 0) EDK(0, 2);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
const uint64_t da = desc_sw128(sb + s * ST), da1 = desc_sw128(sb + s * ST + 8192), db = desc_sw128(sb + s * ST + 16384);
#pragma unroll
for (int kk = 0; kk < 4; kk++) wgmma_n128(acc0, da + 2 * kk, db + 2 * kk, (kb | kk) ? 1 : 0);
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
mbar_arrive_if(ebar + 8 * ((kb + GX_S - 1) % GX_S), kb > 0 && lane == 0);
#pragma unroll
for (int kk = 0; kk < 4; kk++) wgmma_n128(acc1, da1 + 2 * kk, db + 2 * kk, (kb | kk) ? 1 : 0);
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
if (tid == 0) EDK(0, 3);
{
const int m = lane >> 3, k = lane & 7;
auto half = [&](float (&acc)[64], int h) {
const uint32_t st = sb + h * ST;
#pragma unroll
for (int jb = 0; jb < 16; jb += 2) {
const int t = 8 * (jb + (m >> 1)) + k, c = 2 * wl + (m & 1);
uint32_t r[4];
#pragma unroll
for (int e = 0; e < 4; e++) {
__nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * jb + 2 * e], acc[4 * jb + 2 * e + 1]);
r[e] = *reinterpret_cast<uint32_t*>(&v);
}
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
:: "r"(st + t * 128 + (((c ^ t) & 7) << 4)), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync 1, 128;" ::: "memory");
if (wt == 0) {
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"(reinterpret_cast<uint64_t>(&omap)), "r"(tile * 128 + 64 * h), "r"(128 * (int)rank), "r"(st) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
};
half(acc0, 0);
half(acc1, 1);
if (wt == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
if (tid == 0) { EDK(0, 4); EDK(0, 5); }
}

void gx_anchor() {
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), cudaEnableDefault, &q);
}
return fn;
}

static const CUtensorMap& tmap(const void* p, int rows, int cols, int box_cols, int box_rows) {
static std::map<std::tuple<const void*, int, int, int, int>, CUtensorMap> cache;
auto key = std::make_tuple(p, rows, cols, box_cols, box_rows);
auto it = cache.find(key);
if (it != cache.end()) return it->second;
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
cuuint32_t es[2] = {1, 1};
CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return cache.emplace(key, m).first->second;
}

void gx_init() {
static bool set = false;
if (!set) {
cudaFuncSetAttribute(gx_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
set = true;
}
}

void gx(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor pf) {
const int N = out.size(1), K = x.size(1), T = x.size(0);
TORCH_CHECK(T == 256 && W.size(0) == N && W.size(1) == K && K % 64 == 0 && N % 128 == 0 && x.is_contiguous() &&
W.is_contiguous() && out.size(0) == T && out.is_contiguous() && x.scalar_type() == torch::kBFloat16 &&
W.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16, "gx: 256 tokens");
TORCH_CHECK(GX_S1PF ? (pf.is_contiguous() && pf.numel() * pf.element_size() >= (int64_t)2 * (N / 128) * 2 * ST &&
(K / 64 + 1) % GX_S >= 2 && (K / 64 + 2) % GX_S >= 2) : pf.numel() == 0,
"gx: pf is 64 KB a CTA in GX_S1PF builds (freed slots 2+), empty otherwise");
gx_init();
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(2 * (N / 128));
cfg.blockDim = dim3(NTHR);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = c10::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
const auto e = cudaLaunchKernelEx(&cfg, gx_kernel, tmap(W.data_ptr(), N, K, 64, 128), tmap(x.data_ptr(), T, K, 64, 128),
tmap(out.data_ptr(), T, N, 64, 128), K / 64
#if GX_S1PF
, reinterpret_cast<const char*>(pf.data_ptr())
#endif
);
TORCH_CHECK(e == cudaSuccess, "gx launch: ", cudaGetErrorString(e));
}
"""
okc_gx__ext = {}
def okc_gx_module(flags=''):
	flags = ' '.join(flags.replace(',', ' ').split())
	if flags not in okc_gx__ext:
		tag = ''.join((c for c in flags if c.isalnum()))[:40]
		okc_gx__ext[flags] = load_inline(name='okc_gx1' + tag, cpp_sources=r"""void gx(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor pf); void gx_init(); void gx_anchor();""" + edge.CPP, cuda_sources=okc_gx_CUDA_SRC.replace('WGMMA_SRC', okc_o_pre__wgmma(128)).replace('EDGE_SRC', edge.SRC), functions=['gx', 'gx_init'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '-lineinfo', '-Xcompiler', '-fno-gnu-unique', *flags.split()])
	return okc_gx__ext[flags]

# ---- capk.py as okc_capk
okc_capk_CPP = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <c10/cuda/CUDAStream.h>
#include <stdexcept>
#include <string>
#include <vector>

#define CU(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorString(e_, &s_); \
throw std::runtime_error(std::string(#x) + ": " + (s_ ? s_ : "?")); } } while (0)

static CUgraphNode last_node(CUgraph* g) {
CUstream st = (CUstream)at::cuda::getCurrentCUDAStream().stream();
CUstreamCaptureStatus status;
const CUgraphNode* deps = nullptr;
const CUgraphEdgeData* ed = nullptr;
size_t n = 0;
CU(cuStreamGetCaptureInfo(st, &status, nullptr, g, &deps, &ed, &n));
if (status != CU_STREAM_CAPTURE_STATUS_ACTIVE) return nullptr;
if (n != 1) throw std::runtime_error("capk: the stream's capture dependency isn't one node");
return deps[0];
}

static CUgraphNode last_kernel(CUgraph* g) {
CUgraphNode nd = last_node(g);
if (!nd) return nullptr;
CUgraphNodeType t;
CU(cuGraphNodeGetType(nd, &t));
if (t != CU_GRAPH_NODE_TYPE_KERNEL) throw std::runtime_error("capk: the stream's last node isn't a kernel");
return nd;
}

int64_t mark() {
CUgraph g;
return (int64_t)last_node(&g);
}

int64_t retype_from(int64_t from, int64_t mode) {
CUgraph g;
if (!from || !last_node(&g)) return 0;
size_t n = 0;
CU(cuGraphGetEdges(g, nullptr, nullptr, nullptr, &n));
std::vector<CUgraphNode> a(n), b(n);
std::vector<CUgraphEdgeData> ed(n);
if (n) CU(cuGraphGetEdges(g, a.data(), b.data(), ed.data(), &n));
int64_t k = 0;
for (size_t j = 0; j < n; ++j) {
if ((int64_t)a[j] != from || ed[j].type != CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC) continue;
CU(cuGraphRemoveDependencies(g, &a[j], &b[j], &ed[j], 1));
CUgraphEdgeData e{};
if (mode == 2) { e.type = CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC; e.from_port = CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER; }
CU(cuGraphAddDependencies(g, &a[j], &b[j], &e, 1));
++k;
}
return k;
}

int64_t pad_last(int64_t extra) {
CUgraph g;
CUgraphNode nd = last_kernel(&g);
if (!nd) return 0;
CUDA_KERNEL_NODE_PARAMS p;
CU(cuGraphKernelNodeGetParams(nd, &p));
CUfunction f = p.func;
if (!f) CU(cuKernelGetFunction(&f, p.kern));
int mx = 0;
CU(cuFuncGetAttribute(&mx, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, f));
const int want = (int)(p.sharedMemBytes + extra);
if (want > mx) {
if (p.kern) {
CUdevice dev;
CU(cuCtxGetDevice(&dev));
CU(cuKernelSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, want, p.kern, dev));
} else {
CU(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, want));
}
}
p.sharedMemBytes = (unsigned)want;
CU(cuGraphKernelNodeSetParams(nd, &p));
return 1;
}

int64_t carve_last(int64_t pct) {
CUgraph g;
CUgraphNode nd = last_kernel(&g);
if (!nd) return 0;
CUlaunchAttributeValue a{};
a.sharedMemCarveout = (unsigned)pct;
CU(cuGraphKernelNodeSetAttribute(nd, CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, &a));
return 1;
}
"""
okc_capk__ext = None
def okc_capk_module():
	global okc_capk__ext
	if okc_capk__ext is None:
		okc_capk__ext = load_inline('okc_capk', cpp_sources=okc_capk_CPP, functions=['mark', 'retype_from', 'pad_last', 'carve_last'], extra_ldflags=['-lcuda'], extra_cflags=['-O2'], with_cuda=True, verbose=False)
	return okc_capk__ext

# ---- router.py as okc_router
okc_router_KSPLIT = 16
okc_router_CUDA_SRC_T = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>

constexpr int NE = 256, H = 8192, KSPLIT = 16, KPART = H / KSPLIT, ROWS = 16, TOPK = 8;

KTRACE_SRC
#define R32_BOUNDS __launch_bounds__(256)
template <int T, bool PRE, bool RED = false>
__global__ void R32_BOUNDS router_fp32_kernel(const float* __restrict__ x, const float* __restrict__ w,
float* __restrict__ partial) {
const int eb = blockIdx.x * ROWS, ks = blockIdx.y;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
KT_START();
asm volatile("griddepcontrol.launch_dependents;");
float4 wp[2][KPART / 4 / 32];
if constexpr (PRE) {
#pragma unroll
for (int r = 0; r < 2; r++)
#pragma unroll
for (int p = 0; p < KPART / 4 / 32; p++)
wp[r][p] = __ldg(reinterpret_cast<const float4*>(w + (size_t)(eb + 2 * warp + r) * H + ks * KPART) + p * 32 + lane);
asm volatile("griddepcontrol.wait;" ::: "memory");
}
__shared__ float4 xs[T][KPART / 4];
for (int i = threadIdx.x; i < T * KPART / 4; i += 256) {
const int t = i / (KPART / 4), c = i % (KPART / 4);
const float4* xr = reinterpret_cast<const float4*>(x + (size_t)t * H + ks * KPART) + c;
xs[t][c] = PRE ? __ldcg(xr) : *xr;
}
__syncthreads();
KT_WAITED(1);
float acc[2][T];
#pragma unroll
for (int r = 0; r < 2; r++)
#pragma unroll
for (int t = 0; t < T; t++) acc[r][t] = 0.f;
#pragma unroll
for (int r = 0; r < 2; r++) {
const float4* wr = reinterpret_cast<const float4*>(w + (size_t)(eb + 2 * warp + r) * H + ks * KPART);
#pragma unroll
for (int p = 0; p < KPART / 4 / 32; p++) {
const float4 wv = PRE ? wp[r][p] : __ldg(wr + p * 32 + lane);
#pragma unroll
for (int t = 0; t < T; t++) {
const float4 xv = xs[t][p * 32 + lane];
acc[r][t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
}
}
}
__shared__ __align__(16) float s_out[RED ? T : 1][ROWS];
#pragma unroll
for (int r = 0; r < 2; r++)
#pragma unroll
for (int t = 0; t < T; t++) {
float v = acc[r][t];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 0) {
if (RED) s_out[t][2 * warp + r] = v;
else partial[((size_t)ks * T + t) * NE + eb + 2 * warp + r] = v;
}
}
if constexpr (RED) {
if (lane == 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncthreads();
if (threadIdx.x == 0) {
#pragma unroll
for (int t = 0; t < T; t++)
asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
:: "l"(partial + (size_t)t * NE + eb), "r"((uint32_t)__cvta_generic_to_shared(&s_out[t][0])),
"r"(ROWS * 4) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
asm volatile("fence.proxy.async.global;" ::: "memory");
}
}
KT_END(1);
}

#define ROUTER_BULK 0

template <bool ZR, int NPT = 0>
__global__ void __launch_bounds__(1024) routing_kernel(const float* __restrict__ partial, int nparts, int T,
size_t pstride, int tstride,
const float* __restrict__ bias, float mult, float eps,
int* __restrict__ ids, float* __restrict__ weights, int lo_off,
int zero, int* __restrict__ rdy, int rdy_target) {
const int t = blockIdx.x, e = threadIdx.x & 255, grp = threadIdx.x >> 8, warp = e >> 5, lane = e & 31;
const int ng = blockDim.x >> 8;
KT_START();
const float be = bias[e];
if (ZR && rdy) {
if (threadIdx.x == 0) {
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(rdy) : "memory");
if (v >= rdy_target) break;
__nanosleep(128);
}
}
__syncthreads();
}
if constexpr (NPT > 0) asm volatile("griddepcontrol.wait;" ::: "memory");
KT_WAITED(0);
__shared__ float s_logit[4][NE];
float l[4] = {0.f, 0.f, 0.f, 0.f};
if constexpr (NPT > 0) {
const float* pe = partial + (size_t)grp * pstride + (size_t)t * tstride + e;
const size_t st = (size_t)ng * pstride;
float v[NPT];
#pragma unroll
for (int k = 0; k < NPT; k++) v[k] = pe[k * st];
#pragma unroll
for (int k = 0; k < NPT; k++) l[k & 3] += v[k];
} else
for (int p0 = grp; p0 < nparts; p0 += 32 * ng) {
float v[32];
#pragma unroll
for (int k = 0; k < 32; k++) {
const int p = p0 + k * ng;
const float* pe = partial + (size_t)p * pstride + (size_t)t * tstride + e;
if constexpr (ZR) {
v[k] = p < nparts ? __ldcg(pe) : 0.f;
if (p < nparts) *const_cast<float*>(pe) = 0.f;
} else {
v[k] = p < nparts ? *pe + (lo_off ? pe[lo_off] : 0.f) : 0.f;
}
}
#pragma unroll
for (int k = 0; k < 32; k++) l[k & 3] += v[k];
}
s_logit[grp][e] = (l[0] + l[1]) + (l[2] + l[3]);
__syncthreads();
if (ZR && rdy && threadIdx.x == 0 && atomicAdd(rdy + 1, 1) == (int)gridDim.x - 1) {
rdy[0] = 0;
rdy[1] = 0;
}
if (grp != 0) return;
float logit = s_logit[0][e];
for (int i = 1; i < ng; i++) logit += s_logit[i][e];
const float score = 1.f / (1.f + expf(-logit * mult));
float key = score + be;
__shared__ __align__(16) float s_key[NE], s_sc[NE], r_key[64];
__shared__ __align__(16) int r_idx[64];
__shared__ int s_sel[TOPK];
s_key[e] = key;
s_sc[e] = score;
asm volatile("bar.sync 1, 256;" ::: "memory");
{
const float4* wk = reinterpret_cast<const float4*>(s_key + warp * 32);
int r = 0;
#pragma unroll
for (int j = 0; j < 8; j++) {
const float4 o = wk[j];
r += ((o.x > key) | ((o.x == key) & (4 * j < lane))) + ((o.y > key) | ((o.y == key) & (4 * j + 1 < lane))) +
((o.z > key) | ((o.z == key) & (4 * j + 2 < lane))) + ((o.w > key) | ((o.w == key) & (4 * j + 3 < lane)));
}
if (r < TOPK) { r_key[warp * 8 + r] = key; r_idx[warp * 8 + r] = e; }
}
asm volatile("bar.sync 1, 256;" ::: "memory");
if (e < 64) {
const float k = r_key[e];
const int i = r_idx[e];
int r = 0;
#pragma unroll
for (int j = 0; j < 16; j++) {
const float4 o = reinterpret_cast<const float4*>(r_key)[j];
const int4 oi = reinterpret_cast<const int4*>(r_idx)[j];
r += ((o.x > k) | ((o.x == k) & (oi.x < i))) + ((o.y > k) | ((o.y == k) & (oi.y < i))) +
((o.z > k) | ((o.z == k) & (oi.z < i))) + ((o.w > k) | ((o.w == k) & (oi.w < i)));
}
if (r < TOPK) s_sel[r] = i;
}
asm volatile("bar.sync 1, 256;" ::: "memory");
if (warp == 0) {
float sum = 0.f;
#pragma unroll
for (int k = 0; k < TOPK; k++) sum += s_sc[s_sel[k]];
if (lane < TOPK) {
const int pick = s_sel[lane];
ids[t * TOPK + lane] = pick;
weights[t * TOPK + lane] = s_sc[pick] / (sum + eps);
}
}
KT_END(0);
}

template <bool PRE>
static void router_fp32_launch(void (*k)(const float*, const float*, float*), torch::Tensor x, torch::Tensor w,
torch::Tensor partial, bool bulk = false) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(NE / (bulk ? 32 : ROWS), KSPLIT);
cfg.blockDim = dim3(256);
cfg.stream = c10::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = PRE ? 1 : 0;
cudaLaunchKernelEx(&cfg, k, (const float*)x.data_ptr<float>(), (const float*)w.data_ptr<float>(),
partial.data_ptr<float>());
}

void router_fp32(torch::Tensor x, torch::Tensor w, torch::Tensor partial, int64_t mode) {
const int T = x.size(0);
TORCH_CHECK(ROUTER_BULK || mode != 2, "router_fp32: mode 2 needs -DROUTER_BULK=1");
#define BULK_ARM(n)
switch (T) {
#define CASE(n) case n: mode == 3 ? router_fp32_launch<false>(router_fp32_kernel<n, false, true>, x, w, partial) \
: BULK_ARM(n) mode == 1 ? router_fp32_launch<true>(router_fp32_kernel<n, true>, x, w, partial) \
: router_fp32_launch<false>(router_fp32_kernel<n, false>, x, w, partial); break;
CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
#undef BULK_ARM
default: TORCH_CHECK(false, "router_fp32: up to 8 tokens");
}
}

#define ROUTING_BIG 512
#define ROUTING_WIDE 16

void routing_rdy(torch::Tensor partial, int64_t nparts, torch::Tensor bias, double mult, double eps, torch::Tensor ids,
torch::Tensor weights, int64_t pstride, int64_t tstride, c10::optional<torch::Tensor> rdy,
int64_t rdy_target) {
const int T = ids.size(0);
int* rp = rdy.has_value() ? rdy->data_ptr<int>() : nullptr;
const int lo_off = (int)(tstride >> 32);
tstride &= 0xffffffffll;
const int zero = nparts < 0;
if (zero) nparts = -nparts;
auto stream = c10::cuda::getCurrentCUDAStream();
const int thr = nparts > ROUTING_WIDE ? ROUTING_BIG : 256;
const char* rt1 = getenv("OKC_RT1");
if ((!rt1 || atoi(rt1)) && T > 8 && !zero && !lo_off && !rp && nparts == 16 * (thr / 256)) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(T);
cfg.blockDim = dim3(thr);
cfg.stream = stream;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, routing_kernel<false, 16>, (const float*)partial.data_ptr<float>(), (int)nparts, T,
pstride ? (size_t)pstride : (size_t)T * NE, tstride ? (int)tstride : NE,
(const float*)bias.data_ptr<float>(), (float)mult, (float)eps, ids.data_ptr<int>(),
weights.data_ptr<float>(), lo_off, zero, rp, (int)rdy_target);
return;
}
(zero ? routing_kernel<true> : routing_kernel<false>)<<<T, nparts > ROUTING_WIDE ? ROUTING_BIG : 256, 0, stream>>>(partial.data_ptr<float>(), nparts, T,
pstride ? (size_t)pstride : (size_t)T * NE, tstride ? (int)tstride : NE,
bias.data_ptr<float>(), (float)mult,
(float)eps, ids.data_ptr<int>(), weights.data_ptr<float>(), lo_off, zero,
rp, (int)rdy_target);
}

void routing(torch::Tensor partial, int64_t nparts, torch::Tensor bias, double mult, double eps, torch::Tensor ids,
torch::Tensor weights, int64_t pstride, int64_t tstride) {
routing_rdy(partial, nparts, bias, mult, eps, ids, weights, pstride, tstride, c10::nullopt, 0);
}
"""
okc_router_CUDA_SRC = okc_router_CUDA_SRC_T.replace('KTRACE_SRC', ktrace.SRC)
okc_router_CPP_SRC = r"""
void router_fp32(torch::Tensor x, torch::Tensor w, torch::Tensor partial, int64_t mode);
void routing(torch::Tensor partial, int64_t nparts, torch::Tensor bias, double mult, double eps, torch::Tensor ids,
						 torch::Tensor weights, int64_t pstride, int64_t tstride);
void routing_rdy(torch::Tensor partial, int64_t nparts, torch::Tensor bias, double mult, double eps, torch::Tensor ids,
								 torch::Tensor weights, int64_t pstride, int64_t tstride, c10::optional<torch::Tensor> rdy, int64_t rdy_target);
""" + ktrace.CPP
okc_router__ext = None
def okc_router_module():
	global okc_router__ext
	if okc_router__ext is None:
		okc_router__ext = load_inline(name='okc_router_v5' + '', cpp_sources=okc_router_CPP_SRC, cuda_sources=okc_router_CUDA_SRC, functions=['router_fp32', 'routing', 'routing_rdy'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', *''.split()])
	return okc_router__ext

# ---- layer_v31.py
W5_FLAGS = ''
W5_FLAGS_SMALL = '-DW5_SPEX=2 -DW5_SPEX_TMA=1 -DW5_MR=104 -DW5_MRP=64 -DW5_SPEX_META=1 -DW5_DTYPE=1 -DW5_SPEX_BPART=1'
W5_FLAGS_BIG = '-DW5_SAMEX=1 -DW5_EF2=1 -DW5_FIN_C8=1 -DW5_PDH=1 -DW5_RDL=1 -DW5_TAIL=1 -DW5_LQF=1 -DW5_TAILR=24 -DW5_GLU=1 -DW5_LDP=1 -DW5_ROWS=2'
W5_TAIL_FLAGS = ' -DW5_TAIL=1 -DW5_LQF=1 -DW5_TAILR=24'
def _w5_flags(T):
	if T > 128:
		return (W5_FLAGS + ' ' + W5_FLAGS_BIG).strip()
	return (W5_FLAGS_SMALL + ' ' + W5_FLAGS + ' -DW5_L2F_BLK=1' + ' -DW5_SITC0=1 -DW5_ZACC=1' + W5_TAIL_FLAGS).strip()
def _w5_l2f_w(state, flags):
	return state['up_w'] if '-DW5_L2F_BLK=1' in flags else state['dense']['unpooler']
VG_RED = True
GEMM_SK = set()
CB_SPLIT = {'pool_router': 4}
MOE_FUSED_MIN_T = 2
RDYE = True
PXV = True
MOE_T1 = True
EDG_FB = False
RES_RT_SMEM4 = 33792
U_PRE_KP, U_PRE_RG = (int(v) for v in '4,1'.split(','))
MOE_TN_MAX = 1
HIDDEN = 8192
D_EXPERT = 4096
QKV = 2304
TOP_K = 8
UNPOOL_SLICE = 1024
DENSE_MAX = 8
WS_MAX = 0
WS_NAMES = ('qkv_gate', 'o', 'pooler', 'unpooler')
ROUTER_DENSE_MAX = 32
DT = {}
ROUTE_PLAN_MAX = 8
ROUTE_PLAN_BIG = 65
DT_SLOTS = 264
SIDE_PRIO = -1
ROUTER_FIRST = 129
PSS_LO = 0
PSS_HI = 0
WG4_T = 65
DT_SLOTS_SMALL = 396
DT_SMALL_NAMES = {'pooler'}
DT_SMALL_TMAX = 16
DT_XALL = {'unpooler'}
VG = {'pooler'}
VG_C = 2
QXR_GD = 3
QXR_GF = 12
QXR_FLAGS = ''
FUSED_AA_LOAD = [x for x in ''.split(',') if x and x != '0']
COL_QP = {'v16f', 'v32f'}
COL_DXC = {'d16f'}
COL_PXS = {'d32f': 25600}
AB_P2 = 1
AB_PW = 2
RCHAIN = 8
def _vg_flags(extra=''):
	flags = '' + '' + VG_RT_FLAGS + f' -DVG_PREW128={VG_PREW128}' + f' -DVG_PREW256={VG_PREW256}' + '' + extra
	return flags.strip()
def _vg_module(extra=''):
	return okc_vg_module(_vg_flags(extra))
def _vg66_module():
	return okc_vg66_module(_vg_flags(' -DVG_RELAX=1 -DVG_ENDREAD=1'))
OPRE_WG = (9, 32)
V1A_OPRE_PACE = 2482
FA1_OPRE_PACE = 50
VG_RT_FLAGS = ' -DVG_RT2=1 -DVG_RHL=1 -DVG_RSIG=1 -DVG_RTK=1 -DVG_STAGES128=5'
assert True, 'OKC_VG_RT: routing inside vg (route chains 7, 8, 10)'
RC_GR_T = {128: 32, 256: 16}
VG_E_T = {128: 2, 256: 2}
VG_ER_T = {128: -2, 256: 0}
VG_PREW256 = 2
VG_ALTS = ''
VG_FB128 = False
VG_D1_FLAGS = '-DVG_LEAN=1 -DVG_NW=4 -DVG_NX=8 -DVG_DLOP=1 -DVG_TRIM=6 -DVG_COLD=6 -DVG_SMR=200 -DVG_SMRP=104 -DVG_BFX=1 -DVG_UB=72'
VG_PREW128 = 2
RC8_EARLY = 129
def _vg(name, T):
	return name in VG and T in (128, 256)
def _dt(name, T):
	r = None
	return False
DX = {}
for _k, _v in (x.split('=') for x in 'qkv_gate=1-32,pooler=1-32,unpooler=9-32,router=9-32'.replace('+', ',').split(',') if x):
	DX.setdefault(_k, []).append(tuple((int(t) for t in _v.split('-'))))
DX_SLOTS = 264
DX_SLOTS_AT = [(k.split('@')[0], *(int(t) for t in k.split('@')[1].split('-')), int(v)) for k, v in (x.split(':') for x in 'qkv_gate@1-1:144'.replace('+', ',').split(',') if x)]
def _dx_slots(name, T):
	for n, lo, hi, v in DX_SLOTS_AT:
		if n == name and lo <= T <= hi:
			return v
	return DX_SLOTS
DX_ROUTER_SLOTS = 64
QKV_SPLIT = (0, 0)
QKV_SPLIT_SLOTS = 140
QKV_SPLIT_GSLOTS = 128
QKV_QKV = 1280
QKV_SPLIT_LATE = True
QKV_SPLIT_FORK = True
QKV_SPLIT_GCFG = (4, 4, 2, 0)
QKV_SPLIT_GPRIO = -5
def _qkv_split(T):
	return QKV_SPLIT[0] <= T <= QKV_SPLIT[1] and _dx('qkv_gate', T) and (T <= O_PRE_MAX)
ROUTER_SK = (0, 0)
ROUTER_SK_CFG = (3, 3, 3, 132)
def _router_sk(T):
	return ROUTER_SK[0] <= T <= ROUTER_SK[1]
PR_SK = (0, 0)
PR_SK_CFG = (4, 2, 4, 264, 2, 132)
def _pr_sk(T):
	return PR_SK[0] <= T <= PR_SK[1] and T > 8
DX_CFG = {'qkv_gate': (4, 4, 2, 0), 'unpooler': (4, 2, 4, 2), 'pooler': (4, 2, 1, 0)}
DX_CFG_DEFAULT = (4, 2, 4, 0)
DX_CFG_AT = [(k.split('@')[0], *(int(t) for t in k.split('@')[1].split('-')), tuple((int(t) for t in v.split('/')))) for k, v in (x.split(':') for x in 'qkv_gate@1-8:6/6/2/0,unpooler@9-32:6/2/5/2'.replace('+', ',').split(',') if x)]
def _dx_cfg(name, T):
	for n, lo, hi, v in DX_CFG_AT:
		if n == name and lo <= T <= hi:
			return v
	return DX_CFG.get(name, DX_CFG_DEFAULT)
def _dx(name, T):
	return any((lo <= T <= hi for lo, hi in DX.get(name, ()))) and (not _dxs(name, T))
def _router_b(hi, lo, wg=False):
	try:
		return okc_dense_x_stack_b([hi, lo], wg=wg)
	except AssertionError as e:
		if 'too many corrections in a stage' not in str(e):
			raise
		return None
def _dxl(c, T):
	return c['Lw'] if T > 16 else c['L']
DXS = {}
for _k, _v in (x.split('=') for x in 'qkv_gate=1-8'.replace('+', ',').split(',') if x):
	DXS.setdefault(_k, []).append(tuple((int(t) for t in _v.split('-'))))
DXS_CFG_AT = [(k.split('@')[0], *(int(t) for t in k.split('@')[1].split('-')), tuple((int(t) for t in v.split('/')))) for k, v in (x.split(':') for x in ('qkv_gate@1-1:6/6/2/132/1,' + 'qkv_gate@1-8:6/6/2/132,qkv_gate@9-16:4/4/2/264,qkv_gate@17-32:4/2/1/264').replace('+', ',').split(',') if x)]
DXS_CFG0 = (6, 6, 2, 132)
def _dxs(name, T):
	return any((lo <= T <= hi for lo, hi in DXS.get(name, ())))
def _dxs_cfg(name, T):
	for n, lo, hi, v in DXS_CFG_AT:
		if n == name and lo <= T <= hi:
			return v
	return DXS_CFG0
DW_SLOTS = 132
QKV_BMM = 4
QKV_BMM_MAX = 128
QKV_BMM1 = 8
QKV_BMM_S = 256
QKV_BMM_F = 256
O_PRE_FULL = True
O_PRE_MAX = 32
ROUTER_BULK = 0
ROUTER_TARGET = 64
RF8 = [tuple((int(t) for t in r.split('-'))) for r in '1-1,8-8'.split(',') if r]
PXB = 1
RF8_RPT = 256
RF8_PDL = 0
PXR = True
def _rf8(T):
	return any((lo <= T <= hi for lo, hi in RF8)) and T <= 8
UNPOOL_PF = 0
_pk_off = [False]
def _pk(T, cfg):
	return not _pk_off[0] and T == 1 and (cfg['q_len'] == 1) and (bool(cfg['window']) or okc_pk_FULL)
def _dw(name, T):
	r = None
	return False
def _gx(T):
	n = 'unpooler'
	return T == 256 and (not _vg(n, T)) and (not _dxs(n, T)) and (not _dx(n, T)) and (not _dw(n, T)) and (not _dt(n, T)) and (not (T <= WS_MAX and n in WS_NAMES)) and (n not in GEMM_SK)
COMPRESSED = ()
CUBLAS_SMALL = {'pooler', 'qkv_gate'}
ROPE_POSITIONS = 2097152
def prepare(weights):
	device = weights['qkv_gate'].device
	mods = [okc_vattn_module] + [okc_attn_module, okc_dense_module, okc_fused_module, okc_router_module, okc_moe__module, okc_o_pre_module] + ([okc_dense_x_module] if DX else []) + [_vg_module] + [lambda: _vg_module(' -DVG_RELAX=1 -DVG_ENDREAD=1 -Xcompiler -fno-gnu-unique')] + [_vg66_module] + [okc_pk_module] + [okc_pk_module_full] + [okc_v1_route_module] + [okc_v1_rf_module] + [okc_v1a1_module] + [lambda: okc_moe_w5_module(_w5_flags(128))] + ([lambda: okc_moe_w5_module(_w5_flags(256))] if _w5_flags(256) != _w5_flags(128) else []) + [okc_fa1_module] + [okc_vsa_module] + [okc_vsh_module] + [lambda: okc_qxr_module(QXR_FLAGS), okc_vsa_module_qg] + [okc_wo_module] + [okc_up_module] + [okc_moe_t1u_module] + [lambda: okc_gx_module('-DGX_WO=1')] + [lambda: okc_gx_module('-DGX_S1PF=1')]
	with concurrent.futures.ThreadPoolExecutor(len(mods)) as pool:
		list(pool.map(lambda load: load(), mods))
	router = weights['router']
	hi = router.to(torch.bfloat16)
	lo = (router - hi.float()).to(torch.bfloat16)
	a1, b1 = okc_fused_residual_coefficients(weights['attn_residual_gate'])
	a2, b2 = okc_fused_residual_coefficients(weights['ffn_residual_gate'])
	inv_freq = 1.0 / 500000.0 ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64)
	freqs = torch.einsum('i,j -> ij', torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
	state = {'dense': {name: weights[name].contiguous() for name in ('qkv_gate', 'o', 'pooler', 'unpooler')}, 'tiles': {name: okc_dense_prepare_weight(weights[name].contiguous()) for name in ('qkv_gate', 'o', 'pooler', 'unpooler')}, 'comp': {name: okc_dense_c_compress(weights[name].contiguous()) for name in COMPRESSED}, 'ws_comp': {name: okc_dense_c_compress(weights[name].contiguous()) for name in ()}, 'ws_layout': {}, 'dt_comp': {}, 'dt_ctr': {}, 'dt_mod': None, 'o_pre_mod': okc_o_pre_module(), 'v1_tail_mod': None, 'v1_route_mod': okc_v1_route_module(), 'v1_rf_mod': okc_v1_rf_module(), 'wo_mod': okc_wo_module(), 'wo_gx_mod': okc_gx_module('-DGX_WO=1'), 'up_mod': okc_up_module(), 'up_w': okc_up_prepare(weights['unpooler']), 'o_pre_w': okc_o_pre_prepare(weights['o']), 'o_pre_wsw': okc_o_pre_prepare_wg(weights['o']), 'mo1_w': None, 'bnd_sums': torch.zeros(2, 8, 4, dtype=torch.float32, device=device), 'bnd_cnt': torch.zeros(1, dtype=torch.int32, device=device), 'tt_sums': torch.zeros(2, 16, 4, dtype=torch.float32, device=device), 'tt_cnt': torch.zeros(1, dtype=torch.int32, device=device), 'u_pre_w': okc_o_pre_prepare(weights['unpooler'][:UNPOOL_SLICE]), 'dense_c_mod': None, 'router_tiles': okc_dense_prepare_weight(torch.cat([hi, lo]).contiguous()), 'router': router.contiguous(), 'router_rf': router.reshape(16, 16, 16, 512).permute(0, 2, 1, 3).contiguous(), 'router_hi_t': hi.t().contiguous(), 'router_lo_t': lo.t().contiguous(), 'pool_router_t': torch.cat([weights['pooler'].t(), hi.t(), lo.t()], dim=1).contiguous(), 'pool_router': None, 'router_bias': weights['router_bias'].float().contiguous(), 'a1': a1, 'b1': b1, 'a2': a2, 'b2': b2, 'w1p': (1.0 + weights['pre_ffn_norm'].float()).contiguous(), 'w2p': (1.0 + weights['pre_expert_norm'].float()).contiguous(), 'w3p': (1.0 + weights['post_ffn_norm'].float()).contiguous(), 'w4p': (1.0 + weights['next_pre_attn_norm'].float()).contiguous(), 'moe': okc_moe_prepare({'w13': weights['w13'], 'w13_sf': weights['w13_sf'], 'w13_gs': weights['w13_gs'], 'w2': weights['w2'], 'w2_sf': weights['w2_sf'], 'w2_gs': weights['w2_gs'], 'post_norm_w': weights['post_expert_norm']}, t1=False), 'dense_mod': okc_dense_module(), 'ws_mod': None, 'fused_mod': okc_fused_module(), 'fused_alts': {t: okc_fused_module(t) for t in FUSED_AA_LOAD}, 'router_mod': okc_router_module(), 'attn': okc_attn_Attention(device), 'side': torch.cuda.Stream(device, priority=SIDE_PRIO), 'gs': torch.cuda.Stream(device, priority=QKV_SPLIT_GPRIO), 'qkv_sig': torch.zeros(2, dtype=torch.int32, device=device), 'qxr_ctl': torch.zeros(16 + 256, dtype=torch.int32, device=device), 'gate_sig': torch.zeros(2, dtype=torch.int32, device=device), 'pf': torch.cuda.Stream(device), 'epf': torch.cuda.Stream(device), 'cos_sin': torch.cat((freqs.cos(), freqs.sin()), dim=-1), 'qk_norm': FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=1e-05), 'o_norm_gate': FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=1e-05, has_weight=False), True, 64), 'bufs': {}}
	del freqs
	okc_gx_module('-DGX_S1PF=1').gx_init()
	if okc_vsa_cluster_for(16, True) == 6641:
		r = okc_qxr_roles(16, 6)
		if r is not None:
			okc_qxr_module(QXR_FLAGS).qxr_init()
			okc_qxr_module(QXR_FLAGS).qxr_roles(r[0])
			state['qxr_role'] = r[0]
	f128 = _w5_flags(128)
	okc_moe_w5_set_l2f(_w5_l2f_w(state, f128), f128)
	state['w5_l2f'] = {f128}
	if DX or DXS:
		state['dx_mod'] = okc_dense_x_module()
		state['dx_comp'] = {}
		names = list(DX) + [n for n in DXS if n not in DX]
		state['pr_rdy'] = torch.zeros(2, dtype=torch.int32, device=device)
		for name in names:
			if name == 'router':
				for key, wg in (('dx_router', False), ('dx_router_wg', True)):
					if wg and (not any((r[1] > 16 for r in DX.get('router', ())))):
						continue
					rb = _router_b(hi, lo, wg)
					if rb is not None:
						state[key] = rb
				continue
			c = okc_dense_x_compress_b(weights[name].contiguous())
			L = okc_dense_x_relayout_b(c, c['W'].shape[0] * 16)
			c = {k: v for k, v in c.items() if k != 'W'}
			state['dx_comp'][name] = dict(c, L=L)
			if any((hi > 16 for _, hi in DX.get(name, ()))):
				cw = okc_dense_x_compress_wg(weights[name].contiguous())
				assert cw['scale'] == c['scale']
				state['dx_comp'][name]['Lw'] = okc_dense_x_relayout_b(cw, cw['W'].shape[0] * 16).to(device)
				del cw
	for name in DT:
		c = state['comp'].get(name) or okc_dense_c_compress(weights[name].contiguous())
		state['dt_comp'][name] = dict(c, L=okc_dense_t_relayout(c, c['W'].shape[0] * 16, 1))
	for T in (1, 8, 16, 32):
		pass
	state['vg_mod'] = _vg_module()
	state['vg_tail_mod'] = _vg_module(' -DVG_RELAX=1 -DVG_ENDREAD=1 -Xcompiler -fno-gnu-unique')
	state['vg66_mod'] = _vg66_module()
	if state['vg66_mod'] is not None:
		okc_vg66_plan_tensor(device)
		okc_vg66_plan_tensor(device, 128)
	state['vg_alts'] = {n: _vg_module(' ' + f.replace(',', ' ') + ' -Xcompiler -fno-gnu-unique') for n, f in (x.split(':', 1) for x in VG_ALTS.split(';') if x)}
	state['vg_grid'] = {T: min(132 // VG_C, state['vg_mod'].vg_max_clusters(T, VG_C)) * VG_C for T in (128, 256)}
	state['router_pool_rows'] = torch.cat([hi, lo, weights['pooler']]).contiguous()
	state['router_pool_rows_hl'] = torch.cat([torch.stack([hi.view(32, 8, -1), lo.view(32, 8, -1)], 1).reshape(512, -1), weights['pooler']]).contiguous()
	state['pool_router_rows'] = torch.cat([weights['pooler'], hi, lo]).contiguous()
	fb128 = [m for n, m in state['vg_alts'].items() if 'VG_FB128=1' in dict((x.split(':', 1) for x in VG_ALTS.split(';') if x))[n]]
	if fb128:
		cfb = okc_vg_compress_b(weights['pooler'].contiguous())
		Lfb = okc_vg_relayout_b128(cfb, weights['pooler'].contiguous())
		assert Lfb is not None, 'OKC_VG_FB128: a format-B tile of the pooler needs more than 4 corrections'
		state['vg_fb128'] = (Lfb, cfb['scale'])
		Wv = state['router_pool_rows_hl']
		for m in fb128 + []:
			m.vg_set_fb128(Lfb, cfb['scale'], Wv)
		fx = [m for n, m in state['vg_alts'].items() if re.search('VG_COLD=[6-9]\\b|VG_FIX=[1-9]', dict((x.split(':', 1) for x in VG_ALTS.split(';') if x))[n])]
		if re.search('VG_COLD=[6-9]\\b|VG_FIX=[1-9]', '' + ' ' + VG_D1_FLAGS) and VG_FB128:
			fx.append(state['vg_mod'])
		if fx:
			fix = okc_vg_fix_b128(cfb, weights['pooler'].contiguous())
			for m in fx:
				m.vg_set_fix(*fix)
	state['rc_rdy'] = torch.zeros(1, dtype=torch.int32, device=device)
	state['rc_routed'] = torch.zeros(1, dtype=torch.int32, device=device)
	state['rc_gate'] = torch.zeros(3, dtype=torch.int32, device=device)
	state['rc_gbar'] = torch.zeros(2, dtype=torch.int32, device=device)
	state['rc_fill'] = torch.zeros(33, dtype=torch.int32, device=device)
	for T in (128, 256):
		for name, (n, k) in (('qkv_gate', (QKV, HIDDEN)), ('o', (HIDDEN, 1024)), ('pooler', (D_EXPERT + 512, HIDDEN)), ('unpooler', (HIDDEN, D_EXPERT))):
			if name in VG:
				okc_vg_plan_tensor(n, k, state['vg_grid'][T] // VG_C, VG_C, VG_E_T[T], device)
				if name == 'pooler' and RCHAIN:
					okc_vg_plan_tensor(n, k, state['vg_grid'][T] // VG_C, VG_C, VG_E_T[T], device, 512 // 128 // VG_C, RC_GR_T[T], VG_ER_T[T])
	assert True, "OKC_T1U: moe_t1's layouts aren't built (res_rt path only)"
	m = state['moe']
	m['w13u'], m['w2u'] = okc_moe_t1u_layouts(m['w13'], m['s13'], m['w2'], m['s2'])
	m['u_inter'], m['u_ctl'] = okc_moe_t1u_buffers(device)
	assert okc_moe_t1u_module().u_tail(), 'OKC_U_TAIL: moe_t1u built with -DU_TAIL=0 (OKC_U_FLAGS)'
	m['u_tail_w'] = okc_moe_t1u_tail_layout(weights['unpooler'][:UNPOOL_SLICE])
	m['u_tbuf'] = okc_moe_t1u_tail_scratch(device)
	foreign = RES_RT_SMEM4
	state['u_excl_pad'] = okc_moe_t1u_module().u_excl(foreign)
	state['pk'] = okc_pk_prepare(weights, device)
	okc_capk_module()
	state['router_rf8'] = state['router_rf']
	if state.get('dx_mod') is not None and state['dx_mod'].rf_native_layout():
		state['router_rf8'] = state['router_rf'].reshape(256, 16, 64, 8).permute(0, 2, 1, 3).contiguous()
	torch.cuda.synchronize()
	okc_moe_finish(state['moe'])
	okc_moe_w5_prepare_sparse(state['moe'], state['w2p'])
	okc_moe_w5_prepare_sparse_tma(state['moe'], _w5_flags(128))
	return state
def _ws_layout(state, name, n, k, T):
	ks = okc_dense_splits(n, k, T)
	key = (name, 1 if T <= 8 else 2 if T <= 16 else 4, n, ks)
	lay = state['ws_layout'].get(key)
	if lay is None:
		lay = okc_dense_ws_relayout(state['ws_comp'][name], n, T, ks)
		state['ws_layout'][key] = lay
	return (lay, ks)
ARENA_TMAX = 0
class Arena:

	def __init__(self, dev, nbytes):
		self.buf = torch.empty(nbytes + (2 << 20), dtype=torch.uint8, device=dev)
		self.off = -self.buf.data_ptr() % (2 << 20)

	def empty(self, *shape, dtype, zero=False):
		n = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
		if self.off + n > self.buf.numel():
			raise RuntimeError('arena full')
		t = self.buf[self.off:self.off + n].view(dtype).view(*shape)
		self.off += (n + 255) // 256 * 256
		return t.zero_() if zero else t
def _empty(b, *shape, dtype, dev):
	a = b.get('_arena')
	return a.empty(*shape, dtype=dtype) if a is not None else torch.empty(*shape, dtype=dtype, device=dev)
def _buffers(state, T, dev):
	b = state['bufs'].get(T)
	if b is None:
		ar = Arena(dev, 96 << 20) if T <= ARENA_TMAX else None

		def emp(*shape, dtype=torch.float32):
			return ar.empty(*shape, dtype=dtype) if ar is not None else torch.empty(*shape, dtype=dtype, device=dev)
		bf16, i32 = (torch.bfloat16, torch.int32)
		ks = {name: okc_dense_splits(n, k, T) for name, n, k in (('qkv_gate', QKV, HIDDEN), ('o', HIDDEN, 1024), ('pooler', D_EXPERT, HIDDEN), ('unpooler', UNPOOL_SLICE, D_EXPERT))}
		ks['router'] = okc_dense_splits(512, HIDDEN, T, ROUTER_TARGET)
		if _dx('router', T) or False:
			ks['router_dx'] = okc_dense_x_splits(512, HIDDEN, 1, DX_ROUTER_SLOTS)
		b = {'ks': ks, '_arena': ar, 's1': emp(T, HIDDEN), 'h': emp(T, HIDDEN, dtype=bf16), 'h32': emp(T, HIDDEN), 'x': emp(T, D_EXPERT, dtype=bf16), 's2': emp(T, HIDDEN), 'out': emp(T, HIDDEN, dtype=bf16), 'rpart': emp(max(okc_router_KSPLIT, 2 * ks['router'], 2 * ks.get('router_dx', 0)), T, 256), 'ids': emp(T, TOP_K, dtype=i32), 'w': emp(T, TOP_K)}
		if _rf8(T):
			b['rf_part'] = torch.zeros(16, T, 256, dtype=torch.int64, device=dev)
			b['rf_ep'] = torch.ones(1, dtype=torch.int32, device=dev)
			b['rfx_tick'] = torch.zeros(32, dtype=torch.int32, device=dev)
			b['rfx_ss'] = torch.zeros(T, 32, dtype=torch.float32, device=dev)
			if T == 1 and PXB:
				b['rfp_p'] = torch.zeros(T, D_EXPERT, dtype=torch.float32, device=dev)
		if T <= max(DENSE_MAX, WS_MAX):
			ks['unpooler'] = okc_dense_splits(UNPOOL_SLICE if T <= DENSE_MAX else HIDDEN, D_EXPERT, T)
		unpool_rows = UNPOOL_SLICE if T <= DENSE_MAX else HIDDEN
		for name, key, n, k in (('qkv_gate', 'qkv_p', QKV, HIDDEN), ('o', 'o_p', HIDDEN, 1024), ('pooler', 'pool_p', D_EXPERT, HIDDEN), ('unpooler', 'unpool_p', unpool_rows, D_EXPERT)):
			if _dt(name, T):
				ks[name] = okc_dense_t_splits(n, k, 1, DT_SLOTS_SMALL if 8 < T <= DT_SMALL_TMAX and name in DT_SMALL_NAMES else DT_SLOTS)
			if _dxs(name, T):
				ks[name] = okc_dense_x_xs_parts(n, k, _dxs_cfg(name, T)[3])
			if _dx(name, T):
				ks[name] = okc_dense_x_splits(n, k, 1, _dx_slots(name, T))
				if name == 'qkv_gate' and _qkv_split(T):
					ks[name] = okc_dense_x_splits(QKV_QKV, k, 1, QKV_SPLIT_SLOTS)
					ks['gate'] = okc_dense_x_splits(n - QKV_QKV, k, 1, QKV_SPLIT_GSLOTS)
					b['gate_p'] = emp(ks['gate'], T, n - QKV_QKV)
			if name == 'pooler' and _pr_sk(T):
				ks[name] = okc_dense_x_pr_parts(n, k, PR_SK_CFG[3], 512 // 128 * (k // 64), PR_SK_CFG[5])
			if _dt(name, T) or _dx(name, T) or _dxs(name, T) or (T <= max(DENSE_MAX, WS_MAX)) or (name == 'pooler' and _pr_sk(T)):
				b[key] = emp(ks[name], T, n)
				if name + '@x' in ks:
					b[key].zero_()
			if _dw(name, T):
				n = n + 512 if name == 'pooler' else n
				ks[name] = okc_dense_w_splits(n, k, DW_SLOTS)
				b[key] = emp(ks[name], T, n)
		state['bufs'][T] = b
	return b
def _rc_gr(T):
	return RC_GR_T[T]
def _vg_proj(x, W, name, state, b, nbf=None, route=None, done=None, ps=None, ep=None, red=False, balanced=False):
	if W is state.get('router_pool_rows'):
		W = state['router_pool_rows_hl']
	vm = state['vg_mod']
	T, (N, K) = (x.shape[0], W.shape)
	if T == 256 and state.get('vg_tail_mod') is not None:
		vm = state['vg_tail_mod']
	nbf = nbf or N
	G = state['vg_grid'][T] // VG_C
	nr = (N - nbf) // 128 // VG_C if nbf < N else 0
	E, Er = (VG_E_T[T], VG_ER_T[T])
	if T == 128:
		E, Er = (E, Er)
	gr = _rc_gr(T) if nr else 0
	if (T, N, K, G, VG_C, nr) == (128, 4608, 8192, 66, 2, 2) and state.get('vg66_mod') is not None:
		vm, gr = (state['vg66_mod'], 20)
		tab, P32, P = okc_vg66_plan_tensor(x.device, 128)
	elif balanced and (T, N, K, G, VG_C, nr) == (256, 4608, 8192, 66, 2, 2) and (state.get('vg66_mod') is not None):
		vm, gr = (state['vg66_mod'], 20)
		tab, P32, P = okc_vg66_plan_tensor(x.device)
	else:
		tab, P32, P = okc_vg_plan_tensor(N, K, G, VG_C, E, x.device, nr, gr, Er)
	key = ('vg', name, T, P32, P)
	if key not in b:
		if nr:
			b[key] = torch.empty(P, T, nbf, dtype=torch.bfloat16, device=x.device)
			b[key + ('32',)] = torch.empty(P32, T, (N - nbf) // 2, dtype=torch.float32, device=x.device)
		else:
			b[key] = torch.empty(P, T, N, dtype=torch.bfloat16, device=x.device)
			b[key + ('32',)] = None
	if nr and route is not None and (ps is not None):
		bias, mult, eps, ids, w = route
		vm.vg_route_ps(x, W, b[key], tab, G * VG_C, VG_C, b[key + ('32',)], state['rc_rdy'], VG_C * gr, bias, mult, eps, ids, w, state['rc_routed'], *ps)
		return (b[key], b[key + ('32',)], P, P32)
	if nr and route is not None and (ep is not None):
		bias, mult, eps, ids, w = route
		out, np_ = (b[key], P)
		if red:
			if key + ('red',) not in b:
				b[key + ('red',)] = torch.zeros(1, T, nbf, dtype=torch.bfloat16, device=x.device)
			out, np_ = (b[key + ('red',)], 1)
		vm.vg_route_ep(x, W, out, tab, G * VG_C, VG_C, b[key + ('32',)], state['rc_rdy'], VG_C * gr, bias, mult, eps, ids, w, state['rc_routed'], ep[0], ep[1], state['rc_fill'], ep[2], ep[3], int(ep[4]), int(red))
		return (out, b[key + ('32',)], np_, P32)
	if nr and route is not None:
		bias, mult, eps, ids, w = route
		vm.vg_route(x, W, b[key], tab, G * VG_C, VG_C, b[key + ('32',)], state['rc_rdy'], VG_C * gr, bias, mult, eps, ids, w, state['rc_routed'], done)
		return (b[key], b[key + ('32',)], P, P32)
	if nr:
		vm.vg(x, W, b[key], tab, G * VG_C, VG_C, b[key + ('32',)], state['rc_rdy'], None, 1.0)
		return (b[key], b[key + ('32',)], P, P32)
	vm.vg(x, W, b[key], tab, G * VG_C, VG_C, None, None, None, 1.0)
	return (b[key], P)
def _proj(x, name, state, b, rows):
	T = x.shape[0]
	if _vg(name, T) and rows == state['dense'][name].shape[0]:
		return _vg_proj(x, state['dense'][name], name, state, b)
	if _dxs(name, T):
		key = {'qkv_gate': 'qkv_p', 'o': 'o_p', 'pooler': 'pool_p', 'unpooler': 'unpool_p'}[name]
		out, c = (b[key], state['dx_comp'][name])
		v = _dxs_cfg(name, T)
		S, D, P, G, ps = (v[0], v[1], v[2], v[3], v[4] if len(v) > 4 else 0)
		slot = {'qkv_gate': 0, 'o': 1, 'pooler': 2, 'unpooler': 3}[name]
		state['dx_mod'].dense_x(x, c['L'], out, rows, 0, okc_dense_x_cfg(S, D, P, ps, slot, nbig=out.shape[0], skgrid=G), c['scale'], 0, None)
		return (out, b['ks'][name])
	if _dx(name, T):
		key = {'qkv_gate': 'qkv_p', 'o': 'o_p', 'pooler': 'pool_p', 'unpooler': 'unpool_p'}[name]
		out, c, ks = (b[key], state['dx_comp'][name], b['ks'][name])
		S, D, P, ps = _dx_cfg(name, T)
		slot = {'qkv_gate': 0, 'o': 1, 'pooler': 2, 'unpooler': 3}[name]
		kb, nb = b['ks'].get(name + '@x', (ks, 0))
		state['dx_mod'].dense_x(x, _dxl(c, T), out, rows, kb, okc_dense_x_cfg(S, D, P, ps, slot, nbig=nb), c['scale'], 0, None)
		return (out, ks)
	if name == 'qkv_gate' and (ROUTER_DENSE_MAX < T <= QKV_BMM_MAX or T == 1):
		return _qkv_bmm(x, state, QKV_BMM1 if T == 1 else QKV_BMM)
	if _dw(name, T):
		key = {'qkv_gate': 'qkv_p', 'o': 'o_p', 'pooler': 'pool_p', 'unpooler': 'unpool_p'}[name]
		out = b[key]
		state['dw_mod'].dense_w(x, state['dw_L'][name], out, out.shape[2], out.shape[0])
		return (out, out.shape[0])
	if _dt(name, T):
		key = {'qkv_gate': 'qkv_p', 'o': 'o_p', 'pooler': 'pool_p', 'unpooler': 'unpool_p'}[name]
		out, c = (b[key], state['dt_comp'][name])
		ks = b['ks'][name]
		slot = {'qkv_gate': 0, 'o': 1, 'pooler': 2, 'unpooler': 3}[name] << 2
		qctr = None
		mode = 0 if name in DT_XALL or T <= 16 else 2
		state['dt_mod'].dense_t(x, c['L'], c['e0'], out, rows, ks, 1, slot | mode, qctr)
		return (out, ks)
	if T <= WS_MAX and name in WS_NAMES:
		key = {'qkv_gate': 'qkv_p', 'o': 'o_p', 'pooler': 'pool_p', 'unpooler': 'unpool_p'}[name]
		out, c = (b[key], state['ws_comp'][name])
		lay, ks = _ws_layout(state, name, rows, x.shape[1], T)
		assert ks == out.shape[0], (name, ks, out.shape)
		state['ws_mod'].dense_ws(x, lay, c['cofs'], c['cpos'], c['cval'], c['e0'], out, rows, ks, True)
		return (out, ks)
	if x.shape[0] <= DENSE_MAX and name in state['comp'] and (rows <= state['comp'][name]['W'].shape[0] * 16):
		key = {'qkv_gate': 'qkv_p', 'o': 'o_p', 'pooler': 'pool_p', 'unpooler': 'unpool_p'}[name]
		out, c = (b[key], state['comp'][name])
		state['dense_c_mod'].dense_c(x, c['W'], c['cofs'], c['cpos'], c['cval'], c['e0'], out, rows, b['ks'][name], True)
		return (out, b['ks'][name])
	if x.shape[0] <= DENSE_MAX and name not in CUBLAS_SMALL:
		key = {'qkv_gate': 'qkv_p', 'o': 'o_p', 'pooler': 'pool_p', 'unpooler': 'unpool_p'}[name]
		out = b[key]
		state['dense_mod'].dense(x, state['tiles'][name], out, rows, b['ks'][name], rows, True)
		return (out, b['ks'][name])
	if name in CB_SPLIT and x.shape[0] > 64:
		return (_cb_split(x, state['dense'][name][:rows], CB_SPLIT[name]), CB_SPLIT[name])
	return (_bf16_gemm_dispatch_impl(x, state['dense'][name][:rows], None), 1)
def _qkv_bmm(x, state, ks):
	T, K = x.shape
	W = state['dense']['qkv_gate']
	out = torch.bmm(x.view(T, ks, K // ks).transpose(0, 1), W.view(W.shape[0], ks, K // ks).permute(1, 2, 0), out_dtype=torch.float32)
	return (out, ks)
def _cb_split(x, w, s):
	T, K = x.shape
	kc = K // s
	xv = x.as_strided((s, T, kc), (kc, K, 1))
	wv = w.as_strided((s, kc, w.shape[0]), (kc, 1, K))
	return torch.bmm(xv, wv, out_dtype=torch.float32)
def _dbg(tag, **tensors):
	pass
CHUNK_T = 256
CHUNK_TAILS = {8: (2, 16, 32), 1: (16, 32)}
def _chunk_data(data, b0, b1, L):
	cfg = dict(data['config'])
	cfg['batch'] = b1 - b0
	cfg['tokens'] = (b1 - b0) * L
	d = dict(data)
	d['config'] = cfg
	t0, t1 = (b0 * L, b1 * L)
	for k in ('stream', 'attn_input', 'positions', 'cache_loc'):
		d[k] = data[k][t0:t1]
	for k in ('cache_seqlens', 'seq_lens'):
		d[k] = data[k][b0:b1]
	d['page_table'] = data['page_table'][b0:b1]
	cu = data['cu_seqlens_q']
	d['cu_seqlens_q'] = cu[b0:b1 + 1] - cu[b0]
	if d.get('scheduler_metadata') is not None:
		d['scheduler_metadata'] = None
	return (d, t0, t1)
def kernel_fn(data, state):
	cfg = data['config']
	T, L, B = (cfg['tokens'], cfg['q_len'], cfg['batch'])
	if T <= CHUNK_T or L > CHUNK_T or B < 2:
		return _kernel_impl(data, state)
	step = max(1, CHUNK_T // L)
	n = -(-B // step)
	base, extra = divmod(B, n)
	chunks, b0 = ([], 0)
	for i in range(n):
		chunks.append((b0, b0 + base + (1 if i < extra else 0), b0))
		b0 = chunks[-1][1]
	full, r = divmod(B, step)
	chunks = [(i * step, (i + 1) * step, i * step) for i in range(full)]
	w = next((x for x in CHUNK_TAILS.get(L, ()) if x >= r), r if r * L > 8 else 8 // L + 1)
	if r:
		chunks.insert(0, (B - w, B, B - r))
	assert min((b1 - b0 for b0, b1, _ in chunks)) * L > 8, (B, L, chunks)
	key = (T, L)
	outs = state.get('chunk_out', {}).get(key)
	if outs is None:
		dev = data['stream'].device
		outs = (torch.empty(T, HIDDEN, dtype=torch.bfloat16, device=dev), torch.empty(T, HIDDEN, dtype=torch.float32, device=dev), torch.empty(T, cfg['top_k'], dtype=torch.int32, device=dev))
		state.setdefault('chunk_out', {})[key] = outs
	oh, os_, oi = outs
	for b0, b1, k0 in chunks:
		d, t0, t1 = _chunk_data(data, b0, b1, L)
		h, s, i_ = _kernel_impl(d, state)
		j = (k0 - b0) * L
		oh[t0 + j:t1].copy_(h[j:])
		os_[t0 + j:t1].copy_(s[j:])
		oi[t0 + j:t1].copy_(i_[j:])
	return outs
def _kernel_impl(data, state):
	dead = []
	cfg = data['config']
	T, L = (cfg['tokens'], cfg['q_len'])
	ck = f"{('v' if L == 8 else 'd')}{cfg['batch']}{('s' if cfg['window'] else 'f')}"
	dev = data['stream'].device
	b = _buffers(state, T, dev)
	fz = state['fused_mod']
	main = torch.cuda.current_stream()
	early_pf = ''
	vsa_pf = False
	early_pf = early_pf or vsa_pf
	if early_pf:
		ev0 = torch.cuda.Event()
		ev0.record(main)

	def _early_pf():
		if not early_pf:
			return
		epf = state['epf']
		epf.wait_event(ev0)
		with torch.cuda.stream(epf):
			pass
	gate = None
	pk_done = _pk(T, cfg)
	upl_on = False
	if pk_done and (not b.get('pk_chain_warm')) and (not torch.cuda.is_current_stream_capturing()):
		b['pk_chain_warm'] = True
		_pk_off[0] = True
		try:
			_kernel_impl(data, state)
		finally:
			_pk_off[0] = False
	if pk_done:
		if not b.get('pk_rz'):
			b['rpart'][0].zero_()
			b['pk_rz'] = True
		scale_log2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * math.log2(math.e) * float(cfg['kv_scale'])
		mb_ = okc_moe__buffers(state['moe'], T, dev, b['_arena'])
		upl_on = T == 1 and T <= DENSE_MAX and okc_moe_t1u_module().u_upl() and (state['pk']['mod'].pk_upl_off() >= 0)
		okc_pk_run(state['pk'], data['attn_input'], data['stream'], state['a1'], state['b1'], state['w1p'], data, cfg, state['attn'].inv_freq, scale_log2, b['s1'], b['h'], b['rpart'][0], (state['router_bias'], b['ids'], b['w'], mb_['plan'], mb_['route_token'], mb_['route_w'], mb_['token_route'], mb_['ss']), state['moe']['w13f'][0], (b['s2'], b['out']), upl=upl_on)
	if _qkv_split(T) and (not pk_done):
		c, x = (state['dx_comp']['qkv_gate'], data['attn_input'])
		S, D, P, ps = _dx_cfg('qkv_gate', T)
		qkv, nq = (b['qkv_p'], b['ks']['qkv_gate'])
	gate16 = None
	qg_on = False
	if pk_done:
		qkv = nq = None
	elif _qkv_split(T) and QKV_SPLIT_LATE:
		state['dx_mod'].dense_x(x, _dxl(c, T), qkv, QKV_QKV, nq, okc_dense_x_cfg(S, D, P, ps, 0), c['scale'], 0, None)
		gs = state['gs']
		gs.wait_stream(main)
		with torch.cuda.stream(gs):
			S2, D2, P2, ps2 = QKV_SPLIT_GCFG
			state['dx_mod'].dense_x(x, _dxl(c, T)[QKV_QKV // 128:], b['gate_p'], QKV - QKV_QKV, b['ks']['gate'], okc_dense_x_cfg(S2, D2, P2, ps2, 1), c['scale'], 0, None)
			if 'gate16' not in b:
				b['gate16'] = _empty(b, T, QKV - QKV_QKV, dtype=torch.bfloat16, dev=dev)
			gate16 = b['gate16']
			state['dx_mod'].dx_colsum(b['gate_p'], b['ks']['gate'], gate16, 0, 1, state['gate_sig'])
		gate = {'inf': True}
	elif _qkv_split(T) and QKV_SPLIT_FORK:
		gs = state['gs']
		gs.wait_stream(main)
		with torch.cuda.stream(gs):
			S2, D2, P2, ps2 = QKV_SPLIT_GCFG
			state['dx_mod'].dense_x(x, _dxl(c, T)[QKV_QKV // 128:], b['gate_p'], QKV - QKV_QKV, b['ks']['gate'], okc_dense_x_cfg(S2, D2, P2, ps2, 1), c['scale'], 0, None)
		state['dx_mod'].dense_x(x, _dxl(c, T), qkv, QKV_QKV, nq, okc_dense_x_cfg(S, D, P, ps, 0), c['scale'], 0, None)
		gate = {'stream': gs, 'fill': lambda q16: state['dx_mod'].dx_colsum(b['gate_p'], b['ks']['gate'], q16, QKV_QKV, 0, None)}
	elif _qkv_split(T):
		state['dx_mod'].dense_x2(x, _dxl(c, T), qkv, QKV_QKV, nq, okc_dense_x_cfg(S, D, P, ps, 0), c['scale'], _dxl(c, T)[QKV_QKV // 128:], b['gate_p'], QKV - QKV_QKV, b['ks']['gate'], state['qkv_sig'])
		gs = state['gs']
		gs.wait_stream(main)
		gate = {'stream': gs, 'fill': lambda q16: state['dx_mod'].dx_colsum(b['gate_p'], b['ks']['gate'], q16, QKV_QKV, 0, None)}
		gate.update(sig=state['qkv_sig'], target=QKV_QKV // 128 * nq)
	elif T == 128 and L == 8 and cfg['window'] and (cfg['page_size'] == 1) and ('qxr_role' in state) and (okc_vsa_cluster_for(cfg['batch'], True) == 6641):
		if 'qxr_p' not in b:
			b['qxr_p'] = _empty(b, 4, T, QKV, dtype=torch.float32, dev=dev)
		qkv, nq = (b['qxr_p'], 4)
		okc_qxr_module(QXR_FLAGS).qxr(data['attn_input'], state['dense']['qkv_gate'], qkv, state['qxr_role'], state['qxr_ctl'], QXR_GD, QXR_GF)
		qg_on = True
	elif (T == QKV_BMM_S and cfg['window'] or (T == QKV_BMM_F and (not cfg['window']))) and QKV_BMM:
		qkv, nq = _qkv_bmm(data['attn_input'], state, QKV_BMM)
	else:
		qkv, nq = _proj(data['attn_input'], 'qkv_gate', state, b, QKV)
		if ck in COL_DXC:
			okc_capk_module().carve_last(100)
	_early_pf()
	pf_pool = 0
	mo1 = T == 1 and gate is None and (not pk_done) and False
	v1a = cfg['batch'] == 1 and L == 8 and cfg['window'] and (cfg['page_size'] == 1) and (gate is None) and (not pk_done) and (qkv is not None) and (qkv.dtype == torch.float32) and (nq > 0)
	fa1 = cfg['batch'] == 1 and L in (1, 8) and (not cfg['window']) and (cfg['page_size'] == 1) and (gate is None) and (not pk_done) and (not mo1) and (qkv is not None) and (qkv.dtype == torch.float32) and (0 < nq <= 16) and okc_fa1_fits(data['page_table'].shape[1], L)
	if pk_done:
		o = qkv = None
	elif fa1:
		if ('fa1', L) not in b:
			b['fa1', L] = okc_fa1_buffers(L, dev)
		o, fpart, fcnt = b['fa1', L]
		if okc_fa1_fold(L) and 'o_bf16' not in b:
			b['o_bf16'] = _empty(b, T, HIDDEN, dtype=torch.bfloat16, dev=dev)
		sl2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * math.log2(math.e) * float(cfg['kv_scale'])
		okc_fa1_module().fa1(qkv, nq, data['cache_loc'], data['k_scale'], data['v_scale'], data['k_cache'].view(torch.uint8), data['v_cache'].view(torch.uint8), data['page_table'], data['seq_lens'], sl2, o, fpart, fcnt, state['o_pre_w'], b['o_bf16'] if okc_fa1_fold(L) else None)
	elif v1a:
		if 'v1a_z' not in b:
			b['v1a_z'] = _empty(b, T, 1024 + 8, dtype=torch.bfloat16, dev=dev)
		zfull = b['v1a_z']
		o = zfull[:, :1024]
		sl2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * math.log2(math.e) * float(cfg['kv_scale'])
		okc_v1a1_module().v1a(qkv, nq, data['positions'], data['cache_loc'], state['attn'].inv_freq, data['k_scale'], data['v_scale'], data['k_cache'].view(torch.uint8), data['v_cache'].view(torch.uint8), data['page_table'], data['seq_lens'], cfg['window'], bool(cfg['rope_theta']), sl2, zfull, state['o_pre_w'])
	else:
		o_pf = False
		wopf = None
		m_qkv = okc_capk_module().mark() if ck in COL_QP else 0
		o = state['attn'](qkv, data, cfg, nq, gate=gate, after_prep=wopf, partials=mo1, qg=state['qxr_ctl'] if qg_on else None)
		if m_qkv:
			okc_capk_module().retype_from(m_qkv, 2)
	if qkv is not None and qkv is b.get('qkv_p'):
		dead.append(qkv)
	_dbg('o projection')
	h_written = False
	s1r = False
	tt = False
	assert gate16 is None or True, 'the late gate needs plain o_pre'
	if pk_done:
		h_written = True
	else:
		if fa1 and okc_fa1_fold(L):
			a, na = (b['o_bf16'], 1)
		elif T <= 8 or (T <= O_PRE_MAX and (cfg['window'] or O_PRE_FULL)):
			if 'o_bf16' not in b:
				b['o_bf16'] = _empty(b, T, HIDDEN, dtype=torch.bfloat16, dev=dev)
			a, na = (b['o_bf16'], 1)
			if OPRE_WG[0] <= T <= OPRE_WG[1] and T > 8 and (gate16 is None):
				if cfg['window'] and T == 32:
					state['o_pre_mod'].o_pre_wg_pre2(o, state['o_pre_wsw'], a)
				else:
					state['o_pre_mod'].o_pre_wg(o, state['o_pre_wsw'], a)
			else:
				state['o_pre_mod'].o_pre(o, state['o_pre_w'], a, gate16, state['gate_sig'] if gate16 is not None else None, V1A_OPRE_PACE if v1a else FA1_OPRE_PACE if fa1 else 8)
		elif T in (128, 256):
			if 'o_wo' not in b:
				b['o_wo'] = _empty(b, T, HIDDEN, dtype=torch.bfloat16, dev=dev)
			a, na = (b['o_wo'], 1)
			if T == 256:
				state['wo_gx_mod'].gx(o, state['dense']['o'], a, a[:0])
			else:
				state['wo_mod'].wo(o, state['o_pre_wsw'], a)
		else:
			assert gate16 is None, 'the late gate needs the o projection on o_pre'
			a, na = _proj(o, 'o', state, b, HIDDEN)
		s1r = a is not None and a is b.get('o_wo') and (na == 1) and (T == 128) and (AB_PW >= 1)
		if s1r:
			if 'ra' not in b:
				b['ra'] = _empty(b, T, dtype=torch.float32, dev=dev)
			fz.set_ab_pw(AB_PW)
			fz.attn_boundary_r(a, data['stream'], state['a1'], state['b1'], state['w1p'], b['ra'], b['h'])
		elif a is not None:
			fz.set_ab_pw(AB_PW)
			fz.set_ab_p2(AB_P2)
			fz.attn_boundary(a, na, data['stream'], state['a1'], state['b1'], state['w1p'], b['s1'], b['h'], b['h32'] if T <= 8 else None)
			if a is b.get('o_bf16') or a is b.get('o_p'):
				dead.append(a)
		h_written = True
	_dbg('router')
	side = state['side']
	rmod = state['router_mod']
	mult, eps = (0.1767766952966369, 1e-15)
	mb = okc_moe__buffers(state['moe'], T, dev, b['_arena'])
	x_prefilled = pxv = False
	w4e = False
	rf8 = False
	tok8 = False
	pxb = False
	dchain = False
	tn = MOE_TN_MAX >= T > 1
	fused = T >= MOE_FUSED_MIN_T and (not tn)
	pss = fused and PSS_LO <= T <= PSS_HI <= ROUTER_DENSE_MAX and True

	def route_plan(part, nparts, pstride, tstride):
		if T <= ROUTE_PLAN_MAX or T >= ROUTE_PLAN_BIG:
			fn = state['moe']['mod'].route_plan_fused if fused else state['moe']['mod'].route_plan
			fn(part, nparts, state['router_bias'], mult, eps, b['ids'], b['w'], data['local_start'], mb['plan'], mb['route_token'], mb['route_w'], mb['token_route'], mb['ss'], pstride, tstride)
			return
		rmod.routing(part, nparts, state['router_bias'], mult, eps, b['ids'], b['w'], pstride, tstride)
		plan_fn = state['moe']['mod'].moe_plan_fused if fused else state['moe']['mod'].moe_plan
		if fused:
			state['moe']['mod'].moe_rdye(int(RDYE))
			state['moe']['mod'].moe_pxv(int(PXV))
			state['moe']['mod'].moe_rdyp(1)
		plan_fn(b['ids'], b['w'], data['local_start'], mb['plan'], mb['route_token'], mb['route_w'], mb['token_route'], mb['ss'])
	if T > ROUTER_DENSE_MAX and _dw('pooler', T):
		pr, npr = _proj(b['h'], 'pooler', state, b, D_EXPERT + 512)
		side.wait_stream(main)
		with torch.cuda.stream(side):
			route_plan(pr[0, :, D_EXPERT:], npr, T * (D_EXPERT + 512), D_EXPERT + 512 | 256 << 32)
		fz.pre_expert(pr, npr, state['w2p'], b['x'], D_EXPERT + 512)
	elif T > ROUTER_DENSE_MAX and _vg('pooler', T) and fused:
		gate = None
		geom = [int(v) for v in state['moe']['mod'].plan_geom(T)]
		if 'rc_rank' not in b:
			b['rc_rank'] = _empty(b, T, 8, dtype=torch.int32, dev=dev)
		w5 = 0 < WG4_T <= T
		red = w5 and VG_RED
		pr, pr32, npr, npr32 = _vg_proj(b['h'], state['router_pool_rows'], 'pooler', state, b, D_EXPERT, (state['router_bias'], mult, eps, b['ids'], b['w']), ep=(data['local_start'], mb['plan'], b['rc_rank'], geom, 4 if 0 < RC8_EARLY <= T else 1), red=red, balanced=bool(cfg['window']))
		args = (pr, npr, D_EXPERT, state['w2p'], b['ids'], b['w'], b['rc_rank'], data['local_start'], state['rc_fill'], mb['route_token'], mb['route_w'], mb['token_route'], int(0 < RC8_EARLY <= T))
		if w5:
			okc_moe_w5_module(_w5_flags(T)).w5_insc(*args, int(red))
		else:
			state['moe']['mod'].moe_insc(*args)
		x_prefilled = True
	elif T > ROUTER_DENSE_MAX:
		if 0 < ROUTER_FIRST <= T:
			sp = CB_SPLIT['pool_router']
			kc = HIDDEN // sp
			prt = state['pool_router_t']
			hv = b['h'].as_strided((sp, T, kc), (kc, HIDDEN, 1))
			side.wait_stream(main)
			with torch.cuda.stream(side):
				rr = torch.bmm(hv, prt.as_strided((sp, kc, 512), (kc * (D_EXPERT + 512), D_EXPERT + 512, 1), D_EXPERT), out_dtype=torch.float32)
				route_plan(rr, sp, T * 512, 512 | 256 << 32)
			pr = torch.bmm(hv, prt.as_strided((sp, kc, D_EXPERT), (kc * (D_EXPERT + 512), D_EXPERT + 512, 1)), out_dtype=torch.float32)
			fz.pre_expert(pr, sp, state['w2p'], b['x'], D_EXPERT)
		else:
			sp = CB_SPLIT['pool_router']
			kc = HIDDEN // sp
			prt = state['pool_router_t']
			pr = torch.bmm(b['h'].as_strided((sp, T, kc), (kc, HIDDEN, 1)), prt.as_strided((sp, kc, D_EXPERT + 512), (kc * (D_EXPERT + 512), D_EXPERT + 512, 1)), out_dtype=torch.float32)
			side.wait_stream(main)
			with torch.cuda.stream(side):
				route_plan(pr[0, :, D_EXPERT:], sp, T * (D_EXPERT + 512), D_EXPERT + 512 | 256 << 32)
			fz.pre_expert(pr, sp, state['w2p'], b['x'], D_EXPERT + 512)
	else:
		r_main = 0
		if r_main:
			rmod.router_fp32(b['h32'], state['router'], b['rpart'], 1)
		r_serial = False
		if r_serial:
			state['dense_mod'].dense(b['h'], state['router_tiles'], b['rpart'], 512, b['ks']['router'], 256, True)
		dchain = False
		rf8 = _rf8(T) and (not (r_main or pss or pk_done)) and _dx('pooler', T) and ('pooler@x' not in b['ks'])
		tok8 = rf8 and fused and (T == 8) and bool(state['moe']['mod'].moe_tok8())
		pxb = rf8 and T == 1 and (not cfg['window']) and PXR
		pool_first = False
		prsk = _pr_sk(T) and (not (r_serial or dchain))
		if prsk:
			if 'rlog' not in b:
				b['rlog'] = _empty(b, T, 256, dtype=torch.float32, dev=dev).zero_()
			ev = torch.cuda.Event()
			ev.record(main)
			Lr, scr = state['dx_router']
			c = state['dx_comp']['pooler']
			S, D, P, G, ps, GA = PR_SK_CFG
			p, npool = (b['pool_p'], b['ks']['pooler'])
			state['dx_mod'].dense_xpr(b['h'], c['L'], p, D_EXPERT, okc_dense_x_cfg(S, D, P, ps, 2, nbig=npool, skgrid=G), c['scale'], Lr, b['rlog'], 256, scr, state['pr_rdy'], GA)
			side.wait_event(ev)
			with torch.cuda.stream(side):
				rmod.routing_rdy(b['rlog'], -1, state['router_bias'], mult, eps, b['ids'], b['w'], 0, 0, state['pr_rdy'], G)
				plan_fn = state['moe']['mod'].moe_plan_fused if fused else state['moe']['mod'].moe_plan
				if fused:
					state['moe']['mod'].moe_rdye(int(RDYE))
				plan_fn(b['ids'], b['w'], data['local_start'], mb['plan'], mb['route_token'], mb['route_w'], mb['token_route'], mb['ss'])
		elif rf8:
			ev = torch.cuda.Event()
			ev.record(main)
			c, npool, p = (state['dx_comp']['pooler'], b['ks']['pooler'], b['pool_p'])
			S, D, P, ps = _dx_cfg('pooler', T)
			router_rf = state['router_rf8'] if T == 8 else state['router_rf']
			if tok8 and PXR:
				rf_mod = state['v1_rf_mod'] if L == 8 and state['dx_mod'].rf_native_layout() == 8 else state['dx_mod']
				rf_mod.dense_xrf_x(b['h'], c['L'], p, D_EXPERT, npool, okc_dense_x_cfg(S, D, P, ps, 2), c['scale'], b['h32'], router_rf, b['rf_part'], b['rf_ep'], mb['X'], state['w2p'], b['rfx_ss'], b['rfx_tick'], 8 // int(state['moe']['mod'].plan_geom(T)[3]))
			elif pxb:
				state['dx_mod'].dense_xrf_p(b['h'], c['L'], p, D_EXPERT, npool, okc_dense_x_cfg(S, D, P, ps, 2), c['scale'], b['h32'], router_rf, b['rf_part'], b['rf_ep'], b['rfp_p'], state['w2p'], b['rfx_tick'])
			else:
				state['dx_mod'].dense_xrf(b['h'], c['L'], p, D_EXPERT, npool, okc_dense_x_cfg(S, D, P, ps, 2), c['scale'], b['h32'], router_rf, b['rf_part'], b['rf_ep'])
			side.wait_event(ev)
		elif pool_first:
			ev = torch.cuda.Event()
			ev.record(main)
			p, npool = _proj(b['h'], 'pooler', state, b, D_EXPERT)
			side.wait_event(ev)
		else:
			side.wait_stream(main)
		dc_ceil = 0
		with torch.cuda.stream(side):
			if pk_done:
				pass
			elif prsk:
				pass
			elif rf8:
				geom = state['moe']['mod'].plan_geom(T) if tok8 and L == 8 else None
				if tok8 and L == 8 and (not geom[6]):
					state['v1_route_mod'].run(b['rf_part'], b['rf_ep'], state['router_bias'], mult, eps, b['ids'], b['w'], data['local_start'], mb['plan'], mb['route_token'], mb['route_w'], mb['token_route'], mb['ss'], geom, RF8_PDL)
				else:
					state['moe']['mod'].route_plan_tag(b['rf_part'], b['rf_ep'], int(fused), state['router_bias'], mult, eps, b['ids'], b['w'], data['local_start'], mb['plan'], mb['route_token'], mb['route_w'], mb['token_route'], mb['ss'], RF8_PDL, RF8_RPT, int(tok8))
			elif T <= 8:
				if not r_main:
					rmod.router_fp32(b['h32'], state['router'], b['rpart'], ROUTER_BULK)
				red = False
				route_plan(b['rpart'], -1 if red else okc_router_KSPLIT, 0, 0)
			elif r_serial:
				route_plan(b['rpart'], 2 * b['ks']['router'], 0, 0)
			elif _router_sk(T):
				if 'rlog' not in b:
					b['rlog'] = _empty(b, T, 256, dtype=torch.float32, dev=dev).zero_()
				Lr, scr = state['dx_router']
				S, D, P, G = ROUTER_SK_CFG
				state['dx_mod'].dense_x(b['h'], Lr, b['rlog'], 512, 0, okc_dense_x_cfg(S, D, P, 0, 1, nbig=0, skgrid=G), 1.0, 256, scr)
				route_plan(b['rlog'], -1, 0, 0)
			elif _dx('router', T) and ('dx_router_wg' if T > 16 else 'dx_router') in state:
				Lr, scr = state['dx_router_wg' if T > 16 else 'dx_router']
				ksr = b['ks']['router_dx']
				S, D, P, ps = _dx_cfg('router', T)
				state['dx_mod'].dense_x(b['h'], Lr, b['rpart'], 512, ksr, okc_dense_x_cfg(S, D, P, ps, 1), 1.0, 256, scr)
				route_plan(b['rpart'], 2 * ksr, 0, 0)
			else:
				ksr = b['ks']['router']
				state['dense_mod'].dense(b['h'], state['router_tiles'], b['rpart'], 512, ksr, 256, True)
				route_plan(b['rpart'], 2 * ksr, 0, 0)
		if pk_done:
			p = None
		elif not (pool_first or prsk or rf8):
			p, npool = _proj(b['h'], 'pooler', state, b, D_EXPERT)
			if ck in COL_DXC:
				okc_capk_module().carve_last(100)
		if pk_done:
			pass
		elif pxb:
			pass
		elif tok8:
			x_prefilled = True
		elif fused and state['moe']['mod'].moe_pxv_armed():
			fz.pre_expert_scp(p, npool, state['w2p'], D_EXPERT, mb['plan'][okc_moe_TRTAG:], mb['X'], 8 // int(state['moe']['mod'].plan_geom(T)[3]), T)
			if ck in COL_PXS:
				okc_capk_module().pad_last(COL_PXS[ck])
			x_prefilled = pxv = True
		else:
			fz.pre_expert(p, npool, state['w2p'], b['x'], D_EXPERT)
		if p is not None and p is b.get('pool_p') and (not x_prefilled or pxv):
			dead.append(p)
		if not dchain and (not pk_done):
			dead.append(b['rpart'])
		if h_written and (not dchain):
			dead.append(b['h'])
			if T <= 8 and (not pk_done):
				dead.append(b['h32'])
	if not (T > ROUTER_DENSE_MAX and _vg('pooler', T) and fused):
		main.wait_stream(side)
	_dbg('moe')
	if not torch.cuda.is_current_stream_capturing():
		for t in (b['ids'], b['w']):
			t.record_stream(main)
	st = state['moe']
	y = torch.empty(T, D_EXPERT, dtype=torch.bfloat16, device=dev)
	tail_fused = False
	res_rt = T == 1 and T <= DENSE_MAX
	rtb = res_rt and EDG_FB
	utl = res_rt and MOE_T1
	pjb = False
	if T == 1 and res_rt:
		pacc = (state['pk']['p'], state['pk']['w2p']) if pk_done else (b['rfp_p'], state['w2p']) if pxb else (y[:0].float(), y[:0].float())
		upl = state['pk']['ll'][state['pk']['mod'].pk_upl_off():][:32] if pk_done and upl_on else y[:0].view(torch.int64)
		if utl:
			okc_moe_t1u_module().moe_run_t1u_tail(b['x'], st['w13u'], st['g13'], st['w2u'], st['g2'], mb['plan'], mb['yz'], st['u_inter'], st['u_ctl'], *pacc, upl, st['u_tail_w'], st['post_w'], mb['route_w'], b['s1'], state['a2'], state['b2'], state['w3p'], state['w4p'], b['s2'], b['out'], st['u_tbuf'])
		else:
			okc_moe_t1u_module().moe_run_t1u(b['x'], st['w13u'], st['g13'], st['w2u'], st['g2'], mb['plan'], mb['yz'], st['u_inter'], st['u_ctl'], *pacc, upl)
	elif fused and 0 < WG4_T <= T and x_prefilled:
		w5f = _w5_flags(T)
		if 'w5_l2f' in state and w5f not in state['w5_l2f'] and (not torch.cuda.is_current_stream_capturing()):
			okc_moe_w5_set_l2f(_w5_l2f_w(state, w5f), w5f)
			state['w5_l2f'].add(w5f)
		okc_moe_w5_run(st, mb, y, flags=w5f)
	elif fused:
		w = state['dense']['unpooler']
		pf = UNPOOL_PF if T > ROUTER_DENSE_MAX and (not _dt('unpooler', T)) and (not _dw('unpooler', T)) else 0
		st['mod'].moe_set_tail_prefetch(w, min(pf, w.numel() * 2))
		st['mod'].moe_x_prefilled(int(x_prefilled))
		st['mod'].moe_w4_early(int(w4e))
		st['mod'].moe_e1(2 if tok8 else int(rf8))
		if tok8 and PXR:
			assert st['mod'].moe_set_rt(b['rfx_ss']) == 1, 'OKC_PXR: moe_v30 built without FU_RT'
		st['mod'].moe_set_discard(dead)
		st['mod'].moe_run_fused(b['x'], st['w13f'], st['g13'], st['w2f'], st['g2'], st['post_w'], mb['plan'], mb['route_token'], mb['route_w'], mb['token_route'], mb['ss'], mb['X'], mb['inter_k'], mb['y'], y, mb['kcnt'])
	else:
		raise AssertionError('no MoE path for these settings')
	_dbg('unpooler')
	if T <= DENSE_MAX:
		if 'unpool_res' not in b:
			b['unpool_res'] = _empty(b, U_PRE_KP, T, UNPOOL_SLICE, dtype=torch.float32, dev=dev)
		f, nf = (b['unpool_res'], U_PRE_KP)
		if utl:
			pass
		else:
			state['o_pre_mod'].res_proj(y, state['u_pre_w'], f, UNPOOL_SLICE, U_PRE_KP, U_PRE_RG)
		ncols = UNPOOL_SLICE
	else:
		if T == 128:
			if 'u_out' not in b:
				b['u_out'] = _empty(b, T, HIDDEN, dtype=torch.bfloat16, dev=dev)
			f, nf = (b['u_out'], 1)
			state['up_mod'].up(y, state['up_w'], f)
		elif _gx(T):
			if 'gx_out' not in b:
				b['gx_out'] = _empty(b, T, HIDDEN, dtype=torch.bfloat16, dev=dev)
			f, nf = (b['gx_out'], 1)
			okc_gx_module('-DGX_S1PF=1').gx(y, state['dense']['unpooler'], f, b['s1'])
		else:
			f, nf = _proj(y, 'unpooler', state, b, HIDDEN)
		ncols = HIDDEN
	if res_rt:
		pass
	elif s1r:
		assert nf == 1 and ncols == HIDDEN and (f.dtype == torch.bfloat16), (nf, ncols, f.dtype)
		fz.ffn_boundary_r(f, data['stream'], b['o_wo'], b['ra'], state['a1'], state['b1'], state['a2'], state['b2'], state['w3p'], state['w4p'], b['s2'], b['out'])
	else:
		fz.ffn_boundary(f, nf, ncols, b['s1'], state['a2'], state['b2'], state['w3p'], state['w4p'], b['s2'], b['out'])
	if gate16 is not None:
		main.wait_stream(state['gs'])
	if early_pf or False:
		main.wait_stream(state['epf'])
	return (b['out'], b['s2'], b['ids'])
