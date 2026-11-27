"""Muse Spark decoder layer, TP8/EP8, one GPU.

v2:
  * Dense projections up to 8 tokens: tensor-core skinny GEMVs over weights repacked into
    mma.m16n8k16 fragment order (one coalesced 16-byte load per lane per fragment), split-K
    partial sums reduced with fp32 atomics into accumulators that the consuming kernel reads
    and zeroes (no reduction tail). Above 8 tokens: cuBLAS with fp32 output.
  * The router runs inside the pooler GEMV as 512 extra BF16 rows (hi and lo halves of its
    FP32 weights, FP32 accumulation); the pooler and router share one weight stream.
  * The o projection stages its input through the per-head output norm x sigmoid(gate).
  * All custom kernels launch with programmatic dependent launch: each GEMV prefetches its
    weight slice into L2 and its first fragments into registers before waiting on the
    previous kernel.
  * qk_prep (QK-norm, RoPE, FP8 cache store, FP8 queries), attention boundary, routing +
    pre-expert norm, post-expert norm + weighted sum, FFN boundary: one kernel each.
Attention, routing, norms and the routed experts are this file's own kernels; dense projections at 128 and
256 tokens use cuBLASLt with pinned algorithms (custom pk_gemm for qkv up to 128 tokens).
"""

from typing import TypedDict
import torch
from torch.utils.cpp_extension import load_inline

# Interface types: weight tensors, layer config and per-call inputs.
class Weights(TypedDict):
	qkv_gate: torch.Tensor
	o: torch.Tensor
	attn_residual_gate: torch.Tensor
	pre_ffn_norm: torch.Tensor
	router: torch.Tensor
	router_bias: torch.Tensor
	pooler: torch.Tensor
	pre_expert_norm: torch.Tensor
	w13: torch.Tensor
	w13_sf: torch.Tensor
	w13_gs: torch.Tensor
	w2: torch.Tensor
	w2_sf: torch.Tensor
	w2_gs: torch.Tensor
	post_expert_norm: torch.Tensor
	unpooler: torch.Tensor
	post_ffn_norm: torch.Tensor
	ffn_residual_gate: torch.Tensor
	next_pre_attn_norm: torch.Tensor

class Config(TypedDict):
	batch: int
	q_len: int
	tokens: int
	hidden: int
	num_q_heads: int
	num_kv_heads: int
	head_dim: int
	page_size: int
	window: int
	rope_theta: float
	qk_scale_factor: float
	sm_scale: float
	kv_scale: float
	n_experts: int
	top_k: int
	local_experts: int

class Inputs(TypedDict):
	stream: torch.Tensor
	attn_input: torch.Tensor
	k_cache: torch.Tensor
	v_cache: torch.Tensor
	positions: torch.Tensor
	cache_loc: torch.Tensor
	cache_seqlens: torch.Tensor
	cu_seqlens_q: torch.Tensor
	scheduler_metadata: torch.Tensor | None
	k_scale: torch.Tensor
	v_scale: torch.Tensor
	page_table: torch.Tensor
	seq_lens: torch.Tensor
	local_start: torch.Tensor
	config: Config

HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
QKV = 2304
Q_SIZE = 1024
UNPOOL_SLICE = 1024
SMALL_T = 8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_THETA = 500_000.0
ROUTER_MULTIPLIER = 0.1767766952966369
RESIDUAL_TEMPERATURE = 0.3
PR_ROWS = D_EXPERT + 2 * N_EXPERTS

# Dense projection GEMV layout per projection: rows per group, K splits, unroll count.
GEMV_CFG = {
	"qkv": (64, 16, 16),
	"o": (128, 4, 16),
	"pool": (64, 32, 8),
	"rt": (64, 16, 8),
	"unpool": (128, 32, 8),
}

# Fragments of CUDA_SRC and T256_CUDA, split where the two sources differ.
_CS0 = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#define DEV __device__ __forceinline__
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

DEV void prefetch_l2(const void* p, uint32_t bytes) {
	asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}

DEV uint4 ldg_nc(const uint4* p) {
	uint4 r;
	asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
		: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
		: "l"(p));
	return r;
}

DEV void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
	asm volatile(
		"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
		"{%0,%1,%2,%3};"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
		: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

DEV float warp_sum(float v) {
#pragma unroll
	for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
	return v;
}

template <int NW>
DEV float block_sum(float v, float* red) {
	v = warp_sum(v);
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	if (l == 0) red[w] = v;
	__syncthreads();
	float s = 0.f;
#pragma unroll
	for (int i = 0; i < NW; ++i) s += red[i];
	__syncthreads();
	return s;
}

DEV float sigmoidf_(float x) { return 1.f / (1.f + expf(-x)); }
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
"""

_CS1 = r"""
DEV void cluster_sync() {
	asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

DEV float dsmem_ld(const float* p, uint32_t rank) {
	uint32_t local = smem_u32(p), remote;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(rank));
	float v;
	asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(remote) : "memory");
	return v;
}

template <int NW, int C>
DEV float cluster_sum(float v, float* part, float* cell, float* bcast) {
	v = warp_sum(v);
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	if (l == 0) part[w] = v;
	__syncthreads();
	if (threadIdx.x == 0) {
		float s = 0.f;
#pragma unroll
		for (int i = 0; i < NW; ++i) s += part[i];
		*cell = s;
	}
	cluster_sync();
	if (w == 0) {
		float x = l < C ? dsmem_ld(cell, l) : 0.f;
		x = warp_sum(x);
		if (l == 0) *bcast = x;
	}
	__syncthreads();
	return *bcast;
}
"""

_CS2 = r"""
template <int NW, int C>
DEV float4 cluster_sum4(float4 v, float (*part)[NW], float* cells, float4* bcast) {
	v.x = warp_sum(v.x); v.y = warp_sum(v.y); v.z = warp_sum(v.z); v.w = warp_sum(v.w);
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	if (l == 0) { part[0][w] = v.x; part[1][w] = v.y; part[2][w] = v.z; part[3][w] = v.w; }
	__syncthreads();
	if (threadIdx.x < 4) {
		float s = 0.f;
#pragma unroll
		for (int i = 0; i < NW; ++i) s += part[threadIdx.x][i];
		cells[threadIdx.x] = s;
	}
	cluster_sync();
	if (w == 0) {
		const int q = l & 3, r = l >> 2;
		float x = r < C ? dsmem_ld(&cells[q], r) : 0.f;
#pragma unroll
		for (int o = 4; o < 32; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
		const float x0 = __shfl_sync(0xffffffffu, x, 0), x1 = __shfl_sync(0xffffffffu, x, 1);
		const float x2 = __shfl_sync(0xffffffffu, x, 2), x3 = __shfl_sync(0xffffffffu, x, 3);
		if (l == 0) *bcast = make_float4(x0, x1, x2, x3);
	}
	__syncthreads();
	return *bcast;
}

DEV void pcl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void pcl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

DEV uint32_t pcl_mapa(uint32_t a, uint32_t rank) {
	uint32_t r;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
	return r;
}

DEV void pcl_bar_init(uint64_t* b, uint32_t bytes) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(b)) : "memory");
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}

DEV void pcl_st_async4(uint32_t a, float4 v, uint32_t bar) {
	asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
		:: "r"(a), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)),
		"r"(__float_as_uint(v.w)), "r"(bar) : "memory");
}

DEV void pcl_bar_wait(uint64_t* b, uint32_t parity) {
	const uint32_t a = smem_u32(b);
	uint32_t ok = 0;
	do {
		asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }"
			: "=r"(ok) : "r"(a), "r"(parity) : "memory");
	} while (!ok);
}

DEV float rsq_n(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

template <int NW>
DEV float4 cluster_sum4_push(float4 v, float (*part)[NW], float4* rcv, uint64_t* bar) {
	v.x = warp_sum(v.x); v.y = warp_sum(v.y); v.z = warp_sum(v.z); v.w = warp_sum(v.w);
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	if (l == 0) { part[0][w] = v.x; part[1][w] = v.y; part[2][w] = v.z; part[3][w] = v.w; }
	__syncthreads();
	if (w == 0) {
		float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
		for (int i = 0; i < NW; ++i) { s0 += part[0][i]; s1 += part[1][i]; s2 += part[2][i]; s3 += part[3][i]; }
		pcl_wait();
		if (l < 8) {
			const uint32_t me = cluster_rank();
			pcl_st_async4(pcl_mapa(smem_u32(&rcv[me]), l), make_float4(s0, s1, s2, s3), pcl_mapa(smem_u32(bar), l));
		}
	}
	pcl_bar_wait(bar, 0);
	float4 c[8];
#pragma unroll
	for (int r = 0; r < 8; ++r) c[r] = rcv[r];
	float4 S;
	S.x = ((c[0].x + c[1].x) + (c[2].x + c[3].x)) + ((c[4].x + c[5].x) + (c[6].x + c[7].x));
	S.y = ((c[0].y + c[1].y) + (c[2].y + c[3].y)) + ((c[4].y + c[5].y) + (c[6].y + c[7].y));
	S.z = ((c[0].z + c[1].z) + (c[2].z + c[3].z)) + ((c[4].z + c[5].z) + (c[6].z + c[7].z));
	S.w = ((c[0].w + c[1].w) + (c[2].w + c[3].w)) + ((c[4].w + c[5].w) + (c[6].w + c[7].w));
	return S;
}

template <int NW>
DEV float4 cluster_sumy_push(float4 v, float (*part)[NW], float4* rcv, uint64_t* bar) {
	v.x = warp_sum(v.x); v.y = warp_sum(v.y); v.z = warp_sum(v.z); v.w = warp_sum(v.w);
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	if (l == 0) { part[0][w] = v.x; part[1][w] = v.y; part[2][w] = v.z; part[3][w] = v.w; }
	__syncthreads();
	if (w == 0) {
		float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
		for (int i = 0; i < NW; ++i) { s0 += part[0][i]; s1 += part[1][i]; s2 += part[2][i]; s3 += part[3][i]; }
		pcl_wait();
		if (l < 8) {
			const uint32_t me = cluster_rank();
			pcl_st_async4(pcl_mapa(smem_u32(&rcv[me]), l), make_float4(s0, s1, s2, s3), pcl_mapa(smem_u32(bar), l));
		}
	}
	pcl_bar_wait(bar, 0);
	const float4 c0 = rcv[0];
	float y[8];
#pragma unroll
	for (int r = 1; r < 8; ++r) y[r] = rcv[r].y;
	float4 S = c0;
	S.y = ((c0.y + y[1]) + (y[2] + y[3])) + ((y[4] + y[5]) + (y[6] + y[7]));
	return S;
"""

_CS3 = r"""
}

template <typename Kern, typename... Args>
static void launch_pdl_cluster(Kern kern, dim3 grid, dim3 block, int cluster, Args... args) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = grid;
	cfg.blockDim = block;
	cfg.dynamicSmemBytes = 0;
	cfg.stream = at::cuda::getCurrentCUDAStream().stream();
	cudaLaunchAttribute attr[2];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	attr[1].id = cudaLaunchAttributeClusterDimension;
	attr[1].val.clusterDim.x = cluster;
	attr[1].val.clusterDim.y = 1;
	attr[1].val.clusterDim.z = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 2;
	const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);
"""

_CS4 = r"""
	TORCH_CHECK(e == cudaSuccess, "cluster launch: ", cudaGetErrorString(e));
"""

_CS5 = r"""
}

template <typename Kern, typename... Args>
static void launch_pdl(Kern kern, dim3 grid, dim3 block, size_t smem, Args... args) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = grid;
	cfg.blockDim = block;
	cfg.dynamicSmemBytes = smem;
	cfg.stream = at::cuda::getCurrentCUDAStream().stream();
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 1;
	const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);
"""

_CS6 = r"""
	TORCH_CHECK(e == cudaSuccess, "pdl launch: ", cudaGetErrorString(e));
}

struct GemvArgs {
	const uint4* w;
	const __nv_bfloat16* x;
	const __nv_bfloat16* gate;
	float* acc;
	float* zero_ptr;
	const float* Y;
	const float* ssq;
	const int* pos;
	const float* tw;
	int T, N, K, RG, KS, prefetch, zero_n;
	const long long* pf_tab;
	int pf_n;
};

// Dense projection for small T: tensor-core GEMV over repacked BF16 weights, one K slice per CTA, split-K sums in fp32 atomics.
template <int U, int MODE>
__global__ void __launch_bounds__(256) gemv_kernel(const GemvArgs a) {
	extern __shared__ __align__(16) unsigned char smem[];
	__shared__ float red[8 * 4 * 32];
	pdl_trigger();
	const int S = a.K >> 4, KSTEPS = S / a.KS;
	const int b = blockIdx.x, ks = b % a.KS, rg = b / a.KS;
	const int RT = a.RG >> 4;
	const int klen = KSTEPS * 16, kbase = ks * klen, ldx = klen + 8;
	const uint4* wslice = a.w + (int64_t)b * RT * KSTEPS * 32;
	if (threadIdx.x == 0 && a.prefetch) prefetch_l2(wslice, (uint32_t)RT * KSTEPS * 512);
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const int WK = 8 / RT;
	const int rt = warp / WK, wk = warp % WK;
	const int steps = KSTEPS / WK;
	const uint4* wp = wslice + ((int64_t)rt * KSTEPS + wk * steps) * 32 + lane;
	uint4 a0[U];
#pragma unroll
	for (int u = 0; u < U; ++u) a0[u] = u < steps ? ldg_nc(wp + u * 32) : make_uint4(0, 0, 0, 0);
	if (a.pf_n && threadIdx.x == 0) {
		unsigned long long pol;
		asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
		for (int i = blockIdx.x; i < a.pf_n; i += gridDim.x)
			asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
				:: "l"(a.pf_tab[2 * i]), "r"((unsigned)a.pf_tab[2 * i + 1]), "l"(pol) : "memory");
	}
	pdl_wait();
	if (a.zero_n) {
		const int per = (a.zero_n + gridDim.x - 1) / gridDim.x;
		for (int i = threadIdx.x; i < per; i += 256) {
			const int idx = b * per + i;
			if (idx < a.zero_n) a.zero_ptr[idx] = 0.f;
		}
	}
	__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
	if (MODE == 0) {
		const int chunks = klen >> 3;
		for (int i = threadIdx.x; i < 8 * chunks; i += 256) {
			const int t = i / chunks, c = (i - t * chunks) * 8;
			uint4 v = make_uint4(0, 0, 0, 0);
			if (t < a.T) v = *reinterpret_cast<const uint4*>(a.x + (int64_t)t * a.K + kbase + c);
			*reinterpret_cast<uint4*>(xs + t * ldx + c) = v;
		}
	} else {
		const int nh = klen >> 6;
		for (int item = warp; item < 8 * nh; item += 8) {
			const int t = item / nh, h = item - t * nh;
			float x0 = 0.f, x1 = 0.f;
			if (t < a.T) {
				const int col = kbase + h * 64 + lane * 2;
				const __nv_bfloat162 av = *reinterpret_cast<const __nv_bfloat162*>(a.x + (int64_t)t * a.K + col);
				const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(a.gate + (int64_t)t * a.K + col);
				const float v0 = __low2float(av), v1 = __high2float(av);
				const float r = rsq_n(warp_sum(v0 * v0 + v1 * v1) * (1.f / 64.f) + 1e-5f);
				x0 = v0 * r * sigmoidf_(__low2float(gv));
				x1 = v1 * r * sigmoidf_(__high2float(gv));
			}
			*reinterpret_cast<__nv_bfloat162*>(xs + t * ldx + h * 64 + lane * 2) = __floats2bfloat162_rn(x0, x1);
		}
	}
	__syncthreads();
	const int g = lane >> 2, tq = lane & 3;
	const uint32_t* xr = reinterpret_cast<const uint32_t*>(xs + g * ldx);
	float acc[4] = {0.f, 0.f, 0.f, 0.f};
	const int kl0 = wk * steps * 16 + tq * 2;
#pragma unroll
	for (int u = 0; u < U; ++u) {
		if (u < steps) {
			const int kk = kl0 + u * 16;
			mma16816(acc, a0[u], xr[kk >> 1], xr[(kk + 8) >> 1]);
		}
	}
	for (int i = U; i < steps; i += U) {
		uint4 av[U];
#pragma unroll
		for (int u = 0; u < U; ++u) av[u] = ldg_nc(wp + (int64_t)(i + u) * 32);
#pragma unroll
		for (int u = 0; u < U; ++u) {
			const int kk = kl0 + (i + u) * 16;
			mma16816(acc, av[u], xr[kk >> 1], xr[(kk + 8) >> 1]);
		}
	}
	if (WK > 1) {
#pragma unroll
		for (int q = 0; q < 4; ++q) red[(warp * 4 + q) * 32 + lane] = acc[q];
		__syncthreads();
		if (wk == 0) {
			for (int w2 = 1; w2 < WK; ++w2)
#pragma unroll
				for (int q = 0; q < 4; ++q) acc[q] += red[((warp + w2) * 4 + q) * 32 + lane];
		}
	}
	if (wk == 0) {
		if constexpr (MODE == 5) {
			const int j = (lane >> 2) & 3;
			{
				const bool hi = (j & 2) != 0;
				const float s0 = hi ? acc[0] : acc[2], s1 = hi ? acc[1] : acc[3];
				const float r0 = __shfl_xor_sync(0xffffffffu, s0, 8), r1 = __shfl_xor_sync(0xffffffffu, s1, 8);
				if (hi) { acc[0] = r0; acc[1] = r1; } else { acc[2] = r0; acc[3] = r1; }
			}
			{
				const bool od = (j & 1) != 0;
				const float s0 = od ? acc[0] : acc[1], s1 = od ? acc[2] : acc[3];
				const float r0 = __shfl_xor_sync(0xffffffffu, s0, 4), r1 = __shfl_xor_sync(0xffffffffu, s1, 4);
				if (od) { acc[0] = r0; acc[2] = r1; } else { acc[1] = r0; acc[3] = r1; }
			}
			const int n = tq * 2 + (j & 1);
			const int mb = (rg * RT + rt) * 16 + (lane >> 4) * 4 + (j >> 1) * 8;
			if (n < a.T)
				asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a.acc + (int64_t)n * a.N + mb),
					"f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]) : "memory");
		} else {
			const int m0 = (rg * RT + rt) * 16 + g;
			const int n0 = tq * 2;
			if (n0 < a.T) {
				atomicAdd(a.acc + (int64_t)n0 * a.N + m0, acc[0]);
				atomicAdd(a.acc + (int64_t)n0 * a.N + m0 + 8, acc[2]);
			}
			if (n0 + 1 < a.T) {
				atomicAdd(a.acc + (int64_t)(n0 + 1) * a.N + m0, acc[1]);
				atomicAdd(a.acc + (int64_t)(n0 + 1) * a.N + m0 + 8, acc[3]);
			}
		}
	}
}

// Unpooler GEMV fused with the post-expert norm and weighted sum: reads expert outputs Y, ssq, pos and tw directly.
template <int MODE>
__global__ void __launch_bounds__(MODE == 4 ? 288 : 256) gemvm_kernel(const GemvArgs a) {
	extern __shared__ __align__(16) unsigned char smem[];
	__shared__ __align__(16) float4 spt[32];
	__shared__ float c_s[64];
	__shared__ int spbad;
	pdl_trigger();
	const int i = threadIdx.x, b = blockIdx.x;
	const int lane = i & 31, warp = i >> 5;
	const int kbase = (b & 31) * 128;
	const uint32_t pcap = (uint32_t)a.pf_n;
	const uint4* wp = a.w + ((int64_t)b << 11) + warp * 256 + lane;
	uint4 a0[8];
	constexpr bool n9m = 0 || (1 && MODE == 4), wwm = 1 && (!1 || MODE == 4);
	constexpr int ww = n9m ? 8 : (MODE == 4 ? 0 : 7), xw = n9m ? 8 : 0;
	if (!wwm || warp != ww) {
#pragma unroll
		for (int u = 0; u < 8; ++u) a0[u] = ldg_nc(wp + u * 32);
	}
	const bool tl = warp == xw && (lane & 15) < 2 * a.T;
	const float* tsrc = (lane < 16 ? reinterpret_cast<const float*>(a.pos) : a.tw) + (lane & 15) * 4;
	if (i == 0) spbad = 0;
	if (tl) {
		float4 tv = __ldcg(reinterpret_cast<const float4*>(tsrc));
		spt[lane] = tv;
	}
	if constexpr (MODE == 4) __syncwarp();
	if constexpr (wwm) {
		if (warp == ww) pdl_wait();
		if constexpr (MODE == 5) __syncthreads();
		if constexpr (!n9m) {
			if (warp == ww) {
#pragma unroll
				for (int u = 0; u < 8; ++u) a0[u] = ldg_nc(wp + u * 32);
			}
		}
	} else {
		if constexpr (MODE == 5) __syncthreads();
		pdl_wait();
	}
	__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
	const int t = warp, k = lane * 4;
	const int* pt = reinterpret_cast<const int*>(spt);
	const float* twt = reinterpret_cast<const float*>(spt) + 64;
#define GM_Y(p_) (a.Y + (int64_t)(p_) * 4096 + kbase + k)
	if constexpr (MODE == 4) {
		if (warp == xw) {
			for (;;) {
				float4 chk;
				if (tl) chk = __ldcg(reinterpret_cast<const float4*>(tsrc));
				int ps8[8];
#pragma unroll
				for (int sl = 0; sl < 8; ++sl) ps8[sl] = pt[sl];
				float4 v8[8];
#pragma unroll
				for (int sl = 0; sl < 8; ++sl) {
					if ((uint32_t)ps8[sl] < pcap) v8[sl] = __ldcg(reinterpret_cast<const float4*>(GM_Y(ps8[sl])));
				}
				float sq = 0.f;
				int pi = -1;
				if (lane < 8) {
					pi = pt[lane];
					if ((uint32_t)pi < pcap) sq = __ldcg(a.ssq + pi);
					c_s[lane] = pi >= 0 ? twt[lane] * rsq_n(sq * (1.f / 4096.f) + 1e-8f) : 0.f;
				}
				__syncwarp();
				bool bad = false;
				if (tl) {
					const uint4 o = reinterpret_cast<const uint4*>(spt)[lane], n = *reinterpret_cast<const uint4*>(&chk);
					bad = ((o.x ^ n.x) | (o.y ^ n.y) | (o.z ^ n.z) | (o.w ^ n.w)) != 0;
				}
				if (__any_sync(0xffffffffu, bad)) {
					if (tl) spt[lane] = chk;
					__syncwarp();
					continue;
				}
				float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
				for (int sl = 0; sl < 8; ++sl) {
					if (ps8[sl] < 0) continue;
					const float c = c_s[sl];
					const float4 v = v8[sl];
					acc4.x += c * v.x; acc4.y += c * v.y; acc4.z += c * v.z; acc4.w += c * v.w;
				}
				__nv_bfloat162 h0 = __floats2bfloat162_rn(acc4.x, acc4.y);
				__nv_bfloat162 h1 = __floats2bfloat162_rn(acc4.z, acc4.w);
				uint2 o2;
				o2.x = *reinterpret_cast<uint32_t*>(&h0);
				o2.y = *reinterpret_cast<uint32_t*>(&h1);
				*reinterpret_cast<uint2*>(xs + k) = o2;
				break;
			}
		}
	} else {
		const bool act = t < a.T, own = i < a.T * 8;
		for (;;) {
			float4 chk;
			if (tl) chk = __ldcg(reinterpret_cast<const float4*>(tsrc));
			int ps8[8];
			float4 v8[8];
			if (act) {
#pragma unroll
				for (int sl = 0; sl < 8; ++sl) ps8[sl] = pt[t * 8 + sl];
#pragma unroll
				for (int sl = 0; sl < 8; ++sl) {
					if ((uint32_t)ps8[sl] < pcap) v8[sl] = __ldcg(reinterpret_cast<const float4*>(a.Y + (int64_t)ps8[sl] * 4096 + kbase + k));
				}
			}
			if (own) {
				const int pi = pt[i];
				float sq = 0.f;
				if ((uint32_t)pi < pcap) sq = __ldcg(a.ssq + pi);
				c_s[i] = pi >= 0 ? twt[i] * rsq_n(sq * (1.f / 4096.f) + 1e-8f) : 0.f;
			}
			if (tl) {
				const uint4 o = reinterpret_cast<const uint4*>(spt)[lane], n = *reinterpret_cast<const uint4*>(&chk);
				if ((o.x ^ n.x) | (o.y ^ n.y) | (o.z ^ n.z) | (o.w ^ n.w)) { spt[lane] = chk; spbad = 1; }
			}
			__syncthreads();
			const int bad = spbad;
			if (!bad) {
				if (act) {
					float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
					for (int sl = 0; sl < 8; ++sl) {
						if (ps8[sl] < 0) continue;
						const float c = c_s[t * 8 + sl];
						const float4 v = v8[sl];
						acc4.x += c * v.x; acc4.y += c * v.y; acc4.z += c * v.z; acc4.w += c * v.w;
					}
					__nv_bfloat162 h0 = __floats2bfloat162_rn(acc4.x, acc4.y);
					__nv_bfloat162 h1 = __floats2bfloat162_rn(acc4.z, acc4.w);
					uint2 o2;
					o2.x = *reinterpret_cast<uint32_t*>(&h0);
					o2.y = *reinterpret_cast<uint32_t*>(&h1);
					*reinterpret_cast<uint2*>(xs + t * 136 + k) = o2;
				}
				break;
			}
			__syncthreads();
			if (i == 0) spbad = 0;
			__syncthreads();
		}
	}
	__syncthreads();
	if constexpr (n9m) {
		if (warp == 8) return;
	}
	const int rg = b >> 5;
	const int g = lane >> 2, tq = lane & 3;
	const uint32_t* xr = reinterpret_cast<const uint32_t*>(xs + g * 136);
	float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
	for (int u = 0; u < 8; ++u) {
		uint32_t b0 = 0, b1 = 0;
		if (MODE == 5 || lane < 4) { b0 = xr[tq + u * 8]; b1 = xr[tq + 4 + u * 8]; }
		mma16816(acc, a0[u], b0, b1);
	}
	if constexpr (true) {
		const int j = (lane >> 2) & 3;
		{
			const bool hi = (j & 2) != 0;
			const float s0 = hi ? acc[0] : acc[2], s1 = hi ? acc[1] : acc[3];
			const float r0 = __shfl_xor_sync(0xffffffffu, s0, 8), r1 = __shfl_xor_sync(0xffffffffu, s1, 8);
			if (hi) { acc[0] = r0; acc[1] = r1; } else { acc[2] = r0; acc[3] = r1; }
		}
		{
			const bool od = (j & 1) != 0;
			const float s0 = od ? acc[0] : acc[1], s1 = od ? acc[2] : acc[3];
			const float r0 = __shfl_xor_sync(0xffffffffu, s0, 4), r1 = __shfl_xor_sync(0xffffffffu, s1, 4);
			if (od) { acc[0] = r0; acc[2] = r1; } else { acc[1] = r0; acc[3] = r1; }
		}
		const int n = tq * 2 + (j & 1);
		const int mb = (rg * 8 + warp) * 16 + (lane >> 4) * 4 + (j >> 1) * 8;
		if (n < a.T)
			asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a.acc + (int64_t)n * a.N + mb),
				"f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]) : "memory");
	} else {
		const int m0 = (rg * 8 + warp) * 16 + g;
		const int n0 = tq * 2;
		if (n0 < a.T) {
			atomicAdd(a.acc + (int64_t)n0 * a.N + m0, acc[0]);
			atomicAdd(a.acc + (int64_t)n0 * a.N + m0 + 8, acc[2]);
		}
		if (n0 + 1 < a.T) {
			atomicAdd(a.acc + (int64_t)(n0 + 1) * a.N + m0, acc[1]);
			atomicAdd(a.acc + (int64_t)(n0 + 1) * a.N + m0 + 8, acc[3]);
		}
	}
}

// FFN boundary for small T on an 8-CTA cluster: post-FFN norm, gated residual into the stream, next pre-attention norm, BF16 hidden.
__global__ void __launch_bounds__(256) ffn_small_kernel(
	float* __restrict__ branch, const float* __restrict__ stream, const float* __restrict__ post_w,
	const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,
	float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out, float* __restrict__ zssq,
	const int* __restrict__ zpos) {
	__shared__ float part[4][8];
	__shared__ __align__(16) float4 rcv[8];
	__shared__ __align__(8) uint64_t rbar;
	pdl_trigger();
	if (threadIdx.x == 0) pcl_bar_init(&rbar, 8 * 16);
	pcl_arrive_relaxed();
	const int tid = threadIdx.x, t = blockIdx.x >> 3, rank = blockIdx.x & 7;
	const int c = rank * 1024 + tid * 4;
	const float4 al = __ldcg(reinterpret_cast<const float4*>(alpha + c));
	const float4 nw = __ldcg(reinterpret_cast<const float4*>(next_w + c));
	float4 be = make_float4(0.f, 0.f, 0.f, 0.f), pw = make_float4(0.f, 0.f, 0.f, 0.f);
	if (rank == 0) {
		be = __ldcg(reinterpret_cast<const float4*>(beta + c));
		pw = __ldcg(reinterpret_cast<const float4*>(post_w + c));
	}
	if (tid == 0)
		asm volatile("cp.async.bulk.prefetch.L2.global [%0], 4096;" :: "l"(stream + (int64_t)t * 8192 + rank * 1024) : "memory");
	if (rank == 0 && tid == 32)
		asm volatile("cp.async.bulk.prefetch.L2.global [%0], 4096;" :: "l"(branch + (int64_t)t * 1024) : "memory");
	if (rank == 0 && tid == 64) asm volatile("prefetch.global.L2 [%0];" :: "l"(zpos + t * 8));
	float* so = stream_out + (int64_t)t * 8192 + c;
	__nv_bfloat16* ho = hidden_out + (int64_t)t * 8192 + c;
	asm volatile("" : "+l"(so), "+l"(ho));
	pdl_wait();
	float* brow = branch + (int64_t)t * 1024 + c;
	float4 br = make_float4(0.f, 0.f, 0.f, 0.f);
	int ps = -1;
	if (rank == 0) {
		br = __ldcg(reinterpret_cast<const float4*>(brow));
		if (tid < 8) ps = __ldcg(zpos + t * 8 + tid);
	}
	const float4 sv = __ldcg(reinterpret_cast<const float4*>(stream + (int64_t)t * 8192 + c));
	float f[4] = {0.f, 0.f, 0.f, 0.f};
	if (rank == 0) {
		*reinterpret_cast<float4*>(brow) = make_float4(0.f, 0.f, 0.f, 0.f);
		f[0] = __bfloat162float(__float2bfloat16(br.x * pw.x));
		f[1] = __bfloat162float(__float2bfloat16(br.y * pw.y));
		f[2] = __bfloat162float(__float2bfloat16(br.z * pw.z));
		f[3] = __bfloat162float(__float2bfloat16(br.w * pw.w));
	}
	const float as[4] = {al.x * sv.x, al.y * sv.y, al.z * sv.z, al.w * sv.w};
	const float bf[4] = {be.x * f[0], be.y * f[1], be.z * f[2], be.w * f[3]};
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int i = 0; i < 4; ++i) { p.x += f[i] * f[i]; p.y += as[i] * as[i]; p.z += as[i] * bf[i]; p.w += bf[i] * bf[i]; }
	const float4 S = cluster_sumy_push<8>(p, part, rcv, &rbar);
	const float r = rsq_n(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
	float4 n;
	n.x = as[0] + bf[0] * r;
	n.y = as[1] + bf[1] * r;
	n.z = as[2] + bf[2] * r;
	n.w = as[3] + bf[3] * r;
	*reinterpret_cast<float4*>(so) = n;
	__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);
	__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);
	uint2 o;
	o.x = *reinterpret_cast<uint32_t*>(&o0);
	o.y = *reinterpret_cast<uint32_t*>(&o1);
	*reinterpret_cast<uint2*>(ho) = o;
	if (ps >= 0) zssq[ps] = 0.f;
}

// Attention boundary on an 8-CTA cluster per token: gated residual of the o projection, pre-FFN norm, BF16 output.
__global__ void __launch_bounds__(256) attn_boundary_cl_kernel(
	float* __restrict__ acc, const float* __restrict__ stream, const float* __restrict__ alpha,
	const float* __restrict__ beta, const float* __restrict__ gain, float* __restrict__ s1_out,
	__nv_bfloat16* __restrict__ h_out, int zero, float* __restrict__ zbuf, int zlen, float* __restrict__ h32) {
	__shared__ float part[4][8], cells[4];
	__shared__ float4 bc;
	pdl_trigger();
	const int t = blockIdx.x >> 3, rank = blockIdx.x & 7;
	const int c = rank * 1024 + threadIdx.x * 4;
	const float4 sv = *reinterpret_cast<const float4*>(stream + (int64_t)t * 8192 + c);
	const float4 al = *reinterpret_cast<const float4*>(alpha + c);
	const float4 be = *reinterpret_cast<const float4*>(beta + c);
	const float4 ga = *reinterpret_cast<const float4*>(gain + c);
	pdl_wait();
	float* arow = acc + (int64_t)t * 8192 + c;
	const float4 av = *reinterpret_cast<const float4*>(arow);
	if (zero) *reinterpret_cast<float4*>(arow) = make_float4(0.f, 0.f, 0.f, 0.f);
	if (zlen) {
		const int per = zlen >> 3;
		for (int i = threadIdx.x * 4; i < per; i += 1024)
			*reinterpret_cast<float4*>(zbuf + (int64_t)t * zlen + rank * per + i) = make_float4(0.f, 0.f, 0.f, 0.f);
	}
	const float as[4] = {al.x * sv.x, al.y * sv.y, al.z * sv.z, al.w * sv.w};
	const float ba[4] = {be.x * av.x, be.y * av.y, be.z * av.z, be.w * av.w};
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
	p.x = av.x * av.x + av.y * av.y + av.z * av.z + av.w * av.w;
#pragma unroll
	for (int i = 0; i < 4; ++i) { p.y += as[i] * as[i]; p.z += as[i] * ba[i]; p.w += ba[i] * ba[i]; }
	const float4 S = cluster_sum4<8, 8>(p, part, cells, &bc);
	const float r = rsq_n(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
	float4 n;
	n.x = as[0] + ba[0] * r;
	n.y = as[1] + ba[1] * r;
	n.z = as[2] + ba[2] * r;
	n.w = as[3] + ba[3] * r;
	*reinterpret_cast<float4*>(s1_out + (int64_t)t * 8192 + c) = n;
	const float4 hf = make_float4(n.x * r2 * ga.x, n.y * r2 * ga.y, n.z * r2 * ga.z, n.w * r2 * ga.w);
	if (h32) *reinterpret_cast<float4*>(h32 + (int64_t)t * 8192 + c) = hf;
	__nv_bfloat162 o0 = __floats2bfloat162_rn(hf.x, hf.y);
	__nv_bfloat162 o1 = __floats2bfloat162_rn(hf.z, hf.w);
	uint2 o;
	o.x = *reinterpret_cast<uint32_t*>(&o0);
	o.y = *reinterpret_cast<uint32_t*>(&o1);
	*reinterpret_cast<uint2*>(h_out + (int64_t)t * 8192 + c) = o;
	cluster_sync();
}

// Router logits from FP32 weights: two rows per warp, eight K slices per group.
__global__ void __launch_bounds__(256) router_f32_kernel(const float* __restrict__ w, const float* __restrict__ h,
	float* __restrict__ out, int T) {
	extern __shared__ __align__(16) float hsm[];
	pdl_trigger();
	const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
	const int ks = blockIdx.x & 7, row0 = (blockIdx.x >> 3) * 16 + warp * 2, k0 = ks * 1024;
	float4 wv[2][8];
#pragma unroll
	for (int r = 0; r < 2; ++r) {
		const float4* wr = reinterpret_cast<const float4*>(w + (int64_t)(row0 + r) * 8192 + k0);
#pragma unroll
		for (int i = 0; i < 8; ++i) wv[r][i] = __ldg(wr + i * 32 + lane);
	}
	pdl_wait();
	float4* hs4 = reinterpret_cast<float4*>(hsm);
	for (int i = threadIdx.x; i < T * 256; i += 256) {
		const int t = i >> 8, c = i & 255;
		hs4[i] = __ldcg(reinterpret_cast<const float4*>(h + (int64_t)t * 8192 + k0) + c);
	}
	__syncthreads();
	float acc[8][2];
#pragma unroll
	for (int t = 0; t < 8; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; }
#pragma unroll
	for (int t = 0; t < 8; ++t) {
		if (t < T) {
#pragma unroll
			for (int i = 0; i < 8; ++i) {
				const float4 hv = hs4[t * 256 + i * 32 + lane];
				acc[t][0] = fmaf(wv[0][i].x, hv.x, acc[t][0]); acc[t][0] = fmaf(wv[0][i].y, hv.y, acc[t][0]);
				acc[t][0] = fmaf(wv[0][i].z, hv.z, acc[t][0]); acc[t][0] = fmaf(wv[0][i].w, hv.w, acc[t][0]);
				acc[t][1] = fmaf(wv[1][i].x, hv.x, acc[t][1]); acc[t][1] = fmaf(wv[1][i].y, hv.y, acc[t][1]);
				acc[t][1] = fmaf(wv[1][i].z, hv.z, acc[t][1]); acc[t][1] = fmaf(wv[1][i].w, hv.w, acc[t][1]);
			}
		}
	}
#pragma unroll
	for (int t = 0; t < 8; ++t) {
		if (t < T) {
			const float a0 = warp_sum(acc[t][0]), a1 = warp_sum(acc[t][1]);
			if (lane == 0) {
				atomicAdd(out + t * 256 + row0, a0);
				atomicAdd(out + t * 256 + row0 + 1, a1);
			}
		}
	}
}

void router_f32(torch::Tensor w, torch::Tensor h, torch::Tensor out, int64_t T) {
	launch_pdl(router_f32_kernel, dim3(128), dim3(256), (size_t)T * 1024 * 4, (const float*)w.data_ptr<float>(),
		(const float*)h.data_ptr<float>(), out.data_ptr<float>(), (int)T);
}

// FFN boundary on an 8-CTA cluster per token.
__global__ void __launch_bounds__(256) ffn_boundary_cl_kernel(
	float* __restrict__ branch, int width, const float* __restrict__ stream, const float* __restrict__ post_w,
	const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,
	float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out, int zero, float* __restrict__ zssq,
	const int* __restrict__ zpos) {
	__shared__ float part[4][8];
	__shared__ __align__(16) float4 rcv[8];
	__shared__ __align__(8) uint64_t rbar;
	pdl_trigger();
	if (threadIdx.x == 0) pcl_bar_init(&rbar, 8 * 16);
	pcl_arrive_relaxed();
	const int t = blockIdx.x >> 3, rank = blockIdx.x & 7;
	const int c = rank * 1024 + threadIdx.x * 4;
	const float4 al = *reinterpret_cast<const float4*>(alpha + c);
	const float4 be = *reinterpret_cast<const float4*>(beta + c);
	const float4 nw = *reinterpret_cast<const float4*>(next_w + c);
	const float4 pw = *reinterpret_cast<const float4*>(post_w + c);
	if (threadIdx.x == 0)
		asm volatile("cp.async.bulk.prefetch.L2.global [%0], 4096;" :: "l"(stream + (int64_t)t * 8192 + rank * 1024) : "memory");
	pdl_wait();
	const float4 sv = *reinterpret_cast<const float4*>(stream + (int64_t)t * 8192 + c);
	float f[4] = {0.f, 0.f, 0.f, 0.f};
	if (zssq != nullptr && rank == 0 && threadIdx.x < 8) {
		const int ps = zpos[t * 8 + threadIdx.x];
		if (ps >= 0) zssq[ps] = 0.f;
	}
	if (c < width) {
		float* brow = branch + (int64_t)t * width + c;
		const float4 b = *reinterpret_cast<const float4*>(brow);
		if (zero) *reinterpret_cast<float4*>(brow) = make_float4(0.f, 0.f, 0.f, 0.f);
		f[0] = __bfloat162float(__float2bfloat16(b.x * pw.x));
		f[1] = __bfloat162float(__float2bfloat16(b.y * pw.y));
		f[2] = __bfloat162float(__float2bfloat16(b.z * pw.z));
		f[3] = __bfloat162float(__float2bfloat16(b.w * pw.w));
	}
	const float as[4] = {al.x * sv.x, al.y * sv.y, al.z * sv.z, al.w * sv.w};
	const float bf[4] = {be.x * f[0], be.y * f[1], be.z * f[2], be.w * f[3]};
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int i = 0; i < 4; ++i) { p.x += f[i] * f[i]; p.y += as[i] * as[i]; p.z += as[i] * bf[i]; p.w += bf[i] * bf[i]; }
	const float4 S = cluster_sum4_push<8>(p, part, rcv, &rbar);
	const float r = rsq_n(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
	float4 n;
	n.x = as[0] + bf[0] * r;
	n.y = as[1] + bf[1] * r;
	n.z = as[2] + bf[2] * r;
	n.w = as[3] + bf[3] * r;
	*reinterpret_cast<float4*>(stream_out + (int64_t)t * 8192 + c) = n;
	__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);
	__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);
	uint2 o;
	o.x = *reinterpret_cast<uint32_t*>(&o0);
	o.y = *reinterpret_cast<uint32_t*>(&o1);
	*reinterpret_cast<uint2*>(hidden_out + (int64_t)t * 8192 + c) = o;
}

template <int NW>
DEV float4 block_sum4(float4 v, float4* part, float4* bcast) {
	v.x = warp_sum(v.x); v.y = warp_sum(v.y); v.z = warp_sum(v.z); v.w = warp_sum(v.w);
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	if (l == 0) part[w] = v;
	__syncthreads();
	if (w == 0) {
		float4 x = l < NW ? part[l] : make_float4(0.f, 0.f, 0.f, 0.f);
		x.x = warp_sum(x.x); x.y = warp_sum(x.y); x.z = warp_sum(x.z); x.w = warp_sum(x.w);
		if (l == 0) *bcast = x;
	}
	__syncthreads();
	return *bcast;
}

// Attention boundary with one 512-thread CTA per token.
__global__ void __launch_bounds__(512) attn_boundary_big_kernel(
	float* __restrict__ acc, const float* __restrict__ stream, const float* __restrict__ alpha,
	const float* __restrict__ beta, const float* __restrict__ gain, float* __restrict__ s1_out,
	__nv_bfloat16* __restrict__ h_out, int zero, float* __restrict__ zbuf, int zlen) {
	__shared__ float4 part[16];
	__shared__ float4 bc;
	pdl_trigger();
	const int t = blockIdx.x;
	float4 as[4], ba[4], al4[4], be4[4], ga4[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		as[j] = *reinterpret_cast<const float4*>(stream + (int64_t)t * 8192 + c);
		al4[j] = *reinterpret_cast<const float4*>(alpha + c);
		be4[j] = *reinterpret_cast<const float4*>(beta + c);
		ga4[j] = *reinterpret_cast<const float4*>(gain + c);
	}
	pdl_wait();
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		float* arow = acc + (int64_t)t * 8192 + (j * 512 + threadIdx.x) * 4;
		ba[j] = *reinterpret_cast<const float4*>(arow);
		if (zero) *reinterpret_cast<float4*>(arow) = make_float4(0.f, 0.f, 0.f, 0.f);
	}
	if (zlen)
		for (int i = threadIdx.x * 4; i < zlen; i += 2048)
			*reinterpret_cast<float4*>(zbuf + (int64_t)t * zlen + i) = make_float4(0.f, 0.f, 0.f, 0.f);
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 al = al4[j];
		const float4 be = be4[j];
		const float4 a = ba[j];
		p.x += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
		as[j] = make_float4(al.x * as[j].x, al.y * as[j].y, al.z * as[j].z, al.w * as[j].w);
		ba[j] = make_float4(be.x * a.x, be.y * a.y, be.z * a.z, be.w * a.w);
		p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;
		p.z += as[j].x * ba[j].x + as[j].y * ba[j].y + as[j].z * ba[j].z + as[j].w * ba[j].w;
		p.w += ba[j].x * ba[j].x + ba[j].y * ba[j].y + ba[j].z * ba[j].z + ba[j].w * ba[j].w;
	}
	const float4 S = block_sum4<16>(p, part, &bc);
	const float r = rsq_n(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 ga = ga4[j];
		float4 n;
		n.x = as[j].x + ba[j].x * r;
		n.y = as[j].y + ba[j].y * r;
		n.z = as[j].z + ba[j].z * r;
		n.w = as[j].w + ba[j].w * r;
		*reinterpret_cast<float4*>(s1_out + (int64_t)t * 8192 + c) = n;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * ga.x, n.y * r2 * ga.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * ga.z, n.w * r2 * ga.w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(h_out + (int64_t)t * 8192 + c) = o;
	}
}

DEV float4 cluster4_sum4_push(float4 v, float (*part)[8], float4* rcv, uint64_t* bar) {
	v.x = warp_sum(v.x); v.y = warp_sum(v.y); v.z = warp_sum(v.z); v.w = warp_sum(v.w);
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	if (l == 0) { part[0][w] = v.x; part[1][w] = v.y; part[2][w] = v.z; part[3][w] = v.w; }
	__syncthreads();
	if (w == 0) {
		float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
		for (int i = 0; i < 8; ++i) { s0 += part[0][i]; s1 += part[1][i]; s2 += part[2][i]; s3 += part[3][i]; }
		pcl_wait();
		if (l < 4) {
			const uint32_t me = cluster_rank();
			pcl_st_async4(pcl_mapa(smem_u32(&rcv[me]), l), make_float4(s0, s1, s2, s3), pcl_mapa(smem_u32(bar), l));
		}
	}
	pcl_bar_wait(bar, 0);
	float4 c[4];
#pragma unroll
	for (int r = 0; r < 4; ++r) c[r] = rcv[r];
	float4 S;
	S.x = (c[0].x + c[1].x) + (c[2].x + c[3].x);
	S.y = (c[0].y + c[1].y) + (c[2].y + c[3].y);
	S.z = (c[0].z + c[1].z) + (c[2].z + c[3].z);
	S.w = (c[0].w + c[1].w) + (c[2].w + c[3].w);
	return S;
}

// FFN boundary on a 4-CTA cluster per token.
__global__ void __launch_bounds__(256) ffn_boundary_cl4_kernel(
	float* __restrict__ branch, const float* __restrict__ stream, const float* __restrict__ post_w,
	const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,
	float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out, int zero) {
	__shared__ float part[4][8];
	__shared__ __align__(16) float4 rcv[4];
	__shared__ __align__(8) uint64_t rbar;
	pdl_trigger();
	if (threadIdx.x == 0) pcl_bar_init(&rbar, 4 * 16);
	pcl_arrive_relaxed();
	const int t = blockIdx.x >> 2, rank = blockIdx.x & 3;
	float4 as[2], bf[2], al4[2], be4[2], pw4[2], nw4[2];
#pragma unroll
	for (int j = 0; j < 2; ++j) {
		const int c = rank * 2048 + (j * 256 + threadIdx.x) * 4;
		al4[j] = __ldcg(reinterpret_cast<const float4*>(alpha + c));
		be4[j] = __ldcg(reinterpret_cast<const float4*>(beta + c));
		pw4[j] = __ldcg(reinterpret_cast<const float4*>(post_w + c));
		nw4[j] = __ldcg(reinterpret_cast<const float4*>(next_w + c));
	}
	if (threadIdx.x == 0)
		asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;" :: "l"(stream + (int64_t)t * 8192 + rank * 2048) : "memory");
	pdl_wait();
#pragma unroll
	for (int j = 0; j < 2; ++j) {
		const int c = rank * 2048 + (j * 256 + threadIdx.x) * 4;
		as[j] = *reinterpret_cast<const float4*>(stream + (int64_t)t * 8192 + c);
		bf[j] = *reinterpret_cast<const float4*>(branch + (int64_t)t * 8192 + c);
	}
	if (zero) {
#pragma unroll
		for (int j = 0; j < 2; ++j)
			*reinterpret_cast<float4*>(branch + (int64_t)t * 8192 + rank * 2048 + (j * 256 + threadIdx.x) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
	}
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int j = 0; j < 2; ++j) {
		const float4 al = al4[j];
		const float4 be = be4[j];
		const float4 pw = pw4[j];
		const float4 b = bf[j];
		const float f0 = __bfloat162float(__float2bfloat16(b.x * pw.x));
		const float f1 = __bfloat162float(__float2bfloat16(b.y * pw.y));
		const float f2 = __bfloat162float(__float2bfloat16(b.z * pw.z));
		const float f3 = __bfloat162float(__float2bfloat16(b.w * pw.w));
		p.x += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
		as[j] = make_float4(al.x * as[j].x, al.y * as[j].y, al.z * as[j].z, al.w * as[j].w);
		bf[j] = make_float4(be.x * f0, be.y * f1, be.z * f2, be.w * f3);
		p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;
		p.z += as[j].x * bf[j].x + as[j].y * bf[j].y + as[j].z * bf[j].z + as[j].w * bf[j].w;
		p.w += bf[j].x * bf[j].x + bf[j].y * bf[j].y + bf[j].z * bf[j].z + bf[j].w * bf[j].w;
	}
	const float4 S = cluster4_sum4_push(p, part, rcv, &rbar);
	const float r = rsq_n(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
#pragma unroll
	for (int j = 0; j < 2; ++j) {
		const int c = rank * 2048 + (j * 256 + threadIdx.x) * 4;
		const float4 nw = nw4[j];
		float4 n;
		n.x = as[j].x + bf[j].x * r;
		n.y = as[j].y + bf[j].y * r;
		n.z = as[j].z + bf[j].z * r;
		n.w = as[j].w + bf[j].w * r;
		*reinterpret_cast<float4*>(stream_out + (int64_t)t * 8192 + c) = n;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(hidden_out + (int64_t)t * 8192 + c) = o;
	}
}

// Attention boundary on a 4-CTA cluster per token.
__global__ void __launch_bounds__(256) attn_boundary_cl4_kernel(
	float* __restrict__ acc, const float* __restrict__ stream, const float* __restrict__ alpha,
	const float* __restrict__ beta, const float* __restrict__ gain, float* __restrict__ s1_out,
	__nv_bfloat16* __restrict__ h_out, int zero, float* __restrict__ zbuf, int zlen) {
	__shared__ float part[4][8];
	__shared__ __align__(16) float4 rcv[4];
	__shared__ __align__(8) uint64_t rbar;
	pdl_trigger();
	if (threadIdx.x == 0) pcl_bar_init(&rbar, 4 * 16);
	pcl_arrive_relaxed();
	const int t = blockIdx.x >> 2, rank = blockIdx.x & 3;
	float4 as[2], ba[2], al4[2], be4[2], ga4[2];
#pragma unroll
	for (int j = 0; j < 2; ++j) {
		const int c = rank * 2048 + (j * 256 + threadIdx.x) * 4;
		as[j] = __ldcg(reinterpret_cast<const float4*>(stream + (int64_t)t * 8192 + c));
		al4[j] = __ldcg(reinterpret_cast<const float4*>(alpha + c));
		be4[j] = __ldcg(reinterpret_cast<const float4*>(beta + c));
		ga4[j] = __ldcg(reinterpret_cast<const float4*>(gain + c));
	}
	pdl_wait();
#pragma unroll
	for (int j = 0; j < 2; ++j) {
		float* arow = acc + (int64_t)t * 8192 + rank * 2048 + (j * 256 + threadIdx.x) * 4;
		ba[j] = *reinterpret_cast<const float4*>(arow);
		if (zero) *reinterpret_cast<float4*>(arow) = make_float4(0.f, 0.f, 0.f, 0.f);
	}
	if (zlen) {
		const int per = zlen >> 2;
		for (int i = threadIdx.x * 4; i < per; i += 1024)
			*reinterpret_cast<float4*>(zbuf + (int64_t)t * zlen + rank * per + i) = make_float4(0.f, 0.f, 0.f, 0.f);
	}
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int j = 0; j < 2; ++j) {
		const float4 al = al4[j];
		const float4 be = be4[j];
		const float4 a = ba[j];
		p.x += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
		as[j] = make_float4(al.x * as[j].x, al.y * as[j].y, al.z * as[j].z, al.w * as[j].w);
		ba[j] = make_float4(be.x * a.x, be.y * a.y, be.z * a.z, be.w * a.w);
		p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;
		p.z += as[j].x * ba[j].x + as[j].y * ba[j].y + as[j].z * ba[j].z + as[j].w * ba[j].w;
		p.w += ba[j].x * ba[j].x + ba[j].y * ba[j].y + ba[j].z * ba[j].z + ba[j].w * ba[j].w;
	}
	const float4 S = cluster4_sum4_push(p, part, rcv, &rbar);
	const float r = rsq_n(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
#pragma unroll
	for (int j = 0; j < 2; ++j) {
		const int c = rank * 2048 + (j * 256 + threadIdx.x) * 4;
		const float4 ga = ga4[j];
		float4 n;
		n.x = as[j].x + ba[j].x * r;
		n.y = as[j].y + ba[j].y * r;
		n.z = as[j].z + ba[j].z * r;
		n.w = as[j].w + ba[j].w * r;
		*reinterpret_cast<float4*>(s1_out + (int64_t)t * 8192 + c) = n;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * ga.x, n.y * r2 * ga.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * ga.z, n.w * r2 * ga.w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(h_out + (int64_t)t * 8192 + c) = o;
	}
}

// FFN boundary with one 512-thread CTA per token.
__global__ void __launch_bounds__(512) ffn_boundary_big_kernel(
	float* __restrict__ branch, const float* __restrict__ stream, const float* __restrict__ post_w,
	const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,
	float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out, int zero) {
	__shared__ float4 part[16];
	__shared__ float4 bc;
	pdl_trigger();
	const int t = blockIdx.x;
	float4 as[4], bf[4], al4[4], be4[4], pw4[4], nw4[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		as[j] = *reinterpret_cast<const float4*>(stream + (int64_t)t * 8192 + c);
		al4[j] = *reinterpret_cast<const float4*>(alpha + c);
		be4[j] = *reinterpret_cast<const float4*>(beta + c);
		pw4[j] = *reinterpret_cast<const float4*>(post_w + c);
		nw4[j] = *reinterpret_cast<const float4*>(next_w + c);
	}
	pdl_wait();
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		float* brow = branch + (int64_t)t * 8192 + c;
		bf[j] = *reinterpret_cast<const float4*>(brow);
		if (zero) *reinterpret_cast<float4*>(brow) = make_float4(0.f, 0.f, 0.f, 0.f);
	}
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 al = al4[j];
		const float4 be = be4[j];
		const float4 pw = pw4[j];
		const float4 b = bf[j];
		const float f0 = __bfloat162float(__float2bfloat16(b.x * pw.x));
		const float f1 = __bfloat162float(__float2bfloat16(b.y * pw.y));
		const float f2 = __bfloat162float(__float2bfloat16(b.z * pw.z));
		const float f3 = __bfloat162float(__float2bfloat16(b.w * pw.w));
		p.x += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
		as[j] = make_float4(al.x * as[j].x, al.y * as[j].y, al.z * as[j].z, al.w * as[j].w);
		bf[j] = make_float4(be.x * f0, be.y * f1, be.z * f2, be.w * f3);
		p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;
		p.z += as[j].x * bf[j].x + as[j].y * bf[j].y + as[j].z * bf[j].z + as[j].w * bf[j].w;
		p.w += bf[j].x * bf[j].x + bf[j].y * bf[j].y + bf[j].z * bf[j].z + bf[j].w * bf[j].w;
	}
	const float4 S = block_sum4<16>(p, part, &bc);
	const float r = rsq_n(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 nw = nw4[j];
		float4 n;
		n.x = as[j].x + bf[j].x * r;
		n.y = as[j].y + bf[j].y * r;
		n.z = as[j].z + bf[j].z * r;
		n.w = as[j].w + bf[j].w * r;
		*reinterpret_cast<float4*>(stream_out + (int64_t)t * 8192 + c) = n;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(hidden_out + (int64_t)t * 8192 + c) = o;
	}
}

DEV void bnd_mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c) : "memory"); }

DEV void bnd_mbar_expect(uint64_t* b, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}

DEV void bnd_mbar_wait(uint64_t* b, int parity) {
	asm volatile("{\n .reg .pred p;\n BND_WAIT%=:\n mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra BND_WAIT%=;\n}"
		:: "r"(smem_u32(b)), "r"(parity) : "memory");
}

DEV void bnd_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
		:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

// Attention boundary, 512 threads, stream staged into shared memory by TMA bulk copies.
__global__ void __launch_bounds__(512) attn_boundary_tma_kernel(
	const float* __restrict__ acc, const float* __restrict__ stream, const float* __restrict__ alpha,
	const float* __restrict__ beta, const float* __restrict__ gain, float* __restrict__ s1_out,
	__nv_bfloat16* __restrict__ h_out) {
	extern __shared__ __align__(128) float bsm[];
	__shared__ __align__(8) uint64_t bar[2];
	__shared__ float4 part[16];
	__shared__ float4 bc;
	pdl_trigger();
	const int t = blockIdx.x;
	if (threadIdx.x == 0) {
		bnd_mbar_init(&bar[0], 1);
		bnd_mbar_init(&bar[1], 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		bnd_mbar_expect(&bar[0], 32768);
		bnd_g2s(bsm, stream + (int64_t)t * 8192, 32768, &bar[0]);
	}
	__syncthreads();
	pdl_wait();
	if (threadIdx.x == 0) {
		bnd_mbar_expect(&bar[1], 32768);
		bnd_g2s(bsm + 8192, acc + (int64_t)t * 8192, 32768, &bar[1]);
	}
	float4 al[4], be[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		al[j] = *reinterpret_cast<const float4*>(alpha + c);
		be[j] = *reinterpret_cast<const float4*>(beta + c);
	}
	bnd_mbar_wait(&bar[0], 0);
	bnd_mbar_wait(&bar[1], 0);
	float4 as[4], ba[4];
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 sv = *reinterpret_cast<const float4*>(bsm + c);
		const float4 a = *reinterpret_cast<const float4*>(bsm + 8192 + c);
		p.x += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
		as[j] = make_float4(al[j].x * sv.x, al[j].y * sv.y, al[j].z * sv.z, al[j].w * sv.w);
		ba[j] = make_float4(be[j].x * a.x, be[j].y * a.y, be[j].z * a.z, be[j].w * a.w);
		p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;
		p.z += as[j].x * ba[j].x + as[j].y * ba[j].y + as[j].z * ba[j].z + as[j].w * ba[j].w;
		p.w += ba[j].x * ba[j].x + ba[j].y * ba[j].y + ba[j].z * ba[j].z + ba[j].w * ba[j].w;
	}
	const float4 S = block_sum4<16>(p, part, &bc);
	const float r = rsq_n(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 ga = *reinterpret_cast<const float4*>(gain + c);
		float4 n;
		n.x = as[j].x + ba[j].x * r;
		n.y = as[j].y + ba[j].y * r;
		n.z = as[j].z + ba[j].z * r;
		n.w = as[j].w + ba[j].w * r;
		*reinterpret_cast<float4*>(s1_out + (int64_t)t * 8192 + c) = n;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * ga.x, n.y * r2 * ga.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * ga.z, n.w * r2 * ga.w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(h_out + (int64_t)t * 8192 + c) = o;
	}
}

// FFN boundary, 512 threads, inputs staged into shared memory by TMA bulk copies.
__global__ void __launch_bounds__(512) ffn_boundary_tma_kernel(
	const float* __restrict__ branch, const float* __restrict__ stream, const float* __restrict__ post_w,
	const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,
	float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out) {
	extern __shared__ __align__(128) float bsm[];
	__shared__ __align__(8) uint64_t bar[1];
	__shared__ float4 part[16];
	__shared__ float4 bc;
	pdl_trigger();
	const int t = blockIdx.x;
	if (threadIdx.x == 0) {
		bnd_mbar_init(&bar[0], 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	pdl_wait();
	if (threadIdx.x == 0) {
		bnd_mbar_expect(&bar[0], 65536);
		bnd_g2s(bsm, stream + (int64_t)t * 8192, 32768, &bar[0]);
		bnd_g2s(bsm + 8192, branch + (int64_t)t * 8192, 32768, &bar[0]);
	}
	float4 al[4], be[4], pw[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		al[j] = *reinterpret_cast<const float4*>(alpha + c);
		be[j] = *reinterpret_cast<const float4*>(beta + c);
		pw[j] = *reinterpret_cast<const float4*>(post_w + c);
	}
	bnd_mbar_wait(&bar[0], 0);
	float4 as[4], bf[4];
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 sv = *reinterpret_cast<const float4*>(bsm + c);
		const float4 b = *reinterpret_cast<const float4*>(bsm + 8192 + c);
		const float f0 = __bfloat162float(__float2bfloat16(b.x * pw[j].x));
		const float f1 = __bfloat162float(__float2bfloat16(b.y * pw[j].y));
		const float f2 = __bfloat162float(__float2bfloat16(b.z * pw[j].z));
		const float f3 = __bfloat162float(__float2bfloat16(b.w * pw[j].w));
		p.x += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
		as[j] = make_float4(al[j].x * sv.x, al[j].y * sv.y, al[j].z * sv.z, al[j].w * sv.w);
		bf[j] = make_float4(be[j].x * f0, be[j].y * f1, be[j].z * f2, be[j].w * f3);
		p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;
		p.z += as[j].x * bf[j].x + as[j].y * bf[j].y + as[j].z * bf[j].z + as[j].w * bf[j].w;
		p.w += bf[j].x * bf[j].x + bf[j].y * bf[j].y + bf[j].z * bf[j].z + bf[j].w * bf[j].w;
	}
	const float4 S = block_sum4<16>(p, part, &bc);
	const float r = rsq_n(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 nw = *reinterpret_cast<const float4*>(next_w + c);
		float4 n;
		n.x = as[j].x + bf[j].x * r;
		n.y = as[j].y + bf[j].y * r;
		n.z = as[j].z + bf[j].z * r;
		n.w = as[j].w + bf[j].w * r;
		*reinterpret_cast<float4*>(stream_out + (int64_t)t * 8192 + c) = n;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(hidden_out + (int64_t)t * 8192 + c) = o;
	}
}

// attn_boundary_tma_kernel with a BF16 attention input.
__global__ void __launch_bounds__(512) attn_boundary_tma16_kernel(
	const __nv_bfloat16* __restrict__ acc, const float* __restrict__ stream, const float* __restrict__ alpha,
	const float* __restrict__ beta, const float* __restrict__ gain, float* __restrict__ s1_out,
	__nv_bfloat16* __restrict__ h_out) {
"""

_CS7 = r"""
	extern __shared__ __align__(128) float bsm[];
	__shared__ __align__(8) uint64_t bar[2];
	__shared__ float4 part[16];
	__shared__ float4 bc;
	pdl_trigger();
	const int t = blockIdx.x;
	if (threadIdx.x == 0) {
		bnd_mbar_init(&bar[0], 1);
		bnd_mbar_init(&bar[1], 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		bnd_mbar_expect(&bar[0], 32768);
		bnd_g2s(bsm, stream + (int64_t)t * 8192, 32768, &bar[0]);
	}
	__syncthreads();
	pdl_wait();
	if (threadIdx.x == 0) {
		bnd_mbar_expect(&bar[1], 16384);
		bnd_g2s(bsm + 8192, acc + (int64_t)t * 8192, 16384, &bar[1]);
	}
"""

_CS8 = r"""
	float4 al[4], be[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		al[j] = *reinterpret_cast<const float4*>(alpha + c);
		be[j] = *reinterpret_cast<const float4*>(beta + c);
	}
	bnd_mbar_wait(&bar[0], 0);
	bnd_mbar_wait(&bar[1], 0);
"""

_CS9 = r"""
	float4 as[4], ba[4];
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 sv = *reinterpret_cast<const float4*>(bsm + c);
		const uint2 araw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(bsm + 8192) + c);
		const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&araw.x));
		const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&araw.y));
		const float4 a = make_float4(a01.x, a01.y, a23.x, a23.y);
		p.x += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
		as[j] = make_float4(al[j].x * sv.x, al[j].y * sv.y, al[j].z * sv.z, al[j].w * sv.w);
		ba[j] = make_float4(be[j].x * a.x, be[j].y * a.y, be[j].z * a.z, be[j].w * a.w);
		p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;
		p.z += as[j].x * ba[j].x + as[j].y * ba[j].y + as[j].z * ba[j].z + as[j].w * ba[j].w;
		p.w += ba[j].x * ba[j].x + ba[j].y * ba[j].y + ba[j].z * ba[j].z + ba[j].w * ba[j].w;
	}
	const float4 S = block_sum4<16>(p, part, &bc);
"""

_CS10 = r"""
	const float r = rsq_n(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
"""

_CS11 = r"""
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 ga = *reinterpret_cast<const float4*>(gain + c);
		float4 n;
		n.x = as[j].x + ba[j].x * r;
		n.y = as[j].y + ba[j].y * r;
		n.z = as[j].z + ba[j].z * r;
		n.w = as[j].w + ba[j].w * r;
"""

_CS12 = r"""
		*reinterpret_cast<float4*>(s1_out + (int64_t)t * 8192 + c) = n;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * ga.x, n.y * r2 * ga.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * ga.z, n.w * r2 * ga.w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(h_out + (int64_t)t * 8192 + c) = o;
	}
}

// ffn_boundary_tma_kernel with a BF16 branch input.
__global__ void __launch_bounds__(512) ffn_boundary_tma16_kernel(
	const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream, const float* __restrict__ post_w,
	const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,
	float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out) {
"""

_CS13 = r"""
	extern __shared__ __align__(128) float bsm[];
	__shared__ __align__(8) uint64_t bar[1];
	__shared__ float4 part[16];
	__shared__ float4 bc;
	pdl_trigger();
	const int t = blockIdx.x;
	if (threadIdx.x == 0) {
		bnd_mbar_init(&bar[0], 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	pdl_wait();
	if (threadIdx.x == 0) {
		bnd_mbar_expect(&bar[0], 49152);
"""

_CS14 = r"""
		bnd_g2s(bsm, stream + (int64_t)t * 8192, 32768, &bar[0]);
"""

_CS15 = r"""
		bnd_g2s(bsm + 8192, branch + (int64_t)t * 8192, 16384, &bar[0]);
	}
	float4 al[4], be[4], pw[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		al[j] = *reinterpret_cast<const float4*>(alpha + c);
		be[j] = *reinterpret_cast<const float4*>(beta + c);
		pw[j] = *reinterpret_cast<const float4*>(post_w + c);
	}
	bnd_mbar_wait(&bar[0], 0);
"""

_CS16 = r"""
	float4 as[4], bf[4];
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 sv = *reinterpret_cast<const float4*>(bsm + c);
		const uint2 braw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(bsm + 8192) + c);
		const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.x));
		const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.y));
		const float4 b = make_float4(b01.x, b01.y, b23.x, b23.y);
		const float f0 = __bfloat162float(__float2bfloat16(b.x * pw[j].x));
		const float f1 = __bfloat162float(__float2bfloat16(b.y * pw[j].y));
		const float f2 = __bfloat162float(__float2bfloat16(b.z * pw[j].z));
		const float f3 = __bfloat162float(__float2bfloat16(b.w * pw[j].w));
		p.x += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
		as[j] = make_float4(al[j].x * sv.x, al[j].y * sv.y, al[j].z * sv.z, al[j].w * sv.w);
		bf[j] = make_float4(be[j].x * f0, be[j].y * f1, be[j].z * f2, be[j].w * f3);
		p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;
		p.z += as[j].x * bf[j].x + as[j].y * bf[j].y + as[j].z * bf[j].z + as[j].w * bf[j].w;
		p.w += bf[j].x * bf[j].x + bf[j].y * bf[j].y + bf[j].z * bf[j].z + bf[j].w * bf[j].w;
	}
	const float4 S = block_sum4<16>(p, part, &bc);
"""

_CS17 = r"""
	const float r = rsq_n(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
"""

_CS18 = r"""
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const float4 nw = *reinterpret_cast<const float4*>(next_w + c);
		float4 n;
		n.x = as[j].x + bf[j].x * r;
		n.y = as[j].y + bf[j].y * r;
		n.z = as[j].z + bf[j].z * r;
		n.w = as[j].w + bf[j].w * r;
		*reinterpret_cast<float4*>(stream_out + (int64_t)t * 8192 + c) = n;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(hidden_out + (int64_t)t * 8192 + c) = o;
	}
}
"""

_CS19 = r"""
// Router scores from logits and bias, then the top 8 expert ids and weights per token.
__global__ void __launch_bounds__(128) topk_kernel(float* __restrict__ rt, const float* __restrict__ bias,
	int* __restrict__ ids_out, float* __restrict__ w_out, int T,
	float mult, int zero, int ld, int summed, int* __restrict__ tkflag) {
	const int l = threadIdx.x & 31;
	if (tkflag != nullptr) pdl_trigger();
	float bsv[8];
#pragma unroll
	for (int j = 0; j < 8; ++j) bsv[j] = bias[l + 32 * j];
	pdl_wait();
	const int t = blockIdx.x * 4 + (threadIdx.x >> 5);
	if (t >= T) return;
	float* row = rt + (int64_t)t * ld;
	float sc[8], bs[8];
#pragma unroll
	for (int j = 0; j < 8; ++j) {
		const float lg = summed ? row[l + 32 * j] : row[l + 32 * j] + row[256 + l + 32 * j];
		const float s = sigmoidf_(lg * mult);
		sc[j] = s;
		bs[j] = s + bsv[j];
	}
	if (zero) {
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			row[l + 32 * j] = 0.f;
			if (!summed) row[256 + l + 32 * j] = 0.f;
		}
	}
	int sel_id = 0;
	float sel_s = 0.f, total = 0.f;
	unsigned taken_ = 0u;
#pragma unroll 1
	for (int k = 0; k < 8; ++k) {
		float best = -INFINITY, bsc_ = 0.f;
		int bj = 0;
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			const float cv_ = ((taken_ >> j) & 1u) ? -INFINITY : bs[j];
			if (cv_ > best) { best = cv_; bsc_ = sc[j]; bj = j; }
		}
		const unsigned ub_ = __float_as_uint(best);
		const unsigned key_ = ub_ ^ ((ub_ >> 31) ? 0xFFFFFFFFu : 0x80000000u);
		const unsigned mk_ = __reduce_max_sync(0xffffffffu, key_);
		const int bi = (int)__reduce_min_sync(0xffffffffu, key_ == mk_ ? (unsigned)(l + 32 * bj) : 0xFFFFFFFFu);
		const bool mine_ = (bi & 31) == l;
		float s = mine_ ? bsc_ : 0.f;
		taken_ |= mine_ ? (1u << bj) : 0u;
		s = __shfl_sync(0xffffffffu, s, bi & 31);
		total += s;
		if (l == k) { sel_id = bi; sel_s = s; }
	}
	if (l < 8) {
		ids_out[t * 8 + l] = sel_id;
		w_out[t * 8 + l] = sel_s / (total + 1e-15f);
	}
	if (tkflag != nullptr) {
		__syncwarp();
		if (l == 0) {
			__threadfence();
			if (atomicAdd(tkflag + 1, 1) == T - 1) {
				tkflag[1] = 0;
				__threadfence();
				atomicExch(tkflag, 1);
			}
		}
	}
}

// Pre-expert norm on a 4-CTA cluster per token, BF16 output.
__global__ void __launch_bounds__(256) pre_norm_cl_kernel(float* __restrict__ pool, const float* __restrict__ gain,
	__nv_bfloat16* __restrict__ x_out, int zero, int ld) {
	__shared__ float part[8], cells[1], bc[1];
	pdl_trigger();
	const int t = blockIdx.x >> 2, rank = blockIdx.x & 3;
	const int c = rank * 1024 + threadIdx.x * 4;
	const float4 ga = *reinterpret_cast<const float4*>(gain + c);
	pdl_wait();
	float* row = pool + (int64_t)t * ld;
	const float4 v = *reinterpret_cast<const float4*>(row + c);
	if (zero) *reinterpret_cast<float4*>(row + c) = make_float4(0.f, 0.f, 0.f, 0.f);
	const float ss = cluster_sum<8, 4>(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w, part, &cells[0], &bc[0]);
	const float r = rsq_n(ss * (1.f / 4096.f) + 1e-5f);
"""

_CS20 = r"""
	__nv_bfloat162 o0 = __floats2bfloat162_rn(v.x * r * ga.x, v.y * r * ga.y);
	__nv_bfloat162 o1 = __floats2bfloat162_rn(v.z * r * ga.z, v.w * r * ga.w);
	uint2 o;
	o.x = *reinterpret_cast<uint32_t*>(&o0);
	o.y = *reinterpret_cast<uint32_t*>(&o1);
	*reinterpret_cast<uint2*>(x_out + (int64_t)t * 4096 + c) = o;
	cluster_sync();
}
"""

_CS21 = r"""
// Pre-expert norm with one 512-thread CTA per token, BF16 output.
__global__ void __launch_bounds__(512) pre_norm_big_kernel(float* __restrict__ pool, const float* __restrict__ gain,
	__nv_bfloat16* __restrict__ x_out, int zero, int ld) {
	__shared__ float red[16];
	pdl_trigger();
	const int t = blockIdx.x;
	const int c0 = threadIdx.x * 4, c1 = 2048 + threadIdx.x * 4;
	const float4 g0 = *reinterpret_cast<const float4*>(gain + c0);
	const float4 g1 = *reinterpret_cast<const float4*>(gain + c1);
	pdl_wait();
	float* row = pool + (int64_t)t * ld;
	const float4 v0 = *reinterpret_cast<const float4*>(row + c0);
	const float4 v1 = *reinterpret_cast<const float4*>(row + c1);
	if (zero) {
		*reinterpret_cast<float4*>(row + c0) = make_float4(0.f, 0.f, 0.f, 0.f);
		*reinterpret_cast<float4*>(row + c1) = make_float4(0.f, 0.f, 0.f, 0.f);
	}
	const float ss = block_sum<16>(v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
		v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w, red);
	const float r = rsq_n(ss * (1.f / 4096.f) + 1e-5f);
	__nv_bfloat162 o0 = __floats2bfloat162_rn(v0.x * r * g0.x, v0.y * r * g0.y);
	__nv_bfloat162 o1 = __floats2bfloat162_rn(v0.z * r * g0.z, v0.w * r * g0.w);
	__nv_bfloat162 o2 = __floats2bfloat162_rn(v1.x * r * g1.x, v1.y * r * g1.y);
	__nv_bfloat162 o3 = __floats2bfloat162_rn(v1.z * r * g1.z, v1.w * r * g1.w);
	uint2 oa, ob;
	oa.x = *reinterpret_cast<uint32_t*>(&o0);
	oa.y = *reinterpret_cast<uint32_t*>(&o1);
	ob.x = *reinterpret_cast<uint32_t*>(&o2);
	ob.y = *reinterpret_cast<uint32_t*>(&o3);
	*reinterpret_cast<uint2*>(x_out + (int64_t)t * 4096 + c0) = oa;
	*reinterpret_cast<uint2*>(x_out + (int64_t)t * 4096 + c1) = ob;
}

template <int TPC>
DEV void cluster_sum_mt(float (&p)[TPC][4], float* part , float* cells ,
	float* gath , float* tot ) {
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
	for (int j = 0; j < TPC; ++j)
#pragma unroll
		for (int q = 0; q < 4; ++q) {
			const float x = warp_sum(p[j][q]);
			if (l == 0) part[(j * 4 + q) * 8 + w] = x;
		}
	__syncthreads();
	if (threadIdx.x < TPC * 4) {
		float x = 0.f;
#pragma unroll
		for (int i = 0; i < 8; ++i) x += part[threadIdx.x * 8 + i];
		cells[threadIdx.x] = x;
	}
	cluster_sync();
	if (threadIdx.x < TPC * 4 * 8) {
		const int r = threadIdx.x / (TPC * 4), c = threadIdx.x % (TPC * 4);
		gath[r * TPC * 4 + c] = dsmem_ld(&cells[c], r);
	}
	__syncthreads();
	if (threadIdx.x < TPC * 4) {
		float x = 0.f;
#pragma unroll
		for (int r = 0; r < 8; ++r) x += gath[r * TPC * 4 + threadIdx.x];
		tot[threadIdx.x] = x;
	}
	__syncthreads();
}

// Attention boundary for TPC tokens per 8-CTA cluster.
template <int TPC>
__global__ void __launch_bounds__(256) attn_boundary_mt_kernel(
	const float* __restrict__ acc, const float* __restrict__ stream, const float* __restrict__ alpha,
	const float* __restrict__ beta, const float* __restrict__ gain, float* __restrict__ s1_out,
	__nv_bfloat16* __restrict__ h_out, int T) {
	__shared__ float part[TPC * 4 * 8], cells[TPC * 4], gath[8 * TPC * 4], tot[TPC * 4];
	pdl_trigger();
	const int tok0 = (blockIdx.x >> 3) * TPC, rank = blockIdx.x & 7;
	const int c = rank * 1024 + threadIdx.x * 4;
	const float4 al = *reinterpret_cast<const float4*>(alpha + c);
	const float4 be = *reinterpret_cast<const float4*>(beta + c);
	const float4 ga = *reinterpret_cast<const float4*>(gain + c);
	float4 sv[TPC];
#pragma unroll
	for (int j = 0; j < TPC; ++j)
		sv[j] = tok0 + j < T ? *reinterpret_cast<const float4*>(stream + (int64_t)(tok0 + j) * 8192 + c)
			: make_float4(0.f, 0.f, 0.f, 0.f);
	pdl_wait();
	float4 av[TPC];
	float p[TPC][4];
#pragma unroll
	for (int j = 0; j < TPC; ++j) {
		av[j] = tok0 + j < T ? *reinterpret_cast<const float4*>(acc + (int64_t)(tok0 + j) * 8192 + c)
			: make_float4(0.f, 0.f, 0.f, 0.f);
		const float as0 = al.x * sv[j].x, as1 = al.y * sv[j].y, as2 = al.z * sv[j].z, as3 = al.w * sv[j].w;
		const float b0 = be.x * av[j].x, b1 = be.y * av[j].y, b2 = be.z * av[j].z, b3 = be.w * av[j].w;
		p[j][0] = av[j].x * av[j].x + av[j].y * av[j].y + av[j].z * av[j].z + av[j].w * av[j].w;
		p[j][1] = as0 * as0 + as1 * as1 + as2 * as2 + as3 * as3;
		p[j][2] = as0 * b0 + as1 * b1 + as2 * b2 + as3 * b3;
		p[j][3] = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
	}
	cluster_sum_mt<TPC>(p, part, cells, gath, tot);
#pragma unroll
	for (int j = 0; j < TPC; ++j) {
		const int t = tok0 + j;
		if (t >= T) break;
		const float r = rsq_n(tot[j * 4] * (1.f / 8192.f) + 1e-8f);
		const float ss2 = tot[j * 4 + 1] + 2.f * r * tot[j * 4 + 2] + r * r * tot[j * 4 + 3];
		const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
		float4 n;
		n.x = al.x * sv[j].x + be.x * av[j].x * r;
		n.y = al.y * sv[j].y + be.y * av[j].y * r;
		n.z = al.z * sv[j].z + be.z * av[j].z * r;
		n.w = al.w * sv[j].w + be.w * av[j].w * r;
		*reinterpret_cast<float4*>(s1_out + (int64_t)t * 8192 + c) = n;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * ga.x, n.y * r2 * ga.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * ga.z, n.w * r2 * ga.w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(h_out + (int64_t)t * 8192 + c) = o;
	}
	cluster_sync();
}

// FFN boundary for TPC tokens per 8-CTA cluster.
template <int TPC>
__global__ void __launch_bounds__(256) ffn_boundary_mt_kernel(
	const float* __restrict__ branch, const float* __restrict__ stream, const float* __restrict__ post_w,
	const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,
	float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out, int T) {
	__shared__ float part[TPC * 4 * 8], cells[TPC * 4], gath[8 * TPC * 4], tot[TPC * 4];
	pdl_trigger();
	const int tok0 = (blockIdx.x >> 3) * TPC, rank = blockIdx.x & 7;
	const int c = rank * 1024 + threadIdx.x * 4;
	const float4 al = *reinterpret_cast<const float4*>(alpha + c);
	const float4 be = *reinterpret_cast<const float4*>(beta + c);
	const float4 nw = *reinterpret_cast<const float4*>(next_w + c);
	const float4 pw = *reinterpret_cast<const float4*>(post_w + c);
	pdl_wait();
	float4 sv[TPC], fv[TPC];
	float p[TPC][4];
#pragma unroll
	for (int j = 0; j < TPC; ++j) {
		const bool ok = tok0 + j < T;
		sv[j] = ok ? *reinterpret_cast<const float4*>(stream + (int64_t)(tok0 + j) * 8192 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
		const float4 b = ok ? *reinterpret_cast<const float4*>(branch + (int64_t)(tok0 + j) * 8192 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
		fv[j].x = __bfloat162float(__float2bfloat16(b.x * pw.x));
		fv[j].y = __bfloat162float(__float2bfloat16(b.y * pw.y));
		fv[j].z = __bfloat162float(__float2bfloat16(b.z * pw.z));
		fv[j].w = __bfloat162float(__float2bfloat16(b.w * pw.w));
		const float as0 = al.x * sv[j].x, as1 = al.y * sv[j].y, as2 = al.z * sv[j].z, as3 = al.w * sv[j].w;
		const float b0 = be.x * fv[j].x, b1 = be.y * fv[j].y, b2 = be.z * fv[j].z, b3 = be.w * fv[j].w;
		p[j][0] = fv[j].x * fv[j].x + fv[j].y * fv[j].y + fv[j].z * fv[j].z + fv[j].w * fv[j].w;
		p[j][1] = as0 * as0 + as1 * as1 + as2 * as2 + as3 * as3;
		p[j][2] = as0 * b0 + as1 * b1 + as2 * b2 + as3 * b3;
		p[j][3] = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
	}
	cluster_sum_mt<TPC>(p, part, cells, gath, tot);
#pragma unroll
	for (int j = 0; j < TPC; ++j) {
		const int t = tok0 + j;
		if (t >= T) break;
		const float r = rsq_n(tot[j * 4] * (1.f / 8192.f) + 1e-8f);
		const float ss2 = tot[j * 4 + 1] + 2.f * r * tot[j * 4 + 2] + r * r * tot[j * 4 + 3];
		const float r2 = rsq_n(ss2 * (1.f / 8192.f) + 1e-5f);
		float4 n;
		n.x = al.x * sv[j].x + be.x * fv[j].x * r;
		n.y = al.y * sv[j].y + be.y * fv[j].y * r;
		n.z = al.z * sv[j].z + be.z * fv[j].z * r;
		n.w = al.w * sv[j].w + be.w * fv[j].w * r;
		*reinterpret_cast<float4*>(stream_out + (int64_t)t * 8192 + c) = n;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(hidden_out + (int64_t)t * 8192 + c) = o;
	}
	cluster_sync();
}

template <int MODE>
static void gemv_launch(const GemvArgs& a, int U) {
	const int klen = a.K / a.KS;
	const int smem = 8 * (klen + 8) * 2;
	const int grid = (a.N / a.RG) * a.KS;
	auto go = [&](auto kern) {
		const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
		TORCH_CHECK(e == cudaSuccess, "gemv smem attribute: ", cudaGetErrorString(e), " smem=", smem);
		launch_pdl(kern, dim3(grid), dim3(256), smem, a);
	};
	if constexpr (MODE == 0) {
		if (U == 8) go(gemv_kernel<8, MODE>);
		else if (U == 16) go(gemv_kernel<16, MODE>);
		else TORCH_CHECK(false, "gemv: this build has U 8/16 for mode 0");
	} else if constexpr (MODE == 4 || MODE == 5) {
		TORCH_CHECK(U == 8, "gemv_moe: this build has U 8");
		TORCH_CHECK(a.K == 4096 && a.RG == 128 && a.KS == 32 && a.N == 1024 && (MODE == 5 ? a.T <= 8 : a.T == 1), "gemv_moe cfg");
		{
			const cudaError_t e = cudaFuncSetAttribute(gemvm_kernel<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
			TORCH_CHECK(e == cudaSuccess, "gemv smem attribute: ", cudaGetErrorString(e), " smem=", smem);
			launch_pdl(gemvm_kernel<MODE>, dim3(grid), dim3(MODE == 4 ? 288 : 256), smem, a);
		}
	} else {
		TORCH_CHECK(false, "gemv: mode not built");
	}
}

void gemv_moe(torch::Tensor w, torch::Tensor Y, torch::Tensor ssq, torch::Tensor pos, torch::Tensor tw,
	torch::Tensor acc, int64_t T, int64_t N, int64_t K, int64_t RG, int64_t KS, int64_t U) {
	GemvArgs a;
	a.w = reinterpret_cast<const uint4*>(w.data_ptr());
	a.x = nullptr;
	a.gate = nullptr;
	a.acc = acc.data_ptr<float>();
	a.zero_ptr = nullptr;
	a.zero_n = 0;
	a.Y = Y.data_ptr<float>();
	a.ssq = ssq.data_ptr<float>();
	a.pos = pos.data_ptr<int>();
	a.tw = tw.data_ptr<float>();
	a.pf_n = (int)std::min<int64_t>(Y.size(0), ssq.numel());
	a.pf_tab = nullptr;
	a.T = T; a.N = N; a.K = K; a.RG = RG; a.KS = KS; a.prefetch = 0;
	if (T >= 2 && T <= 8 && 2 * (K / KS) <= 256 && N % 4 == 0 && (reinterpret_cast<uintptr_t>(a.acc) & 15) == 0) gemv_launch<5>(a, U);
	else gemv_launch<4>(a, U);
}

static const long long* g_gemv_pf_tab = nullptr;
static int g_gemv_pf_n = 0;

void gemv(torch::Tensor w, torch::Tensor x, torch::Tensor gate, torch::Tensor acc, torch::Tensor zero_buf,
	int64_t zero_n, int64_t T, int64_t N, int64_t K, int64_t RG, int64_t KS, int64_t U, int64_t mode,
	int64_t prefetch) {
	GemvArgs a;
	a.zero_ptr = zero_buf.data_ptr<float>();
	a.zero_n = (int)zero_n;
	a.Y = nullptr;
	a.ssq = nullptr;
	a.pos = nullptr;
	a.tw = nullptr;
	a.w = reinterpret_cast<const uint4*>(w.data_ptr());
	a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
	a.gate = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
	a.acc = acc.data_ptr<float>();
	a.T = T; a.N = N; a.K = K; a.RG = RG; a.KS = KS; a.prefetch = prefetch;
	a.pf_tab = g_gemv_pf_tab; a.pf_n = g_gemv_pf_n;
	g_gemv_pf_tab = nullptr; g_gemv_pf_n = 0;
	TORCH_CHECK(mode == 0, "gemv: this build has mode 0");
	gemv_launch<0>(a, U);
}

// Dense projection for NT tokens: one row group per warp, reduced like gemv_kernel.
template <int U, int NT>
__global__ void __launch_bounds__(256) gemvn_kernel(const GemvArgs a) {
	extern __shared__ __align__(16) unsigned char smem[];
	pdl_trigger();
	const int S = a.K >> 4, KSTEPS = S / a.KS;
	const int b = blockIdx.x, ks = b % a.KS, rg = b / a.KS;
	const int RT = a.RG >> 4;
	const int klen = KSTEPS * 16, kbase = ks * klen, ldx = klen + 8;
	const uint4* wslice = a.w + (int64_t)b * RT * KSTEPS * 32;
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const int rt = warp;
	const int steps = KSTEPS;
	const uint4* wp = wslice + ((int64_t)rt * KSTEPS) * 32 + lane;
	uint4 a0[U];
#pragma unroll
	for (int u = 0; u < U; ++u) a0[u] = u < steps ? ldg_nc(wp + u * 32) : make_uint4(0, 0, 0, 0);
	pdl_wait();
	if (a.zero_n) {
		const int per = (a.zero_n + gridDim.x - 1) / gridDim.x;
		for (int i = threadIdx.x; i < per; i += 256) {
			const int idx = b * per + i;
			if (idx < a.zero_n) a.zero_ptr[idx] = 0.f;
		}
	}
	__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
	{
		const int chunks = klen >> 3;
		for (int i = threadIdx.x; i < NT * 8 * chunks; i += 256) {
			const int t = i / chunks, c = (i - t * chunks) * 8;
			uint4 v = make_uint4(0, 0, 0, 0);
			if (t < a.T) v = *reinterpret_cast<const uint4*>(a.x + (int64_t)t * a.K + kbase + c);
			*reinterpret_cast<uint4*>(xs + t * ldx + c) = v;
		}
	}
	__syncthreads();
	const int g = lane >> 2, tq = lane & 3;
	float acc[NT][4];
#pragma unroll
	for (int j = 0; j < NT; ++j) { acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f; }
	const int kl0 = tq * 2;
#pragma unroll
	for (int u = 0; u < U; ++u) {
		if (u < steps) {
			const int kk = kl0 + u * 16;
#pragma unroll
			for (int j = 0; j < NT; ++j) {
				const uint32_t* xr = reinterpret_cast<const uint32_t*>(xs + (j * 8 + g) * ldx);
				mma16816(acc[j], a0[u], xr[kk >> 1], xr[(kk + 8) >> 1]);
			}
		}
	}
	for (int i = U; i < steps; i += U) {
		uint4 av[U];
#pragma unroll
		for (int u = 0; u < U; ++u) av[u] = ldg_nc(wp + (int64_t)(i + u) * 32);
#pragma unroll
		for (int u = 0; u < U; ++u) {
			const int kk = kl0 + (i + u) * 16;
#pragma unroll
			for (int j = 0; j < NT; ++j) {
				const uint32_t* xr = reinterpret_cast<const uint32_t*>(xs + (j * 8 + g) * ldx);
				mma16816(acc[j], av[u], xr[kk >> 1], xr[(kk + 8) >> 1]);
			}
		}
	}
	__syncthreads();
	float* st = reinterpret_cast<float*>(smem);
	constexpr int LS = 132;
	const int row = rt * 16 + g;
#pragma unroll
	for (int j = 0; j < NT; ++j) {
		const int n0 = j * 8 + tq * 2;
		st[n0 * LS + row] = acc[j][0];
		st[(n0 + 1) * LS + row] = acc[j][1];
		st[n0 * LS + row + 8] = acc[j][2];
		st[(n0 + 1) * LS + row + 8] = acc[j][3];
	}
	__syncthreads();
	for (int idx = threadIdx.x; idx < a.T * 32; idx += 256) {
		const int t = idx >> 5, r4 = (idx & 31) * 4;
		const float4 v = *reinterpret_cast<const float4*>(st + t * LS + r4);
		float* dst = a.acc + (int64_t)t * a.N + rg * 128 + r4;
		asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
	}
}

void gemvn(torch::Tensor w, torch::Tensor x, torch::Tensor acc, torch::Tensor zero_buf, int64_t zero_n, int64_t T,
	int64_t N, int64_t K, int64_t RG, int64_t KS, int64_t U) {
	GemvArgs a;
	a.zero_ptr = zero_buf.data_ptr<float>();
	a.zero_n = (int)zero_n;
	a.Y = nullptr; a.ssq = nullptr; a.pos = nullptr; a.tw = nullptr;
	a.w = reinterpret_cast<const uint4*>(w.data_ptr());
	a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
	a.gate = a.x;
	a.acc = acc.data_ptr<float>();
	a.T = T; a.N = N; a.K = K; a.RG = RG; a.KS = KS; a.prefetch = 0;
	a.pf_tab = nullptr; a.pf_n = 0;
	TORCH_CHECK(RG == 128 && T <= 32 && (K / 16) % KS == 0, "gemvn: needs RG 128 (one row tile per warp), T <= 32");
	const int klen = K / KS;
	const int NT = T <= 8 ? 1 : T <= 16 ? 2 : 4;
	const int smem = max(NT * 8 * (klen + 8) * 2, NT * 8 * 132 * 4);
	const int grid = (N / RG) * KS;
	auto go = [&](auto kern) {
		const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
		TORCH_CHECK(e == cudaSuccess, "gemv smem attribute: ", cudaGetErrorString(e), " smem=", smem);
		launch_pdl(kern, dim3(grid), dim3(256), smem, a);
	};
	TORCH_CHECK(U == 16, "gemvn: this build has U 16");
	if (NT == 1) go(gemvn_kernel<16, 1>); else if (NT == 2) go(gemvn_kernel<16, 2>); else go(gemvn_kernel<16, 4>);
}

void gemv_set_prefetch(torch::Tensor tab, int64_t n) {
	g_gemv_pf_tab = (const long long*)tab.data_ptr<int64_t>();
	g_gemv_pf_n = (int)n;
}

static int g_big_min = 1 << 30;
static int g_bnd_tma = 0;
static int g_ffn_min = 0;
void set_big_min(int64_t v) { g_big_min = (int)(v & 0xFFFFFF); g_bnd_tma = (int)((v >> 24) & 0xFF); g_ffn_min = (int)((v >> 32) & 0xFFFF); }

void attn_boundary(torch::Tensor acc, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
	torch::Tensor gain, torch::Tensor s1, torch::Tensor h, int64_t T, int64_t zero, torch::Tensor zbuf,
	int64_t zlen, torch::Tensor h32) {
	if (acc.scalar_type() == at::kBFloat16) {
		TORCH_CHECK(T >= g_big_min && g_bnd_tma && zero == 0 && zlen == 0, "attn_boundary: bf16 input needs the TMA path");
		static bool attr16 = false;
		if (!attr16) {
			const cudaError_t e = cudaFuncSetAttribute(attn_boundary_tma16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
			TORCH_CHECK(e == cudaSuccess, "boundary smem attribute: ", cudaGetErrorString(e));
			attr16 = true;
		}
		launch_pdl(attn_boundary_tma16_kernel, dim3(T), dim3(512), 65536,
			reinterpret_cast<const __nv_bfloat16*>(acc.data_ptr()),
			(const float*)stream.data_ptr<float>(), (const float*)alpha.data_ptr<float>(),
			(const float*)beta.data_ptr<float>(), (const float*)gain.data_ptr<float>(), s1.data_ptr<float>(),
			reinterpret_cast<__nv_bfloat16*>(h.data_ptr()));
		return;
	}
	if (T >= g_big_min && g_bnd_tma && zero == 0 && zlen == 0) {
		static bool attr = false;
		if (!attr) {
			const cudaError_t e = cudaFuncSetAttribute(attn_boundary_tma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
			TORCH_CHECK(e == cudaSuccess, "boundary smem attribute: ", cudaGetErrorString(e));
			attr = true;
		}
		launch_pdl(attn_boundary_tma_kernel, dim3(T), dim3(512), 65536, (const float*)acc.data_ptr<float>(),
			(const float*)stream.data_ptr<float>(), (const float*)alpha.data_ptr<float>(),
			(const float*)beta.data_ptr<float>(), (const float*)gain.data_ptr<float>(), s1.data_ptr<float>(),
			reinterpret_cast<__nv_bfloat16*>(h.data_ptr()));
		return;
	}
	if (T >= 17 && T <= 32) {
		launch_pdl_cluster(attn_boundary_cl4_kernel, dim3(T * 4), dim3(256), 4, acc.data_ptr<float>(),
			(const float*)stream.data_ptr<float>(), (const float*)alpha.data_ptr<float>(),
			(const float*)beta.data_ptr<float>(), (const float*)gain.data_ptr<float>(), s1.data_ptr<float>(),
			reinterpret_cast<__nv_bfloat16*>(h.data_ptr()), (int)zero, zbuf.data_ptr<float>(), (int)zlen);
		return;
	}
	if (T >= g_big_min) {
		launch_pdl(attn_boundary_big_kernel, dim3(T), dim3(512), 0, acc.data_ptr<float>(),
			(const float*)stream.data_ptr<float>(), (const float*)alpha.data_ptr<float>(),
			(const float*)beta.data_ptr<float>(), (const float*)gain.data_ptr<float>(), s1.data_ptr<float>(),
			reinterpret_cast<__nv_bfloat16*>(h.data_ptr()), (int)zero, zbuf.data_ptr<float>(), (int)zlen);
		return;
	}
	launch_pdl_cluster(attn_boundary_cl_kernel, dim3(T * 8), dim3(256), 8, acc.data_ptr<float>(),
		(const float*)stream.data_ptr<float>(), (const float*)alpha.data_ptr<float>(),
		(const float*)beta.data_ptr<float>(), (const float*)gain.data_ptr<float>(), s1.data_ptr<float>(),
		reinterpret_cast<__nv_bfloat16*>(h.data_ptr()), (int)zero, zbuf.data_ptr<float>(), (int)zlen,
		h32.numel() ? h32.data_ptr<float>() : nullptr);
}

void topk(torch::Tensor rt, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, int64_t T, double mult,
	int64_t zero, int64_t ld, int64_t summed, torch::Tensor tkflag) {
	launch_pdl(topk_kernel, dim3((T + 3) / 4), dim3(128), 0, rt.data_ptr<float>(), (const float*)bias.data_ptr<float>(),
		ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T, (float)mult, (int)zero, (int)ld, (int)summed,
		tkflag.numel() ? tkflag.data_ptr<int>() : nullptr);
}

void pre_norm(torch::Tensor pool, torch::Tensor gain, torch::Tensor x_out, int64_t T, int64_t zero, int64_t ld) {
	launch_pdl_cluster(pre_norm_cl_kernel, dim3(T * 4), dim3(256), 4, pool.data_ptr<float>(),
		(const float*)gain.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr()),
		(int)zero, (int)ld);
}

void pre_norm_big(torch::Tensor pool, torch::Tensor gain, torch::Tensor x_out, int64_t T, int64_t zero, int64_t ld) {
	launch_pdl(pre_norm_big_kernel, dim3(T), dim3(512), 0, pool.data_ptr<float>(), (const float*)gain.data_ptr<float>(),
		reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr()), (int)zero, (int)ld);
}

void ffn_boundary(torch::Tensor branch, int64_t width, torch::Tensor stream, torch::Tensor post_w,
	torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w, torch::Tensor stream_out,
	torch::Tensor hidden_out, int64_t T, int64_t zero, torch::Tensor zssq, torch::Tensor zpos) {
	if (branch.scalar_type() == at::kBFloat16) {
		TORCH_CHECK(T >= g_big_min && width == 8192 && zssq.numel() == 0 && g_bnd_tma && zero == 0,
			"ffn_boundary: bf16 input needs the TMA path");
		static bool attr16 = false;
		if (!attr16) {
			const cudaError_t e = cudaFuncSetAttribute(ffn_boundary_tma16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
			TORCH_CHECK(e == cudaSuccess, "boundary smem attribute: ", cudaGetErrorString(e));
			attr16 = true;
		}
		launch_pdl(ffn_boundary_tma16_kernel, dim3(T), dim3(512), 65536,
			reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()),
			(const float*)stream.data_ptr<float>(), (const float*)post_w.data_ptr<float>(),
			(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
			(const float*)next_w.data_ptr<float>(), stream_out.data_ptr<float>(),
			reinterpret_cast<__nv_bfloat16*>(hidden_out.data_ptr()));
		return;
	}
	if (T >= g_big_min && width == 8192 && zssq.numel() == 0 && g_bnd_tma && zero == 0) {
		static bool attr = false;
		if (!attr) {
			const cudaError_t e = cudaFuncSetAttribute(ffn_boundary_tma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
			TORCH_CHECK(e == cudaSuccess, "boundary smem attribute: ", cudaGetErrorString(e));
			attr = true;
		}
		launch_pdl(ffn_boundary_tma_kernel, dim3(T), dim3(512), 65536, (const float*)branch.data_ptr<float>(),
			(const float*)stream.data_ptr<float>(), (const float*)post_w.data_ptr<float>(),
			(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
			(const float*)next_w.data_ptr<float>(), stream_out.data_ptr<float>(),
			reinterpret_cast<__nv_bfloat16*>(hidden_out.data_ptr()));
		return;
	}
	if (T >= 9 && T <= 32 && width == 8192 && zssq.numel() == 0) {
		static bool utfco = false;
		if (!utfco) {
			const cudaError_t e = cudaFuncSetAttribute(ffn_boundary_cl4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
			TORCH_CHECK(e == cudaSuccess, "ffn boundary carveout: ", cudaGetErrorString(e));
			utfco = true;
		}
		launch_pdl_cluster(ffn_boundary_cl4_kernel, dim3(T * 4), dim3(256), 4, branch.data_ptr<float>(),
			(const float*)stream.data_ptr<float>(), (const float*)post_w.data_ptr<float>(),
			(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
			(const float*)next_w.data_ptr<float>(), stream_out.data_ptr<float>(),
			reinterpret_cast<__nv_bfloat16*>(hidden_out.data_ptr()), (int)zero);
		return;
	}
	if (T >= (g_ffn_min > g_big_min ? g_ffn_min : g_big_min) && width == 8192 && zssq.numel() == 0) {
		launch_pdl(ffn_boundary_big_kernel, dim3(T), dim3(512), 0, branch.data_ptr<float>(),
			(const float*)stream.data_ptr<float>(), (const float*)post_w.data_ptr<float>(),
			(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
			(const float*)next_w.data_ptr<float>(), stream_out.data_ptr<float>(),
			reinterpret_cast<__nv_bfloat16*>(hidden_out.data_ptr()), (int)zero);
		return;
	}
	if (width == 1024 && zero == 1 && zssq.numel() && zpos.numel()) {
		launch_pdl_cluster(ffn_small_kernel, dim3(T * 8), dim3(256), 8, branch.data_ptr<float>(),
			(const float*)stream.data_ptr<float>(), (const float*)post_w.data_ptr<float>(),
			(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
			(const float*)next_w.data_ptr<float>(), stream_out.data_ptr<float>(),
			reinterpret_cast<__nv_bfloat16*>(hidden_out.data_ptr()), zssq.data_ptr<float>(), (const int*)zpos.data_ptr<int>());
		return;
	}
	launch_pdl_cluster(ffn_boundary_cl_kernel, dim3(T * 8), dim3(256), 8, branch.data_ptr<float>(), (int)width,
		(const float*)stream.data_ptr<float>(), (const float*)post_w.data_ptr<float>(),
		(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
		(const float*)next_w.data_ptr<float>(), stream_out.data_ptr<float>(),
		reinterpret_cast<__nv_bfloat16*>(hidden_out.data_ptr()), (int)zero,
		zssq.numel() ? zssq.data_ptr<float>() : nullptr, zpos.numel() ? (const int*)zpos.data_ptr<int>() : nullptr);
}
"""

_CSu22 = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#define DEV __device__ __forceinline__
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

DEV float warp_sum(float v) {
#pragma unroll
	for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
	return v;
}

DEV float sigmoidf_(float x) { return 1.f / (1.f + expf(-x)); }
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
"""

_CSu23 = r"""
template <int NW>
DEV float4 block_sum4(float4 v, float4* part, float4* bcast) {
	v.x = warp_sum(v.x); v.y = warp_sum(v.y); v.z = warp_sum(v.z); v.w = warp_sum(v.w);
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	if (l == 0) part[w] = v;
	__syncthreads();
	if (w == 0) {
		float4 x = l < NW ? part[l] : make_float4(0.f, 0.f, 0.f, 0.f);
		x.x = warp_sum(x.x); x.y = warp_sum(x.y); x.z = warp_sum(x.z); x.w = warp_sum(x.w);
		if (l == 0) *bcast = x;
	}
	__syncthreads();
	return *bcast;
}

DEV void bnd_mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c) : "memory"); }

DEV void bnd_mbar_expect(uint64_t* b, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}

DEV void bnd_mbar_wait(uint64_t* b, int parity) {
	asm volatile("{\n .reg .pred p;\n BND_WAIT%=:\n mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra BND_WAIT%=;\n}"
		:: "r"(smem_u32(b)), "r"(parity) : "memory");
}

DEV void bnd_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
		:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

DEV void bnd_g2s_hint(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
		:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}

DEV void l2_disc(const void* p) { asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory"); }

DEV uint64_t pol_evict_last() {
	uint64_t r;
	asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(r));
	return r;
}

DEV uint64_t pol_evict_first() {
	uint64_t r;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(r));
	return r;
}

DEV void st_hint2u(void* p, uint2 v, uint64_t pol) {
	asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;" :: "l"(p), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
}

DEV void st_hint4(float* p, float4 v, uint64_t pol) {
	asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;"
		:: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
"""

_CSu24 = r"""
	TORCH_CHECK(e == cudaSuccess, "t256 cluster launch: ", cudaGetErrorString(e));
"""

_CSu25 = r"""
	TORCH_CHECK(e == cudaSuccess, "t256 pdl launch: ", cudaGetErrorString(e));
}

// Attention boundary for large T: BF16 input, half-precision stream output, optional L2 discard of consumed lines (flags).
__global__ void __launch_bounds__(512) attn_boundary_d_kernel(
	const __nv_bfloat16* __restrict__ acc, const float* __restrict__ stream, const float* __restrict__ alpha,
	const float* __restrict__ beta, const float* __restrict__ gain, __half* __restrict__ s1_out,
	__nv_bfloat16* __restrict__ h_out, const char* __restrict__ qkv, int qkv_lines, const char* __restrict__ attn,
	int attn_lines, const char* __restrict__ wsa, int wsa_lines, const char* __restrict__ wsb, int wsb_lines,
	int flags) {
"""

_CSu26 = r"""
	if (flags & 2) {
		const int q = (int)threadIdx.x - 128, r = (int)threadIdx.x - 256;
		if (q >= 0 && q < qkv_lines) l2_disc(qkv + ((int64_t)t * qkv_lines + q) * 128);
		if (r >= 0 && r < attn_lines) l2_disc(attn + ((int64_t)t * attn_lines + r) * 128);
	}
	if (flags & 256) {
		const int nl = wsa_lines + wsb_lines;
		for (int i = t * 512 + (int)threadIdx.x; i < nl; i += (int)gridDim.x * 512)
			l2_disc(i < wsa_lines ? wsa + (int64_t)i * 128 : wsb + (int64_t)(i - wsa_lines) * 128);
	}
"""

_CSu27 = r"""
	if ((flags & 1) && threadIdx.x < 128) l2_disc(reinterpret_cast<const char*>(acc + (int64_t)t * 8192) + threadIdx.x * 128);
"""

_CSu28 = r"""
	const float r = rsqrtf(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f);
	const uint64_t pol = pol_evict_last();
"""

_CSu29 = r"""
		const __half2 sh0 = __floats2half2_rn(n.x, n.y);
		const __half2 sh1 = __floats2half2_rn(n.z, n.w);
		uint2 sk;
		sk.x = *reinterpret_cast<const uint32_t*>(&sh0);
		sk.y = *reinterpret_cast<const uint32_t*>(&sh1);
		if (flags & 8) st_hint2u(s1_out + (int64_t)t * 8192 + c, sk, pol);
		else *reinterpret_cast<uint2*>(s1_out + (int64_t)t * 8192 + c) = sk;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * ga.x, n.y * r2 * ga.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * ga.z, n.w * r2 * ga.w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		if (flags & 128) st_hint2u(h_out + (int64_t)t * 8192 + c, o, pol);
		else *reinterpret_cast<uint2*>(h_out + (int64_t)t * 8192 + c) = o;
	}
}

// FFN boundary for large T: half-precision stream input, optional L2 discard of consumed lines (flags).
__global__ void __launch_bounds__(512) ffn_boundary_d_kernel(
	const __nv_bfloat16* __restrict__ branch, const __half* __restrict__ stream, const float* __restrict__ post_w,
	const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,
	float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out, const char* __restrict__ mo,
	int flags) {
"""

_CSu30 = r"""
		if (flags & 16) bnd_g2s_hint(bsm, stream + (int64_t)t * 8192, 16384, &bar[0], pol_evict_first());
		else bnd_g2s(bsm, stream + (int64_t)t * 8192, 16384, &bar[0]);
"""

_CSu31 = r"""
	if (flags & 32) {
		if (threadIdx.x < 128) l2_disc(reinterpret_cast<const char*>(stream + (int64_t)t * 8192) + threadIdx.x * 128);
		else if (threadIdx.x < 256) l2_disc(reinterpret_cast<const char*>(branch + (int64_t)t * 8192) + (threadIdx.x - 128) * 128);
	}
	if ((flags & 512) && threadIdx.x >= 448) l2_disc(mo + ((int64_t)t * 64 + (threadIdx.x - 448)) * 128);
"""

_CSu32 = r"""
	const float r = rsqrtf(S.x * (1.f / 8192.f) + 1e-8f);
	const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;
	const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f);
"""

_CSu33 = r"""
// Pre-expert norm for large T on a 4-CTA cluster, optional L2 discard (flags).
__global__ void __launch_bounds__(256) pre_norm_d_kernel(const float* __restrict__ pool, const float* __restrict__ gain,
	__nv_bfloat16* __restrict__ x_out, int ld,
	const char* __restrict__ hrows, int flags) {
	__shared__ float part[8], cells[1], bc[1];
	pdl_trigger();
	const int t = blockIdx.x >> 2, rank = blockIdx.x & 3;
	const int c = rank * 1024 + threadIdx.x * 4;
	const float4 ga = *reinterpret_cast<const float4*>(gain + c);
	pdl_wait();
	const float* row = pool + (int64_t)t * ld;
	const float4 v = *reinterpret_cast<const float4*>(row + c);
	if ((flags & 4) && threadIdx.x >= 224) l2_disc(hrows + (int64_t)t * 16384 + rank * 4096 + (threadIdx.x - 224) * 128);
	const float ss = cluster_sum<8, 4>(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w, part, &cells[0], &bc[0]);
	if ((flags & 4) && threadIdx.x < 32) l2_disc(reinterpret_cast<const char*>(row + rank * 1024) + threadIdx.x * 128);
	const float r = rsqrtf(ss * (1.f / 4096.f) + 1e-5f);
"""

_CSu34 = r"""
// Pre-expert norm for large T with one 256-thread CTA per token, optional L2 discard (flags).
__global__ void __launch_bounds__(256) pre_norm_t_kernel(const float* __restrict__ pool, const float* __restrict__ gain,
	__nv_bfloat16* __restrict__ x_out, int ld,
	const char* __restrict__ hrows, int flags) {
	__shared__ float red[8];
	pdl_trigger();
	const int t = blockIdx.x;
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	float4 ga[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) ga[j] = *reinterpret_cast<const float4*>(gain + (j * 256 + threadIdx.x) * 4);
	pdl_wait();
	const float* row = pool + (int64_t)t * ld;
	if ((flags & 4) && threadIdx.x >= 128) l2_disc(hrows + (int64_t)t * 16384 + (threadIdx.x - 128) * 128);
	float4 v[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) v[j] = *reinterpret_cast<const float4*>(row + (j * 256 + threadIdx.x) * 4);
	float ss = 0.f;
#pragma unroll
	for (int j = 0; j < 4; ++j) ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
	ss = warp_sum(ss);
	if (l == 0) red[w] = ss;
	__syncthreads();
	if ((flags & 4) && threadIdx.x < 128) l2_disc(reinterpret_cast<const char*>(row) + threadIdx.x * 128);
	float tot = 0.f;
#pragma unroll
	for (int i = 0; i < 8; ++i) tot += red[i];
	const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 256 + threadIdx.x) * 4;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(v[j].x * r * ga[j].x, v[j].y * r * ga[j].y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(v[j].z * r * ga[j].z, v[j].w * r * ga[j].w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(x_out + (int64_t)t * 4096 + c) = o;
	}
}

#define TK_CAS(a, b) do { if (!(tk_k[a] > tk_k[b] || (tk_k[a] == tk_k[b] && tk_i[a] < tk_i[b]))) { \
	const unsigned tk0_ = tk_k[a]; tk_k[a] = tk_k[b]; tk_k[b] = tk0_; const int tk1_ = tk_i[a]; tk_i[a] = tk_i[b]; \
	tk_i[b] = tk1_; const float tk2_ = tk_v[a]; tk_v[a] = tk_v[b]; tk_v[b] = tk2_; } } while (0)

// Pre-expert norm plus router top-k in one kernel: warp 8 reads the router logits and writes expert ids and weights.
__global__ void __launch_bounds__(288) pre_norm_tk_kernel(const float* __restrict__ pool, const float* __restrict__ gain,
	__nv_bfloat16* __restrict__ x_out, int ld,
	const char* __restrict__ hrows, int flags,
	const float* __restrict__ bias, int* __restrict__ ids_out,
	float* __restrict__ w_out, float mult) {
	__shared__ float red[8];
	pdl_trigger();
	const int t = blockIdx.x;
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	if (w == 8) {
		float bsv[8];
#pragma unroll
		for (int j = 0; j < 8; ++j) bsv[j] = bias[l + 32 * j];
		pdl_wait();
		const float* rrow = pool + (int64_t)t * ld + 4096;
		float lga[8], lgb[8];
#pragma unroll
		for (int j = 0; j < 8; ++j) { lga[j] = rrow[l + 32 * j]; lgb[j] = rrow[256 + l + 32 * j]; }
		asm volatile("bar.arrive 3, 288;" ::: "memory");
		float sc[8], bs[8];
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			const float lg = lga[j] + lgb[j];
			const float s = sigmoidf_(lg * mult);
			sc[j] = s;
			bs[j] = s + bsv[j];
		}
		__syncwarp();
		if ((flags & 4) && l < 16) l2_disc(reinterpret_cast<const char*>(rrow) + l * 128);
		unsigned tk_k[8];
		int tk_i[8];
		float tk_v[8];
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			const unsigned ub_ = __float_as_uint(bs[j]);
			tk_k[j] = ub_ ^ ((ub_ >> 31) ? 0xFFFFFFFFu : 0x80000000u);
			tk_i[j] = l + 32 * j;
			tk_v[j] = sc[j];
		}
		TK_CAS(0, 1); TK_CAS(2, 3); TK_CAS(4, 5); TK_CAS(6, 7);
		TK_CAS(0, 2); TK_CAS(1, 3); TK_CAS(4, 6); TK_CAS(5, 7);
		TK_CAS(1, 2); TK_CAS(5, 6); TK_CAS(0, 4); TK_CAS(3, 7);
		TK_CAS(1, 5); TK_CAS(2, 6);
		TK_CAS(1, 4); TK_CAS(3, 6);
		TK_CAS(2, 4); TK_CAS(3, 5);
		TK_CAS(3, 4);
		int sel_id = 0;
		float sel_s = 0.f, total = 0.f;
#pragma unroll
		for (int k = 0; k < 8; ++k) {
			const unsigned mk_ = __reduce_max_sync(0xffffffffu, tk_k[0]);
			const int bi = (int)__reduce_min_sync(0xffffffffu, tk_k[0] == mk_ ? (unsigned)tk_i[0] : 0xFFFFFFFFu);
			const bool mine_ = tk_i[0] == bi;
			const float s = __shfl_sync(0xffffffffu, mine_ ? tk_v[0] : 0.f, bi & 31);
			total += s;
			if (l == k) { sel_id = bi; sel_s = s; }
			if (mine_) {
#pragma unroll
				for (int j = 0; j < 7; ++j) { tk_k[j] = tk_k[j + 1]; tk_i[j] = tk_i[j + 1]; tk_v[j] = tk_v[j + 1]; }
				tk_k[7] = 0u; tk_i[7] = 0x7fffffff; tk_v[7] = 0.f;
			}
		}
		if (l < 8) {
			ids_out[t * 8 + l] = sel_id;
			w_out[t * 8 + l] = sel_s / (total + 1e-15f);
		}
		return;
	}
	pdl_wait();
	asm volatile("bar.sync 3, 288;" ::: "memory");
	float4 ga[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) ga[j] = __ldcg(reinterpret_cast<const float4*>(gain + (j * 256 + threadIdx.x) * 4));
	const float* row = pool + (int64_t)t * ld;
	if ((flags & 4) && threadIdx.x >= 128) l2_disc(hrows + (int64_t)t * 16384 + (threadIdx.x - 128) * 128);
	float4 v[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) v[j] = *reinterpret_cast<const float4*>(row + (j * 256 + threadIdx.x) * 4);
	float ss = 0.f;
#pragma unroll
	for (int j = 0; j < 4; ++j) ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
	ss = warp_sum(ss);
	if (l == 0) red[w] = ss;
	asm volatile("bar.sync 1, 256;" ::: "memory");
	if ((flags & 4) && threadIdx.x < 128) l2_disc(reinterpret_cast<const char*>(row) + threadIdx.x * 128);
	float tot = 0.f;
#pragma unroll
	for (int i = 0; i < 8; ++i) tot += red[i];
	const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 256 + threadIdx.x) * 4;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(v[j].x * r * ga[j].x, v[j].y * r * ga[j].y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(v[j].z * r * ga[j].z, v[j].w * r * ga[j].w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(x_out + (int64_t)t * 4096 + c) = o;
	}
}

// pre_norm_tk_kernel that also assigns expert slots and writes the sorted expert input rows.
__global__ void __launch_bounds__(288) pre_norm_tks_kernel(const float* __restrict__ pool, const float* __restrict__ gain,
	__nv_bfloat16* __restrict__ x_out, int ld,
	const char* __restrict__ hrows, int flags,
	const float* __restrict__ bias, int* __restrict__ ids_out,
	float* __restrict__ w_out, float mult,
	int* __restrict__ cbase, int tkoff, int tkarr,
	int* __restrict__ pos_out,
	__nv_bfloat16* __restrict__ xs, int pcapx, int capx,
	const int* __restrict__ ls_ptr) {
	__shared__ float red[8];
	__shared__ int spos[8];
	pdl_trigger();
	const int t = blockIdx.x;
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	if (w == 8) {
		float bsv[8];
#pragma unroll
		for (int j = 0; j < 8; ++j) bsv[j] = bias[l + 32 * j];
		const int lsv = ls_ptr[0];
		int* const tkcnt = cbase + tkoff + ((tkarr >= 0 && __ldcg(cbase + tkarr) != 0) ? 32 : 0);
		pdl_wait();
		const float* rrow = pool + (int64_t)t * ld + 4096;
		float lga[8], lgb[8];
#pragma unroll
		for (int j = 0; j < 8; ++j) { lga[j] = rrow[l + 32 * j]; lgb[j] = rrow[256 + l + 32 * j]; }
		asm volatile("bar.arrive 3, 288;" ::: "memory");
		float sc[8], bs[8];
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			const float lg = lga[j] + lgb[j];
			const float s = sigmoidf_(lg * mult);
			sc[j] = s;
			bs[j] = s + bsv[j];
		}
		__syncwarp();
		if ((flags & 4) && l < 16) l2_disc(reinterpret_cast<const char*>(rrow) + l * 128);
		unsigned tk_k[8];
		int tk_i[8];
		float tk_v[8];
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			const unsigned ub_ = __float_as_uint(bs[j]);
			tk_k[j] = ub_ ^ ((ub_ >> 31) ? 0xFFFFFFFFu : 0x80000000u);
			tk_i[j] = l + 32 * j;
			tk_v[j] = sc[j];
		}
		TK_CAS(0, 1); TK_CAS(2, 3); TK_CAS(4, 5); TK_CAS(6, 7);
		TK_CAS(0, 2); TK_CAS(1, 3); TK_CAS(4, 6); TK_CAS(5, 7);
		TK_CAS(1, 2); TK_CAS(5, 6); TK_CAS(0, 4); TK_CAS(3, 7);
		TK_CAS(1, 5); TK_CAS(2, 6);
		TK_CAS(1, 4); TK_CAS(3, 6);
		TK_CAS(2, 4); TK_CAS(3, 5);
		TK_CAS(3, 4);
		int sel_id = 0;
		float sel_s = 0.f, total = 0.f;
#pragma unroll
		for (int k = 0; k < 8; ++k) {
			const unsigned mk_ = __reduce_max_sync(0xffffffffu, tk_k[0]);
			const int bi = (int)__reduce_min_sync(0xffffffffu, tk_k[0] == mk_ ? (unsigned)tk_i[0] : 0xFFFFFFFFu);
			const bool mine_ = tk_i[0] == bi;
			const float s = __shfl_sync(0xffffffffu, mine_ ? tk_v[0] : 0.f, bi & 31);
			total += s;
			if (l == k) { sel_id = bi; sel_s = s; }
			if (mine_) {
#pragma unroll
				for (int j = 0; j < 7; ++j) { tk_k[j] = tk_k[j + 1]; tk_i[j] = tk_i[j + 1]; tk_v[j] = tk_v[j + 1]; }
				tk_k[7] = 0u; tk_i[7] = 0x7fffffff; tk_v[7] = 0.f;
			}
		}
		{
			const unsigned nlm_ = __ballot_sync(0xffffffffu, l < 8 && ((sel_id - lsv) & 255) >= 32);
			if (l == 8 && nlm_) atomicAdd(cbase + 129, __popc(nlm_));
		}
		if (l < 8) {
			ids_out[t * 8 + l] = sel_id;
			w_out[t * 8 + l] = sel_s / (total + 1e-15f);
			const int v = (sel_id - lsv) & 255;
			const int pp = v < 32 ? ((v << 16) | atomicAdd(tkcnt + v, 1)) : -1;
			pos_out[t * 8 + l] = pp;
			spos[l] = pp;
		}
		asm volatile("bar.arrive 2, 288;" ::: "memory");
		return;
	}
	pdl_wait();
	asm volatile("bar.sync 3, 288;" ::: "memory");
	float4 ga[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) ga[j] = __ldcg(reinterpret_cast<const float4*>(gain + (j * 256 + threadIdx.x) * 4));
	const float* row = pool + (int64_t)t * ld;
	if ((flags & 4) && threadIdx.x >= 128) l2_disc(hrows + (int64_t)t * 16384 + (threadIdx.x - 128) * 128);
	float4 v[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) v[j] = *reinterpret_cast<const float4*>(row + (j * 256 + threadIdx.x) * 4);
	float ss = 0.f;
#pragma unroll
	for (int j = 0; j < 4; ++j) ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
	ss = warp_sum(ss);
	if (l == 0) red[w] = ss;
	asm volatile("bar.sync 1, 256;" ::: "memory");
	if ((flags & 4) && threadIdx.x < 128) l2_disc(reinterpret_cast<const char*>(row) + threadIdx.x * 128);
	float tot = 0.f;
#pragma unroll
	for (int i = 0; i < 8; ++i) tot += red[i];
	const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
	uint2 ov[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 256 + threadIdx.x) * 4;
		__nv_bfloat162 o0 = __floats2bfloat162_rn(v[j].x * r * ga[j].x, v[j].y * r * ga[j].y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(v[j].z * r * ga[j].z, v[j].w * r * ga[j].w);
		uint2 o;
		o.x = *reinterpret_cast<uint32_t*>(&o0);
		o.y = *reinterpret_cast<uint32_t*>(&o1);
		ov[j] = o;
		(void)c;
	}
	const uint64_t xpol = pol_evict_last();
	asm volatile("bar.sync 2, 288;" ::: "memory");
#pragma unroll 1
	for (int k = 0; k < 8; ++k) {
		const int pp = spos[k];
		if (pp < 0) continue;
		const int pos = (pp >> 16) * capx + (pp & 0xFFFF);
#pragma unroll
		for (int j = 0; j < 4; ++j) {
			const int c = (j * 256 + threadIdx.x) * 4;
			st_hint2u(xs + ((((size_t)(c >> 8) * ((size_t)pcapx >> 3) + (size_t)(pos >> 3)) * 32 + (size_t)(((c >> 6) & 3) * 8 + (pos & 7))) * 64)
				+ ((((c >> 3) & 7) ^ (pos & 7)) << 3) + (c & 4), ov[j], xpol);
		}
	}
}

// L2 prefetch of a weight buffer and of rows of a second buffer, then wait on the previous kernel.
__global__ void __launch_bounds__(32) prefetch_wp_kernel(const char* __restrict__ a, long long abytes,
	const char* __restrict__ b, int brows, long long bstride,
	int bpre) {
	const long long na = (abytes + 16383) / 16384;
	const long long n = na + (bpre > 0 ? (long long)brows : 0ll);
	for (long long i = (long long)blockIdx.x * 32 + threadIdx.x; i < n; i += (long long)gridDim.x * 32) {
		if (i < na) {
			const long long off = i * 16384;
			const long long len = abytes - off < 16384 ? abytes - off : 16384;
			asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(a + off), "r"((unsigned)(len & ~15ll)) : "memory");
		} else {
			asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(b + (i - na) * bstride), "r"((unsigned)bpre) : "memory");
		}
	}
	pdl_wait();
}

static bool al128(const torch::Tensor& t) { return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 127) == 0; }

void t256_attn_boundary(torch::Tensor acc, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
	torch::Tensor gain, torch::Tensor s1, torch::Tensor h, int64_t T, torch::Tensor qkv,
	torch::Tensor attn, torch::Tensor wsa, torch::Tensor wsb, int64_t flags) {
	TORCH_CHECK(acc.scalar_type() == at::kBFloat16 && acc.size(1) == 8192 && acc.is_contiguous());
	TORCH_CHECK(s1.element_size() == 2 && s1.scalar_type() != at::kBFloat16 && s1.is_contiguous(), "t256_attn_boundary: s1 fp16");
	static bool attr = false;
	if (!attr) {
		const cudaError_t e = cudaFuncSetAttribute(attn_boundary_d_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
		TORCH_CHECK(e == cudaSuccess, "t256 boundary smem attribute: ", cudaGetErrorString(e));
		attr = true;
	}
	int f = (int)flags;
	if (!al128(acc)) f &= ~1;
	const int64_t qrow = qkv.numel() ? qkv.stride(0) * qkv.element_size() : 0;
	const int64_t arow = attn.numel() ? attn.stride(0) * attn.element_size() : 0;
	if (!qkv.numel() || !attn.numel() || !qkv.is_contiguous() || !attn.is_contiguous() || !al128(qkv) || !al128(attn) ||
		qrow % 128 || arow % 128 || qrow / 128 > 128 || arow / 128 > 256 || qkv.size(0) < T || attn.size(0) < T)
		f &= ~2;
	const int64_t wab = wsa.numel() * wsa.element_size(), wbb = wsb.numel() * wsb.element_size();
	if (!wsa.numel() || !al128(wsa) || !wsa.is_contiguous() || wab % 128 || wab / 128 > (1ll << 30) ||
		(wsb.numel() && (!al128(wsb) || !wsb.is_contiguous() || wbb % 128 || wbb / 128 > (1ll << 30))))
		f &= ~256;
	launch_pdl(attn_boundary_d_kernel, dim3(T), dim3(512), 65536,
		reinterpret_cast<const __nv_bfloat16*>(acc.data_ptr()), (const float*)stream.data_ptr<float>(),
		(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
		(const float*)gain.data_ptr<float>(), reinterpret_cast<__half*>(s1.data_ptr()), reinterpret_cast<__nv_bfloat16*>(h.data_ptr()),
		(f & 2) ? (const char*)qkv.data_ptr() : (const char*)nullptr, (int)(qrow / 128),
		(f & 2) ? (const char*)attn.data_ptr() : (const char*)nullptr, (int)(arow / 128),
		(f & 256) ? (const char*)wsa.data_ptr() : (const char*)nullptr, (f & 256) ? (int)(wab / 128) : 0,
		(f & 256) && wsb.numel() ? (const char*)wsb.data_ptr() : (const char*)nullptr,
		(f & 256) ? (int)(wbb / 128) : 0, f);
}

void t256_ffn_boundary(torch::Tensor branch, torch::Tensor stream, torch::Tensor post_w, torch::Tensor alpha,
	torch::Tensor beta, torch::Tensor next_w, torch::Tensor stream_out, torch::Tensor hidden_out,
	int64_t T, torch::Tensor mo, int64_t flags) {
	TORCH_CHECK(branch.scalar_type() == at::kBFloat16 && branch.size(1) == 8192 && branch.is_contiguous());
	TORCH_CHECK(stream.element_size() == 2 && stream.scalar_type() != at::kBFloat16 && stream.is_contiguous(), "t256_ffn_boundary: s1 fp16");
	static bool attr = false;
	if (!attr) {
		const cudaError_t e = cudaFuncSetAttribute(ffn_boundary_d_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
		TORCH_CHECK(e == cudaSuccess, "t256 boundary smem attribute: ", cudaGetErrorString(e));
		attr = true;
	}
	int f = (int)flags;
	if (!al128(branch) || !al128(stream) || !stream.is_contiguous()) f &= ~32;
	if (!mo.numel() || !al128(mo) || !mo.is_contiguous() || mo.scalar_type() != at::kBFloat16 || mo.dim() != 2 ||
		mo.size(0) < T || mo.size(1) != 4096)
		f &= ~512;
	launch_pdl(ffn_boundary_d_kernel, dim3(T), dim3(512), 65536, reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()),
		reinterpret_cast<const __half*>(stream.data_ptr()), (const float*)post_w.data_ptr<float>(),
		(const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
		(const float*)next_w.data_ptr<float>(), stream_out.data_ptr<float>(),
		reinterpret_cast<__nv_bfloat16*>(hidden_out.data_ptr()),
		(f & 512) ? (const char*)mo.data_ptr() : (const char*)nullptr, f);
}

void t256_pre_norm(torch::Tensor pool, torch::Tensor gain, torch::Tensor x_out, int64_t T, int64_t ld, torch::Tensor h,
	int64_t flags) {
	int f = (int)flags;
	if (!al128(pool) || (ld * 4) % 128 || !al128(h) || !h.is_contiguous() || h.size(1) != 8192 ||
		h.scalar_type() != at::kBFloat16)
		f &= ~4;
	if (f & 1024)
		launch_pdl(pre_norm_t_kernel, dim3(T), dim3(256), 0, (const float*)pool.data_ptr<float>(),
			(const float*)gain.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr()), (int)ld,
			(const char*)h.data_ptr(), f);
	else
		launch_pdl_cluster(pre_norm_d_kernel, dim3(T * 4), dim3(256), 4, (const float*)pool.data_ptr<float>(),
			(const float*)gain.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr()), (int)ld,
			(const char*)h.data_ptr(), f);
}

void t256_pre_norm_tk(torch::Tensor pool, torch::Tensor gain, torch::Tensor x_out, int64_t T, int64_t ld, torch::Tensor h,
	torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, double mult, int64_t flags) {
	TORCH_CHECK(pool.scalar_type() == at::kFloat && ld >= 4608 && pool.size(0) >= T && pool.stride(0) == ld &&
		pool.stride(1) == 1 && (reinterpret_cast<uintptr_t>(pool.data_ptr()) & 15) == 0 && ld % 4 == 0,
		"t256_pre_norm_tk: pool [T, >= 4608] fp32, 16-B rows");
	TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.numel() == 256 && ids.scalar_type() == at::kInt &&
		wts.scalar_type() == at::kFloat && ids.is_contiguous() && wts.is_contiguous() && ids.numel() >= T * 8 &&
		wts.numel() >= T * 8, "t256_pre_norm_tk: router bias / ids / weights");
	int f = (int)flags;
	if (!al128(pool) || (ld * 4) % 128 || !al128(h) || !h.is_contiguous() || h.size(1) != 8192 ||
		h.scalar_type() != at::kBFloat16)
		f &= ~4;
	launch_pdl(pre_norm_tk_kernel, dim3(T), dim3(288), 0, (const float*)pool.data_ptr<float>(),
		(const float*)gain.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr()), (int)ld,
		(const char*)h.data_ptr(), f, (const float*)bias.data_ptr<float>(), ids.data_ptr<int>(),
		wts.data_ptr<float>(), (float)mult);
}

void t256_pre_norm_tks(torch::Tensor pool, torch::Tensor gain, int64_t T, int64_t ld, torch::Tensor h,
	torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, double mult, int64_t flags,
	torch::Tensor counters, torch::Tensor pos, torch::Tensor xs, torch::Tensor ls, int64_t px) {
	TORCH_CHECK(pool.scalar_type() == at::kFloat && ld >= 4608 && pool.size(0) >= T && pool.stride(0) == ld &&
		pool.stride(1) == 1 && (reinterpret_cast<uintptr_t>(pool.data_ptr()) & 15) == 0 && ld % 4 == 0,
		"t256_pre_norm_tks: pool [T, >= 4608] fp32, 16-B rows");
	TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.numel() == 256 && ids.scalar_type() == at::kInt &&
		wts.scalar_type() == at::kFloat && ids.is_contiguous() && wts.is_contiguous() && ids.numel() >= T * 8 &&
		wts.numel() >= T * 8, "t256_pre_norm_tks: router bias / ids / weights");
	const int64_t capx = (T + 7) & ~7ll;
	TORCH_CHECK(T >= 1 && T <= 65535 && counters.scalar_type() == at::kInt && counters.is_contiguous() &&
		counters.numel() >= (px ? 192 : 96) && pos.scalar_type() == at::kInt && pos.is_contiguous() && pos.numel() >= T * 8 &&
		xs.scalar_type() == at::kBFloat16 && xs.is_contiguous() && xs.dim() == 3 && xs.size(0) == 64 &&
		xs.size(2) == 64 && xs.size(1) >= 32 * capx && ls.scalar_type() == at::kInt && ls.numel() >= 1,
		"t256_pre_norm_tks: counters / pos_of_pair / xs expert regions / local_start");
	int f = (int)flags;
	if (!al128(pool) || (ld * 4) % 128 || !al128(h) || !h.is_contiguous() || h.size(1) != 8192 ||
		h.scalar_type() != at::kBFloat16)
		f &= ~4;
	launch_pdl(pre_norm_tks_kernel, dim3(T), dim3(288), 0, (const float*)pool.data_ptr<float>(),
		(const float*)gain.data_ptr<float>(), (__nv_bfloat16*)nullptr, (int)ld,
		(const char*)h.data_ptr(), f, (const float*)bias.data_ptr<float>(), ids.data_ptr<int>(),
		wts.data_ptr<float>(), (float)mult, counters.data_ptr<int>(), px ? 160 : 64, -1, pos.data_ptr<int>(),
		reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), (int)xs.size(1), (int)capx,
		(const int*)ls.data_ptr<int>());
}

void t256_prefetch_wp(torch::Tensor a, torch::Tensor b, int64_t bpre, int64_t ctas) {
	TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && b.dim() == 2);
	TORCH_CHECK((reinterpret_cast<uintptr_t>(a.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(b.data_ptr()) & 15) == 0);
	const int64_t rowb = b.size(1) * b.element_size();
	TORCH_CHECK(rowb % 16 == 0);
	const int pre = (int)(std::min<int64_t>(bpre, rowb) & ~15ll);
	launch_pdl(prefetch_wp_kernel, dim3((int)ctas), dim3(32), 0, (const char*)a.data_ptr(),
		(long long)(a.numel() * a.element_size()), (const char*)b.data_ptr(), (int)b.size(0), (long long)rowb, pre);
}
"""

# Main extension: GEMV, attention and FFN boundary, router, top-k and pre-norm kernels.
CUDA_SRC = _CS0 + _CS1 + _CS2 + _CS3 + _CS4 + _CS5 + _CS6 + _CS7 + _CS8 + _CS9 + _CS10 + _CS11 + _CS12 + _CS13 + _CS14 + _CS15 + _CS16 + _CS17 + _CS18 + _CS19 + _CS20 + _CS21
CPP_SRC = r"""
void gemvn(torch::Tensor w, torch::Tensor x, torch::Tensor acc, torch::Tensor zero_buf, int64_t zero_n, int64_t T, int64_t N, int64_t K, int64_t RG, int64_t KS, int64_t U);

void gemv(torch::Tensor w, torch::Tensor x, torch::Tensor gate, torch::Tensor acc, torch::Tensor zero_buf,
	int64_t zero_n, int64_t T, int64_t N, int64_t K, int64_t RG, int64_t KS, int64_t U, int64_t mode,
	int64_t prefetch);

void gemv_set_prefetch(torch::Tensor tab, int64_t n);

void attn_boundary(torch::Tensor acc, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
	torch::Tensor gain, torch::Tensor s1, torch::Tensor h, int64_t T, int64_t zero, torch::Tensor zbuf,
	int64_t zlen, torch::Tensor h32);

void router_f32(torch::Tensor w, torch::Tensor h, torch::Tensor out, int64_t T);
void set_big_min(int64_t v);

void gemv_moe(torch::Tensor w, torch::Tensor Y, torch::Tensor ssq, torch::Tensor pos, torch::Tensor tw,
	torch::Tensor acc, int64_t T, int64_t N, int64_t K, int64_t RG, int64_t KS, int64_t U);

void topk(torch::Tensor rt, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, int64_t T, double mult,
	int64_t zero, int64_t ld, int64_t summed, torch::Tensor tkflag);

void pre_norm(torch::Tensor pool, torch::Tensor gain, torch::Tensor x_out, int64_t T, int64_t zero, int64_t ld);
void pre_norm_big(torch::Tensor pool, torch::Tensor gain, torch::Tensor x_out, int64_t T, int64_t zero, int64_t ld);

void ffn_boundary(torch::Tensor branch, int64_t width, torch::Tensor stream, torch::Tensor post_w,
	torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w, torch::Tensor stream_out,
	torch::Tensor hidden_out, int64_t T, int64_t zero, torch::Tensor zssq, torch::Tensor zpos);
"""

ATTN_FLAGS = 7
SW1 = 1
_SW1_PROF = None
VERIFY_FULL = "ws2"
VERIFY_SL = "ws2"

# Attention kernels: decode (L = 1), verify (L > 1), flat and single-token window paths.
ATTN3_CUDA = r"""
#define SW13_F 0
#define SW13_S 0
#define SW13_C 0
#define SW13_L 0
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <type_traits>
#include <math.h>
#include <stdexcept>
#include <string>
namespace cg = cooperative_groups;
#define DEV __device__ __forceinline__
#define MU 8
#define DMU 8
#define PROF_MARK(k) do { } while (0)
#define PROF_C(k) do { } while (0)
#define PROF_V(k, v) do { } while (0)
#define PCLK() 0ll
#define PT(k) do { } while (0)
#define PTG(k) do { } while (0)
#define PTF(k) do { } while (0)
#define FLAG_QKV_F32 1
#define FLAG_Q_HP 2
#define WS2S 8
#define FLAG_PDL 4
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

struct Params {
	const void* qkv;
	const long long* cache_loc;
	const int* seq_lens;
	const int* page_table;
	uint8_t* k_cache;
	uint8_t* v_cache;
	const float* k_scale;
	const float* v_scale;
	const float* inv_freq;
	__nv_bfloat16* out;
	float* ws_o;
	float* ws_lse;
	int* counters;
	unsigned long long* prof;
	int B, L, Hq, Hkv, page_size, max_pages, window, nsplit, cl, rope, flags, ps_lg;
	unsigned ps_m, l_m, ns_m;
	int ps_s, l_s, ns_s;
	float sm_scale;
};

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV int mdiv(int n, unsigned m, int s) { return (int)((__umulhi((unsigned)n, m) + (unsigned)n) >> s); }
DEV int pg_div(const Params& p, int n) { return mdiv(n, p.ps_m, p.ps_s); }
DEV void sts_u32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v)); }
DEV uint64_t mkdesc(uint32_t lo, uint32_t hi) { return ((uint64_t)hi << 32) | lo; }

DEV void cp_async16(uint32_t dst, const void* src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}

DEV void cp_async4(uint32_t dst, const void* src, bool valid) {
	int sz = valid ? 4 : 0;
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(sz));
}

DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

DEV void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

DEV void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

DEV void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
	asm volatile(
		"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
	uint32_t r;
	asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
	return r;
}

DEV void f8x4_f16(uint32_t r, uint32_t& lo, uint32_t& hi) {
	asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2; cvt.rn.f16x2.e4m3x2 %0, l; cvt.rn.f16x2.e4m3x2 %1, h; }"
		: "=r"(lo), "=r"(hi) : "r"(r));
}

DEV uint32_t pack_fp8x4(float x0, float x1, float x2, float x3) {
	uint16_t lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x1), "f"(x0));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x3), "f"(x2));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}

DEV uint32_t pack_h2(float lo, float hi) {
	__half2 h = __floats2half2_rn(lo, hi);
	return *reinterpret_cast<uint32_t*>(&h);
}

DEV uint32_t movm(uint32_t x) {
	uint32_t r;
	asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
	return r;
}

DEV float ex2(float x) {
	float r;
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
	return r;
}

template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <int N> DEV void fence_regs(float* r) {
#pragma unroll
	for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}

template <int N> DEV void fence_u32(uint32_t* r) {
#pragma unroll
	for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}

DEV uint64_t gmma_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t swz) {
	uint64_t d = 0;
	d |= (uint64_t)((saddr & 0x3FFFFu) >> 4);
	d |= (uint64_t)((lbo & 0x3FFFFu) >> 4) << 16;
	d |= (uint64_t)((sbo & 0x3FFFFu) >> 4) << 32;
	d |= (uint64_t)swz << 62;
	return d;
}

DEV void wgmma72x2(float* d, const uint32_t* a, const uint32_t* b, uint64_t desc0, uint64_t desc1) {
	asm volatile(
		"{\n"
		"wgmma.fence.sync.aligned;\n"
		"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
		"{%36,%37,%38,%39}, %44, 1, 1, 1;\n"
		"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
		"{%40,%41,%42,%43}, %45, 1, 1, 1;\n"
		"wgmma.commit_group.sync.aligned;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
		"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
		"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
		"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
		"+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
		"l"(desc0), "l"(desc1)
		: "memory");
}

DEV void wgmma64x2_ss(float* d, uint64_t da0, uint64_t db0, uint64_t da1, uint64_t db1, int scale_d) {
	asm volatile(
		"{\n.reg .pred p;\nsetp.ne.b32 p, %36, 0;\n"
		"wgmma.fence.sync.aligned;\n"
		"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
		"%32, %33, p, 1, 1;\n"
		"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
		"%34, %35, 1, 1, 1;\n"
		"wgmma.commit_group.sync.aligned;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
		"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
		"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
		"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
		: "l"(da0), "l"(db0), "l"(da1), "l"(db1), "r"(scale_d)
		: "memory");
}

DEV void mbar_init(uint64_t* b, int count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count) : "memory");
}

DEV void mbar_arrive(uint64_t* b) {
	asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(smem_u32(b)) : "memory");
}

DEV void cp_async_mbar_arrive(uint64_t* b) {
	asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(b)) : "memory");
}

DEV void mbar_wait(uint64_t* b, int parity) {
	const uint32_t a = smem_u32(b);
	uint32_t ok = 0;
	do {
		asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }"
			: "=r"(ok) : "r"(a), "r"(parity) : "memory");
	} while (!ok);
}

DEV void mbar_wait_u(uint32_t a, int parity) {
	uint32_t ok = 0;
	do {
		asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }"
			: "=r"(ok) : "r"(a), "r"(parity) : "memory");
	} while (!ok);
}

DEV void mbar_arrive_u(uint32_t a) {
	asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(a) : "memory");
}

template <int N> DEV void reg_dealloc() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> DEV void reg_alloc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }
DEV float bf2f(uint32_t u, int hi) { return __uint_as_float(hi ? (u & 0xffff0000u) : (u << 16)); }

DEV uint4 ldg_nc16(const void* p) {
	uint4 r;
	asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
	return r;
}

template <int R>
struct ProLoad {
	uint4 u[R], u2[R];
	long long crow[R];
};

template <int THREADS, int R>
DEV void prologue_load(const Params& p, int b, int hp, bool write, int qtok, ProLoad<R>& pl, int nqtok = 1) {
	const int tid = threadIdx.x, sub = tid & 7, grp = tid >> 3;
	constexpr int GROUPS = THREADS / 8;
	const int L = p.L, nq = qtok >= 0 ? 16 * nqtok : L * 16, nkv = L * 2, total = nq + 2 * nkv;
	const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
#pragma unroll
	for (int i = 0; i < R; ++i) {
		const int task = grp + i * GROUPS;
		pl.crow[i] = 0;
		pl.u[i] = make_uint4(0, 0, 0, 0);
		pl.u2[i] = make_uint4(0, 0, 0, 0);
		if (task < total) {
			int j, kind, idx;
			if (task < nq) { kind = 0; j = (qtok >= 0 ? qtok : 0) + (task >> 4); idx = task & 15; }
			else if (task < nq + nkv) { kind = 1; j = (task - nq) >> 1; idx = (task - nq) & 1; }
			else { kind = 2; j = (task - nq - nkv) >> 1; idx = (task - nq - nkv) & 1; }
			const int col = kind == 0 ? (hp * 16 + idx) * 64
				: (kind == 1 ? p.Hq * 64 + (hp * 2 + idx) * 64 : p.Hq * 64 + p.Hkv * 64 + (hp * 2 + idx) * 64);
			const size_t el = (size_t)(b * L + j) * stride + col + sub * 8;
			if (p.flags & FLAG_QKV_F32) {
				pl.u[i] = ldg_nc16((const float*)p.qkv + el);
				pl.u2[i] = ldg_nc16((const float*)p.qkv + el + 4);
			} else {
				pl.u[i] = ldg_nc16((const __nv_bfloat16*)p.qkv + el);
			}
			if (kind != 0 && write) pl.crow[i] = p.cache_loc[b * L + j];
		}
	}
}

DEV void ats_sc(float ang, float* sv, float* cv) {
	const float kq = rintf(ang * 0.15915493667125702f);
	float rr = fmaf(-kq, 6.25f, ang);
	rr = fmaf(-kq, 0.03318530693650246f, rr);
	rr = fmaf(-kq, 2.430837753308879e-10f, rr);
	__sincosf(rr, sv, cv);
}

template <int THREADS>
DEV void rope_table(const Params& p, int p0, float invf, float* rope_s) {
	if (!p.rope) return;
#pragma unroll 1
	for (int i = threadIdx.x; i < p.L * 32; i += THREADS) {
		const int j = i >> 5, f = i & 31;
		const float ang = (float)(p0 + j) * invf;
		float sn, cs;
		sincosf(ang, &sn, &cs);
		rope_s[j * 64 + f] = cs;
		rope_s[j * 64 + 32 + f] = sn;
	}
}

template <int THREADS, int R, bool QF16>
DEV void prologue_compute(const Params& p, int hp, bool write, int qtok, const ProLoad<R>& pl, const float* rope_s,
	float ksc, float vsc, uint8_t* q_s, uint8_t* qlo_s, uint8_t* knew_s, uint8_t* vnew_s,
	int nqtok = 1) {
	const int tid = threadIdx.x, sub = tid & 7, grp = tid >> 3;
	constexpr int GROUPS = THREADS / 8;
	const unsigned mask = 0xFFu << ((tid & 31) & ~7);
	const int L = p.L, nq = qtok >= 0 ? 16 * nqtok : L * 16, nkv = L * 2, total = nq + 2 * nkv;
	float x[R][8], ss[R];
#pragma unroll
	for (int i = 0; i < R; ++i) {
		if (p.flags & FLAG_QKV_F32) {
			x[i][0] = __uint_as_float(pl.u[i].x); x[i][1] = __uint_as_float(pl.u[i].y); x[i][2] = __uint_as_float(pl.u[i].z);
			x[i][3] = __uint_as_float(pl.u[i].w); x[i][4] = __uint_as_float(pl.u2[i].x); x[i][5] = __uint_as_float(pl.u2[i].y);
			x[i][6] = __uint_as_float(pl.u2[i].z); x[i][7] = __uint_as_float(pl.u2[i].w);
		} else {
			x[i][0] = bf2f(pl.u[i].x, 0); x[i][1] = bf2f(pl.u[i].x, 1); x[i][2] = bf2f(pl.u[i].y, 0); x[i][3] = bf2f(pl.u[i].y, 1);
			x[i][4] = bf2f(pl.u[i].z, 0); x[i][5] = bf2f(pl.u[i].z, 1); x[i][6] = bf2f(pl.u[i].w, 0); x[i][7] = bf2f(pl.u[i].w, 1);
		}
		float s = 0.f;
#pragma unroll
		for (int k = 0; k < 8; ++k) s += x[i][k] * x[i][k];
		ss[i] = s;
	}
#pragma unroll
	for (int o = 1; o < 8; o <<= 1)
#pragma unroll
		for (int i = 0; i < R; ++i) ss[i] += __shfl_xor_sync(mask, ss[i], o);
#pragma unroll
	for (int i = 0; i < R; ++i) {
		const int task = grp + i * GROUPS;
		if (task >= total) continue;
		int j, kind, idx;
		if (task < nq) { kind = 0; j = (qtok >= 0 ? qtok : 0) + (task >> 4); idx = task & 15; }
		else if (task < nq + nkv) { kind = 1; j = (task - nq) >> 1; idx = (task - nq) & 1; }
		else { kind = 2; j = (task - nq - nkv) >> 1; idx = (task - nq - nkv) & 1; }
		float* xv = x[i];
		if (kind != 2) {
			const float r = rsqrtf(ss[i] * (1.f / 64.f) + 1e-5f);
#pragma unroll
			for (int k = 0; k < 8; ++k) xv[k] *= r;
			if (p.rope) {
				const float4 c4 = *(const float4*)(rope_s + j * 64 + sub * 4);
				const float4 s4 = *(const float4*)(rope_s + j * 64 + 32 + sub * 4);
				const float cs[4] = {c4.x, c4.y, c4.z, c4.w}, sn[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
				for (int k = 0; k < 4; ++k) {
					const float e = xv[2 * k], o = xv[2 * k + 1];
					xv[2 * k] = e * cs[k] - o * sn[k];
					xv[2 * k + 1] = e * sn[k] + o * cs[k];
				}
			}
		}
		if (kind != 0) {
			const float sc = kind == 1 ? ksc : vsc;
			const uint32_t sb = __float_as_uint(sc);
			if ((sb & 0x807fffffu) == 0u && ((sb >> 23) - 1u) < 253u) {
				const float rs = 1.f / sc;
#pragma unroll
				for (int k = 0; k < 8; ++k) xv[k] *= rs;
			} else {
#pragma unroll
				for (int k = 0; k < 8; ++k) xv[k] = xv[k] / sc;
			}
		}
		if (kind == 0 && QF16) {
			uint4 qh;
			qh.x = pack_h2(xv[0], xv[1]); qh.y = pack_h2(xv[2], xv[3]); qh.z = pack_h2(xv[4], xv[5]); qh.w = pack_h2(xv[6], xv[7]);
			*(uint4*)(q_s + task * 128 + sub * 16) = qh;
			continue;
		}
		uint2 pk;
		pk.x = pack_fp8x4(xv[0], xv[1], xv[2], xv[3]);
		pk.y = pack_fp8x4(xv[4], xv[5], xv[6], xv[7]);
		const int qr = j * 8 + (idx & 7);
		const uint32_t qoff = (idx >> 3) * 4096 + qr * 64 + ((((sub >> 1) ^ ((qr >> 1) & 3))) << 4) + (sub & 1) * 8;
		uint8_t* dst = kind == 0 ? q_s + qoff : (kind == 1 ? knew_s : vnew_s) + j * 128 + idx * 64 + sub * 8;
		*(uint2*)dst = pk;
		if (kind == 0 && (p.flags & FLAG_Q_HP)) {
			uint32_t h0, h1, h2, h3;
			f8x4_f16(pk.x, h0, h1);
			f8x4_f16(pk.y, h2, h3);
			const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0)), f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
			const float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&h2)), f3 = __half22float2(*reinterpret_cast<__half2*>(&h3));
			uint2 lo;
			lo.x = pack_fp8x4(xv[0] - f0.x, xv[1] - f0.y, xv[2] - f1.x, xv[3] - f1.y);
			lo.y = pack_fp8x4(xv[4] - f2.x, xv[5] - f2.y, xv[6] - f3.x, xv[7] - f3.y);
			*(uint2*)(qlo_s + qoff) = lo;
		}
		if (kind != 0 && write) {
			uint8_t* gdst = (kind == 1 ? p.k_cache : p.v_cache) + (size_t)pl.crow[i] * (p.Hkv * 64) + (hp * 2 + idx) * 64 + sub * 8;
			*(uint2*)gdst = pk;
		}
	}
}

template <int THREADS, int R, bool QF16>
DEV void prologue_compute_r(const Params& p, int hp, bool write, int qtok, const ProLoad<R>& pl, const float* rope_s,
	float ksc, float vsc, uint8_t* q_s, uint8_t* qlo_s, uint8_t* knew_s, uint8_t* vnew_s,
	int nqtok = 1) {
	const int tid = threadIdx.x, sub = tid & 7, grp = tid >> 3;
	constexpr int GROUPS = THREADS / 8;
	const unsigned mask = 0xFFu << ((tid & 31) & ~7);
	const int L = p.L, nq = qtok >= 0 ? 16 * nqtok : L * 16, nkv = L * 2, total = nq + 2 * nkv;
#pragma unroll 1
	for (int i = 0; i < R; ++i) {
		const int task = grp + i * GROUPS;
		if (task >= total) break;
		uint4 u = pl.u[0], u2 = pl.u2[0];
		long long crow = pl.crow[0];
#pragma unroll
		for (int j = 1; j < R; ++j)
			if (i == j) { u = pl.u[j]; u2 = pl.u2[j]; crow = pl.crow[j]; }
		float xv[8];
		if (p.flags & FLAG_QKV_F32) {
			xv[0] = __uint_as_float(u.x); xv[1] = __uint_as_float(u.y); xv[2] = __uint_as_float(u.z); xv[3] = __uint_as_float(u.w);
			xv[4] = __uint_as_float(u2.x); xv[5] = __uint_as_float(u2.y); xv[6] = __uint_as_float(u2.z); xv[7] = __uint_as_float(u2.w);
		} else {
			xv[0] = bf2f(u.x, 0); xv[1] = bf2f(u.x, 1); xv[2] = bf2f(u.y, 0); xv[3] = bf2f(u.y, 1);
			xv[4] = bf2f(u.z, 0); xv[5] = bf2f(u.z, 1); xv[6] = bf2f(u.w, 0); xv[7] = bf2f(u.w, 1);
		}
		float ss = 0.f;
#pragma unroll
		for (int k = 0; k < 8; ++k) ss += xv[k] * xv[k];
		ss += __shfl_xor_sync(mask, ss, 1);
		ss += __shfl_xor_sync(mask, ss, 2);
		ss += __shfl_xor_sync(mask, ss, 4);
		int j, kind, idx;
		if (task < nq) { kind = 0; j = (qtok >= 0 ? qtok : 0) + (task >> 4); idx = task & 15; }
		else if (task < nq + nkv) { kind = 1; j = (task - nq) >> 1; idx = (task - nq) & 1; }
		else { kind = 2; j = (task - nq - nkv) >> 1; idx = (task - nq - nkv) & 1; }
		if (kind != 2) {
			const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
			for (int k = 0; k < 8; ++k) xv[k] *= r;
			if (p.rope) {
				const float4 c4 = *(const float4*)(rope_s + j * 64 + sub * 4);
				const float4 s4 = *(const float4*)(rope_s + j * 64 + 32 + sub * 4);
				const float cs[4] = {c4.x, c4.y, c4.z, c4.w}, sn[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
				for (int k = 0; k < 4; ++k) {
					const float e = xv[2 * k], o = xv[2 * k + 1];
					xv[2 * k] = e * cs[k] - o * sn[k];
					xv[2 * k + 1] = e * sn[k] + o * cs[k];
				}
			}
		}
		if (kind != 0) {
			const float sc = kind == 1 ? ksc : vsc;
			const uint32_t sb = __float_as_uint(sc);
			if ((sb & 0x807fffffu) == 0u && ((sb >> 23) - 1u) < 253u) {
				const float rs = 1.f / sc;
#pragma unroll
				for (int k = 0; k < 8; ++k) xv[k] *= rs;
			} else {
#pragma unroll
				for (int k = 0; k < 8; ++k) xv[k] = xv[k] / sc;
			}
		}
		if (kind == 0 && QF16) {
			uint4 qh;
			qh.x = pack_h2(xv[0], xv[1]); qh.y = pack_h2(xv[2], xv[3]); qh.z = pack_h2(xv[4], xv[5]); qh.w = pack_h2(xv[6], xv[7]);
			*(uint4*)(q_s + task * 128 + sub * 16) = qh;
			continue;
		}
		uint2 pk;
		pk.x = pack_fp8x4(xv[0], xv[1], xv[2], xv[3]);
		pk.y = pack_fp8x4(xv[4], xv[5], xv[6], xv[7]);
		const int qr = j * 8 + (idx & 7);
		const uint32_t qoff = (idx >> 3) * 4096 + qr * 64 + ((((sub >> 1) ^ ((qr >> 1) & 3))) << 4) + (sub & 1) * 8;
		uint8_t* dst = kind == 0 ? q_s + qoff : (kind == 1 ? knew_s : vnew_s) + j * 128 + idx * 64 + sub * 8;
		*(uint2*)dst = pk;
		if (kind == 0 && (p.flags & FLAG_Q_HP)) {
			uint32_t h0, h1, h2, h3;
			f8x4_f16(pk.x, h0, h1);
			f8x4_f16(pk.y, h2, h3);
			const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0)), f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
			const float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&h2)), f3 = __half22float2(*reinterpret_cast<__half2*>(&h3));
			uint2 lo;
			lo.x = pack_fp8x4(xv[0] - f0.x, xv[1] - f0.y, xv[2] - f1.x, xv[3] - f1.y);
			lo.y = pack_fp8x4(xv[4] - f2.x, xv[5] - f2.y, xv[6] - f3.x, xv[7] - f3.y);
			*(uint2*)(qlo_s + qoff) = lo;
		}
		if (kind != 0 && write) {
			uint8_t* gdst = (kind == 1 ? p.k_cache : p.v_cache) + (size_t)crow * (p.Hkv * 64) + (hp * 2 + idx) * 64 + sub * 8;
			*(uint2*)gdst = pk;
		}
	}
}

template <int THREADS, int ROWS>
DEV void preload_gate(const Params& p, int b, int hp, int q, int CL, int tok0, uint8_t* gate_s, int gcap) {
	const int RPC = ROWS >> (31 - __clz(CL));
	const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
	const int rowb = 128 << f32, cpr = rowb >> 4;
	if (gate_s == nullptr || RPC * rowb > gcap) return;
	const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
#pragma unroll 1
	for (int c = threadIdx.x; c < RPC * cpr; c += THREADS) {
		const int rr = c >> (3 + f32), ch = c & (cpr - 1);
		const int r = q * RPC + rr;
		const int tok = tok0 + (r >> 4);
		if (tok < p.L) {
			const size_t gel = (size_t)(b * p.L + tok) * stride + (p.Hq + 2 * p.Hkv) * 64 + (hp * 16 + (r & 15)) * 64;
			cp_async16(smem_u32(gate_s + rr * rowb + ch * 16), (const uint8_t*)p.qkv + gel * (2 << f32) + ch * 16);
		}
	}
}

DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }

DEV uint32_t mapa_u32(uint32_t a, int rank) {
	uint32_t r;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
	return r;
}

DEV void st_async4(uint32_t a, float4 v, uint32_t bar) {
	asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
		:: "r"(a), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)),
		"r"(__float_as_uint(v.w)), "r"(bar) : "memory");
}

DEV void st_async1(uint32_t a, float v, uint32_t bar) {
	asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
		:: "r"(a), "r"(__float_as_uint(v)), "r"(bar) : "memory");
}

DEV void mbar_expect(uint64_t* b, uint32_t bytes) {
	asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}

DEV void mbar_wait_cl(uint64_t* b, int parity) {
	const uint32_t a = smem_u32(b);
	uint32_t ok = 0;
	do {
		asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }"
			: "=r"(ok) : "r"(a), "r"(parity) : "memory");
	} while (!ok);
}

DEV void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }

DEV float4 ld_dsm4(uint32_t a) {
	float4 v;
	asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
	return v;
}

DEV float ld_dsm(uint32_t a) {
	float v;
	asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a));
	return v;
}

DEV void finalize4(const Params& p, int b, int hp, int r, int c, float4 v, float vsc, const uint8_t* grow, bool ok) {
	v.x *= vsc; v.y *= vsc; v.z *= vsc; v.w *= vsc;
	float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
	ss += __shfl_xor_sync(0xffffffffu, ss, 1);
	ss += __shfl_xor_sync(0xffffffffu, ss, 2);
	ss += __shfl_xor_sync(0xffffffffu, ss, 4);
	ss += __shfl_xor_sync(0xffffffffu, ss, 8);
	if (!ok) return;
	const int tok = r >> 4, qh = hp * 16 + (r & 15);
	const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
	float g[4];
	if (p.flags & FLAG_QKV_F32) {
		const float4 gf = *(const float4*)(grow + c * 16);
		g[0] = gf.x; g[1] = gf.y; g[2] = gf.z; g[3] = gf.w;
	} else {
		const uint2 gu = *(const uint2*)(grow + c * 8);
		g[0] = bf2f(gu.x, 0); g[1] = bf2f(gu.x, 1); g[2] = bf2f(gu.y, 0); g[3] = bf2f(gu.y, 1);
	}
	const float y0 = __fdividef(v.x * rn, 1.f + __expf(-g[0]));
	const float y1 = __fdividef(v.y * rn, 1.f + __expf(-g[1]));
	const float y2 = __fdividef(v.z * rn, 1.f + __expf(-g[2]));
	const float y3 = __fdividef(v.w * rn, 1.f + __expf(-g[3]));
	__nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1), o23 = __floats2bfloat162_rn(y2, y3);
	uint2 st;
	st.x = *reinterpret_cast<uint32_t*>(&o01);
	st.y = *reinterpret_cast<uint32_t*>(&o23);
	*(uint2*)(p.out + (size_t)(b * p.L + tok) * (p.Hq * 64) + qh * 64 + 4 * c) = st;
}

DEV void combine_dsm(uint32_t po, uint32_t pls, int r, int c, int CL, float4& a, float& lse) {
	float mx = -INFINITY, sum = 0.f;
	a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
	for (int s0 = 0; s0 < CL; s0 += 8) {
		float4 v[8];
		float lv[8];
#pragma unroll
		for (int u = 0; u < 8; ++u) {
			const int s = s0 + u < CL ? s0 + u : s0;
			v[u] = ld_dsm4(mapa_u32(po, s) + (r * 16 + c) * 16);
			lv[u] = s0 + u < CL ? ld_dsm(mapa_u32(pls, s) + r * 4) : -INFINITY;
		}
		float bm = mx;
#pragma unroll
		for (int u = 0; u < 8; ++u) bm = fmaxf(bm, lv[u]);
		const float sc = (mx == -INFINITY) ? 0.f : ex2(mx - bm);
		sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
		mx = bm;
#pragma unroll
		for (int u = 0; u < 8; ++u) {
			const float w = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
			sum += w; a.x += w * v[u].x; a.y += w * v[u].y; a.z += w * v[u].z; a.w += w * v[u].w;
		}
	}
	const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
	a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
	lse = sum > 0.f ? mx + __log2f(sum) : -INFINITY;
}

template <int NB, int N> DEV void csync() { if (NB == 0) __syncthreads(); else named_bar(NB, N); }

template <int THREADS, int ROWS, int NB = 0>
DEV void finish(const Params& p, int b, int hp, int tok0, const float* part_o, const float* part_lse,
	const uint8_t* gate_s, int gcap, float vsc, float* scr) {
	const int tid0 = threadIdx.x;
	const bool in = tid0 < THREADS;
	const int CL = p.cl, lg = 31 - __clz(CL);
	const int q = (int)(blockIdx.x & (CL - 1));
	const int RPC = ROWS >> lg;
	const int r0 = q * RPC;
	const int NI = RPC * 16;
	const int nrnd = (NI + THREADS - 1) / THREADS;
	const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
	const int rowb = 128 << f32;
	const bool gsm = gate_s != nullptr && RPC * rowb <= gcap;
	const int nclu = p.nsplit >> lg;
	const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
	const int unit = blockIdx.y * gridDim.z + hp;
	const int clu = blockIdx.x >> lg;
	const size_t base = (size_t)unit * nclu;
	__shared__ int s_last;
	auto grow_of = [&](int rr, int r, bool ok) -> const uint8_t* {
		return gsm ? gate_s + rr * rowb
			: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? tok0 + (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
				(hp * 16 + (r & 15)) * 64) * (2 << f32);
	};
	cluster_arrive();
	cluster_wait();
	const uint32_t po = smem_u32(part_o), pls = smem_u32(part_lse);
#pragma unroll 1
	for (int k = 0; k < nrnd; ++k) {
		const int i = k * THREADS + tid0;
		if (!in || k * THREADS + (tid0 & ~31) >= NI) continue;
		const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
		const int r = r0 + rr;
		float4 a;
		float lse;
		if (CL > 1) {
			combine_dsm(po, pls, r, c, CL, a, lse);
		} else {
			a = ((const float4*)part_o)[r * 16 + c];
			lse = part_lse[r];
		}
		const bool ok = (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
		if (nclu == 1) {
			finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
		} else if ((i >> 4) < RPC) {
			__stcg((float4*)(p.ws_o + ((base + clu) * ROWS + r) * 64) + c, a);
			if (c == 0) __stcg(p.ws_lse + (base + clu) * ROWS + r, lse);
		}
	}
	cluster_arrive_relaxed();
	if (nclu > 1) {
		__threadfence();
		csync<NB, THREADS>();
		if (tid0 == 0) {
			const int prev = atomicAdd(p.counters + unit * 16 + q, 1);
			s_last = prev == nclu - 1;
		}
		csync<NB, THREADS>();
		if (s_last) {
			__threadfence();
			int G = 1;
			const int per = (nclu + G - 1) / G;
#pragma unroll 1
			for (int k = 0; k < nrnd; ++k) {
				const int i = G > 1 ? tid0 % NI : k * THREADS + tid0;
				const int part = G > 1 ? tid0 / NI : 0;
				if (!in || (G == 1 && k * THREADS + (tid0 & ~31) >= NI) || part >= G) continue;
				const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
				const int r = r0 + rr;
				const int kb = part * per, ke = min(nclu, kb + per);
				float mx = -INFINITY, sum = 0.f;
				float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
				for (int k0 = kb; k0 < ke; k0 += MU) {
					float lv[MU];
					float4 ov[MU];
#pragma unroll
					for (int u = 0; u < MU; ++u) {
						lv[u] = -INFINITY;
						ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
						if (k0 + u < ke) {
							lv[u] = __ldcg(p.ws_lse + (base + k0 + u) * ROWS + r);
							ov[u] = __ldcg((const float4*)(p.ws_o + ((base + k0 + u) * ROWS + r) * 64) + c);
						}
					}
					float bm = mx;
#pragma unroll
					for (int u = 0; u < MU; ++u) bm = fmaxf(bm, lv[u]);
					const float sc = (mx == -INFINITY) ? 0.f : ex2(mx - bm);
					sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
					mx = bm;
#pragma unroll
					for (int u = 0; u < MU; ++u) {
						const float w = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
						sum += w; a.x += w * ov[u].x; a.y += w * ov[u].y; a.z += w * ov[u].z; a.w += w * ov[u].w;
					}
				}
				if (G > 1) {
					float* e = scr + (part * NI + i) * 8;
					*(float4*)e = a;
					e[4] = mx;
					e[5] = sum;
					continue;
				}
				const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
				a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
				const bool ok = (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
				finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
			}
			if (G > 1) {
				csync<NB, THREADS>();
				if (in && (tid0 & ~31) < NI) {
					const int i = tid0 < NI ? tid0 : 0;
					const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
					const int r = r0 + rr;
					float mx = -INFINITY;
					for (int g = 0; g < G; ++g) mx = fmaxf(mx, scr[(g * NI + i) * 8 + 4]);
					float sum = 0.f;
					float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
					for (int g = 0; g < G; ++g) {
						const float* e = scr + (g * NI + i) * 8;
						const float w = e[4] == -INFINITY ? 0.f : ex2(e[4] - mx);
						const float4 v = *(const float4*)e;
						sum += w * e[5]; a.x += w * v.x; a.y += w * v.y; a.z += w * v.z; a.w += w * v.w;
					}
					const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
					a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
					const bool ok = tid0 < NI && (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
					finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
				}
			}
			if (tid0 == 0) p.counters[unit * 16 + q] = 0;
		}
	}
	cluster_wait();
}

DEV void st_dsm_u32(uint32_t a, uint32_t v) { asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
DEV void st_dsm_f32(uint32_t a, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }

DEV void push_partial(const float* o, float m, float l, int pr, int r, int src, int CL, int t, int jsel,
	uint32_t fin_u, uint32_t finl_u) {
	const int lg = 31 - __clz(CL);
	const int RPC = 128 >> lg;
	const int q = r >> (7 - lg);
	const int slot = (src * 2 + pr) * RPC + (r - q * RPC);
	const float inv = l > 0.f ? 1.f / l : 0.f;
	const uint32_t rb = mapa_u32(fin_u + slot * 128, q);
#pragma unroll
	for (int j = 0; j < 8; ++j)
		st_dsm_u32(rb + ((j ^ (slot & 7)) << 4) + 4 * t, pack_h2(o[4 * j + jsel] * inv, o[4 * j + jsel + 1] * inv));
	if (t == 0) st_dsm_f32(mapa_u32(finl_u + slot * 4, q), l > 0.f ? m + __log2f(l) : -INFINITY);
}

DEV void unpack8_e4m3(uint2 v, float* f) {
	uint32_t h0, h1, h2, h3;
	f8x4_f16(v.x, h0, h1);
	f8x4_f16(v.y, h2, h3);
	const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h0));
	const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h1));
	const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&h2));
	const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&h3));
	f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y; f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}

DEV void nk_spin_partial(const Params& p, int q, int RPC, int r0, int R, const uint8_t* qw_s, const uint8_t* knew_s,
	const uint8_t* vnew_s, float nscale, float* nko, float* nkl, int tb = 32) {
	const int u = (int)threadIdx.x - tb;
	const int rr = u >> 3, c8 = u & 7;
	if (rr >= R) return;
	const unsigned mask = 0xFFu << (threadIdx.x & 24);
	const int r = q * RPC + r0 + rr;
	const int tok = r >> 4, qh = r & 15, e = qh >> 3, qrow = tok * 8 + (qh & 7);
	const int qoff = 4096 * e + qrow * 64 + (((c8 >> 1) ^ ((qrow >> 1) & 3)) << 4) + (c8 & 1) * 8;
	float qf[8];
	unpack8_e4m3(*(const uint2*)(qw_s + qoff), qf);
	if (p.flags & FLAG_Q_HP) {
		float ql[8];
		unpack8_e4m3(*(const uint2*)(qw_s + 8192 + qoff), ql);
#pragma unroll
		for (int d = 0; d < 8; ++d) qf[d] += ql[d];
	}
	float sj[8];
#pragma unroll
	for (int j = 0; j < 8; ++j) {
		float kf[8];
		unpack8_e4m3(*(const uint2*)(knew_s + j * 128 + e * 64 + c8 * 8), kf);
		float acc = 0.f;
#pragma unroll
		for (int d = 0; d < 8; ++d) acc = fmaf(qf[d], kf[d], acc);
		sj[j] = acc;
	}
#pragma unroll
	for (int o = 1; o < 8; o <<= 1)
#pragma unroll
		for (int j = 0; j < 8; ++j) sj[j] += __shfl_xor_sync(mask, sj[j], o);
	float mn = -INFINITY;
#pragma unroll
	for (int j = 0; j < 8; ++j) {
		const bool vis = j <= tok && j < p.L && (p.window <= 0 || j > tok - p.window);
		sj[j] = vis ? sj[j] * nscale : -INFINITY;
		mn = fmaxf(mn, sj[j]);
	}
	float ln = 0.f, o8[8];
#pragma unroll
	for (int d = 0; d < 8; ++d) o8[d] = 0.f;
#pragma unroll
	for (int j = 0; j < 8; ++j) {
		if (sj[j] != -INFINITY) {
			const float w = ex2(sj[j] - mn);
			float vf[8];
			unpack8_e4m3(*(const uint2*)(vnew_s + j * 128 + e * 64 + c8 * 8), vf);
			ln += w;
#pragma unroll
			for (int d = 0; d < 8; ++d) o8[d] = fmaf(w, vf[d], o8[d]);
		}
	}
	const float inv = ln > 0.f ? 1.f / ln : 0.f;
	float4* dstp = (float4*)(nko + rr * 64 + c8 * 8);
	dstp[0] = make_float4(o8[0] * inv, o8[1] * inv, o8[2] * inv, o8[3] * inv);
	dstp[1] = make_float4(o8[4] * inv, o8[5] * inv, o8[6] * inv, o8[7] * inv);
	if (c8 == 0) nkl[rr] = ln > 0.f ? mn + __log2f(ln) + 7.f : -INFINITY;
}

template <int THREADS, int CLT, bool NKP = false>
DEV void finish_push(const Params& p, int b, int hp, const uint8_t* fin_s, const float* fin_lse, const uint8_t* gate_s,
	int gcap, float vsc, float* scr, const uint8_t* nqw = nullptr, const uint8_t* nkn = nullptr,
	const uint8_t* nvn = nullptr, float nsc = 0.f, float* nko = nullptr, float* nkl = nullptr, bool nkdone = false) {
	constexpr int NS = 2 * CLT;
	constexpr int RPC = 128 / CLT;
	constexpr int NI = RPC * 16;
	const int tid0 = threadIdx.x;
	const int q = (int)(blockIdx.x % CLT);
	const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
	const int rowb = 128 << f32;
	const bool gsm = gate_s != nullptr && RPC * rowb <= gcap;
	const int nclu = p.nsplit / CLT;
	const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
	const int unit = blockIdx.y * gridDim.z + hp;
	const int clu = blockIdx.x / CLT;
	const size_t base = (size_t)unit * nclu;
	float* wt_s = scr;
	float* rlse_s = scr + 256;
	float* wg_s = scr + 512;
	auto grow_of = [&](int rr, int r, bool ok) -> const uint8_t* {
		return gsm ? gate_s + rr * rowb
			: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
				(hp * 16 + (r & 15)) * 64) * (2 << f32);
	};
	if (tid0 < 256) {
		const int rl = tid0 / NS, sidx = tid0 % NS;
		const float ls = fin_lse[sidx * RPC + rl];
		float mx = ls;
#pragma unroll
		for (int o = 1; o < NS; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
		const float wv = ls == -INFINITY ? 0.f : ex2(ls - mx);
		float sum = wv;
#pragma unroll
		for (int o = 1; o < NS; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
		wt_s[sidx * RPC + rl] = sum > 0.f ? wv / sum : 0.f;
		if (sidx == 0) rlse_s[rl] = sum > 0.f ? mx + __log2f(sum) : -INFINITY;
	}
	named_bar(7, THREADS);
#pragma unroll 1
	for (int i0 = 0; i0 < NI; i0 += THREADS) {
		const int i = i0 + tid0;
		if (i0 + (tid0 & ~31) >= NI) continue;
		const bool in = i < NI;
		const int rl = in ? (i >> 4) : 0, c = i & 15;
		uint2 h[NS];
#pragma unroll
		for (int sidx = 0; sidx < NS; ++sidx) {
			const int slot = sidx * RPC + rl;
			h[sidx] = *(const uint2*)(fin_s + slot * 128 + ((((c >> 1) ^ (slot & 7))) << 4) + (c & 1) * 8);
		}
		float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (int sidx = 0; sidx < NS; ++sidx) {
			const float wv = wt_s[sidx * RPC + rl];
			const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h[sidx].x));
			const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h[sidx].y));
			a.x += wv * f0.x; a.y += wv * f0.y; a.z += wv * f1.x; a.w += wv * f1.y;
		}
		const int r = q * RPC + rl;
		const bool ok = in && (r >> 4) < p.L;
		if (nclu == 1) {
			finalize4(p, b, hp, r, c, a, vsc, grow_of(rl, r, ok), ok);
		} else if (in) {
			__stcg((float4*)(p.ws_o + ((base + clu) * 128 + r) * 64) + c, a);
			if (c == 0) __stcg(p.ws_lse + (base + clu) * 128 + r, rlse_s[rl]);
		}
	}
	if (nclu > 1) {
		named_bar(7, THREADS);
		const int r0 = clu * RPC / nclu, r1 = (clu + 1) * RPC / nclu;
		if (tid0 == 0) {
			int* cnt = p.counters + unit * 16 + q;
			int old, v;
			asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
			const int target = (old / nclu + 1) * nclu;
			do {
				asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
			} while (v - target < 0);
		} else {
			if constexpr (NKP) {
				if (nqw != nullptr && tid0 >= 32 && !nkdone) {
					nk_spin_partial(p, q, RPC, r0, r1 - r0, nqw, nkn, nvn, nsc, nko, nkl);
				}
			}
		}
		named_bar(7, THREADS);
		const int NO = (r1 - r0) * 16;
#pragma unroll 1
		for (int i0 = 0; i0 < NO; i0 += THREADS) {
			const int i = i0 + tid0;
			if (i0 + (tid0 & ~31) >= NO) continue;
			const bool in = i < NO;
			const int rl = r0 + (in ? (i >> 4) : 0), c = i & 15;
			const int r = q * RPC + rl;
			float mx = -INFINITY, sum = 0.f;
			float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
			if constexpr (NKP) {
				if (nqw != nullptr && in) {
					mx = nkl[rl - r0];
					sum = 1.f;
					a = *(const float4*)(nko + (rl - r0) * 64 + 4 * c);
				}
			}
#pragma unroll 1
			for (int k0 = 0; k0 < nclu; k0 += DMU) {
				float lv[DMU];
				float4 ov[DMU];
#pragma unroll
				for (int u = 0; u < DMU; ++u) {
					lv[u] = -INFINITY;
					ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
					if (k0 + u < nclu) {
						lv[u] = __ldcg(p.ws_lse + (base + k0 + u) * 128 + r);
						ov[u] = __ldcg((const float4*)(p.ws_o + ((base + k0 + u) * 128 + r) * 64) + c);
					}
				}
				float bm = mx;
#pragma unroll
				for (int u = 0; u < DMU; ++u) bm = fmaxf(bm, lv[u]);
				const float sc = mx == -INFINITY ? 0.f : ex2(mx - bm);
				sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
				mx = bm;
#pragma unroll
				for (int u = 0; u < DMU; ++u) {
					const float wv = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
					sum += wv; a.x += wv * ov[u].x; a.y += wv * ov[u].y; a.z += wv * ov[u].z; a.w += wv * ov[u].w;
				}
			}
			const float inv = sum > 0.f ? 1.f / sum : 0.f;
			a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
			const bool ok = in && (r >> 4) < p.L;
			if (tid0 == 0) PTF(29);
			finalize4(p, b, hp, r, c, a, vsc, grow_of(rl, r, ok), ok);
		}
	}
}

template <int THREADS>
DEV void finish_push_rt(const Params& p, int b, int hp, const uint8_t* fin_s, const float* fin_lse, const uint8_t* gate_s,
	int gcap, float vsc, float* scr, const int CLT) {
	const int lgc = 31 - __clz(CLT);
	const int NS = 2 * CLT;
	const int RPC = 128 >> lgc;
	const int NI = RPC * 16;
	const int tid0 = threadIdx.x;
	const int q = (int)(blockIdx.x & (CLT - 1));
	const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
	const int rowb = 128 << f32;
	const bool gsm = gate_s != nullptr && RPC * rowb <= gcap;
	const int nclu = p.nsplit / CLT;
	const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
	const int unit = blockIdx.y * gridDim.z + hp;
	const int clu = blockIdx.x / CLT;
	const size_t base = (size_t)unit * nclu;
	float* wt_s = scr;
	float* rlse_s = scr + 256;
	float* wg_s = scr + 512;
	auto grow_of = [&](int rr, int r, bool ok) -> const uint8_t* {
		return gsm ? gate_s + rr * rowb
			: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
				(hp * 16 + (r & 15)) * 64) * (2 << f32);
	};
	if (tid0 < 256) {
		const int rl = tid0 >> (lgc + 1), sidx = tid0 & (NS - 1);
		const float ls = fin_lse[sidx * RPC + rl];
		float mx = ls;
#pragma unroll 1
		for (int o = 1; o < NS; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
		const float wv = ls == -INFINITY ? 0.f : ex2(ls - mx);
		float sum = wv;
#pragma unroll 1
		for (int o = 1; o < NS; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
		wt_s[sidx * RPC + rl] = sum > 0.f ? wv / sum : 0.f;
		if (sidx == 0) rlse_s[rl] = sum > 0.f ? mx + __log2f(sum) : -INFINITY;
	}
	named_bar(7, THREADS);
#pragma unroll 1
	for (int i0 = 0; i0 < NI; i0 += THREADS) {
		const int i = i0 + tid0;
		if (i0 + (tid0 & ~31) >= NI) continue;
		const bool in = i < NI;
		const int rl = in ? (i >> 4) : 0, c = i & 15;
		float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
		for (int s0 = 0; s0 < NS; s0 += 8) {
			uint2 h[8];
#pragma unroll
			for (int u = 0; u < 8; ++u) {
				const int slot = (s0 + u) * RPC + rl;
				if (s0 + u < NS) h[u] = *(const uint2*)(fin_s + slot * 128 + ((((c >> 1) ^ (slot & 7))) << 4) + (c & 1) * 8);
			}
#pragma unroll
			for (int u = 0; u < 8; ++u) {
				if (s0 + u < NS) {
					const float wv = wt_s[(s0 + u) * RPC + rl];
					const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h[u].x));
					const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h[u].y));
					a.x += wv * f0.x; a.y += wv * f0.y; a.z += wv * f1.x; a.w += wv * f1.y;
				}
			}
		}
		const int r = q * RPC + rl;
		const bool ok = in && (r >> 4) < p.L;
		if (nclu == 1) {
			finalize4(p, b, hp, r, c, a, vsc, grow_of(rl, r, ok), ok);
		} else if (in) {
			__stcg((float4*)(p.ws_o + ((base + clu) * 128 + r) * 64) + c, a);
			if (c == 0) __stcg(p.ws_lse + (base + clu) * 128 + r, rlse_s[rl]);
		}
	}
	if (nclu > 1) {
		named_bar(7, THREADS);
		if (tid0 == 0) {
			int* cnt = p.counters + unit * 16 + q;
			int old, v;
			asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
			const int target = (old / nclu + 1) * nclu;
			do {
				asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
			} while (v - target < 0);
		}
		named_bar(7, THREADS);
		const int r0 = clu * RPC / nclu, r1 = (clu + 1) * RPC / nclu;
		const int NO = (r1 - r0) * 16;
#pragma unroll 1
		for (int i0 = 0; i0 < NO; i0 += THREADS) {
			const int i = i0 + tid0;
			if (i0 + (tid0 & ~31) >= NO) continue;
			const bool in = i < NO;
			const int rl = r0 + (in ? (i >> 4) : 0), c = i & 15;
			const int r = q * RPC + rl;
			float mx = -INFINITY, sum = 0.f;
			float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
			for (int k0 = 0; k0 < nclu; k0 += DMU) {
				float lv[DMU];
				float4 ov[DMU];
#pragma unroll
				for (int u = 0; u < DMU; ++u) {
					lv[u] = -INFINITY;
					ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
					if (k0 + u < nclu) {
						lv[u] = __ldcg(p.ws_lse + (base + k0 + u) * 128 + r);
						ov[u] = __ldcg((const float4*)(p.ws_o + ((base + k0 + u) * 128 + r) * 64) + c);
					}
				}
				float bm = mx;
#pragma unroll
				for (int u = 0; u < DMU; ++u) bm = fmaxf(bm, lv[u]);
				const float sc = mx == -INFINITY ? 0.f : ex2(mx - bm);
				sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
				mx = bm;
#pragma unroll
				for (int u = 0; u < DMU; ++u) {
					const float wv = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
					sum += wv; a.x += wv * ov[u].x; a.y += wv * ov[u].y; a.z += wv * ov[u].z; a.w += wv * ov[u].w;
				}
			}
			const float inv = sum > 0.f ? 1.f / sum : 0.f;
			a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
			const bool ok = in && (r >> 4) < p.L;
			if (tid0 == 0) PTF(29);
			finalize4(p, b, hp, r, c, a, vsc, grow_of(rl, r, ok), ok);
		}
	}
}

DEV void combine_loc(const float* ro, const float* rl, int rr, int c, int CL, int RPC, float4& a, float& lse) {
	float mx = -INFINITY, sum = 0.f;
	a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
	for (int s0 = 0; s0 < CL; s0 += 8) {
		float4 v[8];
		float lv[8];
#pragma unroll
		for (int u = 0; u < 8; ++u) {
			const int s = s0 + u < CL ? s0 + u : CL - 1;
			v[u] = *(const float4*)(ro + (s * RPC + rr) * 64 + 4 * c);
			lv[u] = s0 + u < CL ? rl[s * RPC + rr] : -INFINITY;
		}
		float bm = mx;
#pragma unroll
		for (int u = 0; u < 8; ++u) bm = fmaxf(bm, lv[u]);
		const float sc = (mx == -INFINITY) ? 0.f : ex2(mx - bm);
		sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
		mx = bm;
#pragma unroll
		for (int u = 0; u < 8; ++u) {
			const float w = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
			sum += w; a.x += w * v[u].x; a.y += w * v[u].y; a.z += w * v[u].z; a.w += w * v[u].w;
		}
	}
	const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
	a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
	lse = sum > 0.f ? mx + __log2f(sum) : -INFINITY;
}

DEV void ats_fin_r6(const Params& p, int b, int hp, int tok0, const float* ro, const float* rl, const uint8_t* gate_s, float vsc, uint64_t* bar) {
	const int tid0 = threadIdx.x;
	if (tid0 >= 32) return;
	mbar_wait_cl(bar, 0);
	const int rr = tid0 >> 4, c = tid0 & 15;
	const int r = (int)(blockIdx.x & 7) * 2 + rr;
	float4 v[8];
	float lv[8];
#pragma unroll
	for (int u = 0; u < 8; ++u) {
		v[u] = *(const float4*)(ro + (u * 2 + rr) * 64 + 4 * c);
		lv[u] = rl[u * 2 + rr];
	}
	float mx = lv[0];
#pragma unroll
	for (int u = 1; u < 8; ++u) mx = fmaxf(mx, lv[u]);
	float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
	float sum = 0.f;
#pragma unroll
	for (int u = 0; u < 8; ++u) {
		const float w = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
		sum += w; a.x += w * v[u].x; a.y += w * v[u].y; a.z += w * v[u].z; a.w += w * v[u].w;
	}
	const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
	a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
	const int rowb = (p.flags & FLAG_QKV_F32) ? 256 : 128;
	finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, gate_s + rr * rowb, true);
}

#define SXBK 1

DEV void sx_red4(float* a, float x, float y, float z, float w) {
	asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}

DEV void sx_red1(float* a, float x) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(a), "f"(x) : "memory"); }

template <int THREADS, int ROWS>
DEV void sx_bk_fin(const Params& p, int b, int hp, int tok0, float* pb, const uint8_t* gate_s, int gcap, float vsc) {
	__shared__ int s_bk_last;
	const int tid0 = threadIdx.x;
	const int unit = blockIdx.y * gridDim.z + hp;
	float* ga = p.ws_o + (size_t)unit * ROWS * 72;
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	__syncthreads();
	if (tid0 == 0) {
		asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"(ga), "r"(smem_u32(pb)), "r"(ROWS * 72 * 4) : "memory");
		asm volatile("cp.async.bulk.commit_group;" ::: "memory");
		asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
		asm volatile("fence.proxy.async.global;" ::: "memory");
		int prev;
		asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(p.counters + unit * 16) : "memory");
		s_bk_last = prev == (int)gridDim.x - 1;
	}
	__syncthreads();
	if (!s_bk_last) return;
	const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
	const int rowb = 128 << f32;
	const bool gsm = gate_s != nullptr && ROWS * rowb <= gcap;
	const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
#pragma unroll 1
	for (int i = tid0; i < ROWS * 16; i += THREADS) {
		const int r = i >> 4, c = i & 15;
		float4 a = __ldcg((const float4*)(ga + r * 72) + c);
		const float lv = __ldcg(ga + r * 72 + 64);
		const float inv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
		a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
		const bool ok = tok0 + (r >> 4) < p.L;
		const uint8_t* grow = gsm ? gate_s + r * rowb
			: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? tok0 + (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
				(hp * 16 + (r & 15)) * 64) * (2 << f32);
		finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow, ok);
		__stcg((float4*)(ga + r * 72) + c, make_float4(0.f, 0.f, 0.f, 0.f));
		if (c < 2) __stcg((float4*)(ga + r * 72 + 64) + c, make_float4(0.f, 0.f, 0.f, 0.f));
	}
	if (tid0 == 0) p.counters[unit * 16] = 0;
}

template <int THREADS, int ROWS, int BK = 0>
DEV void finish_dec(const Params& p, int b, int hp, int tok0, const float* recv_o, const float* recv_lse,
	const uint8_t* gate_s, int gcap, float vsc, uint64_t* bar) {
	const int tid0 = threadIdx.x;
	const int CL = p.cl, lg = 31 - __clz(CL);
	const int q = (int)(blockIdx.x & (CL - 1));
	const int RPC = ROWS >> lg;
	const int r0 = q * RPC;
	const int NI = RPC * 16;
	const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
	const int rowb = 128 << f32;
	const bool gsm = gate_s != nullptr && RPC * rowb <= gcap;
	const int nclu = p.nsplit >> lg;
	const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
	const int unit = blockIdx.y * gridDim.z + hp;
	const int clu = blockIdx.x >> lg;
	const size_t base = (size_t)unit * nclu;
	__shared__ int s_last;
	auto grow_of = [&](int rr, int r, bool ok) -> const uint8_t* {
		return gsm ? gate_s + rr * rowb
			: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? tok0 + (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
				(hp * 16 + (r & 15)) * 64) * (2 << f32);
	};
	if ((tid0 & ~31) < NI) {
		mbar_wait_cl(bar, 0);
#pragma unroll 1
		for (int i = tid0; (i & ~31) < NI; i += THREADS) {
			const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
			const int r = r0 + rr;
			float4 a;
			float lse;
			combine_loc(recv_o, recv_lse, rr, c, CL, RPC, a, lse);
			const bool ok = (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
			if (nclu == 1) {
				finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
			} else if ((i >> 4) < RPC) {
				if constexpr (BK == 2) {
					float* ga = p.ws_o + ((size_t)unit * ROWS + r) * 72;
					const float f = lse == -INFINITY ? 0.f : ex2(fminf(lse, 126.f));
					sx_red4(ga + 4 * c, a.x * f, a.y * f, a.z * f, a.w * f);
					if (c == 0) sx_red1(ga + 64, f);
				} else {
					__stcg((float4*)(p.ws_o + ((base + clu) * ROWS + r) * 64) + c, a);
					if (c == 0) __stcg(p.ws_lse + (base + clu) * ROWS + r, lse);
				}
			}
		}
	}
	if (nclu > 1) {
		__syncthreads();
		if (tid0 == 0) {
			int prev;
			asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(p.counters + unit * 16 + q) : "memory");
			s_last = prev == nclu - 1;
		}
		__syncthreads();
		if (s_last) {
			if constexpr (BK == 2) {
#pragma unroll 1
				for (int i = tid0; (i & ~31) < NI; i += THREADS) {
					const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
					const int r = r0 + rr;
					float* ga = p.ws_o + ((size_t)unit * ROWS + r) * 72;
					float4 a = __ldcg((const float4*)ga + c);
					const float lv = __ldcg(ga + 64);
					const float inv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
					a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
					const bool ok = (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
					finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
					if ((i >> 4) < RPC) { __stcg((float4*)ga + c, make_float4(0.f, 0.f, 0.f, 0.f)); if (c == 0) __stcg(ga + 64, 0.f); }
				}
			} else {
#pragma unroll 1
				for (int i = tid0; (i & ~31) < NI; i += THREADS) {
					const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
					const int r = r0 + rr;
					float mx = -INFINITY, sum = 0.f;
					float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
					for (int k0 = 0; k0 < nclu; k0 += MU) {
						float lv[MU];
						float4 ov[MU];
#pragma unroll
						for (int u = 0; u < MU; ++u) {
							lv[u] = -INFINITY;
							ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
							if (k0 + u < nclu) {
								lv[u] = __ldcg(p.ws_lse + (base + k0 + u) * ROWS + r);
								ov[u] = __ldcg((const float4*)(p.ws_o + ((base + k0 + u) * ROWS + r) * 64) + c);
							}
						}
						float bm = mx;
#pragma unroll
						for (int u = 0; u < MU; ++u) bm = fmaxf(bm, lv[u]);
						const float sc = (mx == -INFINITY) ? 0.f : ex2(mx - bm);
						sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
						mx = bm;
#pragma unroll
						for (int u = 0; u < MU; ++u) {
							const float w = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
							sum += w; a.x += w * ov[u].x; a.y += w * ov[u].y; a.z += w * ov[u].z; a.w += w * ov[u].w;
						}
					}
					const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
					a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
					const bool ok = (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
					finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
				}
			}
			if (tid0 == 0) p.counters[unit * 16 + q] = 0;
		}
	}
}

template <int THREADS, int ROWS, int PW>
DEV void finish_dec_f(const Params& p, int b, int hp, int tok0, const float* recv_o, const float* recv_lse,
	const uint8_t* gate_s, int gcap, float vsc, uint64_t* bar) {
	const int tid0 = threadIdx.x, wq = tid0 >> 5, lane = tid0 & 31, h = lane >> 4, c = lane & 15;
	const int CL = p.cl, lg = 31 - __clz(CL);
	const int q = (int)(blockIdx.x & (CL - 1));
	const int RPC = ROWS >> lg;
	const int r0 = q * RPC;
	const int NP = CL * PW;
	const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
	const int rowb = 128 << f32;
	const bool gsm = gate_s != nullptr && RPC * rowb <= gcap;
	const int nclu = p.nsplit >> lg;
	const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
	const int unit = blockIdx.y * gridDim.z + hp;
	const int clu = blockIdx.x >> lg;
	const size_t base = (size_t)unit * nclu;
	__shared__ int s_last;
	auto grow_of = [&](int rr, int r, bool ok) -> const uint8_t* {
		return gsm ? gate_s + rr * rowb
			: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? tok0 + (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
				(hp * 16 + (r & 15)) * 64) * (2 << f32);
	};
	auto fold = [&](float& mx, float& sum, float4& a, const float* lv, const float4* v) {
		float bm = mx;
#pragma unroll
		for (int u = 0; u < 8; ++u) bm = fmaxf(bm, lv[u]);
		const float sc = (mx == -INFINITY) ? 0.f : ex2(mx - bm);
		sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
		mx = bm;
#pragma unroll
		for (int u = 0; u < 8; ++u) {
			const float w = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
			sum += w; a.x += w * v[u].x; a.y += w * v[u].y; a.z += w * v[u].z; a.w += w * v[u].w;
		}
	};
	auto merge2 = [&](float& mx, float& sum, float4& a) {
		const float mo = __shfl_xor_sync(0xffffffffu, mx, 16);
		const float so = __shfl_xor_sync(0xffffffffu, sum, 16);
		float4 ao;
		ao.x = __shfl_xor_sync(0xffffffffu, a.x, 16);
		ao.y = __shfl_xor_sync(0xffffffffu, a.y, 16);
		ao.z = __shfl_xor_sync(0xffffffffu, a.z, 16);
		ao.w = __shfl_xor_sync(0xffffffffu, a.w, 16);
		const float M = fmaxf(mx, mo);
		const float w1 = mx == -INFINITY ? 0.f : ex2(mx - M);
		const float w2 = mo == -INFINITY ? 0.f : ex2(mo - M);
		sum = sum * w1 + so * w2;
		a.x = a.x * w1 + ao.x * w2; a.y = a.y * w1 + ao.y * w2; a.z = a.z * w1 + ao.z * w2; a.w = a.w * w1 + ao.w * w2;
		mx = M;
	};
	if (wq < RPC) {
		mbar_wait_cl(bar, 0);
#pragma unroll 1
		for (int rr = wq; rr < RPC; rr += THREADS / 32) {
			const int r = r0 + rr;
			float mx = -INFINITY, sum = 0.f;
			float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
			for (int k0 = h; k0 < NP; k0 += 16) {
				float4 v[8];
				float lv[8];
#pragma unroll
				for (int u = 0; u < 8; ++u) {
					const int s = k0 + 2 * u;
					const int sc = s < NP ? s : k0;
					v[u] = *(const float4*)(recv_o + (sc * RPC + rr) * 64 + 4 * c);
					lv[u] = s < NP ? recv_lse[sc * RPC + rr] : -INFINITY;
				}
				fold(mx, sum, a, lv, v);
			}
			merge2(mx, sum, a);
			const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
			a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
			const float lse = sum > 0.f ? mx + __log2f(sum) : -INFINITY;
			const bool ok = tok0 + (r >> 4) < p.L;
			if (nclu == 1) {
				finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok && h == 0);
			} else if (h == 0) {
				__stcg((float4*)(p.ws_o + ((base + clu) * ROWS + r) * 64) + c, a);
				if (c == 0) __stcg(p.ws_lse + (base + clu) * ROWS + r, lse);
			}
		}
	}
	if (nclu > 1) {
		__syncthreads();
		if (tid0 == 0) {
			int prev;
			asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(p.counters + unit * 16 + q) : "memory");
			s_last = prev == nclu - 1;
		}
		__syncthreads();
		if (s_last) {
			if (wq < RPC) {
#pragma unroll 1
				for (int rr = wq; rr < RPC; rr += THREADS / 32) {
					const int r = r0 + rr;
					float mx = -INFINITY, sum = 0.f;
					float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
					for (int k0 = h; k0 < nclu; k0 += 16) {
						float lv[8];
						float4 ov[8];
#pragma unroll
						for (int u = 0; u < 8; ++u) {
							const int k = k0 + 2 * u;
							lv[u] = -INFINITY;
							ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
							if (k < nclu) {
								lv[u] = __ldcg(p.ws_lse + (base + k) * ROWS + r);
								ov[u] = __ldcg((const float4*)(p.ws_o + ((base + k) * ROWS + r) * 64) + c);
							}
						}
						fold(mx, sum, a, lv, ov);
					}
					merge2(mx, sum, a);
					const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
					a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
					const bool ok = tok0 + (r >> 4) < p.L;
					finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok && h == 0);
				}
			}
			if (tid0 == 0) p.counters[unit * 16 + q] = 0;
		}
	}
}

template <int WARPS, int S, bool TS, int NT, bool SL, int BK>
__device__ __forceinline__ void attn_decode_body(const Params& p) {
	constexpr bool SW13W = WARPS == 8;
	constexpr bool SW13F = SW13_F && SW13W;
	constexpr bool SW13S = SW13_S && SW13W;
	constexpr bool SW13C = SW13_C;
	constexpr bool SW13L = SW13_L && SW13W && S == 2;
	extern __shared__ __align__(1024) uint8_t smem[];
	constexpr int TB = 32 * 256;
	constexpr int PR = 2 * S;
	constexpr int ROWS = 16 * NT;
	uint8_t* kv_s = smem;
	int* pidx_s = (int*)(smem + WARPS * S * TB);
	uint8_t* q_s = (uint8_t*)(pidx_s + WARPS * PR * 32);
	constexpr int LT = TS ? 8 : 1;
	constexpr int GCAP = (WARPS == 4 && S == 2) ? 1024 : 2048;
	uint8_t* knew_s = q_s + ROWS * 128;
	uint8_t* vnew_s = knew_s + LT * 128;
	float* rope_s = (float*)(vnew_s + LT * 128);
	uint8_t* gate_s = (uint8_t*)(rope_s + LT * 64);
	float* part_o = (float*)(gate_s + GCAP);
	float* part_lse = part_o + ROWS * 64 * (SW13L ? WARPS : 1);
	constexpr int OS = 68;
	float (*m_s)[ROWS] = (float (*)[ROWS])(kv_s + WARPS * ROWS * OS * 4);
	float (*l_s)[ROWS] = m_s + WARPS;
	__shared__ uint64_t cmb_bar;
	if (threadIdx.x == 0) { mbar_init(&cmb_bar, 1); mbar_expect(&cmb_bar, ROWS * 260 * (SW13L ? WARPS : 1)); fence_mbar_init(); }
	if constexpr (SW13C && BK != 1) { __syncwarp(); cluster_arrive_relaxed(); }
	const int ngrp = p.L / NT;
	const int split = blockIdx.x, b = NT == 1 ? mdiv(blockIdx.y, p.l_m, p.l_s) : blockIdx.y / ngrp, jq = (blockIdx.y - b * ngrp) * NT, hp = blockIdx.z;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
	const int W = SL ? p.window : 0;
	const int p0 = p.seq_lens[b];
	const int kend = p0 + jq + NT;
	const int kstart = W > 0 ? max(0, p0 + jq - W + 1) : 0;
	const bool writer = split == 0 && jq == 0;
	const int nk = kend - kstart;
	const int ntiles = (nk + 31) >> 5;
	const int T0 = mdiv(ntiles * split, p.ns_m, p.ns_s);
	const int T1 = mdiv(ntiles * (split + 1), p.ns_m, p.ns_s);
	const int nt = (T1 - T0 - warp + WARPS - 1) / WARPS;
	const int* ptb = p.page_table + (size_t)b * p.max_pages;
	const int ps = p.page_size;
	const size_t rowb = (size_t)p.Hkv * 64;
	const uint8_t* kbase = p.k_cache + hp * 128;
	const uint8_t* vbase = p.v_cache + hp * 128;
	uint8_t* my_kv = kv_s + warp * S * TB;
	int* my_pidx = pidx_s + warp * PR * 32;
	auto tile_lo = [&](int i) { return kstart + ((T0 + warp + i * WARPS) << 5); };
	auto issue_pidx = [&](int i) {
		if (i < nt) {
			const int pos = tile_lo(i) + lane;
			const bool ok = pos < kend;
			cp_async4(smem_u32(my_pidx + (i % PR) * 32 + lane), ptb + (ok ? pg_div(p, pos) : 0), ok);
		}
	};
	auto issue_kv = [&](int i, int mode) {
		if (i < nt) {
			const int lo = tile_lo(i);
			uint8_t* kt = my_kv + (i % S) * TB;
			uint8_t* vt = kt + 4096;
			const int* pi = my_pidx + (i % PR) * 32;
			const int ch = lane & 7;
			if (mode != 2) {
#pragma unroll
				for (int r = 0; r < 8; ++r) {
					const int key = (lane >> 3) + 4 * r;
					const int pos = lo + key;
					if (pos < p0) {
						const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
						const size_t row = (size_t)pi[key] * ps + (pos - pg_div(p, pos) * ps);
						cp_async16(smem_u32(kt + off), kbase + row * rowb + ch * 16);
						cp_async16(smem_u32(vt + off), vbase + row * rowb + ch * 16);
					}
				}
			}
			if (mode != 1 && lo + 32 > p0) {
#pragma unroll 1
				for (int r = 0; r < 8; ++r) {
					const int key = (lane >> 3) + 4 * r;
					const int pos = lo + key;
					if (pos >= p0) {
						const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
						uint4 k4 = make_uint4(0, 0, 0, 0), v4 = k4;
						if (pos < kend) {
							k4 = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
							v4 = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
						}
						*(uint4*)(kt + off) = k4;
						*(uint4*)(vt + off) = v4;
					}
				}
			}
		}
	};
	constexpr bool R1I = WARPS == 8 && !SL && !TS && NT == 1;
	if constexpr (!R1I) griddep_launch();
	const float ksc = *p.k_scale, vsc = *p.v_scale;
	const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
	constexpr int PRR = ((TS ? 16 * NT + 4 * 8 : 20) * 8 + WARPS * 32 - 1) / (WARPS * 32);
	ProLoad<PRR> pl;
	const bool early = !(SL && (TS));
	constexpr bool LP1 = WARPS == 4 && !TS && SL;
	if constexpr (LP1) {
#pragma unroll
		for (int i = 0; i < S - 1; ++i) { issue_pidx(i); cp_commit(); }
	}
	if (early) griddep_wait();
	if (early) {
		prologue_load<WARPS * 32, PRR>(p, b, hp, writer, jq, pl, NT);
		preload_gate<WARPS * 32, ROWS>(p, b, hp, split & (p.cl - 1), p.cl, jq, gate_s, GCAP);
	}
	if constexpr (!LP1) {
#pragma unroll
		for (int i = 0; i < S - 1; ++i) { issue_pidx(i); cp_commit(); }
	}
#pragma unroll
	for (int i = 0; i < S - 1; ++i) {
		cp_wait<S - 2>();
		__syncwarp();
		issue_pidx(i + S - 1);
		issue_kv(i, 1);
		cp_commit();
	}
	griddep_wait();
	if (!early) {
		prologue_load<WARPS * 32, PRR>(p, b, hp, writer, jq, pl, NT);
		preload_gate<WARPS * 32, ROWS>(p, b, hp, split & (p.cl - 1), p.cl, jq, gate_s, GCAP);
	}
	rope_table<WARPS * 32>(p, p0, invf, rope_s);
	__syncthreads();
	prologue_compute<WARPS * 32, PRR, true>(p, hp, writer, jq, pl, rope_s, ksc, vsc, q_s, nullptr, knew_s, vnew_s, NT);
	__syncthreads();
#pragma unroll
	for (int i = 0; i < S - 1; ++i) issue_kv(i, 2);
	uint32_t qb[NT][2][4][2];
#pragma unroll
	for (int tk = 0; tk < NT; ++tk)
#pragma unroll
		for (int e = 0; e < 2; ++e)
#pragma unroll
			for (int s = 0; s < 4; ++s) {
				const uint2 qq = *(const uint2*)(q_s + (tk * 16 + e * 8 + g) * 128 + (16 * s + 4 * t) * 2);
				qb[tk][e][s][0] = qq.x;
				qb[tk][e][s][1] = qq.y;
			}
	float m[2][NT][2], l[2][NT][2], o[2][NT][4][4];
#pragma unroll
	for (int e = 0; e < 2; ++e)
#pragma unroll
		for (int tk = 0; tk < NT; ++tk) {
			m[e][tk][0] = m[e][tk][1] = -INFINITY;
			l[e][tk][0] = l[e][tk][1] = 0.f;
#pragma unroll
			for (int dg = 0; dg < 4; ++dg)
#pragma unroll
				for (int c = 0; c < 4; ++c) o[e][tk][dg][c] = 0.f;
		}
	const float scale = p.sm_scale * ksc * 1.4426950408889634f;
	for (int i = 0; i < nt; ++i) {
		cp_wait<S - 2>();
		__syncwarp();
		if (i == 0) { PROF_MARK(2); PROF_C(6); }
		issue_pidx(i + 2 * S - 2);
		issue_kv(i + S - 1, 0);
		cp_commit();
		const uint8_t* kt = my_kv + (i % S) * TB;
		const uint8_t* vt = kt + 4096;
		const int lo = tile_lo(i);
		float sc[2][2][NT][4];
#pragma unroll
		for (int e = 0; e < 2; ++e)
#pragma unroll
			for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
				for (int tk = 0; tk < NT; ++tk) sc[e][mt][tk][0] = sc[e][mt][tk][1] = sc[e][mt][tk][2] = sc[e][mt][tk][3] = 0.f;
#pragma unroll
				for (int sp = 0; sp < 2; ++sp) {
					const int key = 16 * mt + (lane & 7) + ((lane >> 3) & 1) * 8;
					const int seg = 4 * e + 2 * sp + (lane >> 4);
					uint32_t r0, r1, r2, r3, a0, a1, a2, a3, c0, c1, c2, c3;
					ldsm_x4(smem_u32(kt + key * 128 + ((seg ^ (key & 7)) << 4)), r0, r1, r2, r3);
					f8x4_f16(r0, a0, a2);
					f8x4_f16(r1, a1, a3);
					f8x4_f16(r2, c0, c2);
					f8x4_f16(r3, c1, c3);
#pragma unroll
					for (int tk = 0; tk < NT; ++tk) {
						mma16816(sc[e][mt][tk], a0, a1, a2, a3, qb[tk][e][2 * sp][0], qb[tk][e][2 * sp][1]);
						mma16816(sc[e][mt][tk], c0, c1, c2, c3, qb[tk][e][2 * sp + 1][0], qb[tk][e][2 * sp + 1][1]);
					}
				}
			}
		const bool need_mask = NT == 1 ? (lo + 32 > kend) : ((lo + 32 > p0 + jq + 1) || (W > 0 && lo < kstart + NT));
		if (need_mask) {
#pragma unroll
			for (int tk = 0; tk < NT; ++tk) {
				const int qend = p0 + jq + tk + 1;
				const int qbeg = W > 0 ? p0 + jq + tk - W + 1 : -1;
#pragma unroll
				for (int mt = 0; mt < 2; ++mt) {
					const int kp = lo + 16 * mt + g;
					const bool ok0 = kp < qend && kp >= qbeg, ok1 = kp + 8 < qend && kp + 8 >= qbeg;
#pragma unroll
					for (int e = 0; e < 2; ++e) {
						if (!ok0) { sc[e][mt][tk][0] = -INFINITY; sc[e][mt][tk][1] = -INFINITY; }
						if (!ok1) { sc[e][mt][tk][2] = -INFINITY; sc[e][mt][tk][3] = -INFINITY; }
					}
				}
			}
		}
		float mx[2][NT][2];
		bool need = false;
#pragma unroll
		for (int e = 0; e < 2; ++e)
#pragma unroll
			for (int tk = 0; tk < NT; ++tk)
#pragma unroll
				for (int q = 0; q < 2; ++q) {
					mx[e][tk][q] = fmaxf(fmaxf(sc[e][0][tk][q], sc[e][0][tk][2 + q]), fmaxf(sc[e][1][tk][q], sc[e][1][tk][2 + q])) * scale;
					need |= mx[e][tk][q] > m[e][tk][q] + 8.f;
				}
		if (__any_sync(0xffffffffu, need)) {
#pragma unroll
			for (int e = 0; e < 2; ++e)
#pragma unroll
				for (int tk = 0; tk < NT; ++tk)
#pragma unroll
					for (int q = 0; q < 2; ++q) {
						float v = mx[e][tk][q];
						v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
						v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
						v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
						const float mn = fmaxf(m[e][tk][q], v);
						const float ms = mn == -INFINITY ? 0.f : mn;
						const float al = ex2(m[e][tk][q] - ms);
						m[e][tk][q] = mn;
						l[e][tk][q] *= al;
#pragma unroll
						for (int dg = 0; dg < 4; ++dg) { o[e][tk][dg][q] *= al; o[e][tk][dg][2 + q] *= al; }
					}
		}
		uint32_t pb[2][NT][2][2];
#pragma unroll
		for (int e = 0; e < 2; ++e)
#pragma unroll
			for (int tk = 0; tk < NT; ++tk) {
				const float n0 = m[e][tk][0] == -INFINITY ? 0.f : -m[e][tk][0];
				const float n1 = m[e][tk][1] == -INFINITY ? 0.f : -m[e][tk][1];
#pragma unroll
				for (int mt = 0; mt < 2; ++mt) {
					const float p0v = ex2(fmaf(sc[e][mt][tk][0], scale, n0));
					const float p1v = ex2(fmaf(sc[e][mt][tk][1], scale, n1));
					const float p2v = ex2(fmaf(sc[e][mt][tk][2], scale, n0));
					const float p3v = ex2(fmaf(sc[e][mt][tk][3], scale, n1));
					l[e][tk][0] += p0v + p2v;
					l[e][tk][1] += p1v + p3v;
					pb[e][tk][mt][0] = movm(pack_h2(p0v, p1v));
					pb[e][tk][mt][1] = movm(pack_h2(p2v, p3v));
				}
			}
#pragma unroll
		for (int e = 0; e < 2; ++e)
#pragma unroll
			for (int dg = 0; dg < 4; ++dg) {
				const int c = 4 * e + dg;
				uint32_t r0, r1, r2, r3, a0, a1, a2, a3, c0, c1, c2, c3;
				ldsm_x4_t(smem_u32(vt + lane * 128 + ((c ^ (lane & 7)) << 4)), r0, r1, r2, r3);
				f8x4_f16(prmt(r0, 0, 0x3120), a0, a1);
				f8x4_f16(prmt(r1, 0, 0x3120), a2, a3);
				f8x4_f16(prmt(r2, 0, 0x3120), c0, c1);
				f8x4_f16(prmt(r3, 0, 0x3120), c2, c3);
#pragma unroll
				for (int tk = 0; tk < NT; ++tk) {
					mma16816(o[e][tk][dg], a0, a1, a2, a3, pb[e][tk][0][0], pb[e][tk][0][1]);
					mma16816(o[e][tk][dg], c0, c1, c2, c3, pb[e][tk][1][0], pb[e][tk][1][1]);
				}
			}
	}
	cp_commit();
	cp_wait<0>();
	if constexpr (R1I) griddep_launch();
	if constexpr (!SW13C && BK != 1) cluster_arrive_relaxed();
#pragma unroll
	for (int e = 0; e < 2; ++e)
#pragma unroll
		for (int tk = 0; tk < NT; ++tk)
#pragma unroll
			for (int q = 0; q < 2; ++q) {
				float v = l[e][tk][q];
				v += __shfl_xor_sync(0xffffffffu, v, 4);
				v += __shfl_xor_sync(0xffffffffu, v, 8);
				v += __shfl_xor_sync(0xffffffffu, v, 16);
				l[e][tk][q] = v;
			}
	if constexpr (SW13L) {
		{
			const int CL = p.cl, lg = 31 - __clz(CL);
			const int RPC = ROWS >> lg;
			constexpr int LR = ROWS >= 64 ? 6 : (ROWS >= 32 ? 5 : 4);
			const int qs = (int)(blockIdx.x & (CL - 1));
			float* o_w = (float*)(kv_s + warp * (S * TB));
			float* ls_w = o_w + ROWS * OS;
			__syncwarp();
#pragma unroll
			for (int e = 0; e < 2; ++e)
#pragma unroll
				for (int tk = 0; tk < NT; ++tk)
#pragma unroll
					for (int q = 0; q < 2; ++q) {
						const int row = tk * 16 + e * 8 + 2 * t + q;
						const float lv = l[e][tk][q];
						const float iv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
						if (g == 0) ls_w[row] = lv > 0.f ? m[e][tk][q] + __log2f(lv) : -INFINITY;
#pragma unroll
						for (int dg = 0; dg < 4; ++dg)
							*(float2*)(o_w + row * OS + 16 * dg + 2 * g) = make_float2(o[e][tk][dg][q] * iv, o[e][tk][dg][q + 2] * iv);
					}
			__syncwarp();
			cluster_wait();
			const int c13 = lane & 15;
			const uint32_t bar0 = smem_u32(&cmb_bar);
#pragma unroll
			for (int k = 0; k < ROWS / 2; ++k) {
				const int row = (lane >> 4) + 2 * k;
				const int own = row >> (LR - lg), rr = row & (RPC - 1);
				const int slot = (qs * WARPS + warp) * RPC + rr;
				const uint32_t bar = mapa_u32(bar0, own);
				st_async4(mapa_u32(smem_u32(part_o + slot * 64 + 4 * c13), own), *(const float4*)(o_w + row * OS + 4 * c13), bar);
				if (c13 == 0) st_async1(mapa_u32(smem_u32(part_lse + slot), own), ls_w[row], bar);
			}
		}
	} else if constexpr (SW13S) {
		__syncwarp();
		float* o_w = (float*)(kv_s + warp * (S * TB));
		if (g == 0) {
#pragma unroll
			for (int e = 0; e < 2; ++e)
#pragma unroll
				for (int tk = 0; tk < NT; ++tk)
#pragma unroll
					for (int q = 0; q < 2; ++q) {
						o_w[ROWS * OS + tk * 16 + e * 8 + 2 * t + q] = m[e][tk][q];
						o_w[ROWS * OS + ROWS + tk * 16 + e * 8 + 2 * t + q] = l[e][tk][q];
					}
		}
#pragma unroll
		for (int e = 0; e < 2; ++e)
#pragma unroll
			for (int tk = 0; tk < NT; ++tk)
#pragma unroll
				for (int dg = 0; dg < 4; ++dg)
#pragma unroll
					for (int q = 0; q < 2; ++q)
						*(float2*)(o_w + (tk * 16 + e * 8 + 2 * t + q) * OS + 16 * dg + 2 * g) =
							make_float2(o[e][tk][dg][q], o[e][tk][dg][q + 2]);
		__syncthreads();
		{
			constexpr int DPT = ROWS * 64 / (WARPS * 32);
			constexpr int TPR = 64 / DPT;
			const int r = tid / TPR, d0 = (tid % TPR) * DPT;
			float M = -INFINITY;
#pragma unroll
			for (int w = 0; w < WARPS; ++w) M = fmaxf(M, ((const float*)(kv_s + w * (S * TB)))[ROWS * OS + r]);
			float acc[DPT];
#pragma unroll
			for (int i = 0; i < DPT; ++i) acc[i] = 0.f;
			float Ls = 0.f;
#pragma unroll
			for (int w = 0; w < WARPS; ++w) {
				const float* ow = (const float*)(kv_s + w * (S * TB));
				const float mw = ow[ROWS * OS + r];
				const float wt = (mw == -INFINITY) ? 0.f : ex2(mw - M);
				Ls += wt * ow[ROWS * OS + ROWS + r];
#pragma unroll
				for (int i = 0; i < DPT; i += 4) {
					const float4 v = *(const float4*)(ow + r * OS + d0 + i);
					acc[i] += wt * v.x; acc[i + 1] += wt * v.y; acc[i + 2] += wt * v.z; acc[i + 3] += wt * v.w;
				}
			}
			const float inv = Ls > 0.f ? __fdividef(1.f, Ls) : 0.f;
			const float lse = Ls > 0.f ? M + __log2f(Ls) : -INFINITY;
			constexpr int LR = ROWS >= 64 ? 6 : (ROWS >= 32 ? 5 : 4);
			const int CL = p.cl, lg = 31 - __clz(CL);
			const int RPC = ROWS >> lg;
			const int own = r >> (LR - lg), rr = r & (RPC - 1);
			const int qs = (int)(blockIdx.x & (CL - 1));
			cluster_wait();
			const uint32_t bar = mapa_u32(smem_u32(&cmb_bar), own);
			const uint32_t dst = mapa_u32(smem_u32(part_o + (qs * RPC + rr) * 64 + d0), own);
#pragma unroll
			for (int i = 0; i < DPT; i += 4)
				st_async4(dst + i * 4, make_float4(acc[i] * inv, acc[i + 1] * inv, acc[i + 2] * inv, acc[i + 3] * inv), bar);
			if (d0 == 0) st_async1(mapa_u32(smem_u32(part_lse + qs * RPC + rr), own), lse, bar);
		}
	} else {
		__syncthreads();
		float* o_s = (float*)kv_s;
		if (g == 0) {
#pragma unroll
			for (int e = 0; e < 2; ++e)
#pragma unroll
				for (int tk = 0; tk < NT; ++tk)
#pragma unroll
					for (int q = 0; q < 2; ++q) {
						m_s[warp][tk * 16 + e * 8 + 2 * t + q] = m[e][tk][q];
						l_s[warp][tk * 16 + e * 8 + 2 * t + q] = l[e][tk][q];
					}
		}
#pragma unroll
		for (int e = 0; e < 2; ++e)
#pragma unroll
			for (int tk = 0; tk < NT; ++tk)
#pragma unroll
				for (int dg = 0; dg < 4; ++dg)
#pragma unroll
					for (int q = 0; q < 2; ++q)
						*(float2*)(o_s + (warp * ROWS + tk * 16 + e * 8 + 2 * t + q) * OS + 16 * dg + 2 * g) =
							make_float2(o[e][tk][dg][q], o[e][tk][dg][q + 2]);
		__syncthreads();
		{
			constexpr int DPT = ROWS * 64 / (WARPS * 32);
			constexpr int TPR = 64 / DPT;
			const int r = tid / TPR, d0 = (tid % TPR) * DPT;
			float M = -INFINITY;
#pragma unroll
			for (int w = 0; w < WARPS; ++w) M = fmaxf(M, m_s[w][r]);
			float acc[DPT];
#pragma unroll
			for (int i = 0; i < DPT; ++i) acc[i] = 0.f;
			float Ls = 0.f;
#pragma unroll
			for (int w = 0; w < WARPS; ++w) {
				const float wt = (m_s[w][r] == -INFINITY) ? 0.f : ex2(m_s[w][r] - M);
				Ls += wt * l_s[w][r];
#pragma unroll
				for (int i = 0; i < DPT; i += 4) {
					const float4 v = *(const float4*)(o_s + (w * ROWS + r) * OS + d0 + i);
					acc[i] += wt * v.x; acc[i + 1] += wt * v.y; acc[i + 2] += wt * v.z; acc[i + 3] += wt * v.w;
				}
			}
			if constexpr (BK == 1) {
				float* pb = (float*)(kv_s + 36864);
				const float f = M == -INFINITY ? 0.f : ex2(fminf(M, 126.f));
#pragma unroll
				for (int i = 0; i < DPT; i += 4) *(float4*)(pb + r * 72 + d0 + i) = make_float4(acc[i] * f, acc[i + 1] * f, acc[i + 2] * f, acc[i + 3] * f);
				if (d0 == 0) { *(float4*)(pb + r * 72 + 64) = make_float4(Ls * f, 0.f, 0.f, 0.f); *(float4*)(pb + r * 72 + 68) = make_float4(0.f, 0.f, 0.f, 0.f); }
				sx_bk_fin<WARPS * 32, ROWS>(p, b, hp, jq, pb, gate_s, GCAP, vsc);
				return;
			}
			const float inv = Ls > 0.f ? __fdividef(1.f, Ls) : 0.f;
			const float lse = Ls > 0.f ? M + __log2f(Ls) : -INFINITY;
			constexpr int LR = ROWS >= 64 ? 6 : (ROWS >= 32 ? 5 : 4);
			const int CL = p.cl, lg = 31 - __clz(CL);
			const int RPC = ROWS >> lg;
			const int own = r >> (LR - lg), rr = r & (RPC - 1);
			const int qs = (int)(blockIdx.x & (CL - 1));
			cluster_wait();
			const uint32_t bar = mapa_u32(smem_u32(&cmb_bar), own);
			const uint32_t dst = mapa_u32(smem_u32(part_o + (qs * RPC + rr) * 64 + d0), own);
#pragma unroll
			for (int i = 0; i < DPT; i += 4)
				st_async4(dst + i * 4, make_float4(acc[i] * inv, acc[i + 1] * inv, acc[i + 2] * inv, acc[i + 3] * inv), bar);
			if (d0 == 0) st_async1(mapa_u32(smem_u32(part_lse + qs * RPC + rr), own), lse, bar);
		}
	}
	if constexpr (SW13F || SW13L) finish_dec_f<WARPS * 32, ROWS, SW13L ? WARPS : 1>(p, b, hp, jq, part_o, part_lse, gate_s, GCAP, vsc, &cmb_bar);
	else if constexpr (WARPS == 8 && S == 2 && TS && NT == 1 && SL && BK == 0) {
		if (p.cl == 8 && p.nsplit == 8) ats_fin_r6(p, b, hp, jq, part_o, part_lse, gate_s, vsc, &cmb_bar);
		else finish_dec<WARPS * 32, ROWS, BK>(p, b, hp, jq, part_o, part_lse, gate_s, GCAP, vsc, &cmb_bar);
	}
	else finish_dec<WARPS * 32, ROWS, BK>(p, b, hp, jq, part_o, part_lse, gate_s, GCAP, vsc, &cmb_bar);
}

// Attention for L = 1: wrapper over attn_decode_body.
template <int WARPS, int S, bool TS, int NT, bool SL>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 4 ? (S == 2 ? 3 : 2) : 1) attn_decode(Params p) {
	attn_decode_body<WARPS, S, TS, NT, SL, 0>(p);
}

// attn_decode with the BK variant of attn_decode_body.
template <int WARPS, int S, bool TS, int NT, bool SL, int BK>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 4 ? (S == 2 ? 3 : 2) : 1) attn_decode_bk(Params p) {
	attn_decode_body<WARPS, S, TS, NT, SL, BK>(p);
}

// Attention for L > 1 on 64-key tiles, 8 warps per CTA.
template <int S, bool SL>
__global__ void __launch_bounds__(256, 2) attn_verify_wg(Params p) {
	extern __shared__ __align__(1024) uint8_t smem[];
	constexpr int TK = 64;
	constexpr int TB = TK * 256;
	constexpr int PR = 2 * S;
	uint8_t* kv_s = smem;
	constexpr int VTB = 72 * 64;
	uint8_t* vt_s = smem + S * TB;
	uint8_t* qw_s = vt_s + 4 * VTB;
	int* pidx_s = (int*)(qw_s + 4 * 4096);
	uint8_t* q_s = vt_s;
	uint8_t* qlo_s = q_s + 8 * 16 * 64;
	uint8_t* knew_s = (uint8_t*)(pidx_s + PR * TK);
	uint8_t* vnew_s = knew_s + 8 * 128;
	float* rope_s = (float*)(vnew_s + 8 * 128);
	uint8_t* gate_s = (uint8_t*)(rope_s + 8 * 64);
	const int split = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
	const int e = warp >> 2, w = warp & 3;
	const int L = p.L;
	const int p0 = p.seq_lens[b];
	const int kend = p0 + L;
	const int W = SL ? p.window : 0;
	const int kstart = W > 0 ? max(0, p0 - W + 1) : 0;
	const int nk = kend - kstart;
	const int ntiles = (nk + TK - 1) / TK;
	const int T0 = (int)((unsigned)(ntiles * split) / (unsigned)p.nsplit);
	const int T1 = (int)((unsigned)(ntiles * (split + 1)) / (unsigned)p.nsplit);
	const int nt = T1 - T0;
	const int* ptb = p.page_table + (size_t)b * p.max_pages;
	const int ps = p.page_size;
	const size_t rowb = (size_t)p.Hkv * 64;
	const uint8_t* kbase = p.k_cache + hp * 128;
	const uint8_t* vbase = p.v_cache + hp * 128;
	auto tile_lo = [&](int i) { return kstart + (T0 + i) * TK; };
	const int lg = p.ps_lg, pmask = ps - 1;
	const int fkey = tid >> 3, fch = tid & 7;
	const uint32_t fsoff = fkey * 128 + ((fch ^ (fkey & 7)) << 4);
	const uint8_t* fkb = kbase + fch * 16;
	const uint8_t* fvb = vbase + fch * 16;
	auto issue_fast = [&](int i, int lo) {
		const int* pi = pidx_s + (i % PR) * TK;
		const uint32_t kt = smem_u32(kv_s + (i % S) * TB) + fsoff;
		int r0 = pi[fkey], r1 = pi[fkey + 32];
		if (lg > 0) { r0 = (r0 << lg) | ((lo + fkey) & pmask); r1 = (r1 << lg) | ((lo + fkey + 32) & pmask); }
		const size_t o0 = (size_t)r0 * rowb, o1 = (size_t)r1 * rowb;
		cp_async16(kt, fkb + o0);
		cp_async16(kt + TK * 128, fvb + o0);
		cp_async16(kt + 32 * 128, fkb + o1);
		cp_async16(kt + TK * 128 + 32 * 128, fvb + o1);
	};
	auto issue_pidx = [&](int i) {
		if (i < nt && tid < TK) {
			const int pos = tile_lo(i) + tid;
			const bool ok = pos < kend;
			cp_async4(smem_u32(pidx_s + (i % PR) * TK + tid), ptb + (ok ? pg_div(p, pos) : 0), ok);
		}
	};
	auto issue_kv = [&](int i, int mode) {
		if (i < nt) {
			const int lo = tile_lo(i);
			uint8_t* kt = kv_s + (i % S) * TB;
			uint8_t* vt = kt + TK * 128;
			const int* pi = pidx_s + (i % PR) * TK;
#pragma unroll
			for (int r = 0; r < TK * 8 / 256; ++r) {
				const int c = tid + 256 * r;
				const int key = c >> 3, ch = c & 7;
				const int pos = lo + key;
				const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
				if (pos < p0) {
					if (mode != 2) {
						const size_t row = (size_t)pi[key] * ps + (pos - pg_div(p, pos) * ps);
						cp_async16(smem_u32(kt + off), kbase + row * rowb + ch * 16);
						cp_async16(smem_u32(vt + off), vbase + row * rowb + ch * 16);
					}
				} else if (mode != 1) {
					if (pos < kend) {
						*(uint4*)(kt + off) = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
						*(uint4*)(vt + off) = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
					} else {
						*(uint4*)(kt + off) = make_uint4(0, 0, 0, 0);
						*(uint4*)(vt + off) = make_uint4(0, 0, 0, 0);
					}
				}
			}
		}
	};
	griddep_launch();
	const float ksc = *p.k_scale, vsc = *p.v_scale;
	const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
	ProLoad<5> pl;
	const bool early = !SL && !(p.flags & FLAG_PDL);
	auto pro_fill = [&]() {
		if (L < 8)
			for (int i = tid; i < 4 * 4096 / 16; i += 256) ((uint4*)qw_s)[i] = make_uint4(0, 0, 0, 0);
		for (int i = tid; i < 4 * 512 / 16; i += 256)
			*(uint4*)(vt_s + (i >> 5) * VTB + 4096 + (i & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
	};
#pragma unroll 1
	for (int i = 0; i < S - 1; ++i) { issue_pidx(i); cp_commit(); }
	if (early) {
		prologue_load<256, 5>(p, b, hp, split == 0, -1, pl);
		preload_gate<256, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 4096);
		pro_fill();
		rope_table<256>(p, p0, invf, rope_s);
		__syncthreads();
		prologue_compute_r<256, 5, false>(p, hp, split == 0, -1, pl, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
	}
#pragma unroll 1
	for (int i = 0; i < S - 1; ++i) {
		cp_wait<S - 2>();
		__syncthreads();
		issue_pidx(i + S - 1);
		issue_kv(i, 1);
		cp_commit();
	}
	griddep_wait();
	if (!early) {
		prologue_load<256, 5>(p, b, hp, split == 0, -1, pl);
		preload_gate<256, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 4096);
		pro_fill();
	}
	if (!early) rope_table<256>(p, p0, invf, rope_s);
	__syncthreads();
	if (!early) prologue_compute_r<256, 5, false>(p, hp, split == 0, -1, pl, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
	__syncthreads();
#pragma unroll 1
	for (int i = 0; i < S - 1; ++i) issue_kv(i, 2);
	const int tokA = 2 * w, tokB = 2 * w + 1;
	fence_async_smem();
	float mA = -INFINITY, mB = -INFINITY;
	uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
	float o[36], sacc[32];
#pragma unroll
	for (int i = 0; i < 36; ++i) o[i] = 0.f;
	const float scale = p.sm_scale * ksc * 1.4426950408889634f;
	const int qposA = p0 + tokA, qposB = p0 + tokB;
	const uint32_t vt_base = smem_u32(vt_s + e * 2 * VTB);
	for (int i = 0; i < nt; ++i) {
		cp_wait<S - 2>();
		fence_async_smem();
		__syncthreads();
		if (i == 0) { PROF_MARK(2); PROF_C(6); }
		const uint8_t* kt = kv_s + (i % S) * TB;
		const uint8_t* vt = kt + TK * 128;
		const int lo = tile_lo(i);
		const uint32_t kaddr = smem_u32(kt) + 64 * e;
		const uint32_t qaddr = smem_u32(qw_s) + 4096 * e;
		wgmma64x2_ss(sacc, gmma_desc(qaddr, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
			gmma_desc(qaddr + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 0);
		if (p.flags & FLAG_Q_HP)
			wgmma64x2_ss(sacc, gmma_desc(qaddr + 8192, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
				gmma_desc(qaddr + 8192 + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 1);
		issue_pidx(i + 2 * S - 2);
		{
			const int j = i + S - 1;
			if (j < nt) {
				const int lj = tile_lo(j);
				if (lg >= 0 && lj + TK <= p0) issue_fast(j, lj); else issue_kv(j, 0);
			}
		}
		cp_commit();
		{
			uint8_t* vtb = vt_s + e * 2 * VTB + (i & 1) * VTB;
			const int c = 4 * e + w;
#pragma unroll
			for (int kk = 0; kk < 2; ++kk) {
				const int key = 32 * kk + lane;
				uint32_t r0, r1, r2, r3;
				ldsm_x4_t(smem_u32(vt + key * 128 + ((c ^ (key & 7)) << 4)), r0, r1, r2, r3);
				const int d0 = 16 * w + 2 * g;
				const int sw = (d0 >> 1) & 3;
				uint8_t* row0 = vtb + d0 * 64;
				uint8_t* row1 = row0 + 64;
				*(uint32_t*)(row0 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x6420);
				*(uint32_t*)(row1 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x7531);
				*(uint32_t*)(row0 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x6420);
				*(uint32_t*)(row1 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x7531);
			}
		}
		fence_async_smem();
		wg_wait<0>();
		fence_regs<32>(sacc);
		fence_regs<36>(o);
		fence_u32<8>(&pa[0][0]);
		named_bar(1 + e, 128);
		const int hiA = min(qposA, kend - 1) - lo, hiB = min(qposB, kend - 1) - lo;
		const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
		if (loA > 0 || loB > 0 || hiA < TK - 1 || hiB < TK - 1) {
#pragma unroll
			for (int j = 0; j < 8; ++j) {
				if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
				for (int c = 0; c < 2; ++c) {
					const int off = 8 * j + 2 * t + c;
					if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
					if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
				}
			}
		}
		float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
			mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
		}
		mxA *= scale; mxB *= scale;
		if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
			mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
			mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
			mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
			mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
			const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
			const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
			const float alA = ex2(mA - msA), alB = ex2(mB - msB);
			mA = mnA; mB = mnB;
#pragma unroll
			for (int j = 0; j < 9; ++j) {
				o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
			}
		}
		const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
			sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
			sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
			sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
		}
#pragma unroll
		for (int kk = 0; kk < 2; ++kk) {
			const float* d0 = sacc + 16 * kk;
			pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
			pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
			pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
			pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
		}
		const uint32_t vaddr = vt_base + (i & 1) * VTB;
		wgmma72x2(o, pa[0], pa[1], gmma_desc(vaddr, 16, 512, 2), gmma_desc(vaddr + 32, 16, 512, 2));
	}
	wg_wait<0>();
	fence_regs<36>(o);
	fence_u32<8>(&pa[0][0]);
	cp_commit();
	cp_wait<0>();
	const float lA = o[32], lB = o[34];
	__syncthreads();
	float* part_o = (float*)kv_s;
	float* part_lse = part_o + 128 * 64;
	{
		const float invA = lA > 0.f ? 1.f / lA : 0.f, invB = lB > 0.f ? 1.f / lB : 0.f;
		const int rA = tokA * 16 + e * 8 + g, rB = tokB * 16 + e * 8 + g;
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			*(float2*)(part_o + rA * 64 + 8 * j + 2 * t) = make_float2(o[4 * j] * invA, o[4 * j + 1] * invA);
			*(float2*)(part_o + rB * 64 + 8 * j + 2 * t) = make_float2(o[4 * j + 2] * invB, o[4 * j + 3] * invB);
		}
		if (t == 0) {
			part_lse[rA] = lA > 0.f ? mA + __log2f(lA) : -INFINITY;
			part_lse[rB] = lB > 0.f ? mB + __log2f(lB) : -INFINITY;
		}
	}
	finish<256, 128>(p, b, hp, 0, part_o, part_lse, gate_s, 4096, vsc, (float*)(kv_s + 40960));
}

// Attention for L > 1 on 64-key tiles, 9 warps with a producer warp.
template <int S, bool SL>
__global__ void __maxnreg__(112) attn_verify_ws(Params p) {
	extern __shared__ __align__(1024) uint8_t smem[];
	constexpr int TK = 64;
	constexpr int TB = TK * 256;
	constexpr int VTB = 72 * 64;
	uint8_t* kv_s = smem;
	uint8_t* vt_s = smem + S * TB;
	uint8_t* qw_s = vt_s + 4 * VTB;
	uint8_t* knew_s = qw_s + 4 * 4096;
	uint8_t* vnew_s = knew_s + 8 * 128;
	float* rope_s = (float*)(vnew_s + 8 * 128);
	uint8_t* gate_s = (uint8_t*)(rope_s + 8 * 64);
	__shared__ __align__(8) uint64_t full_b[S], empty_b[S];
	const int split = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
	const int L = p.L;
	const int p0 = p.seq_lens[b];
	const int kend = p0 + L;
	const int W = SL ? p.window : 0;
	const int kstart = W > 0 ? max(0, p0 - W + 1) : 0;
	const int nk = kend - kstart;
	const int ntiles = (nk + TK - 1) / TK;
	const int T0 = mdiv(ntiles * split, p.ns_m, p.ns_s);
	const int T1 = mdiv(ntiles * (split + 1), p.ns_m, p.ns_s);
	const int nt = T1 - T0;
	const int ps = p.page_size;
	const size_t rowb = (size_t)p.Hkv * 64;
	auto tile_lo = [&](int i) { return kstart + (T0 + i) * TK; };
	if (tid == 256) {
#pragma unroll
		for (int s = 0; s < S; ++s) { mbar_init(&full_b[s], 32); mbar_init(&empty_b[s], 2); }
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	griddep_launch();
	if (warp == 8) {
		const int* ptb = p.page_table + (size_t)b * p.max_pages;
		const uint8_t* kbase = p.k_cache + hp * 128;
		const uint8_t* vbase = p.v_cache + hp * 128;
		int rw[4][2];
		auto ldp = [&](int i, int* d) {
#pragma unroll
			for (int u = 0; u < 2; ++u) {
				const int pos = tile_lo(i) + lane + 32 * u;
				d[u] = (i < nt && pos < p0) ? ptb[pos / ps] * ps + pos % ps : 0;
			}
		};
#pragma unroll
		for (int j = 0; j < 3; ++j) ldp(j, rw[j]);
		for (int i0 = 0; i0 < nt; i0 += 4) {
#pragma unroll
			for (int jj = 0; jj < 4; ++jj) {
				const int i = i0 + jj;
				if (i >= nt) break;
				ldp(i + 3, rw[(jj + 3) & 3]);
				const int s = i % S;
				if (i >= S) mbar_wait(&empty_b[s], ((i / S) - 1) & 1);
				uint8_t* kt = kv_s + s * TB;
				const int lo = tile_lo(i);
#pragma unroll
				for (int it = 0; it < 16; ++it) {
					const int kl = it * 4 + (lane >> 3), ch = lane & 7;
					const int row = __shfl_sync(0xffffffffu, it < 8 ? rw[jj][0] : rw[jj][1], kl & 31);
					if (lo + kl < p0) {
						const uint32_t off = kl * 128 + ((ch ^ (kl & 7)) << 4);
						cp_async16(smem_u32(kt + off), kbase + (size_t)row * rowb + ch * 16);
						cp_async16(smem_u32(kt + TK * 128 + off), vbase + (size_t)row * rowb + ch * 16);
					}
				}
				cp_async_mbar_arrive(&full_b[s]);
			}
		}
		finish<256, 128>(p, b, hp, 0, (float*)kv_s, (float*)kv_s + 128 * 64, gate_s, 4096, 0.f, (float*)(kv_s + 40960));
		return;
	}
	const int e = warp >> 2, w = warp & 3;
	const float ksc = *p.k_scale, vsc = *p.v_scale;
	const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
	ProLoad<5> pl;
	const bool early = !SL && !(p.flags & FLAG_PDL);
	if (early) {
		prologue_load<256, 5>(p, b, hp, split == 0, -1, pl);
		preload_gate<256, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 4096);
		cp_commit();
	}
	griddep_wait();
	if (!early) {
		prologue_load<256, 5>(p, b, hp, split == 0, -1, pl);
		preload_gate<256, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 4096);
		cp_commit();
	}
	if (L < 8)
		for (int i = tid; i < 4 * 4096 / 16; i += 256) ((uint4*)qw_s)[i] = make_uint4(0, 0, 0, 0);
	for (int i = tid; i < 4 * 512 / 16; i += 256)
		*(uint4*)(vt_s + (i >> 5) * VTB + 4096 + (i & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
	rope_table<256>(p, p0, invf, rope_s);
	named_bar(3, 256);
	prologue_compute<256, 5, false>(p, hp, split == 0, -1, pl, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
	named_bar(3, 256);
	fence_async_smem();
	const int tokA = 2 * w, tokB = 2 * w + 1;
	float mA = -INFINITY, mB = -INFINITY;
	uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
	float o[36], sacc[32];
#pragma unroll
	for (int i = 0; i < 36; ++i) o[i] = 0.f;
	const float scale = p.sm_scale * ksc * 1.4426950408889634f;
	const int qposA = p0 + tokA, qposB = p0 + tokB;
	const uint32_t vt_base = smem_u32(vt_s + e * 2 * VTB);
	for (int i = 0; i < nt; ++i) {
		const int s = i % S;
		mbar_wait(&full_b[s], (i / S) & 1);
		uint8_t* kt = kv_s + s * TB;
		const uint8_t* vt = kt + TK * 128;
		const int lo = tile_lo(i);
		if (lo + TK > p0) {
#pragma unroll
			for (int r = 0; r < 2; ++r) {
				const int c = tid + 256 * r;
				const int key = c >> 3, ch = c & 7;
				const int pos = lo + key;
				if (pos >= p0) {
					const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
					uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
					if (pos < kend) {
						kk = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
						vv = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
					}
					*(uint4*)(kt + off) = kk;
					*(uint4*)(kt + TK * 128 + off) = vv;
				}
			}
			fence_async_smem();
			named_bar(3, 256);
		}
		const uint32_t kaddr = smem_u32(kt) + 64 * e;
		const uint32_t qaddr = smem_u32(qw_s) + 4096 * e;
		wgmma64x2_ss(sacc, gmma_desc(qaddr, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
			gmma_desc(qaddr + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 0);
		if (p.flags & FLAG_Q_HP)
			wgmma64x2_ss(sacc, gmma_desc(qaddr + 8192, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
				gmma_desc(qaddr + 8192 + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 1);
		{
			uint8_t* vtb = vt_s + e * 2 * VTB + (i & 1) * VTB;
			const int c = 4 * e + w;
#pragma unroll
			for (int kk = 0; kk < 2; ++kk) {
				const int key = 32 * kk + lane;
				uint32_t r0, r1, r2, r3;
				ldsm_x4_t(smem_u32(vt + key * 128 + ((c ^ (key & 7)) << 4)), r0, r1, r2, r3);
				const int d0 = 16 * w + 2 * g;
				const int sw = (d0 >> 1) & 3;
				uint8_t* row0 = vtb + d0 * 64;
				uint8_t* row1 = row0 + 64;
				*(uint32_t*)(row0 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x6420);
				*(uint32_t*)(row1 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x7531);
				*(uint32_t*)(row0 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x6420);
				*(uint32_t*)(row1 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x7531);
			}
		}
		fence_async_smem();
		wg_wait<0>();
		fence_regs<32>(sacc);
		fence_regs<36>(o);
		fence_u32<8>(&pa[0][0]);
		named_bar(1 + e, 128);
		if ((tid & 127) == 0) mbar_arrive(&empty_b[s]);
		const int hiA = min(qposA, kend - 1) - lo, hiB = min(qposB, kend - 1) - lo;
		const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
		if (loA > 0 || loB > 0 || hiA < TK - 1 || hiB < TK - 1) {
#pragma unroll
			for (int j = 0; j < 8; ++j) {
				if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
				for (int c = 0; c < 2; ++c) {
					const int off = 8 * j + 2 * t + c;
					if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
					if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
				}
			}
		}
		float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
			mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
		}
		mxA *= scale; mxB *= scale;
		if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
			mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
			mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
			mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
			mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
			const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
			const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
			const float alA = ex2(mA - msA), alB = ex2(mB - msB);
			mA = mnA; mB = mnB;
#pragma unroll
			for (int j = 0; j < 9; ++j) {
				o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
			}
		}
		const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
			sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
			sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
			sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
		}
#pragma unroll
		for (int kk = 0; kk < 2; ++kk) {
			const float* d0 = sacc + 16 * kk;
			pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
			pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
			pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
			pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
		}
		const uint32_t vaddr = vt_base + (i & 1) * VTB;
		wgmma72x2(o, pa[0], pa[1], gmma_desc(vaddr, 16, 512, 2), gmma_desc(vaddr + 32, 16, 512, 2));
	}
	wg_wait<0>();
	fence_regs<36>(o);
	fence_u32<8>(&pa[0][0]);
	cp_wait<0>();
	const float lA = o[32], lB = o[34];
	named_bar(3, 256);
	float* part_o = (float*)kv_s;
	float* part_lse = part_o + 128 * 64;
	{
		const float invA = lA > 0.f ? 1.f / lA : 0.f, invB = lB > 0.f ? 1.f / lB : 0.f;
		const int rA = tokA * 16 + e * 8 + g, rB = tokB * 16 + e * 8 + g;
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			*(float2*)(part_o + rA * 64 + 8 * j + 2 * t) = make_float2(o[4 * j] * invA, o[4 * j + 1] * invA);
			*(float2*)(part_o + rB * 64 + 8 * j + 2 * t) = make_float2(o[4 * j + 2] * invB, o[4 * j + 3] * invB);
		}
		if (t == 0) {
			part_lse[rA] = lA > 0.f ? mA + __log2f(lA) : -INFINITY;
			part_lse[rB] = lB > 0.f ? mB + __log2f(lB) : -INFINITY;
		}
	}
	finish<256, 128>(p, b, hp, 0, part_o, part_lse, gate_s, 4096, vsc, (float*)(kv_s + 40960));
}

template <int R>
struct ProLoad4 {
	uint4 u[R][4];
	long long crow[R];
};

template <int THREADS, int R>
DEV void prologue_load4(const Params& p, int b, int hp, bool write, ProLoad4<R>& pl) {
	const int tid = threadIdx.x, sub = tid & 3, grp = tid >> 2;
	constexpr int GROUPS = THREADS / 4;
	const int L = p.L, nq = L * 16, nkv = L * 2, total = nq + 2 * nkv;
	const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
#pragma unroll
	for (int i = 0; i < R; ++i) {
		const int task = grp + i * GROUPS;
		pl.crow[i] = 0;
#pragma unroll
		for (int k = 0; k < 4; ++k) pl.u[i][k] = make_uint4(0, 0, 0, 0);
		if (task < total) {
			int j, kind, idx;
			if (task < nq) { kind = 0; j = task >> 4; idx = task & 15; }
			else if (task < nq + nkv) { kind = 1; j = (task - nq) >> 1; idx = (task - nq) & 1; }
			else { kind = 2; j = (task - nq - nkv) >> 1; idx = (task - nq - nkv) & 1; }
			const int col = kind == 0 ? (hp * 16 + idx) * 64
				: (kind == 1 ? p.Hq * 64 + (hp * 2 + idx) * 64 : p.Hq * 64 + p.Hkv * 64 + (hp * 2 + idx) * 64);
			const size_t el = (size_t)(b * L + j) * stride + col + sub * 16;
			if (p.flags & FLAG_QKV_F32) {
				const float* srcp = (const float*)p.qkv + el;
#pragma unroll
				for (int k = 0; k < 4; ++k) pl.u[i][k] = ldg_nc16(srcp + 4 * k);
			} else {
				const __nv_bfloat16* srcp = (const __nv_bfloat16*)p.qkv + el;
				pl.u[i][0] = ldg_nc16(srcp);
				pl.u[i][1] = ldg_nc16(srcp + 8);
			}
			if (kind != 0 && write) pl.crow[i] = p.cache_loc[b * L + j];
		}
	}
}

template <int THREADS, int R>
DEV void prologue_compute4(const Params& p, int hp, bool write, const ProLoad4<R>& pl, const float* rope_s,
	float ksc, float vsc, uint8_t* q_s, uint8_t* qlo_s, uint8_t* knew_s, uint8_t* vnew_s) {
	const int tid = threadIdx.x, sub = tid & 3, grp = tid >> 2;
	constexpr int GROUPS = THREADS / 4;
	const unsigned mask = 0xFu << ((tid & 31) & ~3);
	const int L = p.L, nq = L * 16, nkv = L * 2, total = nq + 2 * nkv;
#pragma unroll 1
	for (int i = 0; i < R; ++i) {
		const int task = grp + i * GROUPS;
		if (task >= total) break;
		uint4 u0 = pl.u[0][0], u1 = pl.u[0][1], u2 = pl.u[0][2], u3 = pl.u[0][3];
		long long crow = pl.crow[0];
#pragma unroll
		for (int jj = 1; jj < R; ++jj)
			if (i == jj) { u0 = pl.u[jj][0]; u1 = pl.u[jj][1]; u2 = pl.u[jj][2]; u3 = pl.u[jj][3]; crow = pl.crow[jj]; }
		float xv[16];
		if (p.flags & FLAG_QKV_F32) {
			xv[0] = __uint_as_float(u0.x); xv[1] = __uint_as_float(u0.y); xv[2] = __uint_as_float(u0.z); xv[3] = __uint_as_float(u0.w);
			xv[4] = __uint_as_float(u1.x); xv[5] = __uint_as_float(u1.y); xv[6] = __uint_as_float(u1.z); xv[7] = __uint_as_float(u1.w);
			xv[8] = __uint_as_float(u2.x); xv[9] = __uint_as_float(u2.y); xv[10] = __uint_as_float(u2.z); xv[11] = __uint_as_float(u2.w);
			xv[12] = __uint_as_float(u3.x); xv[13] = __uint_as_float(u3.y); xv[14] = __uint_as_float(u3.z); xv[15] = __uint_as_float(u3.w);
		} else {
			xv[0] = bf2f(u0.x, 0); xv[1] = bf2f(u0.x, 1); xv[2] = bf2f(u0.y, 0); xv[3] = bf2f(u0.y, 1);
			xv[4] = bf2f(u0.z, 0); xv[5] = bf2f(u0.z, 1); xv[6] = bf2f(u0.w, 0); xv[7] = bf2f(u0.w, 1);
			xv[8] = bf2f(u1.x, 0); xv[9] = bf2f(u1.x, 1); xv[10] = bf2f(u1.y, 0); xv[11] = bf2f(u1.y, 1);
			xv[12] = bf2f(u1.z, 0); xv[13] = bf2f(u1.z, 1); xv[14] = bf2f(u1.w, 0); xv[15] = bf2f(u1.w, 1);
		}
		float sa = 0.f, sb = 0.f;
#pragma unroll
		for (int k = 0; k < 8; ++k) sa += xv[k] * xv[k];
#pragma unroll
		for (int k = 0; k < 8; ++k) sb += xv[8 + k] * xv[8 + k];
		float ss = sa + sb;
		ss += __shfl_xor_sync(mask, ss, 1);
		ss += __shfl_xor_sync(mask, ss, 2);
		int j, kind, idx;
		if (task < nq) { kind = 0; j = task >> 4; idx = task & 15; }
		else if (task < nq + nkv) { kind = 1; j = (task - nq) >> 1; idx = (task - nq) & 1; }
		else { kind = 2; j = (task - nq - nkv) >> 1; idx = (task - nq - nkv) & 1; }
		if (kind != 2) {
			const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
			for (int k = 0; k < 16; ++k) xv[k] *= r;
			if (p.rope) {
				const float4 c4a = *(const float4*)(rope_s + j * 64 + sub * 8);
				const float4 c4b = *(const float4*)(rope_s + j * 64 + sub * 8 + 4);
				const float4 s4a = *(const float4*)(rope_s + j * 64 + 32 + sub * 8);
				const float4 s4b = *(const float4*)(rope_s + j * 64 + 32 + sub * 8 + 4);
				const float cs[8] = {c4a.x, c4a.y, c4a.z, c4a.w, c4b.x, c4b.y, c4b.z, c4b.w};
				const float sn[8] = {s4a.x, s4a.y, s4a.z, s4a.w, s4b.x, s4b.y, s4b.z, s4b.w};
#pragma unroll
				for (int k = 0; k < 8; ++k) {
					const float e = xv[2 * k], o = xv[2 * k + 1];
					xv[2 * k] = e * cs[k] - o * sn[k];
					xv[2 * k + 1] = e * sn[k] + o * cs[k];
				}
			}
		}
		if (kind != 0) {
			const float sc = kind == 1 ? ksc : vsc;
			const uint32_t sbits = __float_as_uint(sc);
			if ((sbits & 0x807fffffu) == 0u && ((sbits >> 23) - 1u) < 253u) {
				const float rs = __uint_as_float((254u - (sbits >> 23)) << 23);
#pragma unroll
				for (int k = 0; k < 16; ++k) xv[k] *= rs;
			} else {
#pragma unroll 1
				for (int k = 0; k < 16; ++k) {
					const float t = xv[0] / sc;
#pragma unroll
					for (int m = 0; m < 15; ++m) xv[m] = xv[m + 1];
					xv[15] = t;
				}
			}
		}
		uint4 pk;
		pk.x = pack_fp8x4(xv[0], xv[1], xv[2], xv[3]);
		pk.y = pack_fp8x4(xv[4], xv[5], xv[6], xv[7]);
		pk.z = pack_fp8x4(xv[8], xv[9], xv[10], xv[11]);
		pk.w = pack_fp8x4(xv[12], xv[13], xv[14], xv[15]);
		if (kind == 0) {
			const int qr = j * 8 + (idx & 7);
			const uint32_t qoff = (idx >> 3) * 4096 + qr * 64 + ((sub ^ ((qr >> 1) & 3)) << 4);
			*(uint4*)(q_s + qoff) = pk;
			if (p.flags & FLAG_Q_HP) {
				const uint32_t w4[4] = {pk.x, pk.y, pk.z, pk.w};
				uint32_t lo4[4];
#pragma unroll
				for (int k = 0; k < 4; ++k) {
					uint32_t h0, h1;
					f8x4_f16(w4[k], h0, h1);
					const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0));
					const float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
					lo4[k] = pack_fp8x4(xv[4 * k] - f0.x, xv[4 * k + 1] - f0.y, xv[4 * k + 2] - f1.x, xv[4 * k + 3] - f1.y);
				}
				*(uint4*)(qlo_s + qoff) = make_uint4(lo4[0], lo4[1], lo4[2], lo4[3]);
			}
		} else {
			*(uint4*)((kind == 1 ? knew_s : vnew_s) + j * 128 + idx * 64 + sub * 16) = pk;
			if (write)
				*(uint4*)((kind == 1 ? p.k_cache : p.v_cache) + (size_t)crow * (p.Hkv * 64) + (hp * 2 + idx) * 64 + sub * 16) = pk;
		}
	}
}

// Attention for L > 1, 16 worker warps plus PW producer warps with barriers between them.
template <int S, bool SL, int PM = 0, bool PG1 = false, int PW = 4>
__global__ void __launch_bounds__(512 + PW * 32, 1) attn_verify_ws2(Params p) {
	extern __shared__ __align__(1024) uint8_t smem[];
	constexpr int TK = 64;
	constexpr int TB = TK * 256;
	constexpr int VTB = 72 * 64;
	uint8_t* kv_s = smem;
	uint8_t* vt_s = smem + S * TB;
	uint8_t* qw_s = vt_s + 8 * VTB;
	uint8_t* knew_s = qw_s + 4 * 4096;
	uint8_t* vnew_s = knew_s + 8 * 128;
	float* rope_s = (float*)(vnew_s + 8 * 128);
	uint8_t* gate_s = (uint8_t*)(rope_s + 8 * 64);
	uint8_t* fin_s = gate_s + 8192;
	float* fin_lse = (float*)(fin_s + 256 * 128);
	__shared__ __align__(8) uint64_t full_b[S], empty_b[S], pro_b;
	constexpr bool NKPW = SL && PM == 1 && PW == 4;
	if (threadIdx.x == 0) PTG(0);
	const int split = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
	const int L = p.L;
	const int p0 = p.seq_lens[b];
	const int kend = p0 + L;
	const bool nkon = SL && PM == 1 && p.cl == 2 && p.nsplit > 2;
	const int kendt = nkon ? p0 : kend;
	const int W = SL ? p.window : 0;
	const int kstart = W > 0 ? max(0, p0 - W + 1) : 0;
	const int nk = kendt - kstart;
	const int ntiles = (nk + TK - 1) / TK;
	const int T0 = mdiv(ntiles * split, p.ns_m, p.ns_s);
	const int T1 = mdiv(ntiles * (split + 1), p.ns_m, p.ns_s);
	const int nt = T1 - T0;
	const bool nkpw = NKPW && nkon && p.nsplit == 8 && nt <= S - 1;
	const int ps = PG1 ? 1 : p.page_size;
	const size_t rowb = (size_t)p.Hkv * 64;
	auto tile_lo = [&](int i) { return kstart + (T0 + i) * TK; };
	if (tid == 512) {
#pragma unroll
		for (int s = 0; s < S; ++s) { mbar_init(&full_b[s], PW * 32); mbar_init(&empty_b[s], 2); }
		if constexpr (NKPW) mbar_init(&pro_b, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	if (threadIdx.x == 0) PT(1);
	const int pw0 = warp - 16;
	if (warp >= 16) {
		reg_dealloc<NKPW ? 64 : 32>();
		if (lane == 0 && pw0 == 0) { asm volatile("" :: "r"(p0)); PT(15); }
		const int* ptb = p.page_table + (size_t)b * p.max_pages;
		const uint8_t* kbase = p.k_cache + hp * 128 + (lane & 7) * 16;
		const uint8_t* vbase = p.v_cache + hp * 128 + (lane & 7) * 16;
		const int pw = warp - 16;
		int r0, r1, r2;
		auto ldp = [&](int i, int& d) {
			const int pos0 = tile_lo(i) + pw * (64 / PW) + (lane & (64 / PW - 1));
			d = (i < nt && pos0 < p0) ? __ldg(ptb + (PG1 ? pos0 : pg_div(p, pos0))) : 0;
		};
		ldp(0, r0); ldp(1, r1); ldp(2, r2);
		if (lane == 0 && pw == 0) PT(16);
		if (lane == 0 && pw == 0) { asm volatile("" :: "r"(r0)); PT(17); }
		const uint32_t swz = ((lane & 7) ^ (lane >> 3)) << 4;
		long long we = 0, pt0 = PCLK();
#pragma unroll 1
		for (int i = 0; i < nt; ++i) {
			int r3;
			ldp(i + 3, r3);
			const int s = i % S;
			long long t0 = PCLK();
			if (i >= S) mbar_wait(&empty_b[s], ((i / S) - 1) & 1);
			we += PCLK() - t0;
			const uint32_t kt = smem_u32(kv_s + s * TB);
			const int lo = tile_lo(i) + pw * (64 / PW);
#pragma unroll
			for (int it = 0; it < 16 / PW; ++it) {
				const int kl = it * 4 + (lane >> 3);
				int row = __shfl_sync(0xffffffffu, r0, kl);
				if (ps != 1) row = row * ps + (lo + kl) - pg_div(p, lo + kl) * ps;
				if (lo + kl < p0) {
					const uint32_t off = (pw * (64 / PW) + kl) * 128 + (swz ^ ((it & 1) << 6));
					cp_async16(kt + off, kbase + (size_t)row * rowb);
					cp_async16(kt + TK * 128 + off, vbase + (size_t)row * rowb);
				}
			}
			cp_async_mbar_arrive(&full_b[s]);
			if (lane == 0 && pw == 0 && i == 0) PT(12);
			r0 = r1; r1 = r2; r2 = r3;
		}
		if (lane == 0 && pw == 0) PT(13);
		if (lane == 0 && pw == 0) { PROF_V(4, we); PROF_V(5, PCLK() - pt0); }
		if constexpr (NKPW) {
			if (nkpw) {
				mbar_wait(&pro_b, 0);
				const int nclu = p.nsplit / 2, clu = blockIdx.x / 2, r0n = clu * 64 / nclu;
				nk_spin_partial(p, (int)(blockIdx.x % 2), 64, r0n, (clu + 1) * 64 / nclu - r0n, qw_s, knew_s, vnew_s,
					p.sm_scale * *p.k_scale * 1.4426950408889634f, (float*)(kv_s + 7 * TB), rope_s, 512);
			}
		}
		asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
		cluster_arrive(); cluster_wait();
		return;
	}
	reg_alloc<(PW == 8 || NKPW) ? 104 : 112>();
	if (tid == 0) PT(18);
	const int warp_u = __shfl_sync(0xffffffffu, warp, 0);
	const int pr = warp_u >> 3, e = (warp_u >> 2) & 1, w = warp_u & 3, ptid = tid & 255;
	const float ksc = *p.k_scale, vsc = *p.v_scale;
	const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
	ProLoad<3> pl;
	ProLoad4<2> pl4;
	const bool lean = SL;
	const bool early = !SL && !(p.flags & FLAG_PDL);
	if (early) {
		if (lean) prologue_load4<512, 2>(p, b, hp, split == 0, pl4);
		else prologue_load<512, 3>(p, b, hp, split == 0, -1, pl);
		preload_gate<512, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 8192);
		cp_commit();
	}
	griddep_wait();
	if (tid == 0) PT(19);
	if (!early) {
		if (lean) prologue_load4<512, 2>(p, b, hp, split == 0, pl4);
		else prologue_load<512, 3>(p, b, hp, split == 0, -1, pl);
		if (tid == 0) PT(20);
		preload_gate<512, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 8192);
		cp_commit();
		if (tid == 0) PT(21);
	}
	if (L < 8)
		for (int i = tid; i < 4 * 4096 / 16; i += 512) ((uint4*)qw_s)[i] = make_uint4(0, 0, 0, 0);
	for (int i = tid; i < 8 * 512 / 16; i += 512)
		*(uint4*)(vt_s + (i >> 5) * VTB + 4096 + (i & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
	if (tid == 0) PT(2);
	rope_table<512>(p, p0, invf, rope_s);
	if (tid == 0) PT(3);
	named_bar(7, 512);
	if (tid == 0) PT(4);
	if (lean) prologue_compute4<512, 2>(p, hp, split == 0, pl4, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
	else prologue_compute_r<512, 3, false>(p, hp, split == 0, -1, pl, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
	if (tid == 0) PT(5);
	named_bar(7, 512);
	if (tid == 0) PT(6);
	fence_async_smem();
	if constexpr (NKPW) { if (tid == 0) mbar_arrive(&pro_b); }
	const int tokA = 2 * w, tokB = 2 * w + 1;
	float mA = -INFINITY, mB = -INFINITY;
	uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
	float o[36], sacc[32];
#pragma unroll
	for (int i = 0; i < 36; ++i) o[i] = 0.f;
	const float scale = p.sm_scale * ksc * 1.4426950408889634f;
	const int qposA = p0 + tokA, qposB = p0 + tokB;
	constexpr bool fastloop = !SL;
	long long wf = 0, ct0 = PCLK();
	if constexpr (fastloop) {
		const uint32_t kv_u = smem_u32(kv_s);
		const uint32_t full_u = smem_u32(&full_b[0]), empty_u = smem_u32(&empty_b[0]);
		const uint32_t dq_lo = ((smem_u32(qw_s) + 4096 * e) >> 4) | (1u << 16);
		const uint32_t dk_lo = ((kv_u + 64 * e) >> 4) | (1u << 16);
		const uint32_t vt_wgu = smem_u32(vt_s) + (pr * 2 + e) * 2 * VTB;
		const uint32_t dv_lo = (vt_wgu >> 4) | (1u << 16);
		const int cch = 4 * e + w;
		const uint32_t vsrc = kv_u + TK * 128 + lane * 128 + ((cch ^ (lane & 7)) << 4);
		const int dd0 = 16 * w + 2 * g;
		const int swv = (dd0 >> 1) & 3;
		const uint32_t vdst = vt_wgu + dd0 * 64 + 4 * t;
		const uint32_t va0 = vdst + ((0 ^ swv) << 4), va1 = vdst + ((1 ^ swv) << 4);
		const uint32_t va2 = vdst + ((2 ^ swv) << 4), va3 = vdst + ((3 ^ swv) << 4);
		const int lo_nm0 = W > 0 ? qposB - W + 1 : INT_MIN;
		const int lo_nm1 = min(qposA, kendt - 1) - (TK - 1);
		const bool qhp = (p.flags & FLAG_Q_HP) != 0;
		constexpr uint32_t DHI_Q = 0x80000020u, DHI_K = 0x40000040u, DHI_V = 0x80000020u;
		auto tile = [&](const int i, const int lo, auto J2T, auto RT) {
			constexpr int J2 = decltype(J2T)::value;
			constexpr bool RARE = decltype(RT)::value;
			const int s = i & (S - 1);
			long long t0 = PCLK();
			mbar_wait_u(full_u + 8 * s, (i / S) & 1);
			if (tid == 0 && i == 0) PT(7);
			wf += PCLK() - t0;
			if (RARE && lo + TK > p0) {
				uint8_t* kt = kv_s + s * TB;
#pragma unroll
				for (int r = 0; r < 2; ++r) {
					const int c = ptid + 256 * r;
					const int key = c >> 3, ch = c & 7;
					const int pos = lo + key;
					if (pos >= p0) {
						const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
						uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
						if (pos < kendt) {
							kk = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
							vv = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
						}
						*(uint4*)(kt + off) = kk;
						*(uint4*)(kt + TK * 128 + off) = vv;
					}
				}
				fence_async_smem();
				named_bar(5 + pr, 256);
			}
			const uint32_t dks = dk_lo + s * (TB >> 4);
			wgmma64x2_ss(sacc, mkdesc(dq_lo, DHI_Q), mkdesc(dks, DHI_K), mkdesc(dq_lo + 2, DHI_Q), mkdesc(dks + 2, DHI_K), 0);
			if (qhp)
				wgmma64x2_ss(sacc, mkdesc(dq_lo + 512, DHI_Q), mkdesc(dks, DHI_K), mkdesc(dq_lo + 514, DHI_Q), mkdesc(dks + 2, DHI_K), 1);
			{
				const uint32_t src = vsrc + s * TB;
				uint32_t r0, r1, r2, r3;
				ldsm_x4_t(src, r0, r1, r2, r3);
				sts_u32(va0 + J2 * VTB, prmt(r0, r1, 0x6420));
				sts_u32(va0 + J2 * VTB + 64, prmt(r0, r1, 0x7531));
				sts_u32(va1 + J2 * VTB, prmt(r2, r3, 0x6420));
				sts_u32(va1 + J2 * VTB + 64, prmt(r2, r3, 0x7531));
				ldsm_x4_t(src + 32 * 128, r0, r1, r2, r3);
				sts_u32(va2 + J2 * VTB, prmt(r0, r1, 0x6420));
				sts_u32(va2 + J2 * VTB + 64, prmt(r0, r1, 0x7531));
				sts_u32(va3 + J2 * VTB, prmt(r2, r3, 0x6420));
				sts_u32(va3 + J2 * VTB + 64, prmt(r2, r3, 0x7531));
			}
			fence_async_smem();
			wg_wait<0>();
			fence_regs<32>(sacc);
			fence_regs<36>(o);
			fence_u32<8>(&pa[0][0]);
			named_bar(1 + pr * 2 + e, 128);
			if ((tid & 127) == 0) mbar_arrive_u(empty_u + 8 * s);
			const int hiA = min(qposA, kendt - 1) - lo, hiB = min(qposB, kendt - 1) - lo;
			const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
			if (RARE && (lo < lo_nm0 || lo > lo_nm1)) {
#pragma unroll
				for (int j = 0; j < 8; ++j) {
					if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
					for (int c = 0; c < 2; ++c) {
						const int off = 8 * j + 2 * t + c;
						if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
						if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
					}
				}
			}
			float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
			for (int j = 0; j < 8; ++j) {
				mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
				mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
			}
			mxA *= scale; mxB *= scale;
			if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
				mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
				mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
				mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
				mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
				const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
				const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
				const float alA = ex2(mA - msA), alB = ex2(mB - msB);
				mA = mnA; mB = mnB;
#pragma unroll
				for (int j = 0; j < 9; ++j) {
					o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
				}
			}
			const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
			for (int j = 0; j < 8; ++j) {
				sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
				sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
				sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
				sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
			}
#pragma unroll
			for (int kk = 0; kk < 2; ++kk) {
				const float* d0 = sacc + 16 * kk;
				pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
				pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
				pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
				pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
			}
			const uint32_t dvs = dv_lo + J2 * (VTB >> 4);
			wgmma72x2(o, pa[0], pa[1], mkdesc(dvs, DHI_V), mkdesc(dvs + 2, DHI_V));
		};
		{
			int lo = tile_lo(pr);
			int i = pr;
			const int i_rare = W > 0 ? 0 : max(0, min(nt, p0 / TK - T0));
			for (; i + 2 < i_rare; i += 4, lo += 4 * TK) {
				tile(i, lo, std::integral_constant<int, 0>{}, std::false_type{});
				tile(i + 2, lo + 2 * TK, std::integral_constant<int, 1>{}, std::false_type{});
			}
			for (; i < nt; i += 4, lo += 4 * TK) {
				tile(i, lo, std::integral_constant<int, 0>{}, std::true_type{});
				if (i + 2 >= nt) break;
				tile(i + 2, lo + 2 * TK, std::integral_constant<int, 1>{}, std::true_type{});
			}
		}
	} else {
		const uint32_t vt_base = smem_u32(vt_s + (pr * 2 + e) * 2 * VTB);
		for (int i = pr; i < nt; i += 2) {
			const int s = i % S;
			const int j2 = (i >> 1) & 1;
			long long t0 = PCLK();
			mbar_wait(&full_b[s], (i / S) & 1);
			if (tid == 0 && i == 0) PT(7);
			wf += PCLK() - t0;
			uint8_t* kt = kv_s + s * TB;
			const uint8_t* vt = kt + TK * 128;
			const int lo = tile_lo(i);
			if (lo + TK > p0) {
#pragma unroll
				for (int r = 0; r < 2; ++r) {
					const int c = ptid + 256 * r;
					const int key = c >> 3, ch = c & 7;
					const int pos = lo + key;
					if (pos >= p0) {
						const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
						uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
						if (pos < kendt) {
							kk = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
							vv = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
						}
						*(uint4*)(kt + off) = kk;
						*(uint4*)(kt + TK * 128 + off) = vv;
					}
				}
				fence_async_smem();
				named_bar(5 + pr, 256);
			}
			const uint32_t kaddr = smem_u32(kt) + 64 * e;
			const uint32_t qaddr = smem_u32(qw_s) + 4096 * e;
			wgmma64x2_ss(sacc, gmma_desc(qaddr, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
				gmma_desc(qaddr + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 0);
			if (p.flags & FLAG_Q_HP)
				wgmma64x2_ss(sacc, gmma_desc(qaddr + 8192, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
					gmma_desc(qaddr + 8192 + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 1);
			{
				uint8_t* vtb = vt_s + (pr * 2 + e) * 2 * VTB + j2 * VTB;
				const int c = 4 * e + w;
#pragma unroll
				for (int kk = 0; kk < 2; ++kk) {
					const int key = 32 * kk + lane;
					uint32_t r0, r1, r2, r3;
					ldsm_x4_t(smem_u32(vt + key * 128 + ((c ^ (key & 7)) << 4)), r0, r1, r2, r3);
					const int d0 = 16 * w + 2 * g;
					const int sw = (d0 >> 1) & 3;
					uint8_t* row0 = vtb + d0 * 64;
					uint8_t* row1 = row0 + 64;
					*(uint32_t*)(row0 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x6420);
					*(uint32_t*)(row1 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x7531);
					*(uint32_t*)(row0 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x6420);
					*(uint32_t*)(row1 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x7531);
				}
			}
			fence_async_smem();
			wg_wait<0>();
			fence_regs<32>(sacc);
			fence_regs<36>(o);
			fence_u32<8>(&pa[0][0]);
			named_bar(1 + pr * 2 + e, 128);
			if ((tid & 127) == 0) mbar_arrive(&empty_b[s]);
			const int hiA = min(qposA, kendt - 1) - lo, hiB = min(qposB, kendt - 1) - lo;
			const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
			if (loA > 0 || loB > 0 || hiA < TK - 1 || hiB < TK - 1) {
#pragma unroll
				for (int j = 0; j < 8; ++j) {
					if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
					for (int c = 0; c < 2; ++c) {
						const int off = 8 * j + 2 * t + c;
						if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
						if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
					}
				}
			}
			float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
			for (int j = 0; j < 8; ++j) {
				mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
				mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
			}
			mxA *= scale; mxB *= scale;
			if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
				mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
				mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
				mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
				mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
				const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
				const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
				const float alA = ex2(mA - msA), alB = ex2(mB - msB);
				mA = mnA; mB = mnB;
#pragma unroll
				for (int j = 0; j < 9; ++j) {
					o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
				}
			}
			const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
			for (int j = 0; j < 8; ++j) {
				sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
				sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
				sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
				sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
			}
#pragma unroll
			for (int kk = 0; kk < 2; ++kk) {
				const float* d0 = sacc + 16 * kk;
				pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
				pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
				pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
				pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
			}
			const uint32_t vaddr = vt_base + j2 * VTB;
			wgmma72x2(o, pa[0], pa[1], gmma_desc(vaddr, 16, 512, 2), gmma_desc(vaddr + 32, 16, 512, 2));
		}
	}
	wg_wait<0>();
	fence_regs<36>(o);
	fence_u32<8>(&pa[0][0]);
	cp_wait<0>();
	if (tid == 0) { PROF_V(2, wf); PROF_V(6, PCLK() - ct0); }
	if (tid == 256) { PROF_V(3, wf); }
	griddep_launch();
	if (tid == 0) PT(8);
	asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
	{
		const int src = (int)(blockIdx.x & (p.cl - 1));
		const uint32_t fin_u = smem_u32(fin_s), finl_u = smem_u32(fin_lse);
		push_partial(o, mA, o[32], pr, tokA * 16 + e * 8 + g, src, p.cl, t, 0, fin_u, finl_u);
		push_partial(o, mB, o[34], pr, tokB * 16 + e * 8 + g, src, p.cl, t, 2, fin_u, finl_u);
	}
	cluster_arrive();
	cluster_wait();
	if (tid == 0) PT(9);
	if constexpr (PM == 1) {
		if (p.cl == 1) finish_push<512, 1>(p, b, hp, fin_s, fin_lse, gate_s, 8192, vsc, (float*)kv_s);
		else finish_push<512, 2, SL>(p, b, hp, fin_s, fin_lse, gate_s, 8192, vsc, (float*)kv_s, nkon ? qw_s : nullptr,
			knew_s, vnew_s, scale, (float*)(kv_s + (nkpw ? 7 * TB : 32768)), rope_s, nkpw);
	} else {
		finish_push_rt<512>(p, b, hp, fin_s, fin_lse, gate_s, 8192, vsc, (float*)kv_s, p.cl);
	}
	if (tid == 0) { PT(10); PTG(11); }
}

#include <cuda_fp16.h>
#define FLAT_V 4
#define FLAT_PW 4
#define FLAT_PW8 1
#define FLAT_TWICE 0
#define FLAT_MAXB 64
#define PT_SET(k, v) do { } while (0)
DEV int flat_owner(int x, int G, int VT) { return (int)(((unsigned)(x + 1) * (unsigned)G + (unsigned)(VT - 1)) / (unsigned)VT) - 1; }
DEV int flat_cut(int c, int n, int G) { return (int)(((unsigned)c * (unsigned)n) / (unsigned)G); }

DEV void flat_piece(const Params& p, float* o, float& mA, float& mB, int pr, int e, int w, int g, int t, int slot,
	float* stash) {
	const int tl = threadIdx.x & 127;
	float* st = stash + e * (38 * 128);
	if (pr == 1) {
#pragma unroll
		for (int k = 0; k < 36; ++k) st[k * 128 + tl] = o[k];
		st[36 * 128 + tl] = mA;
		st[37 * 128 + tl] = mB;
	}
	named_bar(8 + e, 256);
	if (pr == 0) {
		const float m1A = st[36 * 128 + tl], m1B = st[37 * 128 + tl];
		const float MA = fmaxf(mA, m1A), MB = fmaxf(mB, m1B);
		const float a0A = mA == -INFINITY ? 0.f : ex2(mA - MA), a1A = m1A == -INFINITY ? 0.f : ex2(m1A - MA);
		const float a0B = mB == -INFINITY ? 0.f : ex2(mB - MB), a1B = m1B == -INFINITY ? 0.f : ex2(m1B - MB);
#pragma unroll
		for (int j = 0; j < 9; ++j) {
			o[4 * j] = o[4 * j] * a0A + st[(4 * j) * 128 + tl] * a1A;
			o[4 * j + 1] = o[4 * j + 1] * a0A + st[(4 * j + 1) * 128 + tl] * a1A;
			o[4 * j + 2] = o[4 * j + 2] * a0B + st[(4 * j + 2) * 128 + tl] * a1B;
			o[4 * j + 3] = o[4 * j + 3] * a0B + st[(4 * j + 3) * 128 + tl] * a1B;
		}
		mA = MA;
		mB = MB;
	}
	named_bar(8 + e, 256);
	if (pr == 0) {
		const int rA = (2 * w) * 16 + e * 8 + g, rB = rA + 16;
		const float lA = o[32], lB = o[34];
		const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
		float* wo = p.ws_o + (size_t)slot * 128 * 64;
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			__stcg((float2*)(wo + rA * 64 + 8 * j + 2 * t), make_float2(o[4 * j] * iA, o[4 * j + 1] * iA));
			__stcg((float2*)(wo + rB * 64 + 8 * j + 2 * t), make_float2(o[4 * j + 2] * iB, o[4 * j + 3] * iB));
		}
		if (t == 0) {
			__stcg(p.ws_lse + (size_t)slot * 128 + rA, lA > 0.f ? mA + __log2f(lA) : -INFINITY);
			__stcg(p.ws_lse + (size_t)slot * 128 + rB, lB > 0.f ? mB + __log2f(lB) : -INFINITY);
		}
	}
}

template <int U>
DEV void flat_merge(const Params& p, int b, int r, int ch, int k, int k1, int step, int sbase, float& mx, float& sum,
	float4& a) {
#pragma unroll 1
	for (; k <= k1; k += step * U) {
		float lv[U];
		float4 ov[U];
#pragma unroll
		for (int u = 0; u < U; ++u) {
			const int kk = k + u * step;
			lv[u] = -INFINITY;
			ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
			if (kk <= k1) {
				const size_t sl = (size_t)(sbase + kk + b) * 128 + r;
				lv[u] = __ldcg(p.ws_lse + sl);
				ov[u] = __ldcg((const float4*)(p.ws_o + sl * 64) + ch);
			}
		}
		float bm = mx;
#pragma unroll
		for (int u = 0; u < U; ++u) bm = fmaxf(bm, lv[u]);
		const float sc = mx == -INFINITY ? 0.f : ex2(mx - bm);
		sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
		mx = bm;
#pragma unroll
		for (int u = 0; u < U; ++u) {
			const float wv = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
			sum += wv; a.x += wv * ov[u].x; a.y += wv * ov[u].y; a.z += wv * ov[u].z; a.w += wv * ov[u].w;
		}
	}
}

DEV float4 flat_gate(const Params& p, int hp, int b, int r, int ch) {
	const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
	const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
	const uint8_t* grow = (const uint8_t*)p.qkv + ((size_t)(b * p.L + (r >> 4)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
		(hp * 16 + (r & 15)) * 64) * (2 << f32);
	if (f32) return __ldg((const float4*)(grow + ch * 16));
	const uint2 gu = __ldg((const uint2*)(grow + ch * 8));
	return make_float4(bf2f(gu.x, 0), bf2f(gu.x, 1), bf2f(gu.y, 0), bf2f(gu.y, 1));
}

DEV void flat_fin(const Params& p, int b, int hp, int r, int ch, float4 v, float vsc, float4 g, bool ok) {
	v.x *= vsc; v.y *= vsc; v.z *= vsc; v.w *= vsc;
	float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
	ss += __shfl_xor_sync(0xffffffffu, ss, 1);
	ss += __shfl_xor_sync(0xffffffffu, ss, 2);
	ss += __shfl_xor_sync(0xffffffffu, ss, 4);
	ss += __shfl_xor_sync(0xffffffffu, ss, 8);
	if (!ok) return;
	const int tok = r >> 4, qh = hp * 16 + (r & 15);
	const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
	const float y0 = __fdividef(v.x * rn, 1.f + __expf(-g.x));
	const float y1 = __fdividef(v.y * rn, 1.f + __expf(-g.y));
	const float y2 = __fdividef(v.z * rn, 1.f + __expf(-g.z));
	const float y3 = __fdividef(v.w * rn, 1.f + __expf(-g.w));
	__nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1), o23 = __floats2bfloat162_rn(y2, y3);
	uint2 st;
	st.x = *reinterpret_cast<uint32_t*>(&o01);
	st.y = *reinterpret_cast<uint32_t*>(&o23);
	*(uint2*)(p.out + (size_t)(b * p.L + tok) * (p.Hq * 64) + qh * 64 + 4 * ch) = st;
}

DEV void flat_comb(float& mx, float& sum, float4& a, float m2, float s2, float4 a2) {
	const float M = fmaxf(mx, m2);
	const float w1 = mx == -INFINITY ? 0.f : ex2(mx - M), w2 = m2 == -INFINITY ? 0.f : ex2(m2 - M);
	sum = sum * w1 + s2 * w2;
	a.x = a.x * w1 + a2.x * w2; a.y = a.y * w1 + a2.y * w2; a.z = a.z * w1 + a2.z * w2; a.w = a.w * w1 + a2.w * w2;
	mx = M;
}

DEV void flat_tail(const Params& p, int hp, float* scr, const int* vs_s) {
	const int tid0 = threadIdx.x, ch = tid0 & 15, grp = tid0 >> 4;
	const float vsc = *p.v_scale;
	const int G = gridDim.x, B = p.B, VT = vs_s[B];
	const int R = B * 128, c = blockIdx.x;
	const int ra = flat_cut(c, R, G), rb = flat_cut(c + 1, R, G);
	const int nrow = rb - ra;
	int lw = 0;
	while (lw < 5 && (nrow << (lw + 1)) <= 32) ++lw;
	const int W = 1 << lw;
	const int sbase = hp * (G + B);
	const int sub = grp & (W - 1), rl = grp >> lw;
	float4 gq = make_float4(0.f, 0.f, 0.f, 0.f);
	if (sub == 0 && rl < nrow) {
		const int row = ra + rl, r = row & 127;
		if ((r >> 4) < p.L) gq = flat_gate(p, hp, row >> 7, r, ch);
	}
	named_bar(7, 512);
	if (tid0 == 0) {
		int* cnt = p.counters + 15;
		const int tot = G * (int)gridDim.z;
		int old, v;
		asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
		const int target = (old / tot + 1) * tot;
		do {
			asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
		} while (v - target < 0);
	}
	named_bar(7, 512);
	if (nrow == 0) return;
#pragma unroll 1
	for (int rep = 0; rep <= FLAT_TWICE; ++rep) {
#pragma unroll 1
		for (int r0 = 0; r0 < nrow; r0 += 32 >> lw) {
			const int rli = r0 + rl;
			const bool act = rli < nrow;
			const int row = ra + (act ? rli : 0), b = row >> 7, r = row & 127;
			const int k0 = flat_owner(vs_s[b] + FLAT_V, G, VT), k1 = act ? flat_owner(vs_s[b + 1] - 1, G, VT) : -1;
			const bool ok = act && sub == 0 && (r >> 4) < p.L;
			const float4 g = r0 == 0 ? gq : (ok ? flat_gate(p, hp, b, r, ch) : gq);
			float mx = -INFINITY, sum = 0.f;
			float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
			flat_merge<8>(p, b, r, ch, k0 + sub, k1, W, sbase, mx, sum, a);
			asm volatile("" :: "f"(sum));
			if (rep == 0) PTF(29); else PTF(22);
			if (W >= 2) {
				const float m2 = __shfl_xor_sync(0xffffffffu, mx, 16), s2 = __shfl_xor_sync(0xffffffffu, sum, 16);
				float4 a2;
				a2.x = __shfl_xor_sync(0xffffffffu, a.x, 16); a2.y = __shfl_xor_sync(0xffffffffu, a.y, 16);
				a2.z = __shfl_xor_sync(0xffffffffu, a.z, 16); a2.w = __shfl_xor_sync(0xffffffffu, a.w, 16);
				if (!(sub & 1)) flat_comb(mx, sum, a, m2, s2, a2);
			}
			if (W >= 4) {
				float4* e4 = (float4*)scr;
				const int j = sub >> 1, ent = (rl * (W >> 1) + j) * 16 + ch;
				const bool lead = act && !(sub & 1);
#pragma unroll 1
				for (int h = W >> 2; h >= 1; h >>= 1) {
					if (lead && j >= h && j < 2 * h) { e4[2 * ent] = make_float4(mx, sum, 0.f, 0.f); e4[2 * ent + 1] = a; }
					named_bar(7, 512);
					if (lead && j < h) {
						const float4 hh = e4[2 * (ent + h * 16)], a2 = e4[2 * (ent + h * 16) + 1];
						flat_comb(mx, sum, a, hh.x, hh.y, a2);
					}
				}
			}
			const float inv = sum > 0.f ? 1.f / sum : 0.f;
			a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
			flat_fin(p, b, hp, r, ch, a, vsc, g, ok);
		}
		if (rep == 0) PTF(27); else PTF(23);
		if (rep < FLAT_TWICE) named_bar(7, 512);
	}
}

// Attention for L > 1 without a window: one grid across all sequences.
template <int S, bool SL, int PM = 0, bool PG1 = false, int PW = 4>
__global__ void __launch_bounds__(512 + PW * 32, 1) attn_flat(Params p) {
	extern __shared__ __align__(1024) uint8_t smem[];
	constexpr int TK = 64;
	constexpr int TB = TK * 256;
	constexpr int VTB = 72 * 64;
	uint8_t* kv_s = smem;
	uint8_t* vt_s = smem + S * TB;
	uint8_t* qw_s = vt_s + 8 * VTB;
	uint8_t* knew_s = qw_s + 4 * 4096;
	uint8_t* vnew_s = knew_s + 8 * 128;
	float* rope_s = (float*)(vnew_s + 8 * 128);
	uint8_t* gate_s = (uint8_t*)(rope_s + 8 * 64);
	uint8_t* fin_s = gate_s + 8192;
	float* fin_lse = (float*)(fin_s + 256 * 128);
	__shared__ __align__(8) uint64_t full_b[S], empty_b[S];
	__shared__ int vs_s[FLAT_MAXB + 1];
	__shared__ int sl_s[FLAT_MAXB];
	__shared__ int fl_s[4];
	if (threadIdx.x == 0) PTG(0);
	const int split = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
	const int L = p.L;
	const int p0 = p.seq_lens[b];
	const int kend = p0 + L;
	const bool nkon = SL && PM == 1 && p.cl == 2 && p.nsplit > 2;
	const int kendt = nkon ? p0 : kend;
	const int W = SL ? p.window : 0;
	const int kstart = W > 0 ? max(0, p0 - W + 1) : 0;
	const int nk = kendt - kstart;
	const int ntiles = (nk + TK - 1) / TK;
	const int T0 = mdiv(ntiles * split, p.ns_m, p.ns_s);
	const int T1 = mdiv(ntiles * (split + 1), p.ns_m, p.ns_s);
	const int nt = T1 - T0;
	const int ps = PG1 ? 1 : p.page_size;
	const size_t rowb = (size_t)p.Hkv * 64;
	auto tile_lo = [&](int i) { return kstart + (T0 + i) * TK; };
	if (warp == 0) {
		const int Bn = p.B;
		int run = 0;
		for (int b0 = 0; b0 < Bn; b0 += 32) {
			const int bb = b0 + lane;
			const int sl = bb < Bn ? p.seq_lens[bb] : 0;
			const int vl = bb < Bn ? (sl + L + 63) / 64 + FLAT_V : 0;
			if (bb < Bn) sl_s[bb] = sl;
			int x = vl;
#pragma unroll
			for (int o_ = 1; o_ < 32; o_ <<= 1) {
				const int y = __shfl_up_sync(0xffffffffu, x, o_);
				if (lane >= o_) x += y;
			}
			if (bb < Bn) vs_s[bb] = run + x - vl;
			run += __shfl_sync(0xffffffffu, x, 31);
		}
		if (lane == 0) vs_s[Bn] = run;
		__syncwarp();
		const int G_ = gridDim.x, c_ = blockIdx.x;
		const int cv0_ = flat_cut(c_, run, G_), cv1_ = flat_cut(c_ + 1, run, G_);
		int ba = Bn, bz = -1;
		for (int b0 = 0; b0 < Bn; b0 += 32) {
			const int bb = b0 + lane;
			const bool part = bb < Bn && vs_s[bb] + FLAT_V < cv1_ && cv0_ < vs_s[bb + 1];
			const unsigned m = __ballot_sync(0xffffffffu, part);
			if (m) { ba = min(ba, b0 + __ffs(m) - 1); bz = max(bz, b0 + 31 - __clz(m)); }
		}
		if (lane == 0) { fl_s[0] = ba; fl_s[1] = bz; fl_s[2] = cv0_; fl_s[3] = cv1_; }
	}
	if (tid == 512) {
#pragma unroll
		for (int s = 0; s < S; ++s) { mbar_init(&full_b[s], PW * 32); mbar_init(&empty_b[s], 2); }
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	const int bA = fl_s[0];
	if (threadIdx.x == 0) PT(1);
	const int pw0 = warp - 16;
	if (warp >= 16) {
		reg_dealloc<32>();
		if (lane == 0 && warp == 16) PT(14);
		int gi = 0;
		for (int sb = bA; sb <= fl_s[1]; ++sb) {
			const int b = sb;
			const int cv0 = fl_s[2], cv1 = fl_s[3];
			const int rs_ = vs_s[sb] + FLAT_V, re_ = vs_s[sb + 1];
			const int T0 = max(cv0, rs_) - rs_;
			const int T1 = max(T0, min(cv1, re_) - rs_);
			const int nt = T1 - T0;
			const int split = (T1 == re_ - rs_ && nt > 0) ? 0 : 1;
			const int p0 = sl_s[b];
			const int kend = p0 + L;
			const int kendt = kend;
			auto tile_lo = [&](int i) { return (T0 + i) * TK; };
			if (nt <= 0) continue;
			if (lane == 0 && pw0 == 0) { asm volatile("" :: "r"(p0)); PT(15); }
			const int* ptb = p.page_table + (size_t)b * p.max_pages;
			const uint8_t* kbase = p.k_cache + hp * 128 + (lane & 7) * 16;
			const uint8_t* vbase = p.v_cache + hp * 128 + (lane & 7) * 16;
			const int pw = warp - 16;
			int r0, r1, r2;
			auto ldp = [&](int i, int& d) {
				const int pos0 = tile_lo(i) + pw * (64 / PW) + (lane & (64 / PW - 1));
				d = (i < nt && pos0 < p0) ? __ldg(ptb + (PG1 ? pos0 : pg_div(p, pos0))) : 0;
			};
			ldp(0, r0); ldp(1, r1); ldp(2, r2);
			if (lane == 0 && pw == 0) PT(16);
			if (lane == 0 && pw == 0) { asm volatile("" :: "r"(r0)); PT(17); }
			const uint32_t swz = ((lane & 7) ^ (lane >> 3)) << 4;
			long long we = 0, pt0 = PCLK();
#pragma unroll 1
			for (int i = 0; i < nt; ++i) {
				int r3;
				ldp(i + 3, r3);
				const int s = (gi + i) % S;
				long long t0 = PCLK();
				if (gi + i >= S) mbar_wait(&empty_b[s], (((gi + i) / S) - 1) & 1);
				we += PCLK() - t0;
				const uint32_t kt = smem_u32(kv_s + s * TB);
				const int lo = tile_lo(i) + pw * (64 / PW);
#pragma unroll
				for (int it = 0; it < 16 / PW; ++it) {
					const int kl = it * 4 + (lane >> 3);
					int row = __shfl_sync(0xffffffffu, r0, kl);
					if (ps != 1) row = row * ps + (lo + kl) - pg_div(p, lo + kl) * ps;
					if (lo + kl < p0) {
						const uint32_t off = (pw * (64 / PW) + kl) * 128 + (swz ^ ((it & 1) << 6));
						cp_async16(kt + off, kbase + (size_t)row * rowb);
						cp_async16(kt + TK * 128 + off, vbase + (size_t)row * rowb);
					}
				}
				cp_async_mbar_arrive(&full_b[s]);
				if (lane == 0 && pw == 0 && i == 0) PT(12);
				r0 = r1; r1 = r2; r2 = r3;
			}
			if (lane == 0 && pw == 0) PT(13);
			gi += nt;
		}
		cp_wait<0>();
		return;
	}
	reg_alloc<PW == 8 ? 104 : 112>();
	if (tid == 0) PT(18);
	const int warp_u = __shfl_sync(0xffffffffu, warp, 0);
	const int pr = warp_u >> 3, e = (warp_u >> 2) & 1, w = warp_u & 3, ptid = tid & 255;
	const float ksc = *p.k_scale, vsc = *p.v_scale;
	const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
	griddep_wait();
	if (tid == 0) PT_SET(31, fl_s[1] - bA + 1);
	int gi = 0;
	for (int sb = bA; sb <= fl_s[1]; ++sb) {
		const int b = sb;
		const int cv0 = fl_s[2], cv1 = fl_s[3];
		const int rs_ = vs_s[sb] + FLAT_V, re_ = vs_s[sb + 1];
		const int T0 = max(cv0, rs_) - rs_;
		const int T1 = max(T0, min(cv1, re_) - rs_);
		const int nt = T1 - T0;
		const int split = (T1 == re_ - rs_ && nt > 0) ? 0 : 1;
		const int p0 = sl_s[b];
		const int kend = p0 + L;
		const int kendt = kend;
		auto tile_lo = [&](int i) { return (T0 + i) * TK; };
		const int wu_ = __shfl_sync(0xffffffffu, warp, sb & 31);
		const int pr = wu_ >> 3, e = (wu_ >> 2) & 1, w = wu_ & 3;
		const float ksc = *p.k_scale, vsc = *p.v_scale;
		const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
		ProLoad<3> pl;
		ProLoad4<2> pl4;
		const bool lean = SL;
		if (lean) prologue_load4<512, 2>(p, b, hp, split == 0, pl4);
		else prologue_load<512, 3>(p, b, hp, split == 0, -1, pl);
		if (tid == 0) PT(19);
		if (sb == bA) {
			if (L < 8)
				for (int i = tid; i < 4 * 4096 / 16; i += 512) ((uint4*)qw_s)[i] = make_uint4(0, 0, 0, 0);
			for (int i = tid; i < 8 * 512 / 16; i += 512)
				*(uint4*)(vt_s + (i >> 5) * VTB + 4096 + (i & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
		}
		if (tid == 0) PT(2);
		rope_table<512>(p, p0, invf, rope_s);
		if (tid == 0) PT(3);
		named_bar(7, 512);
		if (tid == 0) PT(4);
		if (lean) prologue_compute4<512, 2>(p, hp, split == 0, pl4, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
		else prologue_compute_r<512, 3, false>(p, hp, split == 0, -1, pl, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
		if (tid == 0) PT(5);
		named_bar(7, 512);
		if (tid == 0) PT(6);
		fence_async_smem();
		const int tokA = 2 * w, tokB = 2 * w + 1;
		float mA = -INFINITY, mB = -INFINITY;
		uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
		float o[36], sacc[32];
#pragma unroll
		for (int i = 0; i < 36; ++i) o[i] = 0.f;
		const float scale = p.sm_scale * ksc * 1.4426950408889634f;
		const int qposA = p0 + tokA, qposB = p0 + tokB;
		constexpr bool fastloop = !SL;
		long long wf = 0, ct0 = PCLK();
		if constexpr (fastloop) {
			const uint32_t kv_u = smem_u32(kv_s);
			const uint32_t full_u = smem_u32(&full_b[0]), empty_u = smem_u32(&empty_b[0]);
			const uint32_t dq_lo = ((smem_u32(qw_s) + 4096 * e) >> 4) | (1u << 16);
			const uint32_t dk_lo = ((kv_u + 64 * e) >> 4) | (1u << 16);
			const uint32_t vt_wgu = smem_u32(vt_s) + (pr * 2 + e) * 2 * VTB;
			const uint32_t dv_lo = (vt_wgu >> 4) | (1u << 16);
			const int cch = 4 * e + w;
			const uint32_t vsrc = kv_u + TK * 128 + lane * 128 + ((cch ^ (lane & 7)) << 4);
			const int dd0 = 16 * w + 2 * g;
			const int swv = (dd0 >> 1) & 3;
			const uint32_t vdst = vt_wgu + dd0 * 64 + 4 * t;
			const uint32_t va0 = vdst + ((0 ^ swv) << 4), va1 = vdst + ((1 ^ swv) << 4);
			const uint32_t va2 = vdst + ((2 ^ swv) << 4), va3 = vdst + ((3 ^ swv) << 4);
			const int lo_nm0 = W > 0 ? qposB - W + 1 : INT_MIN;
			const int lo_nm1 = min(qposA, kendt - 1) - (TK - 1);
			const bool qhp = (p.flags & FLAG_Q_HP) != 0;
			constexpr uint32_t DHI_Q = 0x80000020u, DHI_K = 0x40000040u, DHI_V = 0x80000020u;
			auto tile = [&](const int i, const int lo, auto J2T, auto RT) {
				constexpr int J2 = decltype(J2T)::value;
				constexpr bool RARE = decltype(RT)::value;
				const int s = (gi + i) & (S - 1);
				long long t0 = PCLK();
				mbar_wait_u(full_u + 8 * s, ((gi + i) / S) & 1);
				if (tid == 0 && i == 0) PT(7);
				wf += PCLK() - t0;
				if (RARE && lo + TK > p0) {
					uint8_t* kt = kv_s + s * TB;
#pragma unroll
					for (int r = 0; r < 2; ++r) {
						const int c = ptid + 256 * r;
						const int key = c >> 3, ch = c & 7;
						const int pos = lo + key;
						if (pos >= p0) {
							const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
							uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
							if (pos < kendt) {
								kk = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
								vv = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
							}
							*(uint4*)(kt + off) = kk;
							*(uint4*)(kt + TK * 128 + off) = vv;
						}
					}
					fence_async_smem();
					named_bar(5 + pr, 256);
				}
				const uint32_t dks = dk_lo + s * (TB >> 4);
				wgmma64x2_ss(sacc, mkdesc(dq_lo, DHI_Q), mkdesc(dks, DHI_K), mkdesc(dq_lo + 2, DHI_Q), mkdesc(dks + 2, DHI_K), 0);
				if (qhp)
					wgmma64x2_ss(sacc, mkdesc(dq_lo + 512, DHI_Q), mkdesc(dks, DHI_K), mkdesc(dq_lo + 514, DHI_Q), mkdesc(dks + 2, DHI_K), 1);
				{
					const uint32_t src = vsrc + s * TB;
					uint32_t r0, r1, r2, r3;
					ldsm_x4_t(src, r0, r1, r2, r3);
					sts_u32(va0 + J2 * VTB, prmt(r0, r1, 0x6420));
					sts_u32(va0 + J2 * VTB + 64, prmt(r0, r1, 0x7531));
					sts_u32(va1 + J2 * VTB, prmt(r2, r3, 0x6420));
					sts_u32(va1 + J2 * VTB + 64, prmt(r2, r3, 0x7531));
					ldsm_x4_t(src + 32 * 128, r0, r1, r2, r3);
					sts_u32(va2 + J2 * VTB, prmt(r0, r1, 0x6420));
					sts_u32(va2 + J2 * VTB + 64, prmt(r0, r1, 0x7531));
					sts_u32(va3 + J2 * VTB, prmt(r2, r3, 0x6420));
					sts_u32(va3 + J2 * VTB + 64, prmt(r2, r3, 0x7531));
				}
				fence_async_smem();
				wg_wait<0>();
				fence_regs<32>(sacc);
				fence_regs<36>(o);
				fence_u32<8>(&pa[0][0]);
				named_bar(1 + pr * 2 + e, 128);
				if ((tid & 127) == 0) mbar_arrive_u(empty_u + 8 * s);
				const int hiA = min(qposA, kendt - 1) - lo, hiB = min(qposB, kendt - 1) - lo;
				const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
				if (RARE && (lo < lo_nm0 || lo > lo_nm1)) {
#pragma unroll
					for (int j = 0; j < 8; ++j) {
						if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
						for (int c = 0; c < 2; ++c) {
							const int off = 8 * j + 2 * t + c;
							if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
							if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
						}
					}
				}
				float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
				for (int j = 0; j < 8; ++j) {
					mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
					mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
				}
				mxA *= scale; mxB *= scale;
				if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
					mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
					mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
					mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
					mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
					const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
					const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
					const float alA = ex2(mA - msA), alB = ex2(mB - msB);
					mA = mnA; mB = mnB;
#pragma unroll
					for (int j = 0; j < 9; ++j) {
						o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
					}
				}
				const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
				for (int j = 0; j < 8; ++j) {
					sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
					sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
					sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
					sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
				}
#pragma unroll
				for (int kk = 0; kk < 2; ++kk) {
					const float* d0 = sacc + 16 * kk;
					pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
					pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
					pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
					pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
				}
				const uint32_t dvs = dv_lo + J2 * (VTB >> 4);
				wgmma72x2(o, pa[0], pa[1], mkdesc(dvs, DHI_V), mkdesc(dvs + 2, DHI_V));
			};
			{
				int lo = tile_lo(pr);
				int i = pr;
				const int i_rare = W > 0 ? 0 : max(0, min(nt, p0 / TK - T0));
				for (; i + 2 < i_rare; i += 4, lo += 4 * TK) {
					tile(i, lo, std::integral_constant<int, 0>{}, std::false_type{});
					tile(i + 2, lo + 2 * TK, std::integral_constant<int, 1>{}, std::false_type{});
				}
				for (; i < nt; i += 4, lo += 4 * TK) {
					tile(i, lo, std::integral_constant<int, 0>{}, std::true_type{});
					if (i + 2 >= nt) break;
					tile(i + 2, lo + 2 * TK, std::integral_constant<int, 1>{}, std::true_type{});
				}
			}
		} else {
			const uint32_t vt_base = smem_u32(vt_s + (pr * 2 + e) * 2 * VTB);
			for (int i = pr; i < nt; i += 2) {
				const int s = i % S;
				const int j2 = (i >> 1) & 1;
				long long t0 = PCLK();
				mbar_wait(&full_b[s], ((gi + i) / S) & 1);
				if (tid == 0 && i == 0) PT(7);
				wf += PCLK() - t0;
				uint8_t* kt = kv_s + s * TB;
				const uint8_t* vt = kt + TK * 128;
				const int lo = tile_lo(i);
				if (lo + TK > p0) {
#pragma unroll
					for (int r = 0; r < 2; ++r) {
						const int c = ptid + 256 * r;
						const int key = c >> 3, ch = c & 7;
						const int pos = lo + key;
						if (pos >= p0) {
							const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
							uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
							if (pos < kendt) {
								kk = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
								vv = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
							}
							*(uint4*)(kt + off) = kk;
							*(uint4*)(kt + TK * 128 + off) = vv;
						}
					}
					fence_async_smem();
					named_bar(5 + pr, 256);
				}
				const uint32_t kaddr = smem_u32(kt) + 64 * e;
				const uint32_t qaddr = smem_u32(qw_s) + 4096 * e;
				wgmma64x2_ss(sacc, gmma_desc(qaddr, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
					gmma_desc(qaddr + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 0);
				if (p.flags & FLAG_Q_HP)
					wgmma64x2_ss(sacc, gmma_desc(qaddr + 8192, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
						gmma_desc(qaddr + 8192 + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 1);
				{
					uint8_t* vtb = vt_s + (pr * 2 + e) * 2 * VTB + j2 * VTB;
					const int c = 4 * e + w;
#pragma unroll
					for (int kk = 0; kk < 2; ++kk) {
						const int key = 32 * kk + lane;
						uint32_t r0, r1, r2, r3;
						ldsm_x4_t(smem_u32(vt + key * 128 + ((c ^ (key & 7)) << 4)), r0, r1, r2, r3);
						const int d0 = 16 * w + 2 * g;
						const int sw = (d0 >> 1) & 3;
						uint8_t* row0 = vtb + d0 * 64;
						uint8_t* row1 = row0 + 64;
						*(uint32_t*)(row0 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x6420);
						*(uint32_t*)(row1 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x7531);
						*(uint32_t*)(row0 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x6420);
						*(uint32_t*)(row1 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x7531);
					}
				}
				fence_async_smem();
				wg_wait<0>();
				fence_regs<32>(sacc);
				fence_regs<36>(o);
				fence_u32<8>(&pa[0][0]);
				named_bar(1 + pr * 2 + e, 128);
				if ((tid & 127) == 0) mbar_arrive(&empty_b[s]);
				const int hiA = min(qposA, kendt - 1) - lo, hiB = min(qposB, kendt - 1) - lo;
				const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
				if (loA > 0 || loB > 0 || hiA < TK - 1 || hiB < TK - 1) {
#pragma unroll
					for (int j = 0; j < 8; ++j) {
						if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
						for (int c = 0; c < 2; ++c) {
							const int off = 8 * j + 2 * t + c;
							if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
							if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
						}
					}
				}
				float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
				for (int j = 0; j < 8; ++j) {
					mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
					mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
				}
				mxA *= scale; mxB *= scale;
				if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
					mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
					mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
					mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
					mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
					const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
					const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
					const float alA = ex2(mA - msA), alB = ex2(mB - msB);
					mA = mnA; mB = mnB;
#pragma unroll
					for (int j = 0; j < 9; ++j) {
						o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
					}
				}
				const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
				for (int j = 0; j < 8; ++j) {
					sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
					sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
					sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
					sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
				}
#pragma unroll
				for (int kk = 0; kk < 2; ++kk) {
					const float* d0 = sacc + 16 * kk;
					pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
					pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
					pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
					pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
				}
				const uint32_t vaddr = vt_base + j2 * VTB;
				wgmma72x2(o, pa[0], pa[1], gmma_desc(vaddr, 16, 512, 2), gmma_desc(vaddr + 32, 16, 512, 2));
			}
		}
		wg_wait<0>();
		fence_regs<36>(o);
		fence_u32<8>(&pa[0][0]);
		if (sb == fl_s[1]) {
			griddep_launch();
			if (tid == 0) PT(8);
		}
		flat_piece(p, o, mA, mB, pr, e, w, g, t, hp * ((int)gridDim.x + p.B) + (int)blockIdx.x + sb, (float*)gate_s);
		if (tid == 0) PT(9);
		gi += nt;
	}
	if (fl_s[0] > fl_s[1]) griddep_launch();
	flat_tail(p, hp, (float*)kv_s, vs_s);
	if (tid == 0) { PT(10); PTG(11); }
}

#define SW1_OS 68

DEV uint2 ldg_nc8(const void* p) {
	uint2 r;
	asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
	return r;
}

template <int CK>
DEV unsigned long long gt_dep(uint32_t dep) {
	unsigned long long t;
	if constexpr (CK != 0) asm volatile("{ .reg .pred q; setp.eq.u32 q, %1, 2147483647; @!q mov.u64 %0, %%clock64; @q mov.u64 %0, 0; }" : "=l"(t) : "r"(dep) : "memory");
	else asm volatile("{ .reg .pred q; setp.eq.u32 q, %1, 2147483647; @!q mov.u64 %0, %%globaltimer; @q mov.u64 %0, 0; }" : "=l"(t) : "r"(dep) : "memory");
	return t;
}

DEV float sw1_qdiv(float x, float sc, float rs, bool p2) { return p2 ? x * rs : x / sc; }
#define SW1_ST(k, dep) do { if constexpr (V & 1) { const unsigned long long _t = gt_dep<(V & 8)>((uint32_t)(dep)); if (lane == 0) p.prof[(rank * W + warp) * 12 + (k)] = _t; } } while (0)

DEV void griddep_wait_dep(uint32_t dep) {
	asm volatile("{ .reg .pred q; setp.eq.u32 q, %0, 2147483647; @q griddepcontrol.wait; @!q griddepcontrol.wait; }" :: "r"(dep) : "memory");
}

template <int W> constexpr size_t sw1_smem() { return (size_t)W * 16 * SW1_OS * 4 + 2 * W * 16 * 4 + 16 * 64 * 4 + 32 * 4 + 16 * 128 + 256 + 1024; }
DEV uint32_t u4w(const uint4& u, int s) { return s == 0 ? u.x : (s == 1 ? u.y : (s == 2 ? u.z : u.w)); }

// Attention for one token of one sequence: window up to 2048, 16 q heads, 2 kv heads.
template <int V, int W>
__global__ void __launch_bounds__(W * 32, 1) attn_sw1(Params p) {
	constexpr int NCT = 128 / W, HPO = 16 / NCT, LKPC = W == 16 ? 8 : 7, KVB = W == 16 ? 256 : 0;
	if constexpr ((V & 16) != 0) griddep_launch();
	extern __shared__ __align__(1024) uint8_t smem[];
	float* o_s = (float*)smem;
	float* m_s = o_s + W * 16 * SW1_OS;
	float* l_s = m_s + W * 16;
	float* part_o = l_s + W * 16;
	float* part_ml = part_o + 16 * 64;
	uint8_t* q_s = (uint8_t*)(part_ml + 32);
	uint8_t* knew_s = q_s + 16 * 128;
	uint8_t* vnew_s = knew_s + 128;
	__shared__ uint64_t bar;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
	const int rank = (int)blockIdx.x;
	if (tid == 0) { mbar_init(&bar, 1); mbar_expect(&bar, 16 * (256 + 8)); fence_mbar_init(); }
	__syncwarp();
	cluster_arrive_relaxed();
	if constexpr (!(V & 2)) griddep_wait();
	SW1_ST(0, tid);
	const int hq = (tid >> 4) & 15, c = tid & 15, kt = tid - KVB;
	constexpr bool qthr = true;
	const bool kvthr = (unsigned)kt < 64u;
	const int p0 = __ldg(p.seq_lens);
	float xq[4] = {0.f, 0.f, 0.f, 0.f}, xk[4] = {0.f, 0.f, 0.f, 0.f}, xg[4] = {0.f, 0.f, 0.f, 0.f};
	long long crow = 0;
	auto load_qkv = [&]() {
		if (p.flags & FLAG_QKV_F32) {
			const float* qf = (const float*)p.qkv;
			if (qthr) { const float4 a4 = __ldg((const float4*)(qf + hq * 64 + 4 * c)); xq[0] = a4.x; xq[1] = a4.y; xq[2] = a4.z; xq[3] = a4.w; }
			if (kvthr) { const float4 b4 = __ldg((const float4*)(qf + 1024 + 4 * kt)); xk[0] = b4.x; xk[1] = b4.y; xk[2] = b4.z; xk[3] = b4.w; }
			if (warp < HPO) { const float4 g4 = __ldg((const float4*)(qf + 1280 + (rank * HPO + warp) * 64 + 4 * (lane & 15))); xg[0] = g4.x; xg[1] = g4.y; xg[2] = g4.z; xg[3] = g4.w; }
		} else {
			const __nv_bfloat16* qb16 = (const __nv_bfloat16*)p.qkv;
			if (qthr) { const uint2 qu = __ldg((const uint2*)(qb16 + hq * 64 + 4 * c)); xq[0] = bf2f(qu.x, 0); xq[1] = bf2f(qu.x, 1); xq[2] = bf2f(qu.y, 0); xq[3] = bf2f(qu.y, 1); }
			if (kvthr) { const uint2 ku = __ldg((const uint2*)(qb16 + 1024 + 4 * kt)); xk[0] = bf2f(ku.x, 0); xk[1] = bf2f(ku.x, 1); xk[2] = bf2f(ku.y, 0); xk[3] = bf2f(ku.y, 1); }
			if (warp < HPO) { const uint2 gu = __ldg((const uint2*)(qb16 + 1280 + (rank * HPO + warp) * 64 + 4 * (lane & 15))); xg[0] = bf2f(gu.x, 0); xg[1] = bf2f(gu.x, 1); xg[2] = bf2f(gu.y, 0); xg[3] = bf2f(gu.y, 1); }
		}
		if (kvthr) crow = __ldg(p.cache_loc);
	};
	if constexpr (!(V & 2)) load_qkv();
	const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
	float smsc = p.sm_scale;
	if constexpr ((V & 4) != 0) asm volatile("" : "+f"(smsc) :: "memory");
	float2 iv = make_float2(0.f, 0.f);
	if (p.rope) iv = __ldg((const float2*)(p.inv_freq + 2 * c));
	if constexpr (!(V & 16)) griddep_launch();
	SW1_ST(1, p0);
	const int kstart = max(0, p0 - p.window + 1);
	const int kb = kstart + rank * (16 * W) + warp * 16;
	const int lg = p.ps_lg, psm = (1 << lg) - 1;
	const int* ptb = p.page_table;
	int posk[2], posv[4], pk[2], pv[4];
	posk[0] = kb + g; posk[1] = kb + g + 8;
	posv[0] = kb + 2 * t; posv[1] = kb + 2 * t + 1; posv[2] = kb + 2 * t + 8; posv[3] = kb + 2 * t + 9;
#pragma unroll
	for (int j = 0; j < 2; ++j) pk[j] = posk[j] < p0 ? __ldg(ptb + (posk[j] >> lg)) : 0;
#pragma unroll
	for (int i = 0; i < 4; ++i) pv[i] = posv[i] < p0 ? __ldg(ptb + (posv[i] >> lg)) : 0;
	uint4 kr[2][2];
	uint2 vr[4][2];
	auto load_kv = [&]() {
#pragma unroll
		for (int j = 0; j < 2; ++j) {
			const bool ok = posk[j] < p0;
			const size_t row = ((size_t)pk[j] << lg) + (posk[j] & psm);
#pragma unroll
			for (int e = 0; e < 2; ++e) kr[j][e] = ok ? ldg_nc16(p.k_cache + row * 128 + e * 64 + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
		}
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const bool ok = posv[i] < p0;
			const size_t row = ((size_t)pv[i] << lg) + (posv[i] & psm);
#pragma unroll
			for (int e = 0; e < 2; ++e) vr[i][e] = ok ? ldg_nc8(p.v_cache + row * 128 + e * 64 + 8 * g) : make_uint2(0u, 0u);
		}
	};
	if constexpr ((V & 2) != 0) {
		load_kv();
		if constexpr ((V & 32) != 0) griddep_wait_dep(kr[1][1].w ^ vr[3][1].y ^ kr[0][0].x ^ vr[0][0].x ^ kr[1][0].z ^ vr[2][1].x);
		else if constexpr ((V & 64) != 0) griddep_wait_dep((uint32_t)p0);
		else griddep_wait();
		SW1_ST(11, 0);
		load_qkv();
	}
	SW1_ST(2, pk[0] ^ pv[3]);
	float cs0 = 1.f, sn0 = 0.f, cs1 = 1.f, sn1 = 0.f;
	if (p.rope && (qthr || kvthr)) { ats_sc((float)p0 * iv.x, &sn0, &cs0); ats_sc((float)p0 * iv.y, &sn1, &cs1); }
	float x3 = xq[3];
	if (qthr) {
		float x0 = xq[0], x1 = xq[1], x2 = xq[2];
		float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
		ss += __shfl_xor_sync(0xffffffffu, ss, 1);
		ss += __shfl_xor_sync(0xffffffffu, ss, 2);
		ss += __shfl_xor_sync(0xffffffffu, ss, 4);
		ss += __shfl_xor_sync(0xffffffffu, ss, 8);
		float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		x0 *= rq; x1 *= rq; x2 *= rq; x3 *= rq;
		*(uint2*)(q_s + hq * 128 + c * 8) = make_uint2(pack_h2(x0 * cs0 - x1 * sn0, x0 * sn0 + x1 * cs0),
			pack_h2(x2 * cs1 - x3 * sn1, x2 * sn1 + x3 * cs1));
	}
	if (kvthr) {
		float z0 = xk[0], z1 = xk[1], z2 = xk[2], z3 = xk[3];
		float s2 = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
		s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
		s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
		s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
		s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
		const bool isk = kt < 32;
		if (isk) {
			const float rk = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
			z0 *= rk; z1 *= rk; z2 *= rk; z3 *= rk;
			const float y0 = z0 * cs0 - z1 * sn0, y1 = z0 * sn0 + z1 * cs0, y2 = z2 * cs1 - z3 * sn1, y3 = z2 * sn1 + z3 * cs1;
			if constexpr ((V & 4) != 0) {
				const uint32_t sb = __float_as_uint(ksc);
				const bool p2 = (sb & 0x807fffffu) == 0u && ((sb >> 23) - 1u) < 253u;
				const float rs = __frcp_rn(ksc);
				z0 = sw1_qdiv(y0, ksc, rs, p2); z1 = sw1_qdiv(y1, ksc, rs, p2); z2 = sw1_qdiv(y2, ksc, rs, p2); z3 = sw1_qdiv(y3, ksc, rs, p2);
			} else { z0 = y0 / ksc; z1 = y1 / ksc; z2 = y2 / ksc; z3 = y3 / ksc; }
		} else {
			if constexpr ((V & 4) != 0) {
				const uint32_t sb = __float_as_uint(vsc);
				const bool p2 = (sb & 0x807fffffu) == 0u && ((sb >> 23) - 1u) < 253u;
				const float rs = __frcp_rn(vsc);
				z0 = sw1_qdiv(z0, vsc, rs, p2); z1 = sw1_qdiv(z1, vsc, rs, p2); z2 = sw1_qdiv(z2, vsc, rs, p2); z3 = sw1_qdiv(z3, vsc, rs, p2);
			} else { z0 = z0 / vsc; z1 = z1 / vsc; z2 = z2 / vsc; z3 = z3 / vsc; }
		}
		const uint32_t pk8 = pack_fp8x4(z0, z1, z2, z3);
		const int e = (kt >> 4) & 1;
		*(uint32_t*)((isk ? knew_s : vnew_s) + e * 64 + 4 * c) = pk8;
		if (rank == ((p0 - kstart) >> LKPC)) *(uint32_t*)((isk ? p.k_cache : p.v_cache) + (size_t)crow * 128 + e * 64 + 4 * c) = pk8;
	}
	SW1_ST(3, __float_as_uint(x3));
	if constexpr (!(V & 2)) load_kv();
	SW1_ST(4, kr[1][1].w ^ vr[3][1].y ^ kr[0][0].x ^ vr[0][0].x);
	__syncthreads();
	SW1_ST(5, 0);
#pragma unroll
	for (int j = 0; j < 2; ++j)
		if (posk[j] == p0) {
#pragma unroll
			for (int e = 0; e < 2; ++e) kr[j][e] = *(const uint4*)(knew_s + e * 64 + 16 * t);
		}
#pragma unroll
	for (int i = 0; i < 4; ++i)
		if (posv[i] == p0) {
#pragma unroll
			for (int e = 0; e < 2; ++e) vr[i][e] = *(const uint2*)(vnew_s + e * 64 + 8 * g);
		}
	uint32_t qb[2][4][2];
#pragma unroll
	for (int e = 0; e < 2; ++e)
#pragma unroll
		for (int s = 0; s < 4; ++s) {
			const uint2 qq = *(const uint2*)(q_s + (e * 8 + g) * 128 + (16 * t + 4 * s) * 2);
			qb[e][s][0] = qq.x; qb[e][s][1] = qq.y;
		}
	float sc[2][4];
#pragma unroll
	for (int e = 0; e < 2; ++e) {
		sc[e][0] = sc[e][1] = sc[e][2] = sc[e][3] = 0.f;
#pragma unroll
		for (int s = 0; s < 4; ++s) {
			uint32_t a0, a1, a2, a3;
			f8x4_f16(u4w(kr[0][e], s), a0, a2);
			f8x4_f16(u4w(kr[1][e], s), a1, a3);
			mma16816(sc[e], a0, a1, a2, a3, qb[e][s][0], qb[e][s][1]);
		}
	}
	const float scale = smsc * ksc * 1.4426950408889634f;
	const bool v0 = posk[0] <= p0, v1 = posk[1] <= p0;
	float m[2][2], l[2][2];
	uint32_t pb[2][2];
#pragma unroll
	for (int e = 0; e < 2; ++e) {
		const float s0 = v0 ? sc[e][0] * scale : -INFINITY, s1 = v0 ? sc[e][1] * scale : -INFINITY;
		const float s2 = v1 ? sc[e][2] * scale : -INFINITY, s3 = v1 ? sc[e][3] * scale : -INFINITY;
		float ma = fmaxf(s0, s2), mb = fmaxf(s1, s3);
		ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 4)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 4));
		ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 8)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 8));
		ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 16)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 16));
		m[e][0] = ma; m[e][1] = mb;
		const float n0 = ma == -INFINITY ? 0.f : ma, n1 = mb == -INFINITY ? 0.f : mb;
		const float e0 = ex2(s0 - n0), e1 = ex2(s1 - n1), e2 = ex2(s2 - n0), e3 = ex2(s3 - n1);
		l[e][0] = e0 + e2; l[e][1] = e1 + e3;
		pb[e][0] = movm(pack_h2(e0, e1));
		pb[e][1] = movm(pack_h2(e2, e3));
	}
	float o[2][4][4];
#pragma unroll
	for (int e = 0; e < 2; ++e)
#pragma unroll
		for (int hf = 0; hf < 2; ++hf) {
			const uint32_t X = hf ? vr[0][e].y : vr[0][e].x, Y = hf ? vr[1][e].y : vr[1][e].x;
			const uint32_t X2 = hf ? vr[2][e].y : vr[2][e].x, Y2 = hf ? vr[3][e].y : vr[3][e].x;
#pragma unroll
			for (int dd = 0; dd < 2; ++dd) {
				const uint32_t sel = dd ? 0x7362u : 0x5140u;
				uint32_t a0, a1, a2, a3;
				f8x4_f16(prmt(X, Y, sel), a0, a1);
				f8x4_f16(prmt(X2, Y2, sel), a2, a3);
				float* oc = o[e][2 * hf + dd];
				oc[0] = oc[1] = oc[2] = oc[3] = 0.f;
				mma16816(oc, a0, a1, a2, a3, pb[e][0], pb[e][1]);
			}
		}
	SW1_ST(6, __float_as_uint(o[1][3][3]) ^ __float_as_uint(o[0][0][0]));
#pragma unroll
	for (int e = 0; e < 2; ++e)
#pragma unroll
		for (int q = 0; q < 2; ++q) {
			float v = l[e][q];
			v += __shfl_xor_sync(0xffffffffu, v, 4);
			v += __shfl_xor_sync(0xffffffffu, v, 8);
			v += __shfl_xor_sync(0xffffffffu, v, 16);
			const int h = e * 8 + 2 * t + q;
			float* dst = o_s + (warp * 16 + h) * SW1_OS + 8 * g;
			*(float4*)dst = make_float4(o[e][0][q], o[e][0][q + 2], o[e][1][q], o[e][1][q + 2]);
			*(float4*)(dst + 4) = make_float4(o[e][2][q], o[e][2][q + 2], o[e][3][q], o[e][3][q + 2]);
			if (g == 0) { m_s[h * 8 + warp] = m[e][q]; l_s[h * 8 + warp] = v; }
		}
	__syncthreads();
	if (qthr) {
		static_assert(W == 8);
		const float4 ma0 = *(const float4*)(m_s + hq * 8), ma1 = *(const float4*)(m_s + hq * 8 + 4);
		const float4 la0 = *(const float4*)(l_s + hq * 8), la1 = *(const float4*)(l_s + hq * 8 + 4);
		const float mw[8] = {ma0.x, ma0.y, ma0.z, ma0.w, ma1.x, ma1.y, ma1.z, ma1.w};
		const float lw[8] = {la0.x, la0.y, la0.z, la0.w, la1.x, la1.y, la1.z, la1.w};
		float M = -INFINITY;
#pragma unroll
		for (int w = 0; w < W; ++w) M = fmaxf(M, mw[w]);
		float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
		float Ls = 0.f;
#pragma unroll
		for (int w = 0; w < W; ++w) {
			const float wt = mw[w] == -INFINITY ? 0.f : ex2(mw[w] - M);
			Ls += wt * lw[w];
			const float4 v = *(const float4*)(o_s + (w * 16 + hq) * SW1_OS + 4 * c);
			a.x += wt * v.x; a.y += wt * v.y; a.z += wt * v.z; a.w += wt * v.w;
		}
		SW1_ST(7, __float_as_uint(a.x));
		cluster_wait();
		SW1_ST(8, 0);
		const int own = hq / HPO, slot = rank * HPO + (hq % HPO);
		const uint32_t rb = mapa_u32(smem_u32(&bar), own);
		st_async4(mapa_u32(smem_u32(part_o + slot * 64 + 4 * c), own), a, rb);
		if (c == 0) {
			st_async1(mapa_u32(smem_u32(part_ml + 2 * slot), own), M, rb);
			st_async1(mapa_u32(smem_u32(part_ml + 2 * slot + 1), own), Ls, rb);
		}
	}
	if (warp < HPO) {
		mbar_wait_cl(&bar, 0);
		SW1_ST(9, 0);
		const int jq = lane >> 4, cc = lane & 15;
		constexpr int NU = NCT / 2;
		float Mj[NU], Lj[NU], M = -INFINITY;
		float4 Oj[NU];
#pragma unroll
		for (int k = 0; k < 4; ++k) {
			const float4 ml = *(const float4*)(part_ml + 2 * (jq * 8 + 2 * k));
			Mj[2 * k] = ml.x; Lj[2 * k] = ml.y; Mj[2 * k + 1] = ml.z; Lj[2 * k + 1] = ml.w;
		}
#pragma unroll
		for (int u = 0; u < NU; ++u) {
			const int j = (jq * NU + u) * HPO + warp;
			Oj[u] = *(const float4*)(part_o + j * 64 + 4 * cc);
			M = fmaxf(M, Mj[u]);
		}
		M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
		float Ls = 0.f;
		float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (int u = 0; u < NU; ++u) {
			const float wt = Mj[u] == -INFINITY ? 0.f : ex2(Mj[u] - M);
			Ls += wt * Lj[u];
			a.x += wt * Oj[u].x; a.y += wt * Oj[u].y; a.z += wt * Oj[u].z; a.w += wt * Oj[u].w;
		}
		Ls += __shfl_xor_sync(0xffffffffu, Ls, 16);
		a.x += __shfl_xor_sync(0xffffffffu, a.x, 16);
		a.y += __shfl_xor_sync(0xffffffffu, a.y, 16);
		a.z += __shfl_xor_sync(0xffffffffu, a.z, 16);
		a.w += __shfl_xor_sync(0xffffffffu, a.w, 16);
		const float inv = Ls > 0.f ? __fdividef(vsc, Ls) : 0.f;
		a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
		float s3 = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
		s3 += __shfl_xor_sync(0xffffffffu, s3, 1);
		s3 += __shfl_xor_sync(0xffffffffu, s3, 2);
		s3 += __shfl_xor_sync(0xffffffffu, s3, 4);
		s3 += __shfl_xor_sync(0xffffffffu, s3, 8);
		const float rn = rsqrtf(s3 * (1.f / 64.f) + 1e-5f);
		const float y0 = __fdividef(a.x * rn, 1.f + __expf(-xg[0]));
		const float y1 = __fdividef(a.y * rn, 1.f + __expf(-xg[1]));
		const float y2 = __fdividef(a.z * rn, 1.f + __expf(-xg[2]));
		const float y3 = __fdividef(a.w * rn, 1.f + __expf(-xg[3]));
		if (lane < 16) {
			__nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1), o23 = __floats2bfloat162_rn(y2, y3);
			uint2 st;
			st.x = *reinterpret_cast<uint32_t*>(&o01);
			st.y = *reinterpret_cast<uint32_t*>(&o23);
			*(uint2*)(p.out + (rank * HPO + warp) * 64 + 4 * cc) = st;
		}
		SW1_ST(10, __float_as_uint(y3));
	}
}

template <int WARPS, int S, bool TS, int NT = 1>
static size_t dec_smem() {
	constexpr int LT = TS ? 8 : 1;
	constexpr int GCAP = (WARPS == 4 && S == 2) ? 1024 : 2048;
	return (size_t)WARPS * S * 32 * 256 + WARPS * 2 * S * 32 * 4 + NT * 16 * 128 + 2 * LT * 128 + LT * 64 * 4 + GCAP +
		NT * 16 * 64 * 4 + NT * 16 * 4 + ((SW13_L && WARPS == 8 && S == 2) ? (WARPS - 1) * (NT * 16 * 64 * 4 + NT * 16 * 4) : 0);
}

template <int S>
static size_t verwg_smem() { return (size_t)S * 64 * 256 + 4 * 72 * 64 + 4 * 4096 + 2 * S * 64 * 4 + 2 * 8 * 128 + 8 * 64 * 4 + 4096; }

template <int S>
static size_t wsv2_smem() { return (size_t)S * 64 * 256 + 8 * 72 * 64 + 4 * 4096 + 2 * 8 * 128 + 8 * 64 * 4 + 8192 + 256 * 128 + 256 * 4; }

template <int S>
static size_t wsv_smem() { return (size_t)S * 64 * 256 + 4 * 72 * 64 + 4 * 4096 + 2 * 8 * 128 + 8 * 64 * 4 + 4096; }

template <typename K>
static void launch(K kernel, dim3 grid, int threads, size_t smem, int cl, cudaStream_t st, const Params& p) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = grid;
	cfg.blockDim = dim3(threads);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = st;
	cudaLaunchAttribute attr[3];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = cl;
	attr[0].val.clusterDim.y = 1;
	attr[0].val.clusterDim.z = 1;
	attr[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
	attr[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
	attr[2].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[2].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr;
	cfg.numAttrs = (p.flags & FLAG_PDL) ? 3 : 2;
	const cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, p);
	if (err != cudaSuccess) throw std::runtime_error(std::string("attention launch failed: ") + cudaGetErrorString(err));
}

template <typename K>
static void set_attrs(K kernel, size_t smem) {
	cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
	if (err == cudaSuccess) err = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
	if (err != cudaSuccess) throw std::runtime_error(std::string("attention set_attrs failed: ") + cudaGetErrorString(err));
}

template <typename K>
static int occ_clusters(K kernel, int threads, size_t smem, int cl) {
	set_attrs(kernel, smem);
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(cl * 64, 1, 1);
	cfg.blockDim = dim3(threads);
	cfg.dynamicSmemBytes = smem;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
	cfg.attrs = attr; cfg.numAttrs = 1;
	int n = -1;
	cudaError_t e = cudaOccupancyMaxActiveClusters(&n, kernel, &cfg);
	if (e != cudaSuccess) return -1000 - (int)e;
	return n;
}

int occupancy(int which, int cl) {
	if (which == 7) return occ_clusters(attn_flat<WS2S, false, 0, true, FLAT_PW>, 512 + FLAT_PW * 32, wsv2_smem<WS2S>(), cl);
	if (which == 0) return occ_clusters(attn_decode<4, 2, false, 1, true>, 128, dec_smem<4, 2, false>(), cl);
	if (which == 1) return occ_clusters(attn_decode<8, 2, false, 1, true>, 256, dec_smem<8, 2, false>(), cl);
	if (which == 3) return occ_clusters(attn_decode<4, 3, false, 1, false>, 128, dec_smem<4, 3, false>(), cl);
	if (which == 8) return occ_clusters(attn_decode<8, 3, false, 1, false>, 256, dec_smem<8, 3, false>(), cl);
	if (which == 5) return occ_clusters(attn_verify_ws2<WS2S, false>, 640, wsv2_smem<WS2S>(), cl);
	if (which == 6) return occ_clusters(attn_verify_ws<4, false>, 288, wsv_smem<4>(), cl);
	return occ_clusters(attn_verify_wg<4, true>, 256, verwg_smem<4>(), cl);
}

void launch_attn(long long qkv, long long cache_loc, long long seq_lens, long long page_table, long long k_cache,
	long long v_cache, long long k_scale, long long v_scale, long long inv_freq, long long out,
	long long ws_o, long long ws_lse, long long counters, long long prof, int B, int L, int Hq, int Hkv,
	int page_size, int max_pages, int window, int nsplit, int cl, int warps, int rope, double sm_scale,
	long long stream, int flags) {
	Params p;
	p.qkv = (const void*)qkv;
	p.flags = flags;
	p.cache_loc = (const long long*)cache_loc;
	p.seq_lens = (const int*)seq_lens;
	p.page_table = (const int*)page_table;
	p.k_cache = (uint8_t*)k_cache;
	p.v_cache = (uint8_t*)v_cache;
	p.k_scale = (const float*)k_scale;
	p.v_scale = (const float*)v_scale;
	p.inv_freq = (const float*)inv_freq;
	p.out = (__nv_bfloat16*)out;
	p.ws_o = (float*)ws_o;
	p.ws_lse = (float*)ws_lse;
	p.counters = (int*)counters;
	p.prof = (unsigned long long*)prof;
	p.B = B; p.L = L; p.Hq = Hq; p.Hkv = Hkv; p.page_size = page_size; p.max_pages = max_pages;
	p.ps_lg = -1;
	for (int k = 0; k < 31; ++k) if ((1 << k) == page_size) p.ps_lg = k;
	auto magic = [](int d, unsigned& m, int& s) {
		int l = 0;
		while ((1LL << l) < d) ++l;
		s = l;
		m = (unsigned)((((1ULL << 32) * (unsigned long long)((1LL << l) - d)) / (unsigned long long)d) + 1ULL);
	};
	magic(page_size, p.ps_m, p.ps_s);
	magic(L, p.l_m, p.l_s);
	magic(nsplit, p.ns_m, p.ns_s);
	if (cl <= 0 || (cl & (cl - 1))) throw std::runtime_error("attention: cluster size must be a power of two");
	p.window = window; p.nsplit = nsplit; p.cl = cl; p.rope = rope; p.sm_scale = (float)sm_scale;
	const bool tsplit2 = L > 1 && warps >= 20;
	const bool tsplit = L > 1 && warps >= 10;
	if (tsplit2) warps -= 20; else if (tsplit) warps -= 10;
	dim3 grid(nsplit, (L == 1 || tsplit) ? (tsplit2 ? B * L / 2 : B * L) : B, Hkv / 2);
	cudaStream_t st = (cudaStream_t)stream;
	const bool sl = window > 0;
	if (warps == 30) {
		static bool init = false;
		if (!init) { set_attrs(attn_sw1<18, 8>, sw1_smem<8>()); init = true; }
		launch(attn_sw1<18, 8>, dim3(16, 1, 1), 256, sw1_smem<8>(), 16, st, p);
		return;
	}
	if (warps == 7) {
		if (cl != 1) throw std::runtime_error("attention: flat split needs cluster size 1");
		static bool init = false;
		if (!init) {
			set_attrs(attn_flat<WS2S, false, 0, true, FLAT_PW>, wsv2_smem<WS2S>());
			set_attrs(attn_flat<WS2S, false, 0, true, 8>, wsv2_smem<WS2S>());
			set_attrs(attn_flat<WS2S, false, 0, false, 4>, wsv2_smem<WS2S>());
			init = true;
		}
		if (FLAT_PW8 && page_size == 1 && B * L > 128)
			launch(attn_flat<WS2S, false, 0, true, 8>, dim3(nsplit, 1, Hkv / 2), 768, wsv2_smem<WS2S>(), 1, st, p);
		else if (page_size == 1)
			launch(attn_flat<WS2S, false, 0, true, FLAT_PW>, dim3(nsplit, 1, Hkv / 2), 512 + FLAT_PW * 32,
				wsv2_smem<WS2S>(), 1, st, p);
		else
			launch(attn_flat<WS2S, false, 0, false, 4>, dim3(nsplit, 1, Hkv / 2), 640, wsv2_smem<WS2S>(), 1, st, p);
		return;
	}
	if (L == 1 || tsplit) {
		if (warps == 8 && tsplit) {
			static bool init = false;
			auto f = attn_decode<8, 2, true, 1, true>;
			if (!init) { set_attrs(f, dec_smem<8, 2, true>()); init = true; }
			launch(f, grid, 256, dec_smem<8, 2, true>(), cl, st, p);
		} else if (warps == 8 && sl) {
			static bool init = false;
			auto f = attn_decode<8, 2, false, 1, true>;
			if (!init) { set_attrs(f, dec_smem<8, 2, false>()); init = true; }
			launch(f, grid, 256, dec_smem<8, 2, false>(), cl, st, p);
		} else if (warps == 8) {
			static bool init = false;
			auto f = attn_decode<8, 2, false, 1, false>;
			if (!init) { set_attrs(f, dec_smem<8, 2, false>()); init = true; }
			launch(f, grid, 256, dec_smem<8, 2, false>(), cl, st, p);
		} else if (warps == 13) {
			static bool init = false;
			auto f = attn_decode_bk<8, 3, false, 1, false, SXBK>;
			if (!init) { set_attrs(f, dec_smem<8, 3, false>()); init = true; }
			launch(f, grid, 256, dec_smem<8, 3, false>(), cl, st, p);
		} else if (warps == 3) {
			static bool init = false;
			auto f = attn_decode<8, 3, false, 1, false>;
			if (!init) { set_attrs(f, dec_smem<8, 3, false>()); init = true; }
			launch(f, grid, 256, dec_smem<8, 3, false>(), cl, st, p);
		} else if (warps == 2) {
			static bool init = false;
			auto f = attn_decode<4, 3, false, 1, true>;
			if (!init) { set_attrs(f, dec_smem<4, 3, false>()); init = true; }
			launch(f, grid, 128, dec_smem<4, 3, false>(), cl, st, p);
		} else if (warps == 5) {
			static bool init = false;
			auto f = attn_decode<4, 3, false, 1, false>;
			if (!init) { set_attrs(f, dec_smem<4, 3, false>()); init = true; }
			launch(f, grid, 128, dec_smem<4, 3, false>(), cl, st, p);
		} else if (tsplit) {
			static bool init = false;
			auto f = attn_decode<4, 2, true, 1, true>;
			if (!init) { set_attrs(f, dec_smem<4, 2, true>()); init = true; }
			launch(f, grid, 128, dec_smem<4, 2, true>(), cl, st, p);
		} else {
			static bool init = false;
			auto f = attn_decode<4, 2, false, 1, true>;
			if (!init) { set_attrs(f, dec_smem<4, 2, false>()); init = true; }
			launch(f, grid, 128, dec_smem<4, 2, false>(), cl, st, p);
		}
	} else if (warps == 6 && sl) {
		static bool init = false;
		auto f = cl <= 2 ? attn_verify_ws2<WS2S, true, 1> : attn_verify_ws2<WS2S, true, 0>;
		if (!init) { set_attrs(attn_verify_ws2<WS2S, true, 1>, wsv2_smem<WS2S>()); set_attrs(attn_verify_ws2<WS2S, true, 0>, wsv2_smem<WS2S>()); init = true; }
		launch(f, grid, 640, wsv2_smem<WS2S>(), cl, st, p);
	} else if (warps == 6) {
		if (page_size == 1 && B * L > 128) {
			static bool init = false;
			auto f = cl <= 2 ? attn_verify_ws2<WS2S, false, 1, true, 8> : attn_verify_ws2<WS2S, false, 0, true, 4>;
			if (!init) { set_attrs(attn_verify_ws2<WS2S, false, 1, true, 8>, wsv2_smem<WS2S>()); set_attrs(attn_verify_ws2<WS2S, false, 0, true, 4>, wsv2_smem<WS2S>()); init = true; }
			launch(f, grid, cl <= 2 ? 768 : 640, wsv2_smem<WS2S>(), cl, st, p);
		} else {
			static bool init = false;
			auto f = cl <= 2 ? attn_verify_ws2<WS2S, false, 1> : attn_verify_ws2<WS2S, false, 0>;
			if (!init) { set_attrs(attn_verify_ws2<WS2S, false, 1>, wsv2_smem<WS2S>()); set_attrs(attn_verify_ws2<WS2S, false, 0>, wsv2_smem<WS2S>()); init = true; }
			launch(f, grid, 640, wsv2_smem<WS2S>(), cl, st, p);
		}
	} else if (warps == 9 && sl) {
		static bool init = false;
		auto f = attn_verify_ws<4, true>;
		if (!init) { set_attrs(f, wsv_smem<4>()); init = true; }
		launch(f, grid, 288, wsv_smem<4>(), cl, st, p);
	} else if (warps == 9) {
		static bool init = false;
		auto f = attn_verify_ws<4, false>;
		if (!init) { set_attrs(f, wsv_smem<4>()); init = true; }
		launch(f, grid, 288, wsv_smem<4>(), cl, st, p);
	} else if (sl) {
		static bool init = false;
		auto f = attn_verify_wg<4, true>;
		if (!init) { set_attrs(f, verwg_smem<4>()); init = true; }
		launch(f, grid, 256, verwg_smem<4>(), cl, st, p);
	} else {
		static bool init = false;
		auto f = attn_verify_wg<4, false>;
		if (!init) { set_attrs(f, verwg_smem<4>()); init = true; }
		launch(f, grid, 256, verwg_smem<4>(), cl, st, p);
	}
}
"""

ATTN3_CPP = r"""
void launch_attn(long long qkv, long long cache_loc, long long seq_lens, long long page_table, long long k_cache,
	long long v_cache, long long k_scale, long long v_scale, long long inv_freq, long long out,
	long long ws_o, long long ws_lse, long long counters, long long prof, int B, int L, int Hq, int Hkv,
	int page_size, int max_pages, int window, int nsplit, int cl, int warps, int rope, double sm_scale,
	long long stream, int flags);

int occupancy(int which, int cl);
"""

ATTN3_EXT_NAME = "layer3_dc_muse_attn_fused_c3g_c3gWR_sq_lboth_uw_pg1p8_large_a7v1_a8d83lt_fl_a6d3vj10_a8pa_a8qm_sw13c_b10k_room1102_sxbk1_lglp1_cx42cp_at2sw1q_ac3p_cg6np1_atsf1_atsf8vl"
VERIFY_FULL3 = "ws2"
VERIFY_SL3 = "ws2"
SL_PLAN3 = 1
FLAT3 = 1
FLAT3_MINB = 2
_OCC3 = {}
_WS3 = {}

def _capacity3(which, cl):
	key = (which, cl)
	if key not in _OCC3:
		_OCC3[key] = _ATTN3_EXT().occupancy(which, cl) * cl
	return _OCC3[key]

# Picks splits, cluster size and warp layout for an attention launch.
def _plan3(B, L, nhp, window, max_keys):
	if (FLAT3 and L > 1 and not window and FLAT3_MINB <= B <= 64
		and B * ((max_keys + L + 63) // 64 + 64) * 264 < (1 << 32)):
		return max(1, _capacity3(7, 1) // nhp), 1, 7
	keys = min(max_keys, window + L) if window else max_keys
	units = B * nhp
	if L > 1 and window and units * L <= 8:
		return 8, 8, 18
	if L == 1:
		tiles = (keys + 31) // 32
		warps = 8 if units <= 2 else 4
		if window:
			ns = 8
		elif units >= 32:
			ns = 8
		elif units >= 16:
			ns = 16
		else:
			ns = 8
			while ns * 2 * units <= 256 and ns * 2 * warps * 2 <= tiles:
				ns *= 2
		which = 1 if warps == 8 else 0
		if not window and warps == 4:
			warps, which = 5, 3
		if not window and warps == 8:
			warps, which = 3, 8
		if not window and ns > 16 and units * ns > _capacity3(which, 8):
			ns8 = max(8, (_capacity3(which, 8) // units) // 8 * 8)
			if ns8 * 8 >= ns * 7 or units * ns > _capacity3(which, 2):
				ns = ns8
	else:
		tiles = (keys + 63) // 64
		warps = {"wg": 8, "ws": 9, "ws2": 6}[VERIFY_SL3 if window else VERIFY_FULL3]
		which = {8: 2, 9: 6, 6: 5}[warps]
		if window and warps == 6 and SL_PLAN3 == 1:
			cap = _capacity3(which, 2)
			ns = 8
			while ns > 1 and units * ns > cap:
				ns //= 2
			return ns, min(ns, 2), warps
		if window:
			ns = 16 if units * 16 <= _capacity3(which, 16) else 8
		elif units >= 32:
			ns = 8
		elif units >= 16:
			ns = 16
		else:
			cap = _capacity3(which, 8)
			ns = max(8, min((cap // units) // 8 * 8, (tiles // 2) // 8 * 8))
	if ns <= 16:
		while ns > 1 and units * ns > _capacity3(which, min(ns, 8) if window else 1):
			ns //= 2
	cl = 16 if ns == 16 and units * 16 <= _capacity3(which, 16) else min(ns, 8)
	while cl > 1 and (ns % cl or units * ns > _capacity3(which, cl)):
		cl //= 2
	if window and L == 1 and warps == 4 and cl == 8 and units * ns <= 128:
		warps = 2
	return ns, cl, warps

def _workspace3(device, B, nhp, nclu, rows):
	key = (str(device), B, nhp, nclu, rows)
	ws = _WS3.get(key)
	if ws is None:
		ws = (torch.empty(max(1, B * nhp * nclu * rows * 64), dtype=torch.float32, device=device),
			torch.empty(max(1, B * nhp * nclu * rows), dtype=torch.float32, device=device),
			torch.zeros(B * nhp * 16, dtype=torch.int32, device=device))
		_WS3[key] = ws
	return ws

_SXBK_WS = {}

def _sxbk_ws(device, units):
	key = (str(device), units)
	w = _SXBK_WS.get(key)
	if w is None:
		w = torch.zeros(units * 16 * 72, dtype=torch.float32, device=device)
		_SXBK_WS[key] = w
	return w

def _use3(batch, length, window):
	return True

_ATTN3_NOPDL = 0
_ATTN3 = None

def _ATTN3_EXT():
	global _ATTN3
	if _ATTN3 is None:
		_ATTN3 = load_inline(
			name=ATTN3_EXT_NAME,
			cpp_sources=ATTN3_CPP,
			cuda_sources=ATTN3_CUDA,
			functions=["launch_attn", "occupancy"],
			extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
			verbose=False,
		)
	return _ATTN3

# Generates the wgmma specializations for accumulator widths 8 to 64, substituted into MOE_CUDA.
def _moe_wgmma_specs():
	out = []
	for n in range(8, 72, 8):
		na = n // 2
		acc = ",".join("%%%d" % i for i in range(na))
		a0 = na
		cons = ", ".join('"+f"(d[%d])' % i for i in range(na))
		out.append(
			"template <> DEVI void wgmma_bf16<%d>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d) {\n"
			"  asm volatile(\"{\\n .reg .pred p;\\n setp.ne.b32 p, %%%d, 0;\\n\"\n"
			"    \"wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%%%d,%%%d,%%%d,%%%d}, %%%d, p, 1, 1, 0;\\n}\\n\"\n"
			"    : %s\n"
			"    : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"l\"(desc), \"r\"(scale_d));\n"
			"}\n" % (n, na + 5, n, acc, a0, a0 + 1, a0 + 2, a0 + 3, na + 4, cons))
	return "\n".join(out)

# Routed experts: route, main and finalize kernels and the moe_forward launcher.
MOE_CUDA = r"""
#define MOE_ZIP 0
#define MOE_SSQFIN 1
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__

namespace moe {
DEVI float tanh_fast(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

constexpr int HID = 4096;
constexpr int NLOC = 32;
constexpr int RB1 = 128;
constexpr int RB2 = 64;
constexpr int UNIT = 2304;
constexpr int SC8_HC = 8 * 2048 + 32 * 44, SC8_STAGE = 2 * SC8_HC, SC8_GST = 35584, SC8_XREC = 6145;
constexpr int HDR_BYTES = 2048;
constexpr int IKB_ROW = 4096 + 128;
constexpr int RING = 8;
constexpr int CW = 16;
constexpr int NTHREADS = (CW + 2) * 32;
constexpr int PQ_NW = 18, PQ_NT = PQ_NW * 32;
constexpr int C_WORK = 0, C_EXIT = 1, C_GATHER = 2, C_G1 = 3, C_DONE = 40, C_FSEEN = 41;
constexpr int C_TK = 160;
constexpr int C_SET = 64, C_ARR = 128, C_TOTAL = 160;

struct Sched {
	int n1, ntotal, nexp, nt;
	int e[32];
	int cnt[32];
	int off[32];
	int ntg[32];
	int t1[33];
	int t2[33];
	int g1target[32];
	int ppad, pad1;
	int n2u, nh, nq;
	unsigned splitmask;
	int offe[32];
	union {
		unsigned bm[64];
		struct {
			int gtok[8];
			unsigned gz;
		};
	};
};

struct TileInfo {
	int ph, e, pos_base, n, rt, KC, c, nch;
};

struct MainParams {
	int* ids_flag;
	const uint8_t* w1;
	const uint8_t* w2;
	const float* gsc1;
	const float* gsc2;
	const float* normw;
	const __nv_bfloat16* x;
	const int* sorted_tok;
	const Sched* sched;
	__nv_bfloat16* xs;
	__nv_bfloat16* inter;
	float* Y;
	float* ssq;
	int* counters;
	long long* dbg;
	int pcap;
	const int* ids;
	const int* ls_ptr;
	int ls_val;
	int M;
	const float* tw;
	const int* pos_of_pair;
	__nv_bfloat16* out;
	int fin;
	int pdl_x;
	int bitmaps;
	uint32_t m16;
	int hsplit;
	const int* xi; const uint8_t* xw; uint32_t xm8[2][32];
	const int* xi2; const uint8_t* xw2; uint32_t xm2[2][32];
	int split, splitq, splith;
	int tks, capx, pcapx;
	const float* pn_acc; const float* pn_g; __nv_bfloat16* pn_x; int pn;
};

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void l2_discard_line(const void* p) { asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory"); }

DEVI uint64_t policy_evict_last_w() {
	uint64_t pol;
	asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
	return pol;
}

DEVI void st_v4_hint_w(void* p, uint4 v, uint64_t pol) {
	asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}

#define DBG(slot, val) do {} while (0)
DEVI long long gtime() { return 0; }
DEVI long long eclk() { return 0; }
DEVI void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

DEVI void mbar_init(uint64_t* bar, uint32_t count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}

DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

DEVI void mbar_arrive(uint64_t* bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}

DEVI bool mbar_try_wait(uint32_t bar, uint32_t parity) {
	uint32_t ok;
	asm volatile(
		"{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
		: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
	return ok != 0;
}

DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
	const uint32_t a = smem_u32(bar);
	while (!mbar_try_wait(a, parity)) {}
}

DEVI void mbar_wait_loop(uint32_t a, uint32_t parity) {
	asm volatile("{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra LAB_WAIT;\n}\n"
		:: "r"(a), "r"(parity) : "memory");
}

DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
		:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

DEVI void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
		:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}

DEVI uint64_t policy_evict_first() {
	uint64_t pol;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
	return pol;
}

DEVI void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEVI void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }

DEVI int ld_acquire(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
	return v;
}

DEVI void named_bar_sync(int id, int n) {
	asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}

DEVI int r6kp(int f) {
	const int L = f & 63;
	return (f & ~63) | (((L >> 2) & 3) << 4) | (((L >> 1) & 1) << 3) | ((L >> 4) << 1) | (L & 1);
}

DEVI uint32_t bmul_lo(uint32_t a, uint32_t s) {
	__nv_bfloat162 av = *reinterpret_cast<__nv_bfloat162*>(&a);
	__nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
	__nv_bfloat162 r = __hmul2(av, __low2bfloat162(sv));
	return *reinterpret_cast<uint32_t*>(&r);
}

DEVI uint32_t bmul_hi(uint32_t a, uint32_t s) {
	__nv_bfloat162 av = *reinterpret_cast<__nv_bfloat162*>(&a);
	__nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
	__nv_bfloat162 r = __hmul2(av, __high2bfloat162(sv));
	return *reinterpret_cast<uint32_t*>(&r);
}

DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

DEVI void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
	asm volatile(
		"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEVI void keep(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }
DEVI void keepf(float& r) { asm volatile("" : "+f"(r) :: "memory"); }

DEVI uint64_t make_desc(uint32_t saddr) {
	return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

DEVI size_t sa_row(int kb, int pos, size_t pcl) {
	return (((size_t)(kb >> 2) * (pcl >> 3) + (size_t)(pos >> 3)) * 32 + (size_t)((kb & 3) * 8 + (pos & 7))) * 64;
}

template <int N> DEVI void wgmma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d);

@@WGMMA_SPECS@@
// Counts token-expert pairs per local expert, then writes the sorted pair list and the per-expert schedule.
__global__ void __launch_bounds__(1024) route_kernel(const int* __restrict__ ids, int M, const int* __restrict__ ls_ptr,
	int ls_val, int R, int NT, int* __restrict__ pos_of_pair,
	int* __restrict__ sorted_tok, Sched* __restrict__ sched, long long* dbgr) {
	griddep_launch();
	__shared__ int cnt[32], off[32], run[32], tot[32];
	__shared__ int wcnt[32][33];
	__shared__ int order[32];
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int ls = ls_ptr ? ls_ptr[0] : ls_val;
	if (tid < 32) { cnt[tid] = 0; run[tid] = 0; }
	__syncthreads();
	const int NP = M * 8;
	for (int i = tid; i < NP; i += 1024) {
		const int v = (ids[i] - ls) & 255;
		if (v < NLOC) atomicAdd(&cnt[v], 1);
	}
	__syncthreads();
	if (warp == 0) {
		const int v = (cnt[lane] + 7) & ~7;
		int a = v;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			const int u = __shfl_up_sync(0xffffffffu, a, d);
			if (lane >= d) a += u;
		}
		off[lane] = a - v;
		if (lane == 31) sched->ppad = a;
	}
	__syncthreads();
	if (tid < 32 * 8) {
		const int e = tid >> 3, k = tid & 7;
		const int p0 = off[e] + cnt[e] + k;
		if (p0 < off[e] + ((cnt[e] + 7) & ~7)) sorted_tok[p0] = -1;
	}
	for (int cs = 0; cs < NP; cs += 1024) {
		wcnt[warp][lane] = 0;
		__syncthreads();
		const int i = cs + tid;
		int e = -1;
		if (i < NP) {
			const int v = (ids[i] - ls) & 255;
			if (v < NLOC) e = v;
		}
		const unsigned key = e >= 0 ? (unsigned)e : (unsigned)(64 + lane);
		const unsigned mask = __match_any_sync(0xffffffffu, key);
		const int rank = __popc(mask & ((1u << lane) - 1u));
		if (e >= 0 && rank == 0) wcnt[warp][e] = __popc(mask);
		__syncthreads();
		if (tid < 32) {
			int a = 0;
			for (int w = 0; w < 32; ++w) { const int v = wcnt[w][tid]; wcnt[w][tid] = a; a += v; }
			tot[tid] = a;
		}
		__syncthreads();
		if (i < NP) {
			if (e >= 0) {
				const int pos = off[e] + run[e] + wcnt[warp][e] + rank;
				pos_of_pair[i] = pos;
				sorted_tok[pos] = i >> 3;
			} else {
				pos_of_pair[i] = -1;
			}
		}
		__syncthreads();
		if (tid < 32) run[tid] += tot[tid];
		__syncthreads();
	}
	if (warp == 0) {
		const int e = lane;
		const int c = cnt[e];
		int rank = 0;
		for (int o = 0; o < NLOC; ++o) {
			const int co = cnt[o];
			rank += (co > c) || (co == c && o < e);
		}
		order[rank] = e;
		__syncwarp();
		const int ek = order[lane];
		const int ck = cnt[ek];
		const int ntg = (ck + NT - 1) / NT;
		const int RT1 = 2 * HID / R, RT2 = HID / R;
		const int v1 = ntg * RT1, v2 = ntg * RT2;
		int s1 = v1, s2 = v2;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			const int a = __shfl_up_sync(0xffffffffu, s1, d);
			const int b = __shfl_up_sync(0xffffffffu, s2, d);
			if (lane >= d) { s1 += a; s2 += b; }
		}
		const int nexp = __popc(__ballot_sync(0xffffffffu, c > 0));
		sched->e[lane] = ek; sched->cnt[lane] = ck; sched->off[lane] = off[ek]; sched->ntg[lane] = ntg;
		sched->t1[lane] = s1 - v1; sched->t2[lane] = s2 - v2;
		sched->g1target[e] = ((c + NT - 1) / NT) * RT1;
		if (lane == 31) {
			sched->t1[32] = s1; sched->t2[32] = s2;
			sched->n1 = s1; sched->ntotal = s1 + s2; sched->nexp = nexp; sched->nt = NT;
		}
	}
}

DEVI uint32_t co_lds16(uint32_t a) {
	uint16_t v;
	asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a) : "memory");
	return v;
}

DEVI uint32_t co_lds32(uint32_t a) {
	uint32_t v;
	asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
	return v;
}

DEVI uint4 co_lds128(uint32_t a) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
	return v;
}

constexpr int COOP_OFF_M = 230400;
constexpr int COOP_OFF_L = 228480;
extern __shared__ __align__(1024) uint8_t coop_dyn[];
DEVI uint32_t coop_base(int off) { return smem_u32(coop_dyn) + (uint32_t)off + (threadIdx.x >> 5) * 128u; }

DEVI void eps_cp4(uint32_t s, const float* gp) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(gp) : "memory");
}

DEVI void bc_decode2(uint32_t x, uint32_t y, uint32_t* d) {
	asm(
		"{ .reg .b32 h0, h1, h2, h3, h4, h5, h6;\n"
		"prmt.b32 h6, %8, %9, 0x4163;\n"
		"shf.r.wrap.b32 h5, %9, %9, 22;\n"
		"lop3.b32 %0, %9, %8, 0x81c081c0, 0x28;\n"
		"shf.r.wrap.b32 h0, %8, %8, 4;\n"
		"mul.lo.u32 h2, %8, 4;\n"
		"and.b32 %1, h0, 0x81c081c0;\n"
		"mul.lo.u32 h1, %8, 64;\n"
		"and.b32 %2, h1, 0x81c081c0;\n"
		"and.b32 %3, h2, 0x81c081c0;\n"
		"shf.r.wrap.b32 h4, %9, %9, 12;\n"
		"and.b32 %6, h5, 0x81c081c0;\n"
		"shf.r.wrap.b32 h3, %9, %9, 2;\n"
		"and.b32 %7, h6, 0x81c081c0;\n"
		"and.b32 %5, h4, 0x81c081c0;\n"
		"and.b32 %4, h3, 0x81c081c0;\n"
		"}\n"
		: "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
		: "r"(x), "r"(y));
}

DEVI void bc_decode2t(uint32_t x, uint32_t y, uint32_t* d) {
	asm(
		"{ .reg .b32 h0, h1, h2, h3, h4, h5, h6;\n"
		"shf.r.wrap.b32 h4, %9, %9, 12;\n"
		"shf.r.wrap.b32 h5, %9, %9, 22;\n"
		"mul.lo.u32 h2, %8, 4;\n"
		"shf.r.wrap.b32 h3, %9, %9, 2;\n"
		"mul.lo.u32 h1, %8, 64;\n"
		"and.b32 %5, h4, 0x81c081c0;\n"
		"and.b32 %2, h1, 0x81c081c0;\n"
		"prmt.b32 h6, %8, %9, 0x4163;\n"
		"shf.r.wrap.b32 h0, %8, %8, 4;\n"
		"and.b32 %4, h3, 0x81c081c0;\n"
		"and.b32 %7, h6, 0x81c081c0;\n"
		"lop3.b32 %0, %9, %8, 0x81c081c0, 0x28;\n"
		"and.b32 %1, h0, 0x81c081c0;\n"
		"and.b32 %6, h5, 0x81c081c0;\n"
		"and.b32 %3, h2, 0x81c081c0;\n"
		"}\n"
		: "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
		: "r"(x), "r"(y));
}

template <int N, int GW>
DEVI void wg_stage(float (&acc)[32], const uint8_t* cbase, const uint8_t* sbase, uint64_t desc0, int scale_first, uint32_t m16) {
	uint32_t A[2][16];
	const uint32_t dlo = __shfl_sync(0xffffffffu, (uint32_t)desc0, 0);
	const uint64_t dbase = ((uint64_t)0x40000100u << 32) | dlo;
	uint4 qn = *reinterpret_cast<const uint4*>(cbase);
	uint2 svn = *reinterpret_cast<const uint2*>(sbase);
#pragma unroll
	for (int j = 0; j < GW; ++j) {
		const uint4 q = qn;
		const uint2 sv = svn;
		const uint32_t SA0 = __byte_perm(sv.x, 0, 0x4140) * m16 + 0x70007000u;
		const uint32_t SB0 = __byte_perm(sv.x, 0, 0x4342) * m16 + 0x70007000u;
		const uint32_t SA1 = __byte_perm(sv.y, 0, 0x4140) * m16 + 0x70007000u;
		const uint32_t SB1 = __byte_perm(sv.y, 0, 0x4342) * m16 + 0x70007000u;
		uint32_t* a = A[j & 1];
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const uint32_t w = (&q.x)[i];
			const uint32_t sa = i < 2 ? SA0 : SA1;
			const uint32_t sbb = i < 2 ? SB0 : SB1;
			const uint32_t r0 = w & 0x81C081C0u;
			const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
			const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
			const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
			if (i & 1) {
				a[4 * i + 0] = bmul_hi(r0, sa); a[4 * i + 1] = bmul_hi(r1, sbb); a[4 * i + 2] = bmul_hi(r2, sa); a[4 * i + 3] = bmul_hi(r3, sbb);
			} else {
				a[4 * i + 0] = bmul_lo(r0, sa); a[4 * i + 1] = bmul_lo(r1, sbb); a[4 * i + 2] = bmul_lo(r2, sa); a[4 * i + 3] = bmul_lo(r3, sbb);
			}
		}
		wg_fence();
#pragma unroll
		for (int i = 0; i < 4; ++i)
			wgmma_bf16<N>(acc, a[4 * i + 0], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3],
				dbase + (uint64_t)((j * 1024 + i * 32) >> 4), (j == 0 && i == 0) ? scale_first : 1);
		wg_commit();
		if (j + 1 < GW) {
			qn = *reinterpret_cast<const uint4*>(cbase + (j + 1) * UNIT);
			svn = *reinterpret_cast<const uint2*>(sbase + (j + 1) * UNIT);
		}
		wg_wait<1>();
		if (j > 0) {
#pragma unroll
			for (int r = 0; r < 16; ++r) keep(A[(j - 1) & 1][r]);
		}
	}
	wg_wait<0>();
#pragma unroll
	for (int r = 0; r < 16; ++r) keep(A[(GW - 1) & 1][r]);
#pragma unroll
	for (int r = 0; r < N / 2; ++r) keepf(acc[r]);
}

template <int NT_T, int NACC, int GW, int PITCH>
DEVI void mma_stage_r(float (&acc)[32], const uint8_t* cbase, const uint8_t* sbase, uint32_t a0b, uint32_t m16) {
#pragma unroll
	for (int j = 0; j < GW; ++j) {
		const uint4 q = *reinterpret_cast<const uint4*>(cbase + j * UNIT);
		const uint2 sv = *reinterpret_cast<const uint2*>(sbase + j * UNIT);
		const uint32_t SA0 = __byte_perm(sv.x, 0, 0x4140) * m16 + 0x70007000u;
		const uint32_t SB0 = __byte_perm(sv.x, 0, 0x4342) * m16 + 0x70007000u;
		const uint32_t SA1 = __byte_perm(sv.y, 0, 0x4140) * m16 + 0x70007000u;
		const uint32_t SB1 = __byte_perm(sv.y, 0, 0x4342) * m16 + 0x70007000u;
		uint32_t b[NT_T][8];
#pragma unroll
		for (int nt = 0; nt < NT_T; ++nt) {
			ldsm_x4(a0b + j * 128 + nt * 8 * PITCH, b[nt][0], b[nt][1], b[nt][2], b[nt][3]);
			ldsm_x4(a0b + j * 128 + nt * 8 * PITCH + 64, b[nt][4], b[nt][5], b[nt][6], b[nt][7]);
		}
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const uint32_t w = (&q.x)[i];
			const uint32_t sa = i < 2 ? SA0 : SA1;
			const uint32_t sbb = i < 2 ? SB0 : SB1;
			const uint32_t r0 = w & 0x81C081C0u;
			const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
			const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
			const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
			uint32_t a0, a1, a2, a3;
			if (i & 1) {
				a0 = bmul_hi(r0, sa); a1 = bmul_hi(r1, sbb); a2 = bmul_hi(r2, sa); a3 = bmul_hi(r3, sbb);
			} else {
				a0 = bmul_lo(r0, sa); a1 = bmul_lo(r1, sbb); a2 = bmul_lo(r2, sa); a3 = bmul_lo(r3, sbb);
			}
			float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) mma_bf16(ac + nt * 4, a0, a1, a2, a3, b[nt][2 * i], b[nt][2 * i + 1]);
		}
	}
}

template <int NT_T, int NACC>
DEVI void fold_acc(float (&acc)[32]) {
#pragma unroll
	for (int a = 1; a < NACC; ++a)
#pragma unroll
		for (int i = 0; i < NT_T * 4; ++i) { acc[i] += acc[a * NT_T * 4 + i]; acc[a * NT_T * 4 + i] = 0.f; }
}

template <int NT_T, int GW, int PITCH>
DEVI void mma_stage_w(float (&acc)[32], const uint8_t* cbase, const uint8_t* sbase, uint32_t a0b, uint32_t m16) {
	const uint32_t ln = threadIdx.x & 31u, tq = ln & 3u;
#pragma unroll
	for (int j = 0; j < GW; ++j) {
		const uint4 q = *reinterpret_cast<const uint4*>(cbase + j * UNIT);
		uint32_t SA0, SB0, SA1, SB1;
		if (j == 0) {
			const uint2 sv = *reinterpret_cast<const uint2*>(sbase);
			SA0 = __byte_perm(sv.x, 0, 0x4140) * m16 + 0x70007000u;
			SB0 = __byte_perm(sv.x, 0, 0x4342) * m16 + 0x70007000u;
			SA1 = __byte_perm(sv.y, 0, 0x4140) * m16 + 0x70007000u;
			SB1 = __byte_perm(sv.y, 0, 0x4342) * m16 + 0x70007000u;
		} else {
			const uint32_t sw = *reinterpret_cast<const uint16_t*>(sbase + j * UNIT + tq * 2u);
			const uint32_t e = __byte_perm(sw, 0, 0x4140u) * m16 + 0x70007000u;
			uint4 s4;
			s4.x = __shfl_sync(0xffffffffu, e, 0, 4); s4.y = __shfl_sync(0xffffffffu, e, 1, 4);
			s4.z = __shfl_sync(0xffffffffu, e, 2, 4); s4.w = __shfl_sync(0xffffffffu, e, 3, 4);
			SA0 = s4.x; SB0 = s4.y; SA1 = s4.z; SB1 = s4.w;
		}
		uint32_t a[4][4];
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const uint32_t w = (&q.x)[i];
			const uint32_t sa = i < 2 ? SA0 : SA1;
			const uint32_t sbb = i < 2 ? SB0 : SB1;
			const uint32_t r0 = w & 0x81C081C0u;
			const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
			const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
			const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
			if (i & 1) {
				a[i][0] = bmul_hi(r0, sa); a[i][1] = bmul_hi(r1, sbb); a[i][2] = bmul_hi(r2, sa); a[i][3] = bmul_hi(r3, sbb);
			} else {
				a[i][0] = bmul_lo(r0, sa); a[i][1] = bmul_lo(r1, sbb); a[i][2] = bmul_lo(r2, sa); a[i][3] = bmul_lo(r3, sbb);
			}
		}
#pragma unroll
		for (int nt = 0; nt < NT_T; ++nt) {
			uint32_t b[8];
			ldsm_x4(a0b + j * 128 + nt * 8 * PITCH, b[0], b[1], b[2], b[3]);
			ldsm_x4(a0b + j * 128 + nt * 8 * PITCH + 64, b[4], b[5], b[6], b[7]);
#pragma unroll
			for (int i = 0; i < 4; ++i) mma_bf16(acc + nt * 4, a[i][0], a[i][1], a[i][2], a[i][3], b[2 * i], b[2 * i + 1]);
		}
	}
}

template <int R, int STAGE_BYTES>
DEVI int choose_kc(int nall) {
	constexpr int NB = R / 64;
	constexpr int P = 4 / NB;
#pragma unroll
	for (int kc = 1024; kc >= 256; kc >>= 1) {
		if (kc / 64 < P) break;
		const int act = P > 1 ? nall * (2 * kc + 16) : (kc / 64) * nall * 128;
		if (NB * (kc / 64) * UNIT + act <= STAGE_BYTES) return kc;
	}
	return 64 * P;
}

DEVI uint4 lds128(uint32_t a);
DEVI uint2 lds64(uint32_t a);
DEVI uint32_t opq2_u32(uint32_t x) { uint32_t o; asm volatile("{\n .reg .u32 z;\n mov.u32 z, %%tid.z;\n xor.b32 %0, %1, z;\n}\n" : "=r"(o) : "r"(x)); return o; }
DEVI uint32_t lds32_a(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEVI uint32_t sp_sel(uint32_t a, uint32_t c) { uint32_t d; asm("lop3.b32 %0, %1, 0x01F001F0, %2, 0xE2;" : "=r"(d) : "r"(a), "r"(c)); return d; }
DEVI uint32_t opq3_u32(uint32_t x) { uint32_t o; asm volatile("{\n .reg .u32 z;\n mov.u32 z, %%tid.x;\n shr.u32 z, z, 31;\n add.u32 %0, %1, z;\n}\n" : "=r"(o) : "r"(x)); return o; }
DEVI bool ub_b(bool c) { return __shfl_sync(0xffffffffu, opq3_u32(c ? 1u : 0u), 0) != 0u; }
DEVI void mbar_wait_ub(uint64_t* bar, uint32_t parity) { const uint32_t a = smem_u32(bar); while (!ub_b(mbar_try_wait(a, parity))) {} }
DEVI uint32_t opq_u32(uint32_t x) { uint32_t o; asm volatile("mov.u32 %0, %1;" : "=r"(o) : "r"(x)); return o; }
DEVI void mbar_arrive_a(uint32_t a) { asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(a) : "memory"); }
DEVI void mbar_wait_q(uint32_t a, uint32_t q) { asm volatile("{\n .reg .pred p;\n .reg .u32 t;\n bfe.u32 t, %1, 5, 1;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], t;\n @!p bra.uni LAB_WAIT;\n}\n" :: "r"(a), "r"(q) : "memory"); }
DEVI void mbar_wait_lu(uint32_t a, uint32_t parity) { asm volatile("{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra.uni LAB_WAIT;\n}\n" :: "r"(a), "r"(parity) : "memory"); }

template <int N, int GW>
DEVI void wg_stage_kl(float (&acc)[32], uint32_t off, uint32_t ck, uint32_t sk, uint32_t skm, uint32_t dku, uint32_t cp, uint32_t cc) {
	static_assert(GW == 4, "kq: 4 k64 groups per stage");
	uint32_t A[2][16];
	const uint64_t dbase = ((uint64_t)0x40000100u << 32) | ((off >> 4) + dku);
	const uint32_t so = lds32_a(sk + off), sx = lds32_a(skm + off);
	const uint32_t S0 = sp_sel(so, cc);
	const uint32_t S1 = sp_sel(__funnelshift_r(so, so, 5u), S0);
	const uint32_t S2 = sp_sel(__funnelshift_r(so, so, 10u), S1);
	const uint32_t S3 = sp_sel(__funnelshift_r(sx, sx, cp), S2);
	const uint32_t S[4] = {S0, S1, S2, S3};
	uint4 qn = lds128(ck + off);
#pragma unroll
	for (int j = 0; j < GW; ++j) {
		const uint4 q = qn;
		const uint32_t s = S[j];
		uint32_t* a = A[j & 1];
		uint32_t bd[16];
		bc_decode2(q.z, q.w, bd + 8);
		bc_decode2(q.x, q.y, bd);
#pragma unroll
		for (int i_ = 0; i_ < 4; ++i_) {
			const int i = (0x2310 >> (4 * i_)) & 3;
			const uint32_t r0 = bd[4 * i + 0];
			const uint32_t r1 = bd[4 * i + 1];
			const uint32_t r2 = bd[4 * i + 2];
			const uint32_t r3 = bd[4 * i + 3];
			a[4 * i + 0] = bmul_lo(r0, s); a[4 * i + 1] = bmul_hi(r1, s); a[4 * i + 2] = bmul_lo(r2, s); a[4 * i + 3] = bmul_hi(r3, s);
		}
		wg_fence();
#pragma unroll
		for (int i = 0; i < 4; ++i)
			wgmma_bf16<N>(acc, a[4 * i + 0], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3],
				dbase + (uint64_t)((j * 1024 + i * 32) >> 4), 1);
		wg_commit();
		if (j + 1 < GW) qn = lds128(ck + off + (j + 1) * 2048);
		if (j > 0 && j + 1 < GW) {
			wg_wait<1>();
#pragma unroll
			for (int r = 0; r < 16; ++r) keep(A[(j - 1) & 1][r]);
		}
	}
	wg_wait<0>();
#pragma unroll
	for (int r = 0; r < 16; ++r) keep(A[(GW - 1) & 1][r]);
	if (GW > 1) {
#pragma unroll
		for (int r = 0; r < 16; ++r) keep(A[GW & 1][r]);
	}
#pragma unroll
	for (int r = 0; r < N / 2; ++r) keepf(acc[r]);
}

template <int N, int GW>
DEVI void wg_stage_kl_t1(float (&acc)[32], uint32_t off, uint32_t ck, uint32_t sk, uint32_t skm, uint32_t dku, uint32_t cp, uint32_t cc) {
	static_assert(GW == 4, "kq: 4 k64 groups per stage");
	uint32_t A[2][16];
	const uint64_t dbase = ((uint64_t)0x40000100u << 32) | ((off >> 4) + dku);
	const uint32_t so = lds32_a(sk + off);
	const uint32_t S0 = sp_sel(so, cc);
	const uint32_t S1 = sp_sel(__funnelshift_r(so, so, 5u), S0);
	const uint32_t S2 = sp_sel(__funnelshift_r(so, so, 10u), S1);
	const uint32_t S[3] = {S0, S1, S2};
	uint4 qn = lds128(ck + off);
#pragma unroll
	for (int j = 0; j < GW; ++j) {
		const uint4 q = qn;
		uint32_t s;
		if (j == 3) {
			const uint32_t sx = lds32_a(skm + off);
			s = sp_sel(__funnelshift_r(sx, sx, cp), S2);
		} else {
			s = S[j];
		}
		uint32_t* a = A[j & 1];
		uint32_t bd[16];
		bc_decode2t(q.x, q.y, bd);
		bc_decode2t(q.z, q.w, bd + 8);
#pragma unroll
		for (int i_ = 0; i_ < 4; ++i_) {
			const int i = (0x0123 >> (4 * i_)) & 3;
			const uint32_t r2 = bd[4 * i + 2];
			a[4 * i + 2] = bmul_lo(r2, s);
			const uint32_t r3 = bd[4 * i + 3];
			a[4 * i + 3] = bmul_hi(r3, s);
			const uint32_t r1 = bd[4 * i + 1];
			a[4 * i + 1] = bmul_hi(r1, s);
			const uint32_t r0 = bd[4 * i + 0];
			a[4 * i + 0] = bmul_lo(r0, s);
		}
		wg_fence();
		if (j + 1 < GW) qn = lds128(ck + off + (j + 1) * 2048);
#pragma unroll
		for (int i = 0; i < 4; ++i)
			wgmma_bf16<N>(acc, a[4 * i + 0], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3],
				dbase + (uint64_t)((j * 1024 + i * 32) >> 4), 1);
		wg_commit();
		if (j > 0 && j + 1 < GW) {
			wg_wait<1>();
#pragma unroll
			for (int r = 0; r < 16; ++r) keep(A[(j - 1) & 1][r]);
		}
	}
	wg_wait<0>();
#pragma unroll
	for (int r = 0; r < 16; ++r) keep(A[(GW - 1) & 1][r]);
	if (GW > 1) {
#pragma unroll
		for (int r = 0; r < 16; ++r) keep(A[GW & 1][r]);
	}
#pragma unroll
	for (int r = 0; r < N / 2; ++r) keepf(acc[r]);
}

template <int N, int NSTAGES, int STAGE_BYTES, int TKV = 0>
DEVI void tile_run(float (&acc)[32], const TileInfo* info, uint64_t* full, int& st, uint32_t& fph, uint32_t tnch, int nst,
	uint32_t ck, uint32_t sk, uint32_t dk, int lane
) {
	static_assert(NSTAGES == 3, "x32: ring test is bit 4");
	const uint32_t zk = smem_u32(full) + (uint32_t)(HDR_BYTES + SC8_STAGE);
#pragma unroll
	for (int r = 0; r < N / 8; ++r) asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(acc[4 * r]), "=f"(acc[4 * r + 1]), "=f"(acc[4 * r + 2]), "=f"(acc[4 * r + 3]) : "r"(zk + (uint32_t)r * 16u));
	const uint32_t S8 = (uint32_t)(STAGE_BYTES >> 3), D8 = (uint32_t)(STAGE_BYTES >> 7);
	uint32_t bar = __shfl_sync(0xffffffffu, opq3_u32(smem_u32(full) + (uint32_t)st * 8u), 0), par = __shfl_sync(0xffffffffu, opq3_u32(fph), 0);
	uint32_t cp = __shfl_sync(0xffffffffu, opq3_u32(((tnch >> 24) << 16) + ((uint32_t)nst << 6) + ((sk >> 7) & 3u) * 5u + 23u), 0), ccn = 62u;
	const uint32_t dku = __shfl_sync(0xffffffffu, opq3_u32(dk), 0);
	const uint32_t skm = sk & ~0x180u;
	for (;;) {
		uint32_t cc;
		asm volatile("mul.lo.u32 %0, %1, 0x02000200;" : "=r"(cc) : "r"(ccn));
		for (;;) {
			mbar_wait_lu(bar, par);
			if constexpr (TKV) wg_stage_kl_t1<N, 4>(acc, bar * S8, ck, sk, skm, dku, cp, cc); else wg_stage_kl<N, 4>(acc, bar * S8, ck, sk, skm, dku, cp, cc);
			if (lane == 0) mbar_arrive_a(bar + (uint32_t)(NSTAGES * 8));
			asm volatile("{\n .reg .pred p;\n .reg .u32 t;\n and.b32 t, %0, 16;\n setp.ne.u32 p, t, 0;\n add.u32 %0, %0, 8;\n @p add.u32 %0, %0, -24;\n @p xor.b32 %1, %1, 1;\n}\n" : "+r"(bar), "+r"(par));
			cp -= 64u;
			if ((cp & 0xFFC0u) == 0u) break;
		}
		if (cp < 0x10000u) break;
		mbar_wait_lu(bar, par);
		ccn = __shfl_sync(0xffffffffu, (uint32_t)info[(bar >> 3) & 3u].nch >> 26, 0);
		asm volatile("add.u32 %0, %0, 0xFFFF0040;" : "+r"(cp));
	}
	st = (int)((bar >> 3) & 3u);
	fph = par;
}

struct TrNoop { DEVI void operator()() const {} };

DEVI bool mbar_test_wait(uint32_t bar, uint32_t parity) {
	uint32_t ok;
	asm volatile(
		"{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
		: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
	return ok != 0;
}

DEVI uint4 lds128(uint32_t a) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
	return v;
}

DEVI uint2 lds64(uint32_t a) {
	uint2 v;
	asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
	return v;
}

template <int NT_T, int NACC, int GW, int PITCH, bool PFB, bool CO, bool KPM = false, bool KS2 = false>
DEVI void mma_stage_p(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t a0b, uint32_t m16) {
	static_assert(!KS2 || (KPM && GW == 4), "kqs: kp2 scales with the lane-blocked codes, 4 k64 groups per stage");
	uint4 q[GW];
	uint2 sv[GW];
	uint32_t sw[GW];
	const uint32_t ln = threadIdx.x & 31u, tq = ln & 3u;
	uint2 svk = make_uint2(0u, 0u);
	if (KS2) svk = lds64(sa_);
#pragma unroll
	for (int j = 0; j < GW; ++j) {
		q[j] = lds128(ca + j * UNIT);
		if (!KS2) {
			if (KPM || (CO && j > 0)) sw[j] = co_lds16(sa_ + j * UNIT + tq * 2u); else sv[j] = lds64(sa_ + j * UNIT);
		}
	}
	uint32_t b[2][NT_T][8];
	if (PFB) {
#pragma unroll
		for (int nt = 0; nt < NT_T; ++nt) {
			ldsm_x4(a0b + nt * 8 * PITCH, b[0][nt][0], b[0][nt][1], b[0][nt][2], b[0][nt][3]);
			ldsm_x4(a0b + nt * 8 * PITCH + 64, b[0][nt][4], b[0][nt][5], b[0][nt][6], b[0][nt][7]);
		}
	}
#pragma unroll
	for (int j = 0; j < GW; ++j) {
		const int jl = PFB ? (j + 1) : j;
		if (jl < GW) {
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) {
				ldsm_x4(a0b + jl * 128 + nt * 8 * PITCH, b[jl & 1][nt][0], b[jl & 1][nt][1], b[jl & 1][nt][2], b[jl & 1][nt][3]);
				ldsm_x4(a0b + jl * 128 + nt * 8 * PITCH + 64, b[jl & 1][nt][4], b[jl & 1][nt][5], b[jl & 1][nt][6], b[jl & 1][nt][7]);
			}
		}
		uint32_t SA0, SB0, SA1, SB1;
		if (KS2) {
			SA0 = __byte_perm(j < 2 ? svk.x : svk.y, 0, (j & 1) ? 0x4342u : 0x4140u) * m16 + 0x70007000u;
			SB0 = SA0; SA1 = SA0; SB1 = SA0;
		} else if (KPM) {
			SA0 = __byte_perm(sw[j], 0, 0x4140u) * m16 + 0x70007000u;
			SB0 = SA0; SA1 = SA0; SB1 = SA0;
		} else if (CO && j > 0) {
			const uint32_t e = __byte_perm(sw[j], 0, 0x4140u) * m16 + 0x70007000u;
			uint4 s4;
			s4.x = __shfl_sync(0xffffffffu, e, 0, 4); s4.y = __shfl_sync(0xffffffffu, e, 1, 4);
			s4.z = __shfl_sync(0xffffffffu, e, 2, 4); s4.w = __shfl_sync(0xffffffffu, e, 3, 4);
			SA0 = s4.x; SB0 = s4.y; SA1 = s4.z; SB1 = s4.w;
		} else {
			SA0 = __byte_perm(sv[j].x, 0, 0x4140) * m16 + 0x70007000u;
			SB0 = __byte_perm(sv[j].x, 0, 0x4342) * m16 + 0x70007000u;
			SA1 = __byte_perm(sv[j].y, 0, 0x4140) * m16 + 0x70007000u;
			SB1 = __byte_perm(sv[j].y, 0, 0x4342) * m16 + 0x70007000u;
		}
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const uint32_t w = (&q[j].x)[i];
			const uint32_t sa = i < 2 ? SA0 : SA1;
			const uint32_t sbb = i < 2 ? SB0 : SB1;
			const uint32_t r0 = w & 0x81C081C0u;
			const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
			const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
			const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
			uint32_t a0, a1, a2, a3;
			if (KPM || KS2) {
				a0 = bmul_lo(r0, sa); a1 = bmul_hi(r1, sbb); a2 = bmul_lo(r2, sa); a3 = bmul_hi(r3, sbb);
			} else if (i & 1) {
				a0 = bmul_hi(r0, sa); a1 = bmul_hi(r1, sbb); a2 = bmul_hi(r2, sa); a3 = bmul_hi(r3, sbb);
			} else {
				a0 = bmul_lo(r0, sa); a1 = bmul_lo(r1, sbb); a2 = bmul_lo(r2, sa); a3 = bmul_lo(r3, sbb);
			}
			float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) mma_bf16(ac + nt * 4, a0, a1, a2, a3, b[j & 1][nt][2 * i], b[j & 1][nt][2 * i + 1]);
		}
	}
}

DEVI uint32_t kp_scale(uint2 sv, int j, uint32_t m16) {
	return __byte_perm(j < 2 ? sv.x : sv.y, 0, (j & 1) ? 0x4342u : 0x4140u) * m16 + 0x70007000u;
}

template <int NT_T, int NACC, int GW, int PITCH>
DEVI void mma_stage_k2(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t a0b, uint32_t m16) {
	static_assert(GW == 4, "kp2: 4 k64 groups per warp stage");
	uint4 q[GW];
#pragma unroll
	for (int j = 0; j < GW; ++j) q[j] = lds128(ca + j * UNIT);
	const uint2 sv = lds64(sa_);
	uint4 b[2][NT_T][2];
#pragma unroll
	for (int nt = 0; nt < NT_T; ++nt) {
		b[0][nt][0] = lds128(a0b + nt * 8 * PITCH);
		b[0][nt][1] = lds128(a0b + nt * 8 * PITCH + 16);
	}
#pragma unroll
	for (int j = 0; j < GW; ++j) {
		if (j + 1 < GW) {
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) {
				b[(j + 1) & 1][nt][0] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH);
				b[(j + 1) & 1][nt][1] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH + 16);
			}
		}
		const uint32_t s = kp_scale(sv, j, m16);
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const uint32_t w = (&q[j].x)[i];
			const uint32_t r0 = w & 0x81C081C0u;
			const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
			const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
			const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
			const uint32_t a0 = bmul_lo(r0, s), a1 = bmul_hi(r1, s), a2 = bmul_lo(r2, s), a3 = bmul_hi(r3, s);
			float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) {
				const uint4 bb = b[j & 1][nt][i >> 1];
				mma_bf16(ac + nt * 4, a0, a1, a2, a3, (i & 1) ? bb.z : bb.x, (i & 1) ? bb.w : bb.y);
			}
		}
	}
}

DEVI uint32_t sc_lds32(uint32_t a) {
	uint32_t v;
	asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
	return v;
}

DEVI uint32_t sc_pair(uint32_t w, uint32_t r, uint32_t cc) { return (__funnelshift_r(w, w, r) & 0x01F001F0u) | cc; }

template <int NT_T, int NACC, int PITCH>
DEVI void mma_stage_c_n(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t sxr, uint32_t a0b, uint32_t cc) {
	uint4 q[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) q[j] = lds128(ca + j * 2048);
	const uint32_t so_ = sc_lds32(sa_), sh_ = sc_lds32(sa2);
	const uint32_t S[4] = {(so_ & 0x01F001F0u) | cc, sc_pair(so_, 5u, cc), sc_pair(so_, 10u, cc), sc_pair(sh_, sxr, cc)};
	uint4 b[2][NT_T][2];
#pragma unroll
	for (int nt = 0; nt < NT_T; ++nt) {
		b[0][nt][0] = lds128(a0b + nt * 8 * PITCH);
		b[0][nt][1] = lds128(a0b + nt * 8 * PITCH + 16);
	}
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		if (j + 1 < 4) {
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) {
				b[(j + 1) & 1][nt][0] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH);
				b[(j + 1) & 1][nt][1] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH + 16);
			}
		}
		const uint32_t s = S[j];
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const uint32_t w = (&q[j].x)[i];
			const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
			const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
			const uint32_t r0 = w & 0x81C081C0u;
			const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
			const uint32_t a3 = bmul_hi(r3, s);
			const uint32_t a2 = bmul_lo(r2, s);
			const uint32_t a1 = bmul_hi(r1, s);
			const uint32_t a0 = bmul_lo(r0, s);
			float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) {
				const uint4 bb = b[j & 1][nt][i >> 1];
				mma_bf16(ac + nt * 4, a0, a1, a2, a3, (i & 1) ? bb.z : bb.x, (i & 1) ? bb.w : bb.y);
			}
		}
	}
}

template <int NT_T, int NACC, int PITCH>
DEVI void mma_stage_c_a(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t sxr, uint32_t a0b, uint32_t cc) {
	uint4 q[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) q[j] = lds128(ca + j * 2048);
	const uint32_t so_ = sc_lds32(sa_), sh_ = sc_lds32(sa2);
	const uint32_t S[4] = {(so_ & 0x01F001F0u) | cc, sc_pair(so_, 5u, cc), sc_pair(so_, 10u, cc), sc_pair(sh_, sxr, cc)};
	uint4 b[2][NT_T][2];
#pragma unroll
	for (int nt = 0; nt < NT_T; ++nt) {
		b[0][nt][0] = lds128(a0b + nt * 8 * PITCH);
		b[0][nt][1] = lds128(a0b + nt * 8 * PITCH + 16);
	}
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		if (j + 1 < 4) {
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) {
				b[(j + 1) & 1][nt][0] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH);
				b[(j + 1) & 1][nt][1] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH + 16);
			}
		}
		const uint32_t s = S[j];
#pragma unroll
		for (int i_ = 0; i_ < 4; ++i_) {
			const int i = (0x2013 >> (4 * i_)) & 3;
			const uint32_t w = (&q[j].x)[i];
			const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
			const uint32_t r0 = w & 0x81C081C0u;
			const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
			const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
			const uint32_t a0 = bmul_lo(r0, s), a1 = bmul_hi(r1, s), a2 = bmul_lo(r2, s), a3 = bmul_hi(r3, s);
			float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) {
				const uint4 bb = b[j & 1][nt][i >> 1];
				mma_bf16(ac + nt * 4, a0, a1, a2, a3, (i & 1) ? bb.z : bb.x, (i & 1) ? bb.w : bb.y);
			}
		}
	}
}

template <int NT_T, int NACC, int PITCH>
DEVI void mma_stage_c_b(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t sxr, uint32_t a0b, uint32_t cc) {
	uint4 q[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) q[j] = lds128(ca + j * 2048);
	const uint32_t so_ = sc_lds32(sa_), sh_ = sc_lds32(sa2);
	const uint32_t S[4] = {(so_ & 0x01F001F0u) | cc, sc_pair(so_, 5u, cc), sc_pair(so_, 10u, cc), sc_pair(sh_, sxr, cc)};
	uint4 b[2][NT_T][2];
#pragma unroll
	for (int nt = 0; nt < NT_T; ++nt) {
		b[0][nt][0] = lds128(a0b + nt * 8 * PITCH);
		b[0][nt][1] = lds128(a0b + nt * 8 * PITCH + 16);
	}
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		if (j + 1 < 4) {
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) {
				b[(j + 1) & 1][nt][0] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH);
				b[(j + 1) & 1][nt][1] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH + 16);
			}
		}
		const uint32_t s = S[j];
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const uint32_t w = (&q[j].x)[i];
			const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
			const uint32_t r0 = w & 0x81C081C0u;
			const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
			const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
			const uint32_t a0 = bmul_lo(r0, s), a1 = bmul_hi(r1, s), a2 = bmul_lo(r2, s), a3 = bmul_hi(r3, s);
			float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) {
				const uint4 bb = b[j & 1][nt][i >> 1];
				mma_bf16(ac + nt * 4, a0, a1, a2, a3, (i & 1) ? bb.z : bb.x, (i & 1) ? bb.w : bb.y);
			}
		}
	}
}

template <int NT_T, int NACC, int PITCH>
DEVI void mma_stage_c(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t sxr, uint32_t a0b, uint32_t cc) {
	if constexpr (NT_T == 2) mma_stage_c_n<NT_T, NACC, PITCH>(acc, ca, sa_, sa2, sxr, a0b, cc);
	else if constexpr (PITCH == 2064) mma_stage_c_b<NT_T, NACC, PITCH>(acc, ca, sa_, sa2, sxr, a0b, cc);
	else mma_stage_c_a<NT_T, NACC, PITCH>(acc, ca, sa_, sa2, sxr, a0b, cc);
}

template <int NT_T, int NACC, int PITCH>
DEVI void mma_stage_c_z1(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t sxr, uint32_t a0b, uint32_t cc) {
	uint4 q[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) q[j] = lds128(ca + j * 2048);
	const uint32_t so_ = sc_lds32(sa_), sh_ = sc_lds32(sa2);
	const uint32_t S[4] = {(so_ & 0x01F001F0u) | cc, sc_pair(so_, 5u, cc), sc_pair(so_, 10u, cc), sc_pair(sh_, sxr, cc)};
	uint4 b[2][NT_T][2];
#pragma unroll
	for (int nt = 0; nt < NT_T; ++nt) {
		b[0][nt][0] = lds128(a0b + nt * 8 * PITCH);
		b[0][nt][1] = lds128(a0b + nt * 8 * PITCH + 16);
	}
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		if (j + 1 < 4) {
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) {
				b[(j + 1) & 1][nt][0] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH);
				b[(j + 1) & 1][nt][1] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH + 16);
			}
		}
		const uint32_t s = S[j];
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const uint32_t w = (&q[j].x)[i];
			const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
			const uint32_t r0 = w & 0x81C081C0u;
			const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
			const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
			const uint32_t a0 = bmul_lo(r0, s), a1 = bmul_hi(r1, s), a2 = bmul_lo(r2, s), a3 = bmul_hi(r3, s);
			float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
			for (int nt = 0; nt < NT_T; ++nt) {
				const uint4 bb = b[j & 1][nt][i >> 1];
				mma_bf16(ac + nt * 4, a0, a1, a2, a3, (i & 1) ? bb.z : bb.x, (i & 1) ? bb.w : bb.y);
			}
		}
	}
}

template <int NT_T, int PITCH>
DEVI void mma_stage_wc(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t sxr, uint32_t a0b, uint32_t cc) {
	const uint32_t so_ = sc_lds32(sa_), sh_ = sc_lds32(sa2);
	const uint32_t S[4] = {(so_ & 0x01F001F0u) | cc, sc_pair(so_, 5u, cc), sc_pair(so_, 10u, cc), sc_pair(sh_, sxr, cc)};
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const uint4 q = lds128(ca + j * 2048);
		const uint32_t s = S[j];
		uint32_t a[4][4];
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const uint32_t w = (&q.x)[i];
			const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
			const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
			const uint32_t r0 = w & 0x81C081C0u;
			const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
			a[i][0] = bmul_lo(r0, s); a[i][1] = bmul_hi(r1, s); a[i][2] = bmul_lo(r2, s); a[i][3] = bmul_hi(r3, s);
		}
#pragma unroll
		for (int nt = 0; nt < NT_T; ++nt) {
			const uint4 b0 = lds128(a0b + j * 128 + nt * 8 * PITCH);
			const uint4 b1 = lds128(a0b + j * 128 + nt * 8 * PITCH + 16);
			mma_bf16(acc + nt * 4, a[0][0], a[0][1], a[0][2], a[0][3], b0.x, b0.y);
			mma_bf16(acc + nt * 4, a[1][0], a[1][1], a[1][2], a[1][3], b0.z, b0.w);
			mma_bf16(acc + nt * 4, a[2][0], a[2][1], a[2][2], a[2][3], b1.x, b1.y);
			mma_bf16(acc + nt * 4, a[3][0], a[3][1], a[3][2], a[3][3], b1.z, b1.w);
		}
	}
}

template <int NT_T, int PITCH>
DEVI void mma_stage_wc_z1(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t sxr, uint32_t a0b, uint32_t cc) {
	const uint32_t so_ = sc_lds32(sa_), sh_ = sc_lds32(sa2);
	const uint32_t S[4] = {(so_ & 0x01F001F0u) | cc, sc_pair(so_, 5u, cc), sc_pair(so_, 10u, cc), sc_pair(sh_, sxr, cc)};
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const uint4 q = lds128(ca + j * 2048);
		const uint32_t s = S[j];
		uint32_t a[4][4];
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const uint32_t w = (&q.x)[i];
			const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
			const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
			const uint32_t r0 = w & 0x81C081C0u;
			const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
			a[i][0] = bmul_lo(r0, s); a[i][1] = bmul_hi(r1, s); a[i][2] = bmul_lo(r2, s); a[i][3] = bmul_hi(r3, s);
		}
#pragma unroll
		for (int nt = 0; nt < NT_T; ++nt) {
			const uint4 b0 = lds128(a0b + j * 128 + nt * 8 * PITCH);
			const uint4 b1 = lds128(a0b + j * 128 + nt * 8 * PITCH + 16);
			mma_bf16(acc + nt * 4, a[0][0], a[0][1], a[0][2], a[0][3], b0.x, b0.y);
			mma_bf16(acc + nt * 4, a[1][0], a[1][1], a[1][2], a[1][3], b0.z, b0.w);
			mma_bf16(acc + nt * 4, a[2][0], a[2][1], a[2][2], a[2][3], b1.x, b1.y);
			mma_bf16(acc + nt * 4, a[3][0], a[3][1], a[3][2], a[3][3], b1.z, b1.w);
		}
	}
}

template <int ZV, int NT_T, int PITCH>
DEVI void mma_stage_wc_v(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t sxr, uint32_t a0b, uint32_t cc) {
	if constexpr (ZV) mma_stage_wc_z1<NT_T, PITCH>(acc, ca, sa_, sa2, sxr, a0b, cc); else mma_stage_wc<NT_T, PITCH>(acc, ca, sa_, sa2, sxr, a0b, cc);
}

template <int NT_T, int NACC, int PITCH, int NSTAGES, int ZV = 0>
DEVI void tile_run_c8(float (&acc)[32], const uint8_t* stages, uint64_t* full, uint64_t* empty, int& st, uint32_t& fph, int nst, int nmain,
	uint32_t coff, uint32_t scoff, uint32_t scoff2, uint32_t aoff, uint32_t sxr, int lane
	, const int* soff = nullptr, const TileInfo* scc = nullptr) {
	static_assert(NSTAGES == 4, "x32: q bits 3-4 ring slot, bit 5 phase");
	const uint32_t f0 = __shfl_sync(0xffffffffu, opq3_u32(smem_u32(full)), 0);
	const uint32_t sb0 = smem_u32(stages), D = smem_u32(soff) - smem_u32(full);
	coff = opq_u32(coff + sb0); scoff = opq_u32(scoff + sb0); scoff2 = opq_u32(scoff2 + sb0); aoff = opq_u32(aoff + sb0);
	uint32_t q = __shfl_sync(0xffffffffu, opq3_u32((uint32_t)st * 8u + (fph << 5)), 0);
	uint32_t rest = __shfl_sync(0xffffffffu, opq3_u32((uint32_t)(nst - nmain)), 0), ccn = 62u;
	uint32_t qe = q + (uint32_t)nmain * 8u;
	for (;;) {
		uint32_t cc;
		asm volatile("mul.lo.u32 %0, %1, 0x02000200;" : "=r"(cc) : "r"(ccn));
		for (;;) {
			const uint32_t a = (q & 24u) | f0;
			mbar_wait_q(a, q);
			const uint32_t so = lds32_a(a + D);
			if constexpr (ZV) mma_stage_c_z1<NT_T, NACC, PITCH>(acc, so + coff, so + scoff, so + scoff2, sxr, so + aoff, cc); else mma_stage_c<NT_T, NACC, PITCH>(acc, so + coff, so + scoff, so + scoff2, sxr, so + aoff, cc);
			if (lane == 0) mbar_arrive_a(a + (uint32_t)(NSTAGES * 8));
			q += 8u;
			if (q == qe) break;
		}
		if (rest == 0u) break;
		const uint32_t a = (qe & 24u) | f0;
		mbar_wait_q(a, qe);
		ccn = __shfl_sync(0xffffffffu, (uint32_t)scc[(qe >> 3) & 3u].nch >> 26, 0);
		--rest;
		q = qe;
		qe += 8u;
	}
	st = (int)((qe >> 3) & 3u);
	fph = (qe >> 5) & 1u;
}

template <int NT_T, int NACC, int GW, int PITCH, int NSTAGES, int STAGE_BYTES, int RINGB = 0, class AF = TrNoop,
bool KP = false>
	DEVI void tile_run_r_kp2(float (&acc)[32], const uint8_t* stages, uint64_t* full, uint64_t* empty, int& st, uint32_t& fph, int nst,
		uint32_t coff, uint32_t scoff, uint32_t aoff, uint32_t m16, int lane
		, const int* ringoff = nullptr, AF af = AF()) {
	const uint32_t sb0 = smem_u32(stages);
	for (int c = 0;;) {
		const uint32_t so = (uint32_t)(RINGB > 0 ? ringoff[st] : st * STAGE_BYTES);
		const uint8_t* stg = stages + so;
		(void)stg;
		if constexpr (KP) mma_stage_k2<NT_T, NACC, GW, PITCH>(acc, sb0 + so + coff, sb0 + so + scoff, sb0 + so + aoff, m16);
		else mma_stage_p<NT_T, NACC, GW, PITCH, true, (true)>(acc, sb0 + so + coff, sb0 + so + scoff, sb0 + so + aoff, m16);
		__syncwarp();
		if (lane == 0) mbar_arrive(&empty[st]);
		if (c == 0) af();
		if (++st == NSTAGES) { st = 0; fph ^= 1; }
		if (++c == nst) break;
		mbar_wait_loop(smem_u32(&full[st]), fph);
	}
}

template <int NT_T, int NACC, int GW, int PITCH, int NSTAGES, int STAGE_BYTES, int RINGB = 0, class AF = TrNoop, bool KPM = false,
bool KS2 = false>
	DEVI void tile_run_r(float (&acc)[32], const uint8_t* stages, uint64_t* full, uint64_t* empty, int& st, uint32_t& fph, int nst,
		uint32_t coff, uint32_t scoff, uint32_t aoff, uint32_t m16, int lane
		, const int* ringoff = nullptr, AF af = AF()) {
	const uint32_t sb0 = smem_u32(stages);
	for (int c = 0;;) {
		const uint32_t so = (uint32_t)(RINGB > 0 ? ringoff[st] : st * STAGE_BYTES);
		const uint8_t* stg = stages + so;
		(void)stg; mma_stage_p<NT_T, NACC, GW, PITCH, true, (true), KPM, KS2>(acc, sb0 + so + coff, sb0 + so + scoff, sb0 + so + aoff, m16);
		__syncwarp();
		if (lane == 0) mbar_arrive(&empty[st]);
		if (c == 0) af();
		if (++st == NSTAGES) { st = 0; fph ^= 1; }
		if (++c == nst) break;
		mbar_wait_loop(smem_u32(&full[st]), fph);
	}
}

constexpr bool PD_R = false, PD_A = true, PD_U = true, PD_O = false;

DEVI uint32_t pd_elect() {
	uint32_t r;
	asm volatile("{\n .reg .pred P;\n elect.sync _|P, 0xffffffff;\n selp.u32 %0, 1, 0, P;\n}\n" : "=r"(r));
	return r;
}

// Routed experts: streams each expert's packed weights through shared-memory stages into tensor-core GEMMs over its sorted tokens.
template <int R, int NT, int STAGE_BYTES, int NSTAGES, int RINGB = 0, int TKS = 0, int ZI = 0>
__global__ void __launch_bounds__(R == 128 ? PQ_NT : NTHREADS, 1) main_kernel(const MainParams p) {
	constexpr int NB = R / 64;
	constexpr int P = 4 / NB;
	constexpr int NSUB = R / 16;
	constexpr int NTL = NT / 8;
	static_assert(NTL <= 8, "accumulators sized for 64 tokens per tile");
	constexpr int NTX = (RINGB > 0 && NTL > 2) ? 2 : NTL;
	static_assert(RINGB == 0 || (R == 128 && NTL <= 4 && NSTAGES == 4), "byte ring: 128-row kernel, <= 32 tokens, 4 slots");
	extern __shared__ __align__(1024) uint8_t smem_raw[];
	uint8_t* smem = P == 1 ? smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u) : smem_raw;
	uint64_t* full = reinterpret_cast<uint64_t*>(smem);
	uint64_t* empty = full + NSTAGES;
	uint64_t* sigbar = empty + NSTAGES;
	uint64_t* sigfree = sigbar + RING;
	uint64_t* scrfree = sigfree + RING;
	uint64_t* pbar = scrfree + NSUB;
	uint64_t* gbar = pbar + NSUB;
	TileInfo* info = reinterpret_cast<TileInfo*>(gbar + 1);
	int* sig_e = reinterpret_cast<int*>(info + NSTAGES);
	int* sub_cnt = sig_e + RING;
	int* tile_cnt = sub_cnt + NSUB;
	int* soff = RINGB > 0 ? reinterpret_cast<int*>(smem + 544) : tile_cnt + 1;
	static_assert(sizeof(uint64_t) * (2 * NSTAGES + 2 * RING + 2 * NSUB + 1) + sizeof(TileInfo) * NSTAGES + 4 * (RING + NSUB + 1 + (RINGB > 0 ? NSTAGES : 0)) <= 640, "header front overflow");
	Sched* S = reinterpret_cast<Sched*>(smem + 640);
	static_assert(640 + sizeof(Sched) <= HDR_BYTES, "header overflow");
	static_assert(RINGB == 0 || sizeof(uint64_t) * (2 * NSTAGES + 2 * RING + 2 * NSUB + 1) + sizeof(TileInfo) * NSTAGES + 4 * (RING + NSUB + 1) <= 544 && 544 + 8 * NSTAGES <= 640, "x32: soff at stride 8");
	uint64_t* scrfree_h = reinterpret_cast<uint64_t*>(smem + ((640 + sizeof(Sched) + 7) & ~(size_t)7));
	uint64_t* pbar_h = scrfree_h + 4;
	int* par_s = reinterpret_cast<int*>(pbar_h + 4);
	static_assert(((640 + sizeof(Sched) + 7) & ~(size_t)7) + 72 <= HDR_BYTES, "header overflow (half-tile barriers)");
	uint8_t* stages = smem + HDR_BYTES;
	float* scratch = reinterpret_cast<float*>(stages + (RINGB > 0 ? RINGB : NSTAGES * STAGE_BYTES));
	float* scratch_h = scratch + NSUB * (P > 1 ? P - 1 : 1) * NTX * 128;
	const int pw_ = (int)(threadIdx.x >> 5);
	const int lw_ = R == 128 ? (int)opq_u32((uint32_t)((pw_ < 12 ? (0x5a928398a418820ull >> (5 * pw_)) : (0x2307b9acull >> (5 * (pw_ - 12)))) & 31ull)) : 0;
	const int tid = R == 128 ? (lw_ * 32 + (int)(threadIdx.x & 31u)) : (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
	unsigned arr_old = 0u;
	if (tid == 0) arr_old = atomicInc(reinterpret_cast<unsigned*>(p.counters + C_ARR), 2u * gridDim.x - 1u);
	const int ls_early = p.ls_ptr ? p.ls_ptr[0] : p.ls_val;
	if (R == 256 && tid == 0) {
		for (int s = 0; s < NSTAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], CW); }
		for (int s = 0; s < RING; ++s) { mbar_init(&sigbar[s], 1); mbar_init(&sigfree[s], 1); }
		for (int s = 0; s < NSUB; ++s) { mbar_init(&scrfree[s], 1); mbar_init(&pbar[s], P > 1 ? (P - 1) * 32 : 1); sub_cnt[s] = 0; }
		mbar_init(gbar, 1);
		if constexpr (R == 128) for (int s = 0; s < 4; ++s) { mbar_init(&scrfree_h[s], 1); mbar_init(&pbar_h[s], 3 * 32); }
		tile_cnt[0] = 0;
		if constexpr (P == 1) for (int z = 0; z < 8; ++z) reinterpret_cast<uint4*>(stages + SC8_STAGE)[z] = make_uint4(0u, 0u, 0u, 0u);
		fence_mbar_init();
	}
	if (!ZI && p.ids_flag) {
		if (tid == 0) { while (ld_acquire(p.ids_flag) == 0) { __nanosleep(32); } }
		__syncthreads();
	} else if (!ZI && p.pdl_x == 2 && !(P == 1 && TKS)) {
		griddep_wait();
	}
	int idr[4];
#pragma unroll
	for (int k = 0; k < 4; ++k) {
		const int i = tid + k * (int)blockDim.x;
		idr[k] = (k == 0 || P == 1) && i < p.M * 8 && !(P == 1 && TKS) ? __ldcg(p.ids + i) : 0;
	}
	if (P == 1 && tid == 0 && !TKS) {
		const uint32_t total = (uint32_t)p.M * HID * 2;
		const uint32_t slice = ((total + gridDim.x - 1) / gridDim.x + 15u) & ~15u;
		const uint32_t beg = blockIdx.x * slice;
		if (beg < total) {
			const uint32_t len = min(slice, total - beg);
			asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const uint8_t*>(p.x) + beg), "r"(len) : "memory");
		}
	}
	if (R != 256 && tid == 0) {
		for (int s = 0; s < NSTAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], CW); }
		for (int s = 0; s < RING; ++s) { mbar_init(&sigbar[s], 1); mbar_init(&sigfree[s], 1); }
		for (int s = 0; s < NSUB; ++s) { mbar_init(&scrfree[s], 1); mbar_init(&pbar[s], P > 1 ? (P - 1) * 32 : 1); sub_cnt[s] = 0; }
		mbar_init(gbar, 1);
		if constexpr (R == 128) for (int s = 0; s < 4; ++s) { mbar_init(&scrfree_h[s], 1); mbar_init(&pbar_h[s], 3 * 32); }
		tile_cnt[0] = 0;
		if constexpr (P == 1) for (int z = 0; z < 8; ++z) reinterpret_cast<uint4*>(stages + SC8_STAGE)[z] = make_uint4(0u, 0u, 0u, 0u);
		fence_mbar_init();
	}
	{
		int* ecnt = reinterpret_cast<int*>(stages);
		int* ord = ecnt + 32;
		const int ls = ls_early;
		uint32_t* lbm = reinterpret_cast<uint32_t*>(stages + NSTAGES * STAGE_BYTES);
		int* lpw = reinterpret_cast<int*>(lbm + 32 * 64);
		if (tid < 32) {
			int ec_ = 0;
			if constexpr (P == 1 && TKS) {
				int nl_;
				do {
					asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(ec_) : "l"(p.counters + C_TK + tid) : "memory");
					asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(nl_) : "l"(p.counters + 129) : "memory");
				} while (__reduce_add_sync(0xffffffffu, ec_) + nl_ < p.M * 8);
			}
			ecnt[tid] = ec_;
		}
		if (P > 1 && tid < 64) S->bm[tid] = 0u;
		if (P == 1 && p.bitmaps && !TKS) for (int i = tid; i < 32 * 64; i += blockDim.x) lbm[i] = 0u;
		__syncthreads();
		auto route1 = [&](int i, int id) {
			const int v = (id - ls) & 255;
			if (v < NLOC) {
				atomicAdd(&ecnt[v], 1);
				if (P > 1) atomicOr(&S->bm[2 * v + (ZI ? 0 : (i >> 3) >> 5)], 1u << ((i >> 3) & 31));
				else if (p.bitmaps) atomicOr(&lbm[v * 64 + ((i >> 3) >> 5)], 1u << ((i >> 3) & 31));
			}
		};
		if constexpr (P == 1) {
#pragma unroll
			for (int k = 0; k < 4; ++k) {
				const int i = tid + k * (int)blockDim.x;
				if (i < p.M * 8 && !TKS) route1(i, idr[k]);
			}
			for (int i = tid + 4 * (int)blockDim.x; i < (TKS ? 0 : p.M * 8); i += blockDim.x) route1(i, __ldcg(p.ids + i));
		} else {
			for (int i = tid; i < p.M * 8; i += blockDim.x) route1(i, i == tid ? idr[0] : __ldcg(p.ids + i));
		}
		__syncthreads();
		if (P == 1 && p.bitmaps && warp == 1 && !TKS) {
			const int W = (p.M + 31) >> 5;
			int a = 0;
			for (int w = 0; w < W; ++w) { lpw[lane * 65 + w] = a; a += __popc(lbm[lane * 64 + w]); }
			lpw[lane * 65 + W] = a;
		}
		if (warp == 0) {
			const int c = ecnt[lane];
			const int v = (c + 7) & ~7;
			int a = v;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) {
				const int u = __shfl_up_sync(0xffffffffu, a, d);
				if (lane >= d) a += u;
			}
			const int offe = a - v;
			if constexpr (R == 128) {
				const unsigned mh_ = __ballot_sync(0xffffffffu, c > 8);
				const unsigned ml_ = __ballot_sync(0xffffffffu, c > 0 && c <= 8);
				const int nh_ = __popc(mh_), nl_ = __popc(ml_);
				const unsigned below_ = (1u << lane) - 1u;
				const int rk_ = c > 8 ? __popc(mh_ & below_) : c > 0 ? nh_ + __popc(ml_ & below_) : nh_ + nl_ + lane - __popc((mh_ | ml_) & below_);
				S->e[rk_] = lane; S->cnt[rk_] = c; S->off[rk_] = offe;
				S->g1target[lane] = c > 0 ? 2 * HID / R : 0;
				S->offe[lane] = offe;
				if (lane == 31) {
					S->n1 = (nh_ + nl_) * (2 * HID / R); S->ntotal = (nh_ + nl_) * (2 * HID / R + HID / R); S->nexp = nh_ + nl_; S->nt = NT; S->ppad = a;
					S->pad1 = nl_ * (HID / R);
				}
			} else {
				int rank = 0;
				for (int o = 0; o < NLOC; ++o) {
					const int co = ecnt[o];
					rank += (co > c) || (co == c && o < lane);
				}
				if (P == 1 && MOE_ZIP) {
					const int ne_ = __popc(__ballot_sync(0xffffffffu, c > 0));
					const int ip = rank >= ne_ ? rank : (rank < (ne_ + 1) / 2 ? 2 * rank : 2 * (ne_ - 1 - rank) + 1);
					ord[ip] = lane;
				} else {
					ord[rank] = lane;
				}
				__syncwarp();
				const int ek = ord[lane];
				const int ck = ecnt[ek];
				const int offk = __shfl_sync(0xffffffffu, offe, ek);
				const int ntg = (ck + NT - 1) / NT;
				const int RT1 = 2 * HID / R, RT2 = HID / R;
				const int v1 = ntg * RT1, v2 = ntg * RT2;
				int s1 = v1, s2 = v2;
#pragma unroll
				for (int d = 1; d < 32; d <<= 1) {
					const int x1 = __shfl_up_sync(0xffffffffu, s1, d);
					const int x2 = __shfl_up_sync(0xffffffffu, s2, d);
					if (lane >= d) { s1 += x1; s2 += x2; }
				}
				const int nexp = __popc(__ballot_sync(0xffffffffu, c > 0));
				S->e[lane] = ek; S->cnt[lane] = ck; S->off[lane] = offk; S->ntg[lane] = ntg;
				int hav = 0;
				if constexpr (R == 128) hav = __reduce_add_sync(0xffffffffu, lane >= __popc(__ballot_sync(0xffffffffu, ck > 8)) ? v2 : 0);
				S->t1[lane] = s1 - v1; S->t2[lane] = s2 - v2;
				S->g1target[lane] = ((c + NT - 1) / NT) * RT1;
				S->offe[lane] = offe;
				int n2u = 0, hn = 0, qn = 0;
				unsigned smask = 0u;
				if constexpr (P == 1) {
					const int n2all = __shfl_sync(0xffffffffu, s2, 31);
					qn = p.split ? min(n2all, p.splitq) : 0;
					hn = p.split ? min(n2all - qn, p.splith) : 0;
					n2u = n2all - qn - hn;
					smask = __reduce_or_sync(0xffffffffu, (s2 > n2u && v2 > 0) ? (1u << ek) : 0u);
				}
				if (lane == 31) {
					S->t1[32] = s1; S->t2[32] = s2;
					S->n1 = s1; S->ntotal = P == 1 ? s1 + n2u + 2 * hn + 4 * qn : s1 + s2; S->nexp = nexp; S->nt = NT; S->ppad = a;
					if constexpr (P == 1) { S->n2u = n2u; S->nh = hn; S->nq = qn; S->splitmask = smask; }
					if constexpr (R == 128) S->pad1 = hav;
				}
			}
		}
		if (tid == 0) *par_s = arr_old >= gridDim.x ? 1 : 0;
		__syncthreads();
	}
	griddep_launch();
	int* const cs = p.counters + C_SET * *par_s;
	if (tid == 0) { DBG(0, gtime()); DBG(DBG_PROD - 3, clock64()); }
	int dbg_n = 0;
	if (R == 128 ? ub_b(warp < CW) : warp < CW) {
		const int cw = warp;
		if constexpr (P == 1) {
			if (tid == 0) DBG(DBG_SIG + 400, gtime());
			if (!p.bitmaps) griddep_wait();
			if (tid == 0) DBG(DBG_SIG + 401, gtime());
			if (p.bitmaps && p.pdl_x) griddep_wait();
			const int ppad = S->ppad;
			const int q = tid;
			const int jb = q >> 3, ch = q & 7;
			for (int base = blockIdx.x; base < (TKS ? 0 : ppad); base += 8 * (int)gridDim.x) {
				int toks[8];
				uint4 vals[8];
				unsigned zmask = 0u;
				if (tid < 32) {
					const int u = lane & 7;
					const int pos = base + u * (int)gridDim.x;
					int tok = -1;
					bool zb = false;
					if (lane < 8 && pos < ppad) {
						if (p.bitmaps) {
							const uint32_t* bm = reinterpret_cast<const uint32_t*>(stages + NSTAGES * STAGE_BYTES);
							const int* pw = reinterpret_cast<const int*>(bm + 32 * 64);
							const int W = (p.M + 31) >> 5;
							int e = 0;
#pragma unroll
							for (int step = 16; step > 0; step >>= 1)
								if (e + step < NLOC && S->offe[e + step] <= pos) e += step;
							const int r = pos - S->offe[e];
							if (r < pw[e * 65 + W]) {
								int w = 0;
								while (pw[e * 65 + w + 1] <= r) ++w;
								tok = w * 32 + (int)__fns(bm[e * 64 + w], 0, r - pw[e * 65 + w] + 1);
								zb = p.split && ((S->splitmask >> e) & 1u);
							}
						} else {
							tok = p.sorted_tok[pos];
						}
					}
					const unsigned zbits = __ballot_sync(0xffffffffu, zb);
					if (lane < 8) S->gtok[lane] = tok;
					if (lane == 0) S->gz = zbits & 255u;
				}
				named_bar_sync(1, CW * 32);
#pragma unroll
				for (int u = 0; u < 8; ++u) toks[u] = S->gtok[u];
				zmask = S->gz;
#pragma unroll
				for (int u = 0; u < 8; ++u)
					if (toks[u] >= 0) vals[u] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)toks[u] * HID + q * 8));
#pragma unroll
				for (int u = 0; u < 8; ++u) {
					if (toks[u] >= 0) {
						const int pos = base + u * (int)gridDim.x;
						*reinterpret_cast<uint4*>(p.xs + sa_row(jb, pos, (size_t)p.pcap) + ((ch ^ (pos & 7)) << 3)) = vals[u];
						if ((zmask >> u) & 1u) {
							float4* yz = reinterpret_cast<float4*>(p.Y + (size_t)pos * HID + q * 8);
							yz[0] = make_float4(0.f, 0.f, 0.f, 0.f); yz[1] = make_float4(0.f, 0.f, 0.f, 0.f);
						}
					}
				}
				if (base + 8 * (int)gridDim.x < ppad) named_bar_sync(1, CW * 32);
			}
			if (tid == 0) DBG(DBG_SIG + 402, gtime());
			if (!TKS) __threadfence();
			if (tid == 0) DBG(DBG_SIG + 403, gtime());
			named_bar_sync(1, CW * 32);
			if (tid == 0) { DBG(DBG_SIG + 404, gtime()); mbar_arrive(gbar); atomicAdd(cs + C_GATHER, 1); }
		}
		if constexpr (R == 64) {
			if (p.pn) {
				const float4 pg0 = __ldg(reinterpret_cast<const float4*>(p.pn_g) + tid * 2);
				const float4 pg1 = __ldg(reinterpret_cast<const float4*>(p.pn_g) + tid * 2 + 1);
				griddep_wait();
				const int psel = __ldcg(p.ids_flag + 8);
				const float4* prow = reinterpret_cast<const float4*>(p.pn_acc + (size_t)(8 + psel) * HID);
				const float4 pv0 = __ldcg(prow + tid * 2), pv1 = __ldcg(prow + tid * 2 + 1);
				float pss = pv0.x * pv0.x + pv0.y * pv0.y + pv0.z * pv0.z + pv0.w * pv0.w +
					pv1.x * pv1.x + pv1.y * pv1.y + pv1.z * pv1.z + pv1.w * pv1.w;
#pragma unroll
				for (int o = 16; o > 0; o >>= 1) pss += __shfl_xor_sync(0xffffffffu, pss, o);
				if (lane == 0) scratch[cw] = pss;
				named_bar_sync(1, CW * 32);
				float ptot = 0.f;
#pragma unroll
				for (int w = 0; w < CW; ++w) ptot += scratch[w];
				const float pr = rsqrtf(ptot * (1.f / 4096.f) + 1e-5f);
				__nv_bfloat162 q0 = __floats2bfloat162_rn(pv0.x * pr * pg0.x, pv0.y * pr * pg0.y);
				__nv_bfloat162 q1 = __floats2bfloat162_rn(pv0.z * pr * pg0.z, pv0.w * pr * pg0.w);
				__nv_bfloat162 q2 = __floats2bfloat162_rn(pv1.x * pr * pg1.x, pv1.y * pr * pg1.y);
				__nv_bfloat162 q3 = __floats2bfloat162_rn(pv1.z * pr * pg1.z, pv1.w * pr * pg1.w);
				uint4 qv;
				qv.x = *reinterpret_cast<uint32_t*>(&q0); qv.y = *reinterpret_cast<uint32_t*>(&q1);
				qv.z = *reinterpret_cast<uint32_t*>(&q2); qv.w = *reinterpret_cast<uint32_t*>(&q3);
				*reinterpret_cast<uint4*>(p.pn_x + (size_t)blockIdx.x * HID + tid * 8) = qv;
				fence_proxy_async_global();
				named_bar_sync(1, CW * 32);
				if (tid == 0) mbar_arrive(gbar);
			}
		}
		const int wg = cw >> 2, wi = cw & 3;
		const int rb = wg % NB, kp = wg / NB;
		const int sg = rb * 4 + wi;
		const int g = lane >> 2, t = lane & 3;
		const int wgh = rb * 2 + kp, w8 = kp * 4 + wi;
		const uint32_t ccoff = (uint32_t)(rb * SC8_HC + kp * 8192 + wi * 512 + lane * 16);
		const uint32_t cscoff = (uint32_t)(rb * SC8_HC + 16384 + w8 * 128 + lane * 4), cshoff = (uint32_t)(rb * SC8_HC + 17408 + (w8 / 3) * 128 + lane * 4);
		const uint32_t sxr = R == 128 ? __shfl_sync(0xffffffffu, (uint32_t)(5 * (w8 % 3) + 28) & 31u, 0) : 0u;
		int st = 0;
		uint32_t fph = 0;
		int k1 = 0, ktile = 0;
		bool hstart = false;
		int kind = 0;
		float pre_gsc = 0.f, pre_w0 = 0.f, pre_w1 = 0.f;
		float acc[32];
#pragma unroll
		for (int i = 0; i < 32; ++i) acc[i] = 0.f;
		while (true) {
			if constexpr (P == 1) {
				const uint32_t sb0k = smem_u32(stages), bf0k = smem_u32(full);
				const uint32_t dk = opq_u32((((sb0k + (uint32_t)(NB * 4 * UNIT)) >> 4) | 0x10000u) - bf0k * (uint32_t)(STAGE_BYTES >> 7));
				const uint32_t ck = opq_u32(sb0k + (uint32_t)(rb * 8192 + wi * 512 + lane * 16) - bf0k * (uint32_t)(STAGE_BYTES >> 3));
				const uint32_t sk = opq2_u32(sb0k + (uint32_t)(32768 + (sg / 3) * 512 + (sg % 3 + 1) * 128 + lane * 4) - bf0k * (uint32_t)(STAGE_BYTES >> 3));
				while (true) {
					mbar_wait(&full[st], fph);
					const TileInfo ti = info[st];
					if (__shfl_sync(0xffffffffu, opq3_u32((uint32_t)ti.ph), 0) == 0u) break;
					const int tkend = ti.nch & 255, tk0 = (ti.nch >> 8) & 255;
					const int nall = (ti.n + 7) & ~7;
					const int ntl = (int)__shfl_sync(0xffffffffu, opq3_u32((uint32_t)(nall >> 3)), 0);
					{
						const uint32_t eslot = coop_base(COOP_OFF_L);
						if (ti.ph == 1) {
							if (lane == 16) eps_cp4(eslot + 64u, p.gsc1 + ti.e);
						} else {
							if (lane < 16) eps_cp4(eslot + (uint32_t)lane * 4u, p.normw + (ti.rt * NSUB + sg) * 16 + lane);
							else if (lane == 16) eps_cp4(eslot + 64u, p.gsc2 + ti.e);
						}
						asm volatile("cp.async.commit_group;" ::: "memory");
					}
					const int nst = tkend - tk0;
#define TLP
					switch (ntl) {
						case 1: tile_run<8, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, dk, lane TLP); break;
						case 2: tile_run<16, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, dk, lane TLP); break;
						case 3: tile_run<24, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, dk, lane TLP); break;
						case 4: tile_run<32, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, dk, lane TLP); break;
						case 5: tile_run<40, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, dk, lane TLP); break;
						case 6: tile_run<48, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, dk, lane TLP); break;
						case 7: tile_run<56, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, dk, lane TLP); break;
						default: tile_run<64, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, dk, lane TLP); break;
					}
#undef TLP
					const int tsplit = (ti.nch >> 16) & 255;
					{
						{
							const uint32_t eslot = coop_base(COOP_OFF_L);
							asm volatile("cp.async.wait_group 0;" ::: "memory");
							__syncwarp();
							pre_gsc = __uint_as_float(co_lds32(eslot + 64u));
							if (ti.ph == 1) {
								pre_w0 = 1.f; pre_w1 = 1.f;
							} else {
								pre_w0 = __uint_as_float(co_lds32(eslot + (uint32_t)g * 4u));
								pre_w1 = __uint_as_float(co_lds32(eslot + (uint32_t)(g + 8) * 4u));
							}
							__syncwarp();
						}
						bool last = true;
						long long te0 = eclk(), te1 = te0, te2 = te0, te3 = te0, te4 = 0;
						if constexpr (P > 1) {
							if (ntl == 1) fold_acc<1, 4>(acc); else fold_acc<2, 2>(acc);
							const int owner = (sg + ktile) & (P - 1);
							float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * (R == 128 ? P - 1 : P) * NTX * 32 + lane;
							last = kp == owner;
							if (!last) {
								if (ktile > 0) mbar_wait(&scrfree[sg], (ktile - 1) & 1);
								te1 = eclk();
								const int slot = R == 128 ? kp - (kp > owner ? 1 : 0) : kp;
#pragma unroll
								for (int nt = 0; nt < NTX; ++nt)
									if (nt < ntl) scr[(slot * NTX + nt) * 32] = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
								mbar_arrive(&pbar[sg]);
								te2 = eclk();
							} else {
								te1 = eclk();
								if (ktile > 0) mbar_wait(&scrfree[sg], (ktile - 1) & 1);
								mbar_wait(&pbar[sg], ktile & 1);
								te2 = eclk();
#pragma unroll
								for (int nt = 0; nt < NTX; ++nt) {
									if (nt < ntl) {
										float4 a4 = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
#pragma unroll
										for (int qq = 0; qq < P; ++qq) {
											if (qq == kp) continue;
											const float4 v = scr[((R == 128 ? qq - (qq > kp ? 1 : 0) : qq) * NTX + nt) * 32];
											a4.x += v.x; a4.y += v.y; a4.z += v.z; a4.w += v.w;
										}
										acc[nt * 4 + 0] = a4.x; acc[nt * 4 + 1] = a4.y; acc[nt * 4 + 2] = a4.z; acc[nt * 4 + 3] = a4.w;
									}
								}
								__syncwarp();
								if (lane == 0) mbar_arrive(&scrfree[sg]);
							}
						}
						te3 = eclk();
						if (last) {
							if (ti.ph == 1) {
								const float gsc = pre_gsc;
								const int sub = ti.rt * NSUB + sg;
								const int jb = sub >> 3;
								const bool zy = P == 1 && TKS && p.split && ((S->splitmask >> ti.e) & 1u);
								const uint32_t hl_iob = ((((uint32_t)jb >> 2) * ((uint32_t)p.pcap >> 3) + ((uint32_t)ti.pos_base >> 3)) * 32u + (((uint32_t)jb & 3u) * 8u + ((uint32_t)ti.pos_base & 7u))) * 64u + (uint32_t)g;
								__nv_bfloat16* const hl_ip0 = p.inter + (hl_iob + (uint32_t)(2 * t) * 64u + ((uint32_t)((sub & 7) ^ (2 * t)) << 3));
								__nv_bfloat16* const hl_ip1 = p.inter + (hl_iob + (uint32_t)(2 * t + 1) * 64u + ((uint32_t)((sub & 7) ^ (2 * t + 1)) << 3));
								const float hc1 = 0.5f * gsc * gsc, hc2 = 0.5f * gsc;
								const int hl_lim = ti.n - 2 * t;
								switch (ntl) {
									default:
									{
										const float m0 = acc[28] * acc[30] * hc1, m1 = acc[29] * acc[31] * hc1;
										const float h0 = fmaf(m0, tanh_fast(acc[28] * hc2), m0);
										const float h1 = fmaf(m1, tanh_fast(acc[29] * hc2), m1);
										if (56 < hl_lim) {
											hl_ip0[14336] = __float2bfloat16(h0);
											if (zy) p.Y[(size_t)(ti.pos_base + 56 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
										if (57 < hl_lim) {
											hl_ip1[14336] = __float2bfloat16(h1);
											if (zy) p.Y[(size_t)(ti.pos_base + 57 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
									}
									case 7:
									{
										const float m0 = acc[24] * acc[26] * hc1, m1 = acc[25] * acc[27] * hc1;
										const float h0 = fmaf(m0, tanh_fast(acc[24] * hc2), m0);
										const float h1 = fmaf(m1, tanh_fast(acc[25] * hc2), m1);
										if (48 < hl_lim) {
											hl_ip0[12288] = __float2bfloat16(h0);
											if (zy) p.Y[(size_t)(ti.pos_base + 48 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
										if (49 < hl_lim) {
											hl_ip1[12288] = __float2bfloat16(h1);
											if (zy) p.Y[(size_t)(ti.pos_base + 49 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
									}
									case 6:
									{
										const float m0 = acc[20] * acc[22] * hc1, m1 = acc[21] * acc[23] * hc1;
										const float h0 = fmaf(m0, tanh_fast(acc[20] * hc2), m0);
										const float h1 = fmaf(m1, tanh_fast(acc[21] * hc2), m1);
										if (40 < hl_lim) {
											hl_ip0[10240] = __float2bfloat16(h0);
											if (zy) p.Y[(size_t)(ti.pos_base + 40 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
										if (41 < hl_lim) {
											hl_ip1[10240] = __float2bfloat16(h1);
											if (zy) p.Y[(size_t)(ti.pos_base + 41 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
									}
									case 5:
									{
										const float m0 = acc[16] * acc[18] * hc1, m1 = acc[17] * acc[19] * hc1;
										const float h0 = fmaf(m0, tanh_fast(acc[16] * hc2), m0);
										const float h1 = fmaf(m1, tanh_fast(acc[17] * hc2), m1);
										if (32 < hl_lim) {
											hl_ip0[8192] = __float2bfloat16(h0);
											if (zy) p.Y[(size_t)(ti.pos_base + 32 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
										if (33 < hl_lim) {
											hl_ip1[8192] = __float2bfloat16(h1);
											if (zy) p.Y[(size_t)(ti.pos_base + 33 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
									}
									case 4:
									{
										const float m0 = acc[12] * acc[14] * hc1, m1 = acc[13] * acc[15] * hc1;
										const float h0 = fmaf(m0, tanh_fast(acc[12] * hc2), m0);
										const float h1 = fmaf(m1, tanh_fast(acc[13] * hc2), m1);
										if (24 < hl_lim) {
											hl_ip0[6144] = __float2bfloat16(h0);
											if (zy) p.Y[(size_t)(ti.pos_base + 24 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
										if (25 < hl_lim) {
											hl_ip1[6144] = __float2bfloat16(h1);
											if (zy) p.Y[(size_t)(ti.pos_base + 25 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
									}
									case 3:
									{
										const float m0 = acc[8] * acc[10] * hc1, m1 = acc[9] * acc[11] * hc1;
										const float h0 = fmaf(m0, tanh_fast(acc[8] * hc2), m0);
										const float h1 = fmaf(m1, tanh_fast(acc[9] * hc2), m1);
										if (16 < hl_lim) {
											hl_ip0[4096] = __float2bfloat16(h0);
											if (zy) p.Y[(size_t)(ti.pos_base + 16 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
										if (17 < hl_lim) {
											hl_ip1[4096] = __float2bfloat16(h1);
											if (zy) p.Y[(size_t)(ti.pos_base + 17 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
									}
									case 2:
									{
										const float m0 = acc[4] * acc[6] * hc1, m1 = acc[5] * acc[7] * hc1;
										const float h0 = fmaf(m0, tanh_fast(acc[4] * hc2), m0);
										const float h1 = fmaf(m1, tanh_fast(acc[5] * hc2), m1);
										if (8 < hl_lim) {
											hl_ip0[2048] = __float2bfloat16(h0);
											if (zy) p.Y[(size_t)(ti.pos_base + 8 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
										if (9 < hl_lim) {
											hl_ip1[2048] = __float2bfloat16(h1);
											if (zy) p.Y[(size_t)(ti.pos_base + 9 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
									}
									case 1:
									{
										const float m0 = acc[0] * acc[2] * hc1, m1 = acc[1] * acc[3] * hc1;
										const float h0 = fmaf(m0, tanh_fast(acc[0] * hc2), m0);
										const float h1 = fmaf(m1, tanh_fast(acc[1] * hc2), m1);
										if (0 < hl_lim) {
											hl_ip0[0] = __float2bfloat16(h0);
											if (zy) p.Y[(size_t)(ti.pos_base + 0 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
										if (1 < hl_lim) {
											hl_ip1[0] = __float2bfloat16(h1);
											if (zy) p.Y[(size_t)(ti.pos_base + 1 + 2 * t) * HID + sub * 8 + g] = 0.f;
										}
									}
									case 0:
									break;
								}
								te4 = eclk();
								__syncwarp();
								uint32_t subd = 0u;
								if (lane == 0) {
									__threadfence_block();
									const int old2 = atomicAdd(&sub_cnt[k1 & 1], 1);
									if (old2 + 1 == NSUB) {
										sub_cnt[k1 & 1] = 0;
										subd = 1u;
									}
								}
								if (__shfl_sync(0xffffffffu, opq3_u32(subd), 0) != 0u) {
									const int slot = k1 % RING;
									if (k1 >= RING) {
										const uint32_t sfa = smem_u32(&sigfree[slot]), sfp = (uint32_t)(((k1 / RING) - 1) & 1);
										while (__shfl_sync(0xffffffffu, opq3_u32(mbar_try_wait(sfa, sfp) ? 1u : 0u), 0) == 0u) {}
									}
									if (lane == 0) {
										sig_e[slot] = ti.e;
										mbar_arrive(&sigbar[slot]);
									}
								}
							} else {
								const int row0 = (ti.rt * NSUB + sg) * 16 + g;
								const float w0 = pre_w0 * pre_gsc, w1 = pre_w1 * pre_gsc;
								if (P == 1 && MOE_SSQFIN && !tsplit && p.fin && p.bitmaps) {
									const int hl_lim = ti.n - 2 * t;
									float* const hl_y0 = p.Y + (size_t)(ti.pos_base + 2 * t) * HID + row0;
									switch (ntl) {
										default:
										if (56 < hl_lim) {
											hl_y0[56 * HID] = acc[28] * w0; hl_y0[56 * HID + 8] = acc[30] * w1;
										}
										if (57 < hl_lim) {
											hl_y0[57 * HID] = acc[29] * w0; hl_y0[57 * HID + 8] = acc[31] * w1;
										}
										case 7:
										if (48 < hl_lim) {
											hl_y0[48 * HID] = acc[24] * w0; hl_y0[48 * HID + 8] = acc[26] * w1;
										}
										if (49 < hl_lim) {
											hl_y0[49 * HID] = acc[25] * w0; hl_y0[49 * HID + 8] = acc[27] * w1;
										}
										case 6:
										if (40 < hl_lim) {
											hl_y0[40 * HID] = acc[20] * w0; hl_y0[40 * HID + 8] = acc[22] * w1;
										}
										if (41 < hl_lim) {
											hl_y0[41 * HID] = acc[21] * w0; hl_y0[41 * HID + 8] = acc[23] * w1;
										}
										case 5:
										if (32 < hl_lim) {
											hl_y0[32 * HID] = acc[16] * w0; hl_y0[32 * HID + 8] = acc[18] * w1;
										}
										if (33 < hl_lim) {
											hl_y0[33 * HID] = acc[17] * w0; hl_y0[33 * HID + 8] = acc[19] * w1;
										}
										case 4:
										if (24 < hl_lim) {
											hl_y0[24 * HID] = acc[12] * w0; hl_y0[24 * HID + 8] = acc[14] * w1;
										}
										if (25 < hl_lim) {
											hl_y0[25 * HID] = acc[13] * w0; hl_y0[25 * HID + 8] = acc[15] * w1;
										}
										case 3:
										if (16 < hl_lim) {
											hl_y0[16 * HID] = acc[8] * w0; hl_y0[16 * HID + 8] = acc[10] * w1;
										}
										if (17 < hl_lim) {
											hl_y0[17 * HID] = acc[9] * w0; hl_y0[17 * HID + 8] = acc[11] * w1;
										}
										case 2:
										if (8 < hl_lim) {
											hl_y0[8 * HID] = acc[4] * w0; hl_y0[8 * HID + 8] = acc[6] * w1;
										}
										if (9 < hl_lim) {
											hl_y0[9 * HID] = acc[5] * w0; hl_y0[9 * HID + 8] = acc[7] * w1;
										}
										case 1:
										if (0 < hl_lim) {
											hl_y0[0 * HID] = acc[0] * w0; hl_y0[0 * HID + 8] = acc[2] * w1;
										}
										if (1 < hl_lim) {
											hl_y0[1 * HID] = acc[1] * w0; hl_y0[1 * HID + 8] = acc[3] * w1;
										}
										case 0:
										break;
									}
								} else if (P == 1 && tsplit) {
									const int hl_lim = ti.n - 2 * t;
									float* const hl_y0 = p.Y + (size_t)(ti.pos_base + 2 * t) * HID + row0;
									switch (ntl) {
										default:
										if (56 < hl_lim) {
											atomicAdd(hl_y0 + 56 * HID, acc[28] * w0); atomicAdd(hl_y0 + 56 * HID + 8, acc[30] * w1);
										}
										if (57 < hl_lim) {
											atomicAdd(hl_y0 + 57 * HID, acc[29] * w0); atomicAdd(hl_y0 + 57 * HID + 8, acc[31] * w1);
										}
										case 7:
										if (48 < hl_lim) {
											atomicAdd(hl_y0 + 48 * HID, acc[24] * w0); atomicAdd(hl_y0 + 48 * HID + 8, acc[26] * w1);
										}
										if (49 < hl_lim) {
											atomicAdd(hl_y0 + 49 * HID, acc[25] * w0); atomicAdd(hl_y0 + 49 * HID + 8, acc[27] * w1);
										}
										case 6:
										if (40 < hl_lim) {
											atomicAdd(hl_y0 + 40 * HID, acc[20] * w0); atomicAdd(hl_y0 + 40 * HID + 8, acc[22] * w1);
										}
										if (41 < hl_lim) {
											atomicAdd(hl_y0 + 41 * HID, acc[21] * w0); atomicAdd(hl_y0 + 41 * HID + 8, acc[23] * w1);
										}
										case 5:
										if (32 < hl_lim) {
											atomicAdd(hl_y0 + 32 * HID, acc[16] * w0); atomicAdd(hl_y0 + 32 * HID + 8, acc[18] * w1);
										}
										if (33 < hl_lim) {
											atomicAdd(hl_y0 + 33 * HID, acc[17] * w0); atomicAdd(hl_y0 + 33 * HID + 8, acc[19] * w1);
										}
										case 4:
										if (24 < hl_lim) {
											atomicAdd(hl_y0 + 24 * HID, acc[12] * w0); atomicAdd(hl_y0 + 24 * HID + 8, acc[14] * w1);
										}
										if (25 < hl_lim) {
											atomicAdd(hl_y0 + 25 * HID, acc[13] * w0); atomicAdd(hl_y0 + 25 * HID + 8, acc[15] * w1);
										}
										case 3:
										if (16 < hl_lim) {
											atomicAdd(hl_y0 + 16 * HID, acc[8] * w0); atomicAdd(hl_y0 + 16 * HID + 8, acc[10] * w1);
										}
										if (17 < hl_lim) {
											atomicAdd(hl_y0 + 17 * HID, acc[9] * w0); atomicAdd(hl_y0 + 17 * HID + 8, acc[11] * w1);
										}
										case 2:
										if (8 < hl_lim) {
											atomicAdd(hl_y0 + 8 * HID, acc[4] * w0); atomicAdd(hl_y0 + 8 * HID + 8, acc[6] * w1);
										}
										if (9 < hl_lim) {
											atomicAdd(hl_y0 + 9 * HID, acc[5] * w0); atomicAdd(hl_y0 + 9 * HID + 8, acc[7] * w1);
										}
										case 1:
										if (0 < hl_lim) {
											atomicAdd(hl_y0 + 0 * HID, acc[0] * w0); atomicAdd(hl_y0 + 0 * HID + 8, acc[2] * w1);
										}
										if (1 < hl_lim) {
											atomicAdd(hl_y0 + 1 * HID, acc[1] * w0); atomicAdd(hl_y0 + 1 * HID + 8, acc[3] * w1);
										}
										case 0:
										break;
									}
								} else
#pragma unroll
									for (int nt = 0; nt < NTX; ++nt) {
										if (nt < ntl) {
											const int c0 = nt * 8 + 2 * t;
											const float y00 = acc[nt * 4 + 0] * w0, y01 = acc[nt * 4 + 1] * w0;
											const float y10 = acc[nt * 4 + 2] * w1, y11 = acc[nt * 4 + 3] * w1;
											float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
											s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
											s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
											s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
											s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
											s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
											s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
											if (c0 < ti.n) {
												float* yr = p.Y + (size_t)(ti.pos_base + c0) * HID;
												yr[row0] = y00; yr[row0 + 8] = y10;
												if (g == 0) atomicAdd(p.ssq + ti.pos_base + c0, s0);
											}
											if (c0 + 1 < ti.n) {
												float* yr = p.Y + (size_t)(ti.pos_base + c0 + 1) * HID;
												yr[row0] = y01; yr[row0 + 8] = y11;
												if (g == 0) atomicAdd(p.ssq + ti.pos_base + c0 + 1, s1);
											}
										}
									}
							}
						}
						if (cw == 0 && lane == 0 && ktile < 500) {
							DBG(DBG_EPI + 8 * ktile + 0, te0); DBG(DBG_EPI + 8 * ktile + 1, te1); DBG(DBG_EPI + 8 * ktile + 2, te2);
							DBG(DBG_EPI + 8 * ktile + 3, te3); DBG(DBG_EPI + 8 * ktile + 4, eclk()); DBG(DBG_EPI + 8 * ktile + 5, (ti.ph << 4) | (last ? 1 : 0));
						}
						if (ti.ph == 1) ++k1;
						++ktile;
					}
				}
			} else {
				if constexpr (R == 128) {
					while (true) {
						const long long tc0 = gtime();
						mbar_wait(&full[st], fph);
						const long long tc1 = gtime();
						const TileInfo ti = info[st];
						if (ti.ph == 0) break;
						if (ti.KC >> 16) { kind = RINGB > 0 ? ti.KC >> 16 : 1; break; }
						const int nst = ti.nch;
						const int KC = ti.KC, G = KC / 64, Gw = G / P;
						const int ntl = ((ti.n + 7) & ~7) >> 3;
						const uint32_t uoff = (uint32_t)((rb * G + kp * Gw) * UNIT);
						const uint32_t coff = uoff + (uint32_t)(wi * 512 + lane * 16);
						const uint32_t scoff = uoff + (uint32_t)(2048 + wi * 64 + g * 8);
						const uint32_t aoff = (uint32_t)(NB * G * UNIT + (lane & 7) * (2 * KC + 16) + (lane >> 3) * 16 + kp * Gw * 128);
						if (ti.ph == 1) {
							pre_gsc = __ldg(p.gsc1 + ti.e); pre_w0 = 1.f; pre_w1 = 1.f;
						} else {
							const int row0 = (ti.rt * NSUB + sg) * 16 + g;
							pre_gsc = __ldg(p.gsc2 + ti.e); pre_w0 = __ldg(p.normw + row0); pre_w1 = __ldg(p.normw + row0 + 8);
						}
#define TRP
						(void)tc0; (void)tc1;
						const uint32_t kscoff = uoff + (uint32_t)(wi * UNIT + 2048 + lane * 8);
						const uint32_t kaoff = (uint32_t)(NB * G * UNIT + g * (2 * KC + 16) + t * 32 + kp * Gw * 128);
						(void)scoff; (void)aoff;
						(void)coff; (void)kscoff;
						if (ntl == 1) tile_run_c8<1, 4, 1040, NSTAGES, ZI>(acc, stages, full, empty, st, fph, nst, 8, ccoff, cscoff, cshoff, kaoff, sxr, lane TRP, soff, info);
						else tile_run_c8<2, 2, 1040, NSTAGES, ZI>(acc, stages, full, empty, st, fph, nst, 8, ccoff, cscoff, cshoff, kaoff, sxr, lane TRP, soff, info);
#undef TRP
						const long long tc2 = gtime();
						{
							long long te0 = eclk(), te1 = te0, te2 = te0, te3 = te0, te4 = 0;
							if (ntl == 1) fold_acc<1, 4>(acc); else fold_acc<2, 2>(acc);
							const int owner = (sg + ktile) & 1;
							float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * NTX * 32 + lane;
							const bool last = ub_b(kp == owner);
							if (!last) {
								if (ktile > 0) mbar_wait_ub(&scrfree[sg], (ktile - 1) & 1);
								te1 = eclk();
#pragma unroll
								for (int nt = 0; nt < 2; ++nt)
									if (nt < ntl) scr[nt * 32] = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
								mbar_arrive(&pbar[sg]);
								te2 = eclk();
							} else {
								te1 = eclk();
								if (ktile > 0) mbar_wait_ub(&scrfree[sg], (ktile - 1) & 1);
								mbar_wait_ub(&pbar[sg], ktile & 1);
								te2 = eclk();
#pragma unroll
								for (int nt = 0; nt < 2; ++nt) {
									if (nt < ntl) {
										const float4 v = scr[nt * 32];
										acc[nt * 4 + 0] += v.x; acc[nt * 4 + 1] += v.y; acc[nt * 4 + 2] += v.z; acc[nt * 4 + 3] += v.w;
									}
								}
								__syncwarp();
								if (lane == 0) mbar_arrive(&scrfree[sg]);
								te3 = eclk();
								if (ti.ph == 1) {
									const float gsc = pre_gsc;
									const int sub = ti.rt * NSUB + sg;
#pragma unroll
									for (int nt = 0; nt < 2; ++nt) {
										if (nt < ntl) {
											const int c0 = nt * 8 + 2 * t;
											const float gt0 = acc[nt * 4 + 0] * gsc, gt1 = acc[nt * 4 + 1] * gsc;
											const float u0 = acc[nt * 4 + 2] * gsc, u1 = acc[nt * 4 + 3] * gsc;
											const float h0 = gt0 / (1.f + __expf(-gt0)) * u0;
											const float h1 = gt1 / (1.f + __expf(-gt1)) * u1;
											const size_t ib = (size_t)ti.pos_base * IKB_ROW + (size_t)((sub * 8 + g) >> 9) * ti.n * 520 + ((sub * 8 + g) & 511);
											if (c0 < ti.n) p.inter[ib + (size_t)c0 * 520] = __float2bfloat16(h0);
											if (c0 + 1 < ti.n) p.inter[ib + (size_t)(c0 + 1) * 520] = __float2bfloat16(h1);
										}
									}
									te4 = eclk();
									__syncwarp();
									uint32_t subd = 0u;
									if (lane == 0) {
										__threadfence_block();
										const int old2 = atomicAdd(&sub_cnt[k1 & 1], 1);
										if (old2 + 1 == NSUB) {
											sub_cnt[k1 & 1] = 0;
											subd = 1u;
										}
									}
									if (__shfl_sync(0xffffffffu, opq3_u32(subd), 0) != 0u) {
										const int slot = k1 % RING;
										if (k1 >= RING) mbar_wait_ub(&sigfree[slot], ((k1 / RING) - 1) & 1);
										if (lane == 0) {
											sig_e[slot] = ti.e;
											mbar_arrive(&sigbar[slot]);
										}
									}
								} else {
									const int row0 = (ti.rt * NSUB + sg) * 16 + g;
									const float w0 = pre_w0 * pre_gsc, w1 = pre_w1 * pre_gsc;
									const bool hl_od = (g & 1) != 0;
									const int hl_lim = ti.n - 2 * t;
									float* const hl_y0 = p.Y + (size_t)(ti.pos_base + 2 * t) * HID + (row0);
									float* const hl_q0 = p.ssq + ti.pos_base + 2 * t;
									switch (ntl) {
										default:
										{
											const float y00 = acc[4] * w0, y01 = acc[5] * w0;
											const float y10 = acc[6] * w1, y11 = acc[7] * w1;
											const float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
											float hl_s = (hl_od ? s1 : s0) + __shfl_xor_sync(0xffffffffu, hl_od ? s0 : s1, 4);
											hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 8);
											hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 16);
											if (8 < hl_lim) {
												hl_y0[32768] = y00; hl_y0[32776] = y10;
											}
											if (9 < hl_lim) {
												hl_y0[36864] = y01; hl_y0[36872] = y11;
											}
											if (g < 2 && 8 + g < hl_lim) atomicAdd(hl_q0 + 8 + g, hl_s);
										}
										case 1:
										{
											const float y00 = acc[0] * w0, y01 = acc[1] * w0;
											const float y10 = acc[2] * w1, y11 = acc[3] * w1;
											const float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
											float hl_s = (hl_od ? s1 : s0) + __shfl_xor_sync(0xffffffffu, hl_od ? s0 : s1, 4);
											hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 8);
											hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 16);
											if (0 < hl_lim) {
												hl_y0[0] = y00; hl_y0[8] = y10;
											}
											if (1 < hl_lim) {
												hl_y0[4096] = y01; hl_y0[4104] = y11;
											}
											if (g < 2 && 0 + g < hl_lim) atomicAdd(hl_q0 + 0 + g, hl_s);
										}
										case 0:
										break;
									}
								}
							}
							if (cw == 0 && lane == 0 && ktile < 500) {
								DBG(DBG_EPI + 8 * ktile + 0, te0); DBG(DBG_EPI + 8 * ktile + 1, te1); DBG(DBG_EPI + 8 * ktile + 2, te2);
								DBG(DBG_EPI + 8 * ktile + 3, te3); DBG(DBG_EPI + 8 * ktile + 4, eclk()); DBG(DBG_EPI + 8 * ktile + 5, (ti.ph << 4) | (last ? 1 : 0));
							}
							if (ti.ph == 1) ++k1;
							++ktile;
#pragma unroll
							for (int i = 0; i < 32; ++i) acc[i] = 0.f;
						}
						(void)tc2;
					}
				} else {
					if constexpr (R == 64) {
						constexpr bool DEFER = false;
						constexpr bool DEFER1 = true;
						float dac[8];
#pragma unroll
						for (int i = 0; i < 8; ++i) dac[i] = 0.f;
						int dpk = 0, dpos = 0;
						float ds0 = 0.f, ds1 = 0.f;
						auto owner_fin = [&](float (&a)[8], int kt, int k1v, int ph, int e, int n, int pos_base, int rt, float s0, float s1) {
							long long te0 = eclk(), te1 = te0, te2 = te0, te3 = te0, te4 = 0;
							const int ntl = (n + 7) >> 3;
							float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * P * NTL * 32 + lane;
							if (kt > 0) mbar_wait(&scrfree[sg], (kt - 1) & 1);
							te1 = eclk();
							mbar_wait(&pbar[sg], kt & 1);
							te2 = eclk();
#pragma unroll
							for (int nt = 0; nt < NTL; ++nt) {
								if (nt < ntl) {
									float4 a4 = make_float4(a[nt * 4 + 0], a[nt * 4 + 1], a[nt * 4 + 2], a[nt * 4 + 3]);
#pragma unroll
									for (int qq = 0; qq < P; ++qq) {
										if (qq == kp) continue;
										const float4 v = scr[(qq * NTL + nt) * 32];
										a4.x += v.x; a4.y += v.y; a4.z += v.z; a4.w += v.w;
									}
									a[nt * 4 + 0] = a4.x; a[nt * 4 + 1] = a4.y; a[nt * 4 + 2] = a4.z; a[nt * 4 + 3] = a4.w;
								}
							}
							__syncwarp();
							if (lane == 0) mbar_arrive(&scrfree[sg]);
							te3 = eclk();
							if (ph == 1) {
								const int sub = rt * NSUB + sg;
#pragma unroll
								for (int nt = 0; nt < NTL; ++nt) {
									if (nt < ntl) {
										const int c0 = nt * 8 + 2 * t;
										const float gt0 = a[nt * 4 + 0] * s0, gt1 = a[nt * 4 + 1] * s0;
										const float u0 = a[nt * 4 + 2] * s0, u1 = a[nt * 4 + 3] * s0;
										const float h0 = gt0 / (1.f + __expf(-gt0)) * u0;
										const float h1 = gt1 / (1.f + __expf(-gt1)) * u1;
										if (c0 < n) p.inter[(size_t)(pos_base + c0) * HID + r6kp(sub * 8 + g)] = __float2bfloat16(h0);
										if (c0 + 1 < n) p.inter[(size_t)(pos_base + c0 + 1) * HID + r6kp(sub * 8 + g)] = __float2bfloat16(h1);
									}
								}
								te4 = eclk();
								__syncwarp();
								if (lane == 0) {
									__threadfence_block();
									const int old2 = atomicAdd(&sub_cnt[k1v & 1], 1);
									if (old2 + 1 == NSUB) {
										sub_cnt[k1v & 1] = 0;
										const int slot = k1v % RING;
										if (k1v >= RING) mbar_wait(&sigfree[slot], ((k1v / RING) - 1) & 1);
										sig_e[slot] = e | ((rt >> 5) << 8);
										mbar_arrive(&sigbar[slot]);
									}
								}
							} else {
								const int row0 = (rt * NSUB + sg) * 16 + g;
#pragma unroll
								for (int nt = 0; nt < NTL; ++nt) {
									if (nt < ntl) {
										const int c0 = nt * 8 + 2 * t;
										const float y00 = a[nt * 4 + 0] * s0, y01 = a[nt * 4 + 1] * s0;
										const float y10 = a[nt * 4 + 2] * s1, y11 = a[nt * 4 + 3] * s1;
										float q0 = y00 * y00 + y10 * y10, q1 = y01 * y01 + y11 * y11;
										q0 += __shfl_xor_sync(0xffffffffu, q0, 4);
										q1 += __shfl_xor_sync(0xffffffffu, q1, 4);
										q0 += __shfl_xor_sync(0xffffffffu, q0, 8);
										q1 += __shfl_xor_sync(0xffffffffu, q1, 8);
										q0 += __shfl_xor_sync(0xffffffffu, q0, 16);
										q1 += __shfl_xor_sync(0xffffffffu, q1, 16);
										if (c0 < n) {
											float* yr = p.Y + (size_t)(pos_base + c0) * HID;
											yr[row0] = y00; yr[row0 + 8] = y10;
											if (g == 0) atomicAdd(p.ssq + pos_base + c0, q0);
										}
										if (c0 + 1 < n) {
											float* yr = p.Y + (size_t)(pos_base + c0 + 1) * HID;
											yr[row0] = y01; yr[row0 + 8] = y11;
											if (g == 0) atomicAdd(p.ssq + pos_base + c0 + 1, q1);
										}
									}
								}
							}
							if (cw == 0 && lane == 0 && kt < 500) {
								DBG(DBG_EPI + 8 * kt + 0, te0); DBG(DBG_EPI + 8 * kt + 1, te1); DBG(DBG_EPI + 8 * kt + 2, te2);
								DBG(DBG_EPI + 8 * kt + 3, te3); DBG(DBG_EPI + 8 * kt + 4, eclk()); DBG(DBG_EPI + 8 * kt + 5, (ph << 4) | 1);
							}
						};
						auto flush = [&]() {
							if (dpk) {
								owner_fin(dac, ktile - 1, k1 - ((dpk & 3) == 1 ? 1 : 0), dpk & 3, dpk >> 16, (dpk >> 2) & 63, dpos, (dpk >> 8) & 255, ds0, ds1);
								dpk = 0;
							}
						};
						while (true) {
							const long long tc0 = gtime();
							if constexpr (DEFER) {
								if (dpk && ((!DEFER1 && (dpk & 3) == 1) || !mbar_test_wait(smem_u32(&full[st]), fph))) flush();
							}
							mbar_wait(&full[st], fph);
							const long long tc1 = gtime();
							const TileInfo ti = info[st];
							if (ti.ph == 0) break;
							const int nst = ti.nch;
							const int KC = ti.KC, G = KC / 64, Gw = G / P;
							const int ntl = ((ti.n + 7) & ~7) >> 3;
							const uint32_t uoff = (uint32_t)((rb * G + kp * Gw) * UNIT);
							const uint32_t coff = uoff + (uint32_t)(wi * 512 + lane * 16);
							const uint32_t scoff = uoff + (uint32_t)(2048 + wi * 64 + g * 8);
							const uint32_t aoff = (uint32_t)(NB * G * UNIT + (lane & 7) * (2 * KC + 16) + (lane >> 3) * 16 + kp * Gw * 128);
							if (ti.ph == 1) {
								pre_gsc = __ldg(p.gsc1 + ti.e); pre_w0 = 1.f; pre_w1 = 1.f;
							} else {
								const int row0 = (ti.rt * NSUB + sg) * 16 + g;
								pre_gsc = __ldg(p.gsc2 + ti.e); pre_w0 = __ldg(p.normw + row0); pre_w1 = __ldg(p.normw + row0 + 8);
							}
#define TRP
							(void)tc0; (void)tc1;
							if constexpr (DEFER) {
								if (ntl == 1) tile_run_r<1, 4, 4, 2064, NSTAGES, STAGE_BYTES>(acc, stages, full, empty, st, fph, nst, coff, scoff, aoff, p.m16, lane TRP, nullptr, flush);
								else tile_run_r<2, 2, 2, 1040, NSTAGES, STAGE_BYTES>(acc, stages, full, empty, st, fph, nst, coff, scoff, aoff, p.m16, lane TRP, nullptr, flush);
							} else {
								static_assert(MOE_MID_MIN <= 8, "kqs: 64-row tiles hold <= 7 tokens (ntl == 1)");
								const uint32_t kscoff = uoff + (uint32_t)(wi * UNIT + 2048 + lane * 8);
								const uint32_t kaoff = (uint32_t)(NB * G * UNIT + g * (2 * KC + 16) + t * 32 + kp * Gw * 128);
								(void)scoff;
								if (ti.ph == 2) tile_run_r<1, 4, 4, 2064, NSTAGES, STAGE_BYTES, 0, TrNoop, true, true>(acc, stages, full, empty, st, fph, nst, coff, kscoff, aoff, p.m16, lane TRP);
								else tile_run_r_kp2<1, 4, 4, 2064, NSTAGES, STAGE_BYTES, 0, TrNoop, true>(acc, stages, full, empty, st, fph, nst, coff, kscoff, kaoff, p.m16, lane TRP);
							}
#undef TRP
							const long long tc2 = gtime();
							{
								if (ntl == 1) fold_acc<1, 4>(acc); else fold_acc<2, 2>(acc);
								const int owner = (sg + ktile) & (P - 1);
								const float s0 = ti.ph == 1 ? pre_gsc : pre_w0 * pre_gsc, s1 = pre_w1 * pre_gsc;
								if (kp != owner) {
									long long te0 = eclk();
									float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * P * NTL * 32 + lane;
									if (ktile > 0) mbar_wait(&scrfree[sg], (ktile - 1) & 1);
									long long te1 = eclk();
#pragma unroll
									for (int nt = 0; nt < NTL; ++nt)
										if (nt < ntl) scr[(kp * NTL + nt) * 32] = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
									mbar_arrive(&pbar[sg]);
									if (cw == 0 && lane == 0 && ktile < 500) {
										DBG(DBG_EPI + 8 * ktile + 0, te0); DBG(DBG_EPI + 8 * ktile + 1, te1); DBG(DBG_EPI + 8 * ktile + 2, eclk());
										DBG(DBG_EPI + 8 * ktile + 3, eclk()); DBG(DBG_EPI + 8 * ktile + 4, eclk()); DBG(DBG_EPI + 8 * ktile + 5, (ti.ph << 4) | 0);
									}
								} else if constexpr (DEFER) {
#pragma unroll
									for (int i = 0; i < 8; ++i) dac[i] = acc[i];
									dpk = ti.ph | (ti.n << 2) | (ti.rt << 8) | (ti.e << 16);
									dpos = ti.pos_base; ds0 = s0; ds1 = s1;
								} else {
									float a[8];
#pragma unroll
									for (int i = 0; i < 8; ++i) a[i] = acc[i];
									owner_fin(a, ktile, k1, ti.ph, ti.e, ti.n, ti.pos_base, ti.rt, s0, s1);
								}
								if (ti.ph == 1) ++k1;
								++ktile;
#pragma unroll
								for (int i = 0; i < 32; ++i) acc[i] = 0.f;
							}
							(void)tc2;
						}
						if constexpr (DEFER) flush();
					} else {
						while (true) {
							const long long tc0 = gtime();
							mbar_wait(&full[st], fph);
							const long long tc1 = gtime();
							const TileInfo ti = info[st];
							if (ti.ph == 0) break;
							if (R == 128 && (ti.KC >> 16)) { kind = RINGB > 0 ? ti.KC >> 16 : 1; break; }
							const int tkend = (P == 1 || (R == 128 && RINGB > 0)) ? ti.nch & 255 : ti.nch, tk0 = P == 1 ? (ti.nch >> 8) & 255 : 0, tsplit = P == 1 ? ti.nch >> 16 : 0;
							const int KC = ti.KC, G = KC / 64, Gw = G / P;
							const int nall = (ti.n + 7) & ~7;
							const int ntl = nall >> 3;
							const uint8_t* stg = stages + (RINGB > 0 ? soff[2 * st] : st * STAGE_BYTES);
							const uint8_t* unit0 = stg + (rb * G + kp * Gw) * UNIT;
							const uint8_t* cbase = unit0 + wi * 512 + lane * 16;
							const uint8_t* scbase = unit0 + 2048 + wi * 64 + g * 8;
							const uint64_t desc0 = make_desc(smem_u32(stg + NB * G * UNIT + kp * Gw * nall * 128));
							if (ti.c == tk0) {
								if (ti.ph == 1) {
									pre_gsc = __ldg(p.gsc1 + ti.e); pre_w0 = 1.f; pre_w1 = 1.f;
								} else {
									const int row0 = (ti.rt * NSUB + sg) * 16 + g;
									pre_gsc = __ldg(p.gsc2 + ti.e); pre_w0 = __ldg(p.normw + row0); pre_w1 = __ldg(p.normw + row0 + 8);
								}
							}
							const int sf = ti.c == tk0 ? 0 : 1;
							if constexpr (P > 1) {
								const int pitch = 2 * KC + 16;
								const uint32_t a0b = smem_u32(stg + NB * G * UNIT) + (lane & 7) * pitch + (lane >> 3) * 16 + kp * Gw * 128;
								if constexpr (R == 128) {
									if (ntl == 1) mma_stage_r<1, 4, 4, 1040>(acc, cbase, scbase, a0b, p.m16);
									else mma_stage_r<2, 2, 4, 1040>(acc, cbase, scbase, a0b, p.m16);
								} else {
									if (ntl == 1) mma_stage_r<1, 4, 4, 2064>(acc, cbase, scbase, a0b, p.m16);
									else mma_stage_r<2, 2, 2, 1040>(acc, cbase, scbase, a0b, p.m16);
								}
								(void)sf; (void)desc0;
							} else {
								switch (ntl) {
									case 1: wg_stage<8, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
									case 2: wg_stage<16, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
									case 3: wg_stage<24, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
									case 4: wg_stage<32, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
									case 5: wg_stage<40, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
									case 6: wg_stage<48, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
									case 7: wg_stage<56, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
									default: wg_stage<64, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
								}
							}
							__syncwarp();
							if (lane == 0) mbar_arrive(&empty[st]);
							const long long tc2 = gtime();
							if (ti.c == tkend - 1) {
								bool last = true;
								long long te0 = eclk(), te1 = te0, te2 = te0, te3 = te0, te4 = 0;
								if constexpr (P > 1) {
									if (ntl == 1) fold_acc<1, 4>(acc); else fold_acc<2, 2>(acc);
									const int owner = (sg + ktile) & (P - 1);
									float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * (R == 128 ? P - 1 : P) * NTX * 32 + lane;
									last = kp == owner;
									if (!last) {
										if (ktile > 0) mbar_wait(&scrfree[sg], (ktile - 1) & 1);
										te1 = eclk();
										const int slot = R == 128 ? kp - (kp > owner ? 1 : 0) : kp;
#pragma unroll
										for (int nt = 0; nt < NTX; ++nt)
											if (nt < ntl) scr[(slot * NTX + nt) * 32] = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
										mbar_arrive(&pbar[sg]);
										te2 = eclk();
									} else {
										te1 = eclk();
										if (ktile > 0) mbar_wait(&scrfree[sg], (ktile - 1) & 1);
										mbar_wait(&pbar[sg], ktile & 1);
										te2 = eclk();
#pragma unroll
										for (int nt = 0; nt < NTX; ++nt) {
											if (nt < ntl) {
												float4 a4 = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
#pragma unroll
												for (int qq = 0; qq < P; ++qq) {
													if (qq == kp) continue;
													const float4 v = scr[((R == 128 ? qq - (qq > kp ? 1 : 0) : qq) * NTX + nt) * 32];
													a4.x += v.x; a4.y += v.y; a4.z += v.z; a4.w += v.w;
												}
												acc[nt * 4 + 0] = a4.x; acc[nt * 4 + 1] = a4.y; acc[nt * 4 + 2] = a4.z; acc[nt * 4 + 3] = a4.w;
											}
										}
										__syncwarp();
										if (lane == 0) mbar_arrive(&scrfree[sg]);
									}
								}
								te3 = eclk();
								if (last) {
									if (ti.ph == 1) {
										const float gsc = pre_gsc;
										const int sub = ti.rt * NSUB + sg;
										const int jb = sub >> 3;
										const bool zy = P == 1 && TKS && p.split && ((S->splitmask >> ti.e) & 1u);
#pragma unroll
										for (int nt = 0; nt < NTX; ++nt) {
											if (nt < ntl) {
												const int c0 = nt * 8 + 2 * t;
												const float gt0 = acc[nt * 4 + 0] * gsc, gt1 = acc[nt * 4 + 1] * gsc;
												const float u0 = acc[nt * 4 + 2] * gsc, u1 = acc[nt * 4 + 3] * gsc;
												const float h0 = gt0 / (1.f + __expf(-gt0)) * u0;
												const float h1 = gt1 / (1.f + __expf(-gt1)) * u1;
												if (c0 < ti.n) {
													const int pos = ti.pos_base + c0;
													const size_t o = P > 1 ? (size_t)pos * HID + sub * 8 + g
														: sa_row(jb, pos, (size_t)p.pcap) + (((sub & 7) ^ (pos & 7)) << 3) + g;
													p.inter[o] = __float2bfloat16(h0);
													if (zy) p.Y[(size_t)pos * HID + sub * 8 + g] = 0.f;
												}
												if (c0 + 1 < ti.n) {
													const int pos = ti.pos_base + c0 + 1;
													const size_t o = P > 1 ? (size_t)pos * HID + sub * 8 + g
														: sa_row(jb, pos, (size_t)p.pcap) + (((sub & 7) ^ (pos & 7)) << 3) + g;
													p.inter[o] = __float2bfloat16(h1);
													if (zy) p.Y[(size_t)pos * HID + sub * 8 + g] = 0.f;
												}
											}
										}
										te4 = eclk();
										__syncwarp();
										if (lane == 0) {
											__threadfence_block();
											const int old2 = atomicAdd(&sub_cnt[k1 & 1], 1);
											if (old2 + 1 == NSUB) {
												sub_cnt[k1 & 1] = 0;
												const int slot = k1 % RING;
												if (k1 >= RING) mbar_wait(&sigfree[slot], ((k1 / RING) - 1) & 1);
												sig_e[slot] = ti.e;
												mbar_arrive(&sigbar[slot]);
											}
										}
									} else {
										const int row0 = (ti.rt * NSUB + sg) * 16 + g;
										const float w0 = pre_w0 * pre_gsc, w1 = pre_w1 * pre_gsc;
										if (P == 1 && MOE_SSQFIN && !tsplit && p.fin && p.bitmaps) {
#pragma unroll
											for (int nt = 0; nt < NTX; ++nt) {
												if (nt < ntl) {
													const int c0 = nt * 8 + 2 * t;
													if (c0 < ti.n) {
														float* yr = p.Y + (size_t)(ti.pos_base + c0) * HID;
														yr[row0] = acc[nt * 4 + 0] * w0; yr[row0 + 8] = acc[nt * 4 + 2] * w1;
													}
													if (c0 + 1 < ti.n) {
														float* yr = p.Y + (size_t)(ti.pos_base + c0 + 1) * HID;
														yr[row0] = acc[nt * 4 + 1] * w0; yr[row0 + 8] = acc[nt * 4 + 3] * w1;
													}
												}
											}
										} else if (P == 1 && tsplit) {
#pragma unroll
											for (int nt = 0; nt < NTX; ++nt) {
												if (nt < ntl) {
													const int c0 = nt * 8 + 2 * t;
													if (c0 < ti.n) {
														float* yr = p.Y + (size_t)(ti.pos_base + c0) * HID;
														atomicAdd(yr + row0, acc[nt * 4 + 0] * w0); atomicAdd(yr + row0 + 8, acc[nt * 4 + 2] * w1);
													}
													if (c0 + 1 < ti.n) {
														float* yr = p.Y + (size_t)(ti.pos_base + c0 + 1) * HID;
														atomicAdd(yr + row0, acc[nt * 4 + 1] * w0); atomicAdd(yr + row0 + 8, acc[nt * 4 + 3] * w1);
													}
												}
											}
										} else
#pragma unroll
											for (int nt = 0; nt < NTX; ++nt) {
												if (nt < ntl) {
													const int c0 = nt * 8 + 2 * t;
													const float y00 = acc[nt * 4 + 0] * w0, y01 = acc[nt * 4 + 1] * w0;
													const float y10 = acc[nt * 4 + 2] * w1, y11 = acc[nt * 4 + 3] * w1;
													float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
													s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
													s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
													s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
													s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
													s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
													s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
													if (c0 < ti.n) {
														float* yr = p.Y + (size_t)(ti.pos_base + c0) * HID;
														yr[row0] = y00; yr[row0 + 8] = y10;
														if (g == 0) atomicAdd(p.ssq + ti.pos_base + c0, s0);
													}
													if (c0 + 1 < ti.n) {
														float* yr = p.Y + (size_t)(ti.pos_base + c0 + 1) * HID;
														yr[row0] = y01; yr[row0 + 8] = y11;
														if (g == 0) atomicAdd(p.ssq + ti.pos_base + c0 + 1, s1);
													}
												}
											}
									}
								}
								if (cw == 0 && lane == 0 && ktile < 500) {
									DBG(DBG_EPI + 8 * ktile + 0, te0); DBG(DBG_EPI + 8 * ktile + 1, te1); DBG(DBG_EPI + 8 * ktile + 2, te2);
									DBG(DBG_EPI + 8 * ktile + 3, te3); DBG(DBG_EPI + 8 * ktile + 4, eclk()); DBG(DBG_EPI + 8 * ktile + 5, (ti.ph << 4) | (last ? 1 : 0));
								}
								if (ti.ph == 1) ++k1;
								++ktile;
								if constexpr (P > 1) {
#pragma unroll
									for (int i = 0; i < 32; ++i) acc[i] = 0.f;
								}
							}
							if (cw == 0 && lane == 0 && dbg_n < 2000) {
								DBG(2 + 4 * dbg_n + 0, tc0); DBG(2 + 4 * dbg_n + 1, tc1); DBG(2 + 4 * dbg_n + 2, tc2);
								++dbg_n;
							}
							if (++st == NSTAGES) { st = 0; fph ^= 1; }
						}
					}
				}
			}
			if constexpr (RINGB > 0) {
				if (kind == 2) {
					while (true) {
						mbar_wait(&full[st], fph);
						const TileInfo ti = info[st];
						if (ti.ph == 0) { kind = 3; break; }
						if ((ti.KC >> 16) != 2) { kind = ti.KC >> 16; break; }
						const int KC = ti.KC & 0xFFFF, G = KC / 64, Gw = G / P;
						const int ntl = ((ti.n + 7) & ~7) >> 3;
						const uint32_t ccw = ti.c < 8 ? 0x7C007C00u : (((uint32_t)ti.nch >> 26) << 9) * 0x10001u;
						const uint8_t* stg = stages + soff[2 * st];
						const uint8_t* unit0 = stg + (rb * G + kp * Gw) * UNIT;
						const uint8_t* cbase = unit0 + wi * 512 + lane * 16;
						const uint8_t* scbase = unit0 + 2048 + wi * 64 + g * 8;
						if (ti.c == 0) {
							if (ti.ph == 1) {
								pre_gsc = __ldg(p.gsc1 + ti.e); pre_w0 = 1.f; pre_w1 = 1.f;
							} else {
								const int row0 = (ti.rt * NSUB + sg) * 16 + g;
								pre_gsc = __ldg(p.gsc2 + ti.e); pre_w0 = __ldg(p.normw + row0); pre_w1 = __ldg(p.normw + row0 + 8);
							}
						}
						const uint32_t a0b = smem_u32(stg + NB * G * UNIT) + (lane & 7) * (2 * KC + 16) + (lane >> 3) * 16 + kp * Gw * 128;
						if constexpr (ZI) { if (ntl == 3) mma_stage_wc_v<ZI, 3, 1040>(acc, smem_u32(stg) + ccoff, smem_u32(stg) + cscoff, smem_u32(stg) + cshoff, sxr, smem_u32(stg + NB * G * UNIT) + g * (2 * KC + 16) + t * 32 + kp * Gw * 128, ccw); else mma_stage_wc_v<ZI, 4, 1040>(acc, smem_u32(stg) + ccoff, smem_u32(stg) + cscoff, smem_u32(stg) + cshoff, sxr, smem_u32(stg + NB * G * UNIT) + g * (2 * KC + 16) + t * 32 + kp * Gw * 128, ccw); } else if constexpr (true) mma_stage_wc_v<ZI, 4, 1040>(acc, smem_u32(stg) + ccoff, smem_u32(stg) + cscoff, smem_u32(stg) + cshoff, sxr, smem_u32(stg + NB * G * UNIT) + g * (2 * KC + 16) + t * 32 + kp * Gw * 128, ccw);
						else
							mma_stage_w<4, 4, 1040>(acc, cbase, scbase, a0b, p.m16);
						__syncwarp();
						if (lane == 0) mbar_arrive(&empty[st]);
						if (ti.c == (ti.nch & 255) - 1) {
							const int kt = ktile;
							float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * NTX * 32 + lane;
							const bool own1 = ub_b(kp == ((sg + kt) & 1));
							if (kt > 0) mbar_wait_ub(&scrfree[sg], (kt - 1) & 1);
							if (own1) {
								mbar_wait_ub(&pbar[sg], kt & 1);
#pragma unroll
								for (int nt = 0; nt < 2; ++nt) {
									const float4 v = scr[nt * 32];
									acc[nt * 4 + 0] += v.x; acc[nt * 4 + 1] += v.y; acc[nt * 4 + 2] += v.z; acc[nt * 4 + 3] += v.w;
								}
								__syncwarp();
								if (lane == 0) mbar_arrive(&scrfree[sg]);
#pragma unroll
								for (int nt = 0; nt < 2; ++nt)
									if (nt < ntl - 2) scr[nt * 32] = make_float4(acc[8 + nt * 4 + 0], acc[8 + nt * 4 + 1], acc[8 + nt * 4 + 2], acc[8 + nt * 4 + 3]);
								mbar_arrive(&pbar[sg]);
							} else {
#pragma unroll
								for (int nt = 0; nt < 2; ++nt)
									scr[nt * 32] = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
								mbar_arrive(&pbar[sg]);
								mbar_wait_ub(&scrfree[sg], kt & 1);
								mbar_wait_ub(&pbar[sg], (kt + 1) & 1);
#pragma unroll
								for (int nt = 0; nt < 2; ++nt) {
									if (nt < ntl - 2) {
										const float4 v = scr[nt * 32];
										acc[8 + nt * 4 + 0] += v.x; acc[8 + nt * 4 + 1] += v.y; acc[8 + nt * 4 + 2] += v.z; acc[8 + nt * 4 + 3] += v.w;
									}
								}
								__syncwarp();
								if (lane == 0) mbar_arrive(&scrfree[sg]);
#pragma unroll
								for (int r = 0; r < 8; ++r) acc[r] = acc[r + 8];
							}
							const int nr = own1 ? 16 : ti.n - 16, ntr = own1 ? 2 : ntl - 2;
							const int pb = ti.pos_base + (own1 ? 0 : 16);
							if (ti.ph == 1) {
								const float gsc = pre_gsc;
								const int sub = ti.rt * NSUB + sg;
#pragma unroll
								for (int nt = 0; nt < 2; ++nt) {
									if (nt < ntr) {
										const int c0 = nt * 8 + 2 * t;
										const float gt0 = acc[nt * 4 + 0] * gsc, gt1 = acc[nt * 4 + 1] * gsc;
										const float u0 = acc[nt * 4 + 2] * gsc, u1 = acc[nt * 4 + 3] * gsc;
										const float h0 = gt0 / (1.f + __expf(-gt0)) * u0;
										const float h1 = gt1 / (1.f + __expf(-gt1)) * u1;
										const size_t ib = (size_t)ti.pos_base * IKB_ROW + (size_t)((sub * 8 + g) >> 9) * ti.n * 520
											+ ((sub * 8 + g) & 511) + (size_t)(pb - ti.pos_base) * 520;
										if (c0 < nr) p.inter[ib + (size_t)c0 * 520] = __float2bfloat16(h0);
										if (c0 + 1 < nr) p.inter[ib + (size_t)(c0 + 1) * 520] = __float2bfloat16(h1);
									}
								}
								__syncwarp();
								uint32_t subd = 0u;
								if (lane == 0) {
									__threadfence_block();
									const int old2 = atomicAdd(&sub_cnt[k1 & 1], 1);
									if (old2 + 1 == 2 * NSUB) {
										sub_cnt[k1 & 1] = 0;
										subd = 1u;
									}
								}
								if (__shfl_sync(0xffffffffu, opq3_u32(subd), 0) != 0u) {
									const int slot = k1 % RING;
									if (k1 >= RING) mbar_wait_ub(&sigfree[slot], ((k1 / RING) - 1) & 1);
									if (lane == 0) {
										sig_e[slot] = ti.e;
										mbar_arrive(&sigbar[slot]);
									}
								}
							} else {
								const int row0 = (ti.rt * NSUB + sg) * 16 + g;
								const float w0 = pre_w0 * pre_gsc, w1 = pre_w1 * pre_gsc;
								const bool hl_od = (g & 1) != 0;
								const int hl_lim = nr - 2 * t;
								float* const hl_y0 = p.Y + (size_t)(pb + 2 * t) * HID + (row0);
								float* const hl_q0 = p.ssq + pb + 2 * t;
								switch ((int)__shfl_sync(0xffffffffu, opq3_u32((uint32_t)ntr), 0)) {
									default:
									{
										const float y00 = acc[4] * w0, y01 = acc[5] * w0;
										const float y10 = acc[6] * w1, y11 = acc[7] * w1;
										const float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
										float hl_s = (hl_od ? s1 : s0) + __shfl_xor_sync(0xffffffffu, hl_od ? s0 : s1, 4);
										hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 8);
										hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 16);
										if (8 < hl_lim) {
											hl_y0[32768] = y00; hl_y0[32776] = y10;
										}
										if (9 < hl_lim) {
											hl_y0[36864] = y01; hl_y0[36872] = y11;
										}
										if (g < 2 && 8 + g < hl_lim) atomicAdd(hl_q0 + 8 + g, hl_s);
									}
									case 1:
									{
										const float y00 = acc[0] * w0, y01 = acc[1] * w0;
										const float y10 = acc[2] * w1, y11 = acc[3] * w1;
										const float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
										float hl_s = (hl_od ? s1 : s0) + __shfl_xor_sync(0xffffffffu, hl_od ? s0 : s1, 4);
										hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 8);
										hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 16);
										if (0 < hl_lim) {
											hl_y0[0] = y00; hl_y0[8] = y10;
										}
										if (1 < hl_lim) {
											hl_y0[4096] = y01; hl_y0[4104] = y11;
										}
										if (g < 2 && 0 + g < hl_lim) atomicAdd(hl_q0 + 0 + g, hl_s);
									}
									case 0:
									break;
								}
							}
							if (ti.ph == 1) ++k1;
							ktile += 2;
#pragma unroll
							for (int i = 0; i < 32; ++i) acc[i] = 0.f;
						}
						if (++st == NSTAGES) { st = 0; fph ^= 1; }
					}
					if (kind == 0) continue;
				}
			}
			break;
		}
		hstart = kind == 1;
		if constexpr (R == 128) {
			bool waited = hstart;
			int khalf = 0;
			while (hstart) {
				const long long tc0 = gtime();
				if (!waited) mbar_wait(&full[st], fph);
				waited = false;
				const long long tc1 = gtime();
				const TileInfo ti = info[st];
				if (ti.ph == 0) break;
				const int KC = ti.KC & 0xFFFF;
				const int G = KC / 64, Gw = G >> 2;
				const uint32_t uoff = (uint32_t)(wgh * Gw * UNIT);
				const uint32_t coff = uoff + (uint32_t)(wi * 512 + lane * 16);
				const uint32_t scoff = uoff + (uint32_t)(2048 + wi * 64 + g * 8);
				const uint32_t aoff = (uint32_t)(G * UNIT + (wgh >> 1) * ti.n * 1040 + (lane & 7) * 1040 + (lane >> 3) * 16 + (wgh & 1) * Gw * 128);
				{
					const int row0 = (ti.rt * 4 + wi) * 16 + g;
					pre_gsc = __ldg(p.gsc2 + ti.e); pre_w0 = __ldg(p.normw + row0); pre_w1 = __ldg(p.normw + row0 + 8);
				}
#define TRP
				(void)tc0; (void)tc1;
				(void)scoff; (void)aoff;
				(void)coff;
				tile_run_c8<1, 4, 2064, NSTAGES, ZI>(acc, stages, full, empty, st, fph, ti.nch, 4, ccoff, cscoff, cshoff, (uint32_t)(G * UNIT + (wgh >> 1) * ti.n * 1040 + g * 1040 + t * 32 + (wgh & 1) * Gw * 128), sxr, lane TRP, soff, info);
#undef TRP
				{
					fold_acc<1, 4>(acc);
					const int howner = (wi + khalf) & 3;
					float4* hscr = reinterpret_cast<float4*>(scratch_h) + (size_t)wi * 3 * 32 + lane;
					if (ub_b(wgh != howner)) {
						if (khalf > 0) mbar_wait_ub(&scrfree_h[wi], (khalf - 1) & 1);
						hscr[(wgh - (wgh > howner ? 1 : 0)) * 32] = make_float4(acc[0], acc[1], acc[2], acc[3]);
						mbar_arrive(&pbar_h[wi]);
					} else {
						if (khalf > 0) mbar_wait(&scrfree_h[wi], (khalf - 1) & 1);
						mbar_wait(&pbar_h[wi], khalf & 1);
						float4 a4 = make_float4(acc[0], acc[1], acc[2], acc[3]);
#pragma unroll
						for (int qq = 0; qq < 4; ++qq) {
							if (qq == wgh) continue;
							const float4 v = hscr[(qq - (qq > wgh ? 1 : 0)) * 32];
							a4.x += v.x; a4.y += v.y; a4.z += v.z; a4.w += v.w;
						}
						__syncwarp();
						if (lane == 0) mbar_arrive(&scrfree_h[wi]);
						const int row0 = (ti.rt * 4 + wi) * 16 + g;
						const float w0 = pre_w0 * pre_gsc, w1 = pre_w1 * pre_gsc;
						{
							const bool hl_od = (g & 1) != 0;
							const int hl_lim = ti.n - 2 * t;
							float* const hl_y0 = p.Y + (size_t)(ti.pos_base + 2 * t) * HID + (row0);
							float* const hl_q0 = p.ssq + ti.pos_base + 2 * t;
							const float y00 = a4.x * w0, y01 = a4.y * w0;
							const float y10 = a4.z * w1, y11 = a4.w * w1;
							const float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
							float hl_s = (hl_od ? s1 : s0) + __shfl_xor_sync(0xffffffffu, hl_od ? s0 : s1, 4);
							hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 8);
							hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 16);
							if (0 < hl_lim) {
								hl_y0[0] = y00; hl_y0[8] = y10;
							}
							if (1 < hl_lim) {
								hl_y0[4096] = y01; hl_y0[4104] = y11;
							}
							if (g < 2 && 0 + g < hl_lim) atomicAdd(hl_q0 + 0 + g, hl_s);
						}
					}
					++khalf;
#pragma unroll
					for (int i = 0; i < 32; ++i) acc[i] = 0.f;
				}
			}
		}
		if (cw == 0 && lane == 0) {
			const int slot = k1 % RING;
			if (k1 >= RING) mbar_wait(&sigfree[slot], ((k1 / RING) - 1) & 1);
			sig_e[slot] = -1;
			mbar_arrive(&sigbar[slot]);
		}
		if (ZI || p.fin) {
			int pf_pos = -1;
			float pf_w = 0.f;
			if constexpr (R == 128) {
				if (tid == 0) DBG(4502, gtime());
				named_bar_sync(1, CW * 32);
				if (tid == 0) {
					__threadfence();
					atomicAdd(p.counters + C_SET * *par_s + C_DONE, 1);
				}
				if (lane == 0 && warp < 8 && (int)blockIdx.x < p.M) {
					const int tk = blockIdx.x;
					const int e = (p.ids[tk * 8 + warp] - ls_early) & 255;
					if (e < NLOC)
						pf_pos = S->offe[e] + __popc(S->bm[2 * e] & (!ZI && tk >= 32 ? 0xffffffffu : (1u << tk) - 1u))
							+ (!ZI && tk > 32 ? __popc(S->bm[2 * e + 1] & ((1u << (tk - 32)) - 1u)) : 0);
					pf_w = p.tw[tk * 8 + warp];
				}
				if (tid == 0 && (int)blockIdx.x < p.M) {
					while (ld_acquire(p.counters + C_SET * *par_s + C_DONE) < (int)gridDim.x) {}
				}
			} else {
				__threadfence();
				named_bar_sync(1, CW * 32);
				if constexpr (P > 1) {
					if (warp < 8 && (int)blockIdx.x < p.M) {
						const int tk = blockIdx.x;
						const int ls = p.ls_ptr ? p.ls_ptr[0] : p.ls_val;
						const int e = (p.ids[tk * 8 + warp] - ls) & 255;
						int f0 = 0, f1 = 0;
						if (e < NLOC) {
							for (int s2 = 0; s2 < 8; ++s2) {
								if (lane < tk) f0 |= ((p.ids[lane * 8 + s2] - ls) & 255) == e;
								if (lane + 32 < tk) f1 |= ((p.ids[(lane + 32) * 8 + s2] - ls) & 255) == e;
							}
						}
						const int cnt = __popc(__ballot_sync(0xffffffffu, f0)) + __popc(__ballot_sync(0xffffffffu, f1));
						if (lane == 0) { pf_pos = e < NLOC ? S->offe[e] + cnt : -1; pf_w = p.tw[tk * 8 + warp]; }
					}
				} else {
					if (!TKS && tid < 8 && (int)blockIdx.x < p.M && !p.bitmaps) {
						griddep_wait();
						pf_pos = p.pos_of_pair[blockIdx.x * 8 + tid];
						pf_w = p.tw[blockIdx.x * 8 + tid];
					}
				}
			}
			constexpr int FJ = 4;
			constexpr int FDK = 4;
			int* fpos = reinterpret_cast<int*>(stages + 1024);
			float* fwt4 = reinterpret_cast<float*>(stages + 1024 + 4 * 8 * (FJ + 1));
			int* fspl4 = reinterpret_cast<int*>(stages + 1024 + 8 * 8 * (FJ + 1));
			auto slotinfo = [&](int tk, int slot, int idx) {
				const uint32_t* bm = reinterpret_cast<const uint32_t*>(stages + NSTAGES * STAGE_BYTES);
				const int* pw = reinterpret_cast<const int*>(bm + 32 * 64);
				const int ls = p.ls_ptr ? p.ls_ptr[0] : p.ls_val;
				int pos = -1, spl = 0;
				float wgt = 0.f;
				if (tk < p.M) {
					const int pp = TKS ? __ldcg(p.pos_of_pair + tk * 8 + slot) : 0;
					const int e = TKS ? (pp < 0 ? 255 : (pp >> 16)) : ((p.ids[tk * 8 + slot] - ls) & 255);
					pos = e < NLOC ? S->offe[e] + (TKS ? (pp & 0xFFFF) : pw[e * 65 + (tk >> 5)] + __popc(bm[e * 64 + (tk >> 5)] & ((1u << (tk & 31)) - 1u))) : -1;
					wgt = p.tw[tk * 8 + slot];
					spl = (pos >= 0 && (MOE_SSQFIN || (p.split && ((S->splitmask >> e) & 1u)))) ? 1 : 0;
				}
				fpos[idx] = pos; fwt4[idx] = wgt; fspl4[idx] = spl;
			};
			int frk = blockIdx.x, fgs = gridDim.x, fpass = 1;
			if (P == 1 && p.bitmaps) {
				fgs = (int)gridDim.x > 2 * FDK ? (int)gridDim.x - FDK : (int)gridDim.x;
				if (tid == 0) {
					*reinterpret_cast<volatile int*>(stages) = atomicAdd(p.counters + C_SET * *par_s + C_DONE, 1);
				}
				named_bar_sync(1, CW * 32);
				frk = *reinterpret_cast<volatile int*>(stages);
				fpass = frk < fgs && frk < p.M && !(R == 256 && frk >= fgs - 48) ? 0 : 1;
			}
			if (P == 1 && p.bitmaps && tid < 8 * FJ) slotinfo(frk + (tid >> 3) * fgs, tid & 7, tid);
#pragma unroll 1
			for (;; fpass = 1) {
				const bool fdry = fpass == 0;
				if (!fdry) {
					if (R != 128 && tid == 0) {
						if (!(P == 1 && p.bitmaps)) {
							atomicAdd(p.counters + C_SET * *par_s + C_DONE, 1);
						}
						while (ld_acquire(p.counters + C_SET * *par_s + C_DONE) < (int)gridDim.x) {}
					}
					named_bar_sync(1, CW * 32);
					if (P == 1 && TKS && blockIdx.x == 0 && tid <= NLOC) p.counters[tid < NLOC ? C_TK + tid : 129] = 0;
					if (P == 1 && p.bitmaps) {
						const int hl_dn = max(fgs - 48, 1);
						const int np = S->ppad;
						const int nl = 64 * np;
						const char* xsb = reinterpret_cast<const char*>(p.xs);
						const char* inb = reinterpret_cast<const char*>(p.inter);
						for (int i = (R == 256 ? frk : (int)blockIdx.x) * (CW * 32) + tid; i < (R == 256 && frk >= hl_dn ? 0 : nl); i += (R == 256 ? hl_dn : (int)gridDim.x) * (CW * 32)) {
							const int jb = R == 256 ? (i & 63) : i / np, pos = R == 256 ? (i >> 6) : i - jb * np;
							const size_t off = sa_row(jb, pos, (size_t)p.pcap) * 2;
							size_t xoff = off;
							if (TKS) {
								int e = 0;
#pragma unroll
								for (int step = 16; step > 0; step >>= 1)
									if (e + step < NLOC && S->offe[e + step] <= pos) e += step;
								xoff = sa_row(jb, e * p.capx + (pos - S->offe[e]), (size_t)p.pcapx) * 2;
							}
							l2_discard_line(xsb + xoff);
							l2_discard_line(inb + off);
						}
						if (!TKS && p.pdl_x == 2) {
							const char* xb = reinterpret_cast<const char*>(p.x);
							const int nxl = p.M * (HID / 64);
							for (int i = (R == 256 ? frk : (int)blockIdx.x) * (CW * 32) + tid; i < (R == 256 && frk >= hl_dn ? 0 : nxl); i += (R == 256 ? hl_dn : (int)gridDim.x) * (CW * 32))
								l2_discard_line(xb + (size_t)i * 128);
						}
					}
					griddep_wait();
				}
				if (P == 1 && p.bitmaps) {
					float* fsc = reinterpret_cast<float*>(stages + 64);
					float* fred = reinterpret_cast<float*>(stages + 256);
					for (int j = 0;; ++j) {
						const int tk = frk + j * fgs;
						if (frk >= fgs || tk >= p.M) break;
						const int jj = j < FJ ? j : FJ;
						if (j >= FJ) {
							if (tid < 8) slotinfo(tk, tid, FJ * 8 + tid);
							named_bar_sync(1, CW * 32);
						}
						if (!fdry && j == 0 && tk + fgs < p.M) {
#pragma unroll
							for (int sl = 0; sl < 8; ++sl) {
								const int pos1 = fpos[8 + sl];
								if (pos1 >= 0) {
									const uint32_t sd = smem_u32(stages + 4096 + sl * (HID * 4)) + (uint32_t)tid * 32u;
									const float* src = p.Y + (size_t)pos1 * HID + tid * 8;
									asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd), "l"(src) : "memory");
									asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd + 16u), "l"(src + 4) : "memory");
								}
							}
							asm volatile("cp.async.commit_group;" ::: "memory");
						}
						const bool fsm = !fdry && j == 1;
						if (fsm) asm volatile("cp.async.wait_group 0;" ::: "memory");
						float4 v[16];
						int mypos = -1, myspl = 0;
						float qn = 0.f;
						if constexpr (R == 256) {
							{
								const int4 hp0 = *reinterpret_cast<const int4*>(fpos + jj * 8);
								const int4 hp1 = *reinterpret_cast<const int4*>(fpos + jj * 8 + 4);
								const int hpv[8] = {hp0.x, hp0.y, hp0.z, hp0.w, hp1.x, hp1.y, hp1.z, hp1.w};
								if (fsm) {
#pragma unroll
									for (int sl = 0; sl < 8; ++sl) {
										const uint32_t sd = smem_u32(stages + 4096 + sl * (HID * 4)) + (uint32_t)tid * 32u;
										float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
										asm volatile("{\n.reg .pred q;\nsetp.ge.s32 q, %8, 0;\n@q ld.shared.v4.f32 {%0,%1,%2,%3}, [%9];\n@q ld.shared.v4.f32 {%4,%5,%6,%7}, [%10];\n}\n"
											: "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w), "+f"(b.x), "+f"(b.y), "+f"(b.z), "+f"(b.w)
											: "r"(hpv[sl]), "r"(sd), "r"(sd + 16u) : "memory");
										v[2 * sl] = a; v[2 * sl + 1] = b;
									}
								} else {
#pragma unroll
									for (int sl = 0; sl < 8; ++sl) {
										const int pos = fdry ? -1 : hpv[sl];
										const float* yr = p.Y + (size_t)pos * HID + tid * 8;
										float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
										asm volatile("{\n.reg .pred q;\nsetp.ge.s32 q, %8, 0;\n@q ld.global.v4.f32 {%0,%1,%2,%3}, [%9];\n@q ld.global.v4.f32 {%4,%5,%6,%7}, [%9+16];\n}\n"
											: "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w), "+f"(b.x), "+f"(b.y), "+f"(b.z), "+f"(b.w)
											: "r"(pos), "l"(yr));
										v[2 * sl] = a; v[2 * sl + 1] = b;
									}
								}
							}
							if (tid < 8) {
								mypos = fdry ? -1 : fpos[jj * 8 + tid];
								myspl = fspl4[jj * 8 + tid];
								if (mypos >= 0 && !myspl) qn = p.ssq[mypos];
							}
							if constexpr (!TKS) {
								if (MOE_SSQFIN || p.split) {
									float hs[8];
#pragma unroll
									for (int sl = 0; sl < 8; ++sl) {
										const float4 a0 = v[2 * sl], a1 = v[2 * sl + 1];
										hs[sl] = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w + a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
									}
									const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
									float ht[4];
#pragma unroll
									for (int i = 0; i < 4; ++i) {
										const float kp = h4 ? hs[i + 4] : hs[i], sn = h4 ? hs[i] : hs[i + 4];
										ht[i] = kp + __shfl_xor_sync(0xffffffffu, sn, 16);
									}
									float hu[2];
#pragma unroll
									for (int i = 0; i < 2; ++i) {
										const float kp = h3 ? ht[i + 2] : ht[i], sn = h3 ? ht[i] : ht[i + 2];
										hu[i] = kp + __shfl_xor_sync(0xffffffffu, sn, 8);
									}
									float hw;
									{
										const float kp = h2 ? hu[1] : hu[0], sn = h2 ? hu[0] : hu[1];
										hw = kp + __shfl_xor_sync(0xffffffffu, sn, 4);
									}
									hw += __shfl_xor_sync(0xffffffffu, hw, 2);
									hw += __shfl_xor_sync(0xffffffffu, hw, 1);
									if ((lane & 3) == 0) fred[(lane >> 2) * 16 + warp] = hw;
								}
							} else {
								if (MOE_SSQFIN || p.split) {
									const int4 hq0 = *reinterpret_cast<const int4*>(fspl4 + jj * 8);
									const int4 hq1 = *reinterpret_cast<const int4*>(fspl4 + jj * 8 + 4);
									const int hqv[8] = {hq0.x, hq0.y, hq0.z, hq0.w, hq1.x, hq1.y, hq1.z, hq1.w};
									(void)hqv;
									float hs[8];
#pragma unroll
									for (int sl = 0; sl < 8; ++sl) {
										const float4 a0 = v[2 * sl], a1 = v[2 * sl + 1];
										hs[sl] = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w + a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
									}
									const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
									float ht[4];
#pragma unroll
									for (int i = 0; i < 4; ++i) {
										const float kp = h4 ? hs[i + 4] : hs[i], sn = h4 ? hs[i] : hs[i + 4];
										ht[i] = kp + __shfl_xor_sync(0xffffffffu, sn, 16);
									}
									float hu[2];
#pragma unroll
									for (int i = 0; i < 2; ++i) {
										const float kp = h3 ? ht[i + 2] : ht[i], sn = h3 ? ht[i] : ht[i + 2];
										hu[i] = kp + __shfl_xor_sync(0xffffffffu, sn, 8);
									}
									float hw;
									{
										const float kp = h2 ? hu[1] : hu[0], sn = h2 ? hu[0] : hu[1];
										hw = kp + __shfl_xor_sync(0xffffffffu, sn, 4);
									}
									hw += __shfl_xor_sync(0xffffffffu, hw, 2);
									hw += __shfl_xor_sync(0xffffffffu, hw, 1);
									if ((lane & 3) == 0) fred[(lane >> 2) * 16 + warp] = hw;

								}
							}
						} else {
#pragma unroll
							for (int sl = 0; sl < 8; ++sl) {
								const int pos = fdry ? -1 : fpos[jj * 8 + sl];
								if (pos >= 0 && fsm) {
									const uint32_t sd = smem_u32(stages + 4096 + sl * (HID * 4)) + (uint32_t)tid * 32u;
									const uint4 u0 = co_lds128(sd), u1 = co_lds128(sd + 16u);
									v[2 * sl] = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
									v[2 * sl + 1] = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
								} else if (pos >= 0) {
									const float4* yr = reinterpret_cast<const float4*>(p.Y + (size_t)pos * HID + tid * 8);
									v[2 * sl] = yr[0]; v[2 * sl + 1] = yr[1];
								} else {
									v[2 * sl] = make_float4(0.f, 0.f, 0.f, 0.f); v[2 * sl + 1] = v[2 * sl];
								}
							}
							if (tid < 8) {
								mypos = fdry ? -1 : fpos[jj * 8 + tid];
								myspl = fspl4[jj * 8 + tid];
								if (mypos >= 0 && !myspl) qn = p.ssq[mypos];
							}
							if (MOE_SSQFIN || p.split) {
#pragma unroll
								for (int sl = 0; sl < 8; ++sl) {
									if (fdry || fspl4[jj * 8 + sl]) {
										const float4 a0 = v[2 * sl], a1 = v[2 * sl + 1];
										float sq = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w + a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
#pragma unroll
										for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
										if (lane == 0) fred[sl * 16 + warp] = sq;
									}
								}
							}
						}
						named_bar_sync(1, CW * 32);
#pragma unroll
						for (int k = 0; k < 2; ++k) {
							const int li = tid + k * (CW * 32);
							const int dpos = fpos[jj * 8 + (li >> 7)];
							if (dpos >= 0 && !fdry) l2_discard_line(reinterpret_cast<const char*>(p.Y + (size_t)dpos * HID) + (li & 127) * 128);
						}
						if (tid < 8) {
							float q = qn;
							if (myspl) {
								q = 0.f;
#pragma unroll
								for (int w = 0; w < 16; ++w) q += fred[tid * 16 + w];
							}
							fsc[tid] = mypos >= 0 ? fwt4[jj * 8 + tid] * rsqrtf(q * (1.f / HID) + 1e-8f) : 0.f;
							if (mypos >= 0) p.ssq[mypos] = 0.f;
						}
						named_bar_sync(1, CW * 32);
						float a[8];
#pragma unroll
						for (int i = 0; i < 8; ++i) a[i] = 0.f;
#pragma unroll
						for (int sl = 0; sl < 8; ++sl) {
							const float cc = fsc[sl];
							const float4 a0 = v[2 * sl], a1 = v[2 * sl + 1];
							a[0] += cc * a0.x; a[1] += cc * a0.y; a[2] += cc * a0.z; a[3] += cc * a0.w;
							a[4] += cc * a1.x; a[5] += cc * a1.y; a[6] += cc * a1.z; a[7] += cc * a1.w;
						}
						uint32_t o[4];
#pragma unroll
						for (int i = 0; i < 4; ++i) {
							__nv_bfloat162 h = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
							o[i] = *reinterpret_cast<uint32_t*>(&h);
						}
						if (fdry) break;
						if (p.pdl_x == 2)
							st_v4_hint_w(p.out + (size_t)tk * HID + tid * 8, make_uint4(o[0], o[1], o[2], o[3]), policy_evict_last_w());
						else
							*reinterpret_cast<uint4*>(p.out + (size_t)tk * HID + tid * 8) = make_uint4(o[0], o[1], o[2], o[3]);
					}
				} else {
					int* fsp = reinterpret_cast<int*>(stages);
					float* fsc = reinterpret_cast<float*>(stages + 64);
					for (int tk = blockIdx.x; tk < p.M; tk += ZI ? p.M : gridDim.x) {
						const bool mine = P > 1 ? (lane == 0 && warp < 8) : (tid < 8);
						const int slot = P > 1 ? warp : tid;
						if (mine) {
							int pos;
							float wgt;
							if (P == 1 && p.bitmaps) {
								const uint32_t* bm = reinterpret_cast<const uint32_t*>(stages + NSTAGES * STAGE_BYTES);
								const int* pw = reinterpret_cast<const int*>(bm + 32 * 64);
								const int ls = p.ls_ptr ? p.ls_ptr[0] : p.ls_val;
								const int pp = TKS ? __ldcg(p.pos_of_pair + tk * 8 + slot) : 0;
								const int e = TKS ? (pp < 0 ? 255 : (pp >> 16)) : ((p.ids[tk * 8 + slot] - ls) & 255);
								pos = e < NLOC ? S->offe[e] + (TKS ? (pp & 0xFFFF) : pw[e * 65 + (tk >> 5)] + __popc(bm[e * 64 + (tk >> 5)] & ((1u << (tk & 31)) - 1u))) : -1;
								wgt = p.tw[tk * 8 + slot];
							} else {
								pos = tk == (int)blockIdx.x ? pf_pos : p.pos_of_pair[tk * 8 + slot];
								wgt = tk == (int)blockIdx.x ? pf_w : p.tw[tk * 8 + slot];
							}
							fsp[slot] = pos;
							fsc[slot] = pos >= 0 ? wgt * rsqrtf(p.ssq[pos] * (1.f / HID) + 1e-8f) : 0.f;
						}
						named_bar_sync(1, CW * 32);
						float a[8];
#pragma unroll
						for (int i = 0; i < 8; ++i) a[i] = 0.f;
						for (int sl = 0; sl < 8; ++sl) {
							const int pos = fsp[sl];
							if (pos < 0) continue;
							const float cc = fsc[sl];
							const float4* yr = reinterpret_cast<const float4*>(p.Y + (size_t)pos * HID + tid * 8);
							const float4 v0 = yr[0], v1 = yr[1];
							a[0] += cc * v0.x; a[1] += cc * v0.y; a[2] += cc * v0.z; a[3] += cc * v0.w;
							a[4] += cc * v1.x; a[5] += cc * v1.y; a[6] += cc * v1.z; a[7] += cc * v1.w;
						}
						uint32_t o[4];
#pragma unroll
						for (int i = 0; i < 4; ++i) {
							__nv_bfloat162 h = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
							o[i] = *reinterpret_cast<uint32_t*>(&h);
						}
						*reinterpret_cast<uint4*>(p.out + (size_t)tk * HID + tid * 8) = make_uint4(o[0], o[1], o[2], o[3]);
						named_bar_sync(1, CW * 32);
						if (tid < 8 && fsp[tid] >= 0) p.ssq[fsp[tid]] = 0.f;
						named_bar_sync(1, CW * 32);
					}
				}
				if (!fdry) break;
			}
		}
	} else if (warp == CW + 1) {
		if (ZI || (p.pdl_x == 1 && !p.ids_flag) || (P == 1 && TKS)) griddep_wait();
		{
			int* oc = p.counters + C_SET * (*par_s ^ 1);
			oc[lane] = 0; oc[lane + 32] = 0;
		}
		if constexpr (R == 128) {
			if (ZI || p.pdl_x) griddep_wait();
			const int nexp = S->nexp, G0 = (int)gridDim.x;
			int gb = 0;
			for (int k = 0; k < nexp; ++k) {
				const int ck = S->cnt[k];
				int r = ((int)blockIdx.x - gb) % G0;
				if (r < 0) r += G0;
				for (; r < ck; r += G0) {
					const int ex = S->e[k];
					const unsigned b0 = S->bm[2 * ex], b1 = S->bm[2 * ex + 1];
					const int c0n = __popc(b0);
					const int tk = ZI || r < c0n ? (int)__fns(b0, 0, r + 1) : 32 + (int)__fns(b1, 0, r - c0n + 1);
					const int tgx = ZI ? 0 : r / NT, j = r - tgx * NT, nx = min(NT, ck - tgx * NT);
					const uint4* xsrc = reinterpret_cast<const uint4*>(p.x + (size_t)tk * HID);
					uint4 v[16];
#pragma unroll
					for (int i = 0; i < 16; ++i) v[i] = __ldg(xsrc + lane + 32 * i);
					__nv_bfloat16* xdst = p.xs + (size_t)(S->off[k] + tgx * NT) * IKB_ROW + j * 520;
#pragma unroll
					for (int i = 0; i < 16; ++i) {
						const int q = lane + 32 * i;
						*reinterpret_cast<uint4*>(xdst + (size_t)(q >> 6) * nx * 520 + (q & 63) * 8) = v[i];
					}
				}
				gb += ck;
			}
			__threadfence();
			__syncwarp();
			if (lane == 0) atomicAdd(cs + C_GATHER, 1);
		}
		if (lane == 0) {
			if (!ZI && p.ids_flag && atomicAdd(cs + C_FSEEN, 1) == (int)gridDim.x - 1) *p.ids_flag = 0;
			for (int k = 0;; ++k) {
				const int slot = k % RING;
				mbar_wait(&sigbar[slot], (k / RING) & 1);
				const int e = sig_e[slot];
				if (e < 0) break;
				const long long ts0 = gtime();
				__threadfence();
				const long long ts1 = gtime();
				fence_proxy_async_global();
				atomicAdd(cs + C_G1 + (e & 255), R == 64 ? 1 << (8 * (e >> 8)) : 1);
				mbar_arrive(&sigfree[slot]);
				if (k < 64) { DBG(DBG_SIG + 4 * k + 0, ts0); DBG(DBG_SIG + 4 * k + 1, ts1); DBG(DBG_SIG + 4 * k + 2, gtime()); DBG(DBG_SIG + 4 * k + 3, e); }
			}
		}
	} else if (R != 128 || warp == CW) {
		const uint64_t pol = policy_evict_first();
		int st = 0;
		uint32_t eph = 1;
		const int n1 = S->n1;
		int nsp = 0;
		if constexpr (R == 128) nsp = min(p.hsplit, S->pad1);
		const int ntotal = S->ntotal + nsp;
		const int hfirst = S->ntotal - nsp;
		const int n2u = P == 1 ? S->n2u : 0, nh = P == 1 ? S->nh : 0;
		constexpr bool nt1 = R == 128;
		auto decode = [&](int ticket, int& ph, int& e, int& rt, int& n, int& nall, int& pos_base, int& KC, int& tok, int& tgo, int& c0, int& cend, int& split) {
			int half = -1;
			if (nsp > 0 && ticket >= hfirst) { half = (ticket - hfirst) & 1; ticket = hfirst + ((ticket - hfirst) >> 1); }
			ph = ticket < n1 ? 1 : 2;
			int loc = ph == 1 ? ticket : ticket - n1;
			if (R == 128 && ZI && ph == 1) loc = (loc & 1) ? n1 - 1 - (loc >> 1) : (loc >> 1);
			if (R == 256 && ph == 1) loc = (loc & 1) ? n1 - 1 - (loc >> 1) : (loc >> 1);
			int part = 0, nparts = 1;
			split = 0;
			if (P == 1 && ph == 2 && loc >= n2u) {
				int u = loc - n2u;
				if (u < 2 * nh) { part = u & 1; nparts = 2; loc = n2u + (u >> 1); }
				else { u -= 2 * nh; part = u & 3; nparts = 4; loc = n2u + nh + (u >> 2); }
				split = 1;
			}
			if (R == 256 && ph == 2 && !split) loc = (loc & 1) ? n2u - 1 - (loc >> 1) : (loc >> 1);
			if (R == 64 && ph == 1 && S->nexp == 2 && S->n1 == S->nexp * (2 * HID / R)) {
				const int b2 = (S->nexp - 2) * (2 * HID / R);
				if (loc >= b2) { const int r = loc - b2; loc = b2 + ((r >> 5) & 1) * (2 * HID / R) + 32 * (r >> 6) + (r & 31); }
			}
			int tg = 0, gsz = NT;
			if constexpr (nt1) {
				static_assert(R != 128 || (2 * HID / R == 64 && HID / R == 32), "ticket shift");
				const int ls = ph == 1 ? 6 : 5;
				const int k = loc >> ls;
				rt = loc & ((1 << ls) - 1);
				e = S->e[k];
				n = S->cnt[k];
				pos_base = S->off[k];
			} else {
				const int* tp = ph == 1 ? S->t1 : S->t2;
				int k = 0;
				if constexpr (P == 1) {
#pragma unroll
					for (int step = 16; step > 0; step >>= 1)
						if (tp[k + step] <= loc) k += step;
				} else {
					if constexpr (R == 128) {
#pragma unroll
						for (int step = 16; step > 0; step >>= 1)
							if (tp[k + step] <= loc) k += step;
					} else {
						while (tp[k + 1] <= loc) ++k;
					}
				}
				loc -= tp[k];
				e = S->e[k];
				const int ntg = S->ntg[k];
				rt = loc / ntg;
				tg = loc - rt * ntg;
				gsz = (P == 1 && ntg >= 2) ? ((S->cnt[k] + ntg - 1) / ntg + 7) & ~7 : NT;
				n = min(gsz, S->cnt[k] - tg * gsz);
				pos_base = S->off[k] + tg * gsz;
			}
			nall = (n + 7) & ~7;
			static_assert(R != 128 || (2 * 16 * UNIT > STAGE_BYTES && 2 * 8 * UNIT + NT * 1040 <= STAGE_BYTES &&
				16 * UNIT + 8 * 2064 <= STAGE_BYTES), "128-row KC constants (= choose_kc)");
			KC = R == 128 ? 512 : R == 256 ? 256 : choose_kc<R, STAGE_BYTES>(nall);
			if (half >= 0) { rt = rt * 2 + half; KC = (R == 128 ? 1024 : choose_kc<64, STAGE_BYTES>(nall)) | 0x10000; }
			else if (RINGB > 0 && nall > 16) KC |= 0x20000;
			tgo = P == 1 ? tg * gsz : tg;
			tok = -1;
			if constexpr (P == 1) {
				const int nchf = HID >> (31 - __clz(KC));
				const int lnp = 31 - __clz(nparts);
				c0 = (part * nchf) >> lnp;
				cend = c0 + (nchf >> lnp);
			} else {
				c0 = 0; cend = 0; (void)part;
			}
		};
		auto tokens = [&](int e, int tg, int n) -> int {
			int tok = 0;
			const unsigned b0 = S->bm[2 * e], b1 = S->bm[2 * e + 1];
			const int r = tg * NT + lane, c0n = __popc(b0);
			if (lane < n) tok = ZI || r < c0n ? (int)__fns(b0, 0, r + 1) : 32 + (int)__fns(b1, 0, r - c0n + 1);
			return tok;
		};
		bool gathered = P == 1 && TKS;
		bool xwaited = false;
		bool dep_next = false;
		int pdep = 0;
		int ticket = blockIdx.x;
		int ph = 0, e = 0, rt = 0, n = 0, nall = 0, pos_base = 0, KC = 0, tok = -1, tg = 0, c0 = 0, cend = 0, split = 0;
		constexpr bool DEDUP = R == 128;
		int dticket = ticket;
		if (!DEDUP && ticket < ntotal) decode(ticket, ph, e, rt, n, nall, pos_base, KC, tok, tg, c0, cend, split);
		if constexpr (P == 1) mbar_wait(gbar, 0);
		int wo = 0, ro1 = 0, re1 = 0, ro2 = 0, re2 = 0, ro3 = 0, re3 = 0, sidx = 0;
		int tk1v;
		asm volatile("mov.u32 %0, %%laneid;" : "=r"(tk1v));
		tk1v = 1 + (tk1v >> 5);
		uint64_t pd_polu = pol;
		if constexpr (R == 128 && RINGB > 0 && PD_U) pd_polu = (uint64_t)__shfl_sync(0xffffffffu, (unsigned long long)pol, 0);
		while (true) {
			if constexpr (DEDUP) {
				if (dticket < ntotal) decode(dticket, ph, e, rt, n, nall, pos_base, KC, tok, tg, c0, cend, split);
				ticket = dticket;
			}
			if (ticket >= ntotal) break;
			const int hf = R == 128 ? (RINGB > 0 ? (KC >> 16) & 1 : KC >> 16) : 0;
			const int KCt = R == 128 ? KC & 0xFFFF : KC;
			const int nbt = hf ? 1 : NB;
			const int nch = P == 1 ? cend : (R == 128 ? HID >> (9 + hf) : HID / KCt);
			const int cb = P == 1 ? c0 : 0;
			const int G = KCt / 64;
			const uint8_t* wbase = (ph == 1 ? p.w1 : p.w2) + (R == 256 ? (size_t)e * (ph == 1 ? RB1 : RB2) * 64 * UNIT + (size_t)rt * 16 * UNIT : ((size_t)e * (ph == 1 ? RB1 : RB2) + (size_t)rt * nbt) * 64 * UNIT);
			const size_t wcst = (size_t)(ph == 1 ? 32 : 16) * 16 * UNIT;
			const uint8_t* wpb = (ph == 1 ? p.w1 : p.w2) + ((size_t)e * (ph == 1 ? RB1 : RB2) + (size_t)(hf ? (rt & ~1) : rt * 2)) * 64 * UNIT;
			const __nv_bfloat16* abuf = ph == 1 ? p.xs : p.inter;
			const bool xfirst = R == 128 && ticket == (int)blockIdx.x;
			bool dep_ok = ph == 1 ? ((P > 1 && (R != 128 || xfirst)) || gathered) : dep_next;
			int cdm = 0;
			const uint32_t wbytes = R == 128 ? 16 * UNIT : nbt * G * UNIT;
			const int kcl = R == 128 ? 512 : KCt;
			const uint32_t abytes = P > 1 ? ((ph == 2 || !xfirst) && R == 128 ? n * (KCt / kcl) * (2 * kcl + 16) : n * KCt * 2) : G * nall * 128;
			const int pitch = 2 * KCt + 16;
			int nticket = 0, depv = 0x7fffffff;
			int nph = 0, ne = 0, nrt = 0, nn = 0, nnall = 0, npos = 0, nKC = 0, ntok = -1, ntg = 0, nc0 = 0, ncend = 0, nsplit = 0;
			int xp2 = 0, npt = 0;
			if constexpr (P == 1) {
				if ((p.xm2[ph - 1][e] >> rt) & 1u) {
					const int xb2 = (ph == 1 ? e * 32 : 1024 + e * 16) + rt;
					xp2 = __ldg(p.xi2 + xb2);
					int xe2 = __ldg(p.xi2 + xb2 + 1);
					while (xp2 < xe2 && (__ldg(p.xi2 + 1537 + xp2) & 15) < cb) ++xp2;
					while (xe2 > xp2 && (__ldg(p.xi2 + 1537 + xe2 - 1) & 15) >= nch) --xe2;
					npt = xe2 - xp2;
				}
			}
			const int ncl = nch + npt;
			if constexpr (R == 128 && RINGB > 0) {
				constexpr int SLOT = RINGB / NSTAGES;
				const bool pd_x1 = ph == 1 && xfirst;
				const bool pd_r16 = PD_R && p.M <= 16;
				if (pd_r16 && max((int)wbytes + max(nall * pitch, (int)abytes), SLOT) != SLOT) __trap();
				const uint8_t* pd_w = (&p.w1)[ph - 1] + (size_t)e * (ph == 1 ? RB1 / 2 : RB2 / 2) * 8 * SC8_GST + (size_t)(hf ? rt >> 1 : rt) * SC8_GST + (hf ? (size_t)(rt & 1) * SC8_HC : (size_t)0);
				const __nv_bfloat16* pd_as = (&p.xs)[ph - 1] + (size_t)pos_base * IKB_ROW;
				size_t pd_ast = (size_t)(KCt / kcl) * n * (kcl + 8);
				uint32_t pd_wb = wbytes, pd_ab = abytes;
				int pd_hf = hf | ((ph - 1) << 1);
				const uint64_t pd_pol = pd_polu;
				if constexpr (PD_U) {
					pd_w = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(pd_w), 0));
					pd_as = reinterpret_cast<const __nv_bfloat16*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(pd_as), 0));
					pd_ast = (size_t)__shfl_sync(0xffffffffu, (uint32_t)pd_ast, 0);
					pd_ab = __shfl_sync(0xffffffffu, pd_ab, 0);
					pd_hf = __shfl_sync(0xffffffffu, pd_hf, 0);
				}
				const size_t pd_cst = (size_t)((pd_hf >> 1) ? RB2 / 2 : RB1 / 2) * SC8_GST;
				pd_hf &= 1;
				const size_t pd_wst = pd_hf ? (size_t)2 * pd_cst : pd_cst;
				size_t pd_h2 = pd_cst;
				int xp = 0, xe = 0, xcd = 0, nch1 = nch - 1;
				if ((p.xm8[ph - 1][e] >> (ph == 1 ? (hf ? rt >> 2 : rt >> 1) : (hf ? rt >> 1 : rt))) & 1u) {
					const int xb = (ph == 1 ? e * RB1 : NLOC * RB1 + e * RB2) + (hf ? rt : 2 * rt);
					xp = __ldg(p.xi + xb); xe = __ldg(p.xi + xb + (hf ? 1 : 2));
				}
				const int nst_t = nch + xe - xp;
				int pd_nch = nst_t;
				bool pd_slow = !dep_ok || ((ZI || p.pdl_x) && !xwaited) || pd_x1;
				for (int c = cb; c <= nch1; ++c) {
					if (c == max(nch - 2, 0) && lane == 0) nticket = (int)gridDim.x + atomicAdd(cs + C_WORK, tk1v);
					mbar_wait(&empty[st], eph);
					int soffs;
					if (pd_r16) {
						soffs = st * SLOT;
					} else {
						const int need = max((int)wbytes + max(nall * pitch, (int)abytes), SLOT);
						const int beg = wo + need <= RINGB ? wo : 0, end = beg + need;
						int lag = 0;
						if (ro3 < end && beg < re3) lag = 3;
						if (ro2 < end && beg < re2) lag = 2;
						if (ro1 < end && beg < re1) lag = 1;
						if (lag) { const int j = sidx - lag; mbar_wait(&empty[j % NSTAGES], (j / NSTAGES) & 1); }
						ro3 = ro2; re3 = re2; ro2 = ro1; re2 = re1; ro1 = beg; re1 = end;
						wo = end; ++sidx;
						soffs = beg;
					}
					const int pd_st = PD_U ? __shfl_sync(0xffffffffu, st, 0) : st;
					const int pd_so = PD_U ? (pd_r16 ? pd_st * SLOT : __shfl_sync(0xffffffffu, soffs, 0)) : soffs;
					const uint32_t sb = smem_u32(stages) + (uint32_t)pd_so;
					const uint32_t fb = smem_u32(full) + 8u * (uint32_t)pd_st;
					if constexpr (!PD_O) {
						if (lane == 0) {
							TileInfo ti;
							ti.ph = ph; ti.e = e; ti.pos_base = pos_base; ti.n = n; ti.rt = rt; ti.KC = KC; ti.c = c; ti.nch = pd_nch;
							info[st] = ti;
							soff[2 * st] = soffs;
							mbar_expect_tx(&full[st], (uint32_t)SC8_STAGE + abytes);
						}
						__syncwarp();
					}
					if constexpr (PD_U) {
						if (pd_elect()) {
							if (!pd_hf) {
								bulk_g2s_hint(sb, pd_w, SC8_STAGE, fb, pd_pol);
							} else {
								bulk_g2s_hint(sb, pd_w, SC8_HC, fb, pd_pol);
								bulk_g2s_hint(sb + SC8_HC, pd_w + pd_h2, SC8_HC, fb, pd_pol);
							}
						}
					} else {
						const uint8_t* ws = PD_A ? pd_w : wpb + (hf ? (size_t)((2 * c) * 2 + (rt & 1)) * 8 * UNIT : (size_t)c * 16 * UNIT);
						if (!hf) {
							if (lane == 0) bulk_g2s_hint(sb, ws, 16 * UNIT, fb, pol);
						} else if (lane < 2) {
							bulk_g2s_hint(sb + lane * 8 * UNIT, ws + (size_t)lane * 16 * UNIT, 8 * UNIT, fb, pol);
						}
					}
					if (!PD_A || pd_slow) {
						if (!dep_ok) {
							if (lane == 0) {
								if (ph == 1) {
									while (ld_acquire(cs + C_GATHER) < (int)gridDim.x) {}
								} else {
									const int target = S->g1target[e];
									while (ld_acquire(cs + C_G1 + e) < target) {}
								}
							}
							__syncwarp();
							fence_proxy_async_global();
							dep_ok = true;
							if (ph == 1) gathered = true;
						}
						if (pd_x1 && c == 0 && __shfl_sync(0xffffffffu, tok, 0) < 0) tok = tokens(e, tg, n);
						if ((ZI || p.pdl_x) && !xwaited) { griddep_wait(); xwaited = true; }
						if (pd_x1) {
							if (lane < n) bulk_g2s(sb + wbytes + lane * pitch, p.x + (size_t)tok * HID + (size_t)(c + xcd) * KCt, KCt * 2, fb);
						} else if (lane == 0) {
							bulk_g2s(sb + wbytes, PD_A ? pd_as : (ph == 1 ? p.xs : p.inter) + (size_t)pos_base * IKB_ROW + (size_t)c * (KCt / kcl) * n * (kcl + 8),
								abytes, fb);
						}
						pd_slow = pd_x1;
					} else if constexpr (PD_U) {
						if (pd_elect()) bulk_g2s(sb + pd_wb, pd_as, pd_ab, fb);
					} else {
						if (lane == 0) bulk_g2s(sb + wbytes, pd_as, abytes, fb);
					}
					if constexpr (PD_A) { pd_w += pd_wst; pd_as += pd_ast; }
					if constexpr (PD_O) {
						if (lane == 0) {
							TileInfo ti;
							ti.ph = ph; ti.e = e; ti.pos_base = pos_base; ti.n = n; ti.rt = rt; ti.KC = KC; ti.c = c; ti.nch = nch;
							info[st] = ti;
							soff[2 * st] = soffs;
							mbar_expect_tx(&full[st], wbytes + abytes);
						}
					}
					if (++st == NSTAGES) { st = 0; eph ^= 1; }
					if (c == nch1) {
						if (xp < xe) {
							const uint32_t xr = (uint32_t)__ldg(p.xi + SC8_XREC + xp);
							const int xc = xr & 7, xwn = xr >> 4;
							pd_w = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(p.xw + (size_t)(3 + 4 * xp) * SC8_HC - (pd_hf ? (size_t)(xc & 1) * SC8_GST : (size_t)((xr >> 3) & 1) * SC8_HC)), 0));
							pd_as = reinterpret_cast<const __nv_bfloat16*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>((ph == 1 ? p.xs : p.inter) + (size_t)pos_base * IKB_ROW + (size_t)(pd_hf ? xc >> 1 : xc) * pd_ast), 0));
							pd_h2 = SC8_GST;
							pd_nch = (pd_nch & 0x03FFFFFF) | (int)((uint32_t)xwn << 26);
							xcd = (pd_hf ? xc >> 1 : xc) - c - 1;
							++xp; ++nch1;
						} else {
							nticket = __shfl_sync(0xffffffffu, nticket, 0);
							dep_next = false;
							depv = 0x7fffffff;
							pdep = 0;
							dticket = nticket;
						}
					}
				}
			} else {
				int tl_nl = 0;
				const uint8_t* tl_w = nullptr;
				const __nv_bfloat16* tl_a = nullptr;
				size_t tl_ast = 0;
				uint32_t tl_ab = 0u, tl_wb = 0u;
				uint64_t tl_pol = pol;
				if constexpr (P == 1) {
					const bool tl_xsp = ph == 1 && TKS;
					const size_t tl_pcl = tl_xsp ? (size_t)p.pcapx : (size_t)p.pcap;
					const int tl_pbl = tl_xsp ? e * p.capx + tg : pos_base;
					tl_nl = min(nch, 16);
					tl_w = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(wbase + (size_t)cb * wcst), 0));
					tl_a = reinterpret_cast<const __nv_bfloat16*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(abuf + sa_row(cb * G, tl_pbl, tl_pcl)), 0));
					tl_ast = (size_t)__shfl_sync(0xffffffffu, (unsigned long long)((tl_pcl >> 3) * 2048), 0);
					tl_ab = __shfl_sync(0xffffffffu, (uint32_t)(G * nall * 128), 0);
					tl_wb = __shfl_sync(0xffffffffu, wbytes, 0);
					tl_pol = (uint64_t)__shfl_sync(0xffffffffu, (unsigned long long)pol, 0);
				}
				for (int c = cb; c < ncl; ++c) {
					if (R == 64 && ph == 2) dep_ok = (cdm >> ((c * KCt) >> 10)) & 1;
					if (c == (P == 1 ? max(ncl - 3, cb) : max(nch - 2, 0)) && lane == 0) nticket = R == 64 ? ticket + (int)gridDim.x : (int)gridDim.x + atomicAdd(cs + C_WORK, 1);
					const long long tq0 = gtime();
					mbar_wait(&empty[st], eph);
					const long long tq1 = gtime();
					int soffs = st * STAGE_BYTES;
					if constexpr (RINGB > 0) {
						const int need = max((int)wbytes + max(nall * pitch, (int)abytes), RINGB / NSTAGES);
						const int beg = wo + need <= RINGB ? wo : 0, end = beg + need;
						int lag = 0;
						if (ro3 < end && beg < re3) lag = 3;
						if (ro2 < end && beg < re2) lag = 2;
						if (ro1 < end && beg < re1) lag = 1;
						if (lag) { const int j = sidx - lag; mbar_wait(&empty[j % NSTAGES], (j / NSTAGES) & 1); }
						ro3 = ro2; re3 = re2; ro2 = ro1; re2 = re1; ro1 = beg; re1 = end;
						wo = end; ++sidx;
						soffs = beg;
					}
					uint8_t* sbase = stages + soffs;
					const uint32_t sb = smem_u32(sbase);
					const uint32_t xr2 = (P == 1 && c >= nch) ? (uint32_t)__ldg(p.xi2 + 1537 + xp2 + c - nch) : (uint32_t)c;
					const bool tl_f = P == 1 && c < tl_nl;
					const int tl_st = P == 1 ? __shfl_sync(0xffffffffu, st, 0) : st;
					const uint32_t tl_sb = smem_u32(stages) + (uint32_t)tl_st * (uint32_t)STAGE_BYTES, tl_fb = smem_u32(full) + 8u * (uint32_t)tl_st;
					if (lane == 0) {
						if (!tl_f || c == cb) {
							TileInfo ti;
							ti.ph = ph; ti.e = e; ti.pos_base = pos_base; ti.n = n; ti.rt = rt; ti.KC = KC; ti.c = c; ti.nch = P == 1 ? (c >= nch ? (int)((xr2 >> 4) << 26) : nch | (cb << 8) | (split << 16) | (npt << 24)) : nch;
							info[st] = ti;
						}
						if constexpr (RINGB > 0) soff[2 * st] = soffs;
						mbar_expect_tx(&full[st], (P == 1 ? (uint32_t)SC8_STAGE : wbytes) + abytes);
					}
					__syncwarp();
					const uint32_t fb = smem_u32(&full[st]);
					if constexpr (R == 128) {
						if (!hf) {
							if (lane == 0) bulk_g2s_hint(sb, wpb + (size_t)c * 16 * UNIT, 16 * UNIT, fb, pol);
						} else if (lane < 2) {
							bulk_g2s_hint(sb + lane * 8 * UNIT, wpb + ((size_t)(2 * c + lane) * 2 + (rt & 1)) * 8 * UNIT, 8 * UNIT, fb, pol);
						}
					} else {
						static_assert(P != 1 || (4 * 8 * UNIT > STAGE_BYTES && 4 * 4 * UNIT + 4 * NT * 128 <= STAGE_BYTES),
							"A2-RP: every 256-row tile has KC = 256 (16 units per stage)");
						if constexpr (P == 1) {
							if (tl_f) { if (pd_elect()) bulk_g2s_hint(tl_sb, tl_w, SC8_STAGE, tl_fb, tl_pol); }
							else if (lane == 0) bulk_g2s_hint(sb, c >= nch ? p.xw2 + (size_t)(xp2 + c - nch) * SC8_STAGE : wbase + (size_t)c * wcst, SC8_STAGE, fb, pol);
						} else {
							if (lane < nbt) bulk_g2s_hint(sb + lane * G * UNIT, wbase + ((size_t)lane * 64 + (size_t)c * G) * UNIT, G * UNIT, fb, pol);
						}
					}
					long long tdep = 0;
					if (!dep_ok) {
						const long long td0 = gtime();
						if (lane == 0) {
							if (ph == 1) {
								while (ld_acquire(cs + C_GATHER) < (int)gridDim.x) {}
							} else if (R == 64) {
								const int tq = S->g1target[e] >> 2, sh = 8 * ((c * KCt) >> 10);
								int v = pdep;
								if (((v >> sh) & 255) < tq) while ((((v = ld_acquire(cs + C_G1 + e)) >> sh) & 255) < tq) {}
								cdm = (int)((v & 255) >= tq) | ((int)(((v >> 8) & 255) >= tq) << 1) | ((int)(((v >> 16) & 255) >= tq) << 2) | ((int)(((v >> 24) & 255) >= tq) << 3);
							} else {
								const int target = S->g1target[e];
								while (ld_acquire(cs + C_G1 + e) < target) {}
							}
						}
						__syncwarp();
						if (R == 64 && ph == 2) cdm = __shfl_sync(0xffffffffu, cdm, 0);
						fence_proxy_async_global();
						dep_ok = true;
						if (ph == 1) gathered = true;
						tdep = gtime() - td0;
						if (lane == 0 && ph == 2 && dbg_n < 2000) DBG(DBG_SIG + 256 + (dbg_n & 127), gtime());
					}
					if constexpr (P > 1) {
						if ((R != 128 || xfirst) && ph == 1 && c == 0 && __shfl_sync(0xffffffffu, tok, 0) < 0) tok = tokens(e, tg, n);
						if (p.pdl_x && !xwaited) { griddep_wait(); xwaited = true; if (R == 64 && p.pn) mbar_wait(gbar, 0); }
						if (R != 128 || (ph == 1 && xfirst)) {
							if (lane < n) {
								const __nv_bfloat16* src = ph == 1 ? ((R == 64 && p.pn) ? p.pn_x + (size_t)blockIdx.x * HID : p.x + (size_t)tok * HID) : p.inter + (size_t)(pos_base + lane) * HID;
								bulk_g2s(sb + wbytes + lane * pitch, src + (size_t)c * KCt, KCt * 2, fb);
							}
						} else if (lane == 0) {
							bulk_g2s(sb + wbytes, (ph == 1 ? p.xs : p.inter) + (size_t)pos_base * IKB_ROW + (size_t)c * (KCt / kcl) * n * (kcl + 8), abytes, fb);
						}
					} else {
						static_assert(P != 1 || (4 * 8 * UNIT > STAGE_BYTES && 4 * 4 * UNIT + 4 * NT * 128 <= STAGE_BYTES),
							"A1-SA: every 256-row stage is one 256-wide chunk (KC = 256, G = 4)");
						if (tl_f) {
							if (pd_elect()) bulk_g2s(tl_sb + tl_wb, tl_a, tl_ab, tl_fb);
							tl_w += wcst; tl_a += tl_ast;
						} else if (lane == 0) {
							const bool xsp = ph == 1 && TKS;
							const size_t pcl = xsp ? (size_t)p.pcapx : (size_t)p.pcap;
							const int pbl = xsp ? e * p.capx + tg : pos_base;
							bulk_g2s(sb + wbytes, abuf + sa_row((int)(xr2 & 15u) * G, pbl, pcl), G * nall * 128, fb);
						}
					}
					if (lane == 0 && dbg_n < 2000) {
						DBG(DBG_PROD + 4 * dbg_n + 0, tq0); DBG(DBG_PROD + 4 * dbg_n + 1, tq1); DBG(DBG_PROD + 4 * dbg_n + 2, gtime());
						++dbg_n;
					}
					if (++st == NSTAGES) { st = 0; eph ^= 1; }
					if (c == (P == 1 ? max(ncl - 2, cb) : nch - 1)) {
						nticket = __shfl_sync(0xffffffffu, nticket, 0);
						dep_next = false;
						depv = 0x7fffffff;
						pdep = 0;
						if (DEDUP) dticket = nticket;
						else if (nticket < ntotal) {
							decode(nticket, nph, ne, nrt, nn, nnall, npos, nKC, ntok, ntg, nc0, ncend, nsplit);
							if (P > 1 && R != 128 && nph == 1) ntok = tokens(ne, ntg, nn);
							if (P == 1 && nph == 2 && lane == 0) depv = ld_acquire(cs + C_G1 + ne);
							if (R == 64 && nph == 2 && lane == 0) pdep = ld_acquire(cs + C_G1 + ne);
						}
					}
					if (P == 1 && c == ncl - 1 && nticket < ntotal && nph == 2) {
						if (lane == 0) {
							const int target = S->g1target[ne];
							if (depv < target)
								while (ld_acquire(cs + C_G1 + ne) < target) {}
						}
						__syncwarp();
						fence_proxy_async_global();
						dep_next = true;
					}
				}
			}
			if constexpr (!DEDUP) {
				ticket = nticket;
				ph = nph; e = ne; rt = nrt; n = nn; nall = nnall; pos_base = npos; KC = nKC; tok = ntok; tg = ntg; c0 = nc0; cend = ncend; split = nsplit;
			}
		}
		mbar_wait(&empty[st], eph);
		if (lane == 0) {
			info[st].ph = 0;
			mbar_arrive(&full[st]);
		}
	}
	if (warp == 0 && lane == 0) DBG(1, dbg_n);
	__syncthreads();
	if (tid == 0) { DBG(DBG_PROD - 2, gtime()); DBG(DBG_PROD - 4, clock64()); }
	if (tid == 0) griddep_wait();
}

// Post-expert norm and weighted sum over the 8 chosen experts of each token, BF16 output.
__global__ void __launch_bounds__(256) finalize_kernel(const float* __restrict__ Y, float* __restrict__ ssq,
	const int* __restrict__ pos_of_pair, const float* __restrict__ tw,
	__nv_bfloat16* __restrict__ out, int M, long long* dbgr) {
	griddep_wait();
	const int tkn = blockIdx.x;
	__shared__ float sc[8];
	__shared__ int sp[8];
	if (threadIdx.x < 8) {
		const int pos = pos_of_pair[tkn * 8 + threadIdx.x];
		sp[threadIdx.x] = pos;
		sc[threadIdx.x] = pos >= 0 ? tw[tkn * 8 + threadIdx.x] * rsqrtf(ssq[pos] * (1.f / HID) + 1e-8f) : 0.f;
	}
	__syncthreads();
	float a[16];
#pragma unroll
	for (int i = 0; i < 16; ++i) a[i] = 0.f;
	for (int sl = 0; sl < 8; ++sl) {
		const int pos = sp[sl];
		if (pos < 0) continue;
		const float c = sc[sl];
		const float4* yr = reinterpret_cast<const float4*>(Y + (size_t)pos * HID + threadIdx.x * 16);
#pragma unroll
		for (int q = 0; q < 4; ++q) {
			const float4 v = yr[q];
			a[4 * q + 0] += c * v.x; a[4 * q + 1] += c * v.y; a[4 * q + 2] += c * v.z; a[4 * q + 3] += c * v.w;
		}
	}
	uint32_t o[8];
#pragma unroll
	for (int i = 0; i < 8; ++i) {
		__nv_bfloat162 h = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
		o[i] = *reinterpret_cast<uint32_t*>(&h);
	}
	uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tkn * HID + threadIdx.x * 16);
	dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
	dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
	__syncthreads();
	if (threadIdx.x < 8 && sp[threadIdx.x] >= 0) ssq[sp[threadIdx.x]] = 0.f;
}

}
using namespace moe;
constexpr int S_R = 64, S_NT = 16, S_STAGE = 53504, S_NS = 4;
constexpr int S_SMEM = HDR_BYTES + S_NS * S_STAGE + (S_R / 16) * 4 * (S_NT / 8) * 32 * 16;
constexpr int M_R = 128, M_NT = 32, M_STAGE = 70144, M_RINGB = S_NS * S_STAGE;
constexpr int M_SMEM = HDR_BYTES + M_RINGB + (M_R / 16) * 1 * 2 * 32 * 16 + 4 * 3 * 32 * 16;
static_assert(M_SMEM <= 232448, "mid smem");
constexpr int HSPLIT_DEFAULT = MOE_HSPLIT_DEFAULT;
constexpr int MID_MIN_TOKENS = MOE_MID_MIN;
constexpr int L_R = 256, L_NT = 64, L_STAGE = 69632, L_NS = 3;
constexpr int L_SMEM = 1024 + HDR_BYTES + L_NS * L_STAGE + 32 * 64 * 4 + 32 * 65 * 4 + CW * 128;
static_assert(L_SMEM - CW * 128 == COOP_OFF_L, "coop scratch offset (256-row)");
static_assert(L_SMEM <= 232448, "large smem");
static_assert(4096 + 8 * 4096 * 4 <= 3 * 69632, "mz fp: token-1 staging inside the ring");
constexpr int LARGE_MIN_TOKENS = 33;
static int g_num_sms = 0;

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor ls_t, int64_t ls_val,
	torch::Tensor w1, torch::Tensor w2, torch::Tensor gsc1, torch::Tensor gsc2, torch::Tensor normw,
	torch::Tensor sched, torch::Tensor counters, torch::Tensor ssq,
	torch::Tensor pos_of_pair, torch::Tensor sorted_tok, torch::Tensor xs, torch::Tensor inter,
	torch::Tensor Y, torch::Tensor out, torch::Tensor dbg, int64_t phases, torch::Tensor ids_flag,
	torch::Tensor pn_acc, torch::Tensor pn_g, torch::Tensor pn_x, torch::Tensor xi, torch::Tensor xw, torch::Tensor xm8, torch::Tensor xi2, torch::Tensor xw2, torch::Tensor xm2) {
	const int M = x.size(0);
	cudaStream_t stream = at::cuda::getCurrentCUDAStream();
	TORCH_CHECK(counters.numel() >= C_TOTAL, "moe counters: need ", C_TOTAL, " ints");
	auto ksmall = main_kernel<S_R, S_NT, S_STAGE, S_NS>;
	auto klarge = main_kernel<L_R, L_NT, L_STAGE, L_NS>;
	auto klarget = main_kernel<L_R, L_NT, L_STAGE, L_NS, 0, 1>;
	auto kmid = main_kernel<M_R, M_NT, M_STAGE, S_NS, M_RINGB>;
	auto kmidz = main_kernel<M_R, M_NT, M_STAGE, S_NS, M_RINGB, 0, 1>;
	if (g_num_sms == 0) {
		int dev;
		cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, dev);
		const cudaError_t e0 = cudaFuncSetAttribute(ksmall, cudaFuncAttributeMaxDynamicSharedMemorySize, S_SMEM);
		const cudaError_t e1 = cudaFuncSetAttribute(kmid, cudaFuncAttributeMaxDynamicSharedMemorySize, M_SMEM);
		const cudaError_t e1z = cudaFuncSetAttribute(kmidz, cudaFuncAttributeMaxDynamicSharedMemorySize, M_SMEM);
		TORCH_CHECK(e1z == cudaSuccess, "moe mid zi smem attribute: ", cudaGetErrorString(e1z));
		const cudaError_t e2 = cudaFuncSetAttribute(klarge, cudaFuncAttributeMaxDynamicSharedMemorySize, L_SMEM);
		const cudaError_t e2t = cudaFuncSetAttribute(klarget, cudaFuncAttributeMaxDynamicSharedMemorySize, L_SMEM);
		TORCH_CHECK(e2t == cudaSuccess, "moe tks smem attribute: ", cudaGetErrorString(e2t));
		TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess && e2 == cudaSuccess, "moe smem attributes: ",
			cudaGetErrorString(e0), " ", cudaGetErrorString(e1), " ", cudaGetErrorString(e2));
	}
	const bool large = M >= LARGE_MIN_TOKENS;
	const bool mid = !large && M >= MID_MIN_TOKENS;
	TORCH_CHECK(large || mid || M < 8, "kqs: the 64-row kernel takes <= 7 tokens");
	TORCH_CHECK(w1.dim() == (large ? 6 : 4) && w2.dim() == (large ? 6 : 4),
		"A2-RP: large calls take w1rp / w2rp (6-d), small / mid calls w1 / w2 (4-d)");
	const int R = large ? L_R : (mid ? M_R : S_R), NT = large ? L_NT : (mid ? M_NT : S_NT);
	const int* ls_ptr = ls_t.numel() > 0 ? ls_t.data_ptr<int>() : nullptr;
	const bool bitmaps = M <= 2048;
	const bool did_route = (phases & 1) && ((phases & 6) != 6 || (large && !bitmaps));
	if (did_route)
		route_kernel<<<1, 1024, 0, stream>>>(ids.data_ptr<int>(), M, ls_ptr, (int)ls_val, R, NT,
			pos_of_pair.data_ptr<int>(), sorted_tok.data_ptr<int>(),
			reinterpret_cast<Sched*>(sched.data_ptr<int>()),
			dbg.numel() > 0 ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) + (size_t)g_num_sms * 16384 : nullptr);
	if (!(phases & 6)) return;
	MainParams p;
	p.w1 = w1.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>();
	p.xi = xi.data_ptr<int>(); p.xw = xw.data_ptr<uint8_t>();
	TORCH_CHECK(xm8.numel() == 64, "sc8: 2 x 32 tile masks");
	memcpy(p.xm8, xm8.data_ptr<int>(), sizeof(p.xm8));
	p.xi2 = xi2.data_ptr<int>(); p.xw2 = xw2.data_ptr<uint8_t>();
	TORCH_CHECK(xm2.numel() == 64, "sp: 2 x 32 tile masks");
	memcpy(p.xm2, xm2.data_ptr<int>(), sizeof(p.xm2));
	p.gsc1 = gsc1.data_ptr<float>(); p.gsc2 = gsc2.data_ptr<float>(); p.normw = normw.data_ptr<float>();
	p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
	p.sorted_tok = sorted_tok.data_ptr<int>();
	p.sched = reinterpret_cast<const Sched*>(sched.data_ptr<int>());
	p.xs = reinterpret_cast<__nv_bfloat16*>(xs.data_ptr<at::BFloat16>());
	p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
	p.Y = Y.data_ptr<float>();
	p.ssq = ssq.data_ptr<float>();
	p.counters = counters.data_ptr<int>();
	p.dbg = dbg.numel() > 0 ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
	p.pcap = (int)Y.size(0);
	p.ids = ids.data_ptr<int>();
	p.ls_ptr = ls_ptr;
	p.ls_val = (int)ls_val;
	p.M = M;
	p.tw = tw.data_ptr<float>();
	p.pos_of_pair = pos_of_pair.data_ptr<int>();
	p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
	p.fin = (phases & 4) ? 1 : 0;
	p.pdl_x = (phases & 8) ? ((phases & 32) ? 2 : 1) : 0;
	p.bitmaps = bitmaps ? 1 : 0;
	p.ids_flag = ids_flag.numel() > 0 ? ids_flag.data_ptr<int>() : nullptr;
	p.pn = (phases & 128) ? 1 : 0;
	TORCH_CHECK(!p.pn || (M == 1 && !large && !mid && (phases & 8) && ids_flag.numel() >= 16 && pn_acc.numel() >= 10 * HID &&
		pn_g.numel() >= HID && pn_x.numel() >= (int64_t)g_num_sms * HID), "moe pn: M == 1 small config, K1 buffers");
	p.pn_acc = p.pn ? pn_acc.data_ptr<float>() : nullptr;
	p.pn_g = p.pn ? pn_g.data_ptr<float>() : nullptr;
	p.pn_x = p.pn ? reinterpret_cast<__nv_bfloat16*>(pn_x.data_ptr<at::BFloat16>()) : nullptr;
	p.m16 = 16u;
	p.hsplit = mid ? (HSPLIT_DEFAULT < 0 ? g_num_sms : HSPLIT_DEFAULT) : 0;
	TORCH_CHECK(!mid || xs.numel() >= Y.size(0) * (int64_t)IKB_ROW, "moe xg: xs must hold Y.size(0) k-blocked rows");
	p.split = (large && bitmaps && (phases & 6) == 6 && (phases & 16)) ? 1 : 0;
	p.splitq = (int)((phases >> 8) & 255);
	p.splith = (int)((phases >> 16) & 255);
	p.tks = ((phases & 64) && large && bitmaps && (phases & 6) == 6) ? 1 : 0;
	p.capx = (M + 7) & ~7;
	p.pcapx = (int)xs.size(1);
	TORCH_CHECK(!large || (p.pcap % 8 == 0 && (!p.tks || p.pcapx % 8 == 0)),
		"A1-SA: stage-major activations need pcap / pcapx multiples of 8");
	TORCH_CHECK(!(phases & 64) || p.tks, "moe tks: large config, M <= 2048, main + finalize only");
	TORCH_CHECK(!p.tks || (xs.size(1) >= 32 * (int64_t)p.capx && M <= 65535 && counters.numel() >= 192),
		"moe tks: xs expert regions / counters");
	TORCH_CHECK(!(phases & 2) || !mid || M <= 16 || ((phases & 14) == 14 && !(phases & 224) && !p.ids_flag && g_num_sms >= M), "moe kmidz: main + finalize + PDL");
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(large && ((phases >> 24) & 255) ? (int)((phases >> 24) & 255) : g_num_sms);
	cfg.blockDim = dim3((!large && mid) ? PQ_NT : NTHREADS);
	cfg.dynamicSmemBytes = large ? L_SMEM : (mid ? M_SMEM : S_SMEM);
	cfg.stream = stream;
	cfg.attrs = attr;
	cfg.numAttrs = (did_route || (phases & 8)) ? 1 : 0;
	if (phases & 2) {
		const cudaError_t e = cudaLaunchKernelEx(&cfg, large ? (p.tks ? klarget : klarge) : (mid ? (M > 16 ? kmidz : kmid) : ksmall), p);
		TORCH_CHECK(e == cudaSuccess, "moe main launch: ", cudaGetErrorString(e));
	}
	if (!(phases & 4) || (phases & 2)) return;
	cudaLaunchConfig_t cfg2 = {};
	cfg2.gridDim = dim3(M);
	cfg2.blockDim = dim3(256);
	cfg2.dynamicSmemBytes = 0;
	cfg2.stream = stream;
	cfg2.attrs = attr;
	cfg2.numAttrs = 1;
	const cudaError_t ef = cudaLaunchKernelEx(&cfg2, finalize_kernel, (const float*)Y.data_ptr<float>(), ssq.data_ptr<float>(),
		(const int*)pos_of_pair.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
		reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M,
		dbg.numel() > 0 ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) + (size_t)g_num_sms * 16384 : (long long*)nullptr);
	TORCH_CHECK(ef == cudaSuccess, "moe finalize launch: ", cudaGetErrorString(ef));
}

__global__ void bc_pack_codes(uint8_t* data, int64_t n) {
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	uint32_t* p = reinterpret_cast<uint32_t*>(data) + (i >> 8) * 576 + (i & 255) * 2;
	const uint32_t a = p[0], b = p[1];
	const uint32_t x = ((a & 0x70207000u) >> 12) ^ (a & 0x1900190u) ^ ((a & 0xe040e04u) << 1) ^ ((a & 0x30003u) << 5) ^ ((a & 0x80008u) << 10) ^ ((a & 0x20u) << 20) ^ ((b & 0x80000u) >> 12) ^ ((b & 0x100000u) >> 6) ^ ((b & 0x10000u) >> 1) ^ ((b & 0x400040u) << 2) ^ ((b & 0x8u) << 20) ^ ((b & 0x10u) << 26) ^ ((b & 0x1u) << 31), y = (a & 0x80408040u) ^ ((a & 0x20002u) << 5) ^ ((b & 0x80000000u) >> 30) ^ ((b & 0xe000000u) >> 23) ^ ((b & 0x20000u) >> 17) ^ ((b & 0x70200000u) >> 16) ^ ((b & 0x80000u) >> 12) ^ ((b & 0x10000u) >> 1) ^ ((b & 0x1c081c0u) << 2) ^ ((b & 0x40e04u) << 9) ^ ((b & 0x2u) << 15) ^ ((b & 0x7020u) << 16) ^ ((b & 0x8u) << 20) ^ ((b & 0x1u) << 31);
	p[0] = x; p[1] = y;
}

void bc_repack(torch::Tensor k) {
	const int64_t n = k.numel() / 2304 * 256;
	if (n) bc_pack_codes<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(k.data_ptr<uint8_t>(), n);
}
""".replace("@@WGMMA_SPECS@@", _moe_wgmma_specs())
MOE_CPP = r"""
void bc_repack(torch::Tensor k);

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor ls_t, int64_t ls_val,
	torch::Tensor w1, torch::Tensor w2, torch::Tensor gsc1, torch::Tensor gsc2, torch::Tensor normw,
	torch::Tensor sched, torch::Tensor counters, torch::Tensor ssq,
	torch::Tensor pos_of_pair, torch::Tensor sorted_tok, torch::Tensor xs, torch::Tensor inter,
	torch::Tensor Y, torch::Tensor out, torch::Tensor dbg, int64_t phases, torch::Tensor ids_flag,
	torch::Tensor pn_acc, torch::Tensor pn_g, torch::Tensor pn_x, torch::Tensor xi, torch::Tensor xw, torch::Tensor xm8, torch::Tensor xi2, torch::Tensor xw2, torch::Tensor xm2);
"""

_MOE_EXT = None
GRID_OVERRIDE = 0
MOE_EXT_NAME = "layer_moe_b10a_1a8f2af2_epas_h8tq_hvpdau_b10j_l_b10m_b10o_x32slLyerou_rm1102_par1102_room1102_tlpl_pqio_besp_kn2527dc_tr2_cgw2301_cgta_c7ge2rs_bp2w_ql2_qu2_tx3_x3v_h3_z3"
MOE_EXT_FLAGS = ["-DMT_SMX=128", "-DMOE_MID_MIN=8", "-DMOE_HSPLIT_DEFAULT=66", "-DMOE_DISCARD=1", "-DMOE_OUTEL=1", "-DMOE_XDISC=1"]

def _moe_ext():
	global _MOE_EXT
	if _MOE_EXT is None:
		_MOE_EXT = load_inline(
			name=MOE_EXT_NAME,
			cpp_sources=MOE_CPP + _MRM_CPP,
			cuda_sources=MOE_CUDA + "\n" + _MRM_CUDA,
			functions=["moe_forward", "mt_layer", "bc_repack"],
			extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "--use_fast_math"] + MOE_EXT_FLAGS,
			verbose=False,
		)
	return _MOE_EXT

HID = 4096
NLOC = 32
SSQ_CAP = 8 * 8192 + 256
LARGE_MIN = 33
SPLIT_Q = 16
SPLIT_H = 48

# Encodes expert block scales as E5M3 bytes, with sign and zero masks.
def _scales_e5m3(sf):
	v = sf.float()
	if torch.isnan(v).any() or torch.isinf(v).any():
		raise ValueError("non-finite block scale")
	neg = v < 0
	a = v.abs()
	zero = a == 0
	m, ex = torch.frexp(a)
	e5 = (ex - 1 + 22).to(torch.int32)
	frac = (m * 2 - 1) * 8
	m3 = frac.round().to(torch.int32)
	nz = ~zero
	if not bool((frac[nz] == m3[nz].float()).all()):
		raise ValueError("block scale not representable")
	if not bool(((e5[nz] >= 1) & (e5[nz] <= 30)).all()):
		raise ValueError("block scale out of range")
	b = torch.where(zero, torch.zeros_like(e5), (e5 << 3) | m3)
	return b.to(torch.uint8), neg, zero

_PLACE = {
	0: ((15, 8, 7, 6), (31, 24, 23, 22)),
	1: ((18, 11, 10, 9), (2, 27, 26, 25)),
	2: ((21, 14, 13, 12), (5, 30, 29, 28)),
	3: ((3, 1, 0, 4), (19, 17, 16, 20)),
}

def _place(code, reg, half):
	ps, pe1, pe0, pm = _PLACE[reg][half]
	return ((((code >> 3) & 1) << ps) | (((code >> 2) & 1) << pe1) | (((code >> 1) & 1) << pe0)
		| ((code & 1) << pm))

def _wpair(t):
	b = t.shape[0]
	return t.reshape(b // 2, 2, 8, 8, t.shape[2]).permute(0, 2, 1, 3, 4).reshape(t.shape).contiguous()

# Repacks one expert's 4-bit weights and block scales into the stage layout main_kernel reads.
def _pack_one_kp2(w, sf, gemm1):
	rows = w.shape[0]
	sb, neg, zero = _scales_e5m3(sf)
	lo = w & 0xF
	hi = w >> 4
	codes = torch.stack((lo, hi), -1).reshape(rows, HID)
	negk = neg.repeat_interleave(16, dim=1)
	zerok = zero.repeat_interleave(16, dim=1)
	codes = torch.where(negk, codes ^ 8, codes)
	codes = torch.where(zerok, torch.zeros_like(codes), codes)
	if gemm1:
		half = rows // 2
		codes = torch.cat((codes[:half].reshape(half // 8, 8, HID), codes[half:].reshape(half // 8, 8, HID)), 1).reshape(rows, HID)
		sb = torch.cat((sb[:half].reshape(half // 8, 8, HID // 16), sb[half:].reshape(half // 8, 8, HID // 16)), 1).reshape(rows, HID // 16)
	c_ = torch.arange(64, device=w.device)
	perm = 16 * ((c_ >> 1) & 3) + 4 * (c_ >> 4) + 2 * ((c_ >> 3) & 1) + (c_ & 1)
	codes = codes.reshape(rows, HID // 64, 64)[:, :, perm].reshape(rows // 16, 16, HID)
	S = codes.shape[0]
	c = codes.reshape(S, 2, 8, 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 1, 5, 7).reshape(S, 64, 32, 4, 8).to(torch.int64)
	word = (_place(c[..., 0], 0, 0) | _place(c[..., 1], 0, 1)
		| _place(c[..., 4], 1, 0) | _place(c[..., 5], 1, 1)
		| _place(c[..., 2], 2, 0) | _place(c[..., 3], 2, 1)
		| _place(c[..., 6], 3, 0) | _place(c[..., 7], 3, 1))
	word = torch.where(word >= 2 ** 31, word - 2 ** 32, word)
	word = word.to(torch.int32).contiguous().view(torch.uint8).reshape(S, 64, 512)
	sc = sb.reshape(S // 4, 4, 2, 8, 16, 4, 4).permute(0, 4, 1, 3, 6, 5, 2).reshape(S // 4, 64, 256)
	wc = word.reshape(S // 4, 4, 64, 512).permute(0, 2, 1, 3).reshape(S // 4, 64, 2048)
	return torch.cat((wc, sc), 2).contiguous()

def _kq_pi(device):
	f = torch.arange(HID, device=device)
	c = f & 63
	return (f & ~63) | (16 * ((c >> 1) & 3) + 4 * (c >> 4) + 2 * ((c >> 3) & 1) + (c & 1))

def _kq_pr(state, T):
	return state["dense"]["pr_kq"]

def _kq_g(state, T):
	return state["pre_expert_g_kq"]

SC8_LO = 216
SC8_FORCE = 0
SC8_HC = 17792

# Scale layouts for expert stages: blocks outside the main scale range go to exception tables.
def _sc8_stage(k):
	nq = k.shape[0]
	f = ((k[..., 2048:].reshape(nq, 8, 2, 8, 32, 8).to(torch.int64) + 0x6E8) & 31)
	pair = f[..., 0::2] | (f[..., 1::2] << 16)
	own = pair[..., 0] | (pair[..., 1] << 5) | (pair[..., 2] << 10)
	own = ((own << 4) | (own >> 28)) & 0xFFFFFFFF
	sh = torch.zeros((nq, 8, 2, 3, 32), dtype=torch.int64, device=k.device)
	for w in range(8):
		sh[:, :, :, w // 3] |= pair[:, :, :, w, :, 3] << (5 * (w % 3))
	words = torch.cat((own, sh), 3)
	words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous()
	return torch.cat((k[..., :2048].reshape(nq, 8, 2, 16384), words.view(torch.uint8).reshape(nq, 8, 2, SC8_HC - 16384)), 3).reshape(nq, 8, 2 * SC8_HC).contiguous()

def _sc8_expert(w, sf, gemm1, base, recs):
	sb, _, zero = _scales_e5m3(sf)
	wn = (sb.to(torch.int32) + 0x6E8) >> 5
	bad = ((wn != 62) | (sb.to(torch.int32) < SC8_LO)) & ~zero
	nq = w.shape[0] // 128
	su = sf.view(torch.uint8)
	def tiles(m):
		return _wpair(_pack_one_kp2(w, torch.where(m, su, torch.zeros_like(su)).view(sf.dtype), gemm1)).reshape(nq, 8, 2, 8, 2304)
	main = _sc8_stage(tiles(~bad))
	if bool(bad.any()):
		for v in wn[bad].unique().tolist():
			kx = tiles(bad & (wn == v))
			st = _sc8_stage(kx)
			nz = (kx[..., :2048] != 0).flatten(3).any(3)
			for q, c, h in nz.nonzero().tolist():
				recs.append((base + 2 * q + h, c, h, v, st[q, c, h * SC8_HC:(h + 1) * SC8_HC].clone()))
	return main

def _sc8_tables(recs, dev):
	recs.sort(key=lambda r: r[:4])
	n = len(recs)
	xi = torch.zeros(6145 + n, dtype=torch.int64)
	for r in recs:
		xi[r[0] + 1] += 1
	xi[:6145] = xi[:6145].cumsum(0)
	xw = torch.zeros(((4 * n + 6) * SC8_HC,), dtype=torch.uint8, device=dev)
	xm8 = torch.zeros(64, dtype=torch.int64)
	for i, r in enumerate(recs):
		xi[6145 + i] = r[1] | (r[2] << 3) | (r[3] << 4)
		xw[(3 + 4 * i) * SC8_HC:(4 + 4 * i) * SC8_HC] = r[4]
		b = r[0]
		if b < 32 * 128:
			xm8[b // 128] |= 1 << ((b % 128) // 4)
		else:
			b -= 32 * 128
			xm8[32 + b // 64] |= 1 << ((b % 64) // 2)
	return xi.to(torch.int32).to(dev).contiguous(), xw, torch.where(xm8 >= 2 ** 31, xm8 - 2 ** 32, xm8).to(torch.int32)

SP_LO = 216

def _sp_stage(k):
	_moe_ext().bc_repack(k)
	sh0 = k.shape[:-2]
	k = k.reshape(-1, 16, 2304)
	nq = k.shape[0]
	f = (k[..., 2048:].reshape(nq, 16, 32, 8).to(torch.int64) + 0x6E8) & 31
	pair = f[..., 0::2] | (f[..., 1::2] << 16)
	own = pair[..., 0] | (pair[..., 1] << 5) | (pair[..., 2] << 10)
	own = ((own << 4) | (own >> 28)) & 0xFFFFFFFF
	sh = torch.zeros((nq, 6, 32), dtype=torch.int64, device=k.device)
	blocks = []
	for w in range(16):
		sh[:, w // 3] |= pair[:, w, :, 3] << (5 * (w % 3))
	for g in range(6):
		blocks.append(sh[:, g])
		for w in range(3 * g, min(3 * g + 3, 16)):
			blocks.append(own[:, w])
	words = torch.stack(blocks, 1)
	words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous()
	return torch.cat((k[..., :2048].reshape(nq, 32768), words.view(torch.uint8).reshape(nq, 2816)), 1).reshape(*sh0, 35584).contiguous()

def _sp_expert(w, sf, gemm1, base, recs):
	sb, _, zero = _scales_e5m3(sf)
	si = sb.to(torch.int32)
	wn = (si + 0x6E8) >> 5
	bad = ((wn != 62) | (si < SP_LO)) & ~zero
	nt = w.shape[0] // 256
	su = sf.view(torch.uint8)
	def tiles(m):
		k = _pack_one_kp2(w, torch.where(m, su, torch.zeros_like(su)).view(sf.dtype), gemm1)
		return k.view(nt, 4, 16, 4, 2304).permute(2, 0, 1, 3, 4).reshape(16, nt, 16, 2304).contiguous()
	main = _sp_stage(tiles(~bad))
	if bool(bad.any()):
		for v in wn[bad].unique().tolist():
			kx = tiles(bad & (wn == v))
			st = _sp_stage(kx)
			nz = (kx[..., :2048] != 0).flatten(2).any(2)
			for c, t in nz.nonzero().tolist():
				recs.append((base + t, c, v, st[c, t].clone()))
	return main

def _sp_tables(recs, dev):
	recs.sort(key=lambda r: r[:3])
	n = len(recs)
	xi = torch.zeros(1537 + n, dtype=torch.int64)
	for r in recs:
		xi[r[0] + 1] += 1
	xi[:1537] = xi[:1537].cumsum(0)
	xw = torch.zeros(((n + 1) * 35584,), dtype=torch.uint8, device=dev)
	xm = torch.zeros(64, dtype=torch.int64)
	for i, r in enumerate(recs):
		xi[1537 + i] = r[1] | (r[2] << 4)
		xw[i * 35584:(i + 1) * 35584] = r[3]
		b = r[0]
		if b < 1024:
			xm[b // 32] |= 1 << (b % 32)
		else:
			b -= 1024
			xm[32 + b // 16] |= 1 << (b % 16)
	return xi.to(torch.int32).to(dev).contiguous(), xw, torch.where(xm >= 2 ** 31, xm - 2 ** 32, xm).to(torch.int32)

# Packs all local experts for the MoE kernels.
def prepare_experts(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
	assert w13.shape[0] == NLOC and w2.shape[0] == NLOC
	dev = w13.device
	w1p = torch.empty((NLOC, 128, 64, 2304), dtype=torch.uint8, device=dev)
	w2k = torch.empty((NLOC, 64, 64, 2304), dtype=torch.uint8, device=dev)
	w1kq = torch.empty((NLOC, 128, 64, 2304), dtype=torch.uint8, device=dev)
	w2kq = torch.empty((NLOC, 64, 64, 2304), dtype=torch.uint8, device=dev)
	pi = _kq_pi(dev)
	pi2 = torch.cat((pi, pi + HID))
	w1mid = torch.empty((NLOC, 128, 64, 2304), dtype=torch.uint8, device=dev)
	w2mid = torch.empty((NLOC, 64, 64, 2304), dtype=torch.uint8, device=dev)
	for e in range(NLOC):
		k1 = _pack_one_kp2(w13[e], w13_sf[e], True)
		w1p[e].copy_(k1)
		w1mid[e].copy_(_wpair(k1))
		k2 = _pack_one_kp2(w2[e], w2_sf[e], False)
		w2k[e].copy_(k2)
		w2mid[e].copy_(_wpair(k2))
		w2kq[e].copy_(k2)
		sfr = w13_sf[e].view(torch.uint8)[pi2].view(w13_sf.dtype)
		w1kq[e].copy_(_pack_one_kp2(w13[e][pi2], sfr, True))
	w1kq = w1kq.view(NLOC, 32, 4, 16, 4, 2304).permute(0, 3, 1, 2, 4, 5).contiguous()
	w2kq = w2kq.view(NLOC, 16, 4, 16, 4, 2304).permute(0, 3, 1, 2, 4, 5).contiguous()
	spr = []
	for e in range(NLOC):
		sfr = w13_sf[e].view(torch.uint8)[pi2].view(w13_sf.dtype)
		w1kq.view(NLOC, 16, 32, 36864)[e, :, :, :35584].copy_(_sp_expert(w13[e][pi2], sfr, True, e * 32, spr))
		w2kq.view(NLOC, 16, 16, 36864)[e, :, :, :35584].copy_(_sp_expert(w2[e], w2_sf[e], False, 1024 + e * 16, spr))
	xi2, xw2, xm2 = _sp_tables(spr, dev)
	w1m = torch.zeros((NLOC, 64, 8, 35584), dtype=torch.uint8, device=dev)
	w2m = torch.zeros((NLOC, 32, 8, 35584), dtype=torch.uint8, device=dev)
	sc8r = []
	for e in range(NLOC):
		w1m[e, :, :, :2 * SC8_HC].copy_(_sc8_expert(w13[e], w13_sf[e], True, e * 128, sc8r))
		w2m[e, :, :, :2 * SC8_HC].copy_(_sc8_expert(w2[e], w2_sf[e], False, NLOC * 128 + e * 64, sc8r))
	xi, xw, xm8 = _sc8_tables(sc8r, dev)
	w1m = w1m.permute(0, 2, 1, 3).contiguous()
	w2m = w2m.permute(0, 2, 1, 3).contiguous()
	del w1mid, w2mid
	state = {
		"w1m": w1m, "w2m": w2m, "xi": xi, "xw": xw, "xm8": xm8, "xi2": xi2, "xw2": xw2, "xm2": xm2,
		"gsc1c": (w13_gs.float() * 1024.0).contiguous(), "gsc2c": (w2_gs.float() * 1024.0).contiguous(),
		"w1": w1p, "w1kq": w1kq, "w2kq": w2kq, "w2_kpm": w2k,
		"gsc1": (w13_gs.float() * 128.0).contiguous(),
		"gsc2": (w2_gs.float() * 128.0).contiguous(),
		"normw": (1.0 + post_norm_w.float()).contiguous(),
		"sched": torch.zeros(256, dtype=torch.int32, device=dev),
		"counters": torch.zeros(192, dtype=torch.int32, device=dev),
		"ssq": torch.zeros(SSQ_CAP, dtype=torch.float32, device=dev),
		"no_ls": torch.empty(0, dtype=torch.int32, device=dev),
		"dbg": torch.empty(0, dtype=torch.int64, device=dev),
	}
	_moe_ext()
	torch.cuda.synchronize()
	return state

# Scratch buffers for one MoE launch.
def moe_buffers(M, state, dev, tks=False):
	P8 = M * 8
	pcap = P8 + 256
	if pcap > state["ssq"].numel():
		state["ssq"] = torch.zeros(pcap, dtype=torch.float32, device=dev)
	return {"pos_of_pair": torch.empty(P8, dtype=torch.int32, device=dev),
		"sorted_tok": torch.empty(pcap, dtype=torch.int32, device=dev),
		"xs": torch.empty((64, 32 * ((M + 7) // 8 * 8) if tks else pcap, 66 if 8 <= M < LARGE_MIN else 64), dtype=torch.bfloat16, device=dev),
		"inter": torch.empty((64, pcap, 66), dtype=torch.bfloat16, device=dev),
		"Y": torch.empty((pcap, HID), dtype=torch.float32, device=dev)}

# Launches the MoE kernels for the phases set in phases.
def moe_run(phases, x, topk_ids, topk_weights, state, local_start, bufs, out, ids_flag=None, pn=None):
	if isinstance(local_start, torch.Tensor):
		ls_t, ls_v = local_start.to(torch.int32).reshape(-1), 0
	else:
		ls_t, ls_v = state["no_ls"], int(local_start)
	M = x.shape[0]
	Y = bufs["Y"]
	if (phases & 6) == 6 and LARGE_MIN <= M <= 2048 and (SPLIT_Q > 0 or SPLIT_H > 0):
		phases = phases | 16 | (SPLIT_Q << 8) | (SPLIT_H << 16)
	if GRID_OVERRIDE and x.shape[0] >= 64:
		phases = phases | (GRID_OVERRIDE << 24)
	w1 = state["w1m"] if 8 <= M < LARGE_MIN else (state["w1kq"] if M >= LARGE_MIN else state["w1"])
	w2 = state["w2_kpm"] if M < 8 else (state["w2m"] if M < LARGE_MIN else state["w2kq"])
	large = M >= 8
	_moe_ext().moe_forward(x, topk_ids, topk_weights, ls_t, ls_v, w1, w2, state["gsc1c" if large else "gsc1"],
		state["gsc2c" if large else "gsc2"], state["normw"], state["sched"], state["counters"], state["ssq"],
		bufs["pos_of_pair"], bufs["sorted_tok"], bufs["xs"], bufs["inter"], Y, out,
		state["dbg"], phases, state["no_ls"] if ids_flag is None else ids_flag,
		*(pn if pn is not None else (state["no_ls"],) * 3), state["xi"], state["xw"], state["xm8"], state["xi2"], state["xw2"], state["xm2"])

# Fragments of PROJ_CUDA, PROJ_FAST_CUDA and PROJ_Q8_CUDA, split where the three sources differ.
_PJ0 = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#define FMT_RAW 0
#define FMT_C12 1
#define FMT_HILO 2
template<int FMT> struct UnitInfo;
template<> struct UnitInfo<FMT_RAW> { static constexpr int BYTES = 2048; };
template<> struct UnitInfo<FMT_C12> { static constexpr int BYTES = 1536; };
template<> struct UnitInfo<FMT_HILO> { static constexpr int BYTES = 4096; };
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }

__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t ph) {
	asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(b)), "r"(ph) : "memory");
}

__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
		:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void tma_load_evf(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
		:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}

__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t b, uint32_t c) {
	uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* g) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(g) : "memory");
}

template<int FMT>
__device__ __forceinline__ void decode_ks(const uint4* d, int ks, uint32_t* A, uint32_t* Alo) {
	if constexpr (FMT == FMT_RAW) {
		A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
	} else if constexpr (FMT == FMT_HILO) {
		A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
		Alo[0] = d[4 + ks].x; Alo[1] = d[4 + ks].y; Alo[2] = d[4 + ks].z; Alo[3] = d[4 + ks].w;
	} else {
		const uint4 lo = d[ks >> 1];
		uint32_t w0 = (ks & 1) ? lo.z : lo.x;
		uint32_t w1 = (ks & 1) ? lo.w : lo.y;
		uint32_t N = (ks == 0) ? d[2].x : (ks == 1) ? d[2].y : (ks == 2) ? d[2].z : d[2].w;
		uint32_t H0 = lop_and_or(N, 0x87878787u, 0x38383838u);
		uint32_t R = __funnelshift_l(N, N, 4);
		uint32_t H1 = lop_and_or(R, 0x87878787u, 0x38383838u);
		A[0] = __byte_perm(w0, H0, 0x5140);
		A[1] = __byte_perm(w0, H0, 0x7362);
		A[2] = __byte_perm(w1, H1, 0x5140);
		A[3] = __byte_perm(w1, H1, 0x7362);
	}
}

template<int NT, int FMT>
__device__ __forceinline__ void unit_mma(float (*acc)[4], const uint4* d, uint32_t xs_base, const uint32_t* loff, uint32_t kbyte) {
	uint32_t A[4][4], Alo[4][4];
#pragma unroll
	for (int ks = 0; ks < 4; ks++) decode_ks<FMT>(d, ks, A[ks], Alo[ks]);
	if constexpr (NT == 1) {
#pragma unroll
		for (int h = 0; h < 2; h++) {
			uint32_t b0, b1, b2, b3;
			ldsm4(xs_base + loff[0] + kbyte + h * 64, b0, b1, b2, b3);
			mma16816(acc[0], A[2 * h], b0, b1);
			mma16816(acc[0], A[2 * h + 1], b2, b3);
			if constexpr (FMT == FMT_HILO) {
				mma16816(acc[0], Alo[2 * h], b0, b1);
				mma16816(acc[0], Alo[2 * h + 1], b2, b3);
			}
		}
	} else {
#pragma unroll
		for (int ks = 0; ks < 4; ks++) {
#pragma unroll
			for (int pp = 0; pp < NT / 2; pp++) {
				uint32_t b0, b1, b2, b3;
				ldsm4(xs_base + loff[pp] + kbyte + ks * 32, b0, b1, b2, b3);
				mma16816(acc[2 * pp], A[ks], b0, b1);
				mma16816(acc[2 * pp + 1], A[ks], b2, b3);
				if constexpr (FMT == FMT_HILO) {
					mma16816(acc[2 * pp], Alo[ks], b0, b1);
					mma16816(acc[2 * pp + 1], Alo[ks], b2, b3);
				}
			}
		}
	}
}

template<int NT>
__device__ __forceinline__ void make_loff(uint32_t* loff, int lane, int m, int XS) {
	const int mi = lane >> 3, r = lane & 7;
	if constexpr (NT == 1) {
		int row = (r < m) ? r : 0;
		loff[0] = row * XS + mi * 16;
	} else {
#pragma unroll
		for (int pp = 0; pp < NT / 2; pp++) {
			int tok = (pp * 2 + (mi >> 1)) * 8 + r;
			int row = (tok < m) ? tok : 0;
			loff[pp] = row * XS + (mi & 1) * 16;
		}
	}
}

struct T2Params {
	const uint8_t* w;
	const __nv_bfloat16* x;
	void* out;
	const int* exc_ptr;
	const int4* exc;
	float* ws;
	int* cnt;
	int ldx, ldo;
	int m, n, k;
	int RT, KU, CS, GS;
	int ns, ups, nc;
	float scale;
	int accum;
	int pdl;
};

#define T2_EXC_SMEM 512

struct T2Smem {
	int XS, S, R, KC, WPR, RPW;
	size_t ring, xs, part, corr, wslot, recv, excs, bars, total;
};

template<int NT, int UB>
__host__ __device__ inline T2Smem t2_layout(int m, int RT, int KU, int CS, int NS, int UPS, int NC) {
	T2Smem L;
	L.R = RT * 16; L.KC = KU * 64; L.XS = L.KC * 2 + 16;
	L.S = L.R + ((L.R % 32 == 0) ? 4 : 20);
	L.WPR = RT <= NC ? NC / RT : 1; L.RPW = RT > NC ? RT / NC : 1;
	size_t o = 0;
	L.ring = o; o += (size_t)NS * UPS * RT * UB;
	L.xs = o; o += ((size_t)m * L.XS + 127) & ~(size_t)127;
	L.part = o; o += (size_t)NT * 8 * L.S * 4;
	L.corr = o; o += ((size_t)m * L.R * 4 + 15) & ~(size_t)15;
	L.wslot = o; o += (L.WPR > 1) ? (size_t)NC * NT * 8 * 16 * 4 : 0;
	L.recv = o; o += (CS > 1) ? (size_t)CS * m * (L.R / CS) * 4 : 0;
	L.excs = o; o += (size_t)T2_EXC_SMEM * 16;
	L.bars = o; o += (size_t)(2 * NS + 3) * 8;
	L.total = o;
	return L;
}
"""

_PJ1 = r"""
template<int NT, int FMT, bool OUTF32, int NCM, int MAXRPW, int MA, int FIXED>
"""

_PJ2 = r"""
// Skinny projection: producer warps stage C12-packed weights, NCM consumer warps run mma.m16n8k16 per K slice.
__global__ void __launch_bounds__((NCM + 2) * 32, 1) t2_kernel(const T2Params p) {
	constexpr int UB = UnitInfo<FMT>::BYTES;
	constexpr int NPART = UB / 512;
	constexpr int NTH = (NCM + 2) * 32;
	extern __shared__ __align__(128) uint8_t smem[];
	__shared__ int is_last;
"""

_PJ3 = r"""
	constexpr int NC = FIXED == 2 ? 9 : FIXED == 5 ? 4 : 8;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	constexpr int cs = 1;
	constexpr int GS = FIXED == 1 ? 8 : FIXED == 2 ? 16 : FIXED == 5 ? 2 : 4;
	const int nsplit = cs > 1 ? cs : GS;
	int rank = 0;
	if (cs > 1) { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); rank = r; }
	else rank = blockIdx.x % GS;
	const int grp = blockIdx.x / nsplit;
	constexpr int RT = FIXED == 2 ? 18 : FIXED == 5 ? 4 : 16;
	constexpr int KU = FIXED == 2 || FIXED == 5 ? 8 : 16;
	constexpr int NS = FIXED == 3 ? 6 : FIXED == 5 ? 2 : 3;
	constexpr int UPS = FIXED == 5 ? 2 : 1;
"""

_PJ4 = r"""
	const int m = p.m;
	const T2Smem L = t2_layout<NT, UB>(m, RT, KU, cs, NS, UPS, NC);
	const int R = L.R, KC = L.KC, XS = L.XS, S = L.S, WPR = L.WPR, RPW = L.RPW;
	const int rt0 = grp * RT;
	const int kb = rank * KC;
	const int nrt_total = (p.n + 15) / 16;
	const int rt_valid = min(RT, nrt_total - rt0);
	uint8_t* ring = smem + L.ring;
	uint8_t* xs = smem + L.xs;
	float* part = (float*)(smem + L.part);
	float* corr = (float*)(smem + L.corr);
	float* wslot = (float*)(smem + L.wslot);
	float* recv = (float*)(smem + L.recv);
	uint64_t* full = (uint64_t*)(smem + L.bars);
	uint64_t* empty = full + NS;
	uint64_t* xbar = full + 2 * NS;
	uint64_t* ebar = xbar + 1;
	int4* excs = (int4*)(smem + L.excs);
	const uint32_t STAGE = (uint32_t)UPS * RT * UB;
	constexpr bool modeA = MA == 1;
	const int nactive = modeA ? RT * WPR : NC;
"""

_PJ5 = r"""
	const int nstages = KU / UPS;
	const uint8_t* region = p.w + (size_t)blockIdx.x * KU * RT * UB;
	if (tid == 0) {
		for (int s = 0; s < NS; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], nactive); }
		mbar_init(xbar, 1);
		mbar_init(ebar, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
"""

_PJ6 = r"""
		if (((p.pdl >> 24) & 1) && (p.pdl & 15) == 3) {
			const bool exq_ = (p.pdl >> 29) & 1;
			int ee0_ = 0, ee1_ = 0;
			if (exq_) { ee0_ = p.exc_ptr[blockIdx.x]; ee1_ = p.exc_ptr[blockIdx.x + 1]; }
			asm volatile("griddepcontrol.wait;" ::: "memory");
			const bool evf_ = (p.pdl >> 18) & 1;
			uint64_t pol_ = 0;
			if (evf_) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_));
			const int pw_ = min((p.pdl >> 4) & 15, min(NS, nstages));
			const int pe_ = min(NS, nstages);
			for (int s = 0; s < pw_; s++) { mbar_expect(&full[s], STAGE); if (evf_) tma_load_evf(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s], pol_); else tma_load(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s]); }
			const int kvalid_ = min(KC, p.k - kb);
			mbar_expect(xbar, (uint32_t)(m * kvalid_ * 2));
			for (int t = 0; t < m; t++) tma_load(xs + t * XS, p.x + (size_t)t * p.ldx + kb, kvalid_ * 2, xbar);
			if (exq_) {
				const int ne_ = min(ee1_ - ee0_, T2_EXC_SMEM);
				if (ne_ > 0) { mbar_expect(ebar, (uint32_t)ne_ * 16); tma_load(excs, p.exc + ee0_, (uint32_t)ne_ * 16, ebar); }
				else mbar_arrive(ebar);
			}
			for (int s = pw_; s < pe_; s++) { mbar_expect(&full[s], STAGE); if (evf_) tma_load_evf(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s], pol_); else tma_load(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s]); }
		}
	}
"""

_PJ7 = r"""
	if ((FIXED == 2 || FIXED == 3) && (p.pdl & 15) && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
"""

_PJ8 = r"""
	for (int idx = tid; idx < m * R; idx += NTH) corr[idx] = 0.f;
	{
		const int kvalid = min(KC, p.k - kb);
		if (kvalid < KC) {
			const int tail = KC - kvalid;
			for (int idx = tid; idx < m * tail; idx += NTH) {
				int t = idx / tail, c = kvalid + idx % tail;
				*(__nv_bfloat16*)(xs + t * XS + c * 2) = __float2bfloat16_rn(0.f);
			}
		}
	}
	__syncthreads();
	if (warp == NCM) {
		if (lane == 0) {
			const int kvalid = min(KC, p.k - kb);
			int s0 = 0;
			const bool evf = (p.pdl >> 18) & 1;
			uint64_t pol = 0;
			if (evf) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
			if ((p.pdl & 15) == 1) {
				const int pmax = (p.pdl >> 4) & 15;
				const int npre = pmax ? min(pmax, min(NS, nstages)) : min(NS, nstages);
				for (; s0 < npre; s0++) {
					mbar_expect(&full[s0], STAGE);
					if (evf) tma_load_evf(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0], pol);
					else tma_load(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0]);
				}
				asm volatile("griddepcontrol.wait;" ::: "memory");
			} else if ((p.pdl & 15) == 3) {
"""

_PJ9 = r"""
				if ((p.pdl >> 24) & 1) {
					s0 = min(NS, nstages);
				} else {
					asm volatile("griddepcontrol.wait;" ::: "memory");
					const int pw = min((p.pdl >> 4) & 15, min(NS, nstages));
					for (; s0 < pw; s0++) { mbar_expect(&full[s0], STAGE); if (evf) tma_load_evf(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0], pol); else tma_load(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0]); }
				}
			}
			if (!(((p.pdl >> 24) & 1) && (p.pdl & 15) == 3)) {
				mbar_expect(xbar, (uint32_t)(m * kvalid * 2));
				for (int t = 0; t < m; t++) tma_load(xs + t * XS, p.x + (size_t)t * p.ldx + kb, kvalid * 2, xbar);
			}
"""

_PJ10 = r"""
			for (int s = s0; s < nstages; s++) {
				const int slot = s % NS;
				if (s >= NS) mbar_wait(&empty[slot], ((s / NS) - 1) & 1);
				mbar_expect(&full[slot], STAGE);
				if (evf) tma_load_evf(ring + (size_t)slot * STAGE, region + (size_t)s * STAGE, STAGE, &full[slot], pol);
				else tma_load(ring + (size_t)slot * STAGE, region + (size_t)s * STAGE, STAGE, &full[slot]);
			}
"""

_PJ11 = r"""
		}
	} else if (warp == NCM + 1) {
		const int e0 = p.exc_ptr[blockIdx.x], e1 = p.exc_ptr[blockIdx.x + 1];
"""

_PJ12 = r"""
		if (lane == 0 && !(((p.pdl >> 29) & 1) && ((p.pdl >> 24) & 1) && (p.pdl & 15) == 3)) {
"""

_PJ13 = r"""
			const int ne = min(e1 - e0, T2_EXC_SMEM);
			if (ne > 0) { mbar_expect(ebar, (uint32_t)ne * 16); tma_load(excs, p.exc + e0, (uint32_t)ne * 16, ebar); }
			else mbar_arrive(ebar);
		}
		mbar_wait(xbar, 0);
		mbar_wait(ebar, 0);
"""

_PJ14 = r"""
			for (int eb = e0; eb < e1; eb += 32) {
				int4 rec = make_int4(0, 0, 0, 0);
				if (eb + lane < e1) rec = (eb + lane - e0 < T2_EXC_SMEM) ? excs[eb + lane - e0] : p.exc[eb + lane];
				const int cnt = min(32, e1 - eb);
				for (int j = 0; j < cnt; j++) {
					int rx = __shfl_sync(0xffffffffu, rec.x, j);
					int ry = __shfl_sync(0xffffffffu, rec.y, j);
					int rz = __shfl_sync(0xffffffffu, rec.z, j);
					int rw = __shfl_sync(0xffffffffu, rec.w, j);
					int col = ry - kb;
					if (col >= 0 && col < KC) {
						int row = rx - rt0 * 16;
						const float v1 = __int_as_float(rz), v2 = __int_as_float(rw);
						for (int t = lane; t < m; t += 32) {
							float xv = __bfloat162float(*(const __nv_bfloat16*)(xs + t * XS + col * 2));
"""

_PJ15 = r"""
						float cv = corr[t * R + row];
						cv = fmaf(xv, v1, cv);
						cv = fmaf(xv, v2, cv);
						corr[t * R + row] = cv;
"""

_PJ16 = r"""
					}
				}
			}
		}
	} else if (warp < nactive) {
		const uint32_t xs_base = smem_u32(xs);
		uint32_t loff[(NT + 1) / 2];
		make_loff<NT>(loff, lane, m, XS);
		float acc[MAXRPW][NT][4];
#pragma unroll
		for (int j = 0; j < MAXRPW; j++)
#pragma unroll
			for (int a = 0; a < NT; a++) { acc[j][a][0] = acc[j][a][1] = acc[j][a][2] = acc[j][a][3] = 0.f; }
		const int g = lane >> 2, t4 = lane & 3;
		const int my_rt = modeA ? warp / WPR : warp;
		const int ph = modeA ? warp % WPR : 0;
		mbar_wait(xbar, 0);
		for (int s = 0; s < nstages; s++) {
			const int slot = s % NS;
			mbar_wait(&full[slot], (s / NS) & 1);
			const uint8_t* sb = ring + (size_t)slot * STAGE;
			if (modeA) {
				int par = 0;
				for (int ul = ph; ul < UPS; ul += WPR, par ^= 1) {
					const uint4* src = (const uint4*)(sb + (size_t)(ul * RT + my_rt) * UB) + lane;
					uint4 d[NPART];
#pragma unroll
					for (int j = 0; j < NPART; j++) d[j] = src[j * 32];
					if (MAXRPW >= 2 && par) unit_mma<NT, FMT>(acc[MAXRPW >= 2 ? 1 : 0], d, xs_base, loff, (s * UPS + ul) * 128);
					else unit_mma<NT, FMT>(acc[0], d, xs_base, loff, (s * UPS + ul) * 128);
				}
			} else {
				for (int ul = 0; ul < UPS; ul++) {
#pragma unroll
					for (int j = 0; j < MAXRPW; j++) {
						if (j < RPW) {
							const uint4* src = (const uint4*)(sb + (size_t)(ul * RT + my_rt + j * NC) * UB) + lane;
							uint4 d[NPART];
#pragma unroll
							for (int jj = 0; jj < NPART; jj++) d[jj] = src[jj * 32];
							unit_mma<NT, FMT>(acc[j], d, xs_base, loff, (s * UPS + ul) * 128);
						}
					}
				}
			}
			__syncwarp();
			if (lane == 0) mbar_arrive(&empty[slot]);
		}
		if (modeA && MAXRPW >= 2) {
#pragma unroll
			for (int a = 0; a < NT; a++) {
				acc[0][a][0] += acc[MAXRPW >= 2 ? 1 : 0][a][0]; acc[0][a][1] += acc[MAXRPW >= 2 ? 1 : 0][a][1];
				acc[0][a][2] += acc[MAXRPW >= 2 ? 1 : 0][a][2]; acc[0][a][3] += acc[MAXRPW >= 2 ? 1 : 0][a][3];
			}
		}
		if (modeA && WPR > 1) {
			float* wsp = wslot + warp * (NT * 8 * 16);
#pragma unroll
			for (int a = 0; a < NT; a++) {
				int tok = a * 8 + 2 * t4;
				wsp[tok * 16 + g] = acc[0][a][0];
				wsp[(tok + 1) * 16 + g] = acc[0][a][1];
				wsp[tok * 16 + g + 8] = acc[0][a][2];
				wsp[(tok + 1) * 16 + g + 8] = acc[0][a][3];
			}
		} else {
#pragma unroll
			for (int j = 0; j < MAXRPW; j++) {
				if (j < RPW) {
					const int rt = my_rt + j * NC;
#pragma unroll
					for (int a = 0; a < NT; a++) {
						int tok = a * 8 + 2 * t4;
						int row = rt * 16 + g;
						part[tok * S + row] = acc[j][a][0];
						part[(tok + 1) * S + row] = acc[j][a][1];
						part[tok * S + row + 8] = acc[j][a][2];
						part[(tok + 1) * S + row + 8] = acc[j][a][3];
					}
				}
			}
		}
	}
	__syncthreads();
	const int nbase = rt0 * 16;
	auto total_at = [&](int t, int r) -> float {
"""

_PJ17 = r"""
		float v = corr[t * R + r];
"""

_PJ18 = r"""
		if (modeA && WPR > 1) {
			int rtl = r >> 4, rr = r & 15;
			for (int q = 0; q < WPR; q++) v += wslot[(rtl * WPR + q) * (NT * 8 * 16) + t * 16 + rr];
		} else {
			v += part[t * S + r];
		}
		return v;
	};
	auto store4 = [&](int t, int r, float4 v) {
		v.x *= p.scale; v.y *= p.scale; v.z *= p.scale; v.w *= p.scale;
		if constexpr (OUTF32) {
			*(float4*)((float*)p.out + (size_t)t * p.ldo + nbase + r) = v;
		} else {
			__nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
			uint2 pk; pk.x = *(uint32_t*)&a; pk.y = *(uint32_t*)&b;
			*(uint2*)((__nv_bfloat16*)p.out + (size_t)t * p.ldo + nbase + r) = pk;
		}
	};
	const int nq = R / 4;
"""

_PJ19 = r"""
	if (FIXED != 2 && FIXED != 3 && (p.pdl & 15) && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
"""

_PJ20 = r"""
	{
		for (int idx = tid; idx < m * nq; idx += NTH) {
			int t = idx / nq, r = (idx - t * nq) * 4;
			if (nbase + r < p.n) {
				float* dst = (float*)p.out + (size_t)t * p.ldo + nbase + r;
				asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(total_at(t, r) * p.scale), "f"(total_at(t, r + 1) * p.scale),
					"f"(total_at(t, r + 2) * p.scale), "f"(total_at(t, r + 3) * p.scale) : "memory");
			}
		}
		return;
	}
	if (GS > 1) {
		for (int idx = tid; idx < m * nq; idx += NTH) {
			int t = idx / nq, r = (idx - t * nq) * 4;
			if (nbase + r < p.n) {
				float* dst = p.ws + (size_t)t * p.n + nbase + r;
				asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(total_at(t, r)), "f"(total_at(t, r + 1)), "f"(total_at(t, r + 2)), "f"(total_at(t, r + 3)) : "memory");
			}
		}
		__threadfence();
		__syncthreads();
		if (tid == 0) is_last = (atomicAdd(&p.cnt[grp], 1) == GS - 1);
		__syncthreads();
		if (!is_last) return;
		__threadfence();
		for (int idx = tid; idx < m * nq; idx += NTH) {
			int t = idx / nq, r = (idx - t * nq) * 4;
			if (nbase + r < p.n) {
				float4* src = (float4*)(p.ws + (size_t)t * p.n + nbase + r);
				float4 v = __ldcg(src);
				__stcg(src, make_float4(0.f, 0.f, 0.f, 0.f));
				store4(t, r, v);
			}
		}
		if (tid == 0) p.cnt[grp] = 0;
		return;
	}
	if (cs > 1) {
		const int rows_per = R / cs;
		const int nqo = rows_per / 4;
		for (int idx = tid; idx < m * cs * nqo; idx += NTH) {
			int t = idx / (cs * nqo), rem = idx - t * cs * nqo;
			int owner = rem / nqo, j = (rem - owner * nqo) * 4;
			int r = owner * rows_per + j;
			float4 v = make_float4(total_at(t, r), total_at(t, r + 1), total_at(t, r + 2), total_at(t, r + 3));
			uint32_t local = smem_u32(&recv[(rank * m + t) * rows_per + j]);
			uint32_t remote;
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(owner));
			asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
		}
		asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
		for (int idx = tid; idx < m * nqo; idx += NTH) {
			int t = idx / nqo, j = (idx - t * nqo) * 4;
			int r = rank * rows_per + j;
			if (nbase + r < p.n) {
				float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
				for (int q = 0; q < cs; q++) {
					const float* rp = &recv[(q * m + t) * rows_per + j];
					v.x += rp[0]; v.y += rp[1]; v.z += rp[2]; v.w += rp[3];
				}
				store4(t, r, v);
			}
		}
		return;
	}
	for (int idx = tid; idx < m * nq; idx += NTH) {
		int t = idx / nq, r = (idx - t * nq) * 4;
		if (nbase + r < p.n) store4(t, r, make_float4(total_at(t, r), total_at(t, r + 1), total_at(t, r + 2), total_at(t, r + 3)));
	}
}
"""

_PJ21 = r"""
template<int NT, int FMT, bool OUTF32, int MAXRPW, int MA, int FIXED>
"""

_PJ22 = r"""
void launch_t2(const T2Params& p, cudaStream_t st) {
	constexpr int NCM = 12;
	constexpr int UB = UnitInfo<FMT>::BYTES;
	T2Smem L = t2_layout<NT, UB>(p.m, p.RT, p.KU, p.CS, p.ns, p.ups, p.nc);
	int rts = (p.n + 15) / 16;
	int grid = ((rts + p.RT - 1) / p.RT) * (p.CS > 1 ? p.CS : p.GS);
"""

_PJ23 = r"""
	auto kern = t2_kernel<NT, FMT, OUTF32, NCM, MAXRPW, MA, FIXED>;
"""

_PJ24 = r"""
	cudaError_t e0 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L.total);
	TORCH_CHECK(e0 == cudaSuccess, "t2 smem attr: ", cudaGetErrorString(e0), " smem=", L.total);
	cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
	if (p.CS > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(grid);
	cfg.blockDim = dim3((NCM + 2) * 32);
	cfg.dynamicSmemBytes = L.total;
	cfg.stream = st;
	cudaLaunchAttribute attr[2];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = p.CS; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
	attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[1].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr; cfg.numAttrs = (p.pdl & 15) ? 2 : 1;
	cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);
	TORCH_CHECK(e == cudaSuccess, "t2 launch: ", cudaGetErrorString(e));
}

struct GR2Params {
	const uint8_t* w;
	const __nv_bfloat16* x;
	float* out;
	int ldx, ldo;
	int m, kutot, nkc;
	int xwait;
};

template<bool EVF>
__device__ __forceinline__ uint4 gr2_ld(const void* p, uint64_t pol) {
	uint4 v;
	if constexpr (EVF)
		asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
	else
		asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
	return v;
}

// Router GEMV over hi and lo BF16 halves of FP32 weights.
template<int NT, int UPW, bool EVF>
__global__ void __launch_bounds__(128) gskr2_kernel(const GR2Params p) {
	constexpr int UB = UnitInfo<FMT_HILO>::BYTES;
	constexpr int NPART = UB / 512;
	constexpr int KCH = UPW * 64;
	constexpr int XS = KCH * 2 + 16;
	constexpr int MT = NT * 8;
	constexpr int XB0 = MT * XS, XB1 = 4 * MT * 16 * 4;
	constexpr int XB = XB0 > XB1 ? XB0 : XB1;
	__shared__ __align__(16) uint8_t xs[XB];
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int rg = blockIdx.x / p.nkc, kc = blockIdx.x - rg * p.nkc;
	const int rt = rg * 4 + warp;
	const int m = p.m;
	const int kbase = kc * KCH;
	uint64_t pol = 0;
	if constexpr (EVF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
	const uint8_t* q = p.w + ((size_t)rt * p.kutot + (size_t)kc * UPW) * UB + lane * 16;
	uint4 b0[NPART], b1[NPART];
	if (p.xwait == 2) {
		asm volatile("griddepcontrol.wait;" ::: "memory");
		if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	}
#pragma unroll
	for (int j = 0; j < NPART; j++) b0[j] = gr2_ld<EVF>(q + j * 512, pol);
#pragma unroll
	for (int j = 0; j < NPART; j++) b1[j] = gr2_ld<EVF>(q + UB + j * 512, pol);
	if (p.xwait == 1) {
		asm volatile("griddepcontrol.wait;" ::: "memory");
		if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	}
	{
		const uint32_t xb = smem_u32(xs);
		constexpr int CPR = KCH / 8;
		for (int idx = tid; idx < m * CPR; idx += 128) {
			int t = idx / CPR, c = idx - t * CPR;
			cp_async16(xb + t * XS + c * 16, p.x + (size_t)t * p.ldx + kbase + c * 8);
		}
		asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
	}
	__syncthreads();
	float acc[NT][4];
#pragma unroll
	for (int a = 0; a < NT; a++) { acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f; }
	const uint32_t xs_base = smem_u32(xs);
	uint32_t loff[(NT + 1) / 2];
	make_loff<NT>(loff, lane, m, XS);
#pragma unroll
	for (int u = 0; u < UPW; u += 2) {
		unit_mma<NT, FMT_HILO>(acc, b0, xs_base, loff, u * 128);
		if (u + 2 < UPW) {
#pragma unroll
			for (int j = 0; j < NPART; j++) b0[j] = gr2_ld<EVF>(q + (u + 2) * UB + j * 512, pol);
		}
		unit_mma<NT, FMT_HILO>(acc, b1, xs_base, loff, (u + 1) * 128);
		if (u + 3 < UPW) {
#pragma unroll
			for (int j = 0; j < NPART; j++) b1[j] = gr2_ld<EVF>(q + (u + 3) * UB + j * 512, pol);
		}
	}
	__syncthreads();
	float* slot = (float*)xs + warp * MT * 16;
	{
		const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
		for (int a = 0; a < NT; a++) {
			int tok = a * 8 + 2 * t4;
			slot[tok * 16 + g] = acc[a][0];
			slot[(tok + 1) * 16 + g] = acc[a][1];
			slot[tok * 16 + g + 8] = acc[a][2];
			slot[(tok + 1) * 16 + g + 8] = acc[a][3];
		}
	}
	__syncwarp();
	for (int idx = lane; idx < m * 4; idx += 32) {
		int t = idx >> 2, r4 = (idx & 3) * 4;
		const float4 v = *(const float4*)&slot[t * 16 + r4];
		float* dst = p.out + (size_t)t * p.ldo + rt * 16 + r4;
		asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
	}
}

template<int NT, int UPW, bool EVF>
void launch_gskr2(const GR2Params& p, int grid, int pdl, cudaStream_t st) {
	auto kern = gskr2_kernel<NT, UPW, EVF>;
	static bool init = false;
	if (!init) {
		TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess, "gskr2 carveout");
		init = true;
	}
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(grid);
	cfg.blockDim = dim3(128);
	cfg.dynamicSmemBytes = 0;
	cfg.stream = st;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr; cfg.numAttrs = pdl ? 1 : 0;
	cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);
	TORCH_CHECK(e == cudaSuccess, "gskr2 launch: ", cudaGetErrorString(e));
}

void gsk_router2(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t n, int64_t k, int64_t upw, int64_t evf, int64_t pdl) {
	GR2Params p;
	p.w = (const uint8_t*)w.data_ptr();
	p.x = (const __nv_bfloat16*)x.data_ptr();
	p.out = out.data_ptr<float>();
	p.ldx = x.stride(0); p.ldo = out.stride(0);
	p.m = x.size(0);
	p.kutot = k / 64;
	const int kch = upw * 64;
	TORCH_CHECK(out.scalar_type() == torch::kFloat32 && k % kch == 0 && n % 64 == 0 && p.m > 8 && p.m <= 32 &&
		p.ldo % 4 == 0 && p.ldx % 8 == 0, "gsk_router2: shape");
	p.nkc = k / kch;
	p.xwait = (int)pdl;
	const int grid = (n / 64) * p.nkc;
	auto st = c10::cuda::getCurrentCUDAStream();
	const bool nt2 = p.m <= 16;
#define GR2_L(U, E) { if (nt2) launch_gskr2<2, U, E>(p, grid, (int)pdl, st); else launch_gskr2<4, U, E>(p, grid, (int)pdl, st); }
	if (upw == 4) { if (evf) GR2_L(4, true) else GR2_L(4, false) }
	else if (upw == 8) { if (evf) GR2_L(8, true) else GR2_L(8, false) }
"""

_PJ25 = r"""
	else TORCH_CHECK(false, "gsk_router2: upw");
#undef GR2_L
}

int64_t t2_smem_bytes(int64_t m, int64_t RT, int64_t KU, int64_t CS, int64_t ns, int64_t ups, int64_t nc, int64_t fmt) {
	int nt = m <= 8 ? 1 : m <= 16 ? 2 : m <= 32 ? 4 : 8;
	T2Smem L;
	if (fmt == FMT_HILO) {
		if (nt == 1) L = t2_layout<1, 4096>(m, RT, KU, CS, ns, ups, nc);
		else if (nt == 2) L = t2_layout<2, 4096>(m, RT, KU, CS, ns, ups, nc);
		else if (nt == 4) L = t2_layout<4, 4096>(m, RT, KU, CS, ns, ups, nc);
		else L = t2_layout<8, 4096>(m, RT, KU, CS, ns, ups, nc);
	} else {
		if (nt == 1) L = t2_layout<1, 1536>(m, RT, KU, CS, ns, ups, nc);
		else if (nt == 2) L = t2_layout<2, 1536>(m, RT, KU, CS, ns, ups, nc);
		else if (nt == 4) L = t2_layout<4, 1536>(m, RT, KU, CS, ns, ups, nc);
		else L = t2_layout<8, 1536>(m, RT, KU, CS, ns, ups, nc);
	}
	return (int64_t)L.total + 64;
}

void skinny_t2(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc,
	torch::Tensor ws, torch::Tensor cnt, int64_t n, int64_t k, int64_t RT, int64_t KU, int64_t CS, int64_t GS,
	int64_t fmt, double scale, int64_t ns, int64_t nc, int64_t ups, int64_t accum, int64_t pdl) {
	T2Params p;
	p.accum = accum; p.pdl = pdl;
	TORCH_CHECK(!accum || out.scalar_type() == torch::kFloat32, "accum needs fp32 out");
	p.w = (const uint8_t*)w.data_ptr();
	p.x = (const __nv_bfloat16*)x.data_ptr();
	p.out = out.data_ptr();
	p.exc_ptr = exc_ptr.data_ptr<int>();
	p.exc = (const int4*)exc.data_ptr();
	p.ws = ws.data_ptr<float>();
	p.cnt = cnt.data_ptr<int>();
	p.ldx = x.stride(0); p.ldo = out.stride(0);
	p.m = x.size(0); p.n = n; p.k = k;
	p.RT = RT; p.KU = KU; p.CS = CS; p.GS = GS;
	p.ns = ns; p.ups = ups; p.nc = nc;
	p.scale = (float)scale;
	TORCH_CHECK(nc <= 12 && (CS == 1 || GS == 1), "t2: bad cfg");
	TORCH_CHECK(accum == 1 && CS == 1, "t2: this build has accum 1, CS 1 only");
	TORCH_CHECK(RT <= nc ? (nc % RT == 0 || true) : (RT % nc == 0 && RT / nc <= 4), "t2: RT/NC");
	TORCH_CHECK(KU % ups == 0, "t2: KU % ups");
	TORCH_CHECK(p.ldo % 4 == 0 && p.n % 4 == 0, "t2: n/ldo % 4");
	auto st = c10::cuda::getCurrentCUDAStream();
	const int nt = p.m <= 8 ? 1 : p.m <= 16 ? 2 : p.m <= 32 ? 4 : 8;
	const bool f32 = out.scalar_type() == torch::kFloat32;
	const int rpw = RT <= nc ? 2 : RT / nc;
	const bool ma = RT <= nc;
	TORCH_CHECK(f32 && rpw <= 2 && nt <= 4, "t2: this build has fp32 out, rpw <= 2, m <= 32");
"""

_PJ26 = r"""
	TORCH_CHECK(fmt == FMT_C12 && CS == 1 && p.m > 8 && p.m <= 32,
		"fixed projection: format/config mismatch");
	if (n == 4096 && k == 8192 && RT == 16 && KU == 16 && GS == 8 && nc == 8 && ns == 3 && ups == 1) {
		if (p.m <= 16) launch_t2<2, FMT_C12, true, 2, 0, 1>(p, st);
		else launch_t2<4, FMT_C12, true, 2, 0, 1>(p, st);
	} else if (n == 2304 && k == 8192 && RT == 18 && KU == 8 && GS == 16 && nc == 9 && ns == 3 && ups == 1) {
		if (p.m <= 16) launch_t2<2, FMT_C12, true, 2, 0, 2>(p, st);
		else launch_t2<4, FMT_C12, true, 2, 0, 2>(p, st);
	} else if (n == 8192 && k == 4096 && RT == 16 && KU == 16 && GS == 4 && nc == 8 && ups == 1) {
		if (p.m <= 16 && ns == 6) launch_t2<2, FMT_C12, true, 2, 0, 3>(p, st);
		else if (p.m > 16 && ns == 3) launch_t2<4, FMT_C12, true, 2, 0, 4>(p, st);
		else TORCH_CHECK(false, "fixed unpool: stage mismatch");
	} else if (n == 8192 && k == 1024 && p.m <= 16 && RT == 4 && KU == 8 && GS == 2 && nc == 4 && ns == 2 && ups == 2) {
		launch_t2<2, FMT_C12, true, 2, 1, 5>(p, st);
	} else TORCH_CHECK(false, "fixed projection: unsupported geometry");
}
"""

_PJu27 = r"""
	constexpr int NC = FIXED == 1 ? 8 : 9;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	constexpr int cs = 1;
	constexpr int GS = FIXED == 2 ? 16 : 8;
	const int nsplit = cs > 1 ? cs : GS;
	int rank = 0;
	if (cs > 1) { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); rank = r; }
	else rank = blockIdx.x % GS;
	const int grp = blockIdx.x / nsplit;
	constexpr int RT = FIXED == 1 ? 16 : FIXED == 2 ? 18 : 9;
	constexpr int KU = FIXED == 2 ? 8 : 16;
	constexpr int NS = FIXED == 3 ? 4 : 3, UPS = (FIXED == 3 || FIXED == 9) ? 2 : 1;
"""

_PJu28 = r"""
	constexpr bool XQ8 = (FIXED == 9 || FIXED == 3) && NT == 1 && MA == 1;
	constexpr bool XSW = XQ8 && false;
	constexpr int XG = 8;
"""

_PJu29 = r"""
			if (p.pdl & 15) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
"""

_PJu30 = r"""
		bool xdone_ = false;
		if constexpr (XQ8) {
			if (e1 - e0 <= T2_EXC_SMEM) {
				const int t = lane;
				const bool tv = t < m;
				const int tsw = XSW ? (t & 7) : 0;
				float* crow = corr + (tv ? t : 0) * R;
				const __nv_bfloat16* xrow = (const __nv_bfloat16*)(xs + (tv ? t : 0) * XS);
				for (int i = e0; i < e1; i += XG) {
					int rw[XG], ca[XG];
					bool ok[XG];
					float v1[XG], v2[XG], xv[XG], cv[XG], nv[XG];
#pragma unroll
					for (int q = 0; q < XG; q++) {
						const int4 r = excs[min(i + q, e1 - 1) - e0];
						const int col = r.y - kb;
						const int row = r.x - rt0 * 16;
						ok[q] = i + q < e1 && col >= 0 && col < KC;
						rw[q] = row;
						v1[q] = __int_as_float(r.z);
						v2[q] = __int_as_float(r.w);
						ca[q] = ok[q] ? (row ^ tsw) : 0;
						xv[q] = __bfloat162float(xrow[ok[q] ? col : 0]);
						cv[q] = crow[ca[q]];
					}
#pragma unroll
					for (int q = 0; q < XG; q++) {
						float b = cv[q];
#pragma unroll
						for (int k = 0; k < q; k++) b = (ok[k] && rw[k] == rw[q]) ? nv[k] : b;
						b = fmaf(xv[q], v1[q], b);
						nv[q] = fmaf(xv[q], v2[q], b);
					}
#pragma unroll
					for (int q = 0; q < XG; q++)
						if (ok[q] && tv) crow[ca[q]] = nv[q];
				}
				xdone_ = true;
			}
		}
		if (!xdone_) {
"""

_PJu31 = r"""
							const int ci_ = t * R + (XSW ? (row ^ (t & 7)) : row);
							float cv = corr[ci_];
							cv = fmaf(xv, v1, cv);
							cv = fmaf(xv, v2, cv);
							corr[ci_] = cv;
						}
"""

_PJu32 = r"""
		float v = corr[t * R + (XSW ? (r ^ (t & 7)) : r)];
"""

_PJpd1 = r"""
// t2_kernel layout launched with 12 consumer warps by launch_t2e.
template<int NT, int FMT, bool OUTF32, int NCM, int MAXRPW, int MA, int FIXED>
__global__ void __launch_bounds__((NCM + 2) * 32, 1) t2e_kernel(const T2Params p) {
	constexpr int UB = UnitInfo<FMT>::BYTES;
	constexpr int NPART = UB / 512;
	constexpr int NTH = (NCM + 2) * 32;
	extern __shared__ __align__(128) uint8_t smem[];
	__shared__ int is_last;
	constexpr int NC = FIXED == 1 ? 8 : 9;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	constexpr int cs = 1;
	constexpr int GS = FIXED == 2 ? 16 : 8;
	const int nsplit = cs > 1 ? cs : GS;
	int rank = 0;
	if (cs > 1) { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); rank = r; }
	else rank = blockIdx.x % GS;
	const int grp = blockIdx.x / nsplit;
	constexpr int RT = FIXED == 1 ? 16 : FIXED == 2 ? 18 : 9;
	constexpr int KU = FIXED == 2 ? 8 : 16;
	constexpr int NS = FIXED == 3 ? 4 : 3, UPS = (FIXED == 3 || FIXED == 9) ? 2 : 1;
	const int m = p.m;
	const T2Smem L = t2_layout<NT, UB>(m, RT, KU, cs, NS, UPS, NC);
	const int R = L.R, KC = L.KC, XS = L.XS, S = L.S, WPR = L.WPR, RPW = L.RPW;
	const int rt0 = grp * RT;
	const int kb = rank * KC;
	const int nrt_total = (p.n + 15) / 16;
	const int rt_valid = min(RT, nrt_total - rt0);
	uint8_t* ring = smem + L.ring;
	uint8_t* xs = smem + L.xs;
	float* part = (float*)(smem + L.part);
	float* corr = (float*)(smem + L.corr);
	float* wslot = (float*)(smem + L.wslot);
	float* recv = (float*)(smem + L.recv);
	uint64_t* full = (uint64_t*)(smem + L.bars);
	uint64_t* empty = full + NS;
	uint64_t* xbar = full + 2 * NS;
	uint64_t* ebar = xbar + 1;
	int4* excs = (int4*)(smem + L.excs);
	const uint32_t STAGE = (uint32_t)UPS * RT * UB;
	constexpr bool modeA = MA == 1;
	const int nactive = modeA ? RT * WPR : NC;
	constexpr bool XQ8 = (FIXED == 9 || FIXED == 3) && NT == 1 && MA == 1;
	constexpr bool XSW = XQ8 && false;
	constexpr int XG = 8;
	const int nstages = KU / UPS;
	const uint8_t* region = p.w + (size_t)blockIdx.x * KU * RT * UB;
	if (tid == 0) {
		for (int s = 0; s < NS; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], nactive); }
		mbar_init(xbar, 1);
		mbar_init(ebar, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		if (((p.pdl >> 24) & 1) && (p.pdl & 15) == 3) {
			const bool exq_ = (p.pdl >> 29) & 1;
			int ee0_ = 0, ee1_ = 0;
			if (exq_) { ee0_ = p.exc_ptr[blockIdx.x]; ee1_ = p.exc_ptr[blockIdx.x + 1]; }
			asm volatile("griddepcontrol.wait;" ::: "memory");
			const bool evf_ = (p.pdl >> 18) & 1;
			uint64_t pol_ = 0;
			if (evf_) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_));
			const int pw_ = min((p.pdl >> 4) & 15, min(NS, nstages));
			const int pe_ = min(NS, nstages);
			for (int s = 0; s < pw_; s++) { mbar_expect(&full[s], STAGE); if (evf_) tma_load_evf(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s], pol_); else tma_load(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s]); }
			const int kvalid_ = min(KC, p.k - kb);
			mbar_expect(xbar, (uint32_t)(m * kvalid_ * 2));
			for (int t = 0; t < m; t++) tma_load(xs + t * XS, p.x + (size_t)t * p.ldx + kb, kvalid_ * 2, xbar);
			if (exq_) {
				const int ne_ = min(ee1_ - ee0_, T2_EXC_SMEM);
				if (ne_ > 0) { mbar_expect(ebar, (uint32_t)ne_ * 16); tma_load(excs, p.exc + ee0_, (uint32_t)ne_ * 16, ebar); }
				else mbar_arrive(ebar);
			}
			for (int s = pw_; s < pe_; s++) { mbar_expect(&full[s], STAGE); if (evf_) tma_load_evf(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s], pol_); else tma_load(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s]); }
		}
	}
	for (int idx = tid; idx < m * R; idx += NTH) corr[idx] = 0.f;
	{
		const int kvalid = min(KC, p.k - kb);
		if (kvalid < KC) {
			const int tail = KC - kvalid;
			for (int idx = tid; idx < m * tail; idx += NTH) {
				int t = idx / tail, c = kvalid + idx % tail;
				*(__nv_bfloat16*)(xs + t * XS + c * 2) = __float2bfloat16_rn(0.f);
			}
		}
	}
	__syncthreads();
	if (warp == NCM) {
		if (lane == 0) {
			const int kvalid = min(KC, p.k - kb);
			int s0 = 0;
			const bool evf = (p.pdl >> 18) & 1;
			uint64_t pol = 0;
			if (evf) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
			if ((p.pdl & 15) == 1) {
				const int pmax = (p.pdl >> 4) & 15;
				const int npre = pmax ? min(pmax, min(NS, nstages)) : min(NS, nstages);
				for (; s0 < npre; s0++) {
					mbar_expect(&full[s0], STAGE);
					if (evf) tma_load_evf(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0], pol);
					else tma_load(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0]);
				}
				asm volatile("griddepcontrol.wait;" ::: "memory");
			} else if ((p.pdl & 15) == 3) {
				if ((p.pdl >> 24) & 1) {
					s0 = min(NS, nstages);
				} else {
					asm volatile("griddepcontrol.wait;" ::: "memory");
					const int pw = min((p.pdl >> 4) & 15, min(NS, nstages));
					for (; s0 < pw; s0++) { mbar_expect(&full[s0], STAGE); if (evf) tma_load_evf(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0], pol); else tma_load(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0]); }
				}
			}
			if (!(((p.pdl >> 24) & 1) && (p.pdl & 15) == 3)) {
				mbar_expect(xbar, (uint32_t)(m * kvalid * 2));
				for (int t = 0; t < m; t++) tma_load(xs + t * XS, p.x + (size_t)t * p.ldx + kb, kvalid * 2, xbar);
			}
			for (int s = s0; s < nstages; s++) {
				const int slot = s % NS;
				if (s >= NS) mbar_wait(&empty[slot], ((s / NS) - 1) & 1);
				mbar_expect(&full[slot], STAGE);
				if (evf) tma_load_evf(ring + (size_t)slot * STAGE, region + (size_t)s * STAGE, STAGE, &full[slot], pol);
				else tma_load(ring + (size_t)slot * STAGE, region + (size_t)s * STAGE, STAGE, &full[slot]);
				if (s == 3 * nstages / 4 - 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
			}
		}
	} else if (warp == NCM + 1) {
		const int e0 = p.exc_ptr[blockIdx.x], e1 = p.exc_ptr[blockIdx.x + 1];
		if (lane == 0 && !(((p.pdl >> 29) & 1) && ((p.pdl >> 24) & 1) && (p.pdl & 15) == 3)) {
			const int ne = min(e1 - e0, T2_EXC_SMEM);
			if (ne > 0) { mbar_expect(ebar, (uint32_t)ne * 16); tma_load(excs, p.exc + e0, (uint32_t)ne * 16, ebar); }
			else mbar_arrive(ebar);
		}
		mbar_wait(xbar, 0);
		mbar_wait(ebar, 0);
		bool xdone_ = false;
		if constexpr (XQ8) {
			if (e1 - e0 <= T2_EXC_SMEM) {
				const int t = lane;
				const bool tv = t < m;
				const int tsw = XSW ? (t & 7) : 0;
				float* crow = corr + (tv ? t : 0) * R;
				const __nv_bfloat16* xrow = (const __nv_bfloat16*)(xs + (tv ? t : 0) * XS);
				for (int i = e0; i < e1; i += XG) {
					int rw[XG], ca[XG];
					bool ok[XG];
					float v1[XG], v2[XG], xv[XG], cv[XG], nv[XG];
#pragma unroll
					for (int q = 0; q < XG; q++) {
						const int4 r = excs[min(i + q, e1 - 1) - e0];
						const int col = r.y - kb;
						const int row = r.x - rt0 * 16;
						ok[q] = i + q < e1 && col >= 0 && col < KC;
						rw[q] = row;
						v1[q] = __int_as_float(r.z);
						v2[q] = __int_as_float(r.w);
						ca[q] = ok[q] ? (row ^ tsw) : 0;
						xv[q] = __bfloat162float(xrow[ok[q] ? col : 0]);
						cv[q] = crow[ca[q]];
					}
#pragma unroll
					for (int q = 0; q < XG; q++) {
						float b = cv[q];
#pragma unroll
						for (int k = 0; k < q; k++) b = (ok[k] && rw[k] == rw[q]) ? nv[k] : b;
						b = fmaf(xv[q], v1[q], b);
						nv[q] = fmaf(xv[q], v2[q], b);
					}
#pragma unroll
					for (int q = 0; q < XG; q++)
						if (ok[q] && tv) crow[ca[q]] = nv[q];
				}
				xdone_ = true;
			}
		}
		if (!xdone_) {
			for (int eb = e0; eb < e1; eb += 32) {
				int4 rec = make_int4(0, 0, 0, 0);
				if (eb + lane < e1) rec = (eb + lane - e0 < T2_EXC_SMEM) ? excs[eb + lane - e0] : p.exc[eb + lane];
				const int cnt = min(32, e1 - eb);
				for (int j = 0; j < cnt; j++) {
					int rx = __shfl_sync(0xffffffffu, rec.x, j);
					int ry = __shfl_sync(0xffffffffu, rec.y, j);
					int rz = __shfl_sync(0xffffffffu, rec.z, j);
					int rw = __shfl_sync(0xffffffffu, rec.w, j);
					int col = ry - kb;
					if (col >= 0 && col < KC) {
						int row = rx - rt0 * 16;
						const float v1 = __int_as_float(rz), v2 = __int_as_float(rw);
						for (int t = lane; t < m; t += 32) {
							float xv = __bfloat162float(*(const __nv_bfloat16*)(xs + t * XS + col * 2));
							const int ci_ = t * R + (XSW ? (row ^ (t & 7)) : row);
							float cv = corr[ci_];
							cv = fmaf(xv, v1, cv);
							cv = fmaf(xv, v2, cv);
							corr[ci_] = cv;
						}
					}
				}
			}
		}
	} else if (warp < nactive) {
		const uint32_t xs_base = smem_u32(xs);
		uint32_t loff[(NT + 1) / 2];
		make_loff<NT>(loff, lane, m, XS);
		float acc[MAXRPW][NT][4];
#pragma unroll
		for (int j = 0; j < MAXRPW; j++)
#pragma unroll
			for (int a = 0; a < NT; a++) { acc[j][a][0] = acc[j][a][1] = acc[j][a][2] = acc[j][a][3] = 0.f; }
		const int g = lane >> 2, t4 = lane & 3;
		const int my_rt = modeA ? warp / WPR : warp;
		const int ph = modeA ? warp % WPR : 0;
		mbar_wait(xbar, 0);
		for (int s = 0; s < nstages; s++) {
			const int slot = s % NS;
			mbar_wait(&full[slot], (s / NS) & 1);
			const uint8_t* sb = ring + (size_t)slot * STAGE;
			if (modeA) {
				int par = 0;
				for (int ul = ph; ul < UPS; ul += WPR, par ^= 1) {
					const uint4* src = (const uint4*)(sb + (size_t)(ul * RT + my_rt) * UB) + lane;
					uint4 d[NPART];
#pragma unroll
					for (int j = 0; j < NPART; j++) d[j] = src[j * 32];
					if (MAXRPW >= 2 && par) unit_mma<NT, FMT>(acc[MAXRPW >= 2 ? 1 : 0], d, xs_base, loff, (s * UPS + ul) * 128);
					else unit_mma<NT, FMT>(acc[0], d, xs_base, loff, (s * UPS + ul) * 128);
				}
			} else {
				for (int ul = 0; ul < UPS; ul++) {
#pragma unroll
					for (int j = 0; j < MAXRPW; j++) {
						if (j < RPW) {
							const uint4* src = (const uint4*)(sb + (size_t)(ul * RT + my_rt + j * NC) * UB) + lane;
							uint4 d[NPART];
#pragma unroll
							for (int jj = 0; jj < NPART; jj++) d[jj] = src[jj * 32];
							unit_mma<NT, FMT>(acc[j], d, xs_base, loff, (s * UPS + ul) * 128);
						}
					}
				}
			}
			__syncwarp();
			if (lane == 0) mbar_arrive(&empty[slot]);
		}
		if (modeA && MAXRPW >= 2) {
#pragma unroll
			for (int a = 0; a < NT; a++) {
				acc[0][a][0] += acc[MAXRPW >= 2 ? 1 : 0][a][0]; acc[0][a][1] += acc[MAXRPW >= 2 ? 1 : 0][a][1];
				acc[0][a][2] += acc[MAXRPW >= 2 ? 1 : 0][a][2]; acc[0][a][3] += acc[MAXRPW >= 2 ? 1 : 0][a][3];
			}
		}
		if (modeA && WPR > 1) {
			float* wsp = wslot + warp * (NT * 8 * 16);
#pragma unroll
			for (int a = 0; a < NT; a++) {
				int tok = a * 8 + 2 * t4;
				wsp[tok * 16 + g] = acc[0][a][0];
				wsp[(tok + 1) * 16 + g] = acc[0][a][1];
				wsp[tok * 16 + g + 8] = acc[0][a][2];
				wsp[(tok + 1) * 16 + g + 8] = acc[0][a][3];
			}
		} else {
#pragma unroll
			for (int j = 0; j < MAXRPW; j++) {
				if (j < RPW) {
					const int rt = my_rt + j * NC;
#pragma unroll
					for (int a = 0; a < NT; a++) {
						int tok = a * 8 + 2 * t4;
						int row = rt * 16 + g;
						part[tok * S + row] = acc[j][a][0];
						part[(tok + 1) * S + row] = acc[j][a][1];
						part[tok * S + row + 8] = acc[j][a][2];
						part[(tok + 1) * S + row + 8] = acc[j][a][3];
					}
				}
			}
		}
	}
	__syncthreads();
	const int nbase = rt0 * 16;
	auto total_at = [&](int t, int r) -> float {
		float v = corr[t * R + (XSW ? (r ^ (t & 7)) : r)];
		if (modeA && WPR > 1) {
			int rtl = r >> 4, rr = r & 15;
			for (int q = 0; q < WPR; q++) v += wslot[(rtl * WPR + q) * (NT * 8 * 16) + t * 16 + rr];
		} else {
			v += part[t * S + r];
		}
		return v;
	};
	auto store4 = [&](int t, int r, float4 v) {
		v.x *= p.scale; v.y *= p.scale; v.z *= p.scale; v.w *= p.scale;
		if constexpr (OUTF32) {
			*(float4*)((float*)p.out + (size_t)t * p.ldo + nbase + r) = v;
		} else {
			__nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
			uint2 pk; pk.x = *(uint32_t*)&a; pk.y = *(uint32_t*)&b;
			*(uint2*)((__nv_bfloat16*)p.out + (size_t)t * p.ldo + nbase + r) = pk;
		}
	};
	const int nq = R / 4;
	{
		for (int idx = tid; idx < m * nq; idx += NTH) {
			int t = idx / nq, r = (idx - t * nq) * 4;
			if (nbase + r < p.n) {
				float* dst = (float*)p.out + (size_t)t * p.ldo + nbase + r;
				asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(total_at(t, r) * p.scale), "f"(total_at(t, r + 1) * p.scale),
					"f"(total_at(t, r + 2) * p.scale), "f"(total_at(t, r + 3) * p.scale) : "memory");
			}
		}
		return;
	}
	if (GS > 1) {
		for (int idx = tid; idx < m * nq; idx += NTH) {
			int t = idx / nq, r = (idx - t * nq) * 4;
			if (nbase + r < p.n) {
				float* dst = p.ws + (size_t)t * p.n + nbase + r;
				asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(total_at(t, r)), "f"(total_at(t, r + 1)), "f"(total_at(t, r + 2)), "f"(total_at(t, r + 3)) : "memory");
			}
		}
		__threadfence();
		__syncthreads();
		if (tid == 0) is_last = (atomicAdd(&p.cnt[grp], 1) == GS - 1);
		__syncthreads();
		if (!is_last) return;
		__threadfence();
		for (int idx = tid; idx < m * nq; idx += NTH) {
			int t = idx / nq, r = (idx - t * nq) * 4;
			if (nbase + r < p.n) {
				float4* src = (float4*)(p.ws + (size_t)t * p.n + nbase + r);
				float4 v = __ldcg(src);
				__stcg(src, make_float4(0.f, 0.f, 0.f, 0.f));
				store4(t, r, v);
			}
		}
		if (tid == 0) p.cnt[grp] = 0;
		return;
	}
	if (cs > 1) {
		const int rows_per = R / cs;
		const int nqo = rows_per / 4;
		for (int idx = tid; idx < m * cs * nqo; idx += NTH) {
			int t = idx / (cs * nqo), rem = idx - t * cs * nqo;
			int owner = rem / nqo, j = (rem - owner * nqo) * 4;
			int r = owner * rows_per + j;
			float4 v = make_float4(total_at(t, r), total_at(t, r + 1), total_at(t, r + 2), total_at(t, r + 3));
			uint32_t local = smem_u32(&recv[(rank * m + t) * rows_per + j]);
			uint32_t remote;
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(owner));
			asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
		}
		asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
		for (int idx = tid; idx < m * nqo; idx += NTH) {
			int t = idx / nqo, j = (idx - t * nqo) * 4;
			int r = rank * rows_per + j;
			if (nbase + r < p.n) {
				float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
				for (int q = 0; q < cs; q++) {
					const float* rp = &recv[(q * m + t) * rows_per + j];
					v.x += rp[0]; v.y += rp[1]; v.z += rp[2]; v.w += rp[3];
				}
				store4(t, r, v);
			}
		}
		return;
	}
	for (int idx = tid; idx < m * nq; idx += NTH) {
		int t = idx / nq, r = (idx - t * nq) * 4;
		if (nbase + r < p.n) store4(t, r, make_float4(total_at(t, r), total_at(t, r + 1), total_at(t, r + 2), total_at(t, r + 3)));
	}
}

template<int NT, int FMT, bool OUTF32, int MAXRPW, int MA, int FIXED>
void launch_t2e(const T2Params& p, cudaStream_t st) {
	constexpr int NCM = 12;
	constexpr int UB = UnitInfo<FMT>::BYTES;
	T2Smem L = t2_layout<NT, UB>(p.m, p.RT, p.KU, p.CS, p.ns, p.ups, p.nc);
	int rts = (p.n + 15) / 16;
	int grid = ((rts + p.RT - 1) / p.RT) * (p.CS > 1 ? p.CS : p.GS);
	auto kern = t2e_kernel<NT, FMT, OUTF32, NCM, MAXRPW, MA, FIXED>;
	cudaError_t e0 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L.total);
	TORCH_CHECK(e0 == cudaSuccess, "t2 smem attr: ", cudaGetErrorString(e0), " smem=", L.total);
	cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
	if (p.CS > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(grid);
	cfg.blockDim = dim3((NCM + 2) * 32);
	cfg.dynamicSmemBytes = L.total;
	cfg.stream = st;
	cudaLaunchAttribute attr[2];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = p.CS; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
	attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[1].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr; cfg.numAttrs = (p.pdl & 15) ? 2 : 1;
	cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);
	TORCH_CHECK(e == cudaSuccess, "t2 launch: ", cudaGetErrorString(e));
}
"""

_PJpd2 = r"""
	TORCH_CHECK(fmt == FMT_C12 && k == 8192 && CS == 1,
		"fixed projection: format/config mismatch");
	if (n == 4096 && p.m > 8 && p.m <= 16 && RT == 16 && KU == 16 && GS == 8 && nc == 8 && ns == 3 && ups == 1) {
		launch_t2<2, FMT_C12, true, 2, 0, 1>(p, st);
	} else if (n == 2304 && p.m > 8 && p.m <= 32 && RT == 18 && KU == 8 && GS == 16 && nc == 9 && ns == 3 && ups == 1) {
		if (p.m <= 16) launch_t2<2, FMT_C12, true, 2, 0, 2>(p, st);
		else launch_t2<4, FMT_C12, true, 2, 0, 2>(p, st);
	} else if (n == 2304 && p.m > 0 && p.m <= 8 && RT == 9 && KU == 16 && GS == 8 && nc == 9 && (ns == 3 || ns == 4) && ups == 2) {
		if (ns == 3) { if (!((p.pdl >> 30) & 1)) launch_t2<1, FMT_C12, true, 2, 1, 9>(p, st); else launch_t2e<1, FMT_C12, true, 2, 1, 9>(p, st); }
		else launch_t2<1, FMT_C12, true, 2, 1, 3>(p, st);
	} else TORCH_CHECK(false, "fixed projection: unsupported geometry");
}
"""

_PJu34 = r"""
template<int NT, int FMT, bool OUTF32, int NCM, int MAXRPW, int MA>
"""

_PJu35 = r"""
	const int NC = p.nc;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	constexpr int cs = 1;
	const int GS = p.GS;
	const int nsplit = cs > 1 ? cs : GS;
	int rank = 0;
	if (cs > 1) { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); rank = r; }
	else rank = blockIdx.x % GS;
	const int grp = blockIdx.x / nsplit;
	const int RT = p.RT, KU = p.KU, NS = p.ns, UPS = p.ups;
"""

_PJu36 = r"""
	}
"""

_PJu37 = r"""
				asm volatile("griddepcontrol.wait;" ::: "memory");
			}
			mbar_expect(xbar, (uint32_t)(m * kvalid * 2));
			for (int t = 0; t < m; t++) tma_load(xs + t * XS, p.x + (size_t)t * p.ldx + kb, kvalid * 2, xbar);
"""

_PJu38 = r"""
		if (lane == 0) {
"""

_PJu39 = r"""
	if ((p.pdl & 15) && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
"""

_PJu40 = r"""
template<int NT, int FMT, bool OUTF32, int MAXRPW, int MA>
"""

_PJu41 = r"""
	auto kern = t2_kernel<NT, FMT, OUTF32, NCM, MAXRPW, MA>;
"""

_PJu42 = r"""
	else if (upw == 2) { if (evf) GR2_L(2, true) else GR2_L(2, false) }
"""

_PJu43 = r"""
#define T2_NT(FMTV, F32V) \
		if (nt == 1) { if (ma) launch_t2<1, FMTV, F32V, 2, 1>(p, st); else launch_t2<1, FMTV, F32V, 2, 0>(p, st); } \
		else if (nt == 2) { if (ma) launch_t2<2, FMTV, F32V, 2, 1>(p, st); else launch_t2<2, FMTV, F32V, 2, 0>(p, st); } \
		else { if (ma) launch_t2<4, FMTV, F32V, 2, 1>(p, st); else launch_t2<4, FMTV, F32V, 2, 0>(p, st); }
	if (fmt == FMT_C12) { T2_NT(FMT_C12, true) }
	else if (fmt == FMT_HILO) { T2_NT(FMT_HILO, true) }
	else TORCH_CHECK(false, "t2: unsupported fmt/out");
}
"""

# Skinny projection source for shapes given at run time.
PROJ_CUDA = _PJ0 + _PJu34 + _PJ2 + _PJu35 + _PJ4 + _PJ5 + _PJu36 + _PJ8 + _PJu37 + _PJ10 + _PJ11 + _PJu38 + _PJ13 + _PJ14 + _PJ15 + _PJ16 + _PJ17 + _PJ18 + _PJu39 + _PJ20 + _PJu40 + _PJ22 + _PJu41 + _PJ24 + _PJu42 + _PJ25 + _PJu43
PROJ_CPP = r"""
void skinny_t2(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc,
	torch::Tensor ws, torch::Tensor cnt, int64_t n, int64_t k, int64_t RT, int64_t KU, int64_t CS, int64_t GS,
	int64_t fmt, double scale, int64_t ns, int64_t nc, int64_t ups, int64_t accum, int64_t pdl);

int64_t t2_smem_bytes(int64_t m, int64_t RT, int64_t KU, int64_t CS, int64_t ns, int64_t ups, int64_t nc, int64_t fmt);
void gsk_router2(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t n, int64_t k, int64_t upw, int64_t evf, int64_t pdl);
"""

FMT_RAW, FMT_C12, FMT_HILO = 0, 1, 2
WIN0 = 56
ACCUM_CFG = {
	("qkv_gate", 16): dict(RT=18, KU=8, CS=1, GS=16, NC=9, UPS=1, NS=3),
	("qkv_gate", 32): dict(RT=18, KU=8, CS=1, GS=16, NC=9, UPS=1, NS=3),
	("pooler", 16): dict(RT=16, KU=16, CS=1, GS=8, NC=8, UPS=1, NS=3),
	("pooler", 32): dict(RT=16, KU=16, CS=1, GS=8, NC=8, UPS=1, NS=3),
	("unpooler", 16): dict(RT=16, KU=16, CS=1, GS=4, NC=8, UPS=1, NS=6),
	("unpooler", 32): dict(RT=16, KU=16, CS=1, GS=4, NC=8, UPS=1, NS=5),
	("qkv_gate", 8): dict(RT=9, KU=16, CS=1, GS=8, NC=9, UPS=2, NS=3),
	("pooler", 8): dict(RT=8, KU=32, CS=1, GS=4, NC=8, UPS=2, NS=7),
	("pooler", 1): dict(RT=2, KU=128, CS=1, GS=1, NC=8, UPS=16, NS=4),
	("o", 16): dict(RT=4, KU=8, CS=1, GS=2, NC=4, UPS=2, NS=2),
}

def _bits_to_bf16(bits):
	b = bits & 0xFFFF
	b = (b ^ 0x8000) - 0x8000
	return b.to(torch.int16).view(torch.bfloat16)

def _frag_order(device):
	ks = torch.arange(4, device=device).view(4, 1, 1)
	lane = torch.arange(32, device=device).view(1, 32, 1)
	i = torch.arange(8, device=device).view(1, 1, 8)
	g, t4 = lane >> 2, lane & 3
	row = g + 8 * ((i >> 1) & 1)
	col = ks * 16 + 2 * t4 + (i & 1) + 8 * (i >> 2)
	return (row * 64 + col).reshape(-1)

def to_units(w):
	n, k = w.shape
	n_rt, n_ku = (n + 15) // 16, (k + 63) // 64
	if n_rt * 16 != n or n_ku * 64 != k:
		wp = torch.zeros((n_rt * 16, n_ku * 64), dtype=w.dtype, device=w.device)
		wp[:n, :k] = w
		w = wp
	u = w.view(n_rt, 16, n_ku, 64).permute(0, 2, 1, 3).reshape(n_rt, n_ku, 1024)
	return u[:, :, _frag_order(w.device)].contiguous()

# Weight packing for the skinny projections: hi and lo BF16 halves, or C12 below.
def pack_hilo(w32):
	hi = w32.to(torch.bfloat16)
	lo = (w32 - hi.float()).to(torch.bfloat16)
	return torch.stack([to_units(hi), to_units(lo)], dim=2).view(torch.uint8)

# C12 packing: 12 bits per BF16 value (4-bit code, low byte), values outside the window in an exception list.
def pack_c12(w, max_exc_frac=0.01):
	n, k = w.shape
	dev = w.device
	wf = w.float()
	if not torch.isfinite(wf).all():
		return None
	bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
	if bool((bits == 0x8000).any()):
		return None
	pair = (bits >> 8) & 0x7F
	hist = torch.bincount(pair.reshape(-1), minlength=128).double()
	win = torch.stack([hist[p:p + 8].sum() for p in range(121)])
	p0 = int(win.argmax())
	shift = 2 * (WIN0 - p0)
	if abs(shift) > 100:
		return None
	v = w.double() * (2.0 ** shift)
	if not torch.isfinite(v).all():
		return None
	vb = v.to(torch.bfloat16)
	exact = vb.double() == v
	vbits = vb.view(torch.int16).to(torch.int32) & 0xFFFF
	s = vbits >> 15
	vpair = (vbits >> 8) & 0x7F
	inwin = exact & (vpair >= WIN0) & (vpair < WIN0 + 8)
	n_exc = int((~inwin).sum())
	if n_exc > max_exc_frac * n * k:
		return None
	big = v.abs() >= 2.0
	idx = torch.where(inwin, vpair - WIN0, torch.where(big, 7, 0))
	low = torch.where(inwin, vbits & 0xFF, torch.where(big, 0xFF, 0x00))
	code = (s << 3) | idx
	er, ec = (~inwin).nonzero(as_tuple=True)
	dec = _bits_to_bf16((s[er, ec] << 15) | ((idx[er, ec] + WIN0) << 8) | low[er, ec]).double()
	vt = v[er, ec]
	d32 = (vt - dec).float().double()
	t_s = dec + d32
	t_b = t_s - dec
	t_e = (dec - (t_s - t_b)) + (d32 - t_b)
	single = (t_s == vt) & (t_e == 0)
	if not bool(single.all()):
		return None
	val1 = torch.where(single, d32, -dec).float()
	want2 = torch.where(single, torch.zeros_like(vt), vt)
	val2 = want2.float()
	if not bool((val2.double() == want2).all()):
		return None
	order = torch.argsort(er.long() * (k + 1) + ec.long())
	er, ec, val1, val2 = er[order], ec[order], val1[order], val2[order]
	n_rt = (n + 15) // 16
	counts = torch.bincount((er // 16).long(), minlength=n_rt)
	exc_ptr = torch.zeros(n_rt + 1, dtype=torch.int32, device=dev)
	exc_ptr[1:] = torch.cumsum(counts, 0).to(torch.int32)
	exc = torch.stack([er.to(torch.int32), ec.to(torch.int32), val1.view(torch.int32), val2.view(torch.int32)], dim=1).contiguous()
	codes = to_units(code.to(torch.int16)).view(-1, 4, 32, 8).to(torch.int32)
	lows = to_units(low.to(torch.int16)).view(-1, 4, 32, 8).to(torch.int32)
	nu = codes.shape[0]
	lo_parts = lows.view(nu, 2, 2, 32, 8).permute(0, 1, 3, 2, 4).reshape(nu, 1024).to(torch.uint8)
	sgn, ix = codes >> 3, codes & 7
	b = torch.arange(4, device=dev)
	byte = (sgn[..., b] << 7) | ix[..., b] | (sgn[..., 4 + b] << 3) | (ix[..., 4 + ((b + 1) % 4)] << 4)
	nib = byte.permute(0, 2, 1, 3).reshape(nu, 512).to(torch.uint8)
	units = torch.cat([lo_parts, nib], dim=1).view(n_rt, (k + 63) // 64, 1536).contiguous()
	return dict(units=units, exc=exc, exc_ptr=exc_ptr, scale=2.0 ** (-shift))

# Reorders packed units into per-CTA regions of RT rows by KU units.
def region_pack(units, RT, KU, nsplit, nrt):
	u = units[:nrt]
	n_ku, UB = u.shape[1], u.shape[2]
	assert n_ku == KU * nsplit
	ngrp = (nrt + RT - 1) // RT
	if ngrp * RT != nrt:
		u = torch.cat([u, torch.zeros((ngrp * RT - nrt, n_ku, UB), dtype=u.dtype, device=u.device)], 0)
	return u.reshape(ngrp, RT, nsplit, KU, UB).permute(0, 2, 3, 1, 4).contiguous().view(-1)

# Exception list per region.
def region_exceptions(exc, exc_ptr, RT, KU, nsplit, nrt):
	nexc = int(exc_ptr[nrt].item())
	e = exc[:nexc]
	nb = ((nrt + RT - 1) // RT) * nsplit
	dev = exc_ptr.device
	if nexc:
		b = (e[:, 0] // 16 // RT) * nsplit + (e[:, 1] // 64 // KU)
		order = torch.argsort(b, stable=True)
		e = e[order].contiguous()
		counts = torch.bincount(b[order].long(), minlength=nb)
	else:
		e = torch.zeros((1, 4), dtype=torch.int32, device=dev)
		counts = torch.zeros(nb, dtype=torch.long, device=dev)
	ptr = torch.zeros(nb + 1, dtype=torch.int32, device=dev)
	ptr[1:] = torch.cumsum(counts, 0).to(torch.int32)
	return ptr, e

_PJ11x = r"""
		}
#define UBX0 0
	} else if (warp == NCM + 1 || (FIXED == 3 && warp >= NC + UBX0 && warp < NCM)) {
		constexpr int NXW = FIXED == 3 ? 1 + NCM - NC - UBX0 : 1;
		const int xw = warp == NCM + 1 ? 0 : 1 + warp - NC - UBX0;
		const int e0 = p.exc_ptr[blockIdx.x], e1 = p.exc_ptr[blockIdx.x + 1];
"""

_PJ12x = r"""
		if (lane == 0 && warp == NCM + 1 && !(((p.pdl >> 29) & 1) && ((p.pdl >> 24) & 1) && (p.pdl & 15) == 3)) {
"""

_PJ14x = r"""
		for (int eb = e0; eb < e1; eb += 32) {
			int4 rec = make_int4(0, 0, 0, 0);
			if (eb + lane < e1) rec = (eb + lane - e0 < T2_EXC_SMEM) ? excs[eb + lane - e0] : p.exc[eb + lane];
			const int cnt = min(32, e1 - eb);
			for (int j = 0; j < cnt; j++) {
				int rx = __shfl_sync(0xffffffffu, rec.x, j);
				int ry = __shfl_sync(0xffffffffu, rec.y, j);
				int rz = __shfl_sync(0xffffffffu, rec.z, j);
				int rw = __shfl_sync(0xffffffffu, rec.w, j);
				int col = ry - kb;
				if (col >= 0 && col < KC && (NXW == 1 || (rx - rt0 * 16) % NXW == xw)) {
					int row = rx - rt0 * 16;
					const float v1 = __int_as_float(rz), v2 = __int_as_float(rw);
					for (int t = lane; t < m; t += 32) {
						float xv = __bfloat162float(*(const __nv_bfloat16*)(xs + t * XS + col * 2));
"""

_PJ0pfc5 = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#define FMT_RAW 0
#define FMT_C12 1
#define FMT_HILO 2
template<int FMT> struct UnitInfo;
template<> struct UnitInfo<FMT_RAW> { static constexpr int BYTES = 2048; };
template<> struct UnitInfo<FMT_C12> { static constexpr int BYTES = 1536; };
template<> struct UnitInfo<FMT_HILO> { static constexpr int BYTES = 4096; };
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }

__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t ph) {
	asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(b)), "r"(ph) : "memory");
}

__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
		:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void tma_load_evf(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
		:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}

__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t b, uint32_t c) {
	uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* g) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(g) : "memory");
}

template<int FMT>
__device__ __forceinline__ void decode_ks(const uint4* d, int ks, uint32_t* A, uint32_t* Alo) {
	if constexpr (FMT == FMT_RAW) {
		A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
	} else if constexpr (FMT == FMT_HILO) {
		A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
		Alo[0] = d[4 + ks].x; Alo[1] = d[4 + ks].y; Alo[2] = d[4 + ks].z; Alo[3] = d[4 + ks].w;
	} else {
		const uint4 lo = d[ks >> 1];
		uint32_t w0 = (ks & 1) ? lo.z : lo.x;
		uint32_t w1 = (ks & 1) ? lo.w : lo.y;
		uint32_t N = (ks == 0) ? d[2].x : (ks == 1) ? d[2].y : (ks == 2) ? d[2].z : d[2].w;
		uint32_t R = __funnelshift_l(N, N, 4);
		uint32_t H1 = lop_and_or(R, 0x87878787u, 0x38383838u);
		uint32_t H0 = lop_and_or(N, 0x87878787u, 0x38383838u);
		A[2] = __byte_perm(w1, H1, 0x5140);
		A[3] = __byte_perm(w1, H1, 0x7362);
		A[0] = __byte_perm(w0, H0, 0x5140);
		A[1] = __byte_perm(w0, H0, 0x7362);
	}
}

template<int NT, int FMT>
__device__ __forceinline__ void unit_mma(float (*acc)[4], const uint4* d, uint32_t xs_base, const uint32_t* loff, uint32_t kbyte) {
	uint32_t A[4][4], Alo[4][4];
#pragma unroll
	for (int ks = 0; ks < 4; ks++) decode_ks<FMT>(d, ks, A[ks], Alo[ks]);
	if constexpr (NT == 1) {
#pragma unroll
		for (int h = 0; h < 2; h++) {
			uint32_t b0, b1, b2, b3;
			ldsm4(xs_base + loff[0] + kbyte + h * 64, b0, b1, b2, b3);
			mma16816(acc[0], A[2 * h], b0, b1);
			mma16816(acc[0], A[2 * h + 1], b2, b3);
			if constexpr (FMT == FMT_HILO) {
				mma16816(acc[0], Alo[2 * h], b0, b1);
				mma16816(acc[0], Alo[2 * h + 1], b2, b3);
			}
		}
	} else {
#pragma unroll
		for (int ks = 0; ks < 4; ks++) {
#pragma unroll
			for (int pp = 0; pp < NT / 2; pp++) {
				uint32_t b0, b1, b2, b3;
				ldsm4(xs_base + loff[pp] + kbyte + ks * 32, b0, b1, b2, b3);
				mma16816(acc[2 * pp], A[ks], b0, b1);
				mma16816(acc[2 * pp + 1], A[ks], b2, b3);
				if constexpr (FMT == FMT_HILO) {
					mma16816(acc[2 * pp], Alo[ks], b0, b1);
					mma16816(acc[2 * pp + 1], Alo[ks], b2, b3);
				}
			}
		}
	}
}

template<int NT>
__device__ __forceinline__ void make_loff(uint32_t* loff, int lane, int m, int XS) {
	const int mi = lane >> 3, r = lane & 7;
	if constexpr (NT == 1) {
		int row = (r < m) ? r : 0;
		loff[0] = row * XS + mi * 16;
	} else {
#pragma unroll
		for (int pp = 0; pp < NT / 2; pp++) {
			int tok = (pp * 2 + (mi >> 1)) * 8 + r;
			int row = (tok < m) ? tok : 0;
			loff[pp] = row * XS + (mi & 1) * 16;
		}
	}
}

struct T2Params {
	const uint8_t* w;
	const __nv_bfloat16* x;
	void* out;
	const int* exc_ptr;
	const int4* exc;
	float* ws;
	int* cnt;
	int ldx, ldo;
	int m, n, k;
	int RT, KU, CS, GS;
	int ns, ups, nc;
	float scale;
	int accum;
	int pdl;
};

#define T2_EXC_SMEM 512

struct T2Smem {
	int XS, S, R, KC, WPR, RPW;
	size_t ring, xs, part, corr, wslot, recv, excs, bars, total;
};

template<int NT, int UB>
__host__ __device__ inline T2Smem t2_layout(int m, int RT, int KU, int CS, int NS, int UPS, int NC) {
	T2Smem L;
	L.R = RT * 16; L.KC = KU * 64; L.XS = L.KC * 2 + 16;
	L.S = L.R + ((L.R % 32 == 0) ? 4 : 20);
	L.WPR = RT <= NC ? NC / RT : 1; L.RPW = RT > NC ? RT / NC : 1;
	size_t o = 0;
	L.ring = o; o += (size_t)NS * UPS * RT * UB;
	L.xs = o; o += ((size_t)m * L.XS + 127) & ~(size_t)127;
	L.part = o; o += (size_t)NT * 8 * L.S * 4;
	L.corr = o; o += ((size_t)m * L.R * 4 + 15) & ~(size_t)15;
	L.wslot = o; o += (L.WPR > 1) ? (size_t)NC * NT * 8 * 16 * 4 : 0;
	L.recv = o; o += (CS > 1) ? (size_t)CS * m * (L.R / CS) * 4 : 0;
	L.excs = o; o += (size_t)T2_EXC_SMEM * 16;
	L.bars = o; o += (size_t)(2 * NS + 3) * 8;
	L.total = o;
	return L;
}
"""

# Skinny projection source compiled for fixed shapes (FIXED template parameter).
PROJ_FAST_CUDA = _PJ0pfc5 + _PJ1 + _PJ2 + _PJ3 + _PJ4 + _PJ5 + _PJ6 + _PJ7 + _PJ8 + _PJ9 + _PJ10 + _PJ11x + _PJ12x + _PJ13 + _PJ14x + _PJ15 + _PJ16 + _PJ17 + _PJ18 + _PJ19 + _PJ20 + _PJ21 + _PJ22 + _PJ23 + _PJ24 + _PJ25 + _PJ26
_PROJ_FAST = None

def _proj_fast_ext():
	global _PROJ_FAST
	if _PROJ_FAST is None:
		_PROJ_FAST = load_inline(name="layer_bf16proj_fixed_all_6e11542e_wse1f_ex_a4ww_a14et_utt_u363_c5ph",
			cpp_sources=PROJ_CPP, cuda_sources=PROJ_FAST_CUDA, functions=["skinny_t2"],
			extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
	return _PROJ_FAST

# Skinny projection source for the fixed QKV shapes, with t2e_kernel.
PROJ_Q8_CUDA = _PJ0 + _PJ1 + _PJ2 + _PJu27 + _PJ4 + _PJu28 + _PJ5 + _PJ6 + _PJ8 + _PJ9 + _PJ10 + _PJu29 + _PJ11 + _PJ12 + _PJ13 + _PJu30 + _PJ14 + _PJu31 + _PJ16 + _PJu32 + _PJ18 + _PJ20 + _PJpd1 + _PJ21 + _PJ22 + _PJ23 + _PJ24 + _PJ25 + _PJpd2
_PROJ_Q8 = None

def _proj_q8_ext():
	global _PROJ_Q8
	if _PROJ_Q8 is None:
		_PROJ_Q8 = load_inline(name="layer_bf16proj_fixed_pq8_76f1189b_q8e_h2tf_fx_a8qm_pdq",
			cpp_sources=PROJ_CPP, cuda_sources=PROJ_Q8_CUDA, functions=["skinny_t2"],
			extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
	return _PROJ_Q8

_PROJ = None

def _proj_ext():
	global _PROJ
	if _PROJ is None:
		_PROJ = load_inline(name="layer_bf16proj_t2s1m_ev_pw_g4_u2", cpp_sources=PROJ_CPP, cuda_sources=PROJ_CUDA,
			functions=["skinny_t2", "t2_smem_bytes", "gsk_router2"],
			extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
			verbose=False)
	return _PROJ

# Packs one projection's weights for a skinny kernel configuration.
def proj_prepare(w, cfg, c12=None):
	c12 = c12 or pack_c12(w)
	if c12 is None:
		return None
	n = w.shape[0]
	nrt = (n + 15) // 16
	nsplit = cfg["CS"] if cfg["CS"] > 1 else cfg["GS"]
	wr = region_pack(c12["units"], cfg["RT"], cfg["KU"], nsplit, nrt)
	eptr, eexc = region_exceptions(c12["exc"], c12["exc_ptr"], cfg["RT"], cfg["KU"], nsplit, nrt)
	dev = w.device
	return dict(w=wr, exc_ptr=eptr, exc=eexc, scale=c12["scale"], n=n, k=w.shape[1], cfg=dict(cfg),
		ws=torch.zeros(64 * n, dtype=torch.float32, device=dev),
		cnt=torch.zeros(nrt + 1, dtype=torch.int32, device=dev))

# Skinny projection with TMA weight staging and wgmma.
T2W_CUDA = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace c12rs {
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ uint4 lds128(uint32_t a) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
	return v;
}

__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t b, uint32_t c) {
	uint32_t d;
	asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
	return d;
}

__device__ __forceinline__ void decode(const uint4& l0, const uint4& l1, const uint4& nb, uint32_t* A) {
#pragma unroll
	for (int ks = 0; ks < 4; ++ks) {
		const uint4 lo = ks < 2 ? l0 : l1;
		const uint32_t w0 = (ks & 1) ? lo.z : lo.x;
		const uint32_t w1 = (ks & 1) ? lo.w : lo.y;
		const uint32_t N = ks == 0 ? nb.x : ks == 1 ? nb.y : ks == 2 ? nb.z : nb.w;
		const uint32_t H0 = lop_and_or(N, 0x87878787u, 0x38383838u);
		const uint32_t R = __funnelshift_l(N, N, 4);
		const uint32_t H1 = lop_and_or(R, 0x87878787u, 0x38383838u);
		A[4 * ks + 0] = __byte_perm(w0, H0, 0x5140);
		A[4 * ks + 1] = __byte_perm(w0, H0, 0x7362);
		A[4 * ks + 2] = __byte_perm(w1, H1, 0x5140);
		A[4 * ks + 3] = __byte_perm(w1, H1, 0x7362);
	}
}

__device__ __forceinline__ void fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }

template <int R> __device__ __forceinline__ void acc_fence(float* acc) {
#pragma unroll
	for (int r = 0; r < R; ++r) asm volatile("" : "+f"(acc[r]) :: "memory");
}

template <int R> __device__ __forceinline__ void reg_fence(uint32_t* a) {
#pragma unroll
	for (int r = 0; r < R; ++r) asm volatile("" : "+r"(a[r]) :: "memory");
}

__device__ __forceinline__ void wgmma_rs8(float* d, const uint32_t* a, uint64_t bd, int sc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bd), "r"(sc));
}

__device__ __forceinline__ void wgmma_rs16(float* d, const uint32_t* a, uint64_t bd, int sc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bd), "r"(sc));
}

__device__ __forceinline__ void wgmma_rs32(float* d, const uint32_t* a, uint64_t bd, int sc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
		"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bd), "r"(sc));
}

template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t bd, int sc) {
	static_assert(N == 8 || N == 16 || N == 32, "c12rs: N in {8, 16, 32}");
	if constexpr (N == 8) wgmma_rs8(d, a, bd, sc);
	else if constexpr (N == 16) wgmma_rs16(d, a, bd, sc);
	else wgmma_rs32(d, a, bd, sc);
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* tm, int c0, int c1, uint32_t bar) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
		:: "r"(dst), "l"((unsigned long long)tm), "r"(c0), "r"(c1), "r"(bar) : "memory");
}

}
#include <cudaTypedefs.h>
static PFN_cuTensorMapEncodeTiled_v12000 g_c12rs_encode = nullptr;

static inline bool c12rs_tmap_x(CUtensorMap* tm, const void* ptr, int rows, int cols, long long ld_elems, int box_rows) {
	if (!g_c12rs_encode) {
		cudaDriverEntryPointQueryResult q;
		cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_c12rs_encode, cudaEnableDefault, &q);
		if (!g_c12rs_encode) return false;
	}
	cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
	cuuint64_t strides[1] = {(cuuint64_t)ld_elems * 2};
	cuuint32_t box[2] = {64u, (cuuint32_t)box_rows};
	cuuint32_t es[2] = {1, 1};
	return g_c12rs_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
		CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
		CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

#define W_NOMMA 0
#define W_ST 0
__device__ long long g_t2w[1024 * 64];
__device__ __forceinline__ long long wtm() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ long long wclk() { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }

__device__ __forceinline__ void w_st_pred(long long* p, long long v, int c) {
	asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q st.global.u64 [%0], %1;\n}" :: "l"(p), "l"(v), "r"(c) : "memory");
}

__device__ __forceinline__ void w_mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(c12rs::su32(b)), "r"(c)); }

__device__ __forceinline__ void w_mbar_expect(uint64_t* b, uint32_t tx) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(c12rs::su32(b)), "r"(tx) : "memory");
}

__device__ __forceinline__ void w_mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(c12rs::su32(b)) : "memory"); }

__device__ __forceinline__ void w_mbar_arrive_pred(uint64_t* b, int c) {
	asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %1, 0;\n @q mbarrier.arrive.shared::cta.b64 _, [%0];\n}" :: "r"(c12rs::su32(b)), "r"(c) : "memory");
}

__device__ __forceinline__ void w_mbar_wait(uint64_t* b, uint32_t ph) {
	asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(c12rs::su32(b)), "r"(ph) : "memory");
}

__device__ __forceinline__ void w_tma(void* dst, const void* src, uint32_t bytes, uint64_t* bar, int evf, uint64_t pol) {
	if (evf)
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
			:: "r"(c12rs::su32(dst)), "l"(src), "r"(bytes), "r"(c12rs::su32(bar)), "l"(pol) : "memory");
	else
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
			:: "r"(c12rs::su32(dst)), "l"(src), "r"(bytes), "r"(c12rs::su32(bar)) : "memory");
}

struct T2WParams {
	const uint8_t* w;
	void* out;
	const int* exc_ptr;
	const int4* exc;
	int ldo, m, n, k, RT, KU, GS, ns, pdl;
	float scale;
};

#define W_EXC_SMEM 128
#define TX_G 4
#define TX_SW 1
struct T2WSmem { int R, KC, S; size_t ring, xs, part, corr, excs, bars, total; };

template <int NT>
__host__ __device__ inline T2WSmem t2w_layout(int RT, int KU, int NS, int m, bool pal) {
	T2WSmem L;
	L.R = RT * 16; L.KC = KU * 64; L.S = L.R + ((L.R % 32 == 0) ? 4 : 20);
	size_t o = 0;
	L.ring = o; o += (size_t)NS * RT * 1536;
	o = (o + 1023) & ~(size_t)1023;
	L.xs = o; o += (size_t)KU * NT * 8 * 128;
	if (pal) L.part = L.ring;
	else { L.part = o; o += (size_t)NT * 8 * L.S * 4; }
	L.corr = o; o += ((size_t)m * L.R * 4 + 15) & ~(size_t)15;
	L.excs = o; o += (size_t)W_EXC_SMEM * 16;
	L.bars = o; o += (size_t)(2 * NS + 3) * 8;
	L.total = o + 1024;
	return L;
}

__device__ __forceinline__ float w_xval(const uint8_t* xs, int MT, int t, int col) {
	const int u = col >> 6, c = (col >> 3) & 7;
	return __bfloat162float(*(const __nv_bfloat16*)(xs + (size_t)u * MT * 128 + t * 128 + ((c ^ (t & 7)) << 4) + (col & 7) * 2));
}

// Skinny projection with TMA weight staging and wgmma consumers.
template <int NT, int NWG, int TPW, bool PAL>
__global__ void __launch_bounds__((NWG * 4 + 2) * 32, 1) t2w_kernel(const __grid_constant__ CUtensorMap tmx, const T2WParams p) {
	constexpr int NC = NWG * 4;
	constexpr int NTH = (NC + 2) * 32;
	constexpr int UB = 1536;
	constexpr int MT = NT * 8;
	constexpr int NACC = NT * 4;
	extern __shared__ __align__(1024) uint8_t t2w_raw[];
	uint8_t* smem = t2w_raw + ((1024u - (c12rs::su32(t2w_raw) & 1023u)) & 1023u);
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const bool kost = W_ST && ((p.pdl >> 30) & 1);
	long long* KS = g_t2w + blockIdx.x * 64;
	if (kost && tid == 0) KS[0] = wtm();
	constexpr int GS = NWG == 2 ? 8 : 4, RT = 16, KU = 16, NS = NWG == 2 ? 3 : 5;
	const int m = p.m;
	const int rank = blockIdx.x % GS, grp = blockIdx.x / GS;
	const T2WSmem L = t2w_layout<NT>(RT, KU, NS, m, PAL);
	const int R = L.R, KC = L.KC, S = L.S;
	const int rt0 = grp * RT, kb = rank * KC;
	uint8_t* ring = smem + L.ring;
	uint8_t* xs = smem + L.xs;
	float* part = (float*)(smem + L.part);
	float* corr = (float*)(smem + L.corr);
	int4* excs = (int4*)(smem + L.excs);
	uint64_t* full = (uint64_t*)(smem + L.bars);
	uint64_t* empty = full + NS;
	uint64_t* xbar = full + 2 * NS;
	uint64_t* ebar = xbar + 1;
	const uint32_t STAGE = (uint32_t)RT * UB;
	const int nstages = KU;
	const bool wrr = (p.pdl >> 20) & 1;
	const size_t SSTR = wrr ? (size_t)gridDim.x * RT * UB : (size_t)RT * UB;
	const uint8_t* region = p.w + (size_t)blockIdx.x * (wrr ? (size_t)RT * UB : (size_t)KU * RT * UB);
	const int mode = p.pdl & 15;
	const int evf = (p.pdl >> 18) & 1;
	const int npre = min(NS, nstages);
	const int e0 = p.exc_ptr[blockIdx.x], e1 = p.exc_ptr[blockIdx.x + 1];
	if (tid == 0) {
		for (int s = 0; s < NS; s++) { w_mbar_init(&full[s], 1); w_mbar_init(&empty[s], NC); }
		w_mbar_init(xbar, 1);
		w_mbar_init(ebar, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		asm volatile("prefetch.tensormap [%0];" :: "l"((unsigned long long)&tmx) : "memory");
		uint64_t pol = 0;
		if (evf) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
		const int pq = (p.pdl >> 4) & 15;
		const int pw = mode == 1 ? (pq ? min(pq, npre) : npre) : min(pq, npre);
		if (mode == 1) {
			for (int s = 0; s < pw; s++) { w_mbar_expect(&full[s], STAGE); w_tma(ring + (size_t)s * STAGE, region + (size_t)s * SSTR, STAGE, &full[s], evf, pol); }
			asm volatile("griddepcontrol.wait;" ::: "memory");
		} else {
			asm volatile("griddepcontrol.wait;" ::: "memory");
			for (int s = 0; s < pw; s++) { w_mbar_expect(&full[s], STAGE); w_tma(ring + (size_t)s * STAGE, region + (size_t)s * SSTR, STAGE, &full[s], evf, pol); }
		}
		if (kost) KS[1] = wtm();
		w_mbar_expect(xbar, (uint32_t)(KU * MT * 128));
		for (int u = 0; u < KU; u++) c12rs::tma_load_2d(c12rs::su32(xs + (size_t)u * MT * 128), &tmx, kb + u * 64, 0, c12rs::su32(xbar));
		const int ne = min(e1 - e0, W_EXC_SMEM);
		if (ne > 0) { w_mbar_expect(ebar, (uint32_t)ne * 16); w_tma(excs, p.exc + e0, (uint32_t)ne * 16, ebar, 0, 0); }
		else w_mbar_arrive(ebar);
		for (int s = pw; s < npre; s++) { w_mbar_expect(&full[s], STAGE); w_tma(ring + (size_t)s * STAGE, region + (size_t)s * SSTR, STAGE, &full[s], evf, pol); }
	}
	for (int idx = tid; idx < m * R; idx += NTH) corr[idx] = 0.f;
	__syncthreads();
	if (warp == NC) {
		if (lane == 0) {
			uint64_t pol = 0;
			if (evf) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
			int slot = npre % NS, ph = npre / NS;
			for (int s = npre; s < nstages; s++) {
				w_mbar_wait(&empty[slot], (ph - 1) & 1);
				w_mbar_expect(&full[slot], STAGE);
				w_tma(ring + (size_t)slot * STAGE, region + (size_t)s * SSTR, STAGE, &full[slot], evf, pol);
				if (++slot == NS) { slot = 0; ++ph; }
			}
			if (kost) KS[6] = wtm();
		}
	} else if (warp == NC + 1) {
		w_mbar_wait(xbar, 0);
		w_mbar_wait(ebar, 0);
		const bool csw = TX_SW && (R & 31) == 0;
		if (e1 - e0 <= W_EXC_SMEM) {
			const bool tv = lane < m;
			const int tc = tv ? lane : 0;
			const int tsw = csw ? tc : 0;
			float* crow = corr + tc * R;
			for (int i = e0; i < e1; i += TX_G) {
				int rw[TX_G], ca[TX_G];
				bool ok[TX_G];
				float v1[TX_G], v2[TX_G], xv[TX_G], cv[TX_G], nv[TX_G];
#pragma unroll
				for (int q = 0; q < TX_G; q++) {
					const int4 r = excs[min(i + q, e1 - 1) - e0];
					const int col = r.y - kb;
					const int row = r.x - rt0 * 16;
					ok[q] = i + q < e1 && col >= 0 && col < KC;
					rw[q] = row;
					v1[q] = __int_as_float(r.z);
					v2[q] = __int_as_float(r.w);
					ca[q] = ok[q] ? (row ^ tsw) : 0;
					xv[q] = w_xval(xs, MT, tc, ok[q] ? col : 0);
					cv[q] = crow[ca[q]];
				}
#pragma unroll
				for (int q = 0; q < TX_G; q++) {
					float b = cv[q];
#pragma unroll
					for (int k = 0; k < q; k++) b = (ok[k] && rw[k] == rw[q]) ? nv[k] : b;
					b = fmaf(xv[q], v1[q], b);
					nv[q] = fmaf(xv[q], v2[q], b);
				}
#pragma unroll
				for (int q = 0; q < TX_G; q++)
					if (ok[q] && tv) crow[ca[q]] = nv[q];
			}
		} else {
			for (int eb = e0; eb < e1; eb += 32) {
				int4 rec = make_int4(0, 0, 0, 0);
				if (eb + lane < e1) rec = (eb + lane - e0 < W_EXC_SMEM) ? excs[eb + lane - e0] : p.exc[eb + lane];
				const int cnt = min(32, e1 - eb);
				for (int j = 0; j < cnt; j++) {
					int rx = __shfl_sync(0xffffffffu, rec.x, j);
					int ry = __shfl_sync(0xffffffffu, rec.y, j);
					int rz = __shfl_sync(0xffffffffu, rec.z, j);
					int rw = __shfl_sync(0xffffffffu, rec.w, j);
					int col = ry - kb;
					if (col >= 0 && col < KC) {
						int row = rx - rt0 * 16;
						const float v1 = __int_as_float(rz), v2 = __int_as_float(rw);
						for (int t = lane; t < m; t += 32) {
							float xv = w_xval(xs, MT, t, col);
							const int ci = t * R + (csw ? (row ^ t) : row);
							float cv = corr[ci];
							cv = fmaf(xv, v1, cv);
							cv = fmaf(xv, v2, cv);
							corr[ci] = cv;
						}
					}
				}
			}
		}
		if (kost && lane == 0) { KS[7] = wtm(); KS[10] = e1 - e0; }
	} else {
		float acc[TPW][NACC];
#pragma unroll
		for (int j = 0; j < TPW; j++)
#pragma unroll
			for (int r = 0; r < NACC; r++) acc[j][r] = 0.f;
		uint32_t A0[TPW][16], A1[TPW][16];
#pragma unroll
		for (int j = 0; j < TPW; j++)
#pragma unroll
			for (int q = 0; q < 16; q++) { A0[j][q] = 0u; A1[j][q] = 0u; }
		int rtj[TPW], svj[TPW];
#pragma unroll
		for (int j = 0; j < TPW; j++) { rtj[j] = j * NC + warp; svj[j] = rtj[j] < RT; if (!svj[j]) rtj[j] = RT - 1; }
		const uint32_t xs0 = c12rs::su32(xs), ring0 = c12rs::su32(ring);
		uint32_t xdc = ((xs0 & 0x3FFFFu) >> 4) | 0x10000u;
		const int st0 = kost && warp == 0 && lane == 0;
		w_mbar_wait(xbar, 0);
		if (st0) KS[2] = wtm();
		long long kow = 0, kol0 = 0;
		if constexpr (W_ST) kol0 = wclk();
		int slot = 0, ph = 0;
		uint32_t ua[TPW];
#pragma unroll
		for (int j = 0; j < TPW; j++) ua[j] = ring0 + (uint32_t)rtj[j] * UB + (uint32_t)lane * 16u;
		const uint32_t uwrap = (uint32_t)(NS - 1) * STAGE;
#define W_STEP(A, OTHER, I) \
			{ \
			long long kw0 = 0; \
			if constexpr (W_ST) kw0 = wclk(); \
			w_mbar_wait(&full[slot], ph); \
			if constexpr (W_ST) { \
			const long long kw1 = wclk(); \
			kow += kw1 - kw0; \
			w_st_pred(KS + 16 + ((I) < 40 ? (I) : 39), kw1, st0 && (I) < 40); \
			} \
			const uint32_t sb = ring0 + (uint32_t)slot * STAGE; \
			_Pragma("unroll") for (int j = 0; j < TPW; j++) { \
			if (svj[j]) { \
			uint4 l0, l1, nb; \
			{ l0 = c12rs::lds128(ua[j]); l1 = c12rs::lds128(ua[j] + 512u); nb = c12rs::lds128(ua[j] + 1024u); } \
			c12rs::decode(l0, l1, nb, A[j]); \
			} \
			} \
			__syncwarp(); \
			w_mbar_arrive_pred(&empty[slot], lane == 0); \
			if (W_NOMMA) { \
			_Pragma("unroll") for (int j = 0; j < TPW; j++) { \
			uint32_t xx = 0; \
			_Pragma("unroll") for (int q = 0; q < 16; q++) xx ^= A[j][q]; \
			acc[j][0] += __uint_as_float(xx & 0x007fffffu); \
			} \
			} else { \
			_Pragma("unroll") for (int j = 0; j < TPW; j++) c12rs::acc_fence<NACC>(acc[j]); \
			c12rs::fence(); \
			const uint32_t xdl = xdc; \
			xdc += MT * 8; \
			_Pragma("unroll") for (int ks = 0; ks < 4; ks++) \
			_Pragma("unroll") for (int j = 0; j < TPW; j++) \
			c12rs::wgmma_rs<MT>(acc[j], &A[j][4 * ks], ((0x40000040ull << 32) | (uint64_t)(xdl + 2u * ks)), ((I) | ks) ? 1 : 0); \
			c12rs::commit(); \
			c12rs::wait<1>(); \
			_Pragma("unroll") for (int j = 0; j < TPW; j++) { c12rs::acc_fence<NACC>(acc[j]); c12rs::reg_fence<16>(OTHER[j]); } \
			} \
			if (++slot == NS) { slot = 0; ph ^= 1; _Pragma("unroll") for (int j = 0; j < TPW; j++) ua[j] -= uwrap; } \
			else { _Pragma("unroll") for (int j = 0; j < TPW; j++) ua[j] += STAGE; } \
			}
		for (int s = 0; s < nstages; s += 2) {
			W_STEP(A0, A1, s)
				if (s + 1 < nstages) W_STEP(A1, A0, s + 1)
		}
#undef W_STEP
		c12rs::wait<0>();
#pragma unroll
		for (int j = 0; j < TPW; j++) c12rs::acc_fence<NACC>(acc[j]);
		if (kost && lane == 0) {
			const long long te = wtm();
			if (warp == 0) { KS[4] = te; KS[11] = kow; KS[12] = wclk() - kol0; }
			atomicMax((unsigned long long*)&KS[5], (unsigned long long)te);
		}
		if constexpr (PAL) asm volatile("bar.sync 1, %0;" :: "n"(NC * 32) : "memory");
		const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
		for (int j = 0; j < TPW; j++) {
			if (svj[j]) {
#pragma unroll
				for (int jj = 0; jj < NT; jj++) {
					const int tok = 8 * jj + 2 * t4;
					const int row = rtj[j] * 16 + g;
					part[tok * S + row] = acc[j][4 * jj];
					part[(tok + 1) * S + row] = acc[j][4 * jj + 1];
					part[tok * S + row + 8] = acc[j][4 * jj + 2];
					part[(tok + 1) * S + row + 8] = acc[j][4 * jj + 3];
				}
			}
		}
	}
	__syncthreads();
	if (kost && tid == 0) KS[8] = wtm();
	const int nbase = rt0 * 16;
	const int nq = R / 4;
	if (mode && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	for (int idx = tid; idx < m * nq; idx += NTH) {
		int t = idx / nq, r = (idx - t * nq) * 4;
		if (nbase + r < p.n) {
			float* dst = (float*)p.out + (size_t)t * p.ldo + nbase + r;
			const float* q0 = part + t * S + r;
			float c_0, c_1, c_2, c_3;
			if ((R & 31) == 0) {
				const float4 cf = *(const float4*)(corr + t * R + (r ^ (t & 28)));
				const int pm = t & 3;
				float a0 = cf.x, a1 = cf.y, a2 = cf.z, a3 = cf.w, u;
				if (pm & 1) { u = a0; a0 = a1; a1 = u; u = a2; a2 = a3; a3 = u; }
				if (pm & 2) { u = a0; a0 = a2; a2 = u; u = a1; a1 = a3; a3 = u; }
				c_0 = a0; c_1 = a1; c_2 = a2; c_3 = a3;
			} else {
				const float* c0 = corr + t * R + r;
				c_0 = c0[0]; c_1 = c0[1]; c_2 = c0[2]; c_3 = c0[3];
			}
			asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"((c_0 + q0[0]) * p.scale),
				"f"((c_1 + q0[1]) * p.scale), "f"((c_2 + q0[2]) * p.scale), "f"((c_3 + q0[3]) * p.scale) : "memory");
		}
	}
	if (kost && lane == 0) atomicMax((unsigned long long*)&KS[9], (unsigned long long)wtm());
}

template <int NT, int NWG, int TPW, bool PAL>
static void t2w_launch(const CUtensorMap& tm, const T2WParams& p, cudaStream_t st) {
	const T2WSmem L = t2w_layout<NT>(p.RT, p.KU, p.ns, p.m, PAL);
	TORCH_CHECK(L.total <= 232448, "t2w smem ", (long long)L.total);
	TORCH_CHECK(!PAL || (size_t)p.ns * p.RT * 1536 >= (size_t)NT * 8 * L.S * 4, "t2w pal: part > ring");
	auto kern = t2w_kernel<NT, NWG, TPW, PAL>;
	cudaError_t e0 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L.total);
	TORCH_CHECK(e0 == cudaSuccess, "t2w smem attr: ", cudaGetErrorString(e0));
	const int grid = ((p.n / 16 + p.RT - 1) / p.RT) * p.GS;
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(grid);
	cfg.blockDim = dim3((NWG * 4 + 2) * 32);
	cfg.dynamicSmemBytes = L.total;
	cfg.stream = st;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr;
	cfg.numAttrs = (p.pdl & 15) ? 1 : 0;
	cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tm, p);
	TORCH_CHECK(e == cudaSuccess, "t2w launch: ", cudaGetErrorString(e));
}

void skinny_t2w(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc,
	int64_t n, int64_t k, int64_t RT, int64_t KU, int64_t GS, double scale, int64_t ns, int64_t nwg,
	int64_t tpw, int64_t pal, int64_t pdl) {
	T2WParams p;
	p.w = (const uint8_t*)w.data_ptr();
	p.out = out.data_ptr();
	p.exc_ptr = exc_ptr.data_ptr<int>();
	p.exc = (const int4*)exc.data_ptr();
	p.ldo = out.stride(0); p.m = x.size(0); p.n = n; p.k = k;
	p.RT = RT; p.KU = KU; p.GS = GS; p.ns = ns; p.pdl = pdl; p.scale = (float)scale;
	TORCH_CHECK(out.scalar_type() == torch::kFloat32 && x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1, "t2w: dtypes");
	TORCH_CHECK(p.m > 0 && p.m <= 32 && k % (KU * 64) == 0 && k / (KU * 64) == GS && n % 16 == 0 && nwg * 4 * tpw >= RT, "t2w: shape");
	TORCH_CHECK(RT == 16 && KU == 16 && GS == (nwg == 2 ? 8 : 4) && ns == (nwg == 2 ? 3 : 5), "t2w: cfg");
	const int NT = p.m <= 16 ? 2 : 4;
	CUtensorMap tm;
	TORCH_CHECK(c12rs_tmap_x(&tm, x.data_ptr(), p.m, (int)k, x.stride(0), NT * 8), "t2w: tensor map");
	auto st = c10::cuda::getCurrentCUDAStream();
	bool done = false;
#define W_L(nt, a, b, c) if (!done && NT == nt && nwg == a && tpw == b && (pal != 0) == c) { t2w_launch<nt, a, b, c>(tm, p, st); done = true; }
#define W_LC(a, b) W_L(2, a, b, false) W_L(2, a, b, true) W_L(4, a, b, false) W_L(4, a, b, true)
	W_LC(2, 2) W_LC(4, 1) W_LC(3, 2) W_LC(4, 2)
#undef W_LC
#undef W_L
		TORCH_CHECK(done, "t2w: unsupported config");
}

torch::Tensor t2w_trace(torch::Tensor out) {
	cudaMemcpyFromSymbolAsync(out.data_ptr(), g_t2w, sizeof(long long) * 1024 * 64, 0, cudaMemcpyDeviceToDevice,
		c10::cuda::getCurrentCUDAStream());
	return out;
}

void t2w_clear() {
	void* a = nullptr;
	cudaGetSymbolAddress(&a, g_t2w);
	cudaMemsetAsync(a, 0, sizeof(long long) * 1024 * 64, c10::cuda::getCurrentCUDAStream());
}
"""

T2W_CPP = r"""
void skinny_t2w(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc,
	int64_t n, int64_t k, int64_t RT, int64_t KU, int64_t GS, double scale, int64_t ns, int64_t nwg,
	int64_t tpw, int64_t pal, int64_t pdl);

torch::Tensor t2w_trace(torch::Tensor out);
void t2w_clear();
"""

_T2W = None

def _t2w_ext():
	global _T2W
	if _T2W is None:
		_T2W = load_inline(name="a4_t2w_dc_lay_b2a5b123_x32a_b10iu_room1102_c5wrc_rr", cpp_sources=T2W_CPP, cuda_sources=T2W_CUDA,
			functions=['skinny_t2w', 't2w_trace', 't2w_clear'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20'], verbose=False)
	return _T2W

_A4W = {(4096, 8192, 32): (2, 2), (8192, 4096, 32): (4, 1)}
_T2W_RR_POOL = 0
_T2W_RR_UNPOOL = 1
_X32_PAL = {8192: 1}

# Launches a prepared skinny projection on the extension chosen for its shape.
def proj_run(P, x, out, pdl=1):
	c = P["cfg"]
	m = x.shape[0]
	small_qkv = (P.get("fmt", FMT_C12) == FMT_C12 and 0 < m <= 8 and P["n"] == 2304 and P["k"] == 8192 and
		c["CS"] == 1 and c["RT"] == 9 and c["KU"] == 16 and c["GS"] == 8 and c["NC"] == 9 and c["NS"] in (3, 4) and c["UPS"] == 2)
	fast = (P.get("fmt", FMT_C12) == FMT_C12 and 8 < m <= 32 and c["CS"] == 1 and
		((P["n"] == 4096 and P["k"] == 8192 and c["RT"] == 16 and c["KU"] == 16 and c["GS"] == 8 and c["NC"] == 8 and (c["NS"] == 3 if m <= 16 else c["NS"] in (3, 4, 5, 6)) and c["UPS"] == 1) or
			(P["n"] == 2304 and P["k"] == 8192 and c["RT"] == 18 and c["KU"] == 8 and c["GS"] == 16 and c["NC"] == 9 and c["NS"] == 3 and c["UPS"] == 1) or
			(P["n"] == 8192 and P["k"] == 4096 and c["RT"] == 16 and c["KU"] == 16 and c["GS"] == 4 and c["NC"] == 8 and (c["NS"] == 6 if m <= 16 else c["NS"] in (3, 4, 5, 6)) and c["UPS"] == 1)))
	wc = _A4W.get((P["n"], P["k"], 16 if m <= 16 else 32)) if fast else None
	if wc is not None:
		_wrr = P.get("w_rr")
		_t2w_ext().skinny_t2w(P["w"] if _wrr is None else _wrr, x, out, P["exc_ptr"], P["exc"], P["n"], P["k"], c["RT"], c["KU"], c["GS"],
			P["scale"], c["NS"], wc[0], wc[1], _X32_PAL.get(P["n"], 0) if m > 16 else 0, pdl | (0 if _wrr is None else 1 << 20))
		return
	implementation = _PROJ_Q8 if small_qkv else _PROJ_FAST if fast else _PROJ
	implementation.skinny_t2(P["w"], x, out, P["exc_ptr"], P["exc"], P["ws"], P["cnt"], P["n"], P["k"], c["RT"], c["KU"],
		c["CS"], c["GS"], P.get("fmt", FMT_C12), P["scale"], c["NS"], c["NC"], c["UPS"], 1, pdl)

_EXT = None

def _ext():
	global _EXT
	if _EXT is None:
		_EXT = load_inline(
			name="muse_layer_v30d_tk_gn4c_a3_b16_fp_pn_bp_tf_s1_m4p_pu1_tkt_z2gq2_swfcl_x32bpc4_x32ta4_tzqe_txk_tucq_utt_pffs",
			cpp_sources=CPP_SRC,
			cuda_sources=CUDA_SRC,
			functions=["gemv", "gemvn", "attn_boundary", "topk", "pre_norm", "pre_norm_big", "gemv_moe", "router_f32",
				"gemv_set_prefetch", "set_big_min", "ffn_boundary"],
			extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
			verbose=False,
		)
	return _EXT

# Weight layout helpers and pack checks.
def _frag_layout(w, rg_rows, ks):
	n, k = w.shape
	rt, steps = rg_rows // 16, k // 16 // ks
	v = w.contiguous().view(n // rg_rows, rt, 2, 8, ks, steps, 2, 4, 2)
	return v.permute(0, 4, 1, 5, 3, 7, 6, 2, 8).contiguous().view(-1)

def _coefficients(gate):
	w = gate.float() / RESIDUAL_TEMPERATURE
	beta = torch.sigmoid(w)
	alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
	return alpha.contiguous(), beta.contiguous()

def _bucket(T):
	for b in (1, 8, 16, 32):
		if T <= b:
			return b
	return None

def _nib_unpack(byte):
	lo4 = (((byte >> 7) & 1) << 3) | (byte & 7)
	hi4 = (((byte >> 3) & 1) << 3) | torch.roll((byte >> 4) & 7, 1, -1)
	return torch.cat([lo4, hi4], -1)

def _c12_unpack_full(units):
	nt, nku = units.shape[0], units.shape[1]
	nu = nt * nku
	u = units.reshape(nu, 1536).to(torch.int32)
	low = u[:, :1024].reshape(nu, 2, 32, 2, 8).permute(0, 1, 3, 2, 4).reshape(nu, 1024)
	code = _nib_unpack(u[:, 1024:].reshape(nu, 32, 4, 4).permute(0, 2, 1, 3)).reshape(nu, 1024)
	fo = _frag_order(units.device)
	def unfrag(a):
		t = torch.empty_like(a)
		t[:, fo] = a
		return t.view(nt, nku, 16, 64).permute(0, 2, 1, 3).reshape(nt * 16, nku * 64)
	return unfrag(code), unfrag(low)

def _c12_decode_matches(w, code, low, exc, scale):
	n, k = w.shape
	bits = ((code >> 3) << 15) | (((code & 7) + WIN0) << 8) | low
	val = _bits_to_bf16(bits).double()
	if exc.shape[0]:
		r, c = exc[:, 0].long(), exc[:, 1].long()
		if bool(((r < 0) | (r >= n) | (c < 0) | (c >= k)).any()):
			return False
		if torch.unique(r * k + c).numel() != exc.shape[0]:
			return False
		v1 = exc[:, 2].contiguous().view(torch.float32).double()
		v2 = exc[:, 3].contiguous().view(torch.float32).double()
		d = val[r, c]
		s1 = d + v1
		b1 = s1 - d
		e1 = (d - (s1 - b1)) + (v1 - b1)
		s2 = s1 + v2
		b2 = s2 - s1
		e2 = (s1 - (s2 - b2)) + (v2 - b2)
		if not bool(((e1 == 0) & (e2 == 0)).all()):
			return False
		val[r, c] = s2
	out = val * float(scale)
	ob = out.to(torch.bfloat16)
	if not bool((ob.double() == out).all()):
		return False
	return torch.equal(ob.view(torch.int16), w.contiguous().view(torch.int16))

def _c12_check(w, c12):
	n, k = w.shape
	code, low = _c12_unpack_full(c12["units"])
	ptr, exc = c12["exc_ptr"].long(), c12["exc"]
	E = int(ptr[-1].item())
	if E != exc.shape[0] or int(ptr[0].item()) != 0 or bool((ptr[1:] < ptr[:-1]).any()):
		return False
	if E:
		tile = torch.repeat_interleave(torch.arange(ptr.numel() - 1, device=ptr.device), ptr[1:] - ptr[:-1])
		if not torch.equal(tile, exc[:, 0].long() // 16):
			return False
	return _c12_decode_matches(w, code[:n, :k], low[:n, :k], exc[:E], c12["scale"])

def _region_exc_check(P, nexc):
	cfg = P["cfg"]
	nsplit = cfg["CS"] if cfg["CS"] > 1 else cfg["GS"]
	ptr = P["exc_ptr"].long()
	if int(ptr[-1].item()) != nexc or bool((ptr[1:] < ptr[:-1]).any()):
		return False
	if nexc == 0:
		return True
	e = P["exc"][:nexc]
	owner = (e[:, 0].long() // 16 // cfg["RT"]) * nsplit + e[:, 1].long() // 64 // cfg["KU"]
	cta = torch.repeat_interleave(torch.arange(ptr.numel() - 1, device=ptr.device), ptr[1:] - ptr[:-1])
	return torch.equal(owner, cta)

_EXC_CTA_CAP = 96

def _exc_cap_ok(ptr):
	p = ptr.long()
	return p.numel() < 2 or int((p[1:] - p[:-1]).max().item()) <= _EXC_CTA_CAP

# Fused layer head kernels for T = 1, 8 and 16.
K1_CUDA = r"""
#include <unordered_map>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
#define K1O8H 0

namespace k1 {
constexpr int HID = 8192, NE = 256, DE = 4096;

constexpr int KSL = 1024, NSPL = 8;
constexpr int UB = 1536, TU = KSL / 64;
constexpr int EXC_CAP = 16;
constexpr int C12_TILE = TU * UB + EXC_CAP * 16;
constexpr int O_TILE = OBF ? 16 * KSL * 2 : C12_TILE;
constexpr int NO = HID / 16, NO_PER = NO / NSPL;
constexpr int NR_PER = NE / 8, NR = NR_PER * NSPL;
constexpr int NP_PER = DE / 16;
constexpr int R_TILE = 8 * KSL * 4;
constexpr int SLOT = 32768;
constexpr int SLOT8 = C12_TILE;
constexpr int C12R_TILE = TU * UB + 32 * 16;
constexpr int SLOT8R = C12R_TILE;
static_assert(SLOT8R <= SLOT && SLOT8R % 128 == 0, "r tile");
constexpr int R6 = 6, NR6_PER = (NE + R6 - 1) / R6, NR6 = NR6_PER * NSPL;
static_assert(O_TILE <= SLOT8 && R6 * KSL * 4 <= SLOT8 && SLOT8 % 128 == 0, "ring8 slot");
constexpr int NW = 5;
constexpr int NCT = NW * 32;
constexpr int PWARP = NW, KWARP = NW + 1;
constexpr int NTHR = NCT + 64;
constexpr int XS = KSL * 2 + 16;
constexpr int MAXCTA = 160;
constexpr int DBGW = 32;
constexpr int HJ = (8 * (KSL / 4) + NCT - 1) / NCT;
enum { KIND_O = 0, KIND_R = 1, KIND_P = 2, KIND_END = 3 };
constexpr int CL = 32;

enum { C_QO = 0, C_QR = 8, C_QP = 16, C_ODONE = 24, C_RDONE = 25, C_PDONE = 26, C_KCNT = 34, C_TOPK = 35,
	C_EXIT = 36, C_EPOCH = 37, C_N = 38, C_ARR = 2 * C_N };

constexpr int OFF_RING = 0;
constexpr int OFF_H32 = NW * SLOT;
constexpr int OFF_HB = OFF_H32 + 8 * KSL * 4;
constexpr int OFF_COEF = OFF_HB + 8 * XS;
constexpr int OFF_BAR = OFF_COEF + 3 * KSL * 4;
constexpr int OFF_INFO = OFF_BAR + 4 * NW * 8;
constexpr int OFF_RED = OFF_INFO + (RING6 ? 8 : NW) * 16;
constexpr int OFF_NOD = OFF_RED + NW * 32 * 4;
constexpr int OFF_RR = OFF_NOD + 64;
constexpr int OFF_PN = OFF_RR + 64;
constexpr int OFF_RT = OFF_PN + 32;
constexpr int OFF_OT = OFF_RT + 64 * 4;
constexpr int SMEM = OFF_OT + 16;
constexpr int R8_OFF_HB = OFF_HB + (8 * SLOT8 - (NW + 1) * SLOT);
constexpr int R8_OFF_HX = R8_OFF_HB + XS;
constexpr int R8_OFF_KBAR = R8_OFF_HX + KSL * 4;

static_assert(8 * SLOT8 <= R8_OFF_HB && R8_OFF_HB % 16 == 0 && R8_OFF_HX % 16 == 0 && R8_OFF_KBAR % 8 == 0 &&
	R8_OFF_KBAR + 8 * 8 <= OFF_COEF && 2 * 8 <= 4 * NW, "ring8 layout");

static_assert(OFF_HB % 16 == 0 && OFF_COEF % 16 == 0 && OFF_INFO % 16 == 0 && OFF_RED % 16 == 0 && OFF_RR % 8 == 0 &&
	OFF_BAR % 8 == 0, "smem alignment");

static_assert(SMEM <= 232448, "smem");

struct Params {
	const __nv_bfloat16* attn;
	const uint8_t* wo; float oscale;
	const float* stream; const float* alpha1; const float* beta1; const float* gffn;
	float* a_buf; float* s1_out;
	float* stats;
	const float* wr; const float* rbias; float rmult;
	float* rt_acc; int* topk_ids; float* topk_w; int* pos_of_pair; const int* local_start;
	const uint8_t* wp; float pscale;
	float* p_acc; const float* gpre; __nv_bfloat16* x_moe;
	float* zero_ptr; int zero_n;
	int* cnt;
	int* ids_flag;
	long long* dbg;
	int T;
	int win;
};

#define STAMP(i) do {} while (0)
#define STAMP_MAX(i) do {} while (0)
#define STAMP_MIN(i) do {} while (0)
#define COUNT(i) do {} while (0)
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }

DEV void mbar_expect_tx(uint64_t* b, uint32_t tx) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory");
}

DEV void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }

DEV bool mbar_test(uint64_t* b, uint32_t ph) {
	uint32_t r;
	asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
		: "=r"(r) : "r"(smem_u32(b)), "r"(ph) : "memory");
	return r != 0;
}

DEV void mbar_wait(uint64_t* b, uint32_t ph) {
	asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(b)), "r"(ph) : "memory");
}

DEV uint64_t policy_evict_first() {
	uint64_t pol;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
	return pol;
}

DEV void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
		:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}

DEV void prefetch_l2(const void* p, uint32_t bytes) {
	asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}

DEV int ld_acquire(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
	return v;
}

#define LATE0 1

DEV void trigger_after(unsigned v) {
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %0, 0xffffffff;\n @q griddepcontrol.launch_dependents;\n}"
		:: "r"(v) : "memory");
}

DEV void st_release(int* p, int v) { asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV void red_add(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
DEV void st_rlx_u32(uint32_t* p, uint32_t v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV void st_rlx_u64(unsigned long long* p, unsigned long long v) { asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }

DEV unsigned long long ld_rlx_u64(const unsigned long long* p) {
	unsigned long long v;
	asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
	return v;
}

DEV uint4 ld_rlx_v4(const uint32_t* p) {
	uint4 r;
	asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
	return r;
}

DEV ulonglong2 ld_rlx_v2u64(const unsigned long long* p) {
	ulonglong2 r;
	asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(r.x), "=l"(r.y) : "l"(p) : "memory");
	return r;
}

DEV void red_u64(unsigned long long* p, unsigned long long v) { asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }

DEV unsigned long long cw_enc(float v) {
	const float c = fminf(fmaxf(v, -8388608.f), 8388608.f);
	const long long q = __float2ll_rn(c * 4294967296.f);
	return (1ull << 60) + (unsigned long long)(q + (1ll << 56));
}

DEV bool tg_bad4(uint4 u, uint32_t tg16) { return (((u.x ^ tg16) | (u.y ^ tg16) | (u.z ^ tg16) | (u.w ^ tg16)) >> 16) != 0u; }
DEV void bar_consumers() { asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory"); }

DEV void mc_bulk(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint16_t mask) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
		:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "h"(mask) : "memory");
}

DEV void ccl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void ccl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

DEV void mbar_arrive_peer(uint64_t* b, uint32_t rank) {
	uint32_t r;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(smem_u32(b)), "r"(rank));
	asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(r) : "memory");
}

DEV void mbar_wait_cl(uint64_t* b, uint32_t ph) {
	asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
		:: "r"(smem_u32(b)), "r"(ph) : "memory");
}

DEV float warp_sum(float v) {
#pragma unroll
	for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
	return v;
}

DEV float sigmoidf_(float x) { return __frcp_rn(1.f + __expf(-x)); }

DEV uint32_t lop_and_or(uint32_t a, uint32_t b, uint32_t c) {
	uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}

DEV void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

DEV void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

DEV void decode_c12(const uint4* d, int ks, uint32_t* A) {
	const uint4 lo = d[ks >> 1];
	const uint32_t w0 = (ks & 1) ? lo.z : lo.x;
	const uint32_t w1 = (ks & 1) ? lo.w : lo.y;
	const uint32_t N = (ks == 0) ? d[2].x : (ks == 1) ? d[2].y : (ks == 2) ? d[2].z : d[2].w;
	const uint32_t H0 = lop_and_or(N, 0x87878787u, 0x38383838u);
	const uint32_t R = __funnelshift_l(N, N, 4);
	const uint32_t H1 = lop_and_or(R, 0x87878787u, 0x38383838u);
	A[0] = __byte_perm(w0, H0, 0x5140);
	A[1] = __byte_perm(w0, H0, 0x7362);
	A[2] = __byte_perm(w1, H1, 0x5140);
	A[3] = __byte_perm(w1, H1, 0x7362);
}

DEV void decode_c12b(const uint4* d, int ks, uint32_t* A) {
	const uint32_t N = (ks == 0) ? d[2].x : (ks == 1) ? d[2].y : (ks == 2) ? d[2].z : d[2].w;
	const uint32_t R = __funnelshift_l(N, N, 4);
	const uint32_t H1 = lop_and_or(R, 0x87878787u, 0x38383838u);
	const uint4 lo = d[ks >> 1];
	const uint32_t w1 = (ks & 1) ? lo.w : lo.y;
	A[2] = __byte_perm(w1, H1, 0x5140);
	A[3] = __byte_perm(w1, H1, 0x7362);
	const uint32_t H0 = lop_and_or(N, 0x87878787u, 0x38383838u);
	const uint32_t w0 = (ks & 1) ? lo.z : lo.x;
	A[0] = __byte_perm(w0, H0, 0x5140);
	A[1] = __byte_perm(w0, H0, 0x7362);
}

DEV int pxpos(int k) { return ((((k >> 5) * 4 + ((k >> 1) & 3)) * 4 + ((k >> 3) & 3)) << 1) | (k & 1); }

DEV void lds_b4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

template <bool PX, int MA = MACC>
DEV void c12_tile_o(float (&acc)[4], const uint8_t* sd, const uint8_t* xrow, uint32_t xb, uint32_t loff, int lane, int ecap = EXC_CAP) {
	float ma[MA][4];
#pragma unroll
	for (int m = 0; m < MA; ++m) ma[m][0] = ma[m][1] = ma[m][2] = ma[m][3] = 0.f;
	const uint4* up0 = reinterpret_cast<const uint4*>(sd) + lane;
	uint4 dq[C12PIPE + 1][3];
#pragma unroll
	for (int q = 0; q < C12PIPE; ++q) {
		dq[q][0] = up0[q * (UB / 16)]; dq[q][1] = up0[q * (UB / 16) + 32]; dq[q][2] = up0[q * (UB / 16) + 64];
	}
#pragma unroll 4
	for (int u = 0; u < TU; ++u) {
		uint4 d[3];
		if (u + C12PIPE < TU) {
			const uint4* up = up0 + (u + C12PIPE) * (UB / 16);
			dq[C12PIPE][0] = up[0]; dq[C12PIPE][1] = up[32]; dq[C12PIPE][2] = up[64];
		}
		d[0] = dq[0][0]; d[1] = dq[0][1]; d[2] = dq[0][2];
#pragma unroll
		for (int q = 0; q < C12PIPE; ++q) { dq[q][0] = dq[q + 1][0]; dq[q][1] = dq[q + 1][1]; dq[q][2] = dq[q + 1][2]; }
		uint32_t A[4][4];
#pragma unroll
		for (int ks = 0; ks < 4; ++ks) decode_c12(d, ks, A[ks]);
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			uint32_t b0, b1, b2, b3;
			if (PX) lds_b4(xb + loff + u * 128 + h * 64, b0, b1, b2, b3);
			else ldsm4(xb + loff + u * 128 + h * 64, b0, b1, b2, b3);
			mma16816(ma[(2 * h) % MA], A[2 * h], b0, b1);
			mma16816(ma[(2 * h + 1) % MA], A[2 * h + 1], b2, b3);
		}
	}
#pragma unroll
	for (int m = 0; m < MA; ++m) {
		acc[0] += ma[m][0]; acc[1] += ma[m][1]; acc[2] += ma[m][2]; acc[3] += ma[m][3];
	}
	const int4* er = reinterpret_cast<const int4*>(sd + TU * UB);
	const int g = lane >> 2, tp = (lane & 3) * 2;
	const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(xrow);
	const int ex = lane < ecap ? er[lane].x : -1;
	const unsigned neg = __ballot_sync(0xffffffffu, ex < 0);
	const unsigned vm = (1u << (__ffs(neg) - 1)) - 1u;
	const unsigned m1 = __ballot_sync(0xffffffffu, ex & 1), m2 = __ballot_sync(0xffffffffu, ex & 2),
	m4 = __ballot_sync(0xffffffffu, ex & 4);
	unsigned mine = vm & ((g & 1) ? m1 : ~m1) & ((g & 2) ? m2 : ~m2) & ((g & 4) ? m4 : ~m4);
	const int cnt = __reduce_max_sync(0xffffffffu, __popc(mine));
#pragma unroll 1
	for (int it = 0; it < cnt; ++it) {
		if (mine) {
			const int i = __ffs(mine) - 1;
			mine &= mine - 1;
			const int4 e = er[i];
			const float v1 = __int_as_float(e.z), v2 = __int_as_float(e.w);
			const bool hi = (e.x >> 3) & 1;
			const int col = PX ? pxpos(e.y) : e.y;
#pragma unroll
			for (int a = 0; a < 2; ++a) {
				const float xv = __bfloat162float(xr[(tp + a) * (XS / 2) + col]);
				float cv = hi ? acc[2 + a] : acc[a];
				cv = fmaf(xv, v1, cv);
				cv = fmaf(xv, v2, cv);
				if (hi) acc[2 + a] = cv; else acc[a] = cv;
			}
		}
	}
}

template <bool PX, int MA = MACC>
DEV void c12_tile_p(float (&acc)[4], const uint8_t* sd, const uint8_t* xrow, uint32_t xb, uint32_t loff, int lane, int ecap = EXC_CAP) {
	float ma[MA][4];
#pragma unroll
	for (int m = 0; m < MA; ++m) ma[m][0] = ma[m][1] = ma[m][2] = ma[m][3] = 0.f;
	const uint4* up0 = reinterpret_cast<const uint4*>(sd) + lane;
	uint4 dq[C12PIPE + 1][3];
#pragma unroll
	for (int q = 0; q < C12PIPE; ++q) {
		dq[q][0] = up0[q * (UB / 16)]; dq[q][1] = up0[q * (UB / 16) + 32]; dq[q][2] = up0[q * (UB / 16) + 64];
	}
#pragma unroll 4
	for (int u = 0; u < TU; ++u) {
		uint4 d[3];
		static_assert(C12PIPE == 1, "pq");
		d[0] = dq[0][0]; d[1] = dq[0][1]; d[2] = dq[0][2];
		uint32_t A[4][4];
#pragma unroll
		for (int ks = 3; ks >= 0; --ks) decode_c12b(d, ks, A[ks]);
		if (u + 1 < TU) {
			const uint4* up = up0 + (u + 1) * (UB / 16);
			dq[0][0] = up[0]; dq[0][1] = up[32]; dq[0][2] = up[64];
		}
		uint32_t bb[2][4];
#pragma unroll
		for (int h = 1; h >= 0; --h) {
			if (PX) lds_b4(xb + loff + u * 128 + h * 64, bb[h][0], bb[h][1], bb[h][2], bb[h][3]);
			else ldsm4(xb + loff + u * 128 + h * 64, bb[h][0], bb[h][1], bb[h][2], bb[h][3]);
		}
#pragma unroll
		for (int h = 1; h >= 0; --h) {
			const uint32_t b0 = bb[h][0], b1 = bb[h][1], b2 = bb[h][2], b3 = bb[h][3];
			mma16816(ma[(2 * h + 1) % MA], A[2 * h + 1], b2, b3);
			mma16816(ma[(2 * h) % MA], A[2 * h], b0, b1);
		}
	}
#pragma unroll
	for (int m = 0; m < MA; ++m) {
		acc[0] += ma[m][0]; acc[1] += ma[m][1]; acc[2] += ma[m][2]; acc[3] += ma[m][3];
	}
	const int4* er = reinterpret_cast<const int4*>(sd + TU * UB);
	const int g = lane >> 2, tp = (lane & 3) * 2;
	const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(xrow);
	const int ex = lane < ecap ? er[lane].x : -1;
	const unsigned neg = __ballot_sync(0xffffffffu, ex < 0);
	const unsigned vm = (1u << (__ffs(neg) - 1)) - 1u;
	const unsigned m1 = __ballot_sync(0xffffffffu, ex & 1), m2 = __ballot_sync(0xffffffffu, ex & 2),
	m4 = __ballot_sync(0xffffffffu, ex & 4);
	unsigned mine = vm & ((g & 1) ? m1 : ~m1) & ((g & 2) ? m2 : ~m2) & ((g & 4) ? m4 : ~m4);
	const int cnt = __reduce_max_sync(0xffffffffu, __popc(mine));
#pragma unroll 1
	for (int it = 0; it < cnt; ++it) {
		if (mine) {
			const int i = __ffs(mine) - 1;
			mine &= mine - 1;
			const int4 e = er[i];
			const float v1 = __int_as_float(e.z), v2 = __int_as_float(e.w);
			const bool hi = (e.x >> 3) & 1;
			const int col = PX ? pxpos(e.y) : e.y;
#pragma unroll
			for (int a = 0; a < 2; ++a) {
				const float xv = __bfloat162float(xr[(tp + a) * (XS / 2) + col]);
				float cv = hi ? acc[2 + a] : acc[a];
				cv = fmaf(xv, v1, cv);
				cv = fmaf(xv, v2, cv);
				if (hi) acc[2 + a] = cv; else acc[a] = cv;
			}
		}
	}
}

template <bool PX, int MA = MACC>
DEV void c12_tile(float (&acc)[4], const uint8_t* sd, const uint8_t* xrow, uint32_t xb, uint32_t loff, int lane, int ecap = EXC_CAP) {
	if constexpr (MA == 4) c12_tile_p<PX, MA>(acc, sd, xrow, xb, loff, lane, ecap);
	else c12_tile_o<PX, MA>(acc, sd, xrow, xb, loff, lane, ecap);
}

template <bool PX, int U0, int U1, bool EXC, int MA = MACC>
DEV void c12_half(float (&acc)[4], const uint8_t* sd, const uint8_t* xrow, uint32_t xb, uint32_t loff, int lane) {
	float ma[MA][4];
#pragma unroll
	for (int m = 0; m < MA; ++m) ma[m][0] = ma[m][1] = ma[m][2] = ma[m][3] = 0.f;
	const uint4* up0 = reinterpret_cast<const uint4*>(sd) + lane;
	uint4 dq[C12PIPE + 1][3];
#pragma unroll
	for (int q = 0; q < C12PIPE; ++q) {
		dq[q][0] = up0[(U0 + q) * (UB / 16)]; dq[q][1] = up0[(U0 + q) * (UB / 16) + 32]; dq[q][2] = up0[(U0 + q) * (UB / 16) + 64];
	}
#pragma unroll 4
	for (int u = U0; u < U1; ++u) {
		uint4 d[3];
		if (u + C12PIPE < U1) {
			const uint4* up = up0 + (u + C12PIPE) * (UB / 16);
			dq[C12PIPE][0] = up[0]; dq[C12PIPE][1] = up[32]; dq[C12PIPE][2] = up[64];
		}
		d[0] = dq[0][0]; d[1] = dq[0][1]; d[2] = dq[0][2];
#pragma unroll
		for (int q = 0; q < C12PIPE; ++q) { dq[q][0] = dq[q + 1][0]; dq[q][1] = dq[q + 1][1]; dq[q][2] = dq[q + 1][2]; }
		uint32_t A[4][4];
#pragma unroll
		for (int ks = 0; ks < 4; ++ks) decode_c12(d, ks, A[ks]);
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			uint32_t b0, b1, b2, b3;
			if (PX) lds_b4(xb + loff + u * 128 + h * 64, b0, b1, b2, b3);
			else ldsm4(xb + loff + u * 128 + h * 64, b0, b1, b2, b3);
			mma16816(ma[(2 * h) % MA], A[2 * h], b0, b1);
			mma16816(ma[(2 * h + 1) % MA], A[2 * h + 1], b2, b3);
		}
	}
#pragma unroll
	for (int m = 0; m < MA; ++m) {
		acc[0] += ma[m][0]; acc[1] += ma[m][1]; acc[2] += ma[m][2]; acc[3] += ma[m][3];
	}
	if constexpr (EXC) {
		const int4* er = reinterpret_cast<const int4*>(sd + TU * UB);
		const int g = lane >> 2, tp = (lane & 3) * 2;
		const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(xrow);
		const int ex = lane < EXC_CAP ? er[lane].x : -1;
		const unsigned neg = __ballot_sync(0xffffffffu, ex < 0);
		const unsigned vm = (1u << (__ffs(neg) - 1)) - 1u;
		const unsigned m1 = __ballot_sync(0xffffffffu, ex & 1), m2 = __ballot_sync(0xffffffffu, ex & 2),
		m4 = __ballot_sync(0xffffffffu, ex & 4);
		unsigned mine = vm & ((g & 1) ? m1 : ~m1) & ((g & 2) ? m2 : ~m2) & ((g & 4) ? m4 : ~m4);
		const int cnt = __reduce_max_sync(0xffffffffu, __popc(mine));
#pragma unroll 1
		for (int it = 0; it < cnt; ++it) {
			if (mine) {
				const int i = __ffs(mine) - 1;
				mine &= mine - 1;
				const int4 e = er[i];
				const float v1 = __int_as_float(e.z), v2 = __int_as_float(e.w);
				const bool hi = (e.x >> 3) & 1;
				const int col = PX ? pxpos(e.y) : e.y;
#pragma unroll
				for (int a = 0; a < 2; ++a) {
					const float xv = __bfloat162float(xr[(tp + a) * (XS / 2) + col]);
					float cv = hi ? acc[2 + a] : acc[a];
					cv = fmaf(xv, v1, cv);
					cv = fmaf(xv, v2, cv);
					if (hi) acc[2 + a] = cv; else acc[a] = cv;
				}
			}
		}
	}
}

template <int OFF, int N>
DEV void bfly(float (&v)[N], int lane) {
	constexpr int H = N * OFF / 32;
	const bool up = (lane & OFF) != 0;
#pragma unroll
	for (int i = 0; i < H; ++i) {
		const float send = up ? v[i] : v[i + H];
		const float keep = up ? v[i + H] : v[i];
		v[i] = keep + __shfl_xor_sync(0xffffffffu, send, OFF);
	}
}

constexpr int K1RX = 2;
static_assert(K1RX == 2, "ring8_at walks 8 slots");

DEV void ring8_at(int seq, int S, int& sl, int& gen) {
	if (seq < S) {
		sl = (unsigned)seq % 6;
		gen = (unsigned)seq / 6;
		return;
	}
	const unsigned i = seq - S, r = i & 7;
	if (r < K1RX) {
		sl = 6 + r;
		gen = i >> 3;
		return;
	}
	sl = (unsigned)(S + r - K1RX) % 6;
	gen = (unsigned)(S - 1 - sl) / 6 + 1 + (i >> 3);
}

template <int TC>
DEV void producer(const Params& p, int* cnt, uint8_t* ring, uint64_t* full, uint64_t* empty, uint64_t* kbar,
	int4* info, int* sink, int split, int* ot_s, uint64_t* obar) {
	const int INFLOT = TC == 1 ? (p.win ? 1 : 2) : INFLO;
	const uint64_t pol = policy_evict_first();
	constexpr bool R8 = TC == 1 && RING8;
	constexpr int NS = R8 ? 8 : (TC == 8 || (TC == 1 && RING6)) ? NW + 1 : NW;
	constexpr int SLS = R8 ? SLOT8 : TC == 8 ? SLOT8R : SLOT;
	constexpr int NRP = R8 ? NR6_PER : NR_PER;
	int seq = 0;
	int s8 = 0x40000000;
	auto src_of = [&](int kind, int idx) -> const uint8_t* {
		if (kind == KIND_O) return p.wo + (size_t)(split * NO_PER + idx) * O_TILE;
		if (R8 && kind == KIND_R)
			return reinterpret_cast<const uint8_t*>(p.wr) + ((size_t)split * NE + idx * R6) * (KSL * 4);
		if constexpr (TC == 8) { if (kind == KIND_R) return reinterpret_cast<const uint8_t*>(p.wr) + ((size_t)split * NR_PER + idx) * C12R_TILE; }
		if (kind == KIND_R) return reinterpret_cast<const uint8_t*>(p.wr) + ((size_t)split * NR_PER + idx) * R_TILE;
		return p.wp + ((size_t)split * NP_PER + idx) * C12_TILE;
	};
	auto issue = [&](int kind, int idx) {
		int slot, gen;
		if constexpr (TC == 8) {
			ring8_at(seq, s8, slot, gen);
		} else {
			slot = seq % NS;
			gen = seq / NS;
		}
		if (TC == 8 ? gen > 0 : seq >= NS) mbar_wait(&empty[slot], (gen - 1) & 1);
		if constexpr (TC == 8) {
			if (slot >= 6) while (*reinterpret_cast<volatile int*>(sink - 2) == 0) __nanosleep(32);
		}
		if ((kind == KIND_R || kind == KIND_P) && (TC == 8 ? gen > 0 : seq >= NS) && info[slot].x == KIND_O) {
			while (*reinterpret_cast<volatile int*>(sink - 8) == 0) __nanosleep(32);
		}
		{
			constexpr int INFLBT = TC == 1 ? 2 : INFLB;
			if ((kind == KIND_R || kind == KIND_P) && seq >= INFLBT && *reinterpret_cast<volatile int*>(sink - 2) == 0) {
				int ps = (seq - INFLBT) % NS, pg = (seq - INFLBT) / NS;
				if constexpr (TC == 8) ring8_at(seq - INFLBT, s8, ps, pg);
				mbar_wait(&full[ps], pg & 1);
			}
		}
		if (kind == KIND_O && INFLOT > 0 && seq >= INFLOT) mbar_wait(&full[(seq - INFLOT) % NW], ((seq - INFLOT) / NW) & 1);
		info[slot] = make_int4(kind, idx, 0, 0);
		if (kind == KIND_END) {
			mbar_arrive(&full[slot]);
		} else {
			const uint32_t rb = TC == 8 ? (uint32_t)C12R_TILE : R8 ? (uint32_t)min(R6, NE - idx * R6) * (KSL * 4) : (uint32_t)R_TILE;
			const uint32_t bytes = kind == KIND_R ? rb : (kind == KIND_O ? O_TILE : C12_TILE);
			mbar_expect_tx(&full[slot], bytes);
			bulk_g2s(ring + slot * SLS, src_of(kind, idx), bytes, &full[slot], pol);
		}
		++seq;
	};
	auto prefetch_p = [&](int b) {
	};
	int* qo = &cnt[(C_QO + split) * CL];
	int* qr = &cnt[(C_QR + split) * CL];
	int* qp = &cnt[(C_QP + split) * CL];
	const bool skip_p = CTRLSKIP && (int)blockIdx.x < (TC ? TC : p.T);
	constexpr int KAT = TC == 1 ? 3 : KA;
	constexpr int OB0T = TC == 8 ? 4 : OB0;
	const int ob = atomicAdd(qo, OB0T);
	const bool rup = RUP || (TC ? TC : p.T) >= RUP_T;
	int rq[2];
	rq[0] = atomicAdd(qr, RB);
	rq[1] = rup ? atomicAdd(qr, RB) : NRP;
	int q[KAT];
#pragma unroll
	for (int i = 0; i < KAT; ++i) q[i] = skip_p ? NP_PER : atomicAdd(qp, PB);
	int o1 = NO_PER;
	if constexpr (TC == 8) {
#pragma unroll 1
		for (int i = 0;; ++i) {
			int oid = ob + i;
			if (i >= OB0T) {
				if (seq >= OCAP) break;
				oid = o1 = atomicAdd(qo, 1);
			}
			if (oid >= NO_PER) break;
			issue(KIND_O, oid);
		}
	} else {
#pragma unroll 1
		for (int i = 0; i < OB0T; ++i) if (ob + i < NO_PER) issue(KIND_O, ob + i);
		if (ob + OB0T <= NO_PER) {
			for (;;) {
				if (seq >= OCAP) break;
				o1 = atomicAdd(qo, 1);
				if (o1 >= NO_PER) break;
				issue(KIND_O, o1);
			}
		}
	}
	int all = o1;
	s8 = seq + 6;
	*ot_s = seq;
	mbar_arrive(obar);
	if constexpr (!(TC == 8 && K1PG8)) asm volatile("griddepcontrol.wait;" ::: "memory");
	if constexpr (TC == 8) {
		while (rq[0] < NRP) {
#pragma unroll 1
			for (int i = 0; i < RB; ++i) if (rq[0] + i < NRP) issue(KIND_R, rq[0] + i);
			const int nr = atomicAdd(qr, RB);
			if (rup) {
				rq[0] = rq[1];
				rq[1] = nr;
			} else {
				rq[0] = nr;
			}
		}
	} else {
		if (rup) {
			for (bool more = true; more;) {
#pragma unroll
				for (int k = 0; k < 2; ++k) {
					if (more) {
						if (rq[k] < NRP) {
#pragma unroll 1
							for (int i = 0; i < RB; ++i) if (rq[k] + i < NRP) issue(KIND_R, rq[k] + i);
							rq[k] = atomicAdd(qr, RB);
						} else {
							more = false;
						}
					}
				}
			}
		} else {
			while (rq[0] < NRP) {
#pragma unroll 1
				for (int i = 0; i < RB; ++i) if (rq[0] + i < NRP) issue(KIND_R, rq[0] + i);
				rq[0] = atomicAdd(qr, RB);
			}
		}
	}
	all += rq[0] + rq[1];
	for (bool more = true; more;) {
#pragma unroll
		for (int k = 0; k < KAT; ++k) {
			if (more) {
				if (q[k] < NP_PER) {
#pragma unroll
					for (int i = 0; i < PB; ++i) if (q[k] + i < NP_PER) issue(KIND_P, q[k] + i);
					q[k] = skip_p ? NP_PER : atomicAdd(qp, PB);
				} else {
					more = false;
				}
			}
		}
	}
	all += ob;
#pragma unroll
	for (int i = 0; i < KAT; ++i) all += q[i];
	if (all == 0x7fffffff) *sink = all;
#pragma unroll 1
	for (int w = 0; w < NW; ++w) issue(KIND_END, 0);
}

DEV bool before(unsigned ka, int ia, unsigned kb, int ib) { return ka > kb || (ka == kb && ia < ib); }
#define CAS(a, b) do { if (!before(kk[a], id[a], kk[b], id[b])) { \
	const unsigned tk = kk[a]; kk[a] = kk[b]; kk[b] = tk; const int ti_ = id[a]; id[a] = id[b]; id[b] = ti_; \
	const float ts = sv[a]; sv[a] = sv[b]; sv[b] = ts; } } while (0)

template <int TC>
DEV void topk_warp(const Params& p, int* cnt, int t, int lane, int* rt_s, int par) {
	const int T = TC ? TC : p.T;
	constexpr bool RCWT = K1RCW && (TC == 1 || TC == 8);
	float bsv[8];
#pragma unroll
	for (int j = 0; j < 8; ++j) bsv[j] = __ldg(p.rbias + lane + 32 * j);
	int ls = 0;
#pragma unroll 1
	for (int pass = 0; pass < 2; ++pass) {
		const bool real = pass != 0;
		if (real) {
			asm volatile("griddepcontrol.wait;" ::: "memory");
			if (t == 0) {
				int* oc = p.cnt + (par ^ 1) * (C_N * CL);
				for (int i = lane; i < C_N; i += 32) oc[i * CL] = 0;
				p.stats[(par ^ 1) * 32 + lane] = 0.f;
				__threadfence();
				__syncwarp();
				if (lane == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
			}
			ls = *p.local_start;
			if (!RCWT && lane == 0) {
				while (ld_acquire(&cnt[C_RDONE * CL]) < ((TC == 1 && RING8) ? NR6 : NR)) { __nanosleep(20); }
			}
			__syncwarp();
			if (lane == 0) STAMP(16);
		}
		unsigned kk[8];
		int id[8];
		float sv[8];
		if constexpr (RCWT) {
			unsigned long long* rw = reinterpret_cast<unsigned long long*>(p.rt_acc) + t * NE + lane;
			unsigned long long wv[8];
#pragma unroll
			for (int j = 0; j < 8; ++j) wv[j] = ld_rlx_u64(rw + 32 * j);
			if (real) {
				for (;;) {
					bool miss = false;
#pragma unroll
					for (int j = 0; j < 8; ++j) {
						if ((wv[j] >> 60) != (unsigned long long)NSPL) { miss = true; wv[j] = ld_rlx_u64(rw + 32 * j); }
					}
					if (!miss) break;
					__nanosleep(20);
				}
			}
#pragma unroll
			for (int j = 0; j < 8; ++j) {
				const long long s = (long long)(wv[j] & ((1ull << 60) - 1ull)) - ((long long)NSPL << 56);
				sv[j] = (float)((double)s * (1.0 / 4294967296.0));
				if (real) rw[32 * j] = 0ull;
			}
		} else {
#pragma unroll
			for (int j = 0; j < 8; ++j) sv[j] = __ldcg(p.rt_acc + t * NE + lane + 32 * j);
		}
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			if (!RCWT && real) p.rt_acc[t * NE + lane + 32 * j] = 0.f;
			const float s = sigmoidf_(sv[j] * p.rmult);
			sv[j] = s;
			const unsigned ub = __float_as_uint(s + bsv[j]);
			kk[j] = ub ^ ((ub >> 31) ? 0xFFFFFFFFu : 0x80000000u);
			id[j] = lane + 32 * j;
		}
		CAS(0, 1); CAS(2, 3); CAS(4, 5); CAS(6, 7);
		CAS(0, 2); CAS(1, 3); CAS(4, 6); CAS(5, 7);
		CAS(1, 2); CAS(5, 6); CAS(0, 4); CAS(3, 7);
		CAS(1, 5); CAS(2, 6);
		CAS(1, 4); CAS(3, 6);
		CAS(2, 4); CAS(3, 5);
		CAS(3, 4);
		int sel_id = 0;
		float sel_s = 0.f, total = 0.f;
#pragma unroll 1
		for (int k = 0; k < 8; ++k) {
			const unsigned mk = __reduce_max_sync(0xffffffffu, kk[0]);
			const int bi = (int)__reduce_min_sync(0xffffffffu, kk[0] == mk ? (unsigned)id[0] : 0xFFFFFFFFu);
			const bool mine = id[0] == bi;
			const float s = __shfl_sync(0xffffffffu, mine ? sv[0] : 0.f, bi & 31);
			total += s;
			if (lane == k) { sel_id = bi; sel_s = s; }
			if (mine) {
#pragma unroll
				for (int j = 0; j < 7; ++j) { kk[j] = kk[j + 1]; id[j] = id[j + 1]; sv[j] = sv[j + 1]; }
				kk[7] = 0u; id[7] = 0x7fffffff; sv[7] = 0.f;
			}
		}
		const float wsel = sel_s / (total + 1e-15f);
		if (real && lane < 8) {
			p.topk_ids[t * 8 + lane] = sel_id;
			p.topk_w[t * 8 + lane] = wsel;
		}
		int old = T - 1;
		const bool fast1 = T1FAST && T == 1;
		if (real && !fast1) {
			__threadfence();
			__syncwarp();
			if (lane == 0) STAMP(17);
			if (lane == 0) old = atomicAdd(&cnt[C_KCNT * CL], 1);
			old = __shfl_sync(0xffffffffu, old, 0);
		}
		if (real && fast1 && lane == 0) STAMP(17);
		if (old == T - 1) {
			if (real && !fast1) __threadfence();
			if (real) {
				__syncwarp();
				if (lane == 0 && p.ids_flag) { st_release(p.ids_flag, 1); STAMP(27); }
			}
			const int npair = T * 8;
			int e0 = -1, e1 = -1;
			if (lane < npair) {
				const int v = ((fast1 ? sel_id : __ldcg(p.topk_ids + lane)) - ls) & 255;
				e0 = v < 32 ? v : -1;
			}
			if (lane + 32 < npair) { const int v = (__ldcg(p.topk_ids + lane + 32) - ls) & 255; e1 = v < 32 ? v : -1; }
			rt_s[lane] = 0;
			__syncwarp();
			if (e0 >= 0) atomicAdd(&rt_s[e0], 1);
			__syncwarp();
			const int c0e1 = e1 >= 0 ? rt_s[e1] : 0;
			__syncwarp();
			if (e1 >= 0) atomicAdd(&rt_s[e1], 1);
			__syncwarp();
			const int c = rt_s[lane];
			const int v8 = (c + 7) & ~7;
			int a = v8;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) {
				const int u = __shfl_up_sync(0xffffffffu, a, d);
				if (lane >= d) a += u;
			}
			const int offe = a - v8;
			const unsigned lt = (1u << lane) - 1u;
			const int r0 = __popc(__match_any_sync(0xffffffffu, e0) & lt);
			const int r1 = __popc(__match_any_sync(0xffffffffu, e1) & lt) + c0e1;
			const int off0 = __shfl_sync(0xffffffffu, offe, e0 < 0 ? 0 : e0);
			const int off1 = __shfl_sync(0xffffffffu, offe, e1 < 0 ? 0 : e1);
			if (real) {
				if (lane < npair) p.pos_of_pair[lane] = e0 >= 0 ? off0 + r0 : -1;
				if (lane + 32 < npair) p.pos_of_pair[lane + 32] = e1 >= 0 ? off1 + r1 : -1;
				if (!fast1) __threadfence();
				__syncwarp();
				if (lane == 0) {
					st_release(&cnt[C_TOPK * CL], 1);
				}
			}
		}
		__syncwarp();
	}
	asm volatile("bar.arrive 2, %0;" :: "n"(NCT + 32) : "memory");
}

// Fused layer head for T = 1 or 8: o projection, attention boundary, pre-FFN norm, pooler and router, top-k, pre-expert norm.
template <int TC>
__global__ void __launch_bounds__((TC == 8 && K1O8H) ? NTHR + 128 : NTHR, 1) k1_kernel(const Params p) {
	extern __shared__ __align__(1024) uint8_t smem[];
	constexpr int MACCT = MACC;
	uint8_t* ring = smem + OFF_RING;
	constexpr bool R8 = TC == 1 && RING8;
	constexpr int NS = R8 ? 8 : (TC == 8 || (TC == 1 && RING6)) ? NW + 1 : NW;
	constexpr int SLS = R8 ? SLOT8 : TC == 8 ? SLOT8R : SLOT;
	constexpr int OFF_HX = R8 ? R8_OFF_HX : (TC != 8 && NS > NW) ? OFF_HB + XS : OFF_H32;
	float* h32 = reinterpret_cast<float*>(smem + OFF_HX);
	constexpr int OFF_HB8 = TC == 8 ? OFF_HB + 3 * KSL * 4 : OFF_HB;
	static_assert(6 * SLOT8R <= OFF_H32 && OFF_HB + 3 * KSL * 4 + 8 * XS == OFF_BAR && (6 + K1RX) * SLOT8R <= OFF_HB + 3 * KSL * 4, "ring8_at layout");
	uint8_t* xo = smem + (TC != 1 ? OFF_HB8 : OFF_HX);
	uint8_t* hb = smem + (R8 ? R8_OFF_HB : OFF_HB8);
	float* coef = reinterpret_cast<float*>(smem + (TC == 8 ? OFF_HB : OFF_COEF));
	uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
	uint64_t* empty = full + (TC == 8 ? 8 : NS);
	uint64_t* kbar = R8 ? reinterpret_cast<uint64_t*>(smem + R8_OFF_KBAR) : full + 2 * NS;
	static_assert((R8 || 3 * NS <= 4 * NW) && NS <= 8, "ring6 barriers");
	int4* info = reinterpret_cast<int4*>(smem + OFF_INFO);
	float* red_s = reinterpret_cast<float*>(smem + OFF_RED);
	int* nod_s = reinterpret_cast<int*>(smem + OFF_NOD);
	int* pct_s = nod_s + 8;
	float2* rr_s = reinterpret_cast<float2*>(smem + OFF_RR);
	float* pn_s = reinterpret_cast<float*>(smem + OFF_PN);
	int* rt_s = reinterpret_cast<int*>(smem + OFF_RT);
	int* ot_s = reinterpret_cast<int*>(smem + OFF_OT);
	uint64_t* obar = reinterpret_cast<uint64_t*>(smem + OFF_OT + 8);
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int T = TC ? TC : p.T;
	constexpr bool O8H = TC == 8 && K1O8H;
	constexpr int B3N = NCT + 32 + (O8H ? 128 : 0);
	constexpr int HJT = TC ? (TC * (KSL / 4) + NCT - 1) / NCT : HJ;
	const int split = TC == 1 ? (int)(blockIdx.x % NSPL) : (int)((blockIdx.x / CLN) % NSPL);
	const int crank = TC == 1 ? 0 : (int)(blockIdx.x % CLN);
	uint64_t* hbar = full + 3 * NS;
	uint64_t* xrdy = full + 3 * NS + 1;
	static_assert(TC == 1 || 3 * NS + 2 <= 4 * NW, "cluster barriers");
	if (tid == 0) {
		const unsigned old = atomicInc(reinterpret_cast<unsigned*>(p.cnt + C_ARR * CL), 2u * gridDim.x - 1u);
		ot_s[1] = old >= gridDim.x ? 1 : 0;
		if constexpr (TC == 1 && K1TG1) nod_s[6] = (int)(atomicAdd(reinterpret_cast<unsigned*>(p.cnt + 77 * CL), 1u) / gridDim.x);
		if constexpr (TC == 8 && K1TG8) nod_s[6] = (int)(atomicAdd(reinterpret_cast<unsigned*>(p.cnt + 78 * CL), 1u) / gridDim.x);
		if constexpr (TC == 8) {
			for (int s = 0; s < 6 + K1RX; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 1); }
		} else {
			for (int s = 0; s < NS; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 1); mbar_init(&kbar[s], 1); }
		}
		mbar_init(obar, 1);
		if constexpr (TC != 1) {
			mbar_init(hbar, 1);
			mbar_init(xrdy, CLN - 1);
			mbar_expect_tx(hbar, (uint32_t)T * (KSL * 4 + ((TC == 8 && K1TG8) ? 0 : KSL * 2)));
		}
		nod_s[13] = 0;
		nod_s[7] = 0;
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		if (blockIdx.x != 0 || !LATE0) trigger_after(old);
	}
	__syncthreads();
	if constexpr (TC != 1) ccl_arrive_relaxed();
	const int par = ot_s[1];
	int* cnt = p.cnt + par * (C_N * CL);
	float* stats = p.stats + par * 32;
	if (warp == PWARP) {
		if (lane == 0) {
			producer<TC>(p, cnt, ring, full, empty, kbar, info, nod_s + 15, split, ot_s, obar);
		}
		return;
	}
	if (warp == KWARP) {
		if constexpr (TC != 1) {
			ccl_wait();
			asm volatile("bar.sync 3, %0;" :: "n"(B3N) : "memory");
			if (lane == 0) {
#pragma unroll 1
				for (int r = 1; r < CLN; ++r) mbar_arrive_peer(xrdy, (uint32_t)((crank + r) % CLN));
			}
			__syncwarp();
		}
		if ((int)blockIdx.x < T) topk_warp<TC>(p, cnt, blockIdx.x, lane, rt_s, par);
		return;
	}
	if constexpr (O8H) {
		if (warp > KWARP) {
			const int hw = warp - KWARP - 1;
			asm volatile("bar.sync 3, %0;" :: "n"(B3N) : "memory");
			mbar_wait(obar, 0);
			if (hw < *reinterpret_cast<volatile int*>(ot_s)) {
				mbar_wait(&full[hw], 0);
				uint8_t* sdh = ring + hw * SLOT;
				const uint32_t hlo = (uint32_t)((lane & 7) * XS + (lane >> 3) * 16);
				float hacc[4] = {0.f, 0.f, 0.f, 0.f};
				c12_half<false, TU / 2, TU, false, MACCT>(hacc, sdh, xo, smem_u32(xo), hlo, lane);
				reinterpret_cast<float4*>(sdh + C12_TILE)[lane] = make_float4(hacc[0], hacc[1], hacc[2], hacc[3]);
				asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
				asm volatile("bar.arrive %0, 64;" :: "r"(4 + hw) : "memory");
			}
			return;
		}
	}
	const int c0 = split * KSL;
	constexpr bool PN1 = PNM && TC == 1;
	{
		float4 cv[5];
#pragma unroll
		for (int j = 0; j < 5; ++j) {
			const int i = tid + j * NCT;
			if (i < 3 * KSL / 4) {
				const int which = i / (KSL / 4), c = (i % (KSL / 4)) * 4;
				const float* src = which == 0 ? p.alpha1 : which == 1 ? p.beta1 : p.gffn;
				cv[j] = __ldg(reinterpret_cast<const float4*>(src + c0 + c));
			}
		}
#pragma unroll
		for (int j = 0; j < 5; ++j) {
			const int i = tid + j * NCT;
			if (i < 3 * KSL / 4) *reinterpret_cast<float4*>(coef + i * 4) = cv[j];
		}
		if (tid == 0) {
			const uint32_t sb = (uint32_t)T * HID * 4;
			const uint32_t per = ((sb + gridDim.x - 1) / gridDim.x + 15u) & ~15u;
			const uint32_t b0 = blockIdx.x * per;
			if (b0 < sb) prefetch_l2(reinterpret_cast<const uint8_t*>(p.stream) + b0, min(per, sb - b0));
		}
	}
	if constexpr (TC != 1) {
		if (tid == 0) {
			uint64_t pl;
			asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pl));
			for (int t = 0; t < T; ++t) bulk_g2s(h32 + t * KSL, p.stream + (size_t)t * HID + c0, KSL * 4, hbar, pl);
		}
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	{
		const int n4 = p.zero_n >> 2;
		for (int i = blockIdx.x * NCT + tid; i < n4; i += gridDim.x * NCT)
			reinterpret_cast<float4*>(p.zero_ptr)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
		for (int i = blockIdx.x * NCT + tid; i < DE / 4; i += gridDim.x * NCT)
			reinterpret_cast<float4*>(p.p_acc + (size_t)(8 + (par ^ 1)) * DE)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
		if (blockIdx.x == 0 && tid == 0 && p.ids_flag) p.ids_flag[8] = par;
		uint4 v[7];
#pragma unroll
		for (int j = 0; j < 7; ++j) {
			const int idx = tid + j * NCT;
			if (idx < T * 128) v[j] = __ldcg(reinterpret_cast<const uint4*>(p.attn) + idx);
		}
#pragma unroll
		for (int j = 0; j < 7; ++j) {
			const int idx = tid + j * NCT;
			if (idx < T * 128) {
				if (TC == 1 && C12PX) {
					uint32_t* xw = reinterpret_cast<uint32_t*>(xo + (idx >> 7) * XS);
					const int c = idx & 127, wi = (c >> 2) * 16 + (c & 3);
					xw[wi] = v[j].x; xw[wi + 4] = v[j].y; xw[wi + 8] = v[j].z; xw[wi + 12] = v[j].w;
				} else {
					*reinterpret_cast<uint4*>(xo + (idx >> 7) * XS + (idx & 127) * 16) = v[j];
				}
			}
		}
	}
	if constexpr (TC != 1) {
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
		asm volatile("bar.arrive 3, %0;" :: "n"(B3N) : "memory");
	}
	bar_consumers();
	if (tid == 0) STAMP(1);
	const int g = lane >> 2, tp = (lane & 3) * 2;
	const int mi = lane >> 3, rr = lane & 7;
	const uint32_t loff = (uint32_t)((rr < T ? rr : 0) * XS + mi * 16);
	constexpr bool PXT = TC == 1 && C12PX;
	const uint32_t loffp = PXT ? (uint32_t)((((lane >> 2) < T) ? (lane >> 2) : 0) * XS + (lane & 3) * 16) : loff;
	const uint32_t xo_b = smem_u32(xo), hb_b = smem_u32(hb);
	float st[2][4];
#pragma unroll
	for (int a = 0; a < 2; ++a) st[a][0] = st[a][1] = st[a][2] = st[a][3] = 0.f;
	int nodone = 0, pcount = 0;
	constexpr bool FW = (TC == 1 && K1TG1) || (TC == 8 && K1TG8);
	const unsigned tg_e = FW ? (unsigned)nod_s[6] : 0u;
	const uint32_t tg16 = ((tg_e & 0x7fffu) | 0x8000u) << 16;
	const unsigned tg32 = tg_e | 0x80000000u;
	uint32_t* tg_a = reinterpret_cast<uint32_t*>(p.a_buf + 32768);
	unsigned long long* tg_s = reinterpret_cast<unsigned long long*>(p.a_buf + 32768 + 8192);
	uint32_t* tg8_a = reinterpret_cast<uint32_t*>(p.a_buf + 65536);
	unsigned long long* tg8_s = reinterpret_cast<unsigned long long*>(p.a_buf + 131072);
	(void)tg8_a; (void)tg8_s; (void)tg_a; (void)tg_s; (void)tg16; (void)tg32;
	constexpr bool USHARE = TC == 1;
	bool hdone = false;
	const int w = warp;
	uint8_t* sd = ring;
	int o_total = -1;
	constexpr bool RCWT = K1RCW && (TC == 1 || TC == 8);
	for (int seq = w;; seq += NW) {
		int sl, gen;
		if constexpr (TC == 8) {
			if (seq >= 6 && o_total < 0) {
				mbar_wait(obar, 0);
				o_total = *ot_s;
			}
			ring8_at(seq, o_total < 0 ? 0x40000000 : o_total + 6, sl, gen);
		} else {
			sl = seq % NS;
			gen = seq / NS;
		}
		const uint32_t ph = gen & 1;
		sd = ring + sl * SLS;
		if (NS > NW && (TC == 8 ? gen > 0 : seq >= NS)) mbar_wait(&empty[sl], (gen - 1) & 1);
		bool o_tile = true;
		if (!hdone) {
			if (o_total < 0 && mbar_test(obar, 0)) o_total = *ot_s;
			o_tile = false;
			if (o_total < 0 || seq < o_total) {
				bool landed = false;
				for (;;) {
					if (mbar_test(&full[sl], ph)) { landed = true; break; }
					if (o_total < 0 && mbar_test(obar, 0)) {
						o_total = *ot_s;
						if (seq >= o_total) break;
					}
				}
				o_tile = landed && info[sl].x == KIND_O;
			}
		}
		if (!o_tile) {
			hdone = true;
#pragma unroll
			for (int a = 0; a < 2; ++a)
#pragma unroll
				for (int q = 0; q < 4; ++q) {
					float v = st[a][q];
					v += __shfl_xor_sync(0xffffffffu, v, 4);
					v += __shfl_xor_sync(0xffffffffu, v, 8);
					v += __shfl_xor_sync(0xffffffffu, v, 16);
					st[a][q] = v;
				}
			if (lane < 4) {
#pragma unroll
				for (int a = 0; a < 2; ++a)
#pragma unroll
					for (int q = 0; q < 4; ++q) red_s[w * 32 + (lane * 2 + a) * 4 + q] = st[a][q];
			}
			if (lane == 0) { nod_s[w] = nodone; STAMP_MAX(26); }
			bar_consumers();
			if (tid == 0) STAMP(2);
			if (w == 0) {
				int ncta_o = 0;
#pragma unroll
				for (int ww = 0; ww < NW; ++ww) ncta_o += nod_s[ww];
				if constexpr (FW) {
					float s = 0.f;
#pragma unroll
					for (int ww = 0; ww < NW; ++ww) s += red_s[ww * 32 + lane];
					if (ncta_o == 0) s = 0.f;
					if constexpr (TC == 1) {
						if (lane < 4) tg_s[blockIdx.x * 4 + lane] = ((unsigned long long)tg32 << 32) | __float_as_uint(s);
					} else {
						st_rlx_u64(tg8_s + blockIdx.x * 32 + lane, ((unsigned long long)tg32 << 32) | __float_as_uint(s));
						if (lane == 0) mbar_wait_cl(xrdy, 0);
					}
				}
				if (!FW && ncta_o > 0) {
					float s = 0.f;
#pragma unroll
					for (int ww = 0; ww < NW; ++ww) s += red_s[ww * 32 + lane];
					if ((lane >> 2) < T) red_add(stats + lane, s);
					__threadfence();
					__syncwarp();
					if (lane == 0) atomicAdd(&cnt[C_ODONE * CL], ncta_o);
				}
				if (lane == 0) {
					*reinterpret_cast<volatile int*>(nod_s + 7) = 1;
				}
				if (!FW && lane == 0) {
					while (ld_acquire(&cnt[C_ODONE * CL]) < NO) { __nanosleep(20); }
					if constexpr (TC != 1) {
						mbar_wait_cl(xrdy, 0);
						asm volatile("fence.proxy.async.global;" ::: "memory");
						const __nv_bfloat16* ab16 = reinterpret_cast<const __nv_bfloat16*>(p.a_buf);
						for (int t = crank; t < T; t += CLN) {
							mc_bulk(hb + t * XS, ab16 + (size_t)t * HID + c0, KSL * 2, hbar, (uint16_t)((1 << CLN) - 1));
						}
					}
				}
				__syncwarp();
			}
			bar_consumers();
			if (tid == 0) STAMP(3);
			{
				uint2 av[HJ];
				float4 sv[HJ];
#pragma unroll
				for (int j = 0; j < HJT; ++j) {
					const int i = tid + j * NCT;
					if (TC == 1 && i < T * (KSL / 4)) {
						const int t = i >> 8, cg = i & 255;
						const uint4* ap = reinterpret_cast<const uint4*>(tg_a + c0 + cg * 4);
						uint4 q = __ldcg(ap);
						while (((q.x ^ tg16) | (q.y ^ tg16) | (q.z ^ tg16) | (q.w ^ tg16)) >> 16) { __nanosleep(20); q = __ldcg(ap); }
						av[j] = make_uint2((q.x & 0xffffu) | (q.y << 16), (q.z & 0xffffu) | (q.w << 16));
						(void)t;
						sv[j] = __ldg(reinterpret_cast<const float4*>(p.stream + (size_t)t * HID + c0 + cg * 4));
					}
				}
				float tg8_s4 = 0.f;
				if constexpr (TC == 8 && K1TG8) {
					const int G = (int)gridDim.x;
					if (tid < G) {
						const unsigned long long* pw = tg8_s + tid * 32 + 31;
						while ((unsigned)(ld_rlx_u64(pw) >> 32) != tg32) __nanosleep(32);
					}
					bar_consumers();
					if (tid == 0) STAMP(30);
					constexpr int NAC = (8 * (KSL / 4) + NCT - 1) / NCT;
					constexpr int RSTEP = NCT / 8;
					constexpr int NSR = (MAXCTA + RSTEP - 1) / RSTEP;
					const int qd = tid & 7, rb = tid >> 3;
					uint4 aq[NAC];
					ulonglong2 sq[NSR][2];
#pragma unroll
					for (int k = 0; k < NAC; ++k) {
						const int j = tid + k * NCT;
						if (j < 8 * (KSL / 4)) aq[k] = ld_rlx_v4(tg8_a + (size_t)(j >> 8) * HID + c0 + (j & 255) * 4);
					}
#pragma unroll
					for (int k = 0; k < NSR; ++k) {
						const int c = rb + k * RSTEP;
						if (c < G) {
							sq[k][0] = ld_rlx_v2u64(tg8_s + c * 32 + qd * 4);
							sq[k][1] = ld_rlx_v2u64(tg8_s + c * 32 + qd * 4 + 2);
						} else {
							const unsigned long long z = (unsigned long long)tg32 << 32;
							sq[k][0] = make_ulonglong2(z, z);
							sq[k][1] = make_ulonglong2(z, z);
						}
					}
					for (;;) {
						bool miss = false;
#pragma unroll
						for (int k = 0; k < NAC; ++k) {
							const int j = tid + k * NCT;
							if (j < 8 * (KSL / 4) && tg_bad4(aq[k], tg16)) {
								miss = true;
								aq[k] = ld_rlx_v4(tg8_a + (size_t)(j >> 8) * HID + c0 + (j & 255) * 4);
							}
						}
#pragma unroll
						for (int k = 0; k < NSR; ++k) {
							const int c = rb + k * RSTEP;
							if (c < G) {
								if ((unsigned)(sq[k][0].x >> 32) != tg32 || (unsigned)(sq[k][0].y >> 32) != tg32) {
									miss = true;
									sq[k][0] = ld_rlx_v2u64(tg8_s + c * 32 + qd * 4);
								}
								if ((unsigned)(sq[k][1].x >> 32) != tg32 || (unsigned)(sq[k][1].y >> 32) != tg32) {
									miss = true;
									sq[k][1] = ld_rlx_v2u64(tg8_s + c * 32 + qd * 4 + 2);
								}
							}
						}
						if (!miss) break;
						__nanosleep(20);
					}
#pragma unroll
					for (int k = 0; k < NAC; ++k) {
						const int j = tid + k * NCT;
						if (j < 8 * (KSL / 4)) {
							const uint4 u = aq[k];
							*reinterpret_cast<uint2*>(hb + (j >> 8) * XS + (j & 255) * 8) =
								make_uint2((u.x & 0xffffu) | (u.y << 16), (u.z & 0xffffu) | (u.w << 16));
						}
					}
					float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
#pragma unroll
					for (int k = 0; k < NSR; ++k) {
						f0 += __uint_as_float((unsigned)sq[k][0].x);
						f1 += __uint_as_float((unsigned)sq[k][0].y);
						f2 += __uint_as_float((unsigned)sq[k][1].x);
						f3 += __uint_as_float((unsigned)sq[k][1].y);
					}
					f0 += __shfl_xor_sync(0xffffffffu, f0, 8); f0 += __shfl_xor_sync(0xffffffffu, f0, 16);
					f1 += __shfl_xor_sync(0xffffffffu, f1, 8); f1 += __shfl_xor_sync(0xffffffffu, f1, 16);
					f2 += __shfl_xor_sync(0xffffffffu, f2, 8); f2 += __shfl_xor_sync(0xffffffffu, f2, 16);
					f3 += __shfl_xor_sync(0xffffffffu, f3, 8); f3 += __shfl_xor_sync(0xffffffffu, f3, 16);
					if (lane < 8) {
						red_s[w * 32 + lane * 4 + 0] = f0;
						red_s[w * 32 + lane * 4 + 1] = f1;
						red_s[w * 32 + lane * 4 + 2] = f2;
						red_s[w * 32 + lane * 4 + 3] = f3;
					}
					bar_consumers();
					if (tid == 0) STAMP(31);
					if (w == 0) {
#pragma unroll
						for (int ww = 0; ww < NW; ++ww) tg8_s4 += red_s[ww * 32 + lane];
					}
				}
				if (w == 0) {
					float s4;
					if constexpr (TC == 8 && K1TG8) {
						s4 = tg8_s4;
					} else
						if constexpr (TC == 1) {
							constexpr int SK = (MAXCTA + 7) / 8;
							const int qd = lane & 3, c00 = lane >> 2, G = (int)gridDim.x;
							unsigned long long sv8[SK];
#pragma unroll
							for (int k = 0; k < SK; ++k) {
								const int c = c00 + 8 * k;
								sv8[k] = c < G ? __ldcg(tg_s + c * 4 + qd) : ((unsigned long long)tg32 << 32);
							}
							for (bool miss = true; miss;) {
								miss = false;
#pragma unroll
								for (int k = 0; k < SK; ++k) {
									if ((unsigned)(sv8[k] >> 32) != tg32) { miss = true; sv8[k] = __ldcg(tg_s + (c00 + 8 * k) * 4 + qd); }
								}
								if (miss) __nanosleep(20);
							}
							float acc = 0.f;
#pragma unroll
							for (int k = 0; k < SK; ++k) acc += __uint_as_float((unsigned)sv8[k]);
							acc += __shfl_xor_sync(0xffffffffu, acc, 4);
							acc += __shfl_xor_sync(0xffffffffu, acc, 8);
							acc += __shfl_xor_sync(0xffffffffu, acc, 16);
							s4 = acc;
						} else
					{
						s4 = lane < T * 4 ? __ldcg(stats + lane) : 0.f;
					}
					const int tt = lane & 7;
					const float x0 = __shfl_sync(0xffffffffu, s4, tt * 4 + 0);
					const float x1 = __shfl_sync(0xffffffffu, s4, tt * 4 + 1);
					const float x2 = __shfl_sync(0xffffffffu, s4, tt * 4 + 2);
					const float x3 = __shfl_sync(0xffffffffu, s4, tt * 4 + 3);
					if (lane < T) {
						const float r = rsqrtf(x0 * (1.f / 8192.f) + 1e-8f);
						const float ss2 = x1 + 2.f * r * x2 + r * r * x3;
						rr_s[lane] = make_float2(r, rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f));
					}
					if (lane == 0) STAMP(18);
				}
				bar_consumers();
				if constexpr (TC != 1) mbar_wait(hbar, 0);
				const bool ws1 = TC == 1 ? (int)blockIdx.x < NSPL : ((int)blockIdx.x < CLN * NSPL && crank == 0);
				if constexpr (TC == 1) {
#pragma unroll
					for (int j = 0; j < HJT; ++j) {
						const int i = tid + j * NCT;
						if (i < T * (KSL / 4)) {
							const int t = i >> 8, cg = i & 255;
							const float2 rv = rr_s[t];
							const float4 al = *reinterpret_cast<const float4*>(coef + cg * 4);
							const float4 be = *reinterpret_cast<const float4*>(coef + KSL + cg * 4);
							const float4 ga = *reinterpret_cast<const float4*>(coef + 2 * KSL + cg * 4);
							float4 sj;
							uint2 aj;
							if constexpr (TC == 1) {
								sj = sv[j];
								aj = av[j];
							} else {
								sj = *reinterpret_cast<const float4*>(h32 + t * KSL + cg * 4);
								aj = *reinterpret_cast<const uint2*>(hb + t * XS + cg * 8);
							}
							const float2 aL = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aj.x));
							const float2 aH = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aj.y));
							float4 n;
							n.x = al.x * sj.x + be.x * aL.x * rv.x;
							n.y = al.y * sj.y + be.y * aL.y * rv.x;
							n.z = al.z * sj.z + be.z * aH.x * rv.x;
							n.w = al.w * sj.w + be.w * aH.y * rv.x;
							const float4 hf = make_float4(n.x * rv.y * ga.x, n.y * rv.y * ga.y, n.z * rv.y * ga.z, n.w * rv.y * ga.w);
							*reinterpret_cast<float4*>(h32 + t * KSL + cg * 4) = hf;
							__nv_bfloat162 o0 = __floats2bfloat162_rn(hf.x, hf.y);
							__nv_bfloat162 o1 = __floats2bfloat162_rn(hf.z, hf.w);
							uint2 o;
							o.x = *reinterpret_cast<uint32_t*>(&o0);
							o.y = *reinterpret_cast<uint32_t*>(&o1);
							if (TC == 1 && C12PX) {
								uint32_t* hw = reinterpret_cast<uint32_t*>(hb + t * XS);
								const int c = cg >> 1, wi = (c >> 2) * 16 + (cg & 1) * 8 + (c & 3);
								hw[wi] = o.x; hw[wi + 4] = o.y;
							} else {
								*reinterpret_cast<uint2*>(hb + t * XS + cg * 8) = o;
							}
							if (ws1) *reinterpret_cast<float4*>(p.s1_out + (size_t)t * HID + c0 + cg * 4) = n;
						}
					}
				} else {
					static_assert(NW == 5 && KSL / 4 == 256, "balanced h loop mapping");
					const int g0 = w == 0 ? 6 : w == 4 ? 7 : (w - 1) * 2;
					const int ng = (w == 0 || w == 4) ? 1 : 2;
#pragma unroll 1
					for (int gi = 0; gi < ng; ++gi) {
						const int cg = (g0 + gi) * 32 + lane;
						const float4 al = *reinterpret_cast<const float4*>(coef + cg * 4);
						const float4 be = *reinterpret_cast<const float4*>(coef + KSL + cg * 4);
						const float4 ga = *reinterpret_cast<const float4*>(coef + 2 * KSL + cg * 4);
#pragma unroll
						for (int t = 0; t < (TC ? TC : 8); ++t) {
							if (TC || t < T) {
								const float2 rv = rr_s[t];
								const float4 sj = *reinterpret_cast<const float4*>(h32 + t * KSL + cg * 4);
								const uint2 aj = *reinterpret_cast<const uint2*>(hb + t * XS + cg * 8);
								const float2 aL = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aj.x));
								const float2 aH = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aj.y));
								float4 n;
								n.x = al.x * sj.x + be.x * aL.x * rv.x;
								n.y = al.y * sj.y + be.y * aL.y * rv.x;
								n.z = al.z * sj.z + be.z * aH.x * rv.x;
								n.w = al.w * sj.w + be.w * aH.y * rv.x;
								const float4 hf = make_float4(n.x * rv.y * ga.x, n.y * rv.y * ga.y, n.z * rv.y * ga.z, n.w * rv.y * ga.w);
								if constexpr (TC != 8) *reinterpret_cast<float4*>(h32 + t * KSL + cg * 4) = hf;
								__nv_bfloat162 o0 = __floats2bfloat162_rn(hf.x, hf.y);
								__nv_bfloat162 o1 = __floats2bfloat162_rn(hf.z, hf.w);
								uint2 o;
								o.x = *reinterpret_cast<uint32_t*>(&o0);
								o.y = *reinterpret_cast<uint32_t*>(&o1);
								*reinterpret_cast<uint2*>(hb + t * XS + cg * 8) = o;
								if (ws1) *reinterpret_cast<float4*>(p.s1_out + (size_t)t * HID + c0 + cg * 4) = n;
							}
						}
					}
				}
			}
			bar_consumers();
			if (tid == 0) STAMP(4);
			if (tid == 0) *reinterpret_cast<volatile int*>(nod_s + 13) = 1;
		}
		mbar_wait(&full[sl], ph);
		const int4 ti = info[sl];
		if (ti.x == KIND_END) { if (lane == 0) STAMP_MAX(9); break; }
		if (USHARE ? ti.x != KIND_R : ti.x == KIND_O) {
			static_assert(!OBF, "a12u: shared c12_tile branch needs OBF=0");
			const bool iso = USHARE ? ti.x == KIND_O : true;
			if (iso && lane == 0) STAMP_MIN(21);
			const int row0 = (iso ? split * NO_PER + ti.y : ti.y) * 16 + g, row1 = row0 + 8;
			float sv0[2], sv1[2];
			if (iso) {
#pragma unroll
				for (int a = 0; a < 2; ++a) {
					const int t = tp + a;
					sv0[a] = t < T ? __ldg(p.stream + (size_t)t * HID + row0) : 0.f;
					sv1[a] = t < T ? __ldg(p.stream + (size_t)t * HID + row1) : 0.f;
				}
			}
			float acc[4] = {0.f, 0.f, 0.f, 0.f};
			if constexpr (O8H) {
				if (seq < 4) {
					c12_half<PXT, 0, TU / 2, true, MACCT>(acc, sd, xo, xo_b, loffp, lane);
					asm volatile("bar.sync %0, 64;" :: "r"(4 + seq) : "memory");
					const float4 hp = reinterpret_cast<const float4*>(sd + C12_TILE)[lane];
					acc[0] += hp.x; acc[1] += hp.y; acc[2] += hp.z; acc[3] += hp.w;
				} else {
					c12_tile<PXT, MACCT>(acc, sd, xo, xo_b, loffp, lane);
				}
			} else {
				c12_tile<PXT, MACCT>(acc, sd, iso ? xo : hb, iso ? xo_b : hb_b, loffp, lane);
			}
			__syncwarp();
			if (lane == 0) { mbar_arrive(&empty[sl]); if (iso) STAMP_MAX(22); }
			if (iso) {
				const int lr0 = row0 - c0, lr1 = lr0 + 8;
				const float al0 = coef[lr0], al1 = coef[lr1];
				const float be0 = coef[KSL + lr0], be1 = coef[KSL + lr1];
#pragma unroll
				for (int a = 0; a < 2; ++a) {
					const int t = tp + a;
					if (t < T) {
						const __nv_bfloat16 ab0 = __float2bfloat16_rn(acc[a] * p.oscale), ab1 = __float2bfloat16_rn(acc[2 + a] * p.oscale);
						const float a0 = __bfloat162float(ab0), a1 = __bfloat162float(ab1);
						if constexpr (TC == 1 && K1TG1) {
							tg_a[row0] = (uint32_t)__bfloat16_as_ushort(ab0) | tg16;
							tg_a[row1] = (uint32_t)__bfloat16_as_ushort(ab1) | tg16;
						} else if constexpr (TC == 8 && K1TG8) {
							st_rlx_u32(tg8_a + (size_t)t * HID + row0, (uint32_t)__bfloat16_as_ushort(ab0) | tg16);
							st_rlx_u32(tg8_a + (size_t)t * HID + row1, (uint32_t)__bfloat16_as_ushort(ab1) | tg16);
						} else {
							reinterpret_cast<__nv_bfloat16*>(p.a_buf)[(size_t)t * HID + row0] = ab0;
							reinterpret_cast<__nv_bfloat16*>(p.a_buf)[(size_t)t * HID + row1] = ab1;
						}
						const float as0 = al0 * sv0[a], as1 = al1 * sv1[a], ba0 = be0 * a0, ba1 = be1 * a1;
						st[a][0] += a0 * a0 + a1 * a1;
						st[a][1] += as0 * as0 + as1 * as1;
						st[a][2] += as0 * ba0 + as1 * ba1;
						st[a][3] += ba0 * ba0 + ba1 * ba1;
					}
				}
				++nodone;
				if (lane == 0) { COUNT(13); STAMP_MAX(28); }
			} else if (USHARE) {
#pragma unroll
				for (int a = 0; a < 2; ++a) {
					const int t = tp + a;
					if (t < T) {
						red_add(p.p_acc + (size_t)(PN1 ? 8 + par : t) * DE + row0, acc[a] * p.pscale);
						red_add(p.p_acc + (size_t)(PN1 ? 8 + par : t) * DE + row1, acc[2 + a] * p.pscale);
					}
				}
				++pcount;
				if (lane == 0) { STAMP_MIN(7); STAMP_MAX(8); COUNT(15); }
			}
		} else if (TC != 8 && ti.x == KIND_R) {
			const float* wsl = reinterpret_cast<const float*>(sd);
			const int row_base = ti.y * (R8 ? R6 : 8);
			if (T == 1) {
				float acc[8];
#pragma unroll
				for (int r = 0; r < 8; ++r) acc[r] = 0.f;
#pragma unroll 2
				for (int i = 0; i < 8; ++i) {
					const int k = i * 128 + lane * 4;
					const float4 hv = *reinterpret_cast<const float4*>(h32 + k);
#pragma unroll
					for (int r = (R8 ? R6 : 8) - 1; r >= 0; --r) {
						const float4 wv = *reinterpret_cast<const float4*>(wsl + r * KSL + k);
						float x = acc[r];
						x = fmaf(wv.x, hv.x, x); x = fmaf(wv.y, hv.y, x);
						x = fmaf(wv.z, hv.z, x); x = fmaf(wv.w, hv.w, x);
						acc[r] = x;
					}
				}
				__syncwarp();
				if (lane == 0) mbar_arrive(&empty[sl]);
				bfly<16, 8>(acc, lane);
				bfly<8, 8>(acc, lane);
				bfly<4, 8>(acc, lane);
				float v = acc[0];
				v += __shfl_xor_sync(0xffffffffu, v, 2);
				v += __shfl_xor_sync(0xffffffffu, v, 1);
				if ((lane & 3) == 0 && (!R8 || (lane >> 2) < min(R6, NE - row_base))) {
					if constexpr (RCWT) red_u64(reinterpret_cast<unsigned long long*>(p.rt_acc) + row_base + (lane >> 2), cw_enc(v));
					else red_add(p.rt_acc + row_base + (lane >> 2), v);
				}
			} else {
				float acc[64];
#pragma unroll
				for (int j = 0; j < 64; ++j) acc[j] = 0.f;
#pragma unroll 1
				for (int i = 0; i < 8; ++i) {
					const int k = i * 128 + lane * 4;
					float4 hv[8];
#pragma unroll
					for (int t = 0; t < 8; ++t) hv[t] = t < T ? *reinterpret_cast<const float4*>(h32 + t * KSL + k) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
					for (int r = 0; r < 8; ++r) {
						const float4 wv = *reinterpret_cast<const float4*>(wsl + r * KSL + k);
#pragma unroll
						for (int t = 0; t < 8; ++t) {
							float x = acc[r * 8 + t];
							x = fmaf(wv.x, hv[t].x, x); x = fmaf(wv.y, hv[t].y, x);
							x = fmaf(wv.z, hv[t].z, x); x = fmaf(wv.w, hv[t].w, x);
							acc[r * 8 + t] = x;
						}
					}
				}
				__syncwarp();
				if (lane == 0) mbar_arrive(&empty[sl]);
				bfly<16, 64>(acc, lane);
				bfly<8, 64>(acc, lane);
				bfly<4, 64>(acc, lane);
				bfly<2, 64>(acc, lane);
				bfly<1, 64>(acc, lane);
				const int r = lane >> 2;
#pragma unroll
				for (int e = 0; e < 2; ++e) {
					const int t = ((lane & 3) << 1) | e;
					if (t < T) {
						if constexpr (RCWT) red_u64(reinterpret_cast<unsigned long long*>(p.rt_acc) + t * NE + row_base + r, cw_enc(acc[e]));
						else red_add(p.rt_acc + t * NE + row_base + r, acc[e]);
					}
				}
			}
			if constexpr (!RCWT) {
				__threadfence();
				__syncwarp();
				if (lane == 0) { atomicAdd(&cnt[C_RDONE * CL], 1); STAMP_MAX(5); COUNT(14); }
			} else {
				if (lane == 0) { STAMP_MAX(5); COUNT(14); }
			}
		} else {
			const int row0 = ti.y * 16 + g, row1 = row0 + 8;
			float acc[4] = {0.f, 0.f, 0.f, 0.f};
			c12_tile<PXT, MACCT>(acc, sd, hb, hb_b, loffp, lane, TC == 8 && ti.x == KIND_R ? 32 : EXC_CAP);
			__syncwarp();
			if (lane == 0) mbar_arrive(&empty[sl]);
			if (TC == 8 && ti.x == KIND_R) {
				const int r8b = ti.y * 8;
#pragma unroll
				for (int a = 0; a < 2; ++a) {
					const int t = tp + a;
					if (t < T) {
						const float v8 = acc[a] + acc[2 + a] * (1.f / 1024.f);
						if constexpr (RCWT) red_u64(reinterpret_cast<unsigned long long*>(p.rt_acc) + t * NE + r8b + g, cw_enc(v8));
						else red_add(p.rt_acc + t * NE + r8b + g, v8);
					}
				}
				if constexpr (!RCWT) {
					__threadfence();
					__syncwarp();
					if (lane == 0) { atomicAdd(&cnt[C_RDONE * CL], 1); STAMP_MAX(5); COUNT(14); }
				} else {
					if (lane == 0) { STAMP_MAX(5); COUNT(14); }
				}
			} else {
#pragma unroll
				for (int a = 0; a < 2; ++a) {
					const int t = tp + a;
					if (t < T) {
						red_add(p.p_acc + (size_t)(PN1 ? 8 + par : t) * DE + row0, acc[a] * p.pscale);
						red_add(p.p_acc + (size_t)(PN1 ? 8 + par : t) * DE + row1, acc[2 + a] * p.pscale);
					}
				}
				++pcount;
				if (lane == 0) { STAMP_MIN(7); STAMP_MAX(8); COUNT(15); }
			}
		}
	}
	if constexpr (PN1) {
		if ((int)blockIdx.x < T) asm volatile("bar.sync 2, %0;" :: "n"(NCT + 32) : "memory");
	} else {
		if (lane == 0) pct_s[w] = pcount;
		__threadfence();
		bar_consumers();
		if (tid == 0) {
			int tot = 0;
#pragma unroll
			for (int ww = 0; ww < NW; ++ww) tot += pct_s[ww];
			if (tot) atomicAdd(&cnt[(C_PDONE + split) * CL], tot);
		}
		if ((int)blockIdx.x < T) {
			float4 gv[7];
#pragma unroll
			for (int i = 0; i < 7; ++i) {
				const int c = (i * NCT + tid) * 4;
				if (c < DE) gv[i] = __ldg(reinterpret_cast<const float4*>(p.gpre + c));
			}
			if (tid < NSPL) {
				while (ld_acquire(&cnt[(C_PDONE + tid) * CL]) < NP_PER) { __nanosleep(20); }
			}
			bar_consumers();
			if (tid == 0) STAMP(19);
			const int t = blockIdx.x;
			float* row = p.p_acc + (size_t)t * DE;
			float4 v[7];
			float ss = 0.f;
#pragma unroll
			for (int i = 0; i < 7; ++i) {
				const int c = (i * NCT + tid) * 4;
				v[i] = c < DE ? __ldcg(reinterpret_cast<const float4*>(row + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
				ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
			}
			ss = warp_sum(ss);
			if (lane == 0) pn_s[w] = ss;
			bar_consumers();
			float tot = 0.f;
#pragma unroll
			for (int ww = 0; ww < NW; ++ww) tot += pn_s[ww];
			const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
#pragma unroll
			for (int i = 0; i < 7; ++i) {
				const int c = (i * NCT + tid) * 4;
				if (c < DE) {
					const float4 ga = gv[i];
					__nv_bfloat162 o0 = __floats2bfloat162_rn(v[i].x * r * ga.x, v[i].y * r * ga.y);
					__nv_bfloat162 o1 = __floats2bfloat162_rn(v[i].z * r * ga.z, v[i].w * r * ga.w);
					uint2 o;
					o.x = *reinterpret_cast<uint32_t*>(&o0);
					o.y = *reinterpret_cast<uint32_t*>(&o1);
					*reinterpret_cast<uint2*>(p.x_moe + (size_t)t * DE + c) = o;
					*reinterpret_cast<float4*>(row + c) = make_float4(0.f, 0.f, 0.f, 0.f);
				}
			}
			if (tid == 0) STAMP(10);
			asm volatile("bar.sync 2, %0;" :: "n"(NCT + 32) : "memory");
		}
	}
	if (tid == 0) {
	}
}

#define XLIN 0
#define XTAG 0
#define XH16 1
#define XBT 1
#define XOB0 4
#define XKA KA
#define XPB PB
#define XTW 0
#define XMACC MACC
constexpr int XT = 16;
constexpr int XHR = XLIN ? 32 : 16;
constexpr int KIND_U = 4;
constexpr int XU = TU / XSUB;
constexpr int XSB = XU * UB + 32 * 16;
constexpr int XNR_PER = NE / 8;
constexpr int XNR = XNR_PER * NSPL;
constexpr int XNCT = XNW * 32;
constexpr int XPW = XNW, XKW = XNW + 1;
constexpr int XNTHR = XNCT + 64;
constexpr int XFIX = XHR * XS + 3 * KSL * 4 + 56 + XNW * 256 + 128 + XT * 8 + 32 + 256 + 16 + 64;
constexpr int XNSL_MAX = (232448 - XFIX) / (XSB + 32);
constexpr int XNS = XNSL > 0 ? XNSL : (XNSL_MAX > 32 ? 32 : XNSL_MAX);
constexpr int XOFF_HB = XNS * XSB;
constexpr int XOFF_COEF = XOFF_HB + XHR * XS;
constexpr int XOFF_BAR = XOFF_COEF + 3 * KSL * 4;
constexpr int XOFF_INFO = ((XOFF_BAR + (2 * XNS + 7) * 8) + 15) & ~15;
constexpr int XOFF_RED = XOFF_INFO + XNS * 16;
constexpr int XOFF_NOD = XOFF_RED + XNW * 64 * 4;
constexpr int XOFF_RR = XOFF_NOD + 128;
constexpr int XOFF_PN = XOFF_RR + XT * 8;
constexpr int XOFF_RT = XOFF_PN + 32;
constexpr int XOFF_OT = XOFF_RT + 256;
constexpr int XSMEM = XOFF_OT + 16;
constexpr int XURP = XSB / (KSL * 4);
constexpr int XUPN = (XT + XURP - 1) / XURP;
constexpr int XUT = (XUPN + XSUB - 1) / XSUB;
constexpr int XC_OS = C_N, XC_N = C_N + (XLIN ? NSPL : 0), XC_ARR = 2 * XC_N;
static_assert(!XLIN || (XH16 && XURP >= 1 && XC_ARR < 127), "k16: XLIN needs XH16 and room for U rows / counters");
static_assert(!XTAG || XLIN, "k16: XTAG needs XLIN");
constexpr int XTSL = 8, XTPS = NO_PER / XTSL, XTV = XT * XTPS * 8 / 64, XEPI = 127, XRCW = 80;

static_assert(!XBT || (!XLIN && XH16 && XC_ARR < XRCW && XRCW + 8 <= XEPI && NO < 1024 && XTPS * 16 * XTSL == KSL),
	"k16: XBT needs the non-XLIN XH16 path and free counter rows");

DEV void st_rlx64(unsigned long long* p, unsigned long long v) {
	asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

DEV unsigned long long ld_rlx64(const unsigned long long* p) {
	unsigned long long v;
	asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
	return v;
}

DEV void red_rcw(unsigned long long* p, float v, int n) {
	const long long f = __float2ll_rn(v * 1048576.f) + ((long long)n << 42);
	const unsigned long long a = ((unsigned long long)n << 54) + (unsigned long long)f;
	asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(p), "l"(a) : "memory");
}

DEV float rcw_val(unsigned long long w) {
	const long long low = (long long)(w & ((1ull << 54) - 1ull)) - ((long long)NO << 42);
	return (float)((double)low * (1.0 / 1048576.0));
}

DEV void ld_rlx64x2(const unsigned long long* p, unsigned long long& a, unsigned long long& b) {
	asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}

DEV void tag_slice(const Params& p, int split, unsigned ep, uint8_t* hb, int k, int lane) {
	const unsigned long long* xt = reinterpret_cast<const unsigned long long*>(
		reinterpret_cast<const __nv_bfloat16*>(p.a_buf) + (size_t)XT * HID);
	unsigned long long wv[2 * XTV];
	for (;;) {
		bool ok = true;
#pragma unroll
		for (int i = 0; i < XTV; ++i) {
			const int wi = (i * 32 + lane) * 2, t = wi / (XTPS * 8), rem = wi % (XTPS * 8);
			ld_rlx64x2(xt + ((size_t)t * NO + split * NO_PER + k * XTPS) * 8 + rem, wv[2 * i], wv[2 * i + 1]);
		}
#pragma unroll
		for (int i = 0; i < 2 * XTV; ++i) ok = ok && (unsigned)wv[i] == ep;
		if (__all_sync(0xffffffffu, ok)) break;
		__nanosleep(64);
	}
#pragma unroll
	for (int i = 0; i < XTV; ++i) {
#pragma unroll
		for (int h2 = 0; h2 < 2; ++h2) {
			const int wi = (i * 32 + lane) * 2 + h2, t = wi / (XTPS * 8), rem = wi % (XTPS * 8);
			const int c = (k * XTPS + (rem >> 3)) * 16 + (rem & 7);
			const unsigned pk = (unsigned)(wv[2 * i + h2] >> 32);
			*reinterpret_cast<unsigned short*>(hb + t * XS + c * 2) = (unsigned short)(pk & 0xffffu);
			*reinterpret_cast<unsigned short*>(hb + t * XS + (c + 8) * 2) = (unsigned short)(pk >> 16);
		}
	}
}

static_assert(TU % XSUB == 0 && 4 % XSUB == 0, "k16: XSUB must divide 4");
static_assert(XSB % 128 == 0 && XNS == 14 && C12R_TILE == TU * UB + 32 * 16 && C12_TILE == O_TILE, "k16: slot size");
static_assert(XNS >= XSUB && XNS <= 32, "k16: ring");
static_assert(XSMEM <= 232448, "k16: smem");

static_assert(XOFF_HB % 128 == 0 && XOFF_COEF % 16 == 0 && XOFF_BAR % 8 == 0 && XOFF_RED % 16 == 0 &&
	XOFF_RR % 16 == 0, "k16: smem alignment");

static_assert(CLN == 2 && XNW >= 4 && XNW <= 8 && !OBF, "k16: clusters of 2, 4..8 consumer warps, c12 O tiles");
DEV void xbar() { asm volatile("bar.sync 1, %0;" :: "n"(XNCT) : "memory"); }

DEV void xring_wait(const int4* info, uint64_t* full, int q) {
	const volatile int* tag = reinterpret_cast<const volatile int*>(&info[q % XNS].w);
	while (*tag != q) { __nanosleep(16); }
	mbar_wait(&full[q % XNS], (q / XNS) & 1);
}

DEV void xring_release(uint64_t* empty, int q, int lane) {
	__syncwarp();
	if (lane == 0) mbar_arrive(&empty[q % XNS]);
}

template <int NG>
DEV void c12_piece(float (&ma)[NG][XMACC][4], const uint8_t* sd, uint32_t xb, uint32_t loff, int lane, int ub) {
	const uint4* up0 = reinterpret_cast<const uint4*>(sd) + lane;
	uint4 dn0 = up0[0], dn1 = up0[32], dn2 = up0[64];
#pragma unroll 4
	for (int u = 0; u < XU; ++u) {
		uint4 d[3];
		d[0] = dn0; d[1] = dn1; d[2] = dn2;
		if (u + 1 < XU) {
			const uint4* up = up0 + (u + 1) * (UB / 16);
			dn0 = up[0]; dn1 = up[32]; dn2 = up[64];
		}
		uint32_t A[4][4];
#pragma unroll
		for (int ks = 0; ks < 4; ++ks) decode_c12(d, ks, A[ks]);
#pragma unroll
		for (int h = 0; h < 2; ++h) {
#pragma unroll
			for (int G = 0; G < NG; ++G) {
				uint32_t b0, b1, b2, b3;
				ldsm4(xb + loff + G * 8 * XS + (ub + u) * 128 + h * 64, b0, b1, b2, b3);
				mma16816(ma[G][(2 * h) % XMACC], A[2 * h], b0, b1);
				mma16816(ma[G][(2 * h + 1) % XMACC], A[2 * h + 1], b2, b3);
			}
		}
	}
}

template <int NG>
DEV void c12_exc(float (&acc)[4 * NG], const uint8_t* erb, const uint8_t* xrow, int lane, int ecap = EXC_CAP) {
	const int4* er = reinterpret_cast<const int4*>(erb);
	const int g = lane >> 2, tp = (lane & 3) * 2;
	const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(xrow);
	const int ex = lane < ecap ? er[lane].x : -1;
	const unsigned neg = __ballot_sync(0xffffffffu, ex < 0);
	const unsigned vm = (1u << (__ffs(neg) - 1)) - 1u;
	const unsigned m1 = __ballot_sync(0xffffffffu, ex & 1), m2 = __ballot_sync(0xffffffffu, ex & 2),
	m4 = __ballot_sync(0xffffffffu, ex & 4);
	unsigned mine = vm & ((g & 1) ? m1 : ~m1) & ((g & 2) ? m2 : ~m2) & ((g & 4) ? m4 : ~m4);
	const int cnt = __reduce_max_sync(0xffffffffu, __popc(mine));
#pragma unroll 1
	for (int it = 0; it < cnt; ++it) {
		if (mine) {
			const int i = __ffs(mine) - 1;
			mine &= mine - 1;
			const int4 e = er[i];
			const float v1 = __int_as_float(e.z), v2 = __int_as_float(e.w);
			const bool hi = (e.x >> 3) & 1;
			const int col = e.y;
#pragma unroll
			for (int G = 0; G < NG; ++G) {
#pragma unroll
				for (int a = 0; a < 2; ++a) {
					const float xv = __bfloat162float(xr[(G * 8 + tp + a) * (XS / 2) + col]);
					float cv = hi ? acc[4 * G + 2 + a] : acc[4 * G + a];
					cv = fmaf(xv, v1, cv);
					cv = fmaf(xv, v2, cv);
					if (hi) acc[4 * G + 2 + a] = cv; else acc[4 * G + a] = cv;
				}
			}
		}
	}
}

DEV void producer16(const Params& p, int* cnt, uint8_t* ring, uint64_t* full, uint64_t* empty, int4* info, int* nod,
	int split, int* ot_s, uint64_t* obar) {
	const uint64_t pol = policy_evict_first();
	int seq = 0, tseq = 0;
	auto issue = [&](int kind, int idx) {
#pragma unroll 1
		for (int j = 0; j < XSUB; ++j) {
			const int slot = seq % XNS;
			if (seq >= XNS) mbar_wait(&empty[slot], ((seq / XNS) - 1) & 1);
			info[slot] = make_int4(kind, idx, j, seq);
			if (kind == KIND_END) {
				mbar_arrive(&full[slot]);
			} else {
				const uint8_t* base = kind == KIND_R ? reinterpret_cast<const uint8_t*>(p.wr) + ((size_t)split * XNR_PER + idx) * C12R_TILE
					: kind == KIND_O ? p.wo + (size_t)(split * NO_PER + idx) * C12_TILE
					: p.wp + ((size_t)split * NP_PER + idx) * C12_TILE;
				const uint8_t* src = base + (size_t)j * XU * UB;
				const uint32_t bytes = XU * UB + (j == XSUB - 1 ? (kind == KIND_R ? 32 * 16 : EXC_CAP * 16) : 0);
				mbar_expect_tx(&full[slot], bytes);
				bulk_g2s(ring + (size_t)slot * XSB, src, bytes, &full[slot], pol);
			}
			++seq;
		}
		++tseq;
	};
	int* qo = &cnt[(C_QO + split) * CL];
	int* qr = &cnt[(C_QR + split) * CL];
	int* qp = &cnt[(C_QP + split) * CL];
	const int ob = atomicAdd(qo, XOB0);
	int rq[2];
	rq[0] = atomicAdd(qr, RB);
	rq[1] = atomicAdd(qr, RB);
	int q[XKA];
#pragma unroll
	for (int i = 0; i < XKA; ++i) q[i] = atomicAdd(qp, XPB);
#pragma unroll 1
	for (int i = 0; i < XOB0; ++i) if (ob + i < NO_PER) issue(KIND_O, ob + i);
	int o1 = NO_PER;
	if (ob + XOB0 <= NO_PER) {
		for (;;) {
			if (tseq >= XOCAP) break;
			o1 = atomicAdd(qo, 1);
			if (o1 >= NO_PER) break;
			issue(KIND_O, o1);
		}
	}
	int all = o1;
	*ot_s = tseq;
	mbar_arrive(obar);
	for (bool more = true; more;) {
#pragma unroll
		for (int k = 0; k < 2; ++k) {
			if (more) {
				if (rq[k] < XNR_PER) {
#pragma unroll 1
					for (int i = 0; i < RB; ++i) if (rq[k] + i < XNR_PER) issue(KIND_R, rq[k] + i);
					rq[k] = atomicAdd(qr, RB);
				} else {
					more = false;
				}
			}
		}
	}
	all += rq[0] + rq[1];
	for (bool more = true; more;) {
#pragma unroll
		for (int k = 0; k < XKA; ++k) {
			if (more) {
				if (q[k] < NP_PER) {
#pragma unroll
					for (int i = 0; i < XPB; ++i) if (q[k] + i < NP_PER) issue(KIND_P, q[k] + i);
					q[k] = atomicAdd(qp, XPB);
				} else {
					more = false;
				}
			}
		}
	}
	all += ob;
#pragma unroll
	for (int i = 0; i < XKA; ++i) all += q[i];
	if (all == 0x7fffffff) nod[15] = all;
#pragma unroll 1
	for (int w = 0; w < XNW; ++w) issue(KIND_END, 0);
}

DEV void topk16(const Params& p, int* cnt, int t, int lane, int* rt_s, int par) {
	constexpr int T = XT;
	float bsv[8];
#pragma unroll
	for (int j = 0; j < 8; ++j) bsv[j] = __ldg(p.rbias + lane + 32 * j);
	int ls = 0;
#pragma unroll 1
	for (int pass = 0; pass < 2; ++pass) {
		const bool real = pass != 0;
		if (real) {
			asm volatile("griddepcontrol.wait;" ::: "memory");
			if (t == 0) {
				int* oc = p.cnt + (par ^ 1) * (XC_N * CL);
				for (int i = lane; i < XC_N; i += 32) oc[i * CL] = 0;
				p.stats[(par ^ 1) * 64 + lane] = 0.f;
				p.stats[(par ^ 1) * 64 + 32 + lane] = 0.f;
				{
					unsigned long long* rz = reinterpret_cast<unsigned long long*>(p.cnt + (XRCW + 4 * (par ^ 1)) * CL);
					rz[lane] = 0ull;
					rz[32 + lane] = 0ull;
				}
				__threadfence();
				__syncwarp();
				if (lane == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
			}
			ls = *p.local_start;
			__syncwarp();
			if (lane == 0) STAMP(16);
		}
		unsigned kk[8];
		int id[8];
		float sv[8];
		unsigned long long* rw = reinterpret_cast<unsigned long long*>(p.rt_acc) + t * NE + lane;
		unsigned long long wv[8];
#pragma unroll
		for (int j = 0; j < 8; ++j) wv[j] = ld_rlx_u64(rw + 32 * j);
		if (real) {
			for (;;) {
				bool miss = false;
#pragma unroll
				for (int j = 0; j < 8; ++j) {
					if ((wv[j] >> 60) != (unsigned long long)NSPL) { miss = true; wv[j] = ld_rlx_u64(rw + 32 * j); }
				}
				if (!miss) break;
				__nanosleep(20);
			}
		}
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			const long long sq = (long long)(wv[j] & ((1ull << 60) - 1ull)) - ((long long)NSPL << 56);
			sv[j] = (float)((double)sq * (1.0 / 4294967296.0));
			if (real) rw[32 * j] = 0ull;
		}
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			const float s = sigmoidf_(sv[j] * p.rmult);
			sv[j] = s;
			const unsigned ub = __float_as_uint(s + bsv[j]);
			kk[j] = ub ^ ((ub >> 31) ? 0xFFFFFFFFu : 0x80000000u);
			id[j] = lane + 32 * j;
		}
		CAS(0, 1); CAS(2, 3); CAS(4, 5); CAS(6, 7);
		CAS(0, 2); CAS(1, 3); CAS(4, 6); CAS(5, 7);
		CAS(1, 2); CAS(5, 6); CAS(0, 4); CAS(3, 7);
		CAS(1, 5); CAS(2, 6);
		CAS(1, 4); CAS(3, 6);
		CAS(2, 4); CAS(3, 5);
		CAS(3, 4);
		int sel_id = 0;
		float sel_s = 0.f, total = 0.f;
#pragma unroll 1
		for (int k = 0; k < 8; ++k) {
			const unsigned mk = __reduce_max_sync(0xffffffffu, kk[0]);
			const int bi = (int)__reduce_min_sync(0xffffffffu, kk[0] == mk ? (unsigned)id[0] : 0xFFFFFFFFu);
			const bool mine = id[0] == bi;
			const float s = __shfl_sync(0xffffffffu, mine ? sv[0] : 0.f, bi & 31);
			total += s;
			if (lane == k) { sel_id = bi; sel_s = s; }
			if (mine) {
#pragma unroll
				for (int j = 0; j < 7; ++j) { kk[j] = kk[j + 1]; id[j] = id[j + 1]; sv[j] = sv[j + 1]; }
				kk[7] = 0u; id[7] = 0x7fffffff; sv[7] = 0.f;
			}
		}
		const float wsel = sel_s / (total + 1e-15f);
		if (real && lane < 8) {
			p.topk_ids[t * 8 + lane] = sel_id;
			p.topk_w[t * 8 + lane] = wsel;
		}
		int old = T - 1;
		if (real) {
			__threadfence();
			__syncwarp();
			if (lane == 0) old = atomicAdd(&cnt[C_KCNT * CL], 1);
			old = __shfl_sync(0xffffffffu, old, 0);
		}
		if (old == T - 1) {
			if (real) __threadfence();
			if (real) {
				__syncwarp();
				if (lane == 0 && p.ids_flag) { st_release(p.ids_flag, 1); STAMP(27); }
			}
			int e[4];
#pragma unroll
			for (int i = 0; i < 4; ++i) {
				const int v = (__ldcg(p.topk_ids + lane + 32 * i) - ls) & 255;
				e[i] = v < 32 ? v : -1;
			}
			rt_s[lane] = 0;
			__syncwarp();
			int base[4];
#pragma unroll
			for (int i = 0; i < 4; ++i) {
				base[i] = e[i] >= 0 ? rt_s[e[i]] : 0;
				__syncwarp();
				if (e[i] >= 0) atomicAdd(&rt_s[e[i]], 1);
				__syncwarp();
			}
			const int c = rt_s[lane];
			const int v8 = (c + 7) & ~7;
			int a = v8;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) {
				const int u = __shfl_up_sync(0xffffffffu, a, d);
				if (lane >= d) a += u;
			}
			const int offe = a - v8;
			const unsigned lt = (1u << lane) - 1u;
			int pos[4];
#pragma unroll
			for (int i = 0; i < 4; ++i) {
				const int r = __popc(__match_any_sync(0xffffffffu, e[i]) & lt) + base[i];
				const int off = __shfl_sync(0xffffffffu, offe, e[i] < 0 ? 0 : e[i]);
				pos[i] = e[i] >= 0 ? off + r : -1;
			}
			if (real) {
#pragma unroll
				for (int i = 0; i < 4; ++i) p.pos_of_pair[lane + 32 * i] = pos[i];
				__threadfence();
				__syncwarp();
				if (lane == 0) {
					st_release(&cnt[C_TOPK * CL], 1);
				}
			}
		}
		__syncwarp();
	}
	asm volatile("bar.arrive 2, %0;" :: "n"(XNCT + 32) : "memory");
}

// k1_kernel layout for T = 16.
__global__ void __launch_bounds__(XNTHR, 1) k16_kernel(const Params p) {
	extern __shared__ __align__(1024) uint8_t smem[];
	uint8_t* ring = smem;
	uint8_t* hb = smem + XOFF_HB;
	uint8_t* xo = hb;
	float* coef = reinterpret_cast<float*>(smem + XOFF_COEF);
	uint64_t* full = reinterpret_cast<uint64_t*>(smem + XOFF_BAR);
	uint64_t* empty = full + XNS;
	uint64_t* obar = full + 2 * XNS;
	uint64_t* hbar = obar + 1;
	uint64_t* xrdy = obar + 2;
	uint64_t* hx = obar + 3;
	uint64_t* ubar = obar + 4;
	uint64_t* sbar = obar + 5;
	uint64_t* xabar = obar + 6;
	int4* info = reinterpret_cast<int4*>(smem + XOFF_INFO);
	float* red_s = reinterpret_cast<float*>(smem + XOFF_RED);
	int* nod_s = reinterpret_cast<int*>(smem + XOFF_NOD);
	int* pct_s = nod_s + 16;
	float2* rr_s = reinterpret_cast<float2*>(smem + XOFF_RR);
	float* pn_s = reinterpret_cast<float*>(smem + XOFF_PN);
	int* rt_s = reinterpret_cast<int*>(smem + XOFF_RT);
	int* ot_s = reinterpret_cast<int*>(smem + XOFF_OT);
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int split = (int)((blockIdx.x / CLN) % NSPL);
	const int crank = (int)(blockIdx.x % CLN);
	const int tok0 = crank * 8;
	if (tid == 0) {
		const unsigned old = atomicInc(reinterpret_cast<unsigned*>(p.cnt + XC_ARR * CL), 2u * gridDim.x - 1u);
		ot_s[1] = old >= gridDim.x ? 1 : 0;
		for (int s = 0; s < XNS; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 1); info[s] = make_int4(-1, -1, -1, -1); }
		mbar_init(obar, 1);
		mbar_init(hbar, 1);
		mbar_init(xrdy, CLN - 1);
		mbar_init(hx, 1);
		mbar_init(ubar, XUT);
		mbar_init(sbar, XNW);
		mbar_init(xabar, XBT ? 1 : XTSL);
		ot_s[2] = (int)(atomicAdd(reinterpret_cast<unsigned*>(p.cnt + XEPI * CL), 1u) / gridDim.x + 1u);
		ot_s[3] = 0;
		mbar_expect_tx(hbar, (XH16 ? 16u : 8u) * (KSL * 2));
		mbar_expect_tx(hx, 8u * XS);
		nod_s[13] = 0;
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		if (blockIdx.x != 0 || !LATE0) trigger_after(old);
	}
	__syncthreads();
	ccl_arrive_relaxed();
	const int par = ot_s[1];
	int* cnt = p.cnt + par * (XC_N * CL);
	float* stats = p.stats + par * 64;
	if (warp == XPW) {
		if (lane == 0) {
			producer16(p, cnt, ring, full, empty, info, nod_s, split, ot_s, obar);
		}
		return;
	}
	if (warp == XKW) {
		ccl_wait();
		asm volatile("bar.sync 3, %0;" :: "n"(XNCT + 32) : "memory");
		if (lane == 0) mbar_arrive_peer(xrdy, (uint32_t)(crank ^ 1));
		__syncwarp();
		if ((int)blockIdx.x < XT) topk16(p, cnt, blockIdx.x, lane, rt_s, par);
		return;
	}
	const int c0 = split * KSL;
	{
		constexpr int NJ = (3 * KSL / 4 + XNCT - 1) / XNCT;
		float4 cv[NJ];
#pragma unroll
		for (int j = 0; j < NJ; ++j) {
			const int i = tid + j * XNCT;
			if (i < 3 * KSL / 4) {
				const int which = i / (KSL / 4), c = (i % (KSL / 4)) * 4;
				const float* src = which == 0 ? p.alpha1 : which == 1 ? p.beta1 : p.gffn;
				cv[j] = __ldg(reinterpret_cast<const float4*>(src + c0 + c));
			}
		}
#pragma unroll
		for (int j = 0; j < NJ; ++j) {
			const int i = tid + j * XNCT;
			if (i < 3 * KSL / 4) *reinterpret_cast<float4*>(coef + i * 4) = cv[j];
		}
		if (tid == 0) {
			const uint32_t sb = (uint32_t)XT * HID * 4;
			const uint32_t per = ((sb + gridDim.x - 1) / gridDim.x + 15u) & ~15u;
			const uint32_t b0 = blockIdx.x * per;
			if (b0 < sb) prefetch_l2(reinterpret_cast<const uint8_t*>(p.stream) + b0, min(per, sb - b0));
		}
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	{
		const int n4 = p.zero_n >> 2;
		for (int i = blockIdx.x * XNCT + tid; i < n4; i += gridDim.x * XNCT)
			reinterpret_cast<float4*>(p.zero_ptr)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
		constexpr int NV = (XT * 128 + XNCT - 1) / XNCT;
		uint4 v[NV];
#pragma unroll
		for (int j = 0; j < NV; ++j) {
			const int idx = tid + j * XNCT;
			if (idx < XT * 128) v[j] = __ldcg(reinterpret_cast<const uint4*>(p.attn) + idx);
		}
#pragma unroll
		for (int j = 0; j < NV; ++j) {
			const int idx = tid + j * XNCT;
			if (idx < XT * 128) *reinterpret_cast<uint4*>(xo + (idx >> 7) * XS + (idx & 127) * 16) = v[j];
		}
	}
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	asm volatile("bar.arrive 3, %0;" :: "n"(XNCT + 32) : "memory");
	xbar();
	if (tid == 0) STAMP(1);
	const int g = lane >> 2, tp = (lane & 3) * 2;
	const uint32_t loff = (uint32_t)((lane & 7) * XS + (lane >> 3) * 16);
	const uint32_t xo_b = smem_u32(xo), hb_b = smem_u32(hb);
	float st[4][4];
#pragma unroll
	for (int a = 0; a < 4; ++a) st[a][0] = st[a][1] = st[a][2] = st[a][3] = 0.f;
	int nodone = 0, pcount = 0;
	const int w = warp;
	int o_total = -1;
	static_assert(XSUB == 2 && XNW % 2 == 0 && XNW <= 8, "k16 XOH: half tiles need XSUB 2 and warp pairs");
	int s_beg = w;
	{
		mbar_wait(obar, 0);
		o_total = *ot_s;
#pragma unroll 1
		for (int k = w; k < XSUB * o_total; k += XNW) {
			const int tile = k >> 1, j = k & 1;
			const int qj = tile * XSUB + j, slj = qj % XNS;
			const int qh = tile * XSUB, slh = qh % XNS;
			xring_wait(info, full, qj);
			const int4 ti = info[slj];
			const int row0 = (split * NO_PER + ti.y) * 16 + g, row1 = row0 + 8;
			float sv0[4], sv1[4];
			if (j) {
#pragma unroll
				for (int a = 0; a < 4; ++a) {
					const int t = (a >> 1) * 8 + tp + (a & 1);
					sv0[a] = __ldg(p.stream + (size_t)t * HID + row0);
					sv1[a] = __ldg(p.stream + (size_t)t * HID + row1);
				}
			}
			float ma[2][XMACC][4];
#pragma unroll
			for (int G = 0; G < 2; ++G)
#pragma unroll
				for (int m = 0; m < XMACC; ++m) ma[G][m][0] = ma[G][m][1] = ma[G][m][2] = ma[G][m][3] = 0.f;
			c12_piece<2>(ma, ring + (size_t)slj * XSB, xo_b, loff, lane, j * XU);
			float acc[8];
#pragma unroll
			for (int G = 0; G < 2; ++G)
#pragma unroll
				for (int i = 0; i < 4; ++i) {
					float v = 0.f;
#pragma unroll
					for (int m = 0; m < XMACC; ++m) v += ma[G][m][i];
					acc[4 * G + i] = v;
				}
			if (!j) {
				__syncwarp();
				float4* pd = reinterpret_cast<float4*>(ring + (size_t)slj * XSB) + lane * 2;
				pd[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
				pd[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
				asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
				asm volatile("bar.arrive %0, 64;" :: "r"(4 + (tile & 3)) : "memory");
				continue;
			}
			c12_exc<2>(acc, ring + (size_t)slj * XSB + XU * UB, xo, lane);
			asm volatile("bar.sync %0, 64;" :: "r"(4 + (tile & 3)) : "memory");
			{
				const float4* ps = reinterpret_cast<const float4*>(ring + (size_t)slh * XSB) + lane * 2;
				const float4 u0 = ps[0], u1 = ps[1];
				acc[0] += u0.x; acc[1] += u0.y; acc[2] += u0.z; acc[3] += u0.w;
				acc[4] += u1.x; acc[5] += u1.y; acc[6] += u1.z; acc[7] += u1.w;
			}
			xring_release(empty, qh, lane);
			xring_release(empty, qj, lane);
			const int lr0 = row0 - c0, lr1 = lr0 + 8;
			const float al0 = coef[lr0], al1 = coef[lr1];
			const float be0 = coef[KSL + lr0], be1 = coef[KSL + lr1];
#pragma unroll
			for (int a = 0; a < 4; ++a) {
				const int G = a >> 1, aa = a & 1;
				const int t = G * 8 + tp + aa;
				const __nv_bfloat16 ab0 = __float2bfloat16_rn(acc[4 * G + aa] * p.oscale);
				const __nv_bfloat16 ab1 = __float2bfloat16_rn(acc[4 * G + 2 + aa] * p.oscale);
				const float a0 = __bfloat162float(ab0), a1 = __bfloat162float(ab1);
				const float as0 = al0 * sv0[a], as1 = al1 * sv1[a], ba0 = be0 * a0, ba1 = be1 * a1;
				st[a][0] += a0 * a0 + a1 * a1;
				st[a][1] += as0 * as0 + as1 * as1;
				st[a][2] += as0 * ba0 + as1 * ba1;
				st[a][3] += ba0 * ba0 + ba1 * ba1;
				{
					unsigned long long* xt =
						reinterpret_cast<unsigned long long*>(reinterpret_cast<__nv_bfloat16*>(p.a_buf) + (size_t)XT * HID);
					const __nv_bfloat16 v0 = ab0, v1 = ab1;
					const unsigned pk = (unsigned)__bfloat16_as_ushort(v0) | ((unsigned)__bfloat16_as_ushort(v1) << 16);
					st_rlx64(xt + ((size_t)t * NO + (row0 >> 4)) * 8 + g, (unsigned long long)(unsigned)ot_s[2] | ((unsigned long long)pk << 32));
				}
			}
			++nodone;
		}
		while (s_beg < o_total) s_beg += XNW;
	}
	{
		constexpr int HG = (8 + XNW - 1) / XNW;
		constexpr int HT = XH16 ? 16 : 8;
		const int ht0 = XH16 ? 0 : tok0;
		float4 sreg[HG][HT];
#pragma unroll
		for (int a = 0; a < 4; ++a)
#pragma unroll
			for (int qq = 0; qq < 4; ++qq) {
				float v = st[a][qq];
				v += __shfl_xor_sync(0xffffffffu, v, 4);
				v += __shfl_xor_sync(0xffffffffu, v, 8);
				v += __shfl_xor_sync(0xffffffffu, v, 16);
				st[a][qq] = v;
			}
		if (lane < 4) {
#pragma unroll
			for (int a = 0; a < 4; ++a) {
				const int t = (a >> 1) * 8 + lane * 2 + (a & 1);
#pragma unroll
				for (int qq = 0; qq < 4; ++qq) red_s[w * 64 + t * 4 + qq] = st[a][qq];
			}
		}
		if (lane == 0) { nod_s[w] = nodone; STAMP_MAX(26); }
		xbar();
		if (tid == 0) STAMP(2);
		if (w == 0) {
			int ncta_o = 0;
#pragma unroll
			for (int ww = 0; ww < XNW; ++ww) ncta_o += nod_s[ww];
			if (ncta_o > 0) {
				float s0 = 0.f, s1v = 0.f;
#pragma unroll
				for (int ww = 0; ww < XNW; ++ww) { s0 += red_s[ww * 64 + lane]; s1v += red_s[ww * 64 + 32 + lane]; }
				unsigned long long* rw = reinterpret_cast<unsigned long long*>(p.cnt + (XRCW + 4 * par) * CL);
				red_rcw(rw + lane, s0, ncta_o);
				red_rcw(rw + 32 + lane, s1v, ncta_o);
			}
		}
#pragma unroll
		for (int gi = 0; gi < HG; ++gi) {
			const int gg = w + gi * XNW;
			if (gg < 8) {
				const int cg = gg * 32 + lane;
#pragma unroll
				for (int t = 0; t < HT; ++t)
					sreg[gi][t] = __ldg(reinterpret_cast<const float4*>(p.stream + (size_t)(ht0 + t) * HID + c0 + cg * 4));
			}
		}
		float rq0 = 0.f, rq1 = 0.f;
#pragma unroll
		for (int gi = 0; gi < HG; ++gi) {
			const int gg = w + gi * XNW;
			if (gg < 8) tag_slice(p, split, (unsigned)ot_s[2], hb, gg, lane);
		}
		__syncwarp();
		if (lane == 0) { STAMP_MIN(13); STAMP_MAX(18); }
		if (!XTW && w == 0)
		{
			const unsigned long long* rw = reinterpret_cast<const unsigned long long*>(p.cnt + (XRCW + 4 * par) * CL);
			unsigned long long w0, w1;
			for (;;) {
				w0 = ld_rlx64(rw + lane);
				w1 = ld_rlx64(rw + 32 + lane);
				if (__all_sync(0xffffffffu, (w0 >> 54) == (unsigned long long)NO && (w1 >> 54) == (unsigned long long)NO)) break;
				__nanosleep(32);
			}
			const float v0 = rcw_val(w0), v1 = rcw_val(w1);
			const int tq = lane & 15, src = (tq & 7) * 4;
			float sx[4];
#pragma unroll
			for (int qq = 0; qq < 4; ++qq) {
				const float a0 = __shfl_sync(0xffffffffu, v0, src + qq), a1 = __shfl_sync(0xffffffffu, v1, src + qq);
				sx[qq] = tq < 8 ? a0 : a1;
			}
			rq0 = rsqrtf(sx[0] * (1.f / 8192.f) + 1e-8f);
			rq1 = rsqrtf((sx[1] + 2.f * rq0 * sx[2] + rq0 * rq0 * sx[3]) * (1.f / 8192.f) + 1e-5f);
			if (lane == 0) STAMP_MAX(30);
			if (lane < XT) rr_s[lane] = make_float2(rq0, rq1);
			__syncwarp();
			if (lane == 0) mbar_arrive(xabar);
		}
		mbar_wait(xabar, 0);
		{
			const float2 rv = rr_s[lane & 15];
			rq0 = rv.x;
			rq1 = rv.y;
		}
		{
			const bool ws1 = (int)blockIdx.x < CLN * NSPL;
			const int ord = (int)(blockIdx.x / (CLN * NSPL)) * CLN + crank;
#pragma unroll
			for (int gi = 0; gi < HG; ++gi) {
				const int gg = w + gi * XNW;
				if (gg < 8) {
					const int cg = gg * 32 + lane;
					const float4 al = *reinterpret_cast<const float4*>(coef + cg * 4);
					const float4 be = *reinterpret_cast<const float4*>(coef + KSL + cg * 4);
					const float4 ga = *reinterpret_cast<const float4*>(coef + 2 * KSL + cg * 4);
#pragma unroll
					for (int t = 0; t < HT; ++t) {
						const int tt = ht0 + t;
						const float2 rv = make_float2(__shfl_sync(0xffffffffu, rq0, tt), __shfl_sync(0xffffffffu, rq1, tt));
						const float4 sj = sreg[gi][t];
						const uint2 aj = *reinterpret_cast<const uint2*>(hb + tt * XS + cg * 8);
						const float2 aL = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aj.x));
						const float2 aH = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aj.y));
						float4 n;
						n.x = al.x * sj.x + be.x * aL.x * rv.x;
						n.y = al.y * sj.y + be.y * aL.y * rv.x;
						n.z = al.z * sj.z + be.z * aH.x * rv.x;
						n.w = al.w * sj.w + be.w * aH.y * rv.x;
						const float4 hf = make_float4(n.x * rv.y * ga.x, n.y * rv.y * ga.y, n.z * rv.y * ga.z, n.w * rv.y * ga.w);
						__nv_bfloat162 o0 = __floats2bfloat162_rn(hf.x, hf.y);
						__nv_bfloat162 o1 = __floats2bfloat162_rn(hf.z, hf.w);
						uint2 o;
						o.x = *reinterpret_cast<uint32_t*>(&o0);
						o.y = *reinterpret_cast<uint32_t*>(&o1);
						*reinterpret_cast<uint2*>(hb + tt * XS + cg * 8) = o;
						if (XH16 ? ord == tt : ws1) *reinterpret_cast<float4*>(p.s1_out + (size_t)tt * HID + c0 + cg * 4) = n;
					}
				}
			}
			if (lane == 0) STAMP_MAX(14);
		}
		xbar();
		if (tid == 0) { *reinterpret_cast<volatile int*>(nod_s + 13) = 1; STAMP(4); }
	}
	for (int s = s_beg;; s += XNW) {
		const int q0 = s * XSUB;
		const int sl0 = q0 % XNS;
		xring_wait(info, full, q0);
		const int4 ti = info[sl0];
		if (ti.x == KIND_END) {
			xring_release(empty, q0, lane);
#pragma unroll 1
			for (int j = 1; j < XSUB; ++j) {
				xring_wait(info, full, q0 + j);
				xring_release(empty, q0 + j, lane);
			}
			if (lane == 0) STAMP_MAX(9);
			break;
		}
		{
			if (lane == 0) STAMP_MIN(7);
			const int row0 = ti.y * 16 + g, row1 = row0 + 8;
			const uint32_t xb = hb_b;
			float ma[2][XMACC][4];
#pragma unroll
			for (int G = 0; G < 2; ++G)
#pragma unroll
				for (int m = 0; m < XMACC; ++m) ma[G][m][0] = ma[G][m][1] = ma[G][m][2] = ma[G][m][3] = 0.f;
#pragma unroll 1
			for (int j = 0; j < XSUB; ++j) {
				const int qj = q0 + j, slj = qj % XNS;
				if (j > 0) xring_wait(info, full, qj);
				c12_piece<2>(ma, ring + (size_t)slj * XSB, xb, loff, lane, j * XU);
				if (j + 1 < XSUB) xring_release(empty, qj, lane);
			}
			const int ql = q0 + XSUB - 1, sll = ql % XNS;
			float acc[8];
#pragma unroll
			for (int G = 0; G < 2; ++G)
#pragma unroll
				for (int i = 0; i < 4; ++i) {
					float v = 0.f;
#pragma unroll
					for (int m = 0; m < XMACC; ++m) v += ma[G][m][i];
					acc[4 * G + i] = v;
				}
			c12_exc<2>(acc, ring + (size_t)sll * XSB + XU * UB, hb, lane, ti.x == KIND_R ? 32 : EXC_CAP);
			xring_release(empty, ql, lane);
			if (ti.x == KIND_R) {
				const int r8 = ti.y * 8 + g;
#pragma unroll
				for (int G = 0; G < 2; ++G)
#pragma unroll
					for (int a = 0; a < 2; ++a) {
						const int t = G * 8 + tp + a;
						const float v8 = acc[4 * G + a] + acc[4 * G + 2 + a] * (1.f / 1024.f);
						red_u64(reinterpret_cast<unsigned long long*>(p.rt_acc) + t * NE + r8, cw_enc(v8));
					}
			} else {
#pragma unroll
				for (int G = 0; G < 2; ++G)
#pragma unroll
					for (int a = 0; a < 2; ++a) {
						const int t = G * 8 + tp + a;
						float* pr = p.p_acc + (size_t)t * DE;
						red_add(pr + row0, acc[4 * G + a] * p.pscale);
						red_add(pr + row1, acc[4 * G + 2 + a] * p.pscale);
					}
				++pcount;
				if (lane == 0) STAMP_MAX(8);
			}
		}
	}
	if (lane == 0) pct_s[w] = pcount;
	__threadfence();
	xbar();
	if (tid == 0) {
		int tot = 0;
#pragma unroll
		for (int ww = 0; ww < XNW; ++ww) tot += pct_s[ww];
		if (tot) atomicAdd(&cnt[(C_PDONE + split) * CL], tot);
	}
	if ((int)blockIdx.x < XT) {
		constexpr int TI = (DE / 4 + XNCT - 1) / XNCT;
		float4 gv[TI];
#pragma unroll
		for (int i = 0; i < TI; ++i) {
			const int c = (i * XNCT + tid) * 4;
			if (c < DE) gv[i] = __ldg(reinterpret_cast<const float4*>(p.gpre + c));
		}
		if (tid < NSPL) {
			while (ld_acquire(&cnt[(C_PDONE + tid) * CL]) < NP_PER) { __nanosleep(20); }
		}
		xbar();
		if (tid == 0) STAMP(19);
		const int t = blockIdx.x;
		float* row = p.p_acc + (size_t)t * DE;
		float4 v[TI];
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < TI; ++i) {
			const int c = (i * XNCT + tid) * 4;
			v[i] = c < DE ? __ldcg(reinterpret_cast<const float4*>(row + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
			ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
		}
		ss = warp_sum(ss);
		if (lane == 0) pn_s[w] = ss;
		xbar();
		float tot = 0.f;
#pragma unroll
		for (int ww = 0; ww < XNW; ++ww) tot += pn_s[ww];
		const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
#pragma unroll
		for (int i = 0; i < TI; ++i) {
			const int c = (i * XNCT + tid) * 4;
			if (c < DE) {
				const float4 ga = gv[i];
				__nv_bfloat162 o0 = __floats2bfloat162_rn(v[i].x * r * ga.x, v[i].y * r * ga.y);
				__nv_bfloat162 o1 = __floats2bfloat162_rn(v[i].z * r * ga.z, v[i].w * r * ga.w);
				uint2 o;
				o.x = *reinterpret_cast<uint32_t*>(&o0);
				o.y = *reinterpret_cast<uint32_t*>(&o1);
				*reinterpret_cast<uint2*>(p.x_moe + (size_t)t * DE + c) = o;
				*reinterpret_cast<float4*>(row + c) = make_float4(0.f, 0.f, 0.f, 0.f);
			}
		}
		if (tid == 0) STAMP(10);
		asm volatile("bar.sync 2, %0;" :: "n"(XNCT + 32) : "memory");
	}
	if (tid == 0) STAMP(11);
}

}
static int g_sms = 0;

void k1_run(torch::Tensor attn, torch::Tensor wo, double oscale, torch::Tensor stream, torch::Tensor alpha1,
	torch::Tensor beta1, torch::Tensor gffn, torch::Tensor a_buf, torch::Tensor s1_out, torch::Tensor stats,
	torch::Tensor wr, torch::Tensor rbias, double rmult, torch::Tensor rt_acc,
	torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor pos_of_pair, torch::Tensor local_start,
	torch::Tensor wp, double pscale, torch::Tensor p_acc, torch::Tensor gpre, torch::Tensor x_moe,
	torch::Tensor zero_buf, int64_t zero_n, torch::Tensor cnt, int64_t T, int64_t pdl, int64_t grid,
	torch::Tensor dbg, torch::Tensor ids_flag) {
	using namespace k1;
	if (g_sms == 0) {
		int dev; cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, dev);
		TORCH_CHECK(cudaFuncSetAttribute(k1_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess &&
			cudaFuncSetAttribute(k1_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess &&
			cudaFuncSetAttribute(k1_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess &&
			cudaFuncSetAttribute(k16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, XSMEM) == cudaSuccess,
			"k1: cannot set the dynamic shared memory size");
	}
	const int G = grid > 0 ? (int)grid : g_sms;
	TORCH_CHECK(G <= MAXCTA && G <= g_sms && G >= NSPL && T >= 1 && (T <= 8 || T == 16));
	TORCH_CHECK(T != 16 || (stats.numel() >= 128 && rt_acc.numel() >= XHR * NE && p_acc.numel() >= XHR * DE &&
		a_buf.numel() * 4 >= ((XTAG || XBT) ? 48 : XHR) * HID * 2 && pos_of_pair.numel() >= 128 && G >= XT * NSPL),
		"k16: buffers too small or grid too small");
	TORCH_CHECK(!PNM || (p_acc.numel() >= 10 * DE && ids_flag.numel() >= 16), "k1 pnm: p_acc 10 rows, ids_flag 16");
	TORCH_CHECK(cnt.numel() >= (C_ARR + 1) * CL && stats.numel() >= 64, "k1 counter / stats buffers too small");
	TORCH_CHECK((!K1TG1 && !K1TG8) || cnt.numel() >= 80 * CL, "k1 fw: cnt slots 77 / 78");
	TORCH_CHECK(!K1TG8 || a_buf.numel() >= 141312, "k1 fw: a_buf too small for TG8");
	TORCH_CHECK(!K1RCW || rt_acc.numel() >= 8 * NE * 2, "k1 fw: rt_acc too small for RCW");
	{
		static std::unordered_map<const void*, int> grid_of;
		auto it = grid_of.find(cnt.data_ptr());
		if (it == grid_of.end()) grid_of[cnt.data_ptr()] = G;
		else TORCH_CHECK(it->second == G, "k1: one cnt buffer must keep one grid size (arrival tickets wrap at 2 * grid)");
	}
	Params p;
	p.attn = reinterpret_cast<const __nv_bfloat16*>(attn.data_ptr());
	p.wo = wo.data_ptr<uint8_t>(); p.oscale = (float)oscale;
	p.stream = stream.data_ptr<float>(); p.alpha1 = alpha1.data_ptr<float>(); p.beta1 = beta1.data_ptr<float>();
	p.gffn = gffn.data_ptr<float>();
	p.a_buf = a_buf.data_ptr<float>(); p.s1_out = s1_out.data_ptr<float>();
	p.stats = stats.data_ptr<float>();
	p.wr = wr.data_ptr<float>(); p.rbias = rbias.data_ptr<float>(); p.rmult = (float)rmult;
	p.rt_acc = rt_acc.data_ptr<float>(); p.topk_ids = topk_ids.data_ptr<int>(); p.topk_w = topk_w.data_ptr<float>();
	p.pos_of_pair = pos_of_pair.data_ptr<int>(); p.local_start = local_start.data_ptr<int>();
	p.wp = wp.data_ptr<uint8_t>(); p.pscale = (float)pscale;
	p.p_acc = p_acc.data_ptr<float>(); p.gpre = gpre.data_ptr<float>();
	p.x_moe = reinterpret_cast<__nv_bfloat16*>(x_moe.data_ptr());
	p.zero_ptr = zero_buf.data_ptr<float>(); p.zero_n = (int)zero_n;
	p.cnt = cnt.data_ptr<int>();
	p.ids_flag = ids_flag.numel() > 0 ? ids_flag.data_ptr<int>() : nullptr;
	p.dbg = dbg.numel() > 0 ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
	p.T = (int)T;
	p.win = (int)((pdl >> 1) & 1);
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(G);
	cfg.blockDim = dim3(T == 16 ? XNTHR : (T == 8 && K1O8H) ? NTHR + 128 : NTHR);
	cfg.dynamicSmemBytes = T == 16 ? XSMEM : SMEM;
	cfg.stream = at::cuda::getCurrentCUDAStream().stream();
	void (*kf)(const Params) = T == 16 ? k16_kernel : T == 1 ? k1_kernel<1> : T == 8 ? k1_kernel<8> : k1_kernel<0>;
	cudaLaunchAttribute attr[2];
	int na = 0;
	if (pdl & 1) {
		attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		attr[na].val.programmaticStreamSerializationAllowed = 1;
		++na;
	}
	if (T != 1) {
		TORCH_CHECK(G % CLN == 0, "k1: grid must be a multiple of the cluster size");
		attr[na].id = cudaLaunchAttributeClusterDimension;
		attr[na].val.clusterDim.x = CLN; attr[na].val.clusterDim.y = 1; attr[na].val.clusterDim.z = 1;
		++na;
		static int occ_checked_[2] = {0, 0};
		int& occ_checked = occ_checked_[T == 16 ? 1 : 0];
		if (!occ_checked) {
			cudaLaunchConfig_t oc = cfg;
			oc.attrs = &attr[na - 1];
			oc.numAttrs = 1;
			int ncl = -1;
			TORCH_CHECK(cudaOccupancyMaxActiveClusters(&ncl, T == 16 ? k16_kernel : k1_kernel<8>, &oc) == cudaSuccess && ncl * CLN >= G,
				"k1: clusters of ", CLN, " cannot all be resident: ", ncl, " active clusters for grid ", G);
			occ_checked = 1;
		}
	}
	cfg.attrs = attr;
	cfg.numAttrs = na;
	const cudaError_t err = cudaLaunchKernelEx(&cfg, kf, p);
	TORCH_CHECK(err == cudaSuccess, "k1 launch failed: ", cudaGetErrorString(err));
}

int64_t k1_smem() { return k1::SMEM; }
"""

K1_CPP = r"""
void k1_run(torch::Tensor attn, torch::Tensor wo, double oscale, torch::Tensor stream, torch::Tensor alpha1,
	torch::Tensor beta1, torch::Tensor gffn, torch::Tensor a_buf, torch::Tensor s1_out, torch::Tensor stats,
	torch::Tensor wr, torch::Tensor rbias, double rmult, torch::Tensor rt_acc,
	torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor pos_of_pair, torch::Tensor local_start,
	torch::Tensor wp, double pscale, torch::Tensor p_acc, torch::Tensor gpre, torch::Tensor x_moe,
	torch::Tensor zero_buf, int64_t zero_n, torch::Tensor cnt, int64_t T, int64_t pdl, int64_t grid,
	torch::Tensor dbg, torch::Tensor ids_flag);

int64_t k1_smem();
"""

K1_FLAGS = ['-DC12PX=0', '-DC12PIPE=1', '-DC12FEXC=1', '-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '-DCTRLSKIP=0', '-DGATE_RP=1', '-DINFL=5', '-DKA=3', '-DMACC=2', '-DOB0=4', '-DOBF=0', '-DOCAP=5', '-DOGATE=0', '-DOUP=0', '-DPB=1', '-DPFON=0', '-DPFQ=0', '-DPFR=0', '-DRB=2', '-DRUP=0', '-DRUP_T=2', '-DT1FAST=1', '-DTOPK_REPS=1', '-DTRIG=1', '-DINFLB=1', '-DINFLO=2', '-DRING6=1', '-DRING8=1', '-DPNM=1', '-DEFLAG=1', '-DCLN=2', '-DDRAIN=1', '-DDRAINI=0', '-DK1TG1=1', '-DK1TG8=0', '-DK1RCW=1', '-DXSUB=2', '-DXNW=8', '-DXNSL=0', '-DXINFLB=0', '-DXINFLO=0', '-DXOCAP=4', '-DXOH=1', '-DXPGW=0', '-DK1PG8=1']
K1_OBF = 0
K1_EXC_CAP = 16
K1_NCNT = 80
_K1_ON = 1
_K16_ON = 1
_K1_EXT = None

def _k1_ext():
	global _K1_EXT
	if _K1_EXT is None:
		_K1_EXT = load_inline(name="muse_k1_dc_v6_r2_i5_t1_c5_g1_m4_f1_o0_r0_q0_csthps_ib1h_io2_rg6_ef_a16_mc2b_c12p1f_hlb_pn_a12hs_a12u1_a12fw001_a12dr0_k16bt2_mktg1_sw16oh_swpg8_hsob38_room1102_r8a6_pmc02t1_pmt1k4_pmwo12_lcs_krk", cpp_sources=K1_CPP, cuda_sources=K1_CUDA,
			functions=["k1_run", "k1_smem"], extra_cuda_cflags=K1_FLAGS, verbose=False)
	return _K1_EXT

# Cuts C12 units into the K slices k1_kernel reads.
def _k1_tiles(c, n, k, kslice=1024, cap=K1_EXC_CAP):
	units = c["units"]
	nrt = units.shape[0]
	nsp = k // kslice
	tu = kslice // 64
	dev = units.device
	u = units.view(nrt, nsp, tu, 1536).permute(1, 0, 2, 3).reshape(nsp, nrt, tu * 1536)
	recs = torch.full((nsp, nrt, cap, 4), -1, dtype=torch.int32, device=dev)
	ne = int(c["exc_ptr"][-1].item())
	if ne:
		e = c["exc"][:ne]
		rt = (e[:, 0] // 16).long()
		sp = (e[:, 1] // kslice).long()
		tile = sp * nrt + rt
		order = torch.argsort(tile * (1 << 20) + (e[:, 0] % 16).long() * 4096 + (e[:, 1] % kslice).long())
		e, tile = e[order], tile[order]
		counts = torch.bincount(tile, minlength=nsp * nrt)
		if int(counts.max()) > cap:
			return None
		start = torch.cumsum(counts, 0) - counts
		slot = torch.arange(ne, device=dev) - start[tile]
		loc = torch.stack([e[:, 0] % 16, e[:, 1] % kslice, e[:, 2], e[:, 3]], 1).to(torch.int32)
		recs.view(nsp * nrt, cap, 4)[tile, slot] = loc
	blob = torch.cat([u, recs.view(torch.uint8).reshape(nsp, nrt, cap * 16)], 2)
	return blob.contiguous().view(-1)

def _k1_o_bf16(o):
	n, k = o.shape
	t = o.contiguous().view(n // 16, 2, 8, k // 16, 2, 4, 2)
	return t.permute(0, 3, 2, 5, 4, 1, 6).contiguous().view(torch.uint8).view(-1)

def _k1_rc(router):
	hi = router.to(torch.bfloat16)
	lo = (router - hi.float()).to(torch.bfloat16)
	lo8 = (lo.float() * 1024.0).to(torch.bfloat16)
	if not bool(((lo8.float() / 1024.0) == lo.float()).all()):
		return None, 1.0
	ne, k = router.shape
	m = torch.cat([hi.reshape(ne // 8, 8, k), lo8.reshape(ne // 8, 8, k)], 1).reshape(2 * ne, k).contiguous()
	m = torch.where(m == 0, torch.zeros_like(m), m).contiguous()
	c = pack_c12(m)
	if c is None or not _c12_check(m, c):
		return None, 1.0
	b = _k1_tiles(c, 2 * ne, k, cap=32)
	if b is None:
		return None, 1.0
	return b.view(torch.float32).contiguous(), float(c["scale"])

# Packs o, pooler and router weights for the fused kernels; None if a check fails.
def k1_prepare(weights):
	dev = weights["o"].device
	o = weights["o"].to(torch.bfloat16).contiguous()
	pool = weights["pooler"].to(torch.bfloat16).contiguous()
	co = pack_c12(o)
	cp = pack_c12(pool)
	if co is None or cp is None or not _c12_check(o, co) or not _c12_check(pool, cp):
		return None
	wo = _k1_tiles(co, HIDDEN, Q_SIZE)
	wp = _k1_tiles(cp, D_EXPERT, HIDDEN)
	if wo is None or wp is None:
		return None
	oscale = float(co["scale"])
	if K1_OBF:
		wo, oscale = _k1_o_bf16(o), 1.0
	router = weights["router"].float().contiguous()
	wr = router.view(32, 8, 8, 1024).permute(2, 0, 1, 3).contiguous()
	wr1, rs1 = _k1_rc(router)
	if wr1 is None:
		return None
	f32 = dict(device=dev, dtype=torch.float32)
	return {
		"wo": wo, "oscale": oscale, "wp": wp, "pscale": float(cp["scale"]), "wr": wr, "wr1": wr1, "rs1": rs1,
		"a_buf": torch.zeros((18, HIDDEN), **f32), "stats": torch.zeros(64, **f32),
		"rt_acc": torch.zeros((16, N_EXPERTS), **f32), "p_acc": torch.zeros((10, D_EXPERT), **f32),
		"cnt": torch.zeros(K1_NCNT * 32, dtype=torch.int32, device=dev),
		"ids_flag": torch.zeros(32, dtype=torch.int32, device=dev),
		"pn_x": torch.empty((160, D_EXPERT), device=dev, dtype=torch.bfloat16),
		"dbg": torch.empty(0, dtype=torch.int64, device=dev),
		"a16": torch.zeros((24, HIDDEN), **f32), "stats16": torch.zeros(128, **f32),
		"rt16": torch.zeros((32, N_EXPERTS), **f32), "p16": torch.zeros((32, D_EXPERT), **f32),
		"cnt16": torch.zeros(128 * 32, dtype=torch.int32, device=dev),
		"flag16": torch.zeros(32, dtype=torch.int32, device=dev),
	}

# Launches the fused layer head.
def k1_launch(K, attn, stream, alpha1, beta1, gffn, s1_out, rbias, rmult, topk_ids, topk_w, pos_of_pair,
	local_start, gpre, x_moe, zero_buf, zero_n, T, win=0):
	if T == 16:
		_k1_ext().k1_run(attn, K["wo"], K["oscale"], stream, alpha1, beta1, gffn, K["a16"], s1_out, K["stats16"],
			K["wr1"], rbias, rmult * K["rs1"], K["rt16"], topk_ids, topk_w, pos_of_pair, local_start, K["wp"],
			K["pscale"], K["p16"], gpre, x_moe, zero_buf, zero_n, K["cnt16"], T, 1, 0, K["dbg"], K["flag16"])
		return
	_rc = T == 8
	_k1_ext().k1_run(attn, K["wo"], K["oscale"], stream, alpha1, beta1, gffn, K["a_buf"], s1_out, K["stats"],
		K["wr1"] if _rc else K["wr"], rbias, rmult * K["rs1"] if _rc else rmult, K["rt_acc"], topk_ids, topk_w, pos_of_pair, local_start, K["wp"],
		K["pscale"], K["p_acc"], gpre, x_moe, zero_buf, zero_n, K["cnt"], T, 1 | (2 if win else 0), 0, K["dbg"], K["ids_flag"])

# More fragments of T256_CUDA.
_CSu35 = r"""
	extern __shared__ __align__(128) float bsm[];
	__shared__ __align__(8) uint64_t bar[1];
	__shared__ float4 part[16];
	__shared__ float4 bc;
	pdl_trigger();
	const int t = blockIdx.x;
	if (threadIdx.x == 0) {
		bnd_mbar_init(&bar[0], 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	pdl_wait();
	if (threadIdx.x == 0) {
		bnd_mbar_expect(&bar[0], 32768);
"""

_CSu36 = r"""
	float4 as[4], bf[4];
	float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int c = (j * 512 + threadIdx.x) * 4;
		const uint2 sraw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(bsm) + c);
		const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
		const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
		const float4 sv = make_float4(s01.x, s01.y, s23.x, s23.y);
		const uint2 braw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(bsm + 8192) + c);
		const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.x));
		const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.y));
		const float4 b = make_float4(b01.x, b01.y, b23.x, b23.y);
		const float f0 = __bfloat162float(__float2bfloat16(b.x * pw[j].x));
		const float f1 = __bfloat162float(__float2bfloat16(b.y * pw[j].y));
		const float f2 = __bfloat162float(__float2bfloat16(b.z * pw[j].z));
		const float f3 = __bfloat162float(__float2bfloat16(b.w * pw[j].w));
		p.x += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
		as[j] = make_float4(al[j].x * sv.x, al[j].y * sv.y, al[j].z * sv.z, al[j].w * sv.w);
		bf[j] = make_float4(be[j].x * f0, be[j].y * f1, be[j].z * f2, be[j].w * f3);
		p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;
		p.z += as[j].x * bf[j].x + as[j].y * bf[j].y + as[j].z * bf[j].z + as[j].w * bf[j].w;
		p.w += bf[j].x * bf[j].x + bf[j].y * bf[j].y + bf[j].z * bf[j].z + bf[j].w * bf[j].w;
	}
	const float4 S = block_sum4<16>(p, part, &bc);
"""

# Boundary, pre-norm and prefetch kernels for large T.
T256_CUDA = _CSu22 + _CS1 + _CSu23 + _CS3 + _CSu24 + _CS5 + _CSu25 + _CS7 + _CSu26 + _CS8 + _CSu27 + _CS9 + _CSu28 + _CS11 + _CSu29 + _CSu35 + _CSu30 + _CS15 + _CSu31 + _CSu36 + _CSu32 + _CS18 + _CSu33 + _CS20 + _CSu34
T256_CPP = r"""
void t256_attn_boundary(torch::Tensor acc, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
	torch::Tensor gain, torch::Tensor s1, torch::Tensor h, int64_t T, torch::Tensor qkv,
	torch::Tensor attn, torch::Tensor wsa, torch::Tensor wsb, int64_t flags);

void t256_ffn_boundary(torch::Tensor branch, torch::Tensor stream, torch::Tensor post_w, torch::Tensor alpha,
	torch::Tensor beta, torch::Tensor next_w, torch::Tensor stream_out, torch::Tensor hidden_out,
	int64_t T, torch::Tensor mo, int64_t flags);

void t256_pre_norm(torch::Tensor pool, torch::Tensor gain, torch::Tensor x_out, int64_t T, int64_t ld, torch::Tensor h,
	int64_t flags);

void t256_pre_norm_tk(torch::Tensor pool, torch::Tensor gain, torch::Tensor x_out, int64_t T, int64_t ld, torch::Tensor h,
	torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, double mult, int64_t flags);

void t256_pre_norm_tks(torch::Tensor pool, torch::Tensor gain, int64_t T, int64_t ld, torch::Tensor h,
	torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, double mult, int64_t flags,
	torch::Tensor counters, torch::Tensor pos, torch::Tensor xs, torch::Tensor ls, int64_t px);

void t256_prefetch_wp(torch::Tensor a, torch::Tensor b, int64_t bpre, int64_t ctas);
"""

_T256 = None
_T256D = 1967
_TK_MERGE = 1
_TKS_MIN = 65
_TKS_MAX = 256
_TKS_PX = 1
_T256_PRK = 4096
_T256_PCTA = 32

def _t256_ext():
	global _T256
	if _T256 is None:
		_T256 = load_inline(name="t256_bnd_v10s2_sa_w1ehowx_hss_b10iu_c7ef_h16a", cpp_sources=T256_CPP, cuda_sources=T256_CUDA,
			functions=["t256_attn_boundary", "t256_ffn_boundary", "t256_pre_norm",
				"t256_pre_norm_tk", "t256_pre_norm_tks", "t256_prefetch_wp"],
			extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
			verbose=False)
	return _T256

# Dense projections at 128 and 256 tokens: cuBLASLt with pinned algorithms.
T256LTP_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstring>
#include <cublasLt.h>
static cublasLtHandle_t g_ltp = nullptr;

static cublasLtHandle_t ltp_handle() {
	if (!g_ltp) TORCH_CHECK(cublasLtCreate(&g_ltp) == CUBLAS_STATUS_SUCCESS, "t256_ltp: cublasLtCreate");
	return g_ltp;
}

struct LtpDescs {
	cublasLtMatmulDesc_t op = nullptr;
	cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
	~LtpDescs() {
		if (a) cublasLtMatrixLayoutDestroy(a);
		if (b) cublasLtMatrixLayoutDestroy(b);
		if (c) cublasLtMatrixLayoutDestroy(c);
		if (op) cublasLtMatmulDescDestroy(op);
	}
};

static bool ltp_make(LtpDescs& d, int64_t m, int64_t n, int64_t k, int64_t ldw, int64_t ldx, int64_t ldo, bool f32out, int64_t smt) {
	if (cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
	cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
	cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
	cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
	if (smt > 0) {
		const int32_t v = (int32_t)smt;
		if (cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &v, sizeof(v)) != CUBLAS_STATUS_SUCCESS) return false;
	}
	return cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, ldw) == CUBLAS_STATUS_SUCCESS &&
		cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, ldx) == CUBLAS_STATUS_SUCCESS &&
		cublasLtMatrixLayoutCreate(&d.c, f32out ? CUDA_R_32F : CUDA_R_16BF, n, m, ldo) == CUBLAS_STATUS_SUCCESS;
}

int64_t t256_ltp_version() {
	ltp_handle();
	return (int64_t)cublasLtGetVersion();
}

torch::Tensor t256_ltp_init(int64_t f32out, torch::Tensor cfg) {
	TORCH_CHECK(cfg.numel() == 9 && cfg.scalar_type() == torch::kInt64 && cfg.is_cpu(), "t256_ltp_init: cfg int64 [9] cpu");
	const int64_t* c = cfg.data_ptr<int64_t>();
	auto empty = torch::zeros({0}, torch::dtype(torch::kUInt8));
	cublasLtMatmulAlgo_t a;
	const cudaDataType_t ot = f32out ? CUDA_R_32F : CUDA_R_16BF;
	if (cublasLtMatmulAlgoInit(ltp_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ot, ot, (int)c[0], &a) !=
		CUBLAS_STATUS_SUCCESS) return empty;
	const uint32_t tile = (uint32_t)c[1], stages = (uint32_t)c[2], red = (uint32_t)c[4], swz = (uint32_t)c[5],
	cust = (uint32_t)c[6];
	const int32_t sk = (int32_t)c[3];
	const uint16_t inner = (uint16_t)c[7], clus = (uint16_t)c[8];
	if (cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile)) != CUBLAS_STATUS_SUCCESS ||
		cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages)) != CUBLAS_STATUS_SUCCESS ||
		cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) != CUBLAS_STATUS_SUCCESS ||
		cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red)) != CUBLAS_STATUS_SUCCESS ||
		cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz)) != CUBLAS_STATUS_SUCCESS ||
		cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cust, sizeof(cust)) != CUBLAS_STATUS_SUCCESS ||
		cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &inner, sizeof(inner)) != CUBLAS_STATUS_SUCCESS ||
		cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &clus, sizeof(clus)) != CUBLAS_STATUS_SUCCESS)
		return empty;
	auto t = torch::zeros({64}, torch::dtype(torch::kUInt8));
	memcpy(t.data_ptr<uint8_t>(), &a, 64);
	return t;
}

int64_t t256_ltp_check(torch::Tensor algo, int64_t m, int64_t n, int64_t k, int64_t ldw, int64_t ldx, int64_t f32out, int64_t smt) {
	TORCH_CHECK(algo.numel() == 64 && algo.is_cpu(), "t256_ltp_check: algo uint8 [64] cpu");
	LtpDescs d;
	if (!ltp_make(d, m, n, k, ldw, ldx, n, f32out, smt)) return -1;
	cublasLtMatmulAlgo_t a;
	memcpy(&a, algo.data_ptr<uint8_t>(), 64);
	cublasLtMatmulHeuristicResult_t r;
	if (cublasLtMatmulAlgoCheck(ltp_handle(), d.op, d.a, d.b, d.c, d.c, &a, &r) != CUBLAS_STATUS_SUCCESS) return -1;
	return (int64_t)r.workspaceSize;
}

void t256_ltp_mm(torch::Tensor algo, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t smt) {
	TORCH_CHECK(algo.numel() == 64 && algo.is_cpu(), "t256_ltp_mm: algo uint8 [64] cpu");
	TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16 && x.stride(1) == 1 &&
		w.stride(1) == 1 && out.is_contiguous() && x.size(1) == w.size(1) && out.size(0) == x.size(0) &&
		out.size(1) == w.size(0), "t256_ltp_mm: x [m, k] / w [n, k] bf16 unit column stride, out [m, n] contiguous");
	const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
	const bool f32 = out.scalar_type() == torch::kFloat32;
	LtpDescs d;
	TORCH_CHECK(ltp_make(d, m, n, k, w.stride(0), x.stride(0), n, f32, smt), "t256_ltp_mm: descriptors");
	cublasLtMatmulAlgo_t a;
	memcpy(&a, algo.data_ptr<uint8_t>(), 64);
	const float alpha = 1.f, beta = 0.f;
	const cublasStatus_t st = cublasLtMatmul(ltp_handle(), d.op, &alpha, w.data_ptr(), d.a, x.data_ptr(), d.b, &beta,
		out.data_ptr(), d.c, out.data_ptr(), d.c, &a, ws.data_ptr(), ws.numel(),
		c10::cuda::getCurrentCUDAStream());
	TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "t256_ltp_mm: cublasLtMatmul failed ", (int)st);
}
"""

_T256LTP = None
_LTP_VER = 130101
_LTP_CFG = {('qkv', 128): [66, 92, 35, 1, 0, 0, 2, 0, 7], ('qkv', 256): [66, 124, 35, 1, 0, 1, 0, 0, 2], ('pr', 128): [66, 134, 35, 1, 0, 0, 0, 0, 4], ('pr', 256): [66, 183, 35, 1, 0, 0, 0, 0, 2], ('o', 256): [66, 20, 35, 1, 0, 1, 6, 0, 2], ('unpool', 256): [66, 20, 35, 1, 0, 1, 6, 0, 5], ('o', 128): [66, 17, 35, 1, 0, 0, 6, 0, 2], ('unpool', 128): [66, 18, 35, 1, 0, 1, 4, 0, 5]}
_LTP_SM = {('qkv', 256): 128, ('pr', 256): 128, ('unpool', 256): 128, ('unpool', 128): 128}
_LTP_WS = 1 << 20

def _t256ltp_ext():
	global _T256LTP
	if _T256LTP is None:
		inc = _swo_inc()
		_T256LTP = load_inline(name="t256_ltp_ga1_swoco_b10f", cpp_sources=T256LTP_CPP + SWO_CPP_SRC + CU_CPP_SRC,
			cuda_sources=SWO_CUDA_SRC + CU_CUDA_SRC,
			functions=["t256_ltp_version", "t256_ltp_init", "t256_ltp_check", "t256_ltp_mm", "swo_ws", "swo_gemm", "cu_ws", "cu_smem", "cu_run"],
			with_cuda=True, extra_cflags=["-O2", "-std=c++20"], extra_ldflags=["-lcublasLt"],
			extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr", "-gencode=arch=compute_90a,code=sm_90a", "-DNDEBUG",
				"-DCUTLASS_ENABLE_GDC_FOR_SM90", "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED", "-DSWO_COOP=%d" % _SWO_COOP, "-DSWO_ON=%d" % int(bool(inc))],
			extra_include_paths=inc, verbose=False)
	return _T256LTP

def _ltp_prepare(device):
	algos = {}
	if not _LTP_CFG:
		return algos
	ext = _t256ltp_ext()
	if ext.t256_ltp_version() != _LTP_VER:
		return algos
	for (name, b), cfg in _LTP_CFG.items():
		a = ext.t256_ltp_init(int(name not in ("o", "unpool")), torch.tensor(cfg, dtype=torch.int64))
		if a.numel() == 64:
			algos[(name, b)] = a
	return algos

# Runs a dense projection on the CUTLASS route if one applies, else cuBLASLt.
def _ltp_mm(state, name, x, w, T):
	y = _cu_mm(state, name, x, w, T)
	if y is not None:
		return y
	f32 = name not in ("o", "unpool")
	algos = state.get("ltp")
	b = 128 if 64 <= T <= 128 else 256 if 128 < T <= 256 else 0
	smt = _LTP_SM.get((name, b), 0)
	a = algos.get((name, b)) if algos else None
	if a is not None and x.stride(1) == 1 and w.stride(1) == 1 and x.stride(0) % 8 == 0 and w.stride(0) % 8 == 0:
		key = (name, T, x.stride(0), w.stride(0), w.size(0), w.size(1))
		ok = state["ltp_ok"].get(key)
		if ok is None:
			need = _T256LTP.t256_ltp_check(a, T, w.size(0), w.size(1), w.stride(0), x.stride(0), int(f32), smt)
			ok = 0 <= need <= _LTP_WS
			state["ltp_ok"][key] = ok
		if ok:
			out = torch.empty((T, w.size(0)), device=x.device, dtype=torch.float32 if f32 else torch.bfloat16)
			_T256LTP.t256_ltp_mm(a, x, w, out, state["ltp_ws"], smt)
			return out
	if f32:
		return torch.mm(x, w.t(), out_dtype=torch.float32)
	prev = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
	torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
	try:
		return torch.mm(x, w.t())
	finally:
		torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev

PK_CPP = r"""
int64_t pk_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t T, int64_t N, int64_t K, torch::Tensor cfg,
	torch::Tensor trace, torch::Tensor scratch);
"""

# Custom GEMM for QKV up to 128 tokens.
PK_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <cuda.h>
#include <cstdint>
#define DEV __device__ __forceinline__
DEV uint32_t pk_su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void pk_mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(pk_su32(b)), "r"(c) : "memory"); }

DEV void pk_mbar_expect(uint64_t* b, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(pk_su32(b)), "r"(bytes) : "memory");
}

DEV void pk_mbar_wait(uint64_t* b, int parity) {
	asm volatile("{\n .reg .pred p;\n PKW%=:\n mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra PKW%=;\n}"
		:: "r"(pk_su32(b)), "r"(parity) : "memory");
}

DEV void pk_arrive_pred(uint64_t* b, int p) {
	asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %1, 0;\n @q mbarrier.arrive.shared.b64 _, [%0];\n}"
		:: "r"(pk_su32(b)), "r"(p) : "memory");
}

DEV void pk_bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
		:: "r"(dst), "l"((unsigned long long)src), "r"(bytes), "r"(bar) : "memory");
}

DEV void pk_tma_load(uint32_t dst, const CUtensorMap* tm, int c0, int c1, uint32_t bar) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
		:: "r"(dst), "l"((unsigned long long)tm), "r"(c0), "r"(c1), "r"(bar) : "memory");
}

DEV uint64_t pk_desc(uint32_t saddr) {
	return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}

DEV long long pk_now() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEV void pk_cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void pk_cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void pk_cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

DEV uint64_t pk_pol_el() {
	uint64_t pol;
	asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
	return pol;
}

DEV void pk_st_el2(float* p, float x, float y) {
	asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(p), "f"(x), "f"(y), "l"(pk_pol_el()) : "memory");
}

DEV void pk_wgmma_n64(float* d, uint64_t ad, uint64_t bd, int sc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
		: "l"(ad), "l"(bd), "r"(sc));
}

DEV void pk_wgmma_n72(float* d, uint64_t ad, uint64_t bd, int sc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, %36, %37, p, 1, 1, 0, 0;\n}"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
		: "l"(ad), "l"(bd), "r"(sc));
}

template <int R> DEV void pk_mma(float* acc, uint64_t ad, uint64_t bd, int sc) {
	if constexpr (R == 64) pk_wgmma_n64(acc, ad, bd, sc);
	else if constexpr (R == 72) pk_wgmma_n72(acc, ad, bd, sc);
}

struct PkArgs {
	const __nv_bfloat16* wp;
	void* out;
	float* scr;
	long long* trc;
	int T, N, K, NS, flags, PW, XBYTES;
};

template <int R, int OBF> constexpr int pk_gc() { return (OBF && (R / 8) % 4 == 0) ? 4 : 1; }

template <int NWG, int R, int CK, int OBF>
constexpr size_t pk_xbytes() {
	return (size_t)(CK - 1) * (4 * NWG) * ((R / 8 / pk_gc<R, OBF>() + CK - 1) / CK) * pk_gc<R, OBF>() * 32 * 16;
}

template <int NWG, int R, int CK, int OBF, int XM>
constexpr size_t pk_recv_bytes() {
	if constexpr (XM == 0 || XM == 3)
		return (size_t)(CK - 1) * ((4 * NWG * (R / 8 / pk_gc<R, OBF>()) + CK - 1) / CK) * pk_gc<R, OBF>() * 32 * 16;
	else if constexpr (XM == 1)
		return pk_xbytes<NWG, R, CK, OBF>();
	else
		return 0;
}

// QKV projection up to 128 tokens: TMA weight staging and wgmma.
template <int NWG, int R, int CK, int OBF, int XM, int NSC>
__global__ void __launch_bounds__(NWG * 128 + 32, 1) pk_kernel(const __grid_constant__ CUtensorMap tmx, const PkArgs a) {
	constexpr int TT = 64 * NWG;
	constexpr int NCT = NWG * 128;
	constexpr int NACC = R / 2;
	constexpr int WB = R * 128;
	constexpr int XB = TT * 128;
	constexpr int SB = WB + XB;
	constexpr int NCH = R / 8;
	constexpr int GC = pk_gc<R, OBF>();
	constexpr int NG = NCH / GC;
	constexpr int UPO = (4 * NWG * NG + CK - 1) / CK;
	extern __shared__ __align__(1024) uint8_t pk_smem_raw[];
	uint8_t* smem = pk_smem_raw + ((1024u - (pk_su32(pk_smem_raw) & 1023u)) & 1023u);
	constexpr int NS = NSC;
	uint8_t* stg = smem;
	constexpr size_t RB = pk_recv_bytes<NWG, R, CK, OBF, XM>();
	float* recv = reinterpret_cast<float*>(stg + (size_t)NS * SB);
	float* stage = reinterpret_cast<float*>(stg + (size_t)NS * SB + RB);
	uint64_t* full = reinterpret_cast<uint64_t*>(stg + (size_t)NS * SB + (XM == 1 ? 2 : 1) * RB);
	uint64_t* empty = full + NS;
	uint64_t* rbar = empty + NS;
	constexpr int NW4 = 4 * NWG;
	constexpr int KPW = (NG + CK - 1) / CK;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	long long* trc = a.trc;
	uint32_t rank = 0;
	if constexpr (CK > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
	const int mt = blockIdx.x / CK;
	const int nkb = a.K / 64;
	const int kb0 = (nkb * (int)rank) / CK, kb1 = (nkb * ((int)rank + 1)) / CK;
	const int nk = kb1 - kb0;
	if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 0] = pk_now();
	if constexpr (R != 72) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid == NCT) {
		asm volatile("prefetch.tensormap [%0];" :: "l"((unsigned long long)&tmx) : "memory");
		for (int s = 0; s < NS; ++s) { pk_mbar_init(&full[s], 1); pk_mbar_init(&empty[s], NWG); }
		if constexpr (XM == 1 && CK > 1) {
			pk_mbar_init(rbar, 1);
			int e = 0;
			for (int w = 0; w < NW4; ++w) {
				const int g0 = ((((int)rank - w * NG) % CK) + CK) % CK;
				e += g0 < NG ? (NG - g0 + CK - 1) / CK : 0;
			}
			pk_mbar_expect(rbar, (uint32_t)(e * GC * 512 * (CK - 1)));
		}
		if constexpr (XM == 3 && CK > 1) {
			pk_mbar_init(rbar, 1);
			const int e = (NW4 * NG - (int)rank + CK - 1) / CK;
			pk_mbar_expect(rbar, (uint32_t)(e * GC * 512 * (CK - 1)));
		}
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	if constexpr (CK > 1) pk_cl_arrive_relaxed();
	if (tid >= NCT) {
		if (lane == 0) {
			const uint8_t* wbase = reinterpret_cast<const uint8_t*>(a.wp) + ((size_t)mt * nkb + kb0) * WB;
			const bool nox = (a.flags & 32) != 0;
			const uint32_t sbytes = nox ? (uint32_t)WB : (uint32_t)(WB + a.XBYTES);
			auto issue_w = [&](int j, int s) { pk_bulk_load(pk_su32(stg + (size_t)s * SB), wbase + (size_t)j * WB, WB, pk_su32(&full[s])); };
			auto issue_x = [&](int j, int s) {
				if (!nox) pk_tma_load(pk_su32(stg + (size_t)s * SB + WB), &tmx, (kb0 + j) * 64, 0, pk_su32(&full[s]));
			};
			const int pre = NS < nk ? NS : nk;
			const int pw = a.PW < pre ? a.PW : pre;
			for (int j = 0; j < pw; ++j) { pk_mbar_expect(&full[j], sbytes); issue_w(j, j); }
			asm volatile("griddepcontrol.wait;" ::: "memory");
			if (trc != nullptr) trc[blockIdx.x * 16 + 1] = pk_now();
			for (int j = 0; j < pre; ++j) {
				if (j >= pw) pk_mbar_expect(&full[j], sbytes);
				issue_x(j, j);
				if (j >= pw) issue_w(j, j);
			}
			int s = pre % NS, ph = pre / NS;
			int j = pre;
			if (pre == NS) {
				for (; j + NS <= nk; j += NS, ++ph) {
#pragma unroll
					for (int u = 0; u < NS; ++u) {
						pk_mbar_wait(&empty[u], (ph - 1) & 1);
						pk_mbar_expect(&full[u], sbytes);
						issue_w(j + u, u);
						issue_x(j + u, u);
					}
				}
			}
			for (; j < nk; ++j) {
				pk_mbar_wait(&empty[s], (ph - 1) & 1);
				pk_mbar_expect(&full[s], sbytes);
				issue_w(j, s);
				issue_x(j, s);
				if (++s == NS) { s = 0; ++ph; }
			}
		}
		__syncwarp();
		if constexpr (CK > 1) {
			pk_cl_wait();
			if constexpr (XM != 3) { pk_cl_arrive(); pk_cl_wait(); }
		}
		return;
	}
	const int g = warp >> 2;
	float acc[NACC];
	const int rel = (tid & 127) == 0;
	pk_mbar_wait(&full[0], 0);
	if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 2] = pk_now();
	if (a.flags & 4) {
		int s = 0, ph = 0;
		for (int j = 0; j < nk; ++j) {
			pk_mbar_wait(&full[s], ph & 1);
			pk_arrive_pred(&empty[s], rel && j + NS < nk);
			if (++s == NS) { s = 0; ++ph; }
		}
#pragma unroll
		for (int r = 0; r < NACC; ++r) acc[r] = 0.f;
	} else {
		const uint32_t sw0 = pk_su32(stg), sx0 = pk_su32(stg + WB) + g * 8192;
		int s = 0, ph = 0, sp = NS - 1;
		int j = 0;
		for (; j + NS <= nk; j += NS, ph ^= 1) {
#pragma unroll
			for (int u = 0; u < NS; ++u) {
				pk_mbar_wait(&full[u], ph);
				const uint32_t sw = sw0 + u * SB, sx = sx0 + u * SB;
				asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
				const uint64_t dx0 = (uint64_t)__shfl_sync(0xffffffffu, (uint32_t)pk_desc(sx), 0) | (((uint64_t)64 << 32) | ((uint64_t)1 << 62)), dw0 = (uint64_t)__shfl_sync(0xffffffffu, (uint32_t)pk_desc(sw), 0) | (((uint64_t)64 << 32) | ((uint64_t)1 << 62));
#pragma unroll
				for (int ks = 0; ks < 4; ++ks) pk_mma<R>(acc, dx0 + ks * 2, dw0 + ks * 2, ((j + u) | ks) ? 1 : 0);
				asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
				asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
				pk_arrive_pred(&empty[(u + NS - 1) % NS], rel && (j + u) > 0 && (j + u) - 1 + NS < nk);
			}
		}
		sp = NS - 1;
		for (; j < nk; ++j) {
			pk_mbar_wait(&full[s], ph & 1);
			const uint32_t sw = sw0 + s * SB, sx = sx0 + s * SB;
			asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
			const uint64_t dx0 = (uint64_t)__shfl_sync(0xffffffffu, (uint32_t)pk_desc(sx), 0) | (((uint64_t)64 << 32) | ((uint64_t)1 << 62)), dw0 = (uint64_t)__shfl_sync(0xffffffffu, (uint32_t)pk_desc(sw), 0) | (((uint64_t)64 << 32) | ((uint64_t)1 << 62));
#pragma unroll
			for (int ks = 0; ks < 4; ++ks) pk_mma<R>(acc, dx0 + ks * 2, dw0 + ks * 2, (j | ks) ? 1 : 0);
			asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
			asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
			pk_arrive_pred(&empty[sp], rel && j > 0 && j - 1 + NS < nk);
			sp = s;
			if (++s == NS) { s = 0; ++ph; }
		}
		asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
		for (int r = 0; r < NACC; ++r) asm volatile("" : "+f"(acc[r]) :: "memory");
	}
	if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 3] = pk_now();
	const int wl = warp & 3, gq = lane >> 2, t4 = lane & 3;
	if constexpr (CK > 1 && XM == 1) {
		pk_cl_wait();
#pragma unroll
		for (int c = 0; c < NCH; ++c) {
			const int gi = c / GC;
			const int own = (warp * NG + gi) % CK;
			if (own != (int)rank) {
				const int dsti = own < (int)rank ? own : own - 1;
				reinterpret_cast<float4*>(stage)[(size_t)((((dsti * NW4 + warp) * KPW + gi / CK) * GC + c % GC) * 32 + lane)] =
					make_float4(acc[4 * c], acc[4 * c + 1], acc[4 * c + 2], acc[4 * c + 3]);
			}
		}
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
		__syncwarp();
		if (lane == 0) {
			for (int o = 0; o < CK; ++o) {
				if (o == (int)rank) continue;
				const int g0 = (((o - warp * NG) % CK) + CK) % CK;
				const int cnt = g0 < NG ? (NG - g0 + CK - 1) / CK : 0;
				if (cnt == 0) continue;
				const int dsti = o < (int)rank ? o : o - 1;
				const int sidx = (int)rank < o ? (int)rank : (int)rank - 1;
				const uint32_t src = pk_su32(stage) + (uint32_t)((dsti * NW4 + warp) * KPW * GC * 512);
				const uint32_t dl = pk_su32(recv) + (uint32_t)((sidx * NW4 + warp) * KPW * GC * 512);
				uint32_t rd, rb;
				asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(dl), "r"(o));
				asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pk_su32(rbar)), "r"(o));
				asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
					:: "r"(rd), "r"(src), "r"(cnt * GC * 512), "r"(rb) : "memory");
			}
		}
		pk_mbar_wait(rbar, 0);
		pk_cl_arrive();
		if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 6] = pk_now();
#pragma unroll
		for (int c = 0; c < NCH; ++c) {
			const int gi = c / GC;
			if ((warp * NG + gi) % CK == (int)rank) {
				const float4* src = reinterpret_cast<const float4*>(recv) + (size_t)(((warp * KPW + gi / CK) * GC + c % GC) * 32 + lane);
#pragma unroll
				for (int q = 0; q < CK - 1; ++q) {
					const float4 v = src[(size_t)q * NW4 * KPW * GC * 32];
					acc[4 * c] += v.x; acc[4 * c + 1] += v.y; acc[4 * c + 2] += v.z; acc[4 * c + 3] += v.w;
				}
			}
		}
	}
	if constexpr (CK > 1 && XM == 2) {
		constexpr size_t XU = pk_xbytes<NWG, R, CK, OBF>() / 16;
		float4* my = reinterpret_cast<float4*>(a.scr) + (size_t)blockIdx.x * XU;
#pragma unroll
		for (int c = 0; c < NCH; ++c) {
			const int gi = c / GC;
			const int own = (warp * NG + gi) % CK;
			if (own != (int)rank) {
				const int dsti = own < (int)rank ? own : own - 1;
				my[(size_t)((((dsti * NW4 + warp) * KPW + gi / CK) * GC + c % GC) * 32 + lane)] =
					make_float4(acc[4 * c], acc[4 * c + 1], acc[4 * c + 2], acc[4 * c + 3]);
			}
		}
		pk_cl_arrive();
		pk_cl_wait();
		if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 6] = pk_now();
		const float4* base = reinterpret_cast<const float4*>(a.scr) + (size_t)(blockIdx.x - rank) * XU;
#pragma unroll
		for (int c = 0; c < NCH; ++c) {
			const int gi = c / GC;
			if ((warp * NG + gi) % CK == (int)rank) {
#pragma unroll
				for (int p = 0; p < CK; ++p) {
					if (p == (int)rank) continue;
					const int dsti = (int)rank < p ? (int)rank : (int)rank - 1;
					const float4 v = __ldcg(base + (size_t)p * XU + (size_t)((((dsti * NW4 + warp) * KPW + gi / CK) * GC + c % GC) * 32 + lane));
					acc[4 * c] += v.x; acc[4 * c + 1] += v.y; acc[4 * c + 2] += v.z; acc[4 * c + 3] += v.w;
				}
			}
		}
	}
	if constexpr (CK > 1 && (XM == 0 || XM == 3)) {
		pk_cl_wait();
		if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 8] = pk_now();
		{
			const uint32_t rbase = pk_su32(recv) + (uint32_t)lane * 16u;
			const int sidx_lo = (int)rank;
#pragma unroll
			for (int c = 0; c < NCH; ++c) {
				const int u = warp * NG + c / GC;
				const int own = u % CK;
				if (own != (int)rank && !(a.flags & 256)) {
					const int sidx = sidx_lo < own ? sidx_lo : sidx_lo - 1;
					const uint32_t loc = rbase + (uint32_t)(((sidx * UPO + u / CK) * GC + c % GC) * 512);
					uint32_t rem;
					asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(own));
					if constexpr (XM == 3) {
						uint32_t rb;
						asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pk_su32(rbar)), "r"(own));
						asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
							:: "r"(rem), "f"(acc[4 * c]), "f"(acc[4 * c + 1]), "f"(acc[4 * c + 2]), "f"(acc[4 * c + 3]), "r"(rb) : "memory");
					} else {
						asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};"
							:: "r"(rem), "f"(acc[4 * c]), "f"(acc[4 * c + 1]), "f"(acc[4 * c + 2]), "f"(acc[4 * c + 3]) : "memory");
					}
				}
			}
		}
		if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 9] = pk_now();
		if constexpr (XM == 3) {
			pk_mbar_wait(rbar, 0);
		} else {
			pk_cl_arrive();
			pk_cl_wait();
		}
		if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 6] = pk_now();
#pragma unroll
		for (int c = 0; c < NCH; ++c) {
			const int u = warp * NG + c / GC;
			if (u % CK == (int)rank) {
				const float4* src = reinterpret_cast<const float4*>(recv) + (size_t)((u / CK) * GC + c % GC) * 32 + lane;
#pragma unroll
				for (int q = 0; q < CK - 1; ++q) {
					const float4 v = src[(size_t)q * UPO * GC * 32];
					acc[4 * c] += v.x; acc[4 * c + 1] += v.y; acc[4 * c + 2] += v.z; acc[4 * c + 3] += v.w;
				}
			}
		}
	}
	if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 7] = pk_now();
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (!(a.flags & 16)) {
		const int T = a.T, N = a.N;
		const int colb = mt * R + 2 * t4;
		const int tok0 = 64 * g + 16 * wl + gq;
		if constexpr (GC == 4) {
#pragma unroll
			for (int gi = 0; gi < NG; ++gi) {
				const int u = warp * NG + gi;
				if (CK == 1 || u % CK == (int)rank) {
#pragma unroll
					for (int h = 0; h < 2; ++h) {
						uint32_t w4[4];
#pragma unroll
						for (int q = 0; q < 4; ++q) {
							__nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * (4 * gi + q) + 2 * h], acc[4 * (4 * gi + q) + 2 * h + 1]);
							w4[q] = *reinterpret_cast<uint32_t*>(&v);
						}
						uint32_t x = (t4 & 1) ? w4[0] : w4[1], y = (t4 & 1) ? w4[2] : w4[3];
						x = __shfl_xor_sync(0xffffffffu, x, 1);
						y = __shfl_xor_sync(0xffffffffu, y, 1);
						if (t4 & 1) { w4[0] = x; w4[2] = y; } else { w4[1] = x; w4[3] = y; }
						x = (t4 & 2) ? w4[0] : w4[2];
						y = (t4 & 2) ? w4[1] : w4[3];
						x = __shfl_xor_sync(0xffffffffu, x, 2);
						y = __shfl_xor_sync(0xffffffffu, y, 2);
						if (t4 & 2) { w4[0] = x; w4[1] = y; } else { w4[2] = x; w4[3] = y; }
						const int tok = tok0 + 8 * h;
						if (tok < T)
							*reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)tok * N + mt * R + 32 * gi + 8 * t4) =
								make_uint4(w4[0], w4[1], w4[2], w4[3]);
					}
				}
			}
		} else {
#pragma unroll
			for (int c = 0; c < NCH; ++c) {
				const int u = warp * NCH + c;
				if (CK == 1 || u % CK == (int)rank) {
					const int col = colb + 8 * c;
#pragma unroll
					for (int h = 0; h < 2; ++h) {
						const int tok = tok0 + 8 * h;
						if (tok < T) {
							if constexpr (OBF) {
								__nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * c + 2 * h], acc[4 * c + 2 * h + 1]);
								*reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)tok * N + col) = v;
							} else {
								pk_st_el2(reinterpret_cast<float*>(a.out) + (size_t)tok * N + col, acc[4 * c + 2 * h], acc[4 * c + 2 * h + 1]);
							}
						}
					}
				}
			}
		}
	}
	if (trc != nullptr && tid == 0) {
		trc[blockIdx.x * 16 + 4] = pk_now();
		uint32_t smid;
		asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
		trc[blockIdx.x * 16 + 5] = smid;
	}
	if constexpr (CK > 1 && XM == 1) pk_cl_wait();
}

static PFN_cuTensorMapEncodeTiled_v12000 g_pk_encode = nullptr;

static void pk_tmap(CUtensorMap* tm, const void* ptr, int rows, int cols, int64_t ld_elems, int box_rows) {
	if (!g_pk_encode) {
		cudaDriverEntryPointQueryResult q;
		cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_pk_encode, cudaEnableDefault, &q);
		TORCH_CHECK(g_pk_encode != nullptr, "pk: no cuTensorMapEncodeTiled");
	}
	cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
	cuuint64_t strides[1] = {(cuuint64_t)ld_elems * 2};
	cuuint32_t box[2] = {64u, (cuuint32_t)box_rows};
	cuuint32_t es[2] = {1, 1};
	CUresult r = g_pk_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
		CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
		CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "pk: tensor map encode failed ", (int)r);
}

template <int NWG, int R, int CK, int OBF, int XM>
static size_t pk_smem(int NS) {
	return (size_t)NS * (R + 64 * NWG) * 128 + (XM == 1 ? 2 : 1) * pk_recv_bytes<NWG, R, CK, OBF, XM>() + (size_t)(2 * NS + 1) * 8 + 1024;
}

template <int NWG, int R, int CK, int OBF, int XM, int NSC>
static void pk_launch(const CUtensorMap& tx, const PkArgs& a, cudaStream_t st) {
	const size_t smem = pk_smem<NWG, R, CK, OBF, XM>(a.NS);
	TORCH_CHECK(smem <= 232448, "pk: smem ", (int)smem);
	static size_t done = 0;
	if (smem > done) {
		const cudaError_t e = cudaFuncSetAttribute(pk_kernel<NWG, R, CK, OBF, XM, NSC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
		TORCH_CHECK(e == cudaSuccess, "pk smem attribute: ", cudaGetErrorString(e), " ", (int)smem);
		done = smem;
	}
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((a.N / R) * CK);
	cfg.blockDim = dim3(NWG * 128 + 32);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = st;
	cudaLaunchAttribute attr[2];
	int na = 0;
	attr[na].id = cudaLaunchAttributeClusterDimension;
	attr[na].val.clusterDim.x = CK;
	attr[na].val.clusterDim.y = 1;
	attr[na].val.clusterDim.z = 1;
	++na;
	if (!(a.flags & 1)) {
		attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		attr[na].val.programmaticStreamSerializationAllowed = 1;
		++na;
	}
	cfg.attrs = attr;
	cfg.numAttrs = na;
	const cudaError_t e = cudaLaunchKernelEx(&cfg, pk_kernel<NWG, R, CK, OBF, XM, NSC>, tx, a);
	TORCH_CHECK(e == cudaSuccess, "pk launch: ", cudaGetErrorString(e));
}

template <int NWG, int R, int CK, int OBF, int XM, int NSC>
static int pk_occ(int NS) {
	const size_t smem = pk_smem<NWG, R, CK, OBF, XM>(NS);
	if (smem > 232448) return -2;
	cudaFuncSetAttribute(pk_kernel<NWG, R, CK, OBF, XM, NSC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(132 / CK * CK);
	cfg.blockDim = dim3(NWG * 128 + 32);
	cfg.dynamicSmemBytes = smem;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = CK;
	attr[0].val.clusterDim.y = 1;
	attr[0].val.clusterDim.z = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 1;
	int n = -1;
	const cudaError_t e = cudaOccupancyMaxActiveClusters(&n, pk_kernel<NWG, R, CK, OBF, XM, NSC>, &cfg);
	return e == cudaSuccess ? n : -1000 - (int)e;
}

int64_t pk_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t T, int64_t N, int64_t K, torch::Tensor cfg,
	torch::Tensor trace, torch::Tensor scratch) {
	TORCH_CHECK(cfg.device().is_cpu() && cfg.scalar_type() == at::kLong && (cfg.numel() == 7 || cfg.numel() == 8),
		"pk: cfg cpu int64[7 or 8]");
	const int64_t* c = cfg.data_ptr<int64_t>();
	const int NWG = (int)c[0], R = (int)c[1], CK = (int)c[2], OBF = (int)c[4], XM = cfg.numel() == 8 ? (int)c[7] : 0;
	PkArgs a;
	a.wp = reinterpret_cast<const __nv_bfloat16*>(wp.data_ptr());
	a.out = out.data_ptr();
	a.T = (int)T; a.N = (int)N; a.K = (int)K; a.NS = (int)c[3]; a.flags = (int)c[5]; a.PW = (int)c[6];
	const int xrows = (int)(T < 64 * NWG ? T : 64 * NWG);
	a.XBYTES = xrows * 128;
	const bool query = (a.flags & 1024) != 0;
	if (!query) {
		TORCH_CHECK(T >= 1 && T <= 64 * NWG, "pk: T <= 64 * NWG");
		TORCH_CHECK(N % R == 0 && K % 64 == 0 && K / 64 >= CK, "pk: N multiple of R, K of 64");
		TORCH_CHECK(a.NS >= 2, "pk: NS >= 2");
		TORCH_CHECK(wp.numel() * wp.element_size() == N * K * 2, "pk: packed size");
		TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.size(1) == K && x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
			x.size(0) >= T, "pk: x bf16 [>= T, K]");
		TORCH_CHECK(out.scalar_type() == (OBF ? at::kBFloat16 : at::kFloat) && out.size(1) == N && out.stride(1) == 1 &&
			out.stride(0) == N && out.size(0) >= T, "pk: out [>= T, N] contiguous rows");
		TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)wp.data_ptr() & 15) == 0 &&
			((uintptr_t)out.data_ptr() & 15) == 0, "pk: 16-byte alignment");
	}
	CUtensorMap tx;
	if (!query) pk_tmap(&tx, x.data_ptr(), (int)T, (int)K, x.stride(0), xrows);
	a.trc = trace.numel() >= (int64_t)(N / R) * CK * 16 ? reinterpret_cast<long long*>(trace.data_ptr()) : nullptr;
	a.scr = nullptr;
	if (XM == 2 && CK > 1) {
		const int64_t need = (int64_t)(N / R) * CK * (CK - 1) * (4 * NWG) * ((R / 8 / ((OBF && (R / 8) % 4 == 0) ? 4 : 1) + CK - 1) / CK) *
			((OBF && (R / 8) % 4 == 0) ? 4 : 1) * 32 * 4;
		TORCH_CHECK(query || (scratch.is_cuda() && scratch.scalar_type() == at::kFloat && scratch.numel() >= need &&
			((uintptr_t)scratch.data_ptr() & 15) == 0), "pk: scratch fp32 >= ", need, " floats");
		if (!query) a.scr = scratch.data_ptr<float>();
	}
	cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
	int64_t ret = -1;
	if (NWG == 1 && R == 64 && CK == 3 && OBF == 0 && XM == 3 && a.NS == 8) { if (query) ret = pk_occ<1,64,3,0,3,8>(a.NS); else { pk_launch<1,64,3,0,3,8>(tx, a, st); ret = 0; } }
	if (NWG == 2 && R == 64 && CK == 3 && OBF == 0 && XM == 3 && a.NS == 7) { if (query) ret = pk_occ<2,64,3,0,3,7>(a.NS); else { pk_launch<2,64,3,0,3,7>(tx, a, st); ret = 0; } }
	if (NWG == 2 && R == 72 && CK == 2 && OBF == 0 && XM == 3 && a.NS == 6) { if (query) ret = pk_occ<2,72,2,0,3,6>(a.NS); else { pk_launch<2,72,2,0,3,6>(tx, a, st); ret = 0; } }
	if (NWG == 2 && R == 72 && CK == 2 && OBF == 0 && XM == 3 && a.NS == 8) { if (query) ret = pk_occ<2,72,2,0,3,8>(a.NS); else { pk_launch<2,72,2,0,3,8>(tx, a, st); ret = 0; } }
	TORCH_CHECK(ret != -1, "pk: unsupported config ", NWG, " ", R, " ", CK, " ", OBF, " ", XM, " NS ", a.NS);
	return ret;
}
"""

PK_EXT_NAME = 'a4_pkcn_bdd56255_w1ehowx_bj2_p72'
_PK = None
_PK_PLAN = {'qkv': [(64, 64, [1, 64, 3, 8, 0, 0, 1, 3]), (65, 128, [2, 64, 3, 7, 0, 0, 1, 3])], 'pr': [(65, 128, [2, 72, 2, 6, 0, 0, 2, 3])]}
_PK_SHAPE = {'qkv': (2304, 8192), 'o': (8192, 1024), 'pr': (4608, 8192), 'unpool': (8192, 4096)}

def _pk_ext():
	global _PK
	if _PK is None:
		_PK = load_inline(name=PK_EXT_NAME, cpp_sources=PK_CPP, cuda_sources=PK_CUDA, functions=["pk_gemm"],
			extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
			verbose=False)
	return _PK

def _pk_pack(w, R):
	N, K = w.shape
	t = w.reshape(N // R, R, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
	r = torch.arange(R, device=w.device).view(R, 1)
	c = torch.arange(8, device=w.device).view(1, 8)
	idx = (c ^ (r & 7)).view(1, 1, R, 8, 1).expand(N // R, K // 64, R, 8, 8)
	return torch.gather(t, 3, idx).contiguous().view(-1)

def _pk_prepare(dense, device):
	st = {"w": {}, "cfg": {}, "none": torch.empty(0, dtype=torch.int64, device=device),
		"nonef": torch.empty(0, dtype=torch.float32, device=device)}
	for name, entries in _PK_PLAN.items():
		w = dense["pr_kq" if name == "pr" else name].to(torch.bfloat16).contiguous()
		for lo, hi, c in entries:
			if (name, c[1]) not in st["w"]:
				st["w"][(name, c[1])] = _pk_pack(w, c[1])
			st["cfg"][tuple(c)] = torch.tensor(c, dtype=torch.int64)
	return st

# Runs the custom GEMM if T and the buffer layout fit; else None.
def _pk_try(state, name, x, T):
	for lo, hi, c in _PK_PLAN.get(name, ()):
		if lo <= T <= hi and T <= 64 * c[0]:
			break
	else:
		return None
	N, K = _PK_SHAPE[name]
	if not (x.dtype == torch.bfloat16 and x.dim() == 2 and x.size(1) == K and x.stride(1) == 1 and x.stride(0) % 8 == 0
		and x.data_ptr() % 16 == 0 and x.size(0) >= T):
		return None
	pk = state["pk"]
	out = torch.empty((T, N), device=x.device, dtype=torch.bfloat16 if c[4] else torch.float32)
	_PK.pk_gemm(pk["w"][(name, c[1])], x, out, T, N, K, pk["cfg"][tuple(c)], pk["none"], pk["nonef"])
	return out

# CUTLASS GEMM for the o projection at 129 to 256 tokens, compiled when CUTLASS is found.
SWO_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#if SWO_ON
#include <cutlass/cutlass.h>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

namespace swo {
using namespace cute;

using EA = cutlass::bfloat16_t;
using LA = cutlass::layout::RowMajor;
using EB = cutlass::bfloat16_t;
using LB = cutlass::layout::ColumnMajor;
using ED = cutlass::bfloat16_t;
using LD = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _128, _64>;
using ClusterShape = Shape<_1, _1, _1>;
#if SWO_COOP
using KSched = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
using ESched = cutlass::epilogue::TmaWarpSpecializedCooperative;
#else
using KSched = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
using ESched = cutlass::epilogue::TmaWarpSpecialized;
#endif

using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
	cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, LD, 8, ED, LD, 8, ESched>::CollectiveOp;

using Main = typename cutlass::gemm::collective::CollectiveBuilder<
	cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, 8, EB, LB, 8, float, TileShape, ClusterShape,
cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
KSched>::CollectiveOp;

using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi,
cutlass::gemm::PersistentScheduler>;

using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
static int g_sms = 0, g_dev = -1;
static bool g_attr = false;

static Gemm::Arguments args_of(const at::Tensor& w, const at::Tensor& x, const at::Tensor& out) {
	const int M = (int)w.size(0), K = (int)w.size(1), N = (int)x.size(0);
	if (g_dev < 0) {
		cudaGetDevice(&g_dev);
		cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, g_dev);
	}
	auto sA = cutlass::make_cute_packed_stride(Kernel::StrideA{}, cute::make_shape(M, K, 1));
	auto sB = cutlass::make_cute_packed_stride(Kernel::StrideB{}, cute::make_shape(N, K, 1));
	auto sC = cutlass::make_cute_packed_stride(Kernel::StrideC{}, cute::make_shape(M, N, 1));
	auto sD = cutlass::make_cute_packed_stride(Kernel::StrideD{}, cute::make_shape(M, N, 1));
	Gemm::Arguments a{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
		{reinterpret_cast<const EA*>(w.data_ptr()), sA, reinterpret_cast<const EB*>(x.data_ptr()), sB},
		{{1.f, 0.f}, nullptr, sC, reinterpret_cast<ED*>(out.data_ptr()), sD}};
	a.hw_info.device_id = g_dev;
	a.hw_info.sm_count = g_sms;
	return a;
}

static void check(const at::Tensor& w, const at::Tensor& x, const at::Tensor& out) {
	TORCH_CHECK(w.scalar_type() == at::kBFloat16 && x.scalar_type() == at::kBFloat16 &&
		out.scalar_type() == at::kBFloat16, "swo: bf16 operands");
	TORCH_CHECK(w.is_contiguous() && x.is_contiguous() && out.is_contiguous(), "swo: contiguous operands");
	TORCH_CHECK(x.size(1) == w.size(1) && out.size(0) == x.size(0) && out.size(1) == w.size(0), "swo: shapes");
	TORCH_CHECK(((reinterpret_cast<uintptr_t>(w.data_ptr()) | reinterpret_cast<uintptr_t>(x.data_ptr()) |
		reinterpret_cast<uintptr_t>(out.data_ptr())) & 15) == 0 && w.size(1) % 8 == 0 && w.size(0) % 8 == 0,
		"swo: 16-B alignment");
}

}

int64_t swo_ws(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
	swo::check(w, x, out);
	auto a = swo::args_of(w, x, out);
	TORCH_CHECK(swo::Gemm::can_implement(a) == cutlass::Status::kSuccess, "swo: cannot implement");
	return (int64_t)swo::Gemm::get_workspace_size(a);
}

void swo_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, int64_t pdl) {
	swo::check(w, x, out);
	auto a = swo::args_of(w, x, out);
	TORCH_CHECK((size_t)(ws.numel() * ws.element_size()) >= swo::Gemm::get_workspace_size(a), "swo: workspace");
	cudaStream_t st = at::cuda::getCurrentCUDAStream();
	if (!swo::g_attr) {
		const cudaError_t e = cudaFuncSetAttribute(cutlass::device_kernel<swo::Kernel>,
			cudaFuncAttributeMaxDynamicSharedMemorySize,
			(int)swo::Kernel::SharedStorageSize);
		TORCH_CHECK(e == cudaSuccess, "swo: smem attribute");
		swo::g_attr = true;
	}
	TORCH_CHECK(swo::Kernel::initialize_workspace(a, ws.data_ptr(), st, nullptr) == cutlass::Status::kSuccess,
		"swo: workspace init");
	auto params = swo::Kernel::to_underlying_arguments(a, ws.data_ptr());
	TORCH_CHECK(swo::Gemm::run(params, st, nullptr, pdl != 0) == cutlass::Status::kSuccess, "swo: run");
}

#else
int64_t swo_ws(torch::Tensor w, torch::Tensor x, torch::Tensor out) { return -1; }

void swo_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, int64_t pdl) {
	TORCH_CHECK(false, "swo: built without CUTLASS");
}

#endif
"""

SWO_CPP_SRC = r"""
int64_t swo_ws(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void swo_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, int64_t pdl);
"""

_SWO_ERR = None
_SWO_COOP = 1

# Finds the CUTLASS headers in the installed flashinfer package.
def _swo_inc():
	global _SWO_ERR
	try:
		import importlib.util
		from pathlib import Path
		spec = importlib.util.find_spec("flashinfer")
		if spec is None or not spec.submodule_search_locations:
			raise RuntimeError("flashinfer not installed")
		root = Path(list(spec.submodule_search_locations)[0]) / "data" / "cutlass"
		inc = [str(root / "include"), str(root / "tools" / "util" / "include")]
		if not all(Path(d).is_dir() for d in inc):
			raise RuntimeError("CUTLASS headers missing under " + str(root))
		if torch.cuda.get_device_capability()[0] != 9:
			raise RuntimeError("sm_90 only")
		return inc
	except Exception as e:
		_SWO_ERR = "%s: %s" % (type(e).__name__, str(e)[:300])
		return []

def _swo_prepare(state, device):
	state["swo"] = None
	ext = _t256ltp_ext()
	w = state["dense"]["o"]
	try:
		g = torch.Generator(device=device)
		g.manual_seed(1234)
		ws = None
		for T in (256, 200, 129):
			x = (torch.randn((T, w.size(1)), generator=g, device=device) * 0.5).to(torch.bfloat16)
			out = torch.empty((T, w.size(0)), dtype=torch.bfloat16, device=device)
			need = int(ext.swo_ws(w, x, out))
			if need < 0:
				raise RuntimeError("built without CUTLASS (%s)" % _SWO_ERR)
			if ws is None or ws.numel() < max(need, 256):
				ws = torch.zeros(max(need, 256), dtype=torch.uint8, device=device)
			ext.swo_gemm(w, x, out, ws, 0)
			ref = torch.mm(x, w.t())
			rel = ((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)).item()
			if not rel <= 1e-2:
				raise RuntimeError("self-test T %d rel %.3g" % (T, rel))
		torch.cuda.synchronize()
		state["swo"] = (ext, ws)
		print("SWO cutlass o: on (coop %d)" % _SWO_COOP, flush=True)
	except Exception as e:
		print("SWO cutlass o: off (%s: %s)" % (type(e).__name__, str(e)[:300]), flush=True)

def _swo_o(state, attn, w, T, pdl):
	s = state.get("swo")
	if s is None or not (128 < T <= 256) or not attn.is_contiguous() or attn.dtype != torch.bfloat16:
		y = _cu_mm(state, "o", attn, w, T, pdl)
		return y if y is not None else _ltp_mm(state, "o", attn, w, T)
	out = torch.empty((T, w.size(0)), dtype=torch.bfloat16, device=attn.device)
	s[0].swo_gemm(w, attn, out, s[1], 1 if pdl else 0)
	return out

# CUTLASS GEMMs for the shapes listed in _CU_ROUTE.
CU_CUDA_SRC = r"""
#if SWO_ON

namespace cug {
using namespace cute;

template <class TS, class CS, class KS, int CARVE, int MODE, int STG>
struct MainSel {
	using type = typename cutlass::gemm::collective::CollectiveBuilder<
		cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, cutlass::bfloat16_t, cutlass::layout::RowMajor, 8,
	cutlass::bfloat16_t, cutlass::layout::ColumnMajor, 8, float, TS, CS,
	cute::conditional_t<STG == 0, cutlass::gemm::collective::StageCountAutoCarveout<CARVE>,
	cutlass::gemm::collective::StageCount<STG>>, KS>::CollectiveOp;
};

template <class TS, class CS, class KS, int CARVE, int STG>
struct MainSel<TS, CS, KS, CARVE, 1, STG> {
	static constexpr int TM = size<0>(TS{}), TN = size<1>(TS{}), TK = size<2>(TS{});
	static_assert(TK % 128 == 0, "cu: odd N needs K tile 128");
	using Mma = decltype(make_tiled_mma(GMMA::ss_op_selector<cutlass::bfloat16_t, cutlass::bfloat16_t, float, TS,
		GMMA::Major::K, GMMA::Major::K>(), cute::conditional_t<cute::is_same_v<KS,
		cutlass::gemm::KernelTmaWarpSpecializedCooperative>, Layout<Shape<_2, _1, _1>>, Layout<Shape<_1, _1, _1>>>{}));
	using AtomA = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, cutlass::bfloat16_t,
		Int<TM>, Int<TK>>());
	using AtomB = ComposedLayout<Swizzle<3, 4, 3>, smem_ptr_flag_bits<16>,
	Layout<Shape<_8, Shape<_64, Int<TK / 64>>>, Stride<_64, Stride<_1, _512>>>>;
	static constexpr int ST0 = (232448 - CARVE - 2048) / (2 * (TM + TN) * TK + 16);
	static constexpr int ST = STG == 0 || STG > ST0 ? ST0 : STG;
	using type = cutlass::gemm::collective::CollectiveMma<
		cutlass::gemm::MainloopSm90TmaGmmaWarpSpecialized<ST, CS, KS>, TS,
	cutlass::bfloat16_t, cutlass::detail::TagToStrideA_t<cutlass::layout::RowMajor>,
	cutlass::bfloat16_t, cutlass::detail::TagToStrideB_t<cutlass::layout::ColumnMajor>, Mma,
	decltype(cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom(shape<1>(CS{}))), AtomA, void,
	cute::identity, decltype(cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom(shape<0>(CS{}))),
	AtomB, void, cute::identity>;
};

template <class Base, int PF, int WOP, int NS>
struct PfMain : Base {
	template <class PS>
	CUTLASS_DEVICE auto load_init(PS const& ps, typename Base::Params const& p) const {
		auto r = Base::load_init(ps, p);
		if (threadIdx.x == 0) {
			auto gW = get<WOP>(r);
			auto const& tma = [&]() -> auto const& { if constexpr (WOP == 0) return p.tma_load_a; else return p.tma_load_b; }();
			const int nt = size<2>(gW), kt = size<3>(gW);
			const int P = kt < PF ? kt : PF;
			const int G = gridDim.x * gridDim.y * gridDim.z;
			const int cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
			for (int j = cta; j < nt * P; j += G) {
				const int t = j % nt, k = j / nt;
				CUTLASS_PRAGMA_UNROLL
					for (int sl = 0; sl < NS; ++sl) {
					Tensor tg = tma.get_slice(sl).partition_S(gW(_, _, t, _, 0));
					prefetch(tma, tg(_, _, _, k));
				}
			}
		}
		return r;
	}
};

template <int SW, int TM, int TN, int TK, int CM, int CN, int SC, int F3, int PF, int STG>
struct G {
	static constexpr int SWAP = SW, F32 = F3;
	using EA = cutlass::bfloat16_t;
	using ED = cute::conditional_t<F3 != 0, float, cutlass::bfloat16_t>;
	using LD = cute::conditional_t<SW != 0, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
	using TS = Shape<Int<TM>, Int<TN>, Int<TK>>;
	using CS = Shape<Int<CM>, Int<CN>, _1>;
	using KS = cute::conditional_t<SC == 0, cutlass::gemm::KernelTmaWarpSpecialized,
	cute::conditional_t<SC == 1, cutlass::gemm::KernelTmaWarpSpecializedCooperative,
	cutlass::gemm::KernelTmaWarpSpecializedPingpong>>;
	using ES = cute::conditional_t<(F3 != 0 && SW == 0), cutlass::epilogue::NoSmemWarpSpecialized,
	cute::conditional_t<SC == 1, cutlass::epilogue::TmaWarpSpecializedCooperative,
	cutlass::epilogue::TmaWarpSpecialized>>;
	using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
		cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TS, CS, cutlass::epilogue::collective::EpilogueTileAuto,
	float, float, void, LD, 16 / (int)sizeof(ED), ED, LD, 16 / (int)sizeof(ED), ES>::CollectiveOp;
	using Main0 = typename MainSel<TS, CS, KS, static_cast<int>(sizeof(typename Epi::SharedStorage)),
	(SW == 0 && (TN / 8) % 2 == 1) ? 1 : 0, STG>::type;
	using Main = cute::conditional_t<PF == 0, Main0, PfMain<Main0, PF, SW == 0 ? 1 : 0, SW == 0 ? CM : CN>>;
	using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi,
	cute::conditional_t<SC == 0, void, cutlass::gemm::PersistentScheduler>>;
	using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
	static_assert(Kernel::SharedStorageSize <= 232448, "cu: smem");
};

static int g_sms = 0, g_dev = -1;

template <class C>
static typename C::Gemm::Arguments args_of(const at::Tensor& w, const at::Tensor& x, const at::Tensor& out) {
	using K = typename C::Kernel;
	const int NW = (int)w.size(0), KD = (int)w.size(1), T = (int)x.size(0);
	const int M = C::SWAP ? NW : T, N = C::SWAP ? T : NW;
	if (g_dev < 0) {
		cudaGetDevice(&g_dev);
		cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, g_dev);
	}
	auto sA = cutlass::make_cute_packed_stride(typename K::StrideA{}, cute::make_shape(M, KD, 1));
	auto sB = cutlass::make_cute_packed_stride(typename K::StrideB{}, cute::make_shape(N, KD, 1));
	auto sC = cutlass::make_cute_packed_stride(typename K::StrideC{}, cute::make_shape(M, N, 1));
	auto sD = cutlass::make_cute_packed_stride(typename K::StrideD{}, cute::make_shape(M, N, 1));
	const auto* pw = reinterpret_cast<const typename C::EA*>(w.data_ptr());
	const auto* px = reinterpret_cast<const typename C::EA*>(x.data_ptr());
	typename C::Gemm::Arguments a{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, KD, 1},
		{C::SWAP ? pw : px, sA, C::SWAP ? px : pw, sB},
		{{1.f, 0.f}, nullptr, sC, reinterpret_cast<typename C::ED*>(out.data_ptr()), sD}};
	a.hw_info.device_id = g_dev;
	a.hw_info.sm_count = g_sms;
	return a;
}

template <class C>
static int64_t ws_of(const at::Tensor& w, const at::Tensor& x, const at::Tensor& out) {
	TORCH_CHECK(out.scalar_type() == (C::F32 ? at::kFloat : at::kBFloat16), "cu: out dtype");
	auto a = args_of<C>(w, x, out);
	if (C::Gemm::can_implement(a) != cutlass::Status::kSuccess) return -2;
	return (int64_t)C::Gemm::get_workspace_size(a);
}

template <class C>
static void run_of(const at::Tensor& w, const at::Tensor& x, const at::Tensor& out, const at::Tensor& ws, int64_t pdl) {
	static bool attr = false;
	auto a = args_of<C>(w, x, out);
	cudaStream_t st = at::cuda::getCurrentCUDAStream();
	if (!attr) {
		const cudaError_t e = cudaFuncSetAttribute(cutlass::device_kernel<typename C::Kernel>,
			cudaFuncAttributeMaxDynamicSharedMemorySize,
			(int)C::Kernel::SharedStorageSize);
		TORCH_CHECK(e == cudaSuccess, "cu: smem attribute");
		attr = true;
	}
	auto params = C::Kernel::to_underlying_arguments(a, ws.data_ptr());
	TORCH_CHECK(C::Gemm::run(params, st, nullptr, pdl != 0) == cutlass::Status::kSuccess, "cu: run");
}

static void check(const at::Tensor& w, const at::Tensor& x, const at::Tensor& out) {
	TORCH_CHECK(w.scalar_type() == at::kBFloat16 && x.scalar_type() == at::kBFloat16, "cu: bf16 operands");
	TORCH_CHECK(w.is_contiguous() && x.is_contiguous() && out.is_contiguous(), "cu: contiguous operands");
	TORCH_CHECK(x.size(1) == w.size(1) && out.size(0) == x.size(0) && out.size(1) == w.size(0), "cu: shapes");
	TORCH_CHECK(((reinterpret_cast<uintptr_t>(w.data_ptr()) | reinterpret_cast<uintptr_t>(x.data_ptr()) |
		reinterpret_cast<uintptr_t>(out.data_ptr())) & 15) == 0 && w.size(1) % 8 == 0 && w.size(0) % 8 == 0,
		"cu: 16-B alignment");
}

}
using CU0 = cug::G<0, 64, 128, 64, 2, 1, 0, 0, 0, 0>;
using CU1 = cug::G<1, 64, 128, 64, 1, 1, 0, 0, 0, 0>;
using CU2 = cug::G<1, 64, 32, 64, 1, 1, 0, 1, 0, 0>;

int64_t cu_ws(int64_t id, torch::Tensor w, torch::Tensor x, torch::Tensor out) {
	cug::check(w, x, out);
	switch (id) {
		case 0: return cug::ws_of<CU0>(w, x, out);
		case 1: return cug::ws_of<CU1>(w, x, out);
		case 2: return cug::ws_of<CU2>(w, x, out);
	}
	return -1;
}

int64_t cu_smem(int64_t id) {
	switch (id) {
		case 0: return (int64_t)CU0::Kernel::SharedStorageSize;
		case 1: return (int64_t)CU1::Kernel::SharedStorageSize;
		case 2: return (int64_t)CU2::Kernel::SharedStorageSize;
	}
	return -1;
}

void cu_run(int64_t id, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, int64_t pdl) {
	switch (id) {
		case 0: cug::run_of<CU0>(w, x, out, ws, pdl); return;
		case 1: cug::run_of<CU1>(w, x, out, ws, pdl); return;
		case 2: cug::run_of<CU2>(w, x, out, ws, pdl); return;
	}
	TORCH_CHECK(false, "cu: id");
}

#else
int64_t cu_ws(int64_t id, torch::Tensor w, torch::Tensor x, torch::Tensor out) { return -1; }
int64_t cu_smem(int64_t id) { return -1; }

void cu_run(int64_t id, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, int64_t pdl) {
	TORCH_CHECK(false, "cu: built without CUTLASS");
}

#endif
"""

CU_CPP_SRC = r"""
int64_t cu_ws(int64_t id, torch::Tensor w, torch::Tensor x, torch::Tensor out);
int64_t cu_smem(int64_t id);
void cu_run(int64_t id, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, int64_t pdl);
"""

_CU_NAMES = ['un128c', 'o128b', 'o32q0']
_CU_ROUTE = {('unpool', 128): (0, 1, 0), ('o', 128): (1, 1, 0), ('o', 32): (2, 1, 1)}

def _cu_prepare(state, device):
	state["cu"] = {}
	if not _CU_ROUTE:
		return
	ext = _t256ltp_ext()
	on, off = [], []
	for (name, b), (cid, pdl, f32) in sorted(_CU_ROUTE.items()):
		w = _kq_pr(state, b) if name == "pr" else state["dense"][name]
		try:
			g = torch.Generator(device=device)
			g.manual_seed(4321)
			for T in {32: (32, 24, 17), 128: (128, 91, 65)}.get(b, (b, 200, 129)):
				x = (torch.randn((T, w.size(1)), generator=g, device=device) * 0.5).to(torch.bfloat16)
				out = torch.empty((T, w.size(0)), dtype=torch.float32 if f32 else torch.bfloat16, device=device)
				n = int(ext.cu_ws(cid, w, x, out))
				if n != 0:
					raise RuntimeError("workspace %d" % n)
				ext.cu_run(cid, w, x, out, state["cu_ws"], 0)
				ref = torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else torch.mm(x, w.t())
				rel = ((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)).item()
				if not rel <= (1e-4 if f32 else 1e-2):
					raise RuntimeError("self-test T %d rel %.3g" % (T, rel))
			torch.cuda.synchronize()
			state["cu"][(name, b)] = (cid, pdl, f32)
			on.append("%s%d:%s(%dB)" % (name, b, _CU_NAMES[cid], int(ext.cu_smem(cid))))
		except Exception as e:
			off.append("%s%d (%s: %s)" % (name, b, type(e).__name__, str(e)[:200]))
	print("CU cutlass routes: on [%s] off [%s]" % (" ".join(on), "; ".join(off)), flush=True)

def _cu_mm(state, name, x, w, T, site=None):
	r = state.get("cu")
	if not r:
		return None
	b = 32 if 17 <= T <= 32 else 128 if 64 <= T <= 128 else 256 if 128 < T <= 256 else 0
	c = r.get((name, b))
	if (c is None or not x.is_contiguous() or x.dtype != torch.bfloat16 or x.size(0) != T or x.data_ptr() % 16
		or not w.is_contiguous() or w.data_ptr() % 16):
		return None
	out = torch.empty((T, w.size(0)), device=x.device, dtype=torch.float32 if c[2] else torch.bfloat16)
	if (c[1] == 2 and not site) or (c[1] == 3 and site):
		return None
	_T256LTP.cu_run(c[0], w, x, out, state["cu_ws"], 1 if c[1] else 0)
	return out

def _pk_or_ltp(state, name, x, w, T):
	y = _pk_try(state, name, x, T)
	return y if y is not None else _ltp_mm(state, name, x, w, T)

# Builds every extension in parallel.
def _build_all():
	import concurrent.futures
	fns = (_t2w_ext, _proj_ext, _proj_fast_ext, _proj_q8_ext, _ext, _moe_ext, _ATTN3_EXT, _k1_ext, _t256_ext, _t256ltp_ext, _pk_ext, _att7)
	with concurrent.futures.ThreadPoolExecutor(max_workers=len(fns)) as ex:
		for f in [ex.submit(fn) for fn in fns]:
			f.result()

# Packs all weights, builds the extensions, returns the state kernel_fn reads.
def prepare(weights):
	_build_all()
	device = weights["qkv_gate"].device
	router = weights["router"].float().contiguous()
	hi = router.to(torch.bfloat16)
	lo = (router - hi.float()).to(torch.bfloat16)
	rt = torch.cat([hi, lo], 0).contiguous()
	pool = weights["pooler"].to(torch.bfloat16).contiguous()
	unpool_slice = weights["unpooler"][:UNPOOL_SLICE].contiguous()
	a1, b1 = _coefficients(weights["attn_residual_gate"])
	a2, b2 = _coefficients(weights["ffn_residual_gate"])
	dense = {"qkv": weights["qkv_gate"].contiguous(), "o": weights["o"].contiguous(), "pool": pool, "rt": rt,
		"unpool": weights["unpooler"].contiguous()}
	frags = {
		"qkv": _frag_layout(dense["qkv"], *GEMV_CFG["qkv"][:2]),
		"o": _frag_layout(dense["o"], *GEMV_CFG["o"][:2]),
		"pool": _frag_layout(pool, *GEMV_CFG["pool"][:2]),
		"rt": _frag_layout(rt, *GEMV_CFG["rt"][:2]),
		"unpool": _frag_layout(unpool_slice, *GEMV_CFG["unpool"][:2]),
	}
	f32 = dict(device=device, dtype=torch.float32)
	proj = {}
	rcfg = dict(RT=2, KU=16, CS=1, GS=8, NC=8, UPS=2, NS=4)
	rnrt = N_EXPERTS // 16
	hilo_units = pack_hilo(router).reshape(rnrt, HIDDEN // 64, 4096)
	gsk_rt = hilo_units.contiguous()
	proj["router"] = dict(w=region_pack(hilo_units, rcfg["RT"], rcfg["KU"], rcfg["GS"], rnrt),
		exc_ptr=torch.zeros(rnrt * rcfg["GS"] + 1, dtype=torch.int32, device=device),
		exc=torch.zeros((1, 4), dtype=torch.int32, device=device), scale=1.0, n=N_EXPERTS,
		k=HIDDEN, cfg=rcfg, ws=torch.zeros(64 * N_EXPERTS, dtype=torch.float32, device=device),
		cnt=torch.zeros(rnrt + 1, dtype=torch.int32, device=device), fmt=FMT_HILO)
	dense["pr_kq"] = torch.cat([pool[_kq_pi(device)], rt], 0).contiguous()
	for name, key, w in (("qkv", "qkv_gate", dense["qkv"]), ("pool", "pooler", pool), ("unpool", "unpooler", dense["unpool"]),
		("o", "o", dense["o"])):
		c12 = pack_c12(w)
		if c12 is None or not _c12_check(w, c12):
			continue
		nexc = int(c12["exc_ptr"][-1].item())
		for b in (1, 8, 16, 32):
			cfg = ACCUM_CFG.get((key, b))
			if cfg is not None:
				P = proj_prepare(w, cfg, c12)
				if P is not None and _region_exc_check(P, nexc) and _exc_cap_ok(P["exc_ptr"]):
					proj[(name, b)] = P
	for _k in _PROJ_DROP:
		proj.pop(_k, None)
	for _nm, _on in (("pool", _T2W_RR_POOL), ("unpool", _T2W_RR_UNPOOL)):
		_P = proj.get((_nm, 32))
		if _on and _P is not None:
			_c = _P["cfg"]
			_st = _c["RT"] * 1536
			_nc = _P["w"].numel() // (_c["KU"] * _st)
			assert _nc * _c["KU"] * _st == _P["w"].numel()
			_P["w_rr"] = _P["w"].view(_nc, _c["KU"], _st).permute(1, 0, 2).contiguous().view(-1)
	rows = {}
	state = {
		"gsk_rt": gsk_rt,
		"rows": rows,
		"proj": proj,
		"acc32_qkv": torch.zeros((32, QKV), **f32),
		"acc32_pool": torch.zeros((32, D_EXPERT), **f32),
		"acc32_u": torch.zeros((32, HIDDEN), **f32),
		"acc32_rt": torch.zeros((32, N_EXPERTS), **f32),
		"dense": dense,
		"frags": frags,
		"inv_freq": (1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous(),
		"router_bias": weights["router_bias"].float().contiguous(),
		"pre_ffn_g": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
		"pre_expert_g": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
		"pre_expert_g_kq": (1.0 + weights["pre_expert_norm"].float())[_kq_pi(device)].contiguous(),
		"kq_ipi": torch.argsort(_kq_pi(device)).contiguous(),
		"post_expert_g": (1.0 + weights["post_expert_norm"].float()).contiguous(),
		"post_ffn_g": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
		"next_attn_g": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
		"alpha1": a1, "beta1": b1, "alpha2": a2, "beta2": b2,
		"acc_qkv": torch.zeros((SMALL_T, QKV), **f32),
		"acc_o": torch.zeros((SMALL_T, HIDDEN), **f32),
		"acc_o32": torch.zeros((32, HIDDEN), **f32),
		"acc_pool": torch.zeros((SMALL_T, D_EXPERT), **f32),
		"acc_rt": torch.zeros((SMALL_T, 2 * N_EXPERTS), **f32),
		"acc_rt32": torch.zeros((SMALL_T, N_EXPERTS), **f32),
		"h32": torch.zeros((SMALL_T, HIDDEN), **f32),
		"router32": router,
		"side_stream": torch.cuda.Stream(device),
		"empty_f": torch.empty(0, device=device, dtype=torch.float32),
		"empty_i": torch.empty(0, device=device, dtype=torch.int32),
		"tk_flag": torch.zeros(2, device=device, dtype=torch.int32),
		"acc_u": torch.zeros((SMALL_T, UNPOOL_SLICE), **f32),
		"moe": prepare_experts(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"],
			weights["w2_sf"], weights["w2_gs"], weights["post_expert_norm"]),
	}
	_mrl_prepare(state, weights)
	state["pk"] = _pk_prepare(dense, device)
	_EXT.set_big_min(min(_BIG_MIN, _BND_MIN) | (_BND_TMA << 24) | (_FFN_MIN << 32))
	state["pf_o"] = {}
	if _PF_FRAC > 0:
		for b in (1, 8):
			if ("pool", b) not in proj:
				continue
			Pp = proj[("pool", b)]
			c = Pp["cfg"]
			nrt = (Pp["n"] + 15) // 16
			nreg = ((nrt + c["RT"] - 1) // c["RT"]) * (c["CS"] if c["CS"] > 1 else c["GS"])
			chunks = []
			fr = state["router32"]
			base, tot = fr.data_ptr(), fr.numel() * fr.element_size()
			chunks += [(base + o, min(32768, tot - o)) for o in range(0, tot, 32768)]
			wbuf = Pp["w"]
			rb = wbuf.numel() * wbuf.element_size() // nreg
			take = (int(rb * _PF_FRAC) // 16) * 16
			for r in range(nreg):
				base = wbuf.data_ptr() + r * rb
				chunks += [(base + o, min(32768, take - o)) for o in range(0, take, 32768)]
			state["pf_o"][b] = (torch.tensor(chunks, dtype=torch.int64, device=device), len(chunks))
	state["k1"] = k1_prepare(weights) if _K1_ON else None
	state["ltp"] = _ltp_prepare(device)
	state["ltp_ok"] = {}
	state["ltp_ws"] = torch.empty(_LTP_WS, dtype=torch.uint8, device=device)
	_swo_prepare(state, device)
	state["cu_ws"] = torch.zeros(256, dtype=torch.uint8, device=device)
	_cu_prepare(state, device)
	_workspace7(1 << 16, device)
	_cluster_bufs7(1, 8, device)
	_inv_freq7(0.0, device)
	_inv_freq7(ROPE_THETA, device)
	torch.cuda.synchronize()
	return state

def _gemv(state, name, x, acc, T, n, k, gate=None, mode=0, prefetch=0, zero_buf=None, zero_n=0):
	rg, ks, u = GEMV_CFG[name]
	_EXT.gemv(state["frags"][name], x, x if gate is None else gate, acc, acc if zero_buf is None else zero_buf,
		zero_n, T, n, k, rg, ks, u, mode, prefetch)

_QKV_SMALL = "proj"
_POOL_SMALL = "proj"
_UNPOOL_PROJ_MAX = 32
_BIG_MIN = 64
_BND_TMA = 1
_BND_MIN = 9
_FFN_MIN = 17
_BF16_OUT = 1
_PF_FRAC = 0.15
_QKV1_LP = 1
_QKV1_T2 = 1
_QKV1_PD = 553648147
_MOE_FUSED_SMALL = 0
_MOE_PDL = 8
_GSK_RT = 1
_GSK_CFG = {16: (4, 1), 32: (2, 0)}
_GSK_EVF = 1
_GEMV_O32 = 1
_PROJ_DROP = ()
_T2_PRE = {('pool', 32): 1, ('unpool', 16): 5, ('unpool', 32): 4}
_T2_EVF = {('pool', 16): 262144, ('pool', 32): 262144, ('unpool', 16): 262144, ('unpool', 32): 262144, ('qkv', 16): 262144, ('qkv', 32): 262144, ('router', 16): 262144, ('router', 32): 262144, ('o', 16): 262144}
_T2_EX = {('qkv', 8): 536870912, ('qkv', 16): 536870912, ('qkv', 32): 536870912}
_T2_QW = {('qkv', 8): 1, ('qkv', 16): 1, ('qkv', 32): 1}
_T2_QE = {('qkv', 8): 16777216, ('qkv', 16): 16777216, ('qkv', 32): 16777216}
# Attention kernel and launcher from github.com/vjeux/okc-2026 (muse_decode_layer.py, Apache License 2.0), modified.
# Attention kernel for L = 1 or 8 used by the shapes in VJ_SEL.
ATT7_CUDA_SRC = r"""
#define OKC_STRAW 1024
#define OKC_STISS 1
#define OKC_STOVF 0
#define OKC_STSH 16
#define OKC_STTMIN 19
#define OKC_STSL0 2
#define OKC_STSRT 18000
#define OKC_STMIN 32
#define TLVQ 1
#define OKC_UNR8 1
#define AF_PG 1
#define AF_PGW 0
#define AF_PGS 0
#define AF_PGH 1
#define AF_PL 0
#define AF_ZS 1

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
#define OKC_SETMAXNREG 1
#define OKC_PREGS 0
#define OKC_TMAPG 1
#define OKC_XHALFPV 0
#define OKC_XNOWAIT 0
#define OKC_MRGDBG 0
#define OKC_MERGE2 1
#define OKC_MERGE3 1
#define OKC_IDXFIRST 1
#define OKC_MAGICDIV 1
#define OKC_SC1 1
#define OKC_PDLLATE 0
#define OKC_QP16 1
#define OKC_ONENEW 1
#define OKC_SC8 1
#define OKC_PINDIV 1
#define OKC_ONEPRED 1
#define OKC_LATETID 1
#define OKC_PFAST 1
#define OKC_PGCONT 0
#define OKC_TMAPG8 0
#define OKC_ST8F 4
#define OKC_COOP 1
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
#define OKC_PV8SYNC 0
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
#define OKC_W0SPECTEST 0
#define OKC_DBGON 0
#define OKC_BALPART 0
#define OKC_CONT 0
#define OKC_DYN 0
#define OKC_TQ 1
#define OKC_TQF 80
#define OKC_TQC 2
#define OKC_TQMIN 8192
#define OKC_TQLA 9
#define OKC_FINWARM 0
#define OKC_PVW1 1
#define OKC_NOXCH1 0
#define OKC_PVSPLIT 1
#define OKC_QKZ 0
#define OKC_INV2 1
#define OKC_OZF 1
#define OKC_XP_ARRALL 1
#define OKC_XP_MASKRO 0
#define OKC_XP_NOMASK 0
#define OKC_IRANGE 0
#define OKC_PATCHNI 1
#define OKC_DSHFL 1
#define OKC_PARITY 1
#define OKC_SENSE2 0
#define OKC_UNRN 1
#define OKC_ADDRN 1
#define OKC_OFF32 1
#define OKC_RED4 1
#define OKC_SWAPHALF 0
#define OKC_LATESYNC 1
#define OKC_LATESYNCN 1
#define OKC_QKFIRST 1
#define OKC_FPART 1
#define OKC_EARLYBAR 1
#define OKC_PTPF 1
#define OKC_FPRO 0
#define FPRO_STAMP(k) do { if (OKC_FPRO && p.dbg) { long long* _dp = p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k); if (*_dp == 0) *_dp = gtime(); } } while (0)
#define OKC_COOPGUARD 1
__device__ __noinline__ void spin_fail() { __trap(); }

#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK do { if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); } while (0)
#define OKC_ST1F 3
#define OKC_STN 3
#define OKC_UWARP 1
#define OKC_INEW 0
#define OKC_ADDR 1
#define OKC_STSM 0
#define OKC_STSMPR 1
#define OKC_TCHUNK 1
#define OKC_EXPPOLY 0
#define OKC_EXH8 0
#define AT_HX 1
#define AT_HXH 3
#define AT_HXN 1
#define AT_STSM8 0
#define OKC_NOSYNC0 1
#define OKC_LAZYMAX 1
#define OKC_SENSE 0
#define OKC_WSPLIT 500
#define OKC_F2 0
#define OKC_S2 0
#define OKC_PTR 0
#define OKC_PTRD 2
#define OKC_XP_NOTR 0
#define OKC_XP_NOFENCE 0
#define OKC_XP_NOEXP 0
#define OKC_CLDBG 0
#define OKC_SPINDBG 0
#define AT_QT 1
#define AT_QTS 1.f
#define AT_QTON(L_, F_) (AT_QT && (L_) == 8 && OKC_SM90 && OKC_Q8RAW && PV8ON && OKC_QSS && (!(F_) || OKC_PV8FLAT))
#define AT_QTOFFM 11
#define AT_QTK(L_, F_, M_) (AT_QTON(L_, F_) && ((M_) & 15) != AT_QTOFFM)
#define AF_HS 1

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
	static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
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
	const float* qkv;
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
	CUtensorMap tk, tv;
	CUtensorMap tpt;
	int st_n, st_capb;
};

__device__ __forceinline__ int tq_pool(int n) {
	return n >= OKC_TQMIN ? (int)(((long long)n * OKC_TQF) / (1000LL * TILE)) : 0;
}

__device__ __forceinline__ bool tq_gate(const Params& p) {
	return p.window == 0 && !p.coop && p.nc == 1 && p.B * (p.Hkv >> 1) <= 1024;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
	return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ uint32_t bf2_rn(float x, float y) {
	const __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
	return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 q8f(const float* s) {
	const float4 u = *reinterpret_cast<const float4*>(s), w = *reinterpret_cast<const float4*>(s + 4);
	return make_uint4(bf2_rn(u.x, u.y), bf2_rn(u.z, u.w), bf2_rn(w.x, w.y), bf2_rn(w.z, w.w));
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

__device__ __forceinline__ void mbar_init(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}

__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
#endif
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	for (int spin = 0; spin < (1 << 16); ++spin) {
		uint32_t ok;
		asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n"
			: "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
		if (ok) break;
	}
#endif
}

__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
#endif
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}

__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
		::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}

__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
		::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
}

__device__ __forceinline__ void tma_load_1d(void* dst, const CUtensorMap* map, int c0, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];\n"
		::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(smem_u32(bar)) : "memory");
#endif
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

__device__ __forceinline__ void tma_row(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
		::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
#endif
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

__device__ __forceinline__ uint32_t hx_h2(float x) {
	uint16_t h;
	asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
	return (uint32_t)h * 0x10001u;
}

__device__ __forceinline__ float hx_lo(uint32_t v) {
	float f;
	asm("{\n.reg .b16 l, u;\nmov.b32 {l, u}, %1;\ncvt.f32.f16 %0, l;\n}" : "=f"(f) : "r"(v));
	return f;
}

__device__ __forceinline__ float hx_hi(uint32_t v) {
	float f;
	asm("{\n.reg .b16 l, u;\nmov.b32 {l, u}, %1;\ncvt.f32.f16 %0, u;\n}" : "=f"(f) : "r"(v));
	return f;
}

__device__ __forceinline__ uint32_t hx_max2(uint32_t a, uint32_t b) {
	uint32_t d;
	asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
	return d;
}

__constant__ uint32_t at_hxk_c = 0x9A009A00u;

template <int HX>
__device__ __forceinline__ uint32_t hx_pk4(uint32_t a, uint32_t b, uint32_t sa, uint32_t sb, uint32_t k) {
	constexpr uint32_t TOP = 0x007F007Fu;
	uint32_t t0, t1;
	asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(t0) : "r"(a), "r"(sa), "r"(sb));
	asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(t1) : "r"(b), "r"(sa), "r"(sb));
	return prmt(__viaddmin_s16x2_relu(t0, k, TOP), __viaddmin_s16x2_relu(t1, k, TOP), 0x6420u);
}

template <int HX>
__device__ __forceinline__ float hx_q(float m) {
	constexpr float M = 8.f;
	constexpr float C = 1592.f;
	const float D = rintf(m * M) - M * (float)AT_HXH;
	uint16_t h;
	asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(C - D));
	float b;
	asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(h));
	return (C - b) * (1.f / M);
}

template <int HX>
__device__ __forceinline__ uint32_t hx_b(float d) {
	return hx_h2(1592.f - 8.f * d);
}

__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
	uint32_t d;
	asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
	return d;
}

__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
	uint32_t d;
	asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
	return d;
#else
	const uint32_t h = prmt(x, 0u, 0x7170);
	const uint32_t bits = ((h & 0x007f007fu) << 7) | ((h & 0x00800080u) << 8);
	__half2 v = *reinterpret_cast<const __half2*>(&bits);
	v = __hmul2(v, __floats2half2_rn(256.f, 256.f));
	return *reinterpret_cast<uint32_t*>(&v);
#endif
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

__device__ __forceinline__ void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
	uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
	asm volatile(
		"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
		"{%0,%1,%2,%3};\n"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
	mma_f16(c, cvt2(a0), cvt2(a1), cvt2(a0 >> 16), cvt2(a1 >> 16), cvt2(b0), cvt2(b0 >> 16));
	mma_f16(c, cvt2(a2), cvt2(a3), cvt2(a2 >> 16), cvt2(a3 >> 16), cvt2(b1), cvt2(b1 >> 16));
#endif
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

__device__ __forceinline__ uint64_t el_pol() {
	uint64_t pol;
	asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
	return pol;
}

__device__ __forceinline__ void red_f32(float* a, float x) {
	asm volatile("red.global.add.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(a), "f"(x), "l"(el_pol()) : "memory");
}

__device__ __forceinline__ void st_el_f4(float* a, float4 v) {
	asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(el_pol()) : "memory");
}

__device__ __forceinline__ void st_el_f1(float* a, float v) {
	asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(a), "f"(v), "l"(el_pol()) : "memory");
}

__device__ __forceinline__ void st_el_u4(void* a, uint4 v) {
	asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(el_pol()) : "memory");
}

__device__ __forceinline__ void st_el_u2(void* a, uint2 v) {
	asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;" ::"l"(a), "r"(v.x), "r"(v.y), "l"(el_pol()) : "memory");
}

__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w), "l"(el_pol()) : "memory");
#else
	red_f32(a, x); red_f32(a + 1, y); red_f32(a + 2, z); red_f32(a + 3, w);
#endif
}

__device__ __forceinline__ long long gtime() {
	long long t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}

#define DBG(k) \
	if (OKC_DBGON && p.dbg && threadIdx.x == 0) \
	p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
		: "memory");
#endif
}

#define PROF_INIT

__device__ __forceinline__ void fence_proxy_async() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wgmma_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
#endif
}

__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }

__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
	return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
	uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#endif
}

__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#endif
}

__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float* d, uint64_t da, uint64_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile(
		"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
		"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
		"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
		"%32, %33, p, 1, 1;\n}\n"
		: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
		"=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
		"=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
		"=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
		: "l"(da), "l"(db), "r"(0));
#endif
}

__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
	return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}

__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#endif
}

__device__ __forceinline__ void wgmma_m64n128k32_e4m3_ss_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile(
		"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
		"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
		"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
		"%32, %33, p, 1, 1;\n}\n"
		: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
		"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
		"+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
		"+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
		: "l"(da), "l"(db), "r"(scale_d));
#endif
}

__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile(
		"{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
		"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
		"%16, %17, p, 1, 1;\n}\n"
		: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
		"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
		: "l"(da), "l"(db), "r"(scale_d));
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !OKC_PDLLATE
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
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

__device__ __forceinline__ void wgmma_m64n64k16_f16_tb(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
	uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile(
		"{\n"
		"wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
		"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
		"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
		"{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
		"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
		"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
		"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}

__device__ __forceinline__ uint32_t at_hsub2(uint32_t a, uint32_t b) {
	uint32_t d;
	asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
	return d;
}

__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
	__half2_raw a, b;
	a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
	b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
	const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
	const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
	return (lo & 0xffffu) | (hi << 16);
}

__device__ __forceinline__ void red_v2(float* a, float x, float y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("red.global.add.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" ::"l"(a), "f"(x), "f"(y), "l"(el_pol()) : "memory");
#else
	red_f32(a, x); red_f32(a + 1, y);
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	uint32_t r;
	asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
	return (int)r;
#else
	return blockIdx.x % p.cs;
#endif
}

__device__ __forceinline__ int cl_gid(const Params& p) {
	return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}

__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#else
	__syncthreads();
	if (threadIdx.x == 0) {
		int* bar = p.bar + cl_gid(p);
		__threadfence();
		atomicAdd(bar, 1);
		const int target = phase * p.cs;
		SPIN_T0;
		while (true) {
			int v;
			asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(bar));
			if (v >= target) break;
			SPIN_CHECK;
		}
		__threadfence();
	}
	__syncthreads();
#endif
}

__device__ __forceinline__ void cl_done(const Params& p) {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
	if (threadIdx.x == 0) {
		int* bar = p.bar + cl_gid(p);
		if (atomicAdd(bar, 1) == 3 * p.cs - 1) *bar = 0;
	}
#endif
}

__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	uint32_t a = smem_u32(local + off_floats), r;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
	float4 v;
	asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
	return v;
#else
	const float* g = p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats;
	return __ldcg(reinterpret_cast<const float4*>(g));
#endif
}

__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	uint32_t a = smem_u32(local + off_floats), r;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
	float v;
	asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
	return v;
#else
	return __ldcg(p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats);
#endif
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
	int idx[2 * Cfg<L, F>::STAGES * TILE * ((L == 8 && !F && AF_HS) ? 2 : 1)];
#if OKC_SM90
	alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
	alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? ((AT_QTON(L, F) && !F) ? 16384 : 8192) : 16];
#else
	uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 32768];
#endif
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

#if OKC_SM90
static_assert(!AT_QTON(8, true) || (__builtin_offsetof(Smem<8, true>, kvst) == __builtin_offsetof(Smem<8, true>, q8s) + 8192 && __builtin_offsetof(Smem<8, true>, gst) == __builtin_offsetof(Smem<8, true>, kvst) + 4096), "AT_QT: FLAT lo plane overlays kvst + gst");
#endif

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
					st_el_f4(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4, make_float4(0.f, 0.f, 0.f, 0.f));
				}
			}
			*reinterpret_cast<float4*>(&RB[e * 4]) = a;
		}
		for (int e = tid; e < RPC; e += NT) {
			float a = 0.f;
			for (int c = 0; c < p.nc; ++c) {
				float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
				a += __ldcg(lw);
				st_el_f1(lw, 0.f);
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
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
	{
		float* g = p.scratch + ((int64_t)cl_gid(p) * CS + rank) * REGION;
		for (int e = tid; e < L * 16 * 64; e += NT) g[e] = PB[e];
		for (int e = tid; e < L * 16; e += NT) g[L * 16 * 64 + e] = PL[e];
		__threadfence();
	}
#endif
	if (OKC_CLDBG) DBG(7);
	cl_sync(p, 1);
	DBG(4);
	long long dbgc0 = 0;
	if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
	const int row0 = rank * RPC;
	if constexpr (L == 1) {
		const int TOT0 = RPC * 17 * CS;
		const int lcs = 31 - __clz(CS);
#pragma unroll 1
		for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
			int TOT = TOT0;
			if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));
			if (OKC_CLDBG == 2 && rep2 == 1) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
						else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
#else
						else v[u].x = cl_ld1(p, PL, q, L * 16 * 64 + row0 + rl, REGION);
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
					lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
#else
					lv[u] = lrow ? cl_ld1(p, PL, q0 + u, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
				}
#pragma unroll
				for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
			}
			*reinterpret_cast<float4*>(&RB[e * 4]) = a;
			if (lrow) RL[e >> 4] = la;
		}
		if (false)
			for (int e = tid; e < RPC * 16; e += NT) {
				const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
				const bool lrow = (e & 15) == 0;
				float4 v[CSMAX];
				float lv[CSMAX];
#pragma unroll
				for (int q = 0; q < CSMAX; ++q) {
					if (q < CS) {
						v[q] = cl_ld4(p, PB, q, off, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
						lv[q] = lrow ? cl_ld1(p, PL, q, row0 + (e >> 4), REGION) : 0.f;
#else
						lv[q] = lrow ? cl_ld1(p, PL, q, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
					}
				}
				float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
				float la = 0.f;
#pragma unroll
				for (int q = 0; q < CSMAX; ++q)
					if (q < CS) { a.x += v[q].x; a.y += v[q].y; a.z += v[q].z; a.w += v[q].w; la += lv[q]; }
				*reinterpret_cast<float4*>(&RB[e * 4]) = a;
				if (lrow) RL[e >> 4] = la;
			}
	}
	if (OKC_CLDBG) {
		long long c1;
		asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
		if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 11] = c1 - dbgc0;
	}
	if (OKC_CLDBG) DBG(8);
	DBG(14);
	cl_sync(p, 2);
	cl_done(p);
	DBG(6);
	bool fin = true;
	if (OKC_CLDBG) DBG(9);
	if (p.ncl > 1) {
		fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
	}
	if (fin) {
		if (OKC_CLDBG) DBG(10);
		long long dbgc2 = 0;
		if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc2));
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
			if (act) st_el_u2(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4, ov);
		}
		if (OKC_CLDBG) {
			long long c3;
			asm volatile("mov.u64 %0, %%clock64;" : "=l"(c3));
			if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = c3 - dbgc2;
		}
		DBG(5);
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
		*reinterpret_cast<uint4*>(&S.gst[rl * 64 + ch * 8]) =
			q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8);
	}
}

__device__ __forceinline__ float4 af_l4(const float4* a) {
	if constexpr (AF_PL) return *a;
	else return __ldcg(a);
}

__device__ __forceinline__ float af_l1(const float* a) {
	if constexpr (AF_PL) return *a;
	else return __ldcg(a);
}

template <int L, bool ZL = false>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
	const bool act, float (&y)[8], float& lsum) {
	if (OKC_SC1 && p.nc == 1) {
		if (act) {
			float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
			const float4 xa = af_l4(reinterpret_cast<const float4*>(acc));
			const float4 xb = af_l4(reinterpret_cast<const float4*>(acc) + 1);
			const float lc = af_l1(p.ws_l + (bp * L + j) * 16 + hh);
			y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
			y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
			lsum += lc;
			if constexpr (!(AF_ZS && ZL)) {
				st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
				st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
				if (part == 0) st_el_f1(p.ws_l + ((bp * L + j) * 16 + hh), 0.f);
			}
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
				xa[c] = af_l4(reinterpret_cast<const float4*>(acc));
				xb[c] = af_l4(reinterpret_cast<const float4*>(acc) + 1);
				lc[c] = af_l1(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
			}
#pragma unroll
			for (int c = 0; c < 8; ++c) {
				y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
				y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
				lsum += lc[c];
				if constexpr (!(AF_ZS && ZL)) {
					float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
					st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
					st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
					if (part == 0) st_el_f1(p.ws_l + (((bp * 8 + c) * L + j) * 16 + hh), 0.f);
				}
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
				xa[u] = af_l4(reinterpret_cast<const float4*>(acc));
				xb[u] = af_l4(reinterpret_cast<const float4*>(acc) + 1);
				lc[u] = af_l1(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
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
				st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
				st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
				if (part == 0) st_el_f1(p.ws_l + (((bp * p.nc + c) * L + j) * 16 + hh), 0.f);
			}
		}
	}
}

template <int L>
__device__ __forceinline__ void zero_copies(const Params& p, const int bp, const int j, const int hh, const int part, const bool act) {
	if constexpr (AF_ZS) {
		if (!act) return;
		if (OKC_SC1 && p.nc == 1) {
			float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
			st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
			st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
			if (part == 0) st_el_f1(p.ws_l + ((bp * L + j) * 16 + hh), 0.f);
			return;
		}
		if (OKC_SC8 && p.nc == 8) {
#pragma unroll
			for (int c = 0; c < 8; ++c) {
				float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
				st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
				st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
				if (part == 0) st_el_f1(p.ws_l + (((bp * 8 + c) * L + j) * 16 + hh), 0.f);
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
			graw[u] = q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
		}
#pragma unroll
		for (int u = 0; u < GP; ++u) {
			const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
			const int j = rr >> 4, hh = rr & 15;
			float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
			if (!dry) {
				st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
				st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
				if (part == 0) st_el_f1(p.ws_l + ((bp * L + j) * 16 + hh), 0.f);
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
			if (!dry) st_el_u4(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8, ov);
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

constexpr int ST_RAW = OKC_STRAW;

struct StM {
	alignas(128) uint64_t rbar[2];
	int ovf;
	alignas(1024) int cnt[64 << (16 - OKC_STSH)];
	int pre[(64 << (16 - OKC_STSH)) + 1];
	alignas(128) int raw[2][ST_RAW + 32];
	uint16_t srt[OKC_STSRT];
};

template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
	const int start_, const int end_, const int seq_, const int n_keys_,
	const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
	const bool skip_init_ = false, const int tqp_ = 0) {
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
	const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
	const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
	constexpr bool ONE = !FLAT && (MODE & 4) != 0;
	constexpr bool HS = AF_HS && !FLAT && L == 8 && (MODE & 16) != 0;
	constexpr int TS = HS ? 2 * TILE : TILE;
	const int hsh = HS ? (int)(blockIdx.x & 1) : 0;
	const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
	const bool M_COOP = (MODE & 32) ? true : ((MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3);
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
	const int ntiles = ONE ? 1 : (end - start + TS - 1) / TS;
	constexpr bool TQ = OKC_TQ && L == 1 && FLAT && Cfg<L, FLAT>::WS && !CONT && !PTR && !OKC_DYN;
	const bool tq_dyn = TQ && tqp_ > 0;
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
				if constexpr (PTR) {
					for (int k = 0; k < 2; ++k) {
						mbar_init_n(&S.vtf[k], NP);
						mbar_init_n(&S.vte[k], NT / 32);
					}
					mbar_init_n(&S.qdone, NT / 32);
				}
				mbar_fence_init();
			}
			__syncthreads();
		}
		if constexpr (ROLE == 1) {
			const int q = tid - NT;
			if (q == 0) FPRO_STAMP(42);
			const int ch = q & 7, r0 = q >> 3;
			const int* ptr = p.page_table + (ix_t)b * p.max_pages;
			const int cache_end = min(end, seq);
			int pg[PK];
			static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
			const bool pfast = (MODE & 32) || (OKC_OFF32 && p.off32 && p.lp == 0);
			const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
			const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
			constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);
			constexpr int PS = 4, PD = 3;
			constexpr bool STK = (MODE & 64) != 0 && TQ;
			StM& SM = *reinterpret_cast<StM*>(reinterpret_cast<uint8_t*>(&S) + sizeof(S));
			const int st_fl = (STK && OKC_PFAST && p.off32 && p.lp == 0) ? (cache_end - start) / TILE : 0;
			const int st_u = st_fl >= OKC_STMIN ? (st_fl * TILE + ST_RAW + TILE - 1) / (ST_RAW + TILE) + OKC_STSL0 + 1 : 0;
			int st_nf = st_u ? (st_fl - st_u) & ~7 : 0;
			int st_bc = 0, st_kn = 0, st_kd = 0;
			auto st_xv = [&](int x) -> int { return (STK && st_nf && x >= st_u) ? x - st_nf : x; };
			int pgb = 0;
			if constexpr (TMAPG_ON) {
				if constexpr (OKC_PGCONT) {
					pgb = S.pgc;
				} else {
					if (q == 0) {
						for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
						if constexpr (STK) {
							if (st_nf) {
								mbar_init_n(&SM.rbar[0], 1);
								mbar_init_n(&SM.rbar[1], 1);
							}
						}
						mbar_fence_init();
					}
					if constexpr (STK) {
						if (st_nf && q < (64 << (16 - OKC_STSH))) SM.cnt[q] = (int)smem_u32(&SM.srt[q * p.st_capb]);
					}
					asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
				}
			}
			const long long pt_total = (long long)p.B * p.max_pages;
			const long long pt_lim = (pt_total + 3) & ~3LL;
			auto fetch_at = [&](int x, int t0x) {
				const int slot = (pgb + x) % PS;
				const long long e0 = (long long)b * p.max_pages + (t0x >> p.lp);
				const long long w0 = e0 & ~3LL;
				const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
				const int bytes = (int)(w1 - w0) * 4;
				mbar_expect_tx(&S.pbar[slot], bytes);
				bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
			};
			int tq_nxt = 0, tq_cl = 0, tq_pos = 0, tq_st = 0, tq_dq = 0;
			const int tq_nb = max(0, tqp_ - 6) / OKC_TQC;
			const int tq_nch = tq_nb + (tqp_ - tq_nb * OKC_TQC);
			const int tq_pb = seq + L - tqp_ * TILE;
			auto tq_take = [&]() -> int {
				if (tq_cl == 0) {
					if (tq_st == 2) return -1;
					const int j = tq_nxt;
					const int sl = tq_dq & 15;
					++tq_dq;
					if (j < tq_nch) {
						if (j < tq_nb) {
							tq_pos = tq_pb + j * (OKC_TQC * TILE);
							tq_cl = OKC_TQC;
						} else {
							tq_pos = tq_pb + (tq_nb * OKC_TQC + (j - tq_nb)) * TILE;
							tq_cl = 1;
						}
						S.dq[sl][0] = tq_pos;
						S.dq[sl][1] = tq_cl;
						mbar_arrive(&S.dqf[sl]);
						tq_nxt = atomicAdd(p.ws_cnt + 28672 + b * pairs + pair, 1);
					} else {
						S.dq[sl][1] = 0;
						mbar_arrive(&S.dqf[sl]);
						tq_st = 2;
						return -1;
					}
				}
				const int t = tq_pos;
				tq_pos += TILE;
				--tq_cl;
				return t;
			};
			auto fetch_pages = [&](int x) {
				if constexpr (TQ) {
					if (q == 0) {
						if (tq_dyn && tq_st == 0 && x + OKC_TQLA >= ntiles) {
							pdl_wait();
							tq_nxt = atomicAdd(p.ws_cnt + 28672 + b * pairs + pair, 1);
							tq_st = 1;
						}
						if (x < ntiles) {
							if (!(STK && x >= st_u && x < st_u + st_nf)) fetch_at(st_xv(x), start + x * TILE);
						} else if (tq_dyn) {
							const int t = tq_take();
							S.dq[x & 7][2] = t;
							if (t >= 0) fetch_at(st_xv(x), t);
						}
					}
				} else {
					if (q == 0 && x < ntiles) fetch_at(x, start + x * TILE);
				}
			};
			if constexpr (TMAPG_ON) {
				for (int x = 0; x < PD; ++x) fetch_pages(x);
			}
			auto st_issue = [&](int j) {
				if constexpr (STK) {
					if (q == 0 && j * ST_RAW < st_nf * TILE) {
						const int s = j & 1;
						const long long st_e0 = (long long)b * p.max_pages + start + (long long)st_u * TILE;
						const long long e0 = st_e0 + (long long)j * ST_RAW, e1 = min(e0 + ST_RAW, st_e0 + st_nf * TILE);
						const long long w0 = e0 & ~3LL, w1 = min(pt_lim, (e1 + 3) & ~3LL);
						const int bytes = (int)(w1 - w0) * 4;
						mbar_expect_tx(&SM.rbar[s], bytes);
						bulk_load(&SM.raw[s][0], p.page_table + w0, bytes, &SM.rbar[s]);
					}
				}
			};
			auto st_slice = [&](int j) {
				if constexpr (STK) {
					const int s = j & 1;
					mbar_wait_full(&SM.rbar[s], (j >> 1) & 1);
					const int dl = (int)(((long long)b * p.max_pages + start) & 3);
					const int nk = min(ST_RAW, st_nf * TILE - j * ST_RAW);
					const int stp = nk >> 10;
					const int4* rp = reinterpret_cast<const int4*>(&SM.raw[s][q * 8]);
					if (q == 0 && dl) {
						SM.raw[s][0] = SM.raw[s][nk];
						if (dl > 1) SM.raw[s][1] = SM.raw[s][nk + 1];
						if (dl > 2) SM.raw[s][2] = SM.raw[s][nk + 2];
					}
					const uint32_t st_cb = smem_u32(&SM.cnt[0]), st_lim = smem_u32(&SM.srt[OKC_STSRT]);
					auto st_at = [&](const int pgv) -> int {
						int old;
						asm volatile("atom.shared::cta.add.s32 %0, [%1], %2;\n" : "=r"(old) : "r"(st_cb | (((uint32_t)pgv >> (OKC_STSH - 2)) & (((64u << (16 - OKC_STSH)) - 1) << 2))), "r"(2) : "memory");
						return old;
					};
					auto st_wr = [&](const int old, const int pgv) {
						if ((uint32_t)old < st_lim) asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(old), "h"((uint16_t)pgv) : "memory");
					};
#pragma unroll 1
					for (int t = 0; t < stp; ++t) {
						const int4 kv4 = rp[0], kv5 = rp[1];
						rp += 2 * NP;
						const int o0 = st_at(kv4.x), o1 = st_at(kv4.y), o2 = st_at(kv4.z), o3 = st_at(kv4.w);
						const int o4 = st_at(kv5.x), o5 = st_at(kv5.y), o6 = st_at(kv5.z), o7 = st_at(kv5.w);
						st_wr(o0, kv4.x);
						st_wr(o1, kv4.y);
						st_wr(o2, kv4.z);
						st_wr(o3, kv4.w);
						st_wr(o4, kv5.x);
						st_wr(o5, kv5.y);
						st_wr(o6, kv5.z);
						st_wr(o7, kv5.w);
					}
					if (nk & 512) {
						const int4 kv4 = *reinterpret_cast<const int4*>(&SM.raw[s][(nk & ~1023) + q * 4]);
						const int o0 = st_at(kv4.x), o1 = st_at(kv4.y), o2 = st_at(kv4.z), o3 = st_at(kv4.w);
						st_wr(o0, kv4.x);
						st_wr(o1, kv4.y);
						st_wr(o2, kv4.z);
						st_wr(o3, kv4.w);
					}
					asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
					st_issue(j + 2);
				}
			};
			auto st_finish = [&]() {
				if constexpr (STK) {
					if (q == 0) {
						int acc = 0, over = 0;
#pragma unroll 1
						for (int bk = 0; bk < p.st_n; ++bk) {
							const int v = (SM.cnt[bk] - (int)smem_u32(&SM.srt[bk * p.st_capb])) >> 1;
							SM.pre[bk] = acc;
							acc += v;
							if (v > p.st_capb) over = 1;
						}
						SM.pre[p.st_n] = 0x7fffffff;
						SM.ovf = OKC_STOVF ? 1 : over;
					}
					asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
					if (SM.ovf) {
						st_nf = 0;
#pragma unroll 1
						for (int i = 0; i < PD; ++i) fetch_pages(st_u + i);
					} else {
						st_bc = 0;
						st_kn = 0;
					}
				}
			};
			if constexpr (STK) {
				if (!OKC_STISS && st_nf) {
					st_issue(0);
					st_issue(1);
				}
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
			if (OKC_FPRO >= 2 && q == 0) {
				asm volatile("" :: "r"(pg[0]), "r"(pg[PK - 1]));
				volatile int sink = pg[0] + pg[PK - 1];
				(void)sink;
				FPRO_STAMP(45);
			}
			auto ptr_transpose = [&](int y) {
				if constexpr (PTR) {
					const int sty = (tb + y) % STAGES;
					if (y == 0) {
						mbar_wait_full(&S.qdone, 0);
						for (int e = q; e < 4 * 32; e += NP)
							*reinterpret_cast<uint4*>(S.kvq + (e >> 5) * 4608 + 4096 + (e & 31) * 16) =
								make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
					}
					mbar_wait_full(&S.full[sty], ((tb + y) / STAGES) & 1);
					const int t0 = start + y * TILE;
					const int nlo = max(t0, seq), nhi = min(t0 + TILE, end);
					if (nlo < nhi) {
						for (int e = q; e < (nhi - nlo) * 8; e += NP) {
							const int pos = nlo + (e >> 3), c = e & 7, r = pos - t0;
							*reinterpret_cast<uint4*>(S.v + sty * STAGE_BYTES + r * ROWB + ((c ^ (r & 7)) << 4)) =
								*reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
						}
						asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
					}
					if (y >= 2) mbar_wait_full(&S.vte[y & 1], ((y >> 1) - 1) & 1);
					const int pl = q & 31, pw = (q >> 5) & 3, pvq = pl & 3, pvw = pl >> 2;
					const uint32_t s0 = (pvw >= 4) ? 0x7531u : 0x6420u, s1 = (pvw >= 4) ? 0x6420u : 0x7531u;
					const int pr0 = (pvw >= 4) ? 1 : 0;
					const uint32_t o0 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * pr0;
					const uint32_t o1 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * (1 - pr0);
					const int pkey = 16 * pw + 8 * ((pl >> 3) & 1) + (pl & 7);
					const uint32_t vsrc = smem_u32(S.v + sty * STAGE_BYTES) + pkey * ROWB;
					uint8_t* vt = S.kvq + (y & 1) * 2 * 4608;
#pragma unroll
					for (int h = 0; h < 2; ++h) {
#pragma unroll
						for (int u = 0; u < 2; ++u) {
							uint32_t r0, r1, r2, r3;
							ldsm_x4_t(vsrc + (((4 * h + 2 * u + ((pl >> 3) >> 1)) ^ (pl & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
							for (int g2 = 0; g2 < 2; ++g2) {
								const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
								*reinterpret_cast<uint32_t*>(vt + h * 4608 + o0 + 1024 * (2 * u + g2)) = prmt(R0, R1, s0);
								*reinterpret_cast<uint32_t*>(vt + h * 4608 + o1 + 1024 * (2 * u + g2)) = prmt(R0, R1, s1);
							}
						}
					}
					fence_proxy_async();
					mbar_arrive(&S.vtf[y & 1]);
				}
			};
			PROF_INIT
				if constexpr (TQ) {
				static_assert(TMAPG_ON && !OKC_PGCONT && !PTR, "TQ needs the TMA page-index path");
#pragma unroll 1
				for (int x = 0;; ++x) {
					int t0x;
					if (x < ntiles) {
						t0x = start + x * TILE;
					} else {
						if (!tq_dyn) break;
						t0x = __shfl_sync(0xffffffffu, S.dq[x & 7][2], 0);
						if (x == ntiles) pdl_launch_dependents();
						if (t0x < 0) break;
					}
					const bool stat = x < ntiles;
					const int cex = stat ? cache_end : seq;
					const int enx = stat ? end : seq + L;
					const int st = (tb + x) % STAGES;
					fetch_pages(x + PD);
					if (STK && x >= st_u && x < st_u + st_nf) {
						const int y = x - st_u;
						int st_nxt = SM.pre[st_bc + 1], st_d = st_bc * p.st_capb - SM.pre[st_bc];
#pragma unroll
						for (int k = 0; k < PK; ++k) {
							const int idx = y * TILE + r0 + PR * k;
							while (idx >= st_nxt) {
								++st_bc;
								st_nxt = SM.pre[st_bc + 1];
								st_d = st_bc * p.st_capb - SM.pre[st_bc];
							}
							pg[k] = (st_bc << OKC_STSH) | (int)SM.srt[st_d + idx];
						}
					} else {
						const int xvx = st_xv(x);
						const int slot = (pgb + xvx) % PS;
						mbar_wait_full(&S.pbar[slot], ((pgb + xvx) / PS) & 1);
						const int fp = t0x >> p.lp;
						const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
						for (int k = 0; k < PK; ++k) {
							const int pos = t0x + r0 + PR * k;
							pg[k] = (pos < cex) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
						}
					}
					if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
					const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
					if (pfast && t0x + TILE <= cex) {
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
							const int pos = t0x + r;
							const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
							if (pos < cex) {
								if ((MODE & 32) || p.off32) {
									const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
									cp_async16(kb + so, p.k_cache + off, 16);
									cp_async16(vb + so, p.v_cache + off, 16);
								} else
								{
									const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
									cp_async16(kb + so, p.k_cache + off, 16);
									cp_async16(vb + so, p.v_cache + off, 16);
								}
							} else if (pos >= enx) {
								cp_async16_zero(kb + so, p.k_cache);
								cp_async16_zero(vb + so, p.v_cache);
							}
						}
					cp_async_mbar_arrive(&S.full[st]);
					asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
					if constexpr (STK) {
						if (x < st_u) {
							if (OKC_STISS && x < 2) st_issue(x);
							if (x >= OKC_STSL0 && (x - OKC_STSL0) * ST_RAW < st_nf * TILE) st_slice(x - OKC_STSL0);
							if (x == st_u - 1) st_finish();
						}
					}
				}
			} else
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
					if (x == 0 && q == 0) FPRO_STAMP(46);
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
								if ((MODE & 32) || p.off32) {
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
					if (x == 0 && q == 0) FPRO_STAMP(43);
					if constexpr (PTR) {
						if (x >= OKC_PTRD) ptr_transpose(x - OKC_PTRD);
					}
					if constexpr (TMAPG_ON) {
						asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
					} else {
#pragma unroll
						for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
					}
				}
			if constexpr (PTR) {
				for (int y = max(0, ntiles - OKC_PTRD); y < ntiles; ++y) ptr_transpose(y);
			}
			if constexpr (TMAPG_ON && OKC_PGCONT) {
				if (q == 0) S.pgc = pgb + ntiles;
			}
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
		const int kvc = HS ? hsh * 4 + (cchunk & 3) : cchunk, kvw = HS ? (cchunk >> 2) * TILE : 0;
		constexpr int RPP = NT / 8;
		auto issue_kv = [&](int x, bool with_new) {
			const int st = x % STAGES;
			const int* idxs = &S.idx[(x % IDX_SLOTS) * TS];
			bool generic = false;
			if (with_new && p.off32 && p.lp == 0 && start + x * TS + TS <= min(end, seq)) {
				const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
				const uint32_t col = (uint32_t)(pair * 128 + kvc * 16);
#pragma unroll
				for (int k = 0; k < TILE / RPP; ++k) {
					const int r = crow0 + RPP * k;
					const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
					const uint32_t off = ((uint32_t)idxs[r + kvw] << p.lrb) + col;
					cp_async16(kst + so, p.k_cache + off, 16);
					cp_async16(vst + so, p.v_cache + off, 16);
				}
				return;
			}
#pragma unroll
			for (int k = 0; k < TILE / RPP; ++k) {
				const int r = crow0 + RPP * k;
				const int pos = start + x * TS + kvw + r;
				const int sw = ((cchunk ^ (r & 7)) << 4);
				uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
				uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
				if (pos < end && pos < seq) {
					if (p.off32) {
						const uint32_t off = ((((uint32_t)idxs[r + kvw] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + kvc * 16);
						cp_async16(smem_u32(dk), p.k_cache + off, 16);
						cp_async16(smem_u32(dv), p.v_cache + off, 16);
					} else
					{
						const int64_t row = ((int64_t)idxs[r + kvw] << p.lp) + (pos & (p.P - 1));
						const int64_t off = row * p.row_bytes + pair * 128 + kvc * 16;
						cp_async16(smem_u32(dk), p.k_cache + off, 16);
						cp_async16(smem_u32(dv), p.v_cache + off, 16);
					}
				} else if (pos < end) {
					if (with_new) {
						*reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + kvc * 16);
						*reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + kvc * 16);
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
			if (phalf == 0 && prow < TS && y < ntiles) {
				const int pos = start + y * TS + prow;
				if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TS + prow]), pt_row + (pos >> p.lp));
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
		auto ws_acquire_t = [&](int i, int st, int t0, int ce) {
			mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
			const int lo = max(t0, seq), hi = min(t0 + TILE, ce);
			if (lo < hi) {
				for (int e = tid; e < (hi - lo) * 8; e += NT) {
					const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
					const int sw = ((c ^ (r & 7)) << 4);
					*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
					*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
				}
			}
			return lo < hi;
		};
		int tidL = tid, partL = part;
		constexpr int QPASS = L * 16 / RPP;
		const bool has_new = end > seq || tq_dyn;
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
			if (tid == 0) FPRO_STAMP(44);
			tfor<L * (HS ? 8 : 16) * 8, NT>(tidL, [&](int e) {
				const int r00 = e >> 3, ch = e & 7;
				const int rr = HS ? (r00 >> 3) * 16 + hsh * 8 + (r00 & 7) : r00;
				const int j = rr >> 4, hh = rr & 15;
				*reinterpret_cast<uint4*>(&S.qst()[rr * 64 + ch * 8]) = q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8);
			});
			if (has_new) {
				tfor<L * 4 * 8, NT>(tidL, [&](int e) {
					const int rr = e >> 3, ch = e & 7;
					const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
					const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
					*reinterpret_cast<uint4*>(&S.kvst[rr * 64 + ch * 8]) = q8f(p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col);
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
					const float* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
					asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
					asm volatile("prefetch.global.L2 [%0];" ::"l"(gp + 32));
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
			DBG(1);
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
						if constexpr (OKC_ONEPRED) {
							const int pr = start + r;
							const bool cached = !OKC_ONENEW || pr < cend;
							const bool doit = cached || pr >= end;
							const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
							cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
							cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
						} else if (!OKC_ONENEW || start + r < cend) {
							const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
							cp_async16(kst + so, p.k_cache + off, 16);
							cp_async16(vst + so, p.v_cache + off, 16);
						} else if (start + r >= end) {
							cp_async16_zero(kst + so, p.k_cache);
							cp_async16_zero(vst + so, p.v_cache);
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
			DBG(8);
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
		DBG(9);
		const float kscale = S.scl[0], vscale = S.scl[1];
		const float sl2 = p.scale_log2 * kscale;
		if constexpr (QDIR && OKC_QP16) {
			constexpr int RP4 = NT / 4;
			constexpr int QP4 = L * (HS ? 8 : 16) / RP4;
			const int q4 = tidL & 3;
#pragma unroll
			for (int ps = 0; ps < QP4; ++ps) {
				const int r00 = ps * RP4 + (tidL >> 2);
				const int rr = HS ? (r00 >> 3) * 16 + hsh * 8 + (r00 & 7) : r00;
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
				const int hk4 = HS ? 0 : hh >> 3, gg4 = hh & 7;
				const int r4 = j * 8 + gg4, kb = q4 * 16;
				*reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
					make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
						e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
			}
		} else
#pragma unroll
			for (int ps = 0; ps < (HS ? QPASS / 2 : QPASS); ++ps) {
				const int r00 = ps * RPP + (tidL >> 3);
				const int rr = HS ? (r00 >> 3) * 16 + hsh * 8 + (r00 & 7) : r00;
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
				static_assert(!(AT_QTK(L, FLAT, MODE) && QDIR), "AT_QT: QDIR path has no lo plane");
				const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? (AT_QTK(L, FLAT, MODE) ? AT_QTS : 1.f) : sl2;
				const int hk = HS ? 0 : hh >> 3, gg = hh & 7;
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
		DBG(10);
		if (has_new) {
#pragma unroll
			for (int ps = 0; ps < KPASS; ++ps) {
				const int rr = ps * RPP + (tidL >> 3);
				const bool live = rr < L * 4 && (!HS || (rr & 1) == hsh);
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
					if ((pos >= start && pos < end) || tq_dyn) {
						const int64_t row = S.cloc[jj];
						uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
						st_el_u2(g8, make_uint2(w0, w1));
					}
				}
			}
		}
		csync<WS, NT>();
		DBG(11);
		if (!WS && has_new) {
			for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
				const int st = x % STAGES;
#pragma unroll
				for (int k = 0; k < TILE / RPP; ++k) {
					const int r = crow0 + RPP * k;
					const int pos = start + x * TS + kvw + r;
					if (pos >= seq && pos < end) {
						const int sw = ((cchunk ^ (r & 7)) << 4);
						*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + kvc * 16);
						*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + kvc * 16);
					}
				}
			}
			if (L == 8) fence_proxy_async();
		}
		if constexpr (!FLAT && OKC_FINWARM) {
			if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT>(p, b, pair, bp, 0.f, 1);
		}
		DBG(2);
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
		int tq_add = 0;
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
				int tq_lim = ntiles, tq_cb = start, tq_ce = end, tq_hi = hi_all, tq_k = 0;
			for (int i = 0; TQ || i < ntiles; ++i) {
				if constexpr (TQ) {
					if (i == tq_lim) {
						if (!tq_dyn) break;
						if (tq_k == 0) pdl_launch_dependents();
						const int sl = tq_k & 15;
						mbar_wait_full(&S.dqf[sl], (tq_k >> 4) & 1);
						const int pb = __shfl_sync(0xffffffffu, S.dq[sl][0], 0), pn = __shfl_sync(0xffffffffu, S.dq[sl][1], 0);
						++tq_k;
						if (pn <= 0) break;
						tq_cb = pb - i * TILE;
						tq_lim = i + pn;
						tq_add += pn * TILE;
						tq_ce = seq + L;
						tq_hi = seq;
					}
				}
				if constexpr (WS) {
					if (TQ ? ws_acquire_t(i, (tb + i) % STAGES, tq_cb + i * TILE, tq_ce) : ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
					if (i == 0) DBG(12);
				} else {
					cp_wait<STAGES - 2>();
					__syncthreads();
					if (i == 0) DBG(12);
					if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
					issue_idx(i + 2 * STAGES - 2);
					cp_commit();
				}
				const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
				const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
				const int t0 = tq_cb + i * TILE;
				const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= tq_hi);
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
							if (pos >= tq_ce) s[nt][e] = -INFINITY;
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
					if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]);
				}
				if (i == 0) DBG(13);
			}
			pdl_launch_dependents();
		} else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
			uint8_t* V16 = S.kvq;
			const uint32_t v16_base = smem_u32(V16) + hk * 8192;
			uint32_t qa8[2][4];
			if constexpr (!QDIR) if (!HS || hk == 0) {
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
				if constexpr (PV8ON && OKC_QSS && (!FLAT || OKC_PV8FLAT)) {
#pragma unroll
					for (int ks = 0; ks < 2; ++ks)
#pragma unroll
						for (int hf = 0; hf < 2; ++hf) {
							const int kb = 32 * ks + 16 * hf + 4 * tig;
							*reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
								qa8[ks][2 * hf];
							*reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
								qa8[ks][2 * hf + 1];
							if constexpr (AT_QTK(L, FLAT, MODE)) {
								uint8_t* const qls = FLAT ? reinterpret_cast<uint8_t*>(S.kvst) : S.q8s + 8192;
								const int dofs = kb * 2;
								const uint2 v0 = *reinterpret_cast<const uint2*>(q0 + dofs);
								const uint2 v1 = *reinterpret_cast<const uint2*>(q1 + dofs);
								const uint32_t a0 = qa8[ks][2 * hf], a1 = qa8[ks][2 * hf + 1];
								*reinterpret_cast<uint32_t*>(qls + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
									pack_e4m3x4(at_hsub2(v0.x, cvt2(a0)), at_hsub2(v0.y, cvt2h(a0)));
								*reinterpret_cast<uint32_t*>(qls + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
									pack_e4m3x4(at_hsub2(v1.x, cvt2(a1)), at_hsub2(v1.y, cvt2h(a1)));
							}
						}
					fence_proxy_async();
				}
				if constexpr (PTR) {
					__syncwarp();
					if (lane == 0) mbar_arrive(&S.qdone);
				}
			}
			float cr[2] = {0.f, 0.f};
			const float ssc = OKC_Q8RAW ? (AT_QTK(L, FLAT, MODE) ? sl2 * (1.f / AT_QTS) : sl2) : 1.f;
			const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
			const uint32_t hxa = hx_h2(8.f * ssc);
			const float sshx = hx_lo(hxa) * 0.125f;
			uint32_t hb[2] = {0u, 0u};
			const uint32_t hxk = at_hxk_c;
			float thr[2] = {0.f, 0.f};
			float lacc[4] = {0.f, 0.f, 0.f, 0.f};
			bool first = true;
			if constexpr (OKC_OZF) {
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
			const uint32_t vt_off1 = vt_off0 ^ 64u;
			const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
			const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
			const uint32_t vld_off1 = vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
			const int stj = lane & 7, stm = lane >> 3;
			const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
			constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT) || (AT_STSM8 && L == 8 && FLAT);
			uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
			constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);
			constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
			constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
			constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
				!PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
				!(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
			int st_c = tb % STAGES;
			uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
			const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + (HS ? 0 : hk * 4096)) >> 4) | 0x10000u, 0);
			const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
			const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
			const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
			const uint32_t vsrc0 = smem_u32(S.v);
			int vto_c = hk * 4608;
			const int vto_x = (hk * 4608) ^ ((2 + hk) * 4608);
			uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
			const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
			const int i_new = seq > start ? (seq - start) / TILE : 0;
			uint32_t i_lo = 0, i_span = 0;
			if constexpr (OKC_IRANGE) {
				const int a = (lo_all - start + TILE - 1) / TILE;
				const int z = hi_all - (TILE - 1) - start;
				const int bz = z >= 0 ? z / TILE : -1;
				i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
				i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
			}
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
			if constexpr (TURN && OKC_TURN == 1) {
				if (hk == 1 && ntiles > 0) bar_arrive_n(5, 256);
			}
			int i_cur = 0, cnt2 = 0;
			if constexpr (F2) {
				if (tid == 0) { S.claim[0] = 0; S.claim[1] = 0; }
				csync<WS, NT>();
				if ((tid & 127) == 0) S.nxt[wgi][0] = atomicAdd(&S.claim[hk], 1);
				wgsync(wgi);
				i_cur = S.nxt[wgi][0];
			}
			const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
			constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);
#pragma unroll (UNR8)
			for (int jj = 0; jj < nit; ++jj) {
				const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);
				if (F2 && i >= ntiles) break;
				{
					constexpr int HXP = (AT_HX && L == 8 && ((FLAT && WS && OKC_PCHK) || (AT_HXN && !FLAT && !WS)) && PV8 && OKC_QSS && ADDR && OKC_DSHFL && OKC_LAZYMAX && !OKC_RAWTHR && !OKC_EXH8 && !OKC_PROF && !PTR && !OKC_PK2 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 && !OKC_QKZ && !OKC_XP_MASKRO && PVSPLIT && OKC_PVSPLIT == 1 && !TURN) ? AT_HX : 0;
					constexpr bool PCHKP = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
					constexpr bool VQ = TLVQ && L == 8 && FLAT && WS && ADDR && PV8 && OKC_QSS && OKC_DSHFL && !S2 && !F2 && !PTR && PVSPLIT &&
						OKC_PVSPLIT == 1 && AT_QTK(L, FLAT, MODE) && OKC_RARE && OKC_XP_ARRALL && !STSM_ON && OKC_INV2 && !TURN && !OKC_PROF && PCHKP &&
						HXP == 1 && STAGES == 4 && !OKC_XP_NOTR && !OKC_XP_NOFENCE && !OKC_PCHKTEST;
					if constexpr (VQ) {
						if (!first && (st_c & 1) == 0 && i + 1 < ntiles && (uint32_t)i - r_lo <= r_span && (uint32_t)(i + 1) - r_lo <= r_span) {
							const int st = st_c;
							mbar_wait_full(&S.full[st], ph_c);
							mbar_wait_full(&S.full[st + 1], ph_c);
							uint32_t s16[32];
							wgmma_fence();
							{
								const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
								const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
								const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
								const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
								const uint64_t ql1 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 512u);
								const uint64_t ql2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 514u);
								wgmma_m64n128k32_e4m3_ss_h(s16, ql1, kd, 0);
								wgmma_m64n128k32_e4m3_ss_h(s16, ql2, kd2, 1);
								wgmma_m64n128k32_e4m3_ss_h(s16, qdesc0, kd, 1);
								wgmma_m64n128k32_e4m3_ss_h(s16, qd2, kd2, 1);
							}
							wgmma_commit();
							const int vto1 = vto_c ^ vto_x;
#pragma unroll
							for (int t = 0; t < 2; ++t) {
								const uint32_t vsrc = vsrc0 + (st + t) * STAGE_BYTES;
								uint8_t* const vtb = S.kvq + (t ? vto1 : vto_c);
#pragma unroll
								for (int u = 0; u < 2; ++u) {
									uint32_t r0, r1, r2, r3;
									ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
#pragma unroll
									for (int g2 = 0; g2 < 2; ++g2) {
										const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
										*reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = prmt(R0, R1, vsel0);
										*reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = prmt(R0, R1, vsel1);
									}
								}
							}
							fence_proxy_async();
							wgsync(wgi);
							wgmma_wait<0>();
#pragma unroll
							for (int e = 0; e < 32; ++e) asm volatile("" : "+r"(s16[e]));
							mbar_arrive(&S.empty[st]);
							mbar_arrive(&S.empty[st + 1]);
							uint32_t pq[4][4];
							float* const od = &o[0][0][0];
#pragma unroll
							for (int kk = 0; kk < 4; ++kk) {
								const uint32_t* hv = s16 + 8 * kk;
								bool rchk = true;
#pragma unroll 1
								for (;;) {
									pq[kk][0] = hx_pk4<1>(hv[0], hv[2], hxa, hb[0], hxk);
									pq[kk][1] = hx_pk4<1>(hv[1], hv[3], hxa, hb[1], hxk);
									pq[kk][2] = hx_pk4<1>(hv[4], hv[6], hxa, hb[0], hxk);
									pq[kk][3] = hx_pk4<1>(hv[5], hv[7], hxa, hb[1], hxk);
									if (!rchk) break;
									constexpr uint32_t PB = 0x07070707u;
									const uint32_t ov = ((pq[kk][0] + PB) | (pq[kk][1] + PB) | (pq[kk][2] + PB) | (pq[kk][3] + PB)) & 0x80808080u;
									if (!__any_sync(0xffffffffu, ov != 0u)) break;
									const uint32_t ml = hx_max2(hx_max2(hv[0], hv[2]), hx_max2(hv[4], hv[6]));
									const uint32_t mh = hx_max2(hx_max2(hv[1], hv[3]), hx_max2(hv[5], hv[7]));
									const float hlo = hx_q<1>(quad_max(fmaxf(hx_lo(ml), hx_hi(ml))) * sshx);
									const float hhi = hx_q<1>(quad_max(fmaxf(hx_lo(mh), hx_hi(mh))) * sshx);
									const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
									const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
									if (kk >= 1) {
										wgmma_wait<0>();
#pragma unroll
										for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
										for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
										for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(pq[e >> 2][e & 3]));
									}
#pragma unroll
									for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
									lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
									cr[0] = nlo; cr[1] = nhi;
									hb[0] = hx_b<1>(nlo);
									hb[1] = hx_b<1>(nhi);
									rchk = false;
								}
								if (kk == 0) {
#pragma unroll
									for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
									for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
								}
#pragma unroll
								for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pq[kk][e]));
								wgmma_fence();
								wgmma_m64n72k32_e4m3(od, lacc, pq[kk], (kk < 2 ? vdesc_c : (vdesc_c ^ vdesc_x)) + 2 * (kk & 1));
								wgmma_commit();
							}
							wgmma_wait<0>();
#pragma unroll
							for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
							for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
							for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(pq[e >> 2][e & 3]));
							st_c += 2;
							if (st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
							++jj;
							continue;
						}
					}
				}
				if constexpr (F2) {
					if ((tid & 127) == 0) S.nxt[wgi][(cnt2 + 1) & 1] = atomicAdd(&S.claim[hk], 1);
					const int st0 = (tb + i) % STAGES;
					mbar_wait_full(&S.full[st0], ((tb + i) / STAGES) & 1);
					const int t0n = start + i * TILE;
					const int nlo = max(t0n, seq), nhi = min(t0n + TILE, end);
					if (nlo < nhi) {
						for (int e = (tid & 127); e < (nhi - nlo) * 4; e += 128) {
							const int pos = nlo + (e >> 2), c = 4 * hk + (e & 3), r = pos - t0n;
							const int sw = ((c ^ (r & 7)) << 4);
							*reinterpret_cast<uint4*>(S.k + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
							*reinterpret_cast<uint4*>(S.v + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
						}
						fence_proxy_async();
						wgsync(wgi);
					}
				} else if constexpr (WS) {
					bool patched;
					if constexpr (ADDR) {
						mbar_wait_full(&S.full[st_c], ph_c);
						if constexpr (OKC_RARE) patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
						else if constexpr (OKC_PATCHNI && WS) patched = (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
						else patched = (i >= i_new) && ws_patch(i, st_c);
					} else if constexpr (OKC_INEW) {
						mbar_wait_full(&S.full[(tb + i) % STAGES], ((tb + i) / STAGES) & 1);
						patched = (i >= i_new) && ws_patch(i, (tb + i) % STAGES);
					} else {
						patched = ws_acquire(i, (tb + i) % STAGES);
					}
					if (patched || i == 0 || !OKC_WGDEC) csync<WS, NT>();
					else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0)) wgsync(hk);
					if (i == 0) DBG(12);
				} else if constexpr (S2) {
					cp_wait<2>();
					__syncthreads();
					if (jj == 0) DBG(12);
					if (2 * jj + 4 < ntiles) issue_kv(2 * jj + 4, true);
					issue_idx(2 * jj + 2 * STAGES - 2);
					cp_commit();
					if (2 * jj + 5 < ntiles) issue_kv(2 * jj + 5, true);
					issue_idx(2 * jj + 2 * STAGES - 1);
					cp_commit();
					if (i >= ntiles) continue;
				} else {
					if constexpr (!OKC_XNOWAIT) cp_wait<STAGES - 2>();
					__syncthreads();
					if (i == 0) DBG(12);
					if constexpr (!OKC_QKFIRST) {
						if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
						issue_idx(i + 2 * STAGES - 2);
						cp_commit();
					}
				}
				const int st = ADDR ? st_c : (tb + i) % STAGES;
				const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;
				if constexpr (PVSPLIT && OKC_PVSPLIT == 2) {
					wgmma_wait<0>();
					float* od = &o[0][0][0];
#pragma unroll
					for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
					for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
					for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
				}
				float s[32];
				uint32_t s16[16];
				constexpr int HX = (AT_HX && L == 8 && ((FLAT && WS && OKC_PCHK) || (AT_HXN && !FLAT && !WS)) && PV8 && OKC_QSS && ADDR && OKC_DSHFL && OKC_LAZYMAX && !OKC_RAWTHR && !OKC_EXH8 && !OKC_PROF && !PTR && !OKC_PK2 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 && !OKC_QKZ && !OKC_XP_MASKRO && PVSPLIT && OKC_PVSPLIT == 1 && !TURN) ? AT_HX : 0;
				wgmma_fence();
				if constexpr (PV8 && OKC_QSS && ADDR) {
					const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
					const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
					const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
					const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
					if constexpr (HX) {
						if constexpr (AT_QTK(L, FLAT, MODE)) {
							const uint64_t ql1 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 512u);
							const uint64_t ql2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 514u);
							wgmma_m64n64k32_e4m3_ss_h(s16, ql1, kd, 0);
							wgmma_m64n64k32_e4m3_ss_h(s16, ql2, kd2, 1);
							wgmma_m64n64k32_e4m3_ss_h(s16, qdesc0, kd, 1);
							wgmma_m64n64k32_e4m3_ss_h(s16, qd2, kd2, 1);
						} else {
							wgmma_m64n64k32_e4m3_ss_h(s16, qdesc0, kd, 0);
							wgmma_m64n64k32_e4m3_ss_h(s16, qd2, kd2, 1);
						}
					} else {
						if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
						else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
						wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
						if constexpr (AT_QTK(L, FLAT, MODE)) {
							const uint64_t ql1 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 512u);
							const uint64_t ql2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 514u);
							wgmma_m64n64k32_e4m3_ss(s, ql1, kd, 1);
							wgmma_m64n64k32_e4m3_ss(s, ql2, kd2, 1);
						}
					}
				} else if constexpr (PV8 && OKC_QSS) {
					const uint32_t qaddr = smem_u32(S.q8s) + (HS ? 0 : hk * 4096);
					if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
					else wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
					wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
					if constexpr (AT_QTK(L, FLAT, MODE)) {
						const uint32_t qladdr = FLAT ? smem_u32(S.kvst) + hk * 4096 : qaddr + 8192;
						wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qladdr), desc_sw128(kaddr), 1);
						wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qladdr + 32), desc_sw128(kaddr + 32), 1);
					}
				} else {
					wgmma_m64n64k32_e4m3(s, qa8[0][0], qa8[0][1], qa8[0][2], qa8[0][3], desc_sw128(kaddr), 0);
					wgmma_m64n64k32_e4m3(s, qa8[1][0], qa8[1][1], qa8[1][2], qa8[1][3], desc_sw128(kaddr + 32), 1);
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
				uint8_t* vtb = ADDR ? S.kvq + vto_c : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 + hk) * 4608;
				if constexpr (PV8 && !PTR) {
					if (F2 ? cnt2 == 0 : jj == 0) {
						const int wt = tid & 127;
						*reinterpret_cast<uint2*>(S.kvq + ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
							make_uint2(0x38383838u, 0x38383838u);
					}
				}
				if constexpr (PTR) {
				} else if constexpr (PV8) {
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
				} else {
					const uint8_t* V = S.v + st * STAGE_BYTES;
					const bool dec = WS && OKC_WGDEC;
					const int wt = tid & 127;
					const int vkey = dec ? (wt >> 1) : ckey;
#pragma unroll
					for (int u = 0; u < 2; ++u) {
						const int c = dec ? (hk * 4 + (wt & 1) * 2 + u) : (2 * cq + u);
						const int hd = c >> 2, fc = (c & 3) * 2;
						const int ckey = vkey;
						const uint4 vb = lds128(V + ckey * ROWB + ((c ^ (ckey & 7)) << 4));
						*reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4)) =
							make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
						*reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4)) =
							make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
					}
					if (OKC_PVW) fence_proxy_async();
				}
				if constexpr (PTR) {
				} else if (LSYNC || LSYNCN) {
				} else if ((WS && OKC_WGDEC) || PV8) wgsync(wgi);
				else csync<WS, NT>();
				wgmma_wait<0>();
				if constexpr (HX) {
#pragma unroll
					for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(s16[e]));
				} else {
#pragma unroll
					for (int e = 0; e < 32; ++e) reg_fence(s[e]);
				}
				if constexpr (PV8) {
#pragma unroll
					for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
				}
				if constexpr (WS) {
					if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st]);
				}
				if constexpr (PTR) {
					if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);
				}
				const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
				const int t0 = start + i * TS + (HS ? hk * TILE : 0);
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
								if (pos < vlo || pos > vhi) {
									if constexpr (HX) s16[2 * nt + hf] = e ? ((s16[2 * nt + hf] & 0xFFFFu) | 0xFC000000u) : ((s16[2 * nt + hf] & 0xFFFF0000u) | 0xFC00u);
									else s[4 * nt + 2 * hf + e] = -INFINITY;
								}
							}
					}
				}
				constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
				const bool chk = PCHK && !first;
				float mlo = -INFINITY, mhi = -INFINITY;
				if (!chk) {
					if constexpr (HX) {
						uint32_t ml = s16[0], mh = s16[1];
#pragma unroll
						for (int nt = 1; nt < 8; ++nt) {
							ml = hx_max2(ml, s16[2 * nt]);
							mh = hx_max2(mh, s16[2 * nt + 1]);
						}
						mlo = fmaxf(hx_lo(ml), hx_hi(ml));
						mhi = fmaxf(hx_lo(mh), hx_hi(mh));
					} else {
#pragma unroll
						for (int nt = 0; nt < 8; ++nt) {
							mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
							mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
						}
					}
				}
				if (!OKC_RAWTHR && !chk) {
					mlo *= HX ? sshx : ssc;
					mhi *= HX ? sshx : ssc;
				}
				float dlo, dhi;
				if (first) {
					if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
					if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
					if constexpr (HX) {
						dlo = (mlo == -INFINITY) ? 0.f : hx_q<HX>(mlo);
						dhi = (mhi == -INFINITY) ? 0.f : hx_q<HX>(mhi);
						hb[0] = hx_b<HX>(dlo);
						hb[1] = hx_b<HX>(dhi);
					} else {
						dlo = (mlo == -INFINITY) ? 0.f : mlo;
						dhi = (mhi == -INFINITY) ? 0.f : mhi;
					}
					cr[0] = dlo; cr[1] = dhi;
					if (OKC_RAWTHR) { thr[0] = (dlo + 8.f) * rssc; thr[1] = (dhi + 8.f) * rssc; }
					first = false;
				} else {
					dlo = cr[0]; dhi = cr[1];
					if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
						: (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
						if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
						if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
						const float nlo = fmaxf(HX ? hx_q<(HX ? HX : 1)>(mlo) : mlo, cr[0]), nhi = fmaxf(HX ? hx_q<(HX ? HX : 1)>(mhi) : mhi, cr[1]);
						const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
						for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
						lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
						cr[0] = nlo; cr[1] = nhi;
						dlo = nlo; dhi = nhi;
						if constexpr (HX) {
							hb[0] = hx_b<HX>(dlo);
							hb[1] = hx_b<HX>(dhi);
						}
						if (OKC_RAWTHR) { thr[0] = (nlo + 8.f) * rssc; thr[1] = (nhi + 8.f) * rssc; }
					}
				}
				if constexpr (TURN && OKC_TURN == 1) bar_sync_n(5 + hk, 256);
				if constexpr (TURN && OKC_TURN == 2) {
					if (hk == 1 && jj == 0) bar_sync_n(6, 256);
				}
				if constexpr (PV8) {
					constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
						!TURN && !PTR;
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
							constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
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
						if constexpr (ADDR) {
							wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
							wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
						} else {
							wgmma_m64n72k32_e4m3(odk, lacc, pa[0], desc_sw64(smem_u32(vtb)));
							wgmma_m64n72k32_e4m3(odk, lacc, pa[1], desc_sw64(smem_u32(vtb) + 32));
						}
						wgmma_commit();
					}
#pragma unroll
					for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
						const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
						bool rchk = chk;
#pragma unroll 1
						for (;;) {
							if constexpr (HX) {
								const uint32_t* hv = s16 + 8 * kk;
								pa[kk][0] = hx_pk4<HX>(hv[0], hv[2], hxa, hb[0], hxk);
								pa[kk][1] = hx_pk4<HX>(hv[1], hv[3], hxa, hb[1], hxk);
								pa[kk][2] = hx_pk4<HX>(hv[4], hv[6], hxa, hb[0], hxk);
								pa[kk][3] = hx_pk4<HX>(hv[5], hv[7], hxa, hb[1], hxk);
							} else {
								pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
								pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
								pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
								pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
							}
							if constexpr (!PCHK) break;
							else {
								if (!rchk) break;
								{
									constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
									const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
									if (!__any_sync(0xffffffffu, ov != 0u)) break;
									{
										float hlo, hhi;
										if constexpr (HX) {
											const uint32_t* hv = s16 + 8 * kk;
											const uint32_t ml = hx_max2(hx_max2(hv[0], hv[2]), hx_max2(hv[4], hv[6]));
											const uint32_t mh = hx_max2(hx_max2(hv[1], hv[3]), hx_max2(hv[5], hv[7]));
											hlo = hx_q<HX>(quad_max(fmaxf(hx_lo(ml), hx_hi(ml))) * sshx);
											hhi = hx_q<HX>(quad_max(fmaxf(hx_lo(mh), hx_hi(mh))) * sshx);
										} else {
											hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
											hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
											hlo = quad_max(hlo) * ssc;
											hhi = quad_max(hhi) * ssc;
										}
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
										if constexpr (HX) {
											hb[0] = hx_b<HX>(dlo);
											hb[1] = hx_b<HX>(dhi);
										}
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
							if constexpr (ADDR) wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
							else wgmma_m64n72k32_e4m3(od, lacc, pa[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
							wgmma_commit();
						}
					}
					if constexpr (TURN && OKC_TURN == 1) {
						if (!(hk == 1 && i == ntiles - 1)) bar_arrive_n(6 - hk, 256);
					}
					if constexpr (TURN && OKC_TURN == 2) {
						if (hk == 0 && jj == 0) bar_arrive_n(6, 256);
					}
					float* od = &o[0][0][0];
					if constexpr (PVSPLIT) {
						if constexpr (OKC_PVSPLIT == 1) {
							wgmma_wait<0>();
#pragma unroll
							for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
							for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
							for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
						}
					} else {
#pragma unroll
						for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
						for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
						for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
						if constexpr (PTR) mbar_wait_full(&S.vtf[i & 1], (i >> 1) & 1);
						wgmma_fence();
						if constexpr (ADDR) {
							wgmma_m64n72k32_e4m3(od, lacc, pa[0], vdesc_c);
							wgmma_m64n72k32_e4m3(od, lacc, pa[1], vdesc_c + 2);
						} else {
							const uint32_t vtaddr = smem_u32(vtb);
							wgmma_m64n72k32_e4m3(od, lacc, pa[0], desc_sw64(vtaddr));
							wgmma_m64n72k32_e4m3(od, lacc, pa[1], desc_sw64(vtaddr + 32));
						}
						wgmma_commit();
						if (OKC_PV8SYNC) {
							wgmma_wait<0>();
#pragma unroll
							for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
							for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
						}
					}
				} else {
#pragma unroll
					for (int ks = 0; ks < 4; ++ks) {
						const uint32_t a0 = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
						const uint32_t a1 = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
						const uint32_t a2 = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
						const uint32_t a3 = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
						const int mi = lane >> 3;
						const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
						for (int dp = 0; dp < 4; ++dp) {
							uint32_t b0a, b1a, b0b, b1b;
							ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
							mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
							mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
						}
						mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
					}
				}
				if (i == 0) DBG(13);
				if constexpr (F2) {
					i_cur = S.nxt[wgi][(cnt2 + 1) & 1];
					++cnt2;
				}
				if constexpr (ADDR) {
					if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
					vto_c ^= vto_x;
					vdesc_c ^= vdesc_x;
				}
			}
			pdl_launch_dependents();
			if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {
				wgmma_wait<0>();
				if constexpr (PV8) {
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
			if constexpr (F2) {
				csync<WS, NT>();
				float* xs = reinterpret_cast<float*>(S.k) + (hk * 128 + (tid & 127)) * 37;
				if (sid == 1) {
					xs[0] = m_r[0]; xs[1] = m_r[1]; xs[2] = l_r[0]; xs[3] = l_r[1];
#pragma unroll
					for (int t = 0; t < 8; ++t)
#pragma unroll
						for (int e = 0; e < 4; ++e) xs[4 + 4 * t + e] = o[0][t][e];
				}
				csync<WS, NT>();
				if (sid == 0) {
#pragma unroll
					for (int r = 0; r < 2; ++r) {
						const float m1 = xs[r], mm = fmaxf(m_r[r], m1);
						const float f0 = (m_r[r] == -INFINITY) ? 0.f : ex2(m_r[r] - mm);
						const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
						m_r[r] = mm;
						l_r[r] = l_r[r] * f0 + xs[2 + r] * f1;
#pragma unroll
						for (int t = 0; t < 8; ++t) {
							o[0][t][2 * r] = o[0][t][2 * r] * f0 + xs[4 + 4 * t + 2 * r] * f1;
							o[0][t][2 * r + 1] = o[0][t][2 * r + 1] * f0 + xs[4 + 4 * t + 2 * r + 1] * f1;
						}
					}
				}
			}
#else
			uint8_t* K16 = S.kvq;
			uint8_t* V16 = S.kvq + 2 * 64 * 128;
			const uint32_t k16_base = smem_u32(K16) + hk * 8192, v16_base = smem_u32(V16) + hk * 8192;
			uint32_t qa[4][4];
			{
				const uint32_t qs = smem_u32((hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES);
				const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
				for (int ks = 0; ks < 4; ++ks) {
					const int row = 16 * wsub + (mi & 1) * 8 + rr;
					ldsm_x4(qs + row * 128 + (2 * ks + (mi >> 1)) * 16, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3]);
				}
			}
			__syncthreads();
			float cr[2] = {0.f, 0.f};
			float lacc[4] = {0.f, 0.f, 0.f, 0.f};
			bool first = true;
			const uint32_t ONES = 0x3C003C00u;
			const int ckey = tid >> 2, cq = tid & 3;
			for (int i = 0; i < ntiles; ++i) {
				cp_wait<STAGES - 2>();
				__syncthreads();
				if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
				issue_idx(i + 2 * STAGES - 2);
				cp_commit();
				{
					const uint8_t* K = S.k + (i % STAGES) * STAGE_BYTES;
					const uint8_t* V = S.v + (i % STAGES) * STAGE_BYTES;
#pragma unroll
					for (int u = 0; u < 2; ++u) {
						const int c = 2 * cq + u;
						const int hd = c >> 2, fc = (c & 3) * 2;
						const int src = ckey * ROWB + ((c ^ (ckey & 7)) << 4);
						const int dst0 = hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4);
						const int dst1 = hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4);
						const uint4 kb = lds128(K + src);
						const uint4 vb = lds128(V + src);
						*reinterpret_cast<uint4*>(K16 + dst0) = make_uint4(cvt2(kb.x), cvt2(kb.x >> 16), cvt2(kb.y), cvt2(kb.y >> 16));
						*reinterpret_cast<uint4*>(K16 + dst1) = make_uint4(cvt2(kb.z), cvt2(kb.z >> 16), cvt2(kb.w), cvt2(kb.w >> 16));
						*reinterpret_cast<uint4*>(V16 + dst0) = make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
						*reinterpret_cast<uint4*>(V16 + dst1) = make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
					}
				}
				__syncthreads();
				const int t0 = start + i * TILE;
				const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
#pragma unroll 1
				for (int kh = 0; kh < 2; ++kh) {
					float s[4][4];
					const float ilo = first ? 0.f : -cr[0], ihi = first ? 0.f : -cr[1];
#pragma unroll
					for (int nn = 0; nn < 4; ++nn) {
						const int nt = 4 * kh + nn;
						s[nn][0] = ilo; s[nn][1] = ilo; s[nn][2] = ihi; s[nn][3] = ihi;
						const int key = 8 * nt + (lane & 7);
#pragma unroll
						for (int h2 = 0; h2 < 2; ++h2) {
							uint32_t b0a, b1a, b0b, b1b;
							ldsm_x4(k16_base + key * 128 + (((4 * h2 + (lane >> 3)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
							mma_f16(s[nn], qa[2 * h2][0], qa[2 * h2][1], qa[2 * h2][2], qa[2 * h2][3], b0a, b1a);
							mma_f16(s[nn], qa[2 * h2 + 1][0], qa[2 * h2 + 1][1], qa[2 * h2 + 1][2], qa[2 * h2 + 1][3], b0b, b1b);
						}
					}
					if (!interior) {
#pragma unroll
						for (int hf = 0; hf < 2; ++hf) {
							const int pj = seq + 2 * wsub + hf;
							const int vlo = p.window ? max(start, pj - p.window + 1) : start;
							const int vhi = min(end - 1, pj);
#pragma unroll
							for (int nn = 0; nn < 4; ++nn)
#pragma unroll
								for (int e = 0; e < 2; ++e) {
									const int pos = t0 + 32 * kh + 8 * nn + 2 * tig + e;
									if (pos < vlo || pos > vhi) s[nn][2 * hf + e] = -INFINITY;
								}
						}
					}
					float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
					for (int nn = 0; nn < 4; ++nn) {
						mlo = fmaxf(mlo, fmaxf(s[nn][0], s[nn][1]));
						mhi = fmaxf(mhi, fmaxf(s[nn][2], s[nn][3]));
					}
					mlo = quad_max(mlo);
					mhi = quad_max(mhi);
					if (first) {
						const float nlo = (mlo == -INFINITY) ? 0.f : mlo, nhi = (mhi == -INFINITY) ? 0.f : mhi;
						cr[0] = nlo; cr[1] = nhi;
#pragma unroll
						for (int nn = 0; nn < 4; ++nn) { s[nn][0] -= nlo; s[nn][1] -= nlo; s[nn][2] -= nhi; s[nn][3] -= nhi; }
						first = false;
					} else if (__any_sync(0xffffffffu, mlo > 8.f || mhi > 8.f)) {
						const float dlo = fmaxf(mlo, 0.f), dhi = fmaxf(mhi, 0.f);
						const float alo = ex2(-dlo), ahi = ex2(-dhi);
						cr[0] += dlo; cr[1] += dhi;
#pragma unroll
						for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
						lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
#pragma unroll
						for (int nn = 0; nn < 4; ++nn) { s[nn][0] -= dlo; s[nn][1] -= dlo; s[nn][2] -= dhi; s[nn][3] -= dhi; }
					}
#pragma unroll
					for (int kk = 0; kk < 2; ++kk) {
						const int ks = 2 * kh + kk;
						const uint32_t a0 = pack_h2(ex2(s[2 * kk][0]), ex2(s[2 * kk][1]));
						const uint32_t a1 = pack_h2(ex2(s[2 * kk][2]), ex2(s[2 * kk][3]));
						const uint32_t a2 = pack_h2(ex2(s[2 * kk + 1][0]), ex2(s[2 * kk + 1][1]));
						const uint32_t a3 = pack_h2(ex2(s[2 * kk + 1][2]), ex2(s[2 * kk + 1][3]));
						const int mi = lane >> 3;
						const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
						for (int dp = 0; dp < 4; ++dp) {
							uint32_t b0a, b1a, b0b, b1b;
							ldsm_x4_t(v16_base + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
							mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
							mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
						}
						mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
					}
				}
			}
			m_r[0] = first ? -INFINITY : cr[0];
			m_r[1] = first ? -INFINITY : cr[1];
			l_r[0] = 0.25f * lacc[0];
			l_r[1] = 0.25f * lacc[2];
#endif
		}
		DBG(3);
		bool do_red = true;
		if constexpr (Cfg<L, FLAT>::F2) do_red = (warp >> 3) == 0;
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
		float hsl[2] = {0.f, 0.f};
		if constexpr (HS) {
			float4* xs = reinterpret_cast<float4*>(S.k) + (tid & 127) * 9;
#pragma unroll
			for (int r = 0; r < 2; ++r) {
				const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
				hsl[r] = quad_sum(l_r[r]) * f;
#pragma unroll
				for (int t = 0; t < 8; ++t) { o[0][t][2 * r] *= f; o[0][t][2 * r + 1] *= f; }
			}
			if (hk == 1) {
#pragma unroll
				for (int t = 0; t < 8; ++t) xs[t] = make_float4(o[0][t][0], o[0][t][1], o[0][t][2], o[0][t][3]);
				xs[8] = make_float4(hsl[0], hsl[1], 0.f, 0.f);
			}
			csync<WS, NT>();
			if (hk == 0) {
#pragma unroll
				for (int t = 0; t < 8; ++t) {
					const float4 v = xs[t];
					o[0][t][0] += v.x; o[0][t][1] += v.y; o[0][t][2] += v.z; o[0][t][3] += v.w;
				}
				const float4 v = xs[8];
				hsl[0] += v.x;
				hsl[1] += v.y;
			} else {
				do_red = false;
			}
		}
		if (do_red) {
#pragma unroll
			for (int r = 0; r < NROW; ++r) {
				const int mt = r >> 1, hf = r & 1;
				const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
				const int hh = (HS ? hsh : hk) * 8 + g;
				const float lsum = HS ? hsl[r] : quad_sum(l_r[r]);
				const float f = HS ? 1.f : ((m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f)));
				float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
				if constexpr (L == 1) {
#pragma unroll
					for (int c = 0; c < 2; ++c)
#pragma unroll
						for (int t4 = 0; t4 < 8; t4 += 4)
							red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
								o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
				} else if constexpr (OKC_RED4) {
					const bool odd = tig & 1;
#pragma unroll
					for (int t = 0; t < 8; t += 2) {
						const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
						const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
						const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
						const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
						red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
					}
				} else {
#pragma unroll
					for (int t = 0; t < 8; ++t) red_v2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
				}
				if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
			}
		}
		if (OKC_MRGDBG) DBG(7);
		constexpr bool PGK = AF_PG && !FLAT && L == 8 && (AF_PGH || !HS);
		const bool pgon = PGK && M_COOP;
		int pg_nact = 0, pg_R = 0, pg_lo = 0;
		float4 pg_u = make_float4(0.f, 0.f, 0.f, 0.f), pg_w = pg_u;
		auto pgf = [&]() __attribute__((always_inline)) {
			pg_nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
				? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);
			const int pg_n = HS ? 2 * pg_nact : pg_nact;
			pg_R = fdiv_i(L * 16 + pg_n - 1, pg_n);
			pg_lo = (int)blockIdx.x * pg_R;
			const int pgrr = pg_lo + (tid >> 3);
			if (pgrr < min(L * 16, pg_lo + pg_R)) {
				const float* pgs = p.qkv + (ix_t)(b * L + (pgrr >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (pgrr & 15)) * 64 + (tid & 7) * 8;
				pg_u = *reinterpret_cast<const float4*>(pgs);
				pg_w = *reinterpret_cast<const float4*>(pgs + 4);
			}
		};
		float pg_s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
		auto pgs = [&]() __attribute__((always_inline)) {
			const uint4 pgg = make_uint4(bf2_rn(pg_u.x, pg_u.y), bf2_rn(pg_u.z, pg_u.w), bf2_rn(pg_w.x, pg_w.y), bf2_rn(pg_w.z, pg_w.w));
			const __nv_bfloat162* pg2 = reinterpret_cast<const __nv_bfloat162*>(&pgg);
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				const float2 gt = __bfloat1622float2(pg2[e]);
				pg_s[2 * e] = sigm(gt.x);
				pg_s[2 * e + 1] = sigm(gt.y);
			}
		};
		if constexpr (PGK) {
			if (pgon && (!AF_PGW || tid < 32)) pgf();
		}
		constexpr bool MRG2 = OKC_MERGE2;
		const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
		if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
		csync<WS, NT>();
		if constexpr (PGK && AF_PGW) {
			if (pgon && tid >= 32) {
				pgf();
				if constexpr (AF_PGS) pgs();
			}
		}
		if (OKC_MRGDBG) DBG(6);
		if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
			DBG(4);
		} else if (!FLAT && M_COOP) {
			const int split_idx = (int)blockIdx.x;
			int nact;
			if constexpr (PGK) nact = pg_nact;
			else nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
				? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);
			if constexpr (HS) nact *= 2;
			const int n_tot = HS ? 2 * n_keys : n_keys;
			int R;
			if constexpr (PGK) R = pg_R;
			else R = fdiv_i(L * 16 + nact - 1, nact);
			if (OKC_PINDIV) asm volatile("" : "+r"(nact), "+r"(R));
			if (tid == 0 && (OKC_SENSE || OKC_SENSE2)) {
				int* flag = p.ws_cnt + 24576 + bp;
				int sense;
				if (OKC_SENSE2) sense = S.sense;
				else asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(flag) : "memory");
				const int mine = end - start;
				int old;
				asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
				if (old + mine == n_keys) {
					p.ws_cnt[bp] = 0;
					asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(flag), "r"(sense ^ 1) : "memory");
				} else {
					int v;
					SPIN_T0;
					for (;;) {
						asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
						if (v != sense) break;
						SPIN_CHECK;
						__nanosleep(64);
					}
				}
			} else if (tid == 0 && OKC_PARITY) {
				const int ep = S.sense;
				int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
				const int mine = end - start;
				int old;
				if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
				else old = atomicAdd(c, mine);
				if (old + mine == n_tot) {
					p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
					p.ws_cnt[24576 + bp] = ep + 1;
				} else {
					int v;
					SPIN_T0;
					for (;;) {
						asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
						if (v >= n_tot) break;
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
					if (OKC_SPINDBG && spin > (1 << 20)) {
						printf("coop wait stuck: block (%d,%d,%d) bp %d counter %d n_keys %d start %d end %d\n", blockIdx.x,
							blockIdx.y, blockIdx.z, bp, v, n_keys, start, end);
						break;
					}
					__nanosleep(64);
				}
			}
			csync<WS, NT>();
			DBG(4);
			const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
			const int part = tid & 7;
			for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
				const int rr = rbase + (tid >> 3);
				const bool act = rr < r_hi;
				const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
				uint4 graw;
				if (PGK && rbase == r_lo) {
					graw = make_uint4(bf2_rn(pg_u.x, pg_u.y), bf2_rn(pg_u.z, pg_u.w), bf2_rn(pg_w.x, pg_w.y), bf2_rn(pg_w.z, pg_w.w));
				} else {
					graw = act ? q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
						: make_uint4(0, 0, 0, 0);
				}
				float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
				float lsum = 0.f;
				sum_copies<L, true>(p, bp, j, hh, part, act, y, lsum);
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
				if (PGK && AF_PGS && tid >= 32 && rbase == r_lo) {
#pragma unroll
					for (int e = 0; e < 4; ++e) {
						__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * pg_s[2 * e], y[2 * e + 1] * rn * pg_s[2 * e + 1]);
						ow[e] = *reinterpret_cast<uint32_t*>(&r2);
					}
				} else {
#pragma unroll
					for (int e = 0; e < 4; ++e) {
						const float2 gt = __bfloat1622float2(g2[e]);
						const float s0 = sigm(gt.x), s1 = sigm(gt.y);
						__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
						ow[e] = *reinterpret_cast<uint32_t*>(&r2);
					}
				}
				if (act) st_el_u4(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8, ov);
				zero_copies<L>(p, bp, j, hh, part, act);
			}
			if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {
				csync<WS, NT>();
				if (tid == 0) {
					const int old = atomicAdd(p.ws_cnt + 16384 + bp, 1);
					if (old + 1 == nact) {
						p.ws_cnt[bp] = 0;
						p.ws_cnt[16384 + bp] = 0;
					}
				}
			}
			DBG(5);
		} else {
			if (tid == 0) {
				const int mine = end - start + tq_add;
				int old;
				if constexpr (MRG2) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
				else old = atomicAdd(p.ws_cnt + bp, mine);
				S.flag = (old + mine == n_keys);
			}
			csync<WS, NT>();
			DBG(4);
			if (S.flag) {
				if constexpr (!MRG2) gpu_fence();
				DBG(14);
				if (p.nc == 1) {
					fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
				} else
				{
					const int part = tid & 7;
					for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
						const int j = rr >> 4, hh = rr & 15;
						float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
						float lsum = 0.f;
						const uint4 graw = q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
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
						st_el_u4(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8, ov);
					}
				}
				if (tid == 0) p.ws_cnt[bp] = 0;
				if constexpr (TQ) {
					if (tid == 0 && tq_gate(p) && tq_pool(n_keys) > 0) p.ws_cnt[28672 + bp] = 0;
				}
				DBG(5);
				if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = 1;
			}
		}
		if constexpr (CONT) csync<WS, NT>();
		else __syncthreads();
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
	if constexpr (!OKC_MERGE3) gpu_fence();
	csync<WS, NT>();
	constexpr bool PAR = OKC_PARITY;
	if (tid == 0 && PAR) {
		cp_wait<0>();
		const int ep = *reinterpret_cast<const volatile int*>(sense_s);
		int* ac = p.ws_cnt + 30020 + (ep & 1);
		int old;
		if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
		else old = atomicAdd(ac, 1);
		if (old + 1 == G) {
			p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
			p.ws_cnt[30022] = ep + 1;
			if (OKC_W0ENABLE) {
				cnt[2] = 0;
				cnt[3] = 0;
				cnt[4] = 0;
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
	} else if (tid == 0 && OKC_SENSE) {
		int sense;
		asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(cnt + 8) : "memory");
		int old;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(cnt) : "memory");
		if (old + 1 == G) {
			cnt[0] = 0;
			asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(cnt + 8), "r"(sense ^ 1) : "memory");
		} else {
			int v;
			SPIN_T0;
			for (;;) {
				asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 8) : "memory");
				if (v != sense) break;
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
		const uint4 graw = act ? q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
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
		if (act) st_el_u4(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8, ov);
	}
	if (!OKC_SENSE && !PAR) {
		csync<WS, NT>();
		if (tid == 0) {
			const int old = atomicAdd(cnt + 1, 1);
			if (old + 1 == G) {
				cnt[0] = 0;
				cnt[1] = 0;
				cnt[2] = 0;
				cnt[3] = 0;
				cnt[4] = 0;
				for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
			}
		}
	}
}

// Attention for L = 1 or 8, flat across sequences or per split.
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
	constexpr int NT = Cfg<L, FLAT>::NT;
	constexpr int STAGES = Cfg<L, FLAT>::STAGES;
	constexpr int IDX_SLOTS = 2 * STAGES;
	extern __shared__ __align__(1024) uint8_t smem_raw[];
	Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
	const int pair = blockIdx.z;
	DBG(0);
	if (!FLAT) {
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
				if constexpr (OKC_MAGICDIV) chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
				else chunk = fdiv_i(ntl, p.n_splits) << 6;
			}
			constexpr bool HS = AF_HS && !FLAT && L == 8 && (MODE & 16) != 0;
			if constexpr (HS) chunk *= 2;
			const int ks = HS ? split >> 1 : split;
			int start = lo + ks * chunk;
			int end = min(seq + L, start + chunk);
			const int unev_tiles = (n_keys + 63) >> 6;
			const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;
			if (unev) {
				const int H = p.unev;
				const long long wn = (long long)p.w0 * min(p.n_splits, H) + 1024LL * max(0, p.n_splits - H);
				const long long w_s = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
				const long long w_e = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
				start = lo + (int)(unev_tiles * w_s / wn) * 64;
				end = min(seq + L, lo + (int)(unev_tiles * w_e / wn) * 64);
			}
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
			if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, ks - fdiv_i(ks, p.nc) * p.nc,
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
	const bool w0on = !(MODE & 32) && OKC_W0ENABLE && L != 1 && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
	const bool w0g = !(MODE & 32) && OKC_W0L1 && OKC_W0ENABLE && L != 1 && !p.coop && p.resident && p.w0 != 1024;
	int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
	unsigned w0_smid = 0;
	int w0_rank = 0;
	int w0_ep = 0;
	if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
		asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
		const int Gx = gridDim.x;
		if (OKC_W0SPEC == 2) {
			int ep;
			asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(ep) : "l"(p.ws_cnt + 30022) : "memory");
			const bool reg_ok = (int)w0_smid < Gx / 2 && !(OKC_W0SPECTEST && blockIdx.x % 5 == 2);
			const int n = reg_ok ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
			w0_rank = n < 2 ? n : 2;
			w0_ep = (ep & 0xffff) << 16;
			if (n < 2)
				asm volatile("st.relaxed.gpu.global.s32 [%0], %1;\n" ::"l"(p.ws_cnt + 31200 + 2 * w0_smid + n),
					"r"(w0_ep | ((int)blockIdx.x + 1)) : "memory");
			asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.ws_cnt + 30002) : "memory");
		} else if (OKC_W0SPEC) {
			const int g0 = (int)blockIdx.x < Gx / 2 ? 0 : 1;
			const bool reg_ok = (int)w0_smid < Gx / 2 && !(OKC_W0SPECTEST && blockIdx.x % 5 == 2);
			const int old = reg_ok ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1 + (g0 << 8)) : 2;
			const int n = old & 255;
			w0_rank = n == 0 ? g0 : (n == 1 ? (((old >> 8) & 1) ^ 1) : 2);
			asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.ws_cnt + 30002) : "memory");
		} else {
			w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
			if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
			if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
			gpu_fence();
			atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);
		}
	}
	if (w0g && threadIdx.x == 32) {
		unsigned smid;
		asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
		const int Gx = gridDim.x;
		const unsigned og = (unsigned)atomicAdd(p.ws_cnt + 32000, 1);
		w0g_gen = (int)(og / (unsigned)Gx);
		w0g_par = w0g_gen & 1;
		if (og % (unsigned)Gx == (unsigned)Gx - 1) {
			for (int i = 0; i < Gx / 2; ++i) p.ws_cnt[32010 + (w0g_par ^ 1) * 136 + i] = 0;
			p.ws_cnt[32002 + (w0g_par ^ 1)] = 0;
		}
		w0g_rank = ((int)smid < Gx / 2) ? atomicAdd(p.ws_cnt + 32010 + w0g_par * 136 + smid, 1) : 2;
		if (w0g_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 32002 + w0g_par, 1);
		if (w0g_rank < 2) p.ws_cnt[32300 + 2 * smid + w0g_rank] = (int)blockIdx.x + 1;
		__threadfence();
		atomicAdd(p.ws_cnt + 32001, 1);
		w0g_rank = (w0g_rank & 3) | ((int)smid << 2);
	}
	constexpr bool TQK = OKC_TQ && L == 1 && FLAT && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && !OKC_DYN;
	const bool tqg = TQK && tq_gate(p);
	constexpr bool fpart = OKC_FPART && L == 1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
		!OKC_SWAPHALF && !OKC_DYN;
	const bool fpr = fpart && !w0on && !w0g;
	if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
		if (threadIdx.x == 32) {
			for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
				mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
				mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
			}
			if constexpr (TQK) {
				for (int k = 0; k < 16; ++k) mbar_init_n(&S.dqf[k], 1);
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
				if constexpr (TQK) {
					if (tqg) n -= TILE * tq_pool(n);
				}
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
		if (fpr && p.B > 32) {
			__syncwarp();
			if (threadIdx.x == 0) {
				constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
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
		} else if (fpr) {
			const unsigned FULL = 0xffffffffu;
			const int lane_f = (int)threadIdx.x;
			constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
			const int excl = incl_l - n_l;
			const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
			const int cf = blockIdx.x, Gf = gridDim.x;
			int csf, cef;
			if (Tf * (int64_t)Gf < 2147483647LL) {
				const unsigned t32 = (unsigned)Tf;
				csf = (int)(((unsigned)cf * t32) / (unsigned)Gf);
				cef = (int)(((unsigned)(cf + 1) * t32) / (unsigned)Gf);
			} else {
				csf = (int)((int64_t)cf * Tf / Gf);
				cef = (int)((int64_t)(cf + 1) * Tf / Gf);
			}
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
				if (L == 1) S.pseg[rank][0] = seq_l;
				S.seg[rank][1] = max(csf, excl) - excl;
				S.seg[rank][2] = min(cef, incl_l) - excl;
			}
			if (lane_f == 0) {
				S.nseg = min(__popc(mi), MAXSEG);
				S.fcs = csf;
				S.fce = cef;
			}
			if (OKC_PTPF && mi != 0u && csf < cef) {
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
	if (threadIdx.x == 0) FPRO_STAMP(40);
	const int64_t T0 = S.cum[p.B];
	constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
	const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
	const int c = blockIdx.x, G = gridDim.x;
	const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
	int cs, ce;
	if (fpr) {
		cs = S.fcs;
		ce = S.fce;
	} else if (L == 8 && FLAT && ((MODE & 32) || (T < (1 << 22) && G <= 512))) {
		cs = (int)((unsigned)cpart * (unsigned)T / (unsigned)G);
		ce = (int)((unsigned)(cpart + 1) * (unsigned)T / (unsigned)G);
	} else {
		cs = (int)((int64_t)cpart * T / G);
		ce = (int)((int64_t)(cpart + 1) * T / G);
	}
	if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
		const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
		if (c < H) { cs = (int)((int64_t)c * Th / H); ce = (int)((int64_t)(c + 1) * Th / H); }
		else { cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H); ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H); }
	}
	int vc = c;
	if (OKC_W0SPEC && OKC_W0EARLY && w0on) {
		if (threadIdx.x == 32) {
			int vidx = -1;
			if (OKC_W0SPEC == 2 && w0_rank < 2) {
				int v, a, rank = 0;
				SPIN_T0;
				for (;;) {
					asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 31200 + 2 * w0_smid + (w0_rank ^ 1)) : "memory");
					if ((v & 0xffff0000) == w0_ep) { rank = ((v & 0xffff) - 1 < c) ? 1 : 0; break; }
					asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(a) : "l"(p.ws_cnt + 30002) : "memory");
					if (a >= G) {
						asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 31200 + 2 * w0_smid + (w0_rank ^ 1)) : "memory");
						if ((v & 0xffff0000) == w0_ep) rank = ((v & 0xffff) - 1 < c) ? 1 : 0;
						else rank = 0;
						break;
					}
					SPIN_CHECK;
				}
				vidx = (int)(w0_smid * 2 + rank);
			} else if (w0_rank < 2) {
				vidx = (int)(w0_smid * 2 + w0_rank);
			} else {
				int v;
				SPIN_T0;
				for (;;) {
					asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 30002) : "memory");
					if (v >= G) break;
					SPIN_CHECK;
				}
				int k = atomicAdd(p.ws_cnt + 30004, 1);
				for (int s = 0; s < G / 2 && vidx < 0; ++s) {
					asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 31000 + s) : "memory");
					const int n = OKC_W0SPEC == 2 ? v : (v & 255);
					if (n == 0) {
						if (k < 2) vidx = 2 * s + k;
						else k -= 2;
					} else if (n == 1) {
						if (k == 0) vidx = 2 * s + (OKC_W0SPEC == 2 ? 1 : (((v >> 8) & 1) ^ 1));
						else k -= 1;
					}
				}
			}
			S.vidx = vidx;
		}
		__syncthreads();
		if (S.vidx >= 0) {
			vc = S.vidx;
			const int64_t sp = vc >> 1, r = vc & 1;
			cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
			ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
		}
	}
	if (w0on && !(OKC_W0SPEC && OKC_W0EARLY)) {
		if (threadIdx.x == (OKC_W0EARLY ? 32 : 0)) {
			unsigned smid = w0_smid;
			int* reg = p.ws_cnt + 31000;
			int* arrive = p.ws_cnt + 30002;
			int* bad = p.ws_cnt + 30003;
			int rank = w0_rank;
			if (!OKC_W0EARLY) {
				asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
				rank = ((int)smid < G / 2) ? atomicAdd(reg + smid, 1) : 2;
				if (rank >= 2 || OKC_W0FORCEBAD) atomicExch(bad, 1);
				if (OKC_W0BID && rank < 2) p.ws_cnt[31200 + 2 * smid + rank] = c + 1;
				gpu_fence();
				atomicAdd(OKC_W0SPREAD ? p.ws_cnt + 30030 + (c & 7) : arrive, 1);
			}
			int v;
			SPIN_T0;
			if (OKC_W0SPREAD) {
				for (int k = 0; k < 8; ++k) {
					const int need = (G - k + 7) >> 3;
					for (;;) {
						asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 30030 + k) : "memory");
						if (v >= need) break;
						SPIN_CHECK;
					}
				}
			} else {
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
	if (w0g) {
		if (threadIdx.x == 32) {
			const unsigned smid = (unsigned)w0g_rank >> 2;
			int rank = w0g_rank & 3;
			int v;
			const unsigned need = ((unsigned)w0g_gen + 1u) * (unsigned)G;
			SPIN_T0;
			for (;;) {
				asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32001) : "memory");
				if ((int)((unsigned)v - need) >= 0) break;
				SPIN_CHECK;
			}
			asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32002 + w0g_par) : "memory");
			if (!v) {
				int other;
				asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 32300 + 2 * smid + (rank ^ 1)) : "memory");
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
	if (L == 8 && FLAT && SEGK > 0 && !fpr && ((MODE & 32) || p.B <= 32)) {
		const int vln = (int)(threadIdx.x & 31u);
		const int vcl = vln < p.B ? S.cum[vln] + vln * SEGK : 0x7fffffff;
		const unsigned vm0 = __ballot_sync(0xffffffffu, vcl <= cs), vm1 = __ballot_sync(0xffffffffu, vcl <= ce);
		const int vl0 = 31 - __clz(vm0), vl1 = 31 - __clz(vm1);
		cs = min(cs - vl0 * SEGK, S.cum[vl0 + 1]);
		ce = min(ce - vl1 * SEGK, S.cum[vl1 + 1]);
	} else if (!(MODE & 32) && SEGK > 0 && !fpr) {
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
	if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce && !(MODE & 32)) {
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
	if constexpr (Cfg<L, FLAT>::WS && OKC_TMAPG && OKC_PGCONT && (L == 1 || OKC_TMAPG8)) {
		if (threadIdx.x == Cfg<L, FLAT>::NT) {
			for (int st = 0; st < 4; ++st) mbar_init_n(&S.pbar[st], 1);
			S.pgc = 0;
			mbar_fence_init();
		}
		__syncthreads();
	}
	if constexpr (Cfg<L, FLAT>::WS && OKC_CONT) {
		if (threadIdx.x == 0) {
			for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
				mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
				mbar_init_n(&S.empty[st], OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32);
			}
			mbar_fence_init();
		}
	}
	if constexpr (L == 8 && FLAT) {
		if (threadIdx.x < 32 && ((MODE & 32) || p.B <= 32)) {
			const int ln = (int)threadIdx.x;
			const bool ok = ln < p.B;
			const int cb = ok ? S.cum[ln] : 0, cb1 = ok ? S.cum[ln + 1] : 0;
			const bool in = ok && cb1 > cs && cb < ce;
			const unsigned mi = __ballot_sync(0xffffffffu, in);
			const int rk = __popc(mi & ((1u << ln) - 1u));
			if (in && rk < MAXSEG) {
				S.seg[rk][0] = ln;
				S.seg[rk][1] = max(cs, cb) - cb;
				S.seg[rk][2] = min(ce, cb1) - cb;
			}
			if (ln == 0) S.nseg = min(__popc(mi), MAXSEG);
		}
	}
	if (threadIdx.x == 0 && !(MODE & 32) && !fpr && !(L == 8 && FLAT && p.B <= 32)) {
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
	if (!fpr) __syncthreads();
	if (threadIdx.x == 0) FPRO_STAMP(41);
	const int nseg = S.nseg;
	auto run_segments = [&](auto role) {
		constexpr int R = decltype(role)::value;
		int tb = 0;
#pragma unroll 1
		for (int k = 0; k < ((MODE & 64) ? S.nseg : nseg); ++k) {
			const int b = S.seg[k][0];
			const int seq = (L == 1 && fpr && p.B <= 32) ? S.pseg[k][0] : ((L == 8 && FLAT && !p.window) ? S.cum[b + 1] - S.cum[b] - L : __ldg(p.seq_lens + b));
			const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
			const int n_keys = seq + L - lo;
			const int s0 = S.seg[k][1] + lo;
			int s1 = S.seg[k][2] + lo;
			int tqp = 0;
			if constexpr (TQK) {
				const int pt = tqg ? tq_pool(n_keys) : 0;
				if (pt > 0) {
					if (k + 1 < ((MODE & 64) ? S.nseg : nseg)) {
						if (S.seg[k][1] == 0) s1 = lo + n_keys;
					} else {
						tqp = pt;
					}
				}
			}
			const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
			const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
			if (lead) { p.dbg[dbase] = gtime(); p.dbg[dbase + 2] = s1 - s0; p.dbg[dbase + 3] = b; }
			if (s0 < s1) {
				segment<L, FLAT, R, (MODE & 96)>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
					OKC_CONT ? tb : 0, 0,
					OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0, tqp);
				tb += (s1 - s0 + TILE - 1) / TILE;
			}
			if (lead) p.dbg[dbase + 1] = gtime();
		}
		if constexpr (R == 1 && OKC_CONT) cp_wait<0>();
	};
	if constexpr (Cfg<L, FLAT>::WS) {
		if (threadIdx.x >= Cfg<L, FLAT>::NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
			if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"((MODE & 64) ? 64 : Cfg<L, FLAT>::PREGS));
#endif
			run_segments(std::integral_constant<int, 1>());
		} else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
			if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"((MODE & 64) ? 192 : Cfg<L, FLAT>::CREGS));
#endif
			run_segments(std::integral_constant<int, 2>());
			if constexpr (L == 8 || OKC_FLATCOOP1C) {
				if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
			}
		}
	} else {
		run_segments(std::integral_constant<int, 0>());
		if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C)) {
			if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
		}
	}
}

}

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
	Params p = p0;
	p.pdlf = pdl ? 1 : 0;
	static bool init = false;
	const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
	int sm = p.flat ? sm_f : sm_n;
	const int sm_st = sm_f + (int)sizeof(StM);
	static_assert(L != 1 || sizeof(Smem<1, true>) + sizeof(StM) + 1024 <= 114 * 1024, "ST smem");
	static int occ_st = 0;
	static int occ_c = 0, occ_f = 0, nsm = 0;
	static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
	typedef void (*KernFn)(const Params);
	static const KernFn kn[4] = {attn_kernel<L, false, OKC_SM90 ? 2 : 0>, attn_kernel<L, false, 1>,
		attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
	static const KernFn kn1[4] = {nullptr, attn_kernel<L, false, 5>, nullptr, attn_kernel<L, false, 7>};
	static const KernFn ksp[4] = {nullptr, attn_kernel<L, false, 9>, nullptr, attn_kernel<L, false, 11>};
	static const KernFn ksp1[4] = {nullptr, attn_kernel<L, false, 13>, nullptr, attn_kernel<L, false, 15>};
	static const KernFn khs[2] = {attn_kernel<L, false, L == 8 ? 19 : 3>, attn_kernel<L, false, L == 8 ? 27 : 11>};
	if (!init) {
		cudaFuncSetAttribute(khs[0], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		cudaFuncSetAttribute(khs[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		for (int m = 1; m < 4; ++m)
			cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : sm_n);
		cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		for (int m = 1; m < 4; m += 2) {
			cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
			cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		}
		cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
		if constexpr (L == 8) cudaFuncSetAttribute(attn_kernel<L, true, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
		if constexpr (L == 1) {
			cudaFuncSetAttribute(attn_kernel<L, true, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_st);
			cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_st, attn_kernel<L, true, 64>, Cfg<L, true>::NTX, sm_st);
		}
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
	if constexpr (L == 8) {
		if (p.flat && q.coop && p.off32 && p.lp == 0 && p.B <= 32 && p.w0 == 1024 && (int)grid.x <= 512 && (long long)p.B * ((long long)p.max_pages * p.P + 8) + 32LL * OKC_SEGK8 < (1LL << 22)) kern = attn_kernel<L, true, 32>;
	}
	if constexpr (L == 1) {
		const long long st_tot = (long long)p.B * p.max_pages;
		if (p.flat && p.P == 1 && p.window == 0 && !q.coop && p.nc == 1 && p.B * (p.Hkv >> 1) <= 1024 && st_tot >= (1LL << OKC_STTMIN) && st_tot <= (64LL << 16) && occ_st >= 2) {
			kern = attn_kernel<L, true, 64>;
			sm = sm_st;
			q.st_n = (int)((st_tot - 1) >> OKC_STSH) + 1;
			q.st_capb = OKC_STSRT / q.st_n;
		}
	}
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
	if (AF_HS && L == 8 && !p.flat && !cl && q.coop && (p.n_splits & 1) == 0) {
		if (kern == ksp[3]) kern = khs[1];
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

static CUtensorMap row_map(void* base, long long rows, long long row_bytes) {
	static EncodeTiledFn encode = nullptr;
	if (!encode) {
		void* fn = nullptr;
		cudaDriverEntryPointQueryResult q;
		cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
		TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
		encode = reinterpret_cast<EncodeTiledFn>(fn);
	}
	CUtensorMap m;
	cuuint64_t dims[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
	cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
	cuuint32_t box[2] = {128, 1};
	cuuint32_t es[2] = {1, 1};
	const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
		CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
	return m;
}

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
	torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
	torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
	torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
	int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
	std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
	int64_t tma) {
	Params p;
	TORCH_CHECK(qkv.scalar_type() == at::kFloat && qkv.stride(-1) == 1, "qkv: float32 rows");
	p.qkv = qkv.data_ptr<float>();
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
	p.ld_qkv = (int)qkv.stride(-2);
	p.row_bytes = (int)(Hkv * 64);
	TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
	p.lrb = 0;
	while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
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
	p.tma = (OKC_TMA && (tma & 1) && major >= 9) ? 1 : 0;
	p.coop = OKC_COOP ? (int)((tma >> 1) & 1) : 0;
	p.w0 = (int)((tma >> 2) & 4095);
	if (p.w0 == 0) p.w0 = 1024;
	if (p.tma) {
		const long long rows = k_cache.numel() / (Hkv * 64);
		p.tk = row_map(k_cache.data_ptr(), rows, Hkv * 64);
		p.tv = row_map(v_cache.data_ptr(), rows, Hkv * 64);
	} else {
		memset(&p.tk, 0, sizeof(p.tk));
		memset(&p.tv, 0, sizeof(p.tv));
	}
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
		major, minor = torch.cuda.get_device_capability()
		arch = f"{major}{minor}" + ("a" if major >= 9 else "")
		_ATT7 = load_inline(name=f"vjatt_s6vj_w0pw_w1ehowx_athx45r7_b6tq_c3fp1_c3wtp_c3gl_{arch}_b10n_rp1102_tlvqu_lcs_e4_c2fxs8_q47_a8ft", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7_CUDA_SRC,
			functions=["run"], extra_cuda_cflags=['-Xptxas', '-dscm=cs', f"-gencode=arch=compute_{arch},code=sm_{arch}", "-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-DOKC_W0SPEC=2", "-O3", f"-DOKC_SM90={1 if major >= 9 else 0}", "--expt-relaxed-constexpr"],
			verbose=False)
	return _ATT7

_WS7 = {}
_NUM_SMS7 = {}
LOG2E = 1.4426950408889634

def _workspace7(n_rows, device):
	key = str(device)
	ws = _WS7.get(key)
	if ws is None or ws[0].numel() < n_rows * 64:
		n = max(n_rows, 1 << 15)
		ws = (torch.zeros(n * 64, dtype=torch.float32, device=device),
			torch.zeros(n, dtype=torch.float32, device=device),
			torch.zeros(n, dtype=torch.int32, device=device))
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
OKC_FLATCOOP = 1
OKC_PDL = 0
OKC_FLAT1B = 0
OKC_PLAIN8 = 1
OKC_F2 = 0
OKC_S2 = 0
OKC_W0_L1 = 1024
OKC_W0_PR = 1024
OKC_W0_L8 = 1024

# Picks splits, cluster shape and flat or per-split launch for attn_kernel.
def _plan7(B, pairs, L, window, max_pages, P, device):
	sms = _num_sms7(device)
	target = 2 * sms
	if not window and 1 < B <= 512:
		ft = sms if (L == 8 and OKC_F2 and torch.cuda.get_device_capability(device)[0] >= 9) else target
		return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
	keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
	tiles = max(1, (keys_max + 63) // 64)
	reqs = B * pairs
	if L == 8 and OKC_S2 and torch.cuda.get_device_capability(device)[0] >= 9:
		target = sms
	if not window:
		if L == 1 and B == 1 and OKC_FLAT1B:
			return dict(n_splits=max(1, ((target * 21) // 22) // pairs), flat=1, cs=0, ncl=1, nc=4)
		if L == 8:
			n = max(1, min(tiles, ((target * 21) // 22) // reqs))
			return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
	if L == 1 and reqs < 24:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
	if L == 8 and reqs < 16 and OKC_PLAIN8:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
	if L == 8 and reqs >= 16 and OKC_PLAIN8:
		n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
	if reqs >= 24:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
	cs = 16
	limit = 2 * sms if L == 1 else sms
	if L == 8 and target == sms:
		limit = (sms * 15) // 16
	while cs > 4 and reqs * cs > limit:
		cs //= 2
	ncl = 1
	while cs * ncl > tiles and ncl > 1:
		ncl -= 1
	while cs * ncl > tiles and cs > 4:
		cs //= 2
	if cs * ncl > tiles or cs < 4:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)))
	return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=max(1, min(ncl, 4)))

_CL7 = {}

def _cluster_bufs7(n_ctas, L, device):
	key = str(device)
	need = n_ctas * (L * 16 * 64 + 1024)
	cur = _CL7.get(key)
	if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
		cur = (torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
			torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device))
		_CL7[key] = cur
	return cur

_INV_FREQ7 = {}

def _inv_freq7(theta, device):
	key = (float(theta), str(device))
	t = _INV_FREQ7.get(key)
	if t is None:
		if theta:
			t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
		else:
			t = torch.zeros(32, device=device)
		_INV_FREQ7[key] = t.float().contiguous()
	return t

# Launches attn_kernel for one batch.
def _launch7(data, dbg=None, _mod=None, pdl=None, **override):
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
	tuned = _TUNED7.get((B, L, bool(window), pairs))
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
				plan["nc"] = max(1, min(plan["ncl"], 4))
		elif "n_splits" in override and "nc" not in override:
			plan["nc"] = 1 if plan["flat"] else max(1, min(plan["n_splits"], 4))
	n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
	if flat:
		coop = int(plan.get("coop", int(OKC_FLATCOOP and L == 8 and
			n_splits * pairs <= 2 * _num_sms7(device))))
	else:
		coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
			int(n_splits * B * pairs <= 2 * _num_sms7(device))))
	w0 = int(plan.get("w0", (OKC_W0_L1 if L == 1 else OKC_W0_L8) if (flat and (coop or L == 1)) else
		(OKC_W0_PR if (coop and not flat and B * pairs == 1) else 1024)))
	use_pdl = OKC_PDL if pdl is None else bool(pdl)
	tma = int(plan.get("tma", 0)) | (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(use_pdl) << 16)
	if flat or cs <= 1:
		cs, ncl = 0, 1
	ws_acc, ws_l, ws_cnt = _workspace7(B * pairs * nc * L * 16, device)
	n_ctas = n_splits * (1 if flat else B) * pairs
	scratch, bar = _cluster_bufs7(n_ctas if cs > 1 else 1, L, device)
	scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
	(_mod or _att7()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
		data["k_scale"], data["v_scale"], _inv_freq7(cfg["rope_theta"], device), out, ws_acc, ws_l,
		ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
		dbg, cs, ncl, scratch, bar, tma)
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
		and cfg["batch"] * cfg["q_len"] * 2304 < (1 << 31)
		and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)

VJ_SEL = {(1, 8, False), (16, 1, False), (16, 8, False), (32, 1, False), (32, 8, False), (32, 8, True)}

def _vj_use(data, cfg):
	return ((cfg["batch"], cfg["q_len"], bool(cfg["window"])) in VJ_SEL and _supported7(cfg)
		and _att_fits7(data, cfg))

def _vj_attend(data, cfg, qkv):
	out = _launch7({"config": cfg, "qkv": qkv, "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"],
		"k_cache": data["k_cache"], "v_cache": data["v_cache"], "page_table": data["page_table"],
		"k_scale": data["k_scale"], "v_scale": data["v_scale"]}, pdl=cfg["batch"] * cfg["q_len"] <= 256)
	return out.view(cfg["batch"] * cfg["q_len"], Q_SIZE)

# Attention dispatch: picks attn_sw1, the ATTN3 kernels or the launch plan for this shape.
def _attend(data, state, qkv, cache_loc, seq_lens, attn, batch, length, flags):
	cfg = data["config"]
	hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
	device = qkv.device
	nhp = hkv // 2
	page_table = data["page_table"]
	max_pages = page_table.shape[1]
	window, page = cfg["window"], cfg["page_size"]
	use3 = _use3(batch, length, window)
	nsplit, cl, warps = _plan3(batch, length, nhp, window, max_pages * page)
	if SW1 and batch == 1 and length == 1 and 0 < window <= 2048 and hq == 16 and hkv == 2 and page & (page - 1) == 0:
		nsplit, cl, warps = 16, 16, 30
	sxbk = warps == 3 and length == 1 and not window
	if sxbk:
		warps = 13
		cl = 1
	assert not use3 or warps != 6 or nsplit // cl <= 16
	tsplit = length == 1 or warps >= 10
	nt2 = length > 1 and warps >= 20
	rows = (32 if nt2 else 16) if tsplit else 128
	units_b = (batch * length // 2 if nt2 else batch * length) if tsplit else batch
	if use3 and warps == 7:
		ws_o, ws_lse, counters = _workspace3(device, 1, nhp, nsplit + batch, 128)
	else:
		ws_o, ws_lse, counters = _workspace3(
			device, units_b, nhp, nsplit // cl, rows)
	if sxbk:
		ws_o = _sxbk_ws(device, units_b * nhp)
	if use3 and _ATTN3_NOPDL and length > 1 and batch * length > 64:
		flags &= ~4
	_ATTN3.launch_attn(
		qkv.data_ptr(), cache_loc.data_ptr(), seq_lens.data_ptr(), page_table.data_ptr(),
		data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
		data["v_scale"].data_ptr(), state["inv_freq"].data_ptr(), attn.data_ptr(), ws_o.data_ptr(),
		ws_lse.data_ptr(), counters.data_ptr(), 0, batch, length, hq, hkv, page, max_pages, window, nsplit, cl,
		warps, 1 if cfg["rope_theta"] else 0, float(cfg["sm_scale"] * cfg["qk_scale_factor"]),
		torch.cuda.current_stream(device).cuda_stream, flags)
	return ws_o, ws_lse

_MRL_MODE = {'t1': 'inc', 't8': 'inc', 't16': 'inc', 't32': 'inc', 't63': 'inc', 't128': 'inc', 't256': 'inc', 'tbig': 'inc'}
_MRL_NOFOLD = set([])
_MRL_WQ = 0

# Expert backend selection by token count.
def _mrl_cls(T):
	if T == 1:
		return "t1"
	if T <= 8:
		return "t8"
	if T == 16:
		return "t16"
	if T <= 32:
		return "t32"
	if T < 64:
		return "t63"
	if T <= 128:
		return "t128"
	if T <= 256:
		return "t256"
	return "tbig"

def _mrl_inc(T, phases, x, ids, tw, st, ls, bufs, out, ids_flag, pn):
	moe_run(phases, x, ids, tw, st, ls, bufs, out, ids_flag=ids_flag, pn=pn)
	return st["ssq"] if not (phases & 4) else None

_MRL_BK = {"inc": _mrl_inc}
_MRL_PREP = {}
_MRL_TKS = {"inc"}

def _mrl_fold(T):
	return _mrl_cls(T) not in _MRL_NOFOLD

def _mrl_tks(T):
	return _MRL_MODE[_mrl_cls(T)] in _MRL_TKS

def _mrl_run(T, phases, x, ids, tw, st, ls, bufs, out, ids_flag=None, pn=None):
	return _MRL_BK[_MRL_MODE[_mrl_cls(T)]](T, phases, x, ids, tw, st, ls, bufs, out, ids_flag, pn)

def _mrl_repack(w13, w13_sf, w2, w2_sf):
	n = w13.shape[0]
	wq = torch.empty((n, 768, 36864), dtype=torch.uint8, device=w13.device)
	for e in range(n):
		c1 = w13[e].reshape(2, 512, 8, 2048).permute(1, 0, 2, 3).reshape(512, 16 * 2048)
		s1 = w13_sf[e].view(torch.uint8).reshape(2, 512, 8, 256).permute(1, 0, 2, 3).reshape(512, 16 * 256)
		wq[e, :512].copy_(torch.cat((c1, s1), 1))
		wq[e, 512:].copy_(torch.cat((w2[e].reshape(256, 16 * 2048), w2_sf[e].view(torch.uint8).reshape(256, 16 * 256)), 1))
	return wq

def _mrl_wq_check(wq, w13, w13_sf, w2, w2_sf):
	for e in range(wq.shape[0]):
		g1, g2 = wq[e, :512], wq[e, 512:]
		ok = (torch.equal(g1[:, :32768].reshape(512, 2, 8, 2048).permute(1, 0, 2, 3).reshape(8192, 2048), w13[e])
			and torch.equal(g1[:, 32768:].reshape(512, 2, 8, 256).permute(1, 0, 2, 3).reshape(8192, 256),
				w13_sf[e].view(torch.uint8))
			and torch.equal(g2[:, :32768].reshape(4096, 2048), w2[e])
			and torch.equal(g2[:, 32768:].reshape(4096, 256), w2_sf[e].view(torch.uint8)))
		if not ok:
			raise RuntimeError("mrl wq repack is not lossless (expert %d)" % e)

def _mrl_prepare(state, weights):
	m = state["moe"]
	if _MRL_WQ:
		a = (weights["w13"].contiguous(), weights["w13_sf"].contiguous(), weights["w2"].contiguous(),
			weights["w2_sf"].contiguous())
		m["wq"] = _mrl_repack(*a)
		_mrl_wq_check(m["wq"], *a)
	for name in sorted(set(_MRL_MODE.values())):
		f = _MRL_PREP.get(name)
		if f is not None:
			f(state, weights)

# Experts for T = 1 launched from the layer head (mt_kernel).
_MRM_CUDA = r"""
#define MT_ES 1
#define MT_LAYER 1
#define MT_IE 1
#define MT_NSLOT 4
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__
#define MT_STAMP 0
#define MT_PK 0
#define MT_WD 0
#define MT_NS 64
#define MT_NEV 2
#define MT_AA 0
#define MT_UT 0
#define MT_HQ 1
#define MT_DW 0
#define MT_TQ 0
#define MT_TQD 2
#define MT_ER 0
#define MT_PF 0

namespace mt {
constexpr int H = 4096;

constexpr int UNIT = 35840;
constexpr int OFF_OWN = 32768, OFF_SH = OFF_OWN + 2048;
struct Sc5 { uint32_t own, sh0, sh1, r0, r1, cc; };
constexpr int UG1 = 512;
constexpr int UPE = 768;
constexpr int NSLOT = MT_NSLOT;
constexpr int NGRP = 2;
constexpr int WPG = 8;
constexpr int NCW = NGRP * WPG;
constexpr int PWARP = NCW;
constexpr int EWARP = NCW + 1;
constexpr int RWARP = NCW + 2;
constexpr int NTHR = (NCW + 3) * 32;
constexpr int NEV = MT_NEV;
constexpr int NRQ = 32;
constexpr int OFF_PART = NSLOT * UNIT;
constexpr int OFF_HS = OFF_PART + NGRP * NEV * WPG * 512;
constexpr int OFF_PF = OFF_HS + (MT_DW ? 2 * 16384 : 0);
constexpr int OFF_XS = OFF_PF + (MT_PF ? NCW * 2048 : 0) + MT_SMX;
constexpr int OFF_HE = OFF_XS + (MT_LAYER ? 2 * H : 0);
constexpr int NHE = 3;
constexpr int SMEM_DYN = OFF_HE + (MT_ES ? NHE * 16384 : 0);
static_assert(OFF_HE % 128 == 0, "he align");
static_assert(!MT_ES || (MT_HQ && !MT_DW && !MT_PF), "ES needs HQ, no DW / PF");
static_assert(SMEM_DYN <= 227 * 1024 - 3072, "dynamic smem");
static_assert(NSLOT % NGRP == 0, "full-barrier parity: each slot must belong to one consumer group");
static_assert(!MT_DW || MT_HQ, "DW needs HQ");
constexpr int CSET = 64;
constexpr int C_TICK = 0, C_DONE = 1, C_G1 = 32;
constexpr int C_ARR = 128, C_FSEEN = 129;
constexpr int NST = MT_UT ? 288 : 24;
static_assert(!MT_IE || MT_HQ, "IE needs HQ");

struct Params {
	const uint8_t* wq;
	const uint8_t* xsc;
	const __nv_bfloat16* x;
	const int* ids;
	const float* tw;
	const float* normw;
	const float* gs1;
	const float* gs2;
	__nv_bfloat16* hbuf;
	int* epoch;
	float* Y;
	float* ssq;
	int* cnt;
	__nv_bfloat16* out;
	long long* dbg;
	int spct;
	uint32_t m16;
	const int* ids_flag;
	int* idsf_w;
	const int* topk;
	const int* ls_ptr;
	const float* pn_acc;
	const float* pn_g;
	const int* pos;
	float* Yl;
	float* ssql;
};

struct UInfo { int g2; int ei; int idx; };
struct Meta { int u; int j; };
DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void mbar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }

DEVI bool mbar_try(uint32_t b, uint32_t ph) {
	uint32_t ok;
	asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
		: "=r"(ok) : "r"(b), "r"(ph) : "memory");
	return ok != 0;
}

DEVI bool mbar_test(uint32_t b, uint32_t ph) {
	uint32_t ok;
	asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
		: "=r"(ok) : "r"(b), "r"(ph) : "memory");
	return ok != 0;
}

DEVI void mbar_wait(uint32_t b, uint32_t ph) { while (!mbar_try(b, ph)) {} }
constexpr long long WD_LIM = 4000000;

DEVI void wd_hit(long long* wd, long long& n, int loc, long long a, long long b2, long long c2, long long d) {
	if (MT_WD && wd && ++n == WD_LIM) {
		volatile long long* v = wd;
		v[1] = a; v[2] = b2; v[3] = c2; v[4] = d; v[5] = clock64();
		__threadfence_system();
		v[0] = loc;
		__threadfence_system();
	}
}

DEVI void pk_rec(long long* wd, int loc, long long a, long long b2, long long c2, long long d) {
	if (MT_PK && wd) {
		volatile long long* v = wd;
		v[1] = a; v[2] = b2; v[3] = c2; v[4] = d; v[0] = loc;
	}
}

DEVI void mbar_wait_wd(uint32_t b, uint32_t ph, long long* wd, int loc, long long a, long long b2) {
	pk_rec(wd, loc, a, b2, ph, 0);
	long long n = 0;
	while (!mbar_try(b, ph)) wd_hit(wd, n, loc, a, b2, ph, 0);
}

DEVI void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }

DEVI void mbar_expect(uint32_t b, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}

DEVI void bulk_copy(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
		:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}

DEVI void bulk_copy_nh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
		:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

DEVI int ld_acq(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
	return v;
}

DEVI uint2 ldcg2(const void* p) {
	uint2 v;
	asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
	return v;
}

DEVI ulonglong2 ldcg2q(const void* p) {
	ulonglong2 v;
	asm volatile("ld.global.cg.v2.u64 {%0,%1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p) : "memory");
	return v;
}

DEVI void sth(void* p, unsigned long long v) { asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }

DEVI uint4 ldcg4(const void* p) {
	uint4 v;
	asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
	return v;
}

DEVI void st_rel_cta(int* p, int v) { asm volatile("st.release.cta.shared.b32 [%0], %1;" :: "r"(su32(p)), "r"(v) : "memory"); }

DEVI int ld_acq_cta(const int* p) {
	int v;
	asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(su32(p)) : "memory");
	return v;
}

DEVI UInfo udec(int u, int D) {
	UInfo r;
	const int L = D > 2 ? 2 : D - 1;
	const int a0 = (L + 1) * UG1;
	if (u < a0) { r.g2 = 0; r.ei = u >> 9; r.idx = u & (UG1 - 1); return r; }
	const int v = u - a0;
	const int nb = D - L - 1;
	if (v < nb * UPE) {
		const int bb = v / UPE;
		const int w = v - bb * UPE;
		if (w < UG1) { r.g2 = 0; r.ei = L + 1 + bb; r.idx = w; }
		else { r.g2 = 1; r.ei = bb; r.idx = w - UG1; }
	} else {
		const int v2 = v - nb * UPE;
		r.g2 = 1; r.ei = D - L - 1 + (v2 >> 8); r.idx = v2 & 255;
	}
	return r;
}

struct Smem {
	uint64_t full[NSLOT];
	uint64_t empty[NSLOT];
	uint64_t rfull[NGRP][NEV];
	uint64_t rfree[NGRP][NEV];
	uint64_t hbar;
	int hready;
	int uj[NSLOT];
	int tq[4];
	int tcons;
	int g2need[NCW];
	int unit[NSLOT];
	Meta meta[NGRP][NEV];
	int rq[NRQ];
	int rq_tail;
	int rq_done;
	int ids[8];
	int posv[8];
	float red[16];
	float tw[8];
	int elist[8];
	int epair[8];
	float gs1[32];
	float gs2[32];
	int D;
	int par;
	int ep;
	__align__(16) float side[NSLOT][16];
	__align__(16) float evnw[NGRP][NEV][16];
};

DEVI uint32_t bmul_lo(uint32_t a, uint32_t s) {
	__nv_bfloat162 av = *reinterpret_cast<__nv_bfloat162*>(&a);
	__nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
	__nv_bfloat162 r = __hmul2(av, __low2bfloat162(sv));
	return *reinterpret_cast<uint32_t*>(&r);
}

DEVI uint32_t bmul_hi(uint32_t a, uint32_t s) {
	__nv_bfloat162 av = *reinterpret_cast<__nv_bfloat162*>(&a);
	__nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
	__nv_bfloat162 r = __hmul2(av, __high2bfloat162(sv));
	return *reinterpret_cast<uint32_t*>(&r);
}

DEVI void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
	asm volatile(
		"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVI void mma_z(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
	asm volatile(
		"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
		: "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
}

DEVI void load_bc_s(uint2 (&bc)[2], const __nv_bfloat16* row, int sidx, int lane) {
	const __nv_bfloat16* src = row + 256 * sidx + 64 * (lane & 3) + 4 * (lane >> 2);
	bc[0] = *reinterpret_cast<const uint2*>(src);
	bc[1] = *reinterpret_cast<const uint2*>(src + 32);
}

DEVI bool ldh_try(uint2 (&bc)[2], const unsigned long long* hq, int sidx, int lane, uint32_t tag) {
	const unsigned long long* src = hq + ((256 * sidx + 64 * (lane & 3) + 4 * (lane >> 2)) >> 1);
	const ulonglong2 a = ldcg2q(src);
	const ulonglong2 b = ldcg2q(src + 16);
	bc[0] = make_uint2((uint32_t)a.x, (uint32_t)a.y);
	bc[1] = make_uint2((uint32_t)b.x, (uint32_t)b.y);
	return (uint32_t)(a.x >> 32) == tag && (uint32_t)(a.y >> 32) == tag && (uint32_t)(b.x >> 32) == tag && (uint32_t)(b.y >> 32) == tag;
}

DEVI void pf_issue(uint8_t* buf, const unsigned long long* hq, int wig, int lane) {
#pragma unroll
	for (int hf = 0; hf < 2; ++hf) {
		const unsigned long long* src = hq + ((256 * (2 * wig + hf) + 64 * (lane & 3) + 4 * (lane >> 2)) >> 1);
		const uint32_t d = su32(buf + lane * 64 + hf * 32);
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 16), "l"(src + 16) : "memory");
	}
	asm volatile("cp.async.commit_group;" ::: "memory");
}

DEVI bool pf_take(uint2 (&bc)[2][2], const uint8_t* buf, int lane, uint32_t tag) {
	asm volatile("cp.async.wait_all;" ::: "memory");
	bool ok = true;
#pragma unroll
	for (int hf = 0; hf < 2; ++hf) {
		const ulonglong2 a = *reinterpret_cast<const ulonglong2*>(buf + lane * 64 + hf * 32);
		const ulonglong2 b = *reinterpret_cast<const ulonglong2*>(buf + lane * 64 + hf * 32 + 16);
		bc[hf][0] = make_uint2((uint32_t)a.x, (uint32_t)a.y);
		bc[hf][1] = make_uint2((uint32_t)b.x, (uint32_t)b.y);
		ok = ok && (uint32_t)(a.x >> 32) == tag && (uint32_t)(a.y >> 32) == tag && (uint32_t)(b.x >> 32) == tag && (uint32_t)(b.y >> 32) == tag;
	}
	return ok;
}

DEVI void load_bc_h(uint2 (&bc)[2], const __nv_bfloat16* row, int sidx, int lane) {
	const __nv_bfloat16* src = row + 256 * sidx + 64 * (lane & 3) + 4 * (lane >> 2);
	bc[0] = ldcg2(src);
	bc[1] = ldcg2(src + 32);
}

DEVI void unit_load(uint4 (&qq)[2][4], uint2 (&svv)[2], const uint8_t* slot, int wig, int lane) {
	svv[0] = *reinterpret_cast<const uint2*>(slot + OFF_OWN + wig * 256 + 8 * lane);
	svv[1].x = *reinterpret_cast<const uint32_t*>(slot + OFF_SH + wig * 128 + 4 * lane);
#pragma unroll
	for (int hf = 0; hf < 2; ++hf) {
		const uint8_t* sl = slot + (2 * wig + hf) * 2048;
#pragma unroll
		for (int i = 0; i < 4; ++i) qq[hf][i] = *reinterpret_cast<const uint4*>(sl + 512 * i + 16 * lane);
	}
}

DEVI uint32_t sc5_pair(uint32_t w, uint32_t r, uint32_t cc) { return (__funnelshift_r(w, w, r) & 0x01F001F0u) | cc; }

template <bool REG, class XF>
DEVI void unit_compute_t(float (&acc)[4], const uint8_t* slot, const uint4 (&qreg)[2][4], const uint2 (&sreg)[2], const uint2 (&bc)[2][2], int wig, int lane, uint32_t m16, XF xf, const Sc5& z5) {
	float a8[8][4];
	uint32_t SS[2][4];
	const uint2 ow = REG ? sreg[0] : *reinterpret_cast<const uint2*>(slot + z5.own);
	const uint32_t sh0 = REG ? sreg[1].x : *reinterpret_cast<const uint32_t*>(slot + z5.sh0);
	if (__builtin_expect((sh0 & 8u) != 0, 0)) {
		const uint8_t* xs = xf() + (size_t)wig * 512 + 8 * lane;
#pragma unroll
		for (int hf = 0; hf < 2; ++hf) {
			const uint2 sv = *reinterpret_cast<const uint2*>(xs + hf * 256);
			SS[hf][0] = __byte_perm(sv.x, 0, 0x4240) * m16 + 0x6E806E80u;
			SS[hf][1] = __byte_perm(sv.x, 0, 0x4341) * m16 + 0x6E806E80u;
			SS[hf][2] = __byte_perm(sv.y, 0, 0x4240) * m16 + 0x6E806E80u;
			SS[hf][3] = __byte_perm(sv.y, 0, 0x4341) * m16 + 0x6E806E80u;
		}
	} else {
		SS[0][0] = (ow.x & 0x01F001F0u) | z5.cc;
		SS[0][1] = sc5_pair(ow.x, 5u, z5.cc);
		SS[0][2] = sc5_pair(ow.x, 10u, z5.cc);
		SS[1][0] = (ow.y & 0x01F001F0u) | z5.cc;
		SS[1][1] = sc5_pair(ow.y, 5u, z5.cc);
		SS[1][2] = sc5_pair(ow.y, 10u, z5.cc);
		SS[0][3] = (sh0 & 0x01F001F0u) | z5.cc;
		SS[1][3] = sc5_pair(sh0, 5u, z5.cc);
	}
#pragma unroll
	for (int hf = 0; hf < 2; ++hf) {
		const uint8_t* sl = slot + (2 * wig + hf) * 2048;
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const uint4 q = REG ? qreg[hf][i] : *reinterpret_cast<const uint4*>(sl + 512 * i + 16 * lane);
			const uint32_t s5 = SS[hf][i];
#pragma unroll
			for (int jj = 0; jj < 4; ++jj) {
				const uint32_t w = (&q.x)[jj];
				const uint32_t r0 = w & 0x81C081C0u;
				const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
				const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
				const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
				const uint32_t a0 = bmul_lo(r0, s5), a1 = bmul_hi(r1, s5), a2 = bmul_lo(r2, s5), a3 = bmul_hi(r3, s5);
				const int t = 4 * i + jj;
				if (hf == 0 && t < 8) mma_z(a8[t & 7], a0, a1, a2, a3, bc[hf][t >> 3].x, bc[hf][t >> 3].y);
				else mma_bf16(a8[t & 7], a0, a1, a2, a3, bc[hf][t >> 3].x, bc[hf][t >> 3].y);
			}
		}
	}
	const int qq = lane & 3;
	const float l0 = a8[0][0] + a8[1][1], l1 = a8[2][0] + a8[3][1], l2 = a8[4][0] + a8[5][1], l3 = a8[6][0] + a8[7][1];
	const float h0 = a8[0][2] + a8[1][3], h1 = a8[2][2] + a8[3][3], h2 = a8[4][2] + a8[5][3], h3 = a8[6][2] + a8[7][3];
	float vl = qq == 0 ? l0 : (qq == 1 ? l1 : (qq == 2 ? l2 : l3));
	float vh = qq == 0 ? h0 : (qq == 1 ? h1 : (qq == 2 ? h2 : h3));
	vl += __shfl_xor_sync(0xffffffffu, vl, 1);
	vh += __shfl_xor_sync(0xffffffffu, vh, 1);
	vl += __shfl_xor_sync(0xffffffffu, vl, 2);
	vh += __shfl_xor_sync(0xffffffffu, vh, 2);
	acc[0] = qq == 0 ? vl : 0.f;
	acc[1] = 0.f;
	acc[2] = qq == 0 ? vh : 0.f;
	acc[3] = 0.f;
}

template <class XF>
DEVI void unit_compute_bc(float (&acc)[4], const uint8_t* slot, const uint2 (&bc)[2][2], int wig, int lane, uint32_t m16, XF xf, const Sc5& z5) {
	uint4 qq[2][4];
	uint2 svv[2];
	unit_compute_t<false>(acc, slot, qq, svv, bc, wig, lane, m16, xf, z5);
}

// Experts for T = 1 launched before routing finishes: waits on ids_flag, then runs the chosen experts in one kernel.
__global__ void __launch_bounds__(NTHR, 1) mt_kernel(const Params p) {
	extern __shared__ __align__(128) uint8_t dsm[];
	__shared__ Smem s;
	const int tid = threadIdx.x;
	const int warp = tid >> 5;
	const int lane = tid & 31;
	const int G = gridDim.x;
	const int c = blockIdx.x;
	long long* st = (MT_STAMP && p.dbg) ? p.dbg + (size_t)c * NST : nullptr;
	long long* wd = ((MT_WD || MT_PK) && p.dbg && (threadIdx.x & 31) == 0) ? p.dbg + ((size_t)c * 20 + (threadIdx.x >> 5)) * 8 : nullptr;
	long long wdn = 0;
	if (MT_STAMP && st && tid == 0) st[0] = gtime();
	uint8_t* ring = dsm;
	float* part = reinterpret_cast<float*>(dsm + OFF_PART);
	if (tid == 0) {
		for (int i = 0; i < NSLOT; ++i) { mbar_init(su32(&s.full[i]), 1); mbar_init(su32(&s.empty[i]), MT_AA ? WPG * 32 : WPG); }
		for (int g = 0; g < NGRP; ++g)
			for (int i = 0; i < NEV; ++i) { mbar_init(su32(&s.rfull[g][i]), MT_AA ? WPG * 32 : WPG); mbar_init(su32(&s.rfree[g][i]), MT_AA ? 32 : 1); }
		s.rq_tail = 0;
		s.rq_done = 0;
		mbar_init(su32(&s.hbar), 1);
		s.hready = 0;
		for (int i = 0; i < NSLOT; ++i) s.uj[i] = -1;
		for (int i = 0; i < 4; ++i) s.tq[i] = -1;
		s.tcons = 0;
		for (int i = 0; i < NCW; ++i) s.g2need[i] = 0;
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	if (warp == 1) {
		if (lane == 0) { while (ld_acq(p.ids_flag) == 0) __nanosleep(32); }
		__syncwarp();
		unsigned arr = 0u;
		if (lane == 0) {
			arr = atomicInc(reinterpret_cast<unsigned*>(p.cnt + C_ARR), (unsigned)G * 16777216u - 1u);
			if (atomicAdd(p.cnt + C_FSEEN, 1) == G - 1) { p.cnt[C_FSEEN] = 0; *reinterpret_cast<volatile int*>(p.idsf_w) = 0; }
		}
		const int ep = (int)(__shfl_sync(0xffffffffu, arr, 0) / (unsigned)G);
		const int lsv = p.ls_ptr ? __ldcg(p.ls_ptr) : 0;
		int id = -1;
		float tv = 0.f;
		if (lane < 8) id = (__ldcg(p.topk + lane) - lsv) & 255;
		const bool loc = lane < 8 && (unsigned)id < 32u;
		const unsigned bal = __ballot_sync(0xffffffffu, loc);
		unsigned emask = 0u;
#pragma unroll
		for (int k = 0; k < 8; ++k) {
			const int ik = __shfl_sync(0xffffffffu, id, k);
			if ((bal >> k) & 1u) emask |= 1u << ik;
		}
		if (lane < 8) { s.ids[lane] = loc ? id : -1; s.tw[lane] = tv; }
		if (loc) {
			const int ei = __popc(emask & ((1u << id) - 1u));
			s.elist[ei] = id;
			s.epair[ei] = lane;
		}
		if (lane == 0) { s.D = __popc(emask); s.ep = ep; s.par = ep & 1; }
	} else if (warp == 2) {
		s.gs1[lane] = p.gs1[lane];
		s.gs2[lane] = p.gs2[lane];
	}
	__syncthreads();
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const int D = s.D;
	const int par = s.par;
	const int cb = par * CSET;
	const int ob = (par ^ 1) * CSET;
	const int U = D * UPE;
	if (MT_STAMP && st && tid == 0) st[1] = gtime();
	if (c == G - 1 && warp == 3) {
		p.cnt[ob + lane] = 0; p.cnt[ob + 32 + lane] = 0;
		p.ssq[ob + lane] = 0.f; p.ssq[ob + 32 + lane] = 0.f;
	}
	if (warp == PWARP) {
		if (lane == 0) {
			uint64_t pol;
			asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
			int j = 0;
			int nt = 0;
			auto issue = [&](int u) {
				const int sl = j % NSLOT;
				if (j >= NSLOT) mbar_wait_wd(su32(&s.empty[sl]), ((j / NSLOT) + 1) & 1, wd, 1, j, u);
				if (u < 0) { s.unit[sl] = -1; if (MT_PF) *reinterpret_cast<volatile int*>(&s.uj[sl]) = (j << 14) | 1; mbar_arrive(su32(&s.full[sl])); ++j; return; }
				const UInfo ui = udec(u, D);
				const int e = s.elist[ui.ei];
				s.unit[sl] = u;
				if (MT_PF) *reinterpret_cast<volatile int*>(&s.uj[sl]) = (j << 14) | (u + 2);
				const uint32_t fb = su32(&s.full[sl]);
				mbar_expect(fb, ui.g2 ? UNIT + 64 : UNIT);
				const uint8_t* src = p.wq + ((size_t)e * UPE + (ui.g2 ? UG1 + ui.idx : ui.idx)) * UNIT;
				bulk_copy(su32(ring + (size_t)sl * UNIT), src, UNIT, fb, pol);
				if (ui.g2) bulk_copy_nh(su32(&s.side[sl][0]), p.normw + ui.idx * 16, 64, fb);
				if (MT_STAMP && st && j == 0) st[2] = gtime();
				if (MT_UT && st && j < 32) { st[24 + j * 8] = u; st[24 + j * 8 + 1] = gtime(); }
				++j;
			};
			const int S = min(U, ((U * p.spct) / 100 / G) * G);
			for (int u = c; u < S; u += G) issue(u);
			asm volatile("griddepcontrol.wait;" ::: "memory");
			if (S < U && MT_TQ && MT_IE) {
				int k = 0;
				for (;;) {
					int w;
					while (((w = *reinterpret_cast<volatile int*>(&s.tq[k & 3])) >> 14) != k) {}
					const int u = S + (w & 16383);
					++k;
					if (u >= U) break;
					++nt;
					issue(u);
					*reinterpret_cast<volatile int*>(&s.tcons) = k;
				}
			} else if (S < U) {
				unsigned r;
				asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(r) : "l"(p.cnt + cb + C_TICK) : "memory");
				for (;;) {
					const int u = S + (int)r;
					if (u >= U) break;
					++nt;
					asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(r) : "l"(p.cnt + cb + C_TICK) : "memory");
					issue(u);
				}
			}
			issue(-1);
			issue(-1);
			pk_rec(wd, 13, j, nt, 0, 0);
			if (MT_STAMP && st) { st[12] = j; st[13] = nt; st[14] = 0; }
		}
	} else if (MT_TQ && MT_IE && warp == EWARP) {
		if (lane == 0) {
			const int S = min(U, ((U * p.spct) / 100 / G) * G);
			if (S < U) {
				for (int k = 0;; ++k) {
					while (k - *reinterpret_cast<volatile int*>(&s.tcons) >= MT_TQD) __nanosleep(32);
					unsigned r;
					asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(r) : "l"(p.cnt + cb + C_TICK) : "memory");
					*reinterpret_cast<volatile int*>(&s.tq[k & 3]) = (k << 14) | (int)min(r, 16383u);
					if (S + (int)r >= U) break;
				}
			}
		}
	} else if (warp == EWARP && !MT_IE) {
		int ev0 = 0, ev1 = 0;
		bool dn0 = false, dn1 = false;
		int nq = 0;
		while (!(dn0 && dn1)) {
			wd_hit(wd, wdn, 4, ev0, ev1, dn0 * 2 + dn1, nq);
#pragma unroll
			for (int g = 0; g < NGRP; ++g) {
				if (g == 0 ? dn0 : dn1) continue;
				const int ev = g == 0 ? ev0 : ev1;
				const int pp = ev % NEV;
				int rdy = mbar_test(su32(&s.rfull[g][pp]), (ev / NEV) & 1) ? 1 : 0;
				rdy = __shfl_sync(0xffffffffu, rdy, 0);
				if (!rdy) continue;
				if (g == 0) ++ev0; else ++ev1;
				pk_rec(wd, 4, ev0, ev1, g, nq);
				const Meta m = s.meta[g][pp];
				if (m.u < 0) { if (g == 0) dn0 = true; else dn1 = true; continue; }
				const UInfo ui = udec(m.u, D);
				const int e = s.elist[ui.ei];
				const int pr = s.epair[ui.ei];
				const float4* rb4 = reinterpret_cast<const float4*>(part) + (g * NEV + pp) * WPG * 32 + lane;
				float4 av = rb4[0];
#pragma unroll
				for (int w = 1; w < WPG; ++w) {
					const float4 v = rb4[w * 32];
					av.x += v.x; av.y += v.y; av.z += v.z; av.w += v.w;
				}
				const int gq = lane >> 2;
				float nwa = 0.f, nwb = 0.f;
				if (ui.g2) { nwa = s.evnw[g][pp][gq]; nwb = s.evnw[g][pp][gq + 8]; }
				if (MT_AA) {
					mbar_arrive(su32(&s.rfree[g][pp]));
				} else {
					__syncwarp();
					if (lane == 0) mbar_arrive(su32(&s.rfree[g][pp]));
				}
				if (!ui.g2) {
					const float gs = s.gs1[e];
					const float g0 = av.x * gs, u0 = av.z * gs;
					const float v0 = g0 / (1.f + __expf(-g0)) * u0;
					const float o0 = __shfl_xor_sync(0xffffffffu, v0, 4);
					if ((lane & 3) == 0 && (gq & 1) == 0) {
						__nv_bfloat162 pk = __floats2bfloat162_rn(v0, o0);
						if (MT_HQ) {
							const unsigned long long wv = ((unsigned long long)((uint32_t)s.ep + 1u) << 32) | *reinterpret_cast<uint32_t*>(&pk);
							sth(reinterpret_cast<unsigned long long*>(p.hbuf) + (size_t)e * (H / 2) + ui.idx * 4 + (gq >> 1), wv);
						} else {
							*reinterpret_cast<__nv_bfloat162*>(p.hbuf + (size_t)e * H + ui.idx * 8 + gq) = pk;
						}
					}
					__syncwarp();
					if (!MT_HQ && lane == 0) {
						pk_rec(wd, 5, nq, 0, 0, 0);
						{ long long n5 = 0; while (nq - ld_acq_cta(&s.rq_done) >= NRQ) wd_hit(wd, n5, 5, nq, 0, 0, 0); }
						s.rq[nq & (NRQ - 1)] = e;
						++nq;
						st_rel_cta(&s.rq_tail, nq);
					}
					__syncwarp();
				} else {
					const float gs = s.gs2[e];
					const int r0 = ui.idx * 16 + gq, r1 = r0 + 8;
					const float y0 = av.x * nwa * gs, y1 = av.z * nwb * gs;
					float q0 = y0 * y0 + y1 * y1;
					if ((lane & 3) == 0) {
						if (MT_LAYER) { p.Yl[(size_t)s.posv[pr] * H + r0] = y0; p.Yl[(size_t)s.posv[pr] * H + r1] = y1; }
						else { p.Y[(size_t)pr * H + r0] = y0; p.Y[(size_t)pr * H + r1] = y1; }
					}
#pragma unroll
					for (int o = 4; o < 32; o <<= 1) q0 += __shfl_xor_sync(0xffffffffu, q0, o);
					if (lane == 0) { if (MT_LAYER) atomicAdd(p.ssql + s.posv[pr], q0); else atomicAdd(p.ssq + cb + pr * 8 + (ui.idx & 7), q0); }
					__syncwarp();
				}
				if (MT_UT && st && lane == 0 && m.j < 32) st[24 + m.j * 8 + 5] = gtime();
			}
		}
		__threadfence();
		__syncwarp();
		if (lane == 0) {
			atomicAdd(p.cnt + cb + C_DONE, 1);
			pk_rec(wd, 14, ev0, ev1, nq, 0);
			st_rel_cta(&s.rq_tail, nq | (1 << 30));
		}
		if (MT_STAMP && st && lane == 0) st[6] = gtime();
	} else if (warp == RWARP) {
		if (D > 0) {
			const uint32_t tag = (uint32_t)s.ep + 1u;
			const int k0 = D > NHE ? D - NHE : 0;
			int hph = 0;
			int rmask = 0;
			for (int k = k0; k < D; ++k) {
				const unsigned long long* src = reinterpret_cast<const unsigned long long*>(p.hbuf) + (size_t)s.elist[k] * (H / 2);
				uint8_t* dst = dsm + OFF_HE + (k - k0) * 16384;
				{
					int lz = 0;
					if (lane == 0) { while ((uint32_t)(ldcg2q(src + (H / 2) - 2).y >> 32) != tag) __nanosleep(512); lz = 1; }
					(void)__shfl_sync(0xffffffffu, lz, 0);
				}
				for (;;) {
					const ulonglong2 v0 = ldcg2q(src + lane * 64);
					const ulonglong2 v1 = ldcg2q(src + lane * 64 + 62);
					const bool sok = (uint32_t)(v0.x >> 32) == tag && (uint32_t)(v0.y >> 32) == tag && (uint32_t)(v1.x >> 32) == tag && (uint32_t)(v1.y >> 32) == tag;
					if (__all_sync(0xffffffffu, sok)) break;
					__nanosleep(256);
				}
				for (;;) {
					asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
					__syncwarp();
					if (lane == 0) { mbar_expect(su32(&s.hbar), 16384); bulk_copy_nh(su32(dst), src, 16384, su32(&s.hbar)); }
					mbar_wait(su32(&s.hbar), hph);
					hph ^= 1;
					bool ok = true;
					const ulonglong2* w = reinterpret_cast<const ulonglong2*>(dst) + lane;
#pragma unroll 8
					for (int i = 0; i < 32; ++i) {
						const ulonglong2 v = w[i * 32];
						ok = ok && (uint32_t)(v.x >> 32) == tag && (uint32_t)(v.y >> 32) == tag;
					}
					if (__all_sync(0xffffffffu, ok)) break;
					__nanosleep(256);
				}
				rmask |= 1 << (k - k0);
				__syncwarp();
				if (lane == 0) st_rel_cta(&s.hready, rmask);
			}
		}
		if (MT_DW) {
			const uint32_t tag = (uint32_t)s.ep + 1u;
			uint8_t* hsb = dsm + OFF_HS;
			int hph = 0;
			for (int k = 0; k < D; ++k) {
				for (;;) {
					int mn = 1 << 30;
					if (lane < NCW) mn = ld_acq_cta(&s.g2need[lane]);
#pragma unroll
					for (int o = 16; o > 0; o >>= 1) mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o));
					if (mn >= k - 1) break;
					__nanosleep(128);
				}
				const unsigned long long* src = reinterpret_cast<const unsigned long long*>(p.hbuf) + (size_t)s.elist[k] * (H / 2);
				if (lane == 0) {
					for (;;) {
						const ulonglong2 v = ldcg2q(src + 2046);
						if ((uint32_t)(v.x >> 32) == tag && (uint32_t)(v.y >> 32) == tag) break;
						__nanosleep(256);
					}
				}
				__syncwarp();
				uint8_t* dst = hsb + (k & 1) * 16384;
				for (;;) {
					asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
					if (lane == 0) { mbar_expect(su32(&s.hbar), 16384); bulk_copy_nh(su32(dst), src, 16384, su32(&s.hbar)); }
					mbar_wait(su32(&s.hbar), hph);
					hph ^= 1;
					bool ok = true;
					const ulonglong2* w = reinterpret_cast<const ulonglong2*>(dst) + lane;
#pragma unroll 8
					for (int i = 0; i < 32; ++i) {
						const ulonglong2 v = w[i * 32];
						ok = ok && (uint32_t)(v.x >> 32) == tag && (uint32_t)(v.y >> 32) == tag;
					}
					if (__all_sync(0xffffffffu, ok)) break;
					__nanosleep(512);
				}
				__syncwarp();
				if (lane == 0) st_rel_cta(&s.hready, k + 1);
			}
		} else if (!MT_HQ && lane == 0) {
			int head = 0;
			int cntv[8];
#pragma unroll
			for (int k = 0; k < 8; ++k) cntv[k] = 0;
			for (;;) {
				const int tv = ld_acq_cta(&s.rq_tail);
				wd_hit(wd, wdn, 6, tv, head, 0, 0);
				const int t = tv & ((1 << 30) - 1);
				if (t != head) {
					for (int k = head; k < t; ++k) {
						const int e = s.rq[k & (NRQ - 1)];
#pragma unroll
						for (int q = 0; q < 8; ++q) if (q < D && s.elist[q] == e) cntv[q] += 1;
					}
					asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll
					for (int q = 0; q < 8; ++q) {
						if (cntv[q]) {
							if (MT_STAMP && st && q == D - 1) st[15] = gtime();
							if (MT_UT && st) st[280 + q] = gtime();
							atomicAdd(p.cnt + cb + C_G1 + s.elist[q], cntv[q]);
							cntv[q] = 0;
						}
					}
					head = t;
					st_rel_cta(&s.rq_done, head);
					pk_rec(wd, 6, t, head, 0, 0);
				} else if (tv >> 30) {
					pk_rec(wd, 16, t, head, 0, 0);
					break;
				}
			}
		}
	} else if (warp < NCW) {
		const int grp = warp / WPG;
		const int wig = warp % WPG;
		const Sc5 z5 = {(uint32_t)(OFF_OWN + wig * 256 + 8 * lane), (uint32_t)(OFF_SH + wig * 128 + 4 * lane), 0u, 0u, 0u, p.m16 * 0x07C007C0u};
		float acc[4];
		int ev = 0;
		int cseg = -1;
		int bkind = -1;
		int pfseg = -1;
		uint8_t* pfb = dsm + OFF_PF + (size_t)warp * 2048;
		uint2 bc[2][2];
		__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(dsm + OFF_XS);
		asm volatile("griddepcontrol.wait;" ::: "memory");
		{
			const float4 pg0 = __ldg(reinterpret_cast<const float4*>(p.pn_g) + tid * 2);
			const float4 pg1 = __ldg(reinterpret_cast<const float4*>(p.pn_g) + tid * 2 + 1);
			const int psel = __ldcg(p.ids_flag + 8);
			const float4* prow = reinterpret_cast<const float4*>(p.pn_acc + (size_t)(8 + psel) * H);
			const float4 pv0 = __ldcg(prow + tid * 2), pv1 = __ldcg(prow + tid * 2 + 1);
			float pss = pv0.x * pv0.x + pv0.y * pv0.y + pv0.z * pv0.z + pv0.w * pv0.w +
				pv1.x * pv1.x + pv1.y * pv1.y + pv1.z * pv1.z + pv1.w * pv1.w;
#pragma unroll
			for (int o = 16; o > 0; o >>= 1) pss += __shfl_xor_sync(0xffffffffu, pss, o);
			if (lane == 0) s.red[warp] = pss;
			if (tid < 8) s.posv[tid] = __ldcg(p.pos + tid);
			asm volatile("bar.sync 3, %0;" :: "r"(NCW * 32) : "memory");
			float ptot = 0.f;
#pragma unroll
			for (int w = 0; w < NCW; ++w) ptot += s.red[w];
			const float pr = rsqrtf(ptot * (1.f / 4096.f) + 1e-5f);
			__nv_bfloat162 q0 = __floats2bfloat162_rn(pv0.x * pr * pg0.x, pv0.y * pr * pg0.y);
			__nv_bfloat162 q1 = __floats2bfloat162_rn(pv0.z * pr * pg0.z, pv0.w * pr * pg0.w);
			__nv_bfloat162 q2 = __floats2bfloat162_rn(pv1.x * pr * pg1.x, pv1.y * pr * pg1.y);
			__nv_bfloat162 q3 = __floats2bfloat162_rn(pv1.z * pr * pg1.z, pv1.w * pr * pg1.w);
			uint4 qv;
			qv.x = *reinterpret_cast<uint32_t*>(&q0); qv.y = *reinterpret_cast<uint32_t*>(&q1);
			qv.z = *reinterpret_cast<uint32_t*>(&q2); qv.w = *reinterpret_cast<uint32_t*>(&q3);
			*reinterpret_cast<uint4*>(xs + tid * 8) = qv;
			asm volatile("bar.sync 3, %0;" :: "r"(NCW * 32) : "memory");
		}
		if (D > 0) {
			load_bc_s(bc[0], xs, 2 * wig, lane);
			load_bc_s(bc[1], xs, 2 * wig + 1, lane);
			bkind = 0;
		}
		long long tfw = 0, tdep = 0, tcmp = 0, trf = 0;
		int nun = 0;
		for (int j = grp;; j += NGRP) {
			const int sl = j % NSLOT;
			long long t0 = 0;
			if (MT_STAMP && st && wig == 0) t0 = clock64();
			mbar_wait_wd(su32(&s.full[sl]), (j / NSLOT) & 1, wd, 7, j, nun);
			if (MT_STAMP && st && wig == 0) tfw += clock64() - t0;
			const int u = s.unit[sl];
			if (u < 0) { pk_rec(wd, 15, j, nun, 0, 0); break; }
			if (MT_STAMP && st && wig == 0 && lane == 0 && grp == 0) { const long long t = gtime(); if (nun == 0) st[3] = t; st[4] = t; }
			if (MT_UT && st && wig == 0 && lane == 0 && j < 32) { st[24 + j * 8 + 2] = gtime(); st[24 + j * 8 + 6] = grp; }
			const UInfo ui = udec(u, D);
			const int seg = ui.g2 * 32 + ui.ei;
			float nwa_e = 0.f, nwb_e = 0.f;
			uint4 qq[2][4];
			uint2 svv[2];
			if (MT_ER && MT_IE) {
				unit_load(qq, svv, ring + (size_t)sl * UNIT, wig, lane);
				if (ui.g2 && wig == (ev & (WPG - 1))) { nwa_e = s.side[sl][lane >> 2]; nwb_e = s.side[sl][(lane >> 2) + 8]; }
				if (MT_AA) {
					mbar_arrive(su32(&s.empty[sl]));
				} else {
					__syncwarp();
					if (lane == 0) mbar_arrive(su32(&s.empty[sl]));
				}
			}
			if (seg != cseg) {
				cseg = seg;
				long long t1 = 0;
				if (MT_STAMP && st && wig == 0) t1 = clock64();
				if (!ui.g2) {
					if (bkind != 0) {
						load_bc_s(bc[0], reinterpret_cast<const __nv_bfloat16*>(dsm + OFF_XS), 2 * wig, lane);
						load_bc_s(bc[1], reinterpret_cast<const __nv_bfloat16*>(dsm + OFF_XS), 2 * wig + 1, lane);
						bkind = 0;
					}
				} else {
					const int e = s.elist[ui.ei];
					pk_rec(wd, 9, j, e, 0, 0);
					const bool stl = MT_STAMP && st && wig == 0 && lane == 0 && ui.ei == D - 1 && st[10] == 0;
					if (stl) st[10] = gtime();
					if (MT_DW) {
						if (lane == 0) {
							st_rel_cta(&s.g2need[warp], ui.ei);
							while (ld_acq_cta(&s.hready) <= ui.ei) __nanosleep(32);
						}
						__syncwarp();
						(void)ld_acq_cta(&s.hready);
						const uint8_t* hsb = dsm + OFF_HS + (ui.ei & 1) * 16384;
#pragma unroll
						for (int hf = 0; hf < 2; ++hf) {
							const int wi = (256 * (2 * wig + hf) + 64 * (lane & 3) + 4 * (lane >> 2)) >> 1;
							const ulonglong2 a = *reinterpret_cast<const ulonglong2*>(hsb + (size_t)wi * 8);
							const ulonglong2 b = *reinterpret_cast<const ulonglong2*>(hsb + (size_t)(wi + 16) * 8);
							bc[hf][0] = make_uint2((uint32_t)a.x, (uint32_t)a.y);
							bc[hf][1] = make_uint2((uint32_t)b.x, (uint32_t)b.y);
						}
						if (stl) st[11] = gtime();
					} else if (MT_HQ) {
						const unsigned long long* hq = reinterpret_cast<const unsigned long long*>(p.hbuf) + (size_t)e * (H / 2);
						const uint32_t tag = (uint32_t)s.ep + 1u;
						bool got = false;
						if (MT_PF && pfseg == seg) got = __all_sync(0xffffffffu, pf_take(bc, pfb, lane, tag));
						if (MT_UT && st && wig == 0 && lane == 0 && j < 32) st[24 + j * 8 + 7] = MT_PF ? (got ? 1 : (pfseg == seg ? 2 : 3)) : 0;
						pfseg = -1;
						{
							const int k0 = D > NHE ? D - NHE : 0;
							const int sk = ui.ei - k0;
							const int hr = sk >= 0 ? ld_acq_cta(&s.hready) : 0;
							if (__all_sync(0xffffffffu, sk >= 0 && ((hr >> sk) & 1))) {
								const uint8_t* hsb = dsm + OFF_HE + (size_t)sk * 16384;
#pragma unroll
								for (int hf = 0; hf < 2; ++hf) {
									const int wi = (256 * (2 * wig + hf) + 64 * (lane & 3) + 4 * (lane >> 2)) >> 1;
									const ulonglong2 x0 = *reinterpret_cast<const ulonglong2*>(hsb + (size_t)wi * 8);
									const ulonglong2 x1 = *reinterpret_cast<const ulonglong2*>(hsb + (size_t)(wi + 16) * 8);
									bc[hf][0] = make_uint2((uint32_t)x0.x, (uint32_t)x0.y);
									bc[hf][1] = make_uint2((uint32_t)x1.x, (uint32_t)x1.y);
								}
								got = true;
							}
						}
						if (!got) for (;;) {
							const bool ok0 = ldh_try(bc[0], hq, 2 * wig, lane, tag);
							const bool ok1 = ldh_try(bc[1], hq, 2 * wig + 1, lane, tag);
							if (__all_sync(0xffffffffu, ok0 && ok1)) break;
							__nanosleep(MT_NS);
						}
						if (stl) st[11] = gtime();
					} else {
						const int* cp = p.cnt + cb + C_G1 + e;
						if (lane == 0) { while (ld_acq(cp) < UG1) __nanosleep(MT_NS); }
						if (stl) st[11] = gtime();
						__syncwarp();
						(void)ld_acq(cp);
						const __nv_bfloat16* hr = p.hbuf + (size_t)e * H;
						load_bc_h(bc[0], hr, 2 * wig, lane);
						load_bc_h(bc[1], hr, 2 * wig + 1, lane);
					}
					bkind = 1;
				}
				if (MT_STAMP && st && wig == 0) tdep += clock64() - t1;
			}
			auto peek = [&]() {
				if (!MT_PF || pfseg >= 0) return;
				const int jn = j + NGRP;
				int un = -2;
				if (lane == 0) { const int w = *reinterpret_cast<volatile int*>(&s.uj[jn % NSLOT]); if ((w >> 14) == jn) un = (w & 16383) - 2; }
				un = __shfl_sync(0xffffffffu, un, 0);
				if (un < 0) return;
				const UInfo un_i = udec(un, D);
				const int sn = un_i.g2 * 32 + un_i.ei;
				if (!un_i.g2 || sn == seg) return;
				pf_issue(pfb, reinterpret_cast<const unsigned long long*>(p.hbuf) + (size_t)s.elist[un_i.ei] * (H / 2), wig, lane);
				pfseg = sn;
			};
			peek();
			if (MT_UT && st && wig == 0 && lane == 0 && j < 32) st[24 + j * 8 + 3] = gtime();
			long long t2 = 0;
			if (MT_STAMP && st && wig == 0) t2 = clock64();
			auto xf5 = [&]() { return p.xsc + ((size_t)s.elist[ui.ei] * UPE + (ui.g2 ? UG1 + ui.idx : ui.idx)) * 4096; };
			if (MT_ER && MT_IE) {
				unit_compute_t<true>(acc, ring + (size_t)sl * UNIT, qq, svv, bc, wig, lane, p.m16, xf5, z5);
			} else {
				unit_compute_bc(acc, ring + (size_t)sl * UNIT, bc, wig, lane, p.m16, xf5, z5);
			}
			if (MT_STAMP && st && wig == 0) tcmp += clock64() - t2;
			peek();
			if (MT_UT && st && wig == 0 && lane == 0 && j < 32) st[24 + j * 8 + 4] = gtime();
			const int pp = ev % NEV;
			if (MT_IE) {
				const int ew = ev & (WPG - 1);
				float nwa = 0.f, nwb = 0.f;
				if (MT_ER) { nwa = nwa_e; nwb = nwb_e; }
				else if (wig == ew && ui.g2) { nwa = s.side[sl][lane >> 2]; nwb = s.side[sl][(lane >> 2) + 8]; }
				reinterpret_cast<float4*>(part)[((grp * NEV + pp) * WPG + wig) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
				if (MT_ER) {
				} else if (MT_AA) {
					mbar_arrive(su32(&s.empty[sl]));
				} else {
					__syncwarp();
					if (lane == 0) mbar_arrive(su32(&s.empty[sl]));
				}
				asm volatile("bar.sync %0, %1;" :: "r"(1 + grp), "r"(WPG * 32) : "memory");
				if (wig == ew) {
					const int e = s.elist[ui.ei];
					const int pr = s.epair[ui.ei];
					const float4* rb4 = reinterpret_cast<const float4*>(part) + (grp * NEV + pp) * WPG * 32 + lane;
					float4 av = rb4[0];
#pragma unroll
					for (int w = 1; w < WPG; ++w) {
						const float4 v = rb4[w * 32];
						av.x += v.x; av.y += v.y; av.z += v.z; av.w += v.w;
					}
					const int gq = lane >> 2;
					if (!ui.g2) {
						const float gs = s.gs1[e];
						const float g0 = av.x * gs, u0 = av.z * gs;
						const float v0 = g0 / (1.f + __expf(-g0)) * u0;
						const float o0 = __shfl_xor_sync(0xffffffffu, v0, 4);
						if ((lane & 3) == 0 && (gq & 1) == 0) {
							__nv_bfloat162 pk = __floats2bfloat162_rn(v0, o0);
							const unsigned long long wv = ((unsigned long long)((uint32_t)s.ep + 1u) << 32) | *reinterpret_cast<uint32_t*>(&pk);
							sth(reinterpret_cast<unsigned long long*>(p.hbuf) + (size_t)e * (H / 2) + ui.idx * 4 + (gq >> 1), wv);
						}
					} else {
						const float gs = s.gs2[e];
						const int r0 = ui.idx * 16 + gq, r1 = r0 + 8;
						const float y0 = av.x * nwa * gs, y1 = av.z * nwb * gs;
						float q0 = y0 * y0 + y1 * y1;
						if ((lane & 3) == 0) {
							if (MT_LAYER) { p.Yl[(size_t)s.posv[pr] * H + r0] = y0; p.Yl[(size_t)s.posv[pr] * H + r1] = y1; }
							else { p.Y[(size_t)pr * H + r0] = y0; p.Y[(size_t)pr * H + r1] = y1; }
						}
#pragma unroll
						for (int o = 4; o < 32; o <<= 1) q0 += __shfl_xor_sync(0xffffffffu, q0, o);
						if (lane == 0) { if (MT_LAYER) atomicAdd(p.ssql + s.posv[pr], q0); else atomicAdd(p.ssq + cb + pr * 8 + (ui.idx & 7), q0); }
					}
					if (MT_UT && st && lane == 0 && j < 32) st[24 + j * 8 + 5] = gtime();
				}
			} else {
				if (ev >= NEV) {
					long long t3 = 0;
					if (MT_STAMP && st && wig == 0) t3 = clock64();
					mbar_wait_wd(su32(&s.rfree[grp][pp]), ((ev / NEV) + 1) & 1, wd, 10, j, ev);
					if (MT_STAMP && st && wig == 0) trf += clock64() - t3;
				}
				reinterpret_cast<float4*>(part)[((grp * NEV + pp) * WPG + wig) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
				if (wig == 0) {
					if (lane < 16) s.evnw[grp][pp][lane] = s.side[sl][lane];
					if (lane == 0) s.meta[grp][pp] = Meta{u, j};
				}
				if (MT_AA) {
					mbar_arrive(su32(&s.rfull[grp][pp]));
					mbar_arrive(su32(&s.empty[sl]));
				} else {
					__syncwarp();
					if (lane == 0) { mbar_arrive(su32(&s.rfull[grp][pp])); mbar_arrive(su32(&s.empty[sl])); }
				}
			}
			++ev;
			++nun;
		}
		if (!MT_IE) {
			const int pp = ev % NEV;
			if (ev >= NEV) mbar_wait_wd(su32(&s.rfree[grp][pp]), ((ev / NEV) + 1) & 1, wd, 12, -1, ev);
			if (wig == 0 && lane == 0) s.meta[grp][pp] = Meta{-1, 0};
			if (MT_AA) {
				mbar_arrive(su32(&s.rfull[grp][pp]));
			} else {
				__syncwarp();
				if (lane == 0) mbar_arrive(su32(&s.rfull[grp][pp]));
			}
		}
		if (MT_DW && lane == 0) st_rel_cta(&s.g2need[warp], 1 << 20);
		if (MT_STAMP && st && wig == 0 && lane == 0) {
			const int o = grp ? 20 : 16;
			st[o] = tfw; st[o + 1] = tdep; st[o + 2] = tcmp; st[o + 3] = trf;
			if (grp == 0) { st[5] = gtime(); st[9] = nun; }
		}
	}
	if (MT_LAYER) return;
	__syncthreads();
	if (tid == 0) {
		pk_rec(wd, 11, 0, s.ep, cb, 0);
		if (MT_IE) {
			__threadfence();
			atomicAdd(p.cnt + cb + C_DONE, 1);
			if (MT_STAMP && st) st[6] = gtime();
		}
		{ long long n11 = 0; while (ld_acq(p.cnt + cb + C_DONE) < G) wd_hit(wd, n11, 11, ld_acq(p.cnt + cb + C_DONE), s.ep, cb, 0); }
		if (MT_STAMP && st) st[7] = gtime();
		if (c == 0) p.epoch[0] = s.ep + 1;
	}
	__syncthreads();
	if (c < H / 32 && tid < 8) {
		const int col = c * 32 + 4 * tid;
		float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
		float sc[8];
		uint4 yv[8];
#pragma unroll
		for (int k = 0; k < 8; ++k) {
			sc[k] = 0.f;
			yv[k] = make_uint4(0u, 0u, 0u, 0u);
			if (s.ids[k] >= 0) {
				const uint4 qa = ldcg4(p.ssq + cb + k * 8);
				const uint4 qb = ldcg4(p.ssq + cb + k * 8 + 4);
				const float qv = ((__uint_as_float(qa.x) + __uint_as_float(qa.y)) + (__uint_as_float(qa.z) + __uint_as_float(qa.w)))
					+ ((__uint_as_float(qb.x) + __uint_as_float(qb.y)) + (__uint_as_float(qb.z) + __uint_as_float(qb.w)));
				sc[k] = s.tw[k] * rsqrtf(qv * (1.0f / H) + 1e-8f);
				yv[k] = ldcg4(p.Y + (size_t)k * H + col);
			}
		}
#pragma unroll
		for (int k = 0; k < 8; ++k) {
			o.x = fmaf(sc[k], __uint_as_float(yv[k].x), o.x); o.y = fmaf(sc[k], __uint_as_float(yv[k].y), o.y);
			o.z = fmaf(sc[k], __uint_as_float(yv[k].z), o.z); o.w = fmaf(sc[k], __uint_as_float(yv[k].w), o.w);
		}
		__nv_bfloat162 lo = __floats2bfloat162_rn(o.x, o.y), hi = __floats2bfloat162_rn(o.z, o.w);
		uint2 pk;
		pk.x = *reinterpret_cast<uint32_t*>(&lo);
		pk.y = *reinterpret_cast<uint32_t*>(&hi);
		*reinterpret_cast<uint2*>(p.out + col) = pk;
	}
	if (MT_STAMP && st && tid == 0) st[8] = gtime();
}

}

void mt_layer(torch::Tensor topk, torch::Tensor ids_flag, torch::Tensor ls, torch::Tensor pn_acc, torch::Tensor pn_g,
	torch::Tensor pos, torch::Tensor wq, torch::Tensor xsc, torch::Tensor normw, torch::Tensor gs1, torch::Tensor gs2,
	torch::Tensor cnt, torch::Tensor ssq_own, torch::Tensor hbuf, torch::Tensor Y, torch::Tensor ssq,
	int64_t spct) {
	static int nsm = 0;
	if (nsm == 0) {
		int dev;
		cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
		const cudaError_t e = cudaFuncSetAttribute(mt::mt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, mt::SMEM_DYN);
		TORCH_CHECK(e == cudaSuccess, "mt smem attribute: ", cudaGetErrorString(e));
	}
	TORCH_CHECK(topk.size(0) == 1, "mt_layer: T == 1 only");
	TORCH_CHECK(cnt.numel() >= mt::C_FSEEN + 1 && ssq_own.numel() >= 2 * mt::CSET, "mt_layer: scratch sizes");
	mt::Params p = {};
	p.wq = wq.data_ptr<uint8_t>();
	p.xsc = xsc.data_ptr<uint8_t>();
	p.normw = normw.data_ptr<float>();
	p.gs1 = gs1.data_ptr<float>();
	p.gs2 = gs2.data_ptr<float>();
	p.hbuf = reinterpret_cast<__nv_bfloat16*>(hbuf.data_ptr());
	p.ssq = ssq_own.data_ptr<float>();
	p.cnt = cnt.data_ptr<int>();
	p.dbg = nullptr;
	p.spct = (int)spct;
	p.m16 = 16u;
	p.ids_flag = ids_flag.data_ptr<int>();
	p.idsf_w = ids_flag.data_ptr<int>();
	p.topk = topk.data_ptr<int>();
	p.ls_ptr = ls.numel() > 0 ? ls.data_ptr<int>() : nullptr;
	p.pn_acc = pn_acc.data_ptr<float>();
	p.pn_g = pn_g.data_ptr<float>();
	p.pos = pos.data_ptr<int>();
	p.Yl = Y.data_ptr<float>();
	p.ssql = ssq.data_ptr<float>();
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(nsm);
	cfg.blockDim = dim3(mt::NTHR);
	cfg.dynamicSmemBytes = mt::SMEM_DYN;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at;
	cfg.numAttrs = 1;
	const cudaError_t le = cudaLaunchKernelEx(&cfg, mt::mt_kernel, p);
	TORCH_CHECK(le == cudaSuccess, "mt_layer launch: ", cudaGetErrorString(le));
}

std::vector<int64_t> mt_attrs() {
	cudaFuncAttributes a;
	cudaFuncGetAttributes(&a, mt::mt_kernel);
	return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, (int64_t)mt::SMEM_DYN};
}

void mt_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wq, torch::Tensor normw,
	torch::Tensor gs1, torch::Tensor gs2, torch::Tensor cnt, torch::Tensor ssq, torch::Tensor hbuf,
	torch::Tensor epoch, torch::Tensor Y, torch::Tensor out, torch::Tensor dbg, int64_t spct, int64_t pdl) {
	static int nsm = 0;
	if (nsm == 0) {
		int dev;
		cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
		const cudaError_t e = cudaFuncSetAttribute(mt::mt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, mt::SMEM_DYN);
		TORCH_CHECK(e == cudaSuccess, "mt smem attribute: ", cudaGetErrorString(e));
	}
	TORCH_CHECK(x.size(0) == 1, "mt: M == 1 only");
	TORCH_CHECK(cnt.numel() >= 2 * mt::CSET && ssq.numel() >= 2 * mt::CSET, "mt: scratch sizes");
	mt::Params p;
	p.wq = wq.data_ptr<uint8_t>();
	p.xsc = nullptr;
	p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
	p.ids = ids.data_ptr<int>();
	p.tw = tw.data_ptr<float>();
	p.normw = normw.data_ptr<float>();
	p.gs1 = gs1.data_ptr<float>();
	p.gs2 = gs2.data_ptr<float>();
	p.hbuf = reinterpret_cast<__nv_bfloat16*>(hbuf.data_ptr());
	p.epoch = epoch.data_ptr<int>();
	p.Y = Y.data_ptr<float>();
	p.ssq = ssq.data_ptr<float>();
	p.cnt = cnt.data_ptr<int>();
	p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
	p.dbg = dbg.numel() > 0 ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
	p.spct = (int)spct;
	p.m16 = 16u;
	if (pdl) {
		cudaLaunchConfig_t cfg = {};
		cfg.gridDim = dim3(nsm);
		cfg.blockDim = dim3(mt::NTHR);
		cfg.dynamicSmemBytes = mt::SMEM_DYN;
		cfg.stream = at::cuda::getCurrentCUDAStream();
		cudaLaunchAttribute at[1];
		at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		at[0].val.programmaticStreamSerializationAllowed = 1;
		cfg.attrs = at;
		cfg.numAttrs = 1;
		const cudaError_t le = cudaLaunchKernelEx(&cfg, mt::mt_kernel, p);
		TORCH_CHECK(le == cudaSuccess, "mt pdl launch: ", cudaGetErrorString(le));
	} else {
		mt::mt_kernel<<<nsm, mt::NTHR, mt::SMEM_DYN, at::cuda::getCurrentCUDAStream()>>>(p);
	}
	const cudaError_t e = cudaGetLastError();
	TORCH_CHECK(e == cudaSuccess, "mt launch: ", cudaGetErrorString(e));
}
"""

_MRM_CPP = r"""
void mt_layer(torch::Tensor topk, torch::Tensor ids_flag, torch::Tensor ls, torch::Tensor pn_acc, torch::Tensor pn_g,
	torch::Tensor pos, torch::Tensor wq, torch::Tensor xsc, torch::Tensor normw, torch::Tensor gs1, torch::Tensor gs2,
	torch::Tensor cnt, torch::Tensor ssq_own, torch::Tensor hbuf, torch::Tensor Y, torch::Tensor ssq,
	int64_t spct);
"""

_MRM_EXT = None
_MRM_SPCT = 10

def _mrm_ext():
	return _moe_ext()

_MRM_PLACE = {
	0: ((15, 8, 7, 6), (31, 24, 23, 22)),
	1: ((18, 11, 10, 9), (2, 27, 26, 25)),
	2: ((21, 14, 13, 12), (5, 30, 29, 28)),
	3: ((3, 1, 0, 4), (19, 17, 16, 20)),
}

def _mrm_place(code, reg, half):
	ps, pe1, pe0, pm = _MRM_PLACE[reg][half]
	return ((((code >> 3) & 1) << ps) | (((code >> 2) & 1) << pe1) | (((code >> 1) & 1) << pe0)
		| ((code & 1) << pm))

def _mrm_e5m3(sf):
	v = sf.float()
	if torch.isnan(v).any() or torch.isinf(v).any():
		raise ValueError("non-finite block scale")
	neg = v < 0
	a = v.abs()
	zero = a == 0
	m, ex = torch.frexp(a)
	e5 = (ex - 1 + 22).to(torch.int32)
	frac = (m * 2 - 1) * 8
	m3 = frac.round().to(torch.int32)
	nz = ~zero
	if not bool((frac[nz] == m3[nz].float()).all()):
		raise ValueError("block scale not representable")
	if not bool(((e5[nz] >= 1) & (e5[nz] <= 30)).all()):
		raise ValueError("block scale out of range")
	b = torch.where(zero, torch.zeros_like(e5), (e5 << 3) | m3)
	return b.to(torch.uint8), neg, zero

# Packs one expert's weights and scales for mt_kernel.
def _mrm_units(w, sf, gemm1):
	rows = w.shape[0]
	sb, neg, zero = _mrm_e5m3(sf)
	codes = torch.stack((w & 0xF, w >> 4), -1).reshape(rows, HID)
	codes = torch.where(neg.repeat_interleave(16, dim=1), codes ^ 8, codes)
	codes = torch.where(zero.repeat_interleave(16, dim=1), torch.zeros_like(codes), codes)
	if gemm1:
		half = rows // 2
		codes = torch.cat((codes[:half].reshape(half // 8, 8, HID), codes[half:].reshape(half // 8, 8, HID)), 1)
		sb = torch.cat((sb[:half].reshape(half // 8, 8, HID // 16), sb[half:].reshape(half // 8, 8, HID // 16)), 1)
	nu = rows // 16
	c = codes.reshape(nu, 2, 8, 16, 4, 4, 4, 4).permute(0, 3, 5, 2, 4, 6, 1, 7).to(torch.int64)
	word = (_mrm_place(c[..., 0, 0], 0, 0) | _mrm_place(c[..., 0, 1], 0, 1)
		| _mrm_place(c[..., 1, 0], 1, 0) | _mrm_place(c[..., 1, 1], 1, 1)
		| _mrm_place(c[..., 0, 2], 2, 0) | _mrm_place(c[..., 0, 3], 2, 1)
		| _mrm_place(c[..., 1, 2], 3, 0) | _mrm_place(c[..., 1, 3], 3, 1))
	word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32).contiguous()
	word = word.view(torch.uint8).reshape(nu, 16, 2048)
	sc = sb.reshape(nu, 2, 8, 16, 4, 2, 2).permute(0, 3, 2, 4, 5, 1, 6).reshape(nu, 16, 256)
	b = sc.reshape(nu, 16, 32, 8).to(torch.int64)
	f = (b + 0x6E8) & 31
	pr = f[..., [0, 1, 4, 5]] | (f[..., [2, 3, 6, 7]] << 16)
	own = pr[..., 0] | (pr[..., 1] << 5) | (pr[..., 2] << 10)
	own = ((own << 4) | (own >> 28)) & 0xFFFFFFFF
	raw = ((b < 216) & (b != 0)).flatten(1).any(1).to(torch.int64)
	sh = (pr[:, 0::2, :, 3] << 4) | (pr[:, 1::2, :, 3] << 9) | (raw[:, None, None] << 3)
	sw = torch.cat((own.reshape(nu, 8, 2, 32).permute(0, 1, 3, 2).reshape(nu, -1), sh.reshape(nu, -1)), 1)
	sw = torch.where(sw >= 2 ** 31, sw - 2 ** 32, sw).to(torch.int32).contiguous()
	return torch.cat((word.reshape(nu, 32768), sw.view(torch.uint8).reshape(nu, -1)), 1), sc.reshape(nu, 4096)

def _mrm_prep(state, weights):
	m = state["moe"]
	w13, w13_sf, w2, w2_sf = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
	n = w13.shape[0]
	dev = w13.device
	wq = torch.empty((n, 768, 35840), dtype=torch.uint8, device=dev)
	xs = torch.empty((n, 768, 4096), dtype=torch.uint8, device=dev)
	for e in range(n):
		wq[e, :512], xs[e, :512] = _mrm_units(w13[e], w13_sf[e], True)
		wq[e, 512:], xs[e, 512:] = _mrm_units(w2[e], w2_sf[e], False)
	m["mrwq"] = wq
	m["mrsc"] = xs
	m["mrcnt"] = torch.zeros(160, dtype=torch.int32, device=dev)
	m["mrssq"] = torch.zeros(128, dtype=torch.float32, device=dev)
	m["mrh"] = torch.zeros((n, HID // 2), dtype=torch.int64, device=dev)
	_mrm_ext()

# Runs mt_layer for T = 1 when its inputs fit, else the normal expert path.
def _mrm_t1(T, phases, x, ids, tw, st, ls, bufs, out, ids_flag, pn):
	if T != 1 or (phases & 4) or pn is None or ids_flag is None:
		return _mrl_inc(T, phases, x, ids, tw, st, ls, bufs, out, ids_flag, pn)
	if isinstance(ls, torch.Tensor):
		lt = ls.reshape(-1)
		if lt.dtype != torch.int32:
			return _mrl_inc(T, phases, x, ids, tw, st, ls, bufs, out, ids_flag, pn)
	elif int(ls) == 0:
		lt = st["no_ls"]
	else:
		return _mrl_inc(T, phases, x, ids, tw, st, ls, bufs, out, ids_flag, pn)
	_mrm_ext().mt_layer(ids, ids_flag, lt, pn[0], pn[1], bufs["pos_of_pair"], st["mrwq"], st["mrsc"], st["normw"], st["gsc1c"],
		st["gsc2c"], st["mrcnt"], st["mrssq"], st["mrh"], bufs["Y"], st["ssq"], _MRM_SPCT)
	return st["ssq"]

_MRL_BK["mr"] = _mrm_t1
_MRL_PREP["mr"] = _mrm_prep
_MRL_MODE["t1"] = "mr"

# One decoder layer: QKV projection, attention, attention boundary, routing, experts, FFN boundary.
def kernel_fn(data, state):
	ext = _EXT
	cfg = data["config"]
	batch, length, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
	hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
	dense = state["dense"]
	device = data["stream"].device
	small = T <= SMALL_T
	bkt = _bucket(T)
	proj = state["proj"]
	zero = 1 if small else 0
	qkv_zero = None
	if T == 1 and (cfg["window"] or _QKV1_T2) and ("qkv", 8) in proj:
		qkv = state["acc32_qkv"]
		pde = (1 << 30) if (SW1 and batch == 1 and length == 1 and 0 < cfg["window"] <= 2048 and hq == 16 and hkv == 2 and
			cfg["page_size"] & (cfg["page_size"] - 1) == 0) else 0
		proj_run(proj[("qkv", 8)], data["attn_input"], qkv[:T], _QKV1_PD | pde if _QKV1_T2 else 3)
		qkv_zero = "o"
	elif T == 1 or (small and _QKV_SMALL == "mine"):
		qkv = state["acc_qkv"]
		_gemv(state, "qkv", data["attn_input"], qkv, T, QKV, HIDDEN)
		qkv_zero = "o"
	elif bkt is not None and ("qkv", bkt) in proj:
		qkv = state["acc32_qkv"]
		proj_run(proj[("qkv", bkt)], data["attn_input"], qkv[:T], 3 | _T2_EVF.get(("qkv", bkt), 0) |
			(_T2_QW.get(("qkv", bkt), 0) << 4) | _T2_QE.get(("qkv", bkt), 0) | _T2_EX.get(("qkv", bkt), 0))
		qkv_zero = "o" if small else "boundary"
	else:
		qkv = _pk_or_ltp(state, "qkv", data["attn_input"], dense["qkv"], T)
	attn = torch.empty((T, Q_SIZE), dtype=torch.bfloat16, device=device)
	wsd = None
	qkv_bf16 = qkv[:T] if _vj_use(data, cfg) else None
	if qkv_bf16 is not None:
		attn = _vj_attend(data, cfg, qkv_bf16)
	elif length <= 8:
		wsd = _attend(data, state, qkv, data["cache_loc"], data["seq_lens"], attn, batch, length,
			ATTN_FLAGS)
	else:
		q3 = qkv[:T].view(batch, length, QKV)
		loc3 = data["cache_loc"].view(batch, length)
		a3 = attn.view(batch, length, Q_SIZE)
		for c0 in range(0, length, 8):
			lc = min(8, length - c0)
			ac = torch.empty((batch * lc, Q_SIZE), dtype=torch.bfloat16, device=device)
			_attend(data, state, q3[:, c0:c0 + lc].reshape(batch * lc, QKV).contiguous(),
				loc3[:, c0:c0 + lc].reshape(batch * lc).contiguous(), (data["seq_lens"] + c0).to(torch.int32),
				ac, batch, lc, ATTN_FLAGS & ~4)
			a3[:, c0:c0 + lc] = ac.view(batch, lc, Q_SIZE)
	if T >= _BIG_MIN and (_T256D & 16384) and cfg["window"] and length <= 8 and qkv_zero is None:
		_t256_ext().t256_prefetch_wp(dense["o"], _kq_pr(state, T), _T256_PRK, _T256_PCTA)
	k1 = state["k1"] if (small or (T == 16 and _K16_ON)) else None
	if k1 is not None:
		s1 = torch.empty((T, HIDDEN), device=device, dtype=torch.float32)
		topk_ids = torch.empty((T, TOP_K), device=device, dtype=torch.int32)
		topk_w = torch.empty((T, TOP_K), device=device, dtype=torch.float32)
		x_moe = torch.empty((T, D_EXPERT), device=device, dtype=torch.bfloat16)
		moe_out = torch.empty((T, D_EXPERT), device=device, dtype=torch.bfloat16)
		bufs = moe_buffers(T, state["moe"], device)
		k1_launch(k1, attn, data["stream"], state["alpha1"], state["beta1"], state["pre_ffn_g"], s1,
			state["router_bias"], ROUTER_MULTIPLIER, topk_ids, topk_w, bufs["pos_of_pair"], data["local_start"],
			state["pre_expert_g"], x_moe, qkv, T * QKV if qkv_zero in ("o", "boundary") else 0, T,
			win=1 if cfg["window"] else 0)
		fold = _mrl_fold(T)
		if T == 16:
			mssq = _mrl_run(T, 6 | _MOE_PDL, x_moe, topk_ids, topk_w, state["moe"], data["local_start"], bufs, moe_out,
				ids_flag=k1["flag16"])
		else:
			mssq = _mrl_run(T, (2 if fold else 6) | 8 | (128 if T == 1 else 0), x_moe, topk_ids, topk_w, state["moe"],
				data["local_start"], bufs, moe_out,
				ids_flag=k1["ids_flag"], pn=(k1["p_acc"], state["pre_expert_g"], k1["pn_x"]) if T == 1 else None)
	else:
		if small:
			a = state["acc_o"]
			pf = state["pf_o"].get(bkt) if cfg["window"] else None
			if pf is not None:
				_EXT.gemv_set_prefetch(pf[0], pf[1])
			_gemv(state, "o", attn, a, T, HIDDEN, Q_SIZE, zero_buf=qkv, zero_n=T * QKV if qkv_zero == "o" else 0)
		elif T <= 32 and ("o", bkt) in proj:
			a = state["acc_o32"]
			proj_run(proj[("o", bkt)], attn, a[:T], 1 | _T2_EVF.get(("o", bkt), 0))
			zero = 1
		elif T <= 16 and _GEMV_O32:
			a = state["acc_o32"]
			rg, ks, u = GEMV_CFG["o"]
			ext.gemvn(state["frags"]["o"], attn, a, state["empty_f"], 0, T, HIDDEN, Q_SIZE, rg, ks, u)
			zero = 1
		elif T >= _BIG_MIN and _BND_TMA and _BF16_OUT:
			a = _swo_o(state, attn, dense["o"], T, qkv_bf16 is not None)
		else:
			a = _cu_mm(state, "o", attn, dense["o"], T, qkv_bf16 is not None)
			if a is None:
				a = torch.mm(attn, dense["o"].t(), out_dtype=torch.float32)
		t256a = T >= _BIG_MIN and bool(_T256D) and qkv_zero is None and a.dtype == torch.bfloat16
		s1 = torch.empty((T, HIDDEN), device=device, dtype=torch.float16 if t256a else torch.float32)
		h = torch.empty((T, HIDDEN), device=device, dtype=torch.bfloat16)
		h32 = state["h32"] if small else state["empty_f"]
		if qkv_zero == "boundary":
			ext.attn_boundary(a, data["stream"], state["alpha1"], state["beta1"], state["pre_ffn_g"], s1, h, T, zero,
				qkv, QKV, h32)
		elif t256a:
			_t256_ext().t256_attn_boundary(a, data["stream"], state["alpha1"], state["beta1"], state["pre_ffn_g"], s1, h,
				T, qkv, attn, wsd[0] if wsd else state["empty_f"],
				wsd[1] if wsd else state["empty_f"], _T256D)
		else:
			ext.attn_boundary(a, data["stream"], state["alpha1"], state["beta1"], state["pre_ffn_g"], s1, h, T, zero,
				state["empty_f"], 0, h32)
		topk_ids = torch.empty((T, TOP_K), device=device, dtype=torch.int32)
		topk_w = torch.empty((T, TOP_K), device=device, dtype=torch.float32)
		x_moe = torch.empty((T, D_EXPERT), device=device, dtype=torch.bfloat16)
		moe_out = torch.empty((T, D_EXPERT), device=device, dtype=torch.bfloat16)
		main_stream, side = torch.cuda.current_stream(), state["side_stream"]
		tkm = _TK_MERGE and _BIG_MIN <= T <= 2048 and (_T256D & 1024)
		tks = bool(tkm) and _TKS_MIN <= T <= _TKS_MAX and _mrl_tks(T)
		bufs = moe_buffers(T, state["moe"], device, tks)
		if tks:
			pr = _pk_or_ltp(state, "pr", h, _kq_pr(state, T), T)
			_t256_ext().t256_pre_norm_tks(pr, _kq_g(state, T), T, PR_ROWS, h, state["router_bias"], topk_ids,
				topk_w, ROUTER_MULTIPLIER, _T256D, state["moe"]["counters"],
				bufs["pos_of_pair"], bufs["xs"], data["local_start"], _TKS_PX)
		elif tkm:
			pr = _ltp_mm(state, "pr", h, _kq_pr(state, T), T)
			_t256_ext().t256_pre_norm_tk(pr, _kq_g(state, T), x_moe, T, PR_ROWS, h, state["router_bias"],
				topk_ids, topk_w, ROUTER_MULTIPLIER, _T256D)
		elif T > 32:
			pr = _ltp_mm(state, "pr", h, _kq_pr(state, T), T)
			side.wait_stream(main_stream)
			with torch.cuda.stream(side):
				ext.topk(pr[:, D_EXPERT:], state["router_bias"], topk_ids, topk_w, T, ROUTER_MULTIPLIER, 0, PR_ROWS, 0,
					state["empty_i"])
				if T > 2048:
					moe_run(1, x_moe, topk_ids, topk_w, state["moe"], data["local_start"], bufs, moe_out)
			if T >= _BIG_MIN and (_T256D & 1028):
				_t256_ext().t256_pre_norm(pr, _kq_g(state, T), x_moe, T, PR_ROWS, h, _T256D)
			else:
				ext.pre_norm(pr, _kq_g(state, T), x_moe, T, 0, PR_ROWS)
				if T < LARGE_MIN:
					x_moe = x_moe.index_select(1, state["kq_ipi"])
		else:
			side.wait_stream(main_stream)
			with torch.cuda.stream(side):
				if small:
					rt = state["acc_rt32"]
					ext.router_f32(state["router32"], state["h32"], rt, T)
					ext.topk(rt, state["router_bias"], topk_ids, topk_w, T, ROUTER_MULTIPLIER, 1, N_EXPERTS, 1,
						state["empty_i"])
				else:
					rt = state["acc32_rt"]
					if _GSK_RT:
						_PROJ.gsk_router2(state["gsk_rt"], h, rt[:T], N_EXPERTS, HIDDEN, _GSK_CFG[bkt][0], _GSK_EVF, _GSK_CFG[bkt][1])
					else:
						proj_run(proj["router"], h, rt[:T], 1 | _T2_EVF.get(("router", bkt), 0))
					ext.topk(rt, state["router_bias"], topk_ids, topk_w, T, ROUTER_MULTIPLIER, 1, N_EXPERTS, 1,
						state["tk_flag"] if T <= 16 else state["empty_i"])
				if small and not _MOE_FUSED_SMALL:
					moe_run(1, x_moe, topk_ids, topk_w, state["moe"], data["local_start"], bufs, moe_out)
			pool_zero = 1
			if (small and _POOL_SMALL == "mine") or (small and ("pool", bkt) not in proj):
				pool = state["acc_pool"]
				_gemv(state, "pool", h, pool, T, D_EXPERT, HIDDEN)
			elif ("pool", bkt) in proj:
				pool = state["acc32_pool"]
				proj_run(proj[("pool", bkt)], h, pool[:T], 1 if small else 1 | _T2_EVF.get(("pool", bkt), 0) | (_T2_PRE.get(("pool", bkt), 0) << 4))
			else:
				pool = torch.mm(h, dense["pool"].t(), out_dtype=torch.float32)
				pool_zero = 0
			(ext.pre_norm_big if T > 8 else ext.pre_norm)(pool, state["pre_expert_g"], x_moe, T, pool_zero, D_EXPERT)
		if not tkm:
			main_stream.wait_stream(side)
		fold = small and not _MOE_FUSED_SMALL and _mrl_fold(T)
		mssq = _mrl_run(T, (2 if fold else 6) | _MOE_PDL | (32 if T > 32 else 0) | (64 if tks else 0), x_moe, topk_ids, topk_w,
			state["moe"], data["local_start"], bufs, moe_out,
			ids_flag=state["tk_flag"] if not small and T <= 16 else None)
	zssq, zpos = state["empty_f"], state["empty_i"]
	if small and not fold:
		branch, width, u_zero = state["acc_u"], UNPOOL_SLICE, 1
		_gemv(state, "unpool", moe_out, branch, T, UNPOOL_SLICE, D_EXPERT)
	elif small:
		branch, width, u_zero = state["acc_u"], UNPOOL_SLICE, 1
		rg, ks, u = GEMV_CFG["unpool"]
		ext.gemv_moe(state["frags"]["unpool"], bufs["Y"], mssq, bufs["pos_of_pair"], topk_w, branch,
			T, UNPOOL_SLICE, D_EXPERT, rg, ks, u)
		zssq, zpos = mssq, bufs["pos_of_pair"]
	elif T <= _UNPOOL_PROJ_MAX and ("unpool", bkt) in proj:
		branch, width, u_zero = state["acc32_u"], HIDDEN, 1
		proj_run(proj[("unpool", bkt)], moe_out, branch[:T], 1 | _T2_EVF.get(("unpool", bkt), 0) | (_T2_PRE.get(("unpool", bkt), 0) << 4))
	elif T >= _BIG_MIN and _BND_TMA and _BF16_OUT:
		branch, width, u_zero = _ltp_mm(state, "unpool", moe_out, dense["unpool"], T), HIDDEN, 0
	else:
		branch, width, u_zero = torch.mm(moe_out, dense["unpool"].t(), out_dtype=torch.float32), HIDDEN, 0
	stream_out = torch.empty((T, HIDDEN), device=device, dtype=torch.float32)
	hidden_out = torch.empty((T, HIDDEN), device=device, dtype=torch.bfloat16)
	if T >= _BIG_MIN and (_T256D & 48) and branch.dtype == torch.bfloat16 and width == HIDDEN and u_zero == 0 and s1.dtype == torch.float16:
		_t256_ext().t256_ffn_boundary(branch, s1, state["post_ffn_g"], state["alpha2"], state["beta2"],
			state["next_attn_g"], stream_out, hidden_out, T, moe_out, _T256D)
	else:
		ext.ffn_boundary(branch, width, s1.float() if s1.dtype == torch.float16 else s1, state["post_ffn_g"], state["alpha2"], state["beta2"], state["next_attn_g"],
			stream_out, hidden_out, T, u_zero, zssq, zpos)
	return hidden_out, stream_out, topk_ids
