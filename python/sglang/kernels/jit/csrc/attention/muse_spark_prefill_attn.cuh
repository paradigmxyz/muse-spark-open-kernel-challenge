#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <climits>
#include <cstdint>

namespace sglang {

namespace device::muse_prefill_attn {

constexpr int kHeadDim = 64, kGroup = 8, kTileKeys = 128, kConsumers = 3, kBlockQ = 8 * kConsumers;
constexpr int kThreads = 128 * (kConsumers + 1), kStages = 6, kLookahead = 3, kMaxSplits = 128;
constexpr int kProducerRegs = 56, kConsumerRegs = 152;
constexpr int kOffQ = 0, kOffK = 12288, kOffV8 = kOffK + kStages * 8192, kVtStride = 9216, kOffVt = kOffV8 + kStages * 8192;
constexpr int kOffBar = kOffVt + kStages * kVtStride, kOffZero = kOffBar + 2 * kStages * 8, kOffPix = kOffZero + 64;
constexpr int kSmemBytes = kOffPix + (kLookahead + 1) * 512 + 1024;
constexpr int kTurnBarrier = 4;
static_assert(kLookahead < kStages && kTurnBarrier + kConsumers <= 16, "ring depth, named barrier ids");

struct Params {
	const uint8_t *q, *k_cache, *v_cache;
	const int32_t *page_table, *seq_lens, *cu_seqlens_q, *units;
	__nv_bfloat16* out;
	float *ws_o, *ws_ml;
	int64_t k_stride, v_stride, page_stride;
	int num_kv_heads, num_tokens, num_splits, window_left;
	float scale_log2;
	const __nv_bfloat16* gate;
	const int64_t* parts;
	int64_t gate_stride, part_offset, part_stride;
	int part_rows;
	float eps;
};

SGL_DEVICE uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
SGL_DEVICE uint64_t operand(uint32_t addr, uint32_t group, uint64_t swizzle) {
	return ((addr & 0x3FFFF) >> 4) | (1ull << 16) | (uint64_t(group >> 4) << 32) | (swizzle << 62);
}
SGL_DEVICE void async_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
SGL_DEVICE void mma_open() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
SGL_DEVICE void mma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
SGL_DEVICE void mma_wait() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
SGL_DEVICE void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
SGL_DEVICE void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
SGL_DEVICE void barrier_init(uint32_t a, int count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory"); }
SGL_DEVICE void barrier_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(a) : "memory"); }
SGL_DEVICE void barrier_wait(uint32_t a, uint32_t parity) {
	asm volatile("{\n.reg .pred p;\nW_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(a), "r"(parity) : "memory");
}
SGL_DEVICE void copy16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory"); }
SGL_DEVICE void copy16z(uint32_t dst, const void* src, int bytes) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
SGL_DEVICE void copy4(uint32_t dst, const void* src, int bytes) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
SGL_DEVICE void copies_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int kPending>
SGL_DEVICE void copies_done() {
	asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}
SGL_DEVICE void sts128(uint32_t a, uint4 v) {
	asm volatile("st.shared.v4.u32 [%4], {%0, %1, %2, %3};" ::"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(a) : "memory");
}
SGL_DEVICE void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%1], %0;" ::"r"(v), "r"(a) : "memory"); }
SGL_DEVICE uint32_t lds32(uint32_t a) {
	uint32_t v;
	asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
	return v;
}
SGL_DEVICE void ldsm_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
SGL_DEVICE float exp2_approx(float x) {
	float y;
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}
SGL_DEVICE uint32_t to_e4m3(float a, float b, float c, float d) {
	return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3) |
				 uint32_t(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3)) << 16;
}
SGL_DEVICE void add_row_sums(const float (&S)[64], float& l0, float& l1) {
	float a[4], b[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		a[j] = S[4 * j] + S[4 * j + 1];
		b[j] = S[4 * j + 2] + S[4 * j + 3];
	}
#pragma unroll
	for (int j = 4; j < 16; ++j) {
		a[j & 3] = (a[j & 3] + S[4 * j]) + S[4 * j + 1];
		b[j & 3] = (b[j & 3] + S[4 * j + 2]) + S[4 * j + 3];
	}
	l0 += (a[0] + a[1]) + (a[2] + a[3]);
	l1 += (b[0] + b[1]) + (b[2] + b[3]);
}

#define PFA_A4(d, i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define PFA_A16(d, i) PFA_A4(d, i), PFA_A4(d, i + 4), PFA_A4(d, i + 8), PFA_A4(d, i + 12)
#define PFA_D32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"

SGL_DEVICE void mma_qk(float (&d)[64], uint64_t a, uint64_t b, int add) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " PFA_D32
							 ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,"
							 "%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
							 : PFA_A16(d, 0), PFA_A16(d, 16), PFA_A16(d, 32), PFA_A16(d, 48)
							 : "l"(a), "l"(b), "r"(add));
}
SGL_DEVICE void mma_pv(float (&d)[32], const uint32_t* a, uint64_t b) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " PFA_D32
							 "}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
							 : PFA_A16(d, 0), PFA_A16(d, 16)
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

SGL_DEVICE float2 bf16x2_float2(uint32_t w) { return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)); }
SGL_DEVICE uint32_t float2_bf16x2(float a, float b) {
	const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
	return *reinterpret_cast<const uint32_t*>(&v);
}
SGL_DEVICE float vec_squares(uint4 v) {
	const uint32_t w[4] = {v.x, v.y, v.z, v.w};
	float s = 0.f;
#pragma unroll
	for (int i = 0; i < 4; ++i) {
		const float2 f = bf16x2_float2(w[i]);
		s = fmaf(f.y, f.y, fmaf(f.x, f.x, s));
	}
	return s;
}
SGL_DEVICE uint32_t gated_pair(uint32_t x, float rstd, uint32_t g) {
	const float2 a = bf16x2_float2(x), b = bf16x2_float2(g);
	return float2_bf16x2(a.x * rstd * __fdividef(1.0f, 1.0f + __expf(-b.x)), a.y * rstd * __fdividef(1.0f, 1.0f + __expf(-b.y)));
}
SGL_DEVICE uint4 gated_vec(uint4 x, float rstd, uint4 g) {
	return make_uint4(gated_pair(x.x, rstd, g.x), gated_pair(x.y, rstd, g.y), gated_pair(x.z, rstd, g.z), gated_pair(x.w, rstd, g.w));
}
SGL_DEVICE uint4 quad_transpose(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int q) {
	const bool hi = q & 2, odd = q & 1;
	const uint32_t s0 = __shfl_xor_sync(0xffffffffu, hi ? w0 : w2, 2), s1 = __shfl_xor_sync(0xffffffffu, hi ? w1 : w3, 2);
	const uint32_t x0 = hi ? s0 : w0, x1 = hi ? s1 : w1, x2 = hi ? w2 : s0, x3 = hi ? w3 : s1;
	const uint32_t t0 = __shfl_xor_sync(0xffffffffu, odd ? x0 : x1, 1), t1 = __shfl_xor_sync(0xffffffffu, odd ? x2 : x3, 1);
	return odd ? make_uint4(t0, x1, t1, x3) : make_uint4(x0, t0, x2, t1);
}
SGL_DEVICE __nv_bfloat16* out_row(const Params& p, int64_t token, int head) {
	if (p.parts == nullptr) return p.out + (token * p.num_kv_heads * kGroup + head) * kHeadDim;
	return reinterpret_cast<__nv_bfloat16*>(p.parts[token / p.part_rows]) + p.part_offset + token % p.part_rows * p.part_stride + head * kHeadDim;
}

__global__ void __launch_bounds__(kThreads, 1) prefill_attn_kernel(const __grid_constant__ Params p) {
	extern __shared__ __align__(1024) uint8_t smem_raw[];
	const uint32_t sbase = (smem_addr(smem_raw) + 1023u) & ~1023u;
	const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), wg = warp >> 2;
	int idx = blockIdx.x;
	const int split = idx % p.num_splits;
	idx /= p.num_splits;
	const int kvh = idx % p.num_kv_heads, unit = idx / p.num_kv_heads, req = p.units[2 * unit], q0 = p.units[2 * unit + 1];
	const int q_begin = p.cu_seqlens_q[req], q_len = p.cu_seqlens_q[req + 1] - q_begin, kv_len = p.seq_lens[req];
	const int prefix = kv_len - q_len, q_end = min(q0 + kBlockQ, q_len), hi = prefix + q_end;
	const int lo = p.window_left >= 0 ? max(0, prefix + q0 - p.window_left) : 0;
	const int ntot = (hi - lo + kTileKeys - 1) / kTileKeys, nb = ntot / p.num_splits, nr = ntot % p.num_splits;
	const int t0 = split * nb + min(split, nr), n = nb + (split < nr ? 1 : 0);
	auto tile_of = [&](int j) -> int { return t0 + n - 1 - j; };

	const uint32_t bar_full = sbase + kOffBar, bar_empty = bar_full + kStages * 8;
	if (tid == 0) {
#pragma unroll
		for (int s = 0; s < kStages; ++s) {
			barrier_init(bar_full + 8 * s, 4);
			barrier_init(bar_empty + 8 * s, 4 * kConsumers);
		}
		sts32(sbase + kOffZero, 0u);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();

	if (wg == 0) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProducerRegs));
		const int lane = tid & 31, wp = warp, cc = lane & 3, kr = lane >> 2;
		const int32_t* pt = p.page_table + (int64_t)req * p.page_stride;
		const uint8_t *kcl = p.k_cache + kvh * kHeadDim + cc * 16, *vcl = p.v_cache + kvh * kHeadDim + cc * 16;
		const uint32_t pix = sbase + kOffPix;
		const int ldd = 2 * (lane >> 2), lkey = (lane & 7) + 8 * ((lane >> 3) & 1), lch = lane >> 4;
		auto convert = [&](int jj) {
			const int s = jj % kStages;
			const uint32_t v8 = sbase + kOffV8 + s * 8192, vt = sbase + kOffVt + s * kVtStride;
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				const int key = 32 * wp + 16 * h + lkey, pc = 2 * wp + h;
#pragma unroll
				for (int cp = 0; cp < 2; ++cp) {
					const int ch = 2 * cp + lch;
					uint32_t r0, r1, r2, r3;
					ldsm_t(v8 + key * 64 + ((ch ^ ((key >> 1) & 3)) << 4), r0, r1, r2, r3);
					const int d0 = 32 * cp + ldd, d1 = d0 + 16;
					sts32(vt + d0 * 128 + ((pc ^ (d0 & 7)) << 4) + 4 * cc, __byte_perm(r0, r1, 0x6420));
					sts32(vt + (d0 + 1) * 128 + ((pc ^ ((d0 + 1) & 7)) << 4) + 4 * cc, __byte_perm(r0, r1, 0x7531));
					sts32(vt + d1 * 128 + ((pc ^ (d1 & 7)) << 4) + 4 * cc, __byte_perm(r2, r3, 0x6420));
					sts32(vt + (d1 + 1) * 128 + ((pc ^ ((d1 + 1) & 7)) << 4) + 4 * cc, __byte_perm(r2, r3, 0x7531));
				}
			}
			async_fence();
			__syncwarp();
			if (lane == 0) barrier_arrive(bar_full + 8 * s);
		};
#pragma unroll
		for (int i = 0; i < kLookahead; ++i) {
			const int key = lo + tile_of(i) * kTileKeys + wp * 32 + lane;
			const uint32_t v = (i < n && key < kv_len) ? __ldg(pt + key) : 0;
			sts32(pix + i * 512 + (wp * 32 + lane) * 4, v);
		}
		__syncwarp();
		for (int j = 0; j < n + kLookahead; ++j) {
			if (j >= kLookahead) {
				copies_done<kLookahead - 1>();
				__syncwarp();
				convert(j - kLookahead);
			}
			if (j < n) {
				const int s = j % kStages;
				if (j >= kStages) barrier_wait(bar_empty + 8 * s, ((j / kStages) - 1) & 1);
				const int tbase = lo + tile_of(j) * kTileKeys;
				const uint32_t prow = pix + (j % (kLookahead + 1)) * 512;
				if (tbase + kTileKeys <= kv_len) {
#pragma unroll
					for (int i = 0; i < 4; ++i) {
						const int kk = wp * 32 + i * 8 + kr;
						const uint32_t slot = lds32(prow + kk * 4);
						const uint32_t off = kk * 64 + ((cc ^ ((kk >> 1) & 3)) << 4);
						copy16(sbase + kOffK + s * 8192 + off, kcl + (int64_t)slot * p.k_stride);
						copy16(sbase + kOffV8 + s * 8192 + off, vcl + (int64_t)slot * p.v_stride);
					}
				} else {
#pragma unroll
					for (int i = 0; i < 4; ++i) {
						const int kk = wp * 32 + i * 8 + kr;
						const bool valid = tbase + kk < kv_len;
						const uint32_t slot = lds32(prow + kk * 4);
						const uint32_t off = kk * 64 + ((cc ^ ((kk >> 1) & 3)) << 4);
						copy16z(sbase + kOffK + s * 8192 + off, valid ? kcl + (int64_t)slot * p.k_stride : p.k_cache, valid ? 16 : 0);
						copy16z(sbase + kOffV8 + s * 8192 + off, valid ? vcl + (int64_t)slot * p.v_stride : p.v_cache, valid ? 16 : 0);
					}
				}
				const int key2 = tbase - kLookahead * kTileKeys + wp * 32 + lane;
				const bool v2 = (j + kLookahead < n) && key2 < kv_len;
				copy4(pix + ((j + kLookahead) % (kLookahead + 1)) * 512 + (wp * 32 + lane) * 4, v2 ? pt + key2 : pt, v2 ? 4 : 0);
			}
			__syncwarp();
			copies_commit();
		}
		return;
	}

	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kConsumerRegs));
	const int w = wg - 1, ct = tid - 128 * wg, kw = warp & 3, lane = tid & 31, g = lane >> 2, tq = lane & 3;
	const int num_q_heads = p.num_kv_heads * kGroup;
	const int qq = q0 + 8 * w + g, qpos = prefix + qq;
	const int h0 = kvh * kGroup + 2 * kw;
	const uint32_t qtile = sbase + kOffQ + w * 4096;
#pragma unroll
	for (int i = 0; i < 2; ++i) {
		const int id2 = ct + 128 * i, r = id2 >> 2, c = id2 & 3, hh = r >> 3, qi = r & 7, q2 = q0 + 8 * w + qi;
		uint4 v = make_uint4(0u, 0u, 0u, 0u);
		if (q2 < q_len) {
			v = __ldcg(reinterpret_cast<const uint4*>(
					p.q + ((int64_t)(q_begin + q2) * num_q_heads + kvh * kGroup + hh) * kHeadDim + c * 16));
		}
		sts128(qtile + r * 64 + ((c ^ ((r >> 1) & 3)) << 4), v);
	}
	if (p.num_splits == 1 && p.gate != nullptr && qq < q_len && tq == 0)
		asm volatile("cp.async.bulk.prefetch.L2.global [%0], 256;" ::"l"(p.gate + (int64_t)(q_begin + qq) * p.gate_stride + h0 * kHeadDim) : "memory");
	async_fence();
	bar_sync(1 + w, 128);

	float m0 = -INFINITY, m1 = -INFINITY;
	float l0 = 0.f, l1 = 0.f;
	float S[64], O[32];
	uint32_t Pr[16];
#pragma unroll
	for (int i = 0; i < 32; ++i) O[i] = 0.f;
	const float c = p.scale_log2;
	const int qlo = p.window_left >= 0 ? qpos - p.window_left : INT_MIN;
	const uint64_t dq = operand(qtile, 512, 2), dk0 = operand(sbase + kOffK, 512, 2), dv0 = operand(sbase + kOffVt, 1024, 1);
	const int tca = prefix + q0 - lo - (kTileKeys - 1), tc = tca >= 0 ? tca / kTileKeys + 1 : 0;
	const int twa = p.window_left >= 0 ? prefix + q_end - 1 - p.window_left - lo : 0, tw = twa > 0 ? (twa + kTileKeys - 1) / kTileKeys : 0;
	auto mask = [&](int tile) {
		if (tile < tc && tile >= tw) return;
		const int kb = lo + tile * kTileKeys + 2 * tq;
#pragma unroll
		for (int j = 0; j < 16; ++j) {
#pragma unroll
			for (int e = 0; e < 2; ++e) {
				const int key = kb + 8 * j + e;
				if (key > qpos || key < qlo) {
					S[4 * j + e] = -INFINITY;
					S[4 * j + 2 + e] = -INFINITY;
				}
			}
		}
	};
	auto issue_qk = [&](int s) {
		const uint64_t dk = dk0 + (uint64_t)(s * (8192 >> 4));
		mma_qk(S, dq, dk, 0);
		mma_qk(S, dq + 2, dk + 2, 1);
	};
	auto issue_pv = [&](int s) {
		const uint64_t dv = dv0 + (uint64_t)(s * (kVtStride >> 4));
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) mma_pv(O, &Pr[4 * kk], dv + (uint64_t)(2 * kk));
	};
	auto new_max = [&]() {
		float a[4], b[4];
#pragma unroll
		for (int j = 0; j < 4; ++j) {
			a[j] = fmaxf(S[4 * j], S[4 * j + 1]);
			b[j] = fmaxf(S[4 * j + 2], S[4 * j + 3]);
		}
#pragma unroll
		for (int j = 4; j < 16; ++j) {
			a[j & 3] = fmaxf(a[j & 3], fmaxf(S[4 * j], S[4 * j + 1]));
			b[j & 3] = fmaxf(b[j & 3], fmaxf(S[4 * j + 2], S[4 * j + 3]));
		}
		float x0 = fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3]));
		float x1 = fmaxf(fmaxf(b[0], b[1]), fmaxf(b[2], b[3]));
		x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
		x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
		x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
		x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
		const float n0 = fmaxf(m0, x0 * c), n1 = fmaxf(m1, x1 * c);
		const float sc0 = n0 == m0 ? 1.f : exp2_approx(m0 - n0), sc1 = n1 == m1 ? 1.f : exp2_approx(m1 - n1);
		l0 *= sc0;
		l1 *= sc1;
#pragma unroll
		for (int jj = 0; jj < 8; ++jj) {
			O[4 * jj] *= sc0;
			O[4 * jj + 1] *= sc0;
			O[4 * jj + 2] *= sc1;
			O[4 * jj + 3] *= sc1;
		}
		m0 = n0;
		m1 = n1;
	};
	auto exps = [&]() {
		float b0 = m0 == -INFINITY ? 0.f : m0 - 8.f, b1 = m1 == -INFINITY ? 0.f : m1 - 8.f;
		float z;
		asm volatile("ld.shared.f32 %0, [%1];" : "=f"(z) : "r"(sbase + kOffZero) : "memory");
		b0 += z;
		b1 += z;
#pragma unroll
		for (int i = 0; i < 64; ++i) S[i] = exp2_approx(fmaf(S[i], c, (i & 2) ? -b1 : -b0));
	};
	auto pack_p = [&]() {
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) {
			const float* x = &S[16 * kk];
			Pr[4 * kk + 0] = to_e4m3(x[0], x[1], x[4], x[5]);
			Pr[4 * kk + 1] = to_e4m3(x[2], x[3], x[6], x[7]);
			Pr[4 * kk + 2] = to_e4m3(x[8], x[9], x[12], x[13]);
			Pr[4 * kk + 3] = to_e4m3(x[10], x[11], x[14], x[15]);
		}
	};
	auto release = [&](int s) {
		__syncwarp();
		if (lane == 0) barrier_arrive(bar_empty + 8 * s);
	};
	auto turn = [&](bool last) {
		bar_sync(kTurnBarrier + w, 256);
		exps();
		pack_p();
		if (!(last && w == kConsumers - 1)) bar_arrive(kTurnBarrier + (w + 1) % kConsumers, 256);
		add_row_sums(S, l0, l1);
	};

	if (n > 0) {
		if (w == kConsumers - 1) bar_arrive(kTurnBarrier, 256);
		barrier_wait(bar_full, 0);
		mma_open();
		issue_qk(0);
		mma_commit();
		mma_wait();
		mask(tile_of(0));
		new_max();
		turn(n == 1);
		int s = 1, ph = 0, sp = 0;
		for (int j = 1; j < n; ++j) {
			mma_open();
			issue_pv(sp);
			mma_commit();
			barrier_wait(bar_full + 8 * s, ph);
			issue_qk(s);
			mma_commit();
			mma_wait();
			release(sp);
			mask(tile_of(j));
			new_max();
			turn(j == n - 1);
			sp = s;
			if (++s == kStages) {
				s = 0;
				ph ^= 1;
			}
		}
		mma_open();
		issue_pv(sp);
		mma_commit();
		mma_wait();
		release(sp);
	}

	l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
	l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
	l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
	l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
	if (p.num_splits == 1 && p.gate != nullptr) {
		const int64_t token = q_begin + qq;
		uint4 gv[4] = {};
		if (qq < q_len) {
#pragma unroll
			for (int i = 0; i < 4; ++i) gv[i] = reinterpret_cast<const uint4*>(p.gate + token * p.gate_stride + h0 * kHeadDim)[4 * i + tq];
		}
		const float i0 = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1 = l1 > 0.f ? __frcp_rn(l1) : 0.f;
		uint32_t w[16];
#pragma unroll
		for (int jj = 0; jj < 8; ++jj) {
			w[jj] = float2_bf16x2(O[4 * jj] * i0, O[4 * jj + 1] * i0);
			w[8 + jj] = float2_bf16x2(O[4 * jj + 2] * i1, O[4 * jj + 3] * i1);
		}
		uint4 v[4];
		float rstd[2];
#pragma unroll
		for (int i = 0; i < 4; ++i) v[i] = quad_transpose(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3], tq);
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			float s = vec_squares(v[2 * h]) + vec_squares(v[2 * h + 1]);
			s += __shfl_xor_sync(0xffffffffu, s, 2);
			s += __shfl_xor_sync(0xffffffffu, s, 1);
			rstd[h] = rsqrtf(s / kHeadDim + p.eps);
		}
		if (qq >= q_len) return;
		uint4* row = reinterpret_cast<uint4*>(out_row(p, token, h0));
#pragma unroll
		for (int i = 0; i < 4; ++i) row[4 * i + tq] = gated_vec(v[i], rstd[i >> 1], gv[i]);
		return;
	}
	if (qq >= q_len) return;
	const int64_t token = q_begin + qq;
	if (p.num_splits == 1) {
		const float i0 = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1 = l1 > 0.f ? __frcp_rn(l1) : 0.f;
		__nv_bfloat16* op = p.out + (token * num_q_heads + h0) * kHeadDim;
#pragma unroll
		for (int jj = 0; jj < 8; ++jj) {
			const int d = 8 * jj + 2 * tq;
			*reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(O[4 * jj] * i0, O[4 * jj + 1] * i0);
			*reinterpret_cast<__nv_bfloat162*>(op + kHeadDim + d) = __floats2bfloat162_rn(O[4 * jj + 2] * i1, O[4 * jj + 3] * i1);
		}
	} else {
		const int64_t rows = (int64_t)p.num_tokens * num_q_heads, row0 = (int64_t)split * rows + token * num_q_heads + h0;
		float *o0 = p.ws_o + row0 * kHeadDim, *o1 = o0 + kHeadDim;
#pragma unroll
		for (int jj = 0; jj < 8; ++jj) {
			const int d = 8 * jj + 2 * tq;
			*reinterpret_cast<float2*>(o0 + d) = make_float2(O[4 * jj], O[4 * jj + 1]);
			*reinterpret_cast<float2*>(o1 + d) = make_float2(O[4 * jj + 2], O[4 * jj + 3]);
		}
		if (tq == 0) {
			float* ml = p.ws_ml + row0 * 2;
			ml[0] = m0 == -INFINITY ? -INFINITY : m0 - 8.f;
			ml[1] = l0;
			ml[2] = m1 == -INFINITY ? -INFINITY : m1 - 8.f;
			ml[3] = l1;
		}
	}
}

__global__ void __launch_bounds__(256) prefill_attn_combine_kernel(const __grid_constant__ Params p) {
	const int num_q_heads = p.num_kv_heads * kGroup, lane = threadIdx.x & 31;
	const int64_t rows = (int64_t)p.num_tokens * num_q_heads, row = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
	if (row >= rows) return;
	float M = -INFINITY;
	for (int s = 0; s < p.num_splits; ++s) M = fmaxf(M, p.ws_ml[(s * rows + row) * 2]);
	float lsum = 0.f, a = 0.f, b = 0.f;
	for (int s = 0; s < p.num_splits; ++s) {
		const float bs = p.ws_ml[(s * rows + row) * 2], ls = p.ws_ml[(s * rows + row) * 2 + 1];
		const float wgt = bs == -INFINITY ? 0.f : exp2_approx(bs - M);
		const float2 o = *reinterpret_cast<const float2*>(p.ws_o + (s * rows + row) * kHeadDim + 2 * lane);
		lsum += wgt * ls;
		a += wgt * o.x;
		b += wgt * o.y;
	}
	const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
	uint32_t y = float2_bf16x2(a * inv, b * inv);
	if (p.gate != nullptr) {
		float s = 0.f;
#pragma unroll
		for (int t = 0; t < 4; ++t) {
			const float2 x = bf16x2_float2(__shfl_sync(0xffffffffu, y, (lane & ~3) + t));
			s = fmaf(x.y, x.y, fmaf(x.x, x.x, s));
		}
		s += __shfl_xor_sync(0xffffffffu, s, 16);
		s += __shfl_xor_sync(0xffffffffu, s, 8);
		s += __shfl_xor_sync(0xffffffffu, s, 4);
		const uint32_t* gate = reinterpret_cast<const uint32_t*>(p.gate + row / num_q_heads * p.gate_stride + row % num_q_heads * kHeadDim);
		y = gated_pair(y, rsqrtf(s / kHeadDim + p.eps), gate[lane]);
	}
	reinterpret_cast<uint32_t*>(out_row(p, row / num_q_heads, row % num_q_heads))[lane] = y;
}

}

struct MuseSparkPrefillAttn {
	using TV = tvm::ffi::TensorView;
	template <typename T>
	static T* ptr(TV t) {
		return static_cast<T*>(t.data_ptr());
	}
	static void run(TV q, TV k_cache, TV v_cache, TV page_table, TV seq_lens, TV cu_seqlens_q, TV units, TV out, TV ws_o, TV ws_ml,
									TV gate, int64_t num_tokens, int64_t num_splits, int64_t window_left, double scale_log2, double eps, int64_t parts,
									int64_t num_parts, int64_t part_rows, int64_t part_offset, int64_t part_stride) {
		using namespace host;
		namespace k = device::muse_prefill_attn;
		auto T = SymbolicSize{"q_rows"}, H = SymbolicSize{"q_heads"}, R = SymbolicSize{"cache_row"}, B = SymbolicSize{"requests"};
		auto B1 = SymbolicSize{"requests_plus_1"}, SK = SymbolicSize{"k_stride"}, SV = SymbolicSize{"v_stride"};
		auto PS = SymbolicSize{"page_stride"}, U = SymbolicSize{"units"}, W = SymbolicSize{"ws_rows"};
		auto device = SymbolicDevice{};
		device.set_options<kDLCUDA>();
		TensorMatcher({T, H, k::kHeadDim}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(q);
		TensorMatcher({-1, R}).with_strides({SK, 1}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(k_cache);
		TensorMatcher({-1, R}).with_strides({SV, 1}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(v_cache);
		TensorMatcher({B, -1}).with_strides({PS, 1}).with_dtype<int32_t>().with_device(device).verify(page_table);
		TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(seq_lens);
		TensorMatcher({B1}).with_dtype<int32_t>().with_device(device).verify(cu_seqlens_q);
		TensorMatcher({U, 2}).with_dtype<int32_t>().with_device(device).verify(units);
		TensorMatcher({-1, H, k::kHeadDim}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);
		TensorMatcher({-1, W, k::kHeadDim}).with_dtype<fp32_t>().with_device(device).verify(ws_o);
		TensorMatcher({-1, W, 2}).with_dtype<fp32_t>().with_device(device).verify(ws_ml);
		const int64_t kv_heads = H.unwrap() / k::kGroup, grid = U.unwrap() * kv_heads * num_splits;
		RuntimeCheck(B1.unwrap() == B.unwrap() + 1 && H.unwrap() % k::kGroup == 0 && R.unwrap() == kv_heads * k::kHeadDim,
								 "muse_spark_prefill_attn: request / head layout");
		RuntimeCheck(num_tokens <= T.unwrap() && num_tokens <= out.size(0) && num_splits >= 1 && num_splits <= k::kMaxSplits,
								 "muse_spark_prefill_attn: sizes");
		RuntimeCheck(num_splits == 1 || (ws_o.size(0) == num_splits && W.unwrap() == num_tokens * H.unwrap()), "muse_spark_prefill_attn: workspace");
		auto GR = SymbolicSize{"gate_rows"}, GS = SymbolicSize{"gate_stride"};
		const bool gated = gate.size(0) > 0;
		if (gated) TensorMatcher({GR, H.unwrap() * k::kHeadDim}).with_strides({GS, 1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(gate);
		RuntimeCheck(!gated || (GR.unwrap() >= num_tokens && GS.unwrap() % 8 == 0), "muse_spark_prefill_attn: gate rows");
		RuntimeCheck(parts == 0 || (gated && part_rows > 0 && part_rows <= INT_MAX && num_tokens <= part_rows * num_parts && part_offset % 8 == 0 &&
																part_stride % 8 == 0), "muse_spark_prefill_attn: parts");
		if (grid == 0 || num_tokens == 0) return;
		const k::Params params{ptr<const uint8_t>(q), ptr<const uint8_t>(k_cache), ptr<const uint8_t>(v_cache), ptr<const int32_t>(page_table),
													 ptr<const int32_t>(seq_lens), ptr<const int32_t>(cu_seqlens_q), ptr<const int32_t>(units), ptr<__nv_bfloat16>(out),
													 ptr<float>(ws_o), ptr<float>(ws_ml), SK.unwrap(), SV.unwrap(), PS.unwrap(), static_cast<int>(kv_heads),
													 static_cast<int>(num_tokens), static_cast<int>(num_splits), static_cast<int>(window_left), static_cast<float>(scale_log2),
													 gated ? ptr<const __nv_bfloat16>(gate) : nullptr, reinterpret_cast<const int64_t*>(parts), gated ? GS.unwrap() : 0,
													 part_offset, part_stride, static_cast<int>(part_rows), static_cast<float>(eps)};
		RuntimeCheck(cudaFuncSetAttribute(k::prefill_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, k::kSmemBytes) == cudaSuccess,
								 "muse_spark_prefill_attn: shared memory attribute");
		LaunchKernel(dim3(static_cast<uint32_t>(grid)), dim3(k::kThreads), device.unwrap(), k::kSmemBytes)(k::prefill_attn_kernel, params);
		if (num_splits > 1) {
			LaunchKernel(dim3(static_cast<uint32_t>((num_tokens * H.unwrap() + 7) / 8)), dim3(256), device.unwrap())(k::prefill_attn_combine_kernel, params);
		}
	}
};

}
