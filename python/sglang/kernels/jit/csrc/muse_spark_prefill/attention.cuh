#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include "../moe/w4a16_sm90_helpers.cuh"
#include <tvm/ffi/container/tensor.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace {
using namespace sglang::w4a16_sm90;
using sglang::device::PDLTriggerSecondary;
using sglang::device::PDLWaitPrimary;
constexpr int kKeysPerBlock = 128;
constexpr int kStages = 8;
constexpr int kStageBytes = 17408;
constexpr int kConsumerWGs = 3;
constexpr int kTileTokens = 8 * kConsumerWGs;
constexpr int kThreads = 128 * (kConsumerWGs + 1);
constexpr int kSmemQOffset = 1024;
constexpr int kSmemStagesOffset = kSmemQOffset + kConsumerWGs * 2 * 4096;
constexpr int kSmemBytes = kSmemStagesOffset + kStages * kStageBytes + 1024 + kConsumerWGs * 2 * 8192;
constexpr int kMergeSlotFloats = 38 * 128;
static_assert(kKeysPerBlock == 128 && kStages == 8, "the block shifts (>> 7) and stage masks (& 7) below assume these");
constexpr int kVoteMinKeyBlocks = 640;
#define SETREG_DEC "setmaxnreg.dec.sync.aligned.u32 24;\n"
#define SETREG_INC "setmaxnreg.inc.sync.aligned.u32 160;\n"
constexpr float kNegInf = -__builtin_huge_valf();
SGL_DEVICE void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
SGL_DEVICE void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
SGL_DEVICE void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
	uint32_t spins = 0;
	while (!mbar_try_wait(bar, parity)) {
		if (++spins > 16777216u) __trap();
	}
}
SGL_DEVICE void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
SGL_DEVICE void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
SGL_DEVICE void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
SGL_DEVICE void wgmma_wait() {
	asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
SGL_DEVICE void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
SGL_DEVICE uint64_t make_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
	uint64_t d = 0;
	d |= (uint64_t)((saddr & 0x3FFFFu) >> 4);
	d |= (uint64_t)((lbo & 0x3FFFFu) >> 4) << 16;
	d |= (uint64_t)((sbo & 0x3FFFFu) >> 4) << 32;
	return d;
}
#define WG_P10(t) "%" #t "0, %" #t "1, %" #t "2, %" #t "3, %" #t "4, %" #t "5, %" #t "6, %" #t "7, %" #t "8, %" #t "9"
#define WG_D8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
SGL_DEVICE void wgmma_ss_n128(float* d, uint64_t da, uint64_t db, int scale_d) {
	asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{" WG_P10() ", " WG_P10(1) ", " WG_P10(2) ", " WG_P10(3) ", " WG_P10(4) ", " WG_P10(5) ", %60, %61, %62, %63}, "
      "%64, %65, p, 1, 1;\n"
      "}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56)
      : "l"(da), "l"(db), "r"(scale_d));
}
SGL_DEVICE uint32_t pack_e4m3x4(float a, float b, float c, float d) {
	uint32_t r;
	asm(
	  "{\n .reg .b16 l, h;\n"
	  " cvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\n"
	  " cvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\n"
	  " mov.b32 %0, {l, h};\n}"
	  : "=r"(r)
	  : "f"(a), "f"(b), "f"(c), "f"(d));
	return r;
}
SGL_DEVICE void p_to_a(const float (&x)[64], int s, uint32_t* a) {
	const int g0 = 4 * s, g1 = 4 * s + 1, g2 = 4 * s + 2, g3 = 4 * s + 3;
	a[0] = pack_e4m3x4(x[4 * g0 + 0], x[4 * g0 + 1], x[4 * g1 + 0], x[4 * g1 + 1]);
	a[1] = pack_e4m3x4(x[4 * g0 + 2], x[4 * g0 + 3], x[4 * g1 + 2], x[4 * g1 + 3]);
	a[2] = pack_e4m3x4(x[4 * g2 + 0], x[4 * g2 + 1], x[4 * g3 + 0], x[4 * g3 + 1]);
	a[3] = pack_e4m3x4(x[4 * g2 + 2], x[4 * g2 + 3], x[4 * g3 + 2], x[4 * g3 + 3]);
}
struct Params {
	const uint8_t* q;
	const uint8_t* kimg;
	const uint8_t* vimg;
	const int* seqlens;
	const int* prefix;
	int* cnt;
	float* ws;
	uint16_t* out;
	const float* kscale;
	const float* vscale;
	float sm_log2;
	int q_len, nt, nblk, ntiles, nsched, grid_g, window;
	const uint8_t* kc;
	const uint8_t* vc;
	const int* pt;
	int slen;
	int* zero;
	int nzero;
	int trig;
};
SGL_DEVICE int tile_jlo(int window, int seq, int tok0) {
	if (!window) return 0;
	const int k0 = seq + tok0 - window + 1;
	return k0 > 0 ? k0 / kKeysPerBlock : 0;
}
SGL_DEVICE int tile_nblk(const Params& p, int t) {
	const int kend = min(p.slen - p.q_len + kTileTokens * (t % p.nt + 1), p.slen);
	return max((kend + kKeysPerBlock - 1) / kKeysPerBlock, 1);
}
SGL_DEVICE uint4 v_chunk_sw(const uint8_t* vs, int q) {
	const int r8 = q & 7, kcv = (q >> 3) & 7, g = q >> 6;
	const int d = 8 * g + r8;
	const int base = 32 * (kcv >> 1) + 16 * (kcv & 1);
	uint32_t w[4];
#pragma unroll
	for (int i4 = 0; i4 < 4; ++i4) {
		uint32_t acc = 0;
#pragma unroll
		for (int e = 0; e < 4; ++e) {
			const int i = 4 * i4 + e;
			const int off = 8 * ((i & 3) >> 1) + 2 * (i >> 2) + (i & 1);
			const int row = base + off;
			acc |= (uint32_t)vs[row * 64 + ((((d >> 4) ^ ((row >> 4) & 3)) << 4) | (d & 15))] << (8 * e);
		}
		w[i4] = acc;
	}
	return make_uint4(w[0], w[1], w[2], w[3]);
}
__global__ void __launch_bounds__(256) prep_kernel(const Params p) {
	const int tid = threadIdx.x;
	PDLTriggerSecondary<true>();
	if (blockIdx.x == (unsigned)p.nblk) {
		__shared__ int wsum[8];
		const int per = (p.ntiles + 255) / 256, t0 = tid * per, t1 = min(p.ntiles, t0 + per);
		int sum = 0;
		for (int t = t0; t < t1; ++t) sum += tile_nblk(p, t);
		int v = sum;
		const int lane = tid & 31, w = tid >> 5;
#pragma unroll
		for (int o = 1; o < 32; o <<= 1) {
			const int n = __shfl_up_sync(0xffffffffu, v, o);
			if (lane >= o) v += n;
		}
		if (lane == 31) wsum[w] = v;
		__syncthreads();
		int run = v - sum;
		for (int i = 0; i < w; ++i) run += wsum[i];
		int* prefix = const_cast<int*>(p.prefix);
		for (int t = t0; t < t1; ++t) {
			prefix[t] = run;
			run += tile_nblk(p, t);
		}
		if (tid == 255) prefix[p.ntiles] = run;
		for (int t = tid; t < kConsumerWGs * p.ntiles; t += 256) p.cnt[t] = 0;
		if (tid == 0) {
			int* x = p.cnt + kConsumerWGs * p.ntiles;
			x[0] = p.slen;
			reinterpret_cast<float*>(x)[1] = reinterpret_cast<float*>(x)[2] = 1.f;
		}
		PDLWaitPrimary<true>();
		return;
	}
	const int j = blockIdx.x;
	__shared__ __align__(16) uint8_t vs[2][128 * 64];
	__shared__ int rows_s[128];
	if (tid < 128) {
		const int key = j * kKeysPerBlock + tid;
		rows_s[tid] = key < p.slen ? p.pt[key] : -1;
	}
	__syncthreads();
	if ((j + 1) * kKeysPerBlock > p.slen - p.q_len) PDLWaitPrimary<true>();
	uint4 kv[2][2], vv[2][2];
#pragma unroll
	for (int u = 0; u < 2; ++u) {
		const int q = tid + 256 * u;
		const int rk = rows_s[8 * (q >> 5) + (q & 7)];
		const int rv = rows_s[q >> 2];
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			kv[h][u] = rk >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.kc + (size_t)rk * 128 + h * 64 + ((q >> 3) & 3) * 16)) : make_uint4(0, 0, 0, 0);
			vv[h][u] = rv >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.vc + (size_t)rv * 128 + h * 64 + (q & 3) * 16)) : make_uint4(0, 0, 0, 0);
		}
	}
	PDLWaitPrimary<true>();
#pragma unroll
	for (int h = 0; h < 2; ++h) {
#pragma unroll
		for (int u = 0; u < 2; ++u) {
			const int q = tid + 256 * u, r = q >> 2, c = q & 3;
			*reinterpret_cast<uint4*>(const_cast<uint8_t*>(p.kimg) + (size_t)(h * p.nblk + j) * 8192 + q * 16) = kv[h][u];
			*reinterpret_cast<uint4*>(&vs[h][r * 64 + ((c ^ ((r >> 4) & 3)) << 4)]) = vv[h][u];
		}
	}
	__syncthreads();
#pragma unroll
	for (int h = 0; h < 2; ++h) {
#pragma unroll
		for (int u = 0; u < 2; ++u) {
			const int q = tid + 256 * u;
			*reinterpret_cast<uint4*>(const_cast<uint8_t*>(p.vimg) + (size_t)(h * p.nblk + j) * 8192 + q * 16) = v_chunk_sw(vs[h], q);
		}
	}
}
SGL_DEVICE int find_tile(const int* prefix, int ntiles, int s) {
	int lo = 0, hi = ntiles;
	const int lane = threadIdx.x & 31;
	while (hi - lo > 1) {
		const int span = hi - lo;
		const int step = (span + 31) >> 5;
		const int idx = lo + lane * step;
		const bool pred = (idx < hi) && (__ldg(prefix + idx) <= s);
		const unsigned bal = __ballot_sync(0xffffffffu, pred);
		const int n = __popc(bal);
		lo = lo + (n - 1) * step;
		hi = min(hi, lo + step);
	}
	return lo;
}
SGL_DEVICE int cta_of(long long x, long long g, long long ptot) { return (int)(((x + 1) * g - 1) / ptot); }
SGL_DEVICE void o_fence(float (&O)[36]) {
#pragma unroll
	for (int i = 0; i < 36; ++i) reg_fence(O[i]);
}
SGL_DEVICE void o_rescale(float (&O)[36], float& a0, float& a1) {
#pragma unroll
	for (int i = 0; i < 32; ++i) O[i] *= (i & 2) ? a1 : a0;
}
SGL_DEVICE void kl_mask(float (&S)[64], int kbase, int lim0, int lim1, int wlo) {
#pragma unroll
	for (int j = 0; j < 16; ++j) {
#pragma unroll
		for (int e = 0; e < 4; ++e) {
			const int key = kbase + 8 * j + (e & 1);
			const int lim = (e & 2) ? lim1 : lim0;
			if (key > lim || key < lim - wlo) S[4 * j + e] = kNegInf;
		}
	}
}
SGL_DEVICE void kl_rowmax(const float (&S)[64], float& m0, float& m1) {
	float a0 = fmaxf(S[0], S[1]), a1 = fmaxf(S[4], S[5]), c0 = fmaxf(S[2], S[3]), c1 = fmaxf(S[6], S[7]);
#pragma unroll
	for (int j = 2; j < 16; j += 2) {
		a0 = fmaxf(a0, fmaxf(S[4 * j], S[4 * j + 1]));
		a1 = fmaxf(a1, fmaxf(S[4 * j + 4], S[4 * j + 5]));
		c0 = fmaxf(c0, fmaxf(S[4 * j + 2], S[4 * j + 3]));
		c1 = fmaxf(c1, fmaxf(S[4 * j + 6], S[4 * j + 7]));
	}
	m0 = fmaxf(a0, a1);
	m1 = fmaxf(c0, c1);
}
SGL_DEVICE void kl_exp32(float (&x)[64], float A, float ms0, float ms1, float& L0, float& L1) {
	float s0 = 0.f, s1 = 0.f;
#pragma unroll
	for (int j = 0; j < 16; ++j) {
#pragma unroll
		for (int e = 0; e < 4; ++e) x[4 * j + e] = ex2f(fmaf(x[4 * j + e], A, (e & 2) ? -ms1 : -ms0));
		s0 += x[4 * j + 0] + x[4 * j + 1];
		s1 += x[4 * j + 2] + x[4 * j + 3];
	}
	L0 += s0;
	L1 += s1;
}
#define KL_ST(jj) ((uint32_t)((jj) - jb) & 7u)
#define KL_WAIT_QK(jj) \
	do { \
		const uint32_t st_ = KL_ST(jj); \
		mbar_wait(bar_full + 8u * st_, (cu >> st_) & 1u); \
		cu ^= 1u << st_; \
		const uint64_t dk_ = dk0 + (uint64_t)((KL_ST(jj)) * (kStageBytes / 16)); \
		wgmma_fence(); \
		wgmma_ss_n128(S, dq0, dk_, 0); \
		wgmma_ss_n128(S, dq0 + 16, dk_ + 16, 1); \
		wgmma_commit(); \
	} while (0)
#define WS_SRC(cf) (p.ws + ((size_t)((cf) * 2 + ((long long)(cf) * ptot / gg >= tbeg ? 0 : 1)) * kConsumerWGs + cwg) * kMergeSlotFloats)
SGL_DEVICE void write_out(const Params& p, const float (&O)[36], float vsc, int b, int tl0, int h, int gl, int c4) {
	const float l0 = O[32], l1 = O[34];
	const float i0 = l0 > 0.f ? vsc / l0 : 0.f;
	const float i1 = l1 > 0.f ? vsc / l1 : 0.f;
	uint32_t* o32 = reinterpret_cast<uint32_t*>(p.out);
	if (tl0 < p.q_len) {
		const size_t base = ((size_t)(b * p.q_len + tl0) * 1024 + (h * 8 + gl) * 64 + 2 * c4) >> 1;
#pragma unroll
		for (int j = 0; j < 8; ++j) o32[base + 4 * j] = pk_bf16(O[4 * j] * i0, O[4 * j + 1] * i0);
	}
	if (tl0 + 1 < p.q_len) {
		const size_t base = ((size_t)(b * p.q_len + tl0 + 1) * 1024 + (h * 8 + gl) * 64 + 2 * c4) >> 1;
#pragma unroll
		for (int j = 0; j < 8; ++j) o32[base + 4 * j] = pk_bf16(O[4 * j + 2] * i1, O[4 * j + 3] * i1);
	}
}
template <bool LAZY>
__global__ void __launch_bounds__(kThreads, 1) attn_main(const Params p) {
	extern __shared__ uint8_t smem_dyn[];
	__shared__ int flag_s[kConsumerWGs];
	const uint32_t sraw = smem_u32(smem_dyn);
	const uint32_t sbase = (sraw + 1023u) & ~1023u;
	uint8_t* sgen = smem_dyn + (sbase - sraw);
	const int tid = threadIdx.x;
	const int wg = tid >> 7;
	const int ltid = tid & 127;
	PDLWaitPrimary<true>();
	if (p.trig) PDLTriggerSecondary<true>();
	if (p.zero != nullptr && blockIdx.x == 0) {
		for (int i = tid; i < p.nzero; i += kThreads) p.zero[i] = 0;
	}
	const uint32_t bar_full = sbase;
	const uint32_t bar_empty = sbase + 8 * kStages;
	if (tid == 0) {
		for (int s = 0; s < kStages; ++s) {
			mbar_init(bar_full + 8 * s, 1);
			mbar_init(bar_empty + 8 * s, 128 * kConsumerWGs);
		}
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	if (wg == 0 && ltid == 0) {
		asm volatile("st.shared.u32 [%0], %1;" ::"r"(sbase + 640), "r"((uint32_t)make_desc(sbase + kSmemStagesOffset, 128, 512)) : "memory");
		asm volatile("st.shared.u32 [%0], %1;" ::"r"(sbase + 644), "r"((uint32_t)make_desc(sbase + kSmemStagesOffset + 8192, 128, 1024)) : "memory");
	}
	if (wg == 0) {
		for (int s = 0; s < kStages; ++s) {
			uint8_t* ones = sgen + kSmemStagesOffset + s * kStageBytes + 16384;
			if (ltid < 64) *reinterpret_cast<uint4*>(ones + ltid * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
		}
		fence_proxy_async();
	}
	__syncthreads();
	const int cta = blockIdx.x;
	const long long ptot = p.prefix[p.nsched];
	const int gg = (int)(ptot < (long long)p.grid_g ? ptot : (long long)p.grid_g);
	const long long s_pos = cta < gg ? (long long)cta * ptot / gg : 0;
	const long long e_pos = cta < gg ? (long long)(cta + 1) * ptot / gg : 0;
	const bool active = s_pos < e_pos;
	if (wg == 0) {
		asm volatile(SETREG_DEC ::: "memory");
		if (active && tid < 32) {
			const int sp_first = find_tile(p.prefix, p.nsched, (int)s_pos);
			if (tid == 0) {
				int sp = sp_first;
				long long pos = s_pos;
				uint32_t pu = 0, lst = 0xffffffffu, lph = 0;
				while (pos < e_pos) {
					const int tbeg = p.prefix[sp], tend = p.prefix[sp + 1];
					const int fe = (int)(e_pos < (long long)tend ? e_pos : (long long)tend);
					const int jb = (int)pos - tbeg, je = fe - tbeg;
					const int bh = sp / p.nt;
					const int jlo = tile_jlo(p.window, p.seqlens[bh >> 1] - p.q_len, (sp % p.nt) * kTileTokens);
					const size_t img = (size_t)bh * p.nblk + jlo;
					for (int j = jb; j < je; ++j) {
						const uint32_t st = (uint32_t)(j - jb) & 7u;
						mbar_wait(bar_empty + 8 * st, ((pu >> st) & 1u) ^ 1u);
						pu ^= 1u << st;
						lst = st;
						lph = ((pu >> st) & 1u) ^ 1u;
						const uint32_t fb = bar_full + 8 * st;
						mbar_expect_tx(fb, 16384);
						const uint32_t dst = sbase + kSmemStagesOffset + st * kStageBytes;
						bulk_g2s(dst, p.kimg + (img + j) * 8192, 8192, fb);
						bulk_g2s(dst + 8192, p.vimg + (img + j) * 8192, 8192, fb);
					}
					pos = fe;
					++sp;
				}
				if (lst != 0xffffffffu) mbar_wait(bar_empty + 8 * lst, lph);
			}
			__syncwarp();
		}
	} else {
		const int cwg = wg - 1;
		auto load_q = [&](int tq, int qb) {
			const int tt = tq % p.nt, bh = tq / p.nt, h = bh & 1, b = bh >> 1;
			const uint32_t qa = sbase + kSmemQOffset + (cwg * 2 + qb) * 4096;
#pragma unroll
			for (int u = 0; u < 2; ++u) {
				const int qq = ltid + 128 * u;
				const int g = qq >> 5, kc = (qq >> 3) & 3, r8 = qq & 7;
				const int tl = tt * kTileTokens + 8 * cwg + g;
				const bool valid = tl < p.q_len;
				const uint8_t* src = p.q + ((size_t)(b * p.q_len + (valid ? tl : 0)) * 1024 + h * 512 + r8 * 64 + kc * 16);
				cp_async16(qa + qq * 16, src, valid ? 16u : 0u);
			}
			cp_commit();
		};
		asm volatile(SETREG_INC ::: "memory");
		if (active) {
			const int warp = ltid >> 5;
			const int lane = ltid & 31;
			const int gl = lane >> 2;
			const int c4 = lane & 3;
			const float A = p.sm_log2 * __ldg(p.kscale);
			const float vsc = __ldg(p.vscale);
			int sp = find_tile(p.prefix, p.nsched, (int)s_pos);
			long long pos = s_pos;
			uint32_t cu = 0;
			int fidx = 0;
			load_q(sp, 0);
			while (pos < e_pos) {
				const int tbeg = p.prefix[sp], tend = p.prefix[sp + 1];
				const int fe = (int)(e_pos < (long long)tend ? e_pos : (long long)tend);
				const int jb = (int)pos - tbeg, je = fe - tbeg;
				const bool whole = (jb == 0) && (fe == tend);
				const int tt = sp % p.nt, bh = sp / p.nt, h = bh & 1, b = bh >> 1;
				const int seq = p.seqlens[b] - p.q_len;
				const int tok0 = tt * kTileTokens;
				const int qb = fidx & 1;
				named_barrier(1 + cwg, 128);
				const bool has_next = fe < e_pos;
				if (has_next) {
					load_q(sp + 1, qb ^ 1);
					asm volatile("cp.async.wait_group 1;" ::: "memory");
				} else {
					cp_wait<0>();
				}
				fence_proxy_async();
				named_barrier(1 + cwg, 128);
				float O[36];
#pragma unroll
				for (int i = 0; i < 36; ++i) O[i] = 0;
				float b0, b1, L0 = 0.f, L1 = 0.f;
				const int tl0 = tok0 + 8 * cwg + 2 * warp;
				const uint64_t dq0 = ((uint64_t)__reduce_max_sync(0xffffffffu, (uint32_t)make_desc(sbase + kSmemQOffset + (cwg * 2 + qb) * 4096, 128, 512))) |
				                     (make_desc(0, 128, 512) & 0xFFFFFFFF00000000ull);
				const uint64_t dk0 = make_desc(sbase + kSmemStagesOffset, 128, 512);
				const uint64_t dv0 = make_desc(sbase + kSmemStagesOffset + 8192, 128, 1024);
				lds32(sbase + 640);
				lds32(sbase + 644);
				const int lim0 = __reduce_max_sync(0xffffffffu, seq + tl0);
				const int lim1 = lim0 + 1;
				const int mask_from = seq + tok0 + 8 * cwg;
				const int wlo = p.window ? p.window - 1 : 0x3fffffff;
				const int mask_lo = p.window ? seq + tok0 + 8 * (cwg + 1) - 1 - wlo : -0x3fffffff;
				const int jlo = __reduce_max_sync(0xffffffffu, tile_jlo(p.window, seq, (sp % p.nt) * kTileTokens));
				int jm0 = ((mask_lo + (kKeysPerBlock - 1)) >> 7) - jlo;
				const int jm1 = (((mask_from - (kKeysPerBlock - 1)) >> 7) + 1) - jlo;
				jm0 = __reduce_max_sync(0xffffffffu, jm0);
				const int jmspan = __reduce_max_sync(0xffffffffu, max(jm1 - jm0, 0));
				uint32_t pa[16];
				float S[64];
				const float kA = p.sm_log2 * __ldg(p.kscale);
				float vt0 = kNegInf, vt1 = kNegInf;
				float ms0 = 0.f, ms1 = 0.f;
				float ra0 = 1.f, ra1 = 1.f;
				bool rchg = false;
				auto kl_soft = [&](int jj) {
					if ((uint32_t)(jj - jm0) >= (uint32_t)jmspan) kl_mask(S, (jlo + jj) * kKeysPerBlock + 2 * c4, lim0, lim1, wlo);
					float m0, m1;
					kl_rowmax(S, m0, m1);
					rchg = LAZY ? __any_sync(0xffffffffu, (m0 > vt0) || (m1 > vt1)) : true;
					ra0 = 1.f;
					ra1 = 1.f;
					if (rchg) {
						m0 = quad_max(m0);
						m1 = quad_max(m1);
						const float n0 = fmaxf(vt0, m0), n1 = fmaxf(vt1, m1);
						const float q0 = (n0 == kNegInf) ? 0.f : n0, q1 = (n1 == kNegInf) ? 0.f : n1;
						ra0 = (n0 == vt0) ? 1.f : ex2f((vt0 - q0) * kA);
						ra1 = (n1 == vt1) ? 1.f : ex2f((vt1 - q1) * kA);
						vt0 = n0;
						vt1 = n1;
						ms0 = (n0 == kNegInf) ? 0.f : fmaf(n0, kA, -8.f);
						ms1 = (n1 == kNegInf) ? 0.f : fmaf(n1, kA, -8.f);
						L0 *= ra0;
						L1 *= ra1;
					}
					kl_exp32(S, kA, ms0, ms1, L0, L1);
				};
				auto kl_tail = [&]() {
					if (rchg) { o_rescale(O, ra0, ra1); }
#pragma unroll
					for (int s = 0; s < 4; ++s) p_to_a(S, s, &pa[4 * s]);
				};
				auto kl_pv = [&](uint32_t st) {
					const uint64_t dv = dv0 + (uint64_t)(st * (kStageBytes / 16));
					wgmma_fence();
#pragma unroll
					for (int s = 0; s < 4; ++s) wgmma_e4m3_n64(O, &pa[4 * s], dv + 16 * s, 1);
					wgmma_commit();
				};
				{
					KL_WAIT_QK(jb);
					wgmma_wait<0>();
#pragma unroll
					for (int i = 0; i < 64; ++i) reg_fence(S[i]);
					kl_soft(jb);
					kl_tail();
				}
				for (int jj = jb + 1; jj < je; ++jj) {
					KL_WAIT_QK(jj);
					kl_pv(KL_ST(jj - 1));
					wgmma_wait<1>();
#pragma unroll
					for (int i = 0; i < 64; ++i) reg_fence(S[i]);
					kl_soft(jj);
					wgmma_wait<0>();
					o_fence(O);
					mbar_arrive(bar_empty + 8 * (KL_ST(jj - 1)));
					kl_tail();
				}
				kl_pv(KL_ST(je - 1));
				wgmma_wait<0>();
				o_fence(O);
				L0 = quad_sum(L0);
				L1 = quad_sum(L1);
				mbar_arrive(bar_empty + 8 * (KL_ST(je - 1)));
				b0 = (vt0 == kNegInf) ? kNegInf : vt0 * kA;
				b1 = (vt1 == kNegInf) ? kNegInf : vt1 * kA;
				O[32] = L0;
				O[34] = L1;
				if (!whole) {
					const float n0 = O[32] > 0.f ? 1.f / O[32] : 0.f, n1 = O[34] > 0.f ? 1.f / O[34] : 0.f;
					b0 = O[32] > 0.f ? (b0 - 8.f + log2f(O[32])) : kNegInf;
					b1 = O[34] > 0.f ? (b1 - 8.f + log2f(O[34])) : kNegInf;
#pragma unroll
					for (int i = 0; i < 32; ++i) O[i] *= (i & 2) ? n1 : n0;
					O[32] = 1.f;
					O[34] = 1.f;
				}
				if (whole) {
					write_out(p, O, vsc, b, tl0, h, gl, c4);
				} else {
					const int slot = fidx == 0 ? 0 : 1;
					float* wsb = p.ws + ((size_t)(cta * 2 + slot) * kConsumerWGs + cwg) * kMergeSlotFloats;
#pragma unroll
					for (int i = 0; i < 36; ++i) wsb[i * 128 + ltid] = O[i];
					wsb[36 * 128 + ltid] = b0;
					wsb[37 * 128 + ltid] = b1;
					__threadfence();
					named_barrier(1 + cwg, 128);
					const int clo = cta_of(tbeg, gg, ptot), chi = cta_of(tend - 1, gg, ptot);
					if (ltid == 0) {
						const int old = atomicAdd(&p.cnt[sp * kConsumerWGs + cwg], 1);
						flag_s[cwg] = (old == chi - clo) ? 1 : 0;
					}
					named_barrier(1 + cwg, 128);
					if (flag_s[cwg]) {
						__threadfence();
						{
							float lm0 = kNegInf, lm1 = kNegInf;
							for (int cf = clo; cf <= chi; ++cf) {
								const float* src = WS_SRC(cf);
								lm0 = fmaxf(lm0, __ldcg(src + 36 * 128 + ltid));
								lm1 = fmaxf(lm1, __ldcg(src + 37 * 128 + ltid));
							}
							const float lq0 = (lm0 == kNegInf) ? 0.f : lm0, lq1 = (lm1 == kNegInf) ? 0.f : lm1;
							float ss0 = 0.f, ss1 = 0.f;
							for (int cf = clo; cf <= chi; ++cf) {
								const float* src = WS_SRC(cf);
								ss0 += ex2f(__ldcg(src + 36 * 128 + ltid) - lq0);
								ss1 += ex2f(__ldcg(src + 37 * 128 + ltid) - lq1);
							}
							const float lg0 = (ss0 > 0.f) ? log2f(ss0) + lq0 : 0.f, lg1 = (ss1 > 0.f) ? log2f(ss1) + lq1 : 0.f;
#pragma unroll
							for (int i = 0; i < 36; ++i) O[i] = 0.f;
							for (int cf = clo; cf <= chi; ++cf) {
								const float* src = WS_SRC(cf);
								const float w0 = ex2f(__ldcg(src + 36 * 128 + ltid) - lg0), w1 = ex2f(__ldcg(src + 37 * 128 + ltid) - lg1);
#pragma unroll
								for (int i = 0; i < 8; ++i) {
									O[4 * i + 0] = fmaf(w0, __ldcg(src + (4 * i + 0) * 128 + ltid), O[4 * i + 0]);
									O[4 * i + 1] = fmaf(w0, __ldcg(src + (4 * i + 1) * 128 + ltid), O[4 * i + 1]);
									O[4 * i + 2] = fmaf(w1, __ldcg(src + (4 * i + 2) * 128 + ltid), O[4 * i + 2]);
									O[4 * i + 3] = fmaf(w1, __ldcg(src + (4 * i + 3) * 128 + ltid), O[4 * i + 3]);
								}
							}
							O[32] = 1.f;
							O[34] = 1.f;
						}
						write_out(p, O, vsc, b, tl0, h, gl, c4);
					}
					named_barrier(1 + cwg, 128);
				}
				++fidx;
				pos = fe;
				++sp;
			}
		}
	}
}
#undef KL_ST
#undef KL_WAIT_QK
#undef WS_SRC
}  // namespace
namespace sglang {
struct MuseSparkPrefillAttention {
	using TV = const tvm::ffi::TensorView;
	template <typename T>
	static T* ptr(TV t) {
		return static_cast<T*>(t.data_ptr());
	}
	static void run(TV q8, TV k_cache, TV v_cache, TV page_row, TV out, TV ws, double softmax_scale, int64_t slen, int64_t slices) {
		Params p{};
		p.q = ptr<const uint8_t>(q8);
		p.kc = ptr<const uint8_t>(k_cache);
		p.vc = ptr<const uint8_t>(v_cache);
		p.pt = ptr<const int>(page_row);
		p.out = ptr<uint16_t>(out);
		p.sm_log2 = static_cast<float>(softmax_scale * 1.4426950408889634);
		p.slen = (int)slen;
		p.q_len = (int)q8.size(0);
		p.nt = (p.q_len + kTileTokens - 1) / kTileTokens;
		p.nsched = p.ntiles = 2 * p.nt;
		p.nblk = (p.slen + kKeysPerBlock - 1) / kKeysPerBlock;
		p.grid_g = (int)slices;
		uint8_t* base = ptr<uint8_t>(ws);
		p.kimg = base;
		p.vimg = base + (size_t)16384 * p.nblk;
		p.ws = reinterpret_cast<float*>(base + (size_t)32768 * p.nblk);
		int* ints = reinterpret_cast<int*>(p.ws + (size_t)p.grid_g * 2 * kConsumerWGs * kMergeSlotFloats);
		p.prefix = ints;
		p.cnt = ints + p.ntiles + 1;
		p.seqlens = p.cnt + kConsumerWGs * p.ntiles;
		p.kscale = reinterpret_cast<const float*>(p.seqlens + 1);
		p.vscale = p.kscale + 1;
		static bool attrs_set = false;
		if (!attrs_set) {
			for (auto k : {attn_main<true>, attn_main<false>}) cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
			attrs_set = true;
		}
		const cudaStream_t stream = host::LaunchKernel::resolve_device(q8.device());
		host::LaunchKernel(dim3(p.nblk + 1), dim3(256), stream).enable_pdl(true)(prep_kernel, p);
		host::LaunchKernel launch(dim3(p.grid_g), dim3(kThreads), stream, kSmemBytes);
		launch.enable_pdl(true);
		if (p.nblk >= kVoteMinKeyBlocks || 2 * (p.slen - p.q_len) >= 5 * p.q_len) {
			launch(attn_main<true>, p);
		} else {
			launch(attn_main<false>, p);
		}
	}
};
}  // namespace sglang
