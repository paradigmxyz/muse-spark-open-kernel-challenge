#pragma once

#include <sgl_kernel/tensor.h>

#include <cudaTypedefs.h>

#include <climits>
#include <cstring>
#include <type_traits>

#include "../gemm/nvfp4_small_moe/nvfp4_tile_decode.cuh"

namespace sglang {

namespace device::muse_moe_persist {

using namespace nvfp4_tile;

inline constexpr int kK = 4096;
inline constexpr int kStages = 8;
inline constexpr int kWide = 136;
inline constexpr int kTok = kWide * 128;
inline constexpr int kCodes = 16 * 512;
inline constexpr int kQTok = 32 * 128;
inline constexpr int kStage = kTok + kCodes + 1024;
inline constexpr int kSmem = kStages * kStage + 1024;
inline constexpr int kLocal = 32;
inline constexpr int kCnt = 512;
inline constexpr int kPlanThreads = 1024;
inline constexpr int kPlanRoutes = 4096;
static_assert(kStage % 1024 == 0 && kQTok + 2 * kCodes + 2048 <= kStage, "stage layout");
inline constexpr int kStageRows = 2;
inline constexpr int kMaxMoves = 8 * kStageRows;
inline constexpr int64_t kTicketBytes = int64_t{1} << 19;
inline constexpr int64_t kW13Bytes = int64_t{2} * kK * kK / 2, kS13Bytes = int64_t{2} * kK * kK / 16;
inline constexpr int64_t kW2Bytes = int64_t{kK} * kK / 2, kS2Bytes = int64_t{kK} * kK / 16;
inline constexpr int kTickets = static_cast<int>((kW13Bytes + kS13Bytes + kW2Bytes + kS2Bytes) / kTicketBytes);
static_assert(kW13Bytes % kTicketBytes == 0 && kS13Bytes % kTicketBytes == 0 && kW2Bytes % kTicketBytes == 0 &&
									kS2Bytes % kTicketBytes == 0, "tickets tile every field of a staging row");
inline constexpr int kCopyCtas = 8;
inline constexpr long long kCopyWaitBound = 1ll << 24;

SGL_DEVICE_HOST int box_rows(int i) {
	return i == 0 ? 8 : i == 1 ? 16 : i == 2 ? 32 : i == 3 ? 64 : i == 4 ? 96 : i == 5 ? 128 : kWide;
}
SGL_DEVICE_HOST int box_index(int n) {
	return n <= 8 ? 0 : n <= 16 ? 1 : n <= 32 ? 2 : n <= 64 ? 3 : n <= 96 ? 4 : n <= 128 ? 5 : 6;
}

struct Maps {
	CUtensorMap xs[7], inter[7], w[10];
};
struct StageMaps : Maps {
	CUtensorMap sw[10];
};
struct StageSrc {
	uint64_t bank[8][6], stage[6], rows[8];
	int own_rows, me, on;
};
struct NoStage {};
template <bool kEpStage>
using MapsOf = std::conditional_t<kEpStage, StageMaps, Maps>;
template <bool kEpStage>
using SrcOf = std::conditional_t<kEpStage, StageSrc, NoStage>;

struct Params {
	const float *gs13, *gs2;
	bf16_t *inter, *out;
	const int32_t* pair_route;
	const int4* chunks;
	int32_t *ctl, *done;
	const int4* moves;
	int32_t* copy;
	const float *sgs13, *sgs2;
	bool alias;
};

struct Work {
	int n, max_chunks, ctas;
	SGL_DEVICE_HOST Work(int routes)
			: n(routes), max_chunks(routes / 128 + kLocal + 5 + kStageRows), ctas((routes + kPlanRoutes - 1) / kPlanRoutes) {}
	SGL_DEVICE_HOST int chunks() const { return 2 * n; }
	SGL_DEVICE_HOST int ctl() const { return chunks() + 4 * max_chunks; }
	SGL_DEVICE_HOST int done() const { return ctl() + 4; }
	SGL_DEVICE_HOST int moves() const { return (done() + max_chunks + 3) & ~3; }
	SGL_DEVICE_HOST int copy() const { return moves() + 4 * kMaxMoves + 4; }
	SGL_DEVICE_HOST int runs() const { return copy() + 2 + kStageRows; }
	SGL_DEVICE_HOST int64_t total() const { return runs() + n; }
};
static_assert(kStageRows == 2, "Work::runs() keeps 16-byte alignment with 2 + kStageRows copy counters");

SGL_DEVICE void mbar_arrive(uint32_t bar, uint32_t count = 1) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}

SGL_DEVICE void tma_load(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
							 ::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}

SGL_DEVICE void cons_sync() {
	asm volatile("bar.sync 1, 256;\n" ::: "memory");
}

SGL_DEVICE void store_sync() {
	asm volatile("bar.sync 2, 64;\n" ::: "memory");
}

SGL_DEVICE void bulk_fence() {
	asm volatile("cp.async.bulk.wait_group 0;\nfence.proxy.async.global;\n" ::: "memory");
}

template <int kN>
struct Mma;

#define MP_C4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define MP_C8(i) MP_C4(i), MP_C4(i + 4)
#define MP_C16(i) MP_C8(i), MP_C8(i + 8)
#define MP_C32(i) MP_C16(i), MP_C16(i + 16)
#define MP_G(a, b, c, d) "%" #a ", %" #b ", %" #c ", %" #d
#define MP_D16 MP_G(0, 1, 2, 3) ", " MP_G(4, 5, 6, 7) ", " MP_G(8, 9, 10, 11) ", " MP_G(12, 13, 14, 15)
#define MP_D24 MP_D16 ", " MP_G(16, 17, 18, 19) ", " MP_G(20, 21, 22, 23)
#define MP_D32 MP_D24 ", " MP_G(24, 25, 26, 27) ", " MP_G(28, 29, 30, 31)
#define MP_D40 MP_D32 ", " MP_G(32, 33, 34, 35) ", " MP_G(36, 37, 38, 39)
#define MP_D48 MP_D40 ", " MP_G(40, 41, 42, 43) ", " MP_G(44, 45, 46, 47)
#define MP_D56 MP_D48 ", " MP_G(48, 49, 50, 51) ", " MP_G(52, 53, 54, 55)
#define MP_D64 MP_D56 ", " MP_G(56, 57, 58, 59) ", " MP_G(60, 61, 62, 63)
#define MP_D68 MP_D64 ", " MP_G(64, 65, 66, 67)
#define MP_MMA(N, DREGS, AREGS, ...)                                                                              \
  template <>                                                                                                     \
  struct Mma<N> {                                                                                                 \
    SGL_DEVICE static void run(float* d, const uint32_t* a, uint64_t desc) {                                      \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" DREGS "}, " AREGS ", 1, 1, 1, 0;\n" \
                   : __VA_ARGS__                                                                                  \
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));                                      \
    }                                                                                                             \
  };

MP_MMA(32, MP_D16, "{%16, %17, %18, %19}, %20", MP_C16(0))
MP_MMA(48, MP_D24, "{%24, %25, %26, %27}, %28", MP_C16(0), MP_C8(16))
MP_MMA(64, MP_D32, "{%32, %33, %34, %35}, %36", MP_C32(0))
MP_MMA(80, MP_D40, "{%40, %41, %42, %43}, %44", MP_C32(0), MP_C8(32))
MP_MMA(96, MP_D48, "{%48, %49, %50, %51}, %52", MP_C32(0), MP_C16(32))
MP_MMA(112, MP_D56, "{%56, %57, %58, %59}, %60", MP_C32(0), MP_C16(32), MP_C8(48))
MP_MMA(128, MP_D64, "{%64, %65, %66, %67}, %68", MP_C32(0), MP_C32(32))
MP_MMA(136, MP_D68, "{%68, %69, %70, %71}, %72", MP_C32(0), MP_C32(32), MP_C4(64))

template <int N>
SGL_DEVICE void issue(float* acc0, float* acc1, const uint32_t* a, uint32_t b) {
	const uint32_t lo = (b >> 4) | 0x10000u;
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const uint64_t desc = (static_cast<uint64_t>(0x40000040u) << 32) | (lo + 2 * j);
		Mma<N>::run(acc0, a + 4 * j, desc);
		Mma<N>::run(acc1, a + 16 + 4 * j, desc);
	}
}

SGL_DEVICE void dequant16(const uint4& q, uint32_t rows, uint32_t* a) {
	const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
	for (int i = 0; i < 4; ++i) dequant8_rows(w[i], rows, *reinterpret_cast<uint32_t(*)[4]>(a + 4 * i));
}

SGL_DEVICE void dequant(const uint8_t* c, const uint8_t* s, int wg, int warp, int lane, uint32_t* a) {
	const uint32_t sc = *reinterpret_cast<const uint32_t*>(s + (4 * wg + warp) * 128 + lane * 4);
#pragma unroll
	for (int i = 0; i < 2; ++i)
		dequant16(*reinterpret_cast<const uint4*>(c + (8 * wg + 2 * warp + i) * 512 + lane * 16), scale_rows(sc, i), a + 16 * i);
}

SGL_DEVICE void dequant1(const uint8_t* c, const uint8_t* s, int tile, int lane, uint32_t* a) {
	const uint32_t sc = *reinterpret_cast<const uint32_t*>(s + (tile >> 1) * 128 + lane * 4);
	dequant16(*reinterpret_cast<const uint4*>(c + tile * 512 + lane * 16), scale_rows(sc, tile & 1), a);
}

template <int R>
SGL_DEVICE void keep(uint32_t (&a)[R]) {
#pragma unroll
	for (int i = 0; i < R; ++i) asm volatile("" : "+r"(a[i])::"memory");
}

template <int R>
SGL_DEVICE void keep(float* a) {
#pragma unroll
	for (int i = 0; i < R; ++i) asm volatile("" : "+f"(a[i])::"memory");
}

template <int N, int kTiles>
SGL_DEVICE void k_loop(uint8_t* smem, uint32_t full, uint32_t empty, int wg, int warp, int lane,
											 float (*acc)[kWide / 2]) {
	constexpr int R = 16 * kTiles;
	uint32_t a0[R], a1[R];
	auto step = [&](int kc, uint32_t* a) {
		uint8_t* st = smem + (kc % kStages) * kStage;
		mbar_wait(full + 8 * (kc % kStages), (kc / kStages) & 1);
		if constexpr (kTiles == 4) {
			dequant(st + kQTok, st + kQTok + 2 * kCodes, wg, warp, lane, a);
			dequant(st + kQTok + kCodes, st + kQTok + 2 * kCodes + 1024, wg, warp, lane, a + 32);
		} else {
			dequant(st + kTok, st + kTok + kCodes, wg, warp, lane, a);
		}
		asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
		issue<N>(acc[0], acc[1], a, smem_u32(st));
		if constexpr (kTiles == 4) issue<N>(acc[2], acc[3], a + 32, smem_u32(st));
		asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
		asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
	};
	for (int kc = 0; kc < kK / 64; kc += 2) {
		const bool rel = kc != kK / 64 - 2;
		step(kc, a0);
		keep(a1);
		if (kc > 0 && lane == 0 && rel) mbar_arrive(empty + 8 * ((kc - 1) % kStages));
		step(kc + 1, a1);
		keep(a0);
		if (lane == 0 && rel) mbar_arrive(empty + 8 * (kc % kStages));
	}
	asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
	keep(a0);
	keep(a1);
}

template <int N, int kTiles>
SGL_DEVICE void k_loop_sync(uint8_t* smem, uint32_t full, uint32_t empty, int wg, int warp, int lane,
														float (*acc)[kWide / 2]) {
	constexpr int kSub = kTiles == 1 ? 2 : 1;
	for (int sl = 0; sl < kK / 64 / kSub; ++sl) {
		uint8_t* st = smem + (sl % kStages) * kStage;
		mbar_wait(full + 8 * (sl % kStages), (sl / kStages) & 1);
		uint32_t a[kSub][16 * kTiles], b[kSub][N / 8][8];
#pragma unroll
		for (int u = 0; u < kSub; ++u) {
#pragma unroll
			for (int i = 0; i < N / 4; ++i) {
				const int r = 8 * (i >> 1) + (lane & 7), c = 4 * (i & 1) + (lane >> 3);
				uint32_t* q = b[u][i >> 1] + 4 * (i & 1);
				asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
										 : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3])
										 : "r"(smem_u32(st + u * 4096 + r * 128 + ((c ^ (r & 7)) << 4))));
			}
			if constexpr (kTiles == 4) {
				dequant(st + kQTok, st + kQTok + 2 * kCodes, wg, warp, lane, a[u]);
				dequant(st + kQTok + kCodes, st + kQTok + 2 * kCodes + 1024, wg, warp, lane, a[u] + 32);
			} else {
				dequant1(st + kTok + u * kCodes / 2, st + kTok + kCodes + u * 512, 4 * wg + warp, lane, a[u]);
			}
		}
#pragma unroll
		for (int u = 0; u < kSub; ++u)
#pragma unroll
			for (int t = 0; t < kTiles; ++t)
#pragma unroll
				for (int j = 0; j < 4; ++j)
#pragma unroll
					for (int nb = 0; nb < N / 8; ++nb)
						mma16816(acc[t] + 4 * nb, a[u] + 16 * t + 4 * j, b[u][nb][2 * j], b[u][nb][2 * j + 1]);
		__syncwarp();
		if (lane == 0 && sl < kK / 64 / kSub - 3) mbar_arrive(empty + 8 * (sl % kStages));
	}
}

SGL_DEVICE int b_pos(int c) {
	return 16 * ((c >> 2) & 3) + 8 * ((c >> 1) & 1) + 2 * ((c >> 4) & 3) + (c & 1);
}

inline constexpr int kPark = 36 * 1024;

template <int N, int kTiles, bool kSw, bool kReg>
SGL_DEVICE void stage_g1(const float (*acc)[kWide / 2], float sg, float su, uint8_t* so, int wg, int warp, int lane) {
	constexpr int J = N / 8, C = (J + 7) / 8;
	static_assert((kSw ? 256 : kTiles == 4 ? 528 : 272) * N <= kPark && kPark + 8 * 256 * 16 <= 3 * kStage, "park");
	float4* park = reinterpret_cast<float4*>(so + kPark) + 128 * wg + 32 * warp + lane;
	const auto park_round = [&](int r) {
#pragma unroll
		for (int rr = 0; rr < kTiles * C; ++rr)
			if (rr == r)
#pragma unroll
				for (int jj = 0; jj < 8 && 8 * (rr % C) + jj < J; ++jj) {
					const float* a = acc[rr / C] + 4 * (8 * (rr % C) + jj);
					park[256 * jj] = make_float4(a[0], a[1], a[2], a[3]);
				}
	};
	const bool odd = lane & 4;
#pragma unroll(kReg ? kTiles : 1)
	for (int b = 0; b < kTiles; ++b) {
		const int pos = b_pos(16 * warp + 8 * (b & 1) + ((lane >> 2) & 6));
		const auto at = [&](int t) {
			if constexpr (kSw)
				return so + wg * (N * 128) + t * 128 + ((((pos >> 3) ^ (t & 7)) << 4) | ((pos & 7) << 1));
			else
				return so + 2 * (t * (kTiles == 4 ? 264 : 136) + (kTiles == 4 ? 128 * (b >> 1) : 0) + 64 * wg + pos);
		};
#pragma unroll(kReg ? C : 1)
		for (int c = 0; c < C; ++c) {
			if constexpr (!kReg) park_round(b * C + c);
#pragma unroll(kReg ? 8 : 1)
			for (int jj = 0; jj < min(8, J - 8 * c); ++jj) {
				float4 a4;
				if constexpr (kReg) {
					const float* ar = acc[b] + 4 * (8 * c + jj);
					a4 = make_float4(ar[0], ar[1], ar[2], ar[3]);
				} else {
					a4 = park[256 * jj];
				}
				const float g2[2] = {a4.x, a4.y}, u2[2] = {a4.z, a4.w};
				float v[2];
#pragma unroll
				for (int e = 0; e < 2; ++e) {
					const float gate = g2[e] * sg, up = u2[e] * su;
					v[e] = __fdividef(gate, 1.0f + __expf(-gate)) * up;
				}
				const float o = __shfl_xor_sync(~0u, odd ? v[0] : v[1], 4);
				*reinterpret_cast<__nv_bfloat162*>(at(8 * (8 * c + jj) + 2 * (lane & 3) + odd)) =
						odd ? __floats2bfloat162_rn(o, v[1]) : __floats2bfloat162_rn(v[0], o);
			}
		}
	}
}

template <int N, int kPitch = 264>
SGL_DEVICE void stage_y(const float* acc, bf16_t* sb, float s, int lane) {
	const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
	for (int j = 0; j < N / 8; j += 2) {
		uint32_t p[4];
#pragma unroll
		for (int k = 0; k < 4; ++k)
			if (j + 1 < N / 8 || k < 2) {
				__nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * j + 2 * k] * s, acc[4 * j + 2 * k + 1] * s);
				p[k] = *reinterpret_cast<uint32_t*>(&v);
			}
		if (j + 1 < N / 8) {
			const uint32_t a = smem_u32(sb + (8 * (j + (mi >> 1)) + mr) * kPitch + 8 * (mi & 1));
			asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(a), "r"(p[0]),
									 "r"(p[1]), "r"(p[2]), "r"(p[3]) : "memory");
		} else {
			const uint32_t a = smem_u32(sb + (8 * j + mr) * kPitch + 8 * (mi & 1));
			asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" ::"r"(a), "r"(p[0]), "r"(p[1])
									 : "memory");
		}
	}
}

template <bool kBig, int N, bool kG1, int kTiles = 2, bool kSw = false>
SGL_DEVICE void cons_item(const Params& p, uint8_t* smem, uint32_t full, uint32_t empty, int e) {
	const int tid = static_cast<int>(threadIdx.x), wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
	float acc[kTiles][kWide / 2] = {};
	const float* gs13 = e >> 8 ? p.sgs13 : p.gs13;
	const float* gs2 = e >> 8 ? p.sgs2 : p.gs2;
	e &= 255;
	const float sg = (kG1 ? gs13[2 * e] : gs2[e]) * 256.0f, su = kG1 ? gs13[2 * e + 1] * 256.0f : 0.0f;
	if constexpr (N <= 16 || kTiles == 1)
		k_loop_sync<N, kTiles>(smem, full, empty, wg, warp, lane, acc);
	else
		k_loop<N, kTiles>(smem, full, empty, wg, warp, lane, acc);
#pragma unroll
	for (int b = 0; b < kTiles; ++b) keep<N / 2>(acc[b]);
	cons_sync();
	uint8_t* so = smem + 5 * kStage;
	bf16_t* sb = reinterpret_cast<bf16_t*>(so) + 128 * wg + 32 * warp;
	if constexpr (kG1) {
		stage_g1<N, kTiles, kSw, kSw && kBig>(acc, sg, su, so, wg, warp, lane);
	} else if constexpr (kTiles == 1) {
		stage_y<N>(acc[0], reinterpret_cast<bf16_t*>(so) + 16 * (4 * wg + warp), sg, lane);
	} else if constexpr (kTiles == 4) {
#pragma unroll
		for (int b = 0; b < 4; ++b) stage_y<N, 520>(acc[b], sb + 256 * (b >> 1) + 16 * (b & 1), sg, lane);
	} else {
		stage_y<N>(acc[0], sb, sg, lane);
		stage_y<N>(acc[1], sb + 16, sg, lane);
	}
	asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

SGL_DEVICE int4 decode_item(const Params& p, int w, int nch, int nh, bool& g1, int& tb, int& half, int* sw = nullptr) {
	const int h = w - (48 * nch - 16 * nh);
	g1 = w < 32 * nch;
	half = h >= 0 ? h & 1 : -1;
	const int c = g1 ? w >> 5 : h >= 0 ? nch - nh + (h >> 5) : (w - 32 * nch) >> 4;
	tb = g1 ? w & 31 : h >= 0 ? (h >> 1) & 15 : (w - 32 * nch) & 15;
	const int4 ch = p.chunks[c];
	if (sw != nullptr) *sw = ch.w;
	return make_int4(c, ch.x, ch.y, ch.z);
}

SGL_DEVICE void wait_staged_row(const int32_t* done) {
	for (long long n = 0;; ++n) {
		int v;
		asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(done) : "memory");
		if (v >= kTickets) break;
		if (n > kCopyWaitBound) __trap();
		__nanosleep(256);
	}
	asm volatile("fence.proxy.async.global;\n" ::: "memory");
}

SGL_DEVICE int item_type(bool g1, int half, int n) {
	if (g1) return n > 128 ? 0 : n > 32 ? 9 - (n + 15) / 16 : n > 16 ? 7 : n > 8 ? 8 : 9;
	if (half >= 0) return n > 16 ? 20 : n > 8 ? 21 : 22;
	return n > 128 ? 10 : n > 16 ? 19 - (n + 15) / 16 : n > 8 ? 18 : 19;
}

template <bool kEpStage>
SGL_DEVICE void produce(const Params& p, const Maps& m, uint8_t* smem, uint32_t full, uint32_t empty, uint32_t rdy,
												int* item, int* wq, int nch, int nh) {
	const int total = 48 * nch + 16 * nh;
	int g = 0, ready = 0;
	for (int seq = 0;; ++seq) {
		int w, tb = 0, half = -1, sw = 0;
		bool g1 = true;
		int4 it = make_int4(0, 0, 0, 0);
		for (;;) {
			w = atomicAdd(p.ctl + 1, 1);
			if (w >= total) break;
			it = decode_item(p, w, nch, nh, g1, tb, half, kEpStage ? &sw : nullptr);
			if (!(it.w <= 32 && half < 0 && (tb & 1))) break;
		}
		if (w >= total) device::PDLTriggerSecondary<true>();
		if (g >= kStages) mbar_wait(empty, ((g / kStages) & 1) ^ 1);
		const int q = 3 * (seq & 1);
		if (w >= total) {
			item[q] = 23;
			wq[q] = -1;
			mbar_arrive(full);
			mbar_arrive(rdy + 8 * (seq & 1));
			return;
		}
		const int sj = kEpStage ? sw - 1 : -1;
		if constexpr (kEpStage) {
			if (sj >= 0 && !(ready >> sj & 1)) {
				wait_staged_row(p.copy + 2 + sj);
				ready |= 1 << sj;
			}
		}
		const int erow = sj >= 0 ? sj : it.y;
		const bool quad = it.w <= 32 && half < 0;
		item[q] = item_type(g1, half, it.w);
		item[q + 1] = sj >= 0 ? sj | 256 : it.y;
		item[q + 2] = w;
		wq[q] = g1 ? (quad ? 4 : 0) : half >= 0 ? 6 : quad ? 8 : 2;
		wq[q + 1] = erow * (g1 ? 2 * kK / 16 : kK / 16) + 16 * tb + 8 * max(half, 0);
		wq[q + 2] = sj >= 0;
		mbar_arrive(rdy + 8 * (seq & 1));
		const int bi = box_index(it.w);
		const CUtensorMap* tok = (g1 ? m.xs : m.inter) + bi;
		if (!g1) {
			while (load_acquire_gpu(p.done + it.x) < 32) __nanosleep(128);
			asm volatile("fence.proxy.async.global;\n" ::: "memory");
		}
		const int sub = half >= 0 ? 2 : 1;
		const uint32_t bytes =
				sub * (box_rows(bi) * 128 + (quad ? 2 * kCodes + 2048 : half >= 0 ? kCodes / 2 + 512 : kCodes + 1024));
		for (int kc = 0; kc < kK / 64; kc += sub, ++g) {
			const int s = g % kStages;
			if (kc > 0 && g >= kStages) mbar_wait(empty + 8 * s, ((g / kStages) & 1) ^ 1);
			const uint32_t fb = full + 8 * s;
			mbar_expect_tx(fb, bytes);
			for (int u = 0; u < sub; ++u) tma_load(smem_u32(smem + s * kStage) + u * 4096, tok, (kc + u) * 64, it.z, fb);
		}
	}
}

template <bool kEpStage>
SGL_DEVICE void produce_w(const MapsOf<kEpStage>& m, uint8_t* smem, uint32_t full, uint32_t empty, uint32_t rdy,
													const int* wq) {
	int g = 0;
	for (int seq = 0;; ++seq) {
		mbar_wait(rdy + 8 * (seq & 1), (seq >> 1) & 1);
		const int mi = wq[3 * (seq & 1)], tile0 = wq[3 * (seq & 1) + 1];
		if (mi < 0) return;
		const CUtensorMap* wmap = m.w + mi;
		if constexpr (kEpStage) {
			if (wq[3 * (seq & 1) + 2]) {
				asm volatile("fence.proxy.async.global;\n" ::: "memory");
				wmap = m.sw + mi;
			}
		}
		const bool quad = mi == 4 || mi == 8;
		const int sub = mi == 6 ? 2 : 1;
		const uint32_t off = quad ? kQTok : kTok, scales = off + (quad ? 2 : 1) * kCodes;
		for (int kc = 0; kc < kK / 64; kc += sub, ++g) {
			const int s = g % kStages;
			if (g >= kStages) mbar_wait(empty + 8 * s, ((g / kStages) & 1) ^ 1);
			const uint32_t fb = full + 8 * s, st = smem_u32(smem + s * kStage);
			for (int u = 0; u < sub; ++u) {
				tma_load(st + off + u * kCodes / 2, wmap, (kc + u) * 64, tile0, fb);
				tma_load(st + scales + u * 512, wmap + 1, (kc + u) * 32, tile0 / 2, fb);
			}
		}
	}
}

SGL_DEVICE void copy_rows(const Params& p, const StageSrc& ss, const int* srow, int* tk) {
	const int tid = static_cast<int>(threadIdx.x);
	constexpr int64_t kField[4] = {kW13Bytes, kS13Bytes, kW2Bytes, kS2Bytes};
	for (;;) {
		if (tid == 0) *tk = atomicAdd(p.copy + 1, 1);
		cons_sync();
		const int t = *tk, j = t / kTickets;
		cons_sync();
		if (j >= kStageRows || srow[j] < 0) break;
		const int v = srow[j], a = v / kLocal, r = v % kLocal;
		int u = t % kTickets, f = 0;
		for (; u >= kField[f] / kTicketBytes; ++f) u -= static_cast<int>(kField[f] / kTicketBytes);
		const uint4* src = reinterpret_cast<const uint4*>(ss.bank[a][f] + r * kField[f] + u * kTicketBytes);
		uint4* dst = reinterpret_cast<uint4*>(ss.stage[f] + j * kField[f] + u * kTicketBytes);
#pragma unroll 1
		for (int i = tid; i < kTicketBytes / 16; i += 256 * 16) {
			uint4 x[16];
#pragma unroll
			for (int k = 0; k < 16; ++k) x[k] = __ldcs(src + i + 256 * k);
#pragma unroll
			for (int k = 0; k < 16; ++k) __stcs(dst + i + 256 * k, x[k]);
		}
		if (t % kTickets == 0 && tid < 3) {
			const float* gs = reinterpret_cast<const float*>(ss.bank[a][tid < 2 ? 4 : 5]);
			float* sg = reinterpret_cast<float*>(ss.stage[tid < 2 ? 4 : 5]);
			if (tid < 2) sg[2 * j + tid] = gs[2 * r + tid];
			else sg[j] = gs[r];
		}
		cons_sync();
		if (tid == 0) {
			__threadfence();
			atomicAdd(p.copy + 2 + j, 1);
		}
	}
}

__global__ __launch_bounds__(256) void copy_kernel(const Params p, const __grid_constant__ StageSrc ss) {
	__shared__ int srow[kStageRows], tk;
	device::PDLWaitPrimary<true>();
	device::PDLTriggerSecondary<true>();
	if (threadIdx.x == 0) {
		const int nm = p.moves[kMaxMoves].x;
		int ns = 0;
		for (int j = 0; j < kStageRows; ++j) srow[j] = -1;
		for (int t = 0; t < nm && ns < kStageRows; ++t)
			if (p.moves[t].y == ss.me) srow[ns++] = p.moves[t].x;
	}
	__syncthreads();
	if (srow[0] >= 0) copy_rows(p, ss, srow, &tk);
}

SGL_DEVICE bool copies_here(const Params& p, int me) {
	const int nm = p.moves[kMaxMoves].x;
	for (int t = 0; t < nm; ++t)
		if (p.moves[t].y == me) return true;
	return false;
}

SGL_DEVICE void store(const Params& p, const Maps& m, uint8_t* smem, uint32_t empty, uint32_t staged, const int* item,
											int* route, int nch, int nh) {
	const int s_tid = static_cast<int>(threadIdx.x) - 320;
	const uint8_t* so = smem + 5 * kStage;
	for (int seq = 0;; ++seq) {
		mbar_wait(staged + 8 * (seq & 1), (seq >> 1) & 1);
		const int w = item[seq & 1];
		if (w < 0) break;
		bool g1;
		int tb, half;
		const int4 it = decode_item(p, w, nch, nh, g1, tb, half);
		const int n = it.w;
		if (g1 && n > 112) {
			const int bn = n > 128 ? kWide : 128, n8 = n & ~7;
			if (s_tid == 0) {
				for (int b = 0; b < 2; ++b)
					for (int bi = 6, r0 = 0; r0 < n8; --bi)
						if (box_rows(bi) <= n8 - r0) {
							asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n" ::"l"(m.inter + bi),
													 "r"(tb * 128 + 64 * b), "r"(it.z + r0), "r"(smem_u32(so) + (b * bn + r0) * 128)
													 : "memory");
							r0 += box_rows(bi);
						}
				asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
			}
			if (n == n8) {
				if (s_tid == 0) {
					asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
					for (int s = 5; s < 8; ++s) mbar_arrive(empty + 8 * s, 8);
					bulk_fence();
					__threadfence();
					atomicAdd(p.done + it.x, 1);
					atomicAdd(p.ctl + 3, 1);
				}
				continue;
			}
			for (int i = s_tid; i < (n - n8) * 16; i += 64) {
				const int r = n8 + (i >> 4), v = i & 15;
				*reinterpret_cast<uint4*>(p.inter + static_cast<int64_t>(it.z + r) * kK + tb * 128 + v * 8) =
						*reinterpret_cast<const uint4*>(so + (v >> 3) * bn * 128 + r * 128 + (((v & 7) ^ (r & 7)) << 4));
			}
			if (s_tid == 0) bulk_fence();
		} else {
			const bool quad2 = !g1 && n <= 32 && half < 0;
			const int lv = quad2 ? 6 : (g1 && n > 32) || half >= 0 ? 4 : 5;
			const int pitch = quad2 ? 520 : g1 && n > 32 ? 136 : 264;
			const int col = g1 ? tb * 128 : tb * 256 + 128 * max(half, 0);
			if (!g1) {
				for (int r = s_tid; r < n; r += 64) route[r] = p.pair_route[it.z + r];
				if (s_tid == 0)
					for (int v = p.alias ? 0 : 32 * nch; v < 32 * nch;)
						if ((v = load_acquire_gpu(p.ctl + 3)) < 32 * nch) __nanosleep(128);
				store_sync();
			}
			for (int r = s_tid; r < n; r += 64) {
				bf16_t* dst = (g1 ? p.inter + static_cast<int64_t>(it.z + r) * kK : p.out + static_cast<int64_t>(route[r]) * kK) + col;
				asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(dst), "r"(smem_u32(so + 2 * r * pitch)),
										 "r"(16 << lv) : "memory");
			}
			asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;\n" ::: "memory");
			if (g1) bulk_fence();
		}
		store_sync();
		if (s_tid == 0) {
			for (int s = 5; s < 8; ++s) mbar_arrive(empty + 8 * s, 8);
			if (g1) {
				__threadfence();
				atomicAdd(p.done + it.x, n <= 32 ? 2 : 1);
				atomicAdd(p.ctl + 3, n <= 32 ? 2 : 1);
			}
		}
	}
	asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}

template <bool kBig, bool kEpStage>
__global__ __launch_bounds__(384, 1) void experts_kernel(const Params p, const __grid_constant__ MapsOf<kEpStage> m,
																												 const __grid_constant__ SrcOf<kEpStage> ss) {
	extern __shared__ __align__(1024) uint8_t smem_raw[];
	__shared__ __align__(8) uint64_t bars[2 * kStages + 4];
	__shared__ int item[6], wq[6], stg[2], route[kWide];
	uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
	const uint32_t full = smem_u32(bars), empty = full + 8 * kStages, staged = empty + 8 * kStages, rdy = staged + 16;
	const int tid = static_cast<int>(threadIdx.x);
	if (tid == 0) {
		for (int s = 0; s < kStages; ++s) {
			mbar_init(full + 8 * s, 1);
			mbar_init(empty + 8 * s, 8);
		}
		for (int i = 0; i < 2; ++i) {
			mbar_init(staged + 8 * i, 8);
			mbar_init(rdy + 8 * i, 1);
		}
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	__syncthreads();
	bool late = false;
	if constexpr (kEpStage) late = copies_here(p, ss.me);
	if (!late) device::PDLWaitPrimary<true>();
	const int nch = p.ctl[0], nh = p.ctl[2];
	if (tid >= 256) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
		if (tid == 256) produce<kEpStage>(p, m, smem, full, empty, rdy, item, wq, nch, nh);
		else if (tid == 288) produce_w<kEpStage>(m, smem, full, empty, rdy, wq);
		else if (tid >= 320) store(p, m, smem, empty, staged, stg, route, nch, nh);
		if constexpr (kEpStage) {
			if (late) __syncwarp();
			device::PDLWaitPrimary<true>();
		}
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
	int seq = 0;
	mbar_wait(full, 0);
	int ty = item[0], e = item[1], w = item[2];
#define MP_ITEM(TY, ...)                                         \
  while (ty == TY) {                                             \
    if (tid == 0) stg[seq & 1] = w;                              \
    cons_item<kBig, __VA_ARGS__>(p, smem, full, empty, e);       \
    __syncwarp();                                                \
    if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));    \
    mbar_wait(full, 0);                                          \
    ++seq;                                                       \
    ty = item[3 * (seq & 1)];                                    \
    e = item[3 * (seq & 1) + 1];                                 \
    w = item[3 * (seq & 1) + 2];                                 \
  }
	MP_ITEM(0, 136, true, 2, true)
	MP_ITEM(1, 128, true, 2, true)
	MP_ITEM(2, 112, true)
	MP_ITEM(3, 96, true)
	MP_ITEM(4, 80, true)
	MP_ITEM(5, 64, true)
	MP_ITEM(6, 48, true)
	MP_ITEM(7, 32, true, 4)
	MP_ITEM(8, 16, true, 4)
	MP_ITEM(9, 8, true, 4)
	MP_ITEM(10, 136, false)
	MP_ITEM(11, 128, false)
	MP_ITEM(12, 112, false)
	MP_ITEM(13, 96, false)
	MP_ITEM(14, 80, false)
	MP_ITEM(15, 64, false)
	MP_ITEM(16, 48, false)
	MP_ITEM(17, 32, false, 4)
	MP_ITEM(18, 16, false, 4)
	MP_ITEM(19, 8, false, 4)
	MP_ITEM(20, 32, false, 1)
	MP_ITEM(21, 16, false, 1)
	MP_ITEM(22, 8, false, 1)
#undef MP_ITEM
	if (ty != 23) __trap();
	if (tid == 0) stg[seq & 1] = -1;
	__syncwarp();
	if ((tid & 31) == 0) mbar_arrive(staged + 8 * (seq & 1));
	if constexpr (kEpStage) {
		__syncwarp();
		device::PDLWaitPrimary<true>();
	}
}

inline constexpr int kChunkRoutes = 64;
inline constexpr int kSwitchRounds = 2;

template <int kPhase, bool kEpStage>
__global__ __launch_bounds__(kPlanThreads) void plan_kernel(const int32_t* ids, int32_t* local_ids, int32_t* work,
		int32_t* pcnt, const int32_t* reps, const int32_t* pol, int n, int start, int nr, int stage, int pen, int hide,
		int chunk, int hit, int gain) {
	static_assert(kPhase == 2 || !kEpStage, "only the multi-CTA plan's phase 2 makes staging moves");
	constexpr int R = kPlanRoutes / kPlanThreads;
	__shared__ __align__(16) int g[2][kCnt];
	__shared__ __align__(16) int sv[64];
	__shared__ int4 row[64];
	__shared__ int2 tbl[32][9];
	__shared__ int rep_of[256], pol_s[256], cnt[64], split[32];
	__shared__ int4 mv[kMaxMoves];
	__shared__ int mvrow[kMaxMoves], ds[kMaxMoves], dmap[256], nmv, nds, rems[256], heldm[256], tops[8][4];
	__shared__ int dmv[kMaxMoves][8], dcnt[kMaxMoves];
	__shared__ int scan[kMaxMoves][R][32];
	const Work wk(n);
	const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, me = start / kLocal, E = kLocal + nr / 8;
	const auto cost = [](int c) { return kChunkRoutes * ((c + 127) >> 7) + c; };
	const auto cost_s = [chunk, hit](int c) { return c + chunk * ((c + 127) >> 7) + (c > 0 ? hit : 0); };
	for (int i = tid; i < 2 * kCnt; i += kPlanThreads) g[0][i] = 0;
	if (tid < 256) {
		rep_of[tid] = -1;
		if constexpr (kEpStage) dmap[tid] = -1;
	}
	device::PDLWaitPrimary<true>();
	if constexpr (kPhase != 0) device::PDLTriggerSecondary<true>();
	const int r0 = kPhase ? blockIdx.x * kPlanRoutes : 0, r1 = kPhase ? min(n, r0 + kPlanRoutes) : n;
	int x[R], rq[R];
#pragma unroll
	for (int k = 0; k < R; ++k) x[k] = r0 + k * kPlanThreads + tid < r1 ? ids[r0 + k * kPlanThreads + tid] : -1;
	const int rep = tid < nr ? reps[tid] : -1;
	if (nr && tid < 256) pol_s[tid] = pol[tid];
	__syncthreads();
	const int slot = rep >= 0 ? pol_s[rep] : -1;
	if (slot >= 0) rep_of[slot] = tid;
	__syncthreads();
#pragma unroll
	for (int k = 0; k < R; ++k) rq[k] = static_cast<unsigned>(x[k]) < 256 ? rep_of[x[k]] : -1;
	if constexpr (kPhase != 2) {
#pragma unroll
		for (int k = 0, v; k < R && r0 + k * kPlanThreads < r1; ++k)
			if (static_cast<unsigned>(v = x[k]) < 256) {
				atomicAdd(&g[0][v], 1);
				if (rq[k] >= 0) atomicAdd(&g[0][256 + 8 * rq[k] + (r0 + k * kPlanThreads + tid) / 8 % 8], 1);
			}
		__syncthreads();
		if constexpr (kPhase == 1) {
			for (int j = tid; j < kCnt; j += kPlanThreads) pcnt[kCnt * blockIdx.x + j] = g[0][j];
			return;
		}
	} else {
		for (int j = tid, v, b; j < kCnt; j += kPlanThreads) {
			for (int c = v = b = 0, k; c < static_cast<int>(gridDim.x); ++c)
				k = pcnt[kCnt * c + j], v += k, b += c < static_cast<int>(blockIdx.x) ? k : 0;
			g[0][j] = v, g[1][j] = b;
		}
		__syncthreads();
	}
	if (tid < 32) {
		for (int i = 0; i < 2; ++i) {
			int4* p = reinterpret_cast<int4*>(&g[i][256 + 8 * lane]);
			int4 u = p[0], w = p[1];
			u.y += u.x, u.z += u.y, u.w += u.z, w.x += u.w, w.y += w.x, w.z += w.y, w.w += w.z;
			p[0] = u, p[1] = w;
			if (i == 0) {
				const int pre[9] = {0, u.x, u.y, u.z, u.w, w.x, w.y, w.z, w.w}, ck = w.w;
#pragma unroll
				for (int t = 0; t < 9; ++t) {
					const int a = pre[t], pen = ((ck - a + 127) >> 7) + ((a + 127) >> 7) > ((ck + 127) >> 7) ? 1 << 26 : 0;
					tbl[lane][t] = make_int2(cost(ck - a) + pen, cost(a) + pen);
				}
			}
		}
		const int4* c = reinterpret_cast<const int4*>(&g[0][8 * lane]);
		const int4 c0 = c[0], c1 = c[1];
		int L = cost(c0.x) + cost(c0.y) + cost(c0.z) + cost(c0.w) + cost(c1.x) + cost(c1.y) + cost(c1.z) + cost(c1.w), s = 0;
		L += __shfl_xor_sync(~0u, L, 1), L += __shfl_xor_sync(~0u, L, 2);
		const int t9 = lane % 9, home = slot >= 0 ? slot / kLocal : 0, total = g[0][263 + 8 * lane];
		__syncwarp();
		int hk = __shfl_sync(~0u, home, 0), ck = __shfl_sync(~0u, total, 0);
		int2 xy = tbl[0][t9];
		for (int k = 0; k < nr; ++k) {
			const int l0 = __shfl_sync(~0u, L, 4 * hk) - cost(ck), lq = __shfl_sync(~0u, L, k % 8 * 4);
			const int key = max(l0 + xy.x, lq + xy.y) << 4 | t9;
			const int k1 = min(k + 1, nr - 1), hk1 = __shfl_sync(~0u, home, k1), ck1 = __shfl_sync(~0u, total, k1);
			const int2 xy1 = tbl[k1][t9];
			const int m = __reduce_min_sync(~0u, key) & 15, t = ck && lq < l0 + cost(ck) ? m : 0;
			const int x = __shfl_sync(~0u, xy.x, t), y = __shfl_sync(~0u, xy.y, t);
			s = lane == k ? t : s;
			L = lane / 4 == hk ? l0 + x : lane / 4 == k % 8 ? L + y : L;
			hk = hk1, ck = ck1, xy = xy1;
		}
		const int moved = s ? g[0][255 + 8 * lane + s] : 0, p = cost(total), q = lane % 8;
		bool at_home = moved == 0;
		const bool movable = lane < nr && total > 0 && home != q && (moved == 0 || moved == total);
		for (int r = 0; r < kSwitchRounds && n <= kPlanRoutes; ++r) {
			int mx0 = 0, mx = 0;
			unsigned ss0 = 0, ss = 0;
			const int from = at_home ? home : q, to = at_home ? q : home;
#pragma unroll
			for (int j = 0; j < 8; ++j) {
				const int v = __shfl_sync(~0u, L, 4 * j), f = v - (j == from ? p : 0) + (j == to ? p : 0);
				mx0 = max(mx0, v), ss0 += static_cast<unsigned>(v * v);
				mx = max(mx, f), ss += static_cast<unsigned>(f * f);
			}
			const unsigned m1 = __reduce_min_sync(~0u, movable ? static_cast<unsigned>(mx) : ~0u);
			const bool tie = movable && static_cast<unsigned>(mx) == m1;
			const unsigned m2 = __reduce_min_sync(~0u, tie ? ss : ~0u);
			if (m1 > static_cast<unsigned>(mx0) || (m1 == static_cast<unsigned>(mx0) && m2 >= ss0)) break;
			const int w = __ffs(__ballot_sync(~0u, tie && ss == m2)) - 1;
			const int pw = __shfl_sync(~0u, p, w), fw = __shfl_sync(~0u, from, w), tw = __shfl_sync(~0u, to, w);
			L = lane / 4 == fw ? L - pw : lane / 4 == tw ? L + pw : L;
			if (lane == w) at_home = !at_home, s = at_home ? 0 : 8;
		}
		split[lane] = s;
		int nm = 0;
		if (kEpStage && stage) {
			int Lq = cost_s(c0.x) + cost_s(c0.y) + cost_s(c0.z) + cost_s(c0.w) + cost_s(c1.x) + cost_s(c1.y) + cost_s(c1.z) +
							 cost_s(c1.w);
			Lq += __shfl_xor_sync(~0u, Lq, 1), Lq += __shfl_xor_sync(~0u, Lq, 2);
			int Lfq = ((c0.x >> 7) + (c0.y >> 7) + (c0.z >> 7) + (c0.w >> 7) + (c1.x >> 7) + (c1.y >> 7) + (c1.z >> 7) + (c1.w >> 7)) *
								(128 + chunk);
			Lfq += __shfl_xor_sync(~0u, Lfq, 1), Lfq += __shfl_xor_sync(~0u, Lfq, 2);
			int Ls[8], Fs[8];
			unsigned hidem = 0;
#pragma unroll
			for (int r = 0; r < 8; ++r) {
				Ls[r] = __shfl_sync(~0u, Lq, 4 * r), Fs[r] = kStageRows;
				hidem |= (__shfl_sync(~0u, Lfq, 4 * r) >= hide ? 1u : 0u) << r;
			}
			for (int v = lane; v < 256; v += 32) rems[v] = g[0][v], heldm[v] = 0;
			unsigned have = 0;
			const long long inv = (64ll << 16) / (128 + chunk);
			__syncwarp();
			for (; nm < kMaxMoves; ++nm) {
				int a = 0, La = Ls[0];
#pragma unroll
				for (int r = 1; r < 8; ++r) a = Ls[r] > La ? r : a, La = max(La, Ls[r]);
				if (!(have >> a & 1)) {
					const int v = a * kLocal + lane, rem = rems[v];
					int key = rem > 8 && rep_of[v] < 0 ? rem * 32 + (31 - lane) : -1;
#pragma unroll
					for (int j = 0; j < 4; ++j) {
						const int k = __reduce_max_sync(~0u, key);
						if (lane == j) tops[a][j] = k >= 0 ? 31 - (k & 31) : -1;
						key = key == k ? -1 : key;
					}
					have |= 1u << a;
					__syncwarp();
				}
				const int ce = tops[a][lane >> 3], b = lane & 7, cv = a * kLocal + max(ce, 0);
				const int nv = ce >= 0 ? rems[cv] : 0;
				int Lb = 0, fb = 0;
#pragma unroll
				for (int r = 0; r < 8; ++r) Lb = r == b ? Ls[r] : Lb, fb = r == b ? Fs[r] : fb;
				const bool held = heldm[cv] >> b & 1;
				int best = INT_MAX, bm = 0;
				if (ce >= 0 && nv > 8 && b != a && fb > 0 && !held && (hidem >> b & 1)) {
					const int m0 = max(8, static_cast<int>(static_cast<long long>(La - Lb - pen - chunk - hit) * inv >> 16) / 8 * 8);
					const int mc = nv - (nv - min(m0, nv)) / 128 * 128;
					const int cand[6] = {m0 - 8, m0, m0 + 8, mc, mc - 128, nv};
#pragma unroll
					for (int i = 0; i < 6; ++i) {
						const int m = cand[i];
						if (m < 8 || m > nv) continue;
						const int keym = max(La - cost_s(nv) + cost_s(nv - m), Lb + cost_s(m) + pen);
						if (keym < best) best = keym, bm = m;
					}
				}
				const int kb = __reduce_min_sync(~0u, best);
				if (kb > La - gain) break;
				const int win = __ffs(__ballot_sync(~0u, best == kb)) - 1, wb = win & 7;
				const int wm = __shfl_sync(~0u, bm, win), wv = __shfl_sync(~0u, cv, win), wn = __shfl_sync(~0u, nv, win);
				int wf = 0;
#pragma unroll
				for (int r = 0; r < 8; ++r) wf = r == wb ? Fs[r] : wf;
				if (lane == 0) {
					mv[nm] = make_int4(wv, wb, wn - wm, wn), mvrow[nm] = kStageRows - wf;
					rems[wv] = wn - wm, heldm[wv] |= 1 << wb;
				}
				if (wm == wn) have &= ~(1u << a);
#pragma unroll
				for (int r = 0; r < 8; ++r) {
					Ls[r] += r == a ? cost_s(wn - wm) - cost_s(wn) : r == wb ? cost_s(wm) + pen : 0;
					Fs[r] -= r == wb;
				}
				__syncwarp();
			}
		}
		if (kEpStage && lane == 0) {
			int d = 0;
			for (int t = 0; t < nm; ++t) {
				const int v = mv[t].x;
				if (dmap[v] < 0) ds[d] = v, dcnt[d] = 0, dmap[v] = d++;
				const int dv = dmap[v];
				dmv[dv][dcnt[dv]++] = t;
			}
			nmv = nm, nds = d;
		}
	} else if (kEpStage && stage) {
		for (int i = tid - 32; i < kMaxMoves * R * 32; i += kPlanThreads - 32) (&scan[0][0][0])[i] = 0;
	}
	__syncthreads();
	const int nm = kEpStage ? nmv : 0;
	int mvof[kStageRows], ns = 0;
#pragma unroll
	for (int j = 0; j < kStageRows; ++j) mvof[j] = -1;
	for (int t = 0; t < nm; ++t)
		if (mv[t].y == me && ns < kStageRows) mvof[ns++] = t;
	const int Eall = E + ns;
	const auto part = [&](const int* c, int e) {
		if (kEpStage && e >= E) {
			const int4 t = mv[mvof[e - E]];
			return max(0, min(c[t.x], t.w) - t.z);
		}
		const int k = e < kLocal ? rep_of[start + e] : 8 * (e - kLocal) + me, p = k >= 0 && split[k] ? c[255 + 8 * k + split[k]] : 0;
		int v = e < kLocal ? c[start + e] - p : p;
		const int d = kEpStage && e < kLocal ? dmap[start + e] : -1;
		for (int j = 0; d >= 0 && j < dcnt[d]; ++j) {
			const int4 t = mv[dmv[d][j]];
			v -= max(0, min(c[start + e], t.w) - t.z);
		}
		return v;
	};
	if (tid < 64) {
		const int v = tid < Eall ? part(g[0], tid) : 0, nf0 = v / 128, p0 = v % 128;
		const int wide = tid < E && nf0 >= 1 && p0 > 0 && p0 <= 8 * nf0 && p0 <= 56 ? (p0 + 7) / 8 : 0;
		sv[tid] = v;
		row[tid] = make_int4(wide, nf0 - wide, wide ? 0 : p0, 0);
	}
	__syncthreads();
	const int re = tid >> 2, rj = tid & 3;
	if (tid < 256) {
		const int v = sv[re];
		int rank = 0, base = 0;
#pragma unroll
		for (int j = rj; j < kLocal + (kEpStage ? 8 : 4); j += 4) {
			const int u = j < Eall ? sv[j] : 0;
			const bool before = (j >= E) == (re >= E) ? u > v || (u == v && j < re) : re >= E;
			rank += j < Eall && before, base += j < re ? u : 0;
		}
		for (int d = 1; d < 4; d <<= 1) rank += __shfl_xor_sync(~0u, rank, d), base += __shfl_xor_sync(~0u, base, d);
		if (!rj) row[re].w = rank, cnt[re] = base;
	}
	__syncthreads();
	if (tid < 256) {
		const int4 o = row[re];
		int wb = 0, cb = 0, pb = 0, nwide = 0, nfull_all = 0, npart = 0, nsmall = 0;
#pragma unroll
		for (int j = rj; j < kLocal + (kEpStage ? 8 : 4); j += 4) {
			const int4 r = j < Eall ? row[j] : make_int4(0, 0, 0, 0);
			wb += r.w < o.w ? r.x : 0, cb += r.w < o.w ? r.y : 0;
			pb += r.z > 0 && (r.z > o.z || (r.z == o.z && r.w < o.w)), nwide += r.x, nfull_all += r.y, npart += r.z > 0, nsmall += r.z > 0 && r.z <= 32;
		}
		for (int d = 1; d < 4; d <<= 1) {
			wb += __shfl_xor_sync(~0u, wb, d), cb += __shfl_xor_sync(~0u, cb, d), pb += __shfl_xor_sync(~0u, pb, d);
			nwide += __shfl_xor_sync(~0u, nwide, d), nfull_all += __shfl_xor_sync(~0u, nfull_all, d);
			npart += __shfl_xor_sync(~0u, npart, d), nsmall += __shfl_xor_sync(~0u, nsmall, d);
		}
		int4* chunks = reinterpret_cast<int4*>(work + wk.chunks());
		int32_t *ctl = work + wk.ctl(), *done = work + wk.done();
		if (!rj && re < Eall) {
			const int e = re, wide = o.x, nfull = o.y, pt = o.z, p0 = sv[e] % 128, base = cnt[e], st = e >= E ? 1 + e - E : 0;
			cnt[e] = base + part(g[1], e);
			if (!blockIdx.x) {
				for (int k = 0; k < wide; ++k) chunks[wb + k] = make_int4(e, base + k * kWide, k + 1 < wide ? kWide : 128 + p0 - 8 * (wide - 1), st), done[wb + k] = 0;
				for (int k = 0; k < nfull; ++k) chunks[nwide + cb + k] = make_int4(e, base + wide * 128 + (wide ? p0 : 0) + k * 128, 128, st), done[nwide + cb + k] = 0;
				if (pt > 0) chunks[nwide + nfull_all + pb] = make_int4(e, base + nfull * 128, pt, st), done[nwide + nfull_all + pb] = 0;
			}
		}
		if (!blockIdx.x && !tid) {
			ctl[0] = nwide + nfull_all + npart;
			ctl[1] = ctl[3] = 0;
			ctl[2] = ctl[0] <= 12 ? nsmall : min(nsmall, 4);
		}
	}
	if (!blockIdx.x && tid < 4 * kMaxMoves + 4) {
		work[wk.moves() + tid] = tid < 4 * nm ? reinterpret_cast<const int*>(mv)[tid]
														 : tid < 4 * kMaxMoves ? -1 : tid == 4 * kMaxMoves ? nm : 0;
		if (tid < 2 + kStageRows) work[wk.copy() + tid] = 0;
	}
	int mst[R], msr[R];
	unsigned grp[R];
	const int warp = tid >> 5;
#pragma unroll
	for (int k = 0; k < R; ++k) mst[k] = msr[k] = -1, grp[k] = 0;
	if (nm) {
#pragma unroll
		for (int k = 0; k < R; ++k) {
			const int d = static_cast<unsigned>(x[k]) < 256 ? dmap[x[k]] : -1;
			for (unsigned act = __ballot_sync(~0u, d >= 0); act;) {
				const int first = __ffs(act) - 1, dd = __shfl_sync(~0u, d, first);
				const unsigned same = __ballot_sync(~0u, d == dd);
				if (d == dd) grp[k] = same;
				if (lane == first) scan[dd][k][warp] = __popc(same);
				act &= ~same;
			}
		}
		__syncthreads();
		if (warp < nds) {
			int carry = g[1][ds[warp]];
#pragma unroll
			for (int k = 0; k < R; ++k) {
				const int u = scan[warp][k][lane];
				int incl = u;
#pragma unroll
				for (int s = 1; s < 32; s <<= 1) {
					const int y = __shfl_up_sync(~0u, incl, s);
					incl += lane >= s ? y : 0;
				}
				scan[warp][k][lane] = carry + incl - u;
				carry += __shfl_sync(~0u, incl, 31);
			}
		}
		__syncthreads();
#pragma unroll
		for (int k = 0; k < R; ++k) {
			const int d = static_cast<unsigned>(x[k]) < 256 ? dmap[x[k]] : -1;
			if (d < 0) continue;
			const int idx = scan[d][k][warp] + __popc(grp[k] & ((1u << lane) - 1));
			for (int j = 0; j < dcnt[d]; ++j) {
				const int t = dmv[d][j];
				if (idx >= mv[t].z && idx < mv[t].w) mst[k] = mv[t].y, msr[k] = mvrow[t];
			}
		}
	}
	__syncthreads();
#pragma unroll
	for (int k = 0; k < R && r0 + k * kPlanThreads < r1; ++k) {
		const int i = r0 + k * kPlanThreads + tid, q = rq[k];
		const bool moved = q >= 0 && i / 8 % 8 < split[q];
		const int l = moved ? (q % 8 == me ? kLocal + q / 8 : -1)
									: mst[k] >= 0 ? (mst[k] == me ? E + msr[k] : -1)
									: static_cast<unsigned>(x[k] - start) < kLocal ? x[k] - start : -1;
		const unsigned peers = __match_any_sync(~0u, l);
		const int leader = __ffs(peers) - 1, b = __shfl_sync(~0u, l >= 0 && leader == lane ? atomicAdd(&cnt[l], __popc(peers)) : 0, leader);
		if (i < r1) {
			const int s = l >= 0 ? b + __popc(peers & ((1u << lane) - 1)) : -1;
			local_ids[i] = l, work[i] = s;
			if (s >= 0) work[n + s] = i;
			if constexpr (kEpStage)
				work[wk.runs() + i] = moved ? q % 8 : mst[k] >= 0 ? mst[k] : static_cast<unsigned>(x[k]) < 256 ? x[k] / kLocal : -1;
		}
	}
	if constexpr (kPhase == 0) device::PDLTriggerSecondary<true>();
}

template <bool kEpStage>
__global__ __launch_bounds__(128) void scatter_kernel(const bf16_t* x, const int32_t* slot, bf16_t* xs, const int32_t* ids,
																											const __grid_constant__ SrcOf<kEpStage> ss) {
	__shared__ __align__(16) uint32_t grp[kK / 64 * 40];
	device::PDLWaitPrimary<true>();
	device::PDLTriggerSecondary<true>();
	const int t = blockIdx.x, c = threadIdx.x;
	const int4 s0 = reinterpret_cast<const int4*>(slot + 8 * t)[0], s1 = reinterpret_cast<const int4*>(slot + 8 * t)[1];
	if ((s0.x & s0.y & s0.z & s0.w & s1.x & s1.y & s1.z & s1.w) < 0) return;
	const bf16_t* row = x + static_cast<int64_t>(t) * kK;
	if constexpr (kEpStage) {
		if (slot[Work(8 * static_cast<int>(gridDim.x)).moves() + 4 * kMaxMoves] > 0) {
			bool pushed = false;
#pragma unroll
			for (int k = 0; k < 8; ++k) pushed |= ids[8 * t + k] / kLocal == ss.me;
			if (!pushed)
				row = reinterpret_cast<const bf16_t*>(ss.rows[t / ss.own_rows]) + static_cast<int64_t>(t % ss.own_rows) * kK;
		}
	}
	const uint4* src = reinterpret_cast<const uint4*>(row);
	uint4 v[kK / 1024];
#pragma unroll
	for (int i = 0; i < kK / 1024; ++i) v[i] = src[c + 128 * i];
#pragma unroll
	for (int i = 0; i < kK / 1024; ++i) {
		const int u = c + 128 * i;
		*reinterpret_cast<uint4*>(grp + (u >> 3) * 40 + 4 * (u & 7)) = v[i];
	}
	__syncthreads();
#pragma unroll
	for (int i = 0; i < kK / 1024; ++i) {
		const uint32_t* g = grp + ((c + 128 * i) >> 3) * 40 + (c & 7);
		v[i] = make_uint4(g[0], g[8], g[16], g[24]);
	}
	const int s[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
	for (int k = 0; k < 8; ++k)
		if (s[k] >= 0) {
			uint4* dst = reinterpret_cast<uint4*>(xs + static_cast<int64_t>(s[k]) * kK);
#pragma unroll
			for (int i = 0; i < kK / 1024; ++i) dst[c + 128 * i] = v[i];
		}
}

inline constexpr int kFinRing = 8;

struct FinParams {
	const bf16_t *x, *w;
	const float* scores;
	const int32_t* ids;
	bf16_t* out;
	float eps;
	int tokens;
};

struct FinSmem {
	uint4 row[kFinRing][kK / 8];
	float score[kFinRing], red[2][8];
	int tok[kFinRing];
	bool last[kFinRing];
	uint64_t full[kFinRing], empty[kFinRing];
};

__device__ int fin_claims[2];

SGL_DEVICE void bf16x16_f32(const uint4 (&v)[2], float (&f)[16]) {
	const auto* h = reinterpret_cast<const __nv_bfloat162*>(v);
#pragma unroll
	for (int i = 0; i < 8; ++i) {
		const float2 p = __bfloat1622float2(h[i]);
		f[2 * i] = p.x, f[2 * i + 1] = p.y;
	}
}

SGL_DEVICE void fin_produce(const FinParams& p, FinSmem& sm) {
	const int lane = threadIdx.x % 32, groups = (p.tokens + 7) / 8;
	uint32_t u = 0;
	for (int g = __shfl_sync(~0u, lane ? 0 : atomicAdd(fin_claims, 1), 0); g < groups;) {
		const int next = lane ? 0 : atomicAdd(fin_claims, 1);
		for (int t = 8 * g; t < 8 * g + 8; t += 4) {
			uint32_t live = __ballot_sync(~0u, t + lane / 8 < p.tokens && p.ids[8 * t + lane] >= 0);
			for (; lane == 0 && live; live &= live - 1, ++u) {
				const int b = __ffs(live) - 1, i = 8 * t + b;
				const uint32_t s = u % kFinRing;
				mbar_wait(smem_u32(&sm.empty[s]), (u / kFinRing & 1) ^ 1);
				sm.score[s] = p.scores[i], sm.tok[s] = t + b / 8;
				sm.last[s] = ((live >> b) & (0xffu >> (b % 8))) == 1;
				mbar_expect_tx(smem_u32(&sm.full[s]), 2 * kK);
				asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
										 ::"r"(smem_u32(sm.row[s])), "l"(p.x + static_cast<int64_t>(i) * kK), "r"(2 * kK),
										 "r"(smem_u32(&sm.full[s])) : "memory");
			}
		}
		g = __shfl_sync(~0u, next, 0);
	}
	if (lane == 0) {
		const uint32_t s = u % kFinRing;
		mbar_wait(smem_u32(&sm.empty[s]), (u / kFinRing & 1) ^ 1);
		sm.tok[s] = -1;
		mbar_arrive(smem_u32(&sm.full[s]));
		__threadfence();
		if (atomicAdd(fin_claims + 1, 1) == static_cast<int>(gridDim.x) - 1) fin_claims[0] = fin_claims[1] = 0;
	}
}

SGL_DEVICE void fin_consume(const FinParams& p, FinSmem& sm) {
	const int tid = threadIdx.x, lane = tid % 32;
	const uint4* w = reinterpret_cast<const uint4*>(p.w);
	const uint4 wv[2] = {w[tid], w[256 + tid]};
	float wf[16], acc[16] = {};
	bf16x16_f32(wv, wf);
	for (uint32_t u = 0;; ++u) {
		const uint32_t s = u % kFinRing;
		mbar_wait(smem_u32(&sm.full[s]), u / kFinRing & 1);
		const int tok = sm.tok[s];
		if (tok < 0) return;
		const uint4 xv[2] = {sm.row[s][tid], sm.row[s][256 + tid]};
		const float score = sm.score[s];
		const bool last = sm.last[s];
		__syncwarp();
		if (lane == 0) mbar_arrive(smem_u32(&sm.empty[s]));
		float y[16], q[8], r;
		bf16x16_f32(xv, y);
#pragma unroll
		for (int i = 0; i < 16; ++i) y[i] = __fmul_rn(y[i], wf[i]);
#pragma unroll
		for (int i = 0; i < 8; ++i) q[i] = __fmaf_rn(y[2 * i], y[2 * i], __fmul_rn(y[2 * i + 1], y[2 * i + 1]));
		float c = q[0] + q[1] + (q[2] + q[3]) + (q[4] + q[5] + (q[6] + q[7]));
#pragma unroll
		for (int o = 16; o > 0; o /= 2) c += __shfl_xor_sync(~0u, c, o);
		sm.red[u & 1][tid / 32] = c;
		cons_sync();
		c = sm.red[u & 1][lane % 8];
#pragma unroll
		for (int o = 4; o > 0; o /= 2) c += __shfl_xor_sync(~0u, c, o);
		asm("{\n.reg .f32 v;\ndiv.full.f32 v, %1, 0f45800000;\nadd.f32 v, v, %2;\nrsqrt.approx.ftz.f32 %0, v;\n}\n"
				: "=f"(r) : "f"(c), "f"(p.eps));
#pragma unroll
		for (int i = 0; i < 16; ++i) acc[i] = __fmaf_rn(__fmul_rn(y[i], r), score, acc[i]);
		if (last) {
			uint4 o[2];
			auto* h = reinterpret_cast<__nv_bfloat162*>(o);
#pragma unroll
			for (int i = 0; i < 8; ++i) {
				h[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
				acc[2 * i] = acc[2 * i + 1] = 0.f;
			}
			uint4* dst = reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(tok) * kK);
			dst[tid] = o[0], dst[256 + tid] = o[1];
		}
	}
}

__global__ __launch_bounds__(288, 3) void finalize_kernel(const __grid_constant__ FinParams p) {
	extern __shared__ __align__(128) uint8_t fin_raw[];
	FinSmem& sm = *reinterpret_cast<FinSmem*>(fin_raw);
	if (threadIdx.x == 0) {
		for (int s = 0; s < kFinRing; ++s) {
			mbar_init(smem_u32(&sm.full[s]), 1);
			mbar_init(smem_u32(&sm.empty[s]), 8);
		}
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	__syncthreads();
	device::PDLWaitPrimary<true>();
	if (threadIdx.x < 256)
		fin_consume(p, sm);
	else
		fin_produce(p, sm);
}

}

using namespace host;
using namespace host::nvfp4_tile;
namespace mp = device::muse_moe_persist;

struct MuseMoePersist {
	static void plan(TensorView topk_ids, TensorView local_ids, TensorView work, TensorView part, TensorView reps,
									 TensorView pol, int64_t local_start, int64_t stage, int64_t pen, int64_t hide, int64_t chunk,
									 int64_t hit, int64_t gain) {
		auto N = SymbolicSize{"numel"};
		auto device = SymbolicDevice{};
		device.set_options<kDLCUDA>();
		TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(topk_ids).verify(local_ids);
		TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(work);
		const int64_t n = N.unwrap();
		const mp::Work wk(static_cast<int>(n));
		const int nr = static_cast<int>(reps.numel());
		RuntimeCheck(n > 0 && n % 8 == 0 && n < (int64_t{1} << 24) && work.size(0) >= wk.total() && nr % 8 == 0 && nr <= 32 &&
										 (nr == 0 || pol.numel() == 256) &&
										 (n <= mp::kPlanRoutes || part.size(0) >= mp::kCnt * wk.ctas), "plan sizes");
		const auto dev = device.unwrap();
		const auto ids = ptr<const int32_t>(topk_ids), rp = ptr<const int32_t>(reps), pl = ptr<const int32_t>(pol);
		const auto lids = ptr<int32_t>(local_ids), w = ptr<int32_t>(work), pt = ptr<int32_t>(part);
		const int ni = static_cast<int>(n), ls = static_cast<int>(local_start);
		const int st = static_cast<int>(stage), pn = static_cast<int>(pen), hd = static_cast<int>(hide);
		const int ck = static_cast<int>(chunk), hi = static_cast<int>(hit), gn = static_cast<int>(gain);
		RuntimeCheck(st == 0 || nr == 0, "EP staging runs without replicas (the token-sharded prefill)");
		if (n <= mp::kPlanRoutes) {
			LaunchKernel(dim3(1), dim3(mp::kPlanThreads), dev)
					.enable_pdl()(mp::plan_kernel<0, false>, ids, lids, w, pt, rp, pl, ni, ls, nr, 0, 0, 0, 0, 0, 1);
			return;
		}
		for (const auto kernel : {mp::plan_kernel<1, false>, st ? mp::plan_kernel<2, true> : mp::plan_kernel<2, false>})
			LaunchKernel(dim3(static_cast<uint32_t>(wk.ctas)), dim3(mp::kPlanThreads), dev)
					.enable_pdl()(kernel, ids, lids, w, pt, rp, pl, ni, ls, nr, st, pn, hd, ck, hi, gn);
	}

	static CUtensorMap make_map(void* base, CUtensorMapDataType type, int64_t cols, int64_t rows, uint32_t box_rows) {
		static const auto encode = [] {
			void* sym = nullptr;
			cudaDriverEntryPointQueryResult status;
			RuntimeDeviceCheck(
					cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
			RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
			return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
		}();
		const uint32_t elem = type == CU_TENSOR_MAP_DATA_TYPE_UINT64 ? 8 : type == CU_TENSOR_MAP_DATA_TYPE_UINT32 ? 4 : 2;
		CUtensorMap map{};
		const cuuint64_t dim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
		const cuuint64_t stride[1] = {static_cast<cuuint64_t>(cols) * elem};
		const cuuint32_t box[2] = {elem == 4 ? 32u : 64u, box_rows};
		const cuuint32_t estride[2] = {1, 1};
		const CUresult res = encode(&map, type, 2, base, dim, stride, box, estride, CU_TENSOR_MAP_INTERLEAVE_NONE,
																elem == 2 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
																CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
		RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
		return map;
	}

	struct Staging {
		mp::StageSrc ss;
		const int32_t* ids;
		void *w13, *s13, *w2, *s2;
		const float *gs13, *gs2;
	};

	static void experts(TensorView x, TensorView xs, TensorView inter, TensorView out, TensorView w13, TensorView s13,
											TensorView gs13, TensorView w2, TensorView s2, TensorView gs2, TensorView work, int64_t scatter) {
		run(x, xs, inter, out, w13, s13, gs13, w2, s2, gs2, work, scatter, Staging{});
	}

	static void experts_staged(TensorView x, TensorView xs, TensorView inter, TensorView out, TensorView w13, TensorView s13,
														 TensorView gs13, TensorView w2, TensorView s2, TensorView gs2, TensorView work, int64_t scatter,
														 TensorView ids, TensorView sw13, TensorView ss13, TensorView sgs13, TensorView sw2, TensorView ss2,
														 TensorView sgs2, TensorView stage_src) {
		const int64_t tokens = x.size(0);
		Staging st{};
		RuntimeCheck(stage_src.numel() == static_cast<int64_t>(sizeof(mp::StageSrc)), "StageSrc bytes");
		std::memcpy(&st.ss, stage_src.data_ptr(), sizeof(mp::StageSrc));
		st.ss.own_rows = static_cast<int>(tokens / 8);
		RuntimeCheck(st.ss.on && tokens % 8 == 0 && ids.numel() == 8 * tokens && sgs2.numel() == mp::kStageRows &&
										 sgs13.numel() == 2 * mp::kStageRows && bank_ok(mp::kStageRows, sw13, ss13, sw2, ss2),
								 "EP staging buffers");
		st.ids = ptr<const int32_t>(ids);
		st.w13 = sw13.data_ptr(), st.s13 = ss13.data_ptr(), st.w2 = sw2.data_ptr(), st.s2 = ss2.data_ptr();
		st.gs13 = ptr<const float>(sgs13), st.gs2 = ptr<const float>(sgs2);
		run(x, xs, inter, out, w13, s13, gs13, w2, s2, gs2, work, scatter, st);
	}

	static void run(TensorView x, TensorView xs, TensorView inter, TensorView out, TensorView w13, TensorView s13,
									TensorView gs13, TensorView w2, TensorView s2, TensorView gs2, TensorView work, int64_t scatter,
									const Staging& st) {
		const int64_t tokens = x.size(0), routes = 8 * tokens, experts = gs2.size(0);
		const mp::Work wk(static_cast<int>(routes));
		RuntimeCheck(scatter || !st.ss.on, "EP staging needs the scatter (rows of moved routes)");
		RuntimeCheck(x.is_contiguous() && xs.is_contiguous() && inter.is_contiguous() && out.is_contiguous(), "contiguous");
		RuntimeCheck(x.size(1) == mp::kK && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x [T, 4096], aligned");
		RuntimeCheck(xs.size(0) == routes && inter.size(0) == routes && out.size(0) == routes && xs.size(1) == mp::kK &&
										 inter.size(1) == mp::kK && out.size(1) == mp::kK && work.size(0) >= wk.total(),
								 "buffer sizes");
		RuntimeCheck(experts >= mp::kLocal && experts <= mp::kLocal + 4 && gs13.numel() == 2 * experts && gs13.is_contiguous() &&
										 gs2.is_contiguous() && bank_ok(experts, w13, s13, w2, s2), "weights: tile bank");
		const DLDevice dev = x.device();
		const auto w = ptr<int32_t>(work);
		RuntimeCheck(reinterpret_cast<uintptr_t>(w) % 16 == 0 && reinterpret_cast<uintptr_t>(xs.data_ptr()) % 16 == 0,
								 "work / xs 16-byte aligned");
		if (scatter) {
			const auto xp = ptr<const bf16_t>(x);
			const auto xsp = ptr<bf16_t>(xs);
			if (st.ss.on)
				LaunchKernel(dim3(static_cast<uint32_t>(tokens)), dim3(128), dev)
						.enable_pdl()(mp::scatter_kernel<true>, xp, w, xsp, st.ids, st.ss);
			else
				LaunchKernel(dim3(static_cast<uint32_t>(tokens)), dim3(128), dev)
						.enable_pdl()(mp::scatter_kernel<false>, xp, w, xsp, st.ids, mp::NoStage{});
		}
		mp::StageMaps m{};
		const auto bf16 = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
		for (int i = 0; i < 7; ++i) {
			m.xs[i] = make_map(xs.data_ptr(), bf16, mp::kK, routes, mp::box_rows(i));
			m.inter[i] = make_map(inter.data_ptr(), bf16, mp::kK, routes, mp::box_rows(i));
		}
		bank_maps(m.w, w13.data_ptr(), s13.data_ptr(), w2.data_ptr(), s2.data_ptr(), experts);
		if (st.ss.on) bank_maps(m.sw, st.w13, st.s13, st.w2, st.s2, mp::kStageRows);
		const mp::Params p{ptr<const float>(gs13), ptr<const float>(gs2), ptr<bf16_t>(inter), ptr<bf16_t>(out), w + routes,
											 reinterpret_cast<const int4*>(w + wk.chunks()), w + wk.ctl(), w + wk.done(),
											 reinterpret_cast<const int4*>(w + wk.moves()), w + wk.copy(), st.gs13, st.gs2,
											 xs.data_ptr() == out.data_ptr()};
		if (st.ss.on) {
			LaunchKernel(dim3(static_cast<uint32_t>(mp::kCopyCtas)), dim3(256), dev).enable_pdl()(mp::copy_kernel, p, st.ss);
			launch<true>(p, m, st.ss, tokens >= 1280, dev);
		} else {
			launch<false>(p, m, mp::NoStage{}, tokens >= 1280, dev);
		}
	}

	template <bool kEpStage>
	static void launch(const mp::Params& p, const mp::MapsOf<kEpStage>& m,
										 const mp::SrcOf<kEpStage>& ss, bool big, DLDevice dev) {
		constexpr auto small_t = mp::experts_kernel<false, kEpStage>, big_t = mp::experts_kernel<true, kEpStage>;
		static const int sms = sm_count(dev.device_id, mp::kSmem, small_t, big_t);
		LaunchKernel(dim3(static_cast<uint32_t>(sms)), dim3(384), dev, mp::kSmem).enable_pdl()(big ? big_t : small_t, p, m, ss);
	}

	static void bank_maps(CUtensorMap* w, void* w13, void* s13, void* w2, void* s2, int64_t experts) {
		const auto pair = [&](int i, void* codes, void* scales, int64_t rows, uint32_t box) {
			w[i] = make_map(codes, CU_TENSOR_MAP_DATA_TYPE_UINT64, mp::kK, rows, box);
			w[i + 1] = make_map(scales, CU_TENSOR_MAP_DATA_TYPE_UINT32, mp::kK / 2, rows / 2, box / 2);
		};
		const int64_t rows13 = experts * 2 * mp::kK / 16, rows2 = experts * mp::kK / 16;
		pair(0, w13, s13, rows13, 16);
		pair(2, w2, s2, rows2, 16);
		pair(4, w13, s13, rows13, 32);
		pair(6, w2, s2, rows2, 8);
		pair(8, w2, s2, rows2, 32);
	}

	static void finalize(TensorView x, TensorView w, TensorView scores, TensorView ids, TensorView out, double eps) {
		const int64_t tokens = ids.size(0);
		RuntimeCheck(x.is_contiguous() && scores.is_contiguous() && ids.is_contiguous() && out.is_contiguous() &&
										 x.numel() == 8 * tokens * mp::kK && w.numel() == mp::kK && scores.numel() == 8 * tokens &&
										 ids.numel() == 8 * tokens && out.numel() == tokens * mp::kK, "finalize sizes");
		if (tokens == 0) return;
		constexpr int smem = sizeof(mp::FinSmem);
		static const int ctas = 3 * sm_count(x.device().device_id, smem, mp::finalize_kernel);
		const mp::FinParams p{ptr<const bf16_t>(x), ptr<const bf16_t>(w), ptr<const float>(scores), ptr<const int32_t>(ids),
													ptr<bf16_t>(out), static_cast<float>(eps), static_cast<int>(tokens)};
		LaunchKernel(dim3(static_cast<uint32_t>(std::min<int64_t>(ctas, (tokens + 7) / 8))), dim3(288), x.device(), smem)
				.enable_pdl()(mp::finalize_kernel, p);
	}
};

}
