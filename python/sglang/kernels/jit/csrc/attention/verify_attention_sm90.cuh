#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/warp.cuh>
#include "../gemm/nvfp4_moe_sm90/layout.cuh"
namespace sglang {
namespace device::verify_attn {
using namespace nvfp4_moe_sm90;
constexpr int kTileKeys = 64;
constexpr int kStages = 10;
constexpr int kTableSlots = 16;
constexpr int kPrefetch = 8;
constexpr int kMaxRows = 512;
constexpr int kSegmentCost = 2;
constexpr int kConsumers = 4;
constexpr int kRowBytes = 128;
constexpr int kStageBytes = kTileKeys * kRowBytes * 2;
constexpr int kVtBytes = kTileKeys * 128;
constexpr int kQBytes = 64 * 64;
constexpr int kOffVt = kStages * kStageBytes;
constexpr int kOffQ = kOffVt + kConsumers * kVtBytes;
constexpr int kOffBar = kOffQ + kConsumers * kQBytes;
constexpr int kOffTable = kOffBar + 256;
constexpr int kOffPrefix = kOffTable + kTableSlots * kTileKeys * 4;
constexpr int kOffMerge = kOffPrefix + 2 * (kMaxRows + 1) * 4;
constexpr int kSmemBytes = kOffMerge + 2 * 2048 + 1024;
constexpr int kThreads = 128 * (1 + kConsumers);
constexpr int kConsumerRegs = 112;
constexpr float kShift = 8.f;
constexpr float kHeadroom = 8.5f;
struct Params {
	const uint8_t* q;
	const uint8_t* k_cache;
	const uint8_t* v_cache;
	const int* page_table;
	const int* seq_lens;
	const float* k_scale;
	float* part_o;
	float* part_ml;
	int rows, table_stride, page_size, window, q_len, new_keys;
	float scale_log2;
	const int* tree;
};
__device__ __forceinline__ uint32_t swz(int r, int c) {
	return r * kRowBytes + ((c ^ (r & 7)) << 4);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mbar_arrive_cp(uint32_t a) {
	asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
	asm volatile( "{\n .reg .pred P1;\n WAIT:\n" " mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n" " @P1 bra DONE;\n bra WAIT;\n DONE:\n}" ::"r"(a), "r"(parity), "r"(0x989680) : "memory");
}
__device__ __forceinline__ void fence_async_smem() {
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
	asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void sts32(uint32_t a, uint32_t v) {
	asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ int lds32(uint32_t a) {
	int v;
	asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
	return v;
}
__device__ __forceinline__ int ld_before_wait(const int* p) {
	int v;
	asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
	return v;
}
__device__ __forceinline__ float row_sum(float x) {
	x += __shfl_xor_sync(0xffffffffu, x, 1);
	x += __shfl_xor_sync(0xffffffffu, x, 2);
	return x;
}
template <int N> __device__ __forceinline__ void fence_regs(float* r) {
#pragma unroll
	for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
#define VA_F8(i) "+f"(d[i])
#define VA_F8x8(i) VA_F8(i), VA_F8(i + 1), VA_F8(i + 2), VA_F8(i + 3), VA_F8(i + 4), VA_F8(i + 5), VA_F8(i + 6), VA_F8(i + 7)
__device__ __forceinline__ void wgmma_qk(float* d, uint64_t da, uint64_t db, int accumulate) {
	asm volatile( "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n" "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, " "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, " "1;\n}\n" : VA_F8x8(0), VA_F8x8(8), VA_F8x8(16), VA_F8x8(24) : "l"(da), "l"(db), "r"(accumulate));
}
__device__ __forceinline__ void wgmma_pv(float* d, const uint32_t* a, uint64_t desc) {
	asm volatile( "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, " "%4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, " "%27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
			: VA_F8x8(0), VA_F8x8(8), VA_F8x8(16), VA_F8x8(24), VA_F8(32), VA_F8(33), VA_F8(34), VA_F8(35) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
#undef VA_F8x8
#undef VA_F8
struct Ranges {
	const int* pre;
	const int* seq_lens;
	int window, q_len;
	__device__ __forceinline__ int first_key(int r) const {
		return window ? max(0, seq_lens[r] - q_len - window + 1) : 0;
	}
};
struct SegIt {
	int r, pos, end;
};
__device__ __forceinline__ bool seg_next(SegIt& it, const Ranges& rg, int& r, int& k0, int& k1) {
	for (;;) {
		if (it.pos >= it.end) return false;
		r = it.r;
		const int t0 = rg.pre[r] + kSegmentCost;
		const int f0 = max(it.pos, t0), f1 = min(it.end, rg.pre[r + 1]);
		it.pos = f1;
		it.r = r + 1;
		if (f0 < f1) {
			const int l0 = rg.first_key(r);
			k0 = l0 + (f0 - t0) * kTileKeys;
			k1 = min(rg.seq_lens[r], l0 + (f1 - t0) * kTileKeys);
			return true;
		}
	}
}
struct TileIt {
	SegIt seg;
	int r, kb, k1;
	bool valid;
};
__device__ __forceinline__ void tile_first(TileIt& t, const Ranges& rg) {
	int r, k0, k1;
	t.valid = seg_next(t.seg, rg, r, k0, k1);
	if (t.valid) {
		t.r = r;
		t.kb = k0;
		t.k1 = k1;
	}
}
__device__ __forceinline__ void tile_adv(TileIt& t, const Ranges& rg) {
	if (!t.valid) return;
	if (t.kb + kTileKeys < t.k1) {
		t.kb += kTileKeys;
		return;
	}
	tile_first(t, rg);
}
__global__ void __launch_bounds__(kThreads, 1) verify_attention_kernel(Params p) {
	extern __shared__ uint8_t smem_raw[];
	const uint32_t sbase = (device::ptx::to_shared(smem_raw) + 1023) & ~1023u;
	uint8_t* smem = smem_raw + (sbase - device::ptx::to_shared(smem_raw));
	const uint32_t bar = sbase + kOffBar;
	auto landed_bar = [&](int s) { return bar + s * 8; };
	auto empty_bar = [&](int s) { return bar + (kStages + s) * 8; };
	int* pre = reinterpret_cast<int*>(smem + kOffPrefix);
	int* lens = pre + kMaxRows + 1;
	const uint32_t stable = sbase + kOffTable;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int R = p.rows, L = p.q_len;
	if (warp == 0) {
		int carry = 0;
		for (int r0 = 0; r0 < R; r0 += 32) {
			const int r = r0 + lane;
			int len = 0;
			if (r < R) {
				const int nk = ld_before_wait(p.seq_lens + r);
				const int l0 = p.window ? max(0, nk - L - p.window + 1) : 0;
				lens[r] = nk;
				len = (nk - l0 + kTileKeys - 1) / kTileKeys + kSegmentCost;
			}
			const int x = device::warp::inclusive_sum(len, lane);
			if (r < R) pre[r + 1] = carry + x;
			carry += __shfl_sync(0xffffffffu, x, 31);
		}
		if (lane == 0) pre[0] = 0;
	}
	if (tid == 32) {
		for (int s = 0; s < kStages; ++s) {
			mbar_init(landed_bar(s), 128);
			mbar_init(empty_bar(s), 8);
		}
		fence_barrier_init();
	}
	__syncthreads();
	const Ranges rg{pre, lens, p.window, L};
	const int total = pre[R];
	const int G = gridDim.x, c = blockIdx.x;
	const int Q = (total + G - 1) / G;
	SegIt seg0;
	seg0.pos = min(total, c * Q);
	seg0.end = min(total, seg0.pos + Q);
	{
		int lo = 0, hi = R - 1;
		while (lo < hi) {
			const int mid = (lo + hi + 1) >> 1;
			if (pre[mid] <= seg0.pos) lo = mid;
			else hi = mid - 1;
		}
		seg0.r = lo;
	}
	if (warp < 4) {
		reg_dealloc<32>();
		TileIt cur;
		cur.seg = seg0;
		tile_first(cur, rg);
		const int ch = tid & 7, kr = tid >> 3;
		TileIt far = cur;
		auto prefetch = [&](int u) {
			if (tid < kTileKeys && far.valid) {
				const int key = far.kb + tid;
				if (key < far.k1) {
					const int* src = p.page_table + (size_t)far.r * p.table_stride + (p.page_size == 1 ? key : key / p.page_size);
					asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(stable + ((u % kTableSlots) * kTileKeys + tid) * 4), "l"(src) : "memory");
				}
			}
			tile_adv(far, rg);
		};
		for (int u = 0; u < kPrefetch; ++u) prefetch(u);
		asm volatile("cp.async.wait_all;" ::: "memory");
		named_bar_sync(1, 128);
		auto issue = [&](int t) {
			const int s = t % kStages, ps = t % kTableSlots;
			if (t >= kStages) mbar_wait(empty_bar(s), ((t / kStages) - 1) & 1);
			if (t >= kPrefetch) mbar_wait(landed_bar((t - kPrefetch) % kStages), ((t - kPrefetch) / kStages) & 1);
			int entry[4];
#pragma unroll
			for (int j = 0; j < 4; ++j) entry[j] = lds32(stable + (ps * kTileKeys + kr + 16 * j) * 4);
			prefetch(t + kPrefetch);
			const uint32_t dk = sbase + s * kStageBytes, dv = dk + kTileKeys * kRowBytes;
#pragma unroll
			for (int j = 0; j < 4; ++j) {
				const int r = kr + 16 * j;
				const int key = cur.kb + r;
				const bool ok = key < cur.k1;
				const int row = p.page_size == 1 ? entry[j] : entry[j] * p.page_size + key % p.page_size;
				const size_t off = (size_t)(ok ? row : 0) * kRowBytes + ch * 16;
				cp_async16(dk + swz(r, ch), p.k_cache + off, ok);
				cp_async16(dv + swz(r, ch), p.v_cache + off, ok);
			}
			mbar_arrive_cp(landed_bar(s));
		};
		int t = 0;
		for (; cur.valid && t < kPrefetch; ++t, tile_adv(cur, rg)) {
			if (min(cur.k1, cur.kb + kTileKeys) > rg.seq_lens[cur.r] - p.new_keys) break;
			issue(t);
		}
		device::PDLWaitPrimary<true>();
		for (; cur.valid; ++t, tile_adv(cur, rg)) issue(t);
		return;
	}
	reg_alloc<kConsumerRegs>();
	device::PDLWaitPrimary<true>();
	device::PDLTriggerSecondary<true>();
	const int cw = (warp >> 2) - 1, h = cw & 1, par = cw >> 1;
	const int wtid = tid - 128 * (cw + 1);
	const int wi = warp & 3, g = lane >> 2, tq = lane & 3;
	const int r0 = 16 * wi + g;
	const int qrows = L * 8;
	const float c2 = *p.k_scale * p.scale_log2;
	int t = 0;
	SegIt seg = seg0;
	int r, k0, k1;
	float sc[32];
	float o[36];
	uint32_t pa[2][4];
	const uint32_t kdesc0 = ((sbase + h * 64) >> 4) | (1u << 16);
	const uint32_t vt = sbase + kOffVt + cw * kVtBytes;
	const uint64_t vdesc = (uint64_t)((vt >> 4) | (1u << 16)) | ((uint64_t)((512 >> 4) | (2u << 30)) << 32);
	sts32(vt + 4096 + 4 * wtid, wtid < 16 ? 0x38383838u : 0u);
	constexpr uint32_t kDescHi = (1024 >> 4) | (1u << 30);
	auto mkdesc = [](uint32_t lo) { return (uint64_t)lo | ((uint64_t)kDescHi << 32); };
	const uint32_t qbuf = sbase + kOffQ + cw * kQBytes;
	const uint64_t qdesc = (uint64_t)((qbuf >> 4) | (1u << 16)) | ((uint64_t)((512 >> 4) | (2u << 30)) << 32);
	while (seg_next(seg, rg, r, k0, k1)) {
		const int nk = rg.seq_lens[r];
		const int sq = nk - L;
		const int nt = (k1 - k0 + kTileKeys - 1) / kTileKeys;
		const int t0 = t;
		t += nt;
		const int i0 = ((t0 & 1) == par) ? 0 : 1;
		named_bar_sync(2 + cw, 128);
#pragma unroll
		for (int k = 0; k < 2; ++k) {
			const int j = wtid + 128 * k, qr = j >> 2, cc = j & 3;
			uint4 v = make_uint4(0u, 0u, 0u, 0u);
			if (qr < qrows)
				v = *reinterpret_cast<const uint4*>(p.q + ((size_t)(r * L + (qr >> 3)) * 16 + h * 8 + (qr & 7)) * 64 + cc * 16);
			sts128(qbuf + qr * 64 + ((cc ^ ((qr >> 1) & 3)) << 4), v);
		}
		fence_async_smem();
		named_bar_sync(2 + cw, 128);
		int qpos[2];
#pragma unroll
		for (int hh = 0; hh < 2; ++hh) {
			const int qr = r0 + 8 * hh;
			qpos[hh] = qr < qrows ? sq + (qr >> 3) : -1;
		}
		const bool tree_rows = p.tree != nullptr;
		int qw[2], anc[2];
#pragma unroll
		for (int hh = 0; hh < 2; ++hh) {
			const int t = tree_rows && qpos[hh] >= 0 ? p.tree[r * L + qpos[hh] - sq] : 0;
			qw[hh] = tree_rows ? sq + (t >> 8) : qpos[hh];
			anc[hh] = t & 0xFF;
		}
		const int lo_r = rg.first_key(r);
#pragma unroll
		for (int i = 0; i < 36; ++i) o[i] = 0.f;
		float mu[2] = {0.f, 0.f}, rs[2] = {0.f, 0.f};
		auto qk = [&](int st) {
			uint32_t ve[2][4];
			const uint32_t vst = sbase + st * kStageBytes + kTileKeys * kRowBytes;
			const int mi = lane >> 3, key = wi * 16 + (mi & 1) * 8 + (lane & 7);
#pragma unroll
			for (int cp = 0; cp < 2; ++cp) {
				const int chunk = h * 4 + 2 * cp + (mi >> 1);
				ldsm_x4_t(ve[cp], vst + swz(key, chunk));
			}
			fence_regs<32>(sc);
			wgmma_fence();
			wgmma_qk(sc, qdesc, mkdesc(kdesc0 + st * (kStageBytes >> 4)), 0);
			wgmma_qk(sc, qdesc + 2, mkdesc(kdesc0 + st * (kStageBytes >> 4) + 2), 1);
			wgmma_commit();
			const uint32_t kp = 16 * wi + 4 * tq;
#pragma unroll
			for (int cp = 0; cp < 2; ++cp) {
				const int n0 = 32 * cp + 2 * g, n1 = n0 + 16;
				sts32(vt + n0 * 64 + (((kp >> 4) ^ ((n0 >> 1) & 3)) << 4) + (kp & 15), __byte_perm(ve[cp][0], ve[cp][1], 0x6420));
				sts32(vt + (n0 + 1) * 64 + (((kp >> 4) ^ (((n0 + 1) >> 1) & 3)) << 4) + (kp & 15), __byte_perm(ve[cp][0], ve[cp][1], 0x7531));
				sts32(vt + n1 * 64 + (((kp >> 4) ^ ((n1 >> 1) & 3)) << 4) + (kp & 15), __byte_perm(ve[cp][2], ve[cp][3], 0x6420));
				sts32(vt + (n1 + 1) * 64 + (((kp >> 4) ^ (((n1 + 1) >> 1) & 3)) << 4) + (kp & 15), __byte_perm(ve[cp][2], ve[cp][3], 0x7531));
			}
			fence_async_smem();
			wgmma_wait<0>();
			fence_regs<32>(sc);
			if (lane == 0) mbar_arrive(empty_bar(st));
		};
		auto softmax = [&](int i, bool first) {
			const int kb = k0 + i * kTileKeys;
			const bool need_mask = (kb + kTileKeys > sq) || (kb + kTileKeys > k1) || (p.window && kb < lo_r + L);
			if (need_mask) {
#pragma unroll
				for (int j = 0; j < 8; ++j)
#pragma unroll
					for (int hh = 0; hh < 2; ++hh)
#pragma unroll
						for (int e = 0; e < 2; ++e) {
							const int key = kb + 8 * j + 2 * tq + e;
							const int qp = qpos[hh];
							const bool vis = key <= qp && key < k1 && (!p.window || key > qw[hh] - p.window);
							if (!vis) sc[4 * j + 2 * hh + e] = -INFINITY;
						}
				if (tree_rows && kb + kTileKeys > sq) {
#pragma unroll
					for (int j = 0; j < 8; ++j)
#pragma unroll
						for (int hh = 0; hh < 2; ++hh)
#pragma unroll
							for (int e = 0; e < 2; ++e) {
								const int rel = kb + 8 * j + 2 * tq + e - sq;
								if (rel >= 0 && rel < 8 && !((anc[hh] >> rel) & 1)) sc[4 * j + 2 * hh + e] = -INFINITY;
							}
				}
			}
			float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
			for (int j = 0; j < 8; ++j)
#pragma unroll
				for (int hh = 0; hh < 2; ++hh)
#pragma unroll
					for (int e = 0; e < 2; ++e) {
						const int i2 = 4 * j + 2 * hh + e;
						sc[i2] = fmaf(sc[i2], c2, kShift - mu[hh]);
						mx[hh] = fmaxf(mx[hh], sc[i2]);
					}
			if (__any_sync(0xffffffffu, first || mx[0] > kHeadroom || mx[1] > kHeadroom)) {
#pragma unroll
				for (int hh = 0; hh < 2; ++hh) {
					float m = mx[hh];
					m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
					m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
					const float d = m == -INFINITY ? 0.f : (first ? m - kShift : fmaxf(m - kShift, 0.f));
					const float alpha = first ? 1.f : exp2f(-d);
					mu[hh] += d;
#pragma unroll
					for (int j = 0; j < 8; ++j) {
						o[4 * j + 2 * hh] *= alpha;
						o[4 * j + 2 * hh + 1] *= alpha;
						sc[4 * j + 2 * hh] -= d;
						sc[4 * j + 2 * hh + 1] -= d;
					}
					rs[hh] *= alpha;
				}
			}
#pragma unroll
			for (int k = 0; k < 32; ++k) {
				sc[k] = exp2f(sc[k]);
				rs[(k >> 1) & 1] += sc[k];
			}
#pragma unroll
			for (int m = 0; m < 2; ++m) {
#pragma unroll
				for (int x = 0; x < 4; ++x) {
					const int b = 16 * m + 2 * (x & 1) + 4 * (x & 2);
					pa[m][x] = fp8x4_e4m3_t(make_float4(sc[b], sc[b + 1], sc[b + 4], sc[b + 5])).__x;
				}
			}
		};
		if (i0 < nt) {
			int tt = t0 + i0, s = tt % kStages, ph = (tt / kStages) & 1;
			mbar_wait(landed_bar(s), ph);
			fence_async_smem();
			qk(s);
			for (int i = i0; i < nt; i += 2, tt += 2) {
				const bool more = i + 2 < nt;
				int sn = s + 2, phn = ph;
				if (sn >= kStages) {
					sn -= kStages;
					phn ^= 1;
				}
				fence_regs<36>(o);
				softmax(i, i == i0);
				named_bar_sync(2 + cw, 128);
				fence_regs<36>(o);
				wgmma_fence();
				wgmma_pv(o, pa[0], vdesc);
				wgmma_pv(o, pa[1], vdesc + 2);
				wgmma_commit();
				wgmma_wait<0>();
				fence_regs<36>(o);
				if (!more) break;
				mbar_wait(landed_bar(sn), phn);
				fence_async_smem();
				qk(sn);
				s = sn;
				ph = phn;
			}
			fence_regs<36>(o);
		}
		float* xo0 = reinterpret_cast<float*>(smem + kOffVt + h * kVtBytes);
		float* xo1 = reinterpret_cast<float*>(smem + kOffVt + (2 + h) * kVtBytes);
		float* xm = reinterpret_cast<float*>(smem + kOffMerge + h * 2048);
		named_bar_sync(6 + h, 256);
		if (par == 1) {
#pragma unroll
			for (int i = 0; i < 16; ++i) {
				xo0[i * 128 + wtid] = o[i];
				xo1[i * 128 + wtid] = o[16 + i];
			}
			xm[wtid] = mu[0];
			xm[128 + wtid] = mu[1];
			xm[256 + wtid] = rs[0];
			xm[384 + wtid] = rs[1];
		}
		named_bar_sync(8 + h, 256);
		if (par == 0) {
#pragma unroll
			for (int hh = 0; hh < 2; ++hh) {
				const float m1 = xm[hh * 128 + wtid], l1 = xm[256 + hh * 128 + wtid];
				const float s0 = row_sum(rs[hh]), s1 = row_sum(l1);
				const bool v0 = s0 > 0.f, v1 = s1 > 0.f;
				const float M = v0 && v1 ? fmaxf(mu[hh], m1) : (v0 ? mu[hh] : m1);
				const float a0 = v0 ? exp2f(mu[hh] - M) : 0.f, a1 = v1 ? exp2f(m1 - M) : 0.f;
				mu[hh] = M;
				rs[hh] = rs[hh] * a0 + l1 * a1;
#pragma unroll
				for (int j = 0; j < 8; ++j)
#pragma unroll
					for (int e = 0; e < 2; ++e) {
						const int i2 = 4 * j + 2 * hh + e;
						o[i2] = o[i2] * a0 + (i2 < 16 ? xo0[i2 * 128 + wtid] : xo1[(i2 - 16) * 128 + wtid]) * a1;
					}
			}
			sts32(sbase + kOffVt + h * kVtBytes + 4096 + 4 * wtid, wtid < 16 ? 0x38383838u : 0u);
			sts32(sbase + kOffVt + (2 + h) * kVtBytes + 4096 + 4 * wtid, wtid < 16 ? 0x38383838u : 0u);
			fence_async_smem();
		}
		named_bar_sync(10 + h, 256);
		if (par == 0 && 16 * wi < qrows) {
			const size_t slot = (size_t)c + r;
#pragma unroll
			for (int hh = 0; hh < 2; ++hh) {
				const float l = row_sum(rs[hh]);
				const int qr = r0 + 8 * hh;
				if (qr < qrows) {
					const int orow = (qr >> 3) * 16 + h * 8 + (qr & 7);
					float* op = p.part_o + (slot * (L * 16) + orow) * 64;
#pragma unroll
					for (int j = 0; j < 8; ++j)
						*reinterpret_cast<float2*>(op + 8 * j + 2 * tq) = make_float2(o[4 * j + 2 * hh], o[4 * j + 2 * hh + 1]);
					if (tq == 0) {
						p.part_ml[(slot * (L * 16) + orow) * 2] = l > 0.f ? mu[hh] : -INFINITY;
						p.part_ml[(slot * (L * 16) + orow) * 2 + 1] = l;
					}
				}
			}
		}
	}
}
template <int kInFlight, bool kPrefetch> __global__ void __launch_bounds__(256) verify_attention_merge_kernel( const float* part_o, const float* part_ml, const int* __restrict__ seq_lens, int rows, int window, int grid, int q_len, const float* __restrict__ v_scale, bf16_t* __restrict__ out) {
	const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
	const int tok = blockIdx.x >> 1, head = (blockIdx.x & 1) * 8 + warp;
	const int r = tok / q_len, qi = tok - r * q_len;
	const int orow = qi * 16 + head;
	const size_t stride = (size_t)q_len * 16;
	int tot = 0, before = 0;
	for (int i = lane; i < rows; i += 32) {
		const int nk = ld_before_wait(seq_lens + i);
		const int len = (nk - (window ? max(0, nk - q_len - window + 1) : 0) + kTileKeys - 1) / kTileKeys + kSegmentCost;
		tot += len;
		before += i < r ? len : 0;
	}
#pragma unroll
	for (int o = 16; o; o >>= 1) {
		tot += __shfl_xor_sync(0xffffffffu, tot, o);
		before += __shfl_xor_sync(0xffffffffu, before, o);
	}
	const int nkr = ld_before_wait(seq_lens + r);
	const int lenr = (nkr - (window ? max(0, nkr - q_len - window + 1) : 0) + kTileKeys - 1) / kTileKeys + kSegmentCost;
	const int Q = (tot + grid - 1) / grid;
	const int f = (before + kSegmentCost) / Q, lq = (before + lenr - 1) / Q;
	const int first = f + r, ns = lq - f + 1;
	device::PDLTriggerSecondary<true>();
	device::PDLWaitPrimary<true>();
	const float vsc = *v_scale;
	const size_t base0 = (size_t)first * stride + orow;
	auto load_ml = [&](int s0) {
		const int s = s0 + lane;
		return s < ns ? *reinterpret_cast<const float2*>(part_ml + (base0 + (size_t)s * stride) * 2)
									: make_float2(-INFINITY, 0.f);
	};
	auto load_o = [&](int s0, float2* v) {
#pragma unroll
		for (int i = 0; i < kInFlight; ++i)
			v[i] = s0 + i < ns ? *reinterpret_cast<const float2*>(part_o + (base0 + (size_t)(s0 + i) * stride) * 64 + 2 * lane)
												 : make_float2(0.f, 0.f);
	};
	float Mrun = -INFINITY, l = 0.f, o0 = 0.f, o1 = 0.f;
	float2 ml = load_ml(0), v[kInFlight], ml_next, v_next[kPrefetch ? kInFlight : 1];
	load_o(0, v);
	for (int s0 = 0; s0 < ns; s0 += 32) {
		const bool more = s0 + 32 < ns;
		if constexpr (kPrefetch) {
			if (more) {
				ml_next = load_ml(s0 + 32);
				load_o(s0 + 32, v_next);
			}
		}
		float M = device::warp::reduce_max(ml.x);
		M = fmaxf(M, Mrun);
		const float ms = M == -INFINITY ? 0.f : M;
		const float rs = Mrun == -INFINITY ? 0.f : exp2f(Mrun - ms);
		Mrun = M;
		l *= rs;
		o0 *= rs;
		o1 *= rs;
		const float a = ml.x == -INFINITY ? 0.f : exp2f(ml.x - ms);
		l += a * ml.y;
#pragma unroll 1
		for (int c0 = 0; c0 < 32 && s0 + c0 < ns; c0 += kInFlight) {
			if (c0 > 0) load_o(s0 + c0, v);
#pragma unroll
			for (int i = 0; i < kInFlight; ++i) {
				const float ai = __shfl_sync(0xffffffffu, a, c0 + i);
				o0 += ai * v[i].x;
				o1 += ai * v[i].y;
			}
		}
		if (more) {
			if constexpr (kPrefetch) {
				ml = ml_next;
#pragma unroll
				for (int i = 0; i < kInFlight; ++i) v[i] = v_next[i];
			} else {
				ml = load_ml(s0 + 32);
				load_o(s0 + 32, v);
			}
		}
	}
	l = device::warp::reduce_sum(l);
	const float inv = l > 0.f ? vsc / l : 0.f;
	*reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * 16 + head) * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * inv, o1 * inv);
}
}
namespace host::verify_attn {
using namespace device::verify_attn;
inline void run( const tvm::ffi::TensorView q, const tvm::ffi::TensorView k_cache, const tvm::ffi::TensorView v_cache, const tvm::ffi::TensorView page_table, const tvm::ffi::TensorView seq_lens, const tvm::ffi::TensorView k_scale, const tvm::ffi::TensorView v_scale, const tvm::ffi::TensorView part_o,
		const tvm::ffi::TensorView part_ml, const tvm::ffi::TensorView out, const tvm::ffi::TensorView tree, int64_t q_len, int64_t new_keys, int64_t window, double softmax_scale, int64_t num_sms) {
	const int rows = static_cast<int>(seq_lens.size(0));
	const int L = static_cast<int>(q_len);
	RuntimeCheck(L >= 1 && L <= 8 && new_keys >= L && rows >= 1 && rows <= kMaxRows, "verify_attention: shape");
	RuntimeCheck(q.size(0) == static_cast<int64_t>(rows) * L && q.size(1) == 16 && q.size(2) == 64 && q.is_contiguous(), "verify_attention: q must be contiguous [rows * q_len, 16, 64] e4m3");
	RuntimeCheck(q.dtype().bits == 8 && k_cache.dtype().bits == 8 && v_cache.dtype().bits == 8, "verify_attention: FP8");
	RuntimeCheck(k_cache.stride(0) == k_cache.size(1) * kRowBytes && v_cache.stride(0) == k_cache.stride(0), "verify_attention: cache rows must be 128 B (2 KV heads x 64)");
	RuntimeCheck(page_table.size(0) == rows && page_table.stride(1) == 1 && is_type<int32_t>(page_table.dtype()), "verify_attention: page table");
	RuntimeCheck(seq_lens.is_contiguous() && is_type<int32_t>(seq_lens.dtype()), "verify_attention: seq_lens");
	const int64_t slots = num_sms + rows;
	RuntimeCheck(part_o.numel() >= slots * L * 16 * 64 && part_ml.numel() >= slots * L * 16 * 2, "verify_attention: workspace");
	Params p;
	p.q = static_cast<const uint8_t*>(q.data_ptr());
	p.k_cache = static_cast<const uint8_t*>(k_cache.data_ptr());
	p.v_cache = static_cast<const uint8_t*>(v_cache.data_ptr());
	p.page_table = static_cast<const int*>(page_table.data_ptr());
	p.seq_lens = static_cast<const int*>(seq_lens.data_ptr());
	p.k_scale = static_cast<const float*>(k_scale.data_ptr());
	p.part_o = static_cast<float*>(part_o.data_ptr());
	p.part_ml = static_cast<float*>(part_ml.data_ptr());
	p.rows = rows;
	p.table_stride = static_cast<int>(page_table.stride(0));
	p.page_size = static_cast<int>(k_cache.size(1));
	p.window = static_cast<int>(window);
	p.q_len = L;
	p.new_keys = static_cast<int>(new_keys);
	p.scale_log2 = static_cast<float>(softmax_scale * 1.4426950408889634);
	RuntimeCheck(tree.numel() == 0 || (tree.numel() == static_cast<int64_t>(rows) * L && tree.is_contiguous() && is_type<int32_t>(tree.dtype())), "verify_attention: tree");
	p.tree = tree.numel() ? static_cast<const int*>(tree.data_ptr()) : nullptr;
	RuntimeDeviceCheck( cudaFuncSetAttribute(verify_attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
	LaunchKernel(dim3(num_sms), dim3(kThreads), q.device(), kSmemBytes).enable_pdl(true)(verify_attention_kernel, p);
	const int grid = static_cast<int>(num_sms);
	const auto* vs = static_cast<const float*>(v_scale.data_ptr());
	auto* o = static_cast<bf16_t*>(out.data_ptr());
	const auto merge = grid / rows + 1 <= 16   ? verify_attention_merge_kernel<16, false> : grid / rows + 1 <= 32 ? verify_attention_merge_kernel<32, false> : verify_attention_merge_kernel<32, true>;
	LaunchKernel(dim3(rows * L * 2), dim3(256), q.device())
			.enable_pdl(true)(merge, p.part_o, p.part_ml, p.seq_lens, rows, p.window, grid, L, vs, o);
}
}
}
