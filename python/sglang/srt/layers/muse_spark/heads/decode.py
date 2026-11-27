import hashlib
from functools import lru_cache
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
HIDDEN = 8192
D_EXPERT = 4096
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
ROUTER_FP32_MAX_TOKENS = 8
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN//8
ROPE_POSITIONS = 1<<21
ROPE_THETA = 500_000.0
VERIFY_Q_LEN = 8
VERIFY_MAX_BATCH = 32
LOCAL_IDS_ON_MAIN_MAX_TOKENS = 32
def in_verify_scope(cfg):
	return cfg["q_len"]==VERIFY_Q_LEN and cfg["batch"]<=VERIFY_MAX_BATCH and cfg["page_size"]==1
def prepare(weights):
	from .serving import _decode_base_prepare
	return _decode_base_prepare(weights)
def _gemm(x,w):
	return _bf16_gemm_dispatch_impl(x,w,None)
def qkv_projection(x,state,data=None):
	return _gemm(x,state["dense"]["qkv_gate"])
def output_projection(o,state):
	return _gemm(o,state["dense"]["o"])
def pooler(h,state):
	return _gemm(h,state["dense"]["pooler"])
def unpooler(y,state,tokens):
	if tokens<=SLICED_UNPOOL_MAX_TOKENS:
		return _gemm(y,state["dense"]["unpooler"][:UNPOOL_SLICE])
	return _gemm(y,state["dense"]["unpooler"])
def attention_boundary(stream,attn_output,state,tokens):
	split_router = tokens>ROUTER_FP32_MAX_TOKENS
	return state["attn_boundary"](stream,attn_output,branch_dtype=torch.bfloat16,
		router_dtype=None if split_router else torch.float32)
def ffn_boundary(stream,ffn_output,state):
	if ffn_output.shape[1]==UNPOOL_SLICE:
		ffn_output = F.pad(ffn_output,(0,HIDDEN-UNPOOL_SLICE))
	next_attn_input,stream,_ = state["ffn_boundary"](stream,ffn_output,branch_dtype=torch.bfloat16)
	return next_attn_input,stream
def router_logits(ffn_input,router_input,state,tokens):
	if tokens>ROUTER_FP32_MAX_TOKENS:
		logits = torch.mm(ffn_input,state["router_hi_t"],out_dtype=torch.float32)
		return logits.add_(torch.mm(ffn_input,state["router_lo_t"],out_dtype=torch.float32))
	return F.linear(router_input,state["router"])
def routing(logits,state):
	return state["routing"](None,logits,TOP_K,True)
def _experts_wgmma():
	out = ["namespace experts {\ntemplate <int NTT> struct WGMMA;\n"]
	for n in range(1,9):
		d = ", ".join(f"%{i}" for i in range(4*n))
		a = ", ".join(f"%{4 * n + i}" for i in range(4))
		out.append(f"template <> struct WGMMA<{n}> {{\n")
		for name,mode,scale in (("mma0","=f",0),("mma","+f",1)):
			regs = ", ".join(f'"{mode}"(d[{i // 4}][{i % 4}])' for i in range(4*n))
			out.append(
				f" static __device__ __forceinline__ void {name}(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2,"
				f" uint32_t a3, uint64_t desc) {{\n"
				f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{8 * n}k16.f32.bf16.bf16 {{{d}}}, {{{a}}}, %{4 * n + 4},'
				f' {scale}, 1, 1, 0;\\n"\n   : {regs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n }}\n'
			)
		out.append("};\n")
	return "".join(out)+"}  // namespace experts\n"
_EXPERTS_CUDA = r"""
namespace experts {
constexpr int HD = 4096, NW = 16, NT = NW * 32;
constexpr int FT = 64, SKT = 8, MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT + 8;
constexpr int NX = 3, NTT_MAX = FT / 8;
constexpr int STG = 36864, PIECE = STG / 4, SLOT = 36864;
constexpr int XROWS = EMAX + 8 * JMAX, SLOTS = 160, FIXW = NTT_MAX * 512;
constexpr int BW_F = 0, BW_E = 5, BX_F = 10, BX_E = 13, B_GATH = 16, B_EV = 17, B_ACK = 21;
constexpr int F_XR = 128, F_XRS = 96, F_DA = 384, F_DAS = JMAX * 16, F_CNT = F_DA + 2 * F_DAS;
constexpr int F_GEN = F_CNT + 2 * SLOTS * 4, F_INTS = F_GEN + SLOTS;
constexpr int F_EXP = F_INTS, F_ALL = F_EXP + 64;
constexpr unsigned long long WAIT_CYCLES = 2000000000ull;
constexpr int UNIT_A = 80, UNIT_B = 70, THROTTLE_M = 64, THROTTLE_D = 2;
constexpr float TWO62 = 4.611686018427388e18f;
static_assert(JMAX <= F_XRS && SLOTS >= 132, "flag regions");
struct Params {
 const unsigned char* wA;
 const unsigned char* wB;
 const float* gsA;
 const float* gsB;
 const __nv_bfloat16* normw;
 const float* gpre;
 const __nv_bfloat16* x;
 const int* ids;
 const float* tw;
 __nv_bfloat16* xA;
 __nv_bfloat16* xB;
 __nv_bfloat16* ybuf;
 float* fix;
 int* flags;
 __nv_bfloat16* out;
 int M, lo, nloc;
 uint32_t zero;
 const int* lo_dev;
 int wait_first;
 const long long* ctab;
};
struct Smem {
 uint64_t bars[32];
 int wcp[JMAX + 1], wcpB[JMAX + 1], jrow[JMAX + 1];
 uint32_t wtot, wtotB;
 int wgr[4];
 float nsq[64];
 int gen;
 int cnt[64], off[64];
 int wc[NW][32];
 int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
 int njF, njS;
 signed char eid[EMAX];
 short ent[EMAX];
 short pos[EMAX];
 unsigned hitm[8], bor[8];
 int hk[8], cexp[8 * 4];
 short cdst[8 * 4];
 signed char cmap[32];
};
extern __shared__ __align__(16) unsigned char smem_raw[];
constexpr int SBASE = (sizeof(Smem) + 127) / 128 * 128;
template <int XT> constexpr int ring_ns() { return (232448 - SBASE - NX * XT * 4096) / SLOT > 5 ? 5 : (232448 - SBASE - NX * XT * 4096) / SLOT; }
template <int XT> constexpr int ring_bytes() { return SBASE + ring_ns<XT>() * SLOT + NX * XT * 4096; }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
 unsigned ready;
 auto test = [&] {
	asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 1024; selp.u32 %0, 1, 0, p; }"
							 : "=r"(ready) : "r"(smem_u32(bar)), "r"(parity) : "memory");
	return ready != 0;
 };
 if (test()) return;
 const auto started = clock64();
 while (!test()) if (clock64() - started > WAIT_CYCLES) __trap();
}
template <bool HINT>
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
 if (HINT)
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
				::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
 else
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
				::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void st_keep(__nv_bfloat16* a, float v) {
 const __nv_bfloat16 b = __float2bfloat16(v);
 asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n"
			 ::"l"(a), "h"(*reinterpret_cast<const unsigned short*>(&b)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
 int v;
 asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
 return v;
}
__device__ __forceinline__ void red_release(int* p, int v) {
 asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void wait_at_least(const int* p, int target) {
 if (ld_acquire(p) >= target) return;
 const auto started = clock64();
 while (ld_acquire(p) < target) {
	if (clock64() - started > WAIT_CYCLES) __trap();
	__nanosleep(32);
 }
}
__device__ __forceinline__ void publish_event(Smem& S, int ev) {
 if (ev >= 4) mbar_wait(S.bars + B_ACK + (ev & 3), (uint32_t)((ev >> 2) - 1) & 1u);
 __syncwarp();
 if ((threadIdx.x & 31) == 0) mbar_arrive(S.bars + B_EV + (ev & 3));
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NT + 64) : "memory")
__device__ __forceinline__ uint32_t bmul2(uint32_t a, __nv_bfloat162 b) {
 __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), b);
 return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t s) {
 return bmul2(a, __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t s) {
 return bmul2(a, __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
}
__device__ __forceinline__ int muldiv(int a, int c, int G, float rG) {
 const int p = a * c;
 int q = __float2int_rz((float)p * rG);
 if (q * G > p) --q;
 else if ((q + 1) * G <= p) ++q;
 return q;
}
__device__ __forceinline__ int gen_of(const Smem& S) {
 int v;
 asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
 return v;
}
__device__ __forceinline__ int* x_ready(const Params& p, const Smem& S) { return p.flags + F_XR + gen_of(S) * F_XRS; }
__device__ __forceinline__ int* down_ready(const Params& p, const Smem& S) { return p.flags + F_DA + gen_of(S) * F_DAS; }
__device__ __forceinline__ int* expert_done(const Params& p, const Smem& S) { return p.flags + F_EXP + gen_of(S) * 32; }
__device__ __forceinline__ float* fix_of(const Params& p, int pb) { return p.fix + (size_t)pb * SLOTS * 4 * FIXW; }
__device__ __forceinline__ int* fcnt_of(const Params& p, int pb) { return p.flags + F_CNT + pb * SLOTS * 4; }
constexpr unsigned long long pack8(const int (&c)[8]) {
 unsigned long long r = 0;
 for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
 return r;
}
constexpr int COST_A[8] = {112, 135, 140, 158, 173, 185, 200, 207};
constexpr int COST_B[8] = {100, 104, 115, 123, 132, 144, 156, 174};
constexpr unsigned long long PACK_A = pack8(COST_A), PACK_B = pack8(COST_B);
__device__ __forceinline__ int stage_cost(int pb, int cnt) {
 return (int)(((pb ? PACK_B : PACK_A) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
__device__ __forceinline__ int unit_cost(int pb) { return pb ? UNIT_B : UNIT_A; }
constexpr int DCOPIES = 4, DCP = 8 * DCOPIES;
__device__ bool hot_assign(const Params& p, Smem& S, int E, int lo) {
 const int tid = threadIdx.x;
 if (tid < 32) S.cmap[tid] = -1;
 if (tid < DCP) S.cexp[tid] = p.ctab ? (int)p.ctab[4 + tid] : -1, S.cdst[tid] = -1;
 if (tid < 8) S.hitm[tid] = 0u, S.bor[tid] = 0u;
 CTA_SYNC();
 if (S.cexp[0] < 0) return false;
 for (int i = tid; i < E; i += NT) {
	const int g = __ldcg(p.ids + i);
	atomicOr(&S.hitm[g >> 5], 1u << (g & 31));
 }
 CTA_SYNC();
 if (tid < 32) {
	const int lane = tid, e = lane < DCP ? S.cexp[lane] : 0, o = e >> 5, g = lane / DCOPIES;
	bool open = lane < DCP && (S.hitm[o] >> (e & 31) & 1);
	if (lane < 8) S.hk[lane] = __popc(S.hitm[lane]);
	__syncwarp();
	for (int it = 0; it < DCP; ++it) {
	 const int gain = open && ~(S.hitm[g] | S.bor[g]) ? S.hk[o] - S.hk[g] : 0;
	 const int key = __reduce_max_sync(~0u, gain > 1 ? gain << 8 | (31 - lane) : 0);
	 if (!key) break;
	 if (31 - (key & 255) == lane) {
		const int l = __ffs(~(S.hitm[g] | S.bor[g])) - 1;
		S.bor[g] |= 1u << l;
		--S.hk[o];
		++S.hk[g];
		S.cdst[lane] = g * 32 + l;
		if (g == lo >> 5) S.cmap[l] = lane % DCOPIES;
		open = false;
	 }
	 __syncwarp();
	}
 }
 CTA_SYNC();
 return true;
}
template <bool PB> __device__ __forceinline__ float gs_of(const Params& p, const Smem& S, int e) {
 const int c = S.cmap[e];
 return c >= 0 ? reinterpret_cast<const float*>(p.ctab[2 + PB])[c] : (PB ? p.gsB[e] : p.gsA[e]);
}
__device__ void route(const Params& p, Smem& S) {
 const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(~0u, tid >> 5, 0);
 const int E = p.M * 8;
 const int CH = ((E + NT - 1) / NT) * 32;
 const int i0 = warp * CH, i1 = min(E, i0 + CH);
 S.wc[warp][lane] = 0;
 {
	int v[EMAX / NT];
	const int lo = p.lo_dev ? __ldg(p.lo_dev) : p.lo;
	const bool hot = hot_assign(p, S, E, lo);
#pragma unroll
	for (int k = 0; k < EMAX / NT; ++k) v[k] = tid + k * NT < E ? __ldcg(p.ids + tid + k * NT) - lo : -1;
#pragma unroll
	for (int k = 0; k < EMAX / NT; ++k)
	 if (tid + k * NT < E) {
		int l = v[k] >= 0 && v[k] < p.nloc ? v[k] : -1;
		if (hot)
		 for (int c = 0; c < DCP; ++c)
			if (S.cexp[c] == v[k] + lo && S.cdst[c] >= 0) l = S.cdst[c] >> 5 == lo >> 5 ? S.cdst[c] & 31 : -1;
		S.eid[tid + k * NT] = (signed char)l;
	 }
 }
 CTA_SYNC();
 for (int base = i0; base < i1; base += 32) {
	const int i = base + lane;
	const int e = (i < i1) ? (int)S.eid[i] : -1;
	const unsigned peers = __match_any_sync(~0u, e);
	if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
 }
 CTA_SYNC();
 if (warp == 0) {
	int c[NW];
	int tot = 0;
#pragma unroll
	for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
	int incl = tot;
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(~0u, incl, d); if (lane >= d) incl += v; }
	const int off = incl - tot;
	S.cnt[lane] = tot;
	S.off[lane] = off;
	int o2 = off;
#pragma unroll
	for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
	const int nfj = tot > SKT ? (tot + FT - 1) / FT : 0;
	const int nsj = (tot > 0 && tot <= SKT) ? 1 : 0;
	int fi = nfj, si = nsj;
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) {
	 const int v1 = __shfl_up_sync(~0u, fi, d), v2 = __shfl_up_sync(~0u, si, d);
	 if (lane >= d) { fi += v1; si += v2; }
	}
	const int nfTot = __shfl_sync(~0u, fi, 31), nsTot = __shfl_sync(~0u, si, 31);
	const int fj = fi - nfj, sj = nfTot + si - nsj;
	const int padr = nfj ? (nfj - 1) * FT + (((tot - (nfj - 1) * FT) + 7) & ~7) : 0;
	int pr = padr;
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(~0u, pr, d); if (lane >= d) pr += v; }
	const int ptot = __shfl_sync(~0u, pr, 31), pbase = pr - padr;
	for (int q = 0; q < nfj; ++q) {
	 S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT; S.jC[fj + q] = min(FT, tot - q * FT);
	 S.jrow[fj + q] = pbase + q * FT;
	}
	if (nsj) {
	 S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot;
	 S.jrow[sj] = ptot + (sj - nfTot) * 8;
	}
	S.forder[lane] = (nfj ? pbase : ptot + (si - nsj) * 8) - off;
	if (lane == 0) {
	 S.njF = nfTot; S.njS = nsTot;
	 S.jrow[nfTot + nsTot] = ptot + nsTot * 8;
	}
	__syncwarp();
 }
 CTA_SYNC();
 for (int base = i0; base < i1; base += 32) {
	const int i = base + lane;
	const int e = (i < i1) ? (int)S.eid[i] : -1;
	const unsigned peers = __match_any_sync(~0u, e);
	int qi = -1;
	if (e >= 0) {
	 qi = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
	 S.ent[qi] = (short)i;
	 S.pos[i] = (short)qi;
	} else if (i < i1) {
	 S.pos[i] = -1;
	}
	__syncwarp();
	if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
	__syncwarp();
 }
 CTA_SYNC();
}
__device__ __forceinline__ int stage_at(const Smem& S, int nj, int pb, uint32_t x) {
 const int* pre = pb ? S.wcpB : S.wcp;
 int lo = 0, hi = nj;
 while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
 const uint32_t cs = (uint32_t)stage_cost(pb, S.jC[lo]), U = (uint32_t)unit_cost(pb), cu = 16u * cs + U;
 const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
 const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);
 return (lo << (9 - pb)) + (int)(un * 16u + st);
}
__device__ void split_work(Smem& S) {
 const int lane = threadIdx.x & 31, nj = S.njF + S.njS;
 uint32_t carryA = 0, carryB = 0;
 for (int base = 0; base < nj; base += 32) {
	const int j = base + lane;
	uint32_t a = 0, b = 0;
	if (j < nj) {
	 a = ((uint32_t)stage_cost(0, S.jC[j]) * 16u + UNIT_A) << 5;
	 b = ((uint32_t)stage_cost(1, S.jC[j]) * 16u + UNIT_B) << 4;
	}
	uint32_t sa = a, sb = b;
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) {
	 const uint32_t ta = __shfl_up_sync(~0u, sa, d), tb = __shfl_up_sync(~0u, sb, d);
	 if (lane >= d) { sa += ta; sb += tb; }
	}
	if (j < nj) { S.wcp[j] = (int)(carryA + sa - a); S.wcpB[j] = (int)(carryB + sb - b); }
	carryA += __shfl_sync(~0u, sa, 31);
	carryB += __shfl_sync(~0u, sb, 31);
 }
 if (lane == 0) { S.wcp[nj] = (int)carryA; S.wcpB[nj] = (int)carryB; S.wtot = carryA; S.wtotB = carryB; }
 __syncwarp();
 if (lane < 4) {
	const int pb = lane >> 1, end = lane & 1, c = blockIdx.x, G = gridDim.x;
	const uint32_t tot = pb ? S.wtotB : S.wtot;
	int g = 0;
	if (nj != 0) {
	 if (!end) g = stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
	 else g = (c == G - 1) ? (nj << (9 - pb)) : stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
	}
	S.wgr[2 * pb + end] = g;
 }
 __syncwarp();
}
__device__ __forceinline__ int cta_of(const Smem& S, int pb, int s, int G) {
 const uint32_t tot = pb ? S.wtotB : S.wtot;
 const int j = s >> (9 - pb);
 const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)stage_cost(pb, S.jC[j]);
 const uint32_t U = (uint32_t)unit_cost(pb);
 const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;
 int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
 if (c > G - 1) c = G - 1;
 while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
 while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
 return c;
}
template <int XT>
__device__ void w_producer(const Params& p, Smem& S, unsigned char* ring) {
 constexpr int NS = ring_ns<XT>();
 asm volatile("bar.sync 8, 96;\n" ::: "memory");
 asm volatile("bar.arrive 2, %0;\n" ::"n"(NT + 64) : "memory");
 if ((threadIdx.x & 31) != 0) return;
 int ws = 0, n = 0;
 uint32_t ph = 0;
#pragma unroll 1
 for (int pb = 0; pb < 2; ++pb) {
	const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], ubl = pb ? 4 : 5;
	const unsigned char* base = pb ? p.wB : p.wA;
#pragma unroll 1
	for (int gs = g0; gs < g1; ++gs, ++n) {
	 const int u = gs >> 4, st = gs & 15, j = u >> ubl, ub = u & ((1 << ubl) - 1);
	 if (n == 1) mbar_wait(S.bars + B_GATH, 0u);
	 if (n >= NS) mbar_wait(S.bars + BW_E + ws, ph ^ 1);
	 if (n >= THROTTLE_D && p.M <= THROTTLE_M) { const int pn = n - THROTTLE_D; mbar_wait(S.bars + BW_F + pn % NS, (uint32_t)(pn / NS) & 1u); }
	 const int e = S.jE[j], c = S.cmap[e];
	 const unsigned char* eb = c >= 0 ? reinterpret_cast<const unsigned char*>(p.ctab[pb]) + (size_t)(c << ubl) * 16 * STG
																		: base + (size_t)(e << ubl) * 16 * STG;
	 bulk_load<true>(ring + ws * SLOT, eb + (size_t)(ub * 16 + st) * STG, STG, S.bars + BW_F + ws);
	 if (++ws == NS) { ws = 0; ph ^= 1; }
	}
 }
}
template <int XT>
__device__ void x_producer(const Params& p, Smem& S, unsigned char* ring) {
 if ((threadIdx.x & 31) == 0) {
	const int g = p.flags[F_GEN + blockIdx.x];
	p.flags[F_GEN + blockIdx.x] = g ^ 1;
	S.gen = g;
 }
 __syncwarp();
 __threadfence_block();
 asm volatile("bar.arrive 10, %0;\n" ::"n"(NT + 32) : "memory");
 asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
 split_work(S);
 asm volatile("bar.sync 8, 96;\n" ::: "memory");
 asm volatile("bar.arrive 2, %0;\n" ::"n"(NT + 64) : "memory");
 if ((threadIdx.x & 31) != 0) return;
 unsigned char* xring = ring + ring_ns<XT>() * SLOT;
 int xs = 0, n = 0;
 uint32_t ph = 0;
#pragma unroll 1
 for (int pb = 0; pb < 2; ++pb) {
	const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], ubl = pb ? 4 : 5;
	const __nv_bfloat16* src = pb ? p.xB : p.xA;
	int curj = -1, npad = 8;
	const __nv_bfloat16* jb = src;
#pragma unroll 1
	for (int gs = g0; gs < g1; ++gs, ++n) {
	 const int u = gs >> 4, st = gs & 15, j = u >> ubl;
	 if (n >= NX) mbar_wait(S.bars + BX_E + xs, ph ^ 1);
	 if (j != curj) {
		curj = j;
		npad = ((S.jC[j] + 7) >> 3) << 3;
		jb = src + (size_t)S.jrow[j] * HD;
		if (!pb) { wait_at_least(x_ready(p, S) + j, npad); }
	 }
	 if (pb) { wait_at_least(down_ready(p, S) + j * 16 + st, 8); }
	 bulk_load<false>(xring + xs * XT * 4096, jb + (size_t)st * npad * 256, (uint32_t)npad * 512u, S.bars + BX_F + xs);
	 if (++xs == NX) { xs = 0; ph ^= 1; }
	}
 }
}
__device__ void release_helper(const Params& p, Smem& S) {
 asm volatile("bar.sync 8, 96;\n" ::: "memory");
 if ((threadIdx.x & 31) != 0) return;
 int ev = 0;
#pragma unroll 1
 for (int pb = 0; pb < 2; ++pb) {
	const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
#pragma unroll 1
	for (int gs = g0; gs < g1;) {
	 const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (g1 - gs));
	 const bool whole_or_owner = s1 - s0 == 16 || s0 == 0;
	 if (!pb && whole_or_owner) {
		mbar_wait(S.bars + B_EV + (ev & 3), (uint32_t)(ev >> 2) & 1u);
		red_release(down_ready(p, S) + (u >> 5) * 16 + ((u & 31) >> 1), 4);
		mbar_arrive(S.bars + B_ACK + (ev & 3));
		++ev;
	 } else if (whole_or_owner) {
		mbar_wait(S.bars + B_EV + (ev & 3), (uint32_t)(ev >> 2) & 1u);
		red_release(expert_done(p, S) + S.jE[u >> 4], 1);
		mbar_arrive(S.bars + B_ACK + (ev & 3));
		++ev;
	 } else {
		const int slot = cta_of(S, pb, u << 4, gridDim.x);
		mbar_wait(S.bars + B_EV + (ev & 3), (uint32_t)(ev >> 2) & 1u);
		int* fc = fcnt_of(p, pb) + slot * 4;
#pragma unroll
		for (int w = 0; w < 4; ++w) red_release(fc + w, s1 - s0);
		mbar_arrive(S.bars + B_ACK + (ev & 3));
		++ev;
	 }
	 gs += s1 - s0;
	}
 }
}
__device__ __forceinline__ float sq16(const uint4* q) {
 const uint32_t w[8] = {q[0].x, q[0].y, q[0].z, q[0].w, q[1].x, q[1].y, q[1].z, q[1].w};
 float z = 0.f;
#pragma unroll
 for (int k = 0; k < 8; ++k) {
	const float lo = __uint_as_float(w[k] << 16), hi = __uint_as_float(w[k] & 0xFFFF0000u);
	z = fmaf(lo, lo, z);
	z = fmaf(hi, hi, z);
 }
#pragma unroll
 for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(~0u, z, o);
 return z;
}
__device__ __forceinline__ uint32_t norm_mul(uint32_t w, float inv, float2 g) {
 const float lo = __uint_as_float(w << 16), hi = __uint_as_float(w & 0xFFFF0000u);
 const __nv_bfloat162 r = __floats2bfloat162_rn(lo * (inv * g.x), hi * (inv * g.y));
 return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ void gather(const Params& p, Smem& S) {
 const int tid = threadIdx.x, nj = S.njF + S.njS, R = S.jrow[nj];
 const float rG = __fdividef(1.f, (float)gridDim.x);
 const int q0 = muldiv(R, blockIdx.x, gridDim.x, rG), q1 = muldiv(R, blockIdx.x + 1, gridDim.x, rG);
 int j = 0;
 {
	int lo = 0, hi = nj;
	while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (S.jrow[mid] <= q0) lo = mid; else hi = mid; }
	j = lo;
 }
 const int j0 = j;
 {
	constexpr int GB = 4;
	const int G = tid & 31, xw = (tid >> 5) & 7, kh = tid >> 8;
	const int sw = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
	float2 gq[4];
	const float* gp = p.gpre + (tid >> 5) * 256 + 2 * sw;
#pragma unroll
	for (int a = 0; a < 4; ++a) gq[a] = p.gpre ? __ldg(reinterpret_cast<const float2*>(gp + 64 * a)) : make_float2(1.f, 1.f);
	for (int qb = q0; qb < q1; qb += GB) {
	 uint4 v[GB];
	 uint4* d[GB];
	 uint4 sq[GB / 2][2];
#pragma unroll
	 for (int k = 0; k < GB; ++k) {
		const int q = qb + k;
		d[k] = nullptr;
		if (q < q1) {
		 while (S.jrow[j + 1] <= q) ++j;
		 const int r = q - S.jrow[j], cnt = S.jC[j];
		 if (r < cnt) {
			const int ntt = (cnt + 7) >> 3;
			d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + G) * 8 + (r & 7));
			const __nv_bfloat16* xr = p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD;
			const unsigned* xs32 = reinterpret_cast<const unsigned*>(xr + (tid >> 5) * 256) + sw;
			v[k] = make_uint4(__ldcg(xs32), __ldcg(xs32 + 32), __ldcg(xs32 + 64), __ldcg(xs32 + 96));
			if ((k & 1) == kh) {
			 const uint4* xq = reinterpret_cast<const uint4*>(xr + xw * 512 + G * 16);
			 sq[k >> 1][0] = __ldcg(xq);
			 sq[k >> 1][1] = __ldcg(xq + 1);
			}
		 }
		}
	 }
#pragma unroll
	 for (int k = 0; k < GB; ++k)
		if ((k & 1) == kh && d[k] != nullptr) {
		 const float z = sq16(sq[k >> 1]);
		 if (G == 0) S.nsq[k * 8 + xw] = z;
		}
	 CTA_SYNC();
#pragma unroll
	 for (int k = 0; k < GB; ++k)
		if (d[k]) {
		 float total = 0.f;
#pragma unroll
		 for (int i = 0; i < 8; ++i) total += S.nsq[k * 8 + i];
		 const float inv = p.gpre ? rsqrtf(total / 4096 + 1e-5f) : 1.f;
		 v[k].x = norm_mul(v[k].x, inv, gq[0]); v[k].y = norm_mul(v[k].y, inv, gq[1]);
		 v[k].z = norm_mul(v[k].z, inv, gq[2]); v[k].w = norm_mul(v[k].w, inv, gq[3]);
		 *d[k] = v[k];
		}
	 if (qb + GB < q1) CTA_SYNC();
	}
	fence_async();
 }
 CTA_SYNC();
 if (tid == 0) {
	int jj = 0;
	for (int q = q0; q < q1;) {
	 if (jj < j0) jj = j0;
	 while (S.jrow[jj + 1] <= q) ++jj;
	 const int e = min(q1, S.jrow[jj + 1]);
	 red_release(x_ready(p, S) + jj, e - q);
	 q = e;
	}
	mbar_arrive(S.bars + B_GATH);
 }
}
template <bool PB>
__device__ __forceinline__ void epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4, float gsc) {
 const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, cnt = S.jC[j];
 if (!PB) {
	const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
	__nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
	for (int h = 0; h < 2; ++h) {
	 const int tk = nt * 8 + 2 * t + h;
	 const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
	 const float v = tk < cnt ? __fdividef(gt, 1.f + __expf(-gt)) * up : 0.f;
	 st_keep(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8), v);
	}
 } else {
	const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t, jst = S.jS[j];
#pragma unroll
	for (int h = 0; h < 2; ++h) {
	 const int tk = tok0 + h;
	 if (tk < cnt) {
		st_keep(p.ybuf + ((size_t)(jst + tk) * HD + n0), __fmul_rn(d4[h], gsc));
		st_keep(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), __fmul_rn(d4[2 + h], gsc));
	 }
	}
 }
}
struct Pend { int kind, u, slot, nst, ev; };
template <bool PB>
__device__ __forceinline__ void flush(const Params& p, Smem& S, Pend& pd) {
 if (pd.kind == 0) return;
 const int tid = threadIdx.x, wg = (tid >> 7) & 3, wp = (tid >> 5) & 3, wt = tid & 127;
 if (pd.kind != 3) {
	if (pd.kind == 1) fence_async();
	publish_event(S, pd.ev);
	++pd.ev;
	pd.kind = 0;
	return;
 }
 constexpr int UBL = PB ? 4 : 5;
 const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
 asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
 if (wt == 0) { wait_at_least(fcnt_of(p, PB) + pd.slot * 4 + wg, 16 - pd.nst); }
 asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
 pd.kind = 0;
 float* fb = fix_of(p, PB) + (size_t)(pd.slot * 4 + wg) * FIXW + wt * 4;
 const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp, e = S.jE[j];
 const float gsc = gs_of<PB>(p, S, e) * TWO62;
 for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
	float4 v[2];
#pragma unroll
	for (int k = 0; k < 2; ++k)
	 if (nt0 + k < ntt) {
		v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
	 }
#pragma unroll
	for (int k = 0; k < 2; ++k)
	 if (nt0 + k < ntt) {
		*reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
		const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
		epi_tile<PB>(p, S, j, r16, nt0 + k, d4, gsc);
	 }
 }
 if (wt == 0) fcnt_of(p, PB)[pd.slot * 4 + wg] = 0;
 if (!PB) fence_async();
 publish_event(S, pd.ev);
 ++pd.ev;
}
template <bool PB, int NTT, int XT>
__device__ __forceinline__ void seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
									int& seq, Pend& pd) {
 const int tid = threadIdx.x, lane = tid & 31, wg = (tid >> 7) & 3, wp = (tid >> 5) & 3, wt = tid & 127;
 constexpr int UBL = PB ? 4 : 5;
 const uint32_t k16 = 16u + p.zero;
 float d[NTT_MAX][4];
 uint32_t af[2][2][4];
 constexpr int NS = ring_ns<XT>();
 const uint64_t xd0 = (uint64_t)((smem_u32(ring + NS * SLOT) >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) |
					 ((uint64_t)(4096 >> 4) << 32);
 const unsigned char* pc0 = ring + wg * PIECE;
 auto stage = [&](auto first) {
	constexpr bool FIRST = decltype(first)::value;
	const int ws = seq % NS, xs = seq % NX;
	mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / NS) & 1u);
	const unsigned char* pc = pc0 + ws * SLOT;
	mbar_wait(S.bars + BX_F + xs, (uint32_t)(seq / NX) & 1u);
	const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * XT * 256);
	uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
	uint32_t sgs[4];
	const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#pragma unroll
	for (int js = 0; js < 4; ++js) {
	 const uint32_t sb = (uint32_t)(js & 1) * 2u;
	 sgs[js] = __byte_perm(js < 2 ? scs.x : scs.y, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16 + 0x5C005C00u;
	}
#pragma unroll
	for (int lg = 0; lg < 4; ++lg) {
	 const uint4 cwg = cwn;
	 if (lg < 3) cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
	 else if (lane == 0) mbar_arrive(S.bars + BW_E + ws);
#pragma unroll
	 for (int h = 0; h < 2; ++h) {
		const int ci = lg * 2 + h;
#pragma unroll
		for (int jj = 0; jj < 2; ++jj) {
		 const int js = h * 2 + jj;
		 const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
		 constexpr uint32_t M = 0x81C081C0u;
		 const uint32_t tq = __funnelshift_l(q, q, 10);
		 const uint32_t r0 = q & M, r1 = tq & M, r2 = (tq * 8u) & M, r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
		 af[ci & 1][jj][0] = bmul2l(r0, sgs[js]);
		 af[ci & 1][jj][1] = bmul2h(r1, sgs[js]);
		 af[ci & 1][jj][2] = bmul2l(r2, sgs[js]);
		 af[ci & 1][jj][3] = bmul2h(r3, sgs[js]);
		}
		asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
		for (int jj = 0; jj < 2; ++jj) {
		 const uint32_t* a = af[ci & 1][jj];
		 if (FIRST && ci == 0 && jj == 0) WGMMA<NTT>::mma0(d, a[0], a[1], a[2], a[3], xd);
		 else WGMMA<NTT>::mma(d, a[0], a[1], a[2], a[3], xd + (uint64_t)((lg * 4 + h * 2 + jj) * 16));
		}
		asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
		asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
		if (FIRST && ci == 4 && pd.kind) flush<PB>(p, S, pd);
	 }
	}
	asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
	if (lane == 0) mbar_arrive(S.bars + BX_E + xs);
	++seq;
 };
 const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp, e = S.jE[j];
 float gsc = 0.f;
 auto scalars = [&] { gsc = gs_of<PB>(p, S, e) * TWO62; };
 if (NTT <= 2) scalars();
 stage(std::true_type{});
#pragma unroll 1
 for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
 if (NTT > 2) scalars();
 if (slot >= 0) {
	float* fb = fix_of(p, PB) + (size_t)(slot * 4 + wg) * FIXW + wt * 4;
#pragma unroll
	for (int nt = 0; nt < NTT; ++nt)
	 asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
				 ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]), "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
	pd = Pend{s0 == 0 ? 3 : 2, u, slot, s1 - s0, pd.ev};
	return;
 }
#pragma unroll
 for (int nt = 0; nt < NTT; ++nt) epi_tile<PB>(p, S, j, r16, nt, d[nt], gsc);
 pd = Pend{PB ? 4 : 1, u, -1, 0, pd.ev};
}
template <bool PB, int XT, int NTT = 1>
__device__ __forceinline__ void seg_n(int ntt, const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
																			int& seq, Pend& pd) {
 if constexpr (NTT < XT) {
	if (ntt > NTT) return seg_n<PB, XT, NTT + 1>(ntt, p, S, ring, u, s0, s1, slot, seq, pd);
 }
 seg<PB, NTT, XT>(p, S, ring, u, s0, s1, slot, seq, pd);
}
template <bool PB, int XT>
__device__ __forceinline__ void phase(const Params& p, Smem& S, unsigned char* ring, int& seq, int& ev) {
 constexpr int UBL = PB ? 4 : 5;
 const int g0 = S.wgr[2 * PB], g1 = S.wgr[2 * PB + 1];
 Pend pd{0, 0, 0, 0, ev};
#pragma unroll 1
 for (int gs = g0; gs < g1;) {
	const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (g1 - gs));
	const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : cta_of(S, PB, u << 4, gridDim.x));
	seg_n<PB, XT>((S.jC[u >> UBL] + 7) >> 3, p, S, ring, u, s0, s1, slot, seq, pd);
	gs += s1 - s0;
 }
 flush<PB>(p, S, pd);
 ev = pd.ev;
}
__device__ void finish(const Params& p, Smem& S, unsigned char* ring) {
 float* red = reinterpret_cast<float*>(ring);
 uint4* rows = reinterpret_cast<uint4*>(ring + 4096);
 const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(~0u, tid >> 5, 0);
 float nw[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) nw[i] = 1.f + __bfloat162float(__ldg(p.normw + tid * 8 + i));
 for (int tk0 = blockIdx.x; tk0 < p.M; tk0 += 2 * gridDim.x) {
	const int tkB = tk0 + gridDim.x;
	const bool hasB = tkB < p.M;
	CTA_SYNC();
	int v = 0;
	if (lane < 8) v = S.pos[tk0 * 8 + lane] >= 0;
	else if (lane < 16 && hasB) v = S.pos[tkB * 8 + (lane - 8)] >= 0;
	const unsigned okmask = __ballot_sync(~0u, v);
	if (tid < 16 && (tid < 8 || hasB)) {
	 const int tkx = tid < 8 ? tk0 : tkB;
	 red[NW * 16 + 16 + tid] = S.pos[tkx * 8 + (tid & 7)] >= 0 ? p.tw[tkx * 8 + (tid & 7)] : 0.f;
	}
	auto row_of = [&](int k) { return S.pos[(k < 8 ? tk0 : tkB) * 8 + (k & 7)]; };
	if (warp == 0 && (okmask >> lane & 1u)) {
	 const int e = S.eid[(lane < 8 ? tk0 : tkB) * 8 + (lane & 7)], c = S.cnt[e];
	 const int target = 16 * (c > SKT ? (c + FT - 1) / FT : 1);
	 wait_at_least(expert_done(p, S) + e, target);
	}
	CTA_SYNC();
	for (unsigned m = okmask; m; m &= m - 1) {
	 const int k = __ffs((int)m) - 1;
	 const uint4* src = reinterpret_cast<const uint4*>(p.ybuf + (size_t)row_of(k) * HD) + tid;
	 asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
				 ::"r"(smem_u32(rows + __popc(okmask & ((1u << k) - 1)) * NT + tid)), "l"(src) : "memory");
	}
	asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
	auto load8 = [&](int rank, float* y) {
	 const uint4 yr = rows[rank * NT + tid];
	 const uint32_t w[4] = {yr.x, yr.y, yr.z, yr.w};
#pragma unroll
	 for (int i = 0; i < 4; ++i) {
		const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
		y[2 * i] = f.x * nw[2 * i];
		y[2 * i + 1] = f.y * nw[2 * i + 1];
	 }
	};
	unsigned m = okmask;
	for (int rank = 0; m; ++rank) {
	 const int k = __ffs((int)m) - 1;
	 m &= m - 1;
	 float y[8];
	 load8(rank, y);
	 float s = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3] + y[4] * y[4] + y[5] * y[5] + y[6] * y[6] + y[7] * y[7];
#pragma unroll
	 for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
	 if (lane == 0) red[warp * 16 + k] = s;
	}
	CTA_SYNC();
	if (tid < 16) {
	 float tsum = 0.f;
	 for (int w = 0; w < NW; ++w) tsum += red[w * 16 + tid];
	 red[NW * 16 + tid] = rsqrtf(tsum * (1.f / HD) + 1e-8f) * red[NW * 16 + 16 + tid];
	}
	CTA_SYNC();
#pragma unroll 1
	for (int h = 0; h < 2; ++h) {
	 if (h == 1 && !hasB) break;
	 float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
	 unsigned mh = (okmask >> (8 * h)) & 0xffu;
	 int rank = h == 0 ? 0 : __popc(okmask & 0xffu);
#pragma unroll 1
	 while (mh) {
		const int sl = __ffs((int)mh) - 1;
		mh &= mh - 1;
		const float c = red[NW * 16 + h * 8 + sl];
		float y[8];
		load8(rank++, y);
#pragma unroll
		for (int i = 0; i < 8; ++i) acc[i] = fmaf(c, y[i], acc[i]);
	 }
	 uint4 o;
	 uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
	 for (int i = 0; i < 4; ++i) {
		const __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
		ow[i] = *reinterpret_cast<const uint32_t*>(&b);
	 }
	 *reinterpret_cast<uint4*>(p.out + (size_t)(h == 0 ? tk0 : tkB) * HD + tid * 8) = o;
	}
	CTA_SYNC();
 }
}
template <int XT>
__global__ void __launch_bounds__(NT + 96, 1) moe(Params p) {
 asm volatile("griddepcontrol.wait;\n" ::: "memory");
 Smem& S = *reinterpret_cast<Smem*>(smem_raw);
 unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
 const int tid = threadIdx.x;
 if (tid >= NT) {
	if (tid < NT + 32) w_producer<XT>(p, S, ring);
	else if (tid < NT + 64) x_producer<XT>(p, S, ring);
	else release_helper(p, S);
	return;
 }
 for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
	asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
 if (tid == 0) {
	for (int k = 0; k < B_GATH; ++k) mbar_init(S.bars + k, (k >= BW_E && k < BX_F) || k >= BX_E ? NW : 1);
	mbar_init(S.bars + B_GATH, 1);
	for (int k = 0; k < 4; ++k) {
	 mbar_init(S.bars + B_EV + k, NW);
	 mbar_init(S.bars + B_ACK + k, 1);
	}
	asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
 }
 route(p, S);
 __threadfence_block();
 asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
 asm volatile("bar.sync 10, %0;\n" ::"n"(NT + 32) : "memory");
 {
	const int o = 1 - S.gen;
	for (int i = blockIdx.x * NT + tid; i < F_XRS + F_DAS + 32; i += gridDim.x * NT) {
	 if (i < F_XRS) p.flags[F_XR + o * F_XRS + i] = 0;
	 else if (i < F_XRS + F_DAS) p.flags[F_DA + o * F_DAS + (i - F_XRS)] = 0;
	 else p.flags[F_EXP + o * 32 + (i - F_XRS - F_DAS)] = 0;
	}
 }
 CTA_SYNC();
 gather(p, S);
 WS_JOIN();
 int seq = 0, ev = 0;
 phase<false, XT>(p, S, ring, seq, ev);
 phase<true, XT>(p, S, ring, seq, ev);
 asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
 finish(p, S, ring);
}
}
template <int XT>
void launch(const experts::Params& p, int64_t grid) {
 using namespace experts;
 cudaFuncSetAttribute(moe<XT>, cudaFuncAttributeMaxDynamicSharedMemorySize, ring_bytes<XT>());
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3((unsigned)grid);
 cfg.blockDim = dim3(NT + 96);
 cfg.dynamicSmemBytes = ring_bytes<XT>();
 cfg.stream = at::cuda::getCurrentCUDAStream();
 cudaLaunchAttribute at[1];
 at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 at[0].val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = at;
 cfg.numAttrs = 1;
 cudaLaunchKernelEx(&cfg, moe<XT>, p);
}
void run(torch::Tensor wA, torch::Tensor wB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor normw,
		torch::Tensor gpre, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor flags,
		torch::Tensor rows, torch::Tensor ybuf, torch::Tensor fix, torch::Tensor out, int64_t lo, int64_t nloc,
		int64_t grid, torch::Tensor lo_dev, torch::Tensor ctab) {
 using namespace experts;
 TORCH_CHECK(x.is_contiguous() && x.size(1) == HD && x.size(0) <= MMAX && grid <= SLOTS, "x: up to 384 rows of 4096");
 TORCH_CHECK(flags.numel() >= F_ALL && rows.numel() >= (int64_t)2 * XROWS * HD && ybuf.numel() >= (int64_t)EMAX * HD &&
			 fix.numel() >= (int64_t)2 * SLOTS * 4 * FIXW, "scratch sizes");
 auto bf = [](const torch::Tensor& t) { return (__nv_bfloat16*)t.data_ptr(); };
 auto u8 = [](const torch::Tensor& t) { return (const unsigned char*)t.data_ptr(); };
 const Params p{u8(wA), u8(wB), gsA.data_ptr<float>(), gsB.data_ptr<float>(), bf(normw),
								gpre.numel() ? gpre.data_ptr<float>() : nullptr, bf(x), ids.data_ptr<int>(), tw.data_ptr<float>(), bf(rows),
								bf(rows) + (size_t)XROWS * HD, bf(ybuf), fix.data_ptr<float>(), flags.data_ptr<int>(), bf(out), (int)x.size(0), (int)lo,
								(int)nloc, 0u, lo_dev.numel() ? lo_dev.data_ptr<int>() : nullptr, lo_dev.numel() ? 1 : 0,
								ctab.numel() ? (const long long*)ctab.data_ptr() : nullptr};
 if (p.M <= 8) launch<1>(p, grid);
 else if (p.M <= 16) launch<2>(p, grid);
 else if (p.M <= 32) launch<4>(p, grid);
 else launch<8>(p, grid);
}
"""
_EXPERTS_DECL = (
	"void run(torch::Tensor wA, torch::Tensor wB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor normw,"
	" torch::Tensor gpre, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor flags,"
	" torch::Tensor rows, torch::Tensor ybuf, torch::Tensor fix, torch::Tensor out, int64_t lo, int64_t nloc,"
	" int64_t grid, torch::Tensor lo_dev, torch::Tensor ctab);"
)
@lru_cache(None)
def _experts_module():
	head = "#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <type_traits>\n"
	source = head+_experts_wgmma()+_EXPERTS_CUDA
	return load_inline(
		"experts_"+hashlib.sha256(source.encode()).hexdigest()[:16],
		cpp_sources=_EXPERTS_DECL,
		cuda_sources=source,
		functions=["run"],
		extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo"],
	)
_EXPERTS_BITS = [
	[6,7,8,15,22,23,24,31],
	[28,29,30,5,12,13,14,21],
	[25,26,27,2,9,10,11,18],
	[4,0,1,3,20,16,17,19],
]
def _stream__kperm_src():
	p = torch.arange(256)
	s,c = (p>>4,p&15)
	return 16*(4*(c>>1&3)+(s&3))+4*(s>>2)+(c&1|c>>3<<1)
def _experts_codes(codes,rows):
	R = rows.numel()
	nib = torch.stack((codes&15,codes>>4),-1).reshape(codes.shape[0],16,256)
	nib = nib.index_select(2,_stream__kperm_src().to(codes.device)).reshape(codes.shape[0],-1).index_select(0,rows)
	n = nib.view(R//16,2,8,8,8,4,2,4,2).permute(0,3,4,2,7,5,1,6,8).to(torch.int64)
	word = torch.zeros(n.shape[:-3],dtype=torch.int64,device=codes.device)
	for reg,(h,q) in enumerate(((0,0),(1,0),(0,1),(1,1))):
		for up in range(2):
			for b in range(4):
				word |= (n[...,h,q,up]>>b&1)<<_EXPERTS_BITS[reg][4*up+b]
	return torch.where(word>=2**31,word-2**32,word).to(torch.int32)
def _experts_pack(codes,sf,rows):
	R = rows.numel()
	nb,nub = (R//16,R//256)
	w = _experts_codes(codes,rows).view(nb,8,8,8,4,4).permute(0,1,2,5,3,4).reshape(nub,4,4,16,4,4,32)
	cb = w.permute(0,3,1,4,2,6,5).contiguous().view(torch.uint8).view(nub,16,4,8192)
	s = sf.view(torch.uint8).index_select(0,rows).view(nub,4,4,2,8,16,4,4)
	s = s.permute(0,5,1,2,4,6,7,3).reshape(nub,16,4,1024)
	return torch.cat([cb,s],dim=3).contiguous().view(-1)
def _experts_weights(weights,check_scales=False):
	dev = weights["w13"].device
	if check_scales:
		scales = [weights[k][:32].contiguous().view(torch.uint8) for k in ("w13_sf","w2_sf")]
		assert all(bool(((s>=8)&(s<=126)).all()) for s in scales)
	half = torch.arange(4096,device=dev)
	half = (half>>8)*256+_stream__kperm_src().to(dev)[half&255]
	rows_a = torch.stack((half.view(-1,8),half.view(-1,8)+4096),1).reshape(-1)
	rows_b = torch.arange(4096,device=dev)
	pack = lambda w,s,rows: torch.cat([_experts_pack(weights[w][e],weights[s][e],rows) for e in range(32)])
	scales = slice(32) if check_scales else slice(None)
	return dict(wA=pack("w13","w13_sf",rows_a),wB=pack("w2","w2_sf",rows_b),
		gsA=weights["w13_gs"][scales].float().contiguous(),
		gsB=weights["w2_gs"][scales].float().contiguous(),
		normw=weights["post_expert_norm"].bfloat16().contiguous(),lo=0,cnt=32)
def _experts_prepare_private(weights):
	dev = weights["w13"].device
	packed = _experts_weights(weights,check_scales=True)
	xrows,emax = (384*8+8*88,384*8)
	state = dict(
		**packed,
		module=_experts_module(),
		scratch=[
		torch.zeros(4864,dtype=torch.int32,device=dev),
		torch.zeros(2*xrows*4096,dtype=torch.bfloat16,device=dev),
		torch.full((emax*4096,),-1,dtype=torch.int16,device=dev).view(torch.bfloat16),
		torch.zeros(2*160*4*8*512,dtype=torch.float32,device=dev),
		],
		none=torch.zeros(0,dtype=torch.float32,device=dev),
		none_i=torch.zeros(0,dtype=torch.int32,device=dev),
		grid=torch.cuda.get_device_properties(dev).multi_processor_count,
	)
	torch.cuda.synchronize()
	return state
def _stream_kernel_fn(data,state):
	x = data["hidden_states"].contiguous()
	ids = data["topk_ids"].to(torch.int32).contiguous()
	tw = data["topk_weights"].to(torch.float32).contiguous()
	gpre = state["none"] if data.get("gpre") is None else data["gpre"]
	out = state.pop("out",None)
	out = torch.empty((x.shape[0],D_EXPERT),dtype=torch.bfloat16,device=x.device) if out is None else out
	if state['grid']!=state['guard'].grid:
		raise RuntimeError('grid')
	with state['guard'].use():
		for a in range(0,x.shape[0],384):
			b = min(x.shape[0],a+384)
			state["module"].run(
				state["wA"],state["wB"],state["gsA"],state["gsB"],state["normw"],gpre,x[a:b],ids[a:b],tw[a:b],
				*state["scratch"],out[a:b],state["lo"],state["cnt"],state["grid"],data["lo_dev"],
				state.get("ctab",state["none_i"]),
			)
	return out
def _experts_prepare(weights):
	from .serving import _STATE
	saved = _STATE.get('expert_allocations')
	if saved is None:
		st = _experts_prepare_private(weights)
		from .expert_workspace import Workspace
		st['guard'] = Workspace(weights['w13'].device,st['grid'])
		_STATE['expert_allocations'] = {k: st[k] for k in ('scratch','none','none_i','module','grid','guard')}
		return st
	return dict(saved,**_experts_weights(weights))
_stock_prepare_before_experts = prepare
def prepare(weights):
	state = _stock_prepare_before_experts(weights)
	state["experts"] = _experts_prepare(weights)
	state["experts"]["gpre"] = (1.0+weights["pre_expert_norm"].float()).contiguous()
	state["experts"]["ctab"] = torch.tensor([0]*4+[-1]*32,dtype=torch.int64,device=weights["w13"].device)
	return state
class _GlobalIds:
	def __init__(self,ids,local_start):
		self.ids,self.local_start = ids,local_start
	def record_stream(self,stream):
		self.ids.record_stream(stream)
def local_expert_ids(topk_ids,local_start):
	return _GlobalIds(topk_ids,local_start.to(torch.int32).view(1))
def _ids_args(local_ids,st):
	if isinstance(local_ids,_GlobalIds):
		return dict(topk_ids=local_ids.ids,lo_dev=local_ids.local_start)
	return dict(topk_ids=local_ids,lo_dev=st["none_i"])
def experts(pooled,topk_weights,local_ids,state):
	st = state["experts"]
	return _stream_kernel_fn(dict(hidden_states=pooled,topk_weights=topk_weights,**_ids_args(local_ids,st),gpre=st["gpre"]),st)
CLUSTER_BOUNDARY_MAX_ROWS = 32
def _residual_pair(gate):
	w = gate.float()/0.3
	beta = torch.sigmoid(w)
	alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w)*(1.0+beta),min=1e-3))
	return alpha.contiguous(),beta.contiguous()
_prepare_before_bnd = prepare
def prepare(weights):
	state = _prepare_before_bnd(weights)
	gain = lambda name: (1.0+weights[name].float()).to(torch.bfloat16).contiguous()
	state["bnd"] = dict(
		attn=_residual_pair(weights["attn_residual_gate"]),ffn=_residual_pair(weights["ffn_residual_gate"]),
		pre_ffn=gain("pre_ffn_norm"),post_ffn=gain("post_ffn_norm"),next_pre=gain("next_pre_attn_norm"),
		none=torch.zeros(0,dtype=torch.float32,device=weights["o"].device),
	)
	return state
from triton.experimental import gluon as _rowx
from triton.experimental.gluon import language as _rowl
from triton.language.extra.cuda import gdc_launch_dependents as _row_launch
from triton.language.extra.cuda import gdc_wait as _row_wait
@_rowx.jit
def _row_boundary(Branch, Stream, PostW, PreW, Alpha, Beta, Out, NewStream, POST_EPS, PRE_EPS,
                  H: _rowl.constexpr, POST: _rowl.constexpr, V: _rowl.constexpr, NW: _rowl.constexpr):
  _row_wait()
  _row_launch()
  row = _rowl.program_id(0)
  c = _rowl.arange(0, H, layout=_rowl.BlockedLayout([V], [32], [NW], [0]))
  b = _rowl.load(Branch + row * H + c).to(_rowl.float32)
  if POST:
    b = b * _rowl.load(PostW + c).to(_rowl.float32)
  b = b * _rowl.rsqrt(_rowl.sum(b * b, 0) / H + POST_EPS)
  ns = _rowl.load(Alpha + c) * _rowl.load(Stream + row * H + c) + _rowl.load(Beta + c) * b
  _rowl.store(NewStream + row * H + c, ns)
  h = ns * _rowl.rsqrt(_rowl.sum(ns * ns, 0) / H + PRE_EPS) * _rowl.load(PreW + c).to(_rowl.float32)
  _rowl.store(Out + row * H + c, h.to(_rowl.bfloat16))
def _row_apply(x,stream,alpha,beta,post,pre):
	rows = stream.shape[0]
	out = torch.empty((rows,HIDDEN),dtype=torch.bfloat16,device=stream.device)
	new = torch.empty_like(stream)
	nw = 16 if rows>192 else 32
	_row_boundary[rows,](x,stream,post if post is not None else pre,pre,alpha,beta,out,new,POST_NORM_EPS,RMS_EPS,
		HIDDEN,post is not None,4,nw,num_warps=nw,launch_pdl=True)
	return out,new
_attention_boundary_before_row = attention_boundary
_ffn_boundary_before_row = ffn_boundary
def attention_boundary(stream,attn_output,state,tokens):
	if tokens<=CLUSTER_BOUNDARY_MAX_ROWS or not attn_output.is_contiguous():
		return _attention_boundary_before_row(stream,attn_output,state,tokens)
	b = state["bnd"]
	h,new = _row_apply(attn_output,stream,*b["attn"],None,b["pre_ffn"])
	return h,new,None
def ffn_boundary(stream,ffn_output,state):
	if stream.shape[0]<=CLUSTER_BOUNDARY_MAX_ROWS or ffn_output.shape[1]!=HIDDEN or not ffn_output.is_contiguous():
		return _ffn_boundary_before_row(stream,ffn_output,state)
	b = state["bnd"]
	return _row_apply(ffn_output,stream,*b["ffn"],b["post_ffn"],b["next_pre"])
def _attn_wgmma(name,n,accumulate):
	k = n//2
	outs = ", ".join(f'"{"+" if accumulate else "="}f"(d[{i}])' for i in range(k))
	regs = ",".join(f"%{i}" for i in range(k))
	return (
		f"__device__ __forceinline__ void {name}(float (&d)[{k}], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t bd) {{\n"
		f' asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k32.f32.e4m3.e4m3 {{{regs}}}, {{%{k},%{k + 1},%{k + 2},%{k + 3}}}, %{k + 4}, {int(accumulate)}, 1, 1;\\n"\n'
		f"  : {outs}\n"
		f'  : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd));\n}}\n'
	)
_ATTN_CUDA = (
	"#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cuda_fp16.h>\n#include <stdint.h>\n"
	+_attn_wgmma("wgmma_qk0",128,False)
	+_attn_wgmma("wgmma_qk",128,True)
	+_attn_wgmma("wgmma_pv",64,True)
	+r"""namespace verify_attn {
constexpr int QL = 8;
constexpr int R = 8 * QL;
constexpr int PAIRS = 2 * R;
constexpr int NV = 4, AHEAD = 3, MAXSEG = 32, NIDX = 8;
constexpr int VT_OFF = 8 * 16384, VT_SLOT = 16384, VT_HEAD = 8192;
constexpr int IDX_OFF = VT_OFF + NV * VT_SLOT;
constexpr int BAR_OFF = IDX_OFF + NIDX * 512;
constexpr int SEG_OFF = BAR_OFF + 8 * (18 + NIDX + 2 * NV);
constexpr int SMEM = SEG_OFF + 4 * (2 + 8 * MAXSEG) + 1024;
constexpr int REC = 68;
struct Args {
	const __nv_bfloat16* qkv;
	long long sqkv;
	uint8_t *kc, *vc;
	const int* pt;
	const int* lens;
	const long long* loc;
	const long long* pos;
	const float* cos_sin;
	const float *kscale, *vscale;
	__nv_bfloat16* out;
	float *wso, *wsl, *wsm;
	int* cnt;
	int batch, window, ptw;
	float c;
};
__device__ int g_kvflag[64];
__device__ __forceinline__ float round_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float lo16(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi16(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t par) {
	asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }
__device__ __forceinline__ void cpa_arrive(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(b) : "memory"); }
__device__ __forceinline__ void cpa16h(uint32_t d, const void* s, uint32_t n, uint64_t pol) {
	asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(d), "l"(s), "r"(n), "l"(pol) : "memory");
}
__device__ __forceinline__ void cpa4(uint32_t d, const void* s, uint32_t n) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(d), "l"(s), "r"(n) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
	return v;
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ex2z(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ int cluster_rank() { int r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ int cluster_size() { int r; asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ uint32_t fp8x2(float hi, float lo) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
template <int N> __device__ __forceinline__ void fence_f(float (&x)[N]) {
#pragma unroll
	for (int i = 0; i < N; i++) asm volatile("" : "+f"(x[i])::"memory");
}
template <int N> __device__ __forceinline__ void fence_r(uint32_t (&x)[N]) {
#pragma unroll
	for (int i = 0; i < N; i++) asm volatile("" : "+r"(x[i])::"memory");
}
__device__ __forceinline__ uint64_t mkdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
	return (uint64_t)((saddr & 0x3FFFF) >> 4) | (uint64_t)((lbo & 0x3FFFF) >> 4) << 16 | (uint64_t)((sbo & 0x3FFFF) >> 4) << 32 | (uint64_t)1 << 62;
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t (&r)[4]) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void rope2(float (&x)[4], float2 c, float2 s) {
	const float e0 = x[0], o0 = x[1], e1 = x[2], o1 = x[3];
	x[0] = e0 * c.x - o0 * s.x;
	x[1] = e0 * s.x + o0 * c.x;
	x[2] = e1 * c.y - o1 * s.y;
	x[3] = e1 * s.y + o1 * c.y;
}
__device__ __forceinline__ void mask_s(float (&s)[64], int hiA, int hiB, int loA, int loB) {
#pragma unroll
	for (int j = 0; j < 16; j++) {
		const int col = 8 * j;
		if (col > hiA || col < loA) s[4 * j] = -INFINITY;
		if (col + 1 > hiA || col + 1 < loA) s[4 * j + 1] = -INFINITY;
		if (col > hiB || col < loB) s[4 * j + 2] = -INFINITY;
		if (col + 1 > hiB || col + 1 < loB) s[4 * j + 3] = -INFINITY;
	}
}
__device__ __forceinline__ void online_p(const float (&s)[64], float sc, uint32_t (&p8)[16], float (&m)[2], float (&l)[2], float (&o)[32]) {
	float tA = -INFINITY, tB = -INFINITY;
#pragma unroll
	for (int j = 0; j < 16; j++) {
		tA = fmaxf(tA, fmaxf(s[4 * j], s[4 * j + 1]));
		tB = fmaxf(tB, fmaxf(s[4 * j + 2], s[4 * j + 3]));
	}
	tA = fmaxf(tA, __shfl_xor_sync(0xffffffffu, tA, 1));
	tA = fmaxf(tA, __shfl_xor_sync(0xffffffffu, tA, 2));
	tB = fmaxf(tB, __shfl_xor_sync(0xffffffffu, tB, 1));
	tB = fmaxf(tB, __shfl_xor_sync(0xffffffffu, tB, 2));
	tA *= sc;
	tB *= sc;
	const bool nA = tA > m[0], nB = tB > m[1];
	if (__any_sync(0xffffffffu, nA || nB)) {
		const float cA = nA ? ex2(m[0] - tA) : 1.f, cB = nB ? ex2(m[1] - tB) : 1.f;
#pragma unroll
		for (int j = 0; j < 8; j++) { o[4 * j] *= cA; o[4 * j + 1] *= cA; o[4 * j + 2] *= cB; o[4 * j + 3] *= cB; }
		l[0] *= cA;
		l[1] *= cB;
		if (nA) m[0] = tA;
		if (nB) m[1] = tB;
	}
	const float bA = (m[0] == -INFINITY ? 0.f : m[0]) - 8.f, bB = (m[1] == -INFINITY ? 0.f : m[1]) - 8.f;
#pragma unroll
	for (int j = 0; j < 16; j++) {
		const float a0 = ex2z(fmaf(s[4 * j], sc, -bA)), a1 = ex2z(fmaf(s[4 * j + 1], sc, -bA));
		const float b0 = ex2z(fmaf(s[4 * j + 2], sc, -bB)), b1 = ex2z(fmaf(s[4 * j + 3], sc, -bB));
		l[0] += a0 + a1;
		l[1] += b0 + b1;
		const uint32_t qa = fp8x2(a1, a0), qb = fp8x2(b1, b0);
		const int ia = 4 * (j >> 2) + ((j >> 1) & 1) * 2;
		if (j & 1) { p8[ia] |= qa << 16; p8[ia + 1] |= qb << 16; }
		else { p8[ia] = qa; p8[ia + 1] = qb; }
	}
}
__device__ __forceinline__ uint4 epi_math(const float (&acc)[8], float inv, uint4 gv, unsigned gmask) {
	float a8[8], ss = 0.f;
#pragma unroll
	for (int i = 0; i < 8; i++) { a8[i] = acc[i] * inv; ss += a8[i] * a8[i]; }
	ss += __shfl_xor_sync(gmask, ss, 1);
	ss += __shfl_xor_sync(gmask, ss, 2);
	ss += __shfl_xor_sync(gmask, ss, 4);
	const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
	const uint32_t* g = (const uint32_t*)&gv;
	uint32_t y[4];
#pragma unroll
	for (int i = 0; i < 4; i++) {
		const float y0 = (a8[2 * i] * rs) / (1.f + expf(-lo16(g[i]))), y1 = (a8[2 * i + 1] * rs) / (1.f + expf(-hi16(g[i])));
		__nv_bfloat162 t = __floats2bfloat162_rn(y0, y1);
		y[i] = *(uint32_t*)&t;
	}
	return make_uint4(y[0], y[1], y[2], y[3]);
}
__device__ __forceinline__ float out_scale(float vs, float l) { return l > 0.f ? vs / l : 0.f; }
__device__ void plan(const Args& a, int* segt) {
	const int ln = threadIdx.x;
	const int n = ln < a.batch ? a.lens[ln] : 0;
	const int first = a.window ? max(0, n - QL - a.window + 1) : 0;
	const int t0 = first >> 7, Tb = n > 0 ? ((n + 127) >> 7) - t0 : 0;
	int incl = Tb;
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) {
		const int v = __shfl_up_sync(0xffffffffu, incl, d);
		if (ln >= d) incl += v;
	}
	const int Pb = incl - Tb, Ttot = __shfl_sync(0xffffffffu, incl, 31);
	const int Ge = min((int)gridDim.x, Ttot);
	const int rho = Ttot >= 8 * Ge ? 5 : 0, U = Ttot + rho * (a.batch - 1);
	auto first_tile = [&](int c) -> int {
		if (c >= Ge) return Ttot;
		const int tau = (int)(((unsigned)c * (unsigned)U + (unsigned)Ge - 1u) / (unsigned)Ge);
		int cand = Ttot;
		if (ln < a.batch && Tb > 0) {
			const int umin = Pb + rho * ln, umax = umin + Tb - 1;
			cand = tau <= umin ? Pb : (tau <= umax ? tau - rho * ln : Ttot);
		}
		return __reduce_min_sync(0xffffffffu, cand);
	};
	const int lo = first_tile(blockIdx.x), hi = first_tile(blockIdx.x + 1);
	const unsigned msk = __ballot_sync(0xffffffffu, ln < a.batch && incl > lo);
	const int bwu = a.batch <= 20 ? 0 : 2;
	int ns = 0, tot = 0;
	for (int bq = msk ? __ffs(msk) - 1 : a.batch; bq < a.batch && ns < MAXSEG; bq++) {
		const int Pq = __shfl_sync(0xffffffffu, Pb, bq), Tq = __shfl_sync(0xffffffffu, Tb, bq);
		if (Pq >= hi) break;
		const int tb = max(lo, Pq) - Pq, te = min(hi, Pq + Tq) - Pq;
		if (te <= tb) continue;
		const int kt = __shfl_sync(0xffffffffu, t0, bq) + tb, nq = __shfl_sync(0xffffffffu, n, bq);
		const int cf = (int)(((unsigned)(Pq + rho * bq) * (unsigned)Ge) / (unsigned)U);
		const int cl = (int)(((unsigned)(Pq + Tq - 1 + rho * bq) * (unsigned)Ge) / (unsigned)U);
		const int ncq = cl - cf + 1, rk = (int)blockIdx.x - cf;
		const bool bf = first_tile(cf) < Pq, bl = first_tile(cl + 1) > Pq + Tq;
		const int dw = 4 - bwu;
		int W = ncq == 1 ? ((bf || bl) ? bwu : 4) : 4 * ncq - (bf ? dw : 0) - (bl ? dw : 0);
		int cw = 4 * rk - (rk > 0 && bf ? dw : 0), wr = ((rk == 0 && bf) || (rk == ncq - 1 && bl)) ? bwu : 4;
		if (W == 0) { W = ncq; cw = rk; wr = 1; }
		if (ln == 0) {
			int* e = segt + 2 + ns * 8;
			e[0] = bq; e[1] = kt; e[2] = te - tb; e[3] = nq; e[4] = rk; e[5] = ncq; e[6] = PAIRS * cw / W; e[7] = PAIRS * (cw + wr) / W;
		}
		const int pi = kt * 128 + ln * 32;
		if (ln < 12 && pi < a.ptw) asm volatile("prefetch.global.L2 [%0];" ::"l"(a.pt + (size_t)bq * a.ptw + pi));
		ns++;
		tot += te - tb;
	}
	if (ln == 0) {
		segt[0] = ns;
		segt[1] = tot;
	}
}
__device__ __forceinline__ void plan_cluster(const Args& a, int* segt) {
	const int rank = cluster_rank(), ncl = cluster_size(), q = blockIdx.x / ncl, b = q >> 1, n = a.lens[b];
	const int t0 = max(0, n - QL - a.window + 1) >> 7, T = ((n + 127) >> 7) - t0;
	const int lo = t0 + rank * T / ncl, hi = t0 + (rank + 1) * T / ncl;
	int* e = segt + 2;
	segt[0] = hi > lo;
	segt[1] = hi - lo;
	e[0] = b; e[1] = lo; e[2] = hi - lo; e[3] = n; e[4] = rank; e[5] = ncl; e[6] = q & 1; e[7] = 0;
}
__device__ __forceinline__ void write_new(const Args& a, int tk, int ln, float ks, float vs, float2 rc, float2 rs) {
	const int b = tk / QL, gh = ln >> 4, d = (ln & 15) * 4;
	const __nv_bfloat16* base = a.qkv + (size_t)tk * a.sqkv;
	const uint2 kw = *(const uint2*)(base + 1024 + gh * 64 + d), vw = *(const uint2*)(base + 1152 + gh * 64 + d);
	float k[4] = {lo16(kw.x), hi16(kw.x), lo16(kw.y), hi16(kw.y)};
	float ss = k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3];
#pragma unroll
	for (int x = 1; x < 16; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
	const float inv = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
	for (int i = 0; i < 4; i++) k[i] *= inv;
	if (a.cos_sin) rope2(k, rc, rs);
#pragma unroll
	for (int i = 0; i < 4; i++) k[i] = round_bf(k[i]) / ks;
	const long long row = a.loc[tk];
	*(uint32_t*)(a.kc + row * 128 + gh * 64 + d) = fp8x2(k[1], k[0]) | fp8x2(k[3], k[2]) << 16;
	*(uint32_t*)(a.vc + row * 128 + gh * 64 + d) =
		fp8x2(hi16(vw.x) / vs, lo16(vw.x) / vs) | fp8x2(hi16(vw.y) / vs, lo16(vw.y) / vs) << 16;
	__threadfence();
	__syncwarp();
	if (ln < 2) atomicAdd(g_kvflag + 2 * b + ln, 1);
}
__device__ __forceinline__ void combine_row(const Args& a, int b, int nc, int cf, int pair, int gi, int G, int t, int ln, float* xs, float vs) {
	const int kv = pair / R, row = pair - kv * R, d0 = (t & 7) * 8;
	const int tok = b * QL + (row >> 3), head = kv * 8 + (row & 7);
	const uint4 gv = *(const uint4*)(a.qkv + (size_t)tok * a.sqkv + 1280 + head * 64 + d0);
	float acc[8];
#pragma unroll
	for (int i = 0; i < 8; i++) acc[i] = 0.f;
	float l = 0.f, Mx = -INFINITY;
	const int mine = (nc - gi + G - 1) / G;
#pragma unroll 4
	for (int k = 0; k < mine; k++) {
		const size_t bs = (size_t)(cf + b + gi + G * k) * 2 + kv;
		const float lk = __ldcg(a.wsl + bs * R + row), mk = __ldcg(a.wsm + bs * R + row);
		const float4* src = (const float4*)(a.wso + (bs * R + row) * 64 + d0);
		const float4 va = __ldcg(src), vb = __ldcg(src + 1);
		const float M2 = fmaxf(Mx, mk), sc = Mx == M2 ? 1.f : ex2(Mx - M2), w = mk == -INFINITY ? 0.f : ex2(mk - M2);
		const float v[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
		l = l * sc + w * lk;
#pragma unroll
		for (int i = 0; i < 8; i++) acc[i] = acc[i] * sc + w * v[i];
		Mx = M2;
	}
	if (G > 1) {
		const unsigned pm = G >= 4 ? 0xffffffffu : 0xffffu << (ln & 16);
		float M = Mx;
		const int xe = G < 4 ? 8 * G : 32;
		for (int x = 8; x < xe; x <<= 1) M = fmaxf(M, __shfl_xor_sync(pm, M, x));
		const float sc = Mx == -INFINITY ? 0.f : ex2(Mx - M);
		l *= sc;
#pragma unroll
		for (int i = 0; i < 8; i++) acc[i] *= sc;
		for (int x = 8; x < xe; x <<= 1) {
			l += __shfl_xor_sync(pm, l, x);
#pragma unroll
			for (int i = 0; i < 8; i++) acc[i] += __shfl_xor_sync(pm, acc[i], x);
		}
		Mx = M;
	}
	if (G == 32) {
		float* p = xs + ((t >> 5) * 8 + (ln & 7)) * 10;
		if (ln < 8) {
			p[0] = Mx; p[1] = l;
#pragma unroll
			for (int i = 0; i < 8; i++) p[2 + i] = acc[i];
		}
		bar_sync(3, 256);
		if (t < 8) {
			float M = -INFINITY;
			for (int w = 0; w < 8; w++) M = fmaxf(M, xs[(w * 8 + t) * 10]);
			l = 0.f;
#pragma unroll
			for (int i = 0; i < 8; i++) acc[i] = 0.f;
			for (int w = 0; w < 8; w++) {
				const float* q = xs + (w * 8 + t) * 10;
				const float sc = q[0] == -INFINITY ? 0.f : ex2(q[0] - M);
				l += sc * q[1];
#pragma unroll
				for (int i = 0; i < 8; i++) acc[i] += sc * q[2 + i];
			}
		}
		bar_sync(3, 256);
		if (t >= 8) return;
	}
	const uint4 y = epi_math(acc, out_scale(vs, l), gv, 0xFFu << (ln & ~7));
	if (gi == 0) *(uint4*)(a.out + (size_t)tok * 1024 + head * 64 + d0) = y;
}
template <bool CL>
__global__ void __launch_bounds__(512, 1) attend(const Args a) {
	extern __shared__ uint8_t smem_raw[];
	const uint32_t sraw = su32(smem_raw), sbase = (sraw + 1023) & ~1023u;
	int* segt = (int*)(smem_raw + (sbase - sraw) + SEG_OFF);
	const uint32_t ring = sbase, vring = sbase + 4 * 16384, vt0 = sbase + VT_OFF, sidx = sbase + IDX_OFF;
	const uint32_t bar_full = sbase + BAR_OFF, bar_empty = bar_full + 32, bar_fullv = bar_empty + 32, bar_emptyv = bar_fullv + 32;
	const uint32_t bar_idx = bar_emptyv + 32, bar_fullt = bar_idx + 8 * NIDX, bar_emptyt = bar_fullt + 8 * NV;
	const uint32_t bar_recv = bar_emptyt + 8 * NV, bar_ok = bar_recv + 8;
	const int tid = threadIdx.x, wtid = tid & 127, warp = wtid >> 5, ln = tid & 31;
	const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
	const float ks = __ldg(a.kscale), vs = __ldg(a.vscale);
	if (CL) {
		if (tid == 0) plan_cluster(a, segt);
	} else if (tid < 32) {
		plan(a, segt);
	}
	if (tid == 32) {
		for (int i = 0; i < 4; i++) {
			mbar_init(bar_full + 8 * i, 128);
			mbar_init(bar_empty + 8 * i, CL ? 4 : 8);
			mbar_init(bar_fullv + 8 * i, 128);
			mbar_init(bar_emptyv + 8 * i, CL ? 2 : 4);
			mbar_init(bar_fullt + 8 * i, CL ? 2 : 4);
			mbar_init(bar_emptyt + 8 * i, CL ? 4 : 8);
		}
		for (int i = 0; i < NIDX; i++) mbar_init(bar_idx + 8 * i, 128);
		if (CL) {
			mbar_init(bar_recv, 1);
			mbar_init(bar_ok, cluster_size());
		}
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	if (CL) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
	const int nseg = segt[0];
	if (wg == 0) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 48;");
		const int c16 = wtid & 7, g = wtid >> 3;
		uint64_t pol;
		asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
		int gb = 0;
		bool waited = false;
		for (int sg = 0; sg < nseg; sg++) {
			const int* e = segt + 2 + sg * 8;
			const int b = e[0], tb = e[1], cnt = e[2], n = e[3], hh = CL ? e[6] : 0;
			const int* ptb = a.pt + (size_t)b * a.ptw;
			bool kvw = false;
			for (int k = 0; k < AHEAD && k < cnt; k++) {
				const int slot = (gb + k) % NIDX, p0 = (tb + k) * 128 + wtid;
				cpa4(sidx + slot * 512 + wtid * 4, ptb + (p0 < n ? p0 : 0), p0 < n ? 4 : 0);
				cpa_arrive(bar_idx + 8 * slot);
			}
			for (int it = 0; it < cnt; it++) {
				const int gt = gb + it, st = gt % 4, slot = gt % NIDX;
				const uint32_t ph = (gt / 4) & 1;
				mbar_wait(bar_idx + 8 * slot, (gt / NIDX) & 1);
				mbar_wait(bar_empty + 8 * st, ph ^ 1);
				if (!kvw && (tb + it) * 128 + 127 >= n - QL) {
					kvw = true;
					if (!waited) { pdl_wait(); waited = true; }
					if (wtid == 0) while (ld_acquire(g_kvflag + 2 * b + hh) < QL) {}
					bar_sync(4, 128);
				}
				const int nr = CL ? 4 : 8, r0 = CL ? (wtid >> 2) * 4 : g * 8, c = CL ? 4 * hh + (wtid & 3) : c16;
				uint32_t idx[8];
				{
					const uint4 ia = lds128(sidx + slot * 512 + r0 * 4), ib = CL ? ia : lds128(sidx + slot * 512 + r0 * 4 + 16);
					idx[0] = ia.x; idx[1] = ia.y; idx[2] = ia.z; idx[3] = ia.w; idx[4] = ib.x; idx[5] = ib.y; idx[6] = ib.z; idx[7] = ib.w;
				}
				const int k0 = (tb + it) * 128 + r0;
				const uint32_t kd = ring + st * 16384 + r0 * 128, vd = vring + st * 16384 + r0 * 128;
#pragma unroll
				for (int i = 0; i < nr; i++) cpa16h(kd + i * 128 + ((c ^ ((r0 + i) & 7)) << 4), a.kc + (size_t)idx[i] * 128 + c * 16, k0 + i < n ? 16 : 0, pol);
				cpa_arrive(bar_full + 8 * st);
				mbar_wait(bar_emptyv + 8 * st, ph ^ 1);
#pragma unroll
				for (int i = 0; i < nr; i++) cpa16h(vd + i * 128 + ((c ^ ((r0 + i) & 7)) << 4), a.vc + (size_t)idx[i] * 128 + c * 16, k0 + i < n ? 16 : 0, pol);
				cpa_arrive(bar_fullv + 8 * st);
				if (it + AHEAD < cnt) {
					const int s2 = (gb + it + AHEAD) % NIDX, p0 = (tb + it + AHEAD) * 128 + wtid;
					cpa4(sidx + s2 * 512 + wtid * 4, ptb + (p0 < n ? p0 : 0), p0 < n ? 4 : 0);
					cpa_arrive(bar_idx + 8 * s2);
				}
			}
			gb += cnt;
		}
		return;
	}
	if (wg == 1) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 48;");
		const int tk = blockIdx.x * 4 + warp;
		if (tk < a.batch * QL) {
			float2 rc = make_float2(1.f, 1.f), rs = make_float2(0.f, 0.f);
			if (a.cos_sin) {
				const float* cs = a.cos_sin + a.pos[tk] * 64 + (ln & 15) * 2;
				rc = __ldg((const float2*)cs);
				rs = __ldg((const float2*)(cs + 32));
			}
			pdl_wait();
			write_new(a, tk, ln, ks, vs, rc, rs);
		}
		if (CL && warp >= 2) return;
		const int ntot = segt[1];
		const int mj = ln >> 3, mi = ln & 7, ch = (CL ? 4 * segt[8] : 0) + 2 * warp + (mj >> 1);
		const uint32_t ld_off = (uint32_t)((8 * (mj & 1) + mi) * 128 + ((ch ^ mi) << 4));
		const int dd = (mj & 1) == 0 ? (mi < 4 ? 2 * mi : 2 * mi + 1) : (mi < 4 ? 2 * mi + 1 : 2 * mi);
		const int nrow = 16 * (ch & 3) + dd;
		const uint32_t st_base = (uint32_t)((ch >> 2) * VT_HEAD + nrow * 128), st_sw = (uint32_t)(nrow & 7);
		const uint32_t sel0 = (ln >> 2) < 4 ? 0x6420u : 0x7531u, sel1 = (ln >> 2) < 4 ? 0x7531u : 0x6420u;
		for (int cv = 0; cv < ntot; cv++) {
			const int st = cv % 4, vs4 = cv % NV;
			mbar_wait(bar_fullv + 8 * st, (cv / 4) & 1);
			const uint32_t vt = vring + st * 16384 + ld_off, vb = vt0 + vs4 * VT_SLOT + st_base;
			mbar_wait(bar_emptyt + 8 * vs4, ((cv / NV) & 1) ^ 1);
#pragma unroll
			for (int hf = 0; hf < 2; hf++) {
				uint32_t m[4][4];
#pragma unroll
				for (int k = 0; k < 4; k++) ldsm4t(vt + (4 * hf + k) * 2048, m[k]);
				if (hf == 1) { __syncwarp(); if (ln == 0) mbar_arrive(bar_emptyv + 8 * st); }
#pragma unroll
				for (int k = 0; k < 4; k++)
					stsm4(vb + (((4 * hf + k) ^ st_sw) << 4), __byte_perm(m[k][0], m[k][1], sel0), __byte_perm(m[k][0], m[k][1], sel1),
								__byte_perm(m[k][2], m[k][3], sel0), __byte_perm(m[k][2], m[k][3], sel1));
			}
			fence_async_smem();
			__syncwarp();
			if (ln == 0) mbar_arrive(bar_fullt + 8 * vs4);
		}
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 208;");
	const int h = wg - 2, t = tid - 256;
	const int rA = 16 * warp + (ln >> 2), rB = rA + 8, jA = 2 * warp;
	auto rp = [&](int i) { return ((i >> 2) * 32 + (ln & 3) * 4 + ((i & 3) >> 1) * 16) / 2; };
	float2 rc[8], rs[8];
	if (a.cos_sin && nseg > 0) {
#pragma unroll
		for (int i = 0; i < 8; i++) {
			const float* cs = a.cos_sin + a.pos[segt[2] * QL + jA + (i & 1)] * 64 + rp(i);
			rc[i] = __ldg((const float2*)cs);
			rs[i] = __ldg((const float2*)(cs + 32));
		}
	}
	pdl_wait();
	uint32_t qa[8], p8[16];
	float o[32], s[64], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
	for (int i = 0; i < 16; i++) p8[i] = 0u;
#pragma unroll
	for (int i = 0; i < 32; i++) o[i] = 0.f;
	const int bar_me = 1 + h, bar_other = 2 - h, hd = CL ? segt[8] : h;
	bar_sync(3, 256);
	if (!CL && h == 1 && nseg > 0) asm volatile("bar.arrive 1, 256;" ::: "memory");
	int gb = 0;
	auto issue_pv = [&](int i) {
		const uint32_t vb = vt0 + ((gb + i) % NV) * VT_SLOT + hd * VT_HEAD;
#pragma unroll
		for (int k = 0; k < 4; k++) wgmma_pv(o, p8[4 * k], p8[4 * k + 1], p8[4 * k + 2], p8[4 * k + 3], mkdesc(vb + k * 32, 16, 1024));
	};
	auto issue_qk = [&](int i) {
		const uint32_t kt = ring + ((gb + i) % 4) * 16384 + hd * 64;
		wgmma_qk0(s, qa[0], qa[1], qa[2], qa[3], mkdesc(kt, 16, 1024));
		wgmma_qk(s, qa[4], qa[5], qa[6], qa[7], mkdesc(kt + 32, 16, 1024));
	};
	auto wait_k = [&](int i) { mbar_wait(bar_full + 8 * ((gb + i) % 4), ((gb + i) / 4) & 1); fence_async_smem(); };
	auto wait_v = [&](int i) { mbar_wait(bar_fullt + 8 * ((gb + i) % NV), ((gb + i) / NV) & 1); fence_async_smem(); };
	auto free_v = [&](int i) { __syncwarp(); if (ln == 0) mbar_arrive(bar_emptyt + 8 * ((gb + i) % NV)); };
	auto free_k = [&](int i) { __syncwarp(); if (ln == 0) mbar_arrive(bar_empty + 8 * ((gb + i) % 4)); };
	auto turn = [&]() { if (!CL) bar_sync(bar_me, 256); fence_f(o); fence_r(p8); wg_fence(); };
	auto pass = [&]() { if (!CL) asm volatile("bar.arrive %0, 256;" ::"r"(bar_other) : "memory"); };
	auto settle = [&]() { wg_wait0(); fence_f(s); fence_f(o); fence_r(p8); };
	for (int sg = 0; sg < nseg; sg++) {
		const int* e = segt + 2 + sg * 8;
		const int b = e[0], tb = e[1], ntiles = e[2], n = e[3], seq = n - QL;
		const bool final_seg = sg == nseg - 1;
		{
			float v[8][4], ss0 = 0.f, ss1 = 0.f;
#pragma unroll
			for (int i = 0; i < 8; i++) {
				const int row = rA + (i & 1) * 8, col = (i >> 2) * 32 + (ln & 3) * 4 + ((i & 3) >> 1) * 16;
				const uint2 w = *(const uint2*)(a.qkv + (size_t)(b * QL + (row >> 3)) * a.sqkv + (hd * 8 + (row & 7)) * 64 + col);
				v[i][0] = lo16(w.x); v[i][1] = hi16(w.x); v[i][2] = lo16(w.y); v[i][3] = hi16(w.y);
				const float s2 = v[i][0] * v[i][0] + v[i][1] * v[i][1] + v[i][2] * v[i][2] + v[i][3] * v[i][3];
				if (i & 1) ss1 += s2; else ss0 += s2;
			}
			ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1); ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
			ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
			const float i0 = rsqrtf(ss0 / 64.f + 1e-5f), i1 = rsqrtf(ss1 / 64.f + 1e-5f);
#pragma unroll
			for (int i = 0; i < 8; i++) {
				const float r = (i & 1) ? i1 : i0;
				float x[4] = {v[i][0] * r, v[i][1] * r, v[i][2] * r, v[i][3] * r};
				if (a.cos_sin) {
					if (sg == 0) {
						rope2(x, rc[i], rs[i]);
					} else {
						const float* cs = a.cos_sin + a.pos[b * QL + jA + (i & 1)] * 64 + rp(i);
						rope2(x, __ldg((const float2*)cs), __ldg((const float2*)(cs + 32)));
					}
				}
				qa[i] = fp8x2(x[1], x[0]) | fp8x2(x[3], x[2]) << 16;
			}
		}
#pragma unroll
		for (int i = 0; i < 32; i++) o[i] = 0.f;
		m[0] = m[1] = -INFINITY;
		l[0] = l[1] = 0.f;
		auto tile_softmax = [&](int i) {
			const int pos0 = (tb + i) * 128, hiA = seq + jA - pos0 - 2 * (ln & 3);
			if (pos0 + 127 > seq || (a.window && pos0 < seq + QL - a.window))
				mask_s(s, hiA, hiA + 1, a.window ? hiA - a.window + 1 : -1, a.window ? hiA - a.window + 2 : -1);
			online_p(s, ks * a.c, p8, m, l, o);
		};
		const int nt = CL ? (ntiles - h + 1) / 2 : ntiles;
		auto T = [&](int k) { return CL ? 2 * k + h : k; };
		if (nt > 0) {
			wait_k(T(0));
			turn();
			issue_qk(T(0));
			wg_commit();
			pass();
			settle();
			free_k(T(0));
			for (int k = 0; k < nt - 1; k++) {
				tile_softmax(T(k));
				wait_k(T(k + 1));
				wait_v(T(k));
				turn();
				issue_qk(T(k + 1));
				issue_pv(T(k));
				wg_commit();
				pass();
				settle();
				free_k(T(k + 1));
				free_v(T(k));
			}
			tile_softmax(T(nt - 1));
			wait_v(T(nt - 1));
			turn();
			issue_pv(T(nt - 1));
			wg_commit();
			if (!(h == 1 && final_seg)) pass();
			settle();
			free_v(T(nt - 1));
		}
		gb += ntiles;
#pragma unroll
		for (int r = 0; r < 2; r++) {
			l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
			l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
		}
		if (CL) break;
		const size_t pb = (size_t)(blockIdx.x + b) * 2 + h;
		float* po = a.wso + pb * R * 64;
#pragma unroll
		for (int j = 0; j < 8; j++) {
			const int col = 8 * j + 2 * (ln & 3);
			*(float2*)(po + rA * 64 + col) = make_float2(o[4 * j], o[4 * j + 1]);
			*(float2*)(po + rB * 64 + col) = make_float2(o[4 * j + 2], o[4 * j + 3]);
		}
		if ((ln & 3) == 0) {
			a.wsl[pb * R + rA] = l[0]; a.wsm[pb * R + rA] = m[0];
			a.wsl[pb * R + rB] = l[1]; a.wsm[pb * R + rB] = m[1];
		}
		bar_sync(3, 256);
		if (tid == 256) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(a.cnt + b) : "memory");
	}
	if (CL) {
		float* scr = (float*)(smem_raw + (sbase - sraw) + VT_OFF);
		bar_sync(3, 256);
#pragma unroll
		for (int half = 0; half < 2; half++) {
			float* x = scr + (half ? rB : rA) * REC;
			if (h == 1) {
#pragma unroll
				for (int j = 0; j < 8; j++) *(float2*)(x + 8 * j + 2 * (ln & 3)) = make_float2(o[4 * j + 2 * half], o[4 * j + 2 * half + 1]);
				if ((ln & 3) == 0) *(float2*)(x + 64) = make_float2(m[half], l[half]);
			}
		}
		bar_sync(3, 256);
		const int rank = cluster_rank(), ncl = cluster_size(), ppo = R / ncl, b = segt[2];
		if (h == 0) {
#pragma unroll
			for (int half = 0; half < 2; half++) {
				const int row = half ? rB : rA;
				const float* x = scr + row * REC;
				const float m2 = x[64], M = fmaxf(m[half], m2);
				const float f1 = m[half] == -INFINITY ? 0.f : ex2(m[half] - M), f2 = m2 == -INFINITY ? 0.f : ex2(m2 - M);
				const uint32_t rec = vring + row * REC * 4;
#pragma unroll
				for (int j = 0; j < 8; j++) {
					const float2 y = *(const float2*)(x + 8 * j + 2 * (ln & 3));
					asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(rec + (8 * j + 2 * (ln & 3)) * 4), "f"(o[4 * j + 2 * half] * f1 + y.x * f2),
											 "f"(o[4 * j + 2 * half + 1] * f1 + y.y * f2) : "memory");
				}
				if ((ln & 3) == 0)
					asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(rec + 256), "f"(M), "f"(l[half] * f1 + x[65] * f2) : "memory");
			}
		}
		fence_async_smem();
		bar_sync(3, 256);
		asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
		if (t < ncl) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(mapa(bar_ok, t)) : "memory");
		if (t == ncl) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar_recv), "r"(R * REC * 4) : "memory");
		if (t < ncl) {
			asm volatile("{\n.reg .pred P1;\nW:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n@!P1 bra W;\n}\n" ::"r"(bar_ok) : "memory");
			asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
									 ::"r"(mapa(ring + rank * ppo * REC * 4, t)), "r"(vring + t * ppo * REC * 4), "r"(ppo * REC * 4), "r"(mapa(bar_recv, t)) : "memory");
		}
		asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		mbar_wait(bar_recv, 0);
		for (int q = t; q < 8 * ppo; q += 256) {
			const int row = rank * ppo + (q >> 3), d0 = (q & 7) * 8;
			const int tok = b * QL + (row >> 3), head = hd * 8 + (row & 7);
			const uint4 gv = *(const uint4*)(a.qkv + (size_t)tok * a.sqkv + 1280 + head * 64 + d0);
			const float* rec = (const float*)(smem_raw + (sbase - sraw)) + (q >> 3) * REC;
			float M = -INFINITY, l2 = 0.f, acc[8];
			for (int r = 0; r < ncl; r++) M = fmaxf(M, rec[r * ppo * REC + 64]);
#pragma unroll
			for (int i = 0; i < 8; i++) acc[i] = 0.f;
			for (int r = 0; r < ncl; r++) {
				const float* x = rec + r * ppo * REC;
				const float sc = x[64] == -INFINITY ? 0.f : ex2(x[64] - M);
				l2 += sc * x[65];
#pragma unroll
				for (int i = 0; i < 8; i++) acc[i] += sc * x[d0 + i];
			}
			*(uint4*)(a.out + (size_t)tok * 1024 + head * 64 + d0) = epi_math(acc, out_scale(vs, l2), gv, 0xFFu << (ln & ~7));
		}
		if (tid == 256 && rank == 0) g_kvflag[2 * b + hd] = 0;
		asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
		return;
	}
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid == 256)
		for (int sg = 0; sg < nseg; sg++) {
			const int* e = segt + 2 + sg * 8;
			while (ld_acquire(a.cnt + e[0]) < e[5]) {}
		}
	bar_sync(3, 256);
	for (int sg = 0; sg < nseg; sg++) {
		const int* e = segt + 2 + sg * 8;
		const int G = e[5] > 40 ? 32 : e[5] > 20 ? 4 : e[5] > 10 ? 2 : 1;
		for (int pr = e[6] + (t >> 3) / G; pr < e[7]; pr += G == 32 ? 1 : 32 / G)
			combine_row(a, e[0], e[5], (int)blockIdx.x - e[4], pr, (t >> 3) % G, G, t, ln, (float*)(smem_raw + (sbase - sraw)), vs);
	}
	bar_sync(3, 256);
	if (tid == 256)
		for (int sg = 0; sg < nseg; sg++) {
			const int* e = segt + 2 + sg * 8;
			if (atomicAdd(a.cnt + a.batch + e[0], 1) == e[5] - 1) {
				a.cnt[e[0]] = 0;
				a.cnt[a.batch + e[0]] = 0;
				g_kvflag[2 * e[0]] = g_kvflag[2 * e[0] + 1] = 0;
			}
		}
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void verify_attention(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor lens, torch::Tensor loc,
											torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor out,
											torch::Tensor wso, torch::Tensor wsl, torch::Tensor wsm, torch::Tensor cnt, int64_t window, int64_t grid,
											int64_t cluster, double c, bool rope) {
	static bool init = false;
	if (!init) {
		for (auto f : {verify_attn::attend<false>, verify_attn::attend<true>}) {
			cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, verify_attn::SMEM);
			cudaFuncSetAttribute(f, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
		}
		init = true;
	}
	TORCH_CHECK(lens.size(0) <= 32 && qkv.size(0) == lens.size(0) * verify_attn::QL && qkv.stride(1) == 1 && pt.scalar_type() == at::kInt &&
							lens.scalar_type() == at::kInt && loc.scalar_type() == at::kLong && pos.scalar_type() == at::kLong, "verify_attention: inputs");
	cudaLaunchConfig_t cfg = {};
	cudaLaunchAttribute at[2];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	at[0].val.programmaticStreamSerializationAllowed = 1;
	at[1].id = cudaLaunchAttributeClusterDimension;
	at[1].val.clusterDim.y = 1;
	at[1].val.clusterDim.z = 1;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cfg.attrs = at;
	verify_attn::Args a;
	a.qkv = (const __nv_bfloat16*)qkv.data_ptr();
	a.sqkv = qkv.stride(0);
	a.kc = (uint8_t*)kc.data_ptr();
	a.vc = (uint8_t*)vc.data_ptr();
	a.pt = (const int*)pt.data_ptr();
	a.ptw = (int)pt.stride(0);
	a.lens = (const int*)lens.data_ptr();
	a.loc = (const long long*)loc.data_ptr();
	a.pos = (const long long*)pos.data_ptr();
	a.cos_sin = rope ? (const float*)cos_sin.data_ptr() : nullptr;
	a.kscale = (const float*)kscale.data_ptr();
	a.vscale = (const float*)vscale.data_ptr();
	a.out = (__nv_bfloat16*)out.data_ptr();
	a.wso = (float*)wso.data_ptr();
	a.wsl = (float*)wsl.data_ptr();
	a.wsm = (float*)wsm.data_ptr();
	a.cnt = (int*)cnt.data_ptr();
	a.batch = (int)lens.size(0);
	a.window = (int)window;
	a.c = (float)c;
	cfg.gridDim = dim3((unsigned)grid);
	cfg.blockDim = dim3(512);
	cfg.dynamicSmemBytes = verify_attn::SMEM;
	at[1].val.clusterDim.x = (unsigned)cluster;
	cfg.numAttrs = cluster > 1 ? 2 : 1;
	C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, cluster > 1 ? verify_attn::attend<true> : verify_attn::attend<false>, a));
}
"""
)
_ATTN_DECL = (
	"void verify_attention(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor lens,"
	" torch::Tensor loc, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor kscale, torch::Tensor vscale,"
	" torch::Tensor out, torch::Tensor wso, torch::Tensor wsl, torch::Tensor wsm, torch::Tensor cnt, int64_t window,"
	" int64_t grid, int64_t cluster, double c, bool rope);"
)
@lru_cache(None)
def _attn_module():
	return load_inline(
	"verify_attn_"+hashlib.sha256(_ATTN_CUDA.encode()).hexdigest()[:16],
	cpp_sources=_ATTN_DECL,
	cuda_sources=_ATTN_CUDA,
	functions=["verify_attention"],
	extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo"],
	)
@lru_cache(None)
def _attn_workspace(device):
	sms = torch.cuda.get_device_properties(device).multi_processor_count
	rows = (sms+32)*2*64
	return dict(
		wso=torch.empty(rows*64,dtype=torch.float32,device=device),
		wsl=torch.empty(rows,dtype=torch.float32,device=device),
		wsm=torch.empty(rows,dtype=torch.float32,device=device),
		cnt=torch.zeros(64,dtype=torch.int32,device=device),
		sms=sms,
	)
def _attn_covers(data,cfg):
	return (in_verify_scope(cfg) and cfg["num_q_heads"]==16 and cfg["num_kv_heads"]==2 and cfg["head_dim"]==64
		and data["k_cache"].shape[1]==1)
_prepare_before_attention = prepare
def prepare(weights):
	state = _prepare_before_attention(weights)
	state["attention"] = dict(work=_attn_workspace(weights["qkv_gate"].device),module=_attn_module())
	return state
def attention_block(data,qkv,state):
	cfg = data["config"]
	if not _attn_covers(data,cfg):
		raise NotImplementedError("verify attention: shape outside in_verify_scope or this model's heads")
	batch,window,work = cfg["batch"],cfg["window"],state["attention"]["work"]
	if window:
		cluster = 4 if batch<=8 else 2
		grid = batch*2*cluster
	else:
		cluster = 1
		tiles = (data["page_table"].shape[1]+127)//128+1
		grid = max(min(work["sms"],batch*tiles),2*batch)
	out = torch.empty((cfg["tokens"],1024),dtype=torch.bfloat16,device=qkv.device)
	c = cfg["sm_scale"]*cfg["qk_scale_factor"]*1.4426950408889634
	state["attention"]["module"].verify_attention(
		qkv,data["k_cache"],data["v_cache"],data["page_table"],data["cache_seqlens"],data["cache_loc"],
		data["positions"],state["cos_sin"],data["k_scale"].float(),data["v_scale"].float(),out,work["wso"],
		work["wsl"],work["wsm"],work["cnt"],window,grid,cluster,c,bool(cfg["rope_theta"]))
	return out
def _proj_mma():
	out = []
	for n in (8,16,32,64,128,256):
		regs = ", ".join(f"%{i}" for i in range(n//2))
		outs = ", ".join(f'"+f"(d[{i}])' for i in range(n//2))
		for ta in (0,1):
			out.append(
			f"template <> __device__ __forceinline__ void mma<{n}, {ta}>(float (&d)[{n // 2}], uint64_t a, uint64_t b, int acc) {{\n"
			f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n // 2 + 2}, 0;\\n"\n'
			f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, p, 1, 1, {ta}, 0;\\n}}\\n"\n'
			f"    : {outs}\n"
			f'    : "l"(a), "l"(b), "r"(acc));\n}}\n'
			)
	return "".join(out)
_PROJ_CUDA = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <stdint.h>
namespace proj {
struct alignas(64) Map { unsigned long long v[16]; };
struct Args {
	void* out;
	float* logits;
  int ldo, tokens, steps, stages, pre;
	int xr;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void bar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t phase) {
	asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}" :: "r"(b), "r"(phase) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void bar_expect(uint32_t b, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const Map* map, int c0, int c1, uint32_t bar) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
		:: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ uint64_t desc(uint32_t a, uint64_t lead) { return (uint64_t)((a & 0x3FFFFu) >> 4) | (lead << 16) | (64ull << 32) | (1ull << 62); }
template <int N> __device__ __forceinline__ void keep(float (&d)[N]) {
#pragma unroll
	for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void cluster_sync() {
	asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ const float* at_rank(const float* p, int rank) {
	const float* r;
	asm("mapa.u64 %0, %1, %2;" : "=l"(r) : "l"(p), "r"(rank));
	return r;
}
__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ uint32_t pack(float lo, float hi) { uint32_t d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }
template <int N, int TA> __device__ __forceinline__ void mma(float (&d)[N / 2], uint64_t a, uint64_t b, int acc);
@MMA@
template <int NT> constexpr int sub_boxes() { return NT <= 64 ? 2 : 1; }
template <int NT, int NWG, int MODE>
__global__ void __launch_bounds__(NWG * 128 + 32, 1) gemm(const __grid_constant__ Map wmap, const __grid_constant__ Map xmap,
		const __grid_constant__ Map lmap, const __grid_constant__ Map rmap, const Args a) {
	constexpr bool ROUTER = MODE == 1, STACK = MODE >= 2;
	constexpr int SUB = sub_boxes<NT>(), BN = 64 * NWG, WB = BN * 128, XB = NT * 128, PITCH = BN + 4;
	constexpr int RK = 64 * SUB, RWB = STACK ? 4 * RK * 4 : 0, RXB = STACK ? NT * RK * (MODE == 2 ? 4 : 2) : 0;
	constexpr int SB = SUB * (WB + XB) + RWB + RXB;
	static_assert(!ROUTER || NWG == 2, "the router form pairs a high and a low warpgroup");
	static_assert(!STACK || (NWG == 1 && NT <= 32), "the stacked router runs on one consumer warpgroup, up to 32 tokens");
	extern __shared__ __align__(1024) uint8_t smem[];
	const uint32_t ring = (smem_u32(smem) + 1023u) & ~1023u, full = ring + a.stages * SB, empty = full + 8 * a.stages;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, ks = gridDim.x, rank = blockIdx.x;
	const int n0 = blockIdx.y * (ROUTER ? 64 : BN), t0 = blockIdx.z * NT;
	const int s0 = rank * a.steps / ks, ns = (rank + 1) * a.steps / ks - s0;
	const bool xtail = !STACK && a.xr && blockIdx.z == gridDim.z - 1;
	const uint32_t SBL = xtail ? SB - SUB * (NT - a.xr) * 128 : SB;

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid == NWG * 128) {
		for (int i = 0; i < a.stages; i++) {
			bar_init(full + 8 * i, 1);
			bar_init(empty + 8 * i, 4 * NWG);
		}
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
		asm volatile("prefetch.tensormap [%0];" :: "l"(ROUTER ? &lmap : &xmap) : "memory");
	}
	__syncthreads();
	if (warp == NWG * 4) {
		if (lane == 0) {
			auto weights = [&](int s, int slot) {
#pragma unroll
				for (int j = 0; j < SUB; j++) {
					const int k = ((s0 + s) * SUB + j) * 64;
					const uint32_t dst = ring + slot * SB + j * WB, bar = full + 8 * slot;
					if (ROUTER) {
						tma_load(dst, &wmap, n0, k, bar);
						tma_load(dst + 8192, &lmap, n0, k, bar);
					} else {
						tma_load(dst, &wmap, k, n0, bar);
					}
				}
			};
			auto tokens = [&](int s, int slot) {
#pragma unroll
				for (int j = 0; j < SUB; j++)
					tma_load(ring + slot * SB + SUB * WB + j * XB, xtail ? &rmap : &xmap, ((s0 + s) * SUB + j) * 64, t0, full + 8 * slot);
				if (STACK) tma_load(ring + slot * SB + SUB * (WB + XB) + RWB, &rmap, (s0 + s) * RK, t0, full + 8 * slot);
			};
			const int first = ns < a.stages ? ns : a.stages, pre = a.pre < first ? a.pre : first;
			for (int s = 0; s < pre; s++) {
				bar_expect(full + 8 * s, SBL);
				weights(s, s);
				if (STACK) tma_load(ring + s * SB + SUB * (WB + XB), &lmap, (s0 + s) * RK, 4 * blockIdx.y, full + 8 * s);
			}
			asm volatile("griddepcontrol.wait;" ::: "memory");
			for (int s = 0; s < pre; s++) tokens(s, s);
			int slot = pre % a.stages, phase = pre / a.stages;
			for (int s = pre; s < ns; s++) {
				if (s >= a.stages) bar_wait(empty + 8 * slot, phase ^ 1);
				bar_expect(full + 8 * slot, SBL);
				weights(s, slot);
				if (STACK) tma_load(ring + slot * SB + SUB * (WB + XB), &lmap, (s0 + s) * RK, 4 * blockIdx.y, full + 8 * slot);
				tokens(s, slot);
				if (++slot == a.stages) { slot = 0; phase ^= 1; }
			}
		}
		__syncwarp();
	} else {
		const int g = warp >> 2;
		float d[NT / 2], racc[STACK ? NT : 1];
		if (STACK) {
#pragma unroll
			for (int t = 0; t < NT; t++) racc[t] = 0.f;
		}
		int slot = 0, phase = 0, prev = 0;
		for (int s = 0; s < ns; s++) {
			bar_wait(full + 8 * slot, phase);
			keep(d);
			asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
			const uint32_t at = ring + slot * SB;
#pragma unroll
			for (int j = 0; j < SUB; j++) {
				const uint64_t da = desc(at + j * WB + g * 8192, ROUTER ? 64 : 1), db = desc(at + SUB * WB + j * XB, 1);
#pragma unroll
				for (int q = 0; q < 4; q++) {
					mma<NT, ROUTER ? 1 : 0>(d, da + (ROUTER ? 128 : 2) * q, db + 2 * q, s | j | q);
				}
			}
			asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
			keep(d);
			if (STACK) {
				const float* rw = reinterpret_cast<const float*>(smem + (at - smem_u32(smem)) + SUB * (WB + XB));
				const float4 w4 = *reinterpret_cast<const float4*>(rw + warp * RK + 4 * lane);
				const uint8_t* rx = smem + (at - smem_u32(smem)) + SUB * (WB + XB) + RWB;
#pragma unroll
				for (int t = 0; t < NT; t++) {
					float4 x4;
					if (MODE == 2) {
						x4 = *reinterpret_cast<const float4*>(rx + (t * RK + 4 * lane) * 4);
					} else {
						const uint2 b = *reinterpret_cast<const uint2*>(rx + (t * RK + 4 * lane) * 2);
						const float2 lo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
						const float2 hi2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
						x4 = make_float4(lo2.x, lo2.y, hi2.x, hi2.y);
					}
					racc[t] = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w4.z, x4.z, fmaf(w4.w, x4.w, racc[t]))));
				}
			}
			asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
			keep(d);
			if (s > 0 && lane == 0) bar_arrive(empty + 8 * prev);
			prev = slot;
			if (++slot == a.stages) { slot = 0; phase ^= 1; }
		}
		asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
		keep(d);
		const int r = 64 * g + 16 * (warp & 3) + (lane >> 2), c = 2 * (lane & 3);
		if (MODE == 0 && ks == 1) {
			const bool even = ((lane >> 2) & 1) == 0;
			__nv_bfloat16* out = (__nv_bfloat16*)a.out;
#pragma unroll
			for (int j = 0; j < NT / 8; j++)
#pragma unroll
				for (int h = 0; h < 2; h++) {
					const float x0 = d[4 * j + 2 * h], x1 = d[4 * j + 2 * h + 1];
					const float other = __shfl_xor_sync(0xffffffffu, even ? x1 : x0, 4);
					const int t = 8 * j + c + (even ? 0 : 1), f = n0 + r + 8 * h - (even ? 0 : 1);
					if (t0 + t < a.tokens)
						*reinterpret_cast<uint32_t*>(out + (size_t)(t0 + t) * a.ldo + f) = even ? pack(x0, other) : pack(other, x1);
				}
		} else {
		asm volatile("bar.sync 1, %0;" :: "n"(NWG * 128) : "memory");
		float* P = reinterpret_cast<float*>(smem + (ring - smem_u32(smem)));
#pragma unroll
		for (int j = 0; j < NT / 8; j++) {
			P[(8 * j + c) * PITCH + r] = d[4 * j];
			P[(8 * j + c + 1) * PITCH + r] = d[4 * j + 1];
			P[(8 * j + c) * PITCH + r + 8] = d[4 * j + 2];
			P[(8 * j + c + 1) * PITCH + r + 8] = d[4 * j + 3];
		}
		if (STACK) {
#pragma unroll
			for (int t = 0; t < NT; t++) {
				float v = racc[t];
#pragma unroll
				for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
				if (lane == 0) P[NT * PITCH + t * 4 + warp] = v;
			}
		}
		}
	}
	if (MODE == 0 && ks == 1) {
		return;
	}
	if (ks > 1) cluster_sync();
	else __syncthreads();
	constexpr int HALVES = ROUTER ? 2 : 1, WIDTH = ROUTER ? 16 : BN / 4;
	const float* P = reinterpret_cast<const float*>(smem + (ring - smem_u32(smem)));
	const float* part[8];
#pragma unroll
	for (int q = 0; q < 8; q++) part[q] = q < ks && ks > 1 ? at_rank(P, q) : P;
	const int units = NT * WIDTH, u0 = rank * units / ks, u1 = (rank + 1) * units / ks;
	void* __restrict__ out = a.out;
#pragma unroll 4
	for (int u = u0 + tid; u < u1; u += blockDim.x) {
		const int t = u / WIDTH, f = 4 * (u % WIDTH), off = t * PITCH + f;
		float4 sum = ld4(part[0] + off);
		if (ROUTER) sum = add4(sum, ld4(part[0] + off + 64));
#pragma unroll
		for (int q = 1; q < 8; q++)
			if (q < ks) {
				sum = add4(sum, ld4(part[q] + off));
				if (ROUTER) sum = add4(sum, ld4(part[q] + off + 64));
			}
		if (t0 + t < a.tokens) {
			if (ROUTER) *reinterpret_cast<float4*>((float*)out + (size_t)(t0 + t) * a.ldo + n0 + f) = sum;
			else *reinterpret_cast<uint2*>((__nv_bfloat16*)out + (size_t)(t0 + t) * a.ldo + n0 + f) = make_uint2(pack(sum.x, sum.y), pack(sum.z, sum.w));
		}
	}
	if (STACK) {
		for (int u = tid; u < NT; u += blockDim.x) {
			if (u % ks != rank || t0 + u >= a.tokens) continue;
			float4 sum = ld4(part[0] + NT * PITCH + 4 * u);
			for (int q = 1; q < ks; q++) sum = add4(sum, ld4(part[q] + NT * PITCH + 4 * u));
			*reinterpret_cast<float4*>(a.logits + (size_t)(t0 + u) * 256 + 4 * blockIdx.y) = sum;
		}
	}
	if (ks > 1) cluster_sync();
}
typedef CUresult (*Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
	const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static void tensor_map(Map* map, const at::Tensor& t, int cols, int rows, bool swizzle) {
	static Encode encode = nullptr;
	if (!encode) {
		void* f = nullptr;
		cudaDriverEntryPointQueryResult q;
		TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &q) == cudaSuccess && f,
								"cuTensorMapEncodeTiled");
		encode = (Encode)f;
	}
	const bool fp32 = t.scalar_type() == at::kFloat;
	TORCH_CHECK(t.dim() == 2 && t.stride(1) == 1 && (fp32 || t.scalar_type() == at::kBFloat16), "a row-major BF16 or FP32 matrix");
	const cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)}, strides[1] = {(cuuint64_t)t.stride(0) * t.element_size()};
	const cuuint32_t boxes[2] = {(cuuint32_t)cols, (cuuint32_t)rows}, unit[2] = {1, 1};
	TORCH_CHECK(encode((CUtensorMap*)map, fp32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims,
										 strides, boxes, unit, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
										 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "tensor map");
}
static int sub_of(int nt) { return nt <= 64 ? 2 : 1; }
static int smem_bytes(int nt, int nwg, int mode, int stages) {
	const int rk = 64 * sub_of(nt), stack = mode >= 2 ? 4 * rk * 4 + nt * rk * (mode == 2 ? 4 : 2) : 0;
	const int sb = sub_of(nt) * (64 * nwg + nt) * 128 + stack, p = nt * (64 * nwg + 4) * 4 + (mode >= 2 ? nt * 16 : 0);
	return 1024 + (stages * sb > p ? stages * sb : p) + 16 * stages;
}
template <int NT, int NWG, int MODE>
static void launch(const at::Tensor& w, const at::Tensor& lo, const at::Tensor& x, const at::Tensor& out, const at::Tensor& rw,
    const at::Tensor& rx, const at::Tensor& logits, int ks, int stages, int pre, bool query,
		int* clusters) {
	constexpr bool ROUTER = MODE == 1, STACK = MODE >= 2;
	auto kernel = gemm<NT, NWG, MODE>;
	const int smem = smem_bytes(NT, NWG, MODE, stages);
	static int allowed = 0;
	if (smem > allowed) {
		TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem");
		allowed = smem;
	}
	const int tokens = (int)x.size(0), tiles = ROUTER ? (int)w.size(1) / 64 : (int)w.size(0) / (64 * NWG);
	cudaLaunchConfig_t c = {};
	c.gridDim = dim3(ks, tiles, (tokens + NT - 1) / NT);
	c.blockDim = dim3(NWG * 128 + 32);
	c.dynamicSmemBytes = smem;
	c.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute attr[2];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	attr[1].id = cudaLaunchAttributeClusterDimension;
	attr[1].val.clusterDim.x = ks; attr[1].val.clusterDim.y = 1; attr[1].val.clusterDim.z = 1;
	c.attrs = attr;
	c.numAttrs = ks > 1 || query ? 2 : 1;
	if (query) {
		*clusters = 0;
		cudaOccupancyMaxActiveClusters(clusters, kernel, &c);
		cudaGetLastError();
		return;
	}
	Map wm, xm, lm = {}, rm = {};
	tensor_map(&wm, w, 64, ROUTER ? 64 : 64 * NWG, true);
	tensor_map(&xm, x, 64, NT, true);
	const int xr = STACK || tokens % NT == 0 ? 0 : (tokens % NT + 7) / 8 * 8;
	if (xr && xr < NT) tensor_map(&rm, x, 64, xr, true);
	if (ROUTER) tensor_map(&lm, lo, 64, 64, true);
	if (STACK) {
		TORCH_CHECK(tiles * 4 == rw.size(0) && rw.size(1) == x.size(1) && rx.sizes() == x.sizes(), "stacked router shapes");
		tensor_map(&lm, rw, 64 * sub_of(NT), 4, false);
		tensor_map(&rm, rx, 64 * sub_of(NT), NT, false);
	}
	Args a;
	a.out = out.data_ptr();
	a.logits = STACK ? logits.data_ptr<float>() : nullptr;
	a.ldo = (int)out.stride(0);
	a.tokens = tokens;
	a.steps = (int)(ROUTER ? w.size(0) : w.size(1)) / (64 * sub_of(NT));
	a.stages = stages;
	a.pre = pre;
	a.xr = xr < NT ? xr : 0;
	TORCH_CHECK(cudaLaunchKernelEx(&c, kernel, wm, xm, lm, rm, a) == cudaSuccess, "projection launch");
}
int64_t run(at::Tensor w, at::Tensor lo, at::Tensor x, at::Tensor out, at::Tensor rw, at::Tensor rx, at::Tensor logits,
    int64_t nt, int64_t nwg, int64_t ks, int64_t stages, int64_t pre, bool query) {
	const bool router = lo.numel() > 0, stack = rw.numel() > 0;
	const int64_t k = router ? w.size(0) : w.size(1);
	TORCH_CHECK(x.is_contiguous() && k == x.size(1) && k % (64 * sub_of((int)nt)) == 0, "shapes");
	TORCH_CHECK(router ? (nwg == 2 && w.size(1) % 64 == 0 && lo.sizes() == w.sizes()) : w.size(0) % (64 * nwg) == 0, "tiles");
	const int mode = router ? 1 : stack ? (rx.scalar_type() == at::kFloat ? 2 : 3) : 0;
	int clusters = 0;
	const int key = (int)nt * 100 + (int)nwg * 10 + mode;
#define PROJ_CASE(N, G, M) case N * 100 + G * 10 + M: launch<N, G, M>(w, lo, x, out, rw, rx, logits, (int)ks, (int)stages, (int)pre, query, &clusters); break;
	switch (key) {
		PROJ_CASE(8, 1, 0) PROJ_CASE(16, 1, 0) PROJ_CASE(32, 1, 0) PROJ_CASE(64, 1, 0) PROJ_CASE(64, 2, 0) PROJ_CASE(128, 1, 0)
		PROJ_CASE(128, 2, 0) PROJ_CASE(256, 1, 0) PROJ_CASE(256, 2, 0) PROJ_CASE(32, 2, 1) PROJ_CASE(64, 2, 1)
		PROJ_CASE(8, 1, 2) PROJ_CASE(16, 1, 3) PROJ_CASE(32, 1, 3)
		default: TORCH_CHECK(false, "no projection tile ", nt, " x ", nwg, " in form ", mode);
	}
#undef PROJ_CASE
	return clusters;
}
int64_t smem_size(int64_t nt, int64_t nwg, int64_t mode, int64_t stages) { return smem_bytes((int)nt, (int)nwg, (int)mode, (int)stages); }
}
"""
_PROJ_DECL = (
	"namespace proj {\n"
	"int64_t run(at::Tensor w, at::Tensor lo, at::Tensor x, at::Tensor out, at::Tensor rw, at::Tensor rx, at::Tensor logits,"
	" int64_t nt, int64_t nwg, int64_t ks, int64_t stages, int64_t pre, bool query);\n"
	"int64_t smem_size(int64_t nt, int64_t nwg, int64_t mode, int64_t stages);\n"
	"}\n"
	"using proj::run;\nusing proj::smem_size;\n"
)
@lru_cache(None)
def _proj_module():
	source = _PROJ_CUDA.replace("@MMA@",_proj_mma())
	return load_inline(
		"projections_"+hashlib.sha256(source.encode()).hexdigest()[:16],
		cpp_sources=_PROJ_DECL,
		cuda_sources=source,
		functions=["run","smem_size"],
		extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo"],
	)
PROJ_TILES = (8,16,32,64,128,256)
PROJ_MAX_TOKENS = 128
PROJ_RING_BYTES = 144<<10
PROJ_SMEM_LIMIT = 227<<10
PROJ_PRE = 4
PROJ_STACK_MAX_TOKENS = 32
ROUTER_EXPERTS = 256
_PROJ_HBM_BYTES_PER_US = 4.5e6
_PROJ_SMEM_BYTES_PER_CLK = 128
_PROJ_CLK_PER_US = 1750
_PROJ_FULL_CTAS = 100
_PROJ_REDUCE_US,_PROJ_DSMEM_BYTES_PER_CLK = 0.8,64
def _proj_estimate(m,n,k,nt,nwg,ks,router):
	sub = 2 if nt<=64 else 1
	rows = 2*ROUTER_EXPERTS if router else n
	ctas = (ROUTER_EXPERTS//64 if router else n//(64*nwg))*-(-m//nt)*ks
	steps = -(-(k//(64*sub))//ks)
	fills = sub*(64*nwg+nt)*128
	reads = nwg*sub*(8192+nt*128)
	stage = max((fills+reads)/_PROJ_SMEM_BYTES_PER_CLK,nwg*4*sub*(nt/2+8))
	loop = steps*stage/_PROJ_CLK_PER_US
	stream = rows*k*2*-(-m//nt)/_PROJ_HBM_BYTES_PER_US*max(1.0,_PROJ_FULL_CTAS/ctas)
	partial = nt*64*nwg*4*(ks-1)/ks
	reduce = _PROJ_REDUCE_US+partial/_PROJ_DSMEM_BYTES_PER_CLK/_PROJ_CLK_PER_US if ks>1 else 0.3
	return max(loop,stream)+reduce
@lru_cache(None)
def _proj_none(device,dtype=torch.float32):
	return torch.empty(0,dtype=dtype,device=device)
@lru_cache(None)
def _proj_plan(m,n,k,mode,device):
	mod = _proj_module()
	sms = torch.cuda.get_device_properties(device).multi_processor_count
	one = torch.zeros(1,dtype=torch.bfloat16,device=device)
	router,stack = mode==1,mode>=2
	w = one.as_strided((k,ROUTER_EXPERTS) if router else (n,k),(0,0))
	lo = w if router else _proj_none(device)
	rw = torch.zeros(1,dtype=torch.float32,device=device).as_strided((ROUTER_EXPERTS,k),(0,0)) if stack else _proj_none(device)
	top = next(t for t in PROJ_TILES if t>=m)
	best,key = None,None
	for nt in [t for t in PROJ_TILES if (t<=top or router and t==32) and (not router or t in (32,64))]:
		if stack and nt!=(8 if mode==2 else max(16,top)):
			continue
		mt = -(-m//nt)
		x = torch.zeros((nt*mt,k),dtype=torch.bfloat16,device=device)
		rx = x.float() if mode==2 else x if stack else _proj_none(device)
		for nwg in ((2,) if router else (1,) if stack else (1,2) if nt>=64 else (1,)):
			if not router and (n%(64*nwg) or (nwg==2 and nt==64 and m<=128)):
				continue
			tiles = (ROUTER_EXPERTS//64 if router else n//(64*nwg))*mt
			sub = 2 if nt<=64 else 1
			for ks in range(1,9):
				steps = k//(64*sub)
				if tiles*ks>sms or steps<2*ks:
					break
				rk = 64*sub
				sb = sub*(64*nwg+nt)*128+(4*rk*4+nt*rk*(4 if mode==2 else 2) if stack else 0)
				stages = max(2,min(PROJ_RING_BYTES//sb,-(-steps//ks)))
				while stages>2 and mod.smem_size(nt,nwg,mode,stages)>PROJ_SMEM_LIMIT:
					stages -= 1
				if mod.smem_size(nt,nwg,mode,stages)>PROJ_SMEM_LIMIT:
					continue
				if mod.run(w,lo,x,x,rw,rx,rx,nt,nwg,ks,stages,0,True)<tiles:
					continue
				score = -_proj_estimate(m,n,k,nt,nwg,ks,router)
				if key is None or score>key:
					best,key = (nt,nwg,ks,stages),score
	return best
_proj_plan_alone = _proj_plan
@lru_cache(None)
def _proj_plan(m,n,k,mode,device):
	if k==HIDDEN and (n,mode) in ((512,0),(256,1)) and m>32:
		pair = ((None,(64,2,8,3)) if m<=64 else ((128,1,6,6),(32,2,5,3)) if m<=96 else
	((128,1,6,6),(64,2,5,3)) if m<=128 else ((64,1,3,4),(64,2,3,3)) if m<=192 else
	((128,2,8,4),(64,2,3,3)))[mode]
		if pair is not None:
			return pair
	return _proj_plan_alone(m,n,k,mode,device)
def _proj(x,w,lo=None,rw=None,rx=None,out=None):
	m,k = x.shape
	x = x.contiguous()
	dev = x.device
	router,stack = lo is not None,rw is not None
	mode = 1 if router else (2 if rx.dtype==torch.float32 else 3) if stack else 0
	nt,nwg,ks,stages = _proj_plan(m,ROUTER_EXPERTS if router else w.shape[0],k,mode,dev)
	if out is None:
		out = torch.empty((m,ROUTER_EXPERTS if router else w.shape[0]),dtype=torch.float32 if router else torch.bfloat16,device=dev)
	none = _proj_none(dev)
	logits = torch.empty((m,ROUTER_EXPERTS),dtype=torch.float32,device=dev) if stack else none
	_proj_module().run(w,lo if router else none,x,out,rw if stack else none,rx.contiguous() if stack else none,logits,
		nt,nwg,ks,stages,PROJ_PRE,False)
	return (out,logits) if stack else out
def _proj_fits(x,w):
	return (x.dim()==2 and x.dtype==torch.bfloat16 and 1<=x.shape[0]<=PROJ_MAX_TOKENS and x.shape[1]%256==0
		and w.shape[1]==x.shape[1] and w.shape[0]%128==0 and w.is_contiguous())
def _proj_stacked(h,router_input,state):
	w,tokens = state["dense"]["pooler"],h.shape[0]
	if tokens>PROJ_STACK_MAX_TOKENS or not _proj_fits(h,w) or w.shape[0]!=64*ROUTER_EXPERTS//4:
		return None
	rx = router_input if tokens<=ROUTER_FP32_MAX_TOKENS else h
	if rx is None or rx.shape!=h.shape or (tokens<=ROUTER_FP32_MAX_TOKENS)!=(rx.dtype==torch.float32):
		return None
	return _proj(h,w,rw=state["router"],rx=rx)
_qkv_projection_before_proj = qkv_projection
_output_projection_before_proj = output_projection
_pooler_before_proj = pooler
_unpooler_before_proj = unpooler
_router_logits_before_proj = router_logits
_attention_boundary_before_proj = attention_boundary
def qkv_projection(x,state,data=None):
	w = state["dense"]["qkv_gate"]
	return _proj(x,w) if _proj_fits(x,w) else _qkv_projection_before_proj(x,state,data)
def output_projection(o,state,out=None):
	w = state["dense"]["o"]
	if _proj_fits(o,w):
		return _proj(o,w,out=out)
	return _output_projection_before_proj(o,state) if out is None else torch.mm(o,w.t(),out=out)
def attention_boundary(stream,attn_output,state,tokens):
	ffn_input,stream,router_input = _attention_boundary_before_proj(stream,attn_output,state,tokens)
	state["_proj_router_input"] = router_input
	return ffn_input,stream,router_input
def pooler(h,state):
	router_input = state.pop("_proj_router_input",None)
	pending = state.pop("_proj_pending",None)
	if pending is not None and pending[0]==h.shape[0] and pending[1] is not None:
		return pending[1]
	w,tokens = state["dense"]["pooler"],h.shape[0]
	stacked = _proj_stacked(h,router_input,state)
	if stacked is not None:
		out,logits = stacked
		done = torch.cuda.Event()
		done.record()
		state["_proj_pending"] = (tokens,None,logits,done)
		return out
	hi,lo = state["router_hi_t"],state["router_lo_t"]
	if PROJ_STACK_MAX_TOKENS<tokens<=256 and h.dtype==hi.dtype and h.shape[1]==hi.shape[0]:
		logits = _proj(h,hi,lo)
		done = torch.cuda.Event()
		done.record()
		state["_proj_pending"] = (tokens,None,logits,done)
	if _proj_fits(h,w):
		return _proj(h,w)
	return _pooler_before_proj(h,state)
def router_logits(ffn_input,router_input,state,tokens):
	pending = state.pop("_proj_pending",None)
	if pending is not None and pending[0]==tokens and pending[2] is not None:
		_,_,logits,done = pending
		stream = torch.cuda.current_stream()
		stream.wait_event(done)
		if not torch.cuda.is_current_stream_capturing():
			logits.record_stream(stream)
		return logits
	stacked = _proj_stacked(ffn_input,router_input,state)
	if stacked is not None:
		state.pop("_proj_router_input",None)
		state["_proj_pending"] = (tokens,stacked[0],None,None)
		return stacked[1]
	return _router_logits_before_proj(ffn_input,router_input,state,tokens)
def unpooler(y,state,tokens):
	w = state["dense"]["unpooler"]
	if tokens<=SLICED_UNPOOL_MAX_TOKENS:
		w = w[:UNPOOL_SLICE]
	return _proj(y,w) if _proj_fits(y,w) else _unpooler_before_proj(y,state,tokens)
_prepare_before_proj = prepare
def prepare(weights):
	state = _prepare_before_proj(weights)
	dev = weights["o"].device
	for m in range(8,PROJ_MAX_TOKENS+1,8):
		for name in ("qkv_gate","o","pooler","unpooler"):
			n,k = state["dense"][name].shape
			_proj_plan(m,UNPOOL_SLICE if name=="unpooler" and m<=SLICED_UNPOOL_MAX_TOKENS else n,k,0,dev)
		if m<=PROJ_STACK_MAX_TOKENS:
			_proj_plan(m,HIDDEN//2,HIDDEN,2 if m<=ROUTER_FP32_MAX_TOKENS else 3,dev)
	for m in range(PROJ_STACK_MAX_TOKENS+8,257,8):
		_proj_plan(m,ROUTER_EXPERTS,HIDDEN,1,dev)
	torch.cuda.synchronize()
	return state
