// NVFP4 MoE for Muse Spark on SM90 over i4's "wc" blocks: the persistent RS-wgmma kernel for forwards the i4 decode
// kernel does not serve.
// SPDX-License-Identifier: Apache-2.0
// SPDX-SnippetBegin: from vjeux/okc-2026 f35a41ee (okc_moe::moe_fused_persistent, publisher queue, plan_warp, gather
// layout, convert8), Copyright vjeux, Apache-2.0, via gauravjain14/muse-okc-submissions 06 (Apache-2.0). Changes:
// bulk copies of i4's wc half blocks + L2 prefetch, Marlin's operand domain, i4's k order, Marlin rounding and SiLU,
// deterministic placement, rows scattered to [T*top_k, 4096], fence.proxy.async before refills, bounded waits trap.
// SPDX-SnippetEnd
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "muse_spark_i4n_repack.cuh"

#define DEVI __device__ __forceinline__
namespace okcn {
using u32 = uint32_t;
constexpr int HID = 4096, INTER = 4096, TOPK = 8, NLOCAL = 32, KS = 64, NT1 = INTER / 64, NT2 = HID / 128;
// Replicas: slots [NLOCAL, MAXS) are pooled copies (rt[RT_POOL + slot - NLOCAL]); routing bins global ids.
constexpr int MAXS = 64, NBIN = 256, KMAX = 64, CMAX = 8, RT_ITEM = 8, RT_EXP = RT_ITEM + NBIN, RT_NC = RT_EXP + KMAX;
constexpr int RT_RANK = RT_NC + KMAX, RT_SLOT = RT_RANK + KMAX * CMAX, RT_POOL = RT_SLOT + KMAX * CMAX;
constexpr int RT_INTS = RT_POOL + MAXS - NLOCAL;
// wc block (per 256-k kc, 256 rows): 16 granules of 16 rows ([kk][g][tig][jj] words: A fragments), then scales. An
// item's tile is half a block (8 granules); a stage holds their 64-k slices ([g][kk][512 B]) and, first, the scales.
constexpr int WBB = 32768, KC = 16, SBMAX = 4096;
constexpr int SLOT = 38912, NSLOT = 5, STG = 34816, SMEM = 2048 + NSLOT * SLOT + STG, CHUNK = 256;
// barriers: full[NSLOT] @0, empty @BE, item full[2] @BI, item empty @BI + 16
constexpr int BE = 8 * NSLOT, BI = 16 * NSLOT;
constexpr unsigned long long WAIT_NS = 4000000000ull;
// L2 weight prefetch depth in kc (the ring alone keeps too few bytes in flight for weight-bound items).
constexpr int PF_KC = 3;
DEVI void bulk_pf(const void* g, u32 n) { asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(g), "r"(n) : "memory"); }

DEVI u32 sa(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEVI unsigned long long now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEVI void pdl_enter() { asm volatile("griddepcontrol.launch_dependents;\ngriddepcontrol.wait;" ::: "memory"); }
DEVI void bar_init(u32 b, u32 n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
DEVI bool bar_try(u32 b, u32 ph) {
  u32 ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\nselp.b32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(b), "r"(ph) : "memory");
  return ok;
}
DEVI void bar_wait(u32 b, u32 ph) {  // past 4 s: trap, not hang
  for (unsigned long long t0 = 0; !bar_try(b, ph);)
    if (!t0) t0 = now(); else if (now() - t0 > WAIT_NS) __trap();
}
DEVI void bar_arrive(u32 b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(b) : "memory"); }
DEVI void bar_tx(u32 b, u32 n) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
DEVI void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI void bulk_g2s(u32 d, const void* s, u32 n, u32 b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(d), "l"(s), "r"(n), "r"(b) : "memory");
}
DEVI void tma5(u32 d, const CUtensorMap* m, int c1, int c2, int c3, int c4, u32 b) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
               ::"r"(d), "l"(m), "r"(0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(b) : "memory");
}
DEVI void named_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
template <int N>
DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
DEVI uint64_t desc_sw128(u32 a) { return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62); }

template <int N>
struct WgmmaRS;  // m64nNk16 BF16 -> FP32, A from registers, B K-major 128B-swizzled in shared memory
#define OKCM_D16(i) "+f"(d[i + 0]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7]), "+f"(d[i + 8]), "+f"(d[i + 9]), "+f"(d[i + 10]), "+f"(d[i + 11]), "+f"(d[i + 12]), "+f"(d[i + 13]), "+f"(d[i + 14]), "+f"(d[i + 15])
#define OKCM_R0 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
#define OKCM_R1 ",%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define OKCM_R2 ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
#define OKCM_R3 ",%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define OKCM_R4 ",%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79"
#define OKCM_R5 ",%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95"
#define OKCM_R6 ",%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111"
#define OKCM_R7 ",%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"
#define OKCM_WGMMA(N, REGS, TAIL, PRED, ...)                                                          \
  template <>                                                                                       \
  struct WgmmaRS<N> {                                                                               \
    DEVI static void run(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc) {               \
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " PRED ", 0;\nwgmma.mma_async.sync.aligned.m64n" #N \
                   "k16.f32.bf16.bf16 {" REGS "}, " TAIL ", p, 1, 1, 0;\n}\n"                          \
                   : __VA_ARGS__                                                                    \
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));                \
    }                                                                                               \
  };
OKCM_WGMMA(32, OKCM_R0, "{%16,%17,%18,%19}, %20", "%21", OKCM_D16(0))
OKCM_WGMMA(64, OKCM_R0 OKCM_R1, "{%32,%33,%34,%35}, %36", "%37", OKCM_D16(0), OKCM_D16(16))
OKCM_WGMMA(128, OKCM_R0 OKCM_R1 OKCM_R2 OKCM_R3, "{%64,%65,%66,%67}, %68", "%69", OKCM_D16(0), OKCM_D16(16), OKCM_D16(32), OKCM_D16(48))
OKCM_WGMMA(160, OKCM_R0 OKCM_R1 OKCM_R2 OKCM_R3 OKCM_R4, "{%80,%81,%82,%83}, %84", "%85", OKCM_D16(0), OKCM_D16(16), OKCM_D16(32), OKCM_D16(48), OKCM_D16(64))
OKCM_WGMMA(192, OKCM_R0 OKCM_R1 OKCM_R2 OKCM_R3 OKCM_R4 OKCM_R5, "{%96,%97,%98,%99}, %100", "%101", OKCM_D16(0), OKCM_D16(16), OKCM_D16(32), OKCM_D16(48), OKCM_D16(64), OKCM_D16(80))
OKCM_WGMMA(256, OKCM_R0 OKCM_R1 OKCM_R2 OKCM_R3 OKCM_R4 OKCM_R5 OKCM_R6 OKCM_R7, "{%128,%129,%130,%131}, %132", "%133", OKCM_D16(0), OKCM_D16(16), OKCM_D16(32), OKCM_D16(48), OKCM_D16(64), OKCM_D16(80), OKCM_D16(96), OKCM_D16(112))

DEVI u32 u(__nv_bfloat162 v) { return *reinterpret_cast<u32*>(&v); }
DEVI __nv_bfloat162 b2(u32 v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
// Scale pair (rows g | g + 8) of slice 2 * word + hi from 8-bit bytes -> BF16 s * 2^7 (Marlin's domain).
DEVI u32 scale_pair(u32 w, int hi) { return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * 16u + 0x3F803F80u; }
// i4's S6O pair of slice kk, granule r from the lane's 3 words: 0x7800 + 16 f minus 105 << 7 = scale_pair's value.
DEVI u32 scale_s6o(const u32 (&w)[3], int kk, int r) {
  constexpr u32 M6 = 0x03F003F0u, NB = 0x00F000F0u;
  const u32 v = kk < 3 ? w[kk] >> (6 * r) : r ? ((w[1] << 4) & NB) | ((w[2] << 6) & ~NB) : ((w[0] << 4) & NB) | ((w[2] << 8) & ~NB);
  return ((v & M6) | 0x78007800u) - 0x34803480u;
}
// vjeux convert8: 8 E2M1 codes -> one k16 A fragment (Marlin's operand)
DEVI void decode(u32 q, u32 s, u32 (&a)[4]) {
  const __nv_bfloat162 sv = b2(s), slo = __low2bfloat162(sv), shi = __high2bfloat162(sv);
  constexpr u32 M = 0x81C081C0u;
  a[0] = u(__hmul2(b2(q & M), slo));
  a[1] = u(__hmul2(b2((q << 4) & M), shi));
  a[2] = u(__hmul2(b2(__funnelshift_l(q, q, 10) & M), slo));
  a[3] = u(__hmul2(b2(((q << 6) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u)), shi));
}
DEVI __nv_bfloat162 round_marlin(float lo, float hi, u32 gs) { return __hmul2(__floats2bfloat162_rn(lo, hi), b2(gs)); }

// plan: per slot 256-row tiles + a remainder (fine: 160/192), widest first
DEVI int rem_tile(int r, int fine) {
  return r == 0 ? 0 : r <= 32 ? 32 : r <= 64 ? 64 : r <= 128 ? 128 : (fine && r <= 160) ? 160 : (fine && r <= 192) ? 192 : 256;
}
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
  const bool split = !fine && r > 128 && r <= 192;
  na = split ? 128 : rem_tile(r, fine);
  nb = split ? rem_tile(r - 128, 0) : 0;
}
DEVI void plan_warp(const int* cnts, int ns, int* offsets, int4* tiles, int* ntiles, int fine, int lane) {
  int full[2], r[2], nr[2], nb[2], cnt[2][10], incl[2][10], tot[10], cbase[8], acc = 0;  // lane: slots lane, lane + 32
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int c = lane + 32 * h < ns ? cnts[lane + 32 * h] : 0;
    full[h] = c >> 8, r[h] = c & 255;
    rem_tiles(r[h], fine, nr[h], nb[h]);
    cnt[h][0] = full[h] * 256 + nr[h] + nb[h];
    for (int k = 0; k < 8; ++k) cnt[h][1 + k] = (k == 0 ? full[h] : 0) + (nr[h] == 256 - 32 * k) + (nb[h] == 256 - 32 * k);
    cnt[h][9] = full[h] + (nr[h] > 0) + (nb[h] > 0);
  }
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    int t[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int v = cnt[h][k];
      for (int o = 1; o < 32; o <<= 1) {
        const int a = __shfl_up_sync(~0u, v, o);
        if (lane >= o) v += a;
      }
      incl[h][k] = v;
      t[h] = __shfl_sync(~0u, v, 31);
    }
    incl[1][k] += t[0];
    tot[k] = t[0] + t[1];
  }
  const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6];
  if (lane == 0) *ntiles = tot[9];
#pragma unroll
  for (int k = 0; k < 8; ++k) cbase[k] = k == 6 ? 0 : acc, acc = k == 5 ? 0 : acc + tot[1 + k];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int e = lane + 32 * h, r0 = incl[h][0] - cnt[h][0], rt = r0 + 256 * full[h];
    if (e < ns) offsets[e] = r0;
    for (int i = 0; i < full[h]; ++i) tiles[incl[h][1] - cnt[h][1] + i] = make_int4(e, r0 + 256 * i, 256, 256);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int pos = (k >= 6 ? B : 0) + cbase[k] + incl[h][1 + k] - 1;
      if (nr[h] == 256 - 32 * k) tiles[pos - (nb[h] == nr[h])] = make_int4(e, rt, nr[h], nb[h] ? nr[h] : r[h]);
      if (nb[h] == 256 - 32 * k) tiles[pos] = make_int4(e, rt + nr[h], nb[h], r[h] - nr[h]);
    }
  }
}

// count: bins, per-chunk counts, each pair's rank among its chunk's pairs of the bin
__global__ void __launch_bounds__(256) count_kernel(const int* ids, const int* emap, int nmap, int nbin, int P, int* lid,
                                                    int* crank, int* ccount) {
  __shared__ int s_cnt[8][NBIN];
  pdl_enter();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, i = blockIdx.x * CHUNK + tid;
  for (int j = tid; j < 8 * NBIN; j += 256) (&s_cnt[0][0])[j] = 0;
  int l = -1;
  if (i < P) {
    const int gid = ids[i];
    l = gid >= 0 && gid < nmap ? (emap ? emap[gid] : gid) : -1;
    lid[i] = l = l < nbin ? l : -1;
  }
  __syncthreads();
  const unsigned peers = __match_any_sync(~0u, l);
  const int rank = __popc(peers & ((1u << lane) - 1u));
  if (l >= 0 && rank == 0) s_cnt[warp][l] = __popc(peers);
  __syncthreads();
  if (l >= 0) {
    int r = rank;
    for (int w = 0; w < warp; ++w) r += s_cnt[w][l];
    crank[i] = r;
  }
  for (int e = tid; e < nbin; e += 256) {
    int c = 0;
    for (int w = 0; w < 8; ++w) c += s_cnt[w][e];
    ccount[blockIdx.x * nbin + e] = c;
  }
}

// rt = {K, nhome, me, ranks, alpha, ...} + item_of[expert] + per item expert, copy count, copies (rank, slot; home
// first). All ranks split alike (expert_replicas.split_reference); a copy's pairs are a run in route order.
DEVI void balance(const int* rt, int nbin, const int* tot, int* slot, int* load, int* ord, int* split,
                  unsigned long long* stats, int tid) {
  const int K = rt[0], nh = rt[1], me = rt[2], alpha = rt[4];
  for (int e = tid; e < nbin; e += 1024) {
    const int n = tot[e], home = e / nh;
    if (stats && home == me && n) atomicAdd(stats + e, (unsigned long long)n);
    if (rt[RT_ITEM + e] >= 0) continue;
    if (n) atomicAdd(load + home, n + alpha);
    if (home == me) slot[e - me * nh] = n;
  }
  if (tid < K) {
    const int n = tot[rt[RT_EXP + tid]];
    int r = 0;
    for (int j = 0; j < K; ++j) r += tot[rt[RT_EXP + j]] > n || (tot[rt[RT_EXP + j]] == n && j < tid);
    ord[r] = tid;
  }
  __syncthreads();
  if (tid != 0) return;
  for (int t = 0; t < K; ++t) {
    const int j = ord[t], nc = rt[RT_NC + j], n = tot[rt[RT_EXP + j]], *rk = rt + RT_RANK + j * CMAX;
    int idx[CMAX], L[CMAX], c_i[CMAX], sum, m = 1;
    for (int i = 0; i < nc; ++i) {  // copies by load, ties in copy order
      int k = i;
      for (; k > 0 && L[k - 1] > load[rk[i]]; --k) L[k] = L[k - 1], idx[k] = idx[k - 1];
      L[k] = load[rk[i]], idx[k] = i, c_i[i] = 0;
    }
    sum = L[0];
    for (int c = 2; n && c <= nc && (sum + L[c - 1] + n + c * alpha) / c - alpha - L[c - 1] >= 1; ++c) sum += L[c - 1], m = c;
    const int S = sum + n + m * alpha, W = S / m, rem = S - W * m;
    for (int i = 0; i < m && n; ++i) c_i[idx[i]] = W - alpha - L[i] + (i < rem), load[rk[idx[i]]] = W + (i < rem);
    int* sp = split + j * (CMAX + 1);
    sp[0] = 0;
    for (int i = 0; i < nc; ++i) {
      sp[i + 1] = sp[i] + c_i[i];
      if (rk[i] == me) slot[rt[RT_SLOT + j * CMAX + i]] = c_i[i];
    }
  }
}

// plan: per-bin chunk prefix, per-slot counts, tile plan, zeroed queue counters
__global__ void __launch_bounds__(1024) plan_kernel(const int* ccount, int nchunk, int nbin, int* cbase, int* counts,
                                                    int* offsets, int4* tiles, int* ntiles, int* ctrl, int nctrl, int fine,
                                                    const int* rt, int* split, unsigned long long* stats) {
  __shared__ int s_tot[NBIN], s_slot[MAXS], s_load[32], s_ord[KMAX], s_part[4][NBIN];
  pdl_enter();
  const int tid = threadIdx.x, lane = tid & 31;
  for (int i = tid; i < nctrl; i += 1024) ctrl[i] = 0;
  // Thread (q, e) scans chunk quarter q of bin e, 8 loads in flight
  const int e = tid % NBIN, q = tid / NBIN, c0 = q * nchunk / 4, c1 = (q + 1) * nchunk / 4;
  auto scan = [&](int run, bool store) {
    for (int c = c0; e < nbin && c < c1; c += 8) {
      int v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = c + i < c1 ? ccount[(c + i) * nbin + e] : 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (store && c + i < c1) cbase[(c + i) * nbin + e] = run;
        run += v[i];
      }
    }
    return run;
  };
  s_part[q][e] = scan(0, false);
  __syncthreads();
  int run = 0;
  for (int j = 0; j < q; ++j) run += s_part[j][e];
  run = scan(run, true);
  if (q == 3 && e < nbin) s_tot[e] = run;
  if (tid < MAXS) s_slot[tid] = 0;
  if (tid < 32) s_load[tid] = 0;
  __syncthreads();
  if (!rt && tid < nbin) s_slot[tid] = s_tot[tid];
  if (rt) balance(rt, nbin, s_tot, s_slot, s_load, s_ord, split, stats, tid);
  __syncthreads();
  const int ns = rt ? MAXS : nbin;
  if (tid < ns) counts[tid] = s_slot[tid];
  if (tid < 32) plan_warp(s_slot, ns, offsets, tiles, ntiles, fine, lane);
}

// gather: one CTA per token; each local route's row to its tile slot (128 B swizzle), k in i4's order: chunk c of a
// k-block holds bf16 pairs c, 8 + c, 16 + c, 24 + c. Replicas: global id -> this rank's slot (or -1) and position.
__global__ void __launch_bounds__(256) gather_kernel(int tok0, const __nv_bfloat16* x, int* lid, const int* crank,
                                                     const int* cbase, int nbin, const int* counts, const int* offsets,
                                                     uint8_t* xt, int* row_pair, int fine, const int* rt, const int* split) {
  __shared__ long long mrow[TOPK];
  __shared__ int mn[TOPK], mlr[TOPK];
  pdl_enter();
  const int tok = tok0 + blockIdx.x, tid = threadIdx.x, kb = tid >> 2, ch = 2 * (tid & 3);
  const uint2* src = reinterpret_cast<const uint2*>(x + (size_t)tok * HID + kb * 64) + (tid & 3);
  const uint2 a = src[0], b = src[4], c = src[8], d = src[12];
  const uint4 v0 = make_uint4(a.x, b.x, c.x, d.x), v1 = make_uint4(a.y, b.y, c.y, d.y);
  if (tid < TOPK) {
    const int pair = tok * TOPK + tid;
    int l = lid[pair], ps = l >= 0 ? cbase[(pair / CHUNK) * nbin + l] + crank[pair] : 0;
    mn[tid] = 0;
    if (rt && l >= 0) {
      const int j = rt[RT_ITEM + l], nh = rt[1], me = rt[2];
      if (j < 0) {
        l = l / nh == me ? l - me * nh : -1;
      } else {
        const int* sp = split + j * (CMAX + 1);
        int i = 0;
        while (i < CMAX - 1 && ps >= sp[i + 1]) ++i;
        ps -= sp[i];
        l = rt[RT_RANK + j * CMAX + i] == me ? rt[RT_SLOT + j * CMAX + i] : -1;
      }
      lid[pair] = l;
    }
    if (l >= 0) {
      const int c = counts[l], tl = ps >> 8;
      int nr, nb;
      rem_tiles(c & 255, fine, nr, nb);
      int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < (c >> 8) ? 256 : nr;
      if (tl >= (c >> 8) && nb && lr >= nr) row0 += nr, lr -= nr, n = nb;
      row_pair[row0 + lr] = pair;
      mrow[tid] = (long long)row0 * 8192 + lr * 128, mn[tid] = n, mlr[tid] = lr;
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    if (mn[k] == 0) continue;
    uint8_t* p = xt + mrow[k] + (size_t)kb * mn[k] * 128;
    *reinterpret_cast<uint4*>(p + ((ch ^ (mlr[k] & 7)) << 4)) = v0;
    *reinterpret_cast<uint4*>(p + (((ch + 1) ^ (mlr[k] & 7)) << 4)) = v1;
  }
}

struct FusedArgs {
  CUtensorMap tm[2][2][2];  // [pool][w2][kps == 2]
  const uint8_t *w13, *w2, *p13, *p2;  // wc blocks; replica pool (same layout)
  const int* pool;  // replica slot - NLOCAL -> pool index
  long long e13, e2, pe13, pe2;  // bytes per expert: home, pool slot
  int sb;  // scale bytes per block: 4096 or 3072 (S6O)
  const uint8_t* xt;
  uint8_t *inter, *out;
  const int4* tiles;
  const int *ntiles, *row_pair;
  const uint16_t *gs13, *gs2;
  int *counter, *done;
  long long peers[8];  // opairs > 0: route row p goes to rank p / opairs's buffer, row p % opairs
  int opairs;
};
DEVI int kps_for(int n) { return n >= 128 ? 1 : n >= 64 ? 2 : 4; }  // k-blocks per ring stage
// smem: counters @240 (published), @244 (consumer count), @248 (read); queue @256 (8 entries); items @512.
DEVI void enqueue(volatile long long* q, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {
  volatile int* cnt = reinterpret_cast<volatile int*>(q) - 3;
  const int n = *cnt;
  volatile long long* e = q + 4 * (n & 7);
  volatile int* ei = reinterpret_cast<volatile int*>(e);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  ei[4] = kind;
  ei[5] = amount;
  ei[6] = row0;
  ei[7] = nreal;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(sa((const void*)(q - 2))), "r"(n + 1) : "memory");
}
DEVI void wait_staging_free(volatile long long* q) {
  const int n = *(reinterpret_cast<volatile int*>(q) - 3);
  const unsigned long long t0 = now();
  for (int f;;) {
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(sa((const void*)(reinterpret_cast<volatile int*>(q) - 2))) : "memory");
    if (f >= n) break;
    if (now() - t0 > WAIT_NS) __trap();
  }
}
DEVI void scatter_rows(const FusedArgs& fa, uint8_t* dst, const uint8_t* stg, int row0, int ntok, int nreal, int t0, int step) {
  for (int i = t0; i < ntok * 16; i += step)  // staging rows -> pair rows
    if ((i >> 4) < nreal) {
      const int p = __ldg(fa.row_pair + row0 + (i >> 4));
      uint8_t* o = fa.opairs ? reinterpret_cast<uint8_t*>(fa.peers[p / fa.opairs]) + (dst - fa.out) +
                                   (size_t)(p % fa.opairs) * 8192
                             : dst + (size_t)p * 8192;
      *reinterpret_cast<uint4*>(o + (i & 15) * 16) = *reinterpret_cast<const uint4*>(stg + (i >> 4) * 272 + (i & 15) * 16);
    }
}

template <int N>
DEVI void consumer_item(const FusedArgs& fa, bool g1, uint8_t* ring, uint8_t* stg, u32 bars, int& slot, u32& ph,
                        int e, int row0, int ntile, int nreal, int* done, volatile long long* pubq) {
  constexpr int KPS = N >= 128 ? 1 : N >= 64 ? 2 : 4, XB = N * 128, COFF = KPS * XB;
  constexpr int NACC = N <= 32 ? 4 : N <= 128 ? 2 : 1, NA = NACC > 1 ? N / 2 : 1, NB = NACC > 2 ? N / 2 : 1;
  const int ct = threadIdx.x - 128, wg = ct >> 7, w = (ct >> 5) & 3, lane = ct & 31, g = lane >> 2;
  const int q = wg * 4 + w, qoff = q * KPS * 512 + lane * 16;  // granule q: the warp's 16 rows
  const int soff = KPS * 4096 + (fa.sb == 3072 ? (q >> 1) * 384 + lane * 12 : q * 256 + lane * 8);
  float acc[N / 2] = {}, acc2[NA] = {}, acc3[NB] = {}, acc4[NB] = {};
  u32 af[N <= 128 ? 8 : 2][4], sw[3];
  int prev = -1;
  uint8_t* st = ring;
  // N <= 128: one commit group per slice, chains alternate by parity; kc_c: slice index in its kc
  auto kblock = [&](auto par_c, auto kc_c) {
    constexpr int par = decltype(par_c)::value, kkc = decltype(kc_c)::value, kk = KPS == 4 ? kkc : KPS == 2 ? par : 0;
    if (kk == 0) {
      st = ring + slot * SLOT;
      bar_wait(bars + 8 * slot, ph);  // activations and weights landed
    }
    if (kkc == 0) {  // the kc's scales ride in its first stage
      const u32* sp = reinterpret_cast<const u32*>(st + COFF + soff);
      sw[0] = sp[0], sw[1] = sp[1], sw[2] = fa.sb == 3072 ? sp[2] : 0u;
    }
    const uint4 q4 = *reinterpret_cast<const uint4*>(st + COFF + qoff + kk * 512);
    const u32 qs[4] = {q4.x, q4.y, q4.z, q4.w};
    const u32 sc = fa.sb == 3072 ? scale_s6o(sw, kkc, q & 1) : scale_pair(sw[kkc >> 1], kkc & 1);
    const uint64_t desc = desc_sw128(sa(st + kk * XB));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      u32(&a)[4] = af[N <= 128 ? par * 4 + j : j & 1];
      decode(qs[j], sc, a);
      if (N <= 128 && j < 3) continue;
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int i = N <= 128 ? 0 : j; i <= j; ++i) {
        u32(&ai)[4] = af[N <= 128 ? par * 4 + i : i & 1];
        if constexpr (NACC == 4) WgmmaRS<N>::run(par ? ((i & 1) ? acc4 : acc2) : ((i & 1) ? acc3 : acc), ai, desc + 2 * i);
        else if constexpr (NACC == 2) WgmmaRS<N>::run(par ? acc2 : acc, ai, desc + 2 * i);
        else WgmmaRS<N>::run(acc, ai, desc + 2 * i);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      wg_wait<1>();
      if (kk == 0 && (N <= 128 || j == 0) && prev >= 0) bar_arrive(bars + BE + 8 * prev);  // previous stage done
    }
    if (kk == KPS - 1) {
      prev = slot;
      if (++slot == NSLOT) slot = 0, ph ^= 1;
    }
  };
  using I0 = std::integral_constant<int, 0>;
  using I1 = std::integral_constant<int, 1>;
  for (int kb = 0; kb < KS; kb += 4)
    kblock(I0{}, I0{}), kblock(I1{}, I1{}), kblock(I0{}, std::integral_constant<int, 2>{}), kblock(I1{}, std::integral_constant<int, 3>{});
  wg_wait<0>();
  bar_arrive(bars + BE + 8 * prev);
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    if constexpr (NACC == 4) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
    if constexpr (NACC == 2) acc[i] += acc2[i];
  }
  const u32 gs = (g1 ? fa.gs13[e] : fa.gs2[e]) * 0x10001u;
  if (ct == 0) wait_staging_free(pubq);
  named_sync();
  if (g1) {  // rows g / g + 8 = gate / up: silu_and_mul in registers, stored in i4's k order (lanes g, g ^ 1 swap)
    const int t = lane & 3, odd = g & 1, cq = 4 * (q & 1) + (g >> 1);
#pragma unroll
    for (int n = 0; n < N / 8; ++n) {
      const float* p = acc + 4 * n;
      const __nv_bfloat162 gt = round_marlin(p[0], p[1], gs), up = round_marlin(p[2], p[3], gs);
      const float x0 = __low2float(gt), x1 = __high2float(gt);
      const u32 r = u(__floats2bfloat162_rn(x0 / (1.0f + expf(-x0)) * __low2float(up), x1 / (1.0f + expf(-x1)) * __high2float(up)));
      const u32 o = __shfl_xor_sync(~0u, r, 4);
      const int tok = 8 * n + 2 * t + odd;
      *reinterpret_cast<u32*>(stg + tok * 128 + ((cq ^ (tok & 7)) << 4) + 4 * (q >> 1)) =
          odd ? __byte_perm(o, r, 0x7632) : __byte_perm(r, o, 0x5410);
    }
    fence_async();  // shared stores before the publisher's bulk copy
    named_sync();
    if (ct == 0) enqueue(pubq, fa.inter + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
    return;
  }
  auto half_out = [&](auto half_c, auto nj_c) {
    constexpr int half = decltype(half_c)::value, NJ = decltype(nj_c)::value;
    if (half) named_sync();
#pragma unroll
    for (int j2 = 0; j2 < NJ / 2; ++j2) {
      const float* p = acc + 4 * (2 * j2 + half * 16);
      const u32 r[4] = {u(round_marlin(p[0], p[1], gs)), u(round_marlin(p[2], p[3], gs)),
                        u(round_marlin(p[4], p[5], gs)), u(round_marlin(p[6], p[7], gs))};
      const int m = lane >> 3, tl = 8 * (2 * j2 + (m >> 1)) + (lane & 7);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   ::"r"(sa(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2)), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    const int nr = min(max(nreal - half * 128, 0), 8 * NJ);
    named_sync();
    if (half == (N > 128 ? 1 : 0)) {
      if (ct == 0) enqueue(pubq, fa.out + (size_t)ntile * 256, nullptr, 1, 8 * NJ, row0 + half * 128, nr);
    } else {
      scatter_rows(fa, fa.out + (size_t)ntile * 256, stg, row0 + half * 128, 8 * NJ, nr, ct, 256);
    }
  };
  half_out(std::integral_constant<int, 0>{}, std::integral_constant<int, (N > 128 ? 16 : N / 8)>{});
  if constexpr (N > 128) half_out(std::integral_constant<int, 1>{}, std::integral_constant<int, (N - 128) / 8>{});
}

// One CTA per SM. Items: (tile, 64 columns) of GEMM1, then (tile, 128 columns) of GEMM2 after its tile's GEMM1
// items. Warp 0 lane 0 produces, warp 1 publishes, warps 2-3 idle.
__global__ void __launch_bounds__(384, 1) fused_kernel(const __grid_constant__ FusedArgs fa) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* base = smem_raw + (((sa(smem_raw) + 1023) & ~1023u) - sa(smem_raw));
  const u32 bars = sa(base);
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t *ring = base + 1024, *stg = ring + NSLOT * SLOT;
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    for (int i = 240; i < 252; i += 4) *reinterpret_cast<volatile int*>(base + i) = 0;
    for (int s = 0; s < NSLOT; ++s) bar_init(bars + 8 * s, 1), bar_init(bars + BE + 8 * s, 256);
    for (int k = 0; k < 2; ++k) bar_init(bars + BI + 8 * k, 1), bar_init(bars + BI + 16 + 8 * k, 256);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_enter();
  const int n1 = *fa.ntiles * NT1, nitems = n1 + *fa.ntiles * NT2;
  int slot = 0, k = 0;
  u32 ph = 0, iph = 0;
  auto next_item = [&]() {  // item ring: one producer, 256 consumer readers
    bar_wait(bars + BI + 8 * k, iph);
    const int item = iring[k];
    named_sync();
    bar_arrive(bars + BI + 16 + 8 * k);
    k ^= 1, iph ^= k == 0;
    return item;
  };
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (threadIdx.x == 0) {  // producer: work queue, TMA of weights, bulk copy of activations
      for (;;) {
        bar_wait(bars + BI + 16 + 8 * k, iph ^ 1);
        const int item = atomicAdd(fa.counter, 1);
        iring[k] = item;
        bar_arrive(bars + BI + 8 * k);
        k ^= 1, iph ^= k == 0;
        if (item >= nitems) break;
        const bool first = item < n1;
        const int it2 = first ? item : item - n1, tile = it2 / (first ? NT1 : NT2), nt = it2 % (first ? NT1 : NT2);
        const int4 ti = fa.tiles[tile];
        const int kps = kps_for(ti.z), xb = ti.z * 128;
        const bool home = ti.x < NLOCAL;
        const long long ws = home ? ti.x : fa.pool[ti.x - NLOCAL];
        const int sbh = fa.sb / 2, bb = WBB + fa.sb;
        const long long kcb = (long long)(first ? NT1 : NT2) / 2 * bb;  // one kc
        const uint8_t* wexp = first ? (home ? fa.w13 + ws * fa.e13 : fa.p13 + ws * fa.pe13)
                                    : (home ? fa.w2 + ws * fa.e2 : fa.p2 + ws * fa.pe2);
        const uint8_t* whalf = wexp + (size_t)(nt >> 1) * bb + (nt & 1) * (WBB / 2);
        const uint8_t* shalf = wexp + (size_t)(nt >> 1) * bb + WBB + (nt & 1) * sbh;
        const CUtensorMap* tm = &fa.tm[!home][!first][kps == 2];
        const int nb = (first ? NT1 : NT2) / 2;
        for (int c = 0; c < PF_KC; ++c)  // before the wait below
          bulk_pf(whalf + c * kcb, WBB / 2), bulk_pf(shalf + c * kcb, sbh);
        if (!first) {  // GEMM2: wait for the tile's GEMM1 slices (GPU-scope acquire)
          const unsigned long long t0 = now();
          for (int v;;) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
            if (v >= NT1) break;
            if (now() - t0 > WAIT_NS) __trap();
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const uint8_t* xsrc = (first ? fa.xt : fa.inter) + (size_t)ti.y * 8192;
        for (int s = 0; s < KS / kps; ++s) {
          bar_wait(bars + BE + 8 * slot, ph ^ 1);
          fence_async();  // slot reads before the async refill
          const u32 full = bars + 8 * slot, dst = sa(ring + slot * SLOT);
          const int kc = s * kps >> 2, kk0 = s * kps & 3;
          bar_tx(full, kps * (xb + 4096) + (kk0 == 0 ? sbh : 0));
          bulk_g2s(dst, xsrc + (size_t)s * kps * xb, kps * xb, full);
          if (kk0 == 0 && kc + PF_KC < KC) bulk_pf(whalf + (kc + PF_KC) * kcb, WBB / 2), bulk_pf(shalf + (kc + PF_KC) * kcb, sbh);
          if (kps == 4) bulk_g2s(dst + kps * xb, whalf + kc * kcb, WBB / 2, full);
          else tma5(dst + kps * xb, tm, kk0, 8 * (nt & 1), kc * nb + (nt >> 1), (int)ws, full);
          if (kk0 == 0) bulk_g2s(dst + kps * (xb + 4096), shalf + kc * kcb, sbh, full);
          if (++slot == NSLOT) slot = 0, ph ^= 1;
        }
      }
    } else if (threadIdx.x < 64 && threadIdx.x >= 32) {  // publisher
      const int lane = threadIdx.x - 32;
      const unsigned long long t0 = now();
      for (int seen = 0, r = 0; r >= 0;) {
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(sa(base + 240)) : "memory");
        r = __shfl_sync(~0u, r, 0);
        for (; seen < (r < 0 ? -r - 1 : r); ++seen) {
          volatile long long* en = pubq + 4 * (seen & 7);
          volatile int* ei = reinterpret_cast<volatile int*>(en);
          uint8_t* dst = reinterpret_cast<uint8_t*>(en[0]);
          int* d = reinterpret_cast<int*>(en[1]);
          if (ei[4] == 0 && lane == 0) {
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\ncp.async.bulk.commit_group;\n"
                         "cp.async.bulk.wait_group.read 0;" ::"l"(dst), "r"(sa(stg)), "r"(ei[5]) : "memory");
          } else if (ei[4] != 0) {
            scatter_rows(fa, dst, stg, ei[6], ei[5], ei[7], lane, 32);
          }
          __syncwarp();
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(sa(base + 248)), "r"(seen + 1) : "memory");
          if (lane == 0 && d) {  // writes done, then release the tile's counter
            asm volatile("cp.async.bulk.wait_group 0;\nfence.proxy.async.global;\nfence.acq_rel.gpu;" ::: "memory");
            atomicAdd(d, 1);
          }
        }
        if (r >= 0 && now() - t0 > 16 * WAIT_NS) __trap();
        if (r >= 0) __nanosleep(64);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      if (fa.opairs) __threadfence_system();  // peer rows visible before the host's barrier
    }  // warps 2-3: nothing
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  for (int item; (item = next_item()) < nitems;) {
    const bool first = item < n1;
    const int it2 = first ? item : item - n1, tile = it2 / (first ? NT1 : NT2), nt = it2 % (first ? NT1 : NT2);
    const int4 ti = fa.tiles[tile];
#define OKCM_ITEM(NN) consumer_item<NN>(fa, first, ring, stg, bars, slot, ph, ti.x, ti.y, nt, ti.w, first ? fa.done + tile : nullptr, pubq)
    switch (ti.z) {
      case 32: OKCM_ITEM(32); break;
      case 64: OKCM_ITEM(64); break;
      case 128: OKCM_ITEM(128); break;
      case 160: OKCM_ITEM(160); break;
      case 192: OKCM_ITEM(192); break;
      default: OKCM_ITEM(256); break;
    }
  }
  if (threadIdx.x == 128)  // the publisher drains its queue and exits
    asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(sa(base + 240)), "r"(-(*reinterpret_cast<volatile int*>(base + 244) + 1)) : "memory");
  if (fa.opairs) __threadfence_system();
}
}  // namespace okcn

#ifndef OKCN_NO_TORCH
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

namespace {
template <typename K, typename... A>
void launch(K k, int grid, int block, size_t smem, bool pdl, A... args) {
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid), cfg.blockDim = dim3(block), cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream(), cfg.attrs = attr, cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, args...));
}
// m[kps - 1] over wc blocks: dims (128 words, 4 slices, 16 granules, kc x blocks, slots); box: kps slices x 8 granules
void encode_weights(CUtensorMap (&m)[2], void* p, int64_t slots, int64_t stride, int64_t n, int64_t sb) {
  static const auto fn = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(!cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &q) && sym);
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  const cuuint64_t dim[5] = {128, 4, 16, (cuuint64_t)(okcn::KC * n / 256), (cuuint64_t)slots};
  const cuuint64_t gst[4] = {512, 2048, (cuuint64_t)(okcn::WBB + sb), (cuuint64_t)stride};
  const cuuint32_t es[5] = {1, 1, 1, 1, 1};
  for (cuuint32_t k = 0; k < 2; ++k) {
    const cuuint32_t box[5] = {128, k + 1, 8, 1, 1};
    TORCH_CHECK(!fn(&m[k], CU_TENSOR_MAP_DATA_TYPE_UINT32, 5, p, dim, gst, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
                "cuTensorMapEncodeTiled failed for the native expert weights");
  }
}
}  // namespace

void moe_init() {
  C10_CUDA_CHECK(cudaFuncSetAttribute(okcn::fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, okcn::SMEM));
}

// Per-route outputs [T * 8, 4096] (non-local rows unwritten) and local ids (-1: not local); expert_map: global ->
// local, or empty. With a replica table rt, topk_ids are global, local ids are slots (pool p13 / p2), stats counts.
std::vector<torch::Tensor> moe_forward(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor expert_map,
                                       torch::Tensor w13, torch::Tensor w13_gs, torch::Tensor w2, torch::Tensor w2_gs,
                                       bool s6, int64_t num_sms, torch::Tensor rt, torch::Tensor stats, torch::Tensor p13,
                                       torch::Tensor p2, std::vector<int64_t> ready, std::vector<int64_t> peers, int64_t opairs) {
  using namespace okcn;
  const bool rep = rt.numel() > 0;
  const int64_t E = w13.size(0), T = x.size(0), P = T * TOPK, nch = (P + CHUNK - 1) / CHUNK, NS = rep ? MAXS : E;
  const int64_t nbin = rep ? expert_map.numel() : E, maxrows = P + NS * 256, maxtiles = P / 32 + 2 * NS;
  const int64_t sb = s6 ? 3072 : SBMAX, e13 = (int64_t)KC * (2 * INTER / 256) * (WBB + sb), e2 = (int64_t)KC * (HID / 256) * (WBB + sb);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(1) == HID && topk_ids.numel() == P &&
                  topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous() && E >= 1 &&
                  E <= NLOCAL && (!rep || E == NLOCAL) && w13.numel() == E * e13 && w2.numel() == E * e2 &&
                  w13.scalar_type() == at::kByte && w2.scalar_type() == at::kByte && w13.is_contiguous() &&
                  w2.is_contiguous() && w13_gs.scalar_type() == at::kBFloat16 &&
                  w2_gs.scalar_type() == at::kBFloat16 && w13_gs.numel() >= NS && w2_gs.numel() >= NS,
              "not Muse Spark's native NVFP4 experts");
  TORCH_CHECK(!rep || (rt.scalar_type() == at::kInt && rt.numel() == RT_INTS && nbin <= NBIN && p13.is_contiguous() &&
                       p2.is_contiguous() && p13.dim() == 2 && p2.dim() == 2 && p13.size(0) == p2.size(0) &&
                       p13.size(1) >= e13 && p2.size(1) >= e2 && (stats.numel() == 0 || stats.numel() == nbin)),
              "bad expert replica table or pool");
  const bool map = expert_map.numel() > 0 && !rep;
  TORCH_CHECK(peers.size() <= 8 && (!opairs || (int64_t)peers.size() * opairs >= P), "bad route-row peers");
  const int fine = T >= 2048;
  auto i32 = x.options().dtype(at::kInt);
  auto lid_t = torch::empty({P}, i32), tiles_t = torch::empty({maxtiles, 4}, i32);
  auto ints = torch::empty({P + 2 * nch * nbin + 2 * MAXS + 2 + maxtiles + maxrows + KMAX * (CMAX + 1)}, i32);
  int *lid = lid_t.data_ptr<int>(), *crank = ints.data_ptr<int>(), *ccount = crank + P, *cbase = ccount + nch * nbin;
  int *counts = cbase + nch * nbin, *offsets = counts + MAXS, *ntiles = offsets + MAXS, *ctrl = ntiles + 1;
  int *row_pair = ctrl + 1 + maxtiles, *split = row_pair + maxrows;
  const int* rtp = rep ? rt.data_ptr<int>() : nullptr;
  auto* st = rep && stats.numel() ? reinterpret_cast<unsigned long long*>(stats.data_ptr<int64_t>()) : nullptr;
  int4* tiles = reinterpret_cast<int4*>(tiles_t.data_ptr<int>());
  auto xt = torch::empty({maxrows, HID}, x.options()), inter = torch::empty({maxrows, INTER}, x.options());
  auto out = torch::empty({opairs ? 1 : P, HID}, x.options());  // opairs: rows go to the peers
  launch(count_kernel, (int)nch, 256, 0, false, (const int*)topk_ids.data_ptr<int>(),
         map ? (const int*)expert_map.data_ptr<int>() : nullptr, (int)(map || rep ? expert_map.numel() : E), (int)nbin,
         (int)P, lid, crank, ccount);
  launch(plan_kernel, 1, 1024, 0, true, (const int*)ccount, (int)nch, (int)nbin, cbase, counts, offsets, tiles, ntiles,
         ctrl, (int)(1 + maxtiles), fine, rtp, split, st);
  // ready: (CUDA event, first, end token) triples: x lands by parts on another stream; each part is gathered once
  // its event fired, after the routing plan
  const std::vector<int64_t> parts = ready.empty() ? std::vector<int64_t>{0, 0, T} : ready;
  int64_t covered = 0;
  for (size_t i = 0; i + 2 < parts.size(); i += 3) covered += parts[i + 2] - parts[i + 1];
  TORCH_CHECK(parts.size() % 3 == 0 && covered == T, "bad gather parts");
  for (size_t i = 0; i < parts.size(); i += 3) {
    if (parts[i])
      C10_CUDA_CHECK(cudaStreamWaitEvent(at::cuda::getCurrentCUDAStream(), reinterpret_cast<cudaEvent_t>(parts[i]), 0));
    if (parts[i + 2] > parts[i + 1])
      launch(gather_kernel, (int)(parts[i + 2] - parts[i + 1]), 256, 0, ready.empty(), (int)parts[i + 1],
             (const __nv_bfloat16*)x.data_ptr(), lid, (const int*)crank, (const int*)cbase, (int)nbin,
             (const int*)counts, (const int*)offsets, (uint8_t*)xt.data_ptr(), row_pair, fine, rtp, (const int*)split);
  }
  FusedArgs fa = {};
  encode_weights(fa.tm[0][0], w13.data_ptr(), E, e13, 2 * INTER, sb), encode_weights(fa.tm[0][1], w2.data_ptr(), E, e2, HID, sb);
  if (rep) {
    encode_weights(fa.tm[1][0], p13.data_ptr(), p13.size(0), p13.size(1), 2 * INTER, sb);
    encode_weights(fa.tm[1][1], p2.data_ptr(), p2.size(0), p2.size(1), HID, sb);
  }
  fa.w13 = w13.data_ptr<uint8_t>(), fa.w2 = w2.data_ptr<uint8_t>();
  fa.p13 = rep ? p13.data_ptr<uint8_t>() : nullptr, fa.p2 = rep ? p2.data_ptr<uint8_t>() : nullptr;
  fa.pool = rep ? rtp + RT_POOL : nullptr;
  fa.e13 = e13, fa.e2 = e2, fa.pe13 = rep ? p13.size(1) : 0, fa.pe2 = rep ? p2.size(1) : 0, fa.sb = (int)sb;
  fa.xt = (const uint8_t*)xt.data_ptr(), fa.inter = (uint8_t*)inter.data_ptr(), fa.out = (uint8_t*)out.data_ptr();
  fa.tiles = tiles, fa.ntiles = ntiles, fa.row_pair = row_pair, fa.counter = ctrl, fa.done = ctrl + 1;
  fa.gs13 = (const uint16_t*)w13_gs.data_ptr(), fa.gs2 = (const uint16_t*)w2_gs.data_ptr();
  for (size_t i = 0; i < peers.size(); ++i) fa.peers[i] = peers[i];
  fa.opairs = (int)opairs;
  launch(fused_kernel, (int)num_sms, 384, (size_t)SMEM, true, fa);
  return {out, lid_t};
}

// One expert matrix, checkpoint NVFP4 -> wc blocks. Flags: 1 a scale is negative or NaN, 2 (s6) not 6-bit encodable.
int64_t moe_repack(torch::Tensor codes, torch::Tensor sf, torch::Tensor out, bool gated, bool s6) {
  using namespace okcn;
  const int64_t N = codes.size(0);
  TORCH_CHECK(codes.is_cuda() && codes.scalar_type() == at::kByte && codes.is_contiguous() && N % 256 == 0 &&
              codes.size(1) == i4n::K / 2 && (!gated || N == 2 * INTER));
  TORCH_CHECK(sf.element_size() == 1 && sf.is_contiguous() && sf.numel() == N * i4n::K / 16);
  TORCH_CHECK(out.scalar_type() == at::kByte && out.is_contiguous() &&
              out.numel() == (int64_t)KC * (N / 256) * (WBB + (s6 ? 3072 : SBMAX)));
  auto bad = torch::zeros({1}, codes.options().dtype(at::kInt));
  cudaStream_t st = at::cuda::getCurrentCUDAStream(codes.device().index());
  i4n::repack_kernel<<<dim3(KC, (unsigned)(N / 256)), 256, 0, st>>>(
      codes.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(sf.data_ptr()), out.data_ptr<uint8_t>(), (int)N,
      gated ? 1 : 0, s6 ? 1 : 0, bad.data_ptr<int>());
  C10_CUDA_CHECK(cudaGetLastError());
  return bad.item<int>();
}
#endif
