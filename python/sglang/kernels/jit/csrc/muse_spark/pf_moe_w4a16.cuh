// SM90 prefill routed experts: routing, gather into an expert-sorted layout, one persistent kernel for both grouped GEMMs
// (256 weight rows x <= 128 tokens per tile; a producer warp streams 128-k stages, two warpgroups dequantize into wgmma A
// registers), finalize. Marlin rounding as in fused_moe_w4a16.cuh; only the fp32 summation order differs.
#pragma once

#include "fused_moe_w4a16.cuh"

namespace muse_spark_pf {
namespace {   // internal linkage: several builds may share a process
using namespace muse_spark_w4a16;

constexpr int ST = 3, STG = 16384 + 2048 + 32768;   // ring of 128-k stages: W codes | W scales | 128 tokens
constexpr int W_B = 16384, S_B = 2048;
constexpr int NTHR = 384;      // producer warpgroup (1 producer + 3 epilogue warps) + 2 consumer warpgroups
constexpr int TT = 35, CTRN = TT + 1056; // ctr: tile queue, -, 32 expert counts + guest, W13 tiles done per token tile
constexpr int GP = 144; // gd (int32): guest weight row 128, plan [GP, GP + 16)
constexpr int SBS = 272;       // epilogue staging: [256 tile rows][128 tokens] bf16, row stride 272 B
constexpr int SMEM = ST * STG + 256 * SBS + 256;

// Operand B layout (x, then the intermediate): [128-k stage][8-row group][16 k-cores][8 rows][8 bf16], so a tile's
// stage is one copy; k-core 8 qd + 2j + c, element 2t + h holds k = 64 qd + 16t + 4j + 2c + h (the A fragment order).

// wgmma m64nNk16, A in registers; every variant binds all 64 accumulators
#define PF_L0 "%0,%1,%2,%3,%4,%5,%6,%7"
#define PF_L1 PF_L0 ",%8,%9,%10,%11,%12,%13,%14,%15"
#define PF_L2 PF_L1 ",%16,%17,%18,%19,%20,%21,%22,%23"
#define PF_L3 PF_L2 ",%24,%25,%26,%27,%28,%29,%30,%31"
#define PF_L4 PF_L3 ",%32,%33,%34,%35,%36,%37,%38,%39"
#define PF_L5 PF_L4 ",%40,%41,%42,%43,%44,%45,%46,%47"
#define PF_L6 PF_L5 ",%48,%49,%50,%51,%52,%53,%54,%55"
#define PF_L7 PF_L6 ",%56,%57,%58,%59,%60,%61,%62,%63"
#define PF_D8(o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3]), "+f"(d[o + 4]), "+f"(d[o + 5]), "+f"(d[o + 6]), "+f"(d[o + 7])
#define PF_WGMMA(N, L) asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" L "}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;" \
  : PF_D8(0), PF_D8(8), PF_D8(16), PF_D8(24), PF_D8(32), PF_D8(40), PF_D8(48), PF_D8(56) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory")
template<int N>
SGL_DEVICE void wgmma_rs(float* d, const u32* a, u64 desc) {
  if constexpr (N == 16) PF_WGMMA(16, PF_L0);
  else if constexpr (N == 32) PF_WGMMA(32, PF_L1);
  else if constexpr (N == 48) PF_WGMMA(48, PF_L2);
  else if constexpr (N == 64) PF_WGMMA(64, PF_L3);
  else if constexpr (N == 80) PF_WGMMA(80, PF_L4);
  else if constexpr (N == 96) PF_WGMMA(96, PF_L5);
  else if constexpr (N == 112) PF_WGMMA(112, PF_L6);
  else PF_WGMMA(128, PF_L7);
}
// no swizzle, K-major: LBO 128 B (next k-core), SBO 2 KB (next 8-row group)
SGL_DEVICE u64 bdesc(u32 addr) {
  return (u64)((addr & 0x3FFFF) >> 4) | ((u64)(128 >> 4) << 16) | ((u64)(2048 >> 4) << 32);
}

// 32 stages of 128 k per tile; consumer warp w of warpgroup cw owns m-tiles 8cw + 2w + {0, 1}. One group of G k16 steps in
// flight; full wgmma wait per stage (ptxas serializes wgmmas pending across the loop back-edge).
template<int N>
SGL_DEVICE void mainloop(float (&acc)[2][64], uint8_t* smem, u64* full, u64* empty, int& it, int lane, int mt0) {
  const int g = lane >> 2, t4 = lane & 3;
  const int loff16 = lane_w16(g, t4), soff4 = lane_s4(g, t4);
  #pragma unroll 1
  for (int s = 0; s < 32; ++s, ++it) {
    const int slot = it % ST;
    mbar_wait(&full[slot], (it / ST) & 1);
    const uint8_t* ws = smem + slot * STG;
    const u64 d0 = bdesc(smem_u32(ws + W_B + S_B));
    constexpr int G = N <= 64 ? 4 : 2;
    uint4 wv[2][2]; u32 sg[2][2], A[2][G][2][4];
    UNROLL for (int m = 0; m < 2; ++m) wg_load(ws + (mt0 + m) * 1024 + loff16, ws + W_B + (mt0 + m) * 128 + soff4, wv[m], sg[m]);
    UNROLL for (int s8 = 0; s8 < 8; s8 += G) {
      const int b = (s8 / G) & 1;
      UNROLL for (int k = 0; k < G; ++k)
        UNROLL for (int m = 0; m < 2; ++m) wg_a(wv[m], sg[m], s8 + k, A[b][k][m]);
      wg_fence();
      UNROLL for (int k = 0; k < G; ++k) {
        const u64 desc = d0 + (s8 + k) * 16;
        wgmma_rs<N>(acc[0], A[b][k][0], desc);
        wgmma_rs<N>(acc[1], A[b][k][1], desc);
      }
      wg_commit();
      wg_wait<1>();
    }
    wg_wait<0>();
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
  }
}
// accumulators of tokens 2t4, 2t4 + 1 -> bf16x2 times the bf16 global scale (Marlin's epilogue rounding)
SGL_DEVICE u32 scale2(float lo, float hi, u32 gs2) {
  u32 p; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p) : "f"(hi), "f"(lo)); return hmul2(p, gs2);
}
SGL_DEVICE float lo16(u32 v) { return __uint_as_float(v << 16); }
SGL_DEVICE float hi16(u32 v) { return __uint_as_float(v & 0xFFFF0000u); }

// Queue: all W13 tiles, then all W2 tiles. W13 (mode 0): 256 gate / up rows -> SiLU(gate) * up into ib. W2 (mode 1): 256
// output rows -> y [32 col blocks][rows][128], normed sums of squares to ssqp [row][16]; waits for its token tile's 32 W13
// tiles (ctr[TT + tt]). Consumers stage bf16 [row][token]; 3 epilogue warps drain it while the next tile runs. ph[slot]:
// weight row (32 + k: EP replica). Guest expert (slot EMAX, its row ph[EMAX]) tiles go first.
__global__ void __launch_bounds__(NTHR, 1)
pf_gemm(const uint8_t* __restrict__ tm, const int* __restrict__ ph, const float* __restrict__ gs13, const float* __restrict__ gs2v, int* __restrict__ ctr,
        const uint8_t* __restrict__ xb, uint8_t* __restrict__ ib, int R8, uint8_t* __restrict__ y, float* __restrict__ ssqp,
        const float* __restrict__ nw)
{
  const int* cnt = ctr + 2;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sb = smem + ST * STG;
  u64* full = (u64*)(sb + 256 * SBS);
  u64* empty = full + ST;
  u64* sfull = empty + ST;   // staging written (256 consumer threads) / read (96 epilogue threads)
  u64* sfree = sfull + 1;
  int4* s_info = (int4*)(sfree + 1);   // [ST] per stage, [ST] the staged tile
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8); }
    mbar_init(sfull, 256); mbar_init(sfree, 96);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;" ::: "memory");
    if (warp > 0) {
      // epilogue warps
      const int ht = tid - 32;
      for (int tc = 0;; ++tc) {
        mbar_wait(sfull, tc & 1);
        const int4 inf = s_info[ST];
        if (inf.x < 0) break;
        const int n0 = inf.y, nn = inf.z, rt = inf.w & 31, mode = (inf.w >> 5) & 1, tt = inf.w >> 6;
        for (int tk = 2 * ht; tk < nn; tk += 192) {
          const uint8_t* sc = sb + tk * 2;
          if (mode == 0) {
            // k-core kc of rows tk, tk + 1: element 2t + h = column 64 qd + 16t + 4j + 2c + h
            uint8_t* o = ib + ((size_t)(rt * R8 + ((n0 + tk) >> 3)) << 11) + (((n0 + tk) & 7) << 4);
            #pragma unroll 2
            for (int kc = 0; kc < 16; ++kc) {
              u32 r0[4], r1[4];
              UNROLL for (int t = 0; t < 4; ++t) {
                float v[4];
                UNROLL for (int h = 0; h < 2; ++h) {
                  const int col = (kc >> 3) * 64 + t * 16 + ((kc >> 1) & 3) * 4 + (kc & 1) * 2 + h;
                  const int gr = (col >> 4) * 32 + (col & 15);   // gate row; the up row is 16 below
                  const u32 G = *(const u32*)(sc + gr * SBS), U = *(const u32*)(sc + (gr + 16) * SBS);
                  v[h] = silu_f(lo16(G)) * lo16(U); v[2 + h] = silu_f(hi16(G)) * hi16(U);
                }
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r0[t]) : "f"(v[1]), "f"(v[0]));
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r1[t]) : "f"(v[3]), "f"(v[2]));
              }
              *(uint4*)(o + (kc << 7)) = make_uint4(r0[0], r0[1], r0[2], r0[3]);
              *(uint4*)(o + (kc << 7) + 16) = make_uint4(r1[0], r1[1], r1[2], r1[3]);
            }
          } else {
            float q0 = 0.f, q1 = 0.f;
            #pragma unroll 2
            for (int rc = 0; rc < 32; ++rc) {
              const float4 wa = __ldg((const float4*)(nw + rt * 256 + rc * 8)), wb = __ldg((const float4*)(nw + rt * 256 + rc * 8 + 4));
              const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
              u32 v[8];
              UNROLL for (int r = 0; r < 8; ++r) {
                v[r] = *(const u32*)(sc + (rc * 8 + r) * SBS);
                const float a = lo16(v[r]) * wv[r], b = hi16(v[r]) * wv[r];
                q0 += a * a; q1 += b * b;
              }
              uint8_t* o = y + (((size_t)(rt * 2 + (rc >> 4)) * R8 * 8 + n0 + tk) * 128 + (rc & 15) * 8) * 2;
              *(uint4*)o = make_uint4(__byte_perm(v[0], v[1], 0x5410), __byte_perm(v[2], v[3], 0x5410),
                                      __byte_perm(v[4], v[5], 0x5410), __byte_perm(v[6], v[7], 0x5410));
              *(uint4*)(o + 256) = make_uint4(__byte_perm(v[0], v[1], 0x7632), __byte_perm(v[2], v[3], 0x7632),
                                              __byte_perm(v[4], v[5], 0x7632), __byte_perm(v[6], v[7], 0x7632));
            }
            ssqp[(size_t)(n0 + tk) * 16 + rt] = q0; ssqp[(size_t)(n0 + tk + 1) * 16 + rt] = q1;
          }
        }
        if (mode == 0) {   // publish: one more W13 tile of token tile tt is in ib
          asm volatile("bar.sync 2, 96;" ::: "memory");
          if (ht == 0) { __threadfence(); red_release(ctr + TT + tt, 1); }
        }
        mbar_arrive(sfree);
      }
      return;
    }
    // producer: schedule experts by token count, descending
    const int n = cnt[lane];
    int poff = (n + 7) & ~7;
    UNROLL for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(~0u, poff, o); if (lane >= o) poff += y; }
    poff -= (n + 7) & ~7;
    int rk = 0;
    for (int l = 0; l < 32; ++l) { const int nl = __shfl_sync(~0u, n, l); rk += (nl > n || (nl == n && l < lane)); }
    int ek = 0;   // lane k: the expert of rank k
    for (int l = 0; l < 32; ++l) if (__shfl_sync(~0u, rk, l) == lane) ek = l;
    const int nk = __shfl_sync(~0u, n, ek), pk = __shfl_sync(~0u, poff, ek);
    const int jk = (nk + 127) >> 7;
    int jp = jk;   // inclusive prefix of token tiles over ranks; a mode's items of rank k: rows (32 or 16) x jk
    UNROLL for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(~0u, jp, o); if (lane >= o) jp += y; }
    const int ng = cnt[EMAX], jg = (ng + 127) >> 7, pg = __shfl_sync(~0u, poff + ((n + 7) & ~7), 31);
    const int ntt = __shfl_sync(~0u, jp, 31) + jg;
    const u64 pol_w = policy_evict_first(), pol_x = policy_evict_last();
    int it = 0;
    for (;;) {
      int item = 0;
      if (lane == 0) item = atomicAdd(ctr, 1);
      item = __shfl_sync(~0u, item, 0);
      if (item >= 48 * ntt) break;
      const int mode = item >= 32 * ntt, R = mode ? 16 : 32, NMT = 16 * R, li0 = mode ? item - 32 * ntt : item;
      const int gu = li0 < R * jg, k = __popc(__ballot_sync(~0u, R * jp <= li0 - R * jg));
      const int e = gu ? EMAX : __shfl_sync(~0u, ek, k), J = gu ? jg : __shfl_sync(~0u, jk, k);
      const int tt0 = gu ? 0 : jg + __shfl_sync(~0u, jp, k) - J, li = li0 - R * tt0;
      const int rt = li / J, j = li - rt * J;
      const int n0 = (gu ? pg : __shfl_sync(~0u, pk, k)) + j * 128;
      const int nn = min(128, (gu ? ng : __shfl_sync(~0u, nk, k)) - j * 128), nb = (nn + 15) >> 4;
      const int w = __ldg(ph + e), blk0 = w * 8 * NMT + rt * 16;
      const uint8_t* tmw = tm + mode * 256;
      const uint8_t* src = mode ? ib : xb;
      if (mode && lane == 0) {   // wait for the token tile's 32 W13 tiles (generic -> async proxy)
        while (ld_acquire(ctr + TT + tt0 + j) < 32) __nanosleep(128);
        fence_proxy_async();
      }
      #pragma unroll 1
      for (int s = 0; s < 32; ++s, ++it) {
        const int slot = it % ST;
        if (it >= ST) mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
        uint8_t* st = smem + slot * STG;
        if (lane == 0) {
          s_info[slot] = make_int4(w, n0, nn, rt | (mode << 5) | ((tt0 + j) << 6));
          mbar_expect_tx(&full[slot], W_B + S_B + nb * 4096);
          const int blk = blk0 + (s >> 2) * NMT;
          tma3d(st, tmw, 0, s & 3, blk, &full[slot], pol_w);
          tma3d(st + W_B, tmw + 128, 0, s & 3, blk, &full[slot], pol_w);
          bulk_g2s(st + W_B + S_B, src + ((size_t)s * R8 + (n0 >> 3)) * 2048, nb * 4096, &full[slot], pol_x);
        }
      }
    }
    const int slot = it % ST;
    if (it >= ST) mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
    if (lane == 0) { s_info[slot] = make_int4(-1, 0, 0, 0); mbar_arrive(&full[slot]); }
    return;
  }
  // consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;" ::: "memory");
  const int cw = (warp - 4) >> 2, w = warp & 3, g = lane >> 2, t4 = lane & 3;
  const int mt0 = cw * 8 + 2 * w;
  int it = 0, tc = 0;
  for (;; ++tc) {
    const int slot = it % ST;
    mbar_wait(&full[slot], (it / ST) & 1);
    const int4 inf = s_info[slot];
    if (inf.x < 0) break;
    const int nn = inf.z, nb = (nn + 15) >> 4;
    float acc[2][64];
    UNROLL for (int i = 0; i < 64; ++i) { acc[0][i] = 0.f; acc[1][i] = 0.f; }
#define PF_ML(N) mainloop<N>(acc, smem, full, empty, it, lane, mt0); break;
    switch (nb) {   // tokens rounded up to 16
      case 1: PF_ML(16) case 2: PF_ML(32) case 3: PF_ML(48) case 4: PF_ML(64)
      case 5: PF_ML(80) case 6: PF_ML(96) case 7: PF_ML(112) default: PF_ML(128)
    }
    const int md = (inf.w >> 5) & 1;
    const u32 gsb = __float_as_uint(__ldg((md ? gs2v : gs13) + inf.x) * 128.f) >> 16, gs2 = gsb | (gsb << 16);
    if (tc > 0) mbar_wait(sfree, (tc - 1) & 1);
    UNROLL for (int n8 = 0; n8 < 16; ++n8)
      UNROLL for (int m = 0; m < 2; ++m)
        UNROLL for (int h = 0; h < 2; ++h)
          if (n8 * 8 < nn)
            *(u32*)(sb + ((mt0 + m) * 16 + g + 8 * h) * SBS + (n8 * 8 + 2 * t4) * 2) = scale2(acc[m][n8 * 4 + 2 * h], acc[m][n8 * 4 + 2 * h + 1], gs2);
    if (tid == 128) s_info[ST] = inf;
    mbar_arrive(sfull);
  }
  if (tc > 0) mbar_wait(sfree, (tc - 1) & 1);
  if (tid == 128) s_info[ST] = make_int4(-1, 0, 0, 0);
  mbar_arrive(sfull);
}

// Routing, one thread per (token, slot) pair. pf_count: rank of a local pair in its expert (order changes no output).
// pf_pos: ppos[pair] = row in the padded expert-sorted order (8-row aligned segments; -1: not local), tokof[row] = token
// (-1: padding). Above 4096 tokens scratch holds half the pairs and the call runs passes 1, 2 (0: single pass): pf_total
// counts local pairs into ctr[1]; if they fit pass 1 takes all tokens, else tokens < M / 2 and pass 2 the rest. Tokens of
// the other pass get ppos -2; pf_finalize leaves their rows alone.
// Guests (plan gp of pf_guest): a pair of shard s and expert gp[2h], bit s of gp[2h + 1] set, runs on rank h as slot EMAX.
// pf_rank: 8 + h for such a pair, else the owner. pf_slot: pair p's slot here (shard (s0 + token) / rps % 8) or 255.
// s0 < 0 with gp: gp is pf_bal's tab (token bin (p / 8) * NB / rps of the call's rps tokens).
constexpr int NB = 16;
SGL_DEVICE u32 pf_rank(const int* gp, int id, int s) {
  if (gp)
    for (int h = 0; h < 8; ++h) if (gp[2 * h] == id && gp[2 * h + 1] >> s & 1) return 8 + h;
  return (u32)id / EMAX;
}
SGL_DEVICE u32 pf_slot(const int* ids, const int* gp, int p, int lo, int s0, int rps) {
  const int id = __ldg(ids + p);
  if (gp && s0 < 0) {
    const int v = (u32)id < 256u ? __ldg(gp + id) : -1;
    return (p >> 3) * NB / rps >= v >> 16 ? v >> 8 & 255 : v & 255;
  }
  const u32 r = pf_rank(gp, id, (s0 + p / 8) / rps & 7);
  return r * EMAX == lo ? id - lo : r == 8 + lo / EMAX ? EMAX : 255u;
}
#define PF_G const int* __restrict__ gp, int s0, int rps
// Calls where every rank sees the same tokens (TP / gathered SP) split replicated experts: replica i of e (owner o, holder h)
// takes e's tokens in bins >= b_i of NB token-index bins; b_i minimises max(cost o, cost h), table order, larger b on ties.
// cost: 1/100 us per stage of a token tile (pf_gemm, 16-token steps). All blocks count; the last plans and resets the counts.
// The holder runs them in a free (zero-count) slot v, ph[v] = 32 + k (its k-th replica row, as pf_guest / ep_plan).
// bw: [256] expert counts | [16][NB] replica bins | done | - | tab [256]: slot below b | slot from b << 8 | b << 16 | ph [32]
SGL_DEVICE int pf_cost(int n) { return (n >> 7) * 129 + ((n & 127) ? (int)(0x817871685F554E45ull >> (((n & 127) - 1) >> 4 << 3) & 255) : 0); }
__global__ void __launch_bounds__(256) pf_bal(const int* __restrict__ ids, const int* __restrict__ rep, int nr, int M, int rk, int* bw) {
  __shared__ int rm[256], sc[256], sh[256], sa[256], rc[8], fr[8], bb[16], sv[16], sr[16], sph[32], last;
  const int t = threadIdx.x, lane = t & 31, tk = blockIdx.x * 256 + t;   // a thread per token
  rm[t] = -1, sc[t] = 0, sh[t] = 0;
  __syncthreads();
  if (t < nr) sr[t] = rep[t], rm[sr[t] & 255] = t;
  __syncthreads();
  if (tk < M) {
    const int4 u = ((const int4*)ids)[2 * tk], v = ((const int4*)ids)[2 * tk + 1];
    const int e8[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
    UNROLL for (int k = 0; k < 8; ++k)
      if ((u32)e8[k] < 256u) {
        atomicAdd(sc + e8[k], 1);
        if (rm[e8[k]] >= 0) atomicAdd(sh + rm[e8[k]] * NB + tk * NB / M, 1);
      }
  }
  __syncthreads();
  if (sc[t]) atomicAdd(bw + t, sc[t]);
  if (sh[t]) atomicAdd(bw + 256 + t, sh[t]);
  __threadfence();
  __syncthreads();
  if (t == 0) last = atomicAdd(bw + 512, 1) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int c = sc[t] = __ldcg(bw + t), w = t >> 5;
  sh[t] = __ldcg(bw + 256 + t);
  __syncthreads();
  int sf = 0;   // replica t / NB: its tokens in bins >= t % NB; costs of the owner's rest (sa) and the moved part (sh)
  for (int j = t % NB; j < NB; ++j) sf += sh[t / NB * NB + j];
  __syncthreads();
  const int ce = t / NB < nr ? sc[sr[t / NB] & 255] : 0;
  sa[t] = pf_cost(ce - sf) - pf_cost(ce), sh[t] = pf_cost(sf);
  const int cs = __reduce_add_sync(~0u, pf_cost(c)), nf = __popc(__ballot_sync(~0u, !c));
  if (lane == 0) rc[w] = cs, fr[w] = nf;
  if (t < 32) sph[t] = t;
  __syncthreads();
  if (t == 0) {   // replicas in table order; candidates b = NB (no move) .. 0, the first minimum wins
    for (int i = 0, k = 0, v = 0; i < nr; ++i) {
      const int x = sr[i], o = (x & 255) >> 5, h = __ffs(x >> 8) - 1;
      int best = max(rc[o], rc[h]), b = NB;
      if (sc[x & 255] && fr[h])
        UNROLL for (int j = NB - 1; j >= 0; --j) {
          const int m = max(rc[o] + sa[i * NB + j], rc[h] + sh[i * NB + j]);
          if (m < best) best = m, b = j;
        }
      if (b < NB) rc[o] += sa[i * NB + b], rc[h] += sh[i * NB + b], --fr[h];
      bb[i] = b;
      if (x >> (8 + rk) & 1) {
        if (b < NB) {
          while (sc[32 * rk + v]) ++v;
          sv[i] = v, sph[v] = 32 + k, ++v;
        }
        ++k;
      }
    }
  }
  __syncthreads();
  const int i = rm[t], own = t >> 5 == rk ? t & 31 : 255;
  bw[576 + t] = i < 0 || bb[i] == NB ? own | NB << 16 : own | (sr[i] >> (8 + rk) & 1 ? sv[i] : 255) << 8 | bb[i] << 16;
  if (t < 32) bw[832 + t] = sph[t];
  for (int j = t; j < 513; j += 256) bw[j] = 0;
}
__global__ void __launch_bounds__(256) pf_total(const int* __restrict__ ids, int* __restrict__ ctr, int P, int lo, PF_G) {
  const int p = blockIdx.x * 256 + threadIdx.x;
  const u32 m = __ballot_sync(~0u, p < P && pf_slot(ids, gp, p, lo, s0, rps) <= EMAX);
  if ((threadIdx.x & 31) == 0 && m) atomicAdd(ctr + 1, __popc(m));
}
__global__ void __launch_bounds__(256) pf_count(const int* __restrict__ ids, int* __restrict__ ppos, int* __restrict__ ctr, int P, int lo,
                                                int pass, PF_G) {
  const int p = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x & 31;
  const int split = pass && ctr[1] > P / 2 ? P / 2 : P;   // first pair of pass 2 (P / 2 is a multiple of 8: M is even)
  const bool live = !pass || (p < split) == (pass == 1);
  const u32 e = p < P && live ? pf_slot(ids, gp, p, lo, s0, rps) : 255u;
  const bool loc = e <= EMAX;
  const u32 peers = __match_any_sync(~0u, loc ? (int)e : -1);
  const int lead = __ffs(peers) - 1, below = __popc(peers & ((1u << lane) - 1u));
  int base = 0;
  if (loc && lane == lead) base = atomicAdd(ctr + 2 + e, __popc(peers));
  base = __shfl_sync(~0u, base, lead);
  if (p < P) ppos[p] = loc ? (int)((e << 16) | (base + below)) : live ? -1 : -2;
}
__global__ void __launch_bounds__(256) pf_pos(const int* __restrict__ cnt, int* __restrict__ ppos, int* __restrict__ tokof, int P) {
  __shared__ int s_poff[EMAX + 1];
  if (threadIdx.x < 32) {
    const int v = (cnt[threadIdx.x] + 7) & ~7;
    int s = v;
    UNROLL for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(~0u, s, o); if (threadIdx.x >= o) s += y; }
    s_poff[threadIdx.x] = s - v;
    if (threadIdx.x == 31) s_poff[EMAX] = s;
  }
  __syncthreads();
  const int p = blockIdx.x * 256 + threadIdx.x;
  if (p >= P) return;
  const int v = ppos[p];
  if (v < 0) return;
  const int e = v >> 16, r = v & 0xFFFF, n = cnt[e], pos = s_poff[e] + r;
  ppos[p] = pos;
  tokof[pos] = p >> 3;
  if (r == n - 1) for (int q = n; q < ((n + 7) & ~7); ++q) tokof[s_poff[e] + q] = -1;
}

// gather x into operand-B layout, a warp per (8-row group, 128-k stage); lane (r, part): k = 64 qd + 16 t + 8 a + 0..7
__global__ void __launch_bounds__(256) pf_gather(const int* __restrict__ cnt, const int* __restrict__ tokof,
    const bf16_t* __restrict__ x, uint8_t* __restrict__ xb, int R8) {
  const int lane = threadIdx.x & 31;
  int g = (cnt[lane] + 7) >> 3;
  UNROLL for (int o = 16; o > 0; o >>= 1) g += __shfl_xor_sync(~0u, g, o);
  g += (cnt[EMAX] + 7) >> 3;
  const int r = lane & 7, part = lane >> 3, qd = part >> 1, a = part & 1;
  for (int item = blockIdx.x * 8 + (threadIdx.x >> 5); item < g * 32; item += gridDim.x * 8) {
    const int g8 = item >> 5, kc = item & 31, tok = tokof[g8 * 8 + r];
    uint4 in[4];
    UNROLL for (int t = 0; t < 4; ++t)
      in[t] = tok < 0 ? make_uint4(0, 0, 0, 0) : __ldg((const uint4*)(x + (size_t)tok * 4096 + kc * 128 + qd * 64 + t * 16 + a * 8));
    uint8_t* dst = xb + ((size_t)(kc * R8 + g8) << 11) + (r << 4);
    const u32* w = (const u32*)in;
    UNROLL for (int q = 0; q < 4; ++q)   // k-core 8 qd + 2 (2a + jj) + c, q = 2 jj + c
      *(uint4*)(dst + ((qd * 8 + a * 4 + q) << 7)) = make_uint4(w[q], w[4 + q], w[8 + q], w[12 + q]);
  }
}

// finalize: one warp per (token, 1024 columns); local slots in slot order (fp32), the next slot's loads in flight while
// one is summed; bf16 output (0: no local slot). MB 8 (spills) for pass 2, mostly the other pass's tokens: more blocks.
template <int MB>
__global__ void __launch_bounds__(256, MB) pf_finalize(const int* __restrict__ ppos, const bf16_t* __restrict__ y,
    const float* __restrict__ ssqp, const float* __restrict__ topw, const float* __restrict__ nw,
    bf16_t* __restrict__ out, int* __restrict__ ctr, int M, int rows, float eps, int skip) {
  const int wi = blockIdx.x * 8 + (threadIdx.x >> 5), t = wi >> 2, lane = threadIdx.x & 31;
  if (blockIdx.x == 0) for (int i = threadIdx.x; i < CTRN; i += 256) ctr[i] = 0;
  if (t >= M) return;
  int pl = -1; float rl = 0.f, sl = 0.f;
  if (ppos[t * 8] == -2) return;   // the other pass's token
  if (lane < 8) {
    pl = ppos[t * 8 + lane];
    if (pl >= 0) {
      float v = 0.f;
      UNROLL for (int r = 0; r < 16; ++r) v += ssqp[(size_t)pl * 16 + r];
      rl = rsqrtf(v * (1.f / 4096) + eps); sl = topw[t * 8 + lane];
    }
  }
  u32 lm = __ballot_sync(~0u, pl >= 0);
  if (skip && !lm) return;   // skip: rows without a local slot stay unwritten (pf_rsum)
  const int b = (wi & 3) * 1024 + lane * 8;
  const uint4* yc = (const uint4*)(y + (size_t)(b >> 7) * rows * 128 + (b & 127));
  float o[4][8] = {};
  uint4 nx[4], cu[4];
  auto ld = [&] { const int p = __shfl_sync(~0u, pl, __ffs(lm) - 1); UNROLL for (int c = 0; c < 4; ++c) nx[c] = yc[((size_t)c * 2 * rows + p) * 16]; };
  if (lm) ld();
  while (lm) {
    const int q = __ffs(lm) - 1;
    const float rs = __shfl_sync(~0u, rl, q), sc = __shfl_sync(~0u, sl, q);
    UNROLL for (int c = 0; c < 4; ++c) cu[c] = nx[c];
    if (lm &= lm - 1) ld();
    UNROLL for (int c = 0; c < 4; ++c) {
      const float4 w0 = __ldg((const float4*)(nw + b + c * 256)), w1 = __ldg((const float4*)(nw + b + c * 256 + 4));
      const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      const bf16_t* yb = (const bf16_t*)&cu[c];
      UNROLL for (int i = 0; i < 8; ++i) o[c][i] = combine_step(o[c][i], __bfloat162float(yb[i]), w[i], rs, sc);
    }
  }
  UNROLL for (int c = 0; c < 4; ++c) {
    u32 r[4];
    UNROLL for (int i = 0; i < 4; ++i) asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r[i]) : "f"(o[c][2 * i + 1]), "f"(o[c][2 * i]));
    *(uint4*)(out + (size_t)t * 4096 + b + c * 256) = make_uint4(r[0], r[1], r[2], r[3]);
  }
}

// out[t] = bf16(fp32 sum of row t over the receive slots) in torch's dim-0 sum order (accumulator r % 4, combined in
// order). Ranks without an expert of t (gp: guests of shard sh) are skipped: their row is +0 or unwritten.
__global__ void __launch_bounds__(256) pf_rsum(const bf16_t* __restrict__ s, long long sst, const int* __restrict__ ids,
                                              bf16_t* __restrict__ out, int M, int world, const int* __restrict__ gp, int sh) {
  const int i = blockIdx.x * 256 + threadIdx.x, t = i >> 9;
  if (t >= M) return;
  u32 m = 0;
  UNROLL for (int k = 0; k < 8; ++k) { const u32 r = pf_rank(gp, __ldg(ids + t * 8 + k), sh); m |= r < 16 ? 1u << (r & 7) : 0u; }
  float a[4][8] = {};
  for (int r0 = 0; r0 < world; r0 += 8) {   // 8 slots' loads in flight, then summed in order
    uint4 v[8];
    UNROLL for (int r = 0; r < 8; ++r) if (m >> (r0 + r) & 1) v[r] = __ldcs((const uint4*)(s + (r0 + r) * sst) + i);
    UNROLL for (int r = 0; r < 8; ++r)
      if (m >> (r0 + r) & 1) { const bf16_t* b = (const bf16_t*)&v[r]; UNROLL for (int j = 0; j < 8; ++j) a[r & 3][j] += __bfloat162float(b[j]); }
  }
  u32 o[4];
  UNROLL for (int j = 0; j < 4; ++j)
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(o[j]) : "f"(((a[0][2 * j + 1] + a[1][2 * j + 1]) + a[2][2 * j + 1]) + a[3][2 * j + 1]),
        "f"(((a[0][2 * j] + a[1][2 * j]) + a[2][2 * j]) + a[3][2 * j]));
  ((uint4*)out)[i] = make_uint4(o[0], o[1], o[2], o[3]);
}

// SP pipe guests ([own], [6], [last] calls, 8 ranks). pf_hist: the shard's expert histogram.
// y = F.rms_norm(x [M, N], w) bit-exact: torch's vectorized order (4 x 32 threads, 4-wide FMA, shfl-down, warp tree)
__global__ void pf_norm(const bf16_t* x, const bf16_t* w, bf16_t* y, int N, float eps) {
  __shared__ float b[4];
  const int t = threadIdx.x;
  float s = 0.f, r;
  uint2 u, g;
  const bf16_t *v = (bf16_t*)&u, *c = (bf16_t*)&g;
  x += blockIdx.x * N, y += blockIdx.x * N;
  for (int i = t * 4; i < N; i += 512) { u = *(uint2*)(x + i); UNROLL for (int k = 0; k < 4; ++k) s = fmaf(float(v[k]), float(v[k]), s); }
  UNROLL for (int o = 16; o; o >>= 1) s += __shfl_down_sync(~0u, s, o);
  if (!(t & 31)) b[t >> 5] = s;
  __syncthreads();
  r = rsqrtf(((b[0] + b[2]) + (b[1] + b[3])) / N + eps);
  for (int i = t * 4; i < N; i += 512) {
    u = *(uint2*)(x + i), g = *(uint2*)(w + i);
    UNROLL for (int k = 0; k < 4; ++k) ((bf16_t*)&g)[k] = float(c[k]) * (r * float(v[k]));
    *(uint2*)(y + i) = g;
  }
}

__global__ void __launch_bounds__(1024) pf_hist(const int* __restrict__ ids, int P, int* __restrict__ h) {
  __shared__ int c[256];
  if (threadIdx.x < 256) c[threadIdx.x] = 0;
  __syncthreads();
  for (int p = threadIdx.x; p < P; p += 1024) atomicAdd(&c[__ldg(ids + p) & 255], 1);
  __syncthreads();
  if (threadIdx.x < 256) h[threadIdx.x] = c[threadIdx.x];
}
// pf_guest (1 block): plans from the shards' histograms (at hp). Rank cost: A * tiles + pairs. <= 7 times the costliest
// rank D gives the pairs of an expert of D's that rank H holds as an EP replica (rep: id | holder mask << 8; H's k-th
// entry is row 32 + k) for shards in H's middle call (not shard D) to H (<= 1 guest), minimising max(D, H + 9 / 8 guest)
// if the max drops > TH.
constexpr int PL_A = 101, PL_TH = 256;
SGL_DEVICE int pl_cost(int n) { return n ? PL_A * ((n + 127) >> 7) + n : 0; }
__global__ void __launch_bounds__(256) pf_guest(const long long* __restrict__ hp, int* __restrict__ gd, const int* __restrict__ rep, int nr, int rank) {
  __shared__ int c[8][256], T[8], gp[16], hr[256], best;
  __shared__ u32 mv;   // helpers
  const int t = threadIdx.x, r0 = t >> 5;
  UNROLL for (int s = 0; s < 8; ++s) c[s][t] = __ldcg((const int*)hp[s] + t);
  if (t < 16) gp[t] = t & 1 ? 0 : -1;
  if (t < 8) T[t] = 0;
  hr[t] = -1;
  mv = 0;
  __syncthreads();
  if (t < nr) {   // expert -> holder | row << 8
    const int x = rep[t], h = __ffs(x >> 8) - 1;
    int k = 32;
    for (int i = 0; i < t; ++i) k += rep[i] >> (8 + h) & 1;
    hr[x & 255] = h | k << 8;
  }
  int n1 = 0;
  for (int k = 1; k < 7; ++k) n1 += c[(r0 + k) & 7][t];
  atomicAdd(&T[r0], pl_cost(c[r0][t]) + pl_cost(n1) + pl_cost(c[(r0 + 7) & 7][t]));
  for (int it = 0; it < 7; ++it) {
    __syncthreads();
    int D = 0;
    for (int r = 1; r < 8; ++r) D = T[r] > T[D] ? r : D;
    const int el = t & 31, e = D * 32 + el, L = (D + 7) & 7, H = hr[e] & 255;
    int nm = 0, kb = -1, vd = 0, vh = 0, sb = 0;
    for (int k = 1; k < 7; ++k) nm += c[(D + k) & 7][e];
    const int base = pl_cost(nm) + pl_cost(c[L][e]);
    if (hr[e] >= 0 && !(mv >> H & 1))
      for (int m = r0; m < 64; m += 8) {   // bit i: shard (H + 1 + i) % 8
        int sm = 0, ng = 0;
        for (int i = 0; i < 6; ++i) if (m >> i & 1) { const int q = (H + 1 + i) & 7; sm |= 1 << q; ng += c[q][e]; }
        if (sm >> D & 1 || !ng) continue;
        const int ml = sm >> L & 1 ? c[L][e] : 0;
        const int d = T[D] - base + pl_cost(nm - ng + ml) + pl_cost(c[L][e] - ml), g = T[H] + pl_cost(ng) * 9 / 8;
        const int key = max(d, g) << 11 | el << 6 | m;
        if (max(d, g) < T[D] - PL_TH && (kb < 0 || key < kb)) kb = key, vd = d, vh = g, sb = sm;
      }
    if (t == 0) best = INT_MAX;
    __syncthreads();
    if (kb >= 0) atomicMin(&best, kb);
    __syncthreads();
    if (best == INT_MAX) break;
    if (kb == best) { gp[2 * H] = e; gp[2 * H + 1] = sb; T[D] = vd; T[H] = vh; mv |= 1u << H; }
  }
  __syncthreads();
  if (t < 16) gd[GP + t] = gp[t];
  if (t == 16 && gp[2 * rank] >= 0) gd[128] = hr[gp[2 * rank]] >> 8;
}
}  // namespace
}  // namespace muse_spark_pf

namespace muse_spark_pf_host {
namespace {
using tvm::ffi::TensorView;
using namespace muse_spark_pf;
using namespace sglang;
template <typename T>
inline T* ptr(const TensorView& t) { return static_cast<T*>(t.data_ptr()); }

// x bf16 [M, 4096], ids int [M, 8], topw fp32 [M, 8]; tmaps: W13 / W2 code and scale maps (16 m-tile blocks x 128 k);
// scratch xb, ib [rows * 8 KB], ppos [8M], tokof [rows], ssqp fp32 [rows * 16]; ctr [CTRN], zero and left zero. y reuses
// xb ([32][rows][256 B]): a token tile's W2 tiles start after its last W13 tile read xb (W13 reads may run 15 rows past
// a segment; those columns are never stored). pass: see pf_total. s0 >= 0: apply gd's guest plan; token t is in shard
// (s0 + t) / rps (gd [96, 128): 0 .. 31, [128]: guest row). Else rep (replica table, empty: no split) splits replicated
// experts with pf_bal (gd: its bw); without either, ph: weight row of each slot.
inline void pf_moe(TensorView tmaps, TensorView gs13, TensorView gs2, TensorView nw, TensorView x, TensorView ids,
                   TensorView topw, TensorView xb, TensorView ib, TensorView ppos, TensorView tokof,
                   TensorView ssqp, TensorView ctr, TensorView out, int64_t lo, int64_t rows, int64_t nsm, double eps, int64_t pass,
                   int64_t skip, TensorView gd, int64_t s0, int64_t rps, TensorView ph, TensorView rep) {
  static const bool ready = [] {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(pf_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    return true;
  }();
  (void)ready;
  const int M = (int)x.size(0), P = M * 8, R8 = (int)rows / 8;
  host::RuntimeCheck(ctr.size(0) >= CTRN && (P / 128 + EMAX + 1) <= CTRN - TT, "pf_moe: ctr too small");
  host::RuntimeCheck(rows >= (pass ? P / 2 : P) + EMAX * 8 + 16 && !(pass && (M & 1)), "pf_moe: scratch too small");
  int* g = ptr<int>(gd);
  const int nr = s0 < 0 && rep.size(0) <= 16 ? (int)rep.size(0) : 0;
  const int *gp = s0 >= 0 ? g + GP : nr ? g + 576 : nullptr, *pm = s0 >= 0 ? g + 96 : nr ? g + 832 : ptr<int>(ph);
  const auto dev = x.device();
  int* c = ptr<int>(ctr);
  const dim3 gpp((unsigned)((P + 255) / 256)), b256(256);
  if (nr) rps = M;
  if (nr && pass < 2) host::LaunchKernel(dim3((unsigned)((M + 255) / 256)), b256, dev)(pf_bal, ptr<const int>(ids), ptr<const int>(rep), nr, M, (int)lo / EMAX, g);
  if (pass) host::LaunchKernel(gpp, b256, dev)(pf_total, ptr<const int>(ids), c, P, (int)lo, gp, (int)s0, (int)rps);
  host::LaunchKernel(gpp, b256, dev)(pf_count, ptr<const int>(ids), ptr<int>(ppos), c, P, (int)lo, (int)pass, gp, (int)s0, (int)rps);
  host::LaunchKernel(gpp, b256, dev)(pf_pos, (const int*)(c + 2), ptr<int>(ppos), ptr<int>(tokof), P);
  host::LaunchKernel(dim3((unsigned)(4 * nsm)), b256, dev)(
      pf_gather, (const int*)(c + 2), (const int*)ptr<int>(tokof), ptr<const bf16_t>(x), ptr<uint8_t>(xb), R8);
  host::LaunchKernel(dim3((unsigned)nsm), dim3(NTHR), dev, (size_t)SMEM)(pf_gemm, ptr<const uint8_t>(tmaps), pm,
      ptr<const float>(gs13), ptr<const float>(gs2), c, (const uint8_t*)ptr<uint8_t>(xb), ptr<uint8_t>(ib), R8,
      ptr<uint8_t>(xb), ptr<float>(ssqp), ptr<const float>(nw));
  host::LaunchKernel(dim3((unsigned)((4 * M + 7) / 8)), b256, dev)(pass == 2 ? pf_finalize<8> : pf_finalize<3>, (const int*)ptr<int>(ppos),
      (const bf16_t*)ptr<uint8_t>(xb), (const float*)ptr<float>(ssqp), ptr<const float>(topw),
      ptr<const float>(nw), ptr<bf16_t>(out), c, M, (int)rows, (float)eps, (int)skip);
}
// slots: bf16 receive slots sst elements apart; ids int32 [M, 8]; out bf16 [M, 4096]; sh >= 0: apply gd's plan (shard sh)
inline void pf_sum(TensorView slots, int64_t sst, TensorView ids, TensorView out, int64_t world, TensorView gd, int64_t sh) {
  const int M = (int)out.size(0);
  host::LaunchKernel(dim3((unsigned)((M * 512 + 255) / 256)), dim3(256), out.device())(pf_rsum, ptr<const bf16_t>(slots),
      (long long)sst, ptr<const int>(ids), ptr<bf16_t>(out), M, (int)world, sh >= 0 ? ptr<int>(gd) + GP : nullptr, (int)sh);
}
inline void pf_rms(TensorView x, TensorView w, TensorView y, double eps) {
  host::LaunchKernel(dim3((unsigned)x.size(0)), dim3(128), x.device())(pf_norm, ptr<bf16_t>(x), ptr<bf16_t>(w), ptr<bf16_t>(y), (int)x.size(1), (float)eps);
}
// rep empty: pf_hist(ids a, out b); else pf_guest(hp a, gd b, replica table rep)
inline void pf_plan(TensorView a, TensorView b, TensorView rep, int64_t rank) {
  if (!rep.numel()) host::LaunchKernel(dim3(1), dim3(1024), a.device())(pf_hist, ptr<const int>(a), (int)a.numel(), ptr<int>(b));
  else host::LaunchKernel(dim3(1), dim3(256), a.device())(pf_guest, ptr<const long long>(a), ptr<int>(b), ptr<const int>(rep), (int)rep.numel(), (int)rank);
}
}  // namespace
}  // namespace muse_spark_pf_host
