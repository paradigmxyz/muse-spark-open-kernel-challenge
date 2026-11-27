// Fused W4A16 (NVFP4 weights, BF16 activations) routed experts for Muse Spark on SM90.
// One persistent kernel per MoE call: routing -> gate/up GEMM + SiLU(gate) * up -> down GEMM -> post-expert RMSNorm
// and top-k weighted sum. Weight pack and dispatch: muse_spark_fused_moe_w4a16.py. Epilogues follow SGLang's Marlin
// rounding: GEMM outputs are rounded to bf16 before the bf16 global scale; SiLU and finalize read bf16 values.
//   moe_fused_ep  2..119 tokens: units of 16*MT*WR rows x 8*NT tokens; WR x WK consumer warps run mma.sync on
//                 NVFP4-dequantized registers; a producer warp fills an mbarrier ring with cp.async.bulk.
//   moe_verwg     120..~460 tokens: 256 x 32 mma.sync units plus 64-token wgmma units for experts with > 32 tokens
//                 (larger batches: pf_moe_w4a16.cuh).
// Units come from a global atomic queue sized to co-resident blocks, so every unit a block waits for is owned by a
// running block. Counters live in generation banks reset by the kernels.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>

#include <cstdint>
#include <cstring>
#define UNROLL _Pragma("unroll")

#define SCALE_CEXP 230  // scale byte b -> bf16 bits (b << 4) + (SCALE_CEXP << 7) = |e4m3 scale| * 2^119
#define EMAX 32         // local experts supported by the static tables
#define SETSZ 512       // moe_fused_ep counter bank size (ints)

namespace muse_spark_w4a16 {
using sglang::bf16_t;


typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

SGL_DEVICE u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
SGL_DEVICE void mbar_init(u64* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
SGL_DEVICE void mbar_expect_tx(u64* bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_arrive(u64* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
SGL_DEVICE void mbar_wait(u64* bar, u32 parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
SGL_DEVICE void bulk_g2s(void* dst, const void* src, u32 bytes, u64* bar, u64 policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy) : "memory");
}
SGL_DEVICE void tma3d(void* dst, const void* tm, int c0, int c1, int c2, u64* bar, u64 pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
               :: "r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
SGL_DEVICE u64 policy_evict_first() {
  u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
SGL_DEVICE u64 policy_evict_last() {
  u64 p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
SGL_DEVICE int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
SGL_DEVICE void red_release(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
SGL_DEVICE void st_rlx_f32(float* p, float v) { asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
SGL_DEVICE float ld_rlx_f32(const float* p) { float v; asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
#define KSENT 0x7FBADBADu
SGL_DEVICE void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
SGL_DEVICE u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
SGL_DEVICE u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
SGL_DEVICE void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// a * (low / high bf16 of s broadcast) -> HMUL2 operand swizzle
SGL_DEVICE u32 hmul2l(u32 a, u32 s) {
  u32 d; asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(s)); return d; }
SGL_DEVICE u32 hmul2h(u32 a, u32 s) {
  u32 d; asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(s)); return d; }
// two scale bytes (picked by sel) -> bf16x2: bits = (byte << 4) + (CEXP << 7)
SGL_DEVICE u32 scale_bcast(u32 w, u32 sel, u32 m16) {
  u32 v = prmt(w, 0u, sel);
  u32 d; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(v), "r"(m16), "r"(((u32)SCALE_CEXP << 7) * 0x10001u)); return d;
}
SGL_DEVICE float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
// Marlin NVFP4 epilogue: fp32 accumulator -> bf16, times the bf16 global scale. gs = bf16(global scale) * 2^7
// (exponent offset); the bf16 x bf16 product is exact in fp32.
SGL_DEVICE float stock_scale(float acc, float gs) { return bf16r(bf16r(acc) * gs); }
// SiLU as SGLang's silu_and_mul: g / (1 + e^-g), FP32-accurate to a few ulp
SGL_DEVICE float silu_f(float g) { return __fdividef(g, 1.f + __expf(-g)); }
// 8 E2M1 codes (bit layout permuted by prepare()) -> the 4 bf16x2 A-fragment registers of one k-step;
// value = code * 2^-126 (exact; +-0.5 are bf16 subnormals).
SGL_DEVICE void dq8(u32 qw, u32& r0, u32& r1, u32& r2, u32& r3) {
  const u32 M = 0x81C081C0u;   // GF(2)-linear code layout (_bit_map): r = M & f(qw)
  r0 = (qw << 2) & M;
  r1 = (qw << 6) & M;
  r2 = (qw ^ (qw >> 8)) & M;
  r3 = __funnelshift_r(qw, qw, 4) & M;
}
// a lane's byte offsets in the quad layout: code words (16 B) in a 1 KB block, scale word (4 B) in a 128-B block
SGL_DEVICE int lane_w16(int g, int t4) { return (((t4 >> 1) << 4) + ((g ^ ((t4 >> 1) << 1)) << 1) + (t4 & 1)) << 4; }
SGL_DEVICE int lane_s4(int g, int t4) { return (((t4 >> 1) << 4) + (g << 1) + (t4 & 1)) << 2; }
// one slot of SGLang's post-expert finalize (weight-first RMSNorm, fp32 slot-ordered weighted sum)
SGL_DEVICE float combine_step(float acc, float y, float w, float rs, float score) {
  return __fmaf_rn(__fmul_rn(__fmul_rn(y, w), rs), score, acc);
}


// unit tile config: 16*MT*WR weight rows x 8*NT tokens, WR x WK consumer warps (WK split K inside a stage),
// ST ring stages of KS k. Ring slot = [W codes TR*KS/2][S scale bytes TR*KS/16][X activations TT rows of XSTR].
template<int MT_, int NT_, int WR_, int WK_, int ST_>
struct Cfg {
  static constexpr int MT = MT_, NT = NT_, WR = WR_, WK = WK_, ST = ST_;
  static constexpr int KS = 512;
  static constexpr int NW = WR * WK;
  static constexpr int TR = 16 * MT * WR;
  static constexpr int TT = 8 * NT;
  static constexpr int NMT = TR / 16;
  static constexpr int W_BYTES = TR * KS / 2;
  static constexpr int S_BYTES = TR * KS / 16;
  static constexpr int SMT = S_BYTES / NMT;   // scale bytes per m-tile per stage (pack stride)
  static constexpr int XSTR = KS * 2 + 16;    // padded smem row of activations (bytes)
  static constexpr int X_BYTES = TT * XSTR;
  static constexpr int STAGE = W_BYTES + S_BYTES + X_BYTES;
  static constexpr int KW = KS / WK;          // k per warp per stage
  static constexpr int ACC = MT * NT * 4;
  static constexpr int RED_FLOATS = (WK > 1) ? WR * (WK - 1) * ACC * 32 : 4;
  static constexpr bool SWZ = !(MT_ == 4 && WR_ == 1 && WK_ == 4);   // scale-pair swizzle
};

// Dense unit loop over nstages ring stages. Quad layout: within each 64-k quad lane t4 owns 16-k scale block t4;
// k-step j gives it elements 4j..4j+3. NTU = n-tiles computed; UNR = quad-loop unroll.
// SWZ: scales of rows g and g + 8 share one bf16x2 register.
template<class G, int NTU, int UNR = 4>
SGL_DEVICE void dense_unit(float (&acc)[G::MT][G::NT][4], uint8_t* smem, u64* full, u64* empty, int& it,
    int nstages, int lane, int wr, int wk, u32 mul2)
{
  constexpr int MT = G::MT, KS = G::KS, ST = G::ST;
  const int g = lane >> 2, t4 = lane & 3;
  const int loff16 = lane_w16(g, t4), soff4 = lane_s4(g, t4);
  for (int s = 0; s < nstages; ++s, ++it) {
    const int slot = it % ST;
    mbar_wait(&full[slot], (it / ST) & 1);
    const uint8_t* ws = smem + slot * G::STAGE;
    const uint8_t* ss = ws + G::W_BYTES;
    const uint8_t* xs = smem + slot * G::STAGE + (G::W_BYTES + G::S_BYTES);
    {
    #pragma unroll UNR
    for (int q = 0; q < G::KW / 64; ++q) {
      const int kq = wk * (G::KW / 64) + q;
      const int kg = kq >> 1, qd = kq & 1;
      uint4 wv[MT]; u32 sg[MT], sg8[MT];
      UNROLL for (int m = 0; m < MT; ++m) {
        const int ml = wr * MT + m;
        wv[m] = *(const uint4*)(ws + ml * (KS * 8) + kg * 1024 + qd * 512 + loff16);
        const u32 sw = *(const u32*)(ss + ml * KS + kg * 128 + soff4);
        if constexpr (G::SWZ) {
          sg[m] = scale_bcast(sw, 0x4040u | ((qd * 2 + 1) << 8) | (qd * 2), mul2 << 3);   // {row g, row g + 8}
          sg8[m] = 0u;
        } else {
          sg[m] = scale_bcast(sw, 0x4040u | ((qd * 2) << 8) | (qd * 2), mul2 << 3);
          sg8[m] = scale_bcast(sw, 0x4040u | ((qd * 2 + 1) << 8) | (qd * 2 + 1), mul2 << 3);
        }
      }
      uint4 bx[NTU][2];
      UNROLL for (int n = 0; n < NTU; ++n) {
        const uint8_t* xp = xs + (n * 8 + g) * G::XSTR + kq * 128 + t4 * 32;
        bx[n][0] = *(const uint4*)(xp);
        bx[n][1] = *(const uint4*)(xp + 16);
      }
      UNROLL for (int j = 0; j < 4; ++j) {
        UNROLL for (int m = 0; m < MT; ++m) {
          const u32 qw = (j == 0) ? wv[m].x : (j == 1) ? wv[m].y : (j == 2) ? wv[m].z : wv[m].w;
          u32 r0, r1, r2, r3;
          dq8(qw, r0, r1, r2, r3);
          if constexpr (G::SWZ) {
            r0 = hmul2l(r0, sg[m]); r2 = hmul2l(r2, sg[m]);
            r1 = hmul2h(r1, sg[m]); r3 = hmul2h(r3, sg[m]);
          } else {
            r0 = hmul2(r0, sg[m]); r2 = hmul2(r2, sg[m]);
            r1 = hmul2(r1, sg8[m]); r3 = hmul2(r3, sg8[m]);
          }
          UNROLL for (int n = 0; n < NTU; ++n) {
            const u32 b0 = (j == 0) ? bx[n][0].x : (j == 1) ? bx[n][0].z : (j == 2) ? bx[n][1].x : bx[n][1].z;
            const u32 b1 = (j == 0) ? bx[n][0].y : (j == 1) ? bx[n][0].w : (j == 2) ? bx[n][1].y : bx[n][1].w;
            mma16816(acc[m][n], r0, r1, r2, r3, b0, b1);
          }
        }
      }
    }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
  }
}

// mode 1 = W13, 2 = W2; nt = weight-row tile; ch = token chunk; half = K-split half
// (moe_verwg); kp = K-split half (moe_fused_ep) or hot unit (moe_verwg); sj = K-split / hot-chunk slot.
struct Unit { int mode, e, nt, ch, ntok, pbase, half, kp, sj; };
// lane 0 claims the next global work-queue entry and broadcasts it to the warp
SGL_DEVICE int claim(int* queue, int lane) {
  int v = 0;
  if (lane == 0) v = atomicAdd(queue, 1);
  return __shfl_sync(~0u, v, 0);
}
// the producer warp joins the routing-positions barrier (2) once, before reading s_tok / s_pos
SGL_DEVICE void wait_positions(bool& ready, int nthr) {
  if (!ready) { __syncwarp(); asm volatile("bar.sync 2, %0;" :: "r"(nthr) : "memory"); ready = true; }
}
// decoded units pass producer -> consumers (-> epilogue) as 9-int records in smem (s_ui)
SGL_DEVICE void put_unit(int* q_, const Unit& un) {
  q_[0] = un.mode; q_[1] = un.e; q_[2] = un.nt; q_[3] = un.ch; q_[4] = un.ntok; q_[5] = un.pbase; q_[6] = un.half; q_[7] = un.kp; q_[8] = un.sj;
}
SGL_DEVICE Unit get_unit(const int* q_) {
  Unit r_; r_.mode = q_[0]; r_.e = q_[1]; r_.nt = q_[2]; r_.ch = q_[3]; r_.ntok = q_[4]; r_.pbase = q_[5]; r_.half = q_[6]; r_.kp = q_[7]; r_.sj = q_[8]; return r_;
}

// routing (identical in every block): pair p -> local expert s_e[p] (255: not local), rank inside its 32-pair chunk
// s_rk[p], per-chunk counts tab[c][e] -> exclusive prefix over chunks, sorted position s_off[e] + tab + s_rk
SGL_DEVICE void route_load(const int* __restrict__ ids, uint8_t* s_e, short* tab, int P, int nchk, int E, int lo, int tid, int nthr) {
  #pragma unroll 1
  for (int i = tid; i < nchk * E; i += nthr) tab[i] = 0;
  const int4* ids4 = (const int4*)ids;
  const int n4 = P >> 2;
  #pragma unroll 1
  for (int b = 0; b < n4; b += 4 * nthr) {
    int4 v[4];
    UNROLL for (int r = 0; r < 4; ++r) { const int i = b + r * nthr + tid; if (i < n4) v[r] = __ldg(ids4 + i); }
    UNROLL for (int r = 0; r < 4; ++r) {
      const int i = b + r * nthr + tid;
      if (i < n4) {
        const int a0 = v[r].x - lo, a1 = v[r].y - lo, a2 = v[r].z - lo, a3 = v[r].w - lo;
        u32 pk = ((a0 >= 0 && a0 < E) ? (u32)a0 : 255u) | (((a1 >= 0 && a1 < E) ? (u32)a1 : 255u) << 8) |
                 (((a2 >= 0 && a2 < E) ? (u32)a2 : 255u) << 16) | (((a3 >= 0 && a3 < E) ? (u32)a3 : 255u) << 24);
        *(u32*)(s_e + 4 * i) = pk;
      }
    }
  }
}
SGL_DEVICE void route_rank(const uint8_t* s_e, uint8_t* s_rk, short* tab, int P, int nchk, int E, int lane, int warp, int nwarp) {
  #pragma unroll 1
  for (int c = warp; c < nchk; c += nwarp) {
    const int p = c * 32 + lane;
    const int e = (p < P) ? s_e[p] : 255;
    const u32 peers = __match_any_sync(~0u, e);
    const int rk = __popc(peers & ((1u << lane) - 1u));
    if (p < P) s_rk[p] = (uint8_t)rk;
    if (e != 255 && rk == 0) tab[c * E + e] = (short)__popc(peers);
  }
}
// multi-warp chunk scan: each warp scans a chunk range (1), then adds the preceding warps' totals (2)
SGL_DEVICE void route_scan1(short* tab, short* s_wsum, int nchk, int E, int lane, int warp, int nwarp) {
  const int per = (nchk + nwarp - 1) / nwarp;
  const int c0 = warp * per, c1 = min(nchk, c0 + per);
  int run = 0;
  if (lane < E)
    for (int c = c0; c < c1; ++c) { const int t = tab[c * E + lane]; tab[c * E + lane] = (short)run; run += t; }
  if (lane < E) s_wsum[warp * E + lane] = (short)run;
}
SGL_DEVICE void route_scan2(short* tab, short* s_wsum, int nchk, int E, int lane, int warp, int nwarp) {
  const int per = (nchk + nwarp - 1) / nwarp;
  const int c0 = warp * per, c1 = min(nchk, c0 + per);
  int base = 0;
  if (lane < E) _Pragma("unroll 1") for (int w = 0; w < warp; ++w) base += s_wsum[w * E + lane];
  if (lane < E && base) _Pragma("unroll 1") for (int c = c0; c < c1; ++c) tab[c * E + lane] += (short)base;
}
SGL_DEVICE void route_pos(const uint8_t* s_e, const uint8_t* s_rk, const short* tab, const int* s_off, short* s_tok, short* s_pos,
                          int P, int E, int tid, int nthr_c) {
  #pragma unroll 1
  for (int p = tid; p < P; p += nthr_c) {
    const int e = s_e[p];
    short pos = -1;
    if (e != 255) {
      pos = (short)(s_off[e] + tab[(p >> 5) * E + e] + s_rk[p]);
      s_tok[pos] = (short)(p >> 3);
    }
    s_pos[p] = pos;
  }
}



template<int V> struct WIC { static constexpr int value = V; };
SGL_DEVICE void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
SGL_DEVICE void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template<int N> SGL_DEVICE void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
SGL_DEVICE u64 wg_desc(u32 addr) {   // no swizzle, K-major: LBO 128 B (K), SBO 4096 B (N: 8-token groups)
  return (u64)((addr & 0x3FFFF) >> 4) | ((u64)(128 >> 4) << 16) | ((u64)(4096 >> 4) << 32);
}
SGL_DEVICE void wgmma_n64(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc) : "memory");
}
// hot-unit operands of one m-tile and 128-k group: the lane's code words of the two 64-k quads, bf16x2 scales {g, g + 8}
SGL_DEVICE void wg_load(const uint8_t* wp, const uint8_t* sp, uint4 (&wv)[2], u32 (&sg)[2]) {
  wv[0] = *(const uint4*)wp; wv[1] = *(const uint4*)(wp + 512);
  const u32 sw = *(const u32*)sp;
  sg[0] = scale_bcast(sw, 0x4040u | (1u << 8) | 0u, 16u);
  sg[1] = scale_bcast(sw, 0x4040u | (3u << 8) | 2u, 16u);
}
// the A registers of k-step s8 (quad s8 / 4, word s8 % 4)
SGL_DEVICE void wg_a(const uint4 (&wv)[2], const u32 (&sg)[2], int s8, u32* a) {
  const uint4& wq = wv[s8 >> 2];
  const int j = s8 & 3;
  const u32 sc = sg[s8 >> 2];
  u32 r0, r1, r2, r3;
  dq8(j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w, r0, r1, r2, r3);
  a[0] = hmul2l(r0, sc); a[2] = hmul2l(r2, sc); a[1] = hmul2h(r1, sc); a[3] = hmul2h(r3, sc);
}
// hot unit: 256 rows (warp wr owns m-tiles 2wr, 2wr+1; warps 4wg..4wg+3 = warpgroup wg), 64 tokens, 16 stages of 256 k.
// stage slot: W [mt 16][kg 2][qd 2][V8s lane pos 32][4 words] 32 KB (half of each m-tile's KS512 block) | S [mt][kg][128 B] 4 KB
// (+4 KB unused) | X core layout [tg 8][kk 32][t8 8][16 B] 32 KB, core matrix kk = 2 * (kg * 8 + qd * 4 + j) + c holds the
// 8 k = 64 qd + 16 t + 4 j + 2 c + h (t < 4, h < 2) of the V8 k-step (kg, qd, j).
template<int ST, int RING>
SGL_DEVICE void wg_unit(float (&acc)[2][32], uint8_t* smem, u64* full, u64* empty, int& it, int lane, int wr)
{
  const int g = lane >> 2, t4 = lane & 3;
  const int loff16 = lane_w16(g, t4), soff4 = lane_s4(g, t4);
  #pragma unroll 1
  for (int s = 0; s < 16; ++s, ++it) {
    const int slot = it % ST;
    mbar_wait(&full[slot], (it / ST) & 1);
    const uint8_t* ws = smem + slot * RING;
    const uint8_t* ss = ws + 32768;
    const u32 xa0 = smem_u32(ws + 40960);
    #pragma unroll 1
    for (int kg = 0; kg < 2; ++kg) {
      uint4 wv[2][2]; u32 sg[2][2];
      UNROLL for (int m = 0; m < 2; ++m) wg_load(ws + ((wr * 2 + m) * 2 + kg) * 1024 + loff16, ss + ((wr * 2 + m) * 2 + kg) * 128 + soff4, wv[m], sg[m]);
      u32 A[2][2][4];
      UNROLL for (int s8 = 0; s8 < 8; ++s8) {
        const int b = s8 & 1;
        UNROLL for (int m = 0; m < 2; ++m) wg_a(wv[m], sg[m], s8, A[b][m]);
        wg_fence();
        const u32 xa = xa0 + (kg * 8 + s8) * 256;
        UNROLL for (int m = 0; m < 2; ++m) wgmma_n64(acc[m], A[b][m][0], A[b][m][1], A[b][m][2], A[b][m][3], wg_desc(xa));
        wg_commit();
        wg_wait<1>();
      }
    }
    wg_wait<0>();
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
  }
}

SGL_DEVICE void route_rank_scan_w(const uint8_t* s_e, uint8_t* s_rk, short* tab, short* s_wsum, int P, int nchk, int E, int lane, int warp, int nwarp) {
      const int per = (nchk + nwarp - 1) / nwarp;
      const int c0 = warp * per, c1 = min(nchk, c0 + per);
      int run = 0;
      #pragma unroll 1
      for (int c = c0; c < c1; ++c) {
        const int p = c * 32 + lane;
        const int e = (p < P) ? s_e[p] : 255;
        const u32 peers = __match_any_sync(~0u, e);
        const int rk = __popc(peers & ((1u << lane) - 1u));
        if (p < P) s_rk[p] = (uint8_t)rk;
        if (e != 255 && rk == 0) tab[c * E + e] = (short)__popc(peers);
        __syncwarp();
        if (lane < E) { const int t = tab[c * E + lane]; tab[c * E + lane] = (short)run; run += t; }
      }
      if (lane < E) s_wsum[warp * E + lane] = (short)run;
}
SGL_DEVICE void route_load_w2(const int* __restrict__ ids, uint8_t* s_e, short* tab, int P, int nchk, int E, int lo, int tid, int nthr) {
  const int4* ids4 = (const int4*)ids;
  const int n4 = P >> 2;
  #pragma unroll 1
  for (int b = 0; b < n4; b += 2 * nthr) {
    int4 v[2];
    UNROLL for (int r = 0; r < 2; ++r) { const int i = b + r * nthr + tid; if (i < n4) v[r] = __ldg(ids4 + i); }
    if (b == 0) {
      #pragma unroll 1
      for (int i = tid; i < (nchk * E + 1) >> 1; i += nthr) ((u32*)tab)[i] = 0u;
    }
    UNROLL for (int r = 0; r < 2; ++r) {
      const int i = b + r * nthr + tid;
      if (i < n4) {
        const u32 a0 = (u32)(v[r].x - lo), a1 = (u32)(v[r].y - lo), a2 = (u32)(v[r].z - lo), a3 = (u32)(v[r].w - lo);
        const u32 c0 = a0 < (u32)E ? a0 : 255u, c1 = a1 < (u32)E ? a1 : 255u, c2 = a2 < (u32)E ? a2 : 255u, c3 = a3 < (u32)E ? a3 : 255u;
        *(u32*)(s_e + 4 * i) = __byte_perm(__byte_perm(c0, c1, 0x0040), __byte_perm(c2, c3, 0x0040), 0x5410);
      }
    }
  }
}

// post-expert norm weights of row group wr of W2 row tile nt, rows g and g + 8 of each m-tile
template<class G>
SGL_DEVICE void norm_w(const float* __restrict__ nw, int nt, int wr, int g, float (&nwr)[G::MT][2]) {
  UNROLL for (int m = 0; m < G::MT; ++m) {
    const int rb = (nt * (G::MT * G::WR) + wr * G::MT + m) * 16 + g;
    nwr[m][0] = __ldg(nw + rb); nwr[m][1] = __ldg(nw + rb + 8);
  }
}
// Epilogue of warp wr's rows of a normal unit. W13: SiLU(gate) * up -> inter (bf16; the unit's first row tile zeroes
// its tokens' sums of squares). W2: bf16 expert outputs -> y, sums of squares of the normed outputs -> ssq.
// s_g1 / s_g2: per-expert global scales (W13 / W2); scaled: the accumulators already carry it.
template<class G>
SGL_DEVICE void unit_epilogue(const float (&acc)[G::ACC], const Unit& un, const float* s_g1, const float* s_g2, bool scaled,
    const float (&nwr)[G::MT][2], int wr, int lane, int P, bf16_t* __restrict__ inter,
    bf16_t* __restrict__ y, double* __restrict__ ssq)
{
  constexpr int MT = G::MT, NT = G::NT, WR = G::WR, KS = G::KS, H = 4096;
  const int g = lane >> 2, t4 = lane & 3;
  if (un.mode == 1) {
    const float gs = scaled ? 1.f : s_g1[un.e];
    UNROLL for (int m = 0; m < MT; m += 2) {
      const u32 c16 = (u32)((un.nt * G::NMT + wr * MT + m) >> 1) * 16u;   // 16-aligned k chunk
      bf16_t* ib = inter + ((size_t)(c16 / KS) * P + un.pbase + 2 * t4) * (G::XSTR / 2) + (c16 % KS) + g;
      UNROLL for (int n = 0; n < NT; ++n)
        UNROLL for (int i = 0; i < 4; ++i) {
          const int ti = n * 8 + 2 * t4 + (i & 1);
          const float hg = stock_scale(acc[(m * NT + n) * 4 + i], gs), hu = stock_scale(acc[((m + 1) * NT + n) * 4 + i], gs);
          const float v = silu_f(hg) * hu;
          if (ti < un.ntok) ib[(n * 8 + (i & 1)) * (G::XSTR / 2) + ((i >> 1) << 3)] = __float2bfloat16_rn(v);
        }
    }
    if (un.nt == 0 && wr == 0)
      for (int ti = lane; ti < un.ntok; ti += 32) ssq[un.pbase + ti] = 0.0;
  } else {
    const float gs = scaled ? 1.f : s_g2[un.e];
    float sq[2 * NT];                  // [n][token column 2t4 / 2t4+1]
    UNROLL for (int n = 0; n < NT; ++n) {
      float sq0 = 0.f, sq1 = 0.f;
      UNROLL for (int m = 0; m < MT; ++m) {
        const int rbase = (un.nt * (MT * WR) + wr * MT + m) * 16 + g;
        UNROLL for (int i = 0; i < 4; ++i) {
          const int ti = n * 8 + 2 * t4 + (i & 1);
          const int row = rbase + ((i >> 1) << 3);
          const float v = stock_scale(acc[(m * NT + n) * 4 + i], gs);
          const bf16_t vb = __float2bfloat16_rn(v);
          if (ti < un.ntok) y[(size_t)(un.pbase + ti) * H + row] = vb;
          const float vn = __bfloat162float(vb) * nwr[m][i >> 1];
          if (i & 1) sq1 += vn * vn; else sq0 += vn * vn;
        }
      }
      sq[2 * n] = sq0; sq[2 * n + 1] = sq1;
    }
    {
      // reduce-scatter over g (lane bits 4, 3, 2): lane group g ends with value index (g >> (3 - log2 2NT))
      int cnt = 2 * NT, idx = 0;
      UNROLL for (int o = 16; o >= 4; o >>= 1) {
        const bool hi = (lane & o) != 0;
        if (cnt > 1) {
          const int hf = cnt >> 1;
          UNROLL for (int j = 0; j < hf; ++j) {
            const float a_ = sq[j], b_ = sq[j + hf];
            sq[j] = (hi ? b_ : a_) + __shfl_xor_sync(~0u, hi ? a_ : b_, o);
          }
          if (hi) idx += hf;
          cnt = hf;
        } else {
          sq[0] += __shfl_xor_sync(~0u, sq[0], o);
        }
      }
      constexpr int SH = (2 * NT >= 8) ? 0 : (2 * NT == 4) ? 1 : 2;     // lanes sharing one value: low SH bits of g
      const int ti = (idx >> 1) * 8 + 2 * t4 + (idx & 1);
      if ((g & ((1 << SH) - 1)) == 0 && ti < un.ntok) atomicAdd(&ssq[un.pbase + ti], (double)sq[0]);
    }
  }
}
// instantiated as moe_verwg<2,4,8,1,2,1> (WK = 1, 8-bit scales)
template<int MT, int NT, int WR, int WK, int ST, int BPS>
__global__ void __launch_bounds__((WR * WK + 2) * 32, BPS)
moe_verwg(const uint8_t* __restrict__ w13q, const uint8_t* __restrict__ w13s,
          const uint8_t* __restrict__ w2q, const uint8_t* __restrict__ w2s,
          const float* __restrict__ gs13, const float* __restrict__ gs2, const float* __restrict__ nw,
          const bf16_t* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ topw,
          bf16_t* __restrict__ inter, bf16_t* __restrict__ y, double* __restrict__ ssq,
          int* __restrict__ ctrv, bf16_t* __restrict__ out, short* __restrict__ gtp, const int* __restrict__ ph,
          int M, int E, int lo, u32 mul2, float gmul, float eps,
          const uint8_t* __restrict__ w13n, const uint8_t* __restrict__ w13ns, const uint8_t* __restrict__ w2n, const uint8_t* __restrict__ w2ns,
          uint8_t* __restrict__ xg, uint8_t* __restrict__ interh, int xk, float* __restrict__ kscr, int* __restrict__ kflag)
{
  typedef Cfg<MT, NT, WR, WK, ST> G;
  constexpr int H = 4096, I = 4096, N1 = 2 * I, KS = G::KS;
  constexpr int NST = H / KS;   // K = 4096 for both GEMMs
  constexpr int NT1 = N1 / G::TR, NT2 = H / G::TR;
  extern __shared__ __align__(128) uint8_t smem[];
  u64* full = (u64*)(smem + ST * G::STAGE + G::RED_FLOATS * 4);
  u64* empty = full + ST;
  int* s_unit = (int*)(empty + ST);
  const int P = M * 8;
  short* s_tok = (short*)(s_unit + ST + 4);   // [P] token of sorted position
  short* s_pos = s_tok + ((P + 7) & ~7);             // [P] sorted position of pair (-1: not local)
  short* s_rdy = s_pos + ((P + 7) & ~7);   // readiness order
  __shared__ int s_cnt[EMAX], s_off[EMAX], s_nch[EMAX], s_pu1[EMAX + 1], s_pu2[EMAX + 1];
  __shared__ float s_g1[EMAX], s_g2[EMAX];
  __shared__ int s_ready[EMAX];
  __shared__ int s_nh[EMAX], s_hcb[EMAX], s_ord[32], s_xk, s_offr[33], s_done[32], s_rank[32], s_h[33];
  __shared__ int s_ui[ST * 9];
  __shared__ u64 s_rfull[2], s_rfree[2];
  __shared__ int s_rc[2];
  __shared__ int s_gsel;   // counter bank of this call (generation parity)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nthr = blockDim.x, nwarp = nthr >> 5;
  // all units come from the global queue; the first claim is issued here to overlap the routing
  int first_u = 0;
  if (warp == G::NW && lane == 0) {
    const int gs_ = __ldcg(ctrv + 192) & 1;
    s_gsel = gs_;
    asm volatile("atom.global.inc.u32 %0, [%1], 0x7fffffff;" : "=r"(first_u) : "l"(ctrv + gs_ * 96) : "memory");
  }
  if (warp == G::NW && lane == 1) {   // prefetch this CTA's slice of x into L2
    const unsigned tot = (unsigned)M * 8192u, per = ((tot / gridDim.x) + 255u) & ~255u, a = blockIdx.x * per;
    if (a < tot) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const uint8_t*)x + a), "r"(min(per, tot - a)) : "memory");
  }
  float g1v = 0.f, g2v = 0.f;
  if (tid < E) { const int q_ = __ldg(ph + tid); g1v = __ldg(gs13 + q_); g2v = __ldg(gs2 + q_); }
  int* ctr = ctrv;

  // routing (identical in every block)
  {
    // routing scratch aliases the last stage slot: the producer only fills it after positions are done
    uint8_t* s_e = smem + (ST - 1) * G::STAGE;   // [P] local expert or 255
    uint8_t* s_rk = s_e + ((P + 15) & ~15);             // [P] rank inside its 32-pair chunk
    short* tab = (short*)(s_rk + ((P + 15) & ~15));     // [nchk][E] chunk counts -> prefix
    const int nchk = (P + 31) >> 5;
    route_load_w2(ids, s_e, tab, P, nchk, E, lo, tid, nthr);
    if (tid == 0) {
      for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], G::NW); }
      mbar_init(&s_rfull[0], WR); mbar_init(&s_rfull[1], WR); mbar_init(&s_rfree[0], 1); mbar_init(&s_rfree[1], 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid < E) { s_g1[tid] = g1v * gmul; s_g2[tid] = g2v * gmul; s_ready[tid] = 0; }
    __syncthreads();
    if (blockIdx.x == 0 && tid < 96) ctrv[(s_gsel ^ 1) * 96 + tid] = 0;   // next call's bank (nthr = 320 >= 96)
    ctr = ctrv + s_gsel * 96;
    // per-expert exclusive scan over chunks (lane = expert); warps rank + scan contiguous chunk ranges
    short* s_wsum = tab + nchk * E;                     // [32][E] per-warp chunk totals
    route_rank_scan_w(s_e, s_rk, tab, s_wsum, P, nchk, E, lane, warp, nwarp);
    __syncthreads();
    route_scan2(tab, s_wsum, nchk, E, lane, warp, nwarp);
    if (warp == 0) {
      int run = 0;
      if (lane < E) { _Pragma("unroll") for (int w = 0; w < G::NW + 2; ++w) run += s_wsum[w * E + lane]; }
      const int cnt = (lane < E) ? run : 0;
      int xs = cnt;
      UNROLL for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(~0u, xs, o); if (lane >= o) xs += yv; }
      // hot experts (> 32 tokens): nh_ 64-token chunks (a remainder > 32 becomes one more hot chunk)
      int nh_ = 0, rem_ = cnt;
      if (cnt > 32) { nh_ = cnt >> 6; rem_ = cnt & 63; if (rem_ > 32) { ++nh_; rem_ = 0; } }
      const int nch = nh_ + ((rem_ + 31) >> 5);
      int hb_ = nh_;
      for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(~0u, hb_, o); if (lane >= o) hb_ += yv; }
      if (lane < E) s_hcb[lane] = hb_ - nh_;
      const int u1e = nch * NT1, u2e = nch * NT2;
      int rk_ = lane;
      {      // rank order: early normal experts (first >= grid W13 units), hot experts, late normal experts
        const u32 lt = (1u << lane) - 1u;
        const bool hot_ = lane < E && nh_ > 0;
        int c1 = (lane < E && !hot_) ? u1e : 0, x1 = c1;
        UNROLL for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(~0u, x1, o); if (lane >= o) x1 += yv; }
        const bool early = lane < E && !hot_ && (x1 - c1) < (int)gridDim.x;
        const u32 hm = __ballot_sync(~0u, hot_), em = __ballot_sync(~0u, early);
        const u32 lm = __ballot_sync(~0u, lane < E) & ~hm & ~em;
        int lr = __popc(lm & lt);
        if (lane < E) rk_ = early ? __popc(em & lt) : hot_ ? __popc(em) + __popc(hm & lt) : __popc(em) + __popc(hm) + lr;
      }
      s_ord[rk_] = lane;
      __syncwarp();
      const int eo = s_ord[lane];
      const int u1 = __shfl_sync(~0u, u1e, eo), u2 = __shfl_sync(~0u, u2e, eo);
      int a1 = u1, a2 = u2;
      UNROLL for (int o = 1; o < 32; o <<= 1) {
        const int b1 = __shfl_up_sync(~0u, a1, o), b2 = __shfl_up_sync(~0u, a2, o);
        if (lane >= o) { a1 += b1; a2 += b2; }
      }
      {   // K-split tail only over trailing normal W2 units
        const int nho = __shfl_sync(~0u, nh_, eo), ncho = __shfl_sync(~0u, nch, eo);
        int lh = (nho > 0) ? (a2 - u2) + (NT2 - 1) * ncho + nho : 0;   // one past the last hot W2 unit of this rank
        UNROLL for (int o = 16; o > 0; o >>= 1) lh = max(lh, __shfl_xor_sync(~0u, lh, o));
        const int tot2 = __shfl_sync(~0u, a2, 31);
        if (lane == 0) s_xk = max(0, min(xk, tot2 - lh));
      }
      {
        const int co = __shfl_sync(~0u, cnt, eo);
        int xo = co;
        UNROLL for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(~0u, xo, o); if (lane >= o) xo += yv; }
        s_offr[lane] = xo - co; s_done[lane] = 0; if (lane < E) s_rank[eo] = lane;
        if (lane == 31) s_offr[32] = xo;
      }
      if (lane < E) { s_cnt[lane] = cnt; s_off[lane] = xs - cnt; s_nch[lane] = nch; s_nh[lane] = nh_; s_pu1[lane] = a1 - u1; s_pu2[lane] = a2 - u2; }
      if (lane == 31) { s_pu1[E] = a1; s_pu2[E] = a2; }
    }
    __syncthreads();
    // positions: done by the consumer warps while the producer starts streaming weights
    if (warp < G::NW || warp == G::NW + 1) {
      if (warp < G::NW) route_pos(s_e, s_rk, tab, s_off, s_tok, s_pos, P, E, tid, G::NW * 32);
      asm volatile("bar.arrive 2, %0;" :: "r"(nthr) : "memory");
      asm volatile("bar.sync 15, %0;" :: "r"((G::NW + 1) * 32) : "memory");
      // hot chunks: gather x rows into xg in the wgmma core layout [hc][stage 16][tg 8][kk 32][t8 8][16 B]; rows are
      // spread over CTAs, half rows (32 quads) over the NW consumer warps + the gather warp
      {
        const int gw = warp < G::NW ? warp : G::NW;
        const int nslot = gridDim.x, my = blockIdx.x;
        int tot = 0, j = 0;
        for (int e = 0; e < E; ++e) {
          const int nh = s_nh[e];
          if (nh == 0) continue;
          const int nr = min(s_cnt[e], nh * 64);
          const int i0 = ((my - tot) % nslot + nslot) % nslot;
          for (int i = i0; i < nr; i += nslot, j += 2) {
            #pragma unroll 1
            for (int hh = 0; hh < 2; ++hh) {
              if ((j + hh) % (G::NW + 1) != gw) continue;
              const int t = s_tok[s_off[e] + i];
              const uint4* src = (const uint4*)(x + (size_t)t * H);
              uint8_t* dst = xg + (size_t)(s_hcb[e] + (i >> 6)) * 524288 + ((i & 63) >> 3) * 4096 + (i & 7) * 16;
              const int Q = hh * 32 + lane;      // 64-k quad Q: u32 8t + jc -> core row jc (= 2j + c), element t
              uint4 v[8];
              UNROLL for (int c = 0; c < 8; ++c) v[c] = __ldg(src + Q * 8 + c);
              uint8_t* d0 = dst + (Q >> 2) * 32768 + (Q & 3) * 1024;
              UNROLL for (int jc = 0; jc < 8; ++jc) {
                const int h = jc >> 2, cc = jc & 3;
                #define V8C(V) (cc == 0 ? (V).x : cc == 1 ? (V).y : cc == 2 ? (V).z : (V).w)
                *(uint4*)(d0 + jc * 128) = make_uint4(V8C(v[h]), V8C(v[2 + h]), V8C(v[4 + h]), V8C(v[6 + h]));
                #undef V8C
              }
            }
          }
          tot += nr;
        }
        fence_proxy_async();
      }
      asm volatile("bar.sync 15, %0;" :: "r"((G::NW + 1) * 32) : "memory");
    }
    if (warp == G::NW + 1) {
      if (lane == 0) red_release(&ctr[90], 1);
      {
        // token readiness order s_ts: counting sort on 1 + max rank of the token's local experts (0: none)
        short* s_ts = s_rdy;
        uint8_t* s_key = (uint8_t*)(s_ts + ((M + 15) & ~15));
        for (int i = lane; i < 33; i += 32) s_h[i] = 0;
        __syncwarp();
        for (int t = lane; t < M; t += 32) {
          int k = 0;
          UNROLL for (int q = 0; q < 8; ++q) if (s_pos[t * 8 + q] >= 0) k = max(k, 1 + s_rank[__ldg(ids + t * 8 + q) - lo]);
          s_key[t] = (uint8_t)k; atomicAdd(&s_h[k], 1);
        }
        __syncwarp();
        {
          const int hv = s_h[lane]; int xv = hv;
          UNROLL for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(~0u, xv, o); if (lane >= o) xv += yv; }
          __syncwarp();
          s_h[lane] = xv - hv;          // bucket 32 (rank 31 owner) handled below
          if (lane == 31) s_h[32] = xv;
        }
        __syncwarp();
        for (int t = lane; t < M; t += 32) { const int k = s_key[t]; s_ts[atomicAdd(&s_h[k], 1)] = (short)t; }
      }
    }
  }
  const int U1 = s_pu1[E], U2F = s_pu2[E];
  const int XK = s_xk;
  const int U2 = U2F + XK, UT = U1 + U2;

  // unit u -> (mode, expert, row tile, chunk); the last XK normal W2 units appear twice (K halves, half = 1 / 2)
  auto decode = [&](int u) -> Unit {
    Unit r;
    r.mode = (u < U1) ? 1 : 2;
    int v = (u < U1) ? u : u - U1;
    int kh = 0, sjk = 0;
    if (r.mode == 2 && v >= U2F - XK) { const int h = v - (U2F - XK), j = h < XK ? h : h - XK; v = (U2F - XK) + j; kh = 1 + (h >= XK); sjk = j; }
    const int* pu = (u < U1) ? s_pu1 : s_pu2;
    const int lo_ = 31 - __clz(__ballot_sync(~0u, lane < E && pu[min(lane, E - 1)] <= v));
    r.e = s_ord[lo_];
    const int rr = v - pu[lo_];
    const int nch = s_nch[r.e];
    { float rc_; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc_) : "f"(__int2float_rn(nch))); r.nt = __float2int_rz((__int2float_rn(rr) + 0.5f) * rc_); } r.ch = rr - r.nt * nch;
    r.half = kh;
    {
      const int nh = s_nh[r.e];
      if (r.ch < nh) { r.kp = 1; r.ntok = min(64, s_cnt[r.e] - r.ch * 64); r.pbase = s_off[r.e] + r.ch * 64; r.sj = s_hcb[r.e] + r.ch; }
      else { const int c2 = r.ch - nh; r.kp = 0; r.ntok = min(32, s_cnt[r.e] - nh * 64 - c2 * 32); r.pbase = s_off[r.e] + nh * 64 + c2 * 32; }
      if (!r.kp) r.sj = sjk;
    }
    return r;
  };

  if (warp == G::NW) {
    // producer
    const u64 pol_w = policy_evict_first();
    const u64 pol_x = policy_evict_last();
    int it = 0;
    bool pos_ready = false;
    bool xg_ok = false;
    int u = __shfl_sync(~0u, first_u, 0);
    if (lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((const void*)w13n) : "memory"); asm volatile("prefetch.tensormap [%0];" :: "l"((const void*)w13ns) : "memory"); asm volatile("prefetch.tensormap [%0];" :: "l"((const void*)w2n) : "memory"); asm volatile("prefetch.tensormap [%0];" :: "l"((const void*)w2ns) : "memory"); }
    auto unit_body = [&](auto MD, const Unit un) {
      constexpr int MODE = decltype(MD)::value;
      const int e = un.e;
      if (un.kp) {
        // hot unit producer: 16 stages of 256 k; W/S tensor-map copies + gathered activations
        const int nmt_all = (MODE == 1 ? N1 : H) / 16;
        for (int s = 0; s < 16; ++s, ++it) {
          const int slot = it % ST;
          mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
          uint8_t* st = smem + slot * G::STAGE;
          if (lane == 0 && s == 0) {
            s_unit[slot] = u;
            put_unit(s_ui + slot * 9, un);
          }
          wait_positions(pos_ready, nthr);
          if (MODE == 2 && !s_ready[e]) {
            const int need = s_nch[e] * NT1 * WR;
            while (ld_acquire(&ctr[8 + e]) < need) __nanosleep(64);
            fence_proxy_async();
            __syncwarp();
            if (lane == 0) s_ready[e] = 1;
          }
          if (MODE == 1 && !xg_ok) {
            while (ld_acquire(&ctr[90]) < (int)gridDim.x) __nanosleep(64);
            fence_proxy_async();
            xg_ok = true;
          }
          if (lane == 0) mbar_expect_tx(&full[slot], 32768 + 4096 + 32768);
          __syncwarp();
          if (lane == 0) {     // w13n / w13ns / w2n / w2ns = tensor maps (3-D [row][1 KB piece][u32])
            const int row = (__ldg(ph + e) * 8 + (s >> 1)) * nmt_all + un.nt * 16;
            tma3d(st, MODE == 1 ? w13n : w2n, 0, 2 * (s & 1), row, &full[slot], pol_w);
            tma3d(st + 32768, MODE == 1 ? w13ns : w2ns, 0, 2 * (s & 1), row, &full[slot], pol_w);
          }
          if (lane == 0)
            bulk_g2s(st + 40960, (MODE == 1 ? xg : interh) + (size_t)un.sj * 524288 + (size_t)s * 32768, 32768, &full[slot], pol_x);
          __syncwarp();
          if (s == 15) {
            u = claim(&ctr[0], lane);
          }
        }
        return;
      }
      const uint8_t* wq = (MODE == 1) ? w13q : w2q;
      const uint8_t* wsc = (MODE == 1) ? w13s : w2s;
      const int nmt_all = (MODE == 1 ? N1 : H) / 16;
      const uint8_t* wbase = wq + ((size_t)__ldg(ph + e) * NST * nmt_all + (size_t)un.nt * G::NMT) * (KS * 8);
      const uint8_t* sbase = wsc + ((size_t)__ldg(ph + e) * NST * nmt_all + (size_t)un.nt * G::NMT) * KS;
      const bf16_t* xrow[(G::TT + 31) / 32];
      const int nst_u = un.half ? NST / 2 : NST;
      const int k0 = un.half ? (un.half - 1) * (NST / 2) : 0;
      const u32 bytes = G::W_BYTES + G::S_BYTES + un.ntok * (MODE == 1 ? KS * 2 : G::XSTR);
      for (int s = 0; s < nst_u; ++s, ++it) {
        const int slot = it % ST;
        mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
        uint8_t* st = smem + slot * G::STAGE;
        if (MODE == 2) wait_positions(pos_ready, nthr);
        if (lane == 0) {
          if (s == 0) s_unit[slot] = u;
          if (s == 0) put_unit(s_ui + slot * 9, un);
          mbar_expect_tx(&full[slot], bytes);
          {
            const int kc = k0 + s;
            bulk_g2s(st, wbase + (size_t)kc * nmt_all * (KS * 8), G::W_BYTES, &full[slot], pol_w);
            bulk_g2s(st + G::W_BYTES, sbase + (size_t)kc * nmt_all * KS, G::S_BYTES, &full[slot], pol_w);
          }
          if (MODE == 2) {
            if (!s_ready[e]) {
              const int need = s_nch[e] * NT1 * WR;
              while (ld_acquire(&ctr[8 + e]) < need) __nanosleep(64);
              fence_proxy_async();
              s_ready[e] = 1;
            }
            // inter packed [kc][P][520] bf16: ntok consecutive padded rows
            const int kc = k0 + s;
            bulk_g2s(st + G::W_BYTES + G::S_BYTES, inter + ((size_t)kc * P + un.pbase) * (G::XSTR / 2), un.ntok * G::XSTR, &full[slot], pol_x);
          }
        }
        wait_positions(pos_ready, nthr);
        if (MODE == 1 && s == 0) {
          UNROLL for (int i = 0; i < (G::TT + 31) / 32; ++i) {
            const int ti = lane + 32 * i;
            const int row = (ti < un.ntok) ? s_tok[un.pbase + ti] : 0;
            xrow[i] = x + (size_t)row * H;
          }
        }
        if (MODE == 1) {
          __syncwarp();
          UNROLL for (int i = 0; i < (G::TT + 31) / 32; ++i) {
            const int ti = lane + 32 * i;
            if (ti < un.ntok)
              bulk_g2s(st + G::W_BYTES + G::S_BYTES + ti * G::XSTR, xrow[i] + (size_t)s * KS, KS * 2, &full[slot], pol_x);
          }
        }
        __syncwarp();   // keep the warp's lanes in one stage (lanes running ahead hang the ring)
        if (s == nst_u - 1) {
          // claim the next unit while this one's last stages are consumed
          u = claim(&ctr[0], lane);
        }
      }
    };
    while (u < U1) unit_body(WIC<1>(), decode(u));
    wait_positions(pos_ready, nthr);
    while (u < UT) unit_body(WIC<2>(), decode(u));
    if (lane == 0 && u == UT + (int)gridDim.x - 1) atomicAdd(&ctrv[192], 1);   // last claim: every block has read the generation
    wait_positions(pos_ready, nthr);
    // sentinel stage: no more work
    {
      const int slot = it % ST;
      mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
      if (lane == 0) { s_unit[slot] = -1; mbar_arrive(&full[slot]); }
      __syncwarp();
    }
  } else {
    // consumers (synchronous epilogue)
    // The publisher warp first runs warm-up passes (no stores: ntok <= 0) through the consumers' epilogue code (W13, W2;
    // normal units), so its first use does not wait on cold instruction fetches queued behind the weight stream.
    static_assert(WK == 1, "moe_verwg: WK = 1 only");
    const int wr = warp, wk = 0;
    const int g = lane >> 2, t4 = lane & 3;
    int it = 0, kr = 0;
    int warm = warp < G::NW ? 0 : 2;
    for (;;) {
      const int slot0 = it % ST;
      int u = 0;
      Unit un;
      if (warm) {
        un.mode = 1 + (warm & 1); un.kp = 0; un.e = 0; un.nt = 0; un.ch = 0; un.ntok = min(0, s_cnt[0]); un.pbase = 0; un.half = 0; un.sj = 0;
      } else {
      mbar_wait(&full[slot0], (it / ST) & 1);
      u = s_unit[slot0];
      if (u < 0) {
        if (lane == 0) {
          const int rb = kr & 1;
          mbar_wait(&s_rfree[rb], ((kr >> 1) - 1) & 1);
          if (wr == 0) s_rc[rb] = -1;
          mbar_arrive(&s_rfull[rb]);
        }
        break;
      }
      un = get_unit(s_ui + slot0 * 9);
      }
      if (un.kp) {
      // hot unit: 2 m-tiles x 64 tokens per warp (wgmma); the epilogue writes interh in the core layout
      float acc[64];
      UNROLL for (int i = 0; i < 64; ++i) acc[i] = 0.f;
      float nwr[MT][2];
      if (un.mode == 2) {
        norm_w<G>(nw, un.nt, wr, g, nwr);
      }
      wg_unit<ST, G::STAGE>(*reinterpret_cast<float (*)[2][32]>(acc), smem, full, empty, it, lane, wr);
      {
        if (un.mode == 1) {
          const float gs = s_g1[un.e];
          UNROLL for (int m = 0; m < MT; m += 2) {
            const u32 c16 = (u32)((un.nt * G::NMT + wr * MT + m) >> 1) * 16u;
            uint8_t* hb = interh + (size_t)un.sj * 524288 + (c16 >> 8) * 32768 + (((c16 >> 6) & 3) * 8 + (g >> 1)) * 128 + (2 * t4) * 16 + (((c16 >> 4) & 3) * 2 + (g & 1)) * 2;
            UNROLL for (int n = 0; n < 8; ++n)
              UNROLL for (int i = 0; i < 4; ++i) {
                const int ti = n * 8 + 2 * t4 + (i & 1);
                const float hg = stock_scale(acc[(m * 8 + n) * 4 + i], gs), hu = stock_scale(acc[((m + 1) * 8 + n) * 4 + i], gs);
                const float v = silu_f(hg) * hu;
                if (ti < un.ntok) *(bf16_t*)(hb + n * 4096 + (i & 1) * 16 + (i >> 1) * 512) = __float2bfloat16_rn(v);
              }
          }
          if (un.nt == 0 && wr == 0)
            for (int ti = lane; ti < un.ntok; ti += 32) ssq[un.pbase + ti] = 0.0;
        } else {
          const float gs = s_g2[un.e];
          UNROLL for (int n = 0; n < 8; ++n) {
            float sq0 = 0.f, sq1 = 0.f;
            UNROLL for (int m = 0; m < MT; ++m) {
              const int rbase = (un.nt * (MT * WR) + wr * MT + m) * 16 + g;
              UNROLL for (int i = 0; i < 4; ++i) {
                const int ti = n * 8 + 2 * t4 + (i & 1);
                const int row = rbase + ((i >> 1) << 3);
                const float v = stock_scale(acc[(m * 8 + n) * 4 + i], gs);
                const bf16_t vb = __float2bfloat16_rn(v);
                if (ti < un.ntok) y[(size_t)(un.pbase + ti) * H + row] = vb;
                const float vn = __bfloat162float(vb) * nwr[m][i >> 1];
                if (i & 1) sq1 += vn * vn; else sq0 += vn * vn;
              }
            }
            UNROLL for (int o = 4; o < 32; o <<= 1) { sq0 += __shfl_xor_sync(~0u, sq0, o); sq1 += __shfl_xor_sync(~0u, sq1, o); }
            if (g == 0) {
              const int ti = n * 8 + 2 * t4;
              if (ti < un.ntok) atomicAdd(&ssq[un.pbase + ti], (double)sq0);
              if (ti + 1 < un.ntok) atomicAdd(&ssq[un.pbase + ti + 1], (double)sq1);
            }
          }
        }
      }
      } else {
      // normal unit (<= 32 tokens): mma.sync dense loop
      float acc[G::ACC];
      UNROLL for (int i = 0; i < G::ACC; ++i) acc[i] = 0.f;
      float (&a3)[MT][NT][4] = *reinterpret_cast<float (*)[MT][NT][4]>(acc);
      float nwr[MT][2];
      if (un.mode == 2) {
        norm_w<G>(nw, un.nt, wr, g, nwr);
      }
      const int ntu = (un.ntok + 7) >> 3;
      if (!warm) {
      {
        const int nstg = un.half ? NST / 2 : NST;
        if (NT >= 4 && ntu == 3) dense_unit<G, (NT >= 4 ? 3 : 1), 2>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
        else if (NT >= 3 && ntu > 2) dense_unit<G, NT, 2>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
        else if (NT >= 2 && ntu > 1) dense_unit<G, (NT >= 2 ? 2 : 1), 2>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
        else dense_unit<G, 1, 2>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
      }
      if (un.half == 1) {       // K-split half 1: fp32 partial to kscr, half 2 finishes
        float* mine = kscr + ((size_t)un.sj * WR + wr) * (G::ACC * 32) + lane;
        UNROLL for (int i = 0; i < G::ACC; ++i) __stcg(mine + i * 32, acc[i]);
        __syncwarp();
        if (lane == 0) {
          const int rb = kr & 1;
          mbar_wait(&s_rfree[rb], ((kr >> 1) - 1) & 1);
          if (wr == 0) s_rc[rb] = -2 - un.sj;
          mbar_arrive(&s_rfull[rb]);
        }
        ++kr;
        continue;
      }
      if (un.half == 2) {
        if (lane == 0) { while (ld_acquire(&kflag[un.sj * WR + wr]) == 0) __nanosleep(20); }
        __syncwarp();
        const float* oth = kscr + ((size_t)un.sj * WR + wr) * (G::ACC * 32) + lane;
        UNROLL for (int i = 0; i < G::ACC; ++i) acc[i] += __ldcg(oth + i * 32);
        if (lane == 0) kflag[un.sj * WR + wr] = 0;
      }
      }
      unit_epilogue<G>(acc, un, s_g1, s_g2, false, nwr, wr, lane, P, inter, y, ssq);
      }
      if (warm) { if (--warm) continue; break; }
      // each storing warp publishes its part (counters count WR warps per unit)
      {
        __syncwarp();
        if (lane == 0) {
          const int rb = kr & 1;
          mbar_wait(&s_rfree[rb], ((kr >> 1) - 1) & 1);
          if (wr == 0) s_rc[rb] = un.mode == 1 ? 8 + un.e : 40 + un.e;
          mbar_arrive(&s_rfull[rb]);
        }
        ++kr;
      }
    }
  if (warp == G::NW + 1) {
    // publisher: one fence + release per unit on behalf of the WR storing warps
    for (int kr = 0;; ++kr) {
      const int rb = kr & 1;
      int c = 0;
      if (lane == 0) {
        mbar_wait(&s_rfull[rb], (kr >> 1) & 1);
        c = s_rc[rb];
        if (c >= 0) { if (c < 40) fence_proxy_async(); red_release(&ctr[c], WR); }
        else if (c <= -2) { asm volatile("fence.acq_rel.gpu;" ::: "memory"); for (int w = 0; w < WR; ++w) atomicAdd(&kflag[(-2 - c) * WR + w], 1); }
        mbar_arrive(&s_rfree[rb]);
      }
      if (__shfl_sync(~0u, c, 0) == -1) break;
    }
  }
  }
  __syncthreads();

  // combine: items (token, 256 columns) claimed in token-readiness order
  const short* s_ts = s_rdy;
  const int NI = M * (H / 256);
  int b0 = claim(&ctr[3], lane);
  while (b0 < NI) {
    const int t = s_ts[b0 >> 4], c = b0 & 15;
    const int idx = c * 256 + lane * 8;
    if (lane < 8) {
      const int p = s_pos[t * 8 + lane];
      if (p >= 0) {
        const int e = __ldg(ids + t * 8 + lane) - lo;
        if (!*(volatile int*)&s_done[e]) {
          const int need = s_nch[e] * NT2 * WR;
          while (ld_acquire(&ctr[40 + e]) < need) __nanosleep(32);
          *(volatile int*)&s_done[e] = 1;
        }
      }
    }
    __syncwarp();
    int bn = 0;
    if (lane == 0) asm volatile("atom.global.inc.u32 %0, [%1], 0x7fffffff;" : "=r"(bn) : "l"(ctr + 3) : "memory");   // next claim in flight (plain atom)
    int pos[8]; uint4 yv[8]; float sq[8];
    UNROLL for (int q = 0; q < 8; ++q) {
      pos[q] = s_pos[t * 8 + q];
      if (pos[q] >= 0) { yv[q] = __ldcg((const uint4*)(y + (size_t)pos[q] * H + idx)); sq[q] = (float)__ldcg(&ssq[pos[q]]); }
    }
    const float4 w0 = *(const float4*)(nw + idx), w1 = *(const float4*)(nw + idx + 4);
    const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float o[8];
    UNROLL for (int i = 0; i < 8; ++i) o[i] = 0.f;
    UNROLL for (int q = 0; q < 8; ++q) {
      if (pos[q] < 0) continue;
      const float rs = rsqrtf(sq[q] * (1.f / H) + eps), sc = topw[t * 8 + q];
      const bf16_t* yb = (const bf16_t*)&yv[q];
      UNROLL for (int i = 0; i < 8; ++i) o[i] = combine_step(o[i], __bfloat162float(yb[i]), wv[i], rs, sc);
    }
    uint4 ov; bf16_t* ob = (bf16_t*)&ov;
    UNROLL for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(o[i]);
    *(uint4*)(out + (size_t)t * H + idx) = ov;
    b0 = __shfl_sync(~0u, bn, 0);
  }
}


// K-split piece predicates / shared slot; CTA-private fp32 staging of the final piece at kscr + KPRIV
#define KS_FINAL(un) (un.kp == (1 << un.half))
#define KS_SLOT(un, w_) (((size_t)un.sj * 3 + un.kp - 1) * WR + (w_))
#define KPRIV (4 << 20)
template<int MT_, int NT_, int WR_, int WK_, int ST_>
struct CfgE : Cfg<MT_, NT_, WR_, WK_, ST_> {
  static constexpr bool BF = (WK_ == 1);
  static constexpr int SB = BF ? 1 : 2;
  static constexpr int NE = BF ? (WR_ >= 4 ? 4 : WR_) : WR_;   // epilogue warps (divides WR)
  static constexpr int RED_FLOATS = BF ? (WR_ * MT_ * NT_ * 4 * 32) / 2 : 2 * WR_ * WK_ * MT_ * NT_ * 4 * 32;
};

template<int MT, int NT, int WR, int WK, int ST, int BPS>
__global__ void __launch_bounds__((WR * WK + 1 + (WK == 1 ? (WR >= 4 ? 4 : WR) : WR)) * 32, BPS)
moe_fused_ep(const uint8_t* __restrict__ w13q, const uint8_t* __restrict__ w13s,
          const uint8_t* __restrict__ w2q, const uint8_t* __restrict__ w2s,
          const float* __restrict__ gs13, const float* __restrict__ gs2, const float* __restrict__ nw,
          const bf16_t* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ topw,
          bf16_t* __restrict__ inter, bf16_t* __restrict__ y, double* __restrict__ ssq,
          int* __restrict__ ctr_, bf16_t* __restrict__ out, short* __restrict__ gtp, const int* __restrict__ ph,
          int M, int E, int lo, u32 mul2, float gmul, float eps, int xk, float* __restrict__ kscr, int* __restrict__ kflag)
{
  typedef CfgE<MT, NT, WR, WK, ST> G;
  constexpr bool IS_DEC = (MT == 4 && NT == 1 && WR == 1 && WK == 4);
  constexpr bool IS_MID = (MT == 4 && NT == 1 && WR == 2 && WK == 2);
  constexpr bool IS_MID16 = (MT == 2 && NT == 2 && WR == 4 && WK == 1);
  constexpr bool VO = (MT == 2 && NT == 4 && WR == 8 && WK == 1);   // VERA: combine items from a queue
  constexpr bool FSCC = !VO;                           // M <= 40 -> nchk <= 12: single-warp chunk scan only
  constexpr bool CBP = IS_MID16;                       // epilogue norm weights loaded before reading the staging
  constexpr bool WPA = IS_MID16 || IS_MID;             // W2 unit: remaining W13 counters acquired in one parallel round
  constexpr bool SNK = IS_MID16;                       // sentinel K-split partials
  constexpr bool TSM = IS_MID16;   // routing tables in smem (else global gtp)
  constexpr bool FP = (NT == 2 || IS_MID || IS_DEC);   // first unit claimed at entry, issued before the routing
  constexpr bool FPA = FP && NT == 2;   // epilogue warp 0 issues the first unit's later stages
  constexpr int H = 4096, I = 4096, N1 = 2 * I, KS = G::KS;
  constexpr int NST = H / KS;
  constexpr int NT1 = N1 / G::TR, NT2 = H / G::TR;
  extern __shared__ __align__(128) uint8_t smem[];
  float* red = (float*)(smem + ST * G::STAGE);
  u64* full = (u64*)(smem + ST * G::STAGE + G::RED_FLOATS * 4);
  u64* empty = full + ST;
  u64* efull = empty + ST;                // [0..1] staging full (count NW), [2..3] staging empty (count NE)
  int* s_unit = (int*)(efull + 4);
  const int P = M * 8;
  short* s_tok = (G::BF && !TSM) ? gtp + (size_t)blockIdx.x * (2 * ((P + 7) & ~7)) : (short*)(s_unit + ST + 4);
  short* s_pos = s_tok + ((P + 7) & ~7);
  __shared__ int s_cnt[EMAX], s_off[EMAX], s_nch[EMAX], s_pu1[EMAX + 1], s_pu2[EMAX + 1];
  __shared__ float s_g1[EMAX], s_g2[EMAX];
  __shared__ int s_ready[EMAX];                      // bit kc: W13 chunk kc of the expert is complete
  __shared__ int s_ui[(ST + 2) * 9];                 // unit records: ring slots, then staging buffers
  __shared__ int s_pre[FP ? 2 : 1];                 // [0] stages already issued for the first unit, [1] first unit
  __shared__ int s_fpx[FP ? G::TT : 1];              // first unit's pairs (activation rows)
  __shared__ int s_fpdone;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nthr = blockDim.x, nwarp = nthr >> 5;
  int first_u = 0;
  __shared__ int s_gsel;
  if (!FP && warp == G::NW && lane == 0) first_u = atomicAdd(ctr_ + 2 * SETSZ + 4, 1);
  int gsv_ = 0;
  if (warp == (FP ? G::NW : G::NW + 1) && lane == 0) { if constexpr (IS_MID) s_gsel = *(volatile int*)(ctr_ + 2 * SETSZ) & 1; else gsv_ = *(volatile int*)(ctr_ + 2 * SETSZ); }
  int fu0 = 0;
  if (FPA && tid == 0) s_fpdone = 0;
  if (FP && warp == G::NW + 1 && lane == 0) asm volatile("atom.global.inc.u32 %0, [%1], 0x7fffffff;" : "=r"(fu0) : "l"(ctr_ + 2 * SETSZ + 4) : "memory");
  float g1v = 0.f, g2v = 0.f;
  if (tid < E) { const int q_ = __ldg(ph + tid); g1v = __ldg(gs13 + q_); g2v = __ldg(gs2 + q_); }

  // routing (identical in every block)
  {
    // routing scratch: last stage slot, or the staging buffer for FP
    static_assert(!FP || G::RED_FLOATS * 4 >= 1024 + 16 * 64 && (WR * WK + 1 + G::NE) <= 16, "routing scratch in red");
    const bool fpp = FP && P <= 256;
    uint8_t* s_e = fpp ? (uint8_t*)red : smem + (ST - 1) * G::STAGE;
    uint8_t* s_rk = s_e + ((P + 15) & ~15);
    short* tab = (short*)(s_rk + ((P + 15) & ~15));
    const int nchk = (P + 31) >> 5;
    if (FP && warp == (G::NW + 1)) {
      // early issue of the first unit (stage 0) from the raw ids, before the block-wide routing
      if (fpp) {
        const int4* ids4_ = (const int4*)ids;
        int4 v0 = make_int4(-1, -1, -1, -1), v1 = v0;
        if (lane * 4 < P) v0 = __ldg(ids4_ + lane);
        if (128 + lane * 4 < P) v1 = __ldg(ids4_ + 32 + lane);
        if (lane == 0) {
          for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], G::NW); }
          mbar_init(&efull[0], G::NW); mbar_init(&efull[1], G::NW); mbar_init(&efull[2], G::NE); mbar_init(&efull[3], G::NE);
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        int exv[8];
        {
          const int raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
          UNROLL for (int j = 0; j < 8; ++j) { const int a_ = raw[j] - lo; exv[j] = (raw[j] >= 0 && a_ >= 0 && a_ < E) ? a_ : 255; }
        }
        u32 msk = 0;
        UNROLL for (int j = 0; j < 8; ++j) if (exv[j] != 255) msk |= 1u << exv[j];
        msk = __reduce_or_sync(~0u, msk);
        const int fu = __shfl_sync(~0u, fu0, 0);
        // walk the active local experts in order until the one holding W13 unit fu
        int ub = 0, ob = 0, ef = -1, cf = 0, ncf = 1;
        while (msk) {
          const int ee = __ffs(msk) - 1; msk &= msk - 1;
          int c = 0;
          UNROLL for (int j = 0; j < 8; ++j) c += __popc(__ballot_sync(~0u, exv[j] == ee));
          const int nc = (c + G::TT - 1) / G::TT;
          if (fu < ub + nc * NT1) { ef = ee; cf = c; ncf = nc; break; }
          ub += nc * NT1; ob += c;
        }
        if (ef >= 0) {
          const int rr = fu - ub; int nt; { float rc_; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc_) : "f"(__int2float_rn(ncf))); nt = __float2int_rz((__int2float_rn(rr) + 0.5f) * rc_); } const int ch = rr - nt * ncf;
          const int ntok = min(G::TT, cf - ch * G::TT);
          if (lane == 0) {
            s_unit[0] = fu;
            int* q_ = s_ui; q_[0] = 1; q_[1] = ef; q_[2] = nt; q_[3] = ch; q_[4] = ntok; q_[5] = ob + ch * G::TT; q_[6] = 0; q_[7] = 0; q_[8] = 0;
            const size_t mo = (size_t)__ldg(ph + ef) * NST * (N1 / 16) + (size_t)nt * G::NMT;
            const u64 pw = policy_evict_first();
            mbar_expect_tx(&full[0], G::W_BYTES + G::S_BYTES + ntok * KS * 2);
            bulk_g2s(smem, w13q + mo * (KS * 8), G::W_BYTES, &full[0], pw);
            bulk_g2s(smem + G::W_BYTES, w13s + mo * G::SMT, G::S_BYTES, &full[0], pw);
          }
          __syncwarp();
          // activation rows: rank of each matching pair in pair order (p = lane*4 + j, then 128 + lane*4 + j - 4)
          const u64 px = policy_evict_last();
          const u32 lt = (1u << lane) - 1u;
          int below0 = 0, tot0 = 0;
          u32 bb[8];
          UNROLL for (int j = 0; j < 8; ++j) bb[j] = __ballot_sync(~0u, exv[j] == ef);
          UNROLL for (int j = 0; j < 4; ++j) { below0 += __popc(bb[j] & lt); tot0 += __popc(bb[j]); }
          int below1 = tot0;
          UNROLL for (int j = 4; j < 8; ++j) below1 += __popc(bb[j] & lt);
          int r0 = below0, r1 = below1;
          UNROLL for (int j = 0; j < 8; ++j) {
            if (exv[j] == ef) {
              const int rk_ = (j < 4) ? r0++ : r1++;
              const int idx = rk_ - ch * G::TT;
              const int p = (j < 4) ? lane * 4 + j : 128 + lane * 4 + (j - 4);
              if (idx >= 0 && idx < ntok) {
                s_fpx[idx] = p;
                bulk_g2s(smem + G::W_BYTES + G::S_BYTES + idx * G::XSTR, x + (size_t)(p >> 3) * H, KS * 2, &full[0], px);
              }
            }
          }
        }
        if (lane == 0) { s_pre[0] = (ef >= 0) ? 1 : 0; s_pre[1] = fu; }
      } else if (lane == 0) { s_pre[0] = 0; s_pre[1] = fu0; }
    }
    route_load(ids, s_e, tab, P, nchk, E, lo, tid, nthr);
    if (tid == 0 && !fpp) {
      for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], G::NW); }
      mbar_init(&efull[0], G::NW); mbar_init(&efull[1], G::NW); mbar_init(&efull[2], G::NE); mbar_init(&efull[3], G::NE);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid < E) { s_g1[tid] = g1v * gmul; s_g2[tid] = g2v * gmul; s_ready[tid] = 0; }
    if constexpr (!IS_MID) if (warp == (FP ? G::NW : G::NW + 1) && lane == 0) s_gsel = gsv_ & 1;
    __syncthreads();
    route_rank(s_e, s_rk, tab, P, nchk, E, lane, warp, nwarp);
    __syncthreads();
    // per-expert exclusive scan over chunks (lane = expert); FSCC: single warp
    short* s_wsum = tab + nchk * E;
    const bool fsc = FSCC || nchk <= 12;
    if (!fsc) {
      route_scan1(tab, s_wsum, nchk, E, lane, warp, nwarp);
    }
    if (!fsc) __syncthreads();
    if (!fsc) {
      route_scan2(tab, s_wsum, nchk, E, lane, warp, nwarp);
    }
    if (warp == 0) {
      int run = 0;
      if (fsc) { if (lane < E) for (int c = 0; c < nchk; ++c) { const int t = tab[c * E + lane]; tab[c * E + lane] = (short)run; run += t; } }
      else if (lane < E) for (int w = 0; w < nwarp; ++w) run += s_wsum[w * E + lane];
      const int cnt = (lane < E) ? run : 0;
      int xs = cnt;
      UNROLL for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(~0u, xs, o); if (lane >= o) xs += yv; }
      const int nch = (cnt + G::TT - 1) / G::TT;
      int u1 = nch * NT1, u2 = nch * NT2;
      int a1 = u1, a2 = u2;
      UNROLL for (int o = 1; o < 32; o <<= 1) {
        const int b1 = __shfl_up_sync(~0u, a1, o), b2 = __shfl_up_sync(~0u, a2, o);
        if (lane >= o) { a1 += b1; a2 += b2; }
      }
      if (lane < E) { s_cnt[lane] = cnt; s_off[lane] = xs - cnt; s_nch[lane] = nch; s_pu1[lane] = a1 - u1; s_pu2[lane] = a2 - u2; }
      if (lane == 31) { s_pu1[E] = a1; s_pu2[E] = a2; }
    }
    if constexpr (FP) if (warp == G::NW + 1 && lane == 0 && s_pre[0] == 1) {
      // deferred stage 1 of the pre-issued first unit (slot 1 is free; the routing scratch lives in red)
      const int* q_ = s_ui; const int ef = q_[1], nt = q_[2], ntok = q_[4];
      const size_t mo = (size_t)__ldg(ph + ef) * NST * (N1 / 16) + (size_t)nt * G::NMT + (N1 / 16);
      const u64 pw = policy_evict_first(), px = policy_evict_last();
      mbar_expect_tx(&full[1], G::W_BYTES + G::S_BYTES + ntok * KS * 2);
      bulk_g2s(smem + G::STAGE, w13q + mo * (KS * 8), G::W_BYTES, &full[1], pw);
      bulk_g2s(smem + G::STAGE + G::W_BYTES, w13s + mo * G::SMT, G::S_BYTES, &full[1], pw);
      for (int i = 0; i < ntok; ++i)
        bulk_g2s(smem + G::STAGE + G::W_BYTES + G::S_BYTES + i * G::XSTR, x + (size_t)(s_fpx[i] >> 3) * H + KS, KS * 2, &full[1], px);
      s_pre[0] = FPA ? NST : 2;
    }
    __syncthreads();
    if (warp < G::NW) {
      route_pos(s_e, s_rk, tab, s_off, s_tok, s_pos, P, E, tid, G::NW * 32);
      asm volatile("bar.arrive 2, %0;" :: "r"(nthr) : "memory");
    }
  }
  const int U1 = s_pu1[E], U2F = s_pu2[E];
  int* const ctr = ctr_ + s_gsel * SETSZ;
  if (blockIdx.x == 0) for (int i_ = tid; i_ < SETSZ; i_ += nthr) ctr_[(s_gsel ^ 1) * SETSZ + i_] = 0;
  const int QB = (int)((u32)xk >> 28), XQ = min(U2F, (xk >> 12) & 0xFFF), XK = min(U2F - XQ, xk & 0xFFF);
  const int U2 = U2F + XK + ((1 << QB) - 1) * XQ, UT = U1 + U2;

  if (VO && warp > G::NW) asm volatile("bar.arrive 2, %0;" :: "r"(nthr) : "memory");
  if (warp == G::NW) {
    // producer
    // Units are claimed in increasing order: a block's W13 units (u < U1) precede its W2 units. The first unit's
    // first npre stages were issued early, so its stage loop starts at npre.
    const u64 pol_w = policy_evict_first();
    const u64 pol_x = policy_evict_last();
    int u = FP ? s_pre[1] : __shfl_sync(~0u, first_u, 0);
    const int npre = FP ? s_pre[0] : 0;
    int it = npre, s0 = npre;
    bool pos_ready = false;
    if (FPA && npre == NST) {
      // MID16: the whole first unit was issued early (see FPA)
      wait_positions(pos_ready, nthr);
      u = claim(ctr_ + 2 * SETSZ + 4, lane);
      while (*(volatile int*)&s_fpdone == 0) __nanosleep(64);   // its last empty[] waits are done: no parity aliasing
      s0 = 0;
    }
    for (; u < U1; s0 = 0) {
      // W13 unit
      Unit un;
      {
        int lo_ = 0, hi_ = E - 1;
        while (lo_ < hi_) { const int mid = (lo_ + hi_ + 1) >> 1; if (s_pu1[mid] <= u) lo_ = mid; else hi_ = mid - 1; }
        un.mode = 1; un.e = lo_; un.kp = 0; un.sj = 0; un.half = 0;
        const int rr = u - s_pu1[lo_], nch = s_nch[lo_];
        un.nt = rr / nch; un.ch = rr - un.nt * nch;
        un.ntok = min(G::TT, s_cnt[lo_] - un.ch * G::TT);
        un.pbase = s_off[lo_] + un.ch * G::TT;
      }
      const int e = un.e;
      constexpr int nmt_all = N1 / 16;
      const uint8_t* wbase = w13q + ((size_t)__ldg(ph + e) * NST * nmt_all + (size_t)un.nt * G::NMT) * (KS * 8);
      const uint8_t* sbase = w13s + ((size_t)__ldg(ph + e) * NST * nmt_all + (size_t)un.nt * G::NMT) * G::SMT;
      const bf16_t* xrow[(G::TT + 31) / 32];
      const u32 bytes = G::W_BYTES + G::S_BYTES + un.ntok * (KS * 2);
      for (int s = s0; s < NST; ++s, ++it) {
        const int slot = it % ST;
        mbar_wait(&empty[slot], ((it / ST) - 1) & 1);      // it < ST: parity 1 of a fresh mbarrier passes at once
        uint8_t* st = smem + slot * G::STAGE;
        if (lane == 0) {
          if (s == 0) s_unit[slot] = u;
          if (s == 0) put_unit(s_ui + slot * 9, un);
          mbar_expect_tx(&full[slot], bytes);
          bulk_g2s(st, wbase + (size_t)s * nmt_all * (KS * 8), G::W_BYTES, &full[slot], pol_w);
          bulk_g2s(st + G::W_BYTES, sbase + (size_t)s * nmt_all * G::SMT, G::S_BYTES, &full[slot], pol_w);
        }
        wait_positions(pos_ready, nthr);
        if constexpr (NT == 1) {
        if (lane == 0) {   // DEC / MID (<= 8 rows)
          for (int ti = 0; ti < un.ntok; ++ti)
            bulk_g2s(st + G::W_BYTES + G::S_BYTES + ti * G::XSTR, x + (size_t)s_tok[un.pbase + ti] * H + (size_t)s * KS, KS * 2, &full[slot], pol_x);
        }
        } else {
        if (s == s0) {
          UNROLL for (int i = 0; i < (G::TT + 31) / 32; ++i) {
            const int ti = lane + 32 * i;
            const int row = (ti < un.ntok) ? s_tok[un.pbase + ti] : 0;
            xrow[i] = x + (size_t)row * H;
          }
        }
        __syncwarp();
        UNROLL for (int i = 0; i < (G::TT + 31) / 32; ++i) {
          const int ti = lane + 32 * i;
          if (ti < un.ntok)
            bulk_g2s(st + G::W_BYTES + G::S_BYTES + ti * G::XSTR, xrow[i] + (size_t)s * KS, KS * 2, &full[slot], pol_x);
        }
        }
        __syncwarp();
        if (s == NST - 1) {
          u = claim(ctr_ + 2 * SETSZ + 4, lane);
        }
      }
    }
    wait_positions(pos_ready, nthr);
    while (u < UT) {
      // W2 unit; the last XK W2 units appear twice (K halves kp = 1, then kp = 2)
      Unit un;
      {
        int v = u - U1;
        un.mode = 2; un.kp = 0; un.sj = 0; un.half = 0;
        const int sA = U2F - XQ - XK;
        if (v >= sA) {
          int h = v - sA;
          if (h < 2 * XK) { const int pc = h >= XK; h -= pc * XK; v = sA + h; un.kp = 1 + pc; un.sj = h; un.half = 1; }
          else { h -= 2 * XK; int pc = 1; while (h >= XQ) { h -= XQ; ++pc; } v = sA + XK + h; un.kp = pc; un.sj = XK + h; un.half = QB; }
        }
        int lo_ = 0, hi_ = E - 1;
        while (lo_ < hi_) { const int mid = (lo_ + hi_ + 1) >> 1; if (s_pu2[mid] <= v) lo_ = mid; else hi_ = mid - 1; }
        un.e = lo_;
        const int rr = v - s_pu2[lo_], nch = s_nch[lo_];
        un.nt = rr / nch; un.ch = rr - un.nt * nch;
        un.ntok = min(G::TT, s_cnt[lo_] - un.ch * G::TT);
        un.pbase = s_off[lo_] + un.ch * G::TT;
      }
      const int e = un.e;
      constexpr int nmt_all = H / 16;
      const uint8_t* wbase = w2q + ((size_t)__ldg(ph + e) * NST * nmt_all + (size_t)un.nt * G::NMT) * (KS * 8);
      const uint8_t* sbase = w2s + ((size_t)__ldg(ph + e) * NST * nmt_all + (size_t)un.nt * G::NMT) * G::SMT;
      const int nst_u = un.kp ? (NST >> un.half) : NST;
      const int k0 = un.kp ? (un.kp - 1) * (NST >> un.half) : 0;
      const u32 bytes = G::W_BYTES + G::S_BYTES + un.ntok * G::XSTR;
      for (int s = 0; s < nst_u; ++s, ++it) {
        const int slot = it % ST;
        mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
        uint8_t* st = smem + slot * G::STAGE;
        if (lane == 0) {
          if (s == 0) s_unit[slot] = u;
          if (s == 0) put_unit(s_ui + slot * 9, un);
          mbar_expect_tx(&full[slot], bytes);
          const int kc = k0 + s;
          bulk_g2s(st, wbase + (size_t)kc * nmt_all * (KS * 8), G::W_BYTES, &full[slot], pol_w);
          bulk_g2s(st + G::W_BYTES, sbase + (size_t)kc * nmt_all * G::SMT, G::S_BYTES, &full[slot], pol_w);
          if (!((s_ready[e] >> kc) & 1)) {
            const int need = s_nch[e] * (NT1 / NST) * WR;      // W13 units per (token chunk, k chunk) x row groups
            while (ld_acquire(&ctr[96 + e * NST + kc]) < need) __nanosleep(32);
            fence_proxy_async();
            s_ready[e] |= 1 << kc;
          }
          bulk_g2s(st + G::W_BYTES + G::S_BYTES, inter + ((size_t)kc * P + un.pbase) * (G::XSTR / 2), un.ntok * G::XSTR, &full[slot], pol_x);
        }
        if (WPA && s == 0 && nst_u > 1) {
          // after stage 0's copies, one round trip for the remaining W13 completion counters (lane = k chunk)
          __syncwarp();
          const int rdy0 = s_ready[e];
          bool okk = false;
          if (lane > k0 && lane < k0 + nst_u && !((rdy0 >> lane) & 1)) okk = ld_acquire(&ctr[96 + e * NST + lane]) >= s_nch[e] * (NT1 / NST) * WR;
          const u32 bm = __ballot_sync(~0u, okk);
          if (lane == 0 && bm) { fence_proxy_async(); s_ready[e] |= (int)bm; }
        }
        __syncwarp();
        if (s == nst_u - 1) {
          u = claim(ctr_ + 2 * SETSZ + 4, lane);
        }
      }
    }
    if (lane == 0 && u == UT + (int)gridDim.x - 1) { ctr_[2 * SETSZ + 4] = 0; atomicAdd(ctr_ + 2 * SETSZ, 1); }
    // sentinel stage: no more work
    {
      const int slot = it % ST;
      mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
      if (lane == 0) { s_unit[slot] = -1; mbar_arrive(&full[slot]); }
      __syncwarp();
    }
  } else for (int wph = VO && warp > G::NW;; --wph) {
    // wph 1 (VERA epilogue warps): three store-free passes through the consumer loop (no barrier waits or dense math;
    // K-split final piece, non-final piece, normal unit) warm its code before the consumers' first unit boundary
    int warm = wph ? 3 : 0;
    if (warp < G::NW || warm) {
    // consumers
    const int wr = warp / WK, wk = warp % WK;
    int it = 0, k = 0;
    for (;; ++k) {
      const int slot0 = it % ST;
      if (!warm) mbar_wait(&full[slot0], (it / ST) & 1);
      const int u = warm ? 0 : s_unit[slot0];
      const int b = k % G::SB;
      if (u < 0) {
        mbar_wait(&efull[2 + b], ((k / G::SB) - 1) & 1);
        if (warp == 0 && lane == 0) s_unit[ST + b] = -1;
        __syncwarp();
        if (lane == 0) mbar_arrive(&efull[b]);
        break;
      }
      Unit un = get_unit(s_ui + slot0 * 9);
      if (warm) { un.kp = warm - 1; un.half = 1; un.sj = 0; un.e = 0; }
      float acc[G::ACC];
      UNROLL for (int i = 0; i < G::ACC; ++i) acc[i] = 0.f;
      float (&a3)[MT][NT][4] = *reinterpret_cast<float (*)[MT][NT][4]>(acc);
      const int ntu = (un.ntok + 7) >> 3;
      const int nstg = un.kp ? (NST >> un.half) : NST;
      if (warm) {} else if (NT >= 4 && ntu == 3) dense_unit<G, (NT >= 4 ? 3 : 1)>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
      else if (NT >= 3 && ntu > 2) dense_unit<G, NT>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
      else if (NT >= 2 && ntu > 1) dense_unit<G, (NT >= 2 ? 2 : 1)>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
      else dense_unit<G, 1>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
      // hand the raw accumulators to the epilogue warps (BF: FP32 K-split partials, see KS_FINAL)
      const bool kfp = G::BF && un.kp;
      if (kfp && !KS_FINAL(un)) {
        float* mine = kscr + KS_SLOT(un, warp) * (G::ACC * 32) + lane;
        if (SNK) {
          UNROLL for (int i = 0; i < G::ACC; ++i) st_rlx_f32(mine + i * 32, acc[i]);
        } else {
          UNROLL for (int i = 0; i < G::ACC; ++i) if (!warm) __stcg(mine + i * 32, acc[i]);
          __syncwarp();
          if (lane == 0 && !warm) red_release(&kflag[un.sj * WR + warp], 1);
        }
      }
      if (!warm) mbar_wait(&efull[2 + b], ((k / G::SB) - 1) & 1);
      if (kfp) {
        if (KS_FINAL(un)) {
          float* pv = kscr + KPRIV + ((size_t)blockIdx.x * WR + warp) * (G::ACC * 32) + lane;
          UNROLL for (int i = 0; i < G::ACC; ++i) if (!warm) pv[i * 32] = acc[i];
        }
      } else if (G::BF) {
        const float gsc = (un.mode == 1) ? s_g1[un.e] : s_g2[un.e];
        uint4* dstq = (uint4*)red + (warp * (G::ACC / 8)) * 32 + lane;
        UNROLL for (int i = 0; i < G::ACC / 8; ++i) {
          u32 pv[4];
          UNROLL for (int j = 0; j < 4; ++j) { const __nv_bfloat162 h2 = __floats2bfloat162_rn(stock_scale(acc[8 * i + 2 * j], gsc), stock_scale(acc[8 * i + 2 * j + 1], gsc)); pv[j] = *(const u32*)&h2; }
          if (!warm) dstq[i * 32] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
        }
      } else {
        float4* dst4 = (float4*)(red + ((b * G::NW + warp) * G::ACC) * 32) + lane;
        UNROLL for (int i = 0; i < G::ACC / 4; ++i) dst4[i * 32] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
      }
      if (warp == 0 && lane == 0) { s_unit[ST + b] = u; put_unit(s_ui + (ST + b) * 9, un); }
      __syncwarp();
      if (warm) { if (--warm) continue; break; }
      if (lane == 0) mbar_arrive(&efull[b]);
    }
  } else {
    // epilogue warps
    const int ew = warp - G::NW - 1;
    if (!VO) asm volatile("bar.arrive 2, %0;" :: "r"(nthr) : "memory");
    const int g = lane >> 2, t4 = lane & 3;
    if constexpr (FPA) if (ew == 0 && s_pre[0] == NST) {
      // rest of the pre-issued first unit (stages 2..NST-1)
      if (lane == 0) {
        const int* q_ = s_ui; const int ef = q_[1], nt = q_[2], ntok = q_[4];
        const size_t mo0 = (size_t)__ldg(ph + ef) * NST * (N1 / 16) + (size_t)nt * G::NMT;
        const u64 pw = policy_evict_first(), px = policy_evict_last();
        for (int s2 = 2; s2 < NST; ++s2) {
          const int slot = s2 % ST;
          mbar_wait(&empty[slot], ((s2 / ST) - 1) & 1);
          const size_t mo = mo0 + (size_t)s2 * (N1 / 16);
          uint8_t* st = smem + slot * G::STAGE;
          mbar_expect_tx(&full[slot], G::W_BYTES + G::S_BYTES + ntok * KS * 2);
          bulk_g2s(st, w13q + mo * (KS * 8), G::W_BYTES, &full[slot], pw);
          bulk_g2s(st + G::W_BYTES, w13s + mo * G::SMT, G::S_BYTES, &full[slot], pw);
          for (int i = 0; i < ntok; ++i)
            bulk_g2s(st + G::W_BYTES + G::S_BYTES + i * G::XSTR, x + (size_t)(s_fpx[i] >> 3) * H + (size_t)s2 * KS, KS * 2, &full[slot], px);
        }
        *(volatile int*)&s_fpdone = 1;
      }
      __syncwarp();
    }
    for (int k = 0;; ++k) {
      const int b = k % G::SB;
      mbar_wait(&efull[b], (k / G::SB) & 1);
      const int u = s_unit[ST + b];
      if (u < 0) break;
      const Unit un = get_unit(s_ui + (ST + b) * 9);
      int nfin = 0;
      float nwp[MT][2];                   // CBP: NE == WR, one row group per epilogue warp
      if (CBP && un.mode == 2) {
        norm_w<G>(nw, un.nt, ew, g, nwp);
      }
      for (int wr = ew; wr < WR; wr += G::NE) {
        float acc[G::ACC];
        if (G::BF && un.kp && !KS_FINAL(un)) continue;      // the consumer stored this piece's fp32 partial
        float nwr[MT][2];
        if (VO && un.mode == 2) norm_w<G>(nw, un.nt, wr, g, nwr);      // VERA: issued before the staging / K-piece reads
        if (G::BF && un.kp) {                               // final piece, fp32 from the CTA-private staging
          const float* pv = kscr + KPRIV + ((size_t)blockIdx.x * WR + wr) * (G::ACC * 32) + lane;
          UNROLL for (int i = 0; i < G::ACC; ++i) acc[i] = pv[i * 32];
        } else if (G::BF) {
          const uint4* srcq = (const uint4*)red + ((wr * WK) * (G::ACC / 8)) * 32 + lane;
          UNROLL for (int i = 0; i < G::ACC / 8; ++i) {
            const uint4 v = srcq[i * 32];
            const u32 pv[4] = {v.x, v.y, v.z, v.w};
            UNROLL for (int j = 0; j < 4; ++j) { acc[8 * i + 2 * j] = __uint_as_float(pv[j] << 16); acc[8 * i + 2 * j + 1] = __uint_as_float(pv[j] & 0xFFFF0000u); }
          }
        } else {
          const float4* src4 = (const float4*)(red + ((b * G::NW + wr * WK) * G::ACC) * 32) + lane;
          UNROLL for (int i = 0; i < G::ACC / 4; ++i) { const float4 v = src4[i * 32]; acc[4 * i] = v.x; acc[4 * i + 1] = v.y; acc[4 * i + 2] = v.z; acc[4 * i + 3] = v.w; }
          UNROLL for (int w = 1; w < WK; ++w) {
            UNROLL for (int i = 0; i < G::ACC / 4; ++i) { const float4 v = src4[(w * (G::ACC / 4) + i) * 32]; acc[4 * i] += v.x; acc[4 * i + 1] += v.y; acc[4 * i + 2] += v.z; acc[4 * i + 3] += v.w; }
          }
        }
        if (SNK && un.kp && un.kp == (1 << un.half))
        for (int p_ = 0; p_ < (1 << un.half) - 1; ++p_) {
          float* oth = kscr + (((size_t)un.sj * 3 + p_) * WR + wr) * (G::ACC * 32) + lane;
          float pv[G::ACC];
          for (;;) {
            bool ok = true;
            UNROLL for (int i = 0; i < G::ACC; ++i) { pv[i] = ld_rlx_f32(oth + i * 32); ok = ok && (__float_as_uint(pv[i]) != KSENT); }
            if (__all_sync(~0u, ok)) break;
            __nanosleep(20);
          }
          UNROLL for (int i = 0; i < G::ACC; ++i) { acc[i] += pv[i]; oth[i * 32] = __uint_as_float(KSENT); }
        }
        if (!SNK && un.kp && un.kp < (1 << un.half)) {
          float* mine = kscr + (((size_t)un.sj * 3 + un.kp - 1) * WR + wr) * (G::ACC * 32) + lane;
          UNROLL for (int i = 0; i < G::ACC; ++i) __stcg(mine + i * 32, acc[i]);
          __syncwarp();
          if (lane == 0) red_release(&kflag[un.sj * WR + wr], 1);
          continue;
        }
        if (!SNK && un.kp && un.kp == (1 << un.half)) {
          if (lane == 0) { while (ld_acquire(&kflag[un.sj * WR + wr]) < (1 << un.half) - 1) __nanosleep(20); }
          __syncwarp();
          for (int p_ = 0; p_ < (1 << un.half) - 1; ++p_) {
            const float* oth = kscr + (((size_t)un.sj * 3 + p_) * WR + wr) * (G::ACC * 32) + lane;
            UNROLL for (int i = 0; i < G::ACC; ++i) acc[i] += __ldcg(oth + i * 32);
          }
          if (lane == 0) kflag[un.sj * WR + wr] = 0;
        }
        ++nfin;
        if (CBP && un.mode == 2) {
          UNROLL for (int m = 0; m < MT; ++m) { nwr[m][0] = nwp[m][0]; nwr[m][1] = nwp[m][1]; }
        } else if (!VO && un.mode == 2) {
          norm_w<G>(nw, un.nt, wr, g, nwr);
        }
        unit_epilogue<G>(acc, un, s_g1, s_g2, G::BF && !un.kp, nwr, wr, lane, P, inter, y, ssq);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&efull[2 + b]);
      if (lane == 0) {
        if (un.mode == 1) fence_proxy_async();      // inter is read by TMA (async proxy); y / ssq by ld.cg
        // release: orders the warp's y / inter / ssq writes (after __syncwarp)
        if (nfin) red_release(&ctr[un.mode == 1 ? 96 + un.e * NST + (un.nt * (G::TR / 2)) / KS : 40 + un.e], nfin);
      }
    }
  }
    if (wph <= 0) break;
  }
  // per-token combine: each item waits only for its token's local experts
  const int c_str = gridDim.x * nwarp, c_n = M * (H / 256);
  auto claim_ = [&]() -> int { int v_ = 0; if (lane == 0) v_ = atomicAdd(&ctr[4], 1); return __shfl_sync(~0u, v_, 0); };
  for (int item = VO ? claim_() : warp * (int)gridDim.x + blockIdx.x; item < c_n; ) {
    const int t = item / (H / 256), c = item % (H / 256);
    const int idx = c * 256 + lane * 8;
    int pos[8]; float twv[8];
    UNROLL for (int s = 0; s < 8; ++s) { pos[s] = s_pos[t * 8 + s]; twv[s] = __ldg(topw + t * 8 + s); }
    const float4 w0 = __ldg((const float4*)(nw + idx)), w1 = __ldg((const float4*)(nw + idx + 4));
    const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    if (lane < 8) {
      const int p = s_pos[t * 8 + lane];
      if (p >= 0) {
        const int e = __ldg(ids + t * 8 + lane) - lo;
        const int need = s_nch[e] * NT2 * WR;
        while (ld_acquire(&ctr[40 + e]) < need) __nanosleep(32);
      }
    }
    __syncwarp();
    int nxt = 0;
    if (VO && lane == 0) nxt = atomicAdd(&ctr[4], 1);
    uint4 yv[8]; float sq[8];
    UNROLL for (int s = 0; s < 8; ++s) {
      if (pos[s] >= 0) { yv[s] = __ldcg((const uint4*)(y + (size_t)pos[s] * H + idx)); sq[s] = (float)__ldcg(&ssq[pos[s]]); }
    }
    float o[8];
    UNROLL for (int i = 0; i < 8; ++i) o[i] = 0.f;
    UNROLL for (int s = 0; s < 8; ++s) {
      if (pos[s] < 0) continue;
      const float rs = rsqrtf(sq[s] * (1.f / H) + eps);
      const bf16_t* yb = (const bf16_t*)&yv[s];
      UNROLL for (int i = 0; i < 8; ++i) o[i] = combine_step(o[i], __bfloat162float(yb[i]), wv[i], rs, twv[s]);
    }
    uint4 ov; bf16_t* ob = (bf16_t*)&ov;
    UNROLL for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(o[i]);
    *(uint4*)(out + (size_t)t * H + idx) = ov;
    item = VO ? __shfl_sync(~0u, nxt, 0) : item + c_str;
  }
}



// EP replica plan, one block, the same on every rank: each active expert that has copies (rep[i] = id | holder-rank
// mask << 8, in priority order) goes to the least loaded of its owner and holders (load: 32-token chunks of the step's
// experts; ties keep the owner). Out: idl[p] = this rank's slot lo + v of pair p or -1, ph[v] = weight row of slot v.
__global__ void __launch_bounds__(256) ep_plan(const int* __restrict__ ids, const int* __restrict__ rep, int nr, int P, int rk, int* __restrict__ idl, int* __restrict__ ph) {
  __shared__ int cnt[256], who[256], vs[256], ld[8], nc[8];
  const int t = threadIdx.x, lane = t & 31;
  cnt[t] = 0; who[t] = t >> 5;
  __syncthreads();
  for (int p = t; p < P; p += 256) { const unsigned e = ids[p]; if (e < 256) atomicAdd(&cnt[e], 1); }
  if (t < nr) who[rep[t] & 255] = -1;
  __syncthreads();
  {  // warp w = rank w's experts
    const int c = cnt[t], l = __reduce_add_sync(~0u, who[t] >= 0 ? (c + 31) >> 5 : 0), n = __reduce_add_sync(~0u, c > 0);
    if (lane == 0) ld[t >> 5] = l, nc[t >> 5] = n;
  }
  if (t < 32) ph[t] = t;
  __syncthreads();
  if (t < 32) {
    int l = lane < 8 ? ld[lane] : 1 << 24, n = lane < 8 ? nc[lane] : 32;
    const int x = lane < nr ? rep[lane] : 0;
    for (int i = 0; i < nr; ++i) {
      const int xi = __shfl_sync(~0u, x, i), e = xi & 255, o = e >> 5, c = cnt[e];
      int b = o;
      if (c) {  // least loaded of owner and holders with a free slot; ties keep the owner, then the lowest rank
        const bool ok = lane == o || ((xi >> (8 + lane) & 1) && n < 32 && lane < 8);
        b = __reduce_min_sync(~0u, ok ? (l << 4) | (lane == o ? 0 : lane + 1) : 0x7fffffff) & 15;
        b = b ? b - 1 : o;
        if (lane == b) l += (c + 31) >> 5, ++n;
        if (lane == o && b != o) --n;
      }
      if (lane == 0) who[e] = b;
    }
    __syncwarp();
    const int e = x & 255, held = lane < nr && (x >> (8 + rk) & 1);
    const unsigned lt = (1u << lane) - 1u, hm = __ballot_sync(~0u, held);
    const bool take = held && who[e] == rk && cnt[e];
    const unsigned tm = __ballot_sync(~0u, take);
    unsigned fr = __ballot_sync(~0u, !(cnt[rk * 32 + lane] && who[rk * 32 + lane] == rk));
    if (take) {
      for (int q = __popc(tm & lt); q; --q) fr &= fr - 1;
      const int v = __ffs(fr) - 1;
      vs[e] = v; ph[v] = 32 + __popc(hm & lt);
    }
  }
  __syncthreads();
  for (int p = t; p < P; p += 256) { const unsigned e = ids[p]; idl[p] = e < 256 && who[e] == rk ? ((int)e >> 5 == rk ? e : rk * 32 + vs[e]) : -1; }
}
}  // namespace muse_spark_w4a16

// Host side
namespace muse_spark_w4a16_host {

using tvm::ffi::TensorView;
using namespace muse_spark_w4a16;
using namespace sglang;

constexpr int kSmemMax = 232448;  // dynamic + static shared memory per block on SM90

template <typename T>
inline T* ptr(const TensorView& t) {
  return static_cast<T*>(t.data_ptr());
}

template <typename Kernel>
inline void prepare_kernel(Kernel kernel) {
  cudaFuncAttributes attr;
  host::RuntimeDeviceCheck(cudaFuncGetAttributes(&attr, kernel));
  host::RuntimeDeviceCheck(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemMax - (int)attr.sharedSizeBytes));
}

// static shared memory of an instance (added to the dynamic size by the dispatcher)
template <typename Kernel>
inline int64_t static_smem(Kernel kernel) {
  cudaFuncAttributes attr;
  host::RuntimeDeviceCheck(cudaFuncGetAttributes(&attr, kernel));
  return (int64_t)attr.sharedSizeBytes;
}

// blocks of an instance that are co-resident on one SM with `smem` dynamic shared memory
template <typename Kernel>
inline int64_t occupancy(Kernel kernel, int threads, int64_t smem) {
  prepare_kernel(kernel);
  int n = 0;
  host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, threads, (size_t)smem));
  return n;
}

constexpr int ep_threads(int WR, int WK) { return (WR * WK + 1 + (WK == 1 ? (WR >= 4 ? 4 : WR) : WR)) * 32; }

// mode 0: launch; mode 1: return the occupancy for `smem`; mode 2: return the static shared memory
template <int MT, int NT, int WR, int WK, int ST, int BPS>
int64_t fused_ep(TensorView w13q, TensorView w13s, TensorView w2q, TensorView w2s, TensorView gs13, TensorView gs2,
                 TensorView nw, TensorView x, TensorView ids, TensorView topw, TensorView inter, TensorView y,
                 TensorView ssq, TensorView ctr, TensorView out, TensorView gtp, TensorView ph, TensorView kscr, TensorView kflag,
                 int64_t lo, int64_t xk, int64_t grid, int64_t smem, double eps, int64_t mode) {
  const auto kernel = moe_fused_ep<MT, NT, WR, WK, ST, BPS>;
  constexpr int threads = ep_threads(WR, WK);
  if (mode == 1) return occupancy(kernel, threads, smem);
  if (mode == 2) return static_smem(kernel);
  static const bool ready = (prepare_kernel(kernel), true);
  (void)ready;
  const int M = (int)x.size(0);
  host::LaunchKernel(dim3((unsigned)grid), dim3(threads), x.device(), (size_t)smem)(
      kernel, ptr<const uint8_t>(w13q), ptr<const uint8_t>(w13s), ptr<const uint8_t>(w2q), ptr<const uint8_t>(w2s),
      ptr<const float>(gs13), ptr<const float>(gs2), ptr<const float>(nw), ptr<const bf16_t>(x),
      ptr<const int>(ids), ptr<const float>(topw), ptr<bf16_t>(inter), ptr<bf16_t>(y), ptr<double>(ssq),
      ptr<int>(ctr), ptr<bf16_t>(out), ptr<short>(gtp), ptr<const int>(ph), M, EMAX, (int)lo, 2u, 128.f, (float)eps, (int)xk,
      ptr<float>(kscr), ptr<int>(kflag));
  return 0;
}

template <int MT, int NT, int WR, int WK, int ST, int BPS>
int64_t verwg(TensorView w13q, TensorView w13s, TensorView w2q, TensorView w2s, TensorView gs13, TensorView gs2,
              TensorView nw, TensorView x, TensorView ids, TensorView topw, TensorView inter, TensorView y,
              TensorView ssq, TensorView ctr, TensorView out, TensorView gtp, TensorView ph, TensorView tmaps, TensorView xg,
              TensorView interh, TensorView kscr, TensorView kflag, int64_t lo, int64_t xk, int64_t grid,
              int64_t smem, double eps, int64_t mode) {
  const auto kernel = moe_verwg<MT, NT, WR, WK, ST, BPS>;
  constexpr int threads = (WR * WK + 2) * 32;
  if (mode == 1) return occupancy(kernel, threads, smem);
  if (mode == 2) return static_smem(kernel);
  static const bool ready = (prepare_kernel(kernel), true);
  (void)ready;
  const int M = (int)x.size(0);
  const uint8_t* tm = ptr<const uint8_t>(tmaps);
  host::LaunchKernel(dim3((unsigned)grid), dim3(threads), x.device(), (size_t)smem)(
      kernel, ptr<const uint8_t>(w13q), ptr<const uint8_t>(w13s), ptr<const uint8_t>(w2q), ptr<const uint8_t>(w2s),
      ptr<const float>(gs13), ptr<const float>(gs2), ptr<const float>(nw), ptr<const bf16_t>(x),
      ptr<const int>(ids), ptr<const float>(topw), ptr<bf16_t>(inter), ptr<bf16_t>(y), ptr<double>(ssq),
      ptr<int>(ctr), ptr<bf16_t>(out), ptr<short>(gtp), ptr<const int>(ph), M, EMAX, (int)lo, 2u, 128.f, (float)eps, tm, tm + 128,
      tm + 256, tm + 384, ptr<uint8_t>(xg), ptr<uint8_t>(interh), (int)xk, ptr<float>(kscr), ptr<int>(kflag));
  return 0;
}

// 3-D CUtensorMap (uint32, no swizzle / interleave, 128 B L2 promotion) of a device buffer, written into `out`
// (CPU uint8 [128]). The driver entry point is found through the runtime: no libcuda link.
inline void encode_tensor_map(int64_t addr, int64_t d0, int64_t d1, int64_t d2, int64_t s1, int64_t s2, int64_t b0,
                              int64_t b1, int64_t b2, TensorView out) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
  if (encode == nullptr) {
    cudaDriverEntryPointQueryResult q;
    host::RuntimeDeviceCheck(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&encode, cudaEnableDefault, &q));
    host::RuntimeCheck(encode != nullptr, "cuTensorMapEncodeTiled not found");
  }
  // 3-D: dims d0 (innermost) .. d2, byte strides of dims 1 and 2, box b0 .. b2
  cuuint64_t gd[3] = {(cuuint64_t)d0, (cuuint64_t)d1, (cuuint64_t)d2}, gs[2] = {(cuuint64_t)s1, (cuuint64_t)s2};
  cuuint32_t bd[3] = {(cuuint32_t)b0, (cuuint32_t)b1, (cuuint32_t)b2}, es[3] = {1, 1, 1};
  const int rank = 3;
  CUtensorMap tm;
  const CUresult rc = encode(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT32, rank, (void*)addr, gd, gs, bd, es,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(rc == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)rc);
  std::memcpy(out.data_ptr(), &tm, sizeof(tm));
}


inline void ep_plan(TensorView ids, TensorView rep, TensorView idl, TensorView ph, int64_t rk) {
  host::LaunchKernel(dim3(1), dim3(256), ids.device())(muse_spark_w4a16::ep_plan, ptr<const int>(ids), ptr<const int>(rep),
      (int)rep.size(0), (int)(ids.size(0) * 8), (int)rk, ptr<int>(idl), ptr<int>(ph));
}
}  // namespace muse_spark_w4a16_host
