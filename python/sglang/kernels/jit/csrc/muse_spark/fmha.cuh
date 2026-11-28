// SM90 FP8 attention for Muse Spark prefill (fmha7) and verify (vfa7) in FA3's arithmetic.
// fmha7 adds its %globaltimer span to busy_ns; hopper/sp_tp_ce.py shares the sums as speeds().
#pragma once
#include "hopper_ptx.cuh"
#include <map>
#include <mutex>
#include <tuple>

namespace sglang {

namespace pgfa {
using namespace hop;
__device__ u64* busy_ns;
template <unsigned B, bool SW = false>
DINL u64 desc(unsigned lo) {
  return (u64)lo | ((u64)B << 32) | (SW ? (1ull << 16) | (1ull << 62) : 0);
}

DINL unsigned cvt_e4m3x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

constexpr int SB = 16384;
DINL void st_u32(unsigned a, unsigned v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
#define NEG (-1e30f)
#define M_INIT (-30000.0f)

// FA3's E4M3 P = 2^(score - running_max + 8), with FP32 sums before rounding.
// P <= 256 fits E4M3 (max 448) with more of its range; the row sum carries the same 2^8: it cancels in O / l.
constexpr float kExpOffset = 8.0f;

template <int ConsumerWGs, bool KSwz = false>
struct FmhaCfg {
  static constexpr bool kKSwz = KSwz;
  static constexpr int kConsumerWGs = ConsumerWGs;
  static constexpr int kThreads = 128 * (ConsumerWGs + 1);
};
using Fmha3 = FmhaCfg<3>;

template <bool LT>
DINL void mask7(float (&s)[64], int j0, int t, int b) {
  const float d = (float)(b - j0 - 2 * t);
#pragma unroll
  for (int n = 0; n < 64; n++) {
    const float k = (float)(8 * (n >> 2) + (n & 1)), bd = n & 2 ? d + 1.f : d;
    s[n] = (LT ? k < bd : k > bd) ? NEG : s[n];
  }
}

DINL void mask7t(float (&s)[64], int j0, int t, int ctx, unsigned tb) {
#pragma unroll
  for (int n = 0; n < 64; n++) {
    const int k = j0 + 2 * t + 8 * (n >> 2) + (n & 1) - ctx;
    if (k >= 0 && !(k < 8 && ((n & 2 ? tb >> 8 : tb) >> k & 1u))) s[n] = NEG;
  }
}

DINL void softmax_cvt(const float (&s)[64], unsigned (&pk)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const int n = 16 * (i >> 2) + 8 * ((i >> 1) & 1) + 2 * (i & 1);
    pk[i] = cvt_e4m3x2(s[n], s[n + 1]) | (cvt_e4m3x2(s[n + 4], s[n + 5]) << 16);
  }
}

DINL void issue_pv(float (&acc)[32], unsigned (&pk)[16], unsigned dlo) {
  fence_acc(acc, 32);
  fence_bank(pk);
  cute::warpgroup_arrive();
#pragma unroll
  for (int js = 0; js < 4; js++)
    wgmma_rs<cute::float_e4m3_t, 64, 32>(acc, pk + 4 * js, desc<64>(dlo + js * 16), 1);
  cute::warpgroup_commit_batch();
}

template <class C>
DINL void issue_qk(float (&s)[64], unsigned (&qf)[8], unsigned dlo) {
  cute::warpgroup_arrive();
  wgmma_rs<cute::float_e4m3_t, 128, 32>(s, qf, C::kKSwz ? desc<64, true>(dlo) : desc<8>(dlo), 0);
  wgmma_rs<cute::float_e4m3_t, 128, 32>(s, qf + 4, C::kKSwz ? desc<64, true>(dlo + 2) : desc<8>(dlo + 256), 1);
  cute::warpgroup_commit_batch();
}

template <int NST, int SPLIT, int WIN, class C>
DINL void finish7(
    const unsigned char* q,
    bf16* out,
    float* po,
    float2* pml,
    int tok0,
    int head0,
    int L,
    size_t split_rows,
    unsigned mb,
    unsigned dqk,
    unsigned dpv,
    int kb0,
    int NT,
    int dgt,
    int lim,
    int win,
    float qk2f,
    float vs,
    unsigned tb = 0u) {
  const int t = threadIdx.x & 3, h = (threadIdx.x & 31) >> 2;
  unsigned qf[8];
#pragma unroll
  for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
      const int tok = tok0 + rr;
      const unsigned char* qp = q + ((size_t)tok * 16 + head0 + h) * 64 + sl2 * 32 + 4 * t;
      qf[4 * sl2 + rr] = (C::kKSwz || tok < L) ? load_vec<unsigned>(qp) : 0u;
      qf[4 * sl2 + rr + 2] = (C::kKSwz || tok < L) ? load_vec<unsigned>(qp + 16) : 0u;
    }
  float acc[32], m[2], l[2];
  m[0] = m[1] = M_INIT;
  l[0] = l[1] = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++)
    acc[i] = 0.f;
  unsigned pk[16];
  unsigned rdy = 0;
  const auto scores = [&](float (&s)[64], float (&al)[2], int kt) {
    const int j0 = (kb0 + kt) << 7;
    if (tb && j0 + 127 > dgt) mask7t(s, j0, t, dgt, tb);
    if (WIN && j0 < dgt + 7 - (win - 1)) mask7<true>(s, j0, t, lim - (win - 1));
    if (!tb && j0 + 127 > dgt) mask7<false>(s, j0, t, lim);
    float mx[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      float v[16];
#pragma unroll
      for (int j = 0; j < 16; j++)
        v[j] = fmaxf(s[4 * j + 2 * r], s[4 * j + 2 * r + 1]);
#pragma unroll
      for (int st = 8; st > 0; st >>= 1)
#pragma unroll
        for (int j = 0; j < 8; j++)
          if (j < st) v[j] = fmaxf(v[j], v[j + st]);
      mx[r] = v[0] * qk2f;
    }
    const int resc = !__all_sync(0xFFFFFFFFu, (mx[0] <= m[0]) & (mx[1] <= m[1]));
    if (resc) {
#pragma unroll
      for (int r = 0; r < 2; r++) {
        float x = mx[r];
        x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, 1));
        x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, 2));
        al[r] = x > m[r] ? exp2f(m[r] - x) : 1.f;
        l[r] *= al[r];
        m[r] = fmaxf(m[r], x);
      }
    }
    const float c[2] = {kExpOffset - m[0], kExpOffset - m[1]};
    float sum[4] = {};
#pragma unroll
    for (int n = 0; n < 64; n++) {
      s[n] = exp2f(s[n] * qk2f + c[(n >> 1) & 1]);
      sum[n & 3] += s[n];
    }
    l[0] += sum[0] + sum[1];
    l[1] += sum[2] + sum[3];
    return resc;
  };
  const auto block = [&](int kt) {
    constexpr unsigned KST = C::kKSwz ? 1024u : SB / 16, VST = C::kKSwz ? 512u : SB / 16;
    float s[64], al[2];
    const unsigned sl = (unsigned)kt & (NST - 1);
    const unsigned slp = (unsigned)(kt - 1) & (NST - 1);
    if (!rdy) mbar_wait(mb + sl * 8, ((unsigned)kt / NST) & 1);

    issue_qk<C>(s, qf, dqk + sl * KST);
    issue_pv(acc, pk, dpv + slp * VST);

    rdy = cuda::ptx::mbarrier_test_wait_parity(
        smem_ptr<uint64_t>(mb + ((unsigned)(kt + 1) & (NST - 1)) * 8), ((unsigned)(kt + 1) / NST) & 1);
    cute::warpgroup_wait<1>();
    fence_acc(s, 64);
    const int resc = scores(s, al, kt);
    cute::warpgroup_wait<0>();
    fence_acc(acc, 32);
    fence_bank(pk);
    mbar_arrive(mb + NST * 8 + slp * 8);
    if (resc) {
#pragma unroll
      for (int i = 0; i < 32; i++)
        acc[i] *= al[(i >> 1) & 1];
    }
    softmax_cvt(s, pk);
    fence_bank(pk);
  };
  if (NT > 0) {
    {
      float s[64], al[2];
      mbar_wait(mb, 0);
      issue_qk<C>(s, qf, dqk);
      cute::warpgroup_wait<0>();
      fence_acc(s, 64);
      scores(s, al, 0);
      softmax_cvt(s, pk);
    }
    for (int kt = 1; kt < NT; kt++)
      block(kt);
    issue_pv(acc, pk, dpv + ((unsigned)(NT - 1) & (NST - 1)) * (C::kKSwz ? 512u : SB / 16));
    cute::warpgroup_wait<0>();
    fence_acc(acc, 32);
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
    l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
  }
  const float inv0 = vs / fmaxf(l[0], 1e-37f), inv1 = vs / fmaxf(l[1], 1e-37f);
#pragma unroll
  for (int rr = 0; rr < 2; rr++) {
    const int tok = tok0 + rr;
    if (!C::kKSwz && tok >= L) continue;
    const float inv = rr ? inv1 : inv0;
    const size_t row = (split_rows + tok) * 16 + head0 + h;
    if constexpr (SPLIT) {
      float* op = po + row * 64 + 2 * t;
#pragma unroll
      for (int j = 0; j < 8; j++)
        store_vec(op + 8 * j, make_float2(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv));
      if (t == 0) pml[row] = make_float2(m[rr], l[rr]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; j++)
        store_vec(
            out + row * 64 + 8 * j + 2 * t,
            __floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv));
    }
  }
}

template <int NST, int SPLIT, int WIN, class C>
__global__ void __launch_bounds__(C::kThreads, 1) fmha7(
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ kvt,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ po,
    float2* __restrict__ pml,
    const int* __restrict__ lens,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float smqk_log2e,
    int L,
    int capblks,
    int win) {
  device::PDLWaitPrimary<true>();
  constexpr int NC = C::kConsumerWGs;
  constexpr int QB = 8 * NC;
  const int tid = threadIdx.x;
  const int kvh = blockIdx.y;
  const int qs = (gridDim.x - 1 - blockIdx.x) * QB;
  const int len = lens[0];
  const int ctx = len - L;
  const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
  const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
  int kb0 = KLO, kb1 = NTF;
  if (SPLIT) {
    kb0 = KLO + (int)(((long long)(NTF - KLO) * blockIdx.z) / gridDim.z);
    kb1 = KLO + (int)(((long long)(NTF - KLO) * (blockIdx.z + 1)) / gridDim.z);
  }
  const int NT = kb1 - kb0;
  const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)kvh * capblks + kb0) * SB;

  extern __shared__ __align__(1024) char smem[];
  const unsigned sbase = smem_u32(smem);
  const unsigned mb = sbase + NST * SB;
  auto* t0 = reinterpret_cast<u64*>(smem + NST * SB + 256);
  if (tid == 128) *t0 = cuda::ptx::get_sreg_globaltimer();
  mbar_init_ring<NST>(mb, 128 * NC);
  fence_proxy_async();
  __syncthreads();
  const int wg = tid >> 7;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (tid == 0) {
      for (int kt = 0; kt < NT; kt++) {
        const int ps = kt % NST, pr = kt / NST;
        if (pr > 0) mbar_wait<0x989680>(mb + NST * 8 + ps * 8, (pr - 1) & 1);
        mbar_expect_tx(mb + ps * 8, SB);
        bulk_g2s(smem_u32(smem + ps * SB), src + (size_t)kt * SB, SB, mb + ps * 8);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = __shfl_sync(0xFFFFFFFFu, wg - 1, 0);
  const int wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);
  const int tok0 = qs + 8 * cw + 2 * wiw;
  const unsigned dqk = ((sbase >> 4) & 0x3FFF) | (128u << 16);
  const unsigned dpv = (((sbase + 8192) >> 4) & 0x3FFF) | (8u << 16);
  const int lim = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw + 2 * wiw, 0);
  const int dgt = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw, 0);
  finish7<NST, SPLIT, WIN, C>(
      q,
      out,
      po,
      pml,
      tok0,
      kvh * 8,
      L,
      SPLIT ? (size_t)blockIdx.z * L : 0,
      mb,
      dqk,
      dpv,
      kb0,
      NT,
      dgt,
      lim,
      win,
      k_scale[0] * smqk_log2e,
      v_scale[0]);
  if (tid == 128 && busy_ns) atomicAdd(busy_ns, cuda::ptx::get_sreg_globaltimer() - *t0);
}

__global__ void __launch_bounds__(256) combine(
    const float* __restrict__ po, const float2* __restrict__ pml, __nv_bfloat16* __restrict__ out, int rows, int S) {
  device::PDLWaitPrimary<true>();
  const int gid = blockIdx.x * 256 + threadIdx.x;
  const int row = gid >> 3, c = gid & 7;
  if (row >= rows) return;
  float M = M_INIT;
  for (int s = 0; s < S; s++)
    M = fmaxf(M, pml[(size_t)s * rows + row].x);
  float a[8] = {};
  float wsum = 0.f;
  for (int s = 0; s < S; s++) {
    const float2 ml = pml[(size_t)s * rows + row];
    const float w = ml.y * exp2f(ml.x - M);
    wsum += w;
    const float4* v = reinterpret_cast<const float4*>(po + ((size_t)s * rows + row) * 64 + c * 8);
    const float4 v0 = v[0], v1 = v[1];
    const float f[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int i = 0; i < 8; i++)
      a[i] += w * f[i];
  }
  const float inv = 1.0f / fmaxf(wsum, 1e-37f);
  unsigned o[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    o[i] = b2u32(__floats2bfloat162_rn(a[2 * i] * inv, a[2 * i + 1] * inv));
  store_vec(out + (size_t)row * 64 + c * 8, make_uint4(o[0], o[1], o[2], o[3]));
}

using FmhaV = FmhaCfg<2, true>;
constexpr int VNST = 4;
constexpr int VRAW = 16384;
constexpr int VTS = 8192;
constexpr int VSMEM = 2 * VNST * VRAW + 2 * VNST * VTS + 3 * VNST * 8;

DINL void cp_async16(unsigned dst, const void* src, unsigned n) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
DINL bool bar_and(int id, bool c) {
  unsigned r;
  asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 q, %2, 0;\nbar.red.and.pred p, %1, 128, q;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r)
               : "r"(id), "r"((unsigned)c)
               : "memory");
  return r;
}

__global__ void __launch_bounds__(FmhaV::kThreads, 1) vfa7(
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ kc,
    const unsigned char* __restrict__ vc,
    const int* __restrict__ pt,
    int pt_stride,
    const int* __restrict__ lens,
    float* __restrict__ po,
    float2* __restrict__ pml,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float smqk_log2e,
    const __grid_constant__ CUtensorMap tmk,
    const __grid_constant__ CUtensorMap tmv,
    const int* __restrict__ tree) {
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();
  using C = FmhaV;
  constexpr int NST = VNST;
  const int tid = threadIdx.x, lane = tid & 31;
  const int b = blockIdx.y;
  const int len = lens[b];
  const int ctx = len - 8;
  const int NTF = (len + 127) >> 7;
  const int kb0 = (int)(((long long)NTF * blockIdx.x) / gridDim.x);
  const int NT = (int)(((long long)NTF * (blockIdx.x + 1)) / gridDim.x) - kb0;

  extern __shared__ __align__(1024) char smem[];

  const unsigned sbase = smem_u32(smem);
  const unsigned raw0 = sbase + NST * VRAW;
  const unsigned vt0 = raw0 + NST * VRAW;
  const unsigned mb = vt0 + 2 * NST * VTS;
  const unsigned vb = mb + 2 * NST * 8;
  mbar_init_ring<NST>(mb, 256, 128);
  if (tid < NST) mbar_init(vb + tid * 8, 1);
  fence_proxy_async();
  __syncthreads();
  const int wg = tid >> 7;
  if (wg == 0) {
    const int w = tid >> 5;
    const int* ptb = pt + (size_t)b * pt_stride;

    auto ptload = [&](int j, int& sl, int& f) {
      const int p0 = (kb0 + j) << 7, p = p0 + 32 * w + lane;
      sl = (j < NT && p < len) ? ptb[p] : -1;
      f = j < NT ? ptb[p0] : -1;
    };
    int sl0, f0, sl1, f1;
    ptload(0, sl0, f0);
    ptload(1, sl1, f1);

    for (int kt = 0; kt < NT + 2; kt++) {
      if (kt >= 2) {
        const int js = (kt - 2) & (NST - 1);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        mbar_wait(vb + js * 8, ((kt - 2) / NST) & 1);
        named_bar_sync(3, 128);
        const unsigned rw = raw0 + js * VRAW;
#pragma unroll 2
        for (int i = 0; i < 8; i++) {
          const int cmb = w * 8 + i, hh = cmb >> 4, qp = (cmb >> 3) & 1, kcv = cmb & 7;
          const int key = kcv * 16 + (lane & 15), cc = hh * 4 + qp * 2 + (lane >> 4);
          unsigned r[4];
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                       : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                       : "r"(rw + key * 128 + ((cc ^ (lane & 7)) << 4))
                       : "memory");

          const int j = lane >> 2, sw = j >> 2;
          const unsigned img = vt0 + (hh * NST + js) * VTS + kcv * 128 + 4 * (lane & 3);
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const unsigned w0 = __byte_perm(r[2 * e], r[2 * e + 1], 0x6420);
            const unsigned w1 = __byte_perm(r[2 * e], r[2 * e + 1], 0x7531);
            const int d = qp * 32 + e * 16 + 2 * j;
            st_u32(img + ((d + sw) >> 3) * 1024 + ((d + sw) & 7) * 16, sw ? w1 : w0);
            st_u32(img + ((d + 1 - sw) >> 3) * 1024 + ((d + 1 - sw) & 7) * 16, sw ? w0 : w1);
          }
        }
        fence_proxy_async();
        mbar_arrive(mb + js * 8);
      }
      if (kt < NT) {
        const int ps = kt & (NST - 1);
        if (kt >= NST) mbar_wait<0x989680>(mb + NST * 8 + ps * 8, ((kt / NST) - 1) & 1);
        const int slot = sl0, s0 = f0;
        sl0 = sl1;
        f0 = f1;
        ptload(kt + 2, sl1, f1);

        const bool run = bar_and(4, slot >= 0 && slot == s0 + 32 * w + lane);
        if (tid == 0) {
          if (run) {
            mbar_expect_tx(vb + ps * 8, 2 * VRAW);
#pragma unroll
            for (int kv = 0; kv < 2; kv++)
              tma_load_2d(sbase + (kv * NST + ps) * VRAW, kv ? &tmv : &tmk, vb + ps * 8, 0, s0);
          } else {
            mbar_arrive(vb + ps * 8);
          }
        }
#pragma unroll
        for (int g = 0; g < 2 && !run; g++) {
          const int key = 32 * w + 16 * g + (lane >> 1);
          const int s = __shfl_sync(0xFFFFFFFFu, slot, 16 * g + (lane >> 1));
          const size_t row = (size_t)max(s, 0) * 128;
          const unsigned n = s >= 0 ? 16u : 0u;
#pragma unroll
          for (int p = 0; p < 4; p++) {
            const int c = 2 * p + (lane & 1);
            const unsigned o = ps * VRAW + key * 128 + ((c ^ (key & 7)) << 4);
            cp_async16(sbase + o, kc + row + c * 16, n);
            cp_async16(raw0 + o, vc + row + c * 16, n);
          }
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    return;
  }
  const int cw = __shfl_sync(0xFFFFFFFFu, wg - 1, 0);
  const int wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);
  const unsigned dqk = ((sbase + cw * 64) >> 4) & 0x3FFF;
  const unsigned dpv = (((vt0 + cw * NST * VTS) >> 4) & 0x3FFF) | (8u << 16);
  const int dgt = __shfl_sync(0xFFFFFFFFu, ctx, 0);
  const int lim = dgt + 2 * wiw;
  const unsigned tb = tree ? (tree[b * 8 + 2 * wiw] & 255u) | (tree[b * 8 + 2 * wiw + 1] & 255u) << 8 : 0u;
  finish7<NST, 1, 0, C>(
      q,
      nullptr,
      po,
      pml,
      b * 8 + 2 * wiw,
      cw * 8,
      0,
      (size_t)blockIdx.x * gridDim.y * 8,
      mb,
      dqk,
      dpv,
      kb0,
      NT,
      dgt,
      lim,
      0,
      k_scale[0] * smqk_log2e,
      v_scale[0],
      tb);
}

DINL int pi_lane(int lam) {
  return (lam & 1) | (((lam >> 2) & 3) << 1) | (((lam >> 1) & 1) << 3) | (lam & 16);
}

__global__ void __launch_bounds__(256) gather_kp(
    const unsigned char* __restrict__ kc,
    const unsigned char* __restrict__ vc,
    unsigned char* __restrict__ kvt,
    const int* __restrict__ pt,
    const int* __restrict__ lens,
    int pfx,
    int* __restrict__ lens_out,
    int capblks,
    int win) {
  __shared__ __align__(16) unsigned char sv[128 * 68];
  device::PDLWaitPrimary<true>();
  const int kvh = blockIdx.y;
  const int blk = blockIdx.x;
  const int len = lens[0];
  const int kst = win ? max(pfx - (win - 1), 0) : 0;
  const int tid = threadIdx.x;
  if (lens_out && blk == 0 && kvh == 0 && tid == 0) lens_out[0] = len - kst;
  if (kst + (blk << 7) >= len) return;
  unsigned char* tile = kvt + ((size_t)kvh * capblks + blk) * SB;

  long rowb[2];
  bool val[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int c = i * 256 + tid;
    const int key = c >> 2;
    const int pos = kst + (blk << 7) + key;
    val[i] = pos < len;
    rowb[i] = val[i] ? pt[pos] : 0;
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int c = i * 256 + tid;
    const int key = c >> 2, kc4 = c & 3;
    const long off = rowb[i] * 128 + kvh * 64 + kc4 * 16;
    uint4 kw = val[i] ? load_vec<uint4>(kc + off) : make_uint4(0, 0, 0, 0);
    uint4 vw = val[i] ? load_vec<uint4>(vc + off) : make_uint4(0, 0, 0, 0);
    store_vec(tile + kc4 * 2048 + key * 16, kw);
    unsigned* sp = reinterpret_cast<unsigned*>(sv + key * 68 + kc4 * 16);
    sp[0] = vw.x;
    sp[1] = vw.y;
    sp[2] = vw.z;
    sp[3] = vw.w;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int c = i * 256 + tid;
    const int kcv = c >> 6, d = c & 63;
    unsigned w[4];
#pragma unroll
    for (int ww = 0; ww < 4; ww++) {
      unsigned r = 0;
#pragma unroll
      for (int bb = 0; bb < 4; bb++) {
        const int lam = kcv * 16 + ww * 4 + bb;
        const int kk = (lam & ~31) | pi_lane(lam & 31);
        r |= (unsigned)sv[kk * 68 + d] << (8 * bb);
      }
      w[ww] = r;
    }
    uint4* dp = reinterpret_cast<uint4*>(tile + 8192 + (d >> 3) * 1024 + kcv * 128 + (d & 7) * 16);
    *dp = make_uint4(w[0], w[1], w[2], w[3]);
  }
}

}  // namespace pgfa

void fmha4n_split(
    Tensor q,
    Tensor kvt,
    Tensor out,
    Tensor po,
    Tensor pml,
    Tensor lens,
    Tensor k_scale,
    Tensor v_scale,
    double smqk_log2e,
    int64_t L,
    int64_t capblks,
    int64_t S,
    int64_t win) {
  RuntimeCheck(
      t_u8(q) && contig(q) && q.numel() == L * 1024, "fmha4n_split: q must be contiguous e4m3 bytes [L, 16 * 64]");
  RuntimeCheck(
      t_u8(kvt) && contig(kvt) && kvt.numel() >= 2 * capblks * 16384,
      "fmha4n_split: kvt must hold 2 * capblks 16 KB stage images");
  RuntimeCheck(t_i32(lens) && lens.numel() >= 1, "fmha4n_split: lens must be int32 [1]");
  RuntimeCheck(t_f32(k_scale) && t_f32(v_scale), "fmha4n_split: k_scale and v_scale must be float32");
  if (S <= 1) {
    RuntimeCheck(
        t_b16(out) && contig(out) && out.numel() == L * 1024, "fmha4n_split: out must be contiguous bf16 [L, 16, 64]");
  } else {
    RuntimeCheck(
        t_f32(po) && po.numel() == S * L * 1024 && t_f32(pml) && pml.numel() == S * L * 32,
        "fmha4n_split: po / pml must be f32 [S, L * 16, 64] / [S, L * 16, 2]");
  }
  const auto launch = [&]<int SPLIT, int WIN>() {
    using C = pgfa::Fmha3;
    constexpr int NST = 8, SMEM = NST * pgfa::SB + 512;
    constexpr auto fn = pgfa::fmha7<NST, SPLIT, WIN, C>;
    host::runtime::set_max_dynamic_smem_per_device<fn>(q.device(), SMEM);
    const dim3 grid((unsigned)(((int)L + 8 * C::kConsumerWGs - 1) / (8 * C::kConsumerWGs)), 2u, (unsigned)S);
    LaunchKernel(grid, dim3(C::kThreads), q.device(), SMEM)
        .enable_pdl()(
            fn,
            dp<const uint8_t>(q),
            dp<const uint8_t>(kvt),
            SPLIT ? nullptr : dp<__nv_bfloat16>(out),
            SPLIT ? dp<float>(po) : nullptr,
            SPLIT ? dp<float2>(pml) : nullptr,
            dp<const int>(lens),
            dp<const float>(k_scale),
            dp<const float>(v_scale),
            (float)smqk_log2e,
            (int)L,
            (int)capblks,
            WIN ? (int)win : 0);
  };
  if (S <= 1)
    win > 0 ? launch.template operator()<0, 1>() : launch.template operator()<0, 0>();
  else
    win > 0 ? launch.template operator()<1, 1>() : launch.template operator()<1, 0>();
}

void busy(Tensor t) {
  void* p = t.data_ptr();
  RuntimeDeviceCheck(cudaMemcpyToSymbol(pgfa::busy_ns, &p, sizeof(p)));
}

void combine(Tensor po, Tensor pml, Tensor out, int64_t rows, int64_t S) {
  const int blocks = (int)((rows * 8 + 255) / 256);
  LaunchKernel(dim3(blocks), dim3(256), po.device())
      .enable_pdl()(
          pgfa::combine, dp<const float>(po), dp<const float2>(pml), dp<__nv_bfloat16>(out), (int)rows, (int)S);
}

void gatherp(
    Tensor k_cache,
    Tensor v_cache,
    Tensor kvt,
    Tensor page_table,
    Tensor lens,
    int64_t pfx,
    Tensor lens_out,
    int64_t capblks,
    int64_t win) {
  RuntimeCheck(t_i32(page_table) && t_i32(lens), "gatherp: page_table and lens must be int32");
  LaunchKernel(dim3((unsigned)capblks, 2u), dim3(256), k_cache.device())
      .enable_pdl()(
          pgfa::gather_kp,
          dp<const uint8_t>(k_cache),
          dp<const uint8_t>(v_cache),
          dp<uint8_t>(kvt),
          dp<const int>(page_table),
          dp<const int>(lens),
          (int)pfx,
          lens_out.numel() ? dp<int>(lens_out) : nullptr,
          (int)capblks,
          (int)win);
}

static CUtensorMap vfa_tmap(const Tensor& t) {
  using Key = std::tuple<uintptr_t, int, int, int64_t, int64_t, int>;
  static std::map<Key, CUtensorMap> maps;
  static std::mutex maps_mutex;
  const auto d = t.device();
  const Key key{
      reinterpret_cast<uintptr_t>(t.data_ptr()), d.device_type, d.device_id, t.numel(), t.stride(0), t.dtype().bits};
  std::lock_guard<std::mutex> lock(maps_mutex);
  auto it = maps.find(key);
  if (it != maps.end()) return it->second;
  const CUtensorMap m = tmap_2d(t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 128, t.numel() / 128, 128, 128, 128);
  maps.emplace(key, m);
  return m;
}

void vfa(
    Tensor q,
    Tensor k_cache,
    Tensor v_cache,
    Tensor page_table,
    Tensor lens,
    Tensor po,
    Tensor pml,
    Tensor k_scale,
    Tensor v_scale,
    double smqk_log2e,
    int64_t S,
    tvm::ffi::Optional<Tensor> tree) {
  const int64_t B = lens.numel(), R = B * 128;
  RuntimeCheck(
      S > 1 && q.numel() == R * 64 && po.numel() == S * R * 64 && pml.numel() == S * R * 2 && page_table.size(0) == B,
      "vfa: q [B * 8, 16, 64], po / pml [S, B * 128, 64 / 2], page_table [B, *]");
  host::runtime::set_max_dynamic_smem_per_device<pgfa::vfa7>(q.device(), pgfa::VSMEM);
  LaunchKernel(dim3((unsigned)S, (unsigned)B), dim3(pgfa::FmhaV::kThreads), q.device(), (size_t)pgfa::VSMEM)
      .enable_pdl()(
          pgfa::vfa7,
          dp<uint8_t>(q),
          dp<uint8_t>(k_cache),
          dp<uint8_t>(v_cache),
          dp<int>(page_table),
          (int)page_table.stride(0),
          dp<int>(lens),
          dp<float>(po),
          dp<float2>(pml),
          dp<float>(k_scale),
          dp<float>(v_scale),
          (float)smqk_log2e,
          vfa_tmap(k_cache),
          vfa_tmap(v_cache),
          tree.has_value() ? dp<int>(tree.value()) : nullptr);
}

}  // namespace sglang
