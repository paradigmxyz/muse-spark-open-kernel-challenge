// Cluster split-KV scheme adapted from https://github.com/gauravjain14/muse-okc-submissions (Apache-2.0); modified.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "muse_spark_sm90.h"
#include <cstdint>

namespace sglang {

namespace muse_attn_window {

using namespace device;

constexpr int NCW = 8, NTH = 384, KPW = 48, KPP = NCW * KPW;

struct Params {
 const uint8_t *q8, *kc, *vc;
 const int *pt, *sl;
 const uint16_t* qkv;
 uint16_t* out;
 int64_t pts, qs;
 int W;
 float c, eps;
 const int* tree;
};

template <int NT, int CL>
struct Smem {
 static constexpr int R = 8 * NT, RPC = (R + CL - 1) / CL;
 uint8_t sk[2][NCW][KPW][64], sv[2][NCW][KPW][80];
 float4 xo[NCW][NT][4][32], recv[CL][RPC][17];
 __align__(128) uint32_t q8[NT][4][8][4];
 float xm[NCW][R], xl[NCW][R];
 uint64_t mb;
};

SGL_DEVICE int ld_if(const int* a, bool p) {
 int v = 0;
 asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %2, 0;\n@q ld.global.nc.s32 %0, [%1];\n}"
       : "+r"(v)
       : "l"(a), "r"((uint32_t)p)
       : "memory");
 return v;
}
SGL_DEVICE uint32_t f16x2_trans(float lo, float hi) {
 uint32_t r;
 asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
 asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %0;" : "+r"(r));
 return r;
}
SGL_DEVICE void e4m3x4_to_f16(uint32_t w, uint32_t& lo, uint32_t& hi) {
 asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}"
   : "=r"(lo), "=r"(hi)
   : "r"(w));
}
SGL_DEVICE uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
 uint32_t d;
 asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
 return d;
}
SGL_DEVICE void wgmma_kq(float (&d)[8], uint4 a, uint64_t b) {
 asm volatile(
   "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\nwgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
   "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}"
   : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
   : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(b));
}
template <int N>
struct Tree {
 static constexpr int H = (N + 1) / 2;
 template <bool MX>
 static SGL_DEVICE float f(const float (&a)[N]) {
  float b[H];
#pragma unroll
  for (int i = 0; i < H; ++i)
   b[i] = i + H >= N ? a[i] : MX ? fmaxf(a[i], a[i + H]) : a[i] + a[i + H];
  return Tree<H>::template f<MX>(b);
 }
};
template <>
struct Tree<1> {
 template <bool MX>
 static SGL_DEVICE float f(const float (&a)[1]) {
  return a[0];
 }
};
template <int N>
SGL_DEVICE float tsum(const float (&a)[N]) {
 return Tree<N>::template f<0>(a);
}
template <int N>
SGL_DEVICE float tmax(const float (&a)[N]) {
 return Tree<N>::template f<1>(a);
}

template <int NT, int CL>
__global__ void __launch_bounds__(NTH, 1) attn_window_kernel(const Params p) {
 using S = Smem<NT, CL>;
 constexpr int R = S::R, RPC = S::RPC, GB = NT == 1 ? 3 : 1;
 extern __shared__ __align__(1024) uint8_t smr[];
 S& sm = *reinterpret_cast<S*>(smr);
 int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3, rank = blockIdx.x;
 int h = blockIdx.y & 1, b = (blockIdx.y >> 1) / (8 / NT), j0 = ((blockIdx.y >> 1) % (8 / NT)) * NT;
 uint32_t mb = ptx::to_shared(&sm.mb);
 int nown = min(RPC, max(0, R - rank * RPC));
 if (w >= NCW) {
  int pw = w - NCW;
  if (pw == 0 && lane == 0 && nown) {
   ptx::mbar_init(&sm.mb, 1);
   ptx::fence_mbarrier_init();
   ptx::mbar_arrive_expect_tx(&sm.mb, CL * nown * 272);
  }
  __syncwarp();
  ptx::cluster_barrier_arrive_relaxed();
  if (pw < NT) {
   uint4 x = *(const uint4*)(p.q8 + ((int64_t)(b * 8 + j0 + pw) * 16 + 8 * h + g) * 64 + 16 * q);
   uint32_t v[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
   for (int j = 0; j < 4; ++j)
    sm.q8[pw][(j & 1) * 2 + (j >> 1)][g][q] = v[j];
   ptx::fence_proxy_async();
  }
  ptx::bar_sync(4, 128);
  ptx::bar_arrive(3, NTH);
  if (pw >= nown) return;
  ptx::mbar_wait_cluster(&sm.mb);
  for (int s0 = pw; s0 < nown; s0 += 4) {
   int rho = rank * RPC + s0, hq = 8 * h + (rho & 7);
   int64_t t = b * 8 + j0 + (rho >> 3);
   uint32_t gt = *(const uint32_t*)(p.qkv + t * p.qs + 1280 + hq * 64 + 2 * lane);
   float Ms[CL], ls[CL], o0[CL], o1[CL];
#pragma unroll
   for (int s = 0; s < CL; ++s) {
    float2 ml = *(const float2*)&sm.recv[s][s0][16], o = ((const float2*)&sm.recv[s][s0][0])[lane];
    Ms[s] = ml.x, ls[s] = ml.y, o0[s] = o.x, o1[s] = o.y;
   }
   float Mx = tmax(Ms);
#pragma unroll
   for (int s = 0; s < CL; ++s) {
    float a = ptx::ex2_approx_ftz((Ms[s] - Mx) * p.c);
    ls[s] *= a, o0[s] *= a, o1[s] *= a;
   }
   float L = tsum(ls), il = L > 0.f ? 1.f / L : 0.f, y0 = tsum(o0) * il, y1 = tsum(o1) * il;
   float ss = y0 * y0 + y1 * y1;
#pragma unroll
   for (int o = 16; o; o >>= 1)
    ss += __shfl_xor_sync(~0u, ss, o);
   float r = rsqrtf(ss * (1.f / 64) + p.eps);
   uint32_t o;
   asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
     : "=r"(o)
     : "f"(y1 * r * __frcp_rn(1.f + __expf(-__uint_as_float(gt & 0xffff0000u)))),
      "f"(y0 * r * __frcp_rn(1.f + __expf(-__uint_as_float(gt << 16)))));
   *(uint32_t*)(p.out + t * 1024 + hq * 64 + 2 * lane) = o;
  }
  return;
 }
 ptx::cluster_barrier_arrive_relaxed();
 int seq = p.sl[b] - 8, lo = max(seq - p.W + 1, 0), n = seq + 8 - lo;
 int C = (n + CL - 1) / CL, base = rank * C, cnt = min(C, max(0, n - base)), np = (cnt + KPP - 1) / KPP;
 int code = p.tree ? p.tree[b] : 56, chain = code >> 3, parent = code & 7, kt = np, nv = np;
 if (j0 + NT - 1 > chain) kt = min(np, max(0, seq + 1 - lo - base) / KPP), nv = 2 * np - kt;
 const int* ptb = p.pt + b * p.pts + lo + base + KPW * w;
 auto ptl = [&](int v, int& r0, int& r1) {
  int i = v < np ? v : kt + v - np, k = KPP * i + KPW * w, at = lo + base + k + lane, sh = chain - parent;
  auto mv = [&](int x) { return v >= np && x > seq + parent && x <= seq + 7 - sh ? sh : 0; };
  r0 = ld_if(ptb + KPP * i + lane + mv(at), k + lane < cnt);
  r1 = ld_if(ptb + KPP * i + 32 + lane + mv(at + 32), lane < 16 && k + 32 + lane < cnt);
 };
 auto issue = [&](int v, int r0, int r1) {
  int kq = lane >> 2, c4 = lane & 3, k = KPP * (v < np ? v : kt + v - np) + KPW * w + kq;
  uint32_t dk = ptx::to_shared(&sm.sk[v & 1][w][kq][16 * c4]), dv = ptx::to_shared(&sm.sv[v & 1][w][kq][16 * c4]);
  const uint8_t *kb = p.kc + 64 * h + 16 * c4, *vb = p.vc + 64 * h + 16 * c4;
  uint32_t rr[6];
#pragma unroll
  for (int j = 0; j < 6; ++j) {
   rr[j] = __shfl_sync(~0u, j < 4 ? r0 : r1, (8 * j + kq) & 31);
   ptx::cp_async_16B(dk + j * 512, kb + (uint64_t)rr[j] * 128, k + 8 * j < cnt);
  }
  ptx::cp_async_commit_group();
#pragma unroll
  for (int j = 0; j < 6; ++j)
   ptx::cp_async_16B(dv + j * 640, vb + (uint64_t)rr[j] * 128, k + 8 * j < cnt);
  ptx::cp_async_commit_group();
 };
 auto skip = [&]() {
  ptx::cp_async_commit_group();
  ptx::cp_async_commit_group();
 };
 int a0, a1, c0, c1;
 ptl(0, a0, a1);
 ptl(1, c0, c1);
 if (nv > 0)
  issue(0, a0, a1);
 else
  skip();
 if (nv > 1)
  issue(1, c0, c1);
 else
  skip();
 ptx::cluster_barrier_wait();
 ptx::bar_sync(3, NTH);
 uint64_t qd = ptx::wgmma_desc(ptx::to_shared(&sm.q8[0][0][0][0]), 128, 256);
 float c = p.c;
 float O[4][NT][4] = {}, l[NT][2] = {}, m[NT][2];
#pragma unroll
 for (int u = 0; u < NT; ++u)
  m[u][0] = m[u][1] = -1e30f;
#pragma unroll 1
 for (int v = 0; v < nv; ++v) {
  int n0 = 0, n1 = 0;
  if (v + 2 < nv) ptl(v + 2, n0, n1);
  int i = v < np ? v : kt + v - np, ph = v < kt ? 0 : v < np ? 1 : 2;
  int st = v & 1, k0 = KPP * i + KPW * w, ab = lo + base + k0;
  ptx::cp_async_wait_group<3>();
  __syncwarp();
  float S[3][NT][4];
#pragma unroll
  for (int gb = 0; gb < 3; gb += GB) {
   float D[GB][2][NT][8];
   uint4 K[GB][2];
#pragma unroll
   for (int x = 0; x < 2 * GB; ++x)
    K[x / 2][x % 2] = *(const uint4*)&sm.sk[st][w][16 * (gb + x / 2) + g + 8 * (x % 2)][16 * q];
   ptx::wgmma_fence();
#pragma unroll
   for (int x = 0; x < 2 * GB * NT; ++x)
    wgmma_kq(D[x / (2 * NT)][x / NT % 2][x % NT], K[x / (2 * NT)][x / NT % 2], qd + 32 * (x % NT));
   ptx::wgmma_commit_group();
   ptx::wgmma_wait_group<0>();
#pragma unroll
   for (int x = 0; x < 2 * GB * NT; ++x) {
    float (&d)[8] = D[x / (2 * NT)][x / NT % 2][x % NT];
    ptx::fence_reg(d);
    S[gb + x / (2 * NT)][x % NT][2 * (x / NT % 2)] = d[0] + d[6];
    S[gb + x / (2 * NT)][x % NT][2 * (x / NT % 2) + 1] = d[1] + d[7];
   }
  }
  if (ph || k0 + KPW > cnt || ab + KPW - 1 > seq || ab < seq + 8 - p.W) {
#pragma unroll
   for (int x = 0; x < 12 * NT; ++x) {
    int t = 16 * (x / (4 * NT)) + g + 8 * (x % 4 >> 1), j = j0 + x / 4 % NT, qp = seq + j;
    int dp = j > chain ? qp - chain + parent : qp;
    bool off = ph && (ph == 1) == (j > chain);
    if (k0 + t >= cnt || off || ab + t > (ph == 2 ? dp : qp) || ab + t <= dp - p.W)
     S[x / (4 * NT)][x / 4 % NT][x % 4] = -INFINITY;
   }
  }
  uint32_t pb[3][NT][2];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
   float al[2];
#pragma unroll
   for (int e = 0; e < 2; ++e) {
    float mx = fmaxf(
      fmaxf(fmaxf(S[0][u][e], S[0][u][e + 2]), fmaxf(S[1][u][e], S[1][u][e + 2])),
      fmaxf(S[2][u][e], S[2][u][e + 2]));
#pragma unroll
    for (int o = 4; o < 32; o <<= 1)
     mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    float mn = fmaxf(m[u][e], mx);
    al[e] = ptx::ex2_approx_ftz((m[u][e] - mn) * c), m[u][e] = mn, l[u][e] *= al[e];
   }
#pragma unroll
   for (int e = 0; e < 4; ++e) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
     O[mt][u][e] *= al[e & 1];
   }
   const float ms[2] = {fmaf(m[u][0], c, -8.f), fmaf(m[u][1], c, -8.f)};
#pragma unroll
   for (int bb = 0; bb < 3; ++bb) {
    float x[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
     x[e] = ptx::ex2_approx_ftz(fmaf(S[bb][u][e], c, -ms[e & 1]));
     l[u][e & 1] += x[e];
    }
    pb[bb][u][0] = f16x2_trans(x[0], x[1]), pb[bb][u][1] = f16x2_trans(x[2], x[3]);
   }
  }
  ptx::cp_async_wait_group<2>();
  __syncwarp();
#pragma unroll
  for (int bb = 0; bb < 3; ++bb) {
   uint32_t va[4][4];
#pragma unroll
   for (int x = 0; x < 4; ++x) {
    uint32_t a = *(const uint32_t*)&sm.sv[st][w][16 * bb + 2 * q + 8 * (x >> 1)][8 * g + 4 * (x & 1)];
    uint32_t bw = *(const uint32_t*)&sm.sv[st][w][16 * bb + 2 * q + 1 + 8 * (x >> 1)][8 * g + 4 * (x & 1)];
    int k = 2 * (x >> 1) + (x & 1);
    e4m3x4_to_f16(prmt(a, bw, 0x5140), va[0][k], va[1][k]);
    e4m3x4_to_f16(prmt(a, bw, 0x7362), va[2][k], va[3][k]);
   }
#pragma unroll
   for (int u = 0; u < NT; ++u) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
     ptx::mma_m16n8k16_f16(O[mt][u], va[mt], pb[bb][u][0], pb[bb][u][1]);
   }
  }
  __syncwarp();
  if (v + 2 < nv)
   issue(v + 2, n0, n1);
  else
   skip();
 }
#pragma unroll
 for (int u = 0; u < NT; ++u) {
#pragma unroll
  for (int e = 0; e < 2; ++e) {
#pragma unroll
   for (int o = 4; o < 32; o <<= 1)
    l[u][e] += __shfl_xor_sync(~0u, l[u][e], o);
  }
  if (g == 0) {
   *(float2*)&sm.xm[w][8 * u + 2 * q] = make_float2(m[u][0], m[u][1]);
   *(float2*)&sm.xl[w][8 * u + 2 * q] = make_float2(l[u][0], l[u][1]);
  }
#pragma unroll
  for (int jx = 0; jx < 4; ++jx) {
   int e = (jx >> 1) + 2 * (jx & 1);
   sm.xo[w][u][jx][lane] = make_float4(O[0][u][e], O[1][u][e], O[2][u][e], O[3][u][e]);
  }
 }
 ptx::bar_sync(1, 32 * NCW);
 if (tid < 16 * R) {
  int u = tid >> 7, jx = (tid >> 5) & 3, rho = 8 * u + 2 * q + (jx >> 1), ch = 2 * g + (jx & 1);
  float Rv[NCW], lw[NCW], t4[4][NCW];
#pragma unroll
  for (int v = 0; v < NCW; ++v) {
   float4 x = sm.xo[v][u][jx][lane];
   Rv[v] = sm.xm[v][rho], lw[v] = sm.xl[v][rho], t4[0][v] = x.x, t4[1][v] = x.y, t4[2][v] = x.z, t4[3][v] = x.w;
  }
  float M = tmax(Rv);
#pragma unroll
  for (int v = 0; v < NCW; ++v) {
   float a = ptx::ex2_approx_ftz((Rv[v] - M) * c);
   lw[v] *= a;
#pragma unroll
   for (int k = 0; k < 4; ++k)
    t4[k][v] *= a;
  }
  uint32_t ow = rho / RPC, sl = rho % RPC;
  ptx::st_async_v4(
    ptx::to_shared(&sm.recv[rank][sl][ch]),
    ow,
    mb,
    make_float4(tsum(t4[0]), tsum(t4[1]), tsum(t4[2]), tsum(t4[3])));
  if (ch == 0) ptx::st_async_v4(ptx::to_shared(&sm.recv[rank][sl][16]), ow, mb, make_float4(M, tsum(lw), 0.f, 0.f));
 }
}

}

template <int NT, int CL>
struct MuseSparkAttnWindow {
 using TV = tvm::ffi::TensorView;
 static void run(
   TV q8, TV kc, TV vc, TV pt, TV sl, TV qkv, TV out, int64_t window, double sl2, double eps, int64_t tree) {
  using namespace host;
  namespace impl = muse_attn_window;
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  device_.verify(q8.device());
  const auto device = device_.unwrap();
  const int B = static_cast<int>(sl.size(0)), smem = sizeof(impl::Smem<NT, CL>);
  constexpr auto kernel = impl::attn_window_kernel<NT, CL>;
  runtime::set_max_dynamic_smem_per_device<kernel>(device, smem);
  LaunchKernel(dim3(CL, B * 16 / NT), dim3(impl::NTH), device, smem)
    .config({.cluster_dim = dim3(CL, 1, 1)})(
      kernel,
      impl::Params{
        (const uint8_t*)q8.data_ptr(),
        (const uint8_t*)kc.data_ptr(),
        (const uint8_t*)vc.data_ptr(),
        (const int*)pt.data_ptr(),
        (const int*)sl.data_ptr(),
        (const uint16_t*)qkv.data_ptr(),
        (uint16_t*)out.data_ptr(),
        pt.stride(0),
        qkv.stride(0),
        (int)window,
        (float)sl2,
        (float)eps,
        (const int*)tree});
 }
};

}
