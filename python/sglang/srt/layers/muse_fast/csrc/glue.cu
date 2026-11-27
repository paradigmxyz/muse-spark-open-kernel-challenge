




namespace glue {
constexpr int H = 8192;

DEV void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV uint2 cl_map(const void* p, const void* bar, int cta) {
  uint2 r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r.x) : "r"(mf::smem_u32(p)), "r"(cta));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r.y) : "r"(mf::smem_u32(bar)), "r"(cta));
  return r;
}
DEV void st_async(const float* p, int cta, float v, const uint64_t* bar) {
  const uint2 a = cl_map(p, bar, cta);
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(a.x),
               "r"(__float_as_uint(v)), "r"(a.y)
               : "memory");
}
DEV void st_async4(const float* p, int cta, float4 v, const uint64_t* bar) {
  const uint2 a = cl_map(p, bar, cta);
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(a.x),
               "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(a.y)
               : "memory");
}
DEV void bar_wait(const uint64_t* bar) {
  asm volatile(
      "{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n@!p bra W_%=;\n}\n" ::"r"(
          mf::smem_u32(bar))
      : "memory");
}

DEV void bars_init(uint64_t* bar, int n, uint32_t bytes) {
  if (threadIdx.x == 0) {
    for (int i = 0; i < n; i++) {
      mf::mbar_init(mf::smem_u32(bar + i), 1);
      mf::mbar_expect_tx(mf::smem_u32(bar + i), bytes);
    }
    mf::fence_barrier_init();
  }
  cl_arrive();
}

DEV float4 ld4(const float* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
DEV uint2 ldu2(const void* p) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
DEV float ldf(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

DEV void ld8e(const float* p, float* f) {
  const float4 a = ld4(p), b = ld4(p + 4);
  f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w, f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
}
DEV void ld8(const float* p, float* f) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w, f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
}
DEV void st8(float* p, const float* f) {
  *reinterpret_cast<float4*>(p) = make_float4(f[0], f[1], f[2], f[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(f[4], f[5], f[6], f[7]);
}
DEV void unpack8(uint4 u, float* f) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 t = __bfloat1622float2(mf::asb(w[i]));
    f[2 * i] = t.x, f[2 * i + 1] = t.y;
  }
}
DEV uint4 pack8(const float* f) {
  return make_uint4(mf::pack_bf16(f[0], f[1]), mf::pack_bf16(f[2], f[3]), mf::pack_bf16(f[4], f[5]),
                    mf::pack_bf16(f[6], f[7]));
}
DEV float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

struct BndArgs {
  const float* s;
  const __nv_bfloat16* x;
  const float *al, *be, *wpost, *wpre;
  float* so;
  __nv_bfloat16* ho;
  float* h32;
};


template <int VT, int S>
DEV float row_sum(float v, float* red, const uint64_t* bar) {
  v = mf::warp_sum(v);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if constexpr (S == 1) {
    if (lane == 0) red[w] = v;
    __syncthreads();
  } else {
    if (lane < S) st_async(red + blockIdx.x * (VT / S / 32) + w, lane, v, bar);
    bar_wait(bar);
  }
  return mf::warp_sum(lane < VT / 32 ? red[lane] : 0.f);
}





template <int VT, int S, bool PF, int MODE>
__global__ void __launch_bounds__(VT / S) bnd_kernel(BndArgs g, bool pre) {
  constexpr int P = H / (VT * 8), NT = VT / S;
  constexpr bool FFN = MODE >= 2;
  __shared__ float red[2][VT / 32];
  __shared__ uint64_t bar[2];
  const size_t off = (size_t)blockIdx.y * H;
  const int v0 = blockIdx.x * NT + threadIdx.x;
  if constexpr (S > 1) bars_init(bar, 2, VT / 32 * 4);
  float sv[P * 8], xv[P * 8], wa[P * 8], wb[P * 8], wc[P * 8], wd[P * 8];
  auto ldv = [&](const float* src, float* d, bool early) {
#pragma unroll
    for (int p = 0; p < P; p++) early ? ld8e(src + 8 * (v0 + p * VT), d + 8 * p) : ld8(src + 8 * (v0 + p * VT), d + 8 * p);
  };
  if constexpr (PF) {
    ldv(g.al, wa, true), ldv(g.be, wb, true), ldv(g.wpre, wc, true);
    if constexpr (FFN) ldv(g.wpost, wd, true);
  }
  if (pre) ldv(g.s + off, sv, true);
  mf::pdl_wait();
  uint4 xr[P];
#pragma unroll
  for (int p = 0; p < P; p++) xr[p] = reinterpret_cast<const uint4*>(g.x + off)[v0 + p * VT];
  if (!pre) ldv(g.s + off, sv, false);
  if constexpr (FFN && !PF) ldv(g.wpost, wd, false);
  mf::pdl_trigger();
  float q = 0.f;
#pragma unroll
  for (int p = 0; p < P; p++) {
    unpack8(xr[p], xv + 8 * p);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float v = xv[8 * p + i];
      if constexpr (FFN) v = bfr(v * wd[8 * p + i]);
      xv[8 * p + i] = v;
      q = fmaf(v, v, q);
    }
  }
  if constexpr (S > 1) cl_wait();
  const float r1 = rsqrtf(row_sum<VT, S>(q, red[0], bar) / 8192.f + 1e-8f);
  if constexpr (!PF) ldv(g.al, wa, false), ldv(g.be, wb, false);
  q = 0.f;
#pragma unroll
  for (int p = 0; p < P; p++) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int e = 8 * p + i;
      const float nb = bfr(xv[e] * r1);
      sv[e] = fmaf(wa[e], sv[e], wb[e] * nb);
      q = fmaf(sv[e], sv[e], q);
    }
    st8(g.so + off + 8 * (v0 + p * VT), sv + 8 * p);
  }
  if constexpr (!PF) ldv(g.wpre, wc, false);
  const float r2 = rsqrtf(row_sum<VT, S>(q, red[1], bar + 1) / 8192.f + 1e-5f);
#pragma unroll
  for (int p = 0; p < P; p++) {
    const int c = 8 * (v0 + p * VT);
    float t[8];
#pragma unroll
    for (int i = 0; i < 8; i++) t[i] = sv[8 * p + i] * r2 * wc[8 * p + i];
    *reinterpret_cast<uint4*>(g.ho + off + c) = pack8(t);
    if constexpr (MODE == 1) st8(g.h32 + off + c, t);
  }
}




__global__ void __launch_bounds__(128) tail_kernel(const float* s, const __nv_bfloat16* u, const float* al,
                                                   const float* be, const float* wpost, float* so) {
  __shared__ float red[4];
  const size_t off = (size_t)blockIdx.x * H;
  const int v = threadIdx.x, lane = v & 31;
  float4 w[16];
#pragma unroll
  for (int i = 0; i < 16; i++) w[i] = ld4(wpost + 4 * (v + 128 * i));
  mf::pdl_wait();
  uint2 ur[16];
  float4 sv[16];
#pragma unroll
  for (int i = 0; i < 16; i++) ur[i] = reinterpret_cast<const uint2*>(u + off)[v + 128 * i];
#pragma unroll
  for (int i = 0; i < 16; i++) sv[i] = reinterpret_cast<const float4*>(s + off)[v + 128 * i];
  mf::pdl_trigger();
  float pi[64], q = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const float2 a = __bfloat1622float2(mf::asb(ur[i].x)), b = __bfloat1622float2(mf::asb(ur[i].y));
    pi[4 * i] = bfr(a.x * w[i].x), pi[4 * i + 1] = bfr(a.y * w[i].y);
    pi[4 * i + 2] = bfr(b.x * w[i].z), pi[4 * i + 3] = bfr(b.y * w[i].w);
#pragma unroll
    for (int j = 0; j < 4; j++) q = fmaf(pi[4 * i + j], pi[4 * i + j], q);
  }
  q = mf::warp_sum(q);
  if (lane == 0) red[v >> 5] = q;
  __syncthreads();
  const float r = rsqrtf(mf::warp_sum(lane < 4 ? red[lane] : 0.f) / 8192.f + 1e-8f);
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const float4 a = reinterpret_cast<const float4*>(al)[v + 128 * i], b = reinterpret_cast<const float4*>(be)[v + 128 * i];
    float4& o = sv[i];
    o.x = __fadd_rn(__fmul_rn(a.x, o.x), __fmul_rn(b.x, bfr(pi[4 * i] * r)));
    o.y = __fadd_rn(__fmul_rn(a.y, o.y), __fmul_rn(b.y, bfr(pi[4 * i + 1] * r)));
    o.z = __fadd_rn(__fmul_rn(a.z, o.z), __fmul_rn(b.z, bfr(pi[4 * i + 2] * r)));
    o.w = __fadd_rn(__fmul_rn(a.w, o.w), __fmul_rn(b.w, bfr(pi[4 * i + 3] * r)));
  }
#pragma unroll
  for (int i = 0; i < 16; i++) reinterpret_cast<float4*>(so + off)[v + 128 * i] = sv[i];
}





template <int EPW>
__global__ void __launch_bounds__(256) router_kernel(const float* x, const float* w, float* out, int T, int E, bool xe) {
  constexpr int NE = 8 * EPW;
  extern __shared__ float4 dsm[];
  float4 *ws = dsm, *xs = dsm + NE * 256;
  __shared__ __align__(16) float part[8][NE][8];
  __shared__ uint64_t bar[2];
  const int k = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, e0 = blockIdx.y * NE;
  if (threadIdx.x == 0) {
    mf::mbar_init(mf::smem_u32(bar), 1);
    mf::mbar_init(mf::smem_u32(bar + 1), 1);
    mf::fence_barrier_init();
    mf::mbar_expect_tx(mf::smem_u32(bar), sizeof(part));
    mf::mbar_expect_tx(mf::smem_u32(bar + 1), NE * 4096);
    const uint64_t pol = mf::policy_evict_first();
    for (int e = 0; e < NE; e++)
      mf::bulk_load(mf::smem_u32(ws + e * 256), w + (size_t)(e0 + e) * H + k * 1024, 4096, mf::smem_u32(bar + 1), pol);
  }
  cl_arrive();
  if (!xe) mf::pdl_wait(), mf::pdl_trigger();
#pragma unroll
  for (int t = 0; t < 8; t++)
    xs[t * 256 + threadIdx.x] = t < T ? ld4(x + (size_t)t * H + k * 1024 + threadIdx.x * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
  __syncthreads();
  bar_wait(bar + 1);
  float acc[EPW][8];
#pragma unroll
  for (int i = 0; i < EPW; i++)
#pragma unroll
    for (int t = 0; t < 8; t++) acc[i][t] = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    float4 wv[EPW];
#pragma unroll
    for (int i = 0; i < EPW; i++) wv[i] = ws[(warp * EPW + i) * 256 + lane + 32 * j];
#pragma unroll
    for (int t = 0; t < 8; t++) {
      const float4 xv = xs[t * 256 + lane + 32 * j];
#pragma unroll
      for (int i = 0; i < EPW; i++) {
        float a = acc[i][t];
        a = fmaf(wv[i].x, xv.x, a);
        a = fmaf(wv[i].y, xv.y, a);
        a = fmaf(wv[i].z, xv.z, a);
        acc[i][t] = fmaf(wv[i].w, xv.w, a);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < EPW; i++)
#pragma unroll
    for (int t = 0; t < 8; t++) acc[i][t] = mf::warp_sum(acc[i][t]);
  cl_wait();
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < EPW; i++) {
      float* d = part[k][warp * EPW + i];
      st_async4(d, 0, make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]), bar);
      st_async4(d + 4, 0, make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]), bar);
    }
  }
  if (k != 0) return;
  bar_wait(bar);
  if (xe) mf::pdl_wait(), mf::pdl_trigger();
  if (threadIdx.x < NE * 8) {
    const int e = threadIdx.x >> 3, t = threadIdx.x & 7;
    float s = part[0][e][t];
#pragma unroll
    for (int r = 1; r < 8; r++) s += part[r][e][t];
    if (t < T) out[(size_t)t * E + e0 + e] = s;
  }
}


DEV float ex2a(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEV float divf(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
DEV float sigm(float l) { return divf(1.f, ex2a((0.f - l * 0.17677669529663687f) * 1.4426950408889634f) + 1.f); }
DEV uint32_t okey(float f) {
  const uint32_t u = __float_as_uint(f + 0.f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}



DEV void top8(const float* ks, const float* ss, int lane, int& id_out, float& w_out) {
  uint32_t kk[8];
#pragma unroll
  for (int j = 0; j < 8; j++) kk[j] = okey(ks[8 * lane + j]);
  float my_s = 0.f, sum = 0.f;
#pragma unroll
  for (int r = 0; r < 8; r++) {
    int bj = 0;
    uint32_t bk = kk[0];
#pragma unroll
    for (int j = 1; j < 8; j++)
      if (kk[j] > bk) bk = kk[j], bj = j;
    const uint32_t m = __reduce_max_sync(0xffffffffu, bk);
    const int owner = __ffs(__ballot_sync(0xffffffffu, bk == m)) - 1;
    const int id = __shfl_sync(0xffffffffu, 8 * lane + bj, owner);
    const float sel = ss[id];
    if (lane == owner) {
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (j == bj) kk[j] = 0u;
    }
    sum += sel;
    if (lane == r) id_out = id, my_s = sel;
  }
  w_out = my_s * divf(1.f, sum + 1e-15f);
}






template <bool EARLY>
__global__ void __launch_bounds__(128) route_kernel(const float* lg, int lds, const float* bias, const __nv_bfloat16* p,
                                                    int lds_p, const float* wpe, int* ids, float* tw,
                                                    __nv_bfloat16* pn) {
  __shared__ float ks[256], ss[256], red[4];
  const int t = blockIdx.x, v = threadIdx.x, lane = v & 31;
  const float* lr = lg + (size_t)t * lds;
  const float b0 = ldf(bias + v), b1 = ldf(bias + v + 128);
  float4 wv[8], pv[8];
#pragma unroll
  for (int i = 0; i < 8; i++) wv[i] = ld4(wpe + 4 * (v + 128 * i));
  int my_id = 0;
  float my_w = 0.f;
  auto keys = [&]() {
    const float g0 = sigm(ldf(lr + v)), g1 = sigm(ldf(lr + v + 128));
    ss[v] = g0, ss[v + 128] = g1;
    ks[v] = b0 + g0, ks[v + 128] = b1 + g1;
  };
  if constexpr (EARLY) {
    keys();
    __syncthreads();
    if (v < 32) top8(ks, ss, lane, my_id, my_w);
  }
  mf::pdl_wait();
  if constexpr (!EARLY) keys();
  uint2 pr[8];
#pragma unroll
  for (int i = 0; i < 8; i++) pr[i] = ldu2(p + (size_t)t * lds_p + 4 * (v + 128 * i));
  mf::pdl_trigger();
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const float2 x0 = __bfloat1622float2(mf::asb(pr[i].x)), x1 = __bfloat1622float2(mf::asb(pr[i].y));
    pv[i] = make_float4(x0.x, x0.y, x1.x, x1.y);
    q = fmaf(pv[i].x, pv[i].x, q);
    q = fmaf(pv[i].y, pv[i].y, q);
    q = fmaf(pv[i].z, pv[i].z, q);
    q = fmaf(pv[i].w, pv[i].w, q);
  }
  q = mf::warp_sum(q);
  if (lane == 0) red[v >> 5] = q;
  __syncthreads();
  const float rp = rsqrtf(mf::warp_sum(lane < 4 ? red[lane] : 0.f) / 4096.f + 1e-5f);
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const float4 x = pv[i], w = wv[i];
    *reinterpret_cast<uint2*>(pn + (size_t)t * 4096 + 4 * (v + 128 * i)) =
        make_uint2(mf::pack_bf16(x.x * rp * w.x, x.y * rp * w.y), mf::pack_bf16(x.z * rp * w.z, x.w * rp * w.w));
  }
  if (v >= 32) return;
  if constexpr (!EARLY) top8(ks, ss, lane, my_id, my_w);
  if (lane < 8) {
    ids[t * 8 + lane] = my_id;
    tw[t * 8 + lane] = my_w;
  }
}

template <typename... K, typename... A>
void launch_cl(void (*k)(K...), dim3 grid, dim3 block, unsigned cl, size_t smem, A... args) {
  if (cl == 1) return mfh::launch(k, grid, block, smem, true, args...);
  if (smem > 48 * 1024) MF_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = mfh::stream();
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  at[1].id = cudaLaunchAttributeClusterDimension;
  at[1].val.clusterDim.x = cl, at[1].val.clusterDim.y = 1, at[1].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  MF_CHECK(cudaLaunchKernelEx(&cfg, k, args...));
}

template <int VT, int S, bool PF>
void bnd_launch(int mode, int rows, const BndArgs& g, bool pre) {
  const dim3 grid(S, rows), block(VT / S);
  if (mode == 0) launch_cl(bnd_kernel<VT, S, PF, 0>, grid, block, S, 0, g, pre);
  else if (mode == 1) launch_cl(bnd_kernel<VT, S, PF, 1>, grid, block, S, 0, g, pre);
  else launch_cl(bnd_kernel<VT, S, PF, 2>, grid, block, S, 0, g, pre);
}
}

using glue::BndArgs;
#define BF(t) reinterpret_cast<__nv_bfloat16*>((t).data_ptr())
#define FP(t) (t).data_ptr<float>()

void boundary(torch::Tensor s, torch::Tensor x, torch::Tensor al, torch::Tensor be, torch::Tensor wpost,
              torch::Tensor wpre, torch::Tensor so, torch::Tensor ho, torch::Tensor h32, int64_t mode, int64_t vt,
              int64_t S, bool pf, bool pre) {
  const BndArgs g{FP(s), BF(x), FP(al), FP(be), FP(wpost), FP(wpre), FP(so), BF(ho), FP(h32)};
  const int rows = (int)s.size(0), m = (int)mode;
  switch (vt * 32 + S * 2 + pf) {
    case 256 * 32 + 2: glue::bnd_launch<256, 1, false>(m, rows, g, pre); break;
    case 256 * 32 + 3: glue::bnd_launch<256, 1, true>(m, rows, g, pre); break;
    case 256 * 32 + 17: glue::bnd_launch<256, 8, true>(m, rows, g, pre); break;
    case 512 * 32 + 2: glue::bnd_launch<512, 1, false>(m, rows, g, pre); break;
    default: TORCH_CHECK(false, "boundary: unsupported (vt, S, pf)");
  }
}

void tail(torch::Tensor s, torch::Tensor u, torch::Tensor al, torch::Tensor be, torch::Tensor wpost, torch::Tensor so) {
  mfh::launch(glue::tail_kernel, dim3(s.size(0)), dim3(128), 0, true, (const float*)FP(s), (const __nv_bfloat16*)BF(u),
              (const float*)FP(al), (const float*)FP(be), (const float*)FP(wpost), FP(so));
}

void router32(torch::Tensor x, torch::Tensor w, torch::Tensor out, bool xe) {
  const int T = (int)x.size(0), E = (int)w.size(0), epw = E % 16 == 0 && E >= 128 ? 2 : 1;
  TORCH_CHECK(T >= 1 && T <= 8 && E % (8 * epw) == 0 && x.size(1) == glue::H && w.size(1) == glue::H, "router32 shape");
  TORCH_CHECK(((uintptr_t)w.data_ptr() | (uintptr_t)x.data_ptr()) % 16 == 0, "router32: 16-byte aligned x, w");
  const dim3 grid(8, E / (8 * epw)), block(256);
  const size_t smem = (8 * epw + 8) * 256 * 16;
  if (epw == 2) glue::launch_cl(glue::router_kernel<2>, grid, block, 8, smem, FP(x), FP(w), FP(out), T, E, xe);
  else glue::launch_cl(glue::router_kernel<1>, grid, block, 8, smem, FP(x), FP(w), FP(out), T, E, xe);
}

void route(torch::Tensor lg, torch::Tensor bias, torch::Tensor p, torch::Tensor wpe, torch::Tensor ids, torch::Tensor tw,
           torch::Tensor pn, bool early) {
  const int T = (int)lg.size(0), ls = (int)lg.stride(0), lp = (int)p.stride(0);
  auto k = early ? glue::route_kernel<true> : glue::route_kernel<false>;
  mfh::launch(k, dim3(T), dim3(128), 0, true, FP(lg), ls, FP(bias), (const __nv_bfloat16*)BF(p), lp, FP(wpe),
              ids.data_ptr<int>(), FP(tw), BF(pn));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("boundary", &boundary);
  m.def("tail", &tail);
  m.def("router32", &router32);
  m.def("route", &route);
}
