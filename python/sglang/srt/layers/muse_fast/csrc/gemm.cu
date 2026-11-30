






#include <unordered_map>
namespace mfg {



#define MFG_Q(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define MFG_F1 MFG_Q(0)
#define MFG_F2 MFG_F1, MFG_Q(4)
#define MFG_F3 MFG_F2, MFG_Q(8)
#define MFG_F4 MFG_F3, MFG_Q(12)
#define MFG_F5 MFG_F4, MFG_Q(16)
#define MFG_F6 MFG_F5, MFG_Q(20)
#define MFG_F7 MFG_F6, MFG_Q(24)
#define MFG_F8 MFG_F7, MFG_Q(28)
#define MFG_F9 MFG_F8, MFG_Q(32)
#define MFG_F10 MFG_F9, MFG_Q(36)
#define MFG_F11 MFG_F10, MFG_Q(40)
#define MFG_F12 MFG_F11, MFG_Q(44)
#define MFG_F13 MFG_F12, MFG_Q(48)
#define MFG_F14 MFG_F13, MFG_Q(52)
#define MFG_F15 MFG_F14, MFG_Q(56)
#define MFG_F16 MFG_F15, MFG_Q(60)
#define MFG_F17 MFG_F16, MFG_Q(64)
#define MFG_F18 MFG_F17, MFG_Q(68)
#define MFG_F19 MFG_F18, MFG_Q(72)
#define MFG_F20 MFG_F19, MFG_Q(76)
#define MFG_F21 MFG_F20, MFG_Q(80)
#define MFG_F22 MFG_F21, MFG_Q(84)
#define MFG_F23 MFG_F22, MFG_Q(88)
#define MFG_F24 MFG_F23, MFG_Q(92)
#define MFG_F25 MFG_F24, MFG_Q(96)
#define MFG_F26 MFG_F25, MFG_Q(100)
#define MFG_F27 MFG_F26, MFG_Q(104)
#define MFG_F28 MFG_F27, MFG_Q(108)
#define MFG_F29 MFG_F28, MFG_Q(112)
#define MFG_F30 MFG_F29, MFG_Q(116)
#define MFG_F31 MFG_F30, MFG_Q(120)
#define MFG_F32 MFG_F31, MFG_Q(124)
#define MFG_S1 "%2,%3,%4,%5"
#define MFG_S2 MFG_S1 ",%6,%7,%8,%9"
#define MFG_S3 MFG_S2 ",%10,%11,%12,%13"
#define MFG_S4 MFG_S3 ",%14,%15,%16,%17"
#define MFG_S5 MFG_S4 ",%18,%19,%20,%21"
#define MFG_S6 MFG_S5 ",%22,%23,%24,%25"
#define MFG_S7 MFG_S6 ",%26,%27,%28,%29"
#define MFG_S8 MFG_S7 ",%30,%31,%32,%33"
#define MFG_S9 MFG_S8 ",%34,%35,%36,%37"
#define MFG_S10 MFG_S9 ",%38,%39,%40,%41"
#define MFG_S11 MFG_S10 ",%42,%43,%44,%45"
#define MFG_S12 MFG_S11 ",%46,%47,%48,%49"
#define MFG_S13 MFG_S12 ",%50,%51,%52,%53"
#define MFG_S14 MFG_S13 ",%54,%55,%56,%57"
#define MFG_S15 MFG_S14 ",%58,%59,%60,%61"
#define MFG_S16 MFG_S15 ",%62,%63,%64,%65"
#define MFG_S17 MFG_S16 ",%66,%67,%68,%69"
#define MFG_S18 MFG_S17 ",%70,%71,%72,%73"
#define MFG_S19 MFG_S18 ",%74,%75,%76,%77"
#define MFG_S20 MFG_S19 ",%78,%79,%80,%81"
#define MFG_S21 MFG_S20 ",%82,%83,%84,%85"
#define MFG_S22 MFG_S21 ",%86,%87,%88,%89"
#define MFG_S23 MFG_S22 ",%90,%91,%92,%93"
#define MFG_S24 MFG_S23 ",%94,%95,%96,%97"
#define MFG_S25 MFG_S24 ",%98,%99,%100,%101"
#define MFG_S26 MFG_S25 ",%102,%103,%104,%105"
#define MFG_S27 MFG_S26 ",%106,%107,%108,%109"
#define MFG_S28 MFG_S27 ",%110,%111,%112,%113"
#define MFG_S29 MFG_S28 ",%114,%115,%116,%117"
#define MFG_S30 MFG_S29 ",%118,%119,%120,%121"
#define MFG_S31 MFG_S30 ",%122,%123,%124,%125"
#define MFG_S32 MFG_S31 ",%126,%127,%128,%129"

template <int U>
DEV void wgmma(float (&d)[4 * U], uint64_t a, uint64_t b);
#define MFG_WG(U, N)                                                                                         \
  template <>                                                                                              \
  DEV void wgmma<U>(float(&d)[4 * U], uint64_t a, uint64_t b) {                                            \
    asm volatile("{\n.reg .pred p;\n.reg .b32 o;\nmov.b32 o, 1;\nsetp.ne.b32 p, o, 0;\n"                   \
                 "wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" MFG_S##U "}, %0, %1, p, 1, 1, 0, 0;\n}\n" \
                 : "+l"(a), "+l"(b), MFG_F##U);                                                            \
  }

#define MFG_MTS(X) X(1, 8) X(2, 16) X(3, 24) X(4, 32) X(5, 40) X(6, 48) X(7, 56) X(8, 64) X(10, 80) X(12, 96) \
  X(14, 112) X(16, 128) X(18, 144) X(20, 160) X(22, 176) X(24, 192) X(26, 208) X(28, 224) X(30, 240) X(32, 256)
MFG_MTS(MFG_WG)

DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEV void bulk_s2c(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "r"(src), "r"(bytes), "r"(bar)
               : "memory");
}
DEV void sts128(uint32_t a, const float* v) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]));
}
DEV void mbar_wait_cluster(uint32_t a, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(a),
      "r"(parity)
      : "memory");
}
DEV float4 lds128(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
DEV void sts32(uint32_t a, float v) { asm volatile("st.shared.f32 [%0], %1;" ::"r"(a), "f"(v)); }
DEV void stsm_x2_trans(uint32_t a, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(a), "r"(r0), "r"(r1) : "memory");
}
DEV void tma_prefetch_2d(const CUtensorMap* tm, int c0, int c1) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(tm), "r"(c0), "r"(c1)
               : "memory");
}
DEV void tma_store_2d(const CUtensorMap* tm, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(tm), "r"(src),
               "r"(c0), "r"(c1)
               : "memory");
}

struct Prm {
  float* lg;
  int ldl, M, nbn, rp, rh, rl, kc, stages, main_bytes, nown;
  int pfc;
};
constexpr int WB = 8192, PITCH = 68;

template <int MT, int NWG>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
    gemm_kernel(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx,
                const __grid_constant__ CUtensorMap to, const Prm p) {
  constexpr int U = MT / 8, NJ = MT / 8, SB = NWG * WB + MT * 128;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (mf::smem_u32(smem_raw) + 1023) & ~1023u;
  const int S = p.stages, sk = gridDim.x, kz = blockIdx.x;
  const uint32_t recv = base + p.main_bytes;
  const uint32_t rbytes = sk > 1 ? (uint32_t)(NWG * (sk - 1) * p.nown * 2048) : 0u;
  const uint32_t full = recv + rbytes, empty = full + 8 * S, rbar = empty + 8 * S;
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int kc0 = kz * p.kc / sk, nkc = (kz + 1) * p.kc / sk - kc0;
  const int jlo = kz * NJ / sk, jhi = (kz + 1) * NJ / sk;
  if (threadIdx.x == 0) {
    mf::prefetch_tma(&tw);
    mf::prefetch_tma(&tx);
    mf::prefetch_tma(&to);
    for (int s = 0; s < S; ++s) {
      mf::mbar_init(full + 8 * s, 1);
      mf::mbar_init(empty + 8 * s, NWG);
    }
    mf::mbar_init(rbar, 1);
    mf::fence_barrier_init();
  }
  __syncthreads();
  if (sk > 1) {
    if (threadIdx.x == 0) mf::mbar_expect_tx(rbar, (uint32_t)(NWG * (sk - 1) * (jhi - jlo) * 2048));
    cluster_arrive_relaxed();
  }
  if (warp == NWG * 4) {
    if (lane == 0) {
      const uint64_t pw = mf::policy_evict_first(), px = mf::policy_evict_last();
      auto wrow = [&](int g, int h) {
        const int b = blockIdx.y * NWG + g;
        return b < p.nbn ? p.rp + 64 * b + 32 * h : (h ? p.rl : p.rh) + 32 * (b - p.nbn);
      };
      auto load_w = [&](int kc, uint32_t dst, uint32_t bar) {
#pragma unroll
        for (int g = 0; g < NWG; ++g)
#pragma unroll
          for (int h = 0; h < 2; ++h) mf::tma_load_2d_hint(dst + g * WB + 4096 * h, &tw, bar, kc * 64, wrow(g, h), pw);
      };
      const int pre = nkc < S ? nkc : S;
      for (int i = 0; i < pre; ++i) {
        mf::mbar_expect_tx(full + 8 * i, SB);
        load_w(kc0 + i, base + i * SB, full + 8 * i);
      }


      for (int i = pre; i < nkc && i < pre + p.pfc; ++i)
#pragma unroll
        for (int g = 0; g < NWG; ++g)
#pragma unroll
          for (int h = 0; h < 2; ++h) tma_prefetch_2d(&tw, (kc0 + i) * 64, wrow(g, h));
      mf::pdl_wait();
      mf::fence_proxy_async_global();
      mf::pdl_trigger();
      for (int i = 0; i < pre; ++i)
        mf::tma_load_2d_hint(base + i * SB + NWG * WB, &tx, full + 8 * i, (kc0 + i) * 64, blockIdx.z * MT, px);
      int s = pre == S ? 0 : pre;
      uint32_t ph = 0;
      for (int i = pre; i < nkc; ++i) {
        mf::mbar_wait(empty + 8 * s, ph);
        const uint32_t st = base + s * SB, fb = full + 8 * s;
        mf::mbar_expect_tx(fb, SB);
        load_w(kc0 + i, st, fb);
        mf::tma_load_2d_hint(st + NWG * WB, &tx, fb, (kc0 + i) * 64, blockIdx.z * MT, px);
        if (++s == S) s = 0, ph ^= 1;
      }
    }
    return;
  }

  const int g = __shfl_sync(0xffffffffu, (int)threadIdx.x / 128, 0);
  const int t = threadIdx.x & 127;
  float acc[4 * U];
#pragma unroll
  for (int i = 0; i < 4 * U; ++i) acc[i] = 0.f;
  {
    int s = 0, prev = 0;
    uint32_t ph = 0;
    for (int i = 0; i < nkc; ++i) {
      mf::mbar_wait(full + 8 * s, ph);
      const uint32_t sw = base + s * SB + g * WB, sx = base + s * SB + NWG * WB;
      mf::wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma<U>(acc, mf::desc_kmajor_sw128(sw + kk * 32), mf::desc_kmajor_sw128(sx + kk * 32));
      mf::wg_commit();
      mf::wg_wait<1>();
      if (i > 0 && t == 0) mf::mbar_arrive(empty + 8 * prev);
      prev = s;
      if (++s == S) s = 0, ph ^= 1;
    }
    mf::wg_wait<0>();
#pragma unroll
    for (int i = 0; i < 4 * U; ++i) asm volatile("" : "+f"(acc[i])::"memory");
  }
  mf::named_bar(1, NWG * 128);
  const int own = jhi - jlo;
  const uint32_t obytes = sk > 1 ? (uint32_t)((NJ - NJ / sk) * 2048) : 0u;
  if (sk > 1) {


    const uint32_t ob = base + g * obytes;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      if (j >= jlo && j < jhi) continue;
      sts128(ob + (uint32_t)(((j < jlo ? j : j - own) * 128 + t) * 16), &acc[4 * j]);
    }
    mf::fence_proxy_async_smem();
    cluster_wait();
    asm volatile("bar.sync %0, 128;" ::"r"(2 + g) : "memory");
    if (t == 0) {
      for (int d = 0; d < sk; ++d) {
        const int dlo = d * NJ / sk, dhi = (d + 1) * NJ / sk, q = (kz - d + sk) % sk - 1;
        if (d == kz || dhi == dlo) continue;
        bulk_s2c(mapa(recv + (uint32_t)((g * (sk - 1) + q) * p.nown * 2048), d),
                 ob + (uint32_t)((dlo < jlo ? dlo : dlo - own) * 2048), (uint32_t)((dhi - dlo) * 2048), mapa(rbar, d));
      }
    }
    mbar_wait_cluster(rbar, 0);
    __syncwarp();
    cluster_arrive();
    for (int q = 0; q < sk - 1; ++q) {
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        if (j < jlo || j >= jhi) continue;
        const float4 v = lds128(recv + (uint32_t)((((g * (sk - 1) + q) * p.nown + (j - jlo)) * 128 + t) * 16));
        acc[4 * j] += v.x, acc[4 * j + 1] += v.y, acc[4 * j + 2] += v.z, acc[4 * j + 3] += v.w;
      }
    }
  }


  const uint32_t stg = base + NWG * obytes + g * ((p.nown * 8 * PITCH * 4 + 1023) & ~1023);
  const int b = blockIdx.y * NWG + g, z0 = blockIdx.z * MT + 8 * jlo, w = t / 32;
  if (b < p.nbn) {
    const int tl = lane & 7, half = (lane >> 3) & 1;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      if (j < jlo || j >= jhi) continue;
      stsm_x2_trans(stg + (uint32_t)((8 * (j - jlo) + tl) * 128 + (((2 * w + half) ^ tl) << 4)),
                    mf::pack_bf16(acc[4 * j], acc[4 * j + 1]), mf::pack_bf16(acc[4 * j + 2], acc[4 * j + 3]));
    }
    mf::fence_proxy_async_smem();
    asm volatile("bar.sync %0, 128;" ::"r"(2 + g) : "memory");
    if (t == 0) {
      for (int j = 0; j < own && z0 + 8 * j < p.M; ++j) tma_store_2d(&to, stg + j * 1024, 64 * b, z0 + 8 * j);
      asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  } else {
    const int r = 16 * w + lane / 4, c = 2 * (lane & 3), rb = b - p.nbn;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      if (j < jlo || j >= jhi) continue;
      const uint32_t a = stg + (uint32_t)(((8 * (j - jlo) + c) * PITCH + r) * 4);
      sts32(a, acc[4 * j]);
      sts32(a + PITCH * 4, acc[4 * j + 1]);
      sts32(a + 32, acc[4 * j + 2]);
      sts32(a + PITCH * 4 + 32, acc[4 * j + 3]);
    }
    asm volatile("bar.sync %0, 128;" ::"r"(2 + g) : "memory");
    for (int e = t; e < own * 64; e += 128) {
      const int tl = e >> 3, c4 = e & 7, tok = z0 + tl;
      if (tok >= p.M) break;
      const float4 h = lds128(stg + (uint32_t)((tl * PITCH + 4 * c4) * 4));
      const float4 l = lds128(stg + (uint32_t)((tl * PITCH + 32 + 4 * c4) * 4));
      *reinterpret_cast<float4*>(p.lg + (size_t)tok * p.ldl + 32 * rb + 4 * c4) =
          make_float4(h.x + l.x, h.y + l.y, h.z + l.z, h.w + l.w);
    }
  }
  if (sk > 1) {
    __syncwarp();
    cluster_wait();
  }
}

template <int MT, int NWG>
const void* kfn() {
  return (const void*)gemm_kernel<MT, NWG>;
}
const void* pick(int mt, int nwg) {
#define MFG_PICK(U, N) \
  case N:              \
    return nwg == 1 ? kfn<N, 1>() : kfn<N, 2>();
  switch (mt) {
    MFG_MTS(MFG_PICK)
  }
  return nullptr;
}

struct Launch {
  const void* fn;
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[2];
  Prm p;
};

constexpr int SMEM_MAX = 227 * 1024;



Launch plan(int M, int K, int nbn, int nbr, int mt, int nwg, int sk, int tt, int stages) {
  Launch L;
  L.fn = pick(mt, nwg);
  TORCH_CHECK(L.fn, "muse gemm: no kernel for mt ", mt);
  const int nb = nbn + nbr, nj = mt / 8, kc = K / 64;
  TORCH_CHECK(nb % nwg == 0 && sk >= 1 && sk <= 8 && K % 64 == 0 && kc >= sk && M <= mt * tt && tt >= 1,
              "muse gemm: bad config");
  Prm& p = L.p;
  p.M = M, p.nbn = nbn, p.kc = kc, p.rp = 0, p.rh = 0, p.rl = 0, p.lg = nullptr, p.ldl = 0, p.pfc = 0;
  p.nown = (nj + sk - 1) / sk;
  const int sb = nwg * WB + mt * 128;
  const int stg = nwg * (((p.nown * 8 * PITCH * 4 + 1023) & ~1023) + (sk > 1 ? (nj - nj / sk) * 2048 : 0));
  const int rbytes = sk > 1 ? nwg * (sk - 1) * p.nown * 2048 : 0;
  int s = std::min(stages, (kc + sk - 1) / sk);
  auto bytes = [&](int st) { return 1024 + ((std::max(st * sb, stg) + 1023) / 1024) * 1024 + rbytes + 16 * st + 8; };
  while (s > 2 && bytes(s) > SMEM_MAX) --s;
  TORCH_CHECK(s >= 1 && bytes(s) <= SMEM_MAX, "muse gemm: config does not fit in smem");
  p.stages = s;
  p.main_bytes = ((std::max(s * sb, stg) + 1023) / 1024) * 1024;
  const size_t smem = bytes(s);
  L.cfg = {};
  L.cfg.gridDim = dim3(sk, nb / nwg, tt);
  L.cfg.blockDim = dim3(nwg * 128 + 32);
  L.cfg.dynamicSmemBytes = smem;
  L.cfg.stream = mfh::stream();
  L.attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  L.attr[0].val.programmaticStreamSerializationAllowed = 1;
  L.attr[1].id = cudaLaunchAttributeClusterDimension;
  L.attr[1].val.clusterDim.x = sk;
  L.attr[1].val.clusterDim.y = 1;
  L.attr[1].val.clusterDim.z = 1;
  L.cfg.attrs = L.attr;
  L.cfg.numAttrs = sk > 1 ? 2 : 1;
  static std::unordered_map<const void*, size_t> set;
  auto it = set.find(L.fn);
  if (it == set.end() || it->second < smem) {
    MF_CHECK(cudaFuncSetAttribute(L.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    set[L.fn] = smem;
  }
  return L;
}

void check_x(const torch::Tensor& x, const torch::Tensor& w) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "muse gemm: bf16");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1) && x.stride(1) == 1 && w.stride(1) == 1,
              "muse gemm: shapes");
  TORCH_CHECK(x.stride(0) % 8 == 0 && w.stride(0) % 8 == 0 && (uintptr_t)x.data_ptr() % 16 == 0 &&
                  (uintptr_t)w.data_ptr() % 16 == 0,
              "muse gemm: TMA alignment");
}

void check_out(const torch::Tensor& o, int M, int N) {
  TORCH_CHECK(o.scalar_type() == at::kBFloat16 && o.size(0) == M && o.size(1) == N && o.stride(1) == 1 &&
                  o.stride(0) % 8 == 0 && (uintptr_t)o.data_ptr() % 16 == 0,
              "muse gemm: out");
}

CUtensorMap map(const torch::Tensor& t, int box_rows, CUtensorMapSwizzle swz) {
  return mfh::tma_2d(t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.size(0), t.size(1), t.stride(0), box_rows, 64,
                     swz);
}

void run(Launch& L, const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor* out, int mt) {
  const CUtensorMap tw = map(w, 32, CU_TENSOR_MAP_SWIZZLE_128B), tx = map(x, mt, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap to = out ? map(*out, 8, CU_TENSOR_MAP_SWIZZLE_128B) : tw;
  void* args[4] = {(void*)&tw, (void*)&tx, (void*)&to, (void*)&L.p};
  MF_CHECK(cudaLaunchKernelExC(&L.cfg, L.fn, args));
}


void gemm(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t mt, int64_t nwg, int64_t sk, int64_t tt,
          int64_t stages, int64_t pfc) {
  check_x(x, w);
  const int M = x.size(0), N = w.size(0);
  TORCH_CHECK(N % 64 == 0, "muse gemm: N % 64");
  check_out(out, M, N);
  Launch L = plan(M, x.size(1), N / 64, 0, mt, nwg, sk, tt, stages);
  L.p.pfc = (int)pfc;
  run(L, x, w, &out, mt);
}


void pool_router(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor lg, int64_t np, int64_t nr,
                 int64_t rp, int64_t rh, int64_t rl, int64_t mt, int64_t nwg, int64_t sk, int64_t tt, int64_t stages) {
  check_x(x, w);
  const int M = x.size(0);
  TORCH_CHECK(np % 64 == 0 && nr % 32 == 0 && rp >= 0 && rh >= 0 && rl >= 0 && rp + np <= w.size(0) &&
                  rh + nr <= w.size(0) && rl + nr <= w.size(0),
              "muse pool_router: rows");
  if (np) check_out(out, M, np);
  TORCH_CHECK(lg.scalar_type() == at::kFloat && lg.size(0) == M && lg.size(1) == nr && lg.stride(1) == 1 &&
                  lg.stride(0) % 4 == 0 && (uintptr_t)lg.data_ptr() % 16 == 0,
              "muse pool_router: logits");
  Launch L = plan(M, x.size(1), np / 64, nr / 32, mt, nwg, sk, tt, stages);
  L.p.lg = lg.data_ptr<float>(), L.p.ldl = lg.stride(0), L.p.rp = rp, L.p.rh = rh, L.p.rl = rl;
  run(L, x, w, np ? &out : nullptr, mt);
}


std::vector<int64_t> occupancy(int64_t K, int64_t nb, int64_t mt, int64_t nwg, int64_t sk, int64_t stages) {
  Launch L = plan(1, K, nb, 0, mt, nwg, sk, 1, stages);
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, L.fn, &L.cfg) != cudaSuccess) {
    cudaGetLastError();
    n = 0;
  }
  return {n, L.p.stages};
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm", &mfg::gemm);
  m.def("pool_router", &mfg::pool_router);
  m.def("occupancy", &mfg::occupancy);
}
