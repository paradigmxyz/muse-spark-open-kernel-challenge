// Routed-expert MoE for NVFP4 weights and BF16 activations (W4A16) on SM90, with the post-expert RMSNorm
// and the weighted top-k sum. Adapted from okc-muse's muse_moe_w4a16 kernels (kernel-track problem).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <climits>
#include <type_traits>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// BF16 rounding of an FP32 value: the GEMM outputs SGLang's Marlin path stores in BF16 before SiLU / the norm
DEVI float bfr(float v) { return __bfloat162float(__float2bfloat16(v)); }
DEVI void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEVI void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

DEVI uint32_t and_or(uint32_t a, uint32_t c) {  // (a & 0x0FF00FF0) | c in one LOP3
  uint32_t d;
  asm("lop3.b32 %0, %1, 0x0FF00FF0, %2, 0xEA;\n" : "=r"(d) : "r"(a), "r"(c));
  return d;
}

// One 32-bit word = 8 E2M1 codes of an m16n8k16 A fragment, bit-permuted at prepare time so that
// the four bf16x2 registers take a few integer ops.
template <bool D8>
DEVI void dequant_word(uint32_t w, uint32_t s0, uint32_t s1, uint32_t* a) {
  const uint32_t M = 0x81C081C0u;
  uint32_t r0, r1, r2, r3;
  if constexpr (D8) {  // 8 ops: mask / rotate / rotate / masked multiply-spread (carry-free)
    r0 = w & M;
    { const uint32_t t = __funnelshift_l(w, w, 10); r1 = t & M; r2 = (t << 3) & M; }
    asm("mul.lo.u32 %0, %1, 0x4108;\n" : "=r"(r3) : "r"(w & 0x001B001Bu));
    r3 &= M;
  }
  a[0] = bmul2(r0, s0);
  a[1] = bmul2(r1, s1);
  a[2] = bmul2(r2, s0);
  a[3] = bmul2(r3, s1);
}

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_expect_only(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n"
      "}\n" :: "r"(bar), "r"(parity) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI void red_relaxed1(int* p) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" :: "l"(p) : "memory");
}
DEVI void red_relaxed_n(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI void red_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
DEVI int atom_add_acqrel_cta(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.cta.shared::cta.add.s32 %0, [%1], %2;\n" : "=r"(old) : "r"(smem_u32(p)), "r"(v) : "memory");
  return old;
}
DEVI int ld_acquire_cta(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
DEVI void st_release_cta(int* p, int v) {
  asm volatile("st.release.cta.shared::cta.b32 [%0], %1;\n" :: "r"(smem_u32(p)), "r"(v) : "memory");
}
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int G> DEVI void wgmma_rs(float (&d)[G][4], const uint32_t (&a)[4], uint64_t desc, int acc_in);
// One specialization per accumulator width the kernels use: G groups of 8 token columns (m64n<8G>k16).
// WG_ACC<G> lists the 4 * G accumulator operands and WG_REG<G> their operand numbers; A0..A3, D and P number the
// operands after them (4 * G ... 4 * G + 5): the A registers, the B descriptor and the accumulate flag.
#define WG_GRP(i) "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
#define WG_ACC1 WG_GRP(0)
#define WG_ACC2 WG_ACC1, WG_GRP(1)
#define WG_ACC3 WG_ACC2, WG_GRP(2)
#define WG_ACC4 WG_ACC3, WG_GRP(3)
#define WG_ACC5 WG_ACC4, WG_GRP(4)
#define WG_ACC6 WG_ACC5, WG_GRP(5)
#define WG_ACC7 WG_ACC6, WG_GRP(6)
#define WG_ACC8 WG_ACC7, WG_GRP(7)
#define WG_ACC9 WG_ACC8, WG_GRP(8)
#define WG_ACC10 WG_ACC9, WG_GRP(9)
#define WG_ACC11 WG_ACC10, WG_GRP(10)
#define WG_ACC12 WG_ACC11, WG_GRP(11)
#define WG_ACC13 WG_ACC12, WG_GRP(12)
#define WG_ACC14 WG_ACC13, WG_GRP(13)
#define WG_ACC15 WG_ACC14, WG_GRP(14)
#define WG_ACC16 WG_ACC15, WG_GRP(15)
#define WG_REG1 "%0,%1,%2,%3"
#define WG_REG2 WG_REG1 ",%4,%5,%6,%7"
#define WG_REG3 WG_REG2 ",%8,%9,%10,%11"
#define WG_REG4 WG_REG3 ",%12,%13,%14,%15"
#define WG_REG5 WG_REG4 ",%16,%17,%18,%19"
#define WG_REG6 WG_REG5 ",%20,%21,%22,%23"
#define WG_REG7 WG_REG6 ",%24,%25,%26,%27"
#define WG_REG8 WG_REG7 ",%28,%29,%30,%31"
#define WG_REG9 WG_REG8 ",%32,%33,%34,%35"
#define WG_REG10 WG_REG9 ",%36,%37,%38,%39"
#define WG_REG11 WG_REG10 ",%40,%41,%42,%43"
#define WG_REG12 WG_REG11 ",%44,%45,%46,%47"
#define WG_REG13 WG_REG12 ",%48,%49,%50,%51"
#define WG_REG14 WG_REG13 ",%52,%53,%54,%55"
#define WG_REG15 WG_REG14 ",%56,%57,%58,%59"
#define WG_REG16 WG_REG15 ",%60,%61,%62,%63"
#define WGMMA_RS(G, N, A0, A1, A2, A3, D, P) \
  template <> DEVI void wgmma_rs<G>(float (&d)[G][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) { \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #P ", 0;\n" \
                 "wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" WG_REG##G "}, " \
                 "{%" #A0 ",%" #A1 ",%" #A2 ",%" #A3 "}, %" #D ", p, 1, 1, 0;\n}\n" \
                 : WG_ACC##G : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in)); \
  }
WGMMA_RS(2, 16, 8, 9, 10, 11, 12, 13)
WGMMA_RS(3, 24, 12, 13, 14, 15, 16, 17)
WGMMA_RS(4, 32, 16, 17, 18, 19, 20, 21)
WGMMA_RS(5, 40, 20, 21, 22, 23, 24, 25)
WGMMA_RS(6, 48, 24, 25, 26, 27, 28, 29)
WGMMA_RS(7, 56, 28, 29, 30, 31, 32, 33)
WGMMA_RS(8, 64, 32, 33, 34, 35, 36, 37)
WGMMA_RS(10, 80, 40, 41, 42, 43, 44, 45)
WGMMA_RS(12, 96, 48, 49, 50, 51, 52, 53)
WGMMA_RS(14, 112, 56, 57, 58, 59, 60, 61)
WGMMA_RS(16, 128, 64, 65, 66, 67, 68, 69)
// SW128 K-major descriptor high bits: layout 1 (128B swizzle), 8-row group stride 4096 B, LBO 1 (unused)
constexpr uint64_t WG_DESC_HI = (1ull << 62) | ((uint64_t)(4096 >> 4) << 32) | (1ull << 16);
DEVI void consumer_bar() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }

constexpr int KDIM = 4096;
constexpr int NCW = 8;  // consumer warps
constexpr int NPRO = 1;  // weight stages issued before the previous kernel finishes (one keeps the start-up burst small)

struct RouteSmem {
  int cnt[32];
  int off[33];
  int ibase[33];
  int order[32];   // local experts by decreasing token count (heaviest work items first)
};

// Tokens per local expert and their exclusive prefix (every CTA computes the same thing).
// The pair list sorted by (expert, token) is implicit: pair q = off[e] + rank of the token among
// the tokens routed to e. The prep kernel writes q -> pair id (token*8+slot) to qpid.
// cbp (large M): [(M + 1) x 32] prefix route counts per local expert over tokens, row M = totals.
DEVI void count_routes(RouteSmem& rs, const int* __restrict__ ids, int M, int lstart, bool pad = false,
                       const int* __restrict__ cbp = nullptr) {
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 32) rs.cnt[tid] = cbp ? __ldcg(cbp + (size_t)M * 32 + tid) : 0;
  __syncthreads();
  // M * 8 ids, read 4 at a time (the ids tensor is a fresh contiguous int32 allocation)
  const uint4* ids4 = reinterpret_cast<const uint4*>(ids);
  for (int i = tid; i < (cbp ? 0 : M * 2); i += blockDim.x) {
    const uint4 v = ids4[i];
    const int e0 = (int)v.x - lstart, e1 = (int)v.y - lstart, e2 = (int)v.z - lstart, e3 = (int)v.w - lstart;
    if ((unsigned)e0 < 32u) atomicAdd(&rs.cnt[e0], 1);
    if ((unsigned)e1 < 32u) atomicAdd(&rs.cnt[e1], 1);
    if ((unsigned)e2 < 32u) atomicAdd(&rs.cnt[e2], 1);
    if ((unsigned)e3 < 32u) atomicAdd(&rs.cnt[e3], 1);
  }
  __syncthreads();
  if (tid < 32) {
    int v = rs.cnt[lane];
    if (pad) v = (v + 7) & ~7;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int t = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += t; }
    rs.off[lane + 1] = v;
    if (lane == 0) rs.off[0] = 0;
  }
  __syncthreads();
}

// Activation layout shared by GEMM inputs: [stage][q][KS] bf16 with the 16-byte chunks of each
// row XOR-swizzled by (q & 7), so one bulk copy per stage brings a chunk of consecutive pairs and
// ldmatrix stays conflict-free. Within each 32-wide K group the order is interleaved (_kperm4 in the Python module).
template <int KS, bool CAN = false>
DEVI size_t act_index(int q, int k, int PST) {
  const int s = k / KS, kk = k % KS;
  if constexpr (CAN)  // [stage][q/8][kk/64][q%8][64]: 8-row x 128 B SW128 atoms (wgmma K-major B)
    return ((size_t)s * PST + (q & ~7)) * KS + (kk >> 6) * 512 + (q & 7) * 64 + (((((kk >> 3) & 7) ^ (q & 7))) << 3) + (kk & 7);
  return ((size_t)s * PST + q) * KS + ((((kk >> 3) ^ (q & 7))) << 3) + (kk & 7);
}

struct Item { int e, T, cnt, pbase, pr; };

// x -> sorted/staged/swizzled copy per local pair (K-interleaved: out[2q+h] = in[16h+q] per 32
// group), q -> pair map, zero ssq. One block per token.
template <int KS, bool CAN = false, int PWK = 1>
__global__ void __launch_bounds__(128) moe_prep(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
                                                __nv_bfloat16* __restrict__ xg, int* __restrict__ qpid,
                                                float* __restrict__ ssq, int* __restrict__ wctr, int M, int lstart,
                                                const int* __restrict__ cbp, const __nv_bfloat16* __restrict__ prew, float pre_eps) {
  griddep_launch();
  const int t = blockIdx.x, gi = threadIdx.x;
  // A token with no route to this rank's (or this group's) experts stages nothing: skip its row.
  if (!__syncthreads_or(gi < 8 && (unsigned)(ids[t * 8 + gi] - lstart) < 32u)) {
    if (t == 0 && gi < 34) wctr[gi] = 0;
    return;
  }
  int cB0[4], cB1[4];  // logical columns of this thread's elements (pre-expert norm)
  // thread gi builds output chunks j = gi + 128 r: out[8j + 2m + h] = x[32 (j >> 2) + 16 h + 4 (j & 3) + m]
  const uint2* xr = reinterpret_cast<const uint2*>(x + (size_t)t * KDIM);
  uint2 lo[4], hi[4];
  {  // pair-shared scale blocks: element (t, h) of chunk j <- x[B(t >> 1) + 32 (t & 1) + 16 h]
    const unsigned short* xh = reinterpret_cast<const unsigned short*>(xr);
    constexpr int SW = KS / 64;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int j = gi + 128 * r;
      const int C = j >> 3, jj = j & 7;
      const int sg = C / SW, c = C % SW, st = c / PWK, kw = c % PWK;
      const int b8 = 8 * (st & 1) + 2 * jj;  // 8v + 4p + 2j + kh with jj = 4p + 2j + kh... (2*jj = 8p+4j+2kh) halved below
      const int bb = 8 * (st & 1) + (jj >> 2) * 4 + ((jj >> 1) & 1) * 2 + (jj & 1);
      const int B0 = 64 * (sg * SW + (st & ~1) * PWK + kw) + bb;
      const int B1 = 64 * (sg * SW + ((st & ~1) + 1) * PWK + kw) + bb;
      (void)b8;
      cB0[r] = B0; cB1[r] = B1;
      auto pk = [&](int a, int b) { return (uint32_t)xh[a] | ((uint32_t)xh[b] << 16); };
      lo[r] = make_uint2(pk(B0, B0 + 32), pk(B1, B1 + 32));
      hi[r] = make_uint2(pk(B0 + 16, B0 + 48), pk(B1 + 16, B1 + 48));
    }
  }
  if (prew != nullptr) {
    // Pre-expert RMSNorm of the token row, as torch's rms_norm computes it: FP32, out = bf16((x * rstd) * w).
    auto lo_f = [](uint32_t v) { return __uint_as_float(v << 16); };
    auto hi_f = [](uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); };
    float sq = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const uint32_t w4[4] = {lo[r].x, lo[r].y, hi[r].x, hi[r].y};
#pragma unroll
      for (int u = 0; u < 4; ++u) { const float a = lo_f(w4[u]), b = hi_f(w4[u]); sq = fmaf(a, a, sq); sq = fmaf(b, b, sq); }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    __shared__ float s_sq[4];
    if ((gi & 31) == 0) s_sq[gi >> 5] = sq;
    __syncthreads();
    const float rstd = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.f / (float)KDIM) + pre_eps);
    auto nrm = [&](uint32_t v, int ca, int cb) {
      const float a = (lo_f(v) * rstd) * __bfloat162float(prew[ca]), b = (hi_f(v) * rstd) * __bfloat162float(prew[cb]);
      __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
      return *reinterpret_cast<uint32_t*>(&h);
    };
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      lo[r] = make_uint2(nrm(lo[r].x, cB0[r], cB0[r] + 32), nrm(lo[r].y, cB1[r], cB1[r] + 32));
      hi[r] = make_uint2(nrm(hi[r].x, cB0[r] + 16, cB0[r] + 48), nrm(hi[r].y, cB1[r] + 16, cB1[r] + 48));
    }
  }
  __shared__ int cnt[32], cb[32], off[33], qs[8];
  if (gi < 32) {
    cnt[gi] = cbp ? cbp[(size_t)M * 32 + gi] : 0;
    cb[gi] = cbp ? cbp[(size_t)t * 32 + gi] : 0;
  }
  __syncthreads();
  const uint4* ids4 = reinterpret_cast<const uint4*>(ids);
  for (int i = gi; i < (cbp ? 0 : M * 2); i += 128) {
    const uint4 v = ids4[i];
    const bool before = i < t * 2;  // these 4 ids belong to earlier tokens
    const int ev[4] = {(int)v.x - lstart, (int)v.y - lstart, (int)v.z - lstart, (int)v.w - lstart};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if ((unsigned)ev[u] < 32u) {
        atomicAdd(&cnt[ev[u]], 1);
        if (before) atomicAdd(&cb[ev[u]], 1);
      }
    }
  }
  __syncthreads();
  if (gi < 32) {
    int v = cnt[gi];
    if (CAN) v = (v + 7) & ~7;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int u = __shfl_up_sync(0xffffffffu, v, o); if (gi >= o) v += u; }
    off[gi + 1] = v;
    if (gi == 0) off[0] = 0;
  }
  __syncthreads();
  if (gi < 8) {
    int e = ids[t * 8 + gi] - lstart;
    int q = -1;
    if ((unsigned)e < 32u) { q = off[e] + cb[e]; qpid[q] = t * 8 + gi; ssq[t * 8 + gi] = 0.f; }
    qs[gi] = q;
  }
  __syncthreads();
  uint4 o[4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
    o[r] = make_uint4(__byte_perm(lo[r].x, hi[r].x, 0x5410), __byte_perm(lo[r].x, hi[r].x, 0x7632),
                      __byte_perm(lo[r].y, hi[r].y, 0x5410), __byte_perm(lo[r].y, hi[r].y, 0x7632));
  const int PST = M * 8 + (CAN ? 224 : 0);
  for (int s = 0; s < 8; ++s) {
    const int q = qs[s];
    if (q < 0) continue;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      uint4* dst = reinterpret_cast<uint4*>(xg + act_index<KS, CAN>(q, 8 * (gi + 128 * r), PST));
      *dst = o[r];
    }
  }
  // Only local routes' sums of squares are zeroed (above): the combine reads no other, and a second GEMM group
  // over the same buffers keeps the first group's.
  if (t == 0 && gi < 34) wctr[gi] = 0;
}

// Where a GEMM2 (template argument RP) writes the output row of route p (token * 8 + slot): row p of this rank's
// y, or, for a row-sharded batch of crows token rows per rank, the y of the rank that sums the token (y[rank],
// mapped here) at (the token's row in that rank's block) * 8 + slot: the cross-rank transfer runs under the GEMM.
struct RoutePush { uint64_t y[8]; int crows; };
struct NoPush {};
// A GEMM2 epilogue keeps one route code per token of its item, resolved once per token (the division by crows is
// not repeated per stored fragment): the pair id itself, or with the push the destination rank (bits 28..30) and
// the row inside that rank's block (crows * 8 <= 2^28 rows).
DEVI int route_code(const NoPush&, int p) { return p; }
DEVI int route_code(const RoutePush& rp, int p) {
  const int t = p >> 3, d = t / rp.crows;
  return (d << 28) | ((t - d * rp.crows) * 8 + (p & 7));
}
DEVI int route_pair(const NoPush&, int c) { return c; }
DEVI int route_pair(const RoutePush& rp, int c) { return (c >> 28) * (rp.crows * 8) + (c & 0x0FFFFFFF); }
DEVI __nv_bfloat16* route_row(__nv_bfloat16* y, const NoPush&, int c) { return y + (size_t)c * KDIM; }
DEVI __nv_bfloat16* route_row(__nv_bfloat16* y, const RoutePush& rp, int c) {
  return reinterpret_cast<__nv_bfloat16*>(rp.y[c >> 28]) + (size_t)(c & 0x0FFFFFFF) * KDIM;
}

// MODE 1: X = staged x (act_index<KS>), W = W13 tiles (each m-tile: 8 gate + 8 up rows),
//         out = staged inter (act_index<KSO>, the next GEMM's stage width).
// MODE 2: X = staged inter, W = W2 tiles, out = y fp32 [M*8, 4096] (by pair id) and ssq.
// A stage = STEPS sub-steps; in sub-step st, warp (mt, kw) handles 64-wide k chunk st*WK + kw.
template <int MODE, int WM, int WK, int NT, int S, int STEPS, int KSO, int WKO = 1, int CMPA = 0, int XF = 0,
          typename RP = NoPush>
__global__ void __launch_bounds__((MODE == 1 && NT >= 64) ? 320 : 288, (NT == 8) ? (S == 3 ? 2 : 3) : (NT == 32 ? (MODE == 1 ? 3 : 2) : (NT == 64 ? 2 : (NT == 128 ? 1 : 0)))) moe_gemm(
    const uint8_t* __restrict__ wq, const float* __restrict__ gsc,
    const __nv_bfloat16* __restrict__ X, const int* __restrict__ ids, const int* __restrict__ qpid,
    int M, int lstart,
    __nv_bfloat16* __restrict__ out_inter, __nv_bfloat16* __restrict__ out_y, float* __restrict__ ssq,
    const float* __restrict__ normw1, int* __restrict__ wctr, int dep_tiles, const int* __restrict__ cbp, RP rp) {
  static_assert(WM * WK == NCW, "8 consumer warps");
  constexpr int KS = STEPS * WK * 64;            // k per stage
  constexpr int NSTG = KDIM / KS;                // stages per item
  constexpr int ROWS = WM * 16;                  // weight rows per tile
  constexpr int OUTC = (MODE == 1) ? ROWS / 2 : ROWS;
  constexpr int TILES = 4096 / OUTC;
  constexpr bool CMP = CMPA && !(NT == 8 && S == 3);  // 5-bit scale stream after the codes
  constexpr bool GVC = CMPA && (NT == 8 && S == 3);               // same for the GEMV kernels
  constexpr int SUB = (CMP || GVC) ? NCW * 512 : NCW * 576;  // bytes per sub-step: codes 4096 | scales 512
  constexpr int SCW = (STEPS / 4) * 176;           // CMP: scale bytes per warp per stage
  constexpr int WB = (CMP || GVC) ? STEPS * SUB + NCW * SCW : STEPS * SUB;
  constexpr int XROWB = KS * 2;                  // activation bytes per row per stage
  constexpr int WBS = (NT >= 32) ? ((WB + 1023) & ~1023) : WB;  // smem weight region (X tile 1024-aligned)
  constexpr int ST = WBS + NT * XROWB;
  constexpr int NG = NT / 8;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr bool CAN = (NT >= 32);  // canonical (wgmma) activation layout, 1024-aligned stage ring
  uint8_t* const smem = smem_raw + (CAN ? ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u) : 0u);  // keeps the shared address space
  __shared__ RouteSmem rs;
  __shared__ __align__(8) uint64_t bars[2 * S];
  __shared__ __align__(8) uint64_t wbars[2];
  constexpr bool EARLY = NT >= 16 || (MODE == 2 && (XF & 1));  // GEMM2 starts per expert as soon as its GEMM1 items are done
  constexpr bool MT2K = (NT == 64 && MODE == 1) && WM == 8 && WK == 1 && S == 2 && !(NT == 8 && S == 3);  // pair items: 2 tiles, <=8 tokens
  __shared__ int s_item[S];
  __shared__ uint4 s_dec[S];   // decoded item of the slot's first stage (e, T, cnt, pbase)
  __shared__ float s_gs[32];   // global scales of the local experts (x 2^22)
  __shared__ int s_fin, s_fe[16], s_pend, s_nit;  // GEMM1 items finished by this CTA and their experts
  __shared__ int s_qp[(MODE == 2 && WK == 1 && NT >= 64) ? 256 : 1];  // GEMM2: pair ids of the item (by parity)
  __shared__ int s_done[2];   // warps finished with the current item (by item parity)   // work item whose first stage sits in this slot (-1: no more work)
  const int PST = M * 8 + (CAN ? 224 : 0);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr bool OV = (NT == 8 && S == 3) || NT == 16;
  constexpr bool GV = (NT == 8 && S == 3);
  constexpr bool PDQ = GV && MODE == 2;
  uint32_t k16 = 16u + (blockDim.x >> 12);
  uint32_t c7 = 0x70007000u + (blockDim.x >> 12);
  if constexpr (OV) asm volatile("" : "+r"(k16), "+r"(c7));
  if (tid == 0 && !(MODE == 1 && NT >= 16)) griddep_launch();
  const float gs_r = ((NT >= 16 || (MODE == 2 && (XF & 1))) && tid < 32) ? gsc[tid] : 0.f;
  const uint32_t bar0 = smem_u32(bars);
  bool spec = false;  // first weight stage already issued (producer thread only)
  if (tid == NCW * 32) {
    for (int i = 0; i < S; ++i) { mbar_init(bar0 + 8 * i, 1); mbar_init(bar0 + 8 * (S + i), NCW); }
    s_done[0] = 0; s_done[1] = 0; s_fin = 0; s_pend = 0; s_nit = 0;
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (NT == 8) {
      if (M == 1) {
        // one token: every local expert has count 1, so the item order is expert index order
        const uint4* ids4 = reinterpret_cast<const uint4*>(ids);
        const uint4 v0 = ids4[0], v1 = ids4[1];
        const int ev[8] = {(int)v0.x, (int)v0.y, (int)v0.z, (int)v0.w, (int)v1.x, (int)v1.y, (int)v1.z, (int)v1.w};
        uint32_t mask = 0;
#pragma unroll
        for (int u = 0; u < 8; ++u) { const int e = ev[u] - lstart; if ((unsigned)e < 32u) mask |= 1u << e; }
        const int p = (int)blockIdx.x / TILES;
        if (p < __popc(mask)) {
          for (int r = 0; r < p; ++r) mask &= mask - 1;
          const int e = __ffs(mask) - 1, T = (int)blockIdx.x % TILES;
          constexpr int NSP = (MODE == 1) ? 1 : ((NT == 8 && S == 3) ? 2 : S);  // GEMM2 prologue fills the whole ring
#pragma unroll
          for (int jj = 0; jj < NSP; ++jj) {
            const uint32_t wbj = PDQ ? (smem_u32(wbars) + 8 * jj) : (bar0 + 8 * jj);
            mbar_expect_only(wbj, WB);
            bulk_g2s_h(smem_u32(smem) + jj * ST, wq + (((size_t)e * TILES + T) * NSTG + jj) * WB, WB, wbj, pol_evict_first());
          }
          spec = true;
        }
      }
    }
  }

  count_routes(rs, ids, M, lstart, CAN, cbp);
  if (tid < 32) {
    const int c = rs.cnt[tid];
    int rank = 0;
#pragma unroll
    for (int o = 0; o < 32; ++o) {
      const int co = __shfl_sync(0xffffffffu, c, o);
      rank += (co > c) || (co == c && o < tid);
    }
    {
      const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
      int pos = rank;
      if (NT >= 32 && rank < nz) pos = (rank < (nz + 1) / 2) ? 2 * rank : 2 * (nz - 1 - rank) + 1;
      rs.order[pos] = tid;
    }
    __syncwarp();
    const int ce = rs.cnt[rs.order[tid]];
    int v = (MT2K && ce > 0 && ce <= 16) ? TILES / 2 : ((ce + NT - 1) / NT) * TILES;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int t = __shfl_up_sync(0xffffffffu, v, o); if (tid >= o) v += t; }
    rs.ibase[tid + 1] = v;
    if (tid == 0) rs.ibase[0] = 0;
  }
  if ((NT >= 16 || (MODE == 2 && (XF & 1))) && tid < 32) s_gs[tid] = gs_r * 4194304.f;
  __syncthreads();
  const int total = rs.ibase[32];
  static_assert(NSTG >= S, "an item spans at least S stages");

  // work items: the first one per CTA is static (blockIdx.x), the rest come from an atomic
  // counter (zeroed by the prep kernel) so faster CTAs take more items
  int phint = 0;
  auto decode = [&](int it) {
    Item r;
    int p = phint;
    while (rs.ibase[p + 1] <= it) ++p;
    phint = p;
    const int e = rs.order[p];
    const int loc = it - rs.ibase[p];
    const int cnt_e = rs.cnt[e];
    r.pr = 0;
    if constexpr (MT2K) if (cnt_e <= 16) { r.e = e; r.T = 2 * loc; r.cnt = cnt_e; r.pbase = rs.off[e]; r.pr = 1; return r; }
    const int nch = (cnt_e + NT - 1) / NT;
    const int ch = loc % nch;
    r.e = e; r.T = loc / nch; r.cnt = min(NT, cnt_e - ch * NT); r.pbase = rs.off[e] + ch * NT;
    return r;
  };
  const uint32_t sbase = smem_u32(smem);
  constexpr bool PW9 = MODE == 1 && EARLY && NT >= 64;  // 10th warp publishes GEMM1 items

  if (warp == NCW) {
    // ---------------- producer (one thread) ----------------
    if (lane == 0) {
      int it = blockIdx.x;
      // prologue: weights of the first S stages do not depend on the previous kernel
      int npro = 0;
      if (it < total) {
        const Item ci = decode(it);
        s_item[0] = it;
        s_dec[0] = make_uint4(ci.e, ci.T, (MT2K ? (ci.cnt | (ci.pr << 16)) : ci.cnt), ci.pbase);
        constexpr int NP = (MODE == 1) ? ((NT == 8 && S == 3) ? 1 : NPRO) : ((NT == 8 && S == 3) ? 2 : S);
        npro = NP;
        for (int j = 0; j < NP; ++j) {
          const uint32_t fb = bar0 + 8 * j;
          if ((j == 0 || MODE == 2) && spec) { mbar_expect_tx(fb, (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt) * XROWB); continue; }  // weights already in flight
          mbar_expect_tx(fb, (ci.pr ? 2 * WB : WB) + (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt) * XROWB);
          bulk_g2s_h(sbase + j * ST, wq + (((size_t)ci.e * TILES + ci.T) * NSTG + j) * WB, WB, fb, pol_evict_first());
          if (MT2K && ci.pr) bulk_g2s_h(sbase + j * ST + WBS, wq + (((size_t)ci.e * TILES + ci.T + 1) * NSTG + j) * WB, WB, fb, pol_evict_first());
        }
      }
      if constexpr (MODE == 1 || !EARLY) griddep_wait();
      int* done1 = wctr + (MODE == 1 ? 2 : 1);  // per-expert count of finished GEMM1 items
      constexpr bool PUB = MODE == 1 && EARLY && NT == 16;
      int pub = 0, nit = 0;
      auto publish = [&]() {
        if constexpr (PUB) {
          const int fin = ld_acquire_cta(&s_fin);
          if (pub < fin) {
            fence_proxy_async();
            while (pub < fin) { red_release(done1 + s_fe[pub & 15], 1); ++pub; }
          }
        }
      };
      int j = 0;
      while (true) {
        if (it >= total) {
          const int slot = j % S;
          if (j >= S) mbar_wait(bar0 + 8 * (S + slot), ((j / S) & 1) ^ 1);
          s_item[slot] = -1;
          mbar_arrive(bar0 + 8 * slot);
          if constexpr (PUB) while (pub < nit) { publish(); if (pub < nit) __nanosleep(32); }
          if constexpr (PW9) { s_nit = nit; st_release_cta(&s_pend, 1); }
          break;
        }
        const Item ci = decode(it);
        ++nit;
        for (int st = 0; st < NSTG; ++st, ++j) {
          const int slot = j % S;
          const uint32_t fb = bar0 + 8 * slot;
          publish();
          if (j >= npro) {
            if (j >= S) { mbar_wait(bar0 + 8 * (S + slot), ((j / S) & 1) ^ 1); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }  // consumers' generic reads before the async-proxy refill
            if (st == 0) { s_item[slot] = it; s_dec[slot] = make_uint4(ci.e, ci.T, (MT2K ? (ci.cnt | (ci.pr << 16)) : ci.cnt), ci.pbase); }
            mbar_expect_tx(fb, (ci.pr ? 2 * WB : WB) + (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt) * XROWB);
            bulk_g2s_h(sbase + slot * ST, wq + (((size_t)ci.e * TILES + ci.T) * NSTG + st) * WB, WB, fb, pol_evict_first());
            if (MT2K && ci.pr) bulk_g2s_h(sbase + slot * ST + WBS, wq + (((size_t)ci.e * TILES + ci.T + 1) * NSTG + st) * WB, WB, fb, pol_evict_first());
          }
          if constexpr (MODE == 2 && EARLY) {
            if (st == 0) {  // the expert's intermediate must be complete before its first X copy
              const int n1t = (dep_tiles >> 16) ? (dep_tiles >> 16) : NT;
              const int tgt = (dep_tiles & 0xFFFF) * ((rs.cnt[ci.e] + n1t - 1) / n1t);
              while (ld_acquire(done1 + ci.e) < tgt) __nanosleep(64);
              fence_proxy_async();
            }
          }
          bulk_g2s(sbase + slot * ST + WBS + ((MT2K && ci.pr) ? WBS : 0), X + ((size_t)st * PST + ci.pbase) * KS, (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt) * XROWB, fb);
        }
        it = atomicAdd(wctr, 1) + (int)gridDim.x;
      }
    }
    return;
  }
  if (warp == NCW + 1) {  // ---------------- publisher (NT64 GEMM1) ----------------
    if constexpr (PW9) {
      if (lane == 0) {
        int* done1 = wctr + 2;
        int pub = 0;
        while (true) {
          const int fin = ld_acquire_cta(&s_fin);
          if (pub < fin) {
            fence_proxy_async();
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
            while (pub < fin) { const int fv = s_fe[pub & 15]; if (fv >> 8) red_relaxed_n(done1 + (fv & 255), 1 + (fv >> 8)); else red_relaxed1(done1 + fv); ++pub; }
          } else {
            if (ld_acquire_cta(&s_pend) && pub >= *(volatile int*)&s_nit) break;
            __nanosleep(64);
          }
        }
      }
    }
    return;
  }

  // ---------------- consumers ----------------
  if constexpr (MODE == 1 || !EARLY) griddep_wait();
  if constexpr (MODE == 1 && EARLY) { if (tid == 0) griddep_launch(); }  // prep (counter zeroing) is done
  int nitem = 0;
  const int g = lane >> 2, t4 = lane & 3;
  const int mt = warp % WM, kw = warp / WM;
  const int mi = lane >> 3, rr = lane & 7;
  uint32_t q_off = warp * 512 + lane * 16;
  uint32_t s_off = 4096 + warp * 64 + g * 8;
  uint32_t s_off1 = s_off + (lane & 1) * 4 + ((lane & 3) >> 1) * SUB;  // pair-shared scale word of this lane
  if constexpr (OV) asm volatile("" : "+r"(q_off), "+r"(s_off), "+r"(s_off1));
  const int m0 = (mi >> 1) * 2 + (mi & 1);
  int j = 0;
  [[maybe_unused]] int qpar = 0;  // GEMM2 pair-id buffer of the current item
  while (true) {
    {
      const int slot = j % S;
      mbar_wait(bar0 + 8 * slot, (j / S) & 1);
    }
    const int itx = s_item[j % S];
    if (itx < 0) break;
    Item ci;
    int prq = 0;
    { const uint4 dd = s_dec[j % S]; ci.e = (int)dd.x; ci.T = (int)dd.y; ci.cnt = MT2K ? (int)(dd.z & 0xFFFFu) : (int)dd.z; ci.pbase = (int)dd.w; if constexpr (MT2K) prq = (int)(dd.z >> 16); }
    const int key = (ci.pbase + rr) & 7;
    uint32_t x_off = CAN ? (WBS + rr * 128 + kw * 1024 + ((m0 ^ key) << 4)) : (WBS + rr * XROWB + kw * 128 + ((m0 ^ key) << 4));
    uint32_t x_off2 = (((m0 + 4) ^ key) - (m0 ^ key)) * 16;
    if (MT2K && prq) x_off += WBS;
    float acc2[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if constexpr (OV) asm volatile("" : "+r"(x_off), "+r"(x_off2));
    const int ngr = (ci.cnt + 7) >> 3;
    float acc[NG][4];
#pragma unroll
    for (int i = 0; i < NG; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    // epilogue scale factors, read before the main loop to hide their latency
    float scl = (NT >= 16 || (MODE == 2 && (XF & 1))) ? s_gs[ci.e] : gsc[ci.e];
    float nw0 = 0.f, nw1 = 0.f;
    if constexpr (MODE == 2 && WK == 1 && NT != 32) {
      const int r0 = ci.T * ROWS + mt * 16 + g;
      nw0 = normw1[r0]; nw1 = normw1[r0 + 8];
    }
    if constexpr (MODE == 2 && WK == 1 && NT >= 64) {
      if (tid < ci.cnt) s_qp[qpar * 128 + tid] = route_code(rp, qpid[ci.pbase + tid]);  // read by the epilogue after consumer_bar
    }
    // main loop, specialized on the number of 8-token groups that hold valid tokens
    auto mainloop = [&](auto ngr_c) {
      constexpr int NGR = decltype(ngr_c)::value;
      // independent accumulator sets (A register i -> set i*NS/4): shorter dependent mma chains
      constexpr int NS = (NT == 32 && MODE == 1) ? 2 : ((NGR == 1) ? ((NT == 8 && MODE == 1) ? 4 : 2) : ((NGR == 2 || (NGR == 3 && NT == 32)) ? 2 : 1));
      if constexpr ((NT >= 64 || (NT == 32 && S == 2)) && WM == 8 && WK == 1 && NGR >= (NT == 32 ? 2 : 3)) {
        float (&d)[NGR][4] = *reinterpret_cast<float (*)[NGR][4]>(&acc[0][0]);
        static_assert(NGR < 0 || (S == 2 && NSTG % 2 == 0), "slot = stage parity");
        uint32_t ph_h = (uint32_t)(j / S) & 1u;  // both stages of an s2 iteration share the ring phase
        for (int s2 = 0; s2 < NSTG; s2 += 2, ph_h ^= 1u)
#pragma unroll
        for (int u = 0; u < 2; ++u, ++j) {
          const int slot = u;  // every item spans an even number of stages, so items start on slot 0
          mbar_wait(bar0 + 8 * slot, ph_h);
          const uint8_t* sp = smem + slot * ST;
          const int s = s2 + u;
          const uint64_t dbase = WG_DESC_HI | (uint64_t)(((sbase + slot * ST + WBS) >> 4) & 0x3FFFu);
          constexpr int PB = (MODE == 2) ? 2 : 1;
          uint32_t sa0 = 0u, sb0 = 0u;
          if constexpr (NT >= 128 && !CMP) {
            auto deq = [&](const int st0, uint32_t (&a)[PB][4][4]) {
#pragma unroll
              for (int p = 0; p < PB; ++p) {
                const int st = st0 + p;
                const uint4 q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
                if ((st & 1) == 0) {
                  const uint32_t scw = *reinterpret_cast<const uint32_t*>(sp + st * SUB + s_off1);
                  sa0 = and_or(scw, c7); sb0 = and_or(__funnelshift_l(scw, scw, 8), c7);
                }
                dequant_word<true>(q.x, sa0, sb0, a[p][0]);
                dequant_word<true>(q.y, sa0, sb0, a[p][1]);
                dequant_word<true>(q.z, sa0, sb0, a[p][2]);
                dequant_word<true>(q.w, sa0, sb0, a[p][3]);
              }
            };
            auto issue = [&](const int st0, const uint32_t (&a)[PB][4][4]) {
              const int ain = (s | st0) != 0;
              wg_fence();
#pragma unroll
              for (int p = 0; p < PB; ++p)
#pragma unroll
                for (int i = 0; i < 4; ++i) wgmma_rs<NGR>(d, a[p][i], dbase + (uint64_t)((st0 + p) * 64 + i * 2), (p | i) ? 1 : ain);
              wg_commit();
            };
            uint32_t a0[PB][4][4], a1[PB][4][4];
            deq(0, a0);
#pragma unroll
            for (int st0 = 0; st0 < STEPS; st0 += 2 * PB) {
              issue(st0, a0);
              deq(st0 + PB, a1);
              wg_wait<0>();
              issue(st0 + PB, a1);
              if (st0 + 2 * PB < STEPS) deq(st0 + 2 * PB, a0);
              wg_wait<0>();
            }
          } else
#pragma unroll
          for (int st0 = 0; st0 < STEPS; st0 += PB) {
            uint32_t a[PB][4][4];
#pragma unroll
            for (int p = 0; p < PB; ++p) {
              const int st = st0 + p;
              const uint4 q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
              if ((st & 1) == 0) {
                const uint32_t scw = *reinterpret_cast<const uint32_t*>(sp + st * SUB + s_off1);
                sa0 = and_or(scw, c7); sb0 = and_or(__funnelshift_l(scw, scw, 8), c7);
              }
              dequant_word<true>(q.x, sa0, sb0, a[p][0]);
              dequant_word<true>(q.y, sa0, sb0, a[p][1]);
              dequant_word<true>(q.z, sa0, sb0, a[p][2]);
              dequant_word<true>(q.w, sa0, sb0, a[p][3]);
            }
            const int ain = (s | st0) != 0;
            wg_fence();
#pragma unroll
            for (int p = 0; p < PB; ++p)
#pragma unroll
              for (int i = 0; i < 4; ++i) wgmma_rs<NGR>(d, a[p][i], dbase + (uint64_t)((st0 + p) * 64 + i * 2), (p | i) ? 1 : ain);
            wg_commit();
            wg_wait<0>();
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
        }
        return;
      }
      float ax[NS][NGR][4];
#pragma unroll
      for (int u = 0; u < NS; ++u)
#pragma unroll
        for (int i = 0; i < NGR; ++i) { ax[u][i][0] = ax[u][i][1] = ax[u][i][2] = ax[u][i][3] = 0.f; }
      int slot_i = j % S;
      uint32_t ph_i = (uint32_t)(j / S) & 1u;
      constexpr bool LU = (S == 2 && NSTG % 2 == 0 && !OV);
      uint32_t ph_l = ph_i;  // LU: both stages of an s2 iteration share the ring phase
      for (int s2 = 0; s2 < NSTG; s2 += (LU ? 2 : 1), ph_l ^= (LU ? 1u : 0u))
#pragma unroll
      for (int u = 0; u < (LU ? 2 : 1); ++u, ++j) {
        const int slot = LU ? u : (OV ? slot_i : j % S);
        mbar_wait(bar0 + 8 * slot, LU ? ph_l : (OV ? ph_i : ((j / S) & 1)));
        const uint8_t* sp = smem + slot * ST;
        const uint32_t xs = sbase + slot * ST + x_off;
        uint32_t sa0 = 0u, sb0 = 0u;
#pragma unroll
        for (int st = 0; st < STEPS; ++st) {
          const uint4 q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
          if ((st & 1) == 0) {
            const uint32_t scw = *reinterpret_cast<const uint32_t*>(sp + st * SUB + s_off1);
            if constexpr (WM == 8 || NT == 8) {  // rotated scale word layout (see _place_scales)
              sa0 = and_or(scw, c7); sb0 = and_or(__funnelshift_l(scw, scw, 8), c7);
            }
          }
          uint32_t a[4][4];
          dequant_word<true>(q.x, sa0, sb0, a[0]);
          dequant_word<true>(q.y, sa0, sb0, a[1]);
          dequant_word<true>(q.z, sa0, sb0, a[2]);
          dequant_word<true>(q.w, sa0, sb0, a[3]);
          const uint32_t xst = xs + st * WK * (CAN ? 1024 : 128);
          // two k-halves: B fragments of all token groups for one half, then its mmas
#pragma unroll
          if constexpr (NGR <= 4) {
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            uint32_t b[NGR][4];
#pragma unroll
            for (int ng = 0; ng < NGR; ++ng)
              ldsm_x4(xst + ng * 8 * XROWB + (hf ? x_off2 : 0u), b[ng][0], b[ng][1], b[ng][2], b[ng][3]);
#pragma unroll
            for (int i = 2 * hf; i < 2 * hf + 2; ++i)
#pragma unroll
              for (int ng = 0; ng < NGR; ++ng)
                mma_bf16(ax[i * NS / 4][ng], a[i], b[ng][(i & 1) * 2], b[ng][(i & 1) * 2 + 1]);
          }
          } else {
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            constexpr int GC = (NGR > 4) ? (NGR + 1) / 2 : NGR;  // token groups per B-fragment batch
#pragma unroll
            for (int g0 = 0; g0 < NGR; g0 += GC) {
              uint32_t b[GC][4];
#pragma unroll
              for (int u = 0; u < GC; ++u)
                if (g0 + u < NGR)
                  ldsm_x4(xst + (g0 + u) * 8 * XROWB + (hf ? x_off2 : 0u), b[u][0], b[u][1], b[u][2], b[u][3]);
#pragma unroll
              for (int i = 2 * hf; i < 2 * hf + 2; ++i)
#pragma unroll
                for (int u = 0; u < GC; ++u)
                  if (g0 + u < NGR)
                    mma_bf16(ax[i * NS / 4][g0 + u], a[i], b[u][(i & 1) * 2], b[u][(i & 1) * 2 + 1]);
            }
          }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
        if constexpr (OV) { if (++slot_i == S) { slot_i = 0; ph_i ^= 1u; } }
      }
#pragma unroll
      for (int ng = 0; ng < NGR; ++ng)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float v = ax[0][ng][i];
#pragma unroll
          for (int u = 1; u < NS; ++u) v += ax[u][ng][i];
          acc[ng][i] = v;
        }
    };
    auto mainloop_pair = [&](auto ngr_c) {
      constexpr int NGR = decltype(ngr_c)::value;
      if constexpr (MT2K) {
        float ax[NGR][4], bx[NGR][4];
#pragma unroll
        for (int u = 0; u < NGR; ++u)
#pragma unroll
          for (int i = 0; i < 4; ++i) { ax[u][i] = 0.f; bx[u][i] = 0.f; }
        uint32_t ph_l = (uint32_t)(j / S) & 1u;
        for (int s2 = 0; s2 < NSTG; s2 += 2, ph_l ^= 1u)
#pragma unroll
        for (int u = 0; u < 2; ++u, ++j) {
          const int slot = u;
          mbar_wait(bar0 + 8 * slot, ph_l);
          const uint8_t* sp = smem + slot * ST;
          const uint8_t* sq = sp + WBS;
          const uint32_t xs = sbase + slot * ST + x_off;
          uint32_t sa0 = 0u, sb0 = 0u, sa1 = 0u, sb1 = 0u;
#pragma unroll
          for (int st = 0; st < STEPS; ++st) {
            const uint4 q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
            const uint4 q1 = *reinterpret_cast<const uint4*>(sq + st * SUB + q_off);
            if ((st & 1) == 0) {
              const uint32_t scw = *reinterpret_cast<const uint32_t*>(sp + st * SUB + s_off1);
              const uint32_t scw1 = *reinterpret_cast<const uint32_t*>(sq + st * SUB + s_off1);
              sa0 = and_or(scw, c7); sb0 = and_or(__funnelshift_l(scw, scw, 8), c7);
              sa1 = and_or(scw1, c7); sb1 = and_or(__funnelshift_l(scw1, scw1, 8), c7);
            }
            const uint32_t xst = xs + st * 1024;
            uint32_t b[NGR][2][4];
#pragma unroll
            for (int ng = 0; ng < NGR; ++ng) {
              ldsm_x4(xst + ng * 8 * XROWB, b[ng][0][0], b[ng][0][1], b[ng][0][2], b[ng][0][3]);
              ldsm_x4(xst + ng * 8 * XROWB + x_off2, b[ng][1][0], b[ng][1][1], b[ng][1][2], b[ng][1][3]);
            }
            uint32_t a[4][4];
            dequant_word<true>(q.x, sa0, sb0, a[0]);
            dequant_word<true>(q.y, sa0, sb0, a[1]);
            dequant_word<true>(q.z, sa0, sb0, a[2]);
            dequant_word<true>(q.w, sa0, sb0, a[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
              for (int ng = 0; ng < NGR; ++ng) mma_bf16(ax[ng], a[i], b[ng][i >> 1][(i & 1) * 2], b[ng][i >> 1][(i & 1) * 2 + 1]);
            dequant_word<true>(q1.x, sa1, sb1, a[0]);
            dequant_word<true>(q1.y, sa1, sb1, a[1]);
            dequant_word<true>(q1.z, sa1, sb1, a[2]);
            dequant_word<true>(q1.w, sa1, sb1, a[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
              for (int ng = 0; ng < NGR; ++ng) mma_bf16(bx[ng], a[i], b[ng][i >> 1][(i & 1) * 2], b[ng][i >> 1][(i & 1) * 2 + 1]);
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
        }
#pragma unroll
        for (int ng = 0; ng < NGR; ++ng)
#pragma unroll
          for (int i = 0; i < 4; ++i) { acc[ng][i] = ax[ng][i]; acc2[ng][i] = bx[ng][i]; }
      }
    };
    if constexpr (NG <= 4) {
      switch (ngr) {
        case 1: mainloop(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (NG >= 2) mainloop(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (NG >= 3) mainloop(std::integral_constant<int, 3>{}); break;
        default: if constexpr (NG >= 4) mainloop(std::integral_constant<int, NG>{}); break;
      }
    } else if constexpr (NG > 8) {
      switch ((ngr + 1) >> 1) {
        case 1: mainloop(std::integral_constant<int, 3>{}); break;
        case 2: mainloop(std::integral_constant<int, 4>{}); break;
        case 3: mainloop(std::integral_constant<int, 6>{}); break;
        case 4: mainloop(std::integral_constant<int, 8>{}); break;
        case 5: mainloop(std::integral_constant<int, 10>{}); break;
        case 6: mainloop(std::integral_constant<int, 12>{}); break;
        case 7: mainloop(std::integral_constant<int, 14>{}); break;
        default: mainloop(std::integral_constant<int, 16>{}); break;
      }
    } else {
      switch (ngr) {
        case 1: if (MT2K && prq) { mainloop_pair(std::integral_constant<int, 1>{}); break; } mainloop(std::integral_constant<int, 1>{}); break;
        case 2: if (MT2K && prq) { mainloop_pair(std::integral_constant<int, 2>{}); break; } mainloop(std::integral_constant<int, 2>{}); break;
        case 3: mainloop(std::integral_constant<int, 3>{}); break;
        case 4: if constexpr (NG >= 4) mainloop(std::integral_constant<int, 4>{}); break;
        case 5: if constexpr (NG >= 5) mainloop(std::integral_constant<int, 5>{}); break;
        case 6: if constexpr (NG >= 6) mainloop(std::integral_constant<int, 6>{}); break;
        case 7: if constexpr (NG >= 7) mainloop(std::integral_constant<int, 7>{}); break;
        default: mainloop(std::integral_constant<int, NG>{}); break;
      }
    }
    if constexpr (!(NT >= 16 || (MODE == 2 && (XF & 1)))) { asm volatile("" : "+f"(scl)); scl *= 4194304.f; }
    if constexpr (WK == 1) {
     if constexpr (MODE == 2 && NT >= 64) consumer_bar();  // the item's pair ids are in s_qp
     for (int pt = 0; pt <= prq; ++pt) {
      if (MT2K && pt) {
        ci.T += 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[0][i] = acc2[0][i]; acc[1][i] = acc2[1][i]; acc[2][i] = acc2[2][i]; }
        if constexpr (MODE == 2 && NT != 32) { const int r0 = ci.T * ROWS + mt * 16 + g; nw0 = normw1[r0]; nw1 = normw1[r0 + 8]; }
      }
      // ---- epilogue straight from registers: rows g / g+8 of this warp's m-tile
      [[maybe_unused]] __nv_bfloat16* iab = nullptr;
      if constexpr (MODE == 1)
        iab = out_inter + act_index<KSO, CAN>(ci.pbase + 2 * t4 + (g & 1), ci.T * OUTC + mt * 8 + (g & ~1), PST);
#pragma unroll
      for (int ng = 0; ng < NG; ++ng) {
        if (ng < ngr) {
          const int n0 = ng * 8 + 2 * t4;
          const bool v0 = n0 < ci.cnt, v1 = n0 + 1 < ci.cnt;
          const int q0 = ci.pbase + n0;
          if constexpr (MODE == 1) {
            const float g0 = bfr(acc[ng][0] * scl), g1 = bfr(acc[ng][1] * scl);
            const float u0 = bfr(acc[ng][2] * scl), u1 = bfr(acc[ng][3] * scl);
            const float h0 = __fdividef(g0, 1.f + __expf(-g0)) * u0, h1 = __fdividef(g1, 1.f + __expf(-g1)) * u1;
            const bool od = (g & 1) != 0;
            const float rcv = __shfl_xor_sync(0xffffffffu, od ? h0 : h1, 4);
            const float lo = od ? rcv : h0, hi = od ? h1 : rcv;
            if (od ? v1 : v0)
              *reinterpret_cast<__nv_bfloat162*>(iab + (size_t)ng * 8 * KSO) = __floats2bfloat162_rn(lo, hi);
          } else {
            const int p0 = v0 ? ((NT >= 64) ? s_qp[qpar * 128 + n0] : route_code(rp, qpid[q0])) : 0;
            const int p1 = v1 ? ((NT >= 64) ? s_qp[qpar * 128 + n0 + 1] : route_code(rp, qpid[q0 + 1])) : 0;
            const int r0 = ci.T * ROWS + mt * 16 + g;
            const float y00 = bfr(acc[ng][0] * scl), y01 = bfr(acc[ng][1] * scl);
            const float y10 = bfr(acc[ng][2] * scl), y11 = bfr(acc[ng][3] * scl);
            {
              const bool od = (g & 1) != 0;
              const float ra = __shfl_xor_sync(0xffffffffu, od ? y00 : y01, 4);
              const float rb = __shfl_xor_sync(0xffffffffu, od ? y10 : y11, 4);
              // even lane: token n0 rows (g, g+1) and (g+8, g+9); odd lane: token n0+1 rows (g-1, g), (g+7, g+8)
              const float a0 = od ? ra : y00, a1 = od ? y01 : ra, b0 = od ? rb : y10, b1 = od ? y11 : rb;
              if (od ? v1 : v0) {
                __nv_bfloat16* yp = route_row(out_y, rp, od ? p1 : p0) + (r0 & ~1);
                *reinterpret_cast<__nv_bfloat162*>(yp) = __floats2bfloat162_rn(a0, a1);
                *reinterpret_cast<__nv_bfloat162*>(yp + 8) = __floats2bfloat162_rn(b0, b1);
              }
            }
            const float w0 = (NT == 32) ? normw1[ci.T * ROWS + mt * 16 + g] : nw0;
            const float w1 = (NT == 32) ? normw1[ci.T * ROWS + mt * 16 + g + 8] : nw1;
            float q0 = y00 * y00 * w0 * w0 + y10 * y10 * w1 * w1;
            float q1 = y01 * y01 * w0 * w0 + y11 * y11 * w1 * w1;
            {  // even g lanes reduce token n0, odd g lanes token n0+1 (one exchange, then two)
              const bool odq = (g & 1) != 0;
              float kq = odq ? q1 : q0;
              kq += __shfl_xor_sync(0xffffffffu, odq ? q0 : q1, 4);
              kq += __shfl_xor_sync(0xffffffffu, kq, 8);
              kq += __shfl_xor_sync(0xffffffffu, kq, 16);
              if (g < 2 && (odq ? v1 : v0)) atomicAdd(&ssq[route_pair(rp, odq ? p1 : p0)], kq);
            }
          }
        }
      }
     }
     qpar ^= 1;
    }
    if constexpr (MODE == 1 && EARLY) {
      // the last warp done with this item publishes it (cumulative release covers all warps)
      __syncwarp();
      if (lane == 0) {
        int* c = &s_done[nitem & 1];
        if (atom_add_acqrel_cta(c, 1) == NCW - 1) {
          *c = 0;
          if constexpr (NT == 16 || NT >= 64) {  // the producer thread (NT16) / publisher warp (NT >= 64) publishes it
            s_fe[nitem & 15] = ci.e | (prq << 8);
            st_release_cta(&s_fin, nitem + 1);
          } else {
            fence_proxy_async();
            red_release(wctr + 2 + ci.e, 1);
          }
        }
      }
      __syncwarp();
      ++nitem;
    }
  }
}

// Prefill GEMMs with 256-token work items: each consumer warpgroup dequantizes its 64 weight rows once per k16
// step for two register-A wgmma (one per 128-token half of the item): twice the tensor work per dequant. One
// producer warpgroup (40 registers) streams 128-wide stages (3-deep ring) of the same repacked weights and of the
// canonical activation layout at KS = 128; the consumers (232 registers) keep two 64 x 128 fp32 accumulators.
// Same arithmetic per output as moe_gemm: FP32 accumulation, one BF16 rounding of each GEMM output, GEMM1's
// SiLU(gate) * up, GEMM2's y rows and sums of squares.
constexpr int WIDE_NT = 256, WIDE_KS = 128, WIDE_S = 3;
constexpr int WIDE_STEPS = WIDE_KS / 64;                        // 64-wide sub-steps per stage
constexpr int WIDE_SUB = NCW * 576;                             // weight bytes per sub-step: codes 4096 | scales 512
constexpr int WIDE_WB = WIDE_STEPS * WIDE_SUB;                  // weight bytes per stage (1024-aligned)
constexpr int WIDE_ST = WIDE_WB + WIDE_NT * WIDE_KS * 2;        // stage bytes: weights, then 256 activation rows
constexpr int WIDE_SMEM = WIDE_S * WIDE_ST + 1024;
// SW128 K-major descriptor high bits for KS = 128: 8-row group stride 2048 B
constexpr uint64_t WGW_DESC_HI = (1ull << 62) | ((uint64_t)(2048 >> 4) << 32) | (1ull << 16);
static_assert(WIDE_WB % 1024 == 0 && WIDE_ST % 1024 == 0, "1024-aligned stages");

template <int MODE, typename RP = NoPush>
__global__ void __launch_bounds__(384, 1) moe_gemm_wide(
    const uint8_t* __restrict__ wq, const float* __restrict__ gsc,
    const __nv_bfloat16* __restrict__ X, const int* __restrict__ ids, const int* __restrict__ qpid,
    int M, int lstart,
    __nv_bfloat16* __restrict__ out_inter, __nv_bfloat16* __restrict__ out_y, float* __restrict__ ssq,
    const float* __restrict__ normw1, int* __restrict__ wctr, const int* __restrict__ cbp, RP rp) {
  constexpr int NT = WIDE_NT, KS = WIDE_KS, S = WIDE_S, STEPS = WIDE_STEPS, SUB = WIDE_SUB, WB = WIDE_WB, ST = WIDE_ST;
  constexpr int NSTG = KDIM / KS;
  constexpr int ROWS = 128;
  constexpr int OUTC = (MODE == 1) ? ROWS / 2 : ROWS;
  constexpr int TILES = 4096 / OUTC;
  constexpr int XROWB = KS * 2;
  constexpr int KSO = WIDE_KS;  // GEMM1 writes the intermediate for GEMM2's 128-wide stages
  constexpr int PB = 2;
  static_assert(NSTG >= S, "an item spans at least S stages");

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint8_t* const smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  __shared__ RouteSmem rs;
  __shared__ __align__(8) uint64_t bars[2 * S];
  __shared__ int s_item[S];
  __shared__ uint4 s_dec[S];
  __shared__ float s_gs[32];
  __shared__ int s_qp[MODE == 2 ? 2 * NT : 1];
  const int PST = M * 8 + 224;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t bar0 = smem_u32(bars);
  const float gs_r = tid < 32 ? gsc[tid] : 0.f;
  if (tid == 0) {
    for (int i = 0; i < S; ++i) { mbar_init(bar0 + 8 * i, 1); mbar_init(bar0 + 8 * (S + i), NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  count_routes(rs, ids, M, lstart, true, cbp);
  if (tid < 32) {
    const int c = rs.cnt[tid];
    int rank = 0;
#pragma unroll
    for (int o = 0; o < 32; ++o) {
      const int co = __shfl_sync(0xffffffffu, c, o);
      rank += (co > c) || (co == c && o < tid);
    }
    {
      const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
      int pos = rank;
      if (rank < nz) pos = (rank < (nz + 1) / 2) ? 2 * rank : 2 * (nz - 1 - rank) + 1;
      rs.order[pos] = tid;
    }
    __syncwarp();
    const int ce = rs.cnt[rs.order[tid]];
    int v = ((ce + NT - 1) / NT) * TILES;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int t = __shfl_up_sync(0xffffffffu, v, o); if (tid >= o) v += t; }
    rs.ibase[tid + 1] = v;
    if (tid == 0) rs.ibase[0] = 0;
    s_gs[tid] = gs_r * 4194304.f;
  }
  __syncthreads();
  const int total = rs.ibase[32];
  int phint = 0;
  auto decode = [&](int it) {
    Item r;
    int p = phint;
    while (rs.ibase[p + 1] <= it) ++p;
    phint = p;
    const int e = rs.order[p];
    const int loc = it - rs.ibase[p];
    const int cnt_e = rs.cnt[e];
    constexpr int CB = 8;  // token chunks per block: the block's activations stay in L2 while every tile reads them
    const int nch = (cnt_e + NT - 1) / NT;
    const int blk = loc / (CB * TILES), rb = loc - blk * (CB * TILES);
    const int nb = min(CB, nch - blk * CB);  // chunks of this block (the last one may be short)
    const int ch = blk * CB + rb % nb;
    r.e = e; r.T = rb / nb; r.cnt = min(NT, cnt_e - ch * NT); r.pbase = rs.off[e] + ch * NT; r.pr = 0;
    return r;
  };
  const uint32_t sbase = smem_u32(smem);

  if (warp < 4) {
    // ---------------- producer warpgroup: one thread streams the stages ----------------
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (tid == 0) {
      int it = blockIdx.x, j = 0;
      while (true) {
        if (it >= total) {
          const int slot = j % S;
          if (j >= S) mbar_wait(bar0 + 8 * (S + slot), ((j / S) & 1) ^ 1);
          s_item[slot] = -1;
          mbar_arrive(bar0 + 8 * slot);
          break;
        }
        const Item ci = decode(it);
        const uint32_t xb = (uint32_t)((ci.cnt + 7) & ~7) * XROWB;
        for (int st = 0; st < NSTG; ++st, ++j) {
          const int slot = j % S;
          const uint32_t fb = bar0 + 8 * slot;
          if (j >= S) { mbar_wait(bar0 + 8 * (S + slot), ((j / S) & 1) ^ 1); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          if (st == 0) { s_item[slot] = it; s_dec[slot] = make_uint4(ci.e, ci.T, ci.cnt, ci.pbase); }
          mbar_expect_tx(fb, WB + xb);
          bulk_g2s_h(sbase + slot * ST, wq + (((size_t)ci.e * TILES + ci.T) * NSTG + st) * WB, WB, fb, pol_evict_first());
          bulk_g2s(sbase + slot * ST + WB, X + ((size_t)st * PST + ci.pbase) * KS, xb, fb);
        }
        it = atomicAdd(wctr, 1) + (int)gridDim.x;
      }
    }
    return;
  }

  // ---------------- consumers: warpgroups 1 and 2 (64 weight rows each) ----------------
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = warp - 4, ctid = tid - 128;
  const int g = lane >> 2, t4 = lane & 3;
  const int mt = cw;
  uint32_t q_off = cw * 512 + lane * 16;
  uint32_t s_off1 = 4096 + cw * 64 + g * 8 + (lane & 1) * 4 + ((lane & 3) >> 1) * SUB;
  uint32_t c7 = 0x70007000u + (blockDim.x >> 12);
  asm volatile("" : "+r"(q_off), "+r"(s_off1), "+r"(c7));
  int j = 0, qpar = 0;
  while (true) {
    mbar_wait(bar0 + 8 * (j % S), (j / S) & 1);
    if (s_item[j % S] < 0) break;
    Item ci;
    { const uint4 dd = s_dec[j % S]; ci.e = (int)dd.x; ci.T = (int)dd.y; ci.cnt = (int)dd.z; ci.pbase = (int)dd.w; }
    const float scl = s_gs[ci.e];
    float nw0 = 0.f, nw1 = 0.f;
    if constexpr (MODE == 2) {
      const int r0 = ci.T * ROWS + mt * 16 + g;
      nw0 = normw1[r0]; nw1 = normw1[r0 + 8];
      if (ctid < ci.cnt) s_qp[qpar * NT + ctid] = route_code(rp, qpid[ci.pbase + ctid]);  // read by the epilogue after consumer_bar
    }
    float d0[16][4], d1[16][4];
    auto mainloop = [&](auto n0_c, auto n1_c) {
      constexpr int N0 = decltype(n0_c)::value, N1 = decltype(n1_c)::value;
      float (&a0d)[N0][4] = *reinterpret_cast<float (*)[N0][4]>(&d0[0][0]);
      float (&a1d)[N1 > 0 ? N1 : 1][4] = *reinterpret_cast<float (*)[N1 > 0 ? N1 : 1][4]>(&d1[0][0]);
      uint32_t sa0 = 0u, sb0 = 0u;
      for (int s = 0; s < NSTG; ++s, ++j) {
        const int slot = j % S;
        mbar_wait(bar0 + 8 * slot, (j / S) & 1);
        const uint8_t* sp = smem + slot * ST;
        const uint64_t dbase = WGW_DESC_HI | (uint64_t)(((sbase + slot * ST + WB) >> 4) & 0x3FFFu);
        const uint64_t dbase1 = dbase + (uint64_t)((128 / 8) * 2048 >> 4);  // tokens 128..255 of the item
        auto deq = [&](const int st0, uint32_t (&a)[PB][4][4]) {
#pragma unroll
          for (int p = 0; p < PB; ++p) {
            const int st = st0 + p;
            const uint4 q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
            if ((st & 1) == 0) {
              const uint32_t scw = *reinterpret_cast<const uint32_t*>(sp + st * SUB + s_off1);
              sa0 = and_or(scw, c7); sb0 = and_or(__funnelshift_l(scw, scw, 8), c7);
            }
            dequant_word<true>(q.x, sa0, sb0, a[p][0]);
            dequant_word<true>(q.y, sa0, sb0, a[p][1]);
            dequant_word<true>(q.z, sa0, sb0, a[p][2]);
            dequant_word<true>(q.w, sa0, sb0, a[p][3]);
          }
        };
        auto issue = [&](const int st0, const uint32_t (&a)[PB][4][4]) {
          const int ain = (s | st0) != 0;
          wg_fence();
#pragma unroll
          for (int p = 0; p < PB; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const uint64_t off = (uint64_t)((st0 + p) * 64 + i * 2);
              wgmma_rs<N0>(a0d, a[p][i], dbase + off, (p | i) ? 1 : ain);
              if constexpr (N1 > 0) wgmma_rs<N1>(a1d, a[p][i], dbase1 + off, (p | i) ? 1 : ain);
            }
          wg_commit();
        };
        if constexpr (PB == 1) {
          uint32_t a0[1][4][4], a1[1][4][4];
          deq(0, a0);
          issue(0, a0);
          deq(1, a1);
          wg_wait<0>();
          issue(1, a1);
          wg_wait<0>();
        } else {
          uint32_t a0[2][4][4];
          deq(0, a0);
          issue(0, a0);
          wg_wait<0>();
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
      }
    };
    const int ngr = (ci.cnt + 7) >> 3;  // 8-token groups holding valid tokens
    using I0 = std::integral_constant<int, 0>;
    using I4 = std::integral_constant<int, 4>;
    using I8 = std::integral_constant<int, 8>;
    using I12 = std::integral_constant<int, 12>;
    using I16 = std::integral_constant<int, 16>;
    // 32-token steps per half, so a partial item computes at most 24 padded token columns
    if (ngr <= 4) mainloop(I4{}, I0{});
    else if (ngr <= 8) mainloop(I8{}, I0{});
    else if (ngr <= 12) mainloop(I12{}, I0{});
    else if (ngr <= 16) mainloop(I16{}, I0{});
    else if (ngr <= 20) mainloop(I16{}, I4{});
    else if (ngr <= 24) mainloop(I16{}, I8{});
    else if (ngr <= 28) mainloop(I16{}, I12{});
    else mainloop(I16{}, I16{});
    if constexpr (MODE == 2) consumer_bar();  // the item's pair ids are in s_qp
    // ---- epilogue straight from registers, per 128-token half: rows g / g+8 of this warp's m-tile
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float (&acc)[16][4] = h ? d1 : d0;
      const int pbh = ci.pbase + 128 * h, cnth = ci.cnt - 128 * h;
      if (cnth <= 0) break;
      const int ngh = (cnth + 7) >> 3;
      [[maybe_unused]] __nv_bfloat16* iab = nullptr;
      if constexpr (MODE == 1)
        iab = out_inter + act_index<KSO, true>(pbh + 2 * t4 + (g & 1), ci.T * OUTC + mt * 8 + (g & ~1), PST);
#pragma unroll
      for (int ng = 0; ng < 16; ++ng) {
        if (ng < ngh) {
          const int n0 = ng * 8 + 2 * t4;
          const bool v0 = n0 < cnth, v1 = n0 + 1 < cnth;
          if constexpr (MODE == 1) {
            const float g0 = bfr(acc[ng][0] * scl), g1 = bfr(acc[ng][1] * scl);
            const float u0 = bfr(acc[ng][2] * scl), u1 = bfr(acc[ng][3] * scl);
            const float h0 = __fdividef(g0, 1.f + __expf(-g0)) * u0, h1 = __fdividef(g1, 1.f + __expf(-g1)) * u1;
            const bool od = (g & 1) != 0;
            const float rcv = __shfl_xor_sync(0xffffffffu, od ? h0 : h1, 4);
            const float lo = od ? rcv : h0, hi = od ? h1 : rcv;
            if (od ? v1 : v0)
              *reinterpret_cast<__nv_bfloat162*>(iab + (size_t)ng * 8 * KSO) = __floats2bfloat162_rn(lo, hi);
          } else {
            const int p0 = v0 ? s_qp[qpar * NT + 128 * h + n0] : 0;
            const int p1 = v1 ? s_qp[qpar * NT + 128 * h + n0 + 1] : 0;
            const int r0 = ci.T * ROWS + mt * 16 + g;
            const float y00 = bfr(acc[ng][0] * scl), y01 = bfr(acc[ng][1] * scl);
            const float y10 = bfr(acc[ng][2] * scl), y11 = bfr(acc[ng][3] * scl);
            {
              const bool od = (g & 1) != 0;
              const float ra = __shfl_xor_sync(0xffffffffu, od ? y00 : y01, 4);
              const float rb = __shfl_xor_sync(0xffffffffu, od ? y10 : y11, 4);
              const float a0 = od ? ra : y00, a1 = od ? y01 : ra, b0 = od ? rb : y10, b1 = od ? y11 : rb;
              if (od ? v1 : v0) {
                __nv_bfloat16* yp = route_row(out_y, rp, od ? p1 : p0) + (r0 & ~1);
                *reinterpret_cast<__nv_bfloat162*>(yp) = __floats2bfloat162_rn(a0, a1);
                *reinterpret_cast<__nv_bfloat162*>(yp + 8) = __floats2bfloat162_rn(b0, b1);
              }
            }
            float q0 = y00 * y00 * nw0 * nw0 + y10 * y10 * nw1 * nw1;
            float q1 = y01 * y01 * nw0 * nw0 + y11 * y11 * nw1 * nw1;
            {
              const bool odq = (g & 1) != 0;
              float kq = odq ? q1 : q0;
              kq += __shfl_xor_sync(0xffffffffu, odq ? q0 : q1, 4);
              kq += __shfl_xor_sync(0xffffffffu, kq, 8);
              kq += __shfl_xor_sync(0xffffffffu, kq, 16);
              if (g < 2 && (odq ? v1 : v0)) atomicAdd(&ssq[route_pair(rp, odq ? p1 : p0)], kq);
            }
          }
        }
      }
    }
    qpar ^= 1;
  }
}

// cbt[t + 1][e] = routes of tokens 0..t to local expert e (cbt[0][e] = 0), cbt[M][e] its total: one block per
// local expert, each thread a contiguous run of tokens, a block-wide scan of the run counts.
__global__ void __launch_bounds__(1024) route_prefix(const int* __restrict__ ids, int M, int lstart, int* __restrict__ cbt) {
  __shared__ int wsum[32];
  const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int per = (M + 1023) / 1024;
  const int t0 = min(M, tid * per), t1 = min(M, t0 + per);
  const int4* ids4 = reinterpret_cast<const int4*>(ids);
  auto routes = [&](int t) {
    const int4 a = ids4[2 * t], b = ids4[2 * t + 1];
    const int v = lstart + e;
    return (a.x == v) + (a.y == v) + (a.z == v) + (a.w == v) + (b.x == v) + (b.y == v) + (b.z == v) + (b.w == v);
  };
  int c = 0;
  for (int t = t0; t < t1; ++t) c += routes(t);
  int v = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }
  if (lane == 31) wsum[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int w = wsum[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, w, o); if (lane >= o) w += n; }
    wsum[lane] = w;
  }
  __syncthreads();
  int run = v - c + (warp ? wsum[warp - 1] : 0);
  for (int t = t0; t < t1; ++t) {
    run += routes(t);
    cbt[(size_t)(t + 1) * 32 + e] = run;
  }
  if (tid == 0) cbt[e] = 0;
}

// Large M: the same cbt in two coalesced passes over 256-token chunks: per-chunk route counts per local expert, then
// each chunk's rows (the earlier chunks' totals plus a scan within the chunk), written one 128-byte row per token.
constexpr int kPrefixChunk = 256;

__device__ __forceinline__ void load_token_ids(const int* __restrict__ ids, int t, int lstart, int (&e)[8]) {
  const int4* ids4 = reinterpret_cast<const int4*>(ids);
  const int4 a = ids4[2 * t], b = ids4[2 * t + 1];
  e[0] = a.x - lstart; e[1] = a.y - lstart; e[2] = a.z - lstart; e[3] = a.w - lstart;
  e[4] = b.x - lstart; e[5] = b.y - lstart; e[6] = b.z - lstart; e[7] = b.w - lstart;
}

__global__ void __launch_bounds__(kPrefixChunk) route_chunk_count(const int* __restrict__ ids, int M, int lstart,
                                                                  int* __restrict__ cc) {
  __shared__ int cnt[32];
  const int tid = threadIdx.x, t = blockIdx.x * kPrefixChunk + tid;
  if (tid < 32) cnt[tid] = 0;
  __syncthreads();
  if (t < M) {
    int e[8];
    load_token_ids(ids, t, lstart, e);
#pragma unroll
    for (int u = 0; u < 8; ++u)
      if ((unsigned)e[u] < 32u) atomicAdd(&cnt[e[u]], 1);
  }
  __syncthreads();
  if (tid < 32) cc[blockIdx.x * 32 + tid] = cnt[tid];
}

__global__ void __launch_bounds__(kPrefixChunk) route_chunk_write(const int* __restrict__ ids, int M, int lstart,
                                                                  const int* __restrict__ cc, int* __restrict__ cbt) {
  __shared__ int rows[kPrefixChunk][33];  // per token: routes to each local expert, then the running count
  __shared__ int base[32];
  const int tid = threadIdx.x, chunk = blockIdx.x, t = chunk * kPrefixChunk + tid;
#pragma unroll
  for (int e = 0; e < 32; ++e) rows[tid][e] = 0;
  if (tid < 32) {
    int s = 0;
    for (int k = 0; k < chunk; ++k) s += cc[k * 32 + tid];
    base[tid] = s;
  }
  if (t < M) {
    int e[8];
    load_token_ids(ids, t, lstart, e);
#pragma unroll
    for (int u = 0; u < 8; ++u)
      if ((unsigned)e[u] < 32u) ++rows[tid][e[u]];
  }
  __syncthreads();
  // warp w scans experts 4w .. 4w + 3; lane l holds tokens 8l .. 8l + 7 of the chunk
  const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = warp * 4 + j;
    int v[8], s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s += rows[lane * 8 + i][e]; v[i] = s; }
    int incl = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += n; }
    const int ex = incl - s + base[e];
#pragma unroll
    for (int i = 0; i < 8; ++i) rows[lane * 8 + i][e] = ex + v[i];
  }
  __syncthreads();
  if (t < M) {
    int4* dst = reinterpret_cast<int4*>(cbt + (size_t)(t + 1) * 32);
#pragma unroll
    for (int q = 0; q < 8; ++q)
      dst[q] = make_int4(rows[tid][4 * q], rows[tid][4 * q + 1], rows[tid][4 * q + 2], rows[tid][4 * q + 3]);
  }
  if (chunk == 0 && tid < 32) cbt[tid] = 0;
}

// The one-block-per-expert scan's strided reads and writes grow with M; the chunked passes pay a second launch.
constexpr int kChunkedPrefixMinTokens = 2048;

static void launch_route_prefix(const int* ids, int M, int lstart, int* cbt, int* cc, cudaStream_t stream) {
  if (M < kChunkedPrefixMinTokens) {
    route_prefix<<<32, 1024, 0, stream>>>(ids, M, lstart, cbt);
    return;
  }
  const int nchunks = (M + kPrefixChunk - 1) / kPrefixChunk;
  route_chunk_count<<<nchunks, kPrefixChunk, 0, stream>>>(ids, M, lstart, cc);
  route_chunk_write<<<nchunks, kPrefixChunk, 0, stream>>>(ids, M, lstart, cc, cbt);
}

__global__ void __launch_bounds__(512) moe_combine(
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ ssq, const int* __restrict__ ids,
    const float* __restrict__ tw, const float* __restrict__ normw1, __nv_bfloat16* __restrict__ out,
    int lstart, float eps) {
  // routing, gate weights and the norm weight do not depend on the GEMMs: read them before the wait
  const int cs = 512 / blockDim.x;
  const int t = blockIdx.x / cs;
  const int c0 = ((blockIdx.x % cs) * blockDim.x + threadIdx.x) * 8;
  bool loc[8];
  float g[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    loc[s] = (unsigned)(__ldcg(ids + t * 8 + s) - lstart) < 32u;
    g[s] = __ldcg(tw + t * 8 + s);
  }
  const float4* wp = reinterpret_cast<const float4*>(normw1 + c0);
  const float4 w0 = __ldcg(wp), w1 = __ldcg(wp + 1);
  griddep_wait();
  float acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
  uint4 qv[8];
  float sv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {  // issue every slot's loads before any use
    qv[s] = loc[s] ? __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(t * 8 + s) * 4096 + c0)) : make_uint4(0u, 0u, 0u, 0u);
    sv[s] = loc[s] ? __ldcg(ssq + t * 8 + s) : 0.f;
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (loc[s]) {
      const uint4 q = qv[s];
      const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
      const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
      const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
      const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
      const float4 a = make_float4(a01.x, a01.y, a23.x, a23.y), b = make_float4(b01.x, b01.y, b23.x, b23.y);
      const float cf = g[s] * rsqrtf(sv[s] * (1.f / 4096.f) + eps);
      acc[0] += cf * a.x; acc[1] += cf * a.y; acc[2] += cf * a.z; acc[3] += cf * a.w;
      acc[4] += cf * b.x; acc[5] += cf * b.y; acc[6] += cf * b.z; acc[7] += cf * b.w;
    }
  }
  acc[0] *= w0.x; acc[1] *= w0.y; acc[2] *= w0.z; acc[3] *= w0.w;
  acc[4] *= w1.x; acc[5] *= w1.y; acc[6] *= w1.z; acc[7] *= w1.w;
  uint4 o;
  __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[0], acc[1]);
  __nv_bfloat162 h1 = __floats2bfloat162_rn(acc[2], acc[3]);
  __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[4], acc[5]);
  __nv_bfloat162 h3 = __floats2bfloat162_rn(acc[6], acc[7]);
  o.x = *reinterpret_cast<uint32_t*>(&h0); o.y = *reinterpret_cast<uint32_t*>(&h1);
  o.z = *reinterpret_cast<uint32_t*>(&h2); o.w = *reinterpret_cast<uint32_t*>(&h3);
  *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = o;
}

__device__ __forceinline__ void cb_acc(float* acc, const uint4 q, const float cf) {
  const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
  const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
  const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
  const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
  acc[0] += cf * a01.x; acc[1] += cf * a01.y; acc[2] += cf * a23.x; acc[3] += cf * a23.y;
  acc[4] += cf * b01.x; acc[5] += cf * b01.y; acc[6] += cf * b23.x; acc[7] += cf * b23.y;
}

__global__ void __launch_bounds__(512) moe_combine_c(
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ ssq, const int* __restrict__ ids,
    const float* __restrict__ tw, const float* __restrict__ normw1, __nv_bfloat16* __restrict__ out,
    int lstart, float eps) {
  const int cs = 512 / blockDim.x;
  const int t = blockIdx.x / cs;
  const int c0 = ((blockIdx.x % cs) * blockDim.x + threadIdx.x) * 8;
  const int4 i0 = __ldcg(reinterpret_cast<const int4*>(ids + t * 8));
  const int4 i1 = __ldcg(reinterpret_cast<const int4*>(ids + t * 8) + 1);
  uint32_t lm = 0;
  lm |= (uint32_t)((unsigned)(i0.x - lstart) < 32u) << 0; lm |= (uint32_t)((unsigned)(i0.y - lstart) < 32u) << 1;
  lm |= (uint32_t)((unsigned)(i0.z - lstart) < 32u) << 2; lm |= (uint32_t)((unsigned)(i0.w - lstart) < 32u) << 3;
  lm |= (uint32_t)((unsigned)(i1.x - lstart) < 32u) << 4; lm |= (uint32_t)((unsigned)(i1.y - lstart) < 32u) << 5;
  lm |= (uint32_t)((unsigned)(i1.z - lstart) < 32u) << 6; lm |= (uint32_t)((unsigned)(i1.w - lstart) < 32u) << 7;
  const float4* wp = reinterpret_cast<const float4*>(normw1 + c0);
  const float4 w0 = __ldcg(wp), w1 = __ldcg(wp + 1);
  const float4 ta = __ldcg(reinterpret_cast<const float4*>(tw + t * 8)), tb = __ldcg(reinterpret_cast<const float4*>(tw + t * 8) + 1);
  const float tg[8] = {ta.x, ta.y, ta.z, ta.w, tb.x, tb.y, tb.z, tb.w};
  griddep_wait();
  float acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
  while (lm) {
    int sx[4]; bool vx[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) { vx[u] = lm != 0u; sx[u] = vx[u] ? __ffs(lm) - 1 : 0; if (vx[u]) lm &= lm - 1; }
    uint4 qx[4]; float vv[4], gg[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int p = t * 8 + sx[u];
      qx[u] = vx[u] ? __ldcg(reinterpret_cast<const uint4*>(y + (size_t)p * 4096 + c0)) : make_uint4(0u, 0u, 0u, 0u);
      vv[u] = vx[u] ? __ldcg(ssq + p) : 1.f;
      gg[u] = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) if (vx[u] && sx[u] == w) gg[u] = tg[w];
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) cb_acc(acc, qx[u], gg[u] * rsqrtf(vv[u] * (1.f / 4096.f) + eps));
  }
  acc[0] *= w0.x; acc[1] *= w0.y; acc[2] *= w0.z; acc[3] *= w0.w;
  acc[4] *= w1.x; acc[5] *= w1.y; acc[6] *= w1.z; acc[7] *= w1.w;
  uint4 o;
  __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[0], acc[1]);
  __nv_bfloat162 h1 = __floats2bfloat162_rn(acc[2], acc[3]);
  __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[4], acc[5]);
  __nv_bfloat162 h3 = __floats2bfloat162_rn(acc[6], acc[7]);
  o.x = *reinterpret_cast<uint32_t*>(&h0); o.y = *reinterpret_cast<uint32_t*>(&h1);
  o.z = *reinterpret_cast<uint32_t*>(&h2); o.w = *reinterpret_cast<uint32_t*>(&h3);
  *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = o;
}

// Cross-rank combine of a row-sharded batch: this rank's token rows, each route read from the rank that computed it
// (the balance plan's owner) through the peer mappings of every rank's y / ssq. The 8 routes of a token sum in FP32
// in route order and round to BF16 once (the per-rank combine + reduce-scatter rounds each rank's partial first).
// One block per (token, 512 channels); threads 0..7 resolve the routes' owners and norm factors for the block.
struct PullPtrs { const __nv_bfloat16* y[8]; const float* ssq[8]; };

__global__ void __launch_bounds__(64) moe_pull_combine(
    PullPtrs pp, const int* __restrict__ ids, const int* __restrict__ plan, const float* __restrict__ tw,
    const float* __restrict__ normw1, __nv_bfloat16* __restrict__ out, int row0, float eps,
    const __nv_bfloat16* __restrict__ own_y) {
  __shared__ float cf_s[8];
  __shared__ int own_s[8];
  const int tl = blockIdx.x >> 3;  // row of this rank's shard
  const size_t t = (size_t)row0 + tl;
  const int c0 = ((blockIdx.x & 7) * 64 + threadIdx.x) * 8;
  if (threadIdx.x < 8) {
    const int k = threadIdx.x;
    const int e = __ldcg(ids + t * 8 + k);
    const int o = (unsigned)e < 256u ? __ldcg(plan + e) : -1;
    float cf = 0.f;
    if (o >= 0) cf = __ldcg(tw + t * 8 + k) * rsqrtf(__ldcg(pp.ssq[o] + t * 8 + k) * (1.f / 4096.f) + eps);
    cf_s[k] = cf;
    own_s[k] = o;
  }
  const float4* wp = reinterpret_cast<const float4*>(normw1 + c0);
  const float4 w0 = __ldcg(wp), w1 = __ldcg(wp + 1);
  __syncthreads();
  uint4 q[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int o = own_s[k];
    // pushed routes (own_y): the row is in this rank's y
    const __nv_bfloat16* row = own_y != nullptr ? own_y + ((size_t)tl * 8 + k) * 4096 : pp.y[o < 0 ? 0 : o] + (t * 8 + k) * 4096;
    q[k] = o >= 0 ? __ldcg(reinterpret_cast<const uint4*>(row + c0)) : make_uint4(0u, 0u, 0u, 0u);
  }
  float acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) cb_acc(acc, q[k], cf_s[k]);
  acc[0] *= w0.x; acc[1] *= w0.y; acc[2] *= w0.z; acc[3] *= w0.w;
  acc[4] *= w1.x; acc[5] *= w1.y; acc[6] *= w1.z; acc[7] *= w1.w;
  uint4 o4;
  __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[0], acc[1]);
  __nv_bfloat162 h1 = __floats2bfloat162_rn(acc[2], acc[3]);
  __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[4], acc[5]);
  __nv_bfloat162 h3 = __floats2bfloat162_rn(acc[6], acc[7]);
  o4.x = *reinterpret_cast<uint32_t*>(&h0); o4.y = *reinterpret_cast<uint32_t*>(&h1);
  o4.z = *reinterpret_cast<uint32_t*>(&h2); o4.w = *reinterpret_cast<uint32_t*>(&h3);
  *reinterpret_cast<uint4*>(out + (size_t)tl * 4096 + c0) = o4;
}

template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, int smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, args...);
}

template <int MODE, int WM, int WK, int NT, int S, int STEPS, int KSO, int WKO = 1, int CMPA = 0, int XF = 0,
          typename RP = NoPush>
static void launch_gemm(const torch::Tensor& wq, const torch::Tensor& gsc,
                        const torch::Tensor& X, const torch::Tensor& ids, const torch::Tensor& qpid,
                        int M, int lstart,
                        torch::Tensor& inter, torch::Tensor& y, torch::Tensor& ssq, const torch::Tensor& normw1,
                        int* wctr, int dep_tiles, const int* cbp, cudaStream_t stream, const RP& rp = RP{}) {
  constexpr int KS = STEPS * WK * 64;
  constexpr bool CMP = CMPA;
  constexpr int WB = CMP ? STEPS * NCW * 512 + NCW * (STEPS / 4) * 176 : STEPS * NCW * 576;
  constexpr int ST = ((NT >= 32) ? ((WB + 1023) & ~1023) : WB) + NT * KS * 2;
  constexpr int RED = (WK > 1) ? WK * WM * 16 * (NT + 1) * 4 : 0;
  const int smem = S * ST + RED + (NT >= 32 ? 1024 : 0);
  auto kern = moe_gemm<MODE, WM, WK, NT, S, STEPS, KSO, WKO, CMPA, XF, RP>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
    cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);  // same smem carveout for every GEMM: no reconfiguration drain at the GEMM1->GEMM2 handover
    attr = true;
  }
  int dev; cudaGetDevice(&dev);
  int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  int occ = 1;
  constexpr int NTH = (MODE == 1 && NT >= 64) ? 320 : 288;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, NTH, smem);
  if (occ < 1) occ = 1;
  launch_pdl(kern, dim3(nsm * occ), dim3(NTH), smem, stream,
             (const uint8_t*)wq.data_ptr(), (const float*)gsc.data_ptr<float>(),
             (const __nv_bfloat16*)X.data_ptr(), (const int*)ids.data_ptr<int>(),
             (const int*)qpid.data_ptr<int>(), M, lstart,
             (__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)y.data_ptr(), ssq.data_ptr<float>(),
             (const float*)normw1.data_ptr<float>(), wctr, dep_tiles, cbp, rp);
}

// Per token-chunk width NT: (WM m-tiles per CTA tile, ring stages S, k sub-steps per stage) of GEMM1
// and GEMM2, WK = 8 / WM K-split warps. Every configuration reads the same weight layout: WM = 8, WK = 1
// tiles (a stage of 8 sub-steps is two consecutive 4-sub-step stages of that layout), and every GEMM1
// writes the intermediate for a 256-wide GEMM2 stage, so one repacked copy of the experts serves all
// token counts. NT = 8 is only used for GEMM2.
template <int NT> struct Cfg;
template <> struct Cfg<8> { static constexpr int W1M = 8, W1K = 1, S1 = 2, T1 = 4, W2M = 8, W2K = 1, S2 = 2, T2 = 4; };
template <> struct Cfg<16> { static constexpr int W1M = 8, W1K = 1, S1 = 2, T1 = 8, W2M = 8, W2K = 1, S2 = 2, T2 = 4; };
template <> struct Cfg<32> { static constexpr int W1M = 8, W1K = 1, S1 = 2, T1 = 4, W2M = 8, W2K = 1, S2 = 2, T2 = 4; };
template <> struct Cfg<64> { static constexpr int W1M = 8, W1K = 1, S1 = 2, T1 = 4, W2M = 8, W2K = 1, S2 = 2, T2 = 4; };
template <> struct Cfg<128> { static constexpr int W1M = 8, W1K = 1, S1 = 2, T1 = 4, W2M = 8, W2K = 1, S2 = 2, T2 = 4; };

// Prep, GEMM1 with NT-token chunks, then GEMM2 with NT2-token chunks (NT2 = 0: NT): writes each local
// route's output row y[t * 8 + k] and its sum of squares ssq[t * 8 + k]; no combine.
template <int NT, int NT2 = 0>
static void run_gemms(const torch::Tensor& x, const torch::Tensor& ids,
                      const torch::Tensor& w13q, const torch::Tensor& gs13,
                      const torch::Tensor& w2q, const torch::Tensor& gs2,
                      const torch::Tensor& normw1, torch::Tensor& xs, torch::Tensor& inter, torch::Tensor& y,
                      torch::Tensor& ssq, int lstart, const __nv_bfloat16* prew, float pre_eps,
                      const RoutePush* rp = nullptr) {
  using C = Cfg<NT>;
  constexpr int G2 = NT2 ? NT2 : NT;
  using C2 = Cfg<G2>;
  constexpr int KS1 = C::T1 * C::W1K * 64, KS2 = C2::T2 * C2::W2K * 64;
  static_assert(KS2 == 256 && C2::W2K == 1, "the weight layout is packed for 256-wide WK = 1 GEMM2 stages");
  static_assert((NT >= 32) == (G2 >= 32), "both GEMMs use the same activation layout");
  const int M = x.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto qpid = torch::empty({(int64_t)M * 8 + (NT >= 32 ? 224 : 0)}, ids.options());
  auto wctr = torch::empty({34}, ids.options());
  // Above 64 tokens every CTA re-scanning all M * 8 ids grows as M^2: precompute the route prefix counts.
  torch::Tensor cbt;
  const int* cbp = nullptr;
  if (M > 64) {
    cbt = torch::empty({(int64_t)M + 1 + (M + kPrefixChunk - 1) / kPrefixChunk, 32}, ids.options());
    launch_route_prefix(ids.data_ptr<int>(), M, lstart, cbt.data_ptr<int>(), cbt.data_ptr<int>() + (size_t)(M + 1) * 32, stream);
    cbp = cbt.data_ptr<int>();
  }
  if constexpr (NT >= 32) cudaFuncSetAttribute(moe_prep<KS1, NT >= 32, C::W1K>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  moe_prep<KS1, NT >= 32, C::W1K><<<M, 128, 0, stream>>>((const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr<int>(),
                                                          (__nv_bfloat16*)xs.data_ptr(), qpid.data_ptr<int>(), ssq.data_ptr<float>(),
                                                          wctr.data_ptr<int>(), M, lstart, cbp, prew, pre_eps);
  launch_gemm<1, C::W1M, C::W1K, NT, C::S1, C::T1, KS2, C2::W2K, 0>(w13q, gs13, xs, ids, qpid, M, lstart, inter, y, ssq, normw1,
                                                                  wctr.data_ptr<int>(), 0, cbp, stream);
  if constexpr (NT2 != 0) {
    launch_gemm<2, C2::W2M, C2::W2K, G2, C2::S2, C2::T2, KS2, 1, 0, ((G2 < 16) ? 1 : 0)>(w2q, gs2, inter, ids, qpid, M, lstart, inter, y, ssq, normw1,
                                                                                      wctr.data_ptr<int>() + 1, (4096 / (C::W1M * 8)) | (NT << 16), cbp, stream);
  } else {
    if constexpr (NT >= 64) {  // the prefill token chunks: the only ones a row-sharded balanced call runs
      if (rp != nullptr) {
        launch_gemm<2, C2::W2M, C2::W2K, G2, C2::S2, C2::T2, KS2, 1, 0, 0, RoutePush>(
            w2q, gs2, inter, ids, qpid, M, lstart, inter, y, ssq, normw1, wctr.data_ptr<int>() + 1, 4096 / (C::W1M * 8), cbp, stream, *rp);
        return;
      }
    }
    launch_gemm<2, C2::W2M, C2::W2K, G2, C2::S2, C2::T2, KS2, 1, 0>(w2q, gs2, inter, ids, qpid, M, lstart, inter, y, ssq, normw1,
                                                                  wctr.data_ptr<int>() + 1, 4096 / (C::W1M * 8), cbp, stream);
  }
}

// Prep at KS = 128, then the 256-token GEMM1 and GEMM2 (stream-ordered: GEMM2 starts after GEMM1 has finished).
static void run_gemms_wide(const torch::Tensor& x, const torch::Tensor& ids,
                           const torch::Tensor& w13q, const torch::Tensor& gs13,
                           const torch::Tensor& w2q, const torch::Tensor& gs2,
                           const torch::Tensor& normw1, torch::Tensor& xs, torch::Tensor& inter, torch::Tensor& y,
                           torch::Tensor& ssq, int lstart, const __nv_bfloat16* prew, float pre_eps,
                           const RoutePush* rp = nullptr) {
  const int M = x.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto qpid = torch::empty({(int64_t)M * 8 + 224}, ids.options());
  auto wctr = torch::empty({34}, ids.options());
  auto cbt = torch::empty({(int64_t)M + 1 + (M + kPrefixChunk - 1) / kPrefixChunk, 32}, ids.options());
  launch_route_prefix(ids.data_ptr<int>(), M, lstart, cbt.data_ptr<int>(), cbt.data_ptr<int>() + (size_t)(M + 1) * 32, stream);
  const int* cbp = cbt.data_ptr<int>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(moe_prep<WIDE_KS, true, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_gemm_wide<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, WIDE_SMEM);
    cudaFuncSetAttribute(moe_gemm_wide<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, WIDE_SMEM);
    cudaFuncSetAttribute(moe_gemm_wide<2, RoutePush>, cudaFuncAttributeMaxDynamicSharedMemorySize, WIDE_SMEM);
    attr = true;
  }
  moe_prep<WIDE_KS, true, 1><<<M, 128, 0, stream>>>((const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr<int>(),
                                                    (__nv_bfloat16*)xs.data_ptr(), qpid.data_ptr<int>(), ssq.data_ptr<float>(),
                                                    wctr.data_ptr<int>(), M, lstart, cbp, prew, pre_eps);
  int dev; cudaGetDevice(&dev);
  int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  moe_gemm_wide<1><<<nsm, 384, WIDE_SMEM, stream>>>(
      (const uint8_t*)w13q.data_ptr(), gs13.data_ptr<float>(), (const __nv_bfloat16*)xs.data_ptr(), ids.data_ptr<int>(),
      qpid.data_ptr<int>(), M, lstart, (__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)y.data_ptr(), ssq.data_ptr<float>(),
      normw1.data_ptr<float>(), wctr.data_ptr<int>(), cbp, NoPush{});
  if (rp != nullptr) {
    moe_gemm_wide<2, RoutePush><<<nsm, 384, WIDE_SMEM, stream>>>(
        (const uint8_t*)w2q.data_ptr(), gs2.data_ptr<float>(), (const __nv_bfloat16*)inter.data_ptr(), ids.data_ptr<int>(),
        qpid.data_ptr<int>(), M, lstart, (__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)y.data_ptr(), ssq.data_ptr<float>(),
        normw1.data_ptr<float>(), wctr.data_ptr<int>() + 1, cbp, *rp);
    return;
  }
  moe_gemm_wide<2><<<nsm, 384, WIDE_SMEM, stream>>>(
      (const uint8_t*)w2q.data_ptr(), gs2.data_ptr<float>(), (const __nv_bfloat16*)inter.data_ptr(), ids.data_ptr<int>(),
      qpid.data_ptr<int>(), M, lstart, (__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)y.data_ptr(), ssq.data_ptr<float>(),
      normw1.data_ptr<float>(), wctr.data_ptr<int>() + 1, cbp, NoPush{});
}

// out[t] = sum over the routes k with (ids[t, k] - lstart) in [0, 32) of tw * rmsnorm(normw1 * y[t * 8 + k]), BF16.
static void run_combine(const torch::Tensor& ids, const torch::Tensor& tw, const torch::Tensor& normw1,
                        const torch::Tensor& y, const torch::Tensor& ssq, torch::Tensor& out, int lstart, float eps) {
  const int M = ids.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int ccs = (M <= 32) ? 4 : 8;
  launch_pdl((M > 128) ? moe_combine_c : moe_combine, dim3(M * ccs), dim3(512 / ccs), 0, stream,
             (const __nv_bfloat16*)y.data_ptr(), (const float*)ssq.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
             (const float*)tw.data_ptr<float>(), (const float*)normw1.data_ptr<float>(),
             (__nv_bfloat16*)out.data_ptr(), lstart, eps);
}

// GEMMs, then the combine.
template <int NT, int NT2 = 0>
static void run_nt(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& tw,
                   const torch::Tensor& w13q, const torch::Tensor& gs13,
                   const torch::Tensor& w2q, const torch::Tensor& gs2,
                   const torch::Tensor& normw1, torch::Tensor& xs, torch::Tensor& inter, torch::Tensor& y,
                   torch::Tensor& ssq, torch::Tensor& out, int lstart, float eps,
                   const __nv_bfloat16* prew, float pre_eps) {
  run_gemms<NT, NT2>(x, ids, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, lstart, prew, pre_eps);
  run_combine(ids, tw, normw1, y, ssq, out, lstart, eps);
}

// x [M, 4096] bf16 (the pre-expert-normed MoE input), ids [M, 8] int32 global expert ids, tw [M, 8] fp32 routing
// weights; w13q / w2q the repacked local experts, gs13 / gs2 [32] fp32 global scales, normw1 [4096] fp32 the
// post-expert norm's effective weight. Returns sum over local routes of tw * rmsnorm(normw1 * expert(x)), bf16.
torch::Tensor moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
                          torch::Tensor w13q, torch::Tensor gs13,
                          torch::Tensor w2q, torch::Tensor gs2,
                          torch::Tensor normw1, int64_t nt, int64_t lstart, double eps,
                          c10::optional<torch::Tensor> pre_norm_w, double pre_eps,
                          c10::optional<torch::Tensor> out_opt) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.size(1) == 4096, "x");
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous() && ids.size(0) == x.size(0) && ids.size(1) == 8, "ids");
  TORCH_CHECK(tw.scalar_type() == torch::kFloat32 && tw.is_contiguous() && tw.size(0) == x.size(0) && tw.size(1) == 8, "tw");
  const int M = x.size(0);
  auto opts = x.options();
  // out_opt: caller-owned storage for the result (e.g. the all-reduce plane's staging view)
  TORCH_CHECK(!out_opt.has_value() || (out_opt->is_cuda() && out_opt->scalar_type() == torch::kBFloat16 &&
              out_opt->is_contiguous() && out_opt->dim() == 2 && out_opt->size(0) == M && out_opt->size(1) == 4096), "out");
  auto out = out_opt.has_value() ? *out_opt : torch::empty({(int64_t)M, 4096}, opts);
  if (M == 0) return out;
  const int64_t PR = (int64_t)M * 8 + (nt >= 32 ? 224 : 0);  // pair rows, padded per expert in the canonical layout
  auto xs = torch::empty({PR, 4096}, opts);
  auto inter = torch::empty({PR, 4096}, opts);
  auto y = torch::empty({(int64_t)M * 8, 4096}, opts);
  auto ssq = torch::empty({(int64_t)M * 8}, opts.dtype(torch::kFloat32));
  const float e = (float)eps, pre_e = (float)pre_eps;
  const __nv_bfloat16* prew = nullptr;
  if (pre_norm_w.has_value()) {
    TORCH_CHECK(pre_norm_w->scalar_type() == torch::kBFloat16 && pre_norm_w->is_contiguous() && pre_norm_w->numel() == 4096, "pre_norm_w");
    prew = reinterpret_cast<const __nv_bfloat16*>(pre_norm_w->data_ptr());
  }
  if (nt == 168) run_nt<16, 8>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart, e, prew, pre_e);
  else if (nt == 16) run_nt<16>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart, e, prew, pre_e);
  else if (nt == 32) run_nt<32>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart, e, prew, pre_e);
  else if (nt == 3264) run_nt<32, 64>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart, e, prew, pre_e);
  else if (nt == 64) run_nt<64>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart, e, prew, pre_e);
  else if (nt == 128) run_nt<128>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart, e, prew, pre_e);
  else if (nt == 256) {
    run_gemms_wide(x, ids, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, (int)lstart, prew, pre_e);
    run_combine(ids, tw, normw1, y, ssq, out, (int)lstart, e);
  }
  else TORCH_CHECK(false, "unsupported token chunk configuration ", nt);
  return out;
}

// Expert-parallel load balancing for large (prefill) batches. Every rank holds the same global top-k ids, so every
// rank derives the same plan: a greedy pass moves whole experts from the most loaded rank (by routed rows) to the
// least loaded one while that lowers the maximum. A rank computes its kept experts from its own weights and its
// imported ones from a scratch copy read over NVLink from the owner; one combine sums both groups' routes in FP32
// and rounds the rank's partial to BF16 once, as the unbalanced path does. Which rank computes a route changes only
// how the partials group before the cross-rank reduction.
constexpr int kBalSentinel = 1 << 20;

// plan int32 [256 + 256 + 8 * S]: new owner rank per expert, slot on that rank (-1: kept by its owner), and each
// rank's imported expert ids per slot (-1: unused).
__global__ void __launch_bounds__(1024) ep_plan_kernel(const int* __restrict__ ids, int n, int min_routes, int S,
                                                       int* __restrict__ plan) {
  __shared__ int cnt[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) cnt[i] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {  // n = 8 * tokens
    const int4 v = __ldg(reinterpret_cast<const int4*>(ids) + i);
    if ((unsigned)v.x < 256u) atomicAdd(&cnt[v.x], 1);
    if ((unsigned)v.y < 256u) atomicAdd(&cnt[v.y], 1);
    if ((unsigned)v.z < 256u) atomicAdd(&cnt[v.z], 1);
    if ((unsigned)v.w < 256u) atomicAdd(&cnt[v.w], 1);
  }
  __syncthreads();
  int* owner = plan;
  int* slot = plan + 256;
  int* imp = plan + 512;
  for (int i = threadIdx.x; i < 256; i += blockDim.x) { owner[i] = i >> 5; slot[i] = -1; }
  for (int i = threadIdx.x; i < 8 * S; i += blockDim.x) imp[i] = -1;
  __syncthreads();
  if (threadIdx.x >= 32) return;
  // One warp runs the greedy pass; lane l evaluates expert 32 * hi + l, and ties keep the lowest expert id.
  const int lane = threadIdx.x;
  long long load[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    long long v = cnt[32 * r + lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    load[r] = v;
  }
  long long total = 0;
#pragma unroll
  for (int r = 0; r < 8; ++r) total += load[r];
  int nimp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < 8 * S; ++it) {
    int hi = 0, lo = 0;
#pragma unroll
    for (int r = 1; r < 8; ++r) {
      if (load[r] > load[hi]) hi = r;
      if (load[r] < load[lo]) lo = r;
    }
    // gap in units of 8 * routes to stay integral: mean = total / 8
    const long long gap = min(8 * load[hi] - total, total - 8 * load[lo]);
    if (gap <= 8LL * min_routes || nimp[lo] >= S) break;
    const int e = hi * 32 + lane;
    const long long c8 = 8LL * cnt[e];
    const bool ok = owner[e] == hi && cnt[e] >= min_routes && c8 <= 2 * gap;
    long long key = ok ? ((c8 > gap ? c8 - gap : gap - c8) << 5) | lane : LLONG_MAX;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) key = min(key, __shfl_xor_sync(0xffffffffu, key, o));
    if (key == LLONG_MAX) break;
    const int best = hi * 32 + (int)(key & 31);
    if (load[lo] + cnt[best] >= load[hi]) break;
    load[hi] -= cnt[best];
    load[lo] += cnt[best];
    if (lane == 0) {
      owner[best] = lo;
      slot[best] = nimp[lo];
      imp[lo * S + nimp[lo]] = best;
    }
    __syncwarp();
    ++nimp[lo];
  }
}

// keep: ids of the routes this rank computes from its own weights (others -> sentinel); imp: slot of the routes it
// computes from imported experts; loc: 0 for every route this rank computes.
__global__ void ep_remap_kernel(const int* __restrict__ ids, const int* __restrict__ plan, int n, int rank,
                                int* __restrict__ keep, int* __restrict__ imp, int* __restrict__ loc) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int e = __ldg(ids + i);
  const bool valid = (unsigned)e < 256u;
  const int o = valid ? __ldg(plan + e) : -1;
  const bool own = valid && (e >> 5) == rank;
  keep[i] = (o == rank && own) ? e : kBalSentinel;
  imp[i] = (o == rank && !own) ? __ldg(plan + 256 + e) : kBalSentinel;
  loc[i] = (o == rank) ? 0 : kBalSentinel;
}

struct PeerPtrs { const unsigned char* w13[8]; const unsigned char* w2[8]; const float* g13[8]; const float* g2[8]; };

// Copy this rank's imported experts (packed codes + scales, global scales) from their owners into the scratch slots.
// Few CTAs of kCopyThreads threads: a copy CTA and a wide GEMM CTA (384 threads x 168 registers) do not fit one SM's
// register file together, so every SM a copy CTA sits on starts its GEMM1 CTA only when the copy has finished.
// A peer read over NVLink is latency-bound per thread, so each thread keeps kCopyInFlight 16-byte loads in flight
// (8xH200, one 27 MB expert: 489 us with 1, 160 us with 4 in 4 CTAs of 1024 threads).
constexpr int kCopyThreads = 1024;
constexpr int kCopyInFlight = 4;
__global__ void __launch_bounds__(kCopyThreads) ep_copy_kernel(const int* __restrict__ plan, PeerPtrs peers, int rank, int S,
                                                      long long b13, long long b2, unsigned char* __restrict__ w13s,
                                                      unsigned char* __restrict__ w2s, float* __restrict__ g13s,
                                                      float* __restrict__ g2s) {
  const int s = blockIdx.y;
  const int e = __ldg(plan + 512 + rank * S + s);
  if (e < 0) return;
  const int src = e >> 5, le = e & 31;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    g13s[s] = peers.g13[src][le];
    g2s[s] = peers.g2[src][le];
  }
  const long long n13 = b13 / 16, n2 = b2 / 16;
  const uint4* a13 = reinterpret_cast<const uint4*>(peers.w13[src] + le * b13);
  const uint4* a2 = reinterpret_cast<const uint4*>(peers.w2[src] + le * b2);
  uint4* d13 = reinterpret_cast<uint4*>(w13s + s * b13);
  uint4* d2 = reinterpret_cast<uint4*>(w2s + s * b2);
  const long long stride = (long long)gridDim.x * blockDim.x, n = n13 + n2;
  auto from = [&](long long i) { return i < n13 ? a13 + i : a2 + (i - n13); };
  auto to = [&](long long i) { return i < n13 ? d13 + i : d2 + (i - n13); };
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + (kCopyInFlight - 1) * stride < n; i += kCopyInFlight * stride) {
    uint4 v[kCopyInFlight];
#pragma unroll
    for (int u = 0; u < kCopyInFlight; ++u) v[u] = __ldcs(from(i + u * stride));
#pragma unroll
    for (int u = 0; u < kCopyInFlight; ++u) *to(i + u * stride) = v[u];
  }
  for (; i < n; i += stride) *to(i) = __ldcs(from(i));
}

// push_ptrs (every rank's y address first): the rows of M row-sharded tokens go to their tokens' ranks.
static RoutePush route_push(const c10::optional<torch::Tensor>& push_ptrs, int M) {
  RoutePush rp{};
  if (push_ptrs.has_value()) {
    TORCH_CHECK(!push_ptrs->is_cuda() && push_ptrs->scalar_type() == torch::kInt64 && push_ptrs->numel() == 16 && M % 8 == 0, "push_ptrs");
    for (int r = 0; r < 8; ++r) rp.y[r] = (uint64_t)push_ptrs->data_ptr<int64_t>()[r];
    rp.crows = M / 8;
  }
  return rp;
}

// Group 1 (the kept local experts, own weights) of a balanced call. Returns the buffers group 2 continues in:
// {xs, inter, y, ssq}. The caller then waits for the scratch copy and calls moe_forward_balanced_end.
std::vector<torch::Tensor> moe_forward_balanced_begin(torch::Tensor x, torch::Tensor keep, torch::Tensor w13q,
                                                      torch::Tensor gs13, torch::Tensor w2q, torch::Tensor gs2,
                                                      torch::Tensor normw1, int64_t nt, int64_t lstart,
                                                      c10::optional<torch::Tensor> pre_norm_w, double pre_eps,
                                                      c10::optional<torch::Tensor> y_buf,
                                                      c10::optional<torch::Tensor> ssq_buf,
                                                      c10::optional<torch::Tensor> push_ptrs) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.size(1) == 4096, "x");
  TORCH_CHECK(keep.scalar_type() == torch::kInt32 && keep.is_contiguous() && keep.size(0) == x.size(0), "keep");
  TORCH_CHECK(nt == 64 || nt == 128 || nt == 256, "the balanced path runs the prefill token chunks");
  const int M = x.size(0);
  auto opts = x.options();
  const int64_t PR = (int64_t)M * 8 + 224;
  auto xs = torch::empty({PR, 4096}, opts);
  auto inter = torch::empty({PR, 4096}, opts);
  // y / ssq given by the caller are buffers its peers can read (the cross-rank pull combine).
  torch::Tensor y, ssq;
  if (y_buf.has_value() && ssq_buf.has_value()) {
    y = *y_buf;
    ssq = *ssq_buf;
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16 && y.is_contiguous() && y.dim() == 2 && y.size(0) == (int64_t)M * 8 && y.size(1) == 4096, "y_buf");
    TORCH_CHECK(ssq.scalar_type() == torch::kFloat32 && ssq.is_contiguous() && ssq.numel() == (int64_t)M * 8, "ssq_buf");
  } else {
    y = torch::empty({(int64_t)M * 8, 4096}, opts);
    ssq = torch::empty({(int64_t)M * 8}, opts.dtype(torch::kFloat32));
  }
  const __nv_bfloat16* prew = nullptr;
  if (pre_norm_w.has_value()) prew = reinterpret_cast<const __nv_bfloat16*>(pre_norm_w->data_ptr());
  const RoutePush dst = route_push(push_ptrs, M);
  const RoutePush* rp = dst.crows ? &dst : nullptr;
  if (nt == 64) run_gemms<64>(x, keep, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, (int)lstart, prew, (float)pre_eps, rp);
  else if (nt == 256) run_gemms_wide(x, keep, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, (int)lstart, prew, (float)pre_eps, rp);
  else run_gemms<128>(x, keep, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, (int)lstart, prew, (float)pre_eps, rp);
  return {xs, inter, y, ssq};
}

// Group 2 (the imported experts, scratch weights, slot ids with lstart 0), then one combine over every route this
// rank computes (loc == 0). The second prep is an ordinary launch, so it starts after group 1's GEMM2 has finished
// with the shared staging buffers; each prep zeroes only its own routes' sums of squares (a route belongs to one
// group), so both groups share y and ssq.
torch::Tensor moe_forward_balanced_end(torch::Tensor x, torch::Tensor imp, torch::Tensor loc, torch::Tensor tw,
                                       torch::Tensor w13s, torch::Tensor gs13s, torch::Tensor w2s, torch::Tensor gs2s,
                                       torch::Tensor normw1, std::vector<torch::Tensor> bufs, int64_t nt, double eps,
                                       c10::optional<torch::Tensor> pre_norm_w, double pre_eps, bool combine,
                                       c10::optional<torch::Tensor> push_ptrs) {
  TORCH_CHECK(bufs.size() == 4, "bufs");
  TORCH_CHECK(tw.scalar_type() == torch::kFloat32 && tw.is_contiguous() && tw.size(0) == x.size(0), "tw");
  const int M = x.size(0);
  torch::Tensor xs = bufs[0], inter = bufs[1], y = bufs[2], ssq = bufs[3];
  const __nv_bfloat16* prew = nullptr;
  if (pre_norm_w.has_value()) prew = reinterpret_cast<const __nv_bfloat16*>(pre_norm_w->data_ptr());
  const RoutePush dst = route_push(push_ptrs, M);
  const RoutePush* rp = dst.crows ? &dst : nullptr;
  if (nt == 64) run_gemms<64>(x, imp, w13s, gs13s, w2s, gs2s, normw1, xs, inter, y, ssq, 0, prew, (float)pre_eps, rp);
  else if (nt == 256) run_gemms_wide(x, imp, w13s, gs13s, w2s, gs2s, normw1, xs, inter, y, ssq, 0, prew, (float)pre_eps, rp);
  else run_gemms<128>(x, imp, w13s, gs13s, w2s, gs2s, normw1, xs, inter, y, ssq, 0, prew, (float)pre_eps, rp);
  if (!combine) return torch::empty({0, 4096}, x.options());  // the caller combines across ranks
  auto out = torch::empty({(int64_t)M, 4096}, x.options());
  run_combine(loc, tw, normw1, y, ssq, out, 0, (float)eps);
  return out;
}

// The rows [rank * M / 8, (rank + 1) * M / 8) of the expert sum of a balanced call whose ranks all skipped their
// combine: every route's row comes from its plan owner's y / ssq (peer_ptrs: 8 y addresses, then 8 ssq addresses).
// The caller has synchronized the ranks after their GEMMs.
torch::Tensor moe_pull_combine_rows(torch::Tensor ids, torch::Tensor plan, torch::Tensor tw, torch::Tensor normw1,
                                    torch::Tensor peer_ptrs, int64_t rank, double eps, bool pushed) {
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt32 && ids.is_contiguous() && ids.dim() == 2 && ids.size(1) == 8, "ids");
  TORCH_CHECK(tw.scalar_type() == torch::kFloat32 && tw.is_contiguous() && tw.size(0) == ids.size(0), "tw");
  TORCH_CHECK(!peer_ptrs.is_cuda() && peer_ptrs.scalar_type() == torch::kInt64 && peer_ptrs.numel() == 16, "peer_ptrs");
  const int64_t M = ids.size(0);
  TORCH_CHECK(M % 8 == 0 && rank >= 0 && rank < 8, "row shard");
  const int rows = (int)(M / 8);
  PullPtrs pp;
  const int64_t* a = peer_ptrs.data_ptr<int64_t>();
  for (int r = 0; r < 8; ++r) {
    pp.y[r] = reinterpret_cast<const __nv_bfloat16*>(a[r]);
    pp.ssq[r] = reinterpret_cast<const float*>(a[8 + r]);
  }
  auto out = torch::empty({(int64_t)rows, 4096}, torch::TensorOptions().dtype(torch::kBFloat16).device(ids.device()));
  moe_pull_combine<<<rows * 8, 64, 0, at::cuda::getCurrentCUDAStream()>>>(
      pp, ids.data_ptr<int>(), plan.data_ptr<int>(), tw.data_ptr<float>(), normw1.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)(rank * rows), (float)eps, pushed ? pp.y[rank] : nullptr);
  return out;
}

torch::Tensor ep_balance_plan(torch::Tensor ids, int64_t min_routes, int64_t S) {
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt32 && ids.is_contiguous() && ids.numel() % 4 == 0, "ids");
  auto plan = torch::empty({512 + 8 * S}, ids.options());
  ep_plan_kernel<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int>(), (int)ids.numel(),
                                                                   (int)min_routes, (int)S, plan.data_ptr<int>());
  return plan;
}

std::vector<torch::Tensor> ep_balance_remap(torch::Tensor ids, torch::Tensor plan, int64_t rank) {
  auto keep = torch::empty_like(ids), imp = torch::empty_like(ids), loc = torch::empty_like(ids);
  const int n = ids.numel();
  ep_remap_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), plan.data_ptr<int>(), n, (int)rank, keep.data_ptr<int>(), imp.data_ptr<int>(),
      loc.data_ptr<int>());
  return {keep, imp, loc};
}

void ep_balance_copy(torch::Tensor plan, torch::Tensor peer_ptrs, int64_t rank, int64_t S, int64_t b13, int64_t b2,
                     torch::Tensor w13s, torch::Tensor w2s, torch::Tensor gs13s, torch::Tensor gs2s, int64_t blocks) {
  TORCH_CHECK(peer_ptrs.device().is_cpu() && peer_ptrs.scalar_type() == torch::kInt64 && peer_ptrs.numel() == 32, "peers");
  TORCH_CHECK(b13 % 16 == 0 && b2 % 16 == 0, "16-byte expert strides");
  PeerPtrs p;
  const int64_t* v = peer_ptrs.data_ptr<int64_t>();
  for (int r = 0; r < 8; ++r) {
    p.w13[r] = reinterpret_cast<const unsigned char*>(v[r]);
    p.w2[r] = reinterpret_cast<const unsigned char*>(v[8 + r]);
    p.g13[r] = reinterpret_cast<const float*>(v[16 + r]);
    p.g2[r] = reinterpret_cast<const float*>(v[24 + r]);
  }
  ep_copy_kernel<<<dim3((unsigned)blocks, (unsigned)S), kCopyThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      plan.data_ptr<int>(), p, (int)rank, (int)S, b13, b2, w13s.data_ptr<unsigned char>(),
      w2s.data_ptr<unsigned char>(), gs13s.data_ptr<float>(), gs2s.data_ptr<float>());
}
