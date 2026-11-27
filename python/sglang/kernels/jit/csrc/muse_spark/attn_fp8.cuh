#include <cute/arch/mma_sm90_gmma.hpp>
namespace ATTN_NS {
using namespace sglang;
constexpr int kTok = 8, kGqa = 8, kRows = 64, kD = 64, kBN = 128, kNJ = 16, kKC = 4, kThreads = 128, kMaxB = 32;
constexpr int kOffK = 4096, kOffV8 = kOffK + 2 * 8192, kOffVT = kOffV8 + 2 * 8192, kOffMeta = kOffVT + 8192;
constexpr int kSmem = kOffMeta + 4 * (4 * kMaxB + 2);
struct Params {
  const uint8_t *q, *k_cache, *v_cache;
  const int *page_table, *cache_seqlens;
  __nv_bfloat16* out;
  float *o_part, *lse_part;
  int* nsplits;
  int batch, pt_stride, kv_heads, window, items;
  float scale_log2, ng_eps;
  const __nv_bfloat16* gate;
  int64_t gate_stride;
  int ng8;
};
#define ATTN_ASM(s) asm volatile(s "\n" ::: "memory")
template <int N>
SGL_DEVICE void fence_regs(float (&r)[N]) {
  for (int i = 0; i < N; ++i) cute::warpgroup_fence_operand(r[i]);
}
#define ATTN_F1(name, op) \
  SGL_DEVICE float name(float x) { float y; asm(op " %0, %1;" : "=f"(y) : "f"(x)); return y; }
ATTN_F1(ex2, "ex2.approx.ftz.f32")
ATTN_F1(rcp, "rcp.approx.ftz.f32")
SGL_DEVICE uint32_t e4m3x4(float x0, float x1, float x2, float x3) { return e4m3x2(x0, x1) | e4m3x2(x2, x3) << 16; }
SGL_DEVICE int cdiv(int a, int b) { return (a + b - 1) / b; }
SGL_DEVICE void pack_p(const float (&s)[64], uint32_t (&a)[kKC][4]) {
  for (int kc = 0; kc < kKC; ++kc) {
    const float* q = s + 16 * kc;
    a[kc][0] = e4m3x4(q[0], q[1], q[4], q[5]);
    a[kc][1] = e4m3x4(q[2], q[3], q[6], q[7]);
    a[kc][2] = e4m3x4(q[8], q[9], q[12], q[13]);
    a[kc][3] = e4m3x4(q[10], q[11], q[14], q[15]);
  }
}
// 1 / l, or 0 for an empty (or NaN) row
SGL_DEVICE float row_inv(float& sum) {
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  return sum == 0.f || sum != sum ? 0.f : rcp(sum);
}
// o / l (fp32); quad lane 0 also writes the natural-log LSE
SGL_DEVICE void store_part(float* o_part, float* lse_part, size_t row, const float (&o)[32], int i, float inv,
                           float sum, float m, float sl2) {
  float4* d4 = reinterpret_cast<float4*>(o_part + row * kD + 16 * (threadIdx.x & 3));
  for (int x = 2 * i; x < 2 * i + 2; ++x, d4 += 2) {
    d4[0] = make_float4(o[x] * inv, o[4 + x] * inv, o[8 + x] * inv, o[12 + x] * inv);
    d4[1] = make_float4(o[16 + x] * inv, o[20 + x] * inv, o[24 + x] * inv, o[28 + x] * inv);
  }
  if ((threadIdx.x & 3) == 0)
    lse_part[row] =
        sum == 0.f || sum != sum ? -INFINITY : m * (sl2 * 0.6931471805599453f) + __logf(sum * (1.f / 256.f));
}
// rejected keys -> -inf
template <typename F>
SGL_DEVICE void mask_scores(float (&s)[64], int kb, int qpos0, F keep) {
  for (int x = 0; x < 64; ++x) {
    const int key = kb + (x >> 2) * 8 + int(threadIdx.x & 3) * 2 + (x & 1), qpos = qpos0 + ((x >> 1) & 1);
    if (!keep(key, qpos)) s[x] = -INFINITY;
  }
}
// so = ex2(m_old - m_new) before the exps (0 or 1 for an empty row) so no vote sits between max and exps
SGL_DEVICE bool softmax_step(float (&s)[64], float (&m)[2], float (&l)[2], float (&so)[2], float sl2) {
  bool grew = false;
  for (int i = 0; i < 2; ++i) {
    float r[kNJ];
    for (int jn = 0; jn < kNJ; ++jn) r[jn] = fmaxf(s[jn * 4 + i * 2], s[jn * 4 + i * 2 + 1]);
    for (int jn = 0; jn < 8; ++jn) r[jn] = fmaxf(r[jn], r[jn + 8]);
    for (int jn = 0; jn < 4; ++jn) r[jn] = fmaxf(r[jn], r[jn + 4]);
    float mx = fmaxf(fmaxf(m[i], fmaxf(r[0], r[2])), fmaxf(r[1], r[3]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float mc = mx == -INFINITY ? 0.f : mx, msc = mc * sl2 - 8.f;
    grew |= mx != m[i];
    so[i] = ex2((m[i] - mc) * sl2);
    m[i] = mx;
    float sum = l[i] * so[i];
    for (int jn = 0; jn < kNJ; ++jn) {
      for (int c = 0; c < 2; ++c) {
        const float e = ex2(fmaf(s[jn * 4 + i * 2 + c], sl2, -msc));
        s[jn * 4 + i * 2 + c] = e;
        sum += e;
      }
    }
    l[i] = sum;
  }
  return __any_sync(0xffffffffu, grew);
}
SGL_DEVICE float split_weight(float lse, float mc) {
  float d;
  asm("sub.ftz.f32 %0, %1, %2;\nmul.ftz.f32 %0, %0, 0f3FB8AA3B;\n" : "=f"(d) : "f"(lse), "f"(mc));
  return ex2(d);
}
// mc = max lse (0 if -inf); inv = 1 / sum of split weights (0 if empty or NaN)
template <int N, typename F>
SGL_DEVICE float split_norm(F lse, int i, int n, float& inv) {
  float mx = -INFINITY, sum = 0.f;
  for (int s = i; s < n; s += N) mx = fmaxf(mx, lse(s));
  mx = device::warp::reduce_max<N>(mx);
  const float mc = mx == -INFINITY ? 0.f : mx;
  for (int s = i; s < n; s += N) sum += split_weight(lse(s), mc);
  sum = device::warp::reduce_sum<N>(sum);
  inv = sum == 0.f || sum != sum ? 0.f : rcp(sum);
  return mc;
}
template <size_t... I>
SGL_DEVICE void wgmma_qk_(float* d, uint64_t a, uint64_t b, int acc, std::index_sequence<I...>) {
  cute::SM90::GMMA::MMA_64x128x32_F32E4M3E4M3_SS_TN<>::fma(a, b, d[I]..., cute::SM90::GMMA::ScaleOut(acc));
}
// two k32 steps: descriptor + 2 = 32 B
SGL_DEVICE void wgmma_qk(float (&d)[64], uint64_t a, uint64_t b) {
  wgmma_qk_(d, a, b, 0, std::make_index_sequence<64>{});
  wgmma_qk_(d, a + 2, b + 2, 1, std::make_index_sequence<64>{});
}
template <size_t... I>
SGL_DEVICE void wgmma_pv_(float* d, const uint32_t* a, uint64_t b, std::index_sequence<I...>) {
  cute::SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_RS_TN<>::fma(a[0], a[1], a[2], a[3], b, d[I]...);
}
SGL_DEVICE void wgmma_pv(float (&d)[32], const uint32_t (&a)[kKC][4], uint64_t b) {
  for (int kc = 0; kc < kKC; ++kc) wgmma_pv_(d, a[kc], b + 2 * kc, std::make_index_sequence<32>{});
}
SGL_DEVICE void transpose_v(uint32_t v8, uint32_t vt, int tid) {
  const int d8 = tid & 7, tq = (tid >> 3) & 3, sb = tq & 1, half = (tid >> 5) & 1, kc0 = tid >> 6;
  const uint32_t s01 = sb ? 0x1504u : 0x5140u, s23 = sb ? 0x3726u : 0x7362u;
  const uint32_t ld = v8 + (32 * kc0 + 16 * half + 2 * tq) * 64 + d8 * 8;
  const uint32_t st = vt + d8 * kBN + (((2 * kc0 + half) ^ d8) << 4) + 4 * tq;
  for (int rr = 0; rr < 2; ++rr) {
    uint32_t w[2][4], o[8];
    for (int e = 0; e < 4; ++e)
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(w[0][e]), "=r"(w[1][e])
                   : "r"(ld + 4096 * rr + 64 * (((e & 1) ^ sb) | ((e >> 1) << 3))));
    for (int x = 0; x < 2; ++x) {
      const uint32_t t0 = __byte_perm(w[x][0], w[x][1], s01), t1 = __byte_perm(w[x][0], w[x][1], s23);
      const uint32_t t2 = __byte_perm(w[x][2], w[x][3], s01), t3 = __byte_perm(w[x][2], w[x][3], s23);
      o[4 * x] = __byte_perm(t0, t2, 0x5410u);
      o[4 * x + 1] = __byte_perm(t0, t2, 0x7632u);
      o[4 * x + 2] = __byte_perm(t1, t3, 0x5410u);
      o[4 * x + 3] = __byte_perm(t1, t3, 0x7632u);
    }
    for (int i = 0; i < 8; ++i)
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"((rr ? st ^ 64u : st) + i * 8 * kBN), "r"(o[i]) : "memory");
  }
  ATTN_ASM("fence.proxy.async.shared::cta;");
}
SGL_DEVICE void plan(const Params& p, int* s_len, int* s_lo, int* s_ns, int* s_first) {
  const int lane = threadIdx.x & 31, H = p.kv_heads;
  int len = 0, lo = 0, nb = 0;
  if (lane < p.batch) {
    len = max(p.cache_seqlens[lane], 0);
    lo = p.window >= 0 ? min(max(0, len - kTok - p.window), len) : 0;
    nb = cdiv(len - lo, kBN);
  }
  int tot = nb;
  tot = device::warp::reduce_sum(tot);
  const int c = max(1, cdiv(H * tot, max(1, p.items - H * p.batch)));
  const int ns = lane < p.batch ? max(1, cdiv(nb, c)) : 0;
  const int incl = device::warp::inclusive_sum(H * ns, lane);
  if (lane < p.batch) s_len[lane] = len, s_lo[lane] = lo, s_ns[lane] = ns, s_first[lane] = incl - H * ns;
  if (lane == 31) s_first[kMaxB] = incl;
  if (lane == 0) s_first[kMaxB + 1] = c * kBN;
}
__global__ void __launch_bounds__(kThreads, 3) attn_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  int* const s_len = reinterpret_cast<int*>(smem + kOffMeta);
  int *const s_lo = s_len + kMaxB, *const s_ns = s_lo + kMaxB, *const s_first = s_ns + kMaxB;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (smem_u32(smem) & 1023u) __trap();
  if (warp == 0) plan(p, s_len, s_lo, s_ns, s_first);
  __syncthreads();
  const int total = s_first[kMaxB], chunk = s_first[kMaxB + 1];
  const uint32_t sQ = smem_u32(smem), sK = sQ + kOffK, sV8 = sQ + kOffV8, sVT = sQ + kOffVT;
  const float sl2 = p.scale_log2;
  const int slot_stride = p.kv_heads * kD, lrow = tid >> 2, lch = tid & 3;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int b = __popc(__ballot_sync(0xffffffffu, lane < p.batch && s_first[lane] <= item)) - 1;
    const int ns = s_ns[b], rel = item - s_first[b], h = rel / ns, L = s_len[b];
    const int ks = s_lo[b] + (rel - h * ns) * chunk, ke = min(L, ks + chunk);
    const int nblk = ke > ks ? cdiv(ke - ks, kBN) : 0;
    __syncthreads();
    const int* pt = p.page_table + size_t(b) * p.pt_stride;
    const uint32_t kdst = sK + lrow * 64 + ((lch ^ ((lrow >> 1) & 3)) << 4), vdst = sV8 + lrow * 64 + lch * 16;
    const uint8_t *ksrc = p.k_cache + h * kD + lch * 16, *vsrc = p.v_cache + h * kD + lch * 16;
    int sl[4];
    auto slots = [&](int blk) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int key = ks + blk * kBN + lrow + 32 * i;
        sl[i] = blk < nblk && key < ke ? pt[key] : -1;
      }
    };
    auto issue = [&](int blk, int part = 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (part && (ks + blk * kBN + lrow + 32 * i < L - kTok) != (part == 1)) continue;
        const size_t off = size_t(max(sl[i], 0)) * slot_stride;
        cp_async16(kdst + (blk & 1) * 8192 + 2048 * i, ksrc + off, sl[i]);
        cp_async16(vdst + (blk & 1) * 8192 + 2048 * i, vsrc + off, sl[i]);
      }
    };
    slots(0);
    if (item == int(blockIdx.x)) {
      // Committed rows load pre-wait: their writers wait before triggering, page table/seqlens predate the graph,
      // rows < L - 8 are not written this step. Early trigger is safe: the merge kernel waits for grid completion.
      const bool early = nblk > 0 && L > kTok + 1;
      if (early) issue(0, 1);
      ATTN_ASM("griddepcontrol.wait;");
      ATTN_ASM("griddepcontrol.launch_dependents;");
      if (blockIdx.x == 0 && tid < p.batch) p.nsplits[tid] = s_ns[tid], p.nsplits[kMaxB + tid] = s_first[tid];
      if (nblk > 0) issue(0, early ? 2 : 0);
    } else if (nblk > 0) {
      issue(0);
    }
    for (int r = lrow; r < kRows; r += 32) {
      const uint8_t* src = p.q + (size_t(b * kTok + (r >> 3)) * p.kv_heads * kGqa + h * kGqa + (r & 7)) * kD;
      cp_async16(sQ + r * 64 + ((lch ^ ((r >> 1) & 3)) << 4), src + lch * 16, 0);
    }
    ATTN_ASM("cp.async.commit_group;");
    slots(1);
    float o[32] = {}, m[2] = {-INFINITY, -INFINITY}, l[2] = {};
    const int qpos0 = L - kTok + 2 * warp;
    for (int j = 0; j < nblk; ++j) {
      ATTN_ASM("cp.async.wait_group 0;");
      ATTN_ASM("fence.proxy.async.shared::cta;");
      __syncthreads();
      const uint32_t kst = sK + (j & 1) * 8192;
      float s[64];
      cute::warpgroup_arrive();
      wgmma_qk(s, gmma_desc(sQ, 512, 2), gmma_desc(kst, 512, 2));
      cute::warpgroup_commit_batch();
      if (j + 1 < nblk) issue(j + 1);
      ATTN_ASM("cp.async.commit_group;");
      slots(j + 2);
      cute::warpgroup_wait<0>();
      fence_regs(s);
      fence_regs(o);
      const int kb = ks + j * kBN;
      if (kb + kBN > ke || kb + kBN - 1 > L - kTok || (p.window >= 0 && kb < L - 1 - p.window))
        mask_scores(s, kb, qpos0, [&](int key, int q) {
          return key < ke && key <= q && (p.window < 0 || key >= q - p.window);
        });
      transpose_v(sV8 + (j & 1) * 8192, sVT, tid);
      float so[2];
      softmax_step(s, m, l, so, sl2);
#pragma unroll
      for (int x = 0; x < 32; ++x) o[x] *= so[(x >> 1) & 1];
      uint32_t pa[kKC][4];
      pack_p(s, pa);
      __syncthreads();
      cute::warpgroup_arrive();
      wgmma_pv(o, pa, gmma_desc(sVT, 8 * kBN, 1));
      cute::warpgroup_commit_batch();
      cute::warpgroup_wait<0>();
      fence_regs(o);
    }
    ATTN_ASM("cp.async.wait_group 0;");
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float inv = row_inv(l[i]);
      const int r = warp * 16 + i * 8 + (lane >> 2);
      store_part(p.o_part, p.lse_part, size_t(item) * kRows + r, o, i, inv, l[i], m[i], sl2);
    }
  }
}
SGL_DEVICE void merge_out(const Params& p, float4 r, size_t tok, int qh, int col, unsigned mask, bool live) {
  __nv_bfloat162 lo = __floats2bfloat162_rn(r.x, r.y), hi = __floats2bfloat162_rn(r.z, r.w);
  if (p.gate != nullptr) {
    const float2 xl = __bfloat1622float2(lo), xh = __bfloat1622float2(hi);
    float ss = fmaf(xh.y, xh.y, fmaf(xh.x, xh.x, fmaf(xl.y, xl.y, xl.x * xl.x)));
    if (p.ng8) {
      float n[4] = {xl.x, xl.y, xh.x, xh.y};
      for (int e = 0; e < 4; ++e) ss = fmaf(n[e] = __shfl_down_sync(mask, n[e], 1, 16), n[e], ss);
      ss = device::warp::reduce_sum<16, 2>(ss, mask);
      ss = __shfl_sync(mask, ss, col & ~1, 16);
    } else {
      ss = device::warp::reduce_sum<16>(ss, mask);
    }
    const float rstd = rsqrtf(ss / float(kD) + p.ng_eps);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(p.gate + tok * p.gate_stride + qh * kD + col * 4);
    const float2 gl = __bfloat1622float2(g2[0]), gh = __bfloat1622float2(g2[1]);
    auto sg = [](float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); };
    lo = __floats2bfloat162_rn(xl.x * rstd * sg(gl.x), xl.y * rstd * sg(gl.y));
    hi = __floats2bfloat162_rn(xh.x * rstd * sg(gh.x), xh.y * rstd * sg(gh.y));
  }
  __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(p.out + (tok * p.kv_heads * kGqa + qh) * kD + col * 4);
  if (live) dst[0] = lo, dst[1] = hi;
}
constexpr int kMergeThreads = 128, kGroups = kMergeThreads / 16, kPre = 4;
__global__ void __launch_bounds__(kMergeThreads) merge_kernel(const Params p) {
  ATTN_ASM("griddepcontrol.wait;");
  const int row = blockIdx.x % kRows, bh = blockIdx.x / kRows, b = bh / p.kv_heads, h = bh % p.kv_heads;
  const int tid = threadIdx.x, col = tid & 15, grp = tid >> 4, t = row >> 3, qh = h * kGqa + (row & 7);
  __shared__ float s_w[1024];
  __shared__ float4 s_acc[kGroups][16];
  const int ns = p.nsplits[b], base = p.nsplits[kMaxB + b] + h * ns;
  const float* src = p.o_part + (size_t(base) * kRows + row) * kD + col * 4;
  float4 acc{}, pre[kPre];
  auto load = [&](int s0) {
    for (int u = 0; u < kPre; ++u) {
      const int s = s0 + u * kGroups;
      pre[u] = s < ns ? ldv<float4>(src + size_t(s) * kRows * kD) : float4{};
    }
  };
  load(grp);
  for (int i = tid; i < ns; i += kMergeThreads) s_w[i] = p.lse_part[size_t(base + i) * kRows + row];
  __syncthreads();
  if (tid < 32) {
    float inv;
    const float mc = split_norm<32>([&](int s) { return s_w[s]; }, tid, ns, inv);
    for (int s = tid; s < ns; s += 32)
      asm("mul.ftz.f32 %0, %1, %2;\n" : "=f"(s_w[s]) : "f"(split_weight(s_w[s], mc)), "f"(inv));
  }
  __syncthreads();
  for (int s = grp; s < ns; s += kPre * kGroups) {
    if (s != grp) load(s);
    for (int u = 0; u < kPre; ++u) {
      if (s + u * kGroups >= ns) break;
      const float w = s_w[s + u * kGroups];
      acc.x += w * pre[u].x, acc.y += w * pre[u].y, acc.z += w * pre[u].z, acc.w += w * pre[u].w;
    }
  }
  s_acc[grp][col] = acc;
  __syncthreads();
  if (tid >= 16) return;
  float4 r = s_acc[0][tid];
  for (int g = 1; g < kGroups; ++g) r.x += s_acc[g][tid].x, r.y += s_acc[g][tid].y, r.z += s_acc[g][tid].z,
                                    r.w += s_acc[g][tid].w;
  merge_out(p, r, size_t(b * kTok + t), qh, tid, 0x0000ffffu, true);
}
// half-warp per row; summed in split order (fp32, rounding order differs from merge_kernel's)
constexpr int kMergeRowThreads = 256, kMergeRows = kMergeRowThreads / 16, kRowPre = 8;
__global__ void __launch_bounds__(kMergeRowThreads) merge_rows_kernel(const Params p) {
  ATTN_ASM("griddepcontrol.wait;");
  const int tid = threadIdx.x, col = tid & 15, R = blockIdx.x * kMergeRows + (tid >> 4);
  const bool live = R < p.batch * p.kv_heads * kRows;
  const int Rc = live ? R : 0, row = Rc % kRows, bh = Rc / kRows, b = bh / p.kv_heads, h = bh % p.kv_heads;
  const int t = row >> 3, qh = h * kGqa + (row & 7);
  const int ns = p.nsplits[b], base = p.nsplits[kMaxB + b] + h * ns;
  const float* lse = p.lse_part + size_t(base) * kRows + row;
  const float* src = p.o_part + (size_t(base) * kRows + row) * kD + col * 4;
  auto ls = [&](int s) { return lse[size_t(s) * kRows]; };
  float inv;
  const float mc = split_norm<16>(ls, col, ns, inv);
  float4 r = make_float4(-0.f, -0.f, -0.f, -0.f);
  for (int s0 = 0; s0 < ns; s0 += kRowPre) {
    float4 v[kRowPre];
    for (int u = 0; u < kRowPre; ++u)
      v[u] = s0 + u < ns ? ldv<float4>(src + size_t(s0 + u) * kRows * kD) : float4{};
    for (int u = 0; u < kRowPre; ++u) {
      if (s0 + u >= ns) break;
      float w;
      asm("mul.ftz.f32 %0, %1, %2;\n" : "=f"(w) : "f"(split_weight(ls(s0 + u), mc)), "f"(inv));
      r.x = __fadd_rn(r.x, __fmul_rn(w, v[u].x)), r.y = __fadd_rn(r.y, __fmul_rn(w, v[u].y));
      r.z = __fadd_rn(r.z, __fmul_rn(w, v[u].z)), r.w = __fadd_rn(r.w, __fmul_rn(w, v[u].w));
    }
  }
  merge_out(p, r, size_t(b * kTok + t), qh, col, 0xffffffffu, live);
}
constexpr int kPfStage = 3 * 8192, kPfS = 8, kPfDep = 4, kPfC = 3, kPfTile = 8 * kPfC, kPfQ = kPfC * 8192;
constexpr int kPfRows = 64 * kPfC, kPfMaxUnits = 2 * (16384 / kPfTile + kMaxB), kPfBar = kPfQ + kPfS * kPfStage;
constexpr int kPfMeta = 4 * (3 * kMaxB + 3 + kPfMaxUnits + 1), kPfSmem = kPfBar + 16 * kPfS + kPfMeta;
struct PfParams {
  const uint8_t *q, *k_cache, *v_cache;
  const int *page_table, *cache_seqlens;
  const int *cu_q, *nreq;
  __nv_bfloat16* out;
  float *o_part, *lse_part;
  int pt_stride, kv_heads, grid;
  float scale_log2;
  const uint4* g_src;
  uint8_t* g_mc;
  long long g_vecs;
};
struct PfUnit { int b, h, row0, ntok, q0, nb; };
SGL_DEVICE PfUnit pf_unit(const int* s_meta, int nreq, int u, int H) {
  PfUnit x;
  x.h = u % H;
  const int ti = u / H;
  int b = 0;
  for (int k = 1; k < nreq; ++k) b = s_meta[k] <= ti ? k : b;
  x.b = b;
  const int tok0 = (ti - s_meta[b]) * kPfTile, cu = s_meta[kMaxB + 1 + b];
  x.row0 = cu + tok0, x.ntok = min(kPfTile, s_meta[kMaxB + 2 + b] - cu - tok0), x.q0 = s_meta[2 * kMaxB + 2 + b] + tok0;
  x.nb = cdiv(x.q0 + x.ntok, kBN);
  return x;
}
SGL_DEVICE int pf_owner(long long x, long long W, int G) {
  int g = int(x * G / W);
  while (g + 1 < G && (W * (g + 1)) / G <= x) ++g;
  while (g > 0 && (W * g) / G > x) --g;
  return g;
}
SGL_DEVICE int pf_plan(const PfParams& p, int* s_meta, int nreq) {
  const int tid = threadIdx.x, lane = tid & 31, H = p.kv_heads;
  if (tid < 32) {
    const int cu = p.cu_q[tid], ext = tid < nreq ? p.cu_q[tid + 1] - cu : 0, nt = cdiv(ext, kPfTile);
    s_meta[kMaxB + 1 + tid] = cu;
    s_meta[2 * kMaxB + 2 + tid] = tid < nreq ? p.cache_seqlens[tid] - ext : 0;
    if (tid == 31) s_meta[2 * kMaxB + 1] = p.cu_q[32];
    const int incl = device::warp::inclusive_sum(nt, lane);
    s_meta[tid] = incl - nt;
    if (tid == 31) s_meta[kMaxB] = incl;
  }
  __syncthreads();
  int* const pre = s_meta + 3 * kMaxB + 3;
  const int U = min(s_meta[kMaxB] * H, kPfMaxUnits);
  for (int u = tid; u < U; u += blockDim.x) pre[u] = pf_unit(s_meta, nreq, u, H).nb;
  __syncthreads();
  if (tid < 32) {
    int carry = 0;
    for (int u0 = 0; u0 < U; u0 += 32) {
      const int v = u0 + lane < U ? pre[u0 + lane] : 0;
      const int incl = device::warp::inclusive_sum(v, lane);
      if (u0 + lane < U) pre[u0 + lane] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) pre[U] = carry;
  }
  __syncthreads();
  return U;
}
struct PfPiece { int u, j0, j1; };
SGL_DEVICE bool pf_next(const int* pre, int U, long long& x, long long end, int& u, PfPiece& pc) {
  while (u < U && pre[u + 1] <= x) ++u;
  if (x >= end || u >= U) return false;
  pc.u = u, pc.j0 = int(x - pre[u]), pc.j1 = int((end < pre[u + 1] ? end : static_cast<long long>(pre[u + 1])) - pre[u]);
  x = pre[u] + pc.j1;
  return true;
}
static_assert(56 * 128 + 152 * 128 * kPfC <= 65536, "setmaxnreg: producer 56 + consumers 152 fit the RF");
__global__ void __launch_bounds__(128 * (kPfC + 1), 1) pf_kernel(const PfParams p) {
  constexpr int kS = kPfS, kDep = kPfDep;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), t = tid & 127,
            warp = __shfl_sync(0xffffffffu, t >> 5, 0), lane = tid & 31, H = p.kv_heads;
  const uint32_t base = smem_u32(smem), full = base + kPfBar, empty = full + 8 * kS;
  int* const s_meta = reinterpret_cast<int*>(smem + kPfBar + 16 * kS);
  const int* const pre = s_meta + 3 * kMaxB + 3;
  if (base & 1023u) __trap();
  if (blockIdx.x >= p.grid) {
    mc_copy(p.g_src, p.g_mc, p.g_vecs, (blockIdx.x - p.grid) * blockDim.x + tid, (gridDim.x - p.grid) * blockDim.x);
    return;
  }
  const int nreq = *p.nreq;
  if (tid == 32) {
    for (int s = 0; s < kS; ++s) {
      mbar_init(full + 8 * s, 128);
      mbar_init(empty + 8 * s, 128 * kPfC);
    }
    ATTN_ASM("fence.mbarrier_init.release.cluster;");
  }
  const int U = pf_plan(p, s_meta, nreq);
  const long long W = pre[U], x0 = W * blockIdx.x / p.grid, x1 = W * (blockIdx.x + 1) / p.grid;
  const int lrow = t >> 2, lch = t & 3;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    const int slot_stride = H * kD;
    long long x = x0;
    int u = 0, j = 0, g = 0;
    PfPiece pc{};
    PfUnit it{};
    bool live = pf_next(pre, U, x, x1, u, pc);
    if (live) it = pf_unit(s_meta, nreq, pc.u, H), j = pc.j0;
    auto fetch = [&](int (&sl)[4], int& off) {
      off = -1;
      if (!live) return;
      const int* pt = p.page_table + size_t(it.b) * p.pt_stride;
      const int ke = it.q0 + it.ntok;
      for (int i = 0; i < 4; ++i) {
        const int key = j * kBN + lrow + 32 * i;
        sl[i] = key < ke ? pt[key] : -1;
      }
      off = it.h * kD + lch * 16;
      if (++j == pc.j1) {
        live = pf_next(pre, U, x, x1, u, pc);
        if (live) it = pf_unit(s_meta, nreq, pc.u, H), j = pc.j0;
      }
    };
    auto finish = [&](int y) {
      const uint32_t st = base + kPfQ + (y % kS) * kPfStage;
      ATTN_ASM("fence.proxy.async.shared::cta;");
      bar_sync(1, 128);
      transpose_v(st + 8192, st + 16384, t);
      ATTN_ASM("fence.proxy.async.shared::cta;");
      mbar_arrive(full + 8 * (y % kS));
    };
    auto step = [&](int (&sl)[4], int& off) {
      if (off < 0) return false;
      const int s = g % kS;
      if (g >= kS) mbar_wait(empty + 8 * s, ((g / kS) & 1) ^ 1);
      const uint32_t st = base + kPfQ + s * kPfStage;
      const uint32_t kdst = st + lrow * 64 + ((lch ^ ((lrow >> 1) & 3)) << 4), vdst = st + 8192 + lrow * 64 + lch * 16;
      for (int i = 0; i < 4; ++i) {
        const uint32_t src = uint32_t(max(sl[i], 0)) * uint32_t(slot_stride) + off;  // K/V buffers < 4 GB (caller)
        cp_async16(kdst + 2048 * i, p.k_cache + src, sl[i]);
        cp_async16(vdst + 2048 * i, p.v_cache + src, sl[i]);
      }
      ATTN_ASM("cp.async.commit_group;");
      fetch(sl, off);
      if (g >= kDep) {
        asm volatile("cp.async.wait_group %0;" ::"n"(kDep) : "memory");
        finish(g - kDep);
      }
      ++g;
      return true;
    };
    int sa[4], sb[4], oa, ob;
    fetch(sa, oa);
    fetch(sb, ob);
    while (step(sa, oa) && step(sb, ob)) {}
    ATTN_ASM("cp.async.wait_group 0;");
    for (int y = max(0, g - kDep); y < g; ++y) finish(y);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;");
  const int c = wg - 1;
  const float sl2 = p.scale_log2;
  auto load_q = [&](const PfUnit& it, int buf) {
    const int qrow = it.row0 + 8 * c, nown = min(8, it.ntok - 8 * c);
    const uint32_t sQ = base + (2 * c + buf) * 4096;
    for (int r = lrow; r < kRows; r += 32)
      cp_async16(sQ + r * 64 + ((lch ^ ((r >> 1) & 3)) << 4),
                 p.q + (size_t(qrow + (r >> 3)) * H * kGqa + it.h * kGqa + (r & 7)) * kD + lch * 16,
                 (r >> 3) < nown ? 0 : -1);
    ATTN_ASM("cp.async.commit_group;");
  };
  long long x = x0;
  int u = 0;
  uint32_t g = 0;
  PfPiece pc{}, nxp{};
  PfUnit it{}, nx{};
  if (!pf_next(pre, U, x, x1, u, pc)) return;
  it = pf_unit(s_meta, nreq, pc.u, H);
  load_q(it, 0);
  const uint64_t dK0 = gmma_desc(base + kPfQ, 512, 2), dV0 = gmma_desc(base + kPfQ + 16384, 8 * kBN, 1);
  constexpr uint32_t kStageD = kPfStage >> 4;
  for (int n = 0;; ++n) {
    const uint32_t sQ = base + (2 * c + (n & 1)) * 4096;
    const uint64_t dq = gmma_desc(sQ, 512, 2);
    const int qrow = it.row0 + 8 * c, qmin = it.q0 + 8 * c, nown = min(8, it.ntok - 8 * c), ke = it.q0 + it.ntok;
    ATTN_ASM("cp.async.wait_group 0;");
    ATTN_ASM("fence.proxy.async.shared::cta;");
    bar_sync(2 + c, 128);
    const bool more = pf_next(pre, U, x, x1, u, nxp);
    if (more) {
      nx = pf_unit(s_meta, nreq, nxp.u, H);
      load_q(nx, (n + 1) & 1);
    }
    float o[32] = {}, m[2] = {-INFINITY, -INFINITY}, l[2] = {};
    const int qpos0 = qmin + 2 * warp;
    uint32_t pa[kKC][4] = {};
    uint64_t dvt = dV0 + (g % kS) * kStageD;
    for (int j = pc.j0; j < pc.j1; ++j, ++g) {
      const int s = g % kS, kb = j * kBN;
      const uint32_t st = base + kPfQ + s * kPfStage;
      float sc[64];
      mbar_wait(full + 8 * s, (g / kS) & 1);
      cute::warpgroup_arrive();
      wgmma_qk(sc, dq, dK0 + s * kStageD);
      cute::warpgroup_commit_batch();
      wgmma_pv(o, pa, dvt);
      cute::warpgroup_commit_batch();
      cute::warpgroup_wait<1>();
      fence_regs(sc);
      if (kb + kBN - 1 > qmin) mask_scores(sc, kb, qpos0, [&](int key, int q) { return key < ke && key <= q; });
      float so[2];
      const bool grow = softmax_step(sc, m, l, so, sl2);
      // never taken; keeps the PV j - 1 wait below the exps (ptxas hoists it otherwise)
      if (l[0] < 0.f || l[1] < 0.f) __trap();
      cute::warpgroup_wait<0>();
      fence_regs(o);
      if (j > pc.j0) mbar_arrive(empty + 8 * ((g - 1) % kS));
      if (grow) {
        for (int y = 0; y < 32; ++y) o[y] *= so[(y >> 1) & 1];
      }
      pack_p(sc, pa);
      dvt = dV0 + s * kStageD;
    }
    cute::warpgroup_arrive();
    wgmma_pv(o, pa, dvt);
    cute::warpgroup_commit_batch();
    cute::warpgroup_wait<0>();
    fence_regs(o);
    mbar_arrive(empty + 8 * ((g - 1) % kS));
    const bool whole = pc.j0 == 0 && pc.j1 == it.nb;
    const int slot = 2 * blockIdx.x + (n > 0);
    for (int i = 0; i < 2; ++i) {
      const float inv = row_inv(l[i]);
      const int tk = 2 * warp + i, r = 64 * c + 8 * tk + (lane >> 2);
      if (whole) {
        if (tk >= nown) continue;
        __nv_bfloat16* dst = p.out + (size_t(qrow + tk) * H * kGqa + it.h * kGqa + (lane >> 2)) * kD;
        for (int cc = 0; cc < 2; ++cc) {
          const int y = i * 2 + cc;
          uint32_t w[4];
          for (int e = 0; e < 4; ++e) {
            const __nv_bfloat162 v2 = __floats2bfloat162_rn(o[y + 8 * e] * inv, o[y + 8 * e + 4] * inv);
            w[e] = ldv<uint32_t>(&v2);
          }
          stv<uint4>(dst + 16 * (lane & 3) + 8 * cc, make_uint4(w[0], w[1], w[2], w[3]));
        }
      } else {
        store_part(p.o_part, p.lse_part, size_t(slot) * kPfRows + r, o, i, inv, l[i], m[i], sl2);
      }
    }
    if (!more) break;
    pc = nxp, it = nx;
  }
}
__global__ void __launch_bounds__(256) pf_merge_kernel(const PfParams p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  int* const s_meta = reinterpret_cast<int*>(smem);
  const int* const pre = s_meta + 3 * kMaxB + 3;
  ATTN_ASM("griddepcontrol.wait;");
  const int nreq = *p.nreq, U = pf_plan(p, s_meta, nreq), H = p.kv_heads, G = p.grid, d0 = (threadIdx.x & 3) * 16;
  const long long W = pre[U];
  for (int w = blockIdx.x; w < 3 * U; w += gridDim.x) {
    const int u = w / 3, r = 64 * (w % 3) + (threadIdx.x >> 2), tk = r >> 3;
    const int g0 = pf_owner(pre[u], W, G), g1 = pf_owner(pre[u + 1] - 1, W, G);
    if (g1 == g0) continue;
    const PfUnit it = pf_unit(s_meta, nreq, u, H);
    if (tk >= it.ntok) continue;
    const int first = pre[u] == (W * g0) / G ? 2 * g0 : 2 * g0 + 1;
    auto slot = [&](int g) { return g == g0 ? first : (W * (g + 1)) / G > (W * g) / G ? 2 * g : -1; };
    auto lse = [&](int s) { return p.lse_part[size_t(s) * kPfRows + r]; };
    // an empty slot's weight is ex2(-inf) = +0, which adds exactly
    float inv;
    const float mc = split_norm<1>([&](int g) { return slot(g) < 0 ? -INFINITY : lse(slot(g)); }, g0, g1 + 1, inv);
    float4 a[4] = {};
    for (int g = g0; g <= g1; ++g) {
      const int s = slot(g);
      if (s < 0) continue;
      const float wv = split_weight(lse(s), mc) * inv;
      const float4* v = reinterpret_cast<const float4*>(p.o_part + (size_t(s) * kPfRows + r) * kD + d0);
      for (int k = 0; k < 4; ++k) {
        const float4 x = v[k];
        a[k].x += wv * x.x, a[k].y += wv * x.y, a[k].z += wv * x.z, a[k].w += wv * x.w;
      }
    }
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(
        p.out + (size_t(it.row0 + tk) * H * kGqa + it.h * kGqa + (r & 7)) * kD + d0);
    for (int k = 0; k < 4; ++k)
      dst[2 * k] = __floats2bfloat162_rn(a[k].x, a[k].y), dst[2 * k + 1] = __floats2bfloat162_rn(a[k].z, a[k].w);
  }
}
using host::LaunchKernel;
inline void attn_verify(TensorView q, int64_t kc, int64_t vc, int64_t pt, int64_t seq, TensorView out, int64_t o_part,
                        int64_t lse_part, int64_t nsplits, int64_t batch, int64_t pt_stride, int64_t kv_heads,
                        int64_t window, double scale, int64_t grid, int64_t gate, int64_t gate_stride, double eps,
                        int64_t ng8) {
  const Params p{dp<const uint8_t>(q), Addr{kc}, Addr{vc}, Addr{pt}, Addr{seq}, dp<__nv_bfloat16>(out), Addr{o_part},
                 Addr{lse_part}, Addr{nsplits}, int(batch), int(pt_stride), int(kv_heads), int(window), int(grid),
                 float(double(float(scale)) * 1.4426950408889634), float(eps), Addr{gate}, gate_stride, int(ng8)};
  set_dyn_smem(attn_kernel, kSmem);
  LaunchKernel(dim3(grid), dim3(kThreads), out.device(), kSmem).enable_pdl(true)(attn_kernel, p);
  const int64_t rows = batch * kv_heads * kRows;
  const bool by_row = batch >= 16;
  LaunchKernel(dim3(by_row ? (rows + kMergeRows - 1) / kMergeRows : rows),
               dim3(by_row ? kMergeRowThreads : kMergeThreads), out.device(), 0)
      .enable_pdl(true)(by_row ? merge_rows_kernel : merge_kernel, p);
}
inline void pf_attention(TensorView q, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t cu_q, int64_t nreq,
                         TensorView out, int64_t o_part, int64_t lse_part, int64_t pt_stride, int64_t kv_heads,
                         double scale, int64_t grid, int64_t g_src, int64_t g_mc, int64_t g_bytes, int64_t g_ctas) {
  // copy operands: checked at setup
  const PfParams p{dp<const uint8_t>(q), Addr{kc}, Addr{vc}, Addr{pt}, Addr{seq}, Addr{cu_q}, Addr{nreq},
                   dp<__nv_bfloat16>(out), Addr{o_part}, Addr{lse_part}, int(pt_stride), int(kv_heads), int(grid),
                   float(double(float(scale)) * 1.4426950408889634), Addr{g_src}, Addr{g_mc}, g_bytes / 16};
  set_dyn_smem(pf_kernel, kPfSmem);
  LaunchKernel(dim3(grid + g_ctas), dim3(128 * (kPfC + 1)), out.device(), kPfSmem)(pf_kernel, p);
  LaunchKernel(dim3(3 * grid), dim3(256), out.device(), kPfMeta).enable_pdl(true)(pf_merge_kernel, p);
}
}  // namespace ATTN_NS
using ATTN_NS::attn_verify;
using ATTN_NS::pf_attention;
