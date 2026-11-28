#include <sgl_kernel/tensor.h>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/type.cuh>
#include <cooperative_groups.h>
#include <vector>
using tvm::ffi::TensorView;
using OptTensor = tvm::ffi::Optional<TensorView>;
namespace MS_CB_NS {
using namespace sglang;
using namespace sglang::host;
using namespace sglang::device::ptx;
// PDL: early trigger is safe: every dependent waits for this grid to complete.
template <bool kTrigger>
SGL_DEVICE uint32_t pdl_count(const uint32_t* counter, uint32_t& phase) {
  device::PDLWaitPrimary<true>();
  uint32_t count = *counter;
  phase = count & 1u;
  if constexpr (kTrigger) device::PDLTriggerSecondary<true>();
  return count;
}
constexpr int kGather = 0;
constexpr int kReduce1 = 1;
constexpr int kReduce2 = 2;
constexpr int kWorld = 8;
constexpr int kHidden = 8192;
constexpr int kChunk = kHidden / kWorld;
constexpr int kVec = 8;
constexpr int kMaxBlocks = 128;
constexpr int kMaxRowsG = 256;
constexpr int kMaxRowsA = 16;
constexpr int64_t kSlotG = int64_t(kMaxRowsG) * kChunk * 2;
constexpr int64_t kSlotA = int64_t(kMaxRowsA) * kHidden * 2;
constexpr int64_t kOffG = 0;
constexpr int64_t kOffR = kOffG + 2 * kWorld * kSlotG;
constexpr int64_t kOffA = kOffR + 2 * kWorld * kSlotG;
constexpr int kMaxRowsF = 16;
constexpr int kFinH = 4096;
constexpr int64_t kSlotF = int64_t(kMaxRowsF) * kFinH * 2;
constexpr int64_t kOffF = kOffA + 2 * kWorld * kSlotA;
constexpr int64_t kOffFlag = kOffF + 2 * kWorld * kSlotF;
constexpr int64_t kBufBytes = kOffFlag + 4096;
static_assert(kWorld * kMaxRowsF * 4 <= 4096);
constexpr uint64_t kDeadlineNs = 120ull * 1000ull * 1000ull * 1000ull;
constexpr int kProjThreads = 256;
constexpr int kProjGrid = 128;
constexpr int kProjRowCtas = 4;
constexpr int kGatherKSlice = 512;
constexpr int kBatch = 8;
struct Params {
  const fp32_t* stream;
  fp32_t* new_stream;
  bf16_t* aux;
  bf16_t* output;
  fp32_t* router;
  const bf16_t* post_weight;
  const bf16_t* pre_weight;
  const fp32_t* alpha;
  const fp32_t* beta;
  float post_eps;
  float pre_eps;
  uint8_t* local;
  uint8_t* mc;
  uint8_t* peers[kWorld];
  uint32_t* counter;
  int rank;
  int num_rows;
  const bf16_t* x;
  const bf16_t* w;
  const bf16_t* fin_x;
  const float* fin_s;
  const int32_t* fin_ids;
  const bf16_t* fin_w;
  float fin_eps;
  int fin_round;
  uint64_t* fin_sync;
  const fp32_t* part;  // [splits, rows, kChunk], summed in slice order
  int splits;
  int final_norm;  // last layer: final norm of the bf16-rounded stream
  const bf16_t* resid;  // draft boundary only
  const bf16_t* coef;
  const bf16_t* cbase;
  int coef_ld;
};
struct Deadline {
  uint64_t start = 0;
  uint32_t iters = 0;
  SGL_DEVICE void tick() {
    if ((++iters & 255u) == 0) {
      uint64_t now = globaltimer();
      if (start == 0) {
        start = now;
      } else if (now - start > kDeadlineNs) {
        __trap();
      }
    }
  }
};
SGL_DEVICE uint4 ld_relaxed(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
SGL_DEVICE void st_relaxed(void* p, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};" ::"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(p)
               : "memory");
}
SGL_DEVICE int64_t g_slot(uint32_t phase, int src) { return kOffG + (int64_t(phase) * kWorld + src) * kSlotG; }
SGL_DEVICE int64_t r_slot(uint32_t phase, int src) { return kOffR + (int64_t(phase) * kWorld + src) * kSlotG; }
template <int kRowVecs>
SGL_DEVICE int64_t g_vec(uint32_t phase, int m, int v) {
  return g_slot(phase, v / kRowVecs) + (int64_t(m) * kRowVecs + v % kRowVecs) * 16;
}
SGL_DEVICE void st_zero(void* p) { stv<uint4>(p, uint4{}); }
SGL_DEVICE uint4 lamport_mark(uint4 v) {
  v.x = v.x == 0u ? 0x80000000u : v.x;
  v.y = v.y == 0u ? 0x80000000u : v.y;
  v.z = v.z == 0u ? 0x80000000u : v.z;
  v.w = v.w == 0u ? 0x80000000u : v.w;
  return v;
}
// A payload word 0x80000000 (bf16 pair +0/-0, fp32 -0.0) arrives as 0, the far more common 0 word arrives exact.
SGL_DEVICE uint4 lamport_unmark(uint4 v) {
  for (uint32_t* w : {&v.x, &v.y, &v.z, &v.w}) *w = *w == 0x80000000u ? 0u : *w;
  return v;
}
SGL_DEVICE bool lamport_empty(uint4 v) { return (v.x == 0u) | (v.y == 0u) | (v.z == 0u) | (v.w == 0u); }
// Lamport: wait for fill, then clear for the next use.
SGL_DEVICE uint4 poll(uint8_t* p, Deadline& dl) {
  uint4 v = ld_relaxed(p);
  while (lamport_empty(v)) {
    dl.tick();
    v = ld_relaxed(p);
  }
  st_zero(p);
  return lamport_unmark(v);
}
template <int kRowVecs>
SGL_DEVICE void gather_copy(uint8_t* local, uint32_t phase, bf16_t* out, int M, int gtid, int gthreads, Deadline& dl) {
  for (int e = gtid; e < M * kWorld * kRowVecs; e += gthreads)
    stv<uint4>(out + int64_t(e) * kVec,
               poll(local + g_vec<kRowVecs>(phase, e / (kWorld * kRowVecs), e % (kWorld * kRowVecs)), dl));
}
SGL_DEVICE void unpack8(uint4 v, float* f) {
  uint32_t w[4] = {v.x, v.y, v.z, v.w};
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
SGL_DEVICE uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&b);
}
SGL_DEVICE uint4 pack8(const float* f) {
  return make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]), pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
}
#define CB_ASM_F(name, op) \
  SGL_DEVICE float name(float x) { float r; asm(op " %0, %1;" : "=f"(r) : "f"(x)); return r; }
CB_ASM_F(rsqrt_approx, "rsqrt.approx.f32")
CB_ASM_F(rsqrt_ftz, "rsqrt.approx.ftz.f32")
CB_ASM_F(ex2_approx, "ex2.approx.f32")
SGL_DEVICE float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
SGL_DEVICE float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
SGL_DEVICE void cp_async16_row(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(to_shared(dst)), "l"(src) : "memory");
}
SGL_DEVICE void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
SGL_DEVICE void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
SGL_DEVICE float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// eager: as stock's eager torch gate (no FMA contraction)
SGL_DEVICE float gate(float s, float a, float n, float b, bool eager) {
  return eager ? __fadd_rn(__fmul_rn(s, a), __fmul_rn(n, b)) : __fmaf_rn(s, a, __fmul_rn(n, b));
}
template <int kN, typename Addr>
SGL_DEVICE void poll_all(uint4* v, Addr addr, Deadline& dl) {
  while (true) {
    bool pending = false;
    for (int i = 0; i < kN; ++i) {
      if (lamport_empty(v[i])) {
        pending = true;
        v[i] = ld_relaxed(addr(i));
      }
    }
    if (!pending) break;
    dl.tick();
  }
  for (int i = 0; i < kN; ++i) v[i] = lamport_unmark(v[i]);
}
SGL_DEVICE void poll2_warp(uint8_t* const (&slot)[2], uint4 (&v)[2], Deadline& dl) {
  for (int h = 0; h < 2; ++h) v[h] = ld_relaxed(slot[h]);
  while (__any_sync(0xffffffffu, lamport_empty(v[0]) || lamport_empty(v[1]))) {
    for (int h = 0; h < 2; ++h)
      if (lamport_empty(v[h])) v[h] = ld_relaxed(slot[h]);
    dl.tick();
  }
  for (int h = 0; h < 2; ++h) {
    st_zero(slot[h]);
    v[h] = lamport_unmark(v[h]);
  }
}
SGL_DEVICE uint4 sum_ranks(const uint4* v) {
  float acc[kVec];
  unpack8(v[0], acc);
  for (int s = 1; s < kWorld; ++s) {
    float f[kVec];
    unpack8(v[s], f);
    for (int i = 0; i < kVec; ++i) acc[i] += f[i];
  }
  return pack8(acc);
}
SGL_DEVICE uint4 poll_reduce(uint8_t* slot0, int64_t slot_stride, Deadline& dl) {
  uint4 v[kWorld];
  for (int s = 0; s < kWorld; ++s) v[s] = ld_relaxed(slot0 + s * slot_stride);
  poll_all<kWorld>(v, [&](int s) { return slot0 + s * slot_stride; }, dl);
  uint4 sum = sum_ranks(v);
  for (int s = 0; s < kWorld; ++s) st_zero(slot0 + s * slot_stride);
  return sum;
}
SGL_DEVICE uint32_t map_rank(const void* local_smem, int rank) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(remote)
               : "r"(to_shared(local_smem)), "r"(rank));
  return remote;
}
SGL_DEVICE void st_async_f32(uint32_t remote_addr, float v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(remote_addr),
               "r"(__float_as_uint(v)), "r"(remote_bar)
               : "memory");
}
SGL_DEVICE void st_async_v4(uint32_t remote_addr, float4 v, uint32_t remote_bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(remote_addr),
      "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar)
      : "memory");
}
SGL_DEVICE void mbar_wait_cluster(uint64_t* bar, Deadline& dl) {
  uint32_t addr = to_shared(bar);
  uint32_t done = 0;
  while (true) {
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; "
                 "selp.b32 %0, 1, 0, p;}"
                 : "=r"(done)
                 : "r"(addr)
                 : "memory");
    if (done) break;
    dl.tick();
  }
}
template <int kRows, int kPartLd>
SGL_DEVICE void scatter_cols(const float* part, float* recv, uint64_t* bar, int crank, int M) {
  for (int e = threadIdx.x; e < 8 * M * 2; e += kProjThreads) {
    int dst = e / (2 * M);
    int m = (e / 2) % M;
    int h = e % 2;
    float4 v = ldv<float4>(part + m * kPartLd + dst * 8 + h * 4);
    st_async_v4(map_rank(recv + (crank * kRows + m) * kVec + h * 4, dst), v, map_rank(bar, dst));
  }
}
template <int kRows>
SGL_DEVICE void sum_recv(const float* recv, int m, float (&f)[kVec]) {
  for (int s8 = 0; s8 < 8; ++s8) {
    const float* src = recv + (s8 * kRows + m) * kVec;
    for (int cc = 0; cc < kVec; ++cc) f[cc] = s8 == 0 ? src[cc] : f[cc] + src[cc];
  }
}
SGL_DEVICE void mbar_expect(uint64_t* bar, uint32_t bytes) {
  mbar_init(bar, 1);
  mbar_arrive_expect_tx(bar, bytes);
}
SGL_DEVICE void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SGL_DEVICE int cluster_rank() { return int(cooperative_groups::this_cluster().block_rank()); }
SGL_DEVICE void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
SGL_DEVICE void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
struct RowXchg {
  float vals[2][8];
  alignas(8) uint64_t bar[2];
};
SGL_DEVICE void row_xchg_init(RowXchg* x, bool two) {
  mbar_init(&x->bar[0], 1);
  mbar_init(&x->bar[1], 1);
  mbar_arrive_expect_tx(&x->bar[0], 8 * 4);
  if (two) mbar_arrive_expect_tx(&x->bar[1], 8 * 4);
}
SGL_DEVICE float row_sum(const float (&x)[kVec], float* chain, float* wsum, RowXchg* xchg, int slot, int c, int base,
                         Deadline& dl) {
  constexpr int kS = kProjThreads / 4;
  constexpr int kW = kS / 32;
  static_assert(kS % 32 == 0 && kProjRowCtas * kW == 8);
  int tid = threadIdx.x;
  int p = tid / kS;
  int tl = tid % kS;
  float s = 0.0f;
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    if (p == step) {
      float a = step == 0 ? 0.0f : chain[tl];
      for (int e = 0; e < kVec; ++e) a = __fmaf_rn(x[e], x[e], a);
      if (step < 3)
        chain[tl] = a;
      else
        s = a;
    }
    if (step < 3) __syncthreads();
  }
  if (p == 3) {
    float w = warp_sum(s);
    if (tl % 32 == 0) wsum[c * kW + tl / 32] = w;
  }
  __syncthreads();
  if (tid < 8) {
    int dst = base + tid / kW;
    int w = c * kW + tid % kW;
    st_async_f32(map_rank(&xchg->vals[slot][w], dst), wsum[w], map_rank(&xchg->bar[slot], dst));
  }
  mbar_wait_cluster(&xchg->bar[slot], dl);
  const float* vals = xchg->vals[slot];
  int lane = tid % 32;
  return warp_sum(lane < 8 ? vals[lane] : 0.0f);
}
template <int kRowVecs>
SGL_DEVICE void push_r(const Params& p, uint32_t phase, int m, int v, uint4 val) {
  st_relaxed(p.peers[v / kRowVecs] + r_slot(phase, p.rank) + (int64_t(m) * kRowVecs + v % kRowVecs) * 16,
             lamport_mark(val));
}
SGL_DEVICE void load8f(const fp32_t* src, float (&f)[kVec]) {
  stv<float4>(f, ldv<float4>(src));
  stv<float4>(f + 4, ldv<float4>(src + 4));
}
SGL_DEVICE void store8f(fp32_t* dst, const float (&f)[kVec]) {
  stv<float4>(dst, ldv<float4>(f));
  stv<float4>(dst + 4, ldv<float4>(f + 4));
}
template <int kMode, int kRowVecs = kChunk / kVec, typename P>
SGL_DEVICE void push_input(const P& p, uint32_t phase, int gtid, int gthreads) {
  int M = p.num_rows;
  int r = p.rank;
  if constexpr (kMode == kGather) {
    int64_t base = g_slot(phase, r);
    int nvec = M * kRowVecs;
    for (int e = gtid; e < nvec; e += gthreads) {
      if constexpr (requires { p.part; })
        if (p.splits) {
          float a[kVec], b[kVec];
          load8f(p.part + int64_t(e) * kVec, a);
          for (int s = 1; s < p.splits; ++s) {
            load8f(p.part + (int64_t(s) * M * kChunk + int64_t(e) * kVec), b);
            for (int i = 0; i < kVec; ++i) a[i] = __fadd_rn(a[i], b[i]);
          }
          mc_store_16B(p.mc + base + int64_t(e) * 16, lamport_mark(pack8(a)));
          continue;
        }
      uint4 v = lamport_mark(ldv<uint4>(p.x + int64_t(e) * kVec));
      mc_store_16B(p.mc + base + int64_t(e) * 16, v);
    }
  } else {
    static_assert(kMode == kReduce2);
    for (int e = gtid; e < M * (kHidden / kVec); e += gthreads)
      push_r<kRowVecs>(p, phase, e / (kHidden / kVec), e % (kHidden / kVec), ldv<uint4>(p.x + int64_t(e) * kVec));
  }
}
template <int kMode>
SGL_DEVICE void push_vec(const Params& p, uint32_t phase, int m, int col, uint4 v) {
  if constexpr (kMode == kReduce2) return push_r<kChunk / kVec>(p, phase, m, col / kVec, v);
  int64_t base = kMode == kGather ? g_slot(phase, p.rank) : kOffA + (int64_t(phase) * kWorld + p.rank) * kSlotA;
  mc_store_16B(p.mc + base + (int64_t(m) * (kMode == kGather ? kChunk : kHidden) + col) * 2, lamport_mark(v));
}
template <int kRowVecs = kChunk / kVec>
SGL_DEVICE void reduce_scatter_chunk(const Params& p, uint32_t phase, int gtid, int gthreads, Deadline& dl) {
  int64_t gbase = g_slot(phase, p.rank);
  int nred = p.num_rows * kRowVecs;
  for (int e = gtid; e < nred; e += gthreads) {
    uint8_t* slot0 = p.local + r_slot(phase, 0) + int64_t(e) * 16;
    mc_store_16B(p.mc + gbase + int64_t(e) * 16, lamport_mark(poll_reduce(slot0, kSlotG, dl)));
  }
}
SGL_DEVICE float norm_rstd(float sum_sq, float eps) { return rsqrt_approx(__fmaf_rn(sum_sq, 1.0f / 8192.0f, eps)); }
template <bool kHasRouter>
SGL_DEVICE void pre_norm8(const Params& p, int64_t off, const float (&x)[kVec], const float (&w)[kVec], float rstd) {
  float o[kVec];
  for (int i = 0; i < kVec; ++i) o[i] = __fmul_rn(__fmul_rn(x[i], rstd), w[i]);
  stv<uint4>(p.output + off, pack8(o));
  if constexpr (kHasRouter) store8f(p.router + off, o);
}
// sum(x, i): the row's sum of squares for reduction i.
template <int kMode, int kP, int kStride, bool kHasRouter, typename Sum>
SGL_DEVICE void boundary_norm(const Params& p, bool active, int64_t off, float (&v)[kP][kVec],
                              const float (&sv)[kP][kVec], const float* alpha, const float* beta, const bf16_t* post_w,
                              const bf16_t* pre_w, Sum sum) {
  float w[kVec], a[kVec], b[kVec];
  if (active && kMode == kGather) {
    for (int q = 0; q < kP; ++q) {
      unpack8(ldv<uint4>(post_w + q * kStride), w);
      for (int e = 0; e < kVec; ++e) v[q][e] = round_bf16(__fmul_rn(v[q][e], w[e]));
    }
  }
  float rstd = norm_rstd(sum(v, 0), p.post_eps);
  if (active) {
    for (int q = 0; q < kP; ++q) {
      load8f(alpha + q * kStride, a);
      load8f(beta + q * kStride, b);
      for (int e = 0; e < kVec; ++e)
        v[q][e] = gate(sv[q][e], a[e], round_bf16(__fmul_rn(v[q][e], rstd)), b[e], kMode == kGather && p.final_norm);
      store8f(p.new_stream + off + q * kStride, v[q]);
      if (p.aux != nullptr) stv<uint4>(p.aux + off + q * kStride, pack8(v[q]));
      if (kMode == kGather && p.final_norm)
        for (int e = 0; e < kVec; ++e) v[q][e] = round_bf16(v[q][e]);
    }
  }
  rstd = norm_rstd(sum(v, 1), p.pre_eps);
  if (active) {
    for (int q = 0; q < kP; ++q) {
      unpack8(ldv<uint4>(pre_w + q * kStride), w);
      pre_norm8<kHasRouter>(p, off + q * kStride, v[q], w, rstd);
    }
  }
}
template <int kMode, bool kHasPre, bool kHasRouter>
SGL_DEVICE void boundary_rows(const Params& p, uint32_t phase, int c, int base, int group, int ngroups, RowXchg* xchg,
                              Deadline& dl) {
  static_assert(kProjRowCtas * kProjThreads * kVec == kHidden);
  constexpr int kS = kProjThreads / 4;
  int tid = threadIdx.x;
  int M = p.num_rows;
  __shared__ float row_chain[2][kS];
  __shared__ float row_wsum[2][8];
  if constexpr (!kHasPre)
    return gather_copy<kChunk / kVec>(p.local, phase, p.output, M, blockIdx.x * kProjThreads + tid,
                                      gridDim.x * kProjThreads, dl);
  int cv = c * kS + tid % kS + 256 * (tid / kS);
  int col = kVec * cv;
  float alpha[kVec], beta[kVec];
  uint4 w[2] = {{}, ldv<uint4>(p.pre_weight + col)};
  load8f(p.alpha + col, alpha);
  load8f(p.beta + col, beta);
  if constexpr (kMode == kGather) w[0] = ldv<uint4>(p.post_weight + col);
  for (int m0 = 0; m0 < M; m0 += ngroups) {
    int m = m0 + group;
    bool active = m < M;
    int64_t row_off = int64_t(m) * kHidden + col;
    float sv[1][kVec], v[1][kVec] = {};
    if (active) {
      load8f(p.stream + row_off, sv[0]);
      uint8_t* a0 = p.local + kOffA + int64_t(phase) * kWorld * kSlotA + (int64_t(m) * kHidden + col) * 2;
      unpack8(kMode == kReduce1 ? poll_reduce(a0, kSlotA, dl) : poll(p.local + g_vec<kChunk / kVec>(phase, m, cv), dl),
              v[0]);
    }
    boundary_norm<kMode, 1, 0, kHasRouter>(
        p, active, row_off, v, sv, alpha, beta, (bf16_t*)w, (bf16_t*)(w + 1),
        [&](float (&x)[1][kVec], int i) { return row_sum(x[0], row_chain[i], row_wsum[i], xchg, i, c, base, dl); });
  }
}
template <typename P>
SGL_DEVICE void flip_counters(const P& p, uint32_t count) {
  __syncthreads();
  if (threadIdx.x == 0) p.counter[blockIdx.x] = count + 1u;
  if (blockIdx.x == 0) {
    for (int i = gridDim.x + threadIdx.x; i < kMaxBlocks; i += blockDim.x) p.counter[i] = count + 1u;
  }
}
template <int kMode>
constexpr int proj_cluster = kMode == kGather ? 8 : kProjRowCtas;
template <int kMode>
constexpr int proj_k = kMode == kGather ? 4 * kChunk : kChunk;
template <int kMode>
constexpr int proj_kcta = kMode == kGather ? kGatherKSlice : kChunk;
template <int kMode>
constexpr int proj_ldx = proj_kcta<kMode> + 32;
template <int kMode, int kMT>
constexpr int proj_smem_bytes() {
  constexpr int rows = 16 * kMT;
  constexpr int xs = rows * proj_ldx<kMode> * 2;
  constexpr int part = kMode == kGather ? rows * (64 + 4) * 4 + 8 * rows * 8 * 4 + 16 : 8 * rows * (8 + 1) * 4;
  return xs + part;
}
template <int kMT, int ld>
SGL_DEVICE void store_frags(float* t, int col, const float (&acc)[kMT][4]) {
  int tid = threadIdx.x, g = tid % 32 / 4;
  for (int mt = 0; mt < kMT; ++mt) {
    t[(mt * 16 + g) * ld + col] = acc[mt][0];
    t[(mt * 16 + g) * ld + col + 1] = acc[mt][1];
    t[(mt * 16 + g + 8) * ld + col] = acc[mt][2];
    t[(mt * 16 + g + 8) * ld + col + 1] = acc[mt][3];
  }
}
SGL_DEVICE void mma_k32(float (&c)[4], uint4 xa, uint4 xb, uint4 w) {
  uint32_t a[2][4] = {{xa.x, xb.x, xa.y, xb.y}, {xa.z, xb.z, xa.w, xb.w}};
  mma_bf16_16816(a[0], &w.x, c);
  mma_bf16_16816(a[1], &w.z, c);
}
SGL_DEVICE uint4 ld_weight(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
SGL_DEVICE void load_w_batch(uint4 (&wv)[kBatch], const bf16_t* wrow, int b) {
  int q = threadIdx.x % 4;
  for (int u = 0; u < kBatch; ++u) wv[u] = ld_weight(wrow + (b * kBatch + u) * 32 + q * 8);
}
template <int kMT, int kLdx, bool kRows8>
SGL_DEVICE void dot_batch(float (&acc)[kMT][4], const uint4 (&wv)[kBatch], const bf16_t* xs, int b) {
  int lane = threadIdx.x % 32;
  int g = lane / 4;
  int q = lane % 4;
  for (int u = 0; u < kBatch; ++u) {
    int k = (b * kBatch + u) * 32 + q * 8;
    uint4 w = wv[u];
    for (int mt = 0; mt < kMT; ++mt) {
      uint4 xa = ldv<uint4>(xs + (mt * 16 + g) * kLdx + k);
      uint4 xb = kRows8 ? uint4{} : ldv<uint4>(xs + (mt * 16 + g + 8) * kLdx + k);
      mma_k32(acc[mt], xa, xb, w);
    }
  }
}
template <int kMT, int kLdx, int kChunks>
SGL_DEVICE void tile_dot(float (&acc)[kMT][4], uint4 (&wv)[2][kBatch], const bf16_t* xs, const bf16_t* wrow) {
  static_assert(kChunks % kBatch == 0);
#pragma unroll
  for (int b = 0; b < kChunks / kBatch; ++b) {
    if (b + 1 < kChunks / kBatch) load_w_batch(wv[(b + 1) & 1], wrow, b + 1);
    dot_batch<kMT, kLdx, false>(acc, wv[b & 1], xs, b);
  }
}
template <int kMT, int kLdx, int kChunks, bool kRows8>
SGL_DEVICE void tile_dot_rolled(float (&acc)[kMT][4], uint4 (&wv)[2][kBatch], const bf16_t* xs, const bf16_t* wrow) {
  constexpr int kNB = kChunks / kBatch;
  static_assert(kChunks % kBatch == 0 && kNB % 2 == 0);
#pragma unroll 1
  for (int b = 0; b < kNB; b += 2) {
    load_w_batch(wv[1], wrow, b + 1);
    dot_batch<kMT, kLdx, kRows8>(acc, wv[0], xs, b);
    if (b + 2 < kNB) load_w_batch(wv[0], wrow, b + 2);
    dot_batch<kMT, kLdx, kRows8>(acc, wv[1], xs, b + 1);
  }
}
constexpr int kStageBatch = 8;
template <int kRows, int kCols, int kLdx, int kK>
SGL_DEVICE void stage_x(bf16_t* xs, const bf16_t* x, int M, int k0) {
  constexpr int kVecsPerRow = kCols / kVec;
  constexpr int kIters = kRows * kVecsPerRow / kProjThreads;
  constexpr int kB = kIters < kStageBatch ? kIters : kStageBatch;
  static_assert(kRows * kVecsPerRow % kProjThreads == 0 && kIters % kB == 0, "whole batches");
#pragma unroll
  for (int b = 0; b < kIters; b += kB) {
    uint4 val[kB];
    for (int u = 0; u < kB; ++u) {
      int e = threadIdx.x + (b + u) * kProjThreads;
      int row = e / kVecsPerRow;
      int v = e % kVecsPerRow;
      val[u] = row < M ? ldv<uint4>(x + int64_t(row) * kK + k0 + v * kVec) : uint4{};
    }
    for (int u = 0; u < kB; ++u) {
      int e = threadIdx.x + (b + u) * kProjThreads;
      stv<uint4>(xs + (e / kVecsPerRow) * kLdx + (e % kVecsPerRow) * kVec, val[u]);
    }
  }
}
SGL_DEVICE float fin_sq2(const Params& p, float y0, float y1) {
  return p.fin_round ? __fadd_rn(__fmul_rn(y0, y0), __fmul_rn(y1, y1)) : __fmaf_rn(y0, y0, __fmul_rn(y1, y1));
}
SGL_DEVICE float fin_acc(const Params& p, float y, float s, float acc) {
  return p.fin_round ? __fadd_rn(acc, __fmul_rn(y, s)) : __fmaf_rn(y, s, acc);
}
SGL_DEVICE float fin_sumsq(const Params& p, uint4 wa, uint4 wb, uint4 xa, uint4 xb) {
  float w[16], x[16], pr[8];
  unpack8(wa, w);
  unpack8(wb, w + 8);
  unpack8(xa, x);
  unpack8(xb, x + 8);
  for (int i = 0; i < 8; ++i) pr[i] = fin_sq2(p, __fmul_rn(w[2 * i], x[2 * i]), __fmul_rn(w[2 * i + 1], x[2 * i + 1]));
  return warp_sum(__fadd_rn(__fadd_rn(__fadd_rn(pr[0], pr[1]), __fadd_rn(pr[2], pr[3])),
                            __fadd_rn(__fadd_rn(pr[4], pr[5]), __fadd_rn(pr[6], pr[7]))));
}
SGL_DEVICE float fin_rstd(const Params& p, const float* red8) {
  float v = red8[threadIdx.x & 7];
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return rsqrt_ftz(__fadd_rn(p.fin_eps, div_full(v, float(kFinH))));
}
SGL_DEVICE void fin_load_topk(const Params& p, int t, int (&ids)[8], float (&sk)[8]) {
  for (int k = 0; k < 8; ++k) {
    ids[k] = p.fin_ids[t * 8 + k];
    sk[k] = p.fin_s[t * 8 + k];
  }
}
SGL_DEVICE void fin_row_compute(const Params& p, int t, bf16_t* row, float* red) {
  static_assert(kProjThreads == 256 && kFinH == 4096);
  int tid = threadIdx.x;
  int warp = tid / 32;
  int e0 = 8 * tid;
  int e1 = 2048 + 8 * tid;
  int ids[8];
  float sk[8];
  fin_load_topk(p, t, ids, sk);
  float w[16], acc[16] = {};
  uint4 wa = ldv<uint4>(p.fin_w + e0), wb = ldv<uint4>(p.fin_w + e1);
  unpack8(wa, w);
  unpack8(wb, w + 8);
  uint4 xa[8], xb[8];
  for (int k = 0; k < 8; ++k) {
    xa[k] = xb[k] = uint4{};
    if (ids[k] >= 0) {
      const bf16_t* xr = p.fin_x + (int64_t(t) * 8 + k) * kFinH;
      xa[k] = ldv<uint4>(xr + e0);
      xb[k] = ldv<uint4>(xr + e1);
    }
  }
  for (int k = 0; k < 8; ++k) {
    if (ids[k] >= 0) red[k * 8 + warp] = fin_sumsq(p, wa, wb, xa[k], xb[k]);
  }
  __syncthreads();
  for (int k = 0; k < 8; ++k) {
    if (ids[k] < 0) continue;
    float rstd = fin_rstd(p, red + k * 8);
    const bf16_t* xr = p.fin_x + (int64_t(t) * 8 + k) * kFinH;
    float x[16];
    unpack8(ldv<uint4>(xr + e0), x);
    unpack8(ldv<uint4>(xr + e1), x + 8);
    for (int j = 0; j < 16; ++j) acc[j] = fin_acc(p, __fmul_rn(__fmul_rn(w[j], x[j]), rstd), sk[k], acc[j]);
  }
  stv<uint4>(row + e0, pack8(acc));
  stv<uint4>(row + e1, pack8(acc + 8));
  __syncthreads();
}
constexpr int kFsExpectTx = 8 * 8 * 4;
struct FinSplitW {
  uint4 w0, w1;
  uint32_t w2;
};
SGL_DEVICE int fin_split_col(int r) {
  int tid = threadIdx.x;
  int tt2 = 32 * r + tid / 8;
  int sub = tid % 8;
  return (sub < 4 ? 8 * tt2 : 2048 + 8 * tt2) + 2 * (sub % 4);
}
SGL_DEVICE FinSplitW fin_split_load_w(const Params& p, int r) {
  int tt = 32 * r + threadIdx.x % 32;
  FinSplitW f;
  f.w0 = ldv<uint4>(p.fin_w + 8 * tt);
  f.w1 = ldv<uint4>(p.fin_w + 2048 + 8 * tt);
  f.w2 = ldv<uint32_t>(p.fin_w + fin_split_col(r));
  return f;
}
SGL_DEVICE void fin_split_push(const Params& p, int t, int r, uint32_t phase, float* fred, bf16_t* frow, uint64_t* fbar,
                               const FinSplitW& fw, Deadline& dl) {
  static_assert(kProjThreads == 256 && kFinH == 4096);
  int tid = threadIdx.x;
  int k = tid / 32;
  int lane = tid % 32;
  int tt = 32 * r + lane;
  int e0 = 8 * tt;
  int e1 = 2048 + 8 * tt;
  int col = fin_split_col(r);
  int sub = tid % 8;
  int ids[8];
  float sk[8];
  fin_load_topk(p, t, ids, sk);
  int id1 = p.fin_ids[t * 8 + k];
  const bf16_t* xr1 = p.fin_x + (int64_t(t) * 8 + k) * kFinH;
  uint4 x1a = ldv<uint4>(xr1 + e0);
  uint4 x1b = ldv<uint4>(xr1 + e1);
  uint32_t xv[8];
  for (int kk = 0; kk < 8; ++kk) xv[kk] = ldv<uint32_t>(p.fin_x + (int64_t(t) * 8 + kk) * kFinH + col);
  float sq = id1 >= 0 ? fin_sumsq(p, fw.w0, fw.w1, x1a, x1b) : 0.0f;
  if (lane < 8) st_async_f32(map_rank(fred + k * 8 + r, lane), sq, map_rank(fbar, lane));
  float w0 = __uint_as_float(fw.w2 << 16);
  float w1 = __uint_as_float(fw.w2 & 0xffff0000u);
  mbar_wait_cluster(fbar, dl);
  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    if (ids[kk] < 0) continue;
    float rstd = fin_rstd(p, fred + kk * 8);
    float x0 = __uint_as_float(xv[kk] << 16);
    float x1 = __uint_as_float(xv[kk] & 0xffff0000u);
    a0 = fin_acc(p, __fmul_rn(__fmul_rn(w0, x0), rstd), sk[kk], a0);
    a1 = fin_acc(p, __fmul_rn(__fmul_rn(w1, x1), rstd), sk[kk], a1);
  }
  reinterpret_cast<uint32_t*>(frow)[(tid / 8) * 8 + (sub / 4) * 4 + sub % 4] = pack_bf16x2(a0, a1);
  __syncthreads();
  if (tid < 64) {
    int tv = 32 * r + tid / 2;
    int gcol = (tid % 2 == 0 ? 8 * tv : 2048 + 8 * tv);
    int64_t base = kOffF + ((int64_t(phase) * kWorld + p.rank) * kMaxRowsF + t) * (kFinH * 2);
    mc_store_16B(p.mc + base + int64_t(gcol) * 2, lamport_mark(ldv<uint4>(frow + tid * 8)));
  }
}
constexpr int kFinDirectRows = 8;
SGL_DEVICE uint64_t fin_ld_acquire_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
template <int kRows, int kLdx>
SGL_DEVICE void fin_direct_slice(const Params& p, bf16_t* xs, int s, uint32_t phase, int M, Deadline& dl) {
  constexpr int kVecsPerRow = kGatherKSlice / kVec;
  constexpr int kLive = kFinDirectRows * kVecsPerRow / kProjThreads;
  constexpr int kAll = kRows * kVecsPerRow / kProjThreads;
  static_assert(kLive * kProjThreads == kFinDirectRows * kVecsPerRow && kAll >= kLive);
  int tid = threadIdx.x;
  uint4 v[kLive][kWorld];
  const uint8_t* slot0[kLive];
  bool live[kLive];
  for (int u = 0; u < kLive; ++u) {
    int e = tid + u * kProjThreads;
    int row = e / kVecsPerRow;
    live[u] = row < M;
    slot0[u] = p.local + kOffF + (int64_t(phase) * kWorld * kMaxRowsF + row) * (kFinH * 2) +
               int64_t(s * kGatherKSlice + (e % kVecsPerRow) * kVec) * 2;
    for (int r = 0; r < kWorld; ++r) v[u][r] = live[u] ? ld_relaxed(slot0[u] + r * kSlotF) : make_uint4(1u, 1u, 1u, 1u);
  }
  poll_all<kLive * kWorld>(v[0], [&](int i) { return slot0[i / kWorld] + i % kWorld * kSlotF; }, dl);
  for (int u = 0; u < kAll; ++u) {
    int e = tid + u * kProjThreads;
    int row = e / kVecsPerRow;
    int vv = e % kVecsPerRow;
    uint4 out = uint4{};
    if (u < kLive && live[u < kLive ? u : 0]) out = sum_ranks(v[u < kLive ? u : 0]);
    stv<uint4>(xs + row * kLdx + vv * kVec, out);
  }
}
SGL_DEVICE uint64_t fin_direct_ticket(const Params& p, bool want) {
  uint64_t tk = 0;
  if (threadIdx.x == 0) {
    if (want)
      asm volatile("atom.add.release.gpu.global.u64 %0, [%1], 1;" : "=l"(tk) : "l"(p.fin_sync) : "memory");
    else
      asm volatile("red.release.gpu.global.add.u64 [%0], 1;" ::"l"(p.fin_sync) : "memory");
  }
  return tk;
}
SGL_DEVICE void fin_direct_zero(const Params& p, uint64_t my_ticket, uint32_t phase, int M, int idle,
                                int nidle, Deadline& dl) {
  if (threadIdx.x == 0) {
    uint64_t target = (my_ticket / kProjGrid + 1ull) * kProjGrid;
    while (fin_ld_acquire_u64(p.fin_sync) < target) dl.tick();
  }
  __syncthreads();
  constexpr int kRowVecs = kFinH / kVec;
  int total = kWorld * M * kRowVecs;
  for (int e = idle * kProjThreads + threadIdx.x; e < total; e += nidle * kProjThreads) {
    int r = e / (M * kRowVecs);
    int rem = e % (M * kRowVecs);
    st_zero(p.local + kOffF + ((int64_t(phase) * kWorld + r) * kMaxRowsF + rem / kRowVecs) * (kFinH * 2) +
            int64_t(rem % kRowVecs) * 16);
  }
}
constexpr int kFinSmemRow = kFinH * 2 + 64 * 4;
constexpr int kFinSmemExtra = kFinSmemRow + kBatch * kProjThreads * 16;
template <int kMode, int kMT, bool kHasPre, bool kHasRouter, bool kFin = false>
__global__ void __launch_bounds__(kProjThreads, 2) proj_comm_boundary_kernel(const __grid_constant__ Params p) {
  constexpr int kRows = 16 * kMT;
  constexpr int kK = proj_k<kMode>;
  constexpr int kKc = proj_kcta<kMode>;
  constexpr int kLdx = proj_ldx<kMode>;
  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __shared__ RowXchg xchg;
  bf16_t* xs = reinterpret_cast<bf16_t*>(dyn_smem);
  float* part = reinterpret_cast<float*>(dyn_smem + kRows * kLdx * 2);
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid % 32;
  int g = lane / 4;
  int q = lane % 4;
  int M = p.num_rows;
  int crank = cluster_rank();
  Deadline dl;
  constexpr int kPartLd = kMode == kGather ? 64 + 4 : 8 + 1;
  float* recv = part + kRows * kPartLd;
  uint64_t* kbar = reinterpret_cast<uint64_t*>(recv + 8 * kRows * kVec);
  uint64_t* fbar = reinterpret_cast<uint64_t*>(dyn_smem + proj_smem_bytes<kMode, kMT>() + 1024);
  if (tid == 0) {
    row_xchg_init(&xchg, kHasPre);
    if constexpr (kMode == kGather) mbar_expect(kbar, 8 * M * kVec * 4);
    if constexpr (kFin) {
      mbar_init(fbar, 1);
      if (bid / 8 < M) mbar_arrive_expect_tx(fbar, kFsExpectTx);
    }
    fence_mbar_init();
  }
  cluster_arrive();
  int slice = kMode == kGather ? crank : 0;
  int n_base = kMode == kGather ? (bid / 8) * 64 : bid * 64;
  const bf16_t* wrow = p.w + int64_t(n_base + warp * 8 + g) * kK + slice * kKc;
  uint4 wv[2][kBatch];
  load_w_batch(wv[0], wrow, 0);
  uint4* wsm = reinterpret_cast<uint4*>(dyn_smem + proj_smem_bytes<kMode, kMT>() + kFinSmemRow);
  if constexpr (kFin) {
    static_assert(kKc / 32 == 2 * kBatch);
    for (int u = 0; u < kBatch; ++u) cp_async16_row(wsm + u * kProjThreads + tid, wrow + (kBatch + u) * 32 + q * 8);
    cp_async_commit();
  }
  FinSplitW fin_w_pre;
  if constexpr (kFin) fin_w_pre = fin_split_load_w(p, crank);
  uint32_t phase;
  uint32_t count = pdl_count<true>(p.counter + bid, phase);
  uint64_t fin_direct_tk = 0;
  if constexpr (kFin) {
    static_assert(kMode == kGather && kMT == 1);
    bf16_t* fin_row = reinterpret_cast<bf16_t*>(dyn_smem + proj_smem_bytes<kMode, kMT>());
    float* fin_red = reinterpret_cast<float*>(fin_row + kFinH);
    cluster_wait();
    if (bid / 8 < M) fin_split_push(p, bid / 8, crank, phase, fin_red, fin_row, fbar, fin_w_pre, dl);
    fin_direct_slice<kRows, kLdx>(p, xs, slice, phase, M, dl);
  } else {
    stage_x<kRows, kKc, kLdx, kK>(xs, p.x, M, slice * kKc);
  }
  __syncthreads();
  float acc[kMT][4] = {};
  if constexpr (kFin) {
    cp_async_wait_all();
    for (int u = 0; u < kBatch; ++u) wv[1][u] = wsm[u * kProjThreads + tid];
    dot_batch<kMT, kLdx, false>(acc, wv[0], xs, 0);
    dot_batch<kMT, kLdx, false>(acc, wv[1], xs, 1);
  } else {
    tile_dot<kMT, kLdx, kKc / 32>(acc, wv, xs, wrow);
  }
  if constexpr (kMode == kGather) {
    int cgroup = bid / 8;
    store_frags<kMT, kPartLd>(part, warp * 8 + 2 * q, acc);
    __syncthreads();
    if constexpr (!kFin) cluster_wait();
    scatter_cols<kRows, kPartLd>(part, recv, kbar, crank, M);
    mbar_wait_cluster(kbar, dl);
    if (tid < M) {
      float f[kVec];
      sum_recv<kRows>(recv, tid, f);
      push_vec<kMode>(p, phase, tid, cgroup * 64 + crank * 8, pack8(f));
    }
  } else {
    store_frags<kMT, kPartLd>(part + warp * kRows * kPartLd, 2 * q, acc);
    __syncthreads();
    for (int e = tid; e < M * 8; e += kProjThreads) {
      int m = e / 8;
      int w = e % 8;
      push_vec<kMode>(p, phase, m, bid * 64 + w * 8, pack8(part + w * kRows * kPartLd + m * kPartLd));
    }
    cluster_wait();
  }
  if constexpr (kMode == kReduce2)
    reduce_scatter_chunk(p, phase, bid * kProjThreads + tid, gridDim.x * kProjThreads, dl);
  if constexpr (kFin) fin_direct_tk = fin_direct_ticket(p, bid / kProjRowCtas >= M);
  int base = (crank / kProjRowCtas) * kProjRowCtas;
  boundary_rows<kMode, kHasPre, kHasRouter>(p, phase, bid % kProjRowCtas, base, bid / kProjRowCtas,
                                            gridDim.x / kProjRowCtas, &xchg, dl);
  if constexpr (kFin) {
    if (bid / kProjRowCtas >= M)
      fin_direct_zero(p, fin_direct_tk, phase, M, bid - kProjRowCtas * M, gridDim.x - kProjRowCtas * M, dl);
  }
  flip_counters(p, count);
}
struct CudaDevice : SymbolicDevice {
  CudaDevice() { set_options<kDLCUDA>(); }
};
using ::chk;
template <typename T>
inline T* chk(OptTensor t, std::initializer_list<details::SizeRef> shape, SymbolicDevice& d) {
  return t.has_value() ? chk<T>(t.value(), shape, d) : nullptr;
}
// Symmetric-buffer transport, bound once at setup.
inline Params g_tr{};
inline void bind_transport(TensorView ptrs, TensorView counter, int64_t rank) {
  CudaDevice d;
  g_tr.counter = chk<uint32_t>(counter, {kMaxBlocks}, d);
  RuntimeCheck(ptrs.numel() == kWorld + 2 && ptrs.device().device_type == kDLCPU && rank >= 0 && rank < kWorld,
               "ptrs: CPU [peers, local, mc]; rank");
  const auto* pv = dp<const int64_t>(ptrs);
  for (int i = 0; i < kWorld; ++i) g_tr.peers[i] = Addr{pv[i]};
  g_tr.local = Addr{pv[kWorld]};
  g_tr.mc = Addr{pv[kWorld + 1]};
  g_tr.rank = int(rank);
  RuntimeCheck(g_tr.local == g_tr.peers[rank] && g_tr.mc != nullptr, "bad buffer pointers");
}
template <typename P>
inline int set_transport(P& p, SymbolicSize& M, int lo, int hi) {
  int num_rows = int(M.unwrap());
  RuntimeCheck(num_rows >= lo && num_rows <= hi, "num_rows ", num_rows, " outside [", lo, ", ", hi, "]");
  if constexpr (requires { p.peers; })
    for (int i = 0; i < kWorld; ++i) p.peers[i] = g_tr.peers[i];
  p.local = g_tr.local;
  p.mc = g_tr.mc;
  p.counter = g_tr.counter;
  p.rank = g_tr.rank;
  p.num_rows = num_rows;
  return num_rows;
}
template <auto kKernel, int kThreads, int kSmem, int kCluster, int kGrid>
void check_fit(int margin) {
  set_dyn_smem(kKernel, kSmem);
  int fits = 0;
  if (kCluster > 1) {
    cudaLaunchAttribute attr{.id = cudaLaunchAttributeClusterDimension};
    attr.val.clusterDim = {unsigned(kCluster), 1, 1};
    cudaLaunchConfig_t cfg{dim3(kGrid), dim3(kThreads), size_t(kSmem), nullptr, &attr, 1};
    RuntimeDeviceCheck(cudaOccupancyMaxActiveClusters(&fits, kKernel, &cfg));
  } else {
    int per_sm = 0;
    RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kKernel, kThreads, kSmem));
    int dev = 0, sms = 0;
    RuntimeDeviceCheck(cudaGetDevice(&dev));
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    fits = per_sm * sms;
  }
  int need = kGrid / kCluster;
  RuntimeCheck(fits >= need + margin, "kernel with ", kThreads, " threads, ", kSmem, " B smem: ", fits,
               " co-resident clusters < ", need, " + margin ", margin);
}
// Each launched instantiation registers its residency check at load time.
inline std::vector<void (*)(int)>& fit_checks() {
  static std::vector<void (*)(int)> checks;
  return checks;
}
template <auto... kShape>
inline bool registered = (fit_checks().push_back(check_fit<kShape...>), true);
inline void check_residency(int64_t margin) {
  RuntimeCheck(fit_checks().size() == 19, "expected 19 registered kernels, got ", fit_checks().size());
  for (auto check : fit_checks()) check(int(margin));
}
template <auto kKernel, int kSmem, int kCluster, int kMaxGrid = kProjGrid, int kThreads = kProjThreads, typename... P>
inline void launch(int grid, DLDevice device, const P&... params) {
  (void)registered<kKernel, kThreads, kSmem, kCluster, kMaxGrid>;
  set_dyn_smem(kKernel, kSmem);
  LaunchKernel(grid, kThreads, device, kSmem)
      .config({.use_pdl = true, .cluster_dim = kCluster > 1 ? std::optional(dim3(kCluster, 1, 1)) : std::nullopt})(
          kKernel, params...);
}
template <int kMode, int kMT, bool kHasPre, bool kHasRouter, bool kFin = false>
inline void launch_proj(const Params& params, DLDevice device) {
  constexpr auto kernel = proj_comm_boundary_kernel<kMode, kMT, kHasPre, kHasRouter, kFin>;
  if constexpr (kMode == kGather)
    RuntimeDeviceCheck(
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
  launch<kernel, proj_smem_bytes<kMode, kMT>() + (kFin ? kFinSmemExtra : 0), proj_cluster<kMode>>(
      kProjGrid, device, params);
}
template <int kS>
SGL_DEVICE float row_cta_sum(float v, float* red, int lt, int bar_id) {
  int lane = lt % 32;
  v = warp_sum(v);
  if (lane == 0) red[lt / 32] = v;
  bar_sync(bar_id, kS);
  return warp_sum(lane < kS / 32 ? red[lane] : 0.0f);
}
constexpr int kRowSmemBytes = kHidden * (4 + 4 + 2 + 2);
template <int kMode, int kS, int kR, bool kHasPre>
__global__ void __launch_bounds__(kS* kR, 1) row_boundary_kernel(const __grid_constant__ Params p) {
  static_assert(kMode == kGather || (kMode == kReduce2 && kHasPre));
  constexpr int kP = kHidden / (kVec * kS);
  __shared__ float red[kR][2][kS / 32];
  extern __shared__ __align__(16) uint8_t row_smem[];
  float* s_alpha = reinterpret_cast<float*>(row_smem);
  float* s_beta = s_alpha + kHidden;
  bf16_t* s_post_w = reinterpret_cast<bf16_t*>(s_beta + kHidden);
  bf16_t* s_pre_w = s_post_w + kHidden;
  int part = threadIdx.x / kS;
  int tid = threadIdx.x % kS;
  int bar_id = 1 + part;
  int bid = blockIdx.x;
  int m = bid + kMaxBlocks * part;
  int gtid = bid * (kS * kR) + threadIdx.x;
  int gthreads = gridDim.x * (kS * kR);
  int M = p.num_rows;
  Deadline dl;
  if constexpr (kHasPre) {
    for (int i = threadIdx.x; i < kHidden / 4; i += kS * kR) {
      cp_async16_row(s_alpha + 4 * i, p.alpha + 4 * i);
      cp_async16_row(s_beta + 4 * i, p.beta + 4 * i);
    }
    for (int i = threadIdx.x; i < kHidden / kVec; i += kS * kR) {
      if constexpr (kMode == kGather) cp_async16_row(s_post_w + kVec * i, p.post_weight + kVec * i);
      cp_async16_row(s_pre_w + kVec * i, p.pre_weight + kVec * i);
    }
    cp_async_commit();
  }
  uint32_t phase;
  uint32_t count = pdl_count<false>(p.counter + bid, phase);
  push_input<kMode>(p, phase, gtid, gthreads);
  if constexpr (kMode == kReduce2) reduce_scatter_chunk(p, phase, gtid, gthreads, dl);
  cp_async_wait_all();
  __syncthreads();
  if (m < M) {
    int64_t row = int64_t(m) * kHidden;
    float sv[kP][kVec], v[kP][kVec];
    for (int q = 0; q < kP; ++q)
      if constexpr (kHasPre) load8f(p.stream + row + kVec * (tid + kS * q), sv[q]);
    uint8_t* slot[kP];
    uint4 bv[kP];
    for (int q = 0; q < kP; ++q) {
      slot[q] = p.local + g_vec<kChunk / kVec>(phase, m, tid + kS * q);
      bv[q] = ld_relaxed(slot[q]);
    }
    poll_all<kP>(bv, [&](int q) { return slot[q]; }, dl);
    for (int q = 0; q < kP; ++q) {
      st_zero(slot[q]);
      unpack8(bv[q], v[q]);
      if constexpr (!kHasPre) stv<uint4>(p.output + row + kVec * (tid + kS * q), bv[q]);
    }
    int c0 = kVec * tid;
    if constexpr (kHasPre)
      boundary_norm<kMode, kP, kVec * kS, false>(
          p, true, row + c0, v, sv, s_alpha + c0, s_beta + c0, s_post_w + c0, s_pre_w + c0,
          [&](float (&x)[kP][kVec], int i) {
            float s = 0.0f;
            for (int q = 0; q < kP; ++q)
              for (int e = 0; e < kVec; ++e) s = __fmaf_rn(x[q][e], x[q][e], s);
            return row_cta_sum<kS>(s, red[part][i], tid, bar_id);
          });
  }
  flip_counters(p, count);
}
inline void set_fin(Params& p, SymbolicSize& M, SymbolicDevice& d, TensorView x, TensorView s, TensorView ids,
                    TensorView w, double eps, int64_t rnd) {
  p.fin_x = chk<bf16_t>(x, {M, 8, kFinH}, d);
  p.fin_s = chk<float>(s, {M, 8}, d);
  p.fin_ids = chk<int32_t>(ids, {M, 8}, d);
  p.fin_w = dp<bf16_t>(w);  // setup-checked
  p.fin_eps = float(eps);
  p.fin_round = int(rnd);
}
template <int kMode, bool kHasPre>
struct CommBoundary {
  static constexpr int kN = kMode == kGather ? kChunk : kHidden;
  static_assert(kN == kProjGrid * (kMode == kGather ? 8 : 64));
  template <int kS>
  static void launch_rows(const Params& params, DLDevice device) {
    launch<row_boundary_kernel<kMode, kS, 2, kHasPre>, kHasPre ? kRowSmemBytes : 0, 1, kMaxBlocks, 2 * kS>(
        kMaxBlocks, device, params);
  }
  static void run(TensorView x, OptTensor w, TensorView stream, TensorView new_stream, TensorView output,
                  OptTensor router, OptTensor post_weight, OptTensor pre_weight, TensorView alpha, TensorView beta,
                  double post_eps, double pre_eps, int64_t final_norm, OptTensor aux, OptTensor fin_s,
                  OptTensor fin_ids, OptTensor fin_w, double fin_eps, int64_t fin_round, OptTensor fin_sync) {
    auto M = SymbolicSize{"num_rows"}, S = SymbolicSize{"splits"};
    CudaDevice d;
    bool proj = w.has_value(), fin = kMode == kGather && fin_s.has_value(),
         part = kMode == kGather && !proj && x.ndim() == 3;
    Params params{};
    params.x = fin || part ? nullptr : chk<bf16_t>(x, {M, proj ? proj_k<kMode> : kN}, d);
    if (part) {
      params.part = chk<fp32_t>(x, {S, M, kN}, d);
      params.splits = int(S.unwrap());
    }
    params.stream = chk<fp32_t>(stream, {M, kHidden}, d);
    params.new_stream = chk<fp32_t>(new_stream, {M, kHidden}, d);
    params.output = chk<bf16_t>(output, {M, kHidden}, d);
    params.router = chk<fp32_t>(router, {M, kHidden}, d);
    params.aux = chk<bf16_t>(aux, {M, kHidden}, d);
    // per-boundary norm weights asserted at setup
    params.post_weight = chk<bf16_t>(post_weight, {kHidden}, d);
    params.pre_weight = chk<bf16_t>(pre_weight, {kHidden}, d);
    params.alpha = chk<fp32_t>(alpha, {kHidden}, d);
    params.beta = chk<fp32_t>(beta, {kHidden}, d);
    RuntimeCheck(!router.has_value() || (kMode == kReduce1 && kHasPre),
                 "router output only on the one-shot attention boundary");
    int num_rows = set_transport(params, M, 1, kMode == kReduce1 ? kMaxRowsA : kMaxRowsG);
    params.post_eps = float(post_eps);
    params.pre_eps = float(pre_eps);
    params.final_norm = int(final_norm);
    auto device = d.unwrap();
    RuntimeCheck(!fin || (proj && num_rows <= kFinDirectRows), "fused MoE tail: w and at most 8 rows");
    if (!proj) {
      RuntimeCheck(kMode != kReduce1 && num_rows > 32, "at most 32 rows go to the projection-fused boundary");
      if constexpr (kMode != kReduce1)
        num_rows < 192 ? launch_rows<256>(params, device) : launch_rows<512>(params, device);
      return;
    }
    params.w = chk<bf16_t>(w, {kN, proj_k<kMode>}, d);
    if (fin) {
      set_fin(params, M, d, x, fin_s.value(), fin_ids.value(), fin_w.value(), fin_eps, fin_round);
      params.fin_sync = reinterpret_cast<uint64_t*>(chk<int64_t>(fin_sync.value(), {1}, d));
    }
    RuntimeCheck(num_rows <= 32 && (kMode != kReduce2 || num_rows > 16),
                 "projection-fused path is for at most 32 rows, more than 16 on the two-shot path");
    RuntimeCheck(al16(params.x, params.w), "x and w must be 16B aligned");
    if constexpr (kMode == kReduce1)
      router.has_value() ? launch_proj<kMode, 1, kHasPre, true>(params, device)
                         : launch_proj<kMode, 1, kHasPre, false>(params, device);
    else if constexpr (kMode == kGather)
      fin              ? launch_proj<kMode, 1, kHasPre, false, true>(params, device)
      : num_rows <= 16 ? launch_proj<kMode, 1, kHasPre, false>(params, device)
                       : launch_proj<kMode, 2, kHasPre, false>(params, device);
    else
      launch_proj<kMode, 2, kHasPre, false>(params, device);
  }
};
constexpr int kFrontK = 8192;
constexpr int kFrontSlice = 1024;
constexpr int kFrontLdx = kFrontSlice + 32;
constexpr int kFrontLdf = kFrontSlice + 16;
constexpr int kFrontCols = 512;
constexpr int kFrontExperts = 256;
constexpr int kFrontMaxT = 32;
constexpr int kFrontProjClusters = kFrontCols / 64;
constexpr int kFrontRouterClusters = kFrontExperts / 32;
constexpr int kFrontGrid = 8 * (kFrontProjClusters + kFrontRouterClusters);
constexpr int kFrontPartLd = 64 + 4;
constexpr int kFrontTopK = 8;
constexpr int kFrontRankExperts = kFrontExperts / kWorld;
constexpr int kFrontClusterExperts = kFrontRankExperts / kFrontRouterClusters;
constexpr int kFrontRwLd = kFrontSlice + 4;
constexpr int kFrontRwBytes = kFrontClusterExperts * kFrontRwLd * 4;
constexpr int64_t kFrontLogitOff = 64 * 1024;
static_assert(kFrontClusterExperts == 4 && kFrontRouterClusters == 8);
static_assert(int64_t(kFrontMaxT) * kFrontCols * 2 <= kFrontLogitOff);
static_assert(kFrontLogitOff + int64_t(kFrontMaxT) * kFrontRouterClusters * 16 <= kSlotG);
static_assert(kFrontGrid == kMaxBlocks);
struct FrontParams {
  const bf16_t* x;
  const float* x32;
  const bf16_t* wp;
  const float* wr;
  const uint4* wf;
  const float* bias;
  float* logits;
  bf16_t* out;
  float* topk_weights;
  int32_t* topk_ids;
  int32_t* packed_topk_ids;
  uint8_t* local;
  uint8_t* mc;
  uint32_t* counter;
  int rank;
  int num_rows;
  float router_output_multiplier;
  float route_scale;
  float division_eps;
  bf16_t* y;
  const bf16_t* nw;
  float neps;
  int local_start;
  int32_t* local_ids;
  int32_t* offsets;
  int32_t* slots;
  int32_t* unit_info;
  int32_t* num_units;
  uint32_t* prep_ctr;
  bf16_t* xg;
};
constexpr int kPrepE = 32;
constexpr int kPrepRowsPerUnit = 16;
constexpr int kFrontFoldRowBytes = kFrontCols * 2;
template <int kMT, bool kTf32>
constexpr int front_smem_bytes() {
  constexpr int rows = 16 * kMT;
  constexpr int xs_bf16 = rows * kFrontLdx * 2;
  constexpr int xs_f32 = 16 * kFrontLdf * 4;
  constexpr int xs = kTf32 ? (xs_f32 > xs_bf16 ? xs_f32 : xs_bf16) : xs_bf16;
  constexpr int base = xs + 2 * rows * kFrontPartLd * 4 + 8 * rows * kVec * 4 + 16;
  return (kTf32 || kMT == 2) ? base : base + kFrontRwBytes;
}
static_assert(8 * kFrontLdf * 4 >= kFrontRwBytes && 2 * 32 * kFrontPartLd * 4 >= kFrontRwBytes);
static_assert(16 * kFrontLdx * 2 >= 2 * 8 * kFrontFoldRowBytes && 32 * kFrontLdx * 2 >= 4 * 8 * kFrontFoldRowBytes);
SGL_DEVICE float fold_rstd(const float* part, float eps) {
  return rsqrtf(((part[0] + part[2]) + (part[1] + part[3])) / float(kWorld * kFrontCols) + eps);
}
// Lane 0: sum of squares of 4-column group c of each rank's 512 columns.
SGL_DEVICE float fold_sumsq(const uint4* row, int c) {
  const uint8_t* rowb = reinterpret_cast<const uint8_t*>(row);
  float s = 0.f;
  for (int r = 0; r < 8; ++r) {
    uint2 u = ldv<uint2>(rowb + (c / 2 + 64 * r) * 16 + (c % 2) * 8);
    const __nv_bfloat162* uv = reinterpret_cast<const __nv_bfloat162*>(&u);
    float e[4] = {__low2float(uv[0]), __high2float(uv[0]), __low2float(uv[1]), __high2float(uv[1])};
    for (int q4 = 0; q4 < 4; ++q4) s = fmaf(e[q4], e[q4], s);
  }
  for (int d = 16; d > 0; d >>= 1) s += __shfl_down_sync(0xffffffffu, s, d);
  return s;
}
SGL_DEVICE uint4 fold_norm8(const float (&x)[kVec], float rstd, const bf16_t* nw) {
  float w[kVec];
  unpack8(ldv<uint4>(nw), w);
  uint32_t o[4];
  for (int i = 0; i < 4; ++i) o[i] = pack_bf16x2((x[2 * i] * rstd) * w[2 * i], (x[2 * i + 1] * rstd) * w[2 * i + 1]);
  return ldv<uint4>(o);
}
SGL_DEVICE void mma_tf32_1688(float (&c)[4], float a0, float a1, float a2, float a3, float b0, float b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(a2)), "r"(__float_as_uint(a3)),
        "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
}
SGL_DEVICE float to_tf32(float x) {
  uint32_t r;
  asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));  // TF32 rounding, as cuBLAS
  return __uint_as_float(r);
}
SGL_DEVICE float rt_sigmoid(float x) {
  return div_full(1.0f, ex2_approx((0.0f - x) * 1.4426950408889634f) + 1.0f);
}
SGL_DEVICE int32_t rt_pack_id_weight(int32_t expert_id, float weight) {
  auto w = DTypeTrait<bf16_t>::from(weight);
  uint16_t bits;
  __builtin_memcpy(&bits, &w, sizeof(bits));
  return (expert_id << 16) | int32_t(bits);
}
SGL_DEVICE float rt_warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
SGL_DEVICE void push_logits(const FrontParams& p, uint32_t phase, int m, int j, uint4 v) {
  int64_t off = g_slot(phase, p.rank) + kFrontLogitOff + (int64_t(m) * kFrontRouterClusters + j) * 16;
  mc_store_16B(p.mc + off, lamport_mark(v));
}
template <typename T>
SGL_DEVICE void swap_if(bool swap, T& a, T& b) {
  T lo = swap ? b : a;
  b = swap ? a : b;
  a = lo;
}
// Stock fused routing, a token per warp; score[v * 4 + j]: expert v * 128 + lane * 4 + j; lane k < 8: k-th pick.
SGL_DEVICE void route_warp(float (&score)[8], const float* bias_g, float mult, float scale, float eps, int& out_id,
                           float& weight) {
  constexpr int kEPL = 8;
  constexpr int kGroupExperts = 128;
  int lane = threadIdx.x % 32;
  float key[kEPL], bias[kEPL];
  int expert[kEPL];
  for (int v = 0; v < 2; ++v) {
    for (int j = 0; j < 4; ++j) expert[v * 4 + j] = v * kGroupExperts + lane * 4 + j;
    stv<float4>(bias + v * 4, ldv<float4>(bias_g + v * kGroupExperts + lane * 4));
  }
  for (int s = 0; s < kEPL; ++s) {
    score[s] *= mult;
    score[s] = rt_sigmoid(score[s]);
    key[s] = bias[s] + score[s];
  }
  for (int r = 0; r < kEPL; ++r) {
    for (int j = r % 2; j + 1 < kEPL; j += 2) {
      bool swap = key[j + 1] > key[j];
      swap_if(swap, key[j], key[j + 1]);
      swap_if(swap, expert[j], expert[j + 1]);
      swap_if(swap, score[j], score[j + 1]);
    }
  }
  float score_sum = 0.0f, out_score = 0.0f;
  out_id = 0;
#pragma unroll
  for (int k = 0; k < kFrontTopK; ++k) {
    float round_max = rt_warp_max(key[0]);
    bool is_head = key[0] == round_max;
    unsigned owners = 0;
    for (int g = 1; g >= 0; --g) {
      unsigned m = __ballot_sync(0xffffffffu, is_head && expert[0] / kGroupExperts == g);
      owners = (m != 0u) ? m : owners;
    }
    int owner = __ffs(owners) - 1;
    int winner = __shfl_sync(0xffffffffu, expert[0], owner);
    float selected = __shfl_sync(0xffffffffu, score[0], owner);
    bool pop = expert[0] == winner;
    for (int s = 0; s + 1 < kEPL; ++s)
      if (s + k <= kFrontTopK - 2) {
        key[s] = pop ? key[s + 1] : key[s];
        expert[s] = pop ? expert[s + 1] : expert[s];
        score[s] = pop ? score[s + 1] : score[s];
      }
    score_sum += selected;
    if (lane == k) {
      out_id = winner;
      out_score = selected;
    }
  }
  weight = out_score * div_full(scale, score_sum + eps);
}
SGL_DEVICE void route_tokens(const FrontParams& p, int token, uint32_t phase, Deadline& dl, int* sh_ids) {
  int lane = threadIdx.x % 32;
  float score[8];
  uint8_t* slot[2];
  uint4 g4[2];
  for (int v = 0; v < 2; ++v)
    slot[v] = p.local + kFrontLogitOff + g_vec<kFrontRouterClusters>(phase, token, v * 32 + lane);
  poll2_warp(slot, g4, dl);
  for (int v = 0; v < 2; ++v) {
    stv<uint4>(score + v * 4, g4[v]);
    stv<uint4>(p.logits + token * kFrontExperts + v * 128 + lane * 4, g4[v]);
  }
  int out_id;
  float weight;
  route_warp(score, p.bias, p.router_output_multiplier, p.route_scale, p.division_eps, out_id, weight);
  if (lane < kFrontTopK) {
    p.topk_ids[token * kFrontTopK + lane] = out_id;
    p.topk_weights[token * kFrontTopK + lane] = weight;
    p.packed_topk_ids[token * kFrontTopK + lane] = rt_pack_id_weight(out_id, weight);
    if (sh_ids != nullptr) sh_ids[token * kFrontTopK + lane] = out_id;
  }
}
// SP prefill routing; logits = hi + lo as stock's acc += lo; rows >= n_real get id -1.
__global__ void __launch_bounds__(256) sp_route_kernel(const float* hi, const float* lo, const float* bias, float mult,
                                                       float scale, float eps, int rows, int row0, const int32_t* n_real,
                                                       float* weights, int32_t* ids, uint8_t* mc) {
  int lane = threadIdx.x % 32, t = blockIdx.x * 8 + threadIdx.x / 32;
  if (t < rows) {
    float score[8];
    for (int v = 0; v < 2; ++v) {
      int64_t o = int64_t(t) * kFrontExperts + v * 128 + lane * 4;
      float4 a = ldv<float4>(hi + o), b = ldv<float4>(lo + o);
      score[v * 4] = __fadd_rn(a.x, b.x);
      score[v * 4 + 1] = __fadd_rn(a.y, b.y);
      score[v * 4 + 2] = __fadd_rn(a.z, b.z);
      score[v * 4 + 3] = __fadd_rn(a.w, b.w);
    }
    int id;
    float w;
    route_warp(score, bias, mult, scale, eps, id, w);
    int e[4];
    for (int i = 0; i < 4; ++i) {
      int k = lane * 4 + i;
      int a = __shfl_sync(0xffffffffu, id, k & 7), b = __shfl_sync(0xffffffffu, __float_as_int(w), k & 7);
      e[i] = k < 8 ? a : b;
    }
    if (lane < kFrontTopK) {
      weights[t * kFrontTopK + lane] = w;
      ids[t * kFrontTopK + lane] = n_real != nullptr && row0 + t >= *n_real ? -1 : id;
    }
    if (lane < 4) mc_store_16B(mc + int64_t(row0 + t) * 64 + lane * 16, make_uint4(e[0], e[1], e[2], e[3]));
  }
  __threadfence_system();
}
// Lane e holds expert e's row count; returns its first row.
template <int kRowsPerUnit, bool kBySize, typename P>
SGL_DEVICE int expert_units(const P& p, int c, bool write) {
  int lane = threadIdx.x % 32;
  int units = (c + kRowsPerUnit - 1) / kRowsPerUnit;
  int incl = c, uincl = units;
  for (int d = 1; d < 32; d <<= 1) {
    int v = __shfl_up_sync(0xffffffffu, incl, d);
    int u = __shfl_up_sync(0xffffffffu, uincl, d);
    if (lane >= d) {
      incl += v;
      uincl += u;
    }
  }
  if (write) {
    int first = uincl - units;
    if constexpr (kBySize) {
      first = 0;
#pragma unroll 1
      for (int o = 0; o < 32; ++o) {
        int c_o = __shfl_sync(0xffffffffu, c, o);
        int u_o = __shfl_sync(0xffffffffu, units, o);
        if (c_o > c || (c_o == c && o < lane)) first += u_o;
      }
    }
    p.offsets[lane] = incl - c;
    if (lane == 31) {
      p.offsets[kPrepE] = incl;
      p.num_units[0] = uincl;
    }
    for (int u = 0; u < units; ++u) p.unit_info[first + u] = (lane << 16) | (u * kRowsPerUnit);
  }
  return incl - c;
}
SGL_DEVICE void front_slot_lists(const FrontParams& p, const int* sh_ids) {
  constexpr int kWarps = kProjThreads / 32;
  static_assert(kFrontMaxT * kFrontTopK <= kProjThreads && kPrepE == 32);
  __shared__ int sh_whist[kWarps][kPrepE];
  __shared__ int sh_wbase[kWarps][kPrepE];
  __shared__ int sh_off[kPrepE];
  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid % 32;
  int num_slots = p.num_rows * kFrontTopK;
  sh_whist[warp][lane] = 0;
  int id = tid < num_slots ? (sh_ids != nullptr ? sh_ids[tid] : __ldcg(p.topk_ids + tid)) - p.local_start : -1;
  int local = (tid < num_slots && id >= 0 && id < kPrepE) ? id : -1;
  if (tid < num_slots) p.local_ids[tid] = local;
  __syncthreads();
  unsigned same = __match_any_sync(0xffffffffu, local);
  int rank_in_warp = __popc(same & ((1u << lane) - 1u));
  if (local >= 0 && rank_in_warp == 0) sh_whist[warp][local] = __popc(same);
  __syncthreads();
  if (warp == 0) {
    int count = 0;
    for (int w = 0; w < kWarps; ++w) {
      sh_wbase[w][lane] = count;
      count += sh_whist[w][lane];
    }
    sh_off[lane] = expert_units<kPrepRowsPerUnit, false>(p, count, true);
  }
  __syncthreads();
  if (local >= 0) p.slots[sh_off[local] + sh_wbase[warp][local] + rank_in_warp] = tid;
}
// recv[rank][kRpr][kW]: hi half, then lo.
template <int kRpr, int kW>
SGL_DEVICE float recv_sum(const float* recv, int i, int j, bool lo_too) {
  float hi = 0.0f, lo = 0.0f;
  for (int s8 = 0; s8 < 8; ++s8) {
    hi += recv[(s8 * kRpr + i) * kW + j];
    lo += recv[(s8 * kRpr + i) * kW + kW / 2 + j];
  }
  return lo_too ? hi + lo : hi;
}
template <int kMT, bool kTf32>
__global__ void __launch_bounds__(kProjThreads, 2) moe_front_kernel(const __grid_constant__ FrontParams p) {
  static_assert(!kTf32 || kMT == 1);
  constexpr int kRows = 16 * kMT;
  constexpr int kTailBytes = (kTf32 || kMT == 2) ? 0 : kFrontRwBytes;
  constexpr int kXsBytes =
      front_smem_bytes<kMT, kTf32>() - kTailBytes - (2 * kRows * kFrontPartLd * 4 + 8 * kRows * kVec * 4 + 16);
  extern __shared__ __align__(16) uint8_t dyn_smem[];
  bf16_t* xs = reinterpret_cast<bf16_t*>(dyn_smem);
  float* xf = reinterpret_cast<float*>(dyn_smem);
  float* part = reinterpret_cast<float*>(dyn_smem + kXsBytes);
  float* recv = part + 2 * kRows * kFrontPartLd;
  uint64_t* kbar = reinterpret_cast<uint64_t*>(recv + 8 * kRows * kVec);
  __shared__ float nloc[4][4];
  __shared__ __align__(8) uint64_t kbar2;
  __shared__ int last_flag;
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid % 32;
  int g = lane / 4;
  int q = lane % 4;
  int M = p.num_rows;
  int crank = cluster_rank();
  int cl = bid / 8;
  bool is_router = cl >= kFrontProjClusters;
  int k0 = crank * kFrontSlice;
  Deadline dl;
  int own_rows = is_router ? (M > crank ? (M - 1 - crank) / 8 + 1 : 0) : M;
  bool fold = p.y != nullptr;
  int rows_c = (fold && !is_router && M > cl) ? (M - 1 - cl) / 8 + 1 : 0;
  if (tid == 0) {
    mbar_expect(kbar, 8 * own_rows * kVec * 4);
    mbar_expect(&kbar2, 8 * rows_c * kFrontFoldRowBytes);
    fence_mbar_init();
  }
  cluster_arrive();
  uint32_t count = 0, phase;
  if (!is_router) {
    const bf16_t* wrow = p.wp + int64_t(cl * 64 + warp * 8 + g) * kFrontK + k0;
    uint4 wv[2][kBatch];
    load_w_batch(wv[0], wrow, 0);
    // this CTA's 64 x 1024 weight slice into L2 while the attention boundary exchanges (weights only)
    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(p.wp + int64_t(cl * 64) * kFrontK + k0);
    for (int i = tid; i < 64 * kFrontSlice * 2 / 128; i += kProjThreads)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w0 + int64_t(i / 16) * kFrontK * 2 + i % 16 * 128));
    count = pdl_count<true>(p.counter + bid, phase);
    stage_x<kTf32 ? 8 : kRows, kFrontSlice, kFrontLdx, kFrontK>(xs, p.x, M, k0);
    __syncthreads();
    float acc[kMT][4] = {};
    tile_dot_rolled<kMT, kFrontLdx, kFrontSlice / 32, kTf32>(acc, wv, xs, wrow);
    store_frags<kMT, kFrontPartLd>(part, warp * 8 + 2 * q, acc);
  } else {
    int rc = cl - kFrontProjClusters;
    float* wsm;
    if constexpr (kTf32) {
      wsm = xf + 8 * kFrontLdf;
    } else if constexpr (kMT == 2) {
      wsm = part;
    } else {
      wsm = reinterpret_cast<float*>(dyn_smem + front_smem_bytes<kMT, kTf32>() - kFrontRwBytes);
    }
    const float* wsrc = p.wr + int64_t(p.rank * kFrontRankExperts + rc * kFrontClusterExperts) * kFrontK + k0;
    for (int i = tid; i < kFrontClusterExperts * (kFrontSlice / 4); i += kProjThreads) {
      int e = i / (kFrontSlice / 4);
      int c4 = (i % (kFrontSlice / 4)) * 4;
      cp_async16_row(wsm + e * kFrontRwLd + c4, wsrc + int64_t(e) * kFrontK + c4);
    }
    cp_async_commit();
    float acc_hi[kMT][4] = {}, acc_lo[kMT][4] = {};
    int h = warp;
    const float* wrow = wsm + (g & 3) * kFrontRwLd + h * (kFrontSlice / 2);
    count = pdl_count<true>(p.counter + bid, phase);
    if constexpr (kTf32) {
      float4 xr[kFrontSlice / 8 / 16];
      {
        const float* xsrc = p.x32 + int64_t(g) * kFrontK + k0 + (kFrontSlice / 8) * warp + 4 * q;
        for (int c = 0; c < kFrontSlice / 8 / 16; ++c) xr[c] = g < M ? ldv<float4>(xsrc + 16 * c) : float4{};
      }
      cp_async_wait_all();
      __syncthreads();
      {
        const float* wr8 = wsm + (g & 3) * kFrontRwLd + (kFrontSlice / 8) * warp + 4 * q;
        for (int c = 0; c < kFrontSlice / 8 / 16; ++c) {
          float4 w = ldv<float4>(wr8 + 16 * c);
          float4 xa = xr[c];
          mma_tf32_1688(acc_hi[0], to_tf32(xa.x), 0.0f, to_tf32(xa.y), 0.0f, to_tf32(w.x), to_tf32(w.y));
          mma_tf32_1688(acc_hi[0], to_tf32(xa.z), 0.0f, to_tf32(xa.w), 0.0f, to_tf32(w.z), to_tf32(w.w));
        }
      }
    } else {
      stage_x<kRows, kFrontSlice, kFrontLdx, kFrontK>(xs, p.x, M, k0);
      cp_async_wait_all();
      __syncthreads();
      if (warp < 2) {
#pragma unroll 2
        for (int c = 0; c < kFrontSlice / 2 / 32; ++c) {
          int kk = c * 32 + q * 8;
          float f[kVec];
          load8f(wrow + kk, f);
          uint32_t hi[4], lo[4];
          for (int i = 0; i < 4; ++i) {
            float h0 = round_bf16(f[2 * i]);
            float h1 = round_bf16(f[2 * i + 1]);
            hi[i] = pack_bf16x2(h0, h1);
            lo[i] = pack_bf16x2(f[2 * i] - h0, f[2 * i + 1] - h1);
          }
          int k = h * (kFrontSlice / 2) + kk;
          for (int mt = 0; mt < kMT; ++mt) {
            uint4 xa = ldv<uint4>(xs + (mt * 16 + g) * kFrontLdx + k);
            uint4 xb = ldv<uint4>(xs + (mt * 16 + g + 8) * kFrontLdx + k);
            mma_k32(acc_hi[mt], xa, xb, ldv<uint4>(hi));
            mma_k32(acc_lo[mt], xa, xb, ldv<uint4>(lo));
          }
        }
      }
    }
    __syncthreads();
    if constexpr (kTf32) {
      float* red = part;
      if (q < 2) {
        red[(warp * 8 + g) * 4 + 2 * q] = acc_hi[0][0];
        red[(warp * 8 + g) * 4 + 2 * q + 1] = acc_hi[0][1];
      }
      __syncthreads();
      if (tid < M * 8) {
        int m = tid / 8;
        int c = tid % 8;
        float v = 0.0f;
        if (c < 4) {
          v = red[m * 4 + c];
          for (int w = 1; w < kProjThreads / 32; ++w) v += red[(w * 8 + m) * 4 + c];
        }
        xf[m * 8 + c] = v;
      }
    } else {
      if (warp < 2) {
        store_frags<kMT, kFrontPartLd>(part + h * kRows * kFrontPartLd, 2 * q, acc_hi);
        store_frags<kMT, kFrontPartLd>(part + h * kRows * kFrontPartLd, 32 + 2 * q, acc_lo);
      }
      __syncthreads();
      for (int e = tid; e < M * 8; e += kProjThreads) {
        int m = e / 8;
        int c = e % 8;
        int col = c < 4 ? c : 32 + (c - 4);
        xf[m * 8 + c] = part[m * kFrontPartLd + col] + part[kRows * kFrontPartLd + m * kFrontPartLd + col];
      }
    }
  }
  __syncthreads();
  cluster_wait();
  if (!is_router) {
    scatter_cols<kRows, kFrontPartLd>(part, recv, kbar, crank, M);
  } else {
    for (int e = tid; e < M * 2; e += kProjThreads) {
      int m = e / 2;
      int hh = e % 2;
      float4 v = ldv<float4>(xf + m * 8 + hh * 4);
      st_async_v4(map_rank(recv + (crank * kRows + m / 8) * kVec + hh * 4, m % 8), v, map_rank(kbar, m % 8));
    }
  }
  mbar_wait_cluster(kbar, dl);
  if (!is_router) {
    if (tid < M) {
      float f[kVec];
      sum_recv<kRows>(recv, tid, f);
      int col = cl * 64 + crank * 8;
      int64_t off = g_slot(phase, p.rank) + (int64_t(tid) * kFrontCols + col) * 2;
      mc_store_16B(p.mc + off, lamport_mark(pack8(f)));
    }
    constexpr int kSliceVecs = kFrontCols / kVec;
    if (!fold) {
      gather_copy<kSliceVecs>(p.local, phase, p.out, M, bid * kProjThreads + tid, kFrontProjClusters * 8 * kProjThreads,
                              dl);
    } else {
      uint4* frow = reinterpret_cast<uint4*>(dyn_smem);
      int k = tid / 64;
      int i = tid % 64;
      bool act = k < rows_c;
      int m = cl + 8 * k;
      float xv[kVec];
      if (act) {
        uint4 val = poll(p.local + g_vec<kSliceVecs>(phase, m, crank * kSliceVecs + i), dl);
        unpack8(val, xv);
        float4 vf = ldv<float4>(&val);
        for (int dst = 0; dst < 8; ++dst)
          st_async_v4(map_rank(&frow[k * kSliceVecs * 8 + crank * kSliceVecs + i], dst), vf, map_rank(&kbar2, dst));
      }
      mbar_wait_cluster(&kbar2, dl);
      if (act) {
        float s0 = fold_sumsq(frow + k * kSliceVecs * 8, i);
        float s1 = fold_sumsq(frow + k * kSliceVecs * 8, i + 64);
        if (lane == 0) {
          nloc[k][i / 32] = s0;
          nloc[k][2 + i / 32] = s1;
        }
      }
      __syncthreads();
      if (act) {
        float rstd = fold_rstd(nloc[k], p.neps);
        int e0 = (crank * kSliceVecs + i) * kVec;
        uint4 o = fold_norm8(xv, rstd, p.nw + e0);
        stv<uint4>(p.y + int64_t(m) * kWorld * kFrontCols + e0, o);
      }
    }
  } else {
    int rc = cl - kFrontProjClusters;
    __syncthreads();
    if (tid < own_rows * 4) xf[tid] = recv_sum<kRows, kVec>(recv, tid / 4, tid % 4, !kTf32);
    __syncthreads();
    if (tid < own_rows) {
      int m = crank + 8 * tid;
      push_logits(p, phase, m, rc, ldv<uint4>(xf + tid * 4));
    }
    int nchunks = (M + 7) / 8;
    if (crank == 0 && rc < nchunks) {
      __shared__ int sh_route_ids[8 * kFrontTopK];
      int t = rc * 8 + warp;
      int* ids = nchunks == 1 ? sh_route_ids : nullptr;
      if (t < M) route_tokens(p, t, phase, dl, ids);
      if (fold) {
        __syncthreads();
        if (tid == 0) {
          int last = 1;
          if (nchunks > 1) {
            uint32_t old;
            asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.prep_ctr) : "memory");
            last = old == static_cast<uint32_t>(nchunks - 1);
            if (last) asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" ::"l"(p.prep_ctr) : "memory");
          }
          last_flag = last;
        }
        __syncthreads();
        if (last_flag) front_slot_lists(p, ids);
      }
    }
  }
  flip_counters(p, count);
}
inline int router_params(FrontParams& p, SymbolicSize& M, SymbolicDevice& d, int max_rows, TensorView x, TensorView wr,
                         TensorView bias, TensorView logits, TensorView topk_weights, TensorView topk_ids,
                         TensorView packed_topk_ids, double router_output_multiplier, double route_scale,
                         double division_eps) {
  p.x = chk<bf16_t>(x, {M, kFrontK}, d);
  p.wr = dp<float>(wr);  // per-layer weights, checked at setup
  p.bias = dp<float>(bias);
  p.logits = chk<float>(logits, {max_rows * kFrontExperts}, d);
  p.topk_weights = chk<float>(topk_weights, {M, kFrontTopK}, d);
  p.topk_ids = chk<int32_t>(topk_ids, {M, kFrontTopK}, d);
  p.packed_topk_ids = chk<int32_t>(packed_topk_ids, {M, kFrontTopK}, d);
  p.router_output_multiplier = float(router_output_multiplier);
  p.route_scale = float(route_scale);
  p.division_eps = float(division_eps);
  return set_transport(p, M, 1, max_rows);
}
template <int kMT, bool kTf32>
inline void launch_front(const FrontParams& params, DLDevice device) {
  launch<moe_front_kernel<kMT, kTf32>, front_smem_bytes<kMT, kTf32>(), 8>(kFrontGrid, device, params);
}
inline void moe_front(TensorView x, OptTensor x32, TensorView wp, TensorView wr, TensorView bias, TensorView logits,
                      TensorView out, TensorView topk_weights, TensorView topk_ids, TensorView packed_topk_ids,
                      double router_output_multiplier, double route_scale, double division_eps, OptTensor prep_y,
                      OptTensor prep_nw, double prep_eps, int64_t prep_local_start, OptTensor prep_ints,
                      OptTensor prep_ctr) {
  auto M = SymbolicSize{"num_rows"};
  CudaDevice d;
  FrontParams p{};
  int num_rows = router_params(p, M, d, kFrontMaxT, x, wr, bias, logits, topk_weights, topk_ids, packed_topk_ids,
                               router_output_multiplier, route_scale, division_eps);
  p.x32 = chk<float>(x32, {M, kFrontK}, d);
  p.wp = dp<bf16_t>(wp);
  p.out = chk<bf16_t>(out, {M, kWorld * kFrontCols}, d);
  RuntimeCheck(!x32.has_value() || num_rows <= 8, "tf32 router is for at most 8 rows");
  if (prep_y.has_value()) {
    int ns = num_rows * kFrontTopK;
    p.y = chk<bf16_t>(prep_y, {M, kWorld * kFrontCols}, d);
    p.nw = dp<bf16_t>(prep_nw.value());
    auto* ints = chk<int32_t>(prep_ints, {2 * ns + kPrepE + 2 + kPrepE + ns / kPrepRowsPerUnit}, d);
    p.prep_ctr = reinterpret_cast<uint32_t*>(chk<int32_t>(prep_ctr, {1}, d));
    p.neps = float(prep_eps);
    p.local_start = int(prep_local_start);
    p.local_ids = ints;
    p.slots = ints + ns;
    p.offsets = ints + 2 * ns;
    p.num_units = ints + 2 * ns + kPrepE + 1;
    p.unit_info = ints + 2 * ns + kPrepE + 2;
  }
  RuntimeCheck(al16(p.x, p.x32, p.wp, p.wr, p.out, p.y, p.nw), "16B alignment");
  auto device = d.unwrap();
  if (x32.has_value())
    launch_front<1, true>(p, device);
  else
    num_rows <= 16 ? launch_front<1, false>(p, device) : launch_front<2, false>(p, device);
}
constexpr int kRrRows = 32;
constexpr int kRrMaxT = 256;
constexpr int kRrXBytes = kRrRows * kFrontLdx * 2;
constexpr int kRrRecvBytes = 8 * (kRrRows / 8) * 64 * 4;
constexpr int kRrSmem = kRrXBytes + kRrRecvBytes;
constexpr int kRrChunks = kFrontSlice / 2 / 32;
constexpr int kRrRing = 4;
static_assert(kFrontRankExperts == 32 && kProjThreads == 256);
static_assert(2 * kRrRows * kFrontPartLd * 4 + (kRrRows / 8) * 32 * 4 <= kRrXBytes, "part + logits alias x");
static_assert(kFrontLogitOff + int64_t(kRrMaxT) * kFrontRouterClusters * 16 <= kSlotG);
static_assert(kRrMaxT <= kMaxRowsG && 8 * (kRrMaxT / kRrRows) <= kMaxBlocks);
static_assert(kRrChunks % kRrRing == 0);
SGL_DEVICE int64_t rr_frag_index(int s, int h, int c, int nt, int lane) {
  return int64_t(((((s * 2 + h) * kRrChunks + c) * 4 + nt) * 32 + lane)) * 2;
}
SGL_DEVICE void rr_load_frag(uint4 (&w)[2], const uint4* src) {
  w[0] = ld_weight(src);
  w[1] = ld_weight(src + 1);
}
__global__ void __launch_bounds__(kProjThreads, 2) router_rank_kernel(const __grid_constant__ FrontParams p) {
  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __shared__ __align__(8) uint64_t kbar;
  bf16_t* xs = reinterpret_cast<bf16_t*>(dyn_smem);
  float* part = reinterpret_cast<float*>(dyn_smem);
  float* lg = part + 2 * kRrRows * kFrontPartLd;
  float* recv = reinterpret_cast<float*>(dyn_smem + kRrXBytes);
  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid % 32;
  int g = lane / 4;
  int q = lane % 4;
  int M = p.num_rows;
  int crank = cluster_rank();
  int row0 = (blockIdx.x / 8) * kRrRows;
  int k0 = crank * kFrontSlice;
  int nt = warp % 4;
  int h = warp / 4;
  Deadline dl;
  if (tid == 0) {
    mbar_expect(&kbar, kRrRecvBytes);
    fence_mbar_init();
  }
  cluster_arrive();
  uint4 wr[kRrRing][2];
  for (int c = 0; c < kRrRing; ++c) rr_load_frag(wr[c], p.wf + rr_frag_index(crank, h, c, nt, lane));
  uint32_t phase;
  uint32_t count = pdl_count<false>(p.counter + blockIdx.x, phase);
  for (int i = tid; i < kRrRows * (kFrontSlice / kVec); i += kProjThreads) {
    int r = i / (kFrontSlice / kVec);
    int c8 = (i % (kFrontSlice / kVec)) * kVec;
    bf16_t* dst = xs + r * kFrontLdx + c8;
    if (row0 + r < M) {
      cp_async16_row(dst, p.x + int64_t(row0 + r) * kFrontK + k0 + c8);
    } else {
      stv<uint4>(dst, uint4{});
    }
  }
  cp_async_commit();
  cp_async_wait_all();
  __syncthreads();
  float acc_hi[2][4] = {}, acc_lo[2][4] = {};
  for (int c = 0; c < kRrChunks; ++c) {
    uint4 hv = wr[c % kRrRing][0];
    uint4 lv = wr[c % kRrRing][1];
    if (c + kRrRing < kRrChunks) rr_load_frag(wr[c % kRrRing], p.wf + rr_frag_index(crank, h, c + kRrRing, nt, lane));
    int k = h * (kFrontSlice / 2) + c * 32 + q * 8;
    for (int mt = 0; mt < 2; ++mt) {
      uint4 xa = ldv<uint4>(xs + (mt * 16 + g) * kFrontLdx + k);
      uint4 xb = ldv<uint4>(xs + (mt * 16 + g + 8) * kFrontLdx + k);
      mma_k32(acc_hi[mt], xa, xb, hv);
      mma_k32(acc_lo[mt], xa, xb, lv);
    }
  }
  __syncthreads();
  float* ph = part + h * kRrRows * kFrontPartLd;
  store_frags<2, kFrontPartLd>(ph, nt * 8 + 2 * q, acc_hi);
  store_frags<2, kFrontPartLd>(ph, 32 + nt * 8 + 2 * q, acc_lo);
  __syncthreads();
  cluster_wait();
  for (int e = tid; e < kRrRows * 16; e += kProjThreads) {
    int r = e / 16;
    int c4 = (e % 16) * 4;
    float4 a = ldv<float4>(part + r * kFrontPartLd + c4);
    float4 b = ldv<float4>(part + (kRrRows + r) * kFrontPartLd + c4);
    float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    st_async_v4(map_rank(recv + (crank * (kRrRows / 8) + r / 8) * 64 + c4, r % 8), v, map_rank(&kbar, r % 8));
  }
  mbar_wait_cluster(&kbar, dl);
  if (tid < (kRrRows / 8) * 32) lg[tid] = recv_sum<kRrRows / 8, 64>(recv, tid / 32, tid % 32, true);
  __syncthreads();
  if (tid < (kRrRows / 8) * 8) {
    int i = tid / 8;
    int j8 = tid % 8;
    int m = row0 + crank + 8 * i;
    if (m < M) push_logits(p, phase, m, j8, ldv<uint4>(lg + i * 32 + 4 * j8));
  }
  if (warp < kRrRows / 8) {
    int t = row0 + crank + 8 * warp;
    if (t < M) route_tokens(p, t, phase, dl, nullptr);
  }
  flip_counters(p, count);
}
inline void router_rank(TensorView x, TensorView wr, TensorView wf, TensorView bias, TensorView logits,
                        TensorView topk_weights, TensorView topk_ids, TensorView packed_topk_ids,
                        double router_output_multiplier, double route_scale, double division_eps) {
  auto M = SymbolicSize{"num_rows"};
  CudaDevice d;
  FrontParams p{};
  int num_rows = router_params(p, M, d, kRrMaxT, x, wr, bias, logits, topk_weights, topk_ids, packed_topk_ids,
                               router_output_multiplier, route_scale, division_eps);
  p.wf = dp<const uint4>(wf);
  RuntimeCheck(al16(p.x, p.wf, p.bias, p.logits), "router_rank: 16B alignment");
  int grid = 8 * ((num_rows + kRrRows - 1) / kRrRows);
  launch<router_rank_kernel, kRrSmem, 8, 8 * (kRrMaxT / kRrRows)>(grid, d.unwrap(), p);
}
constexpr int kRsChunk = kFinH / kWorld;
constexpr int kRsVecs = kRsChunk / kVec;
static_assert(int64_t(kMaxRowsG) * kRsChunk * 2 <= kSlotG, "a chunk of every row fits one R/G slot");
__global__ void __launch_bounds__(kProjThreads, 2) moe_rs_kernel(const __grid_constant__ Params p) {
  __shared__ __align__(16) bf16_t row[kFinH];
  __shared__ float red[64];
  int tid = threadIdx.x;
  int M = p.num_rows;
  int gtid = blockIdx.x * kProjThreads + tid;
  int gthreads = gridDim.x * kProjThreads;
  Deadline dl;
  uint32_t phase;
  uint32_t count = pdl_count<true>(p.counter + blockIdx.x, phase);
  for (int t = blockIdx.x; t < M; t += gridDim.x) {
    fin_row_compute(p, t, row, red);
    for (int v = tid; v < kFinH / kVec; v += kProjThreads) push_r<kRsVecs>(p, phase, t, v, ldv<uint4>(row + v * kVec));
    __syncthreads();
  }
  reduce_scatter_chunk<kRsVecs>(p, phase, gtid, gthreads, dl);
  gather_copy<kRsVecs>(p.local, phase, p.output, M, gtid, gthreads, dl);
  flip_counters(p, count);
}
inline void moe_rs_run(TensorView x, TensorView s, TensorView ids, TensorView w, double eps, int64_t rnd,
                       TensorView out) {
  auto M = SymbolicSize{"num_rows"};
  CudaDevice d;
  Params params{};
  set_fin(params, M, d, x, s, ids, w, eps, rnd);
  params.output = chk<bf16_t>(out, {M, kFinH}, d);
  RuntimeCheck(al16(params.fin_x, params.fin_w, params.output), "moe_rs: 16-byte aligned x, w and out");
  set_transport(params, M, kFinDirectRows + 1, kMaxRowsG);
  launch<moe_rs_kernel, 0, 1>(kProjGrid, d.unwrap(), params);
}
inline int64_t buf_bytes() { return kBufBytes; }
// DFlash draft boundary: all-reduce of partial [M, 8192], finish conv (own groups), then residual add + RMSNorm
// as flashinfer's fused_add_rmsnorm (h = x + r in fp32, r = bf16(h), y = h * rstd * w). Partials summed in rank
// order; conv's previous-row tap stays within kConvBlock rows (stock: position = row & 7).
constexpr int kConvBlock = 8;
constexpr int kChunkVecs = kChunk / kVec;
SGL_DEVICE uint32_t pos_zero2(uint32_t u) {  // bf16 -0.0 -> +0.0 in both halves
  return ((u & 0x7fffu) ? u & 0xffffu : 0u) | ((u & 0x7fff0000u) ? u & 0xffff0000u : 0u);
}
// Residual added first when kResid; fp32 RMSNorm: y = x * rstd * (w + 0), in stock's (flashinfer's CuTe) order at
// d = 8192: thread t of 128 sums h[1024 j + 8 t + v]^2 (j-major, v-minor) in one fma chain from 0, then butterflies of
// ascending offset over each warp and over the 4 warp sums. hs: the row's fp32 h (8192 floats).
SGL_DEVICE float warp_sum_up(float v) {
  for (int off = 1; off < 32; off <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
template <bool kResid>
SGL_DEVICE void gather_norm_rows(const Params& p, uint32_t phase, Deadline& dl, float* red, float* hs) {
  constexpr int kP = kChunkVecs * kWorld / kProjThreads;
  static_assert(kP * kProjThreads * kVec == 8192 && kProjThreads >= 128, "d = 8192");
  const int tid = threadIdx.x;
  for (int m = gridDim.x - 1 - blockIdx.x; m < p.num_rows; m += gridDim.x) {
    const int64_t row = int64_t(m) * kHidden;
    uint8_t* slot[kP];
    uint4 fv[kP];
    for (int q = 0; q < kP; ++q) {
      slot[q] = p.local + g_vec<kChunkVecs>(phase, m, tid + kProjThreads * q);
      fv[q] = ld_relaxed(slot[q]);
    }
    poll_all<kP>(fv, [&](int q) { return slot[q]; }, dl);
    float h[kP][kVec];
    for (int q = 0; q < kP; ++q) {
      const int c = kVec * (tid + kProjThreads * q);
      float r[kVec];
      st_zero(slot[q]);
      unpack8(fv[q], h[q]);
      if constexpr (kResid) {
        unpack8(ldv<uint4>(p.resid + row + c), r);
        for (int k = 0; k < kVec; ++k) h[q][k] = __fadd_rn(h[q][k], r[k]);
        stv<uint4>(p.aux + row + c, pack8(h[q]));
      }
      for (int k = 0; k < kVec; k += 4) stv<float4>(hs + c + k, float4{h[q][k], h[q][k + 1], h[q][k + 2], h[q][k + 3]});
    }
    __syncthreads();
    if (tid < 128) {
      float s = 0.0f;
      for (int j = 0; j < 8; ++j)
        for (int v = 0; v < kVec; ++v) s = __fmaf_rn(hs[1024 * j + 8 * tid + v], hs[1024 * j + 8 * tid + v], s);
      s = warp_sum_up(s);
      if (tid % 32 == 0) red[tid / 32] = s;
    }
    __syncthreads();
    const float rstd = norm_rstd(warp_sum_up(tid % 32 < 4 ? red[tid % 32] : 0.0f), p.pre_eps);
    __syncthreads();
    for (int q = 0; q < kP; ++q) {
      float w[kVec];
      unpack8(ldv<uint4>(p.pre_weight + kVec * (tid + kProjThreads * q)), w);
      for (int k = 0; k < kVec; ++k) h[q][k] = __fmul_rn(__fmul_rn(h[q][k], rstd), __fadd_rn(w[k], 0.0f));
      stv<uint4>(p.output + row + kVec * (tid + kProjThreads * q), pack8(h[q]));
    }
  }
}
__global__ void __launch_bounds__(kProjThreads) draft_boundary_kernel(const __grid_constant__ Params p) {
  constexpr int kJ = kProjThreads / kConvBlock;
  __shared__ float prev_s[kConvBlock][kJ][kVec + 1];
  __shared__ float red[4], hs[8192];  // gather_norm_rows
  const int M = p.num_rows, bid = blockIdx.x, tid = threadIdx.x, i = tid / kJ, j = tid % kJ;
  Deadline dl;
  uint32_t phase;
  uint32_t count = pdl_count<true>(p.counter + bid, phase);
  push_input<kReduce2>(p, phase, bid * kProjThreads + tid, gridDim.x * kProjThreads);
  for (int u = bid; u < M / kConvBlock * (kChunkVecs / kJ); u += gridDim.x) {
    const int m = u / (kChunkVecs / kJ) * kConvBlock + i, v = u % (kChunkVecs / kJ) * kJ + j;
    const int c = p.rank * kChunk + v * kVec;
    const int64_t e = int64_t(m) * kChunkVecs + v;
    float o[kVec], a[kVec], b[kVec], f[kVec];
    unpack8(poll_reduce(p.local + r_slot(phase, 0) + e * 16, kSlotG, dl), o);
    for (int k = 0; k < kVec; ++k) prev_s[i][j][k] = o[k];
    unpack8(ldv<uint4>(p.cbase + c), a);
    unpack8(ldv<uint4>(p.cbase + kHidden + c), b);
    const bf16_t* d = p.coef + int64_t(m) * p.coef_ld + v / 2;  // 16 channels per group
    const float d0 = __bfloat162float(d[0]), d1 = __bfloat162float(d[kChunk / 16]);
    __syncthreads();
    for (int k = 0; k < kVec; ++k)
      f[k] = __fmaf_rn(__fadd_rn(a[k], d0), o[k], __fmul_rn(__fadd_rn(b[k], d1), i ? prev_s[i - 1][j][k] : 0.0f));
    mc_store_16B(p.mc + g_slot(phase, p.rank) + e * 16, lamport_mark(pack8(f)));
    __syncthreads();
  }
  gather_norm_rows<true>(p, phase, dl, red, hs);
  flip_counters(p, count);
}
// part [M, 8192]; coef [M, 1152]: prepare's 1024 columns, then own 64 finish groups of tap 0 and of tap 1;
// cbase: base_kernel[1] [2, 8192].
inline void draft_boundary(TensorView part, TensorView coef, TensorView cbase, TensorView resid,
                           TensorView resid_out, TensorView w, TensorView out, double eps) {
  auto M = SymbolicSize{"num_rows"};
  CudaDevice d;
  Params p{};
  p.x = chk<bf16_t>(part, {M, kHidden}, d);
  p.coef = chk<bf16_t>(coef, {M, kChunk + kChunk / 8}, d) + kChunk;
  p.coef_ld = kChunk + kChunk / 8;
  p.cbase = chk<bf16_t>(cbase, {2, kHidden}, d);
  p.resid = chk<bf16_t>(resid, {M, kHidden}, d);
  p.aux = chk<bf16_t>(resid_out, {M, kHidden}, d);
  p.pre_weight = chk<bf16_t>(w, {kHidden}, d);
  p.output = chk<bf16_t>(out, {M, kHidden}, d);
  p.pre_eps = float(eps);
  const int num_rows = set_transport(p, M, kConvBlock, kMaxRowsG);
  RuntimeCheck(num_rows % kConvBlock == 0, "draft rows come in blocks of 8");
  launch<draft_boundary_kernel, 0, 1, kMaxBlocks>(kMaxBlocks, d.unwrap(), p);
}
// DFlash draft context: all-gather of fc output + hidden_norm.
__global__ void __launch_bounds__(kProjThreads) draft_gather_kernel(const __grid_constant__ Params p) {
  __shared__ float red[4], hs[8192];  // gather_norm_rows
  Deadline dl;
  uint32_t phase;
  uint32_t count = pdl_count<true>(p.counter + blockIdx.x, phase);
  push_input<kGather>(p, phase, blockIdx.x * kProjThreads + threadIdx.x, gridDim.x * kProjThreads);
  gather_norm_rows<false>(p, phase, dl, red, hs);
  flip_counters(p, count);
}
inline void draft_gather(TensorView part, TensorView w, TensorView out, double eps) {
  auto M = SymbolicSize{"num_rows"};
  CudaDevice d;
  Params p{};
  p.x = chk<bf16_t>(part, {M, kChunk}, d);
  p.pre_weight = chk<bf16_t>(w, {kHidden}, d);
  p.output = chk<bf16_t>(out, {M, kHidden}, d);
  p.pre_eps = float(eps);
  set_transport(p, M, 1, kMaxRowsG);
  launch<draft_gather_kernel, 0, 1, kMaxBlocks>(kMaxBlocks, d.unwrap(), p);
}
// Vocab-parallel embedding read from the owner rank; -0.0 -> +0.0 and OOV -> zero rows, as stock.
struct EmbedBases {
  const uint4* p[kWorld];
};
__global__ void __launch_bounds__(256) embed_rows_kernel(const int64_t* ids, const __grid_constant__ EmbedBases w,
                                                         int64_t rows, uint4* out) {
  const int64_t id = ids[blockIdx.x];
  const bool ok = id >= 0 && id < rows * kWorld;
  const uint4* src = w.p[ok ? id / rows : 0] + (ok ? id % rows : 0) * (kHidden / kVec);
  uint4* dst = out + int64_t(blockIdx.x) * (kHidden / kVec);
  copy16(src, kHidden / kVec, int(threadIdx.x), int(blockDim.x), [&](int i, uint4 v) {
    dst[i] = ok ? uint4{pos_zero2(v.x), pos_zero2(v.y), pos_zero2(v.z), pos_zero2(v.w)} : uint4{};
  });
}
inline void embed_rows(TensorView ids, TensorView bases, int64_t rows, TensorView out) {
  RuntimeCheck(ids.dim() == 1 && ids.is_contiguous() && out.is_contiguous() && out.size(0) == ids.size(0) &&
                   out.size(1) == kHidden && bases.numel() == kWorld, "embed_rows: ids [N], out [N, 8192], 8 bases");
  if (ids.size(0) == 0) return;
  LaunchKernel(int(ids.size(0)), 256, out.device())(embed_rows_kernel, dp<const int64_t>(ids),
                                                    *dp<const EmbedBases>(bases), rows, dp<uint4>(out));
}
constexpr int kGpThreads = 512;
constexpr int kGpGroup = 256;
constexpr int kGpRowsPerUnit = 64;
constexpr int kGpMaxSlots = kMaxRowsG * 8;
constexpr int kGpMinRows = 33;
__global__ void __launch_bounds__(kGpThreads)
    gather_prep_kernel(const __grid_constant__ FrontParams p) {
  constexpr int kSliceVecs = kFrontCols / kVec;
  __shared__ int sh_lid[kGpMaxSlots];
  __shared__ int sh_cnt[kPrepE];
  __shared__ int sh_off[kPrepE];
  __shared__ int sh_pos[2][8];
  __shared__ float sh_part[2][32];
  __shared__ uint4 sh_row[2][512];
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid % 32;
  int M = p.num_rows;
  int ns = M * 8;
  Deadline dl;
  if (tid < kPrepE) sh_cnt[tid] = 0;
  uint32_t phase;
  uint32_t count = pdl_count<false>(p.counter + bid, phase);
  push_input<kGather, kSliceVecs>(p, phase, bid * kGpThreads + tid, gridDim.x * kGpThreads);
  __syncthreads();
  for (int i = tid; i < ns; i += kGpThreads) {
    int id = p.topk_ids[i] - p.local_start;
    int lid = (id >= 0 && id < kPrepE) ? id : -1;
    sh_lid[i] = lid;
    if (lid >= 0) atomicAdd(&sh_cnt[lid], 1);
  }
  __syncthreads();
  if (warp == 0) sh_off[lane] = expert_units<kGpRowsPerUnit, true>(p, sh_cnt[lane], bid == 0);
  __syncthreads();
  int grp = tid / kGpGroup;
  int gt = tid % kGpGroup;
  int gwarp = gt / 32;
  for (int m = bid + gridDim.x * grp; m < M; m += 2 * gridDim.x) {
    if (gwarp < 8) {
      int s = m * 8 + gwarp;
      int lid = sh_lid[s];
      int c = 0;
      if (lid >= 0)
        for (int i = lane; i < s; i += 32) c += sh_lid[i] == lid;
      for (int d = 16; d > 0; d >>= 1) c += __shfl_xor_sync(0xffffffffu, c, d);
      int pos = lid >= 0 ? sh_off[lid] + c : -1;
      if (lane == 0) {
        sh_pos[grp][gwarp] = pos;
        p.local_ids[s] = lid;
        if (pos >= 0) p.slots[pos] = s;
      }
    }
    uint8_t* slot[2];
    uint4 val[2];
    for (int h = 0; h < 2; ++h) {
      int v = gt + h * kGpGroup;
      slot[h] = p.local + g_vec<kSliceVecs>(phase, m, v);
    }
    poll2_warp(slot, val, dl);
    float x[2][kVec];
    unpack8(val[0], x[0]);
    unpack8(val[1], x[1]);
    sh_row[grp][gt] = val[0];
    sh_row[grp][gt + kGpGroup] = val[1];
    bar_sync(1 + grp, kGpGroup);
    if (gt < 128) {
      float s = fold_sumsq(sh_row[grp], gt);
      if (lane == 0) sh_part[grp][gwarp] = s;
    }
    bar_sync(1 + grp, kGpGroup);
    float rstd = fold_rstd(sh_part[grp], p.neps);
    uint4 o[2];
    for (int h = 0; h < 2; ++h) {
      int e0 = (gt + h * kGpGroup) * kVec;
      o[h] = fold_norm8(x[h], rstd, p.nw + e0);
      stv<uint4>(p.y + int64_t(m) * 4096 + e0, o[h]);
    }
    if (p.xg != nullptr) {
      for (int k = 0; k < 8; ++k) {
        int pos = sh_pos[grp][k];
        if (pos >= 0) {
          for (int h = 0; h < 2; ++h) stv<uint4>(p.xg + int64_t(pos) * 4096 + (gt + h * kGpGroup) * kVec, o[h]);
        }
      }
    }
    bar_sync(1 + grp, kGpGroup);
  }
  flip_counters(p, count);
}
inline void gather_prep(TensorView local, TensorView topk_ids, int64_t local_start, TensorView nw, double eps,
                        TensorView y, OptTensor xg, TensorView local_ids, TensorView offsets, TensorView slots,
                        TensorView unit_info, TensorView num_units) {
  auto M = SymbolicSize{"num_rows"};
  auto S = SymbolicSize{"num_slots"};
  CudaDevice d;
  FrontParams q{};
  q.x = chk<bf16_t>(local, {M, kFrontCols}, d);
  q.topk_ids = chk<int32_t>(topk_ids, {S}, d);
  q.nw = dp<bf16_t>(nw);
  q.y = chk<bf16_t>(y, {M, kWorld * kFrontCols}, d);
  q.xg = chk<bf16_t>(xg, {S, kWorld * kFrontCols}, d);
  q.local_ids = chk<int32_t>(local_ids, {S}, d);
  q.offsets = chk<int32_t>(offsets, {kPrepE + 1}, d);
  q.slots = chk<int32_t>(slots, {S}, d);
  q.num_units = chk<int32_t>(num_units, {1}, d);
  int num_rows = set_transport(q, M, kGpMinRows, kMaxRowsG);
  RuntimeCheck(int(S.unwrap()) == num_rows * 8, "8 slots per row");
  RuntimeCheck(unit_info.numel() >= kPrepE + num_rows * 8 / kGpRowsPerUnit && unit_info.is_contiguous(), "unit_info");
  q.local_start = int(local_start);
  q.neps = float(eps);
  q.unit_info = dp<int32_t>(unit_info);
  RuntimeCheck(al16(q.x, q.nw, q.y, q.xg), "16B alignment");
  launch<gather_prep_kernel, 0, 1, kMaxBlocks, kGpThreads>(kMaxBlocks, d.unwrap(), q);
}
inline void sp_route(TensorView hi, TensorView lo, TensorView bias, double mult, double scale, double eps,
                     int64_t row0, int64_t n_real, TensorView weights, TensorView ids, int64_t mc) {
  auto M = SymbolicSize{"num_rows"};
  CudaDevice d;
  const float* h = chk<float>(hi, {M, kFrontExperts}, d);
  const float* l = chk<float>(lo, {M, kFrontExperts}, d);
  const float* b = chk<float>(bias, {kFrontExperts}, d);
  float* w = chk<float>(weights, {M, kFrontTopK}, d);
  int32_t* o = chk<int32_t>(ids, {M, kFrontTopK}, d);
  int rows = int(M.unwrap());
  RuntimeCheck(al16(h, l, b) && mc % 16 == 0 && row0 >= 0, "sp_route: alignment");
  if (rows > 0)  // no spin: plain launch, no residency check
    LaunchKernel((rows + 7) / 8, 256, d.unwrap())(sp_route_kernel, h, l, b, float(mult), float(scale), float(eps), rows,
                                                  int(row0), reinterpret_cast<const int32_t*>(n_real), w, o,
                                                  reinterpret_cast<uint8_t*>(mc));
}
// Speculative-step exchanges: each rank multicasts Lamport-marked 16-byte vectors (word 0x80000000 arrives as 0).
// Every rank waits for every rank: no slot reuse before peers have read it.
__global__ void __launch_bounds__(kProjThreads) xchg_kernel(const __grid_constant__ Params p, const uint4* src, uint4* dst,
                                                           int nvec) {
  Deadline dl;
  uint32_t phase;
  const uint32_t count = pdl_count<false>(p.counter, phase);
  for (int i = threadIdx.x; i < nvec; i += kProjThreads)
    mc_store_16B(p.mc + g_slot(phase, p.rank) + int64_t(i) * 16, lamport_mark(src[i]));
  for (int i = threadIdx.x; i < kWorld * nvec; i += kProjThreads) {
    dst[i] = poll(p.local + g_slot(phase, i / nvec) + int64_t(i % nvec) * 16, dl);
  }
  flip_counters(p, count);
}
// dst [8, bytes(src)] in rank order.
inline void xchg(TensorView src, TensorView dst) {
  Params p{};
  p.local = g_tr.local;
  p.mc = g_tr.mc;
  p.counter = g_tr.counter;
  p.rank = g_tr.rank;
  const int64_t bytes = src.numel() * (src.dtype().bits / 8);
  RuntimeCheck(src.is_contiguous() && dst.is_contiguous() && bytes % 16 == 0 && bytes <= kSlotG &&
                   al16(src.data_ptr(), dst.data_ptr()) && dst.numel() * (dst.dtype().bits / 8) == kWorld * bytes,
               "xchg: 16-byte aligned payload, dst = 8 payloads");
  launch<xchg_kernel, 0, 1, 1>(1, src.device(), p, dp<const uint4>(src), dp<uint4>(dst), int(bytes / 16));
}
// Draft grouped conv, prepare side, as stock's compiled op: y[t][c] = bf16(fma(a, h[t][c], b * h[t-1][c])), a =
// base[0][c] + d[t][0], b = base[1][c] + d[t][1], d[t][i] = coef[t][i * tap + c / 16]; h[-1] = 0 at t % 8 == 0.
__global__ void conv_kernel(const __nv_bfloat16* h, const __nv_bfloat16* coef, const __nv_bfloat16* base,
                            __nv_bfloat16* y, int m, int k, int ld, int tap) {
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();  // dependents wait for this grid's completion
  const int e = blockIdx.x * blockDim.x + threadIdx.x, t = e / (k / 8), c = e % (k / 8) * 8;
  if (t >= m) return;
  const __nv_bfloat16* d = coef + int64_t(t) * ld + c / 16;
  const float d0 = __bfloat162float(d[0]), d1 = __bfloat162float(d[tap]);
  __nv_bfloat16 hv[8], pv[8] = {}, av[8], bv[8], out[8];
  stv<uint4>(hv, ldv<uint4>(h + int64_t(t) * k + c));
  if (t % 8) stv<uint4>(pv, ldv<uint4>(h + int64_t(t - 1) * k + c));
  stv<uint4>(av, ldv<uint4>(base + c));
  stv<uint4>(bv, ldv<uint4>(base + k + c));
  for (int i = 0; i < 8; ++i)
    out[i] = __float2bfloat16_rn(__fmaf_rn(__fadd_rn(__bfloat162float(av[i]), d0), __bfloat162float(hv[i]),
                                           __fmul_rn(__fadd_rn(__bfloat162float(bv[i]), d1), __bfloat162float(pv[i]))));
  stv<uint4>(y + int64_t(t) * k + c, ldv<uint4>(out));
}
inline void dconv(TensorView h, TensorView coef, TensorView base, TensorView y) {
  SymbolicSize M{"m"}, K{"k"}, L{"ld"};
  SymbolicDevice dev;
  const auto* hp = chk<const __nv_bfloat16>(h, {M, K}, dev);
  const auto* cp = chk<const __nv_bfloat16>(coef, {M, L}, dev);
  const auto* bp = chk<const __nv_bfloat16>(base, {2, K}, dev);
  auto* yp = chk<__nv_bfloat16>(y, {M, K}, dev);
  const int m = int(M.unwrap()), k = int(K.unwrap()), ld = int(L.unwrap());
  RuntimeCheck(k % 16 == 0 && ld >= 2 * (k / 16), "dconv shapes");
  LaunchKernel((m * (k / 8) + 255) / 256, 256, dev.unwrap()).enable_pdl(true)(conv_kernel, hp, cp, bp, yp, m, k, ld,
                                                                               k / 16);
}
}
