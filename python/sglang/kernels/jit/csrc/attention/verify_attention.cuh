// Single-launch decode / verify attention over a paged FP8 KV cache (SM90), sliding-window and full layers. Token t
// of request b sits at pos = cache_seqlens[b] - q_len + t and sees keys [pos - window, pos]. A CTA runs pieces (key
// ranges of one request and KV head) through three warpgroups (FP8 QK and PV wgmma), each fed by a producer warp (TMA,
// V transpose). Windowed: a cluster of S CTAs per (request, KV head) merges its pieces over DSMEM. Full: stream-K over
// workers of Hk CTAs; the last arrival of each merge group (then of the groups) merges the workspace records. No CTA
// waits for another outside its cluster.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sglang {

namespace verify_attn {

inline constexpr int kHeadDim = 64;
inline constexpr int kGqa = 8;         ///< q heads per KV head
inline constexpr int kRows = 64;       ///< 8 query tokens x 8 GQA heads
inline constexpr int kBlockN = 64;     ///< keys per block
inline constexpr int kWarpGroups = 3;  ///< consumer warpgroups per CTA, and a producer warp each
inline constexpr int kThreads = 160 * kWarpGroups;
inline constexpr int kStages = 4;    ///< K/V ring depth per warpgroup (a power of two)
inline constexpr int kAhead = 2;     ///< TMA blocks in flight per warpgroup
inline constexpr int kStage = 8192;  ///< K [64][64 B] | V8 [64][64 B], 64B swizzle
inline constexpr int kV16 = 8192;    ///< two per warpgroup: its V^T ring (4 KB per stage)
inline constexpr int kRec = 72;      ///< floats per row of a warpgroup partial: O[64], m, l, pad (bank-safe)
inline constexpr int kRecBytes = kRows * kRec * 4;
inline constexpr int kRec16 = 144;  ///< bytes per row record: O / l f16 [64], m, l f32
inline constexpr int kRec16Bytes = kRows * kRec16;
inline constexpr int kRec16Tx = 136;   ///< bytes pushed per row record
inline constexpr int kMaxSplits = 16;  ///< largest (non-portable) cluster on SM90
inline constexpr int kMaxBatch = 256;  ///< full: requests per launch (prefix sums in shared memory)
inline constexpr int kMinBlocks = 4;   ///< full: fewest blocks per worker before the grid shrinks
inline constexpr int kPieceCost = 12;  ///< full: virtual blocks per request start (Q load, fill, combine, merge)
inline constexpr int kPartialBytes = kRows * kHeadDim * 4;  ///< FP32 O / l of one piece or merge group
/// Records per merge round trip: O staged in the K/V rings and V16 (contiguous), (m, l) loaded into registers.
inline constexpr int kStageRecords = kWarpGroups * (kStages * kStage + 2 * kV16) / kPartialBytes;
static_assert(kStageRecords >= 4, "merge staging");
/// full: pieces per first-level merge group (one round trip). 9: up to 81 pieces per segment (a whole H100 grid
/// at one request) merge in two levels of one round trip each.
inline constexpr int kGroup = kStageRecords;
static_assert((kWarpGroups - 1) * kRecBytes + kRec16Bytes <= kWarpGroups * 2 * kV16, "records alias V16");
static_assert(kStages * 4096 <= 2 * kV16, "V^T ring");
static_assert(kAhead >= 1 && kAhead < kStages, "a refilled stage must already be consumed");
/// Q | rings | V16 (records after the loop) | e4m3 ones | prefix sums, flag | mbarriers | windowed: received records.
inline constexpr int kOffRing = 4096;
inline constexpr int kOffV16 = kOffRing + kWarpGroups * kStages * kStage;
inline constexpr int kOffOnes = kOffV16 + kWarpGroups * 2 * kV16;
inline constexpr int kOffInts = kOffOnes + 1024;
inline constexpr int kOffMbar = kOffInts + 4 * (3 * kMaxBatch + 8);
inline constexpr int kOffRecv = (kOffMbar + 8 * (3 * kWarpGroups * kStages + 2) + 15) & ~15;
constexpr int smem_bytes(bool window) {
  return 1024 + kOffRecv + (window ? 2 * kRec16Bytes : 0);
}

/// \brief Kernel arguments; strides are in elements (bytes for the FP8 tensors).
struct Params {
  const uint8_t* q;
  uint8_t* k;  ///< slot-major K: slot * k_stride_slot + head * k_stride_head
  uint8_t* v;
  const int32_t* page_table;
  const int32_t* cache_seqlens;
  const int32_t* cu_seqlens_q;
  bf16_t* out;
  int64_t q_stride_tok, q_stride_head;
  int64_t k_stride_slot, k_stride_head, v_stride_slot, v_stride_head;
  int64_t pt_stride;
  int64_t o_stride_tok, o_stride_head;
  float scale_log2;  ///< softmax_scale * log2(e)
  int32_t window;    ///< left window (full: 2^30)
  int32_t batch, kv_heads;
  int32_t ctr_stride;  ///< full: counters per segment (one per merge group, then the segment's)
  uint8_t* ws_o;       ///< full: [slots][64][64] FP32, slot = head * (batch + workers) + request + worker
  float2* ws_ml;       ///< full: [slots][64] (m * scale * log2(e), l)
  int32_t* counters;   ///< full: [segments][ctr_stride] arrival counters, zero between launches
  const int64_t* pos;  ///< fused (q: bf16 qkv): positions, rope [*][64] cos | sin or null
  const float* rope;
  float eps;
  int32_t fuse;  ///< 1 | 2: BLOCK_M 8 sums | 4: 8-lane output sums
};

// Raw PTX on purpose: FP8 wgmma, TMA, st.async and cluster barriers have no sgl_kernel abstraction.

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
SGL_DEVICE void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
SGL_DEVICE float exp2f_approx(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
SGL_DEVICE uint32_t cluster_map(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
SGL_DEVICE void st_async(uint32_t dst, uint4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(dst),
               "r"(v.x),
               "r"(v.y),
               "r"(v.z),
               "r"(v.w),
               "r"(bar)
               : "memory");
}
SGL_DEVICE void bar_sync_all() {
  asm volatile("bar.sync 0;\n" ::: "memory");
}
SGL_DEVICE void mbar_init(uint32_t addr, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(count) : "memory");
}
SGL_DEVICE void mbar_wait(uint32_t addr, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" ::"r"(
          addr),
      "r"(parity)
      : "memory");
}
/// Whether the phase of this parity has completed (non-blocking, acquire): tested early, its latency hides.
SGL_DEVICE bool mbar_test(uint32_t addr, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok)
               : "r"(addr), "r"(parity)
               : "memory");
  return ok != 0;
}
SGL_DEVICE void mbar_arrive(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(addr) : "memory");
}
SGL_DEVICE void mbar_expect_tx(uint32_t addr, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(addr), "r"(bytes) : "memory");
}
/// TMA tile load of one KV head of 64 cache slots (64 B x 64 rows) completing on `bar`.
SGL_DEVICE void tma_load_kv(uint32_t dst, const CUtensorMap* map, int head, int slot, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n" ::
          "r"(dst),
      "l"(map),
      "r"(0),
      "r"(head),
      "r"(slot),
      "r"(bar)
      : "memory");
}
/// Bulk copy of `bytes` (a multiple of 16) from global to shared memory, completing on `bar`.
SGL_DEVICE void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
// wgmma shared-memory matrix descriptor (swizzle: 1 = 128B, 2 = 64B).
SGL_DEVICE uint64_t make_desc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t swizzle) {
  return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (static_cast<uint64_t>((lbo >> 4) & 0x3FFF) << 16) |
         (static_cast<uint64_t>((sbo >> 4) & 0x3FFF) << 32) | (static_cast<uint64_t>(swizzle) << 62);
}
SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wgmma_wait0() {
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}
template <int N>
SGL_DEVICE void reg_fence(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++)
    asm volatile("" : "+f"(r[i])::"memory");
}

#define VERIFY_D32(d)                                                                                         \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),  \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define VERIFY_REGS32                                                                                           \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28," \
  "%29,%30,%31}"

// S[64 x 64] (+)= Q[64 x 32 e4m3] * K[64 keys x 32 e4m3]^T, both K-major (64B swizzle) in shared memory.
SGL_DEVICE void wgmma_qk(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " VERIFY_REGS32 ", %32, %33, p, 1, 1;\n}\n"
      : VERIFY_D32(d)
      : "l"(da), "l"(db), "r"(scale_d));
}
// O[64 x 64] += P[64 x 32 e4m3, registers] * V^T[64 dims x 32 key slots e4m3]^T (K-major, 64B swizzle).
SGL_DEVICE void wgmma_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " VERIFY_REGS32
               ", {%32,%33,%34,%35}, %36, 1, 1, 1;\n}\n"
               : VERIFY_D32(d)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// L[64 x 8] += P[64 x 32 e4m3, registers] * ones[32 x 8]: every column of L is the row sum of P.
SGL_DEVICE void wgmma_rowsum(float (&d)[4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// Four floats -> e4m3 (RN, satfinite as FA3's conversion), a in the low byte.
SGL_DEVICE uint32_t e4m3x4(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\ncvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\n"
      "mov.b32 %0, {l, h};\n}\n"
      : "=r"(r)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
SGL_DEVICE void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
// stmatrix of r[0 / 2] (keys k, k + 1 of dims d, d + 1) and r[1 / 3] (keys k + 8, k + 9) as [d][k, k + 1, k + 8, k + 9]
SGL_DEVICE void stsm_x4(uint32_t addr, const uint32_t (&r)[4]) {
  const uint32_t a = __byte_perm(r[0], r[1], 0x6420), b = __byte_perm(r[0], r[1], 0x7531);
  const uint32_t c = __byte_perm(r[2], r[3], 0x6420), d = __byte_perm(r[2], r[3], 0x7531);
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d)
      : "memory");
}

#undef VERIFY_D32
#undef VERIFY_REGS32

/// grid: windowed (S, Hk, B) in clusters of S; full (P), workers of Hk CTAs.
template <int64_t kPageSize, bool kUsePDL, bool kWindow>
__global__ void __launch_bounds__(kThreads, 1) verify_attention_kernel(
    const __grid_constant__ Params p,
    const __grid_constant__ CUtensorMap k_map,
    const __grid_constant__ CUtensorMap v_map) {
  // K/V load as 64-key TMA blocks, each inside one page.
  static_assert(kPageSize % kBlockN == 0 && kPageSize > 0 && kPageSize <= 4096, "unsupported page size");
  constexpr int R = kStages, NW = kWarpGroups, NT = kThreads, kPage = static_cast<int>(kPageSize);
  extern __shared__ uint8_t smem_raw[];
  // 1024-byte aligned base; offsetting the __shared__ array keeps every access in the shared state space.
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  uint8_t* q_smem = smem;                          // [64][64 B], 64B swizzle
  uint8_t* ring = smem + kOffRing;                 // [NW][R][kStage]
  uint8_t* v16 = smem + kOffV16;                   // [NW][2][kV16]
  float* rec_out = reinterpret_cast<float*>(v16);  // [NW - 1][64][kRec] after the loop
  uint8_t* rec16 = v16 + (NW - 1) * kRecBytes;     // [64][kRec16] after the loop
  uint8_t* ones = smem + kOffOnes;                 // e4m3 1.0: B of the row-sum wgmma
  // full: request lengths [kMaxBatch], block prefix and cu_seqlens_q [kMaxBatch + 1], last-arrival flag
  int32_t* req_len = reinterpret_cast<int32_t*>(smem + kOffInts);
  int32_t* req_pre = req_len + kMaxBatch;
  int32_t* cuq = req_pre + kMaxBatch + 1;
  int32_t* flag = cuq + kMaxBatch + 1;
  uint8_t* recv = smem + kOffRecv;                       // windowed: [S][rows per CTA][kRec16]
  const uint32_t mbar_base = smem_u32(smem + kOffMbar);  // [3][NW][kStages] (my_mbar), merge, records
  const uint32_t merge_bar = mbar_base + 24 * NW * kStages, recv_bar = merge_bar + 8;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  // wg broadcast from lane 0: warp-uniform to the compiler, so the per-warpgroup ring / mbarrier / descriptor math
  // can run in uniform registers.
  const int wg = __shfl_sync(0xffffffffu, warp >> 2, 0), wq = warp & 3, tw = tid & 127;
  // Warps 4 NW + w (wg == NW) feed warpgroup w (TMA, V transpose); wgc: the warpgroup a warp works for.
  const bool prod = wg == NW;
  const int wgc = __shfl_sync(0xffffffffu, prod ? wq : wg, 0);
  const int B = p.batch, HK = p.kv_heads;
  // windowed: cluster rank and the rows this CTA merges
  const int S = static_cast<int>(gridDim.x), rank = blockIdx.x;
  const int rbeg = rank * kRows / S, rcnt = (rank + 1) * kRows / S - rbeg, rpmax = (kRows + S - 1) / S;

  // windowed: this CTA's request, loaded before the barrier below
  const int req_n = kWindow ? p.cache_seqlens[blockIdx.z] : 0, req_qs = kWindow ? p.cu_seqlens_q[blockIdx.z] : 0;
  const int req_qe = kWindow ? p.cu_seqlens_q[blockIdx.z + 1] : 0;
  if (tid < 256) reinterpret_cast<uint32_t*>(ones)[tid] = 0x38383838u;
  if (tid == 0) {
    for (int i = 0; i < 3 * NW * kStages + 2; i++)
      mbar_init(mbar_base + 8 * i, i / (NW * kStages) == 2 ? 4 : 1);
    if (kWindow) mbar_expect_tx(recv_bar, rcnt * S * kRec16Tx);  // row records from all S CTAs (st.async)
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  int kvh = blockIdx.y, W = 1, worker = 0, b0 = 0, b1 = 1;
  int64_t T = 1;
  if constexpr (kWindow) {
    // Announce this CTA (and its mbarrier) to the cluster; the matching wait precedes the first push.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  } else if (warp == 0) {  // block prefix over requests: ceil(n / 64) + kPieceCost each (per KV head)
    int carry = 0;
    for (int base = 0; base < B; base += 32) {
      const int b = base + lane;
      const int n = b < B ? p.cache_seqlens[b] : 0;
      const int blocks = n > 0 ? (n + kBlockN - 1) / kBlockN + kPieceCost : 0;
      int incl = blocks;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off) incl += y;
      }
      if (b < B) {
        req_len[b] = n;
        req_pre[b] = carry + incl - blocks;
      }
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) req_pre[B] = carry;
  } else if (warp == 1) {
    for (int b = lane; b <= B; b += 32)
      cuq[b] = p.cu_seqlens_q[b];
  }
  __syncthreads();
  device::PDLTriggerSecondary<kUsePDL>();  // early: dependents take the SMs we free and wait for us
  if constexpr (!kWindow) {
    T = req_pre[B];
    // Workers of HK consecutive CTAs (one per head) take equal ranges of at least kMinBlocks request blocks.
    W = static_cast<int>(min(static_cast<int64_t>(S / HK), max(T / kMinBlocks, min(T, int64_t{1}))));
    worker = rank / HK, kvh = rank % HK;
    b0 = worker < W ? static_cast<int>(static_cast<int64_t>(worker) * T / W) : 0;
    b1 = worker < W ? static_cast<int>(static_cast<int64_t>(worker + 1) * T / W) : 0;
    // Requests without keys (CUDA-graph padding) get zero output rows; nobody else covers them.
    for (int b = rank; b < B; b += S) {
      if (req_len[b] > 0) continue;
      const int qs = cuq[b], ql = cuq[b + 1] - qs;
      for (int idx = tid; idx < ql * HK * kGqa * (kHeadDim / 8); idx += NT) {
        const int ch = idx % (kHeadDim / 8), head = (idx / (kHeadDim / 8)) % (HK * kGqa);
        const int tok = idx / ((kHeadDim / 8) * HK * kGqa);
        const int64_t off = static_cast<int64_t>(qs + tok) * p.o_stride_tok + head * p.o_stride_head + ch * 8;
        *reinterpret_cast<uint4*>(p.out + off) = make_uint4(0, 0, 0, 0);
      }
    }
  }
  // Worker whose range holds request block x: the largest i with floor(i * T / W) <= x.
  auto owner = [&](int64_t x) { return static_cast<int>(((x + 1) * W - 1) / T); };

  const int r0 = 16 * wq + g, r1 = r0 + 8;
  const float sl2 = p.scale_log2;
  const uint32_t q_addr = smem_u32(q_smem);
  const int lch = tw & 3;  // a 16-byte chunk of a 64 B row
  const uint32_t ring_addr = smem_u32(ring + wgc * R * kStage);
  // per stage: K / V landed, V^T written (count 1); freed by the 4 consumer warps once its PV is done (count 4)
  const uint32_t my_mbar = mbar_base + 8 * R * wgc, vt_bar = my_mbar + 8 * NW * R, free_bar = vt_bar + 8 * NW * R;
  bool waited = false;  // griddepcontrol.wait done
  uint32_t wfill = 0;   // blocks this warpgroup has consumed so far (ring stage and phase)
  uint32_t merge_phase = 0;

  const bf16_t* qkv = reinterpret_cast<const bf16_t*>(p.q);  // fused: q | k | v | gate heads
  const int64_t qkv_tok = p.q_stride_tok / 2;
  int req = blockIdx.z;
  for (int x = b0; x < b1;) {
    int n, qs, ql, k0, cnt, seg = 0, i_first = 0, pieces = 1;
    if constexpr (kWindow) {  // one piece: this CTA's share of the window, 64-aligned (TMA tiles stay in a page)
      x = b1;
      n = req_n, qs = req_qs, ql = req_qe - req_qs;
      const int key_lo = max(0, n - ql - p.window) & ~(kBlockN - 1);
      const int bpc = ((n - key_lo + kBlockN - 1) / kBlockN + S - 1) / S;  // blocks per CTA
      k0 = key_lo + rank * bpc * kBlockN;
      cnt = max(0, min(k0 + bpc * kBlockN, n) - k0);
    } else {
      if (x == b0) req = 0;
      while (req_pre[req + 1] <= x)
        req++;  // request holding block x
      n = req_len[req];
      const int seg_start = req_pre[req] + kPieceCost, seg_end = req_pre[req + 1];  // after the virtual blocks
      const int first_block = max(x, seg_start), end = min(b1, seg_end);
      x = end;
      if (first_block >= end) continue;  // only virtual blocks of this request
      seg = req * HK + kvh;
      k0 = (first_block - seg_start) * kBlockN;
      cnt = min((end - seg_start) * kBlockN, n) - k0;
      // Workers holding pieces of this segment; one alone writes the output directly.
      i_first = owner(seg_start), pieces = owner(seg_end - 1) - i_first + 1;
      qs = cuq[req], ql = cuq[req + 1] - qs;
    }
    const int new_lo = n - ql;  // keys written by the preceding kernel of this step
    const int32_t* pt = p.page_table + static_cast<int64_t>(req) * p.pt_stride;
    // The thread holds accumulator rows r0 (query token 2 wq) and r1 (2 wq + 1); visible piece-local keys [lo, hi].
    const int pos0 = n - ql + 2 * wq, pos1 = pos0 + 1;
    const int lo0 = pos0 - p.window - k0, lo1 = pos1 - p.window - k0;
    const int hi0 = min(pos0 - k0, cnt - 1), hi1 = min(pos1 - k0, cnt - 1);
    const int nb = (cnt + kBlockN - 1) / kBlockN;
    const int nbw = (nb - wgc + NW - 1) / NW;  // blocks wgc + NW t of this warpgroup
    uint8_t* kthr = p.k + static_cast<int64_t>(kvh) * p.k_stride_head + lch * 16;
    uint8_t* vthr = p.v + static_cast<int64_t>(kvh) * p.v_stride_head + lch * 16;

    // First cache slot of block t of this warpgroup, and its two tile loads (one elected thread).
    auto block_slot = [&](int t) {
      const int key = k0 + kBlockN * (wgc + NW * t);
      return pt[key / kPage] * kPage + key % kPage;
    };
    auto issue_tma = [&](int t, int slot) {  // once the stage's previous block is released
      const int f = wfill + t;
      const uint32_t bar = my_mbar + 8 * (f % R), dst = ring_addr + (f % R) * kStage;
      mbar_wait(free_bar + 8 * (f % R), ((f / R) & 1) ^ 1);
      mbar_expect_tx(bar, kStage);
      tma_load_kv(dst, &k_map, kvh, slot, bar);
      tma_load_kv(dst + 4096, &v_map, kvh, slot, bar);
    };
    auto load_q = [&]() {  // q: 64 rows x 64 B; rows of absent tokens are zero-filled
      if (tid < 256) {
        const int row = tid >> 2, ch = tid & 3, tok = row >> 3, head = row & 7;
        const bool valid = tok < ql;
        const int64_t off = static_cast<int64_t>(qs + tok) * p.q_stride_tok + (kvh * kGqa + head) * p.q_stride_head;
        cp_async16(
            q_addr + row * 64 + ((ch ^ ((row >> 1) & 3)) << 4), p.q + (valid ? off + ch * 16 : 0), valid ? 16 : 0);
      }
    };

    // q by cp.async; fused: q (threads 0-255) and new K / V (256-319, stored) from qkv, as the Triton qk-norm
    auto prep = [&]() {
      if (!p.fuse) return load_q();
      const int r = (tid & 255) >> 2, t = r & 7, kv = tid >> 8, isv = kv & (r >> 3), key = new_lo + t;
      const int tok = qs + (kv ? t : r >> 3), head = kv ? (8 + isv) * HK + kvh : kvh * kGqa + (r & 7);
      const bool valid = tid < 320 && (kv ? t < ql && key >= k0 && key < k0 + cnt : (r >> 3) < ql);
      const uint4* src = reinterpret_cast<const uint4*>(qkv + tok * qkv_tok + head * 64 + lch * 16);
      const float* cs = p.rope + (valid ? p.pos[tok] : 0) * 64 + lch * 8;
      uint4 raw[2] = {valid ? src[0] : uint4{}, valid ? src[1] : uint4{}}, out;
      float y[16], v[8];
      for (int i = 0; i < 16; i++)
        y[i] = float(reinterpret_cast<bf16_t*>(raw)[i]);
      for (int j = 0; j < 8; j++) {
        v[j] = __fmaf_rn(y[2 * j], y[2 * j], __fmul_rn(y[2 * j + 1], y[2 * j + 1]));
        if (p.fuse & 2 && j % 2) v[j / 2] = __fadd_rn(v[j - 1], v[j]);
      }
      for (int m = 2; m >= 1; m >>= 1)
        for (int j = 0; j < 8; j++)
          v[j] = __fadd_rn(v[j], __shfl_xor_sync(0xffffffffu, v[j], m));
      for (int m = 4; m >= 1; m >>= 1)
        for (int j = 0; j < m; j++)
          if (m < 4 || !(p.fuse & 2)) v[j] = __fadd_rn(v[j], v[j + m]);
      const float rstd = rsqrtf(__fadd_rn(p.eps, __fmul_rn(v[0], 0.015625f)));
      for (int j = 0; j < 8; j++) {
        float a = y[2 * j], b = y[2 * j + 1];
        if (!isv)
          a = float(__float2bfloat16_rn(__fmul_rn(rstd, a))), b = float(__float2bfloat16_rn(__fmul_rn(rstd, b)));
        if (!isv && p.rope) {
          const float c = float(__float2bfloat16_rn(__fmaf_rn(a, cs[j], -__fmul_rn(b, cs[32 + j]))));
          b = float(__float2bfloat16_rn(__fmaf_rn(b, cs[j], __fmul_rn(a, cs[32 + j])))), a = c;
        }
        reinterpret_cast<uint16_t*>(&out)[j] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
      }
      if (tid < 256) {
        *reinterpret_cast<uint4*>(q_smem + r * 64 + ((lch ^ ((r >> 1) & 3)) << 4)) = out;
      } else if (valid) {
        const int64_t sl = pt[key / kPage] * kPage + key % kPage;
        *reinterpret_cast<uint4*>(isv ? vthr + sl * p.v_stride_slot : kthr + sl * p.k_stride_slot) = out;
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      bar_sync_all();
    };

    const bool first = !waited;
    if (!first) bar_sync_all();  // the previous piece is done with every shared buffer
    // producer lane i: slots of blocks 32 b + i, 32 b + 32 + i (cur, nxt; b: the batch of the next load)
    int cur = 0, nxt = 0;
    // Prologue loads, scoped so slots[] dies before the main loop.
    {
      int slots[kAhead];
      if (prod) {
        if (lane < nbw) cur = block_slot(lane);
        if (32 + lane < nbw) nxt = block_slot(32 + lane);
#pragma unroll
        for (int t = 0; t < kAhead; t++)
          slots[t] = __shfl_sync(0xffffffffu, cur, t);
      }
      if (prod && lane == 0) {
        // Blocks of old keys first; this step's keys (>= n - q_len) may come from the preceding kernel.
#pragma unroll
        for (int t = 0; t < kAhead; t++)
          if (t < nbw && k0 + kBlockN * (wgc + NW * t) + kBlockN <= new_lo) issue_tma(t, slots[t]);
      }
      if (first) device::PDLWaitPrimary<kUsePDL>();  // q may come from the preceding kernel
      prep();
      if (prod && lane == 0)
#pragma unroll
        for (int t = 0; t < kAhead; t++)
          if (t < nbw && k0 + kBlockN * (wgc + NW * t) + kBlockN > new_lo) issue_tma(t, slots[t]);
      asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
    }
    waited = true;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    bar_sync_all();

    float o[32], lsum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 32; i++)
      o[i] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY;  // running row max of raw scores (may trail the max by up to slack)
    // Warps whose two query tokens are both absent (decode: warps 1..3) skip the max; their P comes out zero.
    const bool rows_live = __shfl_sync(0xffffffffu, 2 * wq < ql, 0);
    // exp2 offsets 8 - m * scale_log2 (-inf: P = 0 in the rows of absent tokens) and rescale thresholds m + slack
    const float slack = 0.75f / sl2;  // log2 units
    float nm0 = rows_live ? 0.f : -INFINITY, nm1 = nm0, th0 = -INFINITY, th1 = -INFINITY;
    const int mask_lo = __shfl_sync(0xffffffffu, max(lo0, lo1), 0);
    const int mask_hi = __shfl_sync(0xffffffffu, min(hi0, hi1) - (kBlockN - 1), 0);
    const uint64_t q_desc0 = make_desc(q_addr, 16, 512, 2), q_desc1 = make_desc(q_addr + 32, 16, 512, 2);
    // K / V descriptors move by their low word only (a 14-bit address in 16 B units: no carry), so no 64-bit adds.
    const uint64_t k_desc = make_desc(ring_addr, 16, 512, 2);  // + stage * kStage / 16 per stage
    // V^T ring in the warpgroup's V16 space: e4m3 [64 dims][64 key slots] per stage (64B swizzle); slot s of each
    // 32-key half holds key pi(s) = 2 (s / 4 % 4) + s % 2 + 8 (s / 2 % 2) + 16 (s / 16), the order P fragments take.
    const uint32_t vt_addr = smem_u32(v16 + wgc * 2 * kV16);
    const uint64_t v_desc = make_desc(vt_addr, 16, 512, 2);
    const uint32_t k_lo = static_cast<uint32_t>(k_desc), k_hi = static_cast<uint32_t>(k_desc >> 32);
    const uint32_t v_lo = static_cast<uint32_t>(v_desc), v_hi = static_cast<uint32_t>(v_desc >> 32);
    auto desc = [](uint32_t lo, uint32_t hi) {
      uint64_t d;
      asm("mov.b64 %0, {%1, %2};\n" : "=l"(d) : "r"(lo), "r"(hi));
      return d;
    };
    const uint64_t ones_desc = make_desc(smem_u32(ones), 128, 256, 0);
    if (prod) {  // TMA ahead; V -> V^T (e4m3, keys permuted; past the piece end zeroed) as each block lands
      for (int t = 0; t < nbw; t++) {
        const int j = t + kAhead;  // the block loaded next
        if (j % 32 == 0) {         // a new batch: load the one after it, 32 blocks ahead of use
          cur = nxt;
          nxt = j + 32 + lane < nbw ? block_slot(j + 32 + lane) : 0;
        }
        const int slot = __shfl_sync(0xffffffffu, cur, j % 32);
        if (lane == 0 && j < nbw) issue_tma(j, slot);
        const uint32_t f = wfill + t, stage = f % R;
        const int kb = kBlockN * (wgc + NW * t);
        mbar_wait(my_mbar + 8 * stage, (f / R) & 1);
        const uint32_t v8 = ring_addr + stage * kStage + 4096, vt = vt_addr + stage * 4096;
        // ldmatrix.trans tile j = lane / 8: keys 8 j .. of a 32-key half, dims 16 w ..; stmatrix tile j: dims 16 w +
        // 2 (lane % 8) + j % 2, key slots 16 (j / 2) .. of the half
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
          for (int w = 0; w < 4; w++) {
            const int key = 32 * u + lane, d = 16 * w + 2 * (lane & 7) + ((lane >> 3) & 1);
            uint32_t r[4];
            ldsm_x4_t(r, v8 + key * 64 + ((w ^ ((key >> 1) & 3)) << 4));
            if (kb + kBlockN > cnt) {  // r[i]: keys 32 u + 8 i + 2 c (low half) and + 1 (high half)
#pragma unroll
              for (int i = 0; i < 4; i++) {
                const int k = kb + 32 * u + 8 * i + 2 * c;
                r[i] &= (k < cnt ? 0xFFFFu : 0u) | (k + 1 < cnt ? 0xFFFF0000u : 0u);
              }
            }
            stsm_x4(vt + d * 64 + (((2 * u + (lane >> 4)) ^ ((d >> 1) & 3)) << 4), r);
          }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(vt_bar + 8 * stage);
      }
    }
    bool k_ready = false;  // block t's K landed, tested at the end of iteration t - 1
    for (int t = 0; t < (prod ? 0 : nbw); t++) {
      const int kb = kBlockN * (wg + NW * t);  // piece-local key of block column 0
      const uint32_t f = wfill + t, stage = f % R, ph = (f / R) & 1;
      if (!k_ready) mbar_wait(my_mbar + 8 * stage, ph);
      const uint32_t kd = k_lo + stage * (kStage >> 4);
      float s[32];
      wgmma_fence();
      wgmma_qk(s, q_desc0, desc(kd, k_hi), 0);
      wgmma_qk(s, q_desc1, desc(kd + 2, k_hi), 1);
      wgmma_commit();
      wgmma_wait0();  // and the previous block's PV: release its stage (K, V^T)
      reg_fence(s);
      reg_fence(o);
      reg_fence(lsum);
      if (t > 0 && lane == 0) mbar_arrive(free_bar + 8 * ((f - 1) & (R - 1)));
      const bool vt_ready = mbar_test(vt_bar + 8 * stage, ph);  // waited below only if not yet
      // mask only blocks touching a window edge, a row's position or the piece end (warp-uniform bounds)
      if (rows_live && ((kWindow && kb < mask_lo) || kb > mask_hi)) {
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int col = kb + 8 * jj + 2 * c + e;
            if ((kWindow && col < lo0) || col > hi0) s[4 * jj + e] = -INFINITY;
            if ((kWindow && col < lo1) || col > hi1) s[4 * jj + 2 + e] = -INFINITY;
          }
        }
      }
      // this thread's maxima of rows r0 / r1 (16 columns each), alongside the exponentials
      float bm0 = -INFINITY, bm1 = -INFINITY;
      if (rows_live) {
        float a[8], bq[8];
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
          a[jj] = fmaxf(s[4 * jj], s[4 * jj + 1]);
          bq[jj] = fmaxf(s[4 * jj + 2], s[4 * jj + 3]);
        }
#pragma unroll
        for (int w = 4; w >= 1; w >>= 1)
#pragma unroll
          for (int jj = 0; jj < w; jj++) {
            a[jj] = fmaxf(a[jj], a[jj + w]);
            bq[jj] = fmaxf(bq[jj], bq[jj + w]);
          }
        bm0 = a[0];
        bm1 = bq[0];
      }
      // P = exp2(s * scale * log2(e) - m + 8) as FA3 for FP8 (the 2^8 cancels in O / l), packed to e4m3 A fragments
      // of the two 32-key halves: register q of half u takes keys pi(4 c ..) / pi(16 + 4 c ..).
      uint32_t pa[2][4];
      auto softmax = [&]() {
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const float* sp = s + 16 * u + 8 * (q >> 1) + 2 * (q & 1);
            const float nm = (q & 1) ? nm1 : nm0;  // rows r0 / r1
            auto ex = [&](float x) { return exp2f_approx(fmaf(x, sl2, nm)); };
            pa[u][q] = e4m3x4(ex(sp[0]), ex(sp[1]), ex(sp[4]), ex(sp[5]));
          }
      };
      softmax();
      // m may trail the row max by up to slack: P <= 2^8.75 < 448, the e4m3 maximum. A row whose max grows
      // further (the first blocks; rare after) rescales O and L, then recomputes P.
      if (__any_sync(0xffffffffu, bm0 > th0 || bm1 > th1)) {
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 1));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 1));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 2));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 2));
        const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
        const float n0 = mn0 == -INFINITY ? 0.f : mn0 * sl2, n1 = mn1 == -INFINITY ? 0.f : mn1 * sl2;
        const float al0 = exp2f_approx(m0 * sl2 - n0), al1 = exp2f_approx(m1 * sl2 - n1);
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
          o[4 * jj] *= al0;
          o[4 * jj + 1] *= al0;
          o[4 * jj + 2] *= al1;
          o[4 * jj + 3] *= al1;
        }
        lsum[0] *= al0;
        lsum[1] *= al0;
        lsum[2] *= al1;
        lsum[3] *= al1;
        m0 = mn0;
        m1 = mn1;
        nm0 = 8.f - n0;
        nm1 = 8.f - n1;
        th0 = m0 + slack;
        th1 = m1 + slack;
        softmax();
      }
      // Pin P, O and L before the fence: definitions sunk into the wgmma stage would serialize it.
      reg_fence(o);
      reg_fence(lsum);
#pragma unroll
      for (int u = 0; u < 2; u++)
        asm volatile("" : "+r"(pa[u][0]), "+r"(pa[u][1]), "+r"(pa[u][2]), "+r"(pa[u][3]));
      if (!vt_ready) mbar_wait(vt_bar + 8 * stage, ph);
      wgmma_fence();
#pragma unroll
      for (int u = 0; u < 2; u++) {
        wgmma_pv(o, pa[u], desc(v_lo + ((stage * 4096 + 32 * u) >> 4), v_hi));
        wgmma_rowsum(lsum, pa[u], ones_desc);
      }
      wgmma_commit();
      k_ready = t + 1 < nbw && mbar_test(my_mbar + 8 * ((f + 1) % R), ((f + 1) / R) & 1);
    }
    wgmma_wait0();
    reg_fence(o);
    reg_fence(lsum);
    if (!prod && nbw > 0 && lane == 0) mbar_arrive(free_bar + 8 * ((wfill + nbw - 1) & (R - 1)));
    wfill += nbw;
    const float l0 = lsum[0], l1 = lsum[2];
    bar_sync_all();  // every warpgroup's PV is done before the records overwrite V16

    // ---- combine the warpgroups: the output when one piece covers the segment, else this piece's record ----
    auto out_ptr = [&](int row, int ch) {  // 8 bf16 of row `row` (token row / 8, head row % 8) at 8 ch
      const int64_t off =
          static_cast<int64_t>(qs + (row >> 3)) * p.o_stride_tok + (kvh * kGqa + (row & 7)) * p.o_stride_head;
      return p.out + off + ch * 8;
    };
    const int64_t slot_head = static_cast<int64_t>(kvh) * (B + W);  // full: a record slot per (segment, worker)
    const int64_t slot = slot_head + req + worker, slot0 = slot_head + req + i_first;
    const bool single = kWindow ? S == 1 : pieces == 1;
    float i0 = 0.f, i1 = 0.f;
    const float mm0 = m0 == -INFINITY ? -INFINITY : m0 * sl2, mm1 = m1 == -INFINITY ? -INFINITY : m1 * sl2;
    if (wg < NW - 1) {
      float* d0 = rec_out + (wg * kRows + r0) * kRec;
      float* d1 = rec_out + (wg * kRows + r1) * kRec;
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        *reinterpret_cast<float2*>(d0 + 8 * jj + 2 * c) = make_float2(o[4 * jj], o[4 * jj + 1]);
        *reinterpret_cast<float2*>(d1 + 8 * jj + 2 * c) = make_float2(o[4 * jj + 2], o[4 * jj + 3]);
      }
      if (c == 0) {
        *reinterpret_cast<float2*>(d0 + 64) = make_float2(mm0, l0);
        *reinterpret_cast<float2*>(d1 + 64) = make_float2(mm1, l1);
      }
    }
    bar_sync_all();
    if (wg == NW - 1) {
      float M0 = mm0, M1 = mm1;
      float2 mlw0[NW - 1], mlw1[NW - 1];
#pragma unroll
      for (int w = 0; w < NW - 1; w++) {
        mlw0[w] = *reinterpret_cast<const float2*>(rec_out + (w * kRows + r0) * kRec + 64);
        mlw1[w] = *reinterpret_cast<const float2*>(rec_out + (w * kRows + r1) * kRec + 64);
        M0 = fmaxf(M0, mlw0[w].x);
        M1 = fmaxf(M1, mlw1[w].x);
      }
      const float M0s = M0 == -INFINITY ? 0.f : M0, M1s = M1 == -INFINITY ? 0.f : M1;
      const float a0 = exp2f_approx(mm0 - M0s), a1 = exp2f_approx(mm1 - M1s);
      float L0 = l0 * a0, L1 = l1 * a1;
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        o[4 * jj] *= a0;
        o[4 * jj + 1] *= a0;
        o[4 * jj + 2] *= a1;
        o[4 * jj + 3] *= a1;
      }
#pragma unroll
      for (int w = 0; w < NW - 1; w++) {
        const float bw0 = exp2f_approx(mlw0[w].x - M0s), bw1 = exp2f_approx(mlw1[w].x - M1s);
        L0 = fmaf(mlw0[w].y, bw0, L0);
        L1 = fmaf(mlw1[w].y, bw1, L1);
        const float* d0 = rec_out + (w * kRows + r0) * kRec;
        const float* d1 = rec_out + (w * kRows + r1) * kRec;
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
          const float2 x0 = *reinterpret_cast<const float2*>(d0 + 8 * jj + 2 * c);
          const float2 x1 = *reinterpret_cast<const float2*>(d1 + 8 * jj + 2 * c);
          o[4 * jj] = fmaf(x0.x, bw0, o[4 * jj]);
          o[4 * jj + 1] = fmaf(x0.y, bw0, o[4 * jj + 1]);
          o[4 * jj + 2] = fmaf(x1.x, bw1, o[4 * jj + 2]);
          o[4 * jj + 3] = fmaf(x1.y, bw1, o[4 * jj + 3]);
        }
      }
      i0 = L0 > 0.f ? 1.f / L0 : 0.f;
      i1 = L1 > 0.f ? 1.f / L1 : 0.f;
      if (kWindow && !single) {
        // normalized O / l in f16 for the cluster merge (2^-11 relative, finer than bf16) + (m, l) in FP32
        uint8_t* e0 = rec16 + r0 * kRec16;
        uint8_t* e1 = rec16 + r1 * kRec16;
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
          *reinterpret_cast<__half2*>(e0 + 2 * (8 * jj + 2 * c)) =
              __floats2half2_rn(o[4 * jj] * i0, o[4 * jj + 1] * i0);
          *reinterpret_cast<__half2*>(e1 + 2 * (8 * jj + 2 * c)) =
              __floats2half2_rn(o[4 * jj + 2] * i1, o[4 * jj + 3] * i1);
        }
        if (c == 0) {
          *reinterpret_cast<float2*>(e0 + 128) = make_float2(M0, L0);
          *reinterpret_cast<float2*>(e1 + 128) = make_float2(M1, L1);
        }
      } else if (!kWindow) {  // FP32 -> bf16 output, or the FP32 record (normalized O / l, then (m, l)) to merge
        float* e0 = reinterpret_cast<float*>(p.ws_o + slot * kPartialBytes) + r0 * kHeadDim;
        float* e1 = e0 + 8 * kHeadDim;
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
          const float2 x0 = make_float2(o[4 * jj] * i0, o[4 * jj + 1] * i0);
          const float2 x1 = make_float2(o[4 * jj + 2] * i1, o[4 * jj + 3] * i1);
          if (single) {
            if ((r0 >> 3) < ql) *reinterpret_cast<__nv_bfloat162*>(out_ptr(r0, jj) + 2 * c) = __float22bfloat162_rn(x0);
            if ((r1 >> 3) < ql) *reinterpret_cast<__nv_bfloat162*>(out_ptr(r1, jj) + 2 * c) = __float22bfloat162_rn(x1);
          } else {
            if ((r0 >> 3) < ql) *reinterpret_cast<float2*>(e0 + 8 * jj + 2 * c) = x0;
            if ((r1 >> 3) < ql) *reinterpret_cast<float2*>(e1 + 8 * jj + 2 * c) = x1;
          }
        }
        if (!single && c == 0) {
          if ((r0 >> 3) < ql) p.ws_ml[slot * kRows + r0] = make_float2(M0, L0);
          if ((r1 >> 3) < ql) p.ws_ml[slot * kRows + r1] = make_float2(M1, L1);
        }
      }
    }
    bar_sync_all();

    if constexpr (kWindow) {
      // ---- cluster merge: the last warpgroup pushes each row record to the CTA owning the row ----
      bf16_t* obuf = reinterpret_cast<bf16_t*>(v16 + 8192);
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // all CTAs started, mbarriers initialized
      if (wg == NW - 1 && single) {  // one CTA: FP32 -> bf16 rows, no merge
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
          *reinterpret_cast<__nv_bfloat162*>(obuf + r0 * 64 + 8 * jj + 2 * c) =
              __floats2bfloat162_rn(o[4 * jj] * i0, o[4 * jj + 1] * i0);
          *reinterpret_cast<__nv_bfloat162*>(obuf + r1 * 64 + 8 * jj + 2 * c) =
              __floats2bfloat162_rn(o[4 * jj + 2] * i1, o[4 * jj + 3] * i1);
        }
      } else if (wg == NW - 1) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int row = h ? r1 : r0;
          const int own = ((row + 1) * S - 1) / kRows, lr = row - own * kRows / S;
          const uint8_t* src = rec16 + row * kRec16 + 32 * c;  // this thread sends bytes [32c, 32c + 32) of O / l
          const uint32_t dst = cluster_map(smem_u32(recv + (rank * rpmax + lr) * kRec16 + 32 * c), own);
          const uint32_t rb = cluster_map(recv_bar, own);
          st_async(dst, *reinterpret_cast<const uint4*>(src), rb);
          st_async(dst + 16, *reinterpret_cast<const uint4*>(src + 16), rb);
          if (c == 0) {
            const uint2 ml = *reinterpret_cast<const uint2*>(rec16 + row * kRec16 + 128);
            asm volatile(
                "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];\n" ::"r"(dst + 128),
                "r"(ml.x),
                "r"(ml.y),
                "r"(rb)
                : "memory");
          }
        }
      }
      // Exit barrier, arrive half: every push has been issued; the wait at the very end keeps all CTAs alive.
      asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
      if (!single) mbar_wait(recv_bar, 0);
      // Two threads per output pair when S is even, each reading half of the splits.
      const int tpo = (S % 2 == 0) ? 2 : 1, hs = S / tpo;
      for (int idx = tid; idx < (single ? 0 : rcnt * 32 * tpo); idx += NT) {  // warp-uniform: a multiple of 32
        const int task = idx / tpo, half = idx % tpo, lr = task >> 5, d2 = task & 31;
        float2 ml[kMaxSplits / 2];
        uint32_t ov[kMaxSplits / 2];
        float M = -INFINITY;
#pragma unroll
        for (int k = 0; k < kMaxSplits / 2; k++) {
          if (k < hs) {
            const uint8_t* rec = recv + ((half * hs + k) * rpmax + lr) * kRec16;
            ml[k] = *reinterpret_cast<const float2*>(rec + 128);
            ov[k] = *reinterpret_cast<const uint32_t*>(rec + 4 * d2);
            M = fmaxf(M, ml[k].x);
          }
        }
        if (tpo == 2) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
        const float Ms = M == -INFINITY ? 0.f : M;
        float L = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
        for (int k = 0; k < kMaxSplits / 2; k++) {
          if (k < hs) {
            const float w = exp2f_approx(ml[k].x - Ms) * ml[k].y;  // weight of split k: 2^(m_k - M) l_k
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&ov[k]));
            L += w;
            o0 = fmaf(w, v.x, o0);
            o1 = fmaf(w, v.y, o1);
          }
        }
        if (tpo == 2) {
          L += __shfl_xor_sync(0xffffffffu, L, 1);
          o0 += __shfl_xor_sync(0xffffffffu, o0, 1);
          o1 += __shfl_xor_sync(0xffffffffu, o1, 1);
        }
        const float inv = L > 0.f ? 1.f / L : 0.f;
        if (half == 0)
          *reinterpret_cast<__nv_bfloat162*>(obuf + (rbeg + lr) * 64 + 2 * d2) =
              __floats2bfloat162_rn(o0 * inv, o1 * inv);
      }
      // obuf rows to out; fused: o-norm and gate as norm_gate.cuh
      bar_sync_all();
      const int E = p.fuse & 4 ? 8 : 4, L = 64 / E;
      for (int idx = tid; idx < (rcnt * L + 31) / 32 * 32; idx += NT) {
        const int row = min(rbeg + idx / L, kRows - 1), j = idx % L, tok = qs + min(row >> 3, ql - 1);
        const bf16_t* g = qkv + tok * qkv_tok + (10 * HK + kvh * kGqa + (row & 7)) * 64 + j * E;
        float x[8], ss = 0.f;
        for (int i = 0; i < 8; i++)
          if (i < E) x[i] = float(obuf[row * 64 + j * E + i]), ss = __fmaf_rn(x[i], x[i], ss);
        for (int m = L / 2; m >= 1; m >>= 1)
          ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, m, L));
        const float rstd = rsqrtf(__fmaf_rn(ss, 0.015625f, p.eps));
        for (int i = 0; i < 8; i++)
          if (i < E && p.fuse)
            x[i] = __fmul_rn(
                __fmul_rn(x[i], rstd), __fdividef(1.f, __fadd_rn(exp2f(__fmul_rn(float(g[i]), -1.442695041f)), 1.f)));
        for (int i = 0; i < 8; i += 2)
          if (i < E && idx < rcnt * L && (row >> 3) < ql)
            *reinterpret_cast<__nv_bfloat162*>(out_ptr(row, 0) + j * E + i) = __floats2bfloat162_rn(x[i], x[i + 1]);
      }
    } else {
      if (single) continue;  // the output is written; else the last arrival merges the records written above
      // True for the last of `expected` arrivals (which resets the counter); acq_rel publishes / acquires records.
      auto arrive = [&](int32_t* counter, int expected) {
        bar_sync_all();
        if (tid == 0) {
          int old;
          asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(counter) : "memory");
          const bool last = old == expected - 1;
          if (last) asm volatile("st.relaxed.gpu.global.b32 [%0], 0;\n" ::"l"(counter) : "memory");
          *flag = last;
        }
        bar_sync_all();
        return *flag != 0;
      };
      // Merge `count` records at slots base + k * stride into slot `dst` (dst < 0: bf16 output), staged in smem.
      auto merge = [&](int64_t base, int stride, int count, int64_t dst) {
        const int nrows = ql * kGqa;
        const uint32_t obytes = nrows * kHeadDim * 4, mlbytes = nrows * 8;
        // Thread = (row, chunks c_first / c_second), 4 lanes per row; odd quads swap chunks (no bank conflicts).
        const bool has_task = tid < nrows * 4;
        const int trow = tid >> 2, tch = tid & 3;
        const int c_first = tch + 4 * ((tid >> 2) & 1), c_second = c_first ^ 4;
        constexpr int kPer = (kStageRecords + 3) / 4;  // records whose weight one lane computes per batch
        float run_m = -INFINITY, run_l = 0.f, acc[16];
#pragma unroll
        for (int q = 0; q < 16; q++)
          acc[q] = 0.f;
        for (int kr = 0; kr < count; kr += kStageRecords) {
          const int nr = min(kStageRecords, count - kr);
          bar_sync_all();  // staging buffers free
          if (tid < nr) {
            // Generic -> async proxy order (acquired records, smem reuse); one thread per copy.
            asm volatile("fence.proxy.async;\n" ::: "memory");
            const int64_t sl = base + static_cast<int64_t>(kr + tid) * stride;
            bulk_load(smem_u32(ring) + tid * kPartialBytes, p.ws_o + sl * kPartialBytes, obytes, merge_bar);
          }
          if (tid == 0) mbar_expect_tx(merge_bar, nr * obytes);
          float2 ml[kPer];  // (m, l) of this lane's records, from L2 (acquired with the counter) while O lands
#pragma unroll
          for (int i = 0; i < kPer; i++) {
            const int r = tch + 4 * i;
            ml[i] = has_task && r < nr ? __ldcg(p.ws_ml + (base + static_cast<int64_t>(kr + r) * stride) * kRows + trow)
                                       : make_float2(0.f, 0.f);
          }
          mbar_wait(merge_bar, merge_phase);
          merge_phase ^= 1;
          if (has_task) {
            // Row max, record weights exp2(m_r - M) * l_r and the rescale of the running O, all in FP32.
            float m_loc = -INFINITY;
#pragma unroll
            for (int i = 0; i < kPer; i++)
              if (ml[i].y > 0.f) m_loc = fmaxf(m_loc, ml[i].x);
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 2));
            const float m_new = fmaxf(run_m, m_loc);
            const float m_ref = m_new == -INFINITY ? 0.f : m_new;
            float w[kPer], lb = 0.f;
#pragma unroll
            for (int i = 0; i < kPer; i++) {
              w[i] = ml[i].y > 0.f ? exp2f_approx(ml[i].x - m_ref) * ml[i].y : 0.f;
              lb += w[i];
            }
            lb += __shfl_xor_sync(0xffffffffu, lb, 1);
            lb += __shfl_xor_sync(0xffffffffu, lb, 2);
            const float alpha = exp2f_approx(run_m - m_ref);
            run_l = run_l * alpha + lb;
            run_m = m_new;
#pragma unroll
            for (int q = 0; q < 16; q++)
              acc[q] *= alpha;
            const uint8_t* orow = ring + trow * (kHeadDim * 4);
#pragma unroll
            for (int r = 0; r < kStageRecords; r++) {
              if (r < nr) {
                const float wr = __shfl_sync(0xffffffffu, w[r / 4], (lane & ~3) | (r & 3));
                const float4* o0 = reinterpret_cast<const float4*>(orow + r * kPartialBytes + c_first * 32);
                const float4* o1 = reinterpret_cast<const float4*>(orow + r * kPartialBytes + c_second * 32);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                  const float4 v = q < 2 ? o0[q] : o1[q - 2];
                  acc[4 * q] = fmaf(wr, v.x, acc[4 * q]);
                  acc[4 * q + 1] = fmaf(wr, v.y, acc[4 * q + 1]);
                  acc[4 * q + 2] = fmaf(wr, v.z, acc[4 * q + 2]);
                  acc[4 * q + 3] = fmaf(wr, v.w, acc[4 * q + 3]);
                }
              }
            }
          }
        }
        if (has_task) {
          const float inv = run_l > 0.f ? 1.f / run_l : 0.f;
          uint4 r[2];
          uint32_t* rv = reinterpret_cast<uint32_t*>(r);
          if (dst < 0) {
#pragma unroll
            for (int q = 0; q < 8; q++) {
              __nv_bfloat162 bb = __floats2bfloat162_rn(acc[2 * q] * inv, acc[2 * q + 1] * inv);
              rv[q] = *reinterpret_cast<uint32_t*>(&bb);
            }
            *reinterpret_cast<uint4*>(out_ptr(trow, c_first)) = r[0];
            *reinterpret_cast<uint4*>(out_ptr(trow, c_second)) = r[1];
          } else {  // the group's FP32 record
            float4* od = reinterpret_cast<float4*>(p.ws_o + dst * kPartialBytes) + trow * (kHeadDim / 4);
#pragma unroll
            for (int q = 0; q < 4; q++)
              od[(q < 2 ? 2 * c_first : 2 * c_second - 2) + q] =
                  make_float4(acc[4 * q] * inv, acc[4 * q + 1] * inv, acc[4 * q + 2] * inv, acc[4 * q + 3] * inv);
            if (tch == 0) p.ws_ml[dst * kRows + trow] = make_float2(run_m, run_l);
          }
        }
        // The next piece's TMA loads write the ring this merge read through the generic proxy.
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      };
      int32_t* ctr = p.counters + static_cast<int64_t>(seg) * p.ctr_stride;  // [group]..., [ctr_stride - 1] segment
      int32_t* seg_ctr = ctr + p.ctr_stride - 1;
      if (pieces <= kGroup) {
        if (arrive(seg_ctr, pieces)) merge(slot0, 1, pieces, -1);
      } else {
        const int ngroups = (pieces + kGroup - 1) / kGroup, grp = (worker - i_first) / kGroup;
        const int gsize = min(kGroup, pieces - grp * kGroup);
        const int64_t gslot = slot0 + grp * kGroup;  // the group's record lands in its first piece's slot
        if (arrive(ctr + grp, gsize)) {
          merge(gslot, 1, gsize, gslot);
          if (arrive(seg_ctr, ngroups)) merge(slot0, kGroup, ngroups, -1);
        }
      }
    }
  }

  if (!waited) device::PDLWaitPrimary<kUsePDL>();  // our completion implies the preceding kernel's
  // windowed exit barrier, wait half: no CTA leaves while pushes to it may still be in flight
  if constexpr (kWindow) asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}

/// 3D map over a KV cache viewed as [slots, kv_heads, 64 B] (strides in bytes): tiles of one KV head of 64 slots.
inline CUtensorMap make_kv_map(
    const void* base,
    int64_t kv_heads,
    uint64_t slots,
    int64_t slot_stride,
    int64_t head_stride,
    CUtensorMapSwizzle swizzle) {
  CUtensorMap map{};
  cuuint64_t dims[3] = {kHeadDim, static_cast<cuuint64_t>(kv_heads), slots};
  cuuint64_t strides[2] = {static_cast<cuuint64_t>(head_stride), static_cast<cuuint64_t>(slot_stride)};
  cuuint32_t box[3] = {kHeadDim, 1, kBlockN};
  cuuint32_t elem_strides[3] = {1, 1, 1};
  const CUresult status = cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      3,
      const_cast<void*>(base),
      dims,
      strides,
      box,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  CHECK_HOST(status == CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed with " << static_cast<int>(status);
  return map;
}

}  // namespace verify_attn

template <int64_t kPageSize, bool kUsePDL, bool kWindow>
struct VerifyAttention {
  static constexpr auto kernel = verify_attn::verify_attention_kernel<kPageSize, kUsePDL, kWindow>;
  static constexpr int kSmem = verify_attn::smem_bytes(kWindow);

  /// Dynamic shared memory (windowed: and clusters of up to 16 CTAs), once per device.
  static void set_smem(const DLDevice device) {
    host::runtime::init_per_device(device, [] {
      host::runtime::set_max_dynamic_smem(kernel, kSmem);
      if constexpr (kWindow)
        CHECK_CUDA(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kernel), cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    });
  }

  /// q/out [T, 8 * Hk, 64] (e4m3 / bf16), K/V cache [pages, kPageSize, Hk, 64] e4m3. Windowed: grid = cluster size
  /// (1..16); full: grid = CTAs, `counters` zero before the first launch.
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView cache_seqlens,
      const tvm::ffi::TensorView cu_seqlens_q,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView ws_o,
      const tvm::ffi::TensorView ws_ml,
      const tvm::ffi::TensorView counters,
      double softmax_scale,
      int64_t window_left,
      int64_t grid,
      int64_t pos,
      int64_t rope,
      double eps,
      int64_t fuse) {
    using namespace host;
    namespace va = verify_attn;
    auto T = SymbolicSize{"num_tokens"};
    auto HQ = SymbolicSize{"num_q_heads"};
    auto P = SymbolicSize{"num_pages"};
    auto HK = SymbolicSize{"num_kv_heads"};
    auto B = SymbolicSize{"batch_size"};
    auto B1 = SymbolicSize{"batch_size_plus_one"};
    auto PTR = SymbolicSize{"page_table_rows"};
    auto MP = SymbolicSize{"max_pages"};
    auto QS0 = SymbolicSize{"q_stride_token"}, QS1 = SymbolicSize{"q_stride_head"};
    auto KS0 = SymbolicSize{"k_stride_page"}, KS1 = SymbolicSize{"k_stride_slot"};
    auto KS2 = SymbolicSize{"k_stride_head"};
    auto VS0 = SymbolicSize{"v_stride_page"}, VS1 = SymbolicSize{"v_stride_slot"};
    auto VS2 = SymbolicSize{"v_stride_head"};
    auto PTS = SymbolicSize{"page_table_stride"};
    auto OS0 = SymbolicSize{"out_stride_token"}, OS1 = SymbolicSize{"out_stride_head"};
    auto SL = SymbolicSize{"workspace_slots"};
    auto SG = SymbolicSize{"counter_segments"}, CG = SymbolicSize{"counters_per_segment"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    constexpr int64_t D = va::kHeadDim;
    TensorMatcher({T, HQ, D})
        .with_strides({QS0, QS1, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q);
    for (auto [cache, s0, s1, s2] : {std::tuple{k_cache, &KS0, &KS1, &KS2}, std::tuple{v_cache, &VS0, &VS1, &VS2}})
      TensorMatcher({P, kPageSize, HK, D})
          .with_strides({*s0, *s1, *s2, 1})
          .with_dtype<fp8_e4m3_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(cache);
    TensorMatcher({PTR, MP}).with_strides({PTS, 1}).with_dtype<int32_t>().with_device(device).verify(page_table);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(cache_seqlens);
    TensorMatcher({B1}).with_dtype<int32_t>().with_device(device).verify(cu_seqlens_q);
    TensorMatcher({T, HQ, D})
        .with_strides({OS0, OS1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);
    TensorMatcher({SL, va::kRows, D}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(ws_o);
    TensorMatcher({SL, va::kRows, 2}).with_dtype<fp32_t>().with_device(device).verify(ws_ml);
    TensorMatcher({SG, CG}).with_dtype<int32_t>().with_device(device).verify(counters);

    const int64_t batch = B.unwrap(), kv_heads = HK.unwrap();
    CHECK_HOST(HQ.unwrap() == va::kGqa * kv_heads)
        << "verify_attention: needs 8 q heads per KV head, got " << HQ.unwrap() << " and " << kv_heads;
    CHECK_HOST(B1.unwrap() == batch + 1) << "verify_attention: cu_seqlens_q needs batch + 1 entries";
    CHECK_HOST(PTR.unwrap() >= batch) << "verify_attention: page_table has fewer rows than the batch";
    CHECK_HOST(KS0.unwrap() == kPageSize * KS1.unwrap() && VS0.unwrap() == kPageSize * VS1.unwrap())
        << "verify_attention: the slots of a KV-cache page must be contiguous";
    if constexpr (kWindow) {
      CHECK_HOST(grid >= 1 && grid <= va::kMaxSplits) << "verify_attention: bad cluster size " << grid;
      CHECK_HOST(window_left >= 0 && window_left < (int64_t{1} << 30)) << "verify_attention: bad window";
    } else {
      CHECK_HOST(batch <= va::kMaxBatch) << "verify_attention: at most 256 requests, got " << batch;
      CHECK_HOST(grid >= kv_heads && grid <= 4096) << "verify_attention: bad num_ctas " << grid;
      CHECK_HOST(SL.unwrap() >= grid + batch * kv_heads) << "verify_attention: workspace too small";
      // <= grid / kv_heads pieces per segment: a counter per merge group, then the segment's.
      CHECK_HOST(SG.unwrap() >= batch * kv_heads && CG.unwrap() >= (grid / kv_heads + va::kGroup - 1) / va::kGroup + 1)
          << "verify_attention: counters too small";
    }
    if (batch == 0) return;

    const auto params = va::Params{
        .q = static_cast<const uint8_t*>(q.data_ptr()),
        .k = static_cast<uint8_t*>(k_cache.data_ptr()),
        .v = static_cast<uint8_t*>(v_cache.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .cache_seqlens = static_cast<const int32_t*>(cache_seqlens.data_ptr()),
        .cu_seqlens_q = static_cast<const int32_t*>(cu_seqlens_q.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .q_stride_tok = QS0.unwrap(),
        .q_stride_head = QS1.unwrap(),
        .k_stride_slot = KS1.unwrap(),
        .k_stride_head = KS2.unwrap(),
        .v_stride_slot = VS1.unwrap(),
        .v_stride_head = VS2.unwrap(),
        .pt_stride = PTS.unwrap(),
        .o_stride_tok = OS0.unwrap(),
        .o_stride_head = OS1.unwrap(),
        .scale_log2 = static_cast<float>(softmax_scale * 1.4426950408889634),
        .window = kWindow ? static_cast<int32_t>(window_left) : (1 << 30),
        .batch = static_cast<int32_t>(batch),
        .kv_heads = static_cast<int32_t>(kv_heads),
        .ctr_stride = static_cast<int32_t>(CG.unwrap()),
        .ws_o = static_cast<uint8_t*>(ws_o.data_ptr()),
        .ws_ml = static_cast<float2*>(ws_ml.data_ptr()),
        .counters = static_cast<int32_t*>(counters.data_ptr()),
        .pos = reinterpret_cast<const int64_t*>(pos),
        .rope = reinterpret_cast<const float*>(rope),
        .eps = static_cast<float>(eps),
        .fuse = static_cast<int32_t>(fuse),
    };
    const uint64_t slots = static_cast<uint64_t>(P.unwrap()) * kPageSize;
    const CUtensorMap k_map =
        va::make_kv_map(k_cache.data_ptr(), kv_heads, slots, KS1.unwrap(), KS2.unwrap(), CU_TENSOR_MAP_SWIZZLE_64B);
    const CUtensorMap v_map =
        va::make_kv_map(v_cache.data_ptr(), kv_heads, slots, VS1.unwrap(), VS2.unwrap(), CU_TENSOR_MAP_SWIZZLE_64B);
    const DLDevice dev = device.unwrap();
    set_smem(dev);
    const auto g = static_cast<uint32_t>(grid);
    if constexpr (kWindow)
      LaunchKernel(
          dim3(g, static_cast<uint32_t>(kv_heads), static_cast<uint32_t>(batch)), va::kThreads, dev, size_t{kSmem})
          .config({.use_pdl = kUsePDL, .cluster_dim = dim3(g, 1, 1)})(kernel, params, k_map, v_map);
    else
      LaunchKernel(dim3(g), va::kThreads, dev, size_t{kSmem})
          .config({.use_pdl = kUsePDL})(kernel, params, k_map, v_map);
  }

  /// Windowed: clusters of `num_splits` CTAs that fit on the device at once (cluster placement is per GPC).
  static int64_t max_active_clusters(int64_t device_id, int64_t num_splits) {
    using namespace host;
    CHECK_HOST(num_splits >= 1 && num_splits <= verify_attn::kMaxSplits) << "bad num_splits " << num_splits;
    int current = 0;
    CHECK_CUDA(cudaGetDevice(&current));
    CHECK_CUDA(cudaSetDevice(static_cast<int>(device_id)));
    set_smem(DLDevice{kDLCUDA, static_cast<int32_t>(device_id)});
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(static_cast<uint32_t>(num_splits), 2, 64);
    config.blockDim = dim3(verify_attn::kThreads, 1, 1);
    config.dynamicSmemBytes = kSmem;
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {static_cast<uint32_t>(num_splits), 1, 1};
    config.attrs = &attr;
    config.numAttrs = 1;
    int num_clusters = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveClusters(&num_clusters, kernel, &config));
    CHECK_CUDA(cudaSetDevice(current));
    return num_clusters;
  }
};

}  // namespace sglang
