#pragma once
#include "attn_fused_common.cuh"
namespace muse_attn_fused {
namespace verify {
extern __shared__ uint4 dynamic_smem[];
constexpr int kBarLoader = 1;
constexpr int kBarConsumer = 6, kBarExp = 8;
constexpr int kProducerGroups = 2, kProducerThreads = kProducerGroups * 128, kConsumerThreads = 2 * 128;
constexpr int kRegisterPool =
  (kProducerThreads + kConsumerThreads) * (65536 / (kProducerThreads + kConsumerThreads) / 8 * 8);
constexpr int kProducerRegs = 48, kConsumerRegs = 208, kLoaderThreads = 128;
static_assert(
  kProducerThreads * kProducerRegs + kConsumerThreads * kConsumerRegs <= kRegisterPool,
  "warp-specialized register split fits the register file");
constexpr int kStages = 4, kTileKeys = 128, kTileHalves = kTileKeys / 64,
       kThreads = kProducerThreads + kConsumerThreads, kKSteps = kTileKeys / 32;
constexpr int kQOffset = 0, kQChunks = 512, kQBytes = kQChunks * kChunkBytes;
constexpr int kVtHalfBytes = 8192, kVtOffset = kQOffset + kQBytes, kVtStageBytes = kTileHalves * kVtHalfBytes,
       kRingOffset = kVtOffset + kStages * kVtStageBytes, kStageBytes = kTileKeys * 2 * kRowBytes;
constexpr int kOnesBytes = 512;
constexpr int kBarrierOffset = kRingOffset + kStages * kStageBytes + kStages * kTileKeys * 4,
       kOnesOffset = kBarrierOffset + 128, kSmemBytes = kOnesOffset + kOnesBytes + static_cast<int>(kSmemAlign);
static_assert(
  kStages >= 4 && kSmemBytes <= kMaxSmemPerBlock && (kTileKeys == 64 || kTileKeys == 128),
  "verify ring stages and tile keys");
constexpr int kTransposeStepBytes = 32 * kRowBytes;
constexpr uint32_t kDescHiOnes = desc_hi(128, kSwizzleNone);
using Gather = KvGather<kStages, kTileKeys, kLoaderThreads>;
static_assert(Gather::kTileBytes == kStageBytes, "ring stage holds one K and one V tile");
SGL_DEVICE void loader_sync() {
 bar_sync<kBarLoader, kLoaderThreads>();
}
SGL_DEVICE float row_max(const float (&d)[16][4], int u) {
 const int c0 = 2 * u;
 const int c1 = c0 + 1;
 float r[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) {
  r[i] = fmaxf(fmaxf(d[i][c0], d[i][c1]), fmaxf(d[i + 8][c0], d[i + 8][c1]));
 }
#pragma unroll
 for (int s = 4; s >= 1; s >>= 1) {
#pragma unroll
  for (int i = 0; i < s; ++i) {
   r[i] = fmaxf(r[i], r[i + s]);
  }
 }
 return r[0];
}
SGL_DEVICE void store_vt(uint32_t addr, const uint32_t (&f)[4]) {
 const uint32_t x[4] = {
   prmt(f[0], f[1], kPrmtEvenBytes),
   prmt(f[0], f[1], kPrmtOddBytes),
   prmt(f[2], f[3], kPrmtEvenBytes),
   prmt(f[2], f[3], kPrmtOddBytes),
 };
 stmatrix_x4(addr, x);
}
SGL_DEVICE void copy_frag(uint32_t (&dst)[4], const uint32_t (&src)[4]) {
 dst[0] = src[0];
 dst[1] = src[1];
 dst[2] = src[2];
 dst[3] = src[3];
}
struct Segment {
 int b, seq, key_begin, key_end, n_tiles, slot;
};
struct Cursor {
 int seg, job_base, n_seg_tiles;
};
struct VerifyCta {
 VerifyParams args;
 int tid;
 int lane;
 int warp;
 int wg;
 int q_len;
 CtaPlan plan;
 int first_seg;
 Segment seg0;
 int n_jobs;
 uint32_t smem_base;
 uint8_t* smem;
 Cursor cursor;
 Gather loader;
 uint32_t full_bar;
 uint32_t empty_bar;
 uint32_t loaded_bar;
 bool prefill_early;
 SGL_DEVICE explicit VerifyCta(const VerifyParams& params) : args(params) {}
 SGL_DEVICE Segment segment(int seg) const {
  const int seq = __shfl_sync(~0u, plan.seq, seg);
  const int key_begin = __shfl_sync(~0u, plan.first_tile_index, seg) * kTileKeys;
  const int n_tiles = __shfl_sync(~0u, plan.n_seg_tiles, seg);
  return Segment{
    seg, seq, key_begin, min(key_begin + n_tiles * kTileKeys, seq + q_len), n_tiles, (int)blockIdx.x + seg};
 }
 SGL_DEVICE Cursor find_cursor(int k) const {
  const int seg = 31 - __clz(
               static_cast<int>(__ballot_sync(
                 ~0u, static_cast<int>(plan.n_seg_tiles > 0 && plan.job_base <= k))));
  return Cursor{
    seg,
    __shfl_sync(~0u, plan.job_base, seg),
    __shfl_sync(~0u, plan.n_seg_tiles, seg),
  };
 }
 SGL_DEVICE Gather make_loader(const Cursor& cur) const {
  const Segment s = segment(cur.seg);
  return make_gather<kStages, kTileKeys, kLoaderThreads>(
    args, s.b, s.key_begin, s.key_end, s.n_tiles, smem_base + kRingOffset, smem + kRingOffset, cur.job_base);
 }
 SGL_DEVICE void advance_cursor(int k) {
  if (k >= cursor.job_base + cursor.n_seg_tiles) {
   cursor = find_cursor(k);
   loader = make_loader(cursor);
  }
 }
 SGL_DEVICE void issue_page_index(int k) const {
  if (k < cursor.job_base + cursor.n_seg_tiles) {
   loader.copy_pages(k - cursor.job_base);
  } else if (k < n_jobs) {
   const Cursor cur = find_cursor(k);
   make_loader(cur).copy_pages(k - cur.job_base);
  }
 }
 SGL_DEVICE void signal_full(int k) const {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(loaded_bar + 8 * (k % kStages))
         : "memory");
 }
 SGL_DEVICE void load_query_chunk(int b, int row, int chunk) const {
  const int query = row >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(
    args.q_scratch +
    ((size_t)(b * q_len + query) * kNumQHeads + static_cast<size_t>((chunk >> 2) * 8) +
     (row & (kRowsPerSwizzle - 1))) *
      kHeadDim +
    ((chunk & 3) * 16));
  *reinterpret_cast<uint4*>(smem + kQOffset + swizzle_offset(row, chunk * kChunkBytes)) =
    query < q_len ? *src : make_uint4(0u, 0u, 0u, 0u);
 }
 SGL_DEVICE void prefill_ring() {
  loader_sync();
#pragma unroll
  for (int k = 0; k < kStages - 1; ++k) {
   issue_page_index(k);
  }
  cp_async_commit();
  cp_async_wait_all();
  loader_sync();
  int ring_pages[kStages - 1][Gather::kPasses];
#pragma unroll
  for (int k = 0; k < kStages - 1; ++k) {
   loader.load_pages(k - cursor.job_base, ring_pages[k]);
  }
  loader_sync();
#pragma unroll
  for (int u = 0; u < kStages - 1; ++u) {
   issue_page_index(kStages - 1 + u);
  }
  cp_async_commit();
#pragma unroll
  for (int k = 0; k < kStages - 1; ++k) {
   if (k < n_jobs) {
    advance_cursor(k);
    loader.copy_kv(k - cursor.job_base, ring_pages[k]);
    signal_full(k);
   }
   if (k > 0) {
    cp_async_commit();
   }
  }
 }
 SGL_DEVICE bool setup() {
  tid = static_cast<int>(threadIdx.x);
  lane = tid & kLastLane;
  warp = tid >> kLog2WarpSize;
  wg = warp >> 2;
  q_len = args.q_len;
  plan = plan_cta<kTileKeys>(args, blockIdx.x);
  if (plan.n_jobs == 0) {
   return false;
  }
  first_seg = __ffs(static_cast<int>(plan.mask)) - 1;
  seg0 = segment(first_seg);
  n_jobs = plan.n_jobs;
  const uint32_t raw = (uint32_t)__cvta_generic_to_shared(dynamic_smem);
  smem_base = (raw + (kSmemAlign - 1)) & ~(kSmemAlign - 1);
  smem = reinterpret_cast<uint8_t*>(dynamic_smem) + (smem_base - raw);
  cursor = Cursor{first_seg, 0, seg0.n_tiles};
  loader = make_loader(cursor);
  full_bar = smem_base + kBarrierOffset;
  empty_bar = full_bar + 8 * kStages;
  loaded_bar = empty_bar + 8 * kStages;
  if (tid == 0) {
#pragma unroll
   for (int j = 0; j < kStages; ++j) {
    mbar_init(full_bar + 8 * j, kLoaderThreads);
    mbar_init(empty_bar + 8 * j, kConsumerThreads);
    mbar_init(loaded_bar + 8 * j, kLoaderThreads);
   }
  }
  prefill_early = n_jobs == seg0.n_tiles && seg0.key_end <= seg0.seq;
  if (prefill_early && wg == 0) {
   prefill_ring();
  }
  PDLWaitPrimary<true>();
  if (tid < kOnesBytes / 4) {
   reinterpret_cast<uint32_t*>(smem + kOnesOffset)[tid] = kE4m3x4One;
  }
  for (int c = tid; c < kQChunks; c += kThreads) {
   load_query_chunk(seg0.b, c >> 3, c & 7);
  }
  proxy_async_shared();
  __syncthreads();
  return true;
 }
 SGL_DEVICE void load_kv() {
  if (!prefill_early) {
   prefill_ring();
  }
  setmaxnreg_dec<kProducerRegs + 8>();
  for (int j = 0; j < n_jobs; ++j) {
   loader_sync();
   issue_page_index(j + 2 * kStages - 2);
   cp_async_wait<kStages - 2, true>();
   if (j > 0) {
    mbar_wait_spin(empty_bar + 8 * ((j - 1) % kStages), ((j - 1) / kStages) & 1);
   }
   loader_sync();
   if (j + kStages - 1 < n_jobs) {
    int pages[Gather::kPasses];
    advance_cursor(j + kStages - 1);
    loader.load_pages(j + kStages - 1 - cursor.job_base, pages);
    loader.copy_kv(j + kStages - 1 - cursor.job_base, pages);
    signal_full(j + kStages - 1);
   }
   cp_async_commit();
  }
  cp_async_wait_all();
 }
 SGL_DEVICE void transpose_v() const {
  setmaxnreg_dec<kProducerRegs - 8>();
  const int v_block = warp & 3;
  const int mat = lane >> 3;
  const int mat_row = lane & 7;
  const int vt_row = 32 * v_block + 16 * (mat >> 1) + 2 * mat_row + (mat & 1);
  const uint32_t vt_store = smem_base + kVtOffset + vt_row * 64;
  const uint32_t vld0 = smem_base + kRingOffset + kTileKeys * kRowBytes +
             swizzle_offset(mat_row + 8 * (mat & 1), 32 * v_block + 16 * (mat >> 1));
  const uint32_t vld1 = smem_base + kRingOffset + kTileKeys * kRowBytes +
             swizzle_offset(16 + mat_row + 8 * (mat & 1), 32 * v_block + 16 * (mat >> 1));
  const uint32_t sw0_0 = ((0 ^ (vt_row >> 1)) & 3) << 4;
  const uint32_t sw0_1 = sw0_0 ^ 32;
  const uint32_t sw1_0 = ((1 ^ (vt_row >> 1)) & 3) << 4;
  const uint32_t sw1_1 = sw1_0 ^ 32;
  for (int j = 0; j < n_jobs; ++j) {
   const int stage = j % kStages;
   mbar_wait_spin(loaded_bar + 8 * stage, (j / kStages) & 1);
   if (j >= 2) {
    mbar_wait_spin(empty_bar + 8 * ((j - 2) % kStages), ((j - 2) / kStages) & 1);
   }
   const uint32_t src0 = vld0 + stage * kStageBytes;
   const uint32_t src1 = vld1 + stage * kStageBytes;
   const uint32_t dst0 = vt_store + stage * kVtStageBytes;
   uint32_t frag0[4], frag1[4];
   ldmatrix_x4_trans(src0, frag0);
   ldmatrix_x4_trans(src0 + kTransposeStepBytes, frag1);
#pragma unroll
   for (int step = 0; step < 4 * kTileHalves; ++step) {
    uint32_t frag_next[4];
    const int next = step + 2;
    if (next < 4 * kTileHalves) {
     const uint32_t next_src = next < 2 * kTileHalves ? src0 : src1;
     ldmatrix_x4_trans(next_src + (next & (2 * kTileHalves - 1)) * kTransposeStepBytes, frag_next);
    }
    const int h = step >> 2;
    store_vt(
      dst0 + ((step >> 1) & 1) * kVtHalfBytes + ((step & 1) ? (h ? sw1_1 : sw0_1) : (h ? sw1_0 : sw0_0)),
      (step & 1) ? frag1 : frag0);
    if (next < 4 * kTileHalves) {
     copy_frag((step & 1) ? frag1 : frag0, frag_next);
    }
   }
   proxy_async_shared();
   mbar_arrive1(full_bar + 8 * stage);
  }
 }
 SGL_DEVICE void
 mask_scores(float (&scores)[kTileKeys / 8][4], const Segment& s, int tile_key0, const int (&last_key)[2]) const {
  const int lane_in_group = lane & 3;
#pragma unroll
  for (int n = 0; n < kTileKeys / 8; ++n) {
#pragma unroll
   for (int e = 0; e < 4; ++e) {
    const int key = tile_key0 + 8 * n + 2 * lane_in_group + (e & 1);
    const int u = e >> 1;
    scores[n][e] = (key < s.key_end && key <= last_key[u]) ? scores[n][e] : neg_inf();
   }
  }
 }
 SGL_DEVICE void
 store_partial(int slot, const float (&o)[8][4], const float (&l_ones)[1][4], const float (&m_run)[2]) const {
  const int group_id = lane >> 2;
  const int lane_in_group = lane & 3;
  const int kv_half = (wg - kProducerGroups) & 1;
  const int warp_q = warp & 3;
  const float p_scale = args.p_scale;
  const float v_out_scale = 1.f / p_scale;
  const size_t part_base = (size_t)slot * q_len * kNumQHeads;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
   const float lsum = l_ones[0][(2 * u)] / p_scale;
   const int query = 2 * warp_q + u;
   if (query >= q_len) {
    continue;
   }
   const float m_scale = m_run[u] == neg_inf() ? 0.f : ex2_approx(fminf(m_run[u], kExp2Max));
   const float o_scale = m_scale * v_out_scale;
   const size_t part_row =
     part_base + static_cast<size_t>(query * kNumQHeads) + static_cast<size_t>(kv_half * 8) + group_id;
#pragma unroll
   for (int n = 0; n < 8; ++n) {
    *reinterpret_cast<float2*>(args.o_part + part_row * kHeadDim + (8 * n) + (2 * lane_in_group)) =
      make_float2(o[n][(2 * u)] * o_scale, o[n][2 * u + 1] * o_scale);
   }
   if (lane_in_group == 0) {
    args.l_part[part_row] = lsum * m_scale;
   }
  }
 }
 SGL_DEVICE void consume() const {
  setmaxnreg_inc<kConsumerRegs>();
  const int consumer = wg - kProducerGroups;
  const int kv_half = consumer & 1;
  const int warp_q = warp & 3;
  const float score_scale = args.scale_log2;
  const float p_scale = args.p_scale;
  const float p_bias = log2f(p_scale);
  const uint32_t q_desc0 = desc_lo(smem_base + kQOffset + kv_half * 64);
  const uint32_t q_desc1 = desc_lo(smem_base + kQOffset + kv_half * 64 + 32);
  float o[8][4];
  float m_run[2];
  float l_ones[1][4];
  float scores[kTileKeys / 8][4];
  float rescale[2] = {1.f, 1.f};
  uint32_t p_frag[kKSteps][4];
  const uint32_t k_desc_base = desc_lo(smem_base + kRingOffset + kv_half * 64);
  const uint32_t v_desc_base = desc_lo(smem_base + kVtOffset + kv_half * 4096);
  const uint32_t ones_desc = desc_lo(smem_base + kOnesOffset);
  bool first_exp = true;
  const auto rescale_pack = [&] {
   const bool handoff = first_exp;
   first_exp = false;
   if (handoff && kv_half == 1) {
    bar_sync<256>(kBarExp);
   }
   reg_fence(scores);
   if (__any_sync(~0u, rescale[0] != 1.f || rescale[1] != 1.f)) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
     for (int e = 0; e < 4; ++e) {
      o[n][e] *= rescale[e >> 1];
     }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
     l_ones[0][e] *= rescale[e >> 1];
    }
   }
#pragma unroll
   for (int k = 0; k < kKSteps; ++k) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
     const float (&p0)[4] = scores[4 * k + 2 * (q >> 1)];
     const float (&p1)[4] = scores[4 * k + 2 * (q >> 1) + 1];
     const int col = 2 * (q & 1);
     p_frag[k][q] = p_fp8(p0[col], p0[col + 1], p1[col], p1[col + 1]);
    }
   }
   if (handoff && kv_half == 0) {
    bar_arrive<256>(kBarExp);
   }
  };
  const auto issue_pv = [&](int job) {
   const uint32_t v_tile_desc = v_desc_base + (uint32_t)((((unsigned)job % kStages) * kVtStageBytes) >> 4);
#pragma unroll
   for (int k = 0; k < kKSteps; ++k) {
    wgmma_m64n64k32_e4m3_rs(o, p_frag[k], desc_pack(v_tile_desc + (k >> 1) * 512 + (k & 1) * 2, kDescHi64B));
   }
#pragma unroll
   for (int k = 0; k < kKSteps; ++k) {
    wgmma_m64n8k32_e4m3_rs(l_ones, p_frag[k], desc_pack(ones_desc, kDescHiOnes));
   }
   wg_commit();
  };
  int job_base = 0;
  for (int seg = first_seg;;) {
   const Segment cur_seg = segment(seg);
   if (job_base > 0) {
    for (int u = tid - kProducerThreads - 128 * consumer; u < 256; u += 128) {
     load_query_chunk(cur_seg.b, u >> 2, 4 * kv_half + (u & 3));
    }
    proxy_async_shared();
    bar_sync<128>(kBarConsumer + consumer);
   }
   int last_key[2];
#pragma unroll
   for (int u = 0; u < 2; ++u) {
    const int query = 2 * warp_q + u;
    last_key[u] = query < q_len ? cur_seg.seq + query : -1;
   }
   int full_end = cur_seg.key_end;
#pragma unroll
   for (int u = 0; u < 2; ++u) {
    if (last_key[u] >= 0) {
     full_end = min(full_end, last_key[u] + 1);
    }
   }
#pragma unroll
   for (int u = 0; u < 2; ++u) {
    m_run[u] = neg_inf();
    rescale[u] = 1.f;
   }
#pragma unroll
   for (int e = 0; e < 4; ++e) {
    l_ones[0][e] = 0.f;
   }
#pragma unroll
   for (int n = 0; n < 8; ++n) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
     o[n][e] = 0.f;
    }
   }
   int last_job = job_base;
   for (int i = 0; i < cur_seg.n_tiles; ++i) {
    const int j = job_base + i;
    const int stage = (int)((unsigned)j % kStages);
    const uint32_t phase = ((unsigned)j / kStages) & 1;
    last_job = j;
    if (i > 0) {
     wg_wait<0>();
     reg_fence(o);
     reg_fence(l_ones);
     rescale_pack();
    }
    mbar_wait_spin(loaded_bar + 8 * stage, static_cast<int>(phase));
    reg_fence(scores);
    reg_fence(o);
    reg_fence(l_ones);
    wg_fence();
    const uint32_t k_tile_desc = k_desc_base + (uint32_t)((stage * kStageBytes) >> 4);
    wgmma_m64n128k32_e4m3_ss(scores, desc_pack(q_desc0, kDescHi128B), desc_pack(k_tile_desc, kDescHi128B), 0);
    wgmma_m64n128k32_e4m3_ss(scores, desc_pack(q_desc1, kDescHi128B), desc_pack(k_tile_desc + 2, kDescHi128B), 1);
    wg_commit();
    if (i > 0) {
     issue_pv(j - 1);
     wg_wait<1>();
    } else {
     wg_wait<0>();
    }
    float row_tile_max[2];
    reg_fence(scores);
    const int tile_key0 = cur_seg.key_begin + i * kTileKeys;
    if (tile_key0 + kTileKeys > full_end) {
     mask_scores(scores, cur_seg, tile_key0, last_key);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
     row_tile_max[u] = row_max(scores, u);
    }
    mbar_wait_spin(full_bar + 8 * stage, static_cast<int>(phase));
    mbar_arrive1(empty_bar + 8 * stage);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
     const float m_cand = fmaxf(m_run[u], quad_max(row_tile_max[u]) * score_scale);
     const float m_next = m_cand > m_run[u] + kRescaleThreshold ? m_cand : m_run[u];
     const float m_base = m_next == neg_inf() ? 0.f : m_next;
     rescale[u] = (i == 0) ? 1.f : ex2_approx(m_run[u] - m_base);
     m_run[u] = m_next;
     const int c0 = 2 * u;
     const int c1 = c0 + 1;
#pragma unroll
     for (int n = 0; n < kTileKeys / 8; ++n) {
      scores[n][c0] = fmaf(scores[n][c0], score_scale, p_bias - m_base);
      scores[n][c1] = fmaf(scores[n][c1], score_scale, p_bias - m_base);
     }
    }
   }
   job_base += cur_seg.n_tiles;
   const int next_seg = next_segment(plan.mask, seg);
   if (next_seg < 0) {
    PDLTriggerSecondary<true>();
   }
   if (cur_seg.n_tiles > 0) {
    wg_wait<0>();
    reg_fence(o);
    reg_fence(l_ones);
    rescale_pack();
    reg_fence(o);
    reg_fence(l_ones);
    wg_fence();
    issue_pv(last_job);
   }
   wg_wait<0>();
   reg_fence(o);
   reg_fence(l_ones);
   store_partial(cur_seg.slot, o, l_ones, m_run);
   if (next_seg < 0) {
    break;
   }
   seg = next_seg;
  }
 }
};
__global__ void __launch_bounds__(kThreads, 1) attn_verify_warp_specialized(VerifyParams args) {
 VerifyCta cta(args);
 if (!cta.setup()) {
  return;
 }
 if (cta.wg == 0) {
  cta.load_kv();
  return;
 }
 if (cta.wg < kProducerGroups) {
  cta.transpose_v();
  return;
 }
 cta.consume();
}
}
}
