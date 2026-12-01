#pragma once
#include "attn_fused_common.cuh"
namespace muse_attn_fused {
namespace decode {
template <int L, Mode MODE>
struct SplitKvSegment {
 using Launch = SplitKvLaunch<L, MODE>;
 using Storage = typename Launch::Storage;
 static constexpr bool kOneTile = Launch::kOneTile;
 static constexpr bool kSpeculative = Launch::kSpeculative;
 static constexpr bool kHeadSplit = Launch::kHeadSplit;
 static constexpr bool kTwoWarpgroups = Launch::kTwoWarpgroups;
 static constexpr int kStages = Launch::kStages;
 static constexpr int kIndexSlots = Launch::kIndexSlots;
 static constexpr int kPairThreads = 256;
 static constexpr int kRowsPerPass = kPairThreads / 8;
 static constexpr int kHeadThreads = kHeadSplit ? kPairThreads / 2 : kPairThreads;
 static constexpr int kIndexDepth = kIndexSlots > 4 ? kIndexSlots - 1 : kStages - 1;
 static constexpr int kIndexPrologue = kOneTile ? 1 : kIndexDepth;
 static constexpr int kIndexLookahead = kIndexSlots > 4 ? kIndexSlots - 1 : 2 * kStages - 2;
 static constexpr int kQueryValues = 16;
 static constexpr int kQueryPasses = L * kNumQHeads / kRowsPerPass / 2;
 static constexpr int kRowsPerThread = 2;
 static constexpr int kPagesPerThread = kTileKeys / kRowsPerPass;
 const Params& p;
 Storage& smem;
 int tid;
 int b;
 int pair;
 int start;
 int end;
 int seq;
 int slot;
 int head_half;
 int q_chunk;
 int ntiles;
 const int* page_row;
 int index_tid;
 int index_base;
 bool has_new;
 int lane;
 int warp;
 int group_id;
 int lane_in_group;
 int kv_chunk;
 int copy_chunk;
 int copy_row;
 const uint8_t* k_col_src;
 const uint8_t* v_col_src;
 uint32_t stage_offset;
 int kv_head;
 int warp_slice;
 float o[8][4];
 float m_row[kRowsPerThread];
 float l_row[kRowsPerThread];
 int unmasked_lo;
 int unmasked_hi;
 SGL_DEVICE SplitKvSegment(
   const Params& p_arg,
   Storage& smem_arg,
   int tid_arg,
   int b_arg,
   int pair_arg,
   int start_arg,
   int end_arg,
   int seq_arg,
   int slot_arg)
   : p(p_arg),
    smem(smem_arg),
    tid(tid_arg),
    b(b_arg),
    pair(pair_arg),
    start(start_arg),
    end(end_arg),
    seq(seq_arg),
    slot(slot_arg) {}
 SGL_DEVICE void run() {
  issue_loads();
  load_first_tiles();
  rope_tables();
  wait_first_tiles();
  quantize_queries();
  append_new_kv();
  init_accumulators();
  mainloop_wgmma();
  store_partial_wgmma();
 }
 SGL_DEVICE void issue_page_index(int tile) {
  if (index_tid < kTileKeys && tile < ntiles) {
   const int pos = start + tile * kTileKeys + index_tid;
   if (pos < end && pos < seq) {
    cp_async_ca_4(
      smem_u32(&smem.tile_pages[index_base + (tile & (kIndexSlots - 1)) * kTileKeys + index_tid]),
      page_row + pos);
   }
  }
 }
 SGL_DEVICE void issue_kv(int tile, int stage, bool with_new) {
  if constexpr (kSpeculative && kOneTile) {
   const uint32_t k_stage = smem_u32(smem.k + stage * kStageBytes) + stage_offset;
   const uint32_t v_stage = smem_u32(smem.v + stage * kStageBytes) + stage_offset;
   uint32_t page_ids[kPagesPerThread];
#pragma unroll
   for (int k = 0; k < kPagesPerThread; ++k) {
    const int r = copy_row + kRowsPerPass * k;
    const int pos = start + tile * kTileKeys + r;
    page_ids[k] = (pos < end && pos < seq) ? smem.tile_pages[r] : 0;
   }
#pragma unroll
   for (int k = 0; k < kPagesPerThread; ++k) {
    const int r = copy_row + kRowsPerPass * k;
    const int pos = start + tile * kTileKeys + r;
    const bool cached = pos < end && pos < seq;
    const uint32_t off = cached ? (valid_page(page_ids[k]) * kRowBytes) : 0u;
    cp_async_cg_16_zfill_if(k_stage + k * (kRowsPerPass * kRowBytes), k_col_src + off, cached ? 16 : 0, true);
    cp_async_cg_16_zfill_if(v_stage + k * (kRowsPerPass * kRowBytes), v_col_src + off, cached ? 16 : 0, true);
   }
   return;
  }
  const int* slot_pages = &smem.tile_pages[index_base + (tile & (kIndexSlots - 1)) * kTileKeys];
  bool copied_new = false;
  if (start + tile * kTileKeys + kTileKeys <= min(end, seq)) {
   const uint32_t k_stage = smem_u32(smem.k + stage * kStageBytes) + stage_offset;
   const uint32_t v_stage = smem_u32(smem.v + stage * kStageBytes) + stage_offset;
   const uint32_t slot_addr = smem_u32(slot_pages) + copy_row * 4;
   uint32_t page_ids[kPagesPerThread];
#pragma unroll
   for (int k = 0; k < kPagesPerThread; ++k) {
    page_ids[k] = lds_b32(slot_addr + k * (kRowsPerPass * 4));
   }
#pragma unroll
   for (int k = 0; k < kPagesPerThread; ++k) {
    const uint32_t off = valid_page(page_ids[k]) * kRowBytes;
    cp_async_cg_16(k_stage + k * (kRowsPerPass * kRowBytes), k_col_src + off);
    cp_async_cg_16(v_stage + k * (kRowsPerPass * kRowBytes), v_col_src + off);
   }
   return;
  }
#pragma unroll
  for (int k = 0; k < kPagesPerThread; ++k) {
   const int r = copy_row + kRowsPerPass * k;
   const int pos = start + tile * kTileKeys + r;
   const int swizzle = (copy_chunk ^ (r & 7)) << 4;
   uint8_t* k_dst = smem.k + stage * kStageBytes + r * kRowBytes + swizzle;
   uint8_t* v_dst = smem.v + stage * kStageBytes + r * kRowBytes + swizzle;
   if (pos < end && pos < seq) {
    const int64_t row = valid_page((uint32_t)slot_pages[r]);
    cp_async_cg_16(smem_u32(k_dst), cache_row(p.k_cache, row, pair * kRowBytes + copy_chunk * kChunkBytes));
    cp_async_cg_16(smem_u32(v_dst), cache_row(p.v_cache, row, pair * kRowBytes + copy_chunk * kChunkBytes));
   } else if (pos < end) {
    if (with_new) {
     *reinterpret_cast<uint4*>(k_dst) =
       *reinterpret_cast<const uint4*>(smem.new_k_fp8 + (pos - seq) * kRowBytes + copy_chunk * kChunkBytes);
     *reinterpret_cast<uint4*>(v_dst) =
       *reinterpret_cast<const uint4*>(smem.new_v_fp8 + (pos - seq) * kRowBytes + copy_chunk * kChunkBytes);
     copied_new = true;
    }
   } else {
    *reinterpret_cast<uint4*>(k_dst) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(v_dst) = make_uint4(0, 0, 0, 0);
   }
  }
  if (copied_new) {
   proxy_async_shared();
  }
 }
 SGL_DEVICE void issue_loads() {
  head_half = static_cast<int>(blockIdx.z & 1);
  q_chunk = kHeadSplit ? ((tid & (kHalfRowChunks - 1)) | (head_half << kLog2HalfRowChunks) |
              ((tid >> kLog2HalfRowChunks) << kLog2QChunksPerRow))
             : tid;
  ntiles = kOneTile ? 1 : ((end - start + kTileKeys - 1) >> kLog2TileKeys);
  page_row = p.page_table + (size_t)b * p.page_stride;
  index_tid = kTwoWarpgroups ? (tid & (kWarpgroupThreads - 1)) : tid;
  index_base = kTwoWarpgroups ? (tid >> kLog2WarpgroupThreads) * kIndexSlots * kTileKeys : 0;
  has_new = end > seq;
#pragma unroll
  for (int tile = 0; tile < kIndexPrologue; ++tile) {
   issue_page_index(tile);
  }
  cp_async_commit();
  {
   const __nv_bfloat16* qsrc = p.qkv + (size_t)(b * L + (q_chunk >> kLog2QChunksPerRow)) * p.qkv_stride +
                 (pair * kNumQHeads * kHeadDim) +
                 static_cast<ptrdiff_t>((q_chunk & (kQChunksPerRow - 1)) * 8);
   const uint32_t qdst = smem_u32(smem.q_bf16) + q_chunk * 16;
#pragma unroll
   for (int k = 0; k < L * 128 / kPairThreads; ++k) {
    cp_async_ca_16(qdst + k * kPairThreads * 16, qsrc + (size_t)k * (kPairThreads / 128) * p.qkv_stride);
   }
  }
  lane = tid & kLastLane;
  warp = tid >> kLog2WarpSize;
  group_id = lane >> 2;
  lane_in_group = lane & 3;
  kv_chunk = tid & (kChunksPerRow - 1);
  copy_chunk = [&] {
   if constexpr (kHeadSplit) {
    return (head_half << 2) | (tid & 3);
   } else if constexpr (kTwoWarpgroups) {
    return ((tid >> kLog2WarpgroupThreads) << 2) | (tid & 3);
   } else {
    return tid & (kChunksPerRow - 1);
   }
  }();
  copy_row = (kHeadSplit || kTwoWarpgroups) ? ((tid & (kWarpgroupThreads - 1)) >> 2) : (tid >> 3);
  const uint32_t kv_col = (uint32_t)(pair * kRowBytes + copy_chunk * kChunkBytes);
  k_col_src = p.k_cache + kv_col;
  v_col_src = p.v_cache + kv_col;
  stage_offset = (uint32_t)(copy_row * kRowBytes + ((copy_chunk ^ (copy_row & (kRowsPerSwizzle - 1))) << 4));
  if (has_new) {
   strided_for<L * 4 * 8, kPairThreads>(
     kHeadSplit ? ((tid & 7) | (head_half << 3) | ((tid >> 3) << 4)) : tid, [&](int e) {
      const int kind = e >> 7;
      const int token = (e >> 4) & (L - 1);
      const int col =
        (kind == 0 ? kNumQHeads : kVHeadOffset) * kHeadDim + pair * kNumKvHeads * kHeadDim + (e & 15) * 8;
      cp_async_ca_16(smem_u32(&smem.new_kv_bf16[e * 8]), p.qkv + (size_t)(b * L + token) * p.qkv_stride + col);
     });
  }
  if (has_new && tid >= kTidCacheLoc && tid < kTidCacheLoc + L) {
   cp_async_ca_8(smem_u32(&smem.new_slots[tid - kTidCacheLoc]), p.cache_loc + (b * L) + tid - kTidCacheLoc);
  }
  cp_async_commit();
 }
 SGL_DEVICE void mask_scores(float (&scores)[32], int tile_key0) const;
 SGL_DEVICE void rescale(float (&l_acc)[4], float alpha_lo, float alpha_hi);
 SGL_DEVICE void mainloop_wgmma();
 SGL_DEVICE void store_partial_wgmma();
 SGL_DEVICE void load_first_tiles() {
  cp_async_wait<1>();
  __syncthreads();
  if constexpr (kOneTile) {
   if (!has_new) {
    issue_kv(0, 0, false);
   } else {
    const int cached_end = min(end, seq);
    uint32_t page_ids[kPagesPerThread];
#pragma unroll
    for (int k = 0; k < kPagesPerThread; ++k) {
     page_ids[k] = lds_b32(smem_u32(&smem.tile_pages[index_base + copy_row + kRowsPerPass * k]));
    }
#pragma unroll
    for (int k = 0; k < kPagesPerThread; ++k) {
     const int key_pos = start + copy_row + kRowsPerPass * k;
     const bool cached = key_pos < cached_end;
     const uint32_t k_dst = smem_u32(smem.k) + stage_offset + k * (kRowsPerPass * kRowBytes);
     const uint32_t v_dst = smem_u32(smem.v) + stage_offset + k * (kRowsPerPass * kRowBytes);
     const uint64_t off = cached ? (uint64_t)valid_page(page_ids[k]) << kLog2RowBytes : 0;
     const bool issue = cached || key_pos >= end;
     cp_async_cg_16_zfill_if(k_dst, k_col_src + off, cached ? 16 : 0, issue);
     cp_async_cg_16_zfill_if(v_dst, v_col_src + off, cached ? 16 : 0, issue);
    }
   }
   cp_async_commit();
  } else {
#pragma unroll
   for (int k = 0; k < kStages - 1; ++k) {
    if (k < ntiles) {
     issue_kv(k, k, false);
    }
    if constexpr (kIndexSlots == 4) {
     issue_page_index(k + kStages - 1);
    }
    cp_async_commit();
   }
  }
 }
 SGL_DEVICE void rope_tables() {
  if (p.cos_sin != nullptr) {
   strided_for<L * kHeadDim / 2, kHeadThreads>(tid, [&](int e) {
    const int token = e >> 5;
    const int dim = e & 31;
    const float* row = p.cos_sin + __ldg(p.positions + b * L + token) * kHeadDim;
    smem.rope_cos[e] = __ldg(row + dim);
    smem.rope_sin[e] = __ldg(row + 32 + dim);
   });
  }
 }
 SGL_DEVICE void wait_first_tiles() {
  cp_async_wait<kOneTile ? 1 : kStages - 1>();
  __syncthreads();
 }
 SGL_DEVICE int query_row(int pass) const {
  return (2 * (warp & 3) + pass) * 16 + (kHeadSplit ? head_half : (warp >> 2)) * 8 + (lane >> 2);
 }
 template <int N>
 SGL_DEVICE void unpack_bf16(const __nv_bfloat16* src, float (&x)[N]) const {
  const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(src);
#pragma unroll
  for (int e = 0; e < N / 2; ++e) {
   const float2 f = __bfloat1622float2(pairs[e]);
   x[2 * e] = f.x;
   x[2 * e + 1] = f.y;
  }
 }
 template <int N>
 SGL_DEVICE void norm_rope_bf16(float (&x)[N], float sumsq, int token, int rope_col, bool live) const {
  const float rstd = rsqrtf(sumsq * kInvHeadDim + p.eps);
#pragma unroll
  for (int e = 0; e < N; ++e) {
   x[e] = bf16_rt(x[e] * rstd);
  }
  if (p.cos_sin != nullptr && live) {
#pragma unroll
   for (int e = 0; e < N / 2; ++e) {
    rope_rotate(x[2 * e], x[2 * e + 1], smem.rope_cos[token * 32 + rope_col + e],
          smem.rope_sin[token * 32 + rope_col + e]);
   }
  }
#pragma unroll
  for (int e = 0; e < N; ++e) {
   x[e] = bf16_rt(x[e]);
  }
 }
 SGL_DEVICE void quantize_queries() {
  float q_vals[kQueryPasses][kQueryValues];
  float q_sumsq[kQueryPasses];
  const int q_col = (lane & 3) * kQueryValues;
#pragma unroll
  for (int pass = 0; pass < kQueryPasses; ++pass) {
   unpack_bf16(&smem.q_bf16[query_row(pass) * kHeadDim + q_col], q_vals[pass]);
   q_sumsq[pass] = 0.f;
#pragma unroll
   for (int e = 0; e < kQueryValues; ++e) {
    q_sumsq[pass] += q_vals[pass][e] * q_vals[pass][e];
   }
  }
#pragma unroll
  for (int o = 1; o < kHeadDim / kQueryValues; o <<= 1) {
#pragma unroll
   for (int pass = 0; pass < kQueryPasses; ++pass) {
    q_sumsq[pass] += __shfl_xor_sync(~0u, q_sumsq[pass], o);
   }
  }
#pragma unroll
  for (int pass = 0; pass < kQueryPasses; ++pass) {
   const int qrow = query_row(pass);
   const int token = qrow >> 4;
   const int head = qrow & 15;
   float* x = q_vals[pass];
   norm_rope_bf16(q_vals[pass], q_sumsq[pass], token, q_col / 2, true);
   const int q_kv_head = head >> 3;
   const int fp8_row = token * 8 + (head & 7);
   *reinterpret_cast<uint4*>(
     smem.q_fp8 + q_kv_head * kQHeadBytes + fp8_row * 64 + (((q_col / 16) ^ ((fp8_row >> 1) & 3)) << 4)) =
     make_uint4(cvt_e4m3x4(x), cvt_e4m3x4(x + 4), cvt_e4m3x4(x + 8), cvt_e4m3x4(x + 12));
  }
  proxy_async_shared();
 }
 SGL_DEVICE void append_new_kv() {
  if (has_new) {
   const int kv_row = kHeadSplit ? (((tid >> 3) << 1) | head_half) : (tid >> 3);
   const bool live = kv_row < L * 4;
   float x[8] = {};
   float k_sumsq = 0.f;
   if (live) {
    unpack_bf16(&smem.new_kv_bf16[kv_row * kHeadDim + kv_chunk * 8], x);
   }
#pragma unroll
   for (int e = 0; e < 8; ++e) {
    k_sumsq += x[e] * x[e];
   }
#pragma unroll
   for (int o = 1; o < 8; o <<= 1) {
    k_sumsq += __shfl_xor_sync(~0u, k_sumsq, o);
   }
   const int kind = kv_row / (2 * L);
   const int token = (kv_row % (2 * L)) >> 1;
   const int head = kv_row & 1;
   if (kind == 0) {
    norm_rope_bf16(x, k_sumsq, token, kv_chunk * 4, live);
   }
   uint2* cache_dst = nullptr;
   uint2 cache_val = make_uint2(0u, 0u);
   if (live) {
    const uint2 fp8_words = make_uint2(cvt_e4m3x4(x), cvt_e4m3x4(x + 4));
    *reinterpret_cast<uint2*>(
      (kind == 0 ? smem.new_k_fp8 : smem.new_v_fp8) + token * kRowBytes + head * kHeadDim + kv_chunk * 8) =
      fp8_words;
    const int pos = seq + token;
    if (pos >= start && pos < end) {
     if (smem.new_slots[token] != 0) {
      const int col = (2 * pair + head) * kHeadDim + kv_chunk * 8;
      cache_dst = reinterpret_cast<uint2*>(
        cache_row(kind == 0 ? p.k_cache : p.v_cache, smem.new_slots[token], col));
      cache_val = fp8_words;
     }
     const int key_tile = kOneTile ? 0 : ((pos - start) >> kLog2TileKeys);
     const int key_row = (pos - start) & (kTileKeys - 1);
     const int key_chunk = head * 4 + (kv_chunk >> 1);
     if (kOneTile || key_tile < kStages - 1) {
      const int swizzle = (key_chunk ^ (key_row & 7)) << 4;
      *reinterpret_cast<uint2*>(
        (kind == 0 ? smem.k : smem.v) + key_tile * kStageBytes + key_row * kRowBytes + swizzle +
        (kv_chunk & 1) * 8) = fp8_words;
     }
    }
   }
   proxy_async_shared();
   if (cache_dst != nullptr) {
    *cache_dst = cache_val;
   }
  }
 }
 SGL_DEVICE void init_accumulators() {
  kv_head = [&] {
   if constexpr (kHeadSplit) {
    return head_half;
   } else {
    return (warp & (kWarpsPerCta - 1)) >> 2;
   }
  }();
  warp_slice = warp & 3;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
   o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.f;
  }
#pragma unroll
  for (int r = 0; r < kRowsPerThread; ++r) {
   m_row[r] = -INFINITY;
   l_row[r] = 0.f;
  }
  unmasked_lo = p.window == 0 ? start : max(start, seq + (L - 1) - p.window + 1);
  unmasked_hi = __shfl_sync(~0u, min(end - 1, seq), 0);
 }
};
}
}
namespace muse_attn_fused {
namespace decode {
SGL_DEVICE void pack_p(const float* scores, float scale, float bias_lo, float bias_hi, uint32_t (&frag)[4]) {
#pragma unroll
 for (int h = 0; h < 2; ++h) {
  const float* n0 = scores + (8 * h);
  const float* n1 = n0 + 4;
  frag[(2 * h)] = p_fp8(
    fmaf(n0[0], scale, bias_lo),
    fmaf(n0[1], scale, bias_lo),
    fmaf(n1[0], scale, bias_lo),
    fmaf(n1[1], scale, bias_lo));
  frag[2 * h + 1] = p_fp8(
    fmaf(n0[2], scale, bias_hi),
    fmaf(n0[3], scale, bias_hi),
    fmaf(n1[2], scale, bias_hi),
    fmaf(n1[3], scale, bias_hi));
 }
}
template <int L, Mode MODE>
SGL_DEVICE void SplitKvSegment<L, MODE>::mask_scores(float (&scores)[32], int tile_key0) const {
#pragma unroll
 for (int q_half = 0; q_half < 2; ++q_half) {
  const int q_pos = seq + 2 * warp_slice + q_half;
  const int key_first = p.window != 0 ? max(start, q_pos - p.window + 1) : start;
  const int key_last = min(end - 1, q_pos);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
   for (int e = 0; e < 2; ++e) {
    const int pos = tile_key0 + 8 * nt + 2 * lane_in_group + e;
    if (pos < key_first || pos > key_last) {
     scores[4 * nt + 2 * q_half + e] = -INFINITY;
    }
   }
  }
 }
}
template <int L, Mode MODE>
SGL_DEVICE void SplitKvSegment<L, MODE>::rescale(float (&l_acc)[4], float alpha_lo, float alpha_hi) {
 reg_fence(o);
 reg_fence(l_acc);
#pragma unroll
 for (int t = 0; t < 8; ++t) {
  o[t][0] *= alpha_lo;
  o[t][1] *= alpha_lo;
  o[t][2] *= alpha_hi;
  o[t][3] *= alpha_hi;
 }
 l_acc[0] *= alpha_lo;
 l_acc[1] *= alpha_lo;
 l_acc[2] *= alpha_hi;
 l_acc[3] *= alpha_hi;
}
template <int L, Mode MODE>
SGL_DEVICE void SplitKvSegment<L, MODE>::mainloop_wgmma() {
 float m_ref[2] = {0.f, 0.f};
 const float score_scale = p.scale_log2;
 float l_acc[4] = {0.f, 0.f, 0.f, 0.f};
 bool first_tile = true;
 if constexpr (!kOneTile) {
  reg_fence(o);
  reg_fence(l_acc);
 }
 const int v_warp = warp & 3;
 const int v_group = lane >> 2;
 const uint32_t vsel0 = v_group >= 4 ? kPrmtOddBytes : kPrmtEvenBytes;
 const uint32_t vsel1 = v_group >= 4 ? kPrmtEvenBytes : kPrmtOddBytes;
 const int vkey = 16 * v_warp + 8 * ((lane >> 3) & 1) + (lane & 7);
 const uint32_t vld_off = vkey * kRowBytes + (((4 * kv_head + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
 const int st_row = lane & 7;
 const int st_mat = lane >> 3;
 const uint32_t vst_off =
   1024 * (st_mat >> 1) + 128 * st_row + 64 * ((st_mat & 1) ^ (st_row >> 2)) + ((v_warp ^ (st_row & 3)) << 4);
 uint32_t p_frag[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
 int read_stage = 0;
 int write_stage = kStages - 1;
 const uint32_t q_desc_lo = __shfl_sync(~0u, desc_lo(smem_u32(smem.q_fp8) + kv_head * kQHeadBytes), 0);
 const uint32_t k_desc_lo = __shfl_sync(~0u, desc_lo(smem_u32(smem.k) + kv_head * 64), 0);
 const uint64_t qdesc0 = ((uint64_t)kDescHi64B << 32) | q_desc_lo;
 const uint64_t qdesc1 = ((uint64_t)kDescHi64B << 32) | (q_desc_lo + 2u);
 const uint32_t v_smem = smem_u32(smem.v);
 uint32_t vt_cur = smem_u32(smem.vt_tiles + kv_head * kVtTileBytes);
 const uint32_t vt_flip =
   smem_u32(smem.vt_tiles + kv_head * kVtTileBytes) ^ smem_u32(smem.vt_tiles + (2 + kv_head) * kVtTileBytes);
 uint64_t vt_desc = desc_sw64(smem_u32(smem.vt_tiles + kv_head * kVtTileBytes));
 const uint64_t vt_desc_flip = vt_desc ^ desc_sw64(smem_u32(smem.vt_tiles + (2 + kv_head) * kVtTileBytes));
 {
  __syncthreads();
  const int wg_tid = tid & 127;
  *reinterpret_cast<uint2*>(
    smem.vt_tiles + ((wg_tid >> kLog2TileKeys) * 2 + kv_head) * kVtTileBytes + kVtBytes +
    (wg_tid & (kTileKeys - 1)) * 8) = make_uint2(kE4m3x4One, kE4m3x4One);
 }
 for (int i = 0; i < ntiles; ++i) {
  cp_async_wait<kOneTile ? 0 : kStages - 2>();
  if constexpr (kTwoWarpgroups) {
   warpgroup_sync(kv_head);
   if constexpr (kSpeculative) {
    wg_fence();
   }
  } else {
   __syncthreads();
  }
  if constexpr (!kOneTile) {
   if (i + kStages - 1 < ntiles) {
    issue_kv(i + kStages - 1, write_stage, true);
    issue_page_index(i + kIndexLookahead);
   }
   cp_async_commit();
  }
  const int stage = read_stage;
  const uint32_t v_src_stage = v_smem + stage * kStageBytes;
  uint32_t a[4];
  uint32_t b[4];
  float scores[32];
  if constexpr (!kTwoWarpgroups || !kSpeculative) {
   wg_fence();
  }
  {
   const uint32_t k_desc_addr = k_desc_lo + (uint32_t)(stage * (kStageBytes >> 4));
   const uint64_t k_desc0 = ((uint64_t)kDescHi128B << 32) | k_desc_addr;
   const uint64_t k_desc1 = ((uint64_t)kDescHi128B << 32) | (k_desc_addr + 2u);
   wgmma_m64n64k32_e4m3_ss(scores, qdesc0, k_desc0, 0);
   wgmma_m64n64k32_e4m3_ss(scores, qdesc1, k_desc1, 1);
  }
  wg_commit();
  ldmatrix_x4_trans<false>(v_src_stage + vld_off, a);
  ldmatrix_x4_trans<false>(v_src_stage + (vld_off ^ 32u), b);
  const uint32_t vt_dst = vt_cur + vst_off;
  stmatrix_x4(
    vt_dst, prmt(a[0], a[1], vsel0), prmt(a[0], a[1], vsel1), prmt(a[2], a[3], vsel0), prmt(a[2], a[3], vsel1));
  stmatrix_x4(
    vt_dst + 2048,
    prmt(b[0], b[1], vsel0),
    prmt(b[0], b[1], vsel1),
    prmt(b[2], b[3], vsel0),
    prmt(b[2], b[3], vsel1));
  wg_wait<0>();
  reg_fence(scores);
  const int tile_key0 = start + i * kTileKeys;
  if (tile_key0 < unmasked_lo || tile_key0 + kTileKeys - 1 > unmasked_hi) {
   mask_scores(scores, tile_key0);
  }
  float m_lo[2], m_hi[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
   m_lo[h] = fmaxf(scores[4 * h], scores[4 * h + 1]);
   m_hi[h] = fmaxf(scores[4 * h + 2], scores[4 * h + 3]);
#pragma unroll
   for (int nt = 2; nt < 8; nt += 2) {
    m_lo[h] = fmaxf(m_lo[h], fmaxf(scores[4 * (nt + h)], scores[4 * (nt + h) + 1]));
    m_hi[h] = fmaxf(m_hi[h], fmaxf(scores[4 * (nt + h) + 2], scores[4 * (nt + h) + 3]));
   }
  }
  float mlo = fmaxf(m_lo[0], m_lo[1]) * score_scale;
  float mhi = fmaxf(m_hi[0], m_hi[1]) * score_scale;
  float ref_lo;
  float ref_hi;
  if (kOneTile || first_tile) {
   mlo = quad_max(mlo);
   mhi = quad_max(mhi);
   ref_lo = mlo == -INFINITY ? 0.f : mlo;
   ref_hi = mhi == -INFINITY ? 0.f : mhi;
   m_ref[0] = ref_lo;
   m_ref[1] = ref_hi;
   first_tile = false;
  } else {
   ref_lo = m_ref[0];
   ref_hi = m_ref[1];
   if (__any_sync(
       ~0u,
       static_cast<int>(mlo > m_ref[0] + kRescaleThreshold || mhi > m_ref[1] + kRescaleThreshold)) != 0) {
    mlo = quad_max(mlo);
    mhi = quad_max(mhi);
    const float new_lo = fmaxf(mlo, m_ref[0]);
    const float new_hi = fmaxf(mhi, m_ref[1]);
    const float alpha_lo = ex2_approx(m_ref[0] - new_lo);
    const float alpha_hi = ex2_approx(m_ref[1] - new_hi);
    rescale(l_acc, alpha_lo, alpha_hi);
    m_ref[0] = ref_lo = new_lo;
    m_ref[1] = ref_hi = new_hi;
   }
  }
  const float bias_lo = kPLog2 - ref_lo;
  const float bias_hi = kPLog2 - ref_hi;
#pragma unroll
  for (int kstep = 0; kstep < 2; ++kstep) {
   pack_p(scores + (16 * kstep), score_scale, bias_lo, bias_hi, p_frag[kstep]);
   if (kstep == 0) {
    proxy_async_shared();
    warpgroup_sync(kv_head);
    if constexpr (!kOneTile) {
     reg_fence(o);
     reg_fence(l_acc);
    }
   }
#pragma unroll
   for (int e = 0; e < 4; ++e) {
    asm volatile("" : "+r"(p_frag[kstep][e]));
   }
   wg_fence();
   if constexpr (kOneTile) {
    wgmma_m64n72k32_e4m3_rs<true>(o, l_acc, p_frag[kstep], vt_desc + static_cast<uint64_t>(2 * kstep), kstep);
   } else {
    wgmma_m64n72k32_e4m3_rs<false>(o, l_acc, p_frag[kstep], vt_desc + static_cast<uint64_t>(2 * kstep));
   }
   wg_commit();
  }
  if (++read_stage == kStages) {
   read_stage = 0;
  }
  if (++write_stage == kStages) {
   write_stage = 0;
  }
  vt_cur ^= vt_flip;
  vt_desc ^= vt_desc_flip;
 }
 const bool no_tiles = !kOneTile && first_tile;
 m_row[0] = no_tiles ? 0.f : ex2_approx(fminf(m_ref[0], kExp2Max));
 m_row[1] = no_tiles ? 0.f : ex2_approx(fminf(m_ref[1], kExp2Max));
 PDLTriggerSecondary<true>();
 wg_wait<0>();
 reg_fence(o);
 reg_fence(l_acc);
 l_row[0] = kRowSumScale * l_acc[0];
 l_row[1] = kRowSumScale * l_acc[2];
}
template <int L, Mode MODE>
SGL_DEVICE void SplitKvSegment<L, MODE>::store_partial_wgmma() {
#pragma unroll
 for (int r = 0; r < kRowsPerThread; ++r) {
  const int query = 2 * warp_slice + r;
  const int head = kv_head * 8 + group_id;
  const size_t part_row = ((size_t)slot * p.batch + b) * (L * kNumQHeads) + query * kNumQHeads + head;
  const float lsum = quad_sum(l_row[r]);
  const float out_scale = m_row[r];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
   *reinterpret_cast<float2*>(p.o_part + part_row * kHeadDim + 8 * t + 2 * lane_in_group) =
     make_float2(o[t][2 * r] * out_scale, o[t][2 * r + 1] * out_scale);
  }
  if (lane_in_group == 0) {
   p.l_part[part_row] = lsum * out_scale;
  }
 }
}
template <int L, Mode MODE>
__global__ void __launch_bounds__(SplitKvLaunch<L, MODE>::kThreads, SplitKvLaunch<L, MODE>::kMinBlocks)
  attn_decode_split_kv(const __grid_constant__ Params p) {
 using Launch = SplitKvLaunch<L, MODE>;
 extern __shared__ __align__(1024) uint8_t smem_raw[];
 auto& smem = *reinterpret_cast<typename Launch::Storage*>(smem_raw);
 const int split = static_cast<int>(blockIdx.x);
 const int b = static_cast<int>(blockIdx.y);
 const int pair = Launch::kHeadSplit ? (blockIdx.z >> 1) : blockIdx.z;
 int seg_tid;
 asm volatile("mov.u32 %0, %%tid.x;" : "=r"(seg_tid));
 const KeyRange keys = key_range(__ldg(p.cache_seqlens + b), L, p.window);
 const int seq = keys.seq;
 const int chunk = Launch::kOneTile ? kTileKeys : split_chunk(keys.n_tiles, p.n_splits);
 int start = keys.key_lo + split * chunk;
 int end = min(seq + L, start + chunk);
 int slot = split;
 if constexpr (MODE == Mode::kTail) {
  if (split < p.n_splits - 1) {
   end = min(seq, end);
  } else {
   start = seq;
   end = seq + L;
   slot = tail_slot(keys, L);
  }
 } else if (p.balanced != 0 && keys.n_tiles >= p.n_splits) {
  start = keys.key_lo + ((split * keys.n_tiles) / p.n_splits) * kTileKeys;
  end = split < p.n_splits - 1 ? keys.key_lo + (((split + 1) * keys.n_tiles) / p.n_splits) * kTileKeys : seq + L;
 }
 if (start >= end) {
  return;
 }
 SplitKvSegment<L, MODE> segment(p, smem, seg_tid, b, pair, start, end, seq, slot);
 segment.run();
}
}
}
