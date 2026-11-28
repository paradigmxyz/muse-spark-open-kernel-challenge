// sm_90a FP8 verify attention (FA3 numerics): page-size-1 KV, head dim 64, GQA 8, <= 8 queries/request.
// Grid (pieces, KV-head pairs), 512 threads: warps 0-3 gather K/V of one request's key range, 4-11 are one consumer
// warpgroup per KV head (M = its 8 q heads x 8 tokens), 12-15 write V^T for P.V; a PDL combine merges split requests.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

namespace fp8_verify_sm90 {

using namespace device;

constexpr int kHeadDim = 64, kRows = 64, kHeads = 2, kTileN = 128, kRowAhead = 4, kStages = 4, kVtBufs = 2;
constexpr int kSlotBytes = kHeads * kHeadDim, kTileBytes = kTileN * kSlotBytes, kStageBytes = 2 * kTileBytes;
constexpr int kVtHeadBytes = kHeadDim * kTileN, kVtBytes = kHeads * kVtHeadBytes;

struct Params {
  const uint8_t *q, *k_cache, *v_cache;
  const int32_t *page_table, *cache_seqlens, *cu_seqlens_q;
  bf16_t* out;
  float* partial_o;
  float2* partial_ml;
  int64_t q_stride, k_stride, v_stride, pt_stride, out_stride;
  float scale_log2;
  int32_t batch_size, num_pieces, min_chunk, num_kv_heads, window_left;
  const bf16_t* gate;
  int64_t gate_stride;
  float gate_eps;
};

struct Piece {
  int32_t batch, q_begin, qlen, seqlen, n_begin, n_end, num_splits, first;
};

template <bool kWindow> SGL_DEVICE int32_t key_begin(const Params& p, int32_t b, int32_t seqlen) {
  if (!kWindow || p.window_left < 0) return 0;
  return max(0, seqlen - (p.cu_seqlens_q[b + 1] - p.cu_seqlens_q[b]) - p.window_left);
}

template <bool kWindow> SGL_DEVICE Piece locate_piece(const Params& p, int32_t piece, int32_t batch, int lane) {
  int32_t total = 0;
  for (int32_t b = lane; b < p.batch_size; b += 32) {
    const int32_t seqlen = max(p.cache_seqlens[b], 0);
    total += seqlen - key_begin<kWindow>(p, b, seqlen);
  }
  total = warp::reduce_sum(total);
  const int32_t quota = max(1, host::div_ceil(total, p.num_pieces - p.batch_size));
  Piece pc;
  pc.batch = -1;
  for (int32_t b0 = 0, base = 0; b0 < p.batch_size; b0 += 32) {
    const int32_t b = b0 + lane, seqlen = b < p.batch_size ? max(p.cache_seqlens[b], 0) : 0;
    const int32_t lo = b < p.batch_size ? key_begin<kWindow>(p, b, seqlen) : 0, len = seqlen - lo;
    const int32_t splits = b < p.batch_size ? min(1 + len / quota, max(1, len / p.min_chunk)) : 0;
    const int32_t incl = warp::inclusive_sum(splits);
    const int32_t first = base + incl - splits;
    const uint32_t hit = __ballot_sync(~0u, b < p.batch_size && (batch < 0 ? piece >= first && piece < first + splits : b == batch));
    if (hit != 0) {
      const int src = __ffs(hit) - 1;
      pc.batch = b0 + src;
      pc.first = __shfl_sync(~0u, first, src);
      pc.num_splits = __shfl_sync(~0u, splits, src);
      pc.seqlen = __shfl_sync(~0u, seqlen, src);
      const int32_t keys = __shfl_sync(~0u, len, src), first_key = pc.seqlen - keys;
      pc.q_begin = p.cu_seqlens_q[pc.batch];
      pc.qlen = p.cu_seqlens_q[pc.batch + 1] - pc.q_begin;
      const int64_t split = batch < 0 ? piece - pc.first : 0;
      pc.n_begin = first_key + static_cast<int32_t>(split * keys / pc.num_splits);
      pc.n_end = first_key + static_cast<int32_t>((split + 1) * keys / pc.num_splits);
      return pc;
    }
    base += __shfl_sync(~0u, incl, 31);
  }
  return pc;
}

#define VA_PTX(...) asm volatile(__VA_ARGS__ : "memory")

SGL_DEVICE float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE uint32_t pack_e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x3), "f"(x2));
  return lo | (static_cast<uint32_t>(hi) << 16);
}

template <int N> SGL_DEVICE void fence_operands(float (&d)[N]) {
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

SGL_DEVICE void fence_operands(uint32_t (&d)[4][4]) {
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(d[i / 4][i % 4])::"memory");
}

SGL_DEVICE uint64_t smem_desc(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (uint64_t{1} << 16) | (uint64_t{64} << 32) | (uint64_t{1} << 62); }

#define VA_F4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define VA_F16(i) VA_F4(i), VA_F4(i + 4), VA_F4(i + 8), VA_F4(i + 12)
#define VA_IN "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(static_cast<int>(acc))
#define VA_R8(i) "%" #i "0, %" #i "1, %" #i "2, %" #i "3, %" #i "4, %" #i "5, %" #i "6, %" #i "7, %" #i "8, %" #i "9, "
#define VA_R32 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, " VA_R8(1) VA_R8(2) "%30, %31"

template <int N> SGL_DEVICE void wgmma_rs(float (&d)[4 * N], const uint32_t (&a)[4], uint64_t desc, bool acc) {
  if constexpr (N == 8) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {" VA_R32
                 "}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}"
      : VA_F16(0), VA_F16(16)
      : VA_IN);
  } else {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {" VA_R32
                 ", %32, %33, %34, %35, %36, %37, %38, %39, " VA_R8(4) VA_R8(5) "%60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1;\n}"
      : VA_F16(0), VA_F16(16), VA_F16(32), VA_F16(48)
      : VA_IN);
  }
}

SGL_DEVICE void gather(const Params& p, const Piece& pc, int num_tiles, uint32_t ring, uint32_t rows, uint64_t* land, uint64_t* empty, int warp, int lane) {
  if (num_tiles == 0) return;
  const int32_t* page_row = p.page_table + pc.batch * p.pt_stride;
  const int chunk = lane % 8;
  const uint8_t* k_src = p.k_cache + blockIdx.y * kSlotBytes + chunk * 16;
  const uint8_t* v_src = p.v_cache + blockIdx.y * kSlotBytes + chunk * 16;
  const uint32_t my_rows = rows + (warp * kRowAhead * 32 + lane) * 4;
  auto prefetch_row = [&](int tile) {
    const int32_t n = min(pc.n_begin + tile * kTileN + 32 * warp + lane, pc.n_end - 1);
    VA_PTX("cp.async.ca.shared.global [%0], [%1], 4;\ncp.async.commit_group;" ::"r"(my_rows + (tile % kRowAhead) * 128), "l"(page_row + n));
  };
  for (int tile = 0; tile < kRowAhead; ++tile) prefetch_row(tile);
#pragma unroll 1
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int stage = tile % kStages;
    if (tile >= kStages) ptx::mbar_wait_parity(&empty[stage], ((tile / kStages) - 1) & 1);
    int32_t lane_slot;
    VA_PTX("cp.async.wait_group %1;\nld.shared.b32 %0, [%2];" : "=r"(lane_slot) : "n"(kRowAhead - 1), "r"(my_rows + (tile % kRowAhead) * 128));
    const int32_t valid = pc.n_end - (pc.n_begin + tile * kTileN + 32 * warp);
    for (int it = 0; it < 16; ++it) {
      const int key = 4 * (it / 2) + lane / 8, row = 32 * warp + key;
      const int64_t slot = static_cast<uint32_t>(__shfl_sync(~0u, lane_slot, key));
      const uint32_t dst = ring + stage * kStageBytes + (it % 2) * kTileBytes + row * kSlotBytes;
      VA_PTX("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst + ((chunk ^ (row % 8)) << 4)),
        "l"(it % 2 ? v_src + slot * p.v_stride : k_src + slot * p.k_stride), "r"(key < valid ? 16 : 0));
    }
    VA_PTX("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(ptx::to_shared(&land[stage])));
    prefetch_row(tile + kRowAhead);
  }
  VA_PTX("cp.async.wait_group 0;" ::);
}

SGL_DEVICE void transpose(int num_tiles, uint32_t ring, uint32_t vt, uint64_t* land, uint64_t* empty, uint64_t* vfull, uint64_t* vfree, int warp, int lane) {
  const int head = warp / 2;
#pragma unroll 1
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int stage = tile % kStages, buf = tile % kVtBufs;
    ptx::mbar_wait_parity(&land[stage], (tile / kStages) & 1);
    if (tile >= kVtBufs) ptx::mbar_wait_parity(&vfree[buf], ((tile / kVtBufs) - 1) & 1);
    const uint32_t v_tile = ring + stage * kStageBytes + kTileBytes;
    const uint32_t vt_head = vt + buf * kVtBytes + head * kVtHeadBytes;
    uint32_t r[8][4];
    for (int i = 0; i < 8; ++i) {
      const int key = 32 * (i % 4) + lane, chunk = 4 * head + 2 * (warp % 2) + i / 4;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[i][0]), "=r"(r[i][1]), "=r"(r[i][2]), "=r"(r[i][3])
        : "r"(v_tile + key * kSlotBytes + ((chunk ^ (key % 8)) << 4)));
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const uint32_t (&x)[4] = r[i / 4];
      const int w = i % 4, dim = 16 * (2 * (warp % 2) + i / 16) + 2 * (lane / 4) + w % 2, chunk = 2 * (i / 4 % 4) + w / 2;
      VA_PTX("st.shared.b32 [%0], %1;" ::"r"(vt_head + dim * kTileN + ((chunk ^ (dim % 8)) << 4) + 4 * (lane % 4)),
        "r"(__byte_perm(x[w / 2 * 2], x[w / 2 * 2 + 1], w % 2 ? 0x7531 : 0x6420)));
    }
    VA_PTX("fence.proxy.async.shared::cta;" ::);
    __syncwarp();
    if (lane == 0) {
      ptx::mbar_arrive(&empty[stage]);
      ptx::mbar_arrive(&vfull[buf]);
    }
  }
}

struct RowState {
  float max_a = -INFINITY, max_b = -INFINITY, sum_a = 0.f, sum_b = 0.f;
};

/// FA3's Softmax::max_get_scale / scale_apply_exp2 (Check_inf); -8 is FA3's FP8 max offset (P <= 2^8 in e4m3).
SGL_DEVICE void update_row(float& running_max, float tile_max, float scale_log2, float& rescale, float& bias) {
  const float new_max = fmaxf(running_max, tile_max);
  rescale = ex2_approx((running_max - (new_max == -INFINITY ? 0.f : new_max)) * scale_log2);
  bias = new_max == -INFINITY ? 0.f : new_max * scale_log2 - 8.0f;
  running_max = new_max;
}

template <bool kWindow> SGL_DEVICE void online_softmax(float (&s)[64], float (&o)[32], uint32_t (&pf)[4][4], RowState& rows, float scale_log2, int32_t n0,
  int32_t n_end, int32_t key_hi, int32_t unmasked_hi, int32_t span, int quad) {
  if (n0 + kTileN > n_end || n0 + kTileN - 1 > unmasked_hi || (kWindow && n0 < unmasked_hi + 7 - span)) {
    for (int i = 0; i < 32; ++i) {
      const int32_t n = n0 + 8 * (i / 2) + 2 * quad + i % 2;
      if (n >= n_end || (kWindow ? static_cast<uint32_t>(key_hi - n) > static_cast<uint32_t>(span) : n > key_hi))
        s[4 * (i / 2) + i % 2] = s[4 * (i / 2) + 2 + i % 2] = -INFINITY;
    }
  }
  float ma[4], mb[4];
  for (int j = 0; j < 16; ++j) {
    const float a = fmaxf(s[4 * j], s[4 * j + 1]), b = fmaxf(s[4 * j + 2], s[4 * j + 3]);
    ma[j % 4] = j < 4 ? a : fmaxf(ma[j % 4], a);
    mb[j % 4] = j < 4 ? b : fmaxf(mb[j % 4], b);
  }
  float max_a = fmaxf(fmaxf(ma[0], ma[1]), fmaxf(ma[2], ma[3]));
  float max_b = fmaxf(fmaxf(mb[0], mb[1]), fmaxf(mb[2], mb[3]));
  max_a = warp::reduce_max<1, 4>(max_a);
  max_b = warp::reduce_max<1, 4>(max_b);
  float rescale_a, rescale_b, bias_a, bias_b;
  update_row(rows.max_a, max_a, scale_log2, rescale_a, bias_a);
  update_row(rows.max_b, max_b, scale_log2, rescale_b, bias_b);
  float sum_a[4] = {}, sum_b[4] = {};
  for (int ks = 0; ks < 4; ++ks) {
    float x[16];
    if (!kWindow || n0 + 32 * ks < n_end) {
      for (int i = 0; i < 16; ++i) x[i] = ex2_approx(s[16 * ks + i] * scale_log2 - (i % 4 < 2 ? bias_a : bias_b));
    } else {
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
    for (int i = 0; i < 4; ++i) {
      sum_a[i] += x[4 * i] + x[4 * i + 1];
      sum_b[i] += x[4 * i + 2] + x[4 * i + 3];
    }
    pf[ks][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pf[ks][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pf[ks][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pf[ks][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
  rows.sum_a = rows.sum_a * rescale_a + ((sum_a[0] + sum_a[1]) + (sum_a[2] + sum_a[3]));
  rows.sum_b = rows.sum_b * rescale_b + ((sum_b[0] + sum_b[1]) + (sum_b[2] + sum_b[3]));
  if (!__all_sync(~0u, rescale_a == 1.f && rescale_b == 1.f)) {
    for (int i = 0; i < 32; ++i) o[i] *= i % 4 < 2 ? rescale_a : rescale_b;
  }
}

SGL_DEVICE float safe_rcp(float sum) {
  if (sum == 0.f || sum != sum) return 0.f;
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(sum));
  return y;
}

SGL_DEVICE void merge_split(float4& acc, float& sum, float2 ms, float4 o, float gmax, float scale_log2) {
  const float w = ms.x == -INFINITY ? 0.f : ex2_approx((ms.x - gmax) * scale_log2);
  acc = make_float4(acc.x + w * o.x, acc.y + w * o.y, acc.z + w * o.z, acc.w + w * o.w);
  sum += w * ms.y;
}

SGL_DEVICE void norm_gate(const Params& p, const Piece& pc, int kv_head, int row, int lane, bf16x2_t (&v)[2]) {
  if (p.gate == nullptr) return;
  const float2 a = __bfloat1622float2(v[0]), b = __bfloat1622float2(v[1]);
  float ss = fmaf(b.y, b.y, fmaf(b.x, b.x, fmaf(a.y, a.y, fmaf(a.x, a.x, 0.f))));
  const uint32_t mask = 0xFFFFu << (threadIdx.x & 16);
  for (int m = 8; m >= 1; m >>= 1) ss += __shfl_xor_sync(mask, ss, m, 16);
  const float rstd = rsqrtf(ss / static_cast<float>(kHeadDim) + p.gate_eps);
  const uint2 g = *reinterpret_cast<const uint2*>(p.gate + (pc.q_begin + row % 8) * p.gate_stride + (kv_head * 8 + row / 8) * kHeadDim + 4 * lane);
  const float2 g0 = __bfloat1622float2(*reinterpret_cast<const bf16x2_t*>(&g.x));
  const float2 g1 = __bfloat1622float2(*reinterpret_cast<const bf16x2_t*>(&g.y));
  const auto sg = [](float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); };
  v[0] = __floats2bfloat162_rn(a.x * rstd * sg(g0.x), a.y * rstd * sg(g0.y));
  v[1] = __floats2bfloat162_rn(b.x * rstd * sg(g1.x), b.y * rstd * sg(g1.y));
}

SGL_DEVICE void store_row(const Params& p, const Piece& pc, int kv_head, int row, int lane, float4 acc, float sum) {
  const float inv = safe_rcp(sum);
  bf16x2_t v[2] = {__floats2bfloat162_rn(acc.x * inv, acc.y * inv), __floats2bfloat162_rn(acc.z * inv, acc.w * inv)};
  norm_gate(p, pc, kv_head, row, lane, v);
  bf16_t* dst = p.out + (pc.q_begin + row % 8) * p.out_stride + (kv_head * 8 + row / 8) * kHeadDim;
  *reinterpret_cast<uint2*>(dst + 4 * lane) = *reinterpret_cast<const uint2*>(v);
}

template <bool kShort> SGL_DEVICE void merge_row(const Params& p, const Piece& pc, int kv_head, int row, int lane) {
  const int n = pc.num_splits;
  const int64_t stride = static_cast<int64_t>(p.num_kv_heads) * kRows;
  const int64_t first = (static_cast<int64_t>(pc.first) * p.num_kv_heads + kv_head) * kRows + row;
  const float2* ml = p.partial_ml + first;
  const float4* part = reinterpret_cast<const float4*>(p.partial_o + first * kHeadDim) + lane;
  float m = -INFINITY;
#pragma unroll
  for (int s = 0; s < (kShort ? 8 : n); ++s) m = fmaxf(m, __ldcg(ml + min(s, n - 1) * stride).x);
  float4 acc[8] = {};
  float sum[8] = {};
  for (int s0 = 0; s0 < (kShort ? 8 : n); s0 += 8) {
    float2 ms[8];
    float4 o[8];
    for (int g = 0; g < 8; ++g) {
      const int64_t at = min(s0 + g, n - 1) * stride;
      ms[g] = __ldcg(ml + at);
      o[g] = __ldcg(part + at * 16);
    }
    for (int g = 0; g < 8; ++g)
      if (s0 + g < n && m != -INFINITY) merge_split(acc[g], sum[g], ms[g], o[g], m, p.scale_log2);
  }
  for (int g = 1; g < 8; ++g) {
    acc[0] = make_float4(acc[0].x + acc[g].x, acc[0].y + acc[g].y, acc[0].z + acc[g].z, acc[0].w + acc[g].w);
    sum[0] += sum[g];
  }
  store_row(p, pc, kv_head, row, lane, acc[0], sum[0]);
}

SGL_DEVICE void write_result(const Params& p, const Piece& pc, const float (&o)[32], RowState rows, int kv_head, int warp, int lane) {
  const int row = lane / 4, quad = lane % 4;
  rows.sum_a = warp::reduce_sum<1, 4>(rows.sum_a);
  rows.sum_b = warp::reduce_sum<1, 4>(rows.sum_b);
  if (row >= pc.qlen) return;
  if (pc.num_splits == 1) {
    const float inv_a = safe_rcp(rows.sum_a), inv_b = safe_rcp(rows.sum_b);
    bf16_t* out = p.out + (pc.q_begin + row) * p.out_stride + (kv_head * 8 + 2 * warp) * kHeadDim + 2 * quad;
    for (int j = 0; j < 16; ++j) {
      const float inv = j % 2 ? inv_b : inv_a;
      *reinterpret_cast<bf16x2_t*>(out + (j % 2) * kHeadDim + 8 * (j / 2)) = __floats2bfloat162_rn(o[2 * j] * inv, o[2 * j + 1] * inv);
    }
    return;
  }
  const int64_t base = (static_cast<int64_t>(blockIdx.x) * p.num_kv_heads + kv_head) * kRows + 16 * warp + row;
  for (int j = 0; j < 16; ++j) {
    *reinterpret_cast<float2*>(p.partial_o + (base + 8 * (j % 2)) * kHeadDim + 8 * (j / 2) + 2 * quad) = make_float2(o[2 * j], o[2 * j + 1]);
  }
  if (quad == 0) {
    p.partial_ml[base] = make_float2(rows.max_a, rows.sum_a);
    p.partial_ml[base + 8] = make_float2(rows.max_b, rows.sum_b);
  }
}

template <bool kWindow> SGL_DEVICE void consume(const Params& p, const Piece& pc, int num_tiles, uint32_t ring, uint32_t vt, uint64_t* empty, uint64_t* vfull,
  uint64_t* vfree, int head, int warp, int lane) {
  const int row = lane / 4, quad = lane % 4, kv_head = blockIdx.y * kHeads + head;
  uint32_t qf[2][4] = {};
  if (pc.qlen > 0) {
    const uint8_t* q = p.q + (pc.q_begin + min(row, pc.qlen - 1)) * p.q_stride + (kv_head * 8 + 2 * warp) * kHeadDim + quad * 4;
    for (int i = 0; i < 8; ++i) qf[i / 4][i % 4] = *reinterpret_cast<const uint32_t*>(q + 32 * (i / 4) + kHeadDim * (i % 2) + 16 * (i % 4 / 2));
  }
  const int32_t key_hi = pc.seqlen - pc.qlen + row, unmasked_hi = pc.seqlen - pc.qlen;
  const int32_t span = p.window_left < 0 ? INT32_MAX : p.window_left;
  float o[32] = {}, s[64] = {};
  uint32_t pf[4][4];
  RowState rows;
  auto qk = [&](int t) {
    const uint32_t k_tile = ring + t % kStages * kStageBytes + head * kHeadDim;
    wgmma_rs<16>(s, qf[0], smem_desc(k_tile), false);
    wgmma_rs<16>(s, qf[1], smem_desc(k_tile + 32), true);
    VA_PTX("wgmma.commit_group.sync.aligned;" ::);
  };
  auto softmax = [&](int t) {
    VA_PTX("wgmma.wait_group.sync.aligned 0;" ::);
    fence_operands(s);
    __syncwarp();
    if (lane == 0) ptx::mbar_arrive(&empty[t % kStages]);
    online_softmax<kWindow>(s, o, pf, rows, p.scale_log2, pc.n_begin + t * kTileN, pc.n_end, key_hi, unmasked_hi, span, quad);
  };
  if (num_tiles > 0) {
    if (head == 1) VA_PTX("bar.arrive 1, 256;" ::);
    ptx::mbar_wait_parity(vfull, 0);
    fence_operands(s);
    VA_PTX("bar.sync %0, 256;" ::"r"(1 + head));
    VA_PTX("wgmma.fence.sync.aligned;" ::);
    qk(0);
    VA_PTX("bar.arrive %0, 256;" ::"r"(2 - head));
    softmax(0);
  }
#pragma unroll 1
  for (int t = 0; t < num_tiles; ++t) {
    const bool next = t + 1 < num_tiles;
    if (next) ptx::mbar_wait_parity(&vfull[(t + 1) % kVtBufs], ((t + 1) / kVtBufs) & 1);
    fence_operands(o);
    VA_PTX("bar.sync %0, 256;" ::"r"(1 + head));
    VA_PTX("wgmma.fence.sync.aligned;" ::);
    for (int ks = 0; ks < 4; ++ks) wgmma_rs<8>(o, pf[ks], smem_desc(vt + t % kVtBufs * kVtBytes + head * kVtHeadBytes + 32 * ks), true);
    VA_PTX("wgmma.commit_group.sync.aligned;" ::);
    if (next) qk(t + 1);
    if (head == 0 || next) VA_PTX("bar.arrive %0, 256;" ::"r"(2 - head));
    if (next) VA_PTX("wgmma.wait_group.sync.aligned 1;" ::);
    else VA_PTX("wgmma.wait_group.sync.aligned 0;" ::);
    fence_operands(o);
    fence_operands(pf);
    __syncwarp();
    if (lane == 0) ptx::mbar_arrive(&vfree[t % kVtBufs]);
    if (next) softmax(t + 1);
  }
  write_result(p, pc, o, rows, kv_head, warp, lane);
  PDLTriggerSecondary<true>();
}

template <bool kWindow> __global__ void __launch_bounds__(512, 1) fp8_verify_attention_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  const uint32_t ring = (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) + 1023) & ~1023u;
  const uint32_t vt = ring + kStages * kStageBytes, rows = vt + kVtBufs * kVtBytes;
  uint64_t* land = reinterpret_cast<uint64_t*>(smem_raw + (rows + 512 * kRowAhead - ptx::to_shared(smem_raw)));
  // Arrivals: land 128 gather threads, empty 4 V^T + 8 consumer warps, vfull 4 V^T warps, vfree 8 consumer warps.
  uint64_t *empty = land + kStages, *vfull = empty + kStages, *vfree = vfull + kVtBufs;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (threadIdx.x == 0) {
    for (int i = 0; i < kStages; ++i) {
      ptx::mbar_init(&land[i], 128);
      ptx::mbar_init(&empty[i], 12);
    }
    for (int i = 0; i < kVtBufs; ++i) {
      ptx::mbar_init(&vfull[i], 4);
      ptx::mbar_init(&vfree[i], 8);
    }
  }
  __syncthreads();
  PDLWaitPrimary<true>();
  Piece pc;
  auto plan = [&]() {
    pc = locate_piece<kWindow>(p, blockIdx.x, -1, lane);
    return pc.batch < 0 ? -1 : (pc.n_end - pc.n_begin + kTileN - 1) / kTileN;
  };
  // Plan after setmaxnreg (ptxas spills across it); per SMSP 96 + 2 x 168 + 80 = 512 (window 88 + 2 x 168 + 88).
  if (warp < 4) {
    VA_PTX("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kWindow ? 88 : 96));
    const int n = plan();
    if (n >= 0) gather(p, pc, n, ring, rows, land, empty, warp, lane);
  } else if (warp >= 12) {
    VA_PTX("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kWindow ? 88 : 80));
    const int n = plan();
    if (n >= 0) transpose(n, ring, vt, land, empty, vfull, vfree, warp - 12, lane);
  } else {
    VA_PTX("setmaxnreg.inc.sync.aligned.u32 168;" ::);
    const int n = plan();
    if (n >= 0) consume<kWindow>(p, pc, n, ring, vt, empty, vfull, vfree, (warp - 4) / 4, warp % 4, lane);
  }
}

/// Grid (rows or row groups, KV heads, batch); kWide: a CTA per 8 rows, a thread per (row, 4 dims).
template <bool kWide> __global__ void __launch_bounds__(128) fp8_verify_attention_combine_kernel(const __grid_constant__ Params p) {
  __shared__ float4 acc_smem[8][16];
  __shared__ float sum_smem[8], max_smem[4];
  const int row = kWide ? 8 * blockIdx.x + threadIdx.x / 16 : blockIdx.x, kv_head = blockIdx.y, t = threadIdx.x, group = t / 16, lane = t % 16;
  const Piece pc = locate_piece<true>(p, -1, blockIdx.z, t % 32);
  if (pc.batch >= 0 && pc.first + pc.num_splits > p.num_pieces) __trap();
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  if (pc.batch < 0 || row % 8 >= pc.qlen) return;
  if (pc.num_splits == 1) {
    if (p.gate == nullptr || (!kWide && t >= 16)) return;
    bf16_t* dst = p.out + (pc.q_begin + row % 8) * p.out_stride + (kv_head * 8 + row / 8) * kHeadDim + 4 * lane;
    uint2 raw = *reinterpret_cast<const uint2*>(dst);
    norm_gate(p, pc, kv_head, row, lane, *reinterpret_cast<bf16x2_t(*)[2]>(&raw));
    *reinterpret_cast<uint2*>(dst) = raw;
    return;
  }
  if constexpr (kWide) {
    if (pc.num_splits <= 8) return merge_row<true>(p, pc, kv_head, row, lane);
    return merge_row<false>(p, pc, kv_head, row, lane);
  }
  const int64_t stride = static_cast<int64_t>(p.num_kv_heads) * kRows;
  const int64_t first = (static_cast<int64_t>(pc.first) * p.num_kv_heads + kv_head) * kRows + row;
  const float2* ml = p.partial_ml + first;
  float gmax = -INFINITY;
  for (int s = t; s < pc.num_splits; s += 128) gmax = fmaxf(gmax, ml[s * stride].x);
  gmax = warp::reduce_max(gmax);
  if (t % 32 == 0) max_smem[t / 32] = gmax;
  __syncthreads();
  gmax = fmaxf(fmaxf(max_smem[0], max_smem[1]), fmaxf(max_smem[2], max_smem[3]));
  float4 acc = {};
  float sum = 0.f;
  const float4* part = reinterpret_cast<const float4*>(p.partial_o + first * kHeadDim) + lane;
#pragma unroll 4
  for (int s = group; s < pc.num_splits && gmax != -INFINITY; s += 8) merge_split(acc, sum, ml[s * stride], part[s * stride * 16], gmax, p.scale_log2);
  acc_smem[group][lane] = acc;
  if (lane == 0) sum_smem[group] = sum;
  __syncthreads();
  if (group != 0) return;
  for (int g = 1; g < 8; ++g) {
    const float4 o = acc_smem[g][lane];
    acc = make_float4(acc.x + o.x, acc.y + o.y, acc.z + o.z, acc.w + o.w);
    sum += sum_smem[g];
  }
  store_row(p, pc, kv_head, row, lane, acc, sum);
}

#undef VA_PTX
#undef VA_F4
#undef VA_F16
#undef VA_IN
#undef VA_R8
#undef VA_R32

}

void fp8_verify_attention_sm90(tvm::ffi::TensorView q, tvm::ffi::TensorView k_cache, tvm::ffi::TensorView v_cache, tvm::ffi::TensorView page_table,
  tvm::ffi::TensorView cache_seqlens, tvm::ffi::TensorView cu_seqlens_q, tvm::ffi::TensorView out, tvm::ffi::TensorView partial_o,
  tvm::ffi::TensorView partial_ml, double softmax_scale_log2, int64_t min_chunk, int64_t window_left, bool wide_combine,
  tvm::ffi::Optional<tvm::ffi::TensorView> gate, double gate_eps) {
  using namespace host;
  using namespace fp8_verify_sm90;
  auto tokens = SymbolicSize{"tokens"}, heads = SymbolicSize{"q_heads"}, kv_heads = SymbolicSize{"kv_heads"};
  auto batch = SymbolicSize{"batch"}, ks = SymbolicSize{"k_stride"}, vs = SymbolicSize{"v_stride"};
  auto ps = SymbolicSize{"pt_stride"}, os = SymbolicSize{"out_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({tokens, heads, kHeadDim}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q);
  TensorMatcher({-1, kv_heads, kHeadDim}).with_strides({ks, kHeadDim, 1}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(k_cache);
  TensorMatcher({-1, kv_heads, kHeadDim}).with_strides({vs, kHeadDim, 1}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(v_cache);
  TensorMatcher({batch, -1}).with_strides({ps, 1}).with_dtype<int32_t>().with_device(device).verify(page_table);
  TensorMatcher({batch}).with_dtype<int32_t>().with_device(device).verify(cache_seqlens);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(cu_seqlens_q);
  TensorMatcher({tokens, heads, kHeadDim}).with_strides({os, kHeadDim, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
  const int64_t bs = batch.unwrap(), pieces = partial_o.size(0);
  CHECK_HOST(cu_seqlens_q.size(0) == bs + 1 && kv_heads.unwrap() % kHeads == 0 && heads.unwrap() == 8 * kv_heads.unwrap() && pieces > bs && min_chunk >= 1)
    << "unsupported fp8 verify attention shapes";
  if (bs == 0) return;
  Params params{static_cast<const uint8_t*>(q.data_ptr()), static_cast<const uint8_t*>(k_cache.data_ptr()), static_cast<const uint8_t*>(v_cache.data_ptr()),
    static_cast<const int32_t*>(page_table.data_ptr()), static_cast<const int32_t*>(cache_seqlens.data_ptr()),
    static_cast<const int32_t*>(cu_seqlens_q.data_ptr()), static_cast<bf16_t*>(out.data_ptr()), static_cast<float*>(partial_o.data_ptr()),
    static_cast<float2*>(partial_ml.data_ptr()), heads.unwrap() * kHeadDim, ks.unwrap(), vs.unwrap(), ps.unwrap(), os.unwrap(),
    static_cast<float>(softmax_scale_log2), static_cast<int32_t>(bs), static_cast<int32_t>(pieces), static_cast<int32_t>(min_chunk),
    static_cast<int32_t>(kv_heads.unwrap()), static_cast<int32_t>(window_left), nullptr, 0, static_cast<float>(gate_eps)};
  if (gate.has_value()) {
    auto gw = SymbolicSize{"gate_width"};
    TensorMatcher({tokens, gw}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device).verify(gate.value());
    CHECK_HOST(gw.unwrap() == heads.unwrap() * kHeadDim) << "gate must be [tokens, q_heads * 64]";
    params.gate = static_cast<const bf16_t*>(gate.value().data_ptr());
    params.gate_stride = gate.value().stride(0);
  }
  constexpr int kSmem = 1024 + kStages * kStageBytes + kVtBufs * kVtBytes + 512 * kRowAhead + 16 * (kStages + kVtBufs);
  const auto kernel = window_left < 0 ? fp8_verify_attention_kernel<false> : fp8_verify_attention_kernel<true>;
  static const cudaError_t configured[2] = {cudaFuncSetAttribute(fp8_verify_attention_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem),
    cudaFuncSetAttribute(fp8_verify_attention_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem)};
  RuntimeDeviceCheck(configured[window_left >= 0]);
  const DLDevice dev = device.unwrap();
  LaunchKernel(dim3(pieces, kv_heads.unwrap() / kHeads), 512, dev, kSmem).enable_pdl(true)(kernel, params);
  LaunchKernel(dim3(wide_combine ? kRows / 8 : kRows, kv_heads.unwrap(), bs), 128, dev)
    .enable_pdl(true)(wide_combine ? fp8_verify_attention_combine_kernel<true> : fp8_verify_attention_combine_kernel<false>, params);
}

}
