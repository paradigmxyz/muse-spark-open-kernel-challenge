// Skinny GEMM with an FP32 weight on SM90 (e.g. an MoE router):
//   out[m, n] (FP32) = x[m, k] (FP32 or BF16) @ w[n, k]^T (FP32, row-major, read in place).
//
// Two families share one skeleton; ops/gemm/fp32_weight_gemm.py picks the family and the configuration.
//   F0  (CUDA cores)   FFMA on the FP32 weight and x widened exactly to FP32: exact products, FP32 sums.
//   F1h (tensor cores) the weight split in registers into BF16 hi = rn(w) and lo = rn(w - hi) (cvt.rn, one FP32
//                      subtract), the planes a two-GEMM "split BF16" FP32-weight path builds; per k16 two
//                      mma.sync.m16n8k16 (hi, lo) into one FP32 accumulator; x BF16.
//
// Skeleton (one kernel node, no workspace, deterministic for a given (m, n, k)):
//   - A CTA is 256 threads (8 warps) and owns R = 16 * kRowTiles weight rows and a k-slice of k / split. The grid is
//     (n / R) * split CTAs, launched as clusters of `split` CTAs along x: a cluster owns R rows and all of k.
//   - Warp w reduces k-range w of the CTA's slice for all R rows. Lane (g = lane / 4, t = lane % 4) reads rows g and
//     g + 8 of each 16-row tile, 8 consecutive k per row per 32-k chunk (two 16-B loads). kDepth chunks (16 loads
//     per lane, 64 KB per CTA) are issued at CTA entry, before the PDL wait: the weight does not depend on the
//     previous kernel.
//   - x for the warp's k-range is staged in shared memory with cp.async after the PDL wait (token rows past m are
//     zero-filled), into a per-warp region (only __syncwarp, no CTA barrier).
//   - F1h k-permutation: within a 16-k step the lane's 4 consecutive k of one 16-B load are the fragment slots
//     {2t, 2t+1, 2t+8, 2t+9}; the B fragment is then x in its natural order (8 consecutive BF16 per lane and
//     token give both 16-k steps of a chunk from one 16-B shared load).
//   - Reduction in a fixed order: the 4 lanes of a row (F0, xor shuffles), the 8 warps through shared memory in warp
//     order, then the `split` CTAs of the cluster in rank order through distributed shared memory. Cluster rank r
//     owns a contiguous 1/split of the token-major [m, R] tile (in 16-B units) and stores it with 16-B stores. Each
//     CTA sends each owner its slice with st.async into the owner's inbox (slot = sender rank), completing bytes on
//     the owner's mbarrier; the owner waits on it and sums the slots in rank order. One relaxed cluster barrier in
//     the prologue publishes the mbarrier init; the data needs no fence.
//   - F1h passes over the tokens in groups of 8 * kTiles (x double-buffered when there is more than one group).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/cuda/device_guard.h>

#include <cstdint>
#include <mutex>
#include <set>
#include <type_traits>

namespace sglang {

namespace fp32_weight_gemm_detail {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kWarps = kThreads / 32;
constexpr uint32_t kChunk = 32;            // k per lane-chunk: 8 consecutive k of a row per lane, 4 lanes per row
constexpr uint32_t kWLoads = 16;           // 16-B weight loads in flight per lane (64 KB per CTA)
constexpr uint32_t kXPad = 64;             // bytes after each staged x row: consecutive rows sit 16 banks apart
constexpr uint32_t kSmemMax = 227 * 1024;  // sm_90 per-block opt-in maximum

struct Params {
  float* out;
  const void* x;
  const float* w;
  uint32_t m, n, k, split, groups;
};

// Dynamic shared memory, in bytes from the base (host and device compute it alike).
struct Layout {
  uint32_t x_row;    // bytes per staged x row (k-range of one warp + kXPad)
  uint32_t x_warp;   // bytes of one warp's x region (1 or 2 group buffers)
  uint32_t wp_off;   // warp partials: [warp][token of the group][R + 4] FP32 (over x when there is one group)
  uint32_t wp_ld;    // floats per token row of a warp partial
  uint32_t red_off;  // the cross-CTA inbox: [split][per] x 16 B
  uint32_t bar_off;  // the inbox mbarrier
  uint32_t units;    // 16-B units of the [m, R] tile
  uint32_t per;      // units each cluster rank owns (the last may own fewer)
  uint32_t total;
};

SGL_DEVICE_HOST uint32_t round_up(uint32_t v, uint32_t a) {
  return (v + a - 1) / a * a;
}

template <uint32_t kRowTiles, uint32_t kRows, uint32_t kXBytes>
SGL_DEVICE_HOST Layout make_layout(uint32_t m, uint32_t k, uint32_t split, uint32_t groups) {
  constexpr uint32_t R = 16 * kRowTiles;
  Layout L{};
  const uint32_t kw = k / split / kWarps;
  L.x_row = kw * kXBytes + kXPad;
  L.x_warp = (groups > 1 ? 2u : 1u) * kRows * L.x_row;
  L.wp_ld = R + 4;
  const uint32_t x_bytes = kWarps * L.x_warp;
  const uint32_t wp_bytes = kWarps * kRows * L.wp_ld * 4;
  // One token group: the warp partials reuse the x region once every warp is done with its x (a CTA barrier).
  L.wp_off = groups == 1 ? 0u : x_bytes;
  L.red_off = groups == 1 ? (x_bytes > wp_bytes ? x_bytes : wp_bytes) : x_bytes + wp_bytes;
  L.units = m * (R / 4);
  L.per = (L.units + split - 1) / split;
  const uint32_t red = split == 1 ? 0u : split * L.per * 16;
  L.bar_off = round_up(L.red_off + red, 16);
  L.total = L.bar_off + (split > 1 ? 16u : 0u);
  return L;
}

// ---- inline PTX ------------------------------------------------------------------------------------------------

SGL_DEVICE uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// L2 policy for the weight: read once -> evict-first (it would only push x out of L2); read again by a later token
// group (the ring streams and there are several groups) -> evict-normal, so the re-reads can hit L2.
SGL_DEVICE uint64_t weight_policy(bool once) {
  uint64_t pol;
  if (once) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  }
  return pol;
}

// A 16-B weight load: read-only path, no L1 allocation, L2 priority from `pol`.
SGL_DEVICE float4 load_w4(const float* p, uint64_t pol) {
  float4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p), "l"(pol));
  return v;
}

// 16 bytes global -> shared, L2 only; src_bytes = 0 zero-fills without reading.
SGL_DEVICE void cp_async_16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
SGL_DEVICE void cp_async_wait_1() {  // all but the most recent group complete
  asm volatile("cp.async.wait_group 1;" ::: "memory");
}

// out = bf16x2 {rn(lo_elem) in bits 0-15, rn(hi_elem) in bits 16-31}
SGL_DEVICE uint32_t pack_bf16x2(float lo_elem, float hi_elem) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi_elem), "f"(lo_elem));
  return r;
}

// hi = rn_bf16(a), lo = rn_bf16(a - hi) for the pair (a0, a1), packed as bf16x2 (a0 in the low half).
SGL_DEVICE void split_pair(float a0, float a1, uint32_t& hi, uint32_t& lo) {
  hi = pack_bf16x2(a0, a1);
  const float h0 = __uint_as_float(hi << 16);
  const float h1 = __uint_as_float(hi & 0xffff0000u);
  lo = pack_bf16x2(a0 - h0, a1 - h1);
}

SGL_DEVICE void mma_bf16_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

SGL_DEVICE uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}

SGL_DEVICE void st_async_f4(uint32_t addr, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(addr),
               "f"(v.x),
               "f"(v.y),
               "f"(v.z),
               "f"(v.w),
               "r"(bar)
               : "memory");
}

SGL_DEVICE void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
SGL_DEVICE void cluster_wait_acquire() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

SGL_DEVICE void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SGL_DEVICE void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
SGL_DEVICE void fence_mbarrier_init_cluster() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
SGL_DEVICE void mbar_wait_parity_cluster(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}

// A 16-B global store (the output tile is 16-B aligned: n % 16 == 0, rows start at multiples of 16).
SGL_DEVICE void st_global_f4(float* p, float4 v) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

SGL_DEVICE float4 add4(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// ---- pieces of the kernel --------------------------------------------------------------------------------------

// The lane's share of one 32-k chunk of the CTA's weight rows: [row tile][0: row g k 8t..8t+3, 1: row g 8t+4..8t+7,
// 2: row g+8 k 8t..8t+3, 3: row g+8 8t+4..8t+7].
template <uint32_t kRowTiles>
SGL_DEVICE void load_w_chunk(float4 (&d)[kRowTiles][4], const float* wl, uint32_t c, uint32_t k, uint64_t pol) {
#pragma unroll
  for (uint32_t rt = 0; rt < kRowTiles; ++rt) {
    const float* r = wl + static_cast<size_t>(rt) * 16 * k + c * kChunk;
    d[rt][0] = load_w4(r, pol);
    d[rt][1] = load_w4(r + 4, pol);
    d[rt][2] = load_w4(r + static_cast<size_t>(8) * k, pol);
    d[rt][3] = load_w4(r + static_cast<size_t>(8) * k + 4, pol);
  }
}

// Stage tokens [tok0, tok0 + kRows) of x over this warp's k-range [kbeg, kbeg + kw) into `dst` (row stride x_row).
template <typename XT, uint32_t kRows>
SGL_DEVICE void stage_x(
    uint32_t dst,
    const XT* x,
    uint32_t m,
    uint32_t k,
    uint32_t kbeg,
    uint32_t kw,
    uint32_t x_row,
    uint32_t tok0,
    uint32_t lane) {
  constexpr uint32_t kElems16 = 16 / sizeof(XT);
  const uint32_t pieces = kw / kElems16;  // 16-B pieces per row
  const uint32_t total = kRows * pieces;
  for (uint32_t i = lane; i < total; i += 32) {
    const uint32_t r = i / pieces;
    const uint32_t c = i - r * pieces;
    const uint32_t tok = tok0 + r;
    const bool valid = tok < m;
    const XT* src = valid ? x + static_cast<size_t>(tok) * k + kbeg + c * kElems16 : x;
    cp_async_16(dst + r * x_row + c * 16, src, valid ? 16u : 0u);
  }
}

// 8 consecutive x values of one staged row, as FP32 (BF16 widened exactly).
template <typename XT>
SGL_DEVICE void load_x8(const uint8_t* p, float (&v)[8]) {
  if constexpr (std::is_same_v<XT, fp32_t>) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 16);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
  } else {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      v[2 * i] = __uint_as_float(w[i] << 16);
      v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
  }
}

// One token group's warp partials (already in smem) -> the cluster: sum the 8 warps in order for each 16-B unit of
// the group, then store it (no cross-CTA reduce) or push it into its owner's inbox.
template <uint32_t R>
SGL_DEVICE void group_epilogue(
    const Params& p,
    const Layout& L,
    const uint8_t* smem,
    uint32_t smem_base,
    uint32_t tok0,
    uint32_t ntok,
    uint32_t kRowsGroup,
    uint32_t rank,
    uint32_t row0,
    bool cross_cta) {
  constexpr uint32_t kU = R / 4;  // 16-B units per token row of the tile
  const float* wp = reinterpret_cast<const float*>(smem + L.wp_off);
  const uint32_t warp_stride = kRowsGroup * L.wp_ld;
  for (uint32_t i = threadIdx.x; i < ntok * kU; i += kThreads) {
    const uint32_t tl = i / kU;
    const uint32_t r4 = (i % kU) * 4;
    const float* q = wp + tl * L.wp_ld + r4;
    float4 s = *reinterpret_cast<const float4*>(q);
#pragma unroll
    for (uint32_t w = 1; w < kWarps; ++w) {
      s = add4(s, *reinterpret_cast<const float4*>(q + w * warp_stride));
    }
    if (!cross_cta) {
      st_global_f4(p.out + static_cast<size_t>(tok0 + tl) * p.n + row0 + r4, s);
    } else {
      const uint32_t u = (tok0 + tl) * kU + i % kU;  // unit of the [m, R] tile
      const uint32_t owner = u / L.per;
      const uint32_t slot = rank * L.per + (u - owner * L.per);
      st_async_f4(mapa(smem_base + L.red_off + slot * 16, owner), s, mapa(smem_base + L.bar_off, owner));
    }
  }
}

// 2 CTAs per SM (<= 128 registers) where that costs no spills in the main loop (F0 up to 16 tokens; F1h with 16 rows
// and up to 4 tiles), so a CTA can be placed beside another kernel's CTA.
template <bool kF1h, uint32_t kRowTiles, uint32_t kTiles>
constexpr uint32_t min_blocks_per_sm() {
  return (kF1h ? (kRowTiles == 1 && kTiles <= 4) : kTiles <= 16) ? 2u : 1u;
}

template <bool kF1h, typename XT, uint32_t kRowTiles, uint32_t kTiles, bool kUsePDL>
__global__ void __launch_bounds__(kThreads, (min_blocks_per_sm<kF1h, kRowTiles, kTiles>()))
    fp32_weight_gemm_kernel(const Params p) {
  constexpr uint32_t R = 16 * kRowTiles;
  constexpr uint32_t kDepth = kWLoads / (4 * kRowTiles);  // chunks per lane in flight
  constexpr uint32_t kRows = kF1h ? 8 * kTiles : kTiles;  // staged x rows (tokens) per group
  static_assert(!kF1h || std::is_same_v<XT, bf16_t>, "F1h takes BF16 x");
  static_assert(kDepth >= 1 && kDepth * 4 * kRowTiles == kWLoads);
  extern __shared__ __align__(16) uint8_t smem[];

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t split = p.split;
  const uint32_t k = p.k;
  const uint32_t rank = blockIdx.x % split;  // == %cluster_ctarank for a 1-D cluster of `split` CTAs along x
  const uint32_t row0 = blockIdx.x / split * R;
  const uint32_t kw = k / split / kWarps;
  const uint32_t nchunks = kw / kChunk;
  const uint32_t kbeg = rank * (k / split) + warp * kw;
  const Layout L = make_layout<kRowTiles, kRows, sizeof(XT)>(p.m, k, split, p.groups);
  const uint32_t smem_base = smem_addr(smem);
  const bool cross_cta = split > 1;
  const uint64_t wpol = weight_policy(p.groups == 1 || nchunks == kDepth);

  // 1. The weight: kDepth chunks per lane in flight before anything else.
  const float* wl = p.w + static_cast<size_t>(row0 + g) * k + kbeg + 8 * t;
  float4 wr[kDepth][kRowTiles][4];
#pragma unroll
  for (uint32_t j = 0; j < kDepth; ++j) {
    load_w_chunk<kRowTiles>(wr[j], wl, j, k, wpol);
  }

  // 2. Cross-CTA reduce: the inbox mbarrier expects every rank's slice of the units this CTA owns.
  if (cross_cta) {
    if (threadIdx.x == 0) {
      const uint32_t owned = min(L.units, (rank + 1) * L.per) - min(L.units, rank * L.per);
      mbar_init(smem_base + L.bar_off, 1);
      mbar_arrive_expect_tx(smem_base + L.bar_off, owned * 16 * split);
      fence_mbarrier_init_cluster();
    }
    __syncwarp();
    cluster_arrive_relaxed();  // waited for just before the first push
  }

  // 3. x: after the PDL wait (it may be the previous kernel's output). Groups 0 and 1 go out now.
  device::PDLWaitPrimary<kUsePDL>();
  const XT* x = static_cast<const XT*>(p.x);
  const uint32_t xw = smem_base + warp * L.x_warp;
  stage_x<XT, kRows>(xw, x, p.m, k, kbeg, kw, L.x_row, 0, lane);
  cp_async_commit();
  if (p.groups > 1) {
    stage_x<XT, kRows>(xw + kRows * L.x_row, x, p.m, k, kbeg, kw, L.x_row, kRows, lane);
  }
  cp_async_commit();

  float* wp = reinterpret_cast<float*>(smem + L.wp_off) + warp * kRows * L.wp_ld;

  if constexpr (kF1h) {
    for (uint32_t grp = 0; grp < p.groups; ++grp) {
      cp_async_wait_1();
      __syncwarp();
      const uint8_t* xs = smem + warp * L.x_warp + (grp & 1u) * kRows * L.x_row + g * L.x_row + 8 * t * 2;
      float acc[kRowTiles][kTiles][4];
#pragma unroll
      for (uint32_t rt = 0; rt < kRowTiles; ++rt)
#pragma unroll
        for (uint32_t nt = 0; nt < kTiles; ++nt)
#pragma unroll
          for (uint32_t e = 0; e < 4; ++e)
            acc[rt][nt][e] = 0.0f;

      for (uint32_t c0 = 0; c0 < nchunks; c0 += kDepth) {
#pragma unroll
        for (uint32_t j = 0; j < kDepth; ++j) {
          const uint32_t c = c0 + j;
          // A fragments [row tile][16-k step][reg]: reg 0 = row g slots 2t, 2t+1; 1 = row g+8 slots 2t, 2t+1;
          // 2 = row g slots 2t+8, 2t+9; 3 = row g+8 slots 2t+8, 2t+9. Step s takes loads s (row g), s + 2 (g + 8).
          uint32_t a_hi[kRowTiles][2][4], a_lo[kRowTiles][2][4];
#pragma unroll
          for (uint32_t rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
            for (uint32_t s = 0; s < 2; ++s) {
              const float4 a = wr[j][rt][s];
              const float4 b = wr[j][rt][s + 2];
              split_pair(a.x, a.y, a_hi[rt][s][0], a_lo[rt][s][0]);
              split_pair(b.x, b.y, a_hi[rt][s][1], a_lo[rt][s][1]);
              split_pair(a.z, a.w, a_hi[rt][s][2], a_lo[rt][s][2]);
              split_pair(b.z, b.w, a_hi[rt][s][3], a_lo[rt][s][3]);
            }
          }
          if (nchunks > kDepth) {  // the ring streams: refill this slot with the chunk it serves next
            const uint32_t cn = c + kDepth;
            if (cn < nchunks) {
              load_w_chunk<kRowTiles>(wr[j], wl, cn, k, wpol);
            } else if (grp + 1 < p.groups) {
              load_w_chunk<kRowTiles>(wr[j], wl, cn - nchunks, k, wpol);
            }
          }
          const uint8_t* xc = xs + c * kChunk * 2;
#pragma unroll
          for (uint32_t nt = 0; nt < kTiles; ++nt) {
            const uint4 b = *reinterpret_cast<const uint4*>(xc + nt * 8 * L.x_row);
#pragma unroll
            for (uint32_t rt = 0; rt < kRowTiles; ++rt) {
              mma_bf16_16816(acc[rt][nt], a_hi[rt][0], b.x, b.y);
              mma_bf16_16816(acc[rt][nt], a_lo[rt][0], b.x, b.y);
              mma_bf16_16816(acc[rt][nt], a_hi[rt][1], b.z, b.w);
              mma_bf16_16816(acc[rt][nt], a_lo[rt][1], b.z, b.w);
            }
          }
        }
      }
      __syncwarp();  // every lane is done with this x buffer: refill it with group grp + 2
      if (grp + 2 < p.groups) {
        stage_x<XT, kRows>(xw + (grp & 1u) * kRows * L.x_row, x, p.m, k, kbeg, kw, L.x_row, (grp + 2) * kRows, lane);
      }
      cp_async_commit();
      // PDL trigger before the epilogue's stores: the dependent's griddepcontrol.wait waits until this grid has
      // completed and its memory operations are visible (PTX ISA, griddepcontrol), stores after the trigger
      // included. The trigger sits after this kernel's own griddepcontrol.wait.
      if (grp + 1 == p.groups) device::PDLTriggerSecondary<kUsePDL>();
      if (p.groups == 1) __syncthreads();  // every warp is done with its x: the warp partials alias it
      // C fragment: e0 (row g, token 2t), e1 (row g, 2t+1), e2 (row g+8, 2t), e3 (row g+8, 2t+1).
#pragma unroll
      for (uint32_t rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
        for (uint32_t nt = 0; nt < kTiles; ++nt) {
          float* q = wp + (nt * 8 + 2 * t) * L.wp_ld + rt * 16 + g;
          q[0] = acc[rt][nt][0];
          q[L.wp_ld] = acc[rt][nt][1];
          q[8] = acc[rt][nt][2];
          q[L.wp_ld + 8] = acc[rt][nt][3];
        }
      }
      // Every warp's partial is in smem before the cross-warp sum; before the first push, the peers' mbarriers are
      // initialized.
      __syncthreads();
      if (cross_cta && grp == 0) cluster_wait_acquire();
      const uint32_t tok0 = grp * kRows;
      group_epilogue<R>(p, L, smem, smem_base, tok0, min(kRows, p.m - tok0), kRows, rank, row0, cross_cta);
      __syncthreads();  // the warp partials are read before the next group overwrites them
    }
  } else {
    cp_async_wait_1();
    __syncwarp();
    const uint8_t* xs = smem + warp * L.x_warp + 8 * t * sizeof(XT);
    float acc[kRowTiles][2][kTiles];
#pragma unroll
    for (uint32_t rt = 0; rt < kRowTiles; ++rt)
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h)
#pragma unroll
        for (uint32_t tok = 0; tok < kTiles; ++tok)
          acc[rt][h][tok] = 0.0f;

    for (uint32_t c0 = 0; c0 < nchunks; c0 += kDepth) {
#pragma unroll
      for (uint32_t j = 0; j < kDepth; ++j) {
        const uint32_t c = c0 + j;
        const uint8_t* xc = xs + c * kChunk * sizeof(XT);
#pragma unroll
        for (uint32_t tok = 0; tok < kTiles; ++tok) {
          float xv[8];
          load_x8<XT>(xc + tok * L.x_row, xv);
#pragma unroll
          for (uint32_t rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
            for (uint32_t h = 0; h < 2; ++h) {
              const float4 a = wr[j][rt][2 * h];
              const float4 b = wr[j][rt][2 * h + 1];
              float s = acc[rt][h][tok];
              s = fmaf(a.x, xv[0], s);
              s = fmaf(a.y, xv[1], s);
              s = fmaf(a.z, xv[2], s);
              s = fmaf(a.w, xv[3], s);
              s = fmaf(b.x, xv[4], s);
              s = fmaf(b.y, xv[5], s);
              s = fmaf(b.z, xv[6], s);
              s = fmaf(b.w, xv[7], s);
              acc[rt][h][tok] = s;
            }
          }
        }
        if (c + kDepth < nchunks) load_w_chunk<kRowTiles>(wr[j], wl, c + kDepth, k, wpol);
      }
    }
    device::PDLTriggerSecondary<kUsePDL>();  // see the F1h trigger: stores after it are covered by the dependent's wait
    __syncthreads();                         // every warp is done with its x: the warp partials alias it
    // The 4 lanes of a row (t = 0..3) hold disjoint k; xor-sum them, then lane t writes tokens t, t + 4, ...
#pragma unroll
    for (uint32_t rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
#pragma unroll
        for (uint32_t tok = 0; tok < kTiles; ++tok) {
          float s = acc[rt][h][tok];
          s += __shfl_xor_sync(0xffffffffu, s, 1);
          s += __shfl_xor_sync(0xffffffffu, s, 2);
          if ((tok & 3u) == t) wp[tok * L.wp_ld + rt * 16 + h * 8 + g] = s;
        }
      }
    }
    __syncthreads();  // every warp's partial is in smem before the cross-warp sum
    if (cross_cta) cluster_wait_acquire();
    group_epilogue<R>(p, L, smem, smem_base, 0, p.m, kRows, rank, row0, cross_cta);
  }

  // 4. The cross-CTA reduce of the units this rank owns, in rank order.
  if (cross_cta) {
    constexpr uint32_t kU = R / 4;
    const uint32_t u_lo = rank * L.per;
    const uint32_t u_hi = min(L.units, u_lo + L.per);
    mbar_wait_parity_cluster(smem_base + L.bar_off, 0);  // every rank's slice has landed
    const float4* inbox = reinterpret_cast<const float4*>(smem + L.red_off);
    for (uint32_t u = u_lo + threadIdx.x; u < u_hi; u += kThreads) {
      const uint32_t slot = u - u_lo;
      float4 s = inbox[slot];
      for (uint32_t q = 1; q < split; ++q)
        s = add4(s, inbox[q * L.per + slot]);
      st_global_f4(p.out + static_cast<size_t>(u / kU) * p.n + row0 + (u % kU) * 4, s);
    }
  }
}

}  // namespace fp32_weight_gemm_detail

// Host entry points of one instantiation (one JIT module each; ops/gemm/fp32_weight_gemm.py).
template <bool kF1h, typename XT, int64_t kRowTiles, int64_t kTiles, bool kUsePDL>
struct Fp32WeightGemm {
  static auto kernel() {
    return &fp32_weight_gemm_detail::
        fp32_weight_gemm_kernel<kF1h, XT, static_cast<uint32_t>(kRowTiles), static_cast<uint32_t>(kTiles), kUsePDL>;
  }
  static constexpr uint32_t R = 16 * kRowTiles;
  static constexpr uint32_t kDepth = fp32_weight_gemm_detail::kWLoads / (4 * kRowTiles);
  static constexpr uint32_t kRows = kF1h ? 8 * kTiles : kTiles;

  // Function attributes on `device_id`: the opt-in shared memory and clusters above 8 CTAs. They are per device, so
  // they are set under a guard for that device, whichever thread calls, once per (kernel, device); a hit returns
  // without touching the device (as `host::ensure_prefer_l1`). run() calls this before each launch; the Python side
  // calls it earlier, before any launch or CUDA-graph capture, and keeps the caller's existing path if it fails. The
  // shared-memory carveout is left to the driver: a maximal one leaves too little L1 for the in-flight weight loads.
  static void configure(int64_t device_id) {
    using namespace host;
    static std::mutex mutex;
    static std::set<int64_t> configured;
    const std::lock_guard<std::mutex> lock(mutex);
    if (configured.count(device_id) != 0) return;
    try {
      const tvm::ffi::CUDADeviceGuard guard(static_cast<int>(device_id));
      CHECK_CUDA(cudaFuncSetAttribute(
          kernel(), cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(fp32_weight_gemm_detail::kSmemMax)));
      CHECK_CUDA(cudaFuncSetAttribute(kernel(), cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    } catch (...) {
      // A failed runtime call stays this thread's last error, and the next launch check (e.g. PyTorch's) would
      // report it as its own: clear it, as C10_CUDA_CHECK does, so the caller can fall back.
      (void)cudaGetLastError();
      throw;
    }
    configured.insert(device_id);
  }

  static int64_t smem_bytes(int64_t m, int64_t k, int64_t split, int64_t groups) {
    return fp32_weight_gemm_detail::make_layout<static_cast<uint32_t>(kRowTiles), kRows, sizeof(XT)>(
               static_cast<uint32_t>(m),
               static_cast<uint32_t>(k),
               static_cast<uint32_t>(split),
               static_cast<uint32_t>(groups))
        .total;
  }

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView out,
      const int64_t split,
      const int64_t groups) {
    using namespace host;
    using namespace fp32_weight_gemm_detail;

    auto M = SymbolicSize{"m"};
    auto N = SymbolicSize{"n"};
    auto K = SymbolicSize{"k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<XT>().with_device(device).verify(x);
    TensorMatcher({N, K}).with_dtype<fp32_t>().with_device(device).verify(w);
    TensorMatcher({M, N}).with_dtype<fp32_t>().with_device(device).verify(out);
    const int64_t m = M.unwrap();
    const int64_t n = N.unwrap();
    const int64_t k = K.unwrap();
    CHECK_HOST(split == 1 || split == 2 || split == 4 || split == 8 || split == 16) << "split = " << split;
    CHECK_HOST(m >= 1 && m < (1 << 20)) << "m = " << m;
    CHECK_HOST(n > 0 && n % R == 0 && n / R * split <= (1 << 20)) << "n = " << n << " must be a multiple of " << R;
    CHECK_HOST(k > 0 && k % (static_cast<int64_t>(kWarps) * kChunk * kDepth * split) == 0 && k < (1 << 24))
        << "k = " << k << " must be a multiple of " << kWarps * kChunk * kDepth * split;
    if constexpr (kF1h) {
      CHECK_HOST(groups >= 1 && m > (groups - 1) * kRows && m <= groups * kRows)
          << "m = " << m << " does not fill " << groups << " groups of " << kRows << " tokens";
    } else {
      CHECK_HOST(groups == 1 && m <= kRows) << "m = " << m << " exceeds " << kRows << " tokens";
    }
    CHECK_HOST(
        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0)
        << "x, w and out must be 16-B aligned";
    const uint32_t smem = smem_bytes(m, k, split, groups);
    CHECK_HOST(smem <= kSmemMax) << "shared memory " << smem << " B exceeds " << kSmemMax;

    const Params params{
        static_cast<float*>(out.data_ptr()),
        x.data_ptr(),
        static_cast<const float*>(w.data_ptr()),
        static_cast<uint32_t>(m),
        static_cast<uint32_t>(n),
        static_cast<uint32_t>(k),
        static_cast<uint32_t>(split),
        static_cast<uint32_t>(groups)};
    const auto dev = device.unwrap();
    configure(dev.device_id);
    const auto grid = static_cast<uint32_t>(n / R * split);
    if (split == 1) {
      LaunchKernel(grid, kThreads, dev, smem).config({.use_pdl = kUsePDL})(kernel(), params);
    } else {
      LaunchKernel(grid, kThreads, dev, smem)
          .config({.use_pdl = kUsePDL, .cluster_dim = dim3(static_cast<uint32_t>(split), 1, 1)})(kernel(), params);
    }
  }
};

}  // namespace sglang
