/// \file hopper_fp8_verify_attn.cuh
/// \brief Split-KV attention of a speculative verify block over an FP8 (E4M3) paged KV cache
/// with one row per page on Hopper: a few query positions per request, grouped query heads,
/// head_dim 64, causal or sliding-window. The output is bit-identical to FlashAttention-3's
/// for the same call (its single-warpgroup 64 x 128 tile with packed GQA, split and combine).

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cute/tensor.hpp>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/gemm/collective/builders/sm90_common.inl>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

namespace flash {
using namespace cute;
}
#include "../sparse_mla_q8kv8_prefill_sm90/dense_fp8_utils.h"
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace fp8_verify_attn {

using namespace cute;
using fp8 = cutlass::float_e4m3_t;
using bf16 = cutlass::bfloat16_t;

constexpr int kRows = 64;   // packed query rows of a tile
constexpr int kKeys = 128;  // keys of a block
constexpr int kDim = 64;
constexpr int kVtStages = 2;

using cutlass::gemm::collective::detail::ss_smem_selector;
using TiledMmaQK = decltype(make_tiled_mma(
    GMMA::ss_op_selector<fp8, fp8, float, Shape<Int<kRows>, Int<kKeys>, Int<kDim>>>()));
using TiledMmaPV = decltype(make_tiled_mma(
    GMMA::rs_op_selector<fp8, fp8, float, Shape<Int<kRows>, Int<kDim>, Int<kKeys>>, GMMA::Major::K, GMMA::Major::K>()));
// FA3's LDSM.T / STSM transpose of V (mainloop_fwd_sm90_tma_gmma_ws.hpp).
using S2RTiledCopyVt = decltype(make_tiled_copy(
    Copy_Atom<SM75_U16x8_LDSM_T, fp8>{},
    Layout<Shape<_32, _4, _1, _1>, Stride<_4, _1, _0, _0>>{},
    Layout<Shape<_2, _2, _1, _4>, Stride<_1, _2, _16, _4>>{}));
using R2STiledCopyV = decltype(make_tiled_copy(
    Copy_Atom<SM90_U32x4_STSM_N, fp8>{},
    Layout<Shape<_8, _4, _4, _1>, Stride<_4, _1, _32, _0>>{},
    Layout<Shape<_1, _4, _2, _2>, Stride<_0, _1, _4, _8>>{}));

template <int kStages>
struct Config {
  using SmemLayoutQ = decltype(tile_to_shape(
      ss_smem_selector<GMMA::Major::K, fp8, Int<kRows>, Int<kDim>>(), Shape<Int<kRows>, Int<kDim>>{}));
  using SmemLayoutK = decltype(tile_to_shape(
      ss_smem_selector<GMMA::Major::K, fp8, Int<kKeys>, Int<kDim>>(), Shape<Int<kKeys>, Int<kDim>, Int<kStages>>{}));
  // V as it is loaded (key-major rows), the same bytes viewed (dim, key) for the transpose, and
  // the transposed MMA operand.
  using SmemLayoutVLoad = SmemLayoutK;
  using SmemLayoutVt = decltype(tile_to_shape(
      ss_smem_selector<GMMA::Major::MN, fp8, Int<kDim>, Int<kKeys>>(),
      Shape<Int<kDim>, Int<kKeys>, Int<kStages>>{},
      Step<_2, _1, _3>{}));
  using SmemLayoutVtMma = decltype(tile_to_shape(
      ss_smem_selector<GMMA::Major::K, fp8, Int<kDim>, Int<kKeys>>(),
      Shape<Int<kDim>, Int<kKeys>, Int<kVtStages>>{},
      Step<_1, _2, _3>{}));
  struct SharedStorage {
    cute::array_aligned<fp8, cute::cosize_v<SmemLayoutVtMma>, 1024> v;
    cute::array_aligned<fp8, cute::cosize_v<SmemLayoutVt>, 1024> vt;
    cute::array_aligned<fp8, cute::cosize_v<SmemLayoutQ>, 1024> q;
    cute::array_aligned<fp8, cute::cosize_v<SmemLayoutK>, 1024> k;
  };
};

struct Params {
  const uint8_t* __restrict__ q;             // [total_q, q_heads, 64]
  const uint8_t* __restrict__ k;             // [slots, kv_heads, 64]
  const uint8_t* __restrict__ v;             // [slots, kv_heads, 64]
  const int32_t* __restrict__ page_table;    // [batch, page_table_width]
  const int32_t* __restrict__ cache_seqlens; // [batch]
  const int32_t* __restrict__ cu_seqlens_q;  // [batch + 1]
  float* __restrict__ o_partial;             // [splits, q_heads, total_q, 64]
  float* __restrict__ lse_partial;           // [splits, q_heads, total_q]
  bf16* __restrict__ out;                    // [total_q, q_heads, 64]
  int64_t page_table_width;
  int32_t batch, total_q, q_heads, kv_heads, num_splits, num_sm, window_left;
  float scale_log2;
};

// FA3's layout helpers (utils.h).
template <typename Layout0>
CUTLASS_DEVICE auto rowcol(Layout0 l) {
  return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)));
}

// FA3's transpose permutes the columns of V; this restores them in the output (utils.h).
template <typename Fragment>
CUTLASS_DEVICE void permute_output_fp8(Fragment& out) {
  Tensor frag = group_modes<1, 3>(out);  // ((2, 2, N / 8), (MMA_M, MMA_N))
  CUTLASS_PRAGMA_UNROLL
  for (int mi = 0; mi < size<1>(frag); ++mi) {
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < size<0, 1>(frag); ++j) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size<0, 2>(frag) / 2; ++i) {
        cutlass::swap(frag(make_coord(_1{}, j, 2 * i), mi), frag(make_coord(_0{}, j, 2 * i + 1), mi));
      }
    }
  }
}

template <bool zero_init, typename TiledMma, typename TA, typename TB, typename TC>
CUTLASS_DEVICE void gemm(TiledMma& tiled_mma, TA const& a, TB const& b, TC& c) {
  constexpr bool is_rs = !cute::is_base_of<cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeA>::value;
  if constexpr (is_rs) {
    warpgroup_fence_operand(const_cast<TA&>(a));
  }
  warpgroup_fence_operand(c);
  warpgroup_arrive();
  if constexpr (zero_init) {
    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
  }
  CUTLASS_PRAGMA_UNROLL
  for (int k_block = 0; k_block < size<2>(a); ++k_block) {
    cute::gemm(tiled_mma, a(_, _, k_block), b(_, _, k_block), c);
    tiled_mma.accumulate_ = GMMA::ScaleOut::One;
  }
  warpgroup_commit_batch();
  warpgroup_wait<0>();
  warpgroup_fence_operand(c);
  if constexpr (is_rs) {
    warpgroup_fence_operand(const_cast<TA&>(a));
  }
}

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem_src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

template <int kStages>
__global__ void __launch_bounds__(256, 2) tile_kernel(const Params p) {
  using C = Config<kStages>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& s = *reinterpret_cast<typename C::SharedStorage*>(smem_raw);
  const int tid = threadIdx.x;
  const int split = blockIdx.x, head = blockIdx.y, b = blockIdx.z;
  const int q_per_kv = p.q_heads / p.kv_heads;

  int total_blocks = 0;
  for (int i = 0; i < p.batch; ++i) {
    const int rows = (p.cu_seqlens_q[i + 1] - p.cu_seqlens_q[i]) * q_per_kv;
    total_blocks += ((rows + kRows - 1) / kRows) * ((p.cache_seqlens[i] + kKeys - 1) / kKeys);
  }
  const int blocks_per_sm = static_cast<int>(ceilf(float(total_blocks) * 1.1f * float(p.kv_heads) / float(p.num_sm)));
  const int q0 = p.cu_seqlens_q[b];
  const int seqlen_q = p.cu_seqlens_q[b + 1] - q0;
  const int seqlen_k_og = p.cache_seqlens[b];
  const int n_blocks_og = (seqlen_k_og + kKeys - 1) / kKeys;
  const int num_splits =
      p.num_splits == 1 ? 1 : max(min((n_blocks_og + blocks_per_sm - 1) / blocks_per_sm, p.num_splits), 1);

  int n_offset = 0, seqlen_k = seqlen_k_og;
  if (p.window_left >= 0) {
    n_offset = max(0, seqlen_k - seqlen_q - p.window_left);
    seqlen_k -= n_offset;
  }
  const int m_idx_max = (kRows - 1) / q_per_kv + 1;
  const int n_block_max = min((seqlen_k + kKeys - 1) / kKeys, (m_idx_max + seqlen_k - seqlen_q + kKeys - 1) / kKeys);
  const int per_split = n_block_max <= 0 ? 0 : (n_block_max + num_splits - 1) / num_splits;
  const int n_lo = split * per_split;
  const int n_hi = min(n_lo + per_split, n_block_max);

  auto lse_ptr = [&](int row) {
    const int qi = row / q_per_kv, hq = head * q_per_kv + row % q_per_kv;
    return p.lse_partial + (static_cast<int64_t>(split) * p.q_heads + hq) * p.total_q + q0 + qi;
  };
  if (split >= num_splits || n_hi <= n_lo) {  // no keys: -inf, as FA3's store_zero
    if (tid < kRows && tid / q_per_kv < seqlen_q) {
      *lse_ptr(tid) = -INFINITY;
    }
    return;
  }

  device::PDLTriggerSecondary<true>();  // the combine may queue up behind this grid
  Tensor sQ = make_tensor(make_smem_ptr(s.q.data()), typename C::SmemLayoutQ{});
  Tensor sK = make_tensor(make_smem_ptr(s.k.data()), typename C::SmemLayoutK{});
  Tensor sV = make_tensor(make_smem_ptr(s.v.data()), typename C::SmemLayoutVtMma{});

  if (tid < 128) {
    cutlass::arch::warpgroup_reg_dealloc<56>();
    Tensor sV_pi = as_position_independent_swizzle_tensor(sV);
    Tensor sVt_pi = as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(s.vt.data()), typename C::SmemLayoutVt{}));
    Tensor sVload = make_tensor(make_smem_ptr(s.vt.data()), typename C::SmemLayoutVLoad{});
    S2RTiledCopyVt s2r_tiled_copy_vt;
    R2STiledCopyV r2s_tiled_copy_v;
    auto s2r_thr_copy_vt = s2r_tiled_copy_vt.get_thread_slice(tid);
    auto r2s_thr_copy_v = r2s_tiled_copy_v.get_thread_slice(tid);
    Tensor tTranssVt_ = s2r_thr_copy_vt.partition_S(flat_divide(sVt_pi, Shape<_64, _8>{}));
    Tensor tTranssV_ = r2s_thr_copy_v.partition_D(flat_divide(sV_pi, Shape<_8, _16>{}));
    Tensor tTranssVt = group_modes<1, rank(tTranssVt_) - 1>(tTranssVt_);
    Tensor tTranssV = group_modes<1, rank(tTranssV_) - 1>(tTranssV_);
    auto transpose = [&](int n) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size<1>(tTranssVt); ++i) {
        Tensor tTransrV = make_fragment_like(tTranssV(_, _0{}, _0{}));
        Tensor tTransrV_64 = recast<uint2>(tTransrV);
        cute::copy(s2r_tiled_copy_vt, tTranssVt(_, i, n % kStages), tTransrV);
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < size(tTransrV_64); ++j) {
          const uint32_t upper = tTransrV_64[j].x;
          const uint32_t lower = tTransrV_64[j].y;
          tTransrV_64[j].x = __byte_perm(upper, lower, 0x6420);
          tTransrV_64[j].y = __byte_perm(upper, lower, 0x7531);
        }
        cute::copy(r2s_tiled_copy_v, tTransrV, tTranssV(_, i, n % kVtStages));
      }
    };
    const int quad = tid / 4, chunk = tid % 4, lane = tid % 32;
    const int32_t* page_table = p.page_table + b * p.page_table_width + n_offset;
    auto load_slot = [&](int n) { return page_table[min(n * kKeys + quad + 32 * chunk, seqlen_k - 1)]; };
    auto issue = [&](int n, int my_slot) {
      CUTLASS_PRAGMA_UNROLL
      for (int r = 0; r < 4; ++r) {
        const int64_t slot = __shfl_sync(0xffffffff, my_slot, (lane & ~3) | r);
        const int64_t offset = (slot * p.kv_heads + head) * kDim + chunk * 16;
        cp_async_16(&sK(quad + 32 * r, chunk * 16, n % kStages), p.k + offset);
        cp_async_16(&sVload(quad + 32 * r, chunk * 16, n % kStages), p.v + offset);
      }
    };
    int slots[kStages - 1];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kStages - 1; ++j) {
      slots[j] = n_hi - 1 - j >= n_lo ? load_slot(n_hi - 1 - j) : 0;
    }
    CUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      const int row = quad + 32 * r;
      const int qi = row / q_per_kv, hq = head * q_per_kv + row % q_per_kv;
      if (qi < seqlen_q) {
        cp_async_16(&sQ(row, chunk * 16), p.q + (static_cast<int64_t>(q0 + qi) * p.q_heads + hq) * kDim + chunk * 16);
      } else {
        *reinterpret_cast<int4*>(&sQ(row, chunk * 16)) = make_int4(0, 0, 0, 0);
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kStages - 1; ++j) {
      if (n_hi - 1 - j >= n_lo) {
        issue(n_hi - 1 - j, slots[j]);
      }
      cp_async_commit();
    }
    int next_slot = n_hi - kStages >= n_lo ? load_slot(n_hi - kStages) : 0;
    cp_async_wait<kStages - 2>();
    cutlass::arch::NamedBarrier::sync(128, 1);
    transpose(n_hi - 1);
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
    for (int n = n_hi - 1; n >= n_lo; --n) {
      cp_async_wait<kStages - 3>();
      cutlass::arch::NamedBarrier::sync(128, 1);
      if (n - 1 >= n_lo) {
        transpose(n - 1);
      }
      if (n - (kStages - 1) >= n_lo) {
        issue(n - (kStages - 1), next_slot);
      }
      cp_async_commit();
      if (n - kStages >= n_lo) {
        next_slot = load_slot(n - kStages);
      }
      cutlass::arch::fence_view_async_shared();
      __syncthreads();
    }
    return;
  }

  cutlass::arch::warpgroup_reg_alloc<200>();
  const int thread = tid - 128;
  TiledMmaQK mma_qk;
  TiledMmaPV mma_pv;
  auto thr_qk = mma_qk.get_thread_slice(thread);
  auto thr_pv = mma_pv.get_thread_slice(thread);
  Tensor cO = thr_pv.partition_C(make_identity_tensor(Shape<Int<kRows>, Int<kDim>>{}));
  Tensor cO_rc = make_tensor(cO.data(), rowcol(cO.layout()));
  auto wg_qk = mma_qk.get_slice(0);
  auto wg_pv = mma_pv.get_slice(0);
  Tensor tSrQ = wg_qk.partition_fragment_A(sQ);
  Tensor tSrK = wg_qk.partition_fragment_B(sK);
  Tensor tOrV = wg_pv.partition_fragment_B(sV);
  Tensor cS = thr_qk.partition_C(make_identity_tensor(Shape<Int<kRows>, Int<kKeys>>{}));
  Tensor cS_rc = make_tensor(cS.data(), rowcol(cS.layout()));

  Tensor tOrO = partition_fragment_C(mma_pv, Shape<Int<kRows>, Int<kDim>>{});
  Tensor tOrO_rc = make_tensor(tOrO.data(), rowcol(tOrO.layout()));
  float row_max[2], row_sum[2], scale[2];
  const float scale_log2 = p.scale_log2;
  int limit_right[2], limit_left[2];
  CUTLASS_PRAGMA_UNROLL
  for (int m = 0; m < 2; ++m) {
    const int qi = int(get<0>(cS_rc(m, 0))) / q_per_kv;
    limit_right[m] = min(qi + 1 + seqlen_k - seqlen_q, seqlen_k);
    limit_left[m] = p.window_left >= 0 ? qi + seqlen_k - seqlen_q - p.window_left : -(1 << 30);
  }
  const int mask_from = min(1 + seqlen_k - seqlen_q, seqlen_k);  // first key some row does not see
  const int mask_until = p.window_left >= 0 ? m_idx_max - 1 + seqlen_k - seqlen_q - p.window_left : -(1 << 30);

  __syncthreads();
  for (int n = n_hi - 1; n >= n_lo; --n) {
    const bool first = n == n_hi - 1;
    Tensor tSrS = partition_fragment_C(mma_qk, Shape<Int<kRows>, Int<kKeys>>{});
    gemm<true>(mma_qk, tSrQ, tSrK(_, _, _, n % kStages), tSrS);
    Tensor scores = make_tensor(tSrS.data(), rowcol(tSrS.layout()));

    if ((n + 1) * kKeys > mask_from || n * kKeys < mask_until) {  // causal / window / length mask
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < 2; ++m) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size<1>(scores); ++i) {
          const int key = n * kKeys + int(get<1>(cS_rc(m, i)));
          if (key >= limit_right[m] || key < limit_left[m]) {
            scores(m, i) = -INFINITY;
          }
        }
      }
    }

    constexpr int kCols = kKeys / 4;  // score columns of a row in this thread
    constexpr int kOutCols = kDim / 4;  // and its output columns
    static_assert(2 * kOutCols <= kCols);
    float mx[2], max_scaled[2];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCols; ++i) {
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < 2; ++m) {
        mx[m] = i == 0 ? scores(m, 0) : max(mx[m], scores(m, i));
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < 2; ++m) {
      const float prev = row_max[m];
      mx[m] = first ? mx[m] : max(prev, mx[m]);
      mx[m] = max(mx[m], __shfl_xor_sync(uint32_t(-1), mx[m], 2));
      mx[m] = max(mx[m], __shfl_xor_sync(uint32_t(-1), mx[m], 1));
      row_max[m] = mx[m];
      if (!first) {
        const float cur = mx[m] == -INFINITY ? 0.0f : mx[m];
        scale[m] = exp2f((prev - cur) * scale_log2);
      }
      max_scaled[m] = mx[m] == -INFINITY ? 0.f : mx[m] * scale_log2 - 8.0f;
    }
    constexpr int kLag = 3;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCols + kLag; ++i) {
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < 2; ++m) {
        if (i < kCols) {
          scores(m, i) = exp2f(scores(m, i) * scale_log2 - max_scaled[m]);
        }
        if (i == kLag) {
          row_sum[m] = first ? scores(m, 0) : __fmaf_rn(row_sum[m], scale[m], scores(m, 0));
        } else if (i > kLag) {
          row_sum[m] = row_sum[m] + scores(m, i - kLag);
        }
        if (!first && i % 2 == 0 && i / 2 < kOutCols) {
          tOrO_rc(m, i / 2) *= scale[m];
        }
      }
    }

    flash::permute_Cregs_fp8(tSrS);
    Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
    Tensor tOrP = make_tensor_like<fp8>(tOrP_acc);
    flash::convert_type_out(tOrP_acc, tOrP);
    if (first) {
      gemm<true>(mma_pv, tOrP, tOrV(_, _, _, n % kVtStages), tOrO);
    } else {
      gemm<false>(mma_pv, tOrP, tOrV(_, _, _, n % kVtStages), tOrO);
    }
    __syncthreads();
  }

  float lses[2];
  CUTLASS_PRAGMA_UNROLL
  for (int m = 0; m < 2; ++m) {
    float sum = row_sum[m];
    sum = sum + __shfl_xor_sync(uint32_t(-1), sum, 2);
    sum = sum + __shfl_xor_sync(uint32_t(-1), sum, 1);
    if (row_max[m] == -INFINITY) {
      row_max[m] = 0.f;
    }
    const float inv_sum = (sum == 0.f || sum != sum) ? 0.f : 1.f / sum;
    sum *= 1.f / 256.f;
    lses[m] = (sum == 0.f || sum != sum) ? -INFINITY : row_max[m] * (scale_log2 * float(M_LN2)) + __logf(sum);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size<1>(tOrO_rc); ++i) {
      tOrO_rc(m, i) *= inv_sum;
    }
  }
  permute_output_fp8(tOrO);
  const int first_col = 4 * (thread % 4);
  CUTLASS_PRAGMA_UNROLL
  for (int m = 0; m < 2; ++m) {
    const int row = int(get<0>(cO_rc(m, 0)));
    const int qi = row / q_per_kv, hq = head * q_per_kv + row % q_per_kv;
    if (qi < seqlen_q) {
      if (first_col == 0) {
        *lse_ptr(row) = lses[m];
      }
      float* o = p.o_partial + ((static_cast<int64_t>(split) * p.q_heads + hq) * p.total_q + q0 + qi) * kDim;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size<1>(tOrO_rc) / 4; ++i) {
        *reinterpret_cast<float4*>(o + 16 * i + first_col) =
            make_float4(tOrO_rc(m, 4 * i), tOrO_rc(m, 4 * i + 1), tOrO_rc(m, 4 * i + 2), tOrO_rc(m, 4 * i + 3));
      }
    }
  }
}

/// FA3's merge of a row's splits (flash_fwd_combine_kernel.h): sixteen lanes per output row,
/// lane l with the splits l, l + 16, ...; weights exp(lse - max) / sum with the sum reduced over
/// the lanes pairwise, then the weighted partial outputs added in split order.
template <int kSplitsPerLane>
__global__ void __launch_bounds__(256) combine_kernel(const Params p) {
  constexpr int kLoads = 8;  // partial outputs in flight per thread
  __shared__ float weights[16][16 * kSplitsPerLane];
  const int tid = threadIdx.x;
  const int local_row = tid / 16, lane = tid % 16;
  const int64_t rows = static_cast<int64_t>(p.q_heads) * p.total_q;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 16 + local_row;  // q_head * total_q + position
  const bool valid = row < rows;
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();  // what follows may queue up behind the merge
  float lse[kSplitsPerLane];
  float lse_max = -INFINITY;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kSplitsPerLane; ++i) {
    const int split = lane + 16 * i;
    lse[i] = valid && split < p.num_splits ? p.lse_partial[split * rows + row] : -INFINITY;
    lse_max = i == 0 ? lse[i] : max(lse_max, lse[i]);
  }
  CUTLASS_PRAGMA_UNROLL
  for (int offset = 8; offset > 0; offset /= 2) {
    lse_max = max(lse_max, __shfl_xor_sync(uint32_t(-1), lse_max, offset));
  }
  const float lse_max_cur = lse_max == -INFINITY ? 0.0f : lse_max;
  float lse_sum = 0.f;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kSplitsPerLane; ++i) {
    lse[i] = expf(lse[i] - lse_max_cur);
    lse_sum += lse[i];
  }
  CUTLASS_PRAGMA_UNROLL
  for (int offset = 8; offset > 0; offset /= 2) {
    lse_sum = lse_sum + __shfl_xor_sync(uint32_t(-1), lse_sum, offset);
  }
  const float inv_sum = (lse_sum == 0.f || lse_sum != lse_sum) ? 0.f : 1.f / lse_sum;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kSplitsPerLane; ++i) {
    weights[local_row][lane + 16 * i] = lse[i] * inv_sum;
  }
  __syncthreads();
  if (!valid) {
    return;
  }
  const float* partial = p.o_partial + row * kDim + lane * 4;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int first = 0; first < p.num_splits; first += kLoads) {
    float4 o[kLoads];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kLoads; ++j) {
      if (first + j < p.num_splits) {
        o[j] = *reinterpret_cast<const float4*>(partial + (first + j) * rows * kDim);
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kLoads; ++j) {
      if (first + j < p.num_splits) {
        const float weight = weights[local_row][first + j];
        if (weight > 0.f) {
          acc[0] = __fmaf_rn(weight, o[j].x, acc[0]);
          acc[1] = __fmaf_rn(weight, o[j].y, acc[1]);
          acc[2] = __fmaf_rn(weight, o[j].z, acc[2]);
          acc[3] = __fmaf_rn(weight, o[j].w, acc[3]);
        }
      }
    }
  }
  const int64_t hq = row / p.total_q, position = row % p.total_q;
  bf16* out = p.out + (position * p.q_heads + hq) * kDim + lane * 4;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < 4; ++i) {
    out[i] = bf16(acc[i]);
  }
}

template <int kStages>
struct HopperFp8VerifyAttn {
  static void run(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView cache_seqlens,
      const tvm::ffi::TensorView cu_seqlens_q,
      const tvm::ffi::TensorView o_partial,
      const tvm::ffi::TensorView lse_partial,
      const tvm::ffi::TensorView out,
      const int64_t window_left,
      const double scale_log2,
      const int64_t num_sm) {
    using namespace host;
    const auto p = Params{
        .q = static_cast<const uint8_t*>(q.data_ptr()),
        .k = static_cast<const uint8_t*>(k_cache.data_ptr()),
        .v = static_cast<const uint8_t*>(v_cache.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .cache_seqlens = static_cast<const int32_t*>(cache_seqlens.data_ptr()),
        .cu_seqlens_q = static_cast<const int32_t*>(cu_seqlens_q.data_ptr()),
        .o_partial = static_cast<float*>(o_partial.data_ptr()),
        .lse_partial = static_cast<float*>(lse_partial.data_ptr()),
        .out = static_cast<bf16*>(out.data_ptr()),
        .page_table_width = page_table.size(1),
        .batch = static_cast<int32_t>(page_table.size(0)),
        .total_q = static_cast<int32_t>(q.size(0)),
        .q_heads = static_cast<int32_t>(q.size(1)),
        .kv_heads = static_cast<int32_t>(k_cache.size(k_cache.dim() - 2)),
        .num_splits = static_cast<int32_t>(o_partial.size(0)),
        .num_sm = static_cast<int32_t>(num_sm),
        .window_left = static_cast<int32_t>(window_left),
        .scale_log2 = static_cast<float>(scale_log2),
    };
    const int smem = static_cast<int>(sizeof(typename Config<kStages>::SharedStorage));
    const auto kernel = tile_kernel<kStages>;
    RuntimeDeviceCheck(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    const cudaStream_t stream = LaunchKernel::resolve_device(q.device());
    LaunchKernel(dim3(p.num_splits, p.kv_heads, p.batch), 256, stream, smem)(kernel, p);
    const unsigned blocks = static_cast<unsigned>((static_cast<int64_t>(p.q_heads) * p.total_q + 15) / 16);
    const auto combine = [&](auto combine_kernel_of_width) {
      LaunchKernel(blocks, 256, stream).enable_pdl(true)(combine_kernel_of_width, p);
    };
    if (p.num_splits <= 16) {  // FA3's kernel widths: 16, 32, 64 or 128 splits
      combine(combine_kernel<1>);
    } else if (p.num_splits <= 32) {
      combine(combine_kernel<2>);
    } else if (p.num_splits <= 64) {
      combine(combine_kernel<4>);
    } else {
      combine(combine_kernel<8>);
    }
    RuntimeDeviceCheck(cudaGetLastError());
  }
};

}  // namespace fp8_verify_attn
}  // namespace sglang
