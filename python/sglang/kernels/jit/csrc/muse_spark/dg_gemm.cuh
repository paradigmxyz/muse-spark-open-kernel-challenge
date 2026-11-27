// D[M,N] = A[M,K] W[N,K]^T in bf16 with fp32 accumulation, sequential K (bitwise = cuBLAS's non-split-K GEMMs).
// Persistent TMA / WGMMA kernel after DeepGEMM's SM90 bf16 GEMM (headers from the environment), optionally fused
// with the all-gather of A: rows [s * Ts, (s + 1) * Ts) of A come from rank s, split into G groups of U rows.
// A and D are addressed as [srcs][M / srcs] rows (srcs 8: no tile spans two ranks' rows; TMA clips partial tiles).
// Three idle producer-group warps of every CTA multicast this rank's rows to every rank (itself included), group by
// group and within a group K-chunk by K-chunk (n_big chunks of chunk_k columns, then chunks of chunk_k / 2, so the
// work left after the last arrival is short). After each chunk every CTA fences its stores and adds 1 to
// flag[rank][g * C + j] on every rank; the TMA thread waits for flag == epoch * kNumSMs before loading chunk j of a
// group's rows. Tiles run in the host's m-block order (blocks needing only early groups first), so wave g overlaps
// group g's transfer. Each launch configuration has its own flags, epoch and exit counter, zeroed at setup: a launch
// waits for epoch + 1, and its last CTA to exit publishes that epoch (every CTA has read the old one by then).
#include <deep_gemm/impls/sm90_bf16_gemm.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
namespace MS_DG_NS {
using namespace deep_gemm;
using tvm::ffi::TensorView;
constexpr uint32_t kSenders = 96, kMaxBlocks = 128, kFlagRow = 128;  // flags per rank and launch config
struct Gather {
  const uint32_t* flags;  // local flag[8][kFlagRow], flag[s][g * C + j]; null: A complete at launch
  uint32_t* flags_mc;     // flag[rank][0] on the multicast mapping
  uint32_t* epoch;  // [epoch, CTAs exited]
  const uint4* own;       // this rank's rows
  uint8_t* own_mc;        // their place in A on the multicast mapping
  uint32_t rows, groups, group_rows, chunk_k, n_big, chunks;  // per rank: Ts, G, U; per group: C chunks
  uint32_t n_blocks, m_blocks, src_rows;  // tiles per m-block, m-blocks per source, rows per source in A
  uint8_t order[kMaxBlocks];  // m-blocks in launch order
  CUTLASS_DEVICE uint32_t col(uint32_t j) const {  // first column and width of chunk j
    return j <= n_big ? j * chunk_k : n_big * chunk_k + (j - n_big) * (chunk_k / 2);
  }
  CUTLASS_DEVICE uint32_t width(uint32_t j) const { return j < n_big ? chunk_k : chunk_k / 2; }
};
template <uint32_t kNumSMs>
CUTLASS_DEVICE void send_chunks(const Gather& g, uint32_t tid, uint32_t K) {
  for (uint32_t q = 0; q < g.groups; ++q) {
    const uint32_t r0 = q * g.group_rows, nr = min(g.group_rows, g.rows - r0);
    for (uint32_t j = 0; j < g.chunks; ++j) {
      const uint32_t cv = g.width(j) / 8, c0 = g.col(j) / 8, n = nr * cv;
      for (uint32_t i = blockIdx.x * kSenders + tid; i < n; i += kNumSMs * kSenders) {
        const uint32_t v = (r0 + i / cv) * (K / 8) + c0 + i % cv;
        mc_store_16B(g.own_mc + uint64_t(v) * 16, g.own[v]);
      }
      cutlass::arch::NamedBarrier::sync(kSenders, 1);
      if (tid == 0) {
        __threadfence_system();
        asm volatile("multimem.red.relaxed.sys.global.add.u32 [%0], 1;" ::"l"(g.flags_mc + q * g.chunks + j)
                     : "memory");
      }
    }
  }
}
// The TMA thread waits until every (rank, group) holding rows of [m0, m1) sent K-chunk j.
CUTLASS_DEVICE void wait_chunk(const Gather& g, uint32_t target, uint32_t m0, uint32_t m1, uint32_t j) {
  for (uint32_t s = m0 / g.rows; s <= (m1 - 1) / g.rows; ++s) {
    const uint32_t a = max(m0, s * g.rows) - s * g.rows, b = min(m1, s * g.rows + g.rows) - 1 - s * g.rows;
    for (uint32_t q = a / g.group_rows; q <= b / g.group_rows; ++q) {
      const uint32_t* f = g.flags + s * kFlagRow + q * g.chunks + j;
      spin_wait([&] {
        uint32_t v;
        asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
        return v == target;
      }, 120);
    }
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");  // the TMA reads after the acquire
}
template <uint32_t BM, uint32_t BN, uint32_t kStages, uint32_t kSwD, uint32_t kNumSMs>
__global__ void __launch_bounds__(128 + (BM == 64 ? 128 : BM == 192 ? 384 : 256), 1)
    dg_gemm_kernel(uint32_t shape_m, uint32_t shape_k, const __grid_constant__ Gather ar,
                   const __grid_constant__ cute::TmaDescriptor tensor_map_a,
                   const __grid_constant__ cute::TmaDescriptor tensor_map_b,
                   const __grid_constant__ cute::TmaDescriptor tensor_map_cd) {
  constexpr uint32_t BK = 64, kNumMathThreads = BM == 64 ? 128 : BM == 192 ? 384 : 256;
  using WGMMA = typename mma::sm90::BF16MMASelector<BN, cute::UMMA::Major::K, cute::UMMA::Major::K>::type;
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  constexpr uint32_t SMEM_D = math::constexpr_align(BM * BN * 2u, 1024u), SMEM_A = BM * BK * 2, SMEM_B = BN * BK * 2;
  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0), lane_idx = ptx::get_lane_idx();
  if (warp_idx == kNumMathThreads / 32 && cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(&tensor_map_a);
    cute::prefetch_tma_descriptor(&tensor_map_b);
    cute::prefetch_tma_descriptor(&tensor_map_cd);
  }
  __syncwarp();
  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto smem_d = reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer);
  auto smem_a = [&](uint32_t i) { return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + SMEM_D + i * SMEM_A); };
  auto smem_b = [&](uint32_t i) {
    return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + SMEM_D + kStages * SMEM_A + i * SMEM_B);
  };
  auto bars = reinterpret_cast<Barrier*>(smem_buffer + SMEM_D + kStages * (SMEM_A + SMEM_B));
  auto full_barriers = [&](uint32_t i) { return bars + i; };
  auto empty_barriers = [&](uint32_t i) { return bars + kStages + i; };
  if (warp_idx == kNumMathThreads / 32 + 1 && cute::elect_one_sync()) {
    for (uint32_t i = 0; i < kStages; ++i) {
      full_barriers(i)->init(1);
      empty_barriers(i)->init(kNumMathThreads / 32);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  sglang::device::PDLWaitPrimary<true>();  // own rows and the epoch come from earlier kernels
  const uint32_t num_tiles = shape_m * ar.n_blocks, num_k_blocks = math::ceil_div(shape_k, BK);
  uint32_t stage_idx = 0, phase = 0;
  auto advance = [&](uint32_t& k) {
    ++k;
    stage_idx = stage_idx == kStages - 1 ? 0 : stage_idx + 1;
    phase ^= stage_idx == 0;
  };
  if (warp_idx >= kNumMathThreads / 32) {
    cutlass::arch::warpgroup_reg_dealloc<kNumMathThreads == 384 ? 40 : 48>();
    if (warp_idx != kNumMathThreads / 32 + 2) {
      if (ar.flags != nullptr)  // warps 0, 1, 3 of the producer group
        send_chunks<kNumSMs>(ar, threadIdx.x - kNumMathThreads - (warp_idx == kNumMathThreads / 32 + 3) * 32,
                             shape_k);
    } else if (cute::elect_one_sync()) {
      const uint32_t e = ar.flags != nullptr ? (*ar.epoch + 1u) * kNumSMs : 0u;
      for (uint32_t t = blockIdx.x; t < num_tiles; t += kNumSMs) {
        const uint32_t blk = ar.order[t / ar.n_blocks], src = blk / ar.m_blocks, m_idx = blk % ar.m_blocks * BM;
        const uint32_t n_idx = t % ar.n_blocks * BN, m0 = src * ar.src_rows + m_idx;
        for (uint32_t k = 0, j = 0; k < num_k_blocks; advance(k)) {
          if (ar.flags != nullptr && k * BK == ar.col(j))
            wait_chunk(ar, e, m0, m0 + min(BM, ar.src_rows - m_idx), j++);
          empty_barriers(stage_idx)->wait(phase ^ 1);
          auto& full = *full_barriers(stage_idx);
          tma::copy<BK, BM, 128, cutlass::bfloat16_t, true>(&tensor_map_a, &full, smem_a(stage_idx), k * BK, m_idx, 1,
                                                            src);
          tma::copy<BK, BN, 128, cutlass::bfloat16_t>(&tensor_map_b, &full, smem_b(stage_idx), k * BK, n_idx, 1);
          full.arrive_and_expect_tx(SMEM_A + SMEM_B);
        }
      }
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<kNumMathThreads == 128 ? 248 : kNumMathThreads == 384 ? 152 : 224>();
    const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
    auto a_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::K, BM, BK, 128>(smem_a(0), math_wg_idx * WGMMA::M, 0);
    auto b_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::K, BN, BK, 128>(smem_b(0), 0, 0);
    const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
    const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);
    for (uint32_t t = blockIdx.x; t < num_tiles; t += kNumSMs) {
      const uint32_t blk = ar.order[t / ar.n_blocks], src = blk / ar.m_blocks, m_idx = blk % ar.m_blocks * BM;
      const uint32_t n_idx = t % ar.n_blocks * BN;
      constexpr uint32_t WAVE_BLOCK_M = BM <= WGMMA::M ? BM : BM == 192 ? 192 : WGMMA::M * 2;
      float accum[WGMMA::kNumAccum * (BM / WAVE_BLOCK_M)] = {0};
      for (uint32_t k = 0; k < num_k_blocks; advance(k)) {
        const auto a_lo = a_desc_lo + stage_idx * (SMEM_A / 16), b_lo = b_desc_lo + stage_idx * (SMEM_B / 16);
        full_barriers(stage_idx)->wait(phase);
        for (uint32_t i = 0; i < WGMMA::kNumAccum * (BM / WAVE_BLOCK_M); ++i) ptx::warpgroup_fence_operand(accum[i]);
        ptx::warpgroup_arrive();
        for (uint32_t l = 0; l < BM / WAVE_BLOCK_M; ++l) {
          for (uint32_t kk = 0; kk < BK / WGMMA::K; ++kk) {
            a_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::K, BM, BK, 128, nv_bfloat16>(
                a_lo, l * WAVE_BLOCK_M, kk * WGMMA::K, 0);
            b_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::K, BN, BK, 128, nv_bfloat16>(
                b_lo, 0, kk * WGMMA::K, 0);
            WGMMA::wgmma(a_desc, b_desc, accum + WGMMA::kNumAccum * l, 1);
          }
        }
        ptx::warpgroup_commit_batch();
        for (uint32_t i = 0; i < WGMMA::kNumAccum * (BM / WAVE_BLOCK_M); ++i) ptx::warpgroup_fence_operand(accum[i]);
        ptx::warpgroup_wait<0>();
        if (lane_idx == 0) empty_barriers(stage_idx)->arrive();
      }
      constexpr uint32_t TMA_D_BLOCK_N = kSwD / 2, WGMMA_M_PER_WARP = WGMMA::M / 4;
      static_assert(BN % TMA_D_BLOCK_N == 0 && BN / TMA_D_BLOCK_N <= 32 && WGMMA::kNumAccum % 4 == 0);
      if (threadIdx.x < BN / TMA_D_BLOCK_N) cute::tma_store_wait<0>();
      cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);
      for (uint32_t l = 0; l < BM / WAVE_BLOCK_M; ++l) {
        auto acc = accum + WGMMA::kNumAccum * l;
        for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i) {
          constexpr uint32_t kBG = 16;
          const uint32_t atom = i / (TMA_D_BLOCK_N / 8), in_atom = i % (TMA_D_BLOCK_N / 8);
          const uint32_t bgi = in_atom + lane_idx * (kSwD / kBG);
          constexpr bool kShort = kSwD / kBG == 8;
          const uint32_t row = kShort ? in_atom / 8 + lane_idx : bgi / 8;
          uint32_t col = kShort ? in_atom : bgi % 8;
          col ^= row % (kSwD / 16);
          uint8_t* p = reinterpret_cast<uint8_t*>(smem_d) + warp_idx * (WGMMA_M_PER_WARP * kSwD) +
                       l * WAVE_BLOCK_M * kSwD + atom * BM * kSwD + row * (kBG * 8) + col * kBG;
          ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy(__float22bfloat162_rn({acc[i * 4], acc[i * 4 + 1]}),
                                                     __float22bfloat162_rn({acc[i * 4 + 2], acc[i * 4 + 3]}), p);
        }
      }
      cute::tma_store_fence();
      cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);
      if (threadIdx.x < BN / TMA_D_BLOCK_N) {
        const uint32_t off = threadIdx.x * TMA_D_BLOCK_N;
        cute::SM90_TMA_STORE_3D::copy(&tensor_map_cd, smem_d + off * BM, n_idx + off, m_idx, src);
        cute::tma_store_arrive();
      }
      __syncwarp();
    }
  }
  if (ar.flags != nullptr) {
    __syncthreads();
    uint32_t done = 0;
    if (threadIdx.x == 0)
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(done) : "l"(ar.epoch + 1) : "memory");
    if (threadIdx.x == 0 && done == kNumSMs - 1) {
      ar.epoch[1] = 0u;
      ar.epoch[0] += 1u;
    }
  }
}
// batch 0: a 2D map; otherwise 3D [batch][outer][inner]
inline void dg_map(CUtensorMap* m, const void* p, uint64_t inner, uint64_t outer, uint64_t batch, uint32_t bi,
                   uint32_t bo, int swz) {
  static const auto enc = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  const cuuint64_t dims[3] = {inner, outer, batch}, strides[2] = {inner * 2, inner * outer * 2};
  const cuuint32_t box[3] = {bi, bo, 1}, estr[3] = {1, 1, 1};
  const auto s = swz == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : swz == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B;
  const int r = enc == nullptr ? -1 : int(enc(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, batch ? 3 : 2, const_cast<void*>(p), dims,
                                              strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, s,
                                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  sglang::host::RuntimeCheck(r == 0, "dg_gemm: tensor map ", r);
}
template <uint32_t BM, uint32_t BN, uint32_t kStages, uint32_t kSwD, uint32_t kNumSMs>
void dg_launch(TensorView a, TensorView w, TensorView d, Gather& g, uint32_t srcs) {
  const uint32_t M = a.size(0), K = a.size(1), N = w.size(0), sr = M / srcs, nm = (sr + BM - 1) / BM;
  constexpr uint32_t kThreads = 128 + (BM == 64 ? 128 : BM == 192 ? 384 : 256);
  constexpr uint32_t kSmem = (BM * BN * 2 + 1023) / 1024 * 1024 + kStages * (BM + BN) * 64 * 2 + kStages * 16;
  static_assert(kSmem <= 232448, "smem");
  sglang::host::RuntimeCheck(N % BN == 0 && sr * srcs == M && srcs * nm <= kMaxBlocks, "dg_gemm: tiles");
  g.n_blocks = N / BN, g.m_blocks = nm, g.src_rows = sr;
  // m-blocks ordered by the last row group they hold (stable)
  uint32_t n = 0;
  for (uint32_t q = 0; q < g.groups; ++q)
    for (uint32_t b = 0; b < srcs * nm; ++b) {
      const uint32_t r0 = b / nm * sr + b % nm * BM, r1 = b / nm * sr + std::min(b % nm * BM + BM, sr) - 1;
      const uint32_t end0 = (r0 / g.rows + 1) * g.rows - 1;
      const uint32_t key = g.flags == nullptr ? 0 : std::max(r1 % g.rows, std::min(end0, r1) % g.rows) / g.group_rows;
      if (key == q) g.order[n++] = uint8_t(b);
    }
  CUtensorMap ma, mb, mc;
  dg_map(&ma, a.data_ptr(), K, sr, srcs, 64, BM, 128);
  dg_map(&mb, w.data_ptr(), K, N, 0, 64, BN, 128);
  dg_map(&mc, d.data_ptr(), N, sr, srcs, kSwD / 2, BM, kSwD);
  auto kernel = dg_gemm_kernel<BM, BN, kStages, kSwD, kNumSMs>;
  sglang::host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  sglang::host::LaunchKernel(kNumSMs, kThreads, a.device(), kSmem).enable_pdl(true)(kernel, srcs * nm, K, g, ma, mb,
                                                                                    mc);
}
// a [M, K], w [N, K], d [M, N] bf16, K-contiguous. flags == 0: A is complete at launch; otherwise `own` holds this
// rank's rows of A, gathered into a (whose multicast address is a_mc) by the kernel itself in groups of group_rows.
// per_src: tiles never span two ranks' rows.
inline void dg_gemm(TensorView a, TensorView w, TensorView d, TensorView own, int64_t a_mc, int64_t flags,
                    int64_t flags_mc, TensorView epoch, int64_t rank, int64_t group_rows, int64_t chunk_k,
                    int64_t n_big, int64_t per_src, int64_t cfg) {
  const int64_t K = a.size(1), rows = own.size(0), rest = K - n_big * chunk_k;
  const int64_t chunks = chunk_k > 0 ? n_big + rest / std::max<int64_t>(chunk_k / 2, 1) : 0;
  const int64_t groups = (rows + std::max<int64_t>(group_rows, 1) - 1) / std::max<int64_t>(group_rows, 1);
  sglang::host::RuntimeCheck(K == w.size(1) && d.size(0) == a.size(0) && d.size(1) == w.size(0) && K % 64 == 0 &&
                                 (flags == 0 || (own.size(1) == K && rows * 8 == a.size(0) && group_rows >= 1 &&
                                                 chunk_k % 128 == 0 && rest >= 0 && rest % (chunk_k / 2) == 0 &&
                                                 groups * chunks <= kFlagRow)),
                             "dg_gemm: shapes");
  Gather g{reinterpret_cast<const uint32_t*>(flags), reinterpret_cast<uint32_t*>(flags_mc),
           static_cast<uint32_t*>(epoch.data_ptr()), static_cast<const uint4*>(own.data_ptr()),
           reinterpret_cast<uint8_t*>(a_mc) + rank * rows * K * 2, uint32_t(flags ? rows : a.size(0)),
           uint32_t(flags ? groups : 1), uint32_t(flags ? group_rows : a.size(0)), uint32_t(chunk_k),
           uint32_t(n_big), uint32_t(chunks), 0, 0, 0, {}};
  const uint32_t srcs = flags && per_src ? 8 : 1;
  switch (cfg) {
    case 0: return dg_launch<128, 192, 4, 128, 132>(a, w, d, g, srcs);
    case 1: return dg_launch<192, 192, 3, 128, 132>(a, w, d, g, srcs);
    default: return dg_launch<256, 144, 3, 32, 132>(a, w, d, g, srcs);
  }
}
}
