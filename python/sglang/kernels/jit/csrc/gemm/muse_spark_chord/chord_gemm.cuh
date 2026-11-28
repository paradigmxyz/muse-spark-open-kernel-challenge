// Derived from DeepGEMM (https://github.com/deepseek-ai/DeepGEMM) by way of Chord
// (https://github.com/novitalabs/chord at 6199d44a), adapted for Muse Spark: SM90 W4A16
// grouped GEMM reading the WGS copies of NVFP4 experts (muse_spark_wgs/wgs_moe.cuh).
//
// DeepGEMM: MIT License, Copyright (c) 2025 DeepSeek.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this
// software and associated documentation files (the "Software"), to deal in the Software
// without restriction, including without limitation the rights to use, copy, modify,
// merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
// persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
// PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
// FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
// OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.
//
// Chord modifications: Licensed under the Apache License, Version 2.0; you may not use
// this file except in compliance with the License. You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0. Unless required by applicable law or agreed
// to in writing, software distributed under the License is distributed on an "AS IS"
// BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <type_traits>
#include <utility>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cuda/std/cstdint>

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/detail/helper_macros.hpp>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/arch/mma_sm90_gmma_ext.hpp>

#ifndef DG_TRAP_ONLY_DEVICE_ASSERT
#define DG_TRAP_ONLY_DEVICE_ASSERT(cond) \
do { \
    if (not (cond)) \
        asm("trap;"); \
} while (0)
#endif

#ifndef DG_STATIC_ASSERT
#define DG_STATIC_ASSERT(cond, ...) static_assert(cond, __VA_ARGS__)
#endif

namespace deep_gemm::math {

template <typename T>
CUTLASS_HOST_DEVICE T ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

template <typename T>
CUTLASS_HOST_DEVICE constexpr T constexpr_ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

template <typename T>
CUTLASS_HOST_DEVICE T align(T a, T b) {
    return ceil_div(a, b) * b;
}

template <typename T>
CUTLASS_HOST_DEVICE constexpr T constexpr_align(T a, T b) {
    return constexpr_ceil_div(a, b) * b;
}

}

namespace deep_gemm {

enum class GemmType {
    MGroupedContiguousWithPsumLayout = 5,
};

}

namespace deep_gemm::utils {

template <typename FuncT>
struct PatternVisitor {
    FuncT func;

    CUTLASS_HOST_DEVICE
    explicit PatternVisitor(FuncT&& func): func(std::forward<FuncT>(func)) {}

    CUTLASS_HOST_DEVICE
    auto operator [](const uint32_t& i) const {
        return func(i);
    }
};

}

namespace deep_gemm::tma {

template <uint32_t BLOCK_INNER, uint32_t BLOCK_OUTER,
          uint32_t kSwizzleMode,
          typename dtype_t,
          uint64_t kCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL)>
CUTLASS_DEVICE void
copy(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
     dtype_t* smem_ptr, const uint32_t& inner_idx, const uint32_t& outer_idx,
     const uint32_t& num_tma_multicast = 1) {
    constexpr uint32_t BLOCK_INNER_ATOM = kSwizzleMode == 0 ? BLOCK_INNER : kSwizzleMode / sizeof(dtype_t);
    if (num_tma_multicast == 1) {
        #pragma unroll
        for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM; ++ i) {
            cute::SM90_TMA_LOAD_2D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                         kCacheHint,
                                         smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM,
                                         inner_idx + i * BLOCK_INNER_ATOM, outer_idx);
        }
    } else {
        #if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))
            if (cute::block_rank_in_cluster() == 0) {
                #pragma unroll
                for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM; ++ i) {
                    cute::SM90_TMA_LOAD_MULTICAST_2D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                                           (1 << num_tma_multicast) - 1, static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                                                           smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM,
                                                           inner_idx + i * BLOCK_INNER_ATOM, outer_idx);
                }
            }
        #endif
    }
}

}

namespace deep_gemm::mma::sm90 {

template <int N_, typename MMA>
struct BF16MMARS {
    template <size_t ...Idx>
    CUTLASS_DEVICE static void call_fma_impl(uint32_t const* a, uint64_t const& desc_b, float* d, bool scale_d,
        cute::index_sequence<Idx...>) {
        using namespace cute::SM90::GMMA;
        MMA::fma(a[0], a[1], a[2], a[3], desc_b, d[Idx]..., (scale_d ? ScaleOut::One : ScaleOut::Zero));
    }

    CUTLASS_DEVICE static void wgmma(uint32_t const* a, uint64_t const& desc_b, float* d, bool scale_d) {
        call_fma_impl(a, desc_b, d, scale_d, cute::make_index_sequence<N_ / 2>{});
    }

    static constexpr int M = 64;
    static constexpr int N = N_;
    static constexpr int K = 16;
    static constexpr int kNumAccum = M * N / 128;
};

template <int N>
struct BF16MMASelectorRS {
    static constexpr auto select_mma() {
        using namespace cute::SM90::GMMA;
        constexpr auto kA = Major::K;
        constexpr auto kB = Major::K;
        if constexpr (N == 64) return MMA_64x64x16_F32BF16BF16_RS<kA, kB>();
        if constexpr (N == 80) return MMA_64x80x16_F32BF16BF16_RS<kA, kB>();
        if constexpr (N == 96) return MMA_64x96x16_F32BF16BF16_RS<kA, kB>();
        if constexpr (N == 112) return MMA_64x112x16_F32BF16BF16_RS<kA, kB>();
        if constexpr (N == 128) return MMA_64x128x16_F32BF16BF16_RS<kA, kB>();
    }

    static constexpr auto select_type() {
        return BF16MMARS<N, decltype(select_mma())>();
    }

    using type = decltype(select_type());
};

template <class PointerType>
CUTLASS_DEVICE cute::GmmaDescriptor
make_smem_desc(PointerType smem_ptr, const int& layout_type,
               const uint32_t& leading_byte_offset = 0,
               const uint32_t& stride_byte_offset = 1024) {
    cute::GmmaDescriptor desc;
    const auto uint_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    desc.bitfield.start_address_ = uint_ptr >> 4;
    desc.bitfield.layout_type_ = layout_type;
    desc.bitfield.leading_byte_offset_ = leading_byte_offset >> 4;
    desc.bitfield.stride_byte_offset_ = stride_byte_offset >> 4;
    desc.bitfield.base_offset_ = 0;
    return desc;
}

template <cute::SM90::GMMA::Major kMajorMode, uint32_t BLOCK_MN, uint32_t BLOCK_K, uint32_t kSwizzleMode, typename dtype_t>
CUTLASS_DEVICE
uint32_t advance_gmma_desc_lo(const uint32_t& base, const uint32_t& mn_idx, const uint32_t& k_idx, const uint32_t& offset = 0) {
    DG_STATIC_ASSERT(kMajorMode == cute::SM90::GMMA::Major::K, "K-major descriptors only");
    return base + (((offset + mn_idx * BLOCK_K + k_idx) * static_cast<uint32_t>(sizeof(dtype_t))) >> 4u);
}

}

namespace deep_gemm::epilogue::transform {

struct EpilogueIdentity {
    template <uint32_t STORE_BLOCK_N>
    CUTLASS_DEVICE static uint32_t apply_index_n(const uint32_t& n_idx) {
        return n_idx;
    }
};

}

namespace deep_gemm::ptx {

template <typename dtype_t>
struct SM90_U32x2_STSM_N {
    CUTLASS_DEVICE static void
    copy(dtype_t src_0, dtype_t src_1, void* smem_dst) {
        DG_STATIC_ASSERT(sizeof(dtype_t) == sizeof(uint32_t), "Invalid dtype");
        const uint32_t src[2] = {*reinterpret_cast<uint32_t*>(&src_0), *reinterpret_cast<uint32_t*>(&src_1)};
        asm volatile("stmatrix.sync.aligned.x2.m8n8.shared.b16.trans [%0], {%1, %2};\n"
                     :: "l"(__cvta_generic_to_shared(smem_dst)), "r"(src[0]), "r"(src[1]));
    }
};

CUTLASS_DEVICE uint4 ld_shared(const uint4* ptr) {
    uint4 ret;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w) : "l"(__cvta_generic_to_shared(ptr)));
    return ret;
}

CUTLASS_DEVICE uint32_t get_lane_idx() {
    uint32_t lane_id;
    asm ("mov.u32 %0, %%laneid;" : "=r"(lane_id));
    return lane_id;
}

CUTLASS_DEVICE void warpgroup_arrive() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

CUTLASS_DEVICE void warpgroup_commit_batch() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

CUTLASS_DEVICE void warpgroup_fence_operand(float& reg) {
    asm volatile("" : "+f"(reg) :: "memory");
}

template <int N>
CUTLASS_DEVICE void warpgroup_wait() {
    DG_STATIC_ASSERT(N >= 0 and N <= 7, "WGMMA wait: N must be in range [0, 7]");
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

}

namespace deep_gemm::sched {

template <GemmType kGemmType, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumSMs, bool kIsMulticastOnA>
static constexpr uint32_t get_num_1d_blocks_per_group() {
    uint32_t num_best_blocks = 0, min_usage = cute::numeric_limits<uint32_t>::max();
    for (const auto candidate: {8u, 16u}) {
        const auto usage = kIsMulticastOnA ?
            candidate * BLOCK_N + math::constexpr_ceil_div(kNumSMs, candidate) * BLOCK_M:
            candidate * BLOCK_M + math::constexpr_ceil_div(kNumSMs, candidate) * BLOCK_N;
        if (usage < min_usage)
            min_usage = usage, num_best_blocks = candidate;
    }
    return num_best_blocks;
}

template <GemmType kGemmType,
          uint32_t BLOCK_M, uint32_t BLOCK_N,
          uint32_t kNumGroups,
          uint32_t kNumMulticast, bool kIsMulticastOnA,
          uint32_t kNumSMs,
          uint32_t kNum1DBlocksPerGroup = get_num_1d_blocks_per_group<kGemmType, BLOCK_M, BLOCK_N, kNumSMs, kIsMulticastOnA>()>
struct Scheduler {
    DG_STATIC_ASSERT(kGemmType == GemmType::MGroupedContiguousWithPsumLayout, "psum layout only");

    int current_iter = -1;

    uint32_t num_m_blocks;
    uint32_t num_n_blocks;

    uint32_t num_blocks_in_group;
    bool is_peer_cta_alive = true;

    int* grouped_layout;
    uint32_t current_group_idx = 0;
    uint32_t last_psum_m = 0, current_psum_m, current_m_block_cumsum = 0;

    CUTLASS_DEVICE explicit Scheduler(const uint32_t& shape_m, const uint32_t& shape_n,
                                       const uint32_t& shape_k, int* grouped_layout = nullptr) {
        num_m_blocks = math::ceil_div(shape_m, BLOCK_M);
        num_n_blocks = math::ceil_div(shape_n, BLOCK_N);
        this->grouped_layout = grouped_layout;
        current_psum_m = grouped_layout[0];
        num_m_blocks = math::ceil_div(current_psum_m, BLOCK_M);
    }

    CUTLASS_DEVICE void get_swizzled_block_idx(const uint32_t& block_idx, uint32_t& m_block_idx, uint32_t& n_block_idx) {
        DG_STATIC_ASSERT(kNum1DBlocksPerGroup % kNumMulticast == 0, "Invalid group size");

        const auto primary_num_blocks = kIsMulticastOnA ? num_n_blocks : num_m_blocks;
        const auto secondary_num_blocks = kIsMulticastOnA ? num_m_blocks : num_n_blocks;
        const auto num_blocks_per_group = secondary_num_blocks * kNum1DBlocksPerGroup;
        const auto group_idx = block_idx / num_blocks_per_group;
        auto first_block_idx = group_idx * kNum1DBlocksPerGroup;
        auto in_group_idx = block_idx % num_blocks_per_group;
        num_blocks_in_group = min(kNum1DBlocksPerGroup, primary_num_blocks - first_block_idx);

        if (kNumMulticast > 1 and num_blocks_in_group % 2 != 0) {
            if (in_group_idx < (num_blocks_in_group ^ 1) * secondary_num_blocks) {
                num_blocks_in_group = num_blocks_in_group ^ 1;
            } else {
                in_group_idx = in_group_idx - (num_blocks_in_group ^ 1) * secondary_num_blocks;
                first_block_idx += num_blocks_in_group ^ 1;
                num_blocks_in_group = 1;
            }
        }

        if constexpr (kIsMulticastOnA) {
            m_block_idx = in_group_idx / num_blocks_in_group;
            n_block_idx = first_block_idx + in_group_idx % num_blocks_in_group;
        } else {
            m_block_idx = first_block_idx + in_group_idx % num_blocks_in_group;
            n_block_idx = in_group_idx / num_blocks_in_group;
        }
    }

    template <bool kWithGroupOffset>
    CUTLASS_DEVICE uint32_t get_global_idx(const uint32_t shape_dim, const uint32_t block_size,
                                             const uint32_t& block_idx, const uint32_t& m_block_idx = 0) {
        const auto offset = kWithGroupOffset ? current_group_idx : 0;
        return offset * shape_dim + block_idx * block_size;
    }

    CUTLASS_DEVICE bool get_next_block(uint32_t& m_block_idx, uint32_t& n_block_idx) {
        const auto next_block_idx = (++ current_iter) * kNumSMs + blockIdx.x;

        while (true) {
            if (next_block_idx < (current_m_block_cumsum + num_m_blocks) * num_n_blocks)
                break;

            if (++ current_group_idx == kNumGroups)
                return false;

            last_psum_m = math::align(current_psum_m, BLOCK_M);
            current_psum_m = grouped_layout[current_group_idx];
            current_m_block_cumsum += num_m_blocks;
            num_m_blocks = math::ceil_div(current_psum_m - last_psum_m, BLOCK_M);
        }

        get_swizzled_block_idx(next_block_idx - current_m_block_cumsum * num_n_blocks, m_block_idx, n_block_idx);

        m_block_idx += last_psum_m / BLOCK_M;
        return true;
    }

    CUTLASS_DEVICE bool is_tma_multicast_valid(const uint32_t& m_block_idx) const {
        return num_blocks_in_group != 1;
    }

    CUTLASS_DEVICE bool is_computation_valid(const uint32_t& m_block_idx, const uint32_t& m_offset) const {
        return m_offset + m_block_idx * BLOCK_M < current_psum_m;
    }
};

}

namespace deep_gemm {
#ifndef MUSE_CHORD_TAILSTEP
#define MUSE_CHORD_TAILSTEP 16
#endif
#ifndef MUSE_CHORD_TAILMIN
#define MUSE_CHORD_TAILMIN 64
#endif
__device__ __forceinline__ uint32_t chord_wgs_group(uint32_t bits, uint32_t factor) {
    uint32_t result;
    asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(result) : "r"(bits & 0x81c081c0u),"r"(factor));
    return result;
}
__device__ __forceinline__ uint32_t chord_marlin_scales(uint32_t codes) {
    uint32_t result = codes << 4;
    asm("mul.rn.bf16x2 %0,%0,%1;" : "+r"(result) : "r"(0x77807780u));
    asm("mul.rn.bf16x2 %0,%0,%1;" : "+r"(result) : "r"(0x77007700u));
    return result;
}
__device__ __forceinline__ float chord_silu_mul(float gate, float up) {
    float e, q, r;
    asm("mul.rn.f32 %0, %1, 0fBFB8AA3B;" : "=f"(e) : "f"(gate));
    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(e));
    asm("fma.rn.f32 %0, %1, 0f3E800000, 0f3E800000;" : "=f"(q) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %0;" : "+f"(q));
    asm("mul.rn.f32 %0, %0, 0f3E800000;" : "+f"(q));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(gate), "f"(q));
    asm("mul.rn.f32 %0, %0, %1;" : "+f"(r) : "f"(up));
    return r;
}
__device__ __forceinline__ uint32_t chord_silu_mul2(uint32_t gate, uint32_t up) {
    const auto g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gate));
    const auto u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&up));
    const auto r = __float22bfloat162_rn({chord_silu_mul(g.x, u.x), chord_silu_mul(g.y, u.y)});
    return *reinterpret_cast<const uint32_t*>(&r);
}

template <cute::SM90::GMMA::Major kMajorSFB,
          uint32_t SHAPE_M, uint32_t SHAPE_N, uint32_t SHAPE_K,
          uint32_t kNumGroups,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t kSwizzleAMode, uint32_t kSwizzleBMode, uint32_t kSwizzleDMode,
          uint32_t kNumStages,
          uint32_t kNumTMAThreads, uint32_t kNumMathThreads,
          uint32_t kNumTMAMulticast, bool kIsTMAMulticastOnA,
          uint32_t kNumSMs, GemmType kGemmType,
          typename epilogue_type_t,
          bool kIsW4A16 = false,
          uint32_t kScaleGroup = 0,
          uint32_t kNumCTAsPerSM = 1,
          bool kFuseSiLU = false,
          bool kWgsB = false>
CUTLASS_GLOBAL __launch_bounds__(kNumTMAThreads + kNumMathThreads, kNumCTAsPerSM) void
sm90_w4a16_gemm_impl(float* sfb, int* grouped_layout,
                     uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                     const __grid_constant__ cute::TmaDescriptor tensor_map_a,
                     const __grid_constant__ cute::TmaDescriptor tensor_map_b,
                     const __grid_constant__ cute::TmaDescriptor tensor_map_d,
                     const __grid_constant__ cute::TmaDescriptor tensor_map_sfa,
                     uint32_t* wgs_silu_out,
                     const __grid_constant__ cute::TmaDescriptor tensor_map_b2,
                     const __grid_constant__ cute::TmaDescriptor tensor_map_sfa2) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))
    DG_STATIC_ASSERT(kIsW4A16 and kMajorSFB == cute::SM90::GMMA::Major::K and SHAPE_M == 0 and
                     kGemmType == GemmType::MGroupedContiguousWithPsumLayout and
                     (kNumTMAMulticast == 1 or kIsTMAMulticastOnA) and
                     kSwizzleAMode == 128 and kSwizzleDMode == 128 and kWgsB and kNumCTAsPerSM == 1,
                     "the configuration chord_gemm.cuh instantiates");

    using TA = __nv_bfloat16;
    constexpr uint32_t COMPUTE_M = BLOCK_N;
    constexpr int MMA_N = BLOCK_M;
    using WGMMA = typename mma::sm90::BF16MMASelectorRS<MMA_N>::type;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    DG_STATIC_ASSERT(BLOCK_M <= 256, "keep BLOCK_M <= 256, if use w4a16.");
    DG_STATIC_ASSERT(BLOCK_N % WGMMA::M == 0, "keep BLOCK_N % WGMMA::M == 0, if use w4a16.");

    constexpr uint32_t kScaleSub = BLOCK_K / kScaleGroup;
    DG_STATIC_ASSERT(kScaleGroup > 0 and BLOCK_K % kScaleGroup == 0, "Invalid W4A16 scale group");
    DG_STATIC_ASSERT(kScaleGroup % WGMMA::K == 0, "Scale group must be a multiple of WGMMA::K (16)");

    DG_STATIC_ASSERT(not kFuseSiLU or (kIsW4A16 and BLOCK_N == 128 and BLOCK_M >= 64 and kNumMathThreads == 256 and
                                       kNumTMAThreads == 128 and kSwizzleDMode == 128 and
                                       (kNumTMAMulticast == 1 or kIsTMAMulticastOnA)),
                     "fused SiLU takes one 64-wide gate atom and one up atom per block");
    constexpr uint32_t kSiLUThreads = 96, kSiLUHandoffThreads = kNumMathThreads + kSiLUThreads;

    DG_STATIC_ASSERT(not kWgsB or (kIsW4A16 and BLOCK_N == 128 and BLOCK_K == 128 and
                                   kScaleGroup == 16 and kNumMathThreads == 256 and (kNumTMAMulticast == 1 or kIsTMAMulticastOnA)),
                     "WGS weights: two 64-row pieces per N block, half a 256-K stage per K block");

    shape_m = SHAPE_M != 0 ? SHAPE_M : shape_m;
    shape_n = SHAPE_N != 0 ? SHAPE_N : shape_n;
    shape_k = SHAPE_K != 0 ? SHAPE_K : shape_k;

    using TSF = uint8_t;
    static constexpr uint32_t SMEM_D_SIZE = math::constexpr_align(BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(__nv_bfloat16)), 1024u);
    static constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(TA);
    static constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K / 2;
    static constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE = kScaleSub * COMPUTE_M * sizeof(TSF);
    static constexpr uint32_t ALIGNED_SMEM_SFA_SIZE_PER_STAGE = math::constexpr_align(SMEM_SFA_SIZE_PER_STAGE, 128u);

    static constexpr uint32_t WGMMA_A_SIZE_PER_STAGE = WGMMA::M * BLOCK_K * sizeof(TA);
    DG_STATIC_ASSERT(WGMMA_A_SIZE_PER_STAGE <= SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE * kNumStages, "Memory Out of bound for WGMMA");

    const uint32_t num_total_k_blocks = math::ceil_div(shape_k, BLOCK_K);
    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = ptx::get_lane_idx();

    if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_a);
        cute::prefetch_tma_descriptor(&tensor_map_b);
        cute::prefetch_tma_descriptor(&tensor_map_sfa);
        cute::prefetch_tma_descriptor(&tensor_map_d);
        if constexpr (kNumGroups > 32) {
            cute::prefetch_tma_descriptor(&tensor_map_b2);
            cute::prefetch_tma_descriptor(&tensor_map_sfa2);
        }
    }
    __syncwarp();

    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    DG_STATIC_ASSERT(SMEM_D_SIZE % 1024 == 0, "Shared memory of A/B must be aligned to 1024 bytes");

    auto smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer);
    auto smem_a = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<TA*>(smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });
    constexpr uint32_t SMEM_SF_OFFSET = SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
    auto smem_sfa = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<TSF*>(smem_buffer + SMEM_SF_OFFSET + i * ALIGNED_SMEM_SFA_SIZE_PER_STAGE);
    });

    auto barrier_start_ptr = reinterpret_cast<Barrier*>(smem_buffer + SMEM_SF_OFFSET + kNumStages * ALIGNED_SMEM_SFA_SIZE_PER_STAGE);
    auto full_barriers     = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + i; });
    auto empty_barriers    = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + kNumStages + i; });

    DG_STATIC_ASSERT(kNumTMAMulticast <= 32, "Too many TMA multicast");
    if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++ i) {
            full_barriers[i]->init(1);
            empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads / 32);
        }

        cutlass::arch::fence_barrier_init();
    }

    (kNumTMAMulticast > 1) ? cute::cluster_sync() : __syncthreads();

    constexpr uint32_t kNumTMARegisters = 40;
    constexpr uint32_t kNumMathRegisters = 232;

    cudaGridDependencySynchronize();

    uint32_t m_block_idx, n_block_idx;
    auto scheduler = sched::Scheduler<kGemmType, BLOCK_M, BLOCK_N, kNumGroups, kNumTMAMulticast, kIsTMAMulticastOnA, kNumSMs * kNumCTAsPerSM>(shape_m, shape_n, shape_k, grouped_layout);

    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    if (warp_idx >= kNumMathThreads / 32) {
        cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();

        if (warp_idx == kNumMathThreads / 32 + 2 and cute::elect_one_sync()) {
            while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                const bool is_tma_multicast_valid = scheduler.is_tma_multicast_valid(m_block_idx);
                const uint32_t num_tma_multicast_a = (kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;
                DG_STATIC_ASSERT(kNumTMAMulticast <= 2, "Scheduler does not support > 2 TMA multicast");

                for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                    empty_barriers[stage_idx]->wait(phase ^ 1);

                    auto& full_barrier = *full_barriers[stage_idx];
                    const uint32_t k_idx = k_block_idx * BLOCK_K;
                    tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode, TA>(&tensor_map_a, &full_barrier,
                             smem_a[stage_idx], k_idx, scheduler.template get_global_idx<false>(shape_m, BLOCK_M, m_block_idx),
                             num_tma_multicast_a);
                    const uint32_t group_idx = scheduler.current_group_idx;
                    constexpr auto kHint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
                    const auto barrier = reinterpret_cast<uint64_t*>(&full_barrier);
                    const bool replica = kNumGroups > 32 and group_idx >= 32;
                    const auto expert = replica ? group_idx - 32 : group_idx;
                    const auto piece = static_cast<int>(
                        ((expert * (shape_n / 256) + n_block_idx / 2) * (shape_k / 256) + k_block_idx / 2) * 4 +
                        (n_block_idx % 2) * 2);
                    const auto half = static_cast<int>(k_block_idx % 2);
                    cute::SM90_TMA_LOAD_5D::copy(replica ? &tensor_map_b2 : &tensor_map_b, barrier, kHint,
                                                 smem_b[stage_idx], half * 8, 0, 0, 0, piece);
                    cute::SM90_TMA_LOAD_3D::copy(replica ? &tensor_map_sfa2 : &tensor_map_sfa, barrier, kHint,
                                                 smem_sfa[stage_idx], half * 16, 0, piece);
                    full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE +
                                                      SMEM_SFA_SIZE_PER_STAGE);
                }
            }

            cudaTriggerProgrammaticLaunchCompletion();

            if constexpr (kNumTMAMulticast > 1) {
                for (uint32_t i = 0; i < kNumStages; advance_pipeline(i))
                    empty_barriers[stage_idx]->wait(phase ^ 1);
            }
        }
        if constexpr (kFuseSiLU) {
            if (warp_idx != kNumMathThreads / 32 + 2) {
                const uint32_t helper = (warp_idx == kNumMathThreads / 32 + 3 ? 2 : warp_idx - kNumMathThreads / 32) * 32 + lane_idx;
                bool first = true;
                while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                    if (not first)
                        cutlass::arch::NamedBarrier::arrive(kSiLUHandoffThreads, 3);
                    first = false;
                    cutlass::arch::NamedBarrier::sync(kSiLUHandoffThreads, 2);
                    const uint32_t row0 = scheduler.template get_global_idx<false>(shape_m, BLOCK_M, m_block_idx);
                    const uint32_t col0 = (n_block_idx / 4) * 128 + (n_block_idx % 4) * 2;
                    #pragma unroll 1
                    for (uint32_t v = helper; v < BLOCK_M * 8; v += kSiLUThreads) {
                        const uint32_t row = v / 8, j = v % 8 / 4, s = v % 4;
                        const auto line = reinterpret_cast<const uint4*>(smem_d) + (j * BLOCK_M + row) * 8;
                        const uint4 g = line[(2 * s) ^ (row % 8)], u = line[(2 * s + 1) ^ (row % 8)];
                        uint32_t* out = wgs_silu_out + size_t(row0 + row) * 2048 + col0 + (2 * j + s / 2) * 8 + s % 2;
                        out[0] = chord_silu_mul2(g.x, u.x), out[32] = chord_silu_mul2(g.y, u.y);
                        out[64] = chord_silu_mul2(g.z, u.z), out[96] = chord_silu_mul2(g.w, u.w);
                    }
                }
            }
        }
    } else {
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);

        auto a_desc = mma::sm90::make_smem_desc(smem_a[0], 1);
        const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);

        DG_STATIC_ASSERT(COMPUTE_M == WGMMA::M * 2 and kNumMathThreads == 256, "one 64-row atom per warpgroup");
        const uint32_t wgs_row = (warp_idx % 4) * 8 + lane_idx / 4;
        const uint32_t wgs_code_offset = ((math_wg_idx * 64 + wgs_row) * 2 + (lane_idx % 4) / 2) * 2;
        const uint32_t wgs_scale_offset = math_wg_idx * 32 + wgs_row;
        const bool wgs_odd = lane_idx % 2;
        const uint32_t wgs_rot_lo = wgs_odd ? 13 : 0, wgs_rot_hi = wgs_odd ? 0 : 10;
        const uint32_t wgs_mask_hi = wgs_odd ? 0x001B001Bu : 0xFFFFFFFFu, wgs_mul_hi = wgs_odd ? 0x1084u : 1u;
        bool silu_first_block = true;

        while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
            DG_TRAP_ONLY_DEVICE_ASSERT(shape_n % 8 == 0);

            float final_accum[WGMMA::kNumAccum] = {0};
            constexpr uint32_t kNumWGMMAStoreThreads = kNumMathThreads;

            auto empty_barrier_arrive_stage = [&](uint32_t st) {
                if constexpr (kNumTMAMulticast == 1) {
                    lane_idx == 0 ? empty_barriers[st]->arrive() : void();
                } else {
                    auto target_cta = scheduler.is_peer_cta_alive ? lane_idx : cute::block_rank_in_cluster();
                    lane_idx < kNumTMAMulticast ? empty_barriers[st]->arrive(target_cta) : void();
                }
            };

            if (scheduler.is_computation_valid(m_block_idx, 0)) {
                constexpr uint32_t kNumK16 = BLOCK_K / WGMMA::K;
                constexpr uint32_t kOpsPerSub = kScaleGroup / WGMMA::K;
                constexpr uint32_t BLOCK_ATOM_K = kSwizzleAMode / sizeof(TA);
                constexpr uint32_t kChunks = 4;
                uint32_t frag[kNumK16], frag_hi[kNumK16], scale_0[kScaleSub], scale_1[kScaleSub];

                auto load_stage = [&]() {
                    full_barriers[stage_idx]->wait(phase);
                    const auto words = reinterpret_cast<const uint4*>(smem_b[stage_idx]) + wgs_code_offset;
                    #pragma unroll
                    for (uint32_t t = 0; t < 2; ++ t) {
                        const uint4 lo = ptx::ld_shared(words + t), hi = ptx::ld_shared(words + 128 + t);
                        frag[4 * t] = lo.x, frag[4 * t + 1] = lo.y, frag[4 * t + 2] = lo.z, frag[4 * t + 3] = lo.w;
                        frag_hi[4 * t] = hi.x, frag_hi[4 * t + 1] = hi.y, frag_hi[4 * t + 2] = hi.z, frag_hi[4 * t + 3] = hi.w;
                    }
                    const uint4 bytes = ptx::ld_shared(reinterpret_cast<const uint4*>(smem_sfa[stage_idx]) + wgs_scale_offset);
                    const uint32_t quads[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
                    #pragma unroll
                    for (uint32_t s = 0; s < kScaleSub; ++ s) {
                        const auto codes = __byte_perm(quads[s / 2], 0, s % 2 ? 0x4342u : 0x4140u) + 0x00780078u;
                        const auto pair = chord_marlin_scales(codes);
                        asm("{.reg .b16 l,h; mov.b32 {l,h}, %2; mov.b32 %0, {l,l}; mov.b32 %1, {h,h};}"
                            : "=r"(scale_0[s]), "=r"(scale_1[s]) : "r"(pair));
                    }
                };
                auto convert = [&](uint32_t* out, uint32_t rr) {
                    const uint32_t s = rr / kOpsPerSub;
                    const uint32_t words[2] = {frag[rr], frag_hi[rr]};
                    #pragma unroll
                    for (int w = 0; w < 2; ++ w) {
                        out[2 * w] = chord_wgs_group(__funnelshift_l(words[w], words[w], wgs_rot_lo), scale_0[s]);
                        out[2 * w + 1] = chord_wgs_group(
                            (__funnelshift_l(words[w], words[w], wgs_rot_hi) & wgs_mask_hi) * wgs_mul_hi, scale_1[s]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++ r)
                        asm volatile("" : "+r"(out[r]) :: "memory");
                };
                auto issue_n = [&](auto n, const uint32_t* op, uint32_t rr, uint32_t k_block_idx) {
                    using RS = typename mma::sm90::BF16MMASelectorRS<decltype(n)::value>::type;
                    const uint32_t k_elem = rr * WGMMA::K;
                    a_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<
                        cute::SM90::GMMA::Major::K, BLOCK_M, BLOCK_ATOM_K, kSwizzleAMode, TA>(
                        a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16), 0, k_elem % BLOCK_ATOM_K,
                        (k_elem / BLOCK_ATOM_K) * BLOCK_M * BLOCK_ATOM_K);
                    RS::wgmma(op, a_desc, final_accum, k_block_idx != 0 or rr != 0);
                };
                auto fence_accum = [&]() {
                    #pragma unroll
                    for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i)
                        ptx::warpgroup_fence_operand(final_accum[i]);
                };
                auto next_stage = [&]() {
                    stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
                    phase ^= stage_idx == 0;
                };

                constexpr uint32_t kChunk = kNumK16 / kChunks;
                DG_STATIC_ASSERT(kNumK16 % kChunks == 0 and kChunks % 2 == 0, "even chunk count");
                uint32_t sets[2][kChunk][4];
                auto keep_set = [&](uint32_t (&set)[kChunk][4]) {
                    #pragma unroll
                    for (uint32_t j = 0; j < kChunk; ++ j)
                        #pragma unroll
                        for (int r = 0; r < 4; ++ r)
                            asm volatile("" :: "r"(set[j][r]) : "memory");
                };
                fence_accum();
                uint32_t prev_stage = 0;
                auto block = [&](auto n, auto last, uint32_t k_block_idx) {
                    load_stage();
                    const uint32_t this_stage = stage_idx;
                    #pragma unroll
                    for (uint32_t c = 0; c < kChunks; ++ c) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kChunk; ++ j)
                            convert(sets[c % 2][j], c * kChunk + j);
                        ptx::warpgroup_arrive();
                        #pragma unroll
                        for (uint32_t j = 0; j < kChunk; ++ j)
                            issue_n(n, sets[c % 2][j], c * kChunk + j, k_block_idx);
                        ptx::warpgroup_commit_batch();
                        ptx::warpgroup_wait<1>();
                        if (c > 0 or k_block_idx > 0)
                            keep_set(sets[(c + 1) % 2]);
                        if (c == 0 and k_block_idx > 0)
                            empty_barrier_arrive_stage(prev_stage);
                    }
                    prev_stage = this_stage;
                    next_stage();
                    if constexpr (decltype(last)::value) {
                        ptx::warpgroup_wait<0>();
                        keep_set(sets[0]);
                        keep_set(sets[1]);
                        fence_accum();
                        empty_barrier_arrive_stage(this_stage);
                    }
                };
                auto k_blocks = [&](auto n) {
                    #pragma unroll 4
                    for (uint32_t k_block_idx = 0; k_block_idx + 1 < num_total_k_blocks; ++ k_block_idx)
                        block(n, cute::false_type{}, k_block_idx);
                    block(n, cute::true_type{}, num_total_k_blocks - 1);
                };
                constexpr uint32_t kTailStep = kWgsB ? MUSE_CHORD_TAILSTEP : 0, kTailMin = MUSE_CHORD_TAILMIN;
                DG_STATIC_ASSERT(kTailStep % 16 == 0 and kTailMin % 16 == 0 and kTailMin >= 64, "narrow tile widths");
                const uint32_t valid_rows = scheduler.current_psum_m - m_block_idx * BLOCK_M;
                auto narrow = [&](auto self, auto n) {
                    constexpr uint32_t kN = decltype(n)::value;
                    if constexpr (kTailStep == 0 or kN < kTailMin + kTailStep) {
                        k_blocks(n);
                    } else {
                        if (valid_rows > kN - kTailStep)
                            k_blocks(n);
                        else
                            self(self, cute::Int<kN - kTailStep>{});
                    }
                };
                narrow(narrow, cute::Int<MMA_N>{});
            } else {
                #pragma unroll
                for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                    full_barriers[stage_idx]->wait(phase);
                    empty_barrier_arrive_stage(stage_idx);
                }
            }

            constexpr uint32_t kNumElemBytes = sizeof(nv_bfloat16);
            constexpr uint32_t TMA_D_BLOCK_N = kSwizzleDMode / kNumElemBytes;
            DG_STATIC_ASSERT(BLOCK_M % 8 == 0, "Invalid swizzling atom");
            DG_STATIC_ASSERT(BLOCK_N % TMA_D_BLOCK_N == 0 and BLOCK_N / TMA_D_BLOCK_N <= 32,
                            "Unaligned TMA store or too many TMA store instructions");
            DG_STATIC_ASSERT(TMA_D_BLOCK_N % 8 == 0, "Invalid TMA block N");

            if constexpr (kFuseSiLU) {
                if (not silu_first_block)
                    cutlass::arch::NamedBarrier::sync(kSiLUHandoffThreads, 3);
                silu_first_block = false;
            } else {
                if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N)
                    cute::tma_store_wait<0>();
                cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);
            }

            const float expert_scale = sfb[scheduler.current_group_idx];
            #pragma unroll
            for (int i = 0; i < WGMMA::kNumAccum; ++i)
                final_accum[i] *= expert_scale;

            DG_STATIC_ASSERT(WGMMA::kNumAccum % 4 == 0, "Invalid STSM x2 vectorization");
            #pragma unroll
            for (auto i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
                constexpr uint32_t kNumBankGroupBytes = 16;
                auto row = i * 8 + lane_idx % 8;
                auto col = (warp_idx % 4) * 2 + lane_idx / 8;
                col ^= row % (kSwizzleDMode / 16);
                uint8_t* smem_ptr = reinterpret_cast<uint8_t*>(smem_d) + math_wg_idx * BLOCK_M * kSwizzleDMode +
                                    row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;

                ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy(
                    __float22bfloat162_rn({final_accum[i * 4 + 0], final_accum[i * 4 + 1]}),
                    __float22bfloat162_rn({final_accum[i * 4 + 2], final_accum[i * 4 + 3]}),
                    smem_ptr
                );
            }
            if constexpr (kFuseSiLU) {
                cutlass::arch::NamedBarrier::arrive(kSiLUHandoffThreads, 2);
                continue;
            }
            cute::tma_store_fence();
            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);

            DG_STATIC_ASSERT(kNumWGMMAStoreThreads >= BLOCK_N / TMA_D_BLOCK_N, "Too many TMA blocks");
            if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N) {
                auto in_block_n_offset = threadIdx.x * TMA_D_BLOCK_N;
                auto smem_ptr = smem_d + in_block_n_offset * BLOCK_M;
                auto n_idx = epilogue_type_t::apply_index_n<TMA_D_BLOCK_N>(n_block_idx * BLOCK_N + in_block_n_offset);
                auto m_idx = scheduler.template get_global_idx<false>(shape_m, BLOCK_M, m_block_idx);
                cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_ptr, n_idx, m_idx);
                cute::tma_store_arrive();
            }
            __syncwarp();
        }
    }
#endif
}

};

#pragma clang diagnostic pop

namespace sglang {

namespace muse_spark_chord {

inline PFN_cuTensorMapEncodeTiled_v12000 tma_encoder() {
    static auto encode=[]() {
        void* symbol=nullptr; cudaDriverEntryPointQueryResult status;
        host::RuntimeDeviceCheck(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&symbol,12000,cudaEnableDefault,&status));
        host::RuntimeCheck(status==cudaDriverEntryPointSuccess && symbol!=nullptr);
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(symbol);
    }();
    return encode;
}

inline CUtensorMap make_tma(void* ptr,CUtensorMapDataType dtype,int bytes,
                    uint64_t inner,uint64_t outer,uint32_t box_inner,uint32_t box_outer,int swizzle,uint64_t stride=0) {
    auto encode=tma_encoder();
    CUtensorMap map;
    uint64_t dims[2]={inner,outer},strides[1]={(stride ? stride : inner)*bytes};
    uint32_t box[2]={swizzle ? uint32_t(swizzle/bytes) : box_inner,box_outer},steps[2]={1,1};
    auto sw=swizzle==128?CU_TENSOR_MAP_SWIZZLE_128B:swizzle==64?CU_TENSOR_MAP_SWIZZLE_64B:swizzle==32?CU_TENSOR_MAP_SWIZZLE_32B:CU_TENSOR_MAP_SWIZZLE_NONE;
    auto result=encode(&map,dtype,2,ptr,dims,strides,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,sw,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    host::RuntimeCheck(result==CUDA_SUCCESS,"TMA encoding failed: ",int(result));
    return map;
}

inline void make_tma_wgs(void* ptr,uint64_t pieces,CUtensorMap& codes,CUtensorMap& scales) {
    auto encode=tma_encoder();
    const uint32_t steps[5]={1,1,1,1,1};
    {
        const uint64_t dims[5]={16,2,32,2,pieces},strides[4]={2048,64,4096,9216};
        const uint32_t box[5]={8,2,32,2,2};
        auto result=encode(&codes,CU_TENSOR_MAP_DATA_TYPE_UINT32,5,ptr,dims,strides,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,
                           CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        host::RuntimeCheck(result==CUDA_SUCCESS,"TMA encoding failed: ",int(result));
    }
    {
        const uint64_t dims[3]={32,32,pieces},strides[2]={32,9216};
        const uint32_t box[3]={16,32,2};
        auto result=encode(&scales,CU_TENSOR_MAP_DATA_TYPE_UINT8,3,static_cast<uint8_t*>(ptr)+8192,dims,strides,box,steps,
                           CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        host::RuntimeCheck(result==CUDA_SUCCESS,"TMA encoding failed: ",int(result));
    }
}

}

#ifndef MUSE_CHORD_MULTICAST
#define MUSE_CHORD_MULTICAST 2
#endif

#ifndef MUSE_CHORD_SLOTS
#define MUSE_CHORD_SLOTS 0
#endif

template <int BM, int BN, int BK, int Stages, int CTAs>
struct MuseSparkChordGemm {
  static constexpr int MathThreads = 256;
  static constexpr uint32_t kMulticast = MUSE_CHORD_MULTICAST;
  static constexpr int64_t kSlots = MUSE_CHORD_SLOTS ? MUSE_CHORD_SLOTS : 32;
  static constexpr int SMEM = ((BM * BN * 2 + 1023) / 1024) * 1024 +
                              Stages * (BM * BK * 2 + BN * BK / 2 + ((BK / 16 * BN + 127) / 128) * 128 + 16);

  struct Maps { CUtensorMap a, b, scale, b2, scale2; };

  static Maps wgs_maps(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView wr,
                       int64_t rows, int64_t n, int64_t k, int64_t x_stride) {
    host::RuntimeCheck(k==4096 && BN==128 && BK==128 && MathThreads==256 && CTAs==1);
    host::RuntimeCheck(w.numel()==int64_t(32)*(n/256)*16*4*9216,"WGS copy size");
    int sms=0;
    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,x.device().device_id));
    host::RuntimeCheck(sms==132,"This configuration targets the H200");
    Maps m;
    m.a=muse_spark_chord::make_tma(x.data_ptr(),CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,k,rows,BK,BM,128,x_stride);
    muse_spark_chord::make_tma_wgs(w.data_ptr(),32*(n/256)*16*4,m.b,m.scale);
    host::RuntimeCheck(wr.numel()==int64_t(kSlots)*(n/256)*16*4*9216,"WGS replica size");
    muse_spark_chord::make_tma_wgs(wr.data_ptr(),kSlots*(n/256)*16*4,m.b2,m.scale2);
    return m;
  }

  template <bool kFuseSiLU>
  static void launch_wgs(DLDevice device, tvm::ffi::TensorView gs, tvm::ffi::TensorView psum, int64_t rows,
                         int64_t n, int64_t k, const Maps& m, const CUtensorMap& d, uint32_t* mid) {
    auto kernel=deep_gemm::sm90_w4a16_gemm_impl<cute::SM90::GMMA::Major::K,0,0,4096,32+MUSE_CHORD_SLOTS,
        BM,BN,BK,128,0,128,Stages,128,MathThreads,kMulticast,(kMulticast>1),132,
        deep_gemm::GemmType::MGroupedContiguousWithPsumLayout,
        deep_gemm::epilogue::transform::EpilogueIdentity,true,16,CTAs,kFuseSiLU,true>;
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));
    host::LaunchKernel launch(132*CTAs,128+MathThreads,device,SMEM);
    if (kMulticast>1)
      launch.enable_cluster(dim3(kMulticast,1,1));
    launch(kernel,(float*)gs.data_ptr(),(int*)psum.data_ptr(),rows,n,k,m.a,m.b,d,m.scale,mid,m.b2,m.scale2);
  }

  static void run_wgs(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView wr, tvm::ffi::TensorView gs,
                      tvm::ffi::TensorView out, tvm::ffi::TensorView psum,
                      int64_t rows, int64_t n, int64_t k, int64_t x_stride, int64_t out_stride) {
    host::RuntimeCheck(n==4096 || n==8192);
    const Maps m=wgs_maps(x,w,wr,rows,n,k,x_stride);
    auto d=muse_spark_chord::make_tma(out.data_ptr(),CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,n,rows,BN,BM,128,out_stride);
    launch_wgs<false>(x.device(),gs,psum,rows,n,k,m,d,nullptr);
  }

  static void run_wgs_silu(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView wr, tvm::ffi::TensorView gs,
                           tvm::ffi::TensorView mid, tvm::ffi::TensorView psum, int64_t rows, int64_t k) {
    constexpr int64_t n=8192;
    host::RuntimeCheck(mid.size(0)>=rows && mid.size(1)==n/2 && mid.stride(0)==n/2,"mid layout");
    const Maps m=wgs_maps(x,w,wr,rows,n,k,k);
    auto d=muse_spark_chord::make_tma(mid.data_ptr(),CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,n/2,rows,BN/2,BM,128,n/2);
    launch_wgs<true>(x.device(),gs,psum,rows,n,k,m,d,static_cast<uint32_t*>(mid.data_ptr()));
  }

  static void probe_wgs(tvm::ffi::TensorView w) {
    CUtensorMap b,scale;
    muse_spark_chord::make_tma_wgs(w.data_ptr(),32*16*16*4,b,scale);
  }
};

}
