// SPDX-License-Identifier: Apache-2.0
// Expert swaps between EP ranks on SP prefill: deterministic plan, IPC push/pull, and ID remap.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kExperts = 256, kSlots = 32, kRanks = kExperts / kSlots, kMaxSwaps = 8, kThreads = 512;
constexpr int kPerm = 64, kPlanInts = kPerm + kExperts;
constexpr unsigned long long kWaitNs = 60ull * 1000 * 1000 * 1000;

template <bool kRelease>
__device__ void flip(unsigned* flag, unsigned from, unsigned to) {
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (unsigned old;; __nanosleep(256)) {
        if constexpr (kRelease)
            asm volatile("atom.release.sys.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(flag), "r"(from), "r"(to) : "memory");
        else
            asm volatile("atom.acquire.sys.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(flag), "r"(from), "r"(to) : "memory");
        if (old == from) return;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - start > kWaitNs) __trap();
    }
}

__device__ void copy_slot(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, int64_t bytes) {
    const int64_t vectors = bytes >> 4, stride = int64_t(gridDim.x) * kThreads;
#pragma unroll 4
    for (int64_t v = int64_t(blockIdx.x) * kThreads + threadIdx.x; v < vectors; v += stride)
        reinterpret_cast<uint4*>(dst)[v] = __ldcg(reinterpret_cast<const uint4*>(src) + v);
    if (blockIdx.x == 0)
        for (int64_t w = (vectors << 2) + threadIdx.x; w < (bytes >> 2); w += kThreads)
            reinterpret_cast<uint32_t*>(dst)[w] = __ldcg(reinterpret_cast<const uint32_t*>(src) + w);
}

__global__ void __launch_bounds__(kThreads) swap_plan_kernel(const int* __restrict__ ids, int64_t n, int* counts,
                                                             unsigned* done, int* l2p, int* p2l, int* plan,
                                                             int max_swaps, int cost) {
    __shared__ int count[kExperts], load[kRanks], taken[kRanks], chosen[kMaxSwaps][2], last, kept;
    __shared__ unsigned char moved[kExperts];
    __shared__ unsigned long long least[kThreads / 32];
    const int tid = threadIdx.x;
    for (int e = tid; e < kExperts; e += kThreads) count[e] = 0;
    __syncthreads();
    for (int64_t i = int64_t(blockIdx.x) * kThreads + tid; i < n; i += int64_t(gridDim.x) * kThreads)
        if (static_cast<unsigned>(ids[i]) < kExperts) atomicAdd(&count[ids[i]], 1);
    __syncthreads();
    for (int e = tid; e < kExperts; e += kThreads)
        if (count[e]) atomicAdd(&counts[e], count[e]);
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int e = tid; e < kExperts; e += kThreads) count[e] = __ldcg(&counts[e]), counts[e] = 0, moved[e] = 0;
    if (tid == 0) *done = 0, kept = 0;
    __syncthreads();
    if (tid < kRanks) {
        load[tid] = taken[tid] = 0;
        for (int s = 0; s < kSlots; ++s) load[tid] += count[tid * kSlots + s];
    }
    __syncthreads();
    int top = 0, best = 0;
    for (int r = 0; r < kRanks; ++r) top = max(top, load[r]);
    for (int k = 0; k < max_swaps; ++k) {
        int busy = 0, idle = 0;
        for (int r = 1; r < kRanks; ++r) busy = load[r] > load[busy] ? r : busy, idle = load[r] < load[idle] ? r : idle;
        const int gap = load[busy] - load[idle];
        unsigned long long key = ~0ull;
        for (int c = tid; c < kSlots * kSlots; c += kThreads) {
            const int a = busy * kSlots + (c >> 5), b = idle * kSlots + (c & 31), gain = count[a] - count[b];
            if (!moved[a] && !moved[b] && gain > 0 && gain < gap)
                key = min(key, (static_cast<unsigned long long>(abs(2 * gain - gap)) << 10) | c);
        }
        for (int offset = 16; offset; offset >>= 1) key = min(key, __shfl_xor_sync(~0u, key, offset));
        if ((tid & 31) == 0) least[tid >> 5] = key;
        __syncthreads();
        for (int w = 0; w < kThreads / 32; ++w) key = min(key, least[w]);
        if (key == ~0ull) break;
        const int a = busy * kSlots + int(key >> 5 & 31), b = idle * kSlots + int(key & 31);
        __syncthreads();
        if (tid == 0) {
            const int gain = count[a] - count[b];
            load[busy] -= gain, load[idle] += gain, count[a] -= gain, count[b] += gain;
            moved[a] = moved[b] = 1, ++taken[busy], ++taken[idle], chosen[k][0] = a, chosen[k][1] = b;
            int worst = 0;
            for (int r = 0; r < kRanks; ++r) worst = max(worst, load[r] + taken[r] * cost);
            if (top - worst > best) best = top - worst, kept = k + 1;
        }
        __syncthreads();
    }
    for (int p = tid; p < kExperts; p += kThreads) plan[kPerm + p] = p;
    __syncthreads();
    if (tid == 0) {
        plan[0] = kept;
        for (int k = 0; k < kept; ++k) {
            const int a = chosen[k][0], b = chosen[k][1], x = p2l[a], y = p2l[b];
            plan[1 + 4 * k] = a, plan[2 + 4 * k] = b, plan[3 + 4 * k] = a / kSlots, plan[4 + 4 * k] = b / kSlots;
            plan[kPerm + a] = b, plan[kPerm + b] = a, p2l[a] = y, p2l[b] = x, l2p[x] = b, l2p[y] = a;
        }
    }
}

struct Exchange {
    const int* plan;
    const int64_t* buffers;   // every rank's symmetric buffer, as this rank addresses it
    const int64_t* segments;  // [n, 2]: a tensor's address and its bytes a slot
    int num_segments, rank, regions;
    int64_t flag_bytes, region_bytes;
};

template <bool kPush>
__global__ void __launch_bounds__(kThreads) swap_exchange_kernel(const Exchange ex, int* ids, int64_t n) {
    __shared__ int perm[kExperts];
    const int swaps = min(ex.plan[0], ex.regions);
    if (!kPush && swaps == 0) return;
    for (int p = threadIdx.x; !kPush && p < kExperts; p += kThreads) perm[p] = ex.plan[kPerm + p];
    for (int k = 0; k < swaps; ++k) {
        const int* swap = ex.plan + 1 + 4 * k;
        const int side = swap[2] == ex.rank ? 0 : swap[3] == ex.rank ? 1 : -1;
        if (side < 0) continue;
        const int slot = swap[side] - ex.rank * kSlots, peer = kPush ? swap[3 - side] : ex.rank;
        uint8_t* region = reinterpret_cast<uint8_t*>(ex.buffers[peer]) + ex.flag_bytes + k * ex.region_bytes;
        unsigned* flag = reinterpret_cast<unsigned*>(ex.buffers[peer]) + k * gridDim.x + blockIdx.x;
        if (!kPush) {
            if (threadIdx.x == 0) flip<false>(flag, 1u, 0u);
            __syncthreads();
        }
        for (int s = 0; s < ex.num_segments; ++s) {
            const int64_t bytes = ex.segments[2 * s + 1];
            uint8_t* bank = reinterpret_cast<uint8_t*>(ex.segments[2 * s]) + slot * bytes;
            kPush ? copy_slot(region, bank, bytes) : copy_slot(bank, region, bytes);
            region += (bytes + 15) & ~int64_t(15);
        }
        if (kPush) {
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0) flip<true>(flag, 0u, 1u);
        }
    }
    if (kPush) return;
    __syncthreads();
    for (int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += int64_t(gridDim.x) * kThreads)
        if (static_cast<unsigned>(ids[i]) < kExperts) ids[i] = perm[ids[i]];
}

}  // namespace

#ifndef EXPERT_SWAP_CORE_ONLY
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>

namespace sglang {

using tvm::ffi::TensorView;

inline cudaStream_t muse_swap_stream(host::SymbolicDevice& device) {
    const DLDevice dev = device.unwrap();
    return static_cast<cudaStream_t>(TVMFFIEnvGetStream(dev.device_type, dev.device_id));
}

void muse_swap_plan(TensorView ids, TensorView counts, TensorView done, TensorView l2p, TensorView p2l,
                    TensorView plan, int64_t max_swaps, int64_t cost, int64_t blocks) {
    using host::TensorMatcher;
    host::SymbolicSize tokens{"tokens"};
    host::SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({tokens, 8}).with_dtype<int32_t>().with_device(device).verify(ids);
    for (TensorView t : {counts, l2p, p2l}) TensorMatcher({kExperts}).with_dtype<int32_t>().with_device(device).verify(t);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(done);
    TensorMatcher({kPlanInts}).with_dtype<int32_t>().with_device(device).verify(plan);
    host::RuntimeCheck(0 <= max_swaps && max_swaps <= kMaxSwaps && 0 <= cost && cost < (1 << 20) && 1 <= blocks &&
                       blocks <= 1024, "expert swap: up to 8 swaps, cost or grid out of range");
    swap_plan_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, muse_swap_stream(device)>>>(
        static_cast<const int*>(ids.data_ptr()), tokens.unwrap() * 8, static_cast<int*>(counts.data_ptr()),
        static_cast<unsigned*>(done.data_ptr()), static_cast<int*>(l2p.data_ptr()), static_cast<int*>(p2l.data_ptr()),
        static_cast<int*>(plan.data_ptr()), static_cast<int>(max_swaps), static_cast<int>(cost));
    host::RuntimeCheck(cudaGetLastError() == cudaSuccess, "expert swap plan launch failed");
}

void muse_swap_exchange(TensorView plan, TensorView buffers, TensorView segments, TensorView ids,
                        int64_t flag_bytes, int64_t region_bytes, int64_t regions, int64_t rank, int64_t blocks,
                        int64_t push) {
    using host::TensorMatcher;
    host::SymbolicSize ranks{"ranks"}, count{"segments"}, tokens{"tokens"};
    host::SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({kPlanInts}).with_dtype<int32_t>().with_device(device).verify(plan);
    TensorMatcher({ranks}).with_dtype<int64_t>().with_device(device).verify(buffers);
    TensorMatcher({count, 2}).with_dtype<int64_t>().with_device(device).verify(segments);
    TensorMatcher({tokens, 8}).with_dtype<int32_t>().with_device(device).verify(ids);
    host::RuntimeCheck(ranks.unwrap() == kRanks && 0 <= rank && rank < kRanks, "expert swap: 8 ranks");
    host::RuntimeCheck(1 <= regions && regions <= kMaxSwaps, "expert swap: 1..8 buffer regions");
    host::RuntimeCheck(1 <= blocks && blocks <= 1024 && flag_bytes >= kMaxSwaps * blocks * 4 && flag_bytes % 16 == 0 &&
                       region_bytes % 16 == 0, "expert swap: flags or regions too small or unaligned");
    const Exchange ex{static_cast<const int*>(plan.data_ptr()), static_cast<const int64_t*>(buffers.data_ptr()),
                      static_cast<const int64_t*>(segments.data_ptr()), static_cast<int>(count.unwrap()),
                      static_cast<int>(rank), static_cast<int>(regions), flag_bytes, region_bytes};
    const auto kernel = push ? swap_exchange_kernel<true> : swap_exchange_kernel<false>;
    kernel<<<static_cast<unsigned>(blocks), kThreads, 0, muse_swap_stream(device)>>>(
        ex, static_cast<int*>(ids.data_ptr()), tokens.unwrap() * 8);
    host::RuntimeCheck(cudaGetLastError() == cudaSuccess, "expert swap exchange launch failed");
}

}  // namespace sglang
#endif
