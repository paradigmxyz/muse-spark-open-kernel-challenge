// Muse Spark's sequence-split expert exchange in a captured CUDA graph: partial rows summed where they are. `table`:
// a row of CustomAllReduceV2's graph pointer table (every TP rank's address of its partial): no copy, no NCCL call.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

namespace sglang {

template <uint32_t kWorldSize>
struct PeerSumParams {
  const uint4* const* table;
  const int* ids;
  const uint8_t* rk;
  uint4* out;
  int rows, row0, M;
  uint32_t nloc, rank;
  device::distributed::PullWorkSpace<kWorldSize> ws;
};

// out = this rank's rows of the sum of the ranks' partials. A row is read only from the ranks its routes name (rk, else id / nloc);
// the others hold +0.0 there. Precision: bf16 partials added in FP32 in rank order, rounded to bf16 once, as stock's
// custom all-reduce does within its size cap (16 MiB by default); above it stock's NCCL bf16 ring rounds at every hop.
// Skipping a +0.0 term changes no bit (the initial value keeps the sign a zero sum of all kWorldSize terms has).
template <uint32_t kWorldSize>
__global__ void __launch_bounds__(1024, 1) peer_sum_rows(const __grid_constant__ PeerSumParams<kWorldSize> p) {
  const device::distributed::Barrier<kWorldSize> barrier{p.ws.semaphores.data(), p.rank, /*num_arrives=*/2};
  barrier.arrive_relaxed(0);
  __syncthreads();
  const int v = threadIdx.x % 512;
  for (int i = blockIdx.x * 2 + threadIdx.x / 512; i < p.rows; i += gridDim.x * 2) {
    const int t = p.row0 + i;
    uint4 o = make_uint4(0u, 0u, 0u, 0u);
    if (t < p.M) {
      uint32_t named = 0;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const uint32_t q = p.rk ? p.rk[t * 8 + k] : (uint32_t)p.ids[t * 8 + k] / p.nloc;
        if (q < kWorldSize) named |= 1u << q;
      }
      uint4 x[kWorldSize];
#pragma unroll
      for (uint32_t q = 0; q < kWorldSize; q++)
        if ((named >> q) & 1) x[q] = p.table[q][(size_t)t * 512 + v];
      float acc[8];
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j] = __uint_as_float(named == (1u << kWorldSize) - 1u ? 0x80000000u : 0u);
#pragma unroll
      for (uint32_t q = 0; q < kWorldSize; q++) {
        if (!((named >> q) & 1)) continue;
#pragma unroll
        for (int j = 0; j < 8; j++) acc[j] = __fadd_rn(acc[j], __bfloat162float(((const __nv_bfloat16*)&x[q])[j]));
      }
#pragma unroll
      for (int j = 0; j < 8; j++) ((__nv_bfloat16*)&o)[j] = __float2bfloat16(acc[j]);
    }
    p.out[(size_t)i * 512 + v] = o;
  }
  __syncthreads();
  barrier.arrive_relaxed(1);
}

template <uint32_t kWorldSize>
struct MuseSparkPeerSum {
  static void run(const host::distributed::CommunicatorRef comm, int64_t table, int64_t ids, int64_t ranks, int64_t out, int64_t rows,
      int64_t num_rows, int64_t num_local, int64_t stream) {
    const auto& pull = comm.get()->get_pull_obj();
    const PeerSumParams<kWorldSize> p{(const uint4* const*)table, (const int*)ids, (const uint8_t*)ranks, (uint4*)out, (int)rows, (int)(pull.rank * rows),
        (int)num_rows, (uint32_t)num_local, pull.rank, pull.get_workspace<kWorldSize>(0)};
    host::LaunchKernel(comm.get()->get_pull_blocks(), 1024u, (cudaStream_t)stream)(peer_sum_rows<kWorldSize>, p);
  }
};

}
