// Muse Spark's row-layer K|V exchange (models/muse_spark.py, _forward_rows) in a captured CUDA graph. `table` is a row of
// CustomAllReduceV2's graph pointer table: every rank's packed block [K|V rows, the last query tile, its cached-window
// rows]. Each rank copies out of its peers' blocks only what its FA3 call and cache write read (byte copies of what the
// all-gather delivered): K / V of blocks low..rank from row lo, its heads' columns of every row, block rank - 1's tile,
// and every rank's cached-window rows.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

namespace sglang {

template <uint32_t kWorldSize>
struct RowKvParams {
  const uint8_t* const* table;
  uint8_t *kk, *kv, *mk, *mv, *tile, *halo;
  int rows, nkv, own, low, lo, tile_bytes, halo_bytes;
  uint32_t rank;
  device::distributed::PullWorkSpace<kWorldSize> ws;
};

template <uint32_t kWorldSize>
__global__ void __launch_bounds__(512) row_kv_pull(const __grid_constant__ RowKvParams<kWorldSize> p) {
  const device::distributed::Barrier<kWorldSize> barrier{p.ws.semaphores.data(), p.rank, /*num_arrives=*/2};
  barrier.arrive_relaxed(0);
  __syncthreads();
  const int lane = threadIdx.x & 31, rk = p.rank, vk = p.nkv / 16, vo = p.own / 16;
  for (int t = blockIdx.x * 16 + (threadIdx.x >> 5); t < (int)kWorldSize * p.rows; t += gridDim.x * 16) {
    const int j = t / p.rows, r = t % p.rows;
    const uint4* s = (const uint4*)(p.table[j] + (size_t)r * 2 * p.nkv);
    uint4* m[2] = {(uint4*)(p.mk + (size_t)t * p.own), (uint4*)(p.mv + (size_t)t * p.own)};
    if (j >= p.low && j <= rk && j * p.rows + r >= p.lo) {
      const size_t kr = ((size_t)(j - p.low) * p.rows + r) * p.nkv;
      for (int q = lane; q < 2 * vk; q += 32) {
        const uint4 v = s[q];
        const int h = q >= vk, c = q - h * vk;
        ((uint4*)((h ? p.kv : p.kk) + kr))[c] = v;
        if (c >= rk * vo && c < (rk + 1) * vo) m[h][c - rk * vo] = v;
      }
    } else {
      for (int q = lane; q < 2 * vo; q += 32) {
        const int h = q >= vo, c = q - h * vo;
        m[h][c] = s[h * vk + rk * vo + c];
      }
    }
  }
  const int nh = p.halo_bytes / 16, nt = rk > 0 ? p.tile_bytes / 16 : 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (int)kWorldSize * nh + nt; i += gridDim.x * blockDim.x) {
    if (i < (int)kWorldSize * nh) ((uint4*)p.halo)[i] = ((const uint4*)(p.table[i / nh] + p.rows * 2 * p.nkv + p.tile_bytes))[i % nh];
    else ((uint4*)p.tile)[i - kWorldSize * nh] = ((const uint4*)(p.table[rk - 1] + p.rows * 2 * p.nkv))[i - kWorldSize * nh];
  }
  __syncthreads();
  barrier.arrive_relaxed(1);
}

// Readers' pulls (gemm_ag.py pull_rows / pull_embed), bytes only. rows: row t of a DFLASH tap is rank t / rows's row
// t % rows (`table`: taps adjacent pointer-table rows), rows w0..w1 under the barrier above. embed: a row from the rank
// whose vocab shard holds its id (weights: no barrier) plus 0.0f, as stock's all-reduce of one owner and +0.0 rows does.
template <uint32_t kWorldSize>
struct PullRowsParams {
  const uint4* const* table;
  uint4* out;
  const void* ids;
  int taps, rows, width, n, w0, w1, is64;
};

template <bool kEmbed>
SGL_DEVICE void copy_row(const uint4* s, uint4* d, int width) {
  for (int c = threadIdx.x & 31; c < width; c += 32) {
    uint4 v = s ? s[c] : make_uint4(0u, 0u, 0u, 0u);
    if (kEmbed)
      for (int k = 0; k < 8; k++) ((__nv_bfloat16*)&v)[k] = __float2bfloat16(__bfloat162float(((__nv_bfloat16*)&v)[k]) + 0.0f);
    d[c] = v;
  }
}

template <uint32_t kWorldSize>
__global__ void __launch_bounds__(512) pull_rows(const __grid_constant__ PullRowsParams<kWorldSize> p, const __grid_constant__ device::distributed::PullWorkSpace<kWorldSize> ws, uint32_t rank) {
  const device::distributed::Barrier<kWorldSize> barrier{ws.semaphores.data(), rank, /*num_arrives=*/2};
  barrier.arrive_relaxed(0);
  __syncthreads();
  const int span = p.w1 - p.w0;
  for (int i = blockIdx.x * 16 + (threadIdx.x >> 5); i < p.taps * span; i += gridDim.x * 16) {
    const int tap = i / span, t = p.w0 + i % span, j = t / p.rows;
    copy_row<false>(p.table[tap * kWorldSize + j] + (size_t)(t - j * p.rows) * p.width, p.out + ((size_t)tap * p.n + t) * p.width, p.width);
  }
  __syncthreads();
  barrier.arrive_relaxed(1);
}

template <uint32_t kWorldSize>
__global__ void __launch_bounds__(512) pull_embed(const __grid_constant__ PullRowsParams<kWorldSize> p) {
  for (int r = blockIdx.x * 16 + (threadIdx.x >> 5); r < p.rows; r += gridDim.x * 16) {
    const int64_t id = r >= p.n ? -1 : p.is64 ? ((const int64_t*)p.ids)[r] : ((const int*)p.ids)[r];
    copy_row<true>(id >= 0 && id < p.w0 ? p.table[id / p.w1] + id % p.w1 * p.width : nullptr, p.out + (size_t)r * p.width, p.width);
  }
}

template <uint32_t kWorldSize>
struct MuseSparkRowKv {
  static void run(const host::distributed::CommunicatorRef comm, int64_t table, int64_t kk, int64_t kv, int64_t mk, int64_t mv, int64_t tile,
      int64_t halo, int64_t rows, int64_t nkv, int64_t own, int64_t low, int64_t lo, int64_t tile_bytes, int64_t halo_bytes, int64_t stream) {
    const auto& pull = comm.get()->get_pull_obj();
    const RowKvParams<kWorldSize> p{(const uint8_t* const*)table, (uint8_t*)kk, (uint8_t*)kv, (uint8_t*)mk, (uint8_t*)mv, (uint8_t*)tile,
        (uint8_t*)halo, (int)rows, (int)nkv, (int)own, (int)low, (int)lo, (int)tile_bytes, (int)halo_bytes, pull.rank,
        pull.get_workspace<kWorldSize>(0)};
    host::LaunchKernel(comm.get()->get_pull_blocks(), 512u, (cudaStream_t)stream)(row_kv_pull<kWorldSize>, p);
  }
  static void rows(const host::distributed::CommunicatorRef comm, int64_t table, int64_t out, int64_t taps, int64_t rows, int64_t width,
      int64_t n, int64_t w0, int64_t w1, int64_t stream) {
    const auto& pull = comm.get()->get_pull_obj();
    const PullRowsParams<kWorldSize> p{(const uint4* const*)table, (uint4*)out, nullptr, (int)taps, (int)rows, (int)width, (int)n, (int)w0, (int)w1, 0};
    host::LaunchKernel(comm.get()->get_pull_blocks(), 512u, (cudaStream_t)stream)(pull_rows<kWorldSize>, p, pull.get_workspace<kWorldSize>(0), pull.rank);
  }
  static void embed(int64_t table, int64_t ids, int64_t is64, int64_t out, int64_t rows, int64_t n, int64_t width, int64_t vocab, int64_t shard,
      int64_t stream) {
    const PullRowsParams<kWorldSize> p{(const uint4* const*)table, (uint4*)out, (const void*)ids, 1, (int)rows, (int)width, (int)n, (int)vocab, (int)shard, (int)is64};
    host::LaunchKernel(132u, 512u, (cudaStream_t)stream)(pull_embed<kWorldSize>, p);
  }
};

}
