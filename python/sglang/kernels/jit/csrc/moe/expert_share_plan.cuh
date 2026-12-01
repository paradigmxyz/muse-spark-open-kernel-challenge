// Expert-sharing plan (rule: ops/moe/expert_share_plan.py). Kernel 1: histogram, then the last
// CTA plans in one warp. Kernel 2: maps each pair to this rank's slot or -1 and, if given a borrow buffer,
// copies the experts this rank borrows (the k-th into column k) from their owners and points their slots there.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

struct SharePlanParams {
  const int32_t* ids;
  const int64_t* addr;
  int32_t* local_ids;
  int64_t* slot_addr;
  int32_t *moves, *ws;
  int32_t n, rank, rows, max_moves, min_gain, move_cost;
  const int64_t *buf = nullptr, *nbytes = nullptr;  // optional borrow buffer [rows, cols], bytes per row
  int32_t cols = 0;
};

// Warp argmax of (key, idx), ties to the lower idx.
__device__ void warp_max(int32_t& key, int& idx) {
  for (int o = 16; o > 0; o >>= 1) {
    const int32_t k = __shfl_xor_sync(~0u, key, o);
    const int i = __shfl_xor_sync(~0u, idx, o);
    if (k > key || (k == key && i < idx)) key = k, idx = i;
  }
}

template <int G, int P>
__global__ void share_plan_kernel(const SharePlanParams p) {
  constexpr int E = G * P;
  __shared__ int32_t cnt[E], load[G], borrowed[P];
  __shared__ uint32_t avail[G], lent[G];  // bit masks: unused free slots (count 0), lent experts
  __shared__ bool last;
  for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += gridDim.x * blockDim.x)
    if (unsigned(p.ids[i]) < unsigned(E)) atomicAdd(&cnt[p.ids[i]], 1);
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x)
    if (cnt[e]) atomicAdd(&p.ws[e], cnt[e]);
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&p.ws[E], 1) == int(gridDim.x) - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = atomicExch(&p.ws[e], 0);
  if (threadIdx.x == 0) p.ws[E] = 0;
  __syncthreads();
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  for (int g = 0; g < G; ++g) {
    const int32_t c = lane < P ? cnt[g * P + lane] : 0;
    int32_t sum = c;
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    const uint32_t zero = __ballot_sync(~0u, lane < P && c == 0);
    if (lane == 0) load[g] = sum, avail[g] = zero, lent[g] = 0;
  }
  if (lane < P) borrowed[lane] = -1;
  __syncwarp();
  int nm = 0;
  for (; nm < p.max_moves; ++nm) {
    int32_t key = lane < G ? load[lane] : -1;
    int gmax = lane;
    warp_max(key, gmax);
    key = lane < G && lane != gmax && avail[lane] ? -load[lane] : INT32_MIN;  // least loaded helper
    int h = lane;
    warp_max(key, h);
    if (key == INT32_MIN) break;
    const int32_t gap = load[gmax] - load[h] - p.move_cost;
    const int32_t c = lane < P ? cnt[gmax * P + lane] : 0;
    int32_t gain = lane < P && !(lent[gmax] >> lane & 1u) && c > 0 && c < gap ? min(c, gap - c) : -1;
    int s = lane;
    warp_max(gain, s);
    if (gain < 0 || gain < p.min_gain) break;
    if (lane == 0) {
      const int e = gmax * P + s, slot = __ffs(avail[h]) - 1;
      load[gmax] -= cnt[e];
      load[h] += cnt[e] + p.move_cost;
      lent[gmax] |= 1u << s;
      avail[h] &= ~(1u << slot);
      if (h == p.rank) borrowed[slot] = e;
      int32_t* row = p.moves + 4 * nm;
      row[0] = e, row[1] = gmax, row[2] = h, row[3] = slot;
    }
    __syncwarp();
  }
  const int end = 4 * p.max_moves;  // pad rows with -1; last row is (num_moves, 0, 0, 0)
  for (int i = 4 * nm + lane; i < end + 4; i += 32) p.moves[i] = i < end ? -1 : i == end ? nm : 0;
  __syncwarp();
  if (lane < P) {
    const int e = borrowed[lane] >= 0 ? borrowed[lane] : p.rank * P + lane;
    for (int k = 0; k < p.rows; ++k) p.slot_addr[k * P + lane] = p.addr[k * E + e];
  }
}

template <int G, int P>
__global__ void share_map_kernel(const SharePlanParams p) {
  constexpr int E = G * P;
  __shared__ int32_t slot_of[E];
  for (int e = threadIdx.x; e < E; e += blockDim.x) slot_of[e] = e / P == p.rank ? e % P : -1;
  __syncthreads();
  if (threadIdx.x == 0)
    for (int i = 0; i < p.moves[4 * p.max_moves]; ++i) {
      const int32_t* row = p.moves + 4 * i;
      if (row[1] == p.rank) slot_of[row[0]] = -1;
      if (row[2] == p.rank) slot_of[row[0]] = row[3];
    }
  __syncthreads();
  const int64_t tid = blockIdx.x * blockDim.x + threadIdx.x, stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < p.n; i += stride) p.local_ids[i] = unsigned(p.ids[i]) < unsigned(E) ? slot_of[p.ids[i]] : -1;
  for (int i = 0, k = 0; p.buf && i < p.moves[4 * p.max_moves] && k < p.cols; ++i) {
    const int32_t* row = p.moves + 4 * i;
    if (row[2] != p.rank) continue;
    for (int r = 0; r < p.rows; ++r) {
      const int64_t src = p.addr[int64_t(r) * E + row[0]], dst = p.buf[r * p.cols + k], bytes = p.nbytes[r];
      if (tid == 0) p.slot_addr[r * P + row[3]] = dst;
      if (((src | dst | bytes) & 15) == 0) {  // the source is across NVLink: 4 loads in flight per thread
        const uint4* a = reinterpret_cast<const uint4*>(src);
        uint4* b = reinterpret_cast<uint4*>(dst);
        int64_t j = tid;
        for (; j + 3 * stride < bytes / 16; j += 4 * stride) {
          const uint4 x0 = a[j], x1 = a[j + stride], x2 = a[j + 2 * stride], x3 = a[j + 3 * stride];
          b[j] = x0, b[j + stride] = x1, b[j + 2 * stride] = x2, b[j + 3 * stride] = x3;
        }
        for (; j < bytes / 16; j += stride) b[j] = a[j];
      } else {
        for (int64_t j = tid; j < bytes; j += stride) reinterpret_cast<char*>(dst)[j] = reinterpret_cast<const char*>(src)[j];
      }
    }
    ++k;
  }
}

template <int G, int P>
struct ExpertSharePlanKernel {
  static_assert(G <= 8 && P <= 32);
  using TV = tvm::ffi::TensorView;
  static void run(TV ids, TV addr, TV local_ids, TV slot_addr, TV moves, TV ws, int64_t rank, int64_t min_gain,
                  int64_t move_cost, tvm::ffi::Optional<TV> buf, tvm::ffi::Optional<TV> nbytes) {
    using namespace host;
    auto T = SymbolicSize{"T"}, K = SymbolicSize{"K"}, R = SymbolicSize{"R"}, M = SymbolicSize{"M"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(dev).verify(ids).verify(local_ids);
    TensorMatcher({R, G * P}).with_dtype<int64_t>().with_device(dev).verify(addr);
    TensorMatcher({R, P}).with_dtype<int64_t>().with_device(dev).verify(slot_addr);
    TensorMatcher({M, 4}).with_dtype<int32_t>().with_device(dev).verify(moves);
    TensorMatcher({G * P + 1}).with_dtype<int32_t>().with_device(dev).verify(ws);
    const int64_t n = T.unwrap() * K.unwrap();
    RuntimeCheck(R.unwrap() <= 8 && M.unwrap() <= 9 && rank < G && n < INT32_MAX && move_cost < (1 << 24), "bad args");
    auto i32 = [](TV t) { return static_cast<int32_t*>(t.data_ptr()); };
    auto i64 = [](TV t) { return static_cast<int64_t*>(t.data_ptr()); };
    SharePlanParams p{i32(ids), i64(addr), i32(local_ids), i64(slot_addr), i32(moves), i32(ws), int32_t(n), int32_t(rank),
                            int32_t(R.unwrap()), int32_t(M.unwrap() - 1), int32_t(min_gain), int32_t(move_cost)};
    if (buf.has_value()) {  // [R, cols] int64 addresses and [R] int64 bytes per row
      auto C = SymbolicSize{"cols"};
      TensorMatcher({R, C}).with_dtype<int64_t>().with_device(dev).verify(buf.value());
      TensorMatcher({R}).with_dtype<int64_t>().with_device(dev).verify(nbytes.value());
      p.buf = i64(buf.value()), p.nbytes = i64(nbytes.value()), p.cols = int32_t(C.unwrap());
    }
    LaunchKernel(uint32_t(std::min<int64_t>(64, n / 16384 + 1)), 1024, dev.unwrap())(share_plan_kernel<G, P>, p);
    const int64_t ctas = std::min<int64_t>(264, std::max<int64_t>(n / 2048 + 1, p.buf ? 32 : 0));
    if (n) LaunchKernel(uint32_t(ctas), 512, dev.unwrap())(share_map_kernel<G, P>, p);
  }
};

}  // namespace sglang
