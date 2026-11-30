#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstring>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
static void check(cudaError_t err) {
 if (err != cudaSuccess) {
  cudaGetLastError();
  TORCH_CHECK(false, cudaGetErrorString(err));
 }
}
torch::Tensor ipc_empty(std::vector<int64_t> shape, int64_t device, bool fp32) {
 c10::cuda::CUDAGuard guard((c10::DeviceIndex)device);
 size_t bytes = fp32 ? 4 : 1;
 for (auto n : shape) { TORCH_CHECK(n > 0); bytes *= n; }
 void* ptr = nullptr;
 check(cudaMalloc(&ptr, bytes));
 auto opts = torch::TensorOptions().device(torch::kCUDA, device)
  .dtype(fp32 ? torch::kFloat32 : torch::kUInt8);
 return torch::from_blob(ptr, shape, [device](void* p) {
   c10::cuda::CUDAGuard guard((c10::DeviceIndex)device);
   cudaFree(p);
  }, opts);
}
std::vector<uint8_t> ipc_export(torch::Tensor bank) {
 c10::cuda::CUDAGuard guard(bank.device());
 TORCH_CHECK(bank.is_contiguous() && bank.storage_offset() == 0);
 cudaIpcMemHandle_t h;
 check(cudaIpcGetMemHandle(&h, bank.data_ptr()));
 const auto* p = reinterpret_cast<const uint8_t*>(&h);
 return std::vector<uint8_t>(p, p + sizeof(h));
}
int64_t ipc_open(std::vector<uint8_t> bytes, int64_t device) {
 c10::cuda::CUDAGuard guard((c10::DeviceIndex)device);
 cudaIpcMemHandle_t h;
 TORCH_CHECK(bytes.size() == sizeof(h));
 std::memcpy(&h, bytes.data(), sizeof(h));
 void* ptr = nullptr;
 check(cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess));
 return reinterpret_cast<int64_t>(ptr);
}
void ipc_close(int64_t ptr, int64_t device) {
 c10::cuda::CUDAGuard guard((c10::DeviceIndex)device);
 check(cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr)));
}
bool is_capturing(int64_t device) {
 c10::cuda::CUDAGuard guard((c10::DeviceIndex)device);
 cudaStreamCaptureStatus status;
 check(cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream().stream(), &status));
 return status != cudaStreamCaptureStatusNone;
}
template <typename Id>
__global__ void route_blocks(const Id* ids, int* local_pos, int* blocks, int nr) {
 __shared__ int hist[8][256];
 const int t = threadIdx.x, warp = t / 32, lane = t % 32;
 for (int w = 0; w < 8; ++w) hist[w][t] = 0;
 __syncthreads();
 const int i = blockIdx.x * 256 + t;
 const int e = i < nr ? (int)ids[i] : -1;
 const unsigned match = __match_any_sync(0xffffffffu, e);
 if (e >= 0 && e < 256 && lane == __ffs(match) - 1)
  hist[warp][e] = __popc(match);
 __syncthreads();
 if (i < nr) {
  int pos = -1;
  if (e >= 0 && e < 256) {
   pos = __popc(match & ((1u << lane) - 1));
   for (int w = 0; w < warp; ++w) pos += hist[w][e];
  }
  local_pos[i] = pos;
 }
 int sum = 0;
 for (int w = 0; w < 8; ++w) sum += hist[w][t];
 blocks[blockIdx.x * 256 + t] = sum;
}
__global__ void route_prefix(int* blocks, int* counts, int nb) {
 using Scan = cub::BlockScan<int, 256>;
 __shared__ typename Scan::TempStorage tmp;
 const int e = blockIdx.x, t = threadIdx.x;
 int carry = 0;
 for (int base = 0; base < nb; base += 256) {
  const int b = base + t, n = b < nb ? blocks[b * 256 + e] : 0;
  int prefix, total;
  Scan(tmp).ExclusiveSum(n, prefix, total);
  if (b < nb) blocks[b * 256 + e] = carry + prefix;
  carry += total;
  __syncthreads();
 }
 if (t == 0) counts[e] = carry;
}
void stable_hist(torch::Tensor ids, torch::Tensor local_pos, torch::Tensor blocks,
 torch::Tensor counts) {
 c10::cuda::CUDAGuard guard(ids.device());
 const int nr = ids.numel(), nb = (nr + 255) / 256;
 auto stream = c10::cuda::getCurrentCUDAStream().stream();
 TORCH_CHECK(blocks.numel() == nb * 256 && local_pos.numel() == nr);
 if (ids.scalar_type() == torch::kInt32)
  route_blocks<<<nb, 256, 0, stream>>>(ids.data_ptr<int>(), local_pos.data_ptr<int>(), blocks.data_ptr<int>(), nr);
 else {
  TORCH_CHECK(ids.scalar_type() == torch::kInt64);
  route_blocks<<<nb, 256, 0, stream>>>(ids.data_ptr<int64_t>(), local_pos.data_ptr<int>(), blocks.data_ptr<int>(), nr);
 }
 check(cudaGetLastError());
 route_prefix<<<256, 256, 0, stream>>>(blocks.data_ptr<int>(), counts.data_ptr<int>(), nb);
 check(cudaGetLastError());
}
struct AssignPick {
 long long peak, pair, load;
 int t;
};
struct AssignMin {
 __device__ AssignPick operator()(AssignPick a, AssignPick b) const {
  if (a.t < 0) return b;
  if (b.t < 0) return a;
  return a.peak != b.peak ? (a.peak < b.peak ? a : b) :
  a.pair != b.pair ? (a.pair < b.pair ? a : b) :
  a.load != b.load ? (a.load < b.load ? a : b) : (a.t < b.t ? a : b);
 }
};
__global__ void assign_kernel(const int* cnt, int* a, int* b, int* slots,
 int rank, int alpha, int cap) {
 using Reduce = cub::BlockReduce<AssignPick, 256>;
 __shared__ typename Reduce::TempStorage tmp;
 __shared__ int dest[256], slot[256], c[256], received[8], nslot[8], src;
 __shared__ long long load[8];
 const int e = threadIdx.x;
 c[e] = cnt[e]; dest[e] = e / 32; slot[e] = -1;
 if (e < 8) { slots[e] = -1; received[e] = 0; nslot[e] = 0; }
 long long v = c[e] > 0 ? (long long)c[e] + alpha : 0;
 for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
 if ((e & 31) == 0) load[e / 32] = v;
 __syncthreads();
 for (int move = 0; move < 4; ++move) {
  if (e == 0) {
   src = 0;
   for (int r = 1; r < 8; ++r) if (load[r] > load[src]) src = r;
  }
  __syncthreads();
  const int x = src * 32 + e / 8, d = e % 8;
  const long long cost = (long long)c[x] + alpha;
  AssignPick pick{0, 0, 0, -1};
  // e is the original x-major/d-minor traversal index: exact tie breaker.
  if (slot[x] < 0 && c[x] != 0 && d != src && received[d] + (long long)c[x] <= cap) {
   long long peak = 0;
   for (int r = 0; r < 8; ++r) {
    const long long v = load[r] + (r == d ? cost : 0) - (r == src ? cost : 0);
    if (v > peak) peak = v;
   }
   const long long as = load[src] - cost, ad = load[d] + cost;
   if (peak < load[src]) pick = {peak, as > ad ? as : ad, load[d], e};
  }
  pick = Reduce(tmp).Reduce(pick, AssignMin{});
  if (e == 0) {
   if (pick.t < 0) src = -1;
   else {
    const int x = src * 32 + pick.t / 8, d = pick.t % 8;
    const long long cost = (long long)c[x] + alpha;
    load[src] -= cost; load[d] += cost; received[d] += c[x];
    dest[x] = d; slot[x] = nslot[d]++;
   }
  }
  __syncthreads();
  if (src < 0) break;
 }
 a[e] = dest[e] == rank && slot[e] < 0 ? e % 32 : -1;
 b[e] = dest[e] == rank && slot[e] >= 0 ? slot[e] : -1;
 if (b[e] >= 0) {
  slots[2 * b[e]] = e / 32;
  slots[2 * b[e] + 1] = e % 32;
 }
}
void assign(torch::Tensor cnt, torch::Tensor a, torch::Tensor b, torch::Tensor slots,
 int64_t rank, int64_t alpha, int64_t cap) {
 c10::cuda::CUDAGuard guard(cnt.device());
 TORCH_CHECK(cnt.numel() == 256 && a.numel() == 256 && b.numel() == 256);
 TORCH_CHECK(slots.numel() == 8 && rank >= 0 && rank < 8 && cap >= 0 && alpha >= 0);
 assign_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
  cnt.data_ptr<int>(), a.data_ptr<int>(), b.data_ptr<int>(), slots.data_ptr<int>(),
  rank, alpha, cap);
 check(cudaGetLastError());
}
__global__ void pull_kernel(const int64_t* peers, const int* slots,
 uint4* w13, uint4* w2, float* gs13, float* gs2) {
 constexpr int V13 = 64 * 64 * 4608 / 16, V2 = 32 * 64 * 4608 / 16;
 const int slot = blockIdx.x % 4, part = blockIdx.x / 4;
 const int src = slots[2 * slot], expert = slots[2 * slot + 1];
 if (src < 0) return;
 const auto* p13 = reinterpret_cast<const uint4*>(peers[4 * src]);
 const auto* p2 = reinterpret_cast<const uint4*>(peers[4 * src + 1]);
 for (int i = part * blockDim.x + threadIdx.x; i < V13 + V2;
  i += (gridDim.x / 4) * blockDim.x) {
  if (i < V13) w13[slot * V13 + i] = p13[expert * V13 + i];
  else w2[slot * V2 + i - V13] = p2[expert * V2 + i - V13];
 }
 if (part == 0 && threadIdx.x == 0) {
  gs13[slot] = reinterpret_cast<const float*>(peers[4 * src + 2])[expert];
  gs2[slot] = reinterpret_cast<const float*>(peers[4 * src + 3])[expert];
 }
}
void pull(torch::Tensor peers, torch::Tensor slots, torch::Tensor w13,
 torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, int64_t ctas) {
 c10::cuda::CUDAGuard guard(peers.device());
 TORCH_CHECK(ctas >= 4 && ctas <= 128 && ctas % 4 == 0);
 pull_kernel<<<ctas, 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
  peers.data_ptr<int64_t>(), slots.data_ptr<int>(),
  reinterpret_cast<uint4*>(w13.data_ptr()), reinterpret_cast<uint4*>(w2.data_ptr()),
  gs13.data_ptr<float>(), gs2.data_ptr<float>());
 check(cudaGetLastError());
}
