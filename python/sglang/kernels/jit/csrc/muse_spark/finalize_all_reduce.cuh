/**
 * \brief MuseSpark post-expert finalize fused into the MoE all-reduce (one-shot push), for small batches.
 *
 * out[t] = all_reduce_over_ranks( bf16( sum_k s[t,k] * rmsnorm_weight_first(y[t,k]) ) )
 *
 * y: [T, K, H] bf16 expert outputs (slots with ids[t,k] < 0 are skipped, their rows are undefined).
 * s: [T, K] fp32 routing weights. w: [H] bf16 post-expert norm weight (applied before normalizing).
 *
 * The finalize is the arithmetic of fused_post_expert_norm_weighted_sum (Triton): per slot, v = y * w in
 * FP32, rstd = rsqrt(sum(v * v) / H + eps), acc += (v * rstd) * s, slots in order, one BF16 rounding.
 * Only the summation order of sum(v * v) differs from the Triton kernel. The all-reduce is the one-shot
 * push's: each rank stores its BF16 row into every rank's push slot (one multicast store), then sums the
 * world's rows in rank order in FP32 and rounds to BF16 once, as all_reduce_1shot_push_kernel does.
 *
 * One CTA per token row; the row's eight slot rows stay in registers. The CTA's per-block phase counter
 * selects the push-plane half (same Lamport protocol as the Muse all-gather): readers spin until no lane
 * still holds the +0 marker, then clear what they read.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace muse_finalize_ar {

using device::distributed::Counter;

struct Params {
  uint8_t* ws_local;      // local VA of the push workspace (poll + clear)
  uint8_t* ws_mc;         // multicast VA of the push workspace (push)
  Counter* counter;       // per-block phase counters
  uint32_t num_counters;  // PushPlane::num_blocks
  uint32_t half_bytes;    // world_size * slot_bytes
  uint32_t rank;
  uint32_t num_rows;
  const bf16_t* y;
  const float* scores;
  const int32_t* ids;
  const bf16_t* weight;
  bf16_t* out;
  float eps;
};

template <int kHidden, int kTopK, uint32_t kWorld, int kThreads, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void finalize_all_reduce_kernel(const __grid_constant__ Params p) {
  using namespace device;
  constexpr int kVec = 8;  // bf16 per 16 bytes
  static_assert(kHidden == kThreads * kVec, "one 16-byte vector per thread per row");
  constexpr int kWarps = kThreads / 32;
  const int t = blockIdx.x;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int col = threadIdx.x * kVec;

  __shared__ float red[kTopK][kWarps];
  __shared__ float rstd_s[kTopK];

  // weights and ids do not depend on the producer
  float w[kVec];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(p.weight + col);
    const bf16_t* wb = reinterpret_cast<const bf16_t*>(&raw);
#pragma unroll
    for (int j = 0; j < kVec; ++j) w[j] = static_cast<float>(wb[j]);
  }
  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = p.counter[t].get() & 1;
  if (t == 0) {  // advance the counters of the blocks this grid does not own
    for (uint32_t i = gridDim.x + threadIdx.x; i < p.num_counters; i += kThreads) p.counter[i].set(phase ^ 1);
  }
  const uint32_t half_off = phase * p.half_bytes;

  bool live[kTopK];
  float v[kTopK][kVec];
  float part[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    live[k] = p.ids[t * kTopK + k] >= 0;
    part[k] = 0.f;
    if (live[k]) {
      const uint4 raw = *reinterpret_cast<const uint4*>(p.y + ((size_t)t * kTopK + k) * kHidden + col);
      const bf16_t* xb = reinterpret_cast<const bf16_t*>(&raw);
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        v[k][j] = static_cast<float>(xb[j]) * w[j];
        part[k] += v[k][j] * v[k][j];
      }
    }
  }
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) part[k] += __shfl_xor_sync(0xffffffffu, part[k], off);
    if (lane == 0) red[k][warp] = part[k];
  }
  __syncthreads();
  if (threadIdx.x < kTopK) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) s += red[threadIdx.x][i];
    rstd_s[threadIdx.x] = rsqrtf(s / kHidden + p.eps);
  }
  __syncthreads();

  float acc[kVec];
#pragma unroll
  for (int j = 0; j < kVec; ++j) acc[j] = 0.f;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    if (live[k]) {
      const float r = rstd_s[k], s = p.scores[t * kTopK + k];
#pragma unroll
      for (int j = 0; j < kVec; ++j) acc[j] += (v[k][j] * r) * s;
    }
  }

  // this rank's row, BF16, +0 replaced by -0 (the +0 bit pattern marks "not arrived")
  uint4 mine;
  {
    bf16_t* mb = reinterpret_cast<bf16_t*>(&mine);
#pragma unroll
    for (int j = 0; j < kVec; ++j) mb[j] = static_cast<bf16_t>(acc[j]);
    uint32_t* mw = reinterpret_cast<uint32_t*>(&mine);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if ((mw[j] & 0xffffu) == 0) mw[j] |= 0x8000u;
      if ((mw[j] >> 16) == 0) mw[j] |= 0x80000000u;
    }
  }
  const size_t row_bytes = (size_t)kHidden * sizeof(bf16_t);
  const size_t slot_row = (size_t)p.num_rows * row_bytes;  // one rank's rows inside a half
  const size_t my_off = half_off + p.rank * slot_row + (size_t)t * row_bytes + col * sizeof(bf16_t);
  ptx::st_multimem_16B(mine, p.ws_mc + my_off, 0);
  PDLTriggerSecondary<kUsePDL>();

  // poll every rank's row, sum in rank order in FP32, one BF16 rounding
  uint4 got[kWorld];
#pragma unroll
  for (uint32_t r = 0; r < kWorld; ++r) {
    uint8_t* src = p.ws_local + half_off + r * slot_row + (size_t)t * row_bytes + col * sizeof(bf16_t);
    bool pending;
    do {
      ptx::ld_relaxed_16B(got[r], src, 0);
      const uint32_t* g = reinterpret_cast<const uint32_t*>(&got[r]);
      pending = false;
#pragma unroll
      for (int j = 0; j < 4; ++j) pending |= ((g[j] & 0xffffu) == 0) || ((g[j] >> 16) == 0);
    } while (pending);
  }
  float sum[kVec];
#pragma unroll
  for (uint32_t r = 0; r < kWorld; ++r) {
    const bf16_t* gb = reinterpret_cast<const bf16_t*>(&got[r]);
#pragma unroll
    for (int j = 0; j < kVec; ++j) sum[j] = r == 0 ? static_cast<float>(gb[j]) : sum[j] + static_cast<float>(gb[j]);
  }
  uint4 outv;
  bf16_t* ob = reinterpret_cast<bf16_t*>(&outv);
#pragma unroll
  for (int j = 0; j < kVec; ++j) ob[j] = static_cast<bf16_t>(sum[j]);
  *reinterpret_cast<uint4*>(p.out + (size_t)t * kHidden + col) = outv;
#pragma unroll
  for (uint32_t r = 0; r < kWorld; ++r) {
    uint8_t* src = p.ws_local + half_off + r * slot_row + (size_t)t * row_bytes + col * sizeof(bf16_t);
    *reinterpret_cast<uint4*>(src) = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();
  if (threadIdx.x == 0) p.counter[t].set(phase ^ 1);
}

}  // namespace muse_finalize_ar

using host::distributed::CommunicatorRef;

template <int kHidden, int kTopK, uint32_t kWorld, bool kUsePDL>
struct MuseSparkFinalizeAllReduce {
  static constexpr int kThreads = kHidden / 8;
  static void run(CommunicatorRef ref, tvm::ffi::TensorView y, tvm::ffi::TensorView scores, tvm::ffi::TensorView ids,
                  tvm::ffi::TensorView weight, tvm::ffi::TensorView out, double eps) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();
    auto T = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kTopK, kHidden}).with_dtype<bf16_t>().with_device(device).verify(y);
    TensorMatcher({T, kTopK}).with_dtype<fp32_t>().with_device(device).verify(scores);
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(weight);
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    CHECK_HOST(num_tokens >= 1 && num_tokens <= push.num_blocks) << "one push-plane block per token row";
    CHECK_HOST(push.world_size == kWorld) << "the kernel is compiled for TP" << kWorld;
    CHECK_HOST(int64_t(num_tokens) * kHidden * 2 <= push.slot_bytes) << "rows exceed the push slot size";
    CHECK_HOST(push.mc_workspace != nullptr) << "requires a multicast-capable push plane";
    muse_finalize_ar::Params params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .num_rows = num_tokens,
        .y = static_cast<const bf16_t*>(y.data_ptr()),
        .scores = static_cast<const float*>(scores.data_ptr()),
        .ids = static_cast<const int32_t*>(ids.data_ptr()),
        .weight = static_cast<const bf16_t*>(weight.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(num_tokens, kThreads, device.unwrap())
        .enable_pdl(kUsePDL)(muse_finalize_ar::finalize_all_reduce_kernel<kHidden, kTopK, kWorld, kThreads, kUsePDL>,
                             params);
  }
};

}  // namespace sglang
