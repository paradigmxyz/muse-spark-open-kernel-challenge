// gather_norm.cuh -- bf16 all-gather of a [M, N / world] column slice (the TP-sharded pooler output) fused
// with the pre-expert RMSNorm: out[row] = bf16((x * rsqrt(mean(x^2) + eps)) * w), x = the gathered bf16 row in
// fp32, w = the effective norm weight (bf16 [N]). One CTA per row (N = threads * 8); the push-plane / Lamport
// protocol is muse_spark/all_gather.cuh's (multicast-store the slice into every peer's workspace half, spin on
// the full row, zero the slot, flip this block's phase counter; block 0 flips the counters past the grid).
// The predecessor's output (the slice) is read with plain coherent loads after the PDL wait.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace gather_norm {

using device::distributed::Counter;

constexpr uint32_t kVec = 8;  // bf16 per 16B

template <uint32_t kWorld>
struct Params {
  uint8_t* ws_local;      // LOCAL VA of the push workspace base (poll + reset)
  uint8_t* ws_mc;         // multicast VA of the push workspace base (push)
  Counter* counter;       // per-block phase counters
  uint32_t num_counters;  // PushPlane::num_blocks
  uint32_t half_bytes;    // world_size * slot_bytes
  uint32_t rank;
  const bf16_t* local;   // [M, N / world]
  const bf16_t* weight;  // [N]
  bf16_t* out;           // [M, N]
  uint32_t num_rows;
  float eps;
};

SGL_DEVICE bool pending(uint4 raw) {
  return (raw.x & 0xffffu) == 0 || (raw.x >> 16) == 0 || (raw.y & 0xffffu) == 0 || (raw.y >> 16) == 0 ||
         (raw.z & 0xffffu) == 0 || (raw.z >> 16) == 0 || (raw.w & 0xffffu) == 0 || (raw.w >> 16) == 0;
}

template <uint32_t N, uint32_t kWorld, uint32_t kThreads, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void gather_norm_kernel(const __grid_constant__ Params<kWorld> p) {
  using namespace device;
  constexpr uint32_t kNLocal = N / kWorld;
  constexpr uint32_t kWarps = kThreads / 32;
  static_assert(N == kThreads * kVec, "one 16-byte vector per thread");
  static_assert(kNLocal % kVec == 0, "a vector must never cross a rank block");
  __shared__ float red[kWarps];
  const uint32_t row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t col = tx * kVec;
  // the weight does not depend on the predecessor: load it before the PDL wait
  const uint4 wraw = *reinterpret_cast<const uint4*>(p.weight + col);
  // the phase counters do: a gather kernel just ahead of this one (also PDL) flips them at its end
  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = p.counter[row].get() & 1;
  const uint32_t half_off = phase * p.half_bytes;
  if (row == 0) {
    for (uint32_t i = gridDim.x + tx; i < p.num_counters; i += kThreads) p.counter[i].set(phase ^ 1);
  }
  if (tx < kNLocal / kVec) {
    uint4 raw = *reinterpret_cast<const uint4*>(p.local + static_cast<size_t>(row) * kNLocal + col);
    // +0.0 is the "not arrived" marker; -0.0 is numerically identical
    uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
      if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
    }
    const uint32_t byte_off = half_off + (p.rank * p.num_rows * kNLocal + row * kNLocal + col) * sizeof(bf16_t);
    ptx::st_multimem_16B(raw, p.ws_mc + byte_off, 0);
  }
  PDLTriggerSecondary<kUsePDL>();
  bf16_t* src = reinterpret_cast<bf16_t*>(p.ws_local + half_off) + ((col / kNLocal) * p.num_rows + row) * kNLocal + col % kNLocal;
  uint4 raw;
  do {
    ptx::ld_relaxed_16B(raw, src, 0);
  } while (pending(raw));
  AlignedVector<uint32_t, 4> zero;
  zero.fill(0);
  zero.store(src);
  const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
  float v[kVec];
  float ss = 0.f;
#pragma unroll
  for (uint32_t i = 0; i < kVec; ++i) {
    v[i] = __bfloat162float(h[i]);
    ss += v[i] * v[i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tx & 31) == 0) red[tx >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (uint32_t i = 0; i < kWarps; ++i) tot += red[i];
  const float rr = rsqrtf(tot / static_cast<float>(N) + p.eps);
  const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wraw);
  uint4 o;
  __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (uint32_t i = 0; i < kVec; ++i) oh[i] = __float2bfloat16_rn((v[i] * rr) * __bfloat162float(wh[i]));
  *reinterpret_cast<uint4*>(p.out + static_cast<size_t>(row) * N + col) = o;
  __syncthreads();
  if (tx == 0) p.counter[row].set(phase ^ 1);
}

}  // namespace gather_norm

using host::distributed::CommunicatorRef;

template <uint32_t N, uint32_t kWorld, uint32_t kThreads, bool kUsePDL>
struct GatherNorm {
  using TensorView = tvm::ffi::TensorView;
  static constexpr uint32_t kNLocal = N / kWorld;

  static void run(CommunicatorRef ref, TensorView local, TensorView weight, TensorView out, double eps) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();

    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kNLocal}).with_dtype<bf16_t>().with_device(device).verify(local);
    TensorMatcher({N}).with_dtype<bf16_t>().with_device(device).verify(weight);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    CHECK_HOST(num_rows >= 1 && num_rows <= push.num_blocks) << "one block per row: M must be <= the push plane's counters";
    CHECK_HOST(push.world_size == kWorld) << "the kernel is compiled for TP" << kWorld;
    CHECK_HOST(int64_t(num_rows) * N * 2 <= push.slot_bytes) << "gathered rows exceed the push slot size " << push.slot_bytes;
    CHECK_HOST(push.mc_workspace != nullptr) << "requires a multicast-capable push plane";

    gather_norm::Params<kWorld> params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .local = static_cast<const bf16_t*>(local.data_ptr()),
        .weight = static_cast<const bf16_t*>(weight.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .num_rows = num_rows,
        .eps = static_cast<float>(eps),
    };
    host::LaunchKernel(num_rows, kThreads, device.unwrap())
        .enable_pdl(kUsePDL)(gather_norm::gather_norm_kernel<N, kWorld, kThreads, kUsePDL>, params);
  }
};

}  // namespace sglang
