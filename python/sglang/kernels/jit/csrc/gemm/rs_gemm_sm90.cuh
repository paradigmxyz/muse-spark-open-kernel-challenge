
#include "decode_gemm_sm90.cuh"

namespace sglang::rs_gemm {
using namespace device::ptx;
using namespace decode_gemm;

constexpr int kStages = 4, kStage = 32768, kRow = 272, kStaging = 128 * kRow, kStorers = 224;
constexpr int kSmem = kStages * kStage + 2 * kStaging + 1024;

struct Params {
  bf16_t* slots[8];
  int m, n, kb, rows, rows_max, rank, mt, tiles;
};

__global__ __launch_bounds__(512, 1) void rs_gemm_kernel(
    const __grid_constant__ CUtensorMap xm, const __grid_constant__ CUtensorMap wm, const __grid_constant__ Params p) {
  extern __shared__ uint8_t raw[];
  __shared__ __align__(8) uint64_t full[kStages], empty[kStages], staged[2], drained[2];
  uint8_t* smem = (uint8_t*)(((uintptr_t)raw + 1023) & ~uintptr_t{1023});
  uint8_t* stage_out = smem + kStages * kStage;
  const uint32_t base = __cvta_generic_to_shared(smem);
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 2);
    }
    for (int b = 0; b < 2; ++b) {
      mbar_init(&staged[b], 256);
      mbar_init(&drained[b], kStorers);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == 256) {
    for (int i = blockIdx.x, j = 0; i < p.tiles; i += gridDim.x) {
      for (int k = 0; k < p.kb; ++k, ++j) {
        const int s = j % kStages;
        if (j >= kStages) mbar_wait_parity(&empty[s], (j / kStages - 1) & 1);
        mbar_arrive_expect_tx(&full[s], kStage);
        for (int w = 0; w < 2; ++w)
          asm volatile(
              "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
              "[%4];" ::"r"(base + s * kStage + w * 16384),
              "l"(w ? &wm : &xm),
              "r"(k * 64),
              "r"(w ? i / p.mt * 128 : i % p.mt * 128),
              "r"(to_shared(&full[s]))
              : "memory");
      }
    }
  } else if (tid >= 288) {
    for (int i = blockIdx.x, t = 0; i < p.tiles; i += gridDim.x, ++t) {
      const int b = t % 2, r0 = i % p.mt * 128, c0 = i / p.mt * 128;
      mbar_wait_parity(&staged[b], (t / 2) & 1);
      for (int q = tid - 288; q < 128 * 16; q += kStorers) {
        const int row = r0 + q / 16, o = row / p.rows;
        if (row < p.m)
          *(uint4*)(p.slots[o] + (int64_t(p.rank) * p.rows_max + row - o * p.rows) * p.n + c0 + q % 16 * 8) =
              *(const uint4*)(stage_out + b * kStaging + q / 16 * kRow + q % 16 * 16);
      }
      mbar_arrive(&drained[b]);
    }
  } else if (tid < 256) {
    const int wg = tid / 128;
    float acc[64];
    auto fence = [&] {
#pragma unroll
      for (int a = 0; a < 64; ++a)
        cute::warpgroup_fence_operand(acc[a]);
    };
    for (int i = blockIdx.x, j = 0, t = 0; i < p.tiles; i += gridDim.x, ++t) {
#pragma unroll
      for (int a = 0; a < 64; ++a)
        acc[a] = 0.f;
      for (int k = 0; k < p.kb; ++k, ++j) {
        const int s = j % kStages;
        mbar_wait_parity(&full[s], (j / kStages) & 1);
        fence();
        cute::warpgroup_arrive();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          gmma<Atom<128>>(
              desc(base + s * kStage + wg * 8192 + kk * 32),
              desc(base + s * kStage + 16384 + kk * 32),
              acc,
              std::make_integer_sequence<int, 64>{});
        cute::warpgroup_commit_batch();
        cute::warpgroup_wait<1>();
        fence();
        if (k > 0 && tid % 128 == 0) mbar_arrive(&empty[(j - 1) % kStages]);
      }
      cute::warpgroup_wait<0>();
      fence();
      if (tid % 128 == 0) mbar_arrive(&empty[(j - 1) % kStages]);
      const int b = t % 2, row = wg * 64 + (tid / 32) % 4 * 16 + tid % 32 / 4;
      if (t >= 2) mbar_wait_parity(&drained[b], (t / 2 - 1) & 1);
#pragma unroll
      for (int a = 0; a < 64; a += 2)
        *(__nv_bfloat162*)(stage_out + b * kStaging + (row + a % 4 / 2 * 8) * kRow + (a / 4 * 8 + tid % 4 * 2) * 2) =
            __floats2bfloat162_rn(acc[a], acc[a + 1]);
      mbar_arrive(&staged[b]);
    }
  }
}

}  // namespace sglang::rs_gemm

namespace sglang {

struct RsGemmSm90 {
  using TV = tvm::ffi::TensorView;

  static void run(TV x, TV w, TV slots, int64_t rows, int64_t rows_max, int64_t rank, int64_t ctas) {
    const auto map = [](TV t) { return DecodeGemmSm90::map(t, t.size(0), t.size(1), 128); };
    rs_gemm::Params p{};
    for (int64_t r = 0; r < slots.size(0); ++r)
      p.slots[r] = reinterpret_cast<bf16_t*>(static_cast<const int64_t*>(slots.data_ptr())[r]);
    p.m = int(x.size(0)), p.n = int(w.size(0)), p.kb = int(x.size(1) / 64), p.rows = int(rows);
    p.rows_max = int(rows_max), p.rank = int(rank), p.mt = (p.m + 127) / 128, p.tiles = p.mt * (p.n / 128);
    static const bool once =
        cudaFuncSetAttribute(rs_gemm::rs_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, rs_gemm::kSmem) == 0;
    host::RuntimeCheck(once, "smem");
    host::LaunchKernel(dim3(std::min<int64_t>(ctas, p.tiles)), 512, x.device(), rs_gemm::kSmem)(
        rs_gemm::rs_gemm_kernel, map(x), map(w), p);
  }
};

}  // namespace sglang
