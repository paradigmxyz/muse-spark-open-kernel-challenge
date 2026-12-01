/**
 * \brief Grouped NVFP4 routed experts for Muse Spark on Hopper (sm_90a): one EP rank's 32 experts.
 *
 *   route (3 small launches, deterministic): top-k expert ids [T, 8] -> local expert (or -1) and a row slot per
 *       route in token order, plus per-expert counts. No atomics decide slot order, so which rows share a token tile
 *       (and the tile widths the plan picks) is the same on every run: the output is bitwise reproducible.
 *   gather_plan: pre-expert RMSNorm (eps 1e-5, weight applied as 1 + w) of x [T, 4096] into per-expert row tiles,
 *       plus the tile plan (256-row tiles and 32..256-row remainder tiles)
 *   fused: both expert GEMMs in one persistent launch (NVFP4 weights dequantized in registers as the wgmma A operand,
 *       BF16 activations from shared memory, silu(gate) * up in the GEMM1 epilogue)
 *   combine: out[t] = sum over t's local routes of RMSNorm(y * (1 + w_post)) * topk_weight (eps 1e-8), in route
 *       order; tokens with no local route get zeros (the EP all-reduce adds the other ranks)
 *
 * Weights are in the layout grouped_moe.py repacks to at load (bit and byte permutations of the checkpoint's NVFP4
 * codes and FP8 block scales; never requantized). The expert kernels are from keell0renz/muse-open-kernel-challenge
 * (Apache-2.0): see grouped_moe_kernels.cuh for the notices. Routing kernels and launches: Copyright 2026 PrismML,
 * Apache-2.0.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "grouped_moe_kernels.cuh"

namespace okc_moe {

constexpr int RT_TOK = 128;  // tokens per routing block (one thread each)

DEVI int route_local_id(const int* ids, int t, int k, int lstart) {
  const int e = ids[t * 8 + k] - lstart;
  return (e >= 0 && e < 32) ? e : -1;
}

// Pass 1: per block of 128 tokens, each token's local experts as a 32-bit mask; a route's rank within the block is
// the number of earlier tokens of the block routed to the same expert (a token routes to an expert at most once).
// Writes lid, the in-block rank (pos, completed by pass 3) and the block's per-expert counts.
// Also writes owners[t]: bit r set iff one of token t's 8 routes has global id / 32 == r. With 256 experts split
// evenly over 8 EP ranks that is the set of ranks whose combine output for t is not all +0.0 (the caller decides
// whether that layout holds; ids are taken mod 256 here).
// Single-block mode (ctl != nullptr, T <= RT_TOK): the block base is zero, so pos is final and the block counts are
// the totals; they go straight to ctl[0, 32) and ctl[32, ctl_n) is zeroed here (passes 2 and 3 and the host-side
// zero fill are skipped).
__global__ void __launch_bounds__(RT_TOK) route_rank_kernel(const int* __restrict__ ids, int lstart, int T,
                                                            int* __restrict__ lid, int* __restrict__ pos,
                                                            int* __restrict__ block_counts,
                                                            uint8_t* __restrict__ owners, int* __restrict__ ctl,
                                                            int ctl_n) {
  pdl_enter();
  __shared__ uint32_t mask[RT_TOK];
  const int t = blockIdx.x * RT_TOK + threadIdx.x;
  uint32_t m = 0;
  uint32_t own = 0;
  int le[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    le[k] = t < T ? route_local_id(ids, t, k, lstart) : -1;
    if (le[k] >= 0) m |= 1u << le[k];
    if (t < T) own |= 1u << ((static_cast<uint32_t>(ids[t * 8 + k]) >> 5) & 7u);
  }
  mask[threadIdx.x] = m;
  if (t < T) owners[t] = static_cast<uint8_t>(own);
  __syncthreads();
  if (t < T) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int r = 0;
      if (le[k] >= 0)
        for (int u = 0; u < (int)threadIdx.x; ++u) r += (mask[u] >> le[k]) & 1;
      lid[t * 8 + k] = le[k];
      pos[t * 8 + k] = le[k] >= 0 ? r : 0;
    }
  }
  if (threadIdx.x < 32) {
    int c = 0;
    for (int u = 0; u < RT_TOK; ++u) c += (mask[u] >> threadIdx.x) & 1;
    if (ctl != nullptr)
      ctl[threadIdx.x] = c;
    else
      block_counts[blockIdx.x * 32 + threadIdx.x] = c;
  }
  if (ctl != nullptr)
    for (int i = 32 + threadIdx.x; i < ctl_n; i += RT_TOK) ctl[i] = 0;
}

// Pass 2 (one warp): per expert, exclusive prefix of the block counts in block order (block_base) and the totals.
__global__ void __launch_bounds__(32) route_scan_kernel(const int* __restrict__ block_counts, int nblocks,
                                                        int* __restrict__ block_base, int* __restrict__ counts) {
  pdl_enter();
  const int e = threadIdx.x;
  int run = 0;
  for (int b = 0; b < nblocks; ++b) {
    block_base[b * 32 + e] = run;
    run += block_counts[b * 32 + e];
  }
  counts[e] = run;
}

// Pass 3: slot = block base + in-block rank.
__global__ void __launch_bounds__(256) route_slot_kernel(const int* __restrict__ lid, const int* __restrict__ block_base,
                                                         int* __restrict__ pos, int T) {
  pdl_enter();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= T * 8) return;
  const int e = lid[i];
  if (e >= 0) pos[i] += block_base[(i / 8 / RT_TOK) * 32 + e];
}

}  // namespace okc_moe

namespace sglang {

struct MuseSparkGroupedMoe {
  static constexpr int kHidden = 4096;
  static constexpr int kLocal = 32;

  static void set_smem(int64_t smem) {
    using namespace okc_moe;
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(
        moe_fused_persistent<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(
        moe_fused_persistent<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  }

  // x [T, 4096] bf16; ids [T, 8] int32 (global); topw [T, 8] fp32; w13r / w2r repacked uint8; gs13 / gs2 [32] fp32;
  // pre_w / post_w [4096] bf16 (applied as 1 + w); scratch tensors sized by grouped_moe.py; out [T, 4096] bf16.
  // owners uint8 [T]: per token, the set of id / 32 over its routes (see route_rank_kernel).
  // ictl int32: [0, 32) counts | [32, 64) offsets | [64, 96) rows | 96 ntiles | 97 work counter |
  // [98, 98 + max_tiles) per-tile GEMM1 completion; grouped_moe.py zeroes it per call.
  // rscr int32: [nblocks * 32] block counts, then [nblocks * 32] block bases (nblocks = ceil(T / 128)).
  static void forward(const tvm::ffi::TensorView x, const tvm::ffi::TensorView ids, const tvm::ffi::TensorView topw,
                      const tvm::ffi::TensorView w13r, const tvm::ffi::TensorView w2r, const tvm::ffi::TensorView gs13,
                      const tvm::ffi::TensorView gs2, const tvm::ffi::TensorView pre_w, const tvm::ffi::TensorView post_w,
                      const tvm::ffi::TensorView lid, const tvm::ffi::TensorView pos, const tvm::ffi::TensorView ictl,
                      const tvm::ffi::TensorView rscr, const tvm::ffi::TensorView tiles, const tvm::ffi::TensorView xt,
                      const tvm::ffi::TensorView inter, const tvm::ffi::TensorView y, const tvm::ffi::TensorView rrow,
                      const tvm::ffi::TensorView out, const tvm::ffi::TensorView owners, int64_t local_start,
                      int64_t order, int64_t flags, int64_t nctas, int64_t smem) {
    using namespace host;
    using namespace okc_moe;
    auto T = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden"};
    H.set_value(kHidden);
    auto K = SymbolicSize{"top_k"};
    K.set_value(8);
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({T, H}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(dev).verify(ids);
    TensorMatcher({T, K}).with_dtype<fp32_t>().with_device(dev).verify(topw);
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(dev).verify(lid);
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(dev).verify(pos);
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(dev).verify(rrow);
    TensorMatcher({T, H}).with_dtype<bf16_t>().with_device(dev).verify(out);
    TensorMatcher({T}).with_dtype<uint8_t>().with_device(dev).verify(owners);
    const int t = static_cast<int>(T.unwrap());
    if (t == 0) return;
    const int nb = (t + RT_TOK - 1) / RT_TOK;
    RuntimeCheck(rscr.size(0) >= 2 * nb * 32, "routing scratch too small");
    int* c = static_cast<int*>(ictl.data_ptr());
    int* bc = static_cast<int*>(rscr.data_ptr());
    int* bb = bc + nb * 32;
    int* lp = static_cast<int*>(lid.data_ptr());
    int* pp = static_cast<int*>(pos.data_ptr());
    const DLDevice d = dev.unwrap();
    // flags bit 9: single-pass routing for one block; grouped_moe.py then leaves ictl unzeroed.
    const bool single = ((flags >> 9) & 1) != 0;
    RuntimeCheck(!single || nb == 1, "single-pass routing needs T <= 128");
    flags &= ~(int64_t{1} << 9);
    LaunchKernel(dim3(nb), dim3(RT_TOK), d).enable_pdl(true)(
        route_rank_kernel, static_cast<const int*>(ids.data_ptr()), static_cast<int>(local_start), t, lp, pp, bc,
        static_cast<uint8_t*>(owners.data_ptr()), single ? c : static_cast<int*>(nullptr),
        static_cast<int>(ictl.size(0)));
    if (!single) {
      LaunchKernel(dim3(1), dim3(32), d).enable_pdl(true)(route_scan_kernel, static_cast<const int*>(bc), nb, bb, c);
      LaunchKernel(dim3((t * 8 + 255) / 256), dim3(256), d).enable_pdl(true)(
          route_slot_kernel, static_cast<const int*>(lp), static_cast<const int*>(bb), pp, t);
    }
    LaunchKernel(dim3(t + kLocal * MOE_PADFILL_PARTS), dim3(256), d).enable_pdl(true)(
        moe_gather_kernel<true>, static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(pre_w.data_ptr()), static_cast<const int*>(lp), static_cast<const int*>(pp),
        static_cast<const int*>(nullptr), static_cast<const int*>(c), static_cast<uint8_t*>(xt.data_ptr()),
        static_cast<int*>(rrow.data_ptr()), t, c + 32, static_cast<int4*>(tiles.data_ptr()), c + 96, c + 64,
        static_cast<int>(order), static_cast<int*>(nullptr), static_cast<int*>(nullptr), static_cast<int*>(nullptr));
    FusedArgs fa = {};
    fa.T = t;
    fa.flags = static_cast<int>(flags);
    fa.g1 = make_args(w13r.data_ptr(), xt.data_ptr(), tiles.data_ptr(), c + 96, static_cast<const float*>(gs13.data_ptr()),
                      inter.data_ptr(), 64, static_cast<int>(smem), c + 97, fa.flags);
    fa.g2 = make_args(w2r.data_ptr(), inter.data_ptr(), tiles.data_ptr(), c + 96, static_cast<const float*>(gs2.data_ptr()),
                      y.data_ptr(), 32, static_cast<int>(smem), c + 97, fa.flags);
    fa.done = c + 98;
    if ((flags >> 8) & 1)
      LaunchKernel(dim3(static_cast<unsigned>(nctas)), dim3(MOE_FUSED_THREADS), d, static_cast<size_t>(smem))
          .enable_pdl(true)(moe_fused_persistent<1>, fa);
    else
      LaunchKernel(dim3(static_cast<unsigned>(nctas)), dim3(MOE_FUSED_THREADS), d, static_cast<size_t>(smem))
          .enable_pdl(true)(moe_fused_persistent<0>, fa);
    LaunchKernel(dim3(t), dim3(256), d).enable_pdl(true)(
        moe_combine_kernel, static_cast<const __nv_bfloat16*>(y.data_ptr()), static_cast<const int*>(rrow.data_ptr()),
        static_cast<const int*>(lp), static_cast<const float*>(topw.data_ptr()),
        static_cast<const __nv_bfloat16*>(post_w.data_ptr()), static_cast<__nv_bfloat16*>(out.data_ptr()));
  }

 private:
  static okc_moe::Args make_args(const void* wrep, const void* xt, const void* tiles, const int* ntiles,
                                 const float* gscale, void* out, int nt, int smem, int* counter, int flags) {
    okc_moe::Args a = {};
    a.wrep = static_cast<const uint8_t*>(wrep);
    a.xt = static_cast<const uint8_t*>(xt);
    a.tiles = static_cast<const int4*>(tiles);
    a.ntiles = ntiles;
    a.gscale = gscale;
    a.out = static_cast<uint8_t*>(out);
    a.NT = nt;
    a.smem_bytes = smem;
    a.counter = counter;
    a.flags = flags;
    a.mul16 = 16u;
    a.mul64 = 64u;
    return a;
  }
};

}  // namespace sglang
