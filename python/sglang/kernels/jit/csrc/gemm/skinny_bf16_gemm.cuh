/// \file skinny_bf16_gemm.cuh
/// \brief `out[m, n] = x[m, k] @ w[n, k]^T` for a few tokens (1 <= m <= 32) on SM90; BF16 in and out, FP32 sums.
///
/// Decode and speculative-verify GEMMs stream a whole weight matrix for a handful of tokens, so they are bound by
/// how fast and how early the weights arrive. This kernel:
/// * reads W as stored (row-major [N, K]) with `cp.async.cg`, 16 bytes per thread, so one warp instruction copies
///   512 contiguous bytes of a row (long DRAM bursts, L1 bypassed) into an S-stage shared-memory ring; 16-byte
///   chunks are XOR-swizzled by row so that `ldmatrix` reads them without bank conflicts;
/// * loads the tokens (zero-filled to 8 * MT rows) into the same stages;
/// * runs `mma.sync.m16n8k16` with swapped operands: 16 weight rows x 8 tokens per MMA, FP32 accumulators;
/// * splits K three ways, all summed in FP32 in a fixed order and rounded to BF16 once: the stages of a CTA, the NW
///   warps of a CTA (disjoint k ranges of every stage, reduced through shared memory), and a thread-block cluster
///   of C CTAs (gridDim.y, reduced through distributed shared memory). No atomics, no workspace, deterministic.
/// * with kUsePDL (Programmatic Dependent Launch, SM90+), issues the first S - 1 stages of W before
///   `griddepcontrol.wait`: the weights do not depend on the previous kernel, so their first bytes stream in while
///   that kernel finishes. The tokens are read and the output written only after the wait.
///
/// A CTA covers RT tiles of 16 rows; warp w works on tile w % RT. The launch shape (variant and C) is chosen on
/// the host from (m, n, k) and the SM count, see sglang/kernels/ops/gemm/skinny_bf16_gemm.py.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>

#include <cstdint>

namespace sglang {
namespace skinny_bf16_gemm {

using namespace device;
namespace cg = cooperative_groups;

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16-byte global -> shared copy through L2 only; copies src_bytes (0 or 16) and zero-fills the rest.
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t addr, uint32_t (&r)[2]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
__device__ __forceinline__ void mma_16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}

/// Shared memory of one launch: the S-stage ring of (16 * RT weight rows + 8 * MT token rows) x KB, then the
/// cluster partials (only used when the cluster has more than one CTA).
template <int MT, int RT, int KB, int S>
constexpr size_t smem_bytes() {
  return sizeof(bf16_t) * size_t(S) * (16 * RT + 8 * MT) * KB + sizeof(float) * size_t(RT) * 8 * MT * 16;
}

template <int MT, int RT, int NW, int KB, int S, bool kUsePDL>
__global__ void __launch_bounds__(NW * 32) skinny_bf16_gemm_kernel(
    const bf16_t* __restrict__ x, const bf16_t* __restrict__ w, bf16_t* __restrict__ out, int m, int n, int k) {
  constexpr int kTok = 8 * MT;               // token rows in shared memory (rows >= m are zero)
  constexpr int kRows = 16 * RT;             // weight rows per CTA
  constexpr int kChunks = KB / 8;            // 16-byte chunks per row per stage
  constexpr int kWarpsPerTile = NW / RT;     // warps splitting one row tile's k range
  constexpr int kWarpK = KB / kWarpsPerTile; // k per warp per stage
  constexpr int kStage = (kRows + kTok) * KB;
  constexpr int kThreads = NW * 32;
  constexpr int kTile = kTok * 16;           // one tile's partial, [token][row]
  constexpr int kElems = RT * kTile;
  static_assert(NW % RT == 0 && kWarpK % 16 == 0 && kChunks % 8 == 0, "unsupported launch variant");

  extern __shared__ __align__(128) unsigned char smem[];
  bf16_t* ring = reinterpret_cast<bf16_t*>(smem);
  float* slots = reinterpret_cast<float*>(smem + sizeof(bf16_t) * S * kStage);

  const int csize = static_cast<int>(gridDim.y), crank = static_cast<int>(blockIdx.y);
  if (csize > 1) cluster_arrive_relaxed();  // paired with the wait before the first remote store

  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int row_base = static_cast<int>(blockIdx.x) * kRows;
  const int k_cta = k / csize;
  const int k_base = crank * k_cta;
  const int stages = k_cta / KB;

  auto issue_w = [&](int stage, int slot) {
    bf16_t* sw = ring + slot * kStage;
    const int k0 = k_base + stage * KB;
#pragma unroll
    for (int c = tid; c < kRows * kChunks; c += kThreads) {
      const int r = c / kChunks, ch = c % kChunks, row = row_base + r;
      const bool ok = row < n;
      cp_async_16(smem_addr(sw + r * KB + (ch ^ (r & 7)) * 8), w + int64_t(ok ? row : 0) * k + k0 + ch * 8, ok ? 16 : 0);
    }
  };
  auto issue_x = [&](int stage, int slot) {
    bf16_t* sx = ring + slot * kStage + kRows * KB;
    const int k0 = k_base + stage * KB;
#pragma unroll
    for (int c = tid; c < kTok * kChunks; c += kThreads) {
      const int t = c / kChunks, ch = c % kChunks;
      const bool ok = t < m;
      cp_async_16(smem_addr(sx + t * KB + (ch ^ (t & 7)) * 8), x + int64_t(ok ? t : 0) * k + k0 + ch * 8, ok ? 16 : 0);
    }
  };

  float acc[MT][4] = {};
  const int tile = warp % RT, kw = warp / RT;
  const int q = lane >> 3, r8 = lane & 7;

  // Prologue: the weights of stages 0..S-2 go out before the PDL wait (no-op without PDL), the tokens after it.
  // Group s holds x(s), and group 0 also holds W(0..S-2), so stage s is complete once groups 0..s are.
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    if (s < stages) issue_w(s, s);
  }
  PDLWaitPrimary<kUsePDL>();
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    if (s < stages) issue_x(s, s);
    cp_async_commit();
  }
  for (int it = 0; it < stages; ++it) {
    cp_async_wait<S - 2>();
    __syncthreads();  // stage `it` is visible to every warp, and every warp is done with the slot refilled below
    if (it + S - 1 < stages) {
      issue_w(it + S - 1, (it + S - 1) % S);
      issue_x(it + S - 1, (it + S - 1) % S);
    }
    cp_async_commit();
    const bf16_t* sw = ring + (it % S) * kStage;
    const bf16_t* sx = sw + kRows * KB;
    // ldmatrix.x4 lanes 8q..8q+7 address matrix q: rows (q & 1) * 8 + r8 of the tile, k chunk (q >> 1).
    const bf16_t* a_row = sw + (tile * 16 + (q & 1) * 8 + r8) * KB;
#pragma unroll
    for (int kk = kw * kWarpK; kk < (kw + 1) * kWarpK; kk += 16) {
      uint32_t a[4];
      ldmatrix_x4(smem_addr(a_row + (((kk >> 3) + (q >> 1)) ^ r8) * 8), a);
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        // ldmatrix.x2 lanes 8q..8q+7 (q = 0, 1) address token rows 8j + r8, k chunk q.
        uint32_t b[2];
        ldmatrix_x2(smem_addr(sx + (j * 8 + r8) * KB + (((kk >> 3) + (q & 1)) ^ r8) * 8), b);
        mma_16816(acc[j], a, b);
      }
    }
  }
  cp_async_wait<0>();
  // Every input is read; the dependent kernel may launch (it waits for our completion before reading `out`).
  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();  // the ring is free: reuse it for the warp partials

  float* red = reinterpret_cast<float*>(smem);  // [NW][kTok][16]
  {
    // Accumulator layout of m16n8: lane (g, t) holds rows g and g + 8 of the tile, tokens 2t and 2t + 1.
    const int g = lane >> 2, t = lane & 3;
    float* mine = red + warp * kTile;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      const int tok = j * 8 + 2 * t;
      mine[tok * 16 + g] = acc[j][0];
      mine[(tok + 1) * 16 + g] = acc[j][1];
      mine[tok * 16 + g + 8] = acc[j][2];
      mine[(tok + 1) * 16 + g + 8] = acc[j][3];
    }
  }
  __syncthreads();

  auto warp_sum = [&](int e) {  // the CTA's partial for element e = (tile, token, row), warps in a fixed order
    const int tl = e / kTile, qq = e % kTile;
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < kWarpsPerTile; ++i) sum += red[(i * RT + tl) * kTile + qq];
    return sum;
  };
  auto store = [&](int e, float v) {
    const int tl = e / kTile, qq = e % kTile, tok = qq >> 4, row = row_base + tl * 16 + (qq & 15);
    if (tok < m && row < n) out[int64_t(tok) * n + row] = cast<bf16_t>(v);
  };

  if (csize == 1) {
    for (int e = tid; e < kElems; e += kThreads) store(e, warp_sum(e));
    return;
  }

  // Cluster: rank r owns the elements e with e % C == r; every rank pushes its partial of those to the owner, which
  // adds them in rank order.
  cg::cluster_group cluster = cg::this_cluster();
  const int per = kElems / csize;
  cluster_wait();  // every CTA of the cluster has started, so its shared memory may be written
  for (int e = tid; e < kElems; e += kThreads) {
    float* dst = cluster.map_shared_rank(slots, e % csize);
    dst[crank * per + e / csize] = warp_sum(e);
  }
  cluster.sync();
  for (int i = tid; i < per; i += kThreads) {
    float sum = 0.f;
    for (int c = 0; c < csize; ++c) sum += slots[c * per + i];
    store(i * csize + crank, sum);
  }
}

/// Launch variants (RT, NW, KB, S): row tiles per CTA, warps, k per stage, stages. Index = `variant` below.
template <int V>
struct Variant;
template <>
struct Variant<0> {  // small CTAs: short k ranges, many CTAs
  static constexpr int RT = 1, NW = 4, KB = 256, S = 4;
};
template <>
struct Variant<1> {  // 32 rows per CTA: tall matrices (many row tiles)
  static constexpr int RT = 2, NW = 8, KB = 256, S = 4;
};
template <>
struct Variant<2> {  // long k ranges per CTA: 1 KB row bursts
  static constexpr int RT = 1, NW = 8, KB = 512, S = 3;
};
template <>
struct Variant<3> {  // 64 rows per CTA: shares the token tile across 4 row tiles (larger m)
  static constexpr int RT = 4, NW = 8, KB = 256, S = 3;
};
inline constexpr int kNumVariants = 4;

template <int MT, int V, bool kUsePDL>
void launch(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out, int csize) {
  using T = Variant<V>;
  constexpr size_t smem = smem_bytes<MT, T::RT, T::KB, T::S>();
  auto* kernel = skinny_bf16_gemm_kernel<MT, T::RT, T::NW, T::KB, T::S, kUsePDL>;
  static const bool attr_ok = [&] {
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) ==
           cudaSuccess;
  }();
  host::RuntimeCheck(attr_ok, "skinny_bf16_gemm: cannot reserve ", smem, " bytes of shared memory");
  const int m = static_cast<int>(x.size(0)), k = static_cast<int>(x.size(1)), n = static_cast<int>(w.size(0));
  const dim3 grid(static_cast<unsigned>((n + 16 * T::RT - 1) / (16 * T::RT)), static_cast<unsigned>(csize), 1);
  auto launcher = host::LaunchKernel(grid, dim3(T::NW * 32), x.device(), smem);
  if (csize > 1) launcher.enable_cluster(dim3(1, static_cast<unsigned>(csize), 1));
  launcher.enable_pdl(kUsePDL);
  launcher(
      kernel,
      static_cast<const bf16_t*>(x.data_ptr()),
      static_cast<const bf16_t*>(w.data_ptr()),
      static_cast<bf16_t*>(out.data_ptr()),
      m,
      n,
      k);
}

template <int MT, bool kUsePDL>
void launch_variant(
    const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out, int v, int csize) {
  switch (v) {
    case 0: return launch<MT, 0, kUsePDL>(x, w, out, csize);
    case 1: return launch<MT, 1, kUsePDL>(x, w, out, csize);
    case 2: return launch<MT, 2, kUsePDL>(x, w, out, csize);
    default: return launch<MT, 3, kUsePDL>(x, w, out, csize);
  }
}

/// out [m, n] = x [m, k] @ w [n, k]^T; contiguous BF16 tensors on one device, 1 <= m <= 32, k a multiple of
/// cluster * KB(variant). `variant` and `cluster` come from the host-side launch rule. kUsePDL launches with
/// Programmatic Dependent Launch (SM90+; the module is built with it only where the arch supports it).
template <bool kUsePDL>
void run(
    const tvm::ffi::TensorView x,
    const tvm::ffi::TensorView w,
    const tvm::ffi::TensorView out,
    int64_t variant,
    int64_t cluster) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto M = SymbolicSize{"m"};
  auto N = SymbolicSize{"n"};
  auto K = SymbolicSize{"k"};
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).verify(w);
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
  const int64_t m = M.unwrap(), k = K.unwrap();
  RuntimeCheck(m >= 1 && m <= 32, "skinny_bf16_gemm: m must be in [1, 32], got ", m);
  RuntimeCheck(variant >= 0 && variant < kNumVariants, "skinny_bf16_gemm: bad variant ", variant);
  RuntimeCheck(cluster == 1 || cluster == 2 || cluster == 4 || cluster == 8, "skinny_bf16_gemm: bad cluster ", cluster);
  const int64_t kb = (variant == 2) ? 512 : 256;
  RuntimeCheck(k % (cluster * kb) == 0, "skinny_bf16_gemm: k = ", k, " is not a multiple of ", cluster * kb);
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
      "skinny_bf16_gemm: x and w must be 16-byte aligned");
  const int v = static_cast<int>(variant), c = static_cast<int>(cluster);
  if (m <= 8) return launch_variant<1, kUsePDL>(x, w, out, v, c);
  if (m <= 16) return launch_variant<2, kUsePDL>(x, w, out, v, c);
  return launch_variant<4, kUsePDL>(x, w, out, v, c);
}

}  // namespace skinny_bf16_gemm
}  // namespace sglang
