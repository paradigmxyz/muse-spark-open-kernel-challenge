/**
 * \brief Large-M W4A16 MoE over stock's Marlin NVFP4 expert bank on SM90 (wgmma).
 *
 * The forward for T tokens with top-k routing to the local experts:
 *   route        per-expert counts, offsets and the token of each expert slot (block histograms + scan + scatter)
 *   build_table  work units of up to 128 tokens of one expert, largest experts first
 *   gather       expert-sorted copy of the activations
 *   gemm phase 1 a [P, hidden] x w13 -> SiLU(gate) * up [P, intermediate] (BF16)
 *   gemm phase 2 inter x w2 -> down projection times the post-expert norm weight [P, hidden] (FP32)
 *   finish       per-slot RMS norm (eps 1e-8) and the top-k weighted sum -> [T, hidden] (BF16)
 * The GEMMs read the Marlin bank in place (no repack): a persistent grid of one CTA per SM, one producer warp
 * issuing TMA loads of 256 weight rows x 128 tokens into a 4-stage pipeline and two consumer warpgroups doing
 * the dequantization and m64nNk16 wgmma. The arithmetic mirrors stock Marlin's (scale expansion, BF16 rounding
 * of each GEMM, FP32 accumulation), so the result tracks stock's.
 *
 * The wgmma GEMM body exists on SM90 only; the Python wrapper refuses other architectures.
 *
 * Work is claimed with an integer atomic on a counter the table kernel resets each forward, and
 * expert slots are placed with shared-memory atomics; neither changes a value (each slot's row is computed on its
 * own and finish sums the top-k slots in a fixed order), so the output does not depend on scheduling. The tensor
 * maps encode the pool and bank pointers, so they are built once by prepare() before CUDA graph capture.
 *
 * The slim build (-DMUSE_SPARK_LARGE_M_SLIM=1) changes only phase 1's SiLU, phase 2's store and finish: SiLU(gate)
 * * up is computed with the instructions stock's activation kernel compiles to (its JIT module is built with
 * --use_fast_math), and phase 2 stores the BF16 down projection (stock's cache3) that finish multiplies by the
 * norm weight in FP32, the product phase 2 otherwise stores. Without the macro this file builds the kernels
 * above unchanged.
 */
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <array>
#include <cuda.h>
#include <cuda_bf16.h>
#include <map>
#include <mutex>
#include <set>
#include <stdint.h>
#include <type_traits>

#ifndef MUSE_SPARK_LARGE_M_SLIM
#define MUSE_SPARK_LARGE_M_SLIM 0
#endif

namespace sglang::marlin_moe_large_m {

constexpr int TOPK = 8;
// The one shape (MarlinMoeLargeM's static_assert) is spelled out below: 4096 is hidden = intermediate (8192 twice
// that, or a BF16 row's bytes; 512 that row's 16-byte vectors, or a 128-word Marlin tile's bytes), and 32 is the
// local experts and also a row's 128-deep K chunks; e * 256 picks expert e's 16-deep k-tiles.

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// Local copies, not sgl_kernel/mbarrier.cuh: the arrive / expect_tx / wait forms here carry a "memory" clobber.
SGL_DEVICE void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
SGL_DEVICE void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
  const uint32_t b = smem_u32(bar);
  uint32_t ok = 0;
  while (!ok) {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok)
        : "r"(b), "r"(parity)
        : "memory");
  }
}
SGL_DEVICE uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// Raw Marlin tiles keep their natural layout of 16-deep k steps. The w2 output is FP32: it mirrors stock Marlin's
// rounding of the down projection before the post-expert norm.
#if MUSE_SPARK_LARGE_M_SLIM
// Slim: the w2 output is that rounding itself, BF16 (stock's cache3); finish applies the norm weight.
template <int PH>
using WgOut = __nv_bfloat16;
#else
template <int PH>
using WgOut = std::conditional_t<PH == 1, __nv_bfloat16, float>;
#endif

// The bank is what prepare_moe_nvfp4_layer_for_marlin (srt/layers/quantization/marlin_utils_fp4.py) builds; scale
// bytes decode as dequant_fp8_scales (jit/csrc/gemm/marlin/dequant.h), and output column n's scale byte sits at
// this column (marlin_permute_scales, then a [0, 2, 1, 3] interleave).
SGL_DEVICE int marlin_scale_column(int n) {
  const int c = (n & ~63) + (n & 7) * 8 + ((n & 63) >> 3);
  return (c & ~3) + ((c & 1) << 1) + ((c & 2) >> 1);
}

// An E4M3 block scale as a BF16 pair, exactly as stock Marlin expands it. Fast: every scale of the bank has its
// sign bit set (checked once at prepare time), which turns the expansion into one multiply-add.
template <bool Fast>
SGL_DEVICE uint32_t marlin_scale_pair(uint8_t m) {
  if constexpr (Fast) return uint32_t(m) * 0x100010u + 0x38003800u;
  const uint32_t b = ((uint32_t(m) & 0x80u) << 7) | ((uint32_t(m) & 0x7fu) << 4);
  return b * 0x10001u;
}

// a0 = (row g, k = 0/1); a1 = (row g + 8, k = 0/1); a2/a3 use k = 8/9.
// Same bits as marlin_frag in marlin_moe_small_batch.cuh (marlin_scale_pair as its marlin_scale2, per byte).
SGL_DEVICE void marlin_dequant_word(uint32_t q, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x01c001c0u, S = 0x80008000u;
  a[0] = ((q << 6) & M) | ((q << 12) & S);
  a[1] = ((q >> 2) & M) | ((q << 4) & S);
  a[2] = ((q << 2) & M) | ((q << 8) & S);
  a[3] = ((q >> 6) & M) | (q & S);
}

SGL_DEVICE float mirror_gemm(float acc, float gs) {
  return __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(acc)) * gs));
}
SGL_DEVICE float2 marlin_y_read2(const float* p) {
  return make_float2(p[0], p[1]);
}

SGL_DEVICE float marlin_down(float acc, float gs, float nw) {
  return mirror_gemm(acc, gs) * nw;
}
#if MUSE_SPARK_LARGE_M_SLIM
// mirror_gemm's BF16 value itself: __bfloat162float(marlin_down_bf16(acc, gs)) == mirror_gemm(acc, gs).
SGL_DEVICE __nv_bfloat16 marlin_down_bf16(float acc, float gs) {
  return __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(acc)) * gs);
}
// marlin_down's FP32 product, from the stored BF16 (exactly mirror_gemm's value) and the same norm weight.
SGL_DEVICE float2 marlin_y_read2(const __nv_bfloat16* p, const float* w) {
  const float2 y = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
  return make_float2(y.x * w[0], y.y * w[1]);
}
#endif
#if MUSE_SPARK_LARGE_M_SLIM
// SiLU(gate) * up as stock computes it: stock's Marlin path calls silu_and_mul, whose JIT module
// (kernels/ops/activation/activation.py: activation_module, get_activation_cuda_cflags) builds
// elementwise/activation.cuh's x / (1.0f + expf(-x)) * up with --use_fast_math. These are the five instructions
// nvcc emits for it on sm_90a; this file builds without --use_fast_math, so FTZ stays inside the SiLU.
SGL_DEVICE float stock_silu_mul(float gate, float up) {
  float r;
  asm("{\n .reg .f32 t;\n"
      " mul.ftz.f32 t, %1, 0fBFB8AA3B;\n"  // gate * -log2(e)
      " ex2.approx.ftz.f32 t, t;\n"        // expf(-gate)
      " add.ftz.f32 t, t, 0f3F800000;\n"   // 1 + expf(-gate)
      " div.approx.ftz.f32 t, %1, t;\n"    // SiLU(gate)
      " mul.ftz.f32 %0, %2, t;\n}"         // up * SiLU(gate), stock's operand order
      : "=f"(r)
      : "f"(gate), "f"(up));
  return r;
}
#endif

// w13: two 3D weight boxes, gate then up, with [half][step][tile][word] shared layout.
// Scales keep [step][half][128 bytes]. w2: 3D weights and 2D scales.
// Every word still uses lane*4+ww: no bank-conflict workaround or shared swizzle.
template <int PH, int Rows>
SGL_DEVICE void marlin_tensor_stage(
    uint8_t* dst, const CUtensorMap* wm, const CUtensorMap* sm, int e, int rb, int chunk, uint64_t* full) {
  static_assert(Rows == 256, "the tensor boxes use 256 rows");
  const int kt = e * 256 + chunk * 8;
  const uint32_t d = smem_u32(dst), sd = smem_u32(dst + Rows * 64), bar = smem_u32(full);
  if constexpr (PH == 1) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2,%3,%4}], [%5];" ::"r"(d),
        "l"(wm),
        "r"(0),
        "r"(rb * 2),
        "r"(kt),
        "r"(bar)
        : "memory");
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2,%3,%4}], [%5];" ::"r"(smem_u32(dst + Rows * 32)),
        "l"(wm),
        "r"(0),
        "r"(rb * 2 + 64),
        "r"(kt),
        "r"(bar)
        : "memory");
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2,%3,%4}], [%5];" ::"r"(sd),
        "l"(sm),
        "r"(rb * 128),
        "r"(0),
        "r"(kt),
        "r"(bar)
        : "memory");
  } else {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2,%3,%4}], [%5];" ::"r"(d),
        "l"(wm),
        "r"(0),
        "r"(rb * 4),
        "r"(kt),
        "r"(bar)
        : "memory");
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2,%3}], [%4];" ::"r"(sd),
        "l"(sm),
        "r"(rb * 256),
        "r"(kt),
        "r"(bar)
        : "memory");
  }
}

template <int PH, bool Fast, int Rows>
SGL_DEVICE void marlin_unpack(const uint8_t* slot, int warp, int lane, int step, uint32_t (&a)[2][4]) {
  const int wg = warp >> 2, ww = warp & 3, g = lane >> 2;
#pragma unroll
  for (int tile = 0; tile < 2; ++tile) {
    const int nt = PH == 1 ? tile * 2 + wg : wg * 2 + tile;
    const int wb = PH == 1 ? tile * (Rows * 32) + step * (Rows * 4) + wg * 512 : step * Rows * 8 + nt * 512;
    const auto* words = reinterpret_cast<const uint32_t*>(slot + wb);
    const uint32_t q = words[lane * 4 + ww];
    const int n = nt * 64 + ww * 16 + g;
    const auto* sf = slot + Rows * 64 + step * Rows;
    const uint32_t sa = marlin_scale_pair<Fast>(sf[marlin_scale_column(n)]);
    const uint32_t sb = marlin_scale_pair<Fast>(sf[marlin_scale_column(n + 8)]);
    marlin_dequant_word(q, a[tile]);
    a[tile][0] = bf16x2_mul(a[tile][0], sa);
    a[tile][2] = bf16x2_mul(a[tile][2], sa);
    a[tile][1] = bf16x2_mul(a[tile][1], sb);
    a[tile][3] = bf16x2_mul(a[tile][3], sb);
  }
}

__global__ void __launch_bounds__(256) lg_finish(
    const int* __restrict__ flatpos,
    const float* __restrict__ topk_w,
#if MUSE_SPARK_LARGE_M_SLIM
    const float* __restrict__ normw,
    const __nv_bfloat16* __restrict__ ybuf,
#else
    const float* __restrict__ ybuf,
#endif
    __nv_bfloat16* __restrict__ out) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[8][TOPK];
  int pos[TOPK];
  float ss[TOPK];
#if MUSE_SPARK_LARGE_M_SLIM
  float nw[16];  // this thread's 16 columns of the norm weight (finish() checks 16-byte alignment)
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float4 v = reinterpret_cast<const float4*>(normw)[tid * 4 + q];
    nw[4 * q] = v.x, nw[4 * q + 1] = v.y, nw[4 * q + 2] = v.z, nw[4 * q + 3] = v.w;
  }
#endif
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    pos[s] = flatpos[tok * TOPK + s];
    ss[s] = 0.f;
    if (pos[s] >= 0) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#if MUSE_SPARK_LARGE_M_SLIM
          const float2 f = marlin_y_read2(
              ybuf + static_cast<long long>(pos[s]) * 4096 + tid * 16 + h * 8 + q * 2, nw + h * 8 + q * 2);
#else
          const float2 f = marlin_y_read2(ybuf + static_cast<long long>(pos[s]) * 4096 + tid * 16 + h * 8 + q * 2);
#endif
          ss[s] += f.x * f.x + f.y * f.y;
        }
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1)
      ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], d);
    if (lane == 0) red[warp][s] = ss[s];
  }
  __syncthreads();
  float accv[16];
#pragma unroll
  for (int q = 0; q < 16; ++q)
    accv[q] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    if (pos[s] < 0) continue;
    float tot = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi)
      tot += red[wi][s];
    // eps 1e-8 is Muse Spark's post_norm_eps; muse_spark_fp4_moe_sm90.py binds only post-expert norms with it.
    const float scale = topk_w[tok * TOPK + s] * rsqrtf(tot * (1.f / 4096.f) + 1e-8f);

#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#if MUSE_SPARK_LARGE_M_SLIM
        const float2 f =
            marlin_y_read2(ybuf + static_cast<long long>(pos[s]) * 4096 + tid * 16 + h * 8 + q * 2, nw + h * 8 + q * 2);
#else
        const float2 f = marlin_y_read2(ybuf + static_cast<long long>(pos[s]) * 4096 + tid * 16 + h * 8 + q * 2);
#endif
        accv[h * 8 + 2 * q] += scale * f.x;
        accv[h * 8 + 2 * q + 1] += scale * f.y;
      }
    }
  }
  uint32_t packed[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(accv[2 * q], accv[2 * q + 1]);
    packed[q] = *reinterpret_cast<const uint32_t*>(&b);
  }
  uint4* op = reinterpret_cast<uint4*>(out + static_cast<long long>(tok) * 4096 + tid * 16);
  op[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  op[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}

constexpr int WG_STAGES = 4;          // shared-memory pipeline stages
constexpr int LG_WG_DEPTH = 2;        // wgmma groups in flight per warpgroup
constexpr int LG_WG_CHUNK_BATCH = 2;  // k-chunks consumed between pipeline drains
constexpr int WG_ROWS = 256;          // weight rows (output columns) per work unit
constexpr int WG_TOK = 128;           // tokens per work unit
constexpr int WG_NC = 8;              // consumer warps (two warpgroups)
constexpr int WG_CTA_SM = 1;          // CTAs per SM (persistent grid)
constexpr int WG_PROD_REG = 40;       // registers per producer thread (setmaxnreg)
constexpr int WG_CONS_REG = 232;      // registers per consumer thread (setmaxnreg)
// Stage bytes: per weight row and 128-deep chunk 64 B of 4-bit codes + 8 B of scale bytes; per token 128 BF16.
constexpr int WG_W = WG_ROWS * 72;
constexpr int WG_SLOT = WG_W + WG_TOK * 256;
// setmaxnreg moves registers within the CTA's launch allocation (64K over 384 threads, rounded down to 8: 168).
static_assert(
    WG_NC * WG_CONS_REG + 4 * WG_PROD_REG <= (WG_NC + 4) * ((65536 / ((WG_NC + 4) * 32)) & ~7),
    "setmaxnreg asks for more registers than the CTA holds");

SGL_DEVICE void wg_publish(volatile int* p, int v) {
  asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(smem_u32(const_cast<int*>(p))), "r"(v) : "memory");
}
SGL_DEVICE int wg_acquire(volatile int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_u32(const_cast<int*>(p))) : "memory");
  return v;
}
struct WgMaps {
  CUtensorMap wg[5], weights, scales;
};
// Work-table header; three int arrays of cap entries follow it: expert, first row and rows of each work unit.
struct WgTab {
  int n, claim[2], cap;
};
__global__ void wg_table(const int* cnt, const int* offs, WgTab* tab, int cap) {
  if (threadIdx.x || blockIdx.x) return;
  tab->cap = cap;
  int order[32];
  for (int i = 0; i < 32; ++i)
    order[i] = i;
  for (int i = 0; i < 32; ++i)
    for (int j = i + 1; j < 32; ++j)
      if (cnt[order[j]] > cnt[order[i]]) {
        int v = order[i];
        order[i] = order[j];
        order[j] = v;
      }
  int n = 0;
  for (int i = 0; i < 32; ++i) {
    int e = order[i], c = cnt[e], off = e ? offs[e - 1] : 0;
    for (int j = 0; j < c; j += WG_TOK) {
      reinterpret_cast<int*>(tab + 1)[0 * tab->cap + n] = e;
      reinterpret_cast<int*>(tab + 1)[1 * tab->cap + n] = off + j;
      reinterpret_cast<int*>(tab + 1)[2 * tab->cap + n] = min(WG_TOK, c - j);
      ++n;
    }
  }
  tab->n = n;
  tab->claim[0] = tab->claim[1] = 0;
}
__global__ void wg_gather(const __nv_bfloat16* x, const int* toks, const int* offs, __nv_bfloat16* a) {
  long long n = static_cast<long long>(offs[31]) * 512;
  for (long long i = blockIdx.x * 256LL + threadIdx.x; i < n; i += gridDim.x * 256LL) {
    int p = i / 512, j = i % 512;
    reinterpret_cast<uint4*>(a)[i] = reinterpret_cast<const uint4*>(x)[static_cast<long long>(toks[p]) * 512 + j];
  }
}
inline WgMaps wg_maps(void* x, int rows, void* w, void* sf, int phase) {
  WgMaps maps;
  for (int j = 0; j < 5; ++j) {
    int g = 1 << j;
    uint64_t dims[3] = {64, uint64_t(rows), 64}, strides[2] = {8192, 128};
    uint32_t box[3] = {64, uint32_t(g * 8), 2}, es[3] = {1, 1, 1};
    CUresult r = cuTensorMapEncodeTiled(
        &maps.wg[j],
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        3,
        x,
        dims,
        strides,
        box,
        es,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    host::RuntimeCheck(r == CUDA_SUCCESS, "activation tensor map: CUresult ", int(r));
  }
  uint32_t es[4] = {1, 1, 1, 1};
  uint64_t wd[3] = {128, uint64_t(phase == 1 ? 128 : 64), 32 * 256};
  uint64_t ws[2] = {512, uint64_t(phase == 1 ? 65536 : 32768)};
  uint32_t wb[3] = {128, uint32_t(phase == 1 ? 2 : 4), 8};
  CUresult r = cuTensorMapEncodeTiled(
      &maps.weights,
      CU_TENSOR_MAP_DATA_TYPE_UINT32,
      3,
      w,
      wd,
      ws,
      wb,
      es,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(r == CUDA_SUCCESS, "Marlin weight tensor map: CUresult ", int(r));
  uint64_t sd[3] = {4096, uint64_t(phase == 1 ? 2 : 32 * 256), 32 * 256}, ss[2] = {4096, 8192};
  uint32_t sb[3] = {uint32_t(phase == 1 ? 128 : 256), uint32_t(phase == 1 ? 2 : 8), 8};
  r = cuTensorMapEncodeTiled(
      &maps.scales,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      phase == 1 ? 3 : 2,
      sf,
      sd,
      ss,
      sb,
      es,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(r == CUDA_SUCCESS, "Marlin scale tensor map: CUresult ", int(r));
  return maps;
}
SGL_DEVICE void wg_tma(void* d, const CUtensorMap* map, int c, int row, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3,%4}], [%5];" ::"r"(
          smem_u32(d)),
      "l"(map),
      "r"(0),
      "r"(row),
      "r"(c * 2),
      "r"(smem_u32(bar))
      : "memory");
}
// Operand fences (CUTLASS's warpgroup_fence_operand): wgmma.mma_async reads its A registers and accumulators until
// wgmma.wait_group retires the group, which the compiler cannot see; these opaque uses stop it from reusing or
// reading them earlier.
SGL_DEVICE void lg_wg_keep_a(uint32_t (&a)[2][4]) {
  asm volatile(""
               : "+r"(a[0][0]),
                 "+r"(a[0][1]),
                 "+r"(a[0][2]),
                 "+r"(a[0][3]),
                 "+r"(a[1][0]),
                 "+r"(a[1][1]),
                 "+r"(a[1][2]),
                 "+r"(a[1][3])::"memory");
}
template <int G>
SGL_DEVICE void lg_wg_keep_c(float (&acc)[2][G][4]) {
#pragma unroll
  for (int tile = 0; tile < 2; ++tile)
#pragma unroll
    for (int gi = 0; gi < G; ++gi)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        asm volatile("" : "+f"(acc[tile][gi][j])::"memory");
}
// SW128 K-major: each token row has 64 BF16, 128 B; eight rows advance SBO=1024 B.
// Each 16-deep k step advances the descriptor 32 B, with the same swizzle origin.
SGL_DEVICE uint64_t lg_wg_desc(const void* p) {
  return uint64_t(smem_u32(p) >> 4) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}
template <int G, int D>
SGL_DEVICE void wg_batch(float (&acc)[2][G][4], uint32_t (&a)[2][4], uint64_t b) {
  if constexpr (G == 1)
    asm volatile(
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%8,%9,%10,%11}, %16, 1, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%4,%5,%6,%7}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned %17;\n"
        : "+f"(acc[0][0][0]),
          "+f"(acc[0][0][1]),
          "+f"(acc[0][0][2]),
          "+f"(acc[0][0][3]),
          "+f"(acc[1][0][0]),
          "+f"(acc[1][0][1]),
          "+f"(acc[1][0][2]),
          "+f"(acc[1][0][3]),
          "+r"(a[0][0]),
          "+r"(a[0][1]),
          "+r"(a[0][2]),
          "+r"(a[0][3]),
          "+r"(a[1][0]),
          "+r"(a[1][1]),
          "+r"(a[1][2]),
          "+r"(a[1][3])
        : "l"(b), "n"(D - 1)
        : "memory");
  else if constexpr (G == 2)
    asm volatile(
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17,%18,%19}, %24, 1, 1, "
        "1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15}, {%20,%21,%22,%23}, %24, "
        "1, 1, 1, 0;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned %25;\n"
        : "+f"(acc[0][0][0]),
          "+f"(acc[0][0][1]),
          "+f"(acc[0][0][2]),
          "+f"(acc[0][0][3]),
          "+f"(acc[0][1][0]),
          "+f"(acc[0][1][1]),
          "+f"(acc[0][1][2]),
          "+f"(acc[0][1][3]),
          "+f"(acc[1][0][0]),
          "+f"(acc[1][0][1]),
          "+f"(acc[1][0][2]),
          "+f"(acc[1][0][3]),
          "+f"(acc[1][1][0]),
          "+f"(acc[1][1][1]),
          "+f"(acc[1][1][2]),
          "+f"(acc[1][1][3]),
          "+r"(a[0][0]),
          "+r"(a[0][1]),
          "+r"(a[0][2]),
          "+r"(a[0][3]),
          "+r"(a[1][0]),
          "+r"(a[1][1]),
          "+r"(a[1][2]),
          "+r"(a[1][3])
        : "l"(b), "n"(D - 1)
        : "memory");
  else if constexpr (G == 4)
    asm volatile(
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "{%32,%33,%34,%35}, %40, 1, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %40, 1, 1, 1, 0;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned %41;\n"
        : "+f"(acc[0][0][0]),
          "+f"(acc[0][0][1]),
          "+f"(acc[0][0][2]),
          "+f"(acc[0][0][3]),
          "+f"(acc[0][1][0]),
          "+f"(acc[0][1][1]),
          "+f"(acc[0][1][2]),
          "+f"(acc[0][1][3]),
          "+f"(acc[0][2][0]),
          "+f"(acc[0][2][1]),
          "+f"(acc[0][2][2]),
          "+f"(acc[0][2][3]),
          "+f"(acc[0][3][0]),
          "+f"(acc[0][3][1]),
          "+f"(acc[0][3][2]),
          "+f"(acc[0][3][3]),
          "+f"(acc[1][0][0]),
          "+f"(acc[1][0][1]),
          "+f"(acc[1][0][2]),
          "+f"(acc[1][0][3]),
          "+f"(acc[1][1][0]),
          "+f"(acc[1][1][1]),
          "+f"(acc[1][1][2]),
          "+f"(acc[1][1][3]),
          "+f"(acc[1][2][0]),
          "+f"(acc[1][2][1]),
          "+f"(acc[1][2][2]),
          "+f"(acc[1][2][3]),
          "+f"(acc[1][3][0]),
          "+f"(acc[1][3][1]),
          "+f"(acc[1][3][2]),
          "+f"(acc[1][3][3]),
          "+r"(a[0][0]),
          "+r"(a[0][1]),
          "+r"(a[0][2]),
          "+r"(a[0][3]),
          "+r"(a[1][0]),
          "+r"(a[1][1]),
          "+r"(a[1][2]),
          "+r"(a[1][3])
        : "l"(b), "n"(D - 1)
        : "memory");
  else if constexpr (G == 8)
    asm volatile(
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%"
        "29,%30,%31}, {%64,%65,%66,%67}, %72, 1, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%"
        "59,%60,%61,%62,%63}, {%68,%69,%70,%71}, %72, 1, 1, 1, 0;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned %73;\n"
        : "+f"(acc[0][0][0]),
          "+f"(acc[0][0][1]),
          "+f"(acc[0][0][2]),
          "+f"(acc[0][0][3]),
          "+f"(acc[0][1][0]),
          "+f"(acc[0][1][1]),
          "+f"(acc[0][1][2]),
          "+f"(acc[0][1][3]),
          "+f"(acc[0][2][0]),
          "+f"(acc[0][2][1]),
          "+f"(acc[0][2][2]),
          "+f"(acc[0][2][3]),
          "+f"(acc[0][3][0]),
          "+f"(acc[0][3][1]),
          "+f"(acc[0][3][2]),
          "+f"(acc[0][3][3]),
          "+f"(acc[0][4][0]),
          "+f"(acc[0][4][1]),
          "+f"(acc[0][4][2]),
          "+f"(acc[0][4][3]),
          "+f"(acc[0][5][0]),
          "+f"(acc[0][5][1]),
          "+f"(acc[0][5][2]),
          "+f"(acc[0][5][3]),
          "+f"(acc[0][6][0]),
          "+f"(acc[0][6][1]),
          "+f"(acc[0][6][2]),
          "+f"(acc[0][6][3]),
          "+f"(acc[0][7][0]),
          "+f"(acc[0][7][1]),
          "+f"(acc[0][7][2]),
          "+f"(acc[0][7][3]),
          "+f"(acc[1][0][0]),
          "+f"(acc[1][0][1]),
          "+f"(acc[1][0][2]),
          "+f"(acc[1][0][3]),
          "+f"(acc[1][1][0]),
          "+f"(acc[1][1][1]),
          "+f"(acc[1][1][2]),
          "+f"(acc[1][1][3]),
          "+f"(acc[1][2][0]),
          "+f"(acc[1][2][1]),
          "+f"(acc[1][2][2]),
          "+f"(acc[1][2][3]),
          "+f"(acc[1][3][0]),
          "+f"(acc[1][3][1]),
          "+f"(acc[1][3][2]),
          "+f"(acc[1][3][3]),
          "+f"(acc[1][4][0]),
          "+f"(acc[1][4][1]),
          "+f"(acc[1][4][2]),
          "+f"(acc[1][4][3]),
          "+f"(acc[1][5][0]),
          "+f"(acc[1][5][1]),
          "+f"(acc[1][5][2]),
          "+f"(acc[1][5][3]),
          "+f"(acc[1][6][0]),
          "+f"(acc[1][6][1]),
          "+f"(acc[1][6][2]),
          "+f"(acc[1][6][3]),
          "+f"(acc[1][7][0]),
          "+f"(acc[1][7][1]),
          "+f"(acc[1][7][2]),
          "+f"(acc[1][7][3]),
          "+r"(a[0][0]),
          "+r"(a[0][1]),
          "+r"(a[0][2]),
          "+r"(a[0][3]),
          "+r"(a[1][0]),
          "+r"(a[1][1]),
          "+r"(a[1][2]),
          "+r"(a[1][3])
        : "l"(b), "n"(D - 1)
        : "memory");
  else if constexpr (G == 16)
    asm volatile(
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%"
        "29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%"
        "56,%57,%58,%59,%60,%61,%62,%63}, {%128,%129,%130,%131}, %136, 1, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%"
        "91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,"
        "%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%132,"
        "%133,%134,%135}, %136, 1, 1, 1, 0;\n"
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned %137;\n"
        : "+f"(acc[0][0][0]),
          "+f"(acc[0][0][1]),
          "+f"(acc[0][0][2]),
          "+f"(acc[0][0][3]),
          "+f"(acc[0][1][0]),
          "+f"(acc[0][1][1]),
          "+f"(acc[0][1][2]),
          "+f"(acc[0][1][3]),
          "+f"(acc[0][2][0]),
          "+f"(acc[0][2][1]),
          "+f"(acc[0][2][2]),
          "+f"(acc[0][2][3]),
          "+f"(acc[0][3][0]),
          "+f"(acc[0][3][1]),
          "+f"(acc[0][3][2]),
          "+f"(acc[0][3][3]),
          "+f"(acc[0][4][0]),
          "+f"(acc[0][4][1]),
          "+f"(acc[0][4][2]),
          "+f"(acc[0][4][3]),
          "+f"(acc[0][5][0]),
          "+f"(acc[0][5][1]),
          "+f"(acc[0][5][2]),
          "+f"(acc[0][5][3]),
          "+f"(acc[0][6][0]),
          "+f"(acc[0][6][1]),
          "+f"(acc[0][6][2]),
          "+f"(acc[0][6][3]),
          "+f"(acc[0][7][0]),
          "+f"(acc[0][7][1]),
          "+f"(acc[0][7][2]),
          "+f"(acc[0][7][3]),
          "+f"(acc[0][8][0]),
          "+f"(acc[0][8][1]),
          "+f"(acc[0][8][2]),
          "+f"(acc[0][8][3]),
          "+f"(acc[0][9][0]),
          "+f"(acc[0][9][1]),
          "+f"(acc[0][9][2]),
          "+f"(acc[0][9][3]),
          "+f"(acc[0][10][0]),
          "+f"(acc[0][10][1]),
          "+f"(acc[0][10][2]),
          "+f"(acc[0][10][3]),
          "+f"(acc[0][11][0]),
          "+f"(acc[0][11][1]),
          "+f"(acc[0][11][2]),
          "+f"(acc[0][11][3]),
          "+f"(acc[0][12][0]),
          "+f"(acc[0][12][1]),
          "+f"(acc[0][12][2]),
          "+f"(acc[0][12][3]),
          "+f"(acc[0][13][0]),
          "+f"(acc[0][13][1]),
          "+f"(acc[0][13][2]),
          "+f"(acc[0][13][3]),
          "+f"(acc[0][14][0]),
          "+f"(acc[0][14][1]),
          "+f"(acc[0][14][2]),
          "+f"(acc[0][14][3]),
          "+f"(acc[0][15][0]),
          "+f"(acc[0][15][1]),
          "+f"(acc[0][15][2]),
          "+f"(acc[0][15][3]),
          "+f"(acc[1][0][0]),
          "+f"(acc[1][0][1]),
          "+f"(acc[1][0][2]),
          "+f"(acc[1][0][3]),
          "+f"(acc[1][1][0]),
          "+f"(acc[1][1][1]),
          "+f"(acc[1][1][2]),
          "+f"(acc[1][1][3]),
          "+f"(acc[1][2][0]),
          "+f"(acc[1][2][1]),
          "+f"(acc[1][2][2]),
          "+f"(acc[1][2][3]),
          "+f"(acc[1][3][0]),
          "+f"(acc[1][3][1]),
          "+f"(acc[1][3][2]),
          "+f"(acc[1][3][3]),
          "+f"(acc[1][4][0]),
          "+f"(acc[1][4][1]),
          "+f"(acc[1][4][2]),
          "+f"(acc[1][4][3]),
          "+f"(acc[1][5][0]),
          "+f"(acc[1][5][1]),
          "+f"(acc[1][5][2]),
          "+f"(acc[1][5][3]),
          "+f"(acc[1][6][0]),
          "+f"(acc[1][6][1]),
          "+f"(acc[1][6][2]),
          "+f"(acc[1][6][3]),
          "+f"(acc[1][7][0]),
          "+f"(acc[1][7][1]),
          "+f"(acc[1][7][2]),
          "+f"(acc[1][7][3]),
          "+f"(acc[1][8][0]),
          "+f"(acc[1][8][1]),
          "+f"(acc[1][8][2]),
          "+f"(acc[1][8][3]),
          "+f"(acc[1][9][0]),
          "+f"(acc[1][9][1]),
          "+f"(acc[1][9][2]),
          "+f"(acc[1][9][3]),
          "+f"(acc[1][10][0]),
          "+f"(acc[1][10][1]),
          "+f"(acc[1][10][2]),
          "+f"(acc[1][10][3]),
          "+f"(acc[1][11][0]),
          "+f"(acc[1][11][1]),
          "+f"(acc[1][11][2]),
          "+f"(acc[1][11][3]),
          "+f"(acc[1][12][0]),
          "+f"(acc[1][12][1]),
          "+f"(acc[1][12][2]),
          "+f"(acc[1][12][3]),
          "+f"(acc[1][13][0]),
          "+f"(acc[1][13][1]),
          "+f"(acc[1][13][2]),
          "+f"(acc[1][13][3]),
          "+f"(acc[1][14][0]),
          "+f"(acc[1][14][1]),
          "+f"(acc[1][14][2]),
          "+f"(acc[1][14][3]),
          "+f"(acc[1][15][0]),
          "+f"(acc[1][15][1]),
          "+f"(acc[1][15][2]),
          "+f"(acc[1][15][3]),
          "+r"(a[0][0]),
          "+r"(a[0][1]),
          "+r"(a[0][2]),
          "+r"(a[0][3]),
          "+r"(a[1][0]),
          "+r"(a[1][1]),
          "+r"(a[1][2]),
          "+r"(a[1][3])
        : "l"(b), "n"(D - 1)
        : "memory");
}
template <int PH, int G, bool FAST>
SGL_DEVICE void lg_unit_wg(
    uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    int& it,
    int lane,
    int warp,
    int e,
    int pos0,
    int ntok,
    int rb,
    const float* __restrict__ gs,
    const float* __restrict__ normw,
    WgOut<PH>* __restrict__ outbuf,
    int chunks) {
  // Depth D: wgmma groups in flight per warpgroup.
  constexpr int D = LG_WG_DEPTH;
  static_assert(D == 2 || D == 4 || D == 8, "WGMMA depth");
  const int g = lane >> 2, t = lane & 3;
  float acc[2][G][4] = {};
  uint32_t a[D][2][4] = {};
  lg_wg_keep_c<G>(acc);
  for (int c = 0; c < chunks; c += LG_WG_CHUNK_BATCH) {
    constexpr int CB = LG_WG_CHUNK_BATCH;
#pragma unroll
    for (int cj = 0; cj < CB; ++cj, ++it) {
      const int s = it % WG_STAGES;
      mbar_wait(&full[s], (it / WG_STAGES) & 1);
      const uint8_t* slot = smem + s * WG_SLOT;
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        marlin_unpack<PH, FAST, WG_ROWS>(slot, warp, lane, step, a[step % D]);
        const uint64_t b = lg_wg_desc(slot + WG_W + (step / 4) * (G * 8 * 128) + (step % 4) * 32);
        wg_batch<G, D>(acc, a[step % D], b);
        // a[(step + 1) % D] fed the group issued D - 1 batches ago, which this batch's wait_group D - 1 retired.
        lg_wg_keep_a(a[(step + 1) % D]);
      }
      // No fence.proxy.async (unlike marlin_moe_small_batch.cuh): every ld.shared of this slot fed a wgmma group
      // that has retired, so none is pending, and wgmma reads its shared operand through the async proxy.
      if (cj) {
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[(it - 1) % WG_STAGES]);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < D; ++j)
      lg_wg_keep_a(a[j]);
    lg_wg_keep_c<G>(acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[(it - 1) % WG_STAGES]);
  }
  const float gsc = PH == 1 ? gs[2 * e] : gs[e];
  if constexpr (PH == 1) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int col = rb * (WG_ROWS / 2) + (warp >> 2) * 64 + (warp & 3) * 16 + g + half * 8;
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
            const float gate = mirror_gemm(acc[0][gi][half * 2 + j], gsc);
            const float up = mirror_gemm(acc[1][gi][half * 2 + j], gsc);
#if MUSE_SPARK_LARGE_M_SLIM
            outbuf[static_cast<long long>(pos0 + i) * 4096 + col] = __float2bfloat16_rn(stock_silu_mul(gate, up));
#else
            outbuf[static_cast<long long>(pos0 + i) * 4096 + col] =
                __float2bfloat16_rn(gate / (1.f + expf(-gate)) * up);
#endif
          }
        }
    }
  } else {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int row0 = rb * WG_ROWS + ((warp >> 2) * 8 + (warp & 3) + tile * 4) * 16 + g, row1 = row0 + 8;
#if !MUSE_SPARK_LARGE_M_SLIM
      const float n0 = normw[row0], n1 = normw[row1];
#endif
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
#if MUSE_SPARK_LARGE_M_SLIM
            outbuf[static_cast<long long>(pos0 + i) * 4096 + row0] = marlin_down_bf16(acc[tile][gi][j], gsc);
            outbuf[static_cast<long long>(pos0 + i) * 4096 + row1] = marlin_down_bf16(acc[tile][gi][2 + j], gsc);
#else
            outbuf[static_cast<long long>(pos0 + i) * 4096 + row0] = marlin_down(acc[tile][gi][j], gsc, n0);
            outbuf[static_cast<long long>(pos0 + i) * 4096 + row1] = marlin_down(acc[tile][gi][2 + j], gsc, n1);
#endif
          }
        }
    }
  }
}

template <int PH, bool FAST>
__global__ void __launch_bounds__((WG_NC + 4) * 32, WG_CTA_SM) wg_gemm(
    const uint8_t* w,
    const uint8_t* sf,
    const float* gs,
    WgTab* tab,
    const float* normw,
    WgOut<PH>* outbuf,
    const __grid_constant__ WgMaps maps) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int RB = (PH == 1 ? 8192 : 4096) / WG_ROWS;
  if (tab->n == 0) return;
  // The static queue / head come first, so smem and its SW128 token tiles start at 128 mod 1024 with descriptor
  // base offset 0; TMA and wgmma agree there (validated on H200). Re-validate before changing the shared layout.
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + WG_STAGES * WG_SLOT);
  uint64_t* empty = full + WG_STAGES;
  // Eight entries suffice: a unit is 32 ring chunks (more than WG_STAGES), so the producer is at most one unit ahead.
  __shared__ int queue[8];
  __shared__ volatile int head;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  if (tid == 0) {
    head = 0;
    for (int s = 0; s < WG_STAGES; ++s) {
      mbar_init(full + s, 1);
      mbar_init(empty + s, WG_NC);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp >= WG_NC) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(WG_PROD_REG) : "memory");
    // setmaxnreg is per warpgroup: a whole producer warpgroup frees registers for the consumers; one warp copies.
    if (warp > WG_NC) return;
    int it = 0, h = 0;
    for (;;) {
      int u = 0;
      if (lane == 0) {
        u = atomicAdd(tab->claim + PH - 1, 1);
        queue[h % 8] = u < tab->n * RB ? u : -1;
        wg_publish(&head, ++h);
      }
      u = __shfl_sync(0xffffffff, u, 0);
      if (u >= tab->n * RB) break;
      int blk = u / RB, rb = u % RB, e = reinterpret_cast<int*>(tab + 1)[0 * tab->cap + blk],
          pos = reinterpret_cast<int*>(tab + 1)[1 * tab->cap + blk],
          n = reinterpret_cast<int*>(tab + 1)[2 * tab->cap + blk];
      // The token box rounds up to a power-of-two count of 8-row groups; rows past the unit's n tokens (the next
      // unit's, stale or zero-filled) reach only accumulator columns the epilogue skips (i < ntok).
      int g = (n + 7) / 8, mi = 0;
      while ((1 << mi) < g)
        ++mi;
      g = 1 << mi;

      for (int c = 0; c < 32; ++c, ++it) {
        int s = it % WG_STAGES;
        mbar_wait(empty + s, ((it / WG_STAGES) & 1) ^ 1);
        uint8_t* slot = smem + s * WG_SLOT;
        if (lane == 0) {
          mbar_expect_tx(full + s, WG_W + g * 8 * 256);
          marlin_tensor_stage<PH, WG_ROWS>(slot, &maps.weights, &maps.scales, e, rb, c, full + s);
          wg_tma(slot + WG_W, &maps.wg[mi], c, pos, full + s);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(WG_CONS_REG) : "memory");
  int it = 0, tail = 0;
  for (;;) {
    int u = 0;
    if (lane == 0) {
      while (wg_acquire(&head) <= tail) {
      }
      u = queue[tail % 8];
    }
    u = __shfl_sync(0xffffffff, u, 0);
    ++tail;
    if (u < 0) break;
    int blk = u / RB, rb = u % RB, e = reinterpret_cast<int*>(tab + 1)[0 * tab->cap + blk],
        pos = reinterpret_cast<int*>(tab + 1)[1 * tab->cap + blk],
        n = reinterpret_cast<int*>(tab + 1)[2 * tab->cap + blk], g = (n + 7) / 8;
    int mi = 0;
    while ((1 << mi) < g)
      ++mi;
    g = 1 << mi;
#define WG_UNIT(G) lg_unit_wg<PH, G, FAST>(smem, full, empty, it, lane, warp, e, pos, n, rb, gs, normw, outbuf, 32)
    if (g <= 1)
      WG_UNIT(1);
    else if (g <= 2)
      WG_UNIT(2);
    else if (g <= 4)
      WG_UNIT(4);
    else if (g <= 8)
      WG_UNIT(8);
    else
      WG_UNIT(16);
#undef WG_UNIT
  }
#endif
}

// Routing on the device. Block histograms avoid global atomic contention on hot experts.
__global__ void route_hist(const int* ids, const int* ls, int P, int* hist) {
  __shared__ int c[32];
  int t = threadIdx.x;
  if (t < 32) c[t] = 0;
  __syncthreads();
  int p = blockIdx.x * blockDim.x + t, e = p < P ? ids[p] - *ls : -1;
  if (e >= 0 && e < 32) atomicAdd(c + e, 1);
  __syncthreads();
  if (t < 32) hist[blockIdx.x * 32 + t] = c[t];
}
__global__ void route_scan(const int* hist, int nb, int* prefix, int* counts, int* offs) {
  int e = threadIdx.x, c = 0;
  for (int b = 0; b < nb; ++b) {
    prefix[b * 32 + e] = c;
    c += hist[b * 32 + e];
  }
  counts[e] = c;
  int v = c;
  for (int d = 1; d < 32; d *= 2) {
    int w = __shfl_up_sync(0xffffffff, v, d);
    if (e >= d) v += w;
  }
  offs[e] = v;
}
__global__ void
route_scatter(const int* ids, const int* ls, int P, const int* prefix, const int* offs, int* toks, int* inv) {
  __shared__ int run[32];
  int t = threadIdx.x;
  if (t < 32) run[t] = 0;
  __syncthreads();
  int p = blockIdx.x * blockDim.x + t;
  if (p >= P) return;
  int e = ids[p] - *ls, pos = -1;
  if (e >= 0 && e < 32) {
    pos = (e ? offs[e - 1] : 0) + prefix[blockIdx.x * 32 + e] + atomicAdd(run + e, 1);
    toks[pos] = p / 8;
  }
  inv[p] = pos;
}

constexpr size_t kSmemBytes = WG_STAGES * WG_SLOT + 2 * WG_STAGES * 8;

using BankKey = std::array<uintptr_t, 5>;  // device, pool, weight, scale, phase
struct PreparedBank {
  WgMaps maps;
  int64_t rows;
};
struct PreparedState {
  std::mutex mutex;
  std::map<BankKey, PreparedBank> banks;
  std::set<int> devices;
};

inline PreparedState& prepared_state() {
  static PreparedState state;
  return state;
}

inline BankKey bank_key(
    DLDevice device,
    tvm::ffi::TensorView pool,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scale,
    int64_t phase) {
  return {
      uintptr_t(device.device_id),
      reinterpret_cast<uintptr_t>(pool.data_ptr()),
      reinterpret_cast<uintptr_t>(weight.data_ptr()),
      reinterpret_cast<uintptr_t>(scale.data_ptr()),
      uintptr_t(phase)};
}

}  // namespace sglang::marlin_moe_large_m

namespace sglang {

/**
 * \brief Host entry points of the large-M MoE; every tensor is contiguous and on one CUDA device.
 *
 * T tokens, P = T * kTopK expert slots, nb = ceil(P / 256), R >= P rows of a prepared pool:
 *   route(topk_ids [T, kTopK] i32, local_start [1] i32, hist [nb, E] i32, prefix [nb, E] i32, counts [E] i32,
 *         offs [E] i32, toks [P] i32, inv [P] i32), E = kNumExperts; non-local ids get inv = -1
 *   build_table(counts, offs, table [bytes] u8), capacity (bytes - 16) / 12 >= ceil(P / 128) + E units
 *   gather(x [T, kHidden] bf16, toks, offs, a [R, kHidden] bf16)
 *   gemm(a, weight u8, scale u8, global_scale f32, norm_weight [kHidden] f32, table, out, phase, fast, num_ctas):
 *         phase 1: a [R, kHidden] -> out [R, kIntermediate] bf16, global_scale [2 * E] (w13, one per half);
 *         phase 2: a [R, kIntermediate] -> out [R, kHidden] f32, global_scale [E] (w2)
 *   finish(inv, topk_weights [T, kTopK] f32, y [R, kHidden] f32, out [T, kHidden] bf16)
 * The slim build: phase 2's out and finish's y are bf16, and finish(inv, topk_weights, norm_weight [kHidden] f32
 * (16-byte aligned), y, out) applies the norm weight.
 * weight / scale are the Marlin bank viewed as uint8: w13 [E, kHidden / 16, 16 * kIntermediate] and
 * [E, kHidden / 16, 2 * kIntermediate]; w2 [E, kIntermediate / 16, 8 * kHidden] and [E, kIntermediate / 16, kHidden].
 * prepare(pool, weight, scale, phase) builds the tensor maps for gemm() over that pool, bank and phase. It must run
 * before CUDA graph capture; gemm() then accepts any leading R rows of the pool.
 */
template <int kNumExperts, int kHidden, int kIntermediate, int kTopK>
struct MarlinMoeLargeM {
  static_assert(
      kNumExperts == 32 && kHidden == 4096 && kIntermediate == 4096 && kTopK == 8,
      "the kernels are written for 32 local experts, hidden 4096, intermediate 4096 and top-8 routing");

  static void prepare(
      const tvm::ffi::TensorView pool,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView scale,
      int64_t phase) {
    using namespace host;
    using namespace marlin_moe_large_m;
    RuntimeCheck(phase == 1 || phase == 2, "phase must be 1 (w13) or 2 (w2), got ", phase);
    const int64_t k = phase == 1 ? kHidden : kIntermediate;
    const int64_t n = phase == 1 ? 2 * kIntermediate : kHidden;
    auto R = SymbolicSize{"pool_rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, k}).with_dtype<bf16_t>().with_device(device_).verify(pool);
    TensorMatcher({kNumExperts, k / 16, 8 * n}).with_dtype<uint8_t>().with_device(device_).verify(weight);
    TensorMatcher({kNumExperts, k / 16, n}).with_dtype<uint8_t>().with_device(device_).verify(scale);
    const DLDevice device = device_.unwrap();
    int current = -1;
    RuntimeDeviceCheck(cudaGetDevice(&current));
    RuntimeCheck(current == device.device_id, "prepare() takes tensors on the current CUDA device");
    cudaStreamCaptureStatus status;
    RuntimeDeviceCheck(cudaStreamIsCapturing(LaunchKernel::resolve_device(device), &status));
    RuntimeCheck(status == cudaStreamCaptureStatusNone, "prepare() must run before CUDA graph capture");

    auto& state = prepared_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.devices.count(device.device_id)) {
      const auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
      RuntimeDeviceCheck(cudaFuncSetAttribute(wg_gemm<1, false>, attr, kSmemBytes));
      RuntimeDeviceCheck(cudaFuncSetAttribute(wg_gemm<2, false>, attr, kSmemBytes));
      RuntimeDeviceCheck(cudaFuncSetAttribute(wg_gemm<1, true>, attr, kSmemBytes));
      RuntimeDeviceCheck(cudaFuncSetAttribute(wg_gemm<2, true>, attr, kSmemBytes));
      state.devices.insert(device.device_id);
    }
    const auto key = bank_key(device, pool, weight, scale, phase);
    const int64_t rows = R.unwrap();
    const auto found = state.banks.find(key);
    if (found != state.banks.end()) {
      RuntimeCheck(found->second.rows == rows, "the pool capacity changed after prepare()");
      return;
    }
    const auto maps = wg_maps(pool.data_ptr(), static_cast<int>(rows), weight.data_ptr(), scale.data_ptr(), phase);
    state.banks.emplace(key, PreparedBank{maps, rows});
  }

  static void route(
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView local_start,
      const tvm::ffi::TensorView hist,
      const tvm::ffi::TensorView prefix,
      const tvm::ffi::TensorView counts,
      const tvm::ffi::TensorView offs,
      const tvm::ffi::TensorView toks,
      const tvm::ffi::TensorView inv) {
    using namespace host;
    using namespace marlin_moe_large_m;
    auto T = SymbolicSize{"num_tokens"};
    auto P = SymbolicSize{"num_slots"};
    auto NB = SymbolicSize{"num_blocks"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(local_start);
    TensorMatcher({NB, kNumExperts}).with_dtype<int32_t>().with_device(device_).verify(hist).verify(prefix);
    TensorMatcher({kNumExperts}).with_dtype<int32_t>().with_device(device_).verify(counts).verify(offs);
    TensorMatcher({P}).with_dtype<int32_t>().with_device(device_).verify(toks).verify(inv);
    const int slots = static_cast<int>(T.unwrap() * kTopK);
    const int blocks = (slots + 255) / 256;
    RuntimeCheck(P.unwrap() == slots && NB.unwrap() == blocks, "route buffers must hold ", slots, " slots");
    const DLDevice device = device_.unwrap();
    const auto* ids = static_cast<const int*>(topk_ids.data_ptr());
    const auto* start = static_cast<const int*>(local_start.data_ptr());
    auto* hist_ptr = static_cast<int*>(hist.data_ptr());
    auto* prefix_ptr = static_cast<int*>(prefix.data_ptr());
    auto* offs_ptr = static_cast<int*>(offs.data_ptr());
    LaunchKernel(blocks, 256, device)(route_hist, ids, start, slots, hist_ptr);
    LaunchKernel(1, 32, device)(
        route_scan, hist_ptr, blocks, prefix_ptr, static_cast<int*>(counts.data_ptr()), offs_ptr);
    LaunchKernel(blocks, 256, device)(
        route_scatter,
        ids,
        start,
        slots,
        prefix_ptr,
        offs_ptr,
        static_cast<int*>(toks.data_ptr()),
        static_cast<int*>(inv.data_ptr()));
  }

  static void
  build_table(const tvm::ffi::TensorView counts, const tvm::ffi::TensorView offs, const tvm::ffi::TensorView table) {
    using namespace host;
    using namespace marlin_moe_large_m;
    auto B = SymbolicSize{"table_bytes"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({kNumExperts}).with_dtype<int32_t>().with_device(device_).verify(counts).verify(offs);
    TensorMatcher({B}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(table);
    RuntimeCheck(B.unwrap() > 16, "the work table needs a header");
    LaunchKernel(1, 32, device_.unwrap())(
        wg_table,
        static_cast<const int*>(counts.data_ptr()),
        static_cast<const int*>(offs.data_ptr()),
        reinterpret_cast<WgTab*>(table.data_ptr()),
        static_cast<int>((B.unwrap() - 16) / 12));
  }

  static void gather(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView toks,
      const tvm::ffi::TensorView offs,
      const tvm::ffi::TensorView a) {
    using namespace host;
    using namespace marlin_moe_large_m;
    auto T = SymbolicSize{"num_tokens"};
    auto P = SymbolicSize{"num_slots"};
    auto R = SymbolicSize{"pool_rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({P}).with_dtype<int32_t>().with_device(device_).verify(toks);
    TensorMatcher({kNumExperts}).with_dtype<int32_t>().with_device(device_).verify(offs);
    TensorMatcher({R, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(a);
    RuntimeCheck(R.unwrap() >= P.unwrap(), "the gathered rows exceed the pool");
    // Grid-stride copy: 528 = 4 CTAs per SM on a 132-SM H100 / H200; it sets occupancy only.
    LaunchKernel(static_cast<unsigned>(std::min<int64_t>(528, P.unwrap() * 2)), 256, device_.unwrap())(
        wg_gather,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const int*>(toks.data_ptr()),
        static_cast<const int*>(offs.data_ptr()),
        static_cast<__nv_bfloat16*>(a.data_ptr()));
  }

  static void gemm(
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView scale,
      const tvm::ffi::TensorView global_scale,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView table,
      const tvm::ffi::TensorView out,
      int64_t phase,
      bool fast,
      int64_t num_ctas) {
    using namespace host;
    using namespace marlin_moe_large_m;
    RuntimeCheck(phase == 1 || phase == 2, "phase must be 1 (w13) or 2 (w2), got ", phase);
    RuntimeCheck(num_ctas >= 1, "num_ctas must be positive");
    auto M = SymbolicSize{"rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, phase == 1 ? kHidden : kIntermediate}).with_dtype<bf16_t>().with_device(device_).verify(a);
    TensorMatcher({phase == 1 ? 2 * kNumExperts : kNumExperts})
        .with_dtype<fp32_t>()
        .with_device(device_)
        .verify(global_scale);
    TensorMatcher({kHidden}).with_dtype<fp32_t>().with_device(device_).verify(norm_weight);
    TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(table);
    if (phase == 1) {
      TensorMatcher({M, kIntermediate}).with_dtype<bf16_t>().with_device(device_).verify(out);
    } else {
#if MUSE_SPARK_LARGE_M_SLIM
      TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(out);
#else
      TensorMatcher({M, kHidden}).with_dtype<fp32_t>().with_device(device_).verify(out);
#endif
    }
    const DLDevice device = device_.unwrap();
    WgMaps maps;
    {
      auto& state = prepared_state();
      std::lock_guard<std::mutex> lock(state.mutex);
      const auto found = state.banks.find(bank_key(device, a, weight, scale, phase));
      RuntimeCheck(found != state.banks.end(), "gemm() needs prepare() for this pool, bank and phase");
      RuntimeCheck(M.unwrap() <= found->second.rows, "rows exceed the prepared pool capacity");
      maps = found->second.maps;
    }
    const auto run = [&](auto kernel, auto* y) {
      LaunchKernel(static_cast<unsigned>(num_ctas), (WG_NC + 4) * 32, device, kSmemBytes)(
          kernel,
          static_cast<const uint8_t*>(weight.data_ptr()),
          static_cast<const uint8_t*>(scale.data_ptr()),
          static_cast<const float*>(global_scale.data_ptr()),
          reinterpret_cast<WgTab*>(table.data_ptr()),
          static_cast<const float*>(norm_weight.data_ptr()),
          y,
          maps);
    };
    if (phase == 1) {
      auto* y = static_cast<WgOut<1>*>(out.data_ptr());
      fast ? run(wg_gemm<1, true>, y) : run(wg_gemm<1, false>, y);
    } else {
      auto* y = static_cast<WgOut<2>*>(out.data_ptr());
      fast ? run(wg_gemm<2, true>, y) : run(wg_gemm<2, false>, y);
    }
  }

  static void finish(
      const tvm::ffi::TensorView inv,
      const tvm::ffi::TensorView topk_weights,
#if MUSE_SPARK_LARGE_M_SLIM
      const tvm::ffi::TensorView norm_weight,
#endif
      const tvm::ffi::TensorView y,
      const tvm::ffi::TensorView out) {
    using namespace host;
    using namespace marlin_moe_large_m;
    auto T = SymbolicSize{"num_tokens"};
    auto P = SymbolicSize{"num_slots"};
    auto R = SymbolicSize{"pool_rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({P}).with_dtype<int32_t>().with_device(device_).verify(inv);
    TensorMatcher({T, kTopK}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
#if MUSE_SPARK_LARGE_M_SLIM
    TensorMatcher({kHidden}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(norm_weight);
    TensorMatcher({R, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(y);
#else
    TensorMatcher({R, kHidden}).with_dtype<fp32_t>().with_device(device_).verify(y);
#endif
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(out);
    RuntimeCheck(P.unwrap() == T.unwrap() * kTopK && R.unwrap() >= P.unwrap(), "finish buffers do not match");
    LaunchKernel(static_cast<unsigned>(T.unwrap()), 256, device_.unwrap())(
        lg_finish,
        static_cast<const int*>(inv.data_ptr()),
        static_cast<const float*>(topk_weights.data_ptr()),
#if MUSE_SPARK_LARGE_M_SLIM
        static_cast<const float*>(norm_weight.data_ptr()),
        static_cast<const __nv_bfloat16*>(y.data_ptr()),
#else
        static_cast<const float*>(y.data_ptr()),
#endif
        static_cast<__nv_bfloat16*>(out.data_ptr()));
  }
};

}  // namespace sglang
