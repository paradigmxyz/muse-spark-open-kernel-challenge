// SM90 wgmma expert GEMMs for NVFP4 Marlin MoE at large batches.
//
// The kernels read the expert bank that moe_wna16_marlin reads (prepare_moe_nvfp4_layer_for_marlin, with the BF16
// bit order of marlin_utils_fp4._permute_nvfp4_bits_for_bf16_) and return what the Marlin path returns:
//   inter[s] = silu(x[s / TopK] @ W1[e]^T) * (x[s / TopK] @ W3[e]^T)   (gate and up halves of w13)
//   out[s]   = inter[s] @ W2[e]^T
// for every route slot s = token * TopK + k whose expert e = topk_ids[s] is one of this rank's E experts. Rows of
// other slots are left untouched, as in the Marlin path.
//
// Marlin dequantizes a weight tile for every block of at most 64 routes. Here one CTA takes up to 128 routes of one
// expert: two warpgroups each own a 64-column n-tile; every warp dequantizes 16 weight rows in registers straight
// into the wgmma A fragment, and the routed activations stream through shared memory (128B swizzle, 4-stage
// cp.async ring of 64 K each) as the B operand of wgmma.m64nNk16 (N = 16 ... 128, the routes of the chunk).
//
// Numerics are Marlin's: the same BF16 weight values (sign and magnitude bits placed by the bit order, times the
// E4M3 group scale, both exact in BF16), BF16 x BF16 products accumulated in FP32, and Marlin's output rounding
// bf16(bf16(acc * 2^-112) * global_scale). The gate/up activation is stock's act_and_mul on those BF16 values.
// Only the order of the FP32 partial sums differs, as it does between Marlin block sizes.
//
// Routing is built on the GPU (no host sync, launch grid fixed by the shapes), so the kernels can be captured in
// CUDA graphs. CTAs past the routed chunks exit at once.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {
namespace sm90_nvfp4_moe {

constexpr int kMaxRoutes = 128;  // routes per chunk (one CTA)
constexpr int kStages = 4;       // cp.async ring depth, 64 K per stage

// a * {s.lo, s.lo} and a * {s.hi, s.hi} in BF16 (exact here: e2m1 times an E4M3 scale fits a BF16 mantissa)
__device__ __forceinline__ unsigned bf16x2_mul_lo(unsigned a, unsigned s) {
  unsigned d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; fma.rn.bf16x2 %0, %1, t, %3;}"
      : "=r"(d)
      : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ unsigned bf16x2_mul_hi(unsigned a, unsigned s) {
  unsigned d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; fma.rn.bf16x2 %0, %1, t, %3;}"
      : "=r"(d)
      : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}

// One 32-bit word of the bank (8 NVFP4 values in the BF16 bit order) -> the m16k16 A fragment of its warp. The sign
// and magnitude bits of the four bf16x2 sit at P after a shift; the last pair is gathered by one 64-bit product
// whose three shifted copies share no bit. S holds the two group scales of the fragment's row pair.
__device__ __forceinline__ void dequant_fragment(unsigned r, unsigned S, unsigned (&a)[4]) {
  const unsigned P = 0x81C081C0u, X = 0x6C006C00u, K = 0x21000004u;
  const unsigned long long w = (unsigned long long)(r & X) * K;
  a[0] = bf16x2_mul_lo(r & P, S);
  a[1] = bf16x2_mul_hi((r << 3) & P, S);
  a[2] = bf16x2_mul_lo((r << 6) & P, S);
  a[3] = bf16x2_mul_hi(((unsigned)w | (unsigned)(w >> 32)) & P, S);
}

// Group scales of n16 groups 2h and 2h + 1 from one Marlin scale word [s(2h, g), s(2h + 1, g), s(2h, g + 8),
// s(2h + 1, g + 8)] -> a bf16x2 of the row pair (g, g + 8).
__device__ __forceinline__ unsigned scale_pair_even(unsigned q) {
  return ((q << 4) & 0x0FF00FF0u) | 0x70007000u;
}
__device__ __forceinline__ unsigned scale_pair_odd(unsigned q) {
  return ((q >> 4) & 0x0FF00FF0u) | 0x70007000u;
}

// stock act_and_mul_kernel's math: x / (1 + expf(-x)) * up in FP32, one BF16 rounding
__device__ __forceinline__ unsigned silu_and_mul_bf16x2(unsigned gw, unsigned uw) {
  const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw));
  const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw));
  const __nv_bfloat162 o =
      __floats2bfloat162_rn(gf.x / (1.0f + expf(-gf.x)) * uf.x, gf.y / (1.0f + expf(-gf.y)) * uf.y);
  return *reinterpret_cast<const unsigned*>(&o);
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ unsigned smem_u32(const void* p) {
  return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ unsigned lds32(unsigned a) {
  unsigned v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}

__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

// K-major B tile with 128B swizzle: rows of 64 BF16, 8-row groups 1024 bytes apart. (Kept as a direct
// __cvta_generic_to_shared: going through smem_u32() changes the code ptxas emits for the descriptor.)
__device__ __forceinline__ unsigned long long smem_desc(const void* p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  return (unsigned long long)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) |
         (1ull << 62);
}

// wgmma.m64nNk16 (BF16 in, FP32 accumulate), A from registers, B by descriptor; N / 2 accumulators per thread.
template <int N>
__device__ __forceinline__ void wgmma(float (&d)[N / 2], const unsigned (&a)[4], unsigned long long desc);
#define SM90_MOE_ACC8(o) \
  "+f"(d[o + 0]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3]), "+f"(d[o + 4]), "+f"(d[o + 5]), "+f"(d[o + 6]), \
      "+f"(d[o + 7])
template <>
__device__ __forceinline__ void wgmma<16>(float (&d)[8], const unsigned (&a)[4], unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, "
      "1, 0;\n}\n"
      : SM90_MOE_ACC8(0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma<32>(float (&d)[16], const unsigned (&a)[4], unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,"
      "%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
      : SM90_MOE_ACC8(0), SM90_MOE_ACC8(8)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma<48>(float (&d)[24], const unsigned (&a)[4], unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,"
      "%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}\n"
      : SM90_MOE_ACC8(0), SM90_MOE_ACC8(8), SM90_MOE_ACC8(16)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma<64>(float (&d)[32], const unsigned (&a)[4], unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,"
      "%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
      : SM90_MOE_ACC8(0), SM90_MOE_ACC8(8), SM90_MOE_ACC8(16), SM90_MOE_ACC8(24)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma<96>(float (&d)[48], const unsigned (&a)[4], unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,"
      "%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,"
      "%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, p, 1, 1, 0;\n}\n"
      : SM90_MOE_ACC8(0), SM90_MOE_ACC8(8), SM90_MOE_ACC8(16), SM90_MOE_ACC8(24), SM90_MOE_ACC8(32),
        SM90_MOE_ACC8(40)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma<128>(float (&d)[64], const unsigned (&a)[4], unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,"
      "%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,"
      "%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
      : SM90_MOE_ACC8(0), SM90_MOE_ACC8(8), SM90_MOE_ACC8(16), SM90_MOE_ACC8(24), SM90_MOE_ACC8(32),
        SM90_MOE_ACC8(40), SM90_MOE_ACC8(48), SM90_MOE_ACC8(56)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
#undef SM90_MOE_ACC8

// Shared memory per stage: kMaxRoutes x 64 K activations (128B-swizzled rows), the two warpgroups' Marlin pieces
// (4 k16 tiles x 32 lanes x 16 bytes each) and their scale words; padded to 1 KB (the swizzle period).
struct SmemLayout {
  static constexpr int kThreads = 256, kActU4 = kMaxRoutes * 8, kWeightU4 = 256, kScaleU4 = 32;
  static constexpr int kActPerThread = kActU4 / kThreads;
  static constexpr int kStageU4 = (kActU4 + kWeightU4 + kScaleU4 + 63) / 64 * 64;
  static constexpr int kStageBytes = kStageU4 * 16;
  static constexpr int kBytes = kStages * kStageBytes + kMaxRoutes * 4 + 1024;
};

// One chunk of NT routes of expert e against two 64-column n-tiles (nt0 for warpgroup 0, nt1 for warpgroup 1).
// GEMM 1 (kDown false): A = rows of w13 (K = H), B = x rows of the chunk's tokens; nt0 / nt1 are the gate and up
// tiles of the same columns, so the epilogue writes silu(gate) * up. GEMM 2 (kDown true): A = rows of w2 (K = I),
// B = inter rows of the chunk's slots; nt0 / nt1 are two neighbouring output tiles.
template <int H, int I, int TopK, bool kDown, int NT>
__device__ __forceinline__ void expert_chunk(
    uint4* smem,
    const int* s_route,
    const uint4* __restrict__ W,
    const uint4* __restrict__ SC,
    int e,
    int nt0,
    int nt1,
    const __nv_bfloat16* __restrict__ act,
    float gsf,
    __nv_bfloat16* __restrict__ out,
    int out_ld) {
  using L = SmemLayout;
  constexpr int NTHR = L::kThreads, XPT = L::kActPerThread, SB = L::kStageBytes, STG = kStages, NA = NT / 2;
  constexpr int KD = kDown ? I : H, NW = kDown ? H : 2 * I, NTW = NW / 64;
  constexpr int NKG = KD / 64;
  constexpr int kTopKLog2 = __builtin_ctz(TopK);
  static_assert((TopK & (TopK - 1)) == 0, "a slot's token is slot >> log2(TopK)");
  constexpr size_t EW = (size_t)(KD / 16) * NTW * 32, ES = (size_t)(KD / 16) * NW / 16;
  static_assert(NKG % STG == 0 && STG >= 4, "K must be a multiple of 64 x stages");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, w = warp & 3;
  const unsigned sb = smem_u32(smem);
  // Copies of kgroup kq: activation piece h (route (tid >> 3) + 32 h, 16-byte chunk tid & 7, swizzled), one
  // Marlin piece (warpgroup tid >> 7, k16 tile (tid >> 5) & 3, lane), one scale piece (threads 0-31).
  const char* gx[XPT];
#pragma unroll
  for (int h = 0; h < XPT; h++) {
    const int r = s_route[(tid >> 3) + (NTHR / 8) * h];
    // a slot's token; an arithmetic shift on purpose (r / TopK compiles to different, unsigned, code)
    const int row = r < 0 ? 0 : (kDown ? r : (r >> kTopKLog2));
    gx[h] = reinterpret_cast<const char*>(act + (size_t)row * KD + 8 * (tid & 7));
  }
  const unsigned dx = sb + 16 * ((tid >> 3) * 8 + ((tid & 7) ^ ((tid >> 3) & 7)));
  const unsigned dw = sb + 16 * (L::kActU4 + tid), dsc = sb + 16 * (L::kActU4 + L::kWeightU4 + tid);
  const int cnt_w = tid >> 7 ? nt1 : nt0;
  const char* gw = reinterpret_cast<const char*>(
      W + (size_t)e * EW + (size_t)((tid >> 5) & 3) * NTW * 32 + (size_t)cnt_w * 32 + (tid & 31));
  const int cnt_s = (tid >> 4) & 1 ? nt1 : nt0;
  const char* gs = reinterpret_cast<const char*>(
      SC + (size_t)e * ES + (size_t)((tid >> 2) & 3) * (NW / 16) + (size_t)cnt_s * 4 + (tid & 3));
  auto issue = [&](int kq, int slot) {
    const unsigned so = slot * SB;
#pragma unroll
    for (int h = 0; h < XPT; h++)
      if (tid + NTHR * h < NT * 8) cp_async16(dx + 16 * NTHR * h + so, gx[h] + 128 * kq);
    cp_async16(dw + so, gw + (size_t)kq * 4 * NTW * 512);
    if (tid < L::kScaleU4) cp_async16(dsc + so, gs + (size_t)kq * 4 * NW);
    cp_async_commit();
  };
#pragma unroll
  for (int i = 0; i < STG - 2; i++)
    issue(i, i);

  // warp w of a warpgroup feeds rows 16 w .. 16 w + 15 of the m64 tile: word w of each lane's Marlin piece
  const unsigned wl = sb + 16 * (L::kActU4 + wg * 128 + lane) + 4 * w;                  // + s * 512: k16 tile s
  const unsigned sl = sb + 16 * (L::kActU4 + L::kWeightU4 + wg * 16) + 8 * g + 4 * (w >> 1);  // + s * 64
  const unsigned long long d0 = smem_desc(smem);
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; i++)
    acc[i] = 0.f;
  unsigned afr[2][4][4];  // [set][k16 step][reg]
#pragma unroll 1
  for (int q0 = 0; q0 < NKG; q0 += STG) {
#pragma unroll
    for (int d = 0; d < STG; d++) {
      cp_async_wait<STG - 3>();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // cp.async writes -> wgmma reads
      __syncthreads();  // stage q0 + d landed; every warpgroup is done with stage q0 + d - 2
      if (q0 + d + STG - 2 < NKG)
        issue(q0 + d + STG - 2, (d + STG - 2) % STG);
      else
        cp_async_commit();  // keep the group count uniform
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const unsigned word = lds32(wl + d * SB + s * 512);
        const unsigned sw = lds32(sl + d * SB + s * 64);
        dequant_fragment(word, (w & 1) ? scale_pair_odd(sw) : scale_pair_even(sw), afr[d & 1][s]);
      }
      wgmma_fence();
#pragma unroll
      for (int s = 0; s < 4; s++)
        wgmma<NT>(acc, afr[d & 1][s], d0 + (unsigned)((d * SB + 32 * s) >> 4));
      wgmma_commit();
      wgmma_wait<1>();  // kgroup q0 + d - 1 is done: its fragment set and stage may be reused
    }
  }
  wgmma_wait<0>();
  cp_async_wait<0>();
  __syncthreads();  // the stages are free: stage the scaled accumulators there

  constexpr int RP = 20;  // tiles shifted off a multiple of 32 banks
  auto toff = [&](int tl) { return tl * (NT * RP + 2); };
  float* s_acc = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int i = 0; i < NT / 8; i++)
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int row = g + 8 * (r >> 1), col = 8 * i + 2 * t + (r & 1);
      // Marlin's output rounding: bf16(bf16(acc * 2^-112) * global scale)
      const float v = __bfloat162float(__float2bfloat16_rn(acc[4 * i + r] * 0x1p-112f)) * gsf;
      s_acc[toff(warp) + col * RP + row] = v;
    }
  __syncthreads();
  if (!kDown) {
    // tile w = gate rows 16 w .. of n-tile nt0, tile 4 + w = the same rows of up: out[r][nt0 * 64 + 16 w + 8 h ..]
    for (int idx = tid; idx < NT * 8; idx += NTHR) {
      const int h = idx & 1, wq = (idx >> 1) & 3, col = idx >> 3;
      const int r = s_route[col];
      if (r < 0) continue;
      const float* ga = s_acc + toff(wq) + col * RP + 8 * h;
      const float* up = s_acc + toff(4 + wq) + col * RP + 8 * h;
      unsigned o[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const __nv_bfloat162 gb = __floats2bfloat162_rn(ga[2 * k], ga[2 * k + 1]);
        const __nv_bfloat162 ub = __floats2bfloat162_rn(up[2 * k], up[2 * k + 1]);
        o[k] = silu_and_mul_bf16x2(*reinterpret_cast<const unsigned*>(&gb), *reinterpret_cast<const unsigned*>(&ub));
      }
      *reinterpret_cast<uint4*>(out + (size_t)r * out_ld + nt0 * 64 + 16 * wq + 8 * h) =
          make_uint4(o[0], o[1], o[2], o[3]);
    }
  } else {
    for (int idx = tid; idx < NT * 16; idx += NTHR) {
      const int h = idx & 1, tl = (idx >> 1) & 7, col = idx >> 4;
      const int r = s_route[col];
      if (r < 0) continue;
      const float* v = s_acc + toff(tl) + col * RP + 8 * h;
      const int c0 = ((tl >> 2) ? nt1 : nt0) * 64 + 16 * (tl & 3) + 8 * h;
      unsigned o[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const __nv_bfloat162 p = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
        o[k] = *reinterpret_cast<const unsigned*>(&p);
      }
      *reinterpret_cast<uint4*>(out + (size_t)r * out_ld + c0) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}

// One CTA per (chunk, n-tile pair), chunk-major: grid = n-tile pairs x the most chunks there can be. chunk_tab
// lists (expert, chunk index); an expert with n routes has ceil(n / bt) chunks of ceil(n / chunks) routes.
template <int H, int I, int TopK, bool kDown>
__global__ void __launch_bounds__(256, 2) expert_gemm_kernel(
    const uint4* __restrict__ W,
    const uint4* __restrict__ SC,
    const __nv_bfloat16* __restrict__ gs,
    int gs_stride,
    const __nv_bfloat16* __restrict__ act,
    const int* __restrict__ route_list,
    const int* __restrict__ counts,
    const int* __restrict__ chunk_tab,
    const int* __restrict__ num_chunks,
    __nv_bfloat16* __restrict__ out,
    int M,
    int out_ld,
    int bt) {
  using L = SmemLayout;
  constexpr int NSG = kDown ? H / 128 : I / 64;
  extern __shared__ uint4 smem_raw[];
  uint4* smem = reinterpret_cast<uint4*>(((size_t)smem_raw + 1023) & ~(size_t)1023);
  int* s_route = reinterpret_cast<int*>(smem + kStages * L::kStageU4);
  const int blk = blockIdx.x;
  const int total = *num_chunks;
  if (blk >= NSG * total) return;
  const int j = blk / NSG, sg = blk - j * NSG;
  const int e = chunk_tab[2 * j], c = chunk_tab[2 * j + 1];
  const int cnt = counts[e], nch = (cnt + bt - 1) / bt, csz = (cnt + nch - 1) / nch;
  const int base = c * csz;
  const int nvalid = min(csz, cnt - base);
  const int tid = threadIdx.x;
  if (tid < kMaxRoutes) s_route[tid] = tid < nvalid ? route_list[e * M + base + tid] : -1;
  __syncthreads();
  const int nt0 = kDown ? 2 * sg : sg, nt1 = kDown ? 2 * sg + 1 : sg + I / 64;
  const float gsf = __bfloat162float(gs[(size_t)e * gs_stride]);
#define SM90_MOE_CHUNK(N_) \
  expert_chunk<H, I, TopK, kDown, N_>(smem, s_route, W, SC, e, nt0, nt1, act, gsf, out, out_ld)
  if (nvalid <= 16)
    SM90_MOE_CHUNK(16);
  else if (nvalid <= 32)
    SM90_MOE_CHUNK(32);
  else if (nvalid <= 48)
    SM90_MOE_CHUNK(48);
  else if (nvalid <= 64)
    SM90_MOE_CHUNK(64);
  else if (nvalid <= 96)
    SM90_MOE_CHUNK(96);
  else
    SM90_MOE_CHUNK(128);
#undef SM90_MOE_CHUNK
}

// Route tables, one CTA per local expert e (256 threads, 8 consecutive slots per thread and pass): route_list[e * M
// + i] = the i-th slot (in slot order) routed to e; counts[e]; e's entries of chunk_tab; CTA 0 writes num_chunks.
// Every CTA counts all local experts on the way, so the tables take one launch and O(S) work per CTA. ids are
// expert ids; this rank holds experts [start, start + E), and any other id (-1 included) gets no route.
template <int E>
__global__ void __launch_bounds__(256) route_kernel(
    const int* __restrict__ ids,
    int S,
    int M,
    int start,
    int BT,
    int* __restrict__ counts,
    int* __restrict__ route_list,
    int* __restrict__ chunk_tab,
    int* __restrict__ num_chunks) {
  static_assert(E >= 1 && E <= 32, "one local expert per lane");
  constexpr int PER = 8;
  __shared__ int s_cnt[32], s_wc[8], s_tab[2];
  const int e = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < 32) s_cnt[tid] = 0;
  __syncthreads();
  int running = 0;
  for (int b = 0; b < S; b += 256 * PER) {
    const int i0 = b + tid * PER;
    unsigned mask = 0;
#pragma unroll
    for (int k = 0; k < PER; k++) {
      const int x = i0 + k < S ? __ldg(ids + i0 + k) - start : -1;
      if ((unsigned)x < (unsigned)E) atomicAdd(&s_cnt[x], 1);
      if (x == e) mask |= 1u << k;
    }
    const int mine = __popc(mask);
    int incl = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += y;
    }
    if (lane == 31) s_wc[warp] = incl;
    __syncthreads();
    int before = 0, tot = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) {
      const int cw = s_wc[w];
      before += w < warp ? cw : 0;
      tot += cw;
    }
    int rank = running + before + incl - mine;
#pragma unroll
    for (int k = 0; k < PER; k++)
      if (mask >> k & 1) {
        if (rank < M) route_list[e * M + rank] = i0 + k;
        rank++;
      }
    running += tot;
    __syncthreads();
  }
  if (warp == 0) {
    const int cnt = min(s_cnt[lane], M);
    const int nch = (cnt + BT - 1) / BT;
    int incl = nch;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += y;
    }
    if (lane == e) {
      counts[e] = cnt;
      s_tab[0] = incl - nch;
      s_tab[1] = nch;
    }
    if (e == 0 && lane == 31) *num_chunks = incl;
  }
  __syncthreads();
  for (int q = tid; q < s_tab[1]; q += 256) {
    chunk_tab[2 * (s_tab[0] + q)] = e;
    chunk_tab[2 * (s_tab[0] + q) + 1] = q;
  }
}

}  // namespace sm90_nvfp4_moe

// H: hidden size, I: intermediate size per partition, E: experts on this rank, TopK: routes per token.
template <int H, int I, int E, int TopK>
struct Sm90Nvfp4MarlinMoeWgmma {
  static_assert(H % 256 == 0 && I % 256 == 0, "H and I must be multiples of 64 x kStages");
  static_assert(E >= 1 && E <= 32, "at most 32 experts per rank");

  // Chunks there can be for S slots: one partial chunk per expert plus S / kMaxRoutes full ones.
  static int64_t max_chunks(int64_t S) {
    return std::min<int64_t>(E, S) + S / sm90_nvfp4_moe::kMaxRoutes;
  }

  // x [M, H] bf16; topk_ids [M, TopK] int32 expert ids, this rank's experts being [expert_start, expert_start + E)
  // (any other id, -1 included, is another rank's);
  // w13 / w2: the Marlin NVFP4 bank in the BF16 bit order, [E, H / 16, 4 I] and [E, I / 16, 2 H] int32;
  // s13 / s2: its group scales, [E, H / 16, 2 I] and [E, I / 16, H] e4m3; gs13 / gs2: global scales [E] bf16;
  // workspace: int32, at least E + E * M + 2 * max_chunks(M * TopK) + 1;
  // inter [M * TopK, I] and out [M * TopK, H] bf16: the rows of the local slots are written.
  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView s13,
      tvm::ffi::TensorView gs13,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView s2,
      tvm::ffi::TensorView gs2,
      int64_t expert_start,
      tvm::ffi::TensorView workspace,
      tvm::ffi::TensorView inter,
      tvm::ffi::TensorView out) {
    using namespace host;
    using namespace sm90_nvfp4_moe;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"num_tokens"};
    auto slots = SymbolicSize{"num_slots"};
    auto ws = SymbolicSize{"workspace"};
    TensorMatcher({rows, H}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({rows, TopK}).with_dtype<int32_t>().with_device(dev).verify(topk_ids);
    TensorMatcher({E, H / 16, 4 * I}).with_dtype<int32_t>().with_device(dev).verify(w13);
    TensorMatcher({E, I / 16, 2 * H}).with_dtype<int32_t>().with_device(dev).verify(w2);
    TensorMatcher({E, H / 16, 2 * I}).with_dtype<fp8_e4m3_t>().with_device(dev).verify(s13);
    TensorMatcher({E, I / 16, H}).with_dtype<fp8_e4m3_t>().with_device(dev).verify(s2);
    TensorMatcher({E}).with_dtype<bf16_t>().with_device(dev).verify(gs13).verify(gs2);
    TensorMatcher({ws}).with_dtype<int32_t>().with_device(dev).verify(workspace);
    TensorMatcher({slots, I}).with_dtype<bf16_t>().with_device(dev).verify(inter);
    TensorMatcher({slots, H}).with_dtype<bf16_t>().with_device(dev).verify(out);
    const int64_t M = rows.unwrap(), S = slots.unwrap();
    RuntimeCheck(S == M * TopK, "inter / out need num_tokens * topk rows, got ", S);
    RuntimeCheck(M >= 1 && S <= INT32_MAX, "num_tokens out of range: ", M);
    const int64_t maxc = max_chunks(S);
    RuntimeCheck(ws.unwrap() >= E + E * M + 2 * maxc + 1, "workspace too small: ", ws.unwrap());

    int* counts = static_cast<int*>(workspace.data_ptr());
    int* route_list = counts + E;
    int* chunk_tab = route_list + E * M;
    int* num_chunks = chunk_tab + 2 * maxc;
    const auto device = dev.unwrap();
    LaunchKernel(E, 256, device)(
        route_kernel<E>,
        static_cast<const int*>(topk_ids.data_ptr()),
        static_cast<int>(S),
        static_cast<int>(M),
        static_cast<int>(expert_start),
        kMaxRoutes,
        counts,
        route_list,
        chunk_tab,
        num_chunks);

    constexpr int smem = SmemLayout::kBytes;
    const auto gemm1 = expert_gemm_kernel<H, I, TopK, false>;
    const auto gemm2 = expert_gemm_kernel<H, I, TopK, true>;
    RuntimeDeviceCheck(cudaFuncSetAttribute(gemm1, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    RuntimeDeviceCheck(cudaFuncSetAttribute(gemm2, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    LaunchKernel(static_cast<unsigned>((I / 64) * maxc), 256, device, smem)(
        gemm1,
        static_cast<const uint4*>(w13.data_ptr()),
        static_cast<const uint4*>(s13.data_ptr()),
        static_cast<const bf16_t*>(gs13.data_ptr()),
        1,
        static_cast<const bf16_t*>(x.data_ptr()),
        route_list,
        counts,
        chunk_tab,
        num_chunks,
        static_cast<bf16_t*>(inter.data_ptr()),
        static_cast<int>(M),
        I,
        kMaxRoutes);
    LaunchKernel(static_cast<unsigned>((H / 128) * maxc), 256, device, smem)(
        gemm2,
        static_cast<const uint4*>(w2.data_ptr()),
        static_cast<const uint4*>(s2.data_ptr()),
        static_cast<const bf16_t*>(gs2.data_ptr()),
        1,
        static_cast<const bf16_t*>(inter.data_ptr()),
        route_list,
        counts,
        chunk_tab,
        num_chunks,
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<int>(M),
        H,
        kMaxRoutes);
  }
};

}  // namespace sglang
