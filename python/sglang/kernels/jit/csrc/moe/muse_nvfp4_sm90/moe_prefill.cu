// Routed NVFP4 experts for Muse Spark on SM90 (H100/H200), prefill path: calls of >= PREFILL_MIN_ROWS rows.
// pf_count/pf_scatter group this rank's (token, expert) rows by local expert, pf_gemm_pair runs W13 + SiLU and W2
// as wgmma grouped GEMMs straight from moe_big's packed layer (weights dequantized in registers as the A operand,
// token rows as the smem B operand), and pf_combine applies the post-expert RMSNorm and sums each token's
// experts. Weight layout: see kernels/ops/moe/muse_nvfp4_sm90.py.

#define GDW_WAIT() asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define PF_STAG 1
#define PF_DBL 2
// W2 launches as a PDL dependent of W13 up to this many tokens (the largest size tested, not a correctness limit);
// larger calls launch plainly.
#define PDL_MAX_T 16384
// Compile-time options of the prefill GEMMs (0 selects the plain variant).
#define PF_CREG 240
#define PF_DYN 1
#define PF_EDIR PF_R8
#define PF_KSPLIT 6
#define PF_NCW 2
#define PF_NSTAGE (PF_R8 ? 8 : 6)
#define PF_PDL 1
#define PF_PW 1
#define PF_R8 1
#define PF_RTIN 16
#define PF_TN 144
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <c10/cuda/CUDAGuard.h>

#include <map>
#include <string>

#include "ep_balance.cuh"

static int g_pdl = 0, g_order = 0;
void pf_set_pdl(int64_t v) {
  g_pdl = (int)(v & 1);
  g_order = (int)((v >> 1) & 1);
}
template <typename... KA, typename... A>
static void glaunch(void (*k)(KA...), dim3 grid, dim3 block, int smem, cudaStream_t st, A&&... args) {
  if (!g_pdl) {
    k<<<grid, block, smem, st>>>(std::forward<A>(args)...);
    return;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...);
}

#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace pf {

constexpr int KD = 4096;      // K of both expert GEMMs
constexpr int NKT = KD / 64;  // 64-wide k-tiles

constexpr int NCW = PF_NCW;  // consumer warpgroups
constexpr int NB = 4 / NCW;  // m64 blocks of the 256-row tile per warpgroup

constexpr int TNMAX = PF_TN;         // tokens per tile
constexpr int NCLASS = TNMAX / 16;   // tile classes: N = TNMAX - 16 k
constexpr int BSTAGE = TNMAX * 128;  // a k-tile of tokens: TNMAX rows x 64 bf16, 128B-swizzled
constexpr int WCHUNK = 9216;         // weight bytes per (row tile, k-tile): half of moe_big's 18,432 B unit

// A single-k-tile stage holds 16 x 512 B codes + 16 x 128 B scales (both k-halves)
constexpr int WSTAGE = 16 * 512 + 16 * 128;
constexpr int STAGE = (BSTAGE + WSTAGE + 1023) / 1024 * 1024;
// PF_DBL: the last PF_DBL classes (N <= 16 PF_DBL tokens) load two k-tiles per stage: tokens of k-tiles
// kt and kt + 1 at 0 and DBL_B, both weight chunks at DBL_W (fewer barrier rounds per weight byte,
// twice the weight bytes in flight).

constexpr int DBL_B = (16 * PF_DBL * 128 + 1023) / 1024 * 1024;
constexpr int DBL_W = 2 * DBL_B;
static_assert(PF_DBL == 0 || DBL_W + 2 * WCHUNK <= STAGE, "PF_DBL: two k-tiles per stage");

// PF_R8: 8 stages, each tile's 64 k-tiles walk the ring 8 times from stage 0, so the k-loop unrolled
// over the ring has constant stage addresses; the epilogue stores straight from registers (no
// staging buffer, which is what makes room for 8 stages).

constexpr int NSTAGE = PF_NSTAGE;
constexpr int OUTBUF = TNMAX * 128;  // per consumer warpgroup: N tokens x 64 bf16 columns
constexpr int OFF_OUT = NSTAGE * STAGE;

constexpr int OFF_BAR = OFF_OUT + (PF_EDIR ? 0 : 4 * OUTBUF);

// PF_PW: a dedicated producer warpgroup after the consumer warpgroups issues every load (one
// sub-partition's register file holds 2-5 warps' registers, so it is a whole warpgroup, shrunk by
// setmaxnreg; its first warp runs produce()).
constexpr int GEMM_THREADS = 128 * NCW + (PF_PW ? 128 : 0);
// The launch's register pool (threads x the per-thread limit ptxas derives) split as NCW x CREG + PREG.

#define PF_PREG (504 - 2 * PF_CREG)

#define PF_GEMM_BOUNDS __launch_bounds__(GEMM_THREADS, 1)
constexpr int OFF_TAB = OFF_BAR + 2 * NSTAGE * 8;
constexpr int NLOC = 32;              // local experts
constexpr int NEX = NLOC + epb::SLOTS;  // plus the EP balance plan's fetched experts (local index 32 + slot)
constexpr unsigned FULL = 0xffffffffu;

static_assert(!PF_STAG || NCW == 2, "PF_STAG: two warpgroups");

struct GP {
  CUtensorMap maps[NCLASS];  // B operand (sorted rows): box 64 x 16(i+1)

  // EP balance: experts NLOC + s (s < SLOTS) are this rank's fetched experts, read from the scratch ring
  // (same unit layout as w). plan is null when the call is not balanced.
  CUtensorMap wfmc, wfms;  // the ring as wmc/wms
  const uint8_t* wf;       // the ring of this matrix: [SLOTS][rt_per_e][NKT / 2][16 tiles][1152 B]
  const float* gsf;        // [SLOTS] global scales of the ring's experts
  epb::Plan* plan;
  int ep_need;             // fetcher CTAs every slot waits for (the W13 launch's fetch count)
  epb::Fetch fetch;        // W13 launch: what its fetcher CTAs copy (both matrices); W2: unused

  CUtensorMap wmc, wms;  // moe_big's layer as [units x 16 tiles][288 u32]: code box 128 x 16, scale box 32 x 16

  const uint8_t* w;      // moe_big's layer: [32][rt_per_e][NKT / 2][16 tiles][1152 B]
  const float* gs;       // [32] global scales
  const int* cnt;        // [32] tokens per local expert
  __nv_bfloat16* out;    // [rows, KD]
  int rt_per_e;          // 32 (W13) or 16 (W2)
  int swiglu;            // 1: W13 with gate/up interleaved, output silu(gate) * up
  uint32_t m4, m64, m1;  // 4, 64 and 1: dequantization multipliers ptxas can't see, so the
                         // shifts and the scale offset's add stay IMADs on the FMA pipe
  int pdl;               // PF_PDL pair (pf_gemm_pair): W13 counts its finished tiles per expert, W2 waits on them
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nMB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MB_WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
          dst),
      "l"(map),
      "r"(c0),
      "r"(c1),
      "r"(bar)
      : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i)
    asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t s) {
  return __funnelshift_r(x, x, s);
}
// a * (s's low or high bf16 broadcast); ptxas folds the broadcast into HMUL2's .H0_H0 / .H1_H1.
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {l, l};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d)
      : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {h, h};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d)
      : "r"(a), "r"(s));
  return d;
}

// One k16 step of a thread's A fragment: the 8 E2M1 codes of moe_big's word w times the E4M3 block
// scales of rows g and g + 8 (from moe_big's scale word swd), as bf16x2 equal to w * 2^-62 (exact).
// The four registers are (w ^ w << 2), (w ^ w << 6), rotl(w, 8) and rotl(w, 12), each & M (M = 0x81C081C0):
// 4 LOP3 + 2 SHF on the ALU pipe; the left shifts multiply by m4 = 4 and m64 = 64 and the scale's offset
// add by m1 = 1 (kernel parameters), so they stay IMADs on the FMA pipe.
__device__ __forceinline__ void
dq_step(uint32_t w, uint32_t swd, int odd, uint32_t m4, uint32_t m64, uint32_t m1, uint32_t (&a)[4]) {
  // moe_big's scale word b0 << 4 | b2 << 12 | b1 << 20 | rotl(b3, 28): (b0, b1), or (b2, b3) after a
  // rotate by 8, already sit at bits 4 and 20, i.e. x 16
  const uint32_t sc = ((odd ? rotr(swd, 8) : swd) & 0x0FF00FF0u) * m1 + 0x5C005C00u;

  // moe_big's XOR layout: the four registers are (w ^ w << 2), (w ^ w << 6), rotl(w, 8), rotl(w, 12) & M
  a[0] = bmul2_lo((w ^ (w * m4)) & 0x81C081C0u, sc);
  a[1] = bmul2_hi((w ^ (w * m64)) & 0x81C081C0u, sc);
  a[2] = bmul2_lo(__funnelshift_l(w, w, 8) & 0x81C081C0u, sc);
  a[3] = bmul2_hi(__funnelshift_l(w, w, 12) & 0x81C081C0u, sc);
}

// Generated below: wgmma_n<N>(float (&d)[N/2], const uint32_t (&a)[4], uint64_t desc, int scale_d)
template <int N>
__device__ __forceinline__ void wgmma_n(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc, int sd);
template <>
__device__ __forceinline__ void wgmma_n<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, "
      "p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <>
__device__ __forceinline__ void wgmma_n<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <>
__device__ __forceinline__ void wgmma_n<48>(float (&d)[24], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <>
__device__ __forceinline__ void wgmma_n<64>(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, "
      "%35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <>
__device__ __forceinline__ void wgmma_n<80>(float (&d)[40], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, "
      "%35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <>
__device__ __forceinline__ void wgmma_n<96>(float (&d)[48], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, "
      "%35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <>
__device__ __forceinline__ void wgmma_n<112>(float (&d)[56], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %61, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, "
      "%35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, "
      "%57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <>
__device__ __forceinline__ void wgmma_n<128>(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, "
      "%35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, "
      "%57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55]),
        "+f"(d[56]),
        "+f"(d[57]),
        "+f"(d[58]),
        "+f"(d[59]),
        "+f"(d[60]),
        "+f"(d[61]),
        "+f"(d[62]),
        "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <>
__device__ __forceinline__ void wgmma_n<144>(float (&d)[72], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %77, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, "
      "%35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, "
      "%57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, {%72, %73, %74, %75}, %76, p, 1, 1, "
      "0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55]),
        "+f"(d[56]),
        "+f"(d[57]),
        "+f"(d[58]),
        "+f"(d[59]),
        "+f"(d[60]),
        "+f"(d[61]),
        "+f"(d[62]),
        "+f"(d[63]),
        "+f"(d[64]),
        "+f"(d[65]),
        "+f"(d[66]),
        "+f"(d[67]),
        "+f"(d[68]),
        "+f"(d[69]),
        "+f"(d[70]),
        "+f"(d[71])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}

__device__ __forceinline__ float silu(float x) {
  return x / (1.f + __expf(-x));
}

// Tiles by class k = 0..NCLASS-1 (N = TNMAX - 16 k tokens): class 0 holds every expert's full
// TNMAX-token tiles (and a last tile of TNMAX - 15 .. TNMAX - 1 tokens); class k >= 1 the last tiles
// of TNMAX - 16 k - 15 .. TNMAX - 16 k tokens. Each (expert, token tile) is rt_per_e tiles (row tiles), token tiles
// innermost. The classes are concatenated into one sequence [S[k], S[k+1]) that CTAs stride through.
struct Tab {
  int S[NCLASS + 1];
  int start[NCLASS][NEX + 1];  // per class: the expert's first tile, relative to S[k]
  int n0[NEX];                 // token tiles of the expert in class 0
  int off[NEX];                // first sorted row of each expert
  int cnt[NEX];                // (full tiles = cnt / TNMAX: no array, the table must fit beside the stages)
  int rec[5];  // PF_DYN: the producer's latest tile (class, e, rt, row0, nvalid), with its first load
  int rpe;     // row tiles per expert
  int g;       // 1: W13, 0: W2 (its scheduler pf_sched[g])
};
constexpr int GEMM_SMEM = OFF_TAB + (int)sizeof(Tab) + 1024;
static_assert(GEMM_SMEM <= 232448, "dynamic shared memory above the SM90 limit");

static_assert(PF_R8 && PF_PW, "PF_DYN: the producer warp hands out the tiles");
// Dynamic tile order: each CTA's producer takes the next tile of the class-ordered sequence from
// pf_sched[0]; the last producer to run out (pf_sched[1] counts them) resets both for the next launch.
__device__ int pf_sched[2][2];  // [W2, W13]: next tile, producers done

// PF_PDL: pf_gemm_pair (up to PDL_MAX_T tokens) launches W2 as a programmatic dependent of W13, so
// its CTAs take the SMs W13's tail frees. Each W13 consumer warp counts its finished tiles in
// pf_done13[expert] (after its stores); W2's producer waits for an expert's full count before
// loading its rows (W2 writes its output over W13's input rows, but only an expert's whose W13 tiles
// are all done). W2's last producer resets the counts. (Per token tile counts, letting W2 start
// sooner, measured slower: W2's loads then crowd W13's last, latency-bound tiles.)

__device__ int pf_done13[NEX];

#define DYN_TAKE() atomicAdd(&pf_sched[tb.g][0], 1)

struct TileInfo {
  int e, rt, row0, nvalid;
};

__device__ __forceinline__ TileInfo decode_tile(const Tab& tb, int k, int i) {
  int lo = 0;
#pragma unroll
  for (int s = 32; s >= 1; s >>= 1)
    if (lo + s < NEX && tb.start[k][lo + s] <= i) lo += s;
  TileInfo ti;
  ti.e = lo;
  const int local = i - tb.start[k][lo];
  int tt;
  if (k == 0) {
    if (tb.n0[lo] > PF_RTIN) {  // many token tiles: row tiles innermost (the expert's weights stay in L2)
      tt = local / tb.rpe;
      ti.rt = local - tt * tb.rpe;
    } else {  // token tiles innermost (they stay in L2)
      ti.rt = local / tb.n0[lo];
      tt = local - ti.rt * tb.n0[lo];
    }
  } else {
    ti.rt = local;
    tt = tb.cnt[lo] / TNMAX;
  }
  ti.row0 = tb.off[lo] + tt * TNMAX;
  ti.nvalid = min(TNMAX, tb.cnt[lo] - tt * TNMAX);
  return ti;
}

// The consumers' PF_PDL count: the expert of a finished W13 tile not yet counted (-1: none).
struct Loader {
  int pend;
};

// PF_PW: the producer warp's loop, one iteration per tile. The whole warp runs it on warp-uniform values (the
// tile number from lane 0's atomic, the table reads broadcast from lane 0), so the TMA issues need no per-lane
// loop; lane 0 issues them. Returns the number of loads issued (load L fills stage L % NSTAGE).
__device__ __forceinline__ unsigned produce(const GP& p, const Tab& tb, uint32_t sbase, int lane) {
  static_assert(NKT / 2 > NSTAGE, "the tile record is rewritten only after its tile's first k-tile was consumed");
  unsigned L = 0;
  int k = 0, ready = 0;  // ready, EP balance: bit s = slot s's fetch has been seen complete
  for (;;) {
    const int j = __shfl_sync(~0u, lane ? 0 : DYN_TAKE(), 0);
    while (k < NCLASS && j >= tb.S[k + 1])
      ++k;
    k = __shfl_sync(~0u, k, 0);
    if (k >= NCLASS) return L;
    const TileInfo ti = decode_tile(tb, k, j - tb.S[k]);
    const int e = __shfl_sync(~0u, ti.e, 0), rt = __shfl_sync(~0u, ti.rt, 0);
    const int row0 = __shfl_sync(~0u, ti.row0, 0), nvalid = __shfl_sync(~0u, ti.nvalid, 0);
    if (lane == 0) {
      // the tile record, before the stage wait: the last one was read before its tile's first k-tile, which this
      // tile's loads already waited out (static_assert above); published by the arrive below (release / acquire)
      volatile int* rec = const_cast<volatile int*>(tb.rec);
      rec[0] = k;
      rec[1] = e;
      rec[2] = rt;
      rec[3] = row0;
      rec[4] = nvalid;
    }
    if (e >= NLOC && !((ready >> (e - NLOC)) & 1)) {  // a fetched expert: its bytes landed
      epb::wait_slot(p.plan, e - NLOC, p.ep_need);
      ready |= 1 << (e - NLOC);
    }
    if (p.pdl && !p.swiglu) {  // W2: every W13 tile of the expert is stored (8 warps each)
      const int need = 4 * NCW * 2 * p.rt_per_e * ((tb.cnt[e] + TNMAX - 1) / TNMAX);
      const int* c = &pf_done13[e];
      int done;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(done) : "l"(c) : "memory");
        if (done >= need) break;
        __nanosleep(200);
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // the TMA loads below see those stores
    }
    const bool fx = e >= NLOC;  // a fetched expert: the ring holds its units at slot e - NLOC
    const int wr = (fx ? e - NLOC : e) * p.rt_per_e + rt;
    const int nb = (nvalid + 15) >> 4;
    const CUtensorMap* bm = &p.maps[nb - 1];
    const bool dbl = k >= NCLASS - PF_DBL;
    const uint32_t bytes = dbl ? 2 * (nb * 16 * 128 + WCHUNK) : nb * 16 * 128 + WSTAGE;
    for (int kt = 0; kt < NKT; kt += dbl ? 2 : 1, ++L) {
      const uint32_t full = sbase + OFF_BAR + L % NSTAGE * 8, st = sbase + L % NSTAGE * STAGE;
      if (L >= NSTAGE) mb_wait(full + NSTAGE * 8, (L / NSTAGE - 1) & 1);
      if (lane == 0) {
        mb_expect_tx(full, bytes);
        tma2d(st, bm, kt * 64, row0, full);
        if (dbl) {
          tma2d(st + DBL_B, bm, kt * 64 + 64, row0, full);
          bulk_g2s(st + DBL_W, (fx ? p.wf : p.w) + ((size_t)wr * NKT + kt) * WCHUNK, 2 * WCHUNK, full);
        } else {  // the 16 tiles of moe_big's 128-K unit: this k-half's codes, then both halves' scales
          tma2d(st + BSTAGE, fx ? &p.wfmc : &p.wmc, 128 * (kt & 1), (wr * (NKT / 2) + (kt >> 1)) * 16, full);
          tma2d(st + BSTAGE + 16 * 512, fx ? &p.wfms : &p.wms, 256, (wr * (NKT / 2) + (kt >> 1)) * 16, full);
        }
      }
    }
  }
}

// The consumers' position in the stage ring, kept incrementally (no % NSTAGE): load / k-tile number
// i, its stage's base address and full barrier, that barrier's parity, and the previous k-tile's
// full barrier (its stage is released once that k-tile's wgmma group retires).
struct Ring {
  int i, s;
  uint32_t st, fb, ph, prev_fb;
};
__device__ __forceinline__ void ring_init(Ring& r, uint32_t sbase) {
  r.i = 0;
  r.s = 0;
  r.st = sbase;
  r.fb = sbase + OFF_BAR;
  r.ph = 0;
  r.prev_fb = sbase + OFF_BAR + (NSTAGE - 1) * 8;
}
// moe_big's tile for the GEMM's slice s: W13 (gate/up interleaved) slice 4 blk + q is tile
// 8 (blk >> 1) + 2 q + (blk & 1) of the 256-row block; W2's slices are its tiles.
__device__ __forceinline__ int na_tile(int swiglu, int s) {
  return swiglu ? 8 * (s >> 3) + 2 * (s & 3) + ((s >> 2) & 1) : s;
}
// The low word of a stage's wgmma B descriptor (K-major, 128B-swizzled, 8-row atoms 1024 bytes apart);
// k16 step s adds 2 s to it (no carry
// into the high word, a constant).
__device__ __forceinline__ uint32_t desc_lo(uint32_t st) {
  return (st >> 4) | (1u << 16);
}
__device__ __forceinline__ uint64_t desc_of(uint32_t lo) {
  return static_cast<uint64_t>(lo) | (0x40000040ull << 32);
}
// mbarrier arrive by lane 0 only, predicated rather than branched (callers are converged).
__device__ __forceinline__ void mb_arrive_lane0(uint32_t bar, int lane) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
               "r"(lane)
               : "memory");
}

__device__ __forceinline__ uint32_t movt(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
// A warp's 16 output columns x 8 tokens: x = (column g: tokens 2 c, 2 c + 1), y = (column 8 + g: the
// same tokens). Transposed (movmatrix) and paired across lanes c, c ^ 1: token g's columns
// (0x4C80 >> 4 c) & 15 .. + 3 for one 8-byte store; a store instruction writes 8 full 32-byte sectors.
__device__ __forceinline__ uint2 tok_piece(uint32_t x, uint32_t y, int c) {
  const uint32_t xt = movt(x), yt = movt(y);
  const bool k0 = c == 0 || c == 3;
  const uint32_t r = __shfl_xor_sync(FULL, k0 ? yt : xt, 1);
  const uint32_t keep = k0 ? xt : yt;
  return (c & 1) ? make_uint2(r, keep) : make_uint2(keep, r);
}

// Epilogue straight from registers: scale, (SwiGLU,) bf16, 8-byte global stores of token rows. Warp q
// of m64 block blk = NB wg + b holds rows 16 q + g (+ 8) of the block's 64; the thread's token
// n = 8 j + 2 c + u. W2: output column 64 blk + 16 q + (row); W13 (SwiGLU of rows g, g + 8): column
// 64 wg + 16 q + 8 b + g of the tile's 128 (pack_expert's row order).
template <int N>
__device__ __forceinline__ void
epilogue_direct(const GP& p, float (&acc)[NB][N / 2], int e, int rt, int row0, int nvalid, int wg, int q, int lane) {
  const int g = lane >> 2, c = lane & 3;
  // a fetched expert's scale: written this launch by a fetcher CTA, so read past L1 (no stale line)
  const float gsc = e < NLOC ? p.gs[e] : __ldcg(p.gsf + (e - NLOC));
  const float scale = gsc * 4.611686018427388e18f;  // 2^62 undoes the dequantization bias
  const int coff = (0x4C80 >> (4 * c)) & 15;
  __nv_bfloat16* out = p.out + (size_t)(row0 + g) * KD + coff;
  if (NB == 1 && p.swiglu) {
    // one block (blk = wg): its 8 columns 8 cg .. 8 cg + 7, cg = 16 rt + 8 (wg >> 1) + 2 q + (wg & 1);
    // transposed, token g's columns 2 c, 2 c + 1 for one 4-byte store
    __nv_bfloat16* o1 = p.out + (size_t)(row0 + g) * KD + 128 * rt + 64 * (wg >> 1) + 16 * q + 8 * (wg & 1) + 2 * c;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      const float g0 = acc[0][4 * j] * scale, g1 = acc[0][4 * j + 1] * scale;
      const float u0 = acc[0][4 * j + 2] * scale, u1 = acc[0][4 * j + 3] * scale;
      const uint32_t zt = movt(pack_bf2(silu(g0) * u0, silu(g1) * u1));
      if (8 * j + g < nvalid) *reinterpret_cast<uint32_t*>(o1 + (size_t)(8 * j) * KD) = zt;
    }
  } else if (p.swiglu) {
    static_assert(NB <= 2, "the W13 column order pairs a warpgroup's two blocks");
    const int col = 128 * rt + 64 * wg + 16 * q;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      uint32_t z[2];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int bb = NB == 2 ? b : 0;
        const float g0 = acc[bb][4 * j] * scale, g1 = acc[bb][4 * j + 1] * scale;
        const float u0 = acc[bb][4 * j + 2] * scale, u1 = acc[bb][4 * j + 3] * scale;
        z[b] = pack_bf2(silu(g0) * u0, silu(g1) * u1);
      }
      const uint2 v = tok_piece(z[0], z[1], c);

      if (8 * j + g < nvalid) *reinterpret_cast<uint2*>(out + (size_t)(8 * j) * KD + col) = v;
    }
  } else {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int col = 256 * rt + 64 * (NB * wg + b) + 16 * q;
#pragma unroll
      for (int j = 0; j < N / 8; ++j) {
        const uint2 v = tok_piece(
            pack_bf2(acc[b][4 * j] * scale, acc[b][4 * j + 1] * scale),
            pack_bf2(acc[b][4 * j + 2] * scale, acc[b][4 * j + 3] * scale),
            c);

        if (8 * j + g < nvalid) *reinterpret_cast<uint2*>(out + (size_t)(8 * j) * KD + col) = v;
      }
    }
  }
}

static_assert(
    NKT % NSTAGE == 0 && (NKT / 2) % NSTAGE == 0 && PF_PW,
    "PF_R8: the ring restarts at stage 0 each tile");
// One k-tile in stage u (a constant once the ring loop is unrolled) with full-barrier parity ph:
// dequantize, issue the wgmma group, retire the previous group and release its stage (unless it
// is the first k-tile of the tile: the previous tile released its last stage itself).
template <int N>
__device__ __forceinline__ void ktile8(
    const GP& p,
    uint32_t sbase,
    int u,
    uint32_t ph,
    bool release,
    float (&acc)[NB][N / 2],
    uint32_t (&aa)[NB][4][4],
    int wg,
    int q,
    int lane) {
  const int g = lane >> 2;
  const uint32_t st = sbase + u * STAGE;
  mb_wait(sbase + OFF_BAR + u * 8, ph);
  static_assert(NKT % 2 == 0 && NSTAGE % 2 == 0, "the k-half of stage u is u & 1");
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const int t = na_tile(p.swiglu, (NB * wg + b) * 4 + q);
    const uint4 cw = lds128(st + BSTAGE + t * 512 + lane * 16);
    uint2 sw;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(sw.x), "=r"(sw.y)
                 : "r"(st + BSTAGE + 16 * 512 + t * 128 + (2 * g + (u & 1)) * 8));

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m4, p.m64, p.m1, aa[b][s]);
    }
  }
  const uint32_t dlo = desc_lo(st);

  wg_fence();

#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      wgmma_n<N>(acc[b], aa[b][s], desc_of(dlo + 2 * s), 1);
    }

  wg_commit();

  wg_wait<1>();
  if (release) mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + (u + NSTAGE - 1) % NSTAGE) * 8, lane);
}

// PF_DBL's two k-tiles in stage u: both dequantized into aa[0] and aa[1], issued as one wgmma group.
template <int N>
__device__ __forceinline__ void ktile16(
    const GP& p,
    uint32_t sbase,
    int u,
    uint32_t ph,
    bool release,
    float (&acc)[NB][N / 2],
    uint32_t (&aa)[2][NB][4][4],
    int wg,
    int q,
    int lane) {
  const int g = lane >> 2;
  const uint32_t st = sbase + u * STAGE;
  mb_wait(sbase + OFF_BAR + u * 8, ph);
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const uint32_t wt = st + DBL_W + na_tile(p.swiglu, (NB * wg + b) * 4 + q) * 1152;
      const uint4 cw = lds128(wt + h * 512 + lane * 16);
      uint2 sw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wt + 1024 + (2 * g + h) * 8));

#pragma unroll
      for (int s = 0; s < 4; ++s) {
        dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m4, p.m64, p.m1, aa[h][b][s]);
      }
    }
  wg_fence();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t dlo = desc_lo(st + h * DBL_B);
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        wgmma_n<N>(acc[b], aa[h][b][s], desc_of(dlo + 2 * s), 1);
      }
  }
  wg_commit();
  wg_wait<1>();
  if (release) mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + (u + NSTAGE - 1) % NSTAGE) * 8, lane);
}

// A consumer warp's count of its finished W13 tile: its stores, then pf_done13[expert] + 1.
__device__ __forceinline__ void pdl_count(Loader& ld, int lane) {
  __threadfence();
  __syncwarp();
  if (lane == 0) atomicAdd(&pf_done13[ld.pend], 1);
  ld.pend = -1;
}

template <int N>
__device__ __forceinline__ void consume_tile(
    const GP& p,
    const Tab& tb,
    uint8_t* smem,
    Ring& rg,
    Loader& ld,
    int e,
    int rt,
    int row0,
    int nvalid,
    int wg,
    int q,
    int lane) {
  float acc[NB][N / 2];
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[b][i] = 0.f;
  const int g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  if constexpr (N <= 16 * PF_DBL) {
    uint32_t aa[2][2][NB][4][4];
#pragma unroll 1
    for (int i = 0; i < NKT / 2; i += NSTAGE) {
      if (i == NSTAGE && ld.pend >= 0) pdl_count(ld, lane);

      const uint32_t ph = (i / NSTAGE) & 1;
#pragma unroll
      for (int u = 0; u < NSTAGE; ++u)
        ktile16<N>(p, sbase, u, ph, u > 0 || i > 0, acc, aa[u & 1], wg, q, lane);
    }
  } else {
    uint32_t aa[2][NB][4][4];
#ifndef PF_R8U
#define PF_R8U NSTAGE
#endif
    // PF_R8U k-tiles per loop iteration: the ring's stage is (kt % NSTAGE) + u, its parity (kt / NSTAGE) & 1
    constexpr int UN = PF_R8U;
    static_assert(NSTAGE % UN == 0 && UN % 2 == 0, "unroll");
#pragma unroll 1
    for (int kt = 0; kt < NKT; kt += UN) {
      if (kt == 8 && ld.pend >= 0) pdl_count(ld, lane);

      const uint32_t ph = (kt / NSTAGE) & 1;
      const int s0 = kt % NSTAGE;
#pragma unroll
      for (int u = 0; u < UN; ++u)
        ktile8<N>(p, sbase, s0 + u, ph, u > 0 || kt > 0, acc, aa[u % 2], wg, q, lane);
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int b = 0; b < NB; ++b)
    fence_regs(acc[b]);
  mb_arrive_lane0(sbase + OFF_BAR + (2 * NSTAGE - 1) * 8, lane);
  // PF_STAG: warpgroup 1's epilogue waits for warpgroup 0's, so each overlaps the other's k-loop
  if (PF_STAG && wg == 1) bar_sync(5, 256);

  epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);

  if (PF_STAG && wg == 0) bar_arrive(5, 256);

  if (p.pdl && p.swiglu) ld.pend = e;  // counted 8 k-tiles into the next tile, once the stores have drained
}

template <int K>
__device__ __forceinline__ void
run_class(const GP& p, const Tab& tb, uint8_t* smem, Ring& it, Loader& ld, int wg, int q, int lane) {
  if constexpr (K < NCLASS) {
    constexpr int N = TNMAX - 16 * K;

    const uint32_t sbase = smem_u32(smem);
    const volatile int* rec = const_cast<const volatile int*>(tb.rec);
#pragma unroll 1
    for (;;) {
      mb_wait(sbase + OFF_BAR, 0);  // stage 0's next fill: the next tile's first k-tile, or the end
      if (rec[0] != K) break;       // a later class (the next run_class takes it), or the end
      const int e = rec[1], rt = rec[2], row0 = rec[3], nvalid = rec[4];
      consume_tile<N>(p, tb, smem, it, ld, e, rt, row0, nvalid, wg, q, lane);
    }
  }
}

__global__ void PF_GEMM_BOUNDS moe_gemm_kernel(const __grid_constant__ GP p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  Tab& tb = *reinterpret_cast<Tab*>(smem + OFF_TAB);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t sbase = smem_u32(smem);

  // EP balance: the first ep_need CTAs to start fetch this rank's slots, then run as usual. A ticket, not
  // blockIdx: a CTA that holds one is resident, so the CTAs spinning on its slots cannot starve it.
  if (p.plan != nullptr && p.swiglu && p.ep_need > 0) {
    volatile int* tk = tb.rec;  // the table is not written yet
    if (tid == 0) *tk = atomicAdd(&p.plan->fticket, 1);
    __syncthreads();
    const int ticket = *tk;
    __syncthreads();
    if (ticket < p.ep_need) epb::fetch_slots(p.fetch, p.plan, ticket, p.ep_need, tid, GEMM_THREADS);
  }

  if (warp == 0) {
    // experts e = lane (local) and e = 32 + lane (lane < SLOTS: fetched), each scan carrying the first's total
    int cn[2], rk[2], n0[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int e = lane + 32 * h;
      cn[h] = e < NEX && (h == 0 || p.plan != nullptr) ? p.cnt[e] : 0;
      const int full = cn[h] / TNMAX, rem = cn[h] - full * TNMAX;
      rk[h] = rem > 0 ? (TNMAX - ((rem + 15) & ~15)) / 16 : -1;  // the last tile's class
      n0[h] = full + (rk[h] == 0 ? 1 : 0);
    }
    int carry = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int e = lane + 32 * h;
      int incl_r = cn[h];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int vr = __shfl_up_sync(FULL, incl_r, o);
        if (lane >= o) incl_r += vr;
      }
      if (e < NEX) {
        tb.off[e] = carry + incl_r - cn[h];
        tb.cnt[e] = cn[h];
        tb.n0[e] = n0[h] > 0 ? n0[h] : 1;
      }
      carry += __shfl_sync(FULL, incl_r, 31);
    }
    if (lane == 0) {
      tb.rpe = p.rt_per_e;
      tb.g = p.swiglu;
    }
    int base = 0;
#pragma unroll 1
    for (int k = 0; k < NCLASS; ++k) {
      int tot = 0;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int e = lane + 32 * h;
        const int nt = (k == 0 ? n0[h] : (rk[h] == k ? 1 : 0)) * p.rt_per_e;
        int incl = nt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int v = __shfl_up_sync(FULL, incl, o);
          if (lane >= o) incl += v;
        }
        if (e < NEX) tb.start[k][e] = tot + incl - nt;
        tot += __shfl_sync(FULL, incl, 31);
      }
      if (lane == 0) {
        tb.start[k][NEX] = tot;
        tb.S[k] = base;
      }
      base += tot;
    }
    if (lane == 0) {
      tb.S[NCLASS] = base;
      for (int s = 0; s < NSTAGE; ++s) {
        mb_init(sbase + OFF_BAR + s * 8, 1);
        mb_init(sbase + OFF_BAR + (NSTAGE + s) * 8, 4 * NCW);
      }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  __syncthreads();

  // W2 may launch at once: its CTAs only get the SMs W13's CTAs leave (the grid fills every SM)
  if (p.pdl && p.swiglu) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  if (warp >= 4 * NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PF_PREG) : "memory");
    const unsigned L = warp == 4 * NCW ? produce(p, tb, sbase, lane) : 0;
    if (warp == 4 * NCW && lane == 0) {
      // the end, as a tile of class NCLASS: published with an arrive on stage 0's full barrier
      // (every tile starts at stage 0), once its consumers have released it
      if (L >= NSTAGE) mb_wait(sbase + OFF_BAR + NSTAGE * 8, (L / NSTAGE - 1) & 1);
      *const_cast<volatile int*>(tb.rec) = NCLASS;
      mb_arrive(sbase + OFF_BAR);
      if (atomicAdd(&pf_sched[tb.g][1], 1) == (int)gridDim.x - 1) {  // every producer is done with pf_sched[g][0]
        pf_sched[tb.g][0] = 0;
        pf_sched[tb.g][1] = 0;
        if (p.plan != nullptr && p.swiglu) p.plan->fticket = 0;  // every CTA took its ticket at entry

        if (p.pdl && !p.swiglu)  // every W2 producer is past its waits
          for (int e = 0; e < NEX; ++e)
            pf_done13[e] = 0;
      }
    }

    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(PF_CREG) : "memory");
  Loader ld;
  ld.pend = -1;
  const int wg = warp >> 2, q = warp & 3;
  Ring it;
  ring_init(it, sbase);

  run_class<0>(p, tb, smem, it, ld, wg, q, lane);
  run_class<1>(p, tb, smem, it, ld, wg, q, lane);
  run_class<2>(p, tb, smem, it, ld, wg, q, lane);
  run_class<3>(p, tb, smem, it, ld, wg, q, lane);
  run_class<4>(p, tb, smem, it, ld, wg, q, lane);
  run_class<5>(p, tb, smem, it, ld, wg, q, lane);
  run_class<6>(p, tb, smem, it, ld, wg, q, lane);
  run_class<7>(p, tb, smem, it, ld, wg, q, lane);
  run_class<8>(p, tb, smem, it, ld, wg, q, lane);

  if (ld.pend >= 0) pdl_count(ld, lane);  // the CTA's last W13 tile
}

// The post-expert norm of each local route's output, weighted and summed per token. 256 threads per
// token, 16 columns each; the token's slots (sorted rows, from pf_scatter) go in pairs (both rows
// loaded, their norms reduced together). Rows stay packed BF16 in registers (4 CTAs per SM).
// The token's local routes (slots >= 0, uniform across the CTA) are compacted two at a time by static
// selects, so a token with 1-2 local routes takes one load phase and one barrier. The pair's tw entries load
// with its rows; the gains are re-read from L1 (registers for 4 CTAs per SM). Same per-route arithmetic.
__global__ void __launch_bounds__(256, 4) combine_kernel(
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ gain,
    const int* __restrict__ rows,
    const float* __restrict__ tw,
    __nv_bfloat16* __restrict__ out) {
  GDW_WAIT();
  __shared__ float2 red[2][8];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int4 sa = *reinterpret_cast<const int4*>(rows + t * 8), sb = *reinterpret_cast<const int4*>(rows + t * 8 + 4);
  const int sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
  const float4* gp = reinterpret_cast<const float4*>(gain + tid * 16);
  int n = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    n += sv[k] >= 0;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    acc[i] = 0.f;
#pragma unroll 1
  for (int base = 0; base < n; base += 2) {
    int c[2] = {-1, -1}, kk[2] = {0, 0};
    int m = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (sv[k] >= 0) {
        if (m == base) c[0] = sv[k], kk[0] = k;
        if (m == base + 1) c[1] = sv[k], kk[1] = k;
        ++m;
      }
    }
    uint32_t u[2][8];
    float w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (c[h] >= 0) {
        const uint4* q = reinterpret_cast<const uint4*>(y + (size_t)c[h] * KD + tid * 16);
        const uint4 a = __ldcs(q), b = __ldcs(q + 1);
        u[h][0] = a.x, u[h][1] = a.y, u[h][2] = a.z, u[h][3] = a.w;
        u[h][4] = b.x, u[h][5] = b.y, u[h][6] = b.z, u[h][7] = b.w;
        w[h] = tw[t * 8 + kk[h]];
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          u[h][i] = 0u;
        w[h] = 0.f;
      }
    }
    float ss[2] = {0.f, 0.f};
#pragma unroll
    for (int i4 = 0; i4 < 4; ++i4) {
      const float4 g4 = gp[i4];
      const float gg[4] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint32_t v = u[h][i4 * 2 + j];
          const float x0 = __uint_as_float(v << 16) * gg[2 * j];
          const float x1 = __uint_as_float(v & 0xffff0000u) * gg[2 * j + 1];
          ss[h] += x0 * x0;
          ss[h] += x1 * x1;
        }
      }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      ss[0] += __shfl_xor_sync(FULL, ss[0], o);
      ss[1] += __shfl_xor_sync(FULL, ss[1], o);
    }
    float2* rb = red[(base >> 1) & 1];
    if (lane == 0) rb[warp] = make_float2(ss[0], ss[1]);
    __syncthreads();
    float t0 = 0.f, t1 = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
      const float2 r = rb[wi];
      t0 += r.x;
      t1 += r.y;
    }
    const float w0 = w[0] * rsqrtf(t0 * (1.f / KD) + 1e-8f);
    const float w1 = w[1] * rsqrtf(t1 * (1.f / KD) + 1e-8f);
#pragma unroll
    for (int i4 = 0; i4 < 4; ++i4) {
      const float4 g4 = gp[i4];
      const float gg[4] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = i4 * 2 + j;
        if (c[0] >= 0) {
          acc[2 * i] += w0 * (__uint_as_float(u[0][i] << 16) * gg[2 * j]);
          acc[2 * i + 1] += w0 * (__uint_as_float(u[0][i] & 0xffff0000u) * gg[2 * j + 1]);
        }
        if (c[1] >= 0) {
          acc[2 * i] += w1 * (__uint_as_float(u[1][i] << 16) * gg[2 * j]);
          acc[2 * i + 1] += w1 * (__uint_as_float(u[1][i] & 0xffff0000u) * gg[2 * j + 1]);
        }
      }
    }
  }
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    o[i] = pack_bf2(acc[2 * i], acc[2 * i + 1]);
  uint4* d = reinterpret_cast<uint4*>(out + (size_t)t * KD + tid * 16);
  d[0] = make_uint4(o[0], o[1], o[2], o[3]);
  d[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

}  // namespace pf

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

static void make_map(CUtensorMap* m, void* base, int64_t rows, int box_rows) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &qr);
    TORCH_CHECK(g_encode != nullptr, "cuTensorMapEncodeTiled not found");
  }
  cuuint64_t dims[2] = {(cuuint64_t)pf::KD, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)pf::KD * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(
      m,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      base,
      dims,
      strides,
      box,
      es,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}

static void make_wmap(CUtensorMap* m, void* base, int64_t units16, int box_cols) {
  cuuint64_t dims[2] = {288, (cuuint64_t)units16};
  cuuint64_t strides[1] = {1152};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, 16};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(
      m,
      CU_TENSOR_MAP_DATA_TYPE_UINT32,
      2,
      base,
      dims,
      strides,
      box,
      es,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (weights) failed: ", (int)r);
}

void pf_combine(
    torch::Tensor y, torch::Tensor gain, torch::Tensor slot, torch::Tensor cnt, torch::Tensor tw, torch::Tensor out) {
  const int T = (int)out.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  glaunch(
      pf::combine_kernel,
      dim3(T),
      dim3(256),
      0,
      stream,
      reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
      gain.data_ptr<float>(),
      slot.data_ptr<int>(),
      tw.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

static pf::GP fill_gp(
    torch::Tensor xs,
    torch::Tensor w,
    torch::Tensor gs,
    torch::Tensor cnt,
    torch::Tensor out,
    int64_t rt_per_e,
    int64_t swiglu,
    int pdl) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(pf::moe_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::GEMM_SMEM);
    attr = true;
  }
  pf::GP p{};  // the EP balance fields stay null / 0: no plan
  for (int i = 0; i < pf::NCLASS; ++i)
    make_map(&p.maps[i], xs.data_ptr(), xs.size(0), 16 * (i + 1));
  p.w = w.data_ptr<uint8_t>();

  TORCH_CHECK(w.numel() % 1152 == 0 && (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0, "weights");
  make_wmap(&p.wmc, w.data_ptr(), w.numel() / 1152, 128);
  make_wmap(&p.wms, w.data_ptr(), w.numel() / 1152, 32);

  p.gs = gs.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.rt_per_e = (int)rt_per_e;
  p.swiglu = (int)swiglu;
  p.m64 = 64;
  p.m4 = 4;
  p.m1 = 1;
  p.pdl = pdl;
  return p;
}

static void launch_pair(const pf::GP& p13, const pf::GP& p2, int64_t grid, int pdl);

// Both expert GEMMs: W13 (xs -> inter), then W2 (inter -> y); with PF_PDL, W2 launched as W13's
// programmatic dependent (it starts in W13's tail, gated per expert).
void pf_gemm_pair(
    torch::Tensor xs,
    torch::Tensor inter,
    torch::Tensor y,
    torch::Tensor w13,
    torch::Tensor gs13,
    torch::Tensor w2,
    torch::Tensor gs2,
    torch::Tensor cnt,
    int64_t grid) {
  const int pdl = PF_PDL && xs.size(0) <= 8 * PDL_MAX_T;  // xs: T x 8 rows
  launch_pair(fill_gp(xs, w13, gs13, cnt, inter, 32, 1, pdl), fill_gp(inter, w2, gs2, cnt, y, 16, 0, pdl), grid, pdl);
}

static void launch_pair(const pf::GP& p13, const pf::GP& p2, int64_t grid, int pdl) {
  auto stream = at::cuda::getCurrentCUDAStream();
  pf::moe_gemm_kernel<<<(int)grid, pf::GEMM_THREADS, pf::GEMM_SMEM, stream>>>(p13);
  if (pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(pf::GEMM_THREADS);
    cfg.dynamicSmemBytes = pf::GEMM_SMEM;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, pf::moe_gemm_kernel, p2);
  } else {
    pf::moe_gemm_kernel<<<(int)grid, pf::GEMM_THREADS, pf::GEMM_SMEM, stream>>>(p2);
  }
}

// The pair on an EP-balanced call: as pf_gemm_pair, plus this rank's fetched experts (local 32 + slot) read
// from the scratch rings, which the W13 launch's first `nfetch` CTAs fill. peers: CPU int64 [2][8], every
// rank's packed W13 / W2 base for this layer as mapped in this process; gs13_all / gs2_all: [256] device.
void pf_gemm_pair_ep(
    torch::Tensor xs,
    torch::Tensor inter,
    torch::Tensor y,
    torch::Tensor w13,
    torch::Tensor gs13,
    torch::Tensor w2,
    torch::Tensor gs2,
    torch::Tensor cnt,
    int64_t grid,
    torch::Tensor plan,
    torch::Tensor ring13,
    torch::Tensor ring2,
    torch::Tensor gsf,
    torch::Tensor peers,
    torch::Tensor gs13_all,
    torch::Tensor gs2_all,
    int64_t rank,
    int64_t nfetch) {
  const long long eb13 = w13.numel() / epb::LOCAL, eb2 = w2.numel() / epb::LOCAL;
  TORCH_CHECK(peers.device().is_cpu() && peers.numel() == 2 * epb::RANKS && peers.scalar_type() == torch::kInt64,
              "peers");
  TORCH_CHECK(ring13.numel() >= epb::SLOTS * eb13 && ring2.numel() >= epb::SLOTS * eb2 && eb13 % 1152 == 0 &&
                  eb2 % 1152 == 0 && gsf.numel() >= 2 * epb::SLOTS && nfetch > 0 && nfetch < grid,
              "ep buffers");
  const int pdl = PF_PDL && xs.size(0) <= 8 * PDL_MAX_T;
  pf::GP p13 = fill_gp(xs, w13, gs13, cnt, inter, 32, 1, pdl);
  pf::GP p2 = fill_gp(inter, w2, gs2, cnt, y, 16, 0, pdl);
  auto* P = reinterpret_cast<epb::Plan*>(plan.data_ptr());
  float* gsf_p = gsf.data_ptr<float>();
  const int64_t* pr = peers.data_ptr<int64_t>();
  struct M {
    pf::GP* p;
    torch::Tensor ring;
    float* gsf;
    long long eb;
  } ms[2] = {{&p13, ring13, gsf_p, eb13}, {&p2, ring2, gsf_p + epb::SLOTS, eb2}};
  for (auto& m : ms) {
    make_wmap(&m.p->wfmc, m.ring.data_ptr(), epb::SLOTS * m.eb / 1152, 128);
    make_wmap(&m.p->wfms, m.ring.data_ptr(), epb::SLOTS * m.eb / 1152, 32);
    m.p->wf = m.ring.data_ptr<uint8_t>();
    m.p->gsf = m.gsf;
    m.p->plan = P;
    m.p->ep_need = (int)nfetch;
  }
  epb::Fetch& f = p13.fetch;
  for (int r = 0; r < epb::RANKS; ++r) {
    f.src13[r] = reinterpret_cast<const uint8_t*>(pr[r]);
    f.src2[r] = reinterpret_cast<const uint8_t*>(pr[epb::RANKS + r]);
  }
  f.gs13_all = gs13_all.data_ptr<float>();
  f.gs2_all = gs2_all.data_ptr<float>();
  f.ring13 = ring13.data_ptr<uint8_t>();
  f.ring2 = ring2.data_ptr<uint8_t>();
  f.gsf13 = gsf_p;
  f.gsf2 = gsf_p + epb::SLOTS;
  f.eb13 = eb13;
  f.eb2 = eb2;
  f.rank = (int)rank;
  launch_pair(p13, p2, grid, pdl);
}

// ---- serving-side glue: pair count, row scatter ----

// count: per (token, k) pair of this rank's experts, its expert and position (le << 24 | n), else -1.
// With an EP balance plan, a split expert's pairs go by token to its owner or its taker (le = 32 + slot).
__global__ void pf_count_kernel(
    const int* __restrict__ ids,
    int n,
    int offset,
    int* __restrict__ slot,
    int* __restrict__ cnt,
    const epb::Plan* __restrict__ plan,
    int rank) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int le = ids[i] - offset;
  if (plan != nullptr)
    le = epb::local_index(*plan, rank, i >> 3, ids[i]);  // 8 pairs per token
  else if ((unsigned)le >= 32u)
    le = -1;
  slot[i] = le >= 0 ? (le << 24) | atomicAdd(&cnt[le], 1) : -1;
}

// scatter: one CTA per token copies its row to each local pair's expert-sorted row and stores that row in slot
__global__ void __launch_bounds__(256) pf_scatter_kernel(
    const uint4* __restrict__ x, int* __restrict__ slot, const int* __restrict__ cnt, uint4* __restrict__ xs) {
  __shared__ int off[pf::NEX];
  const int t = blockIdx.x, tid = threadIdx.x;
  if (tid < 32) {  // experts tid and 32 + tid (the EP balance slots; their counts stay 0 without a plan)
    int carry = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int e = tid + 32 * h;
      const int c = e < pf::NEX ? cnt[e] : 0;
      int incl = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o);
        if (tid >= o) incl += v;
      }
      if (e < pf::NEX) off[e] = carry + incl - c;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
  }
  const int4 sa = *reinterpret_cast<const int4*>(slot + t * 8), sb = *reinterpret_cast<const int4*>(slot + t * 8 + 4);
  const int sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
  const uint4 a = __ldcs(x + (size_t)t * 512 + tid), b = __ldcs(x + (size_t)t * 512 + 256 + tid);
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int v = sv[k];
    if (v < 0) continue;
    const int row = off[v >> 24] + (v & 0xffffff);
    if (tid == 0) slot[t * 8 + k] = row;
    xs[(size_t)row * 512 + tid] = a;
    xs[(size_t)row * 512 + 256 + tid] = b;
  }
}

void pf_count(torch::Tensor ids, int64_t offset, torch::Tensor slot, torch::Tensor cnt) {
  const int n = (int)ids.numel();
  pf_count_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), n, (int)offset, slot.data_ptr<int>(), cnt.data_ptr<int>(), nullptr, 0);
}

// ---- EP balance glue (ep_balance.cuh) ----

// [64-byte cudaIpcMemHandle | int64 offset]: the allocation holding t, for a peer to map.
torch::Tensor ep_ipc_export(torch::Tensor t) {
  static PFN_cuMemGetAddressRange_v3020 range = nullptr;
  if (!range) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPoint("cuMemGetAddressRange", (void**)&range, cudaEnableDefault, &qr);
    TORCH_CHECK(range != nullptr, "cuMemGetAddressRange not found");
  }
  c10::cuda::CUDAGuard guard(t.device());
  CUdeviceptr base = 0;
  size_t size = 0;
  TORCH_CHECK(range(&base, &size, (CUdeviceptr)t.data_ptr()) == CUDA_SUCCESS, "address range");
  cudaIpcMemHandle_t h;
  const cudaError_t e = cudaIpcGetMemHandle(&h, reinterpret_cast<void*>(base));
  TORCH_CHECK(e == cudaSuccess, "cudaIpcGetMemHandle: ", cudaGetErrorString(e));
  auto out = torch::empty({(int64_t)sizeof(h) + 8}, torch::kUInt8);
  const int64_t off = (int64_t)((uintptr_t)t.data_ptr() - (uintptr_t)base);
  memcpy(out.data_ptr<uint8_t>(), &h, sizeof(h));
  memcpy(out.data_ptr<uint8_t>() + sizeof(h), &off, 8);
  return out;
}

// The address of a peer's exported tensor in this process. Opened with this rank's own device current, so
// its kernels can read the mapping (a mapping opened on the owner's device is not reachable from here).
int64_t ep_ipc_open(torch::Tensor rec, int64_t device) {
  cudaIpcMemHandle_t h;
  int64_t off = 0;
  TORCH_CHECK(rec.numel() == (int64_t)sizeof(h) + 8 && rec.scalar_type() == torch::kUInt8, "ipc record");
  memcpy(&h, rec.data_ptr<uint8_t>(), sizeof(h));
  memcpy(&off, rec.data_ptr<uint8_t>() + sizeof(h), 8);
  // one mapping per allocation: a handle cannot be opened twice in a process
  static std::map<std::string, void*> opened;
  const std::string key = std::string(reinterpret_cast<const char*>(&h), sizeof(h)) + std::to_string(device);
  auto it = opened.find(key);
  if (it == opened.end()) {
    c10::cuda::CUDAGuard guard((c10::DeviceIndex)device);
    void* p = nullptr;
    const cudaError_t e = cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess);
    TORCH_CHECK(e == cudaSuccess, "cudaIpcOpenMemHandle: ", cudaGetErrorString(e));
    it = opened.emplace(key, p).first;
  }
  return (int64_t)((uintptr_t)it->second + off);
}

int64_t ep_plan_bytes() {
  return (int64_t)sizeof(epb::Plan);
}

// The plan for one prefill call: one CTA per 1024-token block, the last one plans. plan: a fixed
// ep_plan_bytes() device buffer, zeroed once (the kernel resets its own counters).
void ep_plan(torch::Tensor ids, torch::Tensor plan, int64_t gate_t, int64_t owner_cap) {
  const int T = (int)ids.size(0);
  const int nb = (T + epb::BLOCK - 1) / epb::BLOCK;
  TORCH_CHECK(ids.size(1) == 8 && ids.is_contiguous() && nb <= epb::NBMAX && plan.nbytes() >= sizeof(epb::Plan),
              "ep_plan");
  epb::ep_plan_kernel<<<nb, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), T, epb::default_params(T, (int)gate_t, (int)owner_cap),
      reinterpret_cast<epb::Plan*>(plan.data_ptr()));
}

void pf_count_ep(torch::Tensor ids, torch::Tensor slot, torch::Tensor cnt, torch::Tensor plan, int64_t rank) {
  const int n = (int)ids.numel();
  pf_count_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), n, (int)rank * epb::LOCAL, slot.data_ptr<int>(), cnt.data_ptr<int>(),
      reinterpret_cast<const epb::Plan*>(plan.data_ptr()), (int)rank);
}

void pf_scatter(torch::Tensor x, torch::Tensor slot, torch::Tensor cnt, torch::Tensor xs) {
  TORCH_CHECK(x.size(1) == 4096 && x.is_contiguous(), "pf_scatter");
  pf_scatter_kernel<<<(int)x.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(x.data_ptr()),
      slot.data_ptr<int>(),
      cnt.data_ptr<int>(),
      reinterpret_cast<uint4*>(xs.data_ptr()));
}
