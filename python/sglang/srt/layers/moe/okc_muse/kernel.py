"""CUDA source of the W4A16 MoE kernel (inlined into final_v2.py by build_final.py). DESIGN.md "v2".

One persistent kernel per call, launched cooperatively (all CTAs co-resident). Each CTA = 8 consumer
warps + 1 producer warp.
  * prologue: every CTA reads topk_ids (M*8 ints), histograms the 32 local experts in shared memory
    and derives the same unit list (unit = <= NMAX tokens of one expert, in pair order).
  * items (static round-robin over CTAs): GEMM1 items (unit, R-row block of the gate/up-interleaved
    W13), then GEMM2 items (unit, R-row block of W2), then norm items (token, 512-column chunk).
  * producer warp: per item, scans the unit's pairs (ballot), then streams stages with
    cp.async.bulk (TMA 1D): R/16 weight runs (codes + E4M3 scales, packed so every (16 rows x 64 K)
    block is 576 contiguous bytes) + one activation row slice per token. GEMM2 items first wait
    (acquire) until all GEMM1 items of their unit are done.
  * consumer warps: WR row groups x WK K groups. Each decodes NVFP4 to BF16 in registers
    (11 integer ops + 4 bf16x2 multiplies per 8 values) straight into mma.sync m16n8k16 A
    fragments (weights = A, tokens = N), K groups reduce through shared memory, the epilogue
    fuses silu(gate)*up (GEMM1: gate row g and up row g+8 sit in the same MMA tile) or
    z = y*(1+w) and one partial sum of squares per (pair, row block, row group) (GEMM2).
  * norm items wait for every GEMM2 item and write out = sum_k w_k z_k / rms(z_k), reducing the
    sum-of-squares partials in a fixed order (bitwise deterministic output).
Counters are self-resetting: the last CTA to exit zeroes them and moves an error of this call to a
diagnostic slot, so every call starts clean.
"""

# cfg id -> Cfg<WR, WK, MT, NT, S, KSUB, MINB, NB> (see struct Cfg). The one table: the C++ `using C<i>`
# lines and OKC_CFGS are generated from it.
#   WR x WK = 8 consumer warps (row groups x K groups), MT m16 tiles per warp -> R = WR*MT*16 weight rows
#   per item, NT n8 tiles -> NB <= 8*NT tokens per unit, S pipeline stages, KSUB k64 blocks per warp per
#   stage -> KC = WK*KSUB*64 K per stage, MINB CTAs per SM the registers are budgeted for.
CFGS = {
    0: (4, 2, 2, 2, 3, 2, 2, 16),   # R=128 NMAX=16 KC=256, 3 stages (weight layout 0: fallback)
    1: (2, 4, 2, 1, 4, 2, 2, 4),    # R=64  NMAX=4  KC=512, 4 stages (layout 0: fallback)
    3: (4, 2, 2, 4, 2, 2, 2, 32),   # R=128 NMAX=32 KC=256, 2 stages (layout 0: fallback)
    # weight layout 1, DEC = 2 (rotation decode)
    100: (2, 4, 2, 1, 4, 2, 2, 4, 2, 1),               # cfg 1 + half-row GEMM2 items (H2)
    101: (2, 4, 2, 1, 4, 2, 2, 4, 2, 0, 0, 0, 1),      # cfg 1 + epilogue warps spread over SMSPs (XM)
    103: (4, 2, 2, 4, 2, 2, 2, 32, 2, 0, 1),           # cfg 3 + dynamic item queue (DYN)
    104: (4, 2, 2, 2, 3, 2, 2, 16, 2, 0, 1, 0, 1),     # cfg 0 + DYN + XM
    # weight layout 1, DEC = 3 (rotation decode + two scales per PRMT/IMAD)
    110: (2, 4, 2, 1, 4, 2, 2, 4, 3, 1),
    111: (2, 4, 2, 1, 4, 2, 2, 4, 3, 0, 0, 0, 1),
    113: (4, 2, 2, 4, 2, 2, 2, 32, 3, 0, 1),
    114: (4, 2, 2, 2, 3, 2, 2, 16, 3, 0, 1, 0, 1),
    # experiments (check 6)
    120: (8, 1, 2, 4, 3, 2, 2, 32, 3, 0, 1),           # R=256 rows, no K split (half the B traffic), NMAX 32, DYN
    121: (8, 1, 2, 2, 3, 2, 2, 16, 3, 0, 1),           # R=256, NMAX 16, DYN
    122: (4, 2, 2, 4, 2, 2, 2, 32, 3, 0, 1, 0, 1),     # cfg 113 + XM
    123: (2, 4, 2, 1, 4, 2, 2, 4, 3, 1, 0, 0, 1),      # cfg 110 + XM
    # v5: item order (ORD 1 = GEMM1 row-block bands over all units, 2 = both GEMMs banded)
    130: (4, 2, 2, 4, 2, 2, 2, 32, 3, 0, 1, 0, 0, 0, 0, 0, 1),   # cfg 113 + ORD 1
    131: (4, 2, 2, 4, 2, 2, 2, 32, 3, 0, 1, 0, 0, 0, 0, 0, 2),   # cfg 113 + ORD 2
    132: (4, 2, 2, 2, 3, 2, 2, 16, 3, 0, 1, 0, 1, 0, 0, 0, 1),   # cfg 114 + ORD 1
    133: (4, 2, 2, 2, 3, 2, 2, 16, 3, 0, 1, 0, 1, 0, 0, 0, 2),   # cfg 114 + ORD 2
    # (.., ORD, PF, TL)
    134: (2, 4, 2, 1, 4, 2, 2, 4, 3, 1, 1, 0, 1),                      # bs1: cfg 110 + DYN + XM
    135: (2, 4, 2, 1, 4, 2, 2, 4, 3, 1, 1, 0, 1, 0, 0, 0, 0, 1),       # 134 + PF (GEMM2 weights -> L2 while waiting)
    136: (2, 4, 2, 1, 4, 2, 2, 4, 3, 0, 0, 0, 1, 0, 0, 0, 0, 1),       # cfg 111 + PF
    137: (4, 2, 2, 2, 3, 2, 2, 16, 3, 0, 1, 0, 1, 0, 0, 0, 0, 1),      # cfg 114 + PF
    138: (4, 2, 2, 4, 2, 2, 2, 32, 3, 0, 1, 0, 0, 0, 0, 0, 0, 1),      # cfg 113 + PF
    # dev timelines (TL: diagnostic, never a path)
    140: (2, 4, 2, 1, 4, 2, 2, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1),    # cfg 100
    141: (2, 4, 2, 1, 4, 2, 2, 4, 3, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1),    # cfg 111
    142: (4, 2, 2, 2, 3, 2, 2, 16, 3, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1),   # cfg 114
    143: (4, 2, 2, 4, 2, 2, 2, 32, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1),   # cfg 113
    # end-of-kernel tail at bs8-32 (timelines, check 576c34b4): smaller last items
    150: (4, 2, 2, 2, 3, 2, 2, 16, 3, 1, 1, 0, 1),                     # cfg 114 + H2 (half-row GEMM2 items)
    151: (2, 4, 2, 1, 4, 2, 2, 4, 3, 0, 1, 0, 1),                      # cfg 111 + DYN
    152: (4, 2, 2, 2, 3, 2, 2, 16, 3, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1),   # cfg 150 + timeline (dev diagnostic)
    160: (4, 2, 2, 2, 3, 2, 2, 16, 3, 0, 1, 0, 1, 0, 0, 0, 3),     # cfg 114 + ORD 3 (LPT expert order)
}
# wgmma configurations (moe_wg_kernel): id -> WCfg<MW, NMAX, KSUB, S, MINB, SMR>
#   2 consumer warpgroups (8 warps) + 1 producer warp; each warpgroup owns MW m64 tiles (R = 128*MW weight
#   rows per item), NMAX tokens per unit (wgmma N <= NMAX, B = the unit's token rows in shared memory),
#   KSUB k64 blocks per stage (KC = 64*KSUB), S stages, MINB CTAs per SM the registers are budgeted for.
#   SMR = 1: the producer is a full warpgroup that gives registers to the consumers (setmaxnreg 40 / 232),
#   for the configurations whose wgmma pipeline needs more than 168 registers (else ptxas serializes it).
WCFGS = {
    10: (1, 128, 2, 4, 1, 1),        # R=128 NMAX=128 KC=128, 4 stages (41 KB each), 1 CTA/SM, setmaxnreg
    11: (1, 64, 2, 4, 1, 0),         # R=128 NMAX=64
    18: (1, 32, 1, 6, 1, 1, 0, 2, 4),   # 4 consumer warpgroups (R=256), NMAX=32, KC=64 x 6 stages, 2 acc sets
    # v5 (MW, NMAX, KSUB, S, MINB, SMR, DEC, AS, NWG, DYN, WT): layout-1 DEC3 decode, item queue. One consumer
    # warpgroup per CTA (R = 64 rows per item) so the wgmma pipeline has the registers it needs (at 2 CTAs x 9 warps
    # = 96 registers ptxas serializes every wgmma, C7512): 3 CTAs/SM -> 128 registers, 2 CTAs/SM -> 168.
    40: (1, 64, 1, 6, 3, 0, 3, 1, 1, 1, 0),   # 3 CTAs/SM: NMAX 64, KC 64 x 6 stages, wait_group 0
    41: (1, 64, 2, 3, 3, 0, 3, 1, 1, 1, 0),   # 3 CTAs/SM: NMAX 64, KC 128 x 3, wait_group 0
    42: (1, 32, 2, 4, 3, 0, 3, 1, 1, 1, 1),   # 3 CTAs/SM: NMAX 32, KC 128 x 4, wait_group 1
    43: (1, 16, 2, 6, 3, 0, 3, 2, 1, 1, 1),   # 3 CTAs/SM: NMAX 16, 2 accumulator sets (bs16-32)
    44: (1, 128, 1, 5, 2, 0, 3, 1, 1, 1, 0),  # 2 CTAs/SM: NMAX 128, KC 64 x 5, wait_group 0
    45: (1, 64, 2, 4, 2, 0, 3, 1, 1, 1, 1),   # 2 CTAs/SM: NMAX 64, KC 128 x 4, wait_group 1
    46: (1, 128, 2, 4, 1, 0, 3, 1, 2, 1, 0),  # 1 CTA/SM, 2 warpgroups (R = 128): NMAX 128, wait_group 0
    # (.., DYN, WT, CMIN, ORD)
    47: (1, 64, 2, 3, 3, 0, 3, 1, 1, 1, 0, 8, 1),    # = 41 + ORD 1
    48: (1, 64, 2, 3, 3, 0, 3, 1, 1, 1, 0, 8, 2),    # = 41 + ORD 2
    49: (1, 64, 2, 3, 3, 0, 3, 1, 1, 1, 1, 16),      # = 41 with wait_group 1, classes 16-64
    50: (1, 64, 2, 3, 3, 0, 3, 1, 1, 1, 1, 32),      # = 41 with wait_group 1, classes 32-64
    51: (1, 64, 2, 3, 3, 0, 3, 1, 1, 1, 0, 16),      # = 41, classes 16-64
    52: (2, 32, 2, 3, 3, 0, 3, 1, 1, 1, 0, 32),      # R = 128 (2 m64 tiles per warpgroup), N = 32 only
    53: (2, 32, 2, 3, 3, 0, 3, 1, 1, 1, 0, 16),      # R = 128, classes 16-32
    54: (1, 64, 2, 3, 3, 0, 3, 1, 1, 1, 0, 8, 0, 1),  # = 41 with timeline stamps (dev diagnostic)
    55: (1, 32, 4, 2, 3, 0, 3, 1, 1, 1, 0),          # NMAX 32, KC 256 x 2 stages (4 groups per stage)
    56: (2, 32, 4, 2, 3, 0, 3, 1, 1, 1, 0),          # = 55 with R = 128 (MW 2)
    57: (1, 48, 4, 2, 3, 0, 3, 1, 1, 1, 0),          # = 55 with classes 8, 16, 32, 48 (KC 256 x 2 fits 3 CTAs/SM)
    58: (1, 32, 4, 2, 3, 0, 3, 2, 1, 1, 0),          # = 55 with 2 accumulator sets (shorter wgmma chains)
    59: (2, 32, 4, 2, 3, 0, 3, 1, 1, 1, 0, 8, 0, 1),  # = 56 with timeline stamps (dev diagnostic)
    62: (2, 16, 4, 2, 3, 0, 3, 1, 1, 1, 0),          # = 56 with NMAX 16 (bs16-64 probe)
    67: (2, 32, 4, 2, 3, 0, 3, 1, 1, 1, 0, 8, 3),    # = 56 + ORD 3 (LPT expert order)
    68: (2, 32, 2, 3, 3, 0, 3, 1, 1, 1, 0, 16, 3),   # = 53 + ORD 3
}
# wgmma N classes (a unit of n tokens uses the smallest class >= n; its B rows are padded to it)
WG_NCLS = (8, 16, 32, 48, 64, 128)
# sum-of-squares partials per pair: GEMM2 row blocks x row groups = 4096 / (16*MT) (mma.sync kernel),
# GEMM2 row blocks x 8 warps = 4096 / (16*MW) (wgmma kernel)
SS_SLOTS = max([4096 // (16 * (c[2] >> (c[9] if len(c) > 9 else 0))) for c in CFGS.values()] +
               [4096 // (16 * c[0]) for c in WCFGS.values()])

_CUDA_TEMPLATE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>
#include <map>
#include <mutex>
#include <utility>

#define OKC_DEV __device__ __forceinline__

namespace okc {

constexpr int HD = 4096;      // d_hidden: K of GEMM1, output rows of GEMM2
constexpr int ID = 4096;      // d_expert: K of GEMM2
constexpr int KB = 64;        // k64 blocks per weight row (K = 4096 for both GEMMs)
constexpr int UB = 576;       // bytes per (16-row m-tile, k64 block): 512 B codes + 64 B scales
constexpr int MT13 = 2 * ID / 16;
constexpr int MT2 = HD / 16;

// cnt layout (int32, maxu = size - 5): [0, maxu) per-unit GEMM1 completion counters | maxu: GEMM2
// epilogues done | maxu+1: CTAs exited | maxu+2: error flag of the running call | maxu+3: item queue
// (mma.sync kernel, DYN) or x-gather warps done (wgmma kernel) | maxu+4: last error seen (diagnostic,
// cleared by the host). All but the last are zero between calls.
struct Params {
  const __nv_bfloat16* x; const int* ids; const float* wts;
  const uint8_t* w13; const uint8_t* w2; const float* gs13; const float* gs2;
  const __nv_bfloat16* pnw;
  __nv_bfloat16* inter; float* z; float* ss; int* cnt; __nv_bfloat16* out;
  __nv_bfloat16* xg;   // wgmma kernel: x gathered per unit slot (same per-unit layout as inter)
  int M; int local_start; int local_count; int maxu; int wflags; float eps;
};

OKC_DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// All shared-memory helpers take 32-bit shared-window addresses (computed once per thread).
OKC_DEV void mbar_init(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory");
}
OKC_DEV void mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
OKC_DEV void mbar_arrive(uint32_t b) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared::cta.b64 st, [%0];\n\t}" :: "r"(b) : "memory");
}
OKC_DEV bool mbar_try(uint32_t b, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\n\t"
               "selp.b32 %0, 1, 0, P1;\n\t}" : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  return ok != 0;
}
// Every wait is time-bounded: after ~1 s (or once any CTA has flagged an error) it sets the error
// flag and returns false, so a pipeline fault ends the kernel instead of hanging it. The last CTA
// moves the flag to the diagnostic slot (prepare() reads it); later calls are unaffected.
constexpr long long TIMEOUT_CYCLES = 1ll << 31;
OKC_DEV int ld_relaxed(const int* p) {
  int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
OKC_DEV bool mbar_wait(uint32_t b, uint32_t parity, int* err) {
  if (mbar_try(b, parity)) return true;
  const long long t0 = clock64();
  for (uint32_t n = 1;; ++n) {
    if (mbar_try(b, parity)) return true;
    if ((n & 255) == 0) {     // rare: the common path is a pure try_wait loop
      if (ld_relaxed(err)) return false;
      if (clock64() - t0 > TIMEOUT_CYCLES) { atomicExch(err, 1); return false; }
    }
  }
}
OKC_DEV void tma_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
OKC_DEV void tma_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
OKC_DEV uint64_t policy_evict_first() {
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
OKC_DEV int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
OKC_DEV bool wait_count(const int* c, int target, int* err) {
  if (ld_acquire(c) >= target) return true;
  const long long t0 = clock64();
  for (uint32_t n = 1; ld_acquire(c) < target; ++n) {
    __nanosleep(32);
    if ((n & 63) == 0) {
      if (ld_relaxed(err)) return false;
      if (clock64() - t0 > TIMEOUT_CYCLES) { atomicExch(err, 2); return false; }
    }
  }
  return true;
}
OKC_DEV unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
OKC_DEV void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
OKC_DEV void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
OKC_DEV void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
// Publish this warp's global writes, then count them (see Cfg::FN).
template <int FN>
OKC_DEV void release_add(int* c, const int lane) {
  if constexpr (FN == 0) __threadfence();
  if constexpr (FN == 3) fence_acq_rel_gpu();
  __syncwarp();
  if (lane == 0) {
    if constexpr (FN == 1) fence_acq_rel_gpu();
    atomicAdd(c, 1);
  }
}

OKC_DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
OKC_DEV uint32_t lds32(uint32_t a) {
  uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v;
}
OKC_DEV uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
OKC_DEV void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// E4M3 byte b of the scale word -> bf16x2 {s, s} with s = scale * 2^119 (exact for normal E4M3:
// bf16 bits = (b << 4) + (239 << 7)). Needs sign 0 and exponent >= 1 (prepare() checks).
OKC_DEV uint32_t spair(uint32_t sw, uint32_t b) {
  return __byte_perm(sw, 0u, 0x4040u | (b * 0x0101u)) * 16u + 0x77807780u;
}

// DEC = 1 variant of the decode: the two right shifts as mul.hi and the scale pair's x16 + bias as mad.lo,
// with the constants read from constant memory so ptxas cannot strength-reduce them back to SHF/LEA:
// moves 3 ALU-pipe ops per word to the FMA pipe (LOP3/SHF/PRMT/LEA share the 16-lane ALU pipe).
__constant__ uint32_t okc_kdec[4] = {1u << 26, 1u << 27, 16u, 0x77807780u};
OKC_DEV uint32_t mulhi_u32(uint32_t a, uint32_t b) { uint32_t d; asm("mul.hi.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
OKC_DEV uint32_t madlo_u32(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
template <int DEC>
OKC_DEV uint32_t spair_t(uint32_t sw, uint32_t b) {
  if constexpr (DEC == 1) return madlo_u32(__byte_perm(sw, 0u, 0x4040u | (b * 0x0101u)), okc_kdec[2], okc_kdec[3]);
  else return __byte_perm(sw, 0u, 0x4040u | (b * 0x0101u)) * 16u + 0x77807780u;
}

// One packed word (8 codes) -> the 4 A-fragment registers of one m16n8k16 step, scaled.
// Fields (sign, e1, e0, m) per 16-bit half: A (15,8,7,6) B (12,5,4,3) C (9,2,1,0) D (10,14,13,11).
// (bits & 0x81C081C0) is bf16 e2m1 * 2^-126 (exact, code 0.5 is a bf16 subnormal); times the
// scale pair (scale * 2^119) gives e2m1 * scale * 2^-7 exactly. The epilogue applies 2^7 * gs.
OKC_DEV void decode_word(uint32_t w, uint32_t sg, uint32_t sh, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  const uint32_t fa = w & 0x81C081C0u;
  const uint32_t fb = (w << 3) & 0x81C081C0u;
  const uint32_t fc = (w << 6) & 0x81C081C0u;
  const uint32_t fd = ((w >> 6) & 0x01800180u) | ((w >> 5) & 0x00400040u) | ((w << 5) & 0x80008000u);
  r0 = bmul2(fa, sg);   // row g,   k + 0, 1
  r1 = bmul2(fb, sh);   // row g+8, k + 0, 1
  r2 = bmul2(fc, sg);   // row g,   k + 2, 3
  r3 = bmul2(fd, sh);   // row g+8, k + 2, 3
}
template <int DEC>
OKC_DEV void decode_t(uint32_t w, uint32_t sg, uint32_t sh, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  if constexpr (DEC == 1) {
    const uint32_t fa = w & 0x81C081C0u;
    const uint32_t fb = (w << 3) & 0x81C081C0u;
    const uint32_t fc = (w << 6) & 0x81C081C0u;
    const uint32_t fd = (mulhi_u32(w, okc_kdec[0]) & 0x01800180u) | (mulhi_u32(w, okc_kdec[1]) & 0x00400040u) |
                        ((w << 5) & 0x80008000u);
    r0 = bmul2(fa, sg); r1 = bmul2(fb, sh); r2 = bmul2(fc, sg); r3 = bmul2(fd, sh);
  } else if constexpr (DEC == 2) {
    // weight layout 1 (v4_pack.FIELD_POS_L1): two fields from 32-bit rotations (SHF.L.W), the left shifts
    // stay IMAD.SHL: 5 LOP3 + 2 ALU shifts + 2 IMAD per word (layout 0: 6 + 2 + 3)
    const uint32_t fa = w & 0x81C081C0u;
    const uint32_t fb = (w << 4) & 0x81C081C0u;
    const uint32_t fc = __funnelshift_l(w, w, 10) & 0x81C081C0u;
    const uint32_t fd = ((w << 6) & 0x80C080C0u) | (__funnelshift_l(w, w, 14) & 0x01000100u);
    r0 = bmul2(fa, sg); r1 = bmul2(fb, sh); r2 = bmul2(fc, sg); r3 = bmul2(fd, sh);
  } else {
    decode_word(w, sg, sh, r0, r1, r2, r3);
  }
}

// Item index l within one GEMM (RB row blocks per unit, NU units) -> expert e, unit chunk c, row block rb.
// nbk = 1: expert-major order (expert, row block, chunk). nbk > 1: the row blocks are taken in nbk bands, each band over
// all units (band, expert, row block, chunk), so the CTAs work on hot (compute-heavy, L2 re-reads) and cold (HBM-bound)
// experts at the same time instead of in phases; a hot expert's chunks of one row block stay adjacent (L2 reuse).
OKC_DEV void item_map(int l, const int RB, const int nbk, const int NU, const int* uoff, int& e, int& c, int& rb) {
  int rbb = RB, rb0 = 0;
  if (nbk > 1) {
    rbb = RB / nbk;
    const int b = l / (NU * rbb);
    l -= b * NU * rbb;
    rb0 = b * rbb;
  }
  e = 0;
  while (uoff[e + 1] * rbb <= l) ++e;
  const int nch = uoff[e + 1] - uoff[e];
  const int ll = l - uoff[e] * rbb;
  rb = rb0 + ll / nch;
  c = ll - (ll / nch) * nch;
}

// ORD 3 (LPT): experts in decreasing pair count (stable), expert-major inside: hot experts' GEMM1 finishes first (their
// GEMM2 is ready early) and the queue ends with the cheapest items. One thread; eord[32], puoff[33] in shared memory.
OKC_DEV void lpt_tables(const int* ecnt, const int* uoff, int* eord, int* puoff) {
  for (int i = 0; i < 32; ++i) {
    int j = i;
    while (j > 0 && ecnt[eord[j - 1]] < ecnt[i]) { eord[j] = eord[j - 1]; --j; }
    eord[j] = i;
  }
  puoff[0] = 0;
  for (int r = 0; r < 32; ++r) puoff[r + 1] = puoff[r] + (uoff[eord[r] + 1] - uoff[eord[r]]);
}
OKC_DEV void item_map_lpt(const int l, const int RB, const int* puoff, const int* eord, int& e, int& c, int& rb) {
  int r = 0;
  while (puoff[r + 1] * RB <= l) ++r;
  e = eord[r];
  const int nch = puoff[r + 1] - puoff[r];
  const int ll = l - puoff[r] * RB;
  rb = ll / nch;
  c = ll - rb * nch;
}

template <int WR_, int WK_, int MT_, int NT_, int S_, int KSUB_, int MINB_, int NB_, int DEC_ = 0, int H2_ = 0,
          int DYN_ = 0, int ROT_ = 0, int XM_ = 0, int MODE_ = 0, int RG_ = 0, int FN_ = 0, int ORD_ = 0,
          int PF_ = 0, int TL_ = 0>
struct Cfg {
  // PF = 1: a GEMM2 producer whose unit's GEMM1 is not finished yet prefetches the item's remaining weights into L2
  // (cp.async.bulk.prefetch.L2) before it waits, so the idle wait overlaps that item's HBM reads.
  static constexpr int PF = PF_;
  // TL = 1 (dev diagnostic): globaltimer stamps per CTA / item into the xg workspace (unused by this kernel):
  // u64 [cta][256]: 0 kernel entry, 1 norm phase start, 2 exit, 3 items; 4 + 4 li: take, ready, done, gemm << 16 | unit
  static constexpr int TL = TL_;
  // ORD: item order (item_map bands): 0 = expert-major, 1 = GEMM1 in 8 row-block bands over all units,
  // 2 = GEMM1 and GEMM2 in 8 bands, 3 = expert-major with experts in decreasing pair count (lpt_tables)
  static constexpr int ORD = ORD_;
  static constexpr int NBK1 = (ORD_ == 1 || ORD_ == 2) ? 8 : 1, NBK2 = ORD_ == 2 ? 8 : 1;
  // FN: release of the epilogue's global writes before the completion-counter atomic.
  //   0: every lane fence.proxy.async (GEMM1) + __threadfence (fence.sc.gpu), __syncwarp, lane 0 atomicAdd
  //   1: every lane fence.proxy.async (GEMM1), __syncwarp (orders the lanes' writes before lane 0), lane 0
  //      fence.acq_rel.gpu + atomicAdd (release pattern, one fence per warp)
  //   2: (dev diagnostic only) no fences at all: measures their cost
  //   3: like 0 with fence.acq_rel.gpu instead of fence.sc.gpu in every lane
  static constexpr int FN = FN_;
  // RG = 1: one stage ring (and one producer warp) per row group, so a stage slot couples only the WK warps
  // of its row group instead of all 8 consumer warps (B token rows are copied into every ring).
  static constexpr int RG = RG_;
  // MODE (dev diagnostics only, output is garbage): 1 = free-running (no stage barriers, no dependency waits,
  // no reduction / epilogue / counters: decode and copies run decoupled), 2 = no epilogue (normal pipeline,
  // but no K-group reduction, no epilogue math / stores / fences; only the completion counters).
  static constexpr int MODE = MODE_;
  // XM = 1: consumer warp cw -> (row group cw % WR, K group cw / WR) instead of (cw / WK, cw % WK), so the
  // K-group-0 warps (reduction + epilogue) sit on different SM sub-partitions (warp w runs on SMSP w % 4)
  // instead of piling up on the same ones as the producer warp.
  static constexpr int XM = XM_;
  // ROT = 1: the K group that reduces and runs the epilogue rotates with the item (li % WK), so the epilogue
  // (silu / stores / __threadfence + counter atomics) is spread over all warps instead of serializing on
  // the K group 0 warps, which otherwise gate the stage ring. The reduction still sums the K groups in
  // the fixed order 0..WK-1 (bitwise deterministic).
  static constexpr int ROT = ROT_;
  static constexpr int RSLOT = ROT ? WK_ : WK_ - 1;   // partial slots per row group
  // DYN = 1: items are taken from a global queue (atomicAdd) instead of the static round-robin, so the
  // work balances across SMs whatever the CTA placement (the producer reserves its next item one ahead).
  static constexpr int DYN = DYN_;
  // DEC: 0 = production decode (weight layout 0), 1 = mul.hi/mad.lo variant (slower, unused), 2 = weight layout 1
  // (rotation fields, fewer ALU ops; the host passes the layout-1 packed weights)
  static constexpr int WR = WR_, WK = WK_, MT = MT_, NT = NT_, S = S_, KSUB = KSUB_, MINB = MINB_, DEC = DEC_;
  // H2 = 1: GEMM2 items take half the rows (MT/2 m-tiles per warp) -> twice as many, smaller GEMM2 items
  // (finer load balance when few experts are active, e.g. bs1: 2-3 units over 264 CTAs)
  static constexpr int H2 = H2_;
  static constexpr int MT2 = MT >> H2;
  // NB = NMAX = token rows per unit (and B rows in shared memory). NT = 1 configs may use NB < 8:
  // the MMA's unused token columns then read row 0 again and are discarded.
  static constexpr int NB = NB_;
  static constexpr int NMAX = NB;
  static constexpr int NCW = WR * WK;
  static constexpr int R = WR * MT * 16;          // weight rows per item
  static constexpr int WKS = WK * KSUB;           // k64 blocks per stage
  static constexpr int KC = WKS * 64;             // K per stage
  static constexpr int SPI = 4096 / KC;           // stages per item
  static constexpr int R2 = WR * MT2 * 16;        // weight rows per GEMM2 item
  static constexpr int RB1 = 2 * ID / R, RB2 = HD / R2;
  static constexpr int NSS = RB2 * WR;            // sum-of-squares partials per pair
  static constexpr int MTI = R / 16;
  static constexpr int MTI2 = R2 / 16;
  static constexpr int WBYTES = MTI * WKS * UB;
  static constexpr int WBYTES2 = MTI2 * WKS * UB;
  static constexpr int BSTR = KC * 2 + 64;        // token row stride in shared memory (conflict-free LDS.128)
  static constexpr int BBYTES = NMAX * BSTR;
  static constexpr int STAGE = (WBYTES + BBYTES + 127) / 128 * 128;
  static constexpr int NRING = RG ? WR_ : 1;      // stage rings (= producer warps)
  static constexpr int RWB = RG ? MT_ * WKS * UB : WBYTES;                 // B region offset inside a ring stage
  static constexpr int RSTAGE = RG ? (RWB + BBYTES + 127) / 128 * 128 : STAGE;   // ring stage stride
  static constexpr int REDF = WK > 1 ? 2 * WR * RSLOT * MT * NT * 4 * 32 : 0;
  static constexpr int NTHREADS = (NCW + NRING) * 32;
  // registers per thread for MINB resident CTAs: each of the 4 SM sub-partitions has 16K registers
  // and holds up to ceil(MINB * warps / 4) of the warps, 8-register granularity (matches the
  // measured occupancies: 9 warps x 2 CTAs -> 96, x 3 -> 72, x 4 -> 56; 104 regs -> 1 CTA/SM)
  static constexpr int WARPS_PER_SMSP = (MINB * (NCW + NRING) + 3) / 4;
  static constexpr int MAXREG_RAW = (16384 / (WARPS_PER_SMSP * 32)) / 8 * 8;
  static constexpr int MAXREG = MAXREG_RAW > 255 ? 255 : MAXREG_RAW;
  static constexpr int INFO = 8 + NMAX;
  static constexpr int OFF_RED = NRING * S * RSTAGE;
  static constexpr int OFF_BAR = OFF_RED + REDF * 4;
  static constexpr int OFF_INFO = OFF_BAR + (2 * NRING * S + 8) * 8;
  static constexpr int OFF_TAB = OFF_INFO + NRING * 4 * INFO * 4;
  static constexpr int OFF_IDS = OFF_TAB + (ORD_ == 3 ? 160 : 80) * 4;   // ORD 3: + eord / puoff
  static int smem_bytes(int M) { return OFF_IDS + ((M * 8 + 15) / 16) * 16; }
  static_assert(NCW == 8, "8 consumer warps");
  static_assert(NT >= 1 && NT <= 4, "the consumer stage loop holds the B fragments of up to 4 n-tiles");
  static_assert(NB == 8 * NT || (NT == 1 && NB >= 1 && NB <= 8), "NB < 8*NT only with one n-tile");
  static_assert(NMAX <= 32, "one producer lane per token row");
  static_assert(SPI > S, "reduction-barrier / info-slot reuse needs more stages per item than pipeline stages");
  static_assert(R <= 4096 && 4096 % R == 0, "row block");
  static_assert(MTI <= 32, "one producer lane per m-tile");
  static_assert(NSS % 128 == 0, "norm phase reads the partials as one float4 per lane");
  static_assert(MT2 >= 1 && (MT2 << H2) == MT, "GEMM2 m-tiles per warp");
  static_assert(!(RG_ && DYN_), "rings: every producer walks the same static item sequence");
  static_assert(WR_ <= 8, "row-group reduction barriers");
  static_assert(RB1 % NBK1 == 0 && RB2 % NBK2 == 0, "row-block bands");
};

// The stages of one item for a unit with NA live n-tiles (NA <= NT, no per-MMA guards). The first
// stage's full barrier has already been waited on by the caller.
// DEC = 3 scale path: one PRMT gives two scale bytes {b, 0, b', 0}, one IMAD turns both into bf16 (b << 4) + 0x7780
// (the multiplier / addend come from constant memory so ptxas keeps an IMAD instead of an ALU-pipe LEA), and
// the multiply takes the low or high bf16 of that pair as {s, s} (ptxas folds it into the HMUL2 operand: .H0_H0
// / .H1_H1). Per (m-tile, k64 block): 2 PRMT + 2 IMAD instead of 4 PRMT + 4 LEA.
OKC_DEV uint32_t spair2(uint32_t sw, uint32_t sel) { return madlo_u32(__byte_perm(sw, 0u, sel), okc_kdec[2], okc_kdec[3]); }
OKC_DEV uint32_t bmul2_lo(uint32_t a, uint32_t sp) {
  uint32_t d;
  asm("{\n\t.reg .b16 l, h;\n\t.reg .b32 t;\n\tmov.b32 {l, h}, %2;\n\tmov.b32 t, {l, l};\n\tmul.rn.bf16x2 %0, %1, t;\n\t}"
      : "=r"(d) : "r"(a), "r"(sp));
  return d;
}
OKC_DEV uint32_t bmul2_hi(uint32_t a, uint32_t sp) {
  uint32_t d;
  asm("{\n\t.reg .b16 l, h;\n\t.reg .b32 t;\n\tmov.b32 {l, h}, %2;\n\tmov.b32 t, {h, h};\n\tmul.rn.bf16x2 %0, %1, t;\n\t}"
      : "=r"(d) : "r"(a), "r"(sp));
  return d;
}
// layout-1 decode with the row-g scale in the low and the row-g+8 scale in the high bf16 of sp
OKC_DEV void decode3(uint32_t w, uint32_t sp, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  const uint32_t fa = w & 0x81C081C0u;
  const uint32_t fb = (w << 4) & 0x81C081C0u;
  const uint32_t fc = __funnelshift_l(w, w, 10) & 0x81C081C0u;
  const uint32_t fd = ((w << 6) & 0x80C080C0u) | (__funnelshift_l(w, w, 14) & 0x01000100u);
  r0 = bmul2_lo(fa, sp); r1 = bmul2_hi(fb, sp); r2 = bmul2_lo(fc, sp); r3 = bmul2_hi(fd, sp);
}

template <class C, int NA, int MTA>
OKC_DEV bool consume_item(float (&acc)[C::MT][C::NT][4], const uint32_t sbase, const uint32_t full_a,
                          const uint32_t empty_a, uint32_t& slot, uint32_t& phase, const uint32_t w_off,
                          const uint32_t s_off, const uint32_t b_off, const int lane, int* err) {
  for (int ks = 0; ks < C::SPI; ++ks) {
    if (C::MODE != 1 && ks > 0 && !mbar_wait(full_a + slot * 8, phase, err)) return false;
    const uint32_t st = sbase + slot * C::RSTAGE;
#pragma unroll
    for (int u = 0; u < C::KSUB; ++u) {
      uint32_t bf[NA][8];
#pragma unroll
      for (int nt = 0; nt < NA; ++nt) {
        const uint32_t ba = st + b_off + nt * 8 * C::BSTR + u * 128;
        const uint4 v0 = lds128(ba), v1 = lds128(ba + 64);
        bf[nt][0] = v0.x; bf[nt][1] = v0.y; bf[nt][2] = v0.z; bf[nt][3] = v0.w;
        bf[nt][4] = v1.x; bf[nt][5] = v1.y; bf[nt][6] = v1.z; bf[nt][7] = v1.w;
      }
#pragma unroll
      for (int mt = 0; mt < MTA; ++mt) {
        const uint32_t wa = st + mt * C::WKS * UB + u * UB;
        const uint4 cw4 = lds128(wa + w_off);
        const uint32_t sw = lds32(wa + s_off);
        const uint32_t words[4] = {cw4.x, cw4.y, cw4.z, cw4.w};
        uint32_t sg0, sg1, sh0, sh1;
        if constexpr (C::DEC == 3) {
          sg0 = spair2(sw, 0x4240u);   // {scale(row g), scale(row g+8)} of steps 0, 1
          sg1 = spair2(sw, 0x4341u);   // ... of steps 2, 3
          sh0 = sh1 = 0u;
        } else {
          sg0 = spair_t<C::DEC>(sw, 0); sg1 = spair_t<C::DEC>(sw, 1); sh0 = spair_t<C::DEC>(sw, 2); sh1 = spair_t<C::DEC>(sw, 3);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t a0, a1, a2, a3;
          if constexpr (C::DEC == 3) decode3(words[s], s < 2 ? sg0 : sg1, a0, a1, a2, a3);
          else decode_t<C::DEC>(words[s], s < 2 ? sg0 : sg1, s < 2 ? sh0 : sh1, a0, a1, a2, a3);
#pragma unroll
          for (int nt = 0; nt < NA; ++nt)
            mma16816(acc[mt][nt], a0, a1, a2, a3, bf[nt][(s >> 1) * 4 + (s & 1) * 2],
                     bf[nt][(s >> 1) * 4 + (s & 1) * 2 + 1]);
        }
      }
    }
    __syncwarp();
    if (C::MODE != 1 && lane == 0) mbar_arrive(empty_a + slot * 8);
    if (++slot == C::S) { slot = 0; phase ^= 1; }
  }
  return true;
}

// Dispatch once per item on its live n-tiles: instantiates consume_item<C, 1..NT, MTA>.
template <class C, int MTA, int NA = C::NT>
OKC_DEV bool consume(const int nta, float (&acc)[C::MT][C::NT][4], const uint32_t sbase, const uint32_t full_a,
                     const uint32_t empty_a, uint32_t& slot, uint32_t& phase, const uint32_t w_off,
                     const uint32_t s_off, const uint32_t b_off, const int lane, int* err) {
  if constexpr (NA > 1) {
    if (nta < NA) return consume<C, MTA, NA - 1>(nta, acc, sbase, full_a, empty_a, slot, phase, w_off, s_off, b_off, lane, err);
  }
  return consume_item<C, NA, MTA>(acc, sbase, full_a, empty_a, slot, phase, w_off, s_off, b_off, lane, err);
}

template <class C>
__global__ void __launch_bounds__(C::NTHREADS) __maxnreg__(C::MAXREG) moe_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  float* red = reinterpret_cast<float*>(smem + C::OFF_RED);
  int* info = reinterpret_cast<int*>(smem + C::OFF_INFO);
  int* ecnt = reinterpret_cast<int*>(smem + C::OFF_TAB);     // [32]
  int* uoff = ecnt + 32;                                      // [33]
  uint8_t* ids_s = smem + C::OFF_IDS;
  const uint32_t sbase = smem_u32(smem);
  const uint32_t full_a = sbase + C::OFF_BAR;                 // [NRING][S] mbarriers, 8 B each
  const uint32_t empty_a = full_a + C::NRING * C::S * 8;      // [NRING][S]
  const uint32_t rbar_a = empty_a + C::NRING * C::S * 8;      // [WR] K-group reduction barriers

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int P = p.M * 8;
  int* err = p.cnt + p.maxu + 2;
  unsigned long long* tl = reinterpret_cast<unsigned long long*>(p.xg) + (size_t)blockIdx.x * 256;
  if (C::TL && tid == 0) tl[0] = gtime();

  // ---- prologue: local expert of every pair, histogram, unit offsets (same in every CTA) ----
  if (tid < 32) ecnt[tid] = 0;
  if (tid == 0) {
    for (int s = 0; s < C::NRING * C::S; ++s) { mbar_init(full_a + s * 8, 1); mbar_init(empty_a + s * 8, C::RG ? C::WK : C::NCW); }
    for (int r = 0; r < C::WR; ++r) mbar_init(rbar_a + r * 8, C::WK > 1 ? C::WK - 1 : 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  for (int i = tid; i < P; i += C::NTHREADS) {
    const int e = __ldg(p.ids + i) - p.local_start;
    const bool loc = e >= 0 && e < p.local_count;
    ids_s[i] = loc ? (uint8_t)e : (uint8_t)255;
    if (loc) atomicAdd(&ecnt[e], 1);
  }
  __syncthreads();
  int* eord = uoff + 33;                                      // [32] ORD 3
  int* puoff = eord + 32;                                     // [33]
  if (tid == 0) {
    uoff[0] = 0;
    for (int e = 0; e < 32; ++e) uoff[e + 1] = uoff[e] + (ecnt[e] + C::NMAX - 1) / C::NMAX;
    if constexpr (C::ORD == 3) lpt_tables(ecnt, uoff, eord, puoff);
  }
  __syncthreads();
  const int NU = uoff[32];
  const int NI1 = NU * C::RB1, NI2 = NU * C::RB2, NI = NI1 + NI2;

  if (warp >= C::NCW) {
    // ================================ producer warp(s) ================================
    const int ring = warp - C::NCW;                          // RG: this warp feeds row group `ring`
    const uint32_t full_a = smem_u32(smem) + C::OFF_BAR + ring * C::S * 8;     // shadow: this ring's barriers
    const uint32_t empty_a = full_a + C::NRING * C::S * 8;
    const uint32_t sbase = smem_u32(smem) + ring * C::S * C::RSTAGE;
    int* info = reinterpret_cast<int*>(smem + C::OFF_INFO) + ring * 4 * C::INFO;
    uint32_t slot = 0, phase = 0;
    bool ok = true;
    const uint64_t pol = policy_evict_first();   // weights are read once per call: L2 evict_first
    int* qc = p.cnt + p.maxu + 3;                // DYN: item queue
    int nxt = 0;
    if constexpr (C::DYN != 0) {
      if (lane == 0) nxt = atomicAdd(qc, 1);
      nxt = __shfl_sync(0xffffffffu, nxt, 0);
    }
    for (int li = 0, it0 = blockIdx.x; ok; ++li, it0 += gridDim.x) {
      int it = it0;
      if constexpr (C::DYN != 0) {
        it = nxt;
        if (it < NI) {   // reserve the next item one ahead (the atomic's latency overlaps this item)
          if (lane == 0) nxt = atomicAdd(qc, 1);
          nxt = __shfl_sync(0xffffffffu, nxt, 0);
        }
      }
      if (it >= NI) {
        if constexpr (C::DYN != 0) {
          // no more items: an info slot with gemm = 0, published through the next full barrier (no data)
          if (mbar_wait(empty_a + slot * 8, phase ^ 1, err)) {
            int* inf = info + (li & 3) * C::INFO;
            if (lane == 0) { inf[0] = 0; mbar_arrive(full_a + slot * 8); }
          }
        }
        break;
      }
      const int gemm = it < NI1 ? 1 : 2;
      const int l = gemm == 1 ? it : it - NI1;
      const int RB = gemm == 1 ? C::RB1 : C::RB2;
      const int mti = gemm == 1 ? C::MTI : C::MTI2;
      const int mta = gemm == 1 ? C::MT : C::MT2;      // RG: m-tiles of this ring's row group
      const int ncp = C::RG ? mta : mti;              // weight copies per stage issued by this warp
      int e, c, rb;
      if constexpr (C::ORD == 3) item_map_lpt(l, RB, puoff, eord, e, c, rb);
      else item_map(l, RB, gemm == 1 ? C::NBK1 : C::NBK2, NU, uoff, e, c, rb);
      const int unit = uoff[e] + c;
      if (C::TL && lane == 0 && li < 63) { tl[4 + 4 * li] = gtime(); tl[4 + 4 * li + 1] = 0; tl[4 + 4 * li + 3] = (gemm << 16) | unit; tl[3] = li + 1; }
      const int lo = c * C::NMAX;
      const int hi = min(ecnt[e], lo + C::NMAX);
      const int ntok = hi - lo;
      int* inf = info + (li & 3) * C::INFO;
      int seen = 0;
      for (int base = 0; base < P && seen < hi; base += 32) {
        const int q = base + lane;
        const bool hit = q < P && ids_s[q] == e;
        const unsigned m = __ballot_sync(0xffffffffu, hit);
        const int r = seen + __popc(m & ((1u << lane) - 1u));
        if (hit && r >= lo && r < hi) inf[8 + r - lo] = q;
        seen += __popc(m);
      }
      if (lane == 0) { inf[0] = gemm; inf[1] = e; inf[2] = rb; inf[3] = ntok; inf[4] = unit; }
      __syncwarp();
      // token row of this lane (NMAX <= 32: one row per lane)
      const int row = lane < ntok ? (gemm == 1 ? (inf[8 + lane] >> 3) : inf[8 + lane]) : 0;
      const __nv_bfloat16* bsrc = (gemm == 1 ? p.x : p.inter) + (size_t)row * 4096;
      const uint8_t* wsrc = gemm == 1 ? p.w13 + (size_t)e * MT13 * KB * UB : p.w2 + (size_t)e * MT2 * KB * UB;
      wsrc += (size_t)(rb * mti + (C::RG ? ring * mta : 0) + lane) * KB * UB;     // lane = m-tile (MTI <= 32)
      const uint32_t txb = (C::RG ? mta * C::WKS * UB : (gemm == 1 ? C::WBYTES : C::WBYTES2)) + ntok * C::KC * 2;
      for (int ks = 0; ks < C::SPI; ++ks) {
        const uint32_t fb = full_a + slot * 8;
        // MODE 1: the consumers never sync; the producer re-arms a slot only once its previous copies landed
        if (!mbar_wait((C::MODE == 1 ? full_a : empty_a) + slot * 8, phase ^ 1, err)) { ok = false; break; }
        const uint32_t st = sbase + slot * C::RSTAGE;
        if (lane == 0) mbar_expect_tx(fb, txb);
        __syncwarp();
        if (lane < ncp) tma_g2s_hint(st + lane * C::WKS * UB, wsrc + (size_t)ks * C::WKS * UB, C::WKS * UB, fb, pol);
        if (gemm == 2 && ks == 0) {
          // inter rows of this unit are written by other CTAs' GEMM1 epilogues (generic proxy, then a
          // release via __threadfence + atomicAdd). Lane 0 acquires the unit's counter; bar.warp.sync
          // orders that acquire before every lane's accesses; fence.proxy.async then orders them
          // before this lane's bulk copies (async proxy).
          int good = 1;
          if constexpr (C::PF != 0) {
            int rdy = 0;
            if (lane == 0) rdy = ld_relaxed(p.cnt + unit) >= C::RB1 * C::WR;
            rdy = __shfl_sync(0xffffffffu, rdy, 0);
            if (!rdy && lane < ncp) prefetch_l2(wsrc + (size_t)C::WKS * UB, (uint32_t)((KB - C::WKS) * UB));
          }
          if (lane == 0 && C::MODE != 1) good = wait_count(p.cnt + unit, C::RB1 * C::WR, err) ? 1 : 0;
          __syncwarp();
          good = __shfl_sync(0xffffffffu, good, 0);
          fence_proxy_async();
          if (!good) ok = false;   // still issue the B copies (the barrier expects them); results are discarded
        }
        if (C::TL && ks == 0 && lane == 0 && li < 63) tl[4 + 4 * li + 1] = gtime();
        if (lane < ntok) tma_g2s(st + C::RWB + lane * C::BSTR, bsrc + ks * C::KC, C::KC * 2, fb);
        if (++slot == C::S) { slot = 0; phase ^= 1; }
      }
    }
    if constexpr (C::MODE == 1) {
      // nobody else waits on the copies: drain them before the CTA (and its shared memory) goes away
      for (int k = 0; k < C::S; ++k) mbar_wait(full_a + k * 8, (uint32_t)k < slot ? phase : (phase ^ 1), err);
    }
  } else {
    // ================================ consumer warps ================================
    const int cw = warp, ri = C::XM ? cw % C::WR : cw / C::WK, kj = C::XM ? cw / C::WR : cw % C::WK;
    const int g = lane >> 2, t = lane & 3;
    const int ring = C::RG ? ri : 0;
    const uint32_t full_a = smem_u32(smem) + C::OFF_BAR + ring * C::S * 8;     // shadow: this warp's ring
    const uint32_t empty_a = full_a + C::NRING * C::S * 8;
    const uint32_t sbase = smem_u32(smem) + ring * C::S * C::RSTAGE;
    const int* info = reinterpret_cast<const int*>(smem + C::OFF_INFO) + ring * 4 * C::INFO;
    const int rgo = C::RG ? 0 : ri;   // a ring stage holds only its row group's m-tiles
    // per-thread shared-memory offsets inside a stage (constant over the whole kernel)
    const uint32_t w_off = (uint32_t)((rgo * C::MT * C::WKS + kj * C::KSUB) * UB + lane * 16);
    const uint32_t s_off = (uint32_t)((rgo * C::MT * C::WKS + kj * C::KSUB) * UB + 512 + (2 * g + (t >> 1)) * 4);
    const uint32_t w_off2 = (uint32_t)((rgo * C::MT2 * C::WKS + kj * C::KSUB) * UB + lane * 16);
    const uint32_t s_off2 = (uint32_t)((rgo * C::MT2 * C::WKS + kj * C::KSUB) * UB + 512 + (2 * g + (t >> 1)) * 4);
    const uint32_t b_off = (uint32_t)(C::RWB + (g < C::NB ? g : 0) * C::BSTR + kj * C::KSUB * 128 + t * 16);
    uint32_t slot = 0, phase = 0;
    int li = 0;
    bool ok = true;
    for (int it = blockIdx.x; (C::DYN != 0 || it < NI) && ok; it += gridDim.x, ++li) {
      float acc[C::MT][C::NT][4];
#pragma unroll
      for (int a = 0; a < C::MT; ++a)
#pragma unroll
        for (int b = 0; b < C::NT; ++b)
#pragma unroll
          for (int q = 0; q < 4; ++q) acc[a][b][q] = 0.f;
      const int* inf = info + (li & 3) * C::INFO;
      if (C::MODE != 1 && !mbar_wait(full_a + slot * 8, phase, err)) { ok = false; break; }
      if constexpr (C::DYN != 0) { if (inf[0] == 0) break; }   // the producer ran out of items
      const int ntok = inf[3], nta = (ntok + 7) >> 3;   // the item's live n-tiles (<= NT)
      const int gi = inf[0];
      const int mta = (gi == 2) ? C::MT2 : C::MT;       // m-tiles per warp of this item
      bool cok;
      if constexpr (C::H2 != 0) {
        cok = gi == 2 ? consume<C, C::MT2>(nta, acc, sbase, full_a, empty_a, slot, phase, w_off2, s_off2, b_off, lane, err)
                      : consume<C, C::MT>(nta, acc, sbase, full_a, empty_a, slot, phase, w_off, s_off, b_off, lane, err);
      } else {
        cok = consume<C, C::MT>(nta, acc, sbase, full_a, empty_a, slot, phase, w_off, s_off, b_off, lane, err);
      }
      if (!cok) { ok = false; break; }
      if constexpr (C::MODE == 1) continue;
      if constexpr (C::MODE == 2 || C::MODE == 4) {
        if (kj == (C::ROT ? (li % C::WK) : 0) && lane == 0) atomicAdd(gi == 1 ? p.cnt + inf[4] : p.cnt + p.maxu, 1);
        continue;
      }
      // ---- K-group reduction through shared memory (mbarrier per row group, one phase per item) ----
      const int ke = C::ROT ? (li % C::WK) : 0;   // the K group that reduces and runs this item's epilogue
      if (C::WK > 1) {
        float* rbuf = red + (size_t)((li & 1) * C::WR + ri) * C::RSLOT * C::MT * C::NT * 4 * 32;
        if (kj != ke) {
          float* mine = rbuf + (size_t)(C::ROT ? kj : kj - 1) * C::MT * C::NT * 4 * 32;
#pragma unroll
          for (int a = 0; a < C::MT; ++a)
#pragma unroll
            for (int b = 0; b < C::NT; ++b)
              if (b < nta && a < mta)
#pragma unroll
                for (int q = 0; q < 4; ++q) mine[((a * C::NT + b) * 4 + q) * 32 + lane] = acc[a][b][q];
          __syncwarp();
          if (lane == 0) mbar_arrive(rbar_a + ri * 8);
        } else {
          if (!mbar_wait(rbar_a + ri * 8, li & 1, err)) break;
          if constexpr (C::ROT != 0) {
            // canonical order ((p0 + p1) + p2) + ...: this warp's own partial sits at position kj
#pragma unroll
            for (int a = 0; a < C::MT; ++a)
#pragma unroll
              for (int b = 0; b < C::NT; ++b)
                if (b < nta && a < mta)
#pragma unroll
                  for (int q = 0; q < 4; ++q) {
                    const int ix = ((a * C::NT + b) * 4 + q) * 32 + lane;
                    float v = kj == 0 ? acc[a][b][q] : rbuf[ix];
                    for (int jj = 1; jj < C::WK; ++jj)
                      v += jj == kj ? acc[a][b][q] : rbuf[(size_t)jj * C::MT * C::NT * 4 * 32 + ix];
                    acc[a][b][q] = v;
                  }
          } else {
            for (int jj = 0; jj < C::WK - 1; ++jj) {
              const float* o = rbuf + (size_t)jj * C::MT * C::NT * 4 * 32;
#pragma unroll
              for (int a = 0; a < C::MT; ++a)
#pragma unroll
                for (int b = 0; b < C::NT; ++b)
                  if (b < nta && a < mta)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[a][b][q] += o[((a * C::NT + b) * 4 + q) * 32 + lane];
            }
          }
        }
      }
      if constexpr (C::MODE == 3) {
        if (kj == ke && lane == 0) atomicAdd(gi == 1 ? p.cnt + inf[4] : p.cnt + p.maxu, 1);
        continue;
      }
      if (kj == ke) {
        // ---- epilogue ----
        const int gemm = inf[0], e = inf[1], rbk = inf[2], unit = inf[4];
        const int* pairs = inf + 8;
        if (gemm == 1) {
          const float gate_sc = 128.f * __ldg(p.gs13 + 2 * e);
          const float up_sc = 128.f * __ldg(p.gs13 + 2 * e + 1);
#pragma unroll
          for (int a = 0; a < C::MT; ++a) {
            const int col = 8 * (rbk * C::MTI + ri * C::MT + a) + g;
#pragma unroll
            for (int b = 0; b < C::NT; ++b) {
              if (b < nta) {
                const int n0 = b * 8 + 2 * t;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                  if (n0 + h < ntok) {
                    const float gt = acc[a][b][h] * gate_sc;
                    const float up = acc[a][b][2 + h] * up_sc;
                    const float v = gt / (1.f + __expf(-gt)) * up;
                    p.inter[(size_t)pairs[n0 + h] * ID + col] = __float2bfloat16_rn(v);
                  }
                }
              }
            }
          }
          // release: GEMM2's producers read inter with bulk copies (async proxy) after acquiring the counter
          if constexpr (C::FN != 2) fence_proxy_async();
          release_add<C::FN>(p.cnt + unit, lane);
        } else {
          const float sc = 128.f * __ldg(p.gs2 + e);
          float ssp[C::NT][2];
#pragma unroll
          for (int b = 0; b < C::NT; ++b) { ssp[b][0] = 0.f; ssp[b][1] = 0.f; }
#pragma unroll
          for (int a = 0; a < C::MT2; ++a) {
            const int clo = 16 * (rbk * C::MTI2 + ri * C::MT2 + a) + g, chi = clo + 8;
            const float wlo = sc * (1.f + __bfloat162float(p.pnw[clo]));
            const float whi = sc * (1.f + __bfloat162float(p.pnw[chi]));
#pragma unroll
            for (int b = 0; b < C::NT; ++b) {
              if (b < nta) {
                const int n0 = b * 8 + 2 * t;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                  if (n0 + h < ntok) {
                    const float zl = acc[a][b][h] * wlo, zh = acc[a][b][2 + h] * whi;
                    float* zr = p.z + (size_t)pairs[n0 + h] * HD;
                    zr[clo] = zl; zr[chi] = zh;
                    ssp[b][h] += zl * zl + zh * zh;
                  }
                }
              }
            }
          }
          // one sum-of-squares partial per (pair, row block, row group): plain stores, no atomics,
          // so the norm phase can reduce them in a fixed order (deterministic output)
#pragma unroll
          for (int b = 0; b < C::NT; ++b) {
            if (b < nta) {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                float v = ssp[b][h];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                const int n = b * 8 + 2 * t + h;
                if (g == 0 && n < ntok) p.ss[(size_t)pairs[n] * C::NSS + rbk * C::WR + ri] = v;
              }
            }
          }
          release_add<C::FN>(p.cnt + p.maxu, lane);
        }
      }
      if (C::TL && cw == 0 && lane == 0 && li < 63) tl[4 + 4 * li + 2] = gtime();
    }
    // ---- norm items (token, 512-column chunk): out = sum_k w_k * z_k * rsqrt(mean(z_k^2) + eps) ----
    const int nwg = gridDim.x * C::NCW;
    const int gw = blockIdx.x * C::NCW + cw;
    const int nitems = p.M * 8;
    if (gw < nitems) {
      if (lane == 0 && C::MODE != 1) wait_count(p.cnt + p.maxu, NI2 * C::WR, err);
      __syncwarp();
      if (C::TL && cw == 0 && lane == 0) tl[1] = gtime();
      for (int itn = gw; itn < nitems; itn += nwg) {
        const int tok = itn >> 3, ch = itn & 7;
        float wk = 0.f;
        bool valid = false;
        if (lane < 8) {
          const int e = __ldg(p.ids + tok * 8 + lane) - p.local_start;
          if (e >= 0 && e < p.local_count) { valid = true; wk = __ldg(p.wts + tok * 8 + lane); }
        }
        const unsigned act = __ballot_sync(0xffffffffu, valid);
        const float4* zt = reinterpret_cast<const float4*>(p.z + (size_t)tok * 8 * HD) + ch * 128 + lane;
        float4 a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        unsigned m = act;
        while (m) {
          const int k = __ffs(m) - 1; m &= m - 1;
          // sum of squares of z_k from its NSS partials, in a fixed order (xor butterfly: every lane
          // ends with the same value)
          const float4* sp = reinterpret_cast<const float4*>(p.ss + ((size_t)tok * 8 + k) * C::NSS) + lane;
          float s2 = 0.f;
#pragma unroll
          for (int j = 0; j < C::NSS / 128; ++j) {
            const float4 q = __ldcg(sp + 32 * j);
            s2 += (q.x + q.y) + (q.z + q.w);
          }
          float4 v[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) v[i] = __ldcg(zt + (size_t)k * (HD / 4) + 32 * i);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
          const float cf = __shfl_sync(0xffffffffu, wk, k) * rsqrtf(s2 * (1.f / HD) + p.eps);
#pragma unroll
          for (int i = 0; i < 4; ++i) { a[i].x += cf * v[i].x; a[i].y += cf * v[i].y; a[i].z += cf * v[i].z; a[i].w += cf * v[i].w; }
        }
        __nv_bfloat16* orow = p.out + (size_t)tok * HD + ch * 512;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat162 lo2 = __floats2bfloat162_rn(a[i].x, a[i].y), hi2 = __floats2bfloat162_rn(a[i].z, a[i].w);
          uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&lo2); pk.y = *reinterpret_cast<uint32_t*>(&hi2);
          *reinterpret_cast<uint2*>(orow + (lane + 32 * i) * 4) = pk;
        }
      }
    }
  }
  // ---- exit: the last CTA resets the counters for the next call ----
  if (ld_relaxed(err)) __nanosleep(200000);   // error path only: let in-flight bulk copies land
  __syncthreads();
  if (tid == 0) {
    if (C::TL) tl[2] = gtime();
    __threadfence();
    const int old = atomicAdd(p.cnt + p.maxu + 1, 1);
    if (old == (int)gridDim.x - 1) {
      // every other CTA has finished all its waits and writes
      for (int u = 0; u < NU; ++u) p.cnt[u] = 0;
      p.cnt[p.maxu] = 0;
      p.cnt[p.maxu + 1] = 0;
      p.cnt[p.maxu + 3] = 0;
      const int e = atomicExch(p.cnt + p.maxu + 2, 0);   // a fault affects this call only
      if (e) p.cnt[p.maxu + 4] = e;
      __threadfence();
    }
  }
}

// =====================================================================================================
// wgmma kernel (large batches): hot experts are decoded once per unit of up to NMAX tokens (not per 32).
// Two consumer warpgroups (warps 0-3, 4-7) each own MW m64 tiles of the item's R = 128*MW weight rows and
// run wgmma.mma_async m64nNk16 with A = the decoded fragments in registers (the mma.sync A layout per
// warp) and B = the unit's token rows in shared memory, K-major, no swizzle: per (k64 block, mma step s,
// k8 half c) a [n_pad rows x 16 B] core-matrix column (LBO = n_pad*16 between the two k8 halves, SBO =
// 128 between 8-row groups). The step's 16 k values follow the weights' permuted K order, so x is
// gathered (prologue, all CTAs) and inter is written (GEMM1 epilogue) per unit slot in exactly this
// layout: one bulk copy per stage brings the whole B block.
// =====================================================================================================
OKC_DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
OKC_DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> OKC_DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
OKC_DEV void fence_f(float& x) { asm volatile("" : "+f"(x) :: "memory"); }
OKC_DEV uint64_t wg_pack(uint32_t lo, uint32_t hi) { return ((uint64_t)hi << 32) | lo; }

template <int N> struct WG;
//@WGMMA@

// smallest wgmma N class >= n (n >= 1)
OKC_DEV int wg_cls(int n) { return n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 : n <= 64 ? 64 : 128; }

// element offset of (column col, token row n) inside a unit's B region (n_pad rows), permuted K order:
// col = 64 j + kin, word w = kin/2: step s = 2(w>>4) + ((w>>1)&1), 4-byte slot i = (w>>2)&3, k8 half c = w&1
OKC_DEV uint32_t wg_boff(int col, int n, int npad) {
  const int j = col >> 6, w = (col >> 1) & 31;
  const int s = 2 * (w >> 4) + ((w >> 1) & 1), i = (w >> 2) & 3, c = w & 1;
  return (uint32_t)(((j * 8 + s * 2 + c) * npad + n) * 8 + 2 * i + (col & 1));
}

template <int MW_, int NMAX_, int KSUB_, int S_, int MINB_, int SMR_, int DEC_ = 0, int AS_ = 1, int NWG_ = 2,
          int DYN_ = 0, int WT_ = 1, int CMIN_ = 8, int ORD_ = 0, int TL_ = 0>
struct WCfg {
  static constexpr int TL = TL_;                  // dev timeline stamps (as Cfg::TL; xg is this kernel's B buffer,
                                                  // so the stamps go to the z workspace's tail)
  static constexpr int ORD = ORD_;                // item order, as Cfg::ORD
  static constexpr int NBK1 = (ORD_ == 1 || ORD_ == 2) ? 8 : 1, NBK2 = ORD_ == 2 ? 8 : 1;
  // CMIN: smallest wgmma N class (units are padded to CMIN..NMAX). ptxas gives every instantiated N class its own
  // wgmma A-register block (~16 registers each), so fewer classes leave room for a non-serialized pipeline;
  // padding is nearly free while N/2 clocks of tensor work per warp-word stay below the ~20-clock decode.
  static constexpr int CMIN = CMIN_;
  static __device__ __forceinline__ int cls(int n) {
    const int c = (NMAX_ == 48 && n > 32) ? 48 : wg_cls(n);   // NMAX 48: classes 8, 16, 32, 48
    return c < CMIN ? CMIN : c;
  }
  static constexpr int SLOTX = 32 * CMIN_;        // per-unit B slots <= 2 * pairs + SLOTX
  // DYN = 1: items from a global atomic queue (cnt[maxu - 1]); the producer publishes each item through an info
  // slot in shared memory (gemm 0 = no more items). The launch stays cooperative (the x gather is grid-wide).
  static constexpr int DYN = DYN_;
  // WT: wgmma.wait_group depth after each k64 group (1: the next group's decode overlaps this group's wgmmas
  // in the same warp; 0: wait at once, fewer live A registers, overlap only across warps)
  static constexpr int WT = WT_;
  static constexpr int NWG = NWG_;                // consumer warpgroups (2 or 4)
  static constexpr int MW = MW_, NMAX = NMAX_, KSUB = KSUB_, S = S_, MINB = MINB_, SMR = SMR_, DEC = DEC_;
  // AS = 2 / 4: accumulator set s % AS for mma step s of a k64 block, so the 4 wgmmas of a group form AS
  // independent chains (a group on one accumulator is a chain of 4 wgmma latencies, which dominates at
  // small N); the sets are summed in a fixed order at the end of the item.
  static constexpr int AS = AS_;
  static constexpr int NCW = 4 * NWG;
  static constexpr int NPW = SMR ? 4 : 1;         // producer-side warps (warp NCW issues the copies)
  static constexpr int R = 64 * NWG * MW;         // weight rows per item (NWG warpgroups x MW m64 tiles)
  static constexpr int MTI = R / 16;
  static constexpr int WKS = KSUB;
  static constexpr int KC = 64 * KSUB;
  static constexpr int SPI = 4096 / KC;
  static constexpr int RB1 = 2 * ID / R, RB2 = HD / R;
  static constexpr int NSS = RB2 * NCW;           // sum-of-squares partials per pair
  static constexpr int NACC = NMAX / 2;           // fp32 accumulators per thread per m64 tile (per set)
  static constexpr int WBYTES = MTI * WKS * UB;
  static constexpr int BBYTES = KC * NMAX * 2;
  static constexpr int STAGE = (WBYTES + BBYTES + 127) / 128 * 128;
  static constexpr int NTHREADS = (NCW + NPW) * 32;
  static constexpr int WARPS_PER_SMSP = (MINB * (NCW + NPW) + 3) / 4;
  static constexpr int MAXREG_RAW = (16384 / (WARPS_PER_SMSP * 32)) / 8 * 8;
  static constexpr int MAXREG = MAXREG_RAW > 255 ? 255 : MAXREG_RAW;
  // setmaxnreg budgets (SMR): producer warpgroup 40 (24 at 2 CTAs/SM), consumers get the rest of the CTA's
  // launch allocation (MAXREG per thread; the host checks the compiled kernel really has MAXREG, else
  // setmaxnreg.inc would block forever waiting for registers the CTA does not own)
  static constexpr int PREG = (MINB == 1 && NWG == 2) ? 40 : 24;
  static constexpr int CREG_RAW = ((MAXREG * NTHREADS - 128 * PREG) / (NCW * 32)) / 8 * 8;
  static constexpr int CREG = CREG_RAW > 256 ? 256 : CREG_RAW;
  static constexpr int OFF_BAR = S * STAGE;
  static constexpr int OFF_INF = OFF_BAR + 2 * S * 8;     // DYN: [4][4] item info slots
  static constexpr int OFF_TAB = OFF_INF + 64;
  static constexpr int NTAB = 32 + 3 * 33 + (ORD_ == 3 ? 65 : 0);   // ORD 3: + eord / puoff
  static constexpr int OFF_SP = OFF_TAB + (NTAB * 4 + 15) / 16 * 16;
  static int smem_bytes(int M) {
    const int P = M * 8;
    return OFF_SP + (2 * P + 15) / 16 * 16 + (P + 15) / 16 * 16;
  }
  static __host__ __device__ int off_ids(int P) { return OFF_SP + (2 * P + 15) / 16 * 16; }
  static_assert(NMAX == 8 || NMAX == 16 || NMAX == 32 || NMAX == 48 || NMAX == 64 || NMAX == 128, "NMAX is a wgmma N class");
  static_assert(SPI >= 2, "at least two stages per item");
  static_assert(WBYTES % 128 == 0, "B region 128-byte aligned");
  static_assert(MTI <= 31, "producer lanes 0..MTI-1 copy weights, lane 31 copies B");
  static_assert(NSS % 128 == 0, "norm phase reads the partials as one float4 per lane");
  static_assert(!SMR || (MINB <= 2 && CREG >= MAXREG && CREG <= 256 && 128 * PREG + NCW * 32 * CREG <= MAXREG * NTHREADS),
                "setmaxnreg budget");
  static_assert(AS == 1 || AS == 2 || AS == 4, "accumulator sets");
  static_assert(NWG == 1 || NWG == 2 || NWG == 4, "consumer warpgroups");
  static_assert(WT == 0 || WT == 1, "wait depth");
  static_assert(CMIN == 8 || CMIN == 16 || CMIN == 32 || CMIN == 64 || CMIN == 128, "CMIN is a wgmma N class");
  static_assert(CMIN <= NMAX, "CMIN <= NMAX");
  static_assert(RB1 % NBK1 == 0 && RB2 % NBK2 == 0, "row-block bands");
  static_assert(!DYN || 3 * SPI > S, "info-slot reuse: 4 slots, the producer runs at most S stages ahead");
};

// The stages of one item with wgmma N = the unit's class. The first stage's full barrier has already
// been waited on. acc holds the item's [MW][N/2] fp32 tile on return.
template <class W, int N>
OKC_DEV bool consume_wg(float (&acc)[W::MW][W::AS][W::NACC], const uint32_t sbase, const uint32_t full_a,
                        const uint32_t empty_a, uint32_t& slot, uint32_t& phase, const uint32_t w_off,
                        const uint32_t s_off, const bool dswap, const int lane, int* err) {
  constexpr uint32_t NP16 = N * 16;
  // v5 configurations (DYN) use the descriptor verified on the GPU (check 9e992eb8) as compile-time constants
  const bool dsw = W::DYN == 0 && dswap;
  const uint32_t lbo = dsw ? 128u : NP16, sbo = dsw ? NP16 : 128u;
  const uint32_t dfield = ((lbo >> 4) << 16), dhi = sbo >> 4;
  int pend = -1;
  bool ok = true;
  for (int ks = 0; ks < W::SPI; ++ks) {
    if (ks > 0 && !mbar_wait(full_a + slot * 8, phase, err)) { ok = false; break; }
    const uint32_t st = sbase + slot * W::STAGE;
    const uint32_t dlo = ((st + W::WBYTES) >> 4) | dfield;
    uint4 cw[W::MW];
    uint32_t sw[W::MW];
#pragma unroll
    for (int mw = 0; mw < W::MW; ++mw) {
      cw[mw] = lds128(st + mw * 4 * W::WKS * UB + w_off);
      sw[mw] = lds32(st + mw * 4 * W::WKS * UB + s_off);
    }
#pragma unroll
    for (int u = 0; u < W::KSUB; ++u) {
      uint32_t a[W::MW][4][4];
#pragma unroll
      for (int mw = 0; mw < W::MW; ++mw) {
        if constexpr (W::DEC == 3) {   // layout 1, two scales per PRMT + IMAD (as consume_item)
          const uint32_t sp0 = spair2(sw[mw], 0x4240u), sp1 = spair2(sw[mw], 0x4341u);
          decode3(cw[mw].x, sp0, a[mw][0][0], a[mw][0][1], a[mw][0][2], a[mw][0][3]);
          decode3(cw[mw].y, sp0, a[mw][1][0], a[mw][1][1], a[mw][1][2], a[mw][1][3]);
          decode3(cw[mw].z, sp1, a[mw][2][0], a[mw][2][1], a[mw][2][2], a[mw][2][3]);
          decode3(cw[mw].w, sp1, a[mw][3][0], a[mw][3][1], a[mw][3][2], a[mw][3][3]);
        } else {
          const uint32_t sg0 = spair_t<W::DEC>(sw[mw], 0), sg1 = spair_t<W::DEC>(sw[mw], 1);
          const uint32_t sh0 = spair_t<W::DEC>(sw[mw], 2), sh1 = spair_t<W::DEC>(sw[mw], 3);
          decode_t<W::DEC>(cw[mw].x, sg0, sh0, a[mw][0][0], a[mw][0][1], a[mw][0][2], a[mw][0][3]);
          decode_t<W::DEC>(cw[mw].y, sg0, sh0, a[mw][1][0], a[mw][1][1], a[mw][1][2], a[mw][1][3]);
          decode_t<W::DEC>(cw[mw].z, sg1, sh1, a[mw][2][0], a[mw][2][1], a[mw][2][2], a[mw][2][3]);
          decode_t<W::DEC>(cw[mw].w, sg1, sh1, a[mw][3][0], a[mw][3][1], a[mw][3][2], a[mw][3][3]);
        }
      }
      if (u + 1 < W::KSUB) {   // prefetch the next k64 block's codes and scales (same stage)
#pragma unroll
        for (int mw = 0; mw < W::MW; ++mw) {
          cw[mw] = lds128(st + mw * 4 * W::WKS * UB + (u + 1) * UB + w_off);
          sw[mw] = lds32(st + mw * 4 * W::WKS * UB + (u + 1) * UB + s_off);
        }
      }
      wg_fence();
#pragma unroll
      for (int mw = 0; mw < W::MW; ++mw)
#pragma unroll
        for (int s = 0; s < 4; ++s)
          WG<N>::mma(acc[mw][s % W::AS], a[mw][s][0], a[mw][s][1], a[mw][s][2], a[mw][s][3],
                     wg_pack(dlo + (uint32_t)(((u * 8 + s * 2) * NP16) >> 4), dhi),
                     (ks | u | (s / W::AS)) ? 1 : 0);
      wg_commit();
      wg_wait<W::WT>();
      // every group but the last WT is complete: a stage whose groups are all done is released
      if (pend >= 0) { __syncwarp(); if (lane == 0) mbar_arrive(empty_a + pend * 8); pend = -1; }
    }
    if constexpr (W::WT == 0) { __syncwarp(); if (lane == 0) mbar_arrive(empty_a + slot * 8); }
    else pend = (int)slot;
    if (++slot == W::S) { slot = 0; phase ^= 1; }
  }
  wg_wait<0>();
#pragma unroll
  for (int mw = 0; mw < W::MW; ++mw)
#pragma unroll
    for (int as = 0; as < W::AS; ++as)
#pragma unroll
      for (int q = 0; q < N / 2; ++q) fence_f(acc[mw][as][q]);
  if constexpr (W::AS == 4) {
#pragma unroll
    for (int mw = 0; mw < W::MW; ++mw)
#pragma unroll
      for (int q = 0; q < N / 2; ++q) acc[mw][0][q] = (acc[mw][0][q] + acc[mw][1][q]) + (acc[mw][2][q] + acc[mw][3][q]);
  } else if constexpr (W::AS == 2) {
#pragma unroll
    for (int mw = 0; mw < W::MW; ++mw)
#pragma unroll
      for (int q = 0; q < N / 2; ++q) acc[mw][0][q] += acc[mw][1][q];
  }
  if (pend >= 0) { __syncwarp(); if (lane == 0) mbar_arrive(empty_a + pend * 8); }
  return ok;
}


template <class W>
OKC_DEV bool consume_wg_any(const int npad, float (&acc)[W::MW][W::AS][W::NACC], const uint32_t sbase, const uint32_t full_a,
                            const uint32_t empty_a, uint32_t& slot, uint32_t& phase, const uint32_t w_off,
                            const uint32_t s_off, const bool dswap, const int lane, int* err) {
  // only the classes CMIN..NMAX are instantiated (npad is one of them)
  if constexpr (W::CMIN <= 8) if (npad <= 8) return consume_wg<W, 8>(acc, sbase, full_a, empty_a, slot, phase, w_off, s_off, dswap, lane, err);
  if constexpr (W::CMIN <= 16 && W::NMAX >= 16) if (npad <= 16) return consume_wg<W, 16>(acc, sbase, full_a, empty_a, slot, phase, w_off, s_off, dswap, lane, err);
  if constexpr (W::CMIN <= 32 && W::NMAX >= 32) if (npad <= 32) return consume_wg<W, 32>(acc, sbase, full_a, empty_a, slot, phase, w_off, s_off, dswap, lane, err);
  if constexpr (W::NMAX == 48) return consume_wg<W, 48>(acc, sbase, full_a, empty_a, slot, phase, w_off, s_off, dswap, lane, err);
  if constexpr (W::CMIN <= 64 && W::NMAX >= 64) if (npad <= 64) return consume_wg<W, 64>(acc, sbase, full_a, empty_a, slot, phase, w_off, s_off, dswap, lane, err);
  if constexpr (W::NMAX >= 128) return consume_wg<W, 128>(acc, sbase, full_a, empty_a, slot, phase, w_off, s_off, dswap, lane, err);
  return false;
}


template <class W>
__global__ void __launch_bounds__(W::NTHREADS) __maxnreg__(W::MAXREG) moe_wg_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  int* ecnt = reinterpret_cast<int*>(smem + W::OFF_TAB);   // [32] pairs per local expert
  int* eoff = ecnt + 32;                                     // [33] first sorted position of expert e
  int* uoff = eoff + 33;                                     // [33] first unit of expert e
  int* soffe = uoff + 33;                                    // [33] first B slot of expert e
  int* eord = soffe + 33;                                    // [32] ORD 3
  int* puoff = eord + 32;                                    // [33]
  uint16_t* spair = reinterpret_cast<uint16_t*>(smem + W::OFF_SP);   // [P] pair ids sorted by expert (stable)
  const int P = p.M * 8;
  uint8_t* ids_s = smem + W::off_ids(P);                     // [P] local expert of each pair (255: not local)
  uint16_t* hist = reinterpret_cast<uint16_t*>(smem);        // [chunks][32], prologue only (aliases stage 0)
  int* winf = reinterpret_cast<int*>(smem + W::OFF_INF);    // DYN: [4][4] {gemm, e, c, rb} per item (li & 3)
  const uint32_t sbase = smem_u32(smem);
  const uint32_t full_a = sbase + W::OFF_BAR;
  const uint32_t empty_a = full_a + W::S * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  unsigned long long* tl = reinterpret_cast<unsigned long long*>(p.z + (size_t)P * HD) + (size_t)blockIdx.x * 256;
  if (W::TL && tid == 0) tl[0] = gtime();
  const int nchk = (P + 31) >> 5;
  int* err = p.cnt + p.maxu + 2;
  int* gcnt = p.cnt + p.maxu + 3;
  constexpr int NWARP = W::NCW + W::NPW;

  // ---- prologue (every CTA, deterministic): local experts, histogram, stable sort of the pairs ----
  if (tid < 32) ecnt[tid] = 0;
  if (tid == 0) {
    for (int s = 0; s < W::S; ++s) { mbar_init(full_a + s * 8, 1); mbar_init(empty_a + s * 8, W::NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  for (int i = tid; i < P; i += W::NTHREADS) {
    const int e = __ldg(p.ids + i) - p.local_start;
    const bool loc = e >= 0 && e < p.local_count;
    ids_s[i] = loc ? (uint8_t)e : (uint8_t)255;
    if (loc) atomicAdd(&ecnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    eoff[0] = 0; uoff[0] = 0; soffe[0] = 0;
    for (int e = 0; e < 32; ++e) {
      const int n = ecnt[e];
      const int nch = (n + W::NMAX - 1) / W::NMAX;
      eoff[e + 1] = eoff[e] + n;
      uoff[e + 1] = uoff[e] + nch;
      soffe[e + 1] = soffe[e] + (nch > 0 ? (nch - 1) * W::NMAX + W::cls(n - (nch - 1) * W::NMAX) : 0);
    }
    if constexpr (W::ORD == 3) lpt_tables(ecnt, uoff, eord, puoff);
  }
  for (int c = warp; c < nchk; c += NWARP) {
    const int q = c * 32 + lane;
    const int e = q < P ? ids_s[q] : 255;
    hist[c * 32 + lane] = 0;
    __syncwarp();
    const unsigned m = __match_any_sync(0xffffffffu, e);
    if (e != 255 && lane == __ffs(m) - 1) hist[c * 32 + e] = (uint16_t)__popc(m);
  }
  __syncthreads();
  for (int e = warp; e < 32; e += NWARP) {   // exclusive scan of each expert's counts over the chunks
    int carry = 0;
    for (int c0 = 0; c0 < nchk; c0 += 32) {
      const int c = c0 + lane;
      const int v = c < nchk ? (int)hist[c * 32 + e] : 0;
      int x = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
      if (c < nchk) hist[c * 32 + e] = (uint16_t)(carry + x - v);
      carry += __shfl_sync(0xffffffffu, x, 31);
    }
  }
  __syncthreads();
  for (int c = warp; c < nchk; c += NWARP) {
    const int q = c * 32 + lane;
    const int e = q < P ? ids_s[q] : 255;
    const unsigned m = __match_any_sync(0xffffffffu, e);
    if (e != 255) spair[eoff[e] + hist[c * 32 + e] + __popc(m & ((1u << lane) - 1u))] = (uint16_t)q;
  }
  __syncthreads();
  const int NU = uoff[32];
  const int PL = eoff[32];
  const int NI1 = NU * W::RB1, NI2 = NU * W::RB2, NI = NI1 + NI2;
  const bool dswap = (p.wflags & 1) != 0;

  if (warp >= W::NCW) {
    if constexpr (W::SMR) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(W::PREG));
  }
  if (warp == W::NCW) {
    // ================================ producer warp ================================
    uint32_t slot = 0, phase = 0;
    bool ok = true, gathered = false;
    const uint64_t pol = policy_evict_first();
    int* qc = p.cnt + p.maxu - 1;                // DYN: item queue
    int nxt = 0;
    if constexpr (W::DYN != 0) {
      if (lane == 0) nxt = atomicAdd(qc, 1);
      nxt = __shfl_sync(0xffffffffu, nxt, 0);
    }
    for (int li = 0, it0 = blockIdx.x; ok; ++li, it0 += gridDim.x) {
      int it = it0;
      if constexpr (W::DYN != 0) {
        it = nxt;
        if (it < NI) {   // reserve the next item one ahead (the atomic's latency overlaps this item)
          if (lane == 0) nxt = atomicAdd(qc, 1);
          nxt = __shfl_sync(0xffffffffu, nxt, 0);
        }
      }
      if (it >= NI) {
        if constexpr (W::DYN != 0) {
          // no more items: an info slot with gemm = 0, published through the next full barrier (no data)
          if (mbar_wait(empty_a + slot * 8, phase ^ 1, err)) {
            if (lane == 0) { winf[(li & 3) * 4] = 0; mbar_arrive(full_a + slot * 8); }
          }
        }
        break;
      }
      const int gemm = it < NI1 ? 1 : 2;
      int e, c, rb;
      if constexpr (W::ORD == 3) item_map_lpt(gemm == 1 ? it : it - NI1, gemm == 1 ? W::RB1 : W::RB2, puoff, eord, e, c, rb);
      else item_map(gemm == 1 ? it : it - NI1, gemm == 1 ? W::RB1 : W::RB2, gemm == 1 ? W::NBK1 : W::NBK2, NU, uoff, e, c, rb);
      if (W::DYN != 0 && lane == 0) { int* inf = winf + (li & 3) * 4; inf[0] = gemm; inf[1] = e; inf[2] = c; inf[3] = rb; }
      __syncwarp();
      const int unit = uoff[e] + c;
      if (W::TL && lane == 0 && li < 63) { tl[4 + 4 * li] = gtime(); tl[4 + 4 * li + 1] = 0; tl[4 + 4 * li + 3] = (gemm << 16) | unit; tl[3] = li + 1; }
      const int ntok = min(W::NMAX, ecnt[e] - c * W::NMAX);
      const int npad = W::cls(ntok);
      const uint32_t bbytes = (uint32_t)(W::KC * npad * 2);
      const uint8_t* bsrc = reinterpret_cast<const uint8_t*>(gemm == 1 ? p.xg : p.inter) +
                            (size_t)(soffe[e] + c * W::NMAX) * (HD * 2);
      const uint8_t* wsrc = gemm == 1 ? p.w13 + (size_t)e * MT13 * KB * UB : p.w2 + (size_t)e * MT2 * KB * UB;
      wsrc += (size_t)rb * W::MTI * KB * UB + (size_t)lane * KB * UB;
      const uint32_t txb = W::WBYTES + bbytes;
      for (int ks = 0; ks < W::SPI; ++ks) {
        const uint32_t fb = full_a + slot * 8;
        if (!mbar_wait(empty_a + slot * 8, phase ^ 1, err)) { ok = false; break; }
        const uint32_t st = sbase + slot * W::STAGE;
        if (lane == 0) mbar_expect_tx(fb, txb);
        __syncwarp();
        if (lane < W::MTI) tma_g2s_hint(st + lane * W::WKS * UB, wsrc + (size_t)ks * W::WKS * UB, W::WKS * UB, fb, pol);
        if (ks == 0 && (gemm == 2 || !gathered)) {
          // B rows are written by other CTAs (x gather / GEMM1 epilogues: generic proxy, then a release
          // via __threadfence + atomicAdd); acquire, then order before this warp's bulk copies.
          int good = 1;
          if (lane == 0) good = (gemm == 1 ? wait_count(gcnt, W::NCW * (int)gridDim.x, err)
                                           : wait_count(p.cnt + unit, W::RB1 * W::NCW, err)) ? 1 : 0;
          __syncwarp();
          good = __shfl_sync(0xffffffffu, good, 0);
          fence_proxy_async();
          if (!good) ok = false;   // still issue the B copy (the barrier expects it); results are discarded
          if (gemm == 1) gathered = true;
        }
        if (W::TL && ks == 0 && lane == 0 && li < 63) tl[4 + 4 * li + 1] = gtime();
        if (lane == 31) tma_g2s(st + W::WBYTES, bsrc + (size_t)ks * bbytes, bbytes, fb);
        if (++slot == W::S) { slot = 0; phase ^= 1; }
      }
    }
  } else if (warp < W::NCW) {
    // ================================ consumer warps ================================
    if constexpr (W::SMR) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(W::CREG));
    const int cw = warp, wgi = cw >> 2, v = cw & 3;
    const int g = lane >> 2, t = lane & 3;
    // ---- x gather: every consumer warp of the grid copies (pair, half row) tasks into xg ----
    {
      const int gw = blockIdx.x * W::NCW + cw, nw = gridDim.x * W::NCW;
      for (int task = gw; task < 2 * PL; task += nw) {
        const int pos = task >> 1, j = (task & 1) * 32 + lane;
        const int q = spair[pos];
        const int e = ids_s[q];
        const int r = pos - eoff[e], c = r / W::NMAX, n = r - c * W::NMAX;
        const int npad = W::cls(min(W::NMAX, ecnt[e] - c * W::NMAX));
        const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(q >> 3) * HD + j * 64);
        uint32_t wv[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint4 v4 = __ldg(src + i);
          wv[4 * i] = v4.x; wv[4 * i + 1] = v4.y; wv[4 * i + 2] = v4.z; wv[4 * i + 3] = v4.w;
        }
        uint4* dst = reinterpret_cast<uint4*>(p.xg + (size_t)(soffe[e] + c * W::NMAX) * HD) + (size_t)j * 8 * npad + n;
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int b = 16 * (s >> 1) + 2 * (s & 1) + h;
            dst[(s * 2 + h) * npad] = make_uint4(wv[b], wv[b + 4], wv[b + 8], wv[b + 12]);
          }
      }
      fence_proxy_async();
      __threadfence();
      __syncwarp();
      if (lane == 0) atomicAdd(gcnt, 1);
    }
    const int mt0 = (wgi * W::MW) * 4 + v;   // this warp's m16 tile of m64 tile mw is mt0 + 4*mw
    const uint32_t w_off = (uint32_t)(mt0 * W::WKS * UB + lane * 16);
    const uint32_t s_off = (uint32_t)(mt0 * W::WKS * UB + 512 + (2 * g + (t >> 1)) * 4);
    uint32_t slot = 0, phase = 0;
    bool ok = true;
    float acc[W::MW][W::AS][W::NACC];
    for (int li = 0, it = blockIdx.x; ok; ++li, it += gridDim.x) {
      if (W::DYN == 0 && it >= NI) break;
      if (!mbar_wait(full_a + slot * 8, phase, err)) { ok = false; break; }
      int gemm, e, c, rbk;
      if constexpr (W::DYN != 0) {
        const int* inf = winf + (li & 3) * 4;
        gemm = inf[0];
        if (gemm == 0) break;   // the producer ran out of items
        e = inf[1]; c = inf[2]; rbk = inf[3];
      } else {
        gemm = it < NI1 ? 1 : 2;
        if constexpr (W::ORD == 3) item_map_lpt(gemm == 1 ? it : it - NI1, gemm == 1 ? W::RB1 : W::RB2, puoff, eord, e, c, rbk);
        else item_map(gemm == 1 ? it : it - NI1, gemm == 1 ? W::RB1 : W::RB2, gemm == 1 ? W::NBK1 : W::NBK2, NU, uoff, e, c, rbk);
      }
      const int unit = uoff[e] + c;
      const int ntok = min(W::NMAX, ecnt[e] - c * W::NMAX);
      const int npad = W::cls(ntok);
      if (!consume_wg_any<W>(npad, acc, sbase, full_a, empty_a, slot, phase, w_off, s_off, dswap, lane, err)) { ok = false; break; }
      const int nblk = npad >> 3;
      if (gemm == 1) {
        const float gate_sc = 128.f * __ldg(p.gs13 + 2 * e);
        const float up_sc = 128.f * __ldg(p.gs13 + 2 * e + 1);
        __nv_bfloat16* ib = p.inter + (size_t)(soffe[e] + c * W::NMAX) * HD;
#pragma unroll
        for (int mw = 0; mw < W::MW; ++mw) {
          const int col = 8 * (rbk * W::MTI + mt0 + 4 * mw) + g;
#pragma unroll
          for (int jb = 0; jb < W::NMAX / 8; ++jb) {
            if (jb < nblk) {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const float gt = acc[mw][0][4 * jb + h] * gate_sc;
                const float up = acc[mw][0][4 * jb + 2 + h] * up_sc;
                const float val = gt / (1.f + __expf(-gt)) * up;
                ib[wg_boff(col, 8 * jb + 2 * t + h, npad)] = __float2bfloat16_rn(val);
              }
            }
          }
        }
        // release: GEMM2's producers read inter with bulk copies (async proxy) after acquiring the counter
        fence_proxy_async();
        __threadfence();
        __syncwarp();
        if (lane == 0) atomicAdd(p.cnt + unit, 1);
      } else {
        const float sc = 128.f * __ldg(p.gs2 + e);
        const int pbase = eoff[e] + c * W::NMAX;
        float wlo[W::MW], whi[W::MW];
        int rlo[W::MW];
#pragma unroll
        for (int mw = 0; mw < W::MW; ++mw) {
          rlo[mw] = 16 * (rbk * W::MTI + mt0 + 4 * mw) + g;
          wlo[mw] = sc * (1.f + __bfloat162float(p.pnw[rlo[mw]]));
          whi[mw] = sc * (1.f + __bfloat162float(p.pnw[rlo[mw] + 8]));
        }
#pragma unroll
        for (int jb = 0; jb < W::NMAX / 8; ++jb) {
          if (jb < nblk) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int n = 8 * jb + 2 * t + h;
              const bool live = n < ntok;
              const int pr = live ? (int)spair[pbase + n] : 0;
              float ssv = 0.f;
#pragma unroll
              for (int mw = 0; mw < W::MW; ++mw) {
                const float zl = acc[mw][0][4 * jb + h] * wlo[mw], zh = acc[mw][0][4 * jb + 2 + h] * whi[mw];
                if (live) { float* zr = p.z + (size_t)pr * HD; zr[rlo[mw]] = zl; zr[rlo[mw] + 8] = zh; }
                ssv += zl * zl + zh * zh;
              }
              ssv += __shfl_xor_sync(0xffffffffu, ssv, 4);
              ssv += __shfl_xor_sync(0xffffffffu, ssv, 8);
              ssv += __shfl_xor_sync(0xffffffffu, ssv, 16);
              if (g == 0 && live) p.ss[(size_t)pr * W::NSS + rbk * W::NCW + cw] = ssv;
            }
          }
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) atomicAdd(p.cnt + p.maxu, 1);
      }
      if (W::TL && cw == 0 && lane == 0 && li < 63) tl[4 + 4 * li + 2] = gtime();
    }
    // ---- norm items (token, 512-column chunk): out = sum_k w_k * z_k * rsqrt(mean(z_k^2) + eps) ----
    const int nwg = gridDim.x * W::NCW;
    const int gw = blockIdx.x * W::NCW + cw;
    const int nitems = p.M * 8;
    if (gw < nitems) {
      if (lane == 0) wait_count(p.cnt + p.maxu, NI2 * W::NCW, err);
      __syncwarp();
      if (W::TL && cw == 0 && lane == 0) tl[1] = gtime();
      for (int itn = gw; itn < nitems; itn += nwg) {
        const int tok = itn >> 3, ch = itn & 7;
        float wk = 0.f;
        bool valid = false;
        if (lane < 8) {
          const int e = __ldg(p.ids + tok * 8 + lane) - p.local_start;
          if (e >= 0 && e < p.local_count) { valid = true; wk = __ldg(p.wts + tok * 8 + lane); }
        }
        const unsigned act = __ballot_sync(0xffffffffu, valid);
        const float4* zt = reinterpret_cast<const float4*>(p.z + (size_t)tok * 8 * HD) + ch * 128 + lane;
        float4 a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        unsigned m = act;
        while (m) {
          const int k = __ffs(m) - 1; m &= m - 1;
          const float4* sp = reinterpret_cast<const float4*>(p.ss + ((size_t)tok * 8 + k) * W::NSS) + lane;
          float s2 = 0.f;
#pragma unroll
          for (int j = 0; j < W::NSS / 128; ++j) {
            const float4 q = __ldcg(sp + 32 * j);
            s2 += (q.x + q.y) + (q.z + q.w);
          }
          float4 vv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) vv[i] = __ldcg(zt + (size_t)k * (HD / 4) + 32 * i);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
          const float cf = __shfl_sync(0xffffffffu, wk, k) * rsqrtf(s2 * (1.f / HD) + p.eps);
#pragma unroll
          for (int i = 0; i < 4; ++i) { a[i].x += cf * vv[i].x; a[i].y += cf * vv[i].y; a[i].z += cf * vv[i].z; a[i].w += cf * vv[i].w; }
        }
        __nv_bfloat16* orow = p.out + (size_t)tok * HD + ch * 512;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat162 lo2 = __floats2bfloat162_rn(a[i].x, a[i].y), hi2 = __floats2bfloat162_rn(a[i].z, a[i].w);
          uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&lo2); pk.y = *reinterpret_cast<uint32_t*>(&hi2);
          *reinterpret_cast<uint2*>(orow + (lane + 32 * i) * 4) = pk;
        }
      }
    }
  }
  // ---- exit: the last CTA resets the counters for the next call ----
  if (ld_relaxed(err)) __nanosleep(200000);   // error path only: let in-flight bulk copies land
  __syncthreads();
  if (tid == 0) {
    if (W::TL) tl[2] = gtime();
    __threadfence();
    const int old = atomicAdd(p.cnt + p.maxu + 1, 1);
    if (old == (int)gridDim.x - 1) {
      for (int u = 0; u < NU; ++u) p.cnt[u] = 0;
      if constexpr (W::DYN != 0) p.cnt[p.maxu - 1] = 0;   // item queue (NU < maxu - 1: host check)
      p.cnt[p.maxu] = 0;
      p.cnt[p.maxu + 1] = 0;
      p.cnt[p.maxu + 3] = 0;
      const int e = atomicExch(p.cnt + p.maxu + 2, 0);
      if (e) p.cnt[p.maxu + 4] = e;
      __threadfence();
    }
  }
}

// ---- v2a helper: post-expert norm + weighted sum over Marlin's BF16 expert outputs ----
// y [M*8, H] bf16 (rows of non-local slots are garbage and skipped); one CTA (256 thr) per token.
__global__ void __launch_bounds__(256) norm_y_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ ids,
    const float* __restrict__ wts, const __nv_bfloat16* __restrict__ pnw, __nv_bfloat16* __restrict__ out,
    int local_start, int local_count) {
  __shared__ float red[8];
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c0 = tid * 16;
  float w1[16], acc[16];
  {
    const uint4* wp = reinterpret_cast<const uint4*>(pnw + c0);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 v = __ldg(wp + h);
      const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
      for (int q = 0; q < 8; ++q) w1[h * 8 + q] = 1.f + __bfloat162float(b[q]);
    }
  }
#pragma unroll
  for (int q = 0; q < 16; ++q) acc[q] = 0.f;
  for (int k = 0; k < 8; ++k) {
    const int e = __ldg(ids + tok * 8 + k) - local_start;
    if (e < 0 || e >= local_count) continue;
    const uint4* yp = reinterpret_cast<const uint4*>(y + ((size_t)tok * 8 + k) * HD + c0);
    float zv[16];
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 v = yp[h];
      const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
      for (int q = 0; q < 8; ++q) { zv[h * 8 + q] = __bfloat162float(b[q]) * w1[h * 8 + q]; s += zv[h * 8 + q] * zv[h * 8 + q]; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    __syncthreads();
    if (lane == 0) red[warp] = s;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float cf = __ldg(wts + tok * 8 + k) * rsqrtf(tot * (1.f / HD) + 1e-8f);
#pragma unroll
    for (int q = 0; q < 16; ++q) acc[q] += cf * zv[q];
  }
  uint4 o[2];
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(o);
#pragma unroll
  for (int q = 0; q < 8; ++q) ob[q] = __floats2bfloat162_rn(acc[2 * q], acc[2 * q + 1]);
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)tok * HD + c0);
  op[0] = o[0]; op[1] = o[1];
}

// ------------------------------- host side -------------------------------
template <class C>
struct Launcher {
  // grid = SMs x co-resident CTAs for this dynamic shared-memory size, cached per (device, smem)
  static int grid(int smem) {
    static std::mutex mu;
    static std::map<std::pair<int, int>, int> cache;
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(dev, smem);
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    auto kern = moe_kernel<C>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
    int nsm = 0, occ = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, C::NTHREADS, smem));
    TORCH_CHECK(occ >= 1, "moe_kernel does not fit on an SM (dynamic smem ", smem, " B)");
    return cache[key] = nsm * occ;
  }
  // Correctness needs every CTA co-resident (GEMM2 producers and norm warps wait on counters that
  // other CTAs advance). coop = cooperative launch: the driver guarantees co-residency or refuses
  // the launch. Plain launch = the fallback where cooperative launches are unavailable.
  static void run(const Params& prm, bool coop, cudaStream_t st) {
    const int smem = C::smem_bytes(prm.M);
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(grid(smem));
    lc.blockDim = dim3(C::NTHREADS);
    lc.dynamicSmemBytes = smem;
    lc.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeCooperative;
    attr[0].val.cooperative = 1;
    lc.attrs = attr;
    lc.numAttrs = coop ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, moe_kernel<C>, prm));
  }
};

template <class W>
struct LauncherW {
  static int grid(int smem) {
    static std::mutex mu;
    static std::map<std::pair<int, int>, int> cache;
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(dev, smem);
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    auto kern = moe_wg_kernel<W>;
    if (W::SMR) {   // setmaxnreg.inc blocks forever unless the CTA's allocation covers the new budgets
      cudaFuncAttributes fa;
      C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, kern));
      TORCH_CHECK(fa.numRegs * W::NTHREADS >= 128 * W::PREG + W::NCW * 32 * W::CREG,
                  "moe_wg_kernel: ", fa.numRegs, " registers per thread cannot fund setmaxnreg ", W::PREG, "/", W::CREG);
    }
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
    int nsm = 0, occ = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, W::NTHREADS, smem));
    TORCH_CHECK(occ >= 1, "moe_wg_kernel does not fit on an SM (dynamic smem ", smem, " B)");
    return cache[key] = nsm * occ;
  }
  static void run(const Params& prm, bool coop, cudaStream_t st) {
    const int smem = W::smem_bytes(prm.M);
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(grid(smem));
    lc.blockDim = dim3(W::NTHREADS);
    lc.dynamicSmemBytes = smem;
    lc.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeCooperative;
    attr[0].val.cooperative = 1;
    lc.attrs = attr;
    lc.numAttrs = coop ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, moe_wg_kernel<W>, prm));
  }
};

//@CFGS@

}  // namespace okc

using namespace okc;

void moe_v2(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor w13, torch::Tensor w2,
            torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor inter, torch::Tensor z,
            torch::Tensor ss, torch::Tensor cnt, torch::Tensor out, int64_t local_start, int64_t local_count,
            int64_t cfg, bool coop, torch::Tensor xg, int64_t wflags, double eps) {
  const int64_t M = x.size(0), P = M * 8;
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == HD && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "x: contiguous bf16 [M, 4096]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x must be 16-byte aligned (bulk copies)");
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous() && ids.numel() == P, "topk_ids: contiguous int32 [M, 8]");
  TORCH_CHECK(wts.scalar_type() == at::kFloat && wts.is_contiguous() && wts.numel() == P, "topk_weights: contiguous fp32 [M, 8]");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.dim() == 2 && out.size(0) == M && out.size(1) == HD,
              "out: contiguous bf16 [M, 4096]");
  TORCH_CHECK(pnw.scalar_type() == at::kBFloat16 && pnw.is_contiguous() && pnw.numel() == HD, "post_norm_w: bf16 [4096]");
  TORCH_CHECK(local_count >= 1 && local_count <= 32, "at most 32 local experts");
  TORCH_CHECK(w13.scalar_type() == at::kByte && w13.is_contiguous() && w13.numel() >= local_count * (int64_t)MT13 * KB * UB &&
              w2.scalar_type() == at::kByte && w2.is_contiguous() && w2.numel() >= local_count * (int64_t)MT2 * KB * UB,
              "packed weights: uint8 [local_count, rows/16, 64, 576]");
  TORCH_CHECK(gs13.scalar_type() == at::kFloat && gs13.is_contiguous() && gs13.numel() >= 2 * local_count &&
              gs2.scalar_type() == at::kFloat && gs2.is_contiguous() &&
              gs2.numel() >= local_count, "global scales: w13 fp32 [local_count, 2], w2 fp32 [local_count]");
  TORCH_CHECK(inter.scalar_type() == at::kBFloat16 && inter.is_contiguous() && inter.numel() >= P * ID &&
              z.scalar_type() == at::kFloat && z.is_contiguous() && z.numel() >= P * HD &&
              ss.scalar_type() == at::kFloat && ss.is_contiguous() && cnt.scalar_type() == at::kInt && cnt.is_contiguous(),
              "workspace dtypes / sizes");
  Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.wts = wts.data_ptr<float>();
  p.w13 = w13.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.pnw = reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr());
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.z = z.data_ptr<float>();
  p.ss = ss.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.M = (int)M;
  p.local_start = (int)local_start;
  p.local_count = (int)local_count;
  p.xg = reinterpret_cast<__nv_bfloat16*>(xg.data_ptr());
  p.wflags = (int)wflags;
  p.eps = (float)eps;
  TORCH_CHECK(eps > 0.0 && eps < 1.0, "invalid post-expert norm epsilon");
  TORCH_CHECK(xg.scalar_type() == at::kBFloat16 && xg.is_contiguous(), "xg: contiguous bf16");
  if (M == 0) return;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch (cfg) {
#define OKC_RUN(ID_, C_) case ID_: \
      p.maxu = (int)cnt.size(0) - 5; \
      TORCH_CHECK(p.maxu >= 32 + P, "counter buffer too small"); \
      TORCH_CHECK(ss.numel() >= P * C_::NSS, "sum-of-squares buffer too small"); \
      Launcher<C_>::run(p, coop, st); break;
    OKC_CFGS(OKC_RUN)
#undef OKC_RUN
#define OKC_RUNW(ID_, W_) case ID_: \
      p.maxu = (int)cnt.size(0) - 5; \
      TORCH_CHECK(p.maxu >= 32 + P, "counter buffer too small"); \
      TORCH_CHECK(ss.numel() >= P * W_::NSS, "sum-of-squares buffer too small"); \
      TORCH_CHECK(xg.numel() >= (2 * P + W_::SLOTX) * (int64_t)HD && inter.numel() >= (2 * P + W_::SLOTX) * (int64_t)ID, \
                  "per-unit B workspaces too small"); \
      TORCH_CHECK(P <= 65535, "wgmma kernel: at most 8191 tokens"); \
      LauncherW<W_>::run(p, coop, st); break;
    OKC_WCFGS(OKC_RUNW)
#undef OKC_RUNW
    default: TORCH_CHECK(false, "bad cfg ", cfg);
  }
}

void norm_y(torch::Tensor y, torch::Tensor ids, torch::Tensor wts, torch::Tensor pnw, torch::Tensor out,
            int64_t local_start, int64_t local_count) {
  const int M = (int)out.size(0);
  if (M == 0) return;
  norm_y_kernel<<<M, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), ids.data_ptr<int>(), wts.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      (int)local_start, (int)local_count);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
void moe_v2(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor w13, torch::Tensor w2,
            torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor inter, torch::Tensor z,
            torch::Tensor ss, torch::Tensor cnt, torch::Tensor out, int64_t local_start, int64_t local_count,
            int64_t cfg, bool coop, torch::Tensor xg, int64_t wflags, double eps);
void norm_y(torch::Tensor y, torch::Tensor ids, torch::Tensor wts, torch::Tensor pnw, torch::Tensor out,
            int64_t local_start, int64_t local_count);
"""

FUNCTIONS = ["moe_v2", "norm_y"]

def _wgmma_src(n):
    na = n // 2
    d = ", ".join(f"%{i}" for i in range(na))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(na))
    return (f"template <> struct WG<{n}> {{\n"
            f"  static OKC_DEV void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int sc) {{\n"
            f'    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 5}, 0;\\n"\n'
            f'      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{d}}}, {{%{na}, %{na + 1}, %{na + 2}, %{na + 3}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f"      : {outs}\n"
            f'      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(sc));\n'
            f"  }}\n}};")


CUDA_SRC = _CUDA_TEMPLATE.replace(
    "//@WGMMA@", "\n".join(_wgmma_src(n) for n in WG_NCLS)).replace(
    "//@CFGS@",
    "\n".join(f"using C{i} = Cfg<{', '.join(map(str, c))}>;" for i, c in sorted(CFGS.items())) +
    "\n#define OKC_CFGS(X) " + " ".join(f"X({i}, C{i})" for i in sorted(CFGS)) + "\n" +
    "\n".join(f"using W{i} = WCfg<{', '.join(map(str, c))}>;" for i, c in sorted(WCFGS.items())) +
    "\n#define OKC_WCFGS(X) " + " ".join(f"X({i}, W{i})" for i in sorted(WCFGS)))
