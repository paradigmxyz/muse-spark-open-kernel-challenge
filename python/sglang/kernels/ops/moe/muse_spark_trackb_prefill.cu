
// pf_moe.cu: grouped persistent GEMM for the prefill MoE on Hopper wgmma in RS mode (weights = A, in registers).
//
// A launch is one GEMM over a device-built tile table (pf_plan): a tile is one expert's run of up to N token rows
// (N = 256, 128 or 64) in the expert-sorted order; a unit is one tile x 128 weight rows (one M-tile) x the whole
// K = 4096, so tile t owns units [t * M-tiles, (t + 1) * M-tiles) and the M-tiles of a tile run back to back.
// CTA = 384 threads. Warpgroup 0 is the producer: one lane issues, per k-block of 64, a TMA 2D load of the token
// tile (B, 128B swizzle) and bulk copies of the k-block's A data into one of S stages. Warpgroups 1 and 2 own
// weight rows 0-63 and 64-127: per k-block they build their A fragments in registers and run four wgmma m64nNk16.
// A = NVFP4 read straight from Track B's resident bank (work/muse_moe_w4a16/trackb, `_repack_bank`; the serving
// shim's TrackBBank): unit (tile of 256 rows, kc of 256 k) = codes [c][warp][m16][lane][4 words] (32 KB), then
// scales [warp][lane][c][m16][row half] (4 KB). An M-tile i is half i % 2 of tile i / 2; its k-block kb codes are
// the contiguous 4 KB at c * 8192 + (i % 2) * 4096 (c = kb % 4), already in this kernel's thread order, and the
// scales of all four k-blocks of a kc are the contiguous 2 KB at 32768 + (i % 2) * 2048: loaded once per 4 k-blocks
// (16 B per thread, kept in registers). Decoded in registers by dequant_word (4.5 bits/weight, lossless).
// K order: within every 64-k block, logical k 16j + (2t, 2t+1, 2t+8, 2t+9) (wgmma step j, lane t) is physical
// k 16t + 4j + (0, 1, 2, 3), so each lane's four steps share one block scale (Track B's layout). The token rows
// (B) are stored in the same logical order: the expert-sorted activations by the gather (k_gather permutes x's
// natural order while copying), GEMM1's output (GEMM2's B) by its epilogue below.
// EPI_SILU (GEMM1): unit rows interleave gate/up in blocks of 8, so a thread holds gate and up of the same
// intermediate column; out = silu_and_mul(bf16(acc) * gsb) with Marlin's roundings.
// EPI_PLAIN (GEMM2): out[row_map[row]] = bf16(acc) * gsb (each route back to its top-k slot).
// Every wait is bounded by PF_TIMEOUT_NS of %globaltimer and sets *err; no CTA ever waits on another CTA.
#include <cstdint>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define PF_TIMEOUT_NS 50000000ull

namespace pf {

constexpr int kThreads = 384;
constexpr int kK = 4096;
constexpr int kBK = 64;
constexpr int kKB = kK / kBK;
constexpr int kLocal = 32;     // local experts per GPU (EP8)
// Stamps per CTA: gt start, gt end wg1, full-wait clk wg1, wg2, empty-wait clk, epilogue clk, gt end wg2, and wg1's
// clock span (the waits' denominator: no clock-rate assumption).
constexpr int kStampInts = 8;
constexpr int kProducerRegs = 40;
constexpr uint32_t kEpiWgBytes = 8192;  // each consumer warpgroup's epilogue staging (shared memory)
constexpr int kConsumerRegs = 232;

enum Epi { EPI_SILU = 0, EPI_PLAIN = 1 };
enum Err { E_FULL = 1, E_EMPTY = 2, E_CLASS = 4 };  // E_CLASS: a tile wider than the launch's stages
enum ASrc { A_FP4 = 1 };  // the BF16 A path of the step-1/2 labs lives in their frozen copies only

// The tile classes a launch with stages for NB rows runs: N <= NB, and N >= 64 for NB = 256 (each class costs a
// mainloop + epilogue instantiation; the 32-row class is for the small-T launches).
__host__ __device__ constexpr bool class_ok(int n, int nb) { return n <= nb && n >= (nb >= 256 ? 64 : 32); }

// S stages of B for tiles of up to NB token rows (NB x 128 B) + A. Small NB = small stages = more of them in flight:
// the small-T tiles are latency-bound on the weights' HBM reads, not compute-bound.
template <int AM, int S, int NB>
struct Cfg {
  static_assert(AM == A_FP4, "NVFP4 A only");
  static constexpr uint32_t kCodeBytes = 4096;   // one k-block of the M-tile's codes: [wg][w][lane][4 words]
  static constexpr uint32_t kScaleBytes = 2048;  // four k-blocks of its scales: [warp][lane][c][m16][half]
  static constexpr uint32_t kBBytes = NB * kBK * 2;
  static constexpr uint32_t kStageBytes = (kBBytes + kCodeBytes + kScaleBytes + 1023) / 1024 * 1024;  // B 1 KB aligned
  static constexpr uint32_t kEpiOff = S * kStageBytes + 16 * S;  // after the stages and their barriers
  static constexpr uint32_t kSmemBytes = kEpiOff + 2 * kEpiWgBytes + 1024;
  static_assert(kSmemBytes <= 232448, "over the 227 KB dynamic shared memory opt-in");
};
constexpr uint32_t kTbUnit = 36864;  // Track B unit: 256 rows x 256 k, codes (32 KB) + scales (4 KB)
constexpr int kTbKc = kK / 256;      // units per 256-row tile

struct Params {
  CUtensorMap mapB[4];          // B [rows, kK] bf16, box {kBK, 256 >> c} (MC = 2: half of it), 128B swizzle
  const uint8_t* wpack;         // Track B bank: [experts][rows / 256][kTbKc][kTbUnit] (M-tile i = half i % 2 of tile i / 2)
  const int4* tiles;            // [n_tiles] row0, rows, expert, ncls (N = 256 >> ncls)
  const int* n_tiles;           // device count, written by pf_plan
  const int* row_map;           // EPI_PLAIN: the output row of each B row (the route's top-k slot)
  const __nv_bfloat16* gsb;     // [experts] bf16(global scale) * 256
  __nv_bfloat16* out;           // [rows][kK]
  unsigned long long* stamps;   // [gridDim.x][kStampInts] or null
  int* err;
  int epi;
  int swz;                      // unit order: 1 = tile-major, G > 1 = groups of G tiles, M-tile-major inside
};

struct Unit { int row0, rows, mblock, ncls, expert, col0; };

// GEMM1: 64 M-tiles of 128 interleaved gate/up rows (64 inter columns each); GEMM2: 32 M-tiles of 128 output columns.
__device__ __forceinline__ int m_tiles(int epi) { return epi == 0 ? 64 : 32; }
// Unit u -> (tile, M-tile). swz = 1: tile-major, a tile's M-tiles back to back (its B rows stay hot in L2).
// swz = G > 1: groups of G consecutive tiles (hot-first, so mostly one expert's), M-tile-major inside a group: an
// M-tile's weights are read from HBM once per group rather than once per tile (small-T launches are bound by them).
__device__ __forceinline__ int2 unit_coords(const Params& p, int u, int n_tiles) {
  const int nm = m_tiles(p.epi);
  if (p.swz <= 1) {
    const int t = u / nm;
    return make_int2(t, u - t * nm);
  }
  const int base = u / (p.swz * nm) * p.swz;
  const int gs = min(p.swz, n_tiles - base);
  const int w = u - base * nm, m = w / gs;
  return make_int2(base + (w - m * gs), m);
}
// The next unit's tile entry and M-tile: the CTA loads them while the current unit runs (the load's latency was on
// the consumers' critical path between two units).
struct NextUnit { int4 t; int m; };
__device__ __forceinline__ NextUnit next_unit(const Params& p, int u, int n_tiles) {
  if (u >= n_tiles * m_tiles(p.epi)) return NextUnit{make_int4(0, 0, 0, 0), 0};
  const int2 c = unit_coords(p, u, n_tiles);
  return NextUnit{__ldg(p.tiles + c.x), c.y};
}
__device__ __forceinline__ Unit unit_of(const Params& p, const NextUnit& n) {
  const int nm = m_tiles(p.epi), i = n.m;
  return Unit{n.t.x, n.t.y, n.t.z * nm + i, n.t.w, n.t.z, i * (p.epi == 0 ? 64 : 128)};
}

__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ bool aborted(const int* err) { return *(volatile const int*)err != 0; }

__device__ __forceinline__ void mb_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool mb_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
// False on timeout (sets `code`) or once another thread has failed. Inlined: a call inside a setmaxnreg region
// fails ptxas register allocation.
__device__ __forceinline__ bool mb_wait_slow(uint32_t bar, uint32_t parity, int* err, int code) {
  const uint64_t t0 = gtimer();
  for (uint32_t it = 1;; ++it) {
    if (mb_try(bar, parity)) return true;
    if ((it & 7) == 0) {
      if (aborted(err)) return false;
      if (gtimer() - t0 > PF_TIMEOUT_NS) { atomicOr(err, code); return false; }
    }
  }
}
__device__ __forceinline__ bool mb_wait(uint32_t bar, uint32_t parity, int* err, int code) {
  return mb_try(bar, parity) || mb_wait_slow(bar, parity, err, code);
}

__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
// The same box into both CTAs of the cluster, at dst and with complete_tx on bar in each (CTA-relative offsets).
__device__ __forceinline__ void tma_load_2d_mc2(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               " [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar), "h"((uint16_t)3)
               : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
// The peer CTA's address of a local shared-memory location (shared::cluster window).
__device__ __forceinline__ uint32_t peer_addr(uint32_t a, uint32_t peer) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(peer));
  return r;
}
// CUTLASS's ClusterBarrier::arrive form (default .release.cta): a bare remote arrive. With .release.cluster ptxas puts
// MEMBAR.ALL.GPU before every one, which would wait on the epilogue's outstanding stores. The stage's smem reads
// are complete here (wgmma.wait_group), so nothing needs ordering at cluster scope.
__device__ __forceinline__ void mb_arrive_peer(uint32_t cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(cluster_addr) : "memory");
}
// Every non-exited thread of the cluster (both CTAs) arrives, then waits: CTA-wide and cluster-wide sync in one.
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// Pins a register's value at this point of the instruction stream (accumulators after wgmma.wait_group).
__device__ __forceinline__ void fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }

// K-major operand in a 128B-swizzled TMA tile (rows of 128 B, 8-row groups 1024 B apart, 1024 B aligned base).
// LBO is unused for swizzled K-major layouts; one k16 step advances the start address by 32 B (+2 here).
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

// Generated by tools/gen_wgmma.py. Do not edit.
// D[64 x N] (+)= A[64 x 16] (4 bf16x2 regs per thread, m16n8k16 A layout per warp) x B[16 x N] (K-major smem descriptor).
// Every N uses the first N/2 registers of one float[128], so all tile classes share one accumulator set.
template <int N> struct Wgmma;
template <> struct Wgmma<256> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, uint32_t scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %132, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, "
            "%10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, "
            "%28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, "
            "%46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
            "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, "
            "%82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, "
            "%100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, "
            "%115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, "
        "{%128, %129, %130, %131}, %133, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), 
            "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), 
            "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), 
            "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), 
            "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), 
            "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), 
            "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), 
            "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), 
            "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), 
            "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), 
            "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), 
            "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), 
            "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), 
            "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), 
            "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), 
            "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), 
            "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), 
            "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), 
            "+f"(d[127])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc));
  }
};
template <> struct Wgmma<128> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, uint32_t scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %68, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
        "{%64, %65, %66, %67}, %69, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), 
            "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), 
            "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), 
            "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), 
            "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), 
            "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), 
            "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), 
            "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), 
            "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc));
  }
};
template <> struct Wgmma<64> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, uint32_t scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %36, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %37, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), 
            "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), 
            "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), 
            "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), 
            "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc));
  }
};
template <> struct Wgmma<32> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, uint32_t scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %20, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
        "{%16, %17, %18, %19}, %21, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc));
  }
};

// ---- NVFP4 -> bf16 A fragments ----
// dequant_word: lee101's L14 E2M1 decode (refs/lee101_openkernels, muse_moe_w4a16 v14, Apache-2.0) as Track B
// adapted it (work/muse_moe_w4a16/trackb/cuda/tb_moe_s2.cu, rotates written as shifts). Each pair is e2m1 * 2^-126 in
// bf16; times the scale pair (E4M3 * 2^118) it is e2m1 * scale * 2^-8, exact in bf16. f[0], f[2] are row g (low
// scale half), f[1], f[3] row g + 8 (high half): the m16n8k16 A fragment of one wgmma step.
__device__ __forceinline__ __nv_bfloat162 u2b(uint32_t u) {
  __nv_bfloat162 r;
  memcpy(&r, &u, 4);
  return r;
}
__device__ __forceinline__ uint32_t b2u(__nv_bfloat162 r) {
  uint32_t u;
  memcpy(&u, &r, 4);
  return u;
}
// The bank's words are stored through a GF(2) inverse (muse_spark_trackb.py _XDEC_COL): these four views masked by
// MS give L14's pairs bit for bit, 8 integer ops per word; same as muse_spark_trackb.cu dequant_word.
__device__ __forceinline__ void dequant_word(uint32_t q, uint32_t s2, uint32_t (&f)[4]) {
  constexpr uint32_t MS = 0x81C081C0u, SS = 0x80008000u;
  const __nv_bfloat162 slo = __low2bfloat162(u2b(s2)), shi = __high2bfloat162(u2b(s2)), nz = u2b(SS);
  f[0] = b2u(__hfma2(u2b(q & MS), slo, nz));
  f[1] = b2u(__hfma2(u2b((q << 4) & MS), shi, nz));
  f[2] = b2u(__hfma2(u2b(__funnelshift_l(q, q, 10) & MS), slo, nz));
  f[3] = b2u(__hfma2(u2b(((q >> 2) ^ (q << 6)) & MS), shi, nz));
}
// Two E4M3 bytes (rows g, g + 8; byte 0, 1) -> bf16x2 of scale * 2^118: the byte lands in bf16 bits 10:4 and the
// exponent gains 238. Exact for every normal E4M3 (the repack reports subnormal/NaN scales).
__device__ __forceinline__ uint32_t scale_pair(uint32_t w) { return __byte_perm(w, 0u, 0x4140u) * 16u + 0x77007700u; }

// A consumer warp frees a stage: on its own CTA's empty barrier and, under B multicast, on the peer's too (the
// peer's producer writes half of this stage's B).
template <int MC>
__device__ __forceinline__ void release(uint32_t bar, uint32_t peer_bar) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0) mb_arrive(bar);
  if constexpr (MC == 2) {
    if ((threadIdx.x & 31) == 1) mb_arrive_peer(peer_bar);
  }
}

// bf16(a) * gs, bf16(b) * gs (Marlin's roundings), two per instruction.
__device__ __forceinline__ __nv_bfloat162 scaled2(float a, float b, __nv_bfloat162 gs2) {
  return __hmul2(__floats2bfloat162_rn(a, b), gs2);
}
// x / (1 + e^-x) on the MUFU, with no range fix-ups: a few fp32 ulps, far below the bf16 rounding of the result.
// The IEEE expf and division were 3/4 of the SiLU epilogue's ~55 instructions per output, __expf / __fdividef
// still 21 with a branch each. x < -88 gives -0 (e^-x = inf, rcp(inf) = 0).
__device__ __forceinline__ float silu(float x) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return x * r;
}

// Epilogues: each consumer warpgroup stages its output in its own kEpiWgBytes of shared memory (named barrier
// 1 + cw, the producer never takes part), then stores whole 128 B lines (GEMM2) or 8 B of every 16 B (GEMM1, whose
// other 8 B are the other warpgroup's columns). Stored straight from the wgmma D layout, a warp's 2 B stores hit 4
// lines per instruction: GEMM2's epilogue took 20% of its span at T=16384. Output rows are kK bf16.
__device__ __forceinline__ void wg_sync(int cw) { asm volatile("bar.sync %0, 128;" :: "r"(cw + 1) : "memory"); }
__device__ __forceinline__ void sts16(uint32_t a, __nv_bfloat16 v) {
  asm volatile("st.shared.b16 [%0], %1;" :: "r"(a), "h"(__bfloat16_as_ushort(v)) : "memory");
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
// Explicit vector stores: through a uint4* cast of a bf16 pointer, nvcc split the 16 B store into four.
__device__ __forceinline__ void stg128(void* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void stg64(void* p, uint2 v) {
  asm volatile("st.global.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

// GEMM2 (EPI_PLAIN): chunks of 64 tokens x the warpgroup's 64 output columns, 128 B per token with its 16 B units
// XOR-swizzled by token & 7 (conflict-free both ways). Token n goes to output row row_map[row0 + n]; the chunk's
// row indices load before its smem writes, so their latency hides behind them.
template <int N>
__device__ __forceinline__ void epi_plain(const Params& p, const Unit& U, float (&acc)[128], int cw, int tid,
                                          uint32_t stg, __nv_bfloat162 gs2) {
  const int w = tid >> 5, g = (tid >> 2) & 7, t = tid & 3, rr = tid >> 3, q = tid & 7;
  __nv_bfloat16* out = p.out + U.col0 + 64 * cw + 8 * q;
#pragma unroll
  for (int c = 0; c < (N + 63) / 64; ++c) {
    int dst[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int n = 64 * c + rr + 16 * s;
      dst[s] = n < U.rows ? __ldg(p.row_map + U.row0 + n) : -1;
    }
#pragma unroll
    for (int i = 8 * c; i < 8 * c + 8 && i < N / 8; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) {  // features 16 w + g and + 8 of token r
        const __nv_bfloat162 v = scaled2(acc[4 * i + j], acc[4 * i + 2 + j], gs2);
        const int r = 8 * (i - 8 * c) + 2 * t + j;
        sts16(stg + r * 128 + (((2 * w) ^ (r & 7)) << 4) + 2 * g, __low2bfloat16(v));
        sts16(stg + r * 128 + (((2 * w + 1) ^ (r & 7)) << 4) + 2 * g, __high2bfloat16(v));
      }
    wg_sync(cw);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int r = rr + 16 * s;
      if (dst[s] >= 0) stg128(out + (size_t)dst[s] * kK, lds128(stg + r * 128 + ((q ^ (r & 7)) << 4)));
    }
    wg_sync(cw);
  }
}

// GEMM1 (EPI_SILU): chunks of 128 tokens x the warpgroup's 32 intermediate columns. Intermediate column 8b + g of
// the unit's 64 (b = 4 cw + w) is physical k 16(b>>1) + 4j + 2h + e of GEMM2's 64-k block, stored at its logical
// position 16j + 8h + 2(b>>1) + e (j = 2(b&1) + (g>>2), h = (g&3)>>1, e = g&1) = 8 pq + 4 cw + pc with piece
// pq = 4 (w & 1) + g / 2 and pc = 2 (w >> 1) + (g & 1). A token's 64 B = 8 pieces of 8 B, XOR-swizzled by token & 6
// (2-way conflicts on the 2 B writes, the fewest 64 B rows allow; none on the 8 B reads).
template <int N>
__device__ __forceinline__ void epi_silu(const Params& p, const Unit& U, float (&acc)[128], int cw, int tid,
                                         uint32_t stg, __nv_bfloat162 gs2) {
  const int w = tid >> 5, g = (tid >> 2) & 7, t = tid & 3, rr = tid >> 3, q = tid & 7;
  const int pq = 4 * (w & 1) + (g >> 1), pb = 2 * (2 * (w >> 1) + (g & 1));
  __nv_bfloat16* out = p.out + (size_t)U.row0 * kK + U.col0 + 8 * q + 4 * cw;
#pragma unroll
  for (int c = 0; c < (N + 127) / 128; ++c) {
#pragma unroll
    for (int i = 16 * c; i < 16 * c + 16 && i < N / 8; ++i) {
      const float2 gv = __bfloat1622float2(scaled2(acc[4 * i], acc[4 * i + 1], gs2));
      const float2 uv = __bfloat1622float2(scaled2(acc[4 * i + 2], acc[4 * i + 3], gs2));
      const int r = 8 * (i - 16 * c) + 2 * t;  // tokens r and r + 1
      sts16(stg + r * 64 + ((pq ^ (r & 6)) << 3) + pb, __float2bfloat16_rn(silu(gv.x) * uv.x));
      sts16(stg + (r + 1) * 64 + ((pq ^ (r & 6)) << 3) + pb, __float2bfloat16_rn(silu(gv.y) * uv.y));
    }
    wg_sync(cw);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int r = rr + 16 * s, n = 128 * c + r;
      if (n < U.rows) stg64(out + (size_t)n * kK, lds64(stg + r * 64 + ((q ^ (r & 6)) << 3)));
    }
    wg_sync(cw);
  }
}

// The A fragments of one k-block for consumer warpgroup cw, thread tid: four wgmma steps x 4 registers, from the
// k-block's codes at a_base and the thread's two E4M3 scale bytes (rows g, g + 8) in sbytes' low half.
__device__ __forceinline__ void load_a(uint32_t a_base, int cw, int tid, uint32_t sbytes, uint32_t (&a)[4][4]) {
  const uint4 q = lds128(a_base + (uint32_t)cw * 2048u + (uint32_t)tid * 16u);
  const uint32_t s2 = scale_pair(sbytes);
  dequant_word(q.x, s2, a[0]);
  dequant_word(q.y, s2, a[1]);
  dequant_word(q.z, s2, a[2]);
  dequant_word(q.w, s2, a[3]);
}

// The CTA's position in the stage ring: stage s, and the parity of its current use (flips on every wrap). The
// producer and both consumer warpgroups walk the same k-block sequence, each with its own copy. Incremented, never
// divided: `it % 6` per k-block cost the 6-stage variant its lead at n256 (lab_p2).
template <int S>
struct Ring {
  uint32_t s = 0, ph = 0;
  __device__ __forceinline__ void next() {
    if (++s == S) { s = 0; ph ^= 1u; }
  }
};

// One unit for one consumer warpgroup: 64 weight rows x N tokens x K, from ring position `r` on.
// acc is the caller's: every tile class uses the first N/2 registers of the same array (one accumulator set for
// ptxas; three separate arrays made it serialize every wgmma in the function).
template <int N, int AM, int S, int MC, int NB>
__device__ __forceinline__ void consume_unit(const Params& p, const Unit& U, uint32_t sbase, uint32_t full, uint32_t empty,
                                             uint32_t peer_empty, Ring<S>& r, int cw, int tid, float (&acc)[128],
                                             uint32_t stg, uint64_t& wait_clk, uint64_t& epi_clk) {
  using C = Cfg<AM, S, NB>;
  uint32_t a[2][4][4];
  uint32_t prev = 0;
  // This thread's 16 B of a kc's scales: Track B warp 2 cw + w / 2 of the M-tile's four, word c = k-block % 4,
  // half m16 = w % 2 of each word (w = warp in the warpgroup).
  const uint32_t sc_off = C::kBBytes + C::kCodeBytes + (uint32_t)(((2 * cw + (tid >> 6)) * 32 + (tid & 31)) * 16);
  const uint32_t sc_shift = ((tid >> 5) & 1) * 16;
  uint4 sc = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
  for (int kb = 0; kb < kKB; kb += 2) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint64_t t0 = clk();
      mb_wait(full + 8 * r.s, r.ph, p.err, E_FULL);
      wait_clk += clk() - t0;
      const uint32_t stage = sbase + r.s * C::kStageBytes;
      if (h == 0 && (kb & 2) == 0) sc = lds128(stage + sc_off);  // the stage of k-block 4 kc carries the kc's scales
      const uint32_t sw = (kb & 2) ? (h ? sc.w : sc.z) : (h ? sc.y : sc.x);
      load_a(stage + C::kBBytes, cw, tid, sw >> sc_shift, a[h]);
      wgmma_fence();
      const uint64_t d0 = desc_sw128(stage);
#pragma unroll
      for (int k = 0; k < 4; ++k) Wgmma<N>::run(acc, a[h][k], d0 + 2u * k, (kb + h + k) != 0 ? 1u : 0u);
      wgmma_commit();
      wgmma_wait<1>();
      if (kb + h > 0) release<MC>(empty + 8 * prev, peer_empty + 8 * prev);
      prev = r.s;
      r.next();
    }
  }
  wgmma_wait<0>();
#pragma unroll
  for (int i = 0; i < N / 2; ++i) fence_reg(acc[i]);
  release<MC>(empty + 8 * prev, peer_empty + 8 * prev);
  const uint64_t t1 = clk();
  const __nv_bfloat162 gs2 = __bfloat162bfloat162(p.gsb[U.expert]);
  if (p.epi == EPI_SILU) epi_silu<N>(p, U, acc, cw, tid, stg, gs2); else epi_plain<N>(p, U, acc, cw, tid, stg, gs2);
  epi_clk += clk() - t1;
}

// MC = 2: the cluster's two CTAs run units 2v and 2v + 1 (the same token tile, M-tiles 2m and 2m + 1); each loads half
// of the tile's B rows per k-block and multicasts it into both CTAs' stage, so B crosses L2 -> SM once per pair.
template <int AM, int S, int MC, int NB>
__device__ __forceinline__ void produce(const Params& p, uint32_t sbase, uint32_t full, uint32_t empty,
                                        unsigned long long* st) {
  using C = Cfg<AM, S, NB>;
  const int rank = MC == 2 ? (int)cluster_rank() : 0;
  Ring<S> r;
  uint32_t issued = 0;
  uint64_t waited = 0;
  const int n_tiles = *p.n_tiles, n_units = n_tiles * m_tiles(p.epi);
  NextUnit next = next_unit(p, blockIdx.x, n_tiles);
  for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
    const Unit U = unit_of(p, next);
    next = next_unit(p, u + gridDim.x, n_tiles);
    const int row0 = U.row0, ncls = U.ncls;
    if (!class_ok(256 >> ncls, NB)) { atomicOr(p.err, E_CLASS); return; }
    const uint32_t bytes = (uint32_t)(256 >> ncls) * (kBK * 2) + C::kCodeBytes;
    const CUtensorMap* map = &p.mapB[ncls];
    const uint8_t* tile = p.wpack + (size_t)(U.mblock >> 1) * kTbKc * kTbUnit;
    const uint32_t half_m = (uint32_t)(U.mblock & 1);
    for (int kb = 0; kb < kKB; ++kb, ++issued, r.next()) {
      if (issued >= (uint32_t)S) {  // the stage's previous use must be released: its phase, one wrap back
        const uint64_t t0 = clk();
        if (!mb_wait(empty + 8 * r.s, r.ph ^ 1u, p.err, E_EMPTY)) return;
        waited += clk() - t0;
      }
      const uint32_t stage = sbase + r.s * C::kStageBytes;
      const bool kc_first = (kb & 3) == 0;  // this stage also carries the kc's scales
      mb_expect_tx(full + 8 * r.s, bytes + (kc_first ? C::kScaleBytes : 0u));
      if constexpr (MC == 2) {
        const int half = 128 >> ncls;  // rows; half * 128 B keeps the second half 1 KB aligned (swizzle phase)
        tma_load_2d_mc2(stage + (uint32_t)(rank * half * 128), map, kb * kBK, row0 + rank * half, full + 8 * r.s);
      } else {
        tma_load_2d(stage, map, kb * kBK, row0, full + 8 * r.s);
      }
      const uint8_t* unit = tile + (size_t)(kb >> 2) * kTbUnit;
      bulk_g2s(stage + C::kBBytes, unit + (kb & 3) * 8192 + half_m * 4096, C::kCodeBytes, full + 8 * r.s);
      if (kc_first)
        bulk_g2s(stage + C::kBBytes + C::kCodeBytes, unit + 32768 + half_m * 2048, C::kScaleBytes, full + 8 * r.s);
    }
  }
  if (st) st[4] = waited;
}

// MC = 1: one CTA per unit. MC = 2: launched in clusters of 2 with B multicast (see produce); a stage is free once
// all 16 consumer warps of the pair released it, and no CTA exits before its peer stops touching its barriers.
template <int AM, int S, int MC, int NB>
__global__ void __launch_bounds__(kThreads, 1) pf_gemm(const __grid_constant__ Params p) {
  using C = Cfg<AM, S, NB>;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t full = sbase + S * C::kStageBytes, empty = full + 8 * S;
  const int wg = threadIdx.x >> 7;
  unsigned long long* st = p.stamps ? p.stamps + (size_t)blockIdx.x * kStampInts : nullptr;
  if (threadIdx.x == 0) {
    if (st) st[0] = gtimer();
    for (int s = 0; s < S; ++s) { mb_init(full + 8 * s, 1); mb_init(empty + 8 * s, 8 * MC); }
    mb_fence_init();
  }
  if constexpr (MC == 2) cluster_sync(); else __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(kProducerRegs));
    if (threadIdx.x == 0) produce<AM, S, MC, NB>(p, sbase, full, empty, st);
    if constexpr (MC == 2) {  // the producer warps join the final cluster barrier too (it is .aligned per warp)
      __syncwarp();
      cluster_sync();
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(kConsumerRegs));
  const int cw = wg - 1, tid = threadIdx.x & 127;
  const uint32_t stg = sbase + C::kEpiOff + (uint32_t)cw * kEpiWgBytes;
  const uint32_t peer_empty = MC == 2 ? peer_addr(empty, cluster_rank() ^ 1u) : 0u;
  uint64_t wait_clk = 0, epi_clk = 0;
  const uint64_t clk0 = clk();
  Ring<S> r;
  float acc[128];
  const int n_tiles = *p.n_tiles, n_units = n_tiles * m_tiles(p.epi);
  NextUnit next = next_unit(p, blockIdx.x, n_tiles);
#pragma unroll 1
  for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
    const Unit U = unit_of(p, next);
    next = next_unit(p, u + gridDim.x, n_tiles);
    if (!class_ok(256 >> U.ncls, NB)) { atomicOr(p.err, E_CLASS); break; }
    if (U.ncls == 0) {
      if constexpr (class_ok(256, NB))
        consume_unit<256, AM, S, MC, NB>(p, U, sbase, full, empty, peer_empty, r, cw, tid, acc, stg, wait_clk, epi_clk);
    } else if (U.ncls == 1) {
      if constexpr (class_ok(128, NB))
        consume_unit<128, AM, S, MC, NB>(p, U, sbase, full, empty, peer_empty, r, cw, tid, acc, stg, wait_clk, epi_clk);
    } else if (U.ncls == 2) {
      consume_unit<64, AM, S, MC, NB>(p, U, sbase, full, empty, peer_empty, r, cw, tid, acc, stg, wait_clk, epi_clk);
    } else {
      if constexpr (class_ok(32, NB))
        consume_unit<32, AM, S, MC, NB>(p, U, sbase, full, empty, peer_empty, r, cw, tid, acc, stg, wait_clk, epi_clk);
    }
  }
  if (st && tid == 0) {
    st[cw ? 6 : 1] = gtimer();
    st[2 + cw] = wait_clk;
    if (cw == 0) { st[5] = epi_clk; st[7] = clk() - clk0; }
  }
  if constexpr (MC == 2) cluster_sync();  // the peer's consumers may still arrive on this CTA's empty barriers
}

// ---- device plan: routes -> expert-sorted rows and the tile table (all from topk_ids, no host sync) ----
// Local expert of a top-k id, or -1. Negative ids (SGLang's padded rows and other ranks' routes under EP) are never
// local: the "id < 0" test comes first (Track B's -1 fix; a modulo would map -1 to local 31 on the last rank).
__device__ __forceinline__ int local_expert(int id, int ls) {
  if (id < 0) return -1;
  const int e = id - ls;
  return e >= 0 && e < kLocal ? e : -1;
}

// counts[e] += routes to local expert e. counts must be zero on entry (the caller zeroes it in-stream).
__global__ void k_count(const int* ids, int P, const int* local_start, int* counts) {
  __shared__ int c[kLocal];
  if (threadIdx.x < kLocal) c[threadIdx.x] = 0;
  __syncthreads();
  const int ls = *local_start;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {
    const int e = local_expert(ids[i], ls);
    if (e >= 0) atomicAdd(&c[e], 1);
  }
  __syncthreads();
  if (threadIdx.x < kLocal && c[threadIdx.x]) atomicAdd(&counts[threadIdx.x], c[threadIdx.x]);
}

// One warp, lane e = local expert. Row offsets (exclusive scan, also the gather's cursors), then the tile table:
// experts hot first (most routes; ties by index), each expert's rows cut into tiles of `big`, the last tile the
// smallest allowed size (mask bits: 1 = 256, 2 = 128, 4 = 64, 8 = 32) that covers the remainder.
__global__ void k_plan(const int* counts, int* cursor, int4* tiles, int* n_tiles, int big, int mask) {
  const int e = threadIdx.x;
  const int c = counts[e];
  int x = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(~0u, x, o);
    if (e >= o) x += y;
  }
  const int off = x - c;
  cursor[e] = off;
  const int nt = (c + big - 1) / big;
  int rank = 0, base = 0, total = 0;
  for (int j = 0; j < 32; ++j) {
    const int cj = __shfl_sync(~0u, c, j);
    rank += cj > c || (cj == c && j < e);
  }
  for (int j = 0; j < 32; ++j) {
    const int rj = __shfl_sync(~0u, rank, j), nj = __shfl_sync(~0u, nt, j);
    base += rj < rank ? nj : 0;
    total += nj;
  }
  for (int k = 0, st = 0; k < nt; ++k) {
    const int rem = c - st;
    const int n = rem >= big ? big
                  : (mask & 8) && rem <= 32 ? 32 : (mask & 4) && rem <= 64 ? 64 : (mask & 2) && rem <= 128 ? 128 : 256;
    const int v = rem < n ? rem : n;
    tiles[base + k] = make_int4(off + st, v, e, n == 256 ? 0 : n == 128 ? 1 : n == 64 ? 2 : 3);
    st += v;
  }
  if (e == 0) *n_tiles = total;
}

// One 8 KB token row, x in the natural k order -> xs in the kernels' logical order (the B operand layout, file
// header): within each 128 B block, 4-byte word 8j + 4h + t (wgmma step j, lane t, half h) is word 8t + 2j + h
// of the natural row, so 16 B chunk 4h + k of a block is word k of natural chunks h, h + 2, h + 4, h + 6. Lane
// 8b + c loads natural chunk c of block b (a warp reads four whole blocks), the four lanes of each parity c & 1
// transpose their 4 x 4 words (shfl_xor 4, then 2), and lane 8b + c stores chunk 4 (c & 1) + c / 2 (four whole
// blocks). A lane per block, 16 B at a time, touches 32 lines per instruction: ~4x the DRAM time at T=16384.
// Every lane of the warp must call it (the warp's loop count is uniform).
__device__ __forceinline__ void copy_row_kperm(const uint4* __restrict__ s, uint4* __restrict__ d, int lane) {
  const bool hi = lane & 4, odd = lane & 2;
  const int oc = (lane & ~7) + 4 * (lane & 1) + ((lane & 7) >> 1);
  uint4 v[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = __ldg(s + 32 * r + lane);
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const uint32_t r0 = __shfl_xor_sync(~0u, hi ? v[r].x : v[r].z, 4);
    const uint32_t r1 = __shfl_xor_sync(~0u, hi ? v[r].y : v[r].w, 4);
    const uint32_t u0 = hi ? r0 : v[r].x, u1 = hi ? r1 : v[r].y, u2 = hi ? v[r].z : r0, u3 = hi ? v[r].w : r1;
    const uint32_t s0 = __shfl_xor_sync(~0u, odd ? u0 : u1, 2), s1 = __shfl_xor_sync(~0u, odd ? u2 : u3, 2);
    d[32 * r + oc] = make_uint4(odd ? s0 : u0, odd ? u1 : s0, odd ? s1 : u2, odd ? u3 : s1);
  }
}

// Each block takes kGatherPairs consecutive (token, slot) pairs. Warp 0 gives the local routes their rows from the
// experts' cursors (one atomic per expert, via match.any) and records slot_of_row; then all 8 warps copy the
// block's rows, about one each (the copy is latency-bound at small T: T=753's ~1.3K rows then spread over every
// SM). The order of rows within an expert is the atomics' (any order is correct: every output row depends only on
// its own input row).
constexpr int kGatherPairs = 32;
__global__ void __launch_bounds__(256) k_gather(const int* ids, int P, const int* local_start, int* cursor,
                                                const uint4* x, uint4* xs, int* slot_of_row) {
  __shared__ int s_tok[kGatherPairs], s_row[kGatherPairs], s_n;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (threadIdx.x == 0) s_n = 0;
  __syncthreads();
  if (warp == 0) {
    const int i = blockIdx.x * kGatherPairs + lane;
    const int e = i < P ? local_expert(ids[i], *local_start) : -1;
    const unsigned active = __ballot_sync(~0u, e >= 0);
    if (e >= 0) {
      const unsigned peers = __match_any_sync(active, e);
      const int leader = __ffs(peers) - 1;
      int first = 0;
      if (lane == leader) first = atomicAdd(&cursor[e], __popc(peers));
      first = __shfl_sync(peers, first, leader);
      const int row = first + __popc(peers & ((1u << lane) - 1u));
      slot_of_row[row] = i;
      const int k = atomicAdd(&s_n, 1);
      s_tok[k] = i / 8;
      s_row[k] = row;
    }
  }
  __syncthreads();
  const int n = __shfl_sync(~0u, s_n, 0), w0 = __shfl_sync(~0u, warp, 0);  // warp-uniform, as the copy's shuffles need
  for (int k = w0; k < n; k += 8)
    copy_row_kperm(x + (size_t)s_tok[k] * (kK / 8), xs + (size_t)s_row[k] * (kK / 8), lane);
}

// Read-only L2 flush: every CTA folds its share and writes one word, so the reads cannot be elided.
__global__ void k_flush(const uint4* q, uint64_t n16, uint32_t* sink) {
  uint32_t x = 0;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q + i));
    x ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (x == 0x9e3779b9u) sink[blockIdx.x] = x;
}

// Kernel variants by `mode`: (stages, cluster size, max tile rows). Track B's scale block costs 1.5 KB more per
// stage than step 4's own layout did, so modes 2 / 4 have 5 stages (were 6); the epilogue staging (16 KB) takes
// mode 5 to 9 stages (was 10) and mode 6 to 14 (was 16).
constexpr int kModes = 7;
typedef void (*GemmKernel)(Params);
__host__ __forceinline__ GemmKernel gemm_kernel(int mode, uint32_t* smem, int* mc) {
  *mc = mode == 3 || mode == 4 ? 2 : 1;
  switch (mode) {
    case 1: *smem = Cfg<A_FP4, 4, 256>::kSmemBytes; return pf_gemm<A_FP4, 4, 1, 256>;
    case 2: *smem = Cfg<A_FP4, 5, 256>::kSmemBytes; return pf_gemm<A_FP4, 5, 1, 256>;
    case 3: *smem = Cfg<A_FP4, 4, 256>::kSmemBytes; return pf_gemm<A_FP4, 4, 2, 256>;
    case 4: *smem = Cfg<A_FP4, 5, 256>::kSmemBytes; return pf_gemm<A_FP4, 5, 2, 256>;
    case 5: *smem = Cfg<A_FP4, 9, 128>::kSmemBytes; return pf_gemm<A_FP4, 9, 1, 128>;
    case 6: *smem = Cfg<A_FP4, 14, 64>::kSmemBytes; return pf_gemm<A_FP4, 14, 1, 64>;
    default: return nullptr;
  }
}

}  // namespace pf

typedef CUresult (*PfEncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static PfEncodeTiled g_pf_encode = nullptr;
static int g_pf_clusters[pf::kModes] = {};  // co-resident 2-CTA clusters per cluster mode (0: mode unusable)

static void pf_cluster_attr(cudaLaunchConfig_t* cfg, cudaLaunchAttribute* a) {
  a->id = cudaLaunchAttributeClusterDimension;
  a->val.clusterDim.x = 2;
  a->val.clusterDim.y = 1;
  a->val.clusterDim.z = 1;
  cfg->attrs = a;
  cfg->numAttrs = 1;
}

// Driver entry point, smem opt-ins and the cluster modes' occupancy, before any capture. Returns the SM count, or a
// negative error.
int64_t pf_init() {
  if (!g_pf_encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fn) { cudaGetLastError(); return -1000 - (int64_t)e; }
    g_pf_encode = (PfEncodeTiled)fn;
  }
  cudaError_t e = cudaSuccess;
  for (int m = 0; m < pf::kModes && e == cudaSuccess; ++m) {
    uint32_t smem = 0;
    int mc = 1;
    const pf::GemmKernel k = pf::gemm_kernel(m, &smem, &mc);
    if (k) e = cudaFuncSetAttribute((const void*)k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (k && e == cudaSuccess && mc == 2) {
      cudaLaunchConfig_t cfg = {};
      cudaLaunchAttribute a;
      cfg.gridDim = dim3(2);
      cfg.blockDim = dim3(pf::kThreads);
      cfg.dynamicSmemBytes = smem;
      pf_cluster_attr(&cfg, &a);
      int n = 0;
      if (cudaOccupancyMaxActiveClusters(&n, (const void*)k, &cfg) != cudaSuccess) { cudaGetLastError(); n = 0; }
      g_pf_clusters[m] = n;
    }
  }
  int dev = 0, sms = 0;
  if (e == cudaSuccess) e = cudaGetDevice(&dev);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (e != cudaSuccess) { cudaGetLastError(); return -(int64_t)e; }
  return sms;
}

// One GEMM launch on `stream`. B is [b_rows, 4096] bf16 (expert-sorted tokens for GEMM1, inter for GEMM2), both
// in the logical k order; tiles / n_tiles from pf_plan; row_map (EPI_PLAIN only) the output row of each B row.
// mode: 1 = 4 stages, 2 = 5 stages, 3 and 4 = 1 and 2 in 2-CTA clusters with B multicast (grid: the even part of
// `grid`, capped at the co-resident clusters); 5 = 9 stages for tiles of at most 128 rows, 6 = 14 stages for at
// most 64 (a tile class the launch does not run, see class_ok, sets E_CLASS in *err); bits 8+ = the unit-order
// group size (Params::swz; 0 or 1 = tile-major). wpack: Track B's bank.
// Returns 0, a cudaError_t, 2000 + CUresult when a tensor map cannot be encoded, 3000 for a bad mode, 3001 when
// ldo != 4096 (the epilogue's row stride is the constant kK), 3002 for EPI_PLAIN without a row_map, or 3003 for a
// cluster mode this GPU cannot co-schedule.
int64_t pf_launch(int64_t stream, int64_t mode, int64_t epi, int64_t b_ptr, int64_t b_rows, int64_t wpack,
                  int64_t tiles, int64_t n_tiles, int64_t gsb, int64_t out, int64_t ldo, int64_t row_map,
                  int64_t stamps, int64_t err, int64_t grid) {
  const int swz = (int)(mode >> 8);  // unit-order group size in the mode's high bits (cluster modes: tile-major)
  mode &= 0xFF;
  uint32_t smem = 0;
  int mc = 1;
  const pf::GemmKernel kernel = pf::gemm_kernel((int)mode, &smem, &mc);
  if (!kernel) return 3000;
  if (mc == 2) {
    const int64_t clusters = grid / 2 < g_pf_clusters[mode] ? grid / 2 : g_pf_clusters[mode];
    if (clusters <= 0) return 3003;
    grid = 2 * clusters;
  }
  if (ldo != pf::kK) return 3001;
  if (epi == pf::EPI_PLAIN && !row_map) return 3002;
  pf::Params p;
  memset(&p, 0, sizeof(p));
  for (int c = 0; c < 4; ++c) {
    const cuuint64_t dims[2] = {(cuuint64_t)pf::kK, (cuuint64_t)b_rows};
    const cuuint64_t strides[1] = {(cuuint64_t)pf::kK * 2};
    const cuuint32_t box[2] = {(cuuint32_t)pf::kBK, (cuuint32_t)((256 / mc) >> c)};  // MC = 2: each CTA's half
    const cuuint32_t estr[2] = {1, 1};
    const CUresult r = g_pf_encode(&p.mapB[c], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)b_ptr, dims, strides, box, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return 2000 + (int64_t)r;
  }
  p.wpack = (const uint8_t*)wpack;
  p.tiles = (const int4*)tiles;
  p.n_tiles = (const int*)n_tiles;
  p.row_map = (const int*)row_map;
  p.gsb = (const __nv_bfloat16*)gsb;
  p.out = (__nv_bfloat16*)out;
  p.stamps = (unsigned long long*)stamps;
  p.err = (int*)err;
  p.epi = (int)epi;
  p.swz = mc == 2 || swz < 1 ? 1 : swz;  // a cluster pair must share its tile: units 2v and 2v + 1, tile-major
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(pf::kThreads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute a;
  if (mc == 2) pf_cluster_attr(&cfg, &a);
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p);
  const cudaError_t e2 = cudaGetLastError();
  return e != cudaSuccess ? (int64_t)e : (int64_t)e2;
}

// Co-resident 2-CTA clusters for a cluster mode (0: not usable on this GPU), from pf_init.
int64_t pf_clusters(int64_t mode) { return mode >= 0 && mode < pf::kModes ? g_pf_clusters[mode] : 0; }

int64_t pf_flush(int64_t stream, int64_t src, int64_t bytes, int64_t sink, int64_t grid) {
  pf::k_flush<<<(unsigned)grid, 512, 0, (cudaStream_t)stream>>>((const uint4*)src, (uint64_t)bytes / 16, (uint32_t*)sink);
  return (int64_t)cudaGetLastError();
}

// The device plan for P = T * top_k (token, slot) pairs: counts (zeroed by the caller), offsets + tile table, rows.
int64_t pf_count(int64_t stream, int64_t ids, int64_t P, int64_t local_start, int64_t counts) {
  const int blocks = (int)((P + 1023) / 1024);
  pf::k_count<<<blocks > 0 ? blocks : 1, 256, 0, (cudaStream_t)stream>>>((const int*)ids, (int)P, (const int*)local_start,
                                                                         (int*)counts);
  return (int64_t)cudaGetLastError();
}

int64_t pf_plan(int64_t stream, int64_t counts, int64_t cursor, int64_t tiles, int64_t n_tiles, int64_t big, int64_t mask) {
  pf::k_plan<<<1, 32, 0, (cudaStream_t)stream>>>((const int*)counts, (int*)cursor, (int4*)tiles, (int*)n_tiles, (int)big,
                                                 (int)mask);
  return (int64_t)cudaGetLastError();
}

int64_t pf_gather(int64_t stream, int64_t ids, int64_t P, int64_t local_start, int64_t cursor, int64_t x, int64_t xs,
                  int64_t slot_of_row) {
  const int blocks = (int)((P + pf::kGatherPairs - 1) / pf::kGatherPairs);
  pf::k_gather<<<blocks > 0 ? blocks : 1, 256, 0, (cudaStream_t)stream>>>((const int*)ids, (int)P,
                                                                          (const int*)local_start, (int*)cursor,
                                                                          (const uint4*)x, (uint4*)xs, (int*)slot_of_row);
  return (int64_t)cudaGetLastError();
}
