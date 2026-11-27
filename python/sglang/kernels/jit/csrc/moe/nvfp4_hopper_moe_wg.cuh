// wgmma engine for the re-packed NVFP4 experts (batches of 33 tokens or more;
// see nvfp4_hopper_moe.cuh for the packed layout and the numerics). Included by
// nvfp4_hopper_moe.cuh inside namespace nvfp4_hopper_moe_wg.
//
// Pipeline (one stream, chained with programmatic dependent launch):
//   wg_prep_kernel     route table: pairs grouped by local expert, experts in
//                      descending pair count, each expert's pairs split into
//                      token chunks of at most kChunkTokens rows.
//   wg_gemm_kernel<1>  gathers the hidden rows of every pair into the chunked
//                      activation buffer xg, then computes the up GEMM and
//                      SiLU-and-mul into the chunked buffer inter.
//   wg_gemm_kernel<2>  down GEMM from inter into out [pairs, hidden] (BF16, by
//                      pair index; SGLang's finalize combines the slots).
//
// GEMM kernel: one persistent CTA per SM. A unit of work is (expert, block of
// 256 weight rows = 16 packed tiles, token chunk) over the full K (64 stages
// of 64 K). Warpgroup 0 is the producer: kProducerWarps warps take turns
// issuing the bulk copies of a stage (9 KB of weights and scales, and the
// chunk's activation slab) into a ring of kStages shared-memory slots. The 4
// consumer warpgroups own 4 tiles each (one per warp): per stage a warp loads
// its 16 bytes of weights and its 2 bytes of scales, decodes them into the
// m64k16 A fragments in registers, and issues 4 wgmma m64nNk16 (one per k16
// step) against the K-major, 128-byte-swizzled activation slab; for N >= 96
// each step's decode overlaps the previous step's wgmma. Units are
// taken from a global counter (atomicAdd), so experts of any size share the
// grid. Each output element is one FP32 chain over K in k16 order, or (with
// two chains) two chains over the even and the odd k16 steps, added at the end
// (shorter FP32 chains, closer to Marlin's results; chunks of at most 32 rows).
//
// Cross-CTA waits (all CTAs must be resident at once; see wg_fits):
//   * the up GEMM's producers wait for a token chunk's rows to be gathered
//     (counters at kGatherFlags + chunk, added by the CTAs that gathered them);
//   * the down GEMM's producers wait for a token chunk's inter rows, i.e. for
//     all 32 up-GEMM units of the chunk (counters at kChunkFlags + chunk).
// The last CTA of the down GEMM resets the counters for the next launch.

constexpr int KDIM = 4096;           // K of both GEMMs (hidden = intermediate size)
constexpr int NCH = KDIM / 64;       // 64-K stages per unit
constexpr int kConsumerGroups = 4;   // consumer warpgroups
constexpr int WG_TPU = 16;           // packed 16-row tiles per unit (4 per consumer warpgroup)
constexpr int WG_NMAX = 64;          // tokens per chunk (wgmma N <= 64)
constexpr int kTwoChainTokens = 32;  // tokens per chunk with two accumulator chains
constexpr int kWideTokens = 128;     // tokens per chunk of the wide variant (large batches)
constexpr int WG_ST = 8;             // ring slots
constexpr int kUnroll = 8;           // stages per unrolled consumer loop body (divides WG_ST and NCH)
constexpr int kProducerWarps = 4;
// setmaxnreg budgets (producer + consumers <= the CTA's pool); the wide variant's
// N = 128 accumulators take 32 more registers per consumer thread.
template <bool kWide> constexpr int kProducerRegs = kWide ? 32 : 40;
template <bool kWide> constexpr int kConsumerRegs = kWide ? 104 : 88;
constexpr int WG_THREADS = 128 * (kConsumerGroups + 1);
constexpr int WG_WSLOT = 576 * WG_TPU;  // ring slot: 512 B of weights + 64 B of scales per tile
constexpr int WG_ASLOT = kWideTokens * 128; // ring slot: activation slab (one 64-K stage of the chunk's rows)
constexpr int WG_ATILES = 0;
// Global counters (int32, zeroed once; every launch leaves them zero).
constexpr int kPrepCounter = 0;  // [0]: prep CTAs past their count, [1]: prep CTAs done
constexpr int kWorkCounters = 8;           // [kWorkCounters + 2 (MODE - 1)]: units taken, CTAs done
constexpr int kChunkFlags = 16;            // + chunk: up-GEMM units done (down GEMM waits for 32)
constexpr int WG_GFLAGS_OFF = 16 + 32768;  // + chunk: rows gathered (up GEMM waits for the chunk's rows)
// Prep's meta buffer.
constexpr int META_OFF = 40;   // [META_OFF + e]: first pair of expert e (e = 0..32; [32] = pairs)
constexpr int TAB_OFF = 128;   // [TAB_OFF + 4 r]: expert of rank r: (expert, first pair, pairs, chunks | rows per chunk << 16)
constexpr int CUM_OFF = 256;   // [CUM_OFF + r]: chunks of the ranks before r ([nE] = all chunks)
constexpr int BCNT_OFF = 320;  // [BCNT_OFF + 32 b + e]: pairs of expert e in prep CTA b's segment
constexpr int kPrepCtas = 32;

static_assert(NCH % kUnroll == 0 && WG_ST % kUnroll == 0 && kUnroll % 2 == 0, "stage groups must tile units and ring");
// __launch_bounds__(WG_THREADS, 1) gives each thread 65536 / WG_THREADS registers (rounded down to 8); setmaxnreg
// blocks forever if the producer and consumer budgets ask for more than that pool.
static_assert(kProducerRegs<true> * 128 + kConsumerRegs<true> * 128 * kConsumerGroups <=
                  WG_THREADS * ((65536 / WG_THREADS) / 8 * 8),
              "setmaxnreg budget exceeds the CTA's registers");

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t hmul2b(uint32_t a, __nv_bfloat162 b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), b);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "WG_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra WG_DONE;\n"
      "bra WG_WAIT;\n"
      "WG_DONE:\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
__device__ __forceinline__ void bulk_pf_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
template <int R>
__device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(R)); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
// Opaque copy: keeps ptxas from rematerializing a shared-memory address at every use.
__device__ __forceinline__ uint32_t opaque_u32(uint32_t v) {
  uint32_t r;
  asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
// Spin until *c >= target (acquire), then make the data visible to the bulk-copy (async) proxy.
__device__ __forceinline__ void wait_counter(const int* c, int target) {
  int v;
  do {
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
  } while (v < target);
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// wgmma B descriptor of a K-major, 128-byte-swizzled slab: lo = start address >> 4 | leading byte offset (16 B) << 16;
// hi = stride byte offset (1024 B = 8 rows x 128 B) | 128-byte swizzle. The address field never carries into bit 16,
// so per-stage and per-step offsets are 32-bit adds on lo.
constexpr uint32_t kDescHi = 0x40000040u;
__device__ __forceinline__ uint32_t wg_desc_lo(uint32_t saddr) { return ((saddr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t wg_desc64(uint32_t lo) { return ((uint64_t)kDescHi << 32) | lo; }

// D[64 x 8 NT] += A[64 x 16] (registers) * B[16 x 8 NT] (shared memory), FP32 accumulators.
template <int NT> __device__ __forceinline__ void wgmma_rs(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
template <> __device__ __forceinline__ void wgmma_rs<1>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<2>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<3>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<4>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<8>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<12>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
               "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
               "}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<16>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
               "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
               "}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}

// Marlin's epilogue: FP32 sum (our operands are Marlin's x 2^111) -> BF16 -> x BF16 global scale.
__device__ __forceinline__ __nv_bfloat16 marlin_round(float x, __nv_bfloat16 gs) {
  float c;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(x), "f"(0x1p-111f));
  return __hmul(__float2bfloat16_rn(c), gs);
}

// ---------------------------------------------------------------------------------------------- prep
// Pairs (token, slot) routed to local experts 0..31 are grouped by expert (pair position p = first pair of
// the expert + rank of the pair within it); experts are ranked by descending pair count (larger experts are taken
// first, so they do not end up in the grid's tail) and split into nch chunks of Nc rows (Nc a multiple of 8, the
// activation swizzle period). The unit list is implicit: rank-major, then 256-row block, then token chunk.
// Up to kPrepCtas CTAs of 1024 threads, each over a segment of ids; pairs take positions through shared atomics.
// The order of pairs within an expert does not change any result (each pair is its own wgmma column). Each CTA
// publishes its per-expert counts (meta[BCNT_OFF + 32 b + e]) and waits for all CTAs (counter ctr[kPrepCounter]):
// the CTAs must be co-resident, so the host launches more than one only as a cooperative launch (see wg_plan).
__global__ void wg_prep_kernel(const int* __restrict__ ids, int n, int top_k, int nmax, int* __restrict__ meta,
                               int* __restrict__ pair_tok, int* __restrict__ pair_orig, int* __restrict__ ctr) {
  __shared__ int cnt[32];  // the CTA's pairs per expert
  __shared__ int off[32];  // next position per expert
  pdl_trigger();  // the up GEMM waits for prep's completion before reading anything prep writes
  const int tid = threadIdx.x, nb = gridDim.x;
  const int seg = (n + nb - 1) / nb, i0 = blockIdx.x * seg, i1 = min(n, i0 + seg);
  if (tid < 32) cnt[tid] = 0;
  __syncthreads();
  for (int i = i0 + tid; i < i1; i += 1024) {
    const int e = ids[i];
    if (e >= 0 && e < 32) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (nb > 1) {
    if (tid < 32) meta[BCNT_OFF + 32 * blockIdx.x + tid] = cnt[tid];
    __syncthreads();
  }
  if (nb > 1 && tid == 0) {
    __threadfence();
    atomicAdd(ctr + kPrepCounter, 1);
    int v;
    do {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ctr + kPrepCounter) : "memory");
    } while (v < nb);
  }
  __syncthreads();
  if (tid < 32) {
    int c = nb == 1 ? cnt[tid] : 0, before = 0;
    for (int b = 0; b < nb && nb > 1; b++) {
      const int v = __ldcg(meta + BCNT_OFF + 32 * b + tid);
      before += b < (int)blockIdx.x ? v : 0;
      c += v;
    }
    int x = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, x, o);
      if (tid >= o) x += v;
    }
    off[tid] = x - c + before;
    const int nE = __popc(__ballot_sync(0xffffffffu, c > 0));
    const int nch = (c + nmax - 1) / nmax;
    const int Nc = nch ? ((((c + nch - 1) / nch) + 7) & ~7) : 0;
    int rank = 0;
    for (int j = 0; j < 32; j++) {
      const int cj = __shfl_sync(0xffffffffu, c, j);
      rank += (cj > c || (cj == c && j < tid)) ? 1 : 0;
    }
    int base = 0, tot = 0;
    for (int j = 0; j < 32; j++) {
      const int rj = __shfl_sync(0xffffffffu, rank, j), nj = __shfl_sync(0xffffffffu, nch, j);
      base += (rj < rank) ? nj : 0;
      tot += nj;
    }
    if (blockIdx.x == 0) {
      if (c > 0) {
        *reinterpret_cast<int4*>(meta + TAB_OFF + 4 * rank) = make_int4(tid, x - c, c, nch | (Nc << 16));
        meta[CUM_OFF + rank] = base;
      }
      meta[META_OFF + tid] = x - c;
      if (tid == 31) meta[META_OFF + 32] = x;
      if (tid == 0) {
        meta[0] = nE;
        meta[CUM_OFF + nE] = tot;
      }
    }
  }
  __syncthreads();
  for (int i = i0 + tid; i < i1; i += 1024) {
    const int e = ids[i];
    if (e >= 0 && e < 32) {
      const int p = atomicAdd(&off[e], 1);
      pair_tok[p] = i / top_k;
      pair_orig[p] = i;
    }
  }
  // The last CTA past the wait resets the counters for the next launch.
  if (nb > 1 && tid == 0 && atomicAdd(ctr + kPrepCounter + 1, 1) == nb - 1) {
    ctr[kPrepCounter] = 0;
    ctr[kPrepCounter + 1] = 0;
  }
}

// ---------------------------------------------------------------------------------------------- producer
// Activation buffers (xg, inter): [64 stages][Ppad rows][128 B]; row p holds pair p's 64 K values of the stage, its
// logical 16-byte unit u holding the BF16 pairs u, u + 8, u + 16, u + 24 of the stage (the K order in which the
// packed weights feed the k16 steps: lane t holds K 16 t .. 16 t + 15), stored at unit u ^ (rank of the pair within
// its expert & 7) (the 128-byte swizzle of a slab, which starts at a multiple of 8 rows of the expert).
//
// Producer warp 0 takes units from the work counter and publishes them through s_unit (double-buffered); the
// kProducerWarps warps then issue the unit's stages round-robin (warp w: stages w, w + 4, ...). A stage's slot is
// written once the consumers have released it (empty barrier), and its full barrier completes when the weight,
// scale and activation bytes have landed. Stage 0's slot also carries the unit header (s_hdr) for the consumers.
// Slot e's tensors: `slots` (nullable) holds 3 x 32 per-forward addresses (weights, block scales, global scale) of
// experts lent by other ranks (layers/moe/expert_share.py); 0 or no table: the layer's own expert e.
__device__ __forceinline__ const uint8_t* slot_tensor(const uint8_t* own, const int64_t* slots, int row, int e,
                                                      size_t expert_bytes) {
  const int64_t a = slots ? slots[32 * row + e] : 0;
  return a ? reinterpret_cast<const uint8_t*>(a) : own + (size_t)e * expert_bytes;
}
__device__ __forceinline__ __nv_bfloat16 slot_gscale(const __nv_bfloat16* own, const int64_t* slots, int e) {
  const int64_t a = slots ? slots[64 + e] : 0;
  return a ? *reinterpret_cast<const __nv_bfloat16*>(a) : own[e];
}

template <int MODE>
__device__ __forceinline__ void wg_producer(const uint8_t* __restrict__ Wst, const uint8_t* __restrict__ Sst,
                                            const uint8_t* __restrict__ act, const int* __restrict__ meta,
                                            int* __restrict__ ctr, int RB, int Ppad, uint32_t abase, uint32_t wbase,
                                            uint32_t fullb, uint32_t emptyb, int4* s_hdr, int4* s_tab, int* s_cum,
                                            int* s_ccum, int4* s_unit, int pw, int lane,
                                            const int64_t* __restrict__ slots) {
  int* const wctr = ctr + kWorkCounters + 2 * (MODE - 1);
  // The first grab needs nothing from prep (the counters were reset by the previous launch), so it overlaps the wait.
  int u_first = 0;
  if (pw == 0 && lane == 0) u_first = atomicAdd(wctr, 1);
  if (MODE == 1) {
    pdl_wait();
    pdl_trigger();
  }
  // The down GEMM reads prep's table before its own wait: prep completed before the up GEMM passed its wait, i.e.
  // before this grid was launched.
  const int nE = meta[0];
  if (pw == 0) {
    // Units per expert rank (chunks x 256-row blocks) and their exclusive prefix. Table entries past nE are not
    // valid and are masked; every load is in range, so they issue together.
    const int4 te = *reinterpret_cast<const int4*>(meta + TAB_OFF + 4 * lane);
    const int cc = meta[CUM_OFF + lane], cc32 = meta[CUM_OFF + 32];
    s_tab[lane] = te;
    s_ccum[lane] = cc;
    if (lane == 0) s_ccum[32] = cc32;
    const int units = lane < nE ? (te.w & 0xFFFF) * RB : 0;
    int x = units;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += v;
    }
    s_cum[lane + 1] = x;
    if (lane == 0) {
      s_cum[0] = 0;
      s_unit[1].x = u_first;
    }
  }
  named_bar_sync(1, 32 * kProducerWarps);
  const int nunits = s_cum[nE];
  // Gather counters (up GEMM) / up-GEMM unit counters (down GEMM) of the unit's chunk must reach this.
  constexpr int kFlags = (MODE == 1) ? WG_GFLAGS_OFF : kChunkFlags;
  const size_t astep = (size_t)Ppad * 128;
  uint32_t kbase = 0;  // ring position of the unit's first stage
  bool waited = false;
  int r = 0;
  for (int ui = 0;; ui++) {
    if (pw == 0 && lane == 0) {
      const int u = (ui == 0) ? s_unit[1].x : atomicAdd(wctr, 1);
      int4 ud = make_int4(-1, 0, 0, 0);
      if (u < nunits) {
        while (s_cum[r + 1] <= u) r++;
        const int4 te = s_tab[r];
        const int nch = te.w & 0xFFFF, Nc = te.w >> 16;
        const int loc = u - s_cum[r];
        const int rb = loc / nch, kk = loc - rb * nch;  // row block major, then token chunk
        // header: (expert | global chunk << 8, row block, first pair, rows)
        ud = make_int4(te.x | ((s_ccum[r] + kk) << 8), rb, te.y + kk * Nc, min(Nc, te.z - kk * Nc));
      }
      s_unit[ui & 1] = ud;
    }
    named_bar_sync(1, 32 * kProducerWarps);
    const int4 ud = s_unit[ui & 1];
    if (ud.x < 0) break;
    if (lane == 0) {
      const uint32_t abytes = (uint32_t)((ud.w + 7) & ~7) * 128u;
      const int expert = ud.x & 0xFF, chunk = ud.x >> 8, rb = ud.y;
      const int target = (MODE == 1) ? ud.w : 512 / WG_TPU;
      bool ready = false;  // this warp has seen the unit's chunk complete
      // weights / scales: [expert][row block][stage][16 tiles][512 B | 64 B]
      const size_t blk = (size_t)rb * NCH;
      const uint8_t* wp = slot_tensor(Wst, slots, 0, expert, (size_t)RB * NCH * 512 * WG_TPU) + (blk + pw) * (512 * WG_TPU);
      const uint8_t* sp = slot_tensor(Sst, slots, 1, expert, (size_t)RB * NCH * 64 * WG_TPU) + (blk + pw) * (64 * WG_TPU);
      const uint8_t* asrc = act + (size_t)ud.z * 128;
      const uint8_t* ap = asrc + (size_t)pw * astep;
#pragma unroll 1
      for (int c = pw; c < NCH; c += kProducerWarps, wp += kProducerWarps * 512 * WG_TPU,
               sp += kProducerWarps * 64 * WG_TPU, ap += kProducerWarps * astep) {
        const uint32_t kst = kbase + c, slot = kst % WG_ST;
        mbar_wait(emptyb + 8 * slot, ((kst / WG_ST) & 1) ^ 1);
        if (c == 0) s_hdr[slot] = ud;
        mbar_expect_tx(fullb + 8 * slot, WG_WSLOT + abytes);
        bulk_g2s(wbase + slot * WG_WSLOT, wp, 512 * WG_TPU, fullb + 8 * slot);
        bulk_g2s(wbase + slot * WG_WSLOT + 512 * WG_TPU, sp, 64 * WG_TPU, fullb + 8 * slot);
        if (waited) {
          if (!ready) {
            wait_counter(ctr + kFlags + chunk, target);
            ready = true;
          }
          bulk_g2s(abase + slot * WG_ASLOT, ap, abytes, fullb + 8 * slot);
        } else if (c + kProducerWarps >= WG_ST) {
          // First unit: the weights of this warp's stages in the ring are in flight; now wait for the activations
          // and issue their copies.
          wait_counter(ctr + kFlags + chunk, target);
          ready = true;
#pragma unroll 1
          for (int cc = pw; cc <= c; cc += kProducerWarps)
            bulk_g2s(abase + (kbase + cc) % WG_ST * WG_ASLOT, asrc + (size_t)cc * astep, abytes,
                     fullb + 8 * ((kbase + cc) % WG_ST));
          waited = true;
          // Once every producer warp has issued its ring fill (one-shot barrier at fullb[WG_ST]), warp 0 prefetches
          // the rest of the first unit's weights into L2, behind the real copies in the copy engine's queue.
          mbar_arrive(fullb + 8 * WG_ST);
          if (pw == 0) {
            mbar_wait(fullb + 8 * WG_ST, 0);
            const uint8_t* pf = wp + (size_t)(WG_ST - c) * 512 * WG_TPU;
            bulk_pf_l2(pf, (NCH - WG_ST) * 512 * WG_TPU);
            bulk_pf_l2(sp + (size_t)(WG_ST - c) * 64 * WG_TPU, (NCH - WG_ST) * 64 * WG_TPU);
          }
        }
      }
    }
    __syncwarp();
    kbase += NCH;
  }
  if (pw == 0 && lane == 0) {
    // End marker for the consumers.
    const uint32_t slot = kbase % WG_ST;
    mbar_wait(emptyb + 8 * slot, ((kbase / WG_ST) & 1) ^ 1);
    s_hdr[slot] = make_int4(-1, 0, 0, 0);
    mbar_arrive(fullb + 8 * slot);
    // The last CTA to finish resets the counters for the next launch (CUDA graph replays).
    __threadfence();
    if (atomicAdd(wctr + 1, 1) == (int)gridDim.x - 1) {
      atomicExch(wctr, 0);
      atomicExch(wctr + 1, 0);
      if (MODE == 2) {
        pdl_wait();  // the up GEMM (every gather and chunk counter increment) has completed
        for (int i = 0; i < s_ccum[nE]; i++) {
          ctr[kChunkFlags + i] = 0;
          ctr[WG_GFLAGS_OFF + i] = 0;
        }
      }
      __threadfence();
    }
  }
}

// ---------------------------------------------------------------------------------------------- consumers
// Decode one lane's 16 bytes of a tile's stage (rows g / g + 8, K 16 t .. 16 t + 15) and its 2 scale bytes (the
// block scales of rows g and g + 8 for those K) into the 4 k16-step A fragments (the mma m16n8k16 A layout, which is
// wgmma's m64k16 register layout per warp). Code pair i of a word becomes BF16x2 of e2m1 * 2^-126: pair 0 =
// (w & 0x80C080C0) | ((w << 8) & 0x01000100), pair 1 = (w << 4) & M, pair 2 = rotl(w, 10) & M, pair 3 =
// rotl(w, 14) & M with M = 0x81C081C0. Both block scales come from one PRMT + LEA (BF16x2 [row g + 8 | row g] of
// sf * 2^118); each HMUL2 product is exact.
__device__ __forceinline__ void wg_scales(uint32_t sw, __nv_bfloat162& sg, __nv_bfloat162& sg8) {
  const uint32_t x = prmt(sw, 0u, 0x4140u) * 16u + 0x77007700u;
  const __nv_bfloat162 xb = *reinterpret_cast<const __nv_bfloat162*>(&x);
  sg = __low2bfloat162(xb);
  sg8 = __high2bfloat162(xb);
}
template <int S>
__device__ __forceinline__ void wg_dequant_step(const uint4& q, __nv_bfloat162 sg, __nv_bfloat162 sg8, uint32_t (&A)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t qg = (S >> 1) ? q.y : q.x, qg8 = (S >> 1) ? q.w : q.z;
  if constexpr ((S & 1) == 0) {
    A[0] = hmul2b((qg & 0x80C080C0u) | ((qg << 8) & 0x01000100u), sg);
    A[2] = hmul2b((qg << 4) & M, sg);
    A[1] = hmul2b((qg8 & 0x80C080C0u) | ((qg8 << 8) & 0x01000100u), sg8);
    A[3] = hmul2b((qg8 << 4) & M, sg8);
  } else {
    A[0] = hmul2b(__funnelshift_l(qg, qg, 10) & M, sg);
    A[2] = hmul2b(__funnelshift_l(qg, qg, 14) & M, sg);
    A[1] = hmul2b(__funnelshift_l(qg8, qg8, 10) & M, sg8);
    A[3] = hmul2b(__funnelshift_l(qg8, qg8, 14) & M, sg8);
  }
}
__device__ __forceinline__ void wg_dequant(const uint4& q, uint32_t sw, uint32_t (&A)[16]) {
  __nv_bfloat162 sg, sg8;
  wg_scales(sw, sg, sg8);
  wg_dequant_step<0>(q, sg, sg8, *reinterpret_cast<uint32_t(*)[4]>(A));
  wg_dequant_step<1>(q, sg, sg8, *reinterpret_cast<uint32_t(*)[4]>(A + 4));
  wg_dequant_step<2>(q, sg, sg8, *reinterpret_cast<uint32_t(*)[4]>(A + 8));
  wg_dequant_step<3>(q, sg, sg8, *reinterpret_cast<uint32_t(*)[4]>(A + 12));
}

// Ring slots are visited in groups of kUnroll stages: the group base g0 is a runtime multiple of kUnroll, the slot
// within the group (SLOT) a compile-time constant, so barrier, shared-memory and descriptor offsets are immediates.
// A unit starts wherever the previous one ended (the ring position carries across units).
struct WgGrp {
  const uint8_t* wl;    // this lane's weight bytes in slot g0
  const uint8_t* sl;    // this lane's scale bytes in slot g0
  uint32_t fb, eb;      // full / empty barrier of slot g0
  uint32_t dlo;         // descriptor lo of slot g0's activation slab
  uint32_t par;         // phase parity of the group's slots
  const uint8_t* wl_n;  // the next group's first slot
  const uint8_t* sl_n;
  uint32_t fb_n, par_n;
};

// One 64-K stage: q / sw already hold this stage's weights and scales; wait for the next stage and load its weights
// (hiding the shared-memory latency behind this stage's decode), decode into A, issue 4 wgmmas, wait for them, and
// release the slot to the producer.
template <int NT, int SLOT, bool kTwoChains>
__device__ __forceinline__ void wg_stage(const WgGrp& G, bool has_next, uint4& q, uint32_t& sw, uint32_t (&A)[16],
                                         float* acc, float* acc2, int lane) {
  uint4 qn = q;
  uint32_t swn = sw;
  if (has_next) {
    const bool same = SLOT + 1 < kUnroll;
    const uint8_t* wn = same ? G.wl + (SLOT + 1) * WG_WSLOT : G.wl_n;
    const uint8_t* sn = same ? G.sl + (SLOT + 1) * WG_WSLOT : G.sl_n;
    mbar_wait(same ? G.fb + 8 * (SLOT + 1) : G.fb_n, same ? G.par : G.par_n);
    qn = *reinterpret_cast<const uint4*>(wn);
    swn = *reinterpret_cast<const uint16_t*>(sn);
  }
  const uint32_t dlo = G.dlo + ((SLOT * WG_ASLOT) >> 4);
  wg_dequant(q, sw, A);
  wg_fence();
  // k16 step s reads slab bytes [32 s, 32 s + 32) of each row (descriptor + 2 s in 16-byte units). With two chains,
  // odd steps accumulate separately.
  float* const odd = kTwoChains ? acc2 : acc;
  wgmma_rs<NT>(acc, A[0], A[1], A[2], A[3], wg_desc64(dlo));
  wgmma_rs<NT>(odd, A[4], A[5], A[6], A[7], wg_desc64(dlo + 2));
  wgmma_rs<NT>(acc, A[8], A[9], A[10], A[11], wg_desc64(dlo + 4));
  wgmma_rs<NT>(odd, A[12], A[13], A[14], A[15], wg_desc64(dlo + 6));
  wg_commit();
  wg_wait<0>();
  if (lane == 0) mbar_arrive(G.eb + 8 * SLOT);
  q = qn;
  sw = swn;
}

template <int NT, int I, bool kTwoChains>
__device__ __forceinline__ void wg_stages(int c0, const WgGrp& G, uint4& q, uint32_t& sw, uint32_t (&A)[16], float* acc,
                                          float* acc2, int lane) {
  if constexpr (I < kUnroll) {
    wg_stage<NT, I, kTwoChains>(G, (I + 1 < kUnroll) || (c0 + kUnroll < NCH), q, sw, A, acc, acc2, lane);
    wg_stages<NT, I + 1, kTwoChains>(c0, G, q, sw, A, acc, acc2, lane);
  }
}

// Single chain, software-pipelined by k16 step (wide units): each step's A fragment is decoded while the previous
// step's wgmma runs (two 4-register A sets; wait_group 1 before a set is rewritten). Stage s's slot is released once
// its last wgmma has completed, at the first wait of stage s + 1. Same wgmmas in the same order as wg_stage, so the
// same results.
template <int NT>
__device__ __forceinline__ void wg_issue(float* acc, const uint32_t (&A)[4], uint32_t dlo) {
  wg_fence();
  wgmma_rs<NT>(acc, A[0], A[1], A[2], A[3], wg_desc64(dlo));
  wg_commit();
}
// Entry: q = this stage's weights, sg / sg8 its scales, A0 = its step 0 decoded.
template <int NT, int SLOT>
__device__ __forceinline__ void wg_stage_p(const WgGrp& G, bool has_next, bool release_prev, uint4& q,
                                           __nv_bfloat162& sg, __nv_bfloat162& sg8, uint32_t (&A0)[4],
                                           uint32_t (&A1)[4], float* acc, int lane) {
  static_assert(kUnroll == WG_ST, "the previous slot is in the same group");
  const uint32_t dlo = G.dlo + ((SLOT * WG_ASLOT) >> 4);
  // Before each decode, wait_group 1 retires the wgmma that last read the target set (two steps back).
  wg_issue<NT>(acc, A0, dlo);
  wg_wait<1>();
  if (release_prev && lane == 0) mbar_arrive(G.eb + 8 * ((SLOT + kUnroll - 1) % kUnroll));
  wg_dequant_step<1>(q, sg, sg8, A1);
  wg_issue<NT>(acc, A1, dlo + 2);
  wg_wait<1>();
  wg_dequant_step<2>(q, sg, sg8, A0);
  wg_issue<NT>(acc, A0, dlo + 4);
  wg_wait<1>();
  wg_dequant_step<3>(q, sg, sg8, A1);
  wg_issue<NT>(acc, A1, dlo + 6);
  if (has_next) {
    const bool same = SLOT + 1 < kUnroll;
    mbar_wait(same ? G.fb + 8 * (SLOT + 1) : G.fb_n, same ? G.par : G.par_n);
    q = *reinterpret_cast<const uint4*>(same ? G.wl + (SLOT + 1) * WG_WSLOT : G.wl_n);
    const uint32_t sw = *reinterpret_cast<const uint16_t*>(same ? G.sl + (SLOT + 1) * WG_WSLOT : G.sl_n);
    wg_scales(sw, sg, sg8);
    wg_wait<1>();
    wg_dequant_step<0>(q, sg, sg8, A0);
  } else {
    wg_wait<0>();
    if (lane == 0) mbar_arrive(G.eb + 8 * SLOT);
  }
}
template <int NT, int I>
__device__ __forceinline__ void wg_stages_p(int c0, const WgGrp& G, uint4& q, __nv_bfloat162& sg, __nv_bfloat162& sg8,
                                            uint32_t (&A0)[4], uint32_t (&A1)[4], float* acc, int lane) {
  if constexpr (I < kUnroll) {
    wg_stage_p<NT, I>(G, (I + 1 < kUnroll) || (c0 + kUnroll < NCH), I > 0 || c0 > 0, q, sg, sg8, A0, A1, acc, lane);
    wg_stages_p<NT, I + 1>(c0, G, q, sg, sg8, A0, A1, acc, lane);
  }
}

// One unit for this warp's tile tt: 64 stages starting at ring slot rs0 with parity rp0, then Marlin's epilogue.
// Up GEMM: tile j holds gate columns 8j + g (rows 0-7) and the matching up columns (rows 8-15); writes
// silu(gate) * up to inter (chunked like xg). Down GEMM: tile j holds output columns 16j + g, 16j + g + 8; writes out
// by pair index.
template <int NT, int MODE, bool kTwoChains>
__device__ __forceinline__ void wg_unit(const int4 ud, uint32_t abase, const uint8_t* wgen, uint32_t fullb,
                                        uint32_t emptyb, int tt, int lane, __nv_bfloat16 gs,
                                        __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ out, int Ppad,
                                        const int* __restrict__ pair_orig, uint32_t rs0, uint32_t rp0) {
  float acc[NT * 4], acc2[kTwoChains ? NT * 4 : 1];
#pragma unroll
  for (int i = 0; i < NT * 4; i++) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (kTwoChains ? NT * 4 : 1); i++) acc2[i] = 0.f;
  const uint8_t* wl = wgen + (tt * 32 + lane) * 16;
  const uint8_t* sl = wgen + 512 * WG_TPU + (tt * 32 + lane) * 2;
  const uint32_t dlo0 = wg_desc_lo(abase);
  // The caller waited on slot rs0 (it carries the unit header).
  uint4 q = *reinterpret_cast<const uint4*>(wl + rs0 * WG_WSLOT);
  uint32_t sw = *reinterpret_cast<const uint16_t*>(sl + rs0 * WG_WSLOT);
  uint32_t g0 = rs0, par = rp0;
  // Wide units (N >= 96) run the k16-pipelined stages; for narrower N a wgmma is too short to hide a decode step, and
  // the per-step waits cost more than they save.
  constexpr bool kPipelined = !kTwoChains && NT >= 12;
  __nv_bfloat162 sg, sg8;
  uint32_t A0[4], A1[4];
  if constexpr (kPipelined) {
    wg_scales(sw, sg, sg8);
    wg_dequant_step<0>(q, sg, sg8, A0);
  }
  uint32_t A[16];
#pragma unroll 1
  for (int c0 = 0; c0 < NCH; c0 += kUnroll) {
    const uint32_t g1 = (g0 + kUnroll == WG_ST) ? 0u : g0 + kUnroll;
    WgGrp G;
    G.wl = wl + g0 * WG_WSLOT;
    G.sl = sl + g0 * WG_WSLOT;
    G.fb = fullb + 8 * g0;
    G.eb = emptyb + 8 * g0;
    G.dlo = dlo0 + ((g0 * WG_ASLOT) >> 4);
    G.par = par;
    G.wl_n = wl + g1 * WG_WSLOT;
    G.sl_n = sl + g1 * WG_WSLOT;
    G.fb_n = fullb + 8 * g1;
    G.par_n = par ^ (g1 == 0 ? 1u : 0u);
    if constexpr (kPipelined)
      wg_stages_p<NT, 0>(c0, G, q, sg, sg8, A0, A1, acc, lane);
    else
      wg_stages<NT, 0, kTwoChains>(c0, G, q, sw, A, acc, acc2, lane);
    g0 = g1;
    par = G.par_n;
  }
  if constexpr (kTwoChains) {
#pragma unroll
    for (int i = 0; i < NT * 4; i++) acc[i] = acc[i] + acc2[i];
  }
  const int g = lane >> 2, t = lane & 3;
  const int j = ud.y * WG_TPU + tt, p0 = ud.z, ntok = ud.w;
  if (MODE == 1) {
    // Column 8j + g of inter = K of the down GEMM's stage j >> 3: BF16 pair 4 (j & 7) + (g >> 1) of the stage, i.e.
    // logical unit 4 (j & 1) + (g >> 1), word (j & 7) >> 1. Lanes g and g ^ 1 exchange values so each stores one
    // BF16x2 (columns g & ~1, g | 1) of one token.
    const int odd = g & 1;
    const int ub = 4 * (j & 1) + (g >> 1);
    uint8_t* ib = reinterpret_cast<uint8_t*>(inter) + ((size_t)(j >> 3) * Ppad + p0) * 128 + 4 * ((j & 7) >> 1);
#pragma unroll
    for (int n8 = 0; n8 < NT; n8++) {
      float v[2];
#pragma unroll
      for (int h = 0; h < 2; h++) {
        // Marlin's epilogue on gate and up, then SGLang's silu_and_mul arithmetic.
        const __nv_bfloat16 gt = marlin_round(acc[4 * n8 + h], gs), up = marlin_round(acc[4 * n8 + 2 + h], gs);
        v[h] = apply_activation_f32<ActivationKind::kSiLU>(__bfloat162float(gt)) * __bfloat162float(up);
      }
      const float recv = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
      const int n = 8 * n8 + 2 * t + odd;
      if (n < ntok) {
        const __nv_bfloat162 b = __floats2bfloat162_rn(odd ? recv : v[0], odd ? v[1] : recv);
        *reinterpret_cast<__nv_bfloat162*>(ib + (size_t)n * 128 + ((ub ^ (n & 7)) << 4)) = b;
      }
    }
  } else {
    const int col = 16 * j + g;
#pragma unroll
    for (int n8 = 0; n8 < NT; n8++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int n = 8 * n8 + 2 * t + h;
        if (n < ntok) {
          __nv_bfloat16* yb = out + (size_t)pair_orig[p0 + n] * KDIM + col;
          yb[0] = marlin_round(acc[4 * n8 + h], gs);
          yb[8] = marlin_round(acc[4 * n8 + 2 + h], gs);
        }
      }
    }
  }
}

// Gather in the up GEMM: CTA b copies pairs [b P / G, (b + 1) P / G) of the chunk-ordered pair list (expert rank
// order, then pair within the expert) from the hidden states into xg, and adds the number of rows it wrote for each
// token chunk to that chunk's gather counter (release; the reader acquires it before its bulk copies). Row
// information is computed lane-parallel (lane j = row j of a 32-row batch) in every consumer warp; all 512 consumer
// threads then copy each row (thread: stage ctid >> 3, 16-byte unit ctid & 7), 4 rows' loads in flight at a time.
__device__ __forceinline__ void wg_gather(const uint32_t* __restrict__ x, const int* __restrict__ meta,
                                          const int* __restrict__ pair_tok, uint4* __restrict__ xg,
                                          int* __restrict__ ctr, int Ppad, int ctid) {
  const int lane = ctid & 31;
  const int nE = meta[0];
  const int4 te = *reinterpret_cast<const int4*>(meta + TAB_OFF + 4 * lane);  // in range for every lane; masked
  const bool active = lane < nE;
  const int cnt = active ? te.z : 0, nch = active ? (te.w & 0xFFFF) : 0;
  // Inclusive prefixes, in rank order, of the pair counts and of the chunk counts.
  int qend = cnt, cend = nch;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, qend, o), w = __shfl_up_sync(0xffffffffu, cend, o);
    if (lane >= o) {
      qend += v;
      cend += w;
    }
  }
  const int ccum = cend - nch;
  const uint32_t P = (uint32_t)__shfl_sync(0xffffffffu, qend, 31);
  if (!active) qend = 0x7fffffff;  // keeps the 32 lanes sorted for the search below
  const uint32_t G = gridDim.x, b = blockIdx.x;
  const uint32_t qb = (b * P) / G, qe = ((b + 1) * P) / G;
  const int u = ctid & 7, c = ctid >> 3;
  for (uint32_t q0 = qb; q0 < qe; q0 += 32) {
    const int R = (int)min(32u, qe - q0);
    const int q = (int)q0 + lane;
    int r = 0;  // rank of row q: the number of ranks whose pairs end at or before q
#pragma unroll
    for (int s = 16; s > 0; s >>= 1)
      if (__shfl_sync(0xffffffffu, qend, r + s - 1) <= q) r += s;
    const int off_r = __shfl_sync(0xffffffffu, te.y, r), qend_r = __shfl_sync(0xffffffffu, qend, r);
    const int cnt_r = __shfl_sync(0xffffffffu, cnt, r), w_r = __shfl_sync(0xffffffffu, te.w, r);
    const int cc_r = __shfl_sync(0xffffffffu, ccum, r);
    const bool valid = lane < R;
    const int i = q - (qend_r - cnt_r);  // pair within the expert
    const int p = off_r + i;
    const uint32_t nc = valid ? (uint32_t)(w_r >> 16) : 1u;
    const int chunk = cc_r + (int)((uint32_t)i / nc);
    const int tok = valid ? pair_tok[p] : 0;
    for (int j0 = 0; j0 < R; j0 += 4) {
      uint4 v[4];
      int pj[4], r8j[4];
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {
        const int j = (j0 + jj) & 31;
        const int tj = __shfl_sync(0xffffffffu, tok, j);
        pj[jj] = __shfl_sync(0xffffffffu, p, j);
        r8j[jj] = __shfl_sync(0xffffffffu, i, j) & 7;
        if (j0 + jj < R) {
          const uint32_t* src = x + (size_t)tj * (KDIM / 2) + c * 32;
          v[jj] = make_uint4(src[u], src[u + 8], src[u + 16], src[u + 24]);
        }
      }
#pragma unroll
      for (int jj = 0; jj < 4; jj++)
        if (j0 + jj < R) xg[((size_t)c * Ppad + pj[jj]) * 8 + (u ^ r8j[jj])] = v[jj];
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    named_bar_sync(2, 128 * kConsumerGroups);
    {
      // Rows are in chunk order, so a chunk's rows in this batch are consecutive lanes: one release per chunk
      // segment, by consumer warp 0. The shuffle and ballot run in every consumer warp (inside the ctid < 32 branch
      // they cost warp convergence for the rest of the kernel).
      const int prev = __shfl_up_sync(0xffffffffu, chunk, 1);
      const bool start = valid && (lane == 0 || prev != chunk);
      const uint32_t starts = __ballot_sync(0xffffffffu, start);
      if (start && ctid < 32) {
        const uint32_t later = starts & ~((2u << lane) - 1u);
        const int endj = later ? __ffs(later) - 1 : R;
        asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(ctr + WG_GFLAGS_OFF + chunk), "r"(endj - lane)
                     : "memory");
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------- GEMM kernel
// Empty kernel for wg_fits' cooperative-launch check (same block and shared-memory size as the GEMM kernels).
__global__ void __launch_bounds__(WG_THREADS, 1) wg_probe_kernel() {}

// MODE 1: act = xg (gathered here from x), writes inter. MODE 2: act = inter, writes out. RB: 256-row blocks per
// expert (32 for the up GEMM, 16 for the down GEMM).
template <int MODE, bool kTwoChains, bool kWide>
__global__ void __launch_bounds__(WG_THREADS, 1) wg_gemm_kernel(const uint8_t* __restrict__ Wst, const uint8_t* __restrict__ Sst,
                                                               const __nv_bfloat16* __restrict__ gsc,
                                                               const uint8_t* __restrict__ act, const int* __restrict__ meta,
                                                               int* __restrict__ ctr, __nv_bfloat16* __restrict__ inter,
                                                               __nv_bfloat16* __restrict__ out, int RB, int Ppad, int Pmax,
                                                               const uint32_t* __restrict__ x,
                                                               const int* __restrict__ pair_tok,
                                                               const int* __restrict__ pair_orig,
                                                               const int64_t* __restrict__ slots) {
  extern __shared__ uint8_t wg_smem_raw[];
  __shared__ int4 s_tab[32];
  __shared__ int s_cum[33];
  __shared__ int s_ccum[33];
  __shared__ __align__(8) uint64_t s_full[WG_ST + 1];  // [WG_ST]: one-shot barrier of the first unit's ring fill
  __shared__ __align__(8) uint64_t s_empty[WG_ST];
  __shared__ int4 s_hdr[WG_ST];
  __shared__ int4 s_unit[2];
  // The up GEMM follows prep: each role waits for it (and then triggers the down GEMM) where it first needs prep's
  // output. The down GEMM triggers at once (nothing waits on it within the stage).
  if (MODE == 2) pdl_trigger();
  const uint32_t raw = smem_u32(wg_smem_raw);
  // dynamic shared memory: [WG_ST activation slots][WG_ST weight slots], 1024-byte aligned (128-byte swizzle)
  const uint32_t abase = (raw + 1023u) & ~1023u;
  const uint8_t* wgen = wg_smem_raw + (abase - raw) + WG_ST * WG_ASLOT;
  const uint32_t wbase = abase + WG_ST * WG_ASLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2;
  const uint32_t fullb = smem_u32(s_full), emptyb = opaque_u32(smem_u32(s_empty));
  if (tid == 0) {
    for (int i = 0; i < WG_ST; i++) {
      mbar_init(fullb + 8 * i, 1);
      mbar_init(emptyb + 8 * i, 4 * kConsumerGroups);
    }
    mbar_init(fullb + 8 * WG_ST, kProducerWarps);
    fence_barrier_init();
  }
  if (MODE == 1 && warp == 1) {
    // Hidden rows into L2 while prep runs (they were complete before prep started).
    const int M = Pmax / 8;  // the host requires top_k == 8
    for (int t = (int)blockIdx.x + lane * (int)gridDim.x; t < M; t += 32 * (int)gridDim.x)
      bulk_pf_l2(x + (size_t)t * (KDIM / 2), KDIM * 2);
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<kProducerRegs<kWide>>();
    if (warp < kProducerWarps)
      wg_producer<MODE>(Wst, Sst, act, meta, ctr, RB, Ppad, abase, wbase, fullb, emptyb, s_hdr, s_tab, s_cum, s_ccum,
                        s_unit, warp, lane, slots);
    return;
  }
  if constexpr (kWide)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs<true>));
  else
    setmaxnreg_dec<kConsumerRegs<false>>();
  const int tt = 4 * (wg - 1) + (warp & 3);  // this warp's tile within a unit
  if (MODE == 1) {
    pdl_wait();
    pdl_trigger();
    wg_gather(x, meta, pair_tok, reinterpret_cast<uint4*>(const_cast<uint8_t*>(act)), ctr, Ppad, tid - 128);
  }
  uint32_t rk = 0;  // ring position of the current unit's first stage (as the producer's kbase)
  for (;;) {
    const uint32_t rs0 = rk % WG_ST, rp0 = (rk / WG_ST) & 1u;
    mbar_wait(fullb + 8 * rs0, rp0);
    const int4 ud = s_hdr[rs0];
    if (ud.x < 0) break;
    const __nv_bfloat16 gs = slot_gscale(gsc, slots, ud.x & 0xFF);
#define WG_UNIT(NTV) \
  wg_unit<NTV, MODE, kTwoChains>(ud, abase, wgen, fullb, emptyb, tt, lane, gs, inter, out, Ppad, pair_orig, rs0, rp0)
    // wgmma N = chunk rows rounded up to 8; 33-64 rows run N = 64 (columns past the rows are dropped). Two chains
    // hold twice the accumulators, so their chunks are at most kTwoChainTokens rows (wider accumulators make ptxas
    // serialize the wgmmas).
    switch ((ud.w + 7) >> 3) {
      case 1: WG_UNIT(1); break;
      case 2: WG_UNIT(2); break;
      case 3: WG_UNIT(3); break;
      case 4: WG_UNIT(4); break;
      case 5:
      case 6:
      case 7:
      case 8:
        if constexpr (!kTwoChains) WG_UNIT(8);
        break;
      case 9:
      case 10:
      case 11:
      case 12:
        if constexpr (kWide) WG_UNIT(12);
        break;
      default:
        if constexpr (kWide) WG_UNIT(16);
        break;
    }
#undef WG_UNIT
    if (MODE == 1) {
      // This unit's inter rows are written: count it for its token chunk. bar.sync orders every consumer thread's
      // stores before thread 128's fence and release; the reader's acquire is followed by fence.proxy.async.
      asm volatile("fence.proxy.async.global;" ::: "memory");
      named_bar_sync(3, 128 * kConsumerGroups);
      if (tid == 128) {
        __threadfence();
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(ctr + kChunkFlags + (ud.x >> 8)) : "memory");
      }
    }
    rk += NCH;
  }
}
