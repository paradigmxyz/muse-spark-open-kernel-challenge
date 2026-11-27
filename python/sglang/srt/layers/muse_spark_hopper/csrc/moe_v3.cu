// moe_v3: the routed NVFP4 experts of MoE calls of up to moe.MAX_TOKENS tokens (moe.py), on Hopper (sm_90a):
//   gemm_dp_kernel, K1 then K2 in one persistent launch:
//     K1: inter[slot] = silu(gate) * up, gate | up = x[token(slot)] W13[e]^T (BF16)
//     K2: y[slot] += inter[slot] W2[e]^T over the piece's range of K (FP32; y is zero on entry)
//   combine3v3_kernel, K3: out[t] = sum over t's local routes of w * rmsnorm(y[slot] * gs2 * (1 + nw)); y zeroed again
// A slot: a route's position with this GPU's routes sorted by local expert, then route id (token * 8 + k). The bank:
// r3.py. Decoding (Marlin's trick, vLLM / SGLang, Apache-2.0): a masked shift of the lane's word puts each code into
// a BF16 as its value x 2^-126, the block scale as BF16 x 2^119 brings the product into range exactly, and the FP32
// tensor scale x 2^7 multiplies the FP32 results.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace muse_moe3 {

// Fixed shapes (moe.py checks them)
constexpr int kLocal = 32;
constexpr int kTopK = 8;
constexpr int kMaxRoutes = 2304;
constexpr int kMaxChunks = kLocal + kMaxRoutes / 8;
constexpr int kH = 4096, kI = 4096;
// The counters (int32 [kCounters], zero between calls: the kernels reset what they use):
//   [0, kCounters1)         K1's finished pieces per (chunk, tile pair), when K1 runs in pieces
//   [kCounters1, kWork)     unused
//   kWork + 0 / 1 / 4 / 8   the item queue, gemm_dp_kernel's finished CTAs, K3's finished tokens, a flag K3 clears
//   kReady + chunk          K1's finished tile pairs of the chunk (K2 copies its rows at PAIRS1)
//   kDone2 + chunk          K2's completion count of the chunk (K3 waits for done_target)
//   kRtFlag, kRtBuf         the routing table K1's CTA 0 publishes for K3, and its flag
constexpr int kCounters1 = kMaxChunks * (kI / 16);
constexpr int kWork = kCounters1 + kMaxChunks * (kH / 32);
constexpr int kReady = kWork + 16;
constexpr int kPoolReady = kWork + 8;
constexpr int kDone2 = kReady + kMaxChunks;
constexpr int kEcUnit = 32;  // K2's completion count of a chunk's unit, split over its pieces
constexpr int kTileBytes = 576;

// The routing every CTA computes in shared memory; ord: the experts in queue order (by id, or LPT: most-routed first).
struct Routing {
  int chunk_base[kLocal + 1];
  int n_chunks;
  int total;
  short chunk_expert[kMaxChunks];
  short chunk_first[kMaxChunks];
  short chunk_count[kMaxChunks];

  short ord[kLocal];
  short ord_chunk[kLocal + 1];
  short slot_route[kMaxRoutes];
};

// The published routing table: a flag (1: published), then the table up to its slot list, 16-byte aligned.
constexpr int kRtFlag = kDone2 + kMaxChunks;
constexpr int kRtBuf = kRtFlag + 4;
constexpr int kRtInts = (int)((offsetof(Routing, slot_route) + 15) / 16 * 4);

constexpr int kCounters = kRtBuf + kRtInts;
static_assert(kRtBuf % 4 == 0, "moe: routing table alignment");

template <int N>
struct IntC {
  static constexpr int value = N;
};

// PTX wrappers
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT;\n"
      "}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar,
                                         uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void cp_async16_nohint(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}

// Cross-CTA signals: a release add publishes the warp's prior writes (ordered before it by a __syncwarp), an
// acquire-release add also orders the reads after it. Cheaper than __threadfence().
__device__ __forceinline__ void red_add_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ int atom_add_acq_rel(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

// scale_rows: k16 step i's scales for rows g, g + 8 as BF16 x 2^119 (k16 = 16 passed in, so it stays on the FMA pipe).
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  __nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __bfloat162bfloat162(__low2bfloat16(sv)));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  __nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __bfloat162bfloat162(__high2bfloat16(sv)));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t scale_rows(uint2 s, int i, uint32_t k16) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(s.x), "r"(s.y), "r"(0xC480u + 0x1111u * i));
  return r * k16 + 0x77807780u;
}

struct TileScales {
  uint2 v;
  __device__ __forceinline__ void load(const unsigned char* area, int g) {
    v = *reinterpret_cast<const uint2*>(area + g * 8);
  }
  __device__ __forceinline__ uint32_t get(int i, uint32_t k16) const { return scale_rows(v, i, k16); }
};

__device__ __forceinline__ void dequant_tile(uint32_t q, uint32_t sc, uint32_t (&a)[4]) {
  constexpr uint32_t kMask = 0x81C081C0u;
  const uint32_t c2 = q << 2, c6 = q << 6, c8 = __funnelshift_l(q, q, 8), c12 = __funnelshift_l(q, q, 12);
  a[0] = hmul2_lo(c6 & kMask, sc);
  a[1] = hmul2_hi(c12 & kMask, sc);
  a[2] = hmul2_lo(c2 & kMask, sc);
  a[3] = hmul2_hi((q & 0x81808180u) | (c8 & 0x00400040u), sc);
}

// Deterministic routing: slots sorted by local expert, then route id, in chunks of <= CH slots, independent of the
// warp count. scratch: >= kRoutingScratch bytes of shared memory, free until the routing is done.
constexpr int kRoutingScratch = kMaxRoutes + 32 * kLocal * 4 + kMaxRoutes * 4;

__device__ __forceinline__ void routing_from_ex(int R, int CH, Routing& rt, unsigned char* scratch, bool lpt);

// K1's L2 prefetch while it routes (pf_s0 > 0), so the producers' first copies hit L2.
struct StagePf {
  const uint8_t* w;
  int stages, groups, q, bytes, ef;
};

__device__ __forceinline__ void prefetch_stages(const unsigned char* ex, int R, StagePf pf, int lane) {
  unsigned m = 0;
  for (int i = lane; i < R / 4; i += 32) {
    const unsigned v = reinterpret_cast<const unsigned*>(ex)[i];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const unsigned e = (v >> (8 * b)) & 0xFFu;
      if (e < (unsigned)kLocal) m |= 1u << e;
    }
  }
  m = __reduce_or_sync(0xffffffffu, m);
  const int n = __popc(m) * pf.groups;
  uint64_t pol = 0;
  if (pf.ef) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  for (int i = (int)blockIdx.x + lane * (int)gridDim.x; i < n * pf.stages; i += 32 * (int)gridDim.x) {
    const int q = i / n, j = i - q * n, k = j / pf.groups, grp = j - k * pf.groups;
    const uint8_t* src = pf.w + ((size_t)(__fns(m, 0, k + 1) * pf.groups + grp) * pf.q + q) * pf.bytes;
    if (pf.ef)
      asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(src), "r"(pf.bytes), "l"(pol));
    else
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(pf.bytes));
  }
}

__device__ void compute_routing(const int* __restrict__ topk_ids, int R, int local_start, int CH, Routing& rt,
                                unsigned char* scratch, bool lpt = false, StagePf pf = {}) {
  const int tid = threadIdx.x;
  unsigned char* ex = scratch;
  int* wcnt = reinterpret_cast<int*>(scratch + kMaxRoutes);
  unsigned* masks = reinterpret_cast<unsigned*>(wcnt + 32 * kLocal);
  auto local_of = [&](int id) {
    const int e = id - local_start;
    return e >= 0 && e < kLocal ? (unsigned)e : 0xFFu;
  };
  for (int i = tid; i < (R + 31) / 32 * 8; i += blockDim.x) reinterpret_cast<int4*>(masks)[i] = make_int4(0, 0, 0, 0);

  if ((reinterpret_cast<uintptr_t>(topk_ids) & 15) == 0 && (R & 3) == 0) {
    const int4* ids4 = reinterpret_cast<const int4*>(topk_ids);
    const int R4 = R >> 2;
    for (int i0 = tid; i0 < R4; i0 += 4 * blockDim.x) {
      int4 v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (i0 + k * (int)blockDim.x < R4) v[k] = __ldg(ids4 + i0 + k * blockDim.x);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int i = i0 + k * blockDim.x;
        if (i < R4)
          reinterpret_cast<unsigned*>(ex)[i] =
              local_of(v[k].x) | local_of(v[k].y) << 8 | local_of(v[k].z) << 16 | local_of(v[k].w) << 24;
      }
    }
  } else {
    for (int r = tid; r < R; r += blockDim.x) ex[r] = (unsigned char)local_of(topk_ids[r]);
  }
  __syncthreads();
  if (pf.stages > 0 && (tid >> 5) == (int)(blockDim.x >> 5) - 1) prefetch_stages(ex, R, pf, tid & 31);
  routing_from_ex(R, CH, rt, scratch, lpt);
}

__device__ __forceinline__ void routing_from_ex(int R, int CH, Routing& rt, unsigned char* scratch, bool lpt) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  unsigned char* ex = scratch;
  int* wcnt = reinterpret_cast<int*>(scratch + kMaxRoutes);
  unsigned* masks = reinterpret_cast<unsigned*>(wcnt + 32 * kLocal);
  const int seg = ((R + nw - 1) / nw + 31) & ~31;
  const int r_lo = warp * seg, r_hi = min(R, r_lo + seg);
  const unsigned lt = (1u << lane) - 1u;
#pragma unroll 4
  for (int r0 = r_lo; r0 < r_hi; r0 += 32) {
    const int r = r0 + lane;
    const unsigned e = r < r_hi ? ex[r] : 0xFFu;
    if (e < (unsigned)kLocal) atomicOr(masks + r0 + e, 1u << lane);
  }
  __syncwarp();
  unsigned cnt = 0;
#pragma unroll 4
  for (int r0 = r_lo; r0 < r_hi; r0 += 32) cnt += __popc(masks[r0 + lane]);
  wcnt[warp * kLocal + lane] = cnt;
  __syncthreads();
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < nw; ++w) c += wcnt[w * kLocal + lane];
    const int chb = CH < 0 ? -CH : CH, che = CH < 0 && c > chb ? 2 * chb : chb;
    const int nc = (c + che - 1) / che;

    int packed = c << 16 | nc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, packed, o);
      if (lane >= o) packed += v;
    }
    const int incl = packed >> 16, nc_incl = packed & 0xFFFF, base = incl - c;
    for (int i = 0; i < nc; ++i) {
      const int idx = nc_incl - nc + i;
      rt.chunk_expert[idx] = (short)lane;
      rt.chunk_first[idx] = (short)(base + i * che);
      rt.chunk_count[idx] = (short)min(che, c - i * che);
    }
    rt.chunk_base[lane + 1] = nc_incl;
    if (lane == 0) rt.chunk_base[0] = 0;
    if (lane == 31) {
      rt.n_chunks = nc_incl;
      rt.total = incl;
    }

    if (lpt) {
      const unsigned key = (unsigned)c << 5 | (31u - lane);
      unsigned gt = 0, eq = 0xffffffffu;
#pragma unroll
      for (int b = 13; b >= 0; --b) {
        const unsigned plane = __ballot_sync(0xffffffffu, (key >> b) & 1u);
        if ((key >> b) & 1u) {
          eq &= plane;
        } else {
          gt |= eq & plane;
          eq &= ~plane;
        }
      }
      rt.ord[__popc(gt)] = (short)lane;
      __syncwarp();
      const int nc_r = __shfl_sync(0xffffffffu, nc, rt.ord[lane]);
      int incl_r = nc_r;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl_r, o);
        if (lane >= o) incl_r += v;
      }
      rt.ord_chunk[lane] = (short)(incl_r - nc_r);
    } else {
      rt.ord[lane] = (short)lane;
      rt.ord_chunk[lane] = (short)(nc_incl - nc);
    }
    if (lane == 31) rt.ord_chunk[kLocal] = (short)nc_incl;
    int b = base;
    for (int w = 0; w < nw; ++w) {
      const int v = wcnt[w * kLocal + lane];
      wcnt[w * kLocal + lane] = b;
      b += v;
    }
  }
  __syncthreads();

  unsigned next = wcnt[warp * kLocal + lane];
#pragma unroll 4
  for (int r0 = r_lo; r0 < r_hi; r0 += 32) {
    const int r = r0 + lane;
    const unsigned e = r < r_hi ? ex[r] : 0xFFu;
    const unsigned mine = masks[r0 + lane];
    const unsigned slot0 = __shfl_sync(0xffffffffu, next, e & 31u);
    if (e < (unsigned)kLocal) rt.slot_route[slot0 + __popc(masks[r0 + e] & lt)] = (short)r;
    next += __popc(mine);
  }
  __syncthreads();
}

// K1's CTA 0 publishes its routing table for K3: copy, CTA barrier, release add on the flag.
__device__ void publish_routing(const Routing& rt, int* counters) {
  const int4* src = reinterpret_cast<const int4*>(&rt);
  int4* dst = reinterpret_cast<int4*>(counters + kRtBuf);
  for (int i = threadIdx.x; i < kRtInts / 4; i += blockDim.x) dst[i] = src[i];
  __syncthreads();
  if (threadIdx.x == 0) red_add_release(counters + kRtFlag, 1);
}

// Work unit u -> (chunk, tile-pair group, split), by expert in queue order: an expert's chunks reuse its weights in L2.
struct Unit {
  int chunk, grp, s;
};

__device__ __forceinline__ Unit decode_unit(const Routing& rt, int u, int groups, int S) {
  const int per_chunk = groups * S;
  int i = 0;
#pragma unroll 1
  while (rt.ord_chunk[i + 1] * per_chunk <= u) ++i;
  const int e = rt.ord[i];
  const int base = rt.chunk_base[e], nc = rt.chunk_base[e + 1] - base;
  const int local = u - rt.ord_chunk[i] * per_chunk;
  const int rest = local / nc;
  return {base + (local - rest * nc), rest / S, rest % S};
}

// One GEMM's arguments (gemm_dp_kernel takes K1's and K2's); the fields without a comment are not read.
struct Params {
  const int* topk_ids;       // [M][8] global expert ids
  int M, local_start;        // tokens; this rank's first expert
  const __nv_bfloat16* act;  // K1: x [M][4096]; K2: inter
  const uint8_t* w;          // the bank: w13 / w2
  const float* gs;           // [32] tensor scales
  float* part;               // K1: partials [S][R_cap][2 x 4096] (S > 1); K2: y [R_cap][4096], added into
  int* counters;             // [kCounters]
  __nv_bfloat16* inter;      // K1's output [R_cap][4096]
  int* pos;                  // [8 M]: each route's slot, -1 for another rank's expert (K3 reads it)
  int S, R_cap;              // pieces of K (see gemm_dp_kernel); inter's rows
  long long* stats;
  uint32_t k16;              // 16 (see scale_rows)
  int* work;                 // counters + kWork
  const uint8_t* w2_pf;
  size_t pf_bytes;

  const float* topk_w;
  const __nv_bfloat16* nw;
  __nv_bfloat16* out;
  float eps;
  int red;
  int split_all;  // every unit in S pieces
  int lpt;        // the experts in LPT order
  int br;
  int pub_rt, load_rt;
  int pre_ring;
  int pre_rt;
  const float* rnorm;
  float rn_eps;
  int pf_s0, pf_ef;  // K1's L2 prefetch while it routes: stages, evict_first
  int epi;
  const uint8_t* w2;
  const float* gs1;
};

// Named barrier 1 over the CW consumer warps.
__device__ __forceinline__ void consumer_sync(int cons) { asm volatile("bar.sync 1, %0;" ::"r"(cons) : "memory"); }

// gemm_dp_kernel's shared memory: the routing table, full / empty mbarriers and a header a stage, then the ring (the
// routing's scratch) of STAGES stages [CW pairs x KS k-groups of weights | 8 TB rows of KS x 64 BF16, pitch + 16 B].
template <int TB, int CW, int KS, int STAGES>
struct Layout {
  static constexpr int kTile = kTileBytes, kPair = 2 * kTileBytes;
  static constexpr int kRowBytes = KS * 128 + 16;
  static constexpr int kWeightBytes = CW * KS * kPair;
  static constexpr int kStageBytes = kWeightBytes + TB * 8 * kRowBytes;
  static constexpr int kRoutingBytes = (sizeof(Routing) + 127) & ~127;
  static constexpr int kBarrierBytes = 2 * STAGES * 8;
  static constexpr int kRingOffset = (kRoutingBytes + kBarrierBytes + 127) & ~127;
  static constexpr int kSmemBytes = kRingOffset + STAGES * kStageBytes;
  static_assert(STAGES * kStageBytes >= kRoutingScratch, "moe: routing scratch");
};

// K1 and K2 in one persistent launch, items claimed in order from one queue (p1.work), all of K1's first: a K2 item's
// rows are copied once K1 has finished its chunk (ready[chunk] == PAIRS1: an acquire load, then a proxy fence for the
// async copies), so any number of resident CTAs finishes. K2's pieces add into y (red.add) and count kDone2[chunk],
// which K3 waits for. Every wait traps after 2^24 polls, so a fault fails the launch instead of hanging the GPU.
template <int TB, int CW, int KS, int STAGES, int MINB, bool SPEC_TB>
__global__ void __launch_bounds__((CW + 1) * 32, MINB) gemm_dp_kernel(Params p1, Params p2) {
  static_assert(!SPEC_TB || TB > 1, "moe: SPEC_TB needs more than one token block");
  using L = Layout<TB, CW, KS, STAGES>;
  static_assert(kH == kI, "moe: both GEMMs reduce over 4096");
  constexpr int K = kH;
  constexpr int CH = TB * 8;
  constexpr int Q = K / (64 * KS);
  constexpr int PAIRS1 = kI / 16, PAIRS2 = kH / 32;
  constexpr int G1 = PAIRS1 / CW, G2 = PAIRS2 / CW;
  constexpr int kFullCount = 33;
  constexpr int NA = TB == 1 && KS >= 2 ? 2 : 1;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  Routing& rt = *reinterpret_cast<Routing*>(smem_raw);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem_raw + L::kRoutingBytes);
  uint64_t* empty = full + STAGES;
  int2* hdr = reinterpret_cast<int2*>(empty + STAGES);
  unsigned char* ring = smem_raw + ((L::kRingOffset + STAGES * 8 + 127) & ~127);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  if (threadIdx.x == 0) {
    for (int i = 0; i < STAGES; ++i) {
      mbar_init(full + i, kFullCount);
      mbar_init(empty + i, CW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  int first = 0;
  if (threadIdx.x == CW * 32) first = atomicAdd(p1.work, 1);
  const int R = p1.M * kTopK;
  compute_routing(p1.topk_ids, R, p1.local_start, CH, rt, ring, p1.lpt,
                  StagePf{p1.w, p1.pf_s0, G1, Q, L::kWeightBytes, p1.pf_ef});
  if (blockIdx.x == 0) {
    for (int r = threadIdx.x; r < R; r += blockDim.x) p1.pos[r] = -1;
    __syncthreads();
    for (int s = threadIdx.x; s < rt.total; s += blockDim.x) p1.pos[rt.slot_route[s]] = s;
    __syncthreads();
    publish_routing(rt, p1.counters);
  }
  const int G = gridDim.x;
  const int nu1 = rt.n_chunks * G1, nu2 = rt.n_chunks * G2;

  // Pieces of K: S1 for K1; for K2, S2 > 0, or 2 or -S2, whichever fills the grid's waves better.
  const int TS1 = p1.S > 1 ? p1.S : 1;
  const int TS2 = p2.S > 0 ? p2.S
                           : (nu2 * 2 + G - 1) / G * -p2.S <= (nu2 * -p2.S + G - 1) / G * 2 ? 2 : -p2.S;
  const int ns1 = TS1 <= 1 ? 0 : p1.split_all || nu1 * 4 <= G * 3 ? nu1 : (G + TS1 - 1) / TS1;
  const int ns2 = TS2 <= 1 ? 0 : p2.split_all || nu2 * 4 <= G * 3 ? nu2 : (G + TS2 - 1) / TS2;
  const int nf1 = nu1 - ns1, nf2 = nu2 - ns2;
  const int ni1 = nf1 + ns1 * TS1, n_items = ni1 + nf2 + ns2 * TS2;

  auto item_info = [&](int item, bool& up, int& u, int& q0, int& q1, int& piece, int& TS) {
    up = item < ni1;
    const int nf = up ? nf1 : nf2, local = up ? item : item - ni1;
    TS = up ? TS1 : TS2;
    if (local < nf) {
      u = local, q0 = 0, q1 = Q, piece = -1;
    } else {
      const int r = local - nf, QP = Q / TS;
      u = nf + r / TS, piece = r % TS, q0 = piece * QP, q1 = q0 + QP;
    }
  };
  int* const ready = p1.counters + kReady;

  // Producer warp: a header a stage tells the consumers its item and k-group (item -1 ends them).
  if (warp == CW) {

    const uint64_t stream = policy_evict_first();
    int ready_chunk = -1;
    int it = 0;
    int next = first;
    for (;;) {
      const int item = __shfl_sync(0xffffffffu, next, 0);
      if (item >= n_items) {
        const int slot = it % STAGES, round = it / STAGES;
        if (round > 0) mbar_wait(empty + slot, (round - 1) & 1);
        if (lane == 0) {
          hdr[slot] = make_int2(-1, 0);
          mbar_arrive_n(full + slot, kFullCount);
        }
        break;
      }
      bool up;
      int u, q0, q1, piece, TS;
      item_info(item, up, u, q0, q1, piece, TS);
      const auto [chunk, grp, s_] = decode_unit(rt, u, up ? G1 : G2, 1);
      const int e = rt.chunk_expert[chunk], first = rt.chunk_first[chunk], cnt = rt.chunk_count[chunk];
      const uint8_t* wsrc = (up ? p1.w : p2.w) + (size_t)(e * (up ? G1 : G2) + grp) * Q * L::kWeightBytes;
      const __nv_bfloat16* act = up ? p1.act : p2.act;

      constexpr int PRR = KS * 8, RPL = (CH * PRR + 31) / 32;
      const unsigned char* rsrc[RPL];
#pragma unroll
      for (int i = 0; i < RPL; ++i) {
        const int t = lane / PRR + i * (32 / PRR);
        const int row = t < cnt ? (up ? rt.slot_route[first + t] / kTopK : first + t) : 0;
        rsrc[i] = reinterpret_cast<const unsigned char*>(act + (size_t)row * K) + (lane % PRR) * 16;
      }

      auto copy_rows = [&](int q, int slot) {
        unsigned char* dst = ring + slot * L::kStageBytes + L::kWeightBytes + (lane / PRR) * L::kRowBytes + (lane % PRR) * 16;
        const size_t qoff = (size_t)q * KS * 128;
#pragma unroll
        for (int i = 0; i < RPL; ++i)
          if (lane / PRR + i * (32 / PRR) < cnt) cp_async16_nohint(dst + i * (32 / PRR) * L::kRowBytes, rsrc[i] + qoff);
        cp_async_arrive(full + slot);
      };

      int npend = 0, pq = 0, pit = 0;

      auto flush_pending = [&]() {
        if (lane == 0) {
          for (int spins = 0;; ++spins) {
            int v;
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ready + chunk) : "memory");
            if (v >= PAIRS1) break;
            if (spins == (1 << 24)) __trap();
            __nanosleep(64);
          }
        }
        __syncwarp();
        asm volatile("fence.proxy.async.global;" ::: "memory");
        ready_chunk = chunk;
        for (int i = 0; i < npend; ++i) copy_rows(pq + i, (pit + i) % STAGES);
        npend = 0;
      };
      for (int q = q0; q < q1; ++q, ++it) {
        const int slot = it % STAGES, round = it / STAGES;
        if (npend == STAGES) flush_pending();
        if (round > 0) mbar_wait(empty + slot, (round - 1) & 1);

        if (lane == 0 && q == max(q0, q1 - 2)) next = atomicAdd(p1.work, 1);
        if (lane == 0) {
          hdr[slot] = make_int2(item, q);
          mbar_expect_tx(full + slot, L::kWeightBytes);
        }
        __syncwarp();
        unsigned char* st = ring + slot * L::kStageBytes;
        if (lane == 0) bulk_g2s(st, wsrc + (size_t)q * L::kWeightBytes, L::kWeightBytes, full + slot, stream);
        if (!up && chunk != ready_chunk) {
          int v = 0;
          if (lane == 0) asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ready + chunk) : "memory");
          v = __shfl_sync(0xffffffffu, v, 0);
          if (v < PAIRS1) {
            if (npend == 0) pq = q, pit = it;
            ++npend;
            continue;
          }
          flush_pending();
        }
        copy_rows(q, slot);
      }
      if (npend > 0) flush_pending();
    }
    return;
  }

  // Consumer warps: warp w multiplies tile pair grp * CW + w of the unit over up to TB 8-token blocks.
  const uint32_t k16 = p1.k16;
  int it = 0;
  for (;;) {
    int slot = it % STAGES;
    mbar_wait(full + slot, (it / STAGES) & 1);
    const int item = hdr[slot].x;
    if (item < 0) break;
    bool up;
    int u, q0, q1, piece, TS;
    item_info(item, up, u, q0, q1, piece, TS);
    const auto [chunk, grp, s_] = decode_unit(rt, u, up ? G1 : G2, 1);
    const int e = rt.chunk_expert[chunk], first = rt.chunk_first[chunk], cnt = rt.chunk_count[chunk];
    const int tb_rt = __shfl_sync(0xffffffffu, (cnt + 7) >> 3, 0);
    const int j = grp * CW + warp;
    float acc[NA][TB][4], acc2[NA][TB][4];
#pragma unroll
    for (int a = 0; a < NA; ++a)
#pragma unroll
      for (int tb = 0; tb < TB; ++tb)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[a][tb][i] = acc2[a][tb][i] = 0.f;
    if constexpr (SPEC_TB) {

      auto stage_loop = [&](auto nb) {
        constexpr int NB = decltype(nb)::value;
#pragma unroll 1
        for (int q = q0; q < q1; ++q, ++it) {
          slot = it % STAGES;
          if (q > q0) mbar_wait(full + slot, (it / STAGES) & 1);
          const unsigned char* st = ring + slot * L::kStageBytes;
          const unsigned char* wst = st + warp * KS * L::kPair;

          const unsigned char* xsm = st + L::kWeightBytes + (lane & 7) * L::kRowBytes + (lane >> 3) * 16;
#pragma unroll
          for (int kk = 0; kk < KS; ++kk) {
            const unsigned char* wk = wst + kk * L::kPair;
            const uint4 cw0 = *reinterpret_cast<const uint4*>(wk + lane * 16);
            const uint4 cw1 = *reinterpret_cast<const uint4*>(wk + L::kTile + lane * 16);
            TileScales sw0, sw1;
            sw0.load(wk + 512, g);
            sw1.load(wk + L::kTile + 512, g);
#pragma unroll
            for (int t2 = 0; t2 < 4; t2 += 2) {
              uint32_t bx[TB][4];
#pragma unroll
              for (int tb = 0; tb < TB; ++tb)
                if (tb < NB) ldsm_x4(bx[tb], xsm + tb * 8 * L::kRowBytes + (kk * 64 + t2 * 16) * 2);
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int t4 = t2 + h;
                uint32_t a0[4], a1[4];
                const uint32_t w0 = t4 == 0 ? cw0.x : t4 == 1 ? cw0.y : t4 == 2 ? cw0.z : cw0.w;
                const uint32_t w1 = t4 == 0 ? cw1.x : t4 == 1 ? cw1.y : t4 == 2 ? cw1.z : cw1.w;
                dequant_tile(w0, sw0.get(t4, k16), a0);
                dequant_tile(w1, sw1.get(t4, k16), a1);
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) {
                  if (tb < NB) {
                    mma_bf16(acc[kk % NA][tb], a0, bx[tb][2 * h], bx[tb][2 * h + 1]);
                    mma_bf16(acc2[kk % NA][tb], a1, bx[tb][2 * h], bx[tb][2 * h + 1]);
                  }
                }
              }
            }
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(empty + slot);
        }
      };
      if (tb_rt >= TB) stage_loop(IntC<TB>{});
      else if (TB > 3 && tb_rt == 3) stage_loop(IntC<(TB > 3 ? 3 : 1)>{});
      else if (TB > 2 && tb_rt == 2) stage_loop(IntC<(TB > 2 ? 2 : 1)>{});
      else stage_loop(IntC<1>{});
    } else {
#pragma unroll 1
      for (int q = q0; q < q1; ++q, ++it) {
        slot = it % STAGES;
        if (q > q0) mbar_wait(full + slot, (it / STAGES) & 1);
        const unsigned char* st = ring + slot * L::kStageBytes;
        const unsigned char* wst = st + warp * KS * L::kPair;

        const unsigned char* xsm = st + L::kWeightBytes + (lane & 7) * L::kRowBytes + (lane >> 3) * 16;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
          const unsigned char* wk = wst + kk * L::kPair;
          const uint4 cw0 = *reinterpret_cast<const uint4*>(wk + lane * 16);
          const uint4 cw1 = *reinterpret_cast<const uint4*>(wk + L::kTile + lane * 16);
          TileScales sw0, sw1;
          sw0.load(wk + 512, g);
          sw1.load(wk + L::kTile + 512, g);
#pragma unroll
          for (int t2 = 0; t2 < 4; t2 += 2) {
            uint32_t bx[TB][4];
#pragma unroll
            for (int tb = 0; tb < TB; ++tb)
              if (tb == 0 || tb < tb_rt) ldsm_x4(bx[tb], xsm + tb * 8 * L::kRowBytes + (kk * 64 + t2 * 16) * 2);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int t4 = t2 + h;
              uint32_t a0[4], a1[4];
              const uint32_t w0 = t4 == 0 ? cw0.x : t4 == 1 ? cw0.y : t4 == 2 ? cw0.z : cw0.w;
              const uint32_t w1 = t4 == 0 ? cw1.x : t4 == 1 ? cw1.y : t4 == 2 ? cw1.z : cw1.w;
              dequant_tile(w0, sw0.get(t4, k16), a0);
              dequant_tile(w1, sw1.get(t4, k16), a1);
#pragma unroll
              for (int tb = 0; tb < TB; ++tb) {
                if (tb == 0 || tb < tb_rt) {
                  mma_bf16(acc[kk % NA][tb], a0, bx[tb][2 * h], bx[tb][2 * h + 1]);
                  mma_bf16(acc2[kk % NA][tb], a1, bx[tb][2 * h], bx[tb][2 * h + 1]);
                }
              }
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + slot);
      }
    }
    if (NA == 2) {
#pragma unroll
      for (int tb = 0; tb < TB; ++tb)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[0][tb][i] += acc[NA - 1][tb][i];
          acc2[0][tb][i] += acc2[NA - 1][tb][i];
        }
    }

    // K1: inter = silu(gate s) (up s), or FP32 partials summed by the last piece; then ready[chunk] += 1. K2: y += acc,
    // then kDone2[chunk] += the piece's share.
    if (up) {
      const float gsc = p1.gs[e] * 128.f;

      if (piece < 0) {
#pragma unroll
        for (int tb = 0; tb < TB; ++tb)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int t = tb * 8 + 2 * c + (i & 1);
            if (t < cnt) {
              const float gv = acc[0][tb][i] * gsc, uv = acc2[0][tb][i] * gsc;
              p1.inter[(size_t)(first + t) * kI + j * 16 + g + (i >> 1) * 8] =
                  __float2bfloat16_rn(gv / (1.f + __expf(-gv)) * uv);
            }
          }
        __syncwarp();
        if (lane == 0) red_add_release(ready + chunk, 1);
      } else {
        float* part = p1.part + ((size_t)piece * p1.R_cap + first) * (2 * kI);
#pragma unroll
        for (int tb = 0; tb < TB; ++tb)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int t = tb * 8 + 2 * c + (i & 1);
            if (t < cnt) {
              float* row = part + (size_t)t * (2 * kI) + j * 16 + g + (i >> 1) * 8;
              row[0] = acc[0][tb][i];
              row[kI] = acc2[0][tb][i];
            }
          }
        __syncwarp();
        int last = 0;
        if (lane == 0) last = atom_add_acq_rel(p1.counters + chunk * PAIRS1 + j, 1) == TS - 1;
        last = __shfl_sync(0xffffffffu, last, 0);
        if (last) {
          __syncwarp();
          for (int i = lane; i < 16 * cnt; i += 32) {
            const int t = i >> 4, r = i & 15;
            const size_t off = (size_t)(first + t) * (2 * kI) + j * 16 + r;
            float gv = 0.f, uv = 0.f;
            for (int pc = 0; pc < TS; ++pc) {
              const float* base = p1.part + (size_t)pc * p1.R_cap * (2 * kI) + off;
              gv += __ldcg(base);
              uv += __ldcg(base + kI);
            }
            gv *= gsc;
            uv *= gsc;
            p1.inter[(size_t)(first + t) * kI + j * 16 + r] = __float2bfloat16_rn(gv / (1.f + __expf(-gv)) * uv);
          }
          __syncwarp();
          if (lane == 0) {
            p1.counters[chunk * PAIRS1 + j] = 0;
            red_add_release(ready + chunk, 1);
          }
        }
      }
    } else if (piece >= 0) {
      float* part = p2.part + (size_t)first * kH + j * 32 + g;
#pragma unroll
      for (int tb = 0; tb < TB; ++tb)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int t = tb * 8 + 2 * c + (i & 1);
          if (t < cnt) {
            float* row = part + (size_t)t * kH + (i >> 1) * 8;
            atomicAdd(row, acc[0][tb][i]);
            atomicAdd(row + 16, acc2[0][tb][i]);
          }
        }
      __syncwarp();
      if (lane == 0) red_add_release(p1.counters + kDone2 + chunk, kEcUnit / TS);
    } else {
      float* part = p2.part + (size_t)first * kH + j * 32 + g;
#pragma unroll
      for (int tb = 0; tb < TB; ++tb)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int t = tb * 8 + 2 * c + (i & 1);
          if (t < cnt) {
            float* row = part + (size_t)t * kH + (i >> 1) * 8;
            row[0] = acc[0][tb][i];
            row[16] = acc2[0][tb][i];
          }
        }
      __syncwarp();
      if (lane == 0) red_add_release(p1.counters + kDone2 + chunk, kEcUnit);
    }
  }

  // The last CTA resets the queue and K1's ready counts for the next call.
  consumer_sync(CW * 32);
  if (threadIdx.x == 0 && atomicAdd(p1.work + 1, 1) == G - 1) {
    p1.work[0] = 0;
    p1.work[1] = 0;
    for (int i = 0; i < kMaxChunks; ++i) ready[i] = 0;
  }
}

// K3, one CTA a token: waits for K1's published routing (kRtFlag) and for K2 to finish the token's chunks (kDone2 ==
// done_target), zeroes the y rows it reads; the last CTA clears the done counts and the flag for the next call.
__global__ void __launch_bounds__(256)
    combine3v3_kernel(const int* __restrict__ topk_ids, const float* __restrict__ topk_w, const int* pos,
                      const float* __restrict__ gs2, const __nv_bfloat16* __restrict__ norm_w, float* y,
                      __nv_bfloat16* __restrict__ out, int local_start, int M, float eps, int* counters,
                      int done_target) {
  constexpr int NT = 256, NR = 4;
  constexpr int PER = kH / (4 * NT);
  __shared__ int slots[kTopK], chunks[kTopK], s_last;
  __shared__ float scales[kTopK], coefs[kTopK], red[NT / 32][kTopK];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float nw[PER][4];
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const uint2 wv = *reinterpret_cast<const uint2*>(norm_w + 4 * tid + 4 * NT * i);
    nw[i][0] = 1.f + __uint_as_float(wv.x << 16);
    nw[i][1] = 1.f + __uint_as_float(wv.x & 0xFFFF0000u);
    nw[i][2] = 1.f + __uint_as_float(wv.y << 16);
    nw[i][3] = 1.f + __uint_as_float(wv.y & 0xFFFF0000u);
  }
  if (tid == 0) {
    for (int spins = 0;; ++spins) {
      int v;
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(counters + kRtFlag) : "memory");
      if (v) break;
      if (spins == (1 << 24)) __trap();
      __nanosleep(64);
    }
  }
  __syncthreads();
  if (tid < kTopK) {
    const int slot = __ldcg(pos + t * kTopK + tid);
    int chunk = 0;
    float scale = 0.f;
    if (slot >= 0) {
      scale = gs2[topk_ids[t * kTopK + tid] - local_start] * 128.f;
      const Routing* rt = reinterpret_cast<const Routing*>(counters + kRtBuf);
      int lo = 0, hi = __ldcg(&rt->n_chunks) - 1;
      while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (__ldcg(&rt->chunk_first[mid]) <= slot) lo = mid; else hi = mid - 1;
      }
      chunk = lo;
    }
    slots[tid] = slot;
    chunks[tid] = chunk;
    scales[tid] = scale;
  }
  __syncthreads();
  if (tid < kTopK && slots[tid] >= 0) {
    const int* flag = counters + kDone2 + chunks[tid];
    for (int spins = 0;; ++spins) {
      int v;
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
      if (v >= done_target) break;
      if (spins == (1 << 24)) __trap();
      __nanosleep(32);
    }
  }
  __syncthreads();
  int nl = 0, kr[NR] = {};
#pragma unroll
  for (int k = 0; k < kTopK; ++k)
    if (slots[k] >= 0) {
#pragma unroll
      for (int r = 0; r < NR; ++r)
        if (r == nl) kr[r] = k;
      ++nl;
    }
  if (nl <= NR) {
    float4 v[NR][PER];
#pragma unroll
    for (int r = 0; r < NR; ++r)
      if (r < nl) {
        const float* row = y + (size_t)slots[kr[r]] * kH + 4 * tid;
#pragma unroll
        for (int i = 0; i < PER; ++i) v[r][i] = __ldcg(reinterpret_cast<const float4*>(row + 4 * NT * i));
      }
    asm volatile("nanosleep.u32 0;" ::: "memory");
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r >= nl) break;
      const float sc = scales[kr[r]];
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < PER; ++i) {
        const float f0 = v[r][i].x * sc * nw[i][0], f1 = v[r][i].y * sc * nw[i][1], f2 = v[r][i].z * sc * nw[i][2],
                    f3 = v[r][i].w * sc * nw[i][3];
        ss += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (lane == 0) red[warp][kr[r]] = ss;
    }
    __syncthreads();
    if (tid < nl) {
      const int k = tid == 0 ? kr[0] : tid == 1 ? kr[1] : tid == 2 ? kr[2] : kr[3];
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < NT / 32; ++w) sum += red[w][k];
      coefs[k] = topk_w[t * kTopK + k] * rsqrtf(sum / kH + eps) * scales[k];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        if (r >= nl) break;
        const float cf = coefs[kr[r]];
        a[0] += v[r][i].x * cf * nw[i][0];
        a[1] += v[r][i].y * cf * nw[i][1];
        a[2] += v[r][i].z * cf * nw[i][2];
        a[3] += v[r][i].w * cf * nw[i][3];
        *reinterpret_cast<float4*>(y + (size_t)slots[kr[r]] * kH + 4 * tid + 4 * NT * i) =
            make_float4(0.f, 0.f, 0.f, 0.f);
      }
      uint2 o;
      o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) |
            ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);
      o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) |
            ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);
      *reinterpret_cast<uint2*>(out + (size_t)t * kH + 4 * tid + 4 * NT * i) = o;
    }
  } else {
#pragma unroll 1
    for (int k = 0; k < kTopK; ++k) {
      const int slot = slots[k];
      if (slot < 0) continue;
      const float* row = y + (size_t)slot * kH + 4 * tid;
      const float sc = scales[k];
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < PER; ++i) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(row + 4 * NT * i));
        const float f0 = v.x * sc * nw[i][0], f1 = v.y * sc * nw[i][1], f2 = v.z * sc * nw[i][2],
                    f3 = v.w * sc * nw[i][3];
        ss += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (lane == 0) red[warp][k] = ss;
    }
    __syncthreads();
    if (tid < kTopK) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < NT / 32; ++w) sum += red[w][tid];
      coefs[tid] = slots[tid] >= 0 ? topk_w[t * kTopK + tid] * rsqrtf(sum / kH + eps) * scales[tid] : 0.f;
    }
    __syncthreads();
    float acc[PER][4];
#pragma unroll
    for (int i = 0; i < PER; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll 1
    for (int k = 0; k < kTopK; ++k) {
      const int slot = slots[k];
      if (slot < 0) continue;
      float* row = y + (size_t)slot * kH + 4 * tid;
      const float cf = coefs[k];
#pragma unroll
      for (int i = 0; i < PER; ++i) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(row + 4 * NT * i));
        acc[i][0] += v.x * cf * nw[i][0];
        acc[i][1] += v.y * cf * nw[i][1];
        acc[i][2] += v.z * cf * nw[i][2];
        acc[i][3] += v.w * cf * nw[i][3];
        *reinterpret_cast<float4*>(row + 4 * NT * i) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      uint2 o;
      o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(acc[i][0])) |
            ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(acc[i][1])) << 16);
      o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(acc[i][2])) |
            ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(acc[i][3])) << 16);
      *reinterpret_cast<uint2*>(out + (size_t)t * kH + 4 * tid + 4 * NT * i) = o;
    }
  }
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(counters + kWork + 4, 1) == M - 1;
  __syncthreads();
  if (s_last) {
    for (int i = tid; i < kMaxChunks; i += NT) counters[kDone2 + i] = 0;
    if (tid == 0) {
      counters[kRtFlag] = 0;
      counters[kWork + 4] = 0;
      counters[kPoolReady] = 0;
    }
  }
}

// The config word's options (moe3_forward_pf).
struct Flags {
  bool k1_pdl = false;
  int split_all = 0;
  bool lpt = false;
  int pf_s0 = 0;
  bool pf_ef = false;
};

// A binding argument: on x's GPU, contiguous, of dtype; shape: its sizes, {n} for n elements in any shape, {} any.
inline void check_tensor(const torch::Tensor& t, const torch::Tensor& x, at::ScalarType dtype,
                         std::initializer_list<int64_t> shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == x.device(), "moe: ", name, " is not on x's GPU");
  TORCH_CHECK(t.scalar_type() == dtype, "moe: ", name, " is ", t.scalar_type(), ", not ", dtype);
  TORCH_CHECK(t.is_contiguous(), "moe: ", name, " is not contiguous");
  const c10::IntArrayRef want(shape);
  if (want.size() == 1) {
    TORCH_CHECK(t.numel() == want[0], "moe: ", name, " has ", t.numel(), " elements, not ", want[0]);
  } else if (want.size() > 1) {
    TORCH_CHECK(t.sizes() == want, "moe: ", name, " is ", t.sizes(), ", not ", want);
  }
}

// Launch; with pdl the kernel may start while the stream's previous kernel finishes (griddepcontrol.wait first).
template <typename... KArgs, typename... Args>
void launch_kernel(void (*kernel)(KArgs...), int grid, int block, int smem, cudaStream_t stream, bool pdl,
                   Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

// K1 + K2 (gemm_dp_kernel, `grid` CTAs), then K3 (combine3v3_kernel, M CTAs; with pdl as their programmatic dependent).
// The grid must fit on the GPU at once (checked against the occupancy).
template <int TB, int CW, int KS, int STAGES, int MINB, bool SPEC_TB>
void launch_dp(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& w, const torch::Tensor& w13,
               const torch::Tensor& g13, const torch::Tensor& w2, const torch::Tensor& g2, const torch::Tensor& nw,
               torch::Tensor& h1, torch::Tensor& counters, torch::Tensor& inter, torch::Tensor& y, torch::Tensor& pos,
               torch::Tensor& out, int local_start, int S1, int S2, int grid, const Flags& f, bool pdl) {
  using L = Layout<TB, CW, KS, STAGES>;
  constexpr int kSmem = ((L::kRingOffset + STAGES * 8 + 127) & ~127) + STAGES * L::kStageBytes;
  static_assert(MINB * (kSmem + 1024) <= 228 * 1024, "moe: shared memory");
  const int M = x.size(0);
  const int R_cap = inter.size(0);
  TORCH_CHECK(M * kTopK <= R_cap && M * kTopK <= kMaxRoutes, "moe: too many routes");
  TORCH_CHECK(S1 > 0 && (S2 > 0 || S2 < -2), "moe: gemm_dp_kernel's splits");
  const int s2m = S2 < 0 ? -S2 : S2;
  TORCH_CHECK((kH / S1) % (64 * KS) == 0 && (kI / s2m) % (64 * KS) == 0, "moe: split");
  TORCH_CHECK(S1 == 1 || h1.numel() >= (int64_t)S1 * R_cap * 2 * kI, "moe: h1 too small");
  TORCH_CHECK(y.numel() >= (int64_t)R_cap * kH, "moe: y too small");
  TORCH_CHECK(counters.numel() >= (int64_t)kCounters, "moe: counters too small");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(inter.data_ptr()) & 15) == 0,
              "moe: alignment");
  auto kern = gemm_dp_kernel<TB, CW, KS, STAGES, MINB, SPEC_TB>;
  // (set up once a process, on its device: an SGLang worker drives one GPU)
  static int c = 0;
  if (c == 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    int per_sm = 0, dev = 0, sms = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (CW + 1) * 32, kSmem));
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    c = per_sm * sms;
  }
  TORCH_CHECK(grid >= 1 && grid <= c, "moe: gemm_dp_kernel's grid ", grid, " exceeds the ", c, " CTAs resident at once");
  auto stream = c10::cuda::getCurrentCUDAStream();
  Params p1{};
  p1.topk_ids = ids.data_ptr<int>();
  p1.M = M;
  p1.local_start = local_start;
  p1.act = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p1.w = w13.data_ptr<uint8_t>();
  p1.gs = g13.data_ptr<float>();
  p1.part = h1.data_ptr<float>();
  p1.counters = counters.data_ptr<int>();
  p1.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p1.pos = pos.data_ptr<int>();
  p1.S = S1;
  p1.R_cap = R_cap;
  p1.k16 = 16;
  p1.work = counters.data_ptr<int>() + kWork;
  p1.split_all = f.split_all & 1;
  p1.lpt = f.lpt;
  p1.pf_s0 = f.pf_s0;
  p1.pf_ef = f.pf_ef;
  Params p2 = p1;
  p2.act = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());
  p2.w = w2.data_ptr<uint8_t>();
  p2.gs = g2.data_ptr<float>();
  p2.part = y.data_ptr<float>();
  p2.S = S2;
  p2.split_all = (f.split_all >> 1) & 1;
  p2.pf_s0 = 0;
  launch_kernel(kern, grid, (CW + 1) * 32, kSmem, stream, f.k1_pdl, p1, p2);
  launch_kernel(combine3v3_kernel, M, 256, 0, stream, pdl, (const int*)ids.data_ptr<int>(),
                (const float*)w.data_ptr<float>(), (const int*)pos.data_ptr<int>(), (const float*)g2.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), y.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), local_start, M, 1e-8f, counters.data_ptr<int>(),
                kH / 32 * kEcUnit);
}

}  // namespace muse_moe3

// moe.expert_outputs: the routed experts and finalize on this rank's 32 experts from local_start, every tensor checked;
// counters and y are zero, and left zero. cfg: bits 0-9 the kernel config (592, 732 or 746), the others Flags.
void moe3_forward_pf(torch::Tensor x, torch::Tensor ids, torch::Tensor w, torch::Tensor w13, torch::Tensor g13,
                     torch::Tensor w2, torch::Tensor g2, torch::Tensor nw, torch::Tensor h1, torch::Tensor counters,
                     torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out, int64_t local_start,
                     int64_t S1, int64_t S2, int64_t grid1, int64_t cfg_in, bool pdl) {
  using namespace muse_moe3;
  const int64_t M = x.dim() == 2 ? x.size(0) : 0;
  const int64_t R = M * kTopK;
  // (bank bytes: a 16 x 64 tile's 512 bytes of codes and 64 of scales)
  const int64_t w13_bytes = (int64_t)kLocal * 2 * kI * kH / 16 * 9, w2_bytes = (int64_t)kLocal * kH * kI / 16 * 9;
  check_tensor(x, x, torch::kBFloat16, {M, kH}, "x");
  TORCH_CHECK(M >= 1 && R <= kMaxRoutes, "moe: x has ", M, " tokens, not 1 to ", kMaxRoutes / kTopK);
  check_tensor(ids, x, torch::kInt32, {M, kTopK}, "ids");
  check_tensor(w, x, torch::kFloat32, {M, kTopK}, "w");
  check_tensor(w13, x, torch::kUInt8, {w13_bytes}, "w13");
  check_tensor(g13, x, torch::kFloat32, {kLocal}, "g13");
  check_tensor(w2, x, torch::kUInt8, {w2_bytes}, "w2");
  check_tensor(g2, x, torch::kFloat32, {kLocal}, "g2");
  check_tensor(nw, x, torch::kBFloat16, {kH}, "nw");
  check_tensor(h1, x, torch::kFloat32, {}, "h1");
  check_tensor(counters, x, torch::kInt32, {}, "counters");
  check_tensor(inter, x, torch::kBFloat16, {R, kI}, "inter");
  check_tensor(y, x, torch::kFloat32, {}, "y");
  check_tensor(pos, x, torch::kInt32, {R}, "pos");
  check_tensor(out, x, torch::kBFloat16, {M, kH}, "out");
  TORCH_CHECK((cfg_in & 65536) && (cfg_in & 1073741824), "moe: the config word needs bits 16 and 30");
  TORCH_CHECK((cfg_in & (2048 | 8192 | 524288 | 1048576 | 8388608 | 16777216 | 33554432)) == 0,
              "moe: config bits 11, 13, 19, 20, 23, 24 and 25 are not supported");
  muse_moe3::Flags f;
  f.k1_pdl = (cfg_in & 4096) != 0;
  f.split_all = (int)((cfg_in >> 14) & 3);
  f.lpt = (cfg_in & 262144) != 0;
  f.pf_s0 = (int)((cfg_in >> 26) & 3);
  f.pf_ef = (cfg_in & 268435456) != 0;
  const int64_t cfg = cfg_in & 1023;
  if (cfg == 592)
    return muse_moe3::launch_dp<1, 4, 2, 4, 4, false>(x, ids, w, w13, g13, w2, g2, nw, h1, counters, inter, y, pos,
                                                     out, local_start, S1, S2, grid1, f, pdl);
  if (cfg == 732)
    return muse_moe3::launch_dp<2, 4, 2, 3, 4, true>(x, ids, w, w13, g13, w2, g2, nw, h1, counters, inter, y, pos,
                                                    out, local_start, S1, S2, grid1, f, pdl);
  if (cfg == 746)
    return muse_moe3::launch_dp<3, 4, 2, 3, 4, true>(x, ids, w, w13, g13, w2, g2, nw, h1, counters, inter, y, pos,
                                                    out, local_start, S1, S2, grid1, f, pdl);
  TORCH_CHECK(false, "moe: unknown config ", cfg);
}
