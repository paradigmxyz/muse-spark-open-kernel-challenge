# okc: problem=muse_bf16_proj
"""Dense projections: hand CUDA skinny GEMMs for small m where they beat cuBLAS, cuBLAS elsewhere.

Each kernel family is its own inline extension, built in prepare() with only the variants the
dispatch table uses. A call takes the table row at the smallest table m at or above its m; above
the largest table m it runs cuBLAS. The small family loads
weights that prepare() reorders losslessly into 8-row by 32-k tiles straight into registers. The router's FP32 weights run as a BF16 hi + lo pair with
FP32 accumulation: two weight streams in the CUDA kernels, two cuBLAS GEMMs otherwise.

At decode m 32 (pooler, unpooler) the rz kernel (RZ_TABLE, checked first) streams the lossless 12-bit zfmt records through a
bulk-copy shared-memory ring and decodes them in registers as the A operand of RS-form wgmma, x being one TMA tile
per CTA and stage. That structure, RS wgmma fed by in-register dequantized weights, follows vLLM's Machete mixed-input
GEMM (Apache-2.0) and FlashAttention-3's register-operand second GEMM; the kernel and the 12-bit format are our own
implementation, sharing no code with either or with any published contest solution.

At m 1 the unpooler slice, qkv_gate and the pooler run the small family's ztr kernel: one-row blocks of 256 threads
on the weights repacked as lossless 12-bit records (ztr_pack), every record load issued at entry, the records decoded
straight into mma.sync A fragments, and each warp's dot product taken as the trace of a 16-segment by 16-segment
product on the tensor core. A row with more exceptions than the variant's ES slots sends the entry back to its
ZTR_FALLBACK entry (the BF16 row kernel for the unpooler, the zfmt entries for qkv_gate and the pooler). The one-row-per-block structure was informed by the public bigboateng solution's CUDA-core unpooler GEMV
(Triton) and by our own stream_cuda.py ldg_gemv_kernel; the k relabelling that gives each lane contiguous weights in
its mma fragments follows the idea in TRT-LLM's routerGemmMma and the thethings.ai guide; the segment-trace mma and
all code are our own, with no lines copied.

qkv_gate at m 17 to 32 runs the wgp kernel: BF16 TMA swap-AB wgmma with a compile-time split-K over a cluster, ranks
1..S-1 pushing their FP32 tile into rank 0's shared memory with st.async that completes an mbarrier by byte count,
and rank 0 storing BF16 in 16-byte vectors. The push to rank 0 with a compile-time split was informed by the public
bigboateng muse_bf16_proj _cbf_cluster_gemm (Triton, st.shared::cluster plus barrier.cluster); this is our own CUDA
implementation built on the st.async mechanism of our small and TMA kernels, with no lines taken from it.

At m 128 qkv_gate runs the large-m kernel (LARGEM_TABLE): the barrier-init thread prefetches the
tensormaps and fills the whole ring before the block barrier, a single-CTA tile writes BF16 through padded shared
memory in 16-byte rows, and a K split over a cluster is reduced by a push, each rank sending the column groups it
does not own into the owner's receive slots with st.async and the owner adding them in registers.

The large-m router (CAT in LARGEM_TABLE) stacks each tile's hi and lo weight rows along N, packed so one TMA box
loads both, and runs one n(2 BN) wgmma per k step instead of two n(BN) wgmmas that each read the x tile from shared
memory; the epilogue adds the hi and lo halves of the accumulator. Its zero-and-flag split-K waits for split 0's flag
in producer warp 1 during the mainloop, so no consumer pays the flag's L2 round trip after its last k step; split 0
publishes the flag with one release after a barrier instead of a fence per zeroing thread; and its
grid runs token tiles fastest, so the two token tiles at m 256 that read one weight tile launch adjacent.

The pooler and unpooler at m 128 and 256 run cublasLt pins on a K-major copy of the weights made in prepare (LT_TABLE
layouts nn and rownn). Reading the weights K-major was informed by the
public alygg77 okc-muse-spark-kernels kit's cuBLAS pin layer (Apache-2.0); the configurations are our own sweep's.

SM_TABLE, checked first, runs the sm kernel: a ring-fed 12-bit weight stream with x as the A operand of mma.sync, one TMA box per stage,
stage-major records, warps splitting rows and K inside the stage and one shared-memory sum, and exception warps that own every NE-th stage
and read x from the ring. That design point was informed by the public alygg77 okc-muse-spark-kernels kit (Apache-2.0); the kernel, its
geometries and its exception lists are our own, with no lines taken from it."""

from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config

VERSION = "v64"

# Programmatic dependent launch, for the decode layer that chains these kernels. With PDL on, the small, zfmt,
# wgmma and large-m kernels of the layers in PDL_LAYERS start loading weights before they wait for the kernel that
# produces x. It stays off for the standalone bf16 submission, where each call is its own graph.
PDL = False
PDL_LAYERS = {"o", "router", "unpooler"}

PDL_CUDA = r"""
#include <cuda_runtime.h>
// A kernel launched with the programmatic-serialization attribute may start before its producer finishes:
// before PDL_WAIT it may only read weights, and it must execute PDL_WAIT before it reads x or writes any
// global memory. PDL_TRIGGER lets the next kernel launch. OKC_PDL 0 compiles all of it out, because the
// memory clobber alone slows the loops it sits in. x is const __restrict__ and read on the nc path, so nvcc
// hoists its loads above the wait's memory clobber (it did, in SASS, and read stale x); PDL_PIN(x) right after
// the wait passes the pointer through an empty asm, so no x load can move above it.
#if OKC_PDL
#define PDL_WAIT() asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory")
#define PDL_PIN(p) asm volatile("" : "+l"(p))
#else
#define PDL_WAIT()
#define PDL_TRIGGER()
#define PDL_PIN(p)
#endif

// Adds the attribute to a launch config whose attrs array has a free slot.
inline void add_pdl(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr, bool pdl) {
    cfg.attrs = attr;
    if (!pdl) return;
    attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs++;
}
"""

SMALL_SIG = "(const void* x, const void* w, const void* w2, void* out, float* ws, int* c, int m, int n, int k, int split, bool pdl, cudaStream_t s)"

SMALL_CUDA = r"""
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace cg = cooperative_groups;

__device__ __forceinline__ void mma_bf16_16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int src_bytes) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ uint4 lds128(const void* p) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(s));
    return v;
}

// Weights are read once: evict-first. An intrinsic, not asm volatile, so the scheduler hoists every
// load of a k step above the first mma instead of chaining load -> mma pairs.
__device__ __forceinline__ uint4 ld_stream(const void* p) { return __ldcs(reinterpret_cast<const uint4*>(p)); }

__device__ __forceinline__ void mma_free(float* c, const uint32_t* a, const uint32_t* b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

inline void check_launch(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string(what) + " launch failed: " + cudaGetErrorString(err));
    }
}

// ---- skinny: skinny_cuda.py's kernel, unchanged ----
template <int MT, int WARPS, int STAGES, int KS, bool TWO_W, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32) skinny_gemm_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ w2,
    void* __restrict__ out, int m, int n, int k, int kps) {
    constexpr int NT = WARPS * 32;
    constexpr int ROWS = WARPS * 8;
    constexpr int MP = MT * 16;
    constexpr int NW = TWO_W ? 2 : 1;
    constexpr int CH = KS / 8;
    constexpr int RS = KS * 2 + 64;
    constexpr int W_STAGE = ROWS * RS;
    constexpr int X_STAGE = MP * RS;
    constexpr int STAGE = NW * W_STAGE + X_STAGE;
    extern __shared__ __align__(128) uint8_t smem[];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane & 3, r = lane >> 2;
    const int n_block = blockIdx.x * ROWS;
    const int split = gridDim.y;
    const int k_begin = blockIdx.y * kps;
    const int nstages = kps / KS;

    auto issue = [&](int s, int buf) {
        uint8_t* base = smem + buf * STAGE;
        const int k0 = k_begin + s * KS;
#pragma unroll
        for (int c = tid; c < ROWS * CH; c += NT) {
            const int row = c / CH, kc = c % CH;
            cp_async16(base + row * RS + kc * 16, w + (size_t)(n_block + row) * k + k0 + kc * 8, 16);
            if (TWO_W) cp_async16(base + W_STAGE + row * RS + kc * 16, w2 + (size_t)(n_block + row) * k + k0 + kc * 8, 16);
        }
        for (int c = tid; c < m * CH; c += NT) {
            const int row = c / CH, kc = c % CH;
            cp_async16(base + NW * W_STAGE + row * RS + kc * 16, x + (size_t)row * k + k0 + kc * 8, 16);
        }
    };

    float acc[MT][4];
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[t][j] = 0.f;
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < nstages) issue(s, s);
        cp_async_commit();
    }
    for (int s = 0; s < nstages; s++) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (s + STAGES - 1 < nstages) issue(s + STAGES - 1, (s + STAGES - 1) % STAGES);
        cp_async_commit();
        const uint8_t* base = smem + (s % STAGES) * STAGE;
        const uint8_t* wrow = base + (warp * 8 + r) * RS + g * 16;
        const uint8_t* w2row = wrow + W_STAGE;
        const uint8_t* xbase = base + NW * W_STAGE + r * RS + g * 16;
#pragma unroll
        for (int st = 0; st < KS / 32; st++) {
            const uint4 wv = lds128(wrow + st * 64);
            const uint32_t b1[2] = {wv.x, wv.y}, b2[2] = {wv.z, wv.w};
            uint4 w2v;
            if (TWO_W) w2v = lds128(w2row + st * 64);
#pragma unroll
            for (int t = 0; t < MT; t++) {
                const uint4 xa = lds128(xbase + (t * 16) * RS + st * 64);
                const uint4 xb = lds128(xbase + (t * 16 + 8) * RS + st * 64);
                const uint32_t a1[4] = {xa.x, xb.x, xa.y, xb.y};
                const uint32_t a2[4] = {xa.z, xb.z, xa.w, xb.w};
                mma_bf16_16816(acc[t], a1, b1);
                mma_bf16_16816(acc[t], a2, b2);
                if (TWO_W) {
                    const uint32_t c1[2] = {w2v.x, w2v.y}, c2[2] = {w2v.z, w2v.w};
                    mma_bf16_16816(acc[t], a1, c1);
                    mma_bf16_16816(acc[t], a2, c2);
                }
            }
        }
    }
    cp_async_wait<0>();
    if (split == 1) {
#pragma unroll
        for (int t = 0; t < MT; t++) {
            const int col = n_block + warp * 8 + 2 * g;
            const int m0 = t * 16 + r, m1 = m0 + 8;
            if (OUT_F32) {
                float* o = reinterpret_cast<float*>(out);
                if (m0 < m) { o[(size_t)m0 * n + col] = acc[t][0]; o[(size_t)m0 * n + col + 1] = acc[t][1]; }
                if (m1 < m) { o[(size_t)m1 * n + col] = acc[t][2]; o[(size_t)m1 * n + col + 1] = acc[t][3]; }
            } else {
                __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out);
                if (m0 < m) o[((size_t)m0 * n + col) >> 1] = __floats2bfloat162_rn(acc[t][0], acc[t][1]);
                if (m1 < m) o[((size_t)m1 * n + col) >> 1] = __floats2bfloat162_rn(acc[t][2], acc[t][3]);
            }
        }
        return;
    }
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int t = 0; t < MT; t++) {
        const int lr = warp * 8 + 2 * g;
        const int m0 = t * 16 + r;
        red[lr * MP + m0] = acc[t][0];
        red[(lr + 1) * MP + m0] = acc[t][1];
        red[lr * MP + m0 + 8] = acc[t][2];
        red[(lr + 1) * MP + m0 + 8] = acc[t][3];
    }
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    const int rank = cluster.block_rank();
    const int total = ROWS * m;
    for (int idx = rank * NT + tid; idx < total; idx += split * NT) {
        const int mm = idx / ROWS, lr = idx % ROWS;
        float sum = 0.f;
        for (int b = 0; b < split; b++) sum += cluster.map_shared_rank(red, b)[lr * MP + mm];
        const size_t o = (size_t)mm * n + n_block + lr;
        if (OUT_F32) reinterpret_cast<float*>(out)[o] = sum;
        else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(sum);
    }
    cluster.sync();
}

template <int MT, int WARPS, int STAGES, int KS, bool TWO_W, bool OUT_F32>
void launch_skinny(const void* x, const void* w, const void* w2, void* out, float*, int*, int m, int n, int k, int split, cudaStream_t stream) {
    constexpr int ROWS = WARPS * 8;
    constexpr int SMEM = STAGES * ((TWO_W ? 2 : 1) * ROWS + MT * 16) * (KS * 2 + 64);
    auto kern = skinny_gemm_kernel<MT, WARPS, STAGES, KS, TWO_W, OUT_F32>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / ROWS, split, 1);
    cfg.blockDim = dim3(WARPS * 32, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = split;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    check_launch(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (const __nv_bfloat16*)w2, out, m, n, k, k / split), "skinny");
}

// ---- small: register-direct loads from tile()d weights ----
// The router's 256 rows at ROWS per tile, 16 ints a tile, must fit the 512 ints of the counters RED 2 leaves free.
template <int ROWS> inline constexpr bool n_tiles_fit = 256 / ROWS * 16 <= 512;
// MR: largest m (1, 8, 16 or 32); it sets the x fragments each lane loads. RW: warp rows per block.
// RG: 8-row weight groups per warp, which share each x fragment. KW: warps per row, each a K slice.
// U: 16-byte loads per lane per group per weight stream per k step (32 * U k). TWO_W: hi + lo streams.
// RED: split-K reduction. 0 none; 1 cluster DSMEM, every rank reading every rank; 2 FP32 partials in
// global memory summed by the last-arriving block; 3 cluster, ranks pushing partials into rank 0's
// shared memory and arriving on its mbarrier with release.cluster, so only rank 0 waits; 4 the same
// push as st.async stores that complete rank 0's mbarrier by byte count, with no remote arrive. (A plain
// .shared::cluster arrive has CTA-scope release only and raced with the pushes.) 5 no cluster: one warp past the math
// warps zeroes the row tile on split 0 and raises a flag, and takes a ticket and waits for the flag on every split, so the
// math warps meet at the epilogue barrier and red.add their partials with no ordering work of their own. 6 the same with
// 16-byte adds. SPLIT: the split, compile-time so
// the loops over remote or global partials unroll and their loads are in flight together (a runtime
// loop serializes them at a DSMEM or L2 round trip each).
// MINB: blocks per SM for one wave. It caps registers so the grid stays resident; without it ptxas
// either chains load -> mma to reach full occupancy or takes so many registers that a second wave forms.
template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
__global__ void __launch_bounds__(RW * KW * 32 + (RED == 5 || RED == 6 ? 32 : 0), MINB) small_gemm_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, void* __restrict__ out,
    float* __restrict__ ws, int* __restrict__ counters, int m, int n, int k, int kps) {
    constexpr int NT = RW * KW * 32;
    constexpr int ROWS = RW * RG * 8;
    constexpr int MT = (MR + 15) / 16;
    constexpr int XH = MR <= 8 ? 1 : 2;  // 8-row halves of each 16-row m tile that can hold real rows
    constexpr int MP = MT * 16;
    constexpr int TS = TWO_W ? 512 : 256;  // elements per (8-row, 32-k) tile, hi and lo adjacent
    constexpr int NA = RG >= 4 ? 1 : 4 / RG;  // independent accumulators per group: shorter mma chains
    __shared__ float red[KW * ROWS * MP];
    constexpr bool PUSH = RED == 3 || RED == 4;
    constexpr bool ADD = RED == 5 || RED == 6;
    static_assert(!ADD || OUT_F32, "the red.add epilogue is the router's");
    __shared__ float gather[PUSH ? (SPLIT - 1) * ROWS * MP : 1];
    __shared__ __align__(8) uint64_t bar;
    __shared__ int is_last;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane & 3, r = lane >> 2;
    const int rw = warp / KW, kw = warp % KW;
    const int n0 = blockIdx.x * ROWS;
    if constexpr (ADD) {
        if (warp == RW * KW) {
            // The tile's ticket and flag share a line past the RED 2 counters. Both only grow, so a replay needs no reset,
            // which holds only if every launch on a cell takes SPLIT tickets; hence the one SPLIT below.
            static_assert(SPLIT == 8 && n_tiles_fit<RW * RG * 8>, "RED 5 and 6 share one cell region");
            int* const cell = counters + 512 + blockIdx.x * 16;
            if (blockIdx.y == 0) {
#pragma unroll
                for (int i = 0; i < ROWS * MP / 32; i++) {
                    const int idx = lane + i * 32;
                    if (idx < ROWS * m) reinterpret_cast<float*>(out)[(size_t)(idx / ROWS) * n + n0 + idx % ROWS] = 0.f;
                }
                __syncwarp();
                if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(cell + 1) : "memory");
            }
            if (lane == 0) {
                const int target = atomicAdd(cell, 1) / SPLIT + 1;
                int up = 0;
                while (up < target) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(up) : "l"(cell + 1) : "memory");
            }
            __syncthreads();
            return;
        }
    }
    if constexpr (PUSH) {
        // Rank 0's mbarrier counts every pushing thread of the other ranks (RED 3), or for RED 4 one local
        // arrive plus the bytes of the other ranks' st.async pushes. The cluster barrier that publishes its
        // init is split so its wait, after the main loop, never stalls.
        if (blockIdx.y == 0 && tid == 0) {
            const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar);
            if constexpr (RED == 4) {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(b));
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"((SPLIT - 1) * ROWS * m * 4));
            } else {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"((SPLIT - 1) * min(ROWS * m, NT)));
            }
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        }
        asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    }
    const int kwlen = kps / KW;
    const int k0 = blockIdx.y * kps + kw * kwlen;
    const __nv_bfloat16* wp = w + ((size_t)(n0 / 8 + rw * RG) * (k / 32) + k0 / 32) * TS + lane * 8;
    const size_t group_stride = (size_t)(k / 32) * TS;

    float acc[NA][RG][MT][4];
#pragma unroll
    for (int a = 0; a < NA; a++)
#pragma unroll
        for (int q = 0; q < RG; q++)
#pragma unroll
            for (int t = 0; t < MT; t++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[a][q][t][i] = 0.f;
    const uint4 zero = make_uint4(0, 0, 0, 0);
#if OKC_PDL
    // The first k step's weights head for L2 while the producer of x drains.
#pragma unroll
    for (int q = 0; q < RG; q++)
#pragma unroll
        for (int j = 0; j < U; j++) {
            const __nv_bfloat16* p = wp + q * group_stride + j * TS;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
            if constexpr (TWO_W) asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 256));
        }
    PDL_WAIT();
    PDL_TRIGGER();
    PDL_PIN(x);
#endif

    for (int kk = 0; kk < kwlen; kk += 32 * U) {
        uint4 wv[RG][U], w2v[RG][U], xv[MT][XH][U];
#pragma unroll
        for (int q = 0; q < RG; q++)
#pragma unroll
            for (int j = 0; j < U; j++) {
                const __nv_bfloat16* p = wp + q * group_stride + (kk / 32 + j) * TS;
                wv[q][j] = ld_stream(p);
                if constexpr (TWO_W) w2v[q][j] = ld_stream(p + 256);
            }
#pragma unroll
        for (int t = 0; t < MT; t++)
#pragma unroll
            for (int h = 0; h < XH; h++) {
                const int row = t * 16 + h * 8 + r;
#pragma unroll
                for (int j = 0; j < U; j++)
                    xv[t][h][j] = row < m ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)row * k + k0 + kk + j * 32 + g * 8)) : zero;
            }
#pragma unroll
        for (int j = 0; j < U; j++)
#pragma unroll
            for (int t = 0; t < MT; t++) {
                const uint4 xa = xv[t][0][j], xb = XH == 2 ? xv[t][XH - 1][j] : zero;
                const uint32_t a1[4] = {xa.x, xb.x, xa.y, xb.y};
                const uint32_t a2[4] = {xa.z, xb.z, xa.w, xb.w};
#pragma unroll
                for (int q = 0; q < RG; q++) {
                    const int a = (j * (TWO_W ? 4 : 2)) % NA;
                    const uint32_t b1[2] = {wv[q][j].x, wv[q][j].y}, b2[2] = {wv[q][j].z, wv[q][j].w};
                    mma_free(acc[a][q][t], a1, b1);
                    mma_free(acc[(a + 1) % NA][q][t], a2, b2);
                    if constexpr (TWO_W) {
                        const uint32_t c1[2] = {w2v[q][j].x, w2v[q][j].y}, c2[2] = {w2v[q][j].z, w2v[q][j].w};
                        mma_free(acc[(a + 2) % NA][q][t], a1, c1);
                        mma_free(acc[(a + 3) % NA][q][t], a2, c2);
                    }
                }
            }
    }

    // acc[.][q][t]: c0,c1 -> (m = t*16 + r, rows 2g, 2g+1 of group q); c2,c3 -> m + 8.
    float* mine = red + kw * ROWS * MP;
#pragma unroll
    for (int q = 0; q < RG; q++)
#pragma unroll
        for (int t = 0; t < MT; t++) {
            float c[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                c[i] = acc[0][q][t][i];
#pragma unroll
                for (int a = 1; a < NA; a++) c[i] += acc[a][q][t][i];
            }
            const int lr = (rw * RG + q) * 8 + 2 * g, m0 = t * 16 + r;
            mine[lr * MP + m0] = c[0];
            mine[(lr + 1) * MP + m0] = c[1];
            mine[lr * MP + m0 + 8] = c[2];
            mine[(lr + 1) * MP + m0 + 8] = c[3];
        }
    __syncthreads();

    const int total = ROWS * m;
    auto block_sum = [&](int lr, int mm) {
        float s = 0.f;
#pragma unroll
        for (int q = 0; q < KW; q++) s += red[(q * ROWS + lr) * MP + mm];
        return s;
    };
    auto store = [&](int mm, int lr, float v) {
        const size_t o = (size_t)mm * n + n0 + lr;
        if constexpr (OUT_F32) reinterpret_cast<float*>(out)[o] = v;
        else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(v);
    };

    if constexpr (RED == 0) {
        for (int idx = tid; idx < total; idx += NT) {
            const int mm = idx / ROWS, lr = idx % ROWS;
            store(mm, lr, block_sum(lr, mm));
        }
    } else if constexpr (RED == 5) {
        for (int idx = tid; idx < total; idx += NT) {
            const int mm = idx / ROWS, lr = idx % ROWS;
            const float v = block_sum(lr, mm);
            asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(reinterpret_cast<float*>(out) + (size_t)mm * n + n0 + lr), "f"(v) : "memory");
        }
    } else if constexpr (RED == 6) {
        for (int q = tid; q * 4 < total; q += NT) {
            const int mm = q * 4 / ROWS, lr = q * 4 % ROWS;
            const float v0 = block_sum(lr, mm), v1 = block_sum(lr + 1, mm), v2 = block_sum(lr + 2, mm), v3 = block_sum(lr + 3, mm);
            asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(reinterpret_cast<float*>(out) + (size_t)mm * n + n0 + lr), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
        }
    } else if constexpr (RED == 1) {
        if constexpr (KW > 1) {
            for (int idx = tid; idx < total; idx += NT) {
                const int mm = idx / ROWS, lr = idx % ROWS;
                red[lr * MP + mm] = block_sum(lr, mm);
            }
        }
        cg::cluster_group cluster = cg::this_cluster();
        cluster.sync();
        const int rank = cluster.block_rank();
        for (int idx = rank * NT + tid; idx < total; idx += SPLIT * NT) {
            const int mm = idx / ROWS, lr = idx % ROWS;
            float v[SPLIT];
#pragma unroll
            for (int b = 0; b < SPLIT; b++) v[b] = cluster.map_shared_rank(red, b)[lr * MP + mm];
            float s = 0.f;
#pragma unroll
            for (int b = 0; b < SPLIT; b++) s += v[b];
            store(mm, lr, s);
        }
        cluster.sync();
    } else if constexpr (PUSH) {
        asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
        const uint32_t bar_local = (uint32_t)__cvta_generic_to_shared(&bar);
        if (blockIdx.y) {
            if (tid >= total) return;
            uint32_t bar_remote, dst;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(bar_remote) : "r"(bar_local));
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(dst)
                         : "r"((uint32_t)__cvta_generic_to_shared(gather + (blockIdx.y - 1) * ROWS * MP)));
            for (int idx = tid; idx < total; idx += NT) {
                const int mm = idx / ROWS, lr = idx % ROWS;
                const float v = block_sum(lr, mm);
                const uint32_t a = dst + (lr * MP + mm) * 4;
                if constexpr (RED == 4)
                    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                                 :: "r"(a), "r"(__float_as_uint(v)), "r"(bar_remote) : "memory");
                else
                    asm volatile("st.shared::cluster.f32 [%0], %1;\n" :: "r"(a), "f"(v) : "memory");
            }
            if constexpr (RED == 3)
                asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(bar_remote) : "memory");
            return;
        }
        asm volatile(
            "{\n.reg .pred p;\nWAIT_%=:\n"
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
            "@!p bra WAIT_%=;\n}\n" :: "r"(bar_local) : "memory");
        for (int idx = tid; idx < total; idx += NT) {
            const int mm = idx / ROWS, lr = idx % ROWS;
            float s = block_sum(lr, mm);
#pragma unroll
            for (int b = 0; b < SPLIT - 1; b++) s += gather[(b * ROWS + lr) * MP + mm];
            store(mm, lr, s);
        }
    } else {
        for (int idx = tid; idx < total; idx += NT) {
            const int mm = idx / ROWS, lr = idx % ROWS;
            ws[((size_t)blockIdx.y * m + mm) * n + n0 + lr] = block_sum(lr, mm);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) is_last = atomicAdd(counters + blockIdx.x, 1) == SPLIT - 1;
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        for (int idx = tid; idx < total; idx += NT) {
            const int mm = idx / ROWS, lr = idx % ROWS;
            float v[SPLIT];
#pragma unroll
            for (int b = 0; b < SPLIT; b++) v[b] = __ldcg(ws + ((size_t)b * m + mm) * n + n0 + lr);
            float s = 0.f;
#pragma unroll
            for (int b = 0; b < SPLIT; b++) s += v[b];
            store(mm, lr, s);
        }
        if (tid == 0) counters[blockIdx.x] = 0;
    }
}

// ---- fma: FP32 weights read directly, FP32 FMA, no split ----
// Block b owns RB weight rows and all of k; thread t reads 16-byte chunks t + i * NT (i < U) of each
// row, so every warp load is 512 contiguous bytes, and keeps MR FP32 sums per row. NT * U = k / 4 issues every load
// of the row before the first FMA. LD picks the weight load (0 ldcs, 1 ldg, 2 nc no_allocate); W2 2 gives a thread
// two adjacent chunks per pair of i, so a warp load is 1024 contiguous bytes.
template <int W2>
__device__ __forceinline__ int fma_chunk(int c0, int tid, int i, int nt) {
    return W2 == 1 ? c0 + i * nt : c0 - tid + 2 * tid + (i & 1) + (i >> 1) * 2 * nt;
}

template <int LD>
__device__ __forceinline__ float4 fma_ld(const float4* p) {
    if constexpr (LD == 0) return __ldcs(p);
    else if constexpr (LD == 1) return __ldg(p);
    else {
        float4 v;
        asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
        return v;
    }
}

template <int MR, int RB, int NT, int U, int MINB, int LD = 0, int W2 = 1>
__global__ void __launch_bounds__(NT, MINB) fma_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int* __restrict__ counters,
    int m, int n, int k) {
    __shared__ float red[NT / 32][RB * MR];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * RB;
    float acc[RB][MR];
#pragma unroll
    for (int q = 0; q < RB; q++)
#pragma unroll
        for (int mm = 0; mm < MR; mm++) acc[q][mm] = 0.f;
#if OKC_PDL
    if (tid < k / 4)
#pragma unroll
        for (int q = 0; q < RB; q++)
#pragma unroll
            for (int i = 0; i < U; i++)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const float4*>(w + (size_t)(n0 + q) * k) + tid + i * NT));
    PDL_WAIT();
    PDL_TRIGGER();
    PDL_PIN(x);
#endif
    for (int c0 = tid; c0 < k / 4; c0 += NT * U) {
        float4 wv[RB][U];
        uint2 xv[MR][U];
#pragma unroll
        for (int q = 0; q < RB; q++)
#pragma unroll
            for (int i = 0; i < U; i++) wv[q][i] = fma_ld<LD>(reinterpret_cast<const float4*>(w + (size_t)(n0 + q) * k) + fma_chunk<W2>(c0, tid, i, NT));
#pragma unroll
        for (int mm = 0; mm < MR; mm++)
#pragma unroll
            for (int i = 0; i < U; i++)
                xv[mm][i] = mm < m ? __ldg(reinterpret_cast<const uint2*>(x + (size_t)mm * k) + fma_chunk<W2>(c0, tid, i, NT)) : make_uint2(0, 0);
#pragma unroll
        for (int i = 0; i < U; i++)
#pragma unroll
            for (int mm = 0; mm < MR; mm++) {
                const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[mm][i].x));
                const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[mm][i].y));
#pragma unroll
                for (int q = 0; q < RB; q++) {
                    acc[q][mm] = fmaf(wv[q][i].x, x01.x, acc[q][mm]);
                    acc[q][mm] = fmaf(wv[q][i].y, x01.y, acc[q][mm]);
                    acc[q][mm] = fmaf(wv[q][i].z, x23.x, acc[q][mm]);
                    acc[q][mm] = fmaf(wv[q][i].w, x23.y, acc[q][mm]);
                }
            }
    }
#pragma unroll
    for (int q = 0; q < RB; q++)
#pragma unroll
        for (int mm = 0; mm < MR; mm++) {
            float v = acc[q][mm];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) red[warp][q * MR + mm] = v;
        }
    __syncthreads();
    if (tid < RB * m) {
        const int q = tid / m, mm = tid % m;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < NT / 32; i++) s += red[i][q * MR + mm];
        out[(size_t)mm * n + n0 + q] = s;
    }
}

template <int MR, int RB, int NT, int U, int MINB, int LD = 0, int W2 = 1>
int occupancy_fma(int, int, int) {
    int nb = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fma_gemv_kernel<MR, RB, NT, U, MINB, LD, W2>, NT, 0);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    return nb * sms;
}

template <int MR, int RB, int NT, int U, int MINB, int LD = 0, int W2 = 1>
void launch_fma(const void* x, const void* w, const void*, void* out, float*, int* counters, int m, int n, int k, int, bool pdl, cudaStream_t stream) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / RB, 1, 1);
    cfg.blockDim = dim3(NT, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    add_pdl(cfg, attr, pdl);
    check_launch(cudaLaunchKernelEx(&cfg, fma_gemv_kernel<MR, RB, NT, U, MINB, LD, W2>, (const __nv_bfloat16*)x, (const float*)w, (float*)out, counters, m, n, k), "fma");
}

// m 1 FP32 router GEMV with K fixed at compile time, one row per CTA, one pass: thread t's weight chunks are all
// loaded before its first FMA. MAP 0 gives thread t the float4 chunks t + i NT (v42's map) with x by uint2 per chunk;
// MAP 1 gives it the chunk pairs 2t, 2t + 1 + j 2NT with x by one uint4 per pair; MAP 2 is MAP 1's chunks with x by
// two uint2 per pair. RED 0 sums the warps' partials in a fixed order in thread 0; RED 1 does it in warp 0 by a
// butterfly over the NT / 32 partials, also a fixed order.
template <int K, int NT, int MAP, int RED, int MINB>
__global__ void __launch_bounds__(NT, MINB) fmk_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out) {
    constexpr int C = K / 4 / NT;
    __shared__ float red[NT / 32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float4* wr = reinterpret_cast<const float4*>(w + (size_t)blockIdx.x * K);
    float4 wv[C];
    float acc = 0.f;
    if constexpr (MAP == 0) {
#pragma unroll
        for (int i = 0; i < C; i++) wv[i] = __ldg(wr + tid + i * NT);
        uint2 xv[C];
#pragma unroll
        for (int i = 0; i < C; i++) xv[i] = __ldg(reinterpret_cast<const uint2*>(x) + tid + i * NT);
#pragma unroll
        for (int i = 0; i < C; i++) {
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[i].x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[i].y));
            acc = fmaf(wv[i].x, a.x, acc); acc = fmaf(wv[i].y, a.y, acc);
            acc = fmaf(wv[i].z, b.x, acc); acc = fmaf(wv[i].w, b.y, acc);
        }
    } else {
#pragma unroll
        for (int j = 0; j < C / 2; j++) {
            wv[2 * j] = __ldg(wr + 2 * tid + j * 2 * NT);
            wv[2 * j + 1] = __ldg(wr + 2 * tid + 1 + j * 2 * NT);
        }
        uint4 xv[C / 2];
#pragma unroll
        for (int j = 0; j < C / 2; j++) {
            if constexpr (MAP == 1) xv[j] = __ldg(reinterpret_cast<const uint4*>(x) + tid + j * NT);
            else {
                const uint2 lo = __ldg(reinterpret_cast<const uint2*>(x) + 2 * tid + j * 2 * NT);
                const uint2 hi = __ldg(reinterpret_cast<const uint2*>(x) + 2 * tid + 1 + j * 2 * NT);
                xv[j] = make_uint4(lo.x, lo.y, hi.x, hi.y);
            }
        }
#pragma unroll
        for (int j = 0; j < C / 2; j++) {
            const uint32_t xs[4] = {xv[j].x, xv[j].y, xv[j].z, xv[j].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xs[2 * h]));
                const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xs[2 * h + 1]));
                const float4 q = wv[2 * j + h];
                acc = fmaf(q.x, a.x, acc); acc = fmaf(q.y, a.y, acc);
                acc = fmaf(q.z, b.x, acc); acc = fmaf(q.w, b.y, acc);
            }
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if constexpr (RED == 0) {
        if (tid == 0) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < NT / 32; i++) s += red[i];
            out[blockIdx.x] = s;
        }
    } else if (warp == 0) {
        float v = lane < NT / 32 ? red[lane] : 0.f;
#pragma unroll
        for (int o = NT / 64; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) out[blockIdx.x] = v;
    }
}

template <int K, int NT, int MAP, int RED, int MINB>
int occupancy_fmk(int, int, int) {
    int nb = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fmk_gemv_kernel<K, NT, MAP, RED, MINB>, NT, 0);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    return nb * sms;
}

template <int K, int NT, int MAP, int RED, int MINB>
void launch_fmk(const void* x, const void* w, const void*, void* out, float*, int*, int m, int n, int k, int, bool pdl, cudaStream_t stream) {
    if (m != 1 || k != K) throw std::runtime_error("fmk: m 1 and K " + std::to_string(K) + " only");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n, 1, 1);
    cfg.blockDim = dim3(NT, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    add_pdl(cfg, attr, false);
    check_launch(cudaLaunchKernelEx(&cfg, fmk_gemv_kernel<K, NT, MAP, RED, MINB>, (const __nv_bfloat16*)x, (const float*)w, (float*)out), "fmk");
}

// ---- rpf: the router's hi + lo pair as exact 26-bit records decoded in registers, with no exception path ----
// A weight's record is its hi low byte, its lo low byte, one code byte and two side bits. Code byte: bit 7 the hi sign,
// bits 4-6 the low three bits of d, bits 0-3 e. Side bits: x (the hi sign xor the lo sign) and d's bit 3. The hi high
// byte is sign | (EB + e); with s = d + 4 the lo high byte is (hi high byte - s) ^ (x << 7), and d 15 (s 19, bit 4 set)
// marks lo zero, whose high byte a mask clears. d in 0 to 8 covers the half-exponent gaps 4 to 12, which are every gap
// a nonzero lo of an FP32 split can have.
// Side words: one 32-bit word per 16 weights in four groups G of four; weight b of group G keeps x at bit
// (8b + 7 + G) mod 32 and d's bit 3 at (8b + 3 + G) mod 32, so a rotate right by G puts them at bits 7 and 3 of byte b.
__device__ __forceinline__ void rpf_decode(uint32_t c, uint32_t sw, int grp, uint32_t eb4, uint32_t hl, uint32_t ll,
                                           uint32_t& h01, uint32_t& h23, uint32_t& l01, uint32_t& l23) {
    const uint32_t h4 = (c & 0x8f8f8f8fu) + eb4;
    h01 = __byte_perm(hl, h4, 0x5140);
    h23 = __byte_perm(hl, h4, 0x7362);
    const uint32_t t = __funnelshift_r(sw, sw, grp);
    const uint32_t s = ((c >> 4) & 0x07070707u) + (t & 0x08080808u) + 0x04040404u;
    // Lo zero clears its whole high byte by a byte mask (prmt sign replication of s bit 4), so the selectors stay constant.
    uint32_t zm;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(zm) : "r"(s << 3));
    const uint32_t l4 = ((h4 - s) & ~zm) ^ (t & 0x80808080);
    l01 = __byte_perm(l4, ll, 0x1504);
    l23 = __byte_perm(l4, ll, 0x3726);
}

// The router at m 8 and 16 on v44a's RED 5 geometry: 8 rows by K / 8 per CTA, four math warps of 256 k each and the
// zeroing helper warp. A warp's 8 (8-row, 32-k) tiles are 13 coalesced 16-byte loads per lane: per tile pair the hi
// low bytes, the lo low bytes and the code bytes, then one side load.
template <int MR>
__global__ void __launch_bounds__(160, 2) rpf_small_kernel(
    const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ wp, float* __restrict__ out,
    int* __restrict__ counters, int m, int n, int k, int base) {
    constexpr int KW = 4, U = 8, SPLIT = 8, ROWS = 8, NT = KW * 32;
    constexpr int MT = (MR + 15) / 16, XH = MR <= 8 ? 1 : 2, MP = MT * 16, NA = 4;
    __shared__ float red[KW * ROWS * MP];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane & 3, r = lane >> 2;
    const int kw = warp;
    const int n0 = blockIdx.x * ROWS;
    if (warp == KW) {
        int* const cell = counters + 512 + blockIdx.x * 16;
        if (blockIdx.y == 0) {
#pragma unroll
            for (int i = 0; i < ROWS * MP / 32; i++) {
                const int idx = lane + i * 32;
                if (idx < ROWS * m) out[(size_t)(idx / ROWS) * n + n0 + idx % ROWS] = 0.f;
            }
            __syncwarp();
            if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(cell + 1) : "memory");
        }
        if (lane == 0) {
            const int target = atomicAdd(cell, 1) / SPLIT + 1;
            int up = 0;
            while (up < target) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(up) : "l"(cell + 1) : "memory");
        }
        __syncthreads();
        return;
    }
    const int kps = k / SPLIT, kwlen = kps / KW;
    const int k0 = blockIdx.y * kps + kw * kwlen;
    const size_t blk = (size_t)blockIdx.x * (k / 256) + k0 / 256;
    const uint4* src = wp + blk * 13 * 32 + lane;
    uint4 pv[13];
#pragma unroll
    for (int s = 0; s < 13; s++) pv[s] = ld_stream(src + s * 32);
    const uint4 zero = make_uint4(0, 0, 0, 0);
    uint4 xv[MT][XH][U];
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
        for (int h = 0; h < XH; h++) {
            const int row = t * 16 + h * 8 + r;
#pragma unroll
            for (int j = 0; j < U; j++)
                xv[t][h][j] = row < m ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)row * k + k0 + j * 32 + g * 8)) : zero;
        }
    const uint32_t eb4 = (uint32_t)(base & 0xff) * 0x01010101u;
    const uint32_t sws[4] = {pv[12].x, pv[12].y, pv[12].z, pv[12].w};

    float acc[NA][MT][4];
#pragma unroll
    for (int a = 0; a < NA; a++)
#pragma unroll
        for (int t = 0; t < MT; t++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[a][t][i] = 0.f;
#pragma unroll
    for (int j = 0; j < U; j++) {
        const uint4 qh = pv[3 * (j / 2)], ql = pv[3 * (j / 2) + 1], qc = pv[3 * (j / 2) + 2];
        const uint32_t sw = sws[j / 2];
        const uint32_t hla = j & 1 ? qh.z : qh.x, hlb = j & 1 ? qh.w : qh.y;
        const uint32_t lla = j & 1 ? ql.z : ql.x, llb = j & 1 ? ql.w : ql.y;
        const uint32_t ca = j & 1 ? qc.z : qc.x, cb = j & 1 ? qc.w : qc.y;
        uint4 wv, w2v;
        rpf_decode(ca, sw, 2 * (j & 1), eb4, hla, lla, wv.x, wv.y, w2v.x, w2v.y);
        rpf_decode(cb, sw, 2 * (j & 1) + 1, eb4, hlb, llb, wv.z, wv.w, w2v.z, w2v.w);
#pragma unroll
        for (int t = 0; t < MT; t++) {
            const uint4 xa = xv[t][0][j], xb = XH == 2 ? xv[t][XH - 1][j] : zero;
            const uint32_t a1[4] = {xa.x, xb.x, xa.y, xb.y};
            const uint32_t a2[4] = {xa.z, xb.z, xa.w, xb.w};
            const uint32_t b1[2] = {wv.x, wv.y}, b2[2] = {wv.z, wv.w};
            const uint32_t c1[2] = {w2v.x, w2v.y}, c2[2] = {w2v.z, w2v.w};
            mma_free(acc[0][t], a1, b1);
            mma_free(acc[1][t], a2, b2);
            mma_free(acc[2][t], a1, c1);
            mma_free(acc[3][t], a2, c2);
        }
    }

    float* mine = red + kw * ROWS * MP;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        float c[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            c[i] = acc[0][t][i];
#pragma unroll
            for (int a = 1; a < NA; a++) c[i] += acc[a][t][i];
        }
        const int lr = 2 * g, m0 = t * 16 + r;
        mine[lr * MP + m0] = c[0];
        mine[(lr + 1) * MP + m0] = c[1];
        mine[lr * MP + m0 + 8] = c[2];
        mine[(lr + 1) * MP + m0 + 8] = c[3];
    }
    __syncthreads();
    const int total = ROWS * m;
    for (int idx = tid; idx < total; idx += NT) {
        const int mm = idx / ROWS, lr = idx % ROWS;
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < KW; q++) v += red[(q * ROWS + lr) * MP + mm];
        asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(out + (size_t)mm * n + n0 + lr), "f"(v) : "memory");
    }
}

template <int MR>
int occupancy_rpfs(int, int, int) {
    int nb = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, rpf_small_kernel<MR>, 160, 0);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    return nb * sms;
}

// The launcher takes the decode base in its split argument; the split is 8.
template <int MR>
void launch_rpfs(const void* x, const void* w, const void*, void* out, float*, int* counters, int m, int n, int k, int base, bool, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        if (n / 8 * 8 > occupancy_rpfs<MR>(n, k, 8)) throw std::runtime_error("rpfs: red.add grid exceeds residency");
        if (m > MR || k % 2048) throw std::runtime_error("rpfs: m or k out of range");
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / 8, 8, 1);
    cfg.blockDim = dim3(160, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    add_pdl(cfg, attr, false);
    check_launch(cudaLaunchKernelEx(&cfg, rpf_small_kernel<MR>, (const __nv_bfloat16*)x, (const uint4*)w, (float*)out,
                                    counters, m, n, k, base), "rpfs");
}


// ---- rpp: router m 1 on the exact 26-bit records, with the decode under the record stream ----
// One row per CTA at 256 threads; a thread owns the 4-weight chunks i < 8 of the row and the same x chunks as fmk's MAP 0.
// A warp's 3,328 bytes are contiguous, 32 lanes per load. A thread's 26 words, in load order, with h, l, c a chunk's hi low
// bytes, lo low bytes and code bytes and sw the side word of chunks 0-3 or 4-7:
//   sw0 h0 l0 c0 | h1 l1 c1 h2 | l2 c2 h3 l3 | c3 sw1 h4 l4 | c4 h5 l5 c5 | h6 l6 c6 h7 | l7 c7
// so a chunk decodes as soon as the load holding its last word lands. Four loads are in flight when a chunk's decode starts.
// The scheduler would lift every load over the decode and leave the decode exposed after the last landing, so each later
// load's address takes the FMA chains through the last decoded chunk, masked by a zero from the launch argument.
template <int L, int E>
__device__ __forceinline__ void rpp_lds(const uint4* src, const uint2* tail, uint32_t* w, uint32_t dep) {
    if constexpr (L < E) {
        if constexpr (L < 6) {
            const uint4 v = __ldg(src + L * 32 + dep);
            w[4 * L] = v.x; w[4 * L + 1] = v.y; w[4 * L + 2] = v.z; w[4 * L + 3] = v.w;
        } else {
            const uint2 v = __ldg(tail + dep);
            w[24] = v.x; w[25] = v.y;
        }
        rpp_lds<L + 1, E>(src, tail, w, dep);
    }
}

// Chunk I's load, and its h word's place in the load order; its l and c words follow h, and sw1 takes place 13.
template <int I> inline constexpr int RPP_LOAD = I < 5 ? I : I - 1;
template <int I> inline constexpr int RPP_H = 3 * I + (I < 4 ? 1 : 2);

template <int I>
__device__ __forceinline__ void rpp_step(const uint4* src, const uint2* tail, uint32_t eb4, uint32_t z, uint32_t* w, const uint2* xv, float& ah, float& al) {
    constexpr int E1 = RPP_LOAD<I> + 4 < 7 ? RPP_LOAD<I> + 4 : 7;
    constexpr int E0 = I == 0 ? 0 : (RPP_LOAD<I - 1> + 4 < 7 ? RPP_LOAD<I - 1> + 4 : 7);
    uint32_t dep = 0;
    if constexpr (I > 0) dep = (__float_as_uint(ah) | __float_as_uint(al)) & z;
    rpp_lds<E0, E1>(src, tail, w, dep);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[I].x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[I].y));
    uint32_t h01, h23, l01, l23;
    rpf_decode(w[RPP_H<I> + 2], w[I < 4 ? 0 : 13], I % 4, eb4, w[RPP_H<I>], w[RPP_H<I> + 1], h01, h23, l01, l23);
    ah = fmaf(__uint_as_float(h01 << 16), a.x, ah); ah = fmaf(__uint_as_float(h01 & 0xffff0000u), a.y, ah);
    ah = fmaf(__uint_as_float(h23 << 16), b.x, ah); ah = fmaf(__uint_as_float(h23 & 0xffff0000u), b.y, ah);
    al = fmaf(__uint_as_float(l01 << 16), a.x, al); al = fmaf(__uint_as_float(l01 & 0xffff0000u), a.y, al);
    al = fmaf(__uint_as_float(l23 << 16), b.x, al); al = fmaf(__uint_as_float(l23 & 0xffff0000u), b.y, al);
}

template <int K>
__global__ void __launch_bounds__(256, 2) rpp_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ wp, float* __restrict__ out, int base) {
    static_assert(K == 8192);
    constexpr int NT = 256, C = 8, RS = 6 * NT + NT / 2;
    __shared__ float red[NT / 32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint4* row = wp + (size_t)blockIdx.x * RS;
    const uint4* src = row + warp * 208 + lane;
    const uint2* tail = reinterpret_cast<const uint2*>(row + warp * 208 + 192) + lane;
    const uint2* xp = reinterpret_cast<const uint2*>(x) + tid;
    const uint32_t eb4 = (uint32_t)(base & 0xff) * 0x01010101u, z = (uint32_t)base >> 8;
    uint32_t w[26];
    uint2 xv[C];
#pragma unroll
    for (int i = 0; i < C; i++) xv[i] = __ldg(xp + i * NT);
    float ah = 0.f, al = 0.f;
    rpp_step<0>(src, tail, eb4, z, w, xv, ah, al);
    rpp_step<1>(src, tail, eb4, z, w, xv, ah, al);
    rpp_step<2>(src, tail, eb4, z, w, xv, ah, al);
    rpp_step<3>(src, tail, eb4, z, w, xv, ah, al);
    rpp_step<4>(src, tail, eb4, z, w, xv, ah, al);
    rpp_step<5>(src, tail, eb4, z, w, xv, ah, al);
    rpp_step<6>(src, tail, eb4, z, w, xv, ah, al);
    rpp_step<7>(src, tail, eb4, z, w, xv, ah, al);
    float acc = ah + al;
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < NT / 32; i++) s += red[i];
        out[blockIdx.x] = s;
    }
}

template <int K>
int occupancy_rpp(int, int, int) {
    int nb = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, rpp_gemv_kernel<K>, 256, 0);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    return nb * sms;
}

// The launcher takes the decode base in its split argument; the base is under 256, so its high bits are the zero above.
template <int K>
void launch_rpp(const void* x, const void* w, const void*, void* out, float*, int*, int m, int n, int k, int base, bool, cudaStream_t stream) {
    if (m != 1 || k != K) throw std::runtime_error("rpp: m 1 and K " + std::to_string(K) + " only");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    add_pdl(cfg, attr, false);
    check_launch(cudaLaunchKernelEx(&cfg, rpp_gemv_kernel<K>, (const __nv_bfloat16*)x, (const uint4*)w, (float*)out, base), "rpp");
}


template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
cudaLaunchConfig_t small_config(int n, int split, cudaStream_t stream, cudaLaunchAttribute* attr) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / (RW * RG * 8), split, 1);
    cfg.blockDim = dim3(RW * KW * 32 + (RED == 5 || RED == 6 ? 32 : 0), 1, 1);
    cfg.stream = stream;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = split;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = RED == 0 || RED == 2 || RED == 5 || RED == 6 ? 0 : 1;
    return cfg;
}

// Blocks of an [n, k] x split launch that can be resident at once on the whole GPU, counting
// cluster placement for cluster launches.
template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
int occupancy_small(int n, int, int split) {
    auto kern = small_gemm_kernel<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if constexpr (RED != 0 && RED != 2 && RED != 5 && RED != 6) {
        cudaLaunchAttribute attr[1];
        cudaLaunchConfig_t cfg = small_config<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>(n, split, 0, attr);
        int nc = 0;
        cudaOccupancyMaxActiveClusters(&nc, kern, &cfg);
        return nc * split;
    }
    int nb = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, RW * KW * 32 + (RED == 5 || RED == 6 ? 32 : 0), 0);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    return nb * sms;
}

template <int MT, int WARPS, int STAGES, int KS, bool TWO_W, bool OUT_F32>
int occupancy_skinny(int, int, int) {
    constexpr int SMEM = STAGES * ((TWO_W ? 2 : 1) * WARPS * 8 + MT * 16) * (KS * 2 + 64);
    int nb = 0;
    cudaFuncSetAttribute(skinny_gemm_kernel<MT, WARPS, STAGES, KS, TWO_W, OUT_F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, skinny_gemm_kernel<MT, WARPS, STAGES, KS, TWO_W, OUT_F32>, WARPS * 32, SMEM);
    return nb * 132;
}

template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
void launch_small(const void* x, const void* w, const void*, void* out, float* ws, int* counters, int m, int n, int k, int split, bool pdl, cudaStream_t stream) {
    auto kern = small_gemm_kernel<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        // RED 5 and 6 wait on a flag another CTA of the grid raises, so the whole grid must be able to be resident.
        if constexpr (RED == 5 || RED == 6) {
            if (n / (RW * RG * 8) * split > occupancy_small<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>(n, k, split))
                throw std::runtime_error("small: red.add grid exceeds residency");
        }
        configured = true;
    }
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t cfg = small_config<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>(n, split, stream, attr);
    add_pdl(cfg, attr, pdl);
    check_launch(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, out, ws, counters, m, n, k, k / split), "small");
}

// ---- row: m 1 GEMV on row-major W, block b owns rows [b * RPB, (b + 1) * RPB) and all of K ----
// Every thread issues all RPB * K / (THREADS * 8) of its 16-byte weight loads before the first FMA, so the
// hardware block scheduler balances n / RPB small blocks across SMs.
__device__ __forceinline__ uint4 ldg_nc_na(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template <int THREADS, int RPB, int K, int MINB>
__global__ void __launch_bounds__(THREADS, MINB) row_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out) {
    constexpr int NWARP = THREADS / 32;
    constexpr int PER_ROW = K / (THREADS * 8);
    constexpr int LPT = RPB * PER_ROW;
    static_assert(K % (THREADS * 8) == 0, "K");
    __shared__ float red[RPB][NWARP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const __nv_bfloat16* src = w + (size_t)blockIdx.x * RPB * K;
    uint4 wv[LPT];
#pragma unroll
    for (int i = 0; i < LPT; i++) wv[i] = ldg_nc_na(src + (size_t)(i * THREADS + tid) * 8);
    PDL_WAIT();
    PDL_TRIGGER();
    PDL_PIN(x);
    float acc[RPB];
#pragma unroll
    for (int r = 0; r < RPB; r++) acc[r] = 0.f;
    uint4 xv[PER_ROW];
#pragma unroll
    for (int j = 0; j < PER_ROW; j++) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + (j * THREADS + tid) * 8));
#pragma unroll
    for (int i = 0; i < LPT; i++) {
        const int r = i / PER_ROW, j = i % PER_ROW;
        const uint32_t wa[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w}, xa[4] = {xv[j].x, xv[j].y, xv[j].z, xv[j].w};
#pragma unroll
        for (int q = 0; q < 4; q++) {
            acc[r] = fmaf(__uint_as_float(wa[q] << 16), __uint_as_float(xa[q] << 16), acc[r]);
            acc[r] = fmaf(__uint_as_float(wa[q] & 0xffff0000u), __uint_as_float(xa[q] & 0xffff0000u), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPB; r++) {
#pragma unroll
        for (int o = 16; o; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], o);
        if (NWARP > 1 && lane == 0) red[r][warp] = acc[r];
    }
    if constexpr (NWARP > 1) {
        __syncthreads();
        if (tid < RPB) {
            float sum = 0.f;
#pragma unroll
            for (int q = 0; q < NWARP; q++) sum += red[tid][q];
            out[blockIdx.x * RPB + tid] = __float2bfloat16_rn(sum);
        }
    } else if (tid < RPB) {
        out[blockIdx.x * RPB + tid] = __float2bfloat16_rn(acc[tid]);
    }
}

template <int THREADS, int RPB, int K, int MINB>
int occupancy_row(int, int, int) {
    int nb = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, row_gemv_kernel<THREADS, RPB, K, MINB>, THREADS, 0);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    return nb * sms;
}

template <int THREADS, int RPB, int K, int MINB>
void launch_row(const void* x, const void* w, const void*, void* out, float*, int*, int m, int n, int k, int, bool pdl, cudaStream_t stream) {
    if (m != 1 || k != K || n % RPB != 0) throw std::runtime_error("row: needs m 1, k " + std::to_string(K) + ", n a multiple of RPB");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / RPB, 1, 1);
    cfg.blockDim = dim3(THREADS, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    add_pdl(cfg, attr, pdl);
    check_launch(cudaLaunchKernelEx(&cfg, row_gemv_kernel<THREADS, RPB, K, MINB>, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w,
                                    (__nv_bfloat16*)out), "row");
}
// ztr: one row per block from the 12-bit ztr_pack records, the dot product taken on the tensor core. Each warp
// slice of KW k is a 16 x KW/16 matrix A[i][c] = w[k0 + i KW/16 + c] (16 segments) and B[c][j] = x[k0 + j KW/16 + c];
// the row's sum is the trace of A B, which two n8 tiles of m16n8k16 mma per k16 step hold on their diagonals. The
// k labels are permuted (the same way in A and B) so that lane (g, t) owns 4S consecutive weights of segments g
// and g + 8, from 8S low bytes and 4S code bytes per slice. Weights outside the code window decode clamped; up to
// ES per-row (k, FP32 delta) slots correct them. base4 arrives in the launcher's split argument.
__device__ __forceinline__ uint4 ztr_decode8(uint32_t lo0, uint32_t lo1, uint32_t q, uint32_t base4) {
    const uint32_t hi0 = (q & 0x87878787u) + base4;
    const uint32_t hi1 = ((q >> 4) & 0x07070707u) + ((q & 0x08080808u) << 4) + base4;
    return make_uint4(__byte_perm(lo0, hi0, 0x5140), __byte_perm(lo0, hi0, 0x7362), __byte_perm(lo1, hi1, 0x5140),
                      __byte_perm(lo1, hi1, 0x7362));
}

// FMT 6 decode of rec11m1's 11-bit record: the code byte carries two weights (sign bit 7 and offset bits 0-1; sign bit 3
// and offset bits 4-5); the odd slice's step 1 sits in the spare bits 2 (h 0) and 6 (h 1) of the three code words W0
// (sign), W1 (offset bit 0) and W2 (offset bit 1).
// DQ 4 reads r11_pack's dq 4 layout: each code byte holds weight i's selector s << 2 | o in bits 0-2 and weight i + 4's
// in bits 4-6, and the odd slice's step 1 sits in bits 3 and 7 of W0 (offset bit 0), W1 (offset bit 1) and W2 (sign).
// One PRMT of a masked word picks the eight high bytes from a two-register table: l0 holds base + 0 .. 3 in bytes
// 0 .. 3 (the launcher passes it as base4, so byte 0 stays the window base the correction reads) and l1 the same with
// each byte's sign bit set.
__device__ __forceinline__ uint32_t r11_lut(uint32_t l0, uint32_t l1, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(l0), "r"(l1), "r"(sel));
    return d;
}

__device__ __forceinline__ uint4 r11_lut8(uint32_t lo0, uint32_t lo1, uint32_t sel, uint32_t l0) {
    const uint32_t l1 = l0 | (0x01010101u << 7);
    const uint32_t hl = r11_lut(l0, l1, sel), hh = r11_lut(l0, l1, sel >> 16);
    return make_uint4(__byte_perm(lo0, hl, 0x6140), __byte_perm(lo0, hh, 0x6342), __byte_perm(lo1, hl, 0x7150),
                      __byte_perm(lo1, hh, 0x7352));
}

template <int DQ>
__device__ __forceinline__ uint4 r11_decode8a(uint32_t lo0, uint32_t lo1, uint32_t q, uint32_t base4) {
    if constexpr (DQ == 4) return r11_lut8(lo0, lo1, q & 0x77777777u, base4);
    const uint32_t hi0 = (q & 0x83838383u) + base4;
    const uint32_t hi1 = ((q >> 4) & 0x03030303u) + ((q & 0x08080808u) << 4) + base4;
    return make_uint4(__byte_perm(lo0, hi0, 0x5140), __byte_perm(lo0, hi0, 0x7362), __byte_perm(lo1, hi1, 0x5140),
                      __byte_perm(lo1, hi1, 0x7362));
}

template <int DQ>
__device__ __forceinline__ uint4 r11_decode8b(uint32_t lo0, uint32_t lo1, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t base4) {
    if constexpr (DQ == 4)
        return r11_lut8(lo0, lo1, ((w0 >> 3) & 0x11111111u) | ((w1 >> 2) & 0x22222222u) | ((w2 >> 1) & 0x44444444u), base4);
    const uint32_t hi0 = ((w1 >> 2) & 0x01010101u) + ((w2 >> 1) & 0x02020202u) + (((w0 >> 2) & 0x01010101u) << 7) + base4;
    const uint32_t hi1 = ((w1 >> 6) & 0x01010101u) + ((w2 >> 5) & 0x02020202u) + (((w0 >> 6) & 0x01010101u) << 7) + base4;
    return make_uint4(__byte_perm(lo0, hi0, 0x5140), __byte_perm(lo0, hi0, 0x7362), __byte_perm(lo1, hi1, 0x5140),
                      __byte_perm(lo1, hi1, 0x7362));
}

// 32-bit destinations, so the compiler cannot see the zero upper bits the decode-base tie below relies on.
__device__ __forceinline__ uint32_t ztr_ld32w(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ztr_ld16w(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void ztr_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int S>
__device__ __forceinline__ void ztr_ld(uint32_t* d, const void* p) {
    if constexpr (S == 4) {
        uint4 v;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
    } else if constexpr (S == 2) {
        uint2 v;
        asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
        d[0] = v.x; d[1] = v.y;
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(d[0]) : "l"(p));
    }
}

template <int S>
__device__ __forceinline__ void ztr_ldx(uint32_t* d, const __nv_bfloat16* p) {
    if constexpr (S == 2) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
        d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
    } else {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
        d[0] = v.x; d[1] = v.y;
    }
}

template <int THREADS, int RPB, int KW, int K, int MINB, int ES, int FMT = 0, int DQ = 0>
__global__ void __launch_bounds__(THREADS, MINB) ztr_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ rec, const int2* __restrict__ slots,
    __nv_bfloat16* __restrict__ out, uint32_t base4, int tail) {
    constexpr int NWARP = THREADS / 32, S = KW / 256, SEG = KW / 16, NSL = K / KW, PER = NSL / NWARP;
    // o m 1, the one ztr entry with several rows per block, takes the three-step epilogue below.
    // FMT 6 sums its entries on every lane, so it takes the full-warp epilogue.
    constexpr bool Z4 = RPB > 1 && FMT == 0;
    static_assert(NSL % NWARP == 0 && (S == 1 || S == 2) && ES * RPB <= 32, "shape");
    static_assert(FMT == 0 || (FMT == 6 && S == 2 && PER % 2 == 0 && RPB == 2), "fmt 6 shape");
    static_assert(DQ == 0 || FMT == 6, "DQ is an FMT 6 decode");
    // FMT 6: per block two 11K/8-byte rows, then tail bytes of header and entries.
    constexpr int RS = FMT ? K / 8 * 11 : K / 2 * 3;
    __shared__ float red[RPB][NWARP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint8_t* row = rec + (size_t)blockIdx.x * (FMT ? RPB * RS + tail : RPB * RS);
    uint32_t lo[RPB][PER][2 * S], q[RPB][PER][S];
#pragma unroll
    for (int r = 0; r < RPB; r++)
#pragma unroll
        for (int i = 0; i < PER; i++) ztr_ld<2 * S>(lo[r][i], row + r * RS + (size_t)((i * NWARP + warp) * 32 + lane) * 8 * S);
#pragma unroll
    for (int r = 0; r < RPB; r++)
#pragma unroll
        for (int i = 0; i < PER; i++) {
            if constexpr (FMT == 0) {
                ztr_ld<S>(q[r][i], row + r * RS + K + (size_t)((i * NWARP + warp) * 32 + lane) * 4 * S);
            } else if (i % 2 == 0) {
                ztr_ld<2>(q[r][i], row + r * RS + K + (size_t)((i / 2 * NWARP + warp) * 32 + lane) * 8);
            } else {
                ztr_ld<1>(q[r][i], row + r * RS + K + K / 4 + (size_t)((i / 2 * NWARP + warp) * 32 + lane) * 4);
                q[r][i][1] = 0u;
            }
        }
    // Warp 0 takes the block's exception slots (lane l: row l / ES, slot l % ES) and their x[k]. ptxas sinks a load
    // to its first use, so the warp's decode base takes e.x >> 31 (zero, k being non-negative) to issue the slot load
    // with the record loads.
    const int er = (lane / ES) % RPB;
    int2 e = make_int2(0, 0);
    float xe = 0.f;
    if (FMT == 0 && warp == 0) {
        e = __ldg(slots + ((size_t)blockIdx.x * RPB + er) * ES + lane % ES);
        base4 += (uint32_t)e.x >> 31;
    }
    // FMT 6: thread tid takes entry tid; the header's u16 output rows go to threads 0 and 1. The zero upper bits of both
    // loads and the last record word (masked by a zero the compiler cannot see) join the decode base, so ptxas issues
    // them with the records instead of sinking them to their first use after the mma loop.
    uint32_t ent = 0u, orow = 0u;
    if constexpr (FMT == 6) {
        const uint32_t hm0 = base4 >> 31;
        const uint8_t* tl = row + RPB * RS;
        if (4 + 4 * tid < tail) ent = ztr_ld32w(tl + 4 + 4 * tid);
        if (tid < RPB) orow = ztr_ld16w(tl + 2 * tid);
        base4 += (ent & hm0) + (orow >> 16) + (lo[RPB - 1][PER - 1][2 * S - 1] & hm0);
    }
    PDL_WAIT();
    PDL_TRIGGER();
    PDL_PIN(x);
    if (FMT == 0 && warp == 0) xe = __bfloat162float(x[e.x]);
    float v[RPB];
    uint32_t xa[PER][2 * S], xb[PER][2 * S];
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const __nv_bfloat16* xs = x + (i * NWARP + warp) * KW + 4 * S * t;
        ztr_ldx<S>(xa[i], xs + SEG * g);
        ztr_ldx<S>(xb[i], xs + SEG * (g + 8));
    }
#pragma unroll
    for (int r = 0; r < RPB; r++) {
        float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < PER; i++) {
#pragma unroll
            for (int s = 0; s < S; s++) {
                uint4 d;
                if constexpr (FMT == 0) d = ztr_decode8(lo[r][i][2 * s], lo[r][i][2 * s + 1], q[r][i][s], base4);
                else if (i % 2 == 0 || s == 0) d = r11_decode8a<DQ>(lo[r][i][2 * s], lo[r][i][2 * s + 1], q[r][i][i % 2 == 0 ? s : 0], base4);
                else d = r11_decode8b<DQ>(lo[r][i][2], lo[r][i][3], q[r][i ^ 1][0], q[r][i ^ 1][1], q[r][i][0], base4);
                ztr_mma(c0, d.x, d.z, d.y, d.w, xa[i][2 * s], xa[i][2 * s + 1]);
                ztr_mma(c1, d.x, d.z, d.y, d.w, xb[i][2 * s], xb[i][2 * s + 1]);
            }
        }
        v[r] = g == 2 * t ? c0[0] + c1[2] : g == 2 * t + 1 ? c0[1] + c1[3] : 0.f;
        if (!Z4 && FMT == 0 && warp == 0 && lane < ES * RPB && er == r) v[r] = fmaf(__int_as_float(e.y), xe, v[r]);
        if constexpr (FMT == 6) {
            if (r == RPB - 1) {
                // the entry's correction w - clamp(w), clamp being the record's own decode of w
                const uint32_t b = base4 & 0xffu, w = (ent >> 15) & 0xffffu, e7 = (w >> 8) & 0x7fu;
                const uint32_t c = (w & 0x80ffu) | (min(max(e7, b), b + 3u) << 8);
                const float f = __uint_as_float(w << 16) - __uint_as_float(c << 16);
                const float ex = (ent >> 31) ? f * __bfloat162float(x[ent & 0x1fffu]) : 0.f;
                const uint32_t re = (ent >> 13) & 3u;
#pragma unroll
                for (int rr = 0; rr < RPB; rr++)
                    if (rr == re) v[rr] += ex;
            }
        }
    }
    if constexpr (Z4) {
    // The mma leaves a row's sum on the eight lanes 4g + t with g = 2t or 2t + 1; xor 4, 9 and 18 gather them on lane 0.
    // The exception products stay apart in shared memory and join in the row's final sum.
    __shared__ float exc[ES * RPB];
    if (warp == 0 && lane < ES * RPB) exc[lane] = __int_as_float(e.y) * xe;
#pragma unroll
    for (int r = 0; r < RPB; r++) {
        v[r] += __shfl_xor_sync(0xffffffffu, v[r], 4);
        v[r] += __shfl_xor_sync(0xffffffffu, v[r], 9);
        v[r] += __shfl_xor_sync(0xffffffffu, v[r], 18);
        if (lane == 0) red[r][warp] = v[r];
    }
    __syncthreads();
    if (tid < RPB) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < NWARP; w++) sum += red[tid][w];
#pragma unroll
        for (int j = 0; j < ES; j++) sum += exc[tid * ES + j];
        out[blockIdx.x * RPB + tid] = __float2bfloat16_rn(sum);
    }
    } else {
#pragma unroll
    for (int r = 0; r < RPB; r++) {
#pragma unroll
        for (int o = 16; o; o >>= 1) v[r] += __shfl_xor_sync(0xffffffffu, v[r], o);
        if (lane == 0) red[r][warp] = v[r];
    }
    __syncthreads();
    if (tid < RPB) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < NWARP; w++) sum += red[tid][w];
        out[FMT ? orow : blockIdx.x * RPB + tid] = __float2bfloat16_rn(sum);
    }
    }
}

template <int THREADS, int RPB, int KW, int K, int MINB, int ES, int FMT = 0, int DQ = 0>
int occupancy_ztr(int, int, int) {
    int nb = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, ztr_gemv_kernel<THREADS, RPB, KW, K, MINB, ES, FMT, DQ>, THREADS, 0);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    return nb * sms;
}

// FMT 6 takes its decode base in the split argument's low byte and its tail bytes above it; DQ 4 takes its table.
template <int THREADS, int RPB, int KW, int K, int MINB, int ES, int FMT = 0, int DQ = 0>
void launch_ztr(const void* x, const void* w, const void* w2, void* out, float*, int*, int m, int n, int k, int base4, bool pdl, cudaStream_t stream) {
    if (m != 1 || k != K || n % RPB != 0) throw std::runtime_error("ztr: needs m 1, k " + std::to_string(K) + ", n a multiple of RPB");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / RPB, 1, 1);
    cfg.blockDim = dim3(THREADS, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    add_pdl(cfg, attr, pdl);
    const uint32_t b4 = FMT ? (uint32_t)(base4 & 0xff) * 0x01010101u + (DQ == 4 ? 0x03020100u : 0u) : (uint32_t)base4;
    check_launch(cudaLaunchKernelEx(&cfg, ztr_gemv_kernel<THREADS, RPB, KW, K, MINB, ES, FMT, DQ>, (const __nv_bfloat16*)x, (const uint8_t*)w,
                                    (const int2*)w2, (__nv_bfloat16*)out, b4, FMT ? base4 >> 8 : 0), "ztr");
}
"""

SMALL_BINDING = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

typedef void (*launch_fn)(const void*, const void*, const void*, void*, float*, int*, int, int, int, int, bool, cudaStream_t);
typedef int (*occ_fn)(int, int, int);
DECLS
static const launch_fn TABLE[] = {ENTRIES};
static const occ_fn OCC[] = {OCCS};

int64_t small_occupancy(int64_t config_id, int64_t n, int64_t k, int64_t split) { return OCC[config_id](n, k, split); }

void small_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws,
                torch::Tensor counters, int64_t config_id, int64_t split, bool pdl) {
    TORCH_CHECK(config_id >= 0 && config_id < (int64_t)(sizeof(TABLE) / sizeof(TABLE[0])), "unknown config id ", config_id);
    TABLE[config_id](x.data_ptr(), w.data_ptr(), w2.data_ptr(), out.data_ptr(), ws.data_ptr<float>(), counters.data_ptr<int>(),
                     x.size(0), out.size(1), x.size(1), split, pdl, at::cuda::getCurrentCUDAStream());
}

"""


def tile(w):
    """[n, k] -> [n/8, k/32, 32, 8]: lane r*4 + g of a warp holds w[8i + r, 32j + 8g : 32j + 8g + 8]."""
    n, k = w.shape
    return w.view(n // 8, 8, k // 32, 4, 8).permute(0, 2, 1, 3, 4).contiguous()


def tile_pair(hi, lo):
    """The hi and lo tiles of each (8-row, 32-k) block side by side: [n/8, k/32, 2, 32, 8]."""
    return torch.stack([tile(hi), tile(lo)], dim=2).contiguous()



WG_CUDA = r"""
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace cg = cooperative_groups;

__device__ __forceinline__ uint32_t saddr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(saddr(b)), "r"(n));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(saddr(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(saddr(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile(
        "{\n.reg .pred P1;\nLAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(saddr(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(saddr(dst)), "l"((uint64_t)map), "r"(saddr(bar)), "r"(c0), "r"(c1) : "memory");
}

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
        :: "r"(saddr(dst)), "l"(src), "r"(bytes), "r"(saddr(bar)), "l"(pol) : "memory");
}

// K-major operand in 128-byte-swizzled rows: SBO = 1024 bytes between 8-row groups, LBO unused.
__device__ __forceinline__ uint64_t desc_sw128(const void* p) {
    return (uint64_t)((saddr(p) >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

template <int N> __device__ __forceinline__ void wgmma(float* d, uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wgmma<16>(float* d, uint64_t da, uint64_t db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "l"(da), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma<32>(float* d, uint64_t da, uint64_t db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(da), "l"(db), "r"(1));
}

template <int NR> __device__ __forceinline__ void fence_regs(float* d) {
#pragma unroll
    for (int i = 0; i < NR; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}

// Split-K wgmma GEMM with a push epilogue. S (the split, equal to the cluster size) and KS (k per ring
// stage, a multiple of 128) are compile-time. Each CTA folds its K groups' accumulators in
// shared memory, ranks 1..S-1 push their FP32 tile from registers into rank 0's receive slots with st.async,
// which completes rank 0's mbarrier by byte count, and rank 0 sums, transposes through shared memory and
// stores BF16 in 16-byte vectors.
// Slots keep each warpgroup's registers in place: float4 q of thread t at [q][128][4], so every push and
// read is one conflict-free 16-byte access per thread.
template <int RT, int C, int STAGES, int N, int MINB, int HINT, int S, int KS, int UNEVEN>
struct Wgp {
    static constexpr int ROWS = 64 * RT;
    static constexpr int KG = C / RT;
    static constexpr int KC = KS / 128;
    static constexpr int W_BOX = ROWS * 128;
    static constexpr int X_BOX = N * 128;
    static constexpr int W_BYTES = 2 * W_BOX;
    static constexpr int W_STAGE = KC * W_BYTES;
    static constexpr int STAGE = W_STAGE + 2 * KC * X_BOX;
    static constexpr int NACC = N / 2;
    static constexpr int SLOT = 128 * NACC * 4;
    static constexpr int FOLD = (KG - 1) * RT * SLOT;
    static constexpr int RECV = (S - 1) * RT * SLOT;
    static constexpr int SMEM = STAGES * STAGE + FOLD + RECV + 1024;
};

template <int RT, int C, int STAGES, int N, int MINB, int HINT, int S, int KS, int UNEVEN>
__global__ void __launch_bounds__((C * 4 + 1) * 32, MINB) wgp_gemm_kernel(
    const uint8_t* __restrict__ wp, const __grid_constant__ CUtensorMap xmap,
    __nv_bfloat16* __restrict__ out, int m, int n, int k) {
    using P = Wgp<RT, C, STAGES, N, MINB, HINT, S, KS, UNEVEN>;
    constexpr int ROWS = P::ROWS, KG = P::KG, KC = P::KC, W_BOX = P::W_BOX, X_BOX = P::X_BOX;
    constexpr int W_BYTES = P::W_BYTES, W_STAGE = P::W_STAGE, STAGE = P::STAGE, NACC = P::NACC, SLOT = P::SLOT;
    constexpr bool PUSH = S > 1;
    static_assert(STAGES % KG == 0, "STAGES must be a multiple of C / RT");
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t full[STAGES], empty[STAGES], recvbar;
    uint8_t* ring = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    float4* fold = reinterpret_cast<float4*>(ring + STAGES * STAGE);
    float4* recv = reinterpret_cast<float4*>(ring + STAGES * STAGE + P::FOLD);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rank = blockIdx.y;
    const int n_block = blockIdx.x * ROWS;
    const int ks_total = k / KS;
    // Rank 0 takes UNEVEN extra KS steps, since it alone runs the reduction and the store after its mainloop.
    const int n0 = ks_total / S + UNEVEN, rest = ks_total - n0;
    const int s0 = rank == 0 ? 0 : n0 + (rank - 1) * rest / (S - 1);
    const int nst = rank == 0 ? n0 : n0 + rank * rest / (S - 1) - s0;

    if (tid == 0) {
        for (int i = 0; i < STAGES; i++) { mbar_init(&full[i], 1); mbar_init(&empty[i], 4 * RT); }
        if (PUSH && rank == 0) {
            mbar_init(&recvbar, 1);
            mbar_expect_tx(&recvbar, (S - 1) * RT * SLOT);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();
    // Peers push into rank 0 only after this barrier's wait, so rank 0's receive barrier exists by then.
    if (PUSH) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    float acc[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) acc[i] = 0.f;
    const int wg = warp >> 2, rt = wg % RT, kg = wg / RT;

    if (warp == C * 4) {
        if (lane == 0) {
            asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&xmap) : "memory");
            uint64_t pol_w;
            if (HINT & 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_w));
            else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(pol_w));
            const uint8_t* wsrc = wp + ((size_t)blockIdx.x * (k / 128) + (size_t)s0 * KC) * W_BYTES;
            for (int s = 0; s < nst; s++) {
                const int buf = s % STAGES;
                if (s >= STAGES) mbar_wait(&empty[buf], ((s / STAGES) - 1) & 1);
                mbar_expect_tx(&full[buf], STAGE);
                uint8_t* st = ring + buf * STAGE;
                const uint8_t* src = wsrc + (size_t)s * W_STAGE;
#pragma unroll
                for (int c = 0; c < 2 * KC; c++) bulk_g2s(st + c * W_BOX, src + c * W_BOX, W_BOX, &full[buf], pol_w);
                const int k0 = (s0 + s) * KS;
#pragma unroll
                for (int c = 0; c < 2 * KC; c++) tma_2d(st + W_STAGE + c * X_BOX, &xmap, &full[buf], k0 + 64 * c, 0);
            }
        }
        __syncwarp();
    } else {
        for (int s = kg; s < nst; s += KG) {
            const int buf = s % STAGES;
            mbar_wait(&full[buf], (s / STAGES) & 1);
            __syncwarp();
            const uint8_t* st = ring + buf * STAGE;
            fence_regs<NACC>(acc);
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
            for (int j = 0; j < 8 * KC; j++) {
                const int c = j >> 3, h = (j >> 2) & 1, q = j & 3;
                const uint64_t da = desc_sw128(st + c * W_BYTES + h * W_BOX + rt * 8192 + q * 32);
                const uint64_t db = desc_sw128(st + W_STAGE + (2 * c + h) * X_BOX + q * 32);
                wgmma<N>(acc, da, db);
            }
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            fence_regs<NACC>(acc);
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty[buf]);
        }
    }
    const int t = tid & 127;
    // Consumers only: after bar 1 every warpgroup has left the ring, which then holds the BF16 tile.
    if (warp < C * 4 && (KG > 1 || RT > 1)) {
        if (kg > 0) {
#pragma unroll
            for (int q = 0; q < NACC / 4; q++)
                fold[(((kg - 1) * RT + rt) * (NACC / 4) + q) * 128 + t] =
                    make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]);
        }
        asm volatile("bar.sync 1, %0;\n" :: "n"(C * 128) : "memory");
    }
    if (PUSH) asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (warp >= C * 4 || kg > 0) return;
#pragma unroll
    for (int g = 0; g < KG - 1; g++)
#pragma unroll
        for (int q = 0; q < NACC / 4; q++) {
            const float4 v = fold[((g * RT + rt) * (NACC / 4) + q) * 128 + t];
            acc[4 * q] += v.x; acc[4 * q + 1] += v.y; acc[4 * q + 2] += v.z; acc[4 * q + 3] += v.w;
        }
    if (PUSH) {
        if (rank > 0) {
            uint32_t rbase, rbar;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(rbase) : "r"(saddr(recv)));
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(rbar) : "r"(saddr(&recvbar)));
            const uint32_t dst = rbase + (((rank - 1) * RT + rt) * (NACC / 4) * 128 + t) * 16;
#pragma unroll
            for (int q = 0; q < NACC / 4; q++)
                asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                             :: "r"(dst + q * 128 * 16), "f"(acc[4 * q]), "f"(acc[4 * q + 1]), "f"(acc[4 * q + 2]),
                                "f"(acc[4 * q + 3]), "r"(rbar) : "memory");
            return;
        }
        asm volatile(
            "{\n.reg .pred p;\nWAIT_%=:\n"
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
            "@!p bra WAIT_%=;\n}\n" :: "r"(saddr(&recvbar)) : "memory");
#pragma unroll
        for (int b = 0; b < S - 1; b++)
#pragma unroll
            for (int q = 0; q < NACC / 4; q++) {
                const float4 v = recv[((b * RT + rt) * (NACC / 4) + q) * 128 + t];
                acc[4 * q] += v.x; acc[4 * q + 1] += v.y; acc[4 * q + 2] += v.z; acc[4 * q + 3] += v.w;
            }
    }
    // acc[4j + 2i + c] -> row 16 * (warp % 4) + lane / 4 + 8i of row tile rt, token 8j + 2 * (lane % 4) + c.
    constexpr int TP = ROWS + 8;
    __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(ring);
    const int r0 = rt * 64 + (warp & 3) * 16 + (lane >> 2);
#pragma unroll
    for (int j = 0; j < N / 8; j++)
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int c = 0; c < 2; c++)
                tile[(8 * j + 2 * (lane & 3) + c) * TP + r0 + 8 * i] = __float2bfloat16_rn(acc[4 * j + 2 * i + c]);
    asm volatile("bar.sync 2, %0;\n" :: "n"(RT * 128) : "memory");
    constexpr int VPR = ROWS / 8;
    for (int idx = (tid >> 7) * 128 + t; idx < m * VPR; idx += RT * 128) {
        const int tok = idx / VPR, v = idx % VPR;
        *reinterpret_cast<uint4*>(out + (size_t)tok * n + n_block + v * 8) = *reinterpret_cast<const uint4*>(tile + tok * TP + v * 8);
    }
}

template <int RT, int C, int STAGES, int N, int MINB, int HINT, int S, int KS, int UNEVEN>
void wgp_launch(const void* wp, const CUtensorMap& xmap, void* out, int m, int n, int k, cudaStream_t stream,
                int* clusters) {
    constexpr int SMEM = Wgp<RT, C, STAGES, N, MINB, HINT, S, KS, UNEVEN>::SMEM;
    auto kern = wgp_gemm_kernel<RT, C, STAGES, N, MINB, HINT, S, KS, UNEVEN>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        configured = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / (64 * RT), S, 1);
    cfg.blockDim = dim3((C * 4 + 1) * 32, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = S;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = S > 1 ? 1 : 0;
    if (clusters) {
        cudaOccupancyMaxActiveClusters(clusters, kern, &cfg);
        return;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wp, xmap, (__nv_bfloat16*)out, m, n, k);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("wgp_gemm launch failed: ") + cudaGetErrorString(err));
    }
}
"""

WG_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cstring>

template <int RT, int C, int STAGES, int N, int MINB, int HINT, int S, int KS, int UNEVEN>
void wgp_launch(const void* wp, const CUtensorMap& xmap, void* out, int m, int n, int k, cudaStream_t stream, int* clusters);
#define WGP_CASE(ID, RT, C, STAGES, N, MINB, HINT, S, KS, UNEVEN) \
    case ID: xmap = encode_map(x.data_ptr(), k, m, N); \
             wgp_launch<RT, C, STAGES, N, MINB, HINT, S, KS, UNEVEN>(wp.data_ptr(), xmap, out.data_ptr(), m, n, k, stream, cl); break;

// A 2D BF16 map over [outer, inner] (inner contiguous), 64 x box_outer boxes, 128-byte swizzle.
// Rows past outer are zero-filled by TMA.
static CUtensorMap encode_map(const void* ptr, uint64_t inner, uint64_t outer, uint32_t box_outer) {
    static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
    if (!encode) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
        TORCH_CHECK(encode && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
    }
    CUtensorMap map;
    cuuint64_t dims[2] = {inner, outer};
    cuuint64_t strides[1] = {inner * 2};
    cuuint32_t box[2] = {64, box_outer};
    cuuint32_t es[2] = {1, 1};
    CUresult r = encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
    return map;
}

int64_t wgp_gemm(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t config_id, int64_t query) {
    const int m = x.size(0), k = x.size(1), n = out.size(1);
    CUtensorMap xmap;
    int clusters = 0;
    int* cl = query ? &clusters : nullptr;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (config_id) {
        WGP_INSTANTIATIONS
        default: TORCH_CHECK(false, "unknown wgp config id ", config_id);
    }
    return clusters;
}
"""


def wg_repack(w, rows):
    """[n, k] -> [n / rows, k / 128, 2, rows, 64]: each (row tile, 128-k chunk) is one contiguous
    stage of two 64-k boxes, each row's eight 16-byte chunks stored at chunk ^ (row % 8), the
    image a 128-byte-swizzled TMA box leaves in shared memory."""
    n, k = w.shape
    t = w.reshape(n // rows, rows, k // 64, 8, 8)
    r = torch.arange(rows, device=w.device) % 8
    src = torch.arange(8, device=w.device)[None, :] ^ r[:, None]
    t = torch.gather(t, 3, src[None, :, None, :, None].expand(t.shape))
    return t.reshape(n // rows, rows, k // 128, 2, 64).permute(0, 2, 3, 1, 4).contiguous()



# Skinny GEMM for m <= 32, out[m, n] = x[m, k] @ W[n, k]^T, on BF16 weights or on a lossless 12-bit form of them.
#
# The 12-bit format (each weight keeps its low byte, that is its exponent LSB and 7 mantissa bits, plus a sign and a
# 3-bit index into a per-matrix window of 8 consecutive values of its top 7 exponent bits, with an exact per-row-block
# FP32 exception list for weights outside the window) and the idea of applying the exceptions in one concurrent warp
# per CTA come from the published muse_bf16_proj write-up (thethings.ai/p/okc/muse-bf16-proj-guide, chapters 7 and 8).
# The format class is prior art: DFloat11 (NeurIPS 2025) entropy-codes the BF16 exponent; ZipServ (arXiv 2603.17435)
# decodes a fixed-length format into tensor-core registers; NyoomFloat12 (OpenReview 2026) and Split12 store 12-bit
# lossless weights with an exponent code and an escape stream; Turbo-Lossless covers fused lossless decode; a vLLM RFC
# of 2026-10-26 proposes a 4-bit per-tensor exponent index with CSR exceptions.
ZFMT_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_x(const bf16* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
template <int J>
__device__ __forceinline__ uint32_t word(const uint4& v) {
  if constexpr (J == 0) return v.x;
  else if constexpr (J == 1) return v.y;
  else if constexpr (J == 2) return v.z;
  else return v.w;
}


// Eight weights from their low bytes (lo0: weights 0..3, lo1: 4..7) and their code word q, whose byte i holds weight
// i's sign at bit 7 and window code at bits 0..2 and weight i + 4's sign at bit 3 and code at bits 4..6. The result
// is the eight BF16 values in order, two per word. High byte = sign << 7 | (base + code), with no carry out of a
// byte because base + code <= 127.
__device__ __forceinline__ uint4 z12_decode8(uint32_t lo0, uint32_t lo1, uint32_t q, uint32_t base4) {
  const uint32_t hi0 = (q & 0x87878787u) + base4;
  const uint32_t hi1 = ((q >> 4) & 0x07070707u) + ((q & 0x08080808u) << 4) + base4;
  return make_uint4(__byte_perm(lo0, hi0, 0x5140), __byte_perm(lo0, hi0, 0x7362), __byte_perm(lo1, hi1, 0x5140),
                    __byte_perm(lo1, hi1, 0x7362));
}

// Decodes one tile record of pack_z12_tiles (R rows x 64 k: R * 64 low bytes, row-major, then R * 8 code words, one
// per 8 consecutive k) into a 128-byte-swizzled K-major BF16 tile, row r's 16-byte chunk j at r * 128 + (j ^ r % 8)
// * 16, the layout a 128B-swizzle TMA box or wgmma descriptor expects. Threads tid = 0 .. NT - 1 of the caller share
// the R * 8 chunks. Exception positions come out as the window's smallest value; the caller then synchronises the
// decoding threads, writes each exception with z12_patch_smem, and fences the generic writes against the async proxy
// before releasing the tile.
template <int R, int NT>
__device__ __forceinline__ void z12_tile_to_smem(const uint8_t* rec, uint8_t* dst, uint32_t base4, int tid) {
  static_assert(R * 8 % NT == 0, "every thread decodes the same number of chunks");
#pragma unroll
  for (int i = 0; i < R * 8 / NT; i++) {
    const int c = i * NT + tid, r = c >> 3, j = c & 7;
    const uint2 lo = *reinterpret_cast<const uint2*>(rec + c * 8);
    const uint32_t q = *reinterpret_cast<const uint32_t*>(rec + R * 64 + c * 4);
    *reinterpret_cast<uint4*>(dst + r * 128 + ((j ^ (r & 7)) << 4)) = z12_decode8(lo.x, lo.y, q, base4);
  }
}

// Writes one exception entry of pack_z12_tiles (row << 22 | k << 16 | true BF16 bits, k within the 64-k box) into the
// swizzled tile z12_tile_to_smem decoded.
__device__ __forceinline__ void z12_patch_smem(uint8_t* dst, int ex) {
  const int r = ex >> 22, k = (ex >> 16) & 63;
  *reinterpret_cast<uint16_t*>(dst + r * 128 + (((k >> 3) ^ (r & 7)) << 4) + (k & 7) * 2) = (uint16_t)(ex & 0xFFFF);
}

// A record holds one lane's weights for one 64-k group: rows g and g + 8 at k = 8t .. 8t + 7 and 32 + 8t .. 32 + 8t + 7.
// frag<J> returns the A fragment of mma step J: {row g, ka and ka + 1}, {row g + 8, same}, {row g, kb and kb + 1},
// {row g + 8, same} with ka = 8t + 2J and kb = ka + 32.
struct Bf16Record {
  static constexpr int CHUNKS = 4;  // chunk J is fragment J
  static constexpr bool EXC = false;
  template <int J>
  __device__ static __forceinline__ uint4 frag(const uint4 (&r)[CHUNKS], uint32_t) { return r[J]; }
};
struct Z12Record {
  static constexpr int CHUNKS = 3;
  static constexpr bool EXC = true;
  // Rows g and g + 8 are z12_decode8's weights 0..3 and 4..7; the fragment interleaves them.
  template <int J>
  __device__ static __forceinline__ uint4 frag(const uint4 (&r)[CHUNKS], uint32_t base4) {
    const uint4 d = z12_decode8(word<J>(r[0]), word<J>(r[1]), word<J>(r[2]), base4);
    return make_uint4(d.x, d.z, d.y, d.w);
  }
};

// x is cold in HBM at entry and every CTA reads all of it at about the same K positions, so the CTAs first spread
// an L2 prefetch of the whole of x between them, one 128-byte line per thread.
__device__ __forceinline__ void prefetch_x(const bf16* x, int M, int K) {
  const size_t lines = ((size_t)M * K * 2 + 127) / 128;
  const size_t cta = (size_t)blockIdx.y * gridDim.x + blockIdx.x, ctas = (size_t)gridDim.x * gridDim.y;
  for (size_t l = cta * blockDim.x + threadIdx.x; l < lines; l += ctas * blockDim.x)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(x) + l * 128));
}

// The exception warp's work for row block rb: adds esc's corrections with k in [klo, khi) into ecorr[row][token].
// Lane (r, p) owns row r of the block: at m = 1 the two lanes of a row split its entries by parity, otherwise lane p
// covers tokens p, p + 2, ...; each lane sums in registers in a fixed order, so no atomics.
template <int NB>
__device__ __forceinline__ void apply_exceptions(const bf16* __restrict__ x, const int2* __restrict__ esc,
                                                 const int* __restrict__ eoff, int rb, int klo, int khi, int M, int K,
                                                 float (*ecorr)[NB * 8 + 1], int2* eslot) {
  constexpr int TPL = NB * 4, EB = 16 / TPL;  // tokens per lane; entries per batch, so 16 x loads per lane in flight
  const int lane = threadIdx.x & 31;
  const int r = lane % 16, p = lane / 16;
  const bool solo = M == 1;
  float ea[TPL];
#pragma unroll
  for (int q = 0; q < TPL; q++) ea[q] = 0.f;
  const int e1 = eoff[rb + 1];
  const unsigned below = (1u << lane) - 1;
  // 256 entries per chunk, sorted by row then k: one coalesced batch of eight loads per lane, compacted into
  // shared memory to those in this CTA's K range.
  for (int c0 = eoff[rb]; c0 < e1; c0 += 256) {
    int2 v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int idx = c0 + 32 * j + lane;
      v[j] = idx < e1 ? __ldg(esc + idx) : make_int2(0, 0);
    }
    int ne = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int k = v[j].x & 0xFFFF;
      const bool keep = c0 + 32 * j + lane < e1 && k >= klo && k < khi;
      const unsigned mask = __ballot_sync(0xffffffffu, keep);
      if (keep) eslot[ne + __popc(mask & below)] = v[j];
      ne += __popc(mask);
    }
    __syncwarp();
    int s0 = 0, s1 = ne;
    for (int a = 0, b = ne; a < b;) { const int mid = (a + b) >> 1; if ((eslot[mid].x >> 16) < r) a = mid + 1; else b = mid; s0 = a; }
    for (int a = s0, b = ne; a < b;) { const int mid = (a + b) >> 1; if ((eslot[mid].x >> 16) <= r) a = mid + 1; else b = mid; s1 = a; }
    const int step = solo ? 2 * EB : EB;
    for (int e = s0 + (solo ? p * EB : 0); e < s1; e += step) {
      float xv[EB][TPL];
#pragma unroll
      for (int j = 0; j < EB; j++) {
        const int k = eslot[min(e + j, s1 - 1)].x & 0xFFFF;
#pragma unroll
        for (int q = 0; q < TPL; q++) {
          const int tok = solo ? 0 : p + 2 * q;
          const bool ok = e + j < s1 && (solo ? q == 0 : tok < M);
          xv[j][q] = ok ? __bfloat162float(x[(size_t)tok * K + k]) : 0.f;
        }
      }
#pragma unroll
      for (int j = 0; j < EB; j++) {
        const float d = e + j < s1 ? __int_as_float(eslot[e + j].y) : 0.f;
#pragma unroll
        for (int q = 0; q < TPL; q++) ea[q] += d * xv[j][q];
      }
    }
    __syncwarp();
  }
  if (solo) ea[0] += __shfl_xor_sync(0xffffffffu, ea[0], 16);
#pragma unroll
  for (int q = 0; q < TPL; q++) ecorr[r][p + 2 * q] = ea[q];
}

// NW streaming warps (plus one exception warp for Z12Record); RB row blocks per CTA; STAGES records in flight per
// warp, as batches (SCHED 0), a rotating ring (1) or two alternating batches (2); NB blocks of 8 tokens; OCC is the minimum resident CTAs per SM for
// the register allocator (0: no hint); XRING also loads x with the records. S > 1 splits K across CTAs: each adds its tile into acc (FP32, kept zero between calls) and the
// last CTA of a row group converts, stores and re-zeroes.
template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED>
__global__ void __launch_bounds__((NW + (Rec::EXC ? 1 : 0)) * 32, OCC)
stream_gemv(const bf16* __restrict__ x, const uint4* __restrict__ w, const int2* __restrict__ esc,
            const int* __restrict__ eoff, bf16* __restrict__ out, float* __restrict__ acc, int* __restrict__ ticket,
            int M, int N, int K, int S, uint32_t base4, bool pdl) {
  static_assert(NW % RB == 0, "row blocks must split the warps evenly");
  constexpr int NKQ = NW / RB, SLOTS = RB * NB * 32, THREADS = (NW + (Rec::EXC ? 1 : 0)) * 32;
  constexpr int PER = (SLOTS + THREADS - 1) / THREADS, TW = 16 * RB;
  __shared__ __align__(16) float4 part[NKQ * SLOTS];
  __shared__ float ecorr[Rec::EXC ? RB : 1][16][NB * 8 + 1];
  __shared__ int2 eslot[Rec::EXC ? 256 : 1];
  __shared__ int last;
  prefetch_x(x, M, K);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int rg = blockIdx.x, sidx = blockIdx.y;
  const int KG = K / 64, KGC = KG / S, KGW = KGC / NKQ;

  bool exc_warp = false;
  if constexpr (Rec::EXC) exc_warp = warp == NW;
  if (exc_warp) {
    PDL_WAIT();
    PDL_TRIGGER();
    PDL_PIN(x);
    if constexpr (Rec::EXC)
      for (int b = 0; b < RB; b++)
        apply_exceptions<NB>(x, esc, eoff, rg * RB + b, sidx * KGC * 64, (sidx + 1) * KGC * 64, M, K, ecorr[b], eslot);
  } else {
    const int rbl = warp % RB, kq = warp / RB;
    const int g0 = sidx * KGC + kq * KGW;
    const uint4* wp = w + ((size_t)(rg * RB + rbl) * KG + g0) * (Rec::CHUNKS * 32) + lane;
    if (OKC_PDL && pdl) {
      // The first STAGES groups' weight records head for L2 before the wait for the producer of x.
      for (int s = 0; s < STAGES && s < KGW; s++)
        for (int ch = 0; ch < Rec::CHUNKS; ch++)
          asm volatile("prefetch.global.L2 [%0];" :: "l"(wp + ((size_t)s * Rec::CHUNKS + ch) * 32));
    }
    PDL_WAIT();
    PDL_TRIGGER();
    PDL_PIN(x);
    const bf16* xb = x + g0 * 64 + 8 * t;
    int xrow[NB];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) xrow[nb] = min(nb * 8 + g, M - 1) * K;
    float c[NB][4];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) c[nb][0] = c[nb][1] = c[nb][2] = c[nb][3] = 0.f;
    constexpr int SLOTS_W = SCHED == 2 ? 2 * STAGES : STAGES;
    uint4 ring[SLOTS_W][Rec::CHUNKS];
    uint4 xring[XRING ? SLOTS_W : 1][NB][2];
    auto fetch = [&](int s, int gi) {
#pragma unroll
      for (int ch = 0; ch < Rec::CHUNKS; ch++) ring[s][ch] = ldg_stream(wp + ((size_t)gi * Rec::CHUNKS + ch) * 32);
      if constexpr (XRING) {
#pragma unroll
        for (int nb = 0; nb < NB; nb++) {
          xring[s][nb][0] = ldg_x(xb + xrow[nb] + gi * 64);
          xring[s][nb][1] = ldg_x(xb + xrow[nb] + gi * 64 + 32);
        }
      }
    };
    auto consume = [&](int s, int gi, bool refill) {
      uint4 xv[NB][2];
#pragma unroll
      for (int nb = 0; nb < NB; nb++) {
        if constexpr (XRING) {
          xv[nb][0] = xring[s][nb][0];
          xv[nb][1] = xring[s][nb][1];
        } else {
          xv[nb][0] = ldg_x(xb + xrow[nb] + gi * 64);
          xv[nb][1] = ldg_x(xb + xrow[nb] + gi * 64 + 32);
        }
      }
      const uint4 f[4] = {Rec::template frag<0>(ring[s], base4), Rec::template frag<1>(ring[s], base4),
                          Rec::template frag<2>(ring[s], base4), Rec::template frag<3>(ring[s], base4)};
      if (refill && gi + STAGES < KGW) fetch(s, gi + STAGES);
#pragma unroll
      for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[0], xv[nb][0].x, xv[nb][1].x);
#pragma unroll
      for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[1], xv[nb][0].y, xv[nb][1].y);
#pragma unroll
      for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[2], xv[nb][0].z, xv[nb][1].z);
#pragma unroll
      for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[3], xv[nb][0].w, xv[nb][1].w);
    };
    if constexpr (SCHED == 1) {
      // Slot s holds group i0 + s; it is refilled with group i0 + s + STAGES as soon as it is decoded.
#pragma unroll
      for (int s = 0; s < STAGES; s++)
        if (s < KGW) fetch(s, s);
      for (int i0 = 0; i0 < KGW; i0 += STAGES)
#pragma unroll
        for (int s = 0; s < STAGES; s++) consume(s, i0 + s, true);
    } else if constexpr (SCHED == 2) {
      // Batches A (slots 0 .. STAGES - 1) and B (slots STAGES ..) alternate: each is refilled right after it is
      // consumed, so the other batch's loads are in flight during the decode and the MMAs.
#pragma unroll
      for (int s = 0; s < STAGES; s++) fetch(s, s);
      for (int i0 = 0; i0 < KGW; i0 += 2 * STAGES) {
#pragma unroll
        for (int s = 0; s < STAGES; s++)
          if (i0 + STAGES + s < KGW) fetch(STAGES + s, i0 + STAGES + s);
#pragma unroll
        for (int s = 0; s < STAGES; s++) consume(s, i0 + s, false);
#pragma unroll
        for (int s = 0; s < STAGES; s++)
          if (i0 + 2 * STAGES + s < KGW) fetch(s, i0 + 2 * STAGES + s);
#pragma unroll
        for (int s = 0; s < STAGES; s++)
          if (i0 + STAGES + s < KGW) consume(STAGES + s, i0 + STAGES + s, false);
      }
    } else {
      // STAGES groups are loaded together, then consumed.
      for (int i0 = 0; i0 < KGW; i0 += STAGES) {
#pragma unroll
        for (int s = 0; s < STAGES; s++) fetch(s, i0 + s);
#pragma unroll
        for (int s = 0; s < STAGES; s++) consume(s, i0 + s, false);
      }
    }
#pragma unroll
    for (int nb = 0; nb < NB; nb++)
      part[kq * SLOTS + (rbl * NB + nb) * 32 + lane] = make_float4(c[nb][0], c[nb][1], c[nb][2], c[nb][3]);
  }
  __syncthreads();

  // Slot sl = (rbl, nb, l) is the C fragment of lane l: rows 16 (rg RB + rbl) + l / 4 (+ 8), tokens nb * 8 + 2 (l % 4)
  // (+ 1). S == 1 stores BF16 directly; S > 1 adds into acc, and the row group's last CTA converts and re-zeroes.
  float4 v[PER];
#pragma unroll
  for (int p = 0; p < PER; p++) {
    const int sl = tid + p * THREADS;
    v[p] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (sl < SLOTS) {
#pragma unroll
      for (int q = 0; q < NKQ; q++) {
        const float4 u = part[q * SLOTS + sl];
        v[p].x += u.x; v[p].y += u.y; v[p].z += u.z; v[p].w += u.w;
      }
      if constexpr (Rec::EXC) {
        const int b = sl / (NB * 32), tok = (sl / 32) % NB * 8 + 2 * (sl & 3), r = (sl & 31) >> 2;
        v[p].x += ecorr[b][r][tok];
        v[p].y += ecorr[b][r][tok + 1];
        v[p].z += ecorr[b][r + 8][tok];
        v[p].w += ecorr[b][r + 8][tok + 1];
      }
    }
  }
  const size_t n0 = (size_t)rg * TW;
  if (S == 1) {
#pragma unroll
    for (int p = 0; p < PER; p++) {
      const int sl = tid + p * THREADS;
      const int tok = (sl / 32) % NB * 8 + 2 * (sl & 3), row = sl / (NB * 32) * 16 + ((sl & 31) >> 2);
      if (sl >= SLOTS) continue;
      bf16* o = out + (size_t)tok * N + n0 + row;
      if (tok < M) { o[0] = __float2bfloat16_rn(v[p].x); o[8] = __float2bfloat16_rn(v[p].z); }
      if (tok + 1 < M) { o[N] = __float2bfloat16_rn(v[p].y); o[N + 8] = __float2bfloat16_rn(v[p].w); }
    }
    return;
  }
#pragma unroll
  for (int p = 0; p < PER; p++) {
    const int sl = tid + p * THREADS;
    const int tok = (sl / 32) % NB * 8 + 2 * (sl & 3), row = sl / (NB * 32) * 16 + ((sl & 31) >> 2);
    if (sl >= SLOTS) continue;
    float* a = acc + (size_t)tok * N + n0 + row;
    if (tok < M) { atomicAdd(a, v[p].x); atomicAdd(a + 8, v[p].z); }
    if (tok + 1 < M) { atomicAdd(a + N, v[p].y); atomicAdd(a + N + 8, v[p].w); }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(ticket + rg, 1) == S - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int i = tid; i < M * TW / 2; i += THREADS) {
    const int tok = i / (TW / 2), pr = i % (TW / 2);
    float2* a = reinterpret_cast<float2*>(acc + (size_t)tok * N + n0) + pr;
    const float2 sum = __ldcg(a);
    reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + n0)[pr] = __floats2bfloat162_rn(sum.x, sum.y);
    __stcg(a, make_float2(0.f, 0.f));
  }
  if (tid == 0) ticket[rg] = 0;
}

template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED>
void launch(const void* x, const void* w, const void* esc, const int* eoff, void* out, float* acc, int* ticket,
            int M, int N, int K, int S, uint32_t base4, bool pdl, cudaStream_t st) {
  if (M > NB * 8) throw std::runtime_error("stream_gemv: m exceeds this variant's token blocks");
  if (N % (16 * RB) || K % 64 || (K / 64) % (S * (NW / RB) * STAGES))
    throw std::runtime_error("stream_gemv: shape does not divide into this variant's blocks");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / (16 * RB), S, 1);
  cfg.blockDim = dim3((NW + (Rec::EXC ? 1 : 0)) * 32, 1, 1);
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  add_pdl(cfg, attr, pdl);
  const cudaError_t err = cudaLaunchKernelEx(&cfg, stream_gemv<Rec, NW, STAGES, NB, OCC, RB, XRING, SCHED>,
      (const bf16*)x, (const uint4*)w, (const int2*)esc, eoff, (bf16*)out, acc, ticket, M, N, K, S, base4, pdl);
  if (err != cudaSuccess) throw std::runtime_error(std::string("stream_gemv launch failed: ") + cudaGetErrorString(err));
}
template <int J, class Rec, int NB>
__device__ __forceinline__ void ksplit_fragment(float (&accum)[NB][4],
 const uint4 (&record)[Rec::CHUNKS], const uint4 (&xv)[NB][2], uint32_t base4) {
  const uint4 f=Rec::template frag<J>(record,base4);
#pragma unroll
  for(int nb=0;nb<NB;nb++) {
    float* c=accum[nb];
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(f.x), "r"(f.y), "r"(f.z), "r"(f.w), "r"(word<J>(xv[nb][0])), "r"(word<J>(xv[nb][1])));
  }
}

// Technique: NVIDIA CUDA Programming Guide, Thread Block Clusters and distributed shared memory.
template <class Rec, int NW, int NB, int CL, int ST, int OCC>
__global__ void __launch_bounds__((NW + (Rec::EXC ? 1 : 0))*32, OCC)
ksplit_kernel(const bf16* __restrict__ x, const uint4* __restrict__ w, const int2* __restrict__ esc,
 const int* __restrict__ eoff, bf16* __restrict__ out, int M, int N, int K, uint32_t base4) {
  constexpr int NT = (NW + (Rec::EXC ? 1 : 0))*32, LS=NB*32, SLOTS=CL*LS;
  __shared__ __align__(16) float4 partial[NW*SLOTS];
  extern __shared__ __align__(16) float4 received[];
  __shared__ float ecorr[16][NB*8+1];
  __shared__ int2 eslot[Rec::EXC ? 256 : 1];
  const int tid=threadIdx.x, warp=tid/32, lane=tid%32, g=lane/4, t=lane%4;
  const int rank=blockIdx.y, rowgroup=blockIdx.x*CL;
  const int KG=K/64, slice=KG/CL, count=slice/NW;
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if constexpr(Rec::EXC) {
    if(warp==NW)
      apply_exceptions<NB>(x,esc,eoff,rowgroup+rank,0,K,M,K,ecorr,eslot);
  }
  if(warp<NW) {
    const int start=rank*slice+warp*count;
    float accum[CL][NB][4] = {};
    static_assert(CL==2 && ST==1);
    const uint4* wa=w+((size_t)rowgroup*KG+start)*Rec::CHUNKS*32+lane;
    uint4 record_a[Rec::CHUNKS], record_b[Rec::CHUNKS];
#pragma unroll
    for(int ch=0;ch<Rec::CHUNKS;ch++) record_a[ch]=ldg_stream(wa+ch*32);
    for(int gi=0;gi<count;gi++) {
      uint4 xv[NB][2];
#pragma unroll
      for(int nb=0;nb<NB;nb++) {
        const bf16* xp=x+(size_t)min(nb*8+g,M-1)*K+(start+gi)*64+8*t;
        xv[nb][0]=ldg_x(xp);xv[nb][1]=ldg_x(xp+32);
      }
      const uint4* wb=wa+((size_t)KG+gi)*Rec::CHUNKS*32;
#pragma unroll
      for(int ch=0;ch<Rec::CHUNKS;ch++) record_b[ch]=ldg_stream(wb+ch*32);
      ksplit_fragment<0,Rec,NB>(accum[0],record_a,xv,base4);
      ksplit_fragment<1,Rec,NB>(accum[0],record_a,xv,base4);
      ksplit_fragment<2,Rec,NB>(accum[0],record_a,xv,base4);
      ksplit_fragment<3,Rec,NB>(accum[0],record_a,xv,base4);
      if(gi+1<count) {
        const uint4* next=wa+(gi+1)*Rec::CHUNKS*32;
#pragma unroll
        for(int ch=0;ch<Rec::CHUNKS;ch++) record_a[ch]=ldg_stream(next+ch*32);
      }
      ksplit_fragment<0,Rec,NB>(accum[1],record_b,xv,base4);
      ksplit_fragment<1,Rec,NB>(accum[1],record_b,xv,base4);
      ksplit_fragment<2,Rec,NB>(accum[1],record_b,xv,base4);
      ksplit_fragment<3,Rec,NB>(accum[1],record_b,xv,base4);
    }
#pragma unroll
    for(int rb=0;rb<CL;rb++)
#pragma unroll
      for(int nb=0;nb<NB;nb++)
        partial[warp*SLOTS+rb*LS+nb*32+lane]=make_float4(accum[rb][nb][0],accum[rb][nb][1],accum[rb][nb][2],accum[rb][nb][3]);
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  for(int sl=tid;sl<SLOTS;sl+=NT) {
    float4 sum=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
    for(int q=0;q<NW;q++) {
      const float4 v=partial[q*SLOTS+sl];
      sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
    }
    const int rb=sl/LS, ll=sl%LS;
    uint32_t addr,local=(uint32_t)__cvta_generic_to_shared(received+rank*LS+ll);
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(addr) : "r"(local), "r"(rb));
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(addr),"f"(sum.x),"f"(sum.y),"f"(sum.z),"f"(sum.w) : "memory");
  }
  asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
  for(int sl=tid;sl<LS;sl+=NT) {
    float4 sum=received[sl];
#pragma unroll
    for(int r=1;r<CL;r++) {
      const float4 v=received[r*LS+sl];
      sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
    }
    const int tok=(sl/32)*8+2*(sl&3), r=(sl&31)/4;
    if constexpr(Rec::EXC) {
      sum.x+=ecorr[r][tok];sum.y+=ecorr[r][tok+1];
      sum.z+=ecorr[r+8][tok];sum.w+=ecorr[r+8][tok+1];
    }
    const int row=(rowgroup+rank)*16+r;
    if(tok<M) {out[(size_t)tok*N+row]=__float2bfloat16_rn(sum.x);out[(size_t)tok*N+row+8]=__float2bfloat16_rn(sum.z);}
    if(tok+1<M) {out[(size_t)(tok+1)*N+row]=__float2bfloat16_rn(sum.y);out[(size_t)(tok+1)*N+row+8]=__float2bfloat16_rn(sum.w);}
  }
}
template <class Rec, int NW, int NB, int CL, int ST, int OCC>
void ksplit_launch(const void* x,const void* w,const void* esc,const int* eoff,void* out,
 int M,int N,int K,uint32_t base4,cudaStream_t stream) {
  if(M>NB*8 || N%(16*CL) || K%(64*CL*NW*ST)) throw std::runtime_error("invalid ksplit shape");
  auto fn=ksplit_kernel<Rec,NW,NB,CL,ST,OCC>;
  constexpr int dynamic=CL*NB*32*sizeof(float4);
  static bool configured=false;
  if(!configured) {
    auto err=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,dynamic);
    if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
    configured=true;
  }
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(N/(16*CL),CL,1);
  cfg.dynamicSmemBytes=dynamic;
  cfg.blockDim=dim3((NW+(Rec::EXC?1:0))*32,1,1);cfg.stream=stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim={1,CL,1};cfg.attrs=attr;cfg.numAttrs=1;
  auto err=cudaLaunchKernelEx(&cfg,ksplit_kernel<Rec,NW,NB,CL,ST,OCC>,(const bf16*)x,(const uint4*)w,
    (const int2*)esc,eoff,(bf16*)out,M,N,K,base4);
  if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
}
__device__ __forceinline__ uint2 ksplit2_loadhalf(const uint4* p, int half) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x),"=r"(v.y) : "l"(reinterpret_cast<const uint2*>(p)+half));
  return v;
}
template <int J, int NB>
__device__ __forceinline__ void ksplit2_half(float (&accum)[NB][4],
 const uint2 (&r)[3], const uint4 (&xv)[NB][2], uint32_t base4) {
  const uint4 d=z12_decode8(J%2?r[0].y:r[0].x,J%2?r[1].y:r[1].x,J%2?r[2].y:r[2].x,base4);
  const uint4 f=make_uint4(d.x,d.z,d.y,d.w);
#pragma unroll
  for(int nb=0;nb<NB;nb++) {
    float* c=accum[nb];
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(f.x), "r"(f.y), "r"(f.z), "r"(f.w), "r"(word<J>(xv[nb][0])), "r"(word<J>(xv[nb][1])));
  }
}

// Technique: per-row sparse corrections, https://thethings.ai/p/okc/muse-bf16-proj-guide; independent CSR implementation.
template <int NB>
__device__ __forceinline__ void ksplit2_rows(const bf16* __restrict__ x, const int2* __restrict__ esc,
 const int* __restrict__ off, int rb, int M, int K, float (*ecorr)[NB*8+1]) {
  constexpr int TPL=NB*4, EB=16/TPL;
  const int lane=threadIdx.x&31,r=lane&15,p=lane>>4;
  const int begin=__ldg(off+rb*16+r),end=__ldg(off+rb*16+r+1);
  float ea[TPL]={};
  for(int e=begin;e<end;e+=EB) {
    int2 v[EB];
#pragma unroll
    for(int j=0;j<EB;j++) v[j]=__ldg(esc+min(e+j,end-1));
    float xv[EB][TPL];
#pragma unroll
    for(int j=0;j<EB;j++)
#pragma unroll
      for(int q=0;q<TPL;q++) {
        const int tok=p+2*q;
        xv[j][q]=(e+j<end && tok<M)?__bfloat162float(x[(size_t)tok*K+(v[j].x&65535)]):0.f;
      }
#pragma unroll
    for(int j=0;j<EB;j++)
#pragma unroll
      for(int q=0;q<TPL;q++) ea[q]+=__int_as_float(v[j].y)*xv[j][q];
  }
#pragma unroll
  for(int q=0;q<TPL;q++)ecorr[r][p+2*q]=ea[q];
}

// Technique: NVIDIA CUDA Programming Guide, Thread Block Clusters and distributed shared memory.
template <class Rec, int NW, int NB, int CL, int ST, int OCC, int RB>
__global__ void __launch_bounds__((NW + (Rec::EXC ? 1 : 0))*32, OCC)
ksplit2_kernel(const bf16* __restrict__ x, const uint4* __restrict__ w, const int2* __restrict__ esc,
 const int* __restrict__ eoff, bf16* __restrict__ out, int M, int N, int K, uint32_t base4) {
  constexpr int NT = (NW + (Rec::EXC ? 1 : 0))*32, LS=NB*32, SLOTS=RB*LS;
  __shared__ __align__(16) float4 partial[NW*SLOTS];
  extern __shared__ __align__(16) float4 received[];
  __shared__ float ecorr[16][NB*8+1];
  const int tid=threadIdx.x, warp=tid/32, lane=tid%32, g=lane/4, t=lane%4;
  const int rank=blockIdx.y, rowgroup=blockIdx.x*RB;
  const int KG=K/64, slice=KG/CL, count=((warp+1)*slice)/NW-(warp*slice)/NW;
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if constexpr(Rec::EXC) {
    if(warp==NW && rank<RB)
      ksplit2_rows<NB>(x,esc,eoff,rowgroup+rank,M,K,ecorr);
  }
  if(warp<NW) {
    const int start=rank*slice+(warp*slice)/NW;
    float accum[RB][NB][4] = {};
    static_assert(RB==2 && ST==1);
    const uint4* wa=w+((size_t)rowgroup*KG+start)*Rec::CHUNKS*32+lane;
    uint2 record_a[3],record_b[3];
#pragma unroll
    for(int ch=0;ch<3;ch++)record_a[ch]=ksplit2_loadhalf(wa+ch*32,0);
    for(int gi=0;gi<count;gi++) {
      uint4 xv[NB][2];
#pragma unroll
      for(int nb=0;nb<NB;nb++) {
        const bf16* xp=x+(size_t)min(nb*8+g,M-1)*K+(start+gi)*64+8*t;
        xv[nb][0]=ldg_x(xp);xv[nb][1]=ldg_x(xp+32);
      }
      const uint4* ca=wa+(size_t)gi*Rec::CHUNKS*32;
      const uint4* cb=ca+(size_t)KG*Rec::CHUNKS*32;
#pragma unroll
      for(int ch=0;ch<3;ch++)record_b[ch]=ksplit2_loadhalf(cb+ch*32,0);
      ksplit2_half<0,NB>(accum[0],record_a,xv,base4);
      ksplit2_half<1,NB>(accum[0],record_a,xv,base4);
#pragma unroll
      for(int ch=0;ch<3;ch++)record_a[ch]=ksplit2_loadhalf(ca+ch*32,1);
      ksplit2_half<0,NB>(accum[1],record_b,xv,base4);
      ksplit2_half<1,NB>(accum[1],record_b,xv,base4);
#pragma unroll
      for(int ch=0;ch<3;ch++)record_b[ch]=ksplit2_loadhalf(cb+ch*32,1);
      ksplit2_half<2,NB>(accum[0],record_a,xv,base4);
      ksplit2_half<3,NB>(accum[0],record_a,xv,base4);
      if(gi+1<count) {
#pragma unroll
        for(int ch=0;ch<3;ch++)record_a[ch]=ksplit2_loadhalf(ca+Rec::CHUNKS*32+ch*32,0);
      }
      ksplit2_half<2,NB>(accum[1],record_b,xv,base4);
      ksplit2_half<3,NB>(accum[1],record_b,xv,base4);
    }
#pragma unroll
    for(int rb=0;rb<RB;rb++)
#pragma unroll
      for(int nb=0;nb<NB;nb++)
        partial[warp*SLOTS+rb*LS+nb*32+lane]=make_float4(accum[rb][nb][0],accum[rb][nb][1],accum[rb][nb][2],accum[rb][nb][3]);
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  for(int sl=tid;sl<SLOTS;sl+=NT) {
    float4 sum=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
    for(int q=0;q<NW;q++) {
      const float4 v=partial[q*SLOTS+sl];
      sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
    }
    const int rb=sl/LS, ll=sl%LS;
    uint32_t addr,local=(uint32_t)__cvta_generic_to_shared(received+rank*LS+ll);
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(addr) : "r"(local), "r"(rb));
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(addr),"f"(sum.x),"f"(sum.y),"f"(sum.z),"f"(sum.w) : "memory");
  }
  asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
  for(int sl=tid;rank<RB && sl<LS;sl+=NT) {
    float4 sum=received[sl];
#pragma unroll
    for(int r=1;r<CL;r++) {
      const float4 v=received[r*LS+sl];
      sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
    }
    const int tok=(sl/32)*8+2*(sl&3), r=(sl&31)/4;
    if constexpr(Rec::EXC) {
      sum.x+=ecorr[r][tok];sum.y+=ecorr[r][tok+1];
      sum.z+=ecorr[r+8][tok];sum.w+=ecorr[r+8][tok+1];
    }
    const int row=(rowgroup+rank)*16+r;
    if(tok<M) {out[(size_t)tok*N+row]=__float2bfloat16_rn(sum.x);out[(size_t)tok*N+row+8]=__float2bfloat16_rn(sum.z);}
    if(tok+1<M) {out[(size_t)(tok+1)*N+row]=__float2bfloat16_rn(sum.y);out[(size_t)(tok+1)*N+row+8]=__float2bfloat16_rn(sum.w);}
  }
}
template <class Rec, int NW, int NB, int CL, int ST, int OCC, int RB>
void ksplit2_launch(const void* x,const void* w,const void* esc,const int* eoff,void* out,
 int M,int N,int K,uint32_t base4,cudaStream_t stream) {
  if(M>NB*8 || N%(16*RB) || K%(64*CL) || K/(64*CL)<NW) throw std::runtime_error("invalid ksplit shape");
  auto fn=ksplit2_kernel<Rec,NW,NB,CL,ST,OCC,RB>;
  constexpr int dynamic=CL*NB*32*sizeof(float4);
  static bool configured=false;
  if(!configured) {
    auto err=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,dynamic);
    if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
    configured=true;
  }
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(N/(16*RB),CL,1);
  cfg.dynamicSmemBytes=dynamic;
  cfg.blockDim=dim3((NW+(Rec::EXC?1:0))*32,1,1);cfg.stream=stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim={1,CL,1};cfg.attrs=attr;cfg.numAttrs=1;
  auto err=cudaLaunchKernelEx(&cfg,ksplit2_kernel<Rec,NW,NB,CL,ST,OCC,RB>,(const bf16*)x,(const uint4*)w,
    (const int2*)esc,eoff,(bf16*)out,M,N,K,base4);
  if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
}



"""

ZFMT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

struct Bf16Record;
struct Z12Record;
template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED>
void launch(const void* x, const void* w, const void* esc, const int* eoff, void* out, float* acc, int* ticket,
            int M, int N, int K, int S, uint32_t base4, bool pdl, cudaStream_t st);

void gemm(torch::Tensor x, torch::Tensor w, torch::Tensor esc, torch::Tensor eoff, torch::Tensor out, torch::Tensor acc,
          torch::Tensor ticket, int64_t cid, int64_t S, int64_t base4, bool pdl) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  const void *xp = x.data_ptr(), *wp = w.data_ptr(), *ep = esc.data_ptr();
  const int* op = (const int*)eoff.data_ptr();
  void* outp = out.data_ptr();
  float* ap = (float*)acc.data_ptr();
  int* tp = (int*)ticket.data_ptr();
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch (cid) {
    CASES
    default: TORCH_CHECK(false, "unknown zfmt variant ", cid);
  }
}

"""

ZFMT_RECORDS = {"b": "Bf16Record", "z": "Z12Record"}
ZFMT_ACC_FLOATS = 32 * 8192
ZFMT_TICKETS = 4096


def pack_bf16(w):
    """bf16 [N, K] -> [N/16, K/64, 4, 32, 8]: chunk j of lane 4g + t is the A fragment of step j (see Bf16Record)."""
    n, k = w.shape
    v = w.reshape(n // 16, 2, 8, k // 64, 2, 4, 4, 2)  # block, h, g, group, half, t, j, e: row 16b + 8h + g, k 64G + 32half + 8t + 2j + e
    v = v.permute(0, 3, 6, 2, 5, 4, 1, 7)  # block, group, j, g, t, half, h, e
    empty = torch.zeros((0, 2), dtype=torch.int32, device=w.device)
    return {"w": v.reshape(n // 16, k // 64, 4, 32, 8).contiguous(), "esc": empty,
            "eoff": torch.zeros(n // 16 + 1, dtype=torch.int32, device=w.device), "base4": 0}


def _window(e7, blocks):
    """The window base whose largest per-16-row-block count of out-of-window weights is smallest (then fewest in all)."""
    n, k = e7.shape
    key = (torch.arange(n, device=e7.device) // 16)[:, None] * 128 + e7
    hist = torch.bincount(key.flatten(), minlength=blocks * 128).view(blocks, 128)
    below = torch.cat([hist.new_zeros(blocks, 1), hist.cumsum(1)], 1)
    outside = 16 * k - (below[:, 8:] - below[:, :-8])  # [blocks, base]: weights outside [base, base + 8)
    score = outside.max(0).values * (n * k + 1) + outside.sum(0)
    return int(score.argmin())


def _records(low, nib, blocks, groups):
    """Low bytes and nibbles [N, K] -> the per-lane records [N/16, K/64, 3, 32, 16] described in Z12Record."""
    split = (blocks, 2, 8, groups, 2, 4, 4, 2)  # block, h, g, group, half, t, j, e
    lows = low.reshape(split).permute(0, 3, 1, 2, 5, 6, 4, 7).reshape(blocks, groups, 2, 32, 16)
    q = nib.reshape(split).permute(0, 3, 2, 5, 6, 4, 7, 1)  # block, group, g, t, j, half, e, h
    g, h = q[..., 0], q[..., 1]  # nibbles sign << 3 | code of rows g and g + 8
    codes = (((g >> 3) << 7) | ((h & 7) << 4) | ((h >> 3) << 3) | (g & 7)).reshape(blocks, groups, 1, 32, 16)
    return torch.cat([lows, codes], 2).to(torch.uint8).contiguous()


def _from_records(rec, base):
    """Inverse of _records followed by the decoder's bit rules: BF16 bit patterns [N, K] as int32 in 0..65535."""
    blocks, groups = rec.shape[:2]
    rec = rec.to(torch.int32)
    low = rec[:, :, :2].reshape(blocks, groups, 2, 8, 4, 4, 2, 2)  # block, group, h, g, t, j, half, e
    low = low.permute(0, 2, 3, 1, 6, 4, 5, 7).reshape(blocks * 16, groups * 64)
    q = rec[:, :, 2].reshape(blocks, groups, 8, 4, 4, 2, 2)  # block, group, g, t, j, half, e
    nib = torch.stack([((q >> 7) << 3) | (q & 7), (((q >> 3) & 1) << 3) | ((q >> 4) & 7)], -1)  # ..., h
    nib = nib.permute(0, 7, 2, 1, 5, 3, 4, 6).reshape(blocks * 16, groups * 64)
    return ((nib >> 3) << 15) | ((base + (nib & 7)) << 8) | low


def pack_z12(w):
    """bf16 [N, K] -> the 12-bit records plus the exception list. Each out-of-window weight decodes clamped into the
    window; esc lists, per 16-row block sorted by row then k, entries {row-in-block << 16 | k, fp32 bits} whose sum
    is exactly w - decoded (a second entry carries what one FP32 cannot). Decode and reconstruction are verified."""
    n, k = w.shape
    assert w.dtype == torch.bfloat16 and n % 16 == 0 and k % 64 == 0 and k < 65536
    blocks, groups = n // 16, k // 64
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    e7 = (bits >> 8) & 0x7F
    base = _window(e7, blocks)
    code = (e7 - base).clamp(0, 7)
    nib = ((bits >> 15) << 3) | code
    low = bits & 0xFF
    dbits = ((bits >> 15) << 15) | ((base + code) << 8) | low
    del e7, code

    rows, ks = (dbits != bits).nonzero().unbind(1)
    dec = torch.where(dbits >= 32768, dbits - 65536, dbits).to(torch.int16).view(torch.bfloat16)
    exact = w[rows, ks].double() - dec[rows, ks].double()  # both BF16, so the FP64 difference is exact
    first = exact.float()
    second = (exact - first.double()).float()
    two = second != 0
    rows, ks, vals = torch.cat([rows, rows[two]]), torch.cat([ks, ks[two]]), torch.cat([first, second[two]])
    by_row = torch.argsort(rows * k + ks, stable=True)
    rows, ks, vals = (a[by_row] for a in (rows, ks, vals))
    esc = torch.stack([((rows % 16) << 16) | ks, vals.view(torch.int32).to(torch.int64)], 1).to(torch.int32).contiguous()
    eoff = torch.cat([rows.new_zeros(1), torch.cumsum(torch.bincount(rows // 16, minlength=blocks), 0)]).to(torch.int32)
    rowoff = torch.cat([rows.new_zeros(1), torch.cumsum(torch.bincount(rows, minlength=n), 0)]).to(torch.int32)

    rec = _records(low, nib, blocks, groups)
    del nib, low
    if not torch.equal(_from_records(rec, base), dbits):
        raise ValueError("12-bit records do not decode to the clamped weights")
    recon = dec.double().index_put_((rows, ks), vals.double(), accumulate=True)
    if not torch.equal(recon, w.double()):
        raise ValueError("12-bit format plus exceptions does not reproduce the weights exactly")
    return {"w": rec, "esc": esc, "eoff": eoff, "rowoff": rowoff, "base4": base * 0x01010101, "base": base, "nesc": len(rows),
            "emax": int((eoff[1:] - eoff[:-1]).max())}


# RS-wgmma 12-bit kernel (rz) for decode m 16 and 32: the zfmt records stream through a bulk-copy shared-memory ring
# and are decoded in registers into the A operand of RS-form wgmma (weights as A, x as one 128B-swizzled TMA tile
# per CTA and stage as B); split-K across a (1, S) cluster reduced through DSMEM. The structure of an RS wgmma fed by
# in-register dequantized weights follows vLLM's Machete mixed-input GEMM (Apache-2.0) and FlashAttention-3's
# register-operand second GEMM; the kernel is our own implementation on the zfmt format above.
RZ_CUDA = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <type_traits>

__device__ __forceinline__ uint32_t rz_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void rz_mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(rz_smem(bar)), "r"(count));
}
__device__ __forceinline__ void rz_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(rz_smem(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void rz_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(rz_smem(bar)) : "memory");
}
__device__ __forceinline__ void rz_wait(uint64_t* bar, int parity) {
  asm volatile(
      "{\n.reg .pred P1;\nRZ_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra.uni RZ_DONE;\nbra.uni RZ_WAIT;\nRZ_DONE:\n}\n" :: "r"(rz_smem(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void rz_bulk(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(rz_smem(dst)), "l"(src), "r"(bytes), "r"(rz_smem(bar)) : "memory");
}
__device__ __forceinline__ void rz_tma(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(rz_smem(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(rz_smem(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ uint4 rz_lds(const uint8_t* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(rz_smem(p)));
  return v;
}
// K-major B operand with the 128-byte swizzle: token rows of 128 bytes, 8-row atoms 1024 bytes apart.
__device__ __forceinline__ uint64_t rz_desc(const void* p) {
  return (uint64_t)((rz_smem(p) & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void rz_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void rz_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void rz_wgwait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

template <int NT> struct RzMma;
RZ_WGMMA

// The exception warp: ecorr[row][token] = sum over the CTA's exception entries with k in [klo, khi) of value * x[token][k].
// All BM / 16 row blocks' entries form one contiguous run of esc; they are compacted to this CTA's K range 256 at a time,
// then lane = token gathers x for 16 entries per batch and adds them in list order (deterministic, no atomics).
template <int BM, int NT>
__device__ __forceinline__ void rz_exceptions(const bf16* __restrict__ x, const int2* __restrict__ esc,
                                              const int* __restrict__ eoff, int rt, int klo, int khi, int M, int K,
                                              float (*ecorr)[NT + 1], int2* eslot) {
  constexpr int RB = BM / 16;
  const int lane = threadIdx.x & 31;
  const unsigned below = (1u << lane) - 1;
  for (int r = 0; r < BM; r++)
    if (lane < NT) ecorr[r][lane] = 0.f;
  int bnd[RB + 1];
#pragma unroll
  for (int b = 0; b <= RB; b++) bnd[b] = __ldg(eoff + rt * RB + b);
  const bf16* xl = x + (size_t)min(lane, M - 1) * K;
  for (int c0 = bnd[0]; c0 < bnd[RB]; c0 += 256) {
    int2 v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int idx = c0 + 32 * j + lane;
      v[j] = idx < bnd[RB] ? __ldg(esc + idx) : make_int2(0, 0);
    }
    int ne = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int idx = c0 + 32 * j + lane, k = v[j].x & 0xFFFF;
      const bool keep = idx < bnd[RB] && k >= klo && k < khi;
      int b = 0;
#pragma unroll
      for (int q = 1; q < RB; q++) b += idx >= bnd[q];
      const unsigned mask = __ballot_sync(0xffffffffu, keep);
      if (keep) eslot[ne + __popc(mask & below)] = make_int2((((v[j].x >> 16) + 16 * b) << 16) | k, v[j].y);
      ne += __popc(mask);
    }
    __syncwarp();
    for (int e = 0; e < ne; e += 16) {
      int2 en[16];
      float xv[16];
#pragma unroll
      for (int q = 0; q < 16; q++) {
        en[q] = eslot[min(e + q, ne - 1)];
        xv[q] = __bfloat162float(xl[en[q].x & 0xFFFF]);
      }
#pragma unroll
      for (int q = 0; q < 16; q++)
        if (e + q < ne && lane < NT) ecorr[en[q].x >> 16][lane] += __int_as_float(en[q].y) * (lane < M ? xv[q] : 0.f);
    }
    __syncwarp();
  }
}

// BM weight rows per CTA (BM / 64 consumer warpgroups, warp w of warpgroup c owning row block 4c + w), NT tokens
// (the wgmma N), ST ring stages of G 64-k groups each, MINB the residency hint, FL flags: 1 L2 prefetch of x, 2 evict-first records, 4 records
// loaded register-direct by the consumer warps instead of through the ring. The CTA's warps
// are the consumers, then the producer warp, then the exception warp.
template <int BM, int NT, int ST, int G, int MINB, int FL>
__global__ void __launch_bounds__(BM * 2 + 64, MINB) rz_kernel(
    const __grid_constant__ CUtensorMap xmap, const bf16* __restrict__ x, const uint8_t* __restrict__ wrec,
    const int2* __restrict__ esc, const int* __restrict__ eoff, bf16* __restrict__ out, int M, int N, int K,
    uint32_t base4) {
  constexpr int NWG = BM / 64, RB = BM / 16, ND = NT / 2, NTH = BM * 2 + 64;
  constexpr int XB = NT * 128, RECB = RB * 1536, STAGE = G * (XB + (FL & 4 ? 0 : RECB)), RSF = BM + 4, Q = BM / 4;
  static_assert(NT * RSF * 4 <= ST * STAGE, "the reduction buffer reuses the ring");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  __shared__ __align__(8) uint64_t full[ST], empty[ST], recvbar;
  __shared__ float ecorr[BM][NT + 1];
  __shared__ int2 eslot[256];
  const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0), lane = threadIdx.x % 32;
  const int S = gridDim.y, rank = blockIdx.y, rt = blockIdx.x;
  const int KG = K / 64, KGC = KG / S, kg0 = rank * KGC, nst = KGC / G;
  constexpr bool REG = FL & 4;
  const uint8_t* src = wrec + ((size_t)rt * KG + kg0) * RECB;
  uint64_t pol = 0;
  if constexpr (FL & 2) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  auto issue = [&](int i) {
    const int s = i % ST;
    if (i >= ST) rz_wait(&empty[s], (i / ST - 1) & 1);
    rz_expect_tx(&full[s], (REG ? 0 : G * RECB) + G * XB);
    uint8_t* st = smem + s * STAGE;
    if constexpr (!REG) {
      if constexpr (FL & 2)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                     :: "r"(rz_smem(st + G * XB)), "l"(src + (size_t)i * G * RECB), "r"(G * RECB), "r"(rz_smem(&full[s])), "l"(pol)
                     : "memory");
      else
        rz_bulk(st + G * XB, src + (size_t)i * G * RECB, G * RECB, &full[s]);
    }
#pragma unroll
    for (int g = 0; g < G; g++)
      rz_tma(st + g * XB, &xmap, &full[s], (kg0 + i * G + g) * 64, 0);
  };
  // The producer thread initializes the barriers and issues the first ring's worth of stages before the CTA's
  // first barrier, so the stream starts as early as it can.
  const bool producer = warp == 4 * NWG && lane == 0;
  if (producer) {
    for (int s = 0; s < ST; s++) { rz_mbar_init(&full[s], 1); rz_mbar_init(&empty[s], 4 * NWG); }
    rz_mbar_init(&recvbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
    for (int i = 0; i < min(ST, nst); i++) issue(i);
  }
  __syncthreads();
  // Peers may push into recvbar only once it is initialized; the matching wait comes before the pushes.
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  if constexpr (FL & 1) prefetch_x(x, M, K);

  float acc[ND];
  if (warp == 4 * NWG) {
    if (lane == 0)
      for (int i = ST; i < nst; i++) issue(i);
  } else if (warp == 4 * NWG + 1) {
    rz_exceptions<BM, NT>(x, esc, eoff, rt, kg0 * 64, (kg0 + KGC) * 64, M, K, ecorr, eslot);
  } else {
    const int rb = warp;
#pragma unroll
    for (int j = 0; j < ND; j++) asm volatile("mov.b32 %0, 0;" : "=f"(acc[j]));
    uint4 A[2][4];
    // REG: each warp loads its own records straight into registers, stage i + 1's while stage i is consumed.
    uint4 R[REG ? 2 : 1][REG ? G : 1][3];
    const uint4* gp = reinterpret_cast<const uint4*>(src) + rb * 96 + lane;
    auto fetch = [&](int i, auto b) {
#pragma unroll
      for (int g = 0; g < G; g++)
#pragma unroll
        for (int c = 0; c < 3; c++) R[decltype(b)::value][g][c] = ldg_stream(gp + (size_t)(i * G + g) * (RECB / 16) + c * 32);
    };
    if constexpr (REG) fetch(0, std::integral_constant<int, 0>{});
    // Stage i: G units, unit g using A buffer (g + P) & 1 so that consecutive units alternate buffers; a decode
    // never writes the registers of the wgmma group still in flight, which wait_group 1 leaves running.
    auto stage = [&](int i, auto ph) {
      constexpr int P = (G % 2) ? decltype(ph)::value : 0;
      constexpr int PB = decltype(ph)::value;
      if constexpr (REG) if (i + 1 < nst) fetch(i + 1, std::integral_constant<int, 1 - PB>{});
      const int s = i % ST;
      rz_wait(&full[s], (i / ST) & 1);
      const uint8_t* st = smem + s * STAGE;
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint8_t* rp = st + G * XB + g * RECB + rb * 1536 + lane * 16;
        uint4 r[3];
        if constexpr (REG) {
          r[0] = R[PB][g][0]; r[1] = R[PB][g][1]; r[2] = R[PB][g][2];
        } else {
          r[0] = rz_lds(rp); r[1] = rz_lds(rp + 512); r[2] = rz_lds(rp + 1024);
        }
        uint4 (&a)[4] = A[(g + P) & 1];
        a[0] = Z12Record::frag<0>(r, base4);
        a[1] = Z12Record::frag<1>(r, base4);
        a[2] = Z12Record::frag<2>(r, base4);
        a[3] = Z12Record::frag<3>(r, base4);
        rz_fence();
        RzMma<NT>::run(acc, a, rz_desc(st + g * XB));
        rz_commit();
        rz_wgwait<1>();
        // The group just retired read the previous stage's x tile when g == 0.
        if (g == 0 && i > 0 && lane == 0) rz_arrive(&empty[(i - 1) % ST]);
      }
    };
    for (int i = 0; i < nst; i += 2) {
      stage(i, std::integral_constant<int, 0>{});
      stage(i + 1, std::integral_constant<int, 1>{});
    }
    rz_wgwait<0>();
  }
  __syncthreads();  // the ring is drained: it becomes this CTA's partial buffer

  float* red = reinterpret_cast<float*>(smem);  // red[token * RSF + row]
  if (warp < 4 * NWG) {
    const int g8 = lane / 4, c0 = 2 * (lane & 3), r = warp * 16 + g8;
#pragma unroll
    for (int j = 0; j < NT / 8; j++) {
      const int c = j * 8 + c0;
      const float d0 = acc[4 * j], d1 = acc[4 * j + 1], d2 = acc[4 * j + 2], d3 = acc[4 * j + 3];
      red[c * RSF + r] = d0 + ecorr[r][c];
      red[(c + 1) * RSF + r] = d1 + ecorr[r][c + 1];
      red[c * RSF + r + 8] = d2 + ecorr[r + 8][c];
      red[(c + 1) * RSF + r + 8] = d3 + ecorr[r + 8][c + 1];
    }
  }
  __syncthreads();

  // Rank o owns tokens [o m / S, (o + 1) m / S); the others push their partial rows of those tokens into o's
  // receive slots past the ring, and o sums, converts and stores.
  const int t0 = rank * M / S, t1 = (rank + 1) * M / S, tmax = (M + S - 1) / S;
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
  float* recv = reinterpret_cast<float*>(smem + ST * STAGE);
  const uint32_t recv_s = rz_smem(recv), bar_s = rz_smem(&recvbar);
  for (int i = 1; i < S; i++) {
    const int o = (rank + i) % S;
    const int ot0 = o * M / S, ot1 = (o + 1) * M / S;
    const int slot = rank < o ? rank : rank - 1;
    uint32_t rbase, rbar;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rbase) : "r"(recv_s), "r"(o));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rbar) : "r"(bar_s), "r"(o));
    for (int idx = threadIdx.x; idx < (ot1 - ot0) * Q; idx += NTH) {
      const int tl = idx / Q, q = idx % Q;
      const float4 v = *reinterpret_cast<const float4*>(red + (ot0 + tl) * RSF + q * 4);
      const uint32_t dst = rbase + ((slot * tmax + tl) * RSF + q * 4) * 4;
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
    }
  }
  if (threadIdx.x == 0) rz_expect_tx(&recvbar, (S - 1) * (t1 - t0) * Q * 16);
  rz_wait(&recvbar, 0);
  const size_t row0 = (size_t)rt * BM;
  for (int idx = threadIdx.x; idx < (t1 - t0) * Q; idx += NTH) {
    const int tl = idx / Q, q = idx % Q;
    float4 v = *reinterpret_cast<const float4*>(red + (t0 + tl) * RSF + q * 4);
    for (int b = 0; b < S - 1; b++) {
      const float4 u = *reinterpret_cast<const float4*>(recv + (b * tmax + tl) * RSF + q * 4);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(out + (size_t)(t0 + tl) * N + row0 + q * 4) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 rz_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), 12000, cudaEnableDefault, &q);
    if (q != cudaDriverEntryPointSuccess) throw std::runtime_error("cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// x [M, K] as [NT tokens x 64 k] boxes, 128-byte swizzle; token rows past M are zero-filled.
static CUtensorMap rz_xmap(const void* x, int M, int K, int NT) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)NT};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = rz_encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box,
                                    estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
  return map;
}

template <int BM, int NT, int ST, int G, int MINB, int FL>
static cudaLaunchConfig_t rz_config(int M, int N, int S, cudaLaunchAttribute* attr) {
  constexpr int STAGE = G * (NT * 128 + (FL & 4 ? 0 : BM / 16 * 1536));
  static bool configured = false;
  const int recv = (S - 1) * ((M + S - 1) / S) * (BM + 4) * 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / BM, S, 1);
  cfg.blockDim = dim3(BM * 2 + 64, 1, 1);
  cfg.dynamicSmemBytes = ST * STAGE + recv + 1024;
  if (!configured) {
    cudaFuncSetAttribute(rz_kernel<BM, NT, ST, G, MINB, FL>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
    cudaFuncSetAttribute(rz_kernel<BM, NT, ST, G, MINB, FL>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    configured = true;
  }
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = S;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}

template <int BM, int NT, int ST, int G, int MINB, int FL>
void rz_launch(const void* x, const void* wrec, const void* esc, const int* eoff, void* out, int M, int N, int K, int S,
               uint32_t base4, cudaStream_t stream) {
  if (M > NT || N % BM || K % 64 || (K / 64) % (S * G * 2))
    throw std::runtime_error("rz: shape does not divide into this variant's tiles");
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = rz_config<BM, NT, ST, G, MINB, FL>(M, N, S, attr);
  cfg.stream = stream;
  const CUtensorMap xmap = rz_xmap(x, M, K, NT);
  const cudaError_t err = cudaLaunchKernelEx(&cfg, rz_kernel<BM, NT, ST, G, MINB, FL>, xmap, (const bf16*)x,
      (const uint8_t*)wrec, (const int2*)esc, eoff, (bf16*)out, M, N, K, base4);
  if (err != cudaSuccess) throw std::runtime_error(std::string("rz launch failed: ") + cudaGetErrorString(err));
}

// Resident clusters per GPU for this variant and shape (0: does not launch).
template <int BM, int NT, int ST, int G, int MINB, int FL>
int rz_occupancy(int M, int N, int S) {
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = rz_config<BM, NT, ST, G, MINB, FL>(M, N, S, attr);
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, rz_kernel<BM, NT, ST, G, MINB, FL>, &cfg) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return n;
}

// rq2: 128 weight rows x up to 128 tokens per CTA over a K slice, on a grid of (N / 128) x KS CTAs that is one wave
// (no cluster). Two producer lanes stream each 64-k stage, one bulk copy of the 128 rows' 12-bit records (warp 8) and
// one 2D TMA box of x (warp 9); the eight consumer warps decode their 16-row records in registers into the A operand
// of RS-form wgmma, x being B. A weight outside the 12-bit window decodes clamped into the window; each consumer thread
// holds its own such weights (at most RQ_TMAX, sorted by stage) in registers and XORs the true bits into the A register
// on the stage that holds them, so the common path per stage is one warp vote. The side warp (10) zeroes the CTA's
// slice of out and takes a ticket of a never-reset 64-bit counter at entry; the fp32 tile is rounded to BF16 in shared
// memory and added into out by a TMA bulk reduce once every CTA of the call has taken its ticket.
constexpr int RQ_TMAX = 4;

// FL bits of the rq kernel, each one consumer, producer or epilogue form:
// RQ_KR k128 rounds, two 64-k stages per wgmma fence, commit and wait_group 1, the two slots freed together;
// RQ_RLX the free barriers take a relaxed arrive; RQ_CVT the epilogue packs pairs by an inline cvt.rn.bf16x2;
// RQ_STM the epilogue stores the BF16 tile by stmatrix.trans into a 128-byte-swizzled slab per warpgroup, each
// warpgroup adding its 64 columns by its own bulk reduce; RQ_384 a 384-thread CTA, the producer warpgroup at 40
// registers and the math warps at 232 by setmaxnreg; RQ_ONE one producer thread issues both copies; RQ_X3D x by a
// 3D box (64 k x 128 tokens x one 64-k group); RQ_SPL a split ring, x in ST slots freed after the wgmma retires and
// the records in SW = (FL >> 8) & 15 slots freed after the decode (RQ_SPLLDS: right after the shared loads);
// RQ_SLAB (with RQ_STM) gives each warpgroup's slab its own shared memory past the ring, so a warpgroup stores its
// slab and reduces without waiting for the other; RQ_STM1 (with RQ_STM) issues both warpgroups' reduces from one thread
// after one 256-thread barrier.
constexpr int RQ_KR = 1, RQ_RLX = 2, RQ_CVT = 4, RQ_STM = 8, RQ_384 = 16, RQ_ONE = 32, RQ_X3D = 64, RQ_SPL = 128,
              RQ_SPLLDS = 4096, RQ_SLAB = 8192, RQ_STM1 = 16384, RQ_N32 = 32768, RQ_N16 = 65536,
              RQ_TPOLL = 131072, RQ_ODD = 1 << 22, RQ_ZLS = 24, RQ_ZL2 = 1 << 28, RQ_ZLU = 1 << 29, RQ_ZLT = 1 << 30;
// RQ_DF1: the rotated code word (weight i + 4's sign in byte (i + 1) % 4's bit 3), one funnel rotate for weights 4..7.
// RQ_DF2: the same word with the window base rounded down to a multiple of 8 ORed in, each weight decoding as itself
// times 4^-(base % 8), multiplied back before the BF16 rounding.
constexpr int RQ_DF1 = 1 << 18, RQ_DF2 = 1 << 19;
// RQ_ZL (FL bits 24 to 27, ZL): the side warp zeroes its share of out once stage nst - ZL of its slice has landed,
// so the zero stores do not slow the record stream's start; RQ_ZL2 splits them with warp 9 after its last issue;
// RQ_ZLT: the trigger is a 16-byte copy of stage nst - ZL's records onto a single-use barrier past the ring.
// RQ_TPOLL: the side warp polls the ticket right after taking it and fences the proxies before it arrives on tdone,
// so the reduce threads at the end wait on a completed shared-memory barrier, with no L2 round trip.
// Tokens per CTA tile (the wgmma N): 128, or 32 (RQ_N32) or 16 (RQ_N16) for the m 32 and m 16 shapes.
template <int FL> __host__ __device__ constexpr int rq_nt() { return (FL & RQ_N16) ? 16 : (FL & RQ_N32) ? 32 : 128; }

template <bool R> __device__ __forceinline__ void rq_arrive(uint64_t* bar) {
  if constexpr (R) asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(rz_smem(bar)) : "memory");
  else rz_arrive(bar);
}
__device__ __forceinline__ void rq_tma3(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(rz_smem(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(rz_smem(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

template <int ST, int FL>
__global__ void __launch_bounds__((FL & RQ_384) ? 384 : 352, 1) rq_kernel(
    const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap, const uint8_t* __restrict__ wrec,
    const int2* __restrict__ ent, bf16* __restrict__ out,
    unsigned long long* __restrict__ ticket, int M, int N, int K, uint32_t base4, unsigned long long kgb) {
  constexpr bool KR = FL & RQ_KR, RLX = FL & RQ_RLX, CVT = FL & RQ_CVT, STM = FL & RQ_STM, T384 = FL & RQ_384,
                 ONE = FL & RQ_ONE, X3D = FL & RQ_X3D, SPL = FL & RQ_SPL, SPLLDS = FL & RQ_SPLLDS,
                 SLAB = (FL & RQ_SLAB) && (FL & RQ_STM), STM1 = (FL & RQ_STM1) && (FL & RQ_STM);
  constexpr int SW = SPL ? ((FL >> 8) & 15) : ST;
  // RQ_ODD: K slices by single 64-k groups, so a slice may hold an odd stage count; it peels its first stage.
  constexpr bool ODD = FL & RQ_ODD;
  static_assert(!(ODD && (FL & RQ_KR)), "rq: RQ_ODD runs single-stage groups");
  constexpr int NT = rq_nt<FL>(), NA = NT / 2;
  constexpr bool DF1 = FL & RQ_DF1, DF2 = FL & RQ_DF2;
  static_assert(!(DF1 && DF2), "rq: one decode form");
  const uint32_t b4 = DF2 ? base4 & 0xF8F8F8F8u : base4;
  constexpr int ZL = (FL >> RQ_ZLS) & 15;
  constexpr bool ZLT = ZL != 0 && (FL & RQ_ZLT), ZLG = ZL != 0 && !(FL & (RQ_ZLU | RQ_ZLT)),
                 ZL2 = ZL != 0 && (FL & RQ_ZL2);
  static_assert(ZL == 0 || (!SPL && !(ZL2 && ONE) && (ZL <= ST || !ZLG)),
                "rq: late zeroing needs the unified ring, two producers and ZL <= ST when guarded");
  constexpr int XB = NT * 128, RECB = 8 * 1536, STAGE = XB + RECB, RING = SPL ? ST * XB + SW * RECB : ST * STAGE;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  // Unified ring: slot s holds stage s's x tile then its records. Split ring: ST x slots, then SW record slots.
  auto xslot = [&](int s) { return smem + (SPL ? s * XB : s * STAGE); };
  auto wslot = [&](int s) { return smem + (SPL ? ST * XB + s * RECB : s * STAGE + XB); };
  uint8_t* zscr = smem + RING + (SLAB ? 2 * NT * 128 : 0);
  uint64_t* zgo = reinterpret_cast<uint64_t*>(zscr + 16);
  __shared__ __align__(8) uint64_t full[ST], sfree[ST], wfull[SPL ? SW : 1], wfree[SPL ? SW : 1], tdone;
  __shared__ unsigned long long target;
  const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0), lane = threadIdx.x % 32;
  const int rt = blockIdx.x, ks = blockIdx.y, KS = gridDim.y;
  // K slices in units of two 64-k groups: an even stage count keeps the loop free of a tail stage, which would make
  // ptxas serialize the wgmmas.
  // kgb byte j is slice j's first 64-k group, 2 * (j * (K / 128) / KS), for j = 0 to KS; the launcher packs it.
  const int kg0 = (int)((kgb >> (8 * ks)) & 255u), nst = (int)((kgb >> (8 * ks + 8)) & 255u) - kg0;
  // Records are stage-major, [local stage][K slice][row tile][12 KB]: at any moment the whole grid reads one
  // contiguous region, which streams about 1 us faster than one region per CTA (cv-bf16_proj-m128stream, 18:09).
  const int nb = gridDim.x * gridDim.y, cta = rt * KS + ks;
  const uint8_t* src = wrec + ((size_t)ks * gridDim.x + rt) * RECB;
  const size_t sstride = (size_t)nb * RECB;
  // In the unified ring slot i % ST's full barrier takes one arrival with its bytes from each copy, and its free
  // barrier one arrival from each consumer warp after the wgmma group that read the slot has retired.
  auto wissue = [&](int i) {
    const int s = i % SW;
    uint64_t* fb = SPL ? &wfull[s] : &full[s];
    if (i >= SW) rz_wait(SPL ? &wfree[s] : &sfree[s], (i / SW - 1) & 1);
    rz_expect_tx(fb, RECB);
    rz_bulk(wslot(s), src + (size_t)i * sstride, RECB, fb);
    if constexpr (ZLT) if (i == (nst > ZL ? nst - ZL : 0)) { rz_expect_tx(zgo, 16); rz_bulk(zscr, src + (size_t)i * sstride, 16, zgo); }
  };
  auto xissue = [&](int i) {
    const int s = i % ST;
    if (i >= ST) rz_wait(&sfree[s], (i / ST - 1) & 1);
    rz_expect_tx(&full[s], XB);
    if constexpr (X3D) rq_tma3(xslot(s), &xmap, &full[s], 0, 0, kg0 + i);
    else rz_tma(xslot(s), &xmap, &full[s], (kg0 + i) * 64, 0);
  };
  // One 32-byte load per consumer thread, its RQ_TMAX exception entries (the unused ones the sentinel), issued before
  // the ring starts so it is the CTA's first DRAM request: issued after the ring fill it landed about 1.5 us late and
  // the first stage's vote waited on it.
  uint4 e0 = make_uint4(~0u, 0u, ~0u, 0u), e1 = e0;
  if (warp < 8) {
    const uint4* ep = reinterpret_cast<const uint4*>(ent + ((size_t)cta * 8 + warp) * 32 * RQ_TMAX + lane * RQ_TMAX);
    e0 = __ldg(ep); e1 = __ldg(ep + 1);
  }
  if (warp == 8 && lane == 0) {
    for (int s = 0; s < ST; s++) { rz_mbar_init(&full[s], SPL ? 1 : 2); rz_mbar_init(&sfree[s], ZLG ? 9 : 8); }
    if constexpr (SPL) for (int s = 0; s < SW; s++) { rz_mbar_init(&wfull[s], 1); rz_mbar_init(&wfree[s], 8); }
    rz_mbar_init(&tdone, 1);
    if constexpr (ZLT) rz_mbar_init(zgo, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&omap)) : "memory");
    if constexpr (SPL) {
      for (int i = 0; i < min(SW, nst); i++) wissue(i);
      for (int i = 0; i < min(ST, nst); i++) xissue(i);
    } else {
      // The launcher checks nst >= ST, so the fill is ST constant issues.
#pragma unroll
      for (int i = 0; i < ST; i++) { wissue(i); xissue(i); }
    }
  }
  __syncthreads();

  if (warp >= 8) {
    if constexpr (T384) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 10) {
      if constexpr (ZLT) rz_wait(zgo, 0);
      if constexpr (ZL != 0 && !ZLT) {
        for (int i = 0; i < nst - ZL; i++) {
          rz_wait(&full[i % ST], (i / ST) & 1);
          if constexpr (ZLG) { __syncwarp(); if (lane == 0) rz_arrive(&sfree[i % ST]); }
        }
      }
      if constexpr (ZL2) asm volatile("bar.arrive 6, 64;\n" ::: "memory");
      const int units = M * N / 8, u1 = (int)((long long)(cta + 1) * units / nb);
      if constexpr (ZL2) {
        for (int u = ((int)((long long)cta * units / nb) + u1) / 2 + lane; u < u1; u += 32)
          reinterpret_cast<uint4*>(out)[u] = make_uint4(0, 0, 0, 0);
        asm volatile("bar.sync 7, 64;\n" ::: "memory");
      } else {
        for (int u = (int)((long long)cta * units / nb) + lane; u < u1; u += 32)
          reinterpret_cast<uint4*>(out)[u] = make_uint4(0, 0, 0, 0);
      }
      __syncwarp();
      if (lane == 0) {
        __threadfence();
        const unsigned long long t = atomicAdd(ticket, 1ull);
        target = t - t % nb + nb;
        if constexpr (FL & RQ_TPOLL) {
          unsigned long long seen;
          do {
            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(seen) : "l"(ticket) : "memory");
          } while (seen < target);
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
        }
        rz_arrive(&tdone);
      }
    } else if (ZL2 && warp == 9) {
      if (lane == 0) for (int i = ST; i < nst; i++) xissue(i);
      __syncwarp();
      asm volatile("bar.sync 6, 64;\n" ::: "memory");
      const int units = M * N / 8, u0 = (int)((long long)cta * units / nb),
                u1 = (int)((long long)(cta + 1) * units / nb);
      for (int u = u0 + lane; u < (u0 + u1) / 2; u += 32) reinterpret_cast<uint4*>(out)[u] = make_uint4(0, 0, 0, 0);
      __threadfence();
      asm volatile("bar.arrive 7, 64;\n" ::: "memory");
    } else if (lane == 0 && warp < 10) {
      if constexpr (ONE && !SPL) {
        if (warp == 8) for (int i = ST; i < nst; i++) { wissue(i); xissue(i); }
      } else {
        if (warp == 8) for (int i = SW; i < nst; i++) wissue(i);
        else for (int i = ST; i < nst; i++) xissue(i);
      }
    }
    return;
  }
  if constexpr (T384) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");

  const int rb = warp;
  float acc[NA];
#pragma unroll
  for (int j = 0; j < NA; j++) asm volatile("mov.b32 %0, 0;" : "=f"(acc[j]));
  // This thread's weights outside the window: key = stage << 8 | fragment << 2 | component, value = the XOR that turns
  // the clamped BF16 pair into the true one; sorted by stage, the sentinel key never matches a stage.
  uint32_t ek[RQ_TMAX], ev[RQ_TMAX];
  ek[0] = e0.x; ev[0] = e0.y; ek[1] = e0.z; ev[1] = e0.w;
  ek[2] = e1.x; ev[2] = e1.y; ek[3] = e1.z; ev[3] = e1.w;
  // Waits for stage i's records, loads them and decodes them into a.
  auto load_dec = [&](int i, uint4 (&a)[4]) {
    const int sw = i % SW, s = i % ST;
    rz_wait(SPL ? &wfull[sw] : &full[s], (i / SW) & 1);
    const uint8_t* rp = wslot(sw) + rb * 1536 + lane * 16;
    uint4 r[3];
    r[0] = rz_lds(rp); r[1] = rz_lds(rp + 512); r[2] = rz_lds(rp + 1024);
    if constexpr (SPL && SPLLDS) { __syncwarp(); if (lane == 0) rq_arrive<RLX>(&wfree[sw]); }
    // z12_decode8 in two halves: the high bytes of the lane's eight weights per k16 step sit in two registers (row g,
    // row g + 8; byte = weight's 2 half + e) before the byte permutes, and that is where an exception is patched:
    // a hit XORs the positioned high-byte difference into one of the eight registers, so the hit path is sixteen
    // predicated XORs for up to two entries of this stage and no branch, since the wgmma issue is warpgroup-wide and
    // any warp's hit delays the whole group.
    uint32_t hi[8];
#pragma unroll
    for (int J = 0; J < 4; J++) {
      const uint32_t q = J == 0 ? r[2].x : J == 1 ? r[2].y : J == 2 ? r[2].z : r[2].w;
      if constexpr (DF1 || DF2) {
        const uint32_t q1 = __funnelshift_r(q, q, 4);
        hi[2 * J] = DF1 ? (q & 0x87878787u) + b4 : (q & 0x87878787u) | b4;
        hi[2 * J + 1] = DF1 ? (q1 & 0x87878787u) + b4 : (q1 & 0x87878787u) | b4;
      } else {
        hi[2 * J] = (q & 0x87878787u) + base4;
        hi[2 * J + 1] = ((q >> 4) & 0x07070707u) + ((q & 0x08080808u) << 4) + base4;
      }
    }
    const bool h0 = (ek[0] >> 8) == (unsigned)i;
    if (__any_sync(0xffffffffu, h0)) {
      const bool h1 = h0 && (ek[1] >> 8) == (unsigned)i;
      const uint32_t v0 = h0 ? ev[0] : 0u, v1 = h1 ? ev[1] : 0u;
      const uint32_t c0 = ek[0] & 7u, c1 = ek[1] & 7u;
#pragma unroll
      for (int q = 0; q < 8; q++) hi[q] ^= (c0 == (unsigned)q ? v0 : 0u) ^ (c1 == (unsigned)q ? v1 : 0u);
      const int n = (int)h0 + (int)h1;
#pragma unroll
      for (int q = 0; q < RQ_TMAX; q++) {
        const uint32_t k1 = q + 1 < RQ_TMAX ? ek[q + 1] : 0xFFFFFFFFu, k2 = q + 2 < RQ_TMAX ? ek[q + 2] : 0xFFFFFFFFu;
        const uint32_t x1 = q + 1 < RQ_TMAX ? ev[q + 1] : 0u, x2 = q + 2 < RQ_TMAX ? ev[q + 2] : 0u;
        ek[q] = n == 0 ? ek[q] : n == 1 ? k1 : k2;
        ev[q] = n == 0 ? ev[q] : n == 1 ? x1 : x2;
      }
    }
#pragma unroll
    for (int J = 0; J < 4; J++) {
      const uint32_t lo0 = J == 0 ? r[0].x : J == 1 ? r[0].y : J == 2 ? r[0].z : r[0].w;
      const uint32_t lo1 = J == 0 ? r[1].x : J == 1 ? r[1].y : J == 2 ? r[1].z : r[1].w;
      a[J] = make_uint4(__byte_perm(lo0, hi[2 * J], 0x5140), __byte_perm(lo1, hi[2 * J + 1], 0x5140),
                        __byte_perm(lo0, hi[2 * J], 0x7362), __byte_perm(lo1, hi[2 * J + 1], 0x7362));
    }
    // The permutes consumed every lane's loads, so the record slot is free once the warp has converged.
    if constexpr (SPL && !SPLLDS) { __syncwarp(); if (lane == 0) rq_arrive<RLX>(&wfree[sw]); }
  };
  auto xwait = [&](int i) { if constexpr (SPL) rz_wait(&full[i % ST], (i / ST) & 1); };
  auto xdesc = [&](int i) { return rz_desc(xslot(i % ST)); };
  uint4 A[2][KR ? 2 : 1][4];
  // One 64-k stage per wgmma group; the group just retired read stage i - 1's x slot.
  auto stage = [&](int i, auto ph, auto last) {
    constexpr int P = decltype(ph)::value;
    load_dec(i, A[P][0]);
    xwait(i);
    rz_fence();
    RzMma<NT>::run(acc, A[P][0], xdesc(i));
    rz_commit();
    if constexpr (decltype(last)::value) rz_wgwait<0>(); else rz_wgwait<1>();
    if (i >= 1 && lane == 0) rq_arrive<RLX>(&sfree[(i - 1) % ST]);
  };
  // k128 rounds: stages i and i + 1 in one group; the group just retired read stages i - 2 and i - 1.
  auto round = [&](int i, auto ph, auto last) {
    constexpr int P = decltype(ph)::value;
    load_dec(i, A[P][0]);
    load_dec(i + 1, A[P][1]);
    xwait(i); xwait(i + 1);
    rz_fence();
    RzMma<NT>::run(acc, A[P][0], xdesc(i));
    RzMma<NT>::run(acc, A[P][1], xdesc(i + 1));
    rz_commit();
    if constexpr (decltype(last)::value) rz_wgwait<0>(); else rz_wgwait<1>();
    if (i >= 2 && lane == 0) { rq_arrive<RLX>(&sfree[(i - 2) % ST]); rq_arrive<RLX>(&sfree[(i - 1) % ST]); }
  };
  // The last group is peeled and waits for every group: with a group still in flight at the loop's exit, ptxas
  // scheduled the epilogue's accumulator reads above the final wait.
  const std::false_type more;
  const std::true_type fin;
  const std::integral_constant<int, 0> P0;
  const std::integral_constant<int, 1> P1;
  if constexpr (KR) {
    const int R = nst / 2;
    int r = 0;
    for (; r + 2 <= R - 2; r += 2) { round(2 * r, P0, more); round(2 * r + 2, P1, more); }
    if (R - r == 2) { round(2 * r, P0, more); round(2 * r + 2, P1, fin); }
    else { round(2 * r, P0, more); round(2 * r + 2, P1, more); round(2 * r + 4, P0, fin); }
  } else {
    int i0 = 0;
    if constexpr (ODD) if (nst & 1) { stage(0, P1, more); i0 = 1; }
    for (int i = i0; i < nst - 2; i += 2) { stage(i, P0, more); stage(i + 1, P1, more); }
    stage(nst - 2, P0, more);
    stage(nst - 1, P1, fin);
  }
#pragma unroll
  for (int j = 0; j < NA; j++) asm volatile("" : "+f"(acc[j]) :: "memory");
  if constexpr (DF2) {
    // Every weight decoded as itself times 4^-(base % 8); this exact power of two restores the sums.
    const float sc = __int_as_float((127 + 2 * (int)(base4 & 7u)) << 23);
#pragma unroll
    for (int j = 0; j < NA; j++) acc[j] *= sc;
  }

  // Thread (warp rb, lane) holds rows r0 and r0 + 8 at tokens 8 j + c0 and 8 j + c0 + 1.
  const int g8 = lane / 4, c0 = 2 * (lane & 3), r0 = rb * 16 + g8;
  if constexpr (!SLAB) asm volatile("bar.sync 1, 256;\n" ::: "memory");  // every consumer is past the ring: it becomes the BF16 tile
  const int wg = rb / 4, wq = rb % 4;
  uint8_t* slab = smem + (SLAB ? RING : 0) + wg * (NT * 128);  // STM: [token][64 rows] BF16 of this warpgroup, chunk ^ (token & 7)
  bf16* tile = reinterpret_cast<bf16*>(smem);  // tile[token * 128 + row]
  if constexpr (STM) {
    const int mi = lane / 8, t = lane % 8;
#pragma unroll
    for (int j = 0; j < NT / 8; j += 2) {
      const int tok = 8 * (j + mi / 2) + t;
      const uint32_t addr = rz_smem(slab + tok * 128 + (((2 * wq + (mi & 1)) ^ t) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                   :: "r"(addr), "r"(rq_pk(acc[4 * j], acc[4 * j + 1])), "r"(rq_pk(acc[4 * j + 2], acc[4 * j + 3])),
                      "r"(rq_pk(acc[4 * j + 4], acc[4 * j + 5])), "r"(rq_pk(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
    }
  } else {
#pragma unroll
    for (int j = 0; j < NT / 8; j++) {
      const int c = j * 8 + c0;
      if constexpr (CVT) {
        const uint32_t p0 = rq_pk(acc[4 * j], acc[4 * j + 1]), p1 = rq_pk(acc[4 * j + 2], acc[4 * j + 3]);
        reinterpret_cast<uint16_t*>(tile)[c * 128 + r0] = (uint16_t)p0;
        reinterpret_cast<uint16_t*>(tile)[(c + 1) * 128 + r0] = (uint16_t)(p0 >> 16);
        reinterpret_cast<uint16_t*>(tile)[c * 128 + r0 + 8] = (uint16_t)p1;
        reinterpret_cast<uint16_t*>(tile)[(c + 1) * 128 + r0 + 8] = (uint16_t)(p1 >> 16);
      } else {
        tile[c * 128 + r0] = __float2bfloat16_rn(acc[4 * j]);
        tile[(c + 1) * 128 + r0] = __float2bfloat16_rn(acc[4 * j + 1]);
        tile[c * 128 + r0 + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
        tile[(c + 1) * 128 + r0 + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if constexpr (STM && !STM1) asm volatile("bar.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
  else asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if (STM && !STM1 ? (threadIdx.x & 127) == 0 : threadIdx.x == 0) {
    rz_wait(&tdone, 0);
    if constexpr (!(FL & RQ_TPOLL)) {
      const unsigned long long want = target;
      unsigned long long seen;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(seen) : "l"(ticket) : "memory");
      } while (seen < want);
    }
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                 :: "l"(reinterpret_cast<uint64_t>(&omap)), "r"(rt * 128 + (STM ? 64 * wg : 0)), "r"(0),
                    "r"(rz_smem(STM ? (void*)slab : (void*)tile)) : "memory");
    if constexpr (STM1)
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                   :: "l"(reinterpret_cast<uint64_t>(&omap)), "r"(rt * 128 + 64), "r"(0), "r"(rz_smem(slab + NT * 128))
                   : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}

// out [M, N] BF16 as one box of 128 columns x 128 tokens with no swizzle, or (STM) 64 columns x 128 tokens with the
// 128-byte swizzle; tokens past M are clipped.
static CUtensorMap rq_omap(void* out, int M, int N, bool stm, int nt) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)M};
  cuuint64_t strides[1] = {(cuuint64_t)N * 2};
  cuuint32_t box[2] = {stm ? 64u : 128u, (cuuint32_t)nt};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = rz_encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out, dims, strides, box, estr,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, stm ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
  return map;
}

// x [M, K] as a 3D tensor [K / 64][M][64], one box of 64 k x 128 tokens x one group, 128-byte swizzle.
static CUtensorMap rq_xmap3(const void* x, int M, int K, int nt) {
  CUtensorMap map;
  cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)nt, 1};
  cuuint32_t estr[3] = {1, 1, 1};
  const CUresult r = rz_encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box,
                                    estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
  return map;
}

// Byte j of the result is K slice j's first 64-k group, 2 * (j * (K / 128) / KS), for j = 0 to KS; the rq kernel reads
// its slice bounds from it instead of dividing by KS. Every slice must hold at least ST stages so the ring fill is ST issues.
// With RQ_ODD the slices are cut by single groups, j * KG / KS.
static int rq_kb(int KG, int KS, int j, int odd) {
  return odd ? j * KG / KS : 2 * (j * (KG / 2) / KS);
}
static unsigned long long rq_kgb(int K, int KS, int ST, int odd) {
  unsigned long long kgb = 0;
  for (int j = 0; j <= KS; j++) {
    const int b = rq_kb(K / 64, KS, j, odd);
    if (KS > 7 || b > 255 || (j > 0 && b - rq_kb(K / 64, KS, j - 1, odd) < ST))
      throw std::runtime_error("rq: a K slice is shorter than the ring or the bounds do not pack");
    kgb |= (unsigned long long)b << (8 * j);
  }
  return kgb;
}

template <int ST, int FL>
void rq_launch(const void* x, const void* wrec, const int2* ent, void* out, void* ticket,
               int M, int N, int K, int KS, uint32_t base4, cudaStream_t stream) {
  constexpr bool SPL = FL & RQ_SPL;
  constexpr int SW = SPL ? ((FL >> 8) & 15) : ST, THREADS = (FL & RQ_384) ? 384 : 352, NT = rq_nt<FL>();
  constexpr int SMEM = (SPL ? ST * NT * 128 + SW * 8 * 1536 : ST * (NT * 128 + 8 * 1536)) + 1024 +
                       ((FL & RQ_SLAB) && (FL & RQ_STM) ? 2 * NT * 128 : 0) + (((FL >> RQ_ZLS) & 15) && (FL & RQ_ZLT) ? 32 : 0);
  if (M > NT || N % 128 || K % 128 || (M * N) % 8 || K / 64 / KS < 4)
    throw std::runtime_error("rq: shape does not divide into this variant's tiles");
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(rq_kernel<ST, FL>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 128, KS, 1);
  cfg.blockDim = dim3(THREADS, 1, 1);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = stream;
  static bool checked = false;
  if (!checked) {
    // The reduce waits for every CTA's ticket, so the whole grid must be resident at once.
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, rq_kernel<ST, FL>, THREADS, SMEM);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (occ * sms < (N / 128) * KS) throw std::runtime_error("rq: the grid is not one wave");
    checked = true;
  }
  const CUtensorMap xmap = (FL & RQ_X3D) ? rq_xmap3(x, M, K, NT) : rz_xmap(x, M, K, NT),
                    omap = rq_omap(out, M, N, FL & RQ_STM, NT);
  const cudaError_t err = cudaLaunchKernelEx(&cfg, rq_kernel<ST, FL>, xmap, omap, (const uint8_t*)wrec, ent,
      (bf16*)out, (unsigned long long*)ticket, M, N, K, base4, rq_kgb(K, KS, ST, (FL & RQ_ODD) ? 1 : 0));
  if (err != cudaSuccess) throw std::runtime_error(std::string("rq launch failed: ") + cudaGetErrorString(err));
}
"""

RZ_SIG = "(const void* x, const void* wrec, const void* esc, const int* eoff, void* out, int M, int N, int K, int S, uint32_t base4, cudaStream_t stream)"
RQ_SIG = "(const void* x, const void* wrec, const int2* ent, void* out, void* ticket, int M, int N, int K, int KS, uint32_t base4, cudaStream_t stream)"


def _rz_wgmma(nt):
    """RzMma<nt>::run: the four k16 steps of one 64-k unit as RS wgmma in one asm statement (separate statements let
    ptxas copy each A quad into the same registers and wait after every HGMMA)."""
    nd = nt // 2
    d = ", ".join(f"%{i}" for i in range(nd))
    body = "".join(
        f'"wgmma.mma_async.sync.aligned.m64n{nt}k16.f32.bf16.bf16 {{{d}}}, '
        f'{{{", ".join(f"%{nd + 4 * j + q}" for q in range(4))}}}, %{nd + 16 + j}, p, 1, 1, 0;\\n"\n        '
        for j in range(4))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    ins = ", ".join([f'"r"(a[{j}].{c})' for j in range(4) for c in "xyzw"] + [f'"l"(desc + {2 * j})' for j in range(4)]
                    + ['"r"(1)'])
    return f"""
template <> struct RzMma<{nt}> {{
  static __device__ __forceinline__ void run(float (&d)[{nd}], const uint4 (&a)[4], uint64_t desc) {{
    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 20}, 0;\\n"
        {body}"}}\\n"
        : {outs}
        : {ins}
        : "memory");
  }}
}};
"""


def rz_source(nts=(16, 32, 128)):
    return RZ_CUDA.replace("RZ_WGMMA", "\n".join(_rz_wgmma(nt) for nt in nts))


def _rz_perm(device):
    """Record column v of a 64-k group -> the k it holds, so that Z12Record::frag<J> is the A fragment of k16 step J
    over k 16 J .. 16 J + 15 (lane t: k 16 J + 2 t, + 1 and 16 J + 8 + 2 t, + 1)."""
    v = torch.arange(64, device=device)
    half, t, j, e = v // 32, v % 32 // 8, v % 8 // 2, v % 2
    return 16 * j + 8 * half + 2 * t + e


def rz_pack(w, bm):
    """bf16 [N, K] -> pack_z12 of W with each 64-k group's columns permuted by _rz_perm (the exception list mapped
    back to true k), records reordered to [N / bm][K / 64][bm / 16][1536] so a stage's records are contiguous."""
    n, k = w.shape
    perm = _rz_perm(w.device)
    p = pack_z12(w.view(n, k // 64, 64)[:, :, perm].reshape(n, k))
    esc = p["esc"].clone()
    kv = esc[:, 0] & 0xFFFF
    esc[:, 0] = (esc[:, 0] & ~0xFFFF) | (kv // 64 * 64 + perm[kv % 64]).to(torch.int32)
    rec = p["w"].view(n // bm, bm // 16, k // 64, 1536).permute(0, 2, 1, 3).contiguous()
    return {"w": rec, "esc": esc, "eoff": p["eoff"], "base4": p["base4"], "emax": p["emax"], "nesc": p["nesc"]}


def rq_df(fl):
    """The record form of an rq FL: 2 the folded base, 1 the rotated code word, 0 the base's."""
    return 2 if fl & (1 << 19) else 1 if fl & (1 << 18) else 0


def rq_pack(w, ks_n, odd=0, df=0):
    """rz_pack's records at 128 rows per CTA, stage-major as [local stage][K slice][row tile][12 KB], plus, per consumer thread of the (N / 128) x ks_n grid, the weights
    outside the 12-bit window it holds: ent[tid][0..RQ_TMAX) = {stage << 8 | 2 J + h, the high-byte difference from the
    clamped weight to the true one at byte 2 half + e}, sorted by stage, the unused slots a sentinel key, at most two
    entries of one thread in one stage. K slices are two 64-k groups each,
    as the kernel cuts them. Thread (warp w, lane 4 g + t) of a CTA holds rows 16 w + g and + 8 at k = 16 J + 8 h +
    2 t + e of every stage, in A register J component (row half) + 2 h, BF16 half e."""
    n, k = w.shape
    p = rz_pack(w, 128)
    dev = w.device
    KG = k // 64
    nrt = n // 128
    bounds = torch.tensor([s_ * KG // ks_n if odd else 2 * (s_ * (KG // 2) // ks_n) for s_ in range(ks_n + 1)], device=dev)
    nst = [int(bounds[s_ + 1] - bounds[s_]) for s_ in range(ks_n)]
    rec = p["w"].view(nrt, KG, 8 * 1536)
    if df:
        # Byte j's bit 3 of every code word takes byte (j + 3) % 4's: weight i + 4's sign moves to byte (i + 1) % 4.
        rr = rec.view(nrt, KG, 8, 1536)
        q = rr[..., 1024:].reshape(nrt, KG, 8, 128, 4).to(torch.int32)
        q = (q & 0xF7) | (torch.roll(q, 1, -1) & 0x08)
        rec = torch.cat([rr[..., :1024], q.reshape(nrt, KG, 8, 512).to(torch.uint8)], -1).view(nrt, KG, 8 * 1536)
    smr = torch.zeros((max(nst), ks_n, nrt, 8 * 1536), dtype=rec.dtype, device=dev)
    for s_ in range(ks_n):
        smr[:nst[s_], s_] = rec[:, int(bounds[s_]):int(bounds[s_ + 1])].permute(1, 0, 2)
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    base = p["base4"] & 0xFF
    code = (((bits >> 8) & 0x7F) - base).clamp(0, 7)
    dbits = ((bits >> 15) << 15) | ((base + code) << 8) | (bits & 0xFF)
    r, kk = (dbits != bits).nonzero().unbind(1)
    assert bool((((bits ^ dbits)[r, kk]) & 0xFF == 0).all()), "clamping must leave the low byte"
    kl = kk % 64
    J, half, t, e = kl // 16, (kl % 16) // 8, (kl % 8) // 2, kl % 2
    hx = ((bits ^ dbits)[r, kk] >> 8).long()
    df2ok = True
    if df == 2:
        # The decode reads high byte - d with d = base % 8; the true weight times 4^-d keeps its low byte when its
        # exponent field stays at 1 or more, or when it is a zero.
        d = base % 8
        tb = bits[r, kk]
        ef = (tb >> 7) & 0xFF
        zero = (tb & 0x7FFF) == 0
        df2ok = bool(((ef - 2 * d >= 1) | zero).all()) and base - d >= 8
        sgn = (tb >> 15) << 7
        tgt = torch.where(zero, sgn, sgn | (((tb >> 8) & 0x7F) - d))
        hx = (tgt ^ ((dbits[r, kk] >> 8) - d)).long() & 0xFF
    xv = hx << (8 * (2 * half + e))
    xv = ((xv + 2 ** 31) % 2 ** 32 - 2 ** 31).to(torch.int32)
    split = torch.searchsorted(bounds, kk // 64, right=True) - 1
    stage = kk // 64 - bounds[split]
    rl = r % 128
    g, h = (rl % 16) % 8, (rl % 16) // 8
    cta = (r // 128) * ks_n + split
    tid = (cta * 8 + rl // 16) * 32 + 4 * g + t
    key = (stage << 8) | (2 * J + h)
    order = torch.argsort(tid * 65536 + key, stable=True)
    nthr = n // 128 * ks_n * 256
    count = torch.bincount(tid, minlength=nthr)
    off = torch.cat([count.new_zeros(1), torch.cumsum(count, 0)])
    slot = torch.arange(len(r), device=dev) - off[tid[order]]
    ent = torch.full((nthr * RQ_TMAX, 2), -1, dtype=torch.int64, device=dev)
    ent[:, 1] = 0
    keep = slot < RQ_TMAX
    ent[(tid[order] * RQ_TMAX + slot)[keep]] = torch.stack([key[order][keep], xv[order][keep].long()], 1)
    same = torch.bincount(tid * 64 + stage, minlength=1)
    return {"w": smr.contiguous(), "ent": ent.to(torch.int32).contiguous(), "base4": p["base4"], "nesc": len(r),
            "tmax": int(count.max()), "smax": int(same.max()), "exc_r": r, "exc_k": kk, "df2ok": df2ok}


RQ_TMAX = 4
RQ_ODD = 1 << 22


def _rq_key(layer, c):
    return (layer, c[1], 1 if c[0][1] & RQ_ODD else 0, rq_df(c[0][1]))


# rq kernel per exact (layer, m): (ST, FL), split KS; checked before RZ_TABLE. FL the forms of rq_kernel's RQ_* bits.
RQ_TABLE = {
    ("pooler", 128): ((6, 1174544392 | 1 << 18), 4),
    ("unpooler", 128): ((6, 1174544392 | 1 << 18), 2),
    ("qkv_gate", 128): ((6, 139272 | RQ_ODD), 7),
    ("qkv_gate", 32): ((6, 172040 | RQ_ODD), 7),
    ("pooler", 7): ((6, 1174544392 | 1 << 18), 4),
    ("unpooler", 65): ((6, 1174544392 | 1 << 18), 2),
    ("unpooler", 104): ((6, 1174544392 | 1 << 18), 2),
}
# Test shapes cut into the tiles of the (layer, m) entries above and T144_TABLE, so a test runs the same kernels and the
# same K-split partials as the shapes it covers. rq takes up to its tile's tokens and t144 exactly 256. Every unpooler
# piece is over 8 tokens, since up to 8 tokens the unpooler computes only its 1024-row slice.
TILE_SPLIT = {
    ("unpooler", 130): (65, 65),
    ("unpooler", 1000): (128,) * 7 + (104,),
    ("qkv_gate", 512): (256, 128, 32, 32, 32, 32),
}


# RS-wgmma 12-bit kernel per exact (layer, m), checked before TABLE: (BM, NT, ST, G, MINB, FL), split S.
RZ_TABLE = {
    ("pooler", 32): ((64, 32, 4, 4, 1, 1), 2),
    ("unpooler", 32): ((64, 32, 4, 4, 1, 1), 1),
}


# small variant: ("small", MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT), ("fma", MR, RB, NT, U, MINB) or
# ("row", THREADS, RPB, K, MINB); its index is the config id.
SMALL_VARIANTS = [
    ('row', 256, 1, 4096, 8),
    ('ztr', 256, 1, 512, 4096, 8, 8),
    ('ztr', 256, 1, 512, 8192, 4, 8),
    ('ztr', 128, 4, 256, 1024, 8, 4),
    ('ztr', 256, 2, 512, 8192, 4, 8, 6),
    ('ztr', 256, 2, 512, 8192, 4, 8, 6, 4),
    ('fma', 1, 1, 256, 8, 2, 1, 1),
    ('small', 8, 1, 1, 4, 8, True, True, 4, 4, 8),
    ('small', 16, 1, 1, 4, 8, True, True, 4, 4, 8),
    ('small', 32, 1, 1, 8, 8, True, True, 2, 1, 4),
    ('small', 8, 1, 1, 4, 8, True, True, 5, 2, 8),
    ('small', 16, 1, 1, 4, 8, True, True, 5, 2, 8),
    ('fmk', 8192, 256, 0, 0, 2),
    ('rpfs', 16),
    ('rpfs', 8),
    ('rpp', 8192),
]
# wgp variant: (RT, C, STAGES, N, MINB, HINT, S, KS, UNEVEN), TMA x + swizzled W + wgmma swap-AB with a compile-time
# split-K S over a cluster (the table's split must equal it), KS k per ring stage and the st.async push epilogue,
# rank 0 taking UNEVEN extra stages; its index is the config id.
WGP_VARIANTS = [
    (1, 1, 4, 32, 1, 1, 3, 128, 1),
]
# zfmt variant: (record, NW, STAGES, NB, OCC, RB, XRING, SCHED), record "b" BF16 or "z" lossless 12-bit; its index is the config id.
ZFMT_VARIANTS = [
    ('z', 16, 4, 1, 2, 1, False, 0),
    ('z', 4, 2, 1, 2, 1, False, 0),
    ('z', 8, 2, 1, 1, 1, True, 0),
    ('z', 4, 2, 1, 2, 1, True, 0),
    ('z', 8, 2, 1, 2, 1, False, 0),
    ('z', 16, 1, 1, 2, 1, False, 2),
    ('z', 16, 1, 1, 1, 1, False, 2),
    ('z', 4, 2, 2, 3, 1, False, 0),
    ('z', 8, 2, 2, 1, 1, True, 0),
    ('z', 4, 2, 2, 1, 1, False, 0),
    ('z', 4, 1, 4, 4, 1, True, 0),
]

# ksplit variant: (record, NW, NB, CL, ST, OCC), zfmt records split over a CL-CTA cluster along K, reduced through
# distributed shared memory, for qkv_gate at m 9 to 16; it is config id 100 + its index in the zfmt extension.
KSPLIT_VARIANTS = [
    ('z', 8, 2, 2, 1, 1),
]
# ksplit2 variant: (record, NW, NB, CL, ST, OCC, RB), the K split over RB 16-row blocks per CTA with half-record
# loads and a per-row (rowoff) exception correction, for the pooler at m 17 to 32; config id 200 + its index.
KSPLIT2_VARIANTS = [
    ('z', 7, 4, 2, 1, 2, 2),
]

# (layer, table m) -> (family, variant, split), or None for cuBLAS. Measured on H200 against cuBLAS.
TABLE = {
    ('o', 1): ('small', ('ztr', 128, 4, 256, 1024, 8, 4), 1),
    ('pooler', 1): ('small', ('ztr', 256, 1, 512, 8192, 4, 8), 1),
    ('qkv_gate', 1): ('small', ('ztr', 256, 1, 512, 8192, 4, 8), 1),
    ('router', 1): ('small', ('rpp', 8192), 1),
    ('unpooler', 1): ('small', ('ztr', 256, 1, 512, 4096, 8, 8), 1),
    ('o', 8): ('zfmt', ('z', 4, 2, 1, 2, 1, True, 0), 1),
    ('pooler', 8): ('zfmt', ('z', 8, 2, 1, 2, 1, False, 0), 1),
    ('qkv_gate', 8): ('zfmt', ('z', 16, 4, 1, 2, 1, False, 0), 1),
    ('router', 8): ('small', ('rpfs', 8), 8),
    ('unpooler', 8): ('zfmt', ('z', 16, 1, 1, 1, 1, False, 2), 1),
    ('o', 16): ('zfmt', ('z', 4, 2, 2, 3, 1, False, 0), 1),
    ('pooler', 16): ('zfmt', ('z', 8, 2, 2, 1, 1, True, 0), 1),
    ('qkv_gate', 16): ('ksplit', ('z', 8, 2, 2, 1, 1), 1),
    ('router', 16): ('small', ('rpfs', 16), 8),
    ('unpooler', 16): ('zfmt', ('z', 4, 2, 2, 1, 1, False, 0), 1),
    ('o', 32): None,
    ('pooler', 32): ('ksplit2', ('z', 7, 4, 2, 1, 2, 2), 1),
    ('qkv_gate', 32): ('wgp', (1, 1, 4, 32, 1, 1, 3, 128, 1), 3),
    ('router', 32): ('small', ('small', 32, 1, 1, 8, 8, True, True, 2, 1, 4), 4),
    ('unpooler', 32): ('zfmt', ('z', 4, 1, 4, 4, 1, True, 0), 1),
}
# A 12-bit zfmt entry runs only when its layer's largest per-16-row-block exception count is at most
# EMAX_MAX for that table m; otherwise the call takes FALLBACK (None is cuBLAS).
FALLBACK = {
    ('o', 1): None,
    ('pooler', 1): None,
    ('qkv_gate', 1): None,
    ('o', 8): None,
    ('pooler', 8): None,
    ('qkv_gate', 8): None,
    ('unpooler', 8): None,
    ('o', 16): None,
    ('pooler', 16): None,
    ('qkv_gate', 16): None,
    ('unpooler', 16): None,
    ('pooler', 32): None,
    ('unpooler', 32): None,
}
# The FMT 6 ztr entries (11-bit records, two rows a block, every out-of-window weight a u32 entry in the block's tail); a
# layer whose blocks would need more than 256 entries keeps its TABLE entry.
R11_TABLE = {
    ('pooler', 1): ('small', ('ztr', 256, 2, 512, 8192, 4, 8, 6, 4), 1),
    ('qkv_gate', 1): ('small', ('ztr', 256, 2, 512, 8192, 4, 8, 6), 1),
}
# Each R11_TABLE layer's block stride (two records and the tail) is padded to a multiple of these bytes.
R11_ALIGN = {
    ('pooler', 1): 16,
    ('qkv_gate', 1): 128,
}
# A ztr entry runs only when every row has at most its ES exception slots; otherwise its ZTR_FALLBACK entry.
ZTR_FALLBACK = {
    ('unpooler', 1): ('small', ('row', 256, 1, 4096, 8), 1),
    ('qkv_gate', 1): ('zfmt', ('z', 16, 1, 1, 2, 1, False, 2), 1),
    ('pooler', 1): ('zfmt', ('z', 8, 2, 1, 1, 1, True, 0), 1),
    ('o', 1): ('zfmt', ('z', 4, 2, 1, 2, 1, False, 0), 1),
}
UNPOOLER_SLICE = 1024  # the unpooler's output width up to 8 tokens
TABLE_MS = (1, 8, 16, 32)
# A Hopper TMA + wgmma GEMM per exact (layer, m) -> split, checked first. W is repacked so every (64-row
# tile, 64-k block) is one contiguous 8 KB TMA box; split-K runs across a (1, split) cluster.
TMA_TABLE = {
    ('pooler', 128): 2,
}
TMA_BM = 64
EMAX_MAX = {1: 192, 8: 64, 16: 64, 32: 40}
TABLE_MS = (1, 8, 16, 32)
# A Hopper TMA + wgmma GEMM per exact (layer, m) -> split, checked first. W is repacked so every (64-row
# tile, 64-k block) is one contiguous 8 KB TMA box; split-K runs across a (1, split) cluster.
TMA_TABLE = {}
TMA_BM = 64


def _tma_wgmma(bn):
    nreg = bn // 2
    regs = ", ".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return f"""
__device__ __forceinline__ void tp_wgmma_n{bn}(float* d, uint64_t da, uint64_t db) {{
    asm volatile(
        "{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 {{{regs}}}, %{nreg}, %{nreg + 1}, p, 1, 1, 0, 0;\\n}}\\n"
        : {outs}
        : "l"(da), "l"(db), "r"(1));
}}
"""


TMA_CUDA_SRC = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

__device__ __forceinline__ uint32_t tp_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void tp_mbar_init(uint64_t* bar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tp_smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void tp_mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(tp_smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tp_mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(tp_smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tp_mbar_wait(uint64_t* bar, int parity) {
    asm volatile(
        "{\n.reg .pred P1;\nLAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra.uni DONE;\nbra.uni LAB_WAIT;\nDONE:\n}\n" :: "r"(tp_smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tp_tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(tp_smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(tp_smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}

// K-major operand, 128-byte swizzle: rows of 128 bytes, 8-row atoms 1024 bytes apart.
__device__ __forceinline__ uint64_t tp_make_desc(const void* p) {
    uint64_t d = 0;
    d |= (uint64_t)((tp_smem_u32(p) & 0x3FFFF) >> 4);
    d |= (uint64_t)(16 >> 4) << 16;
    d |= (uint64_t)(1024 >> 4) << 32;
    d |= 1ull << 62;
    return d;
}
__device__ __forceinline__ void tp_wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void tp_wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void tp_wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

WGMMA_FNS

__device__ __forceinline__ void tp_store_bf16x4(__nv_bfloat16* dst, float4 v) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<uint32_t*>(&lo), *reinterpret_cast<uint32_t*>(&hi));
}

constexpr int BM = 64, BN = 128, BK = 64, STAGES = 8;
constexpr int WN = BN / 2;              // tokens per consumer warpgroup
constexpr int A_BYTES = BM * BK * 2;
constexpr int B_BYTES = BN * BK * 2;
constexpr int STAGE = A_BYTES + B_BYTES;
constexpr int RS = BM + 4;              // partial row stride in floats: keeps the fragment stores conflict-free
constexpr int Q = BM / 4;               // float4 groups per token row

__global__ void __launch_bounds__(384, 1) tma_proj_kernel(
    const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap xmap,
    __nv_bfloat16* __restrict__ out, int m, int n, int kb_total) {
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    __shared__ __align__(8) uint64_t full[STAGES], empty[STAGES], recvbar;

    const int wg = threadIdx.x / 128, tid = threadIdx.x % 128;
    const int split = gridDim.y, rank = blockIdx.y;
    const int kb0 = rank * kb_total / split, kb1 = (rank + 1) * kb_total / split;
    const int nkb = kb1 - kb0;
    const int row0 = blockIdx.x * BM;

    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES; s++) { tp_mbar_init(&full[s], 1); tp_mbar_init(&empty[s], 2); }
        tp_mbar_init(&recvbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    // Peers may signal recvbar only once it is initialized; the matching wait comes before the pushes.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    float acc[WN / 2];
    if (wg == 0) {
        if (tid == 0) {
            for (int i = 0, s = 0, lap = 0; i < nkb; i++) {
                if (lap > 0) tp_mbar_wait(&empty[s], (lap - 1) & 1);
                tp_mbar_expect_tx(&full[s], STAGE);
                uint8_t* base = smem + s * STAGE;
                tp_tma_load_2d(base, &wmap, &full[s], 0, (blockIdx.x * kb_total + kb0 + i) * BM);
                tp_tma_load_2d(base + A_BYTES, &xmap, &full[s], (kb0 + i) * BK, 0);
                if (++s == STAGES) { s = 0; lap++; }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < WN / 2; j++) acc[j] = 0.f;
        const int b_off = (wg - 1) * WN * 128;
        for (int i = 0, s = 0, lap = 0, prev = 0; i < nkb; i++) {
            tp_mbar_wait(&full[s], lap & 1);
            const uint8_t* a = smem + s * STAGE;
            const uint8_t* b = smem + s * STAGE + A_BYTES + b_off;
            tp_wgmma_fence();
#pragma unroll
            for (int kk = 0; kk < BK / 16; kk++) tp_wgmma_n64(acc, tp_make_desc(a + kk * 32), tp_make_desc(b + kk * 32));
            tp_wgmma_commit();
            tp_wgmma_wait<1>();
            if (i > 0 && tid == 0) tp_mbar_arrive(&empty[prev]);
            prev = s;
            if (++s == STAGES) { s = 0; lap++; }
        }
        tp_wgmma_wait<0>();
    }
    __syncthreads();  // the ring is drained: it becomes this CTA's partial buffer

    float* red = reinterpret_cast<float*>(smem);  // [BN][RS]: red[token * RS + row]
    if (wg > 0) {
        const int warp = tid / 32, lane = tid % 32;
        const int r = warp * 16 + lane / 4;
#pragma unroll
        for (int j = 0; j < WN / 8; j++) {
            const int c = (wg - 1) * WN + j * 8 + 2 * (lane & 3);
            red[c * RS + r] = acc[4 * j];
            red[(c + 1) * RS + r] = acc[4 * j + 1];
            red[c * RS + r + 8] = acc[4 * j + 2];
            red[(c + 1) * RS + r + 8] = acc[4 * j + 3];
        }
    }
    __syncthreads();

    // Push: the rows of tokens owner o sums go to o's receive slots, which sit past the ring.
    const int t0 = rank * m / split, t1 = (rank + 1) * m / split;
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    const int tmax = (m + split - 1) / split;
    float* recv = reinterpret_cast<float*>(smem + STAGES * STAGE);
    const uint32_t recv_s = tp_smem_u32(recv), bar_s = tp_smem_u32(&recvbar);
    for (int i = 1; i < split; i++) {
        const int o = (rank + i) % split;
        const int ot0 = o * m / split, ot1 = (o + 1) * m / split;
        const int slot = rank < o ? rank : rank - 1;
        uint32_t rbase, rbar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rbase) : "r"(recv_s), "r"(o));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rbar) : "r"(bar_s), "r"(o));
        for (int idx = threadIdx.x; idx < (ot1 - ot0) * Q; idx += 384) {
            const int tl = idx / Q, q = idx % Q;
            const float4 v = *reinterpret_cast<const float4*>(red + (ot0 + tl) * RS + q * 4);
            const uint32_t dst = rbase + ((slot * tmax + tl) * RS + q * 4) * 4;
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                         :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
        }
    }
    if (threadIdx.x == 0) tp_mbar_expect_tx(&recvbar, (split - 1) * (t1 - t0) * Q * 16);
    tp_mbar_wait(&recvbar, 0);
    for (int idx = threadIdx.x; idx < (t1 - t0) * Q; idx += 384) {
        const int tl = idx / Q, q = idx % Q;
        float4 sum = *reinterpret_cast<const float4*>(red + (t0 + tl) * RS + q * 4);
        for (int b = 0; b < split - 1; b++) {
            const float4 v = *reinterpret_cast<const float4*>(recv + (b * tmax + tl) * RS + q * 4);
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
        tp_store_bf16x4(out + (size_t)(t0 + tl) * n + row0 + q * 4, sum);
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 tp_encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), 12000, cudaEnableDefault, &q);
        if (q != cudaDriverEntryPointSuccess) throw std::runtime_error("cuTensorMapEncodeTiled not found");
    }
    return fn;
}

static CUtensorMap tp_make_map(const void* ptr, int rows, int cols, int box_rows) {
    CUtensorMap map;
    cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = tp_encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
    return map;
}

// x: [m, k] bfloat16 with 96 < m <= 128; wp: W packed as [n / 64, k / 64, 64, 64]; out: [m, n].
void tma_launch(const void* x, const void* wp, void* out, int m, int n, int k, int split, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(tma_proj_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 231424);
        configured = true;
    }
    const int recv = (split - 1) * ((m + split - 1) / split) * RS * 4;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / BM, split, 1);
    cfg.blockDim = dim3(384, 1, 1);
    cfg.dynamicSmemBytes = STAGES * STAGE + recv + 1024;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = split;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const CUtensorMap wmap = tp_make_map(wp, n * (k / 64), 64, BM);
    const CUtensorMap xmap = tp_make_map(x, m, k, BN);
    cudaError_t err = cudaLaunchKernelEx(&cfg, tma_proj_kernel, wmap, xmap, (__nv_bfloat16*)out, m, n, k / 64);
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("tma_proj launch failed: ") + cudaGetErrorString(err));
    }
}
"""

TMA_CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void tma_launch(const void* x, const void* wp, void* out, int m, int n, int k, int split, cudaStream_t stream);

void tma_proj(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t split) {
    tma_launch(x.data_ptr(), wp.data_ptr(), out.data_ptr(), x.size(0), out.size(1), x.size(1), split,
              at::cuda::getCurrentCUDAStream());
}
"""


def _tma_pack(w):
    """W [n, k] -> [n / 64, k / 64, 64, 64]: each (row tile, 64-k block) TMA box is 8 KB contiguous."""
    n, k = w.shape
    return w.view(n // TMA_BM, TMA_BM, k // 64, 64).permute(0, 2, 1, 3).contiguous()
# Large-m SM90 TMA + wgmma GEMM per exact (layer, m), checked first: (BN, KC, KB, ks, NWG, ZF), BN weight rows
# per CTA, KC the split-K cluster size, KB 64-wide K chunks per stage, ks the extra global split, NWG consumer
# warpgroups of 64 tokens each, ZF the router zeroing its own output under a cooperative launch (1 split 0 clears its
# tile and publishes a flag; 8 ZEROERS extra CTAs with no loads clear the output and publish it), CAT the router's
# hi and lo rows stacked along N in one wgmma.
LARGEM_TABLE = {
    ('qkv_gate', 128): (64, 3, 1, 1, 2, False, False),
    ('router', 32): (32, 1, 1, 16, 1, 8, True),
    ('router', 128): (64, 1, 1, 16, 1, 1, True),
    ('router', 256): (64, 1, 1, 8, 1, True, True),
}
# (layer, m) on swapk::kern, checked before LARGEM_TABLE; weights packed by swap_pack.
LARGEM_SWAP = {('o', 128)}

LARGEM_CUDA = r"""
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r;
}
__device__ __forceinline__ void tma_load(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ uint64_t desc32(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t desc(const void* p) {
  uint64_t a = smem_u32(p);
  return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void red4(float* d, float4 v) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void red2(float* d, float a, float b) {
  asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(d), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ void st_release(int* p, int v) { asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <int BN> struct Mma;
WGMMA_STRUCTS

// ZF 8 clears the router's output from ZEROERS CTAs launched after the adders, one per SM the 128-CTA grids leave empty.
constexpr int ZEROERS = 4;

// The first column group rank q owns: group g belongs to rank g * KC / NG.
template <int NG, int KC> __device__ __forceinline__ int first_group(int q) { return (q * NG + KC - 1) / KC; }

template <int BN, int STAGES, int KC, int KB, bool TWO_W, int NWG, int ZF, bool CAT, int CM = 0, int CN = 0, int CK = 0, int CKS = 0>
__global__ void __launch_bounds__(128 * (1 + NWG), 1) proj_kernel(
    const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tw2,
    void* __restrict__ out, int M, int N, int ktiles, int per, int ks, int* __restrict__ sync, bool pdl) {
  // The entry's shape and K split, fixed at compile time.
  if constexpr (CM > 0) { M = CM; N = CN; ktiles = CK / (64 * KB); per = (ktiles + KC * CKS - 1) / (KC * CKS); ks = CKS; }
  static_assert(!ZF || (TWO_W && KC == 1), "zfill is the KC 1 router path");
  static_assert(!CAT || (TWO_W && KC == 1), "CAT is the KC 1 router path");
  static_assert(NWG == 2 || KC == 1, "the cluster reduction assumes 128-token tiles");
  static_assert(KC == 1 || !TWO_W, "the cluster reduction writes BF16");
  constexpr int BM = 64 * NWG;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int NB = TWO_W ? 2 : 1;
  constexpr int STAGE_BYTES = KB * (A_BYTES + NB * B_BYTES);
  constexpr int W_OFF = KB * A_BYTES;
  // CAT: the accumulator holds BN hi columns then BN lo columns.
  constexpr int NOUT = BN / 2;
  constexpr int NACC = CAT ? BN : BN / 2;
  // Cluster reduction: the tile's NG groups of 8 columns are owned by the KC ranks in contiguous runs
  // (group g by rank g * KC / NG); every rank pushes the groups it does not own into the owner's receive
  // slots, one float4 per thread and group, so the owner adds them in its own fragment layout.
  constexpr int NG = BN / 8;
  constexpr int GMAX = (NG + KC - 1) / KC;
  constexpr int RED_OFF = STAGES * STAGE_BYTES;
  constexpr int RED_BYTES = KC > 1 ? (KC - 1) * GMAX * 256 * 16 : 0;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + RED_OFF + RED_BYTES);
  uint64_t* empty = full + STAGES;
  uint64_t* recv = empty + STAGES;
  // Router split-K without a zeroing launch: split 0 zeroes its tile at start and publishes a flag;
  // every split adds into out after the flag, which producer warp 1 acquires during the mainloop and hands to the
  // consumers through barrier 3. sync: a never-reset arrival count per (m, n) tile, then
  // a flag per tile. Launches are stream-ordered, so the ks CTAs of a tile in one call share
  // arrival / ks as their epoch, and split 0 publishes epoch + 1. The spin needs every CTA resident,
  // which the cooperative launch guarantees or refuses.
  constexpr bool zfill = ZF;
  __shared__ int epoch_s;
  // ZF 8 launches a 1-D grid of tiles x ks adders in the 3-D grid's order, then the ZEROERS zeroer CTAs.
  int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z, gx = gridDim.x, gy = gridDim.y;
  if constexpr (ZF == 8) {
    gx = (M + BM - 1) / BM;
    gy = N / BN;
    const int lin = blockIdx.x;
    if (lin >= gx * gy * ks) {
      // A zeroer CTA has no loads, so its release waits only on its own zero stores.
      PDL_WAIT();
      const int total = M * N / 4, chunk = (total + ZEROERS - 1) / ZEROERS, z = lin - gx * gy * ks;
      for (int idx = z * chunk + threadIdx.x; idx < min(total, (z + 1) * chunk); idx += blockDim.x)
        reinterpret_cast<float4*>(out)[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
      __syncthreads();
      if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(sync + 1) : "memory");
      return;
    }
    const int lx = __ffs(gx) - 1, ly = __ffs(gy) - 1;
    bx = lin & (gx - 1); by = (lin >> lx) & (gy - 1); bz = lin >> (lx + ly);
  }
  const int tile = by * gx + bx;
  int* flag = sync + gx * gy + tile;

  const int wg = threadIdx.x / 128;
  const int t = threadIdx.x % 128;
  const int cz = KC > 1 ? cluster_rank() : 0;
  const int n0 = by * BN, m0 = bx * BM;
  const int k_step0 = bz * per;
  const int nsteps = min(per, ktiles - k_step0);
  constexpr int WR = CAT ? 2 * BN : BN;
  const int wrow = by * ktiles * KB * WR;
  const int pre = min(STAGES, nsteps);
  const bool x_early = !(OKC_PDL && pdl);

  // The thread that initializes the barriers fills the whole ring before the block barrier, so the first
  // weight and x reads leave in the kernel's first instructions. With pdl only the weights go early.
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tw) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NWG); }
    if constexpr (KC > 1) {
      mbar_init(recv, 1);
      mbar_expect_tx(recv, (KC - 1) * (first_group<NG, KC>(cz + 1) - first_group<NG, KC>(cz)) * 256 * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < pre; ++i) {
      mbar_expect_tx(&full[i], STAGE_BYTES);
      const int kt = k_step0 + i;
      tma_load(smem + i * STAGE_BYTES + W_OFF, &tw, &full[i], 0, wrow + kt * KB * WR);
      if (TWO_W && !CAT) tma_load(smem + i * STAGE_BYTES + W_OFF + KB * B_BYTES, &tw2, &full[i], 0, wrow + kt * KB * BN);
      if (x_early) {
#pragma unroll
        for (int kc = 0; kc < KB; ++kc) tma_load(smem + i * STAGE_BYTES + kc * A_BYTES, &tx, &full[i], (kt * KB + kc) * 64, m0);
      }
    }
  }
  __syncthreads();
  // Relaxed: the barrier inits are ordered by their fence, and a release here waits on the ring fill just issued.
  if constexpr (KC > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  PDL_TRIGGER();

  if (wg == 0) {
    // One consumer warpgroup leaves the 256-thread register pool roomy enough without rebalancing.
    if constexpr (NWG == 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (t == 0) {
      PDL_WAIT();
      if (!x_early) {
        for (int i = 0; i < pre; ++i) {
          const int kt = k_step0 + i;
#pragma unroll
          for (int kc = 0; kc < KB; ++kc) tma_load(smem + i * STAGE_BYTES + kc * A_BYTES, &tx, &full[i], (kt * KB + kc) * 64, m0);
        }
      }
      for (int i = pre; i < nsteps; ++i) {
        int s = i % STAGES;
        mbar_wait(&empty[s], ((i / STAGES) & 1) ^ 1);
        mbar_expect_tx(&full[s], STAGE_BYTES);
        uint8_t* st = smem + s * STAGE_BYTES;
        int kt = k_step0 + i;
#pragma unroll
        for (int kc = 0; kc < KB; ++kc) tma_load(st + kc * A_BYTES, &tx, &full[s], (kt * KB + kc) * 64, m0);
        tma_load(st + W_OFF, &tw, &full[s], 0, wrow + kt * KB * WR);
        if (TWO_W && !CAT) tma_load(st + W_OFF + KB * B_BYTES, &tw2, &full[s], 0, wrow + kt * KB * BN);
      }
    } else if (ZF == 1 && t >= 32) {
      // Warps 1-3 of the producer warpgroup are otherwise idle, so the zeroing and the flag wait overlap the mainloop.
      PDL_WAIT();
      if (t == 32) epoch_s = atomicAdd(sync + tile, 1) / ks;
      if (bz == 0) {
        const int rows = min(BM, M - m0);
        for (int idx = t - 32; idx < rows * BN / 4; idx += 96)
          *reinterpret_cast<float4*>(static_cast<float*>(out) + (size_t)(m0 + idx / (BN / 4)) * N + n0 + (idx % (BN / 4)) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        // The release after the barrier is cumulative over the 96 threads' zero stores; a fence per thread would
        // wait for each thread's acknowledgements, which queue behind the CTA's own TMA stream.
        named_sync(2, 96);
        if (t == 32) st_release(flag, epoch_s + 1);
      }
      if (t == 32) while (ld_acquire(flag) != epoch_s + 1) {}
      named_arrive(3, 96 + 128 * NWG);
    } else if (ZF == 8 && t >= 32) {
      if (t == 32) {
        PDL_WAIT();
        const int epoch = atomicAdd(sync, 1) / (gx * gy * ks);
        while (ld_acquire(sync + 1) < ZEROERS * (epoch + 1)) {}
      }
      named_arrive(3, 96 + 128 * NWG);
    }
  } else {
    if constexpr (NWG == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    // At router m 32 (CM 32) the descriptors' shared base is a warp-uniform 32-bit address, so ptxas forms every wgmma
    // descriptor on the uniform datapath (UIADD3) rather than in vector registers moved by R2UR before each HGMMA; the
    // other instances keep the generic pointer and v45's code.
    constexpr bool D32 = CM == 32;
    const int c = D32 && NWG == 1 ? 0 : wg - 1;
    uint32_t sb = 0;
    if constexpr (D32) sb = __shfl_sync(0xffffffffu, smem_u32(smem), 0);
    float acc[NACC];
#pragma unroll
    for (int j = 0; j < NACC; ++j) acc[j] = 0.f;
    for (int i = 0; i < nsteps; ++i) {
      int s = i % STAGES;
      mbar_wait(&full[s], (i / STAGES) & 1);
      uint8_t* st = smem + s * STAGE_BYTES;
      const uint32_t st32 = sb + s * STAGE_BYTES;
      auto dsc = [&](int off) { if constexpr (D32) return desc32(st32 + off); else return desc(st + off); };
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4 * KB; ++kk) {
        const int kc = kk / 4, ko = (kk % 4) * 32;
        uint64_t da = dsc(kc * A_BYTES + c * 64 * 128 + ko);
        if constexpr (CAT) {
          Mma<2 * BN>::run(acc, da, dsc(W_OFF + kc * 2 * B_BYTES + ko));
        } else {
          Mma<BN>::run(acc, da, dsc(W_OFF + kc * B_BYTES + ko));
          if (TWO_W) Mma<BN>::run(acc, da, dsc(W_OFF + (KB + kc) * B_BYTES + ko));
        }
      }
      wg_commit();
      wg_wait<1>();
      if (i > 0 && t == 0) mbar_arrive(&empty[(i - 1) % STAGES]);
    }
    wg_wait<0>();
    PDL_WAIT();  // before any global store

    const int warp = t / 32, lane = t % 32;
    const int row0 = c * 64 + warp * 16 + lane / 4;
    const int col0 = (lane % 4) * 2;
    // smem is aligned through an integer, so a plain pointer into it compiles to generic accesses that
    // serialize behind each other; the epilogues address shared memory explicitly.
    const uint32_t sbase = smem_u32(smem);
    if (!TWO_W) {
      if constexpr (KC > 1) {
        // The start-up cluster arrive has completed once every peer's receive barrier is initialized.
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        const uint32_t rbar = smem_u32(recv);
#pragma unroll
        for (int g = 0; g < NG; ++g) {
          const int q = g * KC / NG;
          if (q == cz) continue;
          const int slot = ((cz < q ? cz : cz - 1) * GMAX + g - first_group<NG, KC>(q)) * 256 + c * 128 + t;
          uint32_t ra, rb;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(sbase + RED_OFF + slot * 16), "r"(q));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(rbar), "r"(q));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(ra), "f"(acc[4 * g]), "f"(acc[4 * g + 1]), "f"(acc[4 * g + 2]), "f"(acc[4 * g + 3]), "r"(rb) : "memory");
        }
        mbar_wait(recv, 0);
#pragma unroll
        for (int g = 0; g < NG; ++g) {
          if (g * KC / NG != cz) continue;
#pragma unroll
          for (int q = 0; q < KC - 1; ++q) {
            float4 p;
            asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(p.x), "=f"(p.y), "=f"(p.z), "=f"(p.w)
                         : "r"(sbase + RED_OFF + ((q * GMAX + g - first_group<NG, KC>(cz)) * 256 + c * 128 + t) * 16) : "memory");
            acc[4 * g] += p.x; acc[4 * g + 1] += p.y; acc[4 * g + 2] += p.z; acc[4 * g + 3] += p.w;
          }
        }
      }
      // The owned groups go through shared memory as BF16 rows padded by 16 bytes (conflict-free fragment
      // writes), then out as whole 16-byte row segments.
      constexpr int RS = BN * 2 + 16;
      named_sync(1, 128 * NWG);
#pragma unroll
      for (int g = 0; g < NG; ++g) {
        if (g * KC / NG != cz) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * g + 2 * h], acc[4 * g + 2 * h + 1]);
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(sbase + (uint32_t)((row0 + 8 * h) * RS + (g * 8 + col0) * 2)),
                       "r"(*reinterpret_cast<uint32_t*>(&v)) : "memory");
        }
      }
      named_sync(4 + c, 128);
#pragma unroll
      for (int idx = t; idx < 64 * NG; idx += 128) {
        const int r = c * 64 + idx / NG, v = idx % NG;
        if (v * KC / NG == cz && m0 + r < M) {
          uint4 q;
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                       : "r"(sbase + (uint32_t)(r * RS + v * 16)) : "memory");
          *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(out) + (size_t)(m0 + r) * N + n0 + v * 8) = q;
        }
      }
    } else {
      if (zfill) named_sync(3, 96 + 128 * NWG);
#pragma unroll
      for (int j = 0; j < NOUT; j += 2) {
        int r = m0 + row0 + 8 * ((j / 2) % 2);
        size_t o = (size_t)r * N + n0 + (j / 4) * 8 + col0;
        if (r >= M) continue;
        float a0 = acc[j], a1 = acc[j + 1];
        if constexpr (CAT) { a0 += acc[j + NOUT]; a1 += acc[j + 1 + NOUT]; }
        if (ks > 1) red2(static_cast<float*>(out) + o, a0, a1);
        else *reinterpret_cast<float2*>(static_cast<float*>(out) + o) = make_float2(a0, a1);
      }
    }
  }
  if constexpr (KC > 1) {
    if (wg == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}

// o m 128 with the operands swapped: 64 weight rows are the wgmma M side (A from shared memory) and the 128 tokens N
// (x as B), so one consumer warpgroup reads 6 KB of operands per k16 step where the token-major tile reads 8 KB. The
// weights come prepacked by swap_pack, one contiguous 16 KB bulk copy per 128-wide K step under evict_first; x comes
// by the tensor map with no L2 policy. The tile leaves as two 64-token halves, each transposed by stmatrix into a
// 128B-swizzled tile in the drained ring and stored by one TMA store as soon as it is staged (the padded tile stored by
// all 256 threads read 0.29 us slower).
namespace swapk {
constexpr int ST = 4, STEPS = 8, WB = 64 * 128 * 2, SB = WB + 128 * 128 * 2;
constexpr int SMEM = ST * SB + 2 * ST * 8 + 1024;
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void bar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void bar_tx(uint32_t b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred P;\nSWAP_W:\nmbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n@!P bra SWAP_W;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ uint64_t desc(uint32_t a) { return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
__device__ __forceinline__ void mma(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]) : "l"(a), "l"(b));
}

// Accumulator groups 8h to 8h + 7 (tokens 64h on) into the swizzled tile at stg, then one TMA store of the half.
__device__ __forceinline__ void half(const float* acc, int h, uint32_t stg, const CUtensorMap* to, int col, int t) {
  const int warp = t / 32, lane = t % 32;
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    // Matrix h of group g holds weight rows warp * 16 + 8h by tokens 8g; stmatrix.trans stores it as 8 token rows.
    const int r = g * 8 + (lane & 7), ch = warp * 2 + ((lane >> 3) & 1), a = 4 * (8 * h + g);
    __nv_bfloat162 lo = __floats2bfloat162_rn(acc[a], acc[a + 1]), hi = __floats2bfloat162_rn(acc[a + 2], acc[a + 3]);
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                 :: "r"(stg + r * 128 + ((ch ^ (r & 7)) << 4)), "r"(*reinterpret_cast<uint32_t*>(&lo)), "r"(*reinterpret_cast<uint32_t*>(&hi)) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (t == 0) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" :: "l"(to), "r"(col), "r"(64 * h), "r"(stg) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
}

__global__ void __launch_bounds__(256, 1) kern(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap to,
                                               const uint8_t* __restrict__ wp) {
  extern __shared__ __align__(1024) uint8_t raw[];
  const uint32_t s0 = (sa(raw) + 1023) & ~1023u;
  const uint32_t full = s0 + ST * SB, empty = full + ST * 8;
  const int tid = threadIdx.x, wg = tid / 128, t = tid % 128, nt = blockIdx.x;
  uint64_t pw;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  auto issue = [&](int i) {
    const uint32_t st = s0 + (i % ST) * SB, fb = full + (i % ST) * 8;
    bar_tx(fb, SB);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(st), "l"(wp + ((size_t)nt * STEPS + i) * WB), "r"(WB), "r"(fb), "l"(pw) : "memory");
#pragma unroll
    for (int kc = 0; kc < 2; ++kc)
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
                   :: "r"(st + WB + kc * 16384), "l"(&tx), "r"(fb), "r"((2 * i + kc) * 64), "r"(0) : "memory");
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&to) : "memory");
    for (int s = 0; s < ST; ++s) { bar_init(full + s * 8, 1); bar_init(empty + s * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    PDL_WAIT();
    for (int i = 0; i < ST; ++i) issue(i);
  }
  __syncthreads();
  PDL_TRIGGER();
  if (wg == 0) {
    if (t == 0)
      for (int i = ST; i < STEPS; ++i) { bar_wait(empty + (i % ST) * 8, ((i / ST) - 1) & 1); issue(i); }
    return;
  }
  {
    float acc[64];
#pragma unroll
    for (int j = 0; j < 64; ++j) acc[j] = 0.f;
    // Rolled: the unrolled loop read 0.22 us slower at o m 128.
#pragma unroll 1
    for (int i = 0; i < STEPS; ++i) {
      const uint32_t st = s0 + (i % ST) * SB;
      bar_wait(full + (i % ST) * 8, (i / ST) & 1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) mma(acc, desc(st + (kk / 4) * 8192 + (kk % 4) * 32), desc(st + WB + (kk / 4) * 16384 + (kk % 4) * 32));
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (i > 0 && t == 0 && i - 1 + ST < STEPS) bar_arrive(empty + ((i - 1) % ST) * 8);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    // The ring is drained, so stage 0 holds both 8 KB staging tiles; rows past M are clipped by the tensor map.
    if (t == 0) PDL_WAIT();  // before any global store
    half(acc, 0, s0, &to, nt * 64, t);
    half(acc, 1, s0 + 8192, &to, nt * 64, t);
    if (t == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
}
}  // namespace swapk

static CUtensorMap make_map(void* ptr, uint64_t rows, uint64_t cols, uint64_t row_bytes, int box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {row_bytes};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, estr,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed");
  return m;
}

template <int BN, int STAGES, int KC, int KB, bool TWO_W, int NWG, int ZF, bool CAT, int CM = 0, int CN = 0, int CK = 0, int CKS = 0>
void launch(const void* x, int M, int K, int64_t xstride, const void* w, const void* w2, void* out, int64_t n, int64_t ks,
            int* sync, bool pdl, cudaStream_t stream) {
  int N = n;
  int ktiles = K / (64 * KB);
  int splits = KC * ks;
  int per = (ktiles + splits - 1) / splits;
  if (!(N % BN == 0 && K % (64 * KB) == 0 && per * (splits - 1) < ktiles && KB * BN * (CAT ? 2 : 1) <= 256 && (!ZF || ks > 1)))
    throw std::runtime_error("largem: shape");
  CUtensorMap tx = make_map(const_cast<void*>(x), M, K, (uint64_t)xstride * 2, 64 * NWG);
  CUtensorMap tw = make_map(const_cast<void*>(w), (uint64_t)N * K / 64 * (CAT ? 2 : 1), 64, 128, KB * BN * (CAT ? 2 : 1));
  CUtensorMap tw2 = make_map(const_cast<void*>(w2), (uint64_t)N * K / 64, 64, 128, KB * BN);
  constexpr int BM = 64 * NWG;
  constexpr int RING = STAGES * KB * (BM * 128 + (TWO_W ? 2 : 1) * BN * 128);
  constexpr int SMEM = RING + (KC > 1 ? (KC - 1) * ((BN / 8 + KC - 1) / KC) * 256 * 16 : 0) + (2 * STAGES + 1) * 8 + 1024;
  static_assert(BM * (BN * 2 + 16) <= RING, "the BF16 output tile reuses the ring");
  auto kern = proj_kernel<BN, STAGES, KC, KB, TWO_W, NWG, ZF, CAT, CM, CN, CK, CKS>;
  if (CM > 0 && (M != CM || N != CN || K != CK || ks != CKS)) throw std::runtime_error("largem: shape differs from the entry's constants");
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  cudaLaunchConfig_t cfg = {};
  // Token tiles fastest, so the CTAs that read one weight tile launch adjacent and share its L2 lines.
  if (ZF == 8) {
    const int gx = (M + BM - 1) / BM, gy = N / BN;
    if ((gx & (gx - 1)) || (gy & (gy - 1))) throw std::runtime_error("largem: ZF 8 needs a power-of-two grid");
  }
  cfg.gridDim = ZF == 8 ? dim3((M + BM - 1) / BM * (N / BN) * splits + ZEROERS) : dim3((M + BM - 1) / BM, N / BN, splits);
  cfg.blockDim = dim3(128 * (1 + NWG));
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  if (ZF) {
    // zfill CTAs spin on a flag another CTA of the grid publishes: the cooperative launch makes the
    // driver guarantee co-residency or refuse the launch.
    int occ = 0, sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 128 * (1 + NWG), SMEM);
    if ((int64_t)cfg.gridDim.x * cfg.gridDim.y * cfg.gridDim.z > (int64_t)occ * sms)
      throw std::runtime_error("largem: cooperative grid exceeds residency");
    attr[0].id = cudaLaunchAttributeCooperative;
    attr[0].val.cooperative = 1;
  } else {
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = KC;
  }
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  add_pdl(cfg, attr, pdl);
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tx, tw, tw2, out, M, N, ktiles, per, (int)ks, sync, pdl);
  if (e != cudaSuccess) throw std::runtime_error(std::string("largem launch failed: ") + cudaGetErrorString(e));
}
void swap_launch(const void* x, int M, int K, int64_t xstride, const void* w, void* out, int64_t n, bool pdl, cudaStream_t stream) {
  if (!(M <= 128 && K == 1024 && n == 8192)) throw std::runtime_error("largem swap: shape");
  CUtensorMap tx = make_map(const_cast<void*>(x), M, K, (uint64_t)xstride * 2, 128);
  CUtensorMap to = make_map(out, M, n, (uint64_t)n * 2, 64);
  cudaFuncSetAttribute(swapk::kern, cudaFuncAttributeMaxDynamicSharedMemorySize, swapk::SMEM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = swapk::SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  add_pdl(cfg, attr, pdl);
  cudaError_t e = cudaLaunchKernelEx(&cfg, swapk::kern, tx, to, static_cast<const uint8_t*>(w));
  if (e != cudaSuccess) throw std::runtime_error(std::string("largem swap launch failed: ") + cudaGetErrorString(e));
}
"""

LARGEM_WGMMA = r"""
template <> struct Mma<BN_> {
  __device__ __forceinline__ static void run(float* d, uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %NS, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64nBN_k16.f32.bf16.bf16 {REGS}, %NA, %NB, p, 1, 1, 0, 0;\n}\n"
                 : CONS : "l"(da), "l"(db), "r"(1));
  }
};
"""

LARGEM_SIG = '(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int64_t n, int64_t ks, torch::Tensor sync, bool pdl)'
LARGEM_RAW = ('(const void* x, int M, int K, int64_t xstride, const void* w, const void* w2, void* out, int64_t n, int64_t ks,'
              ' int* sync, bool pdl, cudaStream_t stream)')
LARGEM_SMEM_LIMIT = 227 * 1024


def largem_stages(bn, kb, two, nwg, kc):
    recv = (kc - 1) * -(-(bn // 8) // kc) * 256 * 16
    return min(8, (LARGEM_SMEM_LIMIT - 2048 - recv) // (kb * (64 * nwg * 128 + (2 if two else 1) * bn * 128)))


def largem_pack_cat(hi, lo, bn):
    """hi, lo [N, K] -> [N/bn * K/64 * 2 bn, 64]: tile (nt, kt) is its bn hi rows then its bn lo rows,
    from (nt * K/64 + kt) * 2 bn."""
    n, k = hi.shape
    tiles = [w.view(n // bn, bn, k // 64, 64).permute(0, 2, 1, 3) for w in (hi, lo)]
    return torch.stack(tiles, dim=2).contiguous().view(2 * n * k // 64, 64)


def swap_pack(w):
    """[8192, 1024] -> [128 tiles, 16 K chunks, 64 rows, 64]: the 16-byte chunks of row r permuted by r & 7 (the 128-byte
    swizzle the wgmma descriptor reads), so one (64-row tile, 128-wide K step) is 16 contiguous KB."""
    j = torch.arange(64, device=w.device)
    r = torch.arange(64, device=w.device)[:, None]
    src = (((j >> 3) ^ (r & 7)) << 3) | (j & 7)
    return w.view(128, 64, 16, 64).permute(0, 2, 1, 3).gather(3, src.expand(128, 16, 64, 64)).contiguous()


def largem_pack(w, bn):
    """[N, K] -> [N/bn * K/64 * bn, 64]: tile (nt, kt) is the bn rows from (nt * K/64 + kt) * bn."""
    n, k = w.shape
    return w.view(n // bn, bn, k // 64, 64).permute(0, 2, 1, 3).contiguous().view(n * k // 64, 64)
# cublasLt algorithm pinned per exact (layer, m), checked before TABLE: the operand layout, then (algo id, tile,
# stages, split-k, reduction scheme, CTA swizzle, custom option, inner shape, cluster shape). Layout tn reads W
# [n, k] with TRANSA T; nn reads the prepare-time K-major copy W^T [k, n] with TRANSA N; rownn reads x and W^T as
# row-order layouts. The router's entry is a (hi, lo) pair in tn, and lo runs with beta = 1 into hi's FP32 output.
LT_LAYOUTS = ("tn", "nn", "rownn")
LT_TABLE = {
    ('o', 32): ("tn", (66, 394, 35, 1, 0, 0, 7, 0, 5)),
    ('unpooler', 128): ("rownn", (66, 18, 35, 1, 0, 0, 4, 0, 2)),
    ('pooler', 128): ("rownn", (66, 15, 35, 1, 0, 0, 4, 0, 2)),
    ('pooler', 256): ("nn", (66, 18, 35, 1, 0, 0, 0, 0, 2)),
    ('unpooler', 256): ("nn", (66, 20, 35, 1, 0, 0, 4, 0, 2)),
}

LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <vector>

#define LT_CHECK(expr) do { cublasStatus_t s_ = (expr); TORCH_CHECK(s_ == CUBLAS_STATUS_SUCCESS, #expr, " -> ", (int)s_); } while (0)

// Every layout writes out [m, n] row-major. Layout 0 (tn): out^T = W x^T in column-major terms, A = W [n, k] row-major
// with transa T, B = x [m, k] row-major. Layout 1 (nn): A = W^T [k, n] row-major, read as column-major (n, k) with
// transa N. Layout 2 (rownn): row-order A = x [m, k], B = W^T [k, n], D [m, n], both ops N.
struct LtPlan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; int layout; };
static std::vector<LtPlan> lt_plans;

static LtPlan lt_descs(int64_t n, int64_t m, int64_t k, bool f32, int layout) {
    LtPlan p;
    p.layout = layout;
    const cublasOperation_t ta = layout == 0 ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
    const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;
    LT_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (layout == 2) {
        const cublasLtOrder_t row = CUBLASLT_ORDER_ROW;
        LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, m, k, k));
        LT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, n, n));
        LT_CHECK(cublasLtMatrixLayoutCreate(&p.c, ct, m, n, n));
        for (auto l : {p.a, p.b, p.c}) LT_CHECK(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof(row)));
    } else {
        if (layout == 0) LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, k, n, k));
        else LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, n, k, n));
        LT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k));
        LT_CHECK(cublasLtMatrixLayoutCreate(&p.c, ct, n, m, n));
    }
    return p;
}

static cublasStatus_t lt_algo(bool f32, const std::vector<int64_t>& c, cublasLtMatmulAlgo_t* algo) {
    const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;
    cublasStatus_t s = cublasLtMatmulAlgoInit(at::cuda::getCurrentCUDABlasLtHandle(), CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                              CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)c[0], algo);
    const cublasLtMatmulAlgoConfigAttributes_t attrs32[6] = {
        CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
        CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
    for (int i = 0; i < 6 && s == CUBLAS_STATUS_SUCCESS; i++) {
        const uint32_t v = (uint32_t)c[1 + i];
        s = cublasLtMatmulAlgoConfigSetAttribute(algo, attrs32[i], &v, sizeof(v));
    }
    const cublasLtMatmulAlgoConfigAttributes_t attrs16[2] = {CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
    for (int i = 0; i < 2 && s == CUBLAS_STATUS_SUCCESS; i++) {
        const uint16_t v = (uint16_t)c[7 + i];
        s = cublasLtMatmulAlgoConfigSetAttribute(algo, attrs16[i], &v, sizeof(v));
    }
    return s;
}

int64_t lt_plan(int64_t n, int64_t m, int64_t k, bool f32, int64_t layout, std::vector<int64_t> cfg) {
    LtPlan p = lt_descs(n, m, k, f32, (int)layout);
    LT_CHECK(lt_algo(f32, cfg, &p.algo));
    lt_plans.push_back(p);
    return (int64_t)lt_plans.size() - 1;
}

// w is W [n, k] for layout 0 and W^T [k, n] for layouts 1 and 2.
void lt_run(int64_t plan, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, double beta) {
    const LtPlan& p = lt_plans[plan];
    const float alpha = 1.f, b = (float)beta;
    const void* pa = p.layout == 2 ? x.data_ptr() : w.data_ptr();
    const void* pb = p.layout == 2 ? w.data_ptr() : x.data_ptr();
    LT_CHECK(cublasLtMatmul(at::cuda::getCurrentCUDABlasLtHandle(), p.op, &alpha, pa, p.a, pb, p.b,
                            &b, out.data_ptr(), p.c, out.data_ptr(), p.c, &p.algo, ws.data_ptr(), ws.numel(),
                            at::cuda::getCurrentCUDAStream()));
}
"""


def _targs(v):
    return ", ".join(("true" if a else "false") if isinstance(a, bool) else str(a) for a in v)


def _load(**kw):
    """load_inline without its implicit torch headers in the CUDA sources, so nvcc's host pass never parses ATen; that
    parse, once per extension, was most of a cold four-core prepare. The C++ bindings still include torch/extension.h."""
    cpp = kw.pop("cpp_sources")
    return load_inline(cpp_sources=["#include <torch/extension.h>"] + (cpp if isinstance(cpp, list) else [cpp]),
                       no_implicit_headers=True, **kw)


def ztr_pack(w, kw, es):
    """bf16 [N, K] -> the ztr records [N, 3K/2] (per row: low bytes, then code bytes, each in slice-lane order) and
    ES exception slots per row {k, fp32 delta bits}, zero-padded. A slice of kw k splits as (h, g, t, s, i): segment
    8h + g, lane 4g + t, mma step s, weight i; lane (g, t) loads its step-s low bytes for h 0 and 1, then its code
    word for step s, whose byte i holds (h 0) sign << 7 | code and (h 1) sign << 3 | code << 4. The window base
    minimizes the largest per-row exception count; emax is that count. Decode and reconstruction are verified."""
    n, k = w.shape
    S = kw // 256
    split = (n, k // kw, 2, 8, 4, S, 4)
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    e7 = (bits >> 8) & 0x7F
    rows_e = torch.arange(n, device=w.device)[:, None] * 128 + e7
    hist = torch.bincount(rows_e.flatten(), minlength=n * 128).view(n, 128)
    below = torch.cat([hist.new_zeros(n, 1), hist.cumsum(1)], 1)
    outside = k - (below[:, 8:] - below[:, :-8])
    base = int((outside.max(0).values * (n * k + 1) + outside.sum(0)).argmin())
    code = (e7 - base).clamp(0, 7)
    sign = bits >> 15
    low = bits & 0xFF
    dbits = (sign << 15) | ((base + code) << 8) | low
    rows, ks = (dbits != bits).nonzero().unbind(1)
    dec = torch.where(dbits >= 32768, dbits - 65536, dbits).to(torch.int16).view(torch.bfloat16)
    exact = w[rows, ks].double() - dec[rows, ks].double()
    first = exact.float()
    second = (exact - first.double()).float()
    two = second != 0
    rows, ks, vals = torch.cat([rows, rows[two]]), torch.cat([ks, ks[two]]), torch.cat([first, second[two]])
    order = torch.argsort(rows * k + ks, stable=True)
    rows, ks, vals = (a[order] for a in (rows, ks, vals))
    count = torch.bincount(rows, minlength=n)
    emax = int(count.max()) if len(rows) else 0
    slots = torch.zeros((n, es, 2), dtype=torch.int32, device=w.device)
    if emax <= es:
        start = torch.cumsum(count, 0) - count
        pos = torch.arange(len(rows), device=w.device) - start[rows]
        slots[rows, pos, 0] = ks.int()
        slots[rows, pos, 1] = vals.view(torch.int32)
    lows = low.view(split).permute(0, 1, 3, 4, 5, 2, 6).reshape(n, k)
    nib = ((sign << 3) | code).view(split)
    qb = (((nib[:, :, 0] >> 3) << 7) | (nib[:, :, 0] & 7) | ((nib[:, :, 1] >> 3) << 3) | ((nib[:, :, 1] & 7) << 4)).reshape(n, k // 2)
    rec = torch.cat([lows, qb], 1).to(torch.uint8).contiguous()
    r = rec.int()
    lo_back = r[:, :k].view(n, k // kw, 8, 4, S, 2, 4).permute(0, 1, 5, 2, 3, 4, 6).reshape(n, k)
    qq = r[:, k:].view(n, k // kw, 8, 4, S, 4)
    nb = torch.stack([((qq >> 7) << 3) | (qq & 7), (((qq >> 3) & 1) << 3) | ((qq >> 4) & 7)], 2).reshape(n, k)
    if not torch.equal(((nb >> 3) << 15) | ((base + (nb & 7)) << 8) | lo_back, dbits):
        raise ValueError("ztr records do not decode to the clamped weights")
    recon = dec.double().index_put_((rows, ks), vals.double(), accumulate=True)
    if not torch.equal(recon, w.double()):
        raise ValueError("ztr format plus exceptions does not reproduce the weights exactly")
    return {"w": rec, "slots": slots.contiguous(), "base4": base * 0x01010101, "emax": emax}


def rpf_code(hi, lo):
    """The pair's exact 26-bit records: [3, n, k] uint8 planes (hi low byte, lo low byte, code byte), the side bits x and
    d's bit 3 as [n, k] int64, and EB; None when any weight falls outside the code. The decode of rpf_decode is replayed
    here and must give back both high bytes bit for bit."""
    hb = hi.view(torch.int16).long() & 0xFFFF
    lb = lo.view(torch.int16).long() & 0xFFFF
    hh, lh = hb >> 8, lb >> 8
    he, le = hh & 0x7F, lh & 0x7F
    zero = lb == 0
    eb = int(he.max()) - 15
    e = he - eb
    d = torch.where(zero, 15, he - le - 4)
    if eb < 20 or int(e.min()) < 0 or bool(((d < 0) | (d > 8))[~zero].any()):
        return None
    hs = hh >> 7
    x = torch.where(zero, 0, hs ^ (lh >> 7))
    code = (hs << 7) | ((d & 7) << 4) | e
    dbit = d >> 3
    h = (code & 0x8F) + eb
    s = ((code >> 4) & 7) + (dbit << 3) + 4
    ld = ((h - s) ^ (x << 7)) & 0xFF
    lfull = torch.where(s >= 16, ((lb & 0xFF) << 8) | (lb & 0xFF), (ld << 8) | (lb & 0xFF))
    if not (torch.equal((h << 8) | (hb & 0xFF), hb) and torch.equal(lfull, lb)):
        return None
    planes = torch.stack([hb & 0xFF, lb & 0xFF, code]).to(torch.uint8)
    return planes, x, dbit, eb


def rpf_side_words(x, dbit):
    """[..., 4 groups, 4 weights] side bits to one 32-bit word per 16 weights (int32, two's complement)."""
    dev = x.device
    grp = torch.arange(4, device=dev).view(4, 1)
    b = torch.arange(4, device=dev).view(1, 4)
    sx, sd = (8 * b + 7 + grp) % 32, (8 * b + 3 + grp) % 32
    word = ((x << sx) | (dbit << sd)).sum(dim=(-2, -1))
    return torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)


def rpf_pack_small(hi, lo):
    """Records for rpf_small_kernel: [n/8, k/256, 13 slots, 32 lanes, 16 bytes] uint8; slots 3t to 3t + 2 hold tile pair
    t's hi low, lo low and code bytes as rpk_pack_small lays them, slot 12 the four side words of tile pairs 0 to 3."""
    n, k = hi.shape
    c = rpf_code(hi, lo)
    if c is None:
        return None
    planes, x, dbit, eb = c
    v = planes.view(3, n // 8, 8, k // 256, 8, 4, 8).permute(0, 1, 3, 4, 2, 5, 6).reshape(3, n // 8, k // 256, 4, 2, 32, 8)
    w = v.permute(1, 2, 3, 0, 5, 4, 6).reshape(n // 8, k // 256, 12, 32, 16)
    sb = []
    for bits in (x, dbit):
        t = bits.view(n // 8, 8, k // 256, 8, 4, 8).permute(0, 2, 3, 1, 4, 5).reshape(n // 8, k // 256, 4, 2, 32, 2, 4)
        sb.append(t.permute(0, 1, 4, 2, 3, 5, 6).reshape(n // 8, k // 256, 32, 4, 4, 4))
    side = rpf_side_words(sb[0], sb[1]).contiguous().view(torch.uint8).view(n // 8, k // 256, 1, 32, 16)
    return {"w": torch.cat([w, side], 2).contiguous(), "base": eb}


def rpp_pack(hi, lo):
    """Records for rpp_gemv_kernel: [n, 6656] int32, per row 8 warps of six 512-byte loads and one 256-byte load in the word
    order of the kernel's comment; None when any weight falls outside the code."""
    n, k = hi.shape
    c = rpf_code(hi, lo)
    if c is None:
        return None
    planes, x, dbit, eb = c
    p = planes.view(3, n, 8, 256, 4).permute(1, 3, 2, 0, 4).contiguous().view(torch.int32).view(n, 256, 8, 3)
    sb = [bits.view(n, 2, 4, 256, 4).permute(0, 3, 1, 2, 4) for bits in (x, dbit)]
    side = rpf_side_words(sb[0], sb[1])
    order = [(-1, 0), (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (-1, 1),
             (4, 0), (4, 1), (4, 2), (5, 0), (5, 1), (5, 2), (6, 0), (6, 1), (6, 2), (7, 0), (7, 1), (7, 2)]
    v = torch.stack([side[:, :, b] if i < 0 else p[:, :, i, b] for i, b in order], 2).view(n, 8, 32, 26)
    w = torch.cat([v[:, :, :, 4 * s: 4 * s + 4].reshape(n, 8, 128) for s in range(6)] + [v[:, :, :, 24:26].reshape(n, 8, 64)], 2)
    return {"w": w.reshape(n, 6656).contiguous(), "base": eb}


def r11_pack(w, threads=256, align=16, dq=0):
    """bf16 [N, K] -> the FMT 6 ztr blocks, or None when a block would need more than threads entries. Each block holds two
    rows of rec11m1's 11-bit record (the K low bytes in ztr_pack's order, then per lane and pair of slices the code words
    W0, W1 (even slice, steps 0 and 1) and W2 (odd slice, step 0), each byte two weights (sign bit 7, window offset bits
    0-1; sign bit 3, offset bits 4-5), the odd slice's step 1 in the spare bits 2 and 6 of W0 (sign), W1 (offset bit 0)
    and W2 (offset bit 1)), then a tail: the two rows' u16 output indices and one u32 entry k | row << 13 | w << 15 |
    1 << 31 for every weight outside the window [b, b + 3] of the exponent's top seven bits, zero-padded so the block
    stride is a multiple of align bytes. dq 4 is the DQ 4 decode's layout of the same bits (ztr_gemv_kernel's note).
    The rows are paired largest out-of-window count with smallest. "base4" is the launcher's split argument, the window
    base b with the tail bytes above it. The record's decode and the rebuild of the weights from the blocks are checked."""
    n, k = w.shape
    nw = threads // 32
    nsl = k // 512
    per = nsl // nw
    assert nsl % nw == 0 and per % 2 == 0 and n % 2 == 0, (n, k, threads)
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    e7 = (bits >> 8) & 0x7F
    sign = bits >> 15
    low = bits & 0xFF
    hist = torch.bincount(e7.flatten(), minlength=128)
    b = int(torch.stack([hist[i:i + 4].sum() for i in range(124)]).argmax())
    off = (e7 - b).clamp(0, 3)
    outw = (e7 < b) | (e7 > b + 3)
    cnt = outw.sum(1)
    order = torch.argsort(cnt, stable=True)
    pairs = torch.stack([order[: n // 2], order.flip(0)[: n // 2]], 1)
    cap = int((cnt[pairs[:, 0]] + cnt[pairs[:, 1]]).max())
    if cap > threads:
        return None
    dbits = (sign << 15) | ((b + off) << 8) | low

    lows = low.view(n, nsl, 2, 8, 4, 2, 4).permute(0, 1, 3, 4, 5, 2, 6).reshape(n, k)

    def fields(t):
        v = t.view(n, per // 2, 2, nw, 2, 8, 4, 2, 4)  # n, p, odd, warp, h, g, t, s, i
        return v.permute(0, 1, 2, 3, 5, 6, 7, 8, 4).reshape(n, per // 2, 2, nw, 32, 2, 4, 2)  # n, p, odd, warp, lane, s, i, h
    so, oo = fields(sign), fields(off)
    if dq == 4:
        normal = (so[..., 0] << 2) | oo[..., 0] | (so[..., 1] << 6) | (oo[..., 1] << 4)

        def spare(t):
            return (t[:, :, 1, :, :, 1, :, 0] << 3) | (t[:, :, 1, :, :, 1, :, 1] << 7)
        w0 = normal[:, :, 0, :, :, 0] | spare(oo & 1)
        w1 = normal[:, :, 0, :, :, 1] | spare(oo >> 1)
        w2 = normal[:, :, 1, :, :, 0] | spare(so)
    else:
        normal = (so[..., 0] << 7) | oo[..., 0] | (so[..., 1] << 3) | (oo[..., 1] << 4)

        def spare(t):
            return (t[:, :, 1, :, :, 1, :, 0] << 2) | (t[:, :, 1, :, :, 1, :, 1] << 6)
        w0 = normal[:, :, 0, :, :, 0] | spare(so)
        w1 = normal[:, :, 0, :, :, 1] | spare(oo & 1)
        w2 = normal[:, :, 1, :, :, 0] | spare(oo >> 1)
    rec = torch.cat([lows, torch.stack([w0, w1], 4).reshape(n, k // 4), w2.reshape(n, k // 8)], 1).to(torch.uint8)

    r = rec.int()
    lb = r[:, :k].view(n, nsl, 8, 4, 2, 2, 4).permute(0, 1, 5, 2, 3, 4, 6).reshape(n, k)
    a = r[:, k:k + k // 4].view(n, per // 2, nw, 32, 2, 4)
    words = torch.stack([a[..., 0, :], a[..., 1, :], r[:, k + k // 4:].view(n, per // 2, nw, 32, 4)], 4)
    sgn = torch.zeros((n, per // 2, 2, nw, 32, 2, 4, 2), dtype=torch.int32, device=w.device)
    ofs = torch.zeros_like(sgn)
    if dq == 4:
        # The kernel's selectors: q & 0x77777777 per decode8a word, and W0 >> 3, W1 >> 2, W2 >> 1 at bits 0, 1, 2 for
        # the odd slice's step 1; a selector v picks base + (v & 3) with the sign v >> 2.
        for odd, st, wi in ((0, 0, 0), (0, 1, 1), (1, 0, 2)):
            q = words[:, :, :, :, wi] & 0x77
            v = torch.stack([q & 7, q >> 4], -1)
            sgn[:, :, odd, :, :, st], ofs[:, :, odd, :, :, st] = v >> 2, v & 3

        def sp3(q):
            return torch.stack([(q >> 3) & 1, (q >> 7) & 1], -1)
        v = sp3(words[:, :, :, :, 0]) | (sp3(words[:, :, :, :, 1]) << 1) | (sp3(words[:, :, :, :, 2]) << 2)
        sgn[:, :, 1, :, :, 1], ofs[:, :, 1, :, :, 1] = v >> 2, v & 3
    else:
        for odd, st, wi in ((0, 0, 0), (0, 1, 1), (1, 0, 2)):
            q = words[:, :, :, :, wi]
            sgn[:, :, odd, :, :, st] = torch.stack([(q >> 7) & 1, (q >> 3) & 1], -1)
            ofs[:, :, odd, :, :, st] = torch.stack([q & 3, (q >> 4) & 3], -1)

        def sp(q):
            return torch.stack([(q >> 2) & 1, (q >> 6) & 1], -1)
        sgn[:, :, 1, :, :, 1] = sp(words[:, :, :, :, 0])
        ofs[:, :, 1, :, :, 1] = sp(words[:, :, :, :, 1]) | (sp(words[:, :, :, :, 2]) << 1)

    def unf(t):
        return t.view(n, per // 2, 2, nw, 8, 4, 2, 4, 2).permute(0, 1, 2, 3, 8, 4, 5, 6, 7).reshape(n, k)
    if not torch.equal((unf(sgn) << 15) | ((b + unf(ofs)) << 8) | lb, dbits):
        raise ValueError("r11 records do not decode to the clamped weights")

    nb = n // 2
    tail = -(-(4 + 4 * cap + 2 * rec.shape[1]) // align) * align - 2 * rec.shape[1]
    rows, ks = outw.nonzero().unbind(1)
    blk = torch.zeros(n, dtype=torch.int64, device=w.device)
    brow = torch.zeros(n, dtype=torch.int64, device=w.device)
    blk[pairs[:, 0]] = torch.arange(nb, device=w.device)
    blk[pairs[:, 1]] = torch.arange(nb, device=w.device)
    brow[pairs[:, 1]] = 1
    eb, er = blk[rows], brow[rows]
    srt = torch.argsort(eb * 2 * k + er * k + ks)
    eb, er, ks, rows = eb[srt], er[srt], ks[srt], rows[srt]
    bc = torch.bincount(eb, minlength=nb)
    j = torch.arange(len(eb), device=w.device) - (torch.cumsum(bc, 0) - bc)[eb]
    ent = torch.zeros((nb, cap), dtype=torch.int64, device=w.device)
    ent[eb, j] = ks.long() | (er << 13) | (bits[rows, ks].long() << 15) | (1 << 31)
    e32 = torch.where(ent >= 2 ** 31, ent - 2 ** 32, ent).to(torch.int32)
    hdr = pairs.to(torch.int32)
    t = torch.zeros((nb, tail), dtype=torch.uint8, device=w.device)
    t[:, :4] = torch.stack([hdr & 0xFF, hdr >> 8], 2).reshape(nb, 4).to(torch.uint8)
    t[:, 4: 4 + 4 * cap] = e32.contiguous().view(torch.uint8).view(nb, 4 * cap)

    full = dbits.clone()
    e = ent[ent != 0]
    bi = torch.arange(nb, device=w.device)[:, None].expand(nb, cap)[ent != 0]
    full[pairs[bi, (e >> 13) & 3], e & 0x1FFF] = ((e >> 15) & 0xFFFF).int()
    if not torch.equal(full, bits):
        raise ValueError("r11 blocks do not rebuild the weights")
    blocks = torch.cat([rec[pairs.flatten()].view(nb, 2 * rec.shape[1]), t], 1).contiguous()
    return {"w": blocks, "slots": blocks, "base4": (tail << 8) | b, "cap": cap, "tail": tail}


def _build_small():
    wrappers = []
    for cid, v in enumerate(SMALL_VARIANTS):
        targs = _targs(v[1:])
        wrappers.append(f"void launch_{cid}{SMALL_SIG} {{ launch_{v[0]}<{targs}>(x, w, w2, out, ws, c, m, n, k, split, pdl, s); }}")
        wrappers.append(f"int occ_{cid}(int n, int k, int split) {{ return occupancy_{v[0]}<{targs}>(n, k, split); }}")
    ids = range(len(SMALL_VARIANTS))
    binding = (SMALL_BINDING.replace("DECLS", "\n".join(f"void launch_{cid}{SMALL_SIG}; int occ_{cid}(int, int, int);" for cid in ids))
               .replace("ENTRIES", ", ".join(f"launch_{cid}" for cid in ids))
               .replace("OCCS", ", ".join(f"occ_{cid}" for cid in ids)))
    return _load(
        name=f"bf16_proj_{VERSION}_small",
        cpp_sources=[binding],
        cuda_sources=[PDL_CUDA + SMALL_CUDA + "\n" + "\n".join(wrappers)],
        functions=["small_gemm"],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[f"-DOKC_PDL={int(PDL)}", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
    ).small_gemm


def _build_wg():
    cases = "\n        ".join(f"WGP_CASE({cid}, {_targs(v)})" for cid, v in enumerate(WGP_VARIANTS))
    explicit = "\n".join(f"template void wgp_launch<{_targs(v)}>"
                          "(const void*, const CUtensorMap&, void*, int, int, int, cudaStream_t, int*);"
                          for v in WGP_VARIANTS)
    return _load(
        name=f"bf16_proj_{VERSION}_wg",
        cpp_sources=[WG_CPP.replace("WGP_INSTANTIATIONS", cases)],
        cuda_sources=[PDL_CUDA + WG_CUDA + "\n" + explicit],
        functions=["wgp_gemm"],
        extra_cuda_cflags=[f"-DOKC_PDL={int(PDL)}", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
    ).wgp_gemm


QKV_STATIC_CUDA = r"""
template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, int FM, int FK>
__global__ void __launch_bounds__((NW + (Rec::EXC ? 1 : 0)) * 32, OCC)
qkv_static_kernel(const bf16* __restrict__ x, const uint4* __restrict__ w, const int2* __restrict__ esc,
            const int* __restrict__ eoff, bf16* __restrict__ out, float* __restrict__ acc, int* __restrict__ ticket,
            int input_m, int N, int input_k, int input_s, uint32_t base4, bool pdl) {
  constexpr int M=FM, K=FK, S=1;
  static_assert(NW % RB == 0, "row blocks must split the warps evenly");
  constexpr int NKQ = NW / RB, SLOTS = RB * NB * 32, THREADS = (NW + (Rec::EXC ? 1 : 0)) * 32;
  constexpr int PER = (SLOTS + THREADS - 1) / THREADS, TW = 16 * RB;
  __shared__ __align__(16) float4 part[NKQ * SLOTS];
  __shared__ float ecorr[Rec::EXC ? RB : 1][16][NB * 8 + 1];
  __shared__ int2 eslot[Rec::EXC ? 256 : 1];
  __shared__ int last;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int rg = blockIdx.x, sidx = blockIdx.y;
  const int KG = K / 64, KGC = KG / S, KGW = KGC / NKQ;

  bool exc_warp = false;
  if constexpr (Rec::EXC) exc_warp = warp == NW;
  if (exc_warp) {
    PDL_WAIT();
    PDL_TRIGGER();
    PDL_PIN(x);
    if constexpr (Rec::EXC)
      for (int b = 0; b < RB; b++)
        apply_exceptions<NB>(x, esc, eoff, rg * RB + b, sidx * KGC * 64, (sidx + 1) * KGC * 64, M, K, ecorr[b], eslot);
  } else {
    const int rbl = warp % RB, kq = warp / RB;
    const int g0 = sidx * KGC + kq * KGW;
    const uint4* wp = w + ((size_t)(rg * RB + rbl) * KG + g0) * (Rec::CHUNKS * 32) + lane;
    if (OKC_PDL && pdl) {
      // The first STAGES groups' weight records head for L2 before the wait for the producer of x.
      for (int s = 0; s < STAGES && s < KGW; s++)
        for (int ch = 0; ch < Rec::CHUNKS; ch++)
          asm volatile("prefetch.global.L2 [%0];" :: "l"(wp + ((size_t)s * Rec::CHUNKS + ch) * 32));
    }
    PDL_WAIT();
    PDL_TRIGGER();
    PDL_PIN(x);
    const bf16* xb = x + g0 * 64 + 8 * t;
    int xrow[NB];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) xrow[nb] = min(nb * 8 + g, M - 1) * K;
    float c[NB][4];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) c[nb][0] = c[nb][1] = c[nb][2] = c[nb][3] = 0.f;
    constexpr int SLOTS_W = SCHED == 2 ? 2 * STAGES : STAGES;
    uint4 ring[SLOTS_W][Rec::CHUNKS];
    uint4 xring[XRING ? SLOTS_W : 1][NB][2];
    auto fetch = [&](int s, int gi) {
#pragma unroll
      for (int ch = 0; ch < Rec::CHUNKS; ch++) ring[s][ch] = ldg_stream(wp + ((size_t)gi * Rec::CHUNKS + ch) * 32);
      if constexpr (XRING) {
#pragma unroll
        for (int nb = 0; nb < NB; nb++) {
          xring[s][nb][0] = ldg_x(xb + xrow[nb] + gi * 64);
          xring[s][nb][1] = ldg_x(xb + xrow[nb] + gi * 64 + 32);
        }
      }
    };
    auto consume = [&](int s, int gi, bool refill) {
      uint4 xv[NB][2];
#pragma unroll
      for (int nb = 0; nb < NB; nb++) {
        if constexpr (XRING) {
          xv[nb][0] = xring[s][nb][0];
          xv[nb][1] = xring[s][nb][1];
        } else {
          xv[nb][0] = ldg_x(xb + xrow[nb] + gi * 64);
          xv[nb][1] = ldg_x(xb + xrow[nb] + gi * 64 + 32);
        }
      }
      const uint4 f[4] = {Rec::template frag<0>(ring[s], base4), Rec::template frag<1>(ring[s], base4),
                          Rec::template frag<2>(ring[s], base4), Rec::template frag<3>(ring[s], base4)};
      if (refill && gi + STAGES < KGW) fetch(s, gi + STAGES);
#pragma unroll
      for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[0], xv[nb][0].x, xv[nb][1].x);
#pragma unroll
      for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[1], xv[nb][0].y, xv[nb][1].y);
#pragma unroll
      for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[2], xv[nb][0].z, xv[nb][1].z);
#pragma unroll
      for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[3], xv[nb][0].w, xv[nb][1].w);
    };
    if constexpr (SCHED == 1) {
      // Slot s holds group i0 + s; it is refilled with group i0 + s + STAGES as soon as it is decoded.
#pragma unroll
      for (int s = 0; s < STAGES; s++)
        if (s < KGW) fetch(s, s);
      for (int i0 = 0; i0 < KGW; i0 += STAGES)
#pragma unroll
        for (int s = 0; s < STAGES; s++) consume(s, i0 + s, true);
    } else if constexpr (SCHED == 2) {
      // Batches A (slots 0 .. STAGES - 1) and B (slots STAGES ..) alternate: each is refilled right after it is
      // consumed, so the other batch's loads are in flight during the decode and the MMAs.
#pragma unroll
      for (int s = 0; s < STAGES; s++) fetch(s, s);
      for (int i0 = 0; i0 < KGW; i0 += 2 * STAGES) {
#pragma unroll
        for (int s = 0; s < STAGES; s++)
          if (i0 + STAGES + s < KGW) fetch(STAGES + s, i0 + STAGES + s);
#pragma unroll
        for (int s = 0; s < STAGES; s++) consume(s, i0 + s, false);
#pragma unroll
        for (int s = 0; s < STAGES; s++)
          if (i0 + 2 * STAGES + s < KGW) fetch(s, i0 + 2 * STAGES + s);
#pragma unroll
        for (int s = 0; s < STAGES; s++)
          if (i0 + STAGES + s < KGW) consume(STAGES + s, i0 + STAGES + s, false);
      }
    } else {
      // STAGES groups are loaded together, then consumed.
      for (int i0 = 0; i0 < KGW; i0 += STAGES) {
#pragma unroll
        for (int s = 0; s < STAGES; s++) fetch(s, i0 + s);
#pragma unroll
        for (int s = 0; s < STAGES; s++) consume(s, i0 + s, false);
      }
    }
#pragma unroll
    for (int nb = 0; nb < NB; nb++)
      part[kq * SLOTS + (rbl * NB + nb) * 32 + lane] = make_float4(c[nb][0], c[nb][1], c[nb][2], c[nb][3]);
  }
  __syncthreads();

  // Slot sl = (rbl, nb, l) is the C fragment of lane l: rows 16 (rg RB + rbl) + l / 4 (+ 8), tokens nb * 8 + 2 (l % 4)
  // (+ 1). S == 1 stores BF16 directly; S > 1 adds into acc, and the row group's last CTA converts and re-zeroes.
  float4 v[PER];
#pragma unroll
  for (int p = 0; p < PER; p++) {
    const int sl = tid + p * THREADS;
    v[p] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (sl < SLOTS) {
#pragma unroll
      for (int q = 0; q < NKQ; q++) {
        const float4 u = part[q * SLOTS + sl];
        v[p].x += u.x; v[p].y += u.y; v[p].z += u.z; v[p].w += u.w;
      }
      if constexpr (Rec::EXC) {
        const int b = sl / (NB * 32), tok = (sl / 32) % NB * 8 + 2 * (sl & 3), r = (sl & 31) >> 2;
        v[p].x += ecorr[b][r][tok];
        v[p].y += ecorr[b][r][tok + 1];
        v[p].z += ecorr[b][r + 8][tok];
        v[p].w += ecorr[b][r + 8][tok + 1];
      }
    }
  }
  const size_t n0 = (size_t)rg * TW;
  if (S == 1) {
#pragma unroll
    for (int p = 0; p < PER; p++) {
      const int sl = tid + p * THREADS;
      const int tok = (sl / 32) % NB * 8 + 2 * (sl & 3), row = sl / (NB * 32) * 16 + ((sl & 31) >> 2);
      if (sl >= SLOTS) continue;
      bf16* o = out + (size_t)tok * N + n0 + row;
      if (tok < M) { o[0] = __float2bfloat16_rn(v[p].x); o[8] = __float2bfloat16_rn(v[p].z); }
      if (tok + 1 < M) { o[N] = __float2bfloat16_rn(v[p].y); o[N + 8] = __float2bfloat16_rn(v[p].w); }
    }
    return;
  }
#pragma unroll
  for (int p = 0; p < PER; p++) {
    const int sl = tid + p * THREADS;
    const int tok = (sl / 32) % NB * 8 + 2 * (sl & 3), row = sl / (NB * 32) * 16 + ((sl & 31) >> 2);
    if (sl >= SLOTS) continue;
    float* a = acc + (size_t)tok * N + n0 + row;
    if (tok < M) { atomicAdd(a, v[p].x); atomicAdd(a + 8, v[p].z); }
    if (tok + 1 < M) { atomicAdd(a + N, v[p].y); atomicAdd(a + N + 8, v[p].w); }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(ticket + rg, 1) == S - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int i = tid; i < M * TW / 2; i += THREADS) {
    const int tok = i / (TW / 2), pr = i % (TW / 2);
    float2* a = reinterpret_cast<float2*>(acc + (size_t)tok * N + n0) + pr;
    const float2 sum = __ldcg(a);
    reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + n0)[pr] = __floats2bfloat162_rn(sum.x, sum.y);
    __stcg(a, make_float2(0.f, 0.f));
  }
  if (tid == 0) ticket[rg] = 0;
}

template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, int FM, int FK>
void qkv_static_launch(const void* x, const void* w, const void* esc, const int* eoff, void* out, float* acc, int* ticket,
            int M, int N, int K, int S, uint32_t base4, bool pdl, cudaStream_t st) {
  if (M != FM || K != FK || S != 1) throw std::runtime_error("qkv static shape");
  if (M > NB * 8) throw std::runtime_error("qkv_static_kernel: m exceeds this variant's token blocks");
  if (N % (16 * RB) || K % 64 || (K / 64) % (S * (NW / RB) * STAGES))
    throw std::runtime_error("qkv_static_kernel: shape does not divide into this variant's blocks");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / (16 * RB), S, 1);
  cfg.blockDim = dim3((NW + (Rec::EXC ? 1 : 0)) * 32, 1, 1);
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  add_pdl(cfg, attr, pdl);
  const cudaError_t err = cudaLaunchKernelEx(&cfg, qkv_static_kernel<Rec, NW, STAGES, NB, OCC, RB, XRING, SCHED, FM, FK>,
      (const bf16*)x, (const uint4*)w, (const int2*)esc, eoff, (bf16*)out, acc, ticket, M, N, K, S, base4, pdl);
  if (err != cudaSuccess) throw std::runtime_error(std::string("qkv_static_kernel launch failed: ") + cudaGetErrorString(err));
}

"""

# static variant: the zfmt variant fields plus (FM, FK), m and k fixed at compile time, from the codex ksplit4 handoff;
# config id 400 + its index. STATIC_TABLE maps an exact (layer, m) to one, under the zfmt table entry's emax fallback.
STATIC_VARIANTS = [
    ('z', 16, 4, 1, 2, 1, False, 0, 8, 8192),
]
STATIC_TABLE = {
    ('qkv_gate', 8): ('z', 16, 4, 1, 2, 1, False, 0, 8, 8192),
}


def _build_zfmt():
    cases, inst = [], []
    for vid, (rec, nw, st, nb, occ, rb, xr, sched) in enumerate(ZFMT_VARIANTS):
        targs = f"{ZFMT_RECORDS[rec]}, {nw}, {st}, {nb}, {occ}, {rb}, {str(xr).lower()}, {sched}"
        cases.append(f"case {vid}: launch<{targs}>(xp, wp, ep, op, outp, ap, tp, M, N, K, S, (uint32_t)base4, pdl, st); break;")
        inst.append(f"template void launch<{targs}>(const void*, const void*, const void*, const int*, void*, float*, int*,"
                    " int, int, int, int, uint32_t, bool, cudaStream_t);")
    for i, (rec, *v) in enumerate(KSPLIT_VARIANTS):
        targs = ZFMT_RECORDS[rec] + ", " + ", ".join(map(str, v))
        cases.append(f"case {100 + i}: ksplit_launch<{targs}>(xp, wp, ep, op, outp, M, N, K, (uint32_t)base4, st); break;")
        inst.append(f"template void ksplit_launch<{targs}>(const void*, const void*, const void*, const int*, void*, int, int, int,"
                    " uint32_t, cudaStream_t);")
    for i, (rec, *v) in enumerate(KSPLIT2_VARIANTS):
        targs = ZFMT_RECORDS[rec] + ", " + ", ".join(map(str, v))
        cases.append(f"case {200 + i}: ksplit2_launch<{targs}>(xp, wp, ep, op, outp, M, N, K, (uint32_t)base4, st); break;")
        inst.append(f"template void ksplit2_launch<{targs}>(const void*, const void*, const void*, const int*, void*, int, int, int,"
                    " uint32_t, cudaStream_t);")
    for i, (rec, nw, st, nb, occ, rb, xr, sched, fm, fk) in enumerate(STATIC_VARIANTS):
        targs = f"{ZFMT_RECORDS[rec]}, {nw}, {st}, {nb}, {occ}, {rb}, {str(xr).lower()}, {sched}, {fm}, {fk}"
        cases.append(f"case {400 + i}: qkv_static_launch<{targs}>(xp, wp, ep, op, outp, ap, tp, M, N, K, S, (uint32_t)base4, pdl, st);"
                     " break;")
        inst.append(f"template void qkv_static_launch<{targs}>(const void*, const void*, const void*, const int*, void*, float*, int*,"
                    " int, int, int, int, uint32_t, bool, cudaStream_t);")
    decl = ("template <class Rec, int NW, int NB, int CL, int ST, int OCC>\n"
            "void ksplit_launch(const void*, const void*, const void*, const int*, void*, int, int, int, uint32_t, cudaStream_t);\n"
            "template <class Rec, int NW, int NB, int CL, int ST, int OCC, int RB>\n"
            "void ksplit2_launch(const void*, const void*, const void*, const int*, void*, int, int, int, uint32_t, cudaStream_t);\n"
            "template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, int FM, int FK>\n"
            "void qkv_static_launch(const void*, const void*, const void*, const int*, void*, float*, int*, int, int, int, int,"
            " uint32_t, bool, cudaStream_t);\n")
    return _load(
        name=f"bf16_proj_{VERSION}_zfmt",
        cpp_sources=[ZFMT_CPP.replace("void gemm(", decl + "\nvoid gemm(", 1).replace("CASES", "\n    ".join(cases))],
        cuda_sources=[PDL_CUDA + ZFMT_CUDA + QKV_STATIC_CUDA + "\n" + "\n".join(inst)],
        functions=["gemm"],
        extra_cuda_cflags=[f"-DOKC_PDL={int(PDL)}", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
    ).gemm


def n_for_sm(layer, m):
    return 1024 if layer == "unpooler" and m <= 8 else WEIGHT_ROWS[layer]


def _build_rz():
    variants = sorted({v for v, _ in RZ_TABLE.values()})
    names = [f"rz_{'_'.join(str(a) for a in v)}" for v in variants]
    defs = [f"void {nm}{RZ_SIG} {{ rz_launch<{', '.join(str(a) for a in v)}>(x, wrec, esc, eoff, out, M, N, K, S, base4, stream); }}"
            for nm, v in zip(names, variants)]
    rq_variants = sorted({v for v, _ in RQ_TABLE.values()})
    rq_names = [f"rq_{'_'.join(str(a) for a in v)}" for v in rq_variants]
    defs += [f"void {nm}{RQ_SIG} {{ rq_launch<{', '.join(str(a) for a in v)}>(x, wrec, ent, out, ticket, M, N, K, KS, base4, stream); }}"
             for nm, v in zip(rq_names, rq_variants)]
    binding = "\n".join(f"void {nm}{RZ_SIG};" for nm in names) + "\n".join(f"void {nm}{RQ_SIG};" for nm in rq_names) + r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void rz_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor esc, torch::Tensor eoff, torch::Tensor out, int64_t cid,
             int64_t S, int64_t base4) {
  static void (*const fns[])""" + RZ_SIG + " = {" + ", ".join(names) + r"""};
  fns[cid](x.data_ptr(), w.data_ptr(), esc.data_ptr(), (const int*)eoff.data_ptr(), out.data_ptr(), x.size(0), out.size(1),
           x.size(1), S, (uint32_t)base4, at::cuda::getCurrentCUDAStream());
}
void rq_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor ent, torch::Tensor out,
             torch::Tensor ticket, int64_t cid, int64_t KS, int64_t base4) {
  static void (*const fns[])""" + RQ_SIG + " = {" + ", ".join(rq_names) + r"""};
  fns[cid](x.data_ptr(), w.data_ptr(), (const int2*)ent.data_ptr(), out.data_ptr(),
           ticket.data_ptr(), x.size(0), out.size(1), x.size(1), KS, (uint32_t)base4, at::cuda::getCurrentCUDAStream());
}
"""
    mod = _load(
        name=f"bf16_proj_{VERSION}_rz",
        cpp_sources=["#include <cstdint>\n#include <cuda_runtime.h>\n" + binding],
        cuda_sources=[PDL_CUDA + ZFMT_CUDA + rz_source() + "\n" + "\n".join(defs)],
        functions=["rz_gemm", "rq_gemm"],
        extra_cuda_cflags=["-DOKC_PDL=0", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
        extra_ldflags=["-lcuda"],
    )
    return mod.rz_gemm, variants, mod.rq_gemm, rq_variants


# o m 256 with the operands swapped: 64 weight rows are the wgmma M side (A from shared memory) and all 256 tokens N
# (x as B) under m64n256k16, one consumer warpgroup with 128 accumulators a thread over 128 CTAs. Each of 16 steps of
# 64 K brings 8 KB of weights (prepacked by swap_pack, one plain bulk copy under evict_first) and 32 KB of x (one tensor
# map box, no L2 policy) into a five-stage ring. The tile leaves as two 128-token halves, each transposed by
# stmatrix into a 128B-swizzled staging tile and stored by one TMA store (the staged LDS and STG tail read 1.6 us slower).
SWO_SET = {('o', 256)}

SWO_CUDA = r"""
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace swo {
constexpr int ST = 5, STEPS = 16, WB = 8192, XB = 32768, SB = WB + XB;
constexpr int SMEM = ST * SB + 2 * ST * 8 + 1024;
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void bar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void bar_tx(uint32_t b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred P;\nSWO_W:\nmbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n@!P bra SWO_W;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ uint64_t desc(uint32_t a) { return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
__device__ __forceinline__ void mma(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]) : "l"(a), "l"(b));
}
// 128 tokens of the tile (accumulator groups 0 to 15 of acc) into the swizzled tile at stg, then one TMA store of it.
__device__ __forceinline__ void tail(const float* acc, uint32_t stg, const CUtensorMap* to, int col, int row, int t) {
  const int warp = t / 32, lane = t % 32;
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    // Matrix h of group g holds weight rows warp * 16 + 8h by tokens 8g; stmatrix.trans stores it as 8 token rows.
    const int r = g * 8 + (lane & 7), ch = warp * 2 + ((lane >> 3) & 1);
    __nv_bfloat162 lo = __floats2bfloat162_rn(acc[4 * g], acc[4 * g + 1]), hi = __floats2bfloat162_rn(acc[4 * g + 2], acc[4 * g + 3]);
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                 :: "r"(stg + r * 128 + ((ch ^ (r & 7)) << 4)), "r"(*reinterpret_cast<uint32_t*>(&lo)), "r"(*reinterpret_cast<uint32_t*>(&hi)) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (t == 0) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" :: "l"(to), "r"(col), "r"(row), "r"(stg) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
}

__global__ void __launch_bounds__(256, 1) kern(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap to,
                                               const uint8_t* __restrict__ wp) {
  extern __shared__ __align__(1024) uint8_t raw[];
  const uint32_t s0 = (sa(raw) + 1023) & ~1023u;
  const uint32_t full = s0 + ST * SB, empty = full + ST * 8;
  const int tid = threadIdx.x, wg = tid / 128, t = tid % 128, nt = blockIdx.x;
  uint64_t pw;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  auto issue = [&](int i, int s) {
    const uint32_t st = s0 + s * SB, fb = full + s * 8;
    bar_tx(fb, SB);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(st), "l"(wp + ((size_t)nt * STEPS + i) * WB), "r"(WB), "r"(fb), "l"(pw) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
                 :: "r"(st + WB), "l"(&tx), "r"(fb), "r"(i * 64), "r"(0) : "memory");
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&to) : "memory");
    for (int s = 0; s < ST; ++s) { bar_init(full + s * 8, 1); bar_init(empty + s * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    PDL_WAIT();
    for (int i = 0; i < ST; ++i) issue(i, i);
  }
  __syncthreads();
  PDL_TRIGGER();
  if (wg == 0) {
    if (t == 0)
      {
      for (int lap = 1; lap < STEPS / ST; ++lap) {
#pragma unroll
        for (int s = 0; s < ST; ++s) { bar_wait(empty + s * 8, (lap - 1) & 1); issue(lap * ST + s, s); }
      }
#pragma unroll
      for (int s = 0; s < STEPS % ST; ++s) { bar_wait(empty + s * 8, (STEPS / ST - 1) & 1); issue(STEPS / ST * ST + s, s); }
      }
    return;
  }
  float acc[128];
#pragma unroll
  for (int j = 0; j < 128; ++j) acc[j] = 0.f;
  auto cstep = [&](int i, int s, int lap) {
    const uint32_t st = s0 + s * SB;
    bar_wait(full + s * 8, lap & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) mma(acc, desc(st + kk * 32), desc(st + WB + kk * 32));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && t == 0 && i - 1 + ST < STEPS) bar_arrive(empty + ((s + ST - 1) % ST) * 8);
  };
  for (int lap = 0; lap < STEPS / ST; ++lap) {
#pragma unroll
    for (int s = 0; s < ST; ++s) cstep(lap * ST + s, s, lap);
  }
#pragma unroll
  for (int s = 0; s < STEPS % ST; ++s) cstep(STEPS / ST * ST + s, s, STEPS / ST);
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  // The ring is drained, so stage 0's 40 KB holds both 16 KB staging tiles.
  if (t == 0) PDL_WAIT();  // before any global store
  tail(acc, s0, &to, nt * 64, 0, t);
  tail(acc + 64, s0 + 16384, &to, nt * 64, 128, t);
  if (t == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

CUtensorMap map(void* ptr, uint64_t rows, uint64_t cols, uint64_t row_bytes, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {row_bytes};
  cuuint32_t box[2] = {64, box_rows}, es[2] = {1, 1};
  if (cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    throw std::runtime_error("swo: cuTensorMapEncodeTiled failed");
  return m;
}
}  // namespace swo

void swo_launch(const void* x, int M, int K, int64_t xstride, const void* w, void* out, int64_t n, bool pdl, cudaStream_t stream) {
  if (!(M == 256 && K == 1024 && n == 8192)) throw std::runtime_error("swo: shape");
  CUtensorMap tx = swo::map(const_cast<void*>(x), M, K, (uint64_t)xstride * 2, 256);
  CUtensorMap to = swo::map(out, M, n, (uint64_t)n * 2, 128);
  cudaFuncSetAttribute(swo::kern, cudaFuncAttributeMaxDynamicSharedMemorySize, swo::SMEM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = swo::SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  add_pdl(cfg, attr, pdl);
  cudaError_t e = cudaLaunchKernelEx(&cfg, swo::kern, tx, to, static_cast<const uint8_t*>(w));
  if (e != cudaSuccess) throw std::runtime_error(std::string("swo launch failed: ") + cudaGetErrorString(e));
}
"""


def _build_swo():
    return _load(
        name=f"bf16_proj_{VERSION}_swo",
        cpp_sources=["#include <ATen/cuda/CUDAContext.h>\n"
                     "void swo_launch(const void* x, int M, int K, int64_t xstride, const void* w, void* out, int64_t n, bool pdl, cudaStream_t stream);\n"
                     "void swo_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, bool pdl) { swo_launch(x.data_ptr(), x.size(0), x.size(1),"
                     " x.stride(0), w.data_ptr(), out.data_ptr(), out.size(1), pdl, at::cuda::getCurrentCUDAStream()); }"],
        cuda_sources=PDL_CUDA + SWO_CUDA,
        functions=["swo_run"],
        extra_cuda_cflags=[f"-DOKC_PDL={int(PDL)}", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
        extra_ldflags=["-lcuda"],
    ).swo_run


# qkv_gate m 256 (T144_TABLE): one wave of 128 CTAs, each 128 tokens x 144 weight rows over a quarter of K (token
# tile fastest, then row tile, then K slice, so the two token tiles that read one weight tile launch adjacent). Warp 0
# brings the 144 x 64 BF16 weight box of each stage by one 18 KB bulk copy from t144_pack's stage-major, 128-byte
# swizzled copy, warp 1 the 64 k x 128 token x box by TMA, into a ring of ST stages filled before the block barrier.
# Two consumer warpgroups run SS wgmma m64n144k16 with x as A (64 tokens each) and the weight box as B. A tile's rows
# are rt*128..+127 and 2048 + rt*16..+15, so each warpgroup's BF16 tile leaves as two 64-column 128-byte-swizzled slabs
# and one 16-column slab, every global row segment aligned, added into out by three bulk tensor reduces. Warp 2 zeroes
# the CTA's share of out once stage nst - ZL of its slice has landed (a 16-byte copy of that stage onto a single-use
# barrier), takes a ticket of a never-reset counter and polls it, so the reduce threads wait on a shared-memory barrier.
# Four K slices of 36 KB BF16 partials a CTA replace the pin's single pass: the partials cost about 1.2 us of reduce,
# the 144-row tile's mainloop reads about 2.3 us under the pin's.
T144_TABLE = {("qkv_gate", 256): ((5, 4), 4)}  # (ST, ZL), K split

T144_CUDA = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace t144 {
typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE_%=;\nbra WAIT_%=;\nDONE_%=:\n}\n" :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void reduce2(const CUtensorMap* m, int c0, int c1, uint32_t src) {
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
               :: "l"(m), "r"(c0), "r"(c1), "r"(src) : "memory");
}
// K-major operand, 128-byte swizzle, 8-row atoms 1024 bytes apart.
__device__ __forceinline__ uint64_t desc(uint32_t a) {
  return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ uint32_t pk(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ void mma144(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {REGS}, %72, %73, p, 1, 1, 0, 0;\n}\n"
               : CONS : "l"(da), "l"(db), "r"(1));
}

constexpr int TT = 128, BN = 144, XB = TT * 128, WB = BN * 128, STAGE = XB + WB, NA = BN / 2, SLAB = 64 * BN * 2;

template <int ST, int ZL>
__global__ void __launch_bounds__(384, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap,
     const __grid_constant__ CUtensorMap omap16, const bf16* __restrict__ wp, bf16* __restrict__ out,
     unsigned long long* __restrict__ ticket, int M, int N, int K) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  __shared__ __align__(8) uint64_t full[ST], sfree[ST], tdone, zgo;
  __shared__ __align__(16) uint8_t zscr[16];
  __shared__ unsigned long long target;
  const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0), lane = threadIdx.x % 32;
  const int nrt = N / BN, nb = gridDim.x, cta = blockIdx.x;
  const int tt = cta & 1, rt = (cta >> 1) % nrt, ks = (cta >> 1) / nrt, KS = nb / (2 * nrt);
  const int KG = K / 64, kg0 = ks * KG / KS, nst = (ks + 1) * KG / KS - kg0;
  const uint32_t sb = su32(smem);
  // Weight boxes are stage-major: local stage i of every (row tile, K slice) sits in one contiguous region.
  const bf16* wsrc = wp + (size_t)(cta >> 1) * (WB / 2);
  const size_t wstride = (size_t)(nb >> 1) * (WB / 2);
  auto wissue = [&](int i, int s, int lap) {
    const uint32_t fb = su32(&full[s]);
    if (lap > 0) mb_wait(su32(&sfree[s]), (lap - 1) & 1);
    mb_expect(fb, WB);
    bulk_g2s(sb + s * STAGE + XB, wsrc + (size_t)i * wstride, WB, fb);
    if (i == (nst > ZL ? nst - ZL : 0)) { mb_expect(su32(&zgo), 16); bulk_g2s(su32(zscr), wsrc + (size_t)i * wstride, 16, su32(&zgo)); }
  };
  auto xissue = [&](int i, int s, int lap) {
    const uint32_t fb = su32(&full[s]);
    if (lap > 0) mb_wait(su32(&sfree[s]), (lap - 1) & 1);
    mb_expect(fb, XB);
    tma2(sb + s * STAGE, &xmap, fb, (kg0 + i) * 64, tt * TT);
  };
  if (threadIdx.x == 0) {
    for (int s = 0; s < ST; s++) { mb_init(su32(&full[s]), 2); mb_init(su32(&sfree[s]), 2); }
    mb_init(su32(&tdone), 1);
    mb_init(su32(&zgo), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&omap)) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&omap16)) : "memory");
    // The launcher checks nst >= ST, so the fill is ST issues of each copy.
#pragma unroll
    for (int i = 0; i < ST; i++) { wissue(i, i, 0); xissue(i, i, 0); }
  }
  __syncthreads();

  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int lap = 1; lap < nst / ST; lap++) {
#pragma unroll
        for (int s = 0; s < ST; s++) wissue(lap * ST + s, s, lap);
      }
      for (int i = nst / ST * ST; i < nst; i++) wissue(i, i - nst / ST * ST, nst / ST);
    } else if (warp == 1 && lane == 0) {
      for (int lap = 1; lap < nst / ST; lap++) {
#pragma unroll
        for (int s = 0; s < ST; s++) xissue(lap * ST + s, s, lap);
      }
      for (int i = nst / ST * ST; i < nst; i++) xissue(i, i - nst / ST * ST, nst / ST);
    } else if (warp == 2) {
      mb_wait(su32(&zgo), 0);
      const int units = M * N / 8, u1 = (int)((long long)(cta + 1) * units / nb);
      for (int u = (int)((long long)cta * units / nb) + lane; u < u1; u += 32)
        reinterpret_cast<uint4*>(out)[u] = make_uint4(0, 0, 0, 0);
      __syncwarp();
      if (lane == 0) {
        __threadfence();
        const unsigned long long t = atomicAdd(ticket, 1ull);
        target = t - t % nb + nb;
        unsigned long long seen;
        do {
          asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(seen) : "l"(ticket) : "memory");
        } while (seen < target);
        asm volatile("fence.proxy.async.global;" ::: "memory");
        mb_arrive(su32(&tdone));
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int wg = warp / 4 - 1, wq = warp % 4;
  float acc[NA];
  // A C++ zero here makes ptxas serialize the wgmmas (C7515).
#pragma unroll
  for (int j = 0; j < NA; j++) asm volatile("mov.b32 %0, 0;" : "=f"(acc[j]));
  auto cstep = [&](int i, int s, int lap) {
    mb_wait(su32(&full[s]), lap & 1);
    const uint32_t stg = sb + s * STAGE;
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < 4; kk++) mma144(acc, desc(stg + wg * 8192 + kk * 32), desc(stg + XB + kk * 32));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    // The group of stage i - 1 has retired: free its slot.
    if (i > 0 && (i - 1) + ST < nst && (threadIdx.x & 127) == 0) mb_arrive(su32(&sfree[(s + ST - 1) % ST]));
  };
  for (int lap = 0; lap < nst / ST; lap++) {
#pragma unroll
    for (int s = 0; s < ST; s++) cstep(lap * ST + s, s, lap);
  }
  for (int i = nst / ST * ST; i < nst; i++) cstep(i, i - nst / ST * ST, nst / ST);
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NA; j++) asm volatile("" : "+f"(acc[j]) :: "memory");
  // Both warpgroups are past the ring, so it becomes the slabs, warpgroup wg's at wg * SLAB: tile columns 0 to 127 (out
  // rows rt * 128 + c) in two 64-column slabs of 128-byte token rows with the 128-byte swizzle, columns 128 to 143 (out
  // rows nrt * 128 + rt * 16 + c - 128) in a slab of 32-byte token rows. Matrix q of an stmatrix x4 is column block
  // j + q / 2, token half q & 1.
  asm volatile("bar.sync 1, 256;" ::: "memory");
  const uint32_t slab = sb + wg * SLAB;
  const int mi = lane / 8, t = lane % 8;
#pragma unroll
  for (int j = 0; j < BN / 8; j += 2) {
    const int tok = wq * 16 + (mi & 1) * 8 + t, jj = j + mi / 2;
    const uint32_t addr = jj < 16 ? slab + (jj / 8) * 8192 + tok * 128 + (((jj % 8) ^ (tok & 7)) << 4)
                                  : slab + 16384 + tok * 32 + (jj - 16) * 16;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(pk(acc[4 * j], acc[4 * j + 1])), "r"(pk(acc[4 * j + 2], acc[4 * j + 3])),
                    "r"(pk(acc[4 * j + 4], acc[4 * j + 5])), "r"(pk(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
  if ((threadIdx.x & 127) == 0) {
    mb_wait(su32(&tdone), 0);
    const int tok0 = tt * TT + wg * 64;
    reduce2(&omap, rt * 128, tok0, slab);
    reduce2(&omap, rt * 128 + 64, tok0, slab + 8192);
    reduce2(&omap16, nrt * 128 + rt * 16, tok0, slab + 16384);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), 12000, cudaEnableDefault, &q);
    if (q != cudaDriverEntryPointSuccess) throw std::runtime_error("cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap map2(const void* p, uint64_t inner, uint64_t outer, uint32_t b0, uint32_t b1, bool swz, bool promote) {
  CUtensorMap m;
  cuuint64_t dims[2] = {inner, outer};
  cuuint64_t strides[1] = {inner * 2};
  cuuint32_t box[2] = {b0, b1};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                                 promote ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
  return m;
}

template <int ST, int ZL>
void launch(const void* x, const void* wp, void* out, void* ticket, int M, int N, int K, int KS, cudaStream_t stream) {
  if (M != 2 * TT || N % BN || K % (64 * KS) || K / 64 / KS < ST) throw std::runtime_error("t144: shape");
  constexpr int SMEM = ST * STAGE + 1024;
  static_assert(2 * SLAB <= ST * STAGE, "t144: the slabs reuse the ring");
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(kern<ST, ZL>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    // The reduce waits for every CTA's ticket, so the whole grid must be resident at once.
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern<ST, ZL>, 384, SMEM);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (occ * sms < 2 * (N / BN) * KS) throw std::runtime_error("t144: the grid is not one wave");
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2 * (N / BN) * KS, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = stream;
  const CUtensorMap xmap = map2(x, K, M, 64, TT, true, true);
  const CUtensorMap omap = map2(out, N, M, 64, 64, true, false);
  const CUtensorMap omap16 = map2(out, N, M, 16, 64, false, false);
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kern<ST, ZL>, xmap, omap, omap16, (const bf16*)wp, (bf16*)out,
                                           (unsigned long long*)ticket, M, N, K);
  if (e != cudaSuccess) throw std::runtime_error(std::string("t144 launch: ") + cudaGetErrorString(e));
}
}  // namespace t144
"""


def t144_pack(w, ks):
    """W [N, K] -> stage-major boxes [stage][ks * NRT + rt][144][64]: box (i, ks, rt) holds tile rt's rows (rt*128..+127
    then NRT*128 + rt*16..+15) of K group ks * KG / KS + i, 128-byte swizzled (logical 16-byte chunk c of row r at
    chunk c ^ (r % 8))."""
    n, k = w.shape
    nrt, kg = n // 144, k // 64
    ns = kg // ks
    dev = w.device
    rt = torch.arange(nrt, device=dev)[:, None]
    rows = torch.cat([rt * 128 + torch.arange(128, device=dev), nrt * 128 + rt * 16 + torch.arange(16, device=dev)], 1)
    blk = w[rows.reshape(-1)].view(nrt, 144, ks, ns, 8, 8).permute(3, 2, 0, 1, 4, 5).reshape(ns, ks * nrt, 144, 8, 8)
    r = torch.arange(144, device=dev)
    src = torch.arange(8, device=dev)[None, :] ^ (r[:, None] % 8)
    return blk[:, :, r[:, None], src, :].reshape(ns, ks * nrt, 144, 64).contiguous()


def _build_t144():
    variants = sorted({v for v, _ in T144_TABLE.values()})
    names = [f"t144_{v[0]}_{v[1]}" for v in variants]
    sig = "(const void* x, const void* wp, void* out, void* ticket, int M, int N, int K, int KS, cudaStream_t s)"
    defs = [f"void {nm}{sig} {{ t144::launch<{v[0]}, {v[1]}>(x, wp, out, ticket, M, N, K, KS, s); }}"
            for nm, v in zip(names, variants)]
    binding = "\n".join(f"void {nm}{sig};" for nm in names) + r"""
#include <ATen/cuda/CUDAContext.h>
void t144_gemm(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ticket, int64_t cid, int64_t KS) {
  static void (*const fns[])""" + sig + " = {" + ", ".join(names) + r"""};
  fns[cid](x.data_ptr(), wp.data_ptr(), out.data_ptr(), ticket.data_ptr(), x.size(0), out.size(1), x.size(1), KS,
           at::cuda::getCurrentCUDAStream());
}
"""
    src = T144_CUDA.replace("{REGS}", "{" + ", ".join(f"%{i}" for i in range(72)) + "}")
    src = src.replace("CONS", ", ".join(f'"+f"(d[{i}])' for i in range(72)))
    mod = _load(
        name=f"bf16_proj_{VERSION}_t144",
        cpp_sources=["#include <cstdint>\n#include <cuda_runtime.h>\n" + binding],
        cuda_sources=[src + "\n" + "\n".join(defs)],
        functions=["t144_gemm"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
        extra_ldflags=["-lcuda"],
    )
    return mod.t144_gemm, variants


def _build_lt():
    return _load(
        name=f"bf16_proj_{VERSION}_lt",
        cpp_sources=[LT_SRC],
        functions=["lt_plan", "lt_run"],
        with_cuda=True,
        extra_ldflags=["-lcublasLt"],
    )


def _largem_name(v):
    bn, kc, kb, two, nwg, zf, cat, cm, cn, ck, cks = v
    return f"run_{bn}_{kc}_{kb}_{int(two)}_{nwg}_{int(zf)}_{int(cat)}_{cm}_{cn}_{ck}_{cks}"


def _largem_variant(layer, c, m):
    """The router entries carry their M, N, K and K split as template constants."""
    ct = (m, 256, 8192, c[3]) if layer == "router" and m in (32, 128) else (0, 0, 0, 0)
    return (c[0], c[1], c[2], layer == "router", c[4], int(c[5]), c[6]) + ct


def _build_largem(variants=None, tag=""):
    variants = sorted(variants or {_largem_variant(layer, c, m) for (layer, m), c in LARGEM_TABLE.items()})
    structs = []
    for bn in sorted({v[0] for v in variants} | {2 * v[0] for v in variants if v[6]}):
        n = bn // 2
        structs.append(LARGEM_WGMMA.replace("BN_", str(bn))
                       .replace("{REGS}", "{" + ", ".join(f"%{i}" for i in range(n)) + "}")
                       .replace("%NA", f"%{n}").replace("%NB", f"%{n + 1}").replace("%NS", f"%{n + 2}")
                       .replace("CONS", ", ".join(f'"+f"(d[{i}])' for i in range(n))))
    defs = []
    for v in variants:
        bn, kc, kb, two, nwg, zf, cat, cm, cn, ck, cks = v
        targs = f"{bn}, {largem_stages(bn, kb, two, nwg, kc)}, {kc}, {kb}, {'true' if two else 'false'}, {nwg}, {int(zf)}, {'true' if cat else 'false'}, {cm}, {cn}, {ck}, {cks}"
        defs.append(f"void {_largem_name(v)}_raw{LARGEM_RAW} {{ launch<{targs}>(x, M, K, xstride, w, w2, out, n, ks, sync, pdl, stream); }}")
    mod = _load(
        name=f"bf16_proj_{VERSION}_largem{tag}",
        cpp_sources=["#include <ATen/cuda/CUDAContext.h>"] + [
            f"void {_largem_name(v)}_raw{LARGEM_RAW};\n"
            f"void {_largem_name(v)}{LARGEM_SIG} {{ {_largem_name(v)}_raw(x.data_ptr(), x.size(0), x.size(1), x.stride(0), w.data_ptr(),"
            " w2.data_ptr(), out.data_ptr(), n, ks, sync.data_ptr<int>(), pdl, at::cuda::getCurrentCUDAStream()); }"
            for v in variants] + [
            "void swap_launch(const void* x, int M, int K, int64_t xstride, const void* w, void* out, int64_t n, bool pdl, cudaStream_t stream);\n"
            "void largem_swap(torch::Tensor x, torch::Tensor w, torch::Tensor out, bool pdl) { swap_launch(x.data_ptr(), x.size(0), x.size(1),"
            " x.stride(0), w.data_ptr(), out.data_ptr(), out.size(1), pdl, at::cuda::getCurrentCUDAStream()); }"],
        cuda_sources=PDL_CUDA + LARGEM_CUDA.replace("WGMMA_STRUCTS", "\n".join(structs)) + "\n".join(defs),
        functions=[_largem_name(v) for v in variants] + ["largem_swap"],
        extra_cuda_cflags=[f"-DOKC_PDL={int(PDL)}", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
        extra_ldflags=["-lcuda"],
    )
    return {v: getattr(mod, _largem_name(v)) for v in variants} | {"swap": mod.largem_swap}


def _build_tma():
    return _load(
        name=f"bf16_proj_{VERSION}_tma",
        cpp_sources=[TMA_CPP_SRC],
        cuda_sources=[TMA_CUDA_SRC.replace("WGMMA_FNS", _tma_wgmma(64))],
        functions=["tma_proj"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
    ).tma_proj


# sm kernel per exact (layer, m), checked before every other table: (R, NT, ST, U, NC, NE, MINB). NE 0 patches exceptions in the consumers.
# An eighth value 1 forces the 8-row records at an R that divides by 16, so x is read once per unit. A ninth value 1 selects the variable-length 11-bit records (NE 0, 16-row).
SM_TABLE = {
    ('pooler', 32): (32, 32, 5, 4, 4, 4, 1, 1),
    ('unpooler', 32): (64, 32, 3, 4, 4, 2, 1),
    ('o', 32): (64, 32, 3, 4, 4, 2, 1),
    ('pooler', 16): (32, 16, 5, 4, 8, 0, 1, 0, 1),
    ('unpooler', 16): (32, 16, 3, 4, 4, 2, 2),
    ('o', 16): (32, 16, 3, 4, 4, 2, 2),
    ('qkv_gate', 16): (24, 16, 4, 8, 4, 0, 1),
    ('unpooler', 8): (8, 8, 4, 16, 8, 2, 1),
    ('o', 8): (32, 8, 3, 4, 4, 2, 2),
    ('pooler', 8): (16, 8, 3, 8, 4, 2, 2),
    ('qkv_gate', 8): (24, 8, 4, 8, 4, 0, 1),
}
# A CTA's shared memory must fit its residency hint; an sm entry whose exception lists would not fit keeps the kernel below it.
SM_SMEM_LIMIT = 227 * 1024
WEIGHT_ROWS = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192}


SM_CUDA = r"""
__device__ __forceinline__ uint4 sm_ldm(const uint8_t* p) {
  uint4 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(rz_smem(p)));
  return v;
}
__device__ __forceinline__ int2 sm_e(const int2* p) {
  int2 v;
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(rz_smem(p)));
  return v;
}
__device__ __forceinline__ uint4 sm_ldm2(const uint8_t* p) {
  uint32_t d0, d1;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(d0), "=r"(d1) : "r"(rz_smem(p)));
  return make_uint4(d0, 0u, d1, 0u);
}
__device__ __forceinline__ uint2 sm_ld2(const uint8_t* p) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(rz_smem(p)));
  return v;
}
__device__ __forceinline__ void sm_tma(void* dst, const CUtensorMap* map, uint64_t* bar, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %3, %4}], [%2];\n"
      :: "r"(rz_smem(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(rz_smem(bar)), "r"(0), "r"(c2) : "memory");
}
__device__ __forceinline__ uint32_t sm_word(const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t sm_ld1(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(rz_smem(p)));
  return v;
}
// NE 0: the two high-byte registers of a code word whose second sign sits in the next byte, so one rotate replaces two shifts.
__device__ __forceinline__ void sm_hi(uint32_t q, uint32_t base4, uint32_t& h0, uint32_t& h1) {
  h0 = (q & 0x87878787u) + base4;
  h1 = (((q >> 4) | (q << 28)) & 0x87878787u) + base4;
}
__device__ __forceinline__ uint4 sm_prm(uint32_t lo0, uint32_t lo1, uint32_t h0, uint32_t h1) {
  return make_uint4(__byte_perm(lo0, h0, 0x5140), __byte_perm(lo0, h0, 0x7362), __byte_perm(lo1, h1, 0x5140), __byte_perm(lo1, h1, 0x7362));
}
// NE 0: a weight outside the 12-bit window decodes clamped. Every lane of a consumer warp holds the warp's next list entry {stage << 13 | unit << 9 |
// high-byte register << 5 | lane, XOR into that register}; the common path per unit is one compare, a hit one predicated pass over the registers
// and one shared load. The weights steer this; nothing branches on x.
template <int NH>
__device__ __forceinline__ void sm_lpatch(uint32_t (&hi)[NH], int2& e, const int2*& lp, uint32_t want, int lane) {
  while (((uint32_t)e.x >> 9) == want) {
    const uint32_t c = ((uint32_t)e.x >> 5) & 15u, v = ((uint32_t)e.x & 31u) == (uint32_t)lane ? (uint32_t)e.y : 0u;
#pragma unroll
    for (int q = 0; q < NH; q++) hi[q] ^= c == (unsigned)q ? v : 0u;
    lp++;
    e = sm_e(lp);
  }
}

// R weight rows per CTA over all of K, NT tokens. One producer thread fills an ST-stage ring whose stage holds U 64-k units: the x
// tiles [U][NT x 128 B] (one 3D TMA box, 128-byte swizzle, rows past M zero) and the units' 12-bit records (one bulk copy; the records
// are stage-major, so every CTA reads one contiguous region at any moment). NC consumer warps split the row blocks and, inside the
// stage, the units; a warp first loads all of a unit from shared memory, the last unit's loads hand the slot back, then per k16 step
// lane (g, t) decodes rows g and g + 8 of its block, the two n8 B fragments, and issues them against the x tile as the A operand.
// NE exception warps own every NE-th stage in turn and every one of them waits on and arrives at every stage, so a slot is refilled
// only after each has passed it and a parity wait never matches an earlier fill's phase whatever ST % NE is;
// lane = token, each reads x from the tile into a private sum, walking a k-sorted list that
// came with stage 0. Weights steer that walk; nothing branches on x. At NE 0 no such warp exists: each consumer warp's list comes with stage 0 instead. No global load runs beside the async copies: at two CTAs per SM an
// exception warp gathering x from L2 read wrong ring slots. The ring's start holds the k parts' partials at the end, summed once.
// XV: a stage's records are xexp_pack's block, 1408 B a (unit, row block) with each lane's third code bits moved out, then the group's
// {lane bitmap, first word} headers, then one extension word per bitmap lane. A lane without a word has every weight in the four-value window.
template <int R, int NT, int ST, int U, int NC, int NE, int MINB, int F8 = 0, int XV = 0>
__global__ void __launch_bounds__((NC + 1 + NE) * 32, MINB) sm_kernel(
    const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wrec, const int2* __restrict__ ptab, int lmaxa,
    bf16* __restrict__ out, int M, int N, int K, uint32_t base4a) {
  static_assert(!XV || (NE == 0 && R % 16 == 0 && !F8), "the variable-length records are built for the NE 0 16-row path");
  const int lmax = XV ? lmaxa & 0xFFF : lmaxa;  // XV: lists | first ST stages' block / 128 << 12 | table bytes / 16 << 22
  const uint32_t base4 = XV ? (base4a & 0xFFu) * 0x01010101u : base4a, wb4 = ((base4a >> 8) & 0xFFu) * 0x01010101u;
  constexpr bool N8 = R % 16 != 0 || F8;  // 8-row records: a warp owns all of the CTA's R / 8 n8 blocks of its k part
  constexpr int RB = N8 ? 1 : R / 16, NBW = N8 ? R / 8 : 2, NTB = NT == 8 ? 1 : NT / 16, KQ = NC / RB, XB = NT * 128;
  constexpr int RECB = N8 ? NBW * 768 : RB * 1536, THREADS = (NC + 1 + NE) * 32;
  constexpr int STAGE = (U * (XB + RECB) + 1023) / 1024 * 1024, RP = R + (40 - R % 32) % 32, R4 = R / 4, CP = R + 1;
  // Swapped operands at 8 tokens: the decoded weights fill the m16 A operand (two 8-row blocks), x the n8 B operand.
  constexpr bool SW = NT == 8 && R >= 16;
  constexpr int NP = N8 ? (NBW + 1) / 2 : 1;
  static_assert(NC % RB == 0 && U % KQ == 0, "warps split the row blocks and the stage's units evenly");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  __shared__ __align__(8) uint64_t full[ST], empty[ST];
  const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0), lane = threadIdx.x % 32;
  const int rt = blockIdx.x, nst = K / 64 / U;
  const uint32_t xsb = XV ? (((uint32_t)lmaxa >> 12) & 0x3FFu) * 128u : (uint32_t)(U * RECB), xtb = XV ? ((uint32_t)lmaxa >> 22) * 16u : 0u;
  const uint8_t* src = wrec + (size_t)rt * xsb;
  const size_t sstride = (size_t)(N / R) * xsb;
  int2* tab = reinterpret_cast<int2*>(smem + ST * STAGE);
  float* ecorr = reinterpret_cast<float*>(tab + NE * lmax);  // [NE][token][CP]; the odd stride keeps a row's lanes on their own banks
  constexpr int EL = NE > 0 ? NE : NC;
  const uint32_t tabb = EL * lmax * 8 + xtb;
  const uint32_t* tabx = reinterpret_cast<const uint32_t*>(tab + EL * lmax);  // XV: this CTA's {offset / 128 | bytes / 128 << 20} of stages ST on
  auto issue = [&](int i) {
    const int s = i % ST;
    if (i >= ST) rz_wait(&empty[s], (i / ST - 1) & 1);
    const uint8_t* sp = src + (size_t)i * sstride;
    uint32_t sb = xsb;
    if constexpr (XV) {
      if (i >= ST) {  // the wait above follows every consumer past stage 0, so the table has landed
        const uint32_t tw = tabx[i - ST];
        sp = wrec + (size_t)(tw & 0xFFFFFu) * 128;
        sb = (tw >> 20) * 128;
      }
    }
    rz_expect_tx(&full[s], sb + U * XB + (i == 0 ? tabb : 0));
    uint8_t* st = smem + s * STAGE;
    rz_bulk(st + U * XB, sp, sb, &full[s]);
    if (i == 0) rz_bulk(tab, reinterpret_cast<const uint8_t*>(ptab) + (size_t)rt * tabb, tabb, &full[s]);
    sm_tma(st, &xmap, &full[s], i * U);
  };
  // Stage 0's records leave first: they need no descriptor, and the empty barriers are not touched before the block barrier.
  if (warp == NC && lane == 0) {
    for (int s = 0; s < ST; s++) rz_mbar_init(&full[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    rz_expect_tx(&full[0], xsb + U * XB + tabb);
    rz_bulk(smem + U * XB, src, xsb, &full[0]);
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
    sm_tma(smem, &xmap, &full[0], 0);
    rz_bulk(tab, reinterpret_cast<const uint8_t*>(ptab) + (size_t)rt * tabb, tabb, &full[0]);
    for (int s = 0; s < ST; s++) rz_mbar_init(&empty[s], NC + NE);
  }
  __syncthreads();

  float c[NTB][NBW][4];
  const int rb = warp % RB, kq = warp / RB;
  if (warp == NC) {
    if (lane == 0)
      for (int i = 1; i < nst; i++) issue(i);
  } else if (warp > NC) {
    if constexpr (NE > 0) {
    const int ew = warp - NC - 1;
    float* cr = ecorr + ew * NT * CP;
    if (lane < NT)
      for (int q = 0; q < R; q++) cr[lane * CP + q] = 0.f;
    rz_wait(&full[0], 0);
    const int2* lp = tab + ew * lmax;
    int2 e = sm_e(lp);
    for (int i = 0; i < nst; i++) {
      const int s = i % ST;
      rz_wait(&full[s], (i / ST) & 1);
      const uint8_t* st = smem + s * STAGE;
      const int kbeg = i * U * 64, kend = kbeg + U * 64;
      while (i % NE == ew && (e.x & 0xFFFF) < kend) {
        if (lane < NT) {
          const int kl = (e.x & 0xFFFF) - kbeg, u = kl >> 6, kc = kl & 63;
          const bf16 v = *reinterpret_cast<const bf16*>(st + u * XB + lane * 128 + (((kc >> 3) ^ (lane & 7)) << 4) + (kc & 7) * 2);
          cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(v);
        }
        lp++;
        e = sm_e(lp);
      }
      __syncwarp();
      if (lane == 0) rz_arrive(&empty[s]);
    }
    }
  } else {
    const int2* lp = tab + warp * lmax;
    int2 le = make_int2(-1, 0);
    if constexpr (NE == 0) { rz_wait(&full[0], 0); le = sm_e(lp); }
#pragma unroll
    for (int tb = 0; tb < NTB; tb++)
#pragma unroll
      for (int nb = 0; nb < NBW; nb++) c[tb][nb][0] = c[tb][nb][1] = c[tb][nb][2] = c[tb][nb][3] = 0.f;
    const int row = lane & 15, half = lane >> 4;
    for (int i = 0; i < nst; i++) {
      const int s = i % ST;
      rz_wait(&full[s], (i / ST) & 1);
      const uint8_t* st = smem + s * STAGE;
#pragma unroll
      for (int uu = 0; uu < U / KQ; uu++) {
        const int u = kq + uu * KQ;
        const uint8_t* rec = st + U * XB + u * RECB;
        uint4 r[N8 ? NBW : 3];
        uint2 q8[N8 ? NBW : 1];
        uint32_t ub4 = base4;
        if constexpr (XV) {
          const uint8_t* xr = st + U * XB;
          const int g = u * RB + rb;
          const uint8_t* rp = xr + g * 1408;
          r[0] = rz_lds(rp + lane * 16); r[1] = rz_lds(rp + 512 + lane * 16);
          const uint2 c01 = sm_ld2(rp + 1024 + lane * 8);
          const uint32_t c2 = sm_ld1(rp + 1280 + lane * 4);
          const uint2 hd = sm_ld2(xr + U * RB * 1408 + g * 8);
          uint32_t ltm;
          asm("mov.u32 %0, %%lanemask_lt;" : "=r"(ltm));
          const uint32_t ew0 = sm_ld1(xr + U * RB * 1416 + (hd.y + __popc(hd.x & ltm)) * 4);
          const bool has = (hd.x >> lane) & 1u;
          const uint32_t ew = has ? ew0 : 0u;
          ub4 = has ? base4 : wb4;
          constexpr uint32_t XM = 0x44444444u;
          r[2] = make_uint4((c01.x & ~XM) | (ew & XM), (c01.y & ~XM) | ((ew >> 1) & XM), (c2 & ~XM) | ((ew << 1) & XM),
                            ((c01.x >> 2) & 0x11111111u) | ((c01.y >> 1) & 0x22222222u) | ((c2 << 1) & 0x88888888u) | ((ew << 2) & XM));
        } else if constexpr (N8) {
#pragma unroll
          for (int nb = 0; nb < NBW; nb++) {
            r[nb] = rz_lds(rec + nb * 768 + lane * 16);
            q8[nb] = sm_ld2(rec + nb * 768 + 512 + lane * 8);
          }
        } else {
          const uint8_t* rp = rec + rb * 1536 + lane * 16;
          r[0] = rz_lds(rp); r[1] = rz_lds(rp + 512); r[2] = rz_lds(rp + 1024);
        }
        const uint8_t* xt = st + u * XB + row * 128;
        uint4 a[4][NTB];
#pragma unroll
        for (int J = 0; J < 4; J++)
#pragma unroll
          for (int tb = 0; tb < NTB; tb++) {
            if constexpr (NT == 8) a[J][tb] = sm_ldm2(st + u * XB + (lane & 7) * 128 + (((2 * J + ((lane >> 3) & 1)) ^ (lane & 7)) << 4));
            else a[J][tb] = sm_ldm(xt + (((2 * J + half) ^ (row & 7)) << 4) + tb * 2048);
          }
        if (uu == U / KQ - 1) {
          __syncwarp();
          if (lane == 0) rz_arrive(&empty[s]);
        }
        uint32_t hi[N8 ? 4 * NBW : 8];
        uint4 dh[N8 ? NBW * 2 : 4];
        if constexpr (NE == 0) {  // the high bytes first, patched, then every permute
          if constexpr (N8) {
#pragma unroll
            for (int nb = 0; nb < NBW; nb++) {
              sm_hi(q8[nb].x, base4, hi[4 * nb], hi[4 * nb + 1]);
              sm_hi(q8[nb].y, base4, hi[4 * nb + 2], hi[4 * nb + 3]);
            }
          } else {
#pragma unroll
            for (int J = 0; J < 4; J++) sm_hi(sm_word(r[2], J), ub4, hi[2 * J], hi[2 * J + 1]);
          }
          sm_lpatch<(N8 ? 4 * NBW : 8)>(hi, le, lp, (uint32_t)(i << 4 | uu), lane);
          if constexpr (N8) {
#pragma unroll
            for (int nb = 0; nb < NBW; nb++) {
              dh[2 * nb] = sm_prm(r[nb].x, r[nb].y, hi[4 * nb], hi[4 * nb + 1]);
              dh[2 * nb + 1] = sm_prm(r[nb].z, r[nb].w, hi[4 * nb + 2], hi[4 * nb + 3]);
            }
          } else {
#pragma unroll
            for (int J = 0; J < 4; J++) dh[J] = sm_prm(sm_word(r[0], J), sm_word(r[1], J), hi[2 * J], hi[2 * J + 1]);
          }
        }
        if constexpr (N8) {
#pragma unroll
          for (int j = 0; j < 2; j++) {
            uint4 d[NBW];
#pragma unroll
            for (int nb = 0; nb < NBW; nb++) {
              if constexpr (NE == 0) d[nb] = dh[2 * nb + j];
              else d[nb] = j == 0 ? z12_decode8(r[nb].x, r[nb].y, q8[nb].x, base4) : z12_decode8(r[nb].z, r[nb].w, q8[nb].y, base4);
            }
            if constexpr (SW) {
#pragma unroll
              for (int p = 0; p < NP; p++) {
                const uint4 d0 = d[2 * p], d1 = 2 * p + 1 < NBW ? d[2 * p + 1 < NBW ? 2 * p + 1 : 0] : make_uint4(0u, 0u, 0u, 0u);
                mma_bf16(c[0][p], make_uint4(d0.x, d1.x, d0.y, d1.y), a[2 * j][0].x, a[2 * j][0].z);
                mma_bf16(c[0][p], make_uint4(d0.z, d1.z, d0.w, d1.w), a[2 * j + 1][0].x, a[2 * j + 1][0].z);
              }
            } else {
#pragma unroll
              for (int tb = 0; tb < NTB; tb++)
#pragma unroll
                for (int nb = 0; nb < NBW; nb++) mma_bf16(c[tb][nb], a[2 * j][tb], d[nb].x, d[nb].y);
#pragma unroll
              for (int tb = 0; tb < NTB; tb++)
#pragma unroll
                for (int nb = 0; nb < NBW; nb++) mma_bf16(c[tb][nb], a[2 * j + 1][tb], d[nb].z, d[nb].w);
            }
          }
        } else {
#pragma unroll
          for (int J = 0; J < 4; J++) {
            uint4 d;
            if constexpr (NE == 0) d = dh[J];
            else d = z12_decode8(sm_word(r[0], J), sm_word(r[1], J), sm_word(r[2], J), base4);
            if constexpr (SW) {
              mma_bf16(c[0][0], make_uint4(d.x, d.z, d.y, d.w), a[J][0].x, a[J][0].z);
            } else {
#pragma unroll
              for (int tb = 0; tb < NTB; tb++) {
                mma_bf16(c[tb][0], a[J][tb], d.x, d.y);
                mma_bf16(c[tb][1], a[J][tb], d.z, d.w);
              }
            }
          }
        }
      }
    }
  }
  __syncthreads();  // the ring is drained: its start holds the partials

  float* red = reinterpret_cast<float*>(smem);  // red[k part][token][RP]: rows fastest, padded so 8-byte stores do not conflict
  if (SW && warp < NC) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int p = 0; p < NP; p++) {
      float* r0 = red + (kq * NT + 2 * t) * RP + (N8 ? 16 * p : rb * 16) + g;
      r0[0] = c[0][p][0];
      r0[RP] = c[0][p][1];
      if (!N8 || 2 * p + 1 < NBW) {
        r0[8] = c[0][p][2];
        r0[RP + 8] = c[0][p][3];
      }
    }
  } else if (warp < NC) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int tb = 0; tb < NTB; tb++)
#pragma unroll
      for (int nb = 0; nb < NBW; nb++) {
        float* r0 = red + (kq * NT + tb * 16 + g) * RP + rb * 16 + nb * 8 + 2 * t;
        *reinterpret_cast<float2*>(r0) = make_float2(c[tb][nb][0], c[tb][nb][1]);
        if constexpr (NT > 8) *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(c[tb][nb][2], c[tb][nb][3]);
      }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < R4 * M; idx += THREADS) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < NE; q++) {
      const float* e = ecorr + (q * NT + tt) * CP + row;
      v.x += e[0]; v.y += e[1]; v.z += e[2]; v.w += e[3];
    }
#pragma unroll
    for (int q = 0; q < KQ; q++) {
      const float4 u = *reinterpret_cast<const float4*>(red + (q * NT + tt) * RP + row);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(out + (size_t)tt * N + (size_t)rt * R + row) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
  }
}

template <int R, int NT, int ST, int U, int NC, int NE, int MINB, int F8 = 0, int XV = 0>
void sm_launch(const void* x, const void* wrec, const void* ptab, int lmax, void* out, int M, int N, int K, uint32_t base4,
               cudaStream_t stream) {
  constexpr int STAGE = (U * (NT * 128 + (R % 16 ? R / 8 * 768 : R / 16 * 1536)) + 1023) / 1024 * 1024;
  auto kern = sm_kernel<R, NT, ST, U, NC, NE, MINB, F8, XV>;
  if (M > NT || N % R || K % (64 * U)) throw std::runtime_error("sm: shape does not divide into this variant's tiles");
  const cudaError_t ea = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024 / MINB - 8192);
  if (ea != cudaSuccess) throw std::runtime_error(std::string("sm attribute failed: ") + cudaGetErrorString(ea));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / R, 1, 1);
  cfg.blockDim = dim3((NC + 1 + NE) * 32, 1, 1);
  const int lm = XV ? lmax & 0xFFF : lmax;
  cfg.dynamicSmemBytes = ST * STAGE + 1024 + NE * (lm * 8 + NT * (R + 1) * 4) + (NE == 0 ? NC * lm * 8 : 0) + (XV ? ((unsigned)lmax >> 22) * 16 : 0);
  cfg.stream = stream;
  CUtensorMap xmap;
  cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)K / 64};
  cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)NT, (cuuint32_t)U};
  cuuint32_t estr[3] = {1, 1, 1};
  const CUresult r = rz_encode_fn()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, estr,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("sm tensor map: " + std::to_string((int)r));
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, xmap, (const uint8_t*)wrec, (const int2*)ptab, lmax, (bf16*)out, M, N, K, base4);
  if (err != cudaSuccess) throw std::runtime_error(std::string("sm launch failed: ") + cudaGetErrorString(err));
}
"""

SM_SIG = "(const void* x, const void* wrec, const void* ptab, int lmax, void* out, int M, int N, int K, uint32_t base4, cudaStream_t stream)"


def sm_records8(w, base, R, U):
    """Records of 8 rows by 64 k, 768 B: lane (g, t) holds 16 low bytes, then past all lanes' its two code words, one per pair of k16 steps
    (z12_decode8's rule: weights 0..3 are step J, 4..7 step J + 1, each weight i at row g, k = 16 J + 8 (i >> 1) + 2 t + (i & 1)).
    Stage-major: [stage][CTA][unit][n8 block][768]. Decodes to the same clamped weights as pack_z12 with this base."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    low = bits & 0xFF
    nib = ((bits >> 15) << 3) | (((bits >> 8) & 0x7F) - base).clamp(0, 7)
    split = (n // 8, 8, k // 64, 2, 2, 2, 4, 2)  # block, g, unit, j, s, half, t, e: row 8 block + g, k 64 unit + 16 (2 j + s) + 8 half + 2 t + e
    lows = low.reshape(split).permute(0, 2, 1, 6, 3, 4, 5, 7).reshape(n // 8, k // 64, 32, 16)
    q = nib.reshape(split).permute(0, 2, 1, 6, 3, 5, 7, 4)  # block, unit, g, t, j, half, e, s
    a, b = q[..., 0], q[..., 1]
    codes = (((a >> 3) << 7) | ((b & 7) << 4) | ((b >> 3) << 3) | (a & 7)).reshape(n // 8, k // 64, 32, 8)
    rec = torch.cat([lows.flatten(2), codes.flatten(2)], 2).to(torch.uint8)  # [n8 block][unit][768]
    nb = R // 8
    return rec.view(n // R, nb, k // 64 // U, U, 768).permute(2, 0, 3, 1, 4).contiguous()


def sm_list(w, R, U, NC, base, n8):
    """NE 0's lists [CTA][NC][lmax] of {stage << 13 | unit << 9 | c << 5 | lane, XOR into high-byte register c at byte 2 half + e}, sorted, closed by -1.
    The thread (warp, lane 4 g + t) holds row g of its block at k = 16 J + 8 half + 2 t + e of its units. 16-row blocks: warp = k part * blocks + block,
    row g + 8 h, c = 2 J + h. 8-row blocks: warp = k part, all blocks, c = 4 block + J."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    code = (((bits >> 8) & 0x7F) - base).clamp(0, 7)
    dbits = ((bits >> 15) << 15) | ((base + code) << 8) | (bits & 0xFF)
    r, kk = (dbits != bits).nonzero().unbind(1)
    assert bool((((bits ^ dbits)[r, kk]) & 0xFF == 0).all()), "clamping must leave the low byte"
    kl, unit, rc = kk % 64, kk // 64, r % R
    J, half, t, e = kl // 16, (kl % 16) // 8, (kl % 8) // 2, kl % 2
    stage, u = unit // U, unit % U
    if n8:
        kq, uu = u % NC, u // NC
        wp, c = kq, 4 * (rc // 8) + J
    else:
        RB = R // 16
        kq, uu = u % (NC // RB), u // (NC // RB)
        wp, c = kq * RB + rc // 16, 2 * J + (rc % 16) // 8
    xv = ((bits ^ dbits)[r, kk] >> 8).long() << (8 * (2 * half + e))
    xv = (xv + 2 ** 31) % 2 ** 32 - 2 ** 31
    lx = (stage << 13) | (uu << 9) | (c << 5) | (4 * (rc % 8) + t)
    wid = (r // R) * NC + wp
    order = torch.argsort(wid * (1 << 30) + lx, stable=True)
    count = torch.bincount(wid, minlength=n // R * NC)
    lmax = (int(count.max()) + 2) // 2 * 2
    start = torch.cat([count.new_zeros(1), torch.cumsum(count, 0)])
    pos = torch.arange(len(r), device=w.device) - start[wid[order]]
    tab = torch.full((n // R * NC, lmax, 2), -1, dtype=torch.int64, device=w.device)
    tab[wid[order], pos] = torch.stack([lx[order], xv[order]], 1)
    return tab.to(torch.int32).contiguous(), lmax


def sm_signs(rec, qoff):
    """NE 0's code words: the second signs (bit 3 of each byte) move to the next byte of their word, rec[..., qoff:] being whole words."""
    q = rec[..., qoff:].reshape(*rec.shape[:-1], -1, 4)
    return torch.cat([rec[..., :qoff], ((q & 0xF7) | torch.roll(q & 8, 1, -1)).flatten(-2)], -1).contiguous()


def sm_rec(p, w, R, U, n8):
    if n8:
        return sm_records8(w, p["base4"] & 0xFF, R, U)
    c, ku, rb, b = p["w"].shape  # [CTA][unit][row block][1536]
    return p["w"].view(c, ku // U, U, rb, b).permute(1, 0, 2, 3, 4).contiguous()


def sm_pack(w, R, U, NE, NC, n8):
    """rz_pack's records for R rows per CTA reordered stage-major, [stage][CTA][unit][row block][1536], and the exception lists
    [CTA][NE][LMAX] of {row in CTA << 16 | k, FP32 value}, k-sorted, each warp holding the entries of its stages, closed by k = 0xFFFF."""
    p = rz_pack(w, R if R % 16 == 0 else 16)
    if NE == 0:
        tab, lmax = sm_list(w, R, U, NC, p["base4"] & 0xFF, n8)
        return {"w": sm_signs(sm_rec(p, w, R, U, n8), 512 if n8 else 1024), "ptab": tab, "lmax": lmax, "base4": p["base4"]}
    esc, eoff = p["esc"], p["eoff"]
    block = torch.repeat_interleave(torch.arange(len(eoff) - 1, device=w.device), eoff[1:] - eoff[:-1])
    row = block * 16 + (esc[:, 0] >> 16).long()
    k = (esc[:, 0] & 0xFFFF).long()
    ctas = w.shape[0] // R
    key = (row // R) * NE + (k // 64 // U) % NE
    order = torch.argsort(key * 65536 + k, stable=True)
    counts = torch.bincount(key, minlength=ctas * NE)
    lmax = (int(counts.max()) + 2) // 2 * 2
    start = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    pos = torch.arange(len(esc), device=w.device) - start[key[order]]
    tab = torch.zeros((ctas * NE, lmax, 2), dtype=torch.int32, device=w.device)
    tab[:, :, 0] = 0xFFFF
    tab[key[order], pos] = torch.stack([(((row % R) << 16) | k)[order].to(torch.int32), esc[:, 1][order]], 1)
    return {"w": sm_rec(p, w, R, U, n8), "ptab": tab.contiguous(), "lmax": lmax, "base4": p["base4"]}




def _xw(b):
    """uint8 [..., 4n] -> int64 words [..., n], little-endian."""
    b = b.long().view(*b.shape[:-1], -1, 4)
    return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)


def _xb(words):
    return torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], -1).flatten(-2).to(torch.uint8)


def xexp_pack(p, w, R, U, ST):
    """sm_pack's NE 0 16-row pack p with the third code bit moved out of every lane whose 32 weights all sit in the best four hi7 values of its
    eight-value window. A stage block is [(unit, row block)][1408]: 1024 low bytes, then per lane the code words c0, c1 as 8 B and c2 as 4 B, the
    fourth word's sign and two code bits in their bits 2 and 6; then per group {bitmap of the lanes with an extension word, the stage's index of the
    first}; then the words, each a lane's third code bits for steps 0 to 3 at bits 2 and 6 of each byte shifted by 0, +1, -1, -2; zero to 128 B.
    A lane with no word decodes its 2-bit codes on the window's base, the others keep code & 3 on p's base, so p's lists patch the same registers.
    Stages under ST sit in fixed slots [stage][CTA][S0]; later blocks follow stage-major at their own sizes, each CTA's {offset / 128 | bytes / 128 << 20}
    riding after its lists. lmax = p's lmax | S0 / 128 << 12 | table bytes / 16 << 22; base4 = p's base | window base << 8."""
    b12 = int(p["base4"]) & 0xFF
    hi7 = (w.contiguous().view(torch.int16).int() >> 8) & 0x7F
    hist = torch.bincount(hi7.flatten(), minlength=128)
    d = int(torch.stack([hist[b12 + i:b12 + i + 4].sum() for i in range(5)]).argmax())
    rec = p["w"]  # [stage][CTA][unit][row block][1536]
    nst, nct, _, RB, _ = rec.shape
    q = _xw(rec[..., 1024:]).view(nst, nct, U, RB, 32, 4)
    f = torch.stack([(q >> (8 * i + 4 * h)) & 7 for i in range(4) for h in range(2)], -1)  # [..., lane, J, 8]
    inw = ((f >= d) & (f <= d + 3)).flatten(-2).all(-1)  # [..., lane]
    f2 = torch.where(inw[..., None, None], f - d, f & 3)
    third = torch.where(inw[..., None, None], torch.zeros_like(f), f >> 2)
    qn, t = q & 0x88888888, torch.zeros_like(q)
    for i in range(4):
        for h in range(2):
            qn = qn | (f2[..., 2 * i + h] << (8 * i + 4 * h))
            t = t | (third[..., 2 * i + h] << (8 * i + 4 * h + 2))
    q0, q1, q2, q3 = qn.unbind(-1)
    t0, t1, t2, t3 = t.unbind(-1)
    c0 = q0 | ((q3 & 0x11111111) << 2)
    c1 = q1 | ((q3 & 0x22222222) << 1)
    c2 = q2 | ((q3 & 0x88888888) >> 1)
    e = t0 | (t1 << 1) | (t2 >> 1) | (t3 >> 2)
    G = U * RB
    has = (~inw).flatten(2, 3)  # [stage][CTA][group][lane]
    dense = torch.cat([rec[..., :1024], _xb(torch.stack([c0, c1], -1)).flatten(-2), _xb(c2)], -1).flatten(2)
    gc = has.sum(-1)
    hdr = _xb(torch.stack([(has.long() << torch.arange(32, device=w.device)).sum(-1), torch.cumsum(gc, -1) - gc], -1)).flatten(2)
    cnt = gc.sum(-1)  # [stage][CTA]
    size = (G * 1416 + cnt * 4 + 127) // 128 * 128
    lmax = int(p["lmax"])
    fits = int(size.max()) <= G * 1536 and lmax < 4096
    S0 = int(size[:ST].max())
    start = (torch.arange(nst, device=w.device)[:, None] * nct + torch.arange(nct, device=w.device)[None, :]) * S0
    span = size[ST:].flatten()
    start[ST:] = (ST * nct * S0 + torch.cumsum(span, 0) - span).view(nst - ST, nct)
    size[:ST] = S0
    vb = torch.zeros(ST * nct * S0 + int(span.sum()), dtype=torch.uint8, device=w.device)
    head = torch.arange(G * 1416, device=w.device)
    vb[(start[..., None] + head).flatten()] = torch.cat([dense, hdr], -1).flatten()
    sel = has.flatten(2)  # [stage][CTA][group * 32] in (group, lane) order
    si, ci, li = sel.nonzero().unbind(1)
    pos = (torch.cumsum(sel.long(), -1) - 1)[si, ci, li]
    eb = _xb(e.flatten(2, 3).flatten(2)[si, ci, li][:, None]).view(-1, 4)
    for j in range(4):
        vb[start[si, ci] + G * 1416 + pos * 4 + j] = eb[:, j]
    TX = (nst - ST + 3) // 4 * 4
    tabx = torch.zeros(nct, TX, dtype=torch.long, device=w.device)
    tabx[:, :nst - ST] = ((start[ST:] // 128) | ((size[ST:] // 128) << 20)).t()
    tabx = torch.where(tabx >= 2 ** 31, tabx - 2 ** 32, tabx).to(torch.int32)
    return {"w": vb, "ptab": torch.cat([p["ptab"].reshape(nct, -1), tabx], 1).contiguous(), "lmax": lmax | (S0 // 128) << 12 | (TX // 4) << 22,
            "base4": b12 | (b12 + d) << 8, "fits": fits}


def sm_name(v):
    return "sm_" + "_".join(str(a) for a in v)


def _build_sm(variants, name):
    """Builds the sm launchers for these variants; returns (gemm, sorted variants)."""
    variants = sorted(set(variants))
    names = [sm_name(v) for v in variants]
    defs = [f"void {nm}{SM_SIG} {{ sm_launch<{', '.join(str(a) for a in v)}>(x, wrec, ptab, lmax, out, M, N, K, base4, stream); }}"
            for nm, v in zip(names, variants)]
    binding = "\n".join(f"void {nm}{SM_SIG};" for nm in names) + r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void sm_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor ptab, int64_t lmax, torch::Tensor out, int64_t cid, int64_t base4) {
  static void (*const fns[])""" + SM_SIG + " = {" + ", ".join(names) + r"""};
  fns[cid](x.data_ptr(), w.data_ptr(), ptab.data_ptr(), (int)lmax, out.data_ptr(), x.size(0), out.size(1),
           x.size(1), (uint32_t)base4, at::cuda::getCurrentCUDAStream());
}
"""
    mod = _load(
        name=name,
        cpp_sources=["#include <cstdint>\n#include <cuda_runtime.h>\n" + binding],
        cuda_sources=[PDL_CUDA + ZFMT_CUDA + rz_source() + SM_CUDA + "\n" + "\n".join(defs)],
        functions=["sm_gemm"],
        extra_cuda_cflags=["-DOKC_PDL=0", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
        extra_ldflags=["-lcuda"],
    )
    return mod.sm_gemm, variants



# pooler m 8 (A8_TABLE): register-direct 12-bit GEMV on the tensor core at the public alygg77 kit's smallm2 geometry
# (Apache-2.0; the design point and the in-register escape patch are theirs, the code and the record layout are our own
# on ztr's 12-bit code). One wave of N/32 CTAs of 1024 threads, each 32 weight rows over the whole K: warp (wr, wk) owns
# a 16-row tile and the K slice wk of KU 64-k units, loads each unit's 48 bytes a lane straight into registers (ST
# units ahead), decodes them into m16n8k16 A fragments and takes x, read from global per unit, as the B operand with
# the 8 tokens as n. A weight outside the code window decodes clamped and is made exact in its A register by XORing
# its true exponent bits back in, from a per-warp list of up to 8 entries ordered by unit; the WK slices meet in one
# shared-memory sum.
A8_TABLE = {("pooler", 8): (2, 16, 8, 1)}  # (WR, WK, KU, ST)

A8_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <stdint.h>

namespace a8 {

// Record words bypass L1; x and the escape words take the read-only path.
__device__ __forceinline__ uint4 ldrec(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint4 ldro4(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t ldro1(const uint32_t* p) {
    uint32_t r;
    asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

// ztr's code: lo0 and lo1 hold the low bytes of weights 0-3 and 4-7, byte i of q weight i's sign << 7 | code and
// weight i + 4's sign << 3 | code << 4; the result is the pairs (0, 1), (2, 3), (4, 5), (6, 7).
__device__ __forceinline__ uint4 dec8(uint32_t lo0, uint32_t lo1, uint32_t q, uint32_t base4) {
    const uint32_t hi0 = (q & 0x87878787u) + base4;
    const uint32_t hi1 = ((q >> 4) & 0x07070707u) + ((q & 0x08080808u) << 4) + base4;
    return make_uint4(__byte_perm(lo0, hi0, 0x5140), __byte_perm(lo0, hi0, 0x7362), __byte_perm(lo1, hi1, 0x5140),
                      __byte_perm(lo1, hi1, 0x7362));
}

__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Lane (g, t) of warp (wr, wk) holds, per unit, rows g and g + 8 of its tile at k 16t .. 16t + 15 of the unit: record
// word l 0 and 1 the low bytes of rows g and g + 8 (k 0-7, then 8-15), l 2 their four code words; A[4 (2 rh + h) + p]
// is the pair p of row half rh at k 8h .. 8h + 7. mma step q reads k 16t + 4q .. + 3, so x's 16 consecutive k of lane t
// are the B fragments of all four steps. A warp's 8 escape words, one a lane in lanes 0 to 7, are read in lane order
// (8 slots a warp keep the list at 32 bytes, one sector, of DRAM): bits 18 up hold the
// unit, 13 to 17 the owning lane, 8 to 11 the A register, 7 which bf16 of it, 0 to 6 the exponent flip.
template <int WR, int WK, int KU, int ST>
__global__ void __launch_bounds__(WR * WK * 32, 1) kern(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ rec,
                                                         const uint32_t* __restrict__ esc, __nv_bfloat16* __restrict__ out,
                                                         int m, int N, uint32_t base4) {
    constexpr int NW = WR * WK, K = WK * KU * 64, R = WR * 16;
    static_assert(KU % ST == 0, "shape");
    __shared__ float4 part[NW][32];
    __shared__ float sums[8][R];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wk = warp / WR;
    const size_t ustride = (size_t)gridDim.x * NW * 3 * 32;
    const size_t gw = (size_t)blockIdx.x * NW + warp;
    const uint4* rp = rec + gw * 96 + lane;
    const uint32_t ent = lane < 8 ? ldro1(esc + gw * 8 + lane) : ~0u;
    uint4 w[ST][3];
#pragma unroll
    for (int s = 0; s < ST; s++)
#pragma unroll
        for (int l = 0; l < 3; l++) w[s][l] = ldrec(rp + s * ustride + l * 32);
    const __nv_bfloat16* xp = x + (size_t)min(g, m - 1) * K + wk * KU * 64 + 16 * t;
    int cur = 0;
    uint32_t pend = __shfl_sync(~0u, ent, 0);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
        for (int s = 0; s < ST; s++) {
            const int u = i + s;
            const uint4 xa = ldro4(xp + u * 64);
            const uint4 xb = ldro4(xp + u * 64 + 8);
            uint32_t A[16];
            {
                const uint4 d00 = dec8(w[s][0].x, w[s][0].y, w[s][2].x, base4), d01 = dec8(w[s][0].z, w[s][0].w, w[s][2].y, base4);
                const uint4 d10 = dec8(w[s][1].x, w[s][1].y, w[s][2].z, base4), d11 = dec8(w[s][1].z, w[s][1].w, w[s][2].w, base4);
                A[0] = d00.x; A[1] = d00.y; A[2] = d00.z; A[3] = d00.w; A[4] = d01.x; A[5] = d01.y; A[6] = d01.z; A[7] = d01.w;
                A[8] = d10.x; A[9] = d10.y; A[10] = d10.z; A[11] = d10.w; A[12] = d11.x; A[13] = d11.y; A[14] = d11.z; A[15] = d11.w;
            }
            if (u + ST < KU)
#pragma unroll
                for (int l = 0; l < 3; l++) w[s][l] = ldrec(rp + (u + ST) * ustride + l * 32);
            for (; (pend >> 18) == (uint32_t)u; pend = ++cur < 8 ? __shfl_sync(~0u, ent, cur) : ~0u) {
                if ((uint32_t)lane != ((pend >> 13) & 31u)) continue;
                const uint32_t slot = (pend >> 8) & 15u, flip = (pend & 0x7Fu) << (8u | ((pend >> 3) & 16u));
#pragma unroll
                for (int r = 0; r < 16; r++) A[r] ^= slot == (uint32_t)r ? flip : 0u;
            }
            mma(c, A[0], A[8], A[1], A[9], xa.x, xa.y);
            mma(c, A[2], A[10], A[3], A[11], xa.z, xa.w);
            mma(c, A[4], A[12], A[5], A[13], xb.x, xb.y);
            mma(c, A[6], A[14], A[7], A[15], xb.z, xb.w);
        }
    }
    part[warp][lane] = make_float4(c[0], c[1], c[2], c[3]);
    __syncthreads();
    if (tid < WR * 128) {
        const int r = tid >> 7, ln = (tid >> 2) & 31, j = tid & 3;
        float v = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < WK; k2++) v += reinterpret_cast<const float*>(&part[k2 * WR + r][ln])[j];
        sums[2 * (ln & 3) + (j & 1)][r * 16 + (ln >> 2) + 8 * (j >> 1)] = v;
    }
    __syncthreads();
    if (tid < 8 * R) {
        const int tok = tid / R, row = tid % R;
        if (tok < m) out[(size_t)tok * N + blockIdx.x * R + row] = __float2bfloat16_rn(sums[tok][row]);
    }
}

}  // namespace a8

template <int WR, int WK, int KU, int ST>
void a8_launch_t(const void* x, const void* rec, const void* esc, void* out, int m, int n, int k, uint32_t base4, cudaStream_t stream) {
    if (m < 1 || m > 8 || k != WK * KU * 64 || n % (WR * 16) != 0) throw std::runtime_error("a8: shape m " + std::to_string(m));
    a8::kern<WR, WK, KU, ST><<<n / (WR * 16), WR * WK * 32, 0, stream>>>((const __nv_bfloat16*)x, (const uint4*)rec,
        (const uint32_t*)esc, (__nv_bfloat16*)out, m, n, base4);
}

void a8_launch(int v, const void* x, const void* rec, const void* esc, void* out, int m, int n, int k, uint32_t base4, cudaStream_t stream) {
    switch (v) {
VARIANTS
    default: throw std::runtime_error("a8: unknown variant");
    }
}
"""


def _build_a8():
    variants = sorted(set(A8_TABLE.values()))
    cases = "\n".join(f"    case {i}: a8_launch_t<{_targs(v)}>(x, rec, esc, out, m, n, k, base4, stream); return;" for i, v in enumerate(variants))
    mod = _load(
        name=f"bf16_proj_{VERSION}_a8",
        cpp_sources=["#include <ATen/cuda/CUDAContext.h>\n"
                     "void a8_launch(int v, const void* x, const void* rec, const void* esc, void* out, int m, int n, int k, uint32_t base4, cudaStream_t stream);\n"
                     "void a8_run(torch::Tensor x, torch::Tensor rec, torch::Tensor esc, torch::Tensor out, int64_t v, int64_t base4) {"
                     " a8_launch((int)v, x.data_ptr(), rec.data_ptr(), esc.data_ptr(), out.data_ptr(), x.size(0), out.size(1), x.size(1),"
                     " (uint32_t)base4, at::cuda::getCurrentCUDAStream()); }"],
        cuda_sources=A8_CUDA.replace("VARIANTS", cases),
        functions=["a8_run"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
    )
    return mod.a8_run, variants


def a8_pack(w, wr, wk, ku):
    """bf16 [N, K] -> a8 records [K/64 units, N/(16 wr) CTAs, wk, wr, 3, 8 g, 4 t, 16 bytes] uint8 on ztr's 12-bit code,
    and per warp up to 8 escape words (unit from bit 18, owning lane at 13, A register at 8, which bf16 of it at 7, the
    exponent flip in bits 0 to 6), sorted by unit and padded with all ones; None when a warp needs more. The window base minimizes the
    largest per-warp escape count. Decode, the escape patch and the reconstruction are verified."""
    n, k = w.shape
    R = wr * 16
    C, NW = n // R, wr * wk
    assert k == wk * ku * 64 and n % R == 0
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    e7 = (bits >> 8) & 0x7F
    rr = torch.arange(n, device=w.device)
    cc = torch.arange(k, device=w.device)
    gw = ((rr // R) * NW)[:, None] + ((cc // (ku * 64)) * wr)[None, :] + ((rr % R) // 16)[:, None]
    G = C * NW
    hist = torch.bincount((gw * 128 + e7).flatten(), minlength=G * 128).view(G, 128)
    below = torch.cat([hist.new_zeros(G, 1), hist.cumsum(1)], 1)
    outside = 16 * ku * 64 - (below[:, 8:] - below[:, :-8])
    base = int((outside.max(0).values * (n * k + 1) + outside.sum(0)).argmin())
    code = (e7 - base).clamp(0, 7)
    sign = bits >> 15
    low = bits & 0xFF
    dbits = (sign << 15) | ((base + code) << 8) | low
    rows, ks = (dbits != bits).nonzero().unbind(1)
    egw = gw[rows, ks]
    count = torch.bincount(egw, minlength=G)
    if len(rows) and int(count.max()) > 8:
        return None
    u = (ks % (ku * 64)) // 64
    lane = (rows % 8) * 4 + (ks % 64) // 16
    reg = 4 * (2 * ((rows % 16) // 8) + (ks % 16) // 8) + (ks % 8) // 2
    entry = (u << 18) | (lane << 13) | (reg << 8) | ((ks % 2) << 7) | (e7[rows, ks] ^ (base + code[rows, ks]))
    order = torch.argsort(egw * 8 + u, stable=True)
    egw, entry = egw[order], entry[order]
    pos = torch.arange(len(egw), device=w.device) - (torch.cumsum(count, 0) - count)[egw]
    esc = torch.full((G, 8), -1, dtype=torch.int64, device=w.device)
    esc[egw, pos] = entry.long()
    esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).to(torch.int32)
    dims = (C, wr, 2, 8, wk, ku, 4, 2, 8)  # cta, wr, row half, g, wk, unit, t, h, j
    lo = low.view(dims).permute(5, 0, 4, 1, 2, 3, 6, 7, 8).reshape(ku, C, wk, wr, 2, 8, 4, 16)
    nib = ((sign << 3) | code).view(dims)
    a, b = nib[..., :4], nib[..., 4:]
    qb = ((a >> 3) << 7) | (a & 7) | ((b >> 3) << 3) | ((b & 7) << 4)  # [..., h, 4]
    q = qb.permute(5, 0, 4, 1, 3, 6, 2, 7, 8).reshape(ku, C, wk, wr, 1, 8, 4, 16)
    rec = torch.cat([lo, q], 4).to(torch.uint8).contiguous()
    r = rec.int()
    lo_back = r[:, :, :, :, :2].reshape(ku, C, wk, wr, 2, 8, 4, 2, 8).permute(1, 3, 4, 5, 2, 0, 6, 7, 8).reshape(n, k)
    qq = r[:, :, :, :, 2].reshape(ku, C, wk, wr, 8, 4, 2, 2, 4).permute(1, 3, 6, 4, 2, 0, 5, 7, 8)
    nb = torch.cat([((qq >> 7) << 3) | (qq & 7), (((qq >> 3) & 1) << 3) | ((qq >> 4) & 7)], -1).reshape(n, k)
    back = ((nb >> 3) << 15) | ((base + (nb & 7)) << 8) | lo_back
    if not torch.equal(back, dbits):
        raise ValueError("a8 records do not decode to the clamped weights")
    e = esc.long() & 0xFFFFFFFF
    live = e != 0xFFFFFFFF
    gi = torch.arange(G, device=w.device)[:, None].expand(G, 8)[live]
    e = e[live]
    eu, el, er, eh, ex = e >> 18, (e >> 13) & 31, (e >> 8) & 15, (e >> 7) & 1, e & 0x7F
    cta, wi = gi // NW, gi % NW
    prow = cta * R + (wi % wr) * 16 + (er // 8) * 8 + el // 4
    pk = (wi // wr) * ku * 64 + eu * 64 + (el % 4) * 16 + ((er % 8) // 4) * 8 + (er % 4) * 2 + eh
    back[prow, pk] ^= ex << 8
    if not torch.equal(back, bits):
        raise ValueError("a8 records plus escapes do not reproduce the weights exactly")
    return {"w": rec, "esc": esc.contiguous(), "base4": base * 0x01010101}

# Router m 2 to 8 (table m 8, TN 8), m 9 to 16 (table m 16, TN 16) and m 17 to 32 (table m 32, TN 32), the K split, on
# the 26-bit pair records with no exception path: per CTA 32 weight rows by TN tokens over a K slice, each weight row's
# hi on A row g and its lo on A row g + 8 of one warp's 16, x as the B operand, two consumer warpgroups on alternate
# slabs. MODE 1.
RPIL_TABLE = {
    ('router', 8): 16,
    ('router', 16): 16,
    ('router', 32): 16,
}

RPIL_CUDA = r"""
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

__device__ __forceinline__ uint32_t rk_smem(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void rk_init(uint32_t bar, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
__device__ __forceinline__ void rk_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void rk_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nRK_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra RK_DONE;\nbra RK_WAIT;\nRK_DONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void rk_tma(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void rk_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint64_t rk_desc(uint32_t a) { return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
__device__ __forceinline__ uint4 rk_lds(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 rk_lds2(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ float rk_ldx(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a) : "memory");
  return __bfloat162float(__ushort_as_bfloat16(v));
}
__device__ __forceinline__ void rk_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void rk_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void rk_red2(float* d, float a, float b) {
  asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(d), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ int rk_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }

RPK_MMA

constexpr int RK_ZEROERS = 4;
constexpr int RK_N = 256, RK_GY = RK_N / 32, RK_STAGES = 8;

static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols, uint64_t row_bytes, int box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {row_bytes};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed");
  return m;
}

// rpil: the router's hi and lo of one weight row on A rows g and g + 8 of a warp's 16, so warp w of a consumer
// warpgroup holds weight rows 8 w to 8 w + 7 and each thread decodes both halves of its 16 weights a slab from one code
// byte each, and sums hi and lo itself. A slab record (6656 bytes): [128 threads][16 B] hi low bytes, the same of lo
// low bytes and of code bytes, then [128 threads][4 B] side words. Thread t = 32 w + 4 g + q, weight 4 s + b sits at
// row 8 w + g, k 16 s + 2 q + b % 2 + 8 (b / 2). Code byte: bit 7 the hi sign, bits 4-6 d's low three bits, bits 0-3
// e; the side word keeps weight b of group s's x (hi sign xor lo sign) at bit (8 b + 7 + s) mod 32 and d's bit 3 at
// (8 b + 3 + s) mod 32. hi high byte = sign | (EB + e); lo high byte = (hi high byte - (d + OFF)) ^ (x << 7).
// MODE 1: OFF 4 and d 15 marks lo zero, cleared by a byte mask. MODE 2: OFF 3 on records with no zero lo.
constexpr int RL_RB = 6656;

__device__ __forceinline__ uint32_t rl_lds1(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}

template <int MODE, int TN, int NS>
__global__ void __launch_bounds__(384, 1) rpil_kernel(
    const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ wrec, float* __restrict__ out, int M,
    int ktiles, int per, int ks, int* __restrict__ sync, uint32_t eb4, uint32_t) {
  constexpr int RB = RL_RB, XB = TN * 128, STAGE = XB + (RB + 1023) / 1024 * 1024;
  constexpr int NA = TN / 2, NV = NA / 2, KS = NV / 2;
  static_assert(TN == 32 || TN == 16 || TN == 8, "m64n{TN}k16");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t s0 = (rk_smem(smem_raw) + 1023) & ~1023u;
  const uint32_t full = s0 + NS * STAGE, scr = full + 1024;
  const int lin = blockIdx.x;
  if (lin >= RK_GY * ks) {
    const int total = M * RK_N / 4, chunk = (total + RK_ZEROERS - 1) / RK_ZEROERS, z = lin - RK_GY * ks;
    for (int idx = z * chunk + threadIdx.x; idx < min(total, (z + 1) * chunk); idx += blockDim.x)
      reinterpret_cast<float4*>(out)[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(sync + 1) : "memory");
    return;
  }
  const int by = lin % RK_GY, bz = lin / RK_GY;
  const int wg = __shfl_sync(0xffffffffu, threadIdx.x / 128, 0), t = threadIdx.x % 128;
  const int n0 = by * 32;
  const int k_step0 = bz * per;
  const int nsteps = min(per, ktiles - k_step0);
  const uint8_t* wsrc = wrec + ((size_t)by * ktiles + k_step0) * RB;
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
    for (int s = 0; s < NS; ++s) rk_init(full + s * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < nsteps; ++i) {
      rk_expect(full + i * 8, XB + RB);
      rk_bulk(s0 + i * STAGE + XB, wsrc + (size_t)i * RB, RB, full + i * 8);
      rk_tma(s0 + i * STAGE, &tx, full + i * 8, (k_step0 + i) * 64, 0);
    }
  }
  __syncthreads();
  if (wg == 0) {
    if (t == 64) {
      const int epoch = atomicAdd(sync, 1) / (RK_GY * ks);
      while (rk_acquire(sync + 1) < RK_ZEROERS * (epoch + 1)) {}
    }
    if (t >= 32) rk_bar_arrive(3, 96 + 256);
  } else {
    float acc[NA];
#pragma unroll
    for (int j = 0; j < NA; ++j) asm volatile("mov.b32 %0, 0;" : "=f"(acc[j]));
    const int warp = t / 32, lane = t % 32, g = lane / 4, q = lane % 4;
    const int row = 8 * warp + g;
    uint4 A[2][4];
    auto stage = [&](int i, uint4 (&a)[4], auto last) {
      rk_wait(full + i * 8, 0);
      const uint32_t w = s0 + i * STAGE + XB;
      const uint4 hq = rk_lds(w + t * 16), lq = rk_lds(w + 2048 + t * 16), cq = rk_lds(w + 4096 + t * 16);
      const uint32_t sw = rl_lds1(w + 6144 + t * 4);
      const uint32_t hw[4] = {hq.x, hq.y, hq.z, hq.w}, lw[4] = {lq.x, lq.y, lq.z, lq.w}, cw[4] = {cq.x, cq.y, cq.z, cq.w};
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        const uint32_t c = cw[s4];
        uint32_t h4, l4;
        {
          h4 = (c & 0x8f8f8f8fu) + eb4;
          const uint32_t tt = s4 == 0 ? sw : __funnelshift_r(sw, sw, s4);
          const uint32_t s = ((c >> 4) & 0x07070707u) + (tt & 0x08080808u) + (MODE == 1 ? 0x04040404u : 0x03030303u);
          if constexpr (MODE == 1) {
            uint32_t zm;
            asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(zm) : "r"(s << 3));
            l4 = ((h4 - s) & ~zm) ^ (tt & 0x80808080);
          } else {
            l4 = (h4 - s) ^ (tt & 0x80808080);
          }
        }
        a[s4] = make_uint4(__byte_perm(hw[s4], h4, 0x5140), __byte_perm(lw[s4], l4, 0x5140),
                           __byte_perm(hw[s4], h4, 0x7362), __byte_perm(lw[s4], l4, 0x7362));
      }
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      RpkMmaT<TN>::run(acc, a, rk_desc(s0 + i * STAGE));
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr (decltype(last)::value) asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    };
    const std::false_type more;
    const std::true_type fin;
    const int c = wg - 1, nloc = (nsteps - c + 1) / 2;
    int u = 0;
    for (; u + 2 < nloc; u += 2) { stage(c + 2 * u, A[0], more); stage(c + 2 * (u + 1), A[1], more); }
    if (nloc - u == 2) { stage(c + 2 * u, A[0], more); stage(c + 2 * (u + 1), A[1], fin); }
    else stage(c + 2 * u, A[0], fin);
#pragma unroll
    for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(acc[j]) :: "memory");
    // Accumulator i holds A row g + 8 ((i % 4) / 2) (hi, then lo, of weight row `row`) at token 8 (i / 4) + 2 q + i % 2.
    // v[2 u + b] = hi + lo at token 8 u + 2 q + b.
    float v[NV];
#pragma unroll
    for (int e = 0; e < NV; ++e) v[e] = acc[4 * (e / 2) + e % 2] + acc[4 * (e / 2) + 2 + e % 2];
    // The two consumer warpgroups hold the same outputs over alternate slabs; warpgroup c keeps half KS = NV / 2 of them
    // (TN 32: token blocks u = 2 c and 2 c + 1; TN 16: token block u = c; TN 8: token parity b = c) and receives the
    // other's partials of it.
    // Selected by value, never by a runtime index, so v stays in registers.
    auto kept = [&](int cc, int e) { return KS == 4 ? (cc ? v[4 + e] : v[e]) : KS == 2 ? (cc ? v[2 + e] : v[e]) : (cc ? v[1] : v[0]); };
#pragma unroll
    for (int e = 0; e < KS; ++e)
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(scr + ((c * KS + e) * 128 + t) * 4), "f"(kept(1 - c, e)) : "memory");
    rk_bar(9, 256);
    float r[KS];
#pragma unroll
    for (int e = 0; e < KS; ++e) {
      float o;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(o) : "r"(scr + (((1 - c) * KS + e) * 128 + t) * 4) : "memory");
      r[e] = kept(c, e) + o;
    }
    rk_bar(3, 96 + 256);
    // Lanes g and g ^ 1 hold adjacent weight rows, so each red.add.v2 covers two adjacent output columns of one token.
    const bool even = (g & 1) == 0;
    if constexpr (KS == 4) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const float other = __shfl_xor_sync(0xffffffffu, even ? r[2 * p + 1] : r[2 * p], 4);
        const int tok = 8 * (2 * c + p) + 2 * q + (even ? 0 : 1);
        if (tok < M) rk_red2(out + (size_t)tok * RK_N + n0 + row - (even ? 0 : 1), even ? r[2 * p] : other, even ? other : r[2 * p + 1]);
      }
    } else if constexpr (KS == 2) {
      const float other = __shfl_xor_sync(0xffffffffu, even ? r[1] : r[0], 4);
      const int tok = 8 * c + 2 * q + (even ? 0 : 1);
      if (tok < M) rk_red2(out + (size_t)tok * RK_N + n0 + row - (even ? 0 : 1), even ? r[0] : other, even ? other : r[1]);
    } else {
      const float other = __shfl_xor_sync(0xffffffffu, r[0], 4);
      const int tok = 2 * q + c;
      if (even && tok < M) rk_red2(out + (size_t)tok * RK_N + n0 + row, r[0], other);
    }
  }
}

template <int MODE, int TN, int NS>
void rpil_launch(const void* x, int M, int K, int64_t xstride, const void* wrec, void* out, int ks, int* sync, uint32_t eb4,
                 uint32_t basel4, cudaStream_t stream) {
  constexpr int SMEM = NS * (TN * 128 + (RL_RB + 1023) / 1024 * 1024) + 1024 + 16384 + 1024;
  const int ktiles = K / 64, per = (ktiles + ks - 1) / ks;
  if (!(M <= TN && K % 64 == 0 && per * (ks - 1) < ktiles && ks > 1 && per <= NS)) throw std::runtime_error("rpil: shape");
  CUtensorMap tx = rk_map(x, M, K, (uint64_t)xstride * 2, TN);
  auto kern = rpil_kernel<MODE, TN, NS>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(RK_GY * ks + RK_ZEROERS);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = stream;
  int occ = 0, sms = 0, dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 384, SMEM);
  if ((int64_t)cfg.gridDim.x > (int64_t)occ * sms) throw std::runtime_error("rpil: cooperative grid exceeds residency");
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative;
  attr[0].val.cooperative = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tx, (const uint8_t*)wrec, (float*)out, M, ktiles, per, ks, sync, eb4, basel4);
  if (e != cudaSuccess) throw std::runtime_error(std::string("rpil launch failed: ") + cudaGetErrorString(e));
}


void rpil_raw(const void* x, int M, int K, int64_t xstride, const void* wrec, void* out, int ks, int* sync, uint32_t eb4,
              cudaStream_t stream) {
  if (M > 16) rpil_launch<1, 32, 8>(x, M, K, xstride, wrec, out, ks, sync, eb4, 0, stream);
  else if (M > 8) rpil_launch<1, 16, RK_STAGES>(x, M, K, xstride, wrec, out, ks, sync, eb4, 0, stream);
  else rpil_launch<1, 8, RK_STAGES>(x, M, K, xstride, wrec, out, ks, sync, eb4, 0, stream);
}
"""


def rpil_code(hb, lb, off):
    """The 26-bit code of the pair's bit patterns (int64 [n, k], 0 to 65535) at gap offset off: the code byte, x, d's
    bit 3 and EB, or None when a weight falls outside it. off 4 marks a zero lo by d 15; off 3 takes no zero lo."""
    hh, lh = hb >> 8, lb >> 8
    he, le = hh & 0x7F, lh & 0x7F
    zero = lb == 0
    if off == 3 and bool(zero.any()):
        return None
    eb = int(he.max()) - 15
    e = he - eb
    d = torch.where(zero, 15, he - le - off)
    if eb < 20 or int(e.min()) < 0 or bool(((d < 0) | (d > (8 if off == 4 else 15)))[~zero].any()):
        return None
    hs = hh >> 7
    x = torch.where(zero, 0, hs ^ (lh >> 7))
    code = (hs << 7) | ((d & 7) << 4) | e
    return code, x, d >> 3, eb


def rpil_resplit(hb, lb):
    """Each zero lo's pair (hi, 0) as (hi one unit toward zero, the unit), whose sum is hi exactly; None if a hi is zero."""
    zero = lb == 0
    if bool((zero & ((hb & 0x7FFF) == 0)).any()):
        return None
    h2 = torch.where(zero, hb - 1, hb)
    unit = (_rpk_bf16(hb) - _rpk_bf16(h2)).float().to(torch.bfloat16).view(torch.int16).long() & 0xFFFF
    l2 = torch.where(zero, unit, lb)
    if not torch.equal(_rpk_bf16(h2) + _rpk_bf16(l2), _rpk_bf16(hb) + _rpk_bf16(lb)):
        return None
    return h2, l2


def rpil_pack(hi, lo, zfree):
    """hi, lo BF16 [256, K] -> the interleaved slab records uint8 [8 row tiles, K/64 slabs, 6656] and EB, or None. zfree
    re-splits the zero lo weights and uses gap offset 3 (MODE 2); otherwise the zero lo is coded (MODE 1). The kernel's
    decode is replayed in torch on the record bytes and must give the pair back bit for bit."""
    n, k = hi.shape
    nt, kt = n // 32, k // 64
    hb = hi.contiguous().view(torch.int16).long() & 0xFFFF
    lb = lo.contiguous().view(torch.int16).long() & 0xFFFF
    if zfree:
        rs = rpil_resplit(hb, lb)
        if rs is None:
            return None
        hb, lb = rs
    c = rpil_code(hb, lb, 3 if zfree else 4)
    if c is None:
        return None
    code, x, dbit, eb = c
    dev = hb.device
    t = torch.arange(128, device=dev)
    j = torch.arange(16, device=dev)
    row = (8 * (t // 32) + (t % 32) // 4)[:, None] + 0 * j[None, :]
    kk = (2 * (t % 4))[:, None] + (16 * (j // 4) + j % 2 + 8 * ((j % 4) // 2))[None, :]

    def frag(v):  # [256, K] -> [8, kt, 128, 16]
        return v.view(nt, 32, kt, 64).permute(0, 2, 1, 3)[:, :, row, kk]

    sb = 8 * (j % 4) + j // 4
    sword = ((frag(x) << ((sb + 7) % 32)) | (frag(dbit) << ((sb + 3) % 32))).sum(-1)
    sword = torch.where(sword >= 2 ** 31, sword - 2 ** 32, sword).to(torch.int32).contiguous().view(torch.uint8).view(nt, kt, 512)
    planes = [frag(p).reshape(nt, kt, 2048).to(torch.uint8) for p in (hb & 0xFF, lb & 0xFF, code)]
    rec = torch.cat(planes + [sword], 2).contiguous()
    # torch replay of the kernel's byte arithmetic on the record bytes
    ri = rec.long()
    hl, ll, cb = (ri[:, :, 2048 * p:2048 * (p + 1)].view(nt, kt, 128, 16) for p in range(3))
    sw = rec[:, :, 6144:].contiguous().view(torch.int32).long().view(nt, kt, 128, 1) & 0xFFFFFFFF
    xs = (sw >> ((sb + 7) % 32)) & 1
    ds = (sw >> ((sb + 3) % 32)) & 1
    hh = (cb & 0x8F) + eb
    s = ((cb >> 4) & 7) + 8 * ds + (3 if zfree else 4)
    lh = (hh - s) ^ (xs << 7)
    if not zfree:
        lh = torch.where(s >= 16, 0, lh)
    if not (torch.equal((hh << 8) | hl, frag(hb)) and torch.equal((lh << 8) | ll, frag(lb))):
        return None
    return {"w": rec.view(-1), "eb4": eb * 0x01010101, "eb": eb}


def _rpk_mma(tn=32):
    """RpkMma::run: one slab's four RS wgmmas m64n{tn}k16 (the stacked hi and lo rows as A) in one asm statement."""
    na = tn // 2
    d = ", ".join(f"%{i}" for i in range(na))
    body = "".join(f'"wgmma.mma_async.sync.aligned.m64n{tn}k16.f32.bf16.bf16 {{{d}}}, '
                   f'{{%{na + 4 * s}, %{na + 1 + 4 * s}, %{na + 2 + 4 * s}, %{na + 3 + 4 * s}}}, %{na + 16 + s}, p, 1, 1, 0;\\n"\n        '
                   for s in range(4))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(na))
    ins = ", ".join([f'"r"(a[{s}].{c})' for s in range(4) for c in "xyzw"] + [f'"l"(desc + {2 * s})' for s in range(4)] + ['"r"(1)'])
    return f"""
struct RpkMma {{
  static __device__ __forceinline__ void run(float (&d)[{na}], const uint4 (&a)[4], uint64_t desc) {{
    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 20}, 0;\\n"
        {body}"}}\\n"
        : {outs}
        : {ins});
  }}
}};
"""

def _rpil_mma():
    return "template <int TN> struct RpkMmaT;\n" + "".join(
        _rpk_mma(tn).replace("struct RpkMma {", f"template <> struct RpkMmaT<{tn}> {{") for tn in (16, 8, 32))


def _build_rpil():
    return _load(
        name=f"bf16_proj_{VERSION}_rpil",
        cpp_sources=["#include <ATen/cuda/CUDAContext.h>\n"
                     "void rpil_raw(const void* x, int M, int K, int64_t xstride, const void* wrec, void* out, int ks, int* sync,"
                     " uint32_t eb4, cudaStream_t stream);\n"
                     "void rpil(torch::Tensor x, torch::Tensor wrec, torch::Tensor out, int64_t ks, torch::Tensor sync, int64_t eb4) {"
                     " rpil_raw(x.data_ptr(), x.size(0), x.size(1), x.stride(0), wrec.data_ptr(), out.data_ptr(), ks,"
                     " sync.data_ptr<int>(), (uint32_t)eb4, at::cuda::getCurrentCUDAStream()); }"],
        cuda_sources=RPIL_CUDA.replace("RPK_MMA", _rpil_mma()),
        functions=["rpil"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
        extra_ldflags=["-lcuda"],
    ).rpil


def _rpk_bf16(bits):
    """uint16 bit patterns held in int32 or int64 -> float64 values."""
    b = bits.to(torch.int32)
    return (b - (b >= 32768).int() * 65536).to(torch.int16).view(torch.bfloat16).double()


def prepare(weights: Weights):
    state = {name: w.contiguous() for name, w in weights.items() if name != "router"}
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi"] = hi.contiguous()
    state["router_lo"] = lo.contiguous()
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    table = dict(TABLE)
    # The extensions compile in parallel nvcc processes while the weights are repacked on the GPU.
    builders = {"small": _build_small, "wg": _build_wg, "largem": _build_largem, "zfmt": _build_zfmt, "tma": _build_tma, "lt_mod": _build_lt, "rz": _build_rz,
                "sm": lambda: _build_sm(list(SM_TABLE.values()), f"bf16_proj_{VERSION}_sm"), "swo": _build_swo,
                "t144": _build_t144, "a8": _build_a8, "rpil": _build_rpil}
    pool = ThreadPoolExecutor(len(builders))
    builds = {name: pool.submit(fn) for name, fn in builders.items()}
    small_layers = {layer for (layer, _), c in TABLE.items() if c and c[0] == "small" and c[1][0] == "small"}
    state["tiles"] = {layer: tile_pair(hi, lo) if layer == "router" else tile(state[layer]) for layer in small_layers}
    state["router"] = router.contiguous()
    # Router m 8 and 16 stream the pair as exact 26-bit records; a draw with a weight outside the code keeps the pair entries.
    state["rpf"] = rpf_pack_small(hi, lo)
    # Router m 1 streams a second pack of the same code, laid out for its row walk.
    state["rpp"] = rpp_pack(hi, lo)
    if state["rpp"] is None:
        table[("router", 1)] = ('small', ('fmk', 8192, 256, 0, 0, 2), 1)
    if state["rpf"] is None:
        table[("router", 8)] = ('small', ('small', 8, 1, 1, 4, 8, True, True, 5, 2, 8), 8)
        table[("router", 16)] = ('small', ('small', 16, 1, 1, 4, 8, True, True, 5, 2, 8), 8)
    # Split-K partials for RED 2 (split x m x n floats) and one arrival counter per 8-row block; the kernels
    # return the counters to zero, so graph replays stay correct.
    state["small_ws"] = torch.zeros(16 * 32 * 8192, dtype=torch.float32, device=hi.device)
    state["small_counters"] = torch.zeros(8192 // 8, dtype=torch.int32, device=hi.device)
    # Large-m router: never-reset arrival counts then flags, one each per (m, n) tile.
    state["largem_sync"] = {m: torch.zeros(2 * (256 // cfg[0]) * ((m + 63) // 64), dtype=torch.int32, device=hi.device)
                            for (layer, m), cfg in LARGEM_TABLE.items() if layer == "router"}
    state["largem_nosync"] = torch.zeros(1, dtype=torch.int32, device=hi.device)
    state["wg_pack"] = {(layer, 64 * c[1][0]): wg_repack(state[layer], 64 * c[1][0])
                        for (layer, _), c in TABLE.items() if c and c[0] == "wgp"}
    zkinds = {(layer, c[1][0]) for (layer, _), c in TABLE.items() if c and c[0] in ("zfmt", "ksplit", "ksplit2")}
    state["zpack"] = {(layer, kind): (pack_z12 if kind == "z" else pack_bf16)(state[layer]) for layer, kind in zkinds}
    state["ztr"] = {}
    for key, c in TABLE.items():
        if c is not None and c[0] == "small" and c[1][0] == "ztr":
            packed = ztr_pack(state[key[0]][:UNPOOLER_SLICE] if key[0] == "unpooler" else state[key[0]], c[1][3], c[1][6])
            state["ztr"][key] = packed
            if packed["emax"] > c[1][6]:
                table[key] = ZTR_FALLBACK[key]
    for key, c in list(table.items()):
        if c is not None and c[0] in ("zfmt", "ksplit", "ksplit2") and c[1][0] == "z" and state["zpack"][(key[0], "z")]["emax"] > EMAX_MAX[key[1]]:
            table[key] = FALLBACK[key]
    # Split-K accumulator and tickets; the last CTA of a row group re-zeroes what it used.
    state["zwork"] = {"acc": torch.zeros(ZFMT_ACC_FLOATS, dtype=torch.float32, device=hi.device),
                      "ticket": torch.zeros(ZFMT_TICKETS, dtype=torch.int32, device=hi.device)}
    state["tma_pack"] = {layer: _tma_pack(state[layer]) for layer, _ in TMA_TABLE}
    state["largem_pack"] = {}
    for (layer, _), cfg in LARGEM_TABLE.items():
        if cfg[6]:
            state["largem_pack"][("router_cat", cfg[0])] = largem_pack_cat(state["router_hi"], state["router_lo"], cfg[0])
            continue
        for name in (("router_hi", "router_lo") if layer == "router" else (layer,)):
            state["largem_pack"][(name, cfg[0])] = largem_pack(state[name], cfg[0])
    for layer, _ in LARGEM_SWAP:
        state["largem_pack"][(layer, "swap")] = swap_pack(state[layer])
    state["rq_pack"] = {}
    for (layer, m), c in RQ_TABLE.items():
        if _rq_key(layer, c) not in state["rq_pack"]:
            state["rq_pack"][_rq_key(layer, c)] = rq_pack(state[layer], c[1], *_rq_key(layer, c)[2:])
    state["rq_table"] = {key: c for key, c in RQ_TABLE.items()
                         if (lambda p: p["tmax"] <= RQ_TMAX and p["smax"] <= 2 and p["df2ok"])(state["rq_pack"][_rq_key(key[0], c)])}
    state["tile_split"] = {key: tiles for key, tiles in TILE_SPLIT.items()
                           if all((key[0], t) in state["rq_table"] or (key[0], t) in T144_TABLE for t in tiles)}
    # swo reads o's swap_pack bytes, each 16 KB K step as two 8 KB halves, so o keeps one packed copy.
    state["swo_pack"] = {layer: state["largem_pack"][(layer, "swap")] for layer, _ in SWO_SET}
    # One never-reset ticket counter per rq entry: a call adds its grid size, so each CTA knows its call's last ticket.
    state["rq_ticket"] = {key: torch.zeros(1, dtype=torch.int64, device=hi.device) for key in RQ_TABLE}
    state["t144_pack"] = {(layer, ks): t144_pack(state[layer], ks) for (layer, _), (_, ks) in T144_TABLE.items()}
    state["t144_ticket"] = {key: torch.zeros(1, dtype=torch.int64, device=hi.device) for key in T144_TABLE}
    state["rz_pack"] = {}
    for (layer, m), (v, _) in RZ_TABLE.items():
        if (layer, v[0]) not in state["rz_pack"]:
            state["rz_pack"][(layer, v[0])] = rz_pack(state[layer], v[0])
    state["sm_pack"], state["sm_table"] = {}, {}
    for (layer, m), v in SM_TABLE.items():
        R, NT, ST, U, NC, NE, MINB = v[:7]
        n8 = R % 16 != 0 or bool(v[7:8] and v[7])
        xv = bool(v[8:9] and v[8])
        key = (layer, m if layer == "unpooler" and m <= 8 else 0, R, U, NE, NC if NE == 0 else 0, n8, xv)
        if key not in state["sm_pack"]:
            state["sm_pack"][key] = sm_pack(state[layer][:n_for_sm(layer, m)], R, U, NE, NC, n8)
            if xv:
                state["sm_pack"][key] = xexp_pack(state["sm_pack"][key], state[layer][:n_for_sm(layer, m)], R, U, ST)
        p = state["sm_pack"][key]
        stage = (U * (NT * 128 + R // 16 * 1536) + 1023) // 1024 * 1024
        lists, xtb = (p["lmax"] & 0xFFF, (p["lmax"] >> 22) * 16) if xv else (p["lmax"], 0)
        if (not xv or p["fits"]) and ST * stage + 1024 + NE * (lists * 8 + NT * (R + 1) * 4) + (0 if NE else NC * lists * 8) + xtb <= SM_SMEM_LIMIT // MINB - 8192:
            state["sm_table"][(layer, m)] = (v, key)
    state.update({name: f.result() for name, f in builds.items()})
    state["rz"], state["rz_variants"], state["rq"], state["rq_variants"] = state["rz"]
    state["sm"], state["sm_variants"] = state["sm"]
    state["t144"], state["t144_variants"] = state["t144"]
    state["a8"], state["a8_variants"] = state["a8"]
    pool.shutdown()
    lt = state["lt_mod"]
    state["lt_ws"] = torch.empty(64 << 20, dtype=torch.uint8, device=hi.device)
    state["lt"] = {}
    state["lt_w"] = {}
    state["wt"] = {layer: state[layer].t().contiguous() for (layer, _), (layout, _) in LT_TABLE.items() if layout != "tn"}
    for (layer, m), (layout, cfg) in LT_TABLE.items():
        n, k = weights[layer].shape
        li = LT_LAYOUTS.index(layout)
        if layer == "router":
            state["lt"][(layer, m)] = tuple(lt.lt_plan(n, m, k, True, li, list(c)) for c in cfg)
        else:
            state["lt"][(layer, m)] = lt.lt_plan(n, m, k, False, li, list(cfg))
            state["lt_w"][(layer, m)] = state[layer] if layout == "tn" else state["wt"][layer]
    # The FMT 6 blocks are made last, so every earlier tensor keeps the base's allocation.
    state["r11"] = {}
    for key, c in R11_TABLE.items():
        packed = r11_pack(state[key[0]], align=R11_ALIGN[key], dq=c[1][8] if len(c[1]) > 8 else 0)
        if packed is not None:
            state["r11"][key] = packed
            table[key] = c
    state["a8_pack"], state["a8_table"] = {}, {}
    for (layer, m), v in A8_TABLE.items():
        packed = a8_pack(state[layer], *v[:3])
        if packed is not None:
            state["a8_pack"][layer] = packed
            state["a8_table"][(layer, m)] = v
    # The interleaved router records are made last, so every earlier prepared tensor keeps the base's allocation; None
    # when a weight falls outside the code, and router m 8 and 16 then keep their TABLE entries and m 32 its
    # LARGEM_TABLE entry.
    state["rpil_pack"] = rpil_pack(state["router_hi"], state["router_lo"], False)
    state["rpil_sync"] = {key: torch.zeros(2, dtype=torch.int32, device=hi.device) for key in RPIL_TABLE}
    state["table"] = table
    return state


PAGE = 2 << 20
# Large-m router output offset inside a 2 MB page, by m.
OUT_OFFSET = {128: 65536, 256: 65536}


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    x = data["x"]
    m, n, layer = cfg["m"], cfg["n"], cfg["layer"]
    tiles = state["tile_split"].get((layer, m))
    if tiles is not None:
        return torch.cat([kernel_fn({"x": r, "config": {**cfg, "m": len(r)}}, state) for r in x.split(tiles)])
    choice = None
    for tm in TABLE_MS:
        if m <= tm:
            choice = state["table"][(layer, tm)]
            break
    rks = RPIL_TABLE.get((layer, tm)) if 1 < m <= TABLE_MS[-1] else None
    if rks is not None and state["rpil_pack"] is not None:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        state["rpil"](x, state["rpil_pack"]["w"], out, rks, state["rpil_sync"][(layer, tm)], state["rpil_pack"]["eb4"])
        return out
    router = layer == "router"
    pdl = PDL and layer in PDL_LAYERS
    if (layer, m) in SWO_SET:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["swo"](x, state["swo_pack"][layer], out, pdl)
        return out
    a8c = state["a8_table"].get((layer, m))
    if a8c is not None:
        p = state["a8_pack"][layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["a8"](x, p["w"], p["esc"], out, state["a8_variants"].index(a8c), p["base4"])
        return out
    smc = state["sm_table"].get((layer, m))
    if smc is not None:
        v, key = smc
        p = state["sm_pack"][key]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["sm"](x, p["w"], p["ptab"], p["lmax"], out, state["sm_variants"].index(v), p["base4"])
        return out
    t144c = T144_TABLE.get((layer, m))
    if t144c is not None:
        v, ks_n = t144c
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["t144"](x, state["t144_pack"][(layer, ks_n)], out, state["t144_ticket"][(layer, m)],
                      state["t144_variants"].index(v), ks_n)
        return out
    rqc = state["rq_table"].get((layer, m))
    if rqc is not None:
        v, ks_n = rqc
        p = state["rq_pack"][_rq_key(layer, rqc)]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["rq"](x, p["w"], p["ent"], out, state["rq_ticket"][(layer, m)], state["rq_variants"].index(v),
                    ks_n, p["base4"])
        return out
    rzc = RZ_TABLE.get((layer, m))
    if rzc is not None:
        v, s = rzc
        packed = state["rz_pack"][(layer, v[0])]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["rz"](x, packed["w"], packed["esc"], packed["eoff"], out, state["rz_variants"].index(v), s, packed["base4"])
        return out
    zs = STATIC_TABLE.get((layer, m))
    if zs is not None and choice is not None:
        packed = state["zpack"][(layer, zs[0])]
        work = state["zwork"]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["zfmt"](x, packed["w"], packed["esc"], packed["eoff"], out, work["acc"], work["ticket"],
                      400 + STATIC_VARIANTS.index(zs), 1, packed["base4"], pdl)
        return out
    split = TMA_TABLE.get((layer, m))
    if split is not None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["tma"](x, state["tma_pack"][layer], out, split)
        return out
    if (layer, m) in LARGEM_SWAP:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["largem"]["swap"](x, state["largem_pack"][(layer, "swap")], out, pdl)
        return out
    big = LARGEM_TABLE.get((layer, m))
    if big is not None:
        bn, _, _, ks, _, zf, cat = big
        if router:
            if cat:
                w = w2 = state["largem_pack"][("router_cat", bn)]
            else:
                w, w2 = state["largem_pack"][("router_hi", bn)], state["largem_pack"][("router_lo", bn)]
            sync = state["largem_sync"][m]
            # split-K above 1 adds every split into the FP32 output; with zfill the kernel zeroes it itself
            off = OUT_OFFSET.get(m)
            if off is None:
                out = (torch.zeros if ks > 1 and not zf else torch.empty)((m, n), dtype=torch.float32, device=x.device)
            else:
                # The output sits at a fixed offset inside its 2 MB page, which sets the L2 slices and channels
                # the split-K red.adds meet; each call still gets its own allocation.
                raw = torch.empty(m * n * 4 + PAGE, dtype=torch.uint8, device=x.device)
                s = (off - raw.data_ptr()) % PAGE
                out = raw[s:s + m * n * 4].view(torch.float32).view(m, n)
        else:
            w = w2 = state["largem_pack"][(layer, bn)]
            sync = state["largem_nosync"]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["largem"][_largem_variant(layer, big, m)](x, w, w2, out, n, ks, sync, pdl)
        return out
    plan = state["lt"].get((layer, m))
    if plan is not None:
        lt, ws = state["lt_mod"], state["lt_ws"]
        if router:
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            lt.lt_run(plan[0], x, state["router_hi"], out, ws, 0.0)
            lt.lt_run(plan[1], x, state["router_lo"], out, ws, 1.0)
            return out
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        lt.lt_run(plan, x, state["lt_w"][(layer, m)], out, ws, 0.0)
        return out
    if choice is None:
        if router:
            acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
            return acc
        return F.linear(x, state[layer][:n])
    family, variant, split = choice
    out = torch.empty((m, n), dtype=torch.float32 if router else torch.bfloat16, device=x.device)
    if family == "small":
        if variant[0] == "rpfs":
            # The launcher takes the decode base in its split argument.
            state["small"](x, state["rpf"]["w"], state["rpf"]["w"], out, state["small_ws"], state["small_counters"],
                           SMALL_VARIANTS.index(variant), state["rpf"]["base"], pdl)
            return out
        if variant[0] == "rpp":
            # The launcher takes the decode base in its split argument.
            state["small"](x, state["rpp"]["w"], state["rpp"]["w"], out, state["small_ws"], state["small_counters"],
                           SMALL_VARIANTS.index(variant), state["rpp"]["base"], pdl)
            return out
        if variant[0] in ("fma", "fmk"):
            w = state["router"]
        elif variant[0] == "row":
            w = state[layer][:n]
        elif variant[0] == "ztr":
            # The launcher takes the decode base in its split argument.
            packed = state["r11" if len(variant) > 7 else "ztr"][(layer, 1)]
            state["small"](x, packed["w"], packed["slots"], out, state["small_ws"], state["small_counters"],
                           SMALL_VARIANTS.index(variant), packed["base4"], pdl)
            return out
        else:
            w = state["tiles"][layer][: n // 8]
        state["small"](x, w, w, out, state["small_ws"], state["small_counters"], SMALL_VARIANTS.index(variant), split,
                       pdl)
    if family == "wgp":
        state["wg"](x, state["wg_pack"][(layer, 64 * variant[0])], out, WGP_VARIANTS.index(variant), 0)
    if family == "zfmt":
        packed = state["zpack"][(layer, variant[0])]
        work = state["zwork"]
        state["zfmt"](x, packed["w"], packed["esc"], packed["eoff"], out, work["acc"], work["ticket"],
                      ZFMT_VARIANTS.index(variant), split, packed["base4"], pdl)
    if family == "ksplit":
        # The K-split cluster kernel takes no PDL attribute.
        packed = state["zpack"][(layer, variant[0])]
        work = state["zwork"]
        state["zfmt"](x, packed["w"], packed["esc"], packed["eoff"], out, work["acc"], work["ticket"],
                      100 + KSPLIT_VARIANTS.index(variant), 1, packed["base4"], False)
    if family == "ksplit2":
        # The per-row K-split cluster kernel takes no PDL attribute, and reads rowoff where the others read eoff.
        packed = state["zpack"][(layer, variant[0])]
        work = state["zwork"]
        state["zfmt"](x, packed["w"], packed["esc"], packed["rowoff"], out, work["acc"], work["ticket"],
                      200 + KSPLIT2_VARIANTS.index(variant), 1, packed["base4"], False)
    return out
