# SPDX-License-Identifier: Apache-2.0
# Weight and scale decode follows Marlin (Copyright (C) Marlin.2024 Elias Frantar, https://github.com/IST-DASLab/marlin,
# Apache-2.0) as carried in SGLang's kernels/jit/csrc/gemm/marlin (dequant.h, marlin_template.h).
"""Routed experts of one Muse Spark NVFP4 layer for large batches (prefill), read straight from stock Marlin's tensors.

Same tensors, decode and semantics as moe_marlin_small.py (Marlin's own FP4 / scale decode instructions, BF16 scale
products, the stock rounding points), built for 1K-16K rows per call, where the expert GEMMs are compute and
load bound rather than weight-streaming bound:
  route  : one CTA. Per local expert its route count, a compact row range (expert-major) for its routes, and the
           list of 128-row tiles; route -> compact row map for the combine. Route order inside an expert does not
           change any output value (rows are independent).
  gemm1  : persistent CTAs over (tile, 128 gate + 128 up columns), 8 warps, one Marlin 64-column block per warp
           (one 128-bit shared load per lane per k16 slab holds its 4 fragments). Activation rows are gathered by
           cp.async into a swizzled shared tile; weights and scales are staged by cp.async; FP32 accumulators, full K
           per CTA (no split-K reduction). Variant 0: mma.sync m16n8k16, each warp 64 tile rows x its block, the
           activations read with ldmatrix. Variant 1 (sm_90): wgmma m64n128k16 with the dequantized weights as the
           register operand (each warpgroup two of the block's four 16-row tiles) and the activation tile as the
           shared-memory operand (128-byte swizzle).
           Epilogue: BF16(acc * gs13) gate / up (= stock cache1), silu(gate) * up in FP32 -> BF16 (= stock
           silu_and_mul) -> inter[row].
  gemm2  : the same loop over (tile, 256 W2 rows); y[row] = BF16(acc * gs2) (= stock cache3).
  combine: per token, BF16(1 + post_norm_w) * y, RMSNorm eps 1e-8 (1/sqrtf), topk weight, FP32 sum -> BF16.
Variant 2 is variant 1 keeping the stage's last wgmma group in flight across the stage barrier of the 128-row loop
(same instructions and accumulation order, so the same output bits); its two-CTA 64-row loop is variant 1's.
Variant 0 splits each 128-row tile over the two warp rows by 16-row blocks; variant 1 runs tiles of at most 64 rows
with n64 instructions, and at up to 640 rows per call runs 64-row tiles, two CTAs
per SM. Exact SiLU and norm, no fast-math.
Static shapes per M, no host synchronisation, current stream: capture safe.
"""
import torch

TOP_K, LOCAL_EXPERTS, HD, ID = 8, 32, 4096, 4096
MMAX = 16384  # rows per launch chain; scratch (inter + y, BF16) is allocated per call: 2 x M x 8 x 4096 x 2 bytes
MIN_ROWS = 1024  # rows from which callers may consider this kernel; the measured table decides
VARIANTS = (0, 1, 2)  # 0 = mma.sync (sm_80 and newer), 1 = wgmma (sm_90 only), 2 = 1, 128-row loop undrained
_EXT = {}
_SCRATCH = {}  # no persistent scratch (kept for callers that clear a kernel module's scratch)


def build(arch=None):
    """The compiled kernels (mma.sync: sm_80 and newer), built once per process."""
    from torch.utils.cpp_extension import load_inline
    import hashlib

    if arch not in _EXT:
        a = arch
        if a is None:
            major, minor = torch.cuda.get_device_capability()
            a = f"{major}{minor}" + ("a" if major == 9 else "")
        # k per stage and pipeline depth: sm_90 has 227 KB of shared memory per block, sm_89 99 KB
        kt, stages = (128, 4) if a.startswith("9") else (64, 3)
        tag = hashlib.sha1((_CPP + _CUDA + a + f"{kt}_{stages}").encode()).hexdigest()[:16]
        mod = load_inline(name=f"msf_moe_marlin_large_{tag}", cpp_sources=_CPP, cuda_sources=_CUDA,
                          functions=["mml_run", "mml_init"],
                          extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{a},code=sm_{a}",
                                             f"-DMML_STAGES={stages}", f"-DMML_KT={kt}"])
        if arch is None:
            mod.mml_init()
        _EXT[arch] = mod
    return _EXT[arch]


def scratch_bytes(rows=MMAX):
    """Per-call scratch at `rows` rows (taken from the caching allocator, like stock Marlin's caches)."""
    return 2 * 2 * TOP_K * rows * HD + 4 * (65 + 3 * (TOP_K * rows // 128 + LOCAL_EXPERTS + 1) + 2 * TOP_K * rows)


def prepare(device):
    """Compile and set up the kernels. Call at load, before capture."""
    build()


def state(ex):
    """One layer's kernel arguments: views of stock Marlin's tensors on a MuseSpark1xFp4Experts (no copies)."""
    w13, w2 = ex.w13_weight, ex.w2_weight
    s13, s2 = ex.w13_weight_scale, ex.w2_weight_scale
    g13, g2 = ex.w13_weight_scale_2, ex.w2_weight_scale_2
    want = {"w13": (w13, (LOCAL_EXPERTS, HD // 16, 4 * ID), 4), "w2": (w2, (LOCAL_EXPERTS, ID // 16, 2 * HD), 4),
            "s13": (s13, (LOCAL_EXPERTS, HD // 16, 2 * ID), 1), "s2": (s2, (LOCAL_EXPERTS, ID // 16, HD), 1),
            "g13": (g13, (LOCAL_EXPERTS,), 2), "g2": (g2, (LOCAL_EXPERTS,), 2)}
    for k, (t, shape, size) in want.items():
        if tuple(t.shape) != shape or t.element_size() != size or not t.is_contiguous():
            raise ValueError(f"Marlin tensor {k}: {tuple(t.shape)} {t.dtype}")
    if g13.dtype != torch.bfloat16 or g2.dtype != torch.bfloat16:
        raise ValueError("Marlin global scales must be BF16 (BF16 activations)")
    if getattr(ex, "_post_expert_norm_eps", 1e-8) != 1e-8 or not getattr(ex, "_post_expert_norm_weight_first", True):
        raise ValueError("post-expert norm: eps 1e-8, weight first")
    return {"w13": w13, "s13": s13.view(torch.uint8), "g13": g13, "w2": w2, "s2": s2.view(torch.uint8), "g2": g2,
            "post": ex.post_expert_norm.weight.to(torch.bfloat16).contiguous()}


def run(st, hidden, topk_ids, topk_weights, local_start, pre_norm=None, M=None, variant=0):
    """This rank's routed-expert partial sum [M, 4096] BF16 (the expert call's contract). hidden: [>= M, 4096] BF16
    pooled activation; pre_norm: SGLang's pre_expert_norm module (None when hidden is already normalized);
    topk_ids: [>= M, 8] global ids; topk_weights: [>= M, 8]; variant: one of VARIANTS."""
    M = hidden.shape[0] if M is None else M
    out = torch.empty((M, HD), dtype=torch.bfloat16, device=hidden.device)
    if M == 0:
        return out
    x = hidden[:M]
    x = (pre_norm(x) if pre_norm is not None else x).to(torch.bfloat16).contiguous()
    ids = topk_ids[:M].to(torch.int32).contiguous()
    w = topk_weights[:M].to(torch.float32).contiguous()
    ext = build()
    for a in range(0, M, MMAX):
        b = min(M, a + MMAX)
        ext.mml_run(st["w13"], st["s13"], st["g13"], st["w2"], st["s2"], st["g2"], st["post"], x[a:b], ids[a:b], w[a:b],
                    out[a:b], int(local_start), b - a, int(variant))
    return out


_CPP = r"""
#include <torch/extension.h>
void mml_run(torch::Tensor w13, torch::Tensor s13, torch::Tensor g13, torch::Tensor w2, torch::Tensor s2,
             torch::Tensor g2,
             torch::Tensor post, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor out,
             int64_t local_start, int64_t M, int64_t variant);
void mml_init();
"""

def _wgmma_wrappers():
    """CUDA source of wg_mma64 / wg_mma128: D[64 x n] += A[64 x 16] (registers) * B[16 x n] (descriptor)."""
    out = []
    for n in (64, 128):
        r = n // 2
        regs = ", ".join(f"%{i}" for i in range(r))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
        out.append(f"""__device__ __forceinline__ void wg_mma{n}(float* d, const uint32_t* a, uint64_t desc) {{
#ifdef MML_WG
    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"
                 "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, "
                 "{{%{r}, %{r + 1}, %{r + 2}, %{r + 3}}}, %{r + 4}, p, 1, 1, 0;\\n}}\\n"
                 : {outs}
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
#endif
}}
""")
    return "".join(out)


_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#ifndef MML_STAGES
#define MML_STAGES 3
#endif
#ifndef MML_KT
#define MML_KT 64
#endif

namespace mml {
constexpr int E = 32, TOPK = 8, HD = 4096, ID = 4096;
constexpr int NTHR = 256, TM = 128, KT = MML_KT, STAGES = MML_STAGES;  // tile rows, k per stage, pipeline depth
constexpr int A_STAGE = TM * KT;          // BF16 elements: [128 rows][KT k], 16-byte chunks XOR-swizzled by row
constexpr int W_STAGE = (KT / 16) * 4 * 128;  // words: [slabs][4 blocks of 64 columns][128]
constexpr int S_STAGE = (KT / 16) * 4 * 64;   // bytes: [slabs][4 blocks][64]
constexpr int STAGE_BYTES = A_STAGE * 2 + W_STAGE * 4 + S_STAGE;
constexpr int EP1_LD = 128 + 8, EP2_LD = 256 + 8;  // padded epilogue rows (conflict-free fragment stores)
constexpr int cmax(int a, int b) { return a > b ? a : b; }
constexpr int SMEM = cmax(STAGES * STAGE_BYTES, cmax(2 * TM * EP1_LD * 2, TM * EP2_LD * 2));
constexpr int META = 65;                  // [0, 32) counts, [32, 64) first compact row, [64] tile count
int g_sms = 0;

// Marlin's FP4 (E2M1) -> BF16 bit placement (dequant<nv_bfloat162, kFE2M1f, skip_flop = true>): frag[0], frag[1]
__device__ __forceinline__ void deq_fp4(uint32_t q, uint32_t& f0, uint32_t& f1) {
    const uint32_t o1 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
    q <<= 4;
    const uint32_t o2 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
    f0 = o2;
    f1 = o1;
}
// Marlin's block-scale decode (dequant_fp8_scales<nv_bfloat162, kFE4M3fn>) of its re-encoded scale bytes:
// frag[0], frag[1]
__device__ __forceinline__ void deq_scale(uint32_t q, uint32_t& f0, uint32_t& f1) {
    const uint32_t o1 = ((q & 0x80008000u) >> 1) | ((q & 0x7F007F00u) >> 4);
    q <<= 8;
    const uint32_t o2 = ((q & 0x80008000u) >> 1) | ((q & 0x7F007F00u) >> 4);
    f0 = o2;
    f1 = o1;
}
// __hmul2 of a BF16 pair by one BF16 lane of s (half = 0: low, 1: high), as Marlin's scale<>()
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t s, int half) {
    const __nv_bfloat16 sv = reinterpret_cast<const __nv_bfloat162*>(&s)->x;
    const __nv_bfloat16 sh = reinterpret_cast<const __nv_bfloat162*>(&s)->y;
    const __nv_bfloat162 s2 = half ? __nv_bfloat162(sh, sh) : __nv_bfloat162(sv, sv);
    const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), s2);
    return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4(uint32_t* a, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}

// Routes -> per expert count, compact row range (expert-major), 128-row tiles (expert, first row, rows), the compact
// row of every route (list) and the route -> row map (lid, -1 when the expert is not on this rank).
__global__ void __launch_bounds__(1024) route_k(const int* __restrict__ ids, int R, int local_start, int tm,
                                                int* __restrict__ meta, int* __restrict__ tiles,
                                                int* __restrict__ list, int* __restrict__ lid) {
    __shared__ int sc[E], so[E], sf[E];
    if (threadIdx.x < E) sc[threadIdx.x] = sf[threadIdx.x] = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        const int l = ids[r] - local_start;
        if (l >= 0 && l < E) atomicAdd(&sc[l], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, nt = 0;
        for (int e = 0; e < E; ++e) {
            so[e] = o;
            meta[e] = sc[e];
            meta[E + e] = o;
            for (int s = 0; s < sc[e]; s += tm) {
                tiles[3 * nt] = e;
                tiles[3 * nt + 1] = s;
                tiles[3 * nt + 2] = min(tm, sc[e] - s);
                ++nt;
            }
            o += sc[e];
        }
        meta[2 * E] = nt;
    }
    __syncthreads();
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        const int l = ids[r] - local_start;
        if (l >= 0 && l < E) {
            const int row = so[l] + atomicAdd(&sf[l], 1);
            list[row] = r;
            lid[r] = row;
        } else {
            lid[r] = -1;
        }
    }
}

// G = 1: gemm1 + SwiGLU (A = gathered x rows, out = inter); G = 2: gemm2 (A = inter rows, out = y).
template <int G>
__global__ void __launch_bounds__(NTHR, 1) gemm_k(const uint32_t* __restrict__ w, const uint8_t* __restrict__ sc,
                                                  const __nv_bfloat16* __restrict__ gsc,
                                                  const __nv_bfloat16* __restrict__ src,
                                                  const int* __restrict__ meta, const int* __restrict__ tiles,
                                                  const int* __restrict__ list, __nv_bfloat16* __restrict__ dst) {
    constexpr int K = G == 1 ? HD : ID, NR = G == 1 ? 2 * ID : HD;  // reduction length, weight rows
    constexpr int WS = 2 * NR;                                      // words per k16 slab row (Marlin layout)
    constexpr int NN = G == 1 ? ID / 128 : HD / 256;                // column items per tile
    constexpr int NKT = K / KT, S16 = K / 16;
    extern __shared__ __align__(16) uint8_t smem[];
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem);
    uint32_t* sW = reinterpret_cast<uint32_t*>(smem + STAGES * A_STAGE * 2);
    uint8_t* sS = smem + STAGES * (A_STAGE * 2 + W_STAGE * 4);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;  // warp row (64 tile rows), warp column (one 64-column block)
    const int total = meta[2 * E] * NN;
    for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int tile = item / NN, nb = item - tile * NN;
        const int e = tiles[3 * tile], rows = tiles[3 * tile + 2];
        const int row0 = meta[E + e] + tiles[3 * tile + 1];
        const uint32_t* we = w + (size_t)e * S16 * WS;
        const uint8_t* se = sc + (size_t)e * S16 * NR;
        const float gs = __bfloat162float(gsc[e]);
        // the four 64-column weight blocks of this item: gemm1 = 2 gate blocks + the matching 2 up blocks
        int blk[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) blk[b] = G == 1 ? (b < 2 ? 2 * nb + b : ID / 64 + 2 * nb + b - 2) : 4 * nb + b;
        // k16 slabs, 16-byte chunks per activation row, rows per pass and passes per stage
        constexpr int SL = KT / 16, ACH = KT / 8, AROWS = NTHR / ACH, APASS = TM / AROWS;
        const int ac = tid % ACH, ar = tid / ACH;  // this thread's 16-byte chunk and first row of the activation tile
        const __nv_bfloat16* aptr[APASS];
        int asz[APASS];
#pragma unroll
        for (int i = 0; i < APASS; ++i) {
            const int r = ar + AROWS * i;
            if (r < rows) {
                const int row = row0 + r;
                aptr[i] = G == 1 ? src + (size_t)(list[row] >> 3) * HD : src + (size_t)row * ID;
                asz[i] = 16;
            } else {
                aptr[i] = src;  // zero fill
                asz[i] = 0;
            }
        }
        auto load_stage = [&](int stg, int kt) {
#pragma unroll
            for (int i = 0; i < APASS; ++i) {
                const int r = ar + AROWS * i;
                cp_async16(sA + stg * A_STAGE + r * KT + ((ac ^ (r & 7)) * 8), aptr[i] + kt * KT + ac * 8, asz[i]);
            }
#pragma unroll
            for (int q = tid; q < SL * 4 * 32; q += NTHR) {
                const int slab = q >> 7, b = (q >> 5) & 3, part = q & 31;
                cp_async16(sW + stg * W_STAGE + (slab * 4 + b) * 128 + part * 4,
                           we + (size_t)(kt * SL + slab) * WS + blk[b] * 128 + part * 4, 16);
            }
            if (tid < SL * 16) {
                const int slab = tid >> 4, b = (tid >> 2) & 3, part = tid & 3;
                cp_async16(sS + stg * S_STAGE + (slab * 4 + b) * 64 + part * 16,
                           se + (size_t)(kt * SL + slab) * NR + 64 * blk[b] + 16 * part, 16);
            }
        };
        // 16-row blocks of the tile, split over the two warp rows
        const int mbt = (rows + 15) >> 4, mb0 = (mbt + 1) >> 1;
        const int nmb = wm == 0 ? mb0 : mbt - mb0, rb = wm == 0 ? 0 : 16 * mb0;
        float acc[4][4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[i][j][h][c] = 0.f;
        // the main loop, instantiated per number of 16-row blocks of this warp (0-4): no runtime tests in the loop
        auto mainloop = [&](auto nmb_c) {
            constexpr int NMB = decltype(nmb_c)::value;
            // one slab's shared-memory operands in registers, double buffered: slab s + 1 is fetched while s computes
            uint32_t fa[2][4][4], fw[2][4], fs[2][2];
            auto fetch = [&](int buf, int stg, int sl) {
                const uint4 v = *reinterpret_cast<const uint4*>(sW + stg * W_STAGE + (sl * 4 + wn) * 128 + 4 * lane);
                const uint2 u = *reinterpret_cast<const uint2*>(sS + stg * S_STAGE + (sl * 4 + wn) * 64 + 8 * g);
                fw[buf][0] = v.x, fw[buf][1] = v.y, fw[buf][2] = v.z, fw[buf][3] = v.w;
                fs[buf][0] = u.x, fs[buf][1] = u.y;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < NMB) {
                        const int r = rb + 16 * i + (lane & 15), ch = 2 * sl + (lane >> 4);
                        ldsm_x4(fa[buf][i], smem_u32(sA + stg * A_STAGE + r * KT + ((ch ^ (r & 7)) * 8)));
                    }
                }
            };
            auto compute = [&](int buf) {
                uint32_t sf[4];
#pragma unroll
                for (int u = 0; u < 2; ++u) deq_scale(fs[buf][u], sf[2 * u], sf[2 * u + 1]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t q = fw[buf][j];
                    uint32_t b00, b01, b10, b11;
                    deq_fp4(q << 8, b00, b01);  // weight row 16 j + g      (k 2t.. | k 2t+8..)
                    deq_fp4(q, b10, b11);       // weight row 16 j + g + 8
                    const uint32_t p0 = bmul(b00, sf[j], 0), p1 = bmul(b01, sf[j], 0);
                    const uint32_t q0 = bmul(b10, sf[j], 1), q1 = bmul(b11, sf[j], 1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < NMB) {
                            mma(acc[i][j][0], fa[buf][i], p0, p1);
                            mma(acc[i][j][1], fa[buf][i], q0, q1);
                        }
                    }
                }
            };
#pragma unroll
            for (int s = 0; s < STAGES; ++s) {  // prologue: every stage in flight
                if (s < NKT) load_stage(s, s);
                cp_commit();
            }
            cp_wait<STAGES - 1>();
            __syncthreads();
            if (NMB > 0) fetch(0, 0, 0);
            for (int kt = 0; kt < NKT; ++kt) {
                const int stg = kt % STAGES;
#pragma unroll
                for (int sl = 0; sl < SL; ++sl) {
                    if (sl == SL - 1) {
                        // every warp holds this stage's last slab: refill the stage, then wait for stage kt + 1
                        cp_wait<STAGES - 2>();
                        __syncthreads();
                        if (kt + STAGES < NKT) load_stage(stg, kt + STAGES);
                        cp_commit();
                        if (NMB > 0 && kt + 1 < NKT) fetch((sl + 1) & 1, (kt + 1) % STAGES, 0);
                    } else if (NMB > 0) {
                        fetch((sl + 1) & 1, stg, sl + 1);
                    }
                    if (NMB > 0) compute(sl & 1);
                }
            }
        };
        switch (nmb) {
            case 0: mainloop(std::integral_constant<int, 0>{}); break;
            case 1: mainloop(std::integral_constant<int, 1>{}); break;
            case 2: mainloop(std::integral_constant<int, 2>{}); break;
            case 3: mainloop(std::integral_constant<int, 3>{}); break;
            default: mainloop(std::integral_constant<int, 4>{}); break;
        }
        cp_wait<0>();
        __syncthreads();
        // epilogue through shared memory: fragments -> padded BF16 rows -> 16-byte coalesced row stores
        __nv_bfloat16* sE = reinterpret_cast<__nv_bfloat16*>(smem);
        constexpr int LD = G == 1 ? EP1_LD : EP2_LD;
        const int base = (G == 1 ? (wn >> 1) * TM * LD + 64 * (wn & 1) : 64 * wn);  // gemm1: gate | up halves
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < nmb) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int r = rb + 16 * i + g, c = 16 * j + 8 * h + 2 * t;
                        *reinterpret_cast<__nv_bfloat162*>(sE + base + r * LD + c) =
                            __floats2bfloat162_rn(acc[i][j][h][0] * gs, acc[i][j][h][1] * gs);
                        *reinterpret_cast<__nv_bfloat162*>(sE + base + (r + 8) * LD + c) =
                            __floats2bfloat162_rn(acc[i][j][h][2] * gs, acc[i][j][h][3] * gs);
                    }
            }
        }
        __syncthreads();
        if (G == 1) {
            for (int q = tid; q < TM * 16; q += NTHR) {
                const int r = q >> 4, c8 = (q & 15) * 8;
                if (r < rows) {
                    const uint4 gv = *reinterpret_cast<const uint4*>(sE + r * LD + c8);
                    const uint4 uv = *reinterpret_cast<const uint4*>(sE + (TM + r) * LD + c8);
                    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
                    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
                    uint4 ov;
                    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float gt = __bfloat162float(gp[k]);
                        op[k] = __float2bfloat16(gt / (1.f + expf(-gt)) * __bfloat162float(up[k]));
                    }
                    *reinterpret_cast<uint4*>(dst + (size_t)(row0 + r) * ID + 128 * nb + c8) = ov;
                }
            }
        } else {
            for (int q = tid; q < TM * 32; q += NTHR) {
                const int r = q >> 5, c8 = (q & 31) * 8;
                if (r < rows)
                    *reinterpret_cast<uint4*>(dst + (size_t)(row0 + r) * HD + 256 * nb + c8) =
                        *reinterpret_cast<const uint4*>(sE + r * LD + c8);
            }
        }
        __syncthreads();
    }
}

// Post-expert norm (weight first, eps 1e-8) and the weighted sum over the token's local routes -> BF16.
__global__ void __launch_bounds__(256) combine_k(const __nv_bfloat16* __restrict__ y, const int* __restrict__ lid,
                                                 const float* __restrict__ tw, const __nv_bfloat16* __restrict__ post,
                                                 __nv_bfloat16* __restrict__ out) {
    // thread t owns columns 8 t .. 8 t + 7 and 2048 + 8 t .. 2048 + 8 t + 7: every 16-byte access is warp-contiguous
    __shared__ float part[8];
    const int tok = blockIdx.x, tid = threadIdx.x;
    float wf[16], acc[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint4 pv = *reinterpret_cast<const uint4*>(post + h * (HD / 2) + tid * 8);
        const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(&pv);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wf[8 * h + i] = __bfloat162float(__float2bfloat16(1.f + __bfloat162float(pw[i])));
            acc[8 * h + i] = 0.f;
        }
    }
    for (int k = 0; k < TOPK; ++k) {
        const int r = tok * TOPK + k, row = lid[r];
        if (row < 0) continue;  // uniform over the block
        uint4 raw[2];
        raw[0] = *reinterpret_cast<const uint4*>(y + (size_t)row * HD + tid * 8);
        raw[1] = *reinterpret_cast<const uint4*>(y + (size_t)row * HD + HD / 2 + tid * 8);
        const __nv_bfloat16* yv = reinterpret_cast<const __nv_bfloat16*>(raw);
        float v[16], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = __bfloat162float(yv[i]) * wf[i];
            ss += v[i] * v[i];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((tid & 31) == 0) part[tid >> 5] = ss;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += part[i];
        __syncthreads();
        const float rs = tw[r] * (1.f / sqrtf(tot * (1.f / HD) + 1e-8f));
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] += v[i] * rs;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint4 ov;
        __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = __float2bfloat16(acc[8 * h + i]);
        *reinterpret_cast<uint4*>(out + (size_t)tok * HD + h * (HD / 2) + tid * 8) = ov;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define MML_WG 1
#endif
// ---- variant 1 (sm_90a): wgmma with the dequantized weights as the register operand ----
// Per CTA two warpgroups x four warps: warp (g, w) dequantizes words 2 g, 2 g + 1 of Marlin block w's 128-bit slab
// word, i.e. the A fragments of row tiles 2 g, 2 g + 1 (mma.sync's A layout, which wgmma's register-A form uses per
// warp); warpgroup g issues m64n128k16 wgmmas (row tile j of all four blocks = 64 weight rows) against the 128-row
// activation tile, stored as 64-k atoms of [128 rows][128 B] with the 128-byte swizzle (K-major operand).
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
    // shared-memory matrix descriptor: K-major, 128-byte swizzle, 8-row groups 1024 bytes apart
    return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
           ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() {
#ifdef MML_WG
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#ifdef MML_WG
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wg_wait() {
#ifdef MML_WG
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void fence_async_smem() {
#ifdef MML_WG
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}
constexpr int WG_ASTAGE = 2 * TM * 64;  // BF16 elements: 2 atoms of 64 k x [128 rows][128 B], swizzled
constexpr int WG_STAGE_BYTES = WG_ASTAGE * 2 + W_STAGE * 4 + S_STAGE;
constexpr int WG_SMEM = cmax(STAGES * WG_STAGE_BYTES, cmax(2 * TM * EP1_LD * 2, TM * EP2_LD * 2)) + 1024;

@WGMMA@
template <int G, bool DRAIN = true>  // DRAIN false: variant 2
__global__ void __launch_bounds__(NTHR, 1) gemm_wg(const uint32_t* __restrict__ w, const uint8_t* __restrict__ sc,
                                                    const __nv_bfloat16* __restrict__ gsc,
                                                    const __nv_bfloat16* __restrict__ src,
                                                    const int* __restrict__ meta, const int* __restrict__ tiles,
                                                    const int* __restrict__ list, __nv_bfloat16* __restrict__ dst) {
#ifdef MML_WG
    static_assert(KT == 128 && STAGES >= 3, "wgmma path: 128-k stages, at least 3");
    constexpr int K = G == 1 ? HD : ID, NR = G == 1 ? 2 * ID : HD, WS = 2 * NR;
    constexpr int NN = G == 1 ? ID / 128 : HD / 256, NKT = K / KT, S16 = K / 16, SL = KT / 16;
    // undrained (variant 2): the group left in flight reads A buffer (SL - 1) & 1 and stage kt; the next stage's
    // first dequant writes buffer 0 and the refill writes stage kt - 1: disjoint for an even SL and 3+ stages
    static_assert(DRAIN || (SL % 2 == 0 && STAGES >= 3), "variant 2 needs an even slab count and 3+ stages");
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem);
    uint32_t* sW = reinterpret_cast<uint32_t*>(smem + STAGES * WG_ASTAGE * 2);
    uint8_t* sS = smem + STAGES * (WG_ASTAGE * 2 + W_STAGE * 4);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wgi = warp >> 2, wn = warp & 3;  // warpgroup (row tiles 2 wgi, 2 wgi + 1), warp (one 64-column block)
    const int total = meta[2 * E] * NN;
    for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int tile = item / NN, nb = item - tile * NN;
        const int e = tiles[3 * tile], rows = tiles[3 * tile + 2];
        const int row0 = meta[E + e] + tiles[3 * tile + 1];
        const uint32_t* we = w + (size_t)e * S16 * WS;
        const uint8_t* se = sc + (size_t)e * S16 * NR;
        const float gs = __bfloat162float(gsc[e]);
        int blk[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) blk[b] = G == 1 ? (b < 2 ? 2 * nb + b : ID / 64 + 2 * nb + b - 2) : 4 * nb + b;
        const int ac = tid & 15, ar = tid >> 4;
        const __nv_bfloat16* aptr[8];
        int asz[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = ar + 16 * i;
            if (r < rows) {
                const int row = row0 + r;
                aptr[i] = G == 1 ? src + (size_t)(list[row] >> 3) * HD : src + (size_t)row * ID;
                asz[i] = 16;
            } else {
                aptr[i] = src;
                asz[i] = 0;
            }
        }
        auto load_stage = [&](int stg, int kt) {
            const int atom = ac >> 3, c = ac & 7;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = ar + 16 * i;
                cp_async16(sA + stg * WG_ASTAGE + atom * (TM * 64) + r * 64 + ((c ^ (r & 7)) * 8),
                           aptr[i] + kt * KT + ac * 8, asz[i]);
            }
#pragma unroll
            for (int q = tid; q < SL * 4 * 32; q += NTHR) {
                const int slab = q >> 7, b = (q >> 5) & 3, part = q & 31;
                cp_async16(sW + stg * W_STAGE + (slab * 4 + b) * 128 + part * 4,
                           we + (size_t)(kt * SL + slab) * WS + blk[b] * 128 + part * 4, 16);
            }
            if (tid < SL * 16) {
                const int slab = tid >> 4, b = (tid >> 2) & 3, part = tid & 3;
                cp_async16(sS + stg * S_STAGE + (slab * 4 + b) * 64 + part * 16,
                           se + (size_t)(kt * SL + slab) * NR + 64 * blk[b] + 16 * part, 16);
            }
        };
        float d[2][64];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int c = 0; c < 64; ++c) d[j][c] = 0.f;
        auto mainloop = [&](auto nt_c) {
            constexpr int NT = decltype(nt_c)::value;  // tokens per wgmma: 64 or 128
            uint32_t fw[2][2], fs[2], fa[2][2][4];
            auto fetch = [&](int buf, int stg, int sl) {  // this warpgroup's two words of the block, and their scales
                const uint2 v =
                    *reinterpret_cast<const uint2*>(sW + stg * W_STAGE + (sl * 4 + wn) * 128 + 4 * lane + 2 * wgi);
                fw[buf][0] = v.x, fw[buf][1] = v.y;
                fs[buf] = *reinterpret_cast<const uint32_t*>(sS + stg * S_STAGE + (sl * 4 + wn) * 64 + 8 * g + 4 * wgi);
            };
            auto dequant = [&](int buf) {
                uint32_t sf[2];
                deq_scale(fs[buf], sf[0], sf[1]);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t q = fw[buf][j];
                    uint32_t b00, b01, b10, b11;
                    deq_fp4(q << 8, b00, b01);
                    deq_fp4(q, b10, b11);
                    fa[buf][j][0] = bmul(b00, sf[j], 0), fa[buf][j][1] = bmul(b10, sf[j], 1);
                    fa[buf][j][2] = bmul(b01, sf[j], 0), fa[buf][j][3] = bmul(b11, sf[j], 1);
                }
            };
#pragma unroll
            for (int s = 0; s < STAGES - 1; ++s) {  // prologue: STAGES - 1 stages in flight
                if (s < NKT) load_stage(s, s);
                cp_commit();
            }
            cp_wait<STAGES - 2>();
            fence_async_smem();
            __syncthreads();
            fetch(0, 0, 0);
            for (int kt = 0; kt < NKT; ++kt) {
                const int stg = kt % STAGES;
                const uint32_t abase = smem_u32(sA + stg * WG_ASTAGE);
#pragma unroll
                for (int sl = 0; sl < SL; ++sl) {
                    dequant(sl & 1);
                    if (sl + 1 < SL) fetch((sl + 1) & 1, stg, sl + 1);
                    wg_fence();
                    const uint64_t desc = wg_desc(abase + (sl >> 2) * (TM * 128) + (sl & 3) * 32);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        if (NT == 128) wg_mma128(d[j], fa[sl & 1][j], desc);
                        else wg_mma64(d[j], fa[sl & 1][j], desc);
                    }
                    wg_commit();
                    wg_wait<1>();  // the previous slab's group is done: its A registers and stage may be reused
                    if (sl == SL - 1) {
                        // variant 2 skips this: the stage refilled after the barrier is (kt - 1) mod STAGES,
                        // whose groups both warpgroups retired at their previous wg_wait<1>
                        if constexpr (DRAIN) wg_wait<0>();
                        __syncthreads();
                        const int nk = kt + STAGES - 1;
                        if (nk < NKT) load_stage(nk % STAGES, nk);
                        cp_commit();
                    }
                    if (sl == SL - 1 && kt + 1 < NKT) {
                        cp_wait<STAGES - 2>();
                        fence_async_smem();
                        __syncthreads();
                        fetch(0, (kt + 1) % STAGES, 0);
                    }
                }
            }
            wg_wait<0>();
        };
        if (rows > 64) mainloop(std::integral_constant<int, 128>{});
        else mainloop(std::integral_constant<int, 64>{});
        cp_wait<0>();
        __syncthreads();
        __nv_bfloat16* sE = reinterpret_cast<__nv_bfloat16*>(smem);
        constexpr int LD = G == 1 ? EP1_LD : EP2_LD;
        const int base = G == 1 ? (wn >> 1) * TM * LD + 64 * (wn & 1) : 64 * wn;
        const int nt = rows > 64 ? 128 : 64;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (8 * i < nt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int tok = 8 * i + 2 * t + (c & 1), col = 16 * (2 * wgi + j) + g + 8 * (c >> 1);
                        sE[base + tok * LD + col] = __float2bfloat16(d[j][4 * i + c] * gs);
                    }
                }
            }
        __syncthreads();
        if (G == 1) {
            for (int q = tid; q < TM * 16; q += NTHR) {
                const int r = q >> 4, c8 = (q & 15) * 8;
                if (r < rows) {
                    const uint4 gv = *reinterpret_cast<const uint4*>(sE + r * LD + c8);
                    const uint4 uv = *reinterpret_cast<const uint4*>(sE + (TM + r) * LD + c8);
                    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
                    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
                    uint4 ov;
                    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float gt = __bfloat162float(gp[k]);
                        op[k] = __float2bfloat16(gt / (1.f + expf(-gt)) * __bfloat162float(up[k]));
                    }
                    *reinterpret_cast<uint4*>(dst + (size_t)(row0 + r) * ID + 128 * nb + c8) = ov;
                }
            }
        } else {
            for (int q = tid; q < TM * 32; q += NTHR) {
                const int r = q >> 5, c8 = (q & 31) * 8;
                if (r < rows)
                    *reinterpret_cast<uint4*>(dst + (size_t)(row0 + r) * HD + 256 * nb + c8) =
                        *reinterpret_cast<const uint4*>(sE + r * LD + c8);
            }
        }
        __syncthreads();
    }
#endif
}

// ---- variant 1 at small row counts (M <= TWO_CTA_MAX_ROWS): the same loop on 64-row tiles with n64 instructions only
// (64 accumulator registers, 3 x 34 KB stages), so two CTAs share each SM and hide each other's latency ----
// Largest call on 64-row tiles (n64 wgmma, 64 accumulator registers, 3 x 34 KB stages: two CTAs per SM hide
// each other's latency); above it 128-row tiles, one CTA per SM, read each expert's weights half as often.
constexpr int TWO_CTA_MAX_ROWS = 640;
constexpr int S64_ST = 3, S64_ASTAGE = 2 * 64 * 64;  // stages; BF16 elements per stage: 2 atoms x [64 rows][128 B]
constexpr int S64_SMEM =
    cmax(S64_ST * (S64_ASTAGE * 2 + W_STAGE * 4 + S_STAGE), cmax(2 * TM * EP1_LD * 2, TM * EP2_LD * 2)) + 1024;
template <int G>
__global__ void __launch_bounds__(NTHR, 2) gemm_s64(const uint32_t* __restrict__ w, const uint8_t* __restrict__ sc,
                                                    const __nv_bfloat16* __restrict__ gsc,
                                                    const __nv_bfloat16* __restrict__ src,
                                                    const int* __restrict__ meta, const int* __restrict__ tiles,
                                                    const int* __restrict__ list, __nv_bfloat16* __restrict__ dst) {
#ifdef MML_WG
    static_assert(KT == 128, "wgmma path: 128-k stages");
    constexpr int K = G == 1 ? HD : ID, NR = G == 1 ? 2 * ID : HD, WS = 2 * NR;
    constexpr int NN = G == 1 ? ID / 128 : HD / 256, NKT = K / KT, S16 = K / 16, SL = KT / 16;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem);
    uint32_t* sW = reinterpret_cast<uint32_t*>(smem + S64_ST * S64_ASTAGE * 2);
    uint8_t* sS = smem + S64_ST * (S64_ASTAGE * 2 + W_STAGE * 4);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wgi = warp >> 2, wn = warp & 3;  // warpgroup (row tiles 2 wgi, 2 wgi + 1), warp (one 64-column block)
    const int total = meta[2 * E] * NN;
    for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int tile = item / NN, nb = item - tile * NN;
        const int e = tiles[3 * tile], rows = tiles[3 * tile + 2];
        const int row0 = meta[E + e] + tiles[3 * tile + 1];
        const uint32_t* we = w + (size_t)e * S16 * WS;
        const uint8_t* se = sc + (size_t)e * S16 * NR;
        const float gs = __bfloat162float(gsc[e]);
        int blk[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) blk[b] = G == 1 ? (b < 2 ? 2 * nb + b : ID / 64 + 2 * nb + b - 2) : 4 * nb + b;
        const int ac = tid & 15, ar = tid >> 4;
        const __nv_bfloat16* aptr[4];
        int asz[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = ar + 16 * i;
            if (r < rows) {
                const int row = row0 + r;
                aptr[i] = G == 1 ? src + (size_t)(list[row] >> 3) * HD : src + (size_t)row * ID;
                asz[i] = 16;
            } else {
                aptr[i] = src;
                asz[i] = 0;
            }
        }
        auto load_stage = [&](int stg, int kt) {
            const int atom = ac >> 3, c = ac & 7;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = ar + 16 * i;
                cp_async16(sA + stg * S64_ASTAGE + atom * (64 * 64) + r * 64 + ((c ^ (r & 7)) * 8),
                           aptr[i] + kt * KT + ac * 8, asz[i]);
            }
#pragma unroll
            for (int q = tid; q < SL * 4 * 32; q += NTHR) {
                const int slab = q >> 7, b = (q >> 5) & 3, part = q & 31;
                cp_async16(sW + stg * W_STAGE + (slab * 4 + b) * 128 + part * 4,
                           we + (size_t)(kt * SL + slab) * WS + blk[b] * 128 + part * 4, 16);
            }
            if (tid < SL * 16) {
                const int slab = tid >> 4, b = (tid >> 2) & 3, part = tid & 3;
                cp_async16(sS + stg * S_STAGE + (slab * 4 + b) * 64 + part * 16,
                           se + (size_t)(kt * SL + slab) * NR + 64 * blk[b] + 16 * part, 16);
            }
        };
        float d[2][32];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int c = 0; c < 32; ++c) d[j][c] = 0.f;
        auto mainloop = [&](auto nt_c) {
            (void)nt_c;  // n64 only
            uint32_t fw[2][2], fs[2], fa[2][2][4];
            auto fetch = [&](int buf, int stg, int sl) {  // this warpgroup's two words of the block, and their scales
                const uint2 v =
                    *reinterpret_cast<const uint2*>(sW + stg * W_STAGE + (sl * 4 + wn) * 128 + 4 * lane + 2 * wgi);
                fw[buf][0] = v.x, fw[buf][1] = v.y;
                fs[buf] = *reinterpret_cast<const uint32_t*>(sS + stg * S_STAGE + (sl * 4 + wn) * 64 + 8 * g + 4 * wgi);
            };
            auto dequant = [&](int buf) {
                uint32_t sf[2];
                deq_scale(fs[buf], sf[0], sf[1]);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t q = fw[buf][j];
                    uint32_t b00, b01, b10, b11;
                    deq_fp4(q << 8, b00, b01);
                    deq_fp4(q, b10, b11);
                    fa[buf][j][0] = bmul(b00, sf[j], 0), fa[buf][j][1] = bmul(b10, sf[j], 1);
                    fa[buf][j][2] = bmul(b01, sf[j], 0), fa[buf][j][3] = bmul(b11, sf[j], 1);
                }
            };
#pragma unroll
            for (int s = 0; s < S64_ST - 1; ++s) {  // prologue: S64_ST - 1 stages in flight
                if (s < NKT) load_stage(s, s);
                cp_commit();
            }
            cp_wait<S64_ST - 2>();
            fence_async_smem();
            __syncthreads();
            fetch(0, 0, 0);
            for (int kt = 0; kt < NKT; ++kt) {
                const int stg = kt % S64_ST;
                const uint32_t abase = smem_u32(sA + stg * S64_ASTAGE);
#pragma unroll
                for (int sl = 0; sl < SL; ++sl) {
                    dequant(sl & 1);
                    if (sl + 1 < SL) fetch((sl + 1) & 1, stg, sl + 1);
                    wg_fence();
                    const uint64_t desc = wg_desc(abase + (sl >> 2) * (64 * 128) + (sl & 3) * 32);
#pragma unroll
                    for (int j = 0; j < 2; ++j) wg_mma64(d[j], fa[sl & 1][j], desc);
                    wg_commit();
                    wg_wait<1>();  // the previous slab's group is done: its A registers and stage may be reused
                    if (sl == SL - 1) {
                        wg_wait<0>();
                        __syncthreads();
                        const int nk = kt + S64_ST - 1;
                        if (nk < NKT) load_stage(nk % S64_ST, nk);
                        cp_commit();
                    }
                    if (sl == SL - 1 && kt + 1 < NKT) {
                        cp_wait<S64_ST - 2>();
                        fence_async_smem();
                        __syncthreads();
                        fetch(0, (kt + 1) % S64_ST, 0);
                    }
                }
            }
            wg_wait<0>();
        };
        mainloop(std::integral_constant<int, 64>{});
        cp_wait<0>();
        __syncthreads();
        __nv_bfloat16* sE = reinterpret_cast<__nv_bfloat16*>(smem);
        constexpr int LD = G == 1 ? EP1_LD : EP2_LD;
        const int base = G == 1 ? (wn >> 1) * TM * LD + 64 * (wn & 1) : 64 * wn;
        constexpr int nt = 64;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (8 * i < nt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int tok = 8 * i + 2 * t + (c & 1), col = 16 * (2 * wgi + j) + g + 8 * (c >> 1);
                        sE[base + tok * LD + col] = __float2bfloat16(d[j][4 * i + c] * gs);
                    }
                }
            }
        __syncthreads();
        if (G == 1) {
            for (int q = tid; q < TM * 16; q += NTHR) {
                const int r = q >> 4, c8 = (q & 15) * 8;
                if (r < rows) {
                    const uint4 gv = *reinterpret_cast<const uint4*>(sE + r * LD + c8);
                    const uint4 uv = *reinterpret_cast<const uint4*>(sE + (TM + r) * LD + c8);
                    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
                    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
                    uint4 ov;
                    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float gt = __bfloat162float(gp[k]);
                        op[k] = __float2bfloat16(gt / (1.f + expf(-gt)) * __bfloat162float(up[k]));
                    }
                    *reinterpret_cast<uint4*>(dst + (size_t)(row0 + r) * ID + 128 * nb + c8) = ov;
                }
            }
        } else {
            for (int q = tid; q < TM * 32; q += NTHR) {
                const int r = q >> 5, c8 = (q & 31) * 8;
                if (r < rows)
                    *reinterpret_cast<uint4*>(dst + (size_t)(row0 + r) * HD + 256 * nb + c8) =
                        *reinterpret_cast<const uint4*>(sE + r * LD + c8);
            }
        }
        __syncthreads();
    }
#endif
}
}  // namespace mml

void mml_init() {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&mml::g_sms, cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(mml::gemm_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, mml::SMEM);
    cudaFuncSetAttribute(mml::gemm_k<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, mml::SMEM);
    if (mml::KT == 128) {
        cudaFuncSetAttribute(mml::gemm_wg<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, mml::WG_SMEM);
        cudaFuncSetAttribute(mml::gemm_wg<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, mml::WG_SMEM);
        cudaFuncSetAttribute(mml::gemm_s64<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, mml::S64_SMEM);
        cudaFuncSetAttribute(mml::gemm_s64<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, mml::S64_SMEM);
        cudaFuncSetAttribute(mml::gemm_wg<1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, mml::WG_SMEM);
        cudaFuncSetAttribute(mml::gemm_wg<2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, mml::WG_SMEM);
    }
}

void mml_run(torch::Tensor w13, torch::Tensor s13, torch::Tensor g13, torch::Tensor w2, torch::Tensor s2,
             torch::Tensor g2,
             torch::Tensor post, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor out,
             int64_t local_start, int64_t M, int64_t variant) {
    using namespace mml;
    TORCH_CHECK(M > 0 && M <= 16384, "rows per launch chain: 1..16384");
    TORCH_CHECK(variant == 0 || ((variant == 1 || variant == 2) && KT == 128), "variant: 0, or 1 / 2 on sm_90");
    TORCH_CHECK(g_sms > 0, "mml_init not called");
    TORCH_CHECK(x.is_contiguous() && ids.is_contiguous() && tw.is_contiguous() && out.is_contiguous(), "contiguous");
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    const int R = (int)M * TOPK, maxt = R / 64 + E + 1;  // bound for 64-row tiles and 128-row tiles
    auto ib = torch::empty({META + 3 * maxt + 2 * R}, x.options().dtype(torch::kInt32));
    auto inter = torch::empty({R, ID}, x.options());
    auto y = torch::empty({R, HD}, x.options());
    int* meta = ib.data_ptr<int>();
    int* tiles = meta + META;
    int* list = tiles + 3 * maxt;
    int* lid = list + R;
    auto* bint = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
    auto* by = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    const bool small = variant >= 1 && M <= TWO_CTA_MAX_ROWS;  // variants 1 / 2 on 64-row tiles, two CTAs per SM
    const bool nd = variant == 2;  // the 128-row loop without the stage drain
    route_k<<<1, 1024, 0, st>>>(ids.data_ptr<int>(), R, (int)local_start, small ? 64 : TM, meta, tiles, list,
                               lid);
    auto* gemm1 = small ? gemm_s64<1> : variant ? (nd ? gemm_wg<1, false> : gemm_wg<1>) : gemm_k<1>;
    const int smem1 = small ? S64_SMEM : variant ? WG_SMEM : SMEM;
    gemm1<<<small ? 2 * g_sms : g_sms, NTHR, smem1, st>>>(reinterpret_cast<const uint32_t*>(w13.data_ptr()),
                                          reinterpret_cast<const uint8_t*>(s13.data_ptr()),
                                          reinterpret_cast<const __nv_bfloat16*>(g13.data_ptr()),
                                          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), meta, tiles, list,
                                          bint);
    auto* gemm2 = small ? gemm_s64<2> : variant ? (nd ? gemm_wg<2, false> : gemm_wg<2>) : gemm_k<2>;
    const int smem2 = small ? S64_SMEM : variant ? WG_SMEM : SMEM;
    gemm2<<<small ? 2 * g_sms : g_sms, NTHR, smem2, st>>>(reinterpret_cast<const uint32_t*>(w2.data_ptr()),
                                          reinterpret_cast<const uint8_t*>(s2.data_ptr()),
                                          reinterpret_cast<const __nv_bfloat16*>(g2.data_ptr()), bint, meta, tiles,
                                          list, by);
    combine_k<<<(int)M, 256, 0, st>>>(by, lid, tw.data_ptr<float>(),
                                      reinterpret_cast<const __nv_bfloat16*>(post.data_ptr()),
                                      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
    const cudaError_t err = cudaGetLastError();  // a rejected launch is an error, not a stale result (no sync)
    TORCH_CHECK(err == cudaSuccess, "moe_marlin_large launch failed: ", cudaGetErrorString(err));
}
""".replace("@WGMMA@", _wgmma_wrappers())
