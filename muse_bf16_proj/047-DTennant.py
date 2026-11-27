# okc: problem=muse_bf16_proj
"""Dense projections for Muse Spark Open: out = x @ W[:n].T (BF16 out; FP32 out for the router).

bf16_s59lean = bf16_s57a with everything the routes and their fallbacks never reach removed (unselected epilogue variants,
template instances, knobs). Every kernel that runs compiles to the same SASS as in s57a, so the outputs are bit-identical.

ARCHITECTURE
Shapes: qkv_gate W [2304, 8192] bf16, o [8192, 1024] bf16, pooler [4096, 8192] bf16, unpooler [8192, 4096] bf16 (at m <= 8 only
its first 1024 rows = this GPU's slice), router [256, 8192] fp32. Scored m: 1, 8, 16, 32 (decode / verify-1) and 128, 256.

Kernel per scored shape (ROUTES below covers every m in 1..256; larger m runs in 256-row pieces):
    m    | qkv_gate          | o              | pooler            | unpooler            | router
    1    | wx                | oz             | wk11hl            | g12 (1024 rows)     | g24
    8    | wx                | oz             | wk13y CL2         | uz  (1024 rows)     | rtc cfg 4
    16   | wk13y CL3 DQ      | oz             | wk13z             | wk13y CL1 PL        | rtc cfg 8
    32   | wk13y CL3         | oz             | wk13y CL2 DQ      | wk13y CL1 PL        | rtc cfg 6
    128  | skp               | skc            | skp               | skc                 | rt2
    256  | skc (asym)        | skc (BM 128)   | skc (BM 64, SG 1) | skc (BM 128)        | rt2 (2 token tiles)

Why: at m <= 32 every projection is bound by streaming W from DRAM (x is tiny), so those kernels read a smaller LOSSLESS
repack of W at its own precision instead of the 16-bit original:
  * 12-bit pack (BF16 layers): each weight = sign + 3-bit exponent offset inside the matrix's best 16-binade window + low byte
    (exponent LSB + 7 mantissa bits); decoded with 7 integer ops per 8 weights (dec8) straight into mma / wgmma A fragments.
    The few weights outside the window (e.g. exact zeros) are "exceptions": per-CTA lists, applied by helper warps as exact
    (e - d) * x corrections added before the single bf16 rounding. 25 % fewer bytes than BF16.
  * 24-bit router packs: the FP32 router weight is split exactly into BF16 hi + BF16 lo; hi and lo are stored as 12-bit
    elements (lo's exponent relative to hi's), again with per-CTA correction lists. 25 % fewer bytes than FP32.
  At m 128 / 256 the work is wgmma-bound: BF16 W (pre-swizzled copies, laid out for DRAM locality of the concurrent streams),
  FP32 split-K across co-resident CTAs with an FP32 exchange (one rounding per output).

Kernel families (CUDA, compiled once with load_inline; every weight copy and list is built in prepare()):
  wx      qkv m <= 8: 132 CTAs (one per SM) x full K, 16 streaming warps (cp.async rings) + mma.sync; the 12 leftover row
          groups are split over all CTAs and reduced through a ticket. Reads a step-major copy of the 12-bit pack.
  wk11hl  pooler m <= 7: 32-row x full-K CTAs, 16 streaming warps (2 row groups x 8 K slices), mma.sync, smem K reduction.
  wk13y   m 8..32 (qkv, pooler, unpooler): cluster of CL CTAs per 64-row block (K split over the ranks, then over 4 warpgroups),
          register-A wgmma m64nNTOK against TMA-streamed x, DSMEM reduce-scatter across the cluster. Epilogue variants:
          BASE, PL (corrections pre-folded to fp32), DQ (WG-pair pre-reduction + token-pair reduce-scatter; see the kernel).
  wk13z   pooler m 9..16: wk13y without a cluster: 32-row x full-K CTAs (128 CTAs), per-warp mma.sync, no DSMEM.
  oz      o m <= 32: 64-row x full-K CTAs (K = 1024), all 8 stages in flight, k-block order rotated per CTA so the
          exception helpers finish before the stream does; wgmma (m >= 25) or mma.sync consumers.
  uz      unpooler slice m 2..8 (oz structure, 16-row CTAs).     g12  unpooler slice m = 1: FMA GEMV on a row-major 12-bit copy.
  g24     router m = 1: FMA GEMV on a row-major 24-bit hi/lo pack.
  rtc     router m 2..32: split-K mma.sync on the 24-bit pack, outputs zeroed + red.add (per-tile tickets).
  rt2     router m 33..256: wgmma on the exact BF16 hi/lo split (W as A, tokens as B), split-K red.add.
  skc     m 64..256: FP32 split-K wgmma (producer warpgroup + 1 or 2 consumer warpgroups) on pre-swizzled BF16 copies.
  skp     qkv / pooler m 33..128: skc asym with 2 k-blocks per stage and the partner's partial prefetched into smem.
  cuBLAS  the remaining unscored m ranges (o m 33..63 / 129..216, unpooler m 33..64 / 129..255).

Fallbacks (only if a pack or an exception list does not fit, e.g. unusual weights; chosen in prepare()):
  wx / wk11hl / wk13y / oz -> cuBLAS; wk13z -> wk13y CL2 (base); uz -> rdu (mma.sync on the BF16 slice); g12 -> rgu (BF16 GEMV);
  g24 -> rg (FP32 GEMV); rtc -> rtx (mma.sync on the rt2 hi/lo pack) + rt2 (a failed rc pack also routes every rtc m to rtx).
  Pack builders that can fail raise and are caught per route (crash safety), and prepare() self-checks every route.

Rules kept: weights are repacked losslessly at their own precision (12-bit packs decode bit-exactly, the router runs on its
FP32 original or the exact BF16 hi + lo split), every K split accumulates in FP32 and rounds once, kernel_fn only launches
kernels (it branches on shapes only), and no device global is set in prepare(): every per-state buffer (workspaces, tickets)
is a kernel argument, because the judge imports this module twice and both copies share the cached load_inline .so files.
Lineage: s69 (pooler m 129..256 on full-K 64-token tiles: no split-K exchange) <- s67 K1 <- s57a (wk13z, per-shape epilogues) <- s54a / s53b (rc fallback) <- s52a (oz split consumers, g24) <- s41-s48 (DRAM
placement of the weight streams, rt2) <- s31-s35 (24-bit router pack, oz / uz) <- s24 (FP32 split-K).
"""

import threading
import time
from typing import TypedDict

import torch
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


# ===================================================================================================================
# Route table: (layer, n) -> [(lo m, hi m, kernel, cfg)]. Every m in 1..256 is covered; larger m runs as 256-row
# pieces (o: one cuBLAS call). cfg per kernel:
#   wk13y   v = instance (see wk13y_gemm: 0 qkv m<=16 CL3 DQ, 1 qkv CL3, 2 pooler m8 CL2, 3 pooler CL2 (NTOK 16),
#           4 pooler CL2 DQ, 5 unpooler CL1 PL), cl = cluster size (selects the exception-list layout)
#   wk13z   cfg = its wk13y fallback
#   skc     bn = N tile, ns = 0 (BM 64, 1 consumer WG) / 1 (BM 128, 2 WGs), sg = K splits, st = ring stages,
#           fr = split 0's K share in 1/256 (asym) or the skewed-halves D (sg 2, not asym), ng = N-tile group of the W copy
#   skp     bn, ks = k-blocks per stage, st, fr (asym K share)
#   oz / uz / g12 / g24   cfg = fallback (kind, cfg)
#   rtc     kernel config 4 (m <= 8, TN 32), 8 (m <= 16, TN 64), 6 (m <= 32, TN 64)
#   rt2     MX: 128 (m <= 128), 256 (m <= 256), 258 (= 256 tokens as 2 token tiles x 8 K splits)
#   cublas  torch.mm on the row-major BF16 copy; cublas_t on the transposed copy (unpooler)
# The o m <= 32 range is split in three only so that prepare()'s self-check runs each oz token-tile count.
ROUTES = {
    ("qkv_gate", 2304): [
        (1, 8, "wx", None),
        (9, 16, "wk13y", dict(v=0, cl=3)),
        (17, 32, "wk13y", dict(v=1, cl=3)),
        (33, 128, "skp", dict(bn=72, ks=2, st=6, fr=140)),
        (129, 256, "skc", dict(bn=144, ns=0, sg=2, st=8, fr=136, asym=True)),
    ],
    ("o", 8192): [
        (1, 1, "oz", ("cublas", None)),
        (2, 16, "oz", ("cublas", None)),
        (17, 32, "oz", ("cublas", None)),
        (33, 63, "cublas", None),
        (64, 128, "skc", dict(bn=128, ns=0, sg=1, st=7, fr=0, asym=False, ng=4)),
        (129, 216, "cublas", None),
        (217, 256, "skc", dict(bn=128, ns=1, sg=1, st=6, fr=0, asym=False, ng=4)),
    ],
    ("pooler", 4096): [
        (1, 7, "wk11hl", None),
        (8, 8, "wk13z", dict(v=2, cl=2, zv=1)),
        (9, 16, "wk13z", dict(v=3, cl=2)),   # cfg = the wk13y fallback
        (17, 32, "wk13y", dict(v=4, cl=2)),
        (33, 128, "skp", dict(bn=128, ks=1, st=7, fr=140)),
        (129, 256, "skc", dict(bn=128, ns=0, sg=1, st=9, fr=0, asym=False, ng=32)),   # skp's copy; full K, split M (s69)
    ],
    ("unpooler", 1024): [   # this GPU's 1024-row slice (m <= 8)
        (1, 1, "g12", ("rgu", None)),
        (2, 8, "uz", ("rdu", None)),
    ],
    ("unpooler", 8192): [
        (1, 8, "cublas_t", None),   # reached only by the last piece of an m > 256 call
        (9, 32, "wk13y", dict(v=5, cl=1)),
        (33, 64, "cublas_t", None),
        (65, 128, "skc", dict(bn=128, ns=0, sg=1, st=7, fr=0, asym=False, ng=16)),
        (129, 255, "cublas_t", None),
        (256, 256, "skc", dict(bn=128, ns=1, sg=1, st=5, fr=0, asym=False, ng=16)),
    ],
    ("router", 256): [
        (1, 1, "g24", ("rg", None)),
        (2, 8, "rtc", 4),
        (9, 16, "rtc", 8),
        (17, 32, "rtc", 6),
        (33, 128, "rt2", 128),
        (129, 255, "rt2", 256),
        (256, 256, "rt2", 258),
    ],
}


def kernel_fn(data: Inputs, weights: Weights) -> torch.Tensor:
    """Return x @ W[:n].T, where W is weights[config["layer"]]: bfloat16, or float32 for the router.
    weights is prepare()'s state: st["launch"][(layer, n)][m] is the launch for m (index 257: any m > 256)."""
    cfg, x = data["config"], data["x"]
    return weights["launch"][(cfg["layer"], cfg["n"])][min(x.shape[0], 257)](x)


# ===================================================================================================================
# CUDA sources (load_inline caches the .so files by extension name; _ext prefixes every name with this build's tag).

# ---- common device helpers (every extension) -------------------------------------------------------------------------
_CU_HEAD = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <string.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
typedef uint32_t u32;
typedef unsigned long long u64;
// ---- device helpers shared by every extension (all inline; shared addresses as u32) ---------------------------------
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mma16816(float* d, const uint4& a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x2(u32* r, u32 a) { asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a)); }
__device__ __forceinline__ void ldsm_x4(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ uint4 lds128(u32 a) { uint4 r; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a)); return r; }
__device__ __forceinline__ void cp16(u32 dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_dyn(int n) {
    switch (n) {
        case 0: cp_wait<0>(); break; case 1: cp_wait<1>(); break; case 2: cp_wait<2>(); break; case 3: cp_wait<3>(); break;
        case 4: cp_wait<4>(); break; case 5: cp_wait<5>(); break; case 6: cp_wait<6>(); break; default: cp_wait<7>(); break;
    }
}
__device__ __forceinline__ void mbar_init(u32 bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(u32 bar, u32 bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait0(u32 bar) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W_%=;\n}" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_init(u64* bar, int count) { mbar_init(smem_u32(bar), count); }
__device__ __forceinline__ void mbar_expect_tx(u64* bar, u32 bytes) { mbar_expect_tx(smem_u32(bar), bytes); }
__device__ __forceinline__ void mbar_arrive(u64* bar) { mbar_arrive(smem_u32(bar)); }
__device__ __forceinline__ void mbar_wait(u64* bar, u32 parity) { mbar_wait(smem_u32(bar), parity); }
__device__ __forceinline__ void bulk(u32 dst, const void* src, u32 bytes, u32 bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma3d(u32 dst, const CUtensorMap* tm, int c2, u32 bar) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(dst), "l"(tm), "r"(0), "r"(0), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ u64 desc_sw128(u32 saddr) {   // wgmma smem descriptor: 128B swizzle, 1024 B stride
    u64 d = 0; d |= (u64)((saddr & 0x3FFFF) >> 4); d |= (u64)1 << 16; d |= (u64)(1024 >> 4) << 32; d |= (u64)1 << 62; return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ u32 pack_bf16(float a, float b) { __nv_bfloat162 v = __floats2bfloat162_rn(a, b); return *reinterpret_cast<u32*>(&v); }
// 12-bit pack decode, 8 weights: L = low bytes of elements 0..7, w = code word (3-bit exponent offset of element e in
// nibble e, signs of elements 0..3 at bits 7,15,23,31 and 4..7 at 3,11,19,27), T0 = base exponent byte replicated
__device__ __forceinline__ uint4 dec8(uint2 L, u32 w, u32 T0) {
    u32 hA, hB, t;
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hA) : "r"(w), "r"(T0));
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(t) : "r"(w));
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hB) : "r"(t), "r"(T0));
    uint4 r;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.x) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.y) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.z) : "r"(L.y), "r"(hB));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.w) : "r"(L.y), "r"(hB));
    return r;
}
// router (rtx / rtc): zero split's share of n tile nt's M x TN output, then wait on ticket 8 + nt for the tile's S CTAs
__device__ __forceinline__ void zero_ticket_tile(float* out, int M, int N, int TN, int nt, int split, int S, int* sync, int lane) {
    const int E = M * TN / 2, z0 = E * split / S, z1 = E * (split + 1) / S, cidx = 8 + nt, members = S;
    for (int e = z0 + lane; e < z1; e += 32) { const int tok = e / (TN / 2), o = (e % (TN / 2)) * 2; *reinterpret_cast<float2*>(out + (size_t)tok * N + nt * TN + o) = make_float2(0.f, 0.f); }
    __syncwarp();
    if (lane == 0) {
        int ticket;
        asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(ticket) : "l"(sync + cidx) : "memory");
        const int target = (ticket / members + 1) * members;
        int v;
        while (true) {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(sync + cidx) : "memory");
            if (v - target >= 0) break;
        }
    }
    __syncwarp();
}
// router (rtx / rtc): stage x rows [0, M) (zero rows M..MP-1), columns [k0, k0 + KC) into smem rows of XRS bytes
__device__ __forceinline__ void stage_x(u32 xs, const __nv_bfloat16* x, int M, int MP, int Kx, int k0, int KC, int XRS, int nthr) {
    const int cpr = KC / 8;
    for (int e = threadIdx.x; e < MP * cpr; e += nthr) {
        const int r = e / cpr, c = e % cpr;
        const u32 dst = xs + r * XRS + c * 16;
        if (r < M) cp16(dst, x + (size_t)r * Kx + k0 + c * 8);
        else asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(dst), "r"(0));
    }
}
// ---- host: TMA descriptors for x [rows, cols] bf16 (128B swizzle) ----------------------------------------------------
// dims = 3: map {64, rows, cols / 64}, box nb chunks of [box_rows][128 B]; dims = 2: map {cols, rows}, box [box_rows][64]
inline void make_map(CUtensorMap* tm, const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t nb, int dims) {
    static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
    if (!g_encode) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
        TORCH_CHECK(g_encode != nullptr, "no cuTensorMapEncodeTiled");
    }
    cuuint64_t d3[3] = {64, rows, cols / 64}, s3[2] = {cols * 2, 128}, d2[2] = {cols, rows}, s2[1] = {cols * 2};
    cuuint32_t b3[3] = {64, box_rows, nb}, b2[2] = {64, box_rows}, es[3] = {1, 1, 1};
    CUresult r = g_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dims, const_cast<void*>(ptr), dims == 3 ? d3 : d2, dims == 3 ? s3 : s2,
                          dims == 3 ? b3 : b2, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
}
inline void make_map3d(CUtensorMap* tm, const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t nb) { make_map(tm, ptr, rows, cols, box_rows, nb, 3); }
inline void make_map2d(CUtensorMap* tm, const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) { make_map(tm, ptr, rows, cols, box_rows, 1, 2); }
"""


def _wg(rs, *ns):
    """wgmma m64nNk16 wrappers Wg<N>::mma(d, A, b descriptor, scale_d), FP32 accumulators: rs = A from registers (uint4
    fragment), else A from smem (descriptor)."""
    out = ["template <int N> struct Wg;"]
    for n in ns:
        r = n // 2
        dl = "{" + ", ".join(f"%{i}" for i in range(r)) + "}"
        if rs:
            ops, sd = f"{{%{r}, %{r + 1}, %{r + 2}, %{r + 3}}}, %{r + 4}, p, 1, 1, 0", r + 5
            sig, ins = "const uint4& a, u64 db", '"r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db)'
        else:
            ops, sd = f"%{r}, %{r + 1}, p, 1, 1, 0, 0", r + 2
            sig, ins = "u64 da, u64 db", '"l"(da), "l"(db)'
        asm = f"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{sd}, 0;\\nwgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {dl}, {ops};\\n}}\\n"
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
        out.append(f'template <> struct Wg<{n}> {{ static __device__ __forceinline__ void mma(float* d, {sig}, int scale_d) {{ '
                   f'asm volatile("{asm}" : {outs} : {ins}, "r"(scale_d)); }} }};')
    return "\n".join(out) + "\n"


# ---- 12-bit pack kernels: wx (qkv_gate m <= 8), wk11hl (pooler m <= 7), wk13y (m 8..32), wk13z (pooler m 9..16) ----------
_PACK12_CUDA = _CU_HEAD + r"""

// ---- 12-bit pack format (see _pack12 in Python) ---------------------------------------------------------------------
// One chunk = 16 rows x 64 k = 1536 B: [32 lanes][48 B = 4 fragments x 8 low bytes, then 4 fragments x u32 code word] (3 LDS.128 per lane).
// Code word: 3-bit exponent offset of element e in nibble e, signs of elements 0..3 at bits 7,15,23,31 and 4..7 at 3,11,19,27.
// The decoded value is bf16(sign | base + off3 | low byte) = the weight times an exact power of two (oscale undoes it).
// Weights outside the 16-binade window are exceptions, applied from per-CTA lists (Python _wx_plist / _rows_plist / _w13_plist).

""" + _wg(True, 8, 16, 32) + r"""

// Exception-list pass (one warp, lane-parallel): up to 2 passes of <= 32 entries {k | row << 16, exact scaled bf16 v},
// sorted by row; the exact correction (e - d) * x[t][k] (e = true weight, d = in-window decode of the same bits) is summed
// per (token, row) in fp32 and stored to PCS(t, row) (zeroed first). x is read from the resident swizzled x tile (XADDR).
#define EXC_LIST_PASS(XADDR, PCS)                                                                                       \
    {                                                                                                                   \
        const u32 hdr = plh;                                                                                            \
        const int maxrun = (int)(hdr >> 24);                                                                            \
        _Pragma("unroll") for (int t = 0; t < 8; t++) asm volatile("st.shared.f32 [%0], %1;" :: "r"(PCS(t, lane)), "f"(0.f) : "memory"); \
        __syncwarp();                                                                                                   \
        _Pragma("unroll") for (int p = 0; p < 2; p++) {                                                                 \
            const int n = (int)((hdr >> (8 * p)) & 255u);                                                               \
            if (n == 0) continue;                                                                                       \
            const u32 A = plA[p], V = plV[p];                                                                           \
            const bool valid = lane < n;                                                                                \
            const int k = (int)(A & 0xFFFFu), row = valid ? (int)(A >> 16) : 1000 + lane;                               \
            const float ev = __uint_as_float(V << 16), dv = __uint_as_float((((V >> 15) << 15) | (Bb << 8)) << 16);     \
            float pv[8], ac[8];                                                                                         \
            _Pragma("unroll") for (int t = 0; t < 8; t++) {                                                             \
                pv[t] = 0.f;                                                                                            \
                if (valid && t < M) {                                                                                   \
                    u32 hv; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(hv) : "r"(XADDR(k, t)));                      \
                    const float xv = __uint_as_float(hv << 16);                                                         \
                    const float dx = dv * xv;                                                                           \
                    pv[t] = fmaf(ev, xv, -dx);                                                                          \
                }                                                                                                       \
                ac[t] = pv[t];                                                                                          \
            }                                                                                                           \
            for (int s2 = 1; s2 < maxrun; s2++) {                                                                       \
                const int rs = __shfl_down_sync(0xffffffffu, row, s2);                                                  \
                const bool same = (lane + s2 < 32) && rs == row;                                                        \
                _Pragma("unroll") for (int t = 0; t < 8; t++) { const float q = __shfl_down_sync(0xffffffffu, pv[t], s2); if (same) ac[t] += q; } \
            }                                                                                                           \
            const int ru = __shfl_up_sync(0xffffffffu, row, 1);                                                         \
            if (valid && (lane == 0 || ru != row)) {                                                                    \
                _Pragma("unroll") for (int t = 0; t < 8; t++) if (t < M) asm volatile("st.shared.f32 [%0], %1;" :: "r"(PCS(t, row)), "f"(ac[t]) : "memory"); \
            }                                                                                                           \
        }                                                                                                               \
        __syncwarp();                                                                                                   \
    }

// =====================================================================================================================

// wx lean stream (M == 8): fully unrolled per-warp loop, compile-time ring slots and source offsets, one x wait for
// the main chunks (all in x box `warp`), remainder chunk (HX) first into a separate accumulator.
// pack12 chunk tile (must equal _PK_LT): chunk (rg, c) of an N-row pack at ((c >> PK_LT) * N/16 + rg) << PK_LT | (c & (2^PK_LT - 1)).
// wk11hl / wk13y read it; wx reads a row-major copy (its full-K streams are faster on it).
constexpr int PK_LT = 1;
constexpr int WX_G = 132, WXG = 4, WX_STEP = WX_G * WXG;   // wx copy: main chunk (b, w, i) at WX_MAIN(b, w) + i * WX_STEP (step-major, s42)
#define WX_MAIN(b, w) ((size_t)((w) / WXG) * 8 * WX_STEP + (size_t)(b) * WXG + (w) % WXG)
#define CO(j) ((size_t)(((((j) >> lt) * nrg_) << lt) + ((j) & ((1 << lt) - 1))))
template <int MT, bool HX, int CPW, int D, int NS, int SLOT>
__device__ __forceinline__ void wx_lean(const uint8_t* msrc, const uint8_t* xsrc, u32 ring, u32 xs, int warp, int lane, int xc,
                                        u32 xbar_main, u32 xbar_rem, u32 xdone, float (*xslot_w)[16], u32 T0, float* acc) {
    constexpr int L = CPW + (HX ? 1 : 0), CB = 1536;
    const int lr = lane & 7, hb = (lane >> 3) & 1, g4 = lane >> 2, t4 = lane & 3;
    u32 xo[4];
#pragma unroll
    for (int kk = 0; kk < 4; kk++) xo[kk] = xs + lr * 128 + (((((kk << 1) | hb)) ^ lr) << 4);
    const u32 rl = ring + lane * 16, rd = ring + lane * 48;
    float ax[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < L; i++) {
        cp_wait<D - 1>();
        __syncwarp();
        if (i + D < L) {
            const uint8_t* src = (HX && i + D == 0) ? xsrc : msrc + (size_t)(i + D - (HX ? 1 : 0)) * (WX_STEP * CB);
            const u32 dst = rl + ((i + D) % NS) * SLOT;
#pragma unroll
            for (int p = 0; p < 3; p++) cp16(dst + p * 512, src + p * 512);
        }
        cp_commit();
        const u32 sl = rd + (i % NS) * SLOT;
        const uint4 q0 = lds128(sl), q1 = lds128(sl + 16), q2 = lds128(sl + 32);
        uint4 a[4];
        a[0] = dec8(make_uint2(q0.x, q0.y), q2.x, T0); a[1] = dec8(make_uint2(q0.z, q0.w), q2.y, T0);
        a[2] = dec8(make_uint2(q1.x, q1.y), q2.z, T0); a[3] = dec8(make_uint2(q1.z, q1.w), q2.w, T0);
        const bool rem = HX && i == 0;
        if (rem) mbar_wait0(xbar_rem);
        if (i == (HX ? 1 : 0)) mbar_wait0(xbar_main);
        const int c = rem ? xc : warp * CPW + i - (HX ? 1 : 0);
        float* ac = rem ? ax : acc;
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            u32 bb[2];
            if (MT == 8) ldsm_x2(bb, xo[kk] + (u32)c * 1024u);
            else ldsm_x2(bb, xs + (u32)c * 128u + ((((kk << 1) | hb) ^ (c & 7)) << 4));   // M == 1: every lane reads token 0's row
            mma16816(ac, a[kk], bb[0], bb[1]);
        }
        if (rem) {
#pragma unroll
            for (int q = 0; q < 4; q++) xslot_w[2 * t4 + (q & 1)][g4 + (q >> 1) * 8] = ax[q];
            __syncwarp();
            if (lane == 0) mbar_arrive(xdone);
        }
    }
}
// wx: qkv_gate m <= 8 (N = 2304 = 144 row groups of 16, K = 8192 = 128 chunks). G = 132 CTAs, one per main row group,
// full K: NW streaming warps each own CPW = NCT / NW contiguous chunks of the CTA's 16 rows (private D+1-slot cp.async
// ring, refill before decode, mma.sync m16n8k16 against the resident x). The NE = 12 remainder row groups are split
// over the G CTAs (SPL = 11 CTAs per group, warp w < nxe takes one remainder chunk first): their fp32 partials go to
// wsg, the last CTA of a group (acq_rel counter, reset by that CTA) sums them in order and stores bf16.
// Helper warp NW: issues the W prologue-independent x TMA (8-chunk boxes), applies the CTA's exception list
// (rows < 16: main rows; rows 16..31: remainder rows) and does the remainder reduction.
template <int NW, int D, int NCT, int G, int NE>
__global__ void __launch_bounds__((NW + 1) * 32, 1)
wx(const uint8_t* __restrict__ wp, const uint8_t* __restrict__ pl_, __nv_bfloat16* __restrict__ outp,
   float oscale, u32 T0, int M, float* __restrict__ wsg, int* __restrict__ cnt, const __grid_constant__ CUtensorMap tx) {   // tensor map last
    constexpr int KC = 4, CB = 1536, PPL = CB / 16 / 32, NS = D + 1, SLOT = CB;
    constexpr int SPL = G / NE, CPW = NCT / NW, XB = CPW, NXB = NCT / XB, N = (G + NE) * 16;
    static_assert(SPL * NE == G && CPW * NW == NCT && G == WX_G && CPW == 8, "geometry");
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
    __shared__ uint64_t xbar[NXB];
    __shared__ uint64_t xdone;
    __shared__ float xslot[NW][8][16];
    __shared__ float pcs[8][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int BR = M;
    const int b = blockIdx.x, e = b / SPL, s = b - e * SPL;
    const int xs0 = NCT * s / SPL, nxe = NCT * (s + 1) / SPL - xs0;     // this CTA's remainder chunks
    u32 xs = smem_u32(smem);                                           // [NCT][BR][128 B] + pad
    asm volatile("" : "+r"(xs));
    const int XBYTES = (NCT * BR * 128 + 1024 + 1023) & ~1023;
    const u32 tails = xs + XBYTES;                                     // [NW][CPW + 1][32 B] unused pad (kept: ring placement)
    const u32 rings = tails + NW * (CPW + 1) * 32;                     // [NW][NS][SLOT]
    if (warp < NW) {   // early start: the W prologue goes out before the barrier init
        const bool hx = warp < nxe;
        const u32 ring = rings + warp * (NS * SLOT);
        const size_t mstream = WX_MAIN(b, warp), xstream = (size_t)(G + e) * NCT + xs0 + warp;
#pragma unroll
        for (int i = 0; i < D; i++) {
            const uint8_t* src = wp + ((hx && i == 0) ? xstream : mstream + (size_t)(i - (hx ? 1 : 0)) * WX_STEP) * CB;
#pragma unroll
            for (int p = 0; p < PPL; p++) cp16(ring + i * SLOT + (p * 32 + lane) * 16, src + (p * 32 + lane) * 16);
            cp_commit();
        }
    }
    if (threadIdx.x == NW * 32) {
        for (int q = 0; q < NXB; q++) mbar_init(smem_u32(&xbar[q]), 1);
        mbar_init(smem_u32(&xdone), NW);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // x boxes: the ones holding this CTA's remainder chunks first, then the rest in order
        const int fb = xs0 / XB, lb = (xs0 + nxe - 1) / XB;
        for (int q0 = 0; q0 < NXB + (lb - fb + 1); q0++) {
            const int q = q0 <= lb - fb ? fb + q0 : q0 - (lb - fb + 1);
            if (q0 > lb - fb && q >= fb && q <= lb) continue;
            mbar_expect_tx(smem_u32(&xbar[q]), BR * XB * 128);
            tma3d(xs + q * XB * BR * 128, &tx, q * XB, smem_u32(&xbar[q]));
        }
    }
    __syncthreads();
    u32 plh = 0, plA[2] = {0u, 0u}, plV[2] = {0u, 0u};
    if (warp == NW) {
        const u32* pl = reinterpret_cast<const u32*>(pl_) + (size_t)b * 160;
        plh = __ldg(pl);
#pragma unroll
        for (int p = 0; p < 2; p++) { plA[p] = __ldg(pl + 32 + 64 * p + lane); plV[p] = __ldg(pl + 64 + 64 * p + lane); }
        {   // this CTA's exceptions -> pcs[t][row]
            const u32 Bb = T0 & 0xFFu;
            for (int q = 0; q < NXB; q++) mbar_wait0(smem_u32(&xbar[q]));
#define XADDR(k, t) (xs + ((k >> 6) * BR + (t)) * 128 + (((((k) & 63) >> 3) ^ ((((k) >> 6) * BR + (t)) & 7)) << 4) + ((k) & 7) * 2)
#define PCS(t, r) smem_u32(&pcs[t][r])
            EXC_LIST_PASS(XADDR, PCS)
#undef XADDR
#undef PCS
        }
        {   // remainder rows: partial -> wsg slot, the last of the SPL CTAs sums the slots in order (fp32) and stores bf16
            mbar_wait0(smem_u32(&xdone));
            const int slotid = e * SPL + s;
            for (int q = lane; q < 16 * M; q += 32) {
                const int r = q & 15, tok = q >> 4;
                float a = 0.f;
                for (int w = 0; w < nxe; w++) a += xslot[w][tok][r];
                a += pcs[tok][16 + r];
                wsg[(size_t)slotid * 256 + tok * 16 + r] = a;
            }
            __syncwarp();
            int last = 0;
            if (lane == 0) { int old; asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + e) : "memory"); last = old == SPL - 1; }
            last = __shfl_sync(0xffffffffu, last, 0);
            if (last) {
                // 4 rows x M tok per float4; lane handles float4 q = lane, lane + 32 (M <= 16 -> <= 64 float4); all SPL loads in flight
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int q = lane + 32 * h;
                    if (q < 4 * M) {
                        const int tok = q >> 2, r4 = (q & 3) * 4;
                        float4 v[SPL];
#pragma unroll
                        for (int t = 0; t < SPL; t++) v[t] = __ldcg(reinterpret_cast<const float4*>(wsg + (size_t)(e * SPL + t) * 256 + tok * 16 + r4));
                        float4 a = v[0];
#pragma unroll
                        for (int t = 1; t < SPL; t++) { a.x += v[t].x; a.y += v[t].y; a.z += v[t].z; a.w += v[t].w; }
                        __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x * oscale, a.y * oscale), b1 = __floats2bfloat162_rn(a.z * oscale, a.w * oscale);
                        uint2 o; o.x = *reinterpret_cast<u32*>(&b0); o.y = *reinterpret_cast<u32*>(&b1);
                        *reinterpret_cast<uint2*>(outp + (size_t)tok * N + (G + e) * 16 + r4) = o;
                    }
                }
                __syncwarp();
                if (lane == 0) cnt[e] = 0;
            }
        }
    } else if (M == 8 || M == 1) {
        const bool hx = warp < nxe;
        const int mc0 = warp * CPW;
        const u32 ring = rings + warp * (NS * SLOT);
        const uint8_t* msrc = wp + WX_MAIN(b, warp) * CB + lane * 16;
        const uint8_t* xsrc = wp + ((size_t)(G + e) * NCT + xs0 + warp) * CB + lane * 16;
        const int g4 = lane >> 2, t4 = lane & 3;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        const u32 xbm = smem_u32(&xbar[mc0 / XB]), xbr = smem_u32(&xbar[(xs0 + warp) / XB]), xdn = smem_u32(&xdone);
        if (!hx) { __syncwarp(); if (lane == 0) mbar_arrive(xdn); }
        if (M == 8) {
            if (hx) wx_lean<8, true, CPW, D, NS, SLOT>(msrc, xsrc, ring, xs, warp, lane, xs0 + warp, xbm, xbr, xdn, xslot[warp], T0, acc);
            else wx_lean<8, false, CPW, D, NS, SLOT>(msrc, xsrc, ring, xs, warp, lane, 0, xbm, xbr, xdn, xslot[warp], T0, acc);
        } else {
            if (hx) wx_lean<1, true, CPW, D, NS, SLOT>(msrc, xsrc, ring, xs, warp, lane, xs0 + warp, xbm, xbr, xdn, xslot[warp], T0, acc);
            else wx_lean<1, false, CPW, D, NS, SLOT>(msrc, xsrc, ring, xs, warp, lane, 0, xbm, xbr, xdn, xslot[warp], T0, acc);
        }
        cp_wait<0>();
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; q++) asm volatile("st.shared.f32 [%0], %1;" :: "r"(ring + (u32)((2 * t4 + (q & 1)) * 16 + g4 + (q >> 1) * 8) * 4u), "f"(acc[q]) : "memory");
    } else {
        const bool hx = warp < nxe;
        const int L = CPW + (hx ? 1 : 0);
        const int mc0 = warp * CPW;
        const u32 ring = rings + warp * (NS * SLOT);
        const size_t mstream = WX_MAIN(b, warp);                          // main chunks (step-major)
        const size_t xstream = (size_t)(G + e) * NCT + xs0 + warp;       // my remainder chunk
        auto kchunk = [&](int i) -> int { return (hx && i == 0) ? xs0 + warp : mc0 + i - (hx ? 1 : 0); };
        auto csrc = [&](int i) -> const uint8_t* { return wp + ((hx && i == 0) ? xstream : mstream + (size_t)(i - (hx ? 1 : 0)) * WX_STEP) * CB; };
        float acc[1][4];
#pragma unroll
        for (int q = 0; q < 4; q++) acc[0][q] = 0.f;
        const int lr = lane & 7, hb = (lane >> 3) & 1;
        const int g4 = lane >> 2, t4 = lane & 3;
        u32 xseen = 0;
        if (!hx) {
            __syncwarp();
            if (lane == 0) mbar_arrive(smem_u32(&xdone));
        }
        for (int i = 0; i < L; i++) {
            cp_wait<D - 1>();
            __syncwarp();
            const u32 slot = ring + (i % NS) * SLOT;
            if (i + D < L) {
                const uint8_t* src = csrc(i + D);
                const u32 nslot = ring + ((i + D) % NS) * SLOT;
#pragma unroll
                for (int p = 0; p < PPL; p++) cp16(nslot + (p * 32 + lane) * 16, src + (p * 32 + lane) * 16);
            }
            cp_commit();
            const int c = kchunk(i);   // K chunk (x column block)
            uint4 a[KC];
            { const uint4 q0 = lds128(slot + lane * 48), q1 = lds128(slot + lane * 48 + 16), q2 = lds128(slot + lane * 48 + 32); a[0] = dec8(make_uint2(q0.x, q0.y), q2.x, T0); a[1] = dec8(make_uint2(q0.z, q0.w), q2.y, T0); a[2] = dec8(make_uint2(q1.x, q1.y), q2.z, T0); a[3] = dec8(make_uint2(q1.z, q1.w), q2.w, T0); }
            const int xb = c / XB;
            if (!(xseen & (1u << xb))) { mbar_wait0(smem_u32(&xbar[xb])); xseen |= 1u << xb; }
#pragma unroll
            for (int kk = 0; kk < KC; kk++) {
                const int ch = (kk << 1) | hb;
                u32 bb[2];
                const int row = c * BR + lr;
                ldsm_x2(bb, xs + row * 128 + ((ch ^ (row & 7)) << 4));
                mma16816(acc[0], a[kk], bb[0], bb[1]);
            }
            if (hx && i == 0) {   // remainder chunk done: park its partial for the helper
#pragma unroll
                for (int q = 0; q < 4; q++) { xslot[warp][2 * t4 + (q & 1)][g4 + (q >> 1) * 8] = acc[0][q]; acc[0][q] = 0.f; }
                __syncwarp();
                if (lane == 0) mbar_arrive(smem_u32(&xdone));
            }
        }
        cp_wait<0>();
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; q++) asm volatile("st.shared.f32 [%0], %1;" :: "r"(ring + (u32)((2 * t4 + (q & 1)) * 16 + g4 + (q >> 1) * 8) * 4u), "f"(acc[0][q]) : "memory");
    }
    __syncthreads();
    // epilogue: thread = (tok, row pair): two chains of NW + 1 adds, one u32 store
    for (int q = threadIdx.x; q < M * 8; q += (NW + 1) * 32) {
        const int tok = q >> 3, r2 = (q & 7) * 2;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) {
            float ux, uy;
            asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(ux), "=f"(uy) : "r"(rings + (u32)w * (NS * SLOT) + (u32)(tok * 16 + r2) * 4u));
            s0 += ux; s1 += uy;
        }
        s0 += pcs[tok][r2]; s1 += pcs[tok][r2 + 1];
        __nv_bfloat162 b2 = __floats2bfloat162_rn(s0 * oscale, s1 * oscale);
        *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)tok * N + b * 16 + r2) = b2;
    }
}

void wx_gemm(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0,
             torch::Tensor ws, torch::Tensor cnt) {
    constexpr int NW = 16, NCT = 128, G = 132, NE = 12, D = 2;
    constexpr int CB = 1536, NS = D + 1, CPW = NCT / NW, SLOT = CB;
    const int M = x.size(0), Kx = x.size(1);
    TORCH_CHECK(Kx == NCT * 64 && out.size(1) == (G + NE) * 16 && M >= 1 && M <= 8 && x.stride(0) == Kx, "wx: shape");
    TORCH_CHECK(wp.numel() == (int64_t)(G + NE) * NCT * CB && ws.numel() >= G * 256 && cnt.numel() >= NE, "wx: buffers");
    const int XBYTES = (NCT * M * 128 + 1024 + 1023) & ~1023;
    const int smem = 1024 + XBYTES + NW * (CPW + 1) * 32 + NW * NS * SLOT;
    TORCH_CHECK(smem <= 232448 - 16 * 1024, "wx: smem ", smem);
    CUtensorMap tx;
    make_map3d(&tx, x.data_ptr(), M, Kx, M, CPW);
    auto kern = wx<NW, D, NCT, G, NE>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    kern<<<G, (NW + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)wp.data_ptr(), (const uint8_t*)pl.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), (float)oscale, (u32)t0, M, ws.data_ptr<float>(), cnt.data_ptr<int>(), tx);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "wx launch: ", cudaGetErrorString(err));
}

// =====================================================================================================================
// wk11hl: pooler m <= 7. CTA = RG = 2 row groups of 16 (32 rows) x full K. Streaming warp w = (rg = w % RG, ks = w / RG)
// streams an uneven 1/KS K slice of its 16 rows through a private D+1-slot cp.async ring (refill before decode), decodes
// to bf16 A fragments and runs mma.sync against the resident x slice (one 3D TMA box per slice: [NBX chunks][tok][128 B]).
// 4 helper warps: helper 0 applies the CTA's exception list into smem corrections (helpers 1..3 zero theirs).
// Epilogue: fp32 sum of the KS slice partials + corrections, x oscale, one bf16 rounding.
// EARLY (m = 1): the W prologue goes out before the barrier init, and the helper thread issues x during the init.
template <int NW, int RG, int D, bool EARLY>
__global__ void __launch_bounds__(NW * 32 + 128, 1)
wk11hl(const uint8_t* __restrict__ wp, const uint8_t* __restrict__ pl_, __nv_bfloat16* __restrict__ outp,
       float oscale, u32 T0, int M, int N, int BR, int NBX, int XST, const __grid_constant__ CUtensorMap tx) {   // tensor map last
    constexpr int lt = PK_LT;
    constexpr int KS = NW / RG;
    constexpr int KC = 4, CB = 1536, PPL = CB / 16 / 32;
    constexpr int NS = D + 1;     // ring slots (refill before decode)
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
    __shared__ uint64_t xbar[KS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int group = blockIdx.x;
    const int rg = warp % RG, ks = warp / RG;
    constexpr int NCT = 128;   // Kx = 8192 (checked at launch)
    const int k0 = 0, k1 = NCT;
    const int c0 = k0 + (k1 - k0) * ks / KS, c1 = k0 + (k1 - k0) * (ks + 1) / KS;
    const int NC = c1 - c0;
    const u32 xs = smem_u32(smem);                     // [KS][XST bytes]: [NBX chunks][BR tok][128 B]
    const u32 tails = xs + KS * XST;                   // [NW][NBX][32 B]: here the helpers' correction slots
    const u32 rings = tails + NW * NBX * 32;           // [NW][NS][CB]
    if (EARLY && warp < NW) {
        const u32 ring = rings + warp * (NS * CB);
        const int nrg_ = N >> 4;
        const uint8_t* wsrc = wp + (CO(c0) + ((size_t)(group * RG + rg) << lt)) * CB;
#pragma unroll
        for (int c = 0; c < D; c++) {
            if (c < NC) {
#pragma unroll
                for (int p = 0; p < PPL; p++) cp16(ring + c * CB + (p * 32 + lane) * 16, wsrc + CO(c) * CB + (p * 32 + lane) * 16);
            }
            cp_commit();
        }
    }
    if (threadIdx.x == (EARLY ? NW * 32 : 0)) {
        for (int b = 0; b < KS; b++) mbar_init(smem_u32(&xbar[b]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        if (EARLY) {
            for (int b = 0; b < KS; b++) {
                const int cb = k0 + (k1 - k0) * b / KS;
                mbar_expect_tx(smem_u32(&xbar[b]), BR * NBX * 128);
                tma3d(xs + b * XST, &tx, cb, smem_u32(&xbar[b]));
            }
        }
    }
    __syncthreads();
    if (!EARLY && threadIdx.x == 0) {
        for (int b = 0; b < KS; b++) {
            const int cb = k0 + (k1 - k0) * b / KS;
            mbar_expect_tx(smem_u32(&xbar[b]), BR * NBX * 128);
            tma3d(xs + b * XST, &tx, cb, smem_u32(&xbar[b]));
        }
    }
    if (warp >= NW) {   // helpers: helper 0 applies this CTA's exception list (row = CTA row 0..31)
        const int hh = warp - NW;
        // correction slot of helper h: (h + 4 * (t >> 2)) * NBX * 32 bytes, float ((t & 3) * 32 + row); helpers 1..3 hold zeros
#define PCS(t, r) (tails + (hh + 4 * ((t) >> 2)) * NBX * 32 + (((t) & 3) * (RG * 16) + (r)) * 4)
        if (hh == 0) {
            const u32* pl = reinterpret_cast<const u32*>(pl_) + (size_t)group * 160;
            u32 plA[2], plV[2];
            const u32 plh = __ldg(pl);
#pragma unroll
            for (int p = 0; p < 2; p++) { plA[p] = __ldg(pl + 32 + 64 * p + lane); plV[p] = __ldg(pl + 64 + 64 * p + lane); }
            const u32 Bb = T0 & 0xFFu;
            for (int b = 0; b < KS; b++)
                mbar_wait0(smem_u32(&xbar[b]));
            constexpr int CPS = NCT / KS;
#define XADDR(k, t) (xs + (((k) >> 6) / CPS) * XST + ((((k) >> 6) % CPS) * BR + (t)) * 128 + (((((k) & 63) >> 3) ^ (((((k) >> 6) % CPS) * BR + (t)) & 7)) << 4) + ((k) & 7) * 2)
            EXC_LIST_PASS(XADDR, PCS)
#undef XADDR
        } else {
#pragma unroll
            for (int t = 0; t < 8; t++) asm volatile("st.shared.f32 [%0], %1;" :: "r"(PCS(t, lane)), "f"(0.f) : "memory");
        }
#undef PCS
        __syncwarp();
        __syncthreads();
        return;
    }
    const u32 ring = rings + warp * (NS * CB);
    const int nrg_ = N >> 4;
    const uint8_t* wsrc = wp + (CO(c0) + ((size_t)(group * RG + rg) << lt)) * CB;
    if (!EARLY)
#pragma unroll
    for (int c = 0; c < D; c++) {
        if (c < NC) {
#pragma unroll
            for (int p = 0; p < PPL; p++) cp16(ring + c * CB + (p * 32 + lane) * 16, wsrc + CO(c) * CB + (p * 32 + lane) * 16);
        }
        cp_commit();
    }
    float acc[1][4];
#pragma unroll
    for (int q = 0; q < 4; q++) acc[0][q] = 0.f;
    const int lq = lane >> 3, lr = lane & 7;
    const int tok2 = lr, hb = lq & 1;
    const u32 xk = xs + ks * XST;
    if (M == 8 && NC == 16) {   // not reached by the current routes (pooler m 8 runs wk13y); kept so the kernel's SASS stays as measured
        const uint8_t* wsl = wsrc + lane * 16;
        const u32 rl = ring + lane * 16, rd = ring + lane * 48;
        u32 xo[KC];
#pragma unroll
        for (int kk = 0; kk < KC; kk++) xo[kk] = xk + tok2 * 128 + (((((kk << 1) | hb)) ^ tok2) << 4);
#pragma unroll
        for (int c = 0; c < 16; c++) {
            cp_wait<D - 1>();
            __syncwarp();
            if (c + D < 16) {
                const uint8_t* src = wsl + CO(c + D) * CB;
                const u32 nslot = rl + ((c + D) % NS) * CB;
#pragma unroll
                for (int p = 0; p < PPL; p++) cp16(nslot + p * 512, src + p * 512);
            }
            cp_commit();
            const u32 sl = rd + (c % NS) * CB;
            const uint4 q0 = lds128(sl), q1 = lds128(sl + 16), q2 = lds128(sl + 32);
            uint4 a[KC];
            a[0] = dec8(make_uint2(q0.x, q0.y), q2.x, T0); a[1] = dec8(make_uint2(q0.z, q0.w), q2.y, T0);
            a[2] = dec8(make_uint2(q1.x, q1.y), q2.z, T0); a[3] = dec8(make_uint2(q1.z, q1.w), q2.w, T0);
            if (c == 0) mbar_wait0(smem_u32(&xbar[ks]));
#pragma unroll
            for (int kk = 0; kk < KC; kk++) {
                u32 b[2];
                ldsm_x2(b, xo[kk] + c * 1024);   // M == 8: row c * 8 + tok2, row & 7 == tok2
                mma16816(acc[0], a[kk], b[0], b[1]);
            }
        }
    } else if (M == 1 && NC == 16) {
        const uint8_t* wsl = wsrc + lane * 16;
        const u32 rl = ring + lane * 16, rd = ring + lane * 48;
        const u32 xh0 = xk + (hb << 4), xh1 = xk + ((hb ^ 1) << 4);
#pragma unroll
        for (int c = 0; c < 16; c++) {
            cp_wait<D - 1>();
            __syncwarp();
            if (c + D < 16) {
                const uint8_t* src = wsl + CO(c + D) * CB;
                const u32 nslot = rl + ((c + D) % NS) * CB;
#pragma unroll
                for (int p = 0; p < PPL; p++) cp16(nslot + p * 512, src + p * 512);
            }
            cp_commit();
            const u32 sl = rd + (c % NS) * CB;
            const uint4 q0 = lds128(sl), q1 = lds128(sl + 16), q2 = lds128(sl + 32);
            uint4 a[KC];
            a[0] = dec8(make_uint2(q0.x, q0.y), q2.x, T0); a[1] = dec8(make_uint2(q0.z, q0.w), q2.y, T0);
            a[2] = dec8(make_uint2(q1.x, q1.y), q2.z, T0); a[3] = dec8(make_uint2(q1.z, q1.w), q2.w, T0);
            if (c == 0) mbar_wait0(smem_u32(&xbar[ks]));
#pragma unroll
            for (int kk = 0; kk < KC; kk++) {
                u32 b[2];
                // M == 1: all lanes read token 0's row of chunk c; chunk (2kk | hb) ^ (c & 7)
                ldsm_x2(b, ((c & 1) ? xh1 : xh0) + c * 128 + ((((kk << 1) ^ (c & 6))) << 4));
                mma16816(acc[0], a[kk], b[0], b[1]);
            }
        }
    } else
    for (int c = 0; c < NC; c++) {
        cp_wait<D - 1>();
        __syncwarp();
        const u32 slot = ring + (c % NS) * CB;
        if (c + D < NC) {
            const uint8_t* src = wsrc + CO(c + D) * CB;
            const u32 nslot = ring + ((c + D) % NS) * CB;
#pragma unroll
            for (int p = 0; p < PPL; p++) cp16(nslot + (p * 32 + lane) * 16, src + (p * 32 + lane) * 16);
        }
        cp_commit();
        uint4 a[KC];
        { const uint4 q0 = lds128(slot + lane * 48), q1 = lds128(slot + lane * 48 + 16), q2 = lds128(slot + lane * 48 + 32); a[0] = dec8(make_uint2(q0.x, q0.y), q2.x, T0); a[1] = dec8(make_uint2(q0.z, q0.w), q2.y, T0); a[2] = dec8(make_uint2(q1.x, q1.y), q2.z, T0); a[3] = dec8(make_uint2(q1.z, q1.w), q2.w, T0); }
        if (c == 0) mbar_wait0(smem_u32(&xbar[ks]));
#pragma unroll
        for (int kk = 0; kk < KC; kk++) {
            const int ch = (kk << 1) | hb;
            u32 b[2];
            const int row = c * BR + tok2;
            ldsm_x2(b, xk + row * 128 + ((ch ^ (row & 7)) << 4));
            mma16816(acc[0], a[kk], b[0], b[1]);
        }
    }
    cp_wait<0>();
    __syncwarp();
    {
        const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int rl = g + (q >> 1) * 8, tok = 2 * t4 + (q & 1);
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ring + (u32)(tok * 16 + rl) * 4u), "f"(acc[0][q]) : "memory");
        }
    }
    __syncthreads();
    // epilogue: thread = (row group, tok, row pair): chains of KS + 4 adds, one u32 store
    for (int q = threadIdx.x; q < RG * M * 8; q += NW * 32) {
        const int r = q >= M * 8 ? 1 : 0, rem = q - r * (M * 8);   // RG == 2
        const int tok = rem >> 3, r2 = (rem & 7) * 2, c8 = r2 >> 3, j = r2 & 7;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int k = 0; k < KS; k++) {
            float ux, uy;
            asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(ux), "=f"(uy) : "r"(rings + (u32)(k * RG + r) * (NS * CB) + (u32)(tok * 16 + c8 * 8 + j) * 4u));
            s0 += ux; s1 += uy;
        }
#pragma unroll
        for (int h4 = 0; h4 < 4; h4++) {
            float ux, uy;
            asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(ux), "=f"(uy) : "r"(tails + (u32)(h4 + 4 * (tok >> 2)) * NBX * 32 + (u32)((tok & 3) * (RG * 16) + r * 16 + c8 * 8 + j) * 4u));
            s0 += ux; s1 += uy;
        }
        __nv_bfloat162 b2 = __floats2bfloat162_rn(s0 * oscale, s1 * oscale);
        *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)tok * N + (group * RG + r) * 16 + r2) = b2;
    }
}

template <bool EARLY>
static void launch11hl(const torch::Tensor& wp, const torch::Tensor& pl, const torch::Tensor& x, torch::Tensor& out, double oscale, int64_t t0, int N) {
    constexpr int NW = 16, RG = 2, D = EARLY ? 4 : 2;
    const int M = x.size(0), Kx = x.size(1);
    constexpr int CB = 1536, KS = NW / RG, NS = D + 1;
    const int NCT = Kx / 64;
    const int NBX = (NCT + KS - 1) / KS + 1;     // max chunks per K slice (+1: uneven splits)
    const int BR = M;
    const int XST = (NBX * BR * 128 + 8 * 128 + 1023) & ~1023;
    TORCH_CHECK(Kx == 8192 && N % (16 * RG) == 0 && M >= 1 && M <= 8 && NBX <= 256 && NCT >= KS && (NCT % 8) == 0, "wk11hl: shape");
    TORCH_CHECK(wp.numel() == (int64_t)(N / 16) * NCT * CB, "wk11hl: packed size");
    TORCH_CHECK(NBX * 32 >= 4 * RG * 16 * 4, "wk11hl: correction slots");
    const int smem = 1024 + KS * XST + NW * NBX * 32 + NW * NS * CB;
    TORCH_CHECK(smem <= 232448 - 1024, "wk11hl: smem ", smem);
    CUtensorMap tx;
    make_map3d(&tx, x.data_ptr(), M, Kx, BR, NBX);
    auto kern = wk11hl<NW, RG, D, EARLY>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    kern<<<N / (16 * RG), NW * 32 + 128, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)wp.data_ptr(), (const uint8_t*)pl.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), (float)oscale, (u32)t0, M, N, BR, NBX, XST, tx);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "wk11hl launch: ", cudaGetErrorString(err));
}

void wk11hl_gemm(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0) {
    const int N = out.size(1);
    if (x.size(0) == 1) launch11hl<true>(wp, pl, x, out, oscale, t0, N);
    else launch11hl<false>(wp, pl, x, out, oscale, t0, N);
}

// =====================================================================================================================
// wk13y: qkv_gate m 9..32, pooler m 8 / 17..32, unpooler m 9..32. A cluster of CL CTAs owns one 64-row block (4 row groups of 16) x
// full K; rank r takes K chunks [NCT*r/CL, NCT*(r+1)/CL), split again over KS = 4 warpgroups. Each warp streams its 16 rows
// through a private D+1-slot cp.async ring, decodes to register A fragments and runs wgmma m64nNTOKk16 against x, which a
// producer warp streams per K slice through an XR-slot ring of XC-chunk 3D TMA boxes ([XC][NTOK tok][128 B], swizzled).
// 4 patch-helper warps (one per K slice) follow that slice's x boxes and add the exceptions' exact (e - d) * x as two-level
// int32 fixed point (red.shared.add.u32; exact for power-of-two probe rows) from the per-(CTA, slice) exception list.
// NCMIN <= chunks per warp <= NCM: the chunk loop is fully unrolled. Epilogue: KS partials summed in smem (fp32) + corrections;
// for CL > 1 a reduce-scatter (st.async of fp32 partials into the owning rank's smem), then one bf16 rounding.
// Epilogue variants (EPI):
//   EPI_BASE: the helpers' int32 corrections are added per item after the KS sum; CL > 1: reduce-scatter of 8-row x 1-token
//             items (item e owned by rank e % CL; the others st.async their fp32 partial into the owner's smem).
//   EPI_PL:   the helpers fold their corrections into one fp32 tile while the stream runs; added after the KS sum.
//   EPI_DQ:   folded corrections as PL; odd warpgroups hand their fragments to the even partner (WG-pair pre-reduction), then
//             token pairs are reduce-scattered (pair p owned by rank p % CL) as raw fragments + the folded correction rows.
constexpr int EPI_BASE = 0, EPI_PL = 1, EPI_DQ = 2;
template <int NTOK, int CL, int XR, int NCM, int NCMIN, int EPI>
__global__ void __launch_bounds__(4 * 128 + 32 + 128, 1)
wk13y(const uint8_t* __restrict__ wp, const uint8_t* __restrict__ pl, __nv_bfloat16* __restrict__ outp,
     float oscale, u32 T0, int M, int N, int Kx, float fxs, const __grid_constant__ CUtensorMap tx) {   // tensor map last
    static_assert(EPI != EPI_DQ || CL > 1, "wk13y: DQ needs a cluster");
    constexpr bool PF = EPI != EPI_BASE, DQ = EPI == EPI_DQ;   // PF: folded fp32 corrections
    constexpr int NP = NTOK / 2, NPM = (NP + CL - 1) / CL;   // DQ: token pairs, max owned pairs per rank
    constexpr int KSP = 2;                                   // DQ: push slots per sender (one per WG pair)
    constexpr int lt = PK_LT;
    constexpr int XC = 2, D = 2;
    constexpr int KS = 4;
    constexpr int KC = 4;
    constexpr int CB = KC * 384, PPL = CB / 16 / 32;
    constexpr int NS = D + 1;
    constexpr int XSL = XC * NTOK * 128;
    static_assert(NCMIN >= D && NCMIN <= NCM, "wk13y: NCMIN");
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
    __shared__ uint64_t xfull[KS][XR], xempty[KS][XR];
    __shared__ uint64_t cbar, pbar;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int crank = (CL > 1) ? (int)(blockIdx.x % CL) : 0;
    const int group = blockIdx.x / CL;                 // 64-row block
    const int NCT = Kx / 64;
    const int k0 = NCT * crank / CL, k1 = NCT * (crank + 1) / CL;
    const u32 xs = smem_u32(smem);                     // [KS][XR][XSL]
    const u32 rings = xs + KS * XR * XSL;              // [16 warps][NS][CB]
    const u32 cbuf = rings + 16 * NS * CB;             // [CL-1][8*M items][32 B]
    const u32 corr = (cbuf + (DQ ? (CL - 1) * NPM * 512 * (KSP + 1) : (CL - 1) * 8 * M * 32) + 127) & ~127u;   // [2][NTOK tok][64 rows] int32 patch corrections
    const int NE = 8 * M;                              // items of 8 rows x 1 token
    if (warp < 16) {   // early start: the W prologue goes out before the barrier init
        const int ks = warp >> 2, wl = warp & 3;
        const int c0 = k0 + (k1 - k0) * ks / KS, c1 = k0 + (k1 - k0) * (ks + 1) / KS;
        const u32 ring = rings + warp * (NS * CB);
        const int rg_ = group * 4 + wl, NRG_ = N >> 4, tm_ = (1 << lt) - 1;
#pragma unroll
        for (int c = 0; c < D; c++) {
            const int ca = c0 + c;
            const uint8_t* wsrc = wp + ((size_t)((((ca >> lt) * NRG_ + rg_) << lt) | (ca & tm_))) * CB;
#pragma unroll
            for (int p = 0; p < PPL; p++) cp16(ring + c * CB + (p * 32 + lane) * 16, wsrc + (p * 32 + lane) * 16);
            cp_commit();
        }
    }
    if (threadIdx.x == 512) {   // the x producer thread inits, then issues x round 0 before __syncthreads
        for (int b = 0; b < KS; b++)
            for (int r = 0; r < XR; r++) { mbar_init(smem_u32(&xfull[b][r]), 1); mbar_init(smem_u32(&xempty[b][r]), 5); }
        mbar_init(smem_u32(&cbar), 1);
        mbar_init(smem_u32(&pbar), 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int b = 0; b < KS; b++) {
            const int cb0 = k0 + (k1 - k0) * b / KS;
            mbar_expect_tx(smem_u32(&xfull[b][0]), XSL);
            tma3d(xs + b * XR * XSL, &tx, cb0, smem_u32(&xfull[b][0]));
        }
    }
    __syncthreads();
    if (CL > 1) {
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
        if (threadIdx.x == 0) {
            if (DQ) mbar_expect_tx(smem_u32(&cbar), (CL - 1) * (((M + 1) / 2 - crank + CL - 1) / CL) * 512 * (KSP + 1));
            else mbar_expect_tx(smem_u32(&cbar), (CL - 1) * ((NE - crank + CL - 1) / CL) * 32);
        }
    }
    if (warp == 16) {   // x producer
        if (lane == 0) {
            constexpr int nst = (NCM + XC - 1) / XC;
#pragma unroll 1
            for (int j = 1; j < nst; j++) {
                const int r = j % XR;
#pragma unroll
                for (int b = 0; b < KS; b++) {
                    const int cb0 = k0 + (k1 - k0) * b / KS, cb1 = k0 + (k1 - k0) * (b + 1) / KS;
                    if (cb1 - cb0 < NCMIN || cb1 - cb0 > NCM) __builtin_unreachable();
                    if (j * XC >= NCMIN && j * XC >= cb1 - cb0) continue;
                    if (j >= XR) mbar_wait(smem_u32(&xempty[b][r]), ((j / XR) - 1) & 1);
                    mbar_expect_tx(smem_u32(&xfull[b][r]), XSL);
                    tma3d(xs + (b * XR + r) * XSL, &tx, cb0 + j * XC, smem_u32(&xfull[b][r]));
                }
            }
        }
        if (CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        return;
    }
    if (warp >= 17) {   // patch helper b = warp - 17: follows K slice b's x boxes
        const int b = warp - 17;
        // exception list: [CTA][slice][64 u32]: [0] = n, [1 + i] = k | row << 16 (i < 31), [32 + i] = v; sorted by k
        const u32* blk = reinterpret_cast<const u32*>(pl) + ((size_t)blockIdx.x * 4 + b) * 64;
        const u32 w0 = __ldg(blk + lane), w1 = __ldg(blk + 32 + lane);
        for (int i = b * 32 + lane; i < 2 * NTOK * 64; i += 128) asm volatile("st.shared.u32 [%0], %1;" :: "r"(corr + i * 4), "r"(0u) : "memory");
        asm volatile("bar.sync 2, 128;" ::: "memory");   // corr zeroed by all helpers
        const int n = __shfl_sync(0xffffffffu, (int)w0, 0);
        const int cb0 = k0 + (k1 - k0) * b / KS, cb1 = k0 + (k1 - k0) * (b + 1) / KS, nc = cb1 - cb0;
        if (nc < NCMIN || nc > NCM) __builtin_unreachable();
        const u32 Bb = T0 & 0xFFu;
        const float fxi = 1.f / fxs, fxl = fxs * 16777216.f;
        const int nst = (nc + XC - 1) / XC;
        int p = 0;
        u32 An = __shfl_sync(0xffffffffu, w0, 1);
#pragma unroll 1
        for (int j = 0; j < nst; j++) {
            const int r = j % XR;
            mbar_wait(smem_u32(&xfull[b][r]), (j / XR) & 1);
            const u32 sl = xs + (b * XR + r) * XSL;
            while (p < n && ((int)((An & 0xFFFFu) >> 6) - cb0) / XC == j) {
                const u32 V = __shfl_sync(0xffffffffu, w1, p);
                if (lane < M) {
                    const int k = (int)(An & 0xFFFFu), row = (int)(An >> 16);
                    const int lc = (k >> 6) - cb0 - j * XC, kc = k & 63;
                    const int rr = lc * NTOK + lane;
                    u32 hv; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(hv) : "r"(sl + rr * 128 + ((((kc >> 3) ^ (rr & 7)) << 4)) + (kc & 7) * 2));
                    const float xv = __uint_as_float(hv << 16);
                    const float e = __uint_as_float(V << 16), d = __uint_as_float((((V >> 15) << 15) | (Bb << 8)) << 16);
                    const float c1 = e * xv, c2 = -d * xv;
                    const float q1 = rintf(c1 * fxs), q2 = rintf(c2 * fxs);
                    const float l1 = rintf(fmaf(-q1, fxi, c1) * fxl), l2 = rintf(fmaf(-q2, fxi, c2) * fxl);
                    const u32 ci = (u32)((lane * 64 + row) * 4);
                    asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(corr + ci), "r"((u32)((int)q1 + (int)q2)) : "memory");
                    asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(corr + NTOK * 256 + ci), "r"((u32)((int)l1 + (int)l2)) : "memory");
                }
                p++;
                An = __shfl_sync(0xffffffffu, w0, (p + 1) & 31);
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(smem_u32(&xempty[b][r]));
        }
        __syncwarp();
        if constexpr (PF) {   // all helpers done -> fold coarse + fine into one fp32 correction tile (in place)
            asm volatile("bar.sync 2, 128;" ::: "memory");
            const float is = __int_as_float(0x7f000000 - __float_as_int(fxs)), il = is * (1.f / 16777216.f);
            constexpr int NI = NTOK * 16 / 128;   // v4 groups per helper thread
            int4 cu[NI], cv[NI];
#pragma unroll
            for (int it = 0; it < NI; it++) {
                const u32 a = corr + (u32)((it * 128 + b * 32 + lane) * 16);
                asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(cu[it].x), "=r"(cu[it].y), "=r"(cu[it].z), "=r"(cu[it].w) : "r"(a));
                asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(cv[it].x), "=r"(cv[it].y), "=r"(cv[it].z), "=r"(cv[it].w) : "r"(a + NTOK * 256));
            }
#pragma unroll
            for (int it = 0; it < NI; it++) {
                const u32 a = corr + (u32)((it * 128 + b * 32 + lane) * 16);
                asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"((float)cu[it].x * is + (float)cv[it].x * il), "f"((float)cu[it].y * is + (float)cv[it].y * il),
                             "f"((float)cu[it].z * is + (float)cv[it].z * il), "f"((float)cu[it].w * is + (float)cv[it].w * il) : "memory");
            }
            __syncwarp();
        }
        if (lane == 0) mbar_arrive(smem_u32(&pbar));
        if (CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        if constexpr (DQ) {   // push the folded correction rows of the other ranks' pairs: rcor(s, op) = [2 tok][64 rows] f32
            asm volatile("bar.sync 2, 128;" ::: "memory");   // fold complete in all helpers
            for (int job = b * 32 + lane; job < (CL - 1) * NPM * 32; job += 128) {
                const int oi = job / (NPM * 32), op = (job >> 5) % NPM, q = job & 31;
                const int o = (crank + 1 + oi) % CL, p2 = op * CL + o;
                if (2 * p2 >= M) continue;
                const int sl = (crank - o - 1 + CL) % CL, tt = q >> 4, r4 = (q & 15) * 4;
                float4 v;
                asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(corr + (u32)(((2 * p2 + tt) * 64 + r4) * 4)) : "memory");
                const u32 dst = cbuf + (u32)((CL - 1) * KSP * NPM * 512 + (sl * NPM + op) * 512 + (tt * 64 + r4) * 4);
                u32 rdst, rbar;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(dst), "r"(o));
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(smem_u32(&cbar)), "r"(o));
                asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" :: "r"(rdst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
            }
        }
        return;
    }
    const int ks = __shfl_sync(0xffffffffu, warp >> 2, 0), wl = warp & 3;
    const int c0 = k0 + (k1 - k0) * ks / KS, c1 = k0 + (k1 - k0) * (ks + 1) / KS;
    const int NC = c1 - c0;
    if (NC < NCMIN || NC > NCM) __builtin_unreachable();
    const u32 ring = rings + warp * (NS * CB);
    const uint8_t* wsl = wp + lane * 16;
    const int rg_ = group * 4 + wl, NRG_ = N >> 4, tm_ = (1 << lt) - 1;
    asm volatile("" : "+l"(wsl));
    asm volatile("" : "+r"(T0));
    const u32 rl = ring + lane * 16;
    float acc[NTOK / 2];
#pragma unroll
    for (int q = 0; q < NTOK / 2; q++) acc[q] = 0.f;
    uint4 a0[KC], a1[KC];
    auto load_dec = [&](int c, uint4 (&dst)[KC]) {
        cp_wait<D - 1>();
        __syncwarp();
        const u32 slot = ring + (c % NS) * CB;
        if (c + D < NCMIN || c + D < NC) {
            const int ca = c0 + c + D; const uint8_t* src = wsl + (size_t)((((ca >> lt) * NRG_ + rg_) << lt) | (ca & tm_)) * CB;
            const u32 nslot = rl + ((c + D) % NS) * CB;
#pragma unroll
            for (int p = 0; p < PPL; p++) cp16(nslot + p * 512, src + p * 512);
        }
        cp_commit();
        { const uint4 q0 = lds128(slot + lane * 48), q1 = lds128(slot + lane * 48 + 16), q2 = lds128(slot + lane * 48 + 32); dst[0] = dec8(make_uint2(q0.x, q0.y), q2.x, T0); dst[1] = dec8(make_uint2(q0.z, q0.w), q2.y, T0); dst[2] = dec8(make_uint2(q1.x, q1.y), q2.z, T0); dst[3] = dec8(make_uint2(q1.z, q1.w), q2.w, T0); }
    };
    const u64 dx0 = desc_sw128(xs + ks * XR * XSL);
    auto step = [&](int c, uint4 (&cur)[KC], uint4 (&nxt)[KC]) {
        const int j = c / XC, cc = c - j * XC, xr = j % XR;
        if (cc == 0) mbar_wait(smem_u32(&xfull[ks][xr]), (j / XR) & 1);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < KC; kk++) Wg<NTOK>::mma(acc, cur[kk], dx0 + (u64)((xr * XSL + cc * (NTOK * 128) + kk * 32) >> 4), 1);
        wg_commit();
        wg_wait<1>();
        // chunk c-1's wgmma is complete: release its x slot if it closed a box
        if (c >= 1 && (((c - 1) % XC) == XC - 1) && lane == 0) mbar_arrive(smem_u32(&xempty[ks][((c - 1) / XC) % XR]));
        if (c + 1 < NCMIN || c + 1 < NC) load_dec(c + 1, nxt);
    };
    if (CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    load_dec(0, a0);
#pragma unroll
    for (int c = 0; c < NCM; c += 2) {   // NCMIN <= NC <= NCM (checked at launch): fully unrolled, guards only above NCMIN
        if (c < NCMIN || c < NC) step(c, a0, a1);
        if (c + 1 < NCMIN || c + 1 < NC) step(c + 1, a1, a0);
    }
    wg_wait<0>();
    if constexpr (DQ) {   // odd WG hands its fragments to the even partner (own ring, thread-private v4), then leaves
        if (ks & 1) {
            cp_wait<0>();
#pragma unroll
            for (int q = 0; q < NTOK / 8; q++)
                asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(ring + (u32)((q * 32 + lane) * 16)), "f"(acc[4 * q]), "f"(acc[4 * q + 1]), "f"(acc[4 * q + 2]), "f"(acc[4 * q + 3]) : "memory");
            asm volatile("bar.arrive %0, 256;" :: "r"(3 + (ks >> 1)) : "memory");
            return;
        }
        asm volatile("bar.sync %0, 256;" :: "r"(3 + (ks >> 1)) : "memory");
        const u32 pr = rings + (u32)((warp + 4) * (NS * CB));
#pragma unroll
        for (int q = 0; q < NTOK / 8; q++) {
            float4 u;
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(pr + (u32)((q * 32 + lane) * 16)) : "memory");
            acc[4 * q] += u.x; acc[4 * q + 1] += u.y; acc[4 * q + 2] += u.z; acc[4 * q + 3] += u.w;
        }
    }
    if constexpr (DQ) {   // raw fragments of non-owned pairs -> owner: rbuf(s, ks, op) = [64 rows][2 tok] f32
        const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
        for (int j = 0; j < NTOK / 8; j++) {
            const int p2 = 4 * j + t4, o = p2 % CL, op = p2 / CL;
            if (o != crank && 2 * p2 < M) {
                const int sl = (crank - o - 1 + CL) % CL;
                const u32 dst = cbuf + (u32)(((sl * KSP + (ks >> 1)) * NPM + op) * 512 + (wl * 8 + g) * 16);
                u32 rdst, rbar;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(dst), "r"(o));
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(smem_u32(&cbar)), "r"(o));
                asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" :: "r"(rdst), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]), "r"(rbar) : "memory");
            }
        }
    }
    cp_wait<0>();
    __syncwarp();
    // ---- lean epilogue (s38W): per-warp fp32 tile [NTOK tok][16 rows] (row stride 20 floats + per-warp skew) via STS
    {
        const u32 tl = ring + ((wl & 1) * 16 + (wl >> 1) * 64);
        const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
        for (int j = 0; j < NTOK / 8; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int rl = g + (q >> 1) * 8, tok = 8 * j + 2 * t4 + (q & 1);
                asm volatile("st.shared.f32 [%0], %1;" :: "r"(tl + (u32)(tok * 20 + rl) * 4u), "f"(acc[4 * j + q]) : "memory");
            }
    }
    if constexpr (DQ) asm volatile("bar.sync 1, 256;" ::: "memory");
    else asm volatile("bar.sync 1, 512;" ::: "memory");
    if constexpr (DQ) {   // owner item: owned valid pair op (tokens t0, t0 + 1) x warp wlr x rows {g0, g0+1, g0+8, g0+9}
        const int e = threadIdx.x;
        const int npo = (((M + 1) >> 1) - crank + CL - 1) / CL;
        if (e >= npo * 16) return;
        const int op = e >> 4, wlr = (e >> 2) & 3, g0 = (e & 3) * 2, t0 = 2 * (op * CL + crank);
        const bool t1v = t0 + 1 < M;
        float a[2][4];   // [token][rows g0, g0+1, g0+8, g0+9]
        {
            mbar_wait(smem_u32(&pbar), 0);
            const u32 ca = corr + (u32)((t0 * 64 + wlr * 16 + g0) * 4);
            float2 u, w;
#pragma unroll
            for (int tt = 0; tt < 2; tt++) {
                asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(u.x), "=f"(u.y) : "r"(ca + tt * 256));
                asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(w.x), "=f"(w.y) : "r"(ca + tt * 256 + 32));
                a[tt][0] = u.x; a[tt][1] = u.y; a[tt][2] = w.x; a[tt][3] = w.y;
            }
            const u32 src = rings + (u32)wlr * (NS * CB) + (u32)((wlr & 1) * 16 + (wlr >> 1) * 64) + (u32)(t0 * 20 + g0) * 4u;
#pragma unroll
            for (int k = 0; k < KS; k += 2)   // even WGs (odd partners pre-added)
#pragma unroll
                for (int tt = 0; tt < 2; tt++) {
                    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(u.x), "=f"(u.y) : "r"(src + k * 4 * NS * CB + tt * 80));
                    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(w.x), "=f"(w.y) : "r"(src + k * 4 * NS * CB + tt * 80 + 32));
                    a[tt][0] += u.x; a[tt][1] += u.y; a[tt][2] += w.x; a[tt][3] += w.y;
                }
        }
        mbar_wait(smem_u32(&cbar), 0);
#pragma unroll
        for (int sl = 0; sl < CL - 1; sl++) {
#pragma unroll
            for (int k = 0; k < KSP; k++) {   // [wl][g][(g,t0) (g,t1) (g+8,t0) (g+8,t1)]
                const u32 rb = cbuf + (u32)(((sl * KSP + k) * NPM + op) * 512 + (wlr * 8 + g0) * 16);
                float4 u, w;
                asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(rb));
                asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w.x), "=f"(w.y), "=f"(w.z), "=f"(w.w) : "r"(rb + 16));
                a[0][0] += u.x; a[1][0] += u.y; a[0][2] += u.z; a[1][2] += u.w; a[0][1] += w.x; a[1][1] += w.y; a[0][3] += w.z; a[1][3] += w.w;
            }
            const u32 rc = cbuf + (u32)((CL - 1) * KSP * NPM * 512 + (sl * NPM + op) * 512 + (wlr * 16 + g0) * 4);
#pragma unroll
            for (int tt = 0; tt < 2; tt++) {
                float2 u, w;
                asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(u.x), "=f"(u.y) : "r"(rc + tt * 256));
                asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(w.x), "=f"(w.y) : "r"(rc + tt * 256 + 32));
                a[tt][0] += u.x; a[tt][1] += u.y; a[tt][2] += w.x; a[tt][3] += w.y;
            }
        }
#pragma unroll
        for (int tt = 0; tt < 2; tt++) {
            if (tt == 1 && !t1v) break;
            __nv_bfloat162 b0 = __floats2bfloat162_rn(a[tt][0] * oscale, a[tt][1] * oscale), b1 = __floats2bfloat162_rn(a[tt][2] * oscale, a[tt][3] * oscale);
            __nv_bfloat16* op_ = outp + (size_t)(t0 + tt) * N + group * 64 + wlr * 16 + g0;
            asm volatile("st.global.b32 [%0], %1;" :: "l"(op_), "r"(*reinterpret_cast<u32*>(&b0)) : "memory");
            asm volatile("st.global.b32 [%0], %1;" :: "l"(op_ + 8), "r"(*reinterpret_cast<u32*>(&b1)) : "memory");
        }
        return;
    }
    const int e = threadIdx.x;                         // one item (8 rows x 1 token) per thread: NE = 8 * M <= 256 < 512
    if (e >= NE) return;
    const int tok = e >> 3, r8 = e & 7;
    const int wlr = r8 >> 1, h = r8 & 1;
    float s[8];
    {
        const u32 src = rings + (u32)wlr * (NS * CB) + (u32)((wlr & 1) * 16 + (wlr >> 1) * 64) + (u32)(tok * 20 + h * 8) * 4u;
        float4 u, w;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(src));
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w.x), "=f"(w.y), "=f"(w.z), "=f"(w.w) : "r"(src + 16));
        s[0] = 0.f + u.x; s[1] = 0.f + u.y; s[2] = 0.f + u.z; s[3] = 0.f + u.w; s[4] = 0.f + w.x; s[5] = 0.f + w.y; s[6] = 0.f + w.z; s[7] = 0.f + w.w;
#pragma unroll
        for (int k = 1; k < KS; k++) {
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(src + k * 4 * NS * CB));
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w.x), "=f"(w.y), "=f"(w.z), "=f"(w.w) : "r"(src + k * 4 * NS * CB + 16));
            s[0] += u.x; s[1] += u.y; s[2] += u.z; s[3] += u.w; s[4] += w.x; s[5] += w.y; s[6] += w.z; s[7] += w.w;
        }
    }
    if constexpr (PF) {   // PL: folded corrections added after the KS sum
        mbar_wait(smem_u32(&pbar), 0);
        float4 cu, cw;
        const u32 ca = corr + (u32)(tok * 64 + r8 * 8) * 4u;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(cu.x), "=f"(cu.y), "=f"(cu.z), "=f"(cu.w) : "r"(ca));
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(cw.x), "=f"(cw.y), "=f"(cw.z), "=f"(cw.w) : "r"(ca + 16));
        s[0] += cu.x; s[1] += cu.y; s[2] += cu.z; s[3] += cu.w; s[4] += cw.x; s[5] += cw.y; s[6] += cw.z; s[7] += cw.w;
    } else {   // + exception corrections (coarse + fine int32 fixed point)
        mbar_wait(smem_u32(&pbar), 0);
        int4 u, w, ul, wl4;
        const u32 ca = corr + (u32)(tok * 64 + r8 * 8) * 4u;
        asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "r"(ca));
        asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "r"(ca + 16));
        asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(ul.x), "=r"(ul.y), "=r"(ul.z), "=r"(ul.w) : "r"(ca + NTOK * 64 * 4));
        asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(wl4.x), "=r"(wl4.y), "=r"(wl4.z), "=r"(wl4.w) : "r"(ca + NTOK * 64 * 4 + 16));
        const float is = __int_as_float(0x7f000000 - __float_as_int(fxs)), il = is * (1.f / 16777216.f);   // fxs is a power of two
        s[0] = (s[0] + u.x * is) + ul.x * il; s[1] = (s[1] + u.y * is) + ul.y * il; s[2] = (s[2] + u.z * is) + ul.z * il; s[3] = (s[3] + u.w * is) + ul.w * il;
        s[4] = (s[4] + w.x * is) + wl4.x * il; s[5] = (s[5] + w.y * is) + wl4.y * il; s[6] = (s[6] + w.z * is) + wl4.z * il; s[7] = (s[7] + w.w * is) + wl4.w * il;
    }
    if constexpr (CL > 1) {   // reduce-scatter: item e is owned by rank e % CL; the others st.async their partial into it
        const int own = e % CL;
        if (own != crank) {
            const int slot = (crank - own - 1 + CL) % CL;
            u32 dst = cbuf + (slot * NE + e) * 32, rdst, rbar;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(dst), "r"(own));
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(smem_u32(&cbar)), "r"(own));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" :: "r"(rdst), "f"(s[0]), "f"(s[1]), "f"(s[2]), "f"(s[3]), "r"(rbar) : "memory");
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" :: "r"(rdst + 16), "f"(s[4]), "f"(s[5]), "f"(s[6]), "f"(s[7]), "r"(rbar) : "memory");
            return;
        }
        mbar_wait(smem_u32(&cbar), 0);
#pragma unroll
        for (int q = 0; q < CL - 1; q++) {
            const u32 src = cbuf + (u32)(q * NE + e) * 32u;
            float4 u, w;
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(src));
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w.x), "=f"(w.y), "=f"(w.z), "=f"(w.w) : "r"(src + 16));
            s[0] += u.x; s[1] += u.y; s[2] += u.z; s[3] += u.w; s[4] += w.x; s[5] += w.y; s[6] += w.z; s[7] += w.w;
        }
    }
    u32 v[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * q] * oscale, s[2 * q + 1] * oscale);
        v[q] = *reinterpret_cast<u32*>(&b2);
    }
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(outp + (size_t)tok * N + group * 64 + r8 * 8), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
}

template <int NTOK, int CL, int XR, int NCM, int NCMIN, int EPI>
static void launch13y(const torch::Tensor& wp, const torch::Tensor& pl, const torch::Tensor& x, torch::Tensor& out, double oscale, int64_t t0, double fxs) {
    constexpr int XC = 2, D = 2, CB = 4 * 384;
    const int M = x.size(0), Kx = x.size(1), NCT = Kx / 64, N = out.size(1);
    TORCH_CHECK(Kx % 64 == 0 && N % 64 == 0 && M <= NTOK && NCT >= 4 * CL, "wk13y: shape");
    TORCH_CHECK(wp.numel() == (int64_t)(N / 16) * NCT * CB && pl.numel() == (int64_t)(N / 64) * CL * 256, "wk13y: pack / list size");
    TORCH_CHECK(NTOK * 20 * 4 + 96 <= (D + 1) * CB, "wk13y: epilogue tile");
    const int cbsz = EPI == EPI_DQ ? (CL - 1) * ((NTOK / 2 + CL - 1) / CL) * 512 * 3 : (CL - 1) * 8 * M * 32;
    const int smem = 1024 + 4 * XR * XC * NTOK * 128 + 16 * (D + 1) * CB + ((cbsz + 127) & ~127) + 2 * NTOK * 256;
    TORCH_CHECK(smem <= 232448 - 1024, "wk13y: smem ", smem);
    for (int r = 0; r < CL; r++)
        for (int b = 0; b < 4; b++) {   // chunks per (rank, K slice) in [NCMIN, NCM]
            const int k0 = NCT * r / CL, k1 = NCT * (r + 1) / CL;
            const int nc = (k1 - k0) * (b + 1) / 4 - (k1 - k0) * b / 4;
            TORCH_CHECK(nc >= NCMIN && nc <= NCM, "wk13y: NCM / NCMIN");
        }
    CUtensorMap tx;
    make_map3d(&tx, x.data_ptr(), M, Kx, NTOK, XC);
    auto kern = wk13y<NTOK, CL, XR, NCM, NCMIN, EPI>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(N / 64 * CL); lc.blockDim = dim3(4 * 128 + 32 + 128); lc.dynamicSmemBytes = smem; lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    lc.attrs = at; lc.numAttrs = CL > 1 ? 1 : 0;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, (const uint8_t*)wp.data_ptr(), (const uint8_t*)pl.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
        (float)oscale, (u32)t0, M, N, Kx, (float)fxs, tx);
    TORCH_CHECK(err == cudaSuccess, "wk13y launch: ", cudaGetErrorString(err));
}

// The wk13y instances the routes use (variant = Python cfg "v"; NCM / NCMIN = max / min chunks per warp for CL ranks x 4 slices):
//   0: qkv_gate m  9..16  CL 3, XR 4, DQ        1: qkv_gate m 17..32  CL 3, XR 3
//   2: pooler   m  8      CL 2, XR 3            3: pooler   m  9..16  CL 2, XR 3 (wk13z's fallback)
//   4: pooler   m 17..32  CL 2, XR 3, DQ        5: unpooler m  9..32  CL 1, XR 3, PL (NTOK 16 / 32)
void wk13y_gemm(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0, double fxs, int64_t v) {
    const int M = x.size(0);
    TORCH_CHECK(M >= 1 && M <= 32, "wk13y: M");
    switch (v) {
        case 0: TORCH_CHECK(M <= 16, "wk13y v0: M"); launch13y<16, 3, 4, 11, 10, EPI_DQ>(wp, pl, x, out, oscale, t0, fxs); break;
        case 1: TORCH_CHECK(M > 16, "wk13y v1: M"); launch13y<32, 3, 3, 11, 10, EPI_BASE>(wp, pl, x, out, oscale, t0, fxs); break;
        case 2: TORCH_CHECK(M <= 8, "wk13y v2: M"); launch13y<8, 2, 3, 16, 16, EPI_BASE>(wp, pl, x, out, oscale, t0, fxs); break;
        case 3: TORCH_CHECK(M <= 16, "wk13y v3: M"); launch13y<16, 2, 3, 16, 16, EPI_BASE>(wp, pl, x, out, oscale, t0, fxs); break;
        case 4: TORCH_CHECK(M > 16, "wk13y v4: M"); launch13y<32, 2, 3, 16, 16, EPI_DQ>(wp, pl, x, out, oscale, t0, fxs); break;
        case 5: if (M <= 16) launch13y<16, 1, 3, 16, 16, EPI_PL>(wp, pl, x, out, oscale, t0, fxs);
                else launch13y<32, 1, 3, 16, 16, EPI_PL>(wp, pl, x, out, oscale, t0, fxs); break;
        case 10: TORCH_CHECK(M <= 16, "wk13y v10: M"); launch13y<16, 3, 4, 11, 10, EPI_BASE>(wp, pl, x, out, oscale, t0, fxs); break;
        case 11: TORCH_CHECK(M <= 16, "wk13y v11: M"); launch13y<16, 3, 4, 11, 10, EPI_PL>(wp, pl, x, out, oscale, t0, fxs); break;
        case 12: TORCH_CHECK(M <= 16, "wk13y v12: M"); launch13y<16, 3, 3, 11, 10, EPI_DQ>(wp, pl, x, out, oscale, t0, fxs); break;
        case 13: TORCH_CHECK(M <= 32, "wk13y v13: M"); launch13y<32, 3, 3, 11, 10, EPI_PL>(wp, pl, x, out, oscale, t0, fxs); break;
        case 14: TORCH_CHECK(M <= 32, "wk13y v14: M"); launch13y<32, 3, 2, 11, 10, EPI_BASE>(wp, pl, x, out, oscale, t0, fxs); break;
        case 16: TORCH_CHECK(M <= 8, "wk13y v16: M"); launch13y<8, 2, 3, 16, 16, EPI_PL>(wp, pl, x, out, oscale, t0, fxs); break;
        case 17: TORCH_CHECK(M <= 8, "wk13y v17: M"); launch13y<8, 2, 3, 16, 16, EPI_DQ>(wp, pl, x, out, oscale, t0, fxs); break;
        case 18: TORCH_CHECK(M <= 16, "wk13y v18: M"); launch13y<16, 2, 3, 16, 16, EPI_DQ>(wp, pl, x, out, oscale, t0, fxs); break;
        case 19: TORCH_CHECK(M <= 16, "wk13y v19: M"); launch13y<16, 2, 3, 16, 16, EPI_PL>(wp, pl, x, out, oscale, t0, fxs); break;
        case 20: TORCH_CHECK(M <= 32, "wk13y v20: M"); launch13y<32, 2, 3, 16, 16, EPI_PL>(wp, pl, x, out, oscale, t0, fxs); break;
        case 21: TORCH_CHECK(M <= 32, "wk13y v21: M"); launch13y<32, 2, 3, 16, 16, EPI_BASE>(wp, pl, x, out, oscale, t0, fxs); break;
        case 22: TORCH_CHECK(M <= 32, "wk13y v22: M"); launch13y<32, 2, 2, 16, 16, EPI_DQ>(wp, pl, x, out, oscale, t0, fxs); break;
        case 23: if (M <= 16) launch13y<16, 1, 3, 16, 16, EPI_BASE>(wp, pl, x, out, oscale, t0, fxs);
                else launch13y<32, 1, 3, 16, 16, EPI_BASE>(wp, pl, x, out, oscale, t0, fxs); break;
        case 24: if (M <= 16) launch13y<16, 1, 4, 16, 16, EPI_PL>(wp, pl, x, out, oscale, t0, fxs);
                else launch13y<32, 1, 4, 16, 16, EPI_PL>(wp, pl, x, out, oscale, t0, fxs); break;
        case 25: if (M <= 16) launch13y<16, 1, 2, 16, 16, EPI_PL>(wp, pl, x, out, oscale, t0, fxs);
                else launch13y<32, 1, 2, 16, 16, EPI_PL>(wp, pl, x, out, oscale, t0, fxs); break;
        default: TORCH_CHECK(false, "wk13y: no variant ", v);
    }
}
// ---- wk13z (s57): wk13y without the cluster exchange. CTA = RB = 16 * RG rows x FULL K (no K ranks); the 16 streaming warps are
// RG row groups x KS = 16 / RG K slices (warp = ks * RG + wl), each a private D+1-slot cp.async ring decoded to register A fragments
// (per-warp mma.sync m16n8k16, B by ldmatrix.x4 from the swizzled x box, as s55 w13M). x: one producer thread, per K slice an
// XR-slot ring of XC-chunk 3D TMA boxes. 4 patch helpers, helper h serves slices h, h + 4, ... (box by box, interleaved).
// Epilogue: KS partials summed in smem (fp32, fixed order) + corrections (folded by the helpers into one fp32 tile while the
// stream runs = s56 PL order: added after the KS sum), one bf16 rounding, 16-byte stores. NC = chunks per warp = NCT / KS.
template <int NTOK, int RG, int XC, int XR, int NC>
__global__ void __launch_bounds__(4 * 128 + 32 + 128, 1)
wk13z(const uint8_t* __restrict__ wp, const uint8_t* __restrict__ pl, __nv_bfloat16* __restrict__ outp,
      float oscale, u32 T0, int M, int N, int Kx, float fxs, const __grid_constant__ CUtensorMap tx) {
    constexpr int lt = PK_LT;
    constexpr int D = 2, KS = 16 / RG, RB = 16 * RG, KC = 4;
    constexpr int CB = KC * 384, PPL = CB / 16 / 32;
    constexpr int NS = D + 1;
    constexpr int XSL = XC * NTOK * 128;
    constexpr int NST = (NC + XC - 1) / XC;   // x boxes per slice
    constexpr int HS = KS / 4;                // slices per helper
    static_assert(KS % 4 == 0 && NC >= D && NC % XC == 0, "wk13z: geometry");
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
    __shared__ uint64_t xfull[KS][XR], xempty[KS][XR];
    __shared__ uint64_t pbar;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int group = blockIdx.x;                      // RB-row block
    const u32 xs = smem_u32(smem);                     // [KS][XR][XSL]
    const u32 rings = xs + KS * XR * XSL;              // [16 warps][NS][CB]
    const u32 corr = rings + 16 * NS * CB;             // [2][NTOK tok][RB rows] int32 -> folded fp32 [NTOK][RB]
    if (warp < 16) {   // early start: the W prologue goes out before the barrier init
        const int ks = warp / RG, wl = warp % RG;
        const int c0 = ks * NC;
        const u32 ring = rings + warp * (NS * CB);
        const int rg_ = group * RG + wl, NRG_ = N >> 4, tm_ = (1 << lt) - 1;
#pragma unroll
        for (int c = 0; c < D; c++) {
            const int ca = c0 + c;
            const uint8_t* wsrc = wp + ((size_t)((((ca >> lt) * NRG_ + rg_) << lt) | (ca & tm_))) * CB;
#pragma unroll
            for (int p = 0; p < PPL; p++) cp16(ring + c * CB + (p * 32 + lane) * 16, wsrc + (p * 32 + lane) * 16);
            cp_commit();
        }
    }
    if (threadIdx.x == 512) {   // the x producer thread inits, then issues x round 0 before __syncthreads
        for (int b = 0; b < KS; b++)
            for (int r = 0; r < XR; r++) { mbar_init(smem_u32(&xfull[b][r]), 1); mbar_init(smem_u32(&xempty[b][r]), RG + 1); }
        mbar_init(smem_u32(&pbar), 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int b = 0; b < KS; b++) {
            mbar_expect_tx(smem_u32(&xfull[b][0]), XSL);
            tma3d(xs + b * XR * XSL, &tx, b * NC, smem_u32(&xfull[b][0]));
        }
    }
    __syncthreads();
    if (warp == 16) {   // x producer
        if (lane == 0) {
#pragma unroll 1
            for (int j = 1; j < NST; j++) {
                const int r = j % XR;
#pragma unroll
                for (int b = 0; b < KS; b++) {
                    if (j >= XR) mbar_wait(smem_u32(&xempty[b][r]), ((j / XR) - 1) & 1);
                    mbar_expect_tx(smem_u32(&xfull[b][r]), XSL);
                    tma3d(xs + (b * XR + r) * XSL, &tx, b * NC + j * XC, smem_u32(&xfull[b][r]));
                }
            }
        }
        return;
    }
    if (warp >= 17) {   // patch helper h = warp - 17: slices h + 4 i
        const int h = warp - 17;
        // exception list: [CTA][slice][64 u32]: [0] = n, [1 + i] = k | row << 16 (i < 31), [32 + i] = v; sorted by k
        u32 w0[HS], w1[HS], An[HS];
        int n[HS], p[HS];
#pragma unroll
        for (int i = 0; i < HS; i++) {
            const u32* blk = reinterpret_cast<const u32*>(pl) + ((size_t)blockIdx.x * KS + h + 4 * i) * 64;
            w0[i] = __ldg(blk + lane); w1[i] = __ldg(blk + 32 + lane);
        }
        for (int i = h * 32 + lane; i < 2 * NTOK * RB; i += 128) asm volatile("st.shared.u32 [%0], %1;" :: "r"(corr + i * 4), "r"(0u) : "memory");
        asm volatile("bar.sync 2, 128;" ::: "memory");   // corr zeroed by all helpers
#pragma unroll
        for (int i = 0; i < HS; i++) { n[i] = __shfl_sync(0xffffffffu, (int)w0[i], 0); p[i] = 0; An[i] = __shfl_sync(0xffffffffu, w0[i], 1); }
        const u32 Bb = T0 & 0xFFu;
        const float fxi = 1.f / fxs, fxl = fxs * 16777216.f;
#pragma unroll 1
        for (int j = 0; j < NST; j++) {
            const int r = j % XR;
#pragma unroll
            for (int i = 0; i < HS; i++) {
                const int b = h + 4 * i, cb0 = b * NC;
                mbar_wait(smem_u32(&xfull[b][r]), (j / XR) & 1);
                const u32 sl = xs + (b * XR + r) * XSL;
                while (p[i] < n[i] && ((int)((An[i] & 0xFFFFu) >> 6) - cb0) / XC == j) {
                    const u32 V = __shfl_sync(0xffffffffu, w1[i], p[i]);
                    if (lane < M) {
                        const int k = (int)(An[i] & 0xFFFFu), row = (int)(An[i] >> 16);
                        const int lc = (k >> 6) - cb0 - j * XC, kc = k & 63;
                        const int rr = lc * NTOK + lane;
                        u32 hv; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(hv) : "r"(sl + rr * 128 + ((((kc >> 3) ^ (rr & 7)) << 4)) + (kc & 7) * 2));
                        const float xv = __uint_as_float(hv << 16);
                        const float e = __uint_as_float(V << 16), d = __uint_as_float((((V >> 15) << 15) | (Bb << 8)) << 16);
                        const float c1 = e * xv, c2 = -d * xv;
                        const float q1 = rintf(c1 * fxs), q2 = rintf(c2 * fxs);
                        const float l1 = rintf(fmaf(-q1, fxi, c1) * fxl), l2 = rintf(fmaf(-q2, fxi, c2) * fxl);
                        asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(corr + (lane * RB + row) * 4), "r"((u32)((int)q1 + (int)q2)) : "memory");
                        asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(corr + (NTOK * RB + lane * RB + row) * 4), "r"((u32)((int)l1 + (int)l2)) : "memory");
                    }
                    p[i]++;
                    An[i] = __shfl_sync(0xffffffffu, w0[i], (p[i] + 1) & 31);
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(smem_u32(&xempty[b][r]));
            }
        }
        // all helpers done -> fold coarse + fine into one fp32 correction tile [NTOK][RB] (in place, first half)
        asm volatile("bar.sync 2, 128;" ::: "memory");
        {
            const float is = __int_as_float(0x7f000000 - __float_as_int(fxs)), il = is * (1.f / 16777216.f);
            constexpr int NI = (NTOK * RB / 4 + 127) / 128;
            int4 cu[NI], cv[NI];
#pragma unroll
            for (int it = 0; it < NI; it++) {
                const int q = it * 128 + h * 32 + lane;
                if (q < NTOK * RB / 4) {
                    const u32 a = corr + (u32)(q * 16);
                    asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(cu[it].x), "=r"(cu[it].y), "=r"(cu[it].z), "=r"(cu[it].w) : "r"(a));
                    asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(cv[it].x), "=r"(cv[it].y), "=r"(cv[it].z), "=r"(cv[it].w) : "r"(a + NTOK * RB * 4));
                }
            }
            asm volatile("bar.sync 2, 128;" ::: "memory");
#pragma unroll
            for (int it = 0; it < NI; it++) {
                const int q = it * 128 + h * 32 + lane;
                if (q < NTOK * RB / 4) {
                    const u32 a = corr + (u32)(q * 16);
                    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"((float)cu[it].x * is + (float)cv[it].x * il), "f"((float)cu[it].y * is + (float)cv[it].y * il),
                                 "f"((float)cu[it].z * is + (float)cv[it].z * il), "f"((float)cu[it].w * is + (float)cv[it].w * il) : "memory");
                }
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&pbar));
        return;
    }
    const int ks = __shfl_sync(0xffffffffu, warp / RG, 0), wl = warp % RG;
    const int c0 = ks * NC;
    const u32 ring = rings + warp * (NS * CB);
    const uint8_t* wsl = wp + lane * 16;
    const int rg_ = group * RG + wl, NRG_ = N >> 4, tm_ = (1 << lt) - 1;
    asm volatile("" : "+l"(wsl));
    asm volatile("" : "+r"(T0));
    const u32 rl = ring + lane * 16;
    float acc[NTOK / 2];
#pragma unroll
    for (int q = 0; q < NTOK / 2; q++) acc[q] = 0.f;
    uint4 a0[KC], a1[KC];
    auto load_dec = [&](int c, uint4 (&dst)[KC]) {
        cp_wait<D - 1>();
        __syncwarp();
        const u32 slot = ring + (c % NS) * CB;
        if (c + D < NC) {
            const int ca = c0 + c + D; const uint8_t* src = wsl + (size_t)((((ca >> lt) * NRG_ + rg_) << lt) | (ca & tm_)) * CB;
            const u32 nslot = rl + ((c + D) % NS) * CB;
#pragma unroll
            for (int p = 0; p < PPL; p++) cp16(nslot + p * 512, src + p * 512);
        }
        cp_commit();
        { const uint4 q0 = lds128(slot + lane * 48), q1 = lds128(slot + lane * 48 + 16), q2 = lds128(slot + lane * 48 + 32); dst[0] = dec8(make_uint2(q0.x, q0.y), q2.x, T0); dst[1] = dec8(make_uint2(q0.z, q0.w), q2.y, T0); dst[2] = dec8(make_uint2(q1.x, q1.y), q2.z, T0); dst[3] = dec8(make_uint2(q1.z, q1.w), q2.w, T0); }
    };
    const int lr7 = lane & 7, lq = lane >> 3;
    const u32 xw = xs + ks * XR * XSL + lr7 * 128;
    auto step = [&](int c, uint4 (&cur)[KC], uint4 (&nxt)[KC]) {
        const int j = c / XC, cc = c - j * XC, xr = j % XR;
        if (cc == 0) mbar_wait(smem_u32(&xfull[ks][xr]), (j / XR) & 1);
        const u32 xb = xw + xr * XSL + cc * (NTOK * 128);
#pragma unroll
        for (int jn = 0; jn < NTOK / 8; jn++)
#pragma unroll
            for (int kp = 0; kp < 2; kp++) {
                u32 b[4];
                ldsm_x4(b, xb + jn * 1024 + ((((kp << 2) | lq) ^ lr7) << 4));
                mma16816(acc + 4 * jn, cur[2 * kp], b[0], b[1]);
                mma16816(acc + 4 * jn, cur[2 * kp + 1], b[2], b[3]);
            }
        if (cc == XC - 1) { __syncwarp(); if (lane == 0) mbar_arrive(smem_u32(&xempty[ks][xr])); }
        if (c + 1 < NC) load_dec(c + 1, nxt);
    };
    load_dec(0, a0);
#pragma unroll
    for (int c = 0; c < NC; c += 2) {
        step(c, a0, a1);
        if (c + 1 < NC) step(c + 1, a1, a0);
    }
    cp_wait<0>();
    __syncwarp();
    {   // per-warp fp32 tile [NTOK tok][16 rows] (row stride 20 floats + per-warp skew) in the warp's own ring
        const u32 tl = ring + ((wl & 1) * 16 + ((wl >> 1) & 1) * 64);
        const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
        for (int j = 0; j < NTOK / 8; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int rl_ = g + (q >> 1) * 8, tok = 8 * j + 2 * t4 + (q & 1);
                asm volatile("st.shared.f32 [%0], %1;" :: "r"(tl + (u32)(tok * 20 + rl_) * 4u), "f"(acc[4 * j + q]) : "memory");
            }
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
    constexpr int IPT = RB / 8;                        // 8-row items per token
    const int NE = IPT * M;
    const int e = threadIdx.x;
    if (e >= NE) return;
    const int tok = e / IPT, r8 = e % IPT;
    const int wlr = r8 >> 1, hh = r8 & 1;
    float s[8];
    {
        const u32 src = rings + (u32)wlr * (NS * CB) + (u32)((wlr & 1) * 16 + ((wlr >> 1) & 1) * 64) + (u32)(tok * 20 + hh * 8) * 4u;
        float4 u, w;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(src));
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w.x), "=f"(w.y), "=f"(w.z), "=f"(w.w) : "r"(src + 16));
        s[0] = 0.f + u.x; s[1] = 0.f + u.y; s[2] = 0.f + u.z; s[3] = 0.f + u.w; s[4] = 0.f + w.x; s[5] = 0.f + w.y; s[6] = 0.f + w.z; s[7] = 0.f + w.w;
#pragma unroll
        for (int k = 1; k < KS; k++) {
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(src + k * RG * NS * CB));
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w.x), "=f"(w.y), "=f"(w.z), "=f"(w.w) : "r"(src + k * RG * NS * CB + 16));
            s[0] += u.x; s[1] += u.y; s[2] += u.z; s[3] += u.w; s[4] += w.x; s[5] += w.y; s[6] += w.z; s[7] += w.w;
        }
    }
    {   // + folded corrections
        mbar_wait(smem_u32(&pbar), 0);
        float4 u, w;
        const u32 ca = corr + (u32)(tok * RB + r8 * 8) * 4u;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(ca));
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w.x), "=f"(w.y), "=f"(w.z), "=f"(w.w) : "r"(ca + 16));
        s[0] += u.x; s[1] += u.y; s[2] += u.z; s[3] += u.w; s[4] += w.x; s[5] += w.y; s[6] += w.z; s[7] += w.w;
    }
    u32 v[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * q] * oscale, s[2 * q + 1] * oscale);
        v[q] = *reinterpret_cast<u32*>(&b2);
    }
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(outp + (size_t)tok * N + group * RB + r8 * 8), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
}

template <int NTOK, int RG, int XC, int XR, int NC>
static void launch13z(const torch::Tensor& wp, const torch::Tensor& pl, const torch::Tensor& x, torch::Tensor& out, double oscale, int64_t t0, int N, double fxs) {
    constexpr int D = 2, CB = 4 * 384, KS = 16 / RG, RB = 16 * RG;
    const int M = x.size(0), Kx = x.size(1), NCT = Kx / 64;
    TORCH_CHECK(Kx % 64 == 0 && N % RB == 0 && M <= NTOK && NCT == KS * NC, "wk13z: shape");
    TORCH_CHECK(wp.numel() == (int64_t)(N / 16) * NCT * CB && pl.numel() == (int64_t)(N / RB) * KS * 64, "wk13z: pack / list size");
    const int smem = 1024 + KS * XR * XC * NTOK * 128 + 16 * (D + 1) * CB + 2 * NTOK * RB * 4;
    TORCH_CHECK(smem <= 232448 - 1024, "wk13z: smem ", smem);
    CUtensorMap tx;
    make_map3d(&tx, x.data_ptr(), M, Kx, NTOK, XC);
    auto kern = wk13z<NTOK, RG, XC, XR, NC>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    kern<<<N / RB, 4 * 128 + 32 + 128, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)wp.data_ptr(), (const uint8_t*)pl.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), (float)oscale, (u32)t0, M, N, Kx, (float)fxs, tx);
    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "wk13z launch: ", cudaGetErrorString(err));
}

// pooler m 9..16: RG 2 (32-row CTAs, 128 CTAs), XC 2, XR 3, NC = 128 / 8 = 16 chunks per warp
void wk13z_gemm(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0, double fxs, int64_t zv) {
    const int M = x.size(0), N = out.size(1), NCT = x.size(1) / 64;
    TORCH_CHECK(M >= 1 && M <= 16 && NCT == 128, "wk13z: M / K");
    if (zv == 0) launch13z<16, 2, 2, 3, 16>(wp, pl, x, out, oscale, t0, N, fxs);
    else if (zv == 1) { TORCH_CHECK(M <= 8, "wk13z zv1: M"); launch13z<8, 2, 2, 3, 16>(wp, pl, x, out, oscale, t0, N, fxs); }
    else if (zv == 2) launch13z<16, 2, 2, 4, 16>(wp, pl, x, out, oscale, t0, N, fxs);
    else TORCH_CHECK(false, "wk13z: zv");
}

"""
_PACK12_CPP = """void wx_gemm(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0, torch::Tensor ws, torch::Tensor cnt);
void wk11hl_gemm(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0);
void wk13y_gemm(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0, double fxs, int64_t v);
void wk13z_gemm(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0, double fxs, int64_t zv);"""

# ---- skc: FP32 split-K wgmma GEMM for m 64..256 --------------------------------------------------------------------
_SKC_CUDA = _CU_HEAD + r"""

namespace skc_ns {

""" + _wg(False, 64, 128, 144) + r"""
// skc: FP32 split-K GEMM, m 64..256 (o / unpooler m 64..128 and m 217..256, qkv m 129..256, pooler m 129..256 (SG 1, BM 64: full K, no exchange)). CTA = producer warpgroup (W: one 1D bulk copy of a pre-swizzled BN x 64 block;
// x: 2D TMA box of BM rows) + NC consumer warpgroups (wgmma m64 nBN k16, FP32 accumulators in registers).
// Tile BM x BN (NS 0: one consumer WG, BM = 64; NS 1: two WGs split the rows, BM = 128); the SG K splits of a tile are
// SG CTAs (all co-resident, checked at launch). Exchange in FP32 through ws (fragment order, coalesced float4):
//   ASYM (SG = 2): split 1 pushes its whole partial (K share 1 - FR/256), split 0 waits on a ticket, adds, stores all.
//   SKW (SG = 2, !ASYM, FR = D > 0, "skewed halves", s50): split sg owns column half sg. Each split runs KB/2 - D outer
//   k-blocks (split 0 from the start, split 1 from the end) over all columns, pushes the partner's half, then runs the 2D
//   middle k-blocks on its own half only (the push is off the critical path).
// Tickets are reset by their reader, so they are zero between calls. One bf16 rounding per output, staged through smem
// (padded rows) and stored as coalesced 16-byte rows. The last M tile's x box is shifted to end at row M-1 (TMA
// out-of-bounds rows are slow); rows owned by the previous tile are computed again but not stored.
// Lean loops: barrier and descriptor addresses advance by adds from an opaque smem base (smem addresses < 2^18, so
// (a + o) >> 4 == (a >> 4) + (o >> 4)); no per-iteration address rebuild.
template <int BN, int NS, int SG, bool ASYM, int ST, int FR, int NG>
__global__ void __launch_bounds__(NS == 0 ? 256 : 384, 1)
skc(const uint8_t* __restrict__ wp, __nv_bfloat16* __restrict__ out, int M, int N, int KB, int MTL,
    float* __restrict__ ws, int* __restrict__ cnt, const __grid_constant__ CUtensorMap tx) {   // tensor map last
    static_assert(!ASYM || SG == 2, "skc: asym needs SG 2");
    static_assert(SG == 1 || ASYM || FR > 0, "skc: SG 2 is asym or skewed halves");
    constexpr int BM = NS == 1 ? 128 : 64;
    constexpr int NC = NS == 0 ? 1 : 2;          // consumer warpgroups
    constexpr int NTH = 128 * NC;
    constexpr int WST = BN * 128, XST = BM * 128, SST = WST + XST;
    constexpr int NACC = BN / 2, JO = BN / 8;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
    u64* full = reinterpret_cast<u64*>(smem);
    u64* empty = full + 16;
    const u32 ring = smem_u32(smem) + 1024;
    const int sg = blockIdx.x % SG, mt = blockIdx.x / SG, nt = blockIdx.y;   // grid (MTL * SG, N / BN)
    const int tile = nt * MTL + mt;
    const int mb = (M >= BM && mt * BM + BM > M) ? M - BM : mt * BM;   // x row base of this tile (last tile shifted in bounds)
    const int mlo = mt * BM;                                           // first row this tile stores
    constexpr bool SKW = !ASYM && SG == 2 && FR > 0;   // skewed halves (s50): D = FR
    constexpr int D = SKW ? FR : 0;
    const int KO = (KB * FR) >> 8;
    const int kb0 = ASYM ? (sg ? KO : 0) : (KB * sg) / SG, kb1 = ASYM ? (sg ? KB : KO) : (KB * (sg + 1)) / SG;
    const int NF = (KB >> 1) - D;                 // SKW: full stages (both halves) before the owned-only ones
    const int nk = SKW ? (KB >> 1) + D : kb1 - kb0;
    if (nk < ST) __builtin_unreachable();
    auto kbof = [&](int i) { return SKW ? ((sg && i < NF) ? i + (KB >> 1) + D : i) : kb0 + i; };
    const int wg = __shfl_sync(0xffffffffu, threadIdx.x / 128, 0);
    const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
    const int lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < ST; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], NC); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
        for (int i = 0; i < ST; i++) {
            const u32 st = ring + i * SST;
            const int kb = kbof(i);
            const uint8_t* wsrc = wp + (((size_t)(nt / NG) * KB + kb) * NG + nt % NG) * WST;
            if constexpr (SKW) {   // owned half first in the slot (registers acc[0 .. NACC/2) = owned columns)
                mbar_expect_tx(&full[i], i < NF ? SST : SST - WST / 2);
                bulk(st, wsrc + sg * (WST / 2), WST / 2, smem_u32(&full[i]));
                if (i < NF) bulk(st + WST / 2, wsrc + (1 - sg) * (WST / 2), WST / 2, smem_u32(&full[i]));
            } else {
                mbar_expect_tx(&full[i], SST);
                bulk(st, wsrc, WST, smem_u32(&full[i]));
            }
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                         :: "r"(st + WST), "l"(&tx), "r"(kb * 64), "r"(mb), "r"(smem_u32(&full[i])) : "memory");
        }
    }
    __syncthreads();
    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
        if (warp == 0 && lane == 0) {   // producer: stages ST.. (full[s] at sb + 8 s, empty[s] at sb + 128 + 8 s)
            constexpr int i0 = ST;
            u32 sb = smem_u32(smem); asm volatile("" : "+r"(sb));
            u32 fb = sb, st = sb + 1024, ph = 1u;
            const uint8_t* src = wp + (((size_t)(nt / NG) * KB + kb0 + i0) * NG + nt % NG) * WST;
            const size_t kst = (size_t)NG * WST;
            int kx = (kb0 + i0) * 64;
            for (int i = i0; i < nk; i++) {
                mbar_wait(fb + 128, ph ^ 1);
                if constexpr (SKW) {
                    const int kb = kbof(i);
                    const uint8_t* wsrc = wp + (((size_t)(nt / NG) * KB + kb) * NG + nt % NG) * WST;
                    kx = kb * 64;
                    const u32 tx_ = i < NF ? SST : SST - WST / 2;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(tx_) : "memory");
                    bulk(st, wsrc + sg * (WST / 2), WST / 2, fb);
                    if (i < NF) bulk(st + WST / 2, wsrc + (1 - sg) * (WST / 2), WST / 2, fb);
                } else {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "n"(SST) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(st), "l"(src), "n"(WST), "r"(fb) : "memory");
                }
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(st + WST), "l"(&tx), "r"(kx), "r"(mb), "r"(fb) : "memory");
                src += kst; kx += 64; fb += 8; st += SST;
                if (fb == sb + 8 * ST) { fb = sb; st = sb + 1024; ph ^= 1; }
            }
        }
        if constexpr (SKW) {   // helper: release the pushed half once every consumer thread has stored it
            if (warp == 1) {
                asm volatile("bar.sync 4, %0;" :: "n"(NTH + 32) : "memory");
                if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cnt + tile * 2 + (1 - sg)) : "memory");
            }
        }
        __syncwarp();
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
        const int cw = wg - 1;
        const int wl = warp & 3;
        float acc[NACC];
        if constexpr (SKW) {
            u32 sb = smem_u32(smem); asm volatile("" : "+r"(sb));
            const u32 dlo0 = ((sb + 1024) >> 4) | (1u << 16);
            constexpr u32 DHI = (u32)((1024 >> 4) | (1 << 30));
            const u32 xoff = (u32)((WST + (NS == 1 ? cw : 0) * 64 * 128) >> 4);
            u32 dlo = dlo0, fb = sb, eb = sb + 128 - 8, ph = 0;
            int i = 0;
            for (; i < NF; i++) {
                mbar_wait(fb, ph);
                wg_fence();
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    const u64 da = ((u64)DHI << 32) | (u64)(dlo + xoff + kk * 2), db = ((u64)DHI << 32) | (u64)(dlo + kk * 2);
                    Wg<BN>::mma(acc, da, db, (i == 0 && kk == 0) ? 0 : 1);
                }
                wg_commit();
                wg_wait<1>();
                if (i > 0 && i <= nk - ST && threadIdx.x % 128 == 0) mbar_arrive(eb);
                eb = fb + 128;
                fb += 8; dlo += SST >> 4;
                if (fb == sb + 8 * ST) { fb = sb; dlo = dlo0; ph ^= 1; }
            }
            wg_wait<0>();
            {   // push the other half (registers acc[NACC/2 ..]) to its owner's slot; the helper warp releases the ticket
                float4* wsf = reinterpret_cast<float4*>(ws);
                const int tid = threadIdx.x - 128;
#pragma unroll
                for (int h = 0; h < JO / 2; h++)
                    __stcg(wsf + (((size_t)tile * 2 + (1 - sg)) * (JO / 2) + h) * NTH + tid,
                           make_float4(acc[NACC / 2 + 4 * h], acc[NACC / 2 + 4 * h + 1], acc[NACC / 2 + 4 * h + 2], acc[NACC / 2 + 4 * h + 3]));
                asm volatile("bar.arrive 4, %0;" :: "n"(NTH + 32) : "memory");
            }
            for (; i < nk; i++) {
                mbar_wait(fb, ph);
                wg_fence();
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    const u64 da = ((u64)DHI << 32) | (u64)(dlo + xoff + kk * 2), db = ((u64)DHI << 32) | (u64)(dlo + kk * 2);
                    Wg<BN / 2>::mma(acc, da, db, 1);
                }
                wg_commit();
                wg_wait<1>();
                if (i > 0 && i <= nk - ST && threadIdx.x % 128 == 0) mbar_arrive(eb);
                eb = fb + 128;
                fb += 8; dlo += SST >> 4;
                if (fb == sb + 8 * ST) { fb = sb; dlo = dlo0; ph ^= 1; }
            }
        } else {
            u32 sb = smem_u32(smem); asm volatile("" : "+r"(sb));
            const u32 dlo0 = ((sb + 1024) >> 4) | (1u << 16);
            constexpr u32 DHI = (u32)((1024 >> 4) | (1 << 30));
            const u32 xoff = (u32)((WST + (NS == 1 ? cw : 0) * 64 * 128) >> 4);
            u32 dlo = dlo0, fb = sb, eb = sb + 128 - 8, ph = 0;
            for (int i = 0; i < nk; i++) {
                mbar_wait(fb, ph);
                wg_fence();
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    const u64 da = ((u64)DHI << 32) | (u64)(dlo + xoff + kk * 2), db = ((u64)DHI << 32) | (u64)(dlo + kk * 2);
                    Wg<BN>::mma(acc, da, db, (i == 0 && kk == 0) ? 0 : 1);
                }
                wg_commit();
                wg_wait<1>();
                if (i > 0 && i <= nk - ST && threadIdx.x % 128 == 0) mbar_arrive(eb);
                eb = fb + 128;
                fb += 8; dlo += SST >> 4;
                if (fb == sb + 8 * ST) { fb = sb; dlo = dlo0; ph ^= 1; }
            }
        }
        wg_wait<0>();
        // fragment jl (8-col group) of the tile; every split has the same fragment layout, so thread tid's registers line up
        // with thread tid of the partner: partials move as [jl][tid] float4 (coalesced).
        const int tid = threadIdx.x - 128;
        float4 own[JO];
#pragma unroll
        for (int jl = 0; jl < JO; jl++) own[jl] = make_float4(acc[4 * jl], acc[4 * jl + 1], acc[4 * jl + 2], acc[4 * jl + 3]);
        if constexpr (ASYM) {
            float4* wsf = reinterpret_cast<float4*>(ws);
            if (sg == 1) {
#pragma unroll
                for (int jl = 0; jl < JO; jl++) __stcg(wsf + ((size_t)tile * JO + jl) * NTH + tid, own[jl]);
                asm volatile("bar.sync 1, %0;" :: "n"(NTH) : "memory");
                if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cnt + tile * 2) : "memory");
            } else {
                if (tid == 0) {
                    int v;
                    while (true) { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt + tile * 2) : "memory"); if (v == 1) break; }
                    cnt[tile * 2] = 0;
                }
                asm volatile("bar.sync 1, %0;" :: "n"(NTH) : "memory");
#pragma unroll
                for (int jl = 0; jl < JO; jl++) {
                    const float4 x = __ldcg(wsf + ((size_t)tile * JO + jl) * NTH + tid);
                    float4 a = own[jl];
                    a.x += x.x; a.y += x.y; a.z += x.z; a.w += x.w;
                    own[jl] = a;
                }
            }
        } else if constexpr (SKW) {   // owner: partner's pushed half (complete long ago) + own half (FP32, commutative)
            float4* wsf = reinterpret_cast<float4*>(ws);
            if (tid == 0) {
                int v;
                while (true) { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt + tile * 2 + sg) : "memory"); if (v == 1) break; }
                cnt[tile * 2 + sg] = 0;
            }
            asm volatile("bar.sync 1, %0;" :: "n"(NTH) : "memory");
#pragma unroll
            for (int h = 0; h < JO / 2; h++) {
                const float4 x = __ldcg(wsf + (((size_t)tile * 2 + sg) * (JO / 2) + h) * NTH + tid);
                float4 a = own[h];
                a.x += x.x; a.y += x.y; a.z += x.z; a.w += x.w;
                own[h] = a;
            }
        }
        if (!(ASYM && sg == 1)) {   // store the owned piece: bf16 -> padded smem rows (reusing the ring) -> 16-byte row stores
            const int g = lane >> 2, t4 = lane & 3;
            constexpr int SGS = ASYM ? 1 : SG, JP = JO / SGS;
            constexpr int RS = JP * 16 + 16, CPR = JP;   // owned piece: JP 8-col groups = JP 16-byte chunks per row
            const int sgs = ASYM ? 0 : sg;
            const u32 T = smem_u32(smem) + 1024 + (NS == 1 ? cw * 64 * RS : 0);
            const int rl = wl * 16 + g;
            if constexpr (NS == 1 && SG == 1) asm volatile("bar.sync 1, %0;" :: "n"(NTH) : "memory");   // both WGs done with the ring
#pragma unroll
            for (int jp = 0; jp < JP; jp++) {
                const float4 v = own[jp];
                asm volatile("st.shared.b32 [%0], %1;" :: "r"(T + rl * RS + (8 * jp + 2 * t4) * 2), "r"(pack_bf16(v.x, v.y)) : "memory");
                asm volatile("st.shared.b32 [%0], %1;" :: "r"(T + (rl + 8) * RS + (8 * jp + 2 * t4) * 2), "r"(pack_bf16(v.z, v.w)) : "memory");
            }
            asm volatile("bar.sync %0, 128;" :: "r"(2 + cw) : "memory");
            const int tw = threadIdx.x & 127;
#pragma unroll
            for (int e0 = 0; e0 < 64 * CPR; e0 += 128) {
                const int e = e0 + tw;
                if (64 * CPR % 128 == 0 || e < 64 * CPR) {
                    const int r = e / CPR, c = e % CPR;
                    const int row = mb + (NS == 1 ? cw * 64 : 0) + r;
                    uint4 q;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "r"(T + r * RS + 16 * c));
                    if (row >= mlo && row < M) asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(out + (size_t)row * N + nt * BN + sgs * JP * 8 + 8 * c), "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w) : "memory");
                }
            }
        }
    }
}

template <int BN, int NS, int SG, bool ASYM, int ST, int FR, int NG>
static void launch(const torch::Tensor& w, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws, torch::Tensor& cnt) {
    constexpr int BM = NS == 1 ? 128 : 64;
    TORCH_CHECK(!ASYM || (FR > 0 && FR < 256), "skc: asym FR");
    const int M = x.size(0), K = x.size(1), N = out.size(1);
    TORCH_CHECK(N % BN == 0 && K % 64 == 0 && ST <= 16 && x.is_contiguous(), "skc: shape");
    const int KB = K / 64;
    const int MTL = (M + BM - 1) / BM;
    const int G = (N / BN) * MTL * SG;
    const int smem = 2048 + ST * (BN * 128 + BM * 128);
    TORCH_CHECK(smem <= 232448, "skc: smem ", smem);
    TORCH_CHECK((N / BN) % NG == 0, "skc: NG");
    for (int s = 0; s < SG; s++) {   // every split has >= ST k-blocks
        const int KO = (KB * FR) >> 8;
        const int kb0 = ASYM ? (s ? KO : 0) : (KB * s) / SG, kb1 = ASYM ? (s ? KB : KO) : (KB * (s + 1)) / SG;
        TORCH_CHECK(kb1 - kb0 >= ST, "skc: nk < ST");
    }
    auto kern = skc<BN, NS, SG, ASYM, ST, FR, NG>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(MTL * SG, N / BN); cfg.blockDim = dim3(NS == 0 ? 256 : 384); cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    int ncl = 0; cudaOccupancyMaxActiveClusters(&ncl, kern, &cfg);   // split partners spin on each other: all CTAs co-resident
    cfg.numAttrs = 0;
    TORCH_CHECK(SG == 1 || ncl >= G, "skc: grid not co-resident ", ncl, " CTAs");
    TORCH_CHECK(SG == 1 || (ws.numel() >= (int64_t)G * SG * BM * BN + 1 && cnt.numel() >= G), "skc: ws/cnt too small");
    CUtensorMap tx;
    make_map2d(&tx, x.data_ptr(), M, K, BM);
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, KB, MTL, ws.data_ptr<float>(), cnt.data_ptr<int>(), tx);
    TORCH_CHECK(err == cudaSuccess, "skc launch: ", cudaGetErrorString(err));
}
}  // namespace skc_ns

void skc_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t BN, int64_t NS, int64_t SG, int64_t ST, int64_t FR,
              bool asym, torch::Tensor ws, torch::Tensor cnt, int64_t NG) {
#define V(BN_, NS_, SG_, AS_, ST_, FR_, NG_) if (BN == BN_ && NS == NS_ && SG == SG_ && asym == AS_ && ST == ST_ && FR == FR_ && NG == NG_) { skc_ns::launch<BN_, NS_, SG_, AS_, ST_, FR_, NG_>(w, x, out, ws, cnt); return; }
    V(144, 0, 2, true, 8, 136, 1)     // qkv_gate m 129..256 (row-major W copy)
    V(128, 0, 1, false, 7, 0, 16)     // unpooler m 65..128 (N-tile groups of 16, s42)
    V(128, 1, 1, false, 5, 0, 16)     // unpooler m 256 (s42; ST 5 s50)
    V(128, 0, 1, false, 7, 0, 4)      // o m 64..128
    V(128, 1, 1, false, 6, 0, 4)      // o m 217..256
    V(128, 0, 1, false, 9, 0, 32)     // pooler m 129..256: full K, 64-token tiles (4 M tiles x 32 N tiles at m 256), no exchange (s69)
    V(128, 1, 2, false, 6, 2, 32)
    V(144, 0, 2, true, 8, 140, 1)
    V(144, 0, 2, true, 8, 132, 1)
    V(144, 0, 2, true, 7, 136, 1)
    V(128, 1, 2, false, 7, 2, 32)
    V(128, 1, 2, false, 6, 1, 32)
    V(128, 1, 2, false, 5, 2, 32)
    V(128, 0, 1, false, 6, 0, 4)
    V(128, 0, 1, false, 8, 0, 4)
    V(128, 0, 1, false, 5, 0, 4)
    V(128, 1, 1, false, 5, 0, 4)
    V(128, 1, 1, false, 7, 0, 4)
    V(128, 0, 1, false, 6, 0, 16)
    V(128, 0, 1, false, 8, 0, 16)
    V(128, 0, 1, false, 5, 0, 16)
    V(128, 1, 1, false, 6, 0, 16)
    V(128, 1, 1, false, 4, 0, 16)
#undef V
    TORCH_CHECK(false, "skc: no variant");
}
"""
_SKP_CUDA = _CU_HEAD + r"""

namespace skp_ns {

""" + _wg(False, 72, 128) + r"""
// skp: skc's asym FP32 split-K (SG 2, one consumer warpgroup, BM 64) with two changes:
//   KS k-blocks (64 columns) per ring stage: one W bulk copy of KS * BN * 128 bytes and KS x boxes per stage (fewer, larger
//   copies; qkv's 9 KB W blocks were per-copy bound);
//   split 0's producer thread, once it has issued its last stage, waits for split 1's ticket and bulk-copies split 1's FP32 partial
//   into a spare smem region while the consumers finish the mainloop, so the exchange leaves the critical path.
// Split 1 pushes its partial (fragment order, [jl][tid] float4) and releases a ticket, as in skc. The reader resets the ticket.
template <int BN, int KS, int ST, int FR, int NG>
__global__ void __launch_bounds__(256, 1)
skp(const uint8_t* __restrict__ wp, __nv_bfloat16* __restrict__ out, int M, int N, int KB, int MTL,
    float* __restrict__ ws, int* __restrict__ cnt, const __grid_constant__ CUtensorMap tx) {
    constexpr int BM = 64, NTH = 128;
    constexpr int WST1 = BN * 128, XST1 = BM * 128;
    constexpr int WST = KS * WST1, XST = KS * XST1, SST = WST + XST;
    constexpr int NACC = BN / 2, JO = BN / 8;
    constexpr int PBYTES = NTH * JO * 16;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = smem_raw + (((smem_u32(smem_raw) + 1023) & ~1023u) - smem_u32(smem_raw));
    u64* full = reinterpret_cast<u64*>(smem);
    u64* empty = full + 16;
    u64* pbar = full + 32;
    const u32 ring = smem_u32(smem) + 1024;
    const u32 pring = ring + ST * SST;
    const int sg = blockIdx.x & 1, mt = blockIdx.x >> 1, nt = blockIdx.y;   // grid (MTL * 2, N / BN)
    const int tile = nt * MTL + mt;
    const int mb = (M >= BM && mt * BM + BM > M) ? M - BM : mt * BM;   // last M tile's x box shifted in bounds
    const int mlo = mt * BM;
    const int KO = (KB * FR) >> 8;
    const int kb0 = sg ? KO : 0, kb1 = sg ? KB : KO;
    const int nk = (kb1 - kb0) / KS;
    if (nk < ST) __builtin_unreachable();
    const int wg = __shfl_sync(0xffffffffu, threadIdx.x / 128, 0);
    const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
    const int lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < ST; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], 1); }
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
        for (int i = 0; i < ST; i++) {
            const u32 st = ring + i * SST;
            const int kb = kb0 + i * KS;
            mbar_expect_tx(&full[i], SST);
            bulk(st, wp + (((size_t)(nt / NG) * (KB / KS) + kb / KS) * NG + nt % NG) * WST, WST, smem_u32(&full[i]));   // k-block-major copy (_skc_pack T = KS)
#pragma unroll
            for (int ks = 0; ks < KS; ks++)
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(st + WST + ks * XST1), "l"(&tx), "r"((kb + ks) * 64), "r"(mb), "r"(smem_u32(&full[i])) : "memory");
        }
    }
    __syncthreads();
    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
        if (warp == 0 && lane == 0) {
            int s = 0; u32 ph = 1u;
            for (int i = ST; i < nk; i++) {
                mbar_wait(&empty[s], ph ^ 1);
                const u32 st = ring + s * SST;
                const int kb = kb0 + i * KS;
                mbar_expect_tx(&full[s], SST);
                bulk(st, wp + (((size_t)(nt / NG) * (KB / KS) + kb / KS) * NG + nt % NG) * WST, WST, smem_u32(&full[s]));
#pragma unroll
                for (int ks = 0; ks < KS; ks++)
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                                 :: "r"(st + WST + ks * XST1), "l"(&tx), "r"((kb + ks) * 64), "r"(mb), "r"(smem_u32(&full[s])) : "memory");
                if (++s == ST) { s = 0; ph ^= 1; }
            }
            if (sg == 0) {
                int v;
                while (true) { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt + tile * 2) : "memory"); if (v == 1) break; }
                cnt[tile * 2] = 0;
                asm volatile("fence.proxy.async.global;" ::: "memory");
                mbar_expect_tx(pbar, PBYTES);
                bulk(pring, ws + (size_t)tile * (PBYTES / 4), PBYTES, smem_u32(pbar));
            }
        }
        __syncwarp();
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
        const int wl = warp & 3;
        float acc[NACC];
        int s = 0, sp = ST - 1; u32 ph = 0;
        for (int i = 0; i < nk; i++) {
            mbar_wait(&full[s], ph);
            const u32 wa = ring + s * SST, xa = wa + WST;
            wg_fence();
#pragma unroll
            for (int ks = 0; ks < KS; ks++)
#pragma unroll
                for (int kk = 0; kk < 4; kk++)
                    Wg<BN>::mma(acc, desc_sw128(xa + ks * XST1 + kk * 32), desc_sw128(wa + ks * WST1 + kk * 32), (i == 0 && ks == 0 && kk == 0) ? 0 : 1);
            wg_commit();
            wg_wait<1>();
            if (i > 0 && i <= nk - ST && threadIdx.x % 128 == 0) mbar_arrive(&empty[sp]);
            sp = s;
            if (++s == ST) { s = 0; ph ^= 1; }
        }
        wg_wait<0>();
        const int tid = threadIdx.x - 128;
        float4 own[JO];
#pragma unroll
        for (int jl = 0; jl < JO; jl++) own[jl] = make_float4(acc[4 * jl], acc[4 * jl + 1], acc[4 * jl + 2], acc[4 * jl + 3]);
        if (sg == 1) {
            float4* wsf = reinterpret_cast<float4*>(ws);
#pragma unroll
            for (int jl = 0; jl < JO; jl++) __stcg(wsf + ((size_t)tile * JO + jl) * NTH + tid, own[jl]);
            asm volatile("bar.sync 1, %0;" :: "n"(NTH) : "memory");
            if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cnt + tile * 2) : "memory");
        } else {
            mbar_wait(pbar, 0);
#pragma unroll
            for (int jl = 0; jl < JO; jl++) {
                float4 x;
                asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "r"(pring + (u32)((jl * NTH + tid) * 16)));
                float4 a = own[jl];
                a.x += x.x; a.y += x.y; a.z += x.z; a.w += x.w;   // q = 0 (own) + q = 1, one rounding below
                own[jl] = a;
            }
            const int g = lane >> 2, t4 = lane & 3;
            {   // bf16 tile -> padded smem rows (reusing the ring) -> coalesced 16-byte row stores
                constexpr int RS = BN * 2 + 16, CPR = BN * 2 / 16;
                const u32 T = ring;
                const int rl = wl * 16 + g;
#pragma unroll
                for (int jl = 0; jl < JO; jl++) {
                    const float4 v = own[jl];
                    asm volatile("st.shared.b32 [%0], %1;" :: "r"(T + rl * RS + (8 * jl + 2 * t4) * 2), "r"(pack_bf16(v.x, v.y)) : "memory");
                    asm volatile("st.shared.b32 [%0], %1;" :: "r"(T + (rl + 8) * RS + (8 * jl + 2 * t4) * 2), "r"(pack_bf16(v.z, v.w)) : "memory");
                }
                asm volatile("bar.sync 2, %0;" :: "n"(NTH) : "memory");
#pragma unroll
                for (int e0 = 0; e0 < BM * CPR; e0 += NTH) {
                    const int e = e0 + tid;
                    if (BM * CPR % NTH == 0 || e < BM * CPR) {
                        const int r = e / CPR, c = e % CPR;
                        const int row = mb + r;
                        uint4 q;
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "r"(T + r * RS + 16 * c));
                        if (row >= mlo && row < M) asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(out + (size_t)row * N + nt * BN + 8 * c), "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w) : "memory");
                    }
                }
            }
        }
    }
}

template <int BN, int KS, int ST, int FR, int NG>
static void launch(const torch::Tensor& w, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws, torch::Tensor& cnt) {
    constexpr int BM = 64;
    const int M = x.size(0), K = x.size(1), N = out.size(1);
    const int KB = K / 64;
    TORCH_CHECK(N % BN == 0 && K % (64 * KS) == 0 && ST <= 16 && x.is_contiguous(), "skp: shape");
    TORCH_CHECK(FR > 0 && FR < 256 && ((KB * FR) >> 8) % KS == 0, "skp: FR");
    TORCH_CHECK(((KB * FR) >> 8) / KS >= ST && (KB - ((KB * FR) >> 8)) / KS >= ST, "skp: nk < ST");
    const int MTL = (M + BM - 1) / BM;
    const int G = (N / BN) * MTL * 2;
    const int smem = 2048 + ST * KS * (BN * 128 + BM * 128) + 128 * BN * 2;
    TORCH_CHECK(smem <= 232448, "skp: smem ", smem);
    TORCH_CHECK((N / BN) % NG == 0, "skp: NG");
    auto kern = skp<BN, KS, ST, FR, NG>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(MTL * 2, N / BN); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    int ncl = 0; cudaOccupancyMaxActiveClusters(&ncl, kern, &cfg);   // split partners wait on each other: all CTAs co-resident
    cfg.numAttrs = 0;
    TORCH_CHECK(ncl >= G, "skp: grid not co-resident ", ncl, " CTAs");
    TORCH_CHECK(ws.numel() >= (int64_t)G * BM * BN && cnt.numel() >= G, "skp: ws/cnt too small");
    CUtensorMap tx;
    make_map2d(&tx, x.data_ptr(), M, K, BM);
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, KB, MTL, ws.data_ptr<float>(), cnt.data_ptr<int>(), tx);
    TORCH_CHECK(err == cudaSuccess, "skp launch: ", cudaGetErrorString(err));
}
}  // namespace skp_ns

void skp_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t BN, int64_t KS, int64_t ST, int64_t FR, torch::Tensor ws, torch::Tensor cnt, int64_t NG) {
#define V(BN_, KS_, ST_, FR_, NG_) if (BN == BN_ && KS == KS_ && ST == ST_ && FR == FR_ && NG == NG_) { skp_ns::launch<BN_, KS_, ST_, FR_, NG_>(w, x, out, ws, cnt); return; }
    V(72, 2, 6, 140, 32)      // qkv_gate m 33..128 (k-block-major copy: NG = N / BN)
    V(128, 1, 7, 140, 32)     // pooler m 33..128
    V(72, 2, 6, 144, 32)
    V(72, 2, 6, 148, 32)
    V(72, 2, 5, 140, 32)
    V(128, 1, 8, 140, 32)
    V(128, 1, 7, 136, 32)
    V(128, 1, 6, 140, 32)
#undef V
    TORCH_CHECK(false, "skp: no variant");
}
"""
_SKP_CPP = """void skp_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t BN, int64_t KS, int64_t ST, int64_t FR, torch::Tensor ws, torch::Tensor cnt, int64_t NG);"""
_SKC_CPP = """void skc_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t BN, int64_t NS, int64_t SG, int64_t ST, int64_t FR, bool asym, torch::Tensor ws, torch::Tensor cnt, int64_t NG);"""

# ---- router: rg (m = 1, FP32 weights), rtx (m 2..32) and rt2 (m 33..256) on the exact BF16 hi + lo split --------------
_ROUTER_CUDA = _CU_HEAD + r"""

// Router weights: FP32 [256, 8192]. m = 1 reads them directly (rg, fp32 FMA). m >= 2 reads the exact BF16 hi + lo split
// in the rt2 pack: [n/32][k/64][64 rows = 4 x (8 hi rows; 8 lo rows)][8 x 16 B, piece p at slot p ^ (row & 7)]
// (128B-swizzled 64 x 64 tiles), FP32 accumulation; the hi and lo rows of an output are summed in FP32.

// =====================================================================================================================
// rg: router m = 1. CTA = R rows x full K (no split-K, no zeroing), every W load of a thread in flight, fp32 FMA.
namespace rg_ns {
__device__ __forceinline__ float4 ldw4(const float4* p) {
  float4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ uint2 ldx2(const void* p) {
  uint2 v; asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
template <int R, int NT>
__global__ void __launch_bounds__(NT, 1) rg(const float4* __restrict__ w, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int N) {
  constexpr int K = 8192, K4 = K / 4, JK = K4 / NT, J = R * JK, NWp = NT / 32;
  __shared__ float red[NWp][R];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int r0 = blockIdx.x * R;
  const float4* wp = w + (size_t)r0 * K4 + tid;
  float4 a[J];
#pragma unroll
  for (int j = 0; j < J; ++j) a[j] = ldw4(wp + (j / JK) * K4 + (j % JK) * NT);
  uint2 xv[JK];
#pragma unroll
  for (int jk = 0; jk < JK; ++jk) xv[jk] = ldx2(x + 4 * (tid + NT * jk));
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
  for (int jk = 0; jk < JK; ++jk) {
    const float x0 = __uint_as_float(xv[jk].x << 16), x1 = __uint_as_float(xv[jk].x & 0xffff0000u);
    const float x2 = __uint_as_float(xv[jk].y << 16), x3 = __uint_as_float(xv[jk].y & 0xffff0000u);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float4 v = a[r * JK + jk];
      acc[r] = fmaf(v.x, x0, fmaf(v.y, x1, fmaf(v.z, x2, fmaf(v.w, x3, acc[r]))));
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[wid][r] = v;
  }
  __syncthreads();
  if (tid < R) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < NWp; ++i) v += red[i][tid];
    out[r0 + tid] = v;
  }
}
}  // namespace rg_ns

void rg_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
    TORCH_CHECK(w.size(1) == 8192 && w.size(0) % 2 == 0 && x.size(0) == 1 && w.is_contiguous() && x.is_contiguous(), "rg: shape");
    const int N = w.size(0);
    rg_ns::rg<2, 512><<<N / 2, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const float4*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>(), N);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "rg launch: ", cudaGetErrorString(err));
}

// =====================================================================================================================
// rtx: router m 2..32 on the rt2 pack. CTA = (n tile of TN = 8 * RBN outputs, K split of KTC k-tiles); NW warps =
// (row block rbl = w % RBN, k group kg = w / RBN), each cp.async-es all its F4 pack tiles at entry (one commit group per
// tile), ldmatrix A from the swizzled tile rows, mma.sync against x staged in smem. Warps of a row block reduce in smem;
// the S K splits red.add.v2.f32 into out, which a helper warp zeroes first (the S CTAs of an n tile zero their share
// and wait for each other on a per-tile ticket). Fallback of rtc (if a correction list does not fit).
namespace rx {

template <int MT, int NW, int F4, int RBN>
__global__ void __launch_bounds__(NW * 32 + 32, 1)
rtx(const uint8_t* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int M, int* __restrict__ sync) {
    constexpr int MP = MT * 8, NKG = NW / RBN, KTC = NKG * F4, XRS = KTC * 128 + 16, TN = 8 * RBN;
    constexpr int K = 8192, KT = 128, N = 256;
    extern __shared__ __align__(128) uint8_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int S = KT / KTC;   // K splits
    const int nt = blockIdx.x / S, split = blockIdx.x % S, kt0 = split * KTC;
    const int nt32 = (nt * TN) >> 5, rb0 = ((nt * TN) & 31) >> 3;     // 32-row pack tile, first row block in it
    const u32 xs = smem_u32(smem);
    float* red = reinterpret_cast<float*>(smem + ((MP * XRS + 127) & ~127));          // [NKG][MP][TN]
    float* recv = red + NKG * MP * TN;
    const u32 wsb = (smem_u32(recv) + 127) & ~127u;                                   // [NW][F4][2048]
    if (warp == NW) {
        if (S > 1) zero_ticket_tile(out, M, N, TN, nt, split, S, sync, lane);
    } else {
        const int rbl = warp % RBN, kg = warp / RBN;
        stage_x(xs, x, M, MP, K, kt0 * 64, KTC * 64, XRS, NW * 32);
        cp_commit();
        const u32 wslot = wsb + warp * F4 * 2048;
        const int orow = nt * TN + rbl * 8;                               // TN > 32: the n tile spans several pack tiles
        const uint8_t* wsrc = (TN <= 32) ? wp + (((size_t)nt32 * KT + kt0 + kg * F4) * 64 + (rb0 + rbl) * 16) * 128
                                         : wp + (((size_t)(orow >> 5) * KT + kt0 + kg * F4) * 64 + ((orow & 31) >> 3) * 16) * 128;
#pragma unroll
        for (int f = 0; f < F4; f++) {
#pragma unroll
            for (int i = 0; i < 4; i++) cp16(wslot + f * 2048 + (i * 32 + lane) * 16, wsrc + (size_t)f * 8192 + (i * 32 + lane) * 16);
            cp_commit();
        }
        cp_wait<F4>();
        asm volatile("bar.sync 1, %0;" :: "r"(NW * 32) : "memory");
        float acc[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[mt][q] = 0.f;
        const int lq = lane >> 3, lr = lane & 7;
        const int arow = (lq & 1) * 8 + lr;
        const u32 xa_x4 = xs + (u32)(((lq >> 1) * 8 + lr) * XRS + (lq & 1) * 16);
        const u32 xa_x2 = xs + (u32)(lr * XRS + (lq & 1) * 16);
#pragma unroll
        for (int f = 0; f < F4; f++) {
            cp_wait_dyn(F4 - 1 - f);
            __syncwarp();
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const int piece = 2 * kk + (lq >> 1);
                u32 a[4];
                ldsm_x4(a, wslot + f * 2048 + arow * 128 + ((piece ^ (arow & 7)) << 4));
                const uint4 af = make_uint4(a[0], a[1], a[2], a[3]);
                const int kb = (kg * F4 + f) * 4 + kk;
                if (MT == 1) {
                    u32 b[2]; ldsm_x2(b, xa_x2 + kb * 32);
                    mma16816(acc[0], af, b[0], b[1]);
                } else {
#pragma unroll
                    for (int mp = 0; mp < MT / 2; mp++) {
                        u32 b[4]; ldsm_x4(b, xa_x4 + mp * 16 * XRS + kb * 32);
                        mma16816(acc[2 * mp], af, b[0], b[1]);
                        mma16816(acc[2 * mp + 1], af, b[2], b[3]);
                    }
                }
            }
        }
        const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {   // A rows g (hi) and g + 8 (lo) of output rbl * 8 + g: sum hi + lo
            const int tok = mt * 8 + 2 * t4;
            red[(kg * MP + tok) * TN + rbl * 8 + g] = acc[mt][0] + acc[mt][2];
            red[(kg * MP + tok + 1) * TN + rbl * 8 + g] = acc[mt][1] + acc[mt][3];
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < M * TN / 2; e += NW * 32 + 32) {
        const int tok = e / (TN / 2), ol = (e % (TN / 2)) * 2;
        float v0 = 0.f, v1 = 0.f;
#pragma unroll
        for (int q = 0; q < NKG; q++) { const float2 w = *reinterpret_cast<const float2*>(red + (q * MP + tok) * TN + ol); v0 += w.x; v1 += w.y; }
        float* p = out + (size_t)tok * N + nt * TN + ol;
        if (S > 1) asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(v0), "f"(v1) : "memory");
        else *reinterpret_cast<float2*>(p) = make_float2(v0, v1);
    }
}

template <int MT, int NW, int F4, int RBN>
static void launch(const torch::Tensor& wp, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& sync) {
    const int M = x.size(0);
    constexpr int MP = MT * 8, NKG = NW / RBN, KTC = NKG * F4, XRS = KTC * 128 + 16, TN = 8 * RBN;
    const int S = 128 / KTC;
    TORCH_CHECK(M <= MP, "rtx: shape");
    const int smem = ((MP * XRS + 127) & ~127) + NKG * MP * TN * 4 + 128 + NW * F4 * 2048;
    auto kern = rtx<MT, NW, F4, RBN>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    const int G = (256 / TN) * S;
    kern<<<G, NW * 32 + 32, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>(), M, sync.data_ptr<int>());
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "rtx launch: ", cudaGetErrorString(err));
}
}  // namespace rx

void rtx_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor sync) {
    const int M = x.size(0);
    TORCH_CHECK(M >= 2 && M <= 32 && x.size(1) == 8192 && out.size(1) == 256, "rtx: shape");
    if (M <= 8) rx::launch<1, 16, 4, 4>(wp, x, out, sync);          // S = 8
    else if (M <= 16) rx::launch<2, 8, 4, 4>(wp, x, out, sync);     // S = 16
    else rx::launch<4, 8, 4, 8>(wp, x, out, sync);                 // TN 64, S = 32
}

// =====================================================================================================================
// rt2: router m 33..256. W as wgmma A (64 pack rows = 4 x [8 hi; 8 lo] -> 32 outputs), x as B (tokens, n = MX / 2 per
// consumer WG). CTA (n tile nt, K split ks): producer warp preloads the CTA's W slice (8 KB bulk copies, one barrier each)
// and streams x through an ST-stage TMA ring; warp 1 zeroes this CTA's share of out and takes the grid ticket.
// Epilogue: hi + lo summed in registers -> smem [tok][32 (+4 pad)] -> coalesced red.add.v4.f32 into out.
namespace rt_ns {
""" + _wg(False, 64, 128) + r"""

template <int MX, int ST, int TH>
__global__ void __launch_bounds__(384, 1)
rt2(const uint8_t* __restrict__ wp, float* __restrict__ out, int M, int N, int KB, int* __restrict__ sync,
    const __grid_constant__ CUtensorMap tx) {
    constexpr int MT = MX / TH;                // tokens per CTA
    constexpr int NB = MT / 2;                 // tokens per consumer WG
    constexpr int WST = 64 * 128, XST = MT * 128;
    constexpr int NACC = NB / 2;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = smem_raw + (((smem_u32(smem_raw) + 1023) & ~1023u) - smem_u32(smem_raw));
    u64* full = reinterpret_cast<u64*>(smem);
    u64* empty = full + 32;
    u64* wbar = empty + 32;
    u64* zdone = wbar + 16;
    constexpr int G = 128;                      // (N / 32) * 16 with N = 256 (checked at launch)
    const int nt = blockIdx.x % 8, th = (blockIdx.x / 8) % TH, ks = blockIdx.x / (8 * TH);
    constexpr int KBc = 128, Sc = 16 / TH;   // router K = 8192, 16 K splits (checked at launch)
    constexpr int NU = KBc / Sc;               // 64-wide K units of this CTA (one W bulk copy + one x stage each)
    static_assert(KBc % Sc == 0 && NU > ST, "rt2: units");
    const int kb0 = NU * ks;
    const u32 wbase = smem_u32(smem) + 1024;
    const u32 ring = wbase + NU * WST;
    const int wg = __shfl_sync(0xffffffffu, threadIdx.x / 128, 0);
    const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
    const int lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < ST; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], 2); }
        for (int b = 0; b < NU; b++) mbar_init(&wbar[b], 1);
        mbar_init(zdone, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        u64 pol_first, pol_last;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_first));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));
        const uint8_t* wsrc = wp + ((size_t)nt * KB + kb0) * WST;
        for (int i = 0; i < ST; i++) {
            mbar_expect_tx(&wbar[i], WST);
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                         :: "r"(wbase + i * WST), "l"(wsrc + (size_t)i * WST), "r"(WST), "r"(smem_u32(&wbar[i])), "l"(pol_first) : "memory");
            mbar_expect_tx(&full[i], XST);
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                         :: "r"(ring + i * XST), "l"(&tx), "r"((kb0 + i) * 64), "r"(th * MT), "r"(smem_u32(&full[i])), "l"(pol_last) : "memory");
        }
    }
    __syncthreads();
    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
        if (warp == 0) {
            if (lane == 0) {
                u64 pol_first, pol_last;
                asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_first));
                asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));
                const uint8_t* wsrc = wp + ((size_t)nt * KB + kb0) * WST;
#pragma unroll
                for (int i = ST; i < NU; i++) {
                    mbar_expect_tx(&wbar[i], WST);
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                                 :: "r"(wbase + i * WST), "l"(wsrc + (size_t)i * WST), "r"(WST), "r"(smem_u32(&wbar[i])), "l"(pol_first) : "memory");
                    const int s = i % ST;
                    mbar_wait(&empty[s], ((i / ST) - 1) & 1);
                    mbar_expect_tx(&full[s], XST);
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                                 :: "r"(ring + s * XST), "l"(&tx), "r"((kb0 + i) * 64), "r"(th * MT), "r"(smem_u32(&full[s])), "l"(pol_last) : "memory");
                }
            }
        } else if (warp == 1) {   // zero this CTA's share of out, grid ticket, then release the epilogue (zdone)
            const int E = M * N / 4;
            const int z0 = (E * (int)blockIdx.x) / G, z1 = (E * ((int)blockIdx.x + 1)) / G;   // E * 128 < 2^31
            for (int e = z0 + lane; e < z1; e += 32) reinterpret_cast<uint4*>(out)[e] = make_uint4(0, 0, 0, 0);
            __syncwarp();
            if (lane == 0) {
                int ticket;
                asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(ticket) : "l"(sync) : "memory");
                const int target = (ticket / G + 1) * G;
                int v;
                while (true) { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(sync) : "memory"); if (v - target >= 0) break; __nanosleep(64); }
                mbar_arrive(zdone);
            }
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
        const int cw = wg - 1;
        const int wl = warp & 3;
        float acc[NACC];
        {
            u32 sb = smem_u32(smem); asm volatile("" : "+r"(sb));
            constexpr u32 DHI = (u32)((1024 >> 4) | (1 << 30));
            const u32 xl0 = ((ring + cw * NB * 128) >> 4) | (1u << 16);
            u32 wl = (wbase >> 4) | (1u << 16), xl = xl0, wb = sb + 512, fb = sb, eb = 0, ph = 0;
#pragma unroll
            for (int i = 0; i < NU; i++) {
                mbar_wait(wb, 0);
                mbar_wait(fb, ph);
                wg_fence();
#pragma unroll
                for (int kk = 0; kk < 4; kk++)
                    Wg<NB>::mma(acc, ((u64)DHI << 32) | (u64)(wl + kk * 2), ((u64)DHI << 32) | (u64)(xl + kk * 2), (i == 0 && kk == 0) ? 0 : 1);
                wg_commit();
                wg_wait<1>();
                if (i > 0 && i <= NU - ST && threadIdx.x % 128 == 0) mbar_arrive(eb);
                eb = fb + 256;
                wb += 8; wl += WST >> 4; fb += 8; xl += XST >> 4;
                if (fb == sb + 8 * ST) { fb = sb; xl = xl0; ph ^= 1; }
            }
            wg_wait<0>();
        }
        // all x stages consumed -> reuse the ring for the [MX tok][32 (+4 pad)] fp32 tile
        asm volatile("bar.sync 1, 256;" ::: "memory");
        float* T = reinterpret_cast<float*>(smem + (ring - smem_u32(smem)));
        constexpr int TS = 36;
        {
            const int g = lane >> 2, t4 = lane & 3;
            const int col = wl * 8 + g;
#pragma unroll
            for (int j = 0; j < NB / 8; j++) {
                const int tok = cw * NB + 8 * j + 2 * t4;
                T[tok * TS + col] = acc[4 * j] + acc[4 * j + 2];
                T[(tok + 1) * TS + col] = acc[4 * j + 1] + acc[4 * j + 3];
            }
        }
        mbar_wait(zdone, 0);
        asm volatile("bar.sync 1, 256;" ::: "memory");
        const int t = threadIdx.x - 128;
#pragma unroll
        for (int j = 0; j < MT * 8 / 256; j++) {
            const int e = t + 256 * j;
            if (e >= (M - th * MT) * 8) break;
            const int tok = e >> 3, q = e & 7;
            const float4 v = *reinterpret_cast<const float4*>(T + tok * TS + 4 * q);
            asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(out + (size_t)(th * MT + tok) * N + nt * 32 + 4 * q), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        }
    }
}
template <int MX, int ST, int TH>
static void launch2(const torch::Tensor& w, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& sync) {
    const int M = x.size(0), K = x.size(1), N = out.size(1);
    TORCH_CHECK(N % 32 == 0 && K % 64 == 0 && M <= MX && ST <= 32, "rt2: shape");
    const int KB = K / 64;
    CUtensorMap tx;
    constexpr int MT = MX / TH;
    make_map2d(&tx, x.data_ptr(), M, K, MT);
    constexpr int S = 16 / TH;
    TORCH_CHECK(KB == 128, "rt2: built for 16 K splits of K = 8192");
    const int NUmax = (KB + S - 1) / S;
    TORCH_CHECK(MT * 36 * 4 <= ST * MT * 128 && NUmax <= 16, "rt2: tile");
    const int smem = 1024 + 1024 + NUmax * 64 * 128 + ST * (MT * 128);
    TORCH_CHECK(smem <= 232448, "rt2: smem ", smem);
    auto kern = rt2<MX, ST, TH>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    const int G = (N / 32) * S * TH;
    TORCH_CHECK(G == 128 && M * N / 4 <= 16384, "rt2: built for G = 128");
    kern<<<G, 384, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)w.data_ptr(), out.data_ptr<float>(), M, N, KB, sync.data_ptr<int>(), tx);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "rt2 launch: ", cudaGetErrorString(err));
}
}  // namespace rt_ns

void rt2_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MX, torch::Tensor sync) {
    if (MX == 128) { rt_ns::launch2<128, 4, 1>(w, x, out, sync); return; }   // m 33..128
    if (MX == 256) { rt_ns::launch2<256, 4, 1>(w, x, out, sync); return; }   // m 129..256
    if (MX == 258) { rt_ns::launch2<256, 5, 2>(w, x, out, sync); return; }   // m 256: 2 token tiles x 8 K splits (s50)
    TORCH_CHECK(false, "rt2: no variant");
}
"""
_ROUTER_CPP = """void rg_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void rtx_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor sync);
void rt2_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MX, torch::Tensor sync);"""

# ---- unpooler 1024-row slice (m <= 8): rdu (mma.sync, m 2..8), rgu (FMA GEMV, m = 1) -------------------------------
_SMALL_CUDA = _CU_HEAD + r"""
namespace rd_ns {
__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ void mma(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }

// Unpooler 1024-row slice (m <= 8), plain BF16 row-major weights, FP32 accumulation, one bf16 rounding.
__device__ __forceinline__ uint4 ldw1(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }

// rdu (m 2..8): register-direct mma.sync, A = W (m16: 16 rows), B = x (n8: the m <= 8 tokens, rows g >= m zero).
// CTA = 16 rows x full K (N / 16 = 64 CTAs), NW = 8 warps = K slices; every W and x load of a thread (P = K / NW / 32
// blocks: 2P W + P x loads of 16 B) is issued up front. K-permutation: thread (g, t) loads 8 contiguous k at kb + 8t of
// rows g, g + 8 and token g, used as k slots {2t, 2t+1, 2t+8, 2t+9} of two consecutive mmas (same map for A and B).
// FP32 cross-warp sum in smem, one bf16 rounding. (Fewer, fatter CTAs beat 128 CTAs x 8 rows: the kernel is W-stream bound.)
template <int K, int NW>
__global__ void __launch_bounds__(NW * 32, 1) rdu(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ X,
                                                 __nv_bfloat16* __restrict__ out, int M, int N) {
  constexpr int KW = K / NW, P = KW / 32, RC = 16;
  __shared__ float red[NW][RC][8];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * RC;
  const int kb = w * KW + 8 * t;
  const __nv_bfloat16* wp0 = W + (size_t)(r0 + g) * K + kb;
  const __nv_bfloat16* wp1 = wp0 + (size_t)8 * K;
  const __nv_bfloat16* xp = X + (size_t)g * K + kb;
  const bool xv = g < M;
  uint4 a0[P], a1[P], b[P];
#pragma unroll
  for (int p = 0; p < P; ++p) { a0[p] = ldw1(wp0 + 32 * p); a1[p] = ldw1(wp1 + 32 * p); }
#pragma unroll
  for (int p = 0; p < P; ++p) b[p] = xv ? ldx(xp + 32 * p) : make_uint4(0, 0, 0, 0);
  float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int p = 0; p < P; ++p) {
    mma(d, a0[p].x, a1[p].x, a0[p].y, a1[p].y, b[p].x, b[p].y);
    mma(d, a0[p].z, a1[p].z, a0[p].w, a1[p].w, b[p].z, b[p].w);
  }
  // d0, d1: row g, tokens 2t, 2t+1; d2, d3: row g + 8
  red[w][g][2 * t] = d[0];
  red[w][g][2 * t + 1] = d[1];
  red[w][g + 8][2 * t] = d[2];
  red[w][g + 8][2 * t + 1] = d[3];
  __syncthreads();
  const int tid = threadIdx.x;
  if (tid < RC * 8) {
    const int row = tid >> 3, tok = tid & 7;
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) s += red[i][row][tok];
    if (tok < M) out[(size_t)tok * N + r0 + row] = __float2bfloat16_rn(s);
  }
}

// rgu (m = 1): FMA GEMV on bf16 W [N, K] (K = 4096): CTA = R rows x full K, thread tid loads 16 B chunks
// (k = 8 * (tid + NT * j)) of every row (contiguous 512 B per warp instruction) and of every token, FP32 FMA,
// butterfly transpose-reduce in the warp, FP32 cross-warp sum in smem, one bf16 rounding.
template <int V>
__device__ __forceinline__ void bfly(float* v, int lane) {
  int cur = V;
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    if (cur > 1) {
      const bool hi = lane & o;
      const int half = cur / 2;
#pragma unroll
      for (int i = 0; i < half; ++i) {
        const float send = hi ? v[i] : v[i + half];
        const float keep = hi ? v[i + half] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
      }
      cur = half;
    } else {
      v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
    }
  }
}
__device__ __forceinline__ float bl(unsigned u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bh(unsigned u) { return __uint_as_float(u & 0xffff0000u); }
template <int R, int NT>
__global__ void __launch_bounds__(NT, 1) rgu(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ X,
                                            __nv_bfloat16* __restrict__ out, int M, int N) {
  constexpr int K = 4096, C = K / 8, J = C / NT, NWp = NT / 32, MT = 1, V = R * MT;
  static_assert(V <= 64, "V");
  __shared__ float red[NWp][V];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int r0 = blockIdx.x * R;
  uint4 a[R][J], xv[MT][J];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < J; ++j) a[r][j] = ldw(W + (size_t)(r0 + r) * K + 8 * (tid + NT * j));
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int j = 0; j < J; ++j) xv[t][j] = t < M ? ldx(X + (size_t)t * K + 8 * (tid + NT * j)) : make_uint4(0, 0, 0, 0);
  float v[V];
#pragma unroll
  for (int i = 0; i < V; ++i) v[i] = 0.f;
#pragma unroll
  for (int j = 0; j < J; ++j)
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const uint4 q = xv[t][j];
      const float x0 = bl(q.x), x1 = bh(q.x), x2 = bl(q.y), x3 = bh(q.y), x4 = bl(q.z), x5 = bh(q.z), x6 = bl(q.w), x7 = bh(q.w);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint4 u = a[r][j];
        float s = v[r * MT + t];
        s = fmaf(bl(u.x), x0, s); s = fmaf(bh(u.x), x1, s); s = fmaf(bl(u.y), x2, s); s = fmaf(bh(u.y), x3, s);
        s = fmaf(bl(u.z), x4, s); s = fmaf(bh(u.z), x5, s); s = fmaf(bl(u.w), x6, s); s = fmaf(bh(u.w), x7, s);
        v[r * MT + t] = s;
      }
    }
  bfly<V>(v, lane);
  // after bfly: for V >= 64 lane holds indices 2*lane + {0,1}; for V <= 32 lane holds index idx(lane) (replicated)
  if (V >= 64) { red[wid][2 * lane] = v[0]; red[wid][2 * lane + 1] = v[1]; }
  else {
    int idx = 0, cur = V;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) { if (cur > 1) { cur >>= 1; if (lane & o) idx += cur; } }
    red[wid][idx] = v[0];
  }
  __syncthreads();
  if (tid < V) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NWp; ++i) s += red[i][tid];
    const int r = tid / MT, t = tid % MT;
    if (t < M) out[(size_t)t * N + r0 + r] = __float2bfloat16_rn(s);
  }
}

}  // namespace rd_ns

void rdu_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  const int N = w.size(0), K = w.size(1), M = x.size(0);
  TORCH_CHECK(K == 4096 && N % 16 == 0 && M <= 8 && M >= 1 && x.size(1) == K && w.is_contiguous() && x.is_contiguous() && out.is_contiguous(), "rdu: shape");
  auto st = at::cuda::getCurrentCUDAStream();
  const auto* W = (const __nv_bfloat16*)w.data_ptr(); const auto* X = (const __nv_bfloat16*)x.data_ptr(); auto* O = (__nv_bfloat16*)out.data_ptr();
  rd_ns::rdu<4096, 8><<<N / 16, 256, 0, st>>>(W, X, O, M, N);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "rdu launch: ", cudaGetErrorString(err));
}

void rgu_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  const int N = w.size(0), K = w.size(1), M = x.size(0);
  TORCH_CHECK(K == 4096 && M == 1 && x.size(1) == K && w.is_contiguous() && x.is_contiguous() && out.is_contiguous(), "rgu: shape");
  auto st = at::cuda::getCurrentCUDAStream();
  const auto* W = (const __nv_bfloat16*)w.data_ptr(); const auto* X = (const __nv_bfloat16*)x.data_ptr(); auto* O = (__nv_bfloat16*)out.data_ptr();
  rd_ns::rgu<4, 512><<<N / 4, 512, 0, st>>>(W, X, O, M, N);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "rgu launch: ", cudaGetErrorString(err));
}

// g12: m = 1 GEMV on a row-major 12-bit pack (row = [K low bytes][K / 8 code words], the pack12 element code with
// elements = 8 consecutive k). CTA = RS row sets x (K / KPT) threads; thread (rs, tk) loads its KPT contiguous k of the
// R rows of row set rs and the matching x, all at entry (no rings, no smem staging), decodes (dec8), FP32 FMA in k order,
// warp shuffle + smem sum. Out-of-window weights: per-CTA list of 32 (k | row << 13, e - d) entries, one per lane of the
// last warp (empty entries are k = 0, delta = +0), applied before the single bf16 rounding.
namespace g12 {
__device__ __forceinline__ uint4 ldw16(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ uint2 ldw8(const void* p) {
  uint2 v; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
__device__ __forceinline__ uint4 ldx16(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ float bl(u32 u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bh(u32 u) { return __uint_as_float(u & 0xffff0000u); }

template <int K, int KPT, int RS, int R>
__global__ void __launch_bounds__(RS * (K / KPT), 1) g12k(const uint8_t* __restrict__ wp, const int2* __restrict__ exl,
    const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ out, u32 T0, float osc) {
  constexpr int TPR = K / KPT, NT = RS * TPR, NG = KPT / 8, NW = NT / 32, WPR = TPR / 32, RB = K * 3 / 2, RC = RS * R;
  static_assert(TPR % 32 == 0 && NG == 2, "g12: cfg");
  __shared__ float red[NW][R];
  __shared__ float cor[RC];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int rs = tid / TPR, tk = tid % TPR;
  const int b = blockIdx.x;
  int2 en = make_int2(0, 0);
  if (wid == NW - 1) en = exl[b * 32 + lane];
  const uint8_t* base = wp + ((size_t)b * RC + rs * R) * RB;
  u32 Lw[R][4], Cw[R][2], Xw[8];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const uint8_t* rp = base + r * RB;
    const uint4 l = ldw16(rp + tk * 16); Lw[r][0] = l.x; Lw[r][1] = l.y; Lw[r][2] = l.z; Lw[r][3] = l.w;
    const uint2 c = ldw8(rp + K + tk * 8); Cw[r][0] = c.x; Cw[r][1] = c.y;
  }
#pragma unroll
  for (int g = 0; g < NG; ++g) { const uint4 q = ldx16(X + (size_t)tk * KPT + 8 * g); Xw[4 * g] = q.x; Xw[4 * g + 1] = q.y; Xw[4 * g + 2] = q.z; Xw[4 * g + 3] = q.w; }
  float ce = 0.f; int re = 0;
  if (wid == NW - 1) {
    const u32 xb = *reinterpret_cast<const unsigned short*>(X + (en.x & 8191));
    ce = __int_as_float(en.y) * __uint_as_float(xb << 16);
    re = en.x >> 13;
  }
  float v[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float s = 0.f;
#pragma unroll
    for (int g = 0; g < NG; ++g) {
      const uint4 u = dec8(make_uint2(Lw[r][2 * g], Lw[r][2 * g + 1]), Cw[r][g], T0);
      s = fmaf(bl(u.x), bl(Xw[4 * g]), s); s = fmaf(bh(u.x), bh(Xw[4 * g]), s);
      s = fmaf(bl(u.y), bl(Xw[4 * g + 1]), s); s = fmaf(bh(u.y), bh(Xw[4 * g + 1]), s);
      s = fmaf(bl(u.z), bl(Xw[4 * g + 2]), s); s = fmaf(bh(u.z), bh(Xw[4 * g + 2]), s);
      s = fmaf(bl(u.w), bl(Xw[4 * g + 3]), s); s = fmaf(bh(u.w), bh(Xw[4 * g + 3]), s);
    }
    v[r] = s;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float s = v[r];
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) red[wid][r] = s;
  }
  if (wid == NW - 1) {
#pragma unroll
    for (int r = 0; r < RC; ++r) {
      float s = re == r ? ce : 0.f;
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (lane == 0) cor[r] = s;
    }
  }
  __syncthreads();
  if (tid < RC) {
    const int q = tid / R, r = tid % R;
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < WPR; ++i) s += red[q * WPR + i][r];
    s += cor[tid];
    out[b * RC + tid] = __float2bfloat16_rn(s * osc);
  }
}
}  // namespace g12

void g12_gemm(torch::Tensor wp, torch::Tensor exl, torch::Tensor x, torch::Tensor out, int64_t T0, double osc) {
  const int N = out.size(1);
  TORCH_CHECK(x.size(0) == 1 && x.size(1) == 4096 && N % 2 == 0 && x.is_contiguous() && wp.numel() == (int64_t)N * 6144 && exl.numel() == (int64_t)N / 2 * 64, "g12: shape");
  g12::g12k<4096, 16, 2, 1><<<N / 2, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)wp.data_ptr(), (const int2*)exl.data_ptr(),
      (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (u32)T0, (float)osc);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "g12 launch: ", cudaGetErrorString(err));
}
"""
_SMALL_CPP = """void rdu_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void rgu_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void g12_gemm(torch::Tensor wp, torch::Tensor exl, torch::Tensor x, torch::Tensor out, int64_t T0, double osc);"""

_RC_CUDA = _CU_HEAD + r"""
namespace rc {
// 8 elements (imm12): L = low bytes, w = code word -> hi pair (k 2t4), L' pair, hi pair (k 2t4+8), L' pair; then lo fix
__device__ __forceinline__ uint4 dec(uint2 L, u32 w) {
    u32 hA, hB, t;
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hA) : "r"(w), "r"(0x38383838u));
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(t) : "r"(w));
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hB) : "r"(t), "r"(0x38383838u));
    uint4 r;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.x) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.y) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.z) : "r"(L.y), "r"(hB));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.w) : "r"(L.y), "r"(hB));
    r.y = r.y + (r.x & 0x7f807f80u) - 0x43804380u;
    r.w = r.w + (r.z & 0x7f807f80u) - 0x43804380u;
    return r;
}

// rtc: rtx on the 24-bit rc pack. CTA = (n tile of TN = 8 * RBN outputs, K split of KTC k-tiles), NW warps = (row block
// rbl = w % RBN, k group kg = w / RBN); each warp cp.async-es its F4 pack tiles into smem at entry (one commit group per
// tile), decodes hi/lo fragments and runs mma.sync against x staged in smem. Helper warp NW: zeroes this split's share of
// the tile's output and takes the per-tile ticket; helper warp NW + 1: the CTA's exception corrections cor[tok][o] = sum d * x
// (x from the staged smem tile, off the ticket path). The S K splits red.add.v2.f32 into out (scaled by 2^-5) + cor.
template <int MT, int NW, int F4, int RBN>
__global__ void __launch_bounds__(NW * 32 + 64, 1)
rtc(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int M, int* __restrict__ sync,
    const int2* __restrict__ lst) {
    constexpr int MP = MT * 8, NKG = NW / RBN, KTC = NKG * F4, XRS = KTC * 128 + 16, TN = 8 * RBN;
    constexpr int K = 8192, KT = 128, N = 256, NTH = NW * 32 + 64;
    constexpr int S = KT / KTC;
    static_assert(S > 1, "rtc: K split");
    extern __shared__ __align__(128) uint8_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nt = blockIdx.x / S, split = blockIdx.x % S, kt0 = split * KTC;
    const u32 xs = smem_u32(smem);
    const int2* lcta = lst + blockIdx.x * 32;
    float* red = reinterpret_cast<float*>(smem + ((MP * XRS + 127) & ~127));          // [NKG][MP][TN]
    uint8_t* lsm = reinterpret_cast<uint8_t*>(red + NKG * MP * TN);                  // 32 x int2 correction slots
    float* cor = reinterpret_cast<float*>(lsm + 256);                                // [MP][TN] corrections
    const u32 wsb = (smem_u32(cor + MP * TN) + 127) & ~127u;                         // [NW][F4][1536]
    if (warp == NW) {
        zero_ticket_tile(out, M, N, TN, nt, split, S, sync, lane);
    } else if (warp == NW + 1) {
        if (lane < 16) cp16(smem_u32(lsm) + lane * 16, lcta + lane * 2);
        cp_commit();
        for (int e = lane; e < M * TN / 4; e += 32) reinterpret_cast<float4*>(cor)[e] = make_float4(0.f, 0.f, 0.f, 0.f);
        asm volatile("bar.sync 2, %0;" :: "r"(NW * 32 + 32) : "memory");     // x tile staged
        cp_wait<0>();
        __syncwarp();
        const int2 ent = reinterpret_cast<const int2*>(lsm)[lane];          // 32 slots {o << 13 | k, delta}, -1: empty
        const int cnt = __popc(__ballot_sync(0xffffffffu, ent.x >= 0));
        const uint8_t* xp = smem + lane * XRS - kt0 * 128;
#pragma unroll 4
        for (int e = 0; e < cnt; e++) {   // lane = token; entries broadcast one per step
            const int ex = __shfl_sync(0xffffffffu, ent.x, e);
            const float d = __int_as_float(__shfl_sync(0xffffffffu, ent.y, e));
            if (lane < M) cor[lane * TN + (ex >> 13) - nt * TN] += d * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xp + (ex & 8191) * 2));
        }
    } else {
        const int rbl = warp % RBN, kg = warp / RBN;
        stage_x(xs, x, M, MP, K, kt0 * 64, KTC * 64, XRS, NW * 32);
        cp_commit();
        const int orow = nt * TN + rbl * 8;
        const uint4* wsrc = wp + (size_t)(orow >> 3) * (KT * 96) + (kt0 + kg * F4) * 96 + lane;
        uint4 q[F4][3];
        const u32 wsl = wsb + warp * F4 * 1536;
#pragma unroll
        for (int f = 0; f < F4; f++) {
#pragma unroll
            for (int i = 0; i < 3; i++) cp16(wsl + f * 1536 + (i * 32 + lane) * 16, wsrc + f * 96 + i * 32);
            cp_commit();
        }
        cp_wait<F4>();
        asm volatile("bar.sync 1, %0;" :: "r"(NW * 32) : "memory");
        asm volatile("bar.arrive 2, %0;" :: "r"(NW * 32 + 32) : "memory");
        float acc[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int qq = 0; qq < 4; qq++) acc[mt][qq] = 0.f;
        const int lq = lane >> 3, lr = lane & 7;
        const u32 xa_x4 = xs + (u32)(((lq >> 1) * 8 + lr) * XRS + (lq & 1) * 16);
        const u32 xa_x2 = xs + (u32)(lr * XRS + (lq & 1) * 16);
#pragma unroll
        for (int f = 0; f < F4; f++) {
            cp_wait_dyn(F4 - 1 - f); __syncwarp();
#pragma unroll
            for (int i = 0; i < 3; i++) asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q[f][i].x), "=r"(q[f][i].y), "=r"(q[f][i].z), "=r"(q[f][i].w) : "r"(wsl + f * 1536 + (i * 32 + lane) * 16));
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const uint4 Lq = kk < 2 ? q[f][0] : q[f][1];
                const uint2 L = (kk & 1) ? make_uint2(Lq.z, Lq.w) : make_uint2(Lq.x, Lq.y);
                const u32 w = kk == 0 ? q[f][2].x : kk == 1 ? q[f][2].y : kk == 2 ? q[f][2].z : q[f][2].w;
                const uint4 af = dec(L, w);
                const int kb = (kg * F4 + f) * 4 + kk;
                if (MT == 1) {
                    u32 b[2]; ldsm_x2(b, xa_x2 + kb * 32);
                    mma16816(acc[0], af, b[0], b[1]);
                } else {
#pragma unroll
                    for (int mp = 0; mp < MT / 2; mp++) {
                        u32 b[4]; ldsm_x4(b, xa_x4 + mp * 16 * XRS + kb * 32);
                        mma16816(acc[2 * mp], af, b[0], b[1]);
                        mma16816(acc[2 * mp + 1], af, b[2], b[3]);
                    }
                }
            }
        }
        const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {   // A rows g (hi) and g + 8 (lo) of output rbl * 8 + g: sum hi + lo
            const int tok = mt * 8 + 2 * t4;
            red[(kg * MP + tok) * TN + rbl * 8 + g] = acc[mt][0] + acc[mt][2];
            red[(kg * MP + tok + 1) * TN + rbl * 8 + g] = acc[mt][1] + acc[mt][3];
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < M * TN / 2; e += NTH) {
        const int tok = e / (TN / 2), ol = (e % (TN / 2)) * 2;
        float v0 = 0.f, v1 = 0.f;
#pragma unroll
        for (int qq = 0; qq < NKG; qq++) { const float2 w = *reinterpret_cast<const float2*>(red + (qq * MP + tok) * TN + ol); v0 += w.x; v1 += w.y; }
        v0 *= 0.03125f; v1 *= 0.03125f;
        v0 += cor[tok * TN + ol]; v1 += cor[tok * TN + ol + 1];
        asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" :: "l"(out + (size_t)tok * N + nt * TN + ol), "f"(v0), "f"(v1) : "memory");
    }
}

template <int MT, int NW, int F4, int RBN>
static void launch(const torch::Tensor& wp, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& sync, const torch::Tensor& l) {
    const int M = x.size(0);
    constexpr int MP = MT * 8, NKG = NW / RBN, KTC = NKG * F4, XRS = KTC * 128 + 16, TN = 8 * RBN, S = 128 / KTC;
    TORCH_CHECK(M <= MP, "rtc: shape");
    const int smem = ((MP * XRS + 127) & ~127) + NKG * MP * TN * 4 + 256 + MP * TN * 4 + 128 + NW * F4 * 1536;
    auto kern = rtc<MT, NW, F4, RBN>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    kern<<<(256 / TN) * S, NW * 32 + 64, smem, at::cuda::getCurrentCUDAStream()>>>((const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
        out.data_ptr<float>(), M, sync.data_ptr<int>(), (const int2*)l.data_ptr());
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "rtc launch: ", cudaGetErrorString(err));
}

}  // namespace rc

// rtc: router m 2..32 on the rc pack, 16 warps, 2 pack tiles per warp. cfg 4: MT 1, TN 32, S 16 (m <= 8); cfg 8: MT 2, TN 64,
// S 32 (m <= 16); cfg 6: MT 4, TN 64, S 32 (m <= 32).
void rtc_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor sync, torch::Tensor l, int64_t cfg) {
    const int M = x.size(0);
    TORCH_CHECK(M >= 1 && M <= 32 && x.size(1) == 8192 && out.size(1) == 256 && x.is_contiguous(), "rtc: shape");
    if (cfg == 4) rc::launch<1, 16, 2, 4>(wp, x, out, sync, l);
    else if (cfg == 8) rc::launch<2, 16, 2, 8>(wp, x, out, sync, l);
    else if (cfg == 6) rc::launch<4, 16, 2, 8>(wp, x, out, sync, l);
    else TORCH_CHECK(false, "rtc: cfg");
}
"""
_RC_CPP = """void rtc_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor sync, torch::Tensor l, int64_t cfg);"""

# ===================================================================================================================
# s31j: lossless 24-bit router format (hi + lo BF16 split, both as imm12 elements; lo's exponent relative to hi's)
#   hi: sign | e_hi in [112, 127] after an exact 2^5 scale (kernels multiply by 2^-5) -> imm12 window
#   L': sign_lo | e' = 127 - t, t = e_hi(decoded) - 8 - e_lo in [0, 15]; lo = L' + (hi & 0x7f80) - 0x4380 (per 16-bit lane)
#   ~200 weights per matrix fall outside (|hi| < 2^-20, lo == 0): their exact difference (hi + lo) - decoded (fp32,
#   checked exact) is in per-CTA correction lists (32 slots per CTA) applied by a helper warp.
#   Layout (rtc): [32 row blocks of 8 outputs][128 k-tiles][3 x 32 lanes x 16 B] in mma A-fragment order
#   (rows g = hi, g + 8 = lo of output 8 rb + g).
_RC_SC = 5
_RC_T0 = 0x38383838


def _rc_split(w32):
    hi = w32.to(torch.bfloat16)
    lo = (w32 - hi.float()).to(torch.bfloat16)
    return hi, lo


def _rc_bits(b):
    return b.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF


_RC_PERM = (0, 2, 3, 1, 5, 4, 6)   # [rb, g, kt, kk, khalf, t4, pair] -> [rb, kt, kk, g, t4, khalf, pair]


def _rc_shape(n, k):
    return n // 8, k // 64, (n // 8, 8, k // 64, 4, 2, 4, 2)


def _encode(n, k, hoff, hlow, hs, loff, llow, ls):
    """Element fields [n, k] -> rc byte layout."""
    # element arrays [n, k]: reorder to [rb, kt, kk, g, t4, khalf, pair]
    perm = _RC_PERM
    A, B, shp = _rc_shape(n, k)
    def R(a):
        return a.reshape(shp).permute(perm).contiguous().view(A, B, 4, 32, 2, 2)  # .., lane, khalf, pair
    Hoff, Hlow, Hs = R(hoff), R(hlow), R(hs)
    Loff, Llow, Ls = R(loff), R(llow), R(ls)
    # dec8 elements: A0,A1 = hi kh0 p0,p1; A2,A3 = L' kh0; B0,B1 = hi kh1; B2,B3 = L' kh1
    def el(H, L):   # -> [..., 8] in order A0..A3, B0..B3
        return torch.stack([H[..., 0, 0], H[..., 0, 1], L[..., 0, 0], L[..., 0, 1],
                            H[..., 1, 0], H[..., 1, 1], L[..., 1, 0], L[..., 1, 1]], -1)
    off, low, sg = el(Hoff, Loff), el(Hlow, Llow), el(Hs, Ls)
    # low bytes: L.x = A0..A3, L.y = B0..B3 -> 8 bytes per kk
    lowb = low.to(torch.uint8)                                            # [rb, kt, kk, lane, 8]
    # code word byte j: offA_j | sB_{j-1} << 3 | offB_j << 4 | sA_j << 7
    oA, oB, sA, sB = off[..., :4], off[..., 4:], sg[..., :4], sg[..., 4:]
    sBm = torch.roll(sB, 1, dims=-1)
    cb = oA | (sBm << 3) | (oB << 4) | (sA << 7)                          # [rb, kt, kk, lane, 4]
    word = (cb[..., 0] | (cb[..., 1] << 8) | (cb[..., 2] << 16) | (cb[..., 3] << 24))
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32).view(torch.uint8).view(A, B, 4, 32, 4)
    q0 = lowb[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(A, B, 32, 16)
    q1 = lowb[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(A, B, 32, 16)
    q2 = word.permute(0, 1, 3, 2, 4).reshape(A, B, 32, 16)
    return torch.stack([q0, q1, q2], 2).contiguous().view(-1)               # [A][B][3][32][16]


def _rc_pack(w32):
    """FP32 [256, 8192] -> dict(wp uint8 [6 MB], exc (o, k, delta fp32) lists)."""
    n, k = w32.shape
    hi, lo = _rc_split(w32)
    hb, lb = _rc_bits(hi), _rc_bits(lo)
    he, le = (hb >> 7) & 0xFF, (lb >> 7) & 0xFF
    hs, ls = hb >> 15, lb >> 15
    hes = he + _RC_SC
    hin = (he > 0) & (hes >= 112) & (hes <= 127)
    # hi element (12 bits): off3, sign, low byte; out-of-window hi decodes to +-2^(112-127) (scaled)
    hoff = torch.where(hin, (hes >> 1) - 56, torch.zeros_like(hes))
    hlow = torch.where(hin, ((hes & 1) << 7) | (hb & 0x7F), torch.zeros_like(hb))
    hde = torch.where(hin, he, torch.full_like(he, 112 - _RC_SC))     # decoded hi exponent (unscaled)
    t = hde - 8 - le                                              # lo relative to the decoded hi exponent
    lin = (le > 0) & (t >= 0) & (t <= 15)
    ok = hin & lin
    # exceptions: candidate A keeps lo exact relative to the decoded hi (t in range); candidate B decodes lo with
    # mantissa 0 (t = 15 if hi is in the window, else 0). Per weight the first candidate whose decoded hi + lo is exact
    # in fp32 and whose correction (hi + lo) - dec is a single exact fp32 value wins (else B with two corrections)
    tB = torch.where(ok, t, torch.where(hin, torch.full_like(t, 15), torch.zeros_like(t)))
    tA = torch.where(lin, t, tB)
    def lofields(tc, keep):
        ep = 127 - tc
        return (ep >> 1) - 56, torch.where(keep, ((ep & 1) << 7) | (lb & 0x7F), (ep & 1) << 7)
    true = hi.double() + lo.double()
    def trial(tc, keep):
        loff, llow = lofields(tc, keep)
        pk = {"wp": _encode(n, k, hoff, hlow, hs, loff, llow, ls), "n": n, "k": k}
        hd, ld = _rc_unpack(pk)
        h_, l_ = hd.double() * 2.0 ** -_RC_SC, ld.double() * 2.0 ** -_RC_SC
        dsum = h_ + l_
        good = (dsum.float().double() == dsum) & ((true - dsum).float().double() == true - dsum)
        return good
    gA = trial(tA, lin)
    useA = gA & ~ok
    tc = torch.where(useA, tA, tB)
    keep = ok | (useA & lin)
    loff, llow = lofields(tc, keep)
    wp = _encode(n, k, hoff, hlow, hs, loff, llow, ls)
    pk = {"wp": wp, "n": n, "k": k}
    hd, ld = _rc_unpack(pk)                                                   # decoded (scaled) bf16
    dec = (hd.double() + ld.double()) * 2.0 ** -_RC_SC
    bad = dec != true
    assert not bool((bad & ok).any()), "in-window weight decoded wrong"
    hs_, ls_ = (hd.double() * 2.0 ** -_RC_SC), (ld.double() * 2.0 ** -_RC_SC)
    assert bool(((hs_ == hi.double()) & (ls_ == lo.double()))[ok].all()), "hi/lo not exact"
    o_, k_ = bad.nonzero(as_tuple=True)
    dsum = (hd.double() * 2.0 ** -_RC_SC).float().double() + (ld.double() * 2.0 ** -_RC_SC).float().double()
    assert torch.equal(dsum.float().double(), dsum), "rc: decoded hi + lo not exact in fp32"
    dh = (hi.double() - hd.double() * 2.0 ** -_RC_SC)[o_, k_]
    dl = (lo.double() - ld.double() * 2.0 ** -_RC_SC)[o_, k_]
    one = (dh + dl).float().double() == dh + dl
    for v in (dh, dl):
        if not torch.equal(v.float().double(), v):
            raise RuntimeError("rc: correction not exact in fp32")
    two = ~one
    o_ = torch.cat([o_[one], o_[two], o_[two]]); k_ = torch.cat([k_[one], k_[two], k_[two]])
    d32 = torch.cat([(dh + dl)[one], dh[two], dl[two]]).float()
    pk["exc"] = (o_, k_, d32)
    return pk


def _rc_unpack(pk):
    """Exact torch emulation of the kernel decode -> (hi, lo) scaled BF16 [n, k]."""
    n, k = pk["n"], pk["k"]
    perm = _RC_PERM
    A, B, shp = _rc_shape(n, k)
    a = pk["wp"].view(A, B, 3, 32, 16)
    L = a[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(A, B, 32, 4, 8).permute(0, 1, 3, 2, 4).to(torch.int64)  # A B C lane 8
    w = a[:, :, 2].contiguous().view(torch.int32).view(A, B, 32, 4).permute(0, 1, 3, 2).to(torch.int64) & 0xFFFFFFFF
    M = 0x87878787
    hA = (w & M) | _RC_T0
    tt = ((w >> 4) | (w << 28)) & 0xFFFFFFFF
    hB = (tt & M) | _RC_T0
    hib = torch.stack([(hA >> (8 * j)) & 0xFF for j in range(4)] + [(hB >> (8 * j)) & 0xFF for j in range(4)], -1)
    v = (hib << 8) | L                                                    # 16-bit elements A0..A3 B0..B3
    hi = torch.stack([v[..., 0], v[..., 1], v[..., 4], v[..., 5]], -1)    # kh0 p0 p1, kh1 p0 p1
    lp = torch.stack([v[..., 2], v[..., 3], v[..., 6], v[..., 7]], -1)
    lo = (lp + (hi & 0x7F80) - 0x4380) & 0xFFFF                           # lane-exact (asserted in range below)
    assert bool(((lp + (hi & 0x7F80) - 0x4380) >= 0).all()) and bool(((lp + (hi & 0x7F80) - 0x4380) < 65536).all())
    def back(e):   # [rb, kt, kk, lane(g,t4), (khalf, pair)] -> [n, k]
        inv = [perm.index(i) for i in range(7)]
        e = e.view(A, B, 4, 8, 4, 2, 2).permute(*inv).contiguous().view(n, k)
        return torch.where(e >= 2 ** 15, e - 2 ** 16, e).to(torch.int16).view(torch.bfloat16)
    return back(hi), back(lo)


def _rc_cta_lists(pk, TN, KTC, CAP=32):
    """Correction list per rtc CTA (nt, split), CTA index nt * S + split: int32 [G * 32, 2] slots {o << 13 | k, delta}
    (o << 13 | k = -1: empty). Returns None if a CTA has more than 32 entries."""
    o_, k_, d = pk["exc"]
    S = 128 // KTC
    G = (256 // TN) * S
    cta = (o_ // TN) * S + (k_ // 64) // KTC
    order = torch.argsort(cta * 10 ** 7 + o_ * 8192 + k_)
    cta, o_, k_, d = cta[order], o_[order], k_[order], d[order]
    cnt = torch.bincount(cta, minlength=G)
    if int(cnt.max()) > CAP:
        return None
    start = torch.cumsum(cnt, 0) - cnt
    slot = cta * CAP + torch.arange(cta.numel(), device=d.device) - start[cta]
    ents = torch.zeros(G * CAP, 2, dtype=torch.int64, device=d.device)
    ents[:, 0] = -1
    ents[slot, 0] = (o_ << 13) | k_
    ents[slot, 1] = d.view(torch.int32).to(torch.int64)
    return ents.to(torch.int32).contiguous()


_OZ_CUDA = _CU_HEAD + _wg(True, 32) + r"""
// oz: o projection (N 8192, K 1024) for m <= 32 on the 12-bit pack (the pack12 chunk format, chunks reordered per CTA).
// CTA = 64 rows x full K, 128 CTAs. Thread 0 issues all 8 stages up front (per stage: one 3D TMA x box [2 kc][MP tok][128 B]
// SW128 + one 12 KB bulk copy of the 4 row groups' chunks), one mbarrier per stage. Warps 0..3 (row group = warp) decode
// (dec8, 7 ops / 8 weights) and run mma.sync m16n8k16 (A = decoded W, B = x by ldmatrix), FP32 accumulators, full K per warp.
// Warps 4..7 apply the exact exception corrections (weights outside the 16-binade window) from a per-(row group, stage)
// list: corD += -d*x, corE += e*x (d = in-window decode of the stored bits, e = true weight), lane = token, into a smem
// array in the consumer's C-fragment layout; the consumer adds corD then corE (exact for one-hot power-of-two x) before
// the single bf16 rounding. The k-block order is rotated per CTA so that the last stages hold no exception (the helpers
// finish while the consumers still stream).
namespace oz_ns {
constexpr int OZ_WG_MIN = 4, OZ_ST_MIN = 4;   // NT >= 4 (m 25..32): wgmma consumers; staged 128-byte row stores
struct Rot { unsigned char r[128]; };   // per-CTA k-block rotation: stage i holds k-block (i + r[b]) & 7

template <int NT>
__global__ void __launch_bounds__(384, 1) oz_k(const uint8_t* __restrict__ wp, const int* __restrict__ exl, __nv_bfloat16* __restrict__ out,
                                              int M, int N, u32 T0, float osc, const __grid_constant__ Rot rot, const __grid_constant__ CUtensorMap tx) {
    constexpr int NST = 8, WST = 12288, MP = NT * 8, XST = MP * 256;
    extern __shared__ uint8_t smraw[];
    uint8_t* sm = smraw + (((smem_u32(smraw) + 1023) & ~1023u) - smem_u32(smraw));
    const u32 xs = smem_u32(sm), ws = xs + NST * XST, exs = ws + NST * WST, bars = exs + 512;
    float* cors = reinterpret_cast<float*>(sm + NST * XST + NST * WST + 512 + 128);   // [4 rg][corD, corE][NT*4][32]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int b = blockIdx.x;
    if (tid == 0) {
        for (int i = 0; i < NST; i++) mbar_init(bars + 8 * i, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        const uint8_t* src = wp + (size_t)b * NST * WST;
        const int ro = rot.r[b];
        for (int s = 0; s < NST; s++) {
            mbar_expect_tx(bars + 8 * s, WST + XST + (s == 0 ? 512 : 0));
            if (s == 0) bulk(exs, exl + b * 128, 512, bars);
            tma3d(xs + s * XST, &tx, 2 * ((s + ro) & 7), bars + 8 * s);
            bulk(ws + s * WST, src + (size_t)s * WST, WST, bars + 8 * s);
        }
    }
    __syncthreads();
    if (warp >= 8) {
        // exception helper for row group rg, lane = token
        const int rg = warp - 8;
        float* cd = cors + rg * NT * 4 * 64;
        for (int i = lane; i < NT * 4 * 64; i += 32) cd[i] = 0.f;
        mbar_wait(bars, 0);
        const int ex = *reinterpret_cast<const int*>(sm + (exs - xs) + rg * 128 + lane * 4);
        const u32 vm = __ballot_sync(~0u, (ex >> 14) & 1);    // bit 4s+i: entry i of stage s
        if (!vm) return;
        const int tok = lane;
#pragma unroll 1
        for (int s = 0; s < NST; s++) {
            if (!((vm >> (4 * s)) & 15)) continue;
            mbar_wait(bars + 8 * s, 0);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                if (!((vm >> (4 * s + i)) & 1)) continue;
                const u32 en = (u32)__shfl_sync(~0u, ex, 4 * s + i);   // k | r << 10 | 1 << 14 | e bf16 bits << 16
                if (tok < MP) {
                    const int k = en & 1023, r = (en >> 10) & 15, kc = (k >> 6) & 1, kk = k & 63;
                    const u32 eb = en >> 16;
                    const float e = __uint_as_float(eb << 16), d = __uint_as_float(((eb & 0x8000u) | ((T0 & 0xFFu) << 8)) << 16);
                    const float xf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                        sm + s * XST + kc * (MP * 128) + tok * 128 + (((kk >> 3) ^ (tok & 7)) << 4) + (kk & 7) * 2));
                    const int idx = ((tok >> 3) * 4 + (r >> 3) * 2 + (tok & 1)) * 32 + (r & 7) * 4 + ((tok & 7) >> 1);
                    cd[idx] = fmaf(-d, xf, cd[idx]);
                    cd[NT * 4 * 32 + idx] = fmaf(e, xf, cd[NT * 4 * 32 + idx]);
                }
            }
        }
        __syncwarp();
        asm volatile("bar.arrive %0, 64;" :: "r"(1 + rg) : "memory");
        return;
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    bool hasx = false;
    const int rg = warp & 3, hh = warp >> 2;
    if constexpr (NT >= OZ_WG_MIN) {
    const u32 wl = ws + rg * 3072 + lane * 48;
    uint4 a0[4], a1[4];
    auto dec = [&](int s, int kc, uint4 (&a)[4]) {
        const u32 sl = wl + s * WST + kc * 1536;
        const uint4 q0 = lds128(sl), q1 = lds128(sl + 16), q2 = lds128(sl + 32);
        a[0] = dec8(make_uint2(q0.x, q0.y), q2.x, T0); a[1] = dec8(make_uint2(q0.z, q0.w), q2.y, T0);
        a[2] = dec8(make_uint2(q1.x, q1.y), q2.z, T0); a[3] = dec8(make_uint2(q1.z, q1.w), q2.w, T0);
    };
    auto mm = [&](int s, int kc, uint4 (&a)[4]) {
        const u64 dx = desc_sw128(xs + s * XST + kc * (MP * 128));
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; kk++) Wg<NT * 8>::mma(&acc[0][0], a[kk], dx + (u64)((kk * 32) >> 4), 1);
        wg_commit();
    };
#pragma unroll
    for (int s = 0; s < NST; s++) {
        mbar_wait(bars + 8 * s, 0);
        if (s == 0) hasx = __any_sync(~0u, (*reinterpret_cast<const int*>(sm + (exs - xs) + rg * 128 + lane * 4) >> 14) & 1);
        if (s >= 2) wg_wait<1>();
        if (s & 1) { dec(s, hh, a1); mm(s, hh, a1); } else { dec(s, hh, a0); mm(s, hh, a0); }
    }
    wg_wait<0>();
    } else {
    const u32 wl = ws + rg * 3072 + lane * 48;
    const int lt = lane & 7, lb = (lane >> 3) & 1;   // ldmatrix: token lt (+8j), k block lb (+2kk), SW128 xor with lt
#pragma unroll
    for (int s2 = 0; s2 < NST / 2; s2++) {
        const int s = 2 * s2 + hh;
        mbar_wait(bars + 8 * s, 0);
        if (s2 == 0) hasx = __any_sync(~0u, (*reinterpret_cast<const int*>(sm + (exs - xs) + rg * 128 + lane * 4) >> 14) & 1);
#pragma unroll
        for (int kc = 0; kc < 2; kc++) {
            const u32 sl = wl + s * WST + kc * 1536;
            const uint4 q0 = lds128(sl), q1 = lds128(sl + 16), q2 = lds128(sl + 32);
            uint4 a[4];
            a[0] = dec8(make_uint2(q0.x, q0.y), q2.x, T0); a[1] = dec8(make_uint2(q0.z, q0.w), q2.y, T0);
            a[2] = dec8(make_uint2(q1.x, q1.y), q2.z, T0); a[3] = dec8(make_uint2(q1.z, q1.w), q2.w, T0);
            const u32 xk = xs + s * XST + kc * (MP * 128);
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    u32 bb[2];
                    ldsm_x2(bb, xk + (j * 8 + lt) * 128 + (((2 * kk + lb) ^ lt) << 4));
                    mma16816(acc[j], a[kk], bb[0], bb[1]);
                }
            }
        }
    }
    }
    {   // half 1 -> half 0 (FP32, fixed order)
        float* xb = cors + 4 * NT * 4 * 64 + NT * 8 * 32 + rg * NT * 4 * 32;
        if (hh) {
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int q = 0; q < 4; q++) xb[(j * 4 + q) * 32 + lane] = acc[j][q];
            asm volatile("bar.arrive %0, 64;" :: "r"(6 + rg) : "memory");
            return;
        }
        asm volatile("bar.sync %0, 64;" :: "r"(6 + rg) : "memory");
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[j][q] += xb[(j * 4 + q) * 32 + lane];
    }
    if (hasx) {
        asm volatile("bar.sync %0, 64;" :: "r"(1 + warp) : "memory");
        const float* cw = cors + warp * NT * 4 * 64;
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                acc[j][q] += cw[(j * 4 + q) * 32 + lane];
                acc[j][q] += cw[NT * 4 * 32 + (j * 4 + q) * 32 + lane];
            }
    }
    if constexpr (NT >= OZ_ST_MIN) {
    const bool ev = !(g & 1);
    const u32 otile = smem_u32(cors + 4 * NT * 4 * 64);   // [MP tok][64 rows] bf16, 128-byte rows, 16-byte chunks xor-swizzled by tok & 7
    const int rl = warp * 16 + (g & ~1);
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const float c0 = acc[j][0] * osc, c1 = acc[j][1] * osc, c2 = acc[j][2] * osc, c3 = acc[j][3] * osc;
        const float r0 = __shfl_xor_sync(~0u, ev ? c1 : c0, 4), r1 = __shfl_xor_sync(~0u, ev ? c3 : c2, 4);
        const int tk = j * 8 + 2 * t + (ev ? 0 : 1);
        const __nv_bfloat162 lo = ev ? __floats2bfloat162_rn(c0, r0) : __floats2bfloat162_rn(r0, c1);
        const __nv_bfloat162 hi = ev ? __floats2bfloat162_rn(c2, r1) : __floats2bfloat162_rn(r1, c3);
        const u32 rb = otile + tk * 128 + (rl & 7) * 2;
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(rb + ((((rl >> 3)) ^ (tk & 7)) << 4)), "r"(*reinterpret_cast<const u32*>(&lo)) : "memory");
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(rb + ((((rl >> 3) + 1) ^ (tk & 7)) << 4)), "r"(*reinterpret_cast<const u32*>(&hi)) : "memory");
    }
    asm volatile("bar.sync 5, 128;" ::: "memory");
    for (int q = tid; q < M * 8; q += 128) {
        const int tk = q >> 3, c = q & 7;
        uint4 v;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(otile + tk * 128 + ((c ^ (tk & 7)) << 4)));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(out + (size_t)tk * N + b * 64 + c * 8), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
    } else {
    const bool ev = !(g & 1);
    const int row = b * 64 + warp * 16 + (g & ~1);
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const float c0 = acc[j][0] * osc, c1 = acc[j][1] * osc, c2 = acc[j][2] * osc, c3 = acc[j][3] * osc;
        const float r0 = __shfl_xor_sync(~0u, ev ? c1 : c0, 4), r1 = __shfl_xor_sync(~0u, ev ? c3 : c2, 4);
        const int tk = j * 8 + 2 * t + (ev ? 0 : 1);
        const __nv_bfloat162 lo = ev ? __floats2bfloat162_rn(c0, r0) : __floats2bfloat162_rn(r0, c1);
        const __nv_bfloat162 hi = ev ? __floats2bfloat162_rn(c2, r1) : __floats2bfloat162_rn(r1, c3);
        if (tk < M) {
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tk * N + row) = lo;
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tk * N + row + 8) = hi;
        }
    }
    }
}

template <int NT>
static void launch(const torch::Tensor& wp, const torch::Tensor& exl, const Rot& rot, const torch::Tensor& x, torch::Tensor& out, u32 T0, float osc) {
    const int smem = 1024 + 8 * (NT * 8 * 256) + 8 * 12288 + 512 + 128 + 4 * NT * 4 * 64 * 4 + NT * 8 * 128 + 4 * NT * 4 * 32 * 4;
    static bool init = false;
    if (!init) { cudaFuncSetAttribute(oz_k<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
    const int M = x.size(0), N = out.size(1);
    CUtensorMap tx; make_map3d(&tx, x.data_ptr(), M, 1024, NT * 8, 2);
    oz_k<NT><<<N / 64, 384, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)wp.data_ptr(), exl.data_ptr<int>(),
        (__nv_bfloat16*)out.data_ptr(), M, N, T0, osc, rot, tx);
}
}  // namespace oz_ns

void oz_gemm(torch::Tensor wp, torch::Tensor exl, torch::Tensor rt, torch::Tensor x, torch::Tensor out, int64_t T0, double osc) {
    const int M = x.size(0);
    TORCH_CHECK(M >= 1 && M <= 32 && x.size(1) == 1024 && out.size(1) == 8192 && x.is_contiguous() && rt.numel() == 128 && rt.device().is_cpu(), "oz: shape");
    oz_ns::Rot rot; memcpy(rot.r, rt.data_ptr(), 128);
    const int nt = (M + 7) / 8;
    if (nt == 1) oz_ns::launch<1>(wp, exl, rot, x, out, (u32)T0, (float)osc);
    else if (nt == 2) oz_ns::launch<2>(wp, exl, rot, x, out, (u32)T0, (float)osc);
    else if (nt == 3) oz_ns::launch<3>(wp, exl, rot, x, out, (u32)T0, (float)osc);
    else oz_ns::launch<4>(wp, exl, rot, x, out, (u32)T0, (float)osc);
}
"""
_OZ_CPP = """void oz_gemm(torch::Tensor wp, torch::Tensor exl, torch::Tensor rt, torch::Tensor x, torch::Tensor out, int64_t T0, double osc);"""

_UZ_CUDA = _CU_HEAD + r"""
// uz: unpooler 1024-row slice (N 1024, K 4096), m <= 8, on the 12-bit pack (pack12 chunks, reordered per CTA).
// CTA = one pack12 row group (16 rows) x full K, 64 CTAs. Thread 0 issues all NST stages up front (per stage: one 3D TMA x box
// [CPS chunks][8 tok][128 B] SW128 + one bulk copy of the CPS chunks), one mbarrier per stage. Consumer warp w (CW warps) takes
// chunk w % CPS of stages w / CPS + SPW * i: dec8 + ldmatrix + mma.sync m16n8k16 (A = decoded W, B = x; rows >= M of the x box are
// zero-filled), four FP32 accumulators (one per k16 step). Helper warp: exact exception corrections (weights outside the 16-binade
// window) from a per-CTA list, lane = token + 8 * sub (4 entries in parallel): corD += -d*x, corE += e*x in smem. Final: per output,
// the FP32 sum of the CW partials, then + corD, then + corE (exact for one-hot power-of-two x), x oscale, one bf16 rounding.
// The k-block order is rotated per CTA so the last stages hold no exception.
namespace uz_ns {
struct Rot { unsigned char r[64]; };   // per-CTA k-block rotation: stage i holds k-block (i + r[b]) % NST

// exception list per CTA: 36 ints, [0] = count, [4 + i] = kl | r << 12 | exact scaled bf16 << 16 (sorted by stage)
template <int NST, int CW>
__global__ void __launch_bounds__((CW + 1) * 32, 1) uz_k(const uint8_t* __restrict__ wp, const int* __restrict__ exl, __nv_bfloat16* __restrict__ out,
                                                       int M, u32 T0, float osc, const __grid_constant__ Rot rot, const __grid_constant__ CUtensorMap tx) {
    constexpr int CPS = 64 / NST, WST = CPS * 1536, XST = CPS * 1024, N = 1024, SPW = CW / CPS;
    static_assert(CW % CPS == 0 && NST % SPW == 0, "uz: geometry");
    extern __shared__ uint8_t smraw[];
    uint8_t* sm = smraw + (((smem_u32(smraw) + 1023) & ~1023u) - smem_u32(smraw));
    const u32 xs = smem_u32(sm), ws = xs + NST * XST, exs = ws + NST * WST, bars = exs + 256;
    float* red = reinterpret_cast<float*>(sm + NST * XST + NST * WST + 512);   // [CW][8 tok][20]
    float* cor = red + CW * 160;                                                 // [D, E][4 sub][8 tok][20]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int b = blockIdx.x;
    const int ro = rot.r[b];
    if (tid == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int i = 0; i < NST; i++) mbar_init(bars + 8 * i, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int s = 0; s < NST; s++) {
            mbar_expect_tx(bars + 8 * s, XST + (s == 0 ? 144 : 0));
            if (s == 0) bulk(exs, exl + b * 36, 144, bars);
            tma3d(xs + s * XST, &tx, ((s + ro) % NST) * CPS, bars + 8 * s);
        }
    }
    if (warp < CW) {
        const int s0 = warp / CPS, j = warp % CPS;
        const uint8_t* src = wp + (size_t)b * NST * WST + j * 1536 + lane * 16;
        const u32 dst = ws + j * 1536 + lane * 16;
#pragma unroll
        for (int i = 0; i < NST / SPW; i++) {
            const int s = s0 + i * SPW;
#pragma unroll
            for (int q = 0; q < 3; q++) cp16(dst + s * WST + q * 512, src + (size_t)s * WST + q * 512);
            cp_commit();
        }
    }
    __syncthreads();
    if (warp == CW) {
        for (int i = lane; i < 1280; i += 32) cor[i] = 0.f;
        mbar_wait(bars, 0);
        const int* el = reinterpret_cast<const int*>(sm + (exs - xs));
        const int cnt = el[0];
        const int tok = lane & 7, sub = lane >> 3;
        float* cd = cor + sub * 160;
        __syncwarp();
        for (int e0 = 0; e0 < cnt; e0 += 4) {
            const int e = e0 + sub;
            if (e < cnt) {
                const u32 en = (u32)el[4 + e];
                const int kl = en & 4095, r = (en >> 12) & 15, ch = kl >> 6, kk = kl & 63;
                const int s = (ch / CPS - ro + NST) % NST, j = ch % CPS;
                mbar_wait(bars + 8 * s, 0);
                const u32 eb = en >> 16;
                const float ev = __uint_as_float(eb << 16), d = __uint_as_float(((eb & 0x8000u) | ((T0 & 0xFFu) << 8)) << 16);
                const float xf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                    sm + s * XST + j * 1024 + tok * 128 + (((kk >> 3) ^ tok) << 4) + (kk & 7) * 2));
                cd[tok * 20 + r] = fmaf(-d, xf, cd[tok * 20 + r]);
                cd[640 + tok * 20 + r] = fmaf(ev, xf, cd[640 + tok * 20 + r]);
            }
            __syncwarp();
        }
    } else {
        float acc[4][4] = {};
        const int lt = lane & 7, lb = (lane >> 3) & 1;
        const int s0 = warp / CPS, j = warp % CPS;
#pragma unroll
        for (int i = 0; i < NST / SPW; i++) {
            const int s = s0 + i * SPW;
            cp_wait_dyn(NST / SPW - 1 - i);
            __syncwarp();
            mbar_wait(bars + 8 * s, 0);
            const u32 sl = ws + s * WST + j * 1536 + lane * 48;
            const uint4 q0 = lds128(sl), q1 = lds128(sl + 16), q2 = lds128(sl + 32);
            uint4 a[4];
            a[0] = dec8(make_uint2(q0.x, q0.y), q2.x, T0); a[1] = dec8(make_uint2(q0.z, q0.w), q2.y, T0);
            a[2] = dec8(make_uint2(q1.x, q1.y), q2.z, T0); a[3] = dec8(make_uint2(q1.z, q1.w), q2.w, T0);
            const u32 xk = xs + s * XST + j * 1024 + lt * 128;
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                u32 bb[2];
                ldsm_x2(bb, xk + (((2 * kk + lb) ^ lt) << 4));
                mma16816(acc[kk], a[kk], bb[0], bb[1]);
            }
        }
        const int g = lane >> 2, t = lane & 3;
        float* rw = red + warp * 160;
        rw[2 * t * 20 + g] = (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]);
        rw[(2 * t + 1) * 20 + g] = (acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1]);
        rw[2 * t * 20 + g + 8] = (acc[0][2] + acc[1][2]) + (acc[2][2] + acc[3][2]);
        rw[(2 * t + 1) * 20 + g + 8] = (acc[0][3] + acc[1][3]) + (acc[2][3] + acc[3][3]);
    }
    __syncthreads();
    if (tid < 128) {
        const int tok = tid >> 4, row = tid & 15, o = tok * 20 + row;
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < CW; w++) v += red[w * 160 + o];
        const float dd = (cor[o] + cor[160 + o]) + (cor[320 + o] + cor[480 + o]);
        const float ee = (cor[640 + o] + cor[800 + o]) + (cor[960 + o] + cor[1120 + o]);
        v += dd;
        v += ee;
        if (tok < M) out[(size_t)tok * N + b * 16 + row] = __float2bfloat16_rn(v * osc);
    }
}

}  // namespace uz_ns

void uz_gemm(torch::Tensor wp, torch::Tensor exl, torch::Tensor rt, torch::Tensor x, torch::Tensor out, int64_t T0, double osc) {
    constexpr int NST = 8, CW = 16, CPS = 64 / NST;
    const int M = x.size(0);
    TORCH_CHECK(M >= 1 && M <= 8 && x.size(1) == 4096 && out.size(1) == 1024 && x.is_contiguous() && rt.numel() == 64 && rt.device().is_cpu(), "uz: shape");
    uz_ns::Rot rot; memcpy(rot.r, rt.data_ptr(), 64);
    const int smem = 1024 + NST * CPS * (1536 + 1024) + 512 + (CW * 160 + 1280) * 4;
    static bool init = false;
    if (!init) { cudaFuncSetAttribute(uz_ns::uz_k<NST, CW>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
    CUtensorMap tx; make_map3d(&tx, x.data_ptr(), M, 4096, 8, CPS);
    uz_ns::uz_k<NST, CW><<<64, (CW + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)wp.data_ptr(), exl.data_ptr<int>(),
        (__nv_bfloat16*)out.data_ptr(), M, (u32)T0, (float)osc, rot, tx);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "uz launch: ", cudaGetErrorString(err));
}
"""
_UZ_CPP = """void uz_gemm(torch::Tensor wp, torch::Tensor exl, torch::Tensor rt, torch::Tensor x, torch::Tensor out, int64_t T0, double osc);"""


_G24_CUDA = _CU_HEAD + r"""
namespace g24 {
__device__ __forceinline__ uint4 ldw16(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ uint2 ldw8(const void* p) {
  uint2 v; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
__device__ __forceinline__ uint4 ldx16(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ float bl(u32 u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bh(u32 u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ u32 lofix(u32 l, u32 h) { u32 r; asm("{\n.reg .b32 t;\nand.b32 t, %2, 0x7f807f80;\nadd.u32 t, t, %1;\nsub.u32 %0, t, 0x43804380;\n}" : "=r"(r) : "r"(l), "r"(h)); return r; }
// load NG = 2 groups of 8 low bytes (16 B) and 2 code words from p (lows) / q (codes)
template <int NG> __device__ __forceinline__ void ldg(u32* L, u32* C, const uint8_t* p, const uint8_t* q) {
  static_assert(NG == 2, "g24: NG");
  const uint4 l = ldw16(p); L[0] = l.x; L[1] = l.y; L[2] = l.z; L[3] = l.w; const uint2 c = ldw8(q); C[0] = c.x; C[1] = c.y;
}

template <int K, int KPT, int RS, int R>
__global__ void __launch_bounds__(RS * (K / KPT), 1) g24k(const uint8_t* __restrict__ wp, const int4* __restrict__ exl,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ out, u32 T0h, u32 T0l, float osc) {
  constexpr int TPR = K / KPT, NT = RS * TPR, NG = KPT / 8, NW = NT / 32, WPR = TPR / 32, RB = K * 3, RC = RS * R;
  static_assert(TPR % 32 == 0 && NG == 2, "g24: cfg");
  __shared__ float red[NW][R];
  __shared__ float cor[RC];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int rs = tid / TPR, tk = tid % TPR;
  const int b = blockIdx.x;
  int4 en = make_int4(0, 0, 0, 0);
  if (wid == NW - 1) en = exl[b * 32 + lane];
  const uint8_t* base = wp + ((size_t)b * RC + rs * R) * RB;
  u32 Lh[R][2 * NG], Ch[R][NG], Ll[R][2 * NG], Cl[R][NG], Xw[4 * NG];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const uint8_t* rp = base + r * RB;
    ldg<NG>(Lh[r], Ch[r], rp + tk * KPT, rp + 2 * K + tk * (KPT / 2));
    ldg<NG>(Ll[r], Cl[r], rp + K + tk * KPT, rp + 2 * K + K / 2 + tk * (KPT / 2));
  }
#pragma unroll
  for (int g = 0; g < NG; ++g) { const uint4 q = ldx16(X + (size_t)tk * KPT + 8 * g); Xw[4 * g] = q.x; Xw[4 * g + 1] = q.y; Xw[4 * g + 2] = q.z; Xw[4 * g + 3] = q.w; }
  float ce = 0.f; int re = 0;
  if (wid == NW - 1) {
    const float xf = __uint_as_float((u32)(*reinterpret_cast<const unsigned short*>(X + (en.x & 8191))) << 16);
    ce = fmaf(__int_as_float(en.y), xf, __int_as_float(en.z) * xf);
    re = en.x >> 13;
  }
  float v[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float s = 0.f;
#pragma unroll
    for (int g = 0; g < NG; ++g) {
      const uint4 h = dec8(make_uint2(Lh[r][2 * g], Lh[r][2 * g + 1]), Ch[r][g], T0h);
      uint4 l = dec8(make_uint2(Ll[r][2 * g], Ll[r][2 * g + 1]), Cl[r][g], T0l);
      l.x = lofix(l.x, h.x); l.y = lofix(l.y, h.y); l.z = lofix(l.z, h.z); l.w = lofix(l.w, h.w);
      const u32 hw[4] = {h.x, h.y, h.z, h.w}, lw[4] = {l.x, l.y, l.z, l.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float x0 = bl(Xw[4 * g + j]), x1 = bh(Xw[4 * g + j]);
        s = fmaf(bl(hw[j]), x0, s); s = fmaf(bl(lw[j]), x0, s);
        s = fmaf(bh(hw[j]), x1, s); s = fmaf(bh(lw[j]), x1, s);
      }
    }
    v[r] = s;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float s = v[r];
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) red[wid][r] = s;
  }
  if (wid == NW - 1) {
#pragma unroll
    for (int r = 0; r < RC; ++r) {
      float s = re == r ? ce : 0.f;
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (lane == 0) cor[r] = s;
    }
  }
  __syncthreads();
  if (tid < RC) {
    const int q = tid / R, r = tid % R;
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < WPR; ++i) s += red[q * WPR + i][r];
    out[b * RC + tid] = (s + cor[tid]) * osc;
  }
}
}  // namespace g24

// router m = 1: K 8192, KPT 16 (512 threads), one row per CTA (256 CTAs)
void g24_gemm(torch::Tensor wp, torch::Tensor exl, torch::Tensor x, torch::Tensor out, int64_t T0h, int64_t T0l, double osc) {
  const int N = out.size(1), K = x.size(1);
  TORCH_CHECK(x.size(0) == 1 && K == 8192, "g24: shape");
  g24::g24k<8192, 16, 1, 1><<<N, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)wp.data_ptr(), (const int4*)exl.data_ptr(),
      (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>(), (u32)T0h, (u32)T0l, (float)osc);
}
"""
_G24_CPP = "void g24_gemm(torch::Tensor wp, torch::Tensor exl, torch::Tensor x, torch::Tensor out, int64_t T0h, int64_t T0l, double osc);"

def _g24_codes(off, sign):
    n, k = off.shape
    osh = torch.tensor([0, 8, 16, 24, 4, 12, 20, 28], device=off.device, dtype=torch.int64)
    ssh = torch.tensor([7, 15, 23, 31, 11, 19, 27, 3], device=off.device, dtype=torch.int64)
    words = ((off.to(torch.int64).view(n, k // 8, 8) << osh) | (sign.to(torch.int64).view(n, k // 8, 8) << ssh)).sum(-1)
    return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)


def _g24_bf(bits):   # int32 bf16 bit patterns -> float32 values
    return (bits.to(torch.int32) << 16).view(torch.float32)


def _g24_pack(w32, RC):
    """w32 fp32 [N, K] -> 24-bit pack of (hi, lo) = (bf16(w), bf16(w - hi)) + per-CTA exception lists [G * 32] int4
    (k | r << 13, d_hi, d_lo, 0): decoded + d == true (scaled), exactly, for every weight."""
    n, k = w32.shape
    dev = w32.device
    hi = w32.to(torch.bfloat16)
    lo = (w32 - hi.float()).to(torch.bfloat16)
    hb = hi.view(torch.int16).to(torch.int32) & 0xFFFF
    lb = lo.view(torch.int16).to(torch.int32) & 0xFFFF
    e = (hb >> 7) & 0xFF
    hist = torch.bincount(e.flatten(), minlength=256)
    hist[0] = 0
    c16 = torch.stack([hist[s:s + 16].sum() for s in range(1, 240)])
    wlo = int(torch.argmax(c16)) + 1
    ks = (-wlo) % 16
    wlo += ks
    b = wlo >> 1
    assert b % 8 == 0 and wlo + 15 < 255
    es = torch.where(e > 0, e + ks, e)
    inw = (e > 0) & (es >= wlo) & (es <= wlo + 15) & (es < 255)
    sh = (hb >> 15) & 1
    offh = torch.where(inw, (es >> 1) - b, torch.zeros_like(es))
    lowh = torch.where(inw, ((es & 1) << 7) | (hb & 0x7F), torch.zeros_like(hb))
    hdec = (sh << 15) | ((b + offh) << 8) | lowh                          # decoded hi bits (scaled domain)
    el = (lb >> 7) & 0xFF
    esl = torch.where(el > 0, el + ks, el)
    ehd = (hdec >> 7) & 0xFF                                               # decoded hi exponent field
    t = ehd - 8 - esl
    okl = inw & (el > 0) & (t >= 0) & (t <= 15) & (esl < 255)
    sl = (lb >> 15) & 1
    ep = 127 - t                                                           # L' exponent field, window [112, 127] -> base 56
    offl = torch.where(okl, (ep >> 1) - 56, torch.zeros_like(ep))
    lowl = torch.where(okl, ((ep & 1) << 7) | (lb & 0x7F), torch.zeros_like(lb))
    lpd = (sl << 15) | ((56 + offl) << 8) | lowl
    ldec = (lpd + (hdec & 0x7F80) - 0x4380) & 0xFFFF
    hs = hi.float() * 2.0 ** ks
    ls = lo.float() * 2.0 ** ks
    assert torch.equal(hs.double(), hi.double() * 2.0 ** ks) and torch.equal(ls.double(), lo.double() * 2.0 ** ks)
    hd, ld = _g24_bf(hdec), _g24_bf(ldec)
    dh, dl = hs - hd, ls - ld
    assert torch.equal(hd[inw], hs[inw]) and torch.equal(ld[okl], ls[okl])
    exc = ~okl
    if not (torch.equal((hd.double() + dh.double())[exc], hs.double()[exc]) and torch.equal((ld.double() + dl.double())[exc], ls.double()[exc])):
        raise RuntimeError("g24: inexact correction")
    rows = torch.cat([lowh.to(torch.uint8), lowl.to(torch.uint8), _g24_codes(offh, sh).view(torch.uint8).view(n, k // 2),
                      _g24_codes(offl, sl).view(torch.uint8).view(n, k // 2)], dim=1).contiguous().view(-1)
    G = n // RC
    r_, k_ = exc.nonzero(as_tuple=True)
    c_ = r_ // RC
    cnt = torch.bincount(c_, minlength=G)
    if r_.numel() and int(cnt.max()) > 32:
        raise RuntimeError("g24: > 32 exceptions in a CTA")
    order = torch.argsort(c_ * (1 << 40) + r_ * k + k_)
    r_, k_, c_ = r_[order], k_[order], c_[order]
    start = torch.cumsum(cnt, 0) - cnt
    slot = c_ * 32 + torch.arange(r_.numel(), device=dev) - start[c_]
    ex = torch.zeros(G * 32, 4, dtype=torch.int32, device=dev)
    ex[slot, 0] = (k_ | ((r_ % RC) << 13)).to(torch.int32)
    ex[slot, 1] = dh[r_, k_].contiguous().view(torch.int32)
    ex[slot, 2] = dl[r_, k_].contiguous().view(torch.int32)
    T = lambda v: v - (1 << 32) if v >= (1 << 31) else v  # noqa: E731
    return {"wp": rows, "exl": ex.contiguous(), "T0h": T(b * 0x01010101), "T0l": T(56 * 0x01010101),
            "osc": 2.0 ** (-ks)}



_EXT_SRC = {
    "pack12": (_PACK12_CPP, _PACK12_CUDA, ["wx_gemm", "wk11hl_gemm", "wk13y_gemm", "wk13z_gemm"]),
    "skc": (_SKC_CPP, _SKC_CUDA, ["skc_gemm"]),
    "skp": (_SKP_CPP, _SKP_CUDA, ["skp_gemm"]),
    "router": (_ROUTER_CPP, _ROUTER_CUDA, ["rg_gemm", "rtx_gemm", "rt2_gemm"]),
    "small": (_SMALL_CPP, _SMALL_CUDA, ["rdu_gemm", "rgu_gemm", "g12_gemm"]),
    "rc": (_RC_CPP, _RC_CUDA, ["rtc_gemm"]),
    "oz": (_OZ_CPP, _OZ_CUDA, ["oz_gemm"]),
    "uz": (_UZ_CPP, _UZ_CUDA, ["uz_gemm"]),
    "g24": (_G24_CPP, _G24_CUDA, ["g24_gemm"]),
}
_exts = {}


def _ext(name):
    e = _exts.get(name)
    if e is None:
        cpp, cuda, fns = _EXT_SRC[name]
        e = _exts[name] = load_inline("bf16s69a_" + name, cpp_sources=cpp, cuda_sources=cuda, functions=fns,
                                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return e


def _build_extensions():
    """Compile (or load the cached) extensions in parallel threads."""
    errs = []

    def build(name):
        try:
            _ext(name)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    ths = [threading.Thread(target=build, args=(n,)) for n in _EXT_SRC]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if errs:
        raise errs[0]


# ===================================================================================================================
# Launches: _launch(st, layer, n, kind, cfg, m) -> run(x) -> out, with every table lookup, extension function and
# weight copy resolved at prepare time.

def _ext_launch(fn, n, dtype, pre, post):
    """fn(*pre, x, out, *post) with out = empty [m, n] (the CUDA extensions' common signature)."""
    def run(x):
        out = torch.empty((x.shape[0], n), dtype=dtype, device=x.device)
        fn(*pre, x, out, *post)
        return out
    return run


def _launch(st, layer, n, kind, cfg, m):
    bf, f32 = torch.bfloat16, torch.float32
    if kind in ("wx", "wk11hl", "wk13y", "wk13z"):
        pk, e = st["pack"][layer], _ext("pack12")
        if kind == "wx":   # the wx copy is built here, after the checks; setdefault rebuilds (and drops) it for each m 2..8: kept
                           # as measured, since the allocation order is part of the tuned DRAM layout
            rm = pk.setdefault("wp_wx", _wx_layout(_untile12(pk["wp"], pk["n"] // 16, pk["k"] // 64, pk["lt"])))
            return _ext_launch(e.wx_gemm, n, bf, (rm, pk["pl_wx"]), (pk["oscale"], pk["t0"], st["wx_ws"], st["wx_cnt"]))
        if kind == "wk11hl":
            return _ext_launch(e.wk11hl_gemm, n, bf, (pk["wp"], pk["pl_rows32"]), (pk["oscale"], pk["t0"]))
        if kind == "wk13z":
            return _ext_launch(e.wk13z_gemm, n, bf, (pk["wp"], pk["pl13z"]), (pk["oscale"], pk["t0"], pk["fxs"], cfg.get("zv", 0)))
        return _ext_launch(e.wk13y_gemm, n, bf, (pk["wp"], pk["pl13"][cfg["cl"]]), (pk["oscale"], pk["t0"], pk["fxs"], cfg["v"]))
    if kind == "skc":
        c, key = cfg, _skc_key(layer, n, kind, cfg)
        return _ext_launch(_ext("skc").skc_gemm, n, bf, (st["skc_w"][key],),
                           (c["bn"], c["ns"], c["sg"], c["st"], c["fr"], c["asym"], st["skc_ws"], st["skc_cnt"], key[3]))
    if kind == "skp":
        c, key = cfg, _skc_key(layer, n, kind, cfg)
        return _ext_launch(_ext("skp").skp_gemm, n, bf, (st["skc_w"][key],), (c["bn"], c["ks"], c["st"], c["fr"], st["skc_ws"], st["skc_cnt"], key[3]))
    if kind in ("oz", "uz"):
        P = st[kind][layer]
        return _ext_launch(getattr(_ext(kind), kind + "_gemm"), n, bf, (P["wp"], P["exl"], P["rot"]), (P["T0"], P["osc"]))
    if kind in ("rdu", "rgu"):
        return _ext_launch(getattr(_ext("small"), kind + "_gemm"), n, bf, (st["slice"][layer],), ())
    if kind == "g12":
        P = st["g12"][layer]
        return _ext_launch(_ext("small").g12_gemm, n, bf, (P["wp"], P["exl"]), (P["T0"], P["osc"]))
    if kind == "g24":
        P = st["g24"]
        return _ext_launch(_ext("g24").g24_gemm, n, f32, (P["wp"], P["exl"]), (P["T0h"], P["T0l"], P["osc"]))
    if kind == "rg":
        return _ext_launch(_ext("router").rg_gemm, n, f32, (st["router_f32"],), ())
    if kind == "rtx":
        return _ext_launch(_ext("router").rtx_gemm, n, f32, (st["rt2_w"],), (st["rtx_sync"][0 if m <= 8 else 1 if m <= 16 else 2],))
    if kind == "rtc":
        return _ext_launch(_ext("rc").rtc_gemm, n, f32, (st["rc_rc"]["wp"],), (st["rtc_sync"][cfg], st["rc_rc"]["l"][cfg], cfg))
    if kind == "rt2":
        return _ext_launch(_ext("router").rt2_gemm, n, f32, (st["rt2_w"],), (cfg, st["rt2_sync"][cfg]))
    if kind == "cublas":
        wt = st["bf16"][layer].t()
        return lambda x: torch.mm(x, wt)
    if kind == "cublas_t":
        wt = st["bf16_t"][layer]
        return lambda x: torch.mm(x, wt)
    raise RuntimeError(f"unknown kernel {kind}")


def _launch_table(st, layer, n, routes):
    """[None, run(m = 1), ..., run(m = 256), run(any m > 256)] for one (layer, n)."""
    tab = [None] * 258
    for lo, hi, kind, cfg in routes:
        for m in range(lo, hi + 1):
            tab[m] = _launch(st, layer, n, kind, cfg, m)
    if layer == "o":
        wt = st["bf16"]["o"].t()
        tab[257] = lambda x: torch.mm(x, wt)
    else:
        tab[257] = lambda x: torch.cat([tab[min(256, x.shape[0] - i)](x[i:i + 256]) for i in range(0, x.shape[0], 256)])
    return tab


# ===================================================================================================================
# Weight formats (all lossless, same precision)

_PK_LT = 1   # pack12 chunk tile: T = 2^lt chunks of a row group contiguous, row groups adjacent (DRAM locality of the 16-warp streams)


_WXG = 4   # = WXG (CUDA)


def _wx_layout(rm, G=132):
    '''row-major qkv pack -> wx copy: main chunk (b, w, i) (CTA b, warp w, step i < 8) at ((w / WXG) * 8 + i) * G * WXG + b * WXG
    + w % WXG; the 12 remainder row groups stay row-major after the main region.'''
    main = rm[:G * 128 * 1536].view(G, 16 // _WXG, _WXG, 8, 1536).permute(1, 3, 0, 2, 4).contiguous().view(-1)
    return torch.cat([main, rm[G * 128 * 1536:]])


def _tile12(wp, nrg, nct, lt):
    """[nrg x nct chunks of 1536 B] (row-major) -> chunk (rg, c) at ((c >> lt) * nrg + rg) << lt | (c & (2^lt - 1))."""
    T = 1 << lt
    return wp.reshape(nrg, nct // T, T * 1536).transpose(0, 1).contiguous().view(-1)


def _untile12(wp, nrg, nct, lt):
    T = 1 << lt
    return wp.view(nct // T, nrg, T * 1536).transpose(0, 1).contiguous().view(-1)


def _code12(w):
    """The 12-bit element code of a BF16 [N, K] matrix: weights scaled by 2^ks (ks in {0, 1}, exact) so the best 16-binade
    exponent window starts at an even exponent 2b (b a multiple of 8); in-window weights are exactly [sign | b + off3 |
    low byte] (low byte = exponent LSB + 7 mantissa bits). Returns ks, b, inw, sign, off, lowb, dec (decoded in-window
    value, FP32) and true (= w * 2^ks, FP32); out-of-window weights (~inw, e.g. exact zeros) are the exceptions."""
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e = (bits >> 7) & 0xFF
    hist = torch.bincount(e.flatten(), minlength=256)
    hist[0] = 0
    c16 = torch.stack([hist[s:s + 16].sum() for s in range(1, 240)])
    lo = int(torch.argmax(c16)) + 1
    ks = (-lo) % 16
    lo += ks
    b = lo >> 1
    assert b % 8 == 0 and lo + 15 < 255
    es = torch.where(e > 0, e + ks, e)
    inw = (e > 0) & (es >= lo) & (es <= lo + 15) & (es < 255)
    sign = (bits >> 15) & 1
    off = torch.where(inw, (es >> 1) - b, torch.zeros_like(es))
    lowb = torch.where(inw, ((es & 1) << 7) | (bits & 0x7F), torch.zeros_like(bits))
    dec = ((sign << 15) | ((b + off) << 8) | lowb).to(torch.int16).view(torch.bfloat16).float()
    true = w.float() * (2.0 ** ks)
    if not torch.equal(dec.double() + torch.where(inw, torch.zeros_like(true), true - dec).double(), w.double() * (2.0 ** ks)):
        raise RuntimeError("12-bit code: inexact")
    return ks, b, inw, sign, off, lowb, dec, true


def _pack12(w):
    """BF16 [N, K] -> lossless 12-bit pack (_code12; oscale = 2^-ks undoes the scale). Chunks of 1536 B (16 rows x 64 k), stored in
    the _PK_LT chunk-tile order (_tile12; row-major would be [N/16 warps][K/64 chunks]) (each chunk: [4 frag][32 lanes][8 low bytes] + [4 frag][32 lanes][u32 code]). Out-of-window weights (e.g. exact zeros) are
    exceptions (pk["exc"]), applied by the kernels from per-CTA lists (_wx_plist, _rows_plist, _w13_plist)."""
    n, k = w.shape
    ks, b, inw, sign, off, lowb, dec, true = _code12(w)
    exc = ~inw
    nct, nwarp = k // 64, n // 16
    shp = (nwarp, 2, 8, nct, 4, 2, 4, 2)          # warp rhalf g chunk kk khalf t pair
    perm = (0, 3, 4, 2, 6, 5, 1, 7)               # warp chunk kk g t khalf rhalf pair (mma A-fragment order)
    NCH = nwarp * nct
    dev = w.device
    pb = lowb.to(torch.uint8).reshape(shp).permute(perm).contiguous().view(NCH, 4 * 32 * 8)
    po = off.to(torch.int64).reshape(shp).permute(perm).contiguous().view(NCH, 4 * 32, 8)
    ps = sign.to(torch.int64).reshape(shp).permute(perm).contiguous().view(NCH, 4 * 32, 8)
    osh = torch.tensor([0, 8, 16, 24, 4, 12, 20, 28], device=dev)
    ssh = torch.tensor([7, 15, 23, 31, 11, 19, 27, 3], device=dev)
    words = ((po << osh) | (ps << ssh)).sum(-1)
    pw = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).view(torch.uint8).view(NCH, 4 * 32 * 4)
    wsc = (w.float() * (2.0 ** ks)).to(torch.bfloat16)
    assert torch.equal(wsc.double(), w.double() * (2.0 ** ks))
    t0 = b * 0x01010101
    pb = pb.view(NCH, 4, 32, 8).permute(0, 2, 1, 3).reshape(NCH, 32, 32)
    pw = pw.view(NCH, 4, 32, 4).permute(0, 2, 1, 3).reshape(NCH, 32, 16)
    pk = {"wp": _tile12(torch.cat([pb, pw], dim=-1), nwarp, nct, _PK_LT), "lt": _PK_LT,
          "oscale": 2.0 ** (-ks), "t0": t0 - (1 << 32) if t0 >= (1 << 31) else t0, "n": n, "k": k}
    # exceptions (out-of-window weights) as (row, k, exact scaled bf16 bits), for the per-CTA exception lists
    r_, k_ = exc.nonzero(as_tuple=True)
    pk["exc"] = (r_.tolist(), k_.tolist(), (wsc.view(torch.int16).to(torch.int64)[r_, k_] & 0xFFFF).tolist())
    pk["fxs"] = _fx_scale(pk)
    return pk


def _rotations(ncta, nst, hits):
    """Per-CTA k-block rotation ro (stage i holds k-block (i + ro) % nst) leaving the most exception-free last stages
    (stop at the first ro with >= 2); hits = (cta, k-block) of every exception."""
    blocks = [set() for _ in range(ncta)]
    for c, kb in hits:
        blocks[c].add(kb)
    rot = []
    for c in range(ncta):
        best, bf = 0, -1
        for ro in range(nst):
            f = 0
            for i in range(nst - 1, -1, -1):
                if (i + ro) % nst in blocks[c]:
                    break
                f += 1
            if f > bf:
                best, bf = ro, f
            if f >= 2:
                break
        rot.append(best)
    return rot


def _oz_pack(w):
    """o [8192, 1024] -> oz layout: the pack12 chunks (16 rows x 64 k, 1536 B) reordered [cta][stage][row group][kc], with
    the k-block order rotated per CTA so that the last stages hold no exception where possible; per (row group, stage) up to
    4 exception entries k | r << 10 | 1 << 14 | exact scaled bf16 << 16 (more -> RuntimeError: the route falls back)."""
    pk = _pack12(w)
    n, k = w.shape
    if (n, k) != (8192, 1024):
        raise RuntimeError("oz: shape")
    r_, k_, v_ = pk["exc"]
    rot = _rotations(128, 8, [(r // 64, kk // 128) for r, kk in zip(r_, k_)])
    v = _untile12(pk["wp"], n // 16, k // 64, pk["lt"]).view(128, 4, 8, 2, 1536)
    idx = torch.tensor([[(i + ro) % 8 for i in range(8)] for ro in rot], device=w.device)
    v = torch.stack([v[c][:, idx[c]] for c in range(128)])
    wp = v.permute(0, 2, 1, 3, 4).contiguous().view(-1)
    ex = torch.zeros(n // 16, 8, 4, dtype=torch.int64)
    cnt = {}
    for r, kk, vv in zip(r_, k_, v_):
        key = (r // 16, (kk // 128 - rot[r // 64]) % 8)
        c = cnt.get(key, 0)
        if c >= 4:
            raise RuntimeError("oz: more than 4 exceptions in one (row group, k-block)")
        ex[key[0], key[1], c] = kk | ((r % 16) << 10) | (1 << 14) | (vv << 16)
        cnt[key] = c + 1
    ex = ex.view(n // 16, 32)
    ex = torch.where(ex >= 2 ** 31, ex - 2 ** 32, ex).to(torch.int32).to(w.device)
    return {"wp": wp, "exl": ex, "rot": torch.tensor(rot, dtype=torch.uint8), "T0": int(pk["t0"]), "osc": float(pk["oscale"])}


_UZ_NST = 8


def _uz_pack(w):
    """unpooler slice [1024, 4096] -> uz layout: the pack12 chunks of row group b (= CTA b) reordered [b][stage][chunk] with the
    k-block order rotated per CTA so the last stages hold no exception where possible; per-CTA exception lists of 36 int32
    ([0] = count, [4 + i] = k | row << 12 | exact scaled bf16 << 16, sorted by stage; more than 32 -> RuntimeError: fallback)."""
    pk = _pack12(w)
    n, k = w.shape
    if (n, k) != (1024, 4096):
        raise RuntimeError("uz: shape")
    NST = _UZ_NST
    CPS = 64 // NST
    r_, k_, v_ = pk["exc"]
    rot = _rotations(64, NST, [(r // 16, kk // 64 // CPS) for r, kk in zip(r_, k_)])
    v = _untile12(pk["wp"], n // 16, k // 64, pk["lt"]).view(64, NST, CPS, 1536)
    idx = torch.tensor([[(i + rot[c]) % NST for i in range(NST)] for c in range(64)], device=w.device)
    wp = torch.stack([v[c][idx[c]] for c in range(64)]).contiguous().view(-1)
    ents = [[] for _ in range(64)]
    for r, kk, vv in zip(r_, k_, v_):
        c = r // 16
        ents[c].append(((kk // 64 // CPS - rot[c]) % NST, kk | ((r % 16) << 12) | (vv << 16)))
    ex = torch.zeros(64, 36, dtype=torch.int64)
    for c in range(64):
        e = sorted(ents[c])
        if len(e) > 32:
            raise RuntimeError(f"uz: {len(e)} exceptions in one CTA")
        ex[c, 0] = len(e)
        for i, (_, en) in enumerate(e):
            ex[c, 4 + i] = en
    ex = torch.where(ex >= 2 ** 31, ex - 2 ** 32, ex).to(torch.int32).to(w.device).view(-1)
    return {"wp": wp, "exl": ex, "rot": torch.tensor(rot, dtype=torch.uint8), "T0": int(pk["t0"]), "osc": float(pk["oscale"])}


def _g12_pack(w, RC=2):
    """[N, K] -> g12 layout: row-major rows of [K low bytes][K / 8 u32 code words] (the pack12 element code, elements = 8
    consecutive k; same window / scale as _pack12) + per-CTA (RC rows) exception lists [N / RC * 32] int2 (k | row << 13,
    e - d as FP32 bits; e - d is exact). More than 32 exceptions in a CTA -> RuntimeError (the route falls back)."""
    n, k = w.shape
    ks, b, inw, sign, off, lowb, dec, true = _code12(w)
    osh = torch.tensor([0, 8, 16, 24, 4, 12, 20, 28], device=w.device, dtype=torch.int64)
    ssh = torch.tensor([7, 15, 23, 31, 11, 19, 27, 3], device=w.device, dtype=torch.int64)
    words = ((off.to(torch.int64).view(n, k // 8, 8) << osh) | (sign.to(torch.int64).view(n, k // 8, 8) << ssh)).sum(-1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    rows = torch.cat([lowb.to(torch.uint8), words.view(torch.uint8).view(n, k // 2)], dim=1).contiguous().view(-1)
    delta = true - dec
    exc = ~inw
    G = n // RC
    r_, k_ = exc.nonzero(as_tuple=True)
    c_ = r_ // RC
    cnt = torch.bincount(c_, minlength=G)
    if r_.numel() and int(cnt.max()) > 32:
        raise RuntimeError("more than 32 exceptions in one CTA")
    order = torch.argsort(c_ * (1 << 40) + r_ * k + k_)
    r_, k_, c_ = r_[order], k_[order], c_[order]
    start = torch.cumsum(cnt, 0) - cnt
    slot = c_ * 32 + torch.arange(r_.numel(), device=w.device) - start[c_]
    ex = torch.zeros(G * 32, 2, dtype=torch.int32, device=w.device)
    ex[slot, 0] = (k_ | ((r_ % RC) << 13)).to(torch.int32)
    ex[slot, 1] = delta[r_, k_].contiguous().view(torch.int32)
    t0 = b * 0x01010101
    return {"wp": rows, "exl": ex.contiguous(), "T0": t0 - (1 << 32) if t0 >= (1 << 31) else t0, "osc": 2.0 ** (-ks)}


def _fx_scale(pk):
    """Power-of-two fixed-point scale of wk13y's int32 exception corrections: max |e - d| * 2048 * scale < 2^30."""
    import math
    v = torch.tensor(pk["exc"][2], dtype=torch.int64)
    e = (v.to(torch.int32) << 16).view(torch.float32)
    d = ((((v >> 15) << 15) | ((int(pk["t0"]) & 0xFF) << 8)).to(torch.int32) << 16).view(torch.float32)
    m = max(float((e - d).abs().max()) if v.numel() else 0.0, 1e-30)
    return float(2.0 ** math.floor(math.log2((2.0 ** 30) / (m * 2048.0))))


def _unpack12(pk):
    """Exact torch decode of a 12-bit pack + its exceptions -> BF16 [N, K] (prepare-time exactness check)."""
    n, k = pk["n"], pk["k"]
    nct, nwarp = k // 64, n // 16
    NCH = nwarp * nct
    a = _untile12(pk["wp"], nwarp, nct, pk["lt"]).view(NCH, 32, 48)
    L = a[:, :, :32].contiguous().view(NCH, 32, 4, 8).permute(0, 2, 1, 3).contiguous().view(NCH, 4, 32, 2, 4).to(torch.int64)
    w = a[:, :, 32:].contiguous().view(torch.int32).view(NCH, 32, 4).permute(0, 2, 1).contiguous().to(torch.int64) & 0xFFFFFFFF
    bv = pk["t0"] & 0xFFFFFFFF
    M = 0x87878787
    hA = (w & M) | bv
    t = ((w >> 4) | (w << 28)) & 0xFFFFFFFF
    hB = (t & M) | bv
    hi = torch.stack([(hA >> (8 * j)) & 0xFF for j in range(4)] + [(hB >> (8 * j)) & 0xFF for j in range(4)], -1)
    lo = torch.cat([L[..., 0, :], L[..., 1, :]], -1)
    v = ((hi << 8) | lo).view(NCH, 4 * 32 * 8)
    perm = (0, 3, 4, 2, 6, 5, 1, 7)
    inv = [perm.index(i) for i in range(8)]
    vv = v.view(nwarp, nct, 4, 8, 4, 2, 2, 2).permute(*inv).contiguous().view(n, k)
    r_, k_, v_ = pk["exc"]
    if r_:
        vv[torch.tensor(r_, device=vv.device), torch.tensor(k_, device=vv.device)] = torch.tensor(v_, dtype=vv.dtype, device=vv.device)
    vv = torch.where(vv >= 2 ** 15, vv - 2 ** 16, vv).to(torch.int16)
    return (vv.view(torch.bfloat16).float() * pk["oscale"]).to(torch.bfloat16)


def _pl_block(ents):
    """Exception list of one CTA: entries (row, k, v) -> 160 u32 words: [0] = n0 | n1 << 8 | maxrun << 24, pass p in
    [32 + 64p ..] (k | row << 16) and [64 + 64p ..] (v); 2 passes of <= 32 entries, split at row boundaries.
    None if it does not fit."""
    ents = sorted(ents)
    passes, cur, i = [], [], 0
    while i < len(ents):
        j = i
        while j < len(ents) and ents[j][0] == ents[i][0]:
            j += 1
        if len(cur) + (j - i) > 32:
            passes.append(cur)
            cur = []
        if j - i > 32:
            return None
        cur += ents[i:j]
        i = j
    if cur:
        passes.append(cur)
    if len(passes) > 2:
        return None
    maxrun = 1
    for r in set(e[0] for e in ents):
        maxrun = max(maxrun, sum(1 for e in ents if e[0] == r))
    blk = [0] * 160
    blk[0] = (len(passes[0]) if passes else 0) | ((len(passes[1]) if len(passes) > 1 else 0) << 8) | (maxrun << 24)
    for p, lst in enumerate(passes):
        for q, (r, k, v) in enumerate(lst):
            blk[32 + 64 * p + q] = k | (r << 16)
            blk[64 + 64 * p + q] = v
    return blk


def _i32_tensor(words, dev):
    t = torch.tensor(words, dtype=torch.int64)
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32).to(dev)


def _wx_plist(pk, dev, G=132, NE=12, NCT=128):
    """wx exception lists: CTA b, row r < 16 = main row 16b + r (all K); row 16 + r = remainder row 16(G + b // SPL) + r,
    restricted to this CTA's remainder chunks."""
    SPL = G // NE
    lists = [[] for _ in range(G)]
    for r, k, v in zip(*pk["exc"]):
        g, rr = divmod(r, 16)
        if g < G:
            lists[g].append((rr, k, v))
        else:
            e, c = g - G, k // 64
            for s in range(SPL):
                if NCT * s // SPL <= c < NCT * (s + 1) // SPL:
                    lists[e * SPL + s].append((16 + rr, k, v))
    blocks = [_pl_block(lst) for lst in lists]
    return None if any(b is None for b in blocks) else _i32_tensor([x for b in blocks for x in b], dev)


def _rows_plist(pk, dev, R=32):
    """wk11hl exception lists: one per full-K CTA of R consecutive rows."""
    lists = [[] for _ in range(pk["n"] // R)]
    for r, k, v in zip(*pk["exc"]):
        lists[r // R].append((r % R, k, v))
    blocks = [_pl_block(lst) for lst in lists]
    return None if any(b is None for b in blocks) else _i32_tensor([x for b in blocks for x in b], dev)


def _w13z_plist(pk, dev, RG=2):
    """wk13z exception lists: [CTA = 16 RG-row block][K slice (16 / RG)][64 u32], as _w13_plist (row within the block)."""
    NCT, RB, KS = pk["k"] // 64, 16 * RG, 16 // RG
    NC = NCT // KS
    lists = [[[] for _ in range(KS)] for _ in range(pk["n"] // RB)]
    for r, k, v in zip(*pk["exc"]):
        lists[r // RB][(k // 64) // NC].append((k, r % RB, v))
    out = []
    for g in lists:
        for lst in g:
            if len(lst) > 31:
                return None
            lst.sort()
            blk = [0] * 64
            blk[0] = len(lst)
            for i, (k, r, v) in enumerate(lst):
                blk[1 + i] = k | (r << 16)
                blk[32 + i] = v
            out += blk
    return _i32_tensor(out, dev)


def _w13_plist(pk, dev, CL):
    """wk13y exception lists: [CTA = 64-row block x cluster rank][K slice (4)][64 u32]: [0] = n (<= 31),
    [1 + i] = k | row << 16, [32 + i] = v, sorted by k."""
    NCT = pk["k"] // 64
    lists = [[[] for _ in range(4)] for _ in range(pk["n"] // 64 * CL)]
    for r, k, v in zip(*pk["exc"]):
        c = k // 64
        kb = [NCT * q // CL for q in range(CL + 1)]
        rank = max(q for q in range(CL) if kb[q] <= c)
        k0, k1 = kb[rank], kb[rank + 1]
        b = max(q for q in range(4) if k0 + (k1 - k0) * q // 4 <= c)
        lists[(r // 64) * CL + rank][b].append((k, r % 64, v))
    out = []
    for g in lists:
        for lst in g:
            if len(lst) > 31:
                return None
            lst.sort()
            blk = [0] * 64
            blk[0] = len(lst)
            for i, (k, r, v) in enumerate(lst):
                blk[1 + i] = k | (r << 16)
                blk[32 + i] = v
            out += blk
    return _i32_tensor(out, dev)


def _swizzle128(t, rows):
    """Last dim = 8 x 16 B pieces per 128 B row: piece p of row r goes to slot p ^ (r & 7) (TMA / wgmma 128B swizzle)."""
    r = torch.arange(rows, device=t.device).view(rows, 1)
    p = torch.arange(8, device=t.device).view(1, 8)
    return torch.gather(t, 3, (p ^ (r & 7)).view(1, 1, rows, 8, 1).expand(t.shape))


# skp reads k-block-major W copies (block kb of every N tile adjacent, in groups of T = KS k-blocks: DRAM locality of the
# concurrent ring loads; s41); skc reads N-tile-grouped ones (cfg "ng": unpooler 16, o 4, pooler 32 = skp's copy; qkv row-major; s42).


def _skc_key(layer, n, kind, cfg):
    """(layer, BN, T, NG) of the W copy a route reads: skp k-block-major (T = KS k-blocks, NG = all N tiles), skc N-tile groups
    of cfg "ng" (default 1 = row-major)."""
    bn = cfg["bn"]
    if kind == "skp":
        return (layer, bn, cfg["ks"], cfg.get("ng", n // bn))
    return (layer, bn, 1, cfg.get("ng", 1))


def _skc_pack(w, bn, T=1, NG=1):
    """[N, K] -> per (N tile, 64-col K block) one contiguous BN x 64 block in the SW128 smem layout; in units of T k-blocks
    (stage j), stage (nt, j) at ((nt / NG) * (KB / T) + j) * NG + nt % NG: NG = 1 row-major, NG = NT k-block-major (skp)."""
    n, k = w.shape
    t = w.reshape(n // bn, bn, k // 64, 64).permute(0, 2, 1, 3).contiguous().view(n // bn, k // 64, bn, 8, 8)
    t = _swizzle128(t, bn).contiguous()
    t = t.view(n // bn // NG, NG, k // 64 // T, T * bn * 64).transpose(1, 2).contiguous()
    return t.view(-1, 64)


def _rt2_pack(w32):
    """FP32 router [N, K] -> exact BF16 hi + lo split, [N/32][K/64][64 rows = 4 x (8 hi; 8 lo)][64], 128B-swizzled."""
    hi = w32.to(torch.bfloat16)
    lo = (w32 - hi.float()).to(torch.bfloat16)
    n, k = w32.shape
    cat = torch.stack([hi.view(n // 8, 8, k), lo.view(n // 8, 8, k)], 1).reshape(n // 32, 64, k)
    t = cat.reshape(n // 32, 64, k // 64, 64).permute(0, 2, 1, 3).contiguous().view(n // 32, k // 64, 64, 8, 8)
    return _swizzle128(t, 64).contiguous().view(-1)


def _rt2_unpack(wp, n, k):
    """rt2 pack -> (hi, lo) BF16 [n, k] (prepare-time exactness check; the swizzle is an involution)."""
    t = _swizzle128(wp.view(n // 32, k // 64, 64, 8, 8), 64)
    t = t.reshape(n // 32, k // 64, 64, 64).permute(0, 2, 1, 3).reshape(n // 32, 64, k).view(n // 8, 2, 8, k)
    return t[:, 0].reshape(n, k), t[:, 1].reshape(n, k)


# ===================================================================================================================
# prepare(): per-layer layouts (each kernel kind declares what it reads), exception lists, buffers, self-checks

def _need(table, key, build):
    if key not in table:
        table[key] = build()
    return table[key]


def _prep_route(st, layer, n, w, kind, cfg):
    """Build what route (kind, cfg) reads; returns the (kind, cfg) to run (a fallback if an exception list or pack does not fit)."""
    dev = w.device
    if kind == "wk13z":   # -> wk13y (cfg) if an exception list does not fit
        pk = _need(st["pack"], layer, lambda: _pack12(w))
        if _need(pk, "pl13z", lambda: _w13z_plist(pk, dev)) is None:
            kind = "wk13y"
    if kind in ("wx", "wk11hl", "wk13y"):
        pk = _need(st["pack"], layer, lambda: _pack12(w))
        if kind == "wx":
            pl = _need(pk, "pl_wx", lambda: _wx_plist(pk, dev))
        elif kind == "wk11hl":
            pl = _need(pk, "pl_rows32", lambda: _rows_plist(pk, dev))
        else:
            pl = _need(pk.setdefault("pl13", {}), cfg["cl"], lambda: _w13_plist(pk, dev, cfg["cl"]))
        if pl is None:
            kind, cfg = ("cublas_t" if layer == "unpooler" else "cublas"), None
    elif kind in ("skc", "skp"):
        key = _skc_key(layer, n, kind, cfg)
        _need(st["skc_w"], key, lambda: _skc_pack(w, key[1], key[2], key[3]))
    elif kind in ("oz", "uz"):
        try:
            _need(st[kind], layer, (lambda: _oz_pack(w)) if kind == "oz" else (lambda: _uz_pack(w[:n].contiguous())))
        except (RuntimeError, AssertionError) as e:
            print(f"[bf16c] {kind} pack of {layer}: {e}; falling back")
            return _prep_route(st, layer, n, w, *cfg)
    elif kind in ("rdu", "rgu"):
        _need(st["slice"], layer, lambda: w[:n].contiguous())
    elif kind == "g12":
        try:
            _need(st["g12"], layer, lambda: _g12_pack(w[:n].contiguous()))
        except (RuntimeError, AssertionError) as e:
            print(f"[bf16c] g12 pack of {layer}: {e}; falling back")
            return _prep_route(st, layer, n, w, *cfg)
    elif kind == "rtc":
        pk = None
        if not st.get("rc_fail"):
            try:
                pk = _need(st, "rc_rc", lambda: _rc_pack(w.contiguous()))
            except (RuntimeError, AssertionError) as e:   # e.g. a tiny / zero router weight: correction not exact in fp32
                print(f"[bf16c] rc pack of {layer}: {e}; falling back")
                st["rc_fail"] = True
        if pk is None or _need(pk.setdefault("l", {}), cfg, lambda: _rc_cta_lists(pk, *{4: (32, 8), 8: (64, 4), 6: (64, 4)}[cfg])) is None:
            kind, cfg = "rtx", None
            _need(st, "rt2_w", lambda: _rt2_pack(w.contiguous()))
    elif kind == "g24":
        try:
            _need(st, "g24", lambda: _g24_pack(w.contiguous(), 1))
        except (RuntimeError, AssertionError) as e:
            print(f"[bf16c] g24 pack: {e}; falling back")
            return _prep_route(st, layer, n, w, *cfg)
    elif kind == "rg":
        st["router_f32"] = w.contiguous()
    elif kind == "rt2":
        _need(st, "rt2_w", lambda: _rt2_pack(w.contiguous()))
    if kind == "cublas" or layer == "o":   # (o's m > 256 runs on cuBLAS)
        _need(st["bf16"], layer, lambda: w.contiguous())
    elif kind == "cublas_t":
        _need(st["bf16_t"], layer, lambda: w.t().contiguous())
    return kind, cfg


def _prep_buffers(st, dev):
    z32 = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
    st["wx_ws"] = torch.zeros(132 * 256, dtype=torch.float32, device=dev)    # wx remainder-row partials
    st["wx_cnt"] = z32(16)                                                   # wx remainder tickets (reset by the reader)
    st["skc_ws"] = torch.empty(4608 * 1024, dtype=torch.float32, device=dev)  # skc / skp fp32 exchange (transient)
    st["skc_cnt"] = z32(1024)                                                # skc / skp tickets (zero between calls)
    st["rtx_sync"] = [z32(64) for _ in range(3)]                             # rtx zero/ticket counters (m <= 8, 16, 32)
    st["rt2_sync"] = {mx: z32(64) for mx in (128, 256, 258)}                      # rt2 zero/ticket counters (per MX)
    st["rtc_sync"] = {c: z32(64) for c in (4, 8, 6)}                            # rtc per-tile tickets (per config)
    pk = st.get("rc_rc")
    if pk is not None:   # the rc pack and its correction lists in one allocation (the lists sit right after the pack)
        ls = {c: v for c, v in pk["l"].items() if v is not None}
        nb = pk["wp"].numel()
        big = torch.cat([pk["wp"]] + [v.view(torch.uint8).view(-1) for v in ls.values()])
        pk["wp"], o = big[:nb], nb
        for c, v in ls.items():
            pk["l"][c] = big[o:o + v.numel() * 4].view(torch.int32).view(-1, 2)
            o += v.numel() * 4


def _rc_check(pk, r):
    """rc pack + corrections reproduce the exact hi + lo split value of every weight; in-window weights decode to
    exactly hi and lo."""
    hi, lo = _rc_split(r)
    hd, ld = _rc_unpack(pk)
    dec = (hd.double() + ld.double()) * 2.0 ** -_RC_SC
    o_, k_, d = pk["exc"]
    dec.index_put_((o_, k_), d.double(), accumulate=True)
    if not torch.equal(dec, hi.double() + lo.double()):
        raise RuntimeError("rc pack + corrections is not the exact hi/lo split")
    ok = torch.ones_like(dec, dtype=torch.bool)
    ok[o_, k_] = False
    if not bool(((hd.double() * 2.0 ** -_RC_SC == hi.double()) & (ld.double() * 2.0 ** -_RC_SC == lo.double()))[ok].all()):
        raise RuntimeError("rc pack: in-window hi/lo not exact")


def _check_exact(st, weights):
    """Every pack decodes (torch) bit-exactly to its original; the router pack is the exact hi/lo split."""
    for layer, pk in st["pack"].items():
        if not torch.equal(_unpack12(pk).view(torch.int16), weights[layer].contiguous().view(torch.int16)):
            raise RuntimeError(f"pack12 of {layer} is not exact")
    r = weights["router"]
    if "rc_rc" in st:
        _rc_check(st["rc_rc"], r)
    if "rt2_w" not in st:
        return
    hi, lo = _rt2_unpack(st["rt2_w"], r.shape[0], r.shape[1])
    h0 = r.to(torch.bfloat16)
    l0 = (r - h0.float()).to(torch.bfloat16)
    if not (torch.equal(hi.view(torch.int16), h0.view(torch.int16)) and torch.equal(lo.view(torch.int16), l0.view(torch.int16))):
        raise RuntimeError("router pack is not the exact hi/lo split")


def _check_reorder(st, weights):
    """oz / uz / g12 layouts: full reconstruction of W through the kernel (one-hot x; oz / uz at two m)."""
    for kind, rows, ms in (("oz", None, (32, 1)), ("uz", 1024, (8, 1))):
        for layer, P in st[kind].items():
            w = weights[layer][:rows]
            n, k = w.shape
            for m in ms:
                for k0 in range(0, k, m):
                    x = torch.zeros((m, k), dtype=torch.bfloat16, device=w.device)
                    x[torch.arange(m), k0 + torch.arange(m)] = 1.0
                    o = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
                    getattr(_ext(kind), kind + "_gemm")(P["wp"], P["exl"], P["rot"], x, o, P["T0"], P["osc"])
                    if not torch.equal(o.t().contiguous().view(torch.int16), w[:, k0:k0 + m].contiguous().view(torch.int16)):
                        raise RuntimeError(f"{kind} layout of {layer} is not exact")
    for layer, P in st["g12"].items():   # g12: every column through the kernel (one-hot x)
        w = weights[layer][:1024]
        x = torch.zeros((1, w.shape[1]), dtype=torch.bfloat16, device=w.device)
        o = torch.empty((1, 1024), dtype=torch.bfloat16, device=w.device)
        for k0 in range(w.shape[1]):
            x.zero_()
            x[0, k0] = 1.0
            _ext("small").g12_gemm(P["wp"], P["exl"], x, o, P["T0"], P["osc"])
            if not torch.equal(o[0].view(torch.int16), w[:, k0].contiguous().view(torch.int16)):
                raise RuntimeError(f"g12 layout of {layer} is not exact")


def _check_routes(st, weights):
    """Run every route (both ends of each m range, twice: tickets must reset; plus one m > 256 call per layer) against
    an FP64 reference with an exact probe row."""
    gen = torch.Generator(device=weights["router"].device).manual_seed(4321)
    cases = [(layer, n, m) for (layer, n), rs in ROUTES.items() for lo, hi, _, _ in rs for m in sorted({lo, hi})]
    cases += [(layer, n, 300) for (layer, n) in ROUTES if n != 1024]
    for layer, n, m in cases:
        w = weights[layer][:n]
        x = torch.randn((m, w.shape[1]), generator=gen, device=w.device).to(torch.bfloat16)
        x[0].zero_()
        x[0, 37] = 32.0
        for _ in range(2):
            o = kernel_fn({"x": x, "config": {"m": m, "n": n, "k": w.shape[1], "layer": layer}}, st)
        torch.cuda.synchronize()
        ref = x.double() @ w.double().T
        err = float((o.double() - ref).norm() / ref.norm())
        perr = float((o[0].double() - ref[0]).norm() / ref[0].norm())
        tol, ptol = (2e-5, 1e-5) if layer == "router" else (7e-3, 1e-6)
        if not (err < tol and perr < ptol and bool(torch.isfinite(o).all()) and o.shape == (m, n)):
            raise RuntimeError(f"self-check {layer} m={m} n={n}: err {err:.2e} probe {perr:.2e}")


def prepare(weights: Weights) -> Weights:
    """Called once, untimed: compile the extensions, build every layout the routes read, check them, build the launch tables."""
    t0 = time.time()
    dev = weights["router"].device
    if torch.cuda.get_device_properties(dev).multi_processor_count < 132:
        raise RuntimeError("needs 132 SMs (wx grid, co-resident split-K partners)")
    _build_extensions()
    st = {"pack": {}, "bf16": {}, "bf16_t": {}, "skc_w": {}, "slice": {}, "oz": {}, "uz": {}, "g12": {}}
    routes = {}
    for (layer, n), rs in ROUTES.items():
        routes[(layer, n)] = []
        for lo, hi, kind, cfg in rs:
            k2, c2 = _prep_route(st, layer, n, weights[layer], kind, cfg)
            if k2 != kind:
                print(f"[bf16c] {layer} m {lo}..{hi}: exception list / pack does not fit, {kind} -> {k2}")
            routes[(layer, n)].append((lo, hi, k2, c2))
    _prep_buffers(st, dev)
    torch.cuda.synchronize()
    _check_exact(st, weights)
    _check_reorder(st, weights)
    st["routes"] = routes   # the (lo, hi, kind, cfg) actually run, fallbacks applied
    st["launch"] = {key: _launch_table(st, key[0], key[1], rs) for key, rs in routes.items()}
    _check_routes(st, weights)
    torch.cuda.synchronize()
    print(f"[bf16c] prepared in {time.time() - t0:.1f}s")
    return st
