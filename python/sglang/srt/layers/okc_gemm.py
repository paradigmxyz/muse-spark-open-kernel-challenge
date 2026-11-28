"""BF16 GEMMs through a measured cuBLASLt algorithm table (H200, Muse Spark's dense projections at TP8), resolved at weight load; anything unmatched runs F.linear. Table entries are 3-22% faster and bitwise equal (split-K 1); 6/7-field entries (algo, tile, stages, cluster, split-K, reduction[, custom]) are built configs with FP32 accumulation, whose sum order may differ."""

from __future__ import annotations

import logging
import threading

import torch

from sglang.srt.environ import envs

_TABLE: dict[tuple[int, int], dict[int, tuple[int, ...]]] = {
    (2304, 8192): {
        64: (66, 12, 35, 4, 1, 0), 128: (66, 15, 35, 4, 1, 0), 384: (66, 18, 35, 2, 1, 0),
        1536: (66, 165, 35, 3, 1, 0), 704: (66, 20, 1, 0), 9728: (66, 495, 1, 0), 15872: (66, 20, 1, 0),
    },
    (8192, 1024): {
        64: (66, 15, 35, 2, 1, 0), 384: (66, 28, 35, 2, 1, 0), 512: (66, 20, 35, 2, 1, 0), 640: (66, 29, 1, 0), 832: (66, 29, 1, 0), 896: (66, 165, 1, 0), 1280: (66, 29, 1, 0), 1536: (66, 20, 1, 0),
        2048: (66, 184, 1, 0), 2304: (66, 184, 1, 0), 2560: (66, 29, 1, 0), 2816: (66, 201, 1, 0),
        3072: (66, 197, 1, 0), 3328: (66, 20, 1, 0), 3584: (66, 201, 1, 0), 3840: (66, 184, 1, 0),
        4096: (66, 184, 1, 0), 4608: (66, 201, 1, 0), 5120: (66, 197, 1, 0), 5632: (66, 184, 1, 0),
        6144: (66, 29, 1, 0), 6656: (66, 201, 1, 0), 7168: (66, 201, 1, 0), 7680: (66, 184, 1, 0),
        8192: (66, 201, 1, 0), 8704: (66, 29, 1, 0), 9216: (66, 201, 1, 0), 9728: (66, 29, 1, 0),
        10240: (66, 201, 1, 0), 10752: (66, 201, 1, 0), 11264: (66, 201, 1, 0), 11776: (66, 29, 1, 0),
        12288: (66, 29, 1, 0), 12800: (66, 29, 1, 0), 13312: (66, 197, 1, 0), 13824: (66, 201, 1, 0),
        14336: (66, 201, 1, 0), 14848: (66, 201, 1, 0), 15360: (66, 201, 1, 0), 15872: (66, 201, 1, 0),
        16384: (66, 201, 1, 0),
    },
    (4096, 8192): {
        224: (66, 135, 1, 0), 1792: (66, 165, 1, 0), 9728: (66, 29, 1, 0), 10752: (66, 197, 1, 0),
    },
    (8192, 4096): {
        64: (66, 15, 35, 2, 1, 0), 176: (66, 33, 1, 0), 208: (66, 403, 1, 0), 224: (66, 184, 1, 0), 832: (66, 29, 1, 0), 896: (66, 29, 1, 0),
        3840: (66, 184, 1, 0), 5632: (66, 184, 1, 0), 7680: (66, 184, 1, 0), 8192: (66, 201, 1, 0),
        9728: (66, 29, 1, 0), 10240: (66, 197, 1, 0), 10752: (66, 201, 1, 0), 11264: (66, 197, 1, 0),
        11776: (66, 29, 1, 0), 12800: (66, 201, 1, 0), 13824: (66, 201, 1, 0), 14336: (66, 197, 1, 0),
        14848: (66, 201, 1, 0), 15872: (66, 197, 1, 0),
    },
    (512, 8192): {128: (66, 12, 35, 5, 4, 2), 256: (66, 15, 35, 2, 4, 2)},
    (1024, 4096): {64: (66, 15, 35, 2, 4, 2), 128: (66, 124, 35, 2, 4, 2)},
}
_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <vector>
struct Plan { cublasLtMatmulDesc_t d; cublasLtMatrixLayout_t a, b, c; std::vector<cublasLtMatmulHeuristicResult_t> res; };
static std::map<std::tuple<int, int, int>, Plan> plans;
static cublasLtHandle_t H = nullptr;
static size_t WS = 32u << 20;
static Plan& plan(int T, int N, int K) {
auto key = std::make_tuple(T, N, K);
auto it = plans.find(key);
if (it != plans.end()) return it->second;
if (!H) TORCH_CHECK(cublasLtCreate(&H) == CUBLAS_STATUS_SUCCESS);
Plan p;
TORCH_CHECK(cublasLtMatmulDescCreate(&p.d, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
TORCH_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS);
TORCH_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, T, K) == CUBLAS_STATUS_SUCCESS);
TORCH_CHECK(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, T, N) == CUBLAS_STATUS_SUCCESS);
cublasLtMatmulPreference_t pref;
TORCH_CHECK(cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS);
cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &WS, sizeof(WS));
p.res.resize(64);
int n = 0;
TORCH_CHECK(cublasLtMatmulAlgoGetHeuristic(H, p.d, p.a, p.b, p.c, p.c, pref, 64, p.res.data(), &n) == CUBLAS_STATUS_SUCCESS);
p.res.resize(n);
cublasLtMatmulPreferenceDestroy(pref);
return plans.emplace(key, p).first->second;
}
std::vector<int64_t> lt_find(int64_t T, int64_t N, int64_t K, int64_t algo, int64_t tile, int64_t splitk, int64_t red) {
Plan& p = plan(T, N, K);
for (size_t i = 0; i < p.res.size(); ++i) {
int v[4] = {0}; size_t sz;
const cublasLtMatmulAlgo_t& a = p.res[i].algo;
cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_ID, &v[0], sizeof(int), &sz);
cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &v[1], sizeof(int), &sz);
cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &v[2], sizeof(int), &sz);
cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &v[3], sizeof(int), &sz);
if (v[0] == algo && v[1] == tile && v[2] == splitk && v[3] == red) return {(int64_t)i, (int64_t)p.res[i].workspaceSize};
}
return {-1, 0};
}
std::vector<int64_t> lt_make(int64_t T, int64_t N, int64_t K, int64_t algo, int64_t tile, int64_t stages, int64_t cluster, int64_t splitk, int64_t red, int64_t custom) {
Plan& p = plan(T, N, K);
cublasLtMatmulHeuristicResult_t r = {};
int t = tile, s = stages, sk = splitk;
uint32_t rd = red, co = custom;
uint16_t c = cluster;
const cudaDataType_t B = CUDA_R_16BF;
if (cublasLtMatmulAlgoInit(H, CUBLAS_COMPUTE_32F, CUDA_R_32F, B, B, B, B, algo, &r.algo)
|| cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, 4)
|| cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &s, 4)
|| cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &c, 2)
|| cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, 4)
|| cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rd, 4)
|| (co && cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &co, 4))
|| cublasLtMatmulAlgoCheck(H, p.d, p.a, p.b, p.c, p.c, &r.algo, &r) || r.workspaceSize > WS) return {-1, 0};
p.res.push_back(r);
return {(int64_t)p.res.size() - 1, (int64_t)r.workspaceSize};
}
int64_t lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t i) {
TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous(), "contiguous operands");
int T = x.size(0), K = x.size(1), N = w.size(0);
auto it = plans.find(std::make_tuple(T, N, K));
if (it == plans.end() || i < 0 || i >= (int64_t)it->second.res.size()) return 4000;
Plan& p = it->second;
if (p.res[i].workspaceSize > (size_t)ws.numel()) return 3000;
float alpha = 1.f, beta = 0.f;
cublasStatus_t st = cublasLtMatmul(H, p.d, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
out.data_ptr(), p.c, &p.res[i].algo, ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream());
return st == CUBLAS_STATUS_SUCCESS ? 0 : 2000 + (int64_t)st;
}
"""

_SPLITK_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#define ASM asm volatile
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t* r) {
ASM("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void bar_tx(uint32_t b, uint32_t n) { ASM("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t ph) {
ASM("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra W;\n}" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint32_t bar, int row, int unit, uint64_t hint) {
ASM("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {0, %3, %4}], [%2], %5;"
:: "r"(dst), "l"(m), "r"(bar), "r"(row), "r"(unit), "l"(hint) : "memory");
}
template <int MW, int NT, int WR, int WT, int WK, int CL, int UPS, int NS>
__global__ void __launch_bounds__((WR * WT * WK + 1) * 32, 1)
splitk_kernel(const __grid_constant__ CUtensorMap wm, const __grid_constant__ CUtensorMap xm, __nv_bfloat16* __restrict__ out,
int M, int N, int K) {
constexpr int BN = 16 * MW * WR, TOK = 8 * NT * WT, NW = WR * WT * WK, RO = BN / CL, WBY = UPS * BN * 128;
constexpr int SST = WBY + UPS * TOK * 128;
constexpr uint64_t EF = 0x12F0000000000000ull, EL = 0x14F0000000000000ull;
static_assert(BN % CL == 0 && NS % WK == 0, "BN / CL rows per rank; one warp group per ring slot (parity waits)");
__shared__ __align__(8) uint64_t bars[2 * NS];
extern __shared__ __align__(1024) unsigned char sraw[];
const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(sraw), base = (s0 + 1023u) & ~1023u;
float* red = reinterpret_cast<float*>(sraw + (base - s0) + NS * SST);
const uint32_t full0 = (uint32_t)__cvta_generic_to_shared(bars), empty0 = full0 + 8 * NS, tx = WBY + UPS * M * 128;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nb = blockIdx.x / CL, cr = blockIdx.x % CL;
const int U = K / 64, u0 = cr * U / CL, nst = ((cr + 1) * U / CL - u0) / UPS, P = min(NS, nst);
if (tid == 0) {
for (int s = 0; s < 2 * NS; ++s) ASM("mbarrier.init.shared.b64 [%0], %1;" :: "r"(full0 + 8 * s), "r"(s < NS ? 1 : WR * WT) : "memory");
ASM("fence.mbarrier_init.release.cluster;" ::: "memory");
for (int s = 0; s < P; ++s) { bar_tx(full0 + 8 * s, tx); tma3(base + s * SST, &wm, full0 + 8 * s, nb * BN, u0 + s * UPS, EF); }
}
__syncthreads();
ASM("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
ASM("griddepcontrol.wait;" ::: "memory");
const int wr = warp % WR, wt = warp / WR % WT, wk = warp / (WR * WT), tok0 = wt * 8 * NT, ntv = min(NT, (M - tok0 + 7) / 8);
cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
if (warp == NW) {
if (lane == 0)
for (int i = 0; i < nst; ++i) {
const int s = i % NS;
if (i >= P) {
bar_wait(empty0 + 8 * s, (i / NS - 1) & 1);
bar_tx(full0 + 8 * s, tx);
tma3(base + s * SST, &wm, full0 + 8 * s, nb * BN, u0 + i * UPS, EF);
}
tma3(base + s * SST + WBY, &xm, full0 + 8 * s, 0, u0 + i * UPS, EL);
}
__syncwarp();
ASM("barrier.cluster.wait.aligned;" ::: "memory");
} else {
float acc[MW][NT][4] = {};
for (int i = wk; i < nst; i += WK) {
const int s = i % NS;
bar_wait(full0 + 8 * s, (i / NS) & 1);
#pragma unroll
for (int u = 0; u < UPS; ++u)
#pragma unroll
for (int j = 0; j < 4; ++j) {
uint32_t a[MW][4], b[2 * NT + 2];
#pragma unroll
for (int m = 0; m < MW; ++m) {
const int r = (wr * MW + m) * 16 + (lane & 15), c = 2 * j + (lane >> 4);
ldsm4(base + s * SST + u * BN * 128 + r * 128 + ((c ^ (r & 7)) << 4), a[m]);
}
#pragma unroll
for (int n = 0; n < NT; n += 2)
if (n < ntv) {
const int t = u * M + tok0 + n * 8 + (lane & 7) + (n + 1 < NT ? (lane >> 4) << 3 : 0), c = 2 * j + ((lane >> 3) & 1);
ldsm4(base + s * SST + WBY + t * 128 + ((c ^ (t & 7)) << 4), b + 2 * n);
}
#pragma unroll
for (int m = 0; m < MW; ++m)
#pragma unroll
for (int n = 0; n < NT; ++n)
if (n < ntv)
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
: "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]), "r"(b[2 * n]), "r"(b[2 * n + 1]));
}
__syncwarp();
if (lane == 0) ASM("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(empty0 + 8 * s) : "memory");
}
ASM("barrier.cluster.wait.aligned;" ::: "memory");
#pragma unroll
for (int m = 0; m < MW; ++m)
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int row = (wr * MW + m) * 16 + (lane >> 2) + (e & 2) * 4, t = tok0 + n * 8 + 2 * (lane & 3) + (e & 1);
if (n < ntv) cl.map_shared_rank(red, row / RO)[((cr * WK + wk) * TOK + t) * RO + row % RO] = acc[m][n][e];
}
}
ASM("griddepcontrol.launch_dependents;" ::: "memory");
cl.sync();
for (int idx = tid; idx < M * RO; idx += (NW + 1) * 32) {
const int t = idx / RO, r = idx % RO;
float v = 0.f;
#pragma unroll
for (int c = 0; c < CL * WK; ++c) v += red[(c * TOK + t) * RO + r];
out[(size_t)t * N + nb * BN + cr * RO + r] = __float2bfloat16_rn(v);
}
}
static CUtensorMap tmap(const at::Tensor& t, uint32_t rows, uint32_t units) {
static PFN_cuTensorMapEncodeTiled_v12000 enc = [] {
void* p = nullptr;
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
}();
CUtensorMap m;
const uint64_t k = t.size(1);
cuuint64_t dims[3] = {64, (cuuint64_t)t.size(0), k / 64}, strides[2] = {k * 2, 128};
cuuint32_t box[3] = {64, rows, units}, one[3] = {1, 1, 1};
TORCH_CHECK(enc(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, t.data_ptr(), dims, strides, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
return m;
}
template <int MW, int NT, int WR, int WT, int WK, int CL, int UPS, int NS>
static void splitk_run(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, bool pdl) {
constexpr int BN = 16 * MW * WR, TOK = 8 * NT * WT;
const int M = x.size(0), N = w.size(0), smem = 1024 + NS * UPS * (BN + TOK) * 128 + WK * TOK * BN * 4;
auto kern = splitk_kernel<MW, NT, WR, WT, WK, CL, UPS, NS>;
static const cudaError_t attr = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
C10_CUDA_CHECK(attr);
cudaLaunchAttribute at_[2];
at_[0].id = cudaLaunchAttributeClusterDimension;
at_[0].val.clusterDim = {CL, 1, 1};
at_[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at_[1].val.programmaticStreamSerializationAllowed = pdl;
cudaLaunchConfig_t lc = {dim3(N / BN * CL), dim3((WR * WT * WK + 1) * 32), (size_t)smem, at::cuda::getCurrentCUDAStream(), at_, 2};
C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, tmap(w, BN, UPS), tmap(x, M, UPS), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
M, N, (int)x.size(1)));
}
void splitk(at::Tensor x, at::Tensor w, at::Tensor out, int64_t cfg, int64_t pdl) {
@@DISPATCH@@
TORCH_CHECK(false, "okc_gemm splitk: no config ", cfg);
}
"""


PAIR_ROWS = min(envs.SGLANG_OPT_MUSE_ROUTER_PAIR_MAX_ROWS.get(), 32)
_PAIR_HUNKS = (("int UPS, int NS>", "int UPS, int NS, int PAIR = 0>"), ("CL, UPS, NS>;", "CL, UPS, NS, PAIR>;"),
    ("for (int idx = tid; idx < M * RO;", """for (int idx = tid; PAIR && idx < M * RO / 2; idx += (NW + 1) * 32) {
const int t = idx / (RO / 2), r = idx % (RO / 2) * 2;
float v = 0.f, w = 0.f;
#pragma unroll
for (int c = 0; c < CL * WK; ++c) { v += red[(c * TOK + t) * RO + r]; w += red[(c * TOK + t) * RO + r + 1]; }
reinterpret_cast<float*>(out)[(size_t)t * (N / 2) + (nb * BN + cr * RO + r) / 2] = v + w;
}
for (int idx = tid; !PAIR && idx < M * RO;"""))


def _splitk_build(cfgs):
    from sglang.srt.layers.okc_moe import _load_locked

    src = _SPLITK_SRC
    for old, new in _PAIR_HUNKS if PAIR_ROWS else ():
        src = src.replace(old, new)
    lines = "\n".join(f"if (cfg == {i}) return splitk_run<{', '.join(map(str, c))}>(x, w, out, pdl);" for i, c in enumerate(cfgs))
    cpp = "#include <torch/extension.h>\nvoid splitk(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t cfg, int64_t pdl);"
    return _load_locked("okc_splitk", cpp, src.replace("@@DISPATCH@@", lines), ["splitk"],
                        ["-O3", "-gencode=arch=compute_90a,code=sm_90a"], no_implicit_headers=True)


_SPLITK: dict[tuple[int, int], tuple] = {
    (2304, 8192): ((8, (1, 1, 3, 1, 1, 4, 4, 3)), (16, (1, 2, 3, 1, 1, 4, 2, 6)), (32, (1, 4, 3, 1, 1, 4, 4, 2))),
    (8192, 1024): ((8, (1, 1, 4, 1, 2, 1, 2, 8)),),
    (512, 8192): ((8, (2, 1, 1, 1, 4, 8, 4, 4)), (16, (2, 2, 1, 1, 2, 8, 4, 4)), (32, (1, 4, 2, 1, 2, 8, 2, 6))),
    (1024, 4096): ((8, (1, 1, 1, 1, 4, 2, 8, 4)), (16, (1, 1, 1, 2, 2, 2, 4, 6)), (32, (1, 4, 1, 1, 4, 2, 4, 4)),
                   (48, (2, 4, 2, 2, 1, 8, 2, 2))),
}
_SPLITK_PDL = 1
_splitk_mod = None
_splitk_index: dict[tuple[int, int, int], int] = {}
_pair_index: dict[int, int] = {}


def _splitk_setup() -> None:
    global _splitk_mod
    cfgs = sorted({c for picks in _SPLITK.values() for _, c in picks if c})
    pairs = [(top, c + (1,)) for top, c in _SPLITK[512, 8192]] if PAIR_ROWS else []
    cfgs += [c for _, c in pairs]
    try:
        _splitk_mod = _splitk_build(cfgs)
    except Exception:
        _splitk_mod = False
        logger.exception("okc_gemm: split-K build failed; its GEMMs stay on cuBLAS")
        return
    logger.info("okc_gemm: split-K kernel built (%d configs)", len(cfgs))
    for (n, k), picks in _SPLITK.items():
        lo = 1
        for top, c in picks:
            _splitk_index.update({(n, k, m): cfgs.index(c) for m in range(lo, top + 1) if c and m % 8 == 0})
            lo = top + 1
    lo = 9
    for top, c in pairs:
        _pair_index.update({m: cfgs.index(c) for m in range(lo, min(top, PAIR_ROWS) + 1) if m % 8 == 0})
        lo = top + 1


def router_pair(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    i = _pair_index.get(x.shape[0])
    if i is None or not x.is_contiguous() or (x.data_ptr() | w.data_ptr()) % 16:
        return None
    out = torch.empty((x.shape[0], w.shape[0] // 2), dtype=torch.float32, device=x.device)
    _splitk_mod.splitk(x, w, out, i, _SPLITK_PDL)
    return out


def _splitk(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> bool:
    i = _splitk_index.get((weight.shape[0], x.shape[-1], x.numel() // max(x.shape[-1], 1)))
    if (i is None or not x.dtype == weight.dtype == out.dtype == torch.bfloat16 or not (x.is_contiguous() and weight.is_contiguous() and out.is_contiguous())
        or (x.data_ptr() | weight.data_ptr()) % 16
    ):
        return False
    _splitk_mod.splitk(x.view(-1, x.shape[-1]), weight, out.view(-1, weight.shape[0]), i, _SPLITK_PDL)
    return True


logger = logging.getLogger(__name__)
_mod = None
_lock = threading.Lock()
_index: dict[tuple[int, int, int], tuple[int, int]] = {}
_resolved: set[tuple[int, int]] = set()
_build_failed = False
SP_DENSE_LT = [tuple(map(int, e.split(":"))) for e in envs.SGLANG_OPT_MUSE_SP_DENSE_LT.get()]
for e in SP_DENSE_LT:
    if len(e) in (9, 10) and e[8] in (0, 2):
        _TABLE.setdefault(e[:2], {})[e[2]] = e[3:]
    else:
        logger.warning("SP_DENSE_LT: %s skipped", e)
_ROWS = {
    (2304, 8192): {48: (134, 2, 4, 2), 56: (134, 2, 4, 2), 192: (15, 2, 1, 0)},
    (512, 8192): {48: (12, 2, 4, 2), 112: (12, 2, 4, 2), 160: (15, 4, 4, 2), 176: (15, 2, 4, 2), 208: (15, 2, 4, 2), 224: (15, 2, 4, 2), 240: (15, 3, 4, 2)},
    (1024, 4096): {56: (15, 2, 4, 2), 96: (15, 2, 4, 2), 112: (15, 2, 4, 2)},
}
for shape, rows in _ROWS.items() if envs.SGLANG_OPT_MUSE_GEMM_LT_ROWS.get() else ():
    for m, (tile, cluster, sk, red) in rows.items():
        _TABLE[shape].setdefault(m, (66, tile, 35, cluster, sk, red))


def _module():
    global _mod
    if _mod is None:
        from sglang.srt.layers.okc_moe import _load_locked

        _mod = _load_locked("okc_gemm_lt", _CPP, None, ["lt_find", "lt_make", "lt_run"], [], with_cuda=True, extra_ldflags=["-lcublasLt"])
    return _mod


def prepare(weight: torch.Tensor) -> None:
    global _build_failed
    shape = tuple(weight.shape)
    if (_splitk_mod is None and any(shape[1] == k and shape[0] % n == 0 for n, k in _SPLITK) and weight.is_cuda and envs.SGLANG_OPT_MUSE_SPLITK_GEMM.get()
        and torch.cuda.get_device_capability(weight.device) == (9, 0)
    ):
        with _lock, torch.cuda.device(weight.device):
            if _splitk_mod is None:
                _splitk_setup()
    if (_build_failed or shape not in _TABLE or shape in _resolved or not weight.is_cuda or weight.dtype != torch.bfloat16
        or torch.cuda.get_device_capability(weight.device) != (9, 0)
    ):
        return
    n, k = shape
    with _lock, torch.cuda.device(weight.device):
        try:
            found = {rows: (_module().lt_make if len(pick) > 4 else _module().lt_find)(rows, n, k, *pick, *(0,) * (len(pick) == 6)) for rows, pick in _TABLE[shape].items()}
        except Exception:
            _build_failed = True
            logger.exception("okc_gemm: cuBLASLt table setup failed; every GEMM stays on F.linear")
            return
        _index.update({(n, k, rows): hit for rows, hit in found.items() if hit[0] >= 0})
        _resolved.add(shape)
    logger.info("okc_gemm: %d/%d cuBLASLt table entries resolved for [%d, %d]", sum(1 for key in _index if key[:2] == shape), len(_TABLE[shape]), n, k)


def linear_into(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> bool:
    if torch.compiler.is_compiling() or not (_index or _splitk_index):
        return False
    if _splitk(x, weight, out):
        return True
    hit = _index.get((weight.shape[0], x.shape[-1], x.shape[0]))
    if (hit is None or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or not x.is_contiguous() or not weight.is_contiguous()
        or not out.is_contiguous()
    ):
        return False
    ws = torch.empty(hit[1], dtype=torch.uint8, device=x.device)
    return _mod.lt_run(x, weight, out, ws, hit[0]) == 0


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    if torch.compiler.is_compiling() or not (_index or _splitk_index):
        return None
    k = x.shape[-1]
    if (weight.shape[0], k, x.numel() // max(k, 1)) in _splitk_index:
        out = x.new_empty((*x.shape[:-1], weight.shape[0]))
        if _splitk(x, weight, out):
            return out
    hit = _index.get((weight.shape[0], k, x.numel() // max(k, 1)))
    if (hit is None or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or not x.is_contiguous() or not weight.is_contiguous()):
        return None
    x2 = x.view(-1, k)
    out = torch.empty((x2.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    ws = torch.empty(hit[1], dtype=torch.uint8, device=x.device)
    if _mod.lt_run(x2, weight, out, ws, hit[0]) != 0:
        return None
    return out.view(*x.shape[:-1], weight.shape[0])
