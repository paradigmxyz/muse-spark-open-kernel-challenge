# okc: problem=muse_prefill_layer
# Origin: vjeux/okc-2026
# Origin: alygg77/okc-muse-spark-kernels (ideas only)
# Origin: keell0renz/muse-open-kernel-challenge (ZhimaoL's fmha7)
# SPDX-License-Identifier: Apache-2.0
"""Muse Spark prefill layer: one transformer layer step over a batch of new tokens (H200, sm_90a; CUDA C++ in PyTorch
extensions).

This file is generated from modular sources (one module per kernel family, the layer step, a board header) by one
command; edit it only through them.

Notices
-------
vjeux/okc-2026 `muse_prefill_layer.py`: Copyright vjeux, licensed under the Apache License, Version 2.0
(http://www.apache.org/licenses/LICENSE-2.0). This file derives from it: the CUDA / C++ sources are vjeux's with the
code this file cannot reach removed (unbuilt kernels and variants, unused bindings, kernel arguments and struct
fields, resolved experiment switches and template parameters, debug instrumentation). Changes and additions:
 - the Python layer keeps only the Hopper path the scored shapes take (no FA3, Triton, non-Hopper or self-test paths);
 - the expert combine runs as the original's CUDA kernel instead of the Triton one, and is persistent;
 - every dense-GEMM algorithm is fixed (no prepare-time timing);
 - the fused expert kernel rounds gate and up to BF16 (in pairs) before SiLU * up, as SGLang stores them, runs 32-row
   tiles with at most 16 real rows on mma.sync (their activations stored compact), and the gather takes two tokens
   per block and writes the tile plan;
 - attention is replaced by ZhimaoL's fmha7 (below).
keell0renz/muse-open-kernel-challenge (commit 890809c), from ZhimaoL's sglang fork (fmha7, N72), Apache License,
Version 2.0: the attention kernels (K / V staging, fmha7, the split merge), reduced to the configuration built here
(changes listed in the attention module's CUDA header); its configuration per shape is a fixed cost model of the
shape (no prepare-time timing or validation against FA3).
alygg77/okc-muse-spark-kernels, Apache License, Version 2.0: an idea published there is implemented here (no code
taken): KPERM (the experts' K permuted inside every 64-K block so that a lane converts one block-scale pair per
block).
This file, with its changes and additions, is licensed under the Apache License, Version 2.0.

Pipeline (one kernel_fn call)
-----------------------------
 1. qkv GEMM (BF16) -> per token [Q 1024 | K 128 | V 128 | gate 1024].
 2. q/k prep: per-head RMS-norm of Q and K, RoPE, Q to E4M3, K / V rows into the paged FP8 cache.
 3. Attention over the FP8 cache (Hopper FP8 wgmma), the output RMS-norm * sigmoid(gate) fused.
 4. o GEMM, then the first residual boundary: stream' = alpha * stream + beta * rms(branch), next input =
    rms(stream') * (1 + w).
 5. Router GEMM and top-8 on a side stream, concurrent with the pooler GEMM.
 6. Experts: the gather (pre-expert norm, rows into per-expert tiles, the tile plan), one persistent kernel for both
    expert GEMMs, the combine (post-expert RMS-norm of each route's output, routing weights).
 7. Unpooler GEMM, then the second boundary.

Which kernel serves each stage at the scored T (tokens: 753 = turn 1, one conversation; 3012 = turn 4, four
conversations; 16384 = a first-turn chunk). mm: torch.mm; bmm: torch.bmm; Lt: a pinned cuBLASLt algorithm. Attention
runs attn_fp8_extend_stage_kv_kernel, then attn_fp8_extend_kernel with the warpgroups and key splits of its cost model
(attn_fp8_extend.config, a function of the shape), then with splits attn_fp8_extend_combine_kernel. Expert kernels
drop their moe_nvfp4_gemm_grouped_ prefix below (route_kernel, gather_kernel, the fused kernel<FINE>,
combine_kernel).

 stage                T = 753                       T = 3012                    T = 16384
 -------------------  ----------------------------  --------------------------  --------------------------
 qkv GEMM             mm                            Lt                          mm
 q/k prep             qkv_fp8_rope_kernel           qkv_fp8_rope_kernel         qkv_fp8_rope_kernel
 attention, sliding   3 warpgroups, 2 splits        3 warpgroups                4 warpgroups
 attention, full      3 warpgroups, 2 splits        4 warpgroups, 2 splits      4 warpgroups
 o GEMM               mm                            Lt, no workspace            Lt
 boundary 1           recompute pair, L1-bypassing  recompute pair              recompute pair
 router GEMM (side)   bmm over 4 K slices           mm                          mm
 top-8 (side)         route_kernel<4>               route_kernel<1>             route_kernel<1>
 pooler GEMM          mm                            Lt                          Lt
 gather + plan        gather_kernel, plain plan     gather_kernel, fine plan    gather_kernel, fine plan
 expert GEMMs         kernel<0>                     kernel<1>                   kernel<1>
 combine              combine_kernel                combine_kernel              combine_kernel
 unpooler GEMM        mm                            Lt                          Lt
 boundary 2           rebuild, L1-bypassing         rebuild                     rebuild

The router's K slices give FP32 partials that route_kernel<4> sums (split-K without a reduce launch). Expert tile
plans: each expert's rows run as full 256-row tiles plus a remainder, which the plain plan sizes at 32, 64, 96, 128,
160 or 256 rows (161-192 rows as 128 + 64) and the fine plan at 32, 64, 128, 160, 192 or 256 rows. The boundaries
are the recompute pair of residual_fp32_norm_kernel: boundary 1 keeps only each row's RMS factor and boundary 2
rebuilds its FP32 stream from it (the L1-bypassing form up to T = 1024).

Numerics
--------
 - Projections: BF16 operands, FP32 accumulation. The router's FP32 weight runs as BF16 hi and lo halves
   (lo = bf16(W - hi)) in one GEMM with FP32 output, so its logits keep more than BF16 weight precision.
 - Attention: E4M3 Q, K and V. Q K^T accumulates in FP16 and the scores stay FP16; the running max, the row sums and
   the rescale are FP32, with a lazy max (rescale only when a score exceeds it by 0.75 in log2 units). P's exp2 is
   approximate (allowed for P only): the octave-linear 2^x written straight as its E4M3 code by one f16 FMA, within
   +-3.03% per element of a common factor that the row sum cancels, inside E4M3's half step; the rescale factors are
   exp2f. P is E4M3 (scaled by 2^8), P.V accumulates in FP32, and the row sum comes from the same P through V's ones
   columns. Key splits (FP16 normalized partials, FP32 max and sum) merge in FP32 in a fixed order.
 - Experts: the NVFP4 weights are only repacked (E2M1 codes permuted into the kernel's fragments, E4M3 block scales
   kept as given, both checked bit for bit against the input in prepare) and dequantized in registers (code x block
   scale) as the BF16 A operand; activations BF16, accumulation FP32, gate and up rounded to BF16 before SiLU * up.
 - The residual stream is FP32; norms are FP32 with BF16 weights applied as 1 + w.
 - Attention is bitwise reproducible; the experts are not (routes are placed with atomics, so a row's tile varies).

Entry points: prepare(weights) -> state (untimed, once: builds the extensions, repacks and checks the expert weights,
fixes the dispatch); kernel_fn(data, state) -> (hidden bf16 [T, 8192], stream fp32 [T, 8192], expert ids int32
[T, 8]); _build_all() builds every extension variant ahead of time.

Contents (one section per banner, in this order)
-------------------------------------------------
 shared: muse_kernels.build, build_all   building an extension from the source text in this file (content-hashed name)
 shared: common.cuh                      the CUDA header every module includes: PDL, mbarrier / bulk-copy / wgmma PTX,
                                         the PDL-aware host launch
 dense_bf16_gemm_cublaslt                dense GEMMs on pinned cuBLASLt configurations
 qkv_fp8_rope                            q/k norm, RoPE, E4M3 q, K / V into the FP8 cache
 attn_fp8_extend                         attention over the FP8 cache (K / V staging, the attention kernel, the split
                                         merge)
 moe_nvfp4_gemm_grouped                  routed experts: top-8, gather + tile plan, fused expert GEMMs, combine, the
                                         NVFP4 repack and its check
 residual_fp32_norm                      the residual boundaries (the recompute pair)
 layer                                   the layer step: prepare, kernel_fn and the dispatch tables behind the table
                                         above (LT_PIN, SLICED_MAX_TOKENS, MOE_FINE_MIN_T, BND_RC_NA_MAX_T,
                                         ROUTER_KSPLIT_MAX_T)
Each module section holds its CUDA source, its C++ bindings and its Python build / prepare / run, with its names
prefixed by the module's name (attn_fp8_extend_run).
"""

from typing import NamedTuple

import torch
from torch.utils.cpp_extension import load_inline


# ==== shared: muse_kernels.build ====
# Building a kernel module's CUDA extension, the same way for every module.

FLAGS = ["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"]


def build(name: str, cpp: str, cuda: str | None, functions: list[str] | None, extra: tuple[str, ...] = (),
          torch_headers: bool = False, **kwargs):
    """load_inline with FLAGS (+ extra) under `<name>_<hash of sources and flags>`: two versions of a module loaded in
    one process (a layer board's candidate and control) never share an extension, while identical copies do. name:
    short (the pinned image fails to import modules whose name reaches ~220 characters). cuda None: a host-only C++
    extension (e.g. cuBLASLt glue in a `.cpp` file, `cuda_source(__file__, ".cpp")`). kwargs: passed through (e.g.
    extra_ldflags for a library)."""
    import hashlib
    assert len(name) < 48, name
    key = repr((cpp, cuda, functions, FLAGS, extra, torch_headers, sorted(kwargs.items())))
    name = f"{name}_{hashlib.sha256(key.encode()).hexdigest()[:10]}"
    return load_inline(name, cpp, cuda_sources=cuda, functions=functions, extra_cuda_cflags=FLAGS + list(extra),
                       no_implicit_headers=not torch_headers, with_pytorch_error_handling=False, verbose=False,
                       **kwargs)


# ==== shared: muse_kernels.build_all ====
# Building every kernel module of a layer at once, so the compiles share the judge's 300 s prepare budget.

def build_all(builders: list) -> list:
    """Run the zero-argument callables (e.g. `lambda: qkv1_build(pdl=True)`) concurrently and return their results in
    order; the first failure is re-raised. Threads suffice: load_inline runs nvcc / ninja in subprocesses."""
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max(1, len(builders))) as ex:
        return [f.result() for f in [ex.submit(b) for b in builders]]


# ==== shared: common.cuh ====
COMMON_CUH = r"""// Board-local header of the prefill kernel modules (each module's .cu includes it first):
// includes, programmatic dependent launch, mbarrier / bulk-copy / wgmma PTX wrappers and the 128B-swizzle wgmma
// descriptor, BF16 norm-weight loads; on the host, the launch with the PDL attribute.
// Derived from vjeux/okc-2026 (Apache License, Version 2.0); see the submission's header.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdexcept>
#include <string>

#define DEVI __device__ __forceinline__

// ---- programmatic dependent launch (PDL form only): let the successor launch once every block runs, then wait for
// the predecessor's results before touching global memory (a no-op without the launch attribute) ----
__device__ __forceinline__ void pdl_enter() {
#ifdef MUSE_PDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
namespace prefill {

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
// Norm weights stay BF16 exactly as given; kernels form 1 + w in fp32 when they load them (the same value an fp32
// (1 + w) table would hold). g1p4: 4 consecutive weights (8-byte aligned) -> 1 + w.
DEVI float4 g1p4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
}
// clang-format off
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
// clang-format on
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// clang-format off
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// clang-format on
// shared -> global bulk copy (async proxy), tracked per thread with bulk groups
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;            // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;  // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;            // SWIZZLE_128B
  return d;
}

}  // namespace prefill

// Host: in the PDL form every launch allows programmatic stream serialization (each kernel's griddepcontrol pairs with
// it); the plain form launches without attributes. A launch error is raised (as a Python RuntimeError).
template <typename... KArgs, typename... Args>
static inline void okc_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g;
  cfg.blockDim = b;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  cfg.attrs = at;
  cfg.numAttrs = 0;
#ifdef MUSE_PDL
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.numAttrs = 1;
#endif
  const cudaError_t err = cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
  if (err != cudaSuccess) throw std::runtime_error(std::string("kernel launch: ") + cudaGetErrorString(err));
}"""


# ==== dense_bf16_gemm_cublaslt: m>=1 dense ====
# Dense BF16 GEMMs out [M, N] = x [M, K] @ W[N, K]^T (BF16 or FP32 output, FP32 accumulation) with cuBLASLt on a
# pinned configuration.
#
# The caller names each GEMM it will run here and the configuration it wants as a pin: (algo id, tile, stages, split-K,
# reduction scheme, CTA swizzling, custom option, workspace). prepare plans every GEMM once, among the configurations
# cuBLASLt's heuristic offers for that algo id within that workspace (the search limited to it, which reaches past the
# default heuristic's few picks), and keeps the one equal to the pin, or raises: the choice is fixed, never timed. A pin
# without workspace (0) also runs without one: such a configuration launches no workspace memset, which in a graph
# would break the programmatic launch chain from the previous kernel. Which (T, GEMM) pairs run here, with which pin,
# is the caller's table (the layer's LT_PIN). The state holds the cuBLASLt handle and the plans (opaque pointers from
# the extension, made by prepare and kept for the process: no process-wide state in the extension) and one persistent
# workspace: every GEMM here runs on one stream at a time (the layer's main stream).
#
# Derived from vjeux/okc-2026 (Apache License, Version 2.0): its cuBLASLt plan / info / run glue, with the algorithm
# pinned instead of timed in prepare.

dense_bf16_gemm_cublaslt_HOST_CPP = r"""// cuBLASLt dense GEMMs: a handle, the candidates of one (M, N, K) for
// one algo id, a candidate's configuration, a run.
// The handle and the plans are opaque pointers the caller's state keeps (dense_bf16_gemm_cublaslt.py's prepare):
// no process-wide state here.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <vector>
struct LtPlan {
  cublasLtHandle_t handle;
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t la, lb, lc;
  std::vector<cublasLtMatmulHeuristicResult_t> res;
};
#define LT_CHECK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, #call)
static LtPlan* plan_of(int64_t plan) { return reinterpret_cast<LtPlan*>(plan); }
int64_t lt_create() {
  cublasLtHandle_t handle = nullptr;
  TORCH_CHECK(cublasLtCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
  return reinterpret_cast<int64_t>(handle);
}
// The candidates of one (M, N, K) for one algo id: cuBLASLt's heuristic limited to that id (the fast algorithm's
// configurations carry internal state only the heuristic fills in, so a configuration is chosen among its results,
// not built field by field).
int64_t lt_plan(int64_t handle, int64_t M, int64_t N, int64_t K, bool out_f32, int64_t ws_bytes, int64_t algo_id) {
  auto* p = new LtPlan();
  p->handle = reinterpret_cast<cublasLtHandle_t>(handle);
  TORCH_CHECK(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "desc");
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  // column-major views: A = W^T (K x N, ld K) used transposed, B = X^T (K x M, ld K), C = out^T (N x M, ld N)
  const cudaDataType_t ct = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
  LT_CHECK(cublasLtMatrixLayoutCreate(&p->la, CUDA_R_16BF, K, N, K));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p->lb, CUDA_R_16BF, K, M, K));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p->lc, ct, N, M, N));
  cublasLtMatmulAlgo_t a;
  TORCH_CHECK(cublasLtMatmulAlgoInit(p->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct,
                                     (int)algo_id, &a) == CUBLAS_STATUS_SUCCESS,
              "lt_plan: algo id ", algo_id);
  cublasLtMatmulPreference_t pref;
  LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  const uint64_t ws = (uint64_t)ws_bytes;
  const uint32_t mode = CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID;
  LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_SEARCH_MODE, &mode, sizeof(mode)));
  constexpr int MAX_CANDIDATES = 64;  // configurations requested from the heuristic
  p->res.resize(MAX_CANDIDATES);
  for (auto& r : p->res) r.algo = a;
  int n = 0;
  // no candidate (n = 0) is not an error here: prepare reports the missing pin with its shape
  cublasLtMatmulAlgoGetHeuristic(p->handle, p->op, p->la, p->lb, p->lc, p->lc, pref, MAX_CANDIDATES, p->res.data(), &n);
  p->res.resize(n);
  LT_CHECK(cublasLtMatmulPreferenceDestroy(pref));
  return reinterpret_cast<int64_t>(p);
}
int64_t lt_nalgo(int64_t plan) { return (int64_t)plan_of(plan)->res.size(); }
// A candidate's configuration: tile, stages, split-K, reduction scheme, CTA swizzling, custom option.
std::vector<int64_t> lt_info(int64_t plan, int64_t i) {
  const auto& r = plan_of(plan)->res[i];
  const cublasLtMatmulAlgoConfigAttributes_t at[6] = {
      CUBLASLT_ALGO_CONFIG_TILE_ID,          CUBLASLT_ALGO_CONFIG_STAGES_ID,     CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
      CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
  std::vector<int64_t> out;
  for (auto attr : at) {
    int v = 0;
    size_t sz;
    LT_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&r.algo, attr, &v, sizeof(v), &sz));
    out.push_back(v);
  }
  return out;
}
void lt_run(int64_t plan, int64_t i, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  auto* p = plan_of(plan);
  const float alpha = 1.f, beta = 0.f;
  auto st = c10::cuda::getCurrentCUDAStream();
  auto s = cublasLtMatmul(p->handle, p->op, &alpha, w.data_ptr(), p->la, x.data_ptr(), p->lb, &beta, out.data_ptr(),
                          p->lc, out.data_ptr(), p->lc, &p->res[i].algo, ws.data_ptr(), (size_t)ws.numel(), st);
  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed: ", (int)s);
}
"""

# any (M, N, K) for which cuBLASLt offers the pinned configuration (else prepare raises)
dense_bf16_gemm_cublaslt_SHAPES = {((1, None), "dense")}
dense_bf16_gemm_cublaslt_DETERMINISTIC = True
dense_bf16_gemm_cublaslt_WORKSPACE_BYTES = 64 << 20


def dense_bf16_gemm_cublaslt_build():
    """The host-only extension (cuBLASLt glue in dense_bf16_gemm_cublaslt.cpp; no CUDA of its own, so no PDL form)."""
    cpp, functions = dense_bf16_gemm_cublaslt_HOST_CPP, ["lt_create", "lt_plan", "lt_nalgo", "lt_info", "lt_run"]
    flags = {"extra_cflags": ["-O3", "-std=c++20"], "extra_ldflags": ["-lcublasLt"]}
    return build("dense_bf16_gemm_cublaslt", cpp, None, functions, with_cuda=True, **flags)


def dense_bf16_gemm_cublaslt_prepare(gemms, *, device):
    """gemms: {key: (M, N, K, fp32 output, pin)} -> state: the extension, a cuBLASLt handle, the workspace, and per
    key the plan of its pin; then one warm run of each (_warm). A pin is the 8-tuple (algo id, tile, stages, split-K,
    reduction scheme, CTA swizzling, custom option, uses workspace), read by position."""
    ext = dense_bf16_gemm_cublaslt_build()
    handle = ext.lt_create()
    ws = torch.empty(dense_bf16_gemm_cublaslt_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    plans = {}
    for key, (M, N, K, f32, pin) in gemms.items():
        algo, cfg, use_ws = pin[0], tuple(pin[1:7]), pin[7]
        pid = ext.lt_plan(handle, M, N, K, f32, dense_bf16_gemm_cublaslt_WORKSPACE_BYTES if use_ws else 0, algo)
        hit = [a for a in range(ext.lt_nalgo(pid)) if tuple(ext.lt_info(pid, a)) == cfg]
        if len(hit) != 1:
            shape = f"M={M}, N={N}, K={K}"
            raise RuntimeError(
                f"dense_bf16_gemm_cublaslt: cuBLASLt offers {len(hit)} configurations {pin} for {key} ({shape})"
            )
        plans[key] = (pid, hit[0], use_ws)
    state = {"ext": ext, "handle": handle, "ws": ws, "plans": plans}
    dense_bf16_gemm_cublaslt__warm(state, gemms, device)
    return state


def dense_bf16_gemm_cublaslt__warm(state, gemms, device):
    """One run of each planned GEMM on dummy operands of its shape (uninitialized: the values are never read back), so
    that no algorithm's first launch (cuBLASLt's kernel load) lands in a timed or captured call. The operands are freed
    after each run; the caching allocator keeps the largest set (T 16384: up to ~450 MB) for the calls' own buffers."""
    for key, (M, N, K, f32, _) in gemms.items():
        x = torch.empty((M, K), dtype=torch.bfloat16, device=device)
        w = torch.empty((N, K), dtype=torch.bfloat16, device=device)
        out = torch.empty((M, N), dtype=torch.float32 if f32 else torch.bfloat16, device=device)
        dense_bf16_gemm_cublaslt_run(state, key=key, x=x, w=w, out=out)


def dense_bf16_gemm_cublaslt_run(state, key, x, w, out):
    """out = x @ w^T with the pinned configuration of `key`, on the current stream (with the workspace if its pin
    uses one)."""
    pid, a, use_ws = state["plans"][key]
    state["ext"].lt_run(pid, a, x, w, out, state["ws"] if use_ws else state["ws"][:0])


# ==== qkv_fp8_rope: m>=1 qkv_fp8_rope ====
# q/k prep between the qkv projection and attention, one block of 128 threads per token: per-head RMS-norm (eps 1e-5)
# of the 16 q and 2 k heads, RoPE on interleaved pairs (angle pos * inv_freq rounded to FP32, cos / sin in double), q
# to E4M3 (RNE, satfinite), k and v rows (divided by their scales when scaled) into the paged FP8 cache at cache_loc.
# qkv rows are [Q 1024 | K 128 | V 128 | gate 1024] (head dim 64). Elementwise and bandwidth-bound: one pass over the
# row, the norms reduced within 8-lane groups.
#
# Derived from vjeux/okc-2026 (Apache License, Version 2.0): a CUDA version of its Triton _qk_prep_kernel.

qkv_fp8_rope_HOST_CPP = r"""// Python bindings of qkv_fp8_rope's extension: tensors -> pointers and sizes for
// the launch wrappers in qkv_fp8_rope.cu.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
void qkv_fp8_rope_launch(const void* qkv, const void* pos, bool pos64, const void* loc, bool loc64, const float* invf,
                         void* q8, void* kc, void* vc, const float* ksc, const float* vsc, int T, bool rope,
                         bool scaled, cudaStream_t st);

static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }
void qkv_fp8_rope(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor invf, torch::Tensor q8,
                  torch::Tensor kc, torch::Tensor vc, torch::Tensor ksc, torch::Tensor vsc, bool rope, bool scaled) {
  // the kernel's fixed layout: contiguous BF16 qkv rows [Q 1024 | K 128 | V 128 | gate 1024], E4M3 q rows of 1024,
  // cache rows of 2 heads x 64 E4M3 bytes; one position and one cache row per token
  const int64_t T = qkv.size(0);
  TORCH_CHECK(qkv.is_contiguous() && qkv.dim() == 2 && qkv.size(1) == 2304 && qkv.scalar_type() == at::kBFloat16,
              "qkv_fp8_rope: qkv must be contiguous bf16 [T, 2304]");
  TORCH_CHECK(q8.is_contiguous() && q8.numel() == T * 1024, "qkv_fp8_rope: q8 must be contiguous [T, 1024]");
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous() && kc.numel() % 128 == 0 && vc.numel() % 128 == 0,
              "qkv_fp8_rope: k / v caches must be contiguous rows of 128 bytes");
  TORCH_CHECK(pos.numel() == T && loc.numel() == T, "qkv_fp8_rope: one position and one cache row per token");
  for (const auto& idx : {pos, loc})
    TORCH_CHECK(idx.scalar_type() == at::kLong || idx.scalar_type() == at::kInt, "qkv_fp8_rope: int32 / int64 indices");
  qkv_fp8_rope_launch(qkv.data_ptr(), pos.data_ptr(), pos.element_size() == 8, loc.data_ptr(), loc.element_size() == 8,
                      invf.data_ptr<float>(), q8.data_ptr(), kc.data_ptr(), vc.data_ptr(), ksc.data_ptr<float>(),
                      vsc.data_ptr<float>(), (int)T, rope, scaled, cur());
}
"""

qkv_fp8_rope_CUDA = r"""// q/k prep before attention, per token: RMS-norm of the 16 q and 2 k heads, RoPE, q to E4M3,
// k / v into the FP8 cache.
""" + COMMON_CUH + r"""

namespace prefill {

// ---- q/k prep, CUDA version of vjeux's Triton _qk_prep_kernel
constexpr int HEAD_DIM = 64;
constexpr int Q_COLS = 16 * HEAD_DIM;  // q heads
constexpr int KV_COLS = 2 * HEAD_DIM;  // k (or v) heads: one cache row
constexpr int K_COL = Q_COLS;          // qkv row: [Q 1024 | K 128 | V 128 | gate 1024]
constexpr int V_COL = Q_COLS + KV_COLS;
constexpr int QKV_COLS = 2 * Q_COLS + 2 * KV_COLS;
constexpr float RMS_EPS = 1e-5f;
constexpr int ROPE_THREADS = 128;  // 16 q heads x 8 lanes of 8 dims
DEVI uint32_t cvt_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI uint2 pack_e4m3x8(const float (&x)[8]) {
  return make_uint2(cvt_e4m3x2(x[0], x[1]) | (cvt_e4m3x2(x[2], x[3]) << 16),
                    cvt_e4m3x2(x[4], x[5]) | (cvt_e4m3x2(x[6], x[7]) << 16));
}
DEVI void load_bf16x8(const __nv_bfloat16* p, float (&x)[8]) {
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
template <bool ROPE>
DEVI void rms_norm_rope8(float (&x)[8], const float* cs, const float* sn, int d0) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float r = rsqrtf(ss / (float)HEAD_DIM + RMS_EPS);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= r;
  if constexpr (ROPE) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float c = cs[d0 / 2 + j], s = sn[d0 / 2 + j];
      const float e = x[2 * j], o = x[2 * j + 1];
      x[2 * j] = e * c - o * s;
      x[2 * j + 1] = e * s + o * c;
    }
  }
}
// One block of 128 threads per token. Per-head RMSNorm (RMS_EPS) of q (16 heads) and k (2 heads), RoPE on interleaved
// (even, odd) pairs with the angle pos * inv_freq[i] rounded to FP32 as in the Triton kernel (cos / sin evaluated in
// double, then rounded), E4M3 (RNE, satfinite) q rows and k / v cache rows (k and v divided by their scales when
// SCALED). Thread layout: q head tid / 8, dims 8 * (tid % 8) .. +7; threads 0..15 also do the k heads (head tid / 8),
// threads 16..31 the v row (dims 8 * (tid - 16) .. +7).
template <bool ROPE, bool SCALED, typename PT, typename LT>
__global__ void __launch_bounds__(ROPE_THREADS)
    qkv_fp8_rope_kernel(const __nv_bfloat16* __restrict__ qkv, const PT* __restrict__ pos, const LT* __restrict__ loc,
                        const float* __restrict__ invf, uint8_t* __restrict__ q8, uint8_t* __restrict__ kc,
                        uint8_t* __restrict__ vc, const float* __restrict__ ksc, const float* __restrict__ vsc) {
  __shared__ float s_cos[32], s_sin[32];
  const int t = blockIdx.x, tid = threadIdx.x;
  // positions, cache rows and the inverse frequencies are the layer's inputs and constants, not the predecessor's
  // results: the RoPE table is built before the dependency wait (under the predecessor's tail)
  const long long lrow = tid < 32 ? (long long)loc[t] : 0;
  if constexpr (ROPE) {
    if (tid < 32) {
      const float ang = __fmul_rn((float)pos[t], invf[tid]);
      double sd, cd;
      sincos((double)ang, &sd, &cd);
      s_cos[tid] = (float)cd;
      s_sin[tid] = (float)sd;
    }
  }
  pdl_enter();
  if constexpr (ROPE) __syncthreads();
  const __nv_bfloat16* row = qkv + (size_t)t * QKV_COLS;
  const int d0 = (tid & 7) * 8;
  {
    float x[8];
    load_bf16x8(row + (tid >> 3) * HEAD_DIM + d0, x);
    rms_norm_rope8<ROPE>(x, s_cos, s_sin, d0);
    *reinterpret_cast<uint2*>(q8 + (size_t)t * Q_COLS + (tid >> 3) * HEAD_DIM + d0) = pack_e4m3x8(x);
  }
  if (tid < 16) {  // k heads 0, 1 (the 8-lane groups of the reduction stay within one head)
    float x[8];
    load_bf16x8(row + K_COL + (tid >> 3) * HEAD_DIM + d0, x);
    rms_norm_rope8<ROPE>(x, s_cos, s_sin, d0);
    if constexpr (SCALED) {
      const float ks = *ksc;
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = __fdiv_rn(x[i], ks);
    }
    *reinterpret_cast<uint2*>(kc + lrow * KV_COLS + (tid >> 3) * HEAD_DIM + d0) = pack_e4m3x8(x);
  } else if (tid < 32) {  // v: no norm
    float x[8];
    const int dv = (tid - 16) * 8;
    load_bf16x8(row + V_COL + dv, x);
    if constexpr (SCALED) {
      const float vs = *vsc;
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = __fdiv_rn(x[i], vs);
    }
    *reinterpret_cast<uint2*>(vc + lrow * KV_COLS + dv) = pack_e4m3x8(x);
  }
}

}  // namespace prefill

// ---- host launch wrappers (they instantiate the templates that are built), called by the bindings in qkv_fp8_rope.cpp
using namespace prefill;

template <bool R, bool S, typename PT, typename LT>
static void launch_instance(const void* qkv, const void* pos, const void* loc, const float* invf, void* q8, void* kc,
                            void* vc, const float* ksc, const float* vsc, int T, cudaStream_t st) {
  okc_launch(qkv_fp8_rope_kernel<R, S, PT, LT>, dim3(T), dim3(ROPE_THREADS), 0, st, (const __nv_bfloat16*)qkv,
             (const PT*)pos, (const LT*)loc, invf, (uint8_t*)q8, (uint8_t*)kc, (uint8_t*)vc, ksc, vsc);
}
// positions and cache rows each int64 (the layer's inputs) or int32
template <bool R, bool S>
static void launch_index_types(const void* qkv, const void* pos, bool pos64, const void* loc, bool loc64,
                               const float* invf, void* q8, void* kc, void* vc, const float* ksc, const float* vsc,
                               int T, cudaStream_t st) {
  if (pos64 && loc64)
    launch_instance<R, S, long long, long long>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st);
  else if (pos64)
    launch_instance<R, S, long long, int>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st);
  else if (loc64)
    launch_instance<R, S, int, long long>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st);
  else
    launch_instance<R, S, int, int>(qkv, pos, loc, invf, q8, kc, vc, ksc, vsc, T, st);
}
void qkv_fp8_rope_launch(const void* qkv, const void* pos, bool pos64, const void* loc, bool loc64, const float* invf,
                         void* q8, void* kc, void* vc, const float* ksc, const float* vsc, int T, bool rope,
                         bool scaled, cudaStream_t st) {
  auto* launch = rope ? (scaled ? launch_index_types<true, true> : launch_index_types<true, false>)
                      : (scaled ? launch_index_types<false, true> : launch_index_types<false, false>);
  launch(qkv, pos, pos64, loc, loc64, invf, q8, kc, vc, ksc, vsc, T, st);
}
"""

qkv_fp8_rope_SHAPES = {((1, None), "qkv_fp8_rope")}  # tokens (one block each); positions / cache rows int32 or int64
qkv_fp8_rope_DETERMINISTIC = True
qkv_fp8_rope_HD = 64  # head dim (the CUDA's row layout is fixed: 16 q heads, 2 kv heads)
qkv_fp8_rope_HQ = 16


def qkv_fp8_rope_build(*, pdl=False):
    """The extension: the plain kernel, or with pdl its PDL form (griddepcontrol in the kernel, the launch allows
    programmatic stream serialization)."""
    cpp, cuda, extra = qkv_fp8_rope_HOST_CPP, qkv_fp8_rope_CUDA, ("--use_fast_math",)
    if pdl:
        # muse-pdl-begin
        return build("qkv_fp8_rope", cpp, cuda, ["qkv_fp8_rope"], extra=extra + ("-DMUSE_PDL",))
        # muse-pdl-end
        raise ValueError("qkv_fp8_rope: this file carries no PDL form")
    return build("qkv_fp8_rope", cpp, cuda, ["qkv_fp8_rope"], extra=extra)


def qkv_fp8_rope_prepare(*, device, theta, pdl=False):
    """The extension, the RoPE inverse frequencies of base theta (persistent), and one warm launch of each kernel
    instance (_warm)."""
    dims = torch.arange(0, qkv_fp8_rope_HD, 2, device=device).float()
    inv_freq = (1.0 / (theta ** (dims / qkv_fp8_rope_HD))).contiguous()
    state = {"ext": qkv_fp8_rope_build(pdl=pdl), "inv_freq": inv_freq}
    qkv_fp8_rope__warm(state, device)
    return state


def qkv_fp8_rope__warm(state, device):
    """One token through each of the 16 instances (rope, scaled, int32 / int64 positions and cache rows) on dummy
    buffers (its own one-row cache), so that no kernel's first launch (its lazy load) lands in a timed or captured
    call."""
    qkv = torch.zeros((1, 2304), dtype=torch.bfloat16, device=device)
    q8 = torch.empty((1, qkv_fp8_rope_HQ * qkv_fp8_rope_HD), dtype=torch.uint8, device=device)
    kc, vc = (torch.zeros((1, 2, qkv_fp8_rope_HD), dtype=torch.float8_e4m3fn, device=device) for _ in range(2))
    one = torch.ones((1,), dtype=torch.float32, device=device)
    for rope in (False, True):
        for scaled in (False, True):
            for pos_t in (torch.int32, torch.int64):
                for loc_t in (torch.int32, torch.int64):
                    pos = torch.zeros((1,), dtype=pos_t, device=device)
                    loc = torch.zeros((1,), dtype=loc_t, device=device)
                    qkv_fp8_rope_run(
                        state,
                        qkv=qkv,
                        positions=pos,
                        cache_loc=loc,
                        k_scale=one,
                        v_scale=one,
                        q8=q8,
                        k_cache=kc,
                        v_cache=vc,
                        rope=rope,
                        scaled=scaled,
                    )


def qkv_fp8_rope_run(state, qkv, positions, cache_loc, k_scale, v_scale, q8, k_cache, v_cache, *, rope, scaled):
    """q8 [T, 1024] (E4M3 bytes) and the new rows of k_cache / v_cache, on the current stream."""
    state["ext"].qkv_fp8_rope(
        qkv,
        positions,
        cache_loc,
        state["inv_freq"],
        q8,
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        k_scale,
        v_scale,
        rope,
        scaled,
    )


# ==== attn_fp8_extend: m>=1 attention ====
# Causal prefill attention over a paged FP8 KV cache (head dim 64, 16 q heads / 2 kv heads, E4M3 q, k and v),
# with the output RMS-norm * sigmoid(gate) fused: out [B * L, 1024] BF16. ZhimaoL's fmha7 with the N72 P.V.
#
# Two launches per call (three with key splits). stage_kv stages each request's attended keys / values from the paged
# cache into 16 KB tiles of 128 keys (K as K-major core matrices; V^T N-group-major with the keys of each 32-key chunk
# in the QK^T accumulator's register order, so P feeds the P.V wgmma from registers). The attention kernel runs one CTA
# per (8 x NC query tokens, kv head, key split): NC consumer warpgroups (3 or 4, ping-ponging their wgmma issue) and a
# producer warpgroup whose one thread streams the tiles into an 8-slot ring. Per key block: S = Q K^T (FP8 wgmma, f16
# accumulation; Q from shared memory with NC = 4), masks, a lazy running max (rescale only when a score exceeds the max
# by 0.75 in log2 units; FP32 max and rescale), P = 2^(s - m + 8) by an APPROXIMATE exp2 written straight as its E4M3
# code (one f16 FMA per score pair; within +-3.03% of the exact exp2 up to a common factor that the row sum cancels; the
# challenge rules allow it, as P is stored in E4M3), then P [V | 1] as one m64n72k32 wgmma (FP32 accumulation) whose 8
# ones columns are the row sum of the rounded P, folded into FP32 registers every block. Unsplit: the norm * gate
# epilogue writes out; split: f16 normalized partials and FP32 (max, sum), merged in FP32 by combine (with the
# epilogue). The warpgroup count and split come from a cost model of the shape (`config`).
#
# DETERMINISTIC: no atomics; the split count is a function of the shape and combine merges the splits in a fixed
# order, so a replay is bitwise.
#
# Portions from keell0renz/muse-open-kernel-challenge (commit 890809c), from ZhimaoL's sglang fork (fmha7, N72),
# Apache License 2.0 (the CHANGES list: attn_fp8_extend.cu's header).

attn_fp8_extend_HOST_CPP = r"""// Python bindings of attn_fp8_extend's extension: tensors ->
// pointers and sizes for the launch wrappers in attn_fp8_extend.cu.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
cudaError_t attn_fp8_extend_setup();
void attn_fp8_extend_launch(const void* q, const void* kvt, void* out, void* po, void* pml, const int* seq,
                            const float* ks, const float* vs, float smqk, int B, int L, int capblks, int S, int win,
                            int nc, const void* gate, int gstride, float eps, cudaStream_t st);
void attn_fp8_extend_stage_kv_launch(const void* kc, const void* vc, void* kvt, const int* pt, const int* seq,
                                     int pt_stride, int pagelog, int capblks, int B, int L, int win, cudaStream_t st);
void attn_fp8_extend_combine_launch(const void* po, const void* pml, void* out, int rows, int S, const void* gate,
                                    int gstride, float eps, cudaStream_t st);

// qkv's columns (BF16): [Q 1024 | K 128 | V 128 | gate 1024]
constexpr int QKV_Q_COLS = 1024;
constexpr int QKV_KV_COLS = 128;
constexpr int QKV_GATE_COL = QKV_Q_COLS + 2 * QKV_KV_COLS;

static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }
static const void* gate_of(const torch::Tensor& qkv) {
  return reinterpret_cast<const at::BFloat16*>(qkv.data_ptr()) + QKV_GATE_COL;
}
void setup() {
  const cudaError_t e = attn_fp8_extend_setup();
  TORCH_CHECK(
      e == cudaSuccess,
      "attn_fp8_extend: cudaFuncSetAttribute (the attention kernel's dynamic shared memory): ", cudaGetErrorString(e));
}
void stage_kv(torch::Tensor kc, torch::Tensor vc, torch::Tensor kvt, torch::Tensor page_table, torch::Tensor seq_lens,
              int64_t pagelog, int64_t capblks, int64_t L, int64_t window) {
  attn_fp8_extend_stage_kv_launch(kc.data_ptr(), vc.data_ptr(), kvt.data_ptr(), page_table.data_ptr<int>(),
                                  seq_lens.data_ptr<int>(), (int)page_table.stride(0), (int)pagelog, (int)capblks,
                                  (int)seq_lens.size(0), (int)L, (int)window, cur());
}
void attention(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
               torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e, int64_t L,
               int64_t capblks, int64_t split, int64_t window, int64_t nc, torch::Tensor qkv, double eps) {
  attn_fp8_extend_launch(q.data_ptr(), kvt.data_ptr(), out.data_ptr(), po.data_ptr(), pml.data_ptr(),
                         seq_lens.data_ptr<int>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
                         (float)smqk_log2e, (int)seq_lens.size(0), (int)L, (int)capblks, (int)split, (int)window,
                         (int)nc, gate_of(qkv), (int)qkv.stride(0), (float)eps, cur());
}
void combine(torch::Tensor po, torch::Tensor pml, torch::Tensor out, int64_t rows, int64_t split, torch::Tensor qkv,
             double eps) {
  attn_fp8_extend_combine_launch(po.data_ptr(), pml.data_ptr(), out.data_ptr(), (int)rows, (int)split, gate_of(qkv),
                                 (int)qkv.stride(0), (float)eps, cur());
}
"""

attn_fp8_extend_CUDA = r"""// FP8 prefill attention for Muse Spark (head dim 64, 16 q / 2 kv heads, paged E4M3 cache),
// output RMS-norm * sigmoid(gate) fused. Licensed under the Apache License, Version 2.0. Derived from ZhimaoL's
// attention kernels (fmha7 with the N72 P.V from his sglang fork; the E4M3-code exp2 of his wst kernels) via
// keell0renz/muse-open-kernel-challenge (commit 890809c), Apache License 2.0.
//
// CHANGES (against keell0renz's pf_n72 copy of ZhimaoL's source):
// - only the built configuration kept: 3 or 4 consumer warpgroups (the template parameter NC, QSM = NC == 4) and the
//   8-stage ring; the unreachable options (trace, inline producer, PIPE, DBP, SPEC, PEEL, ablations), the unused ones
//   row, the non-N72 P.V / row-sum path, the debug hooks and the unused kernels (gather_k, combine) removed;
// - P's exp2 written straight as its E4M3 code by one f16 FMA (Schraudolph), replacing the piecewise-linear exp2 and
//   the cvt to E4M3; P's scale 2^8; one f16 score scale for the codes, the max and the rescale;
// - stage_kv and the attention kernel derive each request's staged key count from the cache lengths seq_lens
//   (no lens kernel or lens output);
// - programmatic dependent launch (the PDL form) across qkv_fp8_rope, stage_kv, attention and combine;
// - host launches through okc_launch; shared-memory attributes set once in prepare (setup, checked).
""" + COMMON_CUH + r"""
#include <cuda_fp16.h>

namespace attn_fp8_extend {

// ---- programmatic dependent launch, the two halves of pdl_enter (common.cuh) placed apart (no-ops in the plain form)
DEVI void pdl_trigger() {
#ifdef MUSE_PDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
DEVI void pdl_wait() {
#ifdef MUSE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// ---- this module's PTX wrappers: common.cuh's namesakes differ in clobbers and state spaces, which changes the
// kernels' machine code
DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N));
}

DEVI void mbar_init(unsigned bar, unsigned count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
DEVI void mbar_arrive(unsigned bar) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar) : "memory"); }
DEVI void mbar_expect_tx(unsigned bar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// clang-format off
DEVI void bulk_g2s(void* smem_dst, const void* gsrc, unsigned bytes, unsigned bar) {
  unsigned sd = (unsigned)__cvta_generic_to_shared(smem_dst);
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(sd), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DEVI void mbar_wait(unsigned bar, unsigned phase) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
// try_wait's suspend-time hint (ns): the thread may sleep up to this long per try instead of spinning
constexpr int MBAR_SUSPEND_HINT_NS = 10000000;
DEVI void mbar_wait_sleep(unsigned bar, unsigned phase) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
      "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase), "r"(MBAR_SUSPEND_HINT_NS) : "memory");
}
// clang-format on
// non-blocking mbarrier phase test (1 if the phase with this parity has completed)
DEVI unsigned mbar_test(unsigned bar, unsigned phase) {
  unsigned r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r)
               : "r"(bar), "r"(phase)
               : "memory");
  return r;
}
DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// empty asm operands: keep the compiler from moving register banks across the wgmma fences
DEVI void fence_reg(unsigned& x) { asm volatile("" : "+r"(x)); }
DEVI void fence_reg(float& x) { asm volatile("" : "+f"(x)); }
template <int N>
DEVI void fence_regs(unsigned (&b)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) fence_reg(b[i]);
}
template <int N>
DEVI void fence_regs(float (&b)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) fence_reg(b[i]);
}

// no-swizzle wgmma descriptors from a precomputed low word (address >> 4 | LBO << 16), with the stride byte offset
// (SBO, bits 32..45 in 16 B units) 128 B or 1024 B
DEVI unsigned long long desc_sbo128(unsigned lo) { return (unsigned long long)lo | (8ull << 32); }
DEVI unsigned long long desc_sbo1024(unsigned lo) { return (unsigned long long)lo | (64ull << 32); }

// S = Q K^T for 64 rows x 128 keys, k = 32 per call (f16 accumulation; ACC = 0 overwrites S): Q from registers (the
// A fragment, rs) or from shared memory (by descriptor, ss)
// clang-format off
template <int ACC>
DEVI void wgmma_m64n128k32_f16_rs(unsigned* d, unsigned* a, unsigned long long db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
        "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
      : "l"(db), "n"(ACC));
}
template <int ACC>
DEVI void wgmma_m64n128k32_f16_ss(unsigned* d, unsigned long long da, unsigned long long db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      " %32, %33, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "l"(da), "l"(db), "n"(ACC));
}
// O | l += P [V | 1] for 64 rows, n = 64 dims + 8 ones columns (the row sum), k = 32 keys per call, FP32 accumulation
DEVI void wgmma_m64n72k32_f32_rs(float* d, unsigned* a, unsigned long long db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3\n"
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,"
      "%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
      "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
      : "l"(db), "n"(1));
}
// clang-format on

DEVI __half2 as_half2(unsigned v) { return *reinterpret_cast<__half2*>(&v); }
DEVI unsigned as_u32(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }
DEVI unsigned prmt(unsigned a, unsigned b, unsigned sel) {
  unsigned r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
// the key at position pos (< 32) of a 32-key chunk of the staged V^T: the QK^T accumulator's register order, so that
// the packed P registers are directly the A fragment of the P.V wgmma
DEVI int vt_chunk_key(int pos) { return (pos & 1) | (((pos >> 2) & 3) << 1) | (((pos >> 1) & 1) << 3) | (pos & 16); }

constexpr int RING_SLOTS = 8;
constexpr int K_BYTES = 8192;       // a staged tile's K half: 128 keys x 64 dims, K-major core matrices
constexpr int TILE_BYTES = 16384;   // staged 128-key tile: K (8 KB) | V^T (8 KB, N-group-major)
constexpr int SLOT_BYTES = 17408;   // ring slot: the tile + 1 KB ones group (N72's 9th N group: the row sum)
constexpr int BAR_BYTES = 512;      // the full and empty mbarriers (128 B), padded
constexpr int Q_SMEM_BYTES = 4096;  // NC = 4: one consumer warpgroup's Q (64 rows x 64 B) in shared memory
// slot s (s < 8) offsets without a multiply, in bytes (17408 s = 16384 s | 1024 s) and in descriptor units of 16 B
// (1088 s = 1024 s | 64 s): no carries
#define SLOT_SMEM_OFF(s) ((((unsigned)(s)) << 14) | (((unsigned)(s)) << 10))
#define SLOT_DESC_OFF(s) ((((unsigned)(s)) << 10) | (((unsigned)(s)) << 6))
constexpr unsigned F16_NEG_INF = 0xFC00;  // a masked score
// P is approximate, as the challenge rules allow (P stored in E4M3, its exp2 approximated). With x = s qk2 - m in log2
// units (x <= 0.75 under the lazy max), P is the E4M3 rounding of the octave-linear 2^(x + 8) (Schraudolph), whose
// code is 8 x + 120 (exponent floor(x) + 15, mantissa 8 frac(x)); codes are at most 126 (448): 8 x + 120 < 126.5.
// One f16 FMA t = s (8 qk2) + kc, kc = 1144 - 8 m, lands it in [1024, 2048), where the f16 ulp is 1: t's single
// rounding is the code's round-to-nearest-even and t's low byte is the code; max(t, 1024) gives code 0 below (a masked
// -inf too). The FMA's input is x itself: qk2 is the f16 8 qk2 over 8, and m = (1144 - kc) / 8 for kc = 1144 - 8 max
// rounded down to f16 (m >= the max but for FP32 rounding, a 1/8-octave grid while kc >= 1024).
// Error, every reachable FMA input swept: +0 / +6.15% of the exact 2^(x + 8), i.e. +-3.03% around a common factor
// 1.0303 for P >= 2^-6 (x >= -14); the factor cancels, as P.V and the row sum use the same P (N72's ones columns).
// Below, the linear code underestimates (P < 2^-6: below 2^-14 of the row's max) and x < -15 gives 0. The rescale
// factor exp2(m_old - m_new) stays exact.

// The running max's start. Finite: a row whose scores are all masked (-inf) in a warp that rescales gets
// kc = RD_f16(1144 - 8 MAX_INIT) = 65504 (not inf) and a finite new max, so exp2(m_old - m_new) is 0, not NaN
// (inf - inf), and so is combine's weight l 2^(m - M) of a split that saw no key of the row. Far below any unmasked
// score (log2 units), so a row's first unmasked key moves the max.
constexpr float MAX_INIT = -30000.0f;

// Masks (causal diagonal; with WINDOWED the window's lower edge), the lazy running max (rescale only when a score
// exceeds m + 0.75 in log2 units; the warp votes), then P's E4M3 code of every score in place (in each f16's low
// byte). Returns whether the max moved (al: the rescale factors). kc = 1144 - 8 m (f16): the code's offset.
template <int WINDOWED>
DEVI int scores_to_p_codes(unsigned (&s)[32], float (&m)[2], float (&al)[2], __half2 (&kc)[2], float qk2f,
                           __half2 qk8h2, int diag, int j0, int lim0, int t, int lowm, int lo0) {
  if (WINDOWED && lowm) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
      int k0 = j0 + 2 * t + 8 * j;
      if (k0 < lo0) s[2 * j] = (s[2 * j] & 0xFFFF0000u) | F16_NEG_INF;
      if (k0 + 1 < lo0) s[2 * j] = (s[2 * j] & 0x0000FFFFu) | (F16_NEG_INF << 16);
      if (k0 < lo0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | F16_NEG_INF;
      if (k0 + 1 < lo0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (F16_NEG_INF << 16);
    }
  }
  if (diag) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
      int k0 = j0 + 2 * t + 8 * j;
      if (k0 > lim0) s[2 * j] = (s[2 * j] & 0xFFFF0000u) | F16_NEG_INF;
      if (k0 + 1 > lim0) s[2 * j] = (s[2 * j] & 0x0000FFFFu) | (F16_NEG_INF << 16);
      if (k0 > lim0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | F16_NEG_INF;
      if (k0 + 1 > lim0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (F16_NEG_INF << 16);
    }
  }
  al[0] = 1.0f;
  al[1] = 1.0f;
  __half2 t0v[8], t1v[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    t0v[j] = __hmax2(as_half2(s[4 * j]), as_half2(s[4 * j + 2]));
    t1v[j] = __hmax2(as_half2(s[4 * j + 1]), as_half2(s[4 * j + 3]));
  }
#pragma unroll
  for (int st = 4; st > 0; st >>= 1)
#pragma unroll
    for (int j = 0; j < 8; j++)
      if (j < st) {
        t0v[j] = __hmax2(t0v[j], t0v[j + st]);
        t1v[j] = __hmax2(t1v[j], t1v[j + st]);
      }
  const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
  const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
  const bool ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
  const int resc = !__all_sync(0xFFFFFFFFu, ok);
  if (resc) {
    float r0 = f0, r1 = f1;
    r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
    r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
    r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
    r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
    const __half k0 = __float2half_rd(1144.0f - 8.0f * fmaxf(m[0], r0 * qk2f));
    const __half k1 = __float2half_rd(1144.0f - 8.0f * fmaxf(m[1], r1 * qk2f));
    const float mn0 = (1144.0f - __half2float(k0)) * 0.125f;
    const float mn1 = (1144.0f - __half2float(k1)) * 0.125f;
    al[0] = exp2f(m[0] - mn0);
    al[1] = exp2f(m[1] - mn1);
    m[0] = mn0;
    m[1] = mn1;
    kc[0] = __half2half2(k0);
    kc[1] = __half2half2(k1);
  }
  const __half2 h1024 = __float2half2_rn(1024.0f);
#pragma unroll
  for (int j = 0; j < 32; j++) s[j] = as_u32(__hmax2(__hfma2(as_half2(s[j]), qk8h2, kc[j & 1]), h1024));
  return resc;
}

// P's codes (the f16 low bytes) -> E4M3 pairs in the A-fragment order of the P.V wgmma
DEVI void pack_p_fragment(const unsigned (&s)[32], unsigned (&pk)[16]) {
#pragma unroll
  for (int js = 0; js < 4; js++) {
    pk[4 * js] = prmt(s[8 * js], s[8 * js + 2], 0x6420);
    pk[4 * js + 1] = prmt(s[8 * js + 1], s[8 * js + 3], 0x6420);
    pk[4 * js + 2] = prmt(s[8 * js + 4], s[8 * js + 6], 0x6420);
    pk[4 * js + 3] = prmt(s[8 * js + 5], s[8 * js + 7], 0x6420);
  }
}

// S = Q K^T over the 64 dims in two k = 32 steps (K's next 32 dims at +4 KB, NC = 4's Q at +2 KB)
template <bool QSM>
DEVI void issue_qk(unsigned (&s)[32], unsigned (&qf)[8], unsigned dqa, unsigned dlo) {
  wgmma_fence();
  if (QSM) {
    wgmma_m64n128k32_f16_ss<0>(s, desc_sbo128(dqa), desc_sbo128(dlo));
    wgmma_m64n128k32_f16_ss<1>(s, desc_sbo128(dqa + 128), desc_sbo128(dlo + 256));
  } else {
    wgmma_m64n128k32_f16_rs<0>(s, qf, desc_sbo128(dlo));
    wgmma_m64n128k32_f16_rs<1>(s, qf + 4, desc_sbo128(dlo + 256));
  }
  wgmma_commit();
}
// O | l += P [V | 1] over the block's 128 keys in four k = 32 steps (V^T's next 32 keys at +256 B)
DEVI void issue_pv(float (&acc)[36], unsigned (&pk)[16], unsigned dlo) {
  fence_regs(acc);
  fence_regs(pk);
  wgmma_fence();
#pragma unroll
  for (int js = 0; js < 4; js++) wgmma_m64n72k32_f32_rs(acc, pk + 4 * js, desc_sbo1024(dlo + js * 16));
  wgmma_commit();
}
// l lives in FP32 registers, never in the wgmma accumulator (the FP8 wgmma accumulator drops the low bits of small
// addends against a grown sum): the l columns acc[32..35] hold one block's row sums, folded here and restarted.
DEVI void fold_row_sum(float (&acc)[36], float (&l)[2], const float (&al)[2], int resc) {
  if (resc) {
#pragma unroll
    for (int j = 0; j < 8; j++) {  // the 32 P.V entries only
      acc[4 * j] *= al[0];
      acc[4 * j + 1] *= al[0];
      acc[4 * j + 2] *= al[1];
      acc[4 * j + 3] *= al[1];
    }
    l[0] = (l[0] + acc[32]) * al[0];
    l[1] = (l[1] + acc[34]) * al[1];
  } else {
    l[0] += acc[32];
    l[1] += acc[34];
  }
  // restart the l columns in place (x * an opaque +0): a plain "= 0.f" (or x -= x) makes ptxas serialize every
  // wgmma (C7511, insufficient register resources); l columns are finite and >= 0, so x * +0 = +0 exactly
  float z0;
  asm("mov.b32 %0, 0;" : "=f"(z0));
  acc[32] *= z0;
  acc[33] *= z0;
  acc[34] *= z0;
  acc[35] *= z0;
}

// One key block kt >= 1 of a consumer warpgroup: QK(kt) and PV(kt - 1) (P from pk) issued together in the warpgroup's
// ping-pong turn, the softmax of S(kt) under PV, then P(kt) into pk. rdy: the block's full barrier was seen complete
// by the previous block's test.
template <int WINDOWED, bool QSM, int NC>
DEVI void key_block(int kt, unsigned (&pk)[16], float (&acc)[36], float (&l)[2], float (&m)[2], float (&al)[2],
                    __half2 (&kc)[2], unsigned (&qf)[8], unsigned mb, int cw, unsigned dqk, unsigned dpv, int kb0,
                    int dgt, int lim, int t, int win, float qk2f, __half2 qk8h2, unsigned& rdy, unsigned dqa) {
  unsigned s[32];
  const unsigned sl = (unsigned)kt & (RING_SLOTS - 1);
  const unsigned slp = (unsigned)(kt - 1) & (RING_SLOTS - 1);
  if (!rdy) mbar_wait(mb + sl * 8, ((unsigned)kt / RING_SLOTS) & 1);
  named_bar_sync(1 + cw, 256);
  issue_qk<QSM>(s, qf, dqa, dqk + SLOT_DESC_OFF(sl));
  issue_pv(acc, pk, dpv + SLOT_DESC_OFF(slp));
  named_bar_arrive(1 + (cw + 1) % NC, 256);
  // the next stage's full barrier, tested now so the test latency hides under the QK wait
  rdy = mbar_test(mb + ((unsigned)(kt + 1) & (RING_SLOTS - 1)) * 8, ((unsigned)(kt + 1) / RING_SLOTS) & 1);
  wgmma_wait<1>();
  fence_regs(s);
  const int j0 = (kb0 + kt) << 7;
  const int resc = scores_to_p_codes<WINDOWED>(s, m, al, kc, qk2f, qk8h2, j0 + 127 > dgt, j0, lim, t,
                                               WINDOWED ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
  wgmma_wait<0>();
  fence_regs(acc);
  fence_regs(pk);
  mbar_arrive(mb + RING_SLOTS * 8 + slp * 8);
  fold_row_sum(acc, l, al, resc);
  pack_p_fragment(s, pk);
  fence_regs(pk);
}

// One CTA = 8 * NC query tokens x the 8 query heads of one kv head (blockIdx.y = request * 2 + kv head) x one key
// split (blockIdx.z, SPLIT_KV). Warpgroup 0 produces: one thread streams the staged 16 KB K | V^T tiles into the
// 8-slot ring with bulk copies; warpgroups 1..NC consume 8 tokens x 8 heads (64 rows) each. Query blocks run heaviest
// (latest) first. Unsplit: the output norm * gate epilogue writes out; split: normalized f16 partials po and their
// (max, sum) pml for combine. WINDOWED: a sliding window of win keys (win > 0).
//
// Synchronization:
// - ring: the CTA's key tile kt sits in slot kt % 8. full[s] (count 1) completes with the producer thread's
//   arrive.expect_tx(TILE_BYTES) and the bulk copy's bytes; the consumers wait it with parity (kt / 8) & 1 unless the
//   previous block's test saw it complete (rdy). empty[s] (count 128 * NC, every consumer thread) is arrived once
//   PV(kt), the slot's last read, has completed (in block kt + 1); the producer waits it with parity (kt / 8 - 1) & 1
//   before refilling the slot. Only wgmma reads the slots (async proxy, as the bulk copies write them), so no proxy
//   fence precedes the empty arrive. Each slot's 1 KB ones group is written once, before the ring starts (then a
//   proxy fence), and never refilled. Every consumer warpgroup runs the same NT blocks, so the barrier counts match.
// - named barriers (0 is __syncthreads): 1 + cw (1..NC) is consumer warpgroup cw's ping-pong turn, completed by cw's
//   bar.sync and the bar.arrive of warpgroup cw - 1 (mod NC) after its issue (256 threads), so the warpgroups issue
//   their wgmmas in the order 0, 1, ..., NC - 1, 0, ...; warpgroup NC - 1 opens 0's first turn, and 0 takes the last
//   arrive (from NC - 1) after its loop. 8 + cw (8..11, NC = 4 only): warpgroup cw's own Q store (128 threads),
//   before its wgmmas read Q from shared memory.
// - PDL: only the producer waits (for stage_kv's tiles, before its first bulk copy). The consumers read Q
//   (qkv_fp8_rope), seq_lens, the scales and the gate, and write out / po / pml, without a wait: stage_kv lets this
//   grid launch only after each of its blocks waited for qkv_fp8_rope (so every earlier grid is complete), and
//   stage_kv touches none of them.
template <int SPLIT_KV, int WINDOWED, int NC>
__global__ void __launch_bounds__(128 * (NC + 1), 1)
    attn_fp8_extend_kernel(const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt,
                           __nv_bfloat16* __restrict__ out, __half* __restrict__ po, float2* __restrict__ pml,
                           const int* __restrict__ seq_lens, const float* __restrict__ k_scale,
                           const float* __restrict__ v_scale, float smqk_log2e, int B, int L, int capblks, int win,
                           const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps) {
  constexpr bool QSM = NC == 4;  // Q in shared memory (the A operand by descriptor): the registers NC = 4 lacks
  constexpr int QB = 8 * NC;
  pdl_trigger();
  const int tid = threadIdx.x;
  const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
  const int qs = (gridDim.x - 1 - blockIdx.x) * QB;
  const int sq = seq_lens[b];
  const int len = WINDOWED ? sq + L - max(sq - (win - 1), 0) : sq + L;  // staged keys (stage_kv's start)
  const int ctx = len - L;
  const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
  const int KLO = WINDOWED ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
  int kb0 = KLO, kb1 = NTF;
  if (SPLIT_KV) {
    kb0 = KLO + (int)(((long long)(NTF - KLO) * blockIdx.z) / gridDim.z);
    kb1 = KLO + (int)(((long long)(NTF - KLO) * (blockIdx.z + 1)) / gridDim.z);
  }
  const int NT = kb1 - kb0;
  const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)(b * 2 + kvh) * capblks + kb0) * TILE_BYTES;

  // shared memory: RING_SLOTS ring slots | full and empty mbarriers (BAR_BYTES) | QSM: Q, 4 KB per consumer
  extern __shared__ __align__(1024) char smem[];
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
  const unsigned mb = sbase + RING_SLOTS * SLOT_BYTES;  // full[s] at mb + 8 s, empty[s] at mb + 64 + 8 s
  if (tid < RING_SLOTS) {
    mbar_init(mb + tid * 8, 1);
    mbar_init(mb + RING_SLOTS * 8 + tid * 8, 128 * NC);
  }
  for (int i = tid; i < RING_SLOTS * 256; i += blockDim.x)  // each slot's 1 KB ones group: E4M3 1.0
    reinterpret_cast<unsigned*>(smem + (i >> 8) * SLOT_BYTES + TILE_BYTES)[i & 255] = 0x38383838u;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  const int wg = tid >> 7;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (tid == 0) {
      pdl_wait();  // the staged tiles (stage_kv)
      for (int kt = 0; kt < NT; kt++) {
        const int ps = kt % RING_SLOTS, pr = kt / RING_SLOTS;
        if (pr > 0) mbar_wait_sleep(mb + RING_SLOTS * 8 + ps * 8, (pr - 1) & 1);
        mbar_expect_tx(mb + ps * 8, TILE_BYTES);
        bulk_g2s(smem + SLOT_SMEM_OFF(ps), src + (size_t)kt * TILE_BYTES, TILE_BYTES, mb + ps * 8);
      }
    }
    return;
  }
  // registers per thread, from the launch's (ptxas: 96 for NC = 4, 128 for NC = 3; the CTA's pool): the producer
  // drops to 24, the consumers rise to 112 (NC = 4: 128 * 24 + 512 * 112 = 60416 <= 640 * 96 = 61440) or 160
  // (NC = 3: 128 * 24 + 384 * 160 = 64512 <= 512 * 128 = 65536)
  if (NC == 4)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  else
    asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = __shfl_sync(0xFFFFFFFFu, wg - 1, 0);           // consumer warpgroup 0..NC - 1 (warp-uniform)
  const int wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);  // warp in the warpgroup
  const int lane = tid & 31;
  const int t = lane & 3;
  const int h = lane >> 2;  // the lane's query head (of the kv head's 8); its tokens: tok0 and tok0 + 1

  // the scores' scale in log2 units, x 8 in f16 for the code's FMA; the max and the rescale use the same scale
  const __half2 qk8h2 = __float2half2_rn(8.0f * k_scale[0] * smqk_log2e);
  const float qk2f = __low2float(qk8h2) * 0.125f;
  const float vs = v_scale[0];

  unsigned qf[8];
  const int tok0 = qs + 8 * cw + 2 * wiw;
#pragma unroll
  for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
      const int tok = tok0 + rr;
      const unsigned char* qp = q + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64 + sl2 * 32 + 4 * t;
      qf[4 * sl2 + rr] = (tok < L) ? *reinterpret_cast<const unsigned*>(qp) : 0u;
      qf[4 * sl2 + rr + 2] = (tok < L) ? *reinterpret_cast<const unsigned*>(qp + 16) : 0u;
    }

  float m[2] = {MAX_INIT, MAX_INIT}, l[2] = {0.f, 0.f}, al[2];
  // any finite kc: without a rescale every score is <= MAX_INIT + 0.75 and its code is 0
  __half2 kc[2] = {__float2half2_rn(1144.0f), __float2half2_rn(1144.0f)};
  float acc[36];
#pragma unroll
  for (int i = 0; i < 36; i++) acc[i] = 0.f;
  unsigned pk[16];
  const unsigned dqk = ((sbase >> 4) & 0x3FFF) | (128u << 16);            // K: LBO 2048 B
  const unsigned dpv = (((sbase + K_BYTES) >> 4) & 0x3FFF) | (8u << 16);  // V^T N-group-major: LBO 128 B
  const unsigned qsm = sbase + RING_SLOTS * SLOT_BYTES + BAR_BYTES + cw * Q_SMEM_BYTES;
  const unsigned dqa = ((qsm >> 4) & 0x3FFF) | (64u << 16);
  if (QSM) {
#pragma unroll
    for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
      for (int rr = 0; rr < 2; rr++)
#pragma unroll
        for (int hk = 0; hk < 2; hk++) {
          const unsigned a = qsm + (2 * sl2 + hk) * 1024 + (wiw * 2 + rr) * 128 + h * 16 + 4 * t;
          asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(qf[4 * sl2 + rr + 2 * hk]) : "memory");
        }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(8 + cw, 128);
  }
  const int lim = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw + 2 * wiw, 0);  // warp-uniform
  const int dgt = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw, 0);
  unsigned rdy = 0;

  if (NT > 0) {
    {
      unsigned s[32];
      mbar_wait(mb, 0);
      issue_qk<QSM>(s, qf, dqa, dqk);
      wgmma_wait<0>();
      fence_regs(s);
      const int j0 = kb0 << 7;
      scores_to_p_codes<WINDOWED>(s, m, al, kc, qk2f, qk8h2, j0 + 127 > dgt, j0, lim, t,
                                  WINDOWED ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
      pack_p_fragment(s, pk);
    }
    // ping-pong: warpgroup cw issues its block after cw - 1 (barrier 1 + cw, 256 threads: two warpgroups)
    if (NT > 1 && cw == NC - 1) named_bar_arrive(1, 256);
    for (int kt = 1; kt < NT; kt++)
      key_block<WINDOWED, QSM, NC>(kt, pk, acc, l, m, al, kc, qf, mb, cw, dqk, dpv, kb0, dgt, lim, t, win, qk2f, qk8h2,
                                   rdy, dqa);
    if (NT > 1 && cw == 0) named_bar_sync(1, 256);
    issue_pv(acc, pk, dpv + SLOT_DESC_OFF((unsigned)(NT - 1) & (RING_SLOTS - 1)));
    wgmma_wait<0>();
    fence_regs(acc);
    l[0] += acc[32];
    l[1] += acc[34];
  }

  const float inv0 = vs / fmaxf(l[0], 1e-37f);
  const float inv1 = vs / fmaxf(l[1], 1e-37f);
#pragma unroll
  for (int rr = 0; rr < 2; rr++) {
    const int tok = tok0 + rr;
    if (tok >= L) continue;
    const float inv = rr ? inv1 : inv0;
    if (!SPLIT_KV) {
      // fused o_norm_gate: y = bf16(x * rsqrt(mean(x^2) + eps) * sigmoid(g)) over the head's 64 dims, x = the bf16
      // attention output; the row is spread over the 4 lanes with this h
      const size_t r = (size_t)(b * L + tok) * 16 + kvh * 8 + h;
      float xv[16];
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float2 x2 =
            __bfloat1622float2(__floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv));
        xv[2 * j] = x2.x;
        xv[2 * j + 1] = x2.y;
        ss = fmaf(x2.x, x2.x, ss);
        ss = fmaf(x2.y, x2.y, ss);
      }
      ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
      ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
      const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, ng_eps));
      const __nv_bfloat16* gp = gate + (size_t)(b * L + tok) * gstride + (kvh * 8 + h) * 64 + 2 * t;
      __nv_bfloat16* op = out + r * 64 + 2 * t;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 8 * j));
        const float y0 = xv[2 * j] * rstd * (1.0f / (1.0f + __expf(-g2.x)));
        const float y1 = xv[2 * j + 1] * rstd * (1.0f / (1.0f + __expf(-g2.y)));
        __nv_bfloat162 o2 = __floats2bfloat162_rn(y0, y1);
        *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
      }
    } else {
      const size_t row = ((size_t)blockIdx.z * B * L + (size_t)b * L + tok) * 16 + kvh * 8 + h;
      __half* op = po + row * 64 + 2 * t;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        __half2 o2 = __floats2half2_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
        *reinterpret_cast<__half2*>(op + 8 * j) = o2;
      }
      if (t == 0) pml[row] = make_float2(m[rr], l[rr]);
    }
  }
}

// Split-KV merge (FP32) with the fused o_norm_gate: 8 threads per (token, head) row, 8 dims each; splits weighted
// l_s * 2^(m_s - M) over the normalized partials, in split order.
__global__ void __launch_bounds__(256)
    attn_fp8_extend_combine_kernel(const __half* __restrict__ po, const float2* __restrict__ pml,
                                   __nv_bfloat16* __restrict__ out, int rows, int S,
                                   const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps) {
  pdl_enter();
  const int gid = blockIdx.x * 256 + threadIdx.x;
  const int row = gid >> 3, c = gid & 7;
  const bool live = row < rows;
  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float wsum = 0.f;
  if (live) {
    float M = MAX_INIT;
    for (int s = 0; s < S; s++) M = fmaxf(M, pml[(size_t)s * rows + row].x);
    for (int s = 0; s < S; s++) {
      const float2 ml = pml[(size_t)s * rows + row];
      const float w = ml.y * exp2f(ml.x - M);
      wsum += w;
      const uint4 v = *reinterpret_cast<const uint4*>(po + ((size_t)s * rows + row) * 64 + c * 8);
      const unsigned vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 f = __half22float2(as_half2(vv[i]));
        a[2 * i] += w * f.x;
        a[2 * i + 1] += w * f.y;
      }
    }
  }
  const float inv = 1.0f / fmaxf(wsum, 1e-37f);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const float2 x2 = __bfloat1622float2(__floats2bfloat162_rn(a[i] * inv, a[i + 1] * inv));
    a[i] = x2.x;
    a[i + 1] = x2.y;
    ss = fmaf(x2.x, x2.x, ss);
    ss = fmaf(x2.y, x2.y, ss);
  }
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
  if (!live) return;
  const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, ng_eps));
  const int tok = row >> 4, head = row & 15;
  const uint4 gv = *reinterpret_cast<const uint4*>(gate + (size_t)tok * gstride + head * 64 + c * 8);
  const unsigned gg[4] = {gv.x, gv.y, gv.z, gv.w};
  unsigned o[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gg[i]));
    __nv_bfloat162 b2 = __floats2bfloat162_rn(a[2 * i] * rstd * (1.0f / (1.0f + __expf(-g2.x))),
                                              a[2 * i + 1] * rstd * (1.0f / (1.0f + __expf(-g2.y))));
    o[i] = *reinterpret_cast<unsigned*>(&b2);
  }
  *reinterpret_cast<uint4*>(out + (size_t)row * 64 + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

// Stages one 128-key tile of one (request, kv head) from the paged cache into the attention kernel's layout: K as
// K-major core matrices (16-byte chunk kc4 of key k at kc4 * 2048 + k * 16), V^T N-group-major (dims d at
// (d / 8) * 1024, the keys of each 32-key chunk in vt_chunk_key order, transposed through shared memory rows of
// 64 + 4 bytes); keys past the request's end are zero. Window: keys from seq - (window - 1).
// PDL: blocks of cached keys only load their rows before the wait (qkv_fp8_rope writes the new tokens' rows); every
// block waits before it writes and before it lets the attention kernel launch, a block with no keys too (its exit
// counts as its launch_dependents), so the attention kernel launches only after qkv_fp8_rope completed (its
// consumers read Q without a wait).
__global__ void __launch_bounds__(256)
    attn_fp8_extend_stage_kv_kernel(const unsigned char* k_cache, const unsigned char* v_cache,
                                    unsigned char* __restrict__ kvt, const int* __restrict__ pt,
                                    const int* __restrict__ seq_lens, int pt_stride, int pagelog, int capblks, int L,
                                    int win) {
  __shared__ __align__(16) unsigned char sv[128 * 68];
  const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
  const int blk = blockIdx.x;
  const int sq = seq_lens[b];
  const int len = sq + L;
  const int kst = win ? max(sq - (win - 1), 0) : 0;
  const bool old_blk = kst + (blk << 7) + 127 < sq;
  const int tid = threadIdx.x;
  if (kst + (blk << 7) >= len) {  // no keys: waits all the same before its exit (above)
    pdl_wait();
    return;
  }
  unsigned char* tile = kvt + ((size_t)(b * 2 + kvh) * capblks + blk) * TILE_BYTES;

  long rowb[2];
  bool val[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int c = i * 256 + tid;
    const int key = c >> 2;
    const int pos = kst + (blk << 7) + key;
    val[i] = pos < len;
    if (val[i]) {
      const int page = pt[b * pt_stride + (pos >> pagelog)];
      rowb[i] = ((long)page << pagelog) + (pos & ((1 << pagelog) - 1));
    } else
      rowb[i] = 0;
  }
  if (!old_blk) {  // the new tokens' cache rows come from qkv_fp8_rope
    pdl_wait();
    pdl_trigger();
  }
  uint4 kw[2], vw[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const long off = rowb[i] * 128 + kvh * 64 + ((i * 256 + tid) & 3) * 16;
    kw[i] = val[i] ? *reinterpret_cast<const uint4*>(k_cache + off) : make_uint4(0, 0, 0, 0);
    vw[i] = val[i] ? *reinterpret_cast<const uint4*>(v_cache + off) : make_uint4(0, 0, 0, 0);
  }
  if (old_blk) {  // no global write before the wait
    pdl_wait();
    pdl_trigger();
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int c = i * 256 + tid;
    const int key = c >> 2, kc4 = c & 3;
    *reinterpret_cast<uint4*>(tile + kc4 * 2048 + key * 16) = kw[i];
    unsigned* sp = reinterpret_cast<unsigned*>(sv + key * 68 + kc4 * 16);
    sp[0] = vw[i].x;
    sp[1] = vw[i].y;
    sp[2] = vw[i].z;
    sp[3] = vw[i].w;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int c = i * 256 + tid;
    const int kcv = c >> 6, d = c & 63;
    unsigned w[4];
#pragma unroll
    for (int ww = 0; ww < 4; ww++) {
      unsigned r = 0;
#pragma unroll
      for (int bb = 0; bb < 4; bb++) {
        const int lam = kcv * 16 + ww * 4 + bb;
        const int kk = (lam & ~31) | vt_chunk_key(lam & 31);
        r |= (unsigned)sv[kk * 68 + d] << (8 * bb);
      }
      w[ww] = r;
    }
    *reinterpret_cast<uint4*>(tile + K_BYTES + (d >> 3) * 1024 + kcv * 128 + (d & 7) * 16) =
        make_uint4(w[0], w[1], w[2], w[3]);
  }
}

}  // namespace attn_fp8_extend

// ---- host launch wrappers (they instantiate the built templates), bound in attn_fp8_extend.cpp
using namespace attn_fp8_extend;

template <int NC>
static constexpr int fmha_smem_bytes() {
  return RING_SLOTS * SLOT_BYTES + BAR_BYTES + (NC == 4 ? 4 * Q_SMEM_BYTES : 0);
}

template <int SPLIT_KV, int WINDOWED, int NC>
static cudaError_t set_fmha_smem_attr() {
  return cudaFuncSetAttribute(attn_fp8_extend_kernel<SPLIT_KV, WINDOWED, NC>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, fmha_smem_bytes<NC>());
}
// every attention kernel instance's dynamic shared memory limit; the first error, if any
cudaError_t attn_fp8_extend_setup() {
  const cudaError_t errs[] = {set_fmha_smem_attr<0, 0, 3>(), set_fmha_smem_attr<0, 1, 3>(),
                              set_fmha_smem_attr<1, 0, 3>(), set_fmha_smem_attr<1, 1, 3>(),
                              set_fmha_smem_attr<0, 0, 4>(), set_fmha_smem_attr<0, 1, 4>(),
                              set_fmha_smem_attr<1, 0, 4>(), set_fmha_smem_attr<1, 1, 4>()};
  for (const cudaError_t e : errs)
    if (e != cudaSuccess) return e;
  return cudaSuccess;
}

template <int SPLIT_KV, int WINDOWED, int NC>
static void launch_fmha(int S, cudaStream_t st, const void* q, const void* kvt, void* out, void* po, void* pml,
                        const int* seq, const float* ks, const float* vs, float smqk, int B, int L, int capblks,
                        int win, const void* gate, int gstride, float eps) {
  const dim3 grid((L + 8 * NC - 1) / (8 * NC), B * 2, S);
  okc_launch(attn_fp8_extend_kernel<SPLIT_KV, WINDOWED, NC>, grid, dim3(128 * (NC + 1)), fmha_smem_bytes<NC>(), st,
             (const unsigned char*)q, (const unsigned char*)kvt, (__nv_bfloat16*)out, (__half*)po, (float2*)pml, seq,
             ks, vs, smqk, B, L, capblks, win, (const __nv_bfloat16*)gate, gstride, eps);
}
void attn_fp8_extend_launch(const void* q, const void* kvt, void* out, void* po, void* pml, const int* seq,
                            const float* ks, const float* vs, float smqk, int B, int L, int capblks, int S, int win,
                            int nc, const void* gate, int gstride, float eps, cudaStream_t st) {
#define LAUNCH_FMHA(SP, W, N) \
  launch_fmha<SP, W, N>(S, st, q, kvt, out, po, pml, seq, ks, vs, smqk, B, L, capblks, win, gate, gstride, eps)
  if (nc == 4) {
    if (S > 1) {
      if (win > 0)
        LAUNCH_FMHA(1, 1, 4);
      else
        LAUNCH_FMHA(1, 0, 4);
    } else {
      if (win > 0)
        LAUNCH_FMHA(0, 1, 4);
      else
        LAUNCH_FMHA(0, 0, 4);
    }
  } else {
    if (S > 1) {
      if (win > 0)
        LAUNCH_FMHA(1, 1, 3);
      else
        LAUNCH_FMHA(1, 0, 3);
    } else {
      if (win > 0)
        LAUNCH_FMHA(0, 1, 3);
      else
        LAUNCH_FMHA(0, 0, 3);
    }
  }
#undef LAUNCH_FMHA
}
void attn_fp8_extend_stage_kv_launch(const void* kc, const void* vc, void* kvt, const int* pt, const int* seq,
                                     int pt_stride, int pagelog, int capblks, int B, int L, int win, cudaStream_t st) {
  okc_launch(attn_fp8_extend_stage_kv_kernel, dim3(capblks, B * 2), dim3(256), 0, st, (const unsigned char*)kc,
             (const unsigned char*)vc, (unsigned char*)kvt, pt, seq, pt_stride, pagelog, capblks, L, win);
}
void attn_fp8_extend_combine_launch(const void* po, const void* pml, void* out, int rows, int S, const void* gate,
                                    int gstride, float eps, cudaStream_t st) {
  okc_launch(attn_fp8_extend_combine_kernel, dim3((rows * 8 + 255) / 256), dim3(256), 0, st, (const __half*)po,
             (const float2*)pml, (__nv_bfloat16*)out, rows, S, (const __nv_bfloat16*)gate, gstride, eps);
}
"""

# batch x q_len tokens; sliding window or full context; page size a power of 2
attn_fp8_extend_SHAPES = {((1, None), "attention")}
attn_fp8_extend_DETERMINISTIC = True
attn_fp8_extend_HQ, attn_fp8_extend_HD = 16, 64
attn_fp8_extend_Q_SIZE = attn_fp8_extend_HQ * attn_fp8_extend_HD
attn_fp8_extend_LOG2E = 1.4426950408889634
attn_fp8_extend_KEY_TILE = 128
attn_fp8_extend_TILE_BYTES = 16384  # one staged tile: K | V^T
attn_fp8_extend_MAX_SPLITS = 16
attn_fp8_extend_NORM_EPS = 1e-5  # the output RMS-norm
# config's cost-model constants, from ZhimaoL's pick_cfg4 (docstring of config); costs in microseconds
attn_fp8_extend_TILE_FIXED = 20.0  # a CTA's fixed cost in key tiles, added to the tiles per split
# a key tile's time per wave for 3 warpgroups, as his two factors, applied one after the other so that the products
# round as in the origin (a merged constant can round differently and flip a near-tie between configurations)
attn_fp8_extend_COST_SCALE_A, attn_fp8_extend_COST_SCALE_B = 1.41, 0.75
attn_fp8_extend_NC4_FACTOR = 0.9  # 4 warpgroups: a tile costs 4 / 3 of 3 warpgroups' tile x this
# a split's partial per (token, head) row: 64 f16 + (max, sum) FP32, written and read back
attn_fp8_extend_PART_BYTES_ROW = (attn_fp8_extend_HD * 2 + 8) * 2
attn_fp8_extend_PART_BYTES_S = 3e12  # bandwidth it is costed at
attn_fp8_extend_COMBINE_US = 3.0  # the combine launch per extra split
attn_fp8_extend_COST_QUERY_BLOCK = 24  # windowed: the query tokens of a CTA in the tile count (8 x 3: NC = 3's block)


def attn_fp8_extend_build(*, pdl=False):
    """The extension: the plain kernels, or with pdl their PDL form (griddepcontrol in every kernel, the launches allow
    programmatic stream serialization)."""
    cpp, cuda, extra = attn_fp8_extend_HOST_CPP, attn_fp8_extend_CUDA, ("--use_fast_math",)
    functions = ["setup", "stage_kv", "attention", "combine"]
    if pdl:
        # muse-pdl-begin
        return build("attn_fp8_extend", cpp, cuda, functions, extra=extra + ("-DMUSE_PDL",))
        # muse-pdl-end
        raise ValueError("attn_fp8_extend: this file carries no PDL form")
    return build("attn_fp8_extend", cpp, cuda, functions, extra=extra)


def attn_fp8_extend_config(B, L, ntf, nsm):
    """(consumer warpgroups, key splits) for B requests of L queries over ntf key tiles each: ZhimaoL's pick_cfg4 cost
    model (waves x (tiles per split + a fixed 20) per warpgroup count, plus the partials' traffic and a combine launch
    per extra split)."""
    rows = B * L * attn_fp8_extend_HQ
    best = (float("inf"), 3, 1)
    for nc in (3, 4):
        units = ((L + 8 * nc - 1) // (8 * nc)) * 2 * B
        for s in range(1, attn_fp8_extend_MAX_SPLITS + 1):
            waves = -(-units * s // nsm)
            cost = (
                waves
                * (ntf / s + attn_fp8_extend_TILE_FIXED)
                * attn_fp8_extend_COST_SCALE_A
                * attn_fp8_extend_COST_SCALE_B
                * (nc / 3)
                * (attn_fp8_extend_NC4_FACTOR if nc == 4 else 1.0)
            )
            if s > 1:
                merge_us = s * rows * attn_fp8_extend_PART_BYTES_ROW / attn_fp8_extend_PART_BYTES_S * 1e6
                cost += merge_us + attn_fp8_extend_COMBINE_US
            if cost < best[0] - 1e-9:
                best = (cost, nc, s)
    return best[1], best[2]


def attn_fp8_extend_prepare(*, device, pdl=False):
    """The extension, the kernels' dynamic shared memory attributes, the SM count, and one warm launch of each kernel
    instance (_warm). No kernel here waits on another CTA (no co-residency requirement)."""
    ext = attn_fp8_extend_build(pdl=pdl)
    ext.setup()
    state = {
        "ext": ext,
        "nsm": torch.cuda.get_device_properties(device).multi_processor_count,
        "device": torch.device(device),
    }
    attn_fp8_extend__warm(state)
    return state


def attn_fp8_extend__warm(state):
    """One query token through every kernel instance (the attention kernel for 3 and 4 warpgroups, unsplit and
    split, full and windowed; stage_kv; combine) on dummy buffers of its own (a one-row zero cache, a zero page
    table of 255 keys cached + the new one), so that no kernel's first launch (its lazy load) lands in a timed or
    captured call."""
    dev = state["device"]
    keys = 256
    kc, vc = (torch.zeros((1, 2, attn_fp8_extend_HD), dtype=torch.float8_e4m3fn, device=dev) for _ in range(2))
    q8 = torch.zeros((1, attn_fp8_extend_Q_SIZE), dtype=torch.uint8, device=dev)
    qkv = torch.zeros((1, 2304), dtype=torch.bfloat16, device=dev)
    pt = torch.zeros((1, keys), dtype=torch.int32, device=dev)
    seq = torch.full((1,), keys - 1, dtype=torch.int32, device=dev)
    one = torch.ones((), dtype=torch.float32, device=dev)
    out = torch.empty((1, attn_fp8_extend_Q_SIZE), dtype=torch.bfloat16, device=dev)
    for nc in (3, 4):
        for split in (1, 2):
            for window in (0, 128):
                ws = attn_fp8_extend__alloc_workspace(B=1, L=1, window=window, keys=keys, nc=nc, split=split, dev=dev)
                attn_fp8_extend_run(
                    state,
                    ws=ws,
                    q8=q8,
                    k_cache=kc,
                    v_cache=vc,
                    page_table=pt,
                    seq_lens=seq,
                    k_scale=one,
                    v_scale=one,
                    qkv=qkv,
                    out=out,
                    page=1,
                    sm_scale=0.125,
                )


def attn_fp8_extend__staged_keys(L, window, keys):
    """The staged tiles' key capacity per (request, kv head): the window's keys of the last query (window - 1 + L) or
    the page table's capacity, whichever is smaller (all of it without a window), rounded up to 256 keys."""
    return ((min(window - 1 + L, keys) if window else keys) + 255) & ~255


def attn_fp8_extend__alloc_workspace(B, L, window, keys, nc, split, dev):
    """A workspace for a given configuration: staged tiles (_staged_keys) and split partials."""
    capblks = attn_fp8_extend__staged_keys(L=L, window=window, keys=keys) // attn_fp8_extend_KEY_TILE
    rows = B * L * attn_fp8_extend_HQ  # (token, head) rows of the split partials
    return {
        "B": B,
        "L": L,
        "window": window,
        "capblks": capblks,
        "nc": nc,
        "split": split,
        "kvt": torch.empty((B * 2 * capblks, attn_fp8_extend_TILE_BYTES), dtype=torch.uint8, device=dev),
        "po": torch.empty((split, rows, attn_fp8_extend_HD), dtype=torch.float16, device=dev) if split > 1 else None,
        "pml": torch.empty((split, rows, 2), dtype=torch.float32, device=dev) if split > 1 else None,
    }


def attn_fp8_extend_workspace(state, B, L, window, keys):
    """The per-call plan and scratch. keys: the page table's key capacity (pages x page size)."""
    cap = attn_fp8_extend__staged_keys(L=L, window=window, keys=keys)
    # the cost model's key tiles per CTA (the attention kernel derives its own range): windowed, the tiles a block of
    # COST_QUERY_BLOCK queries and its window (window - 1 + COST_QUERY_BLOCK keys) can touch (+2: the partial
    # tiles at the range's two ends)
    ntf = cap // attn_fp8_extend_KEY_TILE
    if window:
        ntf = min(ntf, (window - 1 + attn_fp8_extend_COST_QUERY_BLOCK) // attn_fp8_extend_KEY_TILE + 2)
    nc, split = attn_fp8_extend_config(B=B, L=L, ntf=ntf, nsm=state["nsm"])
    return attn_fp8_extend__alloc_workspace(B=B, L=L, window=window, keys=keys, nc=nc, split=split, dev=state["device"])


def attn_fp8_extend_run(
    state,
    ws,
    q8,
    k_cache,
    v_cache,
    page_table,
    seq_lens,
    k_scale,
    v_scale,
    qkv,
    out,
    *,
    page,
    sm_scale,
):
    """out = attention of the E4M3 queries q8 [B * L, 1024] over the cache (k_scale / v_scale: the cache's scale
    tensors), normed and gated by qkv's gate columns, on the current stream. ws: workspace() of this call; sm_scale:
    the softmax scale (with its QK scale factor)."""
    if page <= 0 or page & (page - 1):
        raise ValueError(f"attn_fp8_extend: page size {page} is not a power of two")
    ext, L, window, capblks, split = state["ext"], ws["L"], ws["window"], ws["capblks"], ws["split"]
    ext.stage_kv(
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        ws["kvt"],
        page_table,
        seq_lens,
        page.bit_length() - 1,
        capblks,
        L,
        window,
    )
    # unsplit, the attention kernel never touches po / pml (the SPLIT_KV = 0 instance has no partial stores): any
    # tensor fills them
    po, pml = (ws["po"], ws["pml"]) if split > 1 else (out, out)
    ext.attention(
        q8.view(torch.uint8),
        ws["kvt"],
        out,
        po,
        pml,
        seq_lens,
        k_scale,
        v_scale,
        sm_scale * attn_fp8_extend_LOG2E,
        L,
        capblks,
        split,
        window,
        ws["nc"],
        qkv,
        attn_fp8_extend_NORM_EPS,
    )
    if split > 1:
        ext.combine(po, pml, out, ws["B"] * L * attn_fp8_extend_HQ, split, qkv, attn_fp8_extend_NORM_EPS)


# ==== moe_nvfp4_gemm_grouped: m>=1 experts ====
# Routed experts of the prefill layer (32 local experts of 256, top-8, width 4096, SwiGLU, NVFP4 weights, H200):
# out bf16 [T, 4096] = sum over each token's local routes of w * RMSNorm((1 + post_norm) * y), y = (SiLU(g) * u) @ W2^T,
# [g | u] = x' @ W13^T, x' = (1 + pre_norm) * RMSNorm(p); g, u and y rounded to BF16 where SGLang keeps BF16.
#
# Launches, in order:
# - route (on the caller's side stream): top-8 of the router's hi + lo logits plus bias; the local experts' slots
#   counted per block, one global atomic per expert and block.
# - run, the gather: two tokens per block; the pre-expert norm, the rows into per-expert tiles, and the expert plan
#   (tiles of 32-256 rows, widest first; the plain or the fine plan: moe_nvfp4_gemm_grouped.cu, rem_tile).
# - run, the fused kernel: both expert GEMMs in one persistent kernel. A producer warpgroup streams the repacked
#   NVFP4 weight blocks and the activation tiles into a 4-slot ring with bulk copies; two consumer warpgroups, each
#   over half of an item's weight rows, dequantize the weights in registers as the wgmma A operand (BF16 activations
#   as B, FP32 accumulation), then run the one epilogue code every tile width shares. The warpgroups run on their own
#   schedules, in step only on the fine plan's items of 160 rows and more. GEMM1's SiLU * up epilogue feeds GEMM2
#   through per-tile done counters; work items come from an atomic counter through a 2-entry item ring, so the NVFP4
#   weight stream keeps going across experts of very different sizes.
# - run, the persistent combine: each token's routes found from the gathered rows' map, the post-expert norm, the
#   routing weights.
#
# The weights are only repacked (pack: codes permuted into the kernel's (n-tile, k-block) blocks, never requantized;
# the E4M3 block scales kept as they are). KPERM64: K is permuted inside every 64-K block (position 16 j + 8 q + 2 t + e
# holds k = 16 t + 4 j + 2 q + e), so that lane t of an mma quad reads scale group t in all four k16 steps of a block:
# one
# E4M3 pair per lane and block, converted once (a PRMT and an IMAD) instead of once per step, with the scales' bytes
# (512 per block, not the 1024 of BF16 pairs). The gather writes the expert input in that order (its loads permute
# each row; prepare permutes the pre-expert norm the same way), the intermediate arrives in it too (W13's gate / up row
# pairs are permuted inside each n-tile), and W2's K columns match it. KPERM follows an idea published in
# alygg77/okc-muse-spark-kernels (Apache License, Version 2.0).
#
# Derived from vjeux/okc-2026 (Apache License, Version 2.0): its grouped NVFP4 expert GEMM, routing and combine, with
# gate / up rounded to BF16 before SiLU * up, the plan fused into a two-token gather and a persistent combine.

moe_nvfp4_gemm_grouped_HOST_CPP = r"""// Python bindings of moe_nvfp4_gemm_grouped's extension:
// tensors -> pointers and sizes for the launch wrappers in moe_nvfp4_gemm_grouped.cu.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
void moe_nvfp4_gemm_grouped_route_launch(const float* logits, const float* bias, const int* lstart, int* ids, float* w,
                                         int* lid, int* pos, int* cnt, int T, int nsplit, int warps, cudaStream_t st);
void moe_nvfp4_gemm_grouped_gather_launch(const void* p, const void* gw, const int* lid, const int* pos,
                                          const int* counts, void* xt, int* rrow, int* tiles, int* ntiles, int fine,
                                          int T, cudaStream_t st);
void moe_nvfp4_gemm_grouped_combine_launch(const void* y, const int* rrow, const float* topw, const void* pw, void* out,
                                           int T, int nsm, cudaStream_t st);
void moe_nvfp4_gemm_grouped_setup(int smem);
int moe_nvfp4_gemm_grouped_occupancy(int smem);
void moe_nvfp4_gemm_grouped_launch(const void* w13, const void* w2, const void* xt, void* inter, void* y,
                                   const int* tiles, const int* ntiles, const float* gs13, const float* gs2, int nctas,
                                   int smem, int* counter, int* done, bool fine, cudaStream_t st);

static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }
void moe_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor lstart, torch::Tensor ids, torch::Tensor w,
               torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt, int64_t warps) {
  moe_nvfp4_gemm_grouped_route_launch(
      logits.data_ptr<float>(), bias.data_ptr<float>(), lstart.data_ptr<int>(), ids.data_ptr<int>(),
      w.data_ptr<float>(), lid.data_ptr<int>(), pos.data_ptr<int>(), cnt.data_ptr<int>(), (int)ids.size(0),
      logits.dim() == 3 ? (int)logits.size(0) : 1, (int)warps, cur());  // [S, T, 512] K-split or [T, 512]
}
void moe_gather_plan(torch::Tensor p, torch::Tensor gw, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts,
                     torch::Tensor xt, torch::Tensor rrow, torch::Tensor tiles, torch::Tensor ntiles, bool fine) {
  moe_nvfp4_gemm_grouped_gather_launch(p.data_ptr(), gw.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(),
                                       counts.data_ptr<int>(), xt.data_ptr(), rrow.data_ptr<int>(),
                                       tiles.data_ptr<int>(), ntiles.data_ptr<int>(), fine, (int)p.size(0), cur());
}
void moe_combine(torch::Tensor y, torch::Tensor rrow, torch::Tensor topw, torch::Tensor pw, torch::Tensor out,
                 int64_t nsm) {
  moe_nvfp4_gemm_grouped_combine_launch(y.data_ptr(), rrow.data_ptr<int>(), topw.data_ptr<float>(), pw.data_ptr(),
                                        out.data_ptr(), (int)out.size(0), (int)nsm, cur());
}
void moe_init(int64_t smem) { moe_nvfp4_gemm_grouped_setup((int)smem); }
int64_t moe_occupancy(int64_t smem) { return moe_nvfp4_gemm_grouped_occupancy((int)smem); }
void moe_fused(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y,
               torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas,
               int64_t smem, torch::Tensor counter, torch::Tensor done, bool fine) {
  moe_nvfp4_gemm_grouped_launch(w13.data_ptr(), w2.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(),
                                tiles.data_ptr<int>(), ntiles.data_ptr<int>(), gs13.data_ptr<float>(),
                                gs2.data_ptr<float>(), (int)nctas, (int)smem, counter.data_ptr<int>(),
                                done.data_ptr<int>(), fine, cur());
}
"""

moe_nvfp4_gemm_grouped_CUDA = r"""// Routed experts of the prefill layer (32 local experts of 256, top-8):
// the route, the gather that writes the tile plan, both NVFP4 x BF16 expert GEMMs in one persistent kernel, the
// combine; then the host launch wrappers.
""" + COMMON_CUH + r"""

namespace prefill {

// ==== geometry and constants ====
// Both expert GEMMs have K = D_EXPERT, walked in KBLOCKS k-blocks of 64 K elements. Their weights are repacked
// (moe_nvfp4_gemm_grouped.repack) into (n-tile, k-block) blocks of WBLK bytes: the codes of 128 weight rows x 64 k
// (WCODES bytes), then their 512 E4M3 block scales.
constexpr int D_EXPERT = 4096;   // the MoE block's width and each expert's intermediate size
constexpr int KBLOCKS = 64;      // k-blocks of 64 K elements per GEMM row
constexpr int WCODES = 4096;     // code bytes of a weight block (128 rows x 64 k, 4 bits each)
constexpr int WBLK = 4608;       // bytes per (n-tile, k-block) weight block: its codes, then its 512 E4M3 block scales
constexpr int NTILE_ROWS = 128;  // weight rows per n-tile (one work item)
constexpr int GEMM1_NTILES = 2 * D_EXPERT / NTILE_ROWS;  // W13: gate and up rows
constexpr int GEMM2_NTILES = D_EXPERT / NTILE_ROWS;      // W2
constexpr int ROW_BYTES = 2 * D_EXPERT;  // a BF16 row; in the tile layout, a token row over all k-blocks
constexpr int N_EXPERTS = 256;
constexpr int LOCAL_EXPERTS = 32;             // this GPU's experts: local_start .. local_start + 31
constexpr int ROUTER_LOGITS = 2 * N_EXPERTS;  // a token's router logits: hi | lo halves of every expert's
// the reference computation's constants (reference.py), under its names
constexpr float ROUTER_MULTIPLIER = 0.1767766952966369f;  // sigmoid(logit * ROUTER_MULTIPLIER); 1 / sqrt(32)
constexpr float ROUTE_EPS = 1e-15f;                       // weights = scores / (their sum + ROUTE_EPS)
constexpr float RMS_EPS = 1e-5f;                          // the pre-expert RMSNorm
constexpr float POST_NORM_EPS = 1e-8f;                    // the post-expert RMSNorm
// An expert's rows: full tiles of FULL_TILE rows, then its remainder (plan below)
constexpr int FULL_TILE = 256, FULL_TILE_LOG2 = 8;
static_assert(KBLOCKS * 64 == D_EXPERT && WBLK == WCODES + 512 && WCODES == NTILE_ROWS * 64 / 2,
              "the weight block geometry");
static_assert(ROW_BYTES == KBLOCKS * 128 && (1 << FULL_TILE_LOG2) == FULL_TILE, "the tile layout");
static_assert(GEMM1_NTILES == KBLOCKS, "a GEMM1 n-tile writes one k-block of GEMM2's input (64 intermediates)");

// A BF16 pair's bits <-> __nv_bfloat162, and the pair as two floats (low half first)
DEVI uint32_t bf162_bits(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
DEVI __nv_bfloat162 bf162_from_bits(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
DEVI float2 bf16x2_to_float2(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
// X rows a tile stores per k-block: a 32-row tile with at most 16 real rows runs the mma.sync main loop on its real
// 8-row groups only, so its X (the gathered rows, then GEMM1's intermediate) is stored compact, 8 or 16 rows per
// k-block: the stage's one bulk copy carries no pad rows (the tile's rows 8 / 16 .. 31 are never written or read)
__host__ __device__ __forceinline__ constexpr int x_rows(int n, int real) {
  return (n == 32 && real <= 16) ? (real <= 8 ? 8 : 16) : n;
}

// ==== route ====
// Top-8 experts per token from the router logits (hi + lo halves), one warp per token. Same math and tie-break as the
// reference: sigmoid(logit * ROUTER_MULTIPLIER), + bias for selection, the highest biased score first, the lowest
// expert on ties; weights = selected scores / (their sum + ROUTE_EPS) (the reference's ROUTE_SCALE is 1.0). Each lane
// holds 8 experts and the 8 arg-max rounds are warp reductions; the winning lane's own best carries its score, so no
// lane indexes its registers by a run-time expert.
// Local routes (experts local_start .. +31) take row positions from block-local shared-memory counters, then each
// block reserves its range with one global atomic per expert: per-route global atomics on one hot expert serialize.
// Every warp runs the rounds (a warp past T repeats the last token, its results dropped), so the warp reductions are
// not inside a divergent branch.
// set by moe_nvfp4_gemm_grouped.build from the Python constants of the same names
constexpr int ROUTE_WARPS_MAX = MOE_ROUTE_WARPS_MAX;  // warps (tokens) per block at most (_route_warps)
constexpr int ROUTE_KSPLIT = MOE_ROUTE_KSPLIT;        // the K-split partials route sums when it gets them
// NSPLIT: the logits' K-split partials ([NSPLIT, T, ROUTER_LOGITS], summed in order; 1: the full logits)
template <int NSPLIT>
__global__ void __launch_bounds__(ROUTE_WARPS_MAX * 32)
    moe_nvfp4_gemm_grouped_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                        const int* __restrict__ lstart, int* __restrict__ ids, float* __restrict__ wout,
                                        int* __restrict__ lid, int* __restrict__ pos, int* __restrict__ cnt, int T) {
  pdl_enter();
  __shared__ int s_cnt[32], s_base[32];
  const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const bool live = t < T;
  if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
  __syncthreads();
  const float* lg = logits + (size_t)(live ? t : T - 1) * ROUTER_LOGITS;
  // every partial's load in flight at once, then the sums in order
  float ph[NSPLIT][8], pl[NSPLIT][8];
#pragma unroll
  for (int k = 0; k < NSPLIT; ++k)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      ph[k][j] = lg[(size_t)k * T * ROUTER_LOGITS + lane + 32 * j];
      pl[k][j] = lg[(size_t)k * T * ROUTER_LOGITS + N_EXPERTS + lane + 32 * j];
    }
  float sv[8], bv[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = lane + 32 * j;
    float hi = ph[0][j], lo = pl[0][j];
#pragma unroll
    for (int k = 1; k < NSPLIT; ++k) {
      hi += ph[k][j];
      lo += pl[k][j];
    }
    const float x = (hi + lo) * ROUTER_MULTIPLIER;
    sv[j] = 1.f / (1.f + expf(-x));
    bv[j] = sv[j] + bias[e];
  }
  int e_mine = 0;
  float s_mine = 0.f, sum = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bvv = bv[0], sb = sv[0];
    int be = lane;
#pragma unroll
    for (int j = 1; j < 8; ++j) {  // ascending expert index within the lane: strict > keeps the lowest on ties
      if (bv[j] > bvv) {
        bvv = bv[j];
        be = lane + 32 * j;
        sb = sv[j];
      }
    }
    const uint32_t u = __float_as_uint(bvv);
    const uint32_t key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);  // unsigned order == float order
    const uint32_t mk = __reduce_max_sync(0xffffffffu, key);
    be = (int)__reduce_min_sync(0xffffffffu, key == mk ? (uint32_t)be : 0xffffffffu);  // lowest expert on ties
    const float s = __shfl_sync(0xffffffffu, sb, be & 31);  // the winning lane's own best is the winner
    sum += s;
    if (lane == k) {
      e_mine = be;
      s_mine = s;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (lane + 32 * j == be) bv[j] = -INFINITY;
    }
  }
  const float w_mine = s_mine / (sum + ROUTE_EPS);
  const int loc = (e_mine - *lstart + N_EXPERTS) % N_EXPERTS;
  const bool local = live && lane < 8 && loc < LOCAL_EXPERTS;
  int lpos = 0;
  if (local) lpos = atomicAdd(&s_cnt[loc], 1);
  __syncthreads();
  if (threadIdx.x < 32) {
    const int c = s_cnt[threadIdx.x];
    s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
  }
  __syncthreads();
  if (live && lane < 8) {
    ids[t * 8 + lane] = e_mine;
    wout[t * 8 + lane] = w_mine;
    lid[t * 8 + lane] = local ? loc : -1;
    pos[t * 8 + lane] = local ? s_base[loc] + lpos : 0;
  }
}

// ==== gather and plan ====
// The expert plan: an expert's c rows as c >> FULL_TILE_LOG2 full tiles of FULL_TILE rows, then its remainder
// r = c & (FULL_TILE - 1) rows as one or two tiles (the plain or the fine plan, the layer's choice per token count):
//   remainder rows   1-32  33-64  65-96  97-128  129-160  161-192   193-255
//   plain plan       32    64     96     128     160      128 + 64  256
//   fine plan        32    64     128    128     160      192       256
// Each instance of the fused kernel compiles six wgmma widths (a seventh makes ptxas serialize them, C7512).
// rem_tile: the remainder's (first) tile width
DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (!fine) return r <= 96 ? 96 : (r <= 128 ? 128 : (r <= 160 ? 160 : 256));
  if (r <= 128) return 128;
  if (r <= 160) return 160;
  if (r <= 192) return 192;
  return 256;
}
// an expert's remainder rows as one or two tiles (the table above): in the plain plan 161..192 rows become 128 + 64
// (cheaper than a mostly empty 256-row tile); from 193 rows one 256-row tile is cheaper than 128 + 96, which streams
// the weights twice
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
  if (!fine && r > 160 && r <= 192) {
    na = 128;
    nb = 64;
  } else {
    na = rem_tile(r, fine);
    nb = 0;
  }
}
DEVI void plan_warp(const int* __restrict__ counts, int4* __restrict__ tiles, int* __restrict__ ntiles, int fine,
                    int e) {
  // fine: the fine plan (the expert kernel must be the FINE instance).
  // Tile list order (the persistent kernel takes items from it through an atomic counter): widest first (every
  // 256-row tile, then the 192, 160, 128, 96, 64, 32-row ones: longest-processing-time). Each expert's rows stay
  // contiguous (offsets) in tile-row order.
  const int c = counts[e];  // one warp, lane e = expert e
  const int full = c >> FULL_TILE_LOG2, r = c & (FULL_TILE - 1);
  int nr, nb;  // remainder tile widths (nb: second remainder tile or 0)
  rem_tiles(r, fine, nr, nb);
  const int rows = full * FULL_TILE + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
  // size classes, widest first: 256, 224 (never planned), 192, 160, 128, 96 ("big", tensor-bound), 64, 32 ("small")
  // cnt: [0] rows, [1 + k] tiles of class k (k = 0..7), [9] tiles
  int cnt[10];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 8; ++k) cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
  cnt[9] = nt;
  int incl[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
  }
  int tot[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
  const int r0 = incl[0] - rows;
  if (e == 31) *ntiles = tot[9];
  // class bases in widest-first order; big ranks k (classes 0..5), small ranks j (classes 6, 7)
  int cbase[8];
  {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      cbase[k] = (k == 6) ? 0 : acc;
      acc = (k == 5) ? 0 : acc + tot[1 + k];
    }
  }
  const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6];  // tiles of the big classes
  auto pos_big = [&](int k) -> int { return k; };
  auto pos_small = [&](int j) -> int { return B + j; };
  // class 0 (256): this expert's full tiles and a 256-row remainder, at in-class ranks incl - cnt ..
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i) tiles[pos_big(p256 + i)] = make_int4(e, r0 + FULL_TILE * i, FULL_TILE, FULL_TILE);
  if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + FULL_TILE * full, FULL_TILE, r);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k)
      tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + FULL_TILE * full, nr, nb ? nr : r);
  if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + FULL_TILE * full, 64, r);
  if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + FULL_TILE * full, 32, r);
  // a split remainder's second tile (64 rows; the first one, 128 rows, was placed above)
  if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + FULL_TILE * full + nr, 64, r - nr);
}

// The gather: the pooler output normalized, each token's row scattered into its local routes' tile slots
// p: [T, D_EXPERT] bf16; lid/pos: [T, 8]; writes xt (tile layout); zero-fills pad rows; rrow[t*8+k] = row (or -1)
constexpr int GATHER_MIN_BLOCKS = 4;
constexpr int GATHER_TOKENS = 2;  // tokens per block: both rows' loads in flight together, one barrier for both norms
constexpr int GATHER_PADFILL_PARTS = 8;  // pad-fill blocks per expert (fewer: the gather grid fits one wave at small T)
// The block works out the expert offsets itself (one warp scan over the 32 counts) and block 0 also writes the whole
// plan (tile list, tile count) for the expert kernel: no separate plan launch. Thread tid owns the row's 16-byte
// chunks tid and tid + 256 (each load and each store instruction of a warp covers whole 128-byte lines). Blocks past
// the tokens' are pad-fill blocks (GATHER_PADFILL_PARTS per expert). Its phases stay inline: moving any of them (even
// the loop-free route slot) into a helper changes the kernel's register assignment.
// KPERM64 (see scale_pair): 16-byte chunk c of a gathered row (positions 8 c .. 8 c + 7) holds the k pairs
// 64 (c >> 3) + 16 t + 4 j + 2 q (word t = 0..3; j = (c & 7) >> 1, q = c & 1): four 4-byte loads from the pooler's row
DEVI uint4 kperm_chunk(const uint32_t* row, int c) {
  const uint32_t* s = row + 32 * (c >> 3) + 2 * ((c & 7) >> 1) + (c & 1);
  return make_uint4(s[0], s[8], s[16], s[24]);
}
__global__ void __launch_bounds__(256, GATHER_MIN_BLOCKS)
    moe_nvfp4_gemm_grouped_gather_kernel(const __nv_bfloat16* __restrict__ p, const __nv_bfloat16* __restrict__ gw,
                                         const int* __restrict__ lid, const int* __restrict__ pos,
                                         const int* __restrict__ counts, uint8_t* __restrict__ xt,
                                         int* __restrict__ rrow, int T, int4* __restrict__ tiles,
                                         int* __restrict__ ntiles, int fine) {
  pdl_enter();
  const int tid = threadIdx.x;
  const int nb_tok = (T + GATHER_TOKENS - 1) / GATHER_TOKENS;
  const bool padblk = (int)blockIdx.x >= nb_tok;
  const int tok0 = blockIdx.x * GATHER_TOKENS;
  // first the loads that do not depend on anything: the tokens' rows (all threads) and their routes (warp 1), so the
  // counts scan (warp 0) runs while they are in flight
  uint4 v[GATHER_TOKENS][2];
#pragma unroll
  for (int j = 0; j < GATHER_TOKENS; ++j) {
    if (!padblk && tok0 + j < T) {
      const uint32_t* src = reinterpret_cast<const uint32_t*>(p + (size_t)(tok0 + j) * D_EXPERT);
      v[j][0] = kperm_chunk(src, tid);  // the row in KPERM64 order
      v[j][1] = kperm_chunk(src, tid + 256);
    } else {
      v[j][0] = make_uint4(0, 0, 0, 0);
      v[j][1] = make_uint4(0, 0, 0, 0);
    }
  }
  const int rt = tid - 32;  // route thread rt = 8 * j + k: token tok0 + j, route k
  const bool rthr = !padblk && rt >= 0 && rt < 8 * GATHER_TOKENS && tok0 + (rt >> 3) < T;
  int my_l = -1, my_ps = 0, my_c = 0;
  if (rthr) {
    my_l = lid[(tok0 + (rt >> 3)) * 8 + (rt & 7)];
    my_ps = pos[(tok0 + (rt >> 3)) * 8 + (rt & 7)];
  }
  if (!padblk && tid >= 32 && tid < 64) {  // warp 1: lane e loads expert e's count with the routes, and each route
    const int ce = counts[tid - 32];       // thread takes its expert's from there (a shuffle, not a dependent load)
    my_c = __shfl_sync(0xffffffffu, ce, my_l & 31);
  }
  __shared__ float red[GATHER_TOKENS][8];
  __shared__ int off_s[32];
  if (tid < 32) {  // warp 0: the experts' first rows (exclusive scan of their padded rows); block 0 writes the plan
    const int c = counts[tid];
    const int full = c >> FULL_TILE_LOG2, r = c & (FULL_TILE - 1);
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    const int rows = full * FULL_TILE + nr + nb;
    int v = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (tid >= o) v += a2;
    }
    off_s[tid] = v - rows;
    if (blockIdx.x == 0) plan_warp(counts, tiles, ntiles, fine, tid);
  }
  const int* offsets = off_s;
  if (padblk) {
    __syncthreads();
    // pad-row zero fill: block (nb_tok + e*PARTS + part) zeroes part of expert e's pad rows
    const int idx = blockIdx.x - nb_tok, e = idx / GATHER_PADFILL_PARTS, part = idx % GATHER_PADFILL_PARTS;
    const int c = counts[e];
    const int full = c >> FULL_TILE_LOG2, r = c & (FULL_TILE - 1);
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    // remainder tile(s): pad rows [used, nx) of each (nx: the rows the tile stores) in its KBLOCKS k-blocks
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = offsets[e] + FULL_TILE * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      const int nx = x_rows(n, used);  // the rows the tile stores per k-block
      for (int lr = used + part; lr < nx; lr += GATHER_PADFILL_PARTS) {
        for (int i = tid; i < KBLOCKS * 8; i += 256) {
          const int kb = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * ROW_BYTES + (size_t)kb * nx * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  // the routes' slots relative to their expert's first row (the offsets are read after the barrier below): the slot
  // tile's first row (relative), the local expert, the rows the tile stores (0: not local), the row in the tile
  __shared__ int s_rel[GATHER_TOKENS][8], s_expert[GATHER_TOKENS][8], s_xrows[GATHER_TOKENS][8],
      s_row[GATHER_TOKENS][8];
  int my_rel = 0, my_lr = 0;
  if (rt >= 0 && rt < 8 * GATHER_TOKENS) {
    const int j = rt >> 3, k = rt & 7;
    if (my_l < 0) {
      s_xrows[j][k] = 0;
    } else {  // the slot's tile (rel: its first row, n: its width) and row lr in it
      const int c = my_c;
      const int full = c >> FULL_TILE_LOG2, r = c & (FULL_TILE - 1);
      int nr, nb;
      rem_tiles(r, fine, nr, nb);
      const int tl = my_ps >> FULL_TILE_LOG2;
      int rel = FULL_TILE * tl, lr = my_ps & (FULL_TILE - 1), n = tl < full ? FULL_TILE : nr,
          used = tl < full ? FULL_TILE : (nb ? nr : r);
      if (tl >= full && nb && lr >= nr) {  // a split remainder's second tile
        rel += nr;
        lr -= nr;
        n = nb;
        used = r - nr;
      }
      n = x_rows(n, used);  // the rows the tile stores per k-block (its X layout's width)
      s_rel[j][k] = rel;
      s_expert[j][k] = my_l;
      s_xrows[j][k] = n;
      s_row[j][k] = lr;
      my_rel = rel;
      my_lr = lr;
    }
  }
  // the rows' sums of squares: per warp, then across the 8 warps through red
  float ss[GATHER_TOKENS];
#pragma unroll
  for (int j = 0; j < GATHER_TOKENS; ++j) {
    ss[j] = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&v[j][h]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(hv[i]);
        ss[j] += f.x * f.x + f.y * f.y;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[j] += __shfl_xor_sync(0xffffffffu, ss[j], o);
  }
  if ((tid & 31) == 0) {
#pragma unroll
    for (int j = 0; j < GATHER_TOKENS; ++j) red[j][tid >> 5] = ss[j];
  }
  __syncthreads();
  if (rthr) {
    const int tok = tok0 + (rt >> 3), k = rt & 7;
    const int row = my_l < 0 ? -1 : offsets[my_l] + my_rel + my_lr;
    rrow[tok * 8 + k] = row;
  }
  // the pre-expert norm (g: this thread's 16 weights as 1 + w), then each row into its local routes' tile slots
  // (128B-swizzled rows of the tile layout)
  float g[16];
  {
    const float4 q0 = g1p4(gw + tid * 8), q1 = g1p4(gw + tid * 8 + 4);
    const float4 q2 = g1p4(gw + D_EXPERT / 2 + tid * 8), q3 = g1p4(gw + D_EXPERT / 2 + tid * 8 + 4);
    g[0] = q0.x;
    g[1] = q0.y;
    g[2] = q0.z;
    g[3] = q0.w;
    g[4] = q1.x;
    g[5] = q1.y;
    g[6] = q1.z;
    g[7] = q1.w;
    g[8] = q2.x;
    g[9] = q2.y;
    g[10] = q2.z;
    g[11] = q2.w;
    g[12] = q3.x;
    g[13] = q3.y;
    g[14] = q3.z;
    g[15] = q3.w;
  }
#pragma unroll
  for (int j = 0; j < GATHER_TOKENS; ++j) {
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[j][i];
    const float rr = rsqrtf(tot / (float)D_EXPERT + RMS_EPS);
    uint4 o[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&v[j][h]);
      __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&o[h]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(hv[i]);
        ho[i] = __floats2bfloat162_rn(f.x * rr * g[8 * h + 2 * i], f.y * rr * g[8 * h + 2 * i + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int n = s_xrows[j][k];  // (written before the reduction's __syncthreads)
      if (n == 0) continue;
      const int lr = s_row[j][k], x = lr & 7;
      uint8_t* base = xt + ((size_t)(offsets[s_expert[j][k]] + s_rel[j][k]) * ROW_BYTES + lr * 128);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = tid + 256 * h, kb = c >> 3, ch = c & 7;
        *reinterpret_cast<uint4*>(base + (size_t)kb * n * 128 + ((ch ^ x) << 4)) = o[h];
      }
    }
  }
}

// ==== expert GEMMs ====
// out^T[w_rows, tokens] = W_e[w_rows, K] (NVFP4, dequantized in registers) x X^T[K, tokens] (BF16)
// Warp-specialized: a producer warpgroup streams weight blocks and token tiles into a ring with bulk copies, two
// consumer warpgroups run wgmma m64nNk16 with the dequantized weights as the register A operand (32-row tiles with at
// most 16 real rows: mma.sync m16n8k16 on their real 8-row groups instead).

// Two floats rounded to BF16 (RNE) and back: one packed conversion (F2FP) and two integer ops, instead of two single
// conversions (F2F issues at the MUFU's quarter rate; with the SiLU's tanh they bound the GEMM1 epilogue). Bitwise the
// same values as rounding each one.
DEVI float2 bf16r2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  const uint32_t u = *reinterpret_cast<uint32_t*>(&v);
  return bf16x2_to_float2(u);
}
// SwiGLU's SiLU(g) * u = g sigmoid(g) u as hu + hu tanh(hx), hx = g / 2, hu = hx u: one MUFU op instead of exp +
// reciprocal, and with hx given (the gate scaled by cs / 2 before its BF16 rounding, which is bitwise half the rounded
// gate) one FMUL and one FFMA (the epilogue is FMA-pipe-bound and the tensor cores idle during it)
DEVI float silu_mul(float hx, float u) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(hx));
  const float hu = hx * u;
  return fmaf(hu, t, hu);
}

// The accumulator operands of an m64nNk16 wgmma (FP32 D fragment: R = N / 2 registers per thread): WGMMA_D<R> is the
// contents of the PTX brace list, operands %0 .. %(R - 1), so the instruction's other operands are numbered from R;
// WGMMA_ACC<R>(D) binds them read-write ("+f") to D[0] .. D[R - 1]. The same definitions as muse_kernels/cuda/wgmma.cuh
// (not included here: it brings muse/ptx.cuh along), so a file that includes both redefines them identically.
#define WGMMA_D16 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
#define WGMMA_D32 WGMMA_D16 ", %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define WGMMA_D64                                                                    \
  WGMMA_D32                                                                          \
  ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47" \
  ", %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define WGMMA_D48 WGMMA_D32 ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define WGMMA_D80 WGMMA_D64 ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define WGMMA_D96 WGMMA_D80 ", %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define WGMMA_D128                                                                               \
  WGMMA_D64                                                                                      \
  ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"             \
  ", %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"             \
  ", %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111" \
  ", %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
#define WGMMA_ACC4(D, i) "+f"((D)[(i)]), "+f"((D)[(i) + 1]), "+f"((D)[(i) + 2]), "+f"((D)[(i) + 3])
#define WGMMA_ACC16_AT(D, i) WGMMA_ACC4(D, i), WGMMA_ACC4(D, (i) + 4), WGMMA_ACC4(D, (i) + 8), WGMMA_ACC4(D, (i) + 12)
#define WGMMA_ACC16(D) WGMMA_ACC16_AT(D, 0)
#define WGMMA_ACC32(D) WGMMA_ACC16_AT(D, 0), WGMMA_ACC16_AT(D, 16)
#define WGMMA_ACC48(D) WGMMA_ACC32(D), WGMMA_ACC16_AT(D, 32)
#define WGMMA_ACC64(D) WGMMA_ACC32(D), WGMMA_ACC16_AT(D, 32), WGMMA_ACC16_AT(D, 48)
#define WGMMA_ACC80(D) WGMMA_ACC64(D), WGMMA_ACC16_AT(D, 64)
#define WGMMA_ACC96(D) WGMMA_ACC80(D), WGMMA_ACC16_AT(D, 80)
#define WGMMA_ACC128(D) \
  WGMMA_ACC64(D), WGMMA_ACC16_AT(D, 64), WGMMA_ACC16_AT(D, 80), WGMMA_ACC16_AT(D, 96), WGMMA_ACC16_AT(D, 112)

// d[0 .. N / 2) (+)= A (64 x 16 BF16 per warpgroup, 4 registers per thread) * B (16 x N BF16, shared-memory descriptor
// desc), FP32; scale_d = 0 overwrites d. One width per token-tile size; R = N / 2 accumulator registers, the A
// registers are operands %R .. %(R + 3), desc %(R + 4), scale_d %(R + 5).
template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
#define MOE_WGMMA_RS(N, R, A0, A1, A2, A3, DESC, SCD)                                        \
  template <>                                                                                \
  DEVI void wgmma_rs<N>(float(&d)[128], const uint32_t(&a)[4], uint64_t desc, int scale_d) { \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #SCD                                   \
                 ", 0;\n"                                                                    \
                 "wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" WGMMA_D##R     \
                 "}, {%" #A0 ", %" #A1 ", %" #A2 ", %" #A3 "}, %" #DESC ", p, 1, 1, 0;\n}\n" \
                 : WGMMA_ACC##R(d)                                                           \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));     \
  }
MOE_WGMMA_RS(32, 16, 16, 17, 18, 19, 20, 21)
MOE_WGMMA_RS(64, 32, 32, 33, 34, 35, 36, 37)
MOE_WGMMA_RS(96, 48, 48, 49, 50, 51, 52, 53)
MOE_WGMMA_RS(128, 64, 64, 65, 66, 67, 68, 69)
MOE_WGMMA_RS(160, 80, 80, 81, 82, 83, 84, 85)
MOE_WGMMA_RS(192, 96, 96, 97, 98, 99, 100, 101)
MOE_WGMMA_RS(256, 128, 128, 129, 130, 131, 132, 133)
#undef MOE_WGMMA_RS

#ifndef MOE_FAST_SCALE
#define MOE_FAST_SCALE 1
#endif
// KPERM64: the repack permutes K inside every 64-K block (position 16 j + 8 q + 2 t + e holds k = 16 t + 4 j + 2 q + e,
// the expert input and the intermediate are written in the same order), so lane t of a quad reads scale group t in all
// four k16 steps of a block: one E4M3 pair (rows g, g + 8) per lane and block, raw = its two bytes. -> the BF16 pair of
// scale * 2^119 (low half row g). Fast form (positive normal scales, the layer's fast_scales_ok): bf16 bits =
// (byte << 4) + (239 << 7), a PRMT and an IMAD (m16: 16, opaque for small tiles, so the multiply stays
// on the FMA pipe instead of becoming an integer-pipe LEA); else exact through FP16 for every E4M3 value.
DEVI uint32_t scale_pair(uint32_t raw, uint32_t m16) {
#if MOE_FAST_SCALE
  return __byte_perm(raw, 0u, 0x4140u) * m16 + 0x77807780u;
#else
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((unsigned short)raw));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * 0x1p119f, f.y * 0x1p119f);
  return *reinterpret_cast<const uint32_t*>(&b);
#endif
}

// 8 E2M1 codes -> 4 bf16x2 A-fragment registers (scaled). A register half holds (sign << 15 | magnitude << 6), which
// as bf16 bits is exactly e2m1 * 2^-126 (subnormal for magnitude 1), times scale * 2^119 (sb: the BF16 pair of rows g,
// g + 8 from scale_pair, once per k-block): the weights come out as e2m1 * scale * 2^-7, and the epilogue's global
// scale carries the 2^7 back (FusedSharedStorage::GSTAB); the repack (moe_nvfp4_gemm_grouped.repack)
// places each code's bits so that 7 integer-pipe ops + 2 IMAD shifts per 8 weights put them in place. Two of the
// shifts become multiplies by m16 / m64 (16 and 64; up to IMAD_MAX_N-row tiles the host's GemmParams::mul16 / mul64,
// which ptxas cannot fold), which run on the FMA pipe as IMAD instead of on the half-rate integer pipe. Bit positions
// in q (m0, m1, m2, sign) per register:
//   a0: code A (6, 7, 8, 15),   code B (22, 23, 24, 31)   q & M
//   a1: code A (2, 3, 4, 11),   code B (18, 19, 20, 27)   (q * 16) & M
//   a2: code A (28, 29, 30, 5), code B (12, 13, 14, 21)   rotl(q, 10) & M
//   a3: code A (0, 1, 26, 9),   code B (16, 17, 10, 25)   (q * 64) & 0x80C080C0 | rotl(q, 14) & 0x01000100
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
  const __nv_bfloat162 s = bf162_from_bits(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  a[0] = bf162_bits(__hmul2(bf162_from_bits(r0), slo));
  a[1] = bf162_bits(__hmul2(bf162_from_bits(r1), shi));
  a[2] = bf162_bits(__hmul2(bf162_from_bits(r2), slo));
  a[3] = bf162_bits(__hmul2(bf162_from_bits(r3), shi));
}

// mma.sync m16n8k16 (BF16 in, FP32 accumulate): its A fragment has the same per-warp register layout as the wgmma RS
// A operand (rows g / g + 8, k 2t.. / 2t + 8..) and its C fragment the layout of one n8 block of a wgmma accumulator
DEVI void mma_m16n8k16_bf16(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void ldmatrix_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}

// Tile layout (the gathered rows xt, GEMM1's intermediate): a token tile of n rows starting at row r0 (its plan
// entry's row0) holds the bytes [r0 * ROW_BYTES, (r0 + n) * ROW_BYTES) as KBLOCKS k-blocks of xn * 128 bytes (xn =
// x_rows(n, real rows): the rows it stores), k-block kb at r0 * ROW_BYTES + kb * xn * 128; in it token row t (64 BF16
// in KPERM64 order, 128 bytes) at t * 128, its 16-byte chunk c at ((c ^ (t & 7)) << 4): the 128-byte swizzle of
// desc_sw128, so each k-block is one wgmma B tile (and one bulk copy).
// One expert GEMM's arguments
struct GemmParams {
  const uint8_t* wrep;    // [E][NT][KBLOCKS][WBLK]
  const uint8_t* xt;      // activations in tile layout (byte base)
  const int4* tiles;      // (expert, row0, n, real rows)
  const int* ntiles;      // device scalar
  const float* gscale;    // [E]
  uint8_t* out;           // GATED: tile layout (bytes); else row-major bf16 [rows, D_EXPERT]
  int NT;                 // n-tiles: GEMM1_NTILES or GEMM2_NTILES
  uint32_t mul16, mul64;  // 16 and 64, from the host: ptxas cannot fold the multiplies into integer-pipe shifts
};

// ---- persistent expert GEMM items: a fixed slot ring + separate epilogue staging
// Ring slots go back to the producer with every lane arriving on the slot's empty barrier (count 32 per warp), so each
// lane's own reads of the slot are ordered before its own arrive.
// A stage = one ring slot: kps k-blocks of X (the token tile, N rows of 128 bytes each, 128B-swizzled), then kps
// weight blocks of WBLK bytes, each WCODES code bytes followed by the block's 512 E4M3 scales (KPERM64 order: see
// scale_pair). SLOT (1024-aligned) holds the largest stage, two k-blocks of a 128-row tile (41984 bytes).
constexpr int SLOT = 43008;
constexpr int NSLOT = 4;
// L2 prefetch of the weight blocks PREFETCH_STAGES stages ahead of their bulk loads (no smem, no barrier)
constexpr int PREFETCH_STAGES = 1;
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}

// Shared memory of the fused kernel, in bytes from its 1024-aligned base.
struct FusedSharedStorage {
  static constexpr int FULL = 0;             // NSLOT ring mbarriers: the slot's bulk copies have landed
  static constexpr int EMPTY = 8 * NSLOT;    // NSLOT ring mbarriers: the 8 consumer warps (32 lanes each) are done
  static constexpr int IFULL = 16 * NSLOT;   // 2 item-ring mbarriers: the producer has written the item
  static constexpr int IEMPTY = IFULL + 16;  // 2 item-ring mbarriers: the 256 consumer threads have read it
  static constexpr int IEMPTY_FROM_IFULL = IEMPTY - IFULL;  // the empty barriers' offset from the full ones
  static constexpr int GSBAR = IEMPTY + 16;                 // mbarrier: the global-scale table is written (64 arrivals)
  // the publisher queue (see enqueue_out): its counts, then PUBQ_N entries of 32 bytes {dst, done, kind, amount}
  static constexpr int PUBLISHED = 240;  // jobs published (st.release by consumer thread 0; -(count + 1) at exit)
  static constexpr int QUEUED = 244;     // consumer thread 0's own count
  static constexpr int READ = 248;       // jobs whose staging reads the publisher has finished
  static constexpr int JOIN = 252;       // the consumer warpgroups' staged halves (two per job: see join_last)
  static constexpr int PUBQ = 256;
  // At most one job is queued and unread at any time: a leader stages job j only after the publisher has read jobs
  // 0 .. j - 1 (READ >= j, wait_staging_free), so the PUBQ_N entries (indexed modulo PUBQ_N) never wrap onto an
  // unread one.
  static constexpr int PUBQ_N = 8;
  // the item ring: 2 entries of 32 bytes, the work item (int) and at +16 its tile entry (expert, row0, n, real rows)
  static constexpr int ITEMS = 512;
  // 2 x 32 floats: gscale * 2^7 of GEMM1's, then GEMM2's 32 local experts (the 2^7: convert8 decodes the weights
  // as e2m1 * scale * 2^-7)
  static constexpr int GSTAB = 768;
  static constexpr int RING = 1024;                    // NSLOT slots of SLOT bytes
  static constexpr int STAGING = RING + NSLOT * SLOT;  // the epilogue staging buffer
};
DEVI uint32_t full_bar(uint32_t bars, int s) { return bars + FusedSharedStorage::FULL + 8 * s; }
DEVI uint32_t empty_bar(uint32_t bars, int s) { return bars + FusedSharedStorage::EMPTY + 8 * s; }

// k-blocks per stage of an n-row token tile: the largest power of two whose stage fits SLOT (and divides KBLOCKS)
constexpr int fit_kps(int n) {
  int k = 1;
  while (2 * k * (n * 128 + WBLK) <= SLOT && KBLOCKS % (2 * k) == 0) k *= 2;
  return k;
}
constexpr int KPS32 = fit_kps(32);    // 4
constexpr int KPS64 = fit_kps(64);    // 2
constexpr int KPS128 = fit_kps(128);  // 2
// The three thresholds below are H200 bench choices on this kernel, not derived; re-tune if the main loop changes.
constexpr int GROUP4_MAX_N = 128;  // token tiles up to this size commit one wgmma group per k-block (see GROUP4)
constexpr int IMAD_MAX_N = 64;     // IMAD shifts only for small token tiles (slower with them at N = 128)
constexpr int NACC4_MAX_N = 32;    // four accumulator sets up to this tile size (see NACC)
// The tile widths of the two plans (rem_tile): 32, 64 (small: weight-conversion-bound), 96, 128 (two k-blocks a
// stage), 160, 192, 256 (one k-block a stage); kps_for is the table fit_kps gives for them (static_asserts below).
__host__ __device__ __forceinline__ constexpr int kps_for(int n) {
  return n >= 160 ? 1 : (n <= 32 ? KPS32 : (n <= 64 ? KPS64 : KPS128));
}
static_assert(kps_for(32) == 4 && kps_for(64) == 2 && kps_for(96) == fit_kps(96) && kps_for(128) == 2 &&
                  kps_for(160) == fit_kps(160) && kps_for(192) == fit_kps(192) && kps_for(256) == fit_kps(256),
              "kps_for: the largest power-of-two k-blocks per stage that fit a ring slot");
// the producer claims an item's successor two stages before its end (the fused kernel): every item has >= 2
static_assert(KBLOCKS / KPS32 >= 2, "an item has fewer than two stages");
// a stage (kps k-blocks of X and W) must fit its ring slot and kps must divide the k-blocks (nothing else catches a
// stage larger than SLOT: it silently writes past its slot, e.g. kps 4 at N=64: 4 x (64 x 128 + 4608) = 51200 > SLOT)
static_assert(KPS32 * (32 * 128 + WBLK) <= SLOT && KBLOCKS % KPS32 == 0, "KPS32: stage does not fit a ring slot");
static_assert(KPS64 * (64 * 128 + WBLK) <= SLOT && KBLOCKS % KPS64 == 0, "KPS64: stage does not fit a ring slot");
static_assert(KPS128 * (128 * 128 + WBLK) <= SLOT && KBLOCKS % KPS128 == 0, "KPS128: stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");
static_assert(FusedSharedStorage::GSBAR + 8 <= FusedSharedStorage::PUBLISHED &&
                  FusedSharedStorage::PUBQ + 32 * FusedSharedStorage::PUBQ_N <= FusedSharedStorage::ITEMS &&
                  FusedSharedStorage::ITEMS + 64 <= FusedSharedStorage::GSTAB &&
                  FusedSharedStorage::GSTAB + 256 <= FusedSharedStorage::RING,
              "fused kernel: shared-memory regions overlap");

// The publisher queue: instead of fencing and bumping `done` itself, the consumers hand each staged epilogue tile (and
// for GEMM1 the n-tile's completion) to the producer warpgroup's publisher warp, so the next item's main loop does not
// wait for the copy-out or the store fence. The two consumer warpgroups stage their own halves of a tile (their own
// columns of the staging buffer) on their own schedule; the leader of the second to finish enqueues (join_last); the
// publisher copies, frees the staging buffer (READ) and publishes `done`.
// pubq = base + PUBQ; the counts in front of it are int words at pubq - (PUBQ - <count's offset>) / 4.
constexpr int PUB_QUEUED = (FusedSharedStorage::PUBQ - FusedSharedStorage::QUEUED) / 4;
constexpr int PUB_PUBLISHED = (FusedSharedStorage::PUBQ - FusedSharedStorage::PUBLISHED) / 4;
constexpr int PUB_READ = (FusedSharedStorage::PUBQ - FusedSharedStorage::READ) / 4;
constexpr int PUB_JOIN = (FusedSharedStorage::PUBQ - FusedSharedStorage::JOIN) / 4;
static_assert((FusedSharedStorage::PUBQ_N & (FusedSharedStorage::PUBQ_N - 1)) == 0,
              "PUBQ_N: a power of two (entries n & (PUBQ_N - 1))");
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - PUB_QUEUED;
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & (FusedSharedStorage::PUBQ_N - 1));
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(
                   smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - PUB_PUBLISHED))),
               "r"(n + 1)
               : "memory");
}
// a consumer warpgroup's leader: wait until the publisher has read the staging buffers of the warpgroup's first n jobs
DEVI void wait_staging_free(volatile long long* pubq, int n) {
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - PUB_READ));
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// a consumer warpgroup's leader, after its warpgroup staged its half of a job (and fenced it for the async proxy):
// true for the second of the two halves (the counter's odd arrivals; a warpgroup cannot reach job j + 1 before job j
// is enqueued, wait_staging_free). acq_rel: the first half's staging is ordered before the second leader's enqueue.
DEVI bool join_last(volatile long long* pubq) {
  uint32_t old;
  asm volatile("atom.acq_rel.cta.shared.add.u32 %0, [%1], 1;"
               : "=r"(old)
               : "r"(smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - PUB_JOIN)))
               : "memory");
  return old & 1;
}
// Fused kernel threads: the producer warpgroup (thread 0 issues the loads, warp 1 publishes, warps 2-3 write the
// global-scale table) at 0..127, the two consumer warpgroups at 128..383. setmaxnreg moves registers from the producer
// (40 each) to the consumers (232 each): 40 x 128 + 232 x 256 = 64512, the CTA's launch allocation (168 x 384, one
// CTA per SM: __launch_bounds__(384, 1)).
constexpr int FUSED_THREADS = 384;
constexpr int FUSED_CONSUMER0 = 128;                               // first consumer thread
constexpr int CONSUMER_THREADS = FUSED_THREADS - FUSED_CONSUMER0;  // 256
// a consumer warpgroup's own barrier (named barrier 2 + wg, its 128 threads)
DEVI void wg_bar(int wg) { named_bar_sync(2 + wg, 128); }
// An item's two consumer warpgroups stage its epilogue each on its own schedule (per-warpgroup barriers; the second
// warpgroup leader to finish enqueues the job, join_last) or, ALIGNED, together (barrier 1 of the 256 consumer
// threads; thread 0 enqueues, no join). Either form orders every thread's staging of a job before its one enqueue, and
// a warpgroup reaches the next item's barrier only after its part of this job, so items of both forms mix freely.
// Decoupled avoids 256-thread barriers on short items. The FINE instance (T >= 2048) is tensor-bound and power-limited:
// drifting warpgroups keep the tensor pipe and the weight decode busy at once, so its wide items (256-row tiles and
// 160 / 192-row remainders) run ALIGNED; its 128-row and smaller remainders stay decoupled.
// Threshold from H200 benches of the FINE instance on prefill token counts; re-tune with the kernel.
constexpr int ALIGNED_MIN_N = 160;  // FINE items of at least this many token rows run ALIGNED
// the barrier of the threads that stage a job together
template <bool ALIGNED>
DEVI void stage_bar(int wg) {
  if constexpr (ALIGNED)
    named_bar_sync(1, CONSUMER_THREADS);
  else
    wg_bar(wg);
}
// true for the one thread that enqueues the staged job (and waits for the staging buffer before it is reused)
template <bool ALIGNED>
DEVI bool stage_leader(int ctid) {
  if constexpr (ALIGNED)
    return ctid == 0;
  else
    return (ctid & 127) == 0;
}

// Main loop of a 32-row tile with at most 8 * SYNC real rows: mma.sync m16n8k16 on SYNC n8 token blocks instead of the
// RS wgmma: no async MMA pipeline, so the warps' FP4 decode overlaps the MMAs through the ordinary scoreboard, and
// only the real rows' n8 blocks are multiplied (the others stay zero). Sums into acc's first N / 2 entries.
template <int N, int SYNC>
DEVI void mainloop_sync(uint8_t* ring, uint32_t bars, int& slot, uint32_t& ph, int lane, int woff, int soff,
                        uint32_t m16, uint32_t m64, float (&acc)[128]) {
  constexpr int KPS = kps_for(N);
  constexpr int XB = SYNC * 1024;  // X bytes per k-block: the compact 8 * SYNC rows (x_rows)
  static_assert(N == 32 && SYNC <= 2 && 8 * SYNC == x_rows(N, 8 * SYNC), "mma.sync main loop: 32-row tiles, compact X");
  // independent accumulator chains per n8 block (a chain of dependent mma.sync per k-block is latency-bound)
  constexpr int NCH = 4 / SYNC;
  float c[NCH][SYNC][4];
#pragma unroll
  for (int h = 0; h < NCH; ++h)
#pragma unroll
    for (int b = 0; b < SYNC; ++b)
#pragma unroll
      for (int i = 0; i < 4; ++i) c[h][b][i] = 0.f;
  // ldmatrix: lane l addresses token row 8 * b + (l & 7), 16-byte chunk (4 * hf + (l >> 3)) of the 128B-swizzled row
  const int lrow = lane & 7, lmat = lane >> 3;
  const uint32_t xoff0 = lrow * 128 + (((lmat) ^ lrow) << 4), xoff1 = lrow * 128 + (((4 + lmat) ^ lrow) << 4);
  for (int it = 0; it < KBLOCKS / KPS; ++it) {
    mbar_wait(full_bar(bars, slot), ph);
    const uint8_t* st = ring + slot * SLOT;
    const uint32_t sx = smem_u32(st);
    uint4 nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + woff);
    uint32_t nsc = *reinterpret_cast<const uint16_t*>(st + KPS * XB + soff);
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint32_t sb = scale_pair(nsc, m16);  // the block's scale pair (every k16 step)
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + woff + (kk + 1) * WBLK);
        nsc = *reinterpret_cast<const uint16_t*>(st + KPS * XB + soff + (kk + 1) * WBLK);
      }
      uint32_t bx[SYNC][2][4];
#pragma unroll
      for (int b = 0; b < SYNC; ++b) {
        ldmatrix_x4(sx + kk * XB + b * 1024 + xoff0, bx[b][0]);
        ldmatrix_x4(sx + kk * XB + b * 1024 + xoff1, bx[b][1]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
        uint32_t a[4];
        convert8(q, sb, a, m16, m64);
#pragma unroll
        for (int b = 0; b < SYNC; ++b)
          mma_m16n8k16_bf16(c[j % NCH][b], a, bx[b][j >> 1][(j & 1) * 2], bx[b][j >> 1][(j & 1) * 2 + 1]);
      }
    }
    // the slot's generic reads (ldmatrix of X, the weight / scale loads) are ordered before the bulk-copy refill the
    // arrive allows: without the fence the arrive may issue while the last ldmatrix is in flight (async-proxy race)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_arrive(empty_bar(bars, slot));  // this thread's reads of the slot are done (release)
    if (++slot == NSLOT) {
      slot = 0;
      ph ^= 1;
    }
  }
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int b = 0; b < SYNC; ++b)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float v = 0.f;
#pragma unroll
      for (int h = 0; h < NCH; ++h) v += c[h][b][i];
      acc[4 * b + i] = v;
    }
}

// GEMM1 epilogue of an n-token tile: h = SiLU(gate) * up (gate / up rounded to BF16 first) staged in tile layout, then
// copied out by the publisher warp, which also publishes the n-tile's `done`; xn: the token rows the tile stores
// (x_rows: an mma.sync tile's compact X); cw: the consumer warp (0-7), whose 8 intermediates are 16-byte chunk cw of
// each token row of the k-block
template <bool ALIGNED>
DEVI void epilogue_gated(const GemmParams& p, const float (&acc)[128], float cs, uint8_t* stg, volatile long long* pubq,
                         int ctid, int cw, int lane, int row0, int ntile, int* done, int n, int xn) {
  // stmatrix.trans: the accumulator fragment of an 8-token group is an 8x8 matrix [row g][token]; stored transposed,
  // each token's 8 rows (16 bytes) land in its tile-layout chunk in one instruction per 4 groups
  const float csh = 0.5f * cs;
#pragma unroll
  for (int j4 = 0; j4 < 8; ++j4) {
    if (32 * j4 >= n) break;
    uint32_t r[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int jj = 4 * j4 + u;
      // gate and up rounded to BF16 before SiLU * up, as SGLang's kernel stores them (BF16 activations); the
      // gate as half its rounded value (scaled by cs / 2: power-of-2 scaling commutes with the rounding)
      const float2 hx = bf16r2(acc[4 * jj] * csh, acc[4 * jj + 1] * csh),
                   up = bf16r2(acc[4 * jj + 2] * cs, acc[4 * jj + 3] * cs);
      r[u] = bf162_bits(__floats2bfloat162_rn(silu_mul(hx.x, up.x), silu_mul(hx.y, up.y)));
    }
    const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
    const uint32_t addr = smem_u32(stg + tokr * 128 + ((cw ^ rr) << 4));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                 "r"(r[1]), "r"(r[2]), "r"(r[3])
                 : "memory");
  }
  // the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  stage_bar<ALIGNED>(cw >> 2);
  if (stage_leader<ALIGNED>(ctid) && (ALIGNED || join_last(pubq)))
    enqueue_out(pubq, p.out + (size_t)row0 * ROW_BYTES + (size_t)ntile * xn * 128, done, 0, xn * 128);
}

// GEMM2 epilogue, one half of up to 128 tokens through the 128-row staging buffer (pitch 272 bytes): HALF 1 (tiles over
// 128 rows) holds n - 128 rows; nj = the half's 8-token groups (>= 4: tiles have 32 rows at least); last: the tile's
// last half (to the publisher), else its first of two (copied out by the warpgroup itself)
constexpr int STG_PITCH = 272;  // bytes per staged token row of GEMM2: 256 + 16 (bank-conflict-free stmatrix)
// the dynamic shared memory moe_nvfp4_gemm_grouped.py asks for (SMEM, set by its build as MOE_FUSED_SMEM) holds the
// alignment pad, the regions below RING, the ring and the larger staging use (128 GEMM2 rows at STG_PITCH; a GEMM1 tile
// is 256 rows of 128 bytes)
static_assert(1023 + FusedSharedStorage::STAGING + 128 * STG_PITCH <= MOE_FUSED_SMEM && 256 * 128 <= 128 * STG_PITCH,
              "fused kernel: shared memory exceeds moe_nvfp4_gemm_grouped.SMEM");
template <int HALF, bool ALIGNED>
DEVI void epilogue_down_half(const GemmParams& p, const float (&acc)[128], float cs, uint8_t* stg,
                             volatile long long* pubq, int ctid, int wg, int w, int lane, int row0, int ntile,
                             int* done, int nj, bool last) {
  if (HALF) stage_bar<ALIGNED>(wg);  // (half 0 was copied out by the warpgroup itself)
  // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
#pragma unroll
  for (int j2 = 0; j2 < 8; ++j2) {
    if (2 * j2 >= nj) break;
    uint32_t r[4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int ai = 4 * (2 * j2 + u + HALF * 16);
      r[2 * u] = bf162_bits(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));
      r[2 * u + 1] = bf162_bits(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));
    }
    const int m = lane >> 3, rr = lane & 7;
    const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
    const uint32_t addr = smem_u32(stg + tl * STG_PITCH + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                 "r"(r[1]), "r"(r[2]), "r"(r[3])
                 : "memory");
  }
  const int ntok = 8 * nj;
  // the last half goes to the publisher warp (its copy loop overlaps the next item); a first half is copied by the
  // consumers, since the second half needs the staging buffer right away
  stage_bar<ALIGNED>(wg);
  if (last) {
    if (stage_leader<ALIGNED>(ctid) && (ALIGNED || join_last(pubq)))
      enqueue_out(pubq, p.out + ((size_t)(row0 + HALF * 128) * D_EXPERT + ntile * 128) * 2, done, 1, ntok);
  } else {  // the warpgroup's own 128 bytes (8 chunks) of each token row
    for (int i = ctid & 127; i < ntok * 8; i += 128) {
      const int tl = i >> 3, c = 8 * wg + (i & 7);
      *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + HALF * 128 + tl) * D_EXPERT + ntile * 128) * 2 + c * 16) =
          *reinterpret_cast<const uint4*>(stg + tl * STG_PITCH + c * 16);
    }
  }
}

// A work item (an n-tile of 128 weight rows x the token tile of N rows) on the two consumer warpgroups: its main loop
// over the KBLOCKS k-blocks from the ring (item_mainloop, one instance per tile width), then its epilogue through the
// staging buffer (item_epilogue, one code for every width: it runs once per item, so a copy per width would be
// fetched cold every time). acc: the item's sums (the first N / 2 entries), in the same registers for every width.
// SYNC > 0 (32-row tiles with at most 8 * SYNC real rows): the mma.sync main loop (mainloop_sync); else the RS wgmma
// (weights converted in registers as the A operand, the X tile in shared memory as B) over NACC accumulator sets.
template <int N, int SYNC = 0>
DEVI void item_mainloop(const GemmParams& p, uint8_t* ring, uint32_t bars, int& slot, uint32_t& ph, float (&acc)[128]) {
  // small tiles: multipliers ptxas cannot see (host values), so the shifts run as IMAD on the FMA-heavy pipe
  const uint32_t m16 = N <= IMAD_MAX_N ? p.mul16 : 16u;
  const uint32_t m64 = N <= IMAD_MAX_N ? p.mul64 : 64u;
  constexpr int KPS = kps_for(N);
  constexpr int XB = N * 128;  // X bytes per k-block
  const int ctid = threadIdx.x - FUSED_CONSUMER0;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  // small token tiles: the wgmma is short, so one commit group carries a whole k-block (4 x k16) and the next
  // k-block's conversions overlap it (one group in flight, double-buffered A fragments); not at N = 96, where one
  // group per k-block makes ptxas serialize every wgmma (C7512), so it commits per k16 step like the wide tiles
  constexpr bool GROUP4 = N <= GROUP4_MAX_N && N != 96;
  // small token tiles: a commit group's MMAs are shorter than the wgmma latency, so consecutive groups accumulate into
  // two independent register sets (summed before the epilogue) instead of one dependency chain (so a row's sums depend
  // on its tile size: the outputs are not bitwise-deterministic, since the router places rows with atomics).
  // Tiles up to NACC4_MAX_N tokens: the k16 steps of a group also alternate between two sets, so each group is two
  // short dependency chains instead of one of four (four accumulator sets in all)
  constexpr int NACC = GROUP4 ? (N <= NACC4_MAX_N ? 4 : 2) : 1;
  float acc2[128];             // only the first N/2 are live (and only when NACC > 1)
  float acc3[128], acc4[128];  // NACC == 4 only
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;
  // A fragments: two buffers (k-block parity), one MMA group in flight behind the conversions
  uint32_t afrag[GROUP4 ? 8 : 2][4];
  int prev = -1;
  // this lane's 16 bytes of each weight block's codes and its 2 bytes of scales (rows g, g + 8 of scale group t)
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = WCODES + (((wg * 4 + w) * 8 + g) * 4 + t) * 2;
  if constexpr (SYNC > 0) {
    mainloop_sync<N, SYNC>(ring, bars, slot, ph, lane, woff, soff, m16, m64, acc);
  } else {
    // packed weights/scales are loaded one k-block ahead, across stage boundaries too
    mbar_wait(full_bar(bars, slot), ph);
    uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
    uint32_t nsc = *reinterpret_cast<const uint16_t*>(ring + slot * SLOT + KPS * XB + soff);
    for (int it = 0; it < KBLOCKS / KPS; ++it) {
      uint8_t* st = ring + slot * SLOT;
      const uint8_t* wbase = st + KPS * XB + woff;
      const uint8_t* sbase = st + KPS * XB + soff;
      const uint64_t dbase = desc_sw128(smem_u32(st));
      if (it > 0) {
        mbar_wait(full_bar(bars, slot), ph);
        nwq = *reinterpret_cast<const uint4*>(wbase);
        nsc = *reinterpret_cast<const uint16_t*>(sbase);
      }
#pragma unroll
      for (int kk = 0; kk < KPS; ++kk) {
        const uint4 wq = nwq;
        const uint32_t sb = scale_pair(nsc, m16);  // the block's scale pair (every k16 step)
        if (kk + 1 < KPS) {
          nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
          nsc = *reinterpret_cast<const uint16_t*>(sbase + (kk + 1) * WBLK);
        }
        // the k-block's X tile sits kk * XB bytes into the slot: its descriptor is the slot's plus kk * XB / 16
        const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
        if constexpr (GROUP4) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
            convert8(q, sb, afrag[(kk & 1) * 4 + j], m16, m64);
          }
          wg_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j)
            wgmma_rs<N>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                                 : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
                        afrag[(kk & 1) * 4 + j], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          // the previous stage's MMAs are complete after the first wait of this stage: hand its slot back early
          if (kk == 0 && prev >= 0) mbar_arrive(empty_bar(bars, prev));
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
            convert8(q, sb, afrag[j & 1], m16, m64);
            wg_fence();
            wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
            wg_commit();
            wg_wait<1>();
            if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(empty_bar(bars, prev));
          }
        }
      }
      prev = slot;
      if (++slot == NSLOT) {
        slot = 0;
        ph ^= 1;
      }
    }
    wg_wait<0>();
    mbar_arrive(empty_bar(bars, prev));
    if constexpr (NACC > 3) {
#pragma unroll
      for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
    } else if constexpr (NACC > 1) {
#pragma unroll
      for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
    }
  }
  // the entries past this width are defined too (the shared epilogue reads them only for wider tiles): otherwise they
  // would stay live through every other width's code, and ptxas would serialize the wgmmas (C7512)
#pragma unroll
  for (int i = N / 2; i < 128; ++i) acc[i] = 0.f;
}

// The epilogue of an item of n tokens (xn stored rows: x_rows) from its sums acc. GATED: a GEMM1 item (done: its
// token tile's n-tile counter), else a GEMM2 item (done: nullptr); njobs: the warpgroup's jobs so far.
template <bool ALIGNED>
DEVI void item_epilogue(const GemmParams& p, const float (&acc)[128], int n, int xn, uint8_t* stg, uint32_t bars,
                        volatile long long* pubq, int e, int row0, int ntile, bool GATED, int* done, int njobs) {
  const int ctid = threadIdx.x - FUSED_CONSUMER0;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  // the expert's scale from the table the producer's warps 2-3 wrote at the start (FusedSharedStorage::GSTAB)
  mbar_wait(bars + FusedSharedStorage::GSBAR, 0);
  const float cs = reinterpret_cast<const float*>(stg - FusedSharedStorage::STAGING +
                                                  FusedSharedStorage::GSTAB)[(GATED ? 0 : 32) + e];
  if (stage_leader<ALIGNED>(ctid)) wait_staging_free(pubq, njobs);
  stage_bar<ALIGNED>(wg);  // the previous items' copy-outs are done with the staging buffer
  if (GATED) {
    epilogue_gated<ALIGNED>(p, acc, cs, stg, pubq, ctid, wg * 4 + w, lane, row0, ntile, done, n, xn);
  } else {
    epilogue_down_half<0, ALIGNED>(p, acc, cs, stg, pubq, ctid, wg, w, lane, row0, ntile, done, n > 128 ? 16 : n / 8,
                                   n <= 128);
    if (n > 128)
      epilogue_down_half<1, ALIGNED>(p, acc, cs, stg, pubq, ctid, wg, w, lane, row0, ntile, done, (n - 128) / 8, true);
  }
}

// ---- both expert GEMMs in one persistent launch: the queue holds every GEMM1 item, then every GEMM2 item; a GEMM2
// item's loads wait until all 64 GEMM1 n-tiles of its token tile have been written (per-tile counters) ----
struct FusedParams {
  GemmParams g1, g2;  // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)
  int* done;          // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)
  int* counter;       // work queue (zeroed before launch)
};

// Co-residency: the producer of a GEMM2 item spins on other CTAs' GEMM1 done counters (after griddepcontrol.wait in
// pdl_enter); the grid is one CTA per SM, all resident at once (prepare asserts it). The kernel's roles, in order
// below: thread 0 initializes the barriers; the producer thread takes items from the work counter into the item ring
// and streams each item's stages into the slot ring; the publisher warp copies staged epilogue tiles out; warps 2-3
// write the global-scale table; the consumer warpgroups run the items (item_mainloop, item_epilogue). The roles stay
// inline: moving a role's loops into a helper changes the kernel's register assignment and, for the publisher, its
// address arithmetic.
// FINE: the instance for the fine plan (rem_tile: no 96-row tiles, 192-row ones), else the plain plan's
template <int FINE>
__global__ void __launch_bounds__(FUSED_THREADS, 1) moe_nvfp4_gemm_grouped_kernel(FusedParams fa) {
  // the work counter and the first 63 tiles' done counters were zeroed kernels ago and are cold: their two 128-byte
  // lines into L2 while the predecessor finishes (a prefetch reads nothing: no ordering needed). The counter starts a
  // line and both lines lie in the buffer (moe_nvfp4_gemm_grouped.counters: _max_tiles >= TILE_SLACK >= 63).
  if (threadIdx.x < 2)
    asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const char*>(fa.counter) + 128 * threadIdx.x));
  pdl_enter();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  // item ring: full[2], then empty[2] at ibar + IEMPTY_FROM_IFULL
  const uint32_t ibar = bars + FusedSharedStorage::IFULL;
  volatile int* iring = reinterpret_cast<volatile int*>(base + FusedSharedStorage::ITEMS);
  uint8_t* ring = base + FusedSharedStorage::RING;
  uint8_t* stg = base + FusedSharedStorage::STAGING;
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + FusedSharedStorage::PUBQ);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + FusedSharedStorage::PUBLISHED) = 0;
    *reinterpret_cast<volatile int*>(base + FusedSharedStorage::QUEUED) = 0;
    *reinterpret_cast<volatile int*>(base + FusedSharedStorage::READ) = 0;
    *reinterpret_cast<volatile int*>(base + FusedSharedStorage::JOIN) = 0;
    for (int s = 0; s < NSLOT; ++s) {
      mbar_init(full_bar(bars, s), 1);
      mbar_init(empty_bar(bars, s), 8 * 32);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + FusedSharedStorage::IEMPTY_FROM_IFULL + 8 * k, CONSUMER_THREADS);
    }
    mbar_init(bars + FusedSharedStorage::GSBAR, 64);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      // ---- producer: items from the work counter into the item ring (with their tile entry), their stages into the
      // slot ring; a GEMM2 item first waits for its token tile's GEMM1 n-tiles (other CTAs' writes: acquire, then the
      // async proxy). CTA b's first item is b; the counter hands out the items from the grid size on, each claimed two
      // stages before the end of the previous item (the claim's round trip off the item boundary)
      int k = 0;
      uint32_t iph = 0;
      int item = blockIdx.x;
      while (true) {
        mbar_wait(ibar + FusedSharedStorage::IEMPTY_FROM_IFULL + 8 * k, iph ^ 1);
        const bool second = item >= n1;
        const GemmParams& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
        const int4 ti = item < nitems ? p.tiles[tile] : make_int4(0, 0, 0, 0);
        volatile int* en = iring + 8 * k;
        en[0] = item;
        en[4] = ti.x;
        en[5] = ti.y;
        en[6] = ti.z;
        en[7] = ti.w;
        mbar_arrive(ibar + 8 * k);
        if (item >= nitems) break;
        const int e = ti.x, row0 = ti.y, n = ti.z;
        if (second) {
          const int need = fa.g1.NT;
          int v;
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
            if (v >= need) break;
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_for(n);
        const uint32_t xb = x_rows(n, ti.w) * 128;  // X bytes per k-block (compact for mma.sync tiles)
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KBLOCKS) * WBLK;
        const uint8_t* xsrc = p.xt + (size_t)row0 * ROW_BYTES;
        // the item's first stages: a head start while the previous item's last stages are consumed
        for (int j = 0; j < PREFETCH_STAGES && j < KBLOCKS / kps; ++j)
          prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
        // not unrolled: the producer runs under setmaxnreg 40, and the unrolled loop spills its ring position
#pragma unroll 1
        for (int it = 0; it < KBLOCKS / kps; ++it) {
          if (it + PREFETCH_STAGES < KBLOCKS / kps)
            prefetch_l2(wsrc + (size_t)(it + PREFETCH_STAGES) * kps * WBLK, kps * WBLK);
          if (it == KBLOCKS / kps - 2) item = (int)gridDim.x + atomicAdd(fa.counter, 1);  // (>= 2 stages)
          mbar_wait(empty_bar(bars, slot), ph ^ 1);
          const uint32_t full = full_bar(bars, slot);
          mbar_expect_tx(full, kps * xb + kps * WBLK);
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
          if (++slot == NSLOT) {
            slot = 0;
            ph ^= 1;
          }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      // ---- publisher warp: copies each staged epilogue tile out with bulk copies (the consumers go on with their
      // next item), frees the staging buffer once read, and for GEMM1 tiles waits for the writes, then a GPU-scope
      // release and the tile's done counter (read with acquire by other CTAs' producers)
      const int lane = threadIdx.x - 32;
      const uint32_t stg_s = smem_u32(stg);
      int seen = 0;
      while (true) {
        int r = 0;
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];"
                     : "=r"(r)
                     : "r"(smem_u32(base + FusedSharedStorage::PUBLISHED))
                     : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);  // one value for the warp (a later lane may see a newer count)
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          volatile long long* e = pubq + 4 * (seen & (FusedSharedStorage::PUBQ_N - 1));
          uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
          int* d = reinterpret_cast<int*>(e[1]);
          const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy
            if (lane == 0) {
              bulk_s2g(dst, stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {  // token rows of 256 bytes (STG_PITCH staging pitch): the warp copies them, 16 bytes per lane
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * ROW_BYTES + c * 16) =
                  *reinterpret_cast<const uint4*>(stg + tl * STG_PITCH + c * 16);
            }
          }
          __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + FusedSharedStorage::READ)),
                       "r"(seen + 1)
                       : "memory");
          if (lane == 0) {
            if (d) {
              if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              atomicAdd(d, 1);
            }
          }
          ++seen;
        }
        if (r < 0) break;
        __nanosleep(64);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    } else if (threadIdx.x >= 64) {
      // ---- warps 2-3: the global-scale table (read by the consumers' epilogues)
      const int i = threadIdx.x - 64;  // 2 x LOCAL_EXPERTS entries
      reinterpret_cast<float*>(base + FusedSharedStorage::GSTAB)[i] =
          (i < LOCAL_EXPERTS ? fa.g1.gscale[i] : fa.g2.gscale[i - LOCAL_EXPERTS]) * 128.f;  // x 2^7: see GSTAB
      mbar_arrive(bars + FusedSharedStorage::GSBAR);
    }
  } else {
    // ---- consumer warpgroups: each item from the item ring on the tile size's instance; at the end the publisher is
    // told to drain its queue and exit. The two warpgroups run each item's halves (64 weight rows each) on their own
    // schedule, synchronized only through the ring slots and the epilogue's job joins, so that one's epilogue can run
    // under the other's MMAs when they drift apart (a forced lead costs: the ring then runs short of bytes in flight);
    // the FINE instance's wide items run ALIGNED instead (see stage_bar)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    const int cwg = (threadIdx.x - FUSED_CONSUMER0) >> 7;
    int k = 0, njobs = 0;
    uint32_t iph = 0;
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[8 * k];
      const int4 ti = *reinterpret_cast<const int4*>(base + FusedSharedStorage::ITEMS + 32 * k + 16);  // its tile entry
      // the item's threads meet before they start it: the warpgroup's warps (both warpgroups' for an ALIGNED item)
      // leave the previous epilogue at different points (its leader alone waits for the staging buffer and enqueues);
      // the item-ring entry itself needs no barrier (every thread arrives for its own read)
      if constexpr (FINE != 0) {
        if (ti.z >= ALIGNED_MIN_N)
          stage_bar<true>(cwg);
        else
          stage_bar<false>(cwg);
      } else {
        stage_bar<false>(cwg);
      }
      mbar_arrive(ibar + FusedSharedStorage::IEMPTY_FROM_IFULL + 8 * k);  // every reader orders its own read
      if (item >= nitems) {
        named_bar_sync(1, CONSUMER_THREADS);   // both warpgroups' last jobs are queued
        if (threadIdx.x == FUSED_CONSUMER0) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + FusedSharedStorage::QUEUED);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + FusedSharedStorage::PUBLISHED)),
                       "r"(-(pubn + 1))
                       : "memory");
        }
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      const bool first = item < n1;
      const GemmParams& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      int* dn = first ? fa.done + tile : nullptr;
      float acc[128];  // the item's sums, from every width's main loop into the one epilogue
      switch (ti.z) {
        case 32:  // tiles with at most 16 real rows take the mma.sync main loop on their real n8 blocks
          if (ti.w <= 8)
            item_mainloop<32, 1>(p, ring, bars, slot, ph, acc);
          else if (ti.w <= 16)
            item_mainloop<32, 2>(p, ring, bars, slot, ph, acc);
          else
            item_mainloop<32>(p, ring, bars, slot, ph, acc);
          break;
        case 64:
          item_mainloop<64>(p, ring, bars, slot, ph, acc);
          break;
        case 96:  // plain plan only (a 7th wgmma width in one instance makes ptxas serialize its wgmmas, C7512: each
                  // instance has six, the plain 32, 64, 96, 128, 160, 256, the fine 32, 64, 128, 160, 192, 256)
          if constexpr (FINE == 0) item_mainloop<96>(p, ring, bars, slot, ph, acc);
          break;
        case 128:
          item_mainloop<128>(p, ring, bars, slot, ph, acc);
          break;
        case 160:
          item_mainloop<160>(p, ring, bars, slot, ph, acc);
          break;
        case 192:  // fine plan only
          if constexpr (FINE != 0) item_mainloop<192>(p, ring, bars, slot, ph, acc);
          break;
        default:
          item_mainloop<256>(p, ring, bars, slot, ph, acc);
          break;
      }
      // FINE's items from ALIGNED_MIN_N rows run ALIGNED; the 256-row ones (most of the work at T >= 2048) on an
      // epilogue instance of their own at that constant width
      if constexpr (FINE != 0) {
        if (ti.z == 256)
          item_epilogue<true>(p, acc, 256, 256, stg, bars, pubq, ti.x, ti.y, ntile, first, dn, njobs);
        else if (ti.z >= ALIGNED_MIN_N)  // (x_rows is the width from 64 rows on)
          item_epilogue<true>(p, acc, ti.z, ti.z, stg, bars, pubq, ti.x, ti.y, ntile, first, dn, njobs);
        else
          item_epilogue<false>(p, acc, ti.z, x_rows(ti.z, ti.w), stg, bars, pubq, ti.x, ti.y, ntile, first, dn, njobs);
      } else {
        item_epilogue<false>(p, acc, ti.z, x_rows(ti.z, ti.w), stg, bars, pubq, ti.x, ti.y, ntile, first, dn, njobs);
      }
      ++njobs;
    }
  }
}

// ==== combine ====
// out[t] = sum over t's local routes of norm(y[row] * pw) * w, one block of 256 threads per token
// (the post-expert norm: scale by pw = 1 + w first, then RMSNorm with eps POST_NORM_EPS). Lanes 0..7 of every warp
// read the token's 8 route rows (-1: not local, written by the gather) and weights; a ballot gives the local-route
// mask, so the y loads depend on one small load only (no lid read, no compaction through local memory). Up to
// COMBINE_GROUP routes' rows are loaded at once and kept packed (BF16) in registers; their sums of squares share one
// block reduction (double-buffered partials: one barrier per group). Thread tid owns 16-byte chunks tid and tid + 256
// of the row (each load instruction covers 4 KB contiguous).
constexpr int COMBINE_GROUP = 2;
constexpr int COMBINE_MIN_BLOCKS = 4;
DEVI uint32_t uint4_word(const uint4& g, int i) { return i == 0 ? g.x : i == 1 ? g.y : i == 2 ? g.z : g.w; }
DEVI float2 one_plus_pair(const uint4& g, int i) {  // 1 + w of the BF16 pair i of g
  const float2 f = bf16x2_to_float2(uint4_word(g, i));
  return make_float2(1.f + f.x, 1.f + f.y);
}
__global__ void __launch_bounds__(256, COMBINE_MIN_BLOCKS)
    moe_nvfp4_gemm_grouped_combine_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ rrow,
                                          const float* __restrict__ topw, const __nv_bfloat16* __restrict__ pw,
                                          __nv_bfloat16* __restrict__ out, int T) {
  pdl_enter();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[2][COMBINE_GROUP][8];
  int buf = 0;
  // persistent blocks (grid-stride over tokens): the next token's route rows and weights are loaded while this one
  // is combined, so only the first token of a block waits for them before its y loads
  int myrow = -1;
  float myw = 0.f;
  if (lane < 8 && (int)blockIdx.x < T) {
    myrow = rrow[blockIdx.x * 8 + lane];
    myw = topw[blockIdx.x * 8 + lane];
  }
  for (int tok = blockIdx.x; tok < T; tok += gridDim.x) {
    unsigned m = __ballot_sync(0xffffffffu, myrow >= 0);  // bits 0..7 only
    int nrow = -1;
    float nw = 0.f;
    if (lane < 8 && tok + (int)gridDim.x < T) {
      nrow = rrow[(tok + gridDim.x) * 8 + lane];
      nw = topw[(tok + gridDim.x) * 8 + lane];
    }
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    while (m) {
      int rr[COMBINE_GROUP];
      float ww[COMBINE_GROUP];
#pragma unroll
      for (int u = 0; u < COMBINE_GROUP; ++u) {
        const int k = m ? __ffs(m) - 1 : 0;
        const int r = __shfl_sync(0xffffffffu, myrow, k);
        ww[u] = __shfl_sync(0xffffffffu, myw, k);
        rr[u] = m ? r : -1;
        m &= m - 1;
      }
      uint4 v[COMBINE_GROUP][2];
#pragma unroll
      for (int u = 0; u < COMBINE_GROUP; ++u) {
        if (rr[u] >= 0) {
          const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rr[u] * D_EXPERT);
          v[u][0] = src[tid];
          v[u][1] = src[tid + 256];
        } else {
          v[u][0] = make_uint4(0, 0, 0, 0);
          v[u][1] = make_uint4(0, 0, 0, 0);
        }
      }
      // the norm weights stay packed (BF16) in registers; 1 + w is formed at each use (the same FP32 value)
      const uint4 gp0 = __ldg(reinterpret_cast<const uint4*>(pw) + tid),
                  gp1 = __ldg(reinterpret_cast<const uint4*>(pw) + tid + 256);
      float ss[COMBINE_GROUP];
#pragma unroll
      for (int u = 0; u < COMBINE_GROUP; ++u) {
        ss[u] = 0.f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f = bf16x2_to_float2(uint4_word(v[u][h], i));
            const float2 gg = one_plus_pair(h ? gp1 : gp0, i);
            const float a = f.x * gg.x, b = f.y * gg.y;
            ss[u] += a * a + b * b;
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss[u] += __shfl_xor_sync(0xffffffffu, ss[u], o);
      }
      if (lane == 0) {
#pragma unroll
        for (int u = 0; u < COMBINE_GROUP; ++u) red[buf][u][warp] = ss[u];
      }
      __syncthreads();
#pragma unroll
      for (int u = 0; u < COMBINE_GROUP; ++u) {
        if (rr[u] >= 0) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) tot += red[buf][u][w];
          const float sc = rsqrtf(tot / (float)D_EXPERT + POST_NORM_EPS) * ww[u];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 f = bf16x2_to_float2(uint4_word(v[u][h], i));
              const float2 gg = one_plus_pair(h ? gp1 : gp0, i);
              acc[8 * h + 2 * i] += (f.x * gg.x) * sc;
              acc[8 * h + 2 * i + 1] += (f.y * gg.y) * sc;
            }
          }
        }
      }
      buf ^= 1;
    }
    uint4 o0, o1;
    __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      b0[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      b1[i] = __floats2bfloat162_rn(acc[8 + 2 * i], acc[8 + 2 * i + 1]);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * D_EXPERT);
    dst[tid] = o0;
    dst[tid + 256] = o1;
    myrow = nrow;
    myw = nw;
  }
}

}  // namespace prefill

// ==== host launch wrappers ====
// (they instantiate the templates that are built), called by the bindings in moe_nvfp4_gemm_grouped.cpp
using namespace prefill;

void moe_nvfp4_gemm_grouped_route_launch(const float* logits, const float* bias, const int* lstart, int* ids, float* w,
                                         int* lid, int* pos, int* cnt, int T, int nsplit, int warps, cudaStream_t st) {
  const dim3 grid((T + warps - 1) / warps), block(warps * 32);
  if (nsplit == ROUTE_KSPLIT)
    okc_launch(moe_nvfp4_gemm_grouped_route_kernel<ROUTE_KSPLIT>, grid, block, 0, st, logits, bias, lstart, ids, w, lid,
               pos, cnt, T);
  else
    okc_launch(moe_nvfp4_gemm_grouped_route_kernel<1>, grid, block, 0, st, logits, bias, lstart, ids, w, lid, pos, cnt,
               T);
}
void moe_nvfp4_gemm_grouped_gather_launch(const void* p, const void* gw, const int* lid, const int* pos,
                                          const int* counts, void* xt, int* rrow, int* tiles, int* ntiles, int fine,
                                          int T, cudaStream_t st) {
  okc_launch(moe_nvfp4_gemm_grouped_gather_kernel,
             dim3((T + GATHER_TOKENS - 1) / GATHER_TOKENS + LOCAL_EXPERTS * GATHER_PADFILL_PARTS), dim3(256), 0, st,
             (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, counts, (uint8_t*)xt, rrow, T, (int4*)tiles,
             ntiles, fine);
}
void moe_nvfp4_gemm_grouped_combine_launch(const void* y, const int* rrow, const float* topw, const void* pw, void* out,
                                           int T, int nsm, cudaStream_t st) {
  // persistent: one wave of resident blocks
  const int grid = T < nsm * COMBINE_MIN_BLOCKS ? T : nsm * COMBINE_MIN_BLOCKS;
  okc_launch(moe_nvfp4_gemm_grouped_combine_kernel, dim3(grid), dim3(256), 0, st, (const __nv_bfloat16*)y, rrow, topw,
             (const __nv_bfloat16*)pw, (__nv_bfloat16*)out, T);
}
static GemmParams make_args(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale,
                            void* out, int NT) {
  GemmParams a;
  a.wrep = (const uint8_t*)wrep;
  a.xt = (const uint8_t*)xt;
  a.tiles = (const int4*)tiles;
  a.ntiles = ntiles;
  a.gscale = gscale;
  a.out = (uint8_t*)out;
  a.NT = NT;
  a.mul16 = 16u;
  a.mul64 = 64u;
  return a;
}
void moe_nvfp4_gemm_grouped_launch(const void* w13, const void* w2, const void* xt, void* inter, void* y,
                                   const int* tiles, const int* ntiles, const float* gs13, const float* gs2, int nctas,
                                   int smem, int* counter, int* done, bool fine, cudaStream_t st) {
  FusedParams fa;
  fa.g1 = make_args(w13, xt, tiles, ntiles, gs13, inter, GEMM1_NTILES);  // (prepare checks the weights' shapes)
  fa.g2 = make_args(w2, inter, tiles, ntiles, gs2, y, GEMM2_NTILES);
  fa.done = done;
  fa.counter = counter;
  if (fine)  // the fine plan (the gather built the plan with the same choice)
    okc_launch(moe_nvfp4_gemm_grouped_kernel<1>, dim3((unsigned)nctas), dim3(FUSED_THREADS), (size_t)smem, st, fa);
  else
    okc_launch(moe_nvfp4_gemm_grouped_kernel<0>, dim3((unsigned)nctas), dim3(FUSED_THREADS), (size_t)smem, st, fa);
}
void moe_nvfp4_gemm_grouped_setup(int smem) {
  cudaFuncSetAttribute(moe_nvfp4_gemm_grouped_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(moe_nvfp4_gemm_grouped_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}
// CTAs of the fused kernel resident per SM at `smem` bytes (the smaller of its two instances; after
// moe_nvfp4_gemm_grouped_setup)
int moe_nvfp4_gemm_grouped_occupancy(int smem) {
  int n0 = 0, n1 = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n0, moe_nvfp4_gemm_grouped_kernel<0>, FUSED_THREADS, (size_t)smem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n1, moe_nvfp4_gemm_grouped_kernel<1>, FUSED_THREADS, (size_t)smem);
  return n0 < n1 ? n0 : n1;
}
"""

moe_nvfp4_gemm_grouped_SHAPES = {((1, None), "experts")}  # tokens; 32 local experts, top-8, d_hidden = d_expert = 4096
# The route places each expert's rows with atomics, so a row's position (and with it the size of its tile, which sets
# the number of accumulator sets its FP32 sums are split over) varies between replays: outputs are not bitwise.
moe_nvfp4_gemm_grouped_DETERMINISTIC = False
moe_nvfp4_gemm_grouped_D_EXPERT = 4096
moe_nvfp4_gemm_grouped_N_EXPERTS = 256
moe_nvfp4_gemm_grouped_TOP_K = 8
moe_nvfp4_gemm_grouped_LOCAL_EXPERTS = 32
# a token's FP32 router logits: every expert's hi and lo halves
moe_nvfp4_gemm_grouped_ROUTER_LOGITS = 2 * moe_nvfp4_gemm_grouped_N_EXPERTS
moe_nvfp4_gemm_grouped_MIN_TILE_ROWS = 32  # the plans' narrowest tile
# Remainder tiles of the plan: at most two per expert (moe_nvfp4_gemm_grouped.cu rem_tiles). Also >= 63: the fused
# kernel prefetches the counters' first two 128-byte lines from the work counter on (counters).
moe_nvfp4_gemm_grouped_TILE_SLACK = 2 * moe_nvfp4_gemm_grouped_LOCAL_EXPERTS
# A bound on an expert's pad rows in the gathered rows (the plans pad a remainder by at most 63 rows: 193 -> 256)
moe_nvfp4_gemm_grouped_MAX_PAD_ROWS_PER_EXPERT = 256
# Built into the .cu (build: -DMOE_<name>), so these are their one source:
# the K-split partials route sums when the logits come split (the layer's router GEMM)
moe_nvfp4_gemm_grouped_ROUTE_KSPLIT = 4
moe_nvfp4_gemm_grouped_ROUTE_WARPS_MAX = 16  # tokens (warps) per route block at most (the kernel's launch bound)
moe_nvfp4_gemm_grouped_SMEM = 227 * 1024  # the fused kernel's dynamic shared memory: sm_90's per-block maximum
# NVFP4 expert weights: K = D_EXPERT walked in KBLOCKS k-blocks of 64 elements; each (n-tile, k-block) block holds
# WCODES code bytes (128 rows x 64 k) + 512 scale bytes (E4M3, per lane: rows g, g + 8 of scale group t).
moe_nvfp4_gemm_grouped_KBLOCKS, moe_nvfp4_gemm_grouped_WBLK = 64, 4608
moe_nvfp4_gemm_grouped_WCODES = 4096
moe_nvfp4_gemm_grouped_NTILE_ROWS = 128  # weight rows per n-tile


def moe_nvfp4_gemm_grouped__kperm_src(n, device=None):
    """LongTensor [n]: the original k held by each KPERM64 position (n a multiple of 64)."""
    p = torch.arange(64, device=device)
    src = 16 * ((p >> 1) & 3) + 4 * (p >> 4) + 2 * ((p >> 3) & 1) + (p & 1)
    return (torch.arange(0, n, 64, device=device)[:, None] + src[None, :]).reshape(-1)


def moe_nvfp4_gemm_grouped_build(*, pdl=False, fast_scales=True):
    """The extension. fast_scales: the block-scale conversion for positive normal E4M3 scales only (a PRMT and an IMAD
    per lane and block); without it, the exact conversion of every E4M3 value (-DMOE_FAST_SCALE=0). The plain kernels,
    or with pdl their PDL form (griddepcontrol in every kernel, the launches allow programmatic stream
    serialization)."""
    cpp, cuda = moe_nvfp4_gemm_grouped_HOST_CPP, moe_nvfp4_gemm_grouped_CUDA
    functions = ["moe_route", "moe_gather_plan", "moe_combine", "moe_init", "moe_occupancy", "moe_fused"]
    consts = tuple(
        f"-DMOE_{k}={v}"
        for k, v in (
            ("ROUTE_KSPLIT", moe_nvfp4_gemm_grouped_ROUTE_KSPLIT),
            ("ROUTE_WARPS_MAX", moe_nvfp4_gemm_grouped_ROUTE_WARPS_MAX),
            ("FUSED_SMEM", moe_nvfp4_gemm_grouped_SMEM),
        )
    )
    extra = ("--use_fast_math",) + consts + (() if fast_scales else ("-DMOE_FAST_SCALE=0",))
    if pdl:
        # muse-pdl-begin
        return build("moe_nvfp4_gemm_grouped", cpp, cuda, functions, extra=extra + ("-DMUSE_PDL",))
        # muse-pdl-end
        raise ValueError("moe_nvfp4_gemm_grouped: this file carries no PDL form")
    return build("moe_nvfp4_gemm_grouped", cpp, cuda, functions, extra=extra)


def moe_nvfp4_gemm_grouped_fast_scales_ok(weights):
    """Positive normal E4M3 block scales only (bytes 0x08..0x7E): then the fast block-scale conversion is exact, and
    the layer builds with fast_scales (build)."""
    return all(
        bool(((weights[k].view(torch.uint8) >= 0x08) & (weights[k].view(torch.uint8) <= 0x7E)).all())
        for k in ("w13_sf", "w2_sf")
    )


def moe_nvfp4_gemm_grouped__codes(packed):
    """uint8 [..., K/2] -> uint8 codes [..., K] (element 2i = low nibble)."""
    lo = packed & 15
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


# Nibble slot i -> bit positions of (m0, m1, m2, sign) in the 32-bit word (convert8 in moe_nvfp4_gemm_grouped.cu).
moe_nvfp4_gemm_grouped__CODE_POS = {
    3: (6, 7, 8, 15),
    7: (22, 23, 24, 31),
    2: (2, 3, 4, 11),
    6: (18, 19, 20, 27),
    1: (28, 29, 30, 5),
    5: (12, 13, 14, 21),
    0: (0, 1, 26, 9),
    4: (16, 17, 10, 25),
}


def moe_nvfp4_gemm_grouped__gated_rows(nt, r, s64):
    """GEMM1 tile row r (0..127) of n-tile nt -> its W13 row: rows 16 W + r' are gate (r' < 8) / up of the
    intermediate the epilogue writes at position 8 W + r' % 8 of k-block nt, which holds intermediate 64 nt +
    s64[8 W + r' % 8] (KPERM64)."""
    i = 64 * nt + s64[8 * (r // 16) + r % 8]
    return torch.where(r % 16 < 8, i, moe_nvfp4_gemm_grouped_D_EXPERT + i)  # W13: gate rows, then up rows


def moe_nvfp4_gemm_grouped_repack(w, sf, gated):
    """w: uint8 [E, N, D_EXPERT / 2]; sf: e4m3 [E, N, D_EXPERT / 16] -> uint8 [E, N / NTILE_ROWS, KBLOCKS, WBLK]
    (codes in KPERM64 order and permuted into the kernel's fragments, scales permuted per lane)."""
    E, N, _ = w.shape
    n_tiles = N // moe_nvfp4_gemm_grouped_NTILE_ROWS
    dev = w.device
    src = moe_nvfp4_gemm_grouped__kperm_src(moe_nvfp4_gemm_grouped_D_EXPERT, dev)
    if gated:
        tiles = torch.arange(n_tiles, device=dev).view(-1, 1)
        rows = torch.arange(moe_nvfp4_gemm_grouped_NTILE_ROWS, device=dev).view(1, -1)
        perm = moe_nvfp4_gemm_grouped__gated_rows(tiles, rows, src[:64]).reshape(-1)
    else:
        perm = torch.arange(N, device=dev)
    shape = (E, n_tiles, moe_nvfp4_gemm_grouped_KBLOCKS, moe_nvfp4_gemm_grouped_WBLK)
    out = torch.empty(shape, dtype=torch.uint8, device=dev)
    shifts = torch.tensor([3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev)  # (half, hk, b) order below
    pos = [moe_nvfp4_gemm_grouped__CODE_POS[int(i)] for i in shifts.tolist()]
    pos = torch.tensor(pos, dtype=torch.int64, device=dev)  # [8, 4]
    for e in range(E):
        c = moe_nvfp4_gemm_grouped__codes(w[e][perm])[:, src].to(torch.int32)  # [N, D_EXPERT], K in KPERM64 order
        # rows: [nt, wg, w, half, g]; k: [kb, j, hk, t, b] -> [nt, kb, wg, w, g, t, j, half, hk, b]
        c = c.view(n_tiles, 2, 4, 2, 8, moe_nvfp4_gemm_grouped_KBLOCKS, 4, 2, 4, 2)
        c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(n_tiles, moe_nvfp4_gemm_grouped_KBLOCKS, 2, 4, 8, 4, 4, 8)
        cb = (c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev)) & 1  # [..., 8, 4]
        words = (cb << pos).sum((-1, -2)) & 0xFFFFFFFF
        wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8)
        codes = wbytes.reshape(n_tiles, moe_nvfp4_gemm_grouped_KBLOCKS, moe_nvfp4_gemm_grouped_WCODES)
        out[e, :, :, :moe_nvfp4_gemm_grouped_WCODES] = codes
        # rows [nt, W, half, g]; cols [kb, group t]
        s = sf[e][perm].view(torch.uint8).view(n_tiles, 8, 2, 8, moe_nvfp4_gemm_grouped_KBLOCKS, 4)
        # -> [nt, kb, W, g, t, half]
        scale_bytes = moe_nvfp4_gemm_grouped_WBLK - moe_nvfp4_gemm_grouped_WCODES
        scales = s.permute(0, 4, 1, 3, 5, 2).reshape(n_tiles, moe_nvfp4_gemm_grouped_KBLOCKS, scale_bytes)
        out[e, :, :, moe_nvfp4_gemm_grouped_WCODES:] = scales
    return out


def moe_nvfp4_gemm_grouped_pack(weights):
    """The expert weights in the kernel's layout (lossless: codes and scales permuted) and the FP32 global scales."""
    return {
        "w13r": moe_nvfp4_gemm_grouped_repack(weights["w13"], weights["w13_sf"], True),
        "w2r": moe_nvfp4_gemm_grouped_repack(weights["w2"], weights["w2_sf"], False),
        "w13_gs": weights["w13_gs"].float().contiguous(),
        "w2_gs": weights["w2_gs"].float().contiguous(),
    }


def moe_nvfp4_gemm_grouped__fragment_map():
    """Where the kernel reads each weight of a (n-tile, k-block) block, from the consumer's side
    (moe_nvfp4_gemm_grouped.cu): warp W (0-7) and lane (g = lane / 4, t = lane % 4) load the 16 code bytes at
    (32 W + lane) * 16 (word j: k16 step j) and the 2 scale bytes at WCODES + ((8 W + g) * 4 + t) * 2 (rows g | g + 8
    of scale group t, every step). convert8 turns word j into the mma A fragment: register 0 rows g, k 2t (low half) /
    2t + 1 (high), register 1 rows g + 8, register 2 rows g, k + 8, register 3 rows g + 8, k + 8; tile row 16 W + r.
    Returns (block row, position in the block; verify maps it to the original k, KPERM64) per (W, lane, j, register,
    half), int64 [8, 32, 4, 4, 2] each."""
    W, lane, j, reg, h = torch.meshgrid(*(torch.arange(n) for n in (8, 32, 4, 4, 2)), indexing="ij")
    g, t = lane // 4, lane % 4
    return 16 * W + g + 8 * (reg % 2), 16 * j + 2 * t + 8 * (reg // 2) + h


def moe_nvfp4_gemm_grouped__convert8(q):
    """convert8's integer part on int64 words (low 32 bits): the four registers, each two BF16 halves (sign << 15 |
    e2m1 magnitude << 6) -> E2M1 codes (sign << 3 | magnitude), [..., 4 registers, 2 halves]."""
    m32, M = 0xFFFFFFFF, 0x81C081C0

    def rotl(x, n):
        return ((x << n) | (x >> (32 - n))) & m32

    regs = torch.stack(
        [q & M, ((q * 16) & m32) & M, rotl(q, 10) & M, (((q * 64) & m32) & 0x80C080C0) | (rotl(q, 14) & 0x01000100)], -1
    )
    halves = torch.stack([regs & 0xFFFF, regs >> 16], -1)
    return ((halves >> 15) & 1) << 3 | ((halves >> 6) & 7)


def moe_nvfp4_gemm_grouped__sample(E, n_tiles):
    """The blocks verify decodes: per expert, n-tiles and k-blocks first, last and one that moves with the expert (up
    to 3 x 3 distinct blocks)."""
    return [
        (e, nt, kb)
        for e in range(E)
        for nt in sorted({0, n_tiles - 1, (7 * e + 3) % n_tiles})
        for kb in sorted({0, moe_nvfp4_gemm_grouped_KBLOCKS - 1, (13 * e + 5) % moe_nvfp4_gemm_grouped_KBLOCKS})
    ]


def moe_nvfp4_gemm_grouped_verify(state, weights):
    """Exactness of the repack, decoded back the way the kernel reads it (_fragment_map, _convert8; not the pack's
    permutation or bit table): for every expert, up to 9 blocks of each matrix (_sample), every code against the given
    nibble (at the original k of its KPERM64 position) and every block scale byte against the given E4M3 byte. GEMM1's
    tile rows pair gate and up the way its epilogue consumes them (_gated_rows: tile row 16 W + r is the gate (r < 8)
    or up row of the intermediate at position 8 W + r % 8 of its k-block); GEMM2's are the weight rows 128 nt + row.
    RuntimeError on any difference."""
    rows, cols = moe_nvfp4_gemm_grouped__fragment_map()
    # 8192 positions: each (row, k) of the block once
    if (rows * 64 + cols).unique().numel() != moe_nvfp4_gemm_grouped_NTILE_ROWS * 64:
        raise RuntimeError("moe_nvfp4_gemm_grouped.verify: the fragment map does not cover a block once")
    p = torch.arange(64)  # KPERM64 from its definition (position 16 j + 8 q + 2 t + e holds k = 16 t + 4 j + 2 q + e)
    s64 = 16 * ((p % 8) // 2) + 4 * (p // 16) + 2 * ((p // 8) % 2) + p % 2
    if not torch.equal(s64.sort().values, p) or not torch.equal(s64, moe_nvfp4_gemm_grouped__kperm_src(64)):
        raise RuntimeError("moe_nvfp4_gemm_grouped.verify: KPERM64 is not a permutation of the block")
    for packed, w, sf, gated in (
        (state["w13r"], weights["w13"], weights["w13_sf"], True),
        (state["w2r"], weights["w2"], weights["w2_sf"], False),
    ):
        dev, (E, n_tiles) = packed.device, packed.shape[:2]
        picks = zip(*moe_nvfp4_gemm_grouped__sample(E, n_tiles))
        e, nt, kb = (torch.tensor(c, device=dev).view(-1, 1, 1, 1, 1, 1) for c in picks)
        blk = packed[e[:, 0, 0, 0, 0, 0], nt[:, 0, 0, 0, 0, 0], kb[:, 0, 0, 0, 0, 0]]  # [S, WBLK]
        r, k, sd = rows.to(dev), cols.to(dev), s64.to(dev)
        wrow = moe_nvfp4_gemm_grouped__gated_rows(nt, r, sd) if gated else moe_nvfp4_gemm_grouped_NTILE_ROWS * nt + r
        kg = 64 * kb + sd[k]  # the original k at the fragment's position
        q = blk[:, :moe_nvfp4_gemm_grouped_WCODES].contiguous().view(torch.int32).to(torch.int64)
        q = q.view(-1, 8, 32, 4) & 0xFFFFFFFF
        want = (w[e, wrow, kg // 2].to(torch.int64) >> (4 * (kg % 2))) & 15
        if not torch.equal(moe_nvfp4_gemm_grouped__convert8(q), want):
            raise RuntimeError(
                f"moe_nvfp4_gemm_grouped.verify: packed {'w13' if gated else 'w2'} codes differ from the weights"
            )
        # lane (W, g, t) reads the 2 bytes at WCODES + ((8 W + g) * 4 + t) * 2: rows 16 W + g | + 8, scale group t
        scales = blk[:, moe_nvfp4_gemm_grouped_WCODES:moe_nvfp4_gemm_grouped_WBLK]
        got = scales.contiguous().view(-1, 8, 8, 4, 2)  # [S, W, g, t, half]
        W_, g_, t_, hh = torch.meshgrid(*(torch.arange(n, device=dev) for n in (8, 8, 4, 2)), indexing="ij")
        r2 = 16 * W_ + g_ + 8 * hh
        e2, nt2, kb2 = e[..., 0], nt[..., 0], kb[..., 0]  # [S, 1, 1, 1, 1]
        if gated:
            srow = moe_nvfp4_gemm_grouped__gated_rows(nt2, r2, sd)
        else:
            srow = moe_nvfp4_gemm_grouped_NTILE_ROWS * nt2 + r2
        ref = sf[e2, srow, 4 * kb2 + t_].view(torch.uint8)
        if not torch.equal(got, ref):
            raise RuntimeError(
                f"moe_nvfp4_gemm_grouped.verify: packed {'w13' if gated else 'w2'} block scales differ from the weights"
            )


def moe_nvfp4_gemm_grouped_prepare(weights, *, pdl=False, fast_scales=True):
    """The extension (fast_scales: as the layer chose it with fast_scales_ok), the packed weights (checked by verify),
    the router bias and the expert norms, the fused kernel's dynamic shared memory attribute and the SM count (the
    persistent grids of the fused kernel and the combine), and one warm launch of each kernel (_warm).

    Co-residency: the fused kernel runs one CTA per SM, and the producer of a GEMM2 item spins on GEMM1 done
    counters that other CTAs write, so every CTA of the grid must be resident at once (with PDL the predecessor may
    still hold SMs when the kernel starts; the caller runs no concurrent kernel on the GPU while it runs). prepare
    asserts occupancy x SMs >= grid. The given weights' shapes are checked first (_check_shapes)."""
    moe_nvfp4_gemm_grouped__check_shapes(weights)
    dev = weights["w13"].device
    ext = moe_nvfp4_gemm_grouped_build(pdl=pdl, fast_scales=fast_scales)
    state = moe_nvfp4_gemm_grouped_pack(weights)
    moe_nvfp4_gemm_grouped_verify(state, weights)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    order = moe_nvfp4_gemm_grouped__kperm_src(moe_nvfp4_gemm_grouped_D_EXPERT, dev)  # KPERM64 order
    g_pre = weights["pre_expert_norm"][order].contiguous()
    state.update(
        ext=ext,
        router_bias=weights["router_bias"].float().contiguous(),
        g_pre=g_pre,
        g_post=weights["post_expert_norm"].contiguous(),
        nsm=nsm,
    )
    ext.moe_init(moe_nvfp4_gemm_grouped_SMEM)
    occupancy = ext.moe_occupancy(moe_nvfp4_gemm_grouped_SMEM)
    if occupancy < 1:  # grid: nsm CTAs, one per SM
        raise RuntimeError(
            f"moe_nvfp4_gemm_grouped: {occupancy} fused CTA(s) per SM x {nsm} SMs < its grid of {nsm} CTAs"
        )
    moe_nvfp4_gemm_grouped__warm(state, dev)
    return state


def moe_nvfp4_gemm_grouped__check_shapes(weights):
    """The expert weights at the geometry the kernels are built for (moe_nvfp4_gemm_grouped.cu: D_EXPERT,
    LOCAL_EXPERTS, the n-tiles of each GEMM); ValueError naming the first that differs."""
    E, D = moe_nvfp4_gemm_grouped_LOCAL_EXPERTS, moe_nvfp4_gemm_grouped_D_EXPERT
    want = {
        "w13": (E, 2 * D, D // 2),
        "w13_sf": (E, 2 * D, D // 16),
        "w2": (E, D, D // 2),
        "w2_sf": (E, D, D // 16),
        "w13_gs": (E,),  # the fused kernel's global-scale table holds LOCAL_EXPERTS per GEMM
        "w2_gs": (E,),
        "router_bias": (moe_nvfp4_gemm_grouped_N_EXPERTS,),
        "pre_expert_norm": (D,),
        "post_expert_norm": (D,),
    }
    for k, shape in want.items():
        if tuple(weights[k].shape) != shape:
            raise ValueError(f"moe_nvfp4_gemm_grouped: {k} has shape {tuple(weights[k].shape)}, not {shape}")


def moe_nvfp4_gemm_grouped__warm(state, device):
    """64 tokens through every kernel on dummy buffers (zero logits and activations, local experts from 0: route, then
    run in both plan forms, fine False / True, each over its own zeroed counters; then the route on K-split logits),
    so that no kernel's first launch (its lazy load) lands in a timed or captured call. Every token takes the same 8
    experts (the 8 largest router biases); those among experts 0-31 get one 64-row tile each, so the expert GEMMs run
    items only when the bias picks a local expert (every kernel launches either way)."""
    T = 64
    logits = torch.zeros((T, moe_nvfp4_gemm_grouped_ROUTER_LOGITS), dtype=torch.float32, device=device)
    p = torch.zeros((T, moe_nvfp4_gemm_grouped_D_EXPERT), dtype=torch.bfloat16, device=device)
    out = torch.empty((T, moe_nvfp4_gemm_grouped_D_EXPERT), dtype=torch.bfloat16, device=device)
    i32 = dict(dtype=torch.int32, device=device)
    ids, lid, pos = (torch.empty((T, moe_nvfp4_gemm_grouped_TOP_K), **i32) for _ in range(3))
    topw = torch.empty((T, moe_nvfp4_gemm_grouped_TOP_K), dtype=torch.float32, device=device)
    for fine in (False, True):
        zb = torch.zeros((moe_nvfp4_gemm_grouped_counters(T),), **i32)
        moe_nvfp4_gemm_grouped_route(state, logits, torch.zeros((1,), **i32), ids, topw, lid, pos, zb)
        ws = moe_nvfp4_gemm_grouped_workspace(T, device)
        moe_nvfp4_gemm_grouped_run(state, p, lid, pos, topw, zb, ws, out, fine=fine)
    # the route's instance for K-split logits, on counters of its own
    shape = (moe_nvfp4_gemm_grouped_ROUTE_KSPLIT, T, moe_nvfp4_gemm_grouped_ROUTER_LOGITS)
    split = torch.zeros(shape, dtype=torch.float32, device=device)
    zb = torch.zeros((moe_nvfp4_gemm_grouped_counters(T),), **i32)
    moe_nvfp4_gemm_grouped_route(state, split, torch.zeros((1,), **i32), ids, topw, lid, pos, zb)


def moe_nvfp4_gemm_grouped__max_tiles(T):
    """Upper bound on the plan's tile count for T tokens: an expert's full tiles hold FULL_TILE (256) rows each, so all
    of them together are at most T * TOP_K / 256 <= T * TOP_K / MIN_TILE_ROWS, and each expert adds at most two
    remainder tiles (TILE_SLACK)."""
    return T * moe_nvfp4_gemm_grouped_TOP_K // moe_nvfp4_gemm_grouped_MIN_TILE_ROWS + moe_nvfp4_gemm_grouped_TILE_SLACK


def moe_nvfp4_gemm_grouped_counters(T):
    """int32 words of the per-call counters, zeroed before route: [per-expert counts | work counter | per-tile GEMM1
    done]. The buffer must be 128-byte aligned (as torch allocates it), so the work counter (word LOCAL_EXPERTS)
    starts a 128-byte line: the fused kernel prefetches that line and the next."""
    return moe_nvfp4_gemm_grouped_LOCAL_EXPERTS + 1 + moe_nvfp4_gemm_grouped__max_tiles(T)


def moe_nvfp4_gemm_grouped_workspace(T, device):
    """The per-call scratch of run for T tokens: the plan (tiles, ntiles), the gathered rows xt and their
    map rrow, the intermediate and the expert outputs."""
    pad_rows = moe_nvfp4_gemm_grouped_LOCAL_EXPERTS * moe_nvfp4_gemm_grouped_MAX_PAD_ROWS_PER_EXPERT
    maxrows = T * moe_nvfp4_gemm_grouped_TOP_K + pad_rows
    ws = {
        "tiles": torch.empty((moe_nvfp4_gemm_grouped__max_tiles(T), 4), dtype=torch.int32, device=device),
        "ntiles": torch.empty((1,), dtype=torch.int32, device=device),
    }
    for n in ("xt", "rrow", "inter", "y"):
        shape = (T, moe_nvfp4_gemm_grouped_TOP_K) if n == "rrow" else (maxrows, moe_nvfp4_gemm_grouped_D_EXPERT)
        ws[n] = torch.empty(shape, dtype=torch.int32 if n == "rrow" else torch.bfloat16, device=device)
    return ws


def moe_nvfp4_gemm_grouped__route_warps(T, nsm):
    """Tokens (warps) per route block: ROUTE_WARPS_MAX (16), halved down to 4 while the grid would leave SMs idle (the
    route is latency-bound: at small T it spreads over every SM)."""
    w = moe_nvfp4_gemm_grouped_ROUTE_WARPS_MAX
    while w > 4 and (T + w - 1) // w < nsm:
        w //= 2
    return w


def moe_nvfp4_gemm_grouped_route(state, logits, local_start, ids, topw, lid, pos, zb):
    """Top-8 of the FP32 hi | lo logits (+ bias), [T, ROUTER_LOGITS] or ROUTE_KSPLIT K-split partials [S, T,
    ROUTER_LOGITS] (summed here, in order): ids / topw [T, 8], and per route its local expert lid (-1: not local) and
    slot pos; zb[:LOCAL_EXPERTS] counts the routes per local expert (zeroed before)."""
    if logits.dim() == 3 and logits.shape[0] != moe_nvfp4_gemm_grouped_ROUTE_KSPLIT:
        got, want = logits.shape[0], moe_nvfp4_gemm_grouped_ROUTE_KSPLIT
        raise ValueError(f"moe_nvfp4_gemm_grouped.route: {got} K-split partials, not {want}")
    counts = zb[:moe_nvfp4_gemm_grouped_LOCAL_EXPERTS]
    warps = moe_nvfp4_gemm_grouped__route_warps(ids.shape[0], state["nsm"])
    state["ext"].moe_route(logits, state["router_bias"], local_start, ids, topw, lid, pos, counts, warps)


def moe_nvfp4_gemm_grouped_run(state, p, lid, pos, topw, zb, ws, out, *, fine):
    """out [T, 4096] from the pooler output p [T, 4096] and route's lid / pos / topw / counts (zb, zeroed before route);
    ws: workspace(T); fine: the fine plan (remainders in tiles of 32, 64, 128, 160, 192 or 256 rows; else the plain
    plan's 32, 64, 96, 128, 160, 128 + 64 or 256: moe_nvfp4_gemm_grouped.cu rem_tile), for the gather and the fused
    kernel."""
    ext, T = state["ext"], p.shape[0]
    n = moe_nvfp4_gemm_grouped_LOCAL_EXPERTS
    counts, work, done = zb[:n], zb[n : n + 1], zb[n + 1 : n + 1 + moe_nvfp4_gemm_grouped__max_tiles(T)]
    ext.moe_gather_plan(p, state["g_pre"], lid, pos, counts, ws["xt"], ws["rrow"], ws["tiles"], ws["ntiles"], fine)
    ext.moe_fused(
        state["w13r"],
        state["w2r"],
        ws["xt"],
        ws["inter"],
        ws["y"],
        ws["tiles"],
        ws["ntiles"],
        state["w13_gs"],
        state["w2_gs"],
        state["nsm"],
        moe_nvfp4_gemm_grouped_SMEM,
        work,
        done,
        fine,
    )
    ext.moe_combine(ws["y"], ws["rrow"], topw, state["g_post"], out, state["nsm"])


# ==== residual_fp32_norm: m>=1 residual_fp32_norm ====
# The layer's residual boundaries, one block of 512 threads per token row (hidden 8192): stream' = alpha * stream +
# beta * rms(branch [* (1 + gpost)]) in FP32, next input = rms(stream') * (1 + gpre) in BF16. Bandwidth-bound: each
# row is read once into registers, both RMS reductions go through shared memory, stream' and the next input are
# written with 16-byte stores.
#
# The recompute pair: the first boundary keeps only the branch's RMS factor per row (run, 4 bytes instead of a
# 32 KB FP32 stream' row) and the second rebuilds stream' from the layer's input stream with the same FP32 expression
# (run_rebuild, 16 KB of BF16 branch read instead of 32 KB of stream' written and read back). Its `na` form (short
# prefills): the row loads bypass L1 (ld.global.nc.L1::no_allocate) so the constant arrays stay in it, and the rebuild
# runs one block per SM with every load in flight.
#
# `zero`: an int32 buffer that block 0 zeroes before its row (the layer's MoE counters, which saves a fill kernel); an
# empty tensor (the state's `none`) means nothing to zero.
#
# Derived from vjeux/okc-2026 (Apache License, Version 2.0): its residual-boundary kernel.

residual_fp32_norm_HOST_CPP = r"""// Python bindings of residual_fp32_norm's extension: tensors -> pointers and
// sizes for the launch wrappers in residual_fp32_norm.cu.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
void residual_fp32_norm_launch(const void* branch, const float* stream, const void* gpost, const float* alpha,
                               const float* beta, const void* gpre, float* sout, void* nout, int T, int mode, bool na,
                               cudaStream_t st, int* zero, int nzero, const void* br1, float* rio, const float* alpha1,
                               const float* beta1);

static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }
void residual(torch::Tensor branch, torch::Tensor stream, torch::Tensor gpost, torch::Tensor alpha, torch::Tensor beta,
              torch::Tensor gpre, torch::Tensor sout, torch::Tensor nout, int64_t mode, bool na, torch::Tensor zero,
              torch::Tensor br1, torch::Tensor rio, torch::Tensor alpha1, torch::Tensor beta1) {
  residual_fp32_norm_launch(branch.data_ptr(), stream.data_ptr<float>(), gpost.data_ptr(), alpha.data_ptr<float>(),
                            beta.data_ptr<float>(), gpre.data_ptr(), sout.data_ptr<float>(), nout.data_ptr(),
                            (int)branch.size(0), (int)mode, na, cur(), zero.numel() ? zero.data_ptr<int>() : nullptr,
                            (int)zero.numel(), br1.data_ptr(), rio.data_ptr<float>(), alpha1.data_ptr<float>(),
                            beta1.data_ptr<float>());
}
"""

residual_fp32_norm_CUDA = r"""// Residual boundaries of the layer, per token row:
// stream' = alpha * stream + beta * rms(branch); next input = rms(stream') * (1 + w).
""" + COMMON_CUH + r"""

namespace prefill {

constexpr int HIDDEN = 8192;
constexpr int RESIDUAL_THREADS = 512;
constexpr float POST_NORM_EPS = 1e-8f;  // the branch's RMS norm (the reference's POST_NORM_EPS)
constexpr float RMS_EPS = 1e-5f;        // the next input's RMS norm (the reference's RMS_EPS)
DEVI uint4 ld_global_nc_noalloc_v4(const void* a) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a));
  return v;
}
DEVI float4 as_float4(uint4 u) {
  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}
// Residual boundary pair (the recompute scheme), one block of TPB threads per token row (8 elements per thread per
// chunk, HIDDEN / (TPB * 8) chunks): stream' = alpha * stream + beta * rms(branch [* (1 + gpost)]) in FP32; next
// input = rms(stream') * (1 + gpre) in BF16.
// MODE 1 (first boundary): stream' is not written; the branch's RMS factor r1 goes to rio[row] instead.
// MODE 2 (second boundary): `stream` is the layer's input stream; the first boundary's stream' is rebuilt as
//   alpha1 * stream + beta1 * (br1 * rio[row]), the same FP32 expression as MODE 1. Writes stream' (FP32) and the
//   next input (BF16).
// NA (short prefills): the rows load with ld.global.nc.L1::no_allocate so the L1 keeps the per-column constant arrays
//   (MODE 2 reads six: 160 KB per row); MODE 2 runs one block per SM with every load in flight.
template <int TPB, int MODE, bool NA>
__global__ void __launch_bounds__(TPB, MODE == 2 && NA ? 1 : 2)
    residual_fp32_norm_kernel(const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream,
                              const __nv_bfloat16* __restrict__ gpost, const float* __restrict__ alpha,
                              const float* __restrict__ beta, const __nv_bfloat16* __restrict__ gpre,
                              float* __restrict__ sout, __nv_bfloat16* __restrict__ nout,
                              int* __restrict__ zero = nullptr, int nzero = 0,
                              const __nv_bfloat16* __restrict__ br1 = nullptr, float* __restrict__ rio = nullptr,
                              const float* __restrict__ alpha1 = nullptr, const float* __restrict__ beta1 = nullptr) {
  pdl_enter();
  // block 0 also zeroes the MoE's per-call counters (counts | work counter | tile done)
  if (nzero > 0 && blockIdx.x == 0)
    for (int i = threadIdx.x; i < nzero; i += TPB) zero[i] = 0;
  constexpr int H = HIDDEN, C = H / (TPB * 8), NW = TPB / 32;
  const size_t row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[2][NW];
  float b[C * 8], s[C * 8];
  const __nv_bfloat16* br = branch + row * H;
  const float* sr = stream + row * H;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    uint4 v;
    float4 s0, s1;
    if constexpr (NA) {
      v = ld_global_nc_noalloc_v4(br + off);
      s0 = as_float4(ld_global_nc_noalloc_v4(sr + off));
      s1 = as_float4(ld_global_nc_noalloc_v4(sr + off + 4));
    } else {
      v = *reinterpret_cast<const uint4*>(br + off);
      s0 = *reinterpret_cast<const float4*>(sr + off);
      s1 = *reinterpret_cast<const float4*>(sr + off + 4);
    }
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(h[i]);
      b[c * 8 + 2 * i] = f.x;
      b[c * 8 + 2 * i + 1] = f.y;
    }
    s[c * 8 + 0] = s0.x;
    s[c * 8 + 1] = s0.y;
    s[c * 8 + 2] = s0.z;
    s[c * 8 + 3] = s0.w;
    s[c * 8 + 4] = s1.x;
    s[c * 8 + 5] = s1.y;
    s[c * 8 + 6] = s1.z;
    s[c * 8 + 7] = s1.w;
    if constexpr (MODE == 2) {
      const uint4 u =
          NA ? ld_global_nc_noalloc_v4(br1 + row * H + off) : *reinterpret_cast<const uint4*>(br1 + row * H + off);
      const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);
      const float r1p = rio[row];
      const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha1 + off)),
                   a1 = __ldg(reinterpret_cast<const float4*>(alpha1 + off + 4));
      const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta1 + off)),
                   e1 = __ldg(reinterpret_cast<const float4*>(beta1 + off + 4));
      const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float bv[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(hu[i]);
        s[c * 8 + 2 * i] = __fmaf_rn(av[2 * i], s[c * 8 + 2 * i], bv[2 * i] * (f.x * r1p));
        s[c * 8 + 2 * i + 1] = __fmaf_rn(av[2 * i + 1], s[c * 8 + 2 * i + 1], bv[2 * i + 1] * (f.y * r1p));
      }
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    if constexpr (MODE == 2) {
      const float4 g0 = g1p4(gpost + off), g1 = g1p4(gpost + off + 4);
      b[c * 8 + 0] *= g0.x;
      b[c * 8 + 1] *= g0.y;
      b[c * 8 + 2] *= g0.z;
      b[c * 8 + 3] *= g0.w;
      b[c * 8 + 4] *= g1.x;
      b[c * 8 + 5] *= g1.y;
      b[c * 8 + 6] *= g1.z;
      b[c * 8 + 7] *= g1.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += b[c * 8 + i] * b[c * 8 + i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[0][tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) tot += red[0][i];
  const float r1 = rsqrtf(tot / H + POST_NORM_EPS);
  if constexpr (MODE == 1) {
    if (tid == 0) rio[row] = r1;
  }
  float ss2 = 0.f;
  float* so = sout + row * H;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + off)),
                 a1 = __ldg(reinterpret_cast<const float4*>(alpha + off + 4));
    const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta + off)),
                 e1 = __ldg(reinterpret_cast<const float4*>(beta + off + 4));
    const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const float bv[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[c * 8 + i] = __fmaf_rn(av[i], s[c * 8 + i], bv[i] * (b[c * 8 + i] * r1));  // MODE 2 rebuilds it identically
      ss2 += s[c * 8 + i] * s[c * 8 + i];
    }
    if constexpr (MODE != 1) {
      float4 o0 = make_float4(s[c * 8 + 0], s[c * 8 + 1], s[c * 8 + 2], s[c * 8 + 3]),
             o1 = make_float4(s[c * 8 + 4], s[c * 8 + 5], s[c * 8 + 6], s[c * 8 + 7]);
      *reinterpret_cast<float4*>(so + off) = o0;
      *reinterpret_cast<float4*>(so + off + 4) = o1;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
  if ((tid & 31) == 0) red[1][tid >> 5] = ss2;
  __syncthreads();
  float tot2 = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) tot2 += red[1][i];
  const float r2 = rsqrtf(tot2 / H + RMS_EPS);
  __nv_bfloat16* no = nout + row * H;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    const float4 g0 = g1p4(gpre + off), g1 = g1p4(gpre + off + 4);
    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    uint4 o;
    __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ho[i] = __floats2bfloat162_rn(s[c * 8 + 2 * i] * r2 * gv[2 * i], s[c * 8 + 2 * i + 1] * r2 * gv[2 * i + 1]);
    *reinterpret_cast<uint4*>(no + off) = o;
  }
}
}  // namespace prefill

// ---- host launch wrappers (they instantiate the built templates), bound in residual_fp32_norm.cpp. Launched without
// the PDL attribute (the neighbours are cuBLAS / torch GEMMs), so pdl_enter's wait is a no-op in them.
using namespace prefill;

template <int MODE, bool NA>
static void launch_instance(const void* branch, const float* stream, const void* gpost, const float* alpha,
                            const float* beta, const void* gpre, float* sout, void* nout, int T, cudaStream_t st,
                            int* zero, int nzero, const void* br1, float* rio, const float* alpha1,
                            const float* beta1) {
  residual_fp32_norm_kernel<RESIDUAL_THREADS, MODE, NA><<<T, RESIDUAL_THREADS, 0, st>>>(
      (const __nv_bfloat16*)branch, stream, (const __nv_bfloat16*)gpost, alpha, beta, (const __nv_bfloat16*)gpre, sout,
      (__nv_bfloat16*)nout, zero, nzero, (const __nv_bfloat16*)br1, rio, alpha1, beta1);
}
void residual_fp32_norm_launch(const void* branch, const float* stream, const void* gpost, const float* alpha,
                               const float* beta, const void* gpre, float* sout, void* nout, int T, int mode, bool na,
                               cudaStream_t st, int* zero, int nzero, const void* br1, float* rio, const float* alpha1,
                               const float* beta1) {
  auto* launch = mode == 1 ? (na ? launch_instance<1, true> : launch_instance<1, false>)
                           : (na ? launch_instance<2, true> : launch_instance<2, false>);
  launch(branch, stream, gpost, alpha, beta, gpre, sout, nout, T, st, zero, nzero, br1, rio, alpha1, beta1);
}
"""

residual_fp32_norm_SHAPES = {((1, None), "residual_fp32_norm")}  # token rows of hidden size 8192
residual_fp32_norm_DETERMINISTIC = True
residual_fp32_norm_HIDDEN = 8192


def residual_fp32_norm_build(*, pdl=False):
    """The extension: the plain kernels, or with pdl their PDL form (griddepcontrol in every kernel, the launches allow
    programmatic stream serialization)."""
    cpp, cuda, extra = residual_fp32_norm_HOST_CPP, residual_fp32_norm_CUDA, ("--use_fast_math",)
    if pdl:
        # muse-pdl-begin
        return build("residual_fp32_norm", cpp, cuda, ["residual"], extra=extra + ("-DMUSE_PDL",))
        # muse-pdl-end
        raise ValueError("residual_fp32_norm: this file carries no PDL form")
    return build("residual_fp32_norm", cpp, cuda, ["residual"], extra=extra)


def residual_fp32_norm_residual_gates(gate):
    """The boundary's FP32 factors of a residual gate: beta = sigmoid(gate / 0.3), alpha = sqrt(sigmoid(-gate / 0.3) *
    (1 + beta))."""
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


def residual_fp32_norm_prepare(*, device, pdl=False):
    """The extension, the empty `zero` buffer, and one warm launch of each kernel (_warm)."""
    state = {"ext": residual_fp32_norm_build(pdl=pdl), "none": torch.empty((0,), dtype=torch.int32, device=device)}
    residual_fp32_norm__warm(state, device)
    return state


def residual_fp32_norm__warm(state, device):
    """One row through each of the 4 kernels (run and run_rebuild, each in both forms) on dummy buffers, so that
    no kernel's first launch (its lazy load) lands in a timed or captured call."""
    bf = torch.zeros((1, residual_fp32_norm_HIDDEN), dtype=torch.bfloat16, device=device)
    f32 = torch.zeros((1, residual_fp32_norm_HIDDEN), dtype=torch.float32, device=device)
    g = torch.zeros((residual_fp32_norm_HIDDEN,), dtype=torch.bfloat16, device=device)
    ab = torch.ones((residual_fp32_norm_HIDDEN,), device=device)
    sout, nout = torch.empty_like(f32), torch.empty_like(bf)
    rio = torch.empty((1,), dtype=torch.float32, device=device)
    for na in (False, True):
        residual_fp32_norm_run(state, branch=bf, stream=f32, alpha=ab, beta=ab, gpre=g, nout=nout, rio=rio, na=na)
        residual_fp32_norm_run_rebuild(
            state,
            branch=bf,
            stream=f32,
            gpost=g,
            alpha=ab,
            beta=ab,
            gpre=g,
            sout=sout,
            nout=nout,
            first=(bf, rio, ab, ab),
            na=na,
        )


def residual_fp32_norm_run(state, branch, stream, alpha, beta, gpre, nout, rio, *, zero=None, na=False):
    """The first boundary of the recompute pair: nout = rms(stream') * (1 + gpre) (BF16), rio [T] = the branch's RMS
    factor; stream' is not written. na: the L1-bypassing form."""
    # residual(branch, stream, gpost, alpha, beta, gpre, sout, nout, mode, na, zero, br1, rio, alpha1, beta1): MODE 1
    # reads neither gpost, br1, alpha1 nor beta1 and writes no sout, so those slots carry any valid pointer.
    state["ext"].residual(
        branch,
        stream,
        alpha,  # gpost: unused
        alpha,
        beta,
        gpre,
        stream,  # sout: unused
        nout,
        1,
        na,
        state["none"] if zero is None else zero,
        branch,  # br1: unused
        rio,
        alpha,  # alpha1: unused
        beta,  # beta1: unused
    )


def residual_fp32_norm_run_rebuild(state, branch, stream, gpost, alpha, beta, gpre, sout, nout, first, *, na=False):
    """The second boundary of the recompute pair (the branch scaled by 1 + gpost; sout = stream' in FP32), where
    `stream` is the layer's input stream and first = (branch, rio, alpha, beta) of run rebuilds the first boundary's
    stream'. na: the L1-bypassing form, one block per SM."""
    state["ext"].residual(branch, stream, gpost, alpha, beta, gpre, sout, nout, 2, na, state["none"], *first)


# ==== layer ====
# The layer step over the kernel modules: prepare(weights) -> state (untimed, once) and kernel_fn(data, state) ->
# (hidden, stream, ids). The tables below are the stage x T dispatch (which module, variant or pin serves each stage at
# T tokens); the state holds every module's state, the layer's weights and its side stream.

# Model geometry (Muse Spark, one H200 = 32 local experts)
HIDDEN = 8192
D_EXPERT = 4096
TOP_K = 8
Q_SIZE = 1024  # 16 query heads x head dim 64; qkv rows: [Q 1024 | K 128 | V 128 | gate 1024]
ROPE_THETA = 500_000.0

# ---- stage x T dispatch
# Dense GEMMs: name -> (state weight [N, K], fp32 output); the router GEMM returns both halves (hi | lo partial
# logits).
DENSE = {
    "qkv": ("qkv_gate", False),
    "o": ("o", False),
    "router": ("router_hilo", True),
    "pooler": ("pooler", False),
    "unpooler": ("unpooler", False),
}


class LtPin(NamedTuple):
    """A cuBLASLt configuration (dense_bf16_gemm_cublaslt.prepare reads it by position)."""

    algo: int  # algorithm id
    tile: int  # CUBLASLT_MATMUL_TILE_* value
    stages: int  # CUBLASLT_MATMUL_STAGES_* value
    split_k: int
    reduction: int  # CUBLASLT_REDUCTION_SCHEME_* value
    swizzle: int
    custom: int  # custom option
    workspace: bool


# (T, GEMM) -> cuBLASLt pin, where a pinned configuration beats torch.mm; every other (T, GEMM) runs torch.mm.
# Provenance: H200 (sm_90a), the cuBLAS of the pinned SGLang image, every configuration cuBLASLt offers for algo 66
# timed against torch.mm under CUDA graph replay with a cold L2; re-tune on a cuBLAS upgrade. A pin is exact-size:
# cuBLASLt offers a configuration only at or near the M it was found for, so a pin does not extend to a band of T.
# Tiles: 496 = 256x104, 23 = 128x256, 24 = 256x128, 423 = 128x304, 201 = 176x128, 29 = 128x160; stages 35 = 64xAUTO.
# T 3012 o runs without workspace: no memset node before it (torch.mm's choice has one, which breaks the programmatic
# launch chain).
LT_PIN = {
    (3012, "qkv"): LtPin(algo=66, tile=496, stages=35, split_k=1, reduction=0, swizzle=0, custom=7, workspace=True),
    (3012, "o"): LtPin(algo=66, tile=23, stages=35, split_k=1, reduction=0, swizzle=0, custom=4, workspace=False),
    (3012, "pooler"): LtPin(algo=66, tile=24, stages=35, split_k=1, reduction=0, swizzle=0, custom=7, workspace=True),
    (3012, "unpooler"): LtPin(
        algo=66, tile=423, stages=35, split_k=1, reduction=0, swizzle=0, custom=5, workspace=True
    ),
    (16384, "o"): LtPin(algo=66, tile=201, stages=35, split_k=1, reduction=0, swizzle=0, custom=2, workspace=True),
    (16384, "unpooler"): LtPin(
        algo=66, tile=201, stages=35, split_k=1, reduction=0, swizzle=0, custom=2, workspace=True
    ),
    (16384, "pooler"): LtPin(algo=66, tile=29, stages=35, split_k=1, reduction=0, swizzle=0, custom=1, workspace=True),
}

# Up to SLICED_MAX_TOKENS tokens the model computes only this GPU's UNPOOL_SLICE columns of the unpooler output and
# leaves the rest zero (the problem's "T <= 8: [y @ unpooler[:1024].T, 0, ..., 0]").
SLICED_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
# From here the experts run the fine tile plan (moe_nvfp4_gemm_grouped.run's `fine`; the plans: its .cu, rem_tile);
# any value between the scored 753 and 3012 dispatches them alike.
MOE_FINE_MIN_T = 2048
# Up to here the recompute pair runs in its L1-bypassing form (fewer DRAM bytes).
BND_RC_NA_MAX_T = 1024
# Up to here the router GEMM runs as ROUTER_KSPLIT batched GEMMs over K slices (FP32 partials) and the route sums the
# partials: split-K parallelism without a reduce kernel on the side stream's critical path. The route is built for
# that split count.
ROUTER_KSPLIT_MAX_T = 1024
ROUTER_KSPLIT = moe_nvfp4_gemm_grouped_ROUTE_KSPLIT


def _split_router(router):
    """FP32 router -> BF16 hi / lo halves (round to nearest, lo = bf16(W - hi)) stacked as one [512, 8192] GEMM."""
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    return torch.cat([hi, lo], 0).contiguous()


def _builders(fast_scales):
    """The extensions prepare uses (the fast or the exact block-scale decode), as build_all's callables."""
    return [
        lambda: moe_nvfp4_gemm_grouped_build(pdl=True, fast_scales=fast_scales),
        lambda: attn_fp8_extend_build(pdl=True),
        lambda: qkv_fp8_rope_build(pdl=True),
        lambda: residual_fp32_norm_build(pdl=True),
        dense_bf16_gemm_cublaslt_build,
    ]


def _build_all():
    """Every extension and build variant (prepare builds only the ones it uses): the local build hook."""
    build_all(_builders(True) + [lambda: moe_nvfp4_gemm_grouped_build(pdl=True, fast_scales=False)])


def _lt_gemms(st):
    """dense_bf16_gemm_cublaslt.prepare's table: (T, GEMM) -> (M, N, K, fp32 output, pin) for every LT_PIN entry."""
    return {(T, name): (T, *st[DENSE[name][0]].shape, DENSE[name][1], pin) for (T, name), pin in LT_PIN.items()}


def prepare(weights):
    dev = weights["qkv_gate"].device
    if torch.cuda.get_device_capability(dev) != (9, 0):
        raise RuntimeError("sm_90 (H200) only")
    fast_scales = moe_nvfp4_gemm_grouped_fast_scales_ok(weights)
    build_all(_builders(fast_scales))  # in parallel; the modules' prepare then load them
    st = {n: weights[n].contiguous() for n in ("qkv_gate", "o", "pooler", "unpooler")}
    st["router_hilo"] = _split_router(weights["router"].float())
    st["a1"], st["b1"] = residual_fp32_norm_residual_gates(weights["attn_residual_gate"])
    st["a2"], st["b2"] = residual_fp32_norm_residual_gates(weights["ffn_residual_gate"])
    for n in ("pre_ffn_norm", "post_ffn_norm", "next_pre_attn_norm"):
        st["g_" + n] = weights[n].contiguous()  # BF16 as given, applied as 1 + w in FP32
    st["moe"] = moe_nvfp4_gemm_grouped_prepare(weights, pdl=True, fast_scales=fast_scales)
    st["attn"] = attn_fp8_extend_prepare(device=dev, pdl=True)
    st["qk"] = qkv_fp8_rope_prepare(device=dev, theta=ROPE_THETA, pdl=True)
    st["bnd"] = residual_fp32_norm_prepare(device=dev, pdl=True)
    st["gemm"] = dense_bf16_gemm_cublaslt_prepare(gemms=_lt_gemms(st), device=dev)
    st["side"] = torch.cuda.Stream(device=dev)  # router GEMM + top-8, concurrent with the pooler GEMM
    torch.cuda.synchronize()
    return st


def _gemm(state, x, name):
    """x [T, K] @ W[N, K]^T: the pinned cuBLASLt algorithm for this (T, GEMM), else torch.mm."""
    T = x.shape[0]
    wn, f32 = DENSE[name]
    w = state[wn]
    if (T, name) not in LT_PIN:
        return torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else torch.mm(x, w.t())
    out = torch.empty((T, w.shape[0]), dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
    dense_bf16_gemm_cublaslt_run(state["gemm"], key=(T, name), x=x, w=w, out=out)
    return out


def _router_partials(state, h):
    """[ROUTER_KSPLIT, T, 512] FP32: h's K slices times the router's (hi | lo) K slices, one batched GEMM (strided
    views, no copies)."""
    T, K = h.shape
    w = state["router_hilo"]
    ks = K // ROUTER_KSPLIT
    a = h.view(T, ROUTER_KSPLIT, ks).transpose(0, 1)  # [S, T, ks], strides (ks, K, 1)
    b = w.view(w.shape[0], ROUTER_KSPLIT, ks).permute(1, 2, 0)  # [S, ks, 512], strides (ks, 1, K)
    return torch.bmm(a, b, out_dtype=torch.float32)


def _check_inputs(data):
    """The layout kernel_fn relies on (shapes and config only: no values, nothing synchronizes): B requests of L new
    tokens each, the model's hidden size, RoPE off or at the model's theta (prepare builds its frequencies)."""
    cfg = data["config"]
    T, B, L = cfg["tokens"], cfg["batch"], cfg["q_len"]
    if T != B * L or tuple(data["attn_input"].shape) != (T, HIDDEN) or tuple(data["stream"].shape) != (T, HIDDEN):
        got = tuple(data["attn_input"].shape)
        raise ValueError(f"kernel_fn: expected {B} x {L} tokens of width {HIDDEN}, got {got}")
    if cfg["rope_theta"] not in (0, ROPE_THETA):
        raise ValueError(f"kernel_fn: rope_theta {cfg['rope_theta']} (built for 0 or {ROPE_THETA})")


def kernel_fn(data, state):
    _check_inputs(data)
    T = data["config"]["tokens"]
    l1_bypass = T <= BND_RC_NA_MAX_T
    qkv = _gemm(state, data["attn_input"], "qkv")
    q8 = _qk_prep(state, data=data, qkv=qkv)
    attn_out = _attention(state, data=data, q8=q8, qkv=qkv)
    o_out = _gemm(state, attn_out, "o")
    h, branch_rms, moe_counters = _first_boundary(state, o_out=o_out, stream=data["stream"], l1_bypass=l1_bypass)
    p, routes, ids = _route_and_pool(state, h=h, local_start=data["local_start"], moe_counters=moe_counters)
    moe = _experts(state, p=p, routes=routes, moe_counters=moe_counters)
    f = _unpooler(state, moe)
    first = (o_out, branch_rms, state["a1"], state["b1"])
    hidden, stream2 = _second_boundary(state, f=f, stream=data["stream"], first=first, l1_bypass=l1_bypass)
    return hidden, stream2, ids


def _qk_prep(state, *, data, qkv):
    """q/k norm and RoPE: the E4M3 queries [T, Q_SIZE] (uint8), and K / V into the FP8 cache."""
    cfg = data["config"]
    q8 = torch.empty((cfg["tokens"], Q_SIZE), dtype=torch.uint8, device=data["attn_input"].device)
    qkv_fp8_rope_run(
        state["qk"],
        qkv=qkv,
        positions=data["positions"],
        cache_loc=data["cache_loc"],
        k_scale=data["k_scale"],
        v_scale=data["v_scale"],
        q8=q8,
        k_cache=data["k_cache"],
        v_cache=data["v_cache"],
        rope=bool(cfg["rope_theta"]),
        scaled=cfg["kv_scale"] != 1.0,
    )
    return q8


def _attention(state, *, data, q8, qkv):
    """Attention over the FP8 cache with the output norm and qkv's gate: [T, Q_SIZE] BF16."""
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    keys = data["page_table"].shape[1] * cfg["page_size"]  # the page table's key capacity
    workspace = attn_fp8_extend_workspace(state["attn"], B=B, L=L, window=cfg["window"], keys=keys)
    attn_out = torch.empty((B * L, Q_SIZE), dtype=torch.bfloat16, device=data["attn_input"].device)
    attn_fp8_extend_run(
        state["attn"],
        ws=workspace,
        q8=q8,
        k_cache=data["k_cache"],
        v_cache=data["v_cache"],
        page_table=data["page_table"],
        seq_lens=data["seq_lens"],
        k_scale=data["k_scale"],
        v_scale=data["v_scale"],
        qkv=qkv,
        out=attn_out,
        page=cfg["page_size"],
        sm_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
    )
    return attn_out


def _first_boundary(state, *, o_out, stream, l1_bypass):
    """The first boundary of the recompute pair: h = the pre-FFN norm of stream' (BF16) and the branch's RMS factor
    per row; stream' itself is not written (the second boundary rebuilds it). Block 0 also zeroes the MoE's per-call
    counters (returned)."""
    T, dev = o_out.shape[0], o_out.device
    h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    moe_counters = torch.empty((moe_nvfp4_gemm_grouped_counters(T),), dtype=torch.int32, device=dev)
    branch_rms = torch.empty((T,), dtype=torch.float32, device=dev)
    residual_fp32_norm_run(
        state["bnd"],
        branch=o_out,
        stream=stream,
        alpha=state["a1"],
        beta=state["b1"],
        gpre=state["g_pre_ffn_norm"],
        nout=h,
        rio=branch_rms,
        zero=moe_counters,
        na=l1_bypass,
    )
    return h, branch_rms, moe_counters


def _route_and_pool(state, *, h, local_start, moe_counters):
    """The router GEMM and top-8 on the side stream, concurrent with the pooler GEMM on the current one: the pooler
    output p, the routes (lid, pos, topw) and the expert ids."""
    T, dev = h.shape[0], h.device
    main, side = torch.cuda.current_stream(), state["side"]
    side.wait_stream(main)
    with torch.cuda.stream(side):
        # FP32 hi | lo partial logits: [T, 512], or [ROUTER_KSPLIT, T, 512] K-split partials
        logits = _router_partials(state, h) if T <= ROUTER_KSPLIT_MAX_T else _gemm(state, h, "router")
        ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        topw = torch.empty((T, TOP_K), dtype=torch.float32, device=dev)
        lid = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        pos = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        moe_nvfp4_gemm_grouped_route(
            state["moe"],
            logits=logits,
            local_start=local_start,
            ids=ids,
            topw=topw,
            lid=lid,
            pos=pos,
            zb=moe_counters,
        )
    p = _gemm(state, h, "pooler")
    main.wait_stream(side)
    return p, (lid, pos, topw), ids


def _experts(state, *, p, routes, moe_counters):
    """The routed experts of the pooler output p (gather + plan, both expert GEMMs, combine): [T, D_EXPERT] BF16."""
    T, dev = p.shape[0], p.device
    lid, pos, topw = routes
    workspace = moe_nvfp4_gemm_grouped_workspace(T=T, device=dev)
    moe = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    moe_nvfp4_gemm_grouped_run(
        state["moe"],
        p=p,
        lid=lid,
        pos=pos,
        topw=topw,
        zb=moe_counters,
        ws=workspace,
        out=moe,
        fine=T >= MOE_FINE_MIN_T,
    )
    return moe


def _unpooler(state, moe):
    """moe @ unpooler^T: [T, HIDDEN] BF16 (up to SLICED_MAX_TOKENS tokens only this GPU's slice, the rest zero)."""
    T = moe.shape[0]
    if T <= SLICED_MAX_TOKENS:
        f = torch.zeros((T, HIDDEN), dtype=torch.bfloat16, device=moe.device)
        f[:, :UNPOOL_SLICE] = torch.mm(moe, state["unpooler"][:UNPOOL_SLICE].t())
        return f
    return _gemm(state, moe, "unpooler")


def _second_boundary(state, *, f, stream, first, l1_bypass):
    """The second boundary of the recompute pair on the layer's input stream (first: the first boundary's operands,
    from which it rebuilds stream'): the next attention input (BF16) and the output stream (FP32)."""
    T, dev = f.shape[0], f.device
    stream2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    residual_fp32_norm_run_rebuild(
        state["bnd"],
        branch=f,
        stream=stream,
        gpost=state["g_post_ffn_norm"],
        alpha=state["a2"],
        beta=state["b2"],
        gpre=state["g_next_pre_attn_norm"],
        sout=stream2,
        nout=hidden,
        first=first,
        na=l1_bypass,
    )
    return hidden, stream2
