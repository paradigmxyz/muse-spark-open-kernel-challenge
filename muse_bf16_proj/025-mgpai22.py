# okc: problem=muse_bf16_proj
# 11-01 00Z draw copy d8 of t193-stk3 c5480d7a (comment-only; bf9-0840)
# t193-stk3 (t-0193 BF16 stack, refill-0740): Cloudy e622fa43 stack_v2 137518b8 (lb20_ul + E74 PBT + XRQ + qx lane-own
# + gv pooler riders) + t-0880 bf16-swarm-stk1 riders (e346 qx ramped prologue, e362 split12 omap prefetch) + t-0282
# L276 o m256 cuBLASLt pin (tile 21). Names sab_t193s3 / splitk_lb20ul_xrq_t193s3 / *_xrq3.
# t49-rqxb2-router-rot (t-0049): t49-rqxb2-router32-nt32 9c25759d (pod: router m32 5.663 -> 5.446 us) plus a rotated
# FP32 add order in router_split's epilogue: the tile leaves in 8-token chunks of 128 float4 red.adds and split sp starts
# at chunk sp mod NCH, so the S splits of a tile, which finish together, hit different output lines first. Fit of
# t175-rq-tune-1 router times on (k blocks per CTA, S): a split-proportional 0.13-0.14 us per split at m16/m32/m128,
# the same at one and two token tiles per split, i.e. per output element (S adds each), not per CTA. Only the add
# order changes; FP32 sums were already order-dependent (~1e-7 relative, router bound 1e-4).
# t175-rqx-b2: BF16 split-K (rq) and router (rk) kernels derived from work by chenwainuo and Madhavan113, used with permission.
# = rqx 14bb4c32 regenerated on t77-gvroll2 8f3a84be (tune/t175_make_rq.py + tune/t175_make_rqx.py; the routes of
# _SK_PLANS / _RT_PLANS run first, every other shape takes the t77-gvroll2 route described below), with lq's dead
# unpooler m128 plan removed (split12 owns that shape) and one prepare() tail (synchronize, empty_cache) for every
# return path.
# t77-gvroll2 (t-0077): t77-gvroll 82ad66f1 with qkv_gate at 16 tokens back on bundle1's XB 0 plan (rolling x lost
# there: m16 0.986 both orders, runs/2026-10-28T204423Z-82ad66f1.json); rolling x stays at 32 tokens only (m32 1.013).
# t77-gvroll (t-0077): t77-bundle1 3c833d7c plus gv XB 3 / 4 for qkv_gate at 16 / 32 tokens: on a full token tile set
# (FX) each tile's next-step x loads into the same B registers right after that tile's MMAs (no extra registers, unlike
# XB 2), so a step's x has a whole step of the warp's work to arrive; other token counts keep XB 0 / 1 (ncu 3c833d7c:
# qkv m32 gv long_scoreboard 74% of stalls; x ablation -1.05 us).
# t77-bundle1 (t-0077): t77-bundle0 bd59b5cf plus SR_QX_SWEEP: qx's main weight stream (qkv_gate 1-8 tokens) packed in
# sweep order [k step][CTA][warp][1536 B] instead of CTA-major, so at each stage the 132 CTAs read one contiguous run
# (t-0080 bf16-roof-pattern: qkv12 bytes bulk sweep 8.27 us vs per-CTA partition 8.67, profiles/bf16-roof-pattern-gpu4-1028.txt).
# t77-bundle0 (t-0077): bf1651028w-lqx-ridb-rt8 5c0f94bd plus t-0045 t45-sa-stack ee67647a's rwide epilogue hunk (owner
# rank a compile-time constant per unrolled float4 and no bar.sync when OWN % 128 == 0), taken as its diff against fc7ebe03.
# bf1651028w (t-0029): t-0045 t45-lqx 52d2d890 + t-0031 bf16-7-fc7-riders-b 9180e272 hunks + t-0022 bf16-3-r7rt8 19b69b6e hunks,
# each taken as its diff against fc7ebe03 and applied in that order (header lines of each follow).
# bf16-3-r7rt8: t45-r7-stack fc7ebe03 plus the router at 2-8 tokens on rtail with one 8-token n-tile (rtail8 =
# launch_rtail<1, 4, 16>) instead of tiny_hilo (bf16-3-rtail8 b3936c45 on d6ff96df: router m8 5.70 -> 5.25-5.28 us,
# tune/ab.py both orders).
# t45-lqx: the submission below plus unpooler at exactly 128 tokens on
# lq_kernel, the lossless 12-bit swap-AB kernel whose out-of-window weights get an exact
# escape-correction wgmma group (profiles/t45-lqx-summary.txt). The submission it extends:
# bf16-7-fc7-riders-b: bf16-7-fc7-riders (675e48ce) with SR_QX_LOADX = 0 (H2 measured negative on qx).
# bf16-7-fc7-riders: t45-r7-stack (fc7ebe03) plus t-0031's riders measured on d6ff96df (bf16-7-sass2 abd0cf21;
# profiles/bf16-7-fc7-riders-merge.md): o at 17-32 and 113-128 on ol_kernel over step-major (K-major) weight units,
# gv's cluster reduce waiting with a relaxed try_wait plus an acquire fence, gv's x-first advancing-pointer loop for
# the XB 0 / RT 1 plans (qkv_gate at 16 tokens, the pooler at 8), and qx's x reload pinned after the step's MMAs.
# t45-r7-stack's own versions of the other riders stay: rtail's own quarter, gv FX, cps12's x loads after the MMAs.
"""Dense projections: whole-row kernels up to 8 tokens, mma.sync / swap-AB wgmma at 9-32 and 113-128, cuBLAS elsewhere.

gv           pooler at 1-8 and 17-32 tokens, o at 1-16 tokens, qkv_gate at 9-32 tokens,
             unpooler at 17-32 tokens: mma.m16n8k16 with 16 weight rows per warp (32 for the pooler
             and unpooler at 17-32 tokens, sharing the tokens' B registers) as the A operand and the
             tokens as B, the lossless 12-bit form below read in a stream order made for the launch
             shape straight into registers (at 17-32 tokens the pooler's weights and x through a
             three-stage cp.async ring per warp in shared memory) and the rare out-of-window weights
             XOR-patched in registers before the MMAs; a CTA's K ranges add in shared memory in a
             fixed order, and the four K splits of qkv_gate are one cluster that reduce-scatters
             through distributed shared memory. No global scratch, counter or atomic.
cps12        pooler and unpooler at 9-16 tokens: the same mma.sync scheme over whole K per CTA,
             the 12-bit weights through a per-warp cp.async shared-memory ring.
qx           qkv_gate at 1-8 tokens: gv's operands and 12-bit units, one CTA per SM (132): CTA b takes
             16-row tile b over the whole K through a per-warp cp.async ring, plus one of 11 K pieces of
             the 12 remaining tiles; the pieces' FP32 partials meet in a global scratch, and the last
             CTA of a tile (an atomic counter it resets) adds them in piece order and stores the tile.
m<=8        CUDA whole-row kernels (no split-K workspace, counters or atomics): BF16 layers
             stream a lossless 12-bit form of W (low bytes plus 4-bit sign / exponent-offset codes,
             the rare out-of-window weights in a per-row-block list), rebuilt to BF16 in registers,
             through mma.m16n8k16 with x as the A operand (the pooler's CTAs start at staggered K
             steps); the router reads its FP32 weights directly with FP32 FMAs at one token. Each
             output is summed inside one CTA and stored once.
router       2-16 tokens: mma.m16n8k16 with 16 weight rows per warp as the A operand and the tokens
             as B, from a lossless lane-major repack of SGLang's BF16 hi + lo split, both halves
             accumulated in FP32, every weight load of a warp in flight at once. The K splits of a row
             group (4 at 2-8 tokens, 16 at 9-16) are one thread-block cluster: each split st.asyncs
             quarters of its sum into the other owner ranks' shared memory (its own quarter by a plain
             store), which add the splits in a fixed order. No global scratch, counter or atomic.
router       17-32 and 65-256 tokens: the same hi + lo pair on wgmma, the weights (a lossless
             64-row x 64-k unit repack) and x by TMA through a shared-memory ring. The K splits of
             an output tile are one cluster; every rank receives 1/S of each split's FP32 tile by
             st.async, sums the splits in a fixed order and stores its share.
router       33-64 and 257-4096 tokens: FP32 weights split once into BF16 hi + lo in prepare(); a
             Triton kernel accumulates x @ hi.T + x @ lo.T in FP32 on tensor cores, computed as
             W @ x.T, split-K across CTAs over uneven K ranges, with an in-kernel reduction: the
             last CTA of each output tile reads the FP32 sum back and resets the workspace, so no
             separate reduce, cast or add launch. o at 17-32 tokens runs the same kernel without the
             lo term (one K split, so no reduction).
bf16 9-32    (where a gv or cps12 pack declines) swap-AB wgmma, weight rows the MMA's M side (64 per
             block), tokens its N side, x by a 2D tensor map built from the call's x. qkv_gate: a
             lossless tile-major, pre-swizzled BF16 repack streams through a shared-memory ring by
             1D bulk copies, two k steps per copy; one consumer warpgroup issues wgmma m64nMTk16
             from shared memory. pooler, unpooler (mw): the same lossless 12-bit form as m<=8, laid
             out as each thread's wgmma A fragments, which every thread loads from global memory
             straight into a register ring, rebuilds to BF16, patches the out-of-window weights in
             by XOR from a per-warp list, and feeds to wgmma with A from registers and B from a
             per-warpgroup x ring. Warpgroups of a CTA and cluster CTAs split K; the partials meet
             through (distributed) shared memory in a fixed order: no global scratch, counter or
             atomic.
bf16 113-128 pooler (from 116 tokens): the same swap-AB scheme with a 128-token tile, separate
             weight and x rings fed by two producer warps, split-K over two cluster CTAs whose
             partials meet in split 0's shared memory, and a TMA store of the BF16 tile. qkv_gate:
             one ring of weight + x stages (2D TMA on the unpacked W) fed by a producer warpgroup,
             two wgmma commit groups in flight, three cluster K splits that each reduce a third of
             the tile's token columns. o: one CTA per 64 weight rows over the whole K, one ring of
             weight + x stages, one commit group in flight. No global scratch, counter or atomic.
unpooler     65-256 tokens: cuBLAS on a transposed copy of W made in prepare() (x @ Wt, a
             lossless relayout for which cuBLAS picks a faster kernel than for x @ W.T).
lq           unpooler at exactly 128 tokens: the lossless 12-bit form as each
             thread's wgmma A fragments by 1D bulk copies into a shared-memory ring, x by TMA into
             its own ring, swap-AB wgmma with A from registers; out-of-window weights corrected
             exactly by one more SS wgmma group over x columns a gather warp copies out of the x
             stages; K halves in a 2-CTA cluster meet through distributed shared memory (see the
             lq block).
cuBLASLt     pooler at 104-115 and 176-256 tokens.
             Algorithms picked offline per layer and token range (cold-L2 graph replay
             sweeps on H200), excluding partially filled tiles that lose to default cuBLAS.
             Each is validated with cublasLtMatmulAlgoCheck when first used for a shape,
             else cuBLASLt's own pick runs.
c72          qkv_gate at exactly 256 tokens: a CUTLASS 4.5 sm90 TMA warp-specialized mainloop in its
             own kernel, one CTA per 64-token x 72-row output tile (128 CTAs, one wave), no workspace,
             counter or atomic; the kernel writes its tile with 16-byte stores.
cuBLASLt     exactly 128 or 256 tokens on cuBLASLt 13.1.1 (pinned): pooler and unpooler at both,
             qkv_gate (when the c72 plan does not run) and o at 256. Algorithms fixed by their 9
             config fields, some on a transposed copy of W; they run only when cuBLASLt accepts
             every field, else the routes above.
otherwise    cuBLAS (F.linear), as SGLang's bf16_gemm_dispatch runs them on H200; the router
             above 4096 tokens likewise runs SGLang's two hi/lo GEMMs.
"""

from pathlib import Path
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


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


# Split-K scratch: FP32 partial sums and per-tile arrival counters. Each output tile's last
# CTA zeroes its slice again, so the buffers are clean before and after every launch.
WS_FLOATS = 1 << 20
CNT_SLOTS = 1 << 14


@triton.jit
def _xwt_kernel(x_ptr, w_ptr, out_ptr, ws_ptr, cnt_ptr, M, N, K_ARG,
                stride_xm, stride_xk, stride_wn, stride_wl, stride_om,
                BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                SPLIT_K: tl.constexpr, HILO: tl.constexpr, RAGGED: tl.constexpr):
    """out[M, N] = x[M, K] @ W[N, K].T (W = hi + lo when HILO), computed as acc[BN, BM] = W @ x.T.
    Grid (N/BN, SPLIT_K, cdiv(M, BM)). Even splits: K_ARG is each split's K extent and CTA
    (n, s, m) covers [s*K_ARG, (s+1)*K_ARG). RAGGED: K_ARG is K/BK and the CTA covers the K steps
    [s*K_ARG//SPLIT_K, (s+1)*K_ARG//SPLIT_K), so splits differ by at most one step and the CTA
    count can be fitted to the GPU."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    if RAGGED:
        lo = pid_k * K_ARG // SPLIT_K
        hi = (pid_k + 1) * K_ARG // SPLIT_K
        k_start = tl.multiple_of(lo * BK, BK)
        step = 1
    else:
        lo = 0
        hi = K_ARG
        k_start = pid_k * K_ARG
        step = BK
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = k_start + tl.arange(0, BK)
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :]
    xt_ptrs = x_ptr + offs_m[None, :] * stride_xm + offs_k[:, None] * stride_xk  # x.T tile [BK, BM]
    xt_mask = offs_m[None, :] < M
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for _ in range(lo, hi, step):
        xt = tl.load(xt_ptrs, mask=xt_mask, other=0.0)
        acc = tl.dot(tl.load(w_ptrs), xt, acc)
        if HILO:
            acc = tl.dot(tl.load(w_ptrs + stride_wl), xt, acc)
        w_ptrs += BK
        xt_ptrs += BK * stride_xk
    o_mask = (offs_m[None, :] < M) & (offs_n[:, None] < N)
    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    if SPLIT_K == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=o_mask)
    else:
        ws_ptrs = ws_ptr + offs_n[:, None] * M + offs_m[None, :]
        tl.atomic_add(ws_ptrs, acc, mask=o_mask, sem="relaxed")
        # The CTA barrier orders every thread's partial sums before the one-thread release on
        # the tile's counter; the last CTA's acquire on it orders its reads after all of them
        # (the semaphore pattern CUTLASS's serial split-K uses).
        tl.debug_barrier()
        tile = pid_m * tl.num_programs(0) + pid_n
        arrived = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel")
        if arrived == SPLIT_K - 1:
            total = tl.load(ws_ptrs, mask=o_mask, other=0.0, cache_modifier=".cg")
            tl.store(out_ptrs, total.to(out_ptr.dtype.element_ty), mask=o_mask)
            # The compiler may give this load and the clearing store below different
            # thread-to-element layouts: every thread must finish reading before any clears.
            tl.debug_barrier()
            tl.store(ws_ptrs, tl.zeros((BN, BM), dtype=tl.float32), mask=o_mask)
            tl.store(cnt_ptr + tile, 0)


# (BN, BM, BK, SPLIT_K, num_warps, num_stages) for the router at 33-64 and 257-4096 tokens, from
# cold-L2 graph-replay sweeps on H200 (tune/tune.py).
def _router_plan(m):
    if m <= 64:
        return (64, 64, 128, 16, 4, 3)   # 64 CTAs
    return (64, 64, 128, 8, 4, 3)        # 160 CTAs at m=257


# Above this many tokens the router's split-K partial sums outgrow the workspace; it runs as
# two cuBLAS GEMMs on the hi/lo split instead, as SGLang does.
ROUTER_TRITON_MAX_M = WS_FLOATS // 256


def _launch(x, w, stride_wl, out, state, plan, hilo):
    bn, bm, bk, split_k, warps, stages = plan
    m, k = x.shape
    n = out.shape[1]
    grid_m = triton.cdiv(m, bm)
    if split_k > 1 and (m * n > WS_FLOATS or (n // bn) * grid_m > CNT_SLOTS):
        split_k = 1
    ragged = (k // bk) % split_k != 0
    _xwt_kernel[(n // bn, split_k, grid_m)](
        x, w, out, state["ws"], state["cnt"], m, n, k // bk if ragged else k // split_k,
        x.stride(0), x.stride(1), w.stride(0), stride_wl, out.stride(0),
        BN=bn, BM=bm, BK=bk, SPLIT_K=split_k, HILO=hilo, RAGGED=ragged,
        num_warps=warps, num_stages=stages)
    return out


# out[M, N] = x[M, K] @ W[N, K].T through cuBLASLt (host code only; links libcublasLt), in one of
# three operand layouts:
#   0  column-major out.T [N, M] = W [N, K] (stored K x N, op T) @ x.T (stored K x M); w is W.
#   2  column-major as 0, but w is Wt = W.T [K, N] contiguous (stored N x K, op N).
#   3  row-major out [M, N] = x [M, K] @ Wt [K, N].
# An algorithm is either the 8 words of a cublasLtMatmulAlgo_t or its 9 config fields (algorithm id,
# tile, split-K, reduction scheme, swizzle, custom option, stages, inner shape, cluster shape); the
# config must set and read back exactly and accumulate in FP32 (no TF32 inputs). Either is validated
# with cublasLtMatmulAlgoCheck when first used for a shape, else cuBLASLt's own pick runs.
_LT_CPP = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

#define LT_CHECK(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, "cuBLASLt status ", (int)(x))

namespace {
cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = [] {
    cublasLtHandle_t v;
    LT_CHECK(cublasLtCreate(&v));
    return v;
  }();
  return h;
}
struct LtPlan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
  cublasLtMatmulAlgo_t algo;
  bool given;  // the requested algorithm, not the heuristic fallback
};
std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, std::vector<int64_t>>, LtPlan> lt_plans;

// The config fields in their order; the inner and cluster shape ids are 16-bit, the rest 32-bit.
const cublasLtMatmulAlgoConfigAttributes_t lt_fields[9] = {
    CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
    CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};

bool lt_field(const cublasLtMatmulAlgo_t& algo, int i, int64_t& value) {
  size_t written = 0;
  if (i >= 7) {
    uint16_t v = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, lt_fields[i], &v, sizeof(v), &written) != CUBLAS_STATUS_SUCCESS)
      return false;
    value = v;
  } else {
    uint32_t v = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, lt_fields[i], &v, sizeof(v), &written) != CUBLAS_STATUS_SUCCESS)
      return false;
    value = v;
  }
  return true;
}

// Build an algorithm from its 9 config fields; false unless every field reads back as given and
// it accumulates in FP32 without TF32 inputs.
bool lt_config(const std::vector<int64_t>& cfg, cublasLtMatmulAlgo_t& algo) {
  if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             CUDA_R_16BF, (int)cfg[0], &algo) != CUBLAS_STATUS_SUCCESS)
    return false;
  for (int i = 1; i < 9; ++i) {
    const uint32_t v32 = (uint32_t)cfg[i];
    const uint16_t v16 = (uint16_t)cfg[i];
    const void* v = i >= 7 ? (const void*)&v16 : (const void*)&v32;
    cublasLtMatmulAlgoConfigSetAttribute(&algo, lt_fields[i], v, i >= 7 ? sizeof(v16) : sizeof(v32));
  }
  for (int i = 0; i < 9; ++i) {
    int64_t value = 0;
    if (!lt_field(algo, i, value) || value != cfg[i]) return false;
  }
  uint64_t flags = 0;
  size_t written = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof(flags),
                                        &written) != CUBLAS_STATUS_SUCCESS)
    return false;
  return (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) == CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F &&
         !(flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32);
}

LtPlan& lt_plan(const at::Tensor& x, const at::Tensor& w, const std::vector<int64_t>& spec, int64_t layout,
                int64_t ws_bytes) {
  TORCH_CHECK(layout == 0 || layout == 2 || layout == 3, "cuBLASLt layout must be 0, 2 or 3");
  TORCH_CHECK(spec.size() == 9 || spec.size() * sizeof(int64_t) == sizeof(cublasLtMatmulAlgo_t),
              "algo needs 8 words or 9 config fields");
  const int64_t M = x.size(0), K = x.size(1), N = layout ? w.size(1) : w.size(0);
  const auto key = std::make_tuple(M, N, K, layout, ws_bytes, spec);
  auto it = lt_plans.find(key);
  if (it != lt_plans.end()) return it->second;
  LtPlan p;
  LT_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t ta = layout ? CUBLAS_OP_N : CUBLAS_OP_T, tb = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (layout == 3) {
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, M, K, x.stride(0)));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, N, w.stride(0)));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, M, N, N));
    const cublasLtOrder_t row = CUBLASLT_ORDER_ROW;
    for (auto d : {p.a, p.b, p.c})
      LT_CHECK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof(row)));
  } else {
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, layout ? N : K, layout ? K : N, w.stride(0)));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, x.stride(0)));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, N));
  }
  cublasLtMatmulHeuristicResult_t chk = {};
  if (spec.size() == 9) {
    p.given = lt_config(spec, p.algo);
  } else {
    std::memcpy(&p.algo, spec.data(), sizeof(p.algo));
    p.given = true;
  }
  p.given = p.given &&
            cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.a, p.b, p.c, p.c, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= (size_t)ws_bytes;
  if (!p.given) {
    cublasLtMatmulPreference_t pref;
    LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    const uint64_t ws = ws_bytes;
    LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    int found = 0;
    LT_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_handle(), p.op, p.a, p.b, p.c, p.c, pref, 1, &chk, &found));
    cublasLtMatmulPreferenceDestroy(pref);
    TORCH_CHECK(found == 1, "cuBLASLt found no algorithm");
    p.algo = chk.algo;
  }
  return lt_plans.emplace(key, p).first->second;
}
}  // namespace

int64_t lt_version() { return (int64_t)cublasLtGetVersion(); }

// Whether the requested algorithm runs this shape (else the heuristic pick does).
bool lt_accepts(at::Tensor x, at::Tensor w, std::vector<int64_t> spec, int64_t layout, at::Tensor ws) {
  return lt_plan(x, w, spec, layout, ws.numel()).given;
}

void lt_matmul(at::Tensor x, at::Tensor w, at::Tensor out, std::vector<int64_t> spec, int64_t layout, at::Tensor ws) {
  LtPlan& p = lt_plan(x, w, spec, layout, ws.numel());
  const float alpha = 1.f, beta = 0.f;
  const void* a = layout == 3 ? x.data_ptr() : w.data_ptr();
  const void* b = layout == 3 ? w.data_ptr() : x.data_ptr();
  LT_CHECK(cublasLtMatmul(lt_handle(), p.op, &alpha, a, p.a, b, p.b, &beta, out.data_ptr(), p.c, out.data_ptr(), p.c,
                          &p.algo, ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream()));
}
"""
LT_WORKSPACE_BYTES = 32 << 20

# Whole-row kernels for m <= 8 tokens: each output element is summed inside one CTA, so there is
# no split-K workspace, counter or atomic, and the output is written once.
#   tiny_bf16  a warp owns 8 weight rows over a K range; per 32-k step each lane issues one 16 B
#              weight load (row lane/4, k 8*(lane%4)..+8) and one 16 B x load (token lane/4), and
#              two mma.m16n8k16 take x as A (tokens in rows 0-7, rows 8-15 zero) and the weight
#              rows as B. The k order inside a step is permuted identically for x and W, so the
#              sum is unchanged. Loads run D steps ahead of the MMAs. A CTA holds WR row blocks x
#              WK K ranges; the WK partial sums meet in shared memory.
#   tiny_l12   tiny_bf16 over a lossless 12-bit form of W (_l12_pack): per 64-k step each lane
#              reads 16 low bytes (BF16 bits 0-7: exponent LSB and mantissa) and two code words,
#              one per 8 weights, and rebuilds the high bytes (sign, exponent bits 1-7) in
#              registers; the 25% fewer weight bytes are the gain. Weights whose exponent bits
#              1-7 fall outside the matrix's 8-value window decode to a fixed in-window value v'
#              and sit in a row-block list (row, k, w, v'); after its main loop the warp whose K
#              range holds k replaces x*v' by x*w in its FP32 partial (x*v' first, so a probe row
#              comes out exact).
#   tiny_f32   the router: FP32 weights read as they are, FP32 FMAs, R rows per CTA, WK warps over
#              K, a warp-shuffle then shared-memory reduction.
#   tiny_hilo  the router as SGLang's BF16 hi + lo pair with FP32 accumulation on mma.m16n8k16,
#              two rows per warp (see the kernel comment). No plan uses it now (router 2-8 runs
#              rtail8); it stays as the A/B fallback for a 5-tuple router plan.
# One 8-weight group of the 12-bit form (tiny_l12 and sab12 both decode with it).
_L12_DEC = r"""
// l0 / l1 hold the low bytes of weights 0-3 / 4-7; byte j of the code word n is
// sign(w_j) << 7 | d(w_4+j) << 4 | sign(w_4+(j+3)%4) << 3 | d(w_j), d = (exponent bits 1-7) - b7, and
// base4 = b7 * 0x01010101. Each byte of either sum stays below 256, so byte j of ha / hb is the high byte
// (sign, exponent bits 1-7) of weight j / 4 + j; prmt pairs high and low bytes into bf16x2:
// w[0] = (w0, w1), w[1] = (w2, w3), w[2] = (w4, w5), w[3] = (w6, w7).
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t base4, uint32_t* w) {
  const uint32_t ha = (n & 0x87878787u) + base4;
  const uint32_t hb = (__funnelshift_r(n, n, 4) & 0x87878787u) + base4;
  w[0] = __byte_perm(l0, ha, 0x5140);
  w[1] = __byte_perm(l0, ha, 0x7362);
  w[2] = __byte_perm(l1, hb, 0x5140);
  w[3] = __byte_perm(l1, hb, 0x7362);
}
"""
_TINY_DECL = r"""
void tiny_bf16(at::Tensor x, at::Tensor w, at::Tensor out, int64_t plan);
void tiny_l12(at::Tensor x, at::Tensor wb, at::Tensor wn, at::Tensor esc, int64_t base4, at::Tensor out,
              int64_t plan);
void tiny_f32(at::Tensor x, at::Tensor w, at::Tensor out, int64_t plan);
void tiny_hilo(at::Tensor x, at::Tensor w, at::Tensor out, int64_t plan);
"""
_TINY_CU = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
typedef __nv_bfloat16 bf16;

// Weight stream loads: 0 L1-allocating, 1 L1 no-allocate, 2 no-allocate with a 256 B L2 prefetch,
// 3 like 1 but volatile, so the compiler keeps each load where the source issues it.
template <int LP>
__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 v;
  if constexpr (LP == 0) {
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  } else if constexpr (LP == 1) {
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  } else if constexpr (LP == 2) {
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  } else {
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  }
  return v;
}

// x loads stay L1-allocating: every warp of a CTA on the same K range reads the same x.
template <int LP>
__device__ __forceinline__ uint4 ld_x(const void* p) {
  uint4 v;
  if constexpr (LP == 3) {
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  } else {
    v = __ldg(reinterpret_cast<const uint4*>(p));
  }
  return v;
}

// d[0..1] += A[16x16] * B[16x8] with A rows 8-15 zero: a0/a2 hold this lane's x pairs, b0/b1 its W pairs.
template <int LP>
__device__ __forceinline__ void mma_x8(float* d, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  if constexpr (LP == 3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
  } else {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
  }
}

// d += A[16x16] * B[16x8] with all four A registers.
__device__ __forceinline__ void mma_full(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Warp (r, kq) = (warp % WR, warp / WR) holds d[0], d[1] = out[token g][row0 + 2c], [row0 + 2c + 1] of its
// row block (row0 = 8 (blockIdx.x WR + r)) summed over its K range; with WK > 1 the WK partial sums of a
// row block meet in shared memory.
template <int WR, int WK>
__device__ __forceinline__ void store_rows(const float* d, bf16* __restrict__ out, int m, int ldo) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = warp % WR, kq = warp / WR;
  if constexpr (WK == 1) {
    const int g = lane >> 2, c = lane & 3;
    if (g < m)
      *reinterpret_cast<__nv_bfloat162*>(out + (size_t)g * ldo + (blockIdx.x * WR + r) * 8 + 2 * c) =
          __floats2bfloat162_rn(d[0], d[1]);
  } else {
    __shared__ float2 red[WK][WR * 32];
    red[kq][r * 32 + lane] = make_float2(d[0], d[1]);
    __syncthreads();
    for (int i = threadIdx.x; i < WR * 32; i += WR * WK * 32) {
      float2 s = red[0][i];
#pragma unroll
      for (int q = 1; q < WK; ++q) {
        s.x += red[q][i].x;
        s.y += red[q][i].y;
      }
      const int t = (i & 31) >> 2;
      if (t < m)
        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * ldo + (blockIdx.x * WR + (i >> 5)) * 8 + 2 * (i & 3)) =
            __floats2bfloat162_rn(s.x, s.y);
    }
  }
}

// PACK 0 reads W [N, K] as stored. PACK 1 reads the step-major repack from prepare():
// [N/8][K/32][lane][8], so each warp's per-step load is 512 contiguous bytes and a warp's K range
// is one contiguous run. ROT > 0 starts CTA b at step (ROT * b) mod STEPS of its K range and wraps
// (the same order for W and x), so concurrent CTAs read different x lines.
template <int K, int WR, int WK, int D, int DX, int LP, int MINB, int PACK, int ROT>
__global__ void __launch_bounds__(WR * WK * 32, MINB)
tiny_bf16_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ out, int m, int ldx,
                 int ldo) {
  constexpr int STEPS = K / (WK * 32);
  static_assert(ROT == 0 || (STEPS & (STEPS - 1)) == 0, "ROT needs a power-of-two step count");
  constexpr int WSTEP = PACK ? 32 : 4;  // uint4 stride between a lane's consecutive 32-k steps
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = warp % WR, kq = warp / WR;
  const int g = lane >> 2, c = lane & 3;
  const int rb = blockIdx.x * WR + r;
  const int row0 = rb * 8;
  const int k0 = kq * (STEPS * 32) + c * 8;
  const uint4* wp = PACK ? reinterpret_cast<const uint4*>(w) + ((size_t)rb * (K / 32) + kq * STEPS) * 32 + lane
                         : reinterpret_cast<const uint4*>(w + (size_t)(row0 + g) * K + k0);
  const bool xon = g < m;
  const bf16* xp = x + (size_t)(xon ? g : 0) * ldx + k0;
  const int rot = ROT ? (int)(blockIdx.x * ROT) & (STEPS - 1) : 0;
  auto step = [&](int s) { return ROT ? (s + rot) & (STEPS - 1) : s; };
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 wr[D];
  uint4 xr[DX];
#pragma unroll
  for (int s = 0; s < D; ++s)
    if (s < STEPS) wr[s] = ldw<LP>(wp + step(s) * WSTEP);
#pragma unroll
  for (int s = 0; s < DX; ++s)
    if (s < STEPS) xr[s] = xon ? ld_x<LP>(xp + step(s) * 32) : zero;
#pragma unroll
  for (int s = 0; s < STEPS; ++s) {
    const uint4 wv = wr[s % D];
    const uint4 xv = xr[s % DX];
    if (s + D < STEPS) wr[s % D] = ldw<LP>(wp + step(s + D) * WSTEP);
    if (s + DX < STEPS) xr[s % DX] = xon ? ld_x<LP>(xp + step(s + DX) * 32) : zero;
    mma_x8<LP>(d, xv.x, xv.y, wv.x, wv.y);
    mma_x8<LP>(d, xv.z, xv.w, wv.z, wv.w);
  }
  store_rows<WR, WK>(d, out, m, ldo);
}

""" + _L12_DEC + r"""

// prepare() packs W[:n] (_l12_pack) as low bytes [N/8][K/64][lane][16] (uint4 per 64-k step) and code
// words [N/8][K/128][lane][4] (uint4 per two steps: step 2p's words 0, 1, then step 2p + 1's): lane
// (g, c) of row block rb holds row 8 rb + g at k 64 s + 16 c + 0..15, weights 8q..8q+7 in its code word
// q. Each step's two 8-weight groups feed four mma_x8 with the matching x pairs (16 contiguous x values
// per lane). Loads run D step pairs (W) and DX steps (x) ahead; ROT > 0 starts CTA b at pair
// (ROT * b) mod PAIRS of its K range and wraps, the same order for W and x. Row block rb's escapes are
// esc[rb][0, cap), {row % 8 << 16 | k, bits(v') << 16 | bits(w)}, unused slots k = 0xffff: the warp
// whose K range holds k replaces x v' by x w in its partial sum.
template <int K, int WR, int WK, int D, int DX, int LP, int MINB, int ROT>
__global__ void __launch_bounds__(WR * WK * 32, MINB)
tiny_l12_kernel(const bf16* __restrict__ x, const uint4* __restrict__ wb, const uint4* __restrict__ wn,
                const uint2* __restrict__ esc, int cap, uint32_t base4, bf16* __restrict__ out, int m, int ldx,
                int ldo) {
  constexpr int STEPS = K / (WK * 64), PAIRS = STEPS / 2;
  static_assert(STEPS % 2 == 0, "the code words load in step pairs");
  static_assert(ROT == 0 || (PAIRS & (PAIRS - 1)) == 0, "ROT needs a power-of-two pair count");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = warp % WR, kq = warp / WR;
  const int g = lane >> 2, c = lane & 3;
  const int rb = blockIdx.x * WR + r;
  const uint4* bp = wb + ((size_t)rb * (K / 64) + kq * STEPS) * 32 + lane;
  const uint4* np = wn + ((size_t)rb * (K / 128) + kq * PAIRS) * 32 + lane;
  const int kb = kq * (STEPS * 64);
  // Lanes past the last token read token m - 1's x: their A rows only feed outputs that are never stored,
  // and unpredicated loads keep x's address in registers.
  const bool xon = g < m;
  const bf16* xp = x + (size_t)(xon ? g : m - 1) * ldx + kb + c * 16;
  const int rot = ROT ? (int)(blockIdx.x * ROT) & (PAIRS - 1) : 0;
  auto pair = [&](int p) { return ROT ? (p + rot) & (PAIRS - 1) : p; };
  auto xstep = [&](int s) { return 2 * pair(s >> 1) + (s & 1); };
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 lr[D][2], nr[D];
  uint4 xr[DX][2];
#pragma unroll
  for (int p = 0; p < D; ++p)
    if (p < PAIRS) {
      lr[p][0] = ldw<LP>(bp + pair(p) * 64);
      lr[p][1] = ldw<LP>(bp + pair(p) * 64 + 32);
      nr[p] = ldw<LP>(np + pair(p) * 32);
    }
#pragma unroll
  for (int s = 0; s < DX; ++s)
    if (s < STEPS) {
      xr[s][0] = ld_x<LP>(xp + xstep(s) * 64);
      xr[s][1] = ld_x<LP>(xp + xstep(s) * 64 + 8);
    }
  // The row block's first 32 escape slots load now and arrive during the main loop.
  const uint2 none = make_uint2(0xffffu, 0u);  // k 0xffff is in no warp's K range
  const uint2* ep = esc + (size_t)rb * cap;
  uint2 ent = lane < cap ? __ldg(ep + lane) : none;
#pragma unroll
  for (int p = 0; p < PAIRS; ++p) {
    const uint4 l0 = lr[p % D][0], l1 = lr[p % D][1], nv = nr[p % D];
    if (p + D < PAIRS) {
      lr[p % D][0] = ldw<LP>(bp + pair(p + D) * 64);
      lr[p % D][1] = ldw<LP>(bp + pair(p + D) * 64 + 32);
      nr[p % D] = ldw<LP>(np + pair(p + D) * 32);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int s = 2 * p + h;
      const uint4 bv = h ? l1 : l0;
      const uint4 xa = xr[s % DX][0], xc = xr[s % DX][1];
      if (s + DX < STEPS) {
        xr[s % DX][0] = ld_x<LP>(xp + xstep(s + DX) * 64);
        xr[s % DX][1] = ld_x<LP>(xp + xstep(s + DX) * 64 + 8);
      }
      uint32_t w[8];
      dec8(bv.x, bv.y, h ? nv.z : nv.x, base4, w);
      dec8(bv.z, bv.w, h ? nv.w : nv.y, base4, w + 4);
      mma_x8<LP>(d, xa.x, xa.y, w[0], w[1]);
      mma_x8<LP>(d, xa.z, xa.w, w[2], w[3]);
      mma_x8<LP>(d, xc.x, xc.y, w[4], w[5]);
      mma_x8<LP>(d, xc.z, xc.w, w[6], w[7]);
    }
  }
  // Escapes with k in this warp's K range: subtract x v' (exact, as the MMA added it), then add x w.
  for (int e = 0; e < cap; e += 32) {
    if (e) ent = e + lane < cap ? __ldg(ep + e + lane) : none;
    const int ek = (int)(ent.x & 0xffffu);
    unsigned mine = __ballot_sync(0xffffffffu, ek >= kb && ek < kb + STEPS * 64);
    while (mine) {
      const int src = __ffs(mine) - 1;
      mine &= mine - 1;
      const uint32_t ex = __shfl_sync(0xffffffffu, ent.x, src), ey = __shfl_sync(0xffffffffu, ent.y, src);
      const int er = (int)(ex >> 16);
      if (xon && c == er >> 1) {
        const float xv = __bfloat162float(x[(size_t)g * ldx + (ex & 0xffffu)]);
        const float wv = __uint_as_float(ey << 16), vv = __uint_as_float(ey & 0xffff0000u);
        if (er & 1)
          d[1] = fmaf(xv, wv, fmaf(-xv, vv, d[1]));
        else
          d[0] = fmaf(xv, wv, fmaf(-xv, vv, d[0]));
      }
    }
  }
  store_rows<WR, WK>(d, out, m, ldo);
}

template <int K, int R, int WK, int MAXM, int LP, int MINB>
__global__ void __launch_bounds__(WK * 32, MINB)
tiny_f32_kernel(const bf16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int m, int ldx,
                int ldo) {
  constexpr int STEPS = K / (WK * 128);
  const int lane = threadIdx.x & 31, kq = threadIdx.x >> 5;
  const int row0 = blockIdx.x * R;
  const int k0 = kq * (STEPS * 128) + lane * 4;
  uint4 wr[R][STEPS];
#pragma unroll
  for (int s = 0; s < STEPS; ++s)
#pragma unroll
    for (int rr = 0; rr < R; ++rr) wr[rr][s] = ldw<LP>(w + (size_t)(row0 + rr) * K + k0 + s * 128);
  uint2 xr[MAXM][STEPS];
#pragma unroll
  for (int t = 0; t < MAXM; ++t)
#pragma unroll
    for (int s = 0; s < STEPS; ++s)
      xr[t][s] = t < m ? __ldg(reinterpret_cast<const uint2*>(x + (size_t)t * ldx + k0 + s * 128)) : make_uint2(0u, 0u);
  float acc[R][MAXM];
#pragma unroll
  for (int rr = 0; rr < R; ++rr)
#pragma unroll
    for (int t = 0; t < MAXM; ++t) acc[rr][t] = 0.f;
#pragma unroll
  for (int s = 0; s < STEPS; ++s)
#pragma unroll
    for (int t = 0; t < MAXM; ++t) {
      const float x0 = __uint_as_float(xr[t][s].x << 16), x1 = __uint_as_float(xr[t][s].x & 0xffff0000u);
      const float x2 = __uint_as_float(xr[t][s].y << 16), x3 = __uint_as_float(xr[t][s].y & 0xffff0000u);
#pragma unroll
      for (int rr = 0; rr < R; ++rr) {
        float a = acc[rr][t];
        a = fmaf(__uint_as_float(wr[rr][s].x), x0, a);
        a = fmaf(__uint_as_float(wr[rr][s].y), x1, a);
        a = fmaf(__uint_as_float(wr[rr][s].z), x2, a);
        a = fmaf(__uint_as_float(wr[rr][s].w), x3, a);
        acc[rr][t] = a;
      }
    }
#pragma unroll
  for (int rr = 0; rr < R; ++rr)
#pragma unroll
    for (int t = 0; t < MAXM; ++t)
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[rr][t] += __shfl_xor_sync(0xffffffffu, acc[rr][t], off);
  __shared__ float red[WK][R * MAXM];
  if (lane == 0) {
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
      for (int t = 0; t < MAXM; ++t) red[kq][rr * MAXM + t] = acc[rr][t];
  }
  __syncthreads();
  if (threadIdx.x < R * MAXM) {
    const int rr = threadIdx.x / MAXM, t = threadIdx.x % MAXM;
    if (t < m) {
      float s = red[0][threadIdx.x];
#pragma unroll
      for (int q = 1; q < WK; ++q) s += red[q][threadIdx.x];
      out[(size_t)t * ldo + row0 + rr] = s;
    }
  }
}

// Router as BF16 hi + lo MMAs with FP32 accumulation, two weight rows per warp. One m16n8k16 covers a
// 64-k group: A row m = (token t = m % 4, chunk j = m / 4 (rows 8-15: j + 2)), B column n = (row r =
// n % 2, chunk j' = n / 2), and only the j == j' products are kept. Chunk j, MMA k p maps to
// k = 32 (j % 2) + 8 (p % 8 / 2) + 4 (j / 2) + 2 (p / 8) + p % 2, so lane (g, c) reads 8 contiguous x
// values at 32 (g / 4) + 8c of token g % 4 (a0 a2 a1 a3), and 4 contiguous weights at
// 32 ((g / 2) % 2) + 8c + 4 (g / 4) of row g % 2, packed by prepare() as {hi01, hi23, lo01, lo23}:
// [N/2][K/64][lane][8 BF16]. MAXM 8 runs tokens 4-7 as a second A. A CTA holds RP row pairs x WK
// K ranges; the WK partial sums meet in shared memory.
template <int K, int RP, int WK, int MAXM, int D, int MINB>
__global__ void __launch_bounds__(RP * WK * 32, MINB)
tiny_hilo_kernel(const bf16* __restrict__ x, const uint4* __restrict__ w, float* __restrict__ out, int m, int ldx,
                 int ldo) {
  constexpr int G = K / (WK * 64);  // 64-k groups per warp
  constexpr int H = MAXM > 4 ? 2 : 1;  // token halves
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = warp % RP, kq = warp / RP;
  const int g = lane >> 2, c = lane & 3, t = g & 3, hh = g >> 2;
  const int rp = blockIdx.x * RP + r;
  const uint4* wp = w + ((size_t)rp * (K / 64) + kq * G) * 32 + lane;
  const int kx = kq * G * 64 + 32 * hh + 8 * c;
  bool on[H];
  const bf16* xp[H];
#pragma unroll
  for (int q = 0; q < H; ++q) {
    on[q] = t + 4 * q < m;
    xp[q] = x + (size_t)(on[q] ? t + 4 * q : 0) * ldx + kx;
  }
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  float dh[H][4], dl[H][4];
#pragma unroll
  for (int q = 0; q < H; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) dh[q][i] = dl[q][i] = 0.f;
  uint4 wr[D], xr[D][H];
#pragma unroll
  for (int s = 0; s < D; ++s)
    if (s < G) {
      wr[s] = ldw<3>(wp + s * 32);
#pragma unroll
      for (int q = 0; q < H; ++q) xr[s][q] = on[q] ? ld_x<3>(xp[q] + s * 64) : zero;
    }
#pragma unroll
  for (int s = 0; s < G; ++s) {
    const uint4 wv = wr[s % D];
    uint4 xv[H];
#pragma unroll
    for (int q = 0; q < H; ++q) xv[q] = xr[s % D][q];
    if (s + D < G) {
      wr[s % D] = ldw<3>(wp + (s + D) * 32);
#pragma unroll
      for (int q = 0; q < H; ++q) xr[s % D][q] = on[q] ? ld_x<3>(xp[q] + (s + D) * 64) : zero;
    }
#pragma unroll
    for (int q = 0; q < H; ++q) {
      mma_full(dh[q], xv[q].x, xv[q].z, xv[q].y, xv[q].w, wv.x, wv.y);
      mma_full(dl[q], xv[q].x, xv[q].z, xv[q].y, xv[q].w, wv.z, wv.w);
    }
  }
  // Lane (g, c) holds chunk c's partial for token t + 4q in (d0, d1) when c == g / 4 and in (d2, d3)
  // when c == g / 4 + 2; lanes 4t, 4t + 2, 4t + 17, 4t + 19 hold the four chunks of token t.
  static_assert(WK == 4 || WK == 8 || WK == 16 || WK == 32, "WK must be 4, 8, 16 or 32");
  __shared__ float2 red[RP * 8][WK + 1];
#pragma unroll
  for (int q = 0; q < H; ++q) {
    float v0 = 0.f, v1 = 0.f;
    if (c == hh) {
      v0 = dh[q][0] + dl[q][0];
      v1 = dh[q][1] + dl[q][1];
    } else if (c == hh + 2) {
      v0 = dh[q][2] + dl[q][2];
      v1 = dh[q][3] + dl[q][3];
    }
    v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
    v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
    v0 += __shfl_xor_sync(0xffffffffu, v0, 17);
    v1 += __shfl_xor_sync(0xffffffffu, v1, 17);
    if (lane < 16 && c == 0) red[r * 8 + t + 4 * q][kq] = make_float2(v0, v1);
  }
  __syncthreads();
  // WK consecutive threads sum one (row pair, token) slot, as in tiny_bf16; whole warps past the
  // RP * 8 slots skip.
  const int o = threadIdx.x / WK, qq = threadIdx.x % WK;
  if (o < RP * 8) {
    float2 s = red[o][qq];
#pragma unroll
    for (int off = WK / 2; off > 0; off >>= 1) {
      s.x += __shfl_xor_sync(0xffffffffu, s.x, off);
      s.y += __shfl_xor_sync(0xffffffffu, s.y, off);
    }
    const int tt = o & 7;
    if (qq == 0 && tt < m) *reinterpret_cast<float2*>(out + (size_t)tt * ldo + (blockIdx.x * RP + (o >> 3)) * 2) = s;
  }
}

void check_io(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out, int K) {
  TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 8 && x.size(1) == K && x.stride(1) == 1 &&
              x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "tiny: bad x");
  TORCH_CHECK(w.size(1) == K && w.stride(1) == 1 && w.stride(0) == K && w.size(0) >= out.size(1) &&
              reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "tiny: bad w");
  TORCH_CHECK(out.size(0) == x.size(0) && out.stride(1) == 1 && out.stride(0) % 2 == 0, "tiny: bad out");
}

template <int K, int WR, int WK, int D, int DX, int LP, int MINB, int PACK, int ROT>
void launch_bf16(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) {
  static_assert(K % (WK * 32) == 0, "K must split into whole 32-k steps per warp");
  check_io(x, w, out, K);
  const int n = out.size(1);
  TORCH_CHECK(n % (8 * WR) == 0 && (!PACK || w.size(0) == n), "tiny_bf16: N must be a multiple of 8*WR");
  tiny_bf16_kernel<K, WR, WK, D, DX, LP, MINB, PACK, ROT>
      <<<n / (8 * WR), WR * WK * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<const bf16*>(w.data_ptr()),
          reinterpret_cast<bf16*>(out.data_ptr()), x.size(0), x.stride(0), out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K, int WR, int WK, int D, int DX, int LP, int MINB, int ROT>
void launch_l12(const at::Tensor& x, const at::Tensor& wb, const at::Tensor& wn, const at::Tensor& esc,
                int64_t base4, const at::Tensor& out) {
  static_assert(K % (WK * 128) == 0, "K must split into whole 64-k step pairs per warp");
  static_assert(K < 0xffff, "escape entries hold k in 16 bits, and k 0xffff marks an unused slot");
  TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 8 && x.size(1) == K && x.stride(1) == 1 &&
              x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "tiny_l12: bad x");
  TORCH_CHECK(out.size(0) == x.size(0) && out.stride(1) == 1 && out.stride(0) % 2 == 0, "tiny_l12: bad out");
  const int n = out.size(1);
  TORCH_CHECK(n % (8 * WR) == 0 && wb.is_contiguous() && wb.numel() == (int64_t)n * K && wn.is_contiguous() &&
                  wn.numel() == (int64_t)n * K / 2 && reinterpret_cast<uintptr_t>(wb.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(wn.data_ptr()) % 16 == 0,
              "tiny_l12: bad planes");
  TORCH_CHECK(esc.scalar_type() == at::kInt && esc.is_contiguous() && esc.dim() == 3 && esc.size(0) == n / 8 &&
                  esc.size(2) == 2,
              "tiny_l12: bad escapes");
  tiny_l12_kernel<K, WR, WK, D, DX, LP, MINB, ROT><<<n / (8 * WR), WR * WK * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<const uint4*>(wb.data_ptr()),
      reinterpret_cast<const uint4*>(wn.data_ptr()), reinterpret_cast<const uint2*>(esc.data_ptr()),
      (int)esc.size(1), (uint32_t)base4, reinterpret_cast<bf16*>(out.data_ptr()), x.size(0), x.stride(0),
      out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K, int R, int WK, int MAXM, int LP, int MINB>
void launch_f32(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) {
  static_assert(K % (WK * 128) == 0, "K must split into whole 128-k steps per warp");
  check_io(x, w, out, K);
  const int n = out.size(1);
  TORCH_CHECK(n % R == 0 && x.size(0) <= MAXM, "tiny_f32: N must be a multiple of R and m <= MAXM");
  tiny_f32_kernel<K, R, WK, MAXM, LP, MINB><<<n / R, WK * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(x.data_ptr()), w.data_ptr<float>(), out.data_ptr<float>(), x.size(0),
      x.stride(0), out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K, int RP, int WK, int MAXM, int D, int MINB>
void launch_hilo(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) {
  static_assert(K % (WK * 64) == 0, "K must split into whole 64-k groups per warp");
  TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= MAXM && x.size(1) == K && x.stride(1) == 1 &&
              x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "tiny_hilo: bad x");
  const int n = out.size(1);
  TORCH_CHECK(w.is_contiguous() && w.numel() == (int64_t)n * K * 2 && n % (2 * RP) == 0 &&
              reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "tiny_hilo: bad w");
  TORCH_CHECK(out.size(0) == x.size(0) && out.stride(1) == 1 && out.stride(0) % 2 == 0 &&
              reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0, "tiny_hilo: bad out");
  tiny_hilo_kernel<K, RP, WK, MAXM, D, MINB><<<n / (2 * RP), RP * WK * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<const uint4*>(w.data_ptr()),
      out.data_ptr<float>(), x.size(0), x.stride(0), out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace
"""


# family: (launcher, the weight parameters between x and out, the arguments they pass on)
TINY_FAMILIES = {
    "tiny_bf16": ("launch_bf16", "at::Tensor w", "w"),
    "tiny_l12": ("launch_l12", "at::Tensor wb, at::Tensor wn, at::Tensor esc, int64_t base4", "wb, wn, esc, base4"),
    "tiny_f32": ("launch_f32", "at::Tensor w", "w"),
    "tiny_hilo": ("launch_hilo", "at::Tensor w", "w"),
}


def _tiny_dispatch(keys):
    """The plan-index switch for each kernel family; a key is its launch template's arguments."""
    def switch(fn, launcher, params, args, fkeys):
        cases = "".join(f"    case {i}: {launcher}<{', '.join(map(str, k))}>(x, {args}, out); return;\n"
                        for i, k in enumerate(fkeys))
        return (f"void {fn}(at::Tensor x, {params}, at::Tensor out, int64_t plan) {{\n"
                f"  switch (plan) {{\n{cases}  }}\n  TORCH_CHECK(false, \"{fn}: unknown plan\");\n}}\n")
    return "".join(switch(fn, *spec, keys.get(fn, [])) for fn, spec in TINY_FAMILIES.items())


def _build_ext(keys, name="okc_bf16_l12"):
    """One extension: the cuBLASLt host code plus the whole-row kernels for the given template keys
    ({family: [launch template arguments]})."""
    from torch.utils.cpp_extension import load_inline
    return load_inline(name, _LT_CPP + _TINY_DECL, cuda_sources=_TINY_CU + _tiny_dispatch(keys),
                       functions=["lt_version", "lt_accepts", "lt_matmul"] + list(TINY_FAMILIES), with_cuda=True,
                       extra_cuda_cflags=["-O3"], extra_ldflags=["-lcublasLt"])


# Whole-row plans up to TINY_MAX_M tokens by (layer, n, token bucket): bucket 1 is m == 1, bucket
# 8 is 2-8 tokens. BF16 layers: (WR, WK, D, DX, LP, MINB, PACK, ROT), PACK 2 the 12-bit tiny_l12 (D
# counts its 128-k step pairs, DX its 64-k steps); router: (R, WK, LP, MINB) for FP32 FMAs, or
# (RP, WK, D, MINB, 1) for hi + lo MMAs. The l12 plans keep tiny_bf16's CTA shapes and about its
# per-lane bytes in flight (16 B per 32 k there, 48 B per 128 k here). The 8 MB unpooler slice
# stays on tiny_bf16: its l12 runs were slower on the judge (m=1 3.86 / 4.23 us against 3.62, m=8
# 4.38 / 4.40 against 3.70; checks 33d8b276, 1b7a6d9e).
TINY_MAX_M = 8
_TINY_PLANS = {
    ("qkv_gate", 2304, 1): (1, 8, 8, 2, 3, 1, 2, 0),
    ("qkv_gate", 2304, 8): (1, 8, 8, 2, 3, 1, 2, 0),
    ("pooler", 4096, 1): (2, 4, 6, 2, 3, 1, 2, 1),
    ("pooler", 4096, 8): (2, 4, 6, 2, 3, 1, 2, 1),
    ("unpooler", 1024, 1): (2, 16, 4, 4, 3, 1, 1, 1),
    ("unpooler", 1024, 8): (2, 16, 8, 8, 3, 1, 1, 0),
    ("o", 8192, 1): (1, 8, 1, 2, 1, 1, 2, 0),
    ("o", 8192, 8): (1, 8, 1, 2, 1, 1, 2, 0),
    ("router", 256, 1): (2, 8, 1, 1),
    # router 2-8: rtail with J = 1 (_RTAIL8_PLAN), see below
}

# tiny_bf16 plans (the BF16 submission 1d27cf9b's) that replace a layer's l12 plans when some row
# block of its W holds more than L12_MAX_ESC escapes (W with exact zeros or a wide exponent spread):
# tiny_l12 walks every escape slot of its row block. The reference weights' caps are 4-23.
L12_MAX_ESC = 64
_TINY_BF16_PLANS = {
    ("qkv_gate", 2304, 1): (1, 8, 32, 4, 3, 1, 1, 0),
    ("qkv_gate", 2304, 8): (1, 8, 32, 4, 3, 1, 1, 0),
    ("pooler", 4096, 1): (2, 4, 16, 4, 3, 1, 1, 1),
    ("pooler", 4096, 8): (2, 4, 16, 4, 3, 1, 1, 1),
    ("o", 8192, 1): (1, 8, 4, 4, 1, 1, 1, 0),
    ("o", 8192, 8): (1, 8, 4, 4, 1, 1, 1, 0),
}


def _tiny_key(layer, k, bucket, plan):
    """(extension function, launch template arguments) for one whole-row plan."""
    if layer == "router" and len(plan) == 5:
        rp, wk, d, minb, _ = plan
        return "tiny_hilo", (k, rp, wk, bucket, d, minb)
    if layer == "router":
        r, wk, lp, minb = plan
        return "tiny_f32", (k, r, wk, bucket, lp, minb)
    if plan[6] == 2:
        return "tiny_l12", (k,) + tuple(plan[:6]) + (plan[7],)
    return "tiny_bf16", (k,) + tuple(plan)


def _tiny_pack(w, n):
    """Lossless step-major repack of W[:n] for PACK plans: [n/8][K/32][lane = 4*row + k/8 % 4][8],
    viewed as [n, K]. Element (row, k) moves; no value changes."""
    k = w.shape[1]
    return w[:n].reshape(n // 8, 8, k // 32, 4, 8).permute(0, 2, 1, 3, 4).contiguous().view(n, k)


def _l12_pack(w, n):
    """Lossless 12-bit form of W[:n] for tiny_l12: (low bytes, code words, escape table, base4).

    The window is the 8 consecutive values b7..b7+7 of BF16 bits 8-14 (exponent bits 1-7) that hold
    the most weights. A weight outside it (about 1e-4 of the randn weights) is an escape: its slot
    encodes v' (bits b7 << 8: sign 0, d 0, low byte 0) and the escape table [n/8][cap][2] keeps
    {row % 8 << 16 | k, bits(v') << 16 | bits(w)} in its row block's first slots, cap the most any
    row block has, the rest {0xffff, 0}. Raises unless the kernel's decode steps rebuild W[:n] bit
    for bit."""
    k = w.shape[1]
    assert k < 0xFFFF, "l12: escape entries hold k in 16 bits, and k 0xffff marks an unused slot"
    u = w[:n].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (u >> 8) & 0x7F
    b7 = int(torch.bincount(hi7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    d = hi7 - b7
    inw = (d >= 0) & (d <= 7)
    zero = torch.zeros_like(u)
    lo, s, d = torch.where(inw, u & 0xFF, zero), torch.where(inw, u >> 15, zero), torch.where(inw, d, zero)

    def lanes(t):  # [n, k] -> [n/8][k/64][g][c][16]: lane 4g + c of a row block holds row g, k 16c + 0..15
        return t.reshape(n // 8, 8, k // 64, 4, 16).permute(0, 2, 1, 3, 4)
    wb = lanes(lo).to(torch.uint8).contiguous().view(-1)
    s = lanes(s).reshape(n // 8, k // 64, 8, 4, 2, 2, 4)  # [..., code word q, half h, byte j]: weight 8q + 4h + j
    d = lanes(d).reshape(n // 8, k // 64, 8, 4, 2, 2, 4)
    code = s[..., 0, :] << 7 | d[..., 1, :] << 4 | s[..., 1, :].roll(1, -1) << 3 | d[..., 0, :]
    # [rb][step 2p + t][g][c][q][byte] -> [rb][p][g][c][t][q][byte]: one uint4 per lane and step pair
    code = code.reshape(n // 8, k // 128, 2, 8, 4, 2, 4).permute(0, 1, 3, 4, 2, 5, 6)
    wn = code.to(torch.uint8).contiguous().view(-1)
    # the escapes' flat indices in row-major order (a stable sort keeps it), so grouped by row block
    flat = torch.argsort((~inw).flatten().to(torch.int8), descending=True, stable=True)[: int((~inw).sum())]
    rows, cols = flat // k, flat % k
    counts = torch.bincount(rows // 8, minlength=n // 8)
    cap = int(counts.max()) if rows.numel() else 0
    esc = torch.tensor([0xFFFF, 0], dtype=torch.int32, device=w.device).repeat(n // 8, cap, 1)
    slot = torch.arange(rows.numel(), device=w.device) - (counts.cumsum(0) - counts)[rows // 8]
    esc[rows // 8, slot] = torch.stack([(rows % 8) << 16 | cols, b7 << 24 | u[rows, cols].long()], 1).to(torch.int32)
    base4 = b7 * 0x01010101
    if not torch.equal(_l12_unpack(wb, wn, esc, base4, n, k), u):
        raise RuntimeError("l12: the packed weights do not rebuild W bit for bit")
    return wb, wn, esc, base4


def _l12_unpack(wb, wn, esc, base4, n, k):
    """The BF16 bits of W[:n] (int32 [n, k]) rebuilt from _l12_pack's planes by dec8's integer steps and
    byte pairing, then the escapes; raises if an escaped slot does not decode to its v'."""
    lo = wb.view(n // 8, k // 128, 2, 32, 2, 2, 4).to(torch.int64)  # [rb][p][t][lane][q][half h][byte j]
    cw = wn.view(n // 8, k // 128, 32, 2, 2, 4).permute(0, 1, 3, 2, 4, 5).to(torch.int64)  # [rb][p][t][lane][q][j]
    word = cw[..., 0] | cw[..., 1] << 8 | cw[..., 2] << 16 | cw[..., 3] << 24
    ha = (word & 0x87878787) + base4
    hb = ((word >> 4 | word << 28) & 0x87878787) + base4
    sh = torch.arange(0, 32, 8, device=wb.device)
    hi = torch.stack([ha[..., None] >> sh & 0xFF, hb[..., None] >> sh & 0xFF], -2)
    u = (hi << 8 | lo).reshape(n // 8, k // 64, 8, 4, 16).permute(0, 2, 1, 3, 4).reshape(n, k)
    e = esc.view(-1, 2).to(torch.int64)
    used = e[:, 0] != 0xFFFF
    rb = torch.arange(n // 8, device=wb.device).repeat_interleave(esc.shape[1])[used]
    e = e[used]
    rows, cols = rb * 8 + (e[:, 0] >> 16), e[:, 0] & 0xFFFF
    if not torch.equal(u[rows, cols], e[:, 1] >> 16):
        raise RuntimeError("l12: an escaped slot does not decode to its v'")
    u[rows, cols] = e[:, 1] & 0xFFFF
    return u.to(torch.int32)


# 9-32 tokens, BF16 layers: swap-AB wgmma over a shared-memory ring.
#   W       prepare() repacks W[:n] losslessly into units of 64 rows x 64 k, each one contiguous
#           8 KB chunk, row block major then k step, the 16-byte group g of row r stored at group
#           g ^ (r % 8): the 128-byte swizzle wgmma reads. A CTA's units are one contiguous run,
#           read by 1D cp.async.bulk, KU units (one stage) per copy.
#   x       a 2D tensor map over the call's x, box [MT tokens, 64 k], 128-byte swizzle; tokens
#           past m are zero-filled.
#   grid    (n / 64 row blocks, S splits); split s takes whole stages: the k steps
#           [KU (s KS / KU / S), KU ((s + 1) KS / KU / S)).
#   CTA     warps 0-3 are one consumer warpgroup, warp 4 the producer (one lane issues every
#           copy). Per stage the warpgroup issues 4 KU wgmma m64nMTk16 (A = weight unit, B = x
#           box, both K-major in shared memory) into two alternating accumulator sets, and frees
#           the stage once wgmma.wait_group 1 shows its MMAs done.
#   reduce  S > 1: the S splits of a row block are one cluster (1, S, 1), rank = split. Ranks
#           1..S-1 st.async their FP32 partials into rank 0's shared memory, which counts the
#           bytes on an mbarrier; rank 0 waits for them, sums in rank order (deterministic) and
#           stores BF16. No global scratch, counters or atomics.
#   L12     the same kernel over the 12-bit form (_sab12_pack): a unit is 6 KB, thread t's 32
#           weights of it (its wgmma A fragments for the unit's four k16 steps) in three 16 B
#           pieces at 16t of its three 2 KB planes (low bytes of k16 steps 0-1, of 2-3, code
#           words). Two consumer warpgroups (KU = 2) each take one unit of every stage: a thread
#           rebuilds its fragments with dec8 into one of two register buffers (stages alternate)
#           and its warpgroup issues wgmma with A from registers, one accumulator set per k16
#           step. Escapes (a 16-row group's in-split weights outside the window, at most 32,
#           else prepare() keeps the BF16 path) sit in esc[16-row group][split][cap]: when a unit
#           holds an escape's k, the owning lanes read x from its x box and add -x v' and x w into
#           two FP32 correction sets. At the end warpgroup 1 hands its sums to warpgroup 0 through
#           shared memory, which adds the MMA sums, then the -x v' sets, then the x w sets.
# rtail (the router at 2-16 tokens, below) shares this extension's cluster helpers.
_SAB_DECL = r"""
void sab_bf16(at::Tensor x, at::Tensor wp, at::Tensor out, int64_t plan, int64_t splits);
void sab12_bf16(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan,
                int64_t splits);
void rtail(at::Tensor x, at::Tensor w, at::Tensor out);
void rtail8(at::Tensor x, at::Tensor w, at::Tensor out);
void mw12_bf16(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan,
               int64_t splits);
void cps12_bf16(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan);
void gv12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan);
"""
_SAB_CU = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
typedef __nv_bfloat16 bf16;
""" + _L12_DEC + r"""
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
// The same with acquire at cluster scope: the bytes it counts came from other CTAs' st.async.
__device__ __forceinline__ void mbar_wait_cluster(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 "selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
// SR_RELAXED_CLUSTER (gv only): the same wait without try_wait's cluster-scope acquire, which ptxas lowers to a
// CCTL.IVALL of the SM's whole L1 after the completing try_wait (verify4-muse_bf16_proj.md). The bytes it counts
// arrive by st.async, whose complete_tx releases at cluster scope; the fence after the loop acquires them for this
// thread's later shared-memory reads (PTX ISA 9.4, membar/fence: "Acquire local shared memory via generic proxy").
// .relaxed on try_wait and fence.acquire.sync_restrict need PTX ISA 8.6 (CUDA 12.7) and sm_90.
#if SR_RELAXED_CLUSTER && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1207)
#error "SR_RELAXED_CLUSTER needs PTX ISA 8.6 (CUDA 12.7+): mbarrier.try_wait.relaxed, fence.acquire.sync_restrict"
#endif
__device__ __forceinline__ void mbar_wait_cluster_relaxed(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [%1], %2;\n"
                 "selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
  asm volatile("fence.acquire.sync_restrict::shared::cluster.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
// Shared-memory matrix descriptor, K-major with 128-byte swizzle: start address >> 4, leading
// offset unused, stride 1024 B between 8-row groups, layout type 1.
__device__ __forceinline__ uint64_t gmma_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int F>
__device__ __forceinline__ void reg_fence(float (&d)[F]) {
#pragma unroll
  for (int i = 0; i < F; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
// d[64 weight rows x MT tokens] += A[64 x 16] * B[16 x MT], both operands from shared memory.
template <int MT>
__device__ __forceinline__ void wgmma(float (&d)[MT / 2], uint64_t a, uint64_t b) {
  if constexpr (MT == 16) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "l"(a), "l"(b), "r"(1));
  } else {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
                   "+f"(d[15])
                 : "l"(a), "l"(b), "r"(1));
  }
}
// The same with A from registers: a = this thread's fragment of A (rows 16 warp + lane / 4 (+ 8 for a[1],
// a[3]), k 2 (lane % 4) + 0..1 (+ 8 for a[2], a[3])), B from shared memory.
template <int MT>
__device__ __forceinline__ void wgmma_rs(float (&d)[MT / 2], const uint32_t* a, uint64_t b) {
  if constexpr (MT == 16) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
  } else {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, "
                 "p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
                   "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
  }
}

// A stage holds KU consecutive k steps: KU W units (one bulk copy; a row block's units are
// contiguous) then KU x boxes. L12 units are 6 KB (three 2 KB planes), every x box stays 1024-aligned.
// BF16: warps 0-3 consume, warp 4 (PW) produces. L12: warps 0-3 and 4-7 are two consumer warpgroups,
// warpgroup u taking unit u of every stage, warp 8 produces; warpgroup 1 hands its sums to warpgroup 0
// through XCH bytes after the split slots.
template <int MT, int STAGES, int KU, int L12>
struct Sab {
  static constexpr int WB = L12 ? 6144 : 64 * 128, XB = MT * 128, SB = KU * (WB + XB);  // W unit (64 rows x 64 k), x box
  static constexpr int FR = MT / 2;          // FP32 accumulators per thread
  static constexpr int SLOT = FR * 128 * 4;  // one split's FP32 partial of a row block, bytes
  static constexpr int SMEM = STAGES * SB + 1024;
  static constexpr int PW = L12 ? 8 : 4, THREADS = 32 * PW + 32;
  static constexpr int XCH = L12 ? 3 * SLOT : 0;  // warpgroup 1's sums, -x v' and x w sets
  static_assert(SB % 1024 == 0 && WB % 1024 == 0 && (MT == 16 || MT == 32) && (KU == 1 || KU == 2) && (!L12 || KU == 2),
                "sab: bad tile");
};

__device__ __forceinline__ uint32_t mapa(uint32_t local, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(local), "r"(rank));
  return r;
}
// 16 bytes into another CTA's shared memory; their arrival completes 16 bytes of that CTA's mbarrier.
__device__ __forceinline__ void st_async_v4(uint32_t remote, uint32_t remote_bar, float a, float b, float c, float d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(remote), "f"(a), "f"(b), "f"(c), "f"(d), "r"(remote_bar) : "memory");
}

template <int MT, int STAGES, int KU, int L12>
__global__ void __launch_bounds__(Sab<MT, STAGES, KU, L12>::THREADS, 1)
sab_kernel(const __grid_constant__ CUtensorMap xm, const unsigned char* __restrict__ wp, int M, int KS,
           bf16* __restrict__ out, int ldo, const uint2* __restrict__ esc, int cap, uint32_t base4) {
  using P = Sab<MT, STAGES, KU, L12>;
  constexpr int WB = P::WB, XB = P::XB, SB = P::SB, FR = P::FR, PW = P::PW;
  extern __shared__ unsigned char sm_raw[];
  __shared__ __align__(8) uint64_t bars[2 * STAGES];
  __shared__ __align__(8) uint64_t red_bar;
  const uint32_t sb = (smem_u32(sm_raw) + 1023u) & ~1023u;
  const uint32_t full0 = smem_u32(&bars[0]), empty0 = smem_u32(&bars[STAGES]);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, split = blockIdx.y, S = gridDim.y;
  // split s takes the k steps [KU (s KS / KU / S), KU ((s + 1) KS / KU / S)): whole stages only
  const int k0 = KU * (split * (KS / KU) / S), nk = KU * ((split + 1) * (KS / KU) / S) - k0;
  const int ns = nk / KU;  // stages
  if (tid == PW * 32) asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xm)) : "memory");
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, PW);  // every consumer warp frees the stage
    }
    if (S > 1 && split == 0) {
      mbar_init(smem_u32(&red_bar), 1);
      mbar_expect_tx(smem_u32(&red_bar), (S - 1) * P::SLOT);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  float acc[2][FR];
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int e = 0; e < FR; ++e) acc[c][e] = 0.f;
  if (warp == PW) {
    if (lane == 0) {
      const unsigned char* src = wp + ((size_t)rb * KS + k0) * WB;
      for (int i = 0; i < ns; ++i) {
        const int s = i % STAGES;
        if (i >= STAGES) mbar_wait(empty0 + 8 * s, ((i / STAGES) - 1) & 1);
        mbar_expect_tx(full0 + 8 * s, SB);
        bulk_load(sb + s * SB, src + (size_t)i * KU * WB, KU * WB, full0 + 8 * s);
#pragma unroll
        for (int u = 0; u < KU; ++u)
          tma_load_2d(sb + s * SB + KU * WB + u * XB, &xm, full0 + 8 * s, (k0 + KU * i + u) * 64, 0);
      }
    }
    __syncwarp();
  } else if constexpr (L12 != 0) {
    // Warpgroup wg (warps 4 wg .. 4 wg + 3) takes unit wg of every stage; with one consumer warpgroup the
    // decode -> wgmma -> wait chain ran 0.26-0.29 us a unit on every shape, slower than the stream (checks
    // eda625b7, 8f9d8355).
    const int wg = warp >> 2, wq = warp & 3, tw = tid & 127;
    const int g = lane >> 2, c = lane & 3;
    // This warp's 16-row group's escapes in this split, slot = lane (prepare() keeps cap <= 32); each
    // warpgroup takes those whose k falls in its unit.
    const uint2 ent = lane < cap ? __ldg(esc + ((size_t)(rb * 4 + wq) * S + split) * cap + lane)
                                 : make_uint2(0xffffu, 0u);
    const int ek = (int)(ent.x & 0xffffu);
    float cv[FR], cw[FR];  // per accumulator: the sum of -x v' and of x w over its escapes
#pragma unroll
    for (int e = 0; e < FR; ++e) cv[e] = cw[e] = 0.f;
    float part[4][FR];  // one accumulator set per k16 step, so a stage's wgmmas do not wait on each other
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
      for (int e = 0; e < FR; ++e) part[a][e] = 0.f;
    uint32_t ab0[4][4], ab1[4][4];  // A fragments, stages alternate (wait_group 1 frees the older)
    auto stage = [&](int i, uint32_t (&ab)[4][4]) {
      const int s = i % STAGES;
      mbar_wait(full0 + 8 * s, (i / STAGES) & 1);
      const unsigned char* st = sm_raw + (sb + s * SB - smem_u32(sm_raw));
      const unsigned char* un = st + wg * WB;
      const uint4 la = *reinterpret_cast<const uint4*>(un + 16 * tw);
      const uint4 lb = *reinterpret_cast<const uint4*>(un + 2048 + 16 * tw);
      const uint4 cq = *reinterpret_cast<const uint4*>(un + 4096 + 16 * tw);
      dec8(la.x, la.y, cq.x, base4, ab[0]);
      dec8(la.z, la.w, cq.y, base4, ab[1]);
      dec8(lb.x, lb.y, cq.z, base4, ab[2]);
      dec8(lb.z, lb.w, cq.w, base4, ab[3]);
#pragma unroll
      for (int a = 0; a < 4; ++a) reg_fence(part[a]);
      wg_fence();
      const uint32_t xb = sb + s * SB + KU * WB + wg * XB;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(part[kk], ab[kk], gmma_desc(xb + kk * 32));
      wg_commit();
      // Escapes whose k this unit holds: x from its x box (128-byte swizzle: 16 B chunk q of token row t
      // sits at chunk q ^ (t % 8); tokens past M are zero).
      const int kst = (k0 + KU * i + wg) * 64;
      unsigned hit = __ballot_sync(0xffffffffu, ek >= kst && ek < kst + 64);
      while (hit) {
        const int src = __ffs(hit) - 1;
        hit &= hit - 1;
        const uint32_t ex = __shfl_sync(0xffffffffu, ent.x, src), ey = __shfl_sync(0xffffffffu, ent.y, src);
        const int er = (int)(ex >> 16), kc = (int)(ex & 0xffffu) - kst;
        if (g == (er & 7)) {
          const unsigned char* xbx = st + KU * WB + wg * XB;
          const float wv = __uint_as_float(ey << 16), vv = __uint_as_float(ey & 0xffff0000u);
          const bool h8 = (er & 8) != 0;  // row g + 8 (accumulators 4j + 2 + e) or row g (4j + e)
#pragma unroll
          for (int j = 0; j < MT / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int tok = 8 * j + 2 * c + e;
              const float xv = __bfloat162float(
                  *reinterpret_cast<const bf16*>(xbx + tok * 128 + ((((kc >> 3) ^ tok) & 7) << 4) + (kc & 7) * 2));
              // x masked to 0 for the other row: an fma with 0 leaves its sum as it is (v' and w are
              // finite; prepare() keeps the BF16 path for a matrix with a non-finite escape).
              const float xl = h8 ? 0.f : xv, xh = h8 ? xv : 0.f;
              cv[4 * j + e] = fmaf(-xl, vv, cv[4 * j + e]);
              cw[4 * j + e] = fmaf(xl, wv, cw[4 * j + e]);
              cv[4 * j + 2 + e] = fmaf(-xh, vv, cv[4 * j + 2 + e]);
              cw[4 * j + 2 + e] = fmaf(xh, wv, cw[4 * j + 2 + e]);
            }
        }
      }
      wg_wait<1>();
      if (i > 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
      }
    };
    // Every path into a stage passes the other buffer's stage first, so ptxas keeps the wgmmas async.
    int i = 0;
    for (; i + 1 < ns; i += 2) {
      stage(i, ab0);
      stage(i + 1, ab1);
    }
    if (i < ns) stage(i, ab0);
    wg_wait<0>();
#pragma unroll
    for (int a = 0; a < 4; ++a) reg_fence(part[a]);
    float sum[FR];
#pragma unroll
    for (int e = 0; e < FR; ++e) sum[e] = (part[0][e] + part[1][e]) + (part[2][e] + part[3][e]);
    // Warpgroup 1's three sets go to warpgroup 0 through shared memory, float4 q of thread tw at q * 128 + tw.
    float4* xch = reinterpret_cast<float4*>(sm_raw + (sb + STAGES * SB + (S - 1) * P::SLOT - smem_u32(sm_raw)));
    if (wg == 1) {
#pragma unroll
      for (int q = 0; q < FR / 4; ++q) {
        xch[q * 128 + tw] = make_float4(sum[4 * q], sum[4 * q + 1], sum[4 * q + 2], sum[4 * q + 3]);
        xch[(FR / 4 + q) * 128 + tw] = make_float4(cv[4 * q], cv[4 * q + 1], cv[4 * q + 2], cv[4 * q + 3]);
        xch[(FR / 2 + q) * 128 + tw] = make_float4(cw[4 * q], cw[4 * q + 1], cw[4 * q + 2], cw[4 * q + 3]);
      }
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (wg == 0) {
      // The MMAs added x v' for every escape slot: take it back first (exact on a probe row, where every
      // other product is zero), then add x w.
#pragma unroll
      for (int q = 0; q < FR / 4; ++q) {
        const float4 s1 = xch[q * 128 + tw], v1 = xch[(FR / 4 + q) * 128 + tw], w1 = xch[(FR / 2 + q) * 128 + tw];
        const float s1a[4] = {s1.x, s1.y, s1.z, s1.w}, v1a[4] = {v1.x, v1.y, v1.z, v1.w},
                    w1a[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int e = 4 * q + r;
          acc[0][e] = ((sum[e] + s1a[r]) + (cv[e] + v1a[r])) + (cw[e] + w1a[r]);
        }
      }
    }
  } else {
    for (int i = 0; i < ns; ++i) {
      const int s = i % STAGES;
      mbar_wait(full0 + 8 * s, (i / STAGES) & 1);
      reg_fence(acc[0]);
      reg_fence(acc[1]);
      wg_fence();
#pragma unroll
      for (int u = 0; u < KU; ++u) {
        const uint32_t wb = sb + s * SB + u * WB, xb = sb + s * SB + KU * WB + u * XB;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma<MT>(acc[kk & 1], gmma_desc(wb + kk * 32), gmma_desc(xb + kk * 32));
      }
      wg_commit();
      wg_wait<1>();
      if (i > 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
      }
    }
    wg_wait<0>();
    reg_fence(acc[0]);
    reg_fence(acc[1]);
#pragma unroll
    for (int e = 0; e < FR; ++e) acc[0][e] += acc[1][e];
  }
  if (S > 1) {
    const uint32_t red = sb + STAGES * SB;  // rank 0's partial slots [S - 1][128 threads][FR]
    if (split != 0) {
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // rank 0 has started and armed red_bar
      if (warp < 4) {
        const uint32_t rbar = mapa(smem_u32(&red_bar), 0);
#pragma unroll
        for (int q = 0; q < FR / 4; ++q)
          st_async_v4(mapa(red + (split - 1) * P::SLOT + (q * 128 + tid) * 16, 0), rbar, acc[0][4 * q],
                      acc[0][4 * q + 1], acc[0][4 * q + 2], acc[0][4 * q + 3]);
      }
      return;
    }
    if (warp < 4) {
      mbar_wait(smem_u32(&red_bar), 0);
      const unsigned char* slots = sm_raw + (red - smem_u32(sm_raw));
      for (int sp = 1; sp < S; ++sp)
#pragma unroll
        for (int q = 0; q < FR / 4; ++q) {
          const float4 v = reinterpret_cast<const float4*>(slots + (sp - 1) * P::SLOT)[q * 128 + tid];
          acc[0][4 * q] += v.x;
          acc[0][4 * q + 1] += v.y;
          acc[0][4 * q + 2] += v.z;
          acc[0][4 * q + 3] += v.w;
        }
    }
  }
  if (warp < 4) {
    // Fragment (j, h, e): weight row 16 warp + lane / 4 + 8 h, token 8 j + 2 (lane % 4) + e.
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int j = 0; j < MT / 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tok = 8 * j + 2 * t + e;
          if (tok < M)
            out[(size_t)tok * ldo + rb * 64 + warp * 16 + g + 8 * h] = __float2bfloat16_rn(acc[0][4 * j + 2 * h + e]);
        }
  }
}

PFN_cuTensorMapEncodeTiled_v12000 tensor_map_encoder() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) ==
                    cudaSuccess && q == cudaDriverEntryPointSuccess && p != nullptr,
                "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

template <int MT, int STAGES, int KU, int L12>
void launch_sab(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& out, int splits, const uint2* esc,
                int cap, int64_t base4) {
  using P = Sab<MT, STAGES, KU, L12>;
  const int smem = P::SMEM + (splits - 1) * P::SLOT + P::XCH;
  TORCH_CHECK(splits >= 1 && splits <= 8 && smem <= 227 * 1024 - 2 * STAGES * 8 - 64, "sab: bad split/smem");
  static int configured = 0;
  if (smem > configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(sab_kernel<MT, STAGES, KU, L12>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        smem));
    configured = smem;
  }
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && m <= MT && k % (64 * KU) == 0 && splits <= k / (64 * KU) &&
                  x.stride(1) == 1 && x.stride(0) == k && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "sab: bad x");
  TORCH_CHECK(n % 64 == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * k / 4096 * P::WB &&
                  out.size(0) == m &&
                  out.stride(1) == 1 && out.stride(0) == n && cap >= 0 && cap <= 32,
              "sab: bad w/out");
  CUtensorMap xm;
  cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)k * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)MT};
  cuuint32_t es[2] = {1, 1};
  TORCH_CHECK(tensor_map_encoder()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "sab: cuTensorMapEncodeTiled failed");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64, splits);
  cfg.blockDim = dim3(P::THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = splits;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = splits > 1 ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sab_kernel<MT, STAGES, KU, L12>, xm,
                                    reinterpret_cast<const unsigned char*>(wp.data_ptr()), m, k / 64,
                                    reinterpret_cast<bf16*>(out.data_ptr()), n, esc, cap, (uint32_t)base4));
}

// rtail: the router at 2-16 tokens (rtail8: J 1, S 4 at 2-8; rtail: J 2, S 16 at 9-16), weight rows as the A
// operand of mma.m16n8k16 (16 rows per warp),
// tokens as B (8 per n-tile). prepare() packs SGLang's hi and lo split (_rtail_pack) so that each of a
// warp's KU 64-k steps is eight coalesced 512 B parts: part q (hi) and 4 + q (lo) hold lane (g, c)'s A
// fragment of k16 step q, rows g and g + 8 at k 16c + 4q + 0..3. Lane (g, c)'s 32 B of x (token 8j + g,
// k 16c..16c+15) are its B registers for the four steps: the k order inside a step is permuted
// identically for W and x, so the sum is unchanged. A warp issues every weight and x load before its
// first MMA. Grid 16 row groups x S splits, the S splits of a row group one cluster (rank = split); the
// WK warp sums of a CTA meet in shared memory, then split s st.asyncs quarter r of its sum into rank r
// (r < 4; its own quarter by a plain store, read back by the same thread), and ranks 0-3 each add the S
// quarters they received in split order (deterministic) and store them. No global scratch, counters or atomics.
__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ld_x_nc(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int J, int S, int WK>
__global__ void __launch_bounds__(WK * 32)
rtail_kernel(const uint4* __restrict__ w, const bf16* __restrict__ x, float* __restrict__ out, int m) {
  constexpr int K = 8192, N = 256;
  constexpr int KU = K / 64 / (S * WK);  // 64-k steps per warp
  constexpr int NI = J * 32;              // float4 sums per CTA: 16 rows x 8 J tokens
  constexpr int R = 4, OWN = NI / R;      // receiving ranks, and the float4 each owns
  static_assert(K % (64 * S * WK) == 0 && S >= R && S <= 16 && J >= 1 && J <= 4, "rtail: bad plan");
  __shared__ __align__(16) float4 recv[S * OWN];  // ranks 0-3: [split][OWN]
  __shared__ __align__(16) float4 part[WK * NI];
  __shared__ __align__(8) uint64_t red_bar;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int s = (int)(blockIdx.x % S), grp = (int)(blockIdx.x / S);
  const int gw = (s * 16 + grp) * WK + warp;  // this warp's slot in the pack
  uint4 wv[KU][8], xv[KU][J][2];
#pragma unroll
  for (int k = 0; k < KU; ++k) {
#pragma unroll
    for (int p = 0; p < 8; ++p) wv[k][p] = ld_stream(w + ((size_t)(k * (16 * S * WK) + gw) * 8 + p) * 32 + lane);
#pragma unroll
    for (int j = 0; j < J; ++j) {
      // tokens past m read row m - 1: their sums are never stored
      const bf16* xp = x + (size_t)min(8 * j + (lane >> 2), m - 1) * K + ((s * WK + warp) * KU + k) * 64 + (lane & 3) * 16;
      xv[k][j][0] = ld_x_nc(xp);
      xv[k][j][1] = ld_x_nc(xp + 8);
    }
  }
  if (s < R && tid == 0) {
    mbar_init(smem_u32(&red_bar), 1);
    mbar_expect_tx(smem_u32(&red_bar), (S - 1) * OWN * 16);  // the peers' quarters; the own one is a plain store
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  float acc[2][J][4];  // hi and lo
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[h][j][e] = 0.f;
#pragma unroll
  for (int k = 0; k < KU; ++k)
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const uint32_t b[8] = {xv[k][j][0].x, xv[k][j][0].y, xv[k][j][0].z, xv[k][j][0].w,
                             xv[k][j][1].x, xv[k][j][1].y, xv[k][j][1].z, xv[k][j][1].w};
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4 a = wv[k][q + 4 * h];
          mma16816(acc[h][j], a.x, a.y, a.z, a.w, b[2 * q], b[2 * q + 1]);
        }
    }
  // float4 j 32 + lane of a warp: rows 16 grp + lane / 4 (+ 8 for .z, .w), tokens 8 j + 2 (lane % 4) (+ 1
  // for .y, .w)
#pragma unroll
  for (int j = 0; j < J; ++j)
    part[warp * NI + j * 32 + lane] = make_float4(acc[0][j][0] + acc[1][j][0], acc[0][j][1] + acc[1][j][1],
                                                  acc[0][j][2] + acc[1][j][2], acc[0][j][3] + acc[1][j][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // ranks 0-3 armed red_bar
  if (tid < NI) {
    float4 v = part[tid];
#pragma unroll
    for (int q = 1; q < WK; ++q) {
      const float4 u = part[q * NI + tid];
      v.x += u.x;
      v.y += u.y;
      v.z += u.z;
      v.w += u.w;
    }
    const int dst = tid / OWN, idx = tid % OWN;
    if (dst != s) {
      st_async_v4(mapa(smem_u32(&recv[s * OWN + idx]), dst), mapa(smem_u32(&red_bar), dst), v.x, v.y, v.z, v.w);
    } else {
      // Rank s (< R) keeps its own quarter: st.async must target another CTA, so a plain store, which this same
      // thread reads back after the wait (program order).
      recv[s * OWN + idx] = v;
      mbar_wait_cluster(smem_u32(&red_bar), 0);
      float4 sum = recv[idx];
#pragma unroll
      for (int sp = 1; sp < S; ++sp) {
        const float4 u = recv[sp * OWN + idx];
        sum.x += u.x;
        sum.y += u.y;
        sum.z += u.z;
        sum.w += u.w;
      }
      const int q = s * OWN + idx, ln = q & 31, tok = (q >> 5) * 8 + 2 * (ln & 3), row = grp * 16 + (ln >> 2);
      if (tok < m) {
        out[(size_t)tok * N + row] = sum.x;
        out[(size_t)tok * N + row + 8] = sum.z;
      }
      if (tok + 1 < m) {
        out[(size_t)(tok + 1) * N + row] = sum.y;
        out[(size_t)(tok + 1) * N + row + 8] = sum.w;
      }
    }
  }
}

template <int J, int S, int WK>
void launch_rtail(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) {
  const int m = (int)x.size(0);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && m <= 8 * J && x.size(1) == 8192 && x.stride(1) == 1 &&
                  x.stride(0) == 8192 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "rtail: bad x");
  TORCH_CHECK(w.is_contiguous() && w.numel() == 2 * 256 * 8192 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "rtail: bad w");
  TORCH_CHECK(out.size(0) == m && out.size(1) == 256 && out.is_contiguous() && out.scalar_type() == at::kFloat,
              "rtail: bad out");
  if constexpr (S > 8) {
    static bool nonportable = false;
    if (!nonportable) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(rtail_kernel<J, S, WK>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
      nonportable = true;
    }
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16 * S);
  cfg.blockDim = dim3(WK * 32);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = S;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, rtail_kernel<J, S, WK>, reinterpret_cast<const uint4*>(w.data_ptr()),
                                    reinterpret_cast<const bf16*>(x.data_ptr()),
                                    reinterpret_cast<float*>(out.data_ptr()), m));
}

// gv: 1-32 tokens over the 12-bit form, weight rows as the A operand of mma.m16n8k16 (RT 16-row tiles per
// warp, which share its B registers) and the tokens as B (MT n8 tiles), W read straight into registers.
// prepare() (_gv_pack) cuts W into units of 16 rows x 64 k laid out as A fragments: lane (g, t) holds
// W[16 u + 8 h + g][64 c + 16 t + 4 q + 2 p + e] as value 8 q + 4 p + 2 h + e, i.e. half e of register
// 4 q + 2 p + h of k16 step q, in three 512 B planes per unit (low bytes of values 0-15, of values 16-31,
// then the four dec8 code words), and orders the units for one launch geometry as [k step][warp slot of
// the grid][plane][lane], so each step's loads of all warps form one contiguous run. A CTA holds WP = WR RT
// row tiles and WK K ranges, NP = WP WK warp slots. Grid (n / 16 WP) x S; warp (wr, wk) of CTA (bx, by) owns
// the slots WP wk + RT wr + r (r < RT): row tile bx WP + RT wr + r and the KU 64-k steps from (by WK + wk) KU,
// holding ST steps of weights in registers ahead of the MMAs. A step's x loads issue before (XB 1) or after (XB 0)
// its next weight loads, or a step ahead (XB 2, issued in the step before, ahead of that step's escape branch).
// Lane (g, t)'s B registers are x[token 8 j + g][64 c + 16 t + 0..15] (tokens past m read token m - 1, whose
// outputs are never stored), the same k order as its A values. Out-of-window weights
// decode to sign | b7; esc[slot][32] lists them by step as step << 18 | lane << 13 | register << 8 | half << 7
// | (exponent bits ^ b7), and the owning lane XORs the bits back before the MMAs, so the MMAs see W exactly.
// DEF 1 (CP 0) takes the escapes off the path to a step's MMAs: those MMAs see the placeholder v' = sign | b7 |
// low byte, and after them each entry si << 26 | lane << 21 | value << 16 | bits(w) of the step adds
// x[t][k] (w - v') in FP32 to the accumulators of its row, x[t][k] shuffled from the step's B registers.
// The WK partial sums of a CTA meet in shared memory and add in wk order. With S > 1 the S K splits of a
// row tile set are one cluster (1, S, 1) and rank r reduces and stores slots [r OWN, (r + 1) OWN) of the
// CTA's NI output slots: every warp st.asyncs each partial to its owning rank (its own by a plain store),
// each rank waits on its mbarrier for the (S - 1) WK OWN float4s and adds the S WK partials in (rank, wk)
// order. Deterministic; no global scratch, counter or atomic.
__device__ __forceinline__ uint32_t ld_esc(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// CP > 0: both operands reach the MMAs through a per-warp ring of CP k steps in shared memory, filled by
// cp.async CP - 1 steps ahead, instead of registers: a stage holds the warp's RT weight units (three 512 B
// planes each, lane l's 16 B at 16 l as in the stream) and the step's 8 MT tokens x 64 k of x (128 B per token,
// 16-byte chunk c of token row t at chunk c ^ (t % 8), so a quarter warp's B-fragment reads and its cp.async
// writes hit eight different bank groups). Each warp fills and reads only its own ring.
__device__ __forceinline__ void gv_cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void gv_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void gv_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint4 gv_lds(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}

// E97 LO 1 (DEF 0 plans, KU <= 16): slot r's escapes as lane-own words (_gv_lo_pack). A lane's word holds its own
// <= 2 entries as two 16-bit halves, the earlier k step in bits 31:16, each step << 12 | where << 7 | value with
// where = w << 2 | byte of dec8's sum word t[w] (ha, hb of the four groups) and value != 0 (0xff80: none); the XOR
// into the sum word before the prmt equals the walk's XOR into a[reg] after it. wm bit si: some lane has an entry at
// step si; bit 16 + si: some lane has both there. A slot with a lane past 2 entries keeps _gv_pack's list (word 31 =
// 0xff000000: ovf, wm all ones) and walks it by ballot; only LO 2 compiles that walk, and prepare
// takes LO 2 for a plan only when some slot of its pack keeps a list.
__device__ __forceinline__ void gv_dec_sums(const uint4& u2, uint32_t base4, uint32_t* t) {
  const uint32_t n[4] = {u2.x, u2.y, u2.z, u2.w};
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    t[2 * g] = (n[g] & 0x87878787u) + base4;
    t[2 * g + 1] = (__funnelshift_r(n[g], n[g], 4) & 0x87878787u) + base4;
  }
}
__device__ __forceinline__ void gv_dec_prmt(const uint4& u0, const uint4& u1, const uint32_t* t, uint32_t* a) {
  const uint32_t l[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    a[2 * v] = __byte_perm(l[v], t[v], 0x5140);
    a[2 * v + 1] = __byte_perm(l[v], t[v], 0x7362);
  }
}
__device__ __forceinline__ void gv_own_xor(uint32_t e, bool hit, uint32_t* t) {
  const uint32_t w = (e >> 9) & 7u, flip = hit ? (e & 0x7fu) << ((e >> 4) & 0x18u) : 0u;
#pragma unroll
  for (int q = 0; q < 8; ++q) t[q] ^= w == (uint32_t)q ? flip : 0u;
}
template <int LO>
__device__ __forceinline__ void gv_own_patch(uint32_t& own, uint32_t wm, bool ovf, int si, int lane, uint32_t* t) {
  if (wm >> si & 1u) {
    if (LO == 2 && ovf) {
      unsigned mine = __ballot_sync(0xffffffffu, (own >> 18) == (uint32_t)si);
      while (mine) {
        const int sl = __ffs(mine) - 1;
        mine &= mine - 1;
        const uint32_t e = __shfl_sync(0xffffffffu, own, sl);
        if (lane == (int)((e >> 13) & 31u)) {
          const uint32_t reg = (e >> 8) & 15u, w = 2 * (reg >> 2) + ((reg >> 1) & 1u);
          const uint32_t flip = (e & 0x7fu) << (16 * (reg & 1u) + 8 * ((e >> 7) & 1u));
#pragma unroll
          for (int q = 0; q < 8; ++q)
            if (w == (uint32_t)q) t[q] ^= flip;
        }
      }
    } else {
      if ((own >> 28) == (uint32_t)si) {  // divergent, as the walk's lane test
        gv_own_xor(own >> 16, true, t);
        own = own << 16 | 0xff80u;
      }
      if (wm >> (16 + si) & 1u) {
        const bool hit = (own >> 28) == (uint32_t)si;
        gv_own_xor(own >> 16, hit, t);
        own = hit ? own << 16 | 0xff80u : own;
      }
    }
  }
}

// E100 LO 1 on DEF 1 plans (_gv_def_lo_pack): entry t of quad g (the slot's entries of the lanes 4 g .. 4 g + 3,
// whose rows g and g + 8 of the tile are the ones these lanes accumulate, in list order) sits in word 4 g + t as
// si << 26 | over << 24 | dbl << 23 | lane % 4 << 21 | value << 16 | bits(w), unused -1; dbl: the quad's next entry
// has the same step, over: the quad holds more than 2. Each lane keeps its quad's next two entries (na, nb); wm bit
// si: some entry at step si, bit 16 + si: some quad has two there, bit 31: some quad has more than 2 (its next two
// are refetched by ballot after each step). The entry's quad adds x[t][k] (w - v') as the walk did, x read from
// global for its own tokens 8 j + 2 (lane % 4) + 0 / 1 (the same token clamp as the MMAs).
template <int MT>
__device__ __forceinline__ void gv_def_fix(uint32_t e, int si, const bf16* xw, int m, int ldx, int lane,
                                           uint32_t base4, float (&acc)[MT][4]) {
  const uint32_t v = (e >> 16) & 31u, wb = e & 0xffffu, vb = (wb & 0x80ffu) | ((base4 & 0xffu) << 8);
  const float d = __uint_as_float(wb << 16) - __uint_as_float(vb << 16);
  const float d0 = (v & 2u) ? 0.f : d, d1 = (v & 2u) ? d : 0.f;  // row g or g + 8 of the tile
  const uint32_t kk = (v >> 3) * 4 + ((v >> 2) & 1u) * 2 + (v & 1u);  // k - 16 (lane % 4) of the weight's lane
  const unsigned short* xs = reinterpret_cast<const unsigned short*>(xw) + si * 64 + ((e >> 21) & 3u) * 16 + kk;
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    const int t0 = 8 * j + 2 * (lane & 3);
    const float x0 = __uint_as_float((uint32_t)__ldg(xs + (size_t)min(t0, m - 1) * ldx) << 16);
    const float x1 = __uint_as_float((uint32_t)__ldg(xs + (size_t)min(t0 + 1, m - 1) * ldx) << 16);
    acc[j][0] = fmaf(x0, d0, acc[j][0]);
    acc[j][1] = fmaf(x1, d0, acc[j][1]);
    acc[j][2] = fmaf(x0, d1, acc[j][2]);
    acc[j][3] = fmaf(x1, d1, acc[j][3]);
  }
}
// LO 2: as LO 1, but the x of a quad's next entry is loaded as soon as the entry is known (px), so its correction
// waits on no load; a step past KU - 1 (none) reads step KU - 1, which stays in bounds.
template <int MT, int KU>
__device__ __forceinline__ void gv_def_xload(uint32_t e, const bf16* xw, int m, int ldx, int lane, float (&px)[MT][2]) {
  const uint32_t v = (e >> 16) & 31u, kk = (v >> 3) * 4 + ((v >> 2) & 1u) * 2 + (v & 1u);
  const uint32_t s = min(e >> 26, (uint32_t)(KU - 1));
  const unsigned short* xs = reinterpret_cast<const unsigned short*>(xw) + s * 64 + ((e >> 21) & 3u) * 16 + kk;
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    const int t0 = 8 * j + 2 * (lane & 3);
    px[j][0] = __uint_as_float((uint32_t)__ldg(xs + (size_t)min(t0, m - 1) * ldx) << 16);
    px[j][1] = __uint_as_float((uint32_t)__ldg(xs + (size_t)min(t0 + 1, m - 1) * ldx) << 16);
  }
}
template <int MT>
__device__ __forceinline__ void gv_def_add(uint32_t e, uint32_t base4, const float (&px)[MT][2], float (&acc)[MT][4]) {
  const uint32_t v = (e >> 16) & 31u, wb = e & 0xffffu, vb = (wb & 0x80ffu) | ((base4 & 0xffu) << 8);
  const float d = __uint_as_float(wb << 16) - __uint_as_float(vb << 16);
  const float d0 = (v & 2u) ? 0.f : d, d1 = (v & 2u) ? d : 0.f;
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    acc[j][0] = fmaf(px[j][0], d0, acc[j][0]);
    acc[j][1] = fmaf(px[j][1], d0, acc[j][1]);
    acc[j][2] = fmaf(px[j][0], d1, acc[j][2]);
    acc[j][3] = fmaf(px[j][1], d1, acc[j][3]);
  }
}

template <int K, int MT, int ST, int WR, int WK, int KU, int S, int XB, int MINB, int RT, int CP, int DEF>
struct Gv {
  static constexpr int NW = WR * WK, NT = NW * 32;
  static constexpr int WP = WR * RT, NP = WP * WK;  // the CTA's row tiles and warp slots
  static constexpr int NI = WP * MT * 32;           // its float4 output slots (row tile, token tile j, lane)
  static constexpr int OWN = NI / S;                // the slots each cluster rank reduces and stores
  static constexpr int RED = WK * NI * 16;          // red: S == 1 [wk][slot]; S > 1 [rank * WK + wk][owned slot]
  static constexpr int WSB = RT * 1536, SB = WSB + MT * 1024;  // a CP stage: weights, then x
  // WR1 reductions can use their own retired ring; the compact overlay otherwise needs CTA-wide retirement.
  static constexpr int RING0 = CP > 0 && S == 1 ? 0 : RED;
  static constexpr int RINGS = NW * CP * SB;
  static constexpr int SMEM = RING0 == 0 ? (RED > RINGS ? RED : RINGS) : RED + RINGS;
  static constexpr bool PRIVATE_RED = S == 1 && CP > 0 && WR == 1;
  static constexpr int RSTRIDE = PRIVATE_RED ? CP * SB / 16 : OWN;
  static_assert(!PRIVATE_RED || CP * SB >= NI * 16, "gv: private partials exceed the warp ring");
  static_assert(K == S * WK * KU * 64 && KU % ST == 0 && NI % S == 0 && MT >= 1 && MT <= 4 && S <= 8 &&
                    RT >= 1 && RT <= 2 && (CP == 0 || (CP >= 2 && CP <= 4 && ST == 1)) && (!DEF || (CP == 0 && KU < 32)),
                "gv: bad plan");
};

// FX 1 (an XB 1 plan with CP 0, or with SR_X_FIRST_XB0 an XB 0 plan with CP 0, RT 1-2 and DEF 0, launched when
// m == 8 MT and ldx == K): no token is clamped, and token 8 j + g sits 8 j K elements past token g, so a step's 2 MT
// x loads are one pointer plus immediate offsets instead of MT clamped row addresses rebuilt every step.
template <int K, int MT, int ST, int WR, int WK, int KU, int S, int XB, int MINB, int RT, int CP, int DEF, int LO, int FX>
__global__ void __launch_bounds__(WR * WK * 32, MINB)
gv_kernel(const bf16* __restrict__ x, const uint4* __restrict__ wp, const uint32_t* __restrict__ esc, uint32_t base4,
          bf16* __restrict__ out, int m, int ldx, int ldo) {
  using P = Gv<K, MT, ST, WR, WK, KU, S, XB, MINB, RT, CP, DEF>;
  constexpr int NT = P::NT, WP = P::WP, NP = P::NP, NI = P::NI, OWN = P::OWN;
  // XB 3 / 4: the rolling x of XB 3 on an FX launch (a full token tile set: no clamped rows); without FX, XB 0 / 1.
  constexpr int XBE = XB >= 3 ? (FX ? 3 : XB - 3) : XB;
  extern __shared__ __align__(16) float4 red[];
  __shared__ __align__(8) uint64_t red_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int rank = S > 1 ? (int)blockIdx.y : 0;
  const uint32_t bar = smem_u32(&red_bar);
  if constexpr (S > 1) {
    if (tid == 0) {
      mbar_init(bar, 1);
      mbar_expect_tx(bar, (S - 1) * WK * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  }
  const int gw = ((int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x) * NP + WP * wk + RT * wr;  // slot of r = 0
  const size_t sstr = (size_t)gridDim.x * S * NP * 96;  // uint4s between consecutive k steps
  const uint4* wq = wp + (size_t)gw * 96 + lane;        // slot r's unit at + 96 r
  const int k0 = ((int)blockIdx.y * WK + wk) * KU * 64 + (lane & 3) * 16;
  const bf16* xr[MT];
  const bf16* const xf = x + (size_t)(lane >> 2) * K + k0;  // FX: token g's row, token 8 j + g at + 8 j K
  if constexpr (!FX) {
#pragma unroll
    for (int j = 0; j < MT; ++j) xr[j] = x + (size_t)min(8 * j + (lane >> 2), m - 1) * ldx + k0;
  }
  uint4 w[ST][RT][3];
  if constexpr (CP == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int l = 0; l < 3; ++l) w[s][r][l] = ld_stream(wq + s * sstr + r * 96 + l * 32);
  }
  uint4 xna[MT], xnb[MT];  // XB 2: the next k step's B registers
  if constexpr (CP == 0 && XBE == 2) {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      xna[j] = ld_x_nc(xr[j]);
      xnb[j] = ld_x_nc(xr[j] + 8);
    }
  }
  // XB 3 (RT 1, CP 0, DEF 0): the next k step's B registers, each token tile's pair refilled right after its MMAs.
  static_assert(XB < 3 || (RT == 1 && CP == 0 && !DEF), "gv: XB 3 / 4 take RT 1, CP 0, DEF 0 plans");
  // Token tile j's x at k step si: FX one pointer plus immediates, else its clamped row (xr is set only without FX).
  auto x_at = [&](int si, int j) -> const bf16* {
    if constexpr (FX)
      return xf + si * 64 + j * 8 * K;
    else
      return xr[j] + si * 64;
  };
  uint4 xra[MT], xrb[MT];
  if constexpr (CP == 0 && XBE == 3) {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      xra[j] = ld_x_nc(x_at(0, j));
      xrb[j] = ld_x_nc(x_at(0, j) + 8);
    }
  }
  uint32_t my_e[RT], nxt[RT];  // nxt: slot r's next escape (k step 0x3fff: none)
  int ep[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) my_e[r] = ld_esc(esc + (size_t)(gw + r) * 32 + lane);
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][j][e] = 0.f;
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    nxt[r] = DEF ? 0u : __shfl_sync(0xffffffffu, my_e[r], 0);  // DEF: read after step 0's MMAs
    ep[r] = 0;
  }
  uint32_t wm[RT];  // LO: see gv_own_patch (DEF 0) / gv_def_fix (DEF 1); my_e[r] is the lane's own word
  bool ovf[RT];
  uint32_t na[RT], nb[RT];  // DEF LO: the quad's next two entries
  float px[RT][MT][2];      // DEF LO 2: na's x
  static_assert(!LO || KU <= 16, "gv: LO takes plans with KU <= 16");
  if constexpr (LO && !DEF) {
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const uint32_t e = my_e[r], s0 = e >> 28, s1 = (e >> 12) & 15u;
      const bool v0 = ((e >> 16) & 0x7fu) != 0u, v1 = (e & 0x7fu) != 0u;
      ovf[r] = LO == 2 && __shfl_sync(0xffffffffu, e, 31) == 0xff000000u;
      const uint32_t b = (v0 ? 1u << s0 : 0u) | (v1 ? 1u << s1 : 0u) | (v0 && v1 && s0 == s1 ? 1u << (16 + s0) : 0u);
      const uint32_t m = __reduce_or_sync(0xffffffffu, b);
      wm[r] = ovf[r] ? 0xffffffffu : m;
    }
  }
  // CP > 0: lane l copies the 16 B at 16 l of each weight plane and x chunks q = 32 i + l (token q / 8, 16 bytes
  // q % 8 of the step's 64 k) of a stage. A token t past m (17 <= m < 32 here) copies token t - m: its outputs
  // are never stored, and spreading these rows over distinct tokens keeps their copies off one hot L2 line.
  const uint32_t ring = smem_u32(red) + P::RING0 + warp * CP * P::SB;
  const bf16* const xw = x + ((int)blockIdx.y * WK + wk) * KU * 64;
  auto stage = [&](int sx) {
    if (sx < KU) {
      const uint32_t dst = ring + (sx % (CP > 0 ? CP : 1)) * P::SB;
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int l = 0; l < 3; ++l) gv_cp16(dst + (r * 3 + l) * 512 + lane * 16, wq + sx * sstr + r * 96 + l * 32);
#pragma unroll
      for (int i = 0; i < 2 * MT; ++i) {
        const int q = 32 * i + lane, t = q >> 3, c = q & 7, src = t < m ? t : t - m;
        gv_cp16(dst + P::WSB + (t * 8 + (c ^ (t & 7))) * 16, xw + (size_t)src * ldx + sx * 64 + c * 8);
      }
    }
    gv_commit();
  };
  if constexpr (CP > 0) {
#pragma unroll
    for (int d = 0; d < CP - 1; ++d) stage(d);
  }
  // FX 1 of an XB 0 plan with one row tile per warp (SR_X_FIRST_XB0: qkv_gate at 16 tokens, the pooler at 8): a
  // step's x loads come first, at constant offsets (8 K j, + 8 for xb) from one pointer that advances 64 k a step,
  // and the weight prefetch reads through one pointer that advances a k step of the stream. The generic loop below
  // rebuilt the clamped x and the weight addresses each step (18 and 15 IMAD.WIDE / IADD3 / LEA / VIADDMNMX a step
  // in the base SASS, 2 here; profiles/bf16-7-sassscan.md). The MMAs take the same operands in the same order.
  if constexpr (FX && XBE == 0 && RT == 1) {  // RT 2 (unpooler m32) takes the generic loop with FX addressing
    static_assert(!LO, "gv: LO takes the CP and generic loops");
    static_assert(CP == 0 && RT == 1 && !DEF, "gv: the x-first loop takes CP 0, RT 1, DEF 0 plans");
    const bf16* xc = xf;               // token g, k step 0
    const uint4* wn = wq + ST * sstr;  // slot r = 0, k step ST
#pragma unroll (S > 1 ? 2 : 1)
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        uint4 xa[MT], xb[MT];
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          xa[j] = ld_x_nc(xc + s * 64 + j * 8 * K);
          xb[j] = ld_x_nc(xc + s * 64 + j * 8 * K + 8);
        }
        uint4 u[RT][3];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
          for (int l = 0; l < 3; ++l) u[r][l] = w[s][r][l];
        if (si + ST < KU) {
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int l = 0; l < 3; ++l) w[s][r][l] = ld_stream(wn + s * sstr + r * 96 + l * 32);
        }
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          uint32_t a[16];
          dec8(u[r][0].x, u[r][0].y, u[r][2].x, base4, a);
          dec8(u[r][0].z, u[r][0].w, u[r][2].y, base4, a + 4);
          dec8(u[r][1].x, u[r][1].y, u[r][2].z, base4, a + 8);
          dec8(u[r][1].z, u[r][1].w, u[r][2].w, base4, a + 12);
          while ((nxt[r] >> 18) == (uint32_t)si) {  // warp-uniform: nxt comes from one lane
            if (lane == (int)((nxt[r] >> 13) & 31u)) {
              const uint32_t reg = (nxt[r] >> 8) & 31u, flip = (nxt[r] & 0x7fu) << (8 + 16 * ((nxt[r] >> 7) & 1u));
#pragma unroll
              for (int q = 0; q < 16; ++q)
                if (reg == (uint32_t)q) a[q] ^= flip;
            }
            ++ep[r];
            nxt[r] = ep[r] < 32 ? __shfl_sync(0xffffffffu, my_e[r], ep[r]) : 0xffffffffu;
          }
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            mma16816(acc[r][j], a[0], a[1], a[2], a[3], xa[j].x, xa[j].y);
            mma16816(acc[r][j], a[4], a[5], a[6], a[7], xa[j].z, xa[j].w);
            mma16816(acc[r][j], a[8], a[9], a[10], a[11], xb[j].x, xb[j].y);
            mma16816(acc[r][j], a[12], a[13], a[14], a[15], xb[j].z, xb[j].w);
          }
        }
      }
      xc += ST * 64;
      wn += ST * sstr;
    }
  } else {
#pragma unroll (DEF ? KU : 1)
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if constexpr (CP > 0) {
          gv_wait<CP - 2>();  // this lane's copies of stage si have landed
          __syncwarp();       // ... and every lane's; every lane is also done with step si - 1's stage
          stage(si + CP - 1);
          const uint32_t ws = ring + (si % CP) * P::SB, xs = ws + P::WSB + (lane >> 2) * 128;
          // lane (g, t') reads token 8 j + g, chunks 2 t' and 2 t' + 1 (stored at chunk ^ g)
          const uint32_t ca = ((2 * (lane & 3)) ^ (lane >> 2)) * 16, cb = ((2 * (lane & 3) + 1) ^ (lane >> 2)) * 16;
          uint4 saved_xa[MT], saved_xb[MT];
          if constexpr (RT > 1) {
#pragma unroll
            for (int j = 0; j < MT; ++j) {
              saved_xa[j] = gv_lds(xs + j * 1024 + ca);
              saved_xb[j] = gv_lds(xs + j * 1024 + cb);
            }
          }
#pragma unroll
          for (int r = 0; r < RT; ++r) {
            const uint4 u0 = gv_lds(ws + (r * 3) * 512 + lane * 16), u1 = gv_lds(ws + (r * 3 + 1) * 512 + lane * 16),
                        u2 = gv_lds(ws + (r * 3 + 2) * 512 + lane * 16);
            uint32_t a[16];
            if constexpr (LO) {
              uint32_t t[8];
              gv_dec_sums(u2, base4, t);
              gv_own_patch<LO>(my_e[r], wm[r], ovf[r], si, lane, t);
              gv_dec_prmt(u0, u1, t, a);
            } else {
            dec8(u0.x, u0.y, u2.x, base4, a);
            dec8(u0.z, u0.w, u2.y, base4, a + 4);
            dec8(u1.x, u1.y, u2.z, base4, a + 8);
            dec8(u1.z, u1.w, u2.w, base4, a + 12);
            while ((nxt[r] >> 18) == (uint32_t)si) {  // warp-uniform: nxt comes from one lane
              if (lane == (int)((nxt[r] >> 13) & 31u)) {
                const uint32_t reg = (nxt[r] >> 8) & 31u, flip = (nxt[r] & 0x7fu) << (8 + 16 * ((nxt[r] >> 7) & 1u));
#pragma unroll
                for (int q = 0; q < 16; ++q)
                  if (reg == (uint32_t)q) a[q] ^= flip;
              }
              ++ep[r];
              nxt[r] = ep[r] < 32 ? __shfl_sync(0xffffffffu, my_e[r], ep[r]) : 0xffffffffu;
            }
            }
#pragma unroll
            for (int j = 0; j < MT; ++j) {
              uint4 xa, xb;
              if constexpr (RT > 1) {
                xa = saved_xa[j];
                xb = saved_xb[j];
              } else {
                xa = gv_lds(xs + j * 1024 + ca);
                xb = gv_lds(xs + j * 1024 + cb);
              }
              mma16816(acc[r][j], a[0], a[1], a[2], a[3], xa.x, xa.y);
              mma16816(acc[r][j], a[4], a[5], a[6], a[7], xa.z, xa.w);
              mma16816(acc[r][j], a[8], a[9], a[10], a[11], xb.x, xb.y);
              mma16816(acc[r][j], a[12], a[13], a[14], a[15], xb.z, xb.w);
            }
          }
          continue;
        }
        uint4 u[RT][3];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
          for (int l = 0; l < 3; ++l) u[r][l] = w[s][r][l];
        uint4 xa[MT], xb[MT];  // step si's B registers
        auto load_x = [&]() {
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            if constexpr (FX) {
              xa[j] = ld_x_nc(xf + si * 64 + j * 8 * K);
              xb[j] = ld_x_nc(xf + si * 64 + j * 8 * K + 8);
            } else {
              xa[j] = ld_x_nc(xr[j] + si * 64);
              xb[j] = ld_x_nc(xr[j] + si * 64 + 8);
            }
          }
        };
        if constexpr (XBE == 1) load_x();
        if (si + ST < KU) {
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int l = 0; l < 3; ++l) w[s][r][l] = ld_stream(wq + (si + ST) * sstr + r * 96 + l * 32);
        }
        if constexpr (XBE == 0) load_x();
        if constexpr (XBE == 2) {
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            xa[j] = xna[j];
            xb[j] = xnb[j];
          }
          if (si + 1 < KU) {
#pragma unroll
            for (int j = 0; j < MT; ++j) {
              xna[j] = ld_x_nc(xr[j] + (si + 1) * 64);
              xnb[j] = ld_x_nc(xr[j] + (si + 1) * 64 + 8);
            }
          }
        }
        if constexpr (XBE == 3) {
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            xa[j] = xra[j];
            xb[j] = xrb[j];
          }
        }
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          uint32_t a[16];
          if constexpr (LO && !DEF) {
            uint32_t t[8];
            gv_dec_sums(u[r][2], base4, t);
            gv_own_patch<LO>(my_e[r], wm[r], ovf[r], si, lane, t);
            gv_dec_prmt(u[r][0], u[r][1], t, a);
          } else {
          dec8(u[r][0].x, u[r][0].y, u[r][2].x, base4, a);
          dec8(u[r][0].z, u[r][0].w, u[r][2].y, base4, a + 4);
          dec8(u[r][1].x, u[r][1].y, u[r][2].z, base4, a + 8);
          dec8(u[r][1].z, u[r][1].w, u[r][2].w, base4, a + 12);
          }
          if constexpr (!DEF && !LO) {
            while ((nxt[r] >> 18) == (uint32_t)si) {  // warp-uniform: nxt comes from one lane
              if (lane == (int)((nxt[r] >> 13) & 31u)) {
                const uint32_t reg = (nxt[r] >> 8) & 31u, flip = (nxt[r] & 0x7fu) << (8 + 16 * ((nxt[r] >> 7) & 1u));
#pragma unroll
                for (int q = 0; q < 16; ++q)
                  if (reg == (uint32_t)q) a[q] ^= flip;
              }
              ++ep[r];
              nxt[r] = ep[r] < 32 ? __shfl_sync(0xffffffffu, my_e[r], ep[r]) : 0xffffffffu;
            }
          }
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            mma16816(acc[r][j], a[0], a[1], a[2], a[3], xa[j].x, xa[j].y);
            mma16816(acc[r][j], a[4], a[5], a[6], a[7], xa[j].z, xa[j].w);
            mma16816(acc[r][j], a[8], a[9], a[10], a[11], xb[j].x, xb[j].y);
            mma16816(acc[r][j], a[12], a[13], a[14], a[15], xb[j].z, xb[j].w);
            if constexpr (XBE == 3) {
              if (si + 1 < KU) {
                xra[j] = ld_x_nc(x_at(si + 1, j));
                xrb[j] = ld_x_nc(x_at(si + 1, j) + 8);
              }
            }
          }
          if constexpr (DEF && LO) {  // E100: see gv_def_fix
            if (si == 0) {  // as the walk, read after step 0's MMAs
              const uint32_t e = my_e[r], s = e >> 26;
              const uint32_t b = e == 0xffffffffu ? 0u : 1u << s | ((e >> 23) & 1u) << (16 + s) | ((e >> 24) & 1u) << 31;
              wm[r] = __reduce_or_sync(0xffffffffu, b);
              na[r] = __shfl_sync(0xffffffffu, e, lane & ~3);
              nb[r] = __shfl_sync(0xffffffffu, e, (lane & ~3) | 1);
              if constexpr (LO == 2) gv_def_xload<MT, KU>(na[r], xw, m, ldx, lane, px[r]);
            }
            if (wm[r] >> si & 1u) {
              if ((na[r] >> 26) == (uint32_t)si) {  // divergent: the entry's quad
                if constexpr (LO == 2)
                  gv_def_add<MT>(na[r], base4, px[r], acc[r]);
                else
                  gv_def_fix<MT>(na[r], si, xw, m, ldx, lane, base4, acc[r]);
                na[r] = nb[r];
                nb[r] = 0xffffffffu;
                if constexpr (LO == 2) gv_def_xload<MT, KU>(na[r], xw, m, ldx, lane, px[r]);
              }
              if (wm[r] >> (16 + si) & 1u) {  // a quad's second entry at this step
                if ((na[r] >> 26) == (uint32_t)si) {
                  if constexpr (LO == 2)
                    gv_def_add<MT>(na[r], base4, px[r], acc[r]);
                  else
                    gv_def_fix<MT>(na[r], si, xw, m, ldx, lane, base4, acc[r]);
                  na[r] = 0xffffffffu;
                }
              }
              if (wm[r] >> 31) {  // a quad past 2 entries: every quad's next two, by ballot
                const unsigned left = __ballot_sync(0xffffffffu, my_e[r] != 0xffffffffu && (my_e[r] >> 26) > (uint32_t)si);
                const uint32_t q = left >> (lane & ~3) & 15u;
                const int f = __ffs(q), src = (lane & ~3) + (f ? f - 1 : 0);
                const uint32_t ea = __shfl_sync(0xffffffffu, my_e[r], src);
                const uint32_t eb = __shfl_sync(0xffffffffu, my_e[r], (src + 1) & 31);
                na[r] = q ? ea : 0xffffffffu;
                nb[r] = (q >> f) & 1u ? eb : 0xffffffffu;
                if constexpr (LO == 2) gv_def_xload<MT, KU>(na[r], xw, m, ldx, lane, px[r]);
              }
            }
          } else if constexpr (DEF) {
            // After the step's MMAs, which saw each escape's placeholder v' = sign | b7 | low byte: an entry
            // si << 26 | lane << 21 | value << 16 | bits(w) of this step adds x[t][k] (w - v') in FP32 to its row's
            // accumulators in the four lanes holding them, x[t][k] shuffled from the B registers of lane (t % 8, the
            // entry's lane % 4) (the same token clamp as the MMAs). Entries sit in lanes 0.. in step order, unused
            // ones -1 after them.
            if (si == 0) nxt[r] = __shfl_sync(0xffffffffu, my_e[r], 0);
            while ((nxt[r] >> 26) == (uint32_t)si) {  // warp-uniform: nxt comes from one lane
              const uint32_t e = nxt[r], v = (e >> 16) & 31u, el = (e >> 21) & 31u;
              const uint32_t wb = e & 0xffffu, vb = (wb & 0x80ffu) | ((base4 & 0xffu) << 8);
              const float d = (lane >> 2) == (int)(el >> 2) ? __uint_as_float(wb << 16) - __uint_as_float(vb << 16) : 0.f;
              const float d0 = (v & 2u) ? 0.f : d, d1 = (v & 2u) ? d : 0.f;  // row g or g + 8 of the tile
              const uint32_t kk = (v >> 3) * 4 + ((v >> 2) & 1u) * 2 + (v & 1u);  // k - 16 (lane % 4) of the B lane
              const int src = 8 * (lane & 3) + (int)(el & 3u);                     // B lane of token 8 j + 2 (lane % 4)
#pragma unroll
              for (int j = 0; j < MT; ++j) {
                const uint4 h = kk < 8 ? xa[j] : xb[j];
                const uint32_t q = (kk >> 1) & 3u, pair = q == 0 ? h.x : q == 1 ? h.y : q == 2 ? h.z : h.w;
                const uint32_t p0 = __shfl_sync(0xffffffffu, pair, src), p1 = __shfl_sync(0xffffffffu, pair, src + 4);
                const float x0 = __uint_as_float((kk & 1u) ? p0 & 0xffff0000u : p0 << 16);
                const float x1 = __uint_as_float((kk & 1u) ? p1 & 0xffff0000u : p1 << 16);
                acc[r][j][0] = fmaf(x0, d0, acc[r][j][0]);
                acc[r][j][1] = fmaf(x1, d0, acc[r][j][1]);
                acc[r][j][2] = fmaf(x0, d1, acc[r][j][2]);
                acc[r][j][3] = fmaf(x1, d1, acc[r][j][3]);
              }
              ++ep[r];
              nxt[r] = ep[r] < 32 ? __shfl_sync(0xffffffffu, my_e[r], ep[r]) : 0xffffffffu;
            }
          }
        }
      }
    }
  }
  // Slot ((RT wr + r) MT + j) 32 + lane holds out[token 8 j + 2 (lane % 4) + e % 2][row 16 tile + lane / 4 + 8 (e / 2)].
  if constexpr (S == 1) {
    if constexpr (CP > 0) {
      gv_wait<0>();
      if constexpr (P::PRIVATE_RED)
        __syncwarp();
      else
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < MT; ++j)
        red[wk * P::RSTRIDE + ((RT * wr + r) * MT + j) * 32 + lane] =
            make_float4(acc[r][j][0], acc[r][j][1], acc[r][j][2], acc[r][j][3]);
    __syncthreads();
  } else {
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // every rank has armed its red_bar
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        const int slot = ((RT * wr + r) * MT + j) * 32 + lane, dst = slot / OWN;
        float4* at = &red[(rank * WK + wk) * OWN + slot % OWN];
        if (dst == rank)
          *at = make_float4(acc[r][j][0], acc[r][j][1], acc[r][j][2], acc[r][j][3]);
        else
          st_async_v4(mapa(smem_u32(at), dst), mapa(bar, dst), acc[r][j][0], acc[r][j][1], acc[r][j][2], acc[r][j][3]);
      }
    __syncthreads();
    if constexpr (SR_RELAXED_CLUSTER)
      mbar_wait_cluster_relaxed(bar, 0);
    else
      mbar_wait_cluster(bar, 0);
  }
  for (int idx = tid; idx < OWN; idx += NT) {
    float4 v = red[idx];
#pragma unroll
    for (int p = 1; p < S * WK; ++p) {
      const float4 t = red[p * P::RSTRIDE + idx];
      v.x += t.x;
      v.y += t.y;
      v.z += t.z;
      v.w += t.w;
    }
    const int q = rank * OWN + idx, ln = q & 31, j = (q >> 5) % MT, tile = q / (32 * MT);
    const int tok = 8 * j + 2 * (ln & 3), row = ((int)blockIdx.x * WP + tile) * 16 + (ln >> 2);
    if (tok < m) {
      out[(size_t)tok * ldo + row] = __float2bfloat16_rn(v.x);
      out[(size_t)tok * ldo + row + 8] = __float2bfloat16_rn(v.z);
    }
    if (tok + 1 < m) {
      out[(size_t)(tok + 1) * ldo + row] = __float2bfloat16_rn(v.y);
      out[(size_t)(tok + 1) * ldo + row + 8] = __float2bfloat16_rn(v.w);
    }
  }
}

template <int K, int MT, int ST, int WR, int WK, int KU, int S, int XB, int MINB, int RT, int CP, int DEF, int LO>
void launch_gv(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& esc, int64_t base4, const at::Tensor& out) {
  using P = Gv<K, MT, ST, WR, WK, KU, S, XB, MINB, RT, CP, DEF>;
  const int m = (int)x.size(0), n = (int)out.size(1), gx = n / (16 * P::WP);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && m <= 8 * MT && x.size(1) == K && x.stride(1) == 1 &&
                  x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "gv: bad x");
  TORCH_CHECK(CP == 0 || 2 * m > 8 * MT, "gv: a CP plan needs more than 4 MT tokens (it copies token t - m for t >= m)");
  TORCH_CHECK(n % (16 * P::WP) == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * K * 3 / 2 &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0, "gv: bad w");
  TORCH_CHECK(esc.scalar_type() == at::kInt && esc.is_contiguous() && esc.numel() == (int64_t)gx * S * P::NP * 32,
              "gv: bad esc");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == m && out.stride(1) == 1, "gv: bad out");
  // The FX variant of an XB 1 register plan (and with SR_X_FIRST_XB0 an XB 0 plan with RT 1-2, DEF 0) for a full
  // token tile set of a contiguous x (see gv_kernel); RT 2 is unpooler m32 only, in the generic loop.
  constexpr bool kFx = CP == 0 && (XB == 1 || XB >= 3 || (SR_X_FIRST_XB0 && XB == 0 && RT <= 2 && !DEF));
  auto kern = gv_kernel<K, MT, ST, WR, WK, KU, S, XB, MINB, RT, CP, DEF, LO, 0>;
  if constexpr (kFx) {
    if (m == 8 * MT && x.stride(0) == K) kern = gv_kernel<K, MT, ST, WR, WK, KU, S, XB, MINB, RT, CP, DEF, LO, 1>;
  }
  if constexpr (P::SMEM + 16 > 48 * 1024) {  // + the static red_bar
    static bool configured = false;
    if (!configured) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(gv_kernel<K, MT, ST, WR, WK, KU, S, XB, MINB, RT, CP, DEF, LO, 0>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
      if constexpr (kFx)
        C10_CUDA_CHECK(cudaFuncSetAttribute(gv_kernel<K, MT, ST, WR, WK, KU, S, XB, MINB, RT, CP, DEF, LO, 1>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
      configured = true;
    }
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(gx, S);
  cfg.blockDim = dim3(P::NT);
  cfg.dynamicSmemBytes = P::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = S;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = S > 1 ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern,
                                    reinterpret_cast<const bf16*>(x.data_ptr()),
                                    reinterpret_cast<const uint4*>(wp.data_ptr()),
                                    reinterpret_cast<const uint32_t*>(esc.data_ptr()), (uint32_t)base4,
                                    reinterpret_cast<bf16*>(out.data_ptr()), m, (int)x.stride(0), (int)out.stride(0)));
}
}  // namespace
"""


# mw: pooler and unpooler at 9-32 tokens (this extension's third kernel family).
#   W       _l12_units' 6 KB units (the sab12 bytes), read without a shared-memory stage: per 64-k
#           step thread t of a warpgroup loads its three 16 B pieces (16 t of each 2 KB plane) with
#           L2 evict-first into a PF-deep register ring, rebuilds its four k16 A fragments with
#           dec8 and XORs its escapes in (an escape's slot decodes to v' = b7 << 8).
#   x       a 2D tensor map over the call's x, box [BN tokens, 64 k], 128-byte swizzle, tokens past
#           m zero-filled; each warpgroup has its own Q-stage ring that its thread 0 refills.
#   grid    (n / 64 row blocks x S splits, ceil(m / BN)); a CTA holds WK warpgroups. K range
#           p = WK split + warpgroup of a row block takes the 64-k steps [KS p / (S WK), KS (p + 1) / (S WK)).
#   MMA     per 64-k step one asm statement: four wgmma m64nBNk16 with A from registers and B from
#           the x stage, commit, wait 0, so the x stage is free to refill and A to overwrite.
#   reduce  each warpgroup parks its FP32 tile [BN][64 (+4 pad)] in its CTA's shared memory; after
#           a cluster barrier (S > 1, one cluster per row block) CTA s sums its share of the outputs
#           over the S WK partials in range order through distributed shared memory and stores BF16.
#           No global scratch, counters or atomics.
#   escapes esc[(row block S WK + range) 4 + warp][64]: the warp's escapes in the range sorted by k
#           step, k step << 26 | lane << 21 | A register << 17 | bf16 half << 16 | bits(v') ^ bits(w),
#           unused slots -1 (k step 63, past every range; _mw_esc keeps ranges <= 63 steps). Lane l
#           holds slots l and 32 + l; the warp walks them in order by shuffles.
def _mw_mma_src(n):
    """Four wgmma.m64n{n}k16 over one 64-k step (A: 16 registers, k16 fragment kk in a[4 kk..4 kk + 3]; B:
    the x box at descriptor b, 32 bytes on per kk), then wait for them, as one asm statement."""
    nd = n // 2
    regs = ", ".join(f"%{i}" for i in range(nd))
    ops = "".join(f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
                  f'{{{", ".join(f"%{nd + 4 * kk + i}" for i in range(4))}}}, %{nd + 16 + kk}, p, 1, 1, 0;\\n"\n'
                  for kk in range(4))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    ins = ", ".join([f'"r"(a[{i}])' for i in range(16)] + [f'"l"(b + {2 * kk})' for kk in range(4)] + ['"r"(1)'])
    return (f"template <> __device__ __forceinline__ void mw_mma<{n}>(float (&d)[{nd}], const uint32_t* a, uint64_t b) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 20}, 0;\\nwgmma.fence.sync.aligned;\\n"\n'
            + ops +
            '               "wgmma.commit_group.sync.aligned;\\nwgmma.wait_group.sync.aligned 0;\\n}\\n"\n'
            f"               : {outs}\n"
            f"               : {ins}\n"
            '               : "memory");\n'
            "}\n")


_MW_CU = r"""
namespace {
template <int N>
__device__ __forceinline__ void mw_mma(float (&d)[N / 2], const uint32_t* a, uint64_t b);
""" + _mw_mma_src(16) + _mw_mma_src(32) + r"""
__device__ __forceinline__ uint4 ld_stream_hint(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ void tma_load_2d_hint(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1,
                                                 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
// One escape entry: XOR its 16-bit pattern into bf16 half (e >> 16) & 1 of A register (e >> 17) & 15.
__device__ __forceinline__ void mw_patch(uint32_t (&a)[16], uint32_t e) {
  const uint32_t reg = (e >> 17) & 15u, xr = (e & 0xffffu) << (16u * ((e >> 16) & 1u));
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) a[r] ^= xr;
}

template <int BN, int WK, int Q>
struct Mw {
  static constexpr int NT = 128 * WK;                              // threads
  static constexpr int SB = BN * 128;                              // one x box [BN tokens][64 k], bytes
  static constexpr int WS = (Q * SB + 8 * Q + 1023) / 1024 * 1024;  // a warpgroup's x ring and its Q mbarriers
  static constexpr int RP = 68;                                    // partial tile row stride, floats
  static constexpr int RED = WK * BN * RP * 4;                     // the CTA's partial tiles [WK][BN][RP]
  static constexpr int SMEM = (WK * WS > RED ? WK * WS : RED) + 1024;
  static_assert((BN == 16 || BN == 32) && WK >= 1 && WK <= 4 && Q >= 1, "mw: bad plan");
};

template <int BN, int WK, int PF, int Q>
__global__ void __launch_bounds__(128 * WK, 1)
mw_kernel(const __grid_constant__ CUtensorMap xm, const uint4* __restrict__ w, const uint32_t* __restrict__ esc,
          bf16* __restrict__ out, int m, int n, int k, int S, uint32_t base4) {
  using P = Mw<BN, WK, Q>;
  constexpr int SB = P::SB, RP = P::RP;
  extern __shared__ unsigned char sm_raw[];
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const uint32_t base0 = (smem_u32(sm_raw) + 1023u) & ~1023u;
  const uint32_t xs = base0 + wg * P::WS, full = xs + Q * SB;
  const int rank = blockIdx.x % S, rb = blockIdx.x / S, mt = blockIdx.y;
  const int ks = k / 64, parts = S * WK, part = rank * WK + wg;
  const int kb0 = ks * part / parts, nkb = ks * (part + 1) / parts - kb0;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
  if ((tid & 127) == 0) {
    for (int s = 0; s < Q; ++s) mbar_init(full + 8 * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto loadx = [&](int i) {
    if ((tid & 127) == 0 && i < nkb) {
      const int s = i % Q;
      mbar_expect_tx(full + 8 * s, SB);
      tma_load_2d_hint(xs + s * SB, &xm, full + 8 * s, (kb0 + i) * 64, mt * BN, px);
    }
  };
#pragma unroll
  for (int s = 0; s < Q; ++s) loadx(s);
  const uint32_t* el = esc + ((size_t)(rb * parts + part) * 4 + warp) * 64;
  const uint32_t e0 = __ldg(el + lane), e1 = __ldg(el + 32 + lane);
  uint32_t nxt = __shfl_sync(0xffffffffu, e0, 0);
  int ep = 0;
  // thread t = 32 warp + lane of the warpgroup: piece l of unit (rb, kb0 + i) at uint4 384 (rb KS + kb0 + i) + 128 l + t
  const uint4* wsrc = w + ((size_t)rb * ks + kb0) * 384 + warp * 32 + lane;
  uint4 raw[PF][3];
  auto load = [&](uint4 (&r)[3], int i) {
    if (i < nkb) {
#pragma unroll
      for (int l = 0; l < 3; ++l) r[l] = ld_stream_hint(wsrc + (size_t)i * 384 + 128 * l, pw);
    }
  };
#pragma unroll
  for (int p = 0; p < PF; ++p) load(raw[p], p);
  float acc[BN / 2];
#pragma unroll
  for (int e = 0; e < BN / 2; ++e) acc[e] = 0.f;
#pragma unroll 1
  for (int ib = 0; ib < nkb; ib += PF) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      const int i = ib + p;
      if (i >= nkb) break;
      uint32_t a[16];
      dec8(raw[p][0].x, raw[p][0].y, raw[p][2].x, base4, a);
      dec8(raw[p][0].z, raw[p][0].w, raw[p][2].y, base4, a + 4);
      dec8(raw[p][1].x, raw[p][1].y, raw[p][2].z, base4, a + 8);
      dec8(raw[p][1].z, raw[p][1].w, raw[p][2].w, base4, a + 12);
      load(raw[p], i + PF);
      while ((nxt >> 26) == (uint32_t)i) {  // warp-uniform: nxt is one lane's slot
        if (lane == (int)((nxt >> 21) & 31u)) mw_patch(a, nxt);
        ++ep;
        nxt = __shfl_sync(0xffffffffu, ep < 32 ? e0 : e1, ep & 31);
        if (ep >= 64) nxt = 0xffffffffu;
      }
      const int s = i % Q;
      mbar_wait(full + 8 * s, (i / Q) & 1);
      reg_fence(acc);
      mw_mma<BN>(acc, a, gmma_desc(xs + s * SB));
      reg_fence(acc);
      loadx(i + Q);
    }
  }
  __syncthreads();
  if ((tid & 127) == 0)
    for (int s = 0; s < Q; ++s) asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(full + 8 * s) : "memory");
  __syncthreads();
  // Accumulator (j, h, e): weight row 16 warp + lane / 4 + 8 h, token 8 j + 2 (lane % 4) + e.
  float* red = reinterpret_cast<float*>(sm_raw + (base0 - smem_u32(sm_raw)));
  const int row = warp * 16 + (lane >> 2), tc = 2 * (lane & 3);
#pragma unroll
  for (int j = 0; j < BN / 8; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 2; ++e) red[(wg * BN + 8 * j + tc + e) * RP + row + 8 * h] = acc[4 * j + 2 * h + e];
  __syncthreads();
  if (S > 1) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  for (int q = tid + rank * P::NT; q < BN * 16; q += P::NT * S) {
    const int tok = q >> 4, r4 = (q & 15) * 4;
    if (mt * BN + tok >= m) continue;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int pp = 0; pp < S * WK; ++pp) {
      uint32_t src = base0 + (((pp % WK) * BN + tok) * RP + r4) * 4;
      if (S > 1) src = mapa(src, pp / WK);
      float4 v;
      asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(src) : "memory");
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    const __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y), hi = __floats2bfloat162_rn(sum.z, sum.w);
    *reinterpret_cast<uint2*>(out + (size_t)(mt * BN + tok) * n + rb * 64 + r4) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
  }
  // no CTA leaves while another still reads its partials
  if (S > 1) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

template <int BN, int WK, int PF, int Q>
void launch_mw(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& esc, int64_t base4, const at::Tensor& out,
               int splits) {
  using P = Mw<BN, WK, Q>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(mw_kernel<BN, WK, PF, Q>, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1), parts = splits * WK;
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && k % 64 == 0 && x.stride(1) == 1 && x.stride(0) == k &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "mw: bad x");
  TORCH_CHECK(splits >= 1 && splits <= 8 && k / 64 >= parts && (k / 64 + parts - 1) / parts <= 63, "mw: bad splits");
  TORCH_CHECK(n % 64 == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * k / 4096 * 6144 &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0 && esc.scalar_type() == at::kInt &&
                  esc.is_contiguous() && esc.numel() == (int64_t)n / 16 * parts * 64,
              "mw: bad w/esc");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == m && out.stride(1) == 1 && out.stride(0) == n &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
              "mw: bad out");
  CUtensorMap xm;
  cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)k * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)BN};
  cuuint32_t es[2] = {1, 1};
  TORCH_CHECK(tensor_map_encoder()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "mw: cuTensorMapEncodeTiled failed");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64 * splits, (m + BN - 1) / BN);
  cfg.blockDim = dim3(P::NT);
  cfg.dynamicSmemBytes = P::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = splits;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = splits > 1 ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mw_kernel<BN, WK, PF, Q>, xm, reinterpret_cast<const uint4*>(wp.data_ptr()),
                                    reinterpret_cast<const uint32_t*>(esc.data_ptr()),
                                    reinterpret_cast<bf16*>(out.data_ptr()), m, n, k, splits, (uint32_t)base4));
}

// cps12: pooler and unpooler at 9-32 tokens, whole K per CTA, mma.m16n8k16 (see _CPS_PLANS).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 ld_shared_v4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
// One escape entry: XOR its 7 bits into the exponent bits 1-7 of bf16 half (e >> 7) & 1 of A register (e >> 8) & 15.
__device__ __forceinline__ void cps_patch(uint32_t (&a)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 15u, xr = (e & 0x7fu) << (8u + 16u * ((e >> 7) & 1u));
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) a[r] ^= xr;
}

template <int MT, int WR, int WK, int KU, int ST, int CP, int XIN>
struct Cps {
  static constexpr int NW = WR * WK, NT = NW * 32, K = WK * KU * 64;
  static constexpr int RING = CP * NW * 1536;            // the weight ring [CP][NW][3 pieces][32 lanes] x 16 B
  static constexpr int SMEM = RING + (WK > 1 ? NW * MT * 512 : 0);  // + the partials [NW][MT][32 lanes] float4
  static_assert(MT >= 1 && MT <= 4 && CP >= 1 && ST >= 1 && KU % ST == 0 && KU >= CP, "cps12: bad plan");
};

template <int MT, int WR, int WK, int KU, int ST, int CP, int XIN>
__global__ void __launch_bounds__(Cps<MT, WR, WK, KU, ST, CP, XIN>::NT, 2)
cps12_kernel(const int4* __restrict__ wp, const bf16* __restrict__ x, bf16* __restrict__ out,
             const uint32_t* __restrict__ esc, int m, int n, uint32_t base4) {
  using P = Cps<MT, WR, WK, KU, ST, CP, XIN>;
  constexpr int NW = P::NW, K = P::K;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  const uint32_t ring = smem_u32(sm_raw);
  float4* part = reinterpret_cast<float4*>(sm_raw + P::RING);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wk = warp / WR;
  const int gw = blockIdx.x * NW + warp;                   // this warp's slot in every step of the stream
  const int4* wq = wp + (size_t)gw * 96 + lane;
  const size_t sstride = (size_t)gridDim.x * NW * 96;      // int4 per step of the stream
  const bf16* x0 = x + (size_t)wk * KU * 64 + (lane & 3) * 16;
  const uint32_t my_e = __ldg(esc + (size_t)gw * 32 + lane);
  auto stage = [&](int slot, int si) {
    if (si < KU) {
#pragma unroll
      for (int l = 0; l < 3; ++l)
        cp_async16(ring + (((slot * NW + warp) * 3 + l) * 32 + lane) * 16, wq + (size_t)si * sstride + l * 32);
    }
    cp_async_commit();
  };
  // B fragments of token tile t: lane (g, c) holds token 8 t + g (the last token past m), k 16 c .. 16 c + 15 of step s
  auto loadx = [&](uint4 (&v)[MT][2], int s) {
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const bf16* xp = x0 + (size_t)min(t * 8 + (lane >> 2), m - 1) * K + s * 64;
      v[t][0] = ld_x_nc(xp);
      v[t][1] = ld_x_nc(xp + 8);
    }
  };
#pragma unroll
  for (int q = 0; q < CP; ++q) stage(q, q);
  uint4 xv[ST][MT][2];
  if constexpr (!XIN) {
#pragma unroll
    for (int s = 0; s < ST; ++s) loadx(xv[s], s);
  }
  float acc[MT][4];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[t][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      uint4 xs[MT][2];
      if constexpr (XIN) loadx(xs, si);
      cp_async_wait<CP - 1>();
      uint4 w[3];
#pragma unroll
      for (int l = 0; l < 3; ++l) w[l] = ld_shared_v4(ring + ((((si % CP) * NW + warp) * 3 + l) * 32 + lane) * 16);
      uint32_t a[16];
      dec8(w[0].x, w[0].y, w[2].x, base4, a);
      dec8(w[0].z, w[0].w, w[2].y, base4, a + 4);
      dec8(w[1].x, w[1].y, w[2].z, base4, a + 8);
      dec8(w[1].z, w[1].w, w[2].w, base4, a + 12);
      stage(si % CP, si + CP);
      while ((nxt >> 18) == (uint32_t)si) {  // warp-uniform: nxt is one lane's slot
        if (lane == (int)((nxt >> 13) & 31u)) cps_patch(a, nxt);
        ++ep;
        nxt = __shfl_sync(0xffffffffu, my_e, ep & 31);
        if (ep >= 32) nxt = 0xffffffffu;
      }
      auto mmas = [&](const uint4 (&v)[MT][2]) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          mma16816(acc[t], a[0], a[1], a[2], a[3], v[t][0].x, v[t][0].y);
          mma16816(acc[t], a[4], a[5], a[6], a[7], v[t][0].z, v[t][0].w);
          mma16816(acc[t], a[8], a[9], a[10], a[11], v[t][1].x, v[t][1].y);
          mma16816(acc[t], a[12], a[13], a[14], a[15], v[t][1].z, v[t][1].w);
        }
      };
      if constexpr (XIN) {
        mmas(xs);
      } else {
        // The MMAs read xv[s] in place, then step si + ST's x loads refill it: no register copy of x that
        // would wait on a load issued in this step.
        mmas(xv[s]);
        if (si + ST < KU) loadx(xv[s], si + ST);
      }
    }
  }
  cp_async_wait<0>();
  // Accumulator (t, c): weight row 16 wr + lane / 4 + 8 (c / 2) of the CTA's rows, token 8 t + 2 (lane % 4) + c % 2.
  const int row0 = blockIdx.x * WR * 16;
  if constexpr (WK == 1) {
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = 8 * t + 2 * (lane & 3) + (c & 1);
        if (tok < m) out[(size_t)tok * n + row0 + (warp % WR) * 16 + (lane >> 2) + 8 * (c >> 1)] = __float2bfloat16_rn(acc[t][c]);
      }
  } else {
#pragma unroll
    for (int t = 0; t < MT; ++t) part[(warp * MT + t) * 32 + lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    __syncthreads();
    constexpr int NI = WR * MT * 32;  // float4 slots of one K range: (wr MT + t) 32 + lane
    for (int idx = tid; idx < NI; idx += P::NT) {
      float4 v = part[idx];
      for (int p = 1; p < WK; ++p) {
        const float4 u = part[p * NI + idx];
        v.x += u.x;
        v.y += u.y;
        v.z += u.z;
        v.w += u.w;
      }
      const float vv[4] = {v.x, v.y, v.z, v.w};
      const int ln = idx & 31, t = (idx >> 5) % MT, tile = (idx >> 5) / MT;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = 8 * t + 2 * (ln & 3) + (c & 1);
        if (tok < m) out[(size_t)tok * n + row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1)] = __float2bfloat16_rn(vv[c]);
      }
    }
  }
}

template <int MT, int WR, int WK, int KU, int ST, int CP, int XIN>
void launch_cps(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& esc, int64_t base4, const at::Tensor& out) {
  using P = Cps<MT, WR, WK, KU, ST, CP, XIN>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(cps12_kernel<MT, WR, WK, KU, ST, CP, XIN>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), n = (int)out.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && m <= 8 * MT && x.size(1) == P::K && x.stride(1) == 1 &&
                  x.stride(0) == P::K && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "cps12: bad x");
  TORCH_CHECK(n % (16 * WR) == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * P::K / 1024 * 1536 &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0 && esc.scalar_type() == at::kInt &&
                  esc.is_contiguous() && esc.numel() == (int64_t)n / 16 * WK * 32,
              "cps12: bad w/esc");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == m && out.stride(1) == 1 && out.stride(0) == n,
              "cps12: bad out");
  cps12_kernel<MT, WR, WK, KU, ST, CP, XIN><<<n / (16 * WR), P::NT, P::SMEM, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const int4*>(wp.data_ptr()), reinterpret_cast<const bf16*>(x.data_ptr()),
      reinterpret_cast<bf16*>(out.data_ptr()), reinterpret_cast<const uint32_t*>(esc.data_ptr()), m, n, (uint32_t)base4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace
"""


# qx: qkv_gate at 1-8 tokens, load-balanced over the SMs. gv's operand roles (16 weight rows per warp as the A
# operand of mma.m16n8k16, the tokens as B) and its lossless 12-bit units and per-warp escape lists (_gv_pack, one
# 16-row tile per CTA, WK K ranges of KU 64-k steps).
#   balance  2304 rows are 144 tiles, 12 more than the H200's 132 SMs (one tile per CTA leaves 12 SMs with two).
#            The grid is G = 132 CTAs: CTA b takes tile b whole and piece b % XP of extra tile G + b / XP (the 12
#            extra tiles are cut into XP = 11 K pieces of 11-12 k steps), so every SM streams the same bytes.
#   feed     each lane cp.asyncs its 16 B pieces of its warp's units into a per-warp shared-memory ring of ST
#            stages of PS k steps (one commit group per stage), refilling a slot once its MMAs consumed it. With
#            SR_QX_SWEEP the main stream is k step major ([k step][CTA][warp]), so each stage of the grid is one
#            contiguous run; otherwise the CTA's units are one contiguous run, stage-major. The piece's units come
#            first: main warp w < len copies and computes piece unit w before its ring (its own commit group).
#   reduce   the WK partials of the main tile add in shared memory in K-range order and store BF16. Each piece
#            warp parks its FP32 sum in shared memory and arrives on a named barrier; the CTA's extra warp adds
#            them in warp order, stores the CTA's partial to ws[tile][piece] and increments cnt[tile]; the CTA
#            whose increment completes the tile adds the XP partials in piece order (deterministic), stores the
#            tile and resets cnt[tile] to 0 for the next call. The pieces finish in the first microseconds, so
#            this exchange stays off the end of the kernel. Scratch ws / cnt: prepare(), shared by both buckets.
_QX_DECL = r"""
void qx12(at::Tensor x, at::Tensor wq, at::Tensor esc, int64_t base4, at::Tensor wx, at::Tensor escx, at::Tensor ws,
          at::Tensor cnt, at::Tensor out, int64_t plan);
"""
_QX_CU = r"""
namespace {
template <int K, int WK, int PS, int ST, int XD, int MINB, int XP>
struct Qx {
  static constexpr int NW = WK, NT = NW * 32 + 32;   // main warps, then the extra warp
  static constexpr int KU = K / (WK * 64);           // 64-k steps per main warp
  static constexpr int NS = KU / PS;                 // ring stages per main warp
  static constexpr int SB = PS * NW * 1536;          // a CTA's stage in the stream, bytes
  static constexpr int WRING = ST * PS * 1536;       // one main warp's ring
  static constexpr int C = K / 64, XMAX = (C + XP - 1) / XP;  // k steps per tile; the longest piece
  static constexpr int SMEM = NW * WRING + XMAX * 1536;
  static_assert(K % (WK * 64) == 0 && KU % PS == 0 && ST >= 1 && ST <= NS && XD >= 1 && XD <= KU && XP >= 1 &&
                    XMAX <= NW,
                "qx: bad plan");
};

// E93 LO > 0: own = a lane's word of the warp's list, its two 16-bit entries step << 12 | where << 7 | value,
// the earlier step in bits 31:16 (step 0xf: none). One entry at step si: LO 1 XORs it into a[] (where = reg << 1
// | half), LO 2 / 3 into the dec8 sum word t[w] (where = w << 2 | byte, t = ha, hb of the 4 groups); the consumed
// entry shifts out. hit: the entry is at step si (LO 3's extra tile: si = the unit).
template <int LO>
__device__ __forceinline__ void qx_own_xor(uint32_t e, bool hit, uint32_t* t) {
  if constexpr (LO == 1) {
    const uint32_t reg = (e >> 8) & 15u, flip = hit ? (e & 0x7fu) << (8 + 16 * ((e >> 7) & 1u)) : 0u;
#pragma unroll
    for (int q = 0; q < 16; ++q) t[q] ^= reg == (uint32_t)q ? flip : 0u;
  } else {
    const uint32_t w = (e >> 9) & 7u, flip = hit ? (e & 0x7fu) << ((e >> 4) & 0x18u) : 0u;
#pragma unroll
    for (int q = 0; q < 8; ++q) t[q] ^= w == (uint32_t)q ? flip : 0u;
  }
}
template <int LO>
__device__ __forceinline__ void qx_own_step(uint32_t& own, int si, uint32_t* t) {
  const bool hit = (own >> 28) == (uint32_t)si;
  qx_own_xor<LO>(own >> 16, hit, t);
  own = hit ? own << 16 | 0xffffu : own;
}
// dec8 in two halves for LO 2 / 3: the 8 sum words t (ha, hb of groups 0-3), then the prmts into a[16]
__device__ __forceinline__ void qx_dec_sums(const uint4& u2, uint32_t base4, uint32_t* t) {
  const uint32_t n[4] = {u2.x, u2.y, u2.z, u2.w};
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    t[2 * g] = (n[g] & 0x87878787u) + base4;
    t[2 * g + 1] = (__funnelshift_r(n[g], n[g], 4) & 0x87878787u) + base4;
  }
}
__device__ __forceinline__ void qx_dec_prmt(const uint4& u0, const uint4& u1, const uint32_t* t, uint32_t* a) {
  const uint32_t l[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    a[2 * v] = __byte_perm(l[v], t[v], 0x5140);
    a[2 * v + 1] = __byte_perm(l[v], t[v], 0x7362);
  }
}

template <int K, int WK, int PS, int ST, int XD, int MINB, int XP, int LO>
__global__ void __launch_bounds__(WK * 32 + 32, MINB)
qx_kernel(const bf16* __restrict__ x, const uint8_t* __restrict__ wq, const uint32_t* __restrict__ esc, uint32_t base4,
          const uint8_t* __restrict__ wx, const uint32_t* __restrict__ escx, float4* ws, int* cnt,
          bf16* __restrict__ out, int m, int ldx, int ldo) {
  using P = Qx<K, WK, PS, ST, XD, MINB, XP>;
  constexpr int NW = P::NW, KU = P::KU, NS = P::NS, SB = P::SB, C = P::C;
  extern __shared__ __align__(128) uint8_t qx_ring[];
  __shared__ float4 red[NW][32];
  __shared__ float4 xred[P::XMAX][32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int xe = (int)blockIdx.x / XP, xj = (int)blockIdx.x % XP;  // extra tile G + xe, piece xj
  const int xs0 = C * xj / XP, xlen = C * (xj + 1) / XP - xs0;     // the piece's k steps [xs0, xs0 + xlen)
  if (warp == NW) {
    asm volatile("bar.sync 2, %0;\n" :: "r"((xlen + 1) * 32) : "memory");
    float4 v = xred[0][lane];
    for (int q = 1; q < xlen; ++q) {
      const float4 p = xred[q][lane];
      v.x += p.x;
      v.y += p.y;
      v.z += p.z;
      v.w += p.w;
    }
    // Every lane's partial is stored and fenced before the one increment; the tile's last CTA sums the pieces.
    float4* wsp = ws + (size_t)xe * XP * 32;
    wsp[xj * 32 + lane] = v;
    __threadfence();
    __syncwarp();
    int old = 0;
    if (lane == 0) old = atomicAdd(cnt + xe, 1);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old == XP - 1) {
      __threadfence();
      v = __ldcg(wsp + lane);
#pragma unroll
      for (int q = 1; q < XP; ++q) {
        const float4 p = __ldcg(wsp + q * 32 + lane);
        v.x += p.x;
        v.y += p.y;
        v.z += p.z;
        v.w += p.w;
      }
      const int tok = 2 * (lane & 3), row = ((int)gridDim.x + xe) * 16 + (lane >> 2);
      if (tok < m) {
        out[(size_t)tok * ldo + row] = __float2bfloat16_rn(v.x);
        out[(size_t)tok * ldo + row + 8] = __float2bfloat16_rn(v.z);
      }
      if (tok + 1 < m) {
        out[(size_t)(tok + 1) * ldo + row] = __float2bfloat16_rn(v.y);
        out[(size_t)(tok + 1) * ldo + row + 8] = __float2bfloat16_rn(v.w);
      }
      if (lane == 0) cnt[xe] = 0;
    }
    return;
  }
  const bool xu = warp < xlen;  // this warp computes unit `warp` of the CTA's piece first
  const uint32_t xb = smem_u32(qx_ring) + NW * P::WRING + warp * 1536 + lane * 16;
  if (xu) {
    const uint8_t* xs = wx + ((size_t)xe * C + xs0 + warp) * 1536 + lane * 16;
#pragma unroll
    for (int l = 0; l < 3; ++l) gv_cp16(xb + l * 512, xs + l * 512);
    gv_commit();
  }
  // SR_QX_SWEEP: unit (k step si, CTA b, warp w) at ((si G + b) NW + w) 1536; else ((b KU + si) NW + w) 1536.
  const uint8_t* src = wq + (size_t)blockIdx.x * (SR_QX_SWEEP ? NW * 1536 : NS * SB) + warp * 1536 + lane * 16;
  const size_t sstep = SR_QX_SWEEP ? (size_t)gridDim.x * NW * 1536 : (size_t)NW * 1536;  // stream bytes per k step
  const uint32_t wring = smem_u32(qx_ring) + warp * P::WRING + lane * 16;
  auto fill = [&](int j) {
    if (j < NS) {
#pragma unroll
      for (int i = 0; i < PS; ++i)
#pragma unroll
        for (int l = 0; l < 3; ++l)
          gv_cp16(wring + ((j % ST) * PS + i) * 1536 + l * 512, src + (size_t)(j * PS + i) * sstep + l * 512);
    }
    gv_commit();
  };
  // Ramped prologue (ST >= 2): ST - 1 stages up front shrink the entry burst; stage ST - 1 joins at stage 0
  // below, so ST stages are in flight from stage 1 on with unchanged steady-state cover.
#pragma unroll
  for (int j = 0; j < (ST >= 2 ? ST - 1 : ST); ++j) fill(j);
  // Lane (g, t)'s B registers: x[token g][64 si + 16 t + 0..15] of its K range; tokens past m read token m - 1,
  // whose outputs are never stored.
  const bf16* xp = x + (size_t)min(lane >> 2, m - 1) * ldx + warp * KU * 64 + (lane & 3) * 16;
  uint4 xr[XD][2];
#pragma unroll
  for (int q = 0; q < XD; ++q) {
    xr[q][0] = ld_x_nc(xp + q * 64);
    xr[q][1] = ld_x_nc(xp + q * 64 + 8);
  }
  const uint32_t my_e = ld_esc(esc + ((size_t)blockIdx.x * NW + warp) * 32 + lane);  // _gv_pack's slot lists
  if (xu) {
    const bf16* xq = x + (size_t)min(lane >> 2, m - 1) * ldx + (xs0 + warp) * 64 + (lane & 3) * 16;
    const uint4 ya = ld_x_nc(xq), yb = ld_x_nc(xq + 8);
    const uint32_t ent = ld_esc(escx + (size_t)blockIdx.x * 32 + lane);
    gv_wait<ST >= 2 ? ST - 1 : ST>();  // the unit's commit group is older than the prologue's ring groups
    const uint4 u0 = gv_lds(xb), u1 = gv_lds(xb + 512), u2 = gv_lds(xb + 1024);
    uint32_t a[16];
    if constexpr (LO == 3) {  // the piece's lists lane-own: unit `warp`'s entries are a lane's own, either half
      uint32_t t[8];
      qx_dec_sums(u2, base4, t);
      const bool h0 = (ent >> 28) == (uint32_t)warp, h1 = ((ent >> 12) & 15u) == (uint32_t)warp;
      if (__any_sync(0xffffffffu, h0 || h1)) {
        qx_own_xor<LO>(ent >> 16, h0, t);
        qx_own_xor<LO>(ent & 0xffffu, h1, t);
      }
      qx_dec_prmt(u0, u1, t, a);
    } else {
    dec8(u0.x, u0.y, u2.x, base4, a);
    dec8(u0.z, u0.w, u2.y, base4, a + 4);
    dec8(u1.x, u1.y, u2.z, base4, a + 8);
    dec8(u1.z, u1.w, u2.w, base4, a + 12);
    unsigned mine = __ballot_sync(0xffffffffu, ent != 0xffffffffu && (ent >> 18) == (uint32_t)warp);
    while (mine) {
      const int sl = __ffs(mine) - 1;
      mine &= mine - 1;
      const uint32_t e = __shfl_sync(0xffffffffu, ent, sl);
      if (lane == (int)((e >> 13) & 31u)) {
        const uint32_t reg = (e >> 8) & 31u, flip = (e & 0x7fu) << (8 + 16 * ((e >> 7) & 1u));
#pragma unroll
        for (int q = 0; q < 16; ++q)
          if (reg == (uint32_t)q) a[q] ^= flip;
      }
    }
    }
    float xacc[4] = {0.f, 0.f, 0.f, 0.f};
    mma16816(xacc, a[0], a[1], a[2], a[3], ya.x, ya.y);
    mma16816(xacc, a[4], a[5], a[6], a[7], ya.z, ya.w);
    mma16816(xacc, a[8], a[9], a[10], a[11], yb.x, yb.y);
    mma16816(xacc, a[12], a[13], a[14], a[15], yb.z, yb.w);
    xred[warp][lane] = make_float4(xacc[0], xacc[1], xacc[2], xacc[3]);
    asm volatile("bar.arrive 2, %0;\n" :: "r"((xlen + 1) * 32) : "memory");
  }
  uint32_t nxt = 0, own = my_e, wm = 0;
  int ep = 0;
  if constexpr (LO == 0) {
    nxt = __shfl_sync(0xffffffffu, my_e, 0);
  } else {  // wm bit si: some lane's entry is at step si; bit 16 + si: some lane's two entries both are
    static_assert(KU <= 15, "qx: LO takes KU <= 15");
    const uint32_t s0 = own >> 28, s1 = (own >> 12) & 15u;
    wm = __reduce_or_sync(0xffffffffu, (1u << s0) | (1u << s1) | (s0 == s1 && s0 != 15u ? 1u << (16 + s0) : 0u));
  }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < NS; ++j) {
    if constexpr (ST >= 2) {
      if (j == 0) {
        gv_wait<ST - 2>();  // the prologue holds ST - 1 stages; stage ST - 1 joins below
        fill(ST - 1);
      } else {
        gv_wait<ST - 1>();  // this lane's copies of stage j have landed
      }
    } else {
      gv_wait<ST - 1>();  // this lane's copies of stage j have landed
    }
#pragma unroll
    for (int i = 0; i < PS; ++i) {
      const int si = j * PS + i;
      const uint32_t at = wring + ((j % ST) * PS + i) * 1536;
      const uint4 u0 = gv_lds(at), u1 = gv_lds(at + 512), u2 = gv_lds(at + 1024);
      const uint4 xa = xr[si % XD][0], xc = xr[si % XD][1];
      if (!SR_QX_LOADX && si + XD < KU) {
        xr[si % XD][0] = ld_x_nc(xp + (si + XD) * 64);
        xr[si % XD][1] = ld_x_nc(xp + (si + XD) * 64 + 8);
      }
      uint32_t a[16];
      if constexpr (LO == 1) {
        dec8(u0.x, u0.y, u2.x, base4, a);
        dec8(u0.z, u0.w, u2.y, base4, a + 4);
        dec8(u1.x, u1.y, u2.z, base4, a + 8);
        dec8(u1.z, u1.w, u2.w, base4, a + 12);
        if (wm >> si & 1u) {
          if ((own >> 28) == (uint32_t)si) {  // divergent, as xrq's lane test
            qx_own_xor<LO>(own >> 16, true, a);
            own = own << 16 | 0xffffu;
          }
          if (wm >> (16 + si) & 1u) qx_own_step<LO>(own, si, a);
        }
      } else if constexpr (LO >= 2) {
        uint32_t t[8];
        qx_dec_sums(u2, base4, t);
        if (wm >> si & 1u) {
          if ((own >> 28) == (uint32_t)si) {  // divergent, as xrq's lane test
            qx_own_xor<LO>(own >> 16, true, t);
            own = own << 16 | 0xffffu;
          }
          if (wm >> (16 + si) & 1u) qx_own_step<LO>(own, si, t);
        }
        qx_dec_prmt(u0, u1, t, a);
      } else {
      dec8(u0.x, u0.y, u2.x, base4, a);
      dec8(u0.z, u0.w, u2.y, base4, a + 4);
      dec8(u1.x, u1.y, u2.z, base4, a + 8);
      dec8(u1.z, u1.w, u2.w, base4, a + 12);
      while ((nxt >> 18) == (uint32_t)si) {  // warp-uniform: nxt comes from one lane
        if (lane == (int)((nxt >> 13) & 31u)) {
          const uint32_t reg = (nxt >> 8) & 31u, flip = (nxt & 0x7fu) << (8 + 16 * ((nxt >> 7) & 1u));
#pragma unroll
          for (int q = 0; q < 16; ++q)
            if (reg == (uint32_t)q) a[q] ^= flip;
        }
        ++ep;
        nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xffffffffu;
      }
      }
      mma16816(acc, a[0], a[1], a[2], a[3], xa.x, xa.y);
      mma16816(acc, a[4], a[5], a[6], a[7], xa.z, xa.w);
      mma16816(acc, a[8], a[9], a[10], a[11], xc.x, xc.y);
      mma16816(acc, a[12], a[13], a[14], a[15], xc.z, xc.w);
      // SR_QX_LOADX: x for step si + XD loads after the step's MMAs. Every LDG of the warp counts on one scoreboard,
      // so a reload placed ahead of the step's first HMMA made that HMMA wait out the reload's L2 round trip as well
      // (4 instructions of lead in the base SASS). pin is 0 (launch_qx admits m <= 8, so m >> 4 is 0) but comes from
      // the last MMA's output, so ptxas cannot hoist the reload above the MMAs, which it did when the reload merely
      // followed them in the source (profiles/bf16-7-sassscan.md).
      if (SR_QX_LOADX && si + XD < KU) {
        const int pin = (int)(__float_as_uint(acc[3]) & (uint32_t)(m >> 4));
        xr[si % XD][0] = ld_x_nc(xp + (si + XD) * 64 + pin);
        xr[si % XD][1] = ld_x_nc(xp + (si + XD) * 64 + 8 + pin);
      }
    }
    fill(j + ST);  // into the slot just read: the MMAs above consumed this lane's reads of it
  }
  // acc = out[token 2 (lane % 4) + e % 2][row 16 tile + lane / 4 + 8 (e / 2)]; the K ranges add in warp order.
  red[warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  asm volatile("bar.sync 1, %0;\n" :: "n"(NW * 32) : "memory");  // the main warps (the extra warp has left)
  if (warp == 0) {
    float4 v = red[0][lane];
#pragma unroll
    for (int q = 1; q < NW; ++q) {
      const float4 t = red[q][lane];
      v.x += t.x;
      v.y += t.y;
      v.z += t.z;
      v.w += t.w;
    }
    const int tok = 2 * (lane & 3), row = (int)blockIdx.x * 16 + (lane >> 2);
    if (tok < m) {
      out[(size_t)tok * ldo + row] = __float2bfloat16_rn(v.x);
      out[(size_t)tok * ldo + row + 8] = __float2bfloat16_rn(v.z);
    }
    if (tok + 1 < m) {
      out[(size_t)(tok + 1) * ldo + row] = __float2bfloat16_rn(v.y);
      out[(size_t)(tok + 1) * ldo + row + 8] = __float2bfloat16_rn(v.w);
    }
  }
}

// PADKB: a floor on the dynamic shared memory that keeps a second CTA off an SM (the grid is one CTA per SM).
template <int K, int WK, int PS, int ST, int XD, int MINB, int XP, int PADKB, int LO>
void launch_qx(const at::Tensor& x, const at::Tensor& wq, const at::Tensor& esc, int64_t base4, const at::Tensor& wx,
               const at::Tensor& escx, const at::Tensor& ws, const at::Tensor& cnt, const at::Tensor& out) {
  using P = Qx<K, WK, PS, ST, XD, MINB, XP>;
  constexpr int SMEM = P::SMEM > PADKB * 1024 ? P::SMEM : PADKB * 1024;
  const int m = (int)x.size(0), n = (int)out.size(1), extra = n / 16 / (XP + 1), g = extra * XP;
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && m >= 1 && m <= 8 && x.size(1) == K &&
                  x.stride(1) == 1 && x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "qx12: bad x");
  TORCH_CHECK(n % (16 * (XP + 1)) == 0 && wq.is_contiguous() && wq.numel() * wq.element_size() == (int64_t)g * 24 * K &&
                  wx.is_contiguous() && wx.numel() * wx.element_size() == (int64_t)extra * 24 * K &&
                  reinterpret_cast<uintptr_t>(wq.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(wx.data_ptr()) % 16 == 0,
              "qx12: bad w");
  TORCH_CHECK(esc.scalar_type() == at::kInt && esc.is_contiguous() && esc.numel() == (int64_t)g * WK * 32 &&
                  escx.scalar_type() == at::kInt && escx.is_contiguous() && escx.numel() == (int64_t)g * 32,
              "qx12: bad escapes");
  TORCH_CHECK(ws.scalar_type() == at::kFloat && ws.is_contiguous() && ws.numel() >= (int64_t)extra * XP * 128 &&
                  cnt.scalar_type() == at::kInt && cnt.is_contiguous() && cnt.numel() >= extra,
              "qx12: bad scratch");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == m && out.stride(1) == 1, "qx12: bad out");
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(qx_kernel<K, WK, PS, ST, XD, MINB, XP, LO>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    configured = true;
  }
  qx_kernel<K, WK, PS, ST, XD, MINB, XP, LO><<<g, P::NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<const uint8_t*>(wq.data_ptr()),
      reinterpret_cast<const uint32_t*>(esc.data_ptr()), (uint32_t)base4, reinterpret_cast<const uint8_t*>(wx.data_ptr()),
      reinterpret_cast<const uint32_t*>(escx.data_ptr()), reinterpret_cast<float4*>(ws.data_ptr()), cnt.data_ptr<int>(),
      reinterpret_cast<bf16*>(out.data_ptr()), m, (int)x.stride(0), (int)out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace
"""


def _qx_dispatch(qx_keys):
    """The plan-index switch over qx_kernel launch keys (K, WK, PS, ST, XD, MINB, XP, PADKB)."""
    cases = "".join(f"    case {i}: launch_qx<{', '.join(map(str, k))}>(x, wq, esc, base4, wx, escx, ws, cnt, out); "
                    "return;\n" for i, k in enumerate(qx_keys))
    return ("void qx12(at::Tensor x, at::Tensor wq, at::Tensor esc, int64_t base4, at::Tensor wx, at::Tensor escx,\n"
            "          at::Tensor ws, at::Tensor cnt, at::Tensor out, int64_t plan) {\n"
            f"  switch (plan) {{\n{cases}  }}\n  TORCH_CHECK(false, \"qx12: unknown plan\");\n}}\n")


def _qx_pack(w, wk, xp):
    """qx_kernel's form of W [n, K]: (main stream, main escapes, base4, extra stream, extra escapes). _gv_pack's units
    for one 16-row tile per CTA and WK K ranges; the first G = n / 16 XP / (XP + 1) tiles as the main stream, k step
    major [k step][CTA][warp][1536 B] (_gv_pack's own order) with SR_QX_SWEEP, else CTA-major [CTA][k step][warp]
    [1536 B], with their slot escape lists; the rest in [tile][k step] order with their escapes re-listed per piece
    [G][32] (piece j of a tile: k steps [C j / XP, C (j + 1) / XP)) by piece-local step. None as _gv_pack or when a
    piece holds over 32 escapes."""
    n, k = w.shape
    c, ku, t = k // 64, k // (wk * 64), n // 16
    extra = t // (xp + 1)
    g = extra * xp
    packed = _gv_pack(w, 1, wk, ku, 1)
    if packed is None:
        return None
    wp, esc, base4 = packed
    units = wp.view(ku, t, wk, 1536)
    main = units[:, :g] if SR_QX_SWEEP else units[:, :g].permute(1, 0, 2, 3)
    wq = main.contiguous().view(-1)
    wx = units[:, g:].permute(1, 2, 0, 3).contiguous().view(-1)  # [extra tile][kq][si]: k step kq KU + si
    ex = (esc[g * wk:].to(torch.int64) & 0xFFFFFFFF).flatten()  # [extra tile][kq][slot]
    used = ex != 0xFFFFFFFF
    at = torch.argsort(used.to(torch.int8), descending=True, stable=True)[: int(used.sum())]  # used slots, in order
    tile, kq = at // (wk * 32), at // 32 % wk
    ent = ex[at]
    step = kq * ku + (ent >> 18)
    starts = torch.tensor([c * j // xp for j in range(xp + 1)], device=w.device)
    j = torch.searchsorted(starts, step, right=True) - 1
    cta = tile * xp + j
    if cta.numel() and int(torch.bincount(cta, minlength=g).max()) > 32:
        return None
    local = step - starts[j]
    srt = torch.argsort(cta * c + local, stable=True)
    cs = cta[srt]
    slot = torch.arange(cs.numel(), device=w.device) - torch.searchsorted(cs, cs)
    escx = torch.full((g, 32), -1, dtype=torch.int32, device=w.device)
    escx[cs, slot] = (local[srt] << 18 | (ent[srt] & 0x3FFFF)).to(torch.int32)
    return wq, esc[:g * wk].contiguous(), base4, wx, escx


def _qx_lo_pack(packed, lo):
    """E93: qx's escape lists in lane-own form (LO 1-3), same bytes. Word [warp][lane] holds the lane's own entries
    as two 16-bit halves, the earlier k step in bits 31:16, each step << 12 | where << 7 | value (step 0xf: none):
    LO 1 where = reg << 1 | half (the a[] register and its bf16 half, as _gv_pack's entry); LO 2 / 3 where = w << 2 |
    byte, the ha / hb word w = 2 (reg / 4) + reg % 4 / 2 of dec8 and its byte 2 (reg % 2) + half. LO 3 also lists the
    extra-tile pieces lane-own, step = the piece unit. Returns packed unchanged for LO 0, None when a lane holds over
    2 entries; raises unless the lane-own words list exactly the entries of _qx_pack's lists."""
    if packed is None or lo == 0:
        return packed
    wq, esc, base4, wx, escx = packed

    def own(lists, nwarp):
        e = lists.view(-1).to(torch.int64) & 0xFFFFFFFF
        warp = torch.arange(e.numel(), device=e.device) // 32
        used = e != 0xFFFFFFFF
        e, warp = e[used], warp[used]
        step, lane, reg, half, val = e >> 18, (e >> 13) & 31, (e >> 8) & 31, (e >> 7) & 1, e & 0x7F
        if step.numel() and int(step.max()) >= 15:
            return None
        where = reg << 1 | half if lo == 1 else (2 * (reg // 4) + reg % 4 // 2) << 2 | 2 * (reg % 2) + half
        h = step << 12 | where << 7 | val
        sl = warp * 32 + lane
        srt = torch.argsort(sl * 16 + step, stable=True)
        sl, h = sl[srt], h[srt]
        rank = torch.arange(sl.numel(), device=e.device) - torch.searchsorted(sl, sl)
        if rank.numel() and int(rank.max()) > 1:
            return None
        words = torch.full((nwarp * 32, 2), 0xFFFF, dtype=torch.int64, device=e.device)
        words[sl, rank] = h
        out = (words[:, 0] << 16 | words[:, 1]).to(torch.int64)
        out = torch.where(out >= 1 << 31, out - (1 << 32), out).to(torch.int32).view(nwarp, 32)
        # rebuild the entry set from the words and check it against the lists
        u = out.view(-1).to(torch.int64) & 0xFFFFFFFF
        hs = torch.stack([u >> 16, u & 0xFFFF], 1)
        sl2 = torch.arange(u.numel(), device=e.device)[:, None].expand_as(hs)
        ok = (hs >> 12) != 15
        hs, sl2 = hs[ok], sl2[ok]
        wh = (hs >> 7) & 31
        reg2, half2 = (wh >> 1, wh & 1) if lo == 1 else (4 * (wh >> 3) + 2 * ((wh >> 2) & 1) + ((wh >> 1) & 1), wh & 1)
        back = (hs >> 12) << 18 | (sl2 % 32) << 13 | reg2 << 8 | half2 << 7 | (hs & 0x7F)
        key = lambda s, x: torch.sort(s * (1 << 32) + x).values
        if not torch.equal(key(sl2 // 32, back), key(warp, e)):
            raise RuntimeError("qx lo: the lane-own words do not list the escapes exactly")
        return out

    o = own(esc, esc.numel() // 32)
    if o is None:
        return None
    if lo == 3:
        ox = own(escx, escx.shape[0])
        if ox is None:
            return None
        escx = ox.contiguous()
    return wq, o.contiguous(), base4, wx, escx


# qx plans by (layer, n, token bucket) as for _TINY_PLANS: (WK, PS, ST, XD, MINB, XP, PADKB, LO), taken when the grid
# G = n / 16 XP / (XP + 1) equals the SM count. Cold-L2 graph-replay sweeps on H200 (tune/smallq-sweep.py,
# profiles/smallq-sweep10-12.txt): 10.27 / 10.62 us against tiny_l12's 10.50 / 10.82 (288 CTAs, 2-3 per SM) at
# 1 / 8 tokens; one 16-row tile per CTA without the pieces (144 CTAs, 12 SMs with two) 10.37 / 11.04, and that
# kernel on 2112 rows (132 tiles, one per SM) 9.38 / 9.50 (profiles/smallq-balance-probe.txt). A tiny_l12-layout
# bulk-copy or cp.async ring, a row-balanced 17-18-row CTA over the whole K and gv's register feed with 4- or
# 8-CTA cluster K splits all lost (profiles/smallq-sweep1-9.txt, smallq-gvsweep1.txt).
QX_MAX_M = 8
_QX_PLANS = {
    ("qkv_gate", 2304, 1): (16, 1, 3, 4, 1, 11, 120, 3),  # E93: + LO (lane-own escapes; 0 = xrq's walk)
    ("qkv_gate", 2304, 8): (16, 1, 3, 2, 1, 11, 120, 3),
}


def _sab_dispatch(keys, mw_keys, cps_keys, gv_keys):
    """The plan-index switches over sab_kernel template keys (MT, STAGES, KU, L12), sab_bf16 taking
    the BF16 ones and sab12_bf16 the 12-bit ones, rtail on _RTAIL_PLAN, mw_kernel keys (BN, WK, PF, Q),
    cps12_kernel keys (MT, WR, WK, KU, ST, CP, XIN) and gv_kernel keys (K, MT, ST, WR, WK, KU, S, XB, MINB, RT,
    CP, DEF, LO)."""
    def cases(l12, args):
        return "".join(f"    case {i}: launch_sab<{', '.join(map(str, k))}>({args}); return;\n"
                       for i, k in enumerate(keys) if k[3] == l12)
    mcases = "".join(f"    case {i}: launch_mw<{', '.join(map(str, k))}>(x, wp, esc, base4, out, (int)splits); return;\n"
                     for i, k in enumerate(mw_keys))
    ccases = "".join(f"    case {i}: launch_cps<{', '.join(map(str, k))}>(x, wp, esc, base4, out); return;\n"
                     for i, k in enumerate(cps_keys))
    gcases = "".join(f"    case {i}: launch_gv<{', '.join(map(str, k))}>(x, wp, esc, base4, out); return;\n"
                     for i, k in enumerate(gv_keys))
    l12_args = "x, wp, out, (int)splits, reinterpret_cast<const uint2*>(esc.data_ptr()), (int)esc.size(2), base4"
    return ("void sab_bf16(at::Tensor x, at::Tensor wp, at::Tensor out, int64_t plan, int64_t splits) {\n"
            f"  switch (plan) {{\n{cases(0, 'x, wp, out, (int)splits, nullptr, 0, 0')}  }}\n"
            "  TORCH_CHECK(false, \"sab_bf16: unknown plan\");\n}\n"
            "void sab12_bf16(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan,\n"
            "                int64_t splits) {\n"
            "  TORCH_CHECK(esc.scalar_type() == at::kInt && esc.is_contiguous() && esc.dim() == 4 &&\n"
            "              esc.size(0) * 16 == out.size(1) && esc.size(1) == splits && esc.size(3) == 2, \"sab12: bad esc\");\n"
            f"  switch (plan) {{\n{cases(1, l12_args)}  }}\n"
            "  TORCH_CHECK(false, \"sab12_bf16: unknown plan\");\n}\n"
            "void rtail(at::Tensor x, at::Tensor w, at::Tensor out) {\n"
            f"  launch_rtail<{', '.join(map(str, _RTAIL_PLAN))}>(x, w, out);\n}}\n"
            "void rtail8(at::Tensor x, at::Tensor w, at::Tensor out) {\n"
            f"  launch_rtail<{', '.join(map(str, _RTAIL8_PLAN))}>(x, w, out);\n}}\n"
            "void mw12_bf16(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan,\n"
            "               int64_t splits) {\n"
            f"  switch (plan) {{\n{mcases}  }}\n  TORCH_CHECK(false, \"mw12_bf16: unknown plan\");\n}}\n"
            "void cps12_bf16(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan) {\n"
            f"  switch (plan) {{\n{ccases}  }}\n  TORCH_CHECK(false, \"cps12_bf16: unknown plan\");\n}}\n"
            "void gv12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan) {\n"
            f"  switch (plan) {{\n{gcases}  }}\n  TORCH_CHECK(false, \"gv12: unknown plan\");\n}}\n")


# SASS riders from t-0031 (bf16-7-sass2 abd0cf21, measured on d6ff96df), each 1 = on, 0 = t45-r7-stack's code
# (docs/research/scout-2026-10-28/mine-muse_bf16_proj.md, verify4-muse_bf16_proj.md, profiles/bf16-7-sassscan.md):
#   SR_RELAXED_CLUSTER  gv's cluster reduce (qkv_gate 9-32) waits with a relaxed try_wait plus a shared::cluster
#                       acquire fence, which drop the CCTL.IVALL of the acquire.cluster try_wait (SASS-2).
#   SR_X_FIRST_XB0      gv's FX launch also takes XB 0 plans with RT 1 and DEF 0 (qkv_gate at 16 tokens, the pooler
#                       at 8) on an x-first loop with advancing x and weight pointers (H3).
#   SR_QX_LOADX         qx (qkv_gate 1-8): x for step si + XD reloads after the step's MMAs, pinned there by a zero
#                       computed from their output (H2).
#   SR_QX_SWEEP         qx's main weight stream in sweep order [k step][CTA][warp] (t-0077 bundle1).
SR_RELAXED_CLUSTER = 1
SR_X_FIRST_XB0 = 1
SR_QX_LOADX = 0  # off: H2 read qkv m1 0.976-0.978, m8 0.986-0.989 in two pairs on d6ff96df (runs 122929Z, 123851Z)
SR_QX_SWEEP = 1


def _build_sab(keys, mw_keys, cps_keys, gv_keys, qx_keys=(), name="okc_bf16_l12_sab_t193s3"):
    from torch.utils.cpp_extension import load_inline
    riders = "".join(f"#define {k} {int(v)}\n" for k, v in (
        ("SR_RELAXED_CLUSTER", SR_RELAXED_CLUSTER), ("SR_X_FIRST_XB0", SR_X_FIRST_XB0), ("SR_QX_LOADX", SR_QX_LOADX),
        ("SR_QX_SWEEP", SR_QX_SWEEP)))
    return load_inline(name, _SAB_DECL + _QX_DECL,
                       cuda_sources=(riders + _SAB_CU + _MW_CU + _QX_CU + _sab_dispatch(keys, mw_keys, cps_keys, gv_keys) +
                                     _qx_dispatch(qx_keys)),
                       functions=["sab_bf16", "sab12_bf16", "rtail", "rtail8", "mw12_bf16", "cps12_bf16", "gv12",
                                  "qx12"],
                       with_cuda=True,
                       extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"])


def _sab_pack(w):
    """Lossless unit-major repack: [N/64][K/64][64 rows][8 groups of 8 k], the groups of row r
    permuted so physical group p holds logical group p ^ (r % 8); viewed as [N, K]."""
    n, k = w.shape
    t = w.reshape(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    src = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] & 7)
    return t[:, :, r[:, None], src, :].contiguous().view(n, k)


def _sab12_splits(k, splits, ku):
    """sab_kernel's split boundaries in 64-k steps: split s takes [KU (s KS / KU / S), KU ((s + 1) KS / KU / S))."""
    ks = k // 64
    return [ku * (s * (ks // ku) // splits) for s in range(splits + 1)]


def _l12_units(w):
    """The 12-bit form of W in wgmma A-fragment units, which sab12 and mw read: (units, the BF16 bits u
    int32 [n, k], the in-window mask, b7), window and escapes as in _l12_pack; an escape's slot holds
    v' = b7 << 8 (sign 0, d 0, low byte 0).

    Unit (row block rb, 64-k step ks) = 6144 bytes: thread t = 32 w + 4 g + c holds, for k16 step kk,
    weights i = 4 hi + 2 h + e at row 64 rb + 16 w + g + 8 h, k 64 ks + 16 kk + 8 hi + 2 c + e, i.e. its
    wgmma A fragment {a0, a1, a2, a3} = dec8's {w0 w1, w2 w3, w4 w5, w6 w7}; plane 0 holds its low bytes
    of steps 0-1 at 16 t, plane 1 those of steps 2-3, plane 2 its four code words."""
    n, k = w.shape
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (u >> 8) & 0x7F
    b7 = int(torch.bincount(hi7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    d = hi7 - b7
    inw = (d >= 0) & (d <= 7)
    zero = torch.zeros_like(u)
    lo, s, d = torch.where(inw, u & 0xFF, zero), torch.where(inw, u >> 15, zero), torch.where(inw, d, zero)

    def frag(t):  # [n, k] -> [rb][ks][t = (w, g, c)][kk][i = (hi, h, e)]
        t = t.reshape(n // 64, 4, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8)
        return t.reshape(n // 64, k // 64, 128, 4, 8)
    lo = frag(lo).reshape(n // 64, k // 64, 128, 2, 16).permute(0, 1, 3, 2, 4).reshape(n // 64, k // 64, 4096)
    s, d = frag(s), frag(d)
    code = s[..., :4] << 7 | d[..., 4:] << 4 | s[..., 4:].roll(1, -1) << 3 | d[..., :4]
    wp = torch.cat([lo, code.reshape(n // 64, k // 64, 2048)], -1).to(torch.uint8).contiguous().view(-1)
    return wp, u, inw, b7


def _sab12_pack(units, splits, ku):
    """sab_kernel L12's form of W from _l12_units' output: (units, escape table, base4), or None when a
    16-row group has more than 32 escapes in one split or an escape is not finite (the kernel's escape
    step needs both). The escape table [n/16][splits][cap][2] holds {row % 16 << 16 | k, bits(v') << 16 |
    bits(w)} per 16-row group and split, unused slots {0xffff, 0}. Raises unless the decode rebuilds W
    bit for bit."""
    wp, u, inw, b7 = units
    n, k = u.shape
    assert k < 0xFFFF, "sab12: escape entries hold k in 16 bits, and k 0xffff marks an unused slot"
    flat = torch.argsort((~inw).flatten().to(torch.int8), descending=True, stable=True)[: int((~inw).sum())]
    rows, cols = flat // k, flat % k
    bounds = torch.tensor(_sab12_splits(k, splits, ku), device=u.device)
    key = (rows // 16) * splits + torch.searchsorted(bounds[1:], cols // 64, right=True)
    order = torch.argsort(key, stable=True)
    rows, cols, key = rows[order], cols[order], key[order]
    counts = torch.bincount(key, minlength=n // 16 * splits)
    cap = int(counts.max()) if rows.numel() else 0
    if cap > 32 or bool(((u[rows, cols] >> 7) & 0xFF).eq(0xFF).any()):  # the kernel masks x for the other row
        return None
    esc = torch.tensor([0xFFFF, 0], dtype=torch.int32, device=u.device).repeat(n // 16 * splits, cap, 1)
    slot = torch.arange(rows.numel(), device=u.device) - (counts.cumsum(0) - counts)[key]
    esc[key, slot] = torch.stack([(rows % 16) << 16 | cols, b7 << 24 | u[rows, cols].long()], 1).to(torch.int32)
    esc = esc.view(n // 16, splits, cap, 2)
    base4 = b7 * 0x01010101
    if not torch.equal(_sab12_unpack(wp, esc, base4, n, k), u):
        raise RuntimeError("sab12: the packed weights do not rebuild W bit for bit")
    return wp, esc, base4


def _sab12_unpack(wp, esc, base4, n, k):
    """The BF16 bits of W (int32 [n, k]) rebuilt from _sab12_pack's units by dec8's integer steps, then the
    escapes; raises if an escaped slot does not decode to its v'."""
    unit = wp.view(n // 64, k // 64, 6144).to(torch.int64)
    lo = unit[..., :4096].reshape(n // 64, k // 64, 2, 128, 2, 8).permute(0, 1, 3, 2, 4, 5)
    lo = lo.reshape(n // 64, k // 64, 128, 4, 8)  # [rb][ks][t][kk][i]
    cw = unit[..., 4096:].reshape(n // 64, k // 64, 128, 4, 4)
    word = cw[..., 0] | cw[..., 1] << 8 | cw[..., 2] << 16 | cw[..., 3] << 24
    ha = (word & 0x87878787) + base4
    hb = ((word >> 4 | word << 28) & 0x87878787) + base4
    sh = torch.arange(0, 32, 8, device=wp.device)
    hi = torch.cat([ha[..., None] >> sh & 0xFF, hb[..., None] >> sh & 0xFF], -1)
    u = (hi << 8 | lo).reshape(n // 64, k // 64, 4, 8, 4, 4, 2, 2, 2)  # [rb][ks][w][g][c][kk][hi][h][e]
    u = u.permute(0, 2, 7, 3, 1, 5, 6, 4, 8).reshape(n, k)
    e = esc.view(-1, 2).to(torch.int64)
    used = e[:, 0] != 0xFFFF
    grp = torch.arange(n // 16, device=wp.device).repeat_interleave(esc.shape[1] * esc.shape[2])[used]
    e = e[used]
    rows, cols = grp * 16 + (e[:, 0] >> 16), e[:, 0] & 0xFFFF
    if not torch.equal(u[rows, cols], e[:, 1] >> 16):
        raise RuntimeError("sab12: an escaped slot does not decode to its v'")
    u[rows, cols] = e[:, 1] & 0xFFFF
    return u.to(torch.int32)


def _mw_esc(units, parts):
    """mw's escape lists (see _MW_CU) for _l12_units' W split into `parts` K ranges: int32 [n/16 parts, 64],
    or None when a range spans over 63 k steps or a warp has over 64 escapes in one range. An escape at row
    r, k sits in lane 4 (r % 8) + (k % 8) / 2, A register 4 (k % 64 / 16) + 2 (k % 16 / 8) + r % 16 / 8,
    bf16 half k % 2 of its warp's fragments (_l12_units' order)."""
    _, u, inw, b7 = units
    n, k = u.shape
    ks = k // 64
    bounds = torch.tensor([ks * p // parts for p in range(parts + 1)], device=u.device)
    if int((bounds[1:] - bounds[:-1]).max()) > 63:
        return None
    flat = torch.argsort((~inw).flatten().to(torch.int8), descending=True, stable=True)[: int((~inw).sum())]
    rows, cols = flat // k, flat % k
    part = torch.searchsorted(bounds[1:], cols // 64, right=True)
    step = cols // 64 - bounds[part]
    r16, kc = rows % 16, cols % 64
    lst = ((rows // 64) * parts + part) * 4 + (rows % 64) // 16
    counts = torch.bincount(lst, minlength=n // 16 * parts)
    if rows.numel() and int(counts.max()) > 64:
        return None
    entry = (step << 26 | (4 * (r16 % 8) + (kc % 8) // 2) << 21 | (4 * (kc // 16) + 2 * (kc % 16 // 8) + r16 // 8) << 17
             | (kc % 2) << 16 | ((b7 << 8) ^ u[rows, cols].long()))
    order = torch.argsort(lst * 64 + step, stable=True)
    lst, entry = lst[order], entry[order]
    slot = torch.arange(lst.numel(), device=u.device) - (counts.cumsum(0) - counts)[lst]
    esc = torch.full((n // 16 * parts, 64), -1, dtype=torch.int32, device=u.device)
    esc[lst, slot] = torch.where(entry >= 1 << 31, entry - (1 << 32), entry).to(torch.int32)
    return esc


def _onehot_ok(run, w, rows, tag):
    """run(x, out) against W: the one-hot rows of x (the identity, `rows` rows per call) must return W's columns
    exactly (as values). Prints the first mismatches."""
    n, k = w.shape
    eye = torch.eye(k, dtype=torch.bfloat16, device=w.device)
    out = torch.empty((k, n), dtype=torch.bfloat16, device=w.device)
    for s in range(0, k, rows):
        run(eye[s:s + rows], out[s:s + rows])
    bad = (out != w.t()).flatten()
    nbad = int(bad.sum())
    if nbad:
        first = torch.argsort(bad.to(torch.int8), descending=True, stable=True)[:6].tolist()
        print(f"{tag}: {nbad} of {n * k} weights differ, first (k, row) {[divmod(f, n) for f in first]}")
    return nbad == 0


def _cps12_pack(w, wr, wk, ku):
    """cps12's 12-bit form of W [n, 64 wk ku]: (stream, escape lists, base4), or None when a warp has more
    than 32 escapes.

    Unit (16-row tile r, 64-k step kb): lane 4 g + c holds weights v = 8 q + 4 C + 2 h + e at row 16 r + g + 8 h,
    k 64 kb + 16 c + 4 q + 2 C + e, i.e. MMA q's A fragment {a0..a3} = dec8's {v0 v1, ..., v6 v7} of group q with
    mma's k index 2 c + 8 C + e read as k 16 c + 4 q + 2 C + e; x is read the same way (lane c takes k 16 c ..
    16 c + 15 of the step), so the sum is unchanged. Bytes as in _l12_units' units (low bytes of groups 0-1, of
    groups 2-3, code words, 16 B per lane each, 1536 B a unit), but an escape keeps its sign and low byte and
    decodes to exponent bits 1-7 = b7. Stream: warp gw (CTA gw / (wr wk), warp i = wr' + wr wk' in it) takes row
    tile wr CTA + wr' and steps wk' ku + s; its unit of step s sits at s G + gw (G = n / 16 wk warps), so each
    step of the grid reads one contiguous run. Escape list of warp gw (32 int32, sorted by s, unused -1):
    s << 18 | lane << 13 | A register 4 q + 2 C + h << 8 | e << 7 | (exponent bits 1-7 ^ b7)."""
    n, k = w.shape
    assert k == 64 * wk * ku and n % (16 * wr) == 0 and ku < (1 << 14) - 1, "cps12: bad plan"
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = u.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)
    hi7 = (v >> 8) & 0x7F
    b7 = int(torch.bincount(hi7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    inw = (hi7 >= b7) & (hi7 <= b7 + 7)
    d = torch.where(inw, hi7 - b7, torch.zeros_like(hi7)).view(n // 16, k // 64, 32, 4, 8)
    s = (v >> 15).view(n // 16, k // 64, 32, 4, 8)
    code = s[..., :4] << 7 | d[..., 4:] << 4 | s[..., 4:].roll(1, -1) << 3 | d[..., :4]
    lo = v & 0xFF
    data = torch.stack([lo[..., :16], lo[..., 16:], code.reshape(n // 16, k // 64, 32, 16)], 2).to(torch.uint8)
    nw, steps = wr * wk, k // 64
    big_g = n // 16 * wk
    gw = torch.arange(big_g, device=w.device)
    warp = gw % nw
    unit = (gw // nw * wr + warp % wr) * steps + warp // wr * ku  # step 0 of each warp
    idx = unit[None, :] + torch.arange(ku, device=w.device)[:, None]
    wp = data.view(-1, 1536)[idx.flatten()].contiguous().view(-1)
    flat = torch.argsort((~inw).flatten().to(torch.int8), descending=True, stable=True)[: int((~inw).sum())]
    er, ec, el, ev = flat // (steps * 1024), flat // 1024 % steps, flat // 32 % 32, flat % 32
    egw = er // wr * nw + ec // ku * wr + er % wr
    es = ec % ku
    counts = torch.bincount(egw, minlength=big_g)
    if flat.numel() and int(counts.max()) > 32:
        return None
    entry = es << 18 | el << 13 | ev // 2 << 8 | ev % 2 << 7 | (hi7.flatten()[flat] ^ b7).long()
    order = torch.argsort(egw * (1 << 14) + es, stable=True)
    egw, entry = egw[order], entry[order]
    slot = torch.arange(egw.numel(), device=w.device) - (counts.cumsum(0) - counts)[egw]
    esc = torch.full((big_g, 32), -1, dtype=torch.int32, device=w.device)
    esc[egw, slot] = torch.where(entry >= 1 << 31, entry - (1 << 32), entry).to(torch.int32)
    return wp, esc, b7 * 0x01010101


# Swap-AB plans for 9-32 tokens by (layer, n, token bucket MT = 16 or 32): (ring STAGES, S K splits,
# one cluster per row block when S > 1, KU k steps per stage, L12 STAGES); grid (n / 64) x S. Cold-L2
# graph-replay sweeps on H200 (tune/swapab_sweep.py, tune/proj-small2-sweep.py: two k steps per
# stage, one 16 KB bulk copy, beat one step by 0.06-0.26 us on every shape). o (16 k steps per row
# block) lost 3-7% to the Triton kernel in a paired A/B and keeps it. L12 STAGES > 0 streams the
# 12-bit form with a ring of that depth, STAGES scaled by 8 / 6 so the ring keeps the BF16 plans'
# HBM bytes in flight; STAGES stays the BF16 ring's depth when _sab12_pack declines W. On the judge
# (check 331ad10a against 33d8b276) L12 cut pooler 17.91 -> 16.20 / 18.48 -> 16.93 us and unpooler
# 17.85 -> 15.61 / 17.59 -> 15.87 at 16 / 32 tokens, but qkv_gate, three splits of 108 CTAs that
# stream BF16 at 4.2 TB/s, lost (11.47 -> 12.54 / 12.02 -> 13.40) and stays BF16.
SAB_MIN_M, SAB_MAX_M = 9, 32
_SAB_PLANS = {
    ("qkv_gate", 2304, 16): (5, 3, 2, 0),
    ("qkv_gate", 2304, 32): (6, 3, 2, 0),
    ("pooler", 4096, 16): (6, 2, 2, 8),
    ("pooler", 4096, 32): (6, 2, 2, 8),
    ("unpooler", 8192, 16): (5, 1, 2, 7),
    ("unpooler", 8192, 32): (6, 1, 2, 8),
}

# mw plans for 9-32 tokens by (layer, n, token bucket BN = 16 or 32): (WK warpgroups per CTA over K, PF
# register ring depth in 64-k steps, Q x ring stages, S cluster K splits); grid (n / 64) S CTAs of 128 WK
# threads, so pooler 512 CTAs of 128 threads in clusters of 8 and unpooler 128 CTAs of 512 threads. They
# replace the _SAB_PLANS entries of the same shapes, which stay the fallback when _mw_esc declines W or the
# one-hot check fails.
_MW_PLANS = {
    ("unpooler", 8192, 32): (4, 2, 2, 1),
}

# cps12 plans for 9-32 tokens by (layer, n, token bucket 16 or 32): (MT n8 token tiles, WR warps over 16-row
# tiles, WK warps over K, KU 64-k steps a warp, ST x register stages, CP weight ring depth, XIN x loaded in its
# step rather than ST steps ahead); grid n / (16 WR) CTAs of 32 WR WK threads, K = 64 WK KU, in-CTA reduction
# in shared memory. They take precedence over _MW_PLANS and _SAB_PLANS for the same shapes.
_CPS_PLANS = {
    ("pooler", 4096, 16): (2, 1, 8, 16, 2, 2, 0),
    ("pooler", 4096, 32): (4, 1, 8, 16, 1, 1, 1),
    ("unpooler", 8192, 16): (2, 2, 4, 16, 2, 2, 0),
}


def _sab_key(plan, mt):
    return (mt, plan[0], plan[2], plan[3])


# The router at 9-16 tokens on rtail (2-8 on rtail8 below): (J token n-tiles of 8, S cluster K splits, WK warps
# over K per
# CTA); grid 16 row groups x S, each warp one 64-k step. NathenFernandes/muse-bf16-proj v18's
# routertail (their judge run: 4.23 us at 16 tokens).
RTAIL_MIN_M, RTAIL_MAX_M = 9, 16
_RTAIL_PLAN = (2, 16, 8)
# The router at 2-8 tokens on rtail with one n-tile: 16 row groups x 4 K splits of 16 warps (512 threads). It beat
# tiny_hilo (1, 32, 4, 1, 1) by 3-8% at m 2 / 5 / 8; (1, 8, 16), (1, 16, 8), (1, 16, 4), (1, 4, 32) and (1, 4, 8)
# ran 1-6% behind it (tune/bf161026-sweep.py, t-0022 profiles/bf16-3-gpudev-1028.md section 31).
RTAIL8_MIN_M = 2
RTAIL8_MAX_M = 8  # one 8-token n-tile (J = 1)
_RTAIL8_PLAN = (1, 4, 16)


def _rtail_pack(hi, lo, splits, wk):
    """Lossless repack of the router's BF16 hi and lo [n, K] for rtail: [KU][S][n/16][WK][hi q0-3,
    lo q0-3][lane = 4g + c][8], entry (u, s, G, w) holding 64-k step t = (s WK + w) KU + u of row group
    G (KU = K / 64 / (S WK)); part q of lane (g, c) is its mma A fragment of k16 step q: rows 16G + g
    and 16G + 8 + g at k 64t + 16c + 4q + 0..1, then the same rows at + 2..3."""
    n, k = hi.shape

    def units(v):  # (G, h, g, t, c, q, kh, e) -> [G][t][q][lane = 4g + c][kh, h, e]
        v = v.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
        return v.reshape(n // 16, k // 64, 32, 4, 8).permute(0, 1, 3, 2, 4)
    data = torch.cat([units(hi), units(lo)], dim=2)
    ku = k // 64 // (splits * wk)
    return data.reshape(n // 16, splits, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()


# The router at 17-32 and 65-256 tokens on rwide, by inclusive token range: (BN, S cluster K splits,
# ST ring stages, SW, PROD, L2 promotion of the weight and x tensor maps in bytes). SW = 1: the 64
# weight rows of a CTA are wgmma's M side and BN tokens its N side; SW = 0 (BN = 64): 64 tokens on M
# and the hi and lo rows as one N = 128 operand. PROD = 1 adds a producer warpgroup that streams the
# ring. NathenFernandes/muse-bf16-proj v18's router arms (their judge run: 5.04 us at 32 tokens, 6.19
# at 128, 8.44 at 256).
_RWIDE_PLANS = (
    (17, 32, (32, 16, 4, 1, 0, 256, 256)),
    (65, 128, (64, 8, 8, 1, 0, 64, 64)),
    (129, 256, (64, 4, 8, 0, 1, 64, 64)),
)


def _rw_pack(hi, lo):
    """Lossless repack of the router's BF16 hi and lo [n, K] for rwide: [n/64 row blocks][K/64 k
    steps][hi, lo][64 rows][64 k], viewed as [2 n K / 64, 64]; one 128-row TMA box is a step's hi and lo."""
    n, k = hi.shape
    return torch.stack([p.view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3) for p in (hi, lo)],
                       dim=2).contiguous().view(-1, 64)


# gv plans for 1-32 tokens by (layer, n, token bucket: 1 is m == 1, 8 is 2-8 tokens, 16 is 9-16, 32 is 17-32):
# (MT token tiles of 8, ST k steps of weights held in registers, WR warps over row tiles x WK K ranges per CTA,
# KU 64-k steps per warp, S cluster K splits, XB x loaded before (1) or after (0) the weights or a step ahead (2;
# see gv_kernel), MINB resident CTAs per SM the registers must allow, RT 16-row tiles per warp, CP depth of a
# per-warp cp.async shared-memory ring of both operands or 0 for registers, DEF 1 escapes corrected after each
# step's MMAs (CP 0 only) or 0 patched into the A registers before them); grid (n / 16 WR RT) x S. Launch shapes from
# NathenFernandes/muse-bf16-proj v18 (judged 1.5186, job 66d8b007; their judged us against ours, check
# 1ba42b3b): pooler at 1-8 tokens and o at 1 token, 128 CTAs of 1024 threads over full K (13.29 / 13.61 against
# 14.57 / 14.21, o 5.10 against 5.44); o at 9-16 tokens, 256 CTAs of 256 threads (5.48 against 6.62); qkv_gate
# at 9-16 tokens, 144 clusters of four 128-thread K splits (10.25 against 12.17). Cold-L2 graph-replay sweeps on
# H200 (tune/port-small-sweep.py, profiles/port-small-sweep-s1.log, -s2.txt, -s3.txt): two k steps in registers
# lost at o16 and qkv16, a cp.async shared-memory ring lost 13-40% on every shape, fewer, fatter or split CTAs
# lost on every layer, and x loaded a k step ahead lost or tied on every shape. At 17-32 tokens (tune/
# proj-next-sweep.py, profiles/proj-next-sweep1-14.txt) each warp's step waits on its 4 KB of x from L2 (ncu
# profiles/proj-next-ncu-m32.details.txt: L1TEX scoreboard 63% of stalls, DRAM 60% busy), so two row tiles per
# warp (RT 2) halve the x loads per weight byte: pooler 17.98 -> 16.83 us, unpooler 17.12 -> 16.19 (against
# cps12 / mw). With x off the critical path the weights' one step of register lead stalls next (ncu
# profiles/proj-next-ncu-xs.details.txt), so the pooler streams both operands through a three-stage ring per
# warp, one 168 KB CTA of eight warps per SM: 15.74-15.78 us against 16.83-16.90 (two stages, four stages,
# cluster splits and the unpooler's and o's shapes of this ring lost or tied). qkv_gate's 2304 rows give RT 2
# only 9 warps per SM; one tile per warp with x loaded first (XB) in one wave of 576 CTAs (5 per SM, 94
# registers) runs 12.86-13.12 us against 13.41-13.44 (RT 2) and 13.50 (BF16 swap-AB). RT 1 elsewhere lost 1-3
# us, a ring of x alone lost 0-0.6 us, a rolling L2 bulk prefetch of the weights 3-5 steps ahead lost 2-7 us,
# and o (Triton) kept its kernel. A shape whose pack declines (over GV_ESC_CAP escapes in some warp slot's K
# range) keeps the plans below. o at 1 and 9-16 tokens: XB 2 with DEF 1. A step's escape walk was a branch on the
# escape list ahead of its MMAs and ahead of the next step's x loads, so both waited on the list (an escape-free
# build and one that loaded the lists without reading them ran o m1 at 6.02 against 6.43 us). Cold-L2 graph
# medians, 100 paired reps (profiles/bf161026-I1-sweep9.txt): o m1 6.43 -> 6.24 us, m9 7.01 -> 6.82, m12 7.01 ->
# 6.82, m16 6.91 -> 6.78; XB 2 alone 6.37 / 6.91 / 6.94 / 6.78 (sweep8, -9). DEF 1 on the pooler, qkv_gate and
# unpooler plans lost 1-24% and XB 2 spilled there (sweep5, -6, -8). o at 2-8 tokens: the m1 plan (one 8-token
# B tile) instead of tiny_l12, o m8 6.59 -> 6.40 us, m2 6.53 -> 6.37, m7 6.62 -> 6.46 (profiles/bfgate-o8-sweep1.txt).
GV_MAX_M = 32
_GV_PLANS = {
    ("pooler", 4096, 1): (1, 1, 1, 16, 8, 1, 1, 1, 1, 0, 1, 1),  # E38: DEF 1, WR 1, XB 1; E100: + LO 1
    ("pooler", 4096, 8): (1, 1, 1, 16, 8, 1, 1, 1, 1, 0, 1, 1),  # E38 cand_both; E100: + LO 1
    ("o", 8192, 1): (1, 2, 4, 8, 2, 1, 2, 1, 1, 0, 1),
    ("o", 8192, 8): (1, 2, 4, 8, 2, 1, 2, 1, 1, 0, 1),
    ("o", 8192, 16): (2, 1, 4, 4, 4, 1, 2, 1, 1, 0, 1),  # E28 wr4m1: WR 4, MINB 1
    ("qkv_gate", 2304, 16): (2, 1, 1, 4, 8, 4, 2, 6, 1, 0, 1),  # E27 v12: DEF 1 + XB 2 on the unrolled DEF loop
    ("qkv_gate", 2304, 32): (4, 1, 1, 4, 8, 4, 4, 5, 1, 0, 0),  # t77-gvroll: XB 1 -> 4 (rolling x at m32, XB 1 below)
    ("pooler", 4096, 32): (4, 1, 1, 8, 16, 1, 0, 1, 2, 3, 0, 1),  # E97: + LO (lane-own escapes; 0 = the walk)
    ("unpooler", 8192, 32): (4, 1, 1, 8, 8, 1, 0, 2, 2, 0, 0),  # E97: LO 1 lost 0.46-0.67 us here (sc)
}
GV_ESC_CAP = 32


def _gv_lo_pack(packed, ku):
    """E97: _gv_pack's (DEF 0) escape lists in gv_kernel's LO 1 form, same bytes. In a warp slot whose lanes each hold
    at most 2 entries, word [slot][lane] holds the lane's own entries as two 16-bit halves, the earlier k step in bits
    31:16, each step << 12 | where << 7 | value, where = w << 2 | byte: dec8's sum word w = 2 (reg / 4) + reg % 4 / 2
    and its byte 2 (reg % 2) + half (none: 0xff80; a value is never 0, as an escape's exponent bits differ from b7).
    Any other slot keeps its list with word 31 = 0xff000000, which gv_kernel walks by ballot. Returns None when
    KU > 16 or such a slot holds 32 entries; raises unless the words list exactly the entries of _gv_pack's lists."""
    if packed is None or ku > 16:
        return None
    wp, esc, base4 = packed
    g = esc.shape[0]
    e = esc.to(torch.int64) & 0xFFFFFFFF
    used = e != 0xFFFFFFFF
    slot = torch.arange(g, device=e.device)[:, None].expand_as(e)[used]
    ent = e[used]
    step, lane, reg, half, val = ent >> 18, (ent >> 13) & 31, (ent >> 8) & 31, (ent >> 7) & 1, ent & 0x7F
    if ent.numel() and (int(val.min()) == 0 or int(step.max()) >= ku or int(reg.max()) > 15):
        raise RuntimeError("gv lo: unexpected escape entry")
    sl = slot * 32 + lane
    ovf = (torch.bincount(sl, minlength=g * 32).view(g, 32) > 2).any(1)
    if bool((used.sum(1)[ovf] > 31).any()):
        return None
    keep = ~ovf[slot]
    where = (2 * (reg // 4) + reg % 4 // 2) << 2 | 2 * (reg % 2) + half
    h = (step << 12 | where << 7 | val)[keep]
    slk, stk = sl[keep], step[keep]
    srt = torch.argsort(slk * 16 + stk, stable=True)
    slk, h = slk[srt], h[srt]
    rank = torch.arange(slk.numel(), device=e.device) - torch.searchsorted(slk, slk)
    words = torch.full((g * 32, 2), 0xFF80, dtype=torch.int64, device=e.device)
    words[slk, rank] = h
    out = (words[:, 0] << 16 | words[:, 1]).view(g, 32)
    out[ovf] = e[ovf]
    out[ovf, 31] = 0xFF000000
    # rebuild the entry set as gv_kernel reads the words and check it against the lists
    isovf = out[:, 31] == 0xFF000000
    hs = torch.stack([out >> 16, out & 0xFFFF], -1)[~isovf]  # [slots][32][2]
    hsl = (torch.arange(g, device=e.device)[~isovf][:, None] * 32 + torch.arange(32, device=e.device))[..., None]
    hsl = hsl.expand_as(hs)
    live = (hs & 0x7F) != 0
    if bool((hs[~live] != 0xFF80).any()):
        raise RuntimeError("gv lo: a none half is not 0xff80")
    hv, hsl = hs[live], hsl[live]
    wh = (hv >> 7) & 31
    back = ((hv >> 12) << 18 | (hsl % 32) << 13 | (4 * (wh >> 3) + 2 * ((wh >> 2) & 1) + ((wh >> 1) & 1)) << 8 |
            (wh & 1) << 7 | (hv & 0x7F))
    oe = out[isovf][:, :31]
    osl = torch.arange(g, device=e.device)[isovf][:, None].expand_as(oe)
    ou = oe != 0xFFFFFFFF
    got_s, got_e = torch.cat([hsl // 32, osl[ou]]), torch.cat([back, oe[ou]])
    key = lambda s, x: torch.sort(s * (1 << 32) + x).values
    if not torch.equal(key(got_s, got_e), key(slot, ent)) or not torch.equal(isovf, ovf):
        raise RuntimeError("gv lo: the lane-own words do not list the escapes exactly")
    out = torch.where(out >= 1 << 31, out - (1 << 32), out).to(torch.int32).contiguous()
    print(f"gv lo: {int(keep.sum())} lane-own entries, {int(ovf.sum())} of {g} slots keep their list")
    return wp, out, base4


def _gv_def_lo_pack(packed):
    """E100: _gv_pack's DEF 1 lists in gv_kernel's LO 1 form, same bytes. The entries of quad g (lane / 4 == g: rows g
    and g + 8 of the slot's tile) take words 4 g, 4 g + 1, .. in list order, each si << 26 | over << 24 | dbl << 23 |
    lane % 4 << 21 | value << 16 | bits(w) (dbl: the quad's next entry has the same step; over: the quad holds more than
    2), unused -1. Returns None when a quad holds more than 4 entries or more than 2 at one step; raises unless the
    words, read as gv_kernel reads them, list exactly _gv_pack's entries in each quad's list order."""
    if packed is None:
        return None
    wp, esc, base4 = packed
    g = esc.shape[0]
    dev = esc.device
    e = esc.to(torch.int64) & 0xFFFFFFFF
    used = e != 0xFFFFFFFF
    slot = torch.arange(g, device=dev)[:, None].expand_as(e)[used]
    ent = e[used]  # slot-major, list order
    step, lane = ent >> 26, (ent >> 21) & 31
    quad = slot * 8 + lane // 4
    nq = torch.bincount(quad, minlength=g * 8)
    if ent.numel() and (int(nq.max()) > 4 or int(torch.bincount(quad * 32 + step).max()) > 2):
        return None
    srt = torch.argsort(quad, stable=True)  # list order within a quad
    qs, es, ss = quad[srt], ent[srt], step[srt]
    rank = torch.arange(qs.numel(), device=dev) - torch.searchsorted(qs, qs)
    dbl = torch.zeros_like(qs)
    dbl[:-1] = ((qs[1:] == qs[:-1]) & (ss[1:] == ss[:-1])).to(torch.int64)
    over = (nq[qs] > 2).to(torch.int64)
    word = ss << 26 | over << 24 | dbl << 23 | (es & 0x7FFFFF)  # lane % 4, value, bits(w)
    out = torch.full((g * 8, 4), 0xFFFFFFFF, dtype=torch.int64, device=dev)
    out[qs, rank] = word
    out = out.view(g, 32)
    # rebuild the lists as gv_kernel reads the words: quad by quad, word by word, and check them
    w = out.view(-1)
    live = w != 0xFFFFFFFF
    at = torch.arange(w.numel(), device=dev)[live]
    wl = w[live]
    q2, t2 = at // 4, at % 4
    if not torch.equal(q2, qs) or not torch.equal(t2, rank):
        raise RuntimeError("gv def lo: the words are not packed from word 4 g of each quad")
    back = (wl >> 26) << 26 | ((q2 % 8) * 4 + ((wl >> 21) & 3)) << 21 | (wl & 0x1FFFFF)
    ok = torch.equal(back, es) and bool(((wl >> 25) & 1 == 0).all())
    ok = ok and torch.equal((wl >> 24) & 1, (torch.bincount(q2, minlength=g * 8)[q2] > 2).to(torch.int64))
    nd = torch.zeros_like(wl)
    nd[:-1] = ((q2[1:] == q2[:-1]) & ((wl[1:] >> 26) == (wl[:-1] >> 26))).to(torch.int64)
    ok = ok and torch.equal((wl >> 23) & 1, nd)
    ok = ok and bool(((q2[1:] != q2[:-1]) | ((wl[1:] >> 26) >= (wl[:-1] >> 26))).all())
    if not ok:
        raise RuntimeError("gv def lo: the lane-own words do not list the escapes exactly")
    out = torch.where(out >= 1 << 31, out - (1 << 32), out).to(torch.int32).contiguous()
    print(f"gv def lo: {int(live.sum())} entries in {int((nq > 0).sum())} quads, {int((nq > 2).sum())} past 2")
    return wp, out, base4

def _gv_units(w):
    """The BF16 bits of W [n, K] (int32) as mma.m16n8k16 A fragments [n/16][K/64][lane][32 values]: lane 4g + t,
    value 8q + 4p + 2h + e holds W[16 u + 8h + g][64 c + 16t + 4q + 2p + e]."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)


def _gv_order(r, c, wr, wk, ku, splits, device):
    """[KU][G] unit index (row tile * c + 64-k step) of k step si of warp gw = (by GX + bx) WR WK + wk WR + wr
    (GX = r / WR): row tile bx WR + wr, step (by WK + wk) KU + si."""
    nw, gx = wr * wk, r // wr
    gw = torch.arange(gx * splits * nw, device=device)
    cta, w = gw // nw, gw % nw
    tile = (cta % gx) * wr + w % wr
    step = ((cta // gx) * wk + w // wr) * ku
    return tile * c + step + torch.arange(ku, device=device)[:, None]


def _gv_pack(w, wr, wk, ku, splits, deferred=False):
    """The 12-bit form of W [n, K] for gv_kernel at one launch geometry: (units uint8 [KU][G][3 planes][32 lanes]
    [16], escapes int32 [G][GV_ESC_CAP], base4), or None when some warp's K range holds more than GV_ESC_CAP
    out-of-window weights. Window b7 and code words as in _l12_pack; an escape keeps its sign and low byte, d = 0,
    and its entry carries the exponent bits XOR b7 (deferred: the weight's BF16 bits, for gv_kernel's DEF mode).
    Raises unless the kernel's decode and escape steps rebuild W bit for bit."""
    n, k = w.shape
    r, c = n // 16, k // 64
    assert n % (16 * wr) == 0 and k == splits * wk * ku * 64 and ku < (32 if deferred else 1 << 13), "gv: bad geometry"
    u = _gv_units(w)
    hi7 = (u >> 8) & 0x7F
    b7 = int(torch.bincount(hi7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    d = hi7 - b7
    inw = (d >= 0) & (d <= 7)
    d = torch.where(inw, d, torch.zeros_like(d)).view(r, c, 32, 4, 2, 4)  # [..., code word q, half h, byte j]
    s = (u >> 15).view(r, c, 32, 4, 2, 4)                                  # holds value 8q + 4h + j
    code = s[..., 0, :] << 7 | d[..., 1, :] << 4 | s[..., 1, :].roll(1, -1) << 3 | d[..., 0, :]
    lo = (u & 0xFF).to(torch.uint8)
    units = torch.stack([lo[..., :16], lo[..., 16:], code.to(torch.uint8).view(r, c, 32, 16)], 2)
    order = _gv_order(r, c, wr, wk, ku, splits, w.device)
    g = order.shape[1]
    wp = units.view(r * c, 1536)[order.flatten()].contiguous().view(-1)
    pos = torch.empty(r * c, dtype=torch.long, device=w.device)
    pos[order.flatten()] = torch.arange(r * c, device=w.device)  # unit -> si G + gw
    # the escapes' flat indices [unit][lane][value], in order (a stable sort keeps it)
    esc_at = torch.argsort((~inw).flatten().to(torch.int8), descending=True, stable=True)[: int((~inw).sum())]
    el, ev = esc_at // 32 % 32, esc_at % 32
    at = pos[esc_at // 1024]
    gw, si = at % g, at // g
    if gw.numel() and int(torch.bincount(gw, minlength=g).max()) > GV_ESC_CAP:
        return None
    srt = torch.argsort(gw * ku + si, stable=True)
    gs = gw[srt]
    slot = torch.arange(gs.numel(), device=w.device) - torch.searchsorted(gs, gs)
    if deferred:
        entry = si[srt] << 26 | el[srt] << 21 | ev[srt] << 16 | u.flatten()[esc_at][srt]
    else:
        entry = (si[srt] << 18 | el[srt] << 13 | (ev[srt] // 2) << 8 | (ev[srt] % 2) << 7 |
                 (hi7.flatten()[esc_at][srt] ^ b7))
    esc = torch.full((g, GV_ESC_CAP), -1, dtype=torch.int32, device=w.device)
    esc[gs, slot] = entry.to(torch.int32)
    base4 = b7 * 0x01010101
    if not torch.equal(_gv_unpack(wp, esc, base4, order, r, c, deferred), u):
        raise RuntimeError("gv: the packed weights do not rebuild W bit for bit")
    return wp, esc, base4


def _gv_unpack(wp, esc, base4, order, r, c, deferred=False):
    """The BF16 bits of W (int32 [n/16][K/64][lane][value]) rebuilt from _gv_pack's stream by dec8's integer
    steps, then the escape entries' XORs (deferred: their bits, once the decoded placeholder is checked to be the
    sign | b7 | low byte that gv_kernel's DEF correction subtracts)."""
    units = torch.empty((r * c, 1536), dtype=torch.uint8, device=wp.device)
    units[order.flatten()] = wp.view(-1, 1536)
    p = units.view(r, c, 3, 32, 16).to(torch.int64)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], -1)
    cw = p[:, :, 2].reshape(r, c, 32, 4, 4)
    word = cw[..., 0] | cw[..., 1] << 8 | cw[..., 2] << 16 | cw[..., 3] << 24
    ha = (word & 0x87878787) + base4
    hb = ((word >> 4 | word << 28) & 0x87878787) + base4
    sh = torch.arange(0, 32, 8, device=wp.device)
    hi = torch.stack([ha[..., None] >> sh & 0xFF, hb[..., None] >> sh & 0xFF], -2)  # value 8q + 4h + j
    u = hi.reshape(r, c, 32, 32) << 8 | lo
    e = esc.view(-1).to(torch.int64) & 0xFFFFFFFF
    gw = torch.arange(e.numel(), device=wp.device) // esc.shape[1]
    used = e != 0xFFFFFFFF
    e, gw = e[used], gw[used]
    if deferred:
        unit = order[e >> 26, gw]
        at = (unit // c, unit % c, (e >> 21) & 31, (e >> 16) & 31)
        bits = e & 0xFFFF
        if not torch.equal(u[at], (bits & 0x80FF) | (base4 & 0xFF) << 8):
            raise RuntimeError("gv: an escape does not decode to its placeholder sign | b7 | low byte")
        u[at] = bits
    else:
        unit = order[e >> 18, gw]
        u[unit // c, unit % c, (e >> 13) & 31, 2 * ((e >> 8) & 31) + ((e >> 7) & 1)] ^= (e & 0x7F) << 8
    return u.to(torch.int32)


def _hilo_pack(w):
    """The FP32 router as SGLang's BF16 hi + lo split (hi = bf16(w), lo = bf16(w - hi)), laid out
    for tiny_hilo: [n/2][K/64][lane][hi 4, lo 4] with lane = 4 (4b + 2a + r) + c holding row 2p + r,
    k = 64q + 32a + 8c + 4b + 0..3."""
    n, k = w.shape
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)

    def order(t):  # (p, r, q, a, c, b, i) -> (p, q, b, a, r, c, i)
        return t.reshape(n // 2, 2, k // 64, 2, 4, 2, 4).permute(0, 2, 5, 3, 1, 4, 6)
    return torch.cat([order(hi), order(lo)], dim=-1).contiguous()


def _tiny_weight(layer, w, n, plan):
    """The weight arguments one whole-row plan passes: the hi/lo pack, the 12-bit planes, the
    step-major pack, or W itself."""
    if layer == "router":
        return (_hilo_pack(w) if len(plan) == 5 else w,)
    if plan[6] == 2:
        return _l12_pack(w, n)
    return (_tiny_pack(w, n) if plan[6] else w,)


# pooler 116-128 and qkv_gate 113-128 tokens: swap-AB wgmma, one token tile of T = 128.
#   W       prepare() repacks W losslessly into units of R rows x 64 k (R = 64 WR), each one
#           contiguous R x 128-byte chunk, row tile major then k step, the 16-byte group g of
#           row r stored at group g ^ (r % 8) (the 128-byte swizzle wgmma reads).
#   x       a 2D tensor map over the call's x, box [T tokens, 64 k], 128-byte swizzle; tokens
#           past m are zero-filled. Every consumer warpgroup of a CTA reads the same x stage.
#   rings   the weight units and the x boxes stream through separate shared-memory rings (SW
#           and SX stages), each fed by its own producer warp (one lane issues every copy), so
#           each ring runs as far ahead as it has room; weights load with an L2 evict-first
#           policy (read once), x with evict-last (every row tile re-reads it).
#   CTA     WR x WT consumer warpgroups. Warpgroup (wr, wt) issues wgmma m64n(T/WT)k16 for
#           weight rows [64 wr, 64 wr + 64) of the tile and tokens [wt T/WT, (wt + 1) T/WT):
#           A = weight unit, B = x box, both K-major in shared memory.
#   reduce  the S K splits of a tile form a cluster. Split 0 owns the tile and takes E more k
#           steps than the others, so they finish first and st.async their whole FP32
#           accumulators (same thread slot, no layout change) into split 0's shared memory
#           while it still runs; split 0 waits on an mbarrier for the bytes, sums the S partials
#           in split order (deterministic) and stores BF16. No global scratch, counters or atomics.
#   store   stmatrix .trans writes the BF16 tile into the drained rings as [T tokens][64 rows]
#           boxes in the 128-byte swizzle, which a 2D tensor map over the call's output stores
#           (rows past m are not written).
def _wgmma_src(n):
    """wgmma.m64n{n}k16, FP32 += BF16 x BF16, A and B from shared memory, both K-major."""
    nd = n // 2
    regs = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return (f"template <> __device__ __forceinline__ void wgmma_n<{n}>(float (&d)[{nd}], uint64_t a, uint64_t b) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 2}, 0;\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
            f'%{nd}, %{nd + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
            f"               : {outs}\n"
            f'               : "l"(a), "l"(b), "r"(1));\n'
            "}\n")


_BIG_DECL = r"""
void big_bf16(at::Tensor x, at::Tensor wp, at::Tensor out, int64_t plan);
void ol_bf16(at::Tensor x, at::Tensor wp, at::Tensor out, int64_t plan);
void qb_bf16(at::Tensor x, at::Tensor wp, at::Tensor out, int64_t plan);
void rwide(at::Tensor x, at::Tensor wp, at::Tensor out, int64_t plan);
"""
_BIG_HEAD = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 "selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
// L2 policies: the weights stream through once (evict first); every row tile re-reads x (evict last).
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t l2_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
// qb_kernel's weight units stream faster at evict normal than evict first (profiles/t45-qb-summary.txt).
__device__ __forceinline__ uint64_t l2_evict_normal() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1,
                                            uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2,
                                            uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol)
               : "memory");
}
// Four 8 x 8 BF16 blocks of an MMA accumulator fragment into shared memory, transposed: lanes
// 8 i .. 8 i + 7 give the row addresses of block i.
__device__ __forceinline__ void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// Two such blocks: lanes 0 .. 15 give the row addresses.
__device__ __forceinline__ void stmatrix_x2_trans(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" :: "r"(addr), "r"(r0), "r"(r1)
               : "memory");
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(reinterpret_cast<uint64_t>(map)), "r"(src), "r"(c0), "r"(c1) : "memory");
}
// Shared-memory matrix descriptor, K-major with 128-byte swizzle: start address >> 4, leading
// offset unused, stride 1024 B between 8-row groups, layout type 1.
__device__ __forceinline__ uint64_t gmma_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int F>
__device__ __forceinline__ void reg_fence(float (&d)[F]) {
#pragma unroll
  for (int i = 0; i < F; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t local, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(local), "r"(rank));
  return r;
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
// 16 bytes into another CTA's shared memory; their arrival completes 16 bytes of that CTA's mbarrier.
__device__ __forceinline__ void st_async_v4(uint32_t remote, uint32_t remote_bar, float a, float b, float c, float d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(remote), "f"(a), "f"(b), "f"(c), "f"(d), "r"(remote_bar) : "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_n(float (&d)[N / 2], uint64_t a, uint64_t b);
"""
_BIG_CU = r"""
template <int WR, int WT, int T, int SW, int SX, int S, int E>
struct Big {
  static constexpr int NWG = WR * WT, R = 64 * WR, TW = T / WT, G = TW / 8, FR = TW / 2;
  static constexpr int NT = 128 * NWG, THREADS = NT + 64;
  static constexpr int WB = R * 128, XB = T * 128;
  static constexpr int XRING = SW * WB;                   // the x ring follows the weight ring
  static constexpr int RING = XRING + SX * XB;
  static constexpr int OUTB = WR * T * 128;               // the staged BF16 tile, in the drained rings
  static constexpr int RED = RING > OUTB ? RING : OUTB;   // split 0's partial slots start here
  static constexpr int SLOT = NT * FR * 4;                // one split's FP32 accumulators
  static constexpr int SMEM = RED + (S - 1) * SLOT + 1024;
  static_assert(WB % 1024 == 0 && XB % 1024 == 0 && T % WT == 0 && TW % 16 == 0 && TW <= 256, "big: bad tile");
  static_assert(S <= 8 && SMEM <= 227 * 1024, "big: bad split or shared memory");
};

// C accumulator chains: with C = 2 the even and odd k16 steps accumulate into separate registers
// (two independent wgmma chains per warp), summed after the main loop.
template <int WR, int WT, int T, int SW, int SX, int S, int E, int C>
__global__ void __launch_bounds__(Big<WR, WT, T, SW, SX, S, E>::THREADS, 1)
big_kernel(const __grid_constant__ CUtensorMap xm, const __grid_constant__ CUtensorMap om,
           const unsigned char* __restrict__ wp, int M, int KS, int RT) {
  using P = Big<WR, WT, T, SW, SX, S, E>;
  constexpr int NT = P::NT, R = P::R, TW = P::TW, G = P::G, FR = P::FR, WB = P::WB, XB = P::XB;
  extern __shared__ unsigned char sm_raw[];
  __shared__ __align__(8) uint64_t bars[2 * SW + 2 * SX + 1];
  const uint32_t sb = (smem_u32(sm_raw) + 1023u) & ~1023u, xb0 = sb + P::XRING;
  unsigned char* const sbp = sm_raw + (sb - smem_u32(sm_raw));
  const uint32_t wfull0 = smem_u32(&bars[0]), wempty0 = smem_u32(&bars[SW]);
  const uint32_t xfull0 = smem_u32(&bars[2 * SW]), xempty0 = smem_u32(&bars[2 * SW + SX]);
  const uint32_t red_bar = smem_u32(&bars[2 * SW + 2 * SX]);
  const int tid = threadIdx.x;
  const int s = S > 1 ? (int)cluster_rank() : 0;  // the cluster is the S splits of one tile
  const int cid = blockIdx.x / S, rt = cid % RT, tt = cid / RT;
  const int row0 = rt * R, tok0 = tt * T;
  const int nr = (KS - E) / S, n0 = KS - (S - 1) * nr;  // split 0 takes the remainder and E more
  const int k0 = s == 0 ? 0 : n0 + (s - 1) * nr, nk = s == 0 ? n0 : nr;
  if (tid == 0) {
    for (int i = 0; i < SW; ++i) {
      mbar_init(wfull0 + 8 * i, 1);
      mbar_init(wempty0 + 8 * i, 4 * P::NWG);
    }
    for (int i = 0; i < SX; ++i) {
      mbar_init(xfull0 + 8 * i, 1);
      mbar_init(xempty0 + 8 * i, 4 * P::NWG);
    }
    if (S > 1 && s == 0) {
      mbar_init(red_bar, 1);
      mbar_expect_tx(red_bar, (uint32_t)((S - 1) * P::SLOT));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  // Thread NT streams the weights, thread NT + 32 the x boxes; each runs ahead of its own ring.
  if (tid >= NT) {
    if (tid == NT) {
      const unsigned char* src = wp + ((size_t)rt * KS + k0) * WB;
      const uint64_t pol = l2_evict_first();
      for (int i = 0; i < nk; ++i) {
        const int st = i % SW;
        if (i >= SW) mbar_wait(wempty0 + 8 * st, ((i / SW) - 1) & 1);
        mbar_expect_tx(wfull0 + 8 * st, WB);
        bulk_load(sb + st * WB, src + (size_t)i * WB, WB, wfull0 + 8 * st, pol);
      }
    } else if (tid == NT + 32) {
      asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xm)) : "memory");
      const uint64_t pol = l2_evict_last();
      for (int i = 0; i < nk; ++i) {
        const int st = i % SX;
        if (i >= SX) mbar_wait(xempty0 + 8 * st, ((i / SX) - 1) & 1);
        mbar_expect_tx(xfull0 + 8 * st, XB);
        tma_load_2d(xb0 + st * XB, &xm, xfull0 + 8 * st, (k0 + i) * 64, tok0, pol);
      }
    }
    return;
  }
  const int wg = tid >> 7, wr = wg % WR, wt = wg / WR, lane = tid & 31, q = (tid >> 5) & 3;
  float acc[FR], acc1[C == 2 ? FR : 1];
#pragma unroll
  for (int e = 0; e < FR; ++e) acc[e] = 0.f;
  if constexpr (C == 2) {
#pragma unroll
    for (int e = 0; e < FR; ++e) acc1[e] = 0.f;
  }
  for (int i = 0; i < nk; ++i) {
    const int sw = i % SW, sx = i % SX;
    mbar_wait(wfull0 + 8 * sw, (i / SW) & 1);
    mbar_wait(xfull0 + 8 * sx, (i / SX) & 1);
    const uint32_t a = sb + sw * WB + wr * 8192, b = xb0 + sx * XB + wt * TW * 128;
    reg_fence(acc);
    if constexpr (C == 2) reg_fence(acc1);
    wg_fence();
    if constexpr (C == 2) {
#pragma unroll
      for (int kk = 0; kk < 4; kk += 2) {
        wgmma_n<TW>(acc, gmma_desc(a + kk * 32), gmma_desc(b + kk * 32));
        wgmma_n<TW>(acc1, gmma_desc(a + kk * 32 + 32), gmma_desc(b + kk * 32 + 32));
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_n<TW>(acc, gmma_desc(a + kk * 32), gmma_desc(b + kk * 32));
    }
    wg_commit();
    wg_wait<1>();
    // Free the previous step's stages, unless no load will ever wait for them.
    if (i > 0 && lane == 0) {
      if (i - 1 + SW < nk) mbar_arrive(wempty0 + 8 * ((i - 1) % SW));
      if (i - 1 + SX < nk) mbar_arrive(xempty0 + 8 * ((i - 1) % SX));
    }
  }
  wg_wait<0>();
  reg_fence(acc);
  if constexpr (C == 2) reg_fence(acc1);
  // Nothing to store past m. The branch also keeps ptxas from serializing the wgmma pipeline
  // (C7514), which it does when the BF16 staging below directly follows the last wait.
  if (tok0 >= M) return;
  if constexpr (C == 2) {
#pragma unroll
    for (int e = 0; e < FR; ++e) acc[e] += acc1[e];
  }

  if constexpr (S > 1) {
    if (s != 0) {  // push the partial into split 0 of this tile and leave
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // split 0 armed red_bar
      const uint32_t rbar = mapa(red_bar, 0);
      const uint32_t slot = sb + P::RED + (uint32_t)((s - 1) * P::SLOT);
#pragma unroll
      for (int q4 = 0; q4 < FR / 4; ++q4)
        st_async_v4(mapa(slot + (uint32_t)((q4 * NT + tid) * 16), 0), rbar, acc[4 * q4], acc[4 * q4 + 1],
                    acc[4 * q4 + 2], acc[4 * q4 + 3]);
      return;
    }
    mbar_wait_cluster(red_bar, 0);
    const float4* slots = reinterpret_cast<const float4*>(sbp + P::RED);
#pragma unroll
    for (int s2 = 1; s2 < S; ++s2)
#pragma unroll
      for (int q4 = 0; q4 < FR / 4; ++q4) {
        const float4 p = slots[((s2 - 1) * (FR / 4) + q4) * NT + tid];
        acc[4 * q4] += p.x;
        acc[4 * q4 + 1] += p.y;
        acc[4 * q4 + 2] += p.z;
        acc[4 * q4 + 3] += p.w;
      }
  }
  asm volatile("bar.sync 1, %0;\n" :: "n"(NT) : "memory");  // every warpgroup is past the rings
  {
    // BF16 tile into the drained rings as WR boxes of [T tokens][64 rows], 128-byte rows with the
    // 128-byte swizzle the output tensor map stores from: stmatrix .trans turns each 8 x 8
    // accumulator block (8 weight rows x 8 tokens) into 8 token rows of 16 bytes.
    const int mi = lane >> 3, i8 = lane & 7;
    const uint32_t box = sb + (uint32_t)(wr * T * 128);
#pragma unroll
    for (int j = 0; j < G; j += 2) {
      const int tok = wt * TW + 8 * (j + (mi >> 1)) + i8, chunk = 2 * q + (mi & 1);
      stmatrix_x4_trans(box + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4)),
                        pack_bf16(acc[4 * j], acc[4 * j + 1]), pack_bf16(acc[4 * j + 2], acc[4 * j + 3]),
                        pack_bf16(acc[4 * j + 4], acc[4 * j + 5]), pack_bf16(acc[4 * j + 6], acc[4 * j + 7]));
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // the stores are visible to the TMA unit
  asm volatile("bar.sync 1, %0;\n" :: "n"(NT) : "memory");
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < WR; ++b) tma_store_2d(&om, sb + (uint32_t)(b * T * 128), row0 + 64 * b, tok0);
    asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}

PFN_cuTensorMapEncodeTiled_v12000 tensor_map_encoder() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) ==
                    cudaSuccess && q == cudaDriverEntryPointSuccess && p != nullptr,
                "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// BF16 [rows, cols] row-major, box [box_rows, 64 columns], 128-byte swizzle; rows past `rows`
// read as zero and are not written.
CUtensorMap bf16_map(void* ptr, int64_t rows, int64_t cols, int box_rows, CUtensorMapL2promotion promo) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  TORCH_CHECK(tensor_map_encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, promo,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "big: cuTensorMapEncodeTiled failed");
  return map;
}

template <int WR, int WT, int T, int SW, int SX, int S, int E, int C>
void launch_big(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& out) {
  using P = Big<WR, WT, T, SW, SX, S, E>;
  auto kern = big_kernel<WR, WT, T, SW, SX, S, E, C>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && k % 64 == 0 && (k / 64 - E) / S >= 1 &&
                  x.stride(1) == 1 && x.stride(0) == k && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "big: bad x");
  TORCH_CHECK(n % P::R == 0 && wp.numel() == (int64_t)n * k && out.size(0) == m && out.stride(1) == 1 &&
                  out.stride(0) == n && out.scalar_type() == at::kBFloat16, "big: bad w/out");
  const CUtensorMap xm = bf16_map(x.data_ptr(), m, k, T, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  const CUtensorMap om = bf16_map(out.data_ptr(), m, n, T, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  const int rt = n / P::R, tt = (m + T - 1) / T;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(rt * tt * S));
  cfg.blockDim = dim3(P::THREADS);
  cfg.dynamicSmemBytes = P::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = S;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = S > 1 ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xm, om, reinterpret_cast<const unsigned char*>(wp.data_ptr()), m,
                                    k / 64, rt));
}

// o at 113-128 tokens (ol_kernel; the public NathenFernandes/muse-bf16-proj "olayer" kernel, its
// judged o m=128 config (128, 128, 4, 3, 1, 1)): one CTA per 64 weight rows and BN-token tile,
// over the whole K, no split.
//   ring    ST stages, each the [64 rows x BK k] weights and the x box [BK/64 k blocks][BN tokens][64 k]
//           (one 3D TMA, 128-byte swizzle, tokens past m read as zero), completing one mbarrier per
//           stage. PK = 0: the weights are BK/64 consecutive units of the big_kernel repack (row tile
//           major), one bulk copy. PK = 1: _qb_pack(w, 1)'s step-major units ([k step][row tile]), so
//           at each k step the grid's CTAs read adjacent units; BK/64 bulk copies of one unit each.
//   warps   warpgroup 0 issues wgmma m64n{BN}k16 (A = weight unit, B = x box), keeps one commit
//           group in flight and frees a stage when its group retires; thread 128 (warpgroup 1)
//           refills each freed stage.
//   store   stmatrix .trans stages a 128-byte-swizzled BF16 tile in the drained ring.
//           One TMA store writes the tile; its output map clips tokens past m.
template <int BN, int BK, int ST>
struct Ol {
  static constexpr int AB = 64 * BK * 2, SB = AB + BN * BK * 2, EPI = BN * 128;
  static constexpr int SMEM = (ST * SB > EPI ? ST * SB : EPI) + 1024;
  static_assert(BK % 64 == 0 && BN % 16 == 0 && BN <= 256 && SB % 1024 == 0, "ol: bad tile");
  static_assert(SMEM <= 227 * 1024, "ol: shared memory");
};

template <int BN, int BK, int ST, int PK = 0>
__global__ void __launch_bounds__(256, 1)
ol_kernel(const __grid_constant__ CUtensorMap xm, const __grid_constant__ CUtensorMap om,
          const unsigned char* __restrict__ wp, int KB) {
  using P = Ol<BN, BK, ST>;
  static_assert(PK == 0 || PK == 1, "ol: bad PK");
  constexpr int AB = P::AB, SB = P::SB, KU = BK / 64;
  extern __shared__ unsigned char sm_raw[];
  __shared__ __align__(8) uint64_t bars[2 * ST];
  const uint32_t sb = (smem_u32(sm_raw) + 1023u) & ~1023u;
  const uint32_t full0 = smem_u32(&bars[0]), empty0 = smem_u32(&bars[ST]);
  // E18: the 32-token plan runs only o (K 1024, host check): a compile-time 8 iterations
  constexpr int ITC = BN == 32 ? 1024 / BK : 0;
  const int tid = threadIdx.x, rt = blockIdx.x, tok0 = blockIdx.y * BN, it = ITC ? ITC : KB / KU;
  const unsigned char* const src = wp + (size_t)rt * KB * 8192;  // this row tile's units, k order
  const uint64_t pw = l2_evict_first(), px = l2_evict_last();
  auto load = [&](int i) {
    const uint32_t st = (uint32_t)(i % ST), bar = full0 + 8 * st;
    mbar_expect_tx(bar, SB);
    if constexpr (PK == 1) {
#pragma unroll
      for (int u = 0; u < KU; ++u)
        bulk_load(sb + st * SB + u * 8192, wp + ((size_t)(i * KU + u) * gridDim.x + rt) * 8192, 8192, bar, pw);
    } else {
      bulk_load(sb + st * SB, src + (size_t)i * AB, AB, bar, pw);
    }
    tma_load_3d(sb + st * SB + AB, &xm, bar, 0, tok0, i * KU, px);
  };
  if (tid == 128) {
    for (int i = 0; i < ST; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    for (int i = 0; i < ST && i < it; ++i) load(i);
  }
  __syncthreads();
  if (tid >= 128) {
    if (tid == 128)
      for (int i = ST; i < it; ++i) {
        mbar_wait(empty0 + 8 * (i % ST), ((i / ST) - 1) & 1);
        load(i);
      }
  } else {
    float acc[BN / 2];
#pragma unroll
    for (int e = 0; e < BN / 2; ++e) acc[e] = 0.f;
#pragma unroll (ITC ? ITC : 1)
    for (int i = 0; i < it; ++i) {
      const int st = i % ST;
      mbar_wait(full0 + 8 * st, (i / ST) & 1);
      const uint32_t a = sb + st * SB, b = a + AB;
      reg_fence(acc);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < BK / 16; ++kk)
        wgmma_n<BN>(acc, gmma_desc(a + (kk / 4) * 8192 + (kk % 4) * 32),
                    gmma_desc(b + (kk / 4) * BN * 128 + (kk % 4) * 32));
      wg_commit();
      wg_wait<2>();
      reg_fence(acc);
      // The two newest groups may still read their stages.
      if (i >= 2 && i - 2 + ST < it && tid == 0) mbar_arrive(empty0 + 8 * ((i - 2) % ST));
    }
    wg_wait<0>();
    reg_fence(acc);
    asm volatile("bar.sync 1, 128;\n" ::: "memory");  // every consumer warp is past the ring
    // Accumulator block (8 weight rows x 8 tokens) -> 8 token rows of 16 bytes: lanes 8 i .. 8 i + 7
    // address block i = (tokens 8 (j + i / 2), rows 16 warp + 8 (i % 2)).
    const int lane = tid & 31, mi = lane >> 3, i8 = lane & 7, chunk0 = 2 * (tid >> 5) + (mi & 1);
#pragma unroll
    for (int j = 0; j < BN / 8; j += 2) {
      const int tok = 8 * (j + (mi >> 1)) + i8;
      stmatrix_x4_trans(sb + (uint32_t)(tok * 128 + ((chunk0 ^ (tok & 7)) << 4)),
                        pack_bf16(acc[4 * j], acc[4 * j + 1]),
                        pack_bf16(acc[4 * j + 2], acc[4 * j + 3]), pack_bf16(acc[4 * j + 4], acc[4 * j + 5]),
                        pack_bf16(acc[4 * j + 6], acc[4 * j + 7]));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {
    tma_store_2d(&om, sb, rt * 64, tok0);
    asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}

template <int BN, int BK, int ST, int PK>
void launch_ol(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& out) {
  using P = Ol<BN, BK, ST>;
  auto kern = ol_kernel<BN, BK, ST, PK>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  TORCH_CHECK(BN != 32 || k == 1024, "ol: the 32-token plan takes K 1024");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && k % BK == 0 && x.stride(1) == 1 && x.stride(0) == k &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "ol: bad x");
  TORCH_CHECK(n % 64 == 0 && wp.numel() == (int64_t)n * k && reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0 &&
                  out.size(0) == m && out.stride(1) == 1 && out.stride(0) == n && out.scalar_type() == at::kBFloat16 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "ol: bad w/out");
  // x [m, k] as [k / 64 blocks][m tokens][64 k]: box [BK / 64][BN][64], 128-byte swizzle; tokens
  // past m read as zero.
  CUtensorMap xm;
  cuuint64_t dims[3] = {64, (cuuint64_t)m, (cuuint64_t)(k / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)k * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)BN, (cuuint32_t)(BK / 64)};
  cuuint32_t es[3] = {1, 1, 1};
  TORCH_CHECK(tensor_map_encoder()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "ol: cuTensorMapEncodeTiled failed");
  const CUtensorMap om = bf16_map(out.data_ptr(), m, n, BN, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  kern<<<dim3((unsigned)(n / 64), (unsigned)((m + BN - 1) / BN)), 256, P::SMEM, at::cuda::getCurrentCUDAStream()>>>(
      xm, om, reinterpret_cast<const unsigned char*>(wp.data_ptr()), k / 64);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// qkv_gate at 113-128 tokens (qb_kernel; the public NathenFernandes/muse-bf16-proj "qkvbig"
// kernel, its judged config (64, 36, 128, 3, 8, 539, 5)): swap-AB, one CTA per 64 weight rows,
// TM-token tile and K split; the S splits of a row block form a cluster.
//   ring    ST stages, each the [64 rows x 64 k] weight unit (one 8 KB bulk copy at L2 evict normal from
//           _qb_pack's repack, swizzle applied by the repack) and the [TM tokens x 64 k] x box (2D TMA over the
//           call's x, 128-byte swizzle; tokens past m read as zero), completing one mbarrier per stage;
//           thread 128 (warpgroup 1) refills a stage once all four consumer warps have freed it.
//   mma     warpgroup 0 issues wgmma m64n{TM}k16 (A = weight unit, B = x box) and keeps DEPTH commit
//           groups in flight.
//   reduce  the TM / 8 accumulator columns (8 tokens each) are dealt round-robin to the S splits:
//           each split st.asyncs the columns it does not own into their owner's shared memory (one
//           slot per sender), waits on an mbarrier for its own columns' bytes, and sums the S
//           partials in split order (deterministic). No global scratch, counter or atomic. The
//           reduce and store are instantiated per cluster rank, so the owned-column tests fold away.
//   store   stmatrix .trans stages each owned column as an [8 tokens x 64 rows] box (128-byte
//           swizzle) in its own region past the reduce slots; one TMA tensor store per box (tokens
//           past m are not written).
template <int TM, int S, int ST>
struct Qb {
  static constexpr int WB = 64 * 128, SB = WB + TM * 128, NJ = TM / 8;
  static constexpr int OWN = (NJ + S - 1) / S * 128;  // float4 slots per sender at an owner
  static constexpr int SMEM = ST * SB + (S - 1) * OWN * 16 + OWN * 8 + 1024;  // ring, slots, output boxes
  static_assert(TM % 64 == 0 && TM <= 256 && S >= 2 && S <= 8, "qb: bad tile");
  static_assert(SMEM <= 227 * 1024, "qb: shared memory");
};

template <int R>
struct QbRank {
  static constexpr int value = R;
};
// f(QbRank<rank>{}) for the runtime cluster rank 0 <= rank < S.
template <int S, int R = 0, class F>
__device__ __forceinline__ void qb_by_rank(int rank, F&& f) {
  if constexpr (R < S) {
    if (rank == R)
      f(QbRank<R>{});
    else
      qb_by_rank<S, R + 1>(rank, f);
  }
}

template <int TM, int S, int ST, int DEPTH>
__global__ void __launch_bounds__(256, 1)
qb_kernel(const __grid_constant__ CUtensorMap xm, const __grid_constant__ CUtensorMap om,
          const unsigned char* __restrict__ wp, int KB, int NT) {
  using P = Qb<TM, S, ST>;
  constexpr int WB = P::WB, SB = P::SB, NJ = P::NJ, OWN = P::OWN;
  extern __shared__ unsigned char sm_raw[];
  __shared__ __align__(8) uint64_t bars[2 * ST + 1];
  const uint32_t sb = (smem_u32(sm_raw) + 1023u) & ~1023u, recv = sb + ST * SB;
  const unsigned char* const sbp = sm_raw + (sb - smem_u32(sm_raw));
  const uint32_t full0 = smem_u32(&bars[0]), empty0 = smem_u32(&bars[ST]), red_bar = smem_u32(&bars[2 * ST]);
  const int tid = threadIdx.x, rank = (int)cluster_rank(), rt = blockIdx.x / S, row0 = rt * 64, tok0 = blockIdx.y * TM;
  const int k0 = KB * rank / S, nk = KB * (rank + 1) / S - k0;
  const int own = (NJ + S - 1 - rank) / S * 128;  // float4 slots this split receives from each other split
  const uint64_t pw = l2_evict_normal(), px = l2_evict_last();
  auto load = [&](int i) {
    const uint32_t st = (uint32_t)(i % ST), bar = full0 + 8 * st;
    mbar_expect_tx(bar, SB);
    bulk_load(sb + st * SB, wp + ((size_t)(i * S + rank) * NT + rt) * WB, WB, bar, pw);
    tma_load_2d(sb + st * SB + WB, &xm, bar, (k0 + i) * 64, tok0, px);
  };
  if (tid == 128) {
    // Start the x descriptor fetch while the barriers initialize (+0.5% in-process, t45-qb-var-6/-7).
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xm)) : "memory");
    for (int i = 0; i < ST; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, 4);
    }
    mbar_init(red_bar, 1);
    mbar_expect_tx(red_bar, (uint32_t)((S - 1) * own * 16));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    for (int i = 0; i < ST && i < nk; ++i) load(i);
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  if (tid >= 128) {
    if (tid == 128)
      for (int i = ST; i < nk; ++i) {
        mbar_wait(empty0 + 8 * (i % ST), ((i / ST) - 1) & 1);
        load(i);
      }
    return;
  }
  const int lane = tid & 31;
  float acc[TM / 2];
#pragma unroll
  for (int e = 0; e < TM / 2; ++e) acc[e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int st = i % ST;
    mbar_wait(full0 + 8 * st, (i / ST) & 1);
    const uint32_t a = sb + st * SB, b = a + WB;
    reg_fence(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_n<TM>(acc, gmma_desc(a + kk * 32), gmma_desc(b + kk * 32));
    wg_commit();
    wg_wait<DEPTH>();
    reg_fence(acc);
    // Free the stage of the group that just retired, unless no load will ever wait for it.
    const int done = i - DEPTH;
    if (done >= 0 && done + ST < nk && lane == 0) mbar_arrive(empty0 + 8 * (done % ST));
  }
  wg_wait<0>();
  reg_fence(acc);
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // every split armed its red_bar
  const float4* const slots = reinterpret_cast<const float4*>(sbp + ST * SB);
  const uint32_t stage = recv + (S - 1) * OWN * 16;  // the owned columns' output boxes
  qb_by_rank<S>(rank, [&](auto rank_c) {
    constexpr int R = decltype(rank_c)::value, OWNED = (NJ + S - 1 - R) / S;  // columns R, R + S, ...
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int dst = j % S;
      if (dst != R) {
        const uint32_t slot = recv + (uint32_t)(((R - (R > dst)) * OWN + (j / S) * 128 + tid) * 16);
        st_async_v4(mapa(slot, dst), mapa(red_bar, dst), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2],
                    acc[4 * j + 3]);
      }
    }
    mbar_wait_cluster(red_bar, 0);
    // Owned column c (j = R + S c), box c at stage + 1024 c holding tokens 8 j .. + 7 x rows row0 .. + 63
    // (token t at 128 t, 16-byte chunk q of its rows at q ^ t): lanes 0 .. 7 address tokens t at rows
    // 16 warp .. + 7 (chunk 2 warp), lanes 8 .. 15 the same tokens at rows 16 warp + 8 .. + 15.
    const int t = lane & 7, chunk = 2 * (tid >> 5) + ((lane >> 3) & 1);
#pragma unroll
    for (int c = 0; c < OWNED; ++c) {
      const int j = R + S * c;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int r = 0; r < S; ++r) {
        const float4 p = r == R ? make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3])
                                : slots[(r - (r > R)) * OWN + c * 128 + tid];
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
      }
      stmatrix_x2_trans(stage + (uint32_t)(1024 * c + 128 * t + 16 * (chunk ^ t)), pack_bf16(sum.x, sum.y),
                        pack_bf16(sum.z, sum.w));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // the boxes are visible to the TMA unit
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
    if (tid < OWNED) {
      tma_store_2d(&om, stage + (uint32_t)(1024 * tid), row0, tok0 + 8 * (R + S * tid));
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");  // the box is read before exit
    }
  });
}

template <int TM, int S, int ST, int DEPTH>
void launch_qb(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& out) {
  using P = Qb<TM, S, ST>;
  auto kern = qb_kernel<TM, S, ST, DEPTH>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && k % 64 == 0 && k / 64 >= S && x.stride(1) == 1 &&
                  x.stride(0) == k && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "qb: bad x");
  TORCH_CHECK(n % 64 == 0 && wp.scalar_type() == at::kBFloat16 &&
                  wp.numel() == (int64_t)((k / 64 + S - 1) / S) * S * n * 64 &&
                  wp.is_contiguous() && reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0 &&
                  out.size(0) == m && out.stride(1) == 1 && out.stride(0) == n &&
                  out.scalar_type() == at::kBFloat16 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
              "qb: bad w/out");
  const CUtensorMap xm = bf16_map(x.data_ptr(), m, k, TM, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  const CUtensorMap om = bf16_map(out.data_ptr(), m, n, 8, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(n / 64 * S), (unsigned)((m + TM - 1) / TM));
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = P::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = S;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xm, om, reinterpret_cast<const unsigned char*>(wp.data_ptr()), k / 64,
                                    n / 64));
}

// rwide: the router (SGLang's BF16 hi + lo split of its FP32 weights, FP32 accumulation) at 17-32 and
// 65-256 tokens.
//   W       _rw_pack's [4 row blocks][128 k steps][hi, lo][64 rows][64 k] as a [65536, 64] tensor map,
//           128-row boxes, 128-byte swizzle: one box is a k step's hi and lo units.
//   x       a 2D tensor map over the call's x, box [TM tokens, 64 k]; tokens past m are zero-filled.
//   grid    (4 row blocks x S splits, token tiles of TM); the S K splits of a tile are one cluster,
//           split s taking the k steps [s 128 / S, (s + 1) 128 / S).
//   ring    ST stages of (hi unit, lo unit, x box), one full mbarrier each. PROD = 0: thread 0
//           refills the stage of step i - 1 once all four warps are past step i's wgmma.wait_group 1;
//           PROD = 1: one thread of a second warpgroup streams the ring, every consumer warp freeing
//           a stage on its empty mbarrier.
//   MMA     SW = 1: wgmma m64nBNk16 with A = the hi unit, then the lo unit, B = the x box, into one
//           set of FP32 accumulators. SW = 0 (BN = 64): wgmma m64n128k16 with A = the x box and B =
//           the hi and lo units as one 128-row operand; the halves are added after the main loop.
//   reduce  every rank owns 1/S of the tile: split s st.asyncs rank r's share into rank r's slot s
//           (its own share by a plain store), each rank waits on one mbarrier for the S - 1 remote
//           shares, adds the S slots in split order (deterministic) and stores. No global scratch,
//           counters or atomics.
template <int BN, int S, int ST, int SW, int PROD>
struct Rw {
  static constexpr int TM = SW ? BN : 64;              // tokens per tile
  static constexpr int WB = 64 * 128, XB = TM * 128;   // a 64-row unit, an x box
  static constexpr int SB = 2 * WB + XB;               // a stage: hi unit, lo unit, x box
  static constexpr int KB = 128 / S;                   // k steps per split
  static constexpr int FR = SW ? BN / 2 : 64;          // FP32 accumulators per thread
  static constexpr int NA = SW ? FR : FR / 2;          // of them, the tile's after the hi + lo add
  static constexpr int NV = 64 * BN / 4, OWN = NV / S; // float4 values per tile, per rank
  static constexpr int THREADS = PROD ? 256 : 128;
  static constexpr int SMEM = ST * SB + NV * 16 + 1024;
  static_assert((SW || BN == 64) && (BN == 32 || BN == 64) && 128 % S == 0 && NV % S == 0 && S <= 16 &&
                XB % 1024 == 0 && SMEM <= 227 * 1024, "rwide: bad plan");
};

template <int BN, int S, int ST, int SW, int PROD>
__global__ void __launch_bounds__(Rw<BN, S, ST, SW, PROD>::THREADS, 1)
rwide_kernel(const __grid_constant__ CUtensorMap wm, const __grid_constant__ CUtensorMap xm, float* __restrict__ out,
             int m) {
  using P = Rw<BN, S, ST, SW, PROD>;
  constexpr int WB = P::WB, SB = P::SB, KB = P::KB, FR = P::FR, NA = P::NA, OWN = P::OWN;
  extern __shared__ unsigned char sm_raw[];
  __shared__ __align__(8) uint64_t bars[2 * ST + 1];
  const uint32_t sb = (smem_u32(sm_raw) + 1023u) & ~1023u, slots = sb + ST * SB;
  float4* const slot = reinterpret_cast<float4*>(sm_raw + (slots - smem_u32(sm_raw)));  // [S][OWN]
  const uint32_t full0 = smem_u32(&bars[0]), empty0 = smem_u32(&bars[ST]), red_bar = smem_u32(&bars[2 * ST]);
  const int tid = threadIdx.x, lane = tid & 31;
  const int s = (int)cluster_rank(), rb = (int)blockIdx.x / S, tok0 = (int)blockIdx.y * P::TM, k0 = s * KB;
  const uint64_t pw = l2_evict_first(), px = l2_evict_last();  // created once, not per load
  auto load = [&](int i) {
    const int st = i % ST;
    const uint32_t bar = full0 + 8 * st, dst = sb + st * SB;
    mbar_expect_tx(bar, SB);
    tma_load_2d(dst, &wm, bar, 0, (rb * 128 + k0 + i) * 128, pw);
    tma_load_2d(dst + 2 * WB, &xm, bar, (k0 + i) * 64, tok0, px);
  };
  constexpr int LT = PROD ? 128 : 0;  // the thread that streams the ring
  if (tid == LT) {
    for (int i = 0; i < ST; ++i) {
      mbar_init(full0 + 8 * i, 1);
      if constexpr (PROD) mbar_init(empty0 + 8 * i, 4);
    }
    mbar_init(red_bar, 1);
    mbar_expect_tx(red_bar, (uint32_t)((S - 1) * OWN * 16));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // the TMA unit sees the initialized barriers
    for (int i = 0; i < ST && i < KB; ++i) load(i);
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  if constexpr (PROD) {
    if (tid >= 128) {
      if (tid == LT)
        for (int i = ST; i < KB; ++i) {
          mbar_wait(empty0 + 8 * (i % ST), ((i / ST) - 1) & 1);
          load(i);
        }
      return;
    }
  }
  float acc[FR];
#pragma unroll
  for (int e = 0; e < FR; ++e) acc[e] = 0.f;
  for (int i = 0; i < KB; ++i) {
    const int st = i % ST;
    mbar_wait(full0 + 8 * st, (i / ST) & 1);
    const uint32_t w = sb + st * SB, xs = w + 2 * WB;
    reg_fence(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      if constexpr (SW) {
        wgmma_n<BN>(acc, gmma_desc(w + kk * 32), gmma_desc(xs + kk * 32));
        wgmma_n<BN>(acc, gmma_desc(w + WB + kk * 32), gmma_desc(xs + kk * 32));
      } else {
        wgmma_n<128>(acc, gmma_desc(xs + kk * 32), gmma_desc(w + kk * 32));
      }
    }
    wg_commit();
    wg_wait<1>();
    // step i - 1's MMAs are done: its stage takes step i - 1 + ST
    if (i > 0 && i - 1 + ST < KB) {
      if constexpr (PROD) {
        if (lane == 0) mbar_arrive(empty0 + 8 * ((i - 1) % ST));
      } else {
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
        if (tid == 0) load(i - 1 + ST);
      }
    }
  }
  wg_wait<0>();
  reg_fence(acc);
  if constexpr (!SW) {
#pragma unroll
    for (int e = 0; e < NA; ++e) acc[e] += acc[e + NA];  // the lo rows (N 64-127) onto the hi rows
  }
  // Accumulator float4 j of thread t is tile value v = 128 j + t: M row 16 (t / 32) + (t % 32) / 4 (+ 8
  // for .z, .w), N column 8 j + 2 (t % 4) (+ 1 for .y, .w); rank v / OWN owns it.
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // every rank armed red_bar
  // Only the 128 consumer threads get here. With OWN a multiple of 128 every thread of float4 j has the same
  // owner, j 128 / OWN, a constant per unrolled j (no signed division and branch per j).
  constexpr bool WHOLE = OWN % 128 == 0;
#pragma unroll
  for (int j = 0; j < NA / 4; ++j) {
    const int v = j * 128 + tid;
    const int dst = WHOLE ? j * 128 / OWN : v / OWN, at = s * OWN + (WHOLE ? j * 128 % OWN + tid : v % OWN);
    if (dst == s)
      slot[at] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    else
      st_async_v4(mapa(slots + (uint32_t)(at * 16), (uint32_t)dst), mapa(red_bar, (uint32_t)dst), acc[4 * j],
                  acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
  }
  // With OWN a multiple of 128, thread t's own-share slots (s OWN + t + 128 q) are the ones it stored itself just
  // above, so program order covers them; otherwise another warp stored them and the warps must meet first.
  if constexpr (!WHOLE) asm volatile("bar.sync 1, 128;\n" ::: "memory");
  mbar_wait_cluster(red_bar, 0);
#pragma unroll
  for (int q = 0; q < (OWN + 127) / 128; ++q) {
    const int t = tid + 128 * q;
    if (!WHOLE && t >= OWN) continue;
    float4 sum = slot[t];
#pragma unroll
    for (int r = 1; r < S; ++r) {
      const float4 u = slot[r * OWN + t];
      sum.x += u.x;
      sum.y += u.y;
      sum.z += u.z;
      sum.w += u.w;
    }
    const int v = s * OWN + t, ln = v & 31, mr = ((v & 127) >> 5) * 16 + (ln >> 2), nc = (v >> 7) * 8 + 2 * (ln & 3);
    const float vals[4] = {sum.x, sum.y, sum.z, sum.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int a = mr + 8 * (c >> 1), b = nc + (c & 1);
      const int tok = tok0 + (SW ? b : a), row = rb * 64 + (SW ? a : b);
      if (tok < m) out[(size_t)tok * 256 + row] = vals[c];
    }
  }
}

constexpr CUtensorMapL2promotion l2_promotion(int bytes) {
  return bytes == 64 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
                     : bytes == 128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
}

template <int BN, int S, int ST, int SW, int PROD, int WP, int XP>
void launch_rwide(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& out) {
  using P = Rw<BN, S, ST, SW, PROD>;
  auto kern = rwide_kernel<BN, S, ST, SW, PROD>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    if constexpr (S > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    configured = true;
  }
  const int m = (int)x.size(0);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && x.size(1) == 8192 && x.stride(1) == 1 &&
                  x.stride(0) == 8192 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "rwide: bad x");
  TORCH_CHECK(wp.scalar_type() == at::kBFloat16 && wp.is_contiguous() && wp.numel() == 2 * 256 * 8192 &&
                  out.size(0) == m && out.size(1) == 256 && out.is_contiguous() && out.scalar_type() == at::kFloat,
              "rwide: bad w/out");
  const CUtensorMap wm = bf16_map(wp.data_ptr(), 2 * 256 * 8192 / 64, 64, 128, l2_promotion(WP));
  const CUtensorMap xm = bf16_map(x.data_ptr(), m, 8192, P::TM, l2_promotion(XP));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(4 * S, (unsigned)((m + P::TM - 1) / P::TM));
  cfg.blockDim = dim3(P::THREADS);
  cfg.dynamicSmemBytes = P::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = S;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, wm, xm, reinterpret_cast<float*>(out.data_ptr()), m));
}
}  // namespace
"""


def _big_dispatch(keys, ol_keys, qb_keys, rw_keys):
    """The plan-index switches over big_kernel template keys (WR, WT, T, SW, SX, S, E, C), ol_kernel
    template keys (BN, BK, ST, PK), qb_kernel template keys (TM, S, ST, DEPTH) and rwide_kernel plans
    (BN, S, ST, SW, PROD, WP, XP)."""
    def switch(fn, launcher, fkeys):
        cases = "".join(f"    case {i}: {launcher}<{', '.join(map(str, k))}>(x, wp, out); return;\n"
                        for i, k in enumerate(fkeys))
        return (f"void {fn}(at::Tensor x, at::Tensor wp, at::Tensor out, int64_t plan) {{\n"
                f"  switch (plan) {{\n{cases}  }}\n  TORCH_CHECK(false, \"{fn}: unknown plan\");\n}}\n")
    return (switch("big_bf16", "launch_big", keys) + switch("ol_bf16", "launch_ol", ol_keys) +
            switch("qb_bf16", "launch_qb", qb_keys) + switch("rwide", "launch_rwide", rw_keys))


def _build_big(keys, ol_keys, qb_keys, rw_keys, name="okc_bf16_largem_lb20e24"):
    from torch.utils.cpp_extension import load_inline
    widths = sorted({k[2] // k[1] for k in keys} | {k[0] for k in ol_keys + qb_keys} |
                    {k[0] if k[3] else 128 for k in rw_keys})
    src = (_BIG_HEAD + "".join(_wgmma_src(w) for w in widths) + _BIG_CU +
           _big_dispatch(keys, ol_keys, qb_keys, rw_keys))
    return load_inline(name, _BIG_DECL, cuda_sources=src, functions=["big_bf16", "ol_bf16", "qb_bf16", "rwide"],
                       with_cuda=True, extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"])


def _big_pack(w, r):
    """Lossless unit-major repack: [N/r][K/64][r rows][8 groups of 8 k], the groups of row i
    permuted so physical group p holds logical group p ^ (i % 8); viewed as [N, K]."""
    n, k = w.shape
    t = w.reshape(n // r, r, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    rows = torch.arange(r, device=w.device)
    src = torch.arange(8, device=w.device)[None, :] ^ (rows[:, None] & 7)
    return t[:, :, rows[:, None], src, :].contiguous().view(n, k)


def _qb_pack(w, s):
    """qb_kernel's weights for s K splits: _big_pack(w, 64)'s 8 KB units (64 rows x 64 k, swizzled) as
    [step within split][split][N/64], split r taking the k steps [K/64 r / s, K/64 (r + 1) / s), so the
    units every CTA reads at one step are adjacent. Lossless; the slots of steps a short split lacks are
    zero. Returned flat, ceil(K/64 / s) s N 64 elements."""
    n, k = w.shape
    kb, nt = k // 64, n // 64
    units = _big_pack(w, 64).view(nt, kb, 64 * 64)
    out = torch.zeros((kb + s - 1) // s, s, nt, 64 * 64, dtype=w.dtype, device=w.device)
    for r in range(s):
        k0, k1 = kb * r // s, kb * (r + 1) // s
        out[: k1 - k0, r] = units[:, k0:k1].transpose(0, 1)
    return out.view(-1)


# (layer, n) -> (first m, last m, big_kernel template key (WR, WT, T, SW, SX, S, E, C)). Cold-L2
# graph-replay sweeps on H200 (tune/m256_sweep.py): one 64-row warpgroup per CTA and two K splits
# keep 128 CTAs streaming. Below 116 tokens the zero-filled token rows of the x box slow the x ring
# and cuBLAS(Lt) wins; 129-256 tokens stay on cuBLAS(Lt), which no plan beat (profiles/m256-*.txt;
# judge checks 63c30179, d8d88de5).
_BIG_PLANS = {
    ("pooler", 4096): (116, 128, (1, 1, 128, 8, 8, 2, 6, 1)),
}

# (layer, n) -> inclusive token ranges (first m, last m, ol_kernel template key (BN, BK, ST, PK)), one W repack
# per layer and PK (0: _big_pack's row-tile-major units, 1: _qb_pack(w, 1)'s step-major units, the K-major feed: o
# m128 1.017-1.030 and m32 1.005-1.012 against d6ff96df's PK 0 in paired bundle runs of b00bb999 and e1380b02,
# ledger 2026-10-28T07:56-10:03Z). o at 113-128 tokens: one 128-token tile over 128 row tiles (the olayer config
# (128, 128, 4) judged at 6.89 us for m=128 in job 66d8b007; big_kernel's (1, 1, 128, 8, 8, 1, 0, 2) ran 7.42-7.47 us
# in judge checks 628d5417 and 1ba42b3b), here with eight 64-k stages: o m128 8.03 -> 7.87 us, m127 8.16 -> 8.00, m120
# 8.06 -> 8.00 in cold-L2 graph sweeps
# (profiles/bfgate-o128-plans1.txt, -2.txt). o at 17-32 tokens: one 32-token tile, six 128-k stages, 7.14-7.17 us
# against the Triton kernel's 7.46-7.49 at m=32 in cold-L2 graph sweeps (profiles/bf16-fill-olsmall1.txt, -2.txt).
_OL_PLANS = {
    ("o", 8192): ((17, 32, (32, 128, 6, 1)), (113, 128, (128, 64, 8, 1))),
}

# (layer, n) -> (first m, last m, qb_kernel template key (TM, S, ST, DEPTH)): qkv_gate at 113-128
# tokens, 36 row blocks x 3 K splits = 108 CTAs (the qkvbig config judged at 13.99 us for m=128 in
# job 66d8b007; big_kernel's (1, 1, 128, 6, 6, 3, 6, 1) ran 14.76-15.23 us in judge checks 1ba42b3b
# and 628d5417). The rank-specialized TMA-store epilogue and _qb_pack's step-major units at evict normal (t-0045)
# run m=128 1.045x as fast as d6ff96df's K-major qb (in-process paired cold-L2 graph replays, both load orders, 400
# reps each, profiles/t45-r7-ab1.txt).
_QB_PLANS = {
    ("qkv_gate", 2304): (113, 128, (128, 3, 8, 2)),
}

# cuBLAS on a transposed copy of W (x @ Wt with Wt [K, N] contiguous, a lossless relayout) by layer
# and inclusive token range: the unpooler above 64 tokens (judge checks 63c30179, d8d88de5: m128
# 18.90 / 19.11 against 19.62 us, m256 24.15 / 24.00 against 24.31 us).
_WT_PLANS = {
    "unpooler": (65, 256),
}


# c72: qkv_gate at exactly 256 tokens on a CUTLASS 4.5 sm90 mainloop, compiled against the judge image's
# CUTLASS headers (shipped with FlashInfer). One CTA per 64-token x 72-row output tile: 4 x 32 = 128 CTAs on the
# 132 SMs, the geometry of the pinned nvjet 72x64 algorithm. Warp 0 issues TMA loads of x [m, K] and W [N, K]
# (both K-major, W as stored) into a 13-stage ring (64 x 64 and 72 x 64 BF16 per stage, 128B swizzle); one
# consumer warp group runs 64x72x16 wgmma (FP32 accumulate) with one k-tile in flight, then stages the BF16 tile
# in shared memory and writes it with 16-byte stores. No workspace, counter or atomic. Config: 13 stages.
# Two things a plain CollectiveBuilder build of this tile gets wrong: without CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
# it runs nine 64x8x16 atoms per k step, and its TMA descriptors come from SmemLayoutB(_,_,0), which cute's
# static swizzle-slice check rejects for a 72-row stage; the mainloop below builds them from the single-stage
# layouts instead. CUTLASS's TMA epilogue would split the 72 columns into nine 64x8 stores (gcd(32, 72)); the
# kernel writes the tile itself. Source: tune/t45-c72-mainloop.h, tune/t45-c72-kernel.h (tune/t45-c72-dev.py
# rounds r1-r4, profiles/t45-c72-r*.txt).
CUTLASS_DIR = Path(torch.__file__).resolve().parents[1] / "flashinfer" / "data" / "cutlass"
_C72_DECL = r"""
void c72_bf16(at::Tensor x, at::Tensor w, at::Tensor out);
"""
_C72_CU = r"""#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED 1
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cuda.h>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/util/packed_stride.hpp"
// CUTLASS 4.5 sm90 TMA warp-specialized SS mainloop (cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp)
// with two changes, for tiles whose operand stage is not a multiple of the 128B-swizzle period in cute's
// static slice check (a 72-row K-major B stage: 9 row blocks of 8, 4608 elements):
//  1. The TMA descriptors are built from the single-stage smem layouts (tile_to_shape of the atom on the
//     (rows, K) tile) instead of slicing stage 0 out of the swizzled multi-stage layout. cute's
//     slice_and_offset composes the byte-unit swizzle projection with the element-unit stage and row-block
//     modes and rejects 4608 / 9 statically ("Stride/Shape Divisibility Condition"); the stage base 9216 B is
//     a multiple of the 1024 B SW128 period, so the layout itself is valid for TMA and wgmma.
//  2. Optional padding of the B stage stride by PadB rows (stage stride (TN + PadB) * TK elements).
// Everything else (pipeline, producer/consumer protocol, K_PIPE_MMAS = 1) is the stock collective.
#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/numeric_types.h"
#include "cutlass/pipeline/pipeline.hpp"
#include "cute/arch/cluster_sm90.hpp"
#include "cute/arch/copy_sm90.hpp"
#include "cute/algorithm/functional.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/numeric/arithmetic_tuple.hpp"
#include "cutlass/gemm/collective/collective_mma_decl.hpp"

namespace okc72 {
template <int Stages_, class ClusterShape_, class KernelSchedule, int PadB_ = 0, int PipeMmas_ = 1, int EarlyRelease_ = 0,
          int PrefetchDist_ = 0, int PrefetchOps_ = 0>
struct MainloopC72 {
  constexpr static int Stages = Stages_;
  constexpr static int PadB = PadB_;
  constexpr static int PipeMmas = PipeMmas_;
  constexpr static int EarlyRelease = EarlyRelease_;
  // TMA L2 prefetch (cp.async.bulk.prefetch.tensor) of k-tile i + PrefetchDist when k-tile i's stage load
  // issues; PrefetchOps bit 0: B, bit 1: A.
  constexpr static int PrefetchDist = PrefetchDist_;
  constexpr static int PrefetchOps = PrefetchOps_;
  using ClusterShape = ClusterShape_;
  using ArchTag = cutlass::arch::Sm90;
  using Schedule = KernelSchedule;
};
}  // namespace okc72

namespace cutlass::gemm::collective {
using namespace cute;

template <int Stages, class ClusterShape, class KernelSchedule, int PadB, int PipeMmas, int EarlyRelease, int PrefetchDist,
          int PrefetchOps, class TileShape_,
          class ElementA_, class StrideA_, class ElementB_, class StrideB_, class TiledMma_, class GmemTiledCopyA_,
          class SmemLayoutAtomA_, class SmemCopyAtomA_, class TransformA_, class GmemTiledCopyB_,
          class SmemLayoutAtomB_, class SmemCopyAtomB_, class TransformB_>
struct CollectiveMma<okc72::MainloopC72<Stages, ClusterShape, KernelSchedule, PadB, PipeMmas, EarlyRelease, PrefetchDist, PrefetchOps>,
                     TileShape_, ElementA_,
                     StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_,
                     TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
  using DispatchPolicy = okc72::MainloopC72<Stages, ClusterShape, KernelSchedule, PadB, PipeMmas, EarlyRelease, PrefetchDist, PrefetchOps>;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using ArchTag = typename DispatchPolicy::ArchTag;
  using CtaShape_MNK = decltype(shape_div(TileShape{}, ClusterShape{}));
  using MainloopPipeline = cutlass::PipelineTmaAsync<DispatchPolicy::Stages>;
  using PipelineState = cutlass::PipelineState<DispatchPolicy::Stages>;
  using PipelineParams = typename MainloopPipeline::Params;
  static constexpr int NumProducerThreadEvents = 1;

  static_assert(cute::rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert(cute::rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert(not ::cutlass::gemm::detail::is_major<0, StrideA>() and not ::cutlass::gemm::detail::is_major<0, StrideB>(),
                "K-major A and B only");

  using SmemLayoutAStage = decltype(tile_to_shape(SmemLayoutAtomA{}, make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}))));
  using SmemLayoutBStage = decltype(tile_to_shape(SmemLayoutAtomB{}, make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}))));
  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{}, make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
  static constexpr int StageStrideB = (size<1>(TileShape{}) + PadB) * size<2>(TileShape{});
  using SmemLayoutB = decltype(composition(
      SmemLayoutBStage{}.layout_a(), SmemLayoutBStage{}.offset(),
      make_layout(append(SmemLayoutBStage{}.layout_b().shape(), Int<DispatchPolicy::Stages>{}),
                  append(SmemLayoutBStage{}.layout_b().stride(), Int<StageStrideB>{}))));
  static_assert(StageStrideB % cute::cosize_v<SmemLayoutAtomB> == 0, "B stage base must sit on a swizzle-atom boundary");

  static_assert(DispatchPolicy::Stages >= 2, "Specialization requires Stages set to value 2 or more.");
  static_assert(cute::is_base_of<cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeA>::value &&
                cute::is_base_of<cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeB>::value,
                "MMA atom must source both A and B operand from smem_desc for this mainloop.");
  static_assert(cute::is_same_v<GmemTiledCopyA, SM90_TMA_LOAD> || cute::is_same_v<GmemTiledCopyA, SM90_TMA_LOAD_MULTICAST>,
                "GmemTiledCopy - invalid SM90 TMA copy atom specified.");
  static_assert(cute::is_same_v<GmemTiledCopyB, SM90_TMA_LOAD> || cute::is_same_v<GmemTiledCopyB, SM90_TMA_LOAD_MULTICAST>,
                "GmemTiledCopy - invalid SM90 TMA copy atom specified.");

  using InternalElementA = uint_bit_t<sizeof_bits_v<ElementA>>;
  using InternalElementB = uint_bit_t<sizeof_bits_v<ElementB>>;

  struct SharedStorage {
    struct TensorStorage : cute::aligned_struct<128, _0> {
      cute::array_aligned<typename TiledMma::ValTypeA, cute::cosize_v<SmemLayoutA>, 1024> smem_A;
      cute::array_aligned<typename TiledMma::ValTypeB, cute::cosize_v<SmemLayoutB>, 1024> smem_B;
    } tensors;
    using PipelineStorage = typename MainloopPipeline::SharedStorage;
    PipelineStorage pipeline;
  };
  using TensorStorage = typename SharedStorage::TensorStorage;
  using PipelineStorage = typename SharedStorage::PipelineStorage;

  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    uint32_t mma_promotion_interval = 4;
  };

  struct Params {
    using TMA_A = decltype(make_tma_copy_A_sm90(
        GmemTiledCopyA{}, make_tensor(static_cast<InternalElementA const*>(nullptr), repeat_like(StrideA{}, int32_t(0)), StrideA{}),
        SmemLayoutAStage{}, TileShape{}, ClusterShape{}));
    using TMA_B = decltype(make_tma_copy_B_sm90(
        GmemTiledCopyB{}, make_tensor(static_cast<InternalElementB const*>(nullptr), repeat_like(StrideB{}, int32_t(0)), StrideB{}),
        SmemLayoutBStage{}, TileShape{}, ClusterShape{}));
    TMA_A tma_load_a;
    TMA_B tma_load_b;
    uint32_t tma_transaction_bytes = TmaTransactionBytes;
    uint32_t tma_transaction_bytes_mk = TmaTransactionBytesMK;
    uint32_t tma_transaction_bytes_nk = TmaTransactionBytesNK;
  };

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const& problem_shape, Arguments const& args, void* workspace) {
    (void)workspace;
    auto problem_shape_MNKL = append<4>(problem_shape, 1);
    auto [M, N, K, L] = problem_shape_MNKL;
    auto ptr_A = reinterpret_cast<InternalElementA const*>(args.ptr_A);
    auto ptr_B = reinterpret_cast<InternalElementB const*>(args.ptr_B);
    Tensor tensor_a = make_tensor(ptr_A, make_layout(make_shape(M, K, L), args.dA));
    Tensor tensor_b = make_tensor(ptr_B, make_layout(make_shape(N, K, L), args.dB));
    typename Params::TMA_A tma_load_a = make_tma_copy_A_sm90(GmemTiledCopyA{}, tensor_a, SmemLayoutAStage{}, TileShape{}, ClusterShape{});
    typename Params::TMA_B tma_load_b = make_tma_copy_B_sm90(GmemTiledCopyB{}, tensor_b, SmemLayoutBStage{}, TileShape{}, ClusterShape{});
    return {tma_load_a, tma_load_b, TmaTransactionBytes, TmaTransactionBytesMK, TmaTransactionBytesNK};
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const& problem_shape, [[maybe_unused]] Arguments const& args) {
    constexpr int tma_alignment_bits = 128;
    auto problem_shape_MNKL = append<4>(problem_shape, 1);
    auto [M, N, K, L] = problem_shape_MNKL;
    constexpr int min_a = tma_alignment_bits / cutlass::sizeof_bits<ElementA>::value;
    constexpr int min_b = tma_alignment_bits / cutlass::sizeof_bits<ElementB>::value;
    return cutlass::detail::check_alignment<min_a>(cute::make_shape(M, K, L), StrideA{}) &&
           cutlass::detail::check_alignment<min_b>(cute::make_shape(N, K, L), StrideB{});
  }

  static constexpr int K_PIPE_MAX = DispatchPolicy::Stages;
  static constexpr int K_PIPE_MMAS = DispatchPolicy::PipeMmas;
  static constexpr uint32_t TmaTransactionBytesMK =
      cutlass::bits_to_bytes(size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) * static_cast<uint32_t>(sizeof_bits<ElementA>::value));
  static constexpr uint32_t TmaTransactionBytesNK =
      cutlass::bits_to_bytes(size<0>(SmemLayoutB{}) * size<1>(SmemLayoutB{}) * static_cast<uint32_t>(sizeof_bits<ElementB>::value));
  static constexpr uint32_t TmaTransactionBytes = TmaTransactionBytesMK + TmaTransactionBytesNK;

  CUTLASS_DEVICE
  static void prefetch_tma_descriptors(Params const& mainloop_params) {
    cute::prefetch_tma_descriptor(mainloop_params.tma_load_a.get_tma_descriptor());
    cute::prefetch_tma_descriptor(mainloop_params.tma_load_b.get_tma_descriptor());
  }

  template <class ProblemShape_MNKL>
  CUTLASS_DEVICE auto load_init(ProblemShape_MNKL const& problem_shape_MNKL, Params const& mainloop_params) const {
    using X = Underscore;
    auto [M, N, K, L] = problem_shape_MNKL;
    Tensor mA_mkl = mainloop_params.tma_load_a.get_tma_tensor(make_shape(M, K, L));
    Tensor mB_nkl = mainloop_params.tma_load_b.get_tma_tensor(make_shape(N, K, L));
    Tensor gA_mkl = local_tile(mA_mkl, TileShape{}, make_coord(_, _, _), Step<_1, X, _1>{});
    Tensor gB_nkl = local_tile(mB_nkl, TileShape{}, make_coord(_, _, _), Step<X, _1, _1>{});
    return cute::make_tuple(gA_mkl, gB_nkl);
  }

  template <class TensorA, class TensorB, class KTileIterator, class BlockCoord>
  CUTLASS_DEVICE void load(Params const& mainloop_params, MainloopPipeline pipeline, PipelineState smem_pipe_write,
                           cute::tuple<TensorA, TensorB> const& load_inputs, BlockCoord const& blk_coord,
                           KTileIterator k_tile_iter, int k_tile_count, int thread_idx, uint32_t block_rank_in_cluster,
                           TensorStorage& shared_tensors) {
    int lane_predicate = cute::elect_one_sync();
    if (lane_predicate) {
      Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});
      Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), SmemLayoutB{});
      constexpr uint32_t cluster_shape_x = get<0>(typename DispatchPolicy::ClusterShape());
      uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x, block_rank_in_cluster / cluster_shape_x};
      Tensor gA_mkl = get<0>(load_inputs);
      Tensor gB_nkl = get<1>(load_inputs);
      auto block_tma_a = mainloop_params.tma_load_a.get_slice(cluster_local_block_id.y);
      auto block_tma_b = mainloop_params.tma_load_b.get_slice(cluster_local_block_id.x);
      auto [m_coord, n_coord, k_coord, l_coord] = blk_coord;
      Tensor gA = gA_mkl(_, _, m_coord, _, l_coord);
      Tensor gB = gB_nkl(_, _, n_coord, _, l_coord);
      Tensor tAgA = block_tma_a.partition_S(gA);
      Tensor tAsA = block_tma_a.partition_D(sA);
      Tensor tBgB = block_tma_b.partition_S(gB);
      Tensor tBsB = block_tma_b.partition_D(sB);
      uint16_t mcast_mask_a = 0;
      uint16_t mcast_mask_b = 0;
      if constexpr (cute::is_same_v<GmemTiledCopyA, SM90_TMA_LOAD_MULTICAST>) {
        auto block_layout = Layout<typename DispatchPolicy::ClusterShape>{};
        for (int n = 0; n < size<1>(block_layout); ++n) {
          mcast_mask_a |= (uint16_t(1) << block_layout(cluster_local_block_id.x, n, Int<0>{}));
        }
      }
      if constexpr (cute::is_same_v<GmemTiledCopyB, SM90_TMA_LOAD_MULTICAST>) {
        auto block_layout = Layout<typename DispatchPolicy::ClusterShape>{};
        for (int m = 0; m < size<0>(block_layout); ++m) {
          mcast_mask_b |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, Int<0>{}));
        }
      }
      constexpr int PF = DispatchPolicy::PrefetchDist;
      constexpr int PF_B = DispatchPolicy::PrefetchOps & 1, PF_A = DispatchPolicy::PrefetchOps & 2;
      int const k_first = *k_tile_iter;
      int const k_end = k_first + k_tile_count;
      if constexpr (PF > 0) {
        // k-tiles the first ring fill does not cover and the in-loop prefetches never reach
        for (int k = k_first + DispatchPolicy::Stages; k < k_first + PF && k < k_end; ++k) {
          if constexpr (PF_B != 0) cute::prefetch(mainloop_params.tma_load_b, tBgB(_, _, _, k));
          if constexpr (PF_A != 0) cute::prefetch(mainloop_params.tma_load_a, tAgA(_, _, _, k));
        }
      }
      CUTLASS_PRAGMA_NO_UNROLL
      for (; k_tile_count > 0; --k_tile_count) {
        pipeline.producer_acquire(smem_pipe_write);
        using BarrierType = typename MainloopPipeline::ProducerBarrierType;
        BarrierType* tma_barrier = pipeline.producer_get_barrier(smem_pipe_write);
        int write_stage = smem_pipe_write.index();
        copy(mainloop_params.tma_load_a.with(*tma_barrier, mcast_mask_a), tAgA(_, _, _, *k_tile_iter), tAsA(_, _, _, write_stage));
        copy(mainloop_params.tma_load_b.with(*tma_barrier, mcast_mask_b), tBgB(_, _, _, *k_tile_iter), tBsB(_, _, _, write_stage));
        if constexpr (PF > 0) {
          int const kp = *k_tile_iter + PF;
          if (kp < k_end) {
            if constexpr (PF_B != 0) cute::prefetch(mainloop_params.tma_load_b, tBgB(_, _, _, kp));
            if constexpr (PF_A != 0) cute::prefetch(mainloop_params.tma_load_a, tAgA(_, _, _, kp));
          }
        }
        ++k_tile_iter;
        ++smem_pipe_write;
      }
    }
  }

  CUTLASS_DEVICE void load_tail(MainloopPipeline pipeline, PipelineState smem_pipe_write) {
    int lane_predicate = cute::elect_one_sync();
    if (lane_predicate) {
      pipeline.producer_tail(smem_pipe_write);
    }
  }

  template <class FrgTensorC>
  CUTLASS_DEVICE void mma(MainloopPipeline pipeline, PipelineState smem_pipe_read, FrgTensorC& accum, int k_tile_count,
                          int thread_idx, TensorStorage& shared_tensors, Params const& mainloop_params) {
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(cute::is_void_v<SmemCopyAtomA> && cute::is_void_v<SmemCopyAtomB>, "smem-sourced wgmma only");
    Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), SmemLayoutB{});
    static_assert(stride<0>(typename TiledMma::ALayout{}) == 0 and stride<0>(typename TiledMma::BLayout{}) == 0 and
                      size<0>(typename TiledMma::ALayout{}) == NumThreadsPerWarpGroup and
                      size<0>(typename TiledMma::BLayout{}) == NumThreadsPerWarpGroup,
                  "Stride of the first mode must be 0 and the size of the mode must be NumThreadsPerWarpGroup");
    constexpr int MmaWarpGroups = size(TiledMma{}) / NumThreadsPerWarpGroup;
    Layout warp_group_thread_layout = make_layout(Int<MmaWarpGroups>{}, Int<NumThreadsPerWarpGroup>{});
    int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / NumThreadsPerWarpGroup, 0);
    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx));
    Tensor tCsA = thread_mma.partition_A(sA);
    Tensor tCsB = thread_mma.partition_B(sB);
    Tensor tCrA = thread_mma.make_fragment_A(tCsA);
    Tensor tCrB = thread_mma.make_fragment_B(tCsB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(accum));
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<2>(accum));
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCsB));
    CUTE_STATIC_ASSERT_V(size<3>(tCsA) == size<3>(tCsB));
    static_assert((0 <= K_PIPE_MMAS) && (K_PIPE_MMAS < K_PIPE_MAX), "ERROR : Incorrect number of MMAs in flight");
    PipelineState smem_pipe_release = smem_pipe_read;
    if constexpr (K_PIPE_MMAS == 0) {
      // Each k-tile's wgmma batch completes before its stage is released: the stage goes back to the
      // producer one batch earlier than with a batch in flight, at the cost of an issue bubble per k-tile.
      tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
      warpgroup_fence_operand(accum);
      CUTLASS_PRAGMA_NO_UNROLL
      for (; k_tile_count > 0; --k_tile_count) {
        auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
        pipeline.consumer_wait(smem_pipe_read, barrier_token);
        int read_stage = smem_pipe_read.index();
        warpgroup_fence_operand(accum);
        warpgroup_arrive();
        CUTLASS_PRAGMA_UNROLL
        for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
          cute::gemm(tiled_mma, tCrA(_, _, k_block, read_stage), tCrB(_, _, k_block, read_stage), accum);
          tiled_mma.accumulate_ = GMMA::ScaleOut::One;
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(accum);
        pipeline.consumer_release(smem_pipe_read);
        ++smem_pipe_read;
      }
      return;
    }
    int prologue_mma_count = min(K_PIPE_MMAS, k_tile_count);
    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
    warpgroup_fence_operand(accum);
    {
      auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
      pipeline.consumer_wait(smem_pipe_read, barrier_token);
      int read_stage = smem_pipe_read.index();
      warpgroup_arrive();
      tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
      CUTLASS_PRAGMA_UNROLL
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        cute::gemm(tiled_mma, tCrA(_, _, k_block, read_stage), tCrB(_, _, k_block, read_stage), accum);
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
      }
      warpgroup_commit_batch();
      ++smem_pipe_read;
    }
    tiled_mma.accumulate_ = GMMA::ScaleOut::One;
    warpgroup_fence_operand(accum);
    CUTLASS_PRAGMA_UNROLL
    for (int k_tile_prologue = prologue_mma_count - 1; k_tile_prologue > 0; --k_tile_prologue) {
      auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
      pipeline.consumer_wait(smem_pipe_read, barrier_token);
      int read_stage = smem_pipe_read.index();
      warpgroup_arrive();
      cute::gemm(tiled_mma, tCrA(_, _, _, read_stage), tCrB(_, _, _, read_stage), accum);
      warpgroup_commit_batch();
      ++smem_pipe_read;
    }
    warpgroup_fence_operand(accum);
    k_tile_count -= prologue_mma_count;
    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile_count > 0; --k_tile_count) {
      auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
      bool released = false;
      if constexpr (DispatchPolicy::EarlyRelease != 0 && K_PIPE_MMAS > 0) {
        // The next stage has not landed: retire the oldest wgmma batch now and hand its stage back to the
        // producer while waiting, instead of after the next batch issues. Warp-uniform (wgmma.wait_group is
        // .aligned); every consumer thread still arrives exactly once per stage.
        if (__shfl_sync(0xffffffffu, int(barrier_token == cutlass::BarrierStatus::WaitAgain), 0)) {
          warpgroup_wait<K_PIPE_MMAS - 1>();
          pipeline.consumer_release(smem_pipe_release);
          ++smem_pipe_release;
          released = true;
        }
      }
      pipeline.consumer_wait(smem_pipe_read, barrier_token);
      int read_stage = smem_pipe_read.index();
      warpgroup_fence_operand(accum);
      warpgroup_arrive();
      cute::gemm(tiled_mma, tCrA(_, _, _, read_stage), tCrB(_, _, _, read_stage), accum);
      warpgroup_commit_batch();
      warpgroup_wait<K_PIPE_MMAS>();
      warpgroup_fence_operand(accum);
      if (!released) {
        pipeline.consumer_release(smem_pipe_release);
        ++smem_pipe_release;
      }
      ++smem_pipe_read;
    }
    warpgroup_fence_operand(accum);
  }

  CUTLASS_DEVICE void mma_tail(MainloopPipeline pipeline, PipelineState smem_pipe_release, int k_tile_count) {
    int prologue_mma_count = min(K_PIPE_MMAS, k_tile_count);
    k_tile_count -= prologue_mma_count;
    smem_pipe_release.advance(k_tile_count);
    warpgroup_wait<0>();
    for (int count = 0; count < prologue_mma_count; ++count) {
      pipeline.consumer_release(smem_pipe_release);
      ++smem_pipe_release;
    }
  }
};
}  // namespace cutlass::gemm::collective
// One-tile-per-CTA kernel around the t45-c72-mainloop.h collective, with its own epilogue (t-0045, slug c72).
#include "cutlass/arch/barrier.h"
#include "cutlass/util/packed_stride.hpp"

namespace okc72 {
using namespace cute;
using cutlass::NumThreadsPerWarpGroup;

// Warp 0 of warp group 0 issues the TMA loads (the mainloop's load()), warp group 1 runs the wgmma consumer
// (mma() / mma_tail()), then writes the tile itself: EPI 0 stages the BF16 tile in the (now idle) A stage
// buffers and stores it with 16-byte vector stores; EPI 1 stores each thread's column pairs straight from
// registers (4-byte stores). out [M, N] row-major BF16, N a multiple of the tile N.
template <class Main>
struct KernelStorage {
  typename Main::TensorStorage tensors;
  alignas(16) typename Main::PipelineStorage pipeline;
};

template <class Main, int EPI>
__global__ void __launch_bounds__(256, 1)
c72_kernel(CUTLASS_GRID_CONSTANT typename Main::Params const params, cutlass::bfloat16_t* __restrict__ out, int M, int N, int K) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using TileShape = typename Main::TileShape;
  constexpr int TM = size<0>(TileShape{});
  constexpr int TN = size<1>(TileShape{});
  using Pipe = typename Main::MainloopPipeline;
  extern __shared__ char smem_buf[];
  auto& ss = *reinterpret_cast<KernelStorage<Main>*>(smem_buf);
  int const thread_idx = int(threadIdx.x);
  int const warp_idx = cutlass::canonical_warp_idx_sync();
  int const wg = cutlass::canonical_warp_group_idx();
  int const lane_predicate = cute::elect_one_sync();
  if (warp_idx == 0 && lane_predicate) {
    Main::prefetch_tma_descriptors(params);
  }
  typename Pipe::Params pp;
  if (wg == 0 && warp_idx == 0) pp.role = Pipe::ThreadCategory::Producer;
  if (wg == 1) pp.role = Pipe::ThreadCategory::Consumer;
  pp.is_leader = (thread_idx % NumThreadsPerWarpGroup) == 0;
  pp.num_consumers = NumThreadsPerWarpGroup;
  pp.transaction_bytes = params.tma_transaction_bytes;
  Pipe pipeline(ss.pipeline, pp, Shape<_1, _1, _1>{});
  __syncthreads();
  Main mainloop;
  auto problem = make_shape(M, N, K, 1);
  auto load_inputs = mainloop.load_init(problem, params);
  auto k_tile_count = size<3>(get<0>(load_inputs));
  auto blk_coord = make_coord(int(blockIdx.x), int(blockIdx.y), _, 0);
  if (wg == 0) {
    if (warp_idx == 0) {
      auto st = cutlass::make_producer_start_state<Pipe>();
      mainloop.load(params, pipeline, st, load_inputs, blk_coord, cute::make_coord_iterator(shape<3>(get<0>(load_inputs))),
                    k_tile_count, cutlass::canonical_lane_idx(), 0u, ss.tensors);
      st.advance(k_tile_count);
      mainloop.load_tail(pipeline, st);
    }
    return;
  }
  typename Main::TiledMma tiled_mma;
  Tensor acc = partition_fragment_C(tiled_mma, Shape<Int<TM>, Int<TN>>{});
  typename Main::PipelineState cs;
  int const ct = thread_idx - NumThreadsPerWarpGroup;
  mainloop.mma(pipeline, cs, acc, k_tile_count, ct, ss.tensors, params);
  mainloop.mma_tail(pipeline, cs, k_tile_count);
  auto thr = tiled_mma.get_thread_slice(ct);
  Tensor tCc = thr.partition_C(make_identity_tensor(Shape<Int<TM>, Int<TN>>{}));
  int const m0 = int(blockIdx.x) * TM, n0 = int(blockIdx.y) * TN;
  if constexpr (EPI == 0) {
    constexpr int PITCH = TN + 8;  // 16-byte aligned rows, 4 banks of skew per row
    auto* stage = reinterpret_cast<cutlass::bfloat16_t*>(ss.tensors.smem_A.data());
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(acc); i += 2) {
      auto [r, c] = tCc(i);
      *reinterpret_cast<__nv_bfloat162*>(stage + r * PITCH + c) = __floats2bfloat162_rn(acc(i), acc(i + 1));
    }
    cutlass::arch::NamedBarrier::sync(NumThreadsPerWarpGroup, 1);
    constexpr int CHUNKS = TN / 8;
    CUTLASS_PRAGMA_UNROLL
    for (int i = ct; i < TM * CHUNKS; i += NumThreadsPerWarpGroup) {
      int r = i / CHUNKS, c = (i % CHUNKS) * 8;
      if (m0 + r < M) {
        *reinterpret_cast<uint4*>(out + size_t(m0 + r) * N + n0 + c) = *reinterpret_cast<uint4 const*>(stage + r * PITCH + c);
      }
    }
  } else {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(acc); i += 2) {
      auto [r, c] = tCc(i);
      if (m0 + r < M) {
        *reinterpret_cast<__nv_bfloat162*>(out + size_t(m0 + r) * N + n0 + c) = __floats2bfloat162_rn(acc(i), acc(i + 1));
      }
    }
  }
#endif
}

// Host launch: TMA descriptors from the mainloop's to_underlying_arguments, grid (M tiles, N tiles), 256 threads.
template <class Main, int EPI>
cudaError_t c72_launch(void const* x, void const* w, void* out, int M, int N, int K, cudaStream_t stream) {
  using TileShape = typename Main::TileShape;
  constexpr int TM = size<0>(TileShape{});
  constexpr int TN = size<1>(TileShape{});
  if (N % TN != 0 || K % 8 != 0) return cudaErrorInvalidValue;
  typename Main::Arguments args{static_cast<typename Main::ElementA const*>(x),
                                cutlass::make_cute_packed_stride(typename Main::StrideA{}, make_shape(M, K, 1)),
                                static_cast<typename Main::ElementB const*>(w),
                                cutlass::make_cute_packed_stride(typename Main::StrideB{}, make_shape(N, K, 1))};
  auto params = Main::to_underlying_arguments(make_shape(M, N, K, 1), args, nullptr);
  constexpr int smem = int(sizeof(KernelStorage<Main>));
  auto kernel = &c72_kernel<Main, EPI>;
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return e;
    attr = true;
  }
  dim3 grid((M + TM - 1) / TM, N / TN, 1);
  kernel<<<grid, 256, smem, stream>>>(params, static_cast<cutlass::bfloat16_t*>(out), M, N, K);
  return cudaGetLastError();
}
}  // namespace okc72

namespace okc_c72 {
using namespace cute;
using BF = cutlass::bfloat16_t;
using TileShape = Shape<_64, _72, _64>;
using TiledMma = decltype(make_tiled_mma(GMMA::ss_op_selector<BF, BF, float, TileShape, GMMA::Major::K, GMMA::Major::K>()));
static_assert(cute::is_same_v<typename TiledMma::AtomShape_MNK, Shape<_64, _72, _16>>, "one 64x72x16 wgmma atom per k step");
using Main = cutlass::gemm::collective::CollectiveMma<
    okc72::MainloopC72<13, Shape<_1, _1, _1>, cutlass::gemm::KernelTmaWarpSpecialized, 0, 1, 0, 0, 0>,
    TileShape, BF, cutlass::gemm::TagToStrideA_t<cutlass::layout::RowMajor>, BF,
    cutlass::gemm::TagToStrideB_t<cutlass::layout::ColumnMajor>, TiledMma, SM90_TMA_LOAD,
    decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, BF, _64, _64>()), void, cute::identity,
    SM90_TMA_LOAD, decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, BF, _72, _64>()), void,
    cute::identity>;
}  // namespace okc_c72

// out [m, n] = x [m, k] @ w [n, k]^T, n a multiple of 72. Host work only (TMA descriptors, launch).
void c72_bf16(at::Tensor x, at::Tensor w, at::Tensor out) {
  // Host-side layout checks (no device sync): TMA needs 16-byte aligned bases, the epilogue 16-byte stores.
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous(), "c72_bf16: contiguous operands only");
  TORCH_CHECK(w.size(0) == out.size(1) && w.size(1) == x.size(1) && out.size(0) == x.size(0), "c72_bf16: shape mismatch");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) | reinterpret_cast<uintptr_t>(w.data_ptr()) |
               reinterpret_cast<uintptr_t>(out.data_ptr())) % 16 == 0, "c72_bf16: operands must be 16-byte aligned");
  cudaError_t e = okc72::c72_launch<okc_c72::Main, 0>(x.data_ptr(), w.data_ptr(), out.data_ptr(), int(x.size(0)),
                                                         int(out.size(1)), int(x.size(1)), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "c72_bf16: ", cudaGetErrorString(e));
}
"""
_C72_PLANS = (("qkv_gate", 2304, 256),)


def _build_c72():
    from torch.utils.cpp_extension import load_inline
    return load_inline("okc_bf16_c72_t45r7", _C72_DECL, cuda_sources=_C72_CU, functions=["c72_bf16"], with_cuda=True,
                       extra_include_paths=[str(CUTLASS_DIR / "include"), str(CUTLASS_DIR / "tools" / "util" / "include")],
                       extra_cuda_cflags=["-O3", "-DNDEBUG", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                                          "--expt-relaxed-constexpr", "-U__CUDA_NO_HALF_OPERATORS__",
                                          "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                                          "-U__CUDA_NO_HALF2_OPERATORS__"])


# lq_kernel, a lossless 12-bit swap-AB streaming GEMM for 128 tokens (unpooler m128), with the out-of-window weights
# (escapes) corrected exactly by one extra group of wgmma over x columns copied out of the x ring.
#
# Production form of tune/t45-l12e-kernel.py's MODE 2048 path (correction after the last k step): no probe MODE bits, no
# trace array; the last k step's A registers stay live until the final wait_group 0; lq_pack raises RuntimeError.
#
# lq_kernel: one CTA per R = 64 WR weight rows and 1 / S of K (S = 2: a 2-CTA cluster over the two K halves), all
# 128 tokens as the wgmma N; one CTA per SM.
#   W       lq_pack: _lq_units' 6 KB units (64 rows x 64 k, wgmma A-fragment order: thread t reads 16 B at 16 t of
#           each of three 2 KB planes, low bytes of k16 steps 0-1, 2-3, then four code words), a CTA's units one
#           contiguous run [rt][k step][wr]; W stages of WKU k steps by one 1D bulk copy, L2 evict-first.
#   x       a 2D tensor map, box [128 tokens, 64 k], 128-byte swizzle, L2 evict-last; tokens past m read as zero.
#   rings   W and x stream through separate rings (SW stages of WKU k steps, SX stages of one k step), fed by one
#           producer thread (W) and one producer warp (x). A warp frees its W stage once its loads of it are in
#           registers; the x stage is freed when the wgmma group that read it retires (wait_group 1 after the next
#           group's issue) and the gather warp has copied out of it.
#   MMA     per k step each warpgroup decodes its four k16 A fragments (dec8) and issues four wgmma m64n128k16 with A
#           from registers and B from the x stage as one group; the steps alternate two A arrays (see step()).
#   escapes an out-of-window weight w keeps its sign and low byte with d = 0, so the main loop multiplies x[:, k] by
#           w' = sign | b7 << 8 | low byte instead. Slot j of a warpgroup (at most ES = 32 per warpgroup and K split)
#           holds its j-th escape; E_g [64 rows][64 k] is -w' at k = j and w at k = 32 + j, zero elsewhere. A gather
#           warp zeroes E_g and the x tile [128 tokens][64 slots] (both 128-byte swizzle in shared memory), writes the
#           CTA's escapes into E_g, loads the CTA's copy list {k, slot 32 g + j} (sorted by k), waits for each x stage
#           as it lands, copies x[:, k] of the slots in it into the x tile, and arrives on the stage's empty barrier
#           (one more arrival than the consumers'); after the last stage it arrives on an mbarrier. After the last k
#           step each warpgroup waits for that and issues one more group of SS wgmma m64n128k16 (E_g's -w' half, then
#           its w half, against its slots; two wgmma for up to 16 slots, four for up to 32), so the accumulator gets
#           w' x - w' x + w x for every escape. A one-hot x returns w exactly: w' - w' is exactly 0 (or -w' + w, exact
#           in FP32 for |w| >= 2^-30 as on these weights; prepare()'s one-hot check proves it on the GPU). No extra
#           global traffic beyond the 1 KB list per CTA.
#   split   S = 2: each CTA st.async's the token half it does not store into the partner's shared memory
#           (completing the partner's mbarrier), adds the half it receives and stores its own token half.
#           No global scratch, counters or atomics.
#   store   stmatrix .trans stages the BF16 tile token-major in the 128-byte swizzle; a 2D tensor map stores it.
LQ_DECL = r"""
void lq12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan);
"""


def _lq_mma_src():
    """lq_mma: four wgmma.m64n128k16 over one 64-k step (A: 16 registers, k16 fragment kk in a[4 kk..4 kk + 3]; B: the
    x box at descriptor b, 32 bytes on per kk) as one committed group, after wgmma.fence; no wait.
    lq_mma_ss4 / lq_mma_ss2: the escape correction group, SS wgmma.m64n128k16 with A at descriptor a + 32 kk bytes
    (E_g) and B at descriptor b + 32 (kk & 1) bytes (the warpgroup's gathered slots 0-15, 16-31), kk = 0, 1, 2, 3
    (slots 0-31: -w', then w) or kk = 0, 2 (slots 0-15)."""
    nd = 64
    regs = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))

    def group(head, ops, ins, pred):
        return (head +
                f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{pred}, 0;\\nwgmma.fence.sync.aligned;\\n"\n'
                + ops +
                '               "wgmma.commit_group.sync.aligned;\\n}\\n"\n'
                f"               : {outs}\n"
                f"               : {ins}\n"
                '               : "memory");\n'
                "}\n")
    ops = "".join(f'               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{regs}}}, '
                  f'{{{", ".join(f"%{nd + 4 * kk + i}" for i in range(4))}}}, %{nd + 16 + kk}, p, 1, 1, 0;\\n"\n'
                  for kk in range(4))
    ins = ", ".join([f'"r"(a[{i}])' for i in range(16)] + [f'"l"(b + {2 * kk})' for kk in range(4)] + ['"r"(1)'])
    src = group("__device__ __forceinline__ void lq_mma(float (&d)[64], const uint32_t (&a)[16], uint64_t b) {\n",
                ops, ins, nd + 20)
    for kks in ((0, 1, 2, 3), (0, 2)):
        n = len(kks)
        ops = "".join(f'               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{regs}}}, '
                      f'%{nd + i}, %{nd + n + (kk & 1)}, p, 1, 1, 0, 0;\\n"\n' for i, kk in enumerate(kks))
        ins = ", ".join([f'"l"(a + {2 * kk})' for kk in kks] + [f'"l"(b + {2 * h})' for h in range(2)] + ['"r"(1)'])
        src += group(f"__device__ __forceinline__ void lq_mma_ss{n}(float (&d)[64], uint64_t a, uint64_t b) {{\n",
                     ops, ins, nd + n + 2)
    return src


LQ_HEAD = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace lq {
typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t b, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 "selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t l2_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1,
                                            uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(reinterpret_cast<uint64_t>(map)), "r"(src), "r"(c0), "r"(c1) : "memory");
}
// Shared-memory matrix descriptor, K-major with 128-byte swizzle: start address >> 4, stride 1024 B between
// 8-row groups, layout type 1.
__device__ __forceinline__ uint64_t gmma_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// Byte offset of element (row, k) of a [rows][64] BF16 tile in the 128-byte swizzle (the TMA / wgmma layout).
__device__ __forceinline__ uint32_t swz128(int row, int k) {
  return (uint32_t)(row * 128 + ((((k >> 3) ^ (row & 7)) << 4) | ((k & 7) << 1)));
}
__device__ __forceinline__ void st_shared_u16(uint32_t a, unsigned short v) {
  asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(a), "h"(v) : "memory");
}
__device__ __forceinline__ unsigned short ld_shared_u16(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_shared_zero16(uint32_t a) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "r"(a), "r"(0) : "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int F>
__device__ __forceinline__ void reg_fence(float (&d)[F]) {
#pragma unroll
  for (int i = 0; i < F; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t local, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(local), "r"(rank));
  return r;
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t remote, uint32_t remote_bar, float a, float b, float c, float d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(remote), "f"(a), "f"(b), "f"(c), "f"(d), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ uint4 ld_shared_v4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
// One 8-weight group of the 12-bit form: l0 / l1 hold the low bytes of weights 0-3 / 4-7; byte j of the code word
// n is sign(w_j) << 7 | d(w_4+j) << 4 | sign(w_4+(j+3)%4) << 3 | d(w_j), d = (exponent bits 1-7) - b7, base4 =
// b7 * 0x01010101; w[0] = (w0, w1), w[1] = (w2, w3), w[2] = (w4, w5), w[3] = (w6, w7).
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t base4, uint32_t* w) {
  const uint32_t ha = (n & 0x87878787u) + base4;
  const uint32_t hb = (__funnelshift_r(n, n, 4) & 0x87878787u) + base4;
  w[0] = __byte_perm(l0, ha, 0x5140);
  w[1] = __byte_perm(l0, ha, 0x7362);
  w[2] = __byte_perm(l1, hb, 0x5140);
  w[3] = __byte_perm(l1, hb, 0x7362);
}
""" + _lq_mma_src() + r"""
}  // namespace lq
"""

LQ_CU = r"""
namespace lq {
template <int WR, int WKU, int SW, int SX, int S>
struct Lq {
  static constexpr int R = 64 * WR, NT = 128 * WR;               // consumer warpgroups
  static constexpr int THREADS = NT + 96;                          // + the W / x producer warps and the gather warp
  static constexpr int WU = 6144, WB = WU * WR * WKU, XB = 16384;  // a 64-row 64-k unit; a W and an x stage
  static constexpr int XRING = SX * XB, RING = XRING + SW * WB;
  static constexpr int TB = S == 1 ? 128 : 64;                     // tokens per stored box
  static constexpr int OUTB = WR * TB * 128;                       // the staged BF16 boxes
  static constexpr int BUF = RING > OUTB ? RING : OUTB;
  static constexpr int RECV = S > 1 ? NT * 128 : 0;                // the partner's token half
  static constexpr int ES = 32;                                    // escape slots per warpgroup
  static constexpr int XG = 16384, EB = 8192;                      // gathered x [128 tokens][64 slots]; E_g [64][64]
  static constexpr int ZB = XG + WR * EB;                          // x tile + E_g, zeroed by the gather warp
  static constexpr int CORR = ZB + WR * ES * 8;                    // + the copy list
  static constexpr int SMEM = BUF + RECV + CORR + 1024;
  static_assert(WR <= 2 && (S == 1 || S == 2), "lq: WR <= 2, S is 1 or 2");
  static_assert(SMEM <= 227 * 1024, "lq: shared memory");
};

// Accumulator chunks J0 .. J0 + JN - 1 (8 tokens each: acc[4 j .. 4 j + 3] of wgmma m64n128) as BF16 into a
// [8 JN tokens][64 rows] box of 128-byte rows in the 128-byte swizzle.
template <int J0, int JN>
__device__ __forceinline__ void lq_stage(const float (&acc)[64], uint32_t box, int lane, int q) {
  const int mi = lane >> 3, i8 = lane & 7;
#pragma unroll
  for (int jj = 0; jj < JN; jj += 2) {
    const int j = J0 + jj, tok = 8 * (jj + (mi >> 1)) + i8, chunk = 2 * q + (mi & 1);
    stmatrix_x4_trans(box + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4)),
                      pack_bf16(acc[4 * j], acc[4 * j + 1]), pack_bf16(acc[4 * j + 2], acc[4 * j + 3]),
                      pack_bf16(acc[4 * j + 4], acc[4 * j + 5]), pack_bf16(acc[4 * j + 6], acc[4 * j + 7]));
  }
}

// S = 2: chunks GIVE .. GIVE + 7 into the partner's slot (float4 [8][NT], completing its mbarrier), then this
// CTA's chunks OWN .. OWN + 7 plus the partner's, once this CTA's mbarrier has the bytes.
template <int GIVE, int OWN, int NT>
__device__ __forceinline__ void lq_swap(float (&acc)[64], uint32_t slot, uint32_t partner, uint32_t bar,
                                        const float4* got, int tid) {
  const uint32_t rbar = mapa(bar, partner);
#pragma unroll
  for (int q4 = 0; q4 < 8; ++q4) {
    const int e = 4 * (GIVE + q4);
    st_async_v4(mapa(slot + (uint32_t)((q4 * NT + tid) * 16), partner), rbar, acc[e], acc[e + 1], acc[e + 2],
                acc[e + 3]);
  }
  mbar_wait_cluster(bar, 0);
#pragma unroll
  for (int q4 = 0; q4 < 8; ++q4) {
    const int e = 4 * (OWN + q4);
    const float4 p = got[q4 * NT + tid];
    acc[e] += p.x;
    acc[e + 1] += p.y;
    acc[e + 2] += p.z;
    acc[e + 3] += p.w;
  }
}

template <int WR, int WKU, int SW, int SX, int S>
__global__ void __launch_bounds__(Lq<WR, WKU, SW, SX, S>::THREADS, 1)
lq_kernel(const __grid_constant__ CUtensorMap xm, const __grid_constant__ CUtensorMap om,
          const unsigned char* __restrict__ wp, const int2* __restrict__ esc, bf16* __restrict__ out, int M, int KS,
          uint32_t base4) {
  using P = Lq<WR, WKU, SW, SX, S>;
  constexpr int NT = P::NT, WU = P::WU, WB = P::WB, XB = P::XB, TB = P::TB, ES = P::ES;
  extern __shared__ unsigned char sm_raw[];
  __shared__ __align__(8) uint64_t bars[2 * SW + 2 * SX + 2];
  const uint32_t sb = (smem_u32(sm_raw) + 1023u) & ~1023u, wb0 = sb + P::XRING;
  unsigned char* const sbp = sm_raw + (sb - smem_u32(sm_raw));
  const uint32_t cx = sb + P::BUF + P::RECV, ce = cx + P::XG;  // the gathered x tile, E_0 (E_1 at ce + EB)
  int2* const clist = reinterpret_cast<int2*>(sbp + P::BUF + P::RECV + P::ZB);  // {k, slot} by k, {-1, -1} at the end
  static_assert(WR * ES % 32 == 0, "lq: the gather warp's lanes take whole list rows");
  const uint32_t wfull0 = smem_u32(&bars[0]), wempty0 = smem_u32(&bars[SW]);
  const uint32_t xfull0 = smem_u32(&bars[2 * SW]), xempty0 = smem_u32(&bars[2 * SW + SX]);
  const uint32_t red_bar = smem_u32(&bars[2 * SW + 2 * SX]), cready = smem_u32(&bars[2 * SW + 2 * SX + 1]);
  const int tid = threadIdx.x;
  const int s = S > 1 ? (int)cluster_rank() : 0;
  const int rt = (int)blockIdx.x / S, row0 = rt * P::R;
  const int nk = KS / S, k0 = s * nk, nw = nk / WKU;
  if (tid == 0) {
    for (int i = 0; i < SW; ++i) {
      mbar_init(wfull0 + 8 * i, 1);
      mbar_init(wempty0 + 8 * i, 4 * WR);
    }
    for (int i = 0; i < SX; ++i) {
      mbar_init(xfull0 + 8 * i, 1);
      mbar_init(xempty0 + 8 * i, 4 * WR + 1);  // + the gather warp
    }
    mbar_init(cready, 32);
    if (S > 1) {
      mbar_init(red_bar, 1);
      mbar_expect_tx(red_bar, (uint32_t)P::RECV);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  // Thread NT streams the weights, warp NT / 32 + 1 the x boxes; each runs ahead of its own ring. Warp NT / 32 + 2
  // (the gather warp) loads this CTA's escape list and copy list from esc, builds E_g and zeroes the x tile, then
  // waits for every x stage in order, copies x[:, k] of the slots whose k lies in it into the x tile (lane l takes
  // tokens l + 32 h), and arrives on that stage's empty barrier (so the stage is not refilled before the copy, and
  // the gather warp is never two ring rounds behind or ahead: no parity aliasing).
  if (tid >= NT) {
    if (tid == NT) {
      const unsigned char* src = wp + (size_t)rt * KS * WR * WU;
      const uint64_t pol = l2_evict_first();
      for (int j = 0; j < nw; ++j) {
        const int st = j % SW;
        if (j >= SW) mbar_wait(wempty0 + 8 * st, ((j / SW) - 1) & 1);
        mbar_expect_tx(wfull0 + 8 * st, WB);
        bulk_load(wb0 + st * WB, src + (size_t)(k0 + j * WKU) * WR * WU, WB, wfull0 + 8 * st, pol);
      }
    } else if (tid >= NT + 32 && tid < NT + 64) {
      const int xl = tid - (NT + 32);
      if (xl == 0) asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xm)) : "memory");
      const uint64_t pol = l2_evict_last();
      for (int j = 0; j < nk; ++j) {
        const int st = j % SX;
        if (j >= SX) mbar_wait(xempty0 + 8 * st, ((j / SX) - 1) & 1);
        __syncwarp();
        if (xl == 0) {
          mbar_expect_tx(xfull0 + 8 * st, XB);
          tma_load_2d(sb + st * XB, &xm, xfull0 + 8 * st, (k0 + j) * 64, 0, pol);
        }
      }
    } else if (tid >= NT + 64) {
      // The x tile and E_g start as zeros (st.shared by this warp: 0.3 us, profiles/t45-l12e-r11.txt; zeroing them
      // with two out-of-bounds TMA boxes instead held this warp until 2.0 us and cost 0.8 us more, r13), then E_g
      // gets this CTA's escapes. The list walk stays scalar (a broadcast smem load per entry, no ballot / shuffle):
      // with warp-collective ops in this loop ptxas moved the consumers' barrier addresses out of uniform
      // registers (+1.6 us, profiles/t45-l12e-r9.txt).
      const int gl = tid - (NT + 64);
      const int2* el = esc + (size_t)blockIdx.x * 2 * WR * ES;
      int2 e[WR * ES / 32];
#pragma unroll
      for (int h = 0; h < WR * ES / 32; ++h) {
        e[h] = __ldg(el + gl + 32 * h);
        clist[gl + 32 * h] = __ldg(el + WR * ES + gl + 32 * h);
      }
      __syncwarp();  // clist is visible to every lane
      for (int o = gl * 16; o < P::ZB; o += 32 * 16) st_shared_zero16(cx + (uint32_t)o);
      __syncwarp();
#pragma unroll
      for (int h = 0; h < WR * ES / 32; ++h) {
        const int i = gl + 32 * h;
        if (e[h].x >= 0) {
          const uint32_t et = ce + (uint32_t)((i / ES) * P::EB);
          const int r = e[h].x >> 16, j = i % ES;
          st_shared_u16(et + swz128(r, j), (unsigned short)((e[h].y & 0xffff) ^ 0x8000));  // -w'
          st_shared_u16(et + swz128(r, 32 + j), (unsigned short)((uint32_t)e[h].y >> 16));  // w
        }
      }
      __syncwarp();
      int cp = 0;
      int2 nx = clist[0];  // the next entry (k < 0: none left)
      for (int j = 0; j < nk; ++j) {
        const int st = j % SX, kend = (k0 + j + 1) * 64;
        const uint32_t stage = sb + (uint32_t)(st * XB);
        mbar_wait(xfull0 + 8 * st, (j / SX) & 1);
        while (nx.x >= 0 && nx.x < kend) {  // warp-uniform
          unsigned short v[4];
#pragma unroll
          for (int t = 0; t < 4; ++t) v[t] = ld_shared_u16(stage + swz128(gl + 32 * t, nx.x & 63));
#pragma unroll
          for (int t = 0; t < 4; ++t) st_shared_u16(cx + swz128(gl + 32 * t, nx.y), v[t]);
          nx = ++cp < WR * ES ? clist[cp] : make_int2(-1, -1);
        }
        __syncwarp();
        if (gl == 0 && j + SX < nk) mbar_arrive(xempty0 + 8 * st);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // E_g and the x tile are visible to wgmma
      mbar_arrive(cready);
    }
    return;
  }
  const int wr = tid >> 7, lane = tid & 31, q = (tid >> 5) & 3;
  float acc[64];
#pragma unroll
  for (int e = 0; e < 64; ++e) acc[e] = 0.f;
  // big: this warpgroup uses slots 16-31 (four correction wgmma instead of two); loaded while the rings fill.
  const bool big = __ldg(&esc[(size_t)blockIdx.x * 2 * WR * ES + wr * ES + 16].x) >= 0;
  {  // A warp-wide shuffle before the loop: with it ptxas keeps the loop's stage and barrier addresses in uniform
     // registers (GPU: 16.6 vs 18.1 us for the same loop, profiles/t45-l12-r11.txt).
    const uint32_t nx = __shfl_sync(0xffffffffu, 0xffffffffu, 0);
    asm volatile("" :: "r"(nx));
  }
  const uint32_t wt = wb0 + (uint32_t)(wr * WU + (tid & 127) * 16);
  // One k step: decode into a, issue its wgmma group, wait until only that group is in flight, and only then let the
  // previous step's A registers ap go (asm uses after the wait): ptxas does not keep wgmma A registers alive across
  // wait_group 1 on its own, so the steps alternate two arrays and each stays live until its group has retired.
  auto step = [&](int j, uint32_t (&a)[16], uint32_t (&ap)[16]) {
    const int jw = j / WKU, ui = j - jw * WKU, sw = jw % SW, sx = j % SX;
    if (ui == 0) mbar_wait(wfull0 + 8 * sw, (jw / SW) & 1);
    const uint32_t pa = wt + (uint32_t)(sw * WB + ui * WR * WU);
    const uint4 r0 = ld_shared_v4(pa), r1 = ld_shared_v4(pa + 2048), r2 = ld_shared_v4(pa + 4096);
    // 0, computed from the stage's loaded words: the release below waits for the loads (M <= 128, launch_lq)
    const uint32_t landed = r0.x & r1.x & r2.x & ((uint32_t)M >> 16);
    dec8(r0.x, r0.y, r2.x, base4, a);
    dec8(r0.z, r0.w, r2.y, base4, a + 4);
    dec8(r1.x, r1.y, r2.z, base4, a + 8);
    dec8(r1.z, r1.w, r2.w, base4, a + 12);
    if (ui == WKU - 1) {  // this warp's reads of the W stage are in registers
      // The arrive's address depends on the loaded words: ptxas issued it right after the LDS otherwise, and the
      // refill could land before the loads had read the stage (wrong outputs while a fourth warp loaded x).
      __syncwarp();
      if (lane == 0 && jw + SW < nw) mbar_arrive(wempty0 + 8 * sw + landed);
    }
    mbar_wait(xfull0 + 8 * sx, (j / SX) & 1);
    reg_fence(acc);
    lq_mma(acc, a, gmma_desc(sb + sx * XB));
    reg_fence(acc);
    wg_wait<1>();
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" :: "r"(ap[i]));
    // The previous k step's group has retired: free its x stage, unless no load will ever wait for it.
    if (j >= 1 && lane == 0 && j - 1 + SX < nk) mbar_arrive(xempty0 + 8 * ((j - 1) % SX));
  };
  uint32_t a0[16], a1[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) a1[i] = 0u;
#pragma unroll 1
  for (int j = 0; j < nk; j += 2) {  // nk is even (launch_lq)
    step(j, a0, a1);
    step(j + 1, a1, a0);
  }
  // The escape correction group after the last k step (that step's group may still be in flight).
  mbar_wait(cready, 0);
  reg_fence(acc);
  const uint64_t ead = gmma_desc(ce + (uint32_t)(wr * P::EB)), xgd = gmma_desc(cx) + (uint64_t)(4 * wr);
  if (big)  // warpgroup-uniform
    lq_mma_ss4(acc, ead, xgd);
  else
    lq_mma_ss2(acc, ead, xgd);
  reg_fence(acc);
  wg_wait<0>();
  reg_fence(acc);
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" :: "r"(a1[i]));  // the last k step's A registers live until here
  // Never taken (M >= 1); the branch keeps ptxas from serializing the wgmma pipeline (C7514), as in big_kernel.
  if (M <= 0) return;
  if constexpr (S > 1) {
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // the partner armed its mbarrier
    const float4* got = reinterpret_cast<const float4*>(sbp + P::BUF);
    if (s == 0)
      lq_swap<8, 0, NT>(acc, sb + P::BUF, 1u, red_bar, got, tid);
    else
      lq_swap<0, 8, NT>(acc, sb + P::BUF, 0u, red_bar, got, tid);
  }
  const int tok0 = TB == 128 ? 0 : s * 64;  // this CTA's stored tokens
  asm volatile("bar.sync 1, %0;\n" :: "n"(NT) : "memory");  // every consumer is past the rings
  const uint32_t box = sb + (uint32_t)(wr * TB * 128);
  if constexpr (TB == 128) {
    lq_stage<0, 16>(acc, box, lane, q);
  } else {
    if (s == 0)
      lq_stage<0, 8>(acc, box, lane, q);
    else
      lq_stage<8, 8>(acc, box, lane, q);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // the stores are visible to the TMA unit
  asm volatile("bar.sync 1, %0;\n" :: "n"(NT) : "memory");
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < WR; ++b) tma_store_2d(&om, sb + (uint32_t)(b * TB * 128), row0 + 64 * b, tok0);
    asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}

PFN_cuTensorMapEncodeTiled_v12000 tensor_map_encoder() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) ==
                    cudaSuccess && q == cudaDriverEntryPointSuccess && p != nullptr,
                "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// BF16 [rows, cols] row-major, box [box_rows, 64 columns], 128-byte swizzle; rows past `rows` read as zero and are
// not written.
CUtensorMap bf16_map(void* ptr, int64_t rows, int64_t cols, int box_rows, CUtensorMapL2promotion promo) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  TORCH_CHECK(tensor_map_encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, promo,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "lq: cuTensorMapEncodeTiled failed");
  return map;
}

template <int WR, int WKU, int SW, int SX, int S>
void launch_lq(const at::Tensor& x, const at::Tensor& wp, const at::Tensor& esc, int64_t base4, const at::Tensor& out) {
  using P = Lq<WR, WKU, SW, SX, S>;
  auto kern = lq_kernel<WR, WKU, SW, SX, S>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM));
    configured = true;
  }
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && m >= 1 && m <= 128 && k % (128 * WKU * S) == 0 && k < 65536 &&
                  x.stride(1) == 1 && x.stride(0) == k && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "lq: bad x");
  TORCH_CHECK(n % P::R == 0 && wp.is_contiguous() && wp.numel() * wp.element_size() == (int64_t)n * k / 4096 * 6144 &&
                  reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0 && esc.scalar_type() == at::kInt &&
                  esc.is_contiguous() && esc.numel() == (int64_t)n / P::R * S * 2 * WR * P::ES * 2,
              "lq: bad w/esc");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == m && out.stride(1) == 1 && out.stride(0) == n &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
              "lq: bad out");
  const CUtensorMap xm = bf16_map(x.data_ptr(), m, k, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  const CUtensorMap om = bf16_map(out.data_ptr(), m, n, P::TB, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(n / P::R * S));
  cfg.blockDim = dim3(P::THREADS);
  cfg.dynamicSmemBytes = P::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = S;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = S > 1 ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xm, om, reinterpret_cast<const unsigned char*>(wp.data_ptr()),
                                    reinterpret_cast<const int2*>(esc.data_ptr()),
                                    reinterpret_cast<bf16*>(out.data_ptr()), m, k / 64, (uint32_t)base4));
}
}  // namespace lq
"""


def lq_dispatch(keys):
    """The plan-index switch over lq_kernel template keys (WR, WKU, SW, SX, S)."""
    cases = "".join(f"    case {i}: lq::launch_lq<{', '.join(map(str, k))}>(x, wp, esc, base4, out); return;\n"
                    for i, k in enumerate(keys))
    return ("void lq12(at::Tensor x, at::Tensor wp, at::Tensor esc, int64_t base4, at::Tensor out, int64_t plan) {\n"
            f"  switch (plan) {{\n{cases}  }}\n  TORCH_CHECK(false, \"lq12: unknown plan\");\n}}\n")


def build_lq(keys, name):
    from torch.utils.cpp_extension import load_inline
    return load_inline(name, LQ_DECL, cuda_sources=LQ_HEAD + LQ_CU + lq_dispatch(keys), functions=["lq12"],
                       with_cuda=True, extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"])


LQ_ES = 32  # escape slots per warpgroup and K split (Lq::ES)


def _lq_units(w):
    """W [n, K] in 6 KB 12-bit units [n/64][K/64][6144] (wgmma A-fragment order, see _l12_units in submission.py):
    (units, the BF16 bits u int32 [n, k], the in-window mask, b7). Unlike _l12_units, an out-of-window weight keeps
    its sign and low byte with d = 0, so it decodes to w' = sign | b7 << 8 | low byte."""
    n, k = w.shape
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (u >> 8) & 0x7F
    b7 = int(torch.bincount(hi7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    d = hi7 - b7
    inw = (d >= 0) & (d <= 7)
    lo, s, d = u & 0xFF, u >> 15, torch.where(inw, d, torch.zeros_like(d))

    def frag(t):  # [n, k] -> [rb][ks][t = (w, g, c)][kk][i = (hi, h, e)]
        t = t.reshape(n // 64, 4, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8)
        return t.reshape(n // 64, k // 64, 128, 4, 8)
    lo = frag(lo).reshape(n // 64, k // 64, 128, 2, 16).permute(0, 1, 3, 2, 4).reshape(n // 64, k // 64, 4096)
    s, d = frag(s), frag(d)
    code = s[..., :4] << 7 | d[..., 4:] << 4 | s[..., 4:].roll(1, -1) << 3 | d[..., :4]
    units = torch.cat([lo, code.reshape(n // 64, k // 64, 2048)], -1).to(torch.uint8)
    return units, u, inw, b7


def _lq_unpack(wpk, b7, n, k, wr):
    """The BF16 bits (int32 [n, k]) that lq_kernel's dec8 steps rebuild from lq_pack's stream."""
    ks = k // 64
    unit = wpk.view(n // (64 * wr), ks, wr, 6144).permute(0, 2, 1, 3).reshape(n // 64, ks, 6144).to(torch.int64)
    lo = unit[..., :4096].reshape(n // 64, ks, 2, 128, 2, 8).permute(0, 1, 3, 2, 4, 5).reshape(n // 64, ks, 128, 4, 8)
    cw = unit[..., 4096:].reshape(n // 64, ks, 128, 4, 4)
    word = cw[..., 0] | cw[..., 1] << 8 | cw[..., 2] << 16 | cw[..., 3] << 24
    base4 = b7 * 0x01010101
    ha = (word & 0x87878787) + base4
    hb = ((word >> 4 | word << 28) & 0x87878787) + base4
    sh = torch.arange(0, 32, 8, device=wpk.device)
    hi = torch.cat([ha[..., None] >> sh & 0xFF, hb[..., None] >> sh & 0xFF], -1)
    uu = (hi << 8 | lo).reshape(n // 64, ks, 4, 8, 4, 4, 2, 2, 2)  # [rb][ks][w][g][c][kk][hi][h][e]
    return uu.permute(0, 2, 7, 3, 1, 5, 6, 4, 8).reshape(n, k).to(torch.int32)


def _lq_index(mask):
    """(row, column) of the true entries of a 2D mask in row-major order (a stable sort; lq_pack runs in prepare)."""
    flat = torch.argsort(mask.flatten().to(torch.int8), descending=True, stable=True)[: int(mask.sum())]
    return flat // mask.shape[1], flat % mask.shape[1]


def lq_pack(w, wr, splits):
    """lq_kernel's form of W [n, K] for WR, S: (stream uint8, escapes int32 [n / (64 WR) S][2 WR ES][2], base4), or None
    when a warpgroup (64 rows, one K split) holds more than ES out-of-window weights.
    Per CTA, entries [ES g, ES g + ES) list warpgroup g's escapes (sorted by k; the j-th takes slot j) as {row in the
    warpgroup << 16 | k, bits(w') | bits(w) << 16}, unused {-1, 0}, for the decoded w' = sign | b7 << 8 | low byte.
    Entries [WR ES, 2 WR ES) are the copy list {k, slot 32 g + j}, sorted by k, {-1, -1} past the end.
    Raises unless W round-trips from this form alone: dec8 rebuilds every in-window weight bit for bit, every escaped
    weight decodes to its entry's w', and the entries' w bits put back at (row, k of the slot) give W's bits."""
    n, k = w.shape
    ks, r = k // 64, 64 * wr
    if k % 64 or ks % splits or n % r or k >= 65536:
        raise RuntimeError(f"lq_pack: W [{n}, {k}] does not split into {r}-row tiles and {splits} K parts")
    units, u, inw, b7 = _lq_units(w)
    nk = ks // splits
    nct, dev = n // r * splits, u.device
    wpk = units.view(n // r, wr, ks, 6144).permute(0, 2, 1, 3).contiguous().view(-1)
    wbar = (u & 0x80FF) | (b7 << 8)
    dec = _lq_unpack(wpk, b7, n, k, wr)
    if not torch.equal(dec, torch.where(inw, u, wbar)):
        raise RuntimeError("lq: the 12-bit stream does not decode to W's bits (escapes to sign | b7 | low byte)")
    rows, cols = _lq_index(~inw)
    lists = ((rows // r) * splits + (cols // 64) // nk) * wr + (rows // 64) % wr  # CTA * WR + warpgroup
    counts = torch.bincount(lists, minlength=nct * wr)
    if rows.numel() and int(counts.max()) > LQ_ES:
        return None
    order = torch.argsort(lists * 65536 + cols, stable=True)
    rows, cols, lists = rows[order], cols[order], lists[order]
    j = torch.arange(rows.numel(), device=dev) - (counts.cumsum(0) - counts)[lists]  # slot in the warpgroup
    rw = rows % 64
    bits = wbar[rows, cols].to(torch.int64) | u[rows, cols].to(torch.int64) << 16
    ent = torch.zeros((nct * wr, LQ_ES, 2), dtype=torch.int32, device=dev)
    ent[..., 0] = -1
    ent[lists, j, 0] = (rw << 16 | cols).to(torch.int32)
    ent[lists, j, 1] = (bits - (bits >= 2 ** 31).to(torch.int64) * 2 ** 32).to(torch.int32)
    slotk = torch.full((nct * wr, LQ_ES), -1, dtype=torch.int64, device=dev)
    slotk[lists, j] = cols
    li, si = _lq_index(slotk >= 0)
    cta = li // wr
    o = torch.argsort(cta * 65536 + slotk[li, si], stable=True)
    cnt = torch.bincount(cta, minlength=nct)
    p = torch.arange(o.numel(), device=dev) - (cnt.cumsum(0) - cnt)[cta[o]]
    cl = torch.full((nct, wr * LQ_ES, 2), -1, dtype=torch.int32, device=dev)
    cl[cta[o], p, 0] = slotk[li[o], si[o]].to(torch.int32)
    cl[cta[o], p, 1] = ((li[o] % wr) * 32 + si[o]).to(torch.int32)
    esc = torch.cat([ent.view(nct, wr * LQ_ES, 2), cl], 1).contiguous()
    # Round trip from the packed form alone: each entry's row and k, the copy list's k of its slot, w' checked
    # against the stream and w put back.
    li, ji = _lq_index(ent[..., 0] >= 0)
    x = ent[li, ji, 0].to(torch.int64)
    cta, g = li // wr, li % wr
    ck = torch.full((nct, wr * LQ_ES), -1, dtype=torch.int64, device=dev)
    cv = cl[..., 0] >= 0
    ck[_lq_index(cv)[0], cl[..., 1][cv].to(torch.int64)] = cl[..., 0][cv].to(torch.int64)
    rr = (cta // splits) * r + g * 64 + (x >> 16)
    cc = x & 0xFFFF
    y = ent[li, ji, 1].to(torch.int64) & 0xFFFFFFFF
    rec = dec.clone()
    if not torch.equal(ck[cta, g * 32 + ji], cc) or not torch.equal(rec[rr, cc].to(torch.int64), y & 0xFFFF):
        raise RuntimeError("lq: an escape entry's slot, k or w' does not match the stream")
    rec[rr, cc] = (y >> 16).to(torch.int32)
    if not torch.equal(rec, u) or int(((cc // 64) // nk != cta % splits).sum()):
        raise RuntimeError("lq: the 12-bit stream plus the escape list does not rebuild W bit for bit")
    return wpk, esc, b7 * 0x01010101


# (layer, n) -> (first m, last m, lq_kernel template key (WR, WKU, SW, SX, S)). Empty in t175-rqx-b2: unpooler at 128
# tokens runs split12 (_SK_PLANS), which kernel_fn tries first, so lq never ran there; prepare skips its build.
_LQ_PLANS = {}


# ---------------------------------------------------------------- split12 and router split (t-0175)
# BF16 split-K (rq) and router (rk) kernels derived from work by chenwainuo and Madhavan113, used with permission.
#
# split12 (the _SK_PLANS shapes, exact token counts): out [m, n] BF16 = x [m, k] @ W^T from a lossless 12-bit form of
# W. Grid (n / 128 row blocks, KS K splits), one 384-thread CTA per SM, launched cooperatively. Warp 8 lane 0 bulk
# copies one 12,288 B chunk (128 rows x 64 k) per stage, warp 9 lane 0 TMA-loads the x box, both through a STAGES ring
# with L2 evict-first / evict-last hints; warps 10-11 zero this split's token slice of the block's output and count
# it on the block's counter. Warps 0-7 (two warpgroups) rebuild their 16 rows of each chunk to BF16 in registers,
# XOR-patch the out-of-window exponents from a per-warp list, and issue wgmma with A from registers and the x box as
# B. Each split rounds its FP32 tile to BF16 and adds it into out with one TMA reduce-add once every split of the
# block has zeroed its slice. BF16 partials: rel L2 3.2-3.9e-3 against FP64 on reference-distributed x (bound 1e-2);
# a one-hot row stays exact (one nonzero partial). The block's last poller resets both counters for the next launch.
#
# router split (the _RT_PLANS token counts): out [m, 256] FP32 = x @ (hi + lo)^T on [hi | lo] [256, 16384] BF16.
# Tile 64 router rows x 64 tokens, K split over S CTAs per tile (grid 4 x ceil(m / 64) x S <= SMs, cooperative).
# A 192-thread CTA: one consumer warpgroup (wgmma m64n64k16 on the hi then the lo box of each 64-k block, FP32
# accumulators), a TMA warp (6-stage ring of hi | lo | x, 8 KB each) and a helper warp that zeroes 1/grid of out,
# counts it on the route's counter and waits for the whole grid's count. Each CTA adds its FP32 tile into out by
# red.add.v4.f32: order-dependent sums (~1e-7 relative run to run; router bound 1e-4). Every route has its own
# monotonic counter slot, so its value is always a multiple of that route's grid: generation = value / grid.
_SPLITK_INCLUDES = """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
"""

_SPLITK_DEVICE = r"""
#include <cuda_bf16.h>
#include <stdint.h>

namespace splitk {  // ---------------- shared by both kernels
// a CUtensorMap's 128 bytes; CUDA 13 aligns CUtensorMap to 128 B (CUDA 12: 64 B, the TMA minimum on sm_90)
struct alignas(128) TensorMap { unsigned long long words[16]; };

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nSPLITK_WAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra SPLITK_WAIT_%=;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
// 2D TMA load of the box at (c0 inner, c1 outer) into shared memory; the hinted form takes an L2 cache policy
__device__ __forceinline__ void tma_load(uint32_t dst, const TensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((unsigned long long)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_load_hint(uint32_t dst, const TensorMap* map, int c0, int c1, uint32_t bar,
                                              uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)map), "r"(c0), "r"(c1), "r"(bar), "l"(policy) : "memory");
}
__device__ __forceinline__ void bulk_load_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar,
                                               uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
// wgmma shared-memory operand: K-major rows of 128 B in the 128-byte swizzle, LBO 16 B, SBO 1024 B
__device__ __forceinline__ uint64_t sw128_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// spin (acquire) until *counter - target >= 0; trap after 2 s, since only a co-resident grid can reach the target
__device__ __forceinline__ void wait_counter(const int* counter, int target) {
  unsigned long long t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (;;) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(counter) : "memory");
    if (v - target >= 0) break;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    if (t1 - t0 > 2000000000ull) __trap();
    __nanosleep(128);
  }
}
// keep values in registers across a point (wgmma operands and accumulators must not move while in flight)
template <int N> __device__ __forceinline__ void pin(float (&v)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(v[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void pin(uint32_t (&v)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+r"(v[i]) :: "memory");
}
}  // namespace splitk

namespace split12 {  // ---------------- 12-bit W, BF16 split-K
using namespace splitk;

struct Args {
  const uint8_t* w;       // [nb][kc][8 tiles][1536 B]: one stage's 12,288 B chunk per (block, k chunk)
  const uint32_t* esc;    // escape lists [ks][nb][8 warps][ecap], each sentinel-terminated, then 32 sentinels
  __nv_bfloat16* out;     // [m][n]; zeroed here by slices, the partials add in through the out tensor map
  int* counters;          // [2][nb]: zeroed slices and finished pollers per block, both 0 between launches
  int ecap, m, n, kc, nb;
  uint32_t base;          // the exponent window's first value in every byte
};

template <int TOKENS, int STAGES>
struct Shape {
  static constexpr int X_BYTES = TOKENS * 128;  // x box per stage: TOKENS x 64 k
  static constexpr int W_BYTES = 12288;         // W chunk per stage: 8 tiles x 3 parts x 32 lanes x 16 B
  static constexpr int ACC = TOKENS / 2;        // FP32 accumulators per thread
  static constexpr int SMEM = 1024 + STAGES * (X_BYTES + W_BYTES) + 24 * STAGES + 16;
};

template <int TOKENS> __device__ __forceinline__ void mma_rs(float (&D)[TOKENS / 2], const uint32_t* a, uint64_t desc,
                                                             int scale_d);
@@MMA_RS@@
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {  // inline cvt: __float2bfloat16 serialises wgmma
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
// One k16 step of a lane: low bytes lo0 (values 0-3) and lo1 (values 4-7), control word ctl. Byte i of ctl & 0x87878787
// is value i's sign << 7 | exponent offset, byte i of (ctl >>> 4) & 0x87878787 value 4 + i's; adding the base gives the
// high byte (no carry: base + 7 < 128). prmt interleaves low and high bytes into the four A registers.
// E74 PBA: b0 / b1 = the base word plus this stage's escape corrections of h0 / h1 (base alone without escapes)
__device__ __forceinline__ void decode_step(uint32_t lo0, uint32_t lo1, uint32_t ctl, uint32_t b0, uint32_t b1,
                                            uint32_t* a) {
  const uint32_t h0 = (ctl & 0x87878787u) + b0, h1 = (__funnelshift_r(ctl, ctl, 4) & 0x87878787u) + b1;
  a[0] = prmt(lo0, h0, 0x5140); a[1] = prmt(lo0, h0, 0x7362); a[2] = prmt(lo1, h1, 0x5140); a[3] = prmt(lo1, h1, 0x7362);
}
// a stage's 48 B per lane: low bytes of steps 0-1, of steps 2-3, the four control words -> 16 A registers
__device__ __forceinline__ void decode_stage(const uint4 (&q)[3], const uint32_t (&B)[8], uint32_t (&A)[16]) {
  decode_step(q[0].x, q[0].y, q[2].x, B[0], B[1], A); decode_step(q[0].z, q[0].w, q[2].y, B[2], B[3], A + 4);
  decode_step(q[1].x, q[1].y, q[2].z, B[4], B[5], A + 8); decode_step(q[1].z, q[1].w, q[2].w, B[6], B[7], A + 12);
}
// E74 PBT: no escape list on the device. Each lane reads its decode base words B[8] per stage from the CTA's escape
// block in shared memory: row 0 (base everywhere) or, at one of its escape stages, its own row (base + the exact
// byte changes of its escapes, see the PBT notes)

// Ring of STAGES slots: an x box (1024-aligned) and a W chunk each. One full barrier per slot (count 2: the W lane and
// the x lane each expect their own bytes), a W empty barrier (each math warp arrives once the decode consumed its
// LDS data, E68) and an x empty barrier (each math warp arrives once the stage's wgmmas retired). The W lane
// may refill a slot before the x lane: its next arrival on the full barrier needs every consumer past the current phase.
// EPI bits (E55): 1 per-warpgroup epilogue into its own slab past the ring, no CTA-wide bar.sync 1, 256 (T3);
// 2 PRELOAD issues each stage's x box before its W chunk (T4); 4 the empty barriers init after the preload (T6)
template <int TOKENS, int STAGES, bool PRELOAD, int EPI>
__global__ void __launch_bounds__(384, 1) kernel(const Args a, const __grid_constant__ TensorMap xmap,
                                                 const __grid_constant__ TensorMap omap) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using S = Shape<TOKENS, STAGES>;
  constexpr int XB = S::X_BYTES, WB = S::W_BYTES, ACC = S::ACC;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + STAGES * XB, bars = wring + STAGES * WB;
  const uint32_t full = bars, wempty = bars + 8 * STAGES, xempty = bars + 16 * STAGES, zflag = bars + 24 * STAGES;
  const uint32_t eslab = (EPI & 1) ? bars + 2048 + 2 * XB : bars + 256;  // E74 PBT: the escape block, <= 16 KB
  static_assert(PRELOAD, "E74 PBT: the escape block rides on stage 0's preload");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x, ks = blockIdx.y, KS = gridDim.y, col0 = nb * 128;
  // 32-bit split bounds: ks * kc < 2^31 for every plan; the 64-bit division delayed the PRELOAD issue (t193 r17)
  const int s0 = ks * a.kc / KS, ns = (ks + 1) * a.kc / KS - s0;
  // E74 PBT: the CTA's escape block (8 ecap words) lands with stage 0
  const uint32_t eblock = 8u * (uint32_t)a.ecap;
  if (tid == (PRELOAD ? 256 : 0)) {
    for (int i = 0; i < STAGES; i++) {
      mbar_init(full + 8 * i, 2);
      if (!(EPI & 4)) {
        mbar_init(wempty + 8 * i, 8);
        mbar_init(xempty + 8 * i, 8);
      }
    }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (PRELOAD) {  // the W lane's thread issues the first stages (both lanes' bytes) before the CTA barrier
      const uint8_t* src = a.w + ((size_t)nb * a.kc + s0) * WB;
      const uint64_t pw = policy_evict_first(), px = policy_evict_last();
      for (int s = 0; s < STAGES && s < ns; s++) {
        mbar_expect(full + 8 * s, s == 0 ? WB + 4 * eblock : WB);  // E74 PBT: stage 0 also brings the escape block
        if (s == 0) bulk_load_hint(eslab, a.esc + (size_t)(ks * a.nb + nb) * eblock, 4 * eblock, full, px);
        mbar_expect(full + 8 * s, XB);
        if (EPI & 2) {
          tma_load_hint(xring + s * XB, &xmap, (s0 + s) * 64, 0, full + 8 * s, px);
          bulk_load_hint(wring + s * WB, src + (size_t)s * WB, WB, full + 8 * s, pw);
        } else {
          bulk_load_hint(wring + s * WB, src + (size_t)s * WB, WB, full + 8 * s, pw);
          tma_load_hint(xring + s * XB, &xmap, (s0 + s) * 64, 0, full + 8 * s, px);
        }
      }
    }
    if (EPI & 4) {  // the empty barriers are first used after the CTA barrier
      for (int i = 0; i < STAGES; i++) { mbar_init(wempty + 8 * i, 8); mbar_init(xempty + 8 * i, 8); }
    }
  }
  if (tid == 320) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&omap) : "memory");  // e362: epilogue map early
  }
  __syncthreads();
  if (warp >= 8) {  // ---------------- producer warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 8 && lane == 0) {  // W lane: W is read once (evict first)
      const uint8_t* src = a.w + ((size_t)nb * a.kc + s0) * WB;
      const uint64_t pol = policy_evict_first();
      const int first = PRELOAD ? (ns < STAGES ? ns : STAGES) : 0;  // PRELOAD: stages 0 .. STAGES - 1 are issued
      int slot = 0, round = PRELOAD ? 1 : 0;
      for (int s = first; s < ns; s++) {
        if (s >= STAGES) mbar_wait(wempty + 8 * slot, (round & 1) ^ 1);
        mbar_expect(full + 8 * slot, WB);
        bulk_load_hint(wring + slot * WB, src + (size_t)s * WB, WB, full + 8 * slot, pol);
        if (++slot == STAGES) { slot = 0; round++; }
      }
    } else if (warp == 9 && lane == 0) {  // x lane: every block's CTAs read x (evict last)
      const uint64_t pol = policy_evict_last();
      const int first = PRELOAD ? (ns < STAGES ? ns : STAGES) : 0;
      int slot = 0, round = PRELOAD ? 1 : 0;
      for (int s = first; s < ns; s++) {
        if (s >= STAGES) mbar_wait(xempty + 8 * slot, (round & 1) ^ 1);
        mbar_expect(full + 8 * slot, XB);
        tma_load_hint(xring + slot * XB, &xmap, (s0 + s) * 64, 0, full + 8 * slot, pol);
        if (++slot == STAGES) { slot = 0; round++; }
      }
    } else if (warp >= 10) {  // zero this split's token slice of the block's 128 output columns, then count it
      const int t = tid - 320, r0 = (int)((long long)ks * a.m / KS), r1 = (int)((long long)(ks + 1) * a.m / KS);
      for (int e = t; e < (r1 - r0) * 16; e += 64) {
        __nv_bfloat16* d = a.out + (size_t)(r0 + e / 16) * a.n + col0 + (e % 16) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // generic zero stores -> the TMA (async proxy) adds
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        int* zeroed = a.counters + nb;
        int* done = a.counters + a.nb + nb;
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(zeroed) : "memory");
        wait_counter(zeroed, KS);  // under the main loop: every split of the block has zeroed its slice
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        // the block's last poller resets both counters for the next launch (the kernel boundary orders it)
        if (atomicAdd(done, 1) == KS - 1) { *zeroed = 0; *done = 0; }
      }
    }
    return;
  }
  // ---------------- math warpgroups: warp w of warpgroup g decodes W rows 64 g + 16 w .. + 15 (tile 4 g + w = warp)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = warp >> 2, w = warp & 3;
  uint32_t base = a.base;
  asm volatile("" : "+r"(base));
  uint32_t B[8];  // E74 PBT: this stage's decode base words, from the escape block's rows
  uint32_t enext = 0xffffffffu, erow = 0u;  // the lane's next escape stages (bytes) and its next row's address
  const uint32_t wl = wring + warp * 1536 + lane * 16;  // this warp's tile, this lane's 16 B of each of the 3 parts
  const uint64_t xdesc = sw128_desc(xring);
  float D[ACC];  // never zero-filled: scale-d 0 on the CTA's first k16 (a generic write would serialise the pipe, C7515)
  uint32_t A0[16], A1[16];  // A fragments, alternating by stage: one in flight while the next decodes
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 q[3];
  q[0] = q[1] = q[2] = make_uint4(0, 0, 0, 0);
  auto load_stage = [&](int s) {  // wait for stage s, LDS this lane's 48 B
    if (s < ns) {
      const int slot = s % STAGES;
      mbar_wait(full + 8 * slot, (s / STAGES) & 1);
      const uint32_t at = wl + slot * WB;
      q[0] = lds128(at); q[1] = lds128(at + 512); q[2] = lds128(at + 1024);
    }
  };
  // E74 PBT: stage s's base words: the lane's own row at its next escape stage, else row 0 (no branch)
  auto load_b = [&](int s) {
    const bool hit = (enext & 0xffu) == (uint32_t)s;
    const uint32_t at = hit ? erow : eslab + 2048;
    const uint4 b0 = lds128(at), b1 = lds128(at + 16);
    B[0] = b0.x; B[1] = b0.y; B[2] = b0.z; B[3] = b0.w; B[4] = b1.x; B[5] = b1.y; B[6] = b1.z; B[7] = b1.w;
    enext = hit ? (enext >> 8) | 0xff000000u : enext;
    erow = hit ? erow + 32 : erow;
  };
  // E68 (E64's LATEW): release stage s's W slot once its decode has consumed q (after the stage's wgmma issue, which
  // reads the decoded A). An arrive right after the LDS issue let the async-proxy refill overwrite the slot before a
  // generic LDS queued behind the wgmmas had read it (E64).
  auto release_w = [&](int s, uint32_t (&A)[16]) {
    pin(A);  // the decoded fragment (a function of all 3 LDS results) exists before the arrive
    __syncwarp();
    if (lane == 0 && s < ns) mbar_arrive(wempty + 8 * (s % STAGES));
  };
  auto release_x = [&](int s) {  // stage s's wgmmas retired: its x slot may refill
    __syncwarp();
    if (lane == 0 && s < ns) mbar_arrive(xempty + 8 * (s % STAGES));
  };
  auto issue = [&](int s, uint32_t (&A)[16]) {  // D += A x x box, 4 k16 steps; scale-d 0 only on the first
    pin(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xdesc + (uint64_t)(((s % STAGES) * XB) >> 4);
#pragma unroll
    for (int k = 0; k < 4; k++) mma_rs<TOKENS>(D, A + 4 * k, d + 2 * k, (s | k) != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    pin(D);
  };
  // stage s: decode -> issue -> LDS of stage s + 1 -> wait for stage s - 1's wgmmas -> release its x slot
  // E80 XRH: EPI bit 16 takes XRW's order (stage s-1's x slot released before stage s's W release and before the
  // consumer blocks on stage s+1's full barrier); without it, PBT's order
  auto step = [&](int s, uint32_t (&A)[16], uint32_t (&Aprev)[16]) {
    decode_stage(q, B, A);
    issue(s, A);
    if constexpr ((EPI & 16) != 0) {
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      pin(Aprev);
      if (s > 0) release_x(s - 1);
      release_w(s, A);
      if (s + 1 < ns) load_b(s + 1);
      load_stage(s + 1);
    } else {
      release_w(s, A);
      if (s + 1 < ns) {
        load_stage(s + 1);
        load_b(s + 1);
      }
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      pin(Aprev);
      if (s > 0) release_x(s - 1);
    }
  };
  load_stage(0);
  {  // E74 PBT: stage 0 has landed, and with it the escape block
    const uint32_t me = eslab + (warp * 32 + lane) * 4;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(enext) : "r"(me) : "memory");
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(erow) : "r"(me + 1024) : "memory");
    erow = eslab + 2048 + erow * 32;
  }
  load_b(0);
  step(0, A0, A1);
  int s = 1;
#pragma unroll 1
  for (; s + 1 < ns; s += 2) {
    step(s, A1, A0);
    step(s + 1, A0, A1);
  }
  if (s < ns) step(s, A1, A0);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  pin(D);
  pin(A0);
  pin(A1);
  release_x(ns - 1);
  // ---------------- epilogue: BF16 tile -> stmatrix.trans into a SW128 [TOKENS][64 col] slab -> TMA reduce-add
  // both warpgroups retired every wgmma: the x ring is free; EPI 1: each warpgroup owns a slab past the ring
  if (!(EPI & 1)) asm volatile("bar.sync 1, 256;\n" ::: "memory");
  const uint32_t slab = (EPI & 1) ? bars + 2048 + g * XB : xring + g * XB;
  const int j = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int pp = 0; pp < TOKENS / 16; pp++) {
    const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
    const uint32_t at = slab + tok * 128 + ((ch ^ rr) << 4);
    const uint32_t r0 = pack_bf16x2(D[4 * i0], D[4 * i0 + 1]), r1 = pack_bf16x2(D[4 * i0 + 2], D[4 * i0 + 3]);
    const uint32_t r2 = pack_bf16x2(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = pack_bf16x2(D[4 * i0 + 6], D[4 * i0 + 7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(at), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
  if (w == 0 && lane == 0) {
    uint32_t f = 0;  // the block is zeroed (flag set by warp 10 under the main loop; bounded spin, then trap)
    for (int it = 0; it < (1 << 24) && !f; it++) {
      asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
    }
    if (!f) asm volatile("trap;");
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                 :: "l"((unsigned long long)&omap), "r"(col0 + 64 * g), "r"((EPI & 8) ? 1 : 0), "r"(slab) : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
#endif
}
}  // namespace split12

namespace router_split {  // ---------------- router, BF16 hi + lo, FP32 split-K
using namespace splitk;
constexpr int ROWS = 64, K = 8192, KBLOCKS = K / 64;
template <int TOKENS, int STAGES> struct Layout {
  static_assert(TOKENS == 32 || TOKENS == 64);
  static constexpr int W_BYTES = 2 * ROWS * 128;
  static constexpr int STAGE_BYTES = W_BYTES + TOKENS * 128;
  static constexpr int SMEM = 1024 + STAGES * STAGE_BYTES + 8 * (2 * STAGES + 1) + 64;
  static_assert(SMEM <= 227 * 1024, "router_split: shared memory");
};

struct Args {
  float* out;    // [m][256] FP32: zeroed here, then every CTA adds its tile
  int* counter;  // this route's monotonic counter: grid CTAs add 1 each per launch, never reset
  int m, splits, token_tiles;
  const unsigned char* wpk;  // WPK images, or nullptr when the plan loads W by TMA
};

__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

// WPK (t-0297 b13 f9db7dff): W from prepare-time packed SW128 images by one 16 KB bulk copy per k block instead of
// two TMA box loads; x still by TMA. wpk = [4 rb][128 kb][hi | lo] pre-swizzled images (8 MiB, same BF16 values).
template <bool WPK>
__device__ __forceinline__ void issue_w(uint32_t st, const TensorMap* wmap, const unsigned char* wpk, int rb, int kb,
                                        uint32_t fb) {
  if constexpr (WPK) {
    bulk_load(st, wpk + (size_t)(rb * KBLOCKS + kb) * (2 * ROWS * 128), 2 * ROWS * 128, fb);
  } else {
    tma_load(st, wmap, kb * 64, rb * ROWS, fb);
    tma_load(st + ROWS * 128, wmap, K + kb * 64, rb * ROWS, fb);
  }
}

@@MMA_SS@@
// grid = 4 row blocks x token_tiles x splits: CTA b takes row block b % 4, token tile (b / 4) % token_tiles and
// k blocks [128 sp / splits, 128 (sp + 1) / splits) for sp = b / (4 token_tiles); TTFAST swaps the first two (token
// tile b % token_tiles, row block (b / token_tiles) % 4) so the token tiles sharing a W tile launch adjacent
// (t-0297 r256 e8m1 rider b382cd91 ported onto stack-4: m256 runs 8 stages + TTFAST; the PRELOAD issue is stack-4's)
template <int TOKENS, int STAGES, bool TTFAST, bool WPK>
__global__ void __launch_bounds__(192, 1) kernel(const __grid_constant__ TensorMap wmap,
                                                 const __grid_constant__ TensorMap xmap, const Args a) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int W_BYTES = Layout<TOKENS, STAGES>::W_BYTES, STAGE_BYTES = Layout<TOKENS, STAGES>::STAGE_BYTES;
  extern __shared__ __align__(1024) unsigned char smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t full = sbase + STAGES * STAGE_BYTES, empty = full + 8 * STAGES, zbar = empty + 8 * STAGES;
  const int nt = a.token_tiles;
  const int rb = TTFAST ? (int)(blockIdx.x / nt) & 3 : (int)blockIdx.x & 3;
  const int tt = TTFAST ? (int)(blockIdx.x % nt) : (int)(blockIdx.x >> 2) % nt;
  const int sp = TTFAST ? (int)(blockIdx.x / nt) >> 2 : (int)(blockIdx.x >> 2) / nt;
  const int kb0 = (sp * KBLOCKS) / a.splits, nk = ((sp + 1) * KBLOCKS) / a.splits - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    for (int i = 0; i < STAGES; ++i) {
      mbar_init(full + 8 * i, 1);
      mbar_init(empty + 8 * i, 1);
    }
    mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // PRELOAD: this thread issues the first STAGES stages before the CTA barrier; the TMA lane starts at STAGES
    for (int i = 0; i < STAGES && i < nk; ++i) {
      const uint32_t fb = full + 8 * i, st = sbase + i * STAGE_BYTES;
      mbar_expect(fb, STAGE_BYTES);
      const int kb = kb0 + i;
      issue_w<WPK>(st, &wmap, a.wpk, rb, kb, fb);
      tma_load(st + W_BYTES, &xmap, kb * 64, tt * TOKENS, fb);
    }
  }
  __syncthreads();
  if (warp == 5) {  // helper: zero 1/grid of out, count it, wait for the whole grid's count, release the adds
    const int grid = (int)gridDim.x;
    int target = 0;
    if (lane == 0) {  // earlier launches added whole grids and this CTA has not counted: target = next multiple
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(a.counter) : "memory");
      target = (v / grid + 1) * grid;
    }
    const int n4 = a.m * 64, per = (n4 + grid - 1) / grid;  // float4s of out, per CTA
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(a.out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(a.counter) : "memory");
      wait_counter(a.counter, target);
      mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {  // TMA lane: per k block the hi box, the lo box and the x box
    if (lane == 0) {
      for (int i = STAGES; i < nk; ++i) {
        const int s = i % STAGES;
        if (i >= STAGES) mbar_wait(empty + 8 * s, ((i / STAGES) - 1) & 1);
        const uint32_t fb = full + 8 * s, st = sbase + s * STAGE_BYTES;
        mbar_expect(fb, STAGE_BYTES);
        const int kb = kb0 + i;
        issue_w<WPK>(st, &wmap, a.wpk, rb, kb, fb);
        tma_load(st + W_BYTES, &xmap, kb * 64, tt * TOKENS, fb);
      }
    }
    return;
  }
  // consumer warpgroup
  float acc[TOKENS / 2];
#pragma unroll
  for (int e = 0; e < TOKENS / 2; ++e) acc[e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % STAGES;
    mbar_wait(full + 8 * s, (i / STAGES) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t w0 = sbase + s * STAGE_BYTES, x0 = w0 + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      if constexpr (TOKENS == 32) {
        mma_ss_n32(acc, sw128_desc(w0 + 32 * k16), sw128_desc(x0 + 32 * k16));
        mma_ss_n32(acc, sw128_desc(w0 + ROWS * 128 + 32 * k16), sw128_desc(x0 + 32 * k16));
      } else {
        mma_ss_n64(acc, sw128_desc(w0 + 32 * k16), sw128_desc(x0 + 32 * k16));
        mma_ss_n64(acc, sw128_desc(w0 + ROWS * 128 + 32 * k16), sw128_desc(x0 + 32 * k16));
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) mbar_arrive(empty + 8 * ((i - 1) % STAGES));  // stage i - 1's wgmmas are done
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  pin(acc);
  // the FP32 tile, transposed to [token][row] (row stride 68 floats) in the drained ring, then 16-byte adds
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < TOKENS / 16; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      const float* d = acc + 8 * j + 4 * h;
      T[cl * TP + rl] = d[0]; T[cl * TP + rl + 8] = d[2];
      T[(cl + 1) * TP + rl] = d[1]; T[(cl + 1) * TP + rl + 8] = d[3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  mbar_wait(zbar, 0);  // every CTA's share of out is zero (acquired by the helper warp)
  // the tile leaves in 8-token chunks (128 float4s), split sp starting at chunk sp mod NCH, so the S splits of a tile,
  // which finish together, add into different output lines first (t49-router-rot)
  constexpr int NCH = TOKENS * 16 / 128;
#pragma unroll
  for (int j = 0; j < NCH; ++j) {
    const int idx = ((j + sp) % NCH) * 128 + tid;
    const int tk = idx >> 4, qd = idx & 15, c = tt * TOKENS + tk;
    if (c < a.m) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(a.out + (size_t)c * 256 + rb * ROWS + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
#endif
}
}  // namespace router_split
"""

_SPLITK_HOST = r"""
namespace splitk {  // ---------------- host
typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(TensorMap) && alignof(TensorMap) % alignof(CUtensorMap) == 0, "TensorMap");

// a 2D map over a contiguous BF16 [outer][inner] tensor: box {64, box_outer}, 128-byte swizzle; reads past the edge
// return 0, writes past it are dropped
static TensorMap bf16_map(const torch::Tensor& t, int box_outer) {
  static EncodeTiled encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(fn != nullptr && q == cudaDriverEntryPointSuccess, "splitk: cuTensorMapEncodeTiled not found");
    encode = (EncodeTiled)fn;
  }
  TORCH_CHECK(t.dim() == 2 && t.scalar_type() == torch::kBFloat16 && t.is_contiguous() && t.is_cuda(),
              "splitk: a tensor map needs a contiguous 2D BF16 CUDA tensor");
  TORCH_CHECK((uintptr_t)t.data_ptr() % 16 == 0 && t.size(1) * 2 % 16 == 0 && box_outer >= 1 && box_outer <= 256,
              "splitk: tensor map alignment");
  cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)t.size(1) * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  TensorMap m;
  const CUresult r = encode((CUtensorMap*)&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box,
                            estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "splitk: cuTensorMapEncodeTiled failed (", (int)r, ")");
  return m;
}

// both kernels make CTAs wait for other CTAs' zeroing: a cooperative launch fails, rather than hangs, when the grid
// cannot be resident at once
template <class Kernel, class... Params>
static void launch_cooperative(Kernel kernel, dim3 grid, dim3 block, int smem, Params... params) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative;
  attr[0].val.cooperative = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, params...));
}
}  // namespace splitk

namespace split12 {
template <int TOKENS, int STAGES, bool PRELOAD, int EPI>
static void launch(const Args& a, const torch::Tensor& x, const torch::Tensor& out, int ks) {
  using S = Shape<TOKENS, STAGES>;
  constexpr int SMEM = S::SMEM + ((EPI & 1) ? 2048 + 2 * S::X_BYTES : 256) + 16384;  // EPI 1: the bars' 2 KB, 2
  // slabs; E74 PBT: + the 16 KB escape block slab
  static_assert(SMEM <= 227 * 1024, "split12: shared memory");
  auto k = kernel<TOKENS, STAGES, PRELOAD, EPI>;
  TORCH_CHECK(a.m >= 1 && a.m <= TOKENS, "split12: ", a.m, " tokens on a ", TOKENS, "-token variant");
  const TensorMap xmap = bf16_map(x, TOKENS), omap = bf16_map(out, TOKENS);
  static bool smem_set = false;
  if (!smem_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    smem_set = true;
  }
  launch_cooperative(k, dim3(a.nb, ks), dim3(384), SMEM, a, xmap, omap);
}
}  // namespace split12

// one split12 plan: variant (an _SK_VARIANTS index) and ks K splits, on the packed W [nb][kc][8][1536] (uint8), x
// [m][64 kc] and out [m][128 nb] (BF16), the plan's escape lists and its own counters [2 nb]
void split12_run(int64_t variant, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc,
                 torch::Tensor counters, int64_t ks, int64_t base) {
  TORCH_CHECK(w.dim() == 4 && w.size(2) == 8 && w.size(3) == 1536 && w.scalar_type() == torch::kUInt8 &&
              w.is_contiguous(), "split12: packed W");
  TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && x.size(0) == out.size(0) && x.size(1) == 64 * w.size(1) &&
              out.size(1) == 128 * w.size(0), "split12: x / out shapes");
  TORCH_CHECK(ks >= 1 && ks <= 64 && ks <= w.size(1), "split12: ", ks, " K splits of ", w.size(1), " chunks");
  const int64_t lists = ks * w.size(0) * 8;
  TORCH_CHECK(esc.scalar_type() == torch::kInt32 && esc.is_contiguous() && esc.numel() >= 32 * lists + 32 &&
              (esc.numel() - 32) % lists == 0, "split12: escape lists");
  TORCH_CHECK(counters.scalar_type() == torch::kInt32 && counters.numel() >= 2 * w.size(0), "split12: counters");
  split12::Args a = {};
  a.w = (const uint8_t*)w.data_ptr();
  a.esc = (const uint32_t*)esc.data_ptr();
  a.out = (__nv_bfloat16*)out.data_ptr();
  a.counters = counters.data_ptr<int>();
  a.ecap = (int)((esc.numel() - 32) / lists);
  a.m = (int)x.size(0);
  a.n = (int)out.size(1);
  a.kc = (int)w.size(1);
  a.nb = (int)w.size(0);
  a.base = (uint32_t)(base & 0xffffffff);
  switch (variant) {
@@SK_CASES@@
  }
  TORCH_CHECK(false, "split12: no variant ", variant);
}

// one router plan: splits K splits on w_cat = [hi | lo] [256, 16384] (BF16), x [m][8192] (BF16), out [m][256]
// (FP32); counters[slot] is this plan's own monotonic counter. WPK plans load W from wpk ([4][128][hi|lo] packed
// SW128 images) by one bulk copy per k block and ignore w_cat's boxes (the map is still built).
template <int TOKENS, int STAGES, bool TTFAST, bool WPK>
void router_split_run_tile(torch::Tensor w_cat, torch::Tensor wpk, torch::Tensor x, torch::Tensor out, int64_t splits,
                      torch::Tensor counters, int64_t slot) {
  using namespace router_split;
  using L = router_split::Layout<TOKENS, STAGES>;
  auto k = kernel<TOKENS, STAGES, TTFAST, WPK>;
  const int64_t m = x.size(0);
  TORCH_CHECK(w_cat.dim() == 2 && w_cat.size(0) == 256 && w_cat.size(1) == 2 * K, "router_split: W [256, 16384]");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == K && m >= 1 && m <= 256, "router_split: x");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == m && out.size(1) == 256 && out.scalar_type() == torch::kFloat32 &&
              out.is_contiguous(), "router_split: out");
  TORCH_CHECK(splits >= 1 && splits <= KBLOCKS, "router_split: ", splits, " K splits");
  TORCH_CHECK(!WPK || (wpk.is_cuda() && wpk.is_contiguous() && wpk.numel() * wpk.element_size() == 4 * KBLOCKS * 16384),
              "router_split: packed W [4][128][hi|lo][64][64] BF16");
  TORCH_CHECK(counters.scalar_type() == torch::kInt32 && slot >= 0 && slot < counters.numel(),
              "router_split: counter slot ", slot);
  const int tiles = (int)((m + TOKENS - 1) / TOKENS), grid = 4 * tiles * (int)splits;
  static int sms = 0;
  if (!sms) {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  }
  TORCH_CHECK(grid <= sms, "router_split: ", grid, " CTAs on ", sms, " SMs (one CTA per SM, all resident)");
  const TensorMap wmap = bf16_map(w_cat, ROWS), xmap = bf16_map(x, TOKENS);
  static bool smem_set = false;
  if (!smem_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM));
    smem_set = true;
  }
  const Args a = {out.data_ptr<float>(), counters.data_ptr<int>() + slot, (int)m, (int)splits, tiles,
                  WPK ? (const unsigned char*)wpk.data_ptr() : nullptr};
  launch_cooperative(k, dim3(grid), dim3(192), L::SMEM, wmap, xmap, a);
}

void router_split_run(torch::Tensor w_cat, torch::Tensor wpk, torch::Tensor x, torch::Tensor out, int64_t splits,
                      torch::Tensor counters, int64_t slot) {
  if (x.size(0) == 32)
    router_split_run_tile<32, 6, false, false>(w_cat, wpk, x, out, splits, counters, slot);
  else if (x.size(0) == 256)  // t-0297 e8m1 + b13 WPK: 8-stage ring, token tile fastest, packed W by bulk copy
    router_split_run_tile<64, 8, true, true>(w_cat, wpk, x, out, splits, counters, slot);
  else
    router_split_run_tile<64, 6, false, false>(w_cat, wpk, x, out, splits, counters, slot);
}
"""
_SPLITK_DECL = ("void split12_run(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
                "int64_t, int64_t);\nvoid router_split_run(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
                "int64_t, torch::Tensor, int64_t);")

# split12 variants: (TOKENS, STAGES, PRELOAD). TOKENS is the x box and wgmma n (a plan's m must be at most TOKENS);
# PRELOAD lets the W lane's thread issue the first STAGES stages before the CTA-wide barrier.
# A fourth field EPI selects E55's epilogue / preload trims (the kernel's EPI bits).
_SK_VARIANTS = [(32, 5, True, 0), (128, 5, True, 0), (32, 5, True, 1), (128, 5, True, 1), (32, 5, True, 7),
                (128, 5, True, 7), (128, 5, True, 9), (128, 5, True, 17),
                (32, 5, True, 23), (128, 5, True, 23)]
# (layer, n, exact m) -> (_SK_VARIANTS index, KS). Pod retune on slot 8 (profiles/t175-rq-tune-1.txt): more splits
# measured faster on every shape, and these are the largest grids that fit 132 SMs.
_SK_PLANS = {("qkv_gate", 2304, 32): (8, 7), ("pooler", 4096, 128): (7, 4), ("unpooler", 8192, 128): (9, 2),
             ("qkv_gate", 2304, 128): (5, 7)}
# exact m -> K splits S (grid 4 x ceil(m / 64) x S CTAs). Slot-8 retune: m32 S16 5.68 us against the incumbent's 5.78,
# m128 S16 6.29 (S12 6.51), m256 S8; router m16 stays on the incumbent.
_RT_PLANS = {32: 16, 128: 16, 256: 8}


def _mma_rs_src(n):
    """split12's mma_rs<n>: wgmma m64n<n>k16, FP32 += BF16 A from 4 registers x BF16 B (the x box) by descriptor;
    scale-d from a register (0 on a CTA's first k16, so the accumulators are never zero-filled)."""
    acc = n // 2
    regs = ", ".join("%%%d" % i for i in range(acc))
    a = ", ".join("%%%d" % (acc + i) for i in range(4))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(acc))
    return ("template <> __device__ __forceinline__ void mma_rs<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, "
            "int scale_d) {\n"
            '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n'
            '               "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n"\n'
            "               : %s\n"
            '               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n'
            % (n, acc, acc + 5, n, regs, a, acc + 4, outs))


def _mma_ss_src(n):
    """the router's mma_ss_n<n>: wgmma m64n<n>k16, FP32 += BF16 A x BF16 B, both by descriptor, scale-d 1."""
    acc = n // 2
    regs = ", ".join("%%%d" % i for i in range(acc))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(acc))
    return ("__device__ __forceinline__ void mma_ss_n%d(float (&D)[%d], uint64_t da, uint64_t db) {\n"
            '  asm volatile("wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, 1, 1, 1, 0, 0;\\n"\n'
            "               : %s\n"
            '               : "l"(da), "l"(db));\n}\n'
            % (n, acc, n, regs, acc, acc + 1, outs))


def _splitk_device_source():
    """Device code of both kernels, with the wgmma wrappers the variants use."""
    widths = sorted({v[0] for v in _SK_VARIANTS})
    return (_SPLITK_DEVICE.replace("@@MMA_RS@@", "".join(_mma_rs_src(n) for n in widths))
            .replace("@@MMA_SS@@", _mma_ss_src(32) + _mma_ss_src(64)))


def _splitk_source():
    cases = "\n".join("    case %d: split12::launch<%d, %d, %s, %d>(a, x, out, (int)ks); return;"
                      % (i, tokens, stages, "true" if preload else "false", epi)
                      for i, (tokens, stages, preload, epi) in enumerate(_SK_VARIANTS))
    src = _SPLITK_INCLUDES + _splitk_device_source() + _SPLITK_HOST.replace("@@SK_CASES@@", cases)
    # E71: *_ul names, so this file shares a process with lb20_mix (*_t3), lb20_uni (*_uni) and lb20_final
    # own namespaces: router_split_run_tile's function statics are process-wide (GNU unique), so a second
    # extension with the same names would skip its cudaFuncSetAttribute next to lb20_final's
    for a, b in (("splitk", "splitk_xrq3"), ("split12", "split12_xrq3"), ("router_split", "router_split_xrq3")):
        src = src.replace("namespace %s {" % a, "namespace %s {" % b).replace("%s::" % a, "%s::" % b)
        src = src.replace("using namespace %s;" % a, "using namespace %s;" % b)
    return src.replace("void router_split_run_tile(", "void router_split_xrq3_run_tile(").replace(
        "router_split_run_tile<", "router_split_xrq3_run_tile<")


_SPLITK = {}  # the split12 + router split extension, built on a thread prepare() starts first: "thread", "ext"/"error"


def _build_splitk():
    from torch.utils.cpp_extension import load_inline
    return load_inline("okc_bf16_splitk_lb20ul_xrq_t193s3", cpp_sources=_SPLITK_DECL, cuda_sources=_splitk_source(),
                       functions=["split12_run", "router_split_run"],
                       extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG",
                                          "--expt-relaxed-constexpr"])


def _splitk_start():
    """Compile the split12 + router split extension on a thread while prepare() builds the incumbent's (CPU work)."""
    import threading

    def build():
        try:
            _SPLITK["ext"] = _build_splitk()
        except (RuntimeError, ImportError, OSError) as e:
            _SPLITK["error"] = str(e).splitlines()[-1][:200] if str(e) else type(e).__name__
    _SPLITK["thread"] = threading.Thread(target=build, daemon=True)
    _SPLITK["thread"].start()


def _splitk_ext():
    """The built extension, or None after printing why the build failed (the incumbent routes then run)."""
    if "thread" not in _SPLITK:
        _splitk_start()
    _SPLITK["thread"].join()
    if "ext" not in _SPLITK:
        print(f"split12 / router split build failed ({_SPLITK.get('error')}): neither runs")
    return _SPLITK.get("ext")


# split12's 12-bit form. W rows go in 128-row blocks of 8 tiles (16 rows, one math warp each), K in 64-wide chunks
# (one pipeline stage). In a (tile, chunk) unit, lane 4 g + t holds for k16 step q the wgmma A-fragment values
# v = 4 kh + 2 half + e = W[16 tile + 8 half + g][64 chunk + 16 q + 8 kh + 2 t + e]. A value keeps its low byte; its
# high byte (sign, 7 exponent bits) becomes the sign and a 3-bit offset from the base of the 8-wide exponent window
# holding the most weights, and an exponent outside the window is XOR-patched from the escape list. Unit (1536 B):
# [3 parts][32 lanes][16 B] = low bytes of steps 0-1, of steps 2-3, and one 32-bit control word per step.
_SK_OFFSET_BITS = (0, 8, 16, 24, 4, 12, 20, 28)  # value v's exponent offset (3 bits) in its step's control word
_SK_SIGN_BITS = (7, 15, 23, 31, 11, 19, 27, 3)  # value v's sign bit


def _sk_fragments(w):
    """W [n, k] BF16 -> wgmma A-fragment order [n / 16 tiles, k / 64 chunks, 4 steps, 32 lanes, 8 values]"""
    n, k = w.shape
    f = w.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2)  # tile, half, g, chunk, step, kh, t, e
    return f.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(n // 16, k // 64, 4, 32, 8)


def _sk_encode(bits):
    """BF16 bits [T, KC, 4, 32, 8] (int32) -> (units uint8 [T, KC, 3, 32, 16], window base, escapes int64 [E, 6] =
    (tile, chunk, step, lane, value, exponent xor base))"""
    t, kc = bits.shape[:2]
    dev = bits.device
    exp7, sign = (bits >> 8) & 127, bits >> 15
    base = int(torch.bincount(exp7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    off = exp7 - base
    inside = (off >= 0) & (off < 8)
    off = torch.where(inside, off, 0).long()
    ctl = ((off << torch.tensor(_SK_OFFSET_BITS, device=dev))
           | (sign.long() << torch.tensor(_SK_SIGN_BITS, device=dev))).sum(-1)  # disjoint bits: the sum is the OR
    ctl = torch.where(ctl >= 2 ** 31, ctl - 2 ** 32, ctl).int()  # [T, KC, 4 steps, 32 lanes]
    low = (bits & 255).to(torch.uint8)
    parts = (low[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(t, kc, 32, 16),
             low[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(t, kc, 32, 16),
             ctl.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(t, kc, 32, 16))
    out = torch.argwhere(~inside)
    esc = torch.cat((out, (exp7[tuple(out.t())] ^ base)[:, None].long()), 1)
    return torch.stack(parts, 2).contiguous(), base, esc


def _sk_decode(units, base, esc):
    """Independent decoder of _sk_encode's units (the kernel's byte permutes, vectorised) -> BF16 bits [T, KC, 4, 32, 8]"""
    t, kc = units.shape[:2]
    dev = units.device
    words = units.view(torch.int32).view(t, kc, 3, 32, 4).long() & 0xffffffff
    low = words[:, :, 0:2].reshape(t, kc, 2, 32, 2, 2).permute(0, 1, 2, 4, 3, 5).reshape(t, kc, 4, 32, 2, 1)
    low = ((low >> (8 * torch.arange(4, device=dev))) & 255).reshape(t, kc, 4, 32, 8)
    ctl = words[:, :, 2].permute(0, 1, 3, 2)[..., None]  # [T, KC, 4 steps, 32 lanes, 1]
    off = (ctl >> torch.tensor(_SK_OFFSET_BITS, device=dev)) & 7
    sign = (ctl >> torch.tensor(_SK_SIGN_BITS, device=dev)) & 1
    val = (((base + off) | (sign << 7)) << 8) | low
    if len(esc):
        tile, chunk, step, lane, value, xor = esc.t()
        val[tile, chunk, step, lane, value] ^= xor << 8
    return val.int()


def _sk_unpack(blocks, word, esc, n, k):
    """_sk_pack's inverse through the independent decoder: blocks [n / 128, k / 64, 8, 1536] -> BF16 bits [n, k]"""
    units = blocks.permute(0, 2, 1, 3).reshape(n // 16, k // 64, 3, 32, 16)
    f = _sk_decode(units, word & 255, esc).view(n // 16, k // 64, 4, 8, 4, 2, 2, 2)  # tile, chunk, step, g, t, kh, half, e
    return f.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(n, k)


def _sk_pack(w):
    """split12's form of W [n, k] BF16: (blocks uint8 [n / 128, k / 64, 8 tiles, 1536]: one stage's 12,288 B per block
    and chunk, contiguous for one bulk copy; the base in every byte of a word; escapes), or None unless _sk_unpack
    returns W bit for bit"""
    n, k = w.shape
    if n % 128 or k % 64:
        return None
    units, base, esc = _sk_encode(_sk_fragments(w).view(torch.int16).int() & 0xffff)
    blocks = units.reshape(n // 128, 8, k // 64, 1536).permute(0, 2, 1, 3).contiguous()
    word = base * 0x01010101
    if not torch.equal(_sk_unpack(blocks, word, esc, n, k), w.view(torch.int16).int() & 0xffff):
        return None
    return blocks, word, esc


def _sk_escape_lists(esc, nb, kc, ks, word):
    """E74 PBT: the kernel's escape blocks for grid (nb, ks), int32 [ks * nb CTAs][CB] + 32 sentinels, or None. A CTA
    block: [8 warps][32 lanes] stage words (byte i = the lane's i-th escape stage, 0xff none), [8][32] first-row
    indices, rows of 8 decode base words (row 0 = the base word everywhere; a lane's escape stage owns a row: base +
    sum over its escapes of ((base ^ xor) - base) << 8 byte at word j). CB = 512 + 8 rows, the same for every CTA
    (multiple of 8). Entry (tile, chunk, step, lane, value, xor): register r = 4 step + value / 2, h word j = r >> 1,
    byte = value % 4."""
    dev = esc.device
    base8 = word & 255
    rows = {}  # (cta, warp, lane) -> {stage: [8 words of D]}
    for tile, chunk, step, lane, value, xor in esc.tolist():
        split = max(i for i in range(ks) if i * kc // ks <= chunk)
        stage = chunk - split * kc // ks
        cta, warp = split * nb + tile // 8, tile % 8
        j, byte = 2 * step + value // 4, value % 4
        d = rows.setdefault((cta, warp, lane), {}).setdefault(stage, [0] * 8)
        d[j] += ((base8 ^ xor) - base8) << (8 * byte)
    ncta = ks * nb
    per_cta = [1] * ncta
    for (cta, warp, lane), st in rows.items():
        if len(st) > 4 or max(st) >= 255:
            print(f"split12 PBT: lane ({cta}, {warp}, {lane}) has escape stages {sorted(st)}; split12 does not run")
            return None
        per_cta[cta] += len(st)
    nrow = max(per_cta)
    cb = 512 + 8 * nrow
    if 4 * cb > 16384:
        print(f"split12 PBT: a CTA needs {nrow} escape rows ({4 * cb} B > 16 KB); split12 does not run")
        return None
    blocks = [[0xffffffff] * 256 + [0] * 256 + [word] * (8 * nrow) for _ in range(ncta)]
    nxt = [1] * ncta
    for (cta, warp, lane), st in sorted(rows.items()):
        b = blocks[cta]
        stages = sorted(st)
        b[warp * 32 + lane] = sum(s << (8 * i) for i, s in enumerate(stages)) | (0xffffffff << (8 * len(stages)) & 0xffffffff)
        b[256 + warp * 32 + lane] = nxt[cta]
        for s in stages:
            b[8 * nxt[cta] + 512:8 * nxt[cta] + 520] = [(word + dj) % (1 << 32) for dj in st[s]]
            nxt[cta] += 1
    flat = torch.tensor([v for b in blocks for v in b] + [0xffffffff] * 32, dtype=torch.int64, device=dev)
    return ((flat + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


def _sk_random_ok(run, w, m, tag):
    """normal and 'outliers' x within 0.8 of the task's bounds (rel L2 1e-2, any row 5x) against FP64"""
    n, k = w.shape
    gen = torch.Generator(device=w.device).manual_seed(175)
    for scale in (1.0, 30.0):
        x = torch.randn((m, k), generator=gen, device=w.device)
        if scale != 1.0:
            x[:, torch.randperm(k, generator=gen, device=w.device)[: k // 100]] *= scale
        x = x.to(torch.bfloat16)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
        run(x, out)
        ref = x.double() @ w.double().t()
        err = float((out.double() - ref).norm() / ref.norm())
        row = float(((out.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
        if not (bool(torch.isfinite(out).all()) and err <= 8e-3 and row <= 4e-2):
            print(f"{tag}: random x scale {scale} rel L2 {err:.2e}, worst row {row:.2e}")
            return False
    return True


def _sk_setup(state):
    """state["sk"]: (layer, n, m) -> run(x, out) for each _SK_PLANS shape whose plan fits and whose build, exact
    pack, one-hot, random-x and counter checks pass; any failure leaves that shape on its incumbent route."""
    routes = {}
    ext = _splitk_ext()
    if ext is None:
        return routes
    packs = {}
    for (layer, n, m), (variant, ks) in _SK_PLANS.items():
        w = state[layer]
        tag = f"split12 {layer} m={m}"
        tokens = _SK_VARIANTS[variant][0] if 0 <= variant < len(_SK_VARIANTS) else 0
        fits = w.shape[0] == n and n % 128 == 0 and w.shape[1] % 64 == 0
        if not (fits and 1 <= m <= tokens and 1 <= ks <= min(64, w.shape[1] // 64)):
            print(f"{tag}: plan {(variant, ks)} does not fit W {tuple(w.shape)}; split12 does not run")
            continue
        if layer not in packs:
            packs[layer] = _sk_pack(w)
        if packs[layer] is None:
            print(f"{tag}: the 12-bit pack is not exact; split12 does not run")
            continue
        blocks, word, esc = packs[layer]
        lists = _sk_escape_lists(esc, blocks.shape[0], blocks.shape[1], ks, word)
        if lists is None:
            continue
        counters = torch.zeros(2 * blocks.shape[0], dtype=torch.int32, device=w.device)  # this route's own

        def run(xs, o, variant=variant, blocks=blocks, lists=lists, counters=counters, ks=ks, word=word):
            ext.split12_run(variant, blocks, xs, o, lists, counters, ks, word)
        try:
            ok = _onehot_ok(run, w, m, tag) and _sk_random_ok(run, w, m, tag)
            torch.cuda.synchronize()
            ok = ok and int(counters.abs().sum()) == 0  # every block's last poller reset both counters
        except RuntimeError as e:
            print(f"{tag} check failed ({e})")
            ok = False
        if ok:
            routes[(layer, n, m)] = run
        print(f"{tag} variant {variant} KS {ks}: {'runs' if ok else 'does not run'}")
    return routes


def _rt_check(run, w, m):
    """FP32 out against FP64 with the FP32 router weights: normal and 'outliers' x (rel L2 <= 5e-5, rows <= 2.5e-4,
    against the task's 1e-4) and 256 power-of-two one-hot rows (each a scaled weight column, rel <= 1e-5); every input
    twice, so the counter generation of a second launch is exercised."""
    n, k = w.shape
    gen = torch.Generator(device=w.device).manual_seed(176)
    cols = torch.randperm(k, generator=gen, device=w.device)[:256]
    xs = []
    for scale in (1.0, 30.0):
        x = torch.randn((m, k), generator=gen, device=w.device)
        if scale != 1.0:
            x[:, torch.randperm(k, generator=gen, device=w.device)[: k // 100]] *= scale
        xs.append((x.to(torch.bfloat16), 5e-5, 2.5e-4))
    for s in range(0, 256, m):
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=w.device)
        c = cols[s:s + m]
        x[torch.arange(len(c), device=w.device), c] = 8.0
        xs.append((x, 1e-5, 1e-5))
    for x, tol, rtol in xs:
        ref = x.double() @ w.double().t()
        for _ in range(2):
            out = torch.empty((m, n), dtype=torch.float32, device=w.device)
            run(x, out)
            d = out.double() - ref
            err = float(d.norm() / ref.norm())
            row = float((d.norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
            if not (bool(torch.isfinite(out).all()) and err <= tol and row <= rtol):
                print(f"router split m={m}: rel L2 {err:.2e}, worst row {row:.2e}")
                return False
    return True


def _rt_pack(hilo):
    """Router WPK weights (t-0297 b13 f9db7dff): [4 row blocks][128 k blocks][hi, lo][64 rows][64 k] BF16, each 64-row
    x 128-byte box in the SW128 shared-memory image the TMA would write (16-byte chunk p of row r holds source chunk
    p ^ (r % 8)), so one 16 KB bulk copy fills a stage's hi | lo slot. Prepare-time repacking of the same BF16 values
    (CPU-verified by tune/t297_check_pack.py on the t-0297 branch; GPU-measured +0.06..0.08 us at m256 over e8m1)."""
    hl = hilo.reshape(2, 4, 64, 128, 8, 8)  # [hi/lo][rb][row][kb][chunk][8 values]
    r = torch.arange(64, device=hilo.device).view(64, 1)
    src = torch.arange(8, device=hilo.device).view(1, 8) ^ (r % 8)  # [row][position] -> source chunk
    idx = src.view(1, 1, 64, 1, 8, 1).expand(2, 4, 64, 128, 8, 8)
    return torch.gather(hl, 4, idx).permute(1, 3, 0, 2, 4, 5).contiguous()  # [rb][kb][hi/lo][row][chunk][8]


def _rt_setup(state):
    """state["rt"]: m -> run(x, out) for each _RT_PLANS token count whose grid fits one CTA per SM and whose build and
    checks pass (else the incumbent route). Route i owns counter slot i, which only its launches advance, a whole grid
    per launch."""
    routes = {}
    ext = _splitk_ext()
    if ext is None:
        return routes
    hilo = state["router_hilo"]
    dev = hilo.device
    w_cat = torch.cat([hilo[0], hilo[1]], dim=1).contiguous()  # [256, 16384]: hi | lo
    w_pk = _rt_pack(hilo)  # ln3-rt256 wpk1: [4][128][2][64][8][8] SW128 images for the m256 WPK plan
    counters = torch.zeros(max(1, len(_RT_PLANS)), dtype=torch.int32, device=dev)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    for slot, (m, splits) in enumerate(_RT_PLANS.items()):
        grid = 4 * ((m + 63) // 64) * splits
        tag = f"router split m={m} S={splits}"
        if not 1 <= m <= 256 or not 1 <= splits <= 128 or grid > sms:
            print(f"{tag}: {grid} CTAs on {sms} SMs; the router split does not run")
            continue

        def run(xs, o, splits=splits, slot=slot):
            ext.router_split_run(w_cat, w_pk, xs, o, splits, counters, slot)
        try:
            ok = _rt_check(run, state["router"], m) and int(counters[slot]) % grid == 0
        except RuntimeError as e:
            print(f"{tag} check failed ({e})")
            ok = False
        if ok:
            routes[m] = run
        print(f"{tag}: {'runs' if ok else 'does not run'}")
    return routes


def prepare(weights: Weights):
    """Route setup, then one common tail for every return path (including the CUTLASS-missing and c72-build-failure
    fallbacks): wait for the setup's GPU work and hand the allocator's unused cache back."""
    state = _prepare_routes(weights)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return state


def _prepare_routes(weights: Weights):
    _splitk_start()  # t-0175: the split12 + router split build overlaps the incumbent's
    state = {name: w.contiguous() for name, w in weights.items() if name != "router"}
    router = weights["router"].contiguous()
    state["router"] = router
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hilo"] = torch.stack([hi, lo]).contiguous()  # [2, 256, 8192]
    dev = router.device
    state["ws"] = torch.zeros(WS_FLOATS, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(CNT_SLOTS, dtype=torch.int32, device=dev)
    keys = {fn: [] for fn in TINY_FAMILIES}
    packed = {}
    state["tiny"] = {}
    for (layer, n, bucket), plan in _TINY_PLANS.items():
        if layer != "router" and plan[6] == 2:  # tiny_l12, unless a row block holds over L12_MAX_ESC escapes
            kind = (layer, n, "tiny_l12", True)
            if kind not in packed:
                packed[kind] = _l12_pack(state[layer], n)
            if packed[kind][2].shape[1] > L12_MAX_ESC:
                plan = _TINY_BF16_PLANS[(layer, n, bucket)]
        fn, key = _tiny_key(layer, weights[layer].shape[1], bucket, plan)
        if key not in keys[fn]:
            keys[fn].append(key)
        kind = (layer, n, fn, layer != "router" and bool(plan[6]))
        if kind not in packed:
            packed[kind] = _tiny_weight(layer, router if layer == "router" else state[layer], n, plan)
        state["tiny"][(layer, n, bucket)] = (fn, keys[fn].index(key), packed[kind])
    state["lt"] = _build_ext(keys)
    sab_keys = []
    state["sab"] = {}

    def units(layer, n):  # the 12-bit units once per weight; sab12 and mw read the same bytes
        if (layer, n, "l12u") not in packed:
            packed[(layer, n, "l12u")] = _l12_units(state[layer][:n])
        return packed[(layer, n, "l12u")]
    for (layer, n, mt), plan in _SAB_PLANS.items():
        stages, splits, ku, l12_stages = plan
        l12 = 0
        if l12_stages:  # the 12-bit form, unless some 16-row group has more than 32 escapes in a split
            if (layer, n, "sab12", splits, ku) not in packed:
                packed[(layer, n, "sab12", splits, ku)] = _sab12_pack(units(layer, n), splits, ku)
            args = packed[(layer, n, "sab12", splits, ku)]
            l12 = int(args is not None)
            if l12:
                stages = l12_stages
        if not l12:
            if (layer, n, "sab") not in packed:
                packed[(layer, n, "sab")] = (_sab_pack(state[layer][:n]),)
            args = packed[(layer, n, "sab")]
        key = _sab_key((stages, splits, ku, l12), mt)
        if key not in sab_keys:
            sab_keys.append(key)
        state["sab"][(layer, n, mt)] = ("sab12_bf16" if l12 else "sab_bf16", sab_keys.index(key), args, splits)
    state["rtail"] = _rtail_pack(hi, lo, _RTAIL_PLAN[1], _RTAIL_PLAN[2])
    state["rtail8"] = _rtail_pack(hi, lo, _RTAIL8_PLAN[1], _RTAIL8_PLAN[2])
    state["rwide"] = _rw_pack(hi, lo)
    mw_keys = []
    mw_plans = {}
    for (layer, n, bn), (wk, pf, q, splits) in _MW_PLANS.items():
        esc = _mw_esc(units(layer, n), splits * wk)
        if esc is None:
            continue
        key = (bn, wk, pf, q)
        if key not in mw_keys:
            mw_keys.append(key)
        wp, _, _, b7 = units(layer, n)
        mw_plans[(layer, n, bn)] = (mw_keys.index(key), wp, esc, b7 * 0x01010101, splits)
    cps_keys = []
    cps_plans = {}
    for (layer, n, bucket), plan in _CPS_PLANS.items():
        wr, wk, ku = plan[1:4]
        if (layer, n, "cps12", wr, wk, ku) not in packed:
            packed[(layer, n, "cps12", wr, wk, ku)] = _cps12_pack(state[layer][:n], wr, wk, ku)
        args = packed[(layer, n, "cps12", wr, wk, ku)]
        if args is None:
            continue
        if plan not in cps_keys:
            cps_keys.append(plan)
        cps_plans[(layer, n, bucket)] = (cps_keys.index(plan),) + args
    gv_keys = []
    state["gv"] = {}
    gv_lo = []
    for (layer, n, bucket), plan in _GV_PLANS.items():
        plan = tuple(plan) + (0,) * (12 - len(plan))  # E97: LO (lane-own escapes) defaults to 0
        wk, ku, splits = plan[3:6]
        wr = plan[2] * plan[8]  # the pack's row tiles per CTA: WR warps x RT tiles each
        kind = (layer, n, "gv", wr, wk, ku, splits, plan[10])
        if kind not in packed:
            packed[kind] = _gv_pack(state[layer][:n], wr, wk, ku, splits, bool(plan[10]))
        if packed[kind] is None:  # over GV_ESC_CAP escapes in some warp's K range: the shape keeps its other plan
            continue
        args = packed[kind]
        if plan[11]:
            if kind + ("lo",) not in packed:  # E100: DEF 1 plans take the quad form
                packed[kind + ("lo",)] = _gv_def_lo_pack(packed[kind]) if plan[10] else _gv_lo_pack(packed[kind], ku)
            if packed[kind + ("lo",)] is None:  # E97: the walking form
                print(f"gv {layer} m<={bucket}: lane-own pack declined, LO 0")
                plan = plan[:11] + (0,)
            else:
                args = packed[kind + ("lo",)]
                if not plan[10] and bool((args[1][:, 31] == -(1 << 24)).any()):  # some slot keeps its list: LO 2
                    plan = plan[:11] + (2,)
                gv_lo.append((layer, n, bucket))
        key = (weights[layer].shape[1],) + tuple(plan)
        if key not in gv_keys:
            gv_keys.append(key)
        state["gv"][(layer, n, bucket)] = (gv_keys.index(key),) + args
    qx_keys = []
    state["qx"] = {}
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    for (layer, n, bucket), plan in _QX_PLANS.items():
        wk, xp = plan[0], plan[5]
        if n % (16 * (xp + 1)) or n // 16 // (xp + 1) * xp != sms:  # the grid is one CTA per SM
            continue
        kind = (layer, n, "qx", wk, xp, plan[7])
        if kind not in packed:
            base = (layer, n, "qx", wk, xp, 0)
            if base not in packed:
                packed[base] = _qx_pack(state[layer][:n], wk, xp)
            packed[kind] = _qx_lo_pack(packed[base], plan[7])
        if packed[kind] is None and plan[7]:  # E93: a lane past 2 escapes: xrq's walking form
            print(f"qx {layer} m<={bucket}: lane-own pack declined, LO 0")
            plan, kind = plan[:7] + (0,), kind[:5] + (0,)
        if packed[kind] is None:  # a warp's or piece's escapes past 32: the shape keeps its tiny plan
            continue
        key = (weights[layer].shape[1],) + tuple(plan)
        if key not in qx_keys:
            qx_keys.append(key)
        state["qx"][(layer, n, bucket)] = (qx_keys.index(key),) + packed[kind]
    extra = max((n // 16 // (p[5] + 1) for (_, n, _), p in _QX_PLANS.items()), default=1)
    state["qx_ws"] = torch.zeros(extra * max((p[5] for p in _QX_PLANS.values()), default=1) * 128,
                                 dtype=torch.float32, device=dev)
    state["qx_cnt"] = torch.zeros(extra, dtype=torch.int32, device=dev)  # each call leaves it at zero
    state["sab_ext"] = _build_sab(sab_keys, mw_keys, cps_keys, gv_keys, qx_keys)
    ext = state["sab_ext"]
    for key, (idx, wq, esc, base4, wx, escx) in list(state["qx"].items()):
        def run(xs, o, idx=idx, wq=wq, esc=esc, base4=base4, wx=wx, escx=escx):
            ext.qx12(xs, wq, esc, base4, wx, escx, state["qx_ws"], state["qx_cnt"], o, idx)
        if not _onehot_ok(run, state[key[0]][:key[1]], key[2], f"qx {key[0]} m<={key[2]}"):
            del state["qx"][key]
    for key in gv_lo:  # E97: the lane-own routes against W, one-hot (gv had no check before)
        idx, wp, esc, base4 = state["gv"][key]
        if not _onehot_ok(lambda xs, o: ext.gv12(xs, wp, esc, base4, o, idx), state[key[0]][:key[1]], key[2],
                          f"gv lo {key[0]} m<={key[2]}"):
            del state["gv"][key]
    state["mw"] = {}
    for (layer, n, bn), (idx, wp, esc, base4, splits) in mw_plans.items():
        if _onehot_ok(lambda xs, o: ext.mw12_bf16(xs, wp, esc, base4, o, idx, splits), state[layer][:n], bn,
                      f"mw {layer} m<={bn}"):
            state["mw"][(layer, n, bn)] = (idx, wp, esc, base4, splits)
    state["cps"] = {}
    for (layer, n, bucket), (idx, wp, esc, base4) in cps_plans.items():
        if _onehot_ok(lambda xs, o: ext.cps12_bf16(xs, wp, esc, base4, o, idx), state[layer][:n], bucket,
                      f"cps12 {layer} m<={bucket}"):
            state["cps"][(layer, n, bucket)] = (idx, wp, esc, base4)

    def mid_route(key):  # the route kernel_fn takes at 9-32 tokens; every _SAB_PLANS shape has a sab fallback
        return next(name for name, routes in (("gv", state["gv"]), ("cps12", state["cps"]), ("mw", state["mw"]),
                                              ("sab", state["sab"])) if key in routes)
    print("mid:", ", ".join(f"{layer} m<={bn} {mid_route((layer, n, bn))}" for (layer, n, bn) in sorted(_SAB_PLANS)))
    big_keys = []
    state["big"] = {}
    for (layer, n), (first, last, key) in _BIG_PLANS.items():
        if key not in big_keys:
            big_keys.append(key)
        state["big"][(layer, n)] = (first, last, big_keys.index(key), _big_pack(state[layer][:n], 64 * key[0]))
    ol_keys = []
    state["ol"] = {}
    for (layer, n), ranges in _OL_PLANS.items():
        routes = []
        for first, last, key in ranges:
            if key not in ol_keys:
                ol_keys.append(key)
            kind = (layer, n, "ol", key[3])
            if kind not in packed:
                packed[kind] = _qb_pack(state[layer][:n], 1) if key[3] else _big_pack(state[layer][:n], 64)
            routes.append((first, last, ol_keys.index(key), packed[kind]))
        state["ol"][(layer, n)] = tuple(routes)
    qb_keys = []
    state["qb"] = {}
    for (layer, n), (first, last, key) in _QB_PLANS.items():
        if key not in qb_keys:
            qb_keys.append(key)
        state["qb"][(layer, n)] = (first, last, qb_keys.index(key), _qb_pack(state[layer][:n], key[1]))
    state["big_ext"] = _build_big(big_keys, ol_keys, qb_keys, [key for _, _, key in _RWIDE_PLANS])
    state["wt"] = {layer: state[layer].t().contiguous() for layer in _WT_PLANS}
    state["lt_ws"] = torch.empty(LT_WORKSPACE_BYTES, dtype=torch.uint8, device=dev)
    for (layer, m), words in _LT_PLANS.items():  # report which tuned algorithms this cuBLASLt takes
        x = torch.zeros((m, state[layer].shape[1]), dtype=torch.bfloat16, device=dev)
        ok = state["lt"].lt_accepts(x, state[layer], list(words), 0, state["lt_ws"])
        print(f"cuBLASLt {layer} m={m}: {'tuned algorithm' if ok else 'heuristic fallback'}")
    state["lt_pinned"] = {}
    version = state["lt"].lt_version()
    if version != LT_PINNED_VERSION:
        print(f"cuBLASLt {version}: the pinned algorithms need {LT_PINNED_VERSION}; none run")
    for (layer, m), (layout, cfg) in _LT_PINNED.items() if version == LT_PINNED_VERSION else ():
        if layout and layer not in state["wt"]:
            state["wt"][layer] = state[layer].t().contiguous()
        x = torch.zeros((m, state[layer].shape[1]), dtype=torch.bfloat16, device=dev)
        ok = state["lt"].lt_accepts(x, state["wt"][layer] if layout else state[layer], cfg, layout, state["lt_ws"])
        if ok:
            state["lt_pinned"][(layer, state[layer].shape[0], m)] = (layout, cfg)
        print(f"cuBLASLt {layer} m={m}: {'pinned algorithm' if ok else 'pinned algorithm rejected'}")
    lq_keys = []
    for _, _, key in _LQ_PLANS.values():
        if key not in lq_keys:
            lq_keys.append(key)
    state["lq"] = {}
    try:  # any build, pack or check failure keeps the base routes
        if lq_keys:
            state["lq_ext"] = build_lq(lq_keys, name="okc_bf16_t45lqx_a")
    except (RuntimeError, ImportError, OSError) as err:
        print(f"lq: build failed ({err}), not routed")
        lq_keys = []
    for (layer, n), (first, last, key) in (_LQ_PLANS.items() if lq_keys else ()):
        try:
            lqp = lq_pack(state[layer][:n], key[0], key[4])
            if lqp is None:
                print(f"lq {layer}: over LQ_ES escapes in a warpgroup, not routed")
                continue
            wpk, esc, base4 = lqp
            idx = lq_keys.index(key)
            ok = _onehot_ok(lambda xs, o: state["lq_ext"].lq12(xs, wpk, esc, base4, o, idx),
                            state[layer][:n], 128, f"lq {layer} m{first}-{last}")
        except (RuntimeError, ImportError, OSError) as err:
            print(f"lq {layer}: {err}, not routed")
            continue
        if ok:
            state["lq"][(layer, n)] = (first, last, idx, wpk, esc, base4)
    print("lq:", ", ".join(f"{layer} m{r[0]}-{r[1]}" for (layer, _), r in state["lq"].items()) or "none")
    state["sk"] = _sk_setup(state)
    state["rt"] = _rt_setup(state)
    state["c72"] = {}
    if not all((CUTLASS_DIR / p).is_file() for p in ("include/cutlass/cutlass.h",
                                                    "tools/util/include/cutlass/util/packed_stride.hpp")):
        print(f"CUTLASS headers not found under {CUTLASS_DIR}: the c72 plan does not run")
        return state
    try:
        ext = _build_c72()
    except (RuntimeError, ImportError, OSError) as e:  # a CUTLASS / nvcc mismatch: qkv_gate m=256 keeps the pin
        print(f"c72 build failed ({e}): the c72 plan does not run")
        return state
    for layer, n, m in _C72_PLANS:
        w = state[layer]
        try:
            ok = w.shape[0] == n and _onehot_ok(lambda xs, o, w=w: ext.c72_bf16(xs, w, o), w, m, f"c72 {layer} m={m}")
        except RuntimeError as e:  # a launch the kernel refuses: the pinned route runs
            print(f"c72 {layer} m={m} check failed ({e})")
            ok = False
        if ok:
            state["c72"][(layer, n, m)] = ext
        print(f"c72 {layer} m={m}: {'runs' if ok else 'does not run'}")
    return state


# (layer, token bucket) -> the eight words of the cublasLtMatmulAlgo_t from tune/lt_sweep.py.
# Nearby-shape A/B bounds below exclude ranges where the larger tile loses to F.linear.
_LT_PLANS = {
    ("pooler", 128): (115964117058, 4294967331, 0, 1407374883553282, 558779540176897, 60129542158,
                      292058693646, 0),
    ("pooler", 256): (579820585026, 4294967331, 0, 1970324836974594, 558779540176897, 60129542158,
                      292058693646, 0),
}

# (layer, exact token count) -> (cuBLASLt operand layout, 9 algorithm config fields), from the
# public NathenFernandes/muse-bf16-proj v18 (judge job 66d8b007): a cold-L2 search over tile,
# stages, swizzle, custom option and cluster shape (cublasLtMatmulTile_t 15/17/18/20 are 64x64/
# 64x128/128x64/128x128; cublasLtClusterShape_t 2 is 1x1x1 and 5 is 1x2x1). Pinned for cuBLASLt
# 13.1.1 only: on any other version, or when cuBLASLt rejects a config, the plans above and below
# run. Layouts 2 and 3 read the transposed copy of W in state["wt"]. Speedup over SGLang in judge
# check 4a243d05 against checks 1ba42b3b / 628d5417: qkv_gate 256 1.143 vs 0.995 / 0.984, pooler
# 256 1.256 vs 1.068 / 1.083, pooler 128 1.245 vs 1.177 / 1.196, o 256 1.044 vs 1.008 / 0.986,
# unpooler 256 1.046 vs 0.994 / 1.005, unpooler 128 1.050 vs 0.996 / 1.027. Their qkv_gate 128
# algorithm lost to big_kernel (1.089 vs 1.124 / 1.126) and is not pinned.
LT_PINNED_VERSION = 130101
_LT_PINNED = {
    ("qkv_gate", 256): (0, (66, 124, 1, 0, 0, 0, 35, 0, 2)),
    ("o", 256): (3, (66, 21, 1, 0, 1, 4, 35, 0, 2)),
    ("pooler", 128): (2, (66, 15, 1, 0, 0, 4, 35, 0, 2)),
    ("pooler", 256): (3, (66, 18, 1, 0, 0, 0, 35, 0, 2)),
    ("unpooler", 128): (2, (66, 18, 1, 0, 0, 3, 35, 0, 5)),
    ("unpooler", 256): (3, (66, 20, 1, 0, 0, 4, 35, 0, 2)),
}

# o up to 16 tokens on the Triton kernel when its gv or tiny plan declines W: (BN, BM, BK, SPLIT_K, num_warps,
# num_stages), 128 CTAs.
O_MAX_M = 16
_O_PLAN = (64, 16, 128, 1, 4, 4)


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    m = x.shape[0]
    sk = state["sk"].get((layer, n, m))
    if sk is not None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        sk(x.contiguous(), out)
        return out
    rt = state["rt"].get(m) if layer == "router" else None
    if rt is not None:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        rt(x.contiguous(), out)
        return out
    gv = state["gv"].get((layer, n, 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32)) if m <= GV_MAX_M else None
    if gv is not None:
        idx, wp, esc, base4 = gv
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["sab_ext"].gv12(x.contiguous(), wp, esc, base4, out, idx)
        return out
    qx = state["qx"].get((layer, n, 1 if m == 1 else QX_MAX_M)) if m <= QX_MAX_M else None
    if qx is not None:
        idx, wq, esc, base4, wx, escx = qx
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["sab_ext"].qx12(x.contiguous(), wq, esc, base4, wx, escx, state["qx_ws"], state["qx_cnt"], out, idx)
        return out
    tiny = state["tiny"].get((layer, n, 1 if m == 1 else TINY_MAX_M)) if m <= TINY_MAX_M else None
    if tiny is not None:
        fn, idx, args = tiny
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        getattr(state["lt"], fn)(x.contiguous(), *args, out, idx)
        return out
    if layer == "router":
        if RTAIL8_MIN_M <= m <= RTAIL8_MAX_M:
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            state["sab_ext"].rtail8(x.contiguous(), state["rtail8"], out)
            return out
        if RTAIL_MIN_M <= m <= RTAIL_MAX_M:
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            state["sab_ext"].rtail(x.contiguous(), state["rtail"], out)
            return out
        for idx, (first, last, _) in enumerate(_RWIDE_PLANS):
            if first <= m <= last:
                out = torch.empty((m, n), dtype=torch.float32, device=x.device)
                state["big_ext"].rwide(x.contiguous(), state["rwide"], out, idx)
                return out
        hilo = state["router_hilo"]
        if m > ROUTER_TRITON_MAX_M:
            out = torch.mm(x, hilo[0].t(), out_dtype=torch.float32)
            out += torch.mm(x, hilo[1].t(), out_dtype=torch.float32)
            return out
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        return _launch(x, hilo[0], hilo.stride(0), out, state, _router_plan(m), True)
    cps = state["cps"].get((layer, n, 16 if m <= 16 else 32)) if SAB_MIN_M <= m <= SAB_MAX_M else None
    if cps is not None:
        idx, wp, esc, base4 = cps
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["sab_ext"].cps12_bf16(x.contiguous(), wp, esc, base4, out, idx)
        return out
    mw = state["mw"].get((layer, n, 16 if m <= 16 else 32)) if SAB_MIN_M <= m <= SAB_MAX_M else None
    if mw is not None:
        idx, wp, esc, base4, splits = mw
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["sab_ext"].mw12_bf16(x.contiguous(), wp, esc, base4, out, idx, splits)
        return out
    sab = state["sab"].get((layer, n, 16 if m <= 16 else 32)) if SAB_MIN_M <= m <= SAB_MAX_M else None
    if sab is not None:
        fn, idx, args, splits = sab
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        getattr(state["sab_ext"], fn)(x.contiguous(), *args, out, idx, splits)
        return out
    c72 = state["c72"].get((layer, n, m))
    if c72 is not None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        c72.c72_bf16(x.contiguous(), state[layer], out)
        return out
    lq = state["lq"].get((layer, n))
    if lq is not None and lq[0] <= m <= lq[1]:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["lq_ext"].lq12(x.contiguous(), lq[3], lq[4], lq[5], out, lq[2])
        return out
    pinned = state["lt_pinned"].get((layer, n, m))
    if pinned is not None:
        layout, algo = pinned
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        w = state["wt"][layer] if layout else state[layer]
        state["lt"].lt_matmul(x.contiguous(), w, out, algo, layout, state["lt_ws"])
        return out
    big = state["big"].get((layer, n))
    if big is not None and big[0] <= m <= big[1]:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["big_ext"].big_bf16(x.contiguous(), big[3], out, big[2])
        return out
    qb = state["qb"].get((layer, n))
    if qb is not None and qb[0] <= m <= qb[1]:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["big_ext"].qb_bf16(x.contiguous(), qb[3], out, qb[2])
        return out
    for first, last, idx, wp in state["ol"].get((layer, n), ()):
        if first <= m <= last:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            state["big_ext"].ol_bf16(x.contiguous(), wp, out, idx)
            return out
    wt = _WT_PLANS.get(layer)
    if wt is not None and wt[0] <= m <= wt[1]:
        return torch.mm(x, state["wt"][layer])
    w = state[layer][:n]
    bucket = None
    if 104 <= m <= 128:
        bucket = 128
    elif 176 <= m <= 256:
        bucket = 256
    words = _LT_PLANS.get((layer, bucket))
    if words is not None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["lt"].lt_matmul(x.contiguous(), w, out, list(words), 0, state["lt_ws"])
        return out
    if layer != "o" or m > O_MAX_M:
        return F.linear(x, w)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    return _launch(x, w, 0, out, state, _O_PLAN, False)
