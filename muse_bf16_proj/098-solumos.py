# okc: problem=muse_bf16_proj
"""Lossless compressed-weight variant of claude_proj_merged2.py (see the small-m section).

Experiment: warp-specialized cp.async BF16 GEMM plus a fused BF16 hi/lo router with FP32 accumulation.

Compare against hopper_gemv.py to isolate the router change. The router uses
two launches: split-K dot products for both weight halves, then FP32 reduction.
Use the fused router for 2–128 tokens; larger batches retain SGLang.
M=1 uses a direct FP32 reduction over the original FP32 router weights. Dispatch uses only public shapes.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.ops.gemm.hopper_bf16_gemv import (
    hopper_bf16_gemv,
    use_hopper_bf16_gemv,
)
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import WarpSplitKTactic, default_tactic, run_warp_splitk_dense
from flashinfer.gemm.kernels.dense_bf16_gemm_direct import default_tactic as direct_tactic, run_direct_dense


@triton.jit
def _router_gemv(X, W, Y, K: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    m = tl.program_id(1)
    k = tl.arange(0, BLOCK)
    x = tl.load(X + m * K + k, k < K, 0.0).to(tl.float32)
    w = tl.load(W + n * K + k, k < K, 0.0)
    y = tl.sum(x * w, 0)
    tl.store(Y + m * N + n, y)


def _router_vector(x, state):
    m, k = x.shape
    n = state["router"].shape[0]
    out = torch.empty((m,n),device=x.device,dtype=torch.float32)
    _router_gemv[(n,m)](x,state["router"],out,k,n,triton.next_power_of_2(k),num_warps=4)
    return out


@triton.jit
def _router_partials(
    X,
    HI,
    LO,
    PARTIALS,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE_XM: tl.constexpr,
    STRIDE_XK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(2)
    blocks_per_split = tl.cdiv(K, BLOCK_K * SPLIT_K)
    ks = split * blocks_per_split * BLOCK_K + tl.arange(0, BLOCK_K)
    acc_hi = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    acc_lo = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    for block in range(blocks_per_split):
        current_k = ks + block * BLOCK_K
        activation = tl.load(
            X + rows[:, None] * STRIDE_XM + current_k[None, :] * STRIDE_XK,
            mask=(rows[:, None] < M) & (current_k[None, :] < K),
            other=0.0,
        )
        weight_offsets = current_k[:, None] * N + cols[None, :]
        weight_mask = (current_k[:, None] < K) & (cols[None, :] < N)
        hi = tl.load(HI + weight_offsets, mask=weight_mask, other=0.0)
        lo = tl.load(LO + weight_offsets, mask=weight_mask, other=0.0)
        # Keep both sums in FP32; never round an intermediate to BF16.
        acc_hi = tl.dot(activation, hi, acc_hi)
        acc_lo = tl.dot(activation, lo, acc_lo)

    tl.store(
        PARTIALS + (split * M + rows[:, None]) * N + cols[None, :],
        acc_hi + acc_lo,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _router_reduce(
    PARTIALS,
    OUT,
    ELEMENTS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.zeros((BLOCK,), tl.float32)
    for split in range(SPLIT_K):
        total += tl.load(
            PARTIALS + split * ELEMENTS + offsets,
            mask=offsets < ELEMENTS,
            other=0.0,
        )
    tl.store(OUT + offsets, total, mask=offsets < ELEMENTS)


def prepare(weights):
    state = {name: weight.contiguous() for name, weight in weights.items()}
    router = state["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    state["is_hopper"] = (
        router.is_cuda and torch.cuda.get_device_capability(router.device)[0] == 9
    )
    return state


def _fused_router(x, state):
    m, k = x.shape
    n = state["router"].shape[0]
    # Finite pilot policies, selected by public shapes only. No runtime autotuning.
    split_k = 16
    partials = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    _router_partials[(triton.cdiv(m, 32), triton.cdiv(n, 32), split_k)](
        x,
        state["router_hi_t"],
        state["router_lo_t"],
        partials,
        m,
        n,
        k,
        x.stride(0),
        x.stride(1),
        split_k,
        32,
        32,
        128,
        num_warps=4,
        num_stages=2,
    )
    _router_reduce[(triton.cdiv(m * n, 256),)](
        partials, out, m * n, split_k, 256, num_warps=4
    )
    return out


def kernel_fn(data, state):
    x, config = data["x"], data["config"]
    layer = config["layer"]
    if layer != "router":
        weight = state[layer][: config["n"]]
        if x.shape[0] <= 32 and not (layer == "o" and x.shape[0] > 16):
            out = torch.empty((x.shape[0], weight.shape[0]), device=x.device, dtype=x.dtype)
            if x.shape[0] == 1:
                return run_direct_dense(x, weight.T, out, False, direct_tactic(x.shape[0], weight.shape[0], weight.shape[1]))
            tactic = default_tactic(x.shape[0], weight.shape[0], weight.shape[1])
            if weight.shape[1] == 8192 and x.shape[0] <= 16:
                tactic = WarpSplitKTactic(32, 8 if x.shape[0] <= 8 else 16 if x.shape[0] <= 16 else 32, 256, 8, 2)
            return run_warp_splitk_dense(x, weight.T, out, False, tactic)
        if (
            state["is_hopper"]
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and x.is_contiguous()
            and use_hopper_bf16_gemv(x.shape[0], weight.shape[0], weight.shape[1])
        ):
            return hopper_bf16_gemv(x, weight)
        return _bf16_gemm_dispatch_impl(x, weight, None)

    if (
        state["is_hopper"]
        and x.dtype == torch.bfloat16
        and 1 < x.shape[0] <= 256
        and x.shape[1] == 8192
        and state["router"].shape == (256, 8192)
    ):
        return _fused_router(x, state)
    if x.shape[0] == 1 and state["is_hopper"]:
        return _router_vector(x, state)
    if x.shape[0] <= 8:
        return F.linear(x.float(), state["router"])
    out = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    out += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return out


_selected_prepare = prepare


def prepare(weights):
    state = _selected_prepare(weights)
    # Semaphore scratch only: every completed GEMM restores all used counters.
    state['router_locks'] = torch.zeros(1024,dtype=torch.int32,device=weights['router'].device)
    return state


@triton.jit
def _single_router(X,HI,LO,PART,LOCKS,OUT,
        M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
        BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr):
    pm,pn,split=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    rows=pm*BM+tl.arange(0,BM)
    cols=pn*BN+tl.arange(0,BN)
    steps=tl.cdiv(K,BK*SPLIT)
    ks=split*steps*BK+tl.arange(0,BK)
    hi_sum=tl.zeros((BM,BN),tl.float32)
    lo_sum=tl.zeros((BM,BN),tl.float32)
    for step in range(steps):
        kk=ks+step*BK
        x=tl.load(X+rows[:,None]*K+kk[None,:],(rows[:,None]<M)&(kk[None,:]<K),0.)
        mask=(kk[:,None]<K)&(cols[None,:]<N)
        wh=tl.load(HI+kk[:,None]*N+cols[None,:],mask,0.)
        wl=tl.load(LO+kk[:,None]*N+cols[None,:],mask,0.)
        hi_sum=tl.dot(x,wh,hi_sum)
        lo_sum=tl.dot(x,wl,lo_sum)
    offset=rows[:,None]*N+cols[None,:]
    live=(rows[:,None]<M)&(cols[None,:]<N)
    tl.store(PART+split*M*N+offset,hi_sum+lo_sum,live)
    tl.debug_barrier()
    lock=LOCKS+pm*tl.cdiv(N,BN)+pn
    last=tl.atomic_add(lock,1,sem='acq_rel',scope='gpu')==SPLIT-1
    if last:
        accum=tl.zeros((BM,BN),tl.float32)
        for p in range(SPLIT):
            accum+=tl.load(PART+p*M*N+offset,live,0.,cache_modifier='.cg')
        tl.store(OUT+offset,accum,live)
        tl.debug_barrier()
        tl.atomic_xchg(lock,0,sem='release',scope='gpu')


def _fused_router(x,state):
    m,k=x.shape
    n=state['router'].shape[0]
    bm,bn,bk,split=state.get('router_config',(16,32,128,16) if m<=64 else (32,64,256,8))
    partial=torch.empty((split,m,n),dtype=torch.float32,device=x.device)
    out=torch.empty((m,n),dtype=torch.float32,device=x.device)
    _single_router[(triton.cdiv(m,bm),triton.cdiv(n,bn),split)](x,
        state['router_hi_t'],state['router_lo_t'],partial,state['router_locks'],out,
        m,n,k,bm,bn,bk,split,num_warps=4,num_stages=2)
    return out


import hashlib
from pathlib import Path
import tempfile
from sglang.kernels.jit.utils import load_jit

_CLUSTER_ROUTER_SOURCE = '#include <cuda_runtime.h>\n#include <cooperative_groups.h>\n#include <cuda/atomic>\n#include <stdint.h>\n\nnamespace openk_router_cluster {\nnamespace cg = cooperative_groups;\nconstexpr int Splits = 8;\n\n__device__ __forceinline__ void copy16(uint16_t *dst, const uint16_t *src, int bytes) {\n  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"\n               :: "r"(address), "l"(src), "r"(bytes) : "memory");\n}\n\ntemplate<int BM, int BN, int BK> struct Geometry {\n  static constexpr int NW = BN / 16, KW = 4 / NW;\n  static constexpr int Pitch = BK + 8;\n  static constexpr int Stage = KW * (BM + 2 * BN) * Pitch;\n  static constexpr int Elements = BM * BN;\n  static constexpr int SharedBytes = 2 * Stage * sizeof(uint16_t) + KW * Elements * sizeof(float);\n  static_assert(BN == 16 || BN == 64);\n  static_assert(8192 % (Splits * KW * BK) == 0);\n};\n\ntemplate<int BM, int BN, int BK>\n__device__ __forceinline__ void load_stage(\n    uint16_t *stage, const uint16_t *x, const uint16_t *hi, const uint16_t *lo,\n    int m, int row_base, int col_base, int split, int step) {\n  using G = Geometry<BM, BN, BK>;\n  constexpr int Vectors = BK / 8, PerWarpK = 8192 / Splits / G::KW;\n  uint16_t *sx = stage, *sh = sx + G::KW * BM * G::Pitch;\n  uint16_t *sl = sh + G::KW * BN * G::Pitch;\n  #pragma unroll\n  for (int v = threadIdx.x; v < G::KW * BM * Vectors; v += 128) {\n    const int kw = v / (BM * Vectors), row = (v / Vectors) % BM;\n    const int col = (v % Vectors) * 8;\n    const int kk = split * (8192 / Splits) + kw * PerWarpK + step * BK + col;\n    const bool live = row_base + row < m;\n    copy16(sx + (kw * BM + row) * G::Pitch + col,\n           x + (live ? row_base + row : 0) * 8192 + kk, live ? 16 : 0);\n  }\n  #pragma unroll\n  for (int v = threadIdx.x; v < G::KW * BN * Vectors; v += 128) {\n    const int kw = v / (BN * Vectors), row = (v / Vectors) % BN;\n    const int col = (v % Vectors) * 8;\n    const int kk = split * (8192 / Splits) + kw * PerWarpK + step * BK + col;\n    const int offset = (col_base + row) * 8192 + kk;\n    const int dest = (kw * BN + row) * G::Pitch + col;\n    copy16(sh + dest, hi + offset, 16);\n    copy16(sl + dest, lo + offset, 16);\n  }\n  asm volatile("cp.async.commit_group;" ::: "memory");\n}\n\n__device__ __forceinline__ uint4 matrix_a(const uint16_t *p) {\n  uint4 a;\n  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(p));\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"\n               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(address) : "memory");\n  return a;\n}\n\n__device__ __forceinline__ void mma(float *c, uint4 a, unsigned b0, unsigned b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "\n               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));\n}\n\ntemplate<int BM, int BN, int BK, bool Cluster>\n__global__ __launch_bounds__(128, 2) void kernel(\n    const uint16_t *x, const uint16_t *hi, const uint16_t *lo,\n    float *partials, int *locks, float *out, int m) {\n  using G = Geometry<BM, BN, BK>;\n  constexpr int Steps = 8192 / Splits / G::KW / BK;\n  extern __shared__ __align__(16) unsigned char arena[];\n  auto *stages = reinterpret_cast<uint16_t *>(arena);\n  auto *scratch = reinterpret_cast<float *>(stages + 2 * G::Stage);\n  __shared__ int last;\n  const int row_base = blockIdx.z * BM, col_base = blockIdx.y * BN;\n  const int split = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;\n  const int nw = warp % G::NW, kw = warp / G::NW;\n  float acc_hi[BM / 8][4] = {}, acc_lo[BM / 8][4] = {};\n\n  load_stage<BM, BN, BK>(stages, x, hi, lo, m, row_base, col_base, split, 0);\n  if constexpr (Steps > 1)\n    load_stage<BM, BN, BK>(stages + G::Stage, x, hi, lo, m, row_base, col_base, split, 1);\n  #pragma unroll 1\n  for (int step = 0; step < Steps; ++step) {\n    if (step + 1 == Steps) asm volatile("cp.async.wait_group 0;" ::: "memory");\n    else asm volatile("cp.async.wait_group 1;" ::: "memory");\n    __syncthreads();\n    uint16_t *sx = stages + (step % 2) * G::Stage;\n    uint16_t *sh = sx + G::KW * BM * G::Pitch;\n    uint16_t *sl = sh + G::KW * BN * G::Pitch;\n    #pragma unroll\n    for (int k16 = 0; k16 < BK; k16 += 16) {\n      const int a_offset = (kw * BN + nw * 16 + lane % 16) * G::Pitch + k16 + (lane / 16) * 8;\n      const uint4 ah = matrix_a(sh + a_offset), al = matrix_a(sl + a_offset);\n      #pragma unroll\n      for (int j = 0; j < BM / 8; ++j) {\n        const uint16_t *b = sx + (kw * BM + j * 8 + lane / 4) * G::Pitch + k16 + (lane % 4) * 2;\n        const unsigned b0 = *reinterpret_cast<const unsigned *>(b);\n        const unsigned b1 = *reinterpret_cast<const unsigned *>(b + 8);\n        mma(acc_hi[j], ah, b0, b1);\n        mma(acc_lo[j], al, b0, b1);\n      }\n    }\n    // MMA is synchronous; both operand reads finish before the stage is reused.\n    __syncthreads();\n    if (step + 2 < Steps)\n      load_stage<BM, BN, BK>(sx, x, hi, lo, m, row_base, col_base, split, step + 2);\n  }\n\n  #pragma unroll\n  for (int j = 0; j < BM / 8; ++j) {\n    const int row = j * 8 + (lane % 4) * 2, col = nw * 16 + lane / 4;\n    float *base = scratch + kw * G::Elements;\n    base[row * BN + col] = acc_hi[j][0] + acc_lo[j][0];\n    base[(row + 1) * BN + col] = acc_hi[j][1] + acc_lo[j][1];\n    base[row * BN + col + 8] = acc_hi[j][2] + acc_lo[j][2];\n    base[(row + 1) * BN + col + 8] = acc_hi[j][3] + acc_lo[j][3];\n  }\n  __syncthreads();\n  for (int i = threadIdx.x; i < G::Elements; i += 128) {\n    float sum = 0;\n    #pragma unroll\n    for (int w = 0; w < G::KW; ++w) sum += scratch[w * G::Elements + i];\n    scratch[i] = sum;\n  }\n  __syncthreads();\n\n  if constexpr (Cluster) {\n    auto cluster = cg::this_cluster();\n    // Publish all local partials and ensure every peer exists before DSM reads.\n    cluster.sync();\n    for (int i = split * 128 + threadIdx.x; i < G::Elements; i += Splits * 128) {\n      float sum = 0;\n      #pragma unroll\n      for (int peer = 0; peer < Splits; ++peer)\n        sum += cluster.map_shared_rank(scratch, peer)[i];\n      const int row = row_base + i / BN, col = col_base + i % BN;\n      if (row < m) out[row * 256 + col] = sum;\n    }\n    // No peer may exit while another block is still reading its shared memory.\n    cluster.sync();\n  } else {\n    const int tiles = gridDim.y * gridDim.z;\n    const int tile = blockIdx.z * gridDim.y + blockIdx.y;\n    for (int i = threadIdx.x; i < G::Elements; i += 128)\n      partials[(split * tiles + tile) * G::Elements + i] = scratch[i];\n    __threadfence();\n    __syncthreads();\n    if (threadIdx.x == 0) {\n      cuda::atomic_ref<int, cuda::thread_scope_device> counter(locks[tile]);\n      last = counter.fetch_add(1, cuda::memory_order_acq_rel) == Splits - 1;\n    }\n    __syncthreads();\n    if (last) {\n      const volatile float *ready = partials;\n      for (int i = threadIdx.x; i < G::Elements; i += 128) {\n        float sum = 0;\n        #pragma unroll\n        for (int peer = 0; peer < Splits; ++peer)\n          sum += ready[(peer * tiles + tile) * G::Elements + i];\n        const int row = row_base + i / BN, col = col_base + i % BN;\n        if (row < m) out[row * 256 + col] = sum;\n      }\n      __syncthreads();\n      if (threadIdx.x == 0) {\n        cuda::atomic_ref<int, cuda::thread_scope_device> counter(locks[tile]);\n        counter.store(0, cuda::memory_order_release);\n      }\n    }\n  }\n}\n}\n\n// Offline compilation excludes only the FFI host wrapper below this marker.\n#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/type.cuh>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\nnamespace sglang {\ntemplate<int BM, int BN, int BK, bool Cluster>\nvoid launch_router_cluster(tvm::ffi::TensorView x, tvm::ffi::TensorView hi,\n    tvm::ffi::TensorView lo, tvm::ffi::TensorView partials,\n    tvm::ffi::TensorView locks, tvm::ffi::TensorView out) {\n  using G = openk_router_cluster::Geometry<BM, BN, BK>;\n  auto function = openk_router_cluster::kernel<BM, BN, BK, Cluster>;\n  host::RuntimeDeviceCheck(cudaFuncSetAttribute(function,\n      cudaFuncAttributeMaxDynamicSharedMemorySize, G::SharedBytes));\n  cudaLaunchConfig_t config = {};\n  config.gridDim = dim3(8, 256 / BN, (x.size(0) + BM - 1) / BM);\n  config.blockDim = dim3(128);\n  config.dynamicSmemBytes = G::SharedBytes;\n  config.stream = host::LaunchKernel::resolve_device(x.device());\n  cudaLaunchAttribute attr = {};\n  if constexpr (Cluster) {\n    attr.id = cudaLaunchAttributeClusterDimension;\n    attr.val.clusterDim.x = 8;\n    attr.val.clusterDim.y = attr.val.clusterDim.z = 1;\n    config.attrs = &attr;\n    config.numAttrs = 1;\n  }\n  host::RuntimeDeviceCheck(cudaLaunchKernelEx(&config, function,\n      static_cast<const uint16_t *>(x.data_ptr()), static_cast<const uint16_t *>(hi.data_ptr()),\n      static_cast<const uint16_t *>(lo.data_ptr()), static_cast<float *>(partials.data_ptr()),\n      static_cast<int *>(locks.data_ptr()), static_cast<float *>(out.data_ptr()), int(x.size(0))));\n  host::RuntimeDeviceCheck(cudaGetLastError());\n}\ntemplate<int BK, bool Cluster>\nvoid dispatch_router_cluster(tvm::ffi::TensorView x, tvm::ffi::TensorView hi,\n    tvm::ffi::TensorView lo, tvm::ffi::TensorView partials,\n    tvm::ffi::TensorView locks, tvm::ffi::TensorView out) {\n  if (x.size(0) <= 8) launch_router_cluster<8,16,BK,Cluster>(x,hi,lo,partials,locks,out);\n  else if (x.size(0) <= 16) launch_router_cluster<16,16,BK,Cluster>(x,hi,lo,partials,locks,out);\n  else if (x.size(0) <= 64) launch_router_cluster<32,16,BK,Cluster>(x,hi,lo,partials,locks,out);\n  else launch_router_cluster<32,64,BK,Cluster>(x,hi,lo,partials,locks,out);\n}\nvoid openk_cluster_router(tvm::ffi::TensorView x, tvm::ffi::TensorView hi,\n    tvm::ffi::TensorView lo, tvm::ffi::TensorView partials,\n    tvm::ffi::TensorView locks, tvm::ffi::TensorView out, int64_t bk, int64_t clustered) {\n  host::RuntimeCheck(x.size(1)==8192 && x.size(0)>1 && x.size(0)<=32 && clustered==1);\n  if (x.size(0)<=8) launch_router_cluster<8,16,128,true>(x,hi,lo,partials,locks,out);\n  else if (x.size(0)<=16) launch_router_cluster<16,16,128,true>(x,hi,lo,partials,locks,out);\n  else launch_router_cluster<32,16,64,true>(x,hi,lo,partials,locks,out);\n}\n}\n'


def _load_cluster_router():
    digest = hashlib.sha256(_CLUSTER_ROUTER_SOURCE.encode()).hexdigest()[:16]
    entry = Path(tempfile.gettempdir()) / ('openk_cluster_router_' + digest + '.cuh')
    entry.write_text(_CLUSTER_ROUTER_SOURCE)
    return load_jit('openk_cluster_router', digest, cuda_files=[str(entry)],
                    cuda_wrappers=[('run', 'openk_cluster_router')],
                    extra_cuda_cflags=['-O3', '-ftz=false'])


_cluster_router_previous_prepare = prepare
_cluster_router_previous_kernel = kernel_fn


def prepare(weights):
    state = _cluster_router_previous_prepare(weights)
    state['cluster_router_module'] = None
    if state['is_hopper'] and weights['router'].shape == (256, 8192):
        state['cluster_router_hi'] = state['router_hi_t'].T.contiguous()
        state['cluster_router_lo'] = state['router_lo_t'].T.contiguous()
        state['cluster_router_module'] = _load_cluster_router()
    return state


def _cluster_router(x, state):
    m = x.shape[0]
    bm = 8 if m <= 8 else 16 if m <= 16 else 32
    bn = 16 if m <= 64 else 64
    bk, clustered = (128 if m <= 16 else 64), True
    elements = 8 * triton.cdiv(m, bm) * 256 * bm if not clustered else 0
    partials = torch.empty((elements,), device=x.device, dtype=torch.float32)
    out = torch.empty((m, 256), device=x.device, dtype=torch.float32)
    # The global-control kernel restores every used counter before returning.
    state['cluster_router_module'].run(x, state['cluster_router_hi'], state['cluster_router_lo'],
        partials, state['router_locks'], out, bk, int(clustered))
    return out


def kernel_fn(data, state):
    x = data['x']
    if (data['config']['layer'] == 'router' and 2 <= x.shape[0] <= 32
            and x.shape[1] == 8192 and x.is_contiguous()
            and state['cluster_router_module'] is not None):
        return _cluster_router(x, state)
    return _cluster_router_previous_kernel(data, state)


# ---------------------------------------------------------------------------
# Large-m path (m >= 128): appended to the selected submission; m < 128 dispatch is unchanged.
#  * pooler: CUTLASS 4.5 SM90 TMA warp-specialized ping-pong GEMM (64-row tiles, persistent
#    scheduler), BF16 operands, FP32 accumulation, one BF16 rounding of the output.
#  * router: Triton TMA split-K kernel that loads each x tile once and accumulates both BF16
#    hi and lo products into one FP32 accumulator, reduced with FP32 atomics into a zeroed output.
# Everything else (and any failure to build) falls through to the selected implementation.
import concurrent.futures as _lm_futures
from triton.tools.tensor_descriptor import TensorDescriptor as _LMDescriptor

_LM_TEMPLATE = '// D[M,N] = A[M,K] * B[N,K]^T, BF16 operands (K contiguous), FP32 accumulation.\n// Placeholders are substituted from Python: OPENK_TM/TN/TK, OPENK_CM/CN, OPENK_KSCHED,\n// OPENK_ESCHED, OPENK_TSCHED, OPENK_LAYOUTD, OPENK_ELEMD, OPENK_STAGES, OPENK_NAME.\n#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\n\n#include <cute/tensor.hpp>\n#include <cutlass/cutlass.h>\n#include <cutlass/numeric_types.h>\n#include <cutlass/epilogue/collective/collective_builder.hpp>\n#include <cutlass/gemm/collective/collective_builder.hpp>\n#include <cutlass/gemm/device/gemm_universal_adapter.h>\n#include <cutlass/gemm/dispatch_policy.hpp>\n#include <cutlass/gemm/kernel/gemm_universal.hpp>\n#include <cutlass/gemm/kernel/tile_scheduler.hpp>\n\nnamespace OPENK_NAME {\nusing namespace cute;\nusing ElementAB = cutlass::bfloat16_t;\nusing ElementD = OPENK_ELEMD;\nusing LayoutA = cutlass::layout::RowMajor;\nusing LayoutB = cutlass::layout::ColumnMajor;\nusing LayoutD = cutlass::layout::OPENK_LAYOUTD;\nusing TileShape = Shape<Int<OPENK_TM>, Int<OPENK_TN>, Int<OPENK_TK>>;\nusing ClusterShape = Shape<Int<OPENK_CM>, Int<OPENK_CN>, _1>;\nconstexpr int AlignD = 16 / sizeof(ElementD);\n\nusing CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<\n    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,\n    cutlass::epilogue::collective::EpilogueTileAuto, float, float,\n    void, LayoutD, AlignD, ElementD, LayoutD, AlignD,\n    cutlass::epilogue::OPENK_ESCHED>::CollectiveOp;\n\nusing CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<\n    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,\n    ElementAB, LayoutA, 8, ElementAB, LayoutB, 8, float,\n    TileShape, ClusterShape,\n    OPENK_STAGES,\n    cutlass::gemm::OPENK_KSCHED>::CollectiveOp;\n\nusing GemmKernel = cutlass::gemm::kernel::GemmUniversal<\n    Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue,\n    cutlass::gemm::OPENK_TSCHED>;\nusing Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;\n\ninline int sm_count() {\n  static int count = [] {\n    int device = 0, value = 0;\n    cudaGetDevice(&device);\n    cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device);\n    return value;\n  }();\n  return count;\n}\n\ntemplate <class Sched>\ninline void set_scheduler(Sched &s, int64_t splits, int64_t decomp, int64_t reduction, int64_t swizzle,\n                          int64_t raster) {\n  using namespace cutlass::gemm::kernel::detail;\n  s.max_swizzle_size = int(swizzle);\n  s.raster_order = raster == 1 ? RasterOrderOptions::AlongM\n                   : raster == 2 ? RasterOrderOptions::AlongN : RasterOrderOptions::Heuristic;\n  if constexpr (requires { s.splits; s.decomposition_mode; s.reduction_mode; }) {\n    s.splits = decomp == 1 ? 1 : int(splits);\n    s.decomposition_mode = decomp == 1 ? DecompositionMode::DataParallel\n                           : decomp == 2 ? DecompositionMode::SplitK\n                           : decomp == 3 ? DecompositionMode::StreamK : DecompositionMode::Heuristic;\n    s.reduction_mode = reduction ? ReductionMode::Nondeterministic : ReductionMode::Deterministic;\n  }\n}\n\ntemplate <class S>\ninline S make_stride3(int64_t s0, int64_t s1, int64_t s2) {\n  S s{};\n  using T0 = cute::remove_cvref_t<decltype(cute::get<0>(s))>;\n  using T1 = cute::remove_cvref_t<decltype(cute::get<1>(s))>;\n  using T2 = cute::remove_cvref_t<decltype(cute::get<2>(s))>;\n  if constexpr (!cute::is_static<T0>::value) cute::get<0>(s) = s0;\n  if constexpr (!cute::is_static<T1>::value) cute::get<1>(s) = s1;\n  if constexpr (!cute::is_static<T2>::value) cute::get<2>(s) = s2;\n  return s;\n}\n\n// A: [M, K] rows of stride K; B: [N, K] rows of stride K. With L > 1, batch l covers\n// K columns [l*K/L, (l+1)*K/L) and writes D_l, a packed [M,N] (RowMajor) or [N,M] (ColumnMajor) slab.\ninline typename Gemm::Arguments make_args(const void *a, const void *b, void *d, int M, int N, int K, int L,\n                                          int64_t splits, int64_t decomp, int64_t reduction,\n                                          int64_t swizzle, int64_t raster) {\n  using StrideA = typename GemmKernel::StrideA;\n  using StrideB = typename GemmKernel::StrideB;\n  using StrideC = typename GemmKernel::StrideC;\n  using StrideD = typename GemmKernel::StrideD;\n  cutlass::KernelHardwareInfo hw;\n  hw.device_id = 0;\n  // Persistent schedulers ignore `splits`; there it optionally caps the persistent grid.\n  hw.sm_count = (splits > 1 && decomp == 1) ? int(splits) : sm_count();\n  const int Kl = K / L;\n  const bool col = cute::is_same_v<LayoutD, cutlass::layout::ColumnMajor>;\n  const int64_t d0 = col ? 1 : N, d1 = col ? M : 1, d2 = int64_t(M) * N;\n  typename Gemm::Arguments args{\n      cutlass::gemm::GemmUniversalMode::kGemm,\n      {M, N, Kl, L},\n      {static_cast<const ElementAB *>(a), make_stride3<StrideA>(K, 1, Kl),\n       static_cast<const ElementAB *>(b), make_stride3<StrideB>(K, 1, Kl)},\n      {{}, nullptr, make_stride3<StrideC>(d0, d1, d2),\n       static_cast<ElementD *>(d), make_stride3<StrideD>(d0, d1, d2)},\n      hw};\n  args.epilogue.thread.alpha = 1.0f;\n  args.epilogue.thread.beta = 0.0f;\n  set_scheduler(args.scheduler, splits, decomp, reduction, swizzle, raster);\n  return args;\n}\n}  // namespace OPENK_NAME\n\nnamespace sglang {\n// a: [M,K], b: [N,K]; d: [M,N] row-major (RowMajor) or [N,M] row-major (ColumnMajor).\nint64_t OPENK_NAME_ws(int64_t M, int64_t N, int64_t K, int64_t splits, int64_t decomp, int64_t reduction,\n                      int64_t swizzle, int64_t raster, int64_t L) {\n  auto args = OPENK_NAME::make_args(nullptr, nullptr, nullptr, int(M), int(N), int(K), int(L), splits, decomp,\n                                    reduction, swizzle, raster);\n  if (OPENK_NAME::Gemm::can_implement(args) != cutlass::Status::kSuccess) return -1;\n  return int64_t(OPENK_NAME::Gemm::get_workspace_size(args));\n}\n\nvoid OPENK_NAME_run(tvm::ffi::TensorView a, tvm::ffi::TensorView b, tvm::ffi::TensorView d,\n                    tvm::ffi::TensorView ws, int64_t splits, int64_t decomp, int64_t reduction, int64_t swizzle,\n                    int64_t raster, int64_t L) {\n  const int M = int(a.size(0)), K = int(a.size(1)), N = int(b.size(0));\n  host::RuntimeCheck(K % L == 0 && int64_t(d.numel()) >= L * M * N, "bad split");\n  auto args = OPENK_NAME::make_args(a.data_ptr(), b.data_ptr(), d.data_ptr(), M, N, K, int(L), splits, decomp,\n                                    reduction, swizzle, raster);\n  OPENK_NAME::Gemm gemm;\n  host::RuntimeCheck(gemm.can_implement(args) == cutlass::Status::kSuccess, "cutlass can_implement failed");\n  const size_t need = OPENK_NAME::Gemm::get_workspace_size(args);\n  host::RuntimeCheck(size_t(ws.size(0)) >= need, "workspace too small");\n  auto stream = host::LaunchKernel::resolve_device(a.device());\n  host::RuntimeCheck(gemm.initialize(args, need ? ws.data_ptr() : nullptr, stream) == cutlass::Status::kSuccess,\n                     "cutlass initialize failed");\n  host::RuntimeCheck(gemm.run(stream) == cutlass::Status::kSuccess, "cutlass run failed");\n}\n}  // namespace sglang\n'

# name: (TM, TN, TK) ping-pong, persistent scheduler, BF16 row-major output.
_LM_GEMMS = {"pp64x64x128": (64, 64, 128), "pp64x128x64": (64, 128, 64)}


def _lm_render(name, tm, tn, tk):
    rep = dict(OPENK_TM=str(tm), OPENK_TN=str(tn), OPENK_TK=str(tk), OPENK_CM="1", OPENK_CN="1",
               OPENK_KSCHED="KernelTmaWarpSpecializedPingpong", OPENK_ESCHED="TmaWarpSpecialized",
               OPENK_TSCHED="PersistentScheduler", OPENK_LAYOUTD="RowMajor", OPENK_ELEMD="cutlass::bfloat16_t",
               OPENK_STAGES="cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>("
                            "sizeof(typename CollectiveEpilogue::SharedStorage))>",
               OPENK_NAME=name)
    text = _LM_TEMPLATE
    for key, value in rep.items():
        text = text.replace(key, value)
    return text


def _lm_build(name):
    text = _lm_render("openk_lm_" + name, *_LM_GEMMS[name])
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    entry = Path(tempfile.gettempdir()) / ("openk_lm_" + name + "_" + digest + ".cuh")
    entry.write_text(text)
    # NDEBUG removes device asserts, whose calls otherwise serialize the WGMMA pipeline.
    return load_jit("openk_lm_" + name, digest, cuda_files=[str(entry)],
                    cuda_wrappers=[("run", "openk_lm_" + name + "_run"), ("ws", "openk_lm_" + name + "_ws")],
                    extra_dependencies=["cutlass"], extra_cuda_cflags=["-O3", "-DNDEBUG"])


@triton.jit
def _lm_router(XD, HD, LD, OUT, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BK: tl.constexpr, SPLIT: tl.constexpr, STAGES: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    split = tl.program_id(2)
    steps: tl.constexpr = K // (BK * SPLIT)
    k0 = split * steps * BK
    acc = tl.zeros((BM, BN), tl.float32)
    for i in tl.range(steps, num_stages=STAGES):
        kk = k0 + i * BK
        a = XD.load([pm * BM, kk])
        # Both BF16 halves accumulate in FP32; nothing is rounded to BF16.
        acc = tl.dot(a, HD.load([pn * BN, kk]).T, acc)
        acc = tl.dot(a, LD.load([pn * BN, kk]).T, acc)
    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    tl.atomic_add(OUT + rows[:, None] * N + cols[None, :], acc, mask=rows[:, None] < M, sem="relaxed")


_lm_previous_prepare = prepare
_lm_previous_kernel = kernel_fn


def prepare(weights):
    state = _lm_previous_prepare(weights)
    state["lm_gemm"] = {}
    state["lm_router"] = False
    if not state["is_hopper"]:
        return state
    try:
        with _lm_futures.ThreadPoolExecutor(len(_LM_GEMMS)) as pool:
            modules = dict(zip(_LM_GEMMS, pool.map(_lm_build, _LM_GEMMS)))
        state["lm_gemm"] = modules
        state["lm_ws"] = torch.empty(16, dtype=torch.uint8, device=weights["router"].device)
    except Exception as exc:  # noqa: BLE001 - fall back to the selected path
        print("large-m CUTLASS build failed:", repr(exc)[-500:])
    router = weights["router"]
    if router.shape == (256, 8192):
        hi = router.to(torch.bfloat16)
        state["lm_router_hi"] = hi.contiguous()
        state["lm_router_lo"] = (router - hi.float()).to(torch.bfloat16).contiguous()
        state["lm_router"] = True
    return state


def _lm_pooler(x, weight, state):
    # Persistent ping-pong is used only for whole 64-row tiles that fit in one wave of CTAs
    # (64x64 tiles at 128 tokens, 64x128 tiles at 192/256). Partially filled row tiles measured
    # 0.4-0.95x of cuBLAS (e.g. 129, 136, 160, 200 tokens), so those keep the selected path.
    m = x.shape[0]
    name = "pp64x64x128" if m <= 128 else "pp64x128x64"
    module = state["lm_gemm"][name]
    out = torch.empty((m, weight.shape[0]), device=x.device, dtype=torch.bfloat16)
    module.run(x, weight, out, state["lm_ws"], 1, 1, 0, 1, 0, 1)
    return out


def _lm_router_run(x, state):
    m = x.shape[0]
    bm, bn, bk, split, stages = (64, 64, 128, 16, 4) if m < 192 else (64, 64, 128, 8, 4)
    out = torch.zeros((m, 256), device=x.device, dtype=torch.float32)
    xd = _LMDescriptor.from_tensor(x, [bm, bk])
    hd = _LMDescriptor.from_tensor(state["lm_router_hi"], [bn, bk])
    ld = _LMDescriptor.from_tensor(state["lm_router_lo"], [bn, bk])
    _lm_router[(triton.cdiv(m, bm), 256 // bn, split)](xd, hd, ld, out, m, 256, 8192, bm, bn, bk, split, stages,
                                                      num_warps=4)
    return out


def kernel_fn(data, state):
    x = data["x"]
    m = x.shape[0]
    layer = data["config"]["layer"]
    if 128 <= m <= 320 and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        if layer == "router" and state["lm_router"] and x.shape[1] == 8192:
            return _lm_router_run(x, state)
        if layer == "pooler" and m <= 256 and m % 64 == 0 and len(state["lm_gemm"]) == len(_LM_GEMMS):
            weight = state["pooler"][: data["config"]["n"]]
            if weight.dtype == torch.bfloat16 and weight.shape[1] == x.shape[1] and weight.is_contiguous():
                return _lm_pooler(x, weight, state)
    return _lm_previous_kernel(data, state)


# ---------------------------------------------------------------------------
# Large-m v2 (appended to claude_large_m.py): qkv_gate at exactly 128 tokens uses a hand-written
# TMA + WGMMA split-K kernel. One CTA = all 128 token rows x 64 weight rows x 1/3 of K, three
# K-split CTAs form a thread-block cluster and sum their FP32 tiles through distributed shared
# memory in fixed order (no workspace, atomics or memset), then round once to BF16.
# Source: bench/claude/large_m/splitk_src.py (rendered for the (128, 64) tile).
_LM2_SOURCE = '\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <type_traits>\n\n#ifndef OPENK_LMK_TMASTORE\n#define OPENK_LMK_TMASTORE 0\n#endif\n#ifndef OPENK_LMK_STOREMODE\n#define OPENK_LMK_STOREMODE 0\n#endif\n#ifndef OPENK_LMK_S1NOBAR\n#define OPENK_LMK_S1NOBAR 0\n#endif\n#ifndef OPENK_LMK_LOCALSELF\n#define OPENK_LMK_LOCALSELF 1\n#endif\n#ifndef OPENK_LMK_NOREDUCE\n#define OPENK_LMK_NOREDUCE 0\n#endif\n#ifndef OPENK_LMK_NOSTORE\n#define OPENK_LMK_NOSTORE 0\n#endif\n#ifndef OPENK_LMK_TRACE\n#define OPENK_LMK_TRACE 0\n#endif\n#ifndef OPENK_LMK_OVERLAP\n#define OPENK_LMK_OVERLAP 1\n#endif\n#ifndef OPENK_LMK_MAXSTAGES\n#define OPENK_LMK_MAXSTAGES 8\n#endif\nnamespace openk_lmk {\nconstexpr int BK = 64;\nconstexpr int SMEM_LIMIT = 232448;\n\n#if OPENK_LMK_TRACE\n__device__ unsigned long long g_trace[4096 * 8];\n__device__ __forceinline__ unsigned long long gtime() {\n  unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t;\n}\n#define TRACE(slot) do { g_trace[(blockIdx.y * gridDim.x + blockIdx.x) * 8 + (slot)] = gtime(); } while (0)\n#else\n#define TRACE(slot) do {} while (0)\n#endif\n__device__ __forceinline__ uint32_t smem_u32(const void *p) {\n  return static_cast<uint32_t>(__cvta_generic_to_shared(p));\n}\n__device__ __forceinline__ void mbar_init(uint64_t *bar, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");\n}\n__device__ __forceinline__ void mbar_wait(uint64_t *bar, int phase) {\n  asm volatile("{\\n.reg .pred p;\\nWAIT_%=:\\n"\n               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n"\n               "@!p bra WAIT_%=;\\n}\\n" :: "r"(smem_u32(bar)), "r"(phase) : "memory");\n}\n__device__ __forceinline__ void mbar_expect(uint64_t *bar, int bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");\n}\n__device__ __forceinline__ void mbar_arrive(uint64_t *bar) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");\n}\n__device__ __forceinline__ void tma_load(void *dst, const CUtensorMap *map, uint64_t *bar, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n               :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");\n}\n// K-major operand, 128-byte swizzle: 8-row core groups 1024 B apart.\n__device__ __forceinline__ uint64_t desc(const void *p) {\n  return (uint64_t((smem_u32(p) & 0x3FFFF) >> 4)) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62);\n}\n// Final barrier: only orders shared-memory reads before peers exit, so no release of the global stores.\n__device__ __forceinline__ void cluster_sync_relaxed() {\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;\\nbarrier.cluster.wait.aligned;" ::: "memory");\n}\n__device__ __forceinline__ void cluster_sync_all() {\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n}\n\n__device__ __forceinline__ void wgmma_n32(float *d, uint64_t da, uint64_t db) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])\n               : "l"(da), "l"(db));\n}\n\n__device__ __forceinline__ void wgmma_n48(float *d, uint64_t da, uint64_t db) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, p, 1, 1, 0, 0;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])\n               : "l"(da), "l"(db));\n}\n\n__device__ __forceinline__ void wgmma_n64(float *d, uint64_t da, uint64_t db) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n               : "l"(da), "l"(db));\n}\n\n__device__ __forceinline__ void wgmma_n96(float *d, uint64_t da, uint64_t db) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, p, 1, 1, 0, 0;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])\n               : "l"(da), "l"(db));\n}\n\n__device__ __forceinline__ void wgmma_n128(float *d, uint64_t da, uint64_t db) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n               : "l"(da), "l"(db));\n}\n\n__device__ __forceinline__ void wgmma_n144(float *d, uint64_t da, uint64_t db) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, p, 1, 1, 0, 0;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])\n               : "l"(da), "l"(db));\n}\n\n__device__ __forceinline__ void wgmma_n192(float *d, uint64_t da, uint64_t db) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, p, 1, 1, 0, 0;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])\n               : "l"(da), "l"(db));\n}\n\ntemplate <int BN>\n__device__ __forceinline__ void wgmma(float *d, uint64_t da, uint64_t db) {\n  if constexpr (BN == 32) wgmma_n32(d, da, db);\n  if constexpr (BN == 48) wgmma_n48(d, da, db);\n  if constexpr (BN == 64) wgmma_n64(d, da, db);\n  if constexpr (BN == 96) wgmma_n96(d, da, db);\n  if constexpr (BN == 128) wgmma_n128(d, da, db);\n  if constexpr (BN == 144) wgmma_n144(d, da, db);\n  if constexpr (BN == 192) wgmma_n192(d, da, db);\n}\n\ntemplate <int MT, int BN> struct Cfg {\n  static constexpr int A_BYTES = MT * BK * 2;\n  static constexpr int B_BYTES = BN * BK * 2;\n  static constexpr int STAGE = A_BYTES + B_BYTES;\n  static constexpr int STAGES_FIT = (SMEM_LIMIT - 2048) / STAGE;\n  static constexpr int STAGES = STAGES_FIT > OPENK_LMK_MAXSTAGES ? OPENK_LMK_MAXSTAGES : STAGES_FIT;\n  static constexpr int RED_STRIDE = BN + 4;  // floats; breaks the 8-row bank pattern\n  static constexpr int MB = MT / 128;        // m64 blocks per consumer warpgroup\n  static constexpr int STAGE_OUT = (MT * RED_STRIDE * 4 + 1023) / 1024 * 1024;  // BF16 output staging\n  static_assert(!OPENK_LMK_TMASTORE || STAGE_OUT + MT * BN * 2 <= STAGES * STAGE, "staging must fit in the pipeline buffers");\n  static constexpr int SMEM = STAGES * STAGE + 1024 + 2 * 8 * STAGES + 64;\n  static_assert(MT * RED_STRIDE * 4 <= STAGES * STAGE, "reduction tile must fit in the pipeline buffers");\n  static_assert(MT % 128 == 0 && BN % 16 == 0, "tile");\n};\n\n// Sum S peers\' FP32 tiles for rows [r0, r0 + total / per_row); R items per thread are pulled from all\n// peers before any sum so that the distributed-shared-memory latencies overlap.\ntemplate <int MT, int BN, int S, int RS = BN + 4>\n__device__ __forceinline__ void reduce_rows(const float *red, __nv_bfloat16 *__restrict__ out, int M, int N, int n0,\n                                            int r0, int total, int per_row, __nv_bfloat16 *stage = nullptr) {\n  constexpr int R = S >= 4 ? 1 : 4 / S;\n  const uint32_t base_addr = smem_u32(red);\n  for (int base = threadIdx.x - 128; base < total; base += 256 * R) {\n    float4 v[R][S];\n#pragma unroll\n    for (int r = 0; r < R; ++r) {\n      const int idx = base + r * 256;\n      const int row = r0 + idx / per_row, c4 = (idx % per_row) * 4;\n      const uint32_t addr = base_addr + (row * RS + c4) * 4;\n#pragma unroll\n      for (int p = 0; p < S; ++p) {\n        if (idx < total) {\n          if (S == 1 || (OPENK_LMK_LOCALSELF && p == int(blockIdx.x))) {\n            asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"\n                         : "=f"(v[r][p].x), "=f"(v[r][p].y), "=f"(v[r][p].z), "=f"(v[r][p].w) : "r"(addr));\n          } else {\n            uint32_t remote;\n            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(addr), "r"(p));\n            asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"\n                         : "=f"(v[r][p].x), "=f"(v[r][p].y), "=f"(v[r][p].z), "=f"(v[r][p].w) : "r"(remote));\n          }\n        }\n      }\n    }\n#pragma unroll\n    for (int r = 0; r < R; ++r) {\n      const int idx = base + r * 256;\n      const int row = r0 + idx / per_row, c4 = (idx % per_row) * 4;\n      if (idx < total && row < M && !OPENK_LMK_NOSTORE) {\n        float4 sum = v[r][0];\n#pragma unroll\n        for (int p = 1; p < S; ++p) { sum.x += v[r][p].x; sum.y += v[r][p].y; sum.z += v[r][p].z; sum.w += v[r][p].w; }\n        __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y), hi = __floats2bfloat162_rn(sum.z, sum.w);\n        uint2 packed = make_uint2(*reinterpret_cast<uint32_t *>(&lo), *reinterpret_cast<uint32_t *>(&hi));\n        if (OPENK_LMK_STOREMODE == 1) packed = make_uint2(0, 0);\n        if (stage != nullptr)\n          *reinterpret_cast<uint2 *>(stage + (row - r0) * BN + c4) = packed;\n        else if (OPENK_LMK_STOREMODE == 2)\n          asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(base_addr + (threadIdx.x % 64) * 8), "r"(packed.x), "r"(packed.y));\n        else\n          *reinterpret_cast<uint2 *>(out + size_t(row) * N + n0 + c4) = packed;\n      }\n    }\n  }\n}\n\ntemplate <int MT, int BN>\n__global__ void __launch_bounds__(384, 1) kernel(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw,\n                                                 __nv_bfloat16 *__restrict__ out, int M, int N, int KB,\n                                                 const __grid_constant__ CUtensorMap to) {\n  using C = Cfg<MT, BN>;\n  extern __shared__ uint8_t smem_raw[];\n  uint8_t *smem = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));\n  uint64_t *full = reinterpret_cast<uint64_t *>(smem + C::STAGES * C::STAGE);\n  uint64_t *empty = full + C::STAGES;\n  float *red = reinterpret_cast<float *>(smem);\n  const int S = gridDim.x, split = blockIdx.x, n0 = blockIdx.y * BN;\n  const int kb0 = split * KB / S, kb1 = (split + 1) * KB / S, nk = kb1 - kb0;\n  const int wg = threadIdx.x / 128;\n  if (threadIdx.x == 0) {\n    TRACE(0);\n    for (int s = 0; s < C::STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 2); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (wg == 0) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");\n    if (threadIdx.x == 0) {\n      asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");\n      asm volatile("prefetch.tensormap [%0];" :: "l"(&tw) : "memory");\n      for (int i = 0; i < nk; ++i) {\n        const int s = i % C::STAGES;\n        if (i >= C::STAGES) mbar_wait(&empty[s], ((i / C::STAGES) + 1) & 1);\n        uint8_t *a = smem + s * C::STAGE;\n        mbar_expect(&full[s], C::STAGE);\n        const int k = (kb0 + i) * BK;\n        tma_load(a, &tx, &full[s], k, 0);\n        tma_load(a + C::A_BYTES, &tw, &full[s], k, n0);\n      }\n    }\n    __syncwarp();\n  } else {\n    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");\n    const int cw = wg - 1;\n    float acc[C::MB][BN / 2];\n#pragma unroll\n    for (int b = 0; b < C::MB; ++b)\n#pragma unroll\n      for (int j = 0; j < BN / 2; ++j) acc[b][j] = 0.f;\n    for (int i = 0; i < nk; ++i) {\n      const int s = i % C::STAGES;\n      mbar_wait(&full[s], (i / C::STAGES) & 1);\n      if (i == 0 && threadIdx.x == 128) TRACE(1);\n      const uint8_t *a = smem + s * C::STAGE;\n      const uint8_t *b = a + C::A_BYTES;\n      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n#pragma unroll\n      for (int kk = 0; kk < BK / 16; ++kk) {\n        const uint64_t db = desc(b + kk * 32);\n#pragma unroll\n        for (int mb = 0; mb < C::MB; ++mb)\n          wgmma<BN>(acc[mb], desc(a + (cw * C::MB + mb) * 64 * 128 + kk * 32), db);\n      }\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n#if OPENK_LMK_OVERLAP\n      // Keep this stage\'s WGMMAs in flight; the previous stage\'s operands are now free.\n      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      if (i > 0 && threadIdx.x % 128 == 0) mbar_arrive(&empty[(i + C::STAGES - 1) % C::STAGES]);\n#else\n      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n      if (threadIdx.x % 128 == 0) mbar_arrive(&empty[s]);\n#endif\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n    if (threadIdx.x == 128) TRACE(2);\n    // Both consumer warpgroups must finish reading the pipeline buffers before they are reused.\n    asm volatile("bar.sync 1, 256;" ::: "memory");\n    const int t = threadIdx.x % 128, w = t / 32, l = t % 32;\n#pragma unroll\n    for (int mb = 0; mb < C::MB; ++mb) {\n      const int row = (cw * C::MB + mb) * 64 + w * 16 + l / 4;\n#pragma unroll\n      for (int j = 0; j < BN / 8; ++j) {\n        const int col = j * 8 + (l % 4) * 2;\n        *reinterpret_cast<float2 *>(&red[row * C::RED_STRIDE + col]) = make_float2(acc[mb][4 * j], acc[mb][4 * j + 1]);\n        *reinterpret_cast<float2 *>(&red[(row + 8) * C::RED_STRIDE + col]) = make_float2(acc[mb][4 * j + 2], acc[mb][4 * j + 3]);\n      }\n    }\n  }\n  cluster_sync_all();\n  if (threadIdx.x == 128) TRACE(3);\n  if (wg != 0 && !OPENK_LMK_NOREDUCE) {\n#if OPENK_LMK_TMASTORE\n    // Rows are owned in 8-row chunks so every TMA store box lies inside this CTA\'s slice.\n    const int chunks = MT / 8, c0 = split * chunks / S, c1 = (split + 1) * chunks / S;\n    const int r0 = c0 * 8, r1 = c1 * 8;\n    __nv_bfloat16 *stage = reinterpret_cast<__nv_bfloat16 *>(smem + C::STAGE_OUT);\n#else\n    const int r0 = split * MT / S, r1 = (split + 1) * MT / S;\n    __nv_bfloat16 *stage = nullptr;\n#endif\n    const int per_row = BN / 4, total = (r1 - r0) * per_row;\n    switch (S) {\n      case 1: reduce_rows<MT, BN, 1>(red, out, M, N, n0, r0, total, per_row, stage); break;\n      case 2: reduce_rows<MT, BN, 2>(red, out, M, N, n0, r0, total, per_row, stage); break;\n      case 3: reduce_rows<MT, BN, 3>(red, out, M, N, n0, r0, total, per_row, stage); break;\n      case 4: reduce_rows<MT, BN, 4>(red, out, M, N, n0, r0, total, per_row, stage); break;\n      case 5: reduce_rows<MT, BN, 5>(red, out, M, N, n0, r0, total, per_row, stage); break;\n      case 6: reduce_rows<MT, BN, 6>(red, out, M, N, n0, r0, total, per_row, stage); break;\n      case 7: reduce_rows<MT, BN, 7>(red, out, M, N, n0, r0, total, per_row, stage); break;\n      default: reduce_rows<MT, BN, 8>(red, out, M, N, n0, r0, total, per_row, stage); break;\n    }\n#if OPENK_LMK_TMASTORE\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n    asm volatile("bar.sync 1, 256;" ::: "memory");\n    if (threadIdx.x == 128) {\n      for (int r = r0; r < r1 && r < M; r += 8)\n        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"\n                     :: "l"(&to), "r"(n0), "r"(r), "r"(smem_u32(stage + (r - r0) * BN)) : "memory");\n      asm volatile("cp.async.bulk.commit_group;" ::: "memory");\n      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");\n    }\n#endif\n  }\n  if (!(OPENK_LMK_S1NOBAR && S == 1)) cluster_sync_relaxed();\n  if (threadIdx.x == 128) {\n    TRACE(4);\n#if OPENK_LMK_TRACE\n    unsigned smid; asm volatile("mov.u32 %0, %smid;" : "=r"(smid));\n    g_trace[(blockIdx.y * gridDim.x + blockIdx.x) * 8 + 5] = smid;\n#endif\n  }\n}\n\n\n\n// Version 3: like version 1, but x (L2 resident, short latency) and W (HBM, long latency) have\n// separate pipelines and producer threads, so more shared memory holds the long-latency W loads.\n#ifndef OPENK_LMK_SX\n#define OPENK_LMK_SX 6\n#endif\ntemplate <int MT, int BN> struct Cfg3 {\n  static constexpr int A_BYTES = MT * BK * 2;\n  static constexpr int B_BYTES = BN * BK * 2;\n  static constexpr int SX = OPENK_LMK_SX;\n  static constexpr int SW_FIT = (SMEM_LIMIT - 4096 - SX * A_BYTES) / B_BYTES;\n  static constexpr int SW = SW_FIT > 24 ? 24 : SW_FIT;\n  static constexpr int PIPE = SX * A_BYTES + SW * B_BYTES;\n  static constexpr int RS = BN + 4;\n  static constexpr int MB = MT / 128;\n  static constexpr int SMEM = PIPE + 1024 + 16 * (SX + SW) + 64;\n  static_assert(MT * RS * 4 <= PIPE, "reduction tile must fit in the pipeline buffers");\n  static_assert(SW >= 2, "stages");\n};\n\ntemplate <int MT, int BN>\n__global__ void __launch_bounds__(384, 1) kernel3(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw,\n                                                  __nv_bfloat16 *__restrict__ out, int M, int N, int KB) {\n  using C = Cfg3<MT, BN>;\n  extern __shared__ uint8_t smem_raw[];\n  uint8_t *smem = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));\n  uint8_t *xs = smem, *ws = smem + C::SX * C::A_BYTES;\n  uint64_t *fx = reinterpret_cast<uint64_t *>(smem + C::PIPE);\n  uint64_t *ex = fx + C::SX, *fw = ex + C::SX, *ew = fw + C::SW;\n  float *red = reinterpret_cast<float *>(smem);\n  const int S = gridDim.x, split = blockIdx.x, n0 = blockIdx.y * BN;\n  const int kb0 = split * KB / S, kb1 = (split + 1) * KB / S, nk = kb1 - kb0;\n  const int wg = threadIdx.x / 128;\n  if (threadIdx.x == 0) {\n    TRACE(0);\n    for (int s = 0; s < C::SX; ++s) { mbar_init(&fx[s], 1); mbar_init(&ex[s], 2); }\n    for (int s = 0; s < C::SW; ++s) { mbar_init(&fw[s], 1); mbar_init(&ew[s], 2); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (wg == 0) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");\n    if (threadIdx.x == 0) {\n      asm volatile("prefetch.tensormap [%0];" :: "l"(&tw) : "memory");\n      for (int i = 0; i < nk; ++i) {\n        const int s = i % C::SW;\n        if (i >= C::SW) mbar_wait(&ew[s], ((i / C::SW) + 1) & 1);\n        mbar_expect(&fw[s], C::B_BYTES);\n        tma_load(ws + s * C::B_BYTES, &tw, &fw[s], (kb0 + i) * BK, n0);\n      }\n    } else if (threadIdx.x == 32) {\n      asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");\n      for (int i = 0; i < nk; ++i) {\n        const int s = i % C::SX;\n        if (i >= C::SX) mbar_wait(&ex[s], ((i / C::SX) + 1) & 1);\n        mbar_expect(&fx[s], C::A_BYTES);\n        tma_load(xs + s * C::A_BYTES, &tx, &fx[s], (kb0 + i) * BK, 0);\n      }\n    }\n    __syncwarp();\n  } else {\n    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");\n    const int cw = wg - 1;\n    float acc[C::MB][BN / 2];\n#pragma unroll\n    for (int b = 0; b < C::MB; ++b)\n#pragma unroll\n      for (int j = 0; j < BN / 2; ++j) acc[b][j] = 0.f;\n    for (int i = 0; i < nk; ++i) {\n      const int sx = i % C::SX, sw = i % C::SW;\n      mbar_wait(&fw[sw], (i / C::SW) & 1);\n      mbar_wait(&fx[sx], (i / C::SX) & 1);\n      if (i == 0 && threadIdx.x == 128) TRACE(1);\n      const uint8_t *a = xs + sx * C::A_BYTES;\n      const uint8_t *b = ws + sw * C::B_BYTES;\n      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n#pragma unroll\n      for (int kk = 0; kk < BK / 16; ++kk) {\n        const uint64_t db = desc(b + kk * 32);\n#pragma unroll\n        for (int mb = 0; mb < C::MB; ++mb)\n          wgmma<BN>(acc[mb], desc(a + (cw * C::MB + mb) * 64 * 128 + kk * 32), db);\n      }\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      if (i > 0 && threadIdx.x % 128 == 0) {\n        mbar_arrive(&ex[(i + C::SX - 1) % C::SX]);\n        mbar_arrive(&ew[(i + C::SW - 1) % C::SW]);\n      }\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n    if (threadIdx.x == 128) TRACE(2);\n    asm volatile("bar.sync 1, 256;" ::: "memory");\n    const int t = threadIdx.x % 128, w = t / 32, l = t % 32;\n#pragma unroll\n    for (int mb = 0; mb < C::MB; ++mb) {\n      const int row = (cw * C::MB + mb) * 64 + w * 16 + l / 4;\n#pragma unroll\n      for (int j = 0; j < BN / 8; ++j) {\n        const int col = j * 8 + (l % 4) * 2;\n        *reinterpret_cast<float2 *>(&red[row * C::RS + col]) = make_float2(acc[mb][4 * j], acc[mb][4 * j + 1]);\n        *reinterpret_cast<float2 *>(&red[(row + 8) * C::RS + col]) = make_float2(acc[mb][4 * j + 2], acc[mb][4 * j + 3]);\n      }\n    }\n  }\n  cluster_sync_all();\n  if (threadIdx.x == 128) TRACE(3);\n  if (wg != 0) {\n    const int r0 = split * MT / S, r1 = (split + 1) * MT / S;\n    const int per_row = BN / 4, total = (r1 - r0) * per_row;\n    switch (S) {\n      case 1: reduce_rows<MT, BN, 1, C::RS>(red, out, M, N, n0, r0, total, per_row); break;\n      case 2: reduce_rows<MT, BN, 2, C::RS>(red, out, M, N, n0, r0, total, per_row); break;\n      case 3: reduce_rows<MT, BN, 3, C::RS>(red, out, M, N, n0, r0, total, per_row); break;\n      case 4: reduce_rows<MT, BN, 4, C::RS>(red, out, M, N, n0, r0, total, per_row); break;\n      case 5: reduce_rows<MT, BN, 5, C::RS>(red, out, M, N, n0, r0, total, per_row); break;\n      case 6: reduce_rows<MT, BN, 6, C::RS>(red, out, M, N, n0, r0, total, per_row); break;\n      case 7: reduce_rows<MT, BN, 7, C::RS>(red, out, M, N, n0, r0, total, per_row); break;\n      default: reduce_rows<MT, BN, 8, C::RS>(red, out, M, N, n0, r0, total, per_row); break;\n    }\n  }\n  cluster_sync_relaxed();\n  if (threadIdx.x == 128) TRACE(4);\n}\n\n// Version 2: a dedicated reduction region lets each CTA push its FP32 rows straight into the owning\n// peer\'s shared memory as soon as its own K loop ends (fire-and-forget DSMEM stores); one cluster\n// barrier then publishes them and every owner sums its S slots with local shared-memory loads.\ntemplate <int MT, int BN> struct Cfg2 {\n  static constexpr int A_BYTES = MT * BK * 2;\n  static constexpr int B_BYTES = BN * BK * 2;\n  static constexpr int STAGE = A_BYTES + B_BYTES;\n  static constexpr int RS = BN + 4;\n  static constexpr int RED_BYTES = (((MT + 8) * RS * 4) + 1023) / 1024 * 1024;\n  static constexpr int STAGES_FIT = (SMEM_LIMIT - 2048 - RED_BYTES) / STAGE;\n  static constexpr int STAGES = STAGES_FIT > OPENK_LMK_MAXSTAGES ? OPENK_LMK_MAXSTAGES : STAGES_FIT;\n  static constexpr int MB = MT / 128;\n  static constexpr int SMEM = STAGES * STAGE + RED_BYTES + 1024 + 2 * 8 * STAGES + 64;\n  static_assert(STAGES >= 3, "too few stages");\n};\n\ntemplate <int MT, int BN>\n__global__ void __launch_bounds__(384, 1) kernel2(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw,\n                                                  __nv_bfloat16 *__restrict__ out, int M, int N, int KB) {\n  using C = Cfg2<MT, BN>;\n  extern __shared__ uint8_t smem_raw[];\n  uint8_t *smem = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));\n  float *red = reinterpret_cast<float *>(smem + C::STAGES * C::STAGE);\n  uint64_t *full = reinterpret_cast<uint64_t *>(smem + C::STAGES * C::STAGE + C::RED_BYTES);\n  uint64_t *empty = full + C::STAGES;\n  const int S = gridDim.x, split = blockIdx.x, n0 = blockIdx.y * BN;\n  const int kb0 = split * KB / S, kb1 = (split + 1) * KB / S, nk = kb1 - kb0;\n  const int rows_max = (MT + S - 1) / S;\n  const int wg = threadIdx.x / 128;\n  if (threadIdx.x == 0) {\n    TRACE(0);\n    for (int s = 0; s < C::STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 2); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  // Phase 1 of the cluster barrier: every peer is running before anyone stores into its shared memory.\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n  if (wg == 0) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");\n    if (threadIdx.x == 0) {\n      asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");\n      asm volatile("prefetch.tensormap [%0];" :: "l"(&tw) : "memory");\n      for (int i = 0; i < nk; ++i) {\n        const int s = i % C::STAGES;\n        if (i >= C::STAGES) mbar_wait(&empty[s], ((i / C::STAGES) + 1) & 1);\n        uint8_t *a = smem + s * C::STAGE;\n        mbar_expect(&full[s], C::STAGE);\n        const int k = (kb0 + i) * BK;\n        tma_load(a, &tx, &full[s], k, 0);\n        tma_load(a + C::A_BYTES, &tw, &full[s], k, n0);\n      }\n    }\n    __syncwarp();\n    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n  } else {\n    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");\n    const int cw = wg - 1;\n    float acc[C::MB][BN / 2];\n#pragma unroll\n    for (int b = 0; b < C::MB; ++b)\n#pragma unroll\n      for (int j = 0; j < BN / 2; ++j) acc[b][j] = 0.f;\n    for (int i = 0; i < nk; ++i) {\n      const int s = i % C::STAGES;\n      mbar_wait(&full[s], (i / C::STAGES) & 1);\n      if (i == 0 && threadIdx.x == 128) TRACE(1);\n      const uint8_t *a = smem + s * C::STAGE;\n      const uint8_t *b = a + C::A_BYTES;\n      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n#pragma unroll\n      for (int kk = 0; kk < BK / 16; ++kk) {\n        const uint64_t db = desc(b + kk * 32);\n#pragma unroll\n        for (int mb = 0; mb < C::MB; ++mb)\n          wgmma<BN>(acc[mb], desc(a + (cw * C::MB + mb) * 64 * 128 + kk * 32), db);\n      }\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      if (i > 0 && threadIdx.x % 128 == 0) mbar_arrive(&empty[(i + C::STAGES - 1) % C::STAGES]);\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n    if (threadIdx.x == 128) TRACE(2);\n    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n    const int t = threadIdx.x % 128, w = t / 32, l = t % 32;\n#pragma unroll\n    for (int mb = 0; mb < C::MB; ++mb) {\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int row = (cw * C::MB + mb) * 64 + w * 16 + l / 4 + 8 * h;\n        int q = row * S / MT;\n        if (row < q * MT / S) --q;\n        if (row >= (q + 1) * MT / S) ++q;\n        const int lr = row - q * MT / S;\n        const uint32_t local = smem_u32(red + (split * rows_max + lr) * C::RS + (l % 4) * 2);\n        uint32_t remote;\n        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(q));\n#pragma unroll\n        for (int j = 0; j < BN / 8; ++j)\n          asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};"\n                       :: "r"(remote + j * 32), "f"(acc[mb][4 * j + 2 * h]), "f"(acc[mb][4 * j + 2 * h + 1]) : "memory");\n      }\n    }\n  }\n  cluster_sync_all();\n  if (threadIdx.x == 128) TRACE(3);\n  if (wg != 0) {\n    const int r0 = split * MT / S, r1 = (split + 1) * MT / S;\n    const int per_row = BN / 4, total = (r1 - r0) * per_row;\n    for (int idx = threadIdx.x - 128; idx < total; idx += 256) {\n      const int lr = idx / per_row, c4 = (idx % per_row) * 4, row = r0 + lr;\n      float4 sum = *reinterpret_cast<const float4 *>(red + lr * C::RS + c4);\n      for (int p = 1; p < S; ++p) {\n        const float4 v = *reinterpret_cast<const float4 *>(red + (p * rows_max + lr) * C::RS + c4);\n        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;\n      }\n      if (row < M) {\n        __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y), hi = __floats2bfloat162_rn(sum.z, sum.w);\n        uint2 packed = make_uint2(*reinterpret_cast<uint32_t *>(&lo), *reinterpret_cast<uint32_t *>(&hi));\n        *reinterpret_cast<uint2 *>(out + size_t(row) * N + n0 + c4) = packed;\n      }\n    }\n  }\n  if (threadIdx.x == 128) {\n    TRACE(4);\n#if OPENK_LMK_TRACE\n    unsigned smid; asm volatile("mov.u32 %0, %smid;" : "=r"(smid));\n    g_trace[(blockIdx.y * gridDim.x + blockIdx.x) * 8 + 5] = smid;\n#endif\n  }\n}\n\ntypedef CUresult (*EncodeTiled)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *,\n                                const cuuint64_t *, const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave,\n                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);\n\ninline EncodeTiled encoder() {\n  static EncodeTiled fn = [] {\n    void *p = nullptr;\n    cudaDriverEntryPointQueryResult q;\n    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);\n    return reinterpret_cast<EncodeTiled>(p);\n  }();\n  return fn;\n}\n\ninline bool make_map(CUtensorMap *map, const void *ptr, int rows, int cols, int box_rows, int box_cols = BK,\n                     bool swizzle = true) {\n  cuuint64_t dims[2] = {cuuint64_t(cols), cuuint64_t(rows)};\n  cuuint64_t strides[1] = {cuuint64_t(cols) * 2};\n  cuuint32_t box[2] = {cuuint32_t(box_cols), cuuint32_t(box_rows)};\n  cuuint32_t estr[2] = {1, 1};\n  return encoder()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(ptr), dims, strides, box, estr,\n                   CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,\n                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;\n}\n\ntemplate <int MT, int BN, int V = 1>\ninline cudaError_t launch(const void *x, const void *w, void *out, int M, int N, int K, int S, cudaStream_t stream) {\n  using C = std::conditional_t<V == 3, Cfg3<MT, BN>, std::conditional_t<V == 2, Cfg2<MT, BN>, Cfg<MT, BN>>>;\n  if (N % BN != 0 || K % BK != 0) return cudaErrorInvalidValue;\n  CUtensorMap tx, tw, to;\n  if (!make_map(&tx, x, M, K, MT) || !make_map(&tw, w, N, K, BN) || !make_map(&to, out, M, N, 8, BN, false))\n    return cudaErrorInvalidValue;\n  auto fn = [] { if constexpr (V == 3) return kernel3<MT, BN>; else if constexpr (V == 2) return kernel2<MT, BN>; else return kernel<MT, BN>; }();\n  cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);\n  if (e != cudaSuccess) return e;\n  if (S > 8) {\n    e = cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n    if (e != cudaSuccess) return e;\n  }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(S, N / BN, 1);\n  cfg.blockDim = dim3(384, 1, 1);\n  cfg.dynamicSmemBytes = C::SMEM;\n  cfg.stream = stream;\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeClusterDimension;\n  attr[0].val.clusterDim.x = S;\n  attr[0].val.clusterDim.y = 1;\n  attr[0].val.clusterDim.z = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = 1;\n  if constexpr (V == 1)\n    return cudaLaunchKernelEx(&cfg, fn, tx, tw, reinterpret_cast<__nv_bfloat16 *>(out), M, N, K / BK, to);\n  else\n    return cudaLaunchKernelEx(&cfg, fn, tx, tw, reinterpret_cast<__nv_bfloat16 *>(out), M, N, K / BK);\n}\ntemplate <int MT, int BN, int V = 1>\ninline int max_clusters(int S) {\n  using C = std::conditional_t<V == 3, Cfg3<MT, BN>, std::conditional_t<V == 2, Cfg2<MT, BN>, Cfg<MT, BN>>>;\n  auto fn = [] { if constexpr (V == 3) return kernel3<MT, BN>; else if constexpr (V == 2) return kernel2<MT, BN>; else return kernel<MT, BN>; }();\n  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);\n  if (S > 8) cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(S, 1, 1);\n  cfg.blockDim = dim3(384, 1, 1);\n  cfg.dynamicSmemBytes = C::SMEM;\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeClusterDimension;\n  attr[0].val.clusterDim.x = S;\n  attr[0].val.clusterDim.y = 1;\n  attr[0].val.clusterDim.z = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = 1;\n  int n = -1;\n  if (cudaOccupancyMaxActiveClusters(&n, fn, &cfg) != cudaSuccess) return -2;\n  return n;\n}\n}  // namespace openk_lmk\n\n#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\nnamespace sglang {\nvoid openk_lmk_run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView out, int64_t S, int64_t cfg) {\n  const int M = int(x.size(0)), K = int(x.size(1)), N = int(w.size(0));\n  host::RuntimeCheck(K % 64 == 0 && int(w.size(1)) == K && S >= 1 && S <= 8, "lmk shape");\n  auto stream = host::LaunchKernel::resolve_device(x.device());\n  cudaError_t e = cudaErrorInvalidValue;\n  if (false) {}\n  else if (cfg == 0) e = openk_lmk::launch<128, 64, 1>(x.data_ptr(), w.data_ptr(), out.data_ptr(), M, N, K, int(S), stream);\n  host::RuntimeCheck(e == cudaSuccess, "lmk launch failed: ", cudaGetErrorString(e));\n}\nint64_t openk_lmk_clusters(int64_t cfg, int64_t S) {\n  int n = -1;\n  if (cfg == 0) n = openk_lmk::max_clusters<128, 64, 1>(int(S));\n  return n;\n}\nvoid openk_lmk_trace(tvm::ffi::TensorView dst) {\n#if OPENK_LMK_TRACE\n  cudaMemcpyFromSymbol(dst.data_ptr(), openk_lmk::g_trace, sizeof(openk_lmk::g_trace));\n#endif\n}\n}\n'
_LM2_SPLITS = 3


def _lm2_build():
    digest = hashlib.sha256(_LM2_SOURCE.encode()).hexdigest()[:16]
    entry = Path(tempfile.gettempdir()) / ("openk_lm2_" + digest + ".cuh")
    entry.write_text(_LM2_SOURCE)
    return load_jit("openk_lm2", digest, cuda_files=[str(entry)], cuda_wrappers=[("run", "openk_lmk_run")],
                    extra_cuda_cflags=["-O3", "-DNDEBUG"])


_lm2_previous_prepare = prepare
_lm2_previous_kernel = kernel_fn


def prepare(weights):
    state = _lm2_previous_prepare(weights)
    state["lm2_splitk"] = None
    if state["is_hopper"]:
        try:
            state["lm2_splitk"] = _lm2_build()
        except Exception as exc:  # noqa: BLE001 - fall back to the previous path
            print("large-m split-K build failed:", repr(exc)[-500:])
    return state


def kernel_fn(data, state):
    x = data["x"]
    if (data["config"]["layer"] == "qkv_gate" and x.shape[0] == 128 and state["lm2_splitk"] is not None
            and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0):
        weight = state["qkv_gate"][: data["config"]["n"]]
        if (weight.dtype == torch.bfloat16 and weight.is_contiguous() and weight.shape[0] % 64 == 0
                and weight.shape[1] == x.shape[1] and x.shape[1] % 64 == 0):
            out = torch.empty((128, weight.shape[0]), device=x.device, dtype=torch.bfloat16)
            state["lm2_splitk"].run(x, weight, out, _LM2_SPLITS, 0)
            return out
    return _lm2_previous_kernel(data, state)


# ---------------------------------------------------------------------------
# Small-M (1 <= m <= 32) path: one TMA-ring skinny GEMM for every layer.
# Weights are repacked once in prepare() into mma.m16n8k16 A-fragment order,
# tile-major, so each CTA streams one contiguous range with bulk copies into a
# shared-memory ring; activations arrive per stage through a 2D tensor map
# (128B swizzle, rows past m zero-filled). Warps own output rowgroups; split-K
# partials are reduced through distributed shared memory inside a cluster.
# The router runs as BF16 hi + lo fragments with FP32 accumulation.
# Behaviour for m > 32 is unchanged.
# ---------------------------------------------------------------------------

_SKINNY_SOURCE = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okc_skinny {

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
               "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void *src, uint32_t bytes, uint32_t bar, uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap *map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait_acquire() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t map_rank(uint32_t addr, int rank) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(addr), "r"(rank));
  return remote;
}
__device__ __forceinline__ void st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
               :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void mma(float *c, const uint4 &a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
template <bool F32>
__device__ __forceinline__ void store_out(void *out, size_t o, float v) {
  if constexpr (F32) reinterpret_cast<float *>(out)[o] = v;
  else reinterpret_cast<__nv_bfloat16 *>(out)[o] = __float2bfloat16_rn(v);
}

// Lossless fragment record (400 B): [256 low bytes: lane-major, 8 per lane][128 B: one 32-bit word
// of eight 4-bit codes per lane, code = sign << 3 | (hi7 - base)][16 B header: base, count, then
// count (position, high byte) pairs for values whose hi7 < base]. Rebuilds the exact BF16 pairs.
struct FragRaw { uint32_t lo0, lo1, nib, hdr; };
__device__ __forceinline__ FragRaw load_fragment(uint32_t rec, int lane) {
  FragRaw f;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(f.lo0), "=r"(f.lo1) : "r"(rec + lane * 8));
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(f.nib) : "r"(rec + 256 + lane * 4));
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(f.hdr) : "r"(rec + 384));
  return f;
}
__device__ __forceinline__ uint4 build_fragment(const FragRaw &f, uint32_t rec, int lane) {
  const uint32_t base4 = (f.hdr & 0xFFu) * 0x01010101u;
  const uint32_t ev = f.nib & 0x0F0F0F0Fu, od = (f.nib >> 4) & 0x0F0F0F0Fu;
  // byte = s << 3 | d  ->  s << 7 | (base + d): adding 15 * (s << 3) = 0x78 * s turns bit 3 into bit 7
  // (no byte carries since base + d <= 127).
  const uint32_t he = (ev & 0x08080808u) * 15u + (ev + base4);
  const uint32_t ho = (od & 0x08080808u) * 15u + (od + base4);
  const uint32_t h01 = __byte_perm(he, ho, 0x5140), h23 = __byte_perm(he, ho, 0x7362);
  uint4 a;
  a.x = __byte_perm(f.lo0, h01, 0x5140);
  a.y = __byte_perm(f.lo0, h01, 0x7362);
  a.z = __byte_perm(f.lo1, h23, 0x5140);
  a.w = __byte_perm(f.lo1, h23, 0x7362);
  const uint32_t count = (f.hdr >> 8) & 0xFFu;
  if (count != 0) {  // rare and warp-uniform: patch high bytes below the fragment base
    uint32_t w[4];
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(rec + 384));
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
      if (i < int(count)) {
        const int b = 2 + 2 * i;
        const uint32_t pos = (w[b / 4] >> (8 * (b % 4))) & 0xFFu;
        const uint32_t hb = (w[(b + 1) / 4] >> (8 * ((b + 1) % 4))) & 0xFFu;
        if (int(pos >> 3) == lane) {
          const int e = pos & 7, sh = (e & 1) ? 24 : 8;
          const uint32_t keep = ~(0xFFu << sh), put = hb << sh;
          if ((e >> 1) == 0) a.x = (a.x & keep) | put;
          if ((e >> 1) == 1) a.y = (a.y & keep) | put;
          if ((e >> 1) == 2) a.z = (a.z & keep) | put;
          if ((e >> 1) == 3) a.w = (a.w & keep) | put;
        }
      }
    }
  }
  return a;
}
// One m16n8 accumulator fragment: rows r0 / r0 + 8, tokens tq / tq + 1.
template <bool F32>
__device__ __forceinline__ void store_frag(void *out, const float *v, int r0, int tq, int m, int n_out) {
  if (tq < m) {
    store_out<F32>(out, static_cast<size_t>(tq) * n_out + r0, v[0]);
    store_out<F32>(out, static_cast<size_t>(tq) * n_out + r0 + 8, v[2]);
  }
  if (tq + 1 < m) {
    store_out<F32>(out, static_cast<size_t>(tq + 1) * n_out + r0, v[1]);
    store_out<F32>(out, static_cast<size_t>(tq + 1) * n_out + r0 + 8, v[3]);
  }
}

// RG rowgroups (16 weight rows) per CTA, MT token tile, BK stage width, R ring stages,
// WK x WG consumer warps (along K16 slices x along rowgroups), DUAL = BF16 hi + lo weights
// with FP32 output, OCC CTAs per SM, S = K splits = cluster size.
template <int RG, int MT, int BK, int R, int WK, int WG, bool DUAL, int OCC, int S, bool COMP = false>
struct Cfg {
  static constexpr int PARTS = DUAL ? 2 : 1;
  static constexpr int NT = RG * 16;
  static constexpr int K16 = BK / 16;
  static constexpr int KJ = K16 / WK;
  static constexpr int TT = MT / 8;
  static constexpr int RGW = RG / WG;
  static constexpr int FRAGS = RGW * TT;
  static constexpr int REC = COMP ? 400 : 512;
  static constexpr int W_REAL = (BK / 16) * RG * PARTS * REC;
  static constexpr int W_BYTES = (W_REAL + 1023) / 1024 * 1024;
  static constexpr int XBOX = MT * 128;
  static constexpr int X_BYTES = XBOX * (BK / 64);
  static constexpr int STAGE = W_BYTES + X_BYTES;
  static constexpr int RING = STAGE * R;
  static constexpr int INTRA = (WK - 1) * WG * FRAGS * 512;
  static constexpr int OWN_MAX = (RG + S - 1) / S;
  static constexpr int PEER = S > 1 ? S * OWN_MAX * TT * 512 : 0;
  static constexpr int BAR_OFF = RING + INTRA + PEER;
  static constexpr int SMEM = BAR_OFF + (2 * R + 1) * 8 + 1024;
  static constexpr int CONSUMERS = WK * WG;
  static constexpr int THREADS = (CONSUMERS + 1) * 32;
  static constexpr int CHAINS = KJ * PARTS;
  // Independent accumulator sets so consecutive MMAs of a stage do not form one dependency chain.
  static constexpr int NACC_WANT = (8 + FRAGS - 1) / FRAGS;
  static constexpr int NACC = NACC_WANT >= CHAINS ? CHAINS : NACC_WANT >= 4 ? 4 : NACC_WANT >= 2 ? 2 : 1;
  static_assert(RG % WG == 0 && K16 % WK == 0 && BK % 64 == 0, "tiling");
  static_assert(MT == 8 || MT == 16 || MT == 32, "token tile");
  static_assert(STAGE % 1024 == 0, "128B-swizzled boxes need 1024B alignment");
  static_assert(S == 1 || S == 2 || S == 4 || S == 8, "portable cluster");
  static_assert(!COMP || !DUAL, "compressed weights are BF16 only");
};

template <int RG, int MT, int BK, int R, int WK, int WG, bool DUAL, int OCC, int S, bool COMP = false>
__global__ void __launch_bounds__(Cfg<RG, MT, BK, R, WK, WG, DUAL, OCC, S, COMP>::THREADS, OCC)
skinny_kernel(const __grid_constant__ CUtensorMap xmap, const char *__restrict__ packed,
              void *__restrict__ out, int m, int K, int kc, int n_out) {
  using C = Cfg<RG, MT, BK, R, WK, WG, DUAL, OCC, S, COMP>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char *smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t full0 = sbase + C::BAR_OFF, empty0 = full0 + R * 8, recvbar = empty0 + R * 8;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int cta = blockIdx.x, tile = cta / S, split = cta % S;
  const int stages = kc / BK;
  if (threadIdx.x == 0) {
    for (int s = 0; s < R; ++s) { mbar_init(full0 + s * 8, 1); mbar_init(empty0 + s * 8, C::CONSUMERS); }
    mbar_init(recvbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // Peers may push partials into this CTA only after its barriers exist.
  if constexpr (S > 1) cluster_arrive_relaxed();

  float acc[C::RGW][C::TT][4];
  const int wk = warp % WK, wg = warp / WK;
  if (warp == C::CONSUMERS) {
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
      uint64_t policy;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
      const char *wsrc = packed + (static_cast<size_t>(tile) * (K / 16) + static_cast<size_t>(split) * (kc / 16))
                                      * (RG * C::PARTS * C::REC);
      for (int i = 0; i < stages; ++i) {
        const int slot = i % R;
        if (i >= R) mbar_wait(empty0 + slot * 8, ((i / R) - 1) & 1);
        const uint32_t bar = full0 + slot * 8, dst = sbase + slot * C::STAGE;
        mbar_expect_tx(bar, C::W_REAL + C::X_BYTES);
        const char *src = wsrc + static_cast<size_t>(i) * C::W_REAL;
        #pragma unroll
        for (int c = 0; c < C::W_REAL; c += 16384)
          bulk_g2s(dst + c, src + c, (C::W_REAL - c) < 16384 ? (C::W_REAL - c) : 16384, bar, policy);
        #pragma unroll
        for (int b = 0; b < BK / 64; ++b)
          tma_2d(dst + C::W_BYTES + b * C::XBOX, &xmap, split * kc + i * BK + b * 64, 0, bar);
      }
    }
  } else {
    float accs[C::NACC][C::RGW][C::TT][4];
    #pragma unroll
    for (int q = 0; q < C::NACC; ++q)
      #pragma unroll
      for (int g = 0; g < C::RGW; ++g)
        #pragma unroll
        for (int t = 0; t < C::TT; ++t)
          #pragma unroll
          for (int e = 0; e < 4; ++e) accs[q][g][t][e] = 0.f;
    const int xrow = MT == 8 ? (lane & 7) : (lane & 7) + ((lane >> 4) << 3);
    const int xcol = ((lane >> 3) & 1) * 8;
    #pragma unroll 1
    for (int i = 0; i < stages; ++i) {
      const int slot = i % R;
      mbar_wait(full0 + slot * 8, (i / R) & 1);
      const uint32_t wst = sbase + slot * C::STAGE, xst = wst + C::W_BYTES;
      // Issue every shared-memory load of the stage before the first MMA so
      // their latencies overlap (the asm statements keep program order).
      uint32_t b[C::KJ][C::TT][2];
      uint4 a[C::KJ][C::RGW][C::PARTS];
      FragRaw fr[COMP ? C::KJ : 1][COMP ? C::RGW : 1][COMP ? C::PARTS : 1];
      #pragma unroll
      for (int jj = 0; jj < C::KJ; ++jj) {
        const int kk = (wk + jj * WK) * 16 + xcol;
        const int box = kk / 64, chunk = (kk % 64) / 8;
        #pragma unroll
        for (int t16 = 0; t16 < (MT == 8 ? 1 : MT / 16); ++t16) {
          const int tok = t16 * 16 + xrow;
          // 128B swizzle: the 16B chunk index is XOR-ed with the row within each 1024B block.
          const uint32_t addr = xst + box * C::XBOX + tok * 128 + ((chunk ^ (tok & 7)) << 4);
          if constexpr (MT == 8) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b[jj][0][0]), "=r"(b[jj][0][1]) : "r"(addr));
          } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[jj][2 * t16][0]), "=r"(b[jj][2 * t16][1]),
                           "=r"(b[jj][2 * t16 + 1][0]), "=r"(b[jj][2 * t16 + 1][1])
                         : "r"(addr));
          }
        }
      }
      #pragma unroll
      for (int jj = 0; jj < C::KJ; ++jj) {
        const int j = wk + jj * WK;
        #pragma unroll
        for (int g = 0; g < C::RGW; ++g)
          #pragma unroll
          for (int p = 0; p < C::PARTS; ++p) {
            const uint32_t rec = wst + ((j * RG + wg * C::RGW + g) * C::PARTS + p) * C::REC;
            if constexpr (COMP) {
              fr[jj][g][p] = load_fragment(rec, lane);
            } else {
              asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                           : "=r"(a[jj][g][p].x), "=r"(a[jj][g][p].y), "=r"(a[jj][g][p].z), "=r"(a[jj][g][p].w)
                           : "r"(rec + lane * 16));
            }
          }
      }
      if constexpr (COMP) {
        #pragma unroll
        for (int jj = 0; jj < C::KJ; ++jj)
          #pragma unroll
          for (int g = 0; g < C::RGW; ++g)
            #pragma unroll
            for (int p = 0; p < C::PARTS; ++p)
              a[jj][g][p] = build_fragment(fr[jj][g][p], wst + (((wk + jj * WK) * RG + wg * C::RGW + g) * C::PARTS + p) * C::REC, lane);
      }
      #pragma unroll
      for (int jj = 0; jj < C::KJ; ++jj)
        #pragma unroll
        for (int g = 0; g < C::RGW; ++g)
          #pragma unroll
          for (int p = 0; p < C::PARTS; ++p)
            #pragma unroll
            for (int t = 0; t < C::TT; ++t)
              mma(accs[(jj * C::PARTS + p) % C::NACC][g][t], a[jj][g][p], b[jj][t][0], b[jj][t][1]);
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + slot * 8);
    }
    #pragma unroll
    for (int g = 0; g < C::RGW; ++g)
      #pragma unroll
      for (int t = 0; t < C::TT; ++t)
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          float v = accs[0][g][t][e];
          #pragma unroll
          for (int q = 1; q < C::NACC; ++q) v += accs[q][g][t][e];
          acc[g][t][e] = v;
        }
  }
  const bool owner = warp < C::CONSUMERS && wk == 0;
  // Fragment-linear exchange buffers: one float4 per lane per fragment, conflict-free.
  float4 *intra = reinterpret_cast<float4 *>(smem + C::RING);
  float4 *peer = reinterpret_cast<float4 *>(smem + C::RING + C::INTRA);
  if constexpr (WK > 1) {
    if (warp < C::CONSUMERS && wk > 0) {
      #pragma unroll
      for (int g = 0; g < C::RGW; ++g)
        #pragma unroll
        for (int t = 0; t < C::TT; ++t)
          intra[(((wk - 1) * WG + wg) * C::FRAGS + g * C::TT + t) * 32 + lane] =
              make_float4(acc[g][t][0], acc[g][t][1], acc[g][t][2], acc[g][t][3]);
    }
    __syncthreads();
    if (owner) {
      #pragma unroll
      for (int w = 1; w < WK; ++w)
        #pragma unroll
        for (int g = 0; g < C::RGW; ++g)
          #pragma unroll
          for (int t = 0; t < C::TT; ++t) {
            const float4 v = intra[(((w - 1) * WG + wg) * C::FRAGS + g * C::TT + t) * 32 + lane];
            acc[g][t][0] += v.x; acc[g][t][1] += v.y; acc[g][t][2] += v.z; acc[g][t][3] += v.w;
          }
    }
  }
  if constexpr (S == 1) {
    if (owner) {
      #pragma unroll
      for (int g = 0; g < C::RGW; ++g)
        #pragma unroll
        for (int t = 0; t < C::TT; ++t)
          store_frag<DUAL>(out, acc[g][t], tile * C::NT + (wg * C::RGW + g) * 16 + lane / 4,
                           t * 8 + 2 * (lane % 4), m, n_out);
    }
  } else {
    // Rowgroup rg of the tile is finished by cluster rank rg % S; the other ranks push
    // their partial fragments into its shared memory and signal its receive barrier.
    cluster_wait_acquire();
    if (owner) {
      #pragma unroll
      for (int g = 0; g < C::RGW; ++g) {
        const int rg = wg * C::RGW + g, dest = rg % S;
        if (dest == split) continue;
        const uint32_t rbar = map_rank(recvbar, dest);
        #pragma unroll
        for (int t = 0; t < C::TT; ++t)
          st_async4(map_rank(smem_u32(&peer[((split * C::OWN_MAX + rg / S) * C::TT + t) * 32 + lane]), dest),
                    make_float4(acc[g][t][0], acc[g][t][1], acc[g][t][2], acc[g][t][3]), rbar);
      }
    }
    if (threadIdx.x == 0) mbar_expect_tx(recvbar, (RG - split + S - 1) / S * C::TT * 512 * (S - 1));
    if (owner) {
      bool waited = false;
      #pragma unroll
      for (int g = 0; g < C::RGW; ++g) {
        const int rg = wg * C::RGW + g;
        if (rg % S != split) continue;
        if (!waited) {
          mbar_wait(recvbar, 0);
          waited = true;
        }
        #pragma unroll
        for (int t = 0; t < C::TT; ++t) {
          float v[4] = {acc[g][t][0], acc[g][t][1], acc[g][t][2], acc[g][t][3]};
          #pragma unroll
          for (int p = 0; p < S; ++p) {
            if (p == split) continue;
            const float4 q = peer[((p * C::OWN_MAX + rg / S) * C::TT + t) * 32 + lane];
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
          }
          store_frag<DUAL>(out, v, tile * C::NT + rg * 16 + lane / 4, t * 8 + 2 * (lane % 4), m, n_out);
        }
      }
    }
  }
}
}  // namespace okc_skinny

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
namespace sglang {
typedef CUresult (*okc_encode_tiled_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *,
                                       const cuuint64_t *, const cuuint32_t *, const cuuint32_t *,
                                       CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
                                       CUtensorMapFloatOOBfill);
inline okc_encode_tiled_t okc_encode_tiled() {
  static okc_encode_tiled_t fn = nullptr;
  if (fn == nullptr) {
    void *p = nullptr;
    cudaDriverEntryPointQueryResult q;
    host::RuntimeDeviceCheck(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    host::RuntimeCheck(p != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<okc_encode_tiled_t>(p);
  }
  return fn;
}
template <int RG, int MT, int BK, int R, int WK, int WG, bool DUAL, int OCC, int S, bool COMP = false>
void skinny_launch(tvm::ffi::TensorView x, tvm::ffi::TensorView packed, tvm::ffi::TensorView out,
                   int m, int K, int kc, int n_out, int tiles) {
  using C = okc_skinny::Cfg<RG, MT, BK, R, WK, WG, DUAL, OCC, S, COMP>;
  auto function = okc_skinny::skinny_kernel<RG, MT, BK, R, WK, WG, DUAL, OCC, S, COMP>;
  // Activation rows past m fall outside the map and arrive as zeros.
  CUtensorMap xmap;
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(m)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(K) * 2};
  const cuuint32_t box[2] = {64, MT};
  const cuuint32_t estrides[2] = {1, 1};
  const CUresult status = okc_encode_tiled()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides,
      box, estrides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(status == CUDA_SUCCESS, "tensor map encode failed: ", int(status));
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(function, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(tiles * S);
  config.blockDim = dim3(C::THREADS);
  config.dynamicSmemBytes = C::SMEM;
  config.stream = host::LaunchKernel::resolve_device(x.device());
  cudaLaunchAttribute attr = {};
  if (S > 1) {
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = S;
    attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
  }
  host::RuntimeDeviceCheck(cudaLaunchKernelEx(&config, function, xmap,
      static_cast<const char *>(packed.data_ptr()), out.data_ptr(), m, K, kc, n_out));
  host::RuntimeDeviceCheck(cudaGetLastError());
}
void okc_skinny_run(tvm::ffi::TensorView x, tvm::ffi::TensorView packed, tvm::ffi::TensorView out,
                    int64_t variant, int64_t m, int64_t K, int64_t kc, int64_t n_out, int64_t tiles) {
  switch (variant) {
@@DISPATCH@@
    default: host::RuntimeCheck(false, "unknown skinny variant");
  }
}
}  // namespace sglang
'''


def _skinny_smem(rg, mt, bk, ring, wk, wg, dual, splits, comp=False):
    """Mirror of Cfg::SMEM in the CUDA source."""
    w_real = (bk // 16) * rg * (2 if dual else 1) * (400 if comp else 512)
    stage = (w_real + 1023) // 1024 * 1024 + mt * 128 * (bk // 64)
    intra = (wk - 1) * wg * (rg // wg) * (mt // 8) * 512
    peer = splits * ((rg + splits - 1) // splits) * (mt // 8) * 512 if splits > 1 else 0
    return stage * ring + intra + peer + (2 * ring + 1) * 8 + 1024


# Per-layer, per-bucket plans (bucket 1 is m == 1, otherwise the token tile 8/16/32):
# rowgroups (16 weight rows) per CTA, K splits (cluster size), stage K width, warps along
# K16 slices and along rowgroups, CTAs per SM. Grids are N / (16 rg) * splits CTAs.
# Shapes without a plan keep the selected kernels; plans exist only where the skinny
# kernel measured faster (results/claude-root/projection-small-m/report.md).
_P = dict
_ROUTER = _P(rg=1, splits=8, bk=128, wk=4, wg=1, occ=2)
# Lossless compressed weights (comp=True) where they measured faster: pooler at every small
# token tile and the full unpooler at 16 / 32 tokens (results: bench/claude/sweeps/lossless*.json).
_PC = _P(rg=2, splits=1, bk=256, wk=8, wg=2, comp=True)
_UC = _P(rg=4, splits=1, bk=256, wk=8, wg=2, comp=True)
_SKINNY_PLANS = {
    'pooler': {1: _P(_PC, occ=2), 8: _P(_PC, occ=2), 16: _PC, 32: _PC},
    'unpooler': {16: _UC, 32: _UC},
    'router': {1: _ROUTER, 8: _ROUTER, 16: _ROUTER, 32: _P(_ROUTER, wk=8)},
}
_SKINNY_SHAPES = {
    'qkv_gate': (2304, 8192), 'o': (8192, 1024), 'pooler': (4096, 8192),
    'unpooler': (8192, 4096), 'unpooler_slice': (1024, 4096), 'router': (256, 8192),
}


def _skinny_token_tile(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32


def _skinny_bucket(m):
    return 1 if m == 1 else _skinny_token_tile(m)


def _skinny_variant(plan, k, mt, dual):
    """Template arguments (RG, MT, BK, R, WK, WG, DUAL, OCC, S); the ring is as deep as fits."""
    stages = k // plan['splits'] // plan['bk']
    limit = 233472 // plan.get('occ', 1) - 2048
    args = (plan['rg'], mt, plan['bk'])
    comp = bool(plan.get('comp', False)) and not dual
    tail = (plan['wk'], plan['wg'], dual, plan['splits'], comp)
    ring = 1
    while ring < stages and _skinny_smem(*args, ring + 1, *tail) <= limit:
        ring += 1
    ring = min(ring, plan.get('ring', ring))
    if _skinny_smem(*args, ring, *tail) > limit:
        raise ValueError(f'skinny plan does not fit shared memory: {plan}')
    return (*args, ring, plan['wk'], plan['wg'], bool(dual), plan.get('occ', 1), plan['splits'], comp)


def _skinny_variants(plans):
    variants = []
    for key, by_bucket in plans.items():
        for bucket, plan in by_bucket.items():
            v = _skinny_variant(plan, _SKINNY_SHAPES[key][1], _skinny_token_tile(bucket), key == 'router')
            if v not in variants:
                variants.append(v)
    return variants


def _skinny_build(variants):
    lines = []
    for index, (rg, mt, bk, ring, wk, wg, dual, occ, splits, comp) in enumerate(variants):
        args = (f'{rg},{mt},{bk},{ring},{wk},{wg},{"true" if dual else "false"},{occ},{splits},'
                f'{"true" if comp else "false"}')
        lines.append(f'    case {index}: skinny_launch<{args}>(x, packed, out, '
                     'int(m), int(K), int(kc), int(n_out), int(tiles)); break;')
    source = _SKINNY_SOURCE.replace('@@DISPATCH@@', '\n'.join(lines))
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    entry = Path(tempfile.gettempdir()) / ('openk_skinny_' + digest + '.cuh')
    entry.write_text(source)
    return load_jit('openk_skinny', digest, cuda_files=[str(entry)],
                    cuda_wrappers=[('run', 'okc_skinny_run')],
                    extra_cuda_cflags=['-O3', '-ftz=false'])


def _skinny_fragment_index(device):
    lane = torch.arange(32, device=device).repeat_interleave(8)
    e = torch.arange(8, device=device).repeat(32)
    row = lane // 4 + 8 * ((e >> 1) & 1)
    col = 2 * (lane % 4) + (e & 1) + 8 * (e >> 2)
    return row * 16 + col


def _skinny_pack(parts, rg):
    """[N, K] BF16 tensors -> tile-major [tile][k16][rowgroup][part][lane][8] fragments."""
    n, k = parts[0].shape
    nt = rg * 16
    index = _skinny_fragment_index(parts[0].device)
    packed = []
    for weight in parts:
        w = weight.reshape(n // nt, rg, 16, k // 16, 16).permute(0, 3, 1, 2, 4).reshape(n // nt, k // 16, rg, 256)
        packed.append(w[..., index])
    return torch.stack(packed, dim=3).contiguous()


def _lossless_encode(packed):
    """Fragment-order BF16 [..., 32, 8] -> uint8 [..., 400] records, or None if a fragment has more
    than 7 values below its base (the caller then keeps the uncompressed layout)."""
    lead = packed.shape[:-1] if packed.shape[-1] == 256 else packed.shape[:-2]
    u = packed.reshape(-1, 256).view(torch.int16).to(torch.int32) & 0xFFFF
    f = u.shape[0]
    hi, lo = u >> 8, u & 0xFF
    h7 = hi & 0x7F
    base = (h7.amax(dim=1) - 7).clamp(min=0)
    d = h7 - base[:, None]
    exc = d < 0
    if f == 0 or int(exc.sum(dim=1).max()) > 7:
        return None
    code = ((hi >> 7) << 3) | d.clamp(min=0)
    shifts = (torch.arange(8, device=u.device, dtype=torch.int64) * 4)
    nib = (code.view(f, 32, 8).to(torch.int64) << shifts).sum(dim=2)          # [f, 32] < 2^32
    nib_bytes = torch.stack([(nib >> (8 * b)) & 0xFF for b in range(4)], dim=2).reshape(f, 128)
    header = torch.zeros((f, 16), dtype=torch.int64, device=u.device)
    header[:, 0] = base
    header[:, 1] = exc.sum(dim=1)
    rows, cols = exc.nonzero(as_tuple=True)
    if rows.numel():
        rank = (exc.to(torch.int64).cumsum(dim=1) - 1)[rows, cols]
        header[rows, 2 + 2 * rank] = cols
        header[rows, 3 + 2 * rank] = hi[rows, cols].to(torch.int64)
    rec = torch.cat([lo.to(torch.int64), nib_bytes, header], dim=1).to(torch.uint8)
    return rec.reshape(*lead, 400)


def _lossless_decode(rec):
    """Reference decoder (exact inverse of _lossless_encode) used to verify the round trip."""
    lead = rec.shape[:-1]
    r = rec.reshape(-1, 400).to(torch.int64)
    f = r.shape[0]
    lo = r[:, :256]
    nb = r[:, 256:384].view(f, 32, 4)
    nib = nb[..., 0] | (nb[..., 1] << 8) | (nb[..., 2] << 16) | (nb[..., 3] << 24)
    shifts = torch.arange(8, device=r.device, dtype=torch.int64) * 4
    code = ((nib[..., None] >> shifts) & 0xF).reshape(f, 256)
    base = r[:, 384:385]
    hi = ((code >> 3) << 7) | (base + (code & 7))
    count = r[:, 385]
    for i in range(7):
        sel = count > i
        if bool(sel.any()):
            rows = sel.nonzero(as_tuple=True)[0]
            hi[rows, r[rows, 386 + 2 * i].long()] = r[rows, 387 + 2 * i]
    u = (hi << 8) | lo
    u = torch.where(u >= 32768, u - 65536, u).to(torch.int16)
    return u.view(torch.bfloat16).reshape(*lead, 32, 8)


def _lossless_pack(parts, rg):
    """Compressed records, verified bit-for-bit against the uncompressed fragments, or None."""
    raw = _skinny_pack(parts, rg)
    rec = _lossless_encode(raw)
    if rec is None:
        return None
    back = _lossless_decode(rec)
    if not torch.equal(back.reshape(-1).view(torch.int16), raw.reshape(-1).view(torch.int16)):
        return None
    return rec.contiguous()


_skinny_previous_prepare = prepare
_skinny_previous_kernel = kernel_fn


def _skinny_prepare_state(state, weights, plans):
    state['skinny'] = None
    if not state['is_hopper']:
        return state
    for key, (n, k) in _SKINNY_SHAPES.items():
        layer = 'unpooler' if key == 'unpooler_slice' else key
        if tuple(weights[layer].shape) != ((8192, 4096) if key == 'unpooler_slice' else (n, k)):
            return state
    plans = {key: {bucket: dict(plan) for bucket, plan in by_bucket.items()} for key, by_bucket in plans.items()}
    packed = {}
    for key, by_bucket in plans.items():
        if key == 'router':
            continue
        n, k = _SKINNY_SHAPES[key]
        layer = 'unpooler' if key == 'unpooler_slice' else key
        for rg in sorted({plan['rg'] for plan in by_bucket.values() if plan.get('comp')}):
            rec = _lossless_pack([weights[layer][:n].contiguous()], rg)
            if rec is None:
                # Not representable (or the round trip failed): drop those plans so the
                # previously selected kernels serve the shape unchanged.
                for bucket in [b for b, p in by_bucket.items() if p['rg'] == rg and p.get('comp')]:
                    del by_bucket[bucket]
            else:
                packed[key, rg, True] = rec
    variants = _skinny_variants(plans)
    for key, by_bucket in plans.items():
        n, k = _SKINNY_SHAPES[key]
        if key == 'router':
            parts = [state['router_hi_t'].T.contiguous(), state['router_lo_t'].T.contiguous()]
        else:
            layer = 'unpooler' if key == 'unpooler_slice' else key
            parts = [weights[layer][:n].contiguous()]
        for rg in sorted({plan['rg'] for plan in by_bucket.values() if not plan.get('comp')}):
            packed[key, rg, False] = _skinny_pack(parts, rg)
    # (key, bucket) -> (variant index, packed weights, rowgroups per CTA, K splits)
    launches = {(key, bucket): (variants.index(_skinny_variant(plan, _SKINNY_SHAPES[key][1],
                                                               _skinny_token_tile(bucket), key == 'router')),
                                packed[key, plan['rg'], bool(plan.get('comp')) and key != 'router'],
                                plan['rg'], plan['splits'])
                for key, by_bucket in plans.items() for bucket, plan in by_bucket.items()}
    state['skinny'] = dict(module=_skinny_build(variants), launches=launches)
    return state


def prepare(weights):
    state = _skinny_previous_prepare(weights)
    return _skinny_prepare_state(state, weights, _SKINNY_PLANS)


def _skinny_run(x, skinny, launch, key, n_out):
    m, k = x.shape
    variant, packed, rg, splits = launch
    out = torch.empty((m, n_out), device=x.device, dtype=torch.float32 if key == 'router' else torch.bfloat16)
    skinny['module'].run(x, packed, out, variant, m, k, k // splits, n_out, n_out // (16 * rg))
    return out


def kernel_fn(data, state):
    x, config = data['x'], data['config']
    skinny = state.get('skinny')
    m = x.shape[0]
    if skinny is not None and 1 <= m <= 32 and x.dtype == torch.bfloat16 and x.is_contiguous():
        layer = config['layer']
        key = 'unpooler_slice' if layer == 'unpooler' and config['n'] == 1024 else layer
        launch = skinny['launches'].get((key, _skinny_bucket(m)))
        if launch is not None and x.shape[1] == _SKINNY_SHAPES[key][1] and config['n'] == _SKINNY_SHAPES[key][0]:
            return _skinny_run(x, skinny, launch, key, config['n'])
    return _skinny_previous_kernel(data, state)
