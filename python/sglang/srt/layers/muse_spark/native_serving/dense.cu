// Adapted from the selected Muse BF16 projection sm_kernel; no weight packing.

#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>

using bf16 = __nv_bfloat16;

// bf16 is the top half of an fp32, so widening a packed pair only moves bits.
__device__ __forceinline__ float sm_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float sm_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

__device__ __forceinline__ void sm_widen(uint4 v, float (&f)[8]) {
    f[0] = sm_lo(v.x); f[1] = sm_hi(v.x); f[2] = sm_lo(v.y); f[3] = sm_hi(v.y);
    f[4] = sm_lo(v.z); f[5] = sm_hi(v.z); f[6] = sm_lo(v.w); f[7] = sm_hi(v.w);
}

// XM: where x lives while W streams. 0: global memory, cached by L1. 1: shared memory, copied there first.
// Reads the E elements of x from index idx, E being what one 16-byte load of W holds.
template <int XM>
__device__ __forceinline__ void sm_load_x(const bf16* gx, const uint4* sx, int idx, float (&f)[8]) {
    sm_widen(XM == 0 ? __ldg(reinterpret_cast<const uint4*>(gx + idx)) : sx[idx >> 3], f);
}
// The first dependent load follows one PDL wait after independent W loads.
// Every X load is volatile inline PTX with ordinary L1 caching; inspect SASS
// to confirm no X load moves before the wait in the selected specialization.
__device__ __forceinline__ void sm_load_x_pdl(const bf16* gx, int idx, float (&f)[8]) {
    uint4 v;
    asm volatile("ld.global.ca.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(gx + idx) : "memory");
    sm_widen(v, f);
}
__device__ __forceinline__ void sm_store(bf16* p, float v) { *p = __float2bfloat16(v); }

template <class WT> struct sm_out { using type = bf16; };

extern __shared__ uint4 sm_smem[];

// R rows of W per warp, U 16-byte loads per lane per row, NW warps per block, K split in KP parts across warps,
// XM as above, G rows of x loaded at once so their FMAs interleave instead of waiting on each other.
template <class WT, int M, int R, int U, int NW, int KP, int XM, int G, bool O_PDL = false>
__global__ void __launch_bounds__(NW * 32)
sm_kernel(const bf16* __restrict__ x, const WT* __restrict__ w, typename sm_out<WT>::type* __restrict__ out, int n, int K) {
    static_assert(!O_PDL || (M == 1 && R == 2 && U == 2 && NW == 32 && KP == 1 && XM == 0));
    constexpr int E = 16 / sizeof(WT);  // elements of W in one 16-byte load
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = warp / KP, part = warp % KP;
    const int r0 = (blockIdx.x * (NW / KP) + group) * R;

    if constexpr (XM != 0) {
        const int chunks = M * K / 8;
        for (int c = threadIdx.x; c < chunks; c += NW * 32) sm_smem[c] = __ldg(reinterpret_cast<const uint4*>(x) + c);
        __syncthreads();
    }
    if (r0 >= n) return;

    // A short last warp reads its last valid row again and doesn't store it: no branch in the loop.
    const WT* wp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wp[r] = w + size_t(r0 + (r0 + r < n ? r : n - 1 - r0)) * K;

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < M; ++i) acc[r][i] = 0.0f;

    const int iters = K / KP / (32 * E * U);
    int k = part * (K / KP) + lane * E * U;
    // Not unrolled, with a fixed trip count: instruction fetch is cold too, so the kernel is kept small.
#pragma unroll 1
    for (int it = 0; it < iters; ++it, k += 32 * E * U) {
        uint4 wv[R][U];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int u = 0; u < U; ++u) wv[r][u] = __ldcs(reinterpret_cast<const uint4*>(wp[r] + k + u * E));
        // PDL secondary may preload W; all input X reads remain after this
        // single acquire, including those in later K iterations.
        if constexpr (O_PDL)
            if (it == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float wf[R][E];
#pragma unroll
            for (int r = 0; r < R; ++r) sm_widen(wv[r][u], wf[r]);
#pragma unroll
            for (int g = 0; g < M; g += G) {
                float xf[G][E];
#pragma unroll
                for (int i = 0; i < G; ++i)
                    if (g + i < M) {
                        if constexpr (O_PDL) sm_load_x_pdl(x, (g + i) * K + k + u * E, xf[i]);
                        else sm_load_x<XM>(x, sm_smem, (g + i) * K + k + u * E, xf[i]);
                    }
#pragma unroll
                for (int e = 0; e < E; ++e)
#pragma unroll
                    for (int r = 0; r < R; ++r)
#pragma unroll
                        for (int i = 0; i < G; ++i)
                            if (g + i < M) acc[r][g + i] = __fmaf_rn(wf[r][e], xf[i][e], acc[r][g + i]);
            }
        }
    }

    // Unrolled: a runtime shuffle offset costs about 1 us at m = 8 on the router (7.35 vs 6.10 us, H100).
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int i = 0; i < M; ++i) acc[r][i] += __shfl_down_sync(0xffffffff, acc[r][i], off);

    if constexpr (KP == 1) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (r0 + r < n)
#pragma unroll
                    for (int i = 0; i < M; ++i) sm_store(out + size_t(i) * n + r0 + r, acc[r][i]);
        }
    } else {
        // One lane per output sums the warps' parts of K.
        static_assert(R * M <= 32, "one lane per output in the cross-warp reduction");
        __shared__ float sacc[NW][R * M];
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int i = 0; i < M; ++i) sacc[warp][r * M + i] = acc[r][i];
        }
        __syncthreads();
        if (part == 0 && lane < R * M) {
            float sum = sacc[warp][lane];
#pragma unroll
            for (int p = 1; p < KP; ++p) sum += sacc[warp + p][lane];
            const int r = lane / M, i = lane % M;
            if (r0 + r < n) sm_store(out + size_t(i) * n + r0 + r, sum);
        }
    }
}


template<int M> void dense_launch(torch::Tensor x,torch::Tensor w,torch::Tensor out) {
  int n=w.size(0),k=w.size(1);auto stream=c10::cuda::getCurrentCUDAStream();
  auto xp=(const bf16*)x.data_ptr();auto wp=(const bf16*)w.data_ptr();auto yp=(bf16*)out.data_ptr();
  if(k==1024 && n==8192) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3((n+63)/64);
    config.blockDim = dim3(1024);
    config.stream = stream;
    cudaLaunchAttribute attr = {};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
    auto e = cudaLaunchKernelEx(&config, sm_kernel<bf16,M,2,2,32,1,0,1,true>, xp, wp, yp, n, k);
    TORCH_CHECK(e == cudaSuccess, "dense O PDL launch failed: ", cudaGetErrorString(e));
  } else if(k==1024) sm_kernel<bf16,M,2,2,32,1,0,1><<<(n+63)/64,1024,0,stream>>>(xp,wp,yp,n,k);
  else if(n==2304) sm_kernel<bf16,M,1,2,16,2,0,1><<<(n+7)/8,512,0,stream>>>(xp,wp,yp,n,k);
  else sm_kernel<bf16,M,1,2,16,4,0,1><<<(n+3)/4,512,0,stream>>>(xp,wp,yp,n,k);
}
void dense(torch::Tensor x,torch::Tensor w,torch::Tensor out) {
  switch(x.size(0)) {
    case 1:dense_launch<1>(x,w,out);break;
    default:TORCH_CHECK(false,"Unsupported dense token count");
  }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("dense",&dense);}
