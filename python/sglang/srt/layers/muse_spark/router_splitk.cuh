// Muse gate [M,8192] @ [256,8192]^T. Every (split, token, expert) has one owner.
// The module is compiled before capture. No atomics, zeroing, or global scratch.
constexpr int K = 8192, N = 256;

// TF32 conversion is selected by an isolated stock matmul at this exact M.
// Round-to-nearest-even is implemented in bits so it also works on SM80/89.
template<bool TiesAway>
__device__ __forceinline__ unsigned tf32(float x) {
    unsigned rounded;
#if __CUDA_ARCH__ >= 800
    if constexpr (TiesAway) {
        asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(rounded) : "f"(x));
        return rounded;
    }
#endif
#if __CUDA_ARCH__ >= 900
    asm("cvt.rn.tf32.f32 %0,%1;" : "=r"(rounded) : "f"(x));
    return rounded;
#else
    unsigned u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u)
        return u & 0x007fffffu ? 0x7fc00000u : u;
    return (u + (TiesAway ? 0x1000u : 0xfffu + ((u >> 13) & 1))) & 0xffffe000u;
#endif
}

__device__ __forceinline__ float4 load4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

// d0,d1 and d2,d3 are two adjacent tokens for experts g and g+8.
__device__ __forceinline__ void store_tile(float* part, int m, const float* d) {
    int lane = threadIdx.x % 32;
    int n = blockIdx.x * 64 + (threadIdx.x / 32) * 16 + lane / 4;
    int row = blockIdx.y * 8 + (lane % 4) * 2;
    int base = (blockIdx.z * m + row) * N + n;
    if (row < m) { part[base] = d[0]; part[base + 8] = d[2]; }
    if (row + 1 < m) { part[base + N] = d[1]; part[base + N + 8] = d[3]; }
}

#if __CUDA_ARCH__ >= 800
template<bool Away>
__device__ __forceinline__ void tf_mma(float* d, float a, float b, float c, float e,
                                       float x, float y) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(tf32<Away>(a)), "r"(tf32<Away>(b)), "r"(tf32<Away>(c)),
          "r"(tf32<Away>(e)), "r"(tf32<Away>(x)), "r"(tf32<Away>(y)));
}

template<bool Away>
__device__ void tf_partial(const float* x, const float* w, float* part, int m) {
    int lane = threadIdx.x % 32, g = lane / 4;
    int expert = blockIdx.x * 64 + (threadIdx.x / 32) * 16 + g;
    int token = blockIdx.y * 8 + g;
    int width = K / gridDim.z;
    int start = blockIdx.z * width + (lane % 4) * 4;
    float d[4] = {};
    for (int off = 0; off < width; off += 16) {
        int k = start + off;
        float4 a = load4(w + expert * K + k), b = load4(w + (expert + 8) * K + k);
        float4 v = token < m ? load4(x + token * K + k) : make_float4(0,0,0,0);
        // Permute K identically for A and B. Each quad loads contiguous float4s.
        tf_mma<Away>(d, a.x,b.x,a.y,b.y, v.x,v.y);
        tf_mma<Away>(d, a.z,b.z,a.w,b.w, v.z,v.w);
    }
    store_tile(part, m, d);
}

extern "C" __global__ void rsk_tf_even(const float* x, const float* w, float* p, int m) {
    tf_partial<false>(x,w,p,m);
}
extern "C" __global__ void rsk_tf_away(const float* x, const float* w, float* p, int m) {
    tf_partial<true>(x,w,p,m);
}

// Stock split2 already owns contiguous BF16 [K,N] high and residual matrices.
// Stage 16x16 of each per warp, transposing it directly into MMA registers.
__device__ __forceinline__ uint4 read_a(const unsigned short* tile, int lane) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(
        tile + (lane % 8 + (lane / 16) * 8) * 16 + ((lane / 8) % 2) * 8);
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"(addr) : "memory");
    return a;
}

__device__ __forceinline__ void bf_mma(float* d, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
}

extern "C" __global__ void rsk_split2(const unsigned short* x, const unsigned short* hi,
                                     const unsigned short* lo, float* part, int m) {
    __shared__ __align__(16) unsigned short panel[4][2][256];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int expert = blockIdx.x * 64 + warp * 16;
    int token = blockIdx.y * 8 + lane / 4;
    int width = K / gridDim.z;
    float h[4] = {}, l[4] = {};
    for (int off = 0; off < width; off += 16) {
        int k = blockIdx.z * width + off;
        int index = (k + lane / 2) * N + expert + (lane % 2) * 8;
        reinterpret_cast<uint4*>(panel[warp][0])[lane] =
            *reinterpret_cast<const uint4*>(hi + index);
        reinterpret_cast<uint4*>(panel[warp][1])[lane] =
            *reinterpret_cast<const uint4*>(lo + index);
        __syncwarp();
        uint4 a_hi = read_a(panel[warp][0], lane), a_lo = read_a(panel[warp][1], lane);
        __syncwarp();
        uint2 b = {};
        if (token < m) {
            const unsigned* row = reinterpret_cast<const unsigned*>(x + token*K + k);
            b = make_uint2(row[lane % 4], row[lane % 4 + 4]);
        }
        bf_mma(h,a_hi,b);
        bf_mma(l,a_lo,b);
    }
    for (int i=0; i<4; ++i) h[i] += l[i];
    store_tile(part, m, h);
}
#endif

// Full-precision cuBLAS/GEMV shapes. Each warp computes four token rows for
// one expert and reuses each 128-bit weight load across their FP32 FMAs.
extern "C" __global__ void rsk_ieee(const float* x, const float* w, float* part, int m) {
    int expert = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = blockIdx.y * 4, width = K / gridDim.z;
    float d[4] = {};
    for (int off = 0; off < width; off += 128) {
        int k = blockIdx.z * width + off + lane * 4;
        float4 a = load4(w + expert * K + k);
        #pragma unroll
        for (int r=0; r<4; ++r) if (row+r < m) {
            float4 b = load4(x + (row+r)*K + k);
            d[r] = fmaf(b.x,a.x,d[r]); d[r] = fmaf(b.y,a.y,d[r]);
            d[r] = fmaf(b.z,a.z,d[r]); d[r] = fmaf(b.w,a.w,d[r]);
        }
    }
    #pragma unroll
    for (int r=0; r<4; ++r) {
        for (int step=16; step; step/=2) d[r] += __shfl_down_sync(0xffffffff,d[r],step);
        if (!lane && row+r < m) part[(blockIdx.z*m + row+r)*N + expert] = d[r];
    }
}

extern "C" __global__ void rsk_reduce(const float* part, float* out, int m, int splits) {
    __shared__ float sums[8][32];
    int lane = threadIdx.x % 32, stripe = threadIdx.x / 32;
    int i = blockIdx.y * N + blockIdx.x * 32 + lane;
    float acc = 0;
    for (int s=stripe; s<splits; s+=8) acc += part[s*m*N + i];
    sums[stripe][lane] = acc;
    __syncthreads();
    if (!stripe) {
        #pragma unroll
        for (int s=1; s<8; ++s) acc += sums[s][lane];
        out[i] = acc;
    }
}
