// Register-decoded resident Marlin FP4, eight routed rows per tensor-core tile.
// No toolkit headers: compiled by NVRTC for SM90a (SM89 only for test kits).
using u16 = unsigned short;
using u32 = unsigned;
using i64 = long long;
using u64 = unsigned long long;
struct alignas(128) Stage {
    u32 w[4][2][128];
    u16 x[8][64];
};
struct alignas(128) Storage {
    Stage ring[2];
    int ends[257];
    int slots[8];
    alignas(8) u64 ready[2];
};
__device__ float expand(u16 a) { return __uint_as_float(u32(a) << 16); }
__device__ u16 round_bf16(float a) {
    u16 b;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(b) : "f"(a));
    return b;
}
__device__ float scale_value(unsigned b) {
    u16 h = ((b >> 3) << 10) | ((b & 7) << 7);
    float f;
    asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(h));
    return f * (1.f / 128.f);
}
__device__ u32 mul_bf16x2(u32 value, u16 scale) {
#if __CUDA_ARCH__ >= 900
    u32 out, packed_scale = u32(scale) | (u32(scale) << 16);
    asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(out) : "r"(value), "r"(packed_scale));
    return out;
#else
    // Ada test path: identical rounding, since both factors are exactly BF16.
    float s = expand(scale);
    return u32(round_bf16(expand(u16(value)) * s)) |
           (u32(round_bf16(expand(u16(value >> 16)) * s)) << 16);
#endif
}
__device__ int scale_index(int n) {
    int p = (n & ~63) + (n & 7) * 8 + ((n >> 3) & 7);
    return (p & ~3) + (p & 1) * 2 + ((p >> 1) & 1);
}
__device__ void copy16(void* dst, const void* src, int valid = 16) {
    unsigned addr = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0],[%1],16,%2;" ::
                 "r"(addr), "l"(src), "r"(valid) : "memory");
}
#if defined(MUSE_DECODE_BULK) && __CUDA_ARCH__ >= 900
__device__ unsigned shared_addr(const void* ptr) {
    return unsigned(__cvta_generic_to_shared(ptr));
}

__device__ void bulk_copy(void* dst, const void* src, u64* barrier) {
    // Every source and destination is a 512-byte line, hence at least 16-byte
    // aligned independently of which warp consumes the Marlin word.
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0],[%1],512,[%2];" ::
        "r"(shared_addr(dst)), "l"(src), "r"(shared_addr(barrier)) : "memory");
}

__device__ void wait_bulk(u64* barrier, unsigned phase) {
    if (threadIdx.x == 0) {
        unsigned done;
        do {
            asm volatile(
                "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 "
                "p,[%1],%2; selp.u32 %0,1,0,p; }" : "=r"(done) :
                "r"(shared_addr(barrier)), "r"(phase) : "memory");
        } while (!done);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
#endif

template<bool FUSED, bool BULK>
__device__ void fetch(Storage& sm, int step, const u16* x, const u32* w,
                      int panel, int n, int k, int divisor) {
    Stage& st = sm.ring[step & 1];
    int t = threadIdx.x;
    // Contiguous Marlin N64 tiles. Each half warp collectively fetches 512 B.
    if constexpr (BULK) {
#if defined(MUSE_DECODE_BULK) && __CUDA_ARCH__ >= 900
        if (t == 0) {
            u64* barrier = &sm.ready[step & 1];
            constexpr int bytes = 4 * (FUSED ? 2 : 1) * 512;
            asm volatile(
                "mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::
                "r"(shared_addr(barrier)), "r"(bytes) : "memory");
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int half = 0; half < (FUSED ? 2 : 1); ++half)
                    bulk_copy(st.w[g][half],
                              w + ((step * 4 + g) * n + panel + half * (n / 2)) * 2,
                              barrier);
            }
        }
#endif
    } else if (t < (FUSED ? 64 : 32)) {
        int half = t >> 5, vec = t & 31;
        #pragma unroll
        for (int g = 0; g < 4; ++g)
            copy16(st.w[g][half] + vec * 4,
                   w + ((step * 4 + g) * n + panel + half * (n / 2)) * 2 + vec * 4);
    }
    if (t >= 64) {
        int r = (t - 64) >> 3, v = t & 7, slot = sm.slots[r];
        copy16(st.x[r] + v * 8,
               x + i64(slot < 0 ? 0 : slot / divisor) * k + step * 64 + v * 8,
               slot < 0 ? 0 : 16);
    }
    asm volatile("cp.async.commit_group;");
}
// Expand all eight Marlin nibbles with register-only byte tables. The PRMT
// selectors exclude each nibble's sign bit; signs are restored independently.
// No subnormal bias trick, FTZ dependence, shared lookup, or scalar conversion.
__device__ void unpack_fp4(u32 q, u32 (&a)[4]) {
    u32 lo = q & 0x7777u, hi = (q >> 16) & 0x7777u;
    u32 l0 = __byte_perm(0xc0800000u, 0xc0804000u, lo);
    u32 l1 = __byte_perm(0xc0800000u, 0xc0804000u, hi);
    u32 h0 = __byte_perm(0x3f3f3f00u, 0x40404040u, lo);
    u32 h1 = __byte_perm(0x3f3f3f00u, 0x40404040u, hi);
    h0 |= __byte_perm(q, q << 4, 0x1504) & 0x80808080u;
    h1 |= __byte_perm(q, q << 4, 0x3726) & 0x80808080u;
    u32 p01 = __byte_perm(l0, h0, 0x5140), p23 = __byte_perm(l0, h0, 0x7362);
    u32 p45 = __byte_perm(l1, h1, 0x5140), p67 = __byte_perm(l1, h1, 0x7362);
    a[0] = __byte_perm(p01, p45, 0x5410);
    a[2] = __byte_perm(p01, p45, 0x7632);
    a[1] = __byte_perm(p23, p67, 0x5410);
    a[3] = __byte_perm(p23, p67, 0x7632);
}
__device__ void mma(float (&c)[4], const u32 (&a)[4], const u32 (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template<bool FUSED, bool BULK = false, bool SPLIT = false>
__device__ void project(const u16* x, const u32* weights, const unsigned char* scales,
                        const u16* global_scale, const int* pairs,
                        const int* counts, u16* output, int experts, int capacity,
                        int n, int k, int divisor, Storage& sm, float* partials = nullptr) {
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int row = lane >> 2, kc = (lane & 3) * 2;
    // Startup validates the canonical Marlin tile. All eight A-fragment
    // nibbles occupy this one word: no permutation reads or gathers at runtime.
    int word_index = lane * 4 + warp;
    // Each resident CTA independently reads the small device count table.
    // This removes a prefix-scan launch and any host-visible routing state.
    if (t == 0) {
        sm.ends[0] = 0;
        for (int e = 0; e < experts; ++e)
            sm.ends[e + 1] = sm.ends[e] + (counts[e] + 7) / 8;
    }
    __syncthreads();
    int width = FUSED ? n / 2 : n, panels = width / 64;
    constexpr int parts = SPLIT ? 2 : 1;
    int total = sm.ends[experts] * panels * parts;
    for (int task = blockIdx.x; task < total; task += gridDim.x) {
        int tile = task / (panels * parts), panel = ((task / parts) % panels) * 64;
        int partition = SPLIT ? task & 1 : 0;
        int k_begin = partition * (k / parts);
        int steps = k / (64 * parts);
        int lo = 0, hi = experts;
        while (lo + 1 < hi) {
            int mid = (lo + hi) / 2;
            if (sm.ends[mid] <= tile) lo = mid;
            else hi = mid;
        }
        int expert = lo, first = (tile - sm.ends[lo]) * 8;
        if (t < 8)
            sm.slots[t] = first + t < counts[expert] ? pairs[expert * capacity + first + t] : -1;
        if constexpr (BULK) {
#if defined(MUSE_DECODE_BULK) && __CUDA_ARCH__ >= 900
            // Reinitialize per task so ring parity always starts at zero,
            // including odd stage counts and a different next expert/tile.
            if (t < 2)
                asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::
                             "r"(shared_addr(&sm.ready[t])) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
        }
        __syncthreads();
        const u32* w = weights + i64(expert) * n * k / 8 + i64(k_begin) * n / 8;
        const unsigned char* s = scales + i64(expert) * n * k / 16 + i64(k_begin) * n / 16;
        float c[4] = {}, up[4] = {};
        fetch<FUSED, BULK>(sm, 0, x + k_begin, w, panel, n, k, divisor);
        for (int step = 0; step < steps; ++step) {
            if (step + 1 < steps)
                fetch<FUSED, BULK>(sm, step + 1, x + k_begin, w, panel, n, k, divisor);
            if (step + 1 < steps) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (BULK) {
#if defined(MUSE_DECODE_BULK) && __CUDA_ARCH__ >= 900
                wait_bulk(&sm.ready[step & 1], (step >> 1) & 1);
#endif
            }
            __syncthreads();
            Stage& st = sm.ring[step & 1];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                u32 b[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int off = g * 16 + kc + j * 8;
                    b[j] = u32(st.x[row][off]) | (u32(st.x[row][off + 1]) << 16);
                }
                #pragma unroll
                for (int half = 0; half < (FUSED ? 2 : 1); ++half) {
                    int col = panel + warp * 16 + row + half * (n / 2);
                    u16 s0 = round_bf16(scale_value(s[(step * 4 + g) * n + scale_index(col)]));
                    u16 s1 = round_bf16(scale_value(s[(step * 4 + g) * n + scale_index(col + 8)]));
                    u32 a[4];
                    u32 packed = st.w[g][half][word_index];
                    unpack_fp4(packed, a);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        a[j] = mul_bf16x2(a[j], (j & 1) ? s1 : s0);
                    if (half == 0) mma(c, a, b);
                    else mma(up, a, b);
                }
            }
            __syncthreads(); // Release ring stage before the producer reuses it.
        }
        if constexpr (BULK) {
#if defined(MUSE_DECODE_BULK) && __CUDA_ARCH__ >= 900
            if (t < 2)
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::
                             "r"(shared_addr(&sm.ready[t])) : "memory");
#endif
        }
        float gs = expand(global_scale[expert]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int slot = sm.slots[kc + (j & 1)];
            int channel = panel + warp * 16 + row + (j >> 1) * 8;
            if (slot >= 0) {
                if constexpr (SPLIT) {
                    i64 offset = (i64(slot) * 2 + partition) * n + channel;
                    partials[offset] = c[j];
                    if (FUSED) partials[offset + width] = up[j];
                } else {
                    float gate = expand(round_bf16(expand(round_bf16(c[j])) * gs));
                    if (FUSED) {
                        float u = expand(round_bf16(expand(round_bf16(up[j])) * gs));
                        gate = (gate / (1.f + expf(-gate))) * u;
                    }
                    output[i64(slot) * width + channel] = round_bf16(gate);
                }
            }
        }
        __syncthreads();
    }
}

#if defined(MUSE_DECODE_BULK) && !defined(MUSE_DECODE_SPLIT) && __CUDA_ARCH__ >= 900
extern "C" __global__ __launch_bounds__(128) void muse_decode_w13_bulk(
    const u16* x, const u32* w, const unsigned char* s, const u16* gs,
    const int* pairs, const int* counts, u16* out,
    int e, int capacity, int n, int k, int divisor) {
    __shared__ Storage sm;
    project<true, true>(x, w, s, gs, pairs, counts, out, e, capacity, n, k, divisor, sm);
}

extern "C" __global__ __launch_bounds__(128) void muse_decode_w2_bulk(
    const u16* x, const u32* w, const unsigned char* s, const u16* gs,
    const int* pairs, const int* counts, u16* out,
    int e, int capacity, int n, int k, int divisor) {
    __shared__ Storage sm;
    project<false, true>(x, w, s, gs, pairs, counts, out, e, capacity, n, k, divisor, sm);
}
#endif
#if !defined(MUSE_DECODE_SPLIT) && (!defined(MUSE_DECODE_BULK) || __CUDA_ARCH__ < 900)
extern "C" __global__ __launch_bounds__(128) void muse_decode_w13(
    const u16* x, const u32* w, const unsigned char* s, const u16* gs,
    const int* pairs, const int* counts, u16* out,
    int e, int capacity, int n, int k, int divisor) {
    __shared__ Storage sm;
    project<true>(x, w, s, gs, pairs, counts, out, e, capacity, n, k, divisor, sm);
}
extern "C" __global__ __launch_bounds__(128) void muse_decode_w2(
    const u16* x, const u32* w, const unsigned char* s, const u16* gs,
    const int* pairs, const int* counts, u16* out,
    int e, int capacity, int n, int k, int divisor) {
    __shared__ Storage sm;
    project<false>(x, w, s, gs, pairs, counts, out, e, capacity, n, k, divisor, sm);
}
#endif

#if defined(MUSE_DECODE_SPLIT)
// Split projections retain FP32 partials. Only these merge kernels perform the
// final rounding, with one writer and an explicit partition-0 then partition-1 sum.
template<bool FUSED>
__device__ void merge(const float* partials, const int* ids, const u16* scales,
                     u16* out, int slots, int width, int experts) {
    int n = FUSED ? width * 2 : width;
    i64 size = i64(slots) * width;
    for (i64 index = i64(blockIdx.x) * blockDim.x + threadIdx.x;
         index < size; index += i64(gridDim.x) * blockDim.x) {
        int slot = int(index / width), channel = int(index % width);
        int expert = ids[slot];
        // Routing omits negative, remote, and malformed positive IDs alike.
        // None of their partials or scales may be read by the epilogue.
        if (unsigned(expert) >= unsigned(experts)) continue;
        i64 base = i64(slot) * 2 * n + channel;
        float gs = expand(scales[expert]);
        float sum = __fadd_rn(partials[base], partials[base + n]);
        float gate = expand(round_bf16(expand(round_bf16(sum)) * gs));
        if (FUSED) {
            float up_sum = __fadd_rn(partials[base + width], partials[base + n + width]);
            float up = expand(round_bf16(expand(round_bf16(up_sum)) * gs));
            gate = (gate / (1.f + expf(-gate))) * up;
        }
        out[index] = round_bf16(gate);
    }
}

extern "C" __global__ __launch_bounds__(128) void muse_decode_w13_split(
    const u16* x, const u32* w, const unsigned char* s, const u16* gs,
    const int* pairs, const int* counts, float* partials,
    int e, int capacity, int n, int k, int divisor) {
    __shared__ Storage sm;
    project<true, false, true>(x, w, s, gs, pairs, counts, nullptr,
                              e, capacity, n, k, divisor, sm, partials);
}

extern "C" __global__ __launch_bounds__(128) void muse_decode_w2_split(
    const u16* x, const u32* w, const unsigned char* s, const u16* gs,
    const int* pairs, const int* counts, float* partials,
    int e, int capacity, int n, int k, int divisor) {
    __shared__ Storage sm;
    project<false, false, true>(x, w, s, gs, pairs, counts, nullptr,
                               e, capacity, n, k, divisor, sm, partials);
}

extern "C" __global__ __launch_bounds__(256) void muse_decode_merge_w13(
    const float* partials, const int* ids, const u16* gs, u16* out,
    int slots, int width, int experts) {
    merge<true>(partials, ids, gs, out, slots, width, experts);
}

extern "C" __global__ __launch_bounds__(256) void muse_decode_merge_w2(
    const float* partials, const int* ids, const u16* gs, u16* out,
    int slots, int width, int experts) {
    merge<false>(partials, ids, gs, out, slots, width, experts);
}
#endif
