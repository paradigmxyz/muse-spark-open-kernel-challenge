// Hopper W4A16. One CTA computes 256 output channels by 64 routed slots.
// Four warpgroups share the token tile. A is decoded in registers, B is shared.
// This device-only source is compiled by NVRTC without toolkit headers.
using u16 = unsigned short;
using u32 = unsigned;
using u64 = unsigned long long;

struct alignas(128) Stage {
    u16 x[8][64][8];             // K-vector, routed token, contiguous BF16
    u32 w[4][4][128];            // K16, output warpgroup, Marlin int32 words
    unsigned char s[4][256];
};
struct alignas(128) Storage {
    Stage ring[2];
    alignas(8) u64 ready[2];
    int slots[64];
};

__device__ unsigned shared_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ void bulk(void* dst, const void* src, int bytes, u64* barrier) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], %2, [%3];" ::
                 "r"(shared_addr(dst)), "l"(src), "r"(bytes), "r"(shared_addr(barrier)) : "memory");
}

__device__ void fetch(Storage& sm, int step, const u16* x, const u32* weights,
                      const unsigned char* scales, int n, int k, int panel, int divisor) {
    Stage& dst = sm.ring[step & 1];
    u64* bar = &sm.ready[step & 1];
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::
                     "r"(shared_addr(bar)), "r"(int(sizeof(dst.w) + sizeof(dst.s))) : "memory");
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int kg = step * 4 + g;
            bulk(dst.w[g], weights + (kg * n + panel) * 2, sizeof(dst.w[g]), bar);
            bulk(dst.s[g], scales + kg * n + panel, sizeof(dst.s[g]), bar);
        }
    }
    // Eight adjacent lanes fetch a contiguous 128-byte K segment per token.
    int token = threadIdx.x >> 3;
    int vec = threadIdx.x & 7;
    int slot = sm.slots[token];
    // src-size zero fills padded rows. Even those lanes supply a valid address.
    const u16* src = x + (long long)(slot < 0 ? 0 : slot / divisor) * k + step * 64 + vec * 8;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
                 "r"(shared_addr(dst.x[vec][token])), "l"(src), "r"(slot < 0 ? 0 : 16) : "memory");
    asm volatile("cp.async.commit_group;");
}

__device__ void wait_stage(u64* bar, unsigned phase) {
    if (threadIdx.x == 0) {
        unsigned done;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; "
                         "selp.u32 %0,1,0,p; }" : "=r"(done) :
                         "r"(shared_addr(bar)), "r"(phase) : "memory");
        } while (!done);
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
}

__device__ float scale_value(unsigned byte) {
    u16 h = ((byte >> 3) << 10) | ((byte & 7) << 7);
    float f;
    asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(h));
    return f * (1.0f / 128.0f);
}

__device__ u16 bf16(float x) {
    u16 bits;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(bits) : "f"(x));
    return bits;
}
__device__ float expand(u16 x) { return __uint_as_float(unsigned(x) << 16); }
__device__ float fp4(unsigned code) {
    unsigned m = code & 7;
    unsigned bits = m < 2 ? m * 0x3f00u : 0x3f80u + (m - 2) * 64;
    return expand(u16(bits | ((code & 8) << 12)));
}
__device__ int scale_index(int col) {
    int p = (col & ~63) + (col & 7) * 8 + ((col >> 3) & 7);
    return (p & ~3) + (p & 1) * 2 + ((p >> 1) & 1);
}
__device__ u64 descriptor(const u16* ptr) {
    // Interleaved K-major descriptor, offsets encoded in units of 16 bytes.
    return ((shared_addr(ptr) >> 4) & 0x3fffu) | (64ull << 16) | (8ull << 32);
}

__device__ void mma(float (&c)[32], const u32 (&a)[4], u64 b) {
    asm volatile(
        "{ .reg .pred p; setp.eq.u32 p,0,0; "
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35},%36,p,1,1,0; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
}

extern "C" __global__ __launch_bounds__(512) void muse_prefill(
    const u16* x, const u32* weights, const unsigned char* scales, const u16* global_scale,
    const int* perm, const int* sorted_slots, const int* queue, u16* output,
    int experts, int n, int k, int divisor) {
    __shared__ Storage sm;
    int tid = threadIdx.x, lane = tid & 127, wg = tid >> 7;
    int row = (lane >> 5) * 16 + ((lane >> 2) & 7);
    int col = (lane & 3) * 2;
    int positions[8];
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        int kk = col + (v & 1) + (v >> 2) * 8;
        positions[v] = perm[kk * 64 + row + ((v >> 1) & 1) * 8];
    }
    int panels = n / 256;
    // Each row of queue contains expert, slot offset, count, cumulative tile end.
    int total = queue[(experts - 1) * 4 + 3] * panels;
    for (int task = blockIdx.x; task < total; task += gridDim.x) {
        int tile = task / panels, panel = (task % panels) * 256;
        int lo = 0, hi = experts - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (queue[mid * 4 + 3] <= tile) lo = mid + 1;
            else hi = mid;
        }
        const int* info = queue + lo * 4;
        int expert = info[0];
        int first = (tile - (lo ? info[-1] : 0)) * 64;
        if (tid < 64)
            sm.slots[tid] = first + tid < info[2] ? sorted_slots[info[1] + first + tid] : -1;
        if (tid < 2)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::
                         "r"(shared_addr(&sm.ready[tid])) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        const u32* w = weights + (long long)expert * n * k / 8;
        const unsigned char* s = scales + (long long)expert * n * k / 16;
        float c[32] = {};
        fetch(sm, 0, x, w, s, n, k, panel, divisor);
        for (int step = 0; step < k / 64; ++step) {
            Stage& cur = sm.ring[step & 1];
            wait_stage(&sm.ready[step & 1], (step >> 1) & 1);
            if (step + 1 < k / 64)
                fetch(sm, step + 1, x, w, s, n, k, panel, divisor);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float f0 = scale_value(cur.s[g][scale_index(wg * 64 + row)]);
                float f1 = scale_value(cur.s[g][scale_index(wg * 64 + row + 8)]);
                u32 a[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    u16 val[2];
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        int p = positions[j * 2 + h];
                        unsigned code = (cur.w[g][wg][p / 8] >> ((p & 7) * 4)) & 15;
                        val[h] = bf16(fp4(code) * ((j & 1) ? f1 : f0));
                    }
                    a[j] = unsigned(val[0]) | (unsigned(val[1]) << 16);
                }
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                mma(c, a, descriptor(cur.x[g * 2][0]));
            }
            asm volatile("wgmma.commit_group.sync.aligned;\n"
                         "wgmma.wait_group.sync.aligned 0;" ::: "memory");
            __syncthreads(); // All four warpgroups released this stage.
        }
        #pragma unroll
        for (int j = 0; j < 32; ++j) asm volatile("" : "+f"(c[j]));
        if (tid < 2)
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::
                         "r"(shared_addr(&sm.ready[tid])) : "memory");
        float gs = expand(global_scale[expert]);
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int slot = sm.slots[col + (j & 1) + (j >> 2) * 8];
            int channel = panel + wg * 64 + row + ((j >> 1) & 1) * 8;
            if (slot >= 0) output[(long long)slot * n + channel] = bf16(expand(bf16(c[j])) * gs);
        }
        __syncthreads();
    }
}
