// Selected RZ WGS router, extracted from the frozen projection-reuse source.
// The WGMMA, TMA, barrier, split-K and FP32 reduction bodies are copied.

#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <c10/cuda/CUDAStream.h>
#include <stdexcept>
#include <string>
constexpr int RZ_PROMOTE = 256; // selected TMA L2 promotion
__device__ __forceinline__ void rz_bar_init(uint64_t* bar, int count) {
    uint32_t p = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(p), "r"(count));
}

__device__ __forceinline__ void rz_bar_expect(uint64_t* bar, uint32_t bytes) {
    uint32_t p = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(p), "r"(bytes));
}

__device__ __forceinline__ void rz_bar_arrive(uint64_t* bar) {
    uint32_t p = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0], %1;\n" :: "r"(p), "r"(1) : "memory");
}

__device__ __forceinline__ void rz_bar_wait(uint64_t* bar, int phase) {
    uint32_t p = (uint32_t)__cvta_generic_to_shared(bar), ok = 0;
    do {
        asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
                     : "=r"(ok) : "r"(p), "r"(phase) : "memory");
    } while (!ok);
}

__device__ __forceinline__ void rz_bar_wait_sleep(uint64_t* bar, int phase) {
    uint32_t p = (uint32_t)__cvta_generic_to_shared(bar), ok = 0;
    do {
        asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\nselp.u32 %0, 1, 0, P1;\n}\n"
                     : "=r"(ok) : "r"(p), "r"(phase), "r"(0x989680u) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void rz_tma(void* dst, const CUtensorMap* map, uint64_t* bar, int row, int slice) {
    uint64_t tma = reinterpret_cast<uint64_t>(map);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(bar), d = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
                 :: "r"(d), "l"(tma), "r"(b), "n"(0), "r"(row), "r"(slice) : "memory");
}

__device__ __forceinline__ void rz_copy(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    uint32_t d = (uint32_t)__cvta_generic_to_shared(dst), b = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(d), "l"(src), "r"(bytes), "r"(b) : "memory");
}
// 128B swizzle: lbo 16 B, sbo 1024 B (every 8 rows); tiles sit on 1 KB boundaries.
__device__ __forceinline__ uint64_t rz_desc(const void* p) {
    uint64_t addr = (uint32_t)__cvta_generic_to_shared(p);
    return ((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

__device__ __forceinline__ void rz_wgmma(float (&d)[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
                 : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]) : "l"(a), "l"(b));
}
// A stage: W [hi, lo][BN rows][128 B], swizzled in prepare, one bulk copy; then x [XR rows][128 B], TMA.
// Warps 0..3 multiply, warp 4 lane 0 refills the ring, warp 5 clears and counts.
template <int BN, int XR, int QS, int LAG>
__global__ void __launch_bounds__(192, 1)
rz_wg_kernel(const uint8_t* w, float* out, int* counters, int m, int mt, int s, const __grid_constant__ CUtensorMap map_x) {
    constexpr int NT = 256 / BN, WS = 2 * BN * 128, ST = WS + XR * 128, TOTAL = 128;
    constexpr int TP = BN + (40 - BN % 32) % 32;   // the partial tile in smem, [token][TP]
    constexpr size_t STAGE_STRIDE = (size_t)NT * WS;
    static_assert(64 * TP * 4 <= QS * ST);
    extern __shared__ unsigned char rz_smem_raw[];
    const uint32_t raw = (uint32_t)__cvta_generic_to_shared(rz_smem_raw);
    unsigned char* smem = rz_smem_raw + (((raw + 1023u) & ~1023u) - raw);  // arithmetic on the array, so these stay known as shared memory
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + QS * ST);
    uint64_t* empty = full + QS;
    uint64_t* zbar = empty + QS;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_tile = blockIdx.x % NT, m_tile = (blockIdx.x / NT) % mt, part = blockIdx.x / NT / mt;
    const int first = part * TOTAL / s, stages = (part + 1) * TOTAL / s - first;
    const int tile_rows = min(m - m_tile * 64, 64);   // tokens of this tile
    const uint8_t* src = w + (size_t)n_tile * WS;

    if (tid == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&map_x) : "memory");
        rz_bar_init(&full[0], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // Stage 0 goes out first of all: the first bytes' latency is the ramp of the whole kernel.
        rz_bar_expect(&full[0], ST);
        rz_copy(smem, src + first * STAGE_STRIDE, WS, &full[0]);
        rz_tma(smem + WS, &map_x, &full[0], m_tile * 64, first);
        for (int i = 1; i < QS; ++i) rz_bar_init(&full[i], 1);
        for (int i = 0; i < QS; ++i) rz_bar_init(&empty[i], 1);
        rz_bar_init(zbar, 1);
    }
    __syncthreads();

    if (warp == 5) {
        // Rank 0 of the tile clears it. Every block counts itself and reads the count in one atomic, so the count before this launch is a multiple of s, whichever order the blocks count in.
        int* count = counters + (size_t)(m_tile * NT + n_tile) * 16;
        if (part == 0) {
            const int quads = tile_rows * (BN / 4);
            for (int i = lane; i < quads; i += 32) {
                const int token = i / (BN / 4), quad = i % (BN / 4);
                *reinterpret_cast<float4*>(out + (size_t)(m_tile * 64 + token) * 256 + n_tile * BN + quad * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncwarp();
        if (lane == 0) {
            int before;
            asm volatile("atom.release.gpu.global.add.s32 %0, [%1], 1;" : "=r"(before) : "l"(count) : "memory");
            const int target = (before / s + 1) * s;
            unsigned long long t0, t1;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            for (;;) {
                int v;
                asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(count) : "memory");
                if (v - target >= 0) break;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
                if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a block that never counts is a bug
                __nanosleep(128);
            }
            rz_bar_arrive(zbar);
        }
        return;
    }

    if (warp == 4) {
        if (lane == 0) {
            for (int i = 1; i < stages; ++i) {
                const int slot = i % QS;
                if (i >= QS) rz_bar_wait_sleep(&empty[slot], (i / QS - 1) & 1);
                rz_bar_expect(&full[slot], ST);
                rz_copy(smem + slot * ST, src + (first + i) * STAGE_STRIDE, WS, &full[slot]);
                rz_tma(smem + slot * ST + WS, &map_x, &full[slot], m_tile * 64, first + i);
            }
        }
        return;
    }

    float d[BN / 2];
    #pragma unroll
    for (int i = 0; i < BN / 2; ++i) d[i] = 0.f;
    for (int i = 0; i < stages; ++i) {
        const int slot = i % QS;
        rz_bar_wait(&full[slot], (i / QS) & 1);
        const unsigned char* sw = smem + slot * ST;
        const unsigned char* sx = sw + WS;
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint64_t a = rz_desc(sx + j * 32);
            rz_wgmma(d, a, rz_desc(sw + j * 32));
            rz_wgmma(d, a, rz_desc(sw + BN * 128 + j * 32));
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(LAG) : "memory");
        if (i >= LAG && tid == 0) rz_bar_arrive(&empty[(i - LAG) % QS]);   // that stage has been read and can be refilled
    }
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(0) : "memory");

    // The partial tile goes to smem, where the ring is idle now, and from there in 16-byte adds. A thread holds tokens r and r + 8, two adjacent W rows per 8.
    float* t = reinterpret_cast<float*>(smem);
    const int r0 = warp * 16 + lane / 4, r1 = r0 + 8, c0 = 2 * (lane % 4);
    #pragma unroll
    for (int c = 0; c < BN / 8; ++c) {
        if (r0 < tile_rows) *reinterpret_cast<float2*>(t + r0 * TP + c * 8 + c0) = make_float2(d[4 * c + 0], d[4 * c + 1]);
        if (r1 < tile_rows) *reinterpret_cast<float2*>(t + r1 * TP + c * 8 + c0) = make_float2(d[4 * c + 2], d[4 * c + 3]);
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    rz_bar_wait(zbar, 0);
    const int quads = tile_rows * (BN / 4);
    for (int i = tid; i < quads; i += 128) {
        const int token = i / (BN / 4), quad = i % (BN / 4);
        const float4 v = *reinterpret_cast<const float4*>(t + token * TP + quad * 4);
        float* p = out + (size_t)(m_tile * 64 + token) * 256 + n_tile * BN + quad * 4;
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
}
// The driver's own entry point: torch already has libcuda loaded, and this needs no link-time dependency on it.
static CUtensorMap rz_make_map(const void* p, int rows, int slices, size_t row_stride, int box_rows, int box_slices) {
    using Encode = decltype(&cuTensorMapEncodeTiled);
    static Encode encode = [] {
        void* f = nullptr;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, nullptr);
        return reinterpret_cast<Encode>(f);
    }();
    CUtensorMap map;
    cuuint64_t shape[3] = {64, (cuuint64_t)rows, (cuuint64_t)slices};
    cuuint64_t stride[2] = {row_stride, 128};
    cuuint32_t box[3] = {64, (cuuint32_t)box_rows, (cuuint32_t)box_slices};
    cuuint32_t elem_stride[3] = {1, 1, 1};
    CUresult r = encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)p, shape, stride, box, elem_stride, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                        RZ_PROMOTE == 128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : RZ_PROMOTE == 256 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
    return map;
}
template <int BN, int XR, int QS, int LAG>
static void rz_wg_launch(at::Tensor x, at::Tensor w, at::Tensor out, at::Tensor counters, int s) {
    constexpr int NT = 256 / BN, ST = (2 * BN + XR) * 128;
    const int m = x.size(0), k = x.size(1), mt = (m + 63) / 64;
    const CUtensorMap map_x = rz_make_map(x.data_ptr(), m, k / 64, 2 * k, XR, 1);
    // Barriers, room to reach a 1 KB boundary, the stages, then the rows of x a wgmma reads past the last stage.
    const int smem = 1024 + QS * ST + 16 * QS + 16 + (64 - XR) * 128;
    if (smem > 232448) throw std::runtime_error("rz_wg_launch: too much shared memory");
    auto kernel = rz_wg_kernel<BN, XR, QS, LAG>;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) throw std::runtime_error("cudaFuncSetAttribute failed");
    kernel<<<NT * mt * s, 192, smem, c10::cuda::getCurrentCUDAStream()>>>(static_cast<const uint8_t*>(w.data_ptr()), static_cast<float*>(out.data_ptr()),
                                                                          static_cast<int*>(counters.data_ptr()), m, mt, s, map_x);
}
void rz_wg_run(at::Tensor x, at::Tensor w, at::Tensor out,
                   at::Tensor counters, int which, int s) {
    switch (which) {
    case 0: // M16: selected plan (BN64, XR16, QS6, LAG1, S16)
        if (x.size(0) != 16 || s != 16) break;
        rz_wg_launch<64, 16, 6, 1>(x, w, out, counters, s); return;
    case 1: // M32: selected plan (BN64, XR32, QS4, LAG1, S24)
        if (x.size(0) != 32 || s != 24) break;
        rz_wg_launch<64, 32, 4, 1>(x, w, out, counters, s); return;
    case 2: // M128: selected plan (BN64, XR64, QS6, LAG1, S16)
        if (x.size(0) != 128 || s != 16) break;
        rz_wg_launch<64, 64, 6, 1>(x, w, out, counters, s); return;
    case 3: // M256: selected plan (BN64, XR64, QS8, LAG1, S8)
        if (x.size(0) != 256 || s != 8) break;
        rz_wg_launch<64, 64, 8, 1>(x, w, out, counters, s); return;
    }
    throw std::runtime_error("unsupported selected RZ serving plan");
}
