
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdexcept>
#include <string>

using bf16 = __nv_bfloat16;

// In asm volatile, which fixes their order in the PTX. ptxas can still move them: in one unrolled build W went after the first mma.
template <int KIND>
__device__ __forceinline__ uint4 gv_load(const void* p) {
    uint4 v;
    if constexpr (KIND == 0) asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    else if constexpr (KIND == 1) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    else if constexpr (KIND == 2) asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    else asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void gv_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 codes from two words of low bytes and a word of tops, as in sz_unpack, into 4 registers of two BF16 each.
__device__ __forceinline__ void gv_unpack(uint32_t a, uint32_t b, uint32_t c, uint32_t fixed, uint32_t* r) {
    const uint32_t ha = (c & 0x87878787u) | fixed, hb = (__funnelshift_r(c, c, 4) & 0x87878787u) | fixed;
    r[0] = __byte_perm(a, ha, 0x5140u); r[1] = __byte_perm(a, ha, 0x7362u);
    r[2] = __byte_perm(b, hb, 0x5140u); r[3] = __byte_perm(b, hb, 0x7362u);
}

// Lane (g, t) of a warp holds, from its mma: rows g and g + 8, tokens 2 t and 2 t + 1.
// W's rows are packed so that g and g + 8 of a tile are the adjacent rows 2 g and 2 g + 1, so one 32-bit store does both.
// XE = 2 is m = 1: only token 0, which the lanes with t = 0 hold.
template <int XE>
__device__ __forceinline__ void gv_emit(bf16* out, uint32_t n, int m, uint32_t row, uint32_t tok, float4 v, float scale) {
    const uint32_t at = tok * n + row;
    if constexpr (XE == 2) {
        if (tok == 0) *reinterpret_cast<__nv_bfloat162*>(out + at) = __floats2bfloat162_rn(v.x * scale, v.z * scale);
        return;
    }
    if (XE || int(tok) < m) *reinterpret_cast<__nv_bfloat162*>(out + at) = __floats2bfloat162_rn(v.x * scale, v.z * scale);
    if (XE || int(tok) + 1 < m) *reinterpret_cast<__nv_bfloat162*>(out + at + n) = __floats2bfloat162_rn(v.y * scale, v.w * scale);
}

#if defined(GV_WK8_REG72_ONLY)
#define GV_KERNEL_RESOURCE __maxnreg__(72)
#else
#define GV_KERNEL_RESOURCE __launch_bounds__(WR * WK * 32, MINB)
#endif
template <int WR, int WK, int KU, int MT, int ST, int XM, int NC, int OPT, int MINB, int XE, bool CANONICAL = false, bool M1_QKV = false>
__global__ void GV_KERNEL_RESOURCE
gv_kernel(const uint4* __restrict__ w, const uint32_t* __restrict__ esc, const bf16* __restrict__ x, bf16* __restrict__ out, int m, int n, float scale, uint32_t fixed) {
    // Serving prepares only XM=0, one-stage, non-cluster GV variants. Keep
    // their selected load/decode/MMA order while omitting unreachable routes.
    static_assert(XM == 0 && ST == 1 && OPT == 1 && MINB == 1 &&
                  (WK >= 16 || (CANONICAL && WK == 8 && KU == 16)));
    static_assert(!M1_QKV || (CANONICAL && MT == 1 && XE == 2));
    constexpr int CL = ((OPT >> 8) & 3) + 1, WT = CL * WK;   // WT parts of K per tile
    constexpr int NT = WR * WK * 32, NI = WR * MT * 32, CH = WT * KU, TK = MT * 8, WL = (OPT >> 1) & 3, K = CH * 64;
    extern __shared__ __align__(16) unsigned char gv_smem[];
    float4* red = reinterpret_cast<float4*>(gv_smem);
    // A warp is wr * WK + wk, so that tile * WK + wk, the warp's number in W and in the table, is just block * warps + warp.
    const uint32_t tid = threadIdx.x, block = blockIdx.x / CL, rank = blockIdx.x % CL, lane = tid & 31, warp = tid >> 5, wr = warp / WK, wl = warp % WK, wk = rank * WK + wl, g = lane >> 2, t = lane & 3;
    const uint32_t bw = CL == 1 ? block * (WR * WK) + warp : (block * WR + wr) * WT + wk;

    // A unit of a tile is 96 x 16 B: 32 lanes of low bytes for steps 0 and 1, 32 for steps 2 and 3, 32 of tops.
    // As 32-bit offsets from the arguments, which stay in uniform registers: a thread's own 64-bit pointers cost it registers it doesn't have at 1024 threads a block.
    const uint32_t wstep = (OPT & 32) ? uint32_t(WK * (n / 16) * 96) : 96u;  // 16 B words from a warp's unit to its next
    uint32_t wcur = ((OPT & 32 ? wk * (uint32_t(n) / 16) + block * WR + wr : bw * KU) * 96 + lane) * 16;  // unit u0 of the loop below
    // XE: all of x's rows exist, so one pointer does for all the token tiles, and a register is free for the kernel.
    uint32_t xcur[XE ? 1 : MT];
#pragma unroll
    for (int nt = 0; nt < (XE ? 1 : MT); ++nt) xcur[nt] = ((XE == 2 ? 0u : XE ? g : min(uint32_t(nt * 8) + g, uint32_t(m) - 1)) * K + wk * KU * 64 + t * 16) * 2;

    // The production M1 pooler can release decode_norm after admission.
    // decode_norm waits before reading its output; all CTAs signal early.
    if constexpr (CANONICAL && MT == 1 && XE == 2)
        if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    // Only admitted canonical QKV projections are primaries for native decode.
    // Attention may stage independent page indices, then waits before reading QKV.
    if constexpr (CANONICAL && MT == 2 && (XE == 0 || XE == 1))
        if (n == 2304 && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    // OPT bit 3: the next unit's W goes out before this one is decoded, so the ring needs a slot more, and the loop a period of RS units to copy nothing.
    constexpr int RS = 1, PERIOD = KU;
    uint4 ring[RS][CANONICAL ? 4 : 3], xr[1][MT][2];
    auto load_w = [&](int s, int i) {
        if constexpr (CANONICAL) {
            // The same MMA lane owns two adjacent output rows. Each row
            // contributes 16 BF16 values from the current 64-wide K unit.
            const uint32_t row = block * WR * 16 + wr * 16 + 2 * g;
            const uint32_t col = wk * KU * 64 + i * 64 + t * 16;
            const uint4* first = w + ((size_t(row) * K + col) >> 3);
            const uint4* second = first + (K >> 3);
            ring[s][0] = gv_load<WL>(first);
            ring[s][1] = gv_load<WL>(first + 1);
            ring[s][2] = gv_load<WL>(second);
            ring[s][3] = gv_load<WL>(second + 1);
        } else {
#pragma unroll
            for (int p = 0; p < 3; ++p) ring[s][p] = gv_load<WL>(w + (wcur >> 4) + i * wstep + p * 32);
        }
    };
    auto x_at = [&](int nt, int i) { return x + (xcur[XE ? 0 : nt] >> 1) + (XE ? nt * 8 * K : 0) + i * 64; };
    auto load_x = [&](int s, int i) {
#pragma unroll
        for (int nt = 0; nt < MT; ++nt) {
            if constexpr (CANONICAL && MT == 1 && XE == 2 && !M1_QKV) {
                xr[s][nt][0] = gv_load<3>(x_at(nt, i));
                xr[s][nt][1] = gv_load<3>(x_at(nt, i) + 8);
            } else {
                xr[s][nt][0] = gv_load<1>(x_at(nt, i));
                xr[s][nt][1] = gv_load<1>(x_at(nt, i) + 8);
            }
        }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) {
        if (s < KU) {
            load_w(s, s);
        }
    }
    if constexpr (CANONICAL && MT == 1 && XE == 2 && !M1_QKV) {
        // The norm may still be producing X. Keep its wait and both first
        // dependent reads in one PTX block; subsequent X reads follow MMA.
        uint4 first, second;
        const bf16* xp = x_at(0, 0);
        asm volatile("griddepcontrol.wait;\n\t"
                     "ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%8];\n\t"
                     "ld.global.ca.v4.u32 {%4,%5,%6,%7}, [%9];"
                     : "=r"(first.x), "=r"(first.y), "=r"(first.z), "=r"(first.w),
                       "=r"(second.x), "=r"(second.y), "=r"(second.z), "=r"(second.w)
                     : "l"(xp), "l"(xp + 8) : "memory");
        xr[0][0][0] = first; xr[0][0][1] = second;
    } else load_x(0, 0);

    // This warp's table entries, one per lane, in unit order, then ~0: unit << 24 | lane << 19 | register << 15 | half << 14 | its place in the list << 8 | 8 exponent bits to XOR.
    const uint32_t entry = CANONICAL ? 0xffffffffu : __ldcs(esc + (CL == 1 ? block * NT + tid : bw * 32 + lane));
    uint32_t next = __shfl_sync(0xffffffffu, entry, 0);

    float acc[MT][NC][4];
#pragma unroll
    for (int nt = 0; nt < MT; ++nt)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[nt][c][0] = acc[nt][c][1] = acc[nt][c][2] = acc[nt][c][3] = 0.f;

    auto step = [&](const int u, const int i) {
        const int s = i % RS, sn = (i + ST) % RS;
        uint4 xn[MT][2];
#pragma unroll
        for (int nt = 0; nt < MT; ++nt) {
            xn[nt][0] = xr[0][nt][0];
            xn[nt][1] = xr[0][nt][1];
        }
        uint32_t a[16];
        if constexpr (CANONICAL) {
            // A register pair is two consecutive K values for one row.
            // The order [row0 pair, row1 pair] is the selected MMA operand.
            const uint4 r0 = ring[s][0], r1 = ring[s][1];
            const uint4 r2 = ring[s][2], r3 = ring[s][3];
            a[0] = r0.x; a[1] = r2.x; a[2] = r0.y; a[3] = r2.y;
            a[4] = r0.z; a[5] = r2.z; a[6] = r0.w; a[7] = r2.w;
            a[8] = r1.x; a[9] = r3.x; a[10] = r1.y; a[11] = r3.y;
            a[12] = r1.z; a[13] = r3.z; a[14] = r1.w; a[15] = r3.w;
        } else {
            const uint4 l0 = ring[s][0], l1 = ring[s][1], tops = ring[s][2];
            gv_unpack(l0.x, l0.y, tops.x, fixed, a);
            gv_unpack(l0.z, l0.w, tops.y, fixed, a + 4);
            gv_unpack(l1.x, l1.y, tops.z, fixed, a + 8);
            gv_unpack(l1.z, l1.w, tops.w, fixed, a + 12);
            while ((next >> 24) == uint32_t(u)) {
                if (uint32_t(threadIdx.x & 31) == ((next >> 19) & 31)) {
                    const uint32_t r = (next >> 15) & 15, bits = (next & 255) << (7 + ((next >> 14) & 1) * 16);
#pragma unroll
                    for (int j = 0; j < 16; ++j) a[j] ^= uint32_t(j) == r ? bits : 0u;
                }
                const uint32_t place = (next >> 8) & 63;
                next = place < 31 ? __shfl_sync(0xffffffffu, entry, place + 1) : 0xffffffffu;
            }
        }
        // Load the next W after correcting this unit and before issuing MMA;
        // selected XM=0 waits until after MMA to load the next X.
        if (u + ST < KU) load_w(sn, i + ST);
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int nt = 0; nt < MT; ++nt) {
                const uint32_t bw[2] = {q < 2 ? (q == 0 ? xn[nt][0].x : xn[nt][0].z) : (q == 2 ? xn[nt][1].x : xn[nt][1].z),
                                        q < 2 ? (q == 0 ? xn[nt][0].y : xn[nt][0].w) : (q == 2 ? xn[nt][1].y : xn[nt][1].w)};
                gv_mma(acc[nt][q % NC], a + 4 * q, bw[0], bw[1]);
            }
        if (u + 1 < KU) load_x(0, i + 1);
    };

#pragma unroll
    for (int u = 0; u < KU; ++u) step(u, u);

    float4 f[MT];
#pragma unroll
    for (int nt = 0; nt < MT; ++nt) {
        f[nt] = make_float4(acc[nt][0][0], acc[nt][0][1], acc[nt][0][2], acc[nt][0][3]);
#pragma unroll
        for (int c = 1; c < NC; ++c) {
            f[nt].x += acc[nt][c][0]; f[nt].y += acc[nt][c][1]; f[nt].z += acc[nt][c][2]; f[nt].w += acc[nt][c][3];
        }
    }
    const uint32_t r0 = block * WR * 16;
    // Every serving variant has WK >= 16, so all warps reduce in shared memory.
    {
#pragma unroll
        for (int nt = 0; nt < MT; ++nt) {
            float4* slot = red + wk * NI + ((wr * MT + nt) << 5) + lane;
            *slot = f[nt];
        }
        __syncthreads();
        // In this order, the same every replay.
        auto merge = [&](const uint32_t idx) {
            float4 v = red[idx];
#pragma unroll
            for (int q = 1; q < WT; ++q) {
                const float4 p = red[q * NI + idx];
                v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
            }
            const uint32_t l = idx & 31, r = idx >> 5;
            gv_emit<XE>(out, n, m, r0 + (r / MT) * 16 + 2 * (l >> 2), (r % MT) * 8 + 2 * (l & 3), v, scale);
        };
        // With NI <= NT a thread has one turn at most, so no loop to pay for.
        if constexpr (NI <= NT) {
            if (tid < NI) merge(tid);
        } else {
            for (uint32_t idx = tid; idx < NI; idx += NT) merge(idx);
        }
    }
}

template <int WR, int WK, int KU, int MT, int ST, int XM, int NC, int OPT, int MINB, int XE>
static constexpr int gv_smem_bytes() {
    constexpr int WT = (((OPT >> 8) & 3) + 1) * WK;
    return WT * WR * MT * 32 * 16;
}

template <int WR, int WK, int KU, int MT, int ST, int XM, int NC, int OPT, int MINB, int XE, bool CANONICAL = false, bool M1_QKV = false>
static void gv_launch(at::Tensor& x, at::Tensor& w, at::Tensor& esc, at::Tensor& out, double scale) {
    const int m = x.size(0), n = out.size(1);
    constexpr int smem = gv_smem_bytes<WR, WK, KU, MT, ST, XM, NC, OPT, MINB, XE>();
    auto kernel = gv_kernel<WR, WK, KU, MT, ST, XM, NC, OPT, MINB, XE, CANONICAL, M1_QKV>;
    if (smem > 48 * 1024 && cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
        throw std::runtime_error("gv: cudaFuncSetAttribute failed");
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(n / (16 * WR));
    config.blockDim = dim3(WR * WK * 32);
    config.dynamicSmemBytes = smem;
    config.stream = c10::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute pdl_attr = {};
    if constexpr (CANONICAL && MT == 1 && XE == 2 && !M1_QKV) {
        pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        pdl_attr.val.programmaticStreamSerializationAllowed = 1;
        config.attrs = &pdl_attr;
        config.numAttrs = 1;
    }
    const cudaError_t e = cudaLaunchKernelEx(&config, kernel, static_cast<const uint4*>(w.data_ptr()), static_cast<const uint32_t*>(esc.data_ptr()), static_cast<const bf16*>(x.data_ptr()),
                                             static_cast<bf16*>(out.data_ptr()), m, n, float(scale), 0x38383838u);
    if (e != cudaSuccess) throw std::runtime_error("gv: launch failed: " + std::to_string((int)e));
}

void gv_run(at::Tensor x, at::Tensor w, at::Tensor esc, at::Tensor out, int64_t which, double scale) {
#if defined(GV_WK8_REG72_ONLY)
    TORCH_CHECK(false, "WK8-only module has no packed projection routes");
#else
    switch (which) {
//GV_DISPATCH
    }
#endif
}

// Canonical BF16 shares the selected MMA tile, X schedule and reduction.
// Only its lossless weight fetch differs; larger token counts keep stock GEMM.
void gv_run_canonical(at::Tensor x, at::Tensor w, at::Tensor out, int64_t which) {
#if defined(GV_WK8_REG72_ONLY)
    TORCH_CHECK(which == 2 && out.size(1) == 4096, "WK8 route requires M1 pooler");
    gv_launch<2,8,16,1,1,0,2,1,1,2,true>(x,w,w,out,1.0);
    return;
#else
    switch (which) {
    case 2: TORCH_CHECK(out.size(1) == 4096, "Pooler route requires N4096");
            gv_launch<2,16,8,1,1,0,2,1,1,2,true>(x,w,w,out,1.0); return;
    case 3: gv_launch<2,16,8,1,1,0,2,1,1,0,true>(x,w,w,out,1.0); return;
    case 4: gv_launch<2,16,8,1,1,0,2,1,1,1,true>(x,w,w,out,1.0); return;
    case 5: gv_launch<2,16,8,2,1,0,1,1,1,0,true>(x,w,w,out,1.0); return;
    case 6: gv_launch<2,16,8,2,1,0,1,1,1,1,true>(x,w,w,out,1.0); return;
    case 7: TORCH_CHECK(out.size(1) == 2304, "M1 QKV route requires N2304");
            gv_launch<2,16,8,1,1,0,2,1,1,2,true,true>(x,w,w,out,1.0); return;
    }
    TORCH_CHECK(false, "Unsupported canonical GV route");
#endif
}
