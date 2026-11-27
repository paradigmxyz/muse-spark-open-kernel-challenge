// SPDX-License-Identifier: Apache-2.0
// K256 bank ABI; K128 compute stages; unweighted BF16 expert outputs.
#pragma once


#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr int kConsumers = 4;
constexpr int kSteps = 8;
constexpr int kChunkK = 16 * kSteps;
constexpr int kCodeBytes = kConsumers * kSteps * 32 * 4;
constexpr int kScaleBytes = kConsumers * 256;
constexpr int kBankPiece = 9216;
constexpr int kBankWarp = 2304;
constexpr int kBankRowBytes = 16 * kBankPiece;
constexpr int kChunkBytes = kCodeBytes + kScaleBytes;
// A K128 stage's W per row block: each consumer warp's 1024 code bytes, then its 256 scale bytes.
constexpr int kWarpSlot = kChunkBytes / kConsumers;
constexpr int kExperts = 32;
constexpr int kWidth = 4096;
constexpr int kChunks = kWidth / kChunkK;
// off[kNextItem + MODE - 1]: gemm MODE's next unclaimed item, zeroed by the route kernels.
constexpr int kNextItem = kExperts + 2;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}"
                 :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
                 " mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}"
                 :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}

// Programmatic dependent launch: wait for the grid before this one (all of its memory), or let
// the grid after this one start launching. Both do nothing in a grid launched without it.
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}


// a * (s's low half in both halves) or (its high half in both); ptxas folds the splat into
// HMUL2's .H0_H0 / .H1_H1 operand.
template <int HI>
__device__ __forceinline__ uint32_t mul_splat(uint32_t a, uint32_t s) {
    const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
    const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                     HI ? __high2bfloat162(sv) : __low2bfloat162(sv));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Restore the decoder's 2^-8 before Marlin's BF16 accumulator rounding.
__device__ __forceinline__ __nv_bfloat162 scale_expert_pair(float lo, float hi, __nv_bfloat162 global_scale) {
    const __nv_bfloat162 rounded = __floats2bfloat162_rn(256.f * lo, 256.f * hi);
    return __hmul2(rounded, global_scale);
}

// Hopper's filtered silu_and_mul uses fast math for activation. Keep its FTZ
// and approximate division local because the FP4 decoder uses tiny BF16 values.
__device__ __forceinline__ __nv_bfloat16 prefill_silu_mul(__nv_bfloat162 gate_up) {
    const float gate = __low2float(gate_up);
    const float up = __high2float(gate_up);
    float result;
    asm("{ .reg .f32 v; "
        "mul.ftz.f32 v, %1, 0fBFB8AA3B; "  // -log2(e)
        "ex2.approx.ftz.f32 v, v; "
        "add.ftz.f32 v, v, 0f3F800000; "
        "div.approx.ftz.f32 v, %1, v; "
        "mul.ftz.f32 %0, %2, v; }"
        : "=f"(result) : "f"(gate), "f"(up));
    return __float2bfloat16_rn(result);
}

template <int N>
struct Int {
    static constexpr int value = N;
};

// The bf16x2 2^118 * scale of one step's rows gid and gid + 8, from the E4M3 bytes 0, 1 (even
// step) or 2, 3 (odd) of w.
__device__ __forceinline__ uint32_t scale_pair(uint32_t w, int odd) {
    const uint32_t pair = (w >> (odd ? 16 : 0)) & 0xffff;
#if __CUDA_ARCH__ >= 890
    // Every finite E4M3 value is exactly representable as normal FP16 or zero.
    // Convert both values together, then shift the exponent and mantissa bits
    // to BF16 * 2^118. The packed mask retains both signs of zero exactly.
    uint32_t h;
    asm("{ .reg .b16 p; mov.b32 {p, _}, %1; cvt.rn.f16x2.e4m3x2 %0, p; }"
        : "=r"(h) : "r"(pair));
    const uint32_t mag = h & 0x7fff7fffu;
    const uint32_t nonzero = (mag + 0x7fff7fffu) & 0x80008000u;
    const uint32_t keep = nonzero - (nonzero >> 15);
    return (((mag >> 3) + 0x73007300u) & keep) | (h & 0x80008000u);
#else
    const auto scaled = [](uint32_t c) {
        const uint32_t mag = c & 127;
        uint32_t bits = 0x7700 + 16 * mag;
        if (mag < 8) bits = __float_as_uint(__uint2float_rn(mag) * 0x1p109f) >> 16;
        return bits | ((c & 128) << 8);
    };
    return scaled(pair & 255) | (scaled(pair >> 8) << 16);
#endif
}

// One lane's 8 codes (see pack_expert: pairs at q, ror 3, ror 6, and the last pair spread by a
// multiply) times its rows' scale_pair s: the A fragment of value * scale * 2^-8.
__device__ __forceinline__ uint4 decode_fp4(uint32_t q, uint32_t s) {
    constexpr uint32_t kMask = 0x81C081C0u;
    uint4 a;
    a.x = mul_splat<0>(q & kMask, s);
    a.y = mul_splat<1>(__funnelshift_r(q, q, 3) & kMask, s);
    a.z = mul_splat<0>(__funnelshift_r(q, q, 6) & kMask, s);
    a.w = mul_splat<1>(((q & 0x001B001Bu) * 0x8A0u) & kMask, s);
    return a;
}

// wgmma m64nNk16 accumulating into d's N / 2 floats: A from registers (mma.m16n8k16's A fragment
// of the warp's 16 rows), B by its shared memory descriptor.
template <int N>
__device__ void wgmma_rs(float* d, const uint4& a, uint64_t desc);
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <>
__device__ __forceinline__ void wgmma_rs<16>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %13, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},"
                 " {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<32>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
                 " {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<48>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %29, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18"
        ",%19,%20,%21,%22,%23},"
                 " {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<64>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18"
        ",%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
                 " {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<80>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %45, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18"
        ",%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},"
                 " {%40,%41,%42,%43}, %44, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<96>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %53, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18"
        ",%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},"
                 " {%48,%49,%50,%51}, %52, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                      "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<112>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %61, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%1"
        "8,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%4"
        "8,%49,%50,%51,%52,%53,%54,%55},"
                 " {%56,%57,%58,%59}, %60, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                      "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
                      "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<128>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %69, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%1"
        "8,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%4"
        "8,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
                 " {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                      "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
                      "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]),
                      "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<144>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %77, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%1"
        "8,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%4"
        "8,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71},"
                 " {%72,%73,%74,%75}, %76, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                      "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
                      "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]),
                      "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
                      "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<160>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %85, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%1"
        "8,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%4"
        "8,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%7"
        "8,%79},"
                 " {%80,%81,%82,%83}, %84, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                      "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
                      "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]),
                      "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
                      "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
                      "+f"(d[79])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<176>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %93, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%1"
        "8,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%4"
        "8,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%7"
        "8,%79,%80,%81,%82,%83,%84,%85,%86,%87},"
                 " {%88,%89,%90,%91}, %92, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                      "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
                      "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]),
                      "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
                      "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
                      "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]),
                      "+f"(d[86]), "+f"(d[87])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <>
__device__ __forceinline__ void wgmma_rs<192>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %101, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%1"
        "8,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%4"
        "8,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%7"
        "8,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95},"
                 " {%96,%97,%98,%99}, %100, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                      "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
                      "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]),
                      "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
                      "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
                      "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]),
                      "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]),
                      "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <> __device__ __forceinline__ void wgmma_rs<208>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %109, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%1"
        "8,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%4"
        "8,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%7"
        "8,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103},"
                 " {%104,%105,%106,%107}, %108, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                      "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
                      "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]),
                      "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
                      "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
                      "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]),
                      "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]),
                      "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
                      "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}

template <> __device__ __forceinline__ void wgmma_rs<224>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %117, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%1"
        "8,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%4"
        "8,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%7"
        "8,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106"
        ",%107,%108,%109,%110,%111},"
                 " {%112,%113,%114,%115}, %116, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                      "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
                      "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]),
                      "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
                      "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
                      "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]),
                      "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]),
                      "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
                      "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]),
                      "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}

template <> __device__ __forceinline__ void wgmma_rs<240>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %125, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n240k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%1"
        "8,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%4"
        "8,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%7"
        "8,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106"
        ",%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119},"
                 " {%120,%121,%122,%123}, %124, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                      "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
                      "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]),
                      "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
                      "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
                      "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]),
                      "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]),
                      "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
                      "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]),
                      "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]),
                      "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}

template <> __device__ __forceinline__ void wgmma_rs<256>(float* d, const uint4& a, uint64_t desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %133, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%1"
        "8,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%4"
        "8,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%7"
        "8,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106"
        ",%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},"
                 " {%128,%129,%130,%131}, %132, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
                      "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]),
                      "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                      "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
                      "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]),
                      "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
                      "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
                      "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]),
                      "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]),
                      "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
                      "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]),
                      "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]),
                      "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]),
                      "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
#endif

__global__ void route_kernel(const int* __restrict__ topk_ids, int m, int local_start, int* cnt, int* off,
                             int* pair_slot, int* tok_pair) {
    __shared__ int s_cnt[kExperts], s_off[kExperts + 1];
    if (threadIdx.x < kExperts) s_cnt[threadIdx.x] = 0;
    __syncthreads();
    // tok_pair first holds each local slot's position within its expert.
    for (int i = threadIdx.x; i < 8 * m; i += blockDim.x) {
        const int e = topk_ids[i] - local_start;
        tok_pair[i] = e >= 0 && e < kExperts ? atomicAdd(&s_cnt[e], 1) : -1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < kExperts; ++e) s_off[e] = acc, acc += s_cnt[e];
        s_off[kExperts] = acc;
    }
    __syncthreads();
    if (threadIdx.x <= kExperts) {
        off[threadIdx.x] = s_off[threadIdx.x];
        if (threadIdx.x < kExperts) cnt[threadIdx.x] = s_cnt[threadIdx.x];
        if (threadIdx.x < 2) off[kNextItem + threadIdx.x] = 0;
    }
    for (int i = threadIdx.x; i < 8 * m; i += blockDim.x) {
        const int e = topk_ids[i] - local_start;
        if (e >= 0 && e < kExperts) {
            const int p = s_off[e] + tok_pair[i];
            tok_pair[i] = p;
            pair_slot[p] = i;

        }
    }
}

// Independent chunks count routes locally. Each scatter CTA recomputes the
// small global prefix table, avoiding global atomics or inter-CTA polling.
constexpr int kRouteChunk = 1024;

__global__ void route_count_kernel(const int* __restrict__ topk_ids, int m, int local_start,
                                   int* __restrict__ histogram, int* __restrict__ tok_pair) {
    __shared__ int counts[kExperts];
    if (threadIdx.x < kExperts) counts[threadIdx.x] = 0;
    __syncthreads();
    const int begin = blockIdx.x * kRouteChunk;
    const int end = min(begin + kRouteChunk, 8 * m);
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const int e = topk_ids[i] - local_start;
        tok_pair[i] = e >= 0 && e < kExperts ? atomicAdd(counts + e, 1) : -1;
    }
    __syncthreads();
    if (threadIdx.x < kExperts)
        histogram[blockIdx.x * kExperts + threadIdx.x] = counts[threadIdx.x];
}

__global__ void route_scatter_kernel(const int* __restrict__ topk_ids, int m, int local_start,
                                     const int* __restrict__ histogram, int* __restrict__ cnt,
                                     int* __restrict__ off, int* __restrict__ pair_slot,
                                     int* __restrict__ tok_pair) {
    __shared__ int base[kExperts];
    if (threadIdx.x < kExperts) {
        const int e = threadIdx.x;
        int total = 0, before = 0;
        for (int chunk = 0; chunk < gridDim.x; ++chunk) {
            const int c = histogram[chunk * kExperts + e];
            total += c;
            if (chunk < blockIdx.x) before += c;
        }
        int prefix = total;
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(~0u, prefix, d);
            if (e >= d) prefix += v;
        }
        base[e] = prefix - total + before;
        if (blockIdx.x == 0) {
            cnt[e] = total;
            off[e] = prefix - total;
            if (e == kExperts - 1) off[kExperts] = prefix;
            if (e < 2) off[kNextItem + e] = 0;
        }
    }
    __syncthreads();
    const int begin = blockIdx.x * kRouteChunk;
    const int end = min(begin + kRouteChunk, 8 * m);
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const int e = topk_ids[i] - local_start;
        if (e >= 0 && e < kExperts) {
            const int p = base[e] + tok_pair[i];
            tok_pair[i] = p;
            pair_slot[p] = i;

        }
    }
}

// MODE 1: gemm1 (W13, 32 outputs per item, x = hidden rows of the pairs' tokens, SwiGLU to inter).
// MODE 2: gemm2 (W2, 64 outputs per item, x = inter rows of the pairs, y and its sums of squares).
// A stage holds a unit of CPS consecutive chunks of an item, which lie side by side in W, and
// their columns of x. A CTA claims one item at a time from off[kNextItem + MODE - 1], the experts
// with the most pairs first (ties by index). An item is RB neighbouring row blocks: a
// stage holds each block's chunk of the same columns and one copy of x's, which every block's
// wgmma reads, the 4 consumer warps a warpgroup. The consumers are the first warps, so that they
// make whole warpgroups, and the last one streams. Below MT32 an item is 4 row blocks, 2 a warpgroup,
// and a stage holds each block's whole K256 piece as the bank has it (CPS 2: one bulk copy a block).
template <int MODE, int MT, int CPS, int RB, int WG>
__global__ void __launch_bounds__(384, 1)
gemm_kernel(const char* __restrict__ w, const float* __restrict__ gscale, const __nv_bfloat16* __restrict__ x,
            __nv_bfloat16* __restrict__ out, const int* __restrict__ cnt, const int* __restrict__ off,
            const int* __restrict__ pair_slot, int* __restrict__ next_item) {
    static_assert((MT == 32 ? CPS == 1 && RB == 2 : CPS == 2 && RB == 4) && WG == 1);
    constexpr int stages = MT == 16 ? 2 : 3;
    constexpr int kRowGroups = 2;
    constexpr int CRB = RB / kRowGroups;
    static_assert(RB % kRowGroups == 0 && (kRowGroups == 1 || WG == 1));
    constexpr int kCWarps = kConsumers * kRowGroups;
    constexpr int kTile = 8 * MT;
    constexpr int kRowBlocks = MODE == 1 ? kWidth / 32 : kWidth / 64, kBlocks = kRowBlocks / RB;
    constexpr int kUnits = kChunks / CPS, kUnitBytes = CPS == 2 ? kBankPiece : kChunkBytes, kWBytes = RB * kUnitBytes;
    // A stage's x: for each of its chunks, the tile's rows in core matrices (wgmma's no-swizzle
    // K-major B): 8 tokens by 8 columns in 128 contiguous bytes, the one of token group g and
    // column group h at byte (16 g + h) * 128; inter is kept in this layout too (see scratch).
    constexpr int kXBytes = kTile * 2 * kChunkK;
    constexpr int kStage = kWBytes + CPS * kXBytes;
    extern __shared__ __align__(128) char smem[];
    __shared__ int item_end[kExperts], tile_end[kExperts], s_cnt[kExperts], s_off[kExperts], by_load[kExperts];
    // The item each stage holds (-1 after the last) and its walk: e, n_tok, p0, blk, tid.
    __shared__ int stage_item[stages][6];
    __shared__ float s_gs[kExperts];
    char* ring = smem;
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + stages * kStage);
    uint64_t* empty = full + stages;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // gemm1 reads route's output from here on, so gemm2 launches only once route is done; gemm2
    // reads route's output early too, and waits for gemm1 only where it loads inter.
    if constexpr (MODE == 1) pdl_wait();
    pdl_trigger();
    // Route's counts and offsets and the global scales, read once into shared memory: every item
    // and epilogue looks them up.
    if (warp == 0) {
        const int c = cnt[lane];
        s_cnt[lane] = c, s_off[lane] = off[lane], s_gs[lane] = gscale[lane];
        const int own = (c + kTile - 1) / kTile;
        int tiles = own;
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(~0u, tiles, d);
            if (lane >= d) tiles += v;
        }
        tile_end[lane] = tiles;
        int rank = 0;
        for (int j = 0; j < kExperts; ++j) {
            const int cj = __shfl_sync(~0u, c, j);
            rank += cj > c || (cj == c && j < lane);
        }
        by_load[rank] = lane;
        __syncwarp();
        int items = __shfl_sync(~0u, own, by_load[lane]) * kBlocks;
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(~0u, items, d);
            if (lane >= d) items += v;
        }
        item_end[lane] = items;
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < stages; ++s) {
            // The expect_tx of W's bulk copies and of x's.
            mbar_init(&full[s], 2);
            mbar_init(&empty[s], kCWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int total = item_end[kExperts - 1];

    // The producer's walk over items, passed to the consumers with the stages: expert e, its tile
    // (pairs p0.. p0 + n_tok, tile tid of all the experts' tiles) and block.
    auto item = [&](int i, int& e, int& n_tok, int& p0, int& blk, int& tid) {
        int r = 0;
        while (item_end[r] <= i) ++r;
        e = by_load[r];
        const int local = i - (r ? item_end[r - 1] : 0), tile = local / kBlocks;
        blk = local % kBlocks;
        p0 = s_off[e] + tile * kTile;
        n_tok = min(kTile, s_cnt[e] - tile * kTile);
        tid = (e ? tile_end[e - 1] : 0) + tile;
    };

    if (warp >= kCWarps) {
        // Three groups. MT32: >=160 initial -> 24/224/224; below: 168 initial -> 40/232/232.
        if constexpr (MT == 32) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
        else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (warp != kCWarps) return;
        if constexpr (MT == 32) { if (lane != 0) return; }
        // SF are strided within a K128 half. Copy the full SF tile and select at LDS.
        auto load_w = [&](char* stage, uint64_t* bar, const char* src, int half) {
            if (lane == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(smem_u32(bar)), "r"(kWBytes) : "memory");
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
                    for (int ww = 0; ww < 4; ++ww) {
                        const char* in = src + int64_t(rb) * kBankRowBytes + ww * kBankWarp;
                        char* out = stage + rb * kUnitBytes + ww * kWarpSlot;
                        // The odd half's codes and the scales lie side by side: one copy.
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                                     " [%0], [%1], %2, [%3];"
                                     :: "r"(smem_u32(out)), "l"(in + half * 1024),
                                        "r"(half ? kWarpSlot : 1024), "r"(smem_u32(bar)) : "memory");
                        if (!half)
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                                         " [%0], [%1], %2, [%3];"
                                         :: "r"(smem_u32(out + 1024)), "l"(in + 2048),
                                            "r"(256), "r"(smem_u32(bar)) : "memory");
                    }
                }
            }
        };
        // CPS 2: each row block's piece as the bank has it, by one bulk copy.
        auto load_piece = [&](char* stage, uint64_t* bar, const char* src) {
            if (lane == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(smem_u32(bar)), "r"(kWBytes) : "memory");
#pragma unroll
                for (int rb = 0; rb < RB; ++rb)
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1], %2, [%3];"
                                 :: "r"(smem_u32(stage + rb * kUnitBytes)), "l"(src + int64_t(rb) * kBankRowBytes),
                                    "r"(kBankPiece), "r"(smem_u32(bar)) : "memory");
            }
        };
        // Only lane 0 is left in MT32's producer.
        constexpr unsigned kLanes = MT == 32 ? 1u : ~0u;
        auto claim = [&]() { return lane == 0 ? atomicAdd(next_item, 1) : 0; };
        // The item's walk goes to the consumers with its stages.
        auto post = [&](int st, int i, int e, int n_tok, int p0, int blk, int tid) {
            if (lane == 0) {
                int* f = stage_item[st];
                f[0] = i, f[1] = e, f[2] = n_tok, f[3] = p0, f[4] = blk, f[5] = tid;
            }
        };
        int i = __shfl_sync(kLanes, claim(), 0);
        // gemm2's W does not depend on gemm1: the first stages' W goes out before inter is ready.
        int ahead = 0;
        if constexpr (MODE == 2) {
            if (i < total) {
                int e, n_tok, p0, blk, tid;
                item(i, e, n_tok, p0, blk, tid);
                const char* src = w + ((int64_t)e * kRowBlocks + blk * RB) * kBankRowBytes;
                for (; ahead < stages; ++ahead) {
                    post(ahead, i, e, n_tok, p0, blk, tid);
                    if constexpr (CPS == 2) load_piece(ring + ahead * kStage, &full[ahead], src + ahead * kBankPiece);
                    else load_w(ring + ahead * kStage, &full[ahead], src + (ahead / 2) * kBankPiece, ahead & 1);
                }
            }
            pdl_wait();
        }
        int s = 0, round = 0, pos = 0;
        while (i < total) {
            int e, n_tok, p0, blk, tid, claimed = 0;
            item(i, e, n_tok, p0, blk, tid);
            const char* src = w + ((int64_t)e * kRowBlocks + blk * RB) * kBankRowBytes;
            for (int cc = 0; cc < kUnits; ++cc, ++pos) {
                // The next item is claimed while this one's last chunk loads.
                if (cc == kUnits - 1) claimed = claim();
                char* stage = ring + s * kStage;
                if (pos >= ahead) {
                    if (round > 0) mbar_wait(&empty[s], (round - 1) & 1);
                    post(s, i, e, n_tok, p0, blk, tid);
                    if constexpr (CPS == 2) load_piece(stage, &full[s], src + cc * kBankPiece);
                    else load_w(stage, &full[s], src + (cc / 2) * kBankPiece, cc & 1);
                }
                char* xs = stage + kWBytes;
                // gemm2's inter tile, or gemm1's x gathered alike, already in the stage's layout: the
                // rows of n_tok tokens of each chunk at once, whole groups of 8 in core matrices.
                constexpr int64_t kTileElems = (int64_t)kTile * kChunkK;
                const __nv_bfloat16* xr = x + ((int64_t)tid * kChunks + cc * CPS) * kTileElems;
                const int x_bytes = (n_tok + 7) / 8 * 8 * 2 * kChunkK;
                if (lane == 0) {
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                                 :: "r"(smem_u32(&full[s])), "r"(CPS * x_bytes) : "memory");
#pragma unroll
                    for (int j = 0; j < CPS; ++j)
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                                     " [%0], [%1], %2, [%3];"
                                     :: "r"(smem_u32(xs + j * kXBytes)), "l"(xr + j * kTileElems),
                                        "r"(x_bytes), "r"(smem_u32(&full[s])) : "memory");
                }
                if (++s == stages) s = 0, ++round;
            }
            i = __shfl_sync(kLanes, claimed, 0);
        }
        if (round > 0) mbar_wait(&empty[s], (round - 1) & 1);
        if (lane == 0) {
            stage_item[s][0] = -1;
            mbar_arrive(&full[s]);
            mbar_arrive(&full[s]);
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        return;
    }

    if constexpr (MT == 32) asm volatile("setmaxnreg.inc.sync.aligned.u32 224;" ::: "memory");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    // Consumer warp cw takes the 16 rows rg of W's chunks, of its group's row blocks.
    const int cw = warp, rg = cw % kConsumers, group = cw / kConsumers;
    const int gid = lane / 4, tig = lane % 4;
    int s = 0, round = 0;
    while (true) {
        mbar_wait(&full[s], round & 1);
        const int* f = stage_item[s];
        if (f[0] < 0) break;
        const int e = f[1], n_tok = f[2], p0 = f[3], blk = f[4], tid = f[5];
        // n8 tiles with tokens.
        const int nt = (n_tok + 7) / 8;
        // n8 tiles from kT on hold no tokens.
        auto finish = [&](float (&accs)[CRB][MT][4], const int kT) {
            const __nv_bfloat162 global_scale = __float2bfloat162_rn(s_gs[e]);
            if constexpr (MODE == 1) {
#pragma unroll
                for (int rb = 0; rb < CRB; ++rb) {
                    // inter in gemm2's x layout: tile, chunk of columns, then the core matrix (token / 8,
                    // column / 8) and its row and column.
                    const int r = (blk * RB + group * CRB + rb) * 32 + rg * 8 + gid;
                    __nv_bfloat16* o = out + ((int64_t)tid * kChunks + r / kChunkK) * kTile * kChunkK
                                       + r % kChunkK / 8 * 64 + r % 8;
#pragma unroll
                    for (int t = 0; t < MT; ++t)
#pragma unroll
                        for (int j = 0; j < 2 && t < kT; ++j) {
                            const int tok = 8 * t + 2 * tig + j;
                            const __nv_bfloat162 gate_up = scale_expert_pair(
                                accs[rb][t][j], accs[rb][t][2 + j], global_scale);
                            if (tok < n_tok) o[tok / 8 * (kChunkK / 8) * 64 + tok % 8 * 8] = prefill_silu_mul(gate_up);
                        }
                }
            } else {
#pragma unroll
                for (int rb = 0; rb < CRB; ++rb) {
                    const int r = (blk * RB + group * CRB + rb) * 64 + rg * 16 + gid;
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
#pragma unroll
                        for (int j = 0; j < 2 && t < kT; ++j) {
                            const int tok = 8 * t + 2 * tig + j;
                            if (tok < n_tok) {
                                const int slot = pair_slot[p0 + tok];
                                const __nv_bfloat162 down = scale_expert_pair(
                                    accs[rb][t][j], accs[rb][t][2 + j], global_scale);
                                out[int64_t(slot) * kWidth + r] = __low2bfloat16(down);
                                out[int64_t(slot) * kWidth + r + 8] = __high2bfloat16(down);
                            }
                        }
                    }
                }
            }
        };
        // NH pairs of n8 tiles hold tokens (the tile is sized for the largest experts, most items
        // have fewer): the item's stages run in a loop body per NH, free of branches, on its own
        // accumulators (ptxas serializes wgmma of different shapes on one array).
        auto run = [&](auto nh) {
            [[maybe_unused]] constexpr int NH = decltype(nh)::value;
            float accs[CRB][MT][4] = {};
            for (int cc = 0; cc < kUnits; ++cc) {
                if (cc) mbar_wait(&full[s], round & 1);
                const char* stage = ring + s * kStage;
                const char* wstage = stage + group * CRB * kUnitBytes;
#pragma unroll
                for (int h = 0; h < CPS; ++h) {
                    const int bank_half = CPS == 2 ? h : cc & 1;
                    // Each step's B once for all the row blocks.
                    const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(stage + kWBytes + h * kXBytes);
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
                    if constexpr (WG == 1) {
                        // Each four-step batch has distinct A registers. Decode
                        // the next batch while the preceding WGMMA group runs;
                        // neither A nor shared X is reused until the final wait.
                        const uint64_t desc = (uint64_t)((smem_u32(xs) & 0x3ffff) >> 4)
                            | (uint64_t)(128 >> 4) << 16
                            | (uint64_t)((16 * kChunkK) >> 4) << 32;
                        uint32_t scale_even[CRB], scale_odd[CRB];
                        uint4 a[kSteps][CRB];
#pragma unroll
                        for (int g = 0; g < kSteps / 4; ++g) {
                            uint4 q[CRB];
#pragma unroll
                            for (int rb = 0; rb < CRB; ++rb) {
                                // CPS 2: warp rg's codes of this half and its rows' scales in the piece.
                                q[rb] = CPS == 2 ? reinterpret_cast<const uint4*>(wstage + rb * kUnitBytes + rg * kBankWarp + h * 1024)[g * 32 + lane]
                                                 : reinterpret_cast<const uint4*>(wstage + rb * kChunkBytes + rg * kWarpSlot)[g * 32 + lane];
                                if (g % 2 == 0) {
                                    const uint32_t sw = CPS == 2
                                        ? reinterpret_cast<const uint32_t*>(wstage + rb * kUnitBytes + rg * kBankWarp + 2048)[gid * 8 + h * 4 + tig]
                                        : reinterpret_cast<const uint32_t*>(wstage + rb * kChunkBytes + rg * kWarpSlot + 1024)
                                        [gid * 8 + bank_half * 4 + tig];
                                    scale_even[rb] = scale_pair(sw, 0);
                                    scale_odd[rb] = scale_pair(sw, 1);
                                }
                            }
#pragma unroll
                            for (int u = 0; u < 4; ++u)
#pragma unroll
                                for (int rb = 0; rb < CRB; ++rb) {
                                    const uint32_t scale = __shfl_sync(~0u, u & 1 ? scale_odd[rb] : scale_even[rb],
                                                                       2 * (g & 1) + u / 2, 4);
                                    a[4 * g + u][rb] = decode_fp4(word(q[rb], u), scale);
                                }
                            // Compiler operand fences, as in CuTe's warpgroup_fence_operand.
#pragma unroll
                            for (int u = 0; u < 4; ++u)
#pragma unroll
                                for (int rb = 0; rb < CRB; ++rb)
                                    asm volatile("" : "+r"(a[4 * g + u][rb].x), "+r"(a[4 * g + u][rb].y),
                                                      "+r"(a[4 * g + u][rb].z), "+r"(a[4 * g + u][rb].w) :: "memory");
                            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
                            for (int u = 0; u < 4; ++u)
#pragma unroll
                                for (int rb = 0; rb < CRB; ++rb)
                                    wgmma_rs<16 * NH>(&accs[rb][0][0], a[4 * g + u][rb], desc + 16 * (4 * g + u));
                            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                        }
                        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
                        for (int step = 0; step < kSteps; ++step)
#pragma unroll
                            for (int rb = 0; rb < CRB; ++rb)
                                asm volatile("" : "+r"(a[step][rb].x), "+r"(a[step][rb].y),
                                                  "+r"(a[step][rb].z), "+r"(a[step][rb].w) :: "memory");
                    }
#endif
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(&empty[s]);
                if (++s == stages) s = 0, ++round;
            }
            finish(accs, 2 * NH);
        };
        // Branches, not a jump table, for the register-input wgmma check's walk.
        const int nh = (nt + 1) / 2;
        if (nh <= 1) run(Int<1>{});
        else if (nh == 2) run(Int<2>{});
        else if (nh == 3) run(Int<3>{});
        else if constexpr (MT == 8) run(Int<4>{});
        else if (nh == 4) run(Int<4>{});
        else if (nh == 5) run(Int<5>{});
        else if (nh == 6) run(Int<6>{});
        else if (nh == 7) run(Int<7>{});
        else if constexpr (MT == 16) run(Int<8>{});
        else if (nh == 8) run(Int<8>{});
        else if (nh == 9) run(Int<9>{});
        else if (nh == 10) run(Int<10>{});
        else if (nh == 11) run(Int<11>{});
        else if (nh == 12) run(Int<12>{});
        else if (nh == 13) run(Int<13>{});
        else if (nh == 14) run(Int<14>{});
        else if (nh == 15) run(Int<15>{});
        else run(Int<16>{});
    }
}

// gemm1's x: each pair's row of x in gemm2's x layout (see scratch), so that gemm1
// loads a stage's x by one bulk copy as gemm2 loads inter.
__global__ void gather_grouped_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ cnt,
                              const int* __restrict__ off, const int* __restrict__ pair_slot, int tile, bool core,
                              __nv_bfloat16* __restrict__ xg) {
    pdl_wait();
    pdl_trigger();
    __shared__ int counts[32], offsets[32], group_end[32], tile_end[32];
    __shared__ int s_tid, s_row, s_n, rows[8];
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x, c = cnt[lane], o = off[lane];
        counts[lane] = c;
        offsets[lane] = o;
        int groups = (c + 7) / 8;
        int tiles = (c + tile - 1) / tile;
        for (int d = 1; d < 32; d <<= 1) {
            const int vg = __shfl_up_sync(~0u, groups, d);
            const int vt = __shfl_up_sync(~0u, tiles, d);
            if (lane >= d) groups += vg, tiles += vt;
        }
        group_end[lane] = groups;
        tile_end[lane] = tiles;
    }
    __syncthreads();
    // One persistent CTA handles groups of eight consecutive routes. Neighboring
    // lanes write consecutive core-matrix vectors instead of striding by 128 B.
    for (int group = blockIdx.x; group < group_end[31]; group += gridDim.x) {
        if (threadIdx.x == 0) {
            int e = 0;
            while (group >= group_end[e]) ++e;
            const int r0 = 8 * (group - (e ? group_end[e - 1] : 0));
            s_tid = (e ? tile_end[e - 1] : 0) + r0 / tile;
            s_row = r0 % tile;
            s_n = min(8, counts[e] - r0);
#pragma unroll
            for (int r = 0; r < 8; ++r)
                rows[r] = r < s_n ? pair_slot[offsets[e] + r0 + r] / 8 : 0;
        }
        __syncthreads();
        for (int v = threadIdx.x; v < kWidth; v += blockDim.x) {
            const int r = v & 7, column = v >> 3;
            if (r < s_n) {
                const int chunk = column / (kChunkK / 8), col = column % (kChunkK / 8);
                const uint4 value = reinterpret_cast<const uint4*>(x)[(int64_t)rows[r] * (kWidth / 8) + column];
                const int row = s_row + r;
                if (core) {
                    const int64_t base = ((int64_t)s_tid * kChunks + chunk) * tile * kChunkK;
                    reinterpret_cast<uint4*>(xg + base)[(row / 8 * (kChunkK / 8) + col) * 8 + row % 8] = value;
                } else {
                    const int64_t at = ((int64_t)s_tid * kChunks + chunk) * tile + row;
                    reinterpret_cast<uint4*>(xg + at * (kChunkK + 8))[col] = value;
                }
            }
        }
        __syncthreads();
    }
}

// With pdl, the grid may start while the stream's previous one still runs: its pdl_wait stands
// for the dependency.
template <typename... Params, typename... Args>
int launch(bool pdl, void (*kernel)(Params...), int grid, int block, int smem, cudaStream_t stream,
           Args... args) {
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(block);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return static_cast<int>(cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...));
}

template <int MODE, int MT>
int launch_gemm(int grid, const void* w, const float* gs, const void* x, void* out, const int* cnt, const int* off,
                const int* pair_slot, int* next, cudaStream_t stream) {
    constexpr int CPS = MT == 32 ? 1 : 2, RB = 2 * CPS, WG = 1, stages = MT == 16 ? 2 : 3;
    constexpr int kThreads = 384;
    constexpr auto kernel = gemm_kernel<MODE, MT, CPS, RB, WG>;
    {
        static int launch_regs = 0;
        if (!launch_regs) {
            cudaFuncAttributes attrs;
            const int rc = cudaFuncGetAttributes(&attrs, kernel);
            if (rc) return rc;
            launch_regs = attrs.numRegs;
        }
        if (launch_regs < (MT == 32 ? 160 : 168)) return -3;
    }
    const int smem = stages * (RB * (CPS == 2 ? kBankPiece : kChunkBytes) + CPS * 8 * MT * 2 * kChunkK) + 16 * stages;
    static int smem_max = 0, smem_set = 0;
    if (!smem_max) {
        int device;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    }
    if (smem + 1024 > smem_max) return -2;
    if (smem > smem_set) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        smem_set = smem;
    }
    return launch(MODE == 2, kernel, grid, kThreads, smem, stream, w, gs, x, out, cnt, off, pair_slot, next);
}

// By the tile's n8 tiles: 8 up to 512 tokens, 16 up to 4096, 32 above.
template <int MODE>
int launch_mt(int mt, int grid, const void* w, const float* gs, const void* x, void* out, const int* cnt,
              int* off, const int* pair_slot, cudaStream_t stream) {
    int* next = off + kNextItem + MODE - 1;
    if (mt == 8) return launch_gemm<MODE, 8>(grid, w, gs, x, out, cnt, off, pair_slot, next, stream);
    if (mt == 16) return launch_gemm<MODE, 16>(grid, w, gs, x, out, cnt, off, pair_slot, next, stream);
    return launch_gemm<MODE, 32>(grid, w, gs, x, out, cnt, off, pair_slot, next, stream);
}

}  // namespace


extern "C" int prefill_moe_run(const void* w13, const void* w2, const float* gs13,
                             const float* gs2, const void* x, const int* expert_ids,
                             void* expert_out, void* inter, void* xg, int* route,
                             int* histogram, int m, int local_start, int sm_count, void* stream) {
    if (m < 1 || m > 16384 || local_start < 0 || sm_count < 1) return -1;
    const int mt = m <= 512 ? 8 : (m <= 4096 ? 16 : 32);
    const int grid = sm_count;
    const auto s = static_cast<cudaStream_t>(stream);
    int* cnt = route;
    int* off = route + 32;
    int* pair_slot = route + 72;
    int* tok_pair = pair_slot + 8 * m;
    int err = 0;
    if (m > 2048) {
        const int chunks = (8 * m + kRouteChunk - 1) / kRouteChunk;
        route_count_kernel<<<chunks, 256, 0, s>>>(expert_ids, m, local_start, histogram, tok_pair);
        err = static_cast<int>(cudaGetLastError());
        if (!err) {
            route_scatter_kernel<<<chunks, 256, 0, s>>>(expert_ids, m, local_start, histogram, cnt, off, pair_slot,
                                                        tok_pair);
            err = static_cast<int>(cudaGetLastError());
        }
    } else {
        route_kernel<<<1, 1024, 0, s>>>(expert_ids, m, local_start, cnt, off, pair_slot, tok_pair);
        err = static_cast<int>(cudaGetLastError());
    }
    if (!err) err = launch(false, gather_grouped_kernel, min(m + 31, 4 * grid), 256, 0, s,
                           x, cnt, off, pair_slot, 8 * mt, true, xg);
    if (!err) err = launch_mt<1>(mt, grid, w13, gs13, xg, inter, cnt, off, pair_slot, s);
    if (!err) err = launch_mt<2>(mt, grid, w2, gs2, inter, expert_out, cnt, off, pair_slot, s);
    return err;
}

#ifndef PREFILL_MOE_CORE_ONLY
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>

namespace sglang {

// expert_ids as the router gives them: local_start..local_start + 31 are the bank's experts;
// route[72 + 8 T + i] comes back as slot i's pair, negative on the other ranks' slots.
void muse_prefill_moe(tvm::ffi::TensorView w13, tvm::ffi::TensorView w2,
                    tvm::ffi::TensorView gs13, tvm::ffi::TensorView gs2,
                    tvm::ffi::TensorView x, tvm::ffi::TensorView expert_ids,
                    tvm::ffi::TensorView expert_out, tvm::ffi::TensorView inter,
                    tvm::ffi::TensorView xg, tvm::ffi::TensorView route,
                    tvm::ffi::TensorView histogram, int64_t local_start, int64_t sm_count) {
    using namespace host;
    SymbolicSize tokens{"tokens"}, scratch{"scratch"}, routes{"routes"}, hist{"hist"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({32, 128, 16, 9216}).with_dtype<uint8_t>().with_device(device).verify(w13);
    TensorMatcher({32, 64, 16, 9216}).with_dtype<uint8_t>().with_device(device).verify(w2);
    TensorMatcher({32}).with_dtype<fp32_t>().with_device(device).verify(gs13).verify(gs2);
    TensorMatcher({tokens, 4096}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({tokens, 8}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    TensorMatcher({tokens, 8, 4096}).with_dtype<bf16_t>().with_device(device).verify(expert_out);
    TensorMatcher({scratch}).with_dtype<bf16_t>().with_device(device).verify(inter).verify(xg);
    TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(route);
    TensorMatcher({hist}).with_dtype<int32_t>().with_device(device).verify(histogram);
    const int m = static_cast<int>(tokens.unwrap());
    const int mt = m <= 512 ? 8 : (m <= 4096 ? 16 : 32);
    RuntimeCheck(scratch.unwrap() >= (int64_t(8) * m + 32 * 8 * mt) * 4096, "prefill scratch too small");
    RuntimeCheck(routes.unwrap() >= 72 + 16 * m, "prefill route buffer too small");
    RuntimeCheck(hist.unwrap() >= 32 * ((m + 127) / 128), "prefill histogram too small");
    RuntimeCheck(0 <= local_start && local_start < (int64_t(1) << 30), "prefill MoE: local_start out of range");
    const auto dev = device.unwrap();
    void* stream = TVMFFIEnvGetStream(dev.device_type, dev.device_id);
    const int rc = prefill_moe_run(w13.data_ptr(), w2.data_ptr(),
        static_cast<const float*>(gs13.data_ptr()), static_cast<const float*>(gs2.data_ptr()),
        x.data_ptr(), static_cast<const int*>(expert_ids.data_ptr()), expert_out.data_ptr(),
        inter.data_ptr(), xg.data_ptr(), static_cast<int*>(route.data_ptr()),
        static_cast<int*>(histogram.data_ptr()), m, static_cast<int>(local_start),
        static_cast<int>(sm_count), stream);
    RuntimeCheck(rc == 0, "prefill MoE launch failed: ", rc);
}

}  // namespace sglang
#endif
