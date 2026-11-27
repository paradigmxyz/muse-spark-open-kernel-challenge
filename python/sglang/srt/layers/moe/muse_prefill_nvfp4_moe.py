"""Prefill-size NVFP4 routed experts for Muse Spark on SM90 (H100 / H200).

Large token counts (extend / prefill batches) run the public prefill-layer grouped expert kernel:
a gather into per-expert 256-row tiles, one persistent warp-specialized kernel for GEMM1 + SwiGLU
and GEMM2 (NVFP4 weights dequantized in registers as the wgmma A operand), and a combine kernel for
Muse's post-expert RMSNorm (weight-first, eps 1e-8) and the top-k weighted sum.

Memory: the kernel reads the SAME repacked weight copy as the decode kernel
(``MuseFastNvfp4MoE.packA/packB``) through 5-D TMA tensor maps, so no weight bytes are added
(12 tensor maps, 1.5 KB per layer). Per-call activations are transient (torch allocator), at most
``CHUNK_TOKENS`` tokens per launch.

Environment:
  SGLANG_MUSE_PREFILL_MOE=0                 disable (decode kernel at every size)
  SGLANG_MUSE_PREFILL_MOE_MIN_TOKENS=<n>    token count from which this path is used
"""
from __future__ import annotations
import hashlib
import logging
import os
import torch
import triton
import triton.language as tl
logger = logging.getLogger(__name__)
HIDDEN = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
MAX_PADDED_ROWS_PER_EXPERT = 256
MIN_TILE_ROWS = 32
MOE_TILE_SLACK = 64
FINE_MIN_T = 2048
MOE_ORDER = 1
FINE_SHIFT = 8
MOE_SMEM = 227 * 1024
CHUNK_TOKENS = 8192
DEFAULT_MIN_TOKENS = 385
COMBINE_PW_EARLY = tl.constexpr(False)
def env_enabled() -> bool:
    return os.environ.get("SGLANG_MUSE_PREFILL_MOE", "1") != "0"
def min_tokens() -> int:
    return int(os.environ.get("SGLANG_MUSE_PREFILL_MOE_MIN_TOKENS", str(DEFAULT_MIN_TOKENS)))
CUDA_SRC = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__
__device__ __forceinline__ void pdl_enter() {
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 asm volatile("griddepcontrol.wait;" ::: "memory");
}
#define MOE_ALLLANE_RELEASE 1
#define REL_LANES (MOE_ALLLANE_RELEASE ? 32 : 1)
namespace okc_moe {
constexpr int KS = 64;
constexpr int WBLK = 4608;
constexpr int MAX_STAGES = 24;
DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint32_t bar, uint32_t count) {
 asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEVI void mbar_inval(uint32_t bar) { asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(bar) : "memory"); }
DEVI float4 g1p4(const __nv_bfloat16* g) {
 const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
 const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
 const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
 return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
 asm volatile(
   "{\n.reg .pred P1;\nWAIT_%=:\n"
   "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
   "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
   "r"(parity)
   : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
 uint64_t state;
 asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
#define MOE_L2PF 1
#define MOE_L2PF_ALL 1
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
 asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
DEVI void rel_sync() {
}
DEVI void slot_proxy_fence() {
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
       "l"(src), "r"(bytes), "r"(bar)
       : "memory");
}
DEVI void tma5_g2s(uint32_t dst, const void* tmap, int c0, int c1, int c2, int c3, int c4, uint32_t bar) {
 asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
       ::"r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(bar)
       : "memory");
}
DEVI void tma5_prefetch(const void* tmap, int c0, int c1, int c2, int c3, int c4) {
 asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0, {%1, %2, %3, %4, %5}];"
       ::"l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4)
       : "memory");
}
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
 asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
 asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI float silu_fast(float x) {
 float t;
 asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
 return 0.5f * x * (1.f + t);
}
DEVI uint64_t desc_sw128(uint32_t saddr) {
 uint64_t d = 0;
 d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
 d |= (uint64_t)1 << 16;
 d |= (uint64_t)(1024 >> 4) << 32;
 d |= (uint64_t)1 << 62;
 return d;
}
template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
template <> DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <> DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
    "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <> DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, "
    "%49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
    "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
      "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <> DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, "
    "%49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, "
      "%105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
    "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
      "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]),
        "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
          "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]),
            "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <> DEVI void wgmma_rs<96>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
    "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <> DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, "
    "%49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
    "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
      "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]),
        "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <> DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, "
    "%49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
    "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
      "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]),
        "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
          "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <> DEVI void wgmma_rs<224>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, "
    "%49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]),
    "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
      "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]),
        "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
          "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
#define MOE_XPF256 0
#define MOE_XPFSMALL 0
#define MOE_FINE_MASK 6
DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
DEVI void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
       "{%0, %1, %2, %3};\n"
       : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
       : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
       : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI __nv_bfloat162 u32_bf162(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
#ifndef MOE_FAST_SCALE
#define MOE_FAST_SCALE 1
#endif
DEVI uint32_t scale_pair(uint32_t s2) {
#if MOE_FAST_SCALE
 return __byte_perm(s2, 0u, 0x4140) * 16u + 0x77807780u;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 uint32_t h2;
 asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));
 return ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
#endif
}
DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
#if MOE_FAST_SCALE
 return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
#else
 return scale_pair((w >> (16 * hi)) & 0xFFFF);
#endif
}
DEVI uint32_t opaque_zero() {
 uint32_t z;
 asm volatile("mov.u32 %0, 0;" : "=r"(z));
 return z;
}
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
 const __nv_bfloat162 s = u32_bf162(sb);
 const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
 constexpr uint32_t M = 0x81C081C0u;
 const uint32_t r0 = q & M;
 const uint32_t r1 = (q * m16) & M;
 const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
 const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
 a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
 a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
 a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
 a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}
struct Args {
 const uint8_t* wrep;
 const uint8_t* xt;
 const int4* tiles;
 const int* ntiles;
 const float* gscale;
 uint8_t* out;
 int NT;
 int smem_bytes;
 int* counter;
 int flags;
 const uint8_t* tmaps;
 uint32_t mul16, mul64;
};
#define MOE_OPAQUE_MUL 1
template <int N, bool GATED>
DEVI void consumer_tile(const Args& p, uint8_t* ring, uint32_t bars, int stride, int nst, int e, int row0,
            int ntile, int* done = nullptr) {
 const uint32_t zz_ = opaque_zero(), m16 = 16u + zz_, m64 = 64u + zz_;
 const int ctid = threadIdx.x - 128;
#define MOE_UNIFORM_WG 0
 const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;
 const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;
 const int lane = ctid & 31;
 const int g = lane >> 2, t = lane & 3;
 float acc[128];
#pragma unroll
 for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
 uint32_t afrag[2][4];
 int s = 0, prev_s = 0;
 uint32_t ph = 0;
 for (int ks = 0; ks < KS; ++ks) {
  mbar_wait(bars + 8 * s, ph);
  uint8_t* st = ring + s * stride;
  const uint4 wq = *reinterpret_cast<const uint4*>(st + N * 128 + ((wg * 4 + w) * 32 + lane) * 16);
  const uint2 sc = *reinterpret_cast<const uint2*>(st + N * 128 + 4096 + ((wg * 4 + w) * 8 + g) * 8);
  const uint64_t desc = desc_sw128(smem_u32(st));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
   const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
   const uint32_t sw = j < 2 ? sc.x : sc.y;
   convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
   wg_fence();
   wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
   wg_commit();
   wg_wait<1>();
  }
  if (ks > 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * MAX_STAGES + 8 * prev_s); }
  prev_s = s;
  if (++s == nst) { s = 0; ph ^= 1; }
 }
 wg_wait<0>();
 const float cs = p.gscale[e] * 128.f;
 named_bar_sync(1, 256);
 uint8_t* stg = ring;
 if constexpr (GATED) {
  const int q = wg * 4 + w;
#pragma unroll
  for (int jj = 0; jj < N / 8; ++jj) {
#pragma unroll
   for (int b = 0; b < 2; ++b) {
    const float gt = acc[4 * jj + b] * cs, up = acc[4 * jj + 2 + b] * cs;
    const float h = silu_fast(gt) * up;
    const int tok = 8 * jj + 2 * t + b;
    *reinterpret_cast<__nv_bfloat16*>(stg + tok * 128 + ((q ^ (tok & 7)) << 4) + g * 2) = __float2bfloat16_rn(h);
   }
  }
  named_bar_sync(1, 256);
  uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
  const uint4* src = reinterpret_cast<const uint4*>(stg);
  for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
  if (done) {
   __threadfence();
   named_bar_sync(1, 256);
   if (ctid == 0) atomicAdd(done, 1);
  }
 } else {
  const int c0 = (wg * 4 + w) * 16 + g;
#pragma unroll
  for (int jj = 0; jj < N / 8; ++jj) {
#pragma unroll
   for (int b = 0; b < 2; ++b) {
    const int tok = 8 * jj + 2 * t + b;
    __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tok * 272);
    r[c0] = __float2bfloat16_rn(acc[4 * jj + b] * cs);
    r[c0 + 8] = __float2bfloat16_rn(acc[4 * jj + 2 + b] * cs);
   }
  }
  named_bar_sync(1, 256);
  for (int i = ctid; i < N * 16; i += 256) {
   const int tok = i >> 4, c = i & 15;
   *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + tok) * 4096 + ntile * 128) * 2 + c * 16) =
     *reinterpret_cast<const uint4*>(stg + tok * 272 + c * 16);
  }
 }
}
template <bool GATED>
__global__ void __launch_bounds__(384, 1) moe_gemm_kernel(Args p) {
 extern __shared__ __align__(1024) uint8_t smem_raw[];
 const uint32_t raw = smem_u32(smem_raw);
 const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
 uint8_t* base = smem_raw + pad;
 const uint32_t bars = smem_u32(base);
 uint8_t* ring = base + 1024;
 const int ring_bytes = p.smem_bytes - 1024 - (int)pad;
 const int ntile = blockIdx.x;
 const int ntiles = *p.ntiles;
 if (threadIdx.x < 128) {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
  for (int tile = blockIdx.y; tile < ntiles; tile += gridDim.y) {
   const int4 ti = p.tiles[tile];
   const int e = ti.x, row0 = ti.y, n = ti.z;
   const int stride = (n * 128 + WBLK + 1023) & ~1023;
   int nst = ring_bytes / stride;
   nst = nst > MAX_STAGES ? MAX_STAGES : nst;
   if (threadIdx.x == 0) {
    for (int s = 0; s < nst; ++s) {
     mbar_init(bars + 8 * s, 1);
     mbar_init(bars + 8 * MAX_STAGES + 8 * s, 8 * REL_LANES);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
   }
   __syncthreads();
   const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
   const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
   const uint32_t xbytes = n * 128;
   if (threadIdx.x == 0) {
    for (int ks = 0; ks < KS; ++ks) {
     const int s = ks % nst;
     const uint32_t ph = (ks / nst) & 1;
     mbar_wait(bars + 8 * MAX_STAGES + 8 * s, ph ^ 1);
     slot_proxy_fence();
     const uint32_t full = bars + 8 * s;
     mbar_expect_tx(full, xbytes + WBLK);
     const uint32_t dst = smem_u32(ring + s * stride);
     bulk_g2s(dst, xsrc + (size_t)ks * xbytes, xbytes, full);
     bulk_g2s(dst + xbytes, wsrc + (size_t)ks * WBLK, WBLK, full);
    }
   }
   __syncthreads();
   if (threadIdx.x == 0) {
    for (int s = 0; s < nst; ++s) {
     mbar_inval(bars + 8 * s);
     mbar_inval(bars + 8 * MAX_STAGES + 8 * s);
    }
   }
   __syncthreads();
  }
 } else {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  for (int tile = blockIdx.y; tile < ntiles; tile += gridDim.y) {
   const int4 ti = p.tiles[tile];
   const int e = ti.x, row0 = ti.y, n = ti.z;
   const int stride = (n * 128 + WBLK + 1023) & ~1023;
   int nst = ring_bytes / stride;
   nst = nst > MAX_STAGES ? MAX_STAGES : nst;
   __syncthreads();
   switch (n) {
    case 32: consumer_tile<32, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
    case 64: consumer_tile<64, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
    case 128: consumer_tile<128, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
    case 160: consumer_tile<160, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
    case 192: consumer_tile<192, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
    default: consumer_tile<256, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
   }
   __syncthreads();
   __syncthreads();
  }
 }
}
constexpr int SLOT = 43008;
constexpr int NSLOT = 4;
constexpr int STG_BYTES = 45056;
#define MOE_KPS32 4
#define MOE_KPS64 2
#define MOE_KPS128 2
#define MOE_GROUP4_MAX 128
DEVI int kps_for(int n) { return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128)); }
static_assert(MOE_KPS32 * (32 * 128 + WBLK) <= SLOT && 64 % MOE_KPS32 == 0, "MOE_KPS32: stage does not fit a ring slot");
static_assert(MOE_KPS64 * (64 * 128 + WBLK) <= SLOT && 64 % MOE_KPS64 == 0, "MOE_KPS64: stage does not fit a ring slot");
static_assert(MOE_KPS128 * (128 * 128 + WBLK) <= SLOT && 64 % MOE_KPS128 == 0, "MOE_KPS128: stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {
 volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;
 const int n = *cnt;
 volatile long long* e = pubq + 4 * (n & 7);
 e[0] = (long long)dst;
 e[1] = (long long)done;
 reinterpret_cast<volatile int*>(e)[4] = kind;
 reinterpret_cast<volatile int*>(e)[5] = amount;
 reinterpret_cast<volatile int*>(e)[6] = row0;
 reinterpret_cast<volatile int*>(e)[7] = nreal;
 *cnt = n + 1;
 asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}
DEVI void wait_staging_free(volatile long long* pubq) {
 const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
 const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));
 while (true) {
  int f;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
  if (f >= n) break;
 }
}
#define MOE_CONS_FIRST 0
#define MOE_CB (MOE_CONS_FIRST ? 0 : 128)
#define MOE_PB (MOE_CONS_FIRST ? 256 : 0)
#define MOE_FUSED_THREADS (MOE_CONS_FIRST ? 320 : 384)
template <int N, int CB = 128>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
            int e, int row0, int ntile, bool GATED, int* done = nullptr, unsigned long long* t_mid = nullptr,
            volatile long long* pubq = nullptr, int nreal = 256) {
#define MOE_IMAD_MAXN 64
 const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
 const uint32_t m16 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;
 const uint32_t m64 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;
 constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
 constexpr int XB = N * 128;
 const int ctid = threadIdx.x - CB;
 const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;
 const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;
 const int lane = ctid & 31;
 const int g = lane >> 2, t = lane & 3;
#define MOE_G4_96 0
 constexpr bool GROUP4 = N <= MOE_GROUP4_MAX && (N != 96 || MOE_G4_96);
#define MOE_NACC2 1
#define MOE_NACC4 1
#define MOE_NACC4_MAXN 32
#define MOE_TRI 0
#define MOE_TRI_ARCH 1
 constexpr bool TRI = MOE_TRI && MOE_TRI_ARCH && MOE_NACC2 && GROUP4 && N == 32 && KPS == 4;
 constexpr int NACC = TRI ? 3 : ((GROUP4 && MOE_NACC2) ? ((MOE_NACC4 && N <= MOE_NACC4_MAXN) ? 4 : 2) : 1);
 float acc[128];
 float acc2[128];
 float acc3[128], acc4[128];
#pragma unroll
 for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
 for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
 for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
#pragma unroll
 for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;
#define MOE_SMALL_WAIT 1
 constexpr bool DEEP = GROUP4 && N == 32 && KPS == 4 && MOE_SMALL_WAIT > 1;
#define MOE_MMA32 0
 constexpr bool MMA32 = MOE_MMA32 && GROUP4 && !DEEP && N == 32;
 const int nblk = MMA32 ? min(4, max(1, (nreal + 7) >> 3)) : 4;
 constexpr int AFB = DEEP ? 4 : 2;
 uint32_t afrag[GROUP4 ? 4 * AFB : 2][4];
 int prev = -1;
 constexpr int WKS = 2048, SKS = 256;
 const int woff = wg * KPS * 2048 + (w * 32 + lane) * 16, soff = KPS * 4096 + wg * KPS * 256 + (w * 8 + g) * 8;
 mbar_wait(bars + 8 * slot, ph);
 uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
 uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
 constexpr bool XPF = N >= 160 ? MOE_XPF256 : MOE_XPFSMALL;
 if constexpr (TRI) {
  uint32_t af3[3][4][4];
  auto stage = [&]<int P>(int it) {
   uint8_t* st = ring + slot * SLOT;
   if (it > 0) {
    mbar_wait(bars + 8 * slot, ph);
    nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + woff);
    nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + soff);
   }
#pragma unroll
   for (int kk = 0; kk < 4; ++kk) {
    const int b = (P + kk) % 3;
    const uint4 wq = nwq;
    const uint2 sc = nsc;
    if (kk + 1 < 4) {
     nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WKS + woff);
     nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * SKS + soff);
    }
    const uint64_t desc = desc_sw128(smem_u32(st + kk * XB));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
     const uint32_t sw = j < 2 ? sc.x : sc.y;
     convert8(q, scale_pair_sel(sw, j & 1, m16), af3[b][j], m16, m64);
    }
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgmma_rs<N>(b == 0 ? acc : (b == 1 ? acc2 : acc3), af3[b][j], desc + 2 * j, 1);
    wg_commit();
    wg_wait<2>();
    if (kk == 1 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
   }
   prev = slot;
   if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  };
  for (int it = 0; it < KS / KPS; ++it) {
   const int ph3 = (it * 4) % 3;
   if (ph3 == 0) stage.template operator()<0>(it);
   else if (ph3 == 1) stage.template operator()<1>(it);
   else stage.template operator()<2>(it);
  }
  wg_wait<0>();
  rel_sync();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
 } else {
#define MOE_HOIST 1
 for (int it = 0; it < KS / KPS; ++it) {
  uint8_t* st = ring + slot * SLOT;
  const uint8_t* wbase = st + KPS * XB + woff;
  const uint8_t* sbase = st + KPS * XB + soff;
  const uint64_t dbase = desc_sw128(smem_u32(st));
  if (!XPF && it > 0) {
   mbar_wait(bars + 8 * slot, ph);
   nwq = *reinterpret_cast<const uint4*>(wbase);
   nsc = *reinterpret_cast<const uint2*>(sbase);
  }
#pragma unroll
  for (int kk = 0; kk < KPS; ++kk) {
   const uint4 wq = nwq;
   const uint2 sc = nsc;
   if (kk + 1 < KPS) {
    if (MOE_HOIST) {
     nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WKS);
     nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * SKS);
    } else {
     nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WKS + woff);
     nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * SKS + soff);
    }
   } else if (XPF && it + 1 < KS / KPS) {
    const int ns = slot + 1 == NSLOT ? 0 : slot + 1;
    mbar_wait(bars + 8 * ns, slot + 1 == NSLOT ? ph ^ 1 : ph);
    nwq = *reinterpret_cast<const uint4*>(ring + ns * SLOT + KPS * XB + woff);
    nsc = *reinterpret_cast<const uint2*>(ring + ns * SLOT + KPS * XB + soff);
   }
   uint8_t* xs = st + kk * XB;
   const uint64_t desc = MOE_HOIST ? dbase + (uint64_t)((kk * XB) >> 4) : desc_sw128(smem_u32(xs));
   if constexpr (GROUP4) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
     const uint32_t sw = j < 2 ? sc.x : sc.y;
     convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(DEEP ? kk : (kk & 1)) * 4 + j], m16, m64);
    }
    if constexpr (MMA32) {
     const uint32_t xbase = smem_u32(st + kk * XB);
#pragma unroll
     for (int j = 0; j < 4; ++j) {
      float* ca = (NACC > 1 && (j & 1)) ? acc2 : acc;
#pragma unroll
      for (int q2 = 0; q2 < 2; ++q2) {
       if (2 * q2 < nblk) {
        const int mrow = 8 * (2 * q2 + (lane >> 4)) + (lane & 7);
        const int chunk = (2 * j + ((lane >> 3) & 1)) ^ (lane & 7);
        uint32_t bfr[4];
        ldsm_x4(bfr, xbase + mrow * 128 + (chunk << 4));
        mma16816(ca + 8 * q2, afrag[(kk & 1) * 4 + j], bfr[0], bfr[1]);
        if (2 * q2 + 1 < nblk) mma16816(ca + 8 * q2 + 4, afrag[(kk & 1) * 4 + j], bfr[2], bfr[3]);
       }
      }
     }
     if (kk == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
    } else {
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j)
     wgmma_rs<N>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
               : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
           afrag[(DEEP ? kk : (kk & 1)) * 4 + j], desc + 2 * j, 1);
    wg_commit();
    if constexpr (DEEP) {
     wg_wait<MOE_SMALL_WAIT>();
     if (kk == MOE_SMALL_WAIT - 1 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
    } else {
     wg_wait<1>();
     if (kk == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
    }
    }
   } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
     const uint32_t sw = j < 2 ? sc.x : sc.y;
     convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
     wg_fence();
     wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
     wg_commit();
     wg_wait<1>();
     if (kk == 0 && j == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
    }
   }
  }
  prev = slot;
  if (++slot == NSLOT) { slot = 0; ph ^= 1; }
 }
 wg_wait<0>();
 rel_sync();
 if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
 }
 if (t_mid) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  *t_mid = t;
 }
 if constexpr (NACC > 3) {
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
 } else if constexpr (NACC > 2) {
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc2[i]) + acc3[i];
 } else if constexpr (NACC > 1) {
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
 }
 const float cs = p.gscale[e] * 128.f;
 if (pubq && ctid == 0) wait_staging_free(pubq);
 named_bar_sync(1, 256);
 if (GATED) {
  const int q = wg * 4 + w;
#pragma unroll
  for (int j4 = 0; j4 < N / 32; ++j4) {
   uint32_t r[4];
#pragma unroll
   for (int u = 0; u < 4; ++u) {
    const int jj = 4 * j4 + u;
    const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);
    const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);
    r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
   }
   const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
   const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
   asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
         "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
  }
  if (pubq) {
   asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
   named_bar_sync(1, 256);
   if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
  } else {
   named_bar_sync(1, 256);
   uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
   const uint4* src = reinterpret_cast<const uint4*>(stg);
   for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
   if (done) {
    __threadfence();
    named_bar_sync(1, 256);
    if (ctid == 0) atomicAdd(done, 1);
   }
  }
 } else {
  const int c0 = (wg * 4 + w) * 16 + g;
  auto gemm2_half = [&]<int half, int NJ>() {
   if (half) named_bar_sync(1, 256);
   if constexpr (NJ >= 2) {
#pragma unroll
    for (int j2 = 0; j2 < NJ / 2; ++j2) {
     uint32_t r[4];
#pragma unroll
     for (int u = 0; u < 2; ++u) {
      const int ai = 4 * (2 * j2 + u + half * 16);
      r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));
      r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));
     }
     const int m = lane >> 3, rr = lane & 7;
     const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
     const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
     asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
           "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
   } else {
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
     for (int b = 0; b < 2; ++b) {
      const int tl = 8 * jj + 2 * t + b;
      const int ai = 4 * (jj + half * 16) + b;
      __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
      r[c0] = __float2bfloat16_rn(acc[ai] * cs);
      r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);
     }
    }
   }
   constexpr int ntok = 8 * NJ;
   if (pubq && half == (N > 128 ? 1 : 0)) {
    named_bar_sync(1, 256);
    if (ctid == 0)
     enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1, ntok, row0, nreal);
   } else {
    named_bar_sync(1, 256);
    for (int i = ctid; i < ntok * 16; i += 256) {
     const int tl = i >> 4, c = i & 15;
     *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
       *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
    }
   }
  };
  gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
  if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();
 }
}
template <bool GATED>
__global__ void __launch_bounds__(384, 1) moe_gemm_persistent(Args p) {
 extern __shared__ __align__(1024) uint8_t smem_raw[];
 const uint32_t raw = smem_u32(smem_raw);
 const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
 uint8_t* base = smem_raw + pad;
 const uint32_t bars = smem_u32(base);
 const uint32_t ibar = bars + 16 * NSLOT;
 volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
 uint8_t* ring = base + 1024;
 uint8_t* stg = ring + NSLOT * SLOT;
 const int nitems = *p.ntiles * p.NT;
 if (threadIdx.x == 0) {
  for (int s = 0; s < NSLOT; ++s) {
   mbar_init(bars + 8 * s, 1);
   mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
  }
  for (int k = 0; k < 2; ++k) {
   mbar_init(ibar + 8 * k, 1);
   mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 int slot = 0;
 uint32_t ph = 0;
 if (threadIdx.x < 128) {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
  if (threadIdx.x == 0) {
   int k = 0;
   uint32_t iph = 0;
   while (true) {
    mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
    const int item = atomicAdd(p.counter, 1);
    iring[k] = item;
    mbar_arrive(ibar + 8 * k);
    if (item >= nitems) break;
    const int tile = item / p.NT, ntile = item - tile * p.NT;
    const int4 ti = p.tiles[tile];
    const int e = ti.x, row0 = ti.y, n = ti.z;
    const int kps = kps_for(n);
    const uint32_t xb = n * 128;
    const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
    const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
    for (int it = 0; it < KS / kps; ++it) {
     mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
     slot_proxy_fence();
     const uint32_t full = bars + 8 * slot;
     mbar_expect_tx(full, kps * (xb + WBLK));
     const uint32_t dst = smem_u32(ring + slot * SLOT);
     bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
     bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
     if (++slot == NSLOT) { slot = 0; ph ^= 1; }
    }
    k ^= 1;
    if (k == 0) iph ^= 1;
   }
  }
 } else {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  int k = 0;
  uint32_t iph = 0;
  while (true) {
   mbar_wait(ibar + 8 * k, iph);
   const int item = iring[k];
   named_bar_sync(1, 256);
   if (MOE_ALLLANE_RELEASE || threadIdx.x == 128) mbar_arrive(ibar + 16 + 8 * k);
   if (item >= nitems) break;
   k ^= 1;
   if (k == 0) iph ^= 1;
   const int tile = item / p.NT, ntile = item - tile * p.NT;
   const int4 ti = p.tiles[tile];
   const int e = ti.x, row0 = ti.y, n = ti.z;
   switch (n) {
    case 32: consumer_item<32>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
    case 64: consumer_item<64>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
    case 128: consumer_item<128>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
    case 160: consumer_item<160>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
    case 192: consumer_item<192>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
    default: consumer_item<256>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
   }
  }
 }
}
struct FusedArgs {
 Args g1, g2;
 int* done;
 unsigned long long* dbg;
 int flags;
 int* cit;
 int* qctl;
 int* tok_left;
 int* cq;
 const int* row_tok;
 const int* rrow; const int* lid; const float* topw; const __nv_bfloat16* pw;
 __nv_bfloat16* out;
 int T;
};
#define MOE_FINE_NOINLINE 0
template <int N>
__noinline__ __device__ void consumer_item_ni(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                       int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,
                       volatile long long* pubq, int nreal = 256) {
 consumer_item<N>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED, done, t_mid, pubq, nreal);
}
#define MOE_CIT 0
#define CIT_BACKOFF_NS 500
#define CIT_SPIN_NS 200000000ull
__noinline__ __device__ void cit_release(const int* row_tok, int* tok_left, int* qctl, int* cq, int r0, int nreal, int lane) {
 int t[8], prev[8];
#pragma unroll
 for (int u = 0; u < 8; ++u) {
  const int lr = lane + 32 * u;
  t[u] = lr < nreal ? row_tok[r0 + lr] : -1;
 }
#pragma unroll
 for (int u = 0; u < 8; ++u) prev[u] = t[u] >= 0 ? atomicAdd(tok_left + t[u], -1) : 0;
 bool any = false;
#pragma unroll
 for (int u = 0; u < 8; ++u) any |= prev[u] == 1;
 if (any) {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll
  for (int u = 0; u < 8; ++u) {
   if (prev[u] == 1) {
    const int i = atomicAdd(qctl + 1, 1);
    asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(cq + i), "r"(t[u] + 1) : "memory");
   }
  }
 }
}
DEVI void cit_combine(const FusedArgs& fa, int ctid, uint8_t* base) {
 volatile int* slot = reinterpret_cast<volatile int*>(base + 768);
 const int lane = ctid & 31, warp = ctid >> 5;
 if (lane == 0) slot[warp] = 0;
 named_bar_sync(1, 256);
 if (warp == 0) {
  if (lane == 0) {
   unsigned long long t0, now;
   asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
   bool done = false;
   while (!done) {
    bool idle = true;
    for (int w = 1; w < 8 && !done; ++w) {
     if (slot[w] != 0) continue;
     int head, tail;
     asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(head) : "l"(fa.qctl) : "memory");
     if (head >= fa.T) { done = true; break; }
     asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(tail) : "l"(fa.qctl + 1) : "memory");
     if (tail <= head) break;
     const int idx = atomicAdd(fa.qctl, 1);
     if (idx >= fa.T) { done = true; break; }
     int v;
     while (true) {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.cq + idx) : "memory");
      if (v != 0) break;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
      if (now - t0 > CIT_SPIN_NS) { atomicExch(fa.qctl + 2, 1); break; }
      __nanosleep(100);
     }
     if (v != 0)
      asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(slot + w))), "r"(v) : "memory");
     idle = false;
    }
    if (done) break;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (now - t0 > CIT_SPIN_NS) { atomicExch(fa.qctl + 2, 1); break; }
    if (idle) __nanosleep(CIT_BACKOFF_NS);
   }
   for (int w = 1; w < 8; ++w) {
    while (slot[w] != 0) __nanosleep(64);
    slot[w] = -1;
   }
  }
  __syncwarp();
  return;
 }
 while (true) {
  int v = 0;
  if (lane == 0) {
   while (true) {
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32((const void*)(slot + warp))) : "memory");
    if (v != 0) break;
    __nanosleep(32);
   }
  }
  v = __shfl_sync(0xffffffffu, v, 0);
  if (v < 0) break;
  __syncwarp();
  const int tok = v - 1;
  int rows[8], nl = 0;
  float wts[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   const int l = fa.lid[tok * 8 + k];
   rows[k] = -1;
   wts[k] = 0.f;
   if (l >= 0) {
    rows[k] = fa.rrow[tok * 8 + k];
    wts[k] = fa.topw[tok * 8 + k];
    ++nl;
   }
  }
  float sc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   sc[k] = 0.f;
   if (rows[k] >= 0) {
    const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(fa.g2.out) + (size_t)rows[k] * 4096 + lane * 8;
    uint4 q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q[j].x), "=r"(q[j].y), "=r"(q[j].z), "=r"(q[j].w) : "l"(src + 256 * j) : "memory");
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
     const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q[j]);
     const float4 g0 = g1p4(fa.pw + lane * 8 + 256 * j), g1 = g1p4(fa.pw + lane * 8 + 256 * j + 4);
     const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
     for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      const float a = f.x * gv[2 * i], b = f.y * gv[2 * i + 1];
      ss += a * a + b * b;
     }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    sc[k] = rsqrtf(ss / 4096.f + 1e-8f) * wts[k];
   }
  }
  (void)nl;
#pragma unroll 4
  for (int j = 0; j < 16; ++j) {
   const float4 g0 = g1p4(fa.pw + lane * 8 + 256 * j), g1 = g1p4(fa.pw + lane * 8 + 256 * j + 4);
   const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
   float acc[8];
#pragma unroll
   for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
   for (int k = 0; k < 8; ++k) {
    if (rows[k] >= 0) {
     uint4 q;
     asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
           : "l"(reinterpret_cast<const __nv_bfloat16*>(fa.g2.out) + (size_t)rows[k] * 4096 + lane * 8 + 256 * j) : "memory");
     const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
     for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      acc[2 * i] += (f.x * gv[2 * i]) * sc[k];
      acc[2 * i + 1] += (f.y * gv[2 * i + 1]) * sc[k];
     }
    }
   }
   uint4 o;
   __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
   for (int i = 0; i < 4; ++i) b[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
   *reinterpret_cast<uint4*>(fa.out + (size_t)tok * 4096 + lane * 8 + 256 * j) = o;
  }
  __syncwarp();
  if (lane == 0) slot[warp] = 0;
 }
}
template <int FINE>
#define MOE_EARLY_INIT 0
__global__ void __launch_bounds__(MOE_FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {
 if constexpr (!MOE_EARLY_INIT) pdl_enter();
 extern __shared__ __align__(1024) uint8_t smem_raw[];
 const uint32_t raw = smem_u32(smem_raw);
 const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
 uint8_t* base = smem_raw + pad;
 const uint32_t bars = smem_u32(base);
 const uint32_t ibar = bars + 16 * NSLOT;
 volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
 uint8_t* ring = base + 1024;
 uint8_t* stg = ring + NSLOT * SLOT;
 volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
 if (threadIdx.x == 0) {
  *reinterpret_cast<volatile int*>(base + 240) = 0;
  *reinterpret_cast<volatile int*>(base + 244) = 0;
  *reinterpret_cast<volatile int*>(base + 248) = 0;
  for (int s = 0; s < NSLOT; ++s) {
   mbar_init(bars + 8 * s, 1);
   mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
  }
  for (int k = 0; k < 2; ++k) {
   mbar_init(ibar + 8 * k, 1);
   mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 if constexpr (MOE_EARLY_INIT) pdl_enter();
 const int nt = *fa.g1.ntiles;
 const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
 int slot = 0;
 uint32_t ph = 0;
 if (MOE_CONS_FIRST ? threadIdx.x >= 256 : threadIdx.x < 128) {
  if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
  if (threadIdx.x == MOE_PB) {
   int k = 0;
   uint32_t iph = 0;
   while (true) {
    mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
    const int item = atomicAdd(fa.g1.counter, 1);
    iring[k] = item;
    mbar_arrive(ibar + 8 * k);
    if (item >= nitems) break;
    const bool second = item >= n1;
    const Args& p = second ? fa.g2 : fa.g1;
    const int it2 = second ? item - n1 : item;
    const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
    const int4 ti = p.tiles[tile];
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
    const uint32_t xb = n * 128;
    const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
    const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
    const bool pf = MOE_L2PF > 0 && (MOE_L2PF_ALL || kps >= 2);
    (void)wsrc;
    const int tmi = kps == 1 ? 0 : (kps == 2 ? 1 : 2);
    const uint8_t* tmc = p.tmaps + tmi * 128;
    const uint8_t* tms = p.tmaps + (3 + tmi) * 128;
    const int th = ntile & 1, tg = (e * (p.NT >> 1) + (ntile >> 1)) * 16;
    if (pf) {
     for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) {
      tma5_prefetch(tmc, 0, (j * kps) & 3, 0, th, tg + ((j * kps) >> 2));
      tma5_prefetch(tms, 0, (j * kps) & 3, 0, th, tg + ((j * kps) >> 2));
     }
    }
    for (int it = 0; it < KS / kps; ++it) {
     if (pf && it + MOE_L2PF < KS / kps) {
      const int k2 = (it + MOE_L2PF) * kps;
      tma5_prefetch(tmc, 0, k2 & 3, 0, th, tg + (k2 >> 2));
      tma5_prefetch(tms, 0, k2 & 3, 0, th, tg + (k2 >> 2));
     }
     mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
     slot_proxy_fence();
     const uint32_t full = bars + 8 * slot;
     const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;
     mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? kps * WBLK : 0) + (!lx && !lw ? 16 : 0));
     const uint32_t dst = smem_u32(ring + slot * SLOT);
     if (lx) bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
     if (lw) {
      const int k0 = it * kps;
      tma5_g2s(dst + kps * xb, tmc, 0, k0 & 3, 0, th, tg + (k0 >> 2), full);
      tma5_g2s(dst + kps * xb + kps * 4096, tms, 0, k0 & 3, 0, th, tg + (k0 >> 2), full);
     }
     if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);
     if (++slot == NSLOT) { slot = 0; ph ^= 1; }
    }
    k ^= 1;
    if (k == 0) iph ^= 1;
   }
  } else if (threadIdx.x >= MOE_PB + 32 && threadIdx.x < MOE_PB + 64) {
   const int lane = threadIdx.x - (MOE_PB + 32);
   const uint32_t stg_s = smem_u32(stg);
   int seen = 0;
   while (true) {
    int r = 0;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
    r = __shfl_sync(0xffffffffu, r, 0);
    const int avail = r < 0 ? -r - 1 : r;
    while (seen < avail) {
     volatile long long* e = pubq + 4 * (seen & 7);
     uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
     int* d = reinterpret_cast<int*>(e[1]);
     const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
     if (kind == 0) {
      if (lane == 0) {
       bulk_s2g(dst, stg_s, amount);
       asm volatile("cp.async.bulk.commit_group;" ::: "memory");
       asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
     } else {
      for (int i = lane; i < amount * 16; i += 32) {
       const int tl = i >> 4, c = i & 15;
       *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
      }
     }
     __syncwarp();
     asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
     int old = -1;
     if (lane == 0) {
      if (d) {
       if (kind == 0) {
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
       }
       asm volatile("fence.acq_rel.gpu;" ::: "memory");
       old = atomicAdd(d, 1);
      }
     }
     if (MOE_CIT && kind == 1 && d != nullptr) {
      old = __shfl_sync(0xffffffffu, old, 0);
      __syncwarp();
      if (old == fa.g2.NT - 1) {
       asm volatile("fence.acq_rel.gpu;" ::: "memory");
       cit_release(fa.row_tok, fa.tok_left, fa.qctl, fa.cq, reinterpret_cast<volatile int*>(e)[6],
             reinterpret_cast<volatile int*>(e)[7], lane);
      }
     }
     ++seen;
    }
    if (r < 0) break;
    __nanosleep(64);
   }
   asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
 } else {
  if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  int k = 0;
  uint32_t iph = 0;
  volatile long long* pq = pubq;
  while (true) {
   mbar_wait(ibar + 8 * k, iph);
   const int item = iring[k];
   named_bar_sync(1, 256);
   if (MOE_ALLLANE_RELEASE || threadIdx.x == MOE_CB) mbar_arrive(ibar + 16 + 8 * k);
   if (item >= nitems) {
    if (threadIdx.x == MOE_CB) {
     const int pubn = *reinterpret_cast<volatile int*>(base + 244);
     asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
    }
#define CIT_DBG_NOCOMBINE 0
    if (MOE_CIT && fa.cit != nullptr && !CIT_DBG_NOCOMBINE) cit_combine(fa, threadIdx.x - MOE_CB, base);
    break;
   }
   k ^= 1;
   if (k == 0) iph ^= 1;
   unsigned long long t_start = 0;
   if (fa.dbg && threadIdx.x == MOE_CB) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));
   const bool first = item < n1;
   const Args& p = first ? fa.g1 : fa.g2;
   const int it2 = first ? item : item - n1;
   const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
   const int4 ti = p.tiles[tile];
   int* dn = first ? fa.done + tile : ((MOE_CIT && fa.cit != nullptr) ? fa.cit + tile : nullptr);
   unsigned long long t_mid = 0;
   unsigned long long* tm = (fa.dbg && threadIdx.x == MOE_CB) ? &t_mid : nullptr;
   switch (ti.z) {
    case 32: consumer_item<32, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
    case 64: consumer_item<64, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
    case 128: consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
    case 160:
     if constexpr (FINE != 0) {
      if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
      else consumer_item<160, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
     }
     break;
    case 192:
     if constexpr (FINE != 0) {
      if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
      else consumer_item<192, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
     }
     break;
    default: consumer_item<256, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
   }
   if (fa.dbg && threadIdx.x == MOE_CB) {
    unsigned long long t_end;
    unsigned int smid;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    fa.dbg[(size_t)item * 4 + 0] = t_start;
    fa.dbg[(size_t)item * 4 + 1] = t_end;
    fa.dbg[(size_t)item * 4 + 2] = smid | ((unsigned long long)(t_mid - t_start) << 16);
    fa.dbg[(size_t)item * 4 + 3] = blockIdx.x;
   }
  }
 }
}
DEVI int rem_tile(int r, int fine) {
 if (r == 0) return 0;
 if (r <= 32) return 32;
 if (r <= 64) return 64;
 if (!fine) return r <= 128 ? 128 : 256;
 if ((MOE_FINE_MASK & 1) && r <= 96) return 96;
 if (r <= 128) return 128;
 if ((MOE_FINE_MASK & 2) && r <= 160) return 160;
 if ((MOE_FINE_MASK & 4) && r <= 192) return 192;
 if ((MOE_FINE_MASK & 8) && r <= 224) return 224;
 return 256;
}
#define MOE_SPLIT_REM 1
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
 if (MOE_SPLIT_REM && !fine && r > 128 && r <= 192) {
  na = 128;
  nb = rem_tile(r - 128, 0);
 } else {
  na = rem_tile(r, fine);
  nb = 0;
 }
}
DEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
          int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {
 const int fine = order >> 8;
 order &= 255;
 const int c = counts[e];
 const int full = c >> 8, r = c & 255;
 int nr, nb;
 rem_tiles(r, fine, nr, nb);
 const int rows = full * 256 + nr + nb;
 const int nt = full + (nr > 0) + (nb > 0);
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
 offsets[e] = r0;
 rows_per_expert[e] = rows;
 if (e == 31) *ntiles = tot[9];
 if (order == 0) {
  const int t0 = incl[9] - nt;
  for (int i = 0; i < full; ++i) tiles[t0 + i] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr) tiles[t0 + full] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nb) tiles[t0 + full + 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
  return;
 }
 int cbase[8];
 {
  int acc = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) { cbase[k] = (k == 6) ? 0 : acc; acc = (k == 5) ? 0 : acc + tot[1 + k]; }
 }
 const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6], S = tot[7] + tot[8];
 auto pos_big = [&](int k) -> int {
  if (order == 1 || B == 0) return k;
  return k + min(S, (4 * k * S) / (5 * B));
 };
 auto pos_small = [&](int j) -> int {
  if (order == 1) return B + j;
  if (B == 0) return j;
  const int lim = (4 * S) / 5;
  const int bb = j < lim ? (5 * B * (j + 1) + 4 * S - 1) / (4 * S) : B;
  return j + bb;
 };
 const int p256 = cbase[0] + incl[1] - cnt[1];
 for (int i = 0; i < full; ++i) tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
 if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
 for (int k = 1; k < 6; ++k)
  if (nr == 256 - 32 * k) tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
 if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
 if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, 32, r);
 if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
 if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}
__global__ void moe_plan_kernel(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
                int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order) {
 pdl_enter();
 plan_warp(counts, offsets, tiles, ntiles, rows_per_expert, order, threadIdx.x);
}
#define MOE_GATHER_MINB 1
#define MOE_PADFILL_PARTS 8
template <bool PLAN>
__global__ void __launch_bounds__(256, MOE_GATHER_MINB) moe_gather_kernel(const __nv_bfloat16* __restrict__ p,
                            const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid,
                            const int* __restrict__ pos, const int* __restrict__ offsets_in,
                            const int* __restrict__ counts, uint8_t* __restrict__ xt,
                            int* __restrict__ rrow, int T, int* __restrict__ offsets_out = nullptr,
                            int4* __restrict__ tiles = nullptr, int* __restrict__ ntiles = nullptr,
                            int* __restrict__ rows_out = nullptr, int order = 0,
                            int* __restrict__ row_tok = nullptr, int* __restrict__ cq = nullptr,
                            int* __restrict__ qtail = nullptr) {
 pdl_enter();
 const int tok = blockIdx.x;
 const int tid = threadIdx.x;
 const int fine = order >> 8;
 __shared__ float red[8];
 __shared__ int off_s[32];
 const int* offsets = offsets_in;
 if constexpr (PLAN) {
  if (tid < 32) {
   const int c = counts[tid];
   const int full = c >> 8, r = c & 255;
   int nr, nb;
   rem_tiles(r, fine, nr, nb);
   const int rows = full * 256 + nr + nb;
   int v = rows;
#pragma unroll
   for (int o = 1; o < 32; o <<= 1) {
    const int a2 = __shfl_up_sync(0xffffffffu, v, o);
    if (tid >= o) v += a2;
   }
   off_s[tid] = v - rows;
   if (blockIdx.x == 0) plan_warp(counts, offsets_out, tiles, ntiles, rows_out, order, tid);
  }
  offsets = off_s;
 }
 if (tok >= T) {
  if constexpr (PLAN) __syncthreads();
  const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
  const int c = counts[e];
  const int full = c >> 8, r = c & 255;
  int nr, nb;
  rem_tiles(r, fine, nr, nb);
#pragma unroll
  for (int q = 0; q < 2; ++q) {
   const int n = q ? nb : nr;
   if (n == 0) continue;
   const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
   const int used = q ? r - nr : (r < nr ? r : nr);
   for (int lr = used + part; lr < n; lr += MOE_PADFILL_PARTS) {
    for (int i = tid; i < 64 * 8; i += 256) {
     const int stg = i >> 3, ch = i & 7;
     *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
       make_uint4(0, 0, 0, 0);
    }
   }
  }
  return;
 }
 const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 16);
 uint4 v0 = src[0], v1 = src[1];
 __shared__ long long mrow[8];
 __shared__ int mn[8], mlr[8];
 if constexpr (PLAN) __syncwarp();
 if (tid < 8) {
  const int k = tid;
  const int l = lid[tok * 8 + k];
  if (l < 0) {
   rrow[tok * 8 + k] = -1;
   mn[k] = 0;
  } else {
   const int ps = pos[tok * 8 + k];
   const int c = counts[l];
   const int full = c >> 8, r = c & 255;
   int nr, nb;
   rem_tiles(r, fine, nr, nb);
   const int tl = ps >> 8;
   int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
   if (tl >= full && nb && lr >= nr) {
    row0 += nr;
    lr -= nr;
    n = nb;
   }
   rrow[tok * 8 + k] = row0 + lr;
   if (row_tok != nullptr) row_tok[row0 + lr] = tok;
   mrow[k] = (long long)row0 * 8192 + lr * 128;
   mn[k] = n;
   mlr[k] = lr;
  }
  if (cq != nullptr) {
   const unsigned lm = __ballot_sync(0xffu, l >= 0);
   if (k == 0 && lm == 0) {
    const int i = atomicAdd(qtail, 1);
    asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(cq + i), "r"(tok + 1) : "memory");
   }
  }
 }
 float f[16];
 const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
 const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
 for (int i = 0; i < 4; ++i) {
  float2 a = __bfloat1622float2(h0[i]), b = __bfloat1622float2(h1[i]);
  f[2 * i] = a.x; f[2 * i + 1] = a.y; f[8 + 2 * i] = b.x; f[8 + 2 * i + 1] = b.y;
 }
 float ss = 0.f;
#pragma unroll
 for (int i = 0; i < 16; ++i) ss += f[i] * f[i];
#pragma unroll
 for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
 if ((tid & 31) == 0) red[tid >> 5] = ss;
 __syncthreads();
 float tot = 0.f;
#pragma unroll
 for (int i = 0; i < 8; ++i) tot += red[i];
 const float rr = gw != nullptr ? rsqrtf(tot / 4096.f + 1e-5f) : 1.f;
 uint32_t outw[8];
#pragma unroll
 for (int i = 0; i < 4; ++i) {
  const float4 gg = gw != nullptr ? g1p4(gw + tid * 16 + 4 * i) : make_float4(1.f, 1.f, 1.f, 1.f);
  __nv_bfloat162 a = __floats2bfloat162_rn(f[4 * i] * rr * gg.x, f[4 * i + 1] * rr * gg.y);
  __nv_bfloat162 b = __floats2bfloat162_rn(f[4 * i + 2] * rr * gg.z, f[4 * i + 3] * rr * gg.w);
  outw[2 * i] = bf162_u32(a);
  outw[2 * i + 1] = bf162_u32(b);
 }
 const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
 for (int k = 0; k < 8; ++k) {
  const int n = mn[k];
  if (n == 0) continue;
  const int lr = mlr[k];
  uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
  const int x = lr & 7;
  *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
  *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
 }
}
#define ROUTE_WARPS 16
__global__ void __launch_bounds__(ROUTE_WARPS * 32) moe_route_kernel(const float* __restrict__ logits,
                                  const float* __restrict__ bias,
                                  const int* __restrict__ lstart, int* __restrict__ ids,
                                  float* __restrict__ wout, int* __restrict__ lid,
                                  int* __restrict__ pos, int* __restrict__ cnt, int T,
                                  int* __restrict__ tok_left = nullptr, int* __restrict__ cq = nullptr) {
 pdl_enter();
 __shared__ int s_cnt[32], s_base[32];
 const int t = blockIdx.x * ROUTE_WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
 if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
 __syncthreads();
 int e_mine = 0, loc = 0, lpos = 0;
 bool local = false;
 float w_mine = 0.f;
 if (t < T) {
  const float* lg = logits + (size_t)t * 512;
  float sv[8], bv[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
   const int e = lane + 32 * j;
   const float x = (lg[e] + lg[256 + e]) * 0.1767766952966369f;
   sv[j] = 1.f / (1.f + expf(-x));
   bv[j] = sv[j] + bias[e];
  }
  int sel_e[8];
  float sel_s[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   float bvv = bv[0];
   int be = lane;
#pragma unroll
   for (int j = 1; j < 8; ++j) {
    if (bv[j] > bvv) { bvv = bv[j]; be = lane + 32 * j; }
   }
   {
    const uint32_t u = __float_as_uint(bvv);
    const uint32_t key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    const uint32_t mk = __reduce_max_sync(0xffffffffu, key);
    be = (int)__reduce_min_sync(0xffffffffu, key == mk ? (uint32_t)be : 0xffffffffu);
   }
   float mys = 0.f;
#pragma unroll
   for (int j = 0; j < 8; ++j) {
    if (j == (be >> 5)) mys = sv[j];
   }
   sel_s[k] = __shfl_sync(0xffffffffu, mys, be & 31);
   sel_e[k] = be;
#pragma unroll
   for (int j = 0; j < 8; ++j) {
    if (lane + 32 * j == be) bv[j] = -INFINITY;
   }
  }
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) sum += sel_s[k];
  e_mine = sel_e[0];
  float sk = sel_s[0];
#pragma unroll
  for (int k = 1; k < 8; ++k) {
   if (lane == k) { e_mine = sel_e[k]; sk = sel_s[k]; }
  }
  w_mine = sk / (sum + 1e-15f);
  loc = (e_mine - *lstart + 256) % 256;
  local = lane < 8 && loc < 32;
  if (local) lpos = atomicAdd(&s_cnt[loc], 1);
 }
 __syncthreads();
 if (threadIdx.x < 32) {
  const int c = s_cnt[threadIdx.x];
  s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
 }
 __syncthreads();
 if (t < T && tok_left != nullptr) {
  const unsigned lm = __ballot_sync(0xffffffffu, local);
  if (lane == 0) {
   tok_left[t] = __popc(lm);
   cq[t] = 0;
  }
 }
 if (t < T && lane < 8) {
  ids[t * 8 + lane] = e_mine;
  wout[t * 8 + lane] = w_mine;
  lid[t * 8 + lane] = local ? loc : -1;
  pos[t * 8 + lane] = local ? s_base[loc] + lpos : 0;
 }
}
__global__ void __launch_bounds__(256) moe_combine_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ rrow,
                             const int* __restrict__ lid, const float* __restrict__ topw,
                             const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* __restrict__ out) {
 pdl_enter();
 const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 __shared__ float red[4][8];
 int rows[8];
 float wts[8];
 int nl = 0;
#pragma unroll
 for (int k = 0; k < 8; ++k) {
  const int l = lid[tok * 8 + k];
  if (l >= 0) {
   rows[nl] = rrow[tok * 8 + k];
   wts[nl] = topw[tok * 8 + k];
   ++nl;
  }
 }
 float g[16];
 {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
   const float4 q = g1p4(pw + tid * 16 + 4 * i);
   g[4 * i] = q.x; g[4 * i + 1] = q.y; g[4 * i + 2] = q.z; g[4 * i + 3] = q.w;
  }
 }
 float acc[16];
#pragma unroll
 for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#define COMB_GROUP 2
 for (int k0 = 0; k0 < nl; k0 += COMB_GROUP) {
  float x[COMB_GROUP][16];
  float ss[COMB_GROUP];
#pragma unroll
  for (int u = 0; u < COMB_GROUP; ++u) {
   ss[u] = 0.f;
   if (k0 + u < nl) {
    const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rows[k0 + u] * 4096 + tid * 16);
    const uint4 v0 = src[0], v1 = src[1];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
     const float2 f = __bfloat1622float2(h0[i]), q = __bfloat1622float2(h1[i]);
     x[u][2 * i] = f.x * g[2 * i]; x[u][2 * i + 1] = f.y * g[2 * i + 1];
     x[u][8 + 2 * i] = q.x * g[8 + 2 * i]; x[u][8 + 2 * i + 1] = q.y * g[8 + 2 * i + 1];
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) ss[u] += x[u][i] * x[u][i];
   } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) x[u][i] = 0.f;
   }
  }
#pragma unroll
  for (int u = 0; u < COMB_GROUP; ++u) {
#pragma unroll
   for (int o = 16; o > 0; o >>= 1) ss[u] += __shfl_xor_sync(0xffffffffu, ss[u], o);
  }
  if (k0) __syncthreads();
  if (lane == 0) {
#pragma unroll
   for (int u = 0; u < COMB_GROUP; ++u) red[u][warp] = ss[u];
  }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < COMB_GROUP; ++u) {
   if (k0 + u < nl) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[u][w];
    const float sc = rsqrtf(tot / 4096.f + 1e-8f) * wts[k0 + u];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] += x[u][i] * sc;
   }
  }
 }
 uint4 o0, o1;
 __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
 __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
 for (int i = 0; i < 4; ++i) {
  b0[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  b1[i] = __floats2bfloat162_rn(acc[8 + 2 * i], acc[8 + 2 * i + 1]);
 }
 uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + tid * 16);
 dst[0] = o0;
 dst[1] = o1;
}
}
'''
GLUE = r'''#include <cuda_runtime.h>
#include <cudaTypedefs.h>
using namespace okc_moe;
template <typename... KArgs, typename... Args>
static inline void okc_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
 cudaLaunchAttribute at[1];
 at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 at[0].val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = at; cfg.numAttrs = 1;
 cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
}
#define MOE_PADFILL 1
void k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
           int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st) {
 okc_launch(moe_gather_kernel<true>, dim3(T + (MOE_PADFILL ? 32 * MOE_PADFILL_PARTS : 0)), dim3(256), 0, st,
      (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, (const int*)nullptr, counts, (uint8_t*)xt, rrow, T,
      offsets, (int4*)tiles, ntiles, rows, order, (int*)nullptr, (int*)nullptr, (int*)nullptr);
}
static Args make_args(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out,
           int NT, int smem, int* counter, const uint8_t* tmaps) {
 Args a;
 a.wrep = (const uint8_t*)wrep; a.xt = (const uint8_t*)xt; a.tiles = (const int4*)tiles; a.ntiles = ntiles;
 a.gscale = gscale; a.out = (uint8_t*)out; a.NT = NT; a.smem_bytes = smem; a.counter = counter; a.flags = 0;
 a.mul16 = 16u; a.mul64 = 64u; a.tmaps = tmaps;
 return a;
}
void k_moe_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
        const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, int flags,
        cudaStream_t st, const int* rrow, const int* lid, int T, const uint8_t* tmaps) {
 FusedArgs fa;
 fa.cit = nullptr; fa.qctl = nullptr; fa.tok_left = nullptr; fa.cq = nullptr; fa.row_tok = nullptr; fa.rrow = rrow;
 fa.lid = lid; fa.topw = nullptr; fa.pw = nullptr; fa.out = nullptr; fa.T = T;
 fa.dbg = nullptr;
 fa.flags = flags;
 fa.g1 = make_args(w13, xt, tiles, ntiles, gs13, inter, 64, smem, counter, tmaps);
 fa.g2 = make_args(w2, inter, tiles, ntiles, gs2, y, 32, smem, counter, tmaps + 6 * 128);
 fa.g1.flags = flags;
 fa.g2.flags = flags;
 fa.done = done;
 if ((fa.flags >> 8) & 1)
  okc_launch(moe_fused_persistent<1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
 else
  okc_launch(moe_fused_persistent<0>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
}
void k_moe_init(int smem) {
 cudaFuncSetAttribute(moe_fused_persistent<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
 cudaFuncSetAttribute(moe_fused_persistent<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}
int k_make_tmaps(const void* w13, const void* w2, int E, void* dev_out) {
 void* fn = nullptr;
 cudaDriverEntryPointQueryResult q;
 if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess ||
   q != cudaDriverEntryPointSuccess || fn == nullptr)
  return -1;
 auto enc = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
 alignas(64) CUtensorMap maps[12];
 for (int g = 0; g < 2; ++g) {
  const int NT = g ? 32 : 64;
  const uint8_t* base = (const uint8_t*)(g ? w2 : w13);
  const cuuint64_t G = (cuuint64_t)E * (NT / 2) * 16;
  for (int kind = 0; kind < 2; ++kind) {
   for (int ti = 0; ti < 3; ++ti) {
    const cuuint32_t kps = 1u << ti;
    const cuuint64_t inner = kind ? 32 : 256;
    cuuint64_t dims[5] = {inner, 4, 2, 2, G};
    cuuint64_t strides[4] = {kind ? 256ull : 2048ull, 9216ull, 18432ull, 36864ull};
    cuuint32_t box[5] = {(cuuint32_t)inner, kps, 2, 1, 1};
    cuuint32_t es[5] = {1, 1, 1, 1, 1};
    CUresult r = enc(&maps[g * 6 + kind * 3 + ti], CU_TENSOR_MAP_DATA_TYPE_UINT64, 5, (void*)(base + (kind ? 8192 : 0)),
            dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return 100 + (int)r;
   }
  }
 }
 if (cudaMemcpy(dev_out, maps, sizeof(maps), cudaMemcpyHostToDevice) != cudaSuccess) return -2;
 return 0;
}
'''
CPP_SRC = r'''#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
void k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
           int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st);
void k_moe_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
        const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, int flags,
        cudaStream_t st, const int* rrow, const int* lid, int T, const uint8_t* tmaps);
void k_moe_init(int smem);
int k_make_tmaps(const void* w13, const void* w2, int E, void* dev_out);
static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }
void moe_gather_plan(torch::Tensor p, torch::Tensor gw, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts,
          torch::Tensor xt, torch::Tensor rrow, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles,
          torch::Tensor rows, int64_t order) {
 k_moe_gather_plan(p.data_ptr(), gw.numel() ? gw.data_ptr() : nullptr, lid.data_ptr<int>(), pos.data_ptr<int>(),
          counts.data_ptr<int>(), xt.data_ptr(), rrow.data_ptr<int>(), offsets.data_ptr<int>(), tiles.data_ptr<int>(),
          ntiles.data_ptr<int>(), rows.data_ptr<int>(), (int)order, (int)p.size(0), cur());
}
void moe_fused(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y, torch::Tensor tiles,
       torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas, int64_t smem, torch::Tensor counter,
       torch::Tensor done, int64_t flags, torch::Tensor rrow, torch::Tensor lid, torch::Tensor tmaps) {
 k_moe_fused(w13.data_ptr(), w2.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(), tiles.data_ptr<int>(),
       ntiles.data_ptr<int>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), (int)nctas, (int)smem,
       counter.data_ptr<int>(), done.data_ptr<int>(), (int)flags, cur(), rrow.data_ptr<int>(), lid.data_ptr<int>(),
       (int)rrow.size(0), (const uint8_t*)tmaps.data_ptr());
}
void moe_init(int64_t smem) { k_moe_init((int)smem); }
int64_t make_tmaps(torch::Tensor w13, torch::Tensor w2, int64_t E, torch::Tensor out) {
 return k_make_tmaps(w13.data_ptr(), w2.data_ptr(), (int)E, out.data_ptr());
}
'''
_EXT = None
def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        name = "muse_prefill_nvfp4_moe_" + hashlib.sha1((CUDA_SRC + GLUE + CPP_SRC).encode()).hexdigest()[:16]
        _EXT = load_inline(name, cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC + GLUE,
                           functions=["moe_gather_plan", "moe_fused", "moe_init", "make_tmaps"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                              "--use_fast_math"])
        _EXT.moe_init(MOE_SMEM)
    return _EXT
@triton.jit
def _route_prep_kernel(ids_ptr, lid_ptr, pos_ptr, cnt_ptr, R, offset, E: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < R
    e = tl.load(ids_ptr + i, mask=m, other=-1).to(tl.int32) - offset
    v = m & (e >= 0) & (e < E)
    p = tl.atomic_add(cnt_ptr + tl.where(v, e, 0), 1, mask=v, sem="relaxed")
    tl.store(lid_ptr + i, tl.where(v, e, -1), mask=m)
    tl.store(pos_ptr + i, tl.where(v, p, 0), mask=m)
@triton.jit
def _combine_kernel(y_ptr, rrow_ptr, lid_ptr, w_ptr, gs_ptr, pw_ptr, out_ptr, H: tl.constexpr, PDL: tl.constexpr = False):
    offs = tl.arange(0, H)
    if COMBINE_PW_EARLY:
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0)
    if not COMBINE_PW_EARLY:
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(8):
        lid = tl.load(lid_ptr + t * 8 + k)
        if lid >= 0:
            row = tl.load(rrow_ptr + t * 8 + k)
            y = tl.load(y_ptr + row.to(tl.int64) * H + offs).to(tl.float32) * (tl.load(gs_ptr + lid) * pw)
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-8)
            acc += y * (rr * tl.load(w_ptr + t * 8 + k))
    tl.store(out_ptr + t.to(tl.int64) * H + offs, acc.to(tl.bfloat16))
class MusePrefillNvfp4MoE:
    """Prefill-size launcher over a MuseFastNvfp4MoE's weight copy (no extra weight memory)."""
    def __init__(self, fast):
        self.fast = fast
        dev = fast.packA.device
        self.ext = _ext()
        self.tmaps = torch.zeros((12 * 128,), dtype=torch.uint8, device=dev)
        rc = int(self.ext.make_tmaps(fast.packA, fast.packB, LOCAL_EXPERTS, self.tmaps))
        if rc != 0:
            raise RuntimeError(f"TMA tensor map encoding failed ({rc})")
        torch.cuda.synchronize(dev)
        self.local_expert_offset = fast.local_expert_offset
        self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        self.ones = torch.ones((LOCAL_EXPERTS,), dtype=torch.float32, device=dev)
        self.no_norm = torch.empty((0,), dtype=torch.bfloat16, device=dev)
    def _run(self, x, tw, ids, normw, out):
        T = x.shape[0]
        dev = x.device
        R = T * TOP_K
        lid = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        pos = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        cnt = torch.zeros((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
        _route_prep_kernel[(triton.cdiv(R, 1024),)](ids, lid, pos, cnt, R, self.local_expert_offset,
                                                    E=LOCAL_EXPERTS, BLOCK=1024)
        maxrows = R + LOCAL_EXPERTS * MAX_PADDED_ROWS_PER_EXPERT
        maxtiles = R // MIN_TILE_ROWS + MOE_TILE_SLACK
        fine = 1 if T >= FINE_MIN_T else 0
        offsets = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
        rows = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
        tiles = torch.empty((maxtiles, 4), dtype=torch.int32, device=dev)
        ntiles = torch.empty((1,), dtype=torch.int32, device=dev)
        xt = torch.empty((maxrows, HIDDEN), dtype=torch.bfloat16, device=dev)
        rrow = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        self.ext.moe_gather_plan(x, self.no_norm, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows,
                                 MOE_ORDER | (fine << FINE_SHIFT))
        inter = torch.empty((maxrows, HIDDEN), dtype=torch.bfloat16, device=dev)
        y = torch.empty((maxrows, HIDDEN), dtype=torch.bfloat16, device=dev)
        zb = torch.zeros((1 + maxtiles,), dtype=torch.int32, device=dev)
        f = self.fast
        self.ext.moe_fused(f.packA, f.packB, xt, inter, y, tiles, ntiles, f.gs13, f.gs2, self.nsm, MOE_SMEM,
                           zb[0:1], zb[1:], fine << FINE_SHIFT, rrow, lid, self.tmaps)
        _combine_kernel[(T,)](y, rrow, lid, tw, self.ones, normw, out, H=HIDDEN, num_warps=8)
    def __call__(self, hidden_states: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor,
                 post_expert_norm) -> torch.Tensor:
        """hidden_states bf16 [M, 4096] (after the pre-expert norm); topk_ids [M, 8] global ids;
        topk_scores [M, 8]. Returns bf16 [M, 4096]: sum_k w_k * post_norm(expert_k(x)) over the local
        experts. No host sync."""
        self.fast.bind_post_norm(post_expert_norm)
        x = hidden_states.contiguous()
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        M = x.shape[0]
        out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
        if M == 0:
            return out
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_scores.to(torch.float32).contiguous()
        for m0 in range(0, M, CHUNK_TOKENS):
            m1 = min(M, m0 + CHUNK_TOKENS)
            self._run(x[m0:m1], tw[m0:m1], ids[m0:m1], self.fast.normw, out[m0:m1])
        return out
def build_for(fast):
    """Prefill launcher for a built MuseFastNvfp4MoE, or None (disabled / failed: decode kernel at all sizes)."""
    if fast is None or not env_enabled():
        return None
    try:
        return MusePrefillNvfp4MoE(fast)
    except Exception as exc:
        logger.warning("Muse prefill NVFP4 MoE unavailable (%s); decode kernel at every size", exc)
        return None
__all__ = ["MusePrefillNvfp4MoE", "build_for", "env_enabled", "min_tokens"]
