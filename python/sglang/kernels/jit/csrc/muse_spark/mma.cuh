// bf16 tensor-core helpers shared by the Muse Spark GEMMs: fused prefill MoE, wide GEMM, fused GEMM + all-gather.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang::muse_mma {

// K-major operand with 128-B swizzle: start address >> 4, leading byte offset 16 B, stride 1024 B.
SGL_DEVICE uint64_t wgmma_smem_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
SGL_DEVICE void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
SGL_DEVICE void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int K>
SGL_DEVICE void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K) : "memory");
}

// wgmma accumulators: MMA_ACC<n>(o) binds d[o, o + n) read-write; MMA_D<n> names them %0 .. %<n - 1>.
#define MMA_ACC4(o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3])
#define MMA_ACC8(o) MMA_ACC4(o), MMA_ACC4(o + 4)
#define MMA_ACC16(o) MMA_ACC8(o), MMA_ACC8(o + 8)
#define MMA_ACC32(o) MMA_ACC16(o), MMA_ACC16(o + 16)
#define MMA_ACC64(o) MMA_ACC32(o), MMA_ACC32(o + 32)
#define MMA_D4 "%0,%1,%2,%3"
#define MMA_D8 MMA_D4 ",%4,%5,%6,%7"
#define MMA_D16 MMA_D8 ",%8,%9,%10,%11,%12,%13,%14,%15"
#define MMA_D32 MMA_D16 ",%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define MMA_D48 MMA_D32 ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
#define MMA_D64 MMA_D48 ",%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define MMA_D80 MMA_D64 ",%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79"
#define MMA_D96 MMA_D80 ",%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95"
#define MMA_D112 MMA_D96 ",%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111"
#define MMA_D128 MMA_D112 ",%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"

SGL_DEVICE void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}
SGL_DEVICE void mma16816(float* d, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

}  // namespace sglang::muse_mma
