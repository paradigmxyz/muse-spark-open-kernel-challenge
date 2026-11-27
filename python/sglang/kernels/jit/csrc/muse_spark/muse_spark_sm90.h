#pragma once

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {

namespace device::ptx {

SGL_DEVICE void mbar_init(uint32_t bar_smem, uint32_t count) {
 asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar_smem), "r"(count));
}
SGL_DEVICE void mbar_arrive_expect_tx(uint32_t bar_smem, uint32_t bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar_smem), "r"(bytes));
}
SGL_DEVICE void mbar_wait_parity(uint32_t bar_smem, uint32_t parity) {
 asm volatile(
   "{\n\t.reg .pred p;\n\tWAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n\t@!p bra WAIT_%=;\n\t}\n"
   :
   : "r"(bar_smem), "r"(parity));
}

SGL_DEVICE void fence_mbarrier_init() {
 asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

SGL_DEVICE void mbar_arrive_drop(uint64_t* bar) {
 asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(to_shared(bar)) : "memory");
}

SGL_DEVICE void mbar_wait_cluster(uint64_t* bar) {
 for (;;) {
  uint32_t done;
  asm volatile(
    "{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
    "selp.u32 %0, 1, 0, p;\n}"
    : "=r"(done)
    : "r"(to_shared(bar))
    : "memory");
  if (done) break;
 }
}

SGL_DEVICE void bulk_g2s(uint32_t dst_smem, const void* src, uint32_t bytes, uint32_t bar_smem) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
       :
       : "r"(dst_smem), "l"(src), "r"(bytes), "r"(bar_smem)
       : "memory");
}

SGL_DEVICE void fence_proxy_async() {
 asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

SGL_DEVICE void cp_async_16B(uint32_t dst_smem, const void* src, bool valid) {
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst_smem), "l"(src), "r"(valid ? 16 : 0)
       : "memory");
}
SGL_DEVICE void cp_async_commit_group() {
 asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int kPending>
SGL_DEVICE void cp_async_wait_group() {
 asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}

SGL_DEVICE uint4 ld_shared_v4(uint32_t smem) {
 uint4 v;
 asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(smem));
 return v;
}

SGL_DEVICE void wgmma_fence() {
 asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
SGL_DEVICE void wgmma_commit_group() {
 asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int kPending>
SGL_DEVICE void wgmma_wait_group() {
 asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kPending) : "memory");
}

SGL_DEVICE uint64_t wgmma_desc(uint32_t smem, uint32_t lbo, uint32_t sbo) {
 return (uint64_t)((smem & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32);
}

SGL_DEVICE void fence_reg(uint32_t& r) {
 asm volatile("" : "+r"(r)::"memory");
}
SGL_DEVICE void fence_reg(float& r) {
 asm volatile("" : "+f"(r)::"memory");
}
template <typename T, int N>
SGL_DEVICE void fence_reg(T (&r)[N]) {
#pragma unroll
 for (int i = 0; i < N; ++i)
  fence_reg(r[i]);
}

template <int kRegs>
SGL_DEVICE void setmaxnreg_inc() {
 asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRegs));
}
template <int kRegs>
SGL_DEVICE void setmaxnreg_dec() {
 asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegs));
}

SGL_DEVICE void mma_m16n8k16_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
       : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
       : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

SGL_DEVICE void bar_sync(int32_t id, int32_t threads) {
 asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
SGL_DEVICE void bar_arrive(int32_t id, int32_t threads) {
 asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

SGL_DEVICE void cluster_barrier_arrive_relaxed() {
 asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
SGL_DEVICE void cluster_barrier_wait() {
 asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

SGL_DEVICE uint32_t mapa(uint32_t smem, uint32_t rank) {
 uint32_t remote;
 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem), "r"(rank));
 return remote;
}

SGL_DEVICE void st_async_v4(uint32_t dst_smem, uint32_t rank, uint32_t bar_smem, float4 v) {
 asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2,%3,%4,%5}, [%1];"
       :
       : "r"(mapa(dst_smem, rank)), "r"(mapa(bar_smem, rank)), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
       : "memory");
}

SGL_DEVICE float ex2_approx_ftz(float x) {
 float y;
 asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
 return y;
}

}

}
