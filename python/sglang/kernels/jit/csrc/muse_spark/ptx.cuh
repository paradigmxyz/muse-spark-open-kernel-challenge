#pragma once
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>
#include <cstdint>
namespace {
namespace muse_ptx {
constexpr uint32_t kHighHalfMask = 0xffff0000u;
constexpr int kMaxSmemPerBlock = 232448;
constexpr uint64_t kWaitTimeoutNs = 10ull * 1000 * 1000 * 1000;
constexpr uint32_t kWaitClockPolls = 1u << 10;
constexpr uint32_t kMbarSuspendHintNs = 1000000;
constexpr uint32_t kMbarSpinSleepNs = 32;
SGL_DEVICE uint64_t global_timer_ns() {
 uint64_t t;
 asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
 return t;
}
template <typename Ready, typename Pause>
SGL_DEVICE void wait_until(Ready ready, Pause pause) {
 for (uint32_t i = 0; i < kWaitClockPolls; ++i) {
  if (ready()) return;
  pause(i);
 }
 const uint64_t start = global_timer_ns();
 while (true) {
  for (uint32_t i = 0; i < kWaitClockPolls; ++i) {
   if (ready()) return;
   pause(kWaitClockPolls);
  }
  if (global_timer_ns() - start > kWaitTimeoutNs) __trap();
 }
}
template <typename Ready>
SGL_DEVICE void wait_until(Ready ready) {
 wait_until(ready, [](uint32_t) {});
}
SGL_DEVICE uint32_t smem_u32(const void* p) {
 return (uint32_t)__cvta_generic_to_shared(p);
}
SGL_DEVICE uint4 lds_u4(uint32_t a) {
 uint4 v;
 asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
 return v;
}
SGL_DEVICE uint2 lds_u2(uint32_t a) {
 uint2 v;
 asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
 return v;
}
SGL_DEVICE uint32_t lds_b32(uint32_t a) {
 uint32_t v;
 asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
 return v;
}
SGL_DEVICE uint32_t lds_h16(uint32_t a) {
 uint32_t v;
 asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(a));
 return v;
}
SGL_DEVICE void bar_sync(int id, int n) {
 asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
template <int N>
SGL_DEVICE void bar_sync(int id) {
 asm volatile("bar.sync %0, %1;\n" ::"r"(id), "n"(N) : "memory");
}
template <int ID, int N>
SGL_DEVICE void bar_sync() {
 asm volatile("bar.sync %0, %1;\n" ::"n"(ID), "n"(N) : "memory");
}
template <int ID>
SGL_DEVICE void bar_sync_id(int n) {
 asm volatile("bar.sync %0, %1;" ::"n"(ID), "r"(n) : "memory");
}
template <int N>
SGL_DEVICE void bar_arrive(int id) {
 asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "n"(N) : "memory");
}
template <int ID, int N>
SGL_DEVICE void bar_arrive() {
 asm volatile("bar.arrive %0, %1;\n" ::"n"(ID), "n"(N) : "memory");
}
template <int R>
SGL_DEVICE void setmaxnreg_dec() {
 asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(R));
}
template <int R>
SGL_DEVICE void setmaxnreg_inc() {
 asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(R));
}
SGL_DEVICE void mbar_init(uint32_t bar_s, int count) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar_s), "r"(count) : "memory");
}
SGL_DEVICE void mbar_init(uint64_t* bar, int count) {
 mbar_init(smem_u32(bar), count);
}
SGL_DEVICE void mbar_arrive1(uint32_t bar_s) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar_s) : "memory");
}
SGL_DEVICE bool mbar_try_wait(uint32_t bar_s, uint32_t parity) {
 uint32_t done;
 asm volatile(
   "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, "
   "p;\n}\n"
   : "=r"(done)
   : "r"(bar_s), "r"(parity), "n"(kMbarSuspendHintNs)
   : "memory");
 return done != 0;
}
SGL_DEVICE void mbar_wait(uint32_t bar_s, uint32_t parity) {
 wait_until([&] { return mbar_try_wait(bar_s, parity); });
}
SGL_DEVICE bool mbar_spin_polls(uint32_t bar, int par) {
 uint32_t done;
 asm volatile(
   "{\n.reg .pred p, q;\n.reg .u32 n;\n"
   "mov.u32 n, %3;\n"
   "WAIT_%=:\n"
   "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
   "@p bra DONE_%=;\n"
   "nanosleep.u32 %4;\n"
   "sub.u32 n, n, 1;\n"
   "setp.ne.u32 q, n, 0;\n"
   "@q bra WAIT_%=;\n"
   "DONE_%=:\n"
   "selp.u32 %0, 1, 0, p;\n"
   "}\n"
   : "=r"(done)
   : "r"(bar), "r"(par), "n"(kWaitClockPolls), "n"(kMbarSpinSleepNs)
   : "memory");
 return done != 0;
}
SGL_DEVICE void mbar_wait_spin(uint32_t bar, int par) {
 wait_until([&] { return mbar_spin_polls(bar, par); });
}
SGL_DEVICE void proxy_async_shared() {
 asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
SGL_DEVICE void pdl_wait() {
 sglang::device::PDLWaitPrimary<true>();
}
SGL_DEVICE void pdl_go() {
 sglang::device::PDLTriggerSecondary<true>();
}
SGL_DEVICE void prefetch_global_l2(const void* p) {
 asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
}
SGL_DEVICE void cp_async_cg_16(uint32_t dst, const void* src) {
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
SGL_DEVICE void cp_async_ca_16(uint32_t dst, const void* src) {
 asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
SGL_DEVICE void cp_async_ca_8(uint32_t dst, const void* src) {
 asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(dst), "l"(src));
}
SGL_DEVICE void cp_async_ca_4(uint32_t dst, const void* src) {
 asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src));
}
template <bool kMemoryClobber = false>
SGL_DEVICE void cp_async_cg_16_zfill(uint32_t dst, const void* src, int src_bytes) {
 if constexpr (kMemoryClobber) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
 } else {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes));
 }
}
SGL_DEVICE void cp_async_cg_16_zfill_if(uint32_t dst, const void* src, int src_bytes, bool pred) {
 asm volatile(
   "{ .reg .pred q; setp.ne.b32 q, %3, 0; @q cp.async.cg.shared.global [%0], [%1], 16, %2; }" ::"r"(dst),
   "l"(src),
   "r"(src_bytes),
   "r"((int)pred));
}
SGL_DEVICE void cp_async_ca_4_zfill(uint32_t dst, const void* src, int src_bytes) {
 asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(src_bytes));
}
template <bool kMemoryClobber = false>
SGL_DEVICE void cp_async_commit() {
 if constexpr (kMemoryClobber) {
  asm volatile("cp.async.commit_group;" ::: "memory");
 } else {
  asm volatile("cp.async.commit_group;" ::);
 }
}
template <int N, bool kMemoryClobber = false>
SGL_DEVICE void cp_async_wait() {
 if constexpr (kMemoryClobber) {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
 } else {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
 }
}
SGL_DEVICE void cp_async_wait_all() {
 cp_async_wait<0, true>();
}
SGL_DEVICE float bf16_lo(uint32_t r) {
 return __uint_as_float(r << 16);
}
SGL_DEVICE float bf16_hi(uint32_t r) {
 return __uint_as_float(r & kHighHalfMask);
}
SGL_DEVICE uint32_t bf16x2(float lo, float hi) {
 uint32_t d;
 asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(d) : "f"(lo), "f"(hi));
 return d;
}
SGL_DEVICE void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
   : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
SGL_DEVICE void stmatrix_x4(uint32_t addr, const uint32_t (&r)[4]) {
 asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
        "r"(r[0]),
        "r"(r[1]),
        "r"(r[2]),
        "r"(r[3])
        : "memory");
}
SGL_DEVICE void ldmatrix_x4(uint32_t addr, uint32_t (&r)[4]) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
        : "memory");
}
template <bool kMemoryClobber = true>
SGL_DEVICE void ldmatrix_x4_trans(uint32_t addr, uint32_t (&r)[4]) {
 if constexpr (kMemoryClobber) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
         : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
         : "r"(addr)
         : "memory");
 } else {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
         : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
         : "r"(addr));
 }
}
SGL_DEVICE void stmatrix_x4_trans(uint32_t addr, const uint32_t (&r)[4]) {
 asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
        "r"(r[0]),
        "r"(r[1]),
        "r"(r[2]),
        "r"(r[3])
        : "memory");
}
SGL_DEVICE void wg_fence() {
 asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wg_commit() {
 asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N = 0>
SGL_DEVICE void wg_wait() {
 asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
}
}
