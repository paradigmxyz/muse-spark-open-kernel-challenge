"""CUDA definitions shared by the Muse Spark MoE engines (WGMMA and wide).

The engine-specific kernels, layouts and dispatch are in muse_spark_moe_kernels.py and muse_spark_moe_wgmma_source.py.
"""

CUDA_MMA_AND_MEMORY_HELPERS = r'''
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
'''

CUDA_BF16_AND_SYNC_HELPERS = r'''__device__ __forceinline__ uint4 lds128s(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
// Broadcast the selected scale half, retaining mul.rn.bf16x2 and its operands.
__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
  u32 d;
  asm("{\n\t.reg .b16 hl, hh;\n\t.reg .b32 hb;\n\tmov.b32 {hl, hh}, %2;\n\tmov.b32 hb, {hl, hl};\n\t"
      "mul.rn.bf16x2 %0, %1, hb;\n\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
  u32 d;
  asm("{\n\t.reg .b16 hl, hh;\n\t.reg .b32 hb;\n\tmov.b32 {hl, hh}, %2;\n\tmov.b32 hb, {hh, hh};\n\t"
      "mul.rn.bf16x2 %0, %1, hb;\n\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ u32 f2bf(float v) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r;
}

'''

CUDA_PDL_AND_ACTINFO_HELPERS = r'''__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ uint4 pdl_load_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int pdl_load_i(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float pdl_load_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
'''

CUDA_SILU_AND_SCALE_HELPERS = r'''__device__ __forceinline__ float silu(float x) {
  const float e = __expf(-x);
  float d, v;
  asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(1.f), "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(v) : "f"(x), "f"(d));
  return v;
}
__device__ __forceinline__ float swiglu(float gate, float up) {
  float v;
  asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(v) : "f"(silu(gate)), "f"(up));
  return v;
}
__device__ __forceinline__ u32 scale_result(float acc, float sc) {
  // Marlin's write_result: float2num BEFORE __hmul2; sc is BF16, encoded by 2^119.
  const u32 sb = f2bf(sc);
  return hmul2(f2bf(acc), sb | (sb << 16)) & 0xffffu;
}
'''
