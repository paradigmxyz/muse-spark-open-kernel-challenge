"""Prefill path of the Muse Spark W4A16 MoE: an NVFP4 grouped GEMM for large token counts on the same weight bank.

For M >= MIN_T tokens it runs on each layer's bank (kperm3 + SC6) as it is (a GEMM stage is 4 whole bank chunks, see
FP4MOE_CH): route align, gather into a swizzled image, gate/up GEMM with SwiGLU, down GEMM, post-expert norm and top-k
sum. Same NVFP4 values and the same norm forms as the decode kernels (the input arrives already pre-normed; the post
norm is 1 + w with eps 1e-8).
Memory: 2 activation images for min(M, CHUNK) tokens are taken from the caching allocator inside run() and released
at return, like Marlin's own intermediate caches; nothing stays resident.
"""
import os

import torch

ON = True
MIN_T = 1536  # from here on the grouped GEMM beats the decode kernels
CHUNK = 16384  # tokens per pass: bounds the two activation images (~1 GB each at 16384 tokens)
_N_LOCAL, _D = 32, 4096
_SH = {}  # device index -> launch facts
TESTED = False


def off():
    """Self-test or build failed: no prefill path for this process."""
    global ON
    ON = False
    _SH.clear()

def _wgmma_fn(n):
    """wgmma m64n{n}k16 bf16, A from registers (RS), B from a shared-memory descriptor."""
    nr = n // 2
    regs = ",".join(f"%{i}" for i in range(nr))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
    return f"""
__device__ __forceinline__ void wgmma_n{n}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int sc) {{
#if HAS_WGMMA
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nr + 4}, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nr},%{nr + 1},%{nr + 2},%{nr + 3}}}, %{nr + 5}, p, 1, 1, 0;\\n}}\\n"
    : {outs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(sc), "l"(desc));
#endif
}}
"""


PREFILL_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define HAS_WGMMA 1
#else
#define HAS_WGMMA 0
#endif

// programmatic dependent launch: every kernel launches its dependents at once and waits for the previous grid
__device__ __forceinline__ void g2_trigger() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void g2_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
template<typename K,typename... A> void g2_launch(K k,int grid,int threads,int smem,cudaStream_t stream,A... args) {
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(threads);
  cfg.dynamicSmemBytes=smem;cfg.stream=stream;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed=1;cfg.attrs=&attr;cfg.numAttrs=1;
  auto err=cudaLaunchKernelEx(&cfg,k,args...);TORCH_CHECK(err==cudaSuccess,cudaGetErrorString(err));
}

#define KD 4096
#define NCH 64
#define BLK 4608
#define WSTG (8 * BLK)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t rotr(uint32_t q, int n) { return __funnelshift_r(q, q, n); }
__device__ __forceinline__ uint4 lds16(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ uint32_t lds4(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint2 lds8(uint32_t a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v;
}
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u)); return d;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void cbar() { asm volatile("bar.sync 1, 256;" ::: "memory"); }  // consumer warps only

// PRMTSC: two normal E4M3 block scales (0x40..0x7E) -> bf16x2 * 2^64 via 1 IMAD (FMA pipe) + 2 PRMT. v = the W4A16 MoE
// bank's SC6 form: two 6-bit fields (rows g, then g + 8), scale byte = field + 0x40.
__device__ __forceinline__ void scale_pair_sc6(uint32_t v, uint32_t k16, uint32_t& sA, uint32_t& sB) {
  const uint32_t p = (((v & 0x3Fu) | ((v << 10) & 0x3F0000u)) + 0x00400040u) * k16 + 0x5C005C00u;
  sA = __byte_perm(p, p, 0x1010u);
  sB = __byte_perm(p, p, 0x3232u);
}
__device__ __forceinline__ uint32_t bf2_u32(float x0, float x1) {
  __nv_bfloat162 b = __floats2bfloat162_rn(x0, x1);
  return *(const uint32_t*)&b;
}
__device__ __forceinline__ void sts4(uint32_t saddr, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(saddr), "r"(v) : "memory");
}
// 8 E2M1 codes of one the W4A16 MoE word -> the 4 bf16x2 A registers (rows g, g+8, g, g+8) * 2^-62 (with the 2^64 scales). Exact.
__device__ __forceinline__ void decode_bank(uint32_t q, uint32_t sA, uint32_t sB, uint32_t* a) {
  a[0] = bmul(q & 0x81C081C0u, sA);
  a[1] = bmul(rotr(q, 28) & 0x81C081C0u, sB);
  a[2] = bmul(rotr(q, 22) & 0x81C081C0u, sA);
  a[3] = bmul((rotr(q, 26) & 0x80C080C0u) | (rotr(q, 18) & 0x01000100u), sB);
}
__device__ __forceinline__ void wg_fence() {
#if HAS_WGMMA
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if HAS_WGMMA
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void wg_wait() {
#if HAS_WGMMA
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
template <int N> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
// K-major, 128B-swizzled B tile: SBO = 1024 B (8 rows x 128 B), LBO unused (1), layout type SWIZZLE_128B.
__device__ __forceinline__ uint64_t mk_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
@@WGMMA@@
template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc, int sc);
template <> __device__ __forceinline__ void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t desc, int sc) { wgmma_n64(d, a[0], a[1], a[2], a[3], desc, sc); }
template <> __device__ __forceinline__ void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t desc, int sc) { wgmma_n128(d, a[0], a[1], a[2], a[3], desc, sc); }
template <> __device__ __forceinline__ void wgmma_rs<192>(float* d, const uint32_t* a, uint64_t desc, int sc) { wgmma_n192(d, a[0], a[1], a[2], a[3], desc, sc); }
template <> __device__ __forceinline__ void wgmma_rs<256>(float* d, const uint32_t* a, uint64_t desc, int sc) { wgmma_n256(d, a[0], a[1], a[2], a[3], desc, sc); }

// ---------------- gather ----------------
// One CTA per token: [rmsnorm(x[tok]) * w, or with norm == 0 x[tok] unchanged] -> every local route's row of the image.
// Thread i: chunk i/4, k16 step i%4.
template <int BMT>
__global__ void __launch_bounds__(256) gather_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
    const int* __restrict__ inv, uint8_t* __restrict__ out, float eps, int norm) {
  g2_trigger();g2_wait();
  const int tok = blockIdx.x, i = threadIdx.x, c = i >> 2, j = i & 3;
  {  // no local route: nothing to write (expert stealing's launches are empty on most ranks)
    int any = 0;
    for (int s = 0; s < 8; ++s) any |= inv[tok * 8 + s] >= 0;
    if (!any) return;
  }
  // unit 2j: logical t*16+4j+{0,1} for t = 0..3; unit 2j+1: t*16+4j+{2,3}
  uint32_t u0[4], u1[4];
  if (norm) {
    float v[16];
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const int l = c * 64 + t * 16 + 4 * j;
      const uint2 q = *(const uint2*)(x + (size_t)tok * KD + l);
      const __nv_bfloat162* h = (const __nv_bfloat162*)&q;
      float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]);
      v[4 * t] = a.x; v[4 * t + 1] = a.y; v[4 * t + 2] = b.x; v[4 * t + 3] = b.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 16; k++) ss += v[k] * v[k];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float red[8];
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) tot += red[k];
    const float r = rsqrtf(tot / KD + eps);
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const int l = c * 64 + t * 16 + 4 * j;
      __nv_bfloat162 p0 = __floats2bfloat162_rn(v[4 * t] * r * w[l], v[4 * t + 1] * r * w[l + 1]);
      __nv_bfloat162 p1 = __floats2bfloat162_rn(v[4 * t + 2] * r * w[l + 2], v[4 * t + 3] * r * w[l + 3]);
      u0[t] = *(uint32_t*)&p0; u1[t] = *(uint32_t*)&p1;
    }
  } else {  // input already normalized: copy the bf16 bits
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const int l = c * 64 + t * 16 + 4 * j;
      const uint2 q = *(const uint2*)(x + (size_t)tok * KD + l);
      u0[t] = q.x; u1[t] = q.y;
    }
  }
  for (int s = 0; s < 8; s++) {
    const int p = inv[tok * 8 + s];
    if (p < 0) continue;
    const int b = p / BMT, rr = p % BMT;
    uint8_t* row = out + (((size_t)b * NCH + c) * BMT + rr) * 128;
    *(uint4*)(row + (((2 * j) ^ (rr & 7)) << 4)) = make_uint4(u0[0], u0[1], u0[2], u0[3]);
    *(uint4*)(row + (((2 * j + 1) ^ (rr & 7)) << 4)) = make_uint4(u1[0], u1[1], u1[2], u1[3]);
  }
}

void moe_gather(torch::Tensor x, torch::Tensor w, torch::Tensor inv, torch::Tensor out, int64_t bmt, double eps, int64_t norm) {
  TORCH_CHECK(bmt == 64, "moe_gather: bmt must be 64");
  g2_launch(gather_kernel<64>, (int)x.size(0), 256, 0, at::cuda::getCurrentCUDAStream(), (const __nv_bfloat16*)x.data_ptr(),
      norm ? w.data_ptr<float>() : (float*)nullptr, inv.data_ptr<int>(), out.data_ptr<uint8_t>(), (float)eps, (int)norm);
}

// ---------------- align ----------------
// Routes -> per-expert 64-row blocks; each expert's blocks become row tiles of 4, then one of 2 and/or 1 (largest
// first: LPT order for the static persistent schedule). rt[0..2][r] = (expert, first block, blocks); *nrt = row tiles.
// sc: int32 [96] zeroed: [0, 32) counts, [32, 64) fill, [64, 96) row offsets.
__global__ void __launch_bounds__(1024) count_kernel(const int* __restrict__ ids, int n, int* __restrict__ sc) {
  g2_trigger();g2_wait();
  __shared__ int h[32];
  const int tid = threadIdx.x, i = blockIdx.x * 1024 + tid;
  if (tid < 32) h[tid] = 0;
  __syncthreads();
  if (i < n) { const int e = ids[i]; if (e < 32) atomicAdd(&h[e], 1); }
  __syncthreads();
  if (tid < 32 && h[tid]) atomicAdd(&sc[tid], h[tid]);
}

__global__ void __launch_bounds__(96) plan_kernel(int* __restrict__ sc, int max_rt, int* __restrict__ rt,
    int* __restrict__ nrt) {
  g2_trigger();g2_wait();
  __shared__ int tot[3];
  const int tid = threadIdx.x, w = tid >> 5, e = tid & 31;
  const int nb = (sc[e] + 63) / 64;
  int v = nb;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(0xffffffffu, v, o); if (e >= o) v += u; }
  const int b0 = v - nb;  // first block of expert e
  if (w == 0) sc[64 + e] = b0 * 64;
  const int q4 = nb >> 2, r = nb & 3;
  // 3 leftover blocks run as one N192 tile (25 + 96 clk per RS wgmma vs 89 + 57 for N128 + N64)
  const int sz = w == 0 ? 4 : w == 1 ? r : 1, cnt = w == 0 ? q4 : w == 1 ? (r >> 1) : (r == 1);
  int x = cnt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(0xffffffffu, x, o); if (e >= o) x += u; }
  if (e == 31) tot[w] = x;
  __syncthreads();
  int base = x - cnt;
  for (int k = 0; k < w; k++) base += tot[k];
  const int bs = b0 + (w == 0 ? 0 : w == 1 ? 4 * q4 : 4 * q4 + (r & 2));
  // a one-block tile with <= 32 / <= 16 live rows (a small expert, or a multi-block expert's tail block) runs at
  // N = 32 / 16 (size codes 8 / 9): each RS wgmma costs ~25 clk + N/2, so small N is cheaper; rows past the expert's
  // count are padding nobody reads
  const int tail = sc[e] - 64 * (nb - 1);
  const int code = sz == 1 && tail <= 16 ? 9 : sz == 1 && tail <= 32 ? 8 : sz;
  for (int k = 0; k < cnt; k++) { rt[base + k] = e; rt[max_rt + base + k] = bs + sz * k; rt[2 * max_rt + base + k] = code; }
  if (tid == 0) *nrt = tot[0] + tot[1] + tot[2];
}

__global__ void __launch_bounds__(1024) rank_kernel(const int* __restrict__ ids, int n, int* __restrict__ sc,
    int* __restrict__ inv) {
  g2_trigger();g2_wait();
  __shared__ int h[32], base[32];
  const int tid = threadIdx.x, i = blockIdx.x * 1024 + tid;
  if (tid < 32) h[tid] = 0;
  __syncthreads();
  int e = 32, rk = 0;
  if (i < n) { e = ids[i]; if (e < 32) rk = atomicAdd(&h[e], 1); }
  __syncthreads();
  if (tid < 32) base[tid] = h[tid] ? atomicAdd(&sc[32 + tid], h[tid]) : 0;
  __syncthreads();
  if (i < n) inv[i] = e < 32 ? sc[64 + e] + base[e] + rk : -1;
}

void moe_align2(torch::Tensor ids, torch::Tensor inv, torch::Tensor rt, torch::Tensor nrt, torch::Tensor sc) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int n = ids.numel(), g = (n + 1023) / 1024;
  g2_launch(count_kernel,g, 1024, 0, st,ids.data_ptr<int>(), n, sc.data_ptr<int>());
  g2_launch(plan_kernel,1, 96, 0, st,sc.data_ptr<int>(), (int)(rt.numel() / 3), rt.data_ptr<int>(), nrt.data_ptr<int>());
  g2_launch(rank_kernel,g, 1024, 0, st,ids.data_ptr<int>(), n, sc.data_ptr<int>(), inv.data_ptr<int>());
}

// ---------------- gemm2 ----------------
#define XSLOT 32768
#define NXS2 (WG ? 4 : 1)  // the mma.sync path (local GPUs: ~99 KB smem) releases each X stage right after use
#define NWS2 (WG ? 2 : 1)

// Both GEMMs read the weight bank itself. Bank: 8960 B chunks of 64 rows x 256 K (8192 code bytes, then the SC6 scale
// planes W 512 B and H 256 B), chunk id = (row / 256) * 64 + (K / 256) * 4 + (row % 256) / 64. A row tile is 8
// consecutive 16-row blocks (warp w = block w), so a stage (128 rows x 512 K) is 4 whole chunks, 2 contiguous pairs:
// one pair per 256-K half, each pair = the tile's two 64-row quarters. In a chunk, for 16-row block b, lane (g, t),
// 64-K chunk p, 16-K group i: code word 128 b + 512 i + 16 g + 4 p + t; the scales of (b, g, p) are thread
// th = 32 b + 4 g + p of the planes (4 B at W + 4 th, 2 B at H + 2 th, read as one 48-bit value), 6-bit fields 2 t
// (row g) and 2 t + 1 (row g + 8).
// Gate/up rows (w4a16_moe kperm3 order): a block is 8 units, gate rows 0-7 and up rows 8-15. Row g of block w of row
// tile nt is the unit the down GEMM reads as K column 16 (nt & 3) + 8 (w & 1) + 2 (w >> 1) + (g & 1) of its X chunk
// (nt & ~3) + (g >> 1): the gate/up epilogue stores it there.
#define FP4MOE_CH 8960

// The the W4A16 MoE chunk of K half 0 that holds a warp's rows of row tile nt of expert e (sector s, half hf: + (8 s + 4 hf) chunks).
__device__ __forceinline__ const uint8_t* tile_src(const uint8_t* bank, int e, int mt_per_expert, int nt, int warp) {
  return bank + ((size_t)e * mt_per_expert * 4 + (nt >> 1) * 64 + 2 * (nt & 1) + (warp >> 2)) * FP4MOE_CH;
}

// One SX warp's weights of sector s (16 rows x 512 K) into its private BLK slot, per K half: the warp's 4 code runs
// of 512 B, then at 4096 + 192 hf its W (128 B) and H (64 B) scale pieces.
__device__ __forceinline__ void sx_issue(uint32_t dst, const uint8_t* own, int s, int warp, uint32_t bar) {
  mb_expect(bar, 2 * (4 * 512 + 192));
#pragma unroll
  for (int hf = 0; hf < 2; hf++) {
    const uint8_t* ch = own + (size_t)(8 * s + 4 * hf) * FP4MOE_CH;
#pragma unroll
    for (int i = 0; i < 4; i++) bulk_g2s(dst + (4 * hf + i) * 512, ch + 2048 * i + 512 * (warp & 3), 512, bar);
    bulk_g2s(dst + 4096 + 192 * hf, ch + 8192 + 128 * (warp & 3), 128, bar);
    bulk_g2s(dst + 4096 + 192 * hf + 128, ch + 8704 + 64 * (warp & 3), 64, bar);
  }
}

// One row tile of NB 64-row blocks (N = 64 * NB tokens per weight decode), or with SX a one-block N16/N32 tile on
// private weight rings with compact X (only the N live rows of each 64-K chunk: N * 128 B, 256 / N chunks per slot);
// SX B fragments by ldmatrix x4; N16 splits each accumulator into 2 mma chains; nextwb: the warp's weights of its next
// SX tile, whose first NWS2 stages it issues into the slots its last stages free (pre: this tile's were issued that way).
// SX tiles never use wgmma (mma.sync on the decoded A registers).
template <int NB, bool GATED, bool WG, int N, bool SX>
__device__ __forceinline__ void consume_tile(uint8_t* xring, uint8_t* wring, uint8_t* epi, uint32_t xfull,
    uint32_t xempty, uint32_t wfull, uint32_t wempty, int& xs, int& ws, float gs, int b0, int nt,
    uint8_t* __restrict__ out, int tid, const uint8_t* ownwb, uint32_t ownbars,
    const uint8_t* nextwb, bool pre, uint32_t k16) {
  constexpr bool USE_WG = WG && !SX;
  constexpr int CPS = SX ? 256 / N : 4 / NB;  // CPS 64-K chunks per 32 KB X slot: small tiles keep more K in flight
  constexpr int CB = SX ? N * 128 : NB * 8192, CH = SX && N == 16 ? 2 : 1;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int xs0 = xs;
  if (SX && lane == 0 && !pre) {
#pragma unroll
    for (int ss = 0; ss < NWS2; ss++) {
      const uint32_t bar = ownbars + (warp * NWS2 + ss) * 8;
      sx_issue(smem_u32(wring + (warp * NWS2 + ss) * BLK), ownwb, ss, warp, bar);
    }
  }
  float acc[CH * N / 2];
  constexpr int D = NB >= 3 ? 1 : 2;  // wgmma groups in flight while the next chunk decodes (small N: decode must hide behind 2)
  uint32_t A[D + 1][16];
#pragma unroll
  for (int i = 0; i < CH * N / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int s = 0; s < 8; s++) {  // rolled: the 64-chunk unroll (~110 KB of code per tile) was instruction-fetch bound
    const int wsl = SX ? s % NWS2 : ws % NWS2;
    mb_wait(SX ? ownbars + (warp * NWS2 + wsl) * 8 : wfull + 8 * wsl,
            SX ? (s / NWS2) & 1 : (ws / NWS2) & 1);
    uint32_t sA_st[8], sB_st[8];
    uint32_t wch[2];  // the lane's code word 0 per K half
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      // SX: the private slot (sx_issue layout). Else the stage image: 4 chunks, index 2 hf + (rows' 64-row quarter)
      const uint32_t ch = smem_u32(wring) + (SX ? (warp * NWS2 + wsl) * BLK : wsl * WSTG + (2 * hf + (warp >> 2)) * FP4MOE_CH);
      const uint32_t codes = SX ? ch + 2048 * hf : ch + 512 * (warp & 3);
      const uint32_t pw = SX ? ch + 4096 + 192 * hf : ch + 8192 + 128 * (warp & 3);
      const uint32_t ph = SX ? pw + 128 : ch + 8704 + 64 * (warp & 3);
      const uint4 sw = lds16(pw + 16 * g);  // threads 4 g + p, p = 0..3
      const uint2 sh = lds8(ph + 8 * g);
      const uint32_t w4[4] = {sw.x, sw.y, sw.z, sw.w};
      const uint32_t h4[4] = {sh.x & 0xFFFFu, sh.x >> 16, sh.y & 0xFFFFu, sh.y >> 16};
#pragma unroll
      for (int p = 0; p < 4; p++)
        scale_pair_sc6((uint32_t)((w4[p] | (uint64_t)h4[p] << 32) >> (12 * t)), k16, sA_st[4 * hf + p], sB_st[4 * hf + p]);
      wch[hf] = codes + 64 * g + 4 * t;
    }
    // SX (CPS >= 8): the stage's 8 chunks share one X slot; its address and parity once per stage
    const int sls = xs0 + s * 8 / CPS, pos0 = s * 8 % CPS;
    const uint32_t xstage = smem_u32(xring + (sls % NXS2) * XSLOT + pos0 * CB);
#pragma unroll
    for (int c = 0; c < 8; c++) {
      const int q = s * 8 + c, sl = SX ? sls : xs0 + q / CPS, xsl = sl % NXS2;
      constexpr int WS = SX ? 512 : 2048;  // bytes between 16-K groups
      const uint32_t wa = wch[c >> 2] + 16 * (c & 3);
      const uint4 w = make_uint4(lds4(wa), lds4(wa + WS), lds4(wa + 2 * WS), lds4(wa + 3 * WS));
      const uint32_t sA = sA_st[c], sB = sB_st[c];
      if (c == 7) {
        __syncwarp();
        if (lane == 0) {
          if (SX) {
            if (s + NWS2 < 8) {
              const uint32_t bar = ownbars + (warp * NWS2 + wsl) * 8;
              sx_issue(smem_u32(wring + (warp * NWS2 + wsl) * BLK), ownwb, s + NWS2, warp, bar);
            } else if (nextwb) {
              const uint32_t bar = ownbars + (warp * NWS2 + wsl) * 8;
              sx_issue(smem_u32(wring + (warp * NWS2 + wsl) * BLK), nextwb, s + NWS2 - 8, warp, bar);
            }
          } else mb_arrive(wempty + 8 * wsl);
        }
      }
      if (SX ? c == 0 && pos0 == 0 : q % CPS == 0) mb_wait(xfull + 8 * xsl, (sl / NXS2) & 1);
      uint32_t* a = A[c % (D + 1)];  // static after unrolling c
      if (USE_WG) {
        wg_wait<D>();  // chunk c-D-1 is done: free its slot if it was the slot's last chunk
        if (c >= D + 1 && (c - D - 1) % CPS == CPS - 1) {
          __syncwarp(); if (lane == 0) mb_arrive(xempty + 8 * ((xs0 + s * (8 / CPS) + (c - D - 1) / CPS) % NXS2));
        }
      }
      decode_bank(w.x, sA, sB, a); decode_bank(w.y, sA, sB, a + 4); decode_bank(w.z, sA, sB, a + 8); decode_bank(w.w, sA, sB, a + 12);
      const uint32_t xbase = SX ? xstage + c * CB : smem_u32(xring + xsl * XSLOT + (q % CPS) * CB);
      if constexpr (SX) {
#pragma unroll
        for (int jn = 0; jn < N / 8; jn++)
#pragma unroll
          for (int jp = 0; jp < 2; jp++) {  // matrices (j, seg) = (2jp, 0), (2jp, 1), (2jp+1, 0), (2jp+1, 1): unit 4jp + lane/8
            const int ln = 8 * jn + (lane & 7);
            const uint32_t addr = xbase + ln * 128 + (((4 * jp + (lane >> 3)) ^ (ln & 7)) << 4);
            uint32_t b0, b1, b2, b3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
            const int j = 2 * jp;
            mma(acc + (j % CH) * (N / 2) + 4 * jn, a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3], b0, b1);
            mma(acc + ((j + 1) % CH) * (N / 2) + 4 * jn, a[4 * j + 4], a[4 * j + 5], a[4 * j + 6], a[4 * j + 7], b2, b3);
          }
        if (c == 7 && pos0 == CPS - 8) { __syncwarp(); if (lane == 0) mb_arrive(xempty + 8 * xsl); }
      } else if constexpr (USE_WG) {
        fence_acc<N / 2>(acc);
        wg_fence();
        const uint64_t desc = mk_desc(xbase);
#pragma unroll
        for (int j = 0; j < 4; j++) wgmma_rs<N>(acc, a + 4 * j, desc + 2 * j, 1);
        wg_commit();
        fence_acc<N / 2>(acc);
      } else {
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int jn = 0; jn < N / 8; jn++) {
            const int n = 8 * jn + g;
            const uint32_t rb = xbase + n * 128 + 4 * t;
            const uint32_t bA = lds4(rb + (((2 * j) ^ (n & 7)) << 4));
            const uint32_t bB = lds4(rb + (((2 * j + 1) ^ (n & 7)) << 4));
            mma(acc + 4 * jn, a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3], bA, bB);
          }
        if (c % CPS == CPS - 1) { __syncwarp(); if (lane == 0) mb_arrive(xempty + 8 * xsl); }
      }
    }
    if (USE_WG) {  // drain at the stage end: no wgmma group crosses the loop back-edge (else ptxas serializes)
      wg_wait<0>();
      fence_acc<N / 2>(acc);
      __syncwarp();
      if (lane == 0)
        for (int k = (7 - D) / CPS; k < 8 / CPS; k++) mb_arrive(xempty + 8 * ((xs0 + s * (8 / CPS) + k) % NXS2));
    }
    ws++;
  }
  xs = xs0 + 64 / CPS;
  if (CH == 2) {
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[i] += acc[(CH - 1) * N / 2 + i];
  }
  // epilogue; gate/up: each unit to its K column of the down GEMM's X image (FP4MOE_CH note), 2 blocks per cbar() pair
  const uint32_t sel = (lane & 4) ? 0x3276u : 0x5410u;
  const uint32_t esm = smem_u32(epi);
  const int g_lo = g & 1, g_hi4 = (g >> 1) << 2;
  if (GATED) {
#pragma unroll
    for (int jb0 = 0; jb0 < NB; jb0 += 2) {
      cbar();
#pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        const int jb = jb0 + sub;
        if (jb < NB) {
          const uint32_t ebuf = esm + sub * 8192;
#pragma unroll
          for (int jn = 0; jn < (N < 64 ? N / 8 : 8); jn++) {
            const float gt0 = acc[4 * (8 * jb + jn) + 0] * gs, up0 = acc[4 * (8 * jb + jn) + 2] * gs;
            const float gt1 = acc[4 * (8 * jb + jn) + 1] * gs, up1 = acc[4 * (8 * jb + jn) + 3] * gs;
            const uint32_t p01 = bf2_u32(gt0 / (1.f + __expf(-gt0)) * up0, gt1 / (1.f + __expf(-gt1)) * up1);
            const uint32_t out32 = __byte_perm(p01, __shfl_xor_sync(0xffffffff, p01, 4), sel);
            const int r = 8 * jn + 2 * t + g_lo;  // 16 B piece 8 r + 2 (chunk g >> 1) + (half of the row's 32 B, X swizzle)
            sts4(ebuf + ((8 * r + (g & 6) + ((warp ^ r) & 1)) << 4) + (warp >> 1) * 4, out32);
          }
        }
      }
      cbar();
#pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        const int jb = jb0 + sub;
        if (jb < NB) {
          uint8_t* dst = out + ((size_t)(b0 + jb) * NCH + (nt & ~3)) * 8192;
          const uint32_t ebuf = esm + sub * 8192;
          constexpr int NQ = (N < 64 ? N * 8 : 512);
          for (int i = tid; i < NQ; i += 256) {  // piece i = 8 r + 2 m + half: chunk m, row r, columns 16 (nt & 3) ..
            const int r = i >> 3;
            *(uint4*)(dst + ((i >> 1) & 3) * 8192 + r * 128 + ((((nt ^ (r >> 1)) & 3) << 5) | ((i & 1) << 4))) = lds16(ebuf + i * 16);
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int jb = 0; jb < NB; jb++) {
      cbar();
#pragma unroll
      for (int jn = 0; jn < (N < 64 ? N / 8 : 8); jn++) {
        const int r = 8 * jn + 2 * t + g_lo;
        const uint32_t p_lo = bf2_u32(acc[4 * (8 * jb + jn) + 0] * gs, acc[4 * (8 * jb + jn) + 1] * gs);
        const uint32_t p_hi = bf2_u32(acc[4 * (8 * jb + jn) + 2] * gs, acc[4 * (8 * jb + jn) + 3] * gs);
        const uint32_t out_lo = __byte_perm(p_lo, __shfl_xor_sync(0xffffffff, p_lo, 4), sel);
        const uint32_t out_hi = __byte_perm(p_hi, __shfl_xor_sync(0xffffffff, p_hi, 4), sel);
        sts4(esm + r * 256 + (((2 * warp) ^ (r & 7)) << 4) + g_hi4, out_lo);
        sts4(esm + r * 256 + (((2 * warp + 1) ^ (r & 7)) << 4) + g_hi4, out_hi);
      }
      cbar();
      constexpr int NQ2 = (N < 64 ? N : 64) * 16;
      for (int i = tid; i < NQ2; i += 256) {
        const int r = i >> 4, k = i & 15;
        *(uint4*)(out + ((size_t)((b0 + jb) * 64 + r) * KD + nt * 128) * 2 + k * 16) =
            lds16(esm + r * 256 + ((k ^ (r & 7)) << 4));
      }
    }
  }
}

// Persistent grouped GEMM over (row tile, 128 weight rows). Warps 0-7: two consumer warpgroups; warpgroup 2: producer
// (one thread issues bulk copies; the warpgroup gives its registers to the consumers via setmaxnreg).
// Row-tile codes in rt[2][r]: 1..4 = blocks of 64 rows (N = 64..256); 8 / 9 = one block at N = 32 / 16 (SX).
template <bool GATED, bool WG>
__global__ void __launch_bounds__(384, 1) gemm2_kernel(const uint8_t* __restrict__ bank, const uint8_t* __restrict__ xin,
    const float* __restrict__ gsc, const int* __restrict__ rt, int max_rt, const int* __restrict__ nrt,
    uint8_t* __restrict__ out, int mt_per_expert, uint32_t k16) {
  g2_trigger();g2_wait();
  if (!*nrt) return;  // empty chain (a steal launch with no rows): skip the smem / mbarrier / setmaxnreg setup
  constexpr int NT = GATED ? 64 : 32;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* xring = sm;
  uint8_t* wring = xring + NXS2 * XSLOT;
  uint8_t* epi = wring + NWS2 * WSTG;
  uint64_t* bars = (uint64_t*)(epi + 16384);
  const uint32_t xfull = smem_u32(bars), xempty = xfull + 8 * NXS2, wfull = xempty + 8 * NXS2, wempty = wfull + 8 * NWS2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (WG != (bool)HAS_WGMMA) return;  // device code only for the path this arch runs
  const uint32_t ownbars = wempty + 8 * NWS2, donebar = ownbars + 8 * 8 * NWS2;
  const int num_tiles = *nrt * NT;
  if (tid == 0) {
    for (int i = 0; i < 8 * NWS2; i++) mb_init(ownbars + 8 * i, 1);
    mb_init(donebar, 8);
    for (int i = 0; i < NXS2; i++) { mb_init(xfull + 8 * i, 1); mb_init(xempty + 8 * i, 8); }
    for (int i = 0; i < NWS2; i++) { mb_init(wfull + 8 * i, 1); mb_init(wempty + 8 * i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp >= 8) {
#if HAS_WGMMA
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
#endif
    if (warp == 8 && lane == 0) {
      int xs = 0, ws = 0, small_done = 0;
      for (int k = 0; k * (int)gridDim.x < num_tiles; k++) {  // snake order: balances LPT-sorted tile sizes per SM
        const int tile = (k & 1) ? (k + 1) * gridDim.x - 1 - blockIdx.x : k * gridDim.x + blockIdx.x;
        if (tile >= num_tiles) continue;
        const int r = tile / NT, nt = tile % NT, e = rt[r], b0 = rt[max_rt + r], nb = rt[2 * max_rt + r];
        const uint8_t* wb = tile_src(bank, e, mt_per_expert, nt, 0);
        if (nb > 4) {  // compact X (consume_tile SX): the first N rows of each chunk, 256 / N chunks per slot
          const int n = nb == 9 ? 16 : 32, cps = 256 / n;
          for (int q = 0; q < NCH; q += cps) {
            const int xsl = xs % NXS2;
            mb_wait(xempty + 8 * xsl, ((xs / NXS2) & 1) ^ 1);
            mb_expect(xfull + 8 * xsl, 32768);
            for (int j = 0; j < cps; j++)
              bulk_g2s(smem_u32(xring + xsl * XSLOT + j * n * 128), xin + ((size_t)b0 * NCH + q + j) * 8192, n * 128,
                       xfull + 8 * xsl);
            xs++;
          }
          ws += 8;
        } else
        for (int s = 0; s < 8; s++) {
          const int wsl = ws % NWS2;
          mb_wait(wempty + 8 * wsl, ((ws / NWS2) & 1) ^ 1);
          mb_expect(wfull + 8 * wsl, 4 * FP4MOE_CH);  // 2 chunk pairs: K half hf, the tile's two 64-row quarters
#pragma unroll
          for (int hf = 0; hf < 2; hf++)
            bulk_g2s(smem_u32(wring + wsl * WSTG + 2 * hf * FP4MOE_CH), wb + (size_t)(8 * s + 4 * hf) * FP4MOE_CH, 2 * FP4MOE_CH,
                     wfull + 8 * wsl);
          ws++;
          const int nbk = nb, cps = 4 / nbk;
          for (int c = 0; c < 8; c += cps) {
            const int xsl = xs % NXS2;
            mb_wait(xempty + 8 * xsl, ((xs / NXS2) & 1) ^ 1);
            mb_expect(xfull + 8 * xsl, cps * nbk * 8192);  // N192 fills 24 KB of the 32 KB slot
            for (int j = 0; j < cps; j++)
              for (int i = 0; i < nbk; i++)
                bulk_g2s(smem_u32(xring + xsl * XSLOT + (j * nbk + i) * 8192),
                         xin + ((size_t)(b0 + i) * NCH + s * 8 + c + j) * 8192, 8192, xfull + 8 * xsl);
            xs++;
          }
        }
        if (nb > 4) mb_wait(donebar, (small_done++) & 1);
      }
    }
    return;
  }
#if HAS_WGMMA
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
#endif
  int xs = 0, ws = 0;
  bool pre = false;  // this tile's first W stages were issued by the previous (SX) tile
  for (int k = 0; k * (int)gridDim.x < num_tiles; k++) {
    const int tile = (k & 1) ? (k + 1) * gridDim.x - 1 - blockIdx.x : k * gridDim.x + blockIdx.x;
    if (tile >= num_tiles) continue;
    const int r = tile / NT, nt = tile % NT, e = rt[r], b0 = rt[max_rt + r], nb = rt[2 * max_rt + r];
    const float gs = gsc[e];
    const uint8_t* ownwb = tile_src(bank, e, mt_per_expert, nt, warp);
    const uint8_t* nextwb = nullptr;
    if (nb > 4) {
      const int k2 = k + 1, t2 = (k2 & 1) ? (k2 + 1) * gridDim.x - 1 - blockIdx.x : k2 * gridDim.x + blockIdx.x;
      if (t2 < num_tiles && rt[2 * max_rt + t2 / NT] > 4)
        nextwb = tile_src(bank, rt[t2 / NT], mt_per_expert, t2 % NT, warp);
    }
    switch (nb) {
      case 1: consume_tile<1, GATED, WG, 64, false>(xring, wring, epi, xfull, xempty, wfull, wempty, xs, ws, gs, b0, nt, out, tid, nullptr, 0, nullptr, false, k16); break;
      case 2: consume_tile<2, GATED, WG, 128, false>(xring, wring, epi, xfull, xempty, wfull, wempty, xs, ws, gs, b0, nt, out, tid, nullptr, 0, nullptr, false, k16); break;
      case 3: consume_tile<3, GATED, WG, 192, false>(xring, wring, epi, xfull, xempty, wfull, wempty, xs, ws, gs, b0, nt, out, tid, nullptr, 0, nullptr, false, k16); break;
      case 8: consume_tile<1, GATED, WG, 32, true>(xring, wring, epi, xfull, xempty, wfull, wempty, xs, ws, gs, b0, nt, out, tid, ownwb, ownbars, nextwb, pre, k16); break;
      case 9: consume_tile<1, GATED, WG, 16, true>(xring, wring, epi, xfull, xempty, wfull, wempty, xs, ws, gs, b0, nt, out, tid, ownwb, ownbars, nextwb, pre, k16); break;
      default: consume_tile<4, GATED, WG, 256, false>(xring, wring, epi, xfull, xempty, wfull, wempty, xs, ws, gs, b0, nt, out, tid, nullptr, 0, nullptr, false, k16); break;
    }
    if (nb > 4) { __syncwarp(); if (lane == 0) mb_arrive(donebar); }
    pre = nextwb != nullptr;
  }
}

template <bool GATED, bool WG>
static void launch2(torch::Tensor bank, torch::Tensor xin, torch::Tensor gsc, torch::Tensor rt, torch::Tensor nrt,
                    torch::Tensor out, int64_t mt_per_expert, int64_t grid) {
  auto k = gemm2_kernel<GATED, WG>;
  const int smem = 1024 + NXS2 * XSLOT + NWS2 * WSTG + 16384 + 16 * (NXS2 + NWS2) + (8 * 8 * NWS2 + 8) + 64;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  g2_launch(k,grid, 384, smem, at::cuda::getCurrentCUDAStream(),bank.data_ptr<uint8_t>(), xin.data_ptr<uint8_t>(),
      gsc.data_ptr<float>(), rt.data_ptr<int>(), (int)(rt.numel() / 3), nrt.data_ptr<int>(), out.data_ptr<uint8_t>(),
      (int)mt_per_expert, 16u);
}

void moe_gemm2(torch::Tensor bank, torch::Tensor xin, torch::Tensor gsc, torch::Tensor rt, torch::Tensor nrt,
               torch::Tensor out, int64_t mt_per_expert, int64_t grid, int64_t gated, int64_t wg, int64_t small) {
  TORCH_CHECK(small == 5, "moe_gemm2: only small == 5 is built");
  TORCH_CHECK(bank.numel() % (mt_per_expert * 4 * FP4MOE_CH) == 0, "moe_gemm2: bank is not the W4A16 MoE SC6 bank");
  if (gated && wg) return launch2<true, true>(bank, xin, gsc, rt, nrt, out, mt_per_expert, grid);
  if (!gated && wg) return launch2<false, true>(bank, xin, gsc, rt, nrt, out, mt_per_expert, grid);
  if (gated) return launch2<true, false>(bank, xin, gsc, rt, nrt, out, mt_per_expert, grid);
  return launch2<false, false>(bank, xin, gsc, rt, nrt, out, mt_per_expert, grid);
}
""".replace("@@WGMMA@@", "".join(_wgmma_fn(n) for n in (64, 128, 192, 256)))

_DECL = """
void moe_align2(torch::Tensor ids, torch::Tensor inv, torch::Tensor rt, torch::Tensor nrt, torch::Tensor sc);
void moe_gather(torch::Tensor x, torch::Tensor w, torch::Tensor inv, torch::Tensor out, int64_t bmt, double eps, int64_t norm);
void moe_gemm2(torch::Tensor bank, torch::Tensor xin, torch::Tensor gsc, torch::Tensor rt, torch::Tensor nrt,
               torch::Tensor out, int64_t mt_per_expert, int64_t grid, int64_t gated, int64_t wg, int64_t small);
"""
_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        if torch.cuda.get_device_capability() == (9, 0):
            os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"  # wgmma needs sm_90a
        try:
            _EXT = load_inline("muse_spark_w4a16_moe_prefill", cpp_sources=_DECL, cuda_sources=PREFILL_CUDA,
                               functions=["moe_align2", "moe_gather", "moe_gemm2"],
                               extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"])
        finally:
            if arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    return _EXT


def _combine_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def combine(y_ptr, y2_ptr, y3_ptr, r2, r3, inv_ptr, tw_ptr, pw_ptr, out_ptr, eps, D: tl.constexpr, TOPK: tl.constexpr):
        # out[t] = sum_s tw[t, s] * rmsnorm(y[row] * (1 + pw)), rows of this rank's experts only; row p < r2 in y,
        # r2 <= p < r3 in y2 at p - r2, p >= r3 in y3 at p - r3 (steal: landed rows in place, fallback rows)
        t = tl.program_id(0)
        offs = tl.arange(0, D)
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
        acc = tl.zeros((D,), dtype=tl.float32)
        for s in tl.static_range(TOPK):
            p = tl.load(inv_ptr + t * TOPK + s)
            if p >= 0:
                q = p.to(tl.int64)
                if q >= r3:
                    src = y3_ptr + (q - r3) * D
                elif q >= r2:
                    src = y2_ptr + (q - r2) * D
                else:
                    src = y_ptr + q * D
                y = tl.load(src + offs).to(tl.float32) * pw
                r = tl.rsqrt(tl.sum(y * y, 0) / D + eps)
                acc += y * (r * tl.load(tw_ptr + t * TOPK + s))
        tl.store(out_ptr + t.to(tl.int64) * D + offs, acc.to(tl.bfloat16))

    return combine


_COMBINE = None


def _rows(n):
    return ((n + _N_LOCAL * 63) // 64 + 1) * 64


def setup(st, dev, k_idx, rowsA):
    """Once per device: launch facts. st gets its g1/g2. The GEMMs read the bank in w4a16_moe's own order (kperm3
    k_idx / rowsA; the kernel's addresses and the gate/up epilogue are written for it, the self-test checks)."""
    key = dev.index
    if key not in _SH:
        _SH[key] = {
            "mt13": 2 * _D // 16, "mt2": _D // 16,  # 16-row blocks per expert
            "wg": int(torch.cuda.get_device_capability(dev) == (9, 0)),
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
        }
        _ext()
    # global scales x 2^62, refreshed from w[2] / w[5] in every run(): expert rebalancing rewrites the bank in place
    st["prefill"] = {"g1": torch.empty_like(st["w"][2], dtype=torch.float32), "g2": torch.empty_like(st["w"][5], dtype=torch.float32)}


def run(st, x, ids, tw):
    """x bf16 [M, 4096] (pre-normed), ids int32 [M, 8] (this rank's experts 0..31), tw fp32 [M, 8] -> bf16 [M, 4096]."""
    global _COMBINE
    sh, ext = _SH[x.device.index], _ext()
    if _COMBINE is None:
        _COMBINE = _combine_kernel()
    g1, g2 = st["prefill"]["g1"], st["prefill"]["g2"]
    torch.mul(st["w"][2], 2.0 ** 62, out=g1)  # exact (power of 2); graph-safe, so a rebalance between replays is seen
    torch.mul(st["w"][5], 2.0 ** 62, out=g2)
    M, dev = x.shape[0], x.device
    # per-call scratch (MEM cap): x/y image + gate/up image for this call's largest chunk
    cap = _rows(min(M, CHUNK) * 8) * _D * 2
    img_all = torch.empty(cap, dtype=torch.uint8, device=dev)  # x image, then y (W13 done by then)
    inter_all = torch.empty(cap, dtype=torch.uint8, device=dev)
    out = torch.empty((M, _D), dtype=torch.bfloat16, device=x.device)
    one = torch.empty(0, dtype=torch.float32, device=x.device)
    for m0 in range(0, M, CHUNK):
        m1 = min(M, m0 + CHUNK)
        n = (m1 - m0) * 8
        rows = _rows(n)
        inv = torch.empty(n, dtype=torch.int32, device=x.device)
        rt = torch.empty(3 * (rows // 64), dtype=torch.int32, device=x.device)
        nrt = torch.empty(1, dtype=torch.int32, device=x.device)
        ext.moe_align2(ids[m0:m1], inv, rt, nrt, torch.zeros(96, dtype=torch.int32, device=x.device))
        img, inter = img_all[: rows * _D * 2], inter_all[: rows * _D * 2]
        ext.moe_gather(x[m0:m1], one, inv, img, 64, 0.0, 0)
        ext.moe_gemm2(st["w"][12], img, g1, rt, nrt, inter, sh["mt13"], sh["grid"], 1, sh["wg"], 5)
        ext.moe_gemm2(st["w"][13], inter, g2, rt, nrt, img, sh["mt2"], sh["grid"], 0, sh["wg"], 5)
        y = img.view(torch.bfloat16)
        _COMBINE[(m1 - m0,)](y, y, y, 1 << 30, 1 << 30, inv, tw[m0:m1], st["w"][7], out[m0:m1], 1e-8, D=_D, TOPK=8,
                             num_warps=8)
    return out
