#pragma once

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/tensor.h>

namespace sglang {
namespace l2_prefetch_impl {
inline constexpr int kThreads = 32;
inline constexpr int64_t kChunkBytes = 16 * 1024;
inline constexpr int64_t kMaxCtas = 256;

__global__ void __launch_bounds__(kThreads) l2_prefetch_kernel(const unsigned char* base, int64_t bytes) {
  const int64_t chunks = (bytes + kChunkBytes - 1) / kChunkBytes;
  for (int64_t c = blockIdx.x + static_cast<int64_t>(threadIdx.x) * gridDim.x; c < chunks;
       c += static_cast<int64_t>(gridDim.x) * kThreads) {
    const int64_t offset = c * kChunkBytes;
    const int64_t left = bytes - offset;
    const uint32_t size = static_cast<uint32_t>(left < kChunkBytes ? left : kChunkBytes);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(base + offset), "r"(size) : "memory");
  }
}

}

void l2_prefetch_verify(tvm::ffi::TensorView data, int64_t max_ctas, bool programmatic) {
  using namespace host;
  using namespace l2_prefetch_impl;
  auto N = SymbolicSize{"bytes"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({N}).with_dtype<uint8_t>().with_device(device_).verify(data);
  const int64_t bytes = N.unwrap();
  RuntimeCheck(bytes % 16 == 0 && reinterpret_cast<uintptr_t>(data.data_ptr()) % 16 == 0,
               "l2_prefetch_verify: tensor not 16-byte aligned / sized");
  if (bytes == 0) return;
  const int64_t chunks = (bytes + kChunkBytes - 1) / kChunkBytes;
  RuntimeCheck(max_ctas >= 1, "l2_prefetch_verify: max_ctas < 1");
  const int64_t ctas = std::min<int64_t>(chunks, std::min<int64_t>(max_ctas, kMaxCtas));
  LaunchKernel(dim3(static_cast<unsigned>(ctas)), kThreads, device_.unwrap(), 0).enable_pdl(programmatic)(
      l2_prefetch_kernel, static_cast<const unsigned char*>(data.data_ptr()), bytes);
}

// TARGET_VERIFY attention, FP8 KV at page size 1: FA3's (sgl-attn f89bc230) FP8 64 x 128 tile op for op, another
// split count. PTX wrapper shapes follow muse_attention_decode.py v298 by team vjeux (https://github.com/vjeux/okc-2026,
// Apache-2.0).
namespace verify_attn {

using namespace device::ptx;

constexpr int kTile = 128 * 64, kOffV = 2 * kTile, kOffVt = 4 * kTile, kOffBar = 6 * kTile, kSmemBytes = kOffBar + 1056;

struct Params {
  uint8_t *q, *k, *v;
  int *page_table, *seqlens, *cu_q;
  __nv_bfloat16* out;
  float *o_part, *lse_part;
  int pt_stride, total_q, splits, window;  // FA3's window_left
  float sl2;  // softmax scale x log2(e)
};

#define VA_UNARY(name, op)                 \
  SGL_DEVICE float name(float x) {         \
    float y;                               \
    asm(op " %0, %1;" : "=f"(y) : "f"(x)); \
    return y;                              \
  }
VA_UNARY(ex2f, "ex2.approx.ftz.f32")
VA_UNARY(rcpf, "rcp.approx.ftz.f32")
VA_UNARY(lg2f, "lg2.approx.ftz.f32")

SGL_DEVICE uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return lo | (uint32_t)hi << 16;
}

// smem descriptor: `stride` B per 8 rows, swizzle 1 = 128 B, 2 = 64 B
SGL_DEVICE uint64_t desc(uint32_t addr, int stride, int swizzle) {
  return (addr & 0x3FFFF) >> 4 | 1ull << 16 | (uint64_t)(stride >> 4) << 32 | (uint64_t)swizzle << 62;
}

// d (+)= a b, 64 x 64 x 32; QK^T: per 64-key half of FA3's m64n128k32 (same products)
#define VA_R4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
template <int ScaleD>
SGL_DEVICE void wgmma(float* d, const uint32_t* a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, %37, 1, 1;"
      : VA_R4(0), VA_R4(4), VA_R4(8), VA_R4(12), VA_R4(16), VA_R4(20), VA_R4(24), VA_R4(28)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "n"(ScaleD));
}

// V -> Vt [d][key], keys in FA3's permute_Cregs_fp8 k-slots
SGL_DEVICE void transpose_v(uint32_t src, uint32_t dst, int warp, int lane) {
  const int key = 32 * warp + lane;
  for (int c = 0; c < 4; ++c) {
    uint32_t x0, x1, x2, x3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                 : "r"(src + key * 64 + ((c ^ ((key >> 1) & 3)) << 4)));
    const int rho = 16 * c + 8 * ((lane >> 3) & 1) + (lane & 7);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(
                     dst + rho * 128 + (((2 * warp + (lane >> 4)) ^ (rho & 7)) << 4)),
                 "r"(__byte_perm(x0, x1, 0x6420)), "r"(__byte_perm(x0, x1, 0x7531)), "r"(__byte_perm(x2, x3, 0x6420)),
                 "r"(__byte_perm(x2, x3, 0x7531))
                 : "memory");
  }
}

// FA3's split rule (min(splits, nblk) splits of `per` blocks); a window drops koff keys (n_offset)
struct Tile {
  int koff, skr, q0, sq, nblk, per, nmin, nmax;
  SGL_DEVICE Tile(const Params& p, int b, int s) {
    q0 = p.cu_q[b];
    sq = p.cu_q[b + 1] - q0;
    koff = p.window >= 0 ? max(0, p.seqlens[b] - sq - p.window) : 0;
    skr = p.seqlens[b] - koff;
    nblk = (skr + 127) / 128;
    const int ns = max(1, min(p.splits, nblk));
    per = (nblk + ns - 1) / ns;
    nmin = s * per;
    nmax = min(nmin + per, nblk);
  }
};

// Grid (split, KV head, request); warps 0-3: FA3's MMA warpgroup, warp 4 loads K and V
__global__ void __launch_bounds__(160, 2) fwd_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)((uintptr_t(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t *full = (uint64_t*)(smem + kOffBar), *empty = full + 2;
  const int h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const Tile t(p, blockIdx.z, blockIdx.x);
  const int nb = t.nmax - t.nmin;
  if (nb <= 0) return;  // empty split: never read
  if (threadIdx.x == 0) {
    for (int s = 0; s < 2; ++s) mbar_init(&full[s], 32), mbar_init(&empty[s], 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp == 4) {  // K, V rows 8 (j / 2) + lane / 4, last block first; slot -1: zero-fill
    const int row = lane >> 2, chunk = lane & 3, *pt = p.page_table + (long long)blockIdx.z * p.pt_stride + t.koff;
    int pages[16], next[16];  // entries of blocks i, i + 1
    auto load_pages = [&](int i, int* pg) {
      for (int j = 0; j < 16; ++j) {
        const int key = (t.nmax - 1 - i) * 128 + 8 * j + row;
        pg[j] = i < nb && key < t.skr ? __ldg(pt + key) : -1;
      }
    };
    load_pages(0, next);  // the page table is filled before the graph
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = 0; i < nb; ++i) {
      for (int j = 0; j < 16; ++j) pages[j] = next[j];
      load_pages(i + 1, next);  // before block i's cp.async (each has a memory clobber)
      mbar_wait_parity(&empty[i % 2], ((i / 2) & 1) ^ 1);
      const uint32_t dst = to_shared(smem + i % 2 * kTile);
      for (int j = 0; j < 32; ++j) {
        const int r = 8 * (j >> 1) + row, pg = pages[j >> 1];
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
                         dst + (j & 1) * kOffV + r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4)),
                     "l"((j & 1 ? p.v : p.k) + max(pg, 0) * 128LL + h * 64 + chunk * 16), "r"(pg < 0 ? 0 : 16)
                     : "memory");
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(to_shared(&full[i % 2])) : "memory");
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");
  // rows g, g + 8 = queries 2 warp, 2 warp + 1 of head 8 h + g
  const int q4 = lane & 3, g = lane >> 2, head = 8 * h + g;
  uint32_t qa[2][4];  // [k-step][2 c + r]: row r, bytes 4 q4 + 16 c + 32 k-step
  for (int i = 0; i < 8; ++i) {
    const int qp = 2 * warp + (i & 1), x = ((t.q0 + qp) * 16 + head) * 16 + q4 + 4 * (i >> 1 & 1) + 8 * (i >> 2);
    qa[i >> 2][i & 3] = qp < t.sq ? __ldg(reinterpret_cast<const uint32_t*>(p.q) + x) : 0u;
  }

  const float sl2 = p.sl2;
  const int causal_from = max(t.nmin, (t.skr - t.sq) / 128), lim = t.skr - t.sq + 2 * warp;  // row g's last key
  const int wl = p.window >= 0 ? p.window : 1 << 30;
  float s[64], o[32] = {}, rmax[2] = {-INFINITY, -INFINITY}, rsum[2] = {};
  uint32_t pa[4][4];
  for (int it = 0; it < nb; ++it) {  // S = Q K^T, mask, softmax, P -> e4m3, O += P V
    const int n = t.nmax - 1 - it;
    const uint32_t kv = to_shared(smem + it % 2 * kTile), vt = to_shared(smem + kOffVt + (it & 1) * kTile);
    mbar_wait_parity(&full[it % 2], (it / 2) & 1);
    asm volatile("fence.proxy.async.shared::cta;\nwgmma.fence.sync.aligned;" ::: "memory");
    for (int nh = 0; nh < 2; ++nh) {
      wgmma<0>(s + 32 * nh, qa[0], desc(kv + 4096 * nh, 512, 2));
      wgmma<1>(s + 32 * nh, qa[1], desc(kv + 4096 * nh + 32, 512, 2));
    }
    transpose_v(kv + kOffV, vt, warp, lane);
    asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[it % 2]);
    const bool check_inf = it == 0 || n >= causal_from || p.window >= 0;  // FA3's masked blocks
    if (check_inf)
      for (int i = 0; i < 64; ++i) {
        const int key = n * 128 + 8 * (i >> 2) + 2 * q4 + (i & 1), last = lim + (i >> 1 & 1);
        if (key > last || key < last - wl) s[i] = -INFINITY;
      }
    for (int rh = 0; rh < 2; ++rh) {  // s[4 v + 2 rh + c]: row g + 8 rh, key 8 v + 2 q4 + c
      float mx = rmax[rh];  // exact in any order
      for (int v = 0; v < 16; ++v) mx = fmaxf(mx, fmaxf(s[4 * v + 2 * rh], s[4 * v + 2 * rh + 1]));
      mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
      const bool inf = check_inf && mx == -INFINITY;
      const float scl = ex2f((rmax[rh] - (inf ? 0.f : mx)) * sl2);
      const float ms = inf ? 0.f : fmaf(mx, sl2, -8.f);
      float sum = __fmul_rn(rsum[rh], scl);  // no fma
      for (int i = 0; i < 32; ++i) {
        float& x = s[4 * (i >> 1) + 2 * rh + (i & 1)];
        x = ex2f(fmaf(x, sl2, -ms));
        sum += x;
      }
      for (int i = 0; i < 16; ++i) o[4 * (i >> 1) + 2 * rh + (i & 1)] *= scl;
      rmax[rh] = mx;
      rsum[rh] = sum;
    }
    for (int i = 0; i < 16; ++i) {  // FA3's permute_Cregs_fp8 k-slots
      const float* x = s + 16 * (i >> 2) + 4 * (i & 2) + 2 * (i & 1);
      pa[i >> 2][i & 3] = e4m3x4(x[0], x[1], x[4], x[5]);
    }
    asm volatile("fence.proxy.async.shared::cta;\nbar.sync 1, 128;\nwgmma.fence.sync.aligned;" ::: "memory");
    for (int j = 0; j < 4; ++j) wgmma<1>(o, pa[j], desc(vt + 32 * j, 1024, 1));
    asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;" ::: "memory");
  }

  asm volatile("griddepcontrol.launch_dependents;");
  // FA3's finalize: O / sum, split lse = m * scale * ln2 + log(sum / 256)
  for (int rh = 0; rh < 2; ++rh) {
    float sum = rsum[rh] + __shfl_xor_sync(~0u, rsum[rh], 2);
    sum += __shfl_xor_sync(~0u, sum, 1);
    const float inv = sum == 0.f || sum != sum ? 0.f : rcpf(sum);
    const float ss = sum * 0.00390625f, ln2 = (float)M_LN2;
    const float lse = fmaf(rmax[rh] == -INFINITY ? 0.f : rmax[rh], sl2 * ln2, lg2f(ss) * ln2);
    const int qp = 2 * warp + rh;
    if (qp >= t.sq) continue;
    const long long row = ((long long)blockIdx.x * p.total_q + t.q0 + qp) * 16 + head;
    for (int u = 0; u < 4; ++u) {
      const float* x = o + 8 * u + 2 * rh;
      *(float4*)(p.o_part + row * 64 + 16 * u + 4 * q4) = make_float4(x[0] * inv, x[4] * inv, x[1] * inv, x[5] * inv);
    }
    if (q4 == 0) p.lse_part[row] = ss == 0.f || ss != ss ? -INFINITY : lse;
  }
}

// flash_fwd_combine's arithmetic; grid (query, KV head, request), warp w: head 8 h + w
__global__ void __launch_bounds__(256) combine_kernel(const __grid_constant__ Params p) {
  const int lane = threadIdx.x & 31;
  const Tile t(p, blockIdx.z, 0);
  if ((int)blockIdx.x >= t.sq) return;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int ns = t.nblk > 0 ? (t.nblk + t.per - 1) / t.per : 0;
  const long long row = (long long)(t.q0 + blockIdx.x) * 16 + 8 * blockIdx.y + (threadIdx.x >> 5);
  const float* lse = p.lse_part + row;
  const long long stride = p.total_q * 16LL;
  float mx = -INFINITY, sum = 0.f, ax = 0.f, ay = 0.f;
  for (int s = lane; s < ns; s += 32) mx = fmaxf(mx, lse[s * stride]);
  for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, off));
  const float m0 = mx == -INFINITY ? 0.f : mx;
  auto weight = [&](int s) { return ex2f((lse[s * stride] - m0) * (float)M_LOG2E); };
  for (int s = lane & 15; s < ns; s += 16) sum += weight(s);
  for (int off = 8; off >= 1; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off);
  const float inv = sum == 0.f || sum != sum ? 0.f : rcpf(sum);
  const float* o = p.o_part + row * 64 + 2 * lane;
#pragma unroll 4
  for (int s = 0; s < ns; ++s) {  // volatile: load x before the weight test
    float2 x;
    asm volatile("ld.global.v2.f32 {%0, %1}, [%2];" : "=f"(x.x), "=f"(x.y) : "l"(o + s * stride * 64));
    const float w = weight(s) * inv;
    if (w > 0.f) ax = fmaf(w, x.x, ax), ay = fmaf(w, x.y, ay);
  }
  *(__nv_bfloat162*)(p.out + row * 64 + 2 * lane) = __floats2bfloat162_rn(ax, ay);
}

}

using tvm::ffi::TensorView;

void verify_attn_fwd(TensorView q, TensorView k, TensorView v, TensorView page_table, TensorView seqlens,
                     TensorView cu_q, TensorView out, TensorView o_part, TensorView lse_part, double softmax_scale,
                     int64_t window_left) {
  using namespace host;
  using namespace verify_attn;
  const unsigned bs = page_table.size(0), splits = o_part.size(0);
  auto ptr = [](TensorView x) { return x.data_ptr(); };
  const Params p{(uint8_t*)ptr(q), (uint8_t*)ptr(k), (uint8_t*)ptr(v), (int*)ptr(page_table), (int*)ptr(seqlens),
                 (int*)ptr(cu_q), (__nv_bfloat16*)ptr(out), (float*)ptr(o_part), (float*)ptr(lse_part),
                 (int)page_table.stride(0), (int)q.size(0), (int)splits, (int)window_left,
                 (float)((float)softmax_scale * 1.4426950408889634)};
  RuntimeDeviceCheck(cudaFuncSetAttribute(fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
  LaunchKernel(dim3(splits, 2, bs), 160, q.device(), kSmemBytes).enable_pdl(true)(fwd_kernel, p);
  LaunchKernel(dim3(8, 2, bs), 256, q.device()).enable_pdl(true)(combine_kernel, p);
}

}
