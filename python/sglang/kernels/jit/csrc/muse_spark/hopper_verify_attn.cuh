/**
 * \brief Muse Spark target-verify attention on Hopper (sm_90a): every request's verify block over the paged FP8 KV
 * cache, in one launch that a CUDA graph can replay (the grid is static; lengths are read on the device).
 *
 * Head shape per rank (TP8): 16 query heads, 2 KV heads, head_dim 64; 8 or 16 verify tokens per request; causal,
 * optional sliding window; page size 1 (a token's K and V are one 128-byte cache row each). Same precision as SGLang's
 * FA3 FP8 path and as hopper_prefill_attn.cuh, whose softmax and wgmma helpers this file uses: FP8 E4M3 query, K and V
 * from the FP8 cache, S = Q K^T and O = P V as FP8 wgmma with fp32 accumulation, P = 2^(s*c - m*c + 8) rounded to
 * E4M3, the denominator summed in fp32 from the unrounded P, an exact online softmax over every key in range.
 *
 * A CTA is one warpgroup: 64 query rows (8 tokens x the 8 query heads of one KV head). The requests' 128-key tiles
 * form one list that the grid's CTAs share evenly; K / V rows arrive by cp.async, gathered DEPTH tiles ahead. A
 * request whose tiles span several CTAs is merged in fp32 in a fixed order (bitwise repeatable): groups of 16 CTAs
 * by the last CTA of each group to finish, then the groups by the last of those.
 */

#pragma once

#include "hopper_prefill_attn.cuh"

namespace muse_hva {

using namespace muse_hpa;

constexpr int DEPTH = 2;
constexpr int NST = DEPTH + 1;
constexpr int NIX = 2 * DEPTH + 2;
constexpr int IX_BYTES = 1024 * (NIX * NK / 256 + 1);
constexpr int SMEM_BYTES = IX_BYTES + 4096 + 2 * NST * TILE_K + 2 * TILE_V;
constexpr int PART = 66;
constexpr int MIN_CTAS = 3;
constexpr int MERGE = 16;

template <int N>
HPA_DEVI void cp_async(uint32_t dst, const void* src, int src_bytes) {
  if constexpr (N == 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
  }
}
HPA_DEVI void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
HPA_DEVI void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
HPA_DEVI void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

HPA_DEVI void issue_qk(float* sacc, uint32_t q_addr, uint32_t k_addr, int zero) {
  const uint64_t dq = desc_sw64(q_addr), dk = desc_sw64(k_addr);
  fence_f<64>(sacc);
  wg_fence();
  wgmma_fp8_ss_n128(sacc, dq, dk, zero);
  wgmma_fp8_ss_n128(sacc, dq + 2, dk + 2, 1);
  wg_commit();
  fence_f<64>(sacc);
}
HPA_DEVI void issue_pv(float* o, uint32_t (&pa)[4][4], uint32_t vt_addr) {
  const uint64_t dv = desc_sw128(vt_addr);
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa[cc], dv + 2 * cc, 1);
  wg_commit();
  fence_f<36>(o);
}

struct VerifyArgs {
  const uint8_t* q;
  const uint8_t* kc;
  const uint8_t* vc;
  const int* page_table;
  const int* cache_len;
  __nv_bfloat16* out;
  float* ws;
  int* done;
  int B, T, window, stride, min_tiles;
  int zero;
  float c;
};

HPA_DEVI int request_tiles(const VerifyArgs& p, int b, int& first, int& nk) {
  const int len = p.cache_len[b];
  first = p.window ? max(0, len - p.T - p.window + 1) : 0;
  nk = len - first;
  return max(1, (nk + NK - 1) / NK);
}

__global__ void __launch_bounds__(128, MIN_CTAS) verify_kernel(const __grid_constant__ VerifyArgs p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* base = smem_raw + (((raw + 1023) & ~1023u) - raw);
  int* ix = reinterpret_cast<int*>(base);
  int* last = ix + NIX * NK;
  uint8_t* qs = base + IX_BYTES;
  uint8_t* kr = qs + 4096;
  uint8_t* vr = kr + NST * TILE_K;
  uint8_t* vt = vr + NST * TILE_K;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int h = blockIdx.y & 1, oct = blockIdx.y >> 1, ny = gridDim.y;
  int total = 0, first, nk;
  for (int b = 0; b < p.B; ++b) total += request_tiles(p, b, first, nk);
  const int nc = min(static_cast<int>(gridDim.x), max(1, total / p.min_tiles));
  const int cta = blockIdx.x;
  if (cta >= nc) return;
  const int lo = cta * total / nc, hi = (cta + 1) * total / nc;
  *reinterpret_cast<uint4*>(vt + (tid >> 6) * TILE_V + 64 * NK + (tid & 63) * 16) = make_uint4(0, 0, 0, 0);
  Args a{};
  a.L = p.T;
  a.window = p.window;
  a.c = p.c;
  int pre = 0;
  for (int b = 0; b < p.B; ++b) {
    const int nt = request_tiles(p, b, first, nk);
    const int t0 = pre, s = max(lo, t0) - t0, n = min(hi, t0 + nt) - t0 - s;
    pre += nt;
    if (n <= 0) continue;
    const int gf = ((t0 + 1) * nc - 1) / total, gl = ((t0 + nt) * nc - 1) / total;
    const int* pt = p.page_table + static_cast<size_t>(b) * p.stride + first;
    auto issue_ix = [&](int i) {
      const int key = (s + i) * NK + tid;
      if (i < n) cp_async<4>(smem_u32(ix + (i % NIX) * NK + tid), key < nk ? pt + key : pt, key < nk ? 4 : 0);
    };
    auto issue_rows = [&](int i) {
      if (i >= n) return;
      const int c = tid & 3;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = 32 * k + (tid >> 2);
        const bool ok = (s + i) * NK + r < nk;
        const size_t src = ok ? static_cast<size_t>(ix[(i % NIX) * NK + r]) * 128 + 64 * h + 16 * c : 0;
        const int dst = (i % NST) * TILE_K + r * 64;
        cp_async<16>(smem_u32(kr + dst + ((c ^ ((r >> 1) & 3)) << 4)), p.kc + src, ok ? 16 : 0);
        cp_async<16>(smem_u32(vr + dst + 16 * c), p.vc + src, ok ? 16 : 0);
      }
    };
#pragma unroll
    for (int i = 0; i <= 2 * DEPTH; ++i) issue_ix(i);
    cp_commit();
    const size_t q0 = (static_cast<size_t>(b) * p.T + 8 * oct) * 16 + 8 * h;
    for (int i = tid; i < 256; i += 128) {
      const int r = i >> 2, c = i & 3;
      *reinterpret_cast<uint4*>(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) =
          *reinterpret_cast<const uint4*>(p.q + (q0 + 16 * (r >> 3) + (r & 7)) * 64 + c * 16);
    }
    cp_wait<0>();
    __syncthreads();
#pragma unroll
    for (int i = 0; i < DEPTH; ++i) {
      issue_rows(i);
      issue_ix(i + 2 * DEPTH + 1);
      cp_commit();
    }
    const int tokA = 8 * oct + 2 * w;
    const int kmaxA = nk - p.T + tokA, kmaxB = kmaxA + 1;
    const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
    const Ctx cx{a, qs, kr, 0u, 0, lane, t4, kmaxA, kmaxB, kminA, kminB, nk, 8 * oct, 8 * oct + 7, 0, 0};
    State st;
#pragma unroll
    for (int i = 0; i < 36; ++i) st.o[i] = 0.f;
    st.mA = -1e30f;
    st.mB = -1e30f;
    st.lA = 0.f;
    st.lB = 0.f;
    float sacc[64];
    uint32_t pa[4][4];
    for (int j = 0; j < n; ++j) {
      cp_wait<DEPTH - 1>();
      fence_async();
      __syncthreads();
      issue_qk(sacc, smem_u32(qs), smem_u32(kr + (j % NST) * TILE_K), p.zero);
      issue_rows(j + DEPTH);
      issue_ix(j + 3 * DEPTH + 1);
      cp_commit();
      uint8_t* vo = vt + (j & 1) * TILE_V;
      {
        const int d0 = 4 * (tid & 15), cc = tid >> 4;
        const int kb = (cc >> 1) * 32 + (cc & 1) * 16;
        uint32_t x[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t* r0 = reinterpret_cast<const uint32_t*>(vr + (j % NST) * TILE_K + (kb + 2 * k) * 64 + d0);
          const uint32_t a0 = r0[0], a1 = r0[16], a2 = r0[8 * 16], a3 = r0[9 * 16];
          const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a2, a3, 0x5140);
          const uint32_t t2 = __byte_perm(a0, a1, 0x7362), t3 = __byte_perm(a2, a3, 0x7362);
          x[0][k] = __byte_perm(t0, t1, 0x5410);
          x[1][k] = __byte_perm(t0, t1, 0x7632);
          x[2][k] = __byte_perm(t2, t3, 0x5410);
          x[3][k] = __byte_perm(t2, t3, 0x7632);
        }
#pragma unroll
        for (int dd = 0; dd < 4; ++dd) {
          const int d = d0 + dd;
          *reinterpret_cast<uint4*>(vo + d * NK + ((cc ^ (d & 7)) << 4)) = make_uint4(x[dd][0], x[dd][1], x[dd][2], x[dd][3]);
        }
      }
      fence_async();
      __syncthreads();
      wg_wait<0>();
      fence_u<16>(&pa[0][0]);
      fence_f<36>(st.o);
      const int k0 = (s + j) * NK;
      if (tile_needs_mask(cx, k0)) mask_tile(cx, sacc, k0);
      float offA, offB, scA, scB;
      tile_max<true>(cx, st, sacc, offA, offB, scA, scB);
      rescale_o(st, scA, scB);
#pragma unroll
      for (int i = 0; i < 64; ++i) sacc[i] = ex2(fmaf(sacc[i], p.c, (i & 2) ? -offB : -offA));
      add_row_sums(st, sacc, scA, scB);
      pack_p(sacc, pa);
      issue_pv(st.o, pa, smem_u32(vo));
    }
    wg_wait<0>();
    fence_u<16>(&pa[0][0]);
    fence_f<36>(st.o);
    float l[2] = {st.lA, st.lB};
    float m[2] = {st.mA, st.mB};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      l[half] += __shfl_xor_sync(0xffffffffu, l[half], 1);
      l[half] += __shfl_xor_sync(0xffffffffu, l[half], 2);
    }
    float* o = st.o;
    const int row = 16 * w + g;
    if (gf != gl) {
      float* slot = p.ws + (static_cast<size_t>(b) * ny + blockIdx.y) * 64 * PART;
      const size_t pitch = static_cast<size_t>(ny) * 64 * PART;
      int at = cta;
      bool mine = true;
      for (int step = 1;; step = MERGE) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          float* wp = slot + at * pitch + (row + 8 * half) * PART;
#pragma unroll
          for (int jj = 0; jj < 8; ++jj)
            *reinterpret_cast<float2*>(wp + 8 * jj + 2 * t4) = make_float2(o[4 * jj + 2 * half], o[4 * jj + 2 * half + 1]);
          if (t4 == 0) {
            wp[64] = m[half];
            wp[65] = l[half];
          }
        }
        at = step == 1 ? cta - (cta - gf) % MERGE : gf;
        const int end = step == 1 ? min(gl, at + MERGE - 1) : gl;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
          int* cnt = p.done + (step == 1 ? p.B + at + b : b) * ny + blockIdx.y;
          *last = atomicAdd(cnt, 1) == (end - at) / step;
          if (*last) *cnt = 0;
        }
        __syncthreads();
        mine = *last;
        if (!mine) break;
        m[0] = -1e30f;
        m[1] = -1e30f;
#pragma unroll 4
        for (int cg = at; cg <= end; cg += step) {
          const float* wp = slot + cg * pitch + row * PART;
          m[0] = fmaxf(m[0], wp[64]);
          m[1] = fmaxf(m[1], wp[8 * PART + 64]);
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = 0.f;
        l[0] = 0.f;
        l[1] = 0.f;
#pragma unroll 2
        for (int cg = at; cg <= end; cg += step) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const float* wp = slot + cg * pitch + (row + 8 * half) * PART;
            const float sc = ex2((wp[64] - m[half]) * p.c);
            l[half] = fmaf(sc, wp[65], l[half]);
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
              const float2 v = *reinterpret_cast<const float2*>(wp + 8 * jj + 2 * t4);
              o[4 * jj + 2 * half] = fmaf(sc, v.x, o[4 * jj + 2 * half]);
              o[4 * jj + 2 * half + 1] = fmaf(sc, v.y, o[4 * jj + 2 * half + 1]);
            }
          }
        }
        if (step == MERGE || (at == gf && end == gl)) break;
      }
      if (!mine) continue;
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float inv = l[half] > 0.f ? 1.f / l[half] : 0.f;
      __nv_bfloat16* op = p.out + (q0 + 16 * (2 * w + half) + g) * 64;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<__nv_bfloat162*>(op + 8 * jj + 2 * t4) =
            __floats2bfloat162_rn(o[4 * jj + 2 * half] * inv, o[4 * jj + 2 * half + 1] * inv);
    }
  }
#endif
}

}

namespace sglang {

struct MuseSparkHopperVerifyAttn {
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView cache_len,
      const tvm::ffi::TensorView ws,
      const tvm::ffi::TensorView done,
      const tvm::ffi::TensorView out,
      int64_t tokens,
      int64_t window,
      int64_t grid,
      int64_t min_tiles,
      double c) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto B = SymbolicSize{"batch_size"};
    auto S = SymbolicSize{"pages"};
    auto R = SymbolicSize{"cache_rows"};
    auto W = SymbolicSize{"workspace"};
    auto D = SymbolicSize{"counters"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, 16, 64}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q);
    TensorMatcher({N, 16, 64}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({R, 2, 64}).with_dtype<fp8_e4m3_t>().with_device(device).verify(k_cache).verify(v_cache);
    TensorMatcher({B, S}).with_dtype<int32_t>().with_device(device).verify(page_table);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(cache_len);
    TensorMatcher({W}).with_dtype<fp32_t>().with_device(device).verify(ws);
    TensorMatcher({D}).with_dtype<int32_t>().with_device(device).verify(done);
    const int64_t batch = B.unwrap(), ny = tokens / 4;
    RuntimeCheck((tokens == 8 || tokens == 16) && N.unwrap() == batch * tokens && grid >= 1 && min_tiles >= 1 && W.unwrap() >= (grid + batch) * ny * 64 * muse_hva::PART && D.unwrap() >= (grid + 2 * batch) * ny);
    muse_hva::VerifyArgs a{};
    a.q = static_cast<const uint8_t*>(q.data_ptr());
    a.kc = static_cast<const uint8_t*>(k_cache.data_ptr());
    a.vc = static_cast<const uint8_t*>(v_cache.data_ptr());
    a.page_table = static_cast<const int*>(page_table.data_ptr());
    a.cache_len = static_cast<const int*>(cache_len.data_ptr());
    a.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    a.ws = static_cast<float*>(ws.data_ptr());
    a.done = static_cast<int*>(done.data_ptr());
    a.B = static_cast<int>(batch);
    a.T = static_cast<int>(tokens);
    a.window = static_cast<int>(window);
    a.stride = static_cast<int>(S.unwrap());
    a.min_tiles = static_cast<int>(min_tiles);
    a.zero = 0;
    a.c = static_cast<float>(c);
    const int smem = muse_hva::SMEM_BYTES + 1024;
    static const bool attr_set = [smem] {
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(muse_hva::verify_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      return true;
    }();
    (void)attr_set;
    const dim3 grid_dim(static_cast<unsigned>(grid), static_cast<unsigned>(ny));
    LaunchKernel(grid_dim, 128, LaunchKernel::resolve_device(device.unwrap()), smem)(muse_hva::verify_kernel, a);
  }
};

}
