# SPDX-License-Identifier: Apache-2.0
"""SM90 graph-mode target verification for FP8 KV caches and eight tokens per request.

FlashAttentionBackend uses the causal prefix. Muse Spark sliding layers attend up to ``window`` keys through
the query and fuse Q/K RMSNorm, RoPE, output RMSNorm and sigmoid gating. Fallback uses the configured backend.
The owner split attends new K/V in shared memory. Slot zero suppresses only the cache store. FP8 QK, softmax,
PV and merge accumulate in FP32. PV uses FP16 P (FA3 uses FP8 P) and FP8 V widened exactly to FP16. The merge
rounds to BF16. Scratch is per call (graph pool during capture).

Adapted from Gaurav Jain's XD tile (https://github.com/gauravjain14/muse-okc-submissions, commit 30a2bcf, Apache-2.0)
and FP16-PV helpers (https://github.com/Eric-Mao06/musekernel, commit ffafc25, Apache-2.0).
"""

import ctypes
import logging
import math
import struct
from types import SimpleNamespace

import torch

from sglang.kernels import fused_op
from sglang.kernels.kernel_api_logging import _KERNEL_API_LOG_LEVEL
from sglang.srt.environ import envs
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.runner_utils import capture_mode

HD, HQ, HKV, QLEN = 64, 16, 2, 8
MAX_FULL_BS, MAX_WIN_BS, MAX_SPLITS = 33, 64, 128
_SMEM, _FP8 = 49152, torch.float8_e4m3fn

_CUDA_SRC = r"""
using u32 = unsigned;
using u64 = unsigned long long;
using u16 = unsigned short;
using u8 = unsigned char;
#define DEV __device__ __forceinline__
#define ST 2
#define NEG_INF __int_as_float(0xff800000)
DEV u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEV u64 sw128_desc(u32 a) { return (u64)((a >> 4) & 0x3fff) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
DEV u64 sw64_desc(u32 a) { return (u64)((a >> 4) & 0x3fff) | (1ull << 16) | (32ull << 32) | (2ull << 62); }
DEV u32 k_off(int k, int c) { return k * 64 + ((c ^ ((k >> 1) & 3)) << 4); }
DEV float bf2f(u16 h) { return __uint_as_float((u32)h << 16); }
DEV u16 f2bf(float x) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x)); return r; }
DEV float rbf(float x) { return bf2f(f2bf(x)); }
DEV u32 pack_h2(float a, float b) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r; }
DEV u32 e2h(u32 x) { u32 r; u16 h = x; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h)); return r; }
DEV float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float sum4(float x) { x += __shfl_xor_sync(~0u, x, 1); return x + __shfl_xor_sync(~0u, x, 2); }
DEV float4 ld_bf4(const u16* p) {
  uint2 r = *(const uint2*)p;
  return make_float4(bf2f((u16)r.x), bf2f((u16)(r.x >> 16)), bf2f((u16)r.y), bf2f((u16)(r.y >> 16)));
}
DEV u32 pack_e4(float a, float b, float c, float d) {
  u16 lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return (u32)lo | ((u32)hi << 16);
}
DEV void cp16(u32 dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
template<int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV void sync_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); __syncthreads(); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
#define OP4(c, m, i) c(m[i]), c(m[i + 1]), c(m[i + 2]), c(m[i + 3])
#define OP16(c, m, i) OP4(c, m, i), OP4(c, m, i + 4), OP4(c, m, i + 8), OP4(c, m, i + 12)
#define D32 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
template<int ACC> DEV void wg_n128(float (&d)[64], const u32 (&a)[4], u64 desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {" D32 ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,"
    "%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
    : OP16("+f", d, 0), OP16("+f", d, 16), OP16("+f", d, 32), OP16("+f", d, 48) : OP4("r", a, 0), "l"(desc), "r"(ACC) : "memory");
}
template<int ACC> DEV void wg_n8(float (&d)[4], const u32 (&a)[4], u64 desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
    : OP4("+f", d, 0) : OP4("r", a, 0), "l"(desc), "r"(ACC) : "memory");
}
template<int K> DEV void wg_pv(float (&d)[8][4], const u32 (&pa)[K][4], u64 desc) {
  wg_fence();
#pragma unroll
  for (int k = 0; k < K; ++k)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {" D32 "}, {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
      : OP4("+f", d[0], 0), OP4("+f", d[1], 0), OP4("+f", d[2], 0), OP4("+f", d[3], 0),
        OP4("+f", d[4], 0), OP4("+f", d[5], 0), OP4("+f", d[6], 0), OP4("+f", d[7], 0)
      : OP4("r", pa[k], 0), "l"(desc + (u64)(k * 128)) : "memory");
  wg_commit(); wg_wait();
}

struct Params {
  const void* q; const u8* knew; const u8* vnew;
  const long long* pos; const float* cs;
  const int* lens; const int* cu_q; const int* pt; const void* loc;
  u8* kc; u8* vc; float* partial; u16* out;
  long long qs, ks;
  int width, splits, window, loc32, nbatch, wave;
  float scale, q_eps, o_eps, pad;
};

template<bool WIN> DEV void key_range(const Params& p, int batch, int& total, int& past, int& first) {
  total = p.lens[batch];
  past = max(0, total - 8);
  first = WIN ? max(0, past - p.window + 1) : 0;
}
template<bool WIN> DEV int tile_runs(const Params& p, int tiles) {
  if constexpr (WIN) return max(1, min(p.splits, tiles));
  int runs = p.splits;
  if (p.splits > p.wave) {
    int all = 0;
    for (int b = 0; b < p.nbatch; ++b) all += (max(0, p.lens[b] - 8) + 127) / 128;
    runs = (int)min((long long)p.splits, max((long long)p.wave, (long long)p.wave * p.nbatch * tiles / max(all, 1)));
  }
  return tiles >= 4 * runs ? runs : max(1, min(runs, (tiles + 1) / 2));
}
DEV int owner_run(int runs, int tiles, int splits) { return runs < splits && tiles > 0 ? runs : runs - 1; }

template<int SB, int SS> DEV void load_rope(const float* cs, int sub, float2 (&c)[4], float2 (&s)[4]) {
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    int f = (b * SB + sub * SS) >> 1;
    c[b] = *(const float2*)(cs + f); s[b] = *(const float2*)(cs + 32 + f);
  }
}
template<int SB, int SS>
DEV uint4 norm_rope_e4(const u16* row, const float2 (&rc)[4], const float2 (&rs)[4], float eps, int sub) {
  float4 x[4];
  float sq = 0.f;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    float4 v = x[b] = ld_bf4(row + b * SB + sub * SS);
    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
  }
  float inv = rsqrtf(sum4(sq) * (1.f / 64.f) + eps);
  u32 w[4];
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    float a0 = rbf(x[b].x * inv), a1 = rbf(x[b].y * inv), a2 = rbf(x[b].z * inv), a3 = rbf(x[b].w * inv);
    w[b] = pack_e4(rbf(fmaf(a0, rc[b].x, -__fmul_rn(a1, rs[b].x))), rbf(fmaf(a1, rc[b].x, __fmul_rn(a0, rs[b].x))),
                   rbf(fmaf(a2, rc[b].y, -__fmul_rn(a3, rs[b].y))), rbf(fmaf(a3, rc[b].y, __fmul_rn(a2, rs[b].y))));
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

template<int COLS, typename F>
DEV void softmax_pv(float (&sc)[COLS * 4], float (&acc)[8][4], float (&m)[2], float (&l)[2],
                    float scale, u64 vdesc, F&& between) {
  constexpr int PK = COLS > 1 ? COLS / 2 : 1;
  u32 pa[PK][4] = {};
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    float mx = NEG_INF;
#pragma unroll
    for (int c = 0; c < COLS; ++c) mx = fmaxf(mx, fmaxf(sc[c * 4 + rh * 2], sc[c * 4 + rh * 2 + 1]));
    mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
    float mn = fmaxf(m[rh], mx * scale), ms = mn == NEG_INF ? 0.f : mn, al = ex2(m[rh] - ms);
    m[rh] = mn; l[rh] *= al;
#pragma unroll
    for (int c = 0; c < 8; ++c) { acc[c][rh * 2] *= al; acc[c][rh * 2 + 1] *= al; }
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      float p0 = ex2(fmaf(sc[c * 4 + rh * 2], scale, -ms)), p1 = ex2(fmaf(sc[c * 4 + rh * 2 + 1], scale, -ms));
      l[rh] += p0 + p1;
      pa[c / 2][2 * (c % 2) + rh] = pack_h2(p0, p1);
    }
  }
  between();
  wg_pv<PK>(acc, pa, vdesc);
}

// One warpgroup covers 8 tokens by 8 query heads per KV head in 128-key paged tiles.
template<bool WIN> DEV void verify_split(const Params& p) {
  extern __shared__ __align__(1024) u8 smem[];
  const bool sw = !WIN && p.splits <= 6;
  const int bh = sw ? blockIdx.y : blockIdx.x, split = sw ? blockIdx.x : blockIdx.y;
  const int batch = bh / 2, head = bh % 2;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, group = lane / 4, sub = lane % 4;
  int total, past, first;
  key_range<WIN>(p, batch, total, past, first);
  const int tiles = (past - first + 127) / 128, runs = tile_runs<WIN>(p, tiles);
  const int owner = owner_run(runs, tiles, p.splits);
  if (split > owner) return;
  const int t0 = split < runs ? tiles * split / runs : tiles, count = split < runs ? tiles * (split + 1) / runs - t0 : 0;
  const u32 base = smem_u32(smem), vhalf = base + ST * 16384;
  const int key0 = tid / 4, chunk = tid % 4;
  const u32 dst = base + k_off(key0, chunk);
  u8* ksrc = p.kc + head * 64 + chunk * 16;
  u8* vsrc = p.vc + head * 64 + chunk * 16;
  const int* pt = p.pt + (long long)batch * p.width + first + t0 * 128 + key0;
  const int left = past - first - t0 * 128 - key0;
  auto rows = [&](int t, int (&rr)[4]) {
#pragma unroll
    for (int r = 0; r < 4; ++r) rr[r] = (t < count && 32 * r < left - 128 * t) ? __ldg(pt + t * 128 + 32 * r) : -1;
  };
  auto issue = [&](int t, const int (&rr)[4]) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      long long off = (long long)max(rr[r], 0) * 128;
      cp16(dst + (t % ST) * 16384 + 2048 * r, ksrc + off, rr[r] >= 0 ? 16 : 0);
      cp16(dst + (t % ST) * 16384 + 2048 * r + 8192, vsrc + off, rr[r] >= 0 ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  {
    int pr[ST][4];
#pragma unroll
    for (int i = 0; i < ST; ++i) rows(i, pr[i]);
#pragma unroll
    for (int i = 0; i < ST; ++i) issue(i, pr[i]);
  }
  const int j = lane / 4;
  const long long dest = p.loc32 ? (long long)((const int*)p.loc)[batch * 8 + j] : ((const long long*)p.loc)[batch * 8 + j];
  float2 qc[2][4], qs[2][4], kc[4], ks[4];
  if constexpr (WIN) {
    load_rope<16, 4>(p.cs + p.pos[batch * 8 + 2 * warp] * 64, sub, qc[0], qs[0]);
    load_rope<16, 4>(p.cs + p.pos[batch * 8 + 2 * warp + 1] * 64, sub, qc[1], qs[1]);
    if (warp == 0) load_rope<4, 16>(p.cs + p.pos[batch * 8 + j] * 64, chunk, kc, ks);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  u32 qa[2][4];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const long long tok = (long long)batch * 8 + 2 * warp + rh;
    uint4 w;
    if constexpr (WIN) {
      w = norm_rope_e4<16, 4>((const u16*)p.q + tok * p.qs + (head * 8 + group) * 64, qc[rh], qs[rh], p.q_eps, sub);
    } else {
      const u8* x = (const u8*)p.q + ((long long)p.cu_q[batch] + 2 * warp + rh) * p.qs + (head * 8 + group) * 64 + sub * 4;
      w = make_uint4(*(const u32*)x, *(const u32*)(x + 16), *(const u32*)(x + 32), *(const u32*)(x + 48));
    }
    qa[0][rh] = w.x; qa[0][2 + rh] = w.y; qa[1][rh] = w.z; qa[1][2 + rh] = w.w;
  }
  float acc[8][4] = {}, m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  for (int t = 0; t < count; ++t) {
    cp_wait<ST - 1>(); sync_smem();
    const u32 stage = base + (t % ST) * 16384;
    float sc[64] = {};
    wg_fence(); wg_n128<0>(sc, qa[0], sw64_desc(stage)); wg_n128<1>(sc, qa[1], sw64_desc(stage) + 2); wg_commit();
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      int i = tid + 128 * r, key = i / 4, c = i % 4;
      uint4 v = *(const uint4*)(smem + (stage - base) + 8192 + k_off(key, c));
      u32 d0 = vhalf - base + key * 128 + (((2 * c) ^ (key & 7)) << 4);
      u32 d1 = vhalf - base + key * 128 + (((2 * c + 1) ^ (key & 7)) << 4);
      *(uint4*)(smem + d0) = make_uint4(e2h(v.x), e2h(v.x >> 16), e2h(v.y), e2h(v.y >> 16));
      *(uint4*)(smem + d1) = make_uint4(e2h(v.z), e2h(v.z >> 16), e2h(v.w), e2h(v.w >> 16));
    }
    wg_wait();
#pragma unroll
    for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(sc[i]) :: "memory");
    const int p0 = first + (t0 + t) * 128;
    if (p0 + 128 > past || (WIN && t0 + t == 0)) {
#pragma unroll
      for (int c = 0; c < 16; ++c)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            int pos = p0 + 8 * c + 2 * sub + e;
            if (pos >= past || (WIN && pos <= past + 2 * warp + rh - p.window)) sc[c * 4 + rh * 2 + e] = NEG_INF;
          }
    }
    softmax_pv<16>(sc, acc, m, l, p.scale, sw128_desc(vhalf), [&] {
      sync_smem();
      int rr[4];
      rows(t + ST, rr);
      issue(t + ST, rr);
    });
    if constexpr (WIN) __syncthreads();
  }
  if constexpr (!WIN) __syncthreads();
  cp_wait<0>();
  if (split == owner) {
    const long long tok = (long long)batch * 8 + j;
    if (warp == 0) {
      uint4 nk;
      if constexpr (WIN) {
        nk = norm_rope_e4<4, 16>((const u16*)p.q + tok * p.qs + 1024 + head * 64, kc, ks, p.q_eps, chunk);
      } else {
        nk = *(const uint4*)(p.knew + tok * p.ks + head * 64 + chunk * 16);
      }
      if (dest != 0) *(uint4*)(ksrc + dest * 128) = nk;
      *(uint4*)(smem + k_off(j, chunk)) = nk;
    } else if (warp == 1) {
      uint4 nv;
      if constexpr (WIN) {
        const u16* vrow = (const u16*)p.q + tok * p.qs + 1152 + head * 64 + chunk * 16;
        u32 w[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          float4 v = ld_bf4(vrow + b * 4);
          w[b] = pack_e4(v.x, v.y, v.z, v.w);
        }
        nv = make_uint4(w[0], w[1], w[2], w[3]);
      } else {
        nv = *(const uint4*)(p.vnew + tok * p.ks + head * 64 + chunk * 16);
      }
      if (dest != 0) *(uint4*)(vsrc + dest * 128) = nv;
      u32 d0 = vhalf - base + j * 128 + (((2 * chunk) ^ (j & 7)) << 4);
      *(uint4*)(smem + d0) = make_uint4(e2h(nv.x), e2h(nv.x >> 16), e2h(nv.y), e2h(nv.y >> 16));
      *(uint4*)(smem + (d0 ^ 16u)) = make_uint4(e2h(nv.z), e2h(nv.z >> 16), e2h(nv.w), e2h(nv.w >> 16));
    } else if (warp == 2) {
      u32 d0 = vhalf - base + (8 + j) * 128 + (((2 * chunk) ^ ((8 + j) & 7)) << 4);
      *(uint4*)(smem + d0) = *(uint4*)(smem + (d0 ^ 16u)) = make_uint4(0, 0, 0, 0);
    }
    sync_smem();
    float sc[4] = {};
    wg_fence(); wg_n8<0>(sc, qa[0], sw64_desc(base)); wg_n8<1>(sc, qa[1], sw64_desc(base) + 2); wg_commit(); wg_wait();
    asm volatile("" : "+f"(sc[0]), "+f"(sc[1]), "+f"(sc[2]), "+f"(sc[3]) :: "memory");
#pragma unroll
    for (int rh = 0; rh < 2; ++rh)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        int key = 2 * sub + e, qt = 2 * warp + rh;
        if (past + key >= total || key > qt || (WIN && qt - key >= p.window)) sc[rh * 2 + e] = NEG_INF;
      }
    softmax_pv<1>(sc, acc, m, l, p.scale, sw128_desc(vhalf), [] {});
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    float* out = p.partial + (((long long)batch * p.splits + split) * 128 + (2 * warp + rh) * 16 + head * 8 + group) * 66;
    float sum = sum4(l[rh]);
#pragma unroll
    for (int c = 0; c < 8; ++c) *(float2*)(out + 8 * c + 2 * sub) = make_float2(acc[c][rh * 2], acc[c][rh * 2 + 1]);
    if (sub == 0) { out[64] = m[rh]; out[65] = sum; }
  }
}
extern "C" __global__ __launch_bounds__(128, 3) void verify_split_full(Params p) { verify_split<false>(p); }
extern "C" __global__ __launch_bounds__(128) void verify_split_window(Params p) { verify_split<true>(p); }

// Merge 64 weighted sums and their denominator at a common maximum.
DEV void fold(float& m, float& l, float& a, float& b, float mx, float ls, float x, float y) {
  float mn = fmaxf(m, mx), ms = mn == NEG_INF ? 0.f : mn, old = ex2(m - ms), w = ex2(mx - ms);
  a = fmaf(a, old, x * w); b = fmaf(b, old, y * w); l = fmaf(l, old, ls * w); m = mn;
}

template<int NW, bool WIN> DEV void verify_merge(const Params& p, float (*states)[66]) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = NW > 1 ? blockIdx.x : blockIdx.x * 4 + warp, batch = row / 128, local = row % 128;
  int total, past, first;
  key_range<WIN>(p, batch, total, past, first);
  const int tiles = (past - first + 127) / 128, active = owner_run(tile_runs<WIN>(p, tiles), tiles, p.splits) + 1;
  const long long tok = (WIN ? (long long)batch * 8 : (long long)p.cu_q[batch]) + local / 16;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float m = NEG_INF, l = 0.f, a = 0.f, b = 0.f;
  for (int s = NW > 1 ? warp * 4 : 0; s < active; s += 4 * NW) {
    float mx[4], ls[4];
    float2 vs[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      mx[j] = NEG_INF; ls[j] = 0.f; vs[j] = make_float2(0.f, 0.f);
      if (s + j < active) {
        const float* src = p.partial + (((long long)batch * p.splits + s + j) * 128 + local) * 66;
        mx[j] = src[64]; ls[j] = src[65]; vs[j] = *(const float2*)(src + lane * 2);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) fold(m, l, a, b, mx[j], ls[j], vs[j].x, vs[j].y);
  }
  if constexpr (NW > 1) {
    states[warp][lane * 2] = a; states[warp][lane * 2 + 1] = b;
    if (lane == 0) { states[warp][64] = m; states[warp][65] = l; }
    __syncthreads();
    if (warp) return;
    m = NEG_INF; l = 0.f; a = 0.f; b = 0.f;
#pragma unroll
    for (int j = 0; j < NW; ++j) fold(m, l, a, b, states[j][64], states[j][65], states[j][lane * 2], states[j][lane * 2 + 1]);
  }
  float inv = l > 0.f ? 1.f / l : 0.f, v0 = a * inv, v1 = b * inv;
  if constexpr (WIN) {
    float sq = fmaf(v0, v0, v1 * v1);
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) sq += __shfl_xor_sync(~0u, sq, k);
    float nrm = rsqrtf(sq * (1.f / 64.f) + p.o_eps);
    u32 g = *(const u32*)((const u16*)p.q + tok * p.qs + 1280 + (local % 16) * 64 + lane * 2);
    v0 = v0 * nrm * (1.f / (1.f + expf(-bf2f((u16)g))));
    v1 = v1 * nrm * (1.f / (1.f + expf(-bf2f((u16)(g >> 16)))));
  }
  *(u32*)(p.out + (tok * 16 + local % 16) * 64 + lane * 2) = (u32)f2bf(v0) | ((u32)f2bf(v1) << 16);
}
extern "C" __global__ __launch_bounds__(128) void verify_merge_full_1w(Params p) { verify_merge<1, false>(p, nullptr); }
extern "C" __global__ __launch_bounds__(256) void verify_merge_full_8w(Params p) {
  __shared__ float s[8][66]; verify_merge<8, false>(p, s);
}
extern "C" __global__ __launch_bounds__(128) void verify_merge_win_1w(Params p) { verify_merge<1, true>(p, nullptr); }
extern "C" __global__ __launch_bounds__(256) void verify_merge_win_8w(Params p) {
  __shared__ float s[8][66]; verify_merge<8, true>(p, s);
}
"""

_KINDS = ("full", "window")
_SPLITS = tuple(f"verify_split_{k}" for k in _KINDS)
_NAMES = _SPLITS + (
    "verify_merge_full_1w",
    "verify_merge_full_8w",
    "verify_merge_win_1w",
    "verify_merge_win_8w",
)
_FMT, _KERNELS = "<13Q2q6i4f", {}


def _build_kernel(device):
    from cuda.bindings import driver as d, nvrtc

    def chk(res):
        if int(res[0]):
            raise RuntimeError(f"cuda: {res[0]}")
        return res[-1]

    prog = chk(nvrtc.nvrtcCreateProgram(_CUDA_SRC.encode(), b"verify.cu", 0, [], []))
    opts = [b"--gpu-architecture=sm_90a", b"-std=c++17", b"-default-device"]
    if int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]):
        log = b" " * nvrtc.nvrtcGetProgramLogSize(prog)[1]
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("NVRTC: " + log.decode(errors="replace"))
    cubin = b" " * nvrtc.nvrtcGetCUBINSize(prog)[1]
    nvrtc.nvrtcGetCUBIN(prog, cubin)
    nvrtc.nvrtcDestroyProgram(prog)
    with torch.cuda.device(device):
        torch.empty(0, device=device)
        mod = chk(d.cuModuleLoadData(cubin))
        funcs = {n: chk(d.cuModuleGetFunction(mod, n.encode())) for n in _NAMES}
        sa = d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        for n in _SPLITS:
            chk(d.cuFuncSetAttribute(funcs[n], sa, _SMEM))
        occ = [
            int(
                chk(d.cuOccupancyMaxActiveBlocksPerMultiprocessor(funcs[n], 128, _SMEM))
            )
            for n in _SPLITS
        ]
    if min(occ) < 1:
        raise RuntimeError("no resident block")
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    cfg, attr = d.CUlaunchConfig(), d.CUlaunchAttribute()
    cfg.gridDimZ = cfg.blockDimY = cfg.blockDimZ = 1
    attr.id = (
        d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    )
    attr.value.programmaticStreamSerializationAllowed = 1
    cfg.attrs, cfg.numAttrs = [attr], 1

    def launch(name, grid, threads, smem, params):
        buf = ctypes.create_string_buffer(params, len(params))
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(buf))
        cfg.gridDimX, cfg.gridDimY, cfg.blockDimX = grid[0], grid[1], threads
        cfg.sharedMemBytes, cfg.hStream = smem, torch.cuda.current_stream().cuda_stream
        (err,) = d.cuLaunchKernelEx(cfg, funcs[name], ctypes.addressof(argv), 0)
        if int(err):
            raise RuntimeError(f"{name}: {err}")

    return SimpleNamespace(
        d=d, funcs=funcs, sms=sms, resident=occ[0] * sms, launch=launch
    )


def _kernel(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _KERNELS:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            _KERNELS[idx] = _build_kernel(torch.device("cuda", idx))
        except Exception as exc:
            # Cache the failure so verify can fall back without rebuilding on this device.
            logging.getLogger(__name__).warning(
                "FP8 verify attention unavailable: %s", exc
            )
            _KERNELS[idx] = None
    return _KERNELS[idx]


def _run(
    kernel,
    window,
    batch,
    splits,
    tensors,
    strides,
    loc,
    scale,
    q_eps=0.0,
    o_eps=0.0,
    width=0,
    wave=0,
):
    ptrs = [0 if t is None else t.data_ptr() for t in tensors]
    params = struct.pack(
        _FMT,
        *ptrs,
        *strides,
        width,
        splits,
        window,
        int(loc.dtype == torch.int32),
        batch,
        wave,
        scale * math.log2(math.e),
        q_eps,
        o_eps,
        0.0,
    )
    kind, tag = ("window", "win") if window else ("full", "full")
    grid = (
        (splits, batch * HKV) if (not window and splits <= 6) else (batch * HKV, splits)
    )
    kernel.launch(f"verify_split_{kind}", grid, 128, _SMEM, params)
    use_8w = (wave or splits) >= 16
    merge, blk, thr = (
        (f"verify_merge_{tag}_8w", 128, 256)
        if use_8w
        else (f"verify_merge_{tag}_1w", 32, 128)
    )
    kernel.launch(merge, (batch * blk, 1), thr, 0, params)


def window_verify_attention(
    qkv, positions, cs, seq, pt, loc, kc, vc, q_eps, o_eps, window, scale
):
    """Return gated BF16 rows or None. qkv packs Q/K/V/gate. window includes the query."""
    batch = qkv.shape[0] // QLEN
    if not (
        1 <= batch <= MAX_WIN_BS
        and 1 <= window < 65536
        and cs.dtype == torch.float32
        and cs.dim() == 2
        and cs.shape[1] == HD
        and seq.dtype == pt.dtype == torch.int32
        and seq.numel() == batch
        and loc.dtype in (torch.int32, torch.int64)
        and positions.dtype == torch.int64
        and kc.dtype == _FP8
    ):
        return None
    kernel = _kernel(qkv.device)
    if kernel is None:
        return None
    runs = 16
    while runs > 2 and HKV * batch * (runs + (runs == 16)) > 2 * kernel.sms:
        runs //= 2
    splits = runs + 1 if runs == 16 else runs
    partial = torch.empty(
        (batch, splits, 128, 66), dtype=torch.float32, device=qkv.device
    )
    out = torch.empty((batch * QLEN, HQ * HD), dtype=torch.bfloat16, device=qkv.device)
    tensors = (qkv, None, None, positions, cs, seq, None, pt, loc, kc, vc, partial, out)
    _run(
        kernel,
        window,
        batch,
        splits,
        tensors,
        (qkv.stride(0), 0),
        loc,
        scale,
        q_eps,
        o_eps,
        pt.stride(0),
    )
    return out


def _plain(mod):
    nn = torch.nn.modules.module
    return not (
        mod._compiled_call_impl is not None
        or "forward" in mod.__dict__
        or mod._forward_hooks
        or mod._forward_pre_hooks
        or nn._global_forward_hooks
        or nn._global_forward_pre_hooks
    )


def _picks(op, backend, *args):
    if not (
        _plain(op)
        and fused_op.BACKEND_METHODS[backend] not in op.__dict__
        and fused_op.get_fused_op_backend() is None
        and not op.is_torch_compile
        and not fused_op._trace_enabled
    ):
        return False
    if op._forward_method is None:
        op._forward_method = op._resolve_forward_method()
    return (
        op._forward_method == op._forward_backend_dynamic
        and next(
            (
                c
                for c in op._dynamic_backend_candidates
                if op.backend_eligible(c, *args)
            ),
            None,
        )
        is backend
    )


def try_full_verify(b, layer, fb, q, k, v):
    """Store new K/V and return BF16 attention rows, or return None for fallback."""
    if not (
        type(q) is type(k) is type(v) is torch.Tensor
        and k.device == v.device == q.device
    ):
        return None
    dev, meta, pool, win, c = (
        q.device,
        b.forward_metadata,
        b.token_to_kv_pool,
        layer.sliding_window_size,
        torch._C,
    )
    if (
        not capture_mode.get_is_capture_mode()
        or _KERNEL_API_LOG_LEVEL
        or not envs.SGLANG_USE_SGL_FA3_KERNEL.get()
        or envs.SGLANG_ENABLE_ASYNC_ASSERT.get()
        or c._len_torch_dispatch_stack()
        or c._is_torch_function_mode_enabled()
        or c._autograd._profiler_enabled()
        or torch.is_grad_enabled()
        or meta is None
        or not (win is None or win <= -1)
        or layer.is_cross_attention
        or layer.logit_cap
        or layer.attn_type != AttentionType.DECODER
        or layer.k_scale is not None
        or layer.v_scale is not None
        or (
            layer.tp_q_head_num,
            layer.tp_k_head_num,
            layer.tp_v_head_num,
            layer.head_dim,
            layer.v_head_dim,
        )
        != (HQ, HKV, HKV, HD, HD)
        or not 0 < layer.scaling < float("inf")
        or (b.fa_impl_ver, b.num_splits, b.page_size, b.kv_cache_dtype)
        != (3, 0, 1, _FP8)
        or b.topk > 1
        or b.use_mla
        or b.fa_skip_kv_cache
        or b.kv_cache_is_mxfp8
        or b.kv_cache_dtype_str == "auto"
        or b.kv_index_translator.is_translating
        or b._kv_shard_pool is not None
        or (
            b.local_attn_builder is not None
            and b.local_attn_builder.applies(layer, meta)
        )
        or meta.image_token_ranges is not None
        or getattr(fb, "_attn_output", None) is not None
        or getattr(fb, "dcp_kv_mask", None) is not None
        or getattr(fb.spec_info, "ragged_verify_layout", None) is not None
        or type(meta.max_seq_len_q) is not int
        or meta.max_seq_len_q != QLEN
        or dev.type != "cuda"
        or torch.cuda.get_device_capability(dev) != (9, 0)
    ):
        return None
    full = pool
    if type(pool) is SWAKVPool:
        if pool.layers_mapping[layer.layer_id][1] or "set_kv_buffer" in pool.__dict__:
            return None
        full = pool.full_kv_pool
    if not (
        type(full) is MHATokenToKVPool
        and not ({"set_kv_buffer", "_store_kv_layer"} & full.__dict__.keys())
        and not (
            full.is_quantized_kv_cache
            or full.use_hnd
            or full.requires_physical_write_loc
        )
        and full.kv_cache_layout == "nhd"
        and full.dtype == _FP8
    ):
        return None
    kc, vc = pool.get_key_buffer(layer.layer_id), pool.get_value_buffer(layer.layer_id)
    seq, cu_q, pt, loc = (
        meta.cache_seqlens_int32,
        meta.cu_seqlens_q,
        meta.page_table,
        fb.out_cache_loc,
    )
    if not (
        all(
            type(t) is torch.Tensor and t.device == dev and t.is_contiguous()
            for t in (kc, vc, seq, cu_q, loc)
        )
        and type(pt) is torch.Tensor
        and pt.device == dev
    ):
        return None
    batch = seq.numel()
    n = batch * QLEN
    if not (
        1 <= batch <= MAX_FULL_BS
        and kc.dtype == vc.dtype == _FP8
        and kc.shape == vc.shape
        and kc.shape[1:] == (HKV, HD)
        and seq.dtype == cu_q.dtype == pt.dtype == torch.int32
        and seq.dim() == cu_q.dim() == 1
        and cu_q.numel() == batch + 1
        and pt.dim() == 2
        and pt.shape[0] >= batch
        and pt.stride(1) == 1
        and loc.dtype in (torch.int32, torch.int64)
        and loc.shape == (n,)
        and q.numel() == n * HQ * HD
        and k.numel() == v.numel() == n * HKV * HD
        and q.dtype == k.dtype == v.dtype
        and q.dtype in (_FP8, torch.bfloat16, torch.float16)
    ):
        return None
    kernel = _kernel(dev)
    if kernel is None:
        return None
    if q.dtype != _FP8:
        mf = torch.contiguous_format
        q, k, v = (
            q.to(_FP8, memory_format=mf),
            k.to(_FP8, memory_format=mf),
            v.to(_FP8, memory_format=mf),
        )
    else:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    wave = kernel.resident // (HKV * batch)
    splits = (
        MAX_SPLITS
        if wave >= MAX_SPLITS
        else max(1, min(64, 2 * wave if 18 <= wave < 48 else wave))
    )
    partial = torch.empty((batch, splits, 128, 66), dtype=torch.float32, device=dev)
    out = torch.empty((n, HQ * HD), dtype=torch.bfloat16, device=dev)
    _run(
        kernel,
        0,
        batch,
        splits,
        (q, k, v, None, None, seq, cu_q, pt, loc, kc, vc, partial, out),
        (HQ * HD, HKV * HD),
        loc,
        layer.scaling,
        width=pt.stride(0),
        wave=wave,
    )
    return out
