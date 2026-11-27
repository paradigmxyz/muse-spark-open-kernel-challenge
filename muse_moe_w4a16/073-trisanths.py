# okc: problem=muse_moe_w4a16

from typing import TypedDict

import time

import torch

from nvfp4 import dequantize

class Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor

class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str

class Inputs(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: Config

DEBUG = True

TINY = "auto"

T3 = "auto"

T3H = "auto"
T3H_DEADLINE = 262.0

WGS = "auto"
WGS_MAXM = 288
BUILD_VERBOSE = True
LOCAL_START, LOCAL_COUNT = 0, 32
H = I = 4096
UNIT_BYTES, CODE_BYTES = 36864, 32768
TCTL_ERR = 2
WG_STAGE_BYTES = 36864
WG_XROWS = 3072
WG_MAXIDS, WG_SSTRIDE, WG_GMAX, WG_FIXSLOT = 2304, 2304, 160, 32 * 512
WCTL_ERR = 2

W3 = False
W3_ARMS = {6: "gathb"}
W3_CTL, W3_PROBE = 4096, 16
W3CTL_ERR = 2
W3_CHECKS = ((33, "normal"), (64, "normal"), (128, "normal"), (128, "skewed"), (256, "normal"), (257, "normal"))
W3_RP = 24
W3_PROD_BUDGET = 125.0
_BASE_FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-Xptxas", "-warn-spills"]
_PREP_T0 = 0.0

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

#define NTHREADS 128
#define KDIM 4096
#define KC (KDIM / 64)
#define KQ (KDIM / 256)
#define CH 4
#define XROW 528

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
  return r;
}

__device__ __forceinline__ uint32_t scale_pair(uint32_t word, uint32_t bytepos) {
  uint32_t sel = bytepos | (4u << 4) | ((bytepos + 1u) << 8) | (4u << 12);
  uint32_t v = prmt(word, 0u, sel) << 4;
  v = bmul2(v, 0x7F007F00u);
  return bmul2(v, 0x77807780u);
}

__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t a[4]) {
  const uint32_t M = 0x81C081C0u;
  uint32_t r0 = q & M;
  uint32_t r1 = __funnelshift_r(q, q, 4) & M;
  uint32_t r2 = (q << 6) & M;
  uint32_t r3 = (__funnelshift_r(q, q, 6) & 0x81808180u) | (__funnelshift_l(q, q, 2) & 0x00400040u);
  a[0] = bmul2(r0, sg);
  a[1] = bmul2(r1, sg8);
  a[2] = bmul2(r2, sg);
  a[3] = bmul2(r3, sg8);
}

__device__ __forceinline__ void mma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}

__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ void bulk_copy(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

__device__ __forceinline__ void bulk_copy_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}

struct Params {
  const uint8_t* act;
  const int* ids;
  int nids;
  int local_start;
  const uint8_t* W;
  const uint8_t* S;
  const float* gs;
  __nv_bfloat16* out;
  float* ss;
  const float* normw;
};

__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}

__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, 128;" ::: "memory"); }

#ifndef OKC_W3ONLY

template <bool GATED, int TC, int KSPLIT, int STAGES, bool LEANSM = false>
struct Cfg {
  static constexpr int NT = (TC + 7) / 8;
  static constexpr int ROWW = 4 / KSPLIT;
  static constexpr int MT = 2;
  static constexpr int TILES = GATED ? 512 : 256;
  static constexpr int KCW = KC / KSPLIT;
  static constexpr int NK = KCW / CH;
  static constexpr int RB = GATED ? 4096 / (16 * ROWW) : 4096 / (32 * ROWW);
  static constexpr int WB = CH * 512;
  static constexpr int SB = 256;
  static constexpr int ST_W = 4 * MT * WB;
  static constexpr int ST_S = 4 * MT * SB;
  static constexpr int ST_X = KSPLIT * TC * XROW;
  static constexpr int STAGE = ST_W + ST_S + ST_X;
  static constexpr int NTH = 160;
  static constexpr int NRPASS = (LEANSM && KSPLIT > 1) ? 2 : 1;
  static constexpr int MTPP = MT / NRPASS;
  static constexpr int RED = KSPLIT > 1 ? (KSPLIT - 1) * ROWW * MTPP * NT * 4 * 32 : 0;
  static constexpr int RMAXR = TC >= 16 ? 13 : 4;
  static size_t smem(int nids) {
    const size_t ring = (size_t)STAGES * STAGE + 16 * STAGES + (size_t)RED * 4;
    if (!LEANSM) return ring + (32 * 5 + 4 + NTH) * 4 + (size_t)nids * 4;
    return (ring + (32 * 4 + 4) * 4 + (size_t)nids * 2 + 15) & ~(size_t)15;
  }
};

template <bool GATED, int TC, int KSPLIT, int STAGES, bool LEANSM = false>
__global__ void __launch_bounds__(160) gemm_kernel(Params p) {
  using C = Cfg<GATED, TC, KSPLIT, STAGES, LEANSM>;
  using LIdx = typename std::conditional<LEANSM, uint16_t, int>::type;
  constexpr int ROWW = C::ROWW, MT = C::MT, NT = C::NT, NK = C::NK, RB = C::RB;
  constexpr int NRPASS = C::NRPASS, MTPP = C::MTPP, RMAXR = C::RMAXR;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * C::STAGE);
  uint64_t* empty = full + STAGES;
  float* s_red = reinterpret_cast<float*>(empty + STAGES);
  int* s_cnt = reinterpret_cast<int*>(s_red + C::RED);
  int* s_off = s_cnt + 32;
  int* s_act = s_off + 32;
  int* s_ibase = s_act + 32;
  int* s_cur = LEANSM ? reinterpret_cast<int*>(smem) + C::NTH : s_ibase + 32;
  int* s_misc = LEANSM ? s_ibase + 32 : s_cur + 32;
  int* s_wc = LEANSM ? reinterpret_cast<int*>(smem) : s_misc + 4;
  LIdx* s_list = reinterpret_cast<LIdx*>(LEANSM ? s_misc + 4 : s_wc + C::NTH);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (GATED) gdc_launch();
  if (GATED && blockIdx.x == 0)
    for (int i = tid; i < p.nids; i += C::NTH) p.ss[i] = 0.f;

  if (tid == 0)
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_addr(full + s), 1);
      mbar_init(smem_addr(empty + s), 4);
    }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  if (p.nids <= C::NTH * RMAXR) {
    const int rr = (p.nids + C::NTH - 1) / C::NTH, cw = rr * 32;
    int idv[RMAXR], ev[RMAXR], rk[RMAXR];
#pragma unroll
    for (int j = 0; j < RMAXR; ++j) idv[j] = __ldg(p.ids + min(warp * cw + j * 32 + lane, p.nids - 1));
#pragma unroll
    for (int j = 0; j < RMAXR; ++j) {
      const unsigned l = (unsigned)(idv[j] - p.local_start);
      ev[j] = (j < rr && warp * cw + j * 32 + lane < p.nids && l < 32u) ? (int)l : -1;
    }
    s_wc[warp * 32 + lane] = 0;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < RMAXR; ++j) {
      if (j < rr) {
        const unsigned peers = __match_any_sync(0xffffffffu, ev[j]);
        const int rank = __popc(peers & ((1u << lane) - 1u));
        const int before = s_wc[warp * 32 + (ev[j] & 31)];
        rk[j] = before + rank;
        __syncwarp();
        if (ev[j] >= 0 && rank == 0) s_wc[warp * 32 + ev[j]] = before + __popc(peers);
        __syncwarp();
      }
    }
    __syncthreads();
    int tot = 0, pw = 0;
#pragma unroll
    for (int w = 0; w < C::NTH / 32; ++w) {
      const int v = s_wc[w * 32 + lane];
      tot += v;
      if (w < warp) pw += v;
    }
    const int nitem = RB * ((tot + TC - 1) / TC);
    int icnt = tot, iitem = nitem;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, icnt, d);
      const int b = __shfl_up_sync(0xffffffffu, iitem, d);
      if (lane >= d) {
        icnt += a;
        iitem += b;
      }
    }
    const int off = icnt - tot;
    const unsigned actm = __ballot_sync(0xffffffffu, tot > 0);
    if (warp == 0) {
      s_cnt[lane] = tot;
      s_off[lane] = off;
      if (tot > 0) {
        const int ai = __popc(actm & ((1u << lane) - 1u));
        s_act[ai] = lane;
        s_ibase[ai] = iitem - nitem;
      }
      if (lane == 31) {
        s_misc[0] = __popc(actm);
        s_misc[1] = iitem;
      }
    }
    const int start = off + pw;
#pragma unroll
    for (int j = 0; j < RMAXR; ++j) {
      if (j < rr) {
        const int b = __shfl_sync(0xffffffffu, start, ev[j] & 31);
        if (ev[j] >= 0) s_list[b + rk[j]] = warp * cw + j * 32 + lane;
      }
    }
    __syncthreads();
  } else {
    if (tid < 32) s_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < p.nids; i += C::NTH) {
      unsigned l = (unsigned)(__ldg(p.ids + i) - p.local_start);
      if (l < 32u) atomicAdd(s_cnt + l, 1);
    }
    __syncthreads();
    if (tid == 0) {
      int off = 0, na = 0, items = 0;
      for (int e = 0; e < 32; ++e) {
        s_off[e] = off;
        s_cur[e] = off;
        if (s_cnt[e] > 0) {
          s_act[na] = e;
          s_ibase[na] = items;
          items += RB * ((s_cnt[e] + TC - 1) / TC);
          ++na;
        }
        off += s_cnt[e];
      }
      s_misc[0] = na;
      s_misc[1] = items;
    }
    __syncthreads();
    for (int r0 = 0; r0 < p.nids; r0 += C::NTH) {
      s_wc[tid] = 0;
      __syncthreads();
      const int i = r0 + tid;
      int e = -1;
      if (i < p.nids) {
        const unsigned l = (unsigned)(__ldg(p.ids + i) - p.local_start);
        if (l < 32u) e = (int)l;
      }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      const int rank = __popc(peers & ((1u << lane) - 1u));
      if (e >= 0 && rank == 0) s_wc[warp * 32 + e] = __popc(peers);
      __syncthreads();
      if (e >= 0) {
        int off = s_cur[e] + rank;
        for (int w = 0; w < warp; ++w) off += s_wc[w * 32 + e];
        s_list[off] = i;
      }
      __syncthreads();
      if (tid < 32) {
        int add = 0;
        for (int w = 0; w < C::NTH / 32; ++w) add += s_wc[w * 32 + tid];
        s_cur[tid] += add;
      }
      __syncthreads();
    }
  }
  if (LEANSM) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
  }
  const int n_act = s_misc[0], n_items = s_misc[1];

  struct Item {
    int e, rb, tc, chunks;
  };
  auto decode = [&](int item) {
    int j = 0;
    while (j + 1 < n_act && s_ibase[j + 1] <= item) ++j;
    const int e = s_act[j];
    const int chunks = (s_cnt[e] + TC - 1) / TC;
    const int local = item - s_ibase[j];
    return Item{e, local / chunks, local % chunks, chunks};
  };

  if (warp == 4) {
    const uint64_t first = evict_first_policy();
    int step = 0;
    bool waited = GATED;
    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
      const Item it = decode(item);
      const int base = it.tc * TC;
      const int nvalid = min(TC, s_cnt[it.e] - base);
      for (int ks = 0; ks < NK; ++ks, ++step) {
        const int slot = step % STAGES;
        if (step >= STAGES) mbar_wait(smem_addr(empty + slot), ((step / STAGES) - 1) & 1);
        const uint32_t bar = smem_addr(full + slot);
        uint8_t* st = smem + slot * C::STAGE;
        if (lane == 0) mbar_expect(bar, 8 * C::WB + 8 * C::SB + KSPLIT * nvalid * 512);
        __syncwarp();
        if (lane < 16) {
          const int c = lane;
          const int ww = (c & 7) >> 1, mt = c & 1;
          const int wwr = ww % ROWW, wwk = ww / ROWW;
          const int tile = GATED ? (it.rb * ROWW + wwr) + mt * 256 : (it.rb * ROWW + wwr) * 2 + mt;
          const int kc = wwk * C::KCW + ks * CH;
          const size_t trow = (size_t)(it.e * C::TILES + tile);
          if (c < 8) {
            const uint8_t* src = p.W + (trow * KC + kc) * 512;
            if (it.chunks == 1) bulk_copy_hint(smem_addr(st + (ww * MT + mt) * C::WB), src, C::WB, bar, first);
            else bulk_copy(smem_addr(st + (ww * MT + mt) * C::WB), src, C::WB, bar);
          } else {
            const uint8_t* src = p.S + (trow * KQ + kc / 4) * 256;
            if (it.chunks == 1) bulk_copy_hint(smem_addr(st + C::ST_W + (ww * MT + mt) * C::SB), src, C::SB, bar, first);
            else bulk_copy(smem_addr(st + C::ST_W + (ww * MT + mt) * C::SB), src, C::SB, bar);
          }
        }
        if (!waited) {
          gdc_wait();
          waited = true;
        }
        for (int c = lane; c < KSPLIT * nvalid; c += 32) {
          const int xk = c / nvalid, n = c % nvalid;
          const int r = s_list[s_off[it.e] + base + n];
          const int row = GATED ? (r >> 3) : r;
          const int kc = xk * C::KCW + ks * CH;
          bulk_copy(smem_addr(st + C::ST_W + C::ST_S + (xk * TC + n) * XROW),
                    p.act + ((size_t)row * KDIM + kc * 64) * 2, 512, bar);
        }
      }
    }
    return;
  }

  if (!GATED) gdc_wait();
  const int g = lane >> 2, t = lane & 3;
  const int wr = warp % ROWW, wk = warp / ROWW;
  float acc[MT][NT][4];
  int step = 0;
  for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
    const Item it = decode(item);
    const int cnt = s_cnt[it.e], base = it.tc * TC;
    const int nvalid = min(TC, cnt - base);
    const int nact = (nvalid + 7) / 8;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.f;
    int xrow[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) xrow[nt] = (wk * TC + min(nt * 8 + g, nvalid - 1)) * XROW + t * 32;
    for (int ks = 0; ks < NK; ++ks, ++step) {
      const int slot = step % STAGES;
      mbar_wait(smem_addr(full + slot), (step / STAGES) & 1);
      const uint8_t* st = smem + slot * C::STAGE;
      const uint8_t* wb[MT];
      uint2 sc[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        wb[mt] = st + (warp * MT + mt) * C::WB + lane * 16;
        sc[mt] = *reinterpret_cast<const uint2*>(st + C::ST_W + (warp * MT + mt) * C::SB + lane * 8);
      }
      const uint8_t* xs = st + C::ST_W + C::ST_S;
#pragma unroll
      for (int c = 0; c < CH; ++c) {
        uint4 wv[MT];
        uint32_t sg[MT], sg8[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          wv[mt] = *reinterpret_cast<const uint4*>(wb[mt] + c * 512);
          const uint32_t wd = (c >> 1) ? sc[mt].y : sc[mt].x;
          const uint32_t bp = (c & 1) * 2;
          const uint32_t sp = scale_pair(wd, bp);
          sg[mt] = prmt(sp, sp, 0x1010u);
          sg8[mt] = prmt(sp, sp, 0x3232u);
        }
        uint4 xv[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (nt < nact) {
            const uint4* xp = reinterpret_cast<const uint4*>(xs + xrow[nt] + c * 128);
            xv[nt][0] = xp[0];
            xv[nt][1] = xp[1];
          }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const uint32_t q = s == 0 ? wv[mt].x : s == 1 ? wv[mt].y : s == 2 ? wv[mt].z : wv[mt].w;
            uint32_t a[4];
            dequant(q, sg[mt], sg8[mt], a);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              if (nt < nact) {
                const uint4 x = xv[nt][s >> 1];
                mma(acc[mt][nt], a, (s & 1) ? x.z : x.x, (s & 1) ? x.w : x.y);
              }
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(empty + slot));
    }

    int tile[MT];
    if (GATED) {
      tile[0] = it.rb * ROWW + wr;
      tile[1] = tile[0] + 256;
    } else {
      tile[0] = (it.rb * ROWW + wr) * 2;
      tile[1] = tile[0] + 1;
    }
    if (KSPLIT > 1) {
#pragma unroll
      for (int pass = 0; pass < NRPASS; ++pass) {
        if (wk > 0) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (mt / MTPP == pass) {
#pragma unroll
              for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                  s_red[((((wk - 1) * ROWW + wr) * MTPP * NT + (mt % MTPP) * NT + nt) * 4 + i) * 32 + lane] =
                      acc[mt][nt][i];
            }
          }
        }
        consumer_sync();
        if (wk == 0) {
          for (int k = 0; k < KSPLIT - 1; ++k) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (mt / MTPP == pass) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                  for (int i = 0; i < 4; ++i)
                    acc[mt][nt][i] += s_red[(((k * ROWW + wr) * MTPP * NT + (mt % MTPP) * NT + nt) * 4 + i) * 32 + lane];
              }
            }
          }
        }
        consumer_sync();
      }
    }
    if (wk == 0) {
      const float gscale = __ldg(p.gs + it.e) * 128.f;
      const LIdx* lst = s_list + s_off[it.e] + base;
      if (GATED) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int col = nt * 8 + 2 * t + (i & 1);
            const int row = tile[0] * 16 + g + (i >> 1) * 8;
            if (col < nvalid) {
              const float gt = acc[0][nt][i] * gscale, up = acc[1][nt][i] * gscale;
              p.out[(size_t)lst[col] * KDIM + row] = __float2bfloat16_rn(gt / (1.f + expf(-gt)) * up);
            }
          }
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          float part[2] = {0.f, 0.f};
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int col = nt * 8 + 2 * t + (i & 1);
              const int row = tile[mt] * 16 + g + (i >> 1) * 8;
              const float z = acc[mt][nt][i] * gscale * __ldg(p.normw + row);
              part[i & 1] += z * z;
              if (col < nvalid) p.out[(size_t)lst[col] * KDIM + row] = __float2bfloat16_rn(z);
            }
          }
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float v = part[j];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            const int col = nt * 8 + 2 * t + j;
            if (g == 0 && col < nvalid) atomicAdd(p.ss + lst[col], v);
          }
        }
      }
    }
  }
  if (!GATED) gdc_launch();
}

__global__ void __launch_bounds__(256) combine_kernel(
    const __nv_bfloat16* __restrict__ z, const float* __restrict__ ss, const int* __restrict__ ids,
    const float* __restrict__ tw, int local_start, int local_count, __nv_bfloat16* __restrict__ out) {
  gdc_wait();
  const int tok = blockIdx.x, tid = threadIdx.x;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int r = tok * 8 + s;
    if ((unsigned)(__ldg(ids + r) - local_start) < (unsigned)local_count) {
      const float f = __ldg(tw + r) * rsqrtf(ss[r] * (1.f / KDIM) + 1e-8f);
      const uint4* p = reinterpret_cast<const uint4*>(z + (size_t)r * KDIM + tid * 16);
      uint4 v[2] = {p[0], p[1]};
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(v);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float2 fv = __bfloat1622float2(h[i]);
        acc[2 * i] += f * fv.x;
        acc[2 * i + 1] += f * fv.y;
      }
    }
  }
  __nv_bfloat162 o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  uint4* q = reinterpret_cast<uint4*>(out + (size_t)tok * KDIM + tid * 16);
  q[0] = reinterpret_cast<uint4*>(o)[0];
  q[1] = reinterpret_cast<uint4*>(o)[1];
}

static bool g_pdl = true;

template <typename K, typename... Args>
static void launch_k(K kern, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (pdl && g_pdl) ? 1 : 0;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, args...) == cudaSuccess, "launch failed");
}

template <bool GATED, int TC, int KSPLIT, int STAGES, bool LEANSM = false>
static void launch(const Params& p, cudaStream_t stream) {
  using C = Cfg<GATED, TC, KSPLIT, STAGES, LEANSM>;
  auto kern = gemm_kernel<GATED, TC, KSPLIT, STAGES, LEANSM>;
  const size_t smem = C::smem(p.nids);
  static int grid = 0;
  static size_t set_smem = 0;
  if (smem != set_smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess);
    set_smem = smem;
    int per_sm = 0, sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, C::NTH, smem);
    grid = sms * std::max(per_sm, 1);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    printf("[launch] gated=%d TC=%d KSPLIT=%d STAGES=%d lean=%d nids=%d smem=%zu per_sm=%d grid=%d regs=%d local=%zu\n",
           (int)GATED, TC, KSPLIT, STAGES, (int)LEANSM, p.nids, smem, per_sm, grid, fa.numRegs, fa.localSizeBytes);
  }
  launch_k(kern, dim3(grid), dim3(C::NTH), smem, stream, !GATED, p);
}

template <int TC, int KSPLIT, int STAGES, bool LEANSM = false>
static void run(const Params& p1, const Params& p2, cudaStream_t stream) {
  launch<true, TC, KSPLIT, STAGES, LEANSM>(p1, stream);
  launch<false, TC, KSPLIT, STAGES, LEANSM>(p2, stream);
}

static void run_variant(int vid, const Params& p1, const Params& p2, cudaStream_t stream) {
  switch (vid) {
    case 0: run<1, 4, 3>(p1, p2, stream); break;
    case 1: run<4, 4, 2, true>(p1, p2, stream); break;
    case 2: run<8, 1, 2>(p1, p2, stream); break;
    case 3: run<16, 1, 2, true>(p1, p2, stream); break;
    case 4: run<16, 1, 2>(p1, p2, stream); break;
    case 5: run<32, 1, 2, true>(p1, p2, stream); break;
    default: TORCH_CHECK(false, "bad variant");
  }
}

static int pick_variant(int M) {
  if (M <= 2) return 0;
  if (M <= 8) return 1;
  if (M <= 32) return 2;
  if (M <= 128) return 3;
  return 4;
}

static void make_params(Params& p1, Params& p2, const torch::Tensor& x, const torch::Tensor& ids, int local_start,
                        const torch::Tensor& w13, const torch::Tensor& s13, const torch::Tensor& gs13,
                        const torch::Tensor& w2, const torch::Tensor& s2, const torch::Tensor& gs2,
                        const torch::Tensor& normw, torch::Tensor& inter, torch::Tensor& z, torch::Tensor& ss) {
  p1 = Params{reinterpret_cast<const uint8_t*>(x.data_ptr()), ids.data_ptr<int>(), (int)ids.numel(), local_start,
              reinterpret_cast<const uint8_t*>(w13.data_ptr()), reinterpret_cast<const uint8_t*>(s13.data_ptr()),
              gs13.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), ss.data_ptr<float>(),
              nullptr};
  p2 = Params{reinterpret_cast<const uint8_t*>(inter.data_ptr()), ids.data_ptr<int>(), (int)ids.numel(), local_start,
              reinterpret_cast<const uint8_t*>(w2.data_ptr()), reinterpret_cast<const uint8_t*>(s2.data_ptr()),
              gs2.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(z.data_ptr()), ss.data_ptr<float>(),
              normw.data_ptr<float>()};
}

void set_pdl(bool on) { g_pdl = on; }

void moe_run(int64_t vid, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor s13,
             torch::Tensor gs13, torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor normw,
             torch::Tensor inter, torch::Tensor z, torch::Tensor ss, torch::Tensor out, int64_t local_start,
             int64_t local_count) {
  const int M = x.size(0);
  TORCH_CHECK(M <= 512 && local_count == 32 && x.size(1) == KDIM);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  Params p1, p2;
  make_params(p1, p2, x, ids, (int)local_start, w13, s13, gs13, w2, s2, gs2, normw, inter, z, ss);
  run_variant(vid >= 0 ? (int)vid : pick_variant(M), p1, p2, stream);
  launch_k(combine_kernel, dim3(M), dim3(256), 0, stream, true, (const __nv_bfloat16*)z.data_ptr(),
           (const float*)ss.data_ptr<float>(), (const int*)ids.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
           (int)local_start, (int)local_count, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

#endif

#define TN_THREADS 288
#define TN_UNIT 36864
#define TN_SLOTS 3
#define TN_NPART 4
#define TN_OFF_PART (TN_SLOTS * TN_UNIT)
#define TN_OFF_BAR (TN_OFF_PART + TN_NPART * 4096)
#define TN_OFF_TAB (TN_OFF_BAR + 128)
#define TN_T_WC 0
#define TN_T_JEXP 288
#define TN_T_JROW 352
#define TN_T_JN 416
#define TN_T_LIST 480
#define TN_T_POS 736
#define TN_T_MISC 992
#define TN_SMEM (TN_OFF_TAB + 1000 * 4)
#define TN_CTL_GEN 0
#define TN_CTL_BAR 1
#define TN_CTL_ERR 2
#define TN_CTL_DONE 64
#define TN_TIMEOUT 1000000000LL

static_assert(TN_SMEM <= 232448, "tiny kernel shared memory is over the 227 KB limit");
static_assert(TN_OFF_BAR % 16 == 0 && TN_OFF_TAB % 16 == 0 && TN_UNIT % 128 == 0, "tiny kernel alignment");

struct TParams {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t* wa;
  const uint8_t* wb;
  const float* gs13;
  const float* gs2;
  const float* normw;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ssb;
  int* ctl;
  __nv_bfloat16* out;
  int nids;
  int local_start;
  unsigned gmagic;
};

__device__ __forceinline__ int ld_acquire_gpu(const int* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void red_release_gpu(int* ptr, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t tn_try(uint32_t bar, uint32_t parity) {
  uint32_t done;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  return done;
}

__device__ __forceinline__ void tn_wait(uint32_t bar, uint32_t parity, volatile int* dead, int* errp, int bit) {
  if (tn_try(bar, parity)) return;
  const long long t0 = clock64();
  while (!tn_try(bar, parity)) {
    if (*dead) return;
    if (clock64() - t0 > TN_TIMEOUT) {
      *dead = 1;
      atomicOr(errp, bit);
      return;
    }
  }
}

__device__ __forceinline__ void tn_spin(const int* addr, int target, volatile int* dead, int* errp, int bit) {
  if (ld_acquire_gpu(addr) >= target) return;
  const long long t0 = clock64();
  while (ld_acquire_gpu(addr) < target) {
    if (*dead) return;
    if (clock64() - t0 > TN_TIMEOUT) {
      *dead = 1;
      atomicOr(errp, bit);
      return;
    }
    __nanosleep(64);
  }
}

#ifndef OKC_W3ONLY
__global__ void __launch_bounds__(TN_THREADS, 1) tiny_kernel(TParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + TN_OFF_BAR);
  uint64_t* empty = full + TN_SLOTS;
  uint64_t* pfull = empty + TN_SLOTS;
  uint64_t* pempty = pfull + TN_NPART;
  int* tab = reinterpret_cast<int*>(smem + TN_OFF_TAB);
  int* s_wc = tab + TN_T_WC;
  int* s_jexp = tab + TN_T_JEXP;
  int* s_jrow = tab + TN_T_JROW;
  int* s_jn = tab + TN_T_JN;
  int* s_list = tab + TN_T_LIST;
  int* s_pos = tab + TN_T_POS;
  volatile int* s_dead = tab + TN_T_MISC + 1;
  float4* part = reinterpret_cast<float4*>(smem + TN_OFF_PART);
  int* errp = p.ctl + TN_CTL_ERR;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nids = p.nids;
  const int gen = *reinterpret_cast<volatile const int*>(p.ctl + TN_CTL_GEN);

  if (tid == 0) {
    for (int s = 0; s < TN_SLOTS; ++s) {
      mbar_init(smem_addr(full + s), 1);
      mbar_init(smem_addr(empty + s), 8);
    }
    for (int b = 0; b < TN_NPART; ++b) {
      mbar_init(smem_addr(pfull + b), 256);
      mbar_init(smem_addr(pempty + b), 1);
    }
    *s_dead = 0;
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  if (warp == 8) {
    const int nlines = (nids >> 3) * 64;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(p.x);
    for (int li = blockIdx.x * 32 + lane; li < nlines; li += (int)gridDim.x * 32)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(xb + (size_t)li * 128));
  }

  int e = -1;
  if (tid < nids) {
    const unsigned l = (unsigned)(__ldg(p.ids + tid) - p.local_start);
    e = (l < 32u) ? (int)l : -1;
  }
  s_wc[warp * 32 + lane] = 0;
  __syncwarp();
  const unsigned peers = __match_any_sync(0xffffffffu, e);
  const int rank = __popc(peers & ((1u << lane) - 1u));
  if (e >= 0 && rank == 0) s_wc[warp * 32 + e] = __popc(peers);
  __syncthreads();
  int tot = 0, pw = 0;
#pragma unroll
  for (int w = 0; w < 9; ++w) {
    const int v = s_wc[w * 32 + lane];
    tot += v;
    if (w < warp) pw += v;
  }
  const int nj = (tot + 7) >> 3;
  int icnt = tot, jcnt = nj;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, icnt, d);
    const int b = __shfl_up_sync(0xffffffffu, jcnt, d);
    if (lane >= d) {
      icnt += a;
      jcnt += b;
    }
  }
  const int off = icnt - tot;
  const int joff = jcnt - nj;
  if (warp == 0) {
    for (int jj = 0; jj < nj; ++jj) {
      s_jexp[joff + jj] = lane;
      s_jrow[joff + jj] = off + jj * 8;
      s_jn[joff + jj] = min(8, tot - jj * 8);
    }
    if (lane == 31) tab[TN_T_MISC] = jcnt;
  }
  const int bq = __shfl_sync(0xffffffffu, off + pw, e & 31);
  if (tid < nids) {
    if (e >= 0) {
      s_list[bq + rank] = tid;
      s_pos[tid] = bq + rank;
    } else {
      s_pos[tid] = -1;
    }
  }
  __syncthreads();

  const int njobs = tab[TN_T_MISC];
  const int bi = blockIdx.x;
  const int ua = njobs << 9, ub = njobs << 8;
  const int uA0 = (int)__umulhi((unsigned)(bi * ua), p.gmagic);
  const int uA1 = (int)__umulhi((unsigned)((bi + 1) * ua), p.gmagic);
  const int uB0 = (int)__umulhi((unsigned)(bi * ub), p.gmagic);
  const int uB1 = (int)__umulhi((unsigned)((bi + 1) * ub), p.gmagic);
  const int nA = uA1 - uA0;
  const int nT = nA + (uB1 - uB0);

  if (warp < 8) {
    const int g = lane >> 2, t = lane & 3;
    uint4 xr[8][2];
    float acc[4][4];
    int xkey = -1, slot = 0, sph = 0, pb = 0, pph = 0;
#pragma unroll 1
    for (int u = 0; u < nT; ++u) {
      const bool isB = u >= nA;
      const int gi = isB ? (uB0 + u - nA) : (uA0 + u);
      const int job = isB ? (gi >> 8) : (gi >> 9);
      const int key = job * 2 + (isB ? 1 : 0);
      if (key != xkey) {
        xkey = key;
        if (isB) {
          tn_spin(p.ctl + TN_CTL_DONE + job, 512, s_dead, errp, 16);
          __syncwarp();
        }
        if (g < s_jn[job]) {
          const int q = s_jrow[job] + g;
          if (isB) {
            const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)q * KDIM + warp * 512 + t * 16);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              xr[c][0] = __ldcg(src + c * 8);
              xr[c][1] = __ldcg(src + c * 8 + 1);
            }
          } else {
            const uint4* src =
                reinterpret_cast<const uint4*>(p.x + (size_t)(s_list[q] >> 3) * KDIM + warp * 512 + t * 16);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              xr[c][0] = __ldg(src + c * 8);
              xr[c][1] = __ldg(src + c * 8 + 1);
            }
          }
        } else {
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            xr[c][0] = make_uint4(0u, 0u, 0u, 0u);
            xr[c][1] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        __syncwarp();
      }

      tn_wait(smem_addr(full + slot), (uint32_t)sph, s_dead, errp, 1);
      __syncwarp();
      const uint8_t* sb = smem + slot * TN_UNIT;
      const uint8_t* wbase = sb + warp * 4096 + lane * 16;
      const uint4 scv = *reinterpret_cast<const uint4*>(sb + 32768 + warp * 512 + lane * 16);
#pragma unroll
      for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[s][i] = 0.f;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wbase + c * 512);
        const uint32_t sw = ((c >> 1) == 0) ? scv.x : ((c >> 1) == 1) ? scv.y : ((c >> 1) == 2) ? scv.z : scv.w;
        const uint32_t sp = scale_pair(sw, (uint32_t)((c & 1) * 2));
        const uint32_t sg = prmt(sp, sp, 0x1010u), sg8 = prmt(sp, sp, 0x3232u);
        uint32_t a[4];
        dequant(wv.x, sg, sg8, a);
        mma(acc[0], a, xr[c][0].x, xr[c][0].y);
        dequant(wv.y, sg, sg8, a);
        mma(acc[1], a, xr[c][0].z, xr[c][0].w);
        dequant(wv.z, sg, sg8, a);
        mma(acc[2], a, xr[c][1].x, xr[c][1].y);
        dequant(wv.w, sg, sg8, a);
        mma(acc[3], a, xr[c][1].z, xr[c][1].w);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(empty + slot));

      if (u >= TN_NPART) tn_wait(smem_addr(pempty + pb), (uint32_t)(pph ^ 1), s_dead, errp, 8);
      float4 ps;
      ps.x = (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]);
      ps.y = (acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1]);
      ps.z = (acc[0][2] + acc[1][2]) + (acc[2][2] + acc[3][2]);
      ps.w = (acc[0][3] + acc[1][3]) + (acc[2][3] + acc[3][3]);
      part[(pb * 8 + warp) * 32 + lane] = ps;
      mbar_arrive(smem_addr(pfull + pb));
      if (++slot == TN_SLOTS) {
        slot = 0;
        sph ^= 1;
      }
      if (++pb == TN_NPART) {
        pb = 0;
        pph ^= 1;
      }
    }
  } else {
    const int g = lane >> 2, t = lane & 3;
    const uint64_t pol = evict_first_policy();
    float* ssc = p.ssb + (gen & 1) * 256;
    const uint32_t ring_addr = smem_addr(smem);
    const uint32_t full_addr = smem_addr(full);
    auto issue = [&](int u2, int sl) {
      const uint8_t* src;
      if (u2 < nA) {
        const int gi = uA0 + u2;
        src = p.wa + (size_t)(s_jexp[gi >> 9] * 512 + (gi & 511)) * TN_UNIT;
      } else {
        const int gi = uB0 + (u2 - nA);
        src = p.wb + (size_t)(s_jexp[gi >> 8] * 256 + (gi & 255)) * TN_UNIT;
      }
      const uint32_t bar = full_addr + (uint32_t)sl * 8u;
      mbar_expect(bar, TN_UNIT);
      bulk_copy_hint(ring_addr + (uint32_t)sl * TN_UNIT, src, TN_UNIT, bar, pol);
    };
    if (lane == 0) {
      const int first = nT < TN_SLOTS ? nT : TN_SLOTS;
      for (int u2 = 0; u2 < first; ++u2) issue(u2, u2);
    }
    if (blockIdx.x == 0) {
      float* other = p.ssb + ((gen + 1) & 1) * 256;
      for (int i = lane; i < 256; i += 32) other[i] = 0.f;
    }
    int slot = 0, sph = 0, pb = 0, pph = 0, run = 0;
#pragma unroll 1
    for (int u = 0; u < nT; ++u) {
      const bool isB = u >= nA;
      const int gi = isB ? (uB0 + u - nA) : (uA0 + u);
      const int job = isB ? (gi >> 8) : (gi >> 9);
      const int rb = gi & (isB ? 255 : 511);
      const int jn = s_jn[job], jrow = s_jrow[job];
      const float gsc = __ldg((isB ? p.gs2 : p.gs13) + s_jexp[job]) * 128.f;
      float nw0 = 0.f, nw1 = 0.f;
      if (isB) {
        nw0 = __ldg(p.normw + rb * 16 + g);
        nw1 = __ldg(p.normw + rb * 16 + g + 8);
      }
      if (u + TN_SLOTS < nT) {
        if (lane == 0) {
          tn_wait(smem_addr(empty + slot), (uint32_t)sph, s_dead, errp, 2);
          issue(u + TN_SLOTS, slot);
        }
        __syncwarp();
      }
      tn_wait(smem_addr(pfull + pb), (uint32_t)pph, s_dead, errp, 4);
      float4 sum = part[(pb * 8) * 32 + lane];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        const float4 v = part[(pb * 8 + w) * 32 + lane];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(pempty + pb));

      if (!isB) {
        const float g0 = sum.x * gsc, g1 = sum.y * gsc, up0 = sum.z * gsc, up1 = sum.w * gsc;
        const int f = rb * 8 + g;
        if (2 * t < jn)
          p.inter[(size_t)(jrow + 2 * t) * KDIM + f] = __float2bfloat16_rn(g0 / (1.f + expf(-g0)) * up0);
        if (2 * t + 1 < jn)
          p.inter[(size_t)(jrow + 2 * t + 1) * KDIM + f] = __float2bfloat16_rn(g1 / (1.f + expf(-g1)) * up1);
        ++run;
        if (u + 1 == nA || ((gi + 1) & 511) == 0) {
          __threadfence();
          __syncwarp();
          if (lane == 0) red_release_gpu(p.ctl + TN_CTL_DONE + job, run);
          run = 0;
        }
      } else {
        const int row0 = rb * 16 + g;
        const float y0 = sum.x * gsc * nw0, y1 = sum.y * gsc * nw0;
        const float y2 = sum.z * gsc * nw1, y3 = sum.w * gsc * nw1;
        float sa = y0 * y0 + y2 * y2, sc = y1 * y1 + y3 * y3;
        sa += __shfl_xor_sync(0xffffffffu, sa, 4);
        sa += __shfl_xor_sync(0xffffffffu, sa, 8);
        sa += __shfl_xor_sync(0xffffffffu, sa, 16);
        sc += __shfl_xor_sync(0xffffffffu, sc, 4);
        sc += __shfl_xor_sync(0xffffffffu, sc, 8);
        sc += __shfl_xor_sync(0xffffffffu, sc, 16);
        if (2 * t < jn) {
          float* yr = p.ybuf + (size_t)(jrow + 2 * t) * KDIM;
          yr[row0] = y0;
          yr[row0 + 8] = y2;
          if (g == 0) atomicAdd(ssc + jrow + 2 * t, sa);
        }
        if (2 * t + 1 < jn) {
          float* yr = p.ybuf + (size_t)(jrow + 2 * t + 1) * KDIM;
          yr[row0] = y1;
          yr[row0 + 8] = y3;
          if (g == 0) atomicAdd(ssc + jrow + 2 * t + 1, sc);
        }
      }
      if (++slot == TN_SLOTS) {
        slot = 0;
        sph ^= 1;
      }
      if (++pb == TN_NPART) {
        pb = 0;
        pph ^= 1;
      }
    }
    __threadfence();
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(p.ctl + TN_CTL_BAR, 1);
    if (old == (int)gridDim.x - 1) {
      atomicExch(p.ctl + TN_CTL_BAR, 0);
      __threadfence();
      atomicAdd(p.ctl + TN_CTL_GEN, 1);
    } else {
      const long long t0 = clock64();
      while (ld_acquire_gpu(p.ctl + TN_CTL_GEN) == gen) {
        if (clock64() - t0 > TN_TIMEOUT) {
          atomicOr(errp, 32);
          break;
        }
        __nanosleep(32);
      }
    }
    __threadfence();
  }
  __syncthreads();
  if (blockIdx.x == 0 && tid < 64) p.ctl[TN_CTL_DONE + tid] = 0;

  if (tid < 256) {
    const float* ssr = p.ssb + (gen & 1) * 256;
    for (int item = blockIdx.x; item < (nids >> 3) * 4; item += gridDim.x) {
      const int tk = item >> 2;
      const int col = ((item & 3) << 10) + tid * 4;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int q = s_pos[tk * 8 + s];
        if (q >= 0) {
          const float f = __ldg(p.tw + tk * 8 + s) * rsqrtf(__ldcg(ssr + q) * (1.f / KDIM) + 1e-8f);
          const float4 y = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * KDIM + col));
          o.x += f * y.x;
          o.y += f * y.y;
          o.z += f * y.z;
          o.w += f * y.w;
        }
      }
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(o.x, o.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(o.z, o.w);
      uint2 pk;
      pk.x = *reinterpret_cast<const uint32_t*>(&b0);
      pk.y = *reinterpret_cast<const uint32_t*>(&b1);
      *reinterpret_cast<uint2*>(p.out + (size_t)tk * KDIM + col) = pk;
    }
  }
}

static int g_tiny_grid = 0;
static unsigned g_tiny_magic = 0;

static void tiny_setup() {
  if (g_tiny_grid > 0) return;
  auto kern = tiny_kernel;
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TN_SMEM) == cudaSuccess,
              "tiny: shared memory attribute");
  int per_sm = 0, sms = 0, dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, TN_THREADS, (size_t)TN_SMEM);
  TORCH_CHECK(per_sm >= 1 && sms >= 1, "tiny: the kernel does not fit on an SM");
  cudaFuncAttributes fa;
  cudaFuncGetAttributes(&fa, kern);
  g_tiny_magic = (unsigned)((1ull << 32) / (unsigned long long)sms) + 1u;
  g_tiny_grid = sms;
  printf("[launch] tiny threads=%d smem=%d per_sm=%d grid=%d regs=%d local=%zu\n", TN_THREADS, (int)TN_SMEM, per_sm,
         g_tiny_grid, fa.numRegs, fa.localSizeBytes);
}

void tiny_init() { tiny_setup(); }

void moe_tiny(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wa, torch::Tensor wb,
              torch::Tensor gs13, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
              torch::Tensor ssb, torch::Tensor ctl, torch::Tensor out, int64_t local_start, int64_t local_count) {
  const int nm = (int)x.size(0);
  TORCH_CHECK(nm >= 1 && nm <= 32 && local_count == 32 && x.size(1) == KDIM, "tiny: bad shape");
  TORCH_CHECK(ids.numel() == nm * 8 && inter.size(0) >= nm * 8 && ybuf.size(0) >= nm * 8 && ctl.numel() >= 128 &&
                  ssb.numel() >= 512,
              "tiny: bad buffers");
  tiny_setup();
  TParams p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.tw = tw.data_ptr<float>();
  p.wa = reinterpret_cast<const uint8_t*>(wa.data_ptr());
  p.wb = reinterpret_cast<const uint8_t*>(wb.data_ptr());
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.normw = normw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.ybuf = ybuf.data_ptr<float>();
  p.ssb = ssb.data_ptr<float>();
  p.ctl = ctl.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.nids = nm * 8;
  p.local_start = (int)local_start;
  p.gmagic = g_tiny_magic;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  tiny_kernel<<<dim3(g_tiny_grid), dim3(TN_THREADS), TN_SMEM, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "tiny: launch failed");
}
#endif

#ifdef OKC_WGS
#define WG_THREADS 576
#define WG_SLOTS 3
#define WG_STAGE 36864
#define WG_XSLOT 32768
#define WG_OFF_X (WG_SLOTS * WG_STAGE)
#define WG_OFF_BAR (WG_OFF_X + WG_SLOTS * WG_XSLOT)
#define WG_OFF_TAB (WG_OFF_BAR + 128)
#define WG_JMAX 72
#define WG_GMAX 160
#define WG_MAXIDS 2304
#define WT_WC 0
#define WT_JEXP 512
#define WT_JROW 584
#define WT_JN 656
#define WT_JXR 728
#define WT_PCA 800
#define WT_PCB 874
#define WT_CSA 948
#define WT_CSB 1020
#define WT_FA 1092
#define WT_FB 1256
#define WT_MISC 1420
#define WT_LIST 1436
#define WT_POS 2588
#define WG_TABINTS 3740
#define WG_SMEM (WG_OFF_TAB + WG_TABINTS * 4)
#define WG_SMEM_ALLOC (WG_SMEM + 1024)
#define WC_GEN 0
#define WC_BAR 1
#define WC_ERR 2
#define WC_XREADY 3
#define WC_DONE 64
#define WC_FIXCNT 1280
#define WG_SSTRIDE 2304
#define WG_FIXSLOT (32 * 512)
#define WGS_COST_A0 98
#define WGS_COST_A1 14
#define WGS_COST_B0 89
#define WGS_COST_B1 11

static_assert(WG_SMEM_ALLOC <= 232448, "wgs kernel shared memory is over the 227 KB limit");
static_assert(WG_OFF_X % 1024 == 0 && WG_XSLOT % 1024 == 0 && WG_OFF_BAR % 16 == 0 && WG_OFF_TAB % 16 == 0 &&
                  WG_STAGE % 128 == 0,
              "wgs kernel alignment");
static_assert(WT_POS + WG_MAXIDS / 2 == WG_TABINTS && WT_LIST + WG_MAXIDS / 2 == WT_POS, "wgs table layout");

struct GParams {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t* wa;
  const uint8_t* wb;
  const float* gs13;
  const float* gs2;
  const float* normw;
  uint8_t* xa;
  uint8_t* xb;
  float* ybuf;
  float* ssb;
  float* fix;
  int* ctl;
  __nv_bfloat16* out;
  int nids;
  int local_start;
  float ginv;
};

__device__ __forceinline__ void wgs_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgs_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int NW>
__device__ __forceinline__ void wgs_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(NW) : "memory"); }
__device__ __forceinline__ void wgs_fence_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ void wgs_bar_cons() { asm volatile("bar.sync 1, 512;" ::: "memory"); }
__device__ __forceinline__ void wgs_bar_wg(int wg) { asm volatile("bar.sync %0, 128;" :: "r"(wg + 2) : "memory"); }

__device__ __forceinline__ uint64_t wgs_desc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFFu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

__device__ __forceinline__ void wgs_keep(uint32_t (&a)[2][4]) {
  asm volatile("" :: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
               "r"(a[1][3]));
}

#define WGR4 "%0, %1, %2, %3"
#define WGR8 WGR4 ", %4, %5, %6, %7"
#define WGR12 WGR8 ", %8, %9, %10, %11"
#define WGR16 WGR12 ", %12, %13, %14, %15"
#define WGR20 WGR16 ", %16, %17, %18, %19"
#define WGR24 WGR20 ", %20, %21, %22, %23"
#define WGR28 WGR24 ", %24, %25, %26, %27"
#define WGR32 WGR28 ", %28, %29, %30, %31"
#define WGC4 "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
#define WGC8 WGC4, "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
#define WGC12 WGC8, "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
#define WGC16 WGC12, "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
#define WGC20 WGC16, "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
#define WGC24 WGC20, "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
#define WGC28 WGC24, "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
#define WGC32 WGC28, "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define WGIN "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(on)

template <int NTT>
__device__ __forceinline__ void wgs_mma(float* d, const uint32_t* a, uint64_t desc, int on);
template <>
__device__ __forceinline__ void wgs_mma<1>(float* d, const uint32_t* a, uint64_t desc, int on) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {" WGR4 "}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
               : WGC4 : WGIN : "memory");
}
template <>
__device__ __forceinline__ void wgs_mma<2>(float* d, const uint32_t* a, uint64_t desc, int on) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {" WGR8 "}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
               : WGC8 : WGIN : "memory");
}
template <>
__device__ __forceinline__ void wgs_mma<3>(float* d, const uint32_t* a, uint64_t desc, int on) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {" WGR12 "}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
               : WGC12 : WGIN : "memory");
}
template <>
__device__ __forceinline__ void wgs_mma<4>(float* d, const uint32_t* a, uint64_t desc, int on) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {" WGR16 "}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
               : WGC16 : WGIN : "memory");
}
template <>
__device__ __forceinline__ void wgs_mma<5>(float* d, const uint32_t* a, uint64_t desc, int on) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {" WGR20 "}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
               : WGC20 : WGIN : "memory");
}
template <>
__device__ __forceinline__ void wgs_mma<6>(float* d, const uint32_t* a, uint64_t desc, int on) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {" WGR24 "}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
               : WGC24 : WGIN : "memory");
}
template <>
__device__ __forceinline__ void wgs_mma<7>(float* d, const uint32_t* a, uint64_t desc, int on) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {" WGR28 "}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
               : WGC28 : WGIN : "memory");
}
template <>
__device__ __forceinline__ void wgs_mma<8>(float* d, const uint32_t* a, uint64_t desc, int on) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" WGR32 "}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
               : WGC32 : WGIN : "memory");
}

struct WCtx {
  uint8_t* smem;
  int* tab;
  uint32_t full_w, empty_w, full_x, empty_x;
  uint32_t xring;
  volatile int* dead;
  int* errp;
  int tid, wg, w, lane, g, t;
  int gen;
};

struct WRing {
  int sw, pw, sx, px, pend;
};

__device__ __forceinline__ int wgs_bound(const int* pcum, const int* cst, int J, int len, int c, int G, float ginv) {
  if (c <= 0 || J == 0) return 0;
  if (c >= G) return J * len;
  const int tc = pcum[J];
  int tau = (int)(((float)c * (float)tc) * ginv);
  tau = min(tau, tc - 1);
  int lo = 0, hi = J - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (pcum[mid] <= tau) lo = mid; else hi = mid - 1;
  }
  int s = (int)(__fdividef((float)(tau - pcum[lo]), (float)cst[lo]) + 0.5f);
  s = min(s, len);
  return lo * len + s;
}

__device__ __forceinline__ int wgs_owner(const int* ftab, int G, int u0) {
  int lo = 0, hi = G - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (ftab[mid] <= u0) lo = mid; else hi = mid - 1;
  }
  return lo;
}

__device__ __forceinline__ void wgs_gather(const GParams& p, const WCtx& cx, int J) {
  const int* tab = cx.tab;
  const uint16_t* s_list = reinterpret_cast<const uint16_t*>(tab + WT_LIST);
  const int nrow = (J > 0) ? tab[WT_JROW + J - 1] + tab[WT_JN + J - 1] : 0;
  const uint8_t* xg = reinterpret_cast<const uint8_t*>(p.x);
#pragma unroll 1
  for (int T = blockIdx.x * 512 + cx.tid; T < nrow * 64; T += (int)gridDim.x * 512) {
    const int q = T >> 6, r = T & 63, st = r >> 2, c = r & 3;
    int lo = 0, hi = J - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (tab[WT_JROW + mid] <= q) lo = mid; else hi = mid - 1;
    }
    const int job = lo;
    const int n = q - tab[WT_JROW + job];
    const int npad = ((tab[WT_JN + job] + 7) >> 3) * 8;
    const uint4* src = reinterpret_cast<const uint4*>(xg + (size_t)(s_list[q] >> 3) * 8192 + st * 512 + c * 128);
    uint32_t sw[8][4];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const uint4 v = __ldg(src + u);
      sw[u][0] = v.x;
      sw[u][1] = v.y;
      sw[u][2] = v.z;
      sw[u][3] = v.w;
    }
    uint8_t* dst = p.xa + (size_t)tab[WT_JXR + job] * 8192 + (size_t)st * (npad * 512) + (size_t)c * (npad * 128) + n * 128;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#pragma unroll
      for (int jh = 0; jh < 2; ++jh) {
        const int iw = 2 * (s & 1) + jh, u0 = s >> 1;
        const uint4 v = make_uint4(sw[u0][iw], sw[2 + u0][iw], sw[4 + u0][iw], sw[6 + u0][iw]);
        *reinterpret_cast<uint4*>(dst + (((2 * s + jh) ^ (n & 7)) << 4)) = v;
      }
    }
  }
  __threadfence();
  wgs_fence_async();
  wgs_bar_cons();
  if (cx.tid == 0) red_release_gpu(p.ctl + WC_XREADY, 1);
}

template <int NTT>
__device__ __forceinline__ void wgs_epi_a(const float (&acc)[4 * NTT], const GParams& p, const WCtx& cx, int job, int unit) {
  const int e = cx.tab[WT_JEXP + job];
  const int jn = cx.tab[WT_JN + job];
  const float gsc = __ldg(p.gs13 + e) * 128.f;
  uint8_t* xb = p.xb + (size_t)cx.tab[WT_JXR + job] * 8192 + (size_t)(unit >> 1) * (NTT * 8 * 512);
  const int kk = ((unit & 1) << 7) + cx.wg * 32 + cx.w * 8 + cx.g;
  const int fc = kk >> 6, ft = (kk >> 4) & 3, fs = (kk >> 2) & 3, fj = kk & 3;
  const int fu = 2 * fs + (fj >> 1);
  uint8_t* xblk = xb + fc * (NTT * 1024) + 4 * ft + 2 * (fj & 1);
#pragma unroll
  for (int j = 0; j < NTT; ++j) {
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int r = 2 * cx.t + v;
      const int n = 8 * j + r;
      if (n < jn) {
        const float gt = acc[4 * j + v] * gsc, up = acc[4 * j + 2 + v] * gsc;
        const float h = gt * up * __fdividef(1.f, 1.f + __expf(fminf(-gt, 80.f)));
        *reinterpret_cast<__nv_bfloat16*>(xblk + n * 128 + ((fu ^ r) << 4)) = __float2bfloat16_rn(h);
      }
    }
  }
  __threadfence();
  wgs_fence_async();
  wgs_bar_wg(cx.wg);
  if ((cx.tid & 127) == 0) red_release_gpu(p.ctl + WC_DONE + job * 16 + (unit >> 1), 1);
}

template <int NTT>
__device__ __forceinline__ void wgs_epi_b(const float (&acc)[4 * NTT], const GParams& p, const WCtx& cx, int job, int unit) {
  const int e = cx.tab[WT_JEXP + job];
  const int jn = cx.tab[WT_JN + job], jrow = cx.tab[WT_JROW + job];
  const float gsc = __ldg(p.gs2 + e) * 128.f;
  const int row0 = unit * 256 + cx.wg * 64 + cx.w * 16 + cx.g;
  const float nw0 = __ldg(p.normw + row0) * gsc, nw1 = __ldg(p.normw + row0 + 8) * gsc;
  float* ssc = p.ssb + (cx.gen & 1) * WG_SSTRIDE;
#pragma unroll
  for (int j = 0; j < NTT; ++j) {
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int n = 8 * j + 2 * cx.t + v;
      const float y0 = acc[4 * j + v] * nw0, y1 = acc[4 * j + 2 + v] * nw1;
      float sq = y0 * y0 + y1 * y1;
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (n < jn) {
        float* yr = p.ybuf + (size_t)(jrow + n) * 4096;
        yr[row0] = y0;
        yr[row0 + 8] = y1;
        if (cx.g == 0) atomicAdd(ssc + jrow + n, sq);
      }
    }
  }
}

template <int NTT>
__device__ __forceinline__ void wgs_post(const float (&acc)[4 * NTT], float* slot, int ctid) {
#pragma unroll
  for (int i = 0; i < 4 * NTT; ++i) atomicAdd(slot + i * 512 + ctid, acc[i]);
}

template <int NTT>
__device__ __forceinline__ void wgs_take(float (&acc)[4 * NTT], float* slot, int ctid) {
#pragma unroll
  for (int i = 0; i < 4 * NTT; ++i) {
    acc[i] = __ldcg(slot + i * 512 + ctid);
    __stcg(slot + i * 512 + ctid, 0.f);
  }
}

template <int NTT>
__device__ __forceinline__ void wgs_math(float (&acc)[4 * NTT], uint32_t (&af)[2][2][4], const uint4 (&cw)[4], uint2 scv,
                                         uint64_t xdesc, bool first, uint32_t rel_addr, bool do_rel, int lane) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint32_t sw = (c < 2) ? scv.x : scv.y;
    const uint32_t sp = scale_pair(sw, (uint32_t)((c & 1) * 2));
    const uint32_t sg = prmt(sp, sp, 0x1010u), sg8 = prmt(sp, sp, 0x3232u);
#pragma unroll
    for (int gp = 0; gp < 2; ++gp) {
      dequant(gp == 0 ? cw[c].x : cw[c].z, sg, sg8, af[gp][0]);
      dequant(gp == 0 ? cw[c].y : cw[c].w, sg, sg8, af[gp][1]);
      wgs_fence();
      wgs_mma<NTT>(acc, af[gp][0], xdesc + (uint64_t)(c * NTT * 64 + 4 * gp), (first && c == 0 && gp == 0) ? 0 : 1);
      wgs_mma<NTT>(acc, af[gp][1], xdesc + (uint64_t)(c * NTT * 64 + 4 * gp + 2), 1);
      wgs_commit();
      wgs_wait<1>();
      if (c == 0 && gp == 0) {
        if (do_rel && lane == 0) mbar_arrive(rel_addr);
        __syncwarp();
      }
      wgs_keep(af[gp ^ 1]);
    }
  }
}

template <int NTT>
__device__ __forceinline__ void wgs_run_share(const GParams& p, const WCtx& cx, WRing& rg, uint32_t (&af)[2][2][4], int isB,
                                              int job, int unit, int nst, int fslot) {
  float acc[4 * NTT];
#pragma unroll
  for (int i = 0; i < 4 * NTT; ++i) acc[i] = 0.f;
#pragma unroll 1
  for (int k = 0; k < nst; ++k) {
    tn_wait(cx.full_w + (uint32_t)rg.sw * 8u, (uint32_t)rg.pw, cx.dead, cx.errp, 1);
    __syncwarp();
    const uint8_t* wst = cx.smem + rg.sw * WG_STAGE + cx.wg * 9216;
    uint4 cw[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) cw[c] = *reinterpret_cast<const uint4*>(wst + (c * 4 + cx.w) * 512 + cx.lane * 16);
    const uint2 scv = *reinterpret_cast<const uint2*>(wst + 8192 + cx.w * 256 + cx.lane * 8);
    __syncwarp();
    if (cx.lane == 0) mbar_arrive(cx.empty_w + (uint32_t)rg.sw * 8u);
    if (++rg.sw == WG_SLOTS) {
      rg.sw = 0;
      rg.pw ^= 1;
    }
    tn_wait(cx.full_x + (uint32_t)rg.sx * 8u, (uint32_t)rg.px, cx.dead, cx.errp, 4);
    __syncwarp();
    wgs_math<NTT>(acc, af, cw, scv, wgs_desc(cx.xring + (uint32_t)rg.sx * WG_XSLOT), k == 0,
                  cx.empty_x + (uint32_t)(rg.pend < 0 ? 0 : rg.pend) * 8u, rg.pend >= 0, cx.lane);
    rg.pend = rg.sx;
    if (++rg.sx == WG_SLOTS) {
      rg.sx = 0;
      rg.px ^= 1;
    }
  }
  wgs_wait<0>();
  __syncwarp();
  if (cx.lane == 0 && rg.pend >= 0) mbar_arrive(cx.empty_x + (uint32_t)rg.pend * 8u);
  __syncwarp();
  rg.pend = -1;
#pragma unroll
  for (int i = 0; i < 4 * NTT; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
  wgs_keep(af[0]);
  wgs_keep(af[1]);

  bool epi = (nst == 16);
  if (!epi) {
    float* slot = p.fix + (size_t)fslot * WG_FIXSLOT;
    wgs_post<NTT>(acc, slot, cx.tid);
    __threadfence();
    wgs_bar_cons();
    if (cx.tid == 0) {
      const int old = atomicAdd(p.ctl + WC_FIXCNT + fslot, nst);
      __threadfence();
      cx.tab[WT_MISC + 3] = (old + nst == 16) ? 1 : 0;
    }
    wgs_bar_cons();
    epi = *reinterpret_cast<volatile int*>(cx.tab + WT_MISC + 3) != 0;
    if (epi) {
      __threadfence();
      wgs_take<NTT>(acc, slot, cx.tid);
      if (cx.tid == 0) atomicExch(p.ctl + WC_FIXCNT + fslot, 0);
    }
  }
  if (epi) {
    if (isB) wgs_epi_b<NTT>(acc, p, cx, job, unit);
    else wgs_epi_a<NTT>(acc, p, cx, job, unit);
  }
  if (nst != 16) wgs_bar_cons();
}

#ifndef OKC_W3ONLY
__global__ void __launch_bounds__(WG_THREADS, 1) wgs_kernel(GParams p) {
  extern __shared__ __align__(1024) uint8_t wsmem[];
  uint8_t* smem = wsmem + ((1024u - (smem_addr(wsmem) & 1023u)) & 1023u);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + WG_OFF_BAR);
  uint64_t* full_w = bars;
  uint64_t* empty_w = bars + 3;
  uint64_t* full_x = bars + 6;
  uint64_t* empty_x = bars + 9;
  int* tab = reinterpret_cast<int*>(smem + WG_OFF_TAB);
  int* s_wc = tab + WT_WC;
  int* s_jexp = tab + WT_JEXP;
  int* s_jrow = tab + WT_JROW;
  int* s_jn = tab + WT_JN;
  int* s_jxr = tab + WT_JXR;
  int* s_pca = tab + WT_PCA;
  int* s_pcb = tab + WT_PCB;
  int* s_csa = tab + WT_CSA;
  int* s_csb = tab + WT_CSB;
  int* s_fa = tab + WT_FA;
  int* s_fb = tab + WT_FB;
  uint16_t* s_list = reinterpret_cast<uint16_t*>(tab + WT_LIST);
  uint16_t* s_pos = reinterpret_cast<uint16_t*>(tab + WT_POS);
  volatile int* s_dead = tab + WT_MISC + 1;
  int* errp = p.ctl + WC_ERR;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nids = p.nids;
  const int G = (int)gridDim.x;
  const int gen = *reinterpret_cast<volatile const int*>(p.ctl + WC_GEN);

  if (tid == 0) {
    for (int s = 0; s < WG_SLOTS; ++s) {
      mbar_init(smem_addr(full_w + s), 1);
      mbar_init(smem_addr(empty_w + s), 16);
      mbar_init(smem_addr(full_x + s), 1);
      mbar_init(smem_addr(empty_x + s), 16);
    }
    *s_dead = 0;
    tab[WT_MISC + 3] = 0;
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  if (blockIdx.x == 0) {
    float* other = p.ssb + ((gen + 1) & 1) * WG_SSTRIDE;
    for (int i = tid; i < WG_SSTRIDE; i += WG_THREADS) other[i] = 0.f;
  }

  const int rr = (nids + 511) >> 9;
  const int cw = rr * 32;
  int ev[5], rk[5];
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    ev[j] = -1;
    rk[j] = 0;
  }
  if (warp < 16) {
    int idv[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) idv[j] = __ldg(p.ids + min(warp * cw + j * 32 + lane, nids - 1));
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const unsigned l = (unsigned)(idv[j] - p.local_start);
      ev[j] = (j < rr && warp * cw + j * 32 + lane < nids && l < 32u) ? (int)l : -1;
    }
    s_wc[warp * 32 + lane] = 0;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      if (j < rr) {
        const unsigned peers = __match_any_sync(0xffffffffu, ev[j]);
        const int rank = __popc(peers & ((1u << lane) - 1u));
        const int before = s_wc[warp * 32 + (ev[j] & 31)];
        rk[j] = before + rank;
        __syncwarp();
        if (ev[j] >= 0 && rank == 0) s_wc[warp * 32 + ev[j]] = before + __popc(peers);
        __syncwarp();
      }
    }
  }
  __syncthreads();
  if (warp < 16) {
    int tot = 0, pw = 0;
#pragma unroll
    for (int w = 0; w < 16; ++w) {
      const int v = s_wc[w * 32 + lane];
      tot += v;
      if (w < warp) pw += v;
    }
    const int nj = (tot + 63) >> 6;
    int icnt = tot, jcnt = nj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, icnt, d);
      const int b = __shfl_up_sync(0xffffffffu, jcnt, d);
      if (lane >= d) {
        icnt += a;
        jcnt += b;
      }
    }
    const int off = icnt - tot;
    const int joff = jcnt - nj;
    if (warp == 0) {
      for (int jj = 0; jj < nj; ++jj) {
        s_jexp[joff + jj] = lane;
        s_jrow[joff + jj] = off + jj * 64;
        s_jn[joff + jj] = min(64, tot - jj * 64);
      }
      __syncwarp();
      const int nJ = __shfl_sync(0xffffffffu, jcnt, 31);
      int carry_a = 0, carry_b = 0, carry_x = 0;
      for (int r0 = 0; r0 < nJ; r0 += 32) {
        const int k = r0 + lane;
        int ca = 0, cb = 0, npad = 0;
        if (k < nJ) {
          const int ntt = (s_jn[k] + 7) >> 3;
          ca = WGS_COST_A0 + WGS_COST_A1 * ntt;
          cb = WGS_COST_B0 + WGS_COST_B1 * ntt;
          npad = ntt * 8;
        }
        const int va = ca * 512, vb = cb * 256;
        int ia = va, ib = vb, ix = npad;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int a = __shfl_up_sync(0xffffffffu, ia, d);
          const int b = __shfl_up_sync(0xffffffffu, ib, d);
          const int c = __shfl_up_sync(0xffffffffu, ix, d);
          if (lane >= d) {
            ia += a;
            ib += b;
            ix += c;
          }
        }
        if (k < nJ) {
          s_pca[k] = carry_a + ia - va;
          s_pcb[k] = carry_b + ib - vb;
          s_csa[k] = ca;
          s_csb[k] = cb;
          s_jxr[k] = carry_x + ix - npad;
        }
        carry_a += __shfl_sync(0xffffffffu, ia, 31);
        carry_b += __shfl_sync(0xffffffffu, ib, 31);
        carry_x += __shfl_sync(0xffffffffu, ix, 31);
      }
      if (lane == 0) {
        s_pca[nJ] = carry_a;
        s_pcb[nJ] = carry_b;
        tab[WT_MISC] = nJ;
      }
    }
    __syncwarp();
    const int start = off + pw;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      if (j < rr) {
        const int b = __shfl_sync(0xffffffffu, start, ev[j] & 31);
        const int id = warp * cw + j * 32 + lane;
        if (ev[j] >= 0) {
          s_list[b + rk[j]] = (uint16_t)id;
          s_pos[id] = (uint16_t)(b + rk[j]);
        } else if (id < nids) {
          s_pos[id] = (uint16_t)0xFFFF;
        }
      }
    }
  }
  __syncthreads();
  const int J = tab[WT_MISC];
  if (tid <= G) {
    s_fa[tid] = wgs_bound(s_pca, s_csa, J, 512, tid, G, p.ginv);
    s_fb[tid] = wgs_bound(s_pcb, s_csb, J, 256, tid, G, p.ginv);
  }
  __syncthreads();
  const int a0 = s_fa[blockIdx.x], a1 = s_fa[blockIdx.x + 1];
  const int b0 = s_fb[blockIdx.x], b1 = s_fb[blockIdx.x + 1];
  const int na = a1 - a0, ntot = na + (b1 - b0);

  if (warp < 16) {
    WCtx cx;
    cx.smem = smem;
    cx.tab = tab;
    cx.full_w = smem_addr(full_w);
    cx.empty_w = smem_addr(empty_w);
    cx.full_x = smem_addr(full_x);
    cx.empty_x = smem_addr(empty_x);
    cx.xring = smem_addr(smem + WG_OFF_X);
    cx.dead = s_dead;
    cx.errp = errp;
    cx.tid = tid;
    cx.wg = tid >> 7;
    cx.w = warp & 3;
    cx.lane = lane;
    cx.g = lane >> 2;
    cx.t = lane & 3;
    cx.gen = gen;
    wgs_gather(p, cx, J);
    uint32_t af[2][2][4];
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) af[b][s][i] = 0u;
    WRing rg;
    rg.sw = 0;
    rg.pw = 0;
    rg.sx = 0;
    rg.px = 0;
    rg.pend = -1;
#pragma unroll 1
    for (int isB = 0; isB < 2; ++isB) {
      const int* ftab = isB ? s_fb : s_fa;
      const int gend = isB ? b1 : a1;
      const int shift = isB ? 8 : 9;
      int g = isB ? b0 : a0;
#pragma unroll 1
      while (g < gend) {
        const int job = g >> shift;
        const int sidx = g & ((1 << shift) - 1);
        const int unit = sidx >> 4, st0 = sidx & 15;
        const int nst = min(16 - st0, gend - g);
        const int fslot = (nst == 16) ? 0 : wgs_owner(ftab, G, g - st0) + isB * G;
        switch ((s_jn[job] + 7) >> 3) {
          case 1: wgs_run_share<1>(p, cx, rg, af, isB, job, unit, nst, fslot); break;
          case 2: wgs_run_share<2>(p, cx, rg, af, isB, job, unit, nst, fslot); break;
          case 3: wgs_run_share<3>(p, cx, rg, af, isB, job, unit, nst, fslot); break;
          case 4: wgs_run_share<4>(p, cx, rg, af, isB, job, unit, nst, fslot); break;
          case 5: wgs_run_share<5>(p, cx, rg, af, isB, job, unit, nst, fslot); break;
          case 6: wgs_run_share<6>(p, cx, rg, af, isB, job, unit, nst, fslot); break;
          case 7: wgs_run_share<7>(p, cx, rg, af, isB, job, unit, nst, fslot); break;
          default: wgs_run_share<8>(p, cx, rg, af, isB, job, unit, nst, fslot); break;
        }
        g += nst;
      }
    }
  } else if (warp == 16) {
    if (lane == 0) {
      const uint64_t pol = evict_first_policy();
      const uint32_t ring = smem_addr(smem);
      int sl = 0, ph = 0, i = 0;
#pragma unroll 1
      for (int t = 0; t < ntot; ++t, ++i) {
        const int isB = t >= na;
        const int g = isB ? b0 + (t - na) : a0 + t;
        const int job = isB ? (g >> 8) : (g >> 9);
        const int sidx = g & (isB ? 255 : 511);
        const int e = s_jexp[job];
        const uint8_t* src = isB ? p.wb + (size_t)(e * 256 + sidx) * WG_STAGE : p.wa + (size_t)(e * 512 + sidx) * WG_STAGE;
        if (i >= WG_SLOTS) tn_wait(smem_addr(empty_w + sl), (uint32_t)(ph ^ 1), s_dead, errp, 2);
        const uint32_t bar = smem_addr(full_w + sl);
        mbar_expect(bar, WG_STAGE);
        bulk_copy_hint(ring + (uint32_t)sl * WG_STAGE, src, WG_STAGE, bar, pol);
        if (++sl == WG_SLOTS) {
          sl = 0;
          ph ^= 1;
        }
      }
    }
  } else {
    if (lane == 0) {
      const uint32_t xr = smem_addr(smem + WG_OFF_X);
      int sl = 0, ph = 0, i = 0;
      bool a_ok = false;
#pragma unroll 1
      for (int t = 0; t < ntot; ++t, ++i) {
        const int isB = t >= na;
        const int g = isB ? b0 + (t - na) : a0 + t;
        const int job = isB ? (g >> 8) : (g >> 9);
        const int st = g & 15;
        const uint32_t bytes = (uint32_t)(((s_jn[job] + 7) >> 3) * 8 * 512);
        if (i >= WG_SLOTS) tn_wait(smem_addr(empty_x + sl), (uint32_t)(ph ^ 1), s_dead, errp, 8);
        if (isB) {
          tn_spin(p.ctl + WC_DONE + job * 16 + st, 8, s_dead, errp, 32);
        } else if (!a_ok) {
          tn_spin(p.ctl + WC_XREADY, G, s_dead, errp, 16);
          a_ok = true;
        }
        wgs_fence_async();
        const uint8_t* src = (isB ? p.xb : p.xa) + (size_t)s_jxr[job] * 8192 + (size_t)st * bytes;
        const uint32_t bar = smem_addr(full_x + sl);
        mbar_expect(bar, bytes);
        bulk_copy(xr + (uint32_t)sl * WG_XSLOT, src, bytes, bar);
        if (++sl == WG_SLOTS) {
          sl = 0;
          ph ^= 1;
        }
      }
    }
  }

  __threadfence();
  __syncwarp();
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(p.ctl + WC_BAR, 1);
    if (old == G - 1) {
      atomicExch(p.ctl + WC_BAR, 0);
      __threadfence();
      atomicAdd(p.ctl + WC_GEN, 1);
    } else {
      const long long t0 = clock64();
      while (ld_acquire_gpu(p.ctl + WC_GEN) == gen) {
        if (clock64() - t0 > TN_TIMEOUT) {
          atomicOr(errp, 64);
          break;
        }
        __nanosleep(32);
      }
    }
    __threadfence();
  }
  __syncthreads();
  if (blockIdx.x == 0) {
    for (int i = tid; i < WG_JMAX * 16; i += WG_THREADS) p.ctl[WC_DONE + i] = 0;
    if (tid == 0) p.ctl[WC_XREADY] = 0;
  }

  if (tid < 512) {
    const float* ssr = p.ssb + (gen & 1) * WG_SSTRIDE;
    for (int tk = blockIdx.x; tk < (nids >> 3); tk += G) {
      float o[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) o[i] = 0.f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const unsigned q = s_pos[tk * 8 + s];
        if (q != 0xFFFFu) {
          const float f = __ldg(p.tw + tk * 8 + s) * rsqrtf(__ldcg(ssr + q) * (1.f / 4096.f) + 1e-8f);
          const float4* yp = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * 4096 + tid * 8);
          const float4 a = __ldcg(yp), b = __ldcg(yp + 1);
          o[0] += f * a.x;
          o[1] += f * a.y;
          o[2] += f * a.z;
          o[3] += f * a.w;
          o[4] += f * b.x;
          o[5] += f * b.y;
          o[6] += f * b.z;
          o[7] += f * b.w;
        }
      }
      uint4 pk;
      uint32_t* pw32 = reinterpret_cast<uint32_t*>(&pk);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 h2 = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
        pw32[i] = *reinterpret_cast<const uint32_t*>(&h2);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * 4096 + tid * 8) = pk;
    }
  }
}

static int g_wgs_grid = 0;
static float g_wgs_ginv = 0.f;

static void wgs_setup() {
  if (g_wgs_grid > 0) return;
  auto kern = wgs_kernel;
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WG_SMEM_ALLOC) == cudaSuccess,
              "wgs: shared memory attribute");
  int per_sm = 0, sms = 0, dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, WG_THREADS, (size_t)WG_SMEM_ALLOC);
  cudaFuncAttributes fa;
  cudaFuncGetAttributes(&fa, kern);
  printf("[launch] wgs threads=%d smem=%d per_sm=%d grid=%d regs=%d local=%zu maxthreads=%d\n", WG_THREADS,
         (int)WG_SMEM_ALLOC, per_sm, sms, fa.numRegs, fa.localSizeBytes, fa.maxThreadsPerBlock);
  TORCH_CHECK(per_sm >= 1 && sms >= 1 && sms <= WG_GMAX, "wgs: the kernel does not fit on an SM");
  g_wgs_grid = sms;
  g_wgs_ginv = 1.0f / (float)sms;
}

void wgs_init() { wgs_setup(); }

void moe_wgs(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wa, torch::Tensor wb, torch::Tensor gs13,
             torch::Tensor gs2, torch::Tensor normw, torch::Tensor xa, torch::Tensor xb, torch::Tensor ybuf,
             torch::Tensor fix, torch::Tensor ssb, torch::Tensor ctl, torch::Tensor out, int64_t local_start,
             int64_t local_count) {
  const int nm = (int)x.size(0);
  TORCH_CHECK(nm >= 1 && nm * 8 <= WG_MAXIDS && local_count == 32 && x.size(1) == KDIM, "wgs: bad shape");
  TORCH_CHECK(ids.numel() == nm * 8 && ybuf.size(0) >= nm * 8 && ctl.numel() >= 2048 && ssb.numel() >= 2 * WG_SSTRIDE &&
                  fix.numel() >= (int64_t)2 * WG_GMAX * WG_FIXSLOT && xa.numel() >= (int64_t)3072 * 8192 &&
                  xb.numel() >= (int64_t)3072 * 8192,
              "wgs: bad buffers");
  wgs_setup();
  GParams p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.tw = tw.data_ptr<float>();
  p.wa = reinterpret_cast<const uint8_t*>(wa.data_ptr());
  p.wb = reinterpret_cast<const uint8_t*>(wb.data_ptr());
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.normw = normw.data_ptr<float>();
  p.xa = reinterpret_cast<uint8_t*>(xa.data_ptr());
  p.xb = reinterpret_cast<uint8_t*>(xb.data_ptr());
  p.ybuf = ybuf.data_ptr<float>();
  p.ssb = ssb.data_ptr<float>();
  p.fix = fix.data_ptr<float>();
  p.ctl = ctl.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.nids = nm * 8;
  p.local_start = (int)local_start;
  p.ginv = g_wgs_ginv;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  wgs_kernel<<<dim3(g_wgs_grid), dim3(WG_THREADS), WG_SMEM_ALLOC, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "wgs: launch failed");
}
#endif
#endif

#ifdef OKC_W3
#ifndef OKC_WGS
#error "the w3 arms use the helpers of the OKC_WGS block"
#endif
#include <vector>
#ifndef OKC_W3RP
#define OKC_W3RP 24
#endif
#define W3_RP OKC_W3RP
#define W3_POOL 61440
#define W3_RC (((W3_POOL - 128 * W3_RP) / 512) / 8 * 8)
#define W3_JMAX 112
#define W3T_WC 0
#define W3T_JEXP 512
#define W3T_JROW 624
#define W3T_JN 736
#define W3T_JXR 848
#define W3T_PCA 960
#define W3T_PCB 1074
#define W3T_CSA 1188
#define W3T_CSB 1300
#define W3T_FA 1412
#define W3T_FB 1576
#define W3T_MISC 1740
#define W3T_LIST 1756
#define W3T_POS 2908
#define W3_TABINTS 4060
#define W3C_GEN 0
#define W3C_BAR 1
#define W3C_ERR 2
#define W3C_XREADY 3
#define W3C_DONE 64
#define W3C_FIXCNT 1856
#define W3_CTLN 4096

static_assert(W3_RP >= 24 && W3_RP % 8 == 0 && W3_RC >= 24 && W3_RC <= 256 && W3_RC % 8 == 0 &&
                  512 * W3_RC + 128 * W3_RP <= W3_POOL,
              "w3 register split does not fit the CTA's register allocation");

template <int NMAX, int RX>
struct W3L {
  static constexpr int THREADS = RX ? 640 : 576;
  static constexpr int XSLOT = NMAX * 4096;
  static constexpr int OFF_X = WG_SLOTS * WG_STAGE;
  static constexpr int OFF_BAR = OFF_X + WG_SLOTS * XSLOT;
  static constexpr int OFF_TAB = OFF_BAR + 128;
  static constexpr int SMEM = OFF_TAB + W3_TABINTS * 4;
  static constexpr int ALLOC = SMEM + 1024;
  static constexpr int JT = NMAX * 8;
  static constexpr int JSH = (NMAX == 8) ? 6 : 5;
};

static_assert(W3L<8, 0>::ALLOC <= 232448 && W3L<8, 1>::ALLOC <= 232448 && W3L<4, 0>::ALLOC <= 232448,
              "w3 kernel shared memory is over the 227 KB limit");
static_assert(W3L<8, 0>::OFF_X % 1024 == 0 && W3L<8, 0>::XSLOT % 1024 == 0 && W3L<4, 0>::XSLOT % 1024 == 0 &&
                  W3L<8, 0>::OFF_BAR % 16 == 0 && W3L<4, 0>::OFF_BAR % 16 == 0 && W3L<8, 0>::OFF_TAB % 16 == 0 &&
                  W3L<4, 0>::OFF_TAB % 16 == 0 && WG_STAGE % 128 == 0,
              "w3 kernel alignment");
static_assert(W3T_POS + WG_MAXIDS / 2 == W3_TABINTS && W3T_LIST + WG_MAXIDS / 2 == W3T_POS && W3T_MISC + 16 == W3T_LIST &&
                  W3T_FB + 164 == W3T_MISC && W3T_FA + 164 == W3T_FB && W3T_CSB + W3_JMAX == W3T_FA &&
                  W3T_CSA + W3_JMAX == W3T_CSB && W3T_PCB + W3_JMAX + 2 == W3T_CSA && W3T_PCA + W3_JMAX + 2 == W3T_PCB &&
                  W3T_JXR + W3_JMAX == W3T_PCA && W3T_JN + W3_JMAX == W3T_JXR && W3T_JROW + W3_JMAX == W3T_JN &&
                  W3T_JEXP + W3_JMAX == W3T_JROW && W3T_WC + 512 == W3T_JEXP,
              "w3 table layout");
static_assert(W3C_DONE + W3_JMAX * 16 <= W3C_FIXCNT && W3C_FIXCNT + 2 * WG_GMAX <= W3_CTLN, "w3 control words");

struct W3P {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t* wa;
  const uint8_t* wb;
  const float* gs13;
  const float* gs2;
  const float* normw;
  uint8_t* xa;
  uint8_t* xb;
  float* ybuf;
  float* ssb;
  float* fix;
  int* ctl;
  __nv_bfloat16* out;
  unsigned long long* probe;
  int nids;
  int local_start;
  float ginv;
};

__device__ __forceinline__ void w3_stamp(unsigned long long* probe, int k) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  probe[blockIdx.x * 16 + k] = t;
}

__device__ __forceinline__ void w3_stamp_max(unsigned long long* probe, int k) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  atomicMax(probe + blockIdx.x * 16 + k, t);
}

__device__ __forceinline__ void w3_keep4(const uint32_t (&a)[4]) {
  asm volatile("" :: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]));
}

template <int GB>
__device__ __forceinline__ void w3_gather(const W3P& p, const WCtx& cx, int J) {
  const int* tab = cx.tab;
  const uint16_t* s_list = reinterpret_cast<const uint16_t*>(tab + W3T_LIST);
  const int nrow = (J > 0) ? tab[W3T_JROW + J - 1] + tab[W3T_JN + J - 1] : 0;
  const uint8_t* xg = reinterpret_cast<const uint8_t*>(p.x);
  const int nblk = (int)gridDim.x;
  const int ntask = nrow * 64;
  const int first = (GB != 0) ? (int)blockIdx.x + nblk * cx.tid : (int)blockIdx.x * 512 + cx.tid;
  bool wrote = false;
#pragma unroll 1
  for (int T = first; T < ntask; T += nblk * 512) {
    wrote = true;
    const int q = T >> 6, r = T & 63, st = r >> 2, c = r & 3;
    int lo = 0, hi = J - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (tab[W3T_JROW + mid] <= q) lo = mid; else hi = mid - 1;
    }
    const int job = lo;
    const int n = q - tab[W3T_JROW + job];
    const int npad = ((tab[W3T_JN + job] + 7) >> 3) * 8;
    const uint4* src = reinterpret_cast<const uint4*>(xg + (size_t)(s_list[q] >> 3) * 8192 + st * 512 + c * 128);
    uint32_t sw[8][4];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const uint4 v = __ldg(src + u);
      sw[u][0] = v.x;
      sw[u][1] = v.y;
      sw[u][2] = v.z;
      sw[u][3] = v.w;
    }
    uint8_t* dst = p.xa + (size_t)tab[W3T_JXR + job] * 8192 + (size_t)st * (npad * 512) + (size_t)c * (npad * 128) + n * 128;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#pragma unroll
      for (int jh = 0; jh < 2; ++jh) {
        const int iw = 2 * (s & 1) + jh, u0 = s >> 1;
        const uint4 v = make_uint4(sw[u0][iw], sw[2 + u0][iw], sw[4 + u0][iw], sw[6 + u0][iw]);
        *reinterpret_cast<uint4*>(dst + (((2 * s + jh) ^ (n & 7)) << 4)) = v;
      }
    }
  }
  if (GB == 0 || wrote) {
    __threadfence();
    wgs_fence_async();
  }
  wgs_bar_cons();
  if (cx.tid == 0) red_release_gpu(p.ctl + W3C_XREADY, 1);
}

template <int NTT>
__device__ __forceinline__ void w3_epi_a(const float (&acc)[4 * NTT], const W3P& p, const WCtx& cx, int job, int unit) {
  const int e = cx.tab[W3T_JEXP + job];
  const int jn = cx.tab[W3T_JN + job];
  const float gsc = __ldg(p.gs13 + e) * 128.f;
  uint8_t* xb = p.xb + (size_t)cx.tab[W3T_JXR + job] * 8192 + (size_t)(unit >> 1) * (NTT * 8 * 512);
  const int kk = ((unit & 1) << 7) + cx.wg * 32 + cx.w * 8 + cx.g;
  const int fc = kk >> 6, ft = (kk >> 4) & 3, fs = (kk >> 2) & 3, fj = kk & 3;
  const int fu = 2 * fs + (fj >> 1);
  uint8_t* xblk = xb + fc * (NTT * 1024) + 4 * ft + 2 * (fj & 1);
#pragma unroll
  for (int j = 0; j < NTT; ++j) {
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int r = 2 * cx.t + v;
      const int n = 8 * j + r;
      if (n < jn) {
        const float gt = acc[4 * j + v] * gsc, up = acc[4 * j + 2 + v] * gsc;
        const float h = gt * up * __fdividef(1.f, 1.f + __expf(fminf(-gt, 80.f)));
        *reinterpret_cast<__nv_bfloat16*>(xblk + n * 128 + ((fu ^ r) << 4)) = __float2bfloat16_rn(h);
      }
    }
  }
  __threadfence();
  wgs_fence_async();
  wgs_bar_wg(cx.wg);
  if ((cx.tid & 127) == 0) red_release_gpu(p.ctl + W3C_DONE + job * 16 + (unit >> 1), 1);
}

template <int NTT>
__device__ __forceinline__ void w3_epi_b(const float (&acc)[4 * NTT], const W3P& p, const WCtx& cx, int job, int unit) {
  const int e = cx.tab[W3T_JEXP + job];
  const int jn = cx.tab[W3T_JN + job], jrow = cx.tab[W3T_JROW + job];
  const float gsc = __ldg(p.gs2 + e) * 128.f;
  const int row0 = unit * 256 + cx.wg * 64 + cx.w * 16 + cx.g;
  const float nw0 = __ldg(p.normw + row0) * gsc, nw1 = __ldg(p.normw + row0 + 8) * gsc;
  float* ssc = p.ssb + (cx.gen & 1) * WG_SSTRIDE;
#pragma unroll
  for (int j = 0; j < NTT; ++j) {
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int n = 8 * j + 2 * cx.t + v;
      const float y0 = acc[4 * j + v] * nw0, y1 = acc[4 * j + 2 + v] * nw1;
      float sq = y0 * y0 + y1 * y1;
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (n < jn) {
        float* yr = p.ybuf + (size_t)(jrow + n) * 4096;
        yr[row0] = y0;
        yr[row0 + 8] = y1;
        if (cx.g == 0) atomicAdd(ssc + jrow + n, sq);
      }
    }
  }
}

template <int NTT, int GS1, int MODE>
__device__ __forceinline__ void w3_math(float (&acc)[4 * NTT], uint32_t (&af)[2][2][4], const uint4 (&cw)[4], uint2 scv,
                                        uint64_t xdesc, bool first, uint32_t rel_addr, bool do_rel, int lane) {
  if constexpr (MODE == 2) {
    if (do_rel && lane == 0) mbar_arrive(rel_addr);
    __syncwarp();
  } else if constexpr (GS1 == 0) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t sw = (c < 2) ? scv.x : scv.y;
      const uint32_t sp = scale_pair(sw, (uint32_t)((c & 1) * 2));
      const uint32_t sg = prmt(sp, sp, 0x1010u), sg8 = prmt(sp, sp, 0x3232u);
#pragma unroll
      for (int gp = 0; gp < 2; ++gp) {
        dequant(gp == 0 ? cw[c].x : cw[c].z, sg, sg8, af[gp][0]);
        dequant(gp == 0 ? cw[c].y : cw[c].w, sg, sg8, af[gp][1]);
        wgs_fence();
        wgs_mma<NTT>(acc, af[gp][0], xdesc + (uint64_t)(c * NTT * 64 + 4 * gp), (first && c == 0 && gp == 0) ? 0 : 1);
        wgs_mma<NTT>(acc, af[gp][1], xdesc + (uint64_t)(c * NTT * 64 + 4 * gp + 2), 1);
        wgs_commit();
        wgs_wait<1>();
        if (c == 0 && gp == 0) {
          if (do_rel && lane == 0) mbar_arrive(rel_addr);
          __syncwarp();
        }
        wgs_keep(af[gp ^ 1]);
      }
    }
  } else {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t sw = (c < 2) ? scv.x : scv.y;
      const uint32_t sp = scale_pair(sw, (uint32_t)((c & 1) * 2));
      const uint32_t sg = prmt(sp, sp, 0x1010u), sg8 = prmt(sp, sp, 0x3232u);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t q = (s == 0) ? cw[c].x : (s == 1) ? cw[c].y : (s == 2) ? cw[c].z : cw[c].w;
        dequant(q, sg, sg8, af[0][s & 1]);
        wgs_fence();
        wgs_mma<NTT>(acc, af[0][s & 1], xdesc + (uint64_t)(c * NTT * 64 + 2 * s), (first && c == 0 && s == 0) ? 0 : 1);
        wgs_commit();
        wgs_wait<1>();
        if (c == 0 && s == 0) {
          if (do_rel && lane == 0) mbar_arrive(rel_addr);
          __syncwarp();
        }
        w3_keep4(af[0][(s & 1) ^ 1]);
      }
    }
  }
}

template <int NTT, int NMAX, int GS1, int MODE>
__device__ __forceinline__ void w3_run_share(const W3P& p, const WCtx& cx, WRing& rg, uint32_t (&af)[2][2][4], int isB,
                                             int job, int unit, int nst, int fslot, int pf) {
  float acc[4 * NTT];
#pragma unroll
  for (int i = 0; i < 4 * NTT; ++i) acc[i] = 0.f;
#pragma unroll 1
  for (int k = 0; k < nst; ++k) {
    tn_wait(cx.full_w + (uint32_t)rg.sw * 8u, (uint32_t)rg.pw, cx.dead, cx.errp, 1);
    if constexpr (MODE == 1) {
      if (k == 0 && (pf & 8) != 0 && cx.tid == 0) w3_stamp(p.probe, 3);
    }
    __syncwarp();
    const uint8_t* wst = cx.smem + rg.sw * WG_STAGE + cx.wg * 9216;
    uint4 cw[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) cw[c] = *reinterpret_cast<const uint4*>(wst + (c * 4 + cx.w) * 512 + cx.lane * 16);
    const uint2 scv = *reinterpret_cast<const uint2*>(wst + 8192 + cx.w * 256 + cx.lane * 8);
    __syncwarp();
    if (cx.lane == 0) mbar_arrive(cx.empty_w + (uint32_t)rg.sw * 8u);
    if (++rg.sw == WG_SLOTS) {
      rg.sw = 0;
      rg.pw ^= 1;
    }
    tn_wait(cx.full_x + (uint32_t)rg.sx * 8u, (uint32_t)rg.px, cx.dead, cx.errp, 4);
    if constexpr (MODE == 1) {
      if (k == 0 && (pf & 4) != 0 && cx.tid == 0) w3_stamp(p.probe, 5);
    }
    __syncwarp();
    w3_math<NTT, GS1, MODE>(acc, af, cw, scv, wgs_desc(cx.xring + (uint32_t)rg.sx * (uint32_t)(NMAX * 4096)), k == 0,
                            cx.empty_x + (uint32_t)(rg.pend < 0 ? 0 : rg.pend) * 8u, rg.pend >= 0, cx.lane);
    rg.pend = rg.sx;
    if (++rg.sx == WG_SLOTS) {
      rg.sx = 0;
      rg.px ^= 1;
    }
  }
  wgs_wait<0>();
  __syncwarp();
  if (cx.lane == 0 && rg.pend >= 0) mbar_arrive(cx.empty_x + (uint32_t)rg.pend * 8u);
  __syncwarp();
  rg.pend = -1;
#pragma unroll
  for (int i = 0; i < 4 * NTT; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
  wgs_keep(af[0]);
  if constexpr (GS1 == 0) wgs_keep(af[1]);
  if constexpr (MODE == 1) {
    if ((cx.tid & 127) == 0) {
      if ((pf & 1) != 0) w3_stamp_max(p.probe, 4);
      if ((pf & 2) != 0) w3_stamp_max(p.probe, 6);
    }
  }

  bool epi = (nst == 16);
  if (!epi) {
    float* slot = p.fix + (size_t)fslot * WG_FIXSLOT;
    wgs_post<NTT>(acc, slot, cx.tid);
    __threadfence();
    wgs_bar_cons();
    if (cx.tid == 0) {
      const int old = atomicAdd(p.ctl + W3C_FIXCNT + fslot, nst);
      __threadfence();
      cx.tab[W3T_MISC + 3] = (old + nst == 16) ? 1 : 0;
    }
    wgs_bar_cons();
    epi = *reinterpret_cast<volatile int*>(cx.tab + W3T_MISC + 3) != 0;
    if (epi) {
      __threadfence();
      wgs_take<NTT>(acc, slot, cx.tid);
      if (cx.tid == 0) atomicExch(p.ctl + W3C_FIXCNT + fslot, 0);
    }
  }
  if (epi) {
    if (isB) w3_epi_b<NTT>(acc, p, cx, job, unit);
    else w3_epi_a<NTT>(acc, p, cx, job, unit);
  }
  if (nst != 16) wgs_bar_cons();
  if constexpr (MODE == 1) {
    if ((cx.tid & 127) == 0) w3_stamp_max(p.probe, 7);
  }
}

template <int NMAX, int RX, int GS1, int GB, int MODE>
__global__ void __launch_bounds__((RX ? 640 : 576), 1) w3_kernel(W3P p) {
  using L = W3L<NMAX, RX>;
  extern __shared__ __align__(1024) uint8_t w3sm[];
  uint8_t* smem = w3sm + ((1024u - (smem_addr(w3sm) & 1023u)) & 1023u);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::OFF_BAR);
  uint64_t* full_w = bars;
  uint64_t* empty_w = bars + 3;
  uint64_t* full_x = bars + 6;
  uint64_t* empty_x = bars + 9;
  int* tab = reinterpret_cast<int*>(smem + L::OFF_TAB);
  int* s_wc = tab + W3T_WC;
  int* s_jexp = tab + W3T_JEXP;
  int* s_jrow = tab + W3T_JROW;
  int* s_jn = tab + W3T_JN;
  int* s_jxr = tab + W3T_JXR;
  int* s_pca = tab + W3T_PCA;
  int* s_pcb = tab + W3T_PCB;
  int* s_csa = tab + W3T_CSA;
  int* s_csb = tab + W3T_CSB;
  int* s_fa = tab + W3T_FA;
  int* s_fb = tab + W3T_FB;
  uint16_t* s_list = reinterpret_cast<uint16_t*>(tab + W3T_LIST);
  uint16_t* s_pos = reinterpret_cast<uint16_t*>(tab + W3T_POS);
  volatile int* s_dead = tab + W3T_MISC + 1;
  int* errp = p.ctl + W3C_ERR;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nids = p.nids;
  const int G = (int)gridDim.x;
  if constexpr (MODE == 1) {
    if (tid == 0) w3_stamp(p.probe, 0);
  }
  const int gen = *reinterpret_cast<volatile const int*>(p.ctl + W3C_GEN);

  if (tid == 0) {
    for (int s = 0; s < WG_SLOTS; ++s) {
      mbar_init(smem_addr(full_w + s), 1);
      mbar_init(smem_addr(empty_w + s), 16);
      mbar_init(smem_addr(full_x + s), 1);
      mbar_init(smem_addr(empty_x + s), 16);
    }
    *s_dead = 0;
    tab[W3T_MISC + 3] = 0;
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  if (blockIdx.x == 0) {
    float* other = p.ssb + ((gen + 1) & 1) * WG_SSTRIDE;
    for (int i = tid; i < WG_SSTRIDE; i += L::THREADS) other[i] = 0.f;
  }

  const int rr = (nids + 511) >> 9;
  const int cw = rr * 32;
  int ev[5], rk[5];
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    ev[j] = -1;
    rk[j] = 0;
  }
  if (warp < 16) {
    int idv[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) idv[j] = __ldg(p.ids + min(warp * cw + j * 32 + lane, nids - 1));
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const unsigned l = (unsigned)(idv[j] - p.local_start);
      ev[j] = (j < rr && warp * cw + j * 32 + lane < nids && l < 32u) ? (int)l : -1;
    }
    s_wc[warp * 32 + lane] = 0;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      if (j < rr) {
        const unsigned peers = __match_any_sync(0xffffffffu, ev[j]);
        const int rank = __popc(peers & ((1u << lane) - 1u));
        const int before = s_wc[warp * 32 + (ev[j] & 31)];
        rk[j] = before + rank;
        __syncwarp();
        if (ev[j] >= 0 && rank == 0) s_wc[warp * 32 + ev[j]] = before + __popc(peers);
        __syncwarp();
      }
    }
  }
  __syncthreads();
  if (warp < 16) {
    int tot = 0, pw = 0;
#pragma unroll
    for (int w = 0; w < 16; ++w) {
      const int v = s_wc[w * 32 + lane];
      tot += v;
      if (w < warp) pw += v;
    }
    const int nj = (tot + L::JT - 1) >> L::JSH;
    int icnt = tot, jcnt = nj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, icnt, d);
      const int b = __shfl_up_sync(0xffffffffu, jcnt, d);
      if (lane >= d) {
        icnt += a;
        jcnt += b;
      }
    }
    const int off = icnt - tot;
    const int joff = jcnt - nj;
    if (warp == 0) {
      for (int jj = 0; jj < nj; ++jj) {
        s_jexp[joff + jj] = lane;
        s_jrow[joff + jj] = off + jj * L::JT;
        s_jn[joff + jj] = min(L::JT, tot - jj * L::JT);
      }
      __syncwarp();
      const int nJ = __shfl_sync(0xffffffffu, jcnt, 31);
      int carry_a = 0, carry_b = 0, carry_x = 0;
      for (int r0 = 0; r0 < nJ; r0 += 32) {
        const int k = r0 + lane;
        int ca = 0, cb = 0, npad = 0;
        if (k < nJ) {
          const int ntt = (s_jn[k] + 7) >> 3;
          ca = WGS_COST_A0 + WGS_COST_A1 * ntt;
          cb = WGS_COST_B0 + WGS_COST_B1 * ntt;
          npad = ntt * 8;
        }
        const int va = ca * 512, vb = cb * 256;
        int ia = va, ib = vb, ix = npad;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int a = __shfl_up_sync(0xffffffffu, ia, d);
          const int b = __shfl_up_sync(0xffffffffu, ib, d);
          const int c = __shfl_up_sync(0xffffffffu, ix, d);
          if (lane >= d) {
            ia += a;
            ib += b;
            ix += c;
          }
        }
        if (k < nJ) {
          s_pca[k] = carry_a + ia - va;
          s_pcb[k] = carry_b + ib - vb;
          s_csa[k] = ca;
          s_csb[k] = cb;
          s_jxr[k] = carry_x + ix - npad;
        }
        carry_a += __shfl_sync(0xffffffffu, ia, 31);
        carry_b += __shfl_sync(0xffffffffu, ib, 31);
        carry_x += __shfl_sync(0xffffffffu, ix, 31);
      }
      if (lane == 0) {
        s_pca[nJ] = carry_a;
        s_pcb[nJ] = carry_b;
        tab[W3T_MISC] = nJ;
      }
    }
    __syncwarp();
    const int start = off + pw;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      if (j < rr) {
        const int b = __shfl_sync(0xffffffffu, start, ev[j] & 31);
        const int id = warp * cw + j * 32 + lane;
        if (ev[j] >= 0) {
          s_list[b + rk[j]] = (uint16_t)id;
          s_pos[id] = (uint16_t)(b + rk[j]);
        } else if (id < nids) {
          s_pos[id] = (uint16_t)0xFFFF;
        }
      }
    }
  }
  __syncthreads();
  const int J = tab[W3T_MISC];
  if (tid <= G) {
    s_fa[tid] = wgs_bound(s_pca, s_csa, J, 512, tid, G, p.ginv);
    s_fb[tid] = wgs_bound(s_pcb, s_csb, J, 256, tid, G, p.ginv);
  }
  __syncthreads();
  const int a0 = s_fa[blockIdx.x], a1 = s_fa[blockIdx.x + 1];
  const int b0 = s_fb[blockIdx.x], b1 = s_fb[blockIdx.x + 1];
  const int na = a1 - a0, ntot = na + (b1 - b0);
  if constexpr (MODE == 1) {
    if (tid == 0) w3_stamp(p.probe, 1);
  }

  if (warp < 16) {
    if constexpr (RX != 0) {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(W3_RC));
    }
    WCtx cx;
    cx.smem = smem;
    cx.tab = tab;
    cx.full_w = smem_addr(full_w);
    cx.empty_w = smem_addr(empty_w);
    cx.full_x = smem_addr(full_x);
    cx.empty_x = smem_addr(empty_x);
    cx.xring = smem_addr(smem + L::OFF_X);
    cx.dead = s_dead;
    cx.errp = errp;
    cx.tid = tid;
    cx.wg = tid >> 7;
    cx.w = warp & 3;
    cx.lane = lane;
    cx.g = lane >> 2;
    cx.t = lane & 3;
    cx.gen = gen;
    w3_gather<GB>(p, cx, J);
    if constexpr (MODE == 1) {
      if (tid == 0) w3_stamp(p.probe, 2);
    }
    uint32_t af[2][2][4];
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) af[b][s][i] = 0u;
    WRing rg;
    rg.sw = 0;
    rg.pw = 0;
    rg.sx = 0;
    rg.px = 0;
    rg.pend = -1;
#pragma unroll 1
    for (int isB = 0; isB < 2; ++isB) {
      const int* ftab = isB ? s_fb : s_fa;
      const int gend = isB ? b1 : a1;
      const int shift = isB ? 8 : 9;
      int g = isB ? b0 : a0;
#pragma unroll 1
      while (g < gend) {
        const int job = g >> shift;
        const int sidx = g & ((1 << shift) - 1);
        const int unit = sidx >> 4, st0 = sidx & 15;
        const int nst = min(16 - st0, gend - g);
        const int fslot = (nst == 16) ? 0 : wgs_owner(ftab, G, g - st0) + isB * G;
        int pf = 0;
        if constexpr (MODE == 1) {
          if (!isB ? (g == a0) : (na == 0 && g == b0)) pf |= 8;
          if (isB && g == b0) pf |= 4;
          if (g + nst == gend) pf |= isB ? 2 : 1;
        }
        switch ((s_jn[job] + 7) >> 3) {
          case 1: w3_run_share<1, NMAX, GS1, MODE>(p, cx, rg, af, isB, job, unit, nst, fslot, pf); break;
          case 2: w3_run_share<2, NMAX, GS1, MODE>(p, cx, rg, af, isB, job, unit, nst, fslot, pf); break;
          case 3: w3_run_share<3, NMAX, GS1, MODE>(p, cx, rg, af, isB, job, unit, nst, fslot, pf); break;
          case 4: w3_run_share<4, NMAX, GS1, MODE>(p, cx, rg, af, isB, job, unit, nst, fslot, pf); break;
          case 5:
            if constexpr (NMAX >= 5) w3_run_share<5, NMAX, GS1, MODE>(p, cx, rg, af, isB, job, unit, nst, fslot, pf);
            break;
          case 6:
            if constexpr (NMAX >= 6) w3_run_share<6, NMAX, GS1, MODE>(p, cx, rg, af, isB, job, unit, nst, fslot, pf);
            break;
          case 7:
            if constexpr (NMAX >= 7) w3_run_share<7, NMAX, GS1, MODE>(p, cx, rg, af, isB, job, unit, nst, fslot, pf);
            break;
          default:
            if constexpr (NMAX >= 8) w3_run_share<8, NMAX, GS1, MODE>(p, cx, rg, af, isB, job, unit, nst, fslot, pf);
            break;
        }
        g += nst;
      }
    }

    __threadfence();
    __syncwarp();
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const int old = atomicAdd(p.ctl + W3C_BAR, 1);
      if (old == G - 1) {
        atomicExch(p.ctl + W3C_BAR, 0);
        __threadfence();
        atomicAdd(p.ctl + W3C_GEN, 1);
      } else {
        const long long t0 = clock64();
        while (ld_acquire_gpu(p.ctl + W3C_GEN) == gen) {
          if (clock64() - t0 > TN_TIMEOUT) {
            atomicOr(errp, 64);
            break;
          }
          __nanosleep(32);
        }
      }
      __threadfence();
    }
    __syncthreads();
    if constexpr (MODE == 1) {
      if (tid == 0) w3_stamp(p.probe, 8);
    }
    if (blockIdx.x == 0) {
      for (int i = tid; i < W3_JMAX * 16; i += 512) p.ctl[W3C_DONE + i] = 0;
      if (tid == 0) p.ctl[W3C_XREADY] = 0;
    }

    const float* ssr = p.ssb + (gen & 1) * WG_SSTRIDE;
    for (int tk = blockIdx.x; tk < (nids >> 3); tk += G) {
      float o[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) o[i] = 0.f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const unsigned q = s_pos[tk * 8 + s];
        if (q != 0xFFFFu) {
          const float f = __ldg(p.tw + tk * 8 + s) * rsqrtf(__ldcg(ssr + q) * (1.f / 4096.f) + 1e-8f);
          const float4* yp = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * 4096 + tid * 8);
          const float4 a = __ldcg(yp), b = __ldcg(yp + 1);
          o[0] += f * a.x;
          o[1] += f * a.y;
          o[2] += f * a.z;
          o[3] += f * a.w;
          o[4] += f * b.x;
          o[5] += f * b.y;
          o[6] += f * b.z;
          o[7] += f * b.w;
        }
      }
      uint4 pk;
      uint32_t* pw32 = reinterpret_cast<uint32_t*>(&pk);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 h2 = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
        pw32[i] = *reinterpret_cast<const uint32_t*>(&h2);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * 4096 + tid * 8) = pk;
    }
    if constexpr (MODE == 1) {
      if (tid == 0) w3_stamp(p.probe, 9);
    }
  } else {
    if constexpr (RX != 0) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(W3_RP));
    }
    if (warp == 16) {
      if (lane == 0) {
        const uint64_t pol = evict_first_policy();
        const uint32_t ring = smem_addr(smem);
        int sl = 0, ph = 0;
#pragma unroll 1
        for (int t = 0; t < ntot; ++t) {
          const int isB = t >= na;
          const int g = isB ? b0 + (t - na) : a0 + t;
          const int job = isB ? (g >> 8) : (g >> 9);
          const int sidx = g & (isB ? 255 : 511);
          const int e = s_jexp[job];
          const uint8_t* src = isB ? p.wb + (size_t)(e * 256 + sidx) * WG_STAGE : p.wa + (size_t)(e * 512 + sidx) * WG_STAGE;
          if (t >= WG_SLOTS) tn_wait(smem_addr(empty_w + sl), (uint32_t)(ph ^ 1), s_dead, errp, 2);
          const uint32_t bar = smem_addr(full_w + sl);
          if constexpr (MODE == 3) {
            mbar_arrive(bar);
          } else {
            mbar_expect(bar, WG_STAGE);
            bulk_copy_hint(ring + (uint32_t)sl * WG_STAGE, src, WG_STAGE, bar, pol);
          }
          if (++sl == WG_SLOTS) {
            sl = 0;
            ph ^= 1;
          }
        }
      }
    } else if (warp == 17) {
      if (lane == 0) {
        const uint32_t xr = smem_addr(smem + L::OFF_X);
        int sl = 0, ph = 0;
        bool a_ok = false;
#pragma unroll 1
        for (int t = 0; t < ntot; ++t) {
          const int isB = t >= na;
          const int g = isB ? b0 + (t - na) : a0 + t;
          const int job = isB ? (g >> 8) : (g >> 9);
          const int st = g & 15;
          const uint32_t bytes = (uint32_t)(((s_jn[job] + 7) >> 3) * 8 * 512);
          if (t >= WG_SLOTS) tn_wait(smem_addr(empty_x + sl), (uint32_t)(ph ^ 1), s_dead, errp, 8);
          if (isB) {
            tn_spin(p.ctl + W3C_DONE + job * 16 + st, 8, s_dead, errp, 32);
          } else if (!a_ok) {
            tn_spin(p.ctl + W3C_XREADY, G, s_dead, errp, 16);
            a_ok = true;
          }
          wgs_fence_async();
          const uint8_t* src = (isB ? p.xb : p.xa) + (size_t)s_jxr[job] * 8192 + (size_t)st * bytes;
          const uint32_t bar = smem_addr(full_x + sl);
          mbar_expect(bar, bytes);
          bulk_copy(xr + (uint32_t)sl * L::XSLOT, src, bytes, bar);
          if (++sl == WG_SLOTS) {
            sl = 0;
            ph ^= 1;
          }
        }
      }
    }
    __syncwarp();
    __syncthreads();
    __syncthreads();
  }
}

#define W3_ARMS(X) X(6, 8, 0, 0, 1, 0)

static int g_w3_grid = 0;
static float g_w3_ginv = 0.f;

template <int NMAX, int RX, int GS1, int GB, int MODE>
static std::vector<int64_t> w3_setup(int arm) {
  using L = W3L<NMAX, RX>;
  auto kern = w3_kernel<NMAX, RX, GS1, GB, MODE>;
  static bool done = false;
  static std::vector<int64_t> info;
  if (done) return info;
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::ALLOC) == cudaSuccess,
              "w3: shared memory attribute");
  int per_sm = 0, sms = 0, dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, L::THREADS, (size_t)L::ALLOC);
  cudaFuncAttributes fa;
  cudaFuncGetAttributes(&fa, kern);
  printf("[launch] w3 arm=%d n%d rx%d gs%d gb%d m%d smem=%d per_sm=%d regs=%d local=%zu\n", arm, NMAX, RX, GS1, GB, MODE,
         (int)L::ALLOC, per_sm, fa.numRegs, fa.localSizeBytes);
  fflush(stdout);
  TORCH_CHECK(per_sm >= 1 && sms >= 1 && sms <= WG_GMAX, "w3: the kernel does not fit on an SM");
  TORCH_CHECK(RX == 0 || (long long)fa.numRegs * L::THREADS >= 512LL * W3_RC + 128LL * W3_RP,
              "w3: the launch register count is below the setmaxnreg split");
  g_w3_grid = sms;
  g_w3_ginv = 1.0f / (float)sms;
  info = {(int64_t)per_sm, (int64_t)fa.numRegs, (int64_t)fa.localSizeBytes, (int64_t)L::ALLOC};
  done = true;
  return info;
}

template <int NMAX, int RX, int GS1, int GB, int MODE>
static void w3_launch(W3P p, int arm) {
  w3_setup<NMAX, RX, GS1, GB, MODE>(arm);
  p.ginv = g_w3_ginv;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int nthr = W3L<NMAX, RX>::THREADS;
  const size_t nsmem = (size_t)W3L<NMAX, RX>::ALLOC;
  w3_kernel<NMAX, RX, GS1, GB, MODE><<<dim3(g_w3_grid), dim3(nthr), nsmem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "w3: launch failed");
}

#define W3_CASE_INIT(id, a, b, c, d, e) \
  case id:                              \
    return w3_setup<a, b, c, d, e>(id);
#define W3_CASE_RUN(id, a, b, c, d, e) \
  case id:                             \
    w3_launch<a, b, c, d, e>(p, id);   \
    return;

std::vector<int64_t> w3_init(int64_t arm) {
  switch ((int)arm) {
    W3_ARMS(W3_CASE_INIT)
    default: break;
  }
  TORCH_CHECK(false, "w3: bad arm");
  return std::vector<int64_t>();
}

void w3_run(int64_t arm, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wa, torch::Tensor wb,
            torch::Tensor gs13, torch::Tensor gs2, torch::Tensor normw, torch::Tensor xa, torch::Tensor xb,
            torch::Tensor ybuf, torch::Tensor fix, torch::Tensor ssb, torch::Tensor ctl, torch::Tensor probe,
            torch::Tensor out, int64_t local_start, int64_t local_count) {
  const int nm = (int)x.size(0);
  TORCH_CHECK(nm >= 1 && nm * 8 <= WG_MAXIDS && local_count == 32 && x.size(1) == KDIM, "w3: bad shape");
  TORCH_CHECK(ids.numel() == nm * 8 && ybuf.size(0) >= nm * 8 && ctl.numel() >= W3_CTLN && ssb.numel() >= 2 * WG_SSTRIDE &&
                  fix.numel() >= (int64_t)2 * WG_GMAX * WG_FIXSLOT && xa.numel() >= (int64_t)3072 * 8192 &&
                  xb.numel() >= (int64_t)3072 * 8192 && probe.numel() >= WG_GMAX * 16,
              "w3: bad buffers");
  W3P p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.tw = tw.data_ptr<float>();
  p.wa = reinterpret_cast<const uint8_t*>(wa.data_ptr());
  p.wb = reinterpret_cast<const uint8_t*>(wb.data_ptr());
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.normw = normw.data_ptr<float>();
  p.xa = reinterpret_cast<uint8_t*>(xa.data_ptr());
  p.xb = reinterpret_cast<uint8_t*>(xb.data_ptr());
  p.ybuf = ybuf.data_ptr<float>();
  p.ssb = ssb.data_ptr<float>();
  p.fix = fix.data_ptr<float>();
  p.ctl = ctl.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.probe = reinterpret_cast<unsigned long long*>(probe.data_ptr());
  p.nids = nm * 8;
  p.local_start = (int)local_start;
  p.ginv = 0.f;
  switch ((int)arm) {
    W3_ARMS(W3_CASE_RUN)
    default: break;
  }
  TORCH_CHECK(false, "w3: bad arm");
}
#endif

"""

CPP_SRC = """
void set_pdl(bool on);
void moe_run(int64_t vid, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor s13,
             torch::Tensor gs13, torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor normw,
             torch::Tensor inter, torch::Tensor z, torch::Tensor ss, torch::Tensor out, int64_t local_start,
             int64_t local_count);
void tiny_init();
void moe_tiny(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wa, torch::Tensor wb,
              torch::Tensor gs13, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
              torch::Tensor ssb, torch::Tensor ctl, torch::Tensor out, int64_t local_start, int64_t local_count);
void wgs_init();
void moe_wgs(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wa, torch::Tensor wb, torch::Tensor gs13,
             torch::Tensor gs2, torch::Tensor normw, torch::Tensor xa, torch::Tensor xb, torch::Tensor ybuf,
             torch::Tensor fix, torch::Tensor ssb, torch::Tensor ctl, torch::Tensor out, int64_t local_start,
             int64_t local_count);
"""

CPP_SRC3 = """
std::vector<int64_t> w3_init(int64_t arm);
void w3_run(int64_t arm, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wa, torch::Tensor wb,
            torch::Tensor gs13, torch::Tensor gs2, torch::Tensor normw, torch::Tensor xa, torch::Tensor xb,
            torch::Tensor ybuf, torch::Tensor fix, torch::Tensor ssb, torch::Tensor ctl, torch::Tensor probe,
            torch::Tensor out, int64_t local_start, int64_t local_count);
"""

_ext = None
_WGS_BUILT = False

def _load3(name, defines, verbose):
    from torch.utils.cpp_extension import load_inline
    import tempfile
    bdir = tempfile.mkdtemp(prefix="okc_moe_build_")
    return load_inline(
        build_directory=bdir,
        name=name, cpp_sources=CPP_SRC3, cuda_sources=CUDA_SRC,
        functions=["w3_init", "w3_run"], extra_cuda_cflags=_BASE_FLAGS + defines, verbose=verbose)

def _build_w3():

    defs = ["-DOKC_WGS=1", "-DOKC_W3=1", "-DOKC_W3ONLY=1", f"-DOKC_W3RP={W3_RP}"]
    try:
        return _load3("okc_moe_w4a16_w3a", defs, BUILD_VERBOSE)
    except Exception as exc:
        print(f"[w3] build failed ({type(exc).__name__}): {str(exc)[-400:]}", flush=True)
        return None

def _load(name, flags, funcs, verbose):
    from torch.utils.cpp_extension import load_inline
    import tempfile
    bdir = tempfile.mkdtemp(prefix="okc_moe_build_")
    _build.dir = bdir
    return load_inline(
        build_directory=bdir,
        name=name, cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
        functions=funcs, extra_cuda_cflags=flags, verbose=verbose)

def _build():

    global _ext, _WGS_BUILT
    if _ext is not None:
        return _ext
    flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-Xptxas", "-warn-spills"]
    funcs = ["moe_run", "set_pdl", "tiny_init", "moe_tiny"]
    verbose = BUILD_VERBOSE
    if WGS is not False:
        try:
            _ext = _load("okc_moe_w4a16_wgs1", flags + ["-DOKC_WGS=1"], funcs + ["wgs_init", "moe_wgs"], verbose)
            _WGS_BUILT = True
            return _ext
        except Exception as exc:
            _ext = None
            _WGS_BUILT = False
            verbose = False
            print(f"[wgs] build with the large-load engine failed ({type(exc).__name__}): the engine is off and the "
                  f"module is built without it. The nvcc or ptxas error is in the build output above. "
                  f"{str(exc)[-1200:]}", flush=True)
    _ext = _load("okc_moe_w4a16_base1", flags, funcs, verbose)
    return _ext

_T3_GROUP_ARMS = {
    "x": (("all", (1, 4, 2, 8, 1, 1, 1)),),

    "h": (("all+h2", (1, 4, 2, 8, 1, 1, 1, 2, 4)), ("all+h2+p6", (1, 4, 2, 8, 1, 1, 1, 2, 6))),
}
_T3_ARMS = {name: (grp, i) for grp, arms in _T3_GROUP_ARMS.items() for i, (name, _) in enumerate(arms)}
_T3_NAMES = ("all",)
_T3_DQ7 = ("all", "all+h2", "all+h2+p6")
_T3_BUILD_ORDER = ("x",)

_T3_PRELUDE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string>

#define KDIM 4096
#define TN_UNIT 36864
#define TN_CTL_GEN 0
#define TN_CTL_BAR 1
#define TN_CTL_ERR 2
#define TN_CTL_DONE 64
#define TN_TIMEOUT 1000000000LL

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
  return r;
}

__device__ __forceinline__ uint32_t scale_pair(uint32_t word, uint32_t bytepos) {
  uint32_t sel = bytepos | (4u << 4) | ((bytepos + 1u) << 8) | (4u << 12);
  uint32_t v = prmt(word, 0u, sel) << 4;
  v = bmul2(v, 0x7F007F00u);
  return bmul2(v, 0x77807780u);
}

__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t a[4]) {
  const uint32_t M = 0x81C081C0u;
  uint32_t r0 = q & M;
  uint32_t r1 = __funnelshift_r(q, q, 4) & M;
  uint32_t r2 = (q << 6) & M;
  uint32_t r3 = (__funnelshift_r(q, q, 6) & 0x81808180u) | (__funnelshift_l(q, q, 2) & 0x00400040u);
  a[0] = bmul2(r0, sg);
  a[1] = bmul2(r1, sg8);
  a[2] = bmul2(r2, sg);
  a[3] = bmul2(r3, sg8);
}

__device__ __forceinline__ void mma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}

__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ void bulk_copy_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}

__device__ __forceinline__ int ld_acquire_gpu(const int* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void red_release_gpu(int* ptr, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned atom_add_acqrel_gpu(unsigned* ptr, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(v) : "memory");
  return old;
}

__device__ __forceinline__ uint32_t tn_try(uint32_t bar, uint32_t parity) {
  uint32_t done;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  return done;
}

__device__ __forceinline__ void tn_wait(uint32_t bar, uint32_t parity, volatile int* dead, int* errp, int bit) {
  if (tn_try(bar, parity)) return;
  const long long t0 = clock64();
  while (!tn_try(bar, parity)) {
    if (*dead) return;
    if (clock64() - t0 > TN_TIMEOUT) {
      *dead = 1;
      atomicOr(errp, bit);
      return;
    }
  }
}

__device__ __forceinline__ void tn_spin(const int* addr, int target, volatile int* dead, int* errp, int bit) {
  if (ld_acquire_gpu(addr) >= target) return;
  const long long t0 = clock64();
  while (ld_acquire_gpu(addr) < target) {
    if (*dead) return;
    if (clock64() - t0 > TN_TIMEOUT) {
      *dead = 1;
      atomicOr(errp, bit);
      return;
    }
    __nanosleep(64);
  }
}
"""

_T3_KERNEL = r"""
#define TT_NPART 4
#define TT_BAR_BYTES 256
#define TT_T_WC 0
#define TT_T_JEXP 256
#define TT_T_JROW 320
#define TT_T_JN 384
#define TT_T_LIST 448
#define TT_T_POS 704
#define TT_T_MISC 960
#define TT_T_EC 968
#define TT_TAB_INTS 1000
#define TT_CTL_BARL 3
#define TT_CTL_GENL 4

template <int kStages, int kWarps>
struct TTL {
  static constexpr int kRing = kStages * TN_UNIT;
  static constexpr int kPart = kRing;
  static constexpr int kBar = kPart + TT_NPART * kWarps * 512;
  static constexpr int kTab = kBar + TT_BAR_BYTES;
  static constexpr int kSmem = kTab + TT_TAB_INTS * 4;
  static_assert(kSmem <= 232448, "tiny3: shared memory is over the 227 KB limit");
  static_assert(kSmem > 116000, "tiny3: one CTA per SM needs more than half of the shared memory");
  static_assert(kBar % 128 == 0 && kTab % 16 == 0, "tiny3: alignment");
  static_assert(kStages >= 2 && kStages <= 6, "tiny3: ring depth");
  static_assert(kWarps == 8 || kWarps == 16, "tiny3: compute warps");
};

#if TT_HELP
template <int kStages, int kWarps, int kNp>
struct TTLH {
  static constexpr int kRing = kStages * TN_UNIT;
  static constexpr int kPart = kRing;
  static constexpr int kBar = kPart + kNp * kWarps * 512;
  static constexpr int kTab = kBar + TT_BAR_BYTES;
  static constexpr int kSmem = kTab + TT_TAB_INTS * 4;
  static_assert(kSmem <= 232448, "tiny3h: shared memory is over the 227 KB limit");
  static_assert(kSmem > 116000, "tiny3h: one CTA per SM needs more than half of the shared memory");
  static_assert(kBar % 128 == 0 && kTab % 16 == 0, "tiny3h: alignment");
  static_assert(kStages >= 2 && kStages <= 6, "tiny3h: ring depth");
  static_assert(kWarps == 8, "tiny3h: compute warps");
  static_assert((2 * kStages + 2 * kNp) * 8 <= TT_BAR_BYTES, "tiny3h: mbarrier area");
};
#endif

struct TParamsT {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t* wa;
  const uint8_t* wb;
  const float* gs13;
  const float* gs2;
  const float* normw;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ssb;
  int* ctl;
  __nv_bfloat16* out;
  int nids;
  int local_start;
  unsigned gmagic;
  unsigned zero;
};

struct TSched {
  int nj;
  int nA;
  int nT;
  int nA0;
  int nB0;
  int gA0, gA1;
  int gB0, gB1;
};

__device__ __forceinline__ int tt_fdiv(int x, float rc) {
  return (int)(((float)x + 0.5f) * rc);
}

template <int kOrd>
__device__ __forceinline__ TSched tt_sched(int njobs, int bi, unsigned gmagic) {
  const int ua = njobs << 9, ub = njobs << 8;
  const int tA0 = (int)__umulhi((unsigned)(bi * ua), gmagic);
  const int tA1 = (int)__umulhi((unsigned)((bi + 1) * ua), gmagic);
  const int tB0 = (int)__umulhi((unsigned)(bi * ub), gmagic);
  const int tB1 = (int)__umulhi((unsigned)((bi + 1) * ub), gmagic);
  TSched s;
  s.nj = njobs;
  s.nA = tA1 - tA0;
  s.nT = s.nA + (tB1 - tB0);
  s.nA0 = s.nA;
  s.nB0 = tB1 - tB0;
  s.gA0 = tA0;
  s.gA1 = 0;
  s.gB0 = tB0;
  s.gB1 = 0;
#if TT_X
  if (kOrd != 0) {
    const int k0 = (njobs + 1) >> 1;
    const float rc = njobs > 0 ? __frcp_rn((float)njobs) : 0.f;
    const int a0 = tt_fdiv(tA0 * k0, rc), a1 = tt_fdiv(tA1 * k0, rc);
    const int b0 = tt_fdiv(tB0 * k0, rc), b1 = tt_fdiv(tB1 * k0, rc);
    s.nA0 = a1 - a0;
    s.nB0 = b1 - b0;
    s.gA0 = a0;
    s.gA1 = (k0 << 9) + (tA0 - a0);
    s.gB0 = b0;
    s.gB1 = (k0 << 8) + (tB0 - b0);
  }
#endif
  return s;
}

template <int kOrd>
__device__ __forceinline__ void tt_unit(int u, const TSched& s, bool& isB, int& job, int& rb) {
  int gi;
  if (u < s.nA) {
    isB = false;
    gi = (kOrd == 0 || u < s.nA0) ? (s.gA0 + u) : (s.gA1 + (u - s.nA0));
    job = gi >> 9;
    rb = gi & 511;
  } else {
    isB = true;
    const int v = u - s.nA;
    gi = (kOrd == 0 || v < s.nB0) ? (s.gB0 + v) : (s.gB1 + (v - s.nB0));
    job = gi >> 8;
    rb = gi & 255;
  }
  job = job < s.nj ? job : s.nj - 1;
}

__device__ __forceinline__ void tt_issue(uint32_t ring_addr, uint32_t full_addr, int sl, const uint8_t* src, uint64_t pol) {
  const uint32_t bar = full_addr + (uint32_t)sl * 8u;
  mbar_expect(bar, TN_UNIT);
  bulk_copy_hint(ring_addr + (uint32_t)sl * TN_UNIT, src, TN_UNIT, bar, pol);
}

template <int kLean>
__device__ __forceinline__ void tt_fence() {
  if (kLean) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
  } else {
    __threadfence();
  }
}

#if TT_X
__device__ __forceinline__ void dequant7(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t a[4]) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M;
  const uint32_t r1 = (q * 16u) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  a[0] = bmul2(r0, sg);
  a[1] = bmul2(r1, sg8);
  a[2] = bmul2(r2, sg);
  a[3] = bmul2(r3, sg8);
}
#endif

template <int kDq7>
__device__ __forceinline__ void tt_dq(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t a[4]) {
#if TT_X
  if (kDq7) {
    dequant7(q, sg, sg8, a);
    return;
  }
#endif
  dequant(q, sg, sg8, a);
}

template <int kDq7>
__device__ __forceinline__ void tt_scales(uint32_t sw, int c, uint32_t k16, uint32_t& sg, uint32_t& sg8) {
#if TT_X
  if (kDq7) {
    sg = prmt(sw, 0u, 0x4040u + (uint32_t)((c & 1) * 2) * 0x0101u) * k16 + 0x5C005C00u;
    sg8 = prmt(sw, 0u, 0x4040u + (uint32_t)((c & 1) * 2 + 1) * 0x0101u) * k16 + 0x5C005C00u;
    return;
  }
#endif
  const uint32_t sp = scale_pair(sw, (uint32_t)((c & 1) * 2));
  sg = prmt(sp, sp, 0x1010u);
  sg8 = prmt(sp, sp, 0x3232u);
}

#if TT_X
template <int kOrd>
__device__ __forceinline__ int tt_early_issue(int* tab, int lane, int nids, const int* ids, int local_start,
                                              const uint8_t* wa, unsigned gmagic, uint32_t ring_addr,
                                              uint32_t full_addr, uint64_t pol) {
  tab[TT_T_EC + lane] = 0;
  __syncwarp();
  int idv[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int i = lane + 32 * r;
    idv[r] = (i < nids) ? (__ldg(ids + i) - local_start) : -1;
  }
#pragma unroll
  for (int r = 0; r < 8; ++r)
    if ((unsigned)idv[r] < 32u) atomicAdd(tab + TT_T_EC + idv[r], 1);
  __syncwarp();
  const int e_cnt = *reinterpret_cast<volatile int*>(tab + TT_T_EC + lane);
  const int e_nj = (e_cnt + 7) >> 3;
  int e_jc = e_nj;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int b = __shfl_up_sync(0xffffffffu, e_jc, d);
    if (lane >= d) e_jc += b;
  }
  const int e_njobs = __shfl_sync(0xffffffffu, e_jc, 31);
  const int e_joff = e_jc - e_nj;
  const TSched es = tt_sched<kOrd>(e_njobs, (int)blockIdx.x, gmagic);
  const int n_early = es.nA < 2 ? es.nA : 2;
  for (int u2 = 0; u2 < n_early; ++u2) {
    bool isB2;
    int job2, rb2;
    tt_unit<kOrd>(u2, es, isB2, job2, rb2);
    const unsigned owner = __ballot_sync(0xffffffffu, job2 >= e_joff && job2 < e_joff + e_nj);
    int ex = __ffs((int)owner) - 1;
    ex = ex < 0 ? 0 : ex;
    if (lane == 0) tt_issue(ring_addr, full_addr, u2, wa + (size_t)(ex * 512 + rb2) * TN_UNIT, pol);
  }
  return n_early;
}
#else
template <int kOrd>
__device__ __forceinline__ int tt_early_issue(int*, int, int, const int*, int, const uint8_t*, unsigned, uint32_t,
                                              uint32_t, uint64_t) {
  return 0;
}
#endif

#if TT_HELP
#undef TT_NPART
#define TT_NPART kNp
template <int kSwi, int kStages, int kOrd, int kWarps, int kDq7, int kLean, int kEarly, int kHelp, int kNp>
__global__ void __launch_bounds__((kWarps + kHelp) * 32, 1) tiny_kernel_t(TParamsT p) {
  static_assert(kWarps == 8, "tiny3h: eight compute warps");
  static_assert(kHelp == 1 || kHelp == 2, "tiny3h: one or two helper warps");
  static_assert(kStages % kHelp == 0 && kNp % kHelp == 0, "tiny3h: the ring and the partial buffers divide among the helpers");
  using L = TTLH<kStages, kWarps, kNp>;
#else
template <int kSwi, int kStages, int kOrd, int kWarps, int kDq7, int kLean, int kEarly>
__global__ void __launch_bounds__((kWarps + 1) * 32, 1) tiny_kernel_t(TParamsT p) {
  static_assert(TT_W16 || kWarps == 8, "tiny3: 16 compute warps need TT_W16");
  static_assert(TT_X || (kOrd == 0 && kDq7 == 0 && kEarly == 0), "tiny3: ORD, DQ7 and EARLY need TT_X");
  using L = TTL<kStages, kWarps>;
#endif
  constexpr int kCh = 64 / kWarps;
  constexpr int kKs = 4096 / kWarps;
  constexpr bool kPairs = (kWarps == 16);
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::kBar);
  uint64_t* empty = full + kStages;
  uint64_t* pfull = empty + kStages;
  uint64_t* pempty = pfull + TT_NPART;
  uint64_t* qfull = pempty + TT_NPART;
  uint64_t* qempty = qfull + TT_NPART;
  int* tab = reinterpret_cast<int*>(smem + L::kTab);
  int* s_wc = tab + TT_T_WC;
  int* s_jexp = tab + TT_T_JEXP;
  int* s_jrow = tab + TT_T_JROW;
  int* s_jn = tab + TT_T_JN;
  int* s_list = tab + TT_T_LIST;
  int* s_pos = tab + TT_T_POS;
  volatile int* s_dead = tab + TT_T_MISC + 1;
  float4* part = reinterpret_cast<float4*>(smem + L::kPart);
  int* errp = p.ctl + TN_CTL_ERR;

  const float kScale = kDq7 ? 4611686018427387904.0f : 128.f;
  const uint32_t k16 = 16u + p.zero;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nids = p.nids;
  const int gen = *reinterpret_cast<volatile const int*>(p.ctl + TN_CTL_GEN);
  const int genl = kLean ? *reinterpret_cast<volatile const int*>(p.ctl + TT_CTL_GENL) : 0;
  const uint32_t ring_addr = smem_addr(smem);
  const uint32_t full_addr = smem_addr(full);

  if (tid == (kEarly ? kWarps * 32 : 0)) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(smem_addr(full + s), 1);
      mbar_init(smem_addr(empty + s), kWarps);
    }
    for (int b = 0; b < TT_NPART; ++b) {
      mbar_init(smem_addr(pfull + b), 256);
      mbar_init(smem_addr(pempty + b), 1);
      if (kPairs) {
        mbar_init(smem_addr(qfull + b), 256);
        mbar_init(smem_addr(qempty + b), 8);
      }
    }
    *s_dead = 0;
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");

  int n_early = 0;
  uint64_t pol_w = 0ull;
#if TT_HELP
  if (warp > kWarps) pol_w = evict_first_policy();
#endif
  if (warp == kWarps) {
    pol_w = evict_first_policy();
    const int nlines = (nids >> 3) * 64;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(p.x);
    for (int li = blockIdx.x * 32 + lane; li < nlines; li += (int)gridDim.x * 32)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(xb + (size_t)li * 128));
    if (kEarly)
      n_early = tt_early_issue<kOrd>(tab, lane, nids, p.ids, p.local_start, p.wa, p.gmagic, ring_addr, full_addr, pol_w);
  }

  int e = -1;
  if (tid < nids) {
    const unsigned l = (unsigned)(__ldg(p.ids + tid) - p.local_start);
    e = (l < 32u) ? (int)l : -1;
  }
  if (warp < 8) s_wc[warp * 32 + lane] = 0;
  __syncwarp();
  const unsigned peers = __match_any_sync(0xffffffffu, e);
  const int rank = __popc(peers & ((1u << lane) - 1u));
  if (e >= 0 && rank == 0) s_wc[warp * 32 + e] = __popc(peers);
  __syncthreads();
  int tot = 0, pw = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const int v = s_wc[w * 32 + lane];
    tot += v;
    if (w < warp) pw += v;
  }
  const int nj = (tot + 7) >> 3;
  int icnt = tot, jcnt = nj;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, icnt, d);
    const int b = __shfl_up_sync(0xffffffffu, jcnt, d);
    if (lane >= d) {
      icnt += a;
      jcnt += b;
    }
  }
  const int off = icnt - tot;
  const int joff = jcnt - nj;
  if (warp == 0) {
    for (int jj = 0; jj < nj; ++jj) {
      s_jexp[joff + jj] = lane;
      s_jrow[joff + jj] = off + jj * 8;
      s_jn[joff + jj] = min(8, tot - jj * 8);
    }
    if (lane == 31) tab[TT_T_MISC] = jcnt;
  }
  const int bq = __shfl_sync(0xffffffffu, off + pw, e & 31);
  if (tid < nids) {
    if (e >= 0) {
      s_list[bq + rank] = tid;
      s_pos[tid] = bq + rank;
    } else {
      s_pos[tid] = -1;
    }
  }
  __syncthreads();

  const int njobs = tab[TT_T_MISC];
  const TSched sch = tt_sched<kOrd>(njobs, (int)blockIdx.x, p.gmagic);

  if (warp < kWarps) {
    const int g = lane >> 2, t = lane & 3;
    uint4 xr[kCh][2];
    float acc[4][4];
    int xkey = -1, slot = 0, sph = 0, pb = 0, pph = 0;
    const int wd_off = warp * (kCh * 512) + lane * 16;
    const int sc_off = 32768 + (kWarps == 8 ? warp * 512 : (warp >> 1) * 512 + (warp & 1) * 8) + lane * 16;
#pragma unroll 1
    for (int u = 0; u < sch.nT; ++u) {
      bool isB;
      int job, rb;
      tt_unit<kOrd>(u, sch, isB, job, rb);
      const int key = job * 2 + (isB ? 1 : 0);
      if (key != xkey) {
        xkey = key;
        if (isB) {
          tn_spin(p.ctl + TN_CTL_DONE + job, 512, s_dead, errp, 16);
          __syncwarp();
        }
        if (g < s_jn[job]) {
          const int q = s_jrow[job] + g;
          if (isB) {
            const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)q * KDIM + warp * kKs + t * 16);
#pragma unroll
            for (int c = 0; c < kCh; ++c) {
              xr[c][0] = __ldcg(src + c * 8);
              xr[c][1] = __ldcg(src + c * 8 + 1);
            }
          } else {
            const uint4* src =
                reinterpret_cast<const uint4*>(p.x + (size_t)(s_list[q] >> 3) * KDIM + warp * kKs + t * 16);
#pragma unroll
            for (int c = 0; c < kCh; ++c) {
              xr[c][0] = __ldg(src + c * 8);
              xr[c][1] = __ldg(src + c * 8 + 1);
            }
          }
        } else {
#pragma unroll
          for (int c = 0; c < kCh; ++c) {
            xr[c][0] = make_uint4(0u, 0u, 0u, 0u);
            xr[c][1] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        __syncwarp();
      }

      tn_wait(smem_addr(full + slot), (uint32_t)sph, s_dead, errp, 1);
      __syncwarp();
      const uint8_t* sb = smem + slot * TN_UNIT;
      const uint8_t* wbase = sb + wd_off;
      uint32_t scw[4];
      if (kCh == 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(sb + sc_off);
        scw[0] = v.x;
        scw[1] = v.y;
        scw[2] = v.z;
        scw[3] = v.w;
      } else {
        const uint2 v = *reinterpret_cast<const uint2*>(sb + sc_off);
        scw[0] = v.x;
        scw[1] = v.y;
        scw[2] = 0u;
        scw[3] = 0u;
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[s][i] = 0.f;
      }
#pragma unroll
      for (int c = 0; c < kCh; ++c) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wbase + c * 512);
        uint32_t sg, sg8;
        tt_scales<kDq7>(scw[c >> 1], c, k16, sg, sg8);
        uint32_t a[4];
        tt_dq<kDq7>(wv.x, sg, sg8, a);
        mma(acc[0], a, xr[c][0].x, xr[c][0].y);
        tt_dq<kDq7>(wv.y, sg, sg8, a);
        mma(acc[1], a, xr[c][0].z, xr[c][0].w);
        tt_dq<kDq7>(wv.z, sg, sg8, a);
        mma(acc[2], a, xr[c][1].x, xr[c][1].y);
        tt_dq<kDq7>(wv.w, sg, sg8, a);
        mma(acc[3], a, xr[c][1].z, xr[c][1].w);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(empty + slot));

      float4 ps;
      ps.x = (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]);
      ps.y = (acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1]);
      ps.z = (acc[0][2] + acc[1][2]) + (acc[2][2] + acc[3][2]);
      ps.w = (acc[0][3] + acc[1][3]) + (acc[2][3] + acc[3][3]);
      if (kPairs) {
#if TT_W16
        if (warp >= 8) {
          if (u >= TT_NPART) tn_wait(smem_addr(qempty + pb), (uint32_t)(pph ^ 1), s_dead, errp, 128);
          part[(pb * kWarps + warp) * 32 + lane] = ps;
          mbar_arrive(smem_addr(qfull + pb));
        } else {
          tn_wait(smem_addr(qfull + pb), (uint32_t)pph, s_dead, errp, 64);
          __syncwarp();
          const float4 v = part[(pb * kWarps + warp + 8) * 32 + lane];
          __syncwarp();
          if (lane == 0) mbar_arrive(smem_addr(qempty + pb));
          ps.x += v.x;
          ps.y += v.y;
          ps.z += v.z;
          ps.w += v.w;
          if (u >= TT_NPART) tn_wait(smem_addr(pempty + pb), (uint32_t)(pph ^ 1), s_dead, errp, 8);
          part[(pb * kWarps + warp) * 32 + lane] = ps;
          mbar_arrive(smem_addr(pfull + pb));
        }
#endif
      } else {
        if (u >= TT_NPART) tn_wait(smem_addr(pempty + pb), (uint32_t)(pph ^ 1), s_dead, errp, 8);
        part[(pb * kWarps + warp) * 32 + lane] = ps;
        mbar_arrive(smem_addr(pfull + pb));
      }
      if (++slot == kStages) {
        slot = 0;
        sph ^= 1;
      }
      if (++pb == TT_NPART) {
        pb = 0;
        pph ^= 1;
      }
    }
  } else {
#if TT_HELP
    const int hid = warp - kWarps;
    const int g = lane >> 2, t = lane & 3;
    float* ssc = p.ssb + (gen & 1) * 256;
    auto issue = [&](int u2, int sl) {
      bool isB2;
      int job2, rb2;
      tt_unit<kOrd>(u2, sch, isB2, job2, rb2);
      const uint8_t* src = isB2 ? (p.wb + (size_t)(s_jexp[job2] * 256 + rb2) * TN_UNIT)
                                : (p.wa + (size_t)(s_jexp[job2] * 512 + rb2) * TN_UNIT);
      tt_issue(ring_addr, full_addr, sl, src, pol_w);
    };
    if (hid == 0) {
      if (lane == 0) {
        const int first = sch.nT < kStages ? sch.nT : kStages;
        for (int u2 = n_early; u2 < first; ++u2) issue(u2, u2);
      }
      if (blockIdx.x == 0) {
        float* other = p.ssb + ((gen + 1) & 1) * 256;
        for (int i = lane; i < 256; i += 32) other[i] = 0.f;
      }
    }
    int slot = hid, sph = 0, pb = hid, pph = 0, run = 0;
#pragma unroll 1
    for (int u = hid; u < sch.nT; u += kHelp) {
      bool isB;
      int job, rb;
      tt_unit<kOrd>(u, sch, isB, job, rb);
      const int jn = s_jn[job], jrow = s_jrow[job];
      const float gsc = __ldg((isB ? p.gs2 : p.gs13) + s_jexp[job]) * kScale;
      float nw0 = 0.f, nw1 = 0.f;
      if (isB) {
        nw0 = __ldg(p.normw + rb * 16 + g);
        nw1 = __ldg(p.normw + rb * 16 + g + 8);
      }
      if (u + kStages < sch.nT) {
        if (lane == 0) {
          tn_wait(smem_addr(empty + slot), (uint32_t)sph, s_dead, errp, 2);
          issue(u + kStages, slot);
        }
        __syncwarp();
      }
      tn_wait(smem_addr(pfull + pb), (uint32_t)pph, s_dead, errp, 4);
      float4 sum = part[(pb * kWarps) * 32 + lane];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        const float4 v = part[(pb * kWarps + w) * 32 + lane];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(pempty + pb));

      if (!isB) {
        const float g0 = sum.x * gsc, g1 = sum.y * gsc, up0 = sum.z * gsc, up1 = sum.w * gsc;
        const int f = rb * 8 + g;
        float h0, h1;
        if (kSwi) {
          h0 = g0 * __frcp_rn(1.f + __expf(-g0)) * up0;
          h1 = g1 * __frcp_rn(1.f + __expf(-g1)) * up1;
        } else {
          h0 = g0 / (1.f + expf(-g0)) * up0;
          h1 = g1 / (1.f + expf(-g1)) * up1;
        }
        if (2 * t < jn) p.inter[(size_t)(jrow + 2 * t) * KDIM + f] = __float2bfloat16_rn(h0);
        if (2 * t + 1 < jn) p.inter[(size_t)(jrow + 2 * t + 1) * KDIM + f] = __float2bfloat16_rn(h1);
        ++run;
        bool last;
        if (kOrd != 0) last = (u < sch.nA0 && u + kHelp >= sch.nA0) || (u + kHelp >= sch.nA) || (rb + kHelp > 511);
        else last = (u + kHelp >= sch.nA) || (rb + kHelp > 511);
        if (last) {
          tt_fence<kLean>();
          __syncwarp();
          if (lane == 0) red_release_gpu(p.ctl + TN_CTL_DONE + job, run);
          run = 0;
        }
      } else {
        const int row0 = rb * 16 + g;
        float y0, y1, y2, y3;
        if (kSwi) {
          const float c0 = gsc * nw0, c1 = gsc * nw1;
          y0 = sum.x * c0;
          y1 = sum.y * c0;
          y2 = sum.z * c1;
          y3 = sum.w * c1;
        } else {
          y0 = sum.x * gsc * nw0;
          y1 = sum.y * gsc * nw0;
          y2 = sum.z * gsc * nw1;
          y3 = sum.w * gsc * nw1;
        }
        float sa = y0 * y0 + y2 * y2, sc = y1 * y1 + y3 * y3;
        sa += __shfl_xor_sync(0xffffffffu, sa, 4);
        sa += __shfl_xor_sync(0xffffffffu, sa, 8);
        sa += __shfl_xor_sync(0xffffffffu, sa, 16);
        sc += __shfl_xor_sync(0xffffffffu, sc, 4);
        sc += __shfl_xor_sync(0xffffffffu, sc, 8);
        sc += __shfl_xor_sync(0xffffffffu, sc, 16);
        if (2 * t < jn) {
          float* yr = p.ybuf + (size_t)(jrow + 2 * t) * KDIM;
          yr[row0] = y0;
          yr[row0 + 8] = y2;
          if (g == 0) atomicAdd(ssc + jrow + 2 * t, sa);
        }
        if (2 * t + 1 < jn) {
          float* yr = p.ybuf + (size_t)(jrow + 2 * t + 1) * KDIM;
          yr[row0] = y1;
          yr[row0 + 8] = y3;
          if (g == 0) atomicAdd(ssc + jrow + 2 * t + 1, sc);
        }
      }
      slot += kHelp;
      if (slot >= kStages) {
        slot -= kStages;
        sph ^= 1;
      }
      pb += kHelp;
      if (pb >= TT_NPART) {
        pb -= TT_NPART;
        pph ^= 1;
      }
    }
    tt_fence<kLean>();
#else
    const int g = lane >> 2, t = lane & 3;
    float* ssc = p.ssb + (gen & 1) * 256;
    auto issue = [&](int u2, int sl) {
      bool isB2;
      int job2, rb2;
      tt_unit<kOrd>(u2, sch, isB2, job2, rb2);
      const uint8_t* src = isB2 ? (p.wb + (size_t)(s_jexp[job2] * 256 + rb2) * TN_UNIT)
                                : (p.wa + (size_t)(s_jexp[job2] * 512 + rb2) * TN_UNIT);
      tt_issue(ring_addr, full_addr, sl, src, pol_w);
    };
    if (lane == 0) {
      const int first = sch.nT < kStages ? sch.nT : kStages;
      for (int u2 = n_early; u2 < first; ++u2) issue(u2, u2);
    }
    if (blockIdx.x == 0) {
      float* other = p.ssb + ((gen + 1) & 1) * 256;
      for (int i = lane; i < 256; i += 32) other[i] = 0.f;
    }
    int slot = 0, sph = 0, pb = 0, pph = 0, run = 0;
#pragma unroll 1
    for (int u = 0; u < sch.nT; ++u) {
      bool isB;
      int job, rb;
      tt_unit<kOrd>(u, sch, isB, job, rb);
      const int jn = s_jn[job], jrow = s_jrow[job];
      const float gsc = __ldg((isB ? p.gs2 : p.gs13) + s_jexp[job]) * kScale;
      float nw0 = 0.f, nw1 = 0.f;
      if (isB) {
        nw0 = __ldg(p.normw + rb * 16 + g);
        nw1 = __ldg(p.normw + rb * 16 + g + 8);
      }
      if (u + kStages < sch.nT) {
        if (lane == 0) {
          tn_wait(smem_addr(empty + slot), (uint32_t)sph, s_dead, errp, 2);
          issue(u + kStages, slot);
        }
        __syncwarp();
      }
      tn_wait(smem_addr(pfull + pb), (uint32_t)pph, s_dead, errp, 4);
      float4 sum = part[(pb * kWarps) * 32 + lane];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        const float4 v = part[(pb * kWarps + w) * 32 + lane];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(pempty + pb));

      if (!isB) {
        const float g0 = sum.x * gsc, g1 = sum.y * gsc, up0 = sum.z * gsc, up1 = sum.w * gsc;
        const int f = rb * 8 + g;
        float h0, h1;
        if (kSwi) {
          h0 = g0 * __frcp_rn(1.f + __expf(-g0)) * up0;
          h1 = g1 * __frcp_rn(1.f + __expf(-g1)) * up1;
        } else {
          h0 = g0 / (1.f + expf(-g0)) * up0;
          h1 = g1 / (1.f + expf(-g1)) * up1;
        }
        if (2 * t < jn) p.inter[(size_t)(jrow + 2 * t) * KDIM + f] = __float2bfloat16_rn(h0);
        if (2 * t + 1 < jn) p.inter[(size_t)(jrow + 2 * t + 1) * KDIM + f] = __float2bfloat16_rn(h1);
        ++run;
        bool last;
        if (kOrd != 0) last = (u + 1 == sch.nA0) || (u + 1 == sch.nA) || (rb == 511);
        else last = (u + 1 == sch.nA) || (rb == 511);
        if (last) {
          tt_fence<kLean>();
          __syncwarp();
          if (lane == 0) red_release_gpu(p.ctl + TN_CTL_DONE + job, run);
          run = 0;
        }
      } else {
        const int row0 = rb * 16 + g;
        float y0, y1, y2, y3;
        if (kSwi) {
          const float c0 = gsc * nw0, c1 = gsc * nw1;
          y0 = sum.x * c0;
          y1 = sum.y * c0;
          y2 = sum.z * c1;
          y3 = sum.w * c1;
        } else {
          y0 = sum.x * gsc * nw0;
          y1 = sum.y * gsc * nw0;
          y2 = sum.z * gsc * nw1;
          y3 = sum.w * gsc * nw1;
        }
        float sa = y0 * y0 + y2 * y2, sc = y1 * y1 + y3 * y3;
        sa += __shfl_xor_sync(0xffffffffu, sa, 4);
        sa += __shfl_xor_sync(0xffffffffu, sa, 8);
        sa += __shfl_xor_sync(0xffffffffu, sa, 16);
        sc += __shfl_xor_sync(0xffffffffu, sc, 4);
        sc += __shfl_xor_sync(0xffffffffu, sc, 8);
        sc += __shfl_xor_sync(0xffffffffu, sc, 16);
        if (2 * t < jn) {
          float* yr = p.ybuf + (size_t)(jrow + 2 * t) * KDIM;
          yr[row0] = y0;
          yr[row0 + 8] = y2;
          if (g == 0) atomicAdd(ssc + jrow + 2 * t, sa);
        }
        if (2 * t + 1 < jn) {
          float* yr = p.ybuf + (size_t)(jrow + 2 * t + 1) * KDIM;
          yr[row0] = y1;
          yr[row0 + 8] = y3;
          if (g == 0) atomicAdd(ssc + jrow + 2 * t + 1, sc);
        }
      }
      if (++slot == kStages) {
        slot = 0;
        sph ^= 1;
      }
      if (++pb == TT_NPART) {
        pb = 0;
        pph ^= 1;
      }
    }
    tt_fence<kLean>();
#endif
  }

  __syncthreads();
  if (tid == 0) {
    if (kLean) {
      const unsigned target = (unsigned)(genl + 1) * gridDim.x;
      const unsigned old = atom_add_acqrel_gpu(reinterpret_cast<unsigned*>(p.ctl + TT_CTL_BARL), 1u);
      if (old == target - 1u) {
        atomicAdd(p.ctl + TN_CTL_GEN, 1);
        atomicAdd(p.ctl + TT_CTL_GENL, 1);
      } else {
        const long long t0 = clock64();
        while ((unsigned)ld_acquire_gpu(p.ctl + TT_CTL_BARL) < target) {
          if (clock64() - t0 > TN_TIMEOUT) {
            atomicOr(errp, 32);
            break;
          }
          __nanosleep(32);
        }
      }
    } else {
      __threadfence();
      const int old = atomicAdd(p.ctl + TN_CTL_BAR, 1);
      if (old == (int)gridDim.x - 1) {
        atomicExch(p.ctl + TN_CTL_BAR, 0);
        __threadfence();
        atomicAdd(p.ctl + TN_CTL_GEN, 1);
      } else {
        const long long t0 = clock64();
        while (ld_acquire_gpu(p.ctl + TN_CTL_GEN) == gen) {
          if (clock64() - t0 > TN_TIMEOUT) {
            atomicOr(errp, 32);
            break;
          }
          __nanosleep(32);
        }
      }
      __threadfence();
    }
  }
  __syncthreads();
  if (blockIdx.x == 0 && tid < 64) p.ctl[TN_CTL_DONE + tid] = 0;

  if (tid < 256) {
    const float* ssr = p.ssb + (gen & 1) * 256;
    for (int item = blockIdx.x; item < (nids >> 3) * 4; item += gridDim.x) {
      const int tk = item >> 2;
      const int col = ((item & 3) << 10) + tid * 4;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int q = s_pos[tk * 8 + s];
        if (q >= 0) {
          const float f = __ldg(p.tw + tk * 8 + s) * rsqrtf(__ldcg(ssr + q) * (1.f / KDIM) + 1e-8f);
          const float4 y = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * KDIM + col));
          o.x += f * y.x;
          o.y += f * y.y;
          o.z += f * y.z;
          o.w += f * y.w;
        }
      }
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(o.x, o.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(o.z, o.w);
      uint2 pk;
      pk.x = *reinterpret_cast<const uint32_t*>(&b0);
      pk.y = *reinterpret_cast<const uint32_t*>(&b1);
      *reinterpret_cast<uint2*>(p.out + (size_t)tk * KDIM + col) = pk;
    }
  }
}

static int g_t3_grid = 0;
static unsigned g_t3_magic = 0;

static void t3_setup() {
  if (g_t3_grid > 0) return;
  int sms = 0, dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  TORCH_CHECK(sms >= 1, "tiny3: no SMs");
  g_t3_magic = (unsigned)((1ull << 32) / (unsigned long long)sms) + 1u;
  g_t3_grid = sms;
}

#if TT_HELP
template <int kSwi, int kStages, int kOrd, int kWarps, int kDq7, int kLean, int kEarly, int kHelp, int kNp>
static std::string tt_arm_info() {
  using L = TTLH<kStages, kWarps, kNp>;
  auto kern = tiny_kernel_t<kSwi, kStages, kOrd, kWarps, kDq7, kLean, kEarly, kHelp, kNp>;
  const cudaError_t err = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::kSmem);
  int per_sm = 0, sms = 0, dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (kWarps + kHelp) * 32, (size_t)L::kSmem);
  cudaFuncAttributes fa;
  cudaFuncGetAttributes(&fa, kern);
  (void)cudaGetLastError();
  return std::to_string((int)err) + " " + std::to_string(fa.numRegs) + " " +
         std::to_string((long long)fa.localSizeBytes) + " " + std::to_string((int)L::kSmem) + " " +
         std::to_string(per_sm) + " " + std::to_string(sms);
}

template <int kSwi, int kStages, int kOrd, int kWarps, int kDq7, int kLean, int kEarly, int kHelp, int kNp>
static void tt_arm_launch(const TParamsT& p, cudaStream_t stream) {
  using L = TTLH<kStages, kWarps, kNp>;
  auto kern = tiny_kernel_t<kSwi, kStages, kOrd, kWarps, kDq7, kLean, kEarly, kHelp, kNp>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::kSmem);
    attr_done = true;
  }
  tiny_kernel_t<kSwi, kStages, kOrd, kWarps, kDq7, kLean, kEarly, kHelp, kNp><<<dim3(g_t3_grid), dim3((kWarps + kHelp) * 32), (size_t)L::kSmem, stream>>>(p);
}
#else
template <int kSwi, int kStages, int kOrd, int kWarps, int kDq7, int kLean, int kEarly>
static std::string tt_arm_info() {
  using L = TTL<kStages, kWarps>;
  auto kern = tiny_kernel_t<kSwi, kStages, kOrd, kWarps, kDq7, kLean, kEarly>;
  const cudaError_t err = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::kSmem);
  int per_sm = 0, sms = 0, dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (kWarps + 1) * 32, (size_t)L::kSmem);
  cudaFuncAttributes fa;
  cudaFuncGetAttributes(&fa, kern);
  (void)cudaGetLastError();
  return std::to_string((int)err) + " " + std::to_string(fa.numRegs) + " " +
         std::to_string((long long)fa.localSizeBytes) + " " + std::to_string((int)L::kSmem) + " " +
         std::to_string(per_sm) + " " + std::to_string(sms);
}

template <int kSwi, int kStages, int kOrd, int kWarps, int kDq7, int kLean, int kEarly>
static void tt_arm_launch(const TParamsT& p, cudaStream_t stream) {
  using L = TTL<kStages, kWarps>;
  auto kern = tiny_kernel_t<kSwi, kStages, kOrd, kWarps, kDq7, kLean, kEarly>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::kSmem);
    attr_done = true;
  }
  tiny_kernel_t<kSwi, kStages, kOrd, kWarps, kDq7, kLean, kEarly><<<dim3(g_t3_grid), dim3((kWarps + 1) * 32), (size_t)L::kSmem, stream>>>(p);
}
#endif
"""

_T3_WRAP = r"""
void t3_init() { t3_setup(); }

std::string t3_info(int64_t arm) {
  switch (arm) {
@INFO_CASES@
    default: return std::string("-1 0 0 0 0 0");
  }
}

void moe_t3(int64_t arm, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wa, torch::Tensor wb,
            torch::Tensor gs13, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
            torch::Tensor ssb, torch::Tensor ctl, torch::Tensor out, int64_t local_start, int64_t local_count) {
  const int nm = (int)x.size(0);
  TORCH_CHECK(nm >= 1 && nm <= 32 && local_count == 32 && x.size(1) == KDIM, "tiny3: bad shape");
  TORCH_CHECK(ids.numel() == nm * 8 && inter.size(0) >= nm * 8 && ybuf.size(0) >= nm * 8 && ctl.numel() >= 128 &&
                  ssb.numel() >= 512,
              "tiny3: bad buffers");
  t3_setup();
  TParamsT p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.tw = tw.data_ptr<float>();
  p.wa = reinterpret_cast<const uint8_t*>(wa.data_ptr());
  p.wb = reinterpret_cast<const uint8_t*>(wb.data_ptr());
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.normw = normw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.ybuf = ybuf.data_ptr<float>();
  p.ssb = ssb.data_ptr<float>();
  p.ctl = ctl.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.nids = nm * 8;
  p.local_start = (int)local_start;
  p.gmagic = g_t3_magic;
  p.zero = 0u;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  switch (arm) {
@LAUNCH_CASES@
    default: TORCH_CHECK(false, "tiny3: bad arm");
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "tiny3: launch failed");
}
"""

_T3_CPP = """
void t3_init();
std::string t3_info(int64_t arm);
void moe_t3(int64_t arm, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wa, torch::Tensor wb,
            torch::Tensor gs13, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
            torch::Tensor ssb, torch::Tensor ctl, torch::Tensor out, int64_t local_start, int64_t local_count);
"""

def _t3_source(group):

    x_on, w_on, h_on = {"x": (1, 0, 0), "h": (1, 0, 1)}[group]
    info_cases, launch_cases = [], []
    for i, (_, args) in enumerate(_T3_GROUP_ARMS[group]):
        a = ", ".join(str(v) for v in args)
        info_cases.append(f"    case {i}: return tt_arm_info<{a}>();")
        launch_cases.append(f"    case {i}: tt_arm_launch<{a}>(p, stream); break;")
    wrap = _T3_WRAP.replace("@INFO_CASES@", "\n".join(info_cases)).replace("@LAUNCH_CASES@", "\n".join(launch_cases))
    return f"#define TT_X {x_on}\n#define TT_W16 {w_on}\n#define TT_HELP {h_on}\n" + _T3_PRELUDE + _T3_KERNEL + wrap

def _build_aux(key, name, cpp, cuda, funcs):

    t0 = time.time()
    try:
        from torch.utils.cpp_extension import load_inline
        import tempfile
        mod = load_inline(
            build_directory=tempfile.mkdtemp(prefix="okc_moe_build_"),
            name=name, cpp_sources=cpp, cuda_sources=cuda, functions=funcs,
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], verbose=False)
        print(f"[build-{key}] ok in {time.time() - t0:.1f}s", flush=True)
        return mod
    except Exception as exc:
        msg = str(exc)
        errs = [ln.strip()[:240] for ln in msg.splitlines() if "error" in ln.lower()][:10]
        print(f"[build-{key}] FAILED in {time.time() - t0:.1f}s, arms off. Compiler errors:\n" + "\n".join(errs)
              + "\n...\n" + msg[-240:], flush=True)
        return None

_POS7 = (
    (15, 8, 7, 6), (31, 24, 23, 22),
    (11, 4, 3, 2), (27, 20, 19, 18),
    (5, 30, 29, 28), (21, 14, 13, 12),
    (9, 26, 1, 0), (25, 10, 17, 16),
)

def _pack_w_p(w, pos):

    n, k = w.shape[0], w.shape[1] * 2
    c = torch.stack((w & 15, w >> 4), -1).reshape(n, k)
    c = c.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)
    c = c.permute(0, 3, 2, 4, 5, 6, 1, 7)
    c = c.reshape(n // 16, k // 64, 32, 4, 8).to(torch.int64)
    word = torch.zeros(c.shape[:-1], dtype=torch.int64, device=w.device)
    for slot, (ps, pe1, pe0, pm) in enumerate(pos):
        v = c[..., slot]
        word |= ((v >> 3) & 1) << ps
        word |= ((v >> 2) & 1) << pe1
        word |= ((v >> 1) & 1) << pe0
        word |= (v & 1) << pm
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word)
    return word.to(torch.int32).contiguous()

def _pack_units_p(weights, pos):

    dev = weights["w13"].device
    wa = torch.empty((LOCAL_COUNT, 512, UNIT_BYTES), dtype=torch.uint8, device=dev)
    wb = torch.empty((LOCAL_COUNT, 256, UNIT_BYTES), dtype=torch.uint8, device=dev)
    for i in range(LOCAL_COUNT):
        e = LOCAL_START + i
        w = weights["w13"][e].view(2, 512, 8, H // 2).permute(1, 0, 2, 3).reshape(2 * I, H // 2)
        sf = weights["w13_sf"][e].view(torch.uint8).view(2, 512, 8, H // 16).permute(1, 0, 2, 3).reshape(2 * I, H // 16)
        wa[i, :, :CODE_BYTES] = _pack_w_p(w, pos).view(torch.uint8).view(512, CODE_BYTES)
        wa[i, :, CODE_BYTES:] = _pack_su(sf)
        wb[i, :, :CODE_BYTES] = _pack_w_p(weights["w2"][e], pos).view(torch.uint8).view(256, CODE_BYTES)
        wb[i, :, CODE_BYTES:] = _pack_su(weights["w2_sf"][e].view(torch.uint8))
    return wa, wb

def _dq7_table_check(device):

    if sorted(b for slot in _POS7 for b in slot) != list(range(32)):
        return False
    n = 1 << 16
    gen = torch.Generator(device=device).manual_seed(11)
    codes = torch.randint(0, 16, (n, 8), generator=gen, device=device, dtype=torch.int64)
    q = torch.zeros(n, dtype=torch.int64, device=device)
    for slot, (ps, pe1, pe0, pm) in enumerate(_POS7):
        v = codes[:, slot]
        q |= ((v >> 3) & 1) << ps
        q |= ((v >> 2) & 1) << pe1
        q |= ((v >> 1) & 1) << pe0
        q |= (v & 1) << pm
    m32 = 0xFFFFFFFF

    def rotl(x, s):
        return ((x << s) | (x >> (32 - s))) & m32

    mask = 0x81C081C0
    regs = (
        q & mask,
        ((q << 4) & m32) & mask,
        rotl(q, 10) & mask,
        (((q << 6) & m32) & 0x80C080C0) | (rotl(q, 14) & 0x01000100),
    )
    for reg in range(4):
        for half in range(2):
            v = codes[:, 2 * reg + half]
            want = (((v >> 3) & 1) << 15) | (((v >> 2) & 1) << 8) | (((v >> 1) & 1) << 7) | ((v & 1) << 6)
            got = (regs[reg] >> (16 * half)) & 0xFFFF
            if not bool((got == want).all()):
                return False
    return True

def _scale_range(weights):

    sl = slice(LOCAL_START, LOCAL_START + LOCAL_COUNT)
    lo, hi = 255, 0
    for key in ("w13_sf", "w2_sf"):
        b = weights[key][sl].view(torch.uint8)
        lo = min(lo, int(b.min().item()))
        hi = max(hi, int(b.max().item()))
    return lo, hi

def _prep_dq7(weights, state):

    try:
        if not _dq7_table_check(weights["w13"].device):
            print("[dq7] bit table check FAILED: DQ7 arm off", flush=True)
            return False
        lo, hi = _scale_range(weights)
        print(f"[dq7] bit table ok; local scale bytes {lo:#04x}..{hi:#04x}", flush=True)
        if lo < 0x08 or hi > 0x7E:
            print("[dq7] scale bytes outside 0x08..0x7E: the byte-permute scale build is not exact, DQ7 arm off", flush=True)
            return False
        state["wa7"], state["wb7"] = _pack_units_p(weights, _POS7)
        torch.cuda.synchronize()
        return True
    except Exception as exc:
        print(f"[dq7] preparation failed, DQ7 arm off: {exc}", flush=True)
        state.pop("wa7", None)
        state.pop("wb7", None)
        return False

_T_BUILD = [30.0]

def _budget_left(limit=270.0):

    return limit - (time.time() - _PREP_T0)

_POS = (
    (15, 8, 7, 6), (31, 24, 23, 22),
    (19, 12, 11, 10), (3, 28, 27, 26),
    (9, 2, 1, 0), (25, 18, 17, 16),
    (21, 14, 13, 4), (5, 30, 29, 20),
)

def _pack_w(w):

    n, k = w.shape[0], w.shape[1] * 2
    c = torch.stack((w & 15, w >> 4), -1).reshape(n, k)
    c = c.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)
    c = c.permute(0, 3, 2, 4, 5, 6, 1, 7)
    c = c.reshape(n // 16, k // 64, 32, 4, 8).to(torch.int64)
    word = torch.zeros(c.shape[:-1], dtype=torch.int64, device=w.device)
    for slot, (ps, pe1, pe0, pm) in enumerate(_POS):
        v = c[..., slot]
        word |= ((v >> 3) & 1) << ps
        word |= ((v >> 2) & 1) << pe1
        word |= ((v >> 1) & 1) << pe0
        word |= (v & 1) << pm
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word)
    return word.to(torch.int32).contiguous()

def _pack_s(sf):

    n, kb = sf.shape
    b = sf.view(torch.uint8).view(n // 16, 2, 8, kb // 16, 4, 4)
    return b.permute(0, 3, 2, 5, 4, 1).contiguous().view(n // 16, kb // 16, 32, 8)

def _pack_su(sf):

    n = sf.shape[0]
    b = sf.view(n // 16, 2, 8, 8, 8, 4)
    return b.permute(0, 3, 2, 5, 4, 1).contiguous().view(n // 16, 4096)

def _pack_units(weights):

    dev = weights["w13"].device
    wa = torch.empty((LOCAL_COUNT, 512, UNIT_BYTES), dtype=torch.uint8, device=dev)
    wb = torch.empty((LOCAL_COUNT, 256, UNIT_BYTES), dtype=torch.uint8, device=dev)
    for i in range(LOCAL_COUNT):
        e = LOCAL_START + i
        w = weights["w13"][e].view(2, 512, 8, H // 2).permute(1, 0, 2, 3).reshape(2 * I, H // 2)
        sf = weights["w13_sf"][e].view(torch.uint8).view(2, 512, 8, H // 16).permute(1, 0, 2, 3).reshape(2 * I, H // 16)
        wa[i, :, :CODE_BYTES] = _pack_w(w).view(torch.uint8).view(512, CODE_BYTES)
        wa[i, :, CODE_BYTES:] = _pack_su(sf)
        wb[i, :, :CODE_BYTES] = _pack_w(weights["w2"][e]).view(torch.uint8).view(256, CODE_BYTES)
        wb[i, :, CODE_BYTES:] = _pack_su(weights["w2_sf"][e].view(torch.uint8))
    return wa, wb

def _fill_wgs(dst, units):

    nu = dst.shape[0]
    codes = units[:, :CODE_BYTES].reshape(nu, 4, 4, 16, 4, 32, 16)
    codes = codes.permute(0, 3, 1, 4, 2, 5, 6).reshape(nu, 16, 4, 8192)
    sc = units[:, CODE_BYTES:].reshape(nu, 4, 4, 8, 32, 2, 4, 2)
    sc = sc.permute(0, 3, 5, 1, 2, 4, 6, 7).reshape(nu, 16, 4, 1024)
    d4 = dst.view(nu, 16, 4, 9216)
    d4[..., :8192] = codes
    d4[..., 8192:] = sc

def _pack_wgs(wa, wb):

    dev = wa.device
    ga = torch.empty((LOCAL_COUNT, 32, 16, WG_STAGE_BYTES), dtype=torch.uint8, device=dev)
    gb = torch.empty((LOCAL_COUNT, 16, 16, WG_STAGE_BYTES), dtype=torch.uint8, device=dev)
    for i in range(LOCAL_COUNT):
        _fill_wgs(ga[i], wa[i])
        _fill_wgs(gb[i], wb[i])
    return ga, gb

def prepare(weights: Weights):
    import time
    global _PREP_T0
    t0 = time.time()
    _PREP_T0 = t0
    ext = _build()
    _T_BUILD[0] = time.time() - t0
    print(f"[prep] build {time.time() - t0:.1f}s", flush=True)
    sl = slice(LOCAL_START, LOCAL_START + LOCAL_COUNT)
    state = {
        "w13": torch.stack([_pack_w(weights["w13"][e]) for e in range(LOCAL_START, LOCAL_START + LOCAL_COUNT)]),
        "s13": torch.stack([_pack_s(weights["w13_sf"][e]) for e in range(LOCAL_START, LOCAL_START + LOCAL_COUNT)]),
        "gs13": weights["w13_gs"][sl].float().contiguous(),
        "w2": torch.stack([_pack_w(weights["w2"][e]) for e in range(LOCAL_START, LOCAL_START + LOCAL_COUNT)]),
        "s2": torch.stack([_pack_s(weights["w2_sf"][e]) for e in range(LOCAL_START, LOCAL_START + LOCAL_COUNT)]),
        "gs2": weights["w2_gs"][sl].float().contiguous(),
        "normw": (1.0 + weights["post_norm_w"].float()).contiguous(),
        "ext": ext,
    }

    try:
        dev = weights["w13"].device
        state["wa"], state["wb"] = _pack_units(weights)
        state["tinter"] = torch.zeros((256, I), dtype=torch.bfloat16, device=dev)
        state["tybuf"] = torch.zeros((256, H), dtype=torch.float32, device=dev)
        state["tss"] = torch.zeros(512, dtype=torch.float32, device=dev)
        state["tctl"] = torch.zeros(256, dtype=torch.int32, device=dev)

        state["t3ss"] = torch.zeros(512, dtype=torch.float32, device=dev)
        state["t3ctl"] = torch.zeros(256, dtype=torch.int32, device=dev)
        ext.tiny_init()
        torch.cuda.synchronize()
        state["tiny_ok"] = True
    except Exception as exc:
        print(f"[tiny] setup failed, engine off: {exc}", flush=True)
        for key in ("wa", "wb", "tinter", "tybuf", "tss", "tctl", "t3ss", "t3ctl"):
            state.pop(key, None)
        state["tiny_ok"] = False

    state["wgs_ok"] = False
    try:
        if WGS is False:
            raise RuntimeError("WGS = False")
        if not _WGS_BUILT:
            raise RuntimeError("the module was built without the large-load engine (its build failed, see above)")
        if not state.get("tiny_ok"):
            raise RuntimeError("the unit-packed weights of the small-load engine are its source")
        dev = weights["w13"].device
        state["wga"], state["wgb"] = _pack_wgs(state["wa"], state["wb"])
        state["wxa"] = torch.zeros(WG_XROWS * 8192, dtype=torch.uint8, device=dev)
        state["wxb"] = torch.zeros(WG_XROWS * 8192, dtype=torch.uint8, device=dev)
        state["wybuf"] = torch.zeros((WG_MAXIDS, H), dtype=torch.float32, device=dev)
        state["wfix"] = torch.zeros(2 * WG_GMAX * WG_FIXSLOT, dtype=torch.float32, device=dev)
        state["wss"] = torch.zeros(2 * WG_SSTRIDE, dtype=torch.float32, device=dev)
        state["wctl"] = torch.zeros(2048, dtype=torch.int32, device=dev)
        ext.wgs_init()
        torch.cuda.synchronize()
        state["wgs_ok"] = True
    except Exception as exc:
        print(f"[wgs] setup failed, engine off: {exc}", flush=True)
        for key in ("wga", "wgb", "wxa", "wxb", "wybuf", "wfix", "wss", "wctl"):
            state.pop(key, None)
        state["wgs_ok"] = False
    torch.cuda.synchronize()
    print(f"[prep] packed {time.time() - t0:.1f}s", flush=True)
    if DEBUG:
        try:
            _self_test(weights, state)
        except Exception as exc:
            print(f"[selftest] aborted: {exc}", flush=True)
        try:
            _scale_stats(weights)
        except Exception as exc:
            print(f"[sf] failed: {exc}", flush=True)
    try:
        _pub_setup(weights, state, t0)
    except Exception as exc:
        print(f"[pub] setup failed: {exc}", flush=True)
        state["pub_at"] = {}

    _t3h_stage(weights, state)
    for key in ("vid", "tvid", "wvid", "w3force", "t3force"):
        state.pop(key, None)
    _t3_finish(state)
    if state.get("tiny_ok"):
        _tiny_clean(state)
    if state.get("wgs_ok"):
        _wgs_clean(state)
    if "w3ctl" in state:
        _w3_clean(state)
    print("[final] " + " ".join(f"{name}={_path_name(state, m)}" for name, m in _FINAL_LOADS)
          + f" | prepare {time.time() - t0:.0f}s", flush=True)
    return state

_FINAL_LOADS = (("M1", 1), ("M8", 8), ("M16", 16), ("M32", 32), ("M33-191", 128), ("M192+", 256))

def _path_name(state, m):

    arm = _t3_choice(state, m)
    if arm is not None:
        return "t3:" + arm
    w3 = _w3_choice(state, m)
    if w3:
        return "w3:" + W3_ARMS[w3]
    if _wgs_choice(state, m):
        return "wgs"
    if _tiny_choice(state, m):
        return "tiny"
    return "old"

def _tbucket(m):

    return 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32

def _tiny_choice(state, m):

    if m > 32 or not state.get("tiny_ok"):
        return False
    forced = state.get("tvid")
    if forced is not None:
        return forced
    if TINY is True:
        return state.get("vid", -1) < 0
    if TINY == "auto":
        return state.get("vid", -1) < 0 and bool(state.get("tiny_at", {}).get(_tbucket(m), False))
    return False

def _tiny_clean(state):

    torch.cuda.synchronize()
    for key in ("tctl", "tss", "t3ctl", "t3ss"):
        if key in state:
            state[key].zero_()
    torch.cuda.synchronize()

def _t3_choice(state, m):

    forced = state.get("t3force")
    if forced is not None:
        return forced
    if m > 32 or state.get("tvid") is not None or state.get("vid", -1) >= 0:
        return None
    at = state.get("t3_at")
    if not at:
        return None
    return at.get(_tbucket(m))

def _wbucket(m):

    return 32 if m <= 32 else 128 if m <= 191 else 256

def _wgs_choice(state, m):

    if m < 17 or m > WGS_MAXM or not state.get("wgs_ok"):
        return False
    forced = state.get("wvid")
    if forced is not None:
        return forced
    if WGS is True:
        return state.get("vid", -1) < 0
    if WGS == "auto":
        return state.get("vid", -1) < 0 and bool(state.get("wgs_at", {}).get(_wbucket(m), False))
    return False

def _wgs_clean(state):

    torch.cuda.synchronize()
    state["wctl"].zero_()
    state["wss"].zero_()
    state["wfix"].zero_()
    torch.cuda.synchronize()

def _w3_choice(state, m):

    if m < 17 or m > WGS_MAXM:
        return 0
    forced = state.get("w3force")
    if forced is not None:
        return forced
    if state.get("w3_ok") and W3 is not False and state.get("vid", -1) < 0:
        return state.get("w3_at", {}).get(_wbucket(m), 0)
    return 0

def _w3_clean(state):

    torch.cuda.synchronize()
    for key in ("w3ctl", "w3ss", "wfix"):
        if key in state:
            state[key].zero_()
    torch.cuda.synchronize()

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    m = x.shape[0]
    dev = x.device
    ids = data["topk_ids"].contiguous()
    tw = data["topk_weights"].contiguous()
    if not state.get("pub_off") and _pub_bucket(m) in state.get("pub_at", {}):
        if _pub_bucket(m) in state.get("pubx_at", {}) and m <= _CHUNK_MAX and not state.get("pubx_off"):
            ps = state["pub"]
            arm6 = state.get("pub6_at", {}).get(_pub_bucket(m))
            if arm6 is not None and not state.get("pub6_off"):
                return _PUB6_MODS[arm6].kernel_fn(data, _sc6_state(ps, arm6))
            return _PUBX_MOD[0].kernel_fn(data, {**ps, "scratch": ps["scratch_x"]})
        return _PUB_MOD[0].kernel_fn(data, state["pub"])
    out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
    t3 = _t3_choice(state, m)
    if t3 is not None:
        grp, idx = _T3_ARMS[t3]
        wa, wb = (state["wa7"], state["wb7"]) if t3 in _T3_DQ7 else (state["wa"], state["wb"])
        state["t3mod_" + grp].moe_t3(
            idx, x, ids, tw, wa, wb, state["gs13"], state["gs2"], state["normw"], state["tinter"], state["tybuf"],
            state["t3ss"], state["t3ctl"], out, cfg["local_start"], cfg["local_count"])
        return out
    arm = _w3_choice(state, m)
    if arm:
        state["ext_w3"].w3_run(
            arm, x, ids, tw, state["wga"], state["wgb"], state["gs13"], state["gs2"], state["normw"], state["wxa"],
            state["wxb"], state["wybuf"], state["wfix"], state["w3ss"], state["w3ctl"], state["w3probe"], out,
            cfg["local_start"], cfg["local_count"])
        return out
    if _wgs_choice(state, m):
        state["ext"].moe_wgs(
            x, ids, tw, state["wga"], state["wgb"], state["gs13"], state["gs2"], state["normw"], state["wxa"],
            state["wxb"], state["wybuf"], state["wfix"], state["wss"], state["wctl"], out, cfg["local_start"],
            cfg["local_count"])
        return out
    if _tiny_choice(state, m):
        state["ext"].moe_tiny(
            x, ids, tw, state["wa"], state["wb"], state["gs13"], state["gs2"], state["normw"], state["tinter"],
            state["tybuf"], state["tss"], state["tctl"], out, cfg["local_start"], cfg["local_count"])
        return out
    inter = torch.empty((m * 8, I), dtype=torch.bfloat16, device=dev)
    z = torch.empty((m * 8, H), dtype=torch.bfloat16, device=dev)
    ss = torch.empty((m * 8,), dtype=torch.float32, device=dev)
    state["ext"].moe_run(
        state.get("vid", -1), x, ids, tw, state["w13"],
        state["s13"], state["gs13"], state["w2"], state["s2"], state["gs2"], state["normw"], inter, z, ss, out,
        cfg["local_start"], cfg["local_count"])
    return out

def _ref(data, weights):

    x = data["hidden_states"].float()
    ids = data["topk_ids"].long()
    out = torch.zeros_like(x)
    for e in torch.unique(ids).tolist():
        if not LOCAL_START <= e < LOCAL_START + LOCAL_COUNT:
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = x[tok] @ dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        inter = torch.nn.functional.silu(h[:, :I]) * h[:, I:]
        y = inter @ dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T
        y = y * (1.0 + weights["post_norm_w"].float())
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out.index_add_(0, tok, y * data["topk_weights"][tok, slot].unsqueeze(1))
    return out

def _judge_like_input(bs, seed, dist="normal", device="cuda"):

    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bs, H), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=device)
    if dist == "normal":
        z = torch.randn((256,), generator=gen, device=device)
        u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    if dist == "skewed":
        heat = torch.rand((256,), generator=gen, device=device).pow(6) * 4
        scores = scores + heat
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
            "config": {"bs": bs, "local_start": 0, "local_count": 32}}

def _time_graph(fn, flush, reps=20, want_out=False):

    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    held = []
    with torch.cuda.graph(graph):
        held.append(fn())
    ts = []
    for _ in range(reps):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000)
    ts.sort()
    med = ts[len(ts) // 2]
    if want_out:
        return med, held[0].clone()
    return med

def _check(weights, state, m, dist="normal"):

    try:
        state.pop("vid", None)
        data = _judge_like_input(m, 777 + m, dist=dist, device=weights["w13"].device)
        ref = _ref(data, weights)
        got = kernel_fn(data, state).float()
        err = ((got - ref).norm() / ref.norm()).item()
        print(f"[chk] M={m} {dist} rel={err:.3e}" + (" WRONG" if err > 0.01 else ""), flush=True)
    except Exception as exc:
        print(f"[chk] M={m} {dist} FAILED: {exc}", flush=True)

def _ab(weights, state, flush, m, base, alts):

    try:
        data = _judge_like_input(m, 4242 + m, device=weights["w13"].device)
        ref = _ref(data, weights)
        res = {v: [] for v in (base,) + alts}
        for v in res:
            state["vid"] = v
            got = kernel_fn(data, state).float()
            err = ((got - ref).norm() / ref.norm()).item()
            print(f"[ab] M={m} vid={v} rel={err:.3e}" + (" WRONG" if err > 0.01 else ""), flush=True)
        for _ in range(3):
            for v in res:
                state["vid"] = v
                res[v].append(_time_graph(lambda: kernel_fn(data, state), flush))
        print(f"[ab] M={m} " + " ".join(f"v{v}={min(t):.1f}us" for v, t in res.items()), flush=True)
    except Exception as exc:
        print(f"[ab] M={m} FAILED: {exc}", flush=True)
    finally:
        state.pop("vid", None)

def _check_tiny(weights, state, m, dist="normal"):

    verdict = "error"
    try:
        state.pop("vid", None)
        state["tvid"] = True
        data = _judge_like_input(m, 777 + m, dist=dist, device=weights["w13"].device)
        ref = _ref(data, weights)
        errs = []
        for _ in range(2):
            got = kernel_fn(data, state).float()
            torch.cuda.synchronize()
            errs.append(((got - ref).norm() / ref.norm()).item())
        flags = int(state["tctl"][TCTL_ERR].item())
        verdict = "timeout" if flags else "ok" if all(e <= 0.01 for e in errs) else "wrong"
        print(f"[chk-tiny] M={m} {dist} rel={errs[0]:.3e} again={errs[1]:.3e}"
              + ("" if verdict == "ok" else " WRONG") + (f" timeout_bits={flags}" if flags else ""), flush=True)
        if verdict != "ok":
            _tiny_clean(state)
    except Exception as exc:
        print(f"[chk-tiny] M={m} {dist} FAILED: {exc}", flush=True)
    finally:
        state.pop("tvid", None)
    return verdict

def _abt(weights, state, flush, m):

    arms = (("old", False), ("tiny", True))
    res = {name: {"err": None, "rerr": None, "ts": []} for name, _ in arms}
    keep = False
    try:
        data = _judge_like_input(m, 4242 + m, device=weights["w13"].device)
        ref = _ref(data, weights)
        for name, tv in arms:
            state["tvid"] = tv
            got = kernel_fn(data, state).float()
            torch.cuda.synchronize()
            res[name]["err"] = ((got - ref).norm() / ref.norm()).item()
            print(f"[abt] M={m} {name} rel={res[name]['err']:.3e}" + ("" if res[name]["err"] <= 0.01 else " WRONG"),
                  flush=True)
        if int(state["tctl"][TCTL_ERR].item()) or not res["tiny"]["err"] <= 0.01:
            _tiny_clean(state)
            return False
        for _ in range(3):
            for name, tv in arms:
                state["tvid"] = tv
                t, out = _time_graph(lambda: kernel_fn(data, state), flush, want_out=True)
                res[name]["ts"].append(t)
                res[name]["rerr"] = ((out.float() - ref).norm() / ref.norm()).item()
        t_old, t_new = min(res["old"]["ts"]), min(res["tiny"]["ts"])
        flags = int(state["tctl"][TCTL_ERR].item())
        print(f"[abt] M={m} old={t_old:.1f}us tiny={t_new:.1f}us ratio={t_old / t_new:.3f} "
              f"replay rel old={res['old']['rerr']:.1e} tiny={res['tiny']['rerr']:.1e}"
              + (f" timeout_bits={flags}" if flags else ""), flush=True)
        keep = flags == 0 and res["tiny"]["rerr"] <= 0.01 and t_new < 0.98 * t_old
        if flags or not res["tiny"]["rerr"] <= 0.01:
            _tiny_clean(state)
    except Exception as exc:
        print(f"[abt] M={m} FAILED: {exc}", flush=True)
        keep = False
    finally:
        state.pop("tvid", None)
    return keep

def _tiny_tests(weights, state, flush):

    good = {}
    for m, dist in ((1, "normal"), (4, "normal"), (8, "normal"), (16, "normal"), (32, "normal"),
                    (16, "skewed"), (32, "skewed")):
        verdict = _check_tiny(weights, state, m, dist)
        if verdict in ("timeout", "error"):
            print("[tiny] a wait timed out or a call failed: engine off, no timing", flush=True)
            state["tiny_at"] = {}
            return
        good[_tbucket(m)] = good.get(_tbucket(m), True) and verdict == "ok"
    tiny_at = {}
    for m in (1, 8, 16, 32):
        if good.get(m) and _abt(weights, state, flush, m):
            tiny_at[m] = True
    state["tiny_at"] = tiny_at
    print(f"[tiny] TINY={TINY!r} tiny_at={tiny_at}", flush=True)

_REF_CACHE = {}

def _cached_ref(weights, data, key):

    if key not in _REF_CACHE:
        _REF_CACHE[key] = _ref(data, weights)
    return _REF_CACHE[key]

def _check_wgs(weights, state, m, dist="normal"):

    verdict = "error"
    try:
        state.pop("vid", None)
        state["wvid"] = True
        data = _judge_like_input(m, 777 + m, dist=dist, device=weights["w13"].device)
        ref = _cached_ref(weights, data, (m, dist, 777 + m))
        errs = []
        for _ in range(2):
            got = kernel_fn(data, state).float()
            torch.cuda.synchronize()
            errs.append(((got - ref).norm() / ref.norm()).item())
        flags = int(state["wctl"][WCTL_ERR].item())
        verdict = "timeout" if flags else "ok" if all(e <= 0.01 for e in errs) else "wrong"
        print(f"[chk-wgs] M={m} {dist} rel={errs[0]:.3e} again={errs[1]:.3e}"
              + ("" if verdict == "ok" else " WRONG") + (f" timeout_bits={flags}" if flags else ""), flush=True)
        if verdict != "ok":
            _wgs_clean(state)
    except Exception as exc:
        print(f"[chk-wgs] M={m} {dist} FAILED: {exc}", flush=True)
    finally:
        state.pop("wvid", None)
    return verdict

def _abw(weights, state, flush, m):

    arms = (("base", False), ("wgs", True))
    res = {name: {"err": None, "rerr": None, "ts": []} for name, _ in arms}
    keep = False
    try:
        data = _judge_like_input(m, 4242 + m, device=weights["w13"].device)
        ref = _cached_ref(weights, data, (m, "normal", 4242 + m))
        for name, wv in arms:
            state["wvid"] = wv
            got = kernel_fn(data, state).float()
            torch.cuda.synchronize()
            res[name]["err"] = ((got - ref).norm() / ref.norm()).item()
            print(f"[abw] M={m} {name} rel={res[name]['err']:.3e}" + ("" if res[name]["err"] <= 0.01 else " WRONG"),
                  flush=True)
        if int(state["wctl"][WCTL_ERR].item()) or not res["wgs"]["err"] <= 0.01:
            _wgs_clean(state)
            return False
        for _ in range(3):
            for name, wv in arms:
                state["wvid"] = wv
                t, out = _time_graph(lambda: kernel_fn(data, state), flush, want_out=True)
                res[name]["ts"].append(t)
                res[name]["rerr"] = ((out.float() - ref).norm() / ref.norm()).item()
        t_old, t_new = min(res["base"]["ts"]), min(res["wgs"]["ts"])
        flags = int(state["wctl"][WCTL_ERR].item())
        print(f"[abw] M={m} base={t_old:.1f}us wgs={t_new:.1f}us ratio={t_old / t_new:.3f} "
              f"replay rel base={res['base']['rerr']:.1e} wgs={res['wgs']['rerr']:.1e}"
              + (f" timeout_bits={flags}" if flags else ""), flush=True)
        keep = flags == 0 and res["wgs"]["rerr"] <= 0.01 and t_new < 0.98 * t_old
        if flags or not res["wgs"]["rerr"] <= 0.01:
            _wgs_clean(state)
    except Exception as exc:
        print(f"[abw] M={m} FAILED: {exc}", flush=True)
        keep = False
    finally:
        state.pop("wvid", None)
    return keep

def _wgs_tests(weights, state, flush):

    good = {}
    for m, dist in ((33, "normal"), (64, "normal"), (128, "normal"), (128, "skewed"), (256, "normal"), (257, "normal")):
        verdict = _check_wgs(weights, state, m, dist)
        if verdict in ("timeout", "error"):
            print("[wgs] a wait timed out or a call failed: engine off, no timing", flush=True)
            state["wgs_at"] = {}
            return
        good[_wbucket(m)] = good.get(_wbucket(m), True) and verdict == "ok"
    wgs_at = {}
    for m in (128, 256):
        if good.get(m) and _abw(weights, state, flush, m):
            wgs_at[m] = True
    state["wgs_at"] = wgs_at
    print(f"[wgs] WGS={WGS!r} wgs_at={wgs_at}", flush=True)

def time_now():
    import time
    return time.time()

def _capture(fn):

    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    held = []
    with torch.cuda.graph(graph):
        held.append(fn())
    return graph, held[0]

def _replay_all(graphs, flush, reps):

    ts = {k: [] for k in graphs}
    for rep in range(reps):
        names = list(graphs) if rep % 2 == 0 else list(graphs)[::-1]
        for name in names:
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graphs[name].replay()
            b.record()
            torch.cuda.synchronize()
            ts[name].append(a.elapsed_time(b) * 1000)
    return {k: sorted(v)[len(v) // 2] for k, v in ts.items()}

def _check_w3(weights, state, arm, m, dist):

    errs = [float("nan"), float("nan")]
    verdict = "error"
    try:
        state.pop("vid", None)
        state["w3force"] = arm
        data = _judge_like_input(m, 777 + m, dist=dist, device=weights["w13"].device)
        ref = _cached_ref(weights, data, (m, dist, 777 + m))
        for i in range(2):
            got = kernel_fn(data, state).float()
            torch.cuda.synchronize()
            errs[i] = ((got - ref).norm() / ref.norm()).item()
        flags = int(state["w3ctl"][W3CTL_ERR].item())
        verdict = "timeout" if flags else "ok" if all(e <= 0.01 for e in errs) else "wrong"
        if verdict != "ok":
            _w3_clean(state)
    except Exception as exc:
        print(f"[chk-w3] arm={arm} M={m} {dist} FAILED: {str(exc)[:160]}", flush=True)
    finally:
        state.pop("w3force", None)
    return verdict, errs[0], errs[1]

def _abw3(weights, state, flush, m, arms):

    names = ["inc"] + list(arms)
    times = {n: [] for n in names}
    ok = set(arms)
    rels = {n: [] for n in names}
    try:
        for seed in (4242 + m, 5252 + m):
            data = _judge_like_input(m, seed, device=weights["w13"].device)
            graphs, outs = {}, {}
            for n in names:
                state["w3force"] = 0 if n == "inc" else n
                graphs[n], outs[n] = _capture(lambda: kernel_fn(data, state))
                if n != "inc" and int(state["w3ctl"][W3CTL_ERR].item()):
                    ok.discard(n)
                    _w3_clean(state)
            state.pop("w3force", None)
            med = _replay_all(graphs, flush, 15)

            ref = _cached_ref(weights, data, (m, "normal", seed)) if seed == 4242 + m else outs["inc"].float()
            for n in names:
                times[n].append(med[n])
                err = ((outs[n].float() - ref).norm() / ref.norm()).item()
                rels[n].append(err)
                if n != "inc" and not err <= 0.01:
                    ok.discard(n)
            if int(state["w3ctl"][W3CTL_ERR].item()):
                ok.clear()
                _w3_clean(state)
            del graphs
    except Exception as exc:
        print(f"[abw3] M={m} FAILED: {str(exc)[:160]}", flush=True)
        ok.clear()
    finally:
        state.pop("w3force", None)
    mean = {n: sum(v) / len(v) for n, v in times.items() if v}
    if "inc" in mean:
        for a in arms:
            if a in mean:
                print(f"[abw3] M={m} a={a} {W3_ARMS[a]} {mean[a]:.1f}us inc={mean['inc']:.1f}us r={mean['inc'] / mean[a]:.3f} "
                      f"rel={'/'.join(f'{e:.0e}' for e in rels[a])}" + ("" if a in ok else " BAD"), flush=True)
    return {"t": mean, "ok": ok}

def _w3_tests(weights, state, flush):

    if W3 is False or not state.get("wgs_ok"):
        return
    state["w3_at"] = {}
    state["w3_ok"] = False
    dev = weights["w13"].device
    state["w3ctl"] = torch.zeros(W3_CTL, dtype=torch.int32, device=dev)
    state["w3ss"] = torch.zeros(2 * WG_SSTRIDE, dtype=torch.float32, device=dev)
    state["w3probe"] = torch.zeros(WG_GMAX * W3_PROBE, dtype=torch.int64, device=dev)
    if time_now() - _PREP_T0 > W3_PROD_BUDGET:
        print("[w3] build skipped: over the prepare() time budget", flush=True)
        return
    t1 = time_now()
    ext = _build_w3()
    print(f"[prep] w3 build {time_now() - t1:.1f}s", flush=True)
    if ext is None:
        return
    info = {}
    for arm in W3_ARMS:
        try:
            info[arm] = [int(v) for v in ext.w3_init(arm)]
        except Exception as exc:
            print(f"[w3] arm {arm} cannot run: {str(exc)[:200]}", flush=True)
    if not info:
        return
    state["ext_w3"] = ext
    state["w3_ok"] = True
    arms = list(info)
    good = {a: {} for a in arms}
    dead = set()
    for a in arms:
        parts = []
        for m, dist in W3_CHECKS:
            verdict, e1, e2 = _check_w3(weights, state, a, m, dist)
            parts.append(f"{m}{'s' if dist == 'skewed' else ''}:{e1:.0e}/{e2:.0e}" + ("" if verdict == "ok" else f"!{verdict}"))
            b = _wbucket(m)
            good[a][b] = good[a].get(b, True) and verdict == "ok"
            if verdict in ("timeout", "error"):
                dead.add(a)
                break
        print(f"[chk-w3] a={a} {W3_ARMS[a]} " + " ".join(parts), flush=True)
    live = [a for a in arms if a not in dead]
    results = {}
    for m in (128, 256):
        results[m] = _abw3(weights, state, flush, m, live) if live else {"t": {}, "ok": set()}
    at = {}
    for m in (128, 256):
        r = results[m]
        best = None
        for a in live:
            t, tinc = r["t"].get(a), r["t"].get("inc")
            if t is None or tinc is None or a not in r["ok"] or not good[a].get(m, False):
                continue
            if info[a][0] != 1 or info[a][2] != 0:
                continue

            bar = 1.0 if (a == 6 and m == 256) else 0.98
            if t <= bar * tinc and (best is None or t < best[0]):
                best = (t, a)
        if best is not None:
            at[m] = best[1]
    state["w3_at"] = at
    labels = {128: "33-191", 256: "192+"}
    print("[w3] adopted " + "; ".join(
        f"{labels[m]}: " + (f"a={at[m]} {W3_ARMS[at[m]]} {results[m]['t']['inc']:.1f}->{results[m]['t'][at[m]]:.1f}us"
                            if m in at else "none") for m in (128, 256)), flush=True)

_NSEEDS = 2
_T3_CHECKS = ((1, "normal"), (4, "normal"), (8, "normal"), (16, "normal"), (32, "normal"), (16, "skewed"),
              (32, "skewed"))
_T3_LOADS = (1, 8, 16, 32)

def _worse(a, b):

    return b if (b != b or b > a) else a

def _t3_force(state, name):

    if name == "base":
        state.pop("t3force", None)
        state["tvid"] = True
    else:
        state.pop("tvid", None)
        state["t3force"] = name

def _t3_unforce(state):
    state.pop("t3force", None)
    state.pop("tvid", None)

def _t3_bits(state):

    bits = 0
    for key in ("tctl", "t3ctl"):
        if key in state:
            bits |= int(state[key][TCTL_ERR].item())
    return bits

def _t3_checks(weights, state, names):

    good = {}
    try:
        dev = weights["w13"].device
        datas = {key: _judge_like_input(key[0], 777 + key[0], dist=key[1], device=dev) for key in _T3_CHECKS}
        refs = {key: _ref(datas[key], weights) for key in _T3_CHECKS}
    except Exception as exc:
        print(f"[chk3] reference failed: {str(exc)[:120]}", flush=True)
        return {n: False for n in names}
    for name in names:
        errs = []
        ok, note = True, ""
        try:
            _t3_force(state, name)
            for key in _T3_CHECKS:
                pair = []
                for _ in range(2):
                    got = kernel_fn(datas[key], state).float()
                    torch.cuda.synchronize()
                    pair.append(((got - refs[key]).norm() / refs[key].norm()).item())
                errs.append(pair)
                if _t3_bits(state) or any(not (e <= 0.01) for e in pair):
                    break
            bits = _t3_bits(state)
            if bits:
                ok, note = False, f" timeout_bits={bits}"
            elif any(not (e <= 0.01) for pair in errs for e in pair):
                ok = False
        except Exception as exc:
            ok, note = False, f" FAILED: {str(exc)[:100]}"
        finally:
            _t3_unforce(state)
        if not ok:
            try:
                _tiny_clean(state)
            except Exception:
                pass
        first = " ".join(f"{key[0]}{key[1][0]}={pair[0]:.1e}" for key, pair in zip(_T3_CHECKS, errs))
        again = max((pair[1] for pair in errs), default=0.0)
        print(f"[chk3] {name} {'ok' if ok else 'WRONG'} {first} again<={again:.1e}{note}", flush=True)
        good[name] = ok
    return good

def _t3_arms_ab(weights, state, flush, m, names, rounds=5):

    res = {n: {"ok": True, "err": 0.0, "rerr": 0.0, "ts": []} for n in names}
    try:
        dev = weights["w13"].device
        datas = [_judge_like_input(m, 4242 + m + 1000 * s, device=dev) for s in range(_NSEEDS)]
        refs = [_ref(d, weights) for d in datas]
        for n in names:
            r = res[n]
            try:
                _t3_force(state, n)
                for d, ref in zip(datas, refs):
                    got = kernel_fn(d, state).float()
                    torch.cuda.synchronize()
                    r["err"] = _worse(r["err"], ((got - ref).norm() / ref.norm()).item())
                if _t3_bits(state):
                    r["ok"] = False
                    _tiny_clean(state)
            except Exception as exc:
                r["ok"] = False
                print(f"[ab3] M={m} {n} FAILED: {str(exc)[:100]}", flush=True)
                _tiny_clean(state)
        for rnd in range(rounds):
            k = rnd % len(names)
            for n in names[k:] + names[:k]:
                r = res[n]
                if not r["ok"]:
                    continue
                try:
                    _t3_force(state, n)
                    total = 0.0
                    for d, ref in zip(datas, refs):
                        t, out = _time_graph(lambda: kernel_fn(d, state), flush, reps=21, want_out=True)
                        r["rerr"] = _worse(r["rerr"], ((out.float() - ref).norm() / ref.norm()).item())
                        total += t
                    r["ts"].append(total)
                    if _t3_bits(state):
                        r["ok"] = False
                        _tiny_clean(state)
                except Exception as exc:
                    r["ok"] = False
                    print(f"[ab3] M={m} {n} FAILED in the replays: {str(exc)[:100]}", flush=True)
                    _tiny_clean(state)
    except Exception as exc:
        print(f"[ab3] M={m} FAILED: {str(exc)[:100]}", flush=True)
        for r in res.values():
            r["ok"] = False
    finally:
        _t3_unforce(state)
    return res

def _t3_stage(weights, state, flush):

    try:
        _t3_run(weights, state, flush)
    except Exception as exc:
        print(f"[t3] aborted: {str(exc)[:200]}", flush=True)
        state["t3_at"] = {}
        _t3_unforce(state)
        try:
            _tiny_clean(state)
        except Exception:
            pass
    at = state.get("t3_at") or {}
    print("[t3] adopted: " + " ".join(f"M{m}={at.get(m, '-')}" for m in _T3_LOADS)
          + f" | prepare {time.time() - _PREP_T0:.0f}s", flush=True)

def _t3_run(weights, state, flush):

    state["t3_at"] = {}
    if T3 is False or TINY != "auto":
        print("[t3] arms off", flush=True)
        return
    if not state.get("tiny_ok") or not state.get("tiny_at"):
        print("[t3] the engine is not adopted for any load, no arms", flush=True)
        return
    info = {}
    est = None
    for grp in _T3_BUILD_ORDER:

        need = (est if est is not None else 0.9 * _T_BUILD[0]) + 45.0
        if _budget_left() < need:
            print(f"[t3] group {grp} skipped: {_budget_left():.0f}s of prepare() left, it needs {need:.0f}s", flush=True)
            continue
        t_b = time.time()
        mod = _build_aux(f"t3{grp}", f"okc_moe_w4a16_t3{grp}", _T3_CPP, _t3_source(grp),
                         ["moe_t3", "t3_init", "t3_info"])
        took = time.time() - t_b
        est = 1.3 * took if est is None else max(est, 1.3 * took)
        if mod is None:
            continue
        try:
            mod.t3_init()
            for i, (name, args) in enumerate(_T3_GROUP_ARMS[grp]):
                err, regs, local, smem, per_sm, _sms = [int(v) for v in mod.t3_info(i).split()]
                ok = err == 0 and per_sm == 1
                info[name] = {"usable": ok, "adoptable": ok and local == 0}
                print(f"[launch] t3 {name} thr={(args[3] + 1) * 32} smem={smem} per_sm={per_sm} regs={regs} "
                      f"local={local}" + ("" if err == 0 else f" attr_err={err}"), flush=True)
            state["t3mod_" + grp] = mod
        except Exception as exc:
            print(f"[t3] group {grp} init failed: {str(exc)[:160]}", flush=True)
            for name, _ in _T3_GROUP_ARMS[grp]:
                info.pop(name, None)
            state.pop("t3mod_" + grp, None)
    if any(n in info for n in _T3_DQ7) and not _prep_dq7(weights, state):
        for n in _T3_DQ7:
            info.pop(n, None)
    names = [n for n in _T3_NAMES if n in info and info[n]["usable"]]
    if not names:
        print("[t3] no arm to test", flush=True)
        return
    if _budget_left() < 35:
        print(f"[t3] only {_budget_left():.0f}s of prepare() left: arms not tested", flush=True)
        return
    good = _t3_checks(weights, state, names)
    at = {}
    for m in _T3_LOADS:
        if not state["tiny_at"].get(m):
            continue
        cand = [n for n in names if good.get(n)]
        if not cand:
            break
        if _budget_left() < 25:
            print(f"[t3] stopping at M={m}: {_budget_left():.0f}s of prepare() left", flush=True)
            break
        res = _t3_arms_ab(weights, state, flush, m, ["base"] + cand)
        base = res["base"]
        if not base["ok"] or not base["ts"]:
            print(f"[ab3] M={m} the engine arm failed, no arms for this load", flush=True)
            continue
        tb = min(base["ts"])
        print(f"[ab3] M={m} base t={tb / _NSEEDS:.1f}us", flush=True)
        best = None
        for n in cand:
            r = res[n]
            if not r["ok"] or not r["ts"]:
                print(f"[ab3] M={m} {n} unusable", flush=True)
                continue
            ta = min(r["ts"])
            ratio = tb / ta
            paired = sorted(b / a for b, a in zip(base["ts"], r["ts"]))
            pmed = paired[len(paired) // 2]

            rbar, pbar = (1.0, 1.0) if n == "all" else (1.02, 1.01)
            take = (r["err"] <= 0.01 and r["rerr"] <= 0.01 and info[n]["adoptable"] and ratio >= rbar
                    and pmed >= pbar)
            print(f"[ab3] M={m} {n} rel={r['err']:.1e} rrel={r['rerr']:.1e} t={ta / _NSEEDS:.1f}us "
                  f"ratio={ratio:.3f} paired={pmed:.3f} adopt={int(take)}", flush=True)
            if take and (best is None or ratio > best[0]):
                best = (ratio, n)
        if best is not None:
            at[m] = best[1]
    state["t3_at"] = at
    _tiny_clean(state)

def _t3_finish(state):

    used = set((state.get("t3_at") or {}).values())
    if not any(n in _T3_DQ7 for n in used):
        for key in ("wa7", "wb7"):
            state.pop(key, None)
    for grp in _T3_GROUP_ARMS:
        if not any(_T3_ARMS[n][0] == grp for n in used):
            state.pop("t3mod_" + grp, None)

def _t3h_run(weights, state):

    if T3H is False:
        return
    at = dict(state.get("t3_at") or {})
    loads = [m for m in _T3_LOADS if at.get(m) == "all"]
    if not loads or "t3mod_x" not in state or "wa7" not in state:
        print("[h2] the all arm serves no load, arms not built", flush=True)
        return
    spent = time.time() - _PREP_T0
    need = _T_BUILD[0] + 15.0
    if spent + need > T3H_DEADLINE:
        print(f"[h2] skipped: {spent:.0f}s into prepare(), the arms need about {need:.0f}s", flush=True)
        return
    mod = _build_aux("t3h", "okc_moe_w4a16_t3h", _T3_CPP, _t3_source("h"), ["moe_t3", "t3_init", "t3_info"])
    if mod is None:
        return
    mod.t3_init()
    info = {}
    for i, (name, args) in enumerate(_T3_GROUP_ARMS["h"]):
        err, regs, local, smem, per_sm, _sms = [int(v) for v in mod.t3_info(i).split()]
        ok = err == 0 and per_sm == 1
        info[name] = {"usable": ok, "adoptable": ok and local == 0}
        print(f"[launch] t3 {name} thr={(args[3] + args[7]) * 32} smem={smem} per_sm={per_sm} regs={regs} "
              f"local={local}" + ("" if err == 0 else f" attr_err={err}"), flush=True)
    state["t3mod_h"] = mod
    names = [n for n, _ in _T3_GROUP_ARMS["h"] if info[n]["usable"]]
    if not names:
        print("[h2] no arm to test", flush=True)
        return
    if _budget_left() < 35:
        print(f"[h2] only {_budget_left():.0f}s of prepare() left: arms not tested", flush=True)
        return
    good = _t3_checks(weights, state, names)
    cand = [n for n in names if good.get(n)]
    if not cand:
        return
    flush = torch.empty(512 * 1024 * 1024 // 4, dtype=torch.float32, device=weights["w13"].device)
    try:
        for m in loads:
            if _budget_left() < 25:
                print(f"[h2] stopping at M={m}: {_budget_left():.0f}s of prepare() left", flush=True)
                break
            res = _t3_arms_ab(weights, state, flush, m, ["all"] + cand)
            ref = res["all"]
            if not ref["ok"] or not ref["ts"]:
                print(f"[ab3] M={m} the all arm failed, no change for this load", flush=True)
                continue
            tb = min(ref["ts"])
            print(f"[ab3] M={m} all t={tb / _NSEEDS:.1f}us", flush=True)
            best = None
            for n in cand:
                r = res[n]
                if not r["ok"] or not r["ts"]:
                    print(f"[ab3] M={m} {n} unusable", flush=True)
                    continue
                ta = min(r["ts"])
                ratio = tb / ta
                paired = sorted(b / a for b, a in zip(ref["ts"], r["ts"]))
                pmed = paired[len(paired) // 2]

                rbar, pbar = (1.0, 1.0) if n == "all+h2" else (1.02, 1.01)
                take = (r["err"] <= 0.01 and r["rerr"] <= 0.01 and info[n]["adoptable"] and ratio >= rbar
                        and pmed >= pbar)
                print(f"[ab3] M={m} {n} va rel={r['err']:.1e} rrel={r['rerr']:.1e} t={ta / _NSEEDS:.1f}us "
                      f"ratio={ratio:.3f} paired={pmed:.3f} adopt={int(take)}", flush=True)
                if take and (best is None or ta < best[0]):
                    best = (ta, n)
            if best is not None:
                at[m] = best[1]
    finally:
        del flush
    state["t3_at"] = at
    _tiny_clean(state)
    print("[h2] adopted: " + " ".join(f"M{m}={at.get(m, '-')}" for m in _T3_LOADS)
          + f" | prepare {time.time() - _PREP_T0:.0f}s", flush=True)

def _t3h_stage(weights, state):

    at0 = dict(state.get("t3_at") or {})
    try:
        _t3h_run(weights, state)
    except Exception as exc:
        print(f"[h2] aborted: {str(exc)[:200]}", flush=True)
        state["t3_at"] = at0
        _t3_unforce(state)
        try:
            _tiny_clean(state)
        except Exception:
            pass

def _route_stats(dev):

    mb = 28.31
    for name, bs in (("d1", 1), ("d16", 16), ("d32", 32), ("v8", 8), ("v128", 128), ("v256", 256)):
        touched, j8, j64, routes, top = 0.0, 0.0, 0.0, 0.0, [0.0] * 5
        for seed in range(8):
            ids = _judge_like_input(bs, 1000 + seed, device=dev)["topk_ids"].long().flatten()
            cnt = torch.bincount(ids[ids < 32], minlength=32).cpu().tolist()
            touched += sum(1 for c in cnt if c)
            routes += sum(cnt)
            j8 += sum((c + 7) // 8 for c in cnt)
            j64 += sum((c + 63) // 64 for c in cnt)
            for i, c in enumerate(sorted(cnt, reverse=True)[:5]):
                top[i] += c
        n = 8.0
        print(f"[route] {name} routes={routes / n:.0f} touched={touched / n:.1f} top5="
              + "/".join(f"{t / n:.0f}" for t in top)
              + f" jobs8={j8 / n:.1f} ({j8 / n * mb:.0f} MB) jobs64={j64 / n:.1f} ({j64 / n * mb:.0f} MB)"
              f" once={touched / n * mb:.0f} MB", flush=True)

def _self_test(weights, state):
    dev = weights["w13"].device
    flush = torch.empty(512 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
    probe = _judge_like_input(8, 5, device=dev)
    try:
        _time_graph(lambda: kernel_fn(probe, state), flush, reps=2)
        print("[pdl] graph capture with PDL ok", flush=True)
    except Exception as exc:
        print(f"[pdl] disabled: {exc}", flush=True)
        state["ext"].set_pdl(False)
        torch.cuda.synchronize()

    for m, dist in ((1, "normal"), (4, "normal"), (8, "normal"), (16, "normal"), (32, "normal"), (33, "normal"),
                    (128, "normal"), (128, "skewed"), (256, "normal"), (257, "normal")):
        _check(weights, state, m, dist)

    if state.get("tiny_ok"):
        try:
            _tiny_tests(weights, state, flush)
        except Exception as exc:
            print(f"[tiny] tests aborted: {exc}", flush=True)
            state["tiny_at"] = {}

    state["wgs_at"] = {}
    if state.get("wgs_ok"):
        try:
            _wgs_tests(weights, state, flush)
        except Exception as exc:
            print(f"[wgs] tests aborted: {exc}", flush=True)
            state["wgs_at"] = {}
        _REF_CACHE.clear()

    _ab(weights, state, flush, 256, 4, (3, 5))
    state.pop("vid", None)
    state.pop("tvid", None)
    state.pop("wvid", None)

    _t3_stage(weights, state, flush)

    state["w3_at"] = {}
    try:
        _w3_tests(weights, state, flush)
    except Exception as exc:
        print(f"[w3] tests aborted: {str(exc)[:200]}", flush=True)
        state["w3_at"] = {}
    state.pop("w3force", None)
    _REF_CACHE.clear()
    del flush

_PUB_MOD = [None]
_PUB_LOADS = {1: "1-4", 128: "33-191", 256: "192+"}

def _pub_bucket(m):
    if m <= 4:
        return 1
    if m <= 32:
        return None
    return 128 if m < 192 else 256

def _pub_module():
    if _PUB_MOD[0] is None:
        import types
        mod = types.ModuleType("okc_pub_moe_w4a16")
        exec(compile("\n".join(_PUB_LINES) + "\n", "pub_muse_moe_w4a16.py", "exec"), mod.__dict__)

        mod.TINY2_DEFINES, mod.MID_DEFINES = (), ()
        mod.DIAG, mod.DIAG_BW = False, False
        _PUB_MOD[0] = mod
    return _PUB_MOD[0]

def _pub_setup(weights, state, t0):
    state["pub_at"] = {}
    state["pubx_at"] = {}
    if time.time() - t0 > 210:
        print(f"[pub] skipped at {time.time() - t0:.0f}s", flush=True)
        return
    t1 = time.time()
    mod = _pub_module()
    modx = None
    try:
        modx = _pubx_module()
    except Exception as exc:
        print(f"[x2k] patch failed: {exc}", flush=True)
    xfut = None
    s6 = {}

    try:
        import concurrent.futures
        lo, cnt = mod.LOCAL_START, mod.LOCAL_EXPERTS
        prmt = mod.PRMT_SCALES and mod._scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
        sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
        builds = [tuple(mod._main_defines(sfx)) + sfx]
        if mod.TINY_DEFINES:
            builds.append(tuple(mod.TINY_DEFINES) + sfx)

        def build_x():
            try:
                modx._ext(tuple(modx._main_defines(sfx)) + sfx)
                return True
            except Exception as exc:
                print(f"[x2k] build failed: {str(exc)[-400:]}", flush=True)
                return False

        s6arms = []
        if prmt and modx is not None:
            try:
                s6arms = _sc6_plan(weights, mod, t0)
            except Exception as exc:
                print(f"[sc6] plan failed: {str(exc)[-300:]}", flush=True)

        def build_s6(arm, m6):
            try:
                m6._ext(tuple(m6._main_defines(sfx)) + sfx)
                return True
            except Exception as exc:
                print(f"[sc6] build failed arm={arm}: {str(exc)[-400:]}", flush=True)
                return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=3 + len(s6arms)) as ex:
            if modx is not None and prmt:
                xfut = ex.submit(build_x)
            for arm, m6 in s6arms:
                s6[arm] = ex.submit(build_s6, arm, m6)
            list(ex.map(mod._ext, builds))
        print(f"[pub] built {len(builds)} variants in {time.time() - t1:.1f}s", flush=True)
    except Exception as exc:
        print(f"[pub] parallel build failed: {exc}", flush=True)
    state["pub"] = mod.prepare(weights)
    torch.cuda.synchronize()
    print(f"[pub] prepare {time.time() - t1:.1f}s", flush=True)
    dev = weights["w13"].device
    good = True
    for m, dist in ((1, "normal"), (4, "normal"), (33, "normal"), (64, "normal"), (128, "normal"),
                    (128, "skewed"), (256, "normal"), (257, "normal")):
        data = _judge_like_input(m, 991 + m, dist=dist, device=dev)
        ref = _ref(data, weights)
        errs = []
        for _ in range(2):
            got = mod.kernel_fn(data, state["pub"]).float()
            errs.append(((got - ref).norm() / ref.norm()).item())
        ok = max(errs) <= 0.01
        good = good and ok
        print(f"[pub] chk M={m} {dist} rel={errs[0]:.1e}/{errs[1]:.1e}" + ("" if ok else " WRONG"), flush=True)
    if not good:
        return
    flush = torch.empty(512 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
    for m, label in _PUB_LOADS.items():
        tp, to = [], []
        for seed in (5101, 5102):
            data = _judge_like_input(m, seed + m, device=dev)
            ref = _ref(data, weights)
            state["pub_off"] = True
            own = lambda: kernel_fn(data, state)
            pub = lambda: mod.kernel_fn(data, state["pub"])
            for _ in range(3):
                to.append(_time_graph(own, flush, reps=9))
                tp.append(_time_graph(pub, flush, reps=9))
            state.pop("pub_off", None)
            got = mod.kernel_fn(data, state["pub"]).float()
            if ((got - ref).norm() / ref.norm()).item() > 0.01:
                good = False
        a, b = sorted(to)[len(to) // 2], sorted(tp)[len(tp) // 2]
        take = good and b <= a
        if take:
            state["pub_at"][m] = True
        print(f"[pub] ab M={m} own={a:.1f}us pub={b:.1f}us r={a / b:.3f} adopt={int(take)}", flush=True)
    print("[pub] serves " + (", ".join(_PUB_LOADS[m] for m in state["pub_at"]) or "nothing")
          + f" | prepare {time.time() - t0:.0f}s", flush=True)
    if xfut is not None and xfut.result() and state["pub_at"]:
        try:
            _pubx_setup(weights, state, mod, modx, flush, t0)
        except Exception as exc:
            print(f"[x2k] setup failed: {exc}", flush=True)
            state["pubx_at"] = {}
        if s6 and state.get("pubx_at"):
            try:
                _sc6_setup(weights, state, modx, flush, t0, s6)
            except Exception as exc:
                print(f"[sc6] setup failed: {str(exc)[-300:]}", flush=True)
                _sc6_drop(state)

def _pubx_setup(weights, state, mod, modx, flush, t0):

    import random
    dev = weights["w13"].device
    if time.time() - t0 > 250:
        print(f"[x2k] skipped at {time.time() - t0:.0f}s", flush=True)
        return
    ps = state["pub"]
    if not ps.get("sfx"):
        print("[x2k] skipped: the scale bytes rule out the WGS build", flush=True)
        return
    ps["scratch_x"] = mod._make_scratch(dev)
    stx = dict(ps)
    stx["scratch"] = ps["scratch_x"]
    good = True
    for m, dist in ((33, "normal"), (64, "normal"), (128, "normal"), (128, "skewed"), (256, "normal"), (257, "normal")):
        data = _judge_like_input(m, 1991 + m, dist=dist, device=dev)
        ref = _ref(data, weights)
        errs = []
        for _ in range(3):
            got = modx.kernel_fn(data, stx).float()
            errs.append(((got - ref).norm() / ref.norm()).item())
        ok = max(errs) <= 0.01
        good = good and ok
        print(f"[x2k] chk M={m} {dist} rel={errs[0]:.1e}/{errs[1]:.1e}/{errs[2]:.1e}" + ("" if ok else " WRONG"), flush=True)
    if not good:
        return
    for m, label in _PUB_LOADS.items():
        if m == 1 or m not in state["pub_at"]:
            continue
        ratio, aa, tb, tx = [], [], [], []
        for seed in range(6):
            data = _judge_like_input(m, 6100 + 17 * seed + m, device=dev)
            ref = _ref(data, weights)
            fns = {"base": lambda: mod.kernel_fn(data, ps), "aa": lambda: mod.kernel_fn(data, ps),
                   "x": lambda: modx.kernel_fn(data, stx)}
            names = list(fns)
            random.shuffle(names)
            graphs, outs = {}, {}
            for name in names:
                graphs[name], outs[name] = _capture(fns[name])
            for rep in range(26):
                random.shuffle(names)
                t = {}
                for name in names:
                    flush.sum()
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    graphs[name].replay()
                    b.record()
                    torch.cuda.synchronize()
                    t[name] = a.elapsed_time(b) * 1000
                if rep >= 2:
                    ratio.append(t["base"] / t["x"])
                    aa.append(t["base"] / t["aa"])
                    tb.append(t["base"])
                    tx.append(t["x"])
            if ((outs["x"].float() - ref).norm() / ref.norm()).item() > 0.01:
                good = False
            del graphs, outs
        med = lambda v: sorted(v)[len(v) // 2]
        r, r_aa = med(ratio), med(aa)
        take = good and r >= 1.004
        if take:
            state["pubx_at"][m] = True
        print(f"[x2k] ab M={m} base={med(tb):.1f}us x2k={med(tx):.1f}us r={r:.4f} aa={r_aa:.4f} n={len(ratio)} adopt={int(take)}",
              flush=True)
    print("[x2k] serves " + (", ".join(_PUB_LOADS[m] for m in state["pubx_at"]) or "nothing")
          + f" | prepare {time.time() - t0:.0f}s", flush=True)

_PUBX_MOD = [None]
_X2K_NT = 512
_X2K_G = 4
_X2K_MB = 2
_CHUNK_MAX = 384

def _x2k_rep(src, a, b):
    if src.count(a) != 1:
        raise RuntimeError(f"x2k patch anchor found {src.count(a)} times: {a[:60]!r}")
    return src.replace(a, b)

_X2K_EXPORT = r"""  {
    const int tkx = blockIdx.x * NT + tid;
    if (tkx < p.M) {
      int* pq = reinterpret_cast<int*>(p.ss) + tkx * 8;
      float* pw = p.ss1 + tkx * 8;
      int c = 0;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int q = S.pos[tkx * 8 + sl];
        if (q >= 0) { pq[c] = q; pw[c] = __ldg(p.topk_w + tkx * 8 + sl); ++c; }
      }
      for (; c < 8; ++c) pq[c] = -1;
    }
  }
  {
"""
_X2K_FINAL = r"""
__global__ void __launch_bounds__(OKC_K2NT, OKC_K2MB) okc_final(Params p) {
  constexpr int KT = OKC_K2NT, KW = KT / 32, V4 = HD / 4 / KT, G = OKC_K2G;
  static_assert((HD / 4) % KT == 0 && KW % 4 == 0 && 8 % G == 0, "final pass shape");
  __shared__ __align__(16) float red[8][KW];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, tk = blockIdx.x;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int4* pq4 = reinterpret_cast<const int4*>(p.ss) + tk * 2;
  const float4* pw4 = reinterpret_cast<const float4*>(p.ss1) + tk * 2;
  const int4 qa = __ldcg(pq4), qb = __ldcg(pq4 + 1);
  const float4 wa = __ldcg(pw4), wb = __ldcg(pw4 + 1);
  for (int i = blockIdx.x * KT + tid; i < JMAX * 16; i += gridDim.x * KT) {
    if (i < JMAX) { p.doneA[i] = 0; p.xready[i] = 0; }
    p.doneAs[i] = 0;
  }
  const int rowc[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
  const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
  int n = 0;
#pragma unroll
  for (int s = 0; s < 8; ++s) n += rowc[s] >= 0 ? 1 : 0;
  float acc[V4][4];
#pragma unroll
  for (int k = 0; k < V4; ++k) { acc[k][0] = acc[k][1] = acc[k][2] = acc[k][3] = 0.f; }
#pragma unroll
  for (int g = 0; g < 8 / G; ++g) {
    if (g * G >= n) break;
    float4 y[G][V4];
    float ps[G];
#pragma unroll
    for (int j = 0; j < G; ++j) {
      ps[j] = 0.f;
      if (g * G + j < n) {
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)rowc[g * G + j] * HD) + tid;
#pragma unroll
        for (int k = 0; k < V4; ++k) {
          y[j][k] = __ldcg(src + k * KT);
          ps[j] += y[j][k].x * y[j][k].x + y[j][k].y * y[j][k].y + y[j][k].z * y[j][k].z + y[j][k].w * y[j][k].w;
        }
      }
    }
#pragma unroll
    for (int j = 0; j < G; ++j)
      if (g * G + j < n) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ps[j] += __shfl_xor_sync(0xffffffffu, ps[j], o);
        if (lane == 0) red[g * G + j][warp] = ps[j];
      }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < G; ++j)
      if (g * G + j < n) {
        float tot = 0.f;
#pragma unroll
        for (int w4 = 0; w4 < KW / 4; ++w4) {
          const float4 t = *reinterpret_cast<const float4*>(&red[g * G + j][w4 * 4]);
          tot += t.x; tot += t.y; tot += t.z; tot += t.w;
        }
        const float r = wv[g * G + j] * rsqrtf(tot * (1.f / HD) + 1e-8f);
#pragma unroll
        for (int k = 0; k < V4; ++k) {
          acc[k][0] += r * y[j][k].x; acc[k][1] += r * y[j][k].y; acc[k][2] += r * y[j][k].z; acc[k][3] += r * y[j][k].w;
        }
      }
  }
#pragma unroll
  for (int k = 0; k < V4; ++k) {
    __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[k][0], acc[k][1]), v1 = __floats2bfloat162_rn(acc[k][2], acc[k][3]);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&v0);
    o.y = *reinterpret_cast<uint32_t*>(&v1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + (k * KT + tid) * 4) = o;
  }
}
"""
_X2K_LAUNCH = r"""  {
    cudaLaunchConfig_t c2 = {};
    c2.gridDim = dim3((unsigned)p.M);
    c2.blockDim = dim3(OKC_K2NT);
    c2.dynamicSmemBytes = 0;
    c2.stream = st;
    cudaLaunchAttribute a2[1];
    a2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a2[0].val.programmaticStreamSerializationAllowed = 1;
    c2.attrs = a2;
    c2.numAttrs = 1;
    cudaLaunchKernelEx(&c2, okc::okc_final, p);
  }
"""

def _x2k_source(src, nt=None, g=None, mb=None, pdl=True):

    nt, g, mb = nt or _X2K_NT, g or _X2K_G, mb or _X2K_MB

    a = ('  {\n'
         '    float* other = (S.gen & 1) ? p.ss : p.ss1;\n'
         '    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;\n')
    src = _x2k_rep(src, a, _X2K_EXPORT)

    a = "  CTA_SYNC();\n  if (tid == 0) {\n    int* bc = p.ctr + 4 + (S.gen & 1);"
    src = _x2k_rep(src, a, '  return;\n' + a)

    a = ("  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);\n"
         "  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);\n}")
    k2 = _X2K_LAUNCH if pdl else "  okc::okc_final<<<p.M, OKC_K2NT, 0, st>>>(p);\n"
    src = _x2k_rep(src, a, a[:-1] + k2 + "}")

    a = "void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }"
    src = _x2k_rep(src, a, "void okc_set_pdl(int64_t on) { (void)on; g_okc_pdl = 0; }")
    a = '}\n\n#include <torch/extension.h>'
    src = _x2k_rep(src, a, _X2K_FINAL + a)
    return (f"#ifndef OKC_K2NT\n#define OKC_K2NT {nt}\n#endif\n#ifndef OKC_K2G\n#define OKC_K2G {g}\n#endif\n"
            f"#ifndef OKC_K2MB\n#define OKC_K2MB {mb}\n#endif\n") + src

def _pubx_module(nt=None, g=None, mb=None, pdl=True, **_):

    default = nt is None and g is None and mb is None and pdl
    if default and _PUBX_MOD[0] is not None:
        return _PUBX_MOD[0]
    import types
    mod = types.ModuleType("okc_pubx_moe_w4a16")
    exec(compile("\n".join(_PUB_LINES) + "\n", "pubx_muse_moe_w4a16.py", "exec"), mod.__dict__)
    mod.CUDA_SRC = _x2k_source(mod.CUDA_SRC, nt, g, mb, pdl)

    mod.MAIN_DEFINES = tuple(mod.MAIN_DEFINES) + (
        "-DOKC_X2K=2", f"-DOKC_K2NT={nt or _X2K_NT}", f"-DOKC_K2G={g or _X2K_G}", f"-DOKC_K2MB={mb or _X2K_MB}"
    ) + (() if pdl else ("-DOKC_K2PDL=0",))
    mod.TINY_DEFINES, mod.TINY2_DEFINES, mod.MID_DEFINES = (), (), ()
    mod.DIAG, mod.DIAG_BW = False, False
    if default:
        _PUBX_MOD[0] = mod
    return mod

_PUB6_MODS = {}
_SC6_ARMS = ("x2k+sc6", "x2k+sc6+ce")
_SC6_KEY = {"x2k+sc6": "s6", "x2k+sc6+ce": "s6c"}
_SC6_START = 230.0
_SC6_STOP = 270.0
_SC6_MIN_R = 1.004
_SC6_CHECKS = ((33, "normal"), (64, "normal"), (128, "normal"), (128, "skewed"), (256, "normal"), (257, "normal"))

_SC6_DECODE = """#if OKC_SC6W
    uint32_t sgs[4];
    {
      const int tt = wp * 32 + lane;
      const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);
      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));
      const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;
      const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
      const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
      sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x60006000u;
      sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x60006000u;
    }
"""

_SC6_UNITC = """#define OKC_WGSU 80
#define OKC_WGSUB 70
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? OKC_WGSUB : OKC_WGSU; }
"""
_SC6_STAGE_AT_A = ("  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);\n"
                   "  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);\n")
_SC6_STAGE_AT_B = ('  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]), U = (uint32_t)wgs_unitc(pb), cu = 16u * cs + U;\n'
                   '  const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;\n'
                   '  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);\n'
                   '  return (lo << (9 - pb)) + (int)(un * 16u + st);\n')
_SC6_CTA_OF_A = ("  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * "
                 "(uint32_t)wgs_cost(pb, S.jC[j]);")
_SC6_CTA_OF_B = ("  const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]), "
                 "U = (uint32_t)wgs_unitc(pb);\n"
                 "  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + "
                 "((sj & 15u) + 1u) * cs;")

def _sc6_rep(src, a, b):
    n = src.count(a)
    if n != 1:
        raise RuntimeError(f"sc6 patch anchor found {n} times: {a[:70]!r}")
    return src.replace(a, b)

def _sc6_source(src, ce):

    src = _sc6_rep(src, "constexpr int WGS_PIECE = 9216;",
                   "constexpr int WGS_PIECE = OKC_SC6W ? 8960 : 9216;\n"
                   "constexpr int WGS_STG = OKC_SC6W ? 35840 : 36864;")

    a = ("      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;\n"
         "      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(smem_u32(bar)), "
         "\"r\"(UNIT_BYTES) : \"memory\");")
    src = _sc6_rep(src, a, a.replace("UNIT_BYTES", "WGS_STG"))
    a = '::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");'
    src = _sc6_rep(src, a, a.replace('"l"(src), "r"(UNIT_BYTES)', '"l"(src), "r"(WGS_STG)'))

    src = _sc6_rep(src, "const uint32_t k16c = 16u + p.zero;", "const uint32_t k16c = (OKC_SC6W ? 4u : 16u) + p.zero;")
    a = "    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);\n"
    src = _sc6_rep(src, a, _SC6_DECODE + "#else\n" + a + "#endif\n")
    a = "      const uint2 scg = scs;\n"
    src = _sc6_rep(src, a, "#if !OKC_SC6W\n" + a + "#endif\n")
    a = ("          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;\n"
         "          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;\n")
    src = _sc6_rep(src, a, "#if OKC_SC6W\n          const uint32_t sgp = sgs[js];\n#else\n" + a + "#endif\n")
    if ce:

        src = _sc6_rep(src, "#define OKC_WGSFCI 3", "#define OKC_WGSFCI 4")
        a = "__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {"
        src = _sc6_rep(src, a, _SC6_UNITC + a)
        src = _sc6_rep(src, "acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;",
                       "acc += ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + OKC_WGSU) << 5;")
        src = _sc6_rep(src, "accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;",
                       "accB += ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + OKC_WGSUB) << 4;")
        src = _sc6_rep(src, _SC6_STAGE_AT_A, _SC6_STAGE_AT_B)
        src = _sc6_rep(src, _SC6_CTA_OF_A, _SC6_CTA_OF_B)
    return "#ifndef OKC_SC6W\n#define OKC_SC6W 0\n#endif\n" + src

def _pub6_module(arm):

    if arm in _PUB6_MODS:
        return _PUB6_MODS[arm]
    import types
    ce = arm == _SC6_ARMS[1]
    mod = types.ModuleType("okc_pub6_moe_w4a16")
    exec(compile("\n".join(_PUB_LINES) + "\n", "pub6_muse_moe_w4a16.py", "exec"), mod.__dict__)
    mod.CUDA_SRC = _sc6_source(_x2k_source(mod.CUDA_SRC), ce)

    mod.MAIN_DEFINES = tuple(mod.MAIN_DEFINES) + (
        "-DOKC_X2K=2", f"-DOKC_K2NT={_X2K_NT}", f"-DOKC_K2G={_X2K_G}", f"-DOKC_K2MB={_X2K_MB}", "-DOKC_SC6W=1"
    ) + (("-DOKC_CEPI=1",) if ce else ())
    mod.TINY_DEFINES, mod.TINY2_DEFINES, mod.MID_DEFINES = (), (), ()
    mod.DIAG, mod.DIAG_BW = False, False
    _PUB6_MODS[arm] = mod
    return mod

def _sc6_ok(*sfs):

    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True

def _sc6_wgs(s):

    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()

def _sc6_convert(w):

    assert w.dtype == torch.uint8 and w.dim() == 1 and w.numel() % 9216 == 0
    t = w.view(-1, 9216)
    n = t.shape[0]
    out = torch.empty((n, 8960), dtype=torch.uint8, device=w.device)
    out[:, :8192] = t[:, :8192]
    for i in range(0, n, 8192):
        out[i:i + 8192, 8192:] = _sc6_wgs(t[i:i + 8192, 8192:].contiguous())
    return out.view(-1)

def _sc6_state(ps, arm):

    return {**ps, "w": ps["w"][:12] + ps["w6"], "scratch": ps["scratch_" + _SC6_KEY[arm]]}

def _sc6_drop(state):
    state["pub6_at"] = {}
    ps = state.get("pub") or {}
    for key in ("w6", "scratch_s6", "scratch_s6c"):
        ps.pop(key, None)

def _sc6_plan(weights, mod, t0):

    el = time.time() - t0
    if el > _SC6_START:
        print(f"[sc6] skipped at {el:.0f}s", flush=True)
        return []
    lo, cnt = mod.LOCAL_START, mod.LOCAL_EXPERTS
    if not _sc6_ok(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt]):
        print("[sc6] skipped: a scale byte is outside 0x40..0x7F", flush=True)
        return []
    arms = []
    for arm in _SC6_ARMS:
        try:
            arms.append((arm, _pub6_module(arm)))
        except Exception as exc:
            print(f"[sc6] arm={arm} skipped: {str(exc)[-300:]}", flush=True)
    print("[sc6] building " + (", ".join(a for a, _ in arms) or "nothing"), flush=True)
    return arms

def _sc6_setup(weights, state, modx, flush, t0, s6):

    import random
    dev = weights["w13"].device
    state["pub6_at"] = {}
    el = time.time() - t0
    if el > _SC6_START:
        print(f"[sc6] stage skipped at {el:.0f}s", flush=True)
        return
    ps = state["pub"]
    if not ps.get("sfx") or "scratch_x" not in ps:
        print("[sc6] skipped: no x2k state", flush=True)
        return
    arms = [arm for arm in _SC6_ARMS if arm in s6 and s6[arm].result()]
    if not arms:
        print("[sc6] skipped: no arm built", flush=True)
        return
    t1 = time.time()
    ps["w6"] = [_sc6_convert(ps["w"][12]), _sc6_convert(ps["w"][13])]
    torch.cuda.synchronize()
    nbytes = sum(int(t.numel()) for t in ps["w6"])
    print(f"[sc6] weight copy {nbytes} bytes ({nbytes / 2**20:.0f} MiB) in {time.time() - t1:.1f}s", flush=True)
    for arm in arms:
        ps["scratch_" + _SC6_KEY[arm]] = _PUB6_MODS[arm]._make_scratch(dev)
    stx = dict(ps)
    stx["scratch"] = ps["scratch_x"]
    good = {arm: True for arm in arms}
    for m, dist in _SC6_CHECKS:
        data = _judge_like_input(m, 2991 + m, dist=dist, device=dev)
        ref = _ref(data, weights)
        for arm in arms:
            if not good[arm]:
                continue
            errs = []
            try:
                for _ in range(3):
                    got = _PUB6_MODS[arm].kernel_fn(data, _sc6_state(ps, arm)).float()
                    errs.append(((got - ref).norm() / ref.norm()).item())
                ok = max(errs) <= 0.01
            except Exception as exc:
                ok = False
                print(f"[sc6] chk arm={arm} M={m} {dist} FAILED: {str(exc)[-200:]}", flush=True)
            good[arm] = ok
            print(f"[sc6] chk arm={arm} M={m} {dist} rel=" + "/".join(f"{e:.1e}" for e in errs) + ("" if ok else " WRONG"),
                  flush=True)
    med = lambda v: sorted(v)[len(v) // 2]
    for m, label in _PUB_LOADS.items():
        if m == 1 or m not in state["pubx_at"]:
            continue
        live = [arm for arm in arms if good[arm]]
        if not live:
            break
        el = time.time() - t0
        if el > _SC6_STOP:
            print(f"[sc6] ab stopped at {el:.0f}s", flush=True)
            break
        ratio = {arm: [] for arm in live}
        tarm = {arm: [] for arm in live}
        aa, tx = [], []
        right = {arm: True for arm in live}
        for seed in range(6):
            data = _judge_like_input(m, 7100 + 17 * seed + m, device=dev)
            ref = _ref(data, weights)
            fns = {"x": lambda: modx.kernel_fn(data, stx), "aa": lambda: modx.kernel_fn(data, stx)}
            for arm in live:
                fns[arm] = (lambda arm=arm: _PUB6_MODS[arm].kernel_fn(data, _sc6_state(ps, arm)))
            names = list(fns)
            random.shuffle(names)
            graphs, outs = {}, {}
            for name in names:
                graphs[name], outs[name] = _capture(fns[name])
            for rep in range(26):
                random.shuffle(names)
                t = {}
                for name in names:
                    flush.sum()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    graphs[name].replay()
                    e1.record()
                    torch.cuda.synchronize()
                    t[name] = e0.elapsed_time(e1) * 1000
                if rep >= 2:
                    aa.append(t["x"] / t["aa"])
                    tx.append(t["x"])
                    for arm in live:
                        ratio[arm].append(t["x"] / t[arm])
                        tarm[arm].append(t[arm])
            for arm in live:
                if not (((outs[arm].float() - ref).norm() / ref.norm()).item() <= 0.01):
                    right[arm] = False
            del graphs, outs
        r_aa = med(aa)
        best = None
        for arm in live:
            r = med(ratio[arm])
            take = right[arm] and r >= _SC6_MIN_R
            print(f"[sc6] ab M={m} arm={arm} r={r:.4f} aa={r_aa:.4f} x2k={med(tx):.1f}us arm_t={med(tarm[arm]):.1f}us "
                  f"n={len(ratio[arm])} right={int(right[arm])} adopt={int(take)}", flush=True)
            if take and (best is None or r > best[0]):
                best = (r, arm)
        if best is not None:
            state["pub6_at"][m] = best[1]
    used = set(state["pub6_at"].values())
    for arm in _SC6_ARMS:
        if arm not in used:
            ps.pop("scratch_" + _SC6_KEY[arm], None)
    if not used:
        ps.pop("w6", None)
    stx = None
    torch.cuda.empty_cache()
    print("[sc6] serves " + (", ".join(f"{_PUB_LOADS[m]}:{arm}" for m, arm in state["pub6_at"].items()) or "nothing (x2k serves)")
          + f" | prepare {time.time() - t0:.0f}s", flush=True)

def _scale_stats(weights):

    import math
    for name in ("w13_sf", "w2_sf"):
        sf = weights[name][LOCAL_START:LOCAL_START + LOCAL_COUNT].contiguous().view(torch.uint8)
        cnt = torch.bincount(sf.flatten().long(), minlength=256).double()
        p = cnt[cnt > 0] / cnt.sum()
        ent = float(-(p * p.log2()).sum())
        nz = (cnt > 0).nonzero().flatten().tolist()
        rows = sf.reshape(-1, 16, sf.shape[-1])
        span = (rows.amax(dim=(1, 2)).int() - rows.amin(dim=(1, 2)).int()).max().item()
        print(f"[sf] {name} distinct={len(nz)} min=0x{nz[0]:02x} max=0x{nz[-1]:02x} entropy={ent:.2f} bits "
              f"max16rowspan={span}", flush=True)

_PUB_LINES = [
    'from typing import TypedDict',
    '',
    'import torch',
    'from torch.utils.cpp_extension import load_inline',
    '',
    'class Weights(TypedDict):',
    '    w13: torch.Tensor',
    '    w13_sf: torch.Tensor',
    '    w13_gs: torch.Tensor',
    '    w2: torch.Tensor',
    '    w2_sf: torch.Tensor',
    '    w2_gs: torch.Tensor',
    '    post_norm_w: torch.Tensor',
    '',
    'class Config(TypedDict):',
    '    bs: int',
    '    d_hidden: int',
    '    d_expert: int',
    '    n_experts: int',
    '    local_start: int',
    '    local_count: int',
    '    top_k: int',
    '    sharding: str',
    '',
    'class Inputs(TypedDict):',
    '    hidden_states: torch.Tensor',
    '    topk_ids: torch.Tensor',
    '    topk_weights: torch.Tensor',
    '    config: Config',
    '',
    'HIDDEN = 4096',
    'TOP_K = 8',
    'N_EXPERTS_TOTAL = 256',
    'LOCAL_START = 0',
    'LOCAL_EXPERTS = 32',
    'SHARDING = "ep8"',
    '',
    'CHUNK_TOKENS = 384',
    'EMAX = CHUNK_TOKENS * TOP_K',
    'JMAX = 32 + EMAX // 64 + 8',
    '',
    'WGS_SLOTS = 160',
    'WGS_FIXW = 4096',
    'WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16',
    'WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)',
    '',
    'MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")',
    '',
    'TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2",',
    '                "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",',
    '                "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")',
    'TINY_MAX_M = 4',
    '',
    'TINY2_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0",',
    '                 "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",',
    '                 "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=1", "-DOKC_FINPF=1")',
    'TINY2_MAX_M = 8',
    '',
    'MID_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_SPLIT=1", "-DOKC_CPF=0",',
    '               "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0",',
    '               "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2",',
    '               "-DOKC_FINPF=1")',
    'MID_MAX_M = 16',
    '',
    'MAIN_NS = 3',
    '',
    'MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7",',
    '                         "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",',
    '                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0")',
    '',
    'PDL = False',
    '',
    'PRMT_SCALES = True',
    '',
    'DQ7 = True',
    '',
    'DIAG = False',
    'DIAG_VARIANTS = {}',
    'DIAG_BW = False',
    'DIAG_BW_MODES = (5, 8, 12, 16) + tuple(range(17, 25))',
    '',
    'ALT_SRCS = {}',
    '',
    '_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]',
    '',
    "CUDA_SRC = r'''",
    '#include <cuda_bf16.h>',
    '#include <type_traits>',
    '#include <cuda_runtime.h>',
    '#include <stdint.h>',
    '#define OKC_DEBUG 0',
    '#define OKC_USE_TMA 1',
    '#ifndef OKC_NACC',
    '#define OKC_NACC 2',
    '#endif',
    '#define OKC_RLOAD 1',
    '#define OKC_F1EARLY 1',
    '#define OKC_WGSFINSS 1',
    '#ifndef OKC_FINCOL',
    '#define OKC_FINCOL 1',
    '#endif',
    '#define OKC_WGMIN 9',
    '#define OKC_XPRE 1',
    '#define FAST1_ARCH 1',
    '#ifndef OKC_FAST1',
    '#define OKC_FAST1 3',
    '#endif',
    '#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)',
    '#ifndef OKC_CPFF',
    '#define OKC_CPFF 1',
    '#endif',
    '#ifndef OKC_FCOSTBB',
    '#define OKC_FCOSTBB OKC_FCOSTB',
    '#endif',
    '#define OKC_FCOSTSB OKC_FCOST',
    '#define OKC_DYN 1',
    '#ifndef OKC_DYNK',
    '#define OKC_DYNK 4',
    '#endif',
    '#define OKC_TDYN 0',
    '#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)',
    '#define OKC_FT_T 64',
    '#ifndef OKC_SPLIT',
    '#define OKC_SPLIT 0',
    '#endif',
    '#ifndef OKC_TINY',
    '#define OKC_TINY 0',
    '#endif',
    '#ifndef OKC_NW',
    '#define OKC_NW 8',
    '#endif',
    '#ifndef OKC_EARLYN',
    '#define OKC_EARLYN 1',
    '#endif',
    '#define OKC_BIGM 64',
    '#define OKC_XPF 0',
    '#ifndef OKC_CPF',
    '#define OKC_CPF 1',
    '#endif',
    '#define OKC_FATSTATIC 1',
    '#define OKC_FCOST 40',
    '#ifndef OKC_FCOSTB',
    '#define OKC_FCOSTB 40',
    '#endif',
    '#ifndef OKC_WS',
    '#define OKC_WS 0',
    '#endif',
    '#define OKC_WGSX 0',
    '#ifndef OKC_WGS',
    '#define OKC_WGS 0',
    '#endif',
    '#define SILU_DIV(a, b) __fdividef((a), (b))',
    '#ifndef OKC_UWARP',
    '#define OKC_UWARP 1',
    '#endif',
    '#if OKC_UWARP',
    '#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)',
    '#else',
    '#define WARP_IDX(t) ((t) >> 5)',
    '#endif',
    '#ifndef OKC_PRMTSC',
    '#define OKC_PRMTSC 0',
    '#endif',
    '#ifndef OKC_FINPF',
    '#define OKC_FINPF 0',
    '#endif',
    '#define OKC_WSNR 4',
    '#define OKC_NOLOAD 0',
    '',
    'namespace okc {',
    '',
    '#ifndef OKC_L2H',
    '#define OKC_L2H 1',
    '#endif',
    '#if OKC_L2H',
    '#define L2H_SUFFIX ".L2::cache_hint"',
    '#define L2H_OPERAND ", %4"',
    '#define L2H_ARG , "l"(0x12F0000000000000ull)',
    '__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {',
    '  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");',
    '}',
    '__device__ __forceinline__ void st_keep_f32(float* a, float v) {',
    '  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");',
    '}',
    '#else',
    '#define L2H_SUFFIX ""',
    '#define L2H_OPERAND ""',
    '#define L2H_ARG',
    '__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }',
    '__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }',
    '#endif',
    '',
    'constexpr int HD = 4096, ID = 4096;',
    'constexpr int NW = OKC_NW, NT = NW * 32;',
    'constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);',
    'constexpr int NRB = OKC_WS ? OKC_WSNR : 2;',
    '#if OKC_WS || OKC_WGS',
    '#define CTA_SYNC() asm volatile("bar.sync 1, %0;\\n" ::"n"(NT) : "memory")',
    '#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL) : "memory")',
    '#else',
    '#define CTA_SYNC() __syncthreads()',
    '#endif',
    'constexpr int NCH = 64 / NW;',
    '#define OKC_SKT 8',
    'constexpr int SK_T = OKC_SKT;',
    'constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;',
    'static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");',
    'constexpr int FT_T = OKC_FT_T;',
    'constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;',
    'constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;',
    'constexpr int RB_A_LOG = 9, RB_B_LOG = 8;',
    'static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");',
    'constexpr int BFLAG = 1 << 30;',
    '__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }',
    'static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");',
    'static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");',
    'constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;',
    'constexpr int KS = 256;',
    'constexpr int XP_FT = KS + 8;',
    'constexpr float TWO62 = 4.611686018427388e18f;',
    '',
    'struct Params {',
    '  const uint4* wA; const uint4* sA; const float* gsA;',
    '  const uint4* wB; const uint4* sB; const float* gsB;',
    '  const uint32_t* lut; const __nv_bfloat16* normw;',
    '  const unsigned char* wAf; const unsigned char* wBf;',
    '  const unsigned char* wAu; const unsigned char* wBu;',
    '  const unsigned char* wAn; const unsigned char* wBn;',
    '  const unsigned char* wAs; const unsigned char* wBs;',
    '  __nv_bfloat16* xA; __nv_bfloat16* xB;',
    '  int* xready;',
    '  int* doneAs;',
    '  uint32_t zero;',
    '  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;',
    '  int M, lo, nloc;',
    '  int* ctr;',
    '  int* doneA;',
    '  __nv_bfloat16* inter;',
    '  float* ybuf;',
    '  float* ss;',
    '  float* ss1;',
    '  __nv_bfloat16* out;',
    '  unsigned long long* dbg;',
    '};',
    '',
    'struct Smem {',
    '  uint32_t lut[256];',
    '#if !OKC_WGS',
    '  float red[NRB][NW][32][RED_W];',
    '#else',
    '  float red[1][1][1][RED_W];',
    '#endif',
    '#if OKC_WS',
    '  uint64_t wse[8], wsrf[8], wsre[8];',
    '  int wsr[4];',
    '#endif',
    '#if OKC_WGS',
    '  uint64_t bars[24];',
    '  int wglast[4];',
    '  int wcp[JMAX + 1];',
    '  int wcpB[JMAX + 1];',
    '  int jrow[JMAX + 1];',
    '  uint32_t wtot;',
    '  uint32_t wtotB;',
    '#else',
    '  uint64_t bars[12];',
    '#endif',
    '#if OKC_WGS',
    '  int wgr[4];',
    '#endif',
    '  int seq, fseq, preissued, preissuedB;',
    '  int fcnt[32];',
    '  void* xbuf_ptr;',
    '  int cnt[64], off[64];',
    '  int wc[NW][32];',
    '  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];',
    '  int njF, njS;',
    '  int gen;',
    '  float* ssp;',
    '  int uslot[8];',
    '  int dync[JMAX];',
    '  signed char eid[EMAX];',
    '  short ent[EMAX];',
    '  short pos[EMAX];',
    '};',
    '',
    '__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {',
    '  const int p = a * c;',
    '  int q = __float2int_rz((float)p * rG);',
    '  if (q * G > p) --q;',
    '  else if ((q + 1) * G <= p) ++q;',
    '  return q;',
    '}',
    '__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {',
    '  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));',
    '  return *reinterpret_cast<uint32_t*>(&r);',
    '}',
    '__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {',
    '  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));',
    '  return *reinterpret_cast<uint32_t*>(&r);',
    '}',
    '__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {',
    '  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));',
    '  return *reinterpret_cast<uint32_t*>(&r);',
    '}',
    '',
    '__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,',
    '                                         uint32_t b1) {',
    '  asm volatile(',
    '      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"',
    '      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])',
    '      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));',
    '}',
    '__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {',
    '  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);',
    '  int sz = valid ? 16 : 0;',
    '  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" ::"r"(s), "l"(gmem), "r"(sz));',
    '}',
    '__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\\n" ::); }',
    'template <int N>',
    '__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\\n" ::"n"(N)); }',
    '__device__ __forceinline__ unsigned long long gtimer() {',
    '  unsigned long long t;',
    '  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));',
    '  return t;',
    '}',
    '#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)',
    'extern __shared__ __align__(16) unsigned char smem_raw[];',
    '__device__ __forceinline__ float* ss_cur();',
    '__device__ __forceinline__ int ld_acquire(const int* p) {',
    '  int v;',
    '  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p));',
    '  return v;',
    '}',
    '',
    '__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {',
    '  constexpr uint32_t M = 0x81C081C0u;',
    '  r0 = q & M;',
    '  r1 = __funnelshift_r(q, q, 6) & M;',
    '  r2 = __funnelshift_r(q, q, 10) & M;',
    '  r1 = (q * 16u) & M;',
    '  r2 = __funnelshift_l(q, q, 10) & M;',
    '  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);',
    '  return;',
    '  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);',
    '}',
    '',
    '',
    '__device__ void early_issue(const Params& p, Smem& S);',
    '__device__ void route(const Params& p, Smem& S) {',
    '  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);',
    '  const int E = p.M * 8;',
    '  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;',
    '  const int i0 = warp * CH, i1 = min(E, i0 + CH);',
    '  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;',
    '#if OKC_RLOAD && OKC_WGS',
    '  {',
    '    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;',
    '    int4 ev[LPT];',
    '    const int E4 = E >> 2;',
    '#pragma unroll',
    '    for (int k = 0; k < LPT; ++k) {',
    '      const int i4 = tid + k * NT;',
    '      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);',
    '    }',
    '#pragma unroll',
    '    for (int k = 0; k < LPT; ++k) {',
    '      const int i4 = tid + k * NT;',
    '      if (i4 < E4) {',
    '        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};',
    '        char4 c;',
    '        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);',
    '        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);',
    '        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);',
    '        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);',
    '        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;',
    '      }',
    '    }',
    '  }',
    '#else',
    '#pragma unroll 8',
    '  for (int i = tid; i < E; i += NT) {',
    '    int e = __ldg(p.topk_ids + i) - p.lo;',
    '    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);',
    '  }',
    '#endif',
    '  CTA_SYNC();',
    '  for (int base = i0; base < i1; base += 32) {',
    '    const int i = base + lane;',
    '    const int e = (i < i1) ? (int)S.eid[i] : -1;',
    '    const unsigned peers = __match_any_sync(0xffffffffu, e);',
    '    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);',
    '  }',
    '  CTA_SYNC();',
    '  if (warp == 0) {',
    '    int c[NW];',
    '    int tot = 0;',
    '#pragma unroll',
    '    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }',
    '    int incl = tot;',
    '#pragma unroll',
    '    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }',
    '    int off = incl - tot;',
    '    S.cnt[lane] = tot;',
    '    S.off[lane] = off;',
    '    int o2 = off;',
    '#pragma unroll',
    '    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }',
    '#if OKC_SPLIT',
    '    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");',
    '    const int nfj = 0;',
    '    const int nsj = (tot + SK_T - 1) / SK_T;',
    '#else',
    '    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;',
    '    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;',
    '#endif',
    '    int fi = nfj, si = nsj;',
    '#pragma unroll',
    '    for (int d = 1; d < 32; d <<= 1) {',
    '      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);',
    '      if (lane >= d) { fi += v1; si += v2; }',
    '    }',
    '    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);',
    '    int fj = fi - nfj, sj = nfTot + si - nsj;',
    '    for (int q = 0; q < nfj; ++q) {',
    '      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);',
    '    }',
    '#if OKC_SPLIT',
    '    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }',
    '#else',
    '    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }',
    '#endif',
    '    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }',
    '    __syncwarp();',
    '#if !OKC_WGS',
    '    int pos = 0;',
    '    for (int key = FT_T / 8; key >= 1; --key) {',
    '      for (int f0 = 0; f0 < nfTot; f0 += 32) {',
    '        const int f = f0 + lane;',
    '        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;',
    '        const unsigned bal = __ballot_sync(0xffffffffu, m);',
    '        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;',
    '        pos += __popc(bal);',
    '      }',
    '    }',
    '#endif',
    '  }',
    '  CTA_SYNC();',
    '  early_issue(p, S);',
    '  for (int base = i0; base < i1; base += 32) {',
    '    const int i = base + lane;',
    '    const int e = (i < i1) ? (int)S.eid[i] : -1;',
    '    const unsigned peers = __match_any_sync(0xffffffffu, e);',
    '    if (e >= 0) {',
    '      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));',
    '      S.ent[q] = (short)i;',
    '      S.pos[i] = (short)q;',
    '    } else if (i < i1) {',
    '      S.pos[i] = -1;',
    '    }',
    '    __syncwarp();',
    '    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);',
    '    __syncwarp();',
    '  }',
    '  CTA_SYNC();',
    '}',
    '',
    '__device__ __forceinline__ float probe_q(float v) {',
    '  return v;',
    '}',
    '__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {',
    '#pragma unroll',
    '  for (int h = 0; h < 2; ++h) {',
    '    int tk = tok0 + h;',
    '    if (tk < ntok) {',
    '      float gt = r[h] * gsc, up = r[2 + h] * gsc;',
    '      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;',
    '      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));',
    '    }',
    '  }',
    '}',
    '__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,',
    '                                      float* sq) {',
    '  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);',
    '#pragma unroll',
    '  for (int h = 0; h < 2; ++h) {',
    '    int tk = tok0 + h;',
    '    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;',
    '    sq[h] = v0 * v0 + v1 * v1;',
    '    if (tk < ntok) {',
    '      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);',
    '      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);',
    '    }',
    '  }',
    '}',
    '__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {',
    '#pragma unroll',
    '  for (int h = 0; h < 2; ++h) {',
    '    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);',
    '    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);',
    '    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);',
    '  }',
    '  if (g == 0) {',
    '#pragma unroll',
    '    for (int h = 0; h < 2; ++h)',
    '      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);',
    '  }',
    '}',
    '',
    '',
    '',
    'constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;',
    '',
    '',
    '__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }',
    '#if OKC_PRMTSC',
    '#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)',
    '#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)',
    '#endif',
    '__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {',
    '  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(count));',
    '}',
    '__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {',
    '  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(smem_u32(bar)) : "memory");',
    '}',
    '__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {',
    '  asm volatile(',
    '      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"',
    '      ::"r"(smem_u32(bar)), "r"(parity) : "memory");',
    '}',
    '',
    'template <bool PB>',
    '__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {',
    '  const int rbs = PB ? RB_B : RB_A;',
    '  const int njF = S.njF;',
    '  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;',
    '  const size_t blk = (size_t)S.jE[j] * rbs + rb;',
    '  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;',
    '  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");',
    '  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"',
    '               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");',
    '}',
    '',
    'template <bool PB>',
    '__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {',
    '  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);',
    '}',
    '',
    'template <bool PB>',
    '__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,',
    '                                            uint4 (&x)[2 * NCH]) {',
    '  const int g = lane >> 2, t = lane & 3;',
    '  const int cnt = S.jC[j], st = S.jS[j];',
    '  {',
    '    const int r = g;',
    '    if (r < cnt) {',
    '      const __nv_bfloat16* row;',
    '      if (PB) row = p.inter + (size_t)(st + r) * ID;',
    '      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;',
    '      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);',
    '#pragma unroll',
    '      for (int c = 0; c < NCH; ++c) {',
    '        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);',
    '        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);',
    '      }',
    '    } else {',
    '#pragma unroll',
    '      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);',
    '    }',
    '  }',
    '}',
    '',
    'constexpr int X1P = 512 + 8;',
    'template <bool PB>',
    '__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,',
    '                                             __nv_bfloat16* x1s) {',
    '  const int cnt = S.jC[j], st = S.jS[j];',
    '  for (int i = lane; i < 8 * 64; i += 32) {',
    '    const int r = i >> 6, c = i & 63;',
    '    uint4 v = make_uint4(0, 0, 0, 0);',
    '    if (8 + r < cnt) {',
    '      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;',
    '      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;',
    '      v = PB ? __ldcg(src) : __ldg(src);',
    '    }',
    '    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;',
    '  }',
    '  __syncwarp();',
    '}',
    '',
    '#if SKDYN',
    'template <bool PB>',
    '__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,',
    '                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {',
    '  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);',
    '  const uint32_t k16 = 16u + p.zero;',
    '  (void)k16;',
    '  const int rbs = PB ? RB_B : RB_A;',
    '  const int njF = S.njF;',
    '  const int nU = v1 - v0;',
    '  const int rsh = PB ? RB_B_LOG : RB_A_LOG;',
    '  const int seq0 = seq;',
    '  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");',
    '  int preB = 0;',
    '  const bool cpf = OKC_CPF && !PB && cpf_ok;',
    '  const int v0B = cB0, nB = cBn;',
    '  const int pre = PB ? S.preissuedB : S.preissued;',
    '  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;',
    '  bool exh = poolBase >= nSall;',
    '  int* pctr = p.ctr + (PB ? 1 : 0);',
    '  auto take = [&]() -> int {',
    '    if (snext < v1) return snext++;',
    '    if (exh) return -1;',
    '    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);',
    '    const int v = poolBase + cl;',
    '    if (v >= nSall) { exh = true; pend = -2; return -1; }',
    '    pend = atomicAdd(pctr, 1);',
    '    if (!PB) {',
    '      const int jj = njF + (v >> rsh);',
    '      S.dync[jj] += 1;',
    '      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);',
    '    }',
    '    return v;',
    '  };',
    '  auto refill = [&](int sl) {',
    '    const int v = take();',
    '    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }',
    '    else if (cpf && preB < nB) {',
    '      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);',
    '      S.uslot[sl] = BFLAG | (v0B + preB);',
    '      ++preB;',
    '    } else {',
    '      S.uslot[sl] = -1;',
    '    }',
    '  };',
    '  if (tid == 0)',
    '    for (int i = pre; i < OKC_NS; ++i) {',
    '      const int sl = (seq0 + i) % OKC_NS;',
    '      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }',
    '      else refill(sl);',
    '    }',
    '  if (nU < OKC_NS) CTA_SYNC();',
    '  uint4 x0[2 * NCH];',
    '  int curj = -1;',
    '  bool two = false;',
    '  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;',
    '  float nwc0 = 0.f, nwc1 = 0.f;',
    '  const int egg = (tid & 31) >> 2;',
    '  if (PB && tid < 128) {',
    '    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);',
    '    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);',
    '    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));',
    '  }',
    '  int nproc = 0;',
    '  for (int i = 0;; ++i) {',
    '    int v;',
    '    if (i < nU) {',
    '      v = v0 + i;',
    '    } else {',
    '      v = S.uslot[(seq0 + i) % OKC_NS];',
    '      if (v < 0 || (!PB && (v & BFLAG))) break;',
    '      v &= ~BFLAG;',
    '    }',
    '    const int j = njF + (v >> rsh), rb = v & (rbs - 1);',
    '    float nwn0 = 0.f, nwn1 = 0.f;',
    '    int vn = -1;',
    '    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];',
    '    if (PB && tid < 128 && vn >= 0) {',
    '      const int rbq = (vn & ~BFLAG) & (rbs - 1);',
    '      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));',
    '    }',
    '    if (j != curj) {',
    '      curj = j;',
    '      two = (OKC_SKT > 8) && S.jC[j] > 8;',
    '      if (PB) {',
    '        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }',
    '        __syncwarp();',
    '      }',
    '      load_x_regs<PB>(p, S, j, lane, warp, x0);',
    '      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);',
    '    }',
    '    const int sl = (seq0 + i) % OKC_NS;',
    '    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);',
    '    mbar_wait(bars + sl, par);',
    '    const unsigned char* slot = ring + sl * UNIT_BYTES;',
    '#if OKC_NW == 16',
    '    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);',
    '    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);',
    '#else',
    '    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);',
    '#endif',
    '    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};',
    '    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);',
    '#pragma unroll',
    '    for (int c = 0; c < NCH; ++c) {',
    '      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);',
    '#if OKC_PRMTSC',
    '      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);',
    '      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);',
    '#define MULG(r) bmul2((r), sg)',
    '#define MULG8(r) bmul2((r), sg8)',
    '#else',
    '      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);',
    '      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];',
    '#define MULG(r) bmul2((r), sg)',
    '#define MULG8(r) bmul2((r), sg8)',
    '#endif',
    '      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};',
    '      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,',
    '                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};',
    '      if (!two) {',
    '#pragma unroll',
    '        for (int st = 0; st < 4; ++st) {',
    '          uint32_t r0, r1, r2, r3;',
    '          dq4(ww[st], r0, r1, r2, r3);',
    '          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);',
    '        }',
    '      } else {',
    '        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);',
    '        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);',
    '        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};',
    '#pragma unroll',
    '        for (int st = 0; st < 4; ++st) {',
    '          uint32_t r0, r1, r2, r3;',
    '          dq4(ww[st], r0, r1, r2, r3);',
    '          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);',
    '          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);',
    '          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);',
    '        }',
    '      }',
    '    }',
    '#undef MULG',
    '#undef MULG8',
    '    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }',
    '    float* rd = &S.red[i & 1][warp][lane][0];',
    '    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);',
    '    CTA_SYNC();',
    '    if (tid == 0) {',
    '      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }',
    '      else refill(sl);',
    '    }',
    '    if (tid < (two ? 128 : 64)) {',
    '      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;',
    '      const int gg = ln >> 2, tt = ln & 3;',
    '      float s0 = 0.f, s1 = 0.f;',
    '#pragma unroll',
    '      for (int ww = 0; ww < NW; ++ww) {',
    '        const float* q = &S.red[i & 1][ww][ln][nt * 4];',
    '        s0 += q[h];',
    '        s1 += q[2 + h];',
    '      }',
    '      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];',
    '      const int tk = nt * 8 + 2 * tt + h;',
    '      if (!PB) {',
    '        if (tk < cnt) {',
    '          const float gsc = p.gsA[ce] * TWO62;',
    '          const float gt = s0 * gsc, up = s1 * gsc;',
    '          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));',
    '        }',
    '      } else {',
    '        const float gsc = p.gsB[ce] * TWO62;',
    '        const int n0 = rb * 16 + gg;',
    '        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;',
    '        float sq = v0f * v0f + v1f * v1f;',
    '        if (tk < cnt) {',
    '          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);',
    '          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);',
    '        }',
    '        sq += __shfl_xor_sync(0xffffffffu, sq, 4);',
    '        sq += __shfl_xor_sync(0xffffffffu, sq, 8);',
    '        sq += __shfl_xor_sync(0xffffffffu, sq, 16);',
    '        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);',
    '      }',
    '    }',
    '    nwc0 = nwn0; nwc1 = nwn1;',
    '    ++nproc;',
    '  }',
    '  seq = seq0 + nproc;',
    '  if (!PB) {',
    '    __threadfence();',
    '    CTA_SYNC();',
    '    if (tid == 0) {',
    '      if (nU > 0) {',
    '        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);',
    '        for (int jj = jf; jj <= jl; ++jj) {',
    '          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);',
    '          atomicAdd(p.doneA + jj, b - a);',
    '        }',
    '      }',
    '      for (int jj = jdmin; jj <= jdmax; ++jj) {',
    '        const int k = S.dync[jj];',
    '        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }',
    '      }',
    '    }',
    '  }',
    '  if (!PB && tid == 0) S.preissuedB = preB;',
    '  if (PB && tid == 0) S.preissuedB = 0;',
    '  CTA_SYNC();',
    '}',
    '#else',
    'template <bool PB>',
    '__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,',
    '                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {',
    '  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);',
    '  const uint32_t k16 = 16u + p.zero;',
    '  (void)k16;',
    '  const int rbs = PB ? RB_B : RB_A;',
    '  const int njF = S.njF;',
    '  const int nU = v1 - v0;',
    '  if (nU <= 0) return;',
    '  const int seq0 = seq;',
    '  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");',
    '  int preB = 0;',
    '  const bool cpf = OKC_CPF && !PB && cpf_ok;',
    '  const int v0B = cB0, nB = cBn;',
    '  const int pre = PB ? S.preissuedB : S.preissued;',
    '  for (int i = pre; i < OKC_NS; ++i) {',
    '    const int sl = (seq0 + i) % OKC_NS;',
    '    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);',
    '    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }',
    '  }',
    '  uint4 x0[2 * NCH];',
    '  int curj = -1;',
    '  bool two = false;',
    '  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;',
    '  float nwc0 = 0.f, nwc1 = 0.f;',
    '  const int egg = (tid & 31) >> 2;',
    '  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }',
    '  for (int i = 0; i < nU; ++i) {',
    '    const int v = v0 + i;',
    '    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;',
    '    float nwn0 = 0.f, nwn1 = 0.f;',
    '    if (PB && tid < 128 && i + 1 < nU) {',
    '      const int rbq = (v + 1) % rbs;',
    '      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));',
    '    }',
    '    if (j != curj) {',
    '      curj = j;',
    '      two = (OKC_SKT > 8) && S.jC[j] > 8;',
    '      if (PB) {',
    '        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }',
    '        __syncwarp();',
    '      }',
    '      load_x_regs<PB>(p, S, j, lane, warp, x0);',
    '      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);',
    '    }',
    '    const int sl = (seq0 + i) % OKC_NS;',
    '    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);',
    '    mbar_wait(bars + sl, par);',
    '    const unsigned char* slot = ring + sl * UNIT_BYTES;',
    '    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);',
    '    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};',
    '    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};',
    '    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);',
    '#pragma unroll',
    '    for (int c = 0; c < NCH; ++c) {',
    '      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);',
    '#if OKC_PRMTSC',
    '      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);',
    '      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);',
    '#define MULG(r) bmul2((r), sg)',
    '#define MULG8(r) bmul2((r), sg8)',
    '#else',
    '      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);',
    '      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];',
    '#define MULG(r) bmul2((r), sg)',
    '#define MULG8(r) bmul2((r), sg8)',
    '#endif',
    '      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};',
    '      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,',
    '                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};',
    '      if (!two) {',
    '#pragma unroll',
    '        for (int st = 0; st < 4; ++st) {',
    '          uint32_t r0, r1, r2, r3;',
    '          dq4(ww[st], r0, r1, r2, r3);',
    '          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);',
    '        }',
    '      } else {',
    '        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);',
    '        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);',
    '        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};',
    '#pragma unroll',
    '        for (int st = 0; st < 4; ++st) {',
    '          uint32_t r0, r1, r2, r3;',
    '          dq4(ww[st], r0, r1, r2, r3);',
    '          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);',
    '          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);',
    '          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);',
    '        }',
    '      }',
    '    }',
    '#undef MULG',
    '#undef MULG8',
    '    if (!two) {',
    '#pragma unroll',
    '      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];',
    '    }',
    '    float* rd = &S.red[i & 1][warp][lane][0];',
    '    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);',
    '    CTA_SYNC();',
    '    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);',
    '    else if (cpf && i + OKC_NS - nU < nB) {',
    '      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);',
    '      ++preB;',
    '    }',
    '    if (tid < (two ? 128 : 64)) {',
    '      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;',
    '      const int gg = ln >> 2, tt = ln & 3;',
    '      float s0 = 0.f, s1 = 0.f;',
    '#pragma unroll',
    '      for (int ww = 0; ww < NW; ++ww) {',
    '        const float* q = &S.red[i & 1][ww][ln][nt * 4];',
    '        s0 += q[h];',
    '        s1 += q[2 + h];',
    '      }',
    '      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];',
    '      const int tk = nt * 8 + 2 * tt + h;',
    '      if (!PB) {',
    '        if (tk < cnt) {',
    '          const float gsc = p.gsA[ce] * TWO62;',
    '          const float gt = s0 * gsc, up = s1 * gsc;',
    '          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));',
    '        }',
    '      } else {',
    '        const float gsc = p.gsB[ce] * TWO62;',
    '        const int n0 = rb * 16 + gg;',
    '        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;',
    '        float sq = v0f * v0f + v1f * v1f;',
    '        if (tk < cnt) {',
    '          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);',
    '          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);',
    '        }',
    '        sq += __shfl_xor_sync(0xffffffffu, sq, 4);',
    '        sq += __shfl_xor_sync(0xffffffffu, sq, 8);',
    '        sq += __shfl_xor_sync(0xffffffffu, sq, 16);',
    '        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);',
    '      }',
    '    }',
    '    nwc0 = nwn0; nwc1 = nwn1;',
    '  }',
    '  seq = seq0 + nU;',
    '  if (!PB) {',
    '    __threadfence();',
    '    CTA_SYNC();',
    '    if (tid == 0) {',
    '      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;',
    '      for (int jj = jf; jj <= jl; ++jj) {',
    '        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);',
    '        atomicAdd(p.doneA + jj, b - a);',
    '      }',
    '    }',
    '  }',
    '  if (!PB && tid == 0) S.preissuedB = preB;',
    '  if (PB && tid == 0) S.preissuedB = 0;',
    '  CTA_SYNC();',
    '}',
    '#endif',
    '',
    'constexpr int NSF = OKC_NSF;',
    'template <bool PB>',
    '__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {',
    '  const int nub = PB ? UB_B : UB_A;',
    '  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;',
    '  if (threadIdx.x == 0) {',
    '    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");',
    '    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"',
    '                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");',
    '  }',
    '}',
    '',
    '__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {',
    '  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);',
    '}',
    '__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {',
    '  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);',
    '}',
    '__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }',
    '__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }',
    'template <int N>',
    '__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(N) : "memory"); }',
    'template <int NTT> struct WG;',
    'template <> struct WG<1> {',
    '  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {',
    '    asm volatile(',
    '        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"',
    '        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "',
    '        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\\n}\\n"',
    '        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])',
    '        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)',
    '        : "l"(desc));',
    '  }',
    '};',
    'template <> struct WG<2> {',
    '  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {',
    '    asm volatile(',
    '        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"',
    '        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "',
    '        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\\n}\\n"',
    '        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])',
    '        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)',
    '        : "l"(desc));',
    '  }',
    '};',
    'template <> struct WG<3> {',
    '  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {',
    '    asm volatile(',
    '        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"',
    '        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "',
    '        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\\n}\\n"',
    '        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])',
    '        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)',
    '        : "l"(desc));',
    '  }',
    '};',
    'template <> struct WG<4> {',
    '  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {',
    '    asm volatile(',
    '        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"',
    '        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "',
    '        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\\n}\\n"',
    '        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])',
    '        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)',
    '        : "l"(desc));',
    '  }',
    '};',
    'template <> struct WG<5> {',
    '  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {',
    '    asm volatile(',
    '        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"',
    '        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "',
    '        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\\n}\\n"',
    '        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])',
    '        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)',
    '        : "l"(desc));',
    '  }',
    '};',
    'template <> struct WG<6> {',
    '  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {',
    '    asm volatile(',
    '        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"',
    '        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "',
    '        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\\n}\\n"',
    '        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])',
    '        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)',
    '        : "l"(desc));',
    '  }',
    '};',
    'template <> struct WG<7> {',
    '  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {',
    '    asm volatile(',
    '        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"',
    '        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "',
    '        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\\n}\\n"',
    '        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])',
    '        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)',
    '        : "l"(desc));',
    '  }',
    '};',
    'template <> struct WG<8> {',
    '  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {',
    '    asm volatile(',
    '        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"',
    '        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "',
    '        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\\n}\\n"',
    '        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])',
    '        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)',
    '        : "l"(desc));',
    '  }',
    '};',
    '',
    'template <int NTT>',
    '__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,',
    '                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {',
    '  const int g = lane >> 2;',
    '  const uint32_t xb = smem_u32(xs);',
    '  uint32_t A[2][8][4];',
    '  uint32_t keep = 0;',
    '#pragma unroll',
    '  for (int cc = 0; cc < 4; ++cc) {',
    '    const int sb = cc & 1;',
    '    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);',
    '    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);',
    '    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);',
    '    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);',
    '#pragma unroll',
    '    for (int st = 0; st < 4; ++st) {',
    '      const uint32_t K92 = 0x6D806D80u;',
    '      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);',
    '      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);',
    '      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);',
    '      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);',
    '#define FMG0(r) bmul2((r), sg0)',
    '#define FMG80(r) bmul2((r), sg80)',
    '#define FMG1(r) bmul2((r), sg1)',
    '#define FMG81(r) bmul2((r), sg81)',
    '      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;',
    '      dq4((&w0.x)[st], r0, r1, r2, r3);',
    '      dq4((&w1.x)[st], q0, q1, q2, q3);',
    '      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);',
    '      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);',
    '      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);',
    '      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);',
    '#undef FMG0',
    '#undef FMG80',
    '#undef FMG1',
    '#undef FMG81',
    '    }',
    '    wg_fence();',
    '#pragma unroll',
    '    for (int st = 0; st < 4; ++st) {',
    '      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);',
    '      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);',
    '      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);',
    '    }',
    '    wg_commit();',
    '    if (cc >= 1) {',
    '      wg_wait<1>();',
    '#pragma unroll',
    '      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];',
    '    }',
    '  }',
    '  wg_wait<0>();',
    '#pragma unroll',
    '  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];',
    '  acc0[0][0] += __uint_as_float(keep & zero);',
    '}',
    '',
    'template <int NTT>',
    '__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,',
    '                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {',
    '  const int g = lane >> 2, t = lane & 3;',
    '  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);',
    '#if OKC_NW == 8',
    '  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);',
    '#endif',
    '#pragma unroll',
    '  for (int cc = 0; cc < 4; ++cc) {',
    '    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);',
    '#if OKC_NW == 8',
    '    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);',
    '#endif',
    '#if OKC_PRMTSC',
    '    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);',
    '#if OKC_NW == 8',
    '    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);',
    '#endif',
    '#else',
    '    const int sh = (cc & 1) * 16;',
    '    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;',
    '    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;',
    '    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];',
    '    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];',
    '#endif',
    '    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;',
    '#pragma unroll',
    '    for (int sp = 0; sp < 2; ++sp) {',
    '      uint32_t a0[2][4], a1[2][4];',
    '      (void)a1;',
    '#pragma unroll',
    '      for (int h = 0; h < 2; ++h) {',
    '        const int s2 = 2 * sp + h;',
    '        uint32_t r0, r1, r2, r3;',
    '        dq4((&w0.x)[s2], r0, r1, r2, r3);',
    '        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);',
    '#if OKC_NW == 8',
    '        dq4((&w1.x)[s2], r0, r1, r2, r3);',
    '        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);',
    '#endif',
    '      }',
    '#pragma unroll',
    '      for (int nt = 0; nt < NTT; ++nt) {',
    '        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);',
    '        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);',
    '#if OKC_NW == 8',
    '        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);',
    '#endif',
    '        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);',
    '#if OKC_NW == 8',
    '        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);',
    '#endif',
    '      }',
    '    }',
    '  }',
    '}',
    '',
    'template <bool PB, bool BIG>',
    '__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {',
    '  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);',
    '  const int g = lane >> 2, t = lane & 3;',
    '  int* ctr = p.ctr + (PB ? 1 : 0);',
    '  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);',
    '  uint64_t* fb = S.bars + 5;',
    '  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);',
    '  constexpr int NKS = HD / KS;',
    '  int u = blockIdx.x;',
    '  (void)ctr;',
    '  if (u >= nF) return;',
    '  constexpr int UBS = PB ? UB_B : UB_A;',
    '  (void)ubs;',
    '  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };',
    '  auto wait_A = [&](int j) {',
    '    if (PB) {',
    '      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }',
    '      CTA_SYNC();',
    '    }',
    '  };',
    '  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };',
    '  auto stage_x = [&](int j, int ks, int xsl) {',
    '    const int cnt = S.jC[j], st = S.jS[j];',
    '    const int ntl = (cnt + 7) >> 3;',
    '    const int nrow = ntl * 8;',
    '    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);',
    '    const int per = nrow * (KS / 8);',
    '    if (is_nat(j)) {',
    '      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);',
    '      for (int i = tid; i < per; i += NT) {',
    '        const int r = i >> 5, ch = i & 31;',
    '        const bool v = r < cnt;',
    '        const __nv_bfloat16* src;',
    '        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;',
    '        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;',
    '        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);',
    '      }',
    '    } else {',
    '      for (int i = tid; i < per; i += NT) {',
    '        int r = i / (KS / 8), c = i - r * (KS / 8);',
    '        bool v = r < cnt;',
    '        const __nv_bfloat16* src;',
    '        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;',
    '        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;',
    '        cp_async16(xs + r * XP_FT + c * 8, src, v);',
    '      }',
    '    }',
    '    cp_commit();',
    '  };',
    '  const __nv_bfloat16* xsrc[8];',
    '  uint32_t xdst[8];',
    '  uint32_t xval = 0;',
    '  int xn = 0;',
    '  auto prep_x = [&](int j) {',
    '    const int cnt = S.jC[j], st = S.jS[j];',
    '    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);',
    '    xval = 0;',
    '    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;',
    '#pragma unroll',
    '    for (int k = 0; k < 8; ++k) {',
    '      const int i = tid + k * NT;',
    '      const int r = i >> 5, c = i & 31;',
    '      const bool v = i < per && r < cnt;',
    '      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;',
    '      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;',
    '      xdst[k] = r * XP_FT + c * 8;',
    '      if (v) xval |= 1u << k;',
    '    }',
    '  };',
    '  auto stage_xp = [&](int ks, int xsl) {',
    '    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);',
    '#pragma unroll',
    '    for (int k = 0; k < 8; ++k)',
    '      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);',
    '    cp_commit();',
    '  };',
    '  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");',
    '  int f = S.fseq;',
    '  int xq = 0;',
    '  int j, ub;',
    '  job_of(u, j, ub);',
    '#pragma unroll',
    '  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));',
    '  wait_A(j);',
    '  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);',
    '  while (true) {',
    '    const int un = u + gridDim.x;',
    '    int jn = 0, ubn = 0;',
    '    if (un < nF) job_of(un, jn, ubn);',
    '    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];',
    '    const int ntile = (cnt + 7) >> 3;',
    '    const int ntc = ntile;',
    '    const bool nat = is_nat(j);',
    '    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;',
    '    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];',
    '#pragma unroll',
    '    for (int i = 0; i < FT_T / 8; ++i)',
    '#pragma unroll',
    '      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }',
    '    for (int ks = 0; ks < NKS; ++ks) {',
    '      if (OKC_XPRE) {',
    '        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);',
    '        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }',
    '        else cp_commit();',
    '      } else {',
    '        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);',
    '        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }',
    '        else cp_commit();',
    '      }',
    '      cp_wait<1>();',
    '      const int q = f + ks, sl = q % NSF;',
    '      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));',
    '      if (nat) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");',
    '      CTA_SYNC();',
    '      const unsigned char* slot = ring + sl * UNIT_BYTES;',
    '      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);',
    '      if (nat) {',
    '        switch (ntc) {',
    '          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;',
    '          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;',
    '          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;',
    '          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;',
    '          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;',
    '          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;',
    '          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;',
    '          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;',
    '        }',
    '      } else {',
    '        switch (ntc) {',
    '          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;',
    '          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;',
    '          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;',
    '          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;',
    '          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;',
    '          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;',
    '          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;',
    '          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;',
    '        }',
    '      }',
    '      CTA_SYNC();',
    '      ++xq;',
    '      const int kn = ks + NSF;',
    '      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);',
    '      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));',
    '    }',
    '    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;',
    '    if (!PB) {',
    '#pragma unroll',
    '      for (int nt = 0; nt < FT_T / 8; ++nt)',
    '        if (nt < ntile) {',
    '          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);',
    '#if OKC_NW == 8',
    '          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);',
    '#endif',
    '        }',
    '      __threadfence();',
    '      CTA_SYNC();',
    '      if (tid == 0) atomicAdd(p.doneA + j, 1);',
    '    } else {',
    '#pragma unroll',
    '      for (int nt = 0; nt < FT_T / 8; ++nt)',
    '        if (nt < ntile) {',
    '          float sq0[2], sq1[2];',
    '          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);',
    '#if OKC_NW == 8',
    '          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);',
    '          sq0[0] += sq1[0]; sq0[1] += sq1[1];',
    '#else',
    '          (void)sq1;',
    '#endif',
    '          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);',
    '        }',
    '    }',
    '    f += NKS;',
    '    if (un >= nF) break;',
    '    u = un; j = jn; ub = ubn;',
    '  }',
    '  cp_wait<0>();',
    '  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");',
    '  if (tid == 0) S.fseq = f;',
    '  CTA_SYNC();',
    '}',
    '',
    'template <bool PB>',
    '__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {',
    '  fat_stream<PB, false>(p, S, xbuf, nF, ubs);',
    '}',
    '',
    '',
    '',
    '__device__ void early_issue(const Params& p, Smem& S) {',
    '#if FAST1_ON || OKC_WGS',
    '  return;',
    '#endif',
    '  if (OKC_FATSTATIC && S.njF > 0) {',
    '    if (threadIdx.x == 0) S.preissued = 0;',
    '    return;',
    '  }',
    '  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);',
    '  const float rG = __fdividef(1.f, (float)gridDim.x);',
    '  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);',
    '  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);',
    '  const int n = min(OKC_EARLYN, v1 - v0);',
    '  if (threadIdx.x == NT - 32) {',
    '    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");',
    '    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }',
    '    S.preissued = n > 0 ? n : 0;',
    '  }',
    '}',
    '',
    '#if OKC_WS',
    'static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");',
    '#define OKC_WSRF 0',
    '__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);',
    'template <bool PB>',
    '__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {',
    '  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);',
    '  const uint32_t k16 = 16u + p.zero;',
    '  (void)k16;',
    '  const int rbs = PB ? RB_B : RB_A;',
    '  const int njF = S.njF;',
    '  const int nU = v1 - v0;',
    '  const int seq0 = seq;',
    '  uint4 x0[2 * NCH];',
    '  int curj = -1;',
    '  float lgs = 0.f;',
    '  uint32_t lnw0 = 0u, lnw1 = 0u;',
    '  for (int i = 0; i < nU; ++i) {',
    '    const int v = v0 + i;',
    '    const int j = njF + v / rbs;',
    '    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {',
    '      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);',
    '      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);',
    '      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);',
    '    }',
    '    if (j != curj) {',
    '      curj = j;',
    '      if (PB) {',
    '        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }',
    '        __syncwarp();',
    '      }',
    '      load_x_regs<PB>(p, S, j, lane, warp, x0);',
    '    }',
    '    const int q = seq0 + i;',
    '    const int sl = q % OKC_NS;',
    '    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));',
    '    const unsigned char* slot = ring + sl * UNIT_BYTES;',
    '    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);',
    '    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};',
    '    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};',
    '#pragma unroll',
    '    for (int c = 0; c < NCH; ++c) {',
    '      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);',
    '#if OKC_PRMTSC',
    '      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);',
    '      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);',
    '#else',
    '      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);',
    '      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];',
    '#endif',
    '      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};',
    '      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,',
    '                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};',
    '#pragma unroll',
    '      for (int st = 0; st < 4; ++st) {',
    '        uint32_t r0, r1, r2, r3;',
    '        dq4(ww[st], r0, r1, r2, r3);',
    '        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);',
    '      }',
    '    }',
    '#pragma unroll',
    '    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];',
    '    const int bb = q % NRB;',
    '    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));',
    '    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);',
    '    CTA_SYNC();',
    '    if (tid == 0) {',
    '      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);',
    '      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);',
    '      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);',
    '    }',
    '  }',
    '  if (PB && warp < OKC_WSBLK && warp < nU) {',
    '    const int ul = nU - 1 - warp;',
    '    const int q = seq0 + ul, bb = q % NRB;',
    '    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;',
    '    const int gg = lane >> 2, tt = lane & 3;',
    '    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);',
    '#pragma unroll',
    '    for (int w = 0; w < NW; ++w) {',
    '      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);',
    '      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;',
    '    }',
    '    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];',
    '    const int n0 = rb * 16 + gg;',
    '    const float gsc = lgs * TWO62;',
    '    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);',
    '#pragma unroll',
    '    for (int h = 0; h < 2; ++h) {',
    '      const int tk = 2 * tt + h;',
    '      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;',
    '      float sq = v0f * v0f + v1f * v1f;',
    '      if (tk < cnt) {',
    '        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);',
    '        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);',
    '      }',
    '      sq += __shfl_xor_sync(0xffffffffu, sq, 4);',
    '      sq += __shfl_xor_sync(0xffffffffu, sq, 8);',
    '      sq += __shfl_xor_sync(0xffffffffu, sq, 16);',
    '      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);',
    '    }',
    '  }',
    '  seq = seq0 + nU;',
    '}',
    '',
    '__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {',
    '  const int sl = q % OKC_NS;',
    '  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);',
    '  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);',
    '}',
    '',
    '__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {',
    '  const int lane = threadIdx.x & 31;',
    '  WS_JOIN();',
    '  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];',
    '  const int nA = a1 - a0, N = nA + (b1 - b0);',
    '  const int njF = S.njF;',
    '  if (lane == 0)',
    '    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);',
    '  const int gg = lane >> 2, tt = lane & 3;',
    '  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;',
    '  for (int q = 0; q < Nh; ++q) {',
    '    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {',
    '      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));',
    '      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);',
    '    }',
    '    const bool PB = q >= nA;',
    '    const int v = PB ? b0 + (q - nA) : a0 + q;',
    '    const int rbs = PB ? RB_B : RB_A;',
    '    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;',
    '    const int bb = q % NRB;',
    '    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));',
    '    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);',
    '#pragma unroll',
    '    for (int w = 0; w < NW; ++w) {',
    '      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);',
    '      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;',
    '    }',
    '    __syncwarp();',
    '    if (lane == 0) mbar_arrive1(S.wsre + bb);',
    '    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];',
    '    if (!PB) {',
    '      const float gsc = p.gsA[ce] * TWO62;',
    '#pragma unroll',
    '      for (int h = 0; h < 2; ++h) {',
    '        const int tk = 2 * tt + h;',
    '        if (tk < cnt) {',
    '          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;',
    '          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));',
    '        }',
    '      }',
    '      if (q == nA - 1) {',
    '        __threadfence();',
    '        __syncwarp();',
    '        if (lane == 0) {',
    '          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;',
    '          for (int jj = jf; jj <= jl; ++jj) {',
    '            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);',
    '            atomicAdd(p.doneA + jj, b - a);',
    '          }',
    '        }',
    '      }',
    '    } else {',
    '      const float gsc = p.gsB[ce] * TWO62;',
    '      const int n0 = rb * 16 + gg;',
    '      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);',
    '#pragma unroll',
    '      for (int h = 0; h < 2; ++h) {',
    '        const int tk = 2 * tt + h;',
    '        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;',
    '        float sq = v0f * v0f + v1f * v1f;',
    '        if (tk < cnt) {',
    '          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);',
    '          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);',
    '        }',
    '        sq += __shfl_xor_sync(0xffffffffu, sq, 4);',
    '        sq += __shfl_xor_sync(0xffffffffu, sq, 8);',
    '        sq += __shfl_xor_sync(0xffffffffu, sq, 16);',
    '        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);',
    '      }',
    '    }',
    '  }',
    '  __threadfence();',
    '  WS_JOIN();',
    '}',
    '#endif',
    '',
    'template <bool BIG, bool PB>',
    '__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {',
    '  const float rG = __fdividef(1.f, (float)G);',
    '  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;',
    '  auto fcost = [](long long k) -> long long {',
    '    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);',
    '    return k > 0 ? (long long)fc * k : 0;',
    '  };',
    '  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);',
    '  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;',
    '  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;',
    '  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };',
    '  const long long WG = W(G);',
    '  if (nF > 0 && WG > 0) {',
    '    const float sc = __fdividef((float)nS, (float)WG);',
    '    auto split = [&](int x) -> int {',
    '      if (x >= G) return nS;',
    '      const int v = __float2int_rz((float)W(x) * sc);',
    '      return v < nS ? v : nS;',
    '    };',
    '    v0 = split(c); v1 = split(c + 1);',
    '  } else {',
    '    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);',
    '  }',
    '}',
    '',
    '#if OKC_WGS',
    '#define OKC_WGSNX 3',
    'constexpr int WGS_NS = 3;',
    'constexpr int WGS_NX = OKC_WGSNX;',
    'constexpr int WGS_NT = FT_T / 8;',
    'constexpr int WGS_PIECE = 9216;',
    'constexpr int WGS_XS = WGS_NT * 4096;',
    'constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;',
    'static_assert(BX_E + WGS_NX <= 24, "WGS barriers");',
    'constexpr int WGS_SLOTS = 160;',
    'constexpr int WGS_FIXW = WGS_NT * 512;',
    'constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;',
    '__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {',
    '  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;',
    '}',
    '__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {',
    '  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;',
    '}',
    '#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207',
    '#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174',
    'constexpr unsigned long long wgs_pack8(const int (&c)[8]) {',
    '  unsigned long long r = 0;',
    '  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);',
    '  return r;',
    '}',
    'constexpr int WGS_CA[8] = {OKC_WGSA};',
    'constexpr int WGS_CB[8] = {OKC_WGSB};',
    'constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);',
    'static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");',
    '__device__ __forceinline__ int wgs_cost(int pb, int cnt) {',
    '  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);',
    '}',
    '#define OKC_WGSREORD 1',
    '#define OKC_GATHB 8',
    '#define OKC_WGSPR 1',
    '#define OKC_WGSDFIN 2',
    '#define OKC_WGSFCI 3',
    '#define OKC_WGSGS 2',
    '__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {',
    '  (void)tag;',
    '  mbar_wait(bar, parity);',
    '}',
    'template <int NTT> struct WGSMMA;',
    'template <> struct WGSMMA<1> {',
    '  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\\n"',
    '                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\\n"',
    '                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '};',
    'template <> struct WGSMMA<2> {',
    '  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\\n"',
    '                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\\n"',
    '                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '};',
    'template <> struct WGSMMA<3> {',
    '  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\\n"',
    '                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\\n"',
    '                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '};',
    'template <> struct WGSMMA<4> {',
    '  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\\n"',
    '                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\\n"',
    '                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '};',
    'template <> struct WGSMMA<5> {',
    '  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\\n"',
    '                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\\n"',
    '                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '};',
    'template <> struct WGSMMA<6> {',
    '  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\\n"',
    '                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\\n"',
    '                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '};',
    'template <> struct WGSMMA<7> {',
    '  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\\n"',
    '                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\\n"',
    '                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '};',
    'template <> struct WGSMMA<8> {',
    '  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\\n"',
    '                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {',
    '    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\\n"',
    '                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));',
    '  }',
    '};',
    '__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {',
    '  const int ue = ((g1 - 1) >> 4) << 4;',
    '  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;',
    '}',
    '__device__ void wgs_ranges(const Params& p, Smem& S);',
    '__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {',
    '  WS_JOIN();',
    '  if ((threadIdx.x & 31) != 0) return;',
    '  int ws = 0, n = 0;',
    '  uint32_t wph = 0;',
    '#pragma unroll 1',
    '  for (int pb = 0; pb < 2; ++pb) {',
    '    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);',
    '    const int ubl = pb ? 4 : 5;',
    '    const unsigned char* base = pb ? p.wBs : p.wAs;',
    '#pragma unroll 1',
    '    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {',
    '      if (gs == g1) gs = g0;',
    '      const int u = gs >> 4, st = gs & 15;',
    '      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);',
    '      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);',
    '      uint64_t* bar = S.bars + BW_F + ws;',
    '      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;',
    '      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");',
    '      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"',
    '                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");',
    '      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }',
    '    }',
    '  }',
    '}',
    'constexpr int WGS_XROWS = EMAX + 8 * JMAX;',
    '__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {',
    '  asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");',
    '  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);',
    '  __syncwarp();',
    '  WS_JOIN();',
    '  if ((threadIdx.x & 31) != 0) return;',
    '  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;',
    '  int xs = 0, n = 0;',
    '  uint32_t xph = 0;',
    '#pragma unroll 1',
    '  for (int pb = 0; pb < 2; ++pb) {',
    '    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);',
    '    const int ubl = pb ? 4 : 5;',
    '    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;',
    '    int curj = -1, npad = 8;',
    '    const __nv_bfloat16* jb = xsrc;',
    '#pragma unroll 1',
    '    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {',
    '      if (gs == g1) gs = g0;',
    '      const int u = gs >> 4, st = gs & 15;',
    '      const int j = u >> ubl;',
    '      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);',
    '      if (j != curj) {',
    '        curj = j;',
    '        npad = ((S.jC[j] + 7) >> 3) << 3;',
    '        jb = xsrc + (size_t)S.jrow[j] * HD;',
    '        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }',
    '      }',
    '      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }',
    '      uint64_t* bar = S.bars + BX_F + xs;',
    '      const uint32_t bytes = (uint32_t)npad * 512u;',
    '      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");',
    '      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"',
    '                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");',
    '      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }',
    '    }',
    '  }',
    '}',
    '__device__ void wgs_gather(const Params& p, Smem& S) {',
    '  const int tid = threadIdx.x, nj = S.njF + S.njS;',
    '  const int R = S.jrow[nj];',
    '  const float rG = __fdividef(1.f, (float)gridDim.x);',
    '  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);',
    '  int j = 0;',
    '  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");',
    '  constexpr int GB = OKC_GATHB;',
    '  for (int qb = q0; qb < q1; qb += GB) {',
    '    uint4 v[GB];',
    '    uint4* d[GB];',
    '#pragma unroll',
    '    for (int k = 0; k < GB; ++k) {',
    '      const int q = qb + k;',
    '      d[k] = nullptr;',
    '      if (q < q1) {',
    '        while (S.jrow[j + 1] <= q) ++j;',
    '        const int r = q - S.jrow[j], cnt = S.jC[j];',
    '        if (r < cnt) {',
    '          const int ntt = (cnt + 7) >> 3;',
    '          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));',
    '          {',
    '            const int G = tid & 31;',
    '            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)',
    '                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));',
    '            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));',
    '          }',
    '        }',
    '      }',
    '    }',
    '#pragma unroll',
    '    for (int k = 0; k < GB; ++k)',
    '      if (d[k]) *d[k] = v[k];',
    '  }',
    '  CTA_SYNC();',
    '  if (tid == 0) {',
    '    int jj = 0;',
    '    for (int q = q0; q < q1;) {',
    '      while (S.jrow[jj + 1] <= q) ++jj;',
    '      const int e = min(q1, S.jrow[jj + 1]);',
    '      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");',
    '      q = e;',
    '    }',
    '  }',
    '}',
    'struct WgsPend { int kind, u, slot, nst; };',
    'template <bool PB>',
    '__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {',
    '  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;',
    '  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];',
    '  if (!PB) {',
    '    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;',
    '    const float gsc = p.gsA[e] * TWO62;',
    '    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);',
    '#pragma unroll',
    '    for (int h = 0; h < 2; ++h) {',
    '      const int tk = nt * 8 + 2 * t + h;',
    '      if (tk < cnt) {',
    '        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;',
    '        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;',
    '        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),',
    '                     __float2bfloat16(probe_q(v)));',
    '      }',
    '    }',
    '  } else {',
    '    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;',
    '    const float gsc = p.gsB[e] * TWO62;',
    '    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;',
    '#pragma unroll',
    '    for (int h = 0; h < 2; ++h) {',
    '      const int tk = tok0 + h;',
    '      if (tk < cnt) {',
    '        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);',
    '        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);',
    '      }',
    '    }',
    '  }',
    '}',
    'template <bool PB>',
    '__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {',
    '  if (pd.kind == 0) return;',
    '  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;',
    '  constexpr int UBL = PB ? 4 : 5;',
    '  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);',
    '  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");',
    '  if (pd.kind == 1) {',
    '    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");',
    '    pd.kind = 0;',
    '    return;',
    '  }',
    '  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;',
    '  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;',
    '  if constexpr (DF) {',
    '  if (pd.kind == 2) {',
    '    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(fc), "r"(pd.nst) : "memory");',
    '    pd.kind = 0;',
    '    return;',
    '  }',
    '  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }',
    '  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");',
    '  pd.kind = 0;',
    '  } else {',
    '  if (wt == 0) {',
    '    int old;',
    '    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");',
    '    S.wglast[wg] = old + pd.nst == 16;',
    '  }',
    '  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");',
    '  const bool last = S.wglast[wg];',
    '  pd.kind = 0;',
    '  if (!last) return;',
    '  }',
    '  asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");',
    '  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;',
    '  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;',
    '  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {',
    '    float4 v[2];',
    '#pragma unroll',
    '    for (int k = 0; k < 2; ++k)',
    '      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));',
    '#pragma unroll',
    '    for (int k = 0; k < 2; ++k)',
    '      if (nt0 + k < ntt) {',
    '        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);',
    '        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};',
    '        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);',
    '      }',
    '  }',
    '  if (wt == 0) *fc = 0;',
    '  if (!PB) {',
    '    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");',
    '    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");',
    '  }',
    '}',
    'template <bool PB, int NTT>',
    '__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,',
    '                                        int& seq, WgsPend& pd) {',
    '  const int tid = threadIdx.x, lane = tid & 31;',
    '  const int warp = WARP_IDX(tid);',
    '  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;',
    '  constexpr int UBL = PB ? 4 : 5;',
    '  const uint32_t k16c = 16u + p.zero;',
    '  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);',
    '  float d[WGS_NT][4];',
    '  constexpr int GS = OKC_WGSGS;',
    '  uint32_t af[2][GS][4];',
    '  int prev = -1;',
    '  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);',
    '  const unsigned char* pc0 = ring + wg * WGS_PIECE;',
    '  auto stage = [&](auto first) {',
    '    constexpr bool FIRST = decltype(first)::value;',
    '    const int ws = seq % WGS_NS, xs = seq % WGS_NX;',
    '    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);',
    '    const unsigned char* pc = pc0 + ws * UNIT_BYTES;',
    '    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);',
    '    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));',
    '    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);',
    '    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);',
    '#pragma unroll',
    '    for (int lg = 0; lg < 4; ++lg) {',
    '      const uint4 cwg = cwn;',
    '      const uint2 scg = scs;',
    '      if (lg < 3) {',
    '        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);',
    '      } else if (lane == 0) {',
    '        mbar_arrive1(S.bars + BW_E + ws);',
    '      }',
    '#pragma unroll',
    '      for (int h = 0; h < 4 / GS; ++h) {',
    '        const int ci = lg * (4 / GS) + h;',
    '#pragma unroll',
    '        for (int jj = 0; jj < GS; ++jj) {',
    '          const int js = h * GS + jj;',
    '          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;',
    '          uint32_t r0, r1, r2, r3;',
    '          dq4(q, r0, r1, r2, r3);',
    '          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;',
    '          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;',
    '          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);',
    '          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);',
    '        }',
    '        wg_fence();',
    '#pragma unroll',
    '        for (int jj = 0; jj < GS; ++jj) {',
    '          if (FIRST && ci == 0 && jj == 0)',
    '            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);',
    '          else',
    '            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],',
    '                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));',
    '        }',
    '        wg_commit();',
    '        wg_wait<1>();',
    '        if (ci == 0) {',
    '          if (prev >= 0) {',
    '            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);',
    '            prev = -1;',
    '          }',
    '        }',
    '        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);',
    '      }',
    '    }',
    '    prev = xs;',
    '    ++seq;',
    '  };',
    '  stage(std::true_type{});',
    '#pragma unroll 1',
    '  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});',
    '  wg_wait<0>();',
    '  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);',
    '  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }',
    '  if (slot >= 0) {',
    '    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;',
    '#pragma unroll',
    '    for (int nt = 0; nt < NTT; ++nt)',
    '      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),',
    '                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");',
    '    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};',
    '    return;',
    '  }',
    '  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;',
    '#pragma unroll',
    '  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);',
    '  if (!PB) pd = WgsPend{1, u, -1, 0};',
    '}',
    'template <bool PB>',
    '__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {',
    '  constexpr int UBL = PB ? 4 : 5;',
    '  WgsPend pd{0, 0, 0, 0};',
    '#pragma unroll 1',
    '  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {',
    '    if (gs >= ge) {',
    '      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);',
    '      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;',
    '    }',
    '    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));',
    '    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));',
    '    const int ntt = (S.jC[u >> UBL] + 7) >> 3;',
    '    switch (ntt) {',
    '      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;',
    '      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;',
    '      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;',
    '      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;',
    '      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;',
    '      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;',
    '      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;',
    '      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;',
    '    }',
    '    gs += s1 - s0;',
    '  }',
    '  wgs_flush<PB>(p, S, pd);',
    '}',
    '__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {',
    '  uint32_t acc = 0, accB = 0;',
    '  for (int j = 0; j < nj; ++j) {',
    '    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;',
    '    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;',
    '    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;',
    '  }',
    '  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;',
    '  S.wtot = acc; S.wtotB = accB;',
    '}',
    '__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {',
    '  const int* pre = pb ? S.wcpB : S.wcp;',
    '  int lo = 0, hi = nj;',
    '  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }',
    '  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);',
    '  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);',
    '}',
    '__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {',
    '  const uint32_t tot = pb ? S.wtotB : S.wtot;',
    '  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);',
    '  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);',
    '}',
    '__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {',
    '  const int nj = S.njF + S.njS;',
    '  wgs_prefix(S, nj);',
    '  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);',
    '  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);',
    '}',
    '__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {',
    '  const uint32_t tot = pb ? S.wtotB : S.wtot;',
    '  const int j = s >> (9 - pb);',
    '  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);',
    '  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);',
    '  if (c > G - 1) c = G - 1;',
    '  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;',
    '  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;',
    '  return c;',
    '}',
    '#endif',
    '',
    'template <bool PB, bool BIG>',
    '__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {',
    '  const int njF = S.njF, njS = S.njS;',
    '  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;',
    '  const int nS = njS * rbs, nF = njF * ubs;',
    '#if OKC_TINY',
    '  if (nF > 0) __trap();',
    '#else',
    '  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }',
    '#endif',
    '  const int G = gridDim.x, c = blockIdx.x;',
    '  int v0, v1;',
    '  const int nSs = nS - dyn_pool(nS, G);',
    '  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);',
    '  int cB0 = 0, cBn = 0;',
    '  bool cpf = false;',
    '  if (!PB) {',
    '    const int nFB = njF * UB_B;',
    '    if (c >= nFB) {',
    '      int b1;',
    '      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);',
    '      cBn = b1 - cB0;',
    '      cpf = OKC_CPFF || njF == 0;',
    '    }',
    '  }',
    '#if OKC_WS',
    '  (void)cpf; (void)cBn;',
    '  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);',
    '#else',
    '  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,',
    '                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);',
    '#endif',
    '}',
    '',
    '__device__ __forceinline__ float* ss_cur() {',
    '#if OKC_WGS',
    '  unsigned long long v;',
    '  asm volatile("ld.volatile.shared.u64 %0, [%1];\\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));',
    '  return reinterpret_cast<float*>(v);',
    '#else',
    '  return reinterpret_cast<const Smem*>(smem_raw)->ssp;',
    '#endif',
    '}',
    'template <bool BIG>',
    '__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {',
    '  Smem& S = *reinterpret_cast<Smem*>(smem_raw);',
    '  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);',
    '  const int tid = threadIdx.x;',
    '  DBG(0);',
    '  asm volatile("griddepcontrol.wait;\\n" ::: "memory");',
    '#if OKC_WS',
    '  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }',
    '#endif',
    '#if OKC_WGS',
    '  if (tid >= NT) {',
    '    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));',
    '    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));',
    '    return;',
    '  }',
    '#endif',
    '#if FAST1_ON',
    '  if (tid >= NT - 32) {',
    '    const int ln = tid & 31;',
    '#if OKC_SPLIT',
    '    S.fcnt[ln] = 0;',
    '    __syncwarp();',
    '    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {',
    '      const int i = i0 + ln;',
    '      int e = -1;',
    '      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }',
    '      const unsigned peers = __match_any_sync(0xffffffffu, e);',
    '      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));',
    '    }',
    '    __syncwarp();',
    '    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;',
    '#pragma unroll',
    '    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }',
    '    const int njob = __shfl_sync(0xffffffffu, jincl, 31);',
    '    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);',
    '    const float rG1 = __fdividef(1.f, (float)gridDim.x);',
    '    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);',
    '    const int n1 = min(OKC_FAST1, v11 - v01);',
    '    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];',
    '#pragma unroll',
    '    for (int i = 0; i < OKC_FAST1; ++i) {',
    '      const int jj = (v01 + i) >> RB_A_LOG;',
    '      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;',
    '    }',
    '#elif OKC_F1EARLY',
    '    uint32_t m = 0;',
    '    const int E8 = p.M * 8;',
    '    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;',
    '    if (ln == 0) {',
    '      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);',
    '      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);',
    '      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }',
    '      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");',
    '    }',
    '    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }',
    '    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }',
    '    for (int i = ln + 64; i < E8; i += 32) {',
    '      const int e = __ldg(p.topk_ids + i) - p.lo;',
    '      if (e >= 0 && e < p.nloc) m |= 1u << e;',
    '    }',
    '    m = __reduce_or_sync(0xffffffffu, m);',
    '#endif',
    '    if (ln == 0) {',
    '#if OKC_SPLIT || !OKC_F1EARLY',
    '      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);',
    '      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);',
    '      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }',
    '      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");',
    '#endif',
    '#if OKC_SPLIT',
    '      const int v0 = v01, n = n1;',
    '#else',
    '      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);',
    '      const float rG = __fdividef(1.f, (float)gridDim.x);',
    '      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);',
    '      const int n = min(OKC_FAST1, v1 - v0);',
    '#endif',
    '      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");',
    '#if OKC_SPLIT',
    '#pragma unroll',
    '      for (int i = 0; i < OKC_FAST1; ++i) {',
    '        if (i >= n) break;',
    '        const int v = v0 + i;',
    '        const int e = fex[i];',
    '#else',
    '      for (int i = 0; i < n; ++i) {',
    '        const int v = v0 + i;',
    '        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);',
    '#endif',
    '        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;',
    '        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;',
    '        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");',
    '        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"',
    '                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");',
    '      }',
    '      S.preissued = n > 0 ? n : 0;',
    '    }',
    '  }',
    '#endif',
    '  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)',
    '    asm volatile("prefetch.global.L2 [%0];\\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));',
    '  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {',
    '    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;',
    '    uint32_t b;',
    '    if (ex == 15 && mt == 7) {',
    '      b = 0xFFFFu;',
    '    } else {',
    '      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);',
    '      v *= 0x1p64f;',
    '      b = __float_as_uint(sgn ? -v : v) >> 16;',
    '    }',
    '    S.lut[i] = b | (b << 16);',
    '  }',
    '  if (tid == 0) {',
    '#if !FAST1_ON',
    '#if OKC_WGS',
    '    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);',
    '#else',
    '    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);',
    '#endif',
    '    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");',
    '    S.preissued = 0;',
    '#endif',
    '    S.seq = 0;',
    '    S.fseq = 0;',
    '    S.preissuedB = 0;',
    '    S.xbuf_ptr = xbuf;',
    '    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);',
    '    S.gen = gen;',
    '    S.ssp = (gen & 1) ? p.ss1 : p.ss;',
    '  }',
    '#if SKDYN',
    '  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;',
    '#endif',
    '  route(p, S);',
    '#if OKC_WGS && OKC_WGSPR',
    '  __threadfence_block();',
    '  asm volatile("bar.arrive 7, %0;\\n" ::"n"(NT + 32) : "memory");',
    '#endif',
    '  DBG(1);',
    '  {',
    '    float* other = (S.gen & 1) ? p.ss : p.ss1;',
    '    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;',
    '    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;',
    '  }',
    '#if OKC_WS',
    '  if (tid == 0) {',
    '    const int G = gridDim.x, c = blockIdx.x;',
    '    const float rG = __fdividef(1.f, (float)G);',
    '    const int nA = S.njS * RB_A, nB = S.njS * RB_B;',
    '    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);',
    '    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);',
    '  }',
    '  WS_JOIN();',
    '#endif',
    '#if OKC_WGS',
    '  if (tid < 32) {',
    '    const int nj = S.njF + S.njS;',
    '    int carry = 0;',
    '    for (int j0 = 0; j0 < nj; j0 += 32) {',
    '      const int j = j0 + tid;',
    '      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;',
    '      int incl = v;',
    '#pragma unroll',
    '      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }',
    '      if (j < nj) S.jrow[j] = carry + incl - v;',
    '      carry += __shfl_sync(0xffffffffu, incl, 31);',
    '    }',
    '    if (tid == 0) S.jrow[nj] = carry;',
    '  }',
    '  CTA_SYNC();',
    '  wgs_gather(p, S);',
    '  DBG(7);',
    '  WS_JOIN();',
    '  DBG(6);',
    '  {',
    '    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);',
    '    int seq = 0;',
    '    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);',
    '    DBG(2);',
    '    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);',
    '    DBG(3);',
    '  }',
    '#else',
    '  run_phase<false, BIG>(p, S, xbuf);',
    '  DBG(2);',
    '  run_phase<true, BIG>(p, S, xbuf);',
    '  DBG(3);',
    '#endif',
    '#if OKC_WS',
    '  WS_JOIN();',
    '#endif',
    '  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");',
    '#if OKC_FINPF && OKC_FINCOL && !OKC_WGS',
    '  constexpr int FSEGP = HD / (NT * 4);',
    '  const int itp = blockIdx.x;',
    '  const bool hasp = itp < p.M * FSEGP;',
    '  const int tkp = hasp ? itp / FSEGP : 0;',
    '  int qvp[8];',
    '  float wvp[8];',
    '#pragma unroll',
    '  for (int s = 0; s < 8; ++s) {',
    '    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;',
    '    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;',
    '  }',
    '#endif',
    '  CTA_SYNC();',
    '  if (tid == 0) {',
    '    int* bc = p.ctr + 4 + (S.gen & 1);',
    '    __threadfence();',
    '    const int old = atomicAdd(bc, 1);',
    '    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);',
    '    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);',
    '  }',
    '  CTA_SYNC();',
    '  DBG(4);',
    '  {',
    '    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;',
    '    if (i0 < 2) p.ctr[i0] = 0;',
    '    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;',
    '#if OKC_WGS',
    '    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;',
    '    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;',
    '#endif',
    '  }',
    '#if OKC_WGS && OKC_WGSFINSS',
    '  {',
    '    static_assert(HD == NT * 8, "8 columns per thread");',
    '    float* red = reinterpret_cast<float*>(xbuf);',
    '    const int lane = tid & 31, warp = WARP_IDX(tid);',
    '    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {',
    '      int qv[8];',
    '#pragma unroll',
    '      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];',
    '      float ps[8];',
    '#pragma unroll',
    '      for (int sl = 0; sl < 8; ++sl) {',
    '        ps[sl] = 0.f;',
    '        if (qv[sl] >= 0) {',
    '          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;',
    '          const float4 a = __ldcg(src), b = __ldcg(src + 1);',
    '          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;',
    '        }',
    '      }',
    '#pragma unroll',
    '      for (int sl = 0; sl < 8; ++sl)',
    '        if (qv[sl] >= 0) {',
    '#pragma unroll',
    '          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);',
    '        }',
    '      if (lane == 0) {',
    '#pragma unroll',
    '        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];',
    '      }',
    '      CTA_SYNC();',
    '      if (tid < 8) {',
    '        float tsum = 0.f;',
    '        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];',
    '        red[NW * 8 + tid] = tsum;',
    '      }',
    '      CTA_SYNC();',
    '      float acc[8];',
    '#pragma unroll',
    '      for (int i = 0; i < 8; ++i) acc[i] = 0.f;',
    '#pragma unroll',
    '      for (int sl = 0; sl < 8; ++sl)',
    '        if (qv[sl] >= 0) {',
    '          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);',
    '          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;',
    '          const float4 a = __ldcg(src), b = __ldcg(src + 1);',
    '          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;',
    '          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;',
    '        }',
    '      uint4 o;',
    '      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);',
    '#pragma unroll',
    '      for (int i = 0; i < 4; ++i) {',
    '        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);',
    '        ow[i] = *reinterpret_cast<uint32_t*>(&v);',
    '      }',
    '      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;',
    '      CTA_SYNC();',
    '    }',
    '  }',
    '#elif OKC_FINCOL',
    '  constexpr int FSEG = HD / (NT * 4);',
    '  int it0 = blockIdx.x;',
    '  if (hasp) {',
    '    const int col = (itp % FSEG) * (NT * 4) + tid * 4;',
    '    float ssv[8];',
    '    float4 yv[8];',
    '#pragma unroll',
    '    for (int s = 0; s < 8; ++s) {',
    '      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;',
    '      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);',
    '    }',
    '    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);',
    '#pragma unroll',
    '    for (int s = 0; s < 8; ++s) {',
    '      if (qvp[s] >= 0) {',
    '        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);',
    '        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;',
    '      }',
    '    }',
    '    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);',
    '    uint2 o;',
    '    o.x = *reinterpret_cast<uint32_t*>(&o0);',
    '    o.y = *reinterpret_cast<uint32_t*>(&o1);',
    '    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;',
    '  }',
    '  it0 += gridDim.x;',
    '  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {',
    '    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;',
    '    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);',
    '#pragma unroll',
    '    for (int s = 0; s < 8; ++s) {',
    '      const int q = S.pos[tk * 8 + s];',
    '      if (q >= 0) {',
    '        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);',
    '        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));',
    '        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;',
    '      }',
    '    }',
    '    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);',
    '    uint2 o;',
    '    o.x = *reinterpret_cast<uint32_t*>(&o0);',
    '    o.y = *reinterpret_cast<uint32_t*>(&o1);',
    '    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;',
    '  }',
    '#else',
    '  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {',
    '    float acc[16];',
    '#pragma unroll',
    '    for (int i = 0; i < 16; ++i) acc[i] = 0.f;',
    '#pragma unroll',
    '    for (int s = 0; s < 8; ++s) {',
    '      const int q = S.pos[tk * 8 + s];',
    '      if (q >= 0) {',
    '        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);',
    '        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;',
    '#pragma unroll',
    '        for (int i = 0; i < 4; ++i) {',
    '          float4 v = __ldcg(src + i);',
    '          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;',
    '        }',
    '      }',
    '    }',
    '    uint4 o[2];',
    '    uint32_t* ow = reinterpret_cast<uint32_t*>(o);',
    '#pragma unroll',
    '    for (int i = 0; i < 8; ++i) {',
    '      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);',
    '      ow[i] = *reinterpret_cast<uint32_t*>(&v);',
    '    }',
    '    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);',
    '    dst[0] = o[0]; dst[1] = o[1];',
    '  }',
    '#endif',
    '  DBG(5);',
    '}',
    '',
    '}',
    '',
    '#include <torch/extension.h>',
    '#include <ATen/cuda/CUDAContext.h>',
    '',
    'static size_t okc_smem_bytes() {',
    '  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;',
    '#if OKC_WGS',
    '  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;',
    '#endif',
    '  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);',
    '  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;',
    '  return base + (xa > xb ? xa : xb);',
    '}',
    '',
    'static int g_okc_pdl = 0;',
    '',
    'void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }',
    '',
    'void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,',
    '             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {',
    '  okc::Params p;',
    '  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();',
    '  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();',
    '  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();',
    '  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();',
    '  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();',
    '  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }',
    '  else { p.wAn = p.wAf; p.wBn = p.wBf; }',
    '#if OKC_WGS',
    '  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");',
    '  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,',
    '              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");',
    '  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();',
    '#else',
    '  p.wAs = nullptr; p.wBs = nullptr;',
    '#endif',
    '  p.zero = 0;',
    '  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();',
    '  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;',
    '#if OKC_WGS && OKC_RLOAD',
    '  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");',
    '#endif',
    '  int* ib = (int*)scratch[0].data_ptr();',
    '  p.ctr = ib; p.doneA = ib + 8;',
    '  p.ss = (float*)scratch[1].data_ptr();',
    '  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");',
    '  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);',
    '  p.ybuf = p.ss + okc::EMAX;',
    '  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();',
    '#if OKC_WGS',
    '  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,',
    '              "OKC_WGS needs xA / xB after inter (scratch[2])");',
    '  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;',
    '  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;',
    '  p.xready = ib + 8 + 512;',
    '  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;',
    '#else',
    '  p.xA = p.xB = nullptr;',
    '  p.xready = nullptr;',
    '  p.doneAs = nullptr;',
    '#endif',
    '  p.out = (__nv_bfloat16*)out.data_ptr();',
    '  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;',
    '  static bool attr = false;',
    '  size_t sm = okc_smem_bytes();',
    '  if (!attr) {',
    '    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '    (void)e0; (void)e1;',
    '    attr = true;',
    '  }',
    '  cudaStream_t st = at::cuda::getCurrentCUDAStream();',
    '  if (g_okc_pdl) {',
    '    cudaLaunchConfig_t cfg = {};',
    '    cfg.gridDim = dim3((unsigned)grid);',
    '    cfg.blockDim = dim3(okc::NTL);',
    '    cfg.dynamicSmemBytes = sm;',
    '    cfg.stream = st;',
    '    cudaLaunchAttribute at[1];',
    '    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;',
    '    at[0].val.programmaticStreamSerializationAllowed = 1;',
    '    cfg.attrs = at;',
    '    cfg.numAttrs = 1;',
    '    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);',
    '    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);',
    '    return;',
    '  }',
    '  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);',
    '  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);',
    '}',
    '',
    '',
    "'''",
    '',
    "BW_SRC = r'''",
    '#include <cuda_runtime.h>',
    '#include <stdint.h>',
    '',
    'namespace bw {',
    '',
    '',
    '',
    '',
    '',
    '',
    'template <int NS>',
    '__global__ void __launch_bounds__(256, 1) tma_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {',
    '  extern __shared__ __align__(128) uint4 sm[];',
    '  __shared__ __align__(8) uint64_t full[NS];',
    '  const int tid = threadIdx.x;',
    '  constexpr int ST16 = 1024;',
    '  const size_t stages = n16 / ST16;',
    '  const size_t per = (stages + gridDim.x - 1) / gridDim.x;',
    '  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;',
    '  if (tid == 0) {',
    '    for (int k = 0; k < NS; ++k) {',
    '      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);',
    '      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\n" ::"r"(b));',
    '    }',
    '    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::);',
    '  }',
    '  __syncthreads();',
    '  auto issue = [&](size_t s, int slot) {',
    '    if (s < s1) {',
    '      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);',
    '      uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16);',
    '      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(b), "r"(16384));',
    '      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"',
    '                   ::"r"(d), "l"(src + s * ST16), "r"(16384), "r"(b) : "memory");',
    '    }',
    '  };',
    '  if (tid == 0)',
    '    for (int k = 0; k < NS; ++k) issue(s0 + k, k);',
    '  unsigned acc = 0;',
    '  for (size_t s = s0; s < s1; ++s) {',
    '    const int slot = (int)((s - s0) % NS);',
    '    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);',
    '    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);',
    '    asm volatile(',
    '        "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"',
    '        ::"r"(b), "r"(phase));',
    '    const uint4* st = sm + slot * ST16;',
    '#pragma unroll',
    '    for (int k = 0; k < 4; ++k) { uint4 v = st[k * 256 + tid]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }',
    '    __syncthreads();',
    '    if (tid == 0) issue(s + NS, slot);',
    '  }',
    '  if (acc == 0x12345678u) out[0] = acc;',
    '}',
    '',
    '',
    'template <int SB, int NS, int P, bool MIX>',
    '__global__ void __launch_bounds__(256) tma2_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {',
    '  extern __shared__ __align__(128) uint4 sm[];',
    '  __shared__ __align__(8) uint64_t full[NS];',
    '  const int tid = threadIdx.x;',
    '  constexpr int ST16 = SB / 16;',
    '  const size_t stages = n16 / ST16;',
    '  const size_t per = (stages + gridDim.x - 1) / gridDim.x;',
    '  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;',
    '  if (tid == 0) {',
    '    for (int k = 0; k < NS; ++k) {',
    '      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);',
    '      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(b), "r"(MIX ? 257 : 1));',
    '    }',
    '    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::);',
    '  }',
    '  __syncthreads();',
    '  auto issue = [&](size_t s, int slot) {',
    '    if (s < s1) {',
    '      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);',
    '      constexpr int TB = MIX ? SB / 2 : SB;',
    '      if (tid == 0) {',
    '        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(b), "r"(TB));',
    '        for (int k = 0; k < P; ++k) {',
    '          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + k * (TB / 16 / P));',
    '          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"',
    '                       ::"r"(d), "l"(src + s * ST16 + k * (TB / 16 / P)), "r"(TB / P), "r"(b) : "memory");',
    '        }',
    '      }',
    '      if (MIX) {',
    '        for (int i = tid; i < (SB - TB) / 16; i += 256) {',
    '          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + TB / 16 + i);',
    '          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" ::"r"(d), "l"(src + s * ST16 + TB / 16 + i));',
    '        }',
    '        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\\n" ::"r"(b) : "memory");',
    '      }',
    '    } else if (MIX) {',
    '      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);',
    '      (void)b;',
    '    }',
    '  };',
    '  for (int k = 0; k < NS; ++k) issue(s0 + k, k);',
    '  unsigned acc = 0;',
    '  for (size_t s = s0; s < s1; ++s) {',
    '    const int slot = (int)((s - s0) % NS);',
    '    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);',
    '    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);',
    '    asm volatile(',
    '        "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"',
    '        ::"r"(b), "r"(phase));',
    '    const uint4* st = sm + slot * ST16;',
    '    for (int k = tid; k < ST16; k += 256) { uint4 v = st[k]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }',
    '    __syncthreads();',
    '    issue(s + NS, slot);',
    '  }',
    '  if (acc == 0x12345678u) out[0] = acc;',
    '}',
    '',
    '',
    '',
    '}',
    '',
    '#include <torch/extension.h>',
    '#include <ATen/cuda/CUDAContext.h>',
    '',
    'void bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid) {',
    '  const uint4* p = (const uint4*)src.data_ptr();',
    '  size_t n16 = src.numel() * src.element_size() / 16;',
    '  unsigned* o = (unsigned*)out.data_ptr();',
    '  cudaStream_t st = at::cuda::getCurrentCUDAStream();',
    '  switch (mode) {',
    '    case 5: {',
    '      size_t sm = 6 * 16384;',
    '      cudaFuncSetAttribute(bw::tma_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma_kernel<6><<<(int)grid, 256, sm, st>>>(p, n16, o); break;',
    '    }',
    '    case 8: { constexpr int SB = 32768, NS = 4; size_t sm = (size_t)SB * NS;',
    '      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }',
    '    case 12: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;',
    '      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }',
    '    case 16: { constexpr int SB = 36864, NS = 5; size_t sm = (size_t)SB * NS;',
    '      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }',
    '    case 17: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;',
    '      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }',
    '    case 18: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;',
    '      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma2_kernel<SB, NS, 2, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }',
    '    case 19: { constexpr int SB = 36864, NS = 3; size_t sm = (size_t)SB * NS;',
    '      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }',
    '    case 20: { constexpr int SB = 32768, NS = 5; size_t sm = (size_t)SB * NS;',
    '      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }',
    '    case 21: { constexpr int SB = 16384, NS = 8; size_t sm = (size_t)SB * NS;',
    '      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }',
    '    case 22: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;',
    '      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }',
    '    case 23: { constexpr int SB = 16384, NS = 6; size_t sm = (size_t)SB * NS;',
    '      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }',
    '    case 24: { constexpr int SB = 36864, NS = 2; size_t sm = (size_t)SB * NS;',
    '      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);',
    '      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }',
    '  }',
    '}',
    '',
    "'''",
    '',
    "CPP_SRC = r'''",
    '#include <torch/extension.h>',
    'void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,',
    '             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);',
    'void okc_set_pdl(int64_t on);',
    "'''",
    '',
    '_EXTS = {}',
    '',
    'def _ext(defines=None):',
    '',
    '    defines = tuple(MAIN_DEFINES if defines is None else defines)',
    '    if DQ7 and "-DOKC_DQ7=1" not in defines:',
    '        defines = defines + ("-DOKC_DQ7=1",)',
    '    if defines not in _EXTS:',
    '        src = CUDA_SRC',
    '        defs = [d for d in defines if not d.startswith("@")]',
    '        if torch.cuda.get_device_capability()[0] < 9:',
    '',
    '            defs = [d for d in defs if not d.startswith("-DOKC_NS=") and not d.startswith("-DOKC_NSF=")]',
    '        for d in defines:',
    '            if d.startswith("@"):',
    '                src = ALT_SRCS[d[1:]]',
    '        major, minor = torch.cuda.get_device_capability()',
    '        arch = f"{major}{minor}" + ("a" if major == 9 else "")',
    '        tag = "_".join(d.replace("=", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"',
    '        _EXTS[defines] = load_inline(',
    '            name=f"okc_moe_w4a16_v216x_{tag}_sm{arch}",',
    '            cpp_sources=CPP_SRC,',
    '            cuda_sources=src,',
    '            functions=["okc_run", "okc_set_pdl"],',
    '            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",',
    '                               *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={MAIN_NS if major >= 9 else 1}"]),',
    '                               *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],',
    '            verbose=False,',
    '        )',
    '        _EXTS[defines].okc_set_pdl(1 if PDL else 0)',
    '    return _EXTS[defines]',
    '',
    'def _scales_prmt_exact(*sfs):',
    '',
    '    for sf in sfs:',
    '        b = sf.contiguous().view(torch.uint8)',
    '        if bool(((b < 0x08) | (b > 0x7E)).any()):',
    '            return False',
    '    return True',
    '',
    'def _stored_pos():',
    '',
    '    pos = {}',
    '    for R in range(4):',
    '        for up in range(2):',
    '            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}',
    '            for b, o in outb.items():',
    '                if DQ7:',
    '',
    '                    d = (0, 28, 22, 18 if b == 2 else 26)[R]',
    '                elif R == 0:',
    '                    d = 0',
    '                elif R == 1:',
    '                    d = 6',
    '                elif R == 2:',
    '                    d = 10',
    '                else:',
    '                    d = 4 if b == 0 else 28',
    '                pos[(R, up, b)] = (o + d) % 32',
    '    assert sorted(pos.values()) == list(range(32))',
    '    return pos',
    '',
    '_POS = _stored_pos()',
    '',
    'def _split_nibbles(codes, rows):',
    '',
    '    c = codes.index_select(0, rows)',
    '    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)',
    '    return nib, c.shape[0]',
    '',
    'def _scatter_code_bits(word, code, reg, up):',
    '',
    '    for b in range(4):',
    '        word |= ((code >> b) & 1) << _POS[(reg, up, b)]',
    '    return word',
    '',
    'def _pack_codes(codes, rows):',
    '',
    '    nib, R = _split_nibbles(codes, rows)',
    '    nb = R // 16',
    '    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)',
    '    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)',
    '    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)',
    '    for Rg, (h, j0) in enumerate(_REG_HJ):',
    '        for up in range(2):',
    '            code = n[..., h, j0 + up]',
    '            word = _scatter_code_bits(word, code, Rg, up)',
    '    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)',
    '    return word.contiguous().view(-1)',
    '',
    'def _pack_scales(sf, rows):',
    '',
    '    s = sf.view(torch.uint8).index_select(0, rows)',
    '    R = s.shape[0]',
    '    nb = R // 16',
    '    s = s.view(nb, 2, 8, 8, 8, 4)',
    '    s = s.permute(0, 3, 2, 5, 4, 1)',
    '    return s.contiguous().view(-1)',
    '',
    'def _fat_order(codes, scales):',
    '',
    '    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)',
    '    c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()',
    '    c = c.view(torch.uint8).view(nub, 16, 32768)',
    '    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)',
    '    return torch.cat([c, s], dim=2).contiguous().view(-1)',
    '',
    'def _unit_order(codes, scales):',
    '',
    '    nblk = codes.numel() // (8 * 8 * 32 * 4)',
    '    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)',
    '    s = scales.contiguous().view(nblk, 4096)',
    '    return torch.cat([c, s], dim=1).contiguous().view(-1)',
    '',
    'def _pack_codes_nat(codes, rows):',
    '',
    '    nib, R = _split_nibbles(codes, rows)',
    '    nb = R // 16',
    '    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)',
    '    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)',
    '    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)',
    '    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):',
    '        for up in range(2):',
    '            code = n[..., h, q, up]',
    '            word = _scatter_code_bits(word, code, Rg, up)',
    '    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)',
    '    return word.contiguous().view(-1)',
    '',
    'def _kperm_src():',
    '',
    '    p = torch.arange(256)',
    '    s, c = p >> 4, p & 15',
    '    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)',
    '    k = 16 * (4 * t + j) + 4 * lg + i',
    '    assert sorted(k.tolist()) == list(range(256))',
    '    return k',
    '',
    'def _kperm_codes(codes):',
    '',
    '    R, K = codes.shape[0], codes.shape[1] * 2',
    '    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)',
    '    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)',
    '    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()',
    '',
    'def _kperm_rows(rowsA):',
    '',
    '    r = rowsA.view(-1, 2, 8)',
    '    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)',
    '    P = torch.arange(gate.numel(), device=rowsA.device)',
    '    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]',
    '    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)',
    '',
    'def _wgs_copy(codes, sf, rows):',
    '',
    '    wn = _pack_codes_nat(_kperm_codes(codes), rows)',
    '    R = rows.numel()',
    '    nb, nub = R // 16, R // 256',
    '    w = wn.view(nb, 8, 8, 8, 4, 4)',
    '    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)',
    '    w = w.view(nub, 4, 4, 16, 4, 4, 32)',
    '    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()',
    '    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)',
    '    s = sf.view(torch.uint8).index_select(0, rows)',
    '    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)',
    '    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)',
    '    return torch.cat([cb, s], dim=3).contiguous().view(-1)',
    '',
    'def _main_defines(sfx):',
    '',
    '    if not sfx and "-DOKC_WGS=1" in tuple(MAIN_DEFINES):',
    '        return MAIN_FALLBACK_DEFINES',
    '    return MAIN_DEFINES',
    '',
    'def _wgs_on():',
    '',
    '    return any("-DOKC_WGS=1" in tuple(d) for d in (MAIN_DEFINES, TINY_DEFINES, TINY2_DEFINES, MID_DEFINES))',
    '',
    'def prepare(weights):',
    '',
    '    dev = weights["w13"].device',
    '    lo, cnt = LOCAL_START, LOCAL_EXPERTS',
    '    I = weights["w13"].shape[1] // 2',
    '    H = weights["w2"].shape[1]',
    '    assert I == HIDDEN and H == HIDDEN',
    '    assert weights["post_norm_w"].dtype == torch.bfloat16',
    '    assert weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32',
    '',
    '    rb = torch.arange(I // 8, device=dev)',
    '    g = torch.arange(8, device=dev)',
    '    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)',
    '    rowsB = torch.arange(H, device=dev)',
    '    wA, sA, wB, sB = [], [], [], []',
    '    for e in range(lo, lo + cnt):',
    '        wA.append(_pack_codes(weights["w13"][e], rowsA))',
    '        sA.append(_pack_scales(weights["w13_sf"][e], rowsA))',
    '        wB.append(_pack_codes(weights["w2"][e], rowsB))',
    '        sB.append(_pack_scales(weights["w2_sf"][e], rowsB))',
    '',
    '    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()',
    '           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF',
    '    lut = (lut | (lut << 16)).to(torch.int32)',
    '    state = {',
    '',
    '        "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),',
    '              torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),',
    '              lut.contiguous(), weights["post_norm_w"].contiguous(),',
    '              torch.cat([_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_fat_order(a, b) for a, b in zip(wB, sB)]),',
    '              torch.cat([_unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_unit_order(a, b) for a, b in zip(wB, sB)])],',
    '        "lo": lo, "cnt": cnt, "scratch": _make_scratch(dev),',
    '        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,',
    '    }',
    '    if _wgs_on():',
    '        state["w"].append(torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], _kperm_rows(rowsA)) for e in range(lo, lo + cnt)]))',
    '        state["w"].append(torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))',
    '    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])',
    '    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()',
    '    mods = [tuple(_main_defines(state["sfx"])) + state["sfx"]]',
    '    for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES):',
    '        if d and (state["sfx"] or "-DOKC_WGS=1" not in tuple(d)):',
    '            mods.append(tuple(d) + state["sfx"])',
    '    for d in mods:',
    '        _ext(d)',
    '    torch.cuda.synchronize()',
    '    if DIAG:',
    '        _diag(state, weights)',
    '    return state',
    '',
    'def _make_scratch(dev):',
    '',
    '    return [torch.zeros(8 + 1024 + EMAX, dtype=torch.int32, device=dev),',
    '            torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=dev),',
    '            torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev)]',
    '',
    'def kernel_fn(data, state):',
    '',
    '    cfg = data["config"]',
    '    x = data["hidden_states"].contiguous()',
    '    M = x.shape[0]',
    '    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]',
    '    ids = data["topk_ids"].to(torch.int32).contiguous()',
    '    if ids.data_ptr() & 15:',
    '        ids = ids.clone()',
    '    tw = data["topk_weights"].to(torch.float32).contiguous()',
    '    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)',
    '    sfx = state.get("sfx", ())',
    '    if TINY_DEFINES and M <= TINY_MAX_M:',
    '        ext = _ext(tuple(TINY_DEFINES) + sfx)',
    '    elif TINY2_DEFINES and M <= TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES)):',
    '        ext = _ext(tuple(TINY2_DEFINES) + sfx)',
    '    elif MID_DEFINES and M <= MID_MAX_M:',
    '        ext = _ext(tuple(MID_DEFINES) + sfx)',
    '    else:',
    '        ext = _ext(tuple(_main_defines(sfx)) + sfx)',
    '    for m0 in range(0, M, CHUNK_TOKENS):',
    '        m1 = min(M, m0 + CHUNK_TOKENS)',
    '        ext.okc_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],',
    '                    state["lo"], state["cnt"], state["grid"])',
    '    return out',
    '',
    'def _gen_input(bs, seed, dev):',
    '',
    '    gen = torch.Generator(device=dev).manual_seed(seed)',
    '    x = torch.randn((bs, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)',
    '    scores = torch.rand((bs, N_EXPERTS_TOTAL), generator=gen, device=dev)',
    '    z = torch.randn((N_EXPERTS_TOTAL,), generator=gen, device=dev)',
    '    u = torch.rand((N_EXPERTS_TOTAL,), generator=gen, device=dev).clamp(min=1e-12)',
    '    scores = scores + 0.03 * z / (-u.log()).sqrt()',
    '    routed = scores.topk(TOP_K, dim=-1)',
    '    ids = routed.indices',
    '    pairs = torch.bincount((ids // LOCAL_EXPERTS).flatten(), minlength=TOP_K)',
    '    ids = (ids - LOCAL_EXPERTS * pairs.argmax()) % N_EXPERTS_TOTAL',
    '    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),',
    '            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),',
    '            "config": {"bs": bs, "d_hidden": HIDDEN, "d_expert": HIDDEN, "n_experts": N_EXPERTS_TOTAL, "local_start": LOCAL_START,',
    '                       "local_count": LOCAL_EXPERTS, "top_k": TOP_K, "sharding": SHARDING}}',
    '',
    'def _time_graph(fn, reps=40):',
    '',
    '    dev = torch.device("cuda")',
    '    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)',
    '    s = torch.cuda.Stream()',
    '    s.wait_stream(torch.cuda.current_stream())',
    '    with torch.cuda.stream(s):',
    '        for _ in range(3):',
    '            fn()',
    '    torch.cuda.current_stream().wait_stream(s)',
    '    g = torch.cuda.CUDAGraph()',
    '    with torch.cuda.graph(g):',
    '        fn()',
    '    ts = []',
    '    for _ in range(reps):',
    '        flush.add_(1)',
    '        e0 = torch.cuda.Event(enable_timing=True)',
    '        e1 = torch.cuda.Event(enable_timing=True)',
    '        e0.record()',
    '        g.replay()',
    '        e1.record()',
    '        torch.cuda.synchronize()',
    '        ts.append(e0.elapsed_time(e1) * 1000.0)',
    '    ts.sort()',
    '    del g',
    '    return ts[len(ts) // 2], ts[0]',
    '',
    'def _diag_bw(state):',
    '    major, minor = torch.cuda.get_device_capability()',
    '    arch = f"{major}{minor}" + ("a" if major == 9 else "")',
    '    ext = load_inline(name=f"okc_bw_v216x_sm{arch}", cpp_sources="#include <torch/extension.h>\\nvoid bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid);",',
    '                      cuda_sources=BW_SRC, functions=["bw_run"],',
    '                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)',
    '    src = state["w"][0]',
    '    nbytes = src.numel() * src.element_size()',
    '    out = torch.zeros(4, dtype=torch.int32, device=src.device)',
    '    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=src.device)',
    '    names = {5: "tma 6x16KB", 8: "tma 4x32KB", 12: "tma 4x16KB 2cta/sm", 16: "tma 5x36KB",',
    '             17: "tma 4x36KB", 18: "tma 4x36KB as 2x18KB", 19: "tma 3x36KB", 20: "tma 5x32KB", 21: "tma2 8x16KB",',
    '             22: "tma2 4x16KB", 23: "tma2 6x16KB", 24: "tma 2x36KB 2cta/sm"}',
    '    for mode in DIAG_BW_MODES:',
    '        if mode >= 5 and mode != 7 and major < 9:',
    '            continue',
    '        ts = []',
    '        for _ in range(5):',
    '            flush.add_(1)',
    '            e0 = torch.cuda.Event(enable_timing=True)',
    '            e1 = torch.cuda.Event(enable_timing=True)',
    '            e0.record()',
    '            ext.bw_run(src, out, mode, state["grid"])',
    '            e1.record()',
    '            torch.cuda.synchronize()',
    '            ts.append(e0.elapsed_time(e1) * 1000.0)',
    '        ts.sort()',
    '        print(f"[diag-bw] {names[mode]:18s}: {ts[2]:8.1f} us  {nbytes / ts[2] / 1e6:6.2f} TB/s", flush=True)',
    '',
    'def _diag(state, weights):',
    '    import time',
    '    dev = weights["w13"].device',
    '    t0 = time.time()',
    '    if DIAG_BW:',
    '        try:',
    '            _diag_bw(state)',
    '        except Exception as ex:',
    '            print(f"[diag-bw] failed: {ex}", flush=True)',
    '    shapes = [1, 16, 32, 8, 128, 256]',
    '    variants = {"main": tuple(MAIN_DEFINES)}',
    '    variants.update(DIAG_VARIANTS)',
    '',
    '    import concurrent.futures',
    '    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:',
    '        list(ex.map(_ext, [d for d in variants.values() if tuple(d) not in _EXTS]))',
    '    print(f"[diag] compiled {len(variants)} variants in {time.time() - t0:.0f}s", flush=True)',
    '    lines = []',
    '    for bs in shapes:',
    '        d = _gen_input(bs, 1234 + bs, dev)',
    '        ids = d["topk_ids"]',
    '        touched = int(torch.unique(ids[(ids >= 0) & (ids < LOCAL_EXPERTS)]).numel())',
    '        row = [f"bs={bs:3d} touched={touched:2d}"]',
    '        for name, defs in variants.items():',
    '            ext = _ext(defs)',
    '            x = d["hidden_states"]',
    '            idt = ids.to(torch.int32).contiguous()',
    '            tw = d["topk_weights"].float().contiguous()',
    '            out = torch.empty((bs, HIDDEN), dtype=torch.bfloat16, device=dev)',
    '',
    '            def fn():',
    '                ext.okc_run(state["w"], state["scratch"], x, idt, tw, out, LOCAL_START, LOCAL_EXPERTS, state["grid"])',
    '',
    '            med, mn = _time_graph(fn)',
    '',
    '            row.append(f"{name}: {med:7.1f}us ({touched * 28.31 / med:4.2f} TB/s)")',
    '        lines.append("  ".join(row))',
    '        print("[diag] " + lines[-1], flush=True)',
    '',
    '    for dbgname in [k for k, v in variants.items() if "-DOKC_DEBUG=1" in v]:',
    '        ext = _ext(variants[dbgname])',
    '        G = state["grid"]',
    '        dbg = torch.zeros(G * 8 + G * 8 * 4, dtype=torch.int64, device=dev)',
    '        sc = list(state["scratch"]) + [dbg]',
    '        names = ["start", "routed", "A done", "B done", "barrier", "final"]',
    '        for bs in shapes:',
    '            d = _gen_input(bs, 1234 + bs, dev)',
    '            x = d["hidden_states"]',
    '            idt = d["topk_ids"].to(torch.int32).contiguous()',
    '            tw = d["topk_weights"].float().contiguous()',
    '            out = torch.empty((bs, HIDDEN), dtype=torch.bfloat16, device=dev)',
    '            flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)',
    '            for _ in range(3):',
    '                flush.add_(1)',
    '                dbg.zero_()',
    '                torch.cuda.synchronize()',
    '                ext.okc_run(state["w"], sc, x, idt, tw, out, LOCAL_START, LOCAL_EXPERTS, G)',
    '                torch.cuda.synchronize()',
    '            tt = dbg[:G * 8].view(G, 8).cpu().double()',
    '            t00 = tt[:, 0][tt[:, 0] > 0].min()',
    '            parts = []',
    '            for k, n in enumerate(names):',
    '                col = tt[:, k][tt[:, k] > 0]',
    '                if col.numel():',
    '                    parts.append(f"{n} {(col.min() - t00) / 1000:.1f}-{(col.max() - t00) / 1000:.1f}")',
    '            print(f"[diag] timeline {dbgname} bs={bs}: " + "  ".join(parts), flush=True)',
    '    print(f"[diag] total {time.time() - t0:.0f}s", flush=True)',
    '',
    'ALT_SRCS["helper0"] = \'\\n#include <cuda_bf16.h>\\n#include <type_traits>\\n#include <cuda_runtime.h>\\n#include <stdint.h>\\n#define OKC_DEBUG 0\\n#define OKC_USE_TMA 1\\n#ifndef OKC_NACC\\n#define OKC_NACC 2\\n#endif\\n#define OKC_RLOAD 1\\n#define OKC_F1EARLY 1\\n#define OKC_WGSFINSS 1\\n#ifndef OKC_FINCOL\\n#define OKC_FINCOL 1\\n#endif\\n#define OKC_WGMIN 9\\n#define OKC_XPRE 1\\n#define FAST1_ARCH 1\\n#ifndef OKC_FAST1\\n#define OKC_FAST1 3\\n#endif\\n#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)\\n#ifndef OKC_CPFF\\n#define OKC_CPFF 1\\n#endif\\n#ifndef OKC_FCOSTBB\\n#define OKC_FCOSTBB OKC_FCOSTB\\n#endif\\n#define OKC_FCOSTSB OKC_FCOST\\n#define OKC_DYN 1\\n#ifndef OKC_DYNK\\n#define OKC_DYNK 4\\n#endif\\n#define OKC_TDYN 0\\n#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)\\n#define OKC_FT_T 64\\n#ifndef OKC_SPLIT\\n#define OKC_SPLIT 0\\n#endif\\n#ifndef OKC_TINY\\n#define OKC_TINY 0\\n#endif\\n#ifndef OKC_NW\\n#define OKC_NW 8\\n#endif\\n#ifndef OKC_EARLYN\\n#define OKC_EARLYN 1\\n#endif\\n#define OKC_BIGM 64\\n#define OKC_XPF 0\\n#ifndef OKC_CPF\\n#define OKC_CPF 1\\n#endif\\n#define OKC_FATSTATIC 1\\n#define OKC_FCOST 40\\n#ifndef OKC_FCOSTB\\n#define OKC_FCOSTB 40\\n#endif\\n#ifndef OKC_WS\\n#define OKC_WS 0\\n#endif\\n#define OKC_WGSX 0\\n#ifndef OKC_WGS\\n#define OKC_WGS 0\\n#endif\\n#define SILU_DIV(a, b) __fdividef((a), (b))\\n#ifndef OKC_UWARP\\n#define OKC_UWARP 1\\n#endif\\n#if OKC_UWARP\\n#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)\\n#else\\n#define WARP_IDX(t) ((t) >> 5)\\n#endif\\n#ifndef OKC_PRMTSC\\n#define OKC_PRMTSC 0\\n#endif\\n#ifndef OKC_FINPF\\n#define OKC_FINPF 0\\n#endif\\n#define OKC_WSNR 4\\n#define OKC_NOLOAD 0\\n\\nnamespace okc {\\n\\n#ifndef OKC_L2H\\n#define OKC_L2H 1\\n#endif\\n#if OKC_L2H\\n#define L2H_SUFFIX ".L2::cache_hint"\\n#define L2H_OPERAND ", %4"\\n#define L2H_ARG , "l"(0x12F0000000000000ull)\\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {\\n  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\\\\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");\\n}\\n__device__ __forceinline__ void st_keep_f32(float* a, float v) {\\n  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\\\\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");\\n}\\n#else\\n#define L2H_SUFFIX ""\\n#define L2H_OPERAND ""\\n#define L2H_ARG\\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }\\n__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }\\n#endif\\n\\nconstexpr int HD = 4096, ID = 4096;\\nconstexpr int NW = OKC_NW, NT = NW * 32;\\nconstexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);\\n#ifndef OKC_WSH0\\n#define OKC_WSH0 0\\n#endif\\n#if OKC_WSH0\\n#define TIDX ((int)((threadIdx.x + NT) % NTL))\\n#else\\n#define TIDX ((int)threadIdx.x)\\n#endif\\nconstexpr int NRB = OKC_WS ? OKC_WSNR : 2;\\n#if OKC_WS || OKC_WGS\\n#define CTA_SYNC() asm volatile("bar.sync 1, %0;\\\\n" ::"n"(NT) : "memory")\\n#define WS_JOIN() asm volatile("bar.sync 2, %0;\\\\n" ::"n"(NTL) : "memory")\\n#else\\n#define CTA_SYNC() __syncthreads()\\n#endif\\nconstexpr int NCH = 64 / NW;\\n#define OKC_SKT 8\\nconstexpr int SK_T = OKC_SKT;\\nconstexpr int RED_W = OKC_SKT > 8 ? 8 : 4;\\nstatic_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");\\nconstexpr int FT_T = OKC_FT_T;\\nconstexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;\\nconstexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;\\nconstexpr int RB_A_LOG = 9, RB_B_LOG = 8;\\nstatic_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");\\nconstexpr int BFLAG = 1 << 30;\\n__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }\\nstatic_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");\\nstatic_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");\\nconstexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;\\nconstexpr int KS = 256;\\nconstexpr int XP_FT = KS + 8;\\nconstexpr float TWO62 = 4.611686018427388e18f;\\n\\nstruct Params {\\n  const uint4* wA; const uint4* sA; const float* gsA;\\n  const uint4* wB; const uint4* sB; const float* gsB;\\n  const uint32_t* lut; const __nv_bfloat16* normw;\\n  const unsigned char* wAf; const unsigned char* wBf;\\n  const unsigned char* wAu; const unsigned char* wBu;\\n  const unsigned char* wAn; const unsigned char* wBn;\\n  const unsigned char* wAs; const unsigned char* wBs;\\n  __nv_bfloat16* xA; __nv_bfloat16* xB;\\n  int* xready;\\n  int* doneAs;\\n  uint32_t zero;\\n  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;\\n  int M, lo, nloc;\\n  int* ctr;\\n  int* doneA;\\n  __nv_bfloat16* inter;\\n  float* ybuf;\\n  float* ss;\\n  float* ss1;\\n  __nv_bfloat16* out;\\n  unsigned long long* dbg;\\n};\\n\\nstruct Smem {\\n  uint32_t lut[256];\\n#if !OKC_WGS\\n  float red[NRB][NW][32][RED_W];\\n#else\\n  float red[1][1][1][RED_W];\\n#endif\\n#if OKC_WS\\n  uint64_t wse[8], wsrf[8], wsre[8];\\n  int wsr[4];\\n#endif\\n#if OKC_WGS\\n  uint64_t bars[24];\\n  int wglast[4];\\n  int wcp[JMAX + 1];\\n  int wcpB[JMAX + 1];\\n  int jrow[JMAX + 1];\\n  uint32_t wtot;\\n  uint32_t wtotB;\\n#else\\n  uint64_t bars[12];\\n#endif\\n#if OKC_WGS\\n  int wgr[4];\\n#endif\\n  int seq, fseq, preissued, preissuedB;\\n  int fcnt[32];\\n  void* xbuf_ptr;\\n  int cnt[64], off[64];\\n  int wc[NW][32];\\n  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];\\n  int njF, njS;\\n  int gen;\\n  float* ssp;\\n  int uslot[8];\\n  int dync[JMAX];\\n  signed char eid[EMAX];\\n  short ent[EMAX];\\n  short pos[EMAX];\\n};\\n\\n__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {\\n  const int p = a * c;\\n  int q = __float2int_rz((float)p * rG);\\n  if (q * G > p) --q;\\n  else if ((q + 1) * G <= p) ++q;\\n  return q;\\n}\\n__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {\\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));\\n  return *reinterpret_cast<uint32_t*>(&r);\\n}\\n__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {\\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\\n  return *reinterpret_cast<uint32_t*>(&r);\\n}\\n__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {\\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\\n  return *reinterpret_cast<uint32_t*>(&r);\\n}\\n\\n__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,\\n                                         uint32_t b1) {\\n  asm volatile(\\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\\\n"\\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\\n}\\n__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {\\n  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);\\n  int sz = valid ? 16 : 0;\\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\\\n" ::"r"(s), "l"(gmem), "r"(sz));\\n}\\n__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\\\\n" ::); }\\ntemplate <int N>\\n__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\\\\n" ::"n"(N)); }\\n__device__ __forceinline__ unsigned long long gtimer() {\\n  unsigned long long t;\\n  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));\\n  return t;\\n}\\n#define DBG(k) do { if (OKC_DEBUG && TIDX == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)\\nextern __shared__ __align__(16) unsigned char smem_raw[];\\n__device__ __forceinline__ float* ss_cur();\\n__device__ __forceinline__ int ld_acquire(const int* p) {\\n  int v;\\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\\\n" : "=r"(v) : "l"(p));\\n  return v;\\n}\\n\\n__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\\n  constexpr uint32_t M = 0x81C081C0u;\\n  r0 = q & M;\\n  r1 = __funnelshift_r(q, q, 6) & M;\\n  r2 = __funnelshift_r(q, q, 10) & M;\\n  r1 = (q * 16u) & M;\\n  r2 = __funnelshift_l(q, q, 10) & M;\\n  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);\\n  return;\\n  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);\\n}\\n\\n\\n__device__ void early_issue(const Params& p, Smem& S);\\n__device__ void route(const Params& p, Smem& S) {\\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\\n  const int E = p.M * 8;\\n  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;\\n  const int i0 = warp * CH, i1 = min(E, i0 + CH);\\n  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;\\n#if OKC_RLOAD && OKC_WGS\\n  {\\n    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;\\n    int4 ev[LPT];\\n    const int E4 = E >> 2;\\n#pragma unroll\\n    for (int k = 0; k < LPT; ++k) {\\n      const int i4 = tid + k * NT;\\n      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);\\n    }\\n#pragma unroll\\n    for (int k = 0; k < LPT; ++k) {\\n      const int i4 = tid + k * NT;\\n      if (i4 < E4) {\\n        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};\\n        char4 c;\\n        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);\\n        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);\\n        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);\\n        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);\\n        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;\\n      }\\n    }\\n  }\\n#else\\n#pragma unroll 8\\n  for (int i = tid; i < E; i += NT) {\\n    int e = __ldg(p.topk_ids + i) - p.lo;\\n    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);\\n  }\\n#endif\\n  CTA_SYNC();\\n  for (int base = i0; base < i1; base += 32) {\\n    const int i = base + lane;\\n    const int e = (i < i1) ? (int)S.eid[i] : -1;\\n    const unsigned peers = __match_any_sync(0xffffffffu, e);\\n    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);\\n  }\\n  CTA_SYNC();\\n  if (warp == 0) {\\n    int c[NW];\\n    int tot = 0;\\n#pragma unroll\\n    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }\\n    int incl = tot;\\n#pragma unroll\\n    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }\\n    int off = incl - tot;\\n    S.cnt[lane] = tot;\\n    S.off[lane] = off;\\n    int o2 = off;\\n#pragma unroll\\n    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }\\n#if OKC_SPLIT\\n    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");\\n    const int nfj = 0;\\n    const int nsj = (tot + SK_T - 1) / SK_T;\\n#else\\n    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;\\n    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;\\n#endif\\n    int fi = nfj, si = nsj;\\n#pragma unroll\\n    for (int d = 1; d < 32; d <<= 1) {\\n      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);\\n      if (lane >= d) { fi += v1; si += v2; }\\n    }\\n    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);\\n    int fj = fi - nfj, sj = nfTot + si - nsj;\\n    for (int q = 0; q < nfj; ++q) {\\n      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);\\n    }\\n#if OKC_SPLIT\\n    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }\\n#else\\n    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }\\n#endif\\n    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }\\n    __syncwarp();\\n#if !OKC_WGS\\n    int pos = 0;\\n    for (int key = FT_T / 8; key >= 1; --key) {\\n      for (int f0 = 0; f0 < nfTot; f0 += 32) {\\n        const int f = f0 + lane;\\n        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;\\n        const unsigned bal = __ballot_sync(0xffffffffu, m);\\n        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;\\n        pos += __popc(bal);\\n      }\\n    }\\n#endif\\n  }\\n  CTA_SYNC();\\n  early_issue(p, S);\\n  for (int base = i0; base < i1; base += 32) {\\n    const int i = base + lane;\\n    const int e = (i < i1) ? (int)S.eid[i] : -1;\\n    const unsigned peers = __match_any_sync(0xffffffffu, e);\\n    if (e >= 0) {\\n      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));\\n      S.ent[q] = (short)i;\\n      S.pos[i] = (short)q;\\n    } else if (i < i1) {\\n      S.pos[i] = -1;\\n    }\\n    __syncwarp();\\n    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);\\n    __syncwarp();\\n  }\\n  CTA_SYNC();\\n}\\n\\n__device__ __forceinline__ float probe_q(float v) {\\n  return v;\\n}\\n__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {\\n#pragma unroll\\n  for (int h = 0; h < 2; ++h) {\\n    int tk = tok0 + h;\\n    if (tk < ntok) {\\n      float gt = r[h] * gsc, up = r[2 + h] * gsc;\\n      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\\n      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));\\n    }\\n  }\\n}\\n__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,\\n                                      float* sq) {\\n  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\\n#pragma unroll\\n  for (int h = 0; h < 2; ++h) {\\n    int tk = tok0 + h;\\n    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;\\n    sq[h] = v0 * v0 + v1 * v1;\\n    if (tk < ntok) {\\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);\\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);\\n    }\\n  }\\n}\\n__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {\\n#pragma unroll\\n  for (int h = 0; h < 2; ++h) {\\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);\\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);\\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);\\n  }\\n  if (g == 0) {\\n#pragma unroll\\n    for (int h = 0; h < 2; ++h)\\n      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);\\n  }\\n}\\n\\n\\n\\nconstexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;\\n\\n\\n__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\\n#if OKC_PRMTSC\\n#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)\\n#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)\\n#endif\\n__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {\\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\\\n" ::"r"(smem_u32(bar)), "r"(count));\\n}\\n__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {\\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\\\n" ::"r"(smem_u32(bar)) : "memory");\\n}\\n__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {\\n  asm volatile(\\n      "{\\\\n .reg .pred p;\\\\n WAIT_%=:\\\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\\\n @!p bra WAIT_%=;\\\\n}\\\\n"\\n      ::"r"(smem_u32(bar)), "r"(parity) : "memory");\\n}\\n\\ntemplate <bool PB>\\n__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\\n  const int rbs = PB ? RB_B : RB_A;\\n  const int njF = S.njF;\\n  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\\n  const size_t blk = (size_t)S.jE[j] * rbs + rb;\\n  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;\\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\\\n"\\n               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\\n}\\n\\ntemplate <bool PB>\\n__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\\n  if (TIDX == 0) ring_issue<PB>(p, S, v, slot, bar);\\n}\\n\\ntemplate <bool PB>\\n__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,\\n                                            uint4 (&x)[2 * NCH]) {\\n  const int g = lane >> 2, t = lane & 3;\\n  const int cnt = S.jC[j], st = S.jS[j];\\n  {\\n    const int r = g;\\n    if (r < cnt) {\\n      const __nv_bfloat16* row;\\n      if (PB) row = p.inter + (size_t)(st + r) * ID;\\n      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;\\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);\\n#pragma unroll\\n      for (int c = 0; c < NCH; ++c) {\\n        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);\\n        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);\\n      }\\n    } else {\\n#pragma unroll\\n      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);\\n    }\\n  }\\n}\\n\\nconstexpr int X1P = 512 + 8;\\ntemplate <bool PB>\\n__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,\\n                                             __nv_bfloat16* x1s) {\\n  const int cnt = S.jC[j], st = S.jS[j];\\n  for (int i = lane; i < 8 * 64; i += 32) {\\n    const int r = i >> 6, c = i & 63;\\n    uint4 v = make_uint4(0, 0, 0, 0);\\n    if (8 + r < cnt) {\\n      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;\\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;\\n      v = PB ? __ldcg(src) : __ldg(src);\\n    }\\n    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;\\n  }\\n  __syncwarp();\\n}\\n\\n#if SKDYN\\ntemplate <bool PB>\\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\\n  const uint32_t k16 = 16u + p.zero;\\n  (void)k16;\\n  const int rbs = PB ? RB_B : RB_A;\\n  const int njF = S.njF;\\n  const int nU = v1 - v0;\\n  const int rsh = PB ? RB_B_LOG : RB_A_LOG;\\n  const int seq0 = seq;\\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\\\n" ::: "memory");\\n  int preB = 0;\\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\\n  const int v0B = cB0, nB = cBn;\\n  const int pre = PB ? S.preissuedB : S.preissued;\\n  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;\\n  bool exh = poolBase >= nSall;\\n  int* pctr = p.ctr + (PB ? 1 : 0);\\n  auto take = [&]() -> int {\\n    if (snext < v1) return snext++;\\n    if (exh) return -1;\\n    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);\\n    const int v = poolBase + cl;\\n    if (v >= nSall) { exh = true; pend = -2; return -1; }\\n    pend = atomicAdd(pctr, 1);\\n    if (!PB) {\\n      const int jj = njF + (v >> rsh);\\n      S.dync[jj] += 1;\\n      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);\\n    }\\n    return v;\\n  };\\n  auto refill = [&](int sl) {\\n    const int v = take();\\n    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }\\n    else if (cpf && preB < nB) {\\n      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);\\n      S.uslot[sl] = BFLAG | (v0B + preB);\\n      ++preB;\\n    } else {\\n      S.uslot[sl] = -1;\\n    }\\n  };\\n  if (tid == 0)\\n    for (int i = pre; i < OKC_NS; ++i) {\\n      const int sl = (seq0 + i) % OKC_NS;\\n      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\\n      else refill(sl);\\n    }\\n  if (nU < OKC_NS) CTA_SYNC();\\n  uint4 x0[2 * NCH];\\n  int curj = -1;\\n  bool two = false;\\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\\n  float nwc0 = 0.f, nwc1 = 0.f;\\n  const int egg = (tid & 31) >> 2;\\n  if (PB && tid < 128) {\\n    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);\\n    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);\\n    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\\n  }\\n  int nproc = 0;\\n  for (int i = 0;; ++i) {\\n    int v;\\n    if (i < nU) {\\n      v = v0 + i;\\n    } else {\\n      v = S.uslot[(seq0 + i) % OKC_NS];\\n      if (v < 0 || (!PB && (v & BFLAG))) break;\\n      v &= ~BFLAG;\\n    }\\n    const int j = njF + (v >> rsh), rb = v & (rbs - 1);\\n    float nwn0 = 0.f, nwn1 = 0.f;\\n    int vn = -1;\\n    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];\\n    if (PB && tid < 128 && vn >= 0) {\\n      const int rbq = (vn & ~BFLAG) & (rbs - 1);\\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\\n    }\\n    if (j != curj) {\\n      curj = j;\\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\\n      if (PB) {\\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\\n        __syncwarp();\\n      }\\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\\n    }\\n    const int sl = (seq0 + i) % OKC_NS;\\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\\n    mbar_wait(bars + sl, par);\\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\\n#if OKC_NW == 16\\n    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);\\n    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);\\n#else\\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\\n#endif\\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\\n#pragma unroll\\n    for (int c = 0; c < NCH; ++c) {\\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\\n#if OKC_PRMTSC\\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\\n#define MULG(r) bmul2((r), sg)\\n#define MULG8(r) bmul2((r), sg8)\\n#else\\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\\n#define MULG(r) bmul2((r), sg)\\n#define MULG8(r) bmul2((r), sg8)\\n#endif\\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\\n      if (!two) {\\n#pragma unroll\\n        for (int st = 0; st < 4; ++st) {\\n          uint32_t r0, r1, r2, r3;\\n          dq4(ww[st], r0, r1, r2, r3);\\n          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\\n        }\\n      } else {\\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\\n#pragma unroll\\n        for (int st = 0; st < 4; ++st) {\\n          uint32_t r0, r1, r2, r3;\\n          dq4(ww[st], r0, r1, r2, r3);\\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\\n        }\\n      }\\n    }\\n#undef MULG\\n#undef MULG8\\n    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }\\n    float* rd = &S.red[i & 1][warp][lane][0];\\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\\n    CTA_SYNC();\\n    if (tid == 0) {\\n      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\\n      else refill(sl);\\n    }\\n    if (tid < (two ? 128 : 64)) {\\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\\n      const int gg = ln >> 2, tt = ln & 3;\\n      float s0 = 0.f, s1 = 0.f;\\n#pragma unroll\\n      for (int ww = 0; ww < NW; ++ww) {\\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\\n        s0 += q[h];\\n        s1 += q[2 + h];\\n      }\\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\\n      const int tk = nt * 8 + 2 * tt + h;\\n      if (!PB) {\\n        if (tk < cnt) {\\n          const float gsc = p.gsA[ce] * TWO62;\\n          const float gt = s0 * gsc, up = s1 * gsc;\\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\\n        }\\n      } else {\\n        const float gsc = p.gsB[ce] * TWO62;\\n        const int n0 = rb * 16 + gg;\\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\\n        float sq = v0f * v0f + v1f * v1f;\\n        if (tk < cnt) {\\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\\n        }\\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\\n      }\\n    }\\n    nwc0 = nwn0; nwc1 = nwn1;\\n    ++nproc;\\n  }\\n  seq = seq0 + nproc;\\n  if (!PB) {\\n    __threadfence();\\n    CTA_SYNC();\\n    if (tid == 0) {\\n      if (nU > 0) {\\n        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);\\n        for (int jj = jf; jj <= jl; ++jj) {\\n          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\\n          atomicAdd(p.doneA + jj, b - a);\\n        }\\n      }\\n      for (int jj = jdmin; jj <= jdmax; ++jj) {\\n        const int k = S.dync[jj];\\n        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }\\n      }\\n    }\\n  }\\n  if (!PB && tid == 0) S.preissuedB = preB;\\n  if (PB && tid == 0) S.preissuedB = 0;\\n  CTA_SYNC();\\n}\\n#else\\ntemplate <bool PB>\\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\\n  const uint32_t k16 = 16u + p.zero;\\n  (void)k16;\\n  const int rbs = PB ? RB_B : RB_A;\\n  const int njF = S.njF;\\n  const int nU = v1 - v0;\\n  if (nU <= 0) return;\\n  const int seq0 = seq;\\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\\\n" ::: "memory");\\n  int preB = 0;\\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\\n  const int v0B = cB0, nB = cBn;\\n  const int pre = PB ? S.preissuedB : S.preissued;\\n  for (int i = pre; i < OKC_NS; ++i) {\\n    const int sl = (seq0 + i) % OKC_NS;\\n    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);\\n    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }\\n  }\\n  uint4 x0[2 * NCH];\\n  int curj = -1;\\n  bool two = false;\\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\\n  float nwc0 = 0.f, nwc1 = 0.f;\\n  const int egg = (tid & 31) >> 2;\\n  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }\\n  for (int i = 0; i < nU; ++i) {\\n    const int v = v0 + i;\\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\\n    float nwn0 = 0.f, nwn1 = 0.f;\\n    if (PB && tid < 128 && i + 1 < nU) {\\n      const int rbq = (v + 1) % rbs;\\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\\n    }\\n    if (j != curj) {\\n      curj = j;\\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\\n      if (PB) {\\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\\n        __syncwarp();\\n      }\\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\\n    }\\n    const int sl = (seq0 + i) % OKC_NS;\\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\\n    mbar_wait(bars + sl, par);\\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\\n#pragma unroll\\n    for (int c = 0; c < NCH; ++c) {\\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\\n#if OKC_PRMTSC\\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\\n#define MULG(r) bmul2((r), sg)\\n#define MULG8(r) bmul2((r), sg8)\\n#else\\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\\n#define MULG(r) bmul2((r), sg)\\n#define MULG8(r) bmul2((r), sg8)\\n#endif\\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\\n      if (!two) {\\n#pragma unroll\\n        for (int st = 0; st < 4; ++st) {\\n          uint32_t r0, r1, r2, r3;\\n          dq4(ww[st], r0, r1, r2, r3);\\n          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\\n        }\\n      } else {\\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\\n#pragma unroll\\n        for (int st = 0; st < 4; ++st) {\\n          uint32_t r0, r1, r2, r3;\\n          dq4(ww[st], r0, r1, r2, r3);\\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\\n        }\\n      }\\n    }\\n#undef MULG\\n#undef MULG8\\n    if (!two) {\\n#pragma unroll\\n      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\\n    }\\n    float* rd = &S.red[i & 1][warp][lane][0];\\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\\n    CTA_SYNC();\\n    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);\\n    else if (cpf && i + OKC_NS - nU < nB) {\\n      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);\\n      ++preB;\\n    }\\n    if (tid < (two ? 128 : 64)) {\\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\\n      const int gg = ln >> 2, tt = ln & 3;\\n      float s0 = 0.f, s1 = 0.f;\\n#pragma unroll\\n      for (int ww = 0; ww < NW; ++ww) {\\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\\n        s0 += q[h];\\n        s1 += q[2 + h];\\n      }\\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\\n      const int tk = nt * 8 + 2 * tt + h;\\n      if (!PB) {\\n        if (tk < cnt) {\\n          const float gsc = p.gsA[ce] * TWO62;\\n          const float gt = s0 * gsc, up = s1 * gsc;\\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\\n        }\\n      } else {\\n        const float gsc = p.gsB[ce] * TWO62;\\n        const int n0 = rb * 16 + gg;\\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\\n        float sq = v0f * v0f + v1f * v1f;\\n        if (tk < cnt) {\\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\\n        }\\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\\n      }\\n    }\\n    nwc0 = nwn0; nwc1 = nwn1;\\n  }\\n  seq = seq0 + nU;\\n  if (!PB) {\\n    __threadfence();\\n    CTA_SYNC();\\n    if (tid == 0) {\\n      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;\\n      for (int jj = jf; jj <= jl; ++jj) {\\n        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\\n        atomicAdd(p.doneA + jj, b - a);\\n      }\\n    }\\n  }\\n  if (!PB && tid == 0) S.preissuedB = preB;\\n  if (PB && tid == 0) S.preissuedB = 0;\\n  CTA_SYNC();\\n}\\n#endif\\n\\nconstexpr int NSF = OKC_NSF;\\ntemplate <bool PB>\\n__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {\\n  const int nub = PB ? UB_B : UB_A;\\n  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;\\n  if (TIDX == 0) {\\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\\n    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\\\n"\\n                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\\n  }\\n}\\n\\n__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {\\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);\\n}\\n__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {\\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);\\n}\\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\\\\n" ::: "memory"); }\\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\\\n" ::: "memory"); }\\ntemplate <int N>\\n__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\\\n" ::"n"(N) : "memory"); }\\ntemplate <int NTT> struct WG;\\ntemplate <> struct WG<1> {\\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\\n    asm volatile(\\n        "{\\\\n .reg .pred p;\\\\n setp.ne.b32 p, 1, 0;\\\\n"\\n        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "\\n        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\\\\n}\\\\n"\\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])\\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\\n        : "l"(desc));\\n  }\\n};\\ntemplate <> struct WG<2> {\\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\\n    asm volatile(\\n        "{\\\\n .reg .pred p;\\\\n setp.ne.b32 p, 1, 0;\\\\n"\\n        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "\\n        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\\\\n}\\\\n"\\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])\\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\\n        : "l"(desc));\\n  }\\n};\\ntemplate <> struct WG<3> {\\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\\n    asm volatile(\\n        "{\\\\n .reg .pred p;\\\\n setp.ne.b32 p, 1, 0;\\\\n"\\n        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "\\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\\\\n}\\\\n"\\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])\\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\\n        : "l"(desc));\\n  }\\n};\\ntemplate <> struct WG<4> {\\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\\n    asm volatile(\\n        "{\\\\n .reg .pred p;\\\\n setp.ne.b32 p, 1, 0;\\\\n"\\n        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "\\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\\\\n}\\\\n"\\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])\\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\\n        : "l"(desc));\\n  }\\n};\\ntemplate <> struct WG<5> {\\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\\n    asm volatile(\\n        "{\\\\n .reg .pred p;\\\\n setp.ne.b32 p, 1, 0;\\\\n"\\n        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "\\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\\\\n}\\\\n"\\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])\\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\\n        : "l"(desc));\\n  }\\n};\\ntemplate <> struct WG<6> {\\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\\n    asm volatile(\\n        "{\\\\n .reg .pred p;\\\\n setp.ne.b32 p, 1, 0;\\\\n"\\n        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "\\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\\\\n}\\\\n"\\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])\\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\\n        : "l"(desc));\\n  }\\n};\\ntemplate <> struct WG<7> {\\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\\n    asm volatile(\\n        "{\\\\n .reg .pred p;\\\\n setp.ne.b32 p, 1, 0;\\\\n"\\n        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "\\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\\\\n}\\\\n"\\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])\\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\\n        : "l"(desc));\\n  }\\n};\\ntemplate <> struct WG<8> {\\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\\n    asm volatile(\\n        "{\\\\n .reg .pred p;\\\\n setp.ne.b32 p, 1, 0;\\\\n"\\n        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "\\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\\\\n}\\\\n"\\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])\\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\\n        : "l"(desc));\\n  }\\n};\\n\\ntemplate <int NTT>\\n__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\\n                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {\\n  const int g = lane >> 2;\\n  const uint32_t xb = smem_u32(xs);\\n  uint32_t A[2][8][4];\\n  uint32_t keep = 0;\\n#pragma unroll\\n  for (int cc = 0; cc < 4; ++cc) {\\n    const int sb = cc & 1;\\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\\n    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);\\n    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);\\n#pragma unroll\\n    for (int st = 0; st < 4; ++st) {\\n      const uint32_t K92 = 0x6D806D80u;\\n      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\\n      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\\n      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);\\n      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);\\n#define FMG0(r) bmul2((r), sg0)\\n#define FMG80(r) bmul2((r), sg80)\\n#define FMG1(r) bmul2((r), sg1)\\n#define FMG81(r) bmul2((r), sg81)\\n      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;\\n      dq4((&w0.x)[st], r0, r1, r2, r3);\\n      dq4((&w1.x)[st], q0, q1, q2, q3);\\n      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);\\n      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);\\n      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);\\n      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);\\n#undef FMG0\\n#undef FMG80\\n#undef FMG1\\n#undef FMG81\\n    }\\n    wg_fence();\\n#pragma unroll\\n    for (int st = 0; st < 4; ++st) {\\n      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);\\n      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);\\n      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);\\n    }\\n    wg_commit();\\n    if (cc >= 1) {\\n      wg_wait<1>();\\n#pragma unroll\\n      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];\\n    }\\n  }\\n  wg_wait<0>();\\n#pragma unroll\\n  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];\\n  acc0[0][0] += __uint_as_float(keep & zero);\\n}\\n\\ntemplate <int NTT>\\n__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\\n                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {\\n  const int g = lane >> 2, t = lane & 3;\\n  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);\\n#if OKC_NW == 8\\n  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);\\n#endif\\n#pragma unroll\\n  for (int cc = 0; cc < 4; ++cc) {\\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\\n#if OKC_NW == 8\\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\\n#endif\\n#if OKC_PRMTSC\\n    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);\\n#if OKC_NW == 8\\n    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);\\n#endif\\n#else\\n    const int sh = (cc & 1) * 16;\\n    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;\\n    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;\\n    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];\\n    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];\\n#endif\\n    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;\\n#pragma unroll\\n    for (int sp = 0; sp < 2; ++sp) {\\n      uint32_t a0[2][4], a1[2][4];\\n      (void)a1;\\n#pragma unroll\\n      for (int h = 0; h < 2; ++h) {\\n        const int s2 = 2 * sp + h;\\n        uint32_t r0, r1, r2, r3;\\n        dq4((&w0.x)[s2], r0, r1, r2, r3);\\n        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);\\n#if OKC_NW == 8\\n        dq4((&w1.x)[s2], r0, r1, r2, r3);\\n        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);\\n#endif\\n      }\\n#pragma unroll\\n      for (int nt = 0; nt < NTT; ++nt) {\\n        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);\\n        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);\\n#if OKC_NW == 8\\n        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);\\n#endif\\n        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);\\n#if OKC_NW == 8\\n        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);\\n#endif\\n      }\\n    }\\n  }\\n}\\n\\ntemplate <bool PB, bool BIG>\\n__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\\n  const int g = lane >> 2, t = lane & 3;\\n  int* ctr = p.ctr + (PB ? 1 : 0);\\n  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\\n  uint64_t* fb = S.bars + 5;\\n  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);\\n  constexpr int NKS = HD / KS;\\n  int u = blockIdx.x;\\n  (void)ctr;\\n  if (u >= nF) return;\\n  constexpr int UBS = PB ? UB_B : UB_A;\\n  (void)ubs;\\n  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };\\n  auto wait_A = [&](int j) {\\n    if (PB) {\\n      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }\\n      CTA_SYNC();\\n    }\\n  };\\n  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };\\n  auto stage_x = [&](int j, int ks, int xsl) {\\n    const int cnt = S.jC[j], st = S.jS[j];\\n    const int ntl = (cnt + 7) >> 3;\\n    const int nrow = ntl * 8;\\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\\n    const int per = nrow * (KS / 8);\\n    if (is_nat(j)) {\\n      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);\\n      for (int i = tid; i < per; i += NT) {\\n        const int r = i >> 5, ch = i & 31;\\n        const bool v = r < cnt;\\n        const __nv_bfloat16* src;\\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;\\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;\\n        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);\\n      }\\n    } else {\\n      for (int i = tid; i < per; i += NT) {\\n        int r = i / (KS / 8), c = i - r * (KS / 8);\\n        bool v = r < cnt;\\n        const __nv_bfloat16* src;\\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;\\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;\\n        cp_async16(xs + r * XP_FT + c * 8, src, v);\\n      }\\n    }\\n    cp_commit();\\n  };\\n  const __nv_bfloat16* xsrc[8];\\n  uint32_t xdst[8];\\n  uint32_t xval = 0;\\n  int xn = 0;\\n  auto prep_x = [&](int j) {\\n    const int cnt = S.jC[j], st = S.jS[j];\\n    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);\\n    xval = 0;\\n    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;\\n#pragma unroll\\n    for (int k = 0; k < 8; ++k) {\\n      const int i = tid + k * NT;\\n      const int r = i >> 5, c = i & 31;\\n      const bool v = i < per && r < cnt;\\n      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;\\n      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;\\n      xdst[k] = r * XP_FT + c * 8;\\n      if (v) xval |= 1u << k;\\n    }\\n  };\\n  auto stage_xp = [&](int ks, int xsl) {\\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\\n#pragma unroll\\n    for (int k = 0; k < 8; ++k)\\n      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);\\n    cp_commit();\\n  };\\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\\\n" ::: "memory");\\n  int f = S.fseq;\\n  int xq = 0;\\n  int j, ub;\\n  job_of(u, j, ub);\\n#pragma unroll\\n  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));\\n  wait_A(j);\\n  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);\\n  while (true) {\\n    const int un = u + gridDim.x;\\n    int jn = 0, ubn = 0;\\n    if (un < nF) job_of(un, jn, ubn);\\n    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];\\n    const int ntile = (cnt + 7) >> 3;\\n    const int ntc = ntile;\\n    const bool nat = is_nat(j);\\n    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;\\n    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];\\n#pragma unroll\\n    for (int i = 0; i < FT_T / 8; ++i)\\n#pragma unroll\\n      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }\\n    for (int ks = 0; ks < NKS; ++ks) {\\n      if (OKC_XPRE) {\\n        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);\\n        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }\\n        else cp_commit();\\n      } else {\\n        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);\\n        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }\\n        else cp_commit();\\n      }\\n      cp_wait<1>();\\n      const int q = f + ks, sl = q % NSF;\\n      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));\\n      if (nat) asm volatile("fence.proxy.async.shared::cta;\\\\n" ::: "memory");\\n      CTA_SYNC();\\n      const unsigned char* slot = ring + sl * UNIT_BYTES;\\n      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);\\n      if (nat) {\\n        switch (ntc) {\\n          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\\n          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\\n          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\\n          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\\n          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\\n          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\\n          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\\n          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\\n        }\\n      } else {\\n        switch (ntc) {\\n          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;\\n          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;\\n          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;\\n          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;\\n          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;\\n          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;\\n          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;\\n          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;\\n        }\\n      }\\n      CTA_SYNC();\\n      ++xq;\\n      const int kn = ks + NSF;\\n      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);\\n      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));\\n    }\\n    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;\\n    if (!PB) {\\n#pragma unroll\\n      for (int nt = 0; nt < FT_T / 8; ++nt)\\n        if (nt < ntile) {\\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);\\n#if OKC_NW == 8\\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);\\n#endif\\n        }\\n      __threadfence();\\n      CTA_SYNC();\\n      if (tid == 0) atomicAdd(p.doneA + j, 1);\\n    } else {\\n#pragma unroll\\n      for (int nt = 0; nt < FT_T / 8; ++nt)\\n        if (nt < ntile) {\\n          float sq0[2], sq1[2];\\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);\\n#if OKC_NW == 8\\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);\\n          sq0[0] += sq1[0]; sq0[1] += sq1[1];\\n#else\\n          (void)sq1;\\n#endif\\n          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);\\n        }\\n    }\\n    f += NKS;\\n    if (un >= nF) break;\\n    u = un; j = jn; ub = ubn;\\n  }\\n  cp_wait<0>();\\n  asm volatile("fence.proxy.async.shared::cta;\\\\n" ::: "memory");\\n  if (tid == 0) S.fseq = f;\\n  CTA_SYNC();\\n}\\n\\ntemplate <bool PB>\\n__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\\n  fat_stream<PB, false>(p, S, xbuf, nF, ubs);\\n}\\n\\n\\n\\n__device__ void early_issue(const Params& p, Smem& S) {\\n#if FAST1_ON || OKC_WGS\\n  return;\\n#endif\\n  if (OKC_FATSTATIC && S.njF > 0) {\\n    if (TIDX == 0) S.preissued = 0;\\n    return;\\n  }\\n  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);\\n  const float rG = __fdividef(1.f, (float)gridDim.x);\\n  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\\n  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);\\n  const int n = min(OKC_EARLYN, v1 - v0);\\n  if (TIDX == NT - 32) {\\n    asm volatile("fence.proxy.async.shared::cta;\\\\n" ::: "memory");\\n    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }\\n    S.preissued = n > 0 ? n : 0;\\n  }\\n}\\n\\n#if OKC_WS\\nstatic_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");\\n#define OKC_WSRF 0\\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);\\ntemplate <bool PB>\\n__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {\\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\\n  const uint32_t k16 = 16u + p.zero;\\n  (void)k16;\\n  const int rbs = PB ? RB_B : RB_A;\\n  const int njF = S.njF;\\n  const int nU = v1 - v0;\\n  const int seq0 = seq;\\n  uint4 x0[2 * NCH];\\n  int curj = -1;\\n  float lgs = 0.f;\\n  uint32_t lnw0 = 0u, lnw1 = 0u;\\n  for (int i = 0; i < nU; ++i) {\\n    const int v = v0 + i;\\n    const int j = njF + v / rbs;\\n    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {\\n      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);\\n      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);\\n      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);\\n    }\\n    if (j != curj) {\\n      curj = j;\\n      if (PB) {\\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\\n        __syncwarp();\\n      }\\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\\n    }\\n    const int q = seq0 + i;\\n    const int sl = q % OKC_NS;\\n    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));\\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\\n#pragma unroll\\n    for (int c = 0; c < NCH; ++c) {\\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\\n#if OKC_PRMTSC\\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\\n#else\\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\\n#endif\\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\\n#pragma unroll\\n      for (int st = 0; st < 4; ++st) {\\n        uint32_t r0, r1, r2, r3;\\n        dq4(ww[st], r0, r1, r2, r3);\\n        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);\\n      }\\n    }\\n#pragma unroll\\n    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\\n    const int bb = q % NRB;\\n    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));\\n    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);\\n    CTA_SYNC();\\n    if (tid == 0) {\\n      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\\n      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\\n      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);\\n    }\\n  }\\n  if (PB && warp < OKC_WSBLK && warp < nU) {\\n    const int ul = nU - 1 - warp;\\n    const int q = seq0 + ul, bb = q % NRB;\\n    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;\\n    const int gg = lane >> 2, tt = lane & 3;\\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\\n#pragma unroll\\n    for (int w = 0; w < NW; ++w) {\\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\\n    }\\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\\n    const int n0 = rb * 16 + gg;\\n    const float gsc = lgs * TWO62;\\n    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);\\n#pragma unroll\\n    for (int h = 0; h < 2; ++h) {\\n      const int tk = 2 * tt + h;\\n      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\\n      float sq = v0f * v0f + v1f * v1f;\\n      if (tk < cnt) {\\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\\n      }\\n      sq += __shfl_xor_sync(0xffffffffu, sq, 4);\\n      sq += __shfl_xor_sync(0xffffffffu, sq, 8);\\n      sq += __shfl_xor_sync(0xffffffffu, sq, 16);\\n      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\\n    }\\n  }\\n  seq = seq0 + nU;\\n}\\n\\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {\\n  const int sl = q % OKC_NS;\\n  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);\\n  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);\\n}\\n\\n__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {\\n  const int lane = TIDX & 31;\\n  WS_JOIN();\\n  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];\\n  const int nA = a1 - a0, N = nA + (b1 - b0);\\n  const int njF = S.njF;\\n  if (lane == 0)\\n    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);\\n  const int gg = lane >> 2, tt = lane & 3;\\n  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;\\n  for (int q = 0; q < Nh; ++q) {\\n    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {\\n      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));\\n      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);\\n    }\\n    const bool PB = q >= nA;\\n    const int v = PB ? b0 + (q - nA) : a0 + q;\\n    const int rbs = PB ? RB_B : RB_A;\\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\\n    const int bb = q % NRB;\\n    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));\\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\\n#pragma unroll\\n    for (int w = 0; w < NW; ++w) {\\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\\n    }\\n    __syncwarp();\\n    if (lane == 0) mbar_arrive1(S.wsre + bb);\\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\\n    if (!PB) {\\n      const float gsc = p.gsA[ce] * TWO62;\\n#pragma unroll\\n      for (int h = 0; h < 2; ++h) {\\n        const int tk = 2 * tt + h;\\n        if (tk < cnt) {\\n          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;\\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\\n        }\\n      }\\n      if (q == nA - 1) {\\n        __threadfence();\\n        __syncwarp();\\n        if (lane == 0) {\\n          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;\\n          for (int jj = jf; jj <= jl; ++jj) {\\n            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);\\n            atomicAdd(p.doneA + jj, b - a);\\n          }\\n        }\\n      }\\n    } else {\\n      const float gsc = p.gsB[ce] * TWO62;\\n      const int n0 = rb * 16 + gg;\\n      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\\n#pragma unroll\\n      for (int h = 0; h < 2; ++h) {\\n        const int tk = 2 * tt + h;\\n        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\\n        float sq = v0f * v0f + v1f * v1f;\\n        if (tk < cnt) {\\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\\n        }\\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\\n      }\\n    }\\n  }\\n  __threadfence();\\n  WS_JOIN();\\n}\\n#endif\\n\\ntemplate <bool BIG, bool PB>\\n__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {\\n  const float rG = __fdividef(1.f, (float)G);\\n  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;\\n  auto fcost = [](long long k) -> long long {\\n    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);\\n    return k > 0 ? (long long)fc * k : 0;\\n  };\\n  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);\\n  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;\\n  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;\\n  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };\\n  const long long WG = W(G);\\n  if (nF > 0 && WG > 0) {\\n    const float sc = __fdividef((float)nS, (float)WG);\\n    auto split = [&](int x) -> int {\\n      if (x >= G) return nS;\\n      const int v = __float2int_rz((float)W(x) * sc);\\n      return v < nS ? v : nS;\\n    };\\n    v0 = split(c); v1 = split(c + 1);\\n  } else {\\n    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);\\n  }\\n}\\n\\n#if OKC_WGS\\n#define OKC_WGSNX 3\\nconstexpr int WGS_NS = 3;\\nconstexpr int WGS_NX = OKC_WGSNX;\\nconstexpr int WGS_NT = FT_T / 8;\\nconstexpr int WGS_PIECE = 9216;\\nconstexpr int WGS_XS = WGS_NT * 4096;\\nconstexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;\\nstatic_assert(BX_E + WGS_NX <= 24, "WGS barriers");\\nconstexpr int WGS_SLOTS = 160;\\nconstexpr int WGS_FIXW = WGS_NT * 512;\\nconstexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;\\n__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {\\n  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;\\n}\\n__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {\\n  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;\\n}\\n#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207\\n#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174\\nconstexpr unsigned long long wgs_pack8(const int (&c)[8]) {\\n  unsigned long long r = 0;\\n  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);\\n  return r;\\n}\\nconstexpr int WGS_CA[8] = {OKC_WGSA};\\nconstexpr int WGS_CB[8] = {OKC_WGSB};\\nconstexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);\\nstatic_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");\\n__device__ __forceinline__ int wgs_cost(int pb, int cnt) {\\n  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);\\n}\\n#define OKC_WGSREORD 1\\n#define OKC_GATHB 8\\n#define OKC_WGSPR 1\\n#define OKC_WGSDFIN 2\\n#define OKC_WGSFCI 3\\n#define OKC_WGSGS 2\\n__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {\\n  (void)tag;\\n  mbar_wait(bar, parity);\\n}\\ntemplate <int NTT> struct WGSMMA;\\ntemplate <> struct WGSMMA<1> {\\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\\\\n"\\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\\\\n"\\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n};\\ntemplate <> struct WGSMMA<2> {\\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\\\\n"\\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\\\\n"\\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n};\\ntemplate <> struct WGSMMA<3> {\\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\\\\n"\\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\\\\n"\\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n};\\ntemplate <> struct WGSMMA<4> {\\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\\\\n"\\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\\\\n"\\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n};\\ntemplate <> struct WGSMMA<5> {\\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\\\\n"\\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\\\\n"\\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n};\\ntemplate <> struct WGSMMA<6> {\\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\\\\n"\\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\\\\n"\\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n};\\ntemplate <> struct WGSMMA<7> {\\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\\\\n"\\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\\\\n"\\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n};\\ntemplate <> struct WGSMMA<8> {\\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\\\\n"\\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\\\\n"\\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\\n  }\\n};\\n__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {\\n  const int ue = ((g1 - 1) >> 4) << 4;\\n  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;\\n}\\n__device__ void wgs_ranges(const Params& p, Smem& S);\\n__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {\\n  WS_JOIN();\\n  if ((TIDX & 31) != 0) return;\\n  int ws = 0, n = 0;\\n  uint32_t wph = 0;\\n#pragma unroll 1\\n  for (int pb = 0; pb < 2; ++pb) {\\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\\n    const int ubl = pb ? 4 : 5;\\n    const unsigned char* base = pb ? p.wBs : p.wAs;\\n#pragma unroll 1\\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\\n      if (gs == g1) gs = g0;\\n      const int u = gs >> 4, st = gs & 15;\\n      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);\\n      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);\\n      uint64_t* bar = S.bars + BW_F + ws;\\n      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;\\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\\\n"\\n                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\\n      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }\\n    }\\n  }\\n}\\nconstexpr int WGS_XROWS = EMAX + 8 * JMAX;\\n__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {\\n  asm volatile("bar.sync 7, %0;\\\\n" ::"n"(NT + 32) : "memory");\\n  if ((TIDX & 31) == 0) wgs_ranges(p, S);\\n  __syncwarp();\\n  WS_JOIN();\\n  if ((TIDX & 31) != 0) return;\\n  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\\n  int xs = 0, n = 0;\\n  uint32_t xph = 0;\\n#pragma unroll 1\\n  for (int pb = 0; pb < 2; ++pb) {\\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\\n    const int ubl = pb ? 4 : 5;\\n    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;\\n    int curj = -1, npad = 8;\\n    const __nv_bfloat16* jb = xsrc;\\n#pragma unroll 1\\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\\n      if (gs == g1) gs = g0;\\n      const int u = gs >> 4, st = gs & 15;\\n      const int j = u >> ubl;\\n      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);\\n      if (j != curj) {\\n        curj = j;\\n        npad = ((S.jC[j] + 7) >> 3) << 3;\\n        jb = xsrc + (size_t)S.jrow[j] * HD;\\n        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }\\n      }\\n      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }\\n      uint64_t* bar = S.bars + BX_F + xs;\\n      const uint32_t bytes = (uint32_t)npad * 512u;\\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");\\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\\\n"\\n                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");\\n      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }\\n    }\\n  }\\n}\\n__device__ void wgs_gather(const Params& p, Smem& S) {\\n  const int tid = TIDX, nj = S.njF + S.njS;\\n  const int R = S.jrow[nj];\\n  const float rG = __fdividef(1.f, (float)gridDim.x);\\n  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);\\n  int j = 0;\\n  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");\\n  constexpr int GB = OKC_GATHB;\\n  for (int qb = q0; qb < q1; qb += GB) {\\n    uint4 v[GB];\\n    uint4* d[GB];\\n#pragma unroll\\n    for (int k = 0; k < GB; ++k) {\\n      const int q = qb + k;\\n      d[k] = nullptr;\\n      if (q < q1) {\\n        while (S.jrow[j + 1] <= q) ++j;\\n        const int r = q - S.jrow[j], cnt = S.jC[j];\\n        if (r < cnt) {\\n          const int ntt = (cnt + 7) >> 3;\\n          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));\\n          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);\\n        }\\n      }\\n    }\\n#pragma unroll\\n    for (int k = 0; k < GB; ++k)\\n      if (d[k]) *d[k] = v[k];\\n  }\\n  CTA_SYNC();\\n  if (tid == 0) {\\n    int jj = 0;\\n    for (int q = q0; q < q1;) {\\n      while (S.jrow[jj + 1] <= q) ++jj;\\n      const int e = min(q1, S.jrow[jj + 1]);\\n      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\\\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");\\n      q = e;\\n    }\\n  }\\n}\\nstruct WgsPend { int kind, u, slot, nst; };\\ntemplate <bool PB>\\n__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {\\n  const int lane = TIDX & 31, g = lane >> 2, t = lane & 3;\\n  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];\\n  if (!PB) {\\n    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;\\n    const float gsc = p.gsA[e] * TWO62;\\n    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);\\n#pragma unroll\\n    for (int h = 0; h < 2; ++h) {\\n      const int tk = nt * 8 + 2 * t + h;\\n      if (tk < cnt) {\\n        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;\\n        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\\n        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),\\n                     __float2bfloat16(probe_q(v)));\\n      }\\n    }\\n  } else {\\n    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;\\n    const float gsc = p.gsB[e] * TWO62;\\n    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;\\n#pragma unroll\\n    for (int h = 0; h < 2; ++h) {\\n      const int tk = tok0 + h;\\n      if (tk < cnt) {\\n        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);\\n        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);\\n      }\\n    }\\n  }\\n}\\ntemplate <bool PB>\\n__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {\\n  if (pd.kind == 0) return;\\n  const int tid = TIDX, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;\\n  constexpr int UBL = PB ? 4 : 5;\\n  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);\\n  asm volatile("bar.sync %0, 128;\\\\n" ::"r"(3 + wg) : "memory");\\n  if (pd.kind == 1) {\\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");\\n    pd.kind = 0;\\n    return;\\n  }\\n  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;\\n  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;\\n  if constexpr (DF) {\\n  if (pd.kind == 2) {\\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\\\n" ::"l"(fc), "r"(pd.nst) : "memory");\\n    pd.kind = 0;\\n    return;\\n  }\\n  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }\\n  asm volatile("bar.sync %0, 128;\\\\n" ::"r"(3 + wg) : "memory");\\n  pd.kind = 0;\\n  } else {\\n  if (wt == 0) {\\n    int old;\\n    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\\\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");\\n    S.wglast[wg] = old + pd.nst == 16;\\n  }\\n  asm volatile("bar.sync %0, 128;\\\\n" ::"r"(3 + wg) : "memory");\\n  const bool last = S.wglast[wg];\\n  pd.kind = 0;\\n  if (!last) return;\\n  }\\n  asm volatile("fence.acq_rel.gpu;\\\\n" ::: "memory");\\n  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;\\n  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;\\n  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {\\n    float4 v[2];\\n#pragma unroll\\n    for (int k = 0; k < 2; ++k)\\n      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));\\n#pragma unroll\\n    for (int k = 0; k < 2; ++k)\\n      if (nt0 + k < ntt) {\\n        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);\\n        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};\\n        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);\\n      }\\n  }\\n  if (wt == 0) *fc = 0;\\n  if (!PB) {\\n    asm volatile("bar.sync %0, 128;\\\\n" ::"r"(3 + wg) : "memory");\\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");\\n  }\\n}\\ntemplate <bool PB, int NTT>\\n__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,\\n                                        int& seq, WgsPend& pd) {\\n  const int tid = TIDX, lane = tid & 31;\\n  const int warp = WARP_IDX(tid);\\n  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;\\n  constexpr int UBL = PB ? 4 : 5;\\n  const uint32_t k16c = 16u + p.zero;\\n  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);\\n  float d[WGS_NT][4];\\n  constexpr int GS = OKC_WGSGS;\\n  uint32_t af[2][GS][4];\\n  int prev = -1;\\n  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);\\n  const unsigned char* pc0 = ring + wg * WGS_PIECE;\\n  auto stage = [&](auto first) {\\n    constexpr bool FIRST = decltype(first)::value;\\n    const int ws = seq % WGS_NS, xs = seq % WGS_NX;\\n    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);\\n    const unsigned char* pc = pc0 + ws * UNIT_BYTES;\\n    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);\\n    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));\\n    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);\\n    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);\\n#pragma unroll\\n    for (int lg = 0; lg < 4; ++lg) {\\n      const uint4 cwg = cwn;\\n      const uint2 scg = scn;\\n      if (lg < 3) {\\n        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);\\n        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);\\n      } else if (lane == 0) {\\n        mbar_arrive1(S.bars + BW_E + ws);\\n      }\\n#pragma unroll\\n      for (int h = 0; h < 4 / GS; ++h) {\\n        const int ci = lg * (4 / GS) + h;\\n#pragma unroll\\n        for (int jj = 0; jj < GS; ++jj) {\\n          const int js = h * GS + jj;\\n          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;\\n          uint32_t r0, r1, r2, r3;\\n          dq4(q, r0, r1, r2, r3);\\n          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;\\n          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;\\n          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);\\n          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);\\n        }\\n        wg_fence();\\n#pragma unroll\\n        for (int jj = 0; jj < GS; ++jj) {\\n          if (FIRST && ci == 0 && jj == 0)\\n            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);\\n          else\\n            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],\\n                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));\\n        }\\n        wg_commit();\\n        wg_wait<1>();\\n        if (ci == 0) {\\n          if (prev >= 0) {\\n            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\\n            prev = -1;\\n          }\\n        }\\n        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);\\n      }\\n    }\\n    prev = xs;\\n    ++seq;\\n  };\\n  stage(std::true_type{});\\n#pragma unroll 1\\n  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});\\n  wg_wait<0>();\\n  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\\n  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }\\n  if (slot >= 0) {\\n    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;\\n#pragma unroll\\n    for (int nt = 0; nt < NTT; ++nt)\\n      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\\\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),\\n                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");\\n    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};\\n    return;\\n  }\\n  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;\\n#pragma unroll\\n  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);\\n  if (!PB) pd = WgsPend{1, u, -1, 0};\\n}\\ntemplate <bool PB>\\n__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {\\n  constexpr int UBL = PB ? 4 : 5;\\n  WgsPend pd{0, 0, 0, 0};\\n#pragma unroll 1\\n  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {\\n    if (gs >= ge) {\\n      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);\\n      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;\\n    }\\n    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));\\n    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));\\n    const int ntt = (S.jC[u >> UBL] + 7) >> 3;\\n    switch (ntt) {\\n      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;\\n      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;\\n      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;\\n      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;\\n      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;\\n      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;\\n      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;\\n      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;\\n    }\\n    gs += s1 - s0;\\n  }\\n  wgs_flush<PB>(p, S, pd);\\n}\\n__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {\\n  uint32_t acc = 0, accB = 0;\\n  for (int j = 0; j < nj; ++j) {\\n    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;\\n    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;\\n    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;\\n  }\\n  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;\\n  S.wtot = acc; S.wtotB = accB;\\n}\\n__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {\\n  const int* pre = pb ? S.wcpB : S.wcp;\\n  int lo = 0, hi = nj;\\n  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }\\n  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);\\n  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);\\n}\\n__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {\\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\\n  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);\\n  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);\\n}\\n__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {\\n  const int nj = S.njF + S.njS;\\n  wgs_prefix(S, nj);\\n  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);\\n  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);\\n}\\n__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {\\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\\n  const int j = s >> (9 - pb);\\n  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);\\n  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);\\n  if (c > G - 1) c = G - 1;\\n  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;\\n  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;\\n  return c;\\n}\\n#endif\\n\\ntemplate <bool PB, bool BIG>\\n__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {\\n  const int njF = S.njF, njS = S.njS;\\n  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;\\n  const int nS = njS * rbs, nF = njF * ubs;\\n#if OKC_TINY\\n  if (nF > 0) __trap();\\n#else\\n  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }\\n#endif\\n  const int G = gridDim.x, c = blockIdx.x;\\n  int v0, v1;\\n  const int nSs = nS - dyn_pool(nS, G);\\n  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);\\n  int cB0 = 0, cBn = 0;\\n  bool cpf = false;\\n  if (!PB) {\\n    const int nFB = njF * UB_B;\\n    if (c >= nFB) {\\n      int b1;\\n      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);\\n      cBn = b1 - cB0;\\n      cpf = OKC_CPFF || njF == 0;\\n    }\\n  }\\n#if OKC_WS\\n  (void)cpf; (void)cBn;\\n  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);\\n#else\\n  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,\\n                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);\\n#endif\\n}\\n\\n__device__ __forceinline__ float* ss_cur() {\\n#if OKC_WGS\\n  unsigned long long v;\\n  asm volatile("ld.volatile.shared.u64 %0, [%1];\\\\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));\\n  return reinterpret_cast<float*>(v);\\n#else\\n  return reinterpret_cast<const Smem*>(smem_raw)->ssp;\\n#endif\\n}\\ntemplate <bool BIG>\\n__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {\\n  Smem& S = *reinterpret_cast<Smem*>(smem_raw);\\n  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);\\n  const int tid = TIDX;\\n  DBG(0);\\n  asm volatile("griddepcontrol.wait;\\\\n" ::: "memory");\\n#if OKC_WS\\n  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }\\n#endif\\n#if OKC_WGS\\n  if (tid >= NT) {\\n    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\\n    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\\n    return;\\n  }\\n#endif\\n#if FAST1_ON\\n  if (tid >= NT - 32) {\\n    const int ln = tid & 31;\\n#if OKC_SPLIT\\n    S.fcnt[ln] = 0;\\n    __syncwarp();\\n    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {\\n      const int i = i0 + ln;\\n      int e = -1;\\n      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }\\n      const unsigned peers = __match_any_sync(0xffffffffu, e);\\n      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));\\n    }\\n    __syncwarp();\\n    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;\\n#pragma unroll\\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }\\n    const int njob = __shfl_sync(0xffffffffu, jincl, 31);\\n    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);\\n    const float rG1 = __fdividef(1.f, (float)gridDim.x);\\n    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);\\n    const int n1 = min(OKC_FAST1, v11 - v01);\\n    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];\\n#pragma unroll\\n    for (int i = 0; i < OKC_FAST1; ++i) {\\n      const int jj = (v01 + i) >> RB_A_LOG;\\n      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;\\n    }\\n#elif OKC_F1EARLY\\n    uint32_t m = 0;\\n    const int E8 = p.M * 8;\\n    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;\\n    if (ln == 0) {\\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\\n      asm volatile("fence.mbarrier_init.release.cluster;\\\\n" ::: "memory");\\n    }\\n    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\\n    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\\n    for (int i = ln + 64; i < E8; i += 32) {\\n      const int e = __ldg(p.topk_ids + i) - p.lo;\\n      if (e >= 0 && e < p.nloc) m |= 1u << e;\\n    }\\n    m = __reduce_or_sync(0xffffffffu, m);\\n#endif\\n    if (ln == 0) {\\n#if OKC_SPLIT || !OKC_F1EARLY\\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\\n      asm volatile("fence.mbarrier_init.release.cluster;\\\\n" ::: "memory");\\n#endif\\n#if OKC_SPLIT\\n      const int v0 = v01, n = n1;\\n#else\\n      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);\\n      const float rG = __fdividef(1.f, (float)gridDim.x);\\n      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\\n      const int n = min(OKC_FAST1, v1 - v0);\\n#endif\\n      asm volatile("fence.proxy.async.shared::cta;\\\\n" ::: "memory");\\n#if OKC_SPLIT\\n#pragma unroll\\n      for (int i = 0; i < OKC_FAST1; ++i) {\\n        if (i >= n) break;\\n        const int v = v0 + i;\\n        const int e = fex[i];\\n#else\\n      for (int i = 0; i < n; ++i) {\\n        const int v = v0 + i;\\n        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);\\n#endif\\n        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;\\n        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;\\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\\\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");\\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\\\n"\\n                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");\\n      }\\n      S.preissued = n > 0 ? n : 0;\\n    }\\n  }\\n#endif\\n  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)\\n    asm volatile("prefetch.global.L2 [%0];\\\\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));\\n  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {\\n    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;\\n    uint32_t b;\\n    if (ex == 15 && mt == 7) {\\n      b = 0xFFFFu;\\n    } else {\\n      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);\\n      v *= 0x1p64f;\\n      b = __float_as_uint(sgn ? -v : v) >> 16;\\n    }\\n    S.lut[i] = b | (b << 16);\\n  }\\n  if (tid == 0) {\\n#if !FAST1_ON\\n#if OKC_WGS\\n    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\\n#else\\n    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\\n#endif\\n    asm volatile("fence.mbarrier_init.release.cluster;\\\\n" ::: "memory");\\n    S.preissued = 0;\\n#endif\\n    S.seq = 0;\\n    S.fseq = 0;\\n    S.preissuedB = 0;\\n    S.xbuf_ptr = xbuf;\\n    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);\\n    S.gen = gen;\\n    S.ssp = (gen & 1) ? p.ss1 : p.ss;\\n  }\\n#if SKDYN\\n  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;\\n#endif\\n  route(p, S);\\n#if OKC_WGS && OKC_WGSPR\\n  __threadfence_block();\\n  asm volatile("bar.arrive 7, %0;\\\\n" ::"n"(NT + 32) : "memory");\\n#endif\\n  DBG(1);\\n  {\\n    float* other = (S.gen & 1) ? p.ss : p.ss1;\\n    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;\\n    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;\\n  }\\n#if OKC_WS\\n  if (tid == 0) {\\n    const int G = gridDim.x, c = blockIdx.x;\\n    const float rG = __fdividef(1.f, (float)G);\\n    const int nA = S.njS * RB_A, nB = S.njS * RB_B;\\n    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);\\n    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);\\n  }\\n  WS_JOIN();\\n#endif\\n#if OKC_WGS\\n  if (tid < 32) {\\n    const int nj = S.njF + S.njS;\\n    int carry = 0;\\n    for (int j0 = 0; j0 < nj; j0 += 32) {\\n      const int j = j0 + tid;\\n      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;\\n      int incl = v;\\n#pragma unroll\\n      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }\\n      if (j < nj) S.jrow[j] = carry + incl - v;\\n      carry += __shfl_sync(0xffffffffu, incl, 31);\\n    }\\n    if (tid == 0) S.jrow[nj] = carry;\\n  }\\n  CTA_SYNC();\\n  wgs_gather(p, S);\\n  DBG(7);\\n  WS_JOIN();\\n  DBG(6);\\n  {\\n    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\\n    int seq = 0;\\n    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);\\n    DBG(2);\\n    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);\\n    DBG(3);\\n  }\\n#else\\n  run_phase<false, BIG>(p, S, xbuf);\\n  DBG(2);\\n  run_phase<true, BIG>(p, S, xbuf);\\n  DBG(3);\\n#endif\\n#if OKC_WS\\n  WS_JOIN();\\n#endif\\n  asm volatile("griddepcontrol.launch_dependents;\\\\n" ::: "memory");\\n#if OKC_FINPF && OKC_FINCOL && !OKC_WGS\\n  constexpr int FSEGP = HD / (NT * 4);\\n  const int itp = blockIdx.x;\\n  const bool hasp = itp < p.M * FSEGP;\\n  const int tkp = hasp ? itp / FSEGP : 0;\\n  int qvp[8];\\n  float wvp[8];\\n#pragma unroll\\n  for (int s = 0; s < 8; ++s) {\\n    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;\\n    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;\\n  }\\n#endif\\n  CTA_SYNC();\\n  if (tid == 0) {\\n    int* bc = p.ctr + 4 + (S.gen & 1);\\n    __threadfence();\\n    const int old = atomicAdd(bc, 1);\\n    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);\\n    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);\\n  }\\n  CTA_SYNC();\\n  DBG(4);\\n  {\\n    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;\\n    if (i0 < 2) p.ctr[i0] = 0;\\n    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;\\n#if OKC_WGS\\n    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;\\n    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;\\n#endif\\n  }\\n#if OKC_WGS && OKC_WGSFINSS\\n  {\\n    static_assert(HD == NT * 8, "8 columns per thread");\\n    float* red = reinterpret_cast<float*>(xbuf);\\n    const int lane = tid & 31, warp = WARP_IDX(tid);\\n    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\\n      int qv[8];\\n#pragma unroll\\n      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];\\n      float ps[8];\\n#pragma unroll\\n      for (int sl = 0; sl < 8; ++sl) {\\n        ps[sl] = 0.f;\\n        if (qv[sl] >= 0) {\\n          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;\\n          const float4 a = __ldcg(src), b = __ldcg(src + 1);\\n          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;\\n        }\\n      }\\n#pragma unroll\\n      for (int sl = 0; sl < 8; ++sl)\\n        if (qv[sl] >= 0) {\\n#pragma unroll\\n          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);\\n        }\\n      if (lane == 0) {\\n#pragma unroll\\n        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];\\n      }\\n      CTA_SYNC();\\n      if (tid < 8) {\\n        float tsum = 0.f;\\n        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];\\n        red[NW * 8 + tid] = tsum;\\n      }\\n      CTA_SYNC();\\n      float acc[8];\\n#pragma unroll\\n      for (int i = 0; i < 8; ++i) acc[i] = 0.f;\\n#pragma unroll\\n      for (int sl = 0; sl < 8; ++sl)\\n        if (qv[sl] >= 0) {\\n          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);\\n          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;\\n          const float4 a = __ldcg(src), b = __ldcg(src + 1);\\n          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;\\n          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;\\n        }\\n      uint4 o;\\n      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);\\n#pragma unroll\\n      for (int i = 0; i < 4; ++i) {\\n        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\\n        ow[i] = *reinterpret_cast<uint32_t*>(&v);\\n      }\\n      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;\\n      CTA_SYNC();\\n    }\\n  }\\n#elif OKC_FINCOL\\n  constexpr int FSEG = HD / (NT * 4);\\n  int it0 = blockIdx.x;\\n  if (hasp) {\\n    const int col = (itp % FSEG) * (NT * 4) + tid * 4;\\n    float ssv[8];\\n    float4 yv[8];\\n#pragma unroll\\n    for (int s = 0; s < 8; ++s) {\\n      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;\\n      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);\\n    }\\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\\n#pragma unroll\\n    for (int s = 0; s < 8; ++s) {\\n      if (qvp[s] >= 0) {\\n        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);\\n        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;\\n      }\\n    }\\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\\n    uint2 o;\\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\\n    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;\\n  }\\n  it0 += gridDim.x;\\n  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {\\n    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;\\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\\n#pragma unroll\\n    for (int s = 0; s < 8; ++s) {\\n      const int q = S.pos[tk * 8 + s];\\n      if (q >= 0) {\\n        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);\\n        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));\\n        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;\\n      }\\n    }\\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\\n    uint2 o;\\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\\n    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;\\n  }\\n#else\\n  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\\n    float acc[16];\\n#pragma unroll\\n    for (int i = 0; i < 16; ++i) acc[i] = 0.f;\\n#pragma unroll\\n    for (int s = 0; s < 8; ++s) {\\n      const int q = S.pos[tk * 8 + s];\\n      if (q >= 0) {\\n        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);\\n        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;\\n#pragma unroll\\n        for (int i = 0; i < 4; ++i) {\\n          float4 v = __ldcg(src + i);\\n          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;\\n        }\\n      }\\n    }\\n    uint4 o[2];\\n    uint32_t* ow = reinterpret_cast<uint32_t*>(o);\\n#pragma unroll\\n    for (int i = 0; i < 8; ++i) {\\n      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\\n      ow[i] = *reinterpret_cast<uint32_t*>(&v);\\n    }\\n    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);\\n    dst[0] = o[0]; dst[1] = o[1];\\n  }\\n#endif\\n  DBG(5);\\n}\\n\\n}\\n\\n#include <torch/extension.h>\\n#include <ATen/cuda/CUDAContext.h>\\n\\nstatic size_t okc_smem_bytes() {\\n  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;\\n#if OKC_WGS\\n  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;\\n#endif\\n  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);\\n  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;\\n  return base + (xa > xb ? xa : xb);\\n}\\n\\nstatic int g_okc_pdl = 0;\\n\\nvoid okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }\\n\\nvoid okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,\\n             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {\\n  okc::Params p;\\n  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();\\n  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();\\n  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();\\n  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();\\n  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();\\n  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }\\n  else { p.wAn = p.wAf; p.wBn = p.wBf; }\\n#if OKC_WGS\\n  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");\\n  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,\\n              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");\\n  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();\\n#else\\n  p.wAs = nullptr; p.wBs = nullptr;\\n#endif\\n  p.zero = 0;\\n  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();\\n  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;\\n#if OKC_WGS && OKC_RLOAD\\n  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");\\n#endif\\n  int* ib = (int*)scratch[0].data_ptr();\\n  p.ctr = ib; p.doneA = ib + 8;\\n  p.ss = (float*)scratch[1].data_ptr();\\n  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");\\n  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);\\n  p.ybuf = p.ss + okc::EMAX;\\n  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();\\n#if OKC_WGS\\n  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,\\n              "OKC_WGS needs xA / xB after inter (scratch[2])");\\n  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;\\n  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;\\n  p.xready = ib + 8 + 512;\\n  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;\\n#else\\n  p.xA = p.xB = nullptr;\\n  p.xready = nullptr;\\n  p.doneAs = nullptr;\\n#endif\\n  p.out = (__nv_bfloat16*)out.data_ptr();\\n  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;\\n  static bool attr = false;\\n  size_t sm = okc_smem_bytes();\\n  if (!attr) {\\n    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\\n    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\\n    (void)e0; (void)e1;\\n    attr = true;\\n  }\\n  cudaStream_t st = at::cuda::getCurrentCUDAStream();\\n  if (g_okc_pdl) {\\n    cudaLaunchConfig_t cfg = {};\\n    cfg.gridDim = dim3((unsigned)grid);\\n    cfg.blockDim = dim3(okc::NTL);\\n    cfg.dynamicSmemBytes = sm;\\n    cfg.stream = st;\\n    cudaLaunchAttribute at[1];\\n    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\\n    at[0].val.programmaticStreamSerializationAllowed = 1;\\n    cfg.attrs = at;\\n    cfg.numAttrs = 1;\\n    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);\\n    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);\\n    return;\\n  }\\n  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);\\n  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);\\n}\\n\\n\\n\'',
    'MID_DEFINES += ("-DOKC_WSH0=1", "@helper0")',
    '',
    'import ctypes as _C',
    'import threading as _ContextThreading',
    '',
    '_CONTEXT_TLS = _ContextThreading.local()',
    '_CONTEXT_API = None',
    '',
    'def _context_api():',
    '    global _CONTEXT_API',
    '    if _CONTEXT_API is None:',
    '        api = _C.CDLL("libcuda.so.1")',
    '        for name, args in (',
    '            ("cuCtxGetCurrent", [_C.POINTER(_C.c_void_p)]),',
    '            ("cuCtxGetDevice", [_C.POINTER(_C.c_int)]),',
    '            ("cuDeviceGet", [_C.POINTER(_C.c_int), _C.c_int]),',
    '            ("cuDevicePrimaryCtxRetain", [_C.POINTER(_C.c_void_p), _C.c_int]),',
    '            ("cuCtxSetCurrent", [_C.c_void_p]),',
    '        ):',
    '            function = getattr(api, name)',
    '            function.argtypes, function.restype = args, _C.c_int',
    '        _CONTEXT_API = api',
    '    return _CONTEXT_API',
    '',
    'def _context_check(status, operation):',
    '    if status:',
    '        raise RuntimeError(f"{operation} failed with CUDA driver status {status}")',
    '',
    'def _bind_context(x):',
    '    index = x.device.index if x.device.index is not None else 0',
    '    if getattr(_CONTEXT_TLS, "device", None) == index:',
    '        return',
    '    api = _context_api()',
    '    context = _C.c_void_p()',
    '    _context_check(api.cuCtxGetCurrent(_C.byref(context)), "cuCtxGetCurrent")',
    '    current_device = _C.c_int(-1)',
    '    if context.value:',
    '        _context_check(api.cuCtxGetDevice(_C.byref(current_device)), "cuCtxGetDevice")',
    '    if not context.value or current_device.value != index:',
    '        device, primary = _C.c_int(), _C.c_void_p()',
    '        _context_check(api.cuDeviceGet(_C.byref(device), index), "cuDeviceGet")',
    '        _context_check(api.cuDevicePrimaryCtxRetain(_C.byref(primary), device), "cuDevicePrimaryCtxRetain")',
    '        _context_check(api.cuCtxSetCurrent(primary), "cuCtxSetCurrent")',
    '    _CONTEXT_TLS.device = index',
    '',
    '_context_parent_kernel = kernel_fn',
    '',
    'def kernel_fn(data, state):',
    '    _bind_context(data["hidden_states"])',
    '    return _context_parent_kernel(data, state)',
]
