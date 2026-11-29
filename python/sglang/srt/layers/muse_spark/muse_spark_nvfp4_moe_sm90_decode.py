"""Routed NVFP4 expert MLP for 1..479 tokens on sm_90a (H100 / H200), built with NVRTC at first use.

Weights stay NVFP4; BF16 where SGLang has BF16; FP32 accumulation and norm math. 480+ tokens: the prefill module."""

import torch

from sglang.srt.layers.muse_spark.muse_spark_moe_share import WAIT_S
from sglang.srt.layers.muse_spark.muse_spark_sm90_launch import (
    _BF16_CVT,
    _BMUL,
    _BMULH,
    _DEC8,
    _DONE_WAIT,
    _GRIDDEP,
    _SCALE2,
    _SCALE4,
    _TYPES,
    _WGMMA_SYNC,
    Kernels,
    wgmma_fn,
)

# fmt: off

_WARP_LANE = r"""  const unsigned F = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const unsigned lt = (1u << lane) - 1u;"""
_NORM_W = r"""  const float4 w = make_float4(bf2f((u16)(wv.x & 0xFFFF)), bf2f((u16)(wv.x >> 16)), bf2f((u16)(wv.y & 0xFFFF)),
                               bf2f((u16)(wv.y >> 16)));
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);"""
_Y_ACC4 = r"""      const uint2 y = *(const uint2*)(Y + (size_t)p * KD + col);
      acc.x += bf2f((u16)(y.x & 0xFFFF)) * w.x * r; acc.y += bf2f((u16)(y.x >> 16)) * w.y * r;
      acc.z += bf2f((u16)(y.y & 0xFFFF)) * w.z * r; acc.w += bf2f((u16)(y.y >> 16)) * w.w * r;"""
_UNROLL2 = r"""#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll"""

def _fragment_registers(fragment: str, row: int) -> str:
  return ", ".join(f"{fragment}[{row}][{i}]" for i in range(4))

def _decode_fragment(op: str, packed: str, scales: str, dst: str, indent: int) -> str:
  """Unroll one four-word weight fragment into its four MMA register rows."""
  return "\n".join(
    f"{' ' * indent}{op}({packed}.{word}, {scales}, kc, {_fragment_registers(dst, row)});"
    for row, word in enumerate("xyzw")
  )

def _mma_fragments(group: str, x0: str, x1: str, indent: int) -> str:
  """Each activation register pair feeds A then B before advancing the K slice."""
  lines = []
  for row, x in enumerate((x0, x0, x1, x1)):
    lo, hi = "xy" if row % 2 == 0 else "zw"
    for acc, fragment in enumerate(("A", "B")):
      regs = _fragment_registers(fragment, row)
      lines.append(f"{' ' * indent}mma(acc[{acc}][{group}], {regs}, {x}.{lo}, {x}.{hi});")
  return "\n".join(lines)

_DEC8_A = _decode_fragment("dec8", "q0", "sa", "A", 8)
_DEC8_B = _decode_fragment("dec8", "q1", "sb", "B", 8)
_CP_W = r"""          cp16h(wsm + lb * WSB, wb0 + buf * 32, polw);
          cp16h(wsm + lb * WSB + 512, wb1 + buf * 32, polw);
          cp4h(ssm + lb * WSB, spb + buf * 32, polw);
#pragma unroll
          for (int i = 0; i < XCH; ++i)
            if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xb[i] + buf * 64, 16);"""
_KWAIT = r"""      if (KST % ST && step >= KST) break;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      if (GT == 32 && SYNCW) __syncwarp();  // one-warp K slice
      else if (KS == 1) __syncthreads();
      else bar(1 + kp, GT);
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;"""
_PREP2_POS = r"""#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) {
    const int p = tid + 1024 * k;
    if (p < npairs) {
      int q = -1;
      if (rk_[k] >= 0) { q = off[id_[k] - lstart] + rk_[k]; stok[q] = p >> 3; }
      pos[p] = q;
    }
  }"""
_Y_ACC8 = r"""#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (ps[s] >= 0) {
        acc.x += bf2f((u16)(y[s].x & 0xFFFF)) * w.x * r[s]; acc.y += bf2f((u16)(y[s].x >> 16)) * w.y * r[s];
        acc.z += bf2f((u16)(y[s].y & 0xFFFF)) * w.z * r[s]; acc.w += bf2f((u16)(y[s].y >> 16)) * w.w * r[s];
      }
    }"""
_OUT_STORE = r"""  uint2 v;
  v.x = (u32)f2bf(acc.x) | ((u32)f2bf(acc.y) << 16);
  v.y = (u32)f2bf(acc.z) | ((u32)f2bf(acc.w) << 16);
  *(uint2*)(out + (size_t)t * KD + col) = v;"""
_X_PTRS = r"""    const u16 *xb0 = xsrc[0] + (s0 + ST - 1) * 64, *xb1 = xsrc[1] + (s0 + ST - 1) * 64;
    const u16 *xb2 = xsrc[XCH > 2 ? 2 : 0] + (s0 + ST - 1) * 64, *xb3 = xsrc[XCH > 3 ? 3 : 0] + (s0 + ST - 1) * 64;  // NG > 4
    if constexpr (KX) { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0)); }  // KX: no xb1 at NG <= 2
    else { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1));  }"""
_W_FRAG = r"""      const uint4 q0 = *(const uint4*)(wq + buf * GB_SS);
      const uint4 q1 = *(const uint4*)(wq + buf * GB_SS + 512);
      const u32 sv = *(const u32*)(wsv + buf * GB_SS);
      if constexpr (PBDV) __syncthreads();
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;"""
_CP_W_L1 = r"""          {
            cp16h(wsm + lb * GB_SS, wb + buf * 512, polw);
            cp16h(wsm + lb * GB_SS + 512, wb2 + buf * 512, polw);
            cp4h(ssm + lb * GB_SS, wbs + buf * 128, polw);
          }
          if (xok[0]) cp16(xd[0] + lb * XSB, xb0 + buf * 64, 16);
          if (!KX && xok[1]) cp16(xd[1] + lb * XSB, xb1 + buf * 64, 16);"""
_GW_KLOOP = r"""  constexpr int KG = KLOOP & 7;
  extern __shared__ __align__(1024) unsigned char gw_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
  unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);"""
_GW_HEAD = r"""  extern __shared__ __align__(1024) unsigned char gw_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
  unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
  griddep_launch();"""

KD = 4096  # D_HIDDEN == D_EXPERT
# one warp lane per local expert; build() leaves other counts on stock Marlin
N_LOCAL = 32

_ROUTE_ORDER_UNITS = r"""    const unsigned F = 0xffffffffu;
    const int c = cnt[tid];
    int r = 0;
#pragma unroll 8
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(F, c, j);
      r += cj > c || (cj == c && j < tid);
    }
    int inc = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (tid >= d) inc += v; }
    off[tid] = inc - c;
    int pr = r;
    if (tc == 32) {  // zig-zag non-empty experts: largest, smallest, 2nd largest, ...
      const int n = __popc(__ballot_sync(F, c > 0));
      if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;
    }
    order[pr] = tid;
    __syncwarp();
    const int e = order[tid];
    const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, inc - c, e);
    const int nu = (ce + tc - 1) / tc;
    int ub = nu;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (tid >= d) ub += v; }
    if (tid == 31) { nunits[0] = ub; if (nmain) nmain[0] = max(ub - ksl, 0); }  // nmain: main down grid's units (the last ksl go to the tail grid)
    int u = ub - nu;
"""
# opaque at G <= 2
_GEMM_STAGE_SRC = r"""    const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
    const u32* spb = sp + (s0 + ST - 1) * 32;
    const u16* xb[XCH];
#pragma unroll
    for (int i = 0; i < XCH; ++i) xb[i] = xsrc[i] + (s0 + ST - 1) * 64;
    if (G <= 2) {
      asm("" : "+l"(wb0), "+l"(wb1), "+l"(spb));
#pragma unroll
      for (int i = 0; i < XCH; ++i) asm("" : "+l"(xb[i]));
    }
"""
_DEC8S_AB = _decode_fragment("dec8s", "q0", "sa0, sa1", "A", 8) + "\n" + _decode_fragment("dec8s", "q1", "sb0, sb1", "B", 8) + "\n"
_GEMM_DECODE = (r"""      cp_commit();
      const uint4 q0 = *(const uint4*)((const unsigned char*)wq + buf * WSB);
      const uint4 q1 = *(const uint4*)((const unsigned char*)wq + buf * WSB + 512);
      const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);
      u32 A[4][4], B[4][4];
      if (FASTS && G <= 2) {
        u32 sa, sb;
        scale4_pair(sv, k16, sa, sb);
        {
""" + _DEC8_A + r"""
""" + _DEC8_B + r"""
        }
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        {
""" + _DEC8S_AB + r"""        }
      }
      const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;
""")
_GEMM_MMA_GROUP = r"""        const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
""" + _mma_fragments("g", "xa", "xb", 8) + "\n"
_ROUTE_LOAD_RANK = r"""  int id_[PREP2_PP], rk_[PREP2_PP];
#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) { const int p = tid + 1024 * k; id_[k] = p < npairs ? ids[p] : 0; }
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) cnt[tid] = 0;
  for (int i = tid; i < ndone; i += 1024) done[i] = 0;
  for (int i = tid; i < npairs; i += 1024) sumsq[i] = 0.f;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) {
    const int p = tid + 1024 * k, e = id_[k] - lstart;
    rk_[k] = p < npairs && e >= 0 && e < N_LOCAL ? atomicAdd(&cnt[e], 1) : -1;
  }
  __syncthreads();
"""
_GEMM_STEP_REFILL = (r"""      const int step = s0 + buf;
      if (KST % ST && step >= KST) break;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      if (GT == 32 && SYNCW) __syncwarp();  // one-warp K slice: no named barrier (they cap CTAs per SM)
      else if (KS == 1) __syncthreads();
      else bar(1 + kp, GT);
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (G <= 2) {
        {
""" + _CP_W + r"""
        }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
""" + _GEMM_DECODE + r"""""")
_GEMM_MMAS_ALL = (r"""#pragma unroll
      for (int g = 0; g < G; ++g) {
""" + _GEMM_MMA_GROUP + r"""      }
""")
_GEMM_STEP_LAST = (r"""      const int step = s0 + buf;
""" + _KWAIT + r"""
      if (G <= 2) {
        if (buf == 0) {  // ls = KST - 1
""" + _CP_W + r"""
        }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
""" + _GEMM_DECODE + r"""""")
_GEMM_MMAS_G0 = (r"""#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g >= 1) break;
""" + _GEMM_MMA_GROUP + r"""      }
""")
# mma.sync at MS, else WGMMA
_GW_DECODE_MMA = (r"""      cp_commit();
      {
      u32 A[4][4], B[4][4];
      if (FASTS && SC == 2) {
        u32 sa, sb;
        scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);
""" + _DEC8_B + r"""
""" + _DEC8_A + r"""
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS && SC == 1) scale4_rt(sv, OPQ ? k16 : blockDim.x >> 3, sa0, sa1, sb0, sb1);
        else if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
""" + _DEC8S_AB + r"""      }
      if constexpr (MS) {  // mma.sync on ldmatrix'd X (generic proxy only)
#pragma unroll
        for (int jj = 0; jj < 4; jj += 2) {
          const int xrow = lane & 7, xch = 2 * jj + (lane >> 3);
          u32 b0, b1, b2, b3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                       : "r"(xsm + buf * XSB + xrow * 128 + ((xch ^ (xrow & 7)) << 4)) : "memory");
          mma(acc[0], A[jj][0], A[jj][1], A[jj][2], A[jj][3], b0, b1);
          mma(acc[1], B[jj][0], B[jj][1], B[jj][2], B[jj][3], b0, b1);
          mma(acc[0], A[jj + 1][0], A[jj + 1][1], A[jj + 1][2], A[jj + 1][3], b2, b3);
          mma(acc[1], B[jj + 1][0], B[jj + 1][1], B[jj + 1][2], B[jj + 1][3], b2, b3);
        }
        if (step + 1 < NST) cp_wait<ST - 2>();  // step+1's own copies; next step's barrier publishes them
      } else {
      const u32 dl = (u32)wg_desc(xsm) + (u32)(buf * (XSB >> 4));
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
      wg_commit();
      if (step + 1 < NST) {  // step+1's own copies done, then proxy fence
        cp_wait<ST - 2>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // this thread's cp.async rows -> async proxy
      }
      wg_wait<0>();
      wg_pin<R>(acc);
      }
      }
""")
_SRC = (f"#define WAIT_NS {WAIT_S * 10**9}ull\n" + (r"""
""" + _TYPES + r"""
#define N_LOCAL 32  // = host N_LOCAL
#define TOP_K 8  // = host TOP_K
#define NSTEP 64
#define LDX 72
#define DN_SPLIT_L 6  // split the last units' down items
#define DN_SPLIT_ST ST  // their ring depth
#define GUF_RMAX 16  // = host GUF_RMAX
// R2 2: 2-item CTAs on SMs 124+ offer item 2 to 1-item CTAs; done[64, 230)
#define R2_BASE 64  // done[64 + smid]: 2-item CTAs on that SM
#define R2_SMS 124
#define R2_NSM_DEV 132  // = host R2_NSM
#define R2_PC 196  // producer tickets
#define R2_TC 197  // taker tickets
#define R2_OR 198  // 32 offer slots

__device__ __forceinline__ void cp16(u32 dst, const void* src, int nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
typedef unsigned long long u64p;
__device__ __forceinline__ void cp16h(u32 dst, const void* src, u64p pol) {  // 16 B, L2 eviction-priority policy
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp4h(u32 dst, const void* src, u64p pol) {
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, 4, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }


// SiLU in FP32 of the BF16-rounded gate, as sgl_kernel silu_and_mul: x / (1 + expf(-x))
__device__ __forceinline__ float silu_e(float g) { return g / (1.0f + expf(-g)); }
// one thread's publish after a CTA barrier that orders the CTA's stores first (cumulative release)
__device__ __forceinline__ void publish_e(int* c) {
  asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(c) : "memory");
}
""" + _GRIDDEP + r"""
// Polls *c >= need; traps after WAIT_NS so a lost post stops the server
""" + _DONE_WAIT + r"""
""" + _BMUL + r"""
""" + _BMULH + r"""
// one packed code word -> four A-fragment registers
""" + _DEC8 + r"""
__device__ __forceinline__ void dec8s(u32 q, u32 s0, u32 s1, u32 kc, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmul(q & 0x81C081C0u, s0);
  p1 = bmul(rotr(q, 22) & 0x81C081C0u, s1);
  p2 = bmul(((q & 0x001B001Bu) * kc) & 0x81C081C0u, s0);
  p3 = bmul(rotr(q, 19) & 0x81C081C0u, s1);
}
__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two E4M3 scales -> bf16x2 (s, s) * 2^7, exact; 2^-126 codes give Marlin's 2^-119 placement
""" + _SCALE2 + r"""
// four E4M3 scale bytes (positive normals) -> bf16x2 (s, s) * 2^7, exact: bf16 bits = ((b & 0x7F) << 4) + (127 << 7)
__device__ __forceinline__ void scale4_fast(u32 v, u32& a0, u32& a1, u32& b0, u32& b1) {
  a0 = __byte_perm(v, 0, 0x4040) * 16u + 0x3F803F80u;
  a1 = __byte_perm(v, 0, 0x4141) * 16u + 0x3F803F80u;
  b0 = __byte_perm(v, 0, 0x4242) * 16u + 0x3F803F80u;
  b1 = __byte_perm(v, 0, 0x4343) * 16u + 0x3F803F80u;
}
// small batches: two scales per register -> bf16 (s0 | s1 << 16) * 2^7; a run-time 16 (k16) keeps the IMAD on the FMA pipe
""" + _SCALE4 + r"""
""" + _BF16_CVT + r"""
#define PREP2_PP 4  // pairs per thread (host guard: npairs <= 4096)
__global__ void __launch_bounds__(1024) moe_prep2(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, int tc,
    int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,
    float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl) {
  __shared__ int cnt[32], off[32], order[32];
  const int tid = threadIdx.x;
  if (early) griddep_launch();  // gate/up may go resident now: before griddep_wait it reads only topk_ids, x, weights
""" + _ROUTE_LOAD_RANK + r"""  if (tid < 32) {  // one warp: order experts by count (largest first), offsets, unit table
""") + _ROUTE_ORDER_UNITS + r"""    for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }
  }
  __syncthreads();
  if (!early) griddep_wait();  // early 0: complete only after the kernel before it (PDL)
""" + _PREP2_POS + r"""
}

__device__ __forceinline__ void bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

// One item: unit u (expert, positions [start, start+len)) x CTA tile ct. A down item prefetches first weight stages,
// then waits for done[u] == need (u's gate/up tiles; pdl_wait on a CTA's first item); gate/up items bump done[u]
// MODE 1: inter = bf16(silu(gate) * up); MODE 2: Y = bf16 y, sumsq += sum (y * bf16(1 + w))^2. KS warps split K.
template <int F> __device__ __forceinline__ u32 urf_base(u32 a, int lane) {  // F 1: an opaque copy
  if constexpr (F != 0) return __shfl_sync(0xffffffffu, a, lane); else return a;
}
// XPF: gate/up cross-item weight prefetch at G <= 2 (9-64-token base item loop)
#define XPF_ON (XPF != 0 && G <= 2 && MODE == 1)
template <int MODE, int G, int ST, int KS, bool FASTS, bool SYNCW, int NW, bool GUF = false, bool D8 = false, int XPF = 0,
          int UNR = 0, int KPL = 0, int X1R = 0, int URF = 0, int P8 = 0>  // P8: MODE 1 on packed codes (2: row-permuted w13p8); URF: opaque ring bases; D8: dec8 (MODE 2); UNR 2: decode-ahead unrolled K loop; KPL: peeled last pass; X1R: one live x row (one-token down)
__device__ __forceinline__ void gemm_item(const int u, const int ct, const bool pdl_wait, const uint4* __restrict__ W,
    const u32* __restrict__ S, const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units,
    const int* __restrict__ stok, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
    const u16* __restrict__ nw1, unsigned char* smem_raw, int* __restrict__ done, int need,
    const int4 pre = make_int4(-1, 0, 0, 0), const int* ost = nullptr, const int pw = -1, const int* pos = nullptr,
    const int nxe = -1, const int nxct = 0) {  // XPF: nxe >= 0 = next item's expert, nxct its CTA tile; pre.x >= 0: (e, start, len, done[u]) read at entry
  // ost (MODE 1, GUF): rows' pair indices from the CTA's own routing, in shared memory: no __restrict__ (it allows
  // global-only ld.global.nc); pw: expert whose first ST-1 weight stages the CTA already issued (own group)
  constexpr int TC = 8 * G;
  constexpr int TT = MODE == 1 ? 512 : 256;  // 16-row tiles per matrix
  constexpr int TP = MODE == 1 ? 256 : 128;  // tile pairs per matrix
  constexpr int NTG = NW / KS;
  constexpr int KST = NSTEP / KS;
  constexpr int XST = TC * LDX;
  constexpr int GT = 32 * NTG;
  constexpr int XCH = (TC * 8 + GT - 1) / GT;
  constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);  // weight + scale bytes per stage
  u16* xs = (u16*)smem_raw;  // [ST][KS][TC][LDX]
  unsigned char* wsb = smem_raw + ST * KS * XST * 2;  // [ST][WSB]
  float* red = (float*)(wsb + ST * WSB);  // [NW warps][8G][32]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kp = warp % KS, tg = warp / KS, gi = tg * 32 + lane;
  const int r0 = lane >> 2, c2 = (lane & 3) * 2;
  const uint4* wq = (const uint4*)(wsb + (warp * 2 * 32 + lane) * 16);
  const u32* wsv = (const u32*)(wsb + NW * 2 * 32 * 16 + (warp * 32 + lane) * 4);
  // URF 1: shuffled ring bases, so ptxas can't emit LDGSTS [R + UR0 + imm], desc[UR1] for their copies
  const u32 wsm = urf_base<(URF >> 1) & 1>((u32)__cvta_generic_to_shared(wq), lane);
  const u32 ssm = urf_base<(URF >> 1) & 1>((u32)__cvta_generic_to_shared(wsv), lane);
  u64p polw;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(polw));
  // GUF: the down reads tables gate/up CTA 0 writes as the gate/up runs: coherent .cg loads, never .nc
  const int e = pre.x >= 0 ? pre.x : (GUF ? __ldcg(units + 3 * u) : units[3 * u]),
            start = pre.x >= 0 ? pre.y : (GUF ? __ldcg(units + 3 * u + 1) : units[3 * u + 1]),
            len = pre.x >= 0 ? pre.z : (GUF ? __ldcg(units + 3 * u + 2) : units[3 * u + 2]);
  const int ng = (len + 7) >> 3;
  const int nt = ct * NTG + tg;
  const int t0 = MODE == 1 ? nt : 2 * nt, t1 = MODE == 1 ? 256 + nt : 2 * nt + 1;
  const int k0 = kp * KST;
  const uint4* w0 = W + ((size_t)(e * TT + t0) * NSTEP + k0) * 32 + lane;
  const uint4* w1 = W + ((size_t)(e * TT + t1) * NSTEP + k0) * 32 + lane;
  const u32* sp = S + ((size_t)(e * TP + nt) * NSTEP + k0) * 32 + lane;
  u16* xg = xs + kp * XST;
  const u32 xsm = (u32)__cvta_generic_to_shared(xg);
  const u16* xsrc[XCH];
  bool xok[XCH];
#pragma unroll
  for (int i = 0; i < XCH; ++i) {
    const int idx = gi + GT * i, row = idx >> 3, ch = idx & 7;
    xok[i] = idx < TC * 8 && row < len;
    const int srow = xok[i] ? (MODE == 1 ? (ost ? ost[row] >> 3 : stok[start + row]) : start + row) : 0;
    xsrc[i] = X + (size_t)srow * KD + k0 * 64 + ch * 8;
    if (!X1R && idx < TC * 8 && row >= len && row < ng * 8) {  // X1R: rows 1-7 are never read
#pragma unroll
      for (int b = 0; b < ST; ++b) *(uint4*)(xg + b * KS * XST + row * LDX + ch * 8) = make_uint4(0, 0, 0, 0);
    }
  }
  auto load_x = [&](int buf, int step) {
#pragma unroll
    for (int i = 0; i < XCH; ++i) {
      if (xok[i]) {
        const int idx = gi + GT * i, row = idx >> 3, ch = idx & 7;
        cp16(xsm + (u32)((buf * KS * XST + row * LDX + ch * 8) * 2), xsrc[i] + step * 64, 16);
      }
    }
  };
  auto load_w = [&](int buf, int step) {
    cp16h(wsm + buf * WSB, w0 + step * 32, polw);
    cp16h(wsm + buf * WSB + 512, w1 + step * 32, polw);
    cp4h(ssm + buf * WSB, sp + step * 32, polw);
  };
  constexpr bool SPLIT = MODE == 2;  // down item: prefetch weights, then wait for the intermediate
  if (SPLIT) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { load_w(s, s); cp_commit(); }
    if (done) {
      // pre.w: done[u], acquire-loaded at entry
      if (tid == 0 && !(pre.x >= 0 && pre.w >= need)) done_wait(done + u, need, 32);
      __syncthreads();
    } else if (pdl_wait) griddep_wait();
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) load_x(s, s);
    cp_commit();
  } else if (G <= 2) {  // small batches: one group + empty ones
    if (pw != e) {
#pragma unroll
      for (int s = 0; s < ST - 1; ++s) load_w(s, s);
    }
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) load_x(s, s);
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) cp_commit();
  } else {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { load_w(s, s); load_x(s, s); cp_commit(); }
  }
  float acc[2][G][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[a][g][i] = 0.f;
  // G <= 2: each ST-step block copies from opaque (asm) block bases: base + constant per step
  u32 xd[XCH];
#pragma unroll
  for (int i = 0; i < XCH; ++i) {
    const int idx = gi + GT * i, row = idx >> 3, ch = idx & 7;
    xd[i] = xsm + (u32)((row * LDX + ch * 8) * 2);
    if (G <= 2) asm("" : "+r"(xd[i]));
  }
  u32 k16 = blockDim.x / (2 * NW);  // a run-time 16
  if (G <= 2) asm("" : "+r"(k16));
  u32 kc = 0;  // dec8's run-time 4228
  { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }
  if constexpr (UNR == 2) {  // decode-ahead: step s+1's smem loads + decode run under step s's mma.sync; one __syncwarp per step; exact (same decode, same MMA order into acc)
  static_assert(MODE == 2 && G == 1 && FASTS && SYNCW && GT == 32 && ST == 4 && KST % ST == 0 && SPLIT, "UNR 2: the 1-2-token down");  // with D8 too
  auto ldec = [&](const int b, u32 (&Ao)[4][4], u32 (&Bo)[4][4]) {  // stage b's codes + scales -> A / B fragments (dec8; D8: w2n8 codes)
    const uint4 q0 = *(const uint4*)((const unsigned char*)wq + b * WSB);
    const uint4 q1 = *(const uint4*)((const unsigned char*)wq + b * WSB + 512);
    const u32 svd = *(const u32*)((const unsigned char*)wsv + b * WSB);
    u32 sa, sb;
    scale4_pair(svd, k16, sa, sb);
""" + _decode_fragment("dec8", "q0", "sa", "Ao", 4) + "\n" + _decode_fragment("dec8", "q1", "sb", "Bo", 4) + r"""
  };
  u32 A[4][4], B[4][4];
  cp_wait<0>();  // step 0: all prologue groups (W stages 0-2, then the x group)
  __syncwarp();
  ldec(0, A, B);
  // Opaque ring bases keep refills in [R + imm] form (LDGSTS [R + UR + imm >= 0x8000] faulted at the first refill)
  const u32 wsmo = __shfl_sync(0xffffffffu, wsm, lane), ssmo = __shfl_sync(0xffffffffu, ssm, lane);
#pragma unroll
  for (int s0 = 0; s0 < KST; s0 += ST) {
    const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
    const u32* spq = sp + (s0 + ST - 1) * 32;
    const u16* xgb[XCH];
#pragma unroll
    for (int i = 0; i < XCH; ++i) xgb[i] = xsrc[i] + (s0 + ST - 1) * 64;
    asm("" : "+l"(wb0), "+l"(wb1), "+l"(spq));
#pragma unroll
    for (int i = 0; i < XCH; ++i) asm("" : "+l"(xgb[i]));
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf, lb = (buf + ST - 1) % ST;
      const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;
      const uint4 xv0 = *(const uint4*)xr, xv1 = *(const uint4*)(xr + 8);  // read before this step's refill reuses step - 1's buffer
      if (buf == 0 || s0 + ST < KST) {  // = step + ST - 1 < KST
        cp16h(wsmo + lb * WSB, wb0 + buf * 32, polw);
        cp16h(wsmo + lb * WSB + 512, wb1 + buf * 32, polw);
        cp4h(ssmo + lb * WSB, spq + buf * 32, polw);
#pragma unroll
        for (int i = 0; i < XCH; ++i)
          if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xgb[i] + buf * 64, 16);
      }
      cp_commit();
      u32 An[4][4], Bn[4][4];
      if (step + 1 < KST) {
        cp_wait<ST - 2>();  // step + 1's group done (this step's refill and the one before may still fly)
        __syncwarp();  // all lanes' copies visible; all lanes' step - 1 reads done before the next refill
        ldec((buf + 1) % ST, An, Bn);
      }
""" + _mma_fragments("0", "xv0", "xv1", 6) + r"""
      if (step + 1 < KST) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int c = 0; c < 4; ++c) { A[r][c] = An[r][c]; B[r][c] = Bn[r][c]; }
      }
    }
  }
  } else {
  if constexpr (KPL != 0 && G <= 2) {  // KPL: versioned on ng (all groups / group 0 only)
  static_assert(KST % ST == 0, "KPL: whole passes");
  if (G == 1 || ng >= 2) {  // G 1: ng >= 1 for every item (len >= 1)
  for (int s0 = 0; s0 < KST - ST; s0 += ST) {
""" + _GEMM_STAGE_SRC + r"""#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
""" + _GEMM_STEP_REFILL + r"""""" + _GEMM_MMAS_ALL + r"""    }
  }
  {
    int s0 = KST - ST;
    asm("" : "+r"(s0));
""" + _GEMM_STAGE_SRC + r"""#pragma unroll 1
    for (int buf = 0; buf < ST; ++buf) {
""" + _GEMM_STEP_LAST + r"""""" + _GEMM_MMAS_ALL + r"""    }
  }
  } else {
  for (int s0 = 0; s0 < KST - ST; s0 += ST) {
""" + _GEMM_STAGE_SRC + r"""#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
""" + _GEMM_STEP_REFILL + r"""""" + _GEMM_MMAS_G0 + r"""    }
  }
  {
    int s0 = KST - ST;
    asm("" : "+r"(s0));
""" + _GEMM_STAGE_SRC + r"""#pragma unroll 1
    for (int buf = 0; buf < ST; ++buf) {
""" + _GEMM_STEP_LAST + r"""""" + _GEMM_MMAS_G0 + r"""    }
  }
  }
  } else {
  for (int s0 = 0; s0 < KST; s0 += ST) {
""" + _GEMM_STAGE_SRC + (r"""#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
""" + _KWAIT + r"""
      if (G <= 2) {
        if ((buf == 0 || s0 + ST < KST) && (KST % ST == 0 || ls < KST)) {  // = ls < KST
""" + _CP_W + r"""
        }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
""" + _GEMM_DECODE + r"""#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g >= ng) break;
""" + _GEMM_MMA_GROUP + r"""      }
    }
  }
  }
  }
  if constexpr (XPF_ON) {
    if (nxe >= 0) {
      const int xnt = nxct * NTG + tg, xt0 = xnt, xt1 = 256 + xnt;
      const uint4* xw0 = W + ((size_t)(nxe * TT + xt0) * NSTEP + k0) * 32 + lane;
      const uint4* xw1 = W + ((size_t)(nxe * TT + xt1) * NSTEP + k0) * 32 + lane;
      const u32* xsp = S + ((size_t)(nxe * TP + xnt) * NSTEP + k0) * 32 + lane;
#pragma unroll
      for (int s = 0; s < ST - 1; ++s) {
        cp16h(wsm + s * WSB, xw0 + s * 32, polw);
        cp16h(wsm + s * WSB + 512, xw1 + s * 32, polw);
        cp4h(ssm + s * WSB, xsp + s * 32, polw);
      }
      cp_commit();
    }
  }
  if (KS > 1) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 4; i += (X1R ? 2 : 1)) red[(warp * 8 * G + (a * G + g) * 4 + i) * 32 + lane] = acc[a][g][i];
    __syncthreads();
    if (kp == 0) {
#pragma unroll
      for (int w = 1; w < KS; ++w)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int g = 0; g < G; ++g)
#pragma unroll
            for (int i = 0; i < 4; i += (X1R ? 2 : 1)) acc[a][g][i] += red[((warp + w) * 8 * G + (a * G + g) * 4 + i) * 32 + lane];
    }
  }
  if (kp == 0) {
    // Marlin's epilogue (write_result): FP32 accumulator -> BF16, then BF16 * GS (stock's BF16(scale) * 2^119, exact in FP32).
    const u32 gs = f2bf(GS[e]) * 0x10001u;
    float w1v[4];
    if (MODE == 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) w1v[i] = bf2f(nw1[t0 * 16 + r0 + 8 * i]);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tk = g * 8 + c2 + i;
        float ss = 0.f;
        if (tk < len) {
          const size_t prow = (size_t)(start + tk) * KD;  // GUF: the tables' pair order puts row tk at start + tk
          if (MODE == 1) {
            u16* o = inter + prow + (P8 == 2 ? 64 * (nt >> 2) + 4 * (nt & 3) + 16 * (r0 >> 1) + (r0 & 1) : nt * 16 + r0);  // gate, up and their SiLU product rounded to BF16 as in SGLang
            float gt = bf2f((u16)bmul(f2bf(acc[0][g][i]), gs)), up = bf2f((u16)bmul(f2bf(acc[1][g][i]), gs));
            o[0] = f2bf(silu_e(gt) * up);
            gt = bf2f((u16)bmul(f2bf(acc[0][g][2 + i]), gs)); up = bf2f((u16)bmul(f2bf(acc[1][g][2 + i]), gs));
            o[P8 == 2 ? 2 : 8] = f2bf(silu_e(gt) * up);  // P8 2: row r0 + 8 is feature + 2
          } else {
            u16* o = Y + prow + t0 * 16 + r0;  // y rounded to BF16 as in SGLang; z = y * bf16(1 + w) in FP32
            const u16 y0 = (u16)bmul(f2bf(acc[0][g][i]), gs), y1 = (u16)bmul(f2bf(acc[0][g][2 + i]), gs);
            const u16 y2 = (u16)bmul(f2bf(acc[1][g][i]), gs), y3 = (u16)bmul(f2bf(acc[1][g][2 + i]), gs);
            o[0] = y0; o[8] = y1; o[16] = y2; o[24] = y3;
            const float z0 = bf2f(y0) * w1v[0], z1 = bf2f(y1) * w1v[1], z2 = bf2f(y2) * w1v[2], z3 = bf2f(y3) * w1v[3];
            ss = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
          }
        }
        if (MODE == 2) {
          ss += __shfl_xor_sync(0xffffffffu, ss, 4);
          ss += __shfl_xor_sync(0xffffffffu, ss, 8);
          ss += __shfl_xor_sync(0xffffffffu, ss, 16);
          if (r0 == 0 && tk < len) atomicAdd(sumsq + start + tk, ss);
        }
      }
    }
  }
  if (GUF && MODE == 1 && ct == 0 && tid < len) sumsq[start + tid] = 0.f;  // GUF: the unit's sums of squares, before its bump
  __syncthreads();
  if (MODE == 1 && done && tid == 0) publish_e(done + u);  // publish: this CTA's tile of unit u is written
}

// GUF: the gate/up's own routing, once per CTA. Scratch f (in the K-split reduction buffer): f[20] = one-token fast path,
// f[21] = unit count; fast path: f[24 + r] = local expert of rank r, f[56 + r] = its slot; else f[24..55] = pairs per
// expert, f[88 + p] = local expert of pair p or -1. All NT threads; ends after a barrier.
template <int TC, int NT>
__device__ __forceinline__ void guf_count(const int* __restrict__ ids, const int npairs, const int lstart, int* f) {
  const unsigned F = 0xffffffffu;
  const int tid = threadIdx.x, lane = tid & 31;
  int* sc = f + 24;
  int* ev = f + 88;
  if (tid < 32) {
    sc[lane] = 0;
    if (lane == 0) f[20] = 0;
    __syncwarp();
    if (npairs <= TOP_K) {
      const int v = lane < npairs ? ids[lane] - lstart : -1;
      const int e = (v >= 0 && v < N_LOCAL) ? v : N_LOCAL + lane;
      int r = 0, dup = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) { const int ej = __shfl_sync(F, e, j); r += ej < e; dup |= (ej == e) & (j != lane); }
      if (!__any_sync(F, lane < npairs && dup)) {
        const bool loc = lane < npairs && e < N_LOCAL;
        const int nl = __popc(__ballot_sync(F, loc));
        if (loc) { f[24 + r] = e; f[56 + r] = lane; }
        if (lane == 0) { f[20] = 1; f[21] = nl; }
      }
    }
  }
  __syncthreads();
  if (f[20]) return;
  for (int p = tid; p < npairs; p += NT) {
    const int v = ids[p] - lstart, e = (v >= 0 && v < N_LOCAL) ? v : -1;
    ev[p] = e;
    if (e >= 0) atomicAdd(&sc[e], 1);
  }
  __syncthreads();
  if (tid < 32) {
    const int nu = (int)__reduce_add_sync(F, (unsigned)((sc[lane] + TC - 1) / TC));
    if (lane == 0) f[21] = nu;
  }
  __syncthreads();
}

// Unit u of guf_count's routing by moe_prep2's rules (count descending, ties lower expert, ceil(count / TC) units each,
// positions in expert order), computed by EVERY warp in uniform control flow (no WARPSYNC, no CTA barrier).
template <int TC>
__device__ __forceinline__ int4 guf_unit_w(const int u, const int* f, int* ws) {
""" + _WARP_LANE + r"""
  if (f[20]) return make_int4(f[24 + u], u, 1, 0);
  const int c = f[24 + lane];
  int gt = 0;
  unsigned eq = F;
#pragma unroll
  for (int b = 6; b >= 0; --b) {
    const bool bit = (c >> b) & 1;
    const unsigned B = __ballot_sync(F, bit);
    if (!bit) gt += __popc(eq & B);
    eq &= bit ? B : ~B;
  }
  const int r = gt + __popc(eq & lt);
  int e, s = 0;
  if (__all_sync(F, c <= TC)) {
    const unsigned hit = __ballot_sync(F, c > 0 && r == u);
    e = hit ? __ffs(hit) - 1 : 0;
  } else {
    ws[r] = lane;
    __syncwarp();
    const int ek = ws[lane], ck = __shfl_sync(F, c, ek), nuk = (ck + TC - 1) / TC;
    __syncwarp();
    int ub = nuk;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (lane >= d) ub += v; }
    const unsigned hit = __ballot_sync(F, u >= ub - nuk && u < ub);
    const int k = hit ? __ffs(hit) - 1 : 0;
    e = __shfl_sync(F, ek, k);
    s = (u - __shfl_sync(F, ub - nuk, k)) * TC;
  }
  const int ce = __shfl_sync(F, c, e);
  const int start = (int)__reduce_add_sync(F, lane < e ? (unsigned)c : 0u) + s;
  return make_int4(e, start, min(TC, ce - s), s);
}

// The unit's rows (expert e's pairs with ranks [s, s + len), in pair order) into this warp's own 16 ints.
__device__ __forceinline__ void early_rows_w(const int npairs, const int* f, const int4 un, const int u, int* rows) {
""" + _WARP_LANE + r"""
  if (f[20]) {
    if (lane == 0) rows[0] = f[56 + u];
    __syncwarp();
    return;
  }
  const int* ev = f + 88;
  int base = 0;
  for (int p0 = 0; p0 < npairs; p0 += 32) {
    const bool m = p0 + lane < npairs && ev[p0 + lane] == un.x;
    const unsigned b = __ballot_sync(F, m);
    const int rk = base + __popc(b & lt);
    if (m && rk >= un.w && rk < un.w + un.z) rows[rk - un.w] = p0 + lane;
    base += __popc(b);
  }
  __syncwarp();
}

// GUF: moe_prep2's tables by gate/up CTA 0's warp 0, pairs ranked in PAIR order (deterministic, = guf_unit_w), so
// every gate/up row lands where the down and the final look. Scratch: f[600..631] counts, f[56..87] expert at rank.
template <int TC>
__device__ __forceinline__ void guf_tables(const int npairs, int* f, int* __restrict__ units, int* __restrict__ nunits,
                                           int* __restrict__ stok, int* __restrict__ pos) {
""" + _WARP_LANE + r"""
  if (f[20]) {
    const int nl = f[21];
    if (lane < npairs) pos[lane] = -1;
    __syncwarp();
    if (lane < nl) {
      units[3 * lane] = f[24 + lane]; units[3 * lane + 1] = lane; units[3 * lane + 2] = 1;
      pos[f[56 + lane]] = lane; stok[lane] = 0;
    }
    if (lane == 0) nunits[0] = nl;
    return;
  }
  const int* sc = f + 24;
  const int* ev = f + 88;
  int* cnt = f + 600;
  int* order = f + 56;
  const int c = sc[lane];
  int inc = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (lane >= d) inc += v; }
  const int off = inc - c;
  int r = 0;
#pragma unroll 8
  for (int j = 0; j < 32; ++j) { const int cj = __shfl_sync(F, c, j); r += cj > c || (cj == c && j < lane); }
  order[r] = lane;
  cnt[lane] = 0;
  __syncwarp();
  const int e = order[lane];
  const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, off, e);
  const int nu = (ce + TC - 1) / TC;
  int ub = nu;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (lane >= d) ub += v; }
  if (lane == 31) nunits[0] = ub;
  int u = ub - nu;
  for (int s = 0; s < ce; s += TC, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(TC, ce - s); }
  for (int p0 = 0; p0 < npairs; p0 += 32) {  // ranks in pair order: earlier chunks + lower lanes of this chunk
    const int p = p0 + lane, ep = p < npairs ? ev[p] : -1;
    const unsigned mk = __match_any_sync(F, ep);
    const int oq = __shfl_sync(F, off, ep & 31);
    const int rk = ep >= 0 ? cnt[ep] + __popc(mk & lt) : 0;
    __syncwarp();
    if (ep >= 0 && (mk & lt) == 0) cnt[ep] += __popc(mk);
    __syncwarp();
    if (p < npairs) {
      if (ep >= 0) { pos[p] = oq + rk; stok[oq + rk] = p >> 3; } else pos[p] = -1;
    }
  }
}

// A gate/up item's first ST-1 weight stages (expert e, CTA tile ct), as gemm_item's load_w, in one group.
template <int G, int ST, int KS, int NW, int URF = 0>  // URF bit 0: opaque ring bases (urf_base)
__device__ __forceinline__ void issue_first_w(const int e, const int ct, const uint4* __restrict__ W,
                                              const u32* __restrict__ S, unsigned char* smem_raw) {
  constexpr int TC = 8 * G, NTG = NW / KS, KST = NSTEP / KS, XST = TC * LDX;
  constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);
  unsigned char* wsb = smem_raw + ST * KS * XST * 2;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, kp = warp % KS, tg = warp / KS;
  const u32 wsm = urf_base<URF & 1>((u32)__cvta_generic_to_shared(wsb + (warp * 2 * 32 + lane) * 16), lane);
  const u32 ssm = urf_base<URF & 1>((u32)__cvta_generic_to_shared(wsb + NW * 2 * 32 * 16 + (warp * 32 + lane) * 4), lane);
  u64p polw;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(polw));
  const int nt = ct * NTG + tg, k0 = kp * KST;
  const uint4* w0 = W + ((size_t)(e * 512 + nt) * NSTEP + k0) * 32 + lane;
  const uint4* w1 = W + ((size_t)(e * 512 + 256 + nt) * NSTEP + k0) * 32 + lane;
  const u32* sp = S + ((size_t)(e * 256 + nt) * NSTEP + k0) * 32 + lane;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    cp16h(wsm + s * WSB, w0 + s * 32, polw);
    cp16h(wsm + s * WSB + 512, w1 + s * 32, polw);
    cp4h(ssm + s * WSB, sp + s * 32, polw);
  }
  cp_commit();
}

// One GEMM per launch; persistent CTAs take items (unit x CTA tile, largest units first) round-robin.
template <int MODE, int G, int ST, int KS, bool FASTS, bool SYNCW, int NW, bool GUF = false, int R2 = 0, bool D8 = false, int XPF = 0,
          int UNR = 0, int KPL = 0, int CF = 0, int X1R = 0, int URF = 0, int P8 = 0>  // P8, URF, UNR, KPL, X1R: gemm_item's (X1R: one-token down only); CF: CTA 0's warp 0 fences before its barrier
__global__ void __launch_bounds__(32 * NW, (MODE == 2 && NW == 4 && G <= 2) ? 1 : (UNR ? 2 : 1)) moe_gemm(const uint4* __restrict__ W, const u32* __restrict__ S,
    const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units,
    const int* __restrict__ nunits, const int* __restrict__ stok, u16* __restrict__ inter, u16* __restrict__ Y,
    float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need,
    const int* __restrict__ ids, int npairs, int lstart0, const int* __restrict__ lstart_ptr, const int* pos) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  constexpr int NC = (MODE == 1 ? 256 : 128) * KS / NW;  // CTA tiles per unit
  if constexpr (GUF && MODE == 1) {  // the chain's first kernel: units from topk_ids, no table, no wait
    unsigned r2s = 0;
    if constexpr (R2 != 0)
      if (threadIdx.x == 0) {
        asm volatile("mov.u32 %0, %%smid;" : "=r"(r2s));
      }
    int* f = (int*)(smem_raw + ST * KS * (8 * G * LDX) * 2 + ST * NW * (2 * 32 * 16 + 32 * 4) + NW * 8 * G * 32 * 4);
    guf_count<8 * G, 32 * NW>(ids, npairs, lstart_ptr ? *lstart_ptr : lstart0, f);
    if (blockIdx.x == 0) {  // the down's and the final's tables, before this CTA's trigger
      if (threadIdx.x < 32) {
        guf_tables<8 * G>(npairs, f, (int*)units, (int*)nunits, (int*)stok, (int*)pos);
        if constexpr (CF != 0) __threadfence();  // CF: warp 0's fence before the barrier, so every thread's launch_dependents follows it
      }
      __syncthreads();
      if constexpr (CF == 0) __threadfence();
    }
    griddep_launch();  // the down (PDL dependent) launches once every CTA got here: tables written
    const int total = f[21] * NC;
    int* rows = f + 640 + (threadIdx.x >> 5) * 48;  // this warp's 16 rows + 32-int rank scratch (after f[0..639])
    bool one = false;  // one token: the per-item loop (unit and row are two shared loads)
    if constexpr (G == 1) one = f[20] || npairs <= TOP_K;  // G 1 only: G 2 is 9+ tokens (two item loops there: 129 regs, 3 CTAs/SM)
    if (one) {
      int o_role = 0, o_slot = 32, o_t = 32;  // R2 (thread 0): 1 producer / 2 taker, its slot, taker ticket
      bool o_pub = false;  // producer: its publish CAS returned 0
      for (int item = blockIdx.x; item < total;) {
        const int4 un = guf_unit_w<8 * G>(item / NC, f, rows + 16);
        issue_first_w<G, ST, KS, NW, URF>(un.x, item % NC, W, S, smem_raw);
        if constexpr (R2 == 2)
          if (threadIdx.x == 0 && item == (int)blockIdx.x && total > (int)gridDim.x && total - (int)gridDim.x <= (int)gridDim.x) {
            const int n2 = total - (int)gridDim.x;
            if ((int)blockIdx.x < n2) {
              if (r2s < R2_NSM_DEV) atomicAdd(done + R2_BASE + r2s, 1);
              if (r2s >= R2_SMS) {
                o_role = 1;
                o_slot = atomicAdd(done + R2_PC, 1);
                if (o_slot < 32) o_pub = atomicCAS(done + R2_OR + o_slot, 0, (int)blockIdx.x + (int)gridDim.x + 1) == 0;
              }
            } else if (r2s < R2_SMS && *(volatile int*)(done + R2_BASE + r2s) <= 1) {
              o_role = 2;
              o_t = atomicAdd(done + R2_TC, 1);
            }
          }
        early_rows_w(npairs, f, un, item / NC, rows);
        gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, true, D8, 0, 0, KPL, X1R, URF, P8>(item / NC, item % NC, false, W, S, GS, X, units, stok, inter, Y,
                                                        sumsq, nw1, smem_raw, done, need, make_int4(un.x, un.y, un.z, 0), rows,
                                                        un.x, pos);
        if constexpr (R2 != 0) {  // R2: thread 0 picks the CTA's next item (f[632]: free scratch)
          if (total <= (int)gridDim.x) {
            item = total;
          } else if (total - (int)gridDim.x > (int)gridDim.x) {
            item += gridDim.x;  // 5+ units: no offers (they need the one-extra-item shape)
          } else {
            if (threadIdx.x == 0) {
              int nx = total;
              if (item == (int)blockIdx.x) {
                if (o_role == 1) {  // producer: run it unless a taker got it
                  if (o_slot >= 32 || !o_pub) nx = item + (int)gridDim.x;
                  else { const int v = atomicExch(done + R2_OR + o_slot, -1); nx = v > 0 ? v - 1 : total; }
                } else if (o_role == 2) {
                  if (o_t < 32) {
                    const int v = atomicExch(done + R2_OR + o_t, -1);
                    nx = v > 0 ? v - 1 : total;
                  }
                } else if ((int)blockIdx.x < total - (int)gridDim.x) {
                  nx = item + (int)gridDim.x;
                }
              }
              f[632] = nx;
            }
            __syncthreads();
            item = f[632];  // rewritten only after the next item's CTA barriers
          }
        } else {
          item += gridDim.x;
        }
      }
    } else {  // this CTA's items routed once up front (warp w: items w, w + NW, ...) as item 0's weights stream
      int4* uts = (int4*)(f + 640 + NW * 48);  // [GUF_RMAX] (expert, first position, rows, first rank)
      int* rws = f + 640 + NW * 48 + 4 * GUF_RMAX;  // [GUF_RMAX][16] each item's rows (pairs)
      const int nmine = (int)blockIdx.x < total ? (total - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
      if (nmine > 0) {
        const int4 un0 = guf_unit_w<8 * G>(blockIdx.x / NC, f, rows + 16);
        issue_first_w<G, ST, KS, NW, URF>(un0.x, blockIdx.x % NC, W, S, smem_raw);
      }
      for (int k = threadIdx.x >> 5; k < min(nmine, GUF_RMAX); k += NW) {
        const int u = (blockIdx.x + k * gridDim.x) / NC;
        const int4 un = guf_unit_w<8 * G>(u, f, rows + 16);
        early_rows_w(npairs, f, un, u, rws + 16 * k);
        if ((threadIdx.x & 31) == 0) uts[k] = un;
      }
      __syncthreads();  // every item's slot written before any item reads one
      for (int k = 0; k < nmine; ++k) {
        const int item = blockIdx.x + k * gridDim.x;
        int4 un;
        const int* rk = rows;
        if (k < GUF_RMAX) {
          un = uts[k];
          rk = rws + 16 * k;
        } else {
          un = guf_unit_w<8 * G>(item / NC, f, rows + 16);
          early_rows_w(npairs, f, un, item / NC, rows);
        }
        if (k > 0) issue_first_w<G, ST, KS, NW, URF>(un.x, item % NC, W, S, smem_raw);
        gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, true, D8, 0, 0, KPL, X1R, URF, P8>(item / NC, item % NC, false, W, S, GS, X, units, stok, inter, Y,
                                                        sumsq, nw1, smem_raw, done, need, make_int4(un.x, un.y, un.z, 0), rk,
                                                        un.x, pos);
      }
    }
  } else {
  int i0 = blockIdx.x;
  if (MODE == 1 && !GUF) griddep_wait();  // tables from moe_prep2 (GUF's down: gate/up CTA 0 writes them before its trigger, so before this launch)
  griddep_launch();
  int4 pre = make_int4(-1, 0, 0, 0);
  if (MODE == 2) {
    constexpr bool DSPL = MODE == 2 && G == 2 && KS == 2 && NW == 4 && DN_SPLIT_L > 0;
    int u0 = blockIdx.x / NC;  // < max_units for every CTA that starts on a full-size item
    if (DSPL) u0 = min(u0, (int)(gridDim.x / NC) - DN_SPLIT_L - 1);  // grid = (max_units + DN_SPLIT_L) * NC
    int dv = 0;
    if (done && threadIdx.x == 0) asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(dv) : "l"(done + u0) : "memory");
    pre = GUF ? make_int4(__ldcg(units + 3 * u0), __ldcg(units + 3 * u0 + 1), __ldcg(units + 3 * u0 + 2), dv)
              : make_int4(units[3 * u0], units[3 * u0 + 1], units[3 * u0 + 2], dv);
  }
  constexpr bool DSPL = MODE == 2 && G == 2 && KS == 2 && NW == 4 && DN_SPLIT_L > 0;
  bool first = MODE == 2;  // the down GEMM waits for the gate/up GEMM after its first weight prefetch
  if constexpr (!DSPL) {
    const int total = (GUF ? __ldcg(nunits) : nunits[0]) * NC;
    int xpe = -1;  // XPF: expert whose first weight stages the last item issued for this one
    for (int item = i0; item < total; item += gridDim.x) {
      const int nx = item + gridDim.x;
      const int nxe = (XPF != 0 && G <= 2 && MODE == 1 && nx < total) ? (GUF ? __ldcg(units + 3 * (nx / NC)) : units[3 * (nx / NC)]) : -1;
      gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, GUF, D8, XPF, UNR, KPL, X1R, URF, P8>(item / NC, item % NC, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1,
                                                smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0), nullptr, xpe, nullptr, nxe, nx % NC);
      xpe = nxe;
      first = false;
    }
  } else {
    const int nu = GUF ? __ldcg(nunits) : nunits[0];
    const int nl = min(DN_SPLIT_L, nu);
    const int nn = (nu - nl) * NC;
    const int total = nn + nl * 2 * NC;
    for (int item = i0; item < total; item += gridDim.x) {
      if (item < nn) {
        gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, GUF, D8, 0, 0, KPL, 0, URF, P8>(item / NC, item % NC, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1,
                                                  smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0));
      } else {
        const int j = item - nn, u = nu - nl + j / (2 * NC), pc = j % (2 * NC);
        if ((GUF ? __ldcg(units + 3 * u + 2) : units[3 * u + 2]) <= 8)
          gemm_item<MODE, 1, DN_SPLIT_ST, 4, FASTS, SYNCW, NW, GUF, D8, 0, 0, KPL, 0, URF, P8>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,
                                                            done, need);
        else if (pc < NC)
          gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, GUF, D8, 0, 0, KPL, 0, URF, P8>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,
                                                    done, need);
      }
      first = false;
    }
  }
  if (first && !done) griddep_wait();  // no item: still order before dependents
  if constexpr (MODE == 2 && R2 == 9) griddep_wait();  // complete only after the gate/up grid: its slot exchanges land before moe_final_d1's reset
  }
}

// out[t] = sum over local slots s: w[t,s] * z * rsqrt(sumsq/4096 + 1e-8), z = y[pos] * bf16(1 + post_norm_w), FP32
template <bool ALL>
__global__ void __launch_bounds__(256) moe_final(const u16* __restrict__ Y, const int* __restrict__ pos,
    const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out,
    int* __restrict__ done, int ndone) {
  griddep_wait();
  const int t = blockIdx.x, col = blockIdx.y * 1024 + threadIdx.x * 4;
  const uint2 wv = *(const uint2*)(nw1 + col);
""" + _NORM_W + r"""
  if (ALL) {  // ALL: all 8 slots load (rows clamped to 0, results selected)
    int ps[8];
    float r[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) ps[s] = pos[t * 8 + s];
    uint2 y[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = max(ps[s], 0);
      r[s] = tw[t * 8 + s] * rsqrtf(sumsq[q] * (1.0f / KD) + 1e-8f);
      y[s] = *(const uint2*)(Y + (size_t)q * KD + col);
    }
""" + _Y_ACC8 + r"""
  } else
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int p = pos[t * 8 + s];
    if (p >= 0) {
      const float r = tw[t * 8 + s] * rsqrtf(sumsq[p] * (1.0f / KD) + 1e-8f);
""" + _Y_ACC4 + r"""
    }
  }
""" + _OUT_STORE + r"""
  if (done && blockIdx.x == 0 && blockIdx.y == 0)  // GUF: after the downs (griddep_wait): re-arm the unit counters
    for (int i = threadIdx.x; i < ndone; i += blockDim.x) done[i] = 0;
}
"""))

# moe_final_d1 (1-token final) builds from _SRC + this so the kernels above keep their source
_SRC_D1 = (
  _SRC
  + r"""
template <bool ALL, bool PF = false>
__global__ void __launch_bounds__(256) moe_final_d1(const u16* __restrict__ Y, const int* __restrict__ pos,
    const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out,
    int* __restrict__ done, int ndone) {
  static_assert(ALL || !PF, "PF: only the ALL form reads y with __ldcg");
  if constexpr (!PF) griddep_wait();
  const int t = blockIdx.x, col = blockIdx.y * 1024 + threadIdx.x * 4;
  const uint2 wv = PF ? __ldcg((const uint2*)(nw1 + col)) : *(const uint2*)(nw1 + col);
""" + _NORM_W + r"""
  const int lane = threadIdx.x & 31;
  int slot_pos = -1;
  float slot_r = 0.f;
  if constexpr (!PF) {
  if (lane < 8) {
    slot_pos = pos[t * 8 + lane];
    if (ALL || slot_pos >= 0) {
      const int q = max(slot_pos, 0);
      slot_r = tw[t * 8 + lane] * rsqrtf(sumsq[q] * (1.0f / KD) + 1e-8f);
    }
  }
  } else {  // PF: pos (fenced table) and tw (input) before the wait; sumsq and y after it
    float slot_tw = 0.f;
    if (lane < 8) {
      slot_pos = __ldcg(pos + t * 8 + lane);
      slot_tw = __ldcg(tw + t * 8 + lane);
    }
    griddep_wait();
    if (lane < 8 && (ALL || slot_pos >= 0)) {
      const int q = max(slot_pos, 0);
      slot_r = slot_tw * rsqrtf(__ldcg(sumsq + q) * (1.0f / KD) + 1e-8f);
    }
  }
  if (ALL) {
    int ps[8];
    float r[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) ps[s] = __shfl_sync(0xffffffffu, slot_pos, s);
    uint2 y[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = max(ps[s], 0);
      r[s] = __shfl_sync(0xffffffffu, slot_r, s);
      y[s] = PF ? __ldcg((const uint2*)(Y + (size_t)q * KD + col)) : *(const uint2*)(Y + (size_t)q * KD + col);
    }
""" + _Y_ACC8 + r"""
  } else
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int p = __shfl_sync(0xffffffffu, slot_pos, s);
    const float r = __shfl_sync(0xffffffffu, slot_r, s);
    if (p >= 0) {
""" + _Y_ACC4 + r"""
    }
  }
""" + _OUT_STORE + r"""
  if (done && blockIdx.x == 0 && blockIdx.y == 0)  // GUF: re-arm the unit counters
    for (int i = threadIdx.x; i < ndone; i += blockDim.x) done[i] = 0;
}
"""
)

# warpgroup kernels' shared helpers
_SRC_B = (
  _SRC
  + r"""
#define GB_WS 1152
#define GS_CW 1984  // GWS: per-pass code-base centre (a pass's 4 steps x 1152 + 512 B fit the LDGSTS immediates)
#define GS_CS 1728
#define GB_SS 4608
// scale4_fast with the << 4 as a multiply by a run-time 16 (k16)
__device__ __forceinline__ void scale4_rt(u32 v, u32 k16, u32& a0, u32& a1, u32& b0, u32& b1) {
  a0 = __byte_perm(v, 0, 0x4040) * k16 + 0x3F803F80u;
  a1 = __byte_perm(v, 0, 0x4141) * k16 + 0x3F803F80u;
  b0 = __byte_perm(v, 0, 0x4242) * k16 + 0x3F803F80u;
  b1 = __byte_perm(v, 0, 0x4343) * k16 + 0x3F803F80u;
}
"""
)

def _gw_dispatch(targs: str, args: str, *, largest_first: bool = False) -> str:
  """Dispatch to the 1..4 token-group specializations."""
  groups = (4, 3, 2, 1) if largest_first else (1, 2, 3, 4)
  lines = []
  for i, ng in enumerate(groups):
    cond = "ng >= 4 || ng <= 0" if largest_first and i == 0 else f"ng == {ng}"
    if i == 0:
      branch = f"if ({cond})"
    elif i == 3:
      branch = "else"
    else:
      branch = f"else if ({cond})"
    lines.append(f"    {branch} gw_item<ST, FASTS, {ng}, SC, OPQ, {targs}>({args});")
  return "\n".join(lines)

_GU_TARGS = "true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, false, false, 0, true"
_GU_ARGS = "u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, 0, Sb"
_DN_TARGS = "false, false, false, MS1, D8, GWS, KG, false, false, 0, 8, false, false, 0, true"
_DN_ARGS = "u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, 0, 0, 1, nullptr, nullptr, 0, Sb"
_KH_TARGS = "false, false, true, MS1, D8, GWS, KG, KSV, false, VEC, 8, PBDV, false, PK, true"
_KH_ARGS = "u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick, 0, Sb"

_GW_DOWN_PARAMS = r"""    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, u16* __restrict__ Y,
    float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need,
"""

# Warpgroup kernels (sm_90a, m64n(8 NG)k16, NG = 8-token groups): decoded weights = register A operand, token rows =
# swizzled shared B; the gate/up writes the intermediate in the down's fragment K order.
_SRC_W = (
  _SRC_B
  + r"""
typedef unsigned long long u64;
__device__ __forceinline__ u64 wg_desc(u32 a) {  // K-major, 128B swizzle, 8-row groups 1024 B apart
  return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
""" + _WGMMA_SYNC + r"""
"""
  + "".join(wgmma_fn(n) for n in (8, 16, 24, 32, 40, 48, 56, 64))
  + (r"""
template <int N> __device__ __forceinline__ void wgn(float* d, const u32* a, u64 b) {
  if constexpr (N == 8) wg8(d, a, b);
  else if constexpr (N == 16) wg16(d, a, b);
  else if constexpr (N == 24) wg24(d, a, b);
  else if constexpr (N == 32) wg32(d, a, b);
  else if constexpr (N == 40) wg40(d, a, b);
  else if constexpr (N == 48) wg48(d, a, b);
  else if constexpr (N == 56) wg56(d, a, b);
  else wg64(d, a, b);
}
// stops the compiler moving accumulator accesses across wgmma issue / wait points (else ptxas serializes)
template <int R> __device__ __forceinline__ void wg_pin(float (&acc)[2][R]) {
""" + _UNROLL2 + r"""
    for (int i = 0; i < R; ++i) asm volatile("" : "+f"(acc[t][i]) :: "memory");
}

// gw_item: one warpgroup-MMA GEMM item. GU: gate/up; KH: one K half; MS1: one-group steps on mma.sync; D8: dec8; GWS:
// warp-major weight copy; KLOOP bits: 1 KR last pass peeled, 2 KHO step 0's wait before the loop, 4 KX one x chunk at
// NG <= 2, 8 KP; KSV: vector-major K-half partials; CG: __ldcg table reads, no PDL wait; VEC & 2: staged 16-B Y stores;
// PBDV: a thread reads its own W words before the step barrier; PK 1 / 2: tail ticket peek; L1: code plane Wb + scale plane Sb.
template <int ST, bool FASTS, int NG, int SC, int OPQ, bool GU = false, bool PERM = false, bool KH = false,
          bool MS1 = false, bool D8 = false, bool GWS = false, int KLOOP = 0, bool KSV = false, bool CG = false, int VEC = 0, int NSM = 8, bool PBDV = false, bool EVFP = false, int PK = 0, bool L1 = false>
__device__ __forceinline__ void gw_item(const int u, const int ct, const bool pdl_wait, const unsigned char* __restrict__ Wb,
    const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units, u16* __restrict__ Y,
    float* __restrict__ sumsq, const u16* __restrict__ nw1, unsigned char* smem, int* __restrict__ done, int need,
    const int* __restrict__ stok = nullptr, u16* __restrict__ inter = nullptr, const int kh = 0, const int ts = 0,
    const int ksr = 1, float* __restrict__ kpart = nullptr, int* __restrict__ ktick = nullptr, const int plen = 0,
    const unsigned char* __restrict__ Sb = nullptr) {  // plen: two-unit item length (NG > 4); Sb: s13p / s2
  constexpr int XSB = NG > 4 ? 8192 : 4096, XCH = NG > 4 ? 4 : 2, NCT = GU ? 64 : 32, R = 4 * NG;  // 64 token rows at NG > 4
  constexpr bool MS = MS1 && NG == 1;  // MS1: mma.sync + ldmatrix, no async proxy, so no proxy fence
  constexpr bool KP = KLOOP & 8, KR = (KLOOP & 1) || KP, KHO = KLOOP & 2, KX = (KLOOP & 4) && NG <= 2;
  constexpr int NST = KH ? NSTEP / 2 : NSTEP;
  const int k0 = KH ? kh * (NSTEP / 2) : 0;
  const u32 xsm = (u32)__cvta_generic_to_shared(smem);  // [ST][32 rows x 128 B, swizzled], 1024-aligned
  unsigned char* wsb = smem + ST * XSB;  // [ST][GB_SS]
  const u32 wbase = xsm + ST * XSB;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = lane >> 2, c2 = (lane & 3) * 2;
  const unsigned char* wq = wsb + warp * GB_WS + lane * 16;
  const unsigned char* wsv = wsb + warp * GB_WS + 1024 + lane * 4;
  const u32 wsm = wbase + warp * GB_WS + lane * 16, ssm = wbase + warp * GB_WS + 1024 + lane * 4;
  const int e = CG ? __ldcg(units + 3 * u) : units[3 * u], start = CG ? __ldcg(units + 3 * u + 1) : units[3 * u + 1],
            len = NG > 4 ? plen : (CG ? __ldcg(units + 3 * u + 2) : units[3 * u + 2]);  // NG > 4: both units' rows
  u64p pol_ef, pol_nm;  // evict_first only for a sole-reader expert
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_nm));
  const bool sole = ((EVFP && NG > 4) ? len < 64 : len < 32) && (u == 0 || (CG ? __ldcg(units + 3 * (u - 1)) : units[3 * (u - 1)]) != e);
  const u64p polw = sole ? pol_ef : pol_nm;
  const int nt = ct * 4 + warp, t0 = 2 * nt;
  const unsigned char* wg = Wb + (size_t)(e * NCT + ct) * 64 * GB_SS;
  constexpr int WSTEP = GWS ? GB_WS : GB_SS;  // GWS: warp-major copy
  constexpr int WCW = (GWS && !L1) ? GS_CW : 0, WCS = (GWS && !L1) ? GS_CS : 0;
  const unsigned char* wl = L1 ? Wb + (((size_t)e * (GU ? 512 : 256) + (GU ? nt : t0)) * 64 + k0) * 512 + lane * 16
                               : wg + warp * (GWS ? 64 * GB_WS : GB_WS) + lane * 16 + k0 * WSTEP;
  const unsigned char* wl2 = wl + (GU ? 256 * 64 * 512 : 64 * 512);
  const unsigned char* wls = L1 ? Sb + (((size_t)e * (GU ? 256 : 128) + nt) * 64 + k0) * 128 + lane * 4
                                : wg + warp * (GWS ? 64 * GB_WS : GB_WS) + 1024 + lane * 4 + k0 * WSTEP;
  const u16* xsrc[XCH];
  u32 xdst[XCH];
  bool xok[XCH];
#pragma unroll
  for (int i = 0; i < XCH; ++i) {  // 16-B chunk ch of row `row` goes to chunk ch ^ (row & 7) (128B swizzle)
    const int idx = tid + 128 * i, row = idx >> 3, ch = idx & 7;
    xok[i] = row < len;
    xsrc[i] = X + (size_t)(GU ? (xok[i] ? (CG ? __ldcg(stok + start + row) : stok[start + row]) : 0) : start + (xok[i] ? row : 0)) * KD + k0 * 64 + ch * 8;
    xdst[i] = xsm + row * 128 + ((ch ^ (row & 7)) << 4);
  }
  auto load_x = [&](int buf, int step) {
#pragma unroll
    for (int i = 0; i < (KX ? 1 : XCH); ++i)  // KX: rows 16-31 exist only at NG > 2
      if (xok[i]) cp16(xdst[i] + buf * XSB, xsrc[i] + step * 64, 16);
  };
  auto load_w = [&](int buf, int step) {
    {
      cp16h(wsm + buf * GB_SS, wl + step * 512, polw);
      cp16h(wsm + buf * GB_SS + 512, wl2 + step * 512, polw);
      cp4h(ssm + buf * GB_SS, wls + step * 128, polw);
    }
  };
  if constexpr (GU) {  // gate/up: weights + token rows together (its kernel waited for the head kernel's tables)
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { load_w(s, s); load_x(s, s); cp_commit(); }
  } else {
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { load_w(s, s); cp_commit(); }  // weights first, then wait for the intermediate
  if (done) {
    if (tid == 0) done_wait(done + u, need, 32);
    __syncthreads();
  } else if (pdl_wait) griddep_wait();
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) load_x(s, s);
  cp_commit();
  }
  float acc[2][R];
""" + _UNROLL2 + r"""
    for (int i = 0; i < R; ++i) acc[t][i] = 0.f;
  wg_pin<R>(acc);
  u32 xd[XCH], k16 = blockDim.x >> 3;
#pragma unroll
  for (int i = 0; i < XCH; ++i) xd[i] = xdst[i];
  { if (OPQ) asm("" : "+r"(xd[0]), "+r"(xd[1]), "+r"(k16)); }
  u32 kc = 0;
  { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }
  {  // step 0's wait + proxy fence
  if (!GU) cp_wait<0>(); else cp_wait<ST - 2>();
  if constexpr (!MS) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  {
  static_assert(NST % ST == 0, "KR: whole passes");
  for (int s0 = 0; s0 < NST - ST; s0 += ST) {
    const unsigned char *wb = wl + (s0 + ST - 1) * (L1 ? 512 : WSTEP) + WCW, *wbs = wls + (s0 + ST - 1) * (L1 ? 128 : WSTEP) + WCS;
    const unsigned char* wb2 = wb + (GU ? 256 * 64 * 512 : 64 * 512);  // L1: the second tile = wb + a constant (no opaque copy: ptxas may rematerialise it)
""" + _X_PTRS + r"""
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if constexpr (!PBDV) __syncthreads();  // PBDV: own cp.async words are read first
""" + _W_FRAG + r"""
      if (OPQ) {
        {
""" + _CP_W_L1 + r"""
        }
      } else if (ls < NST) { load_w(lb, ls); load_x(lb, ls); }
""" + _GW_DECODE_MMA + r"""    }
  }
  {
    int s0 = NST - ST;
    asm("" : "+r"(s0));  // opaque: no tail addresses held over the main loop
    const unsigned char *wb = wl + (s0 + ST - 1) * (L1 ? 512 : WSTEP) + WCW, *wbs = wls + (s0 + ST - 1) * (L1 ? 128 : WSTEP) + WCS;
    const unsigned char* wb2 = wb + (GU ? 256 * 64 * 512 : 64 * 512);
""" + _X_PTRS + r"""
#pragma unroll 1
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if constexpr (!PBDV) __syncthreads();
""" + _W_FRAG + r"""
      if (OPQ) {
        if (buf == 0) {  // ls = NST - 1
""" + _CP_W_L1 + r"""
        }
      } else if (ls < NST) { load_w(lb, ls); load_x(lb, ls); }
""" + _GW_DECODE_MMA + r"""    }
  }
  }
  static_assert(!KH || KSV, "K halves exchange vector-major partials (KSV)");
  if constexpr (KH) {  // K-split half: the second finisher adds the other half; PK 1: one that sees the ticket at >= 1 merges with no atomic
    if (ksr) {
      float4* mine = (float4*)(kpart + (size_t)(ts * 2 + kh) * 4096) + tid;
      const float4* oth = (const float4*)(kpart + (size_t)(ts * 2 + (kh ^ 1)) * 4096) + tid;
      volatile int* kt = (volatile int*)smem;  // the token-tile ring, free once every warp's last MMA smem read is done
      bool peeked = false;
      if constexpr (PK == 1) {  // pk1: peek before storing; a second finisher stores no partial
        __syncthreads();  // every warp's last MMA smem read is done (kt reuses the ring)
        if (tid == 0) {
          int v;
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ktick + ts) : "memory");
          kt[0] = v;
        }
        __syncthreads();
        peeked = kt[0] != 0;
      }
      if (!peeked) {
#pragma unroll
        for (int q = 0; q < R / 2; ++q) {
          const int t = 4 * q / R, i = 4 * q % R;
          mine[q * 128] = make_float4(acc[t][i], acc[t][i + 1], acc[t][i + 2], acc[t][i + 3]);
        }
        __syncthreads();  // every thread's partial (and every warp's last MMA smem read) is done
        if (tid == 0) {
          int v = 0;
          if (v == 0)
            asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(v) : "l"(ktick + ts), "r"(1) : "memory");
          kt[0] = v;
        }
        __syncthreads();
        if (kt[0] == 0) return;  // first finisher: the other half completes the item
      }
#pragma unroll
      for (int q = 0; q < R / 2; ++q) {
        const int t = 4 * q / R, i = 4 * q % R;
        const float4 o = __ldcg(oth + q * 128);
        acc[t][i] += o.x; acc[t][i + 1] += o.y; acc[t][i + 2] += o.z; acc[t][i + 3] += o.w;
      }
    }
  }
  // Marlin's epilogue, as gemm_item's: FP32 accumulator -> BF16, then a BF16 multiply by the global scale
  const u32 gs = f2bf(GS[e]) * 0x10001u;  // BF16, in both halves
  if constexpr (GU) {  // accumulator [4 g + i] / [4 g + 2 + i]: rows r0 / r0 + 8, token 8 g + c2 + i
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tk = g * 8 + c2 + i;
        if (tk < len) {
          u16* o = inter + (size_t)(start + tk) * KD;  // gate, up and their SiLU product rounded to BF16 as in SGLang
          int o0 = nt * 16 + r0, o1 = o0 + 8;
          static_assert(!L1 || PERM, "L1: w13p8's rows are the PERM order");
          if (PERM && !L1) {  // feature f at (f & ~63) + linv(f & 63) (L1: w13p8 row 16 nt + r IS that position)
            o0 = (o0 & ~63) + 16 * ((o0 >> 2) & 3) + 2 * ((o0 & 63) >> 4) + (o0 & 1) + 8 * ((o0 >> 1) & 1);
            o1 = (o1 & ~63) + 16 * ((o1 >> 2) & 3) + 2 * ((o1 & 63) >> 4) + (o1 & 1) + 8 * ((o1 >> 1) & 1);
          }
          float gt = bf2f((u16)bmul(f2bf(acc[0][4 * g + i]), gs)), up = bf2f((u16)bmul(f2bf(acc[1][4 * g + i]), gs));
          o[o0] = f2bf(silu_e(gt) * up);
          gt = bf2f((u16)bmul(f2bf(acc[0][4 * g + 2 + i]), gs)); up = bf2f((u16)bmul(f2bf(acc[1][4 * g + 2 + i]), gs));
          o[o1] = f2bf(silu_e(gt) * up);
        }
      }
    __syncthreads();
    if (done && tid == 0) {  // publish: this CTA's tile of unit u is written (NG > 4: and of unit u + 1)
      publish_e(done + u);
    }
    return;
  }
  float w1v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) w1v[i] = bf2f(nw1[t0 * 16 + r0 + 8 * i]);
#pragma unroll
  for (int g = 0; g < NG; ++g)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int tk = g * 8 + c2 + i;
      float ss = 0.f;
      if (tk < len) {
        const u16 y0 = (u16)bmul(f2bf(acc[0][4 * g + i]), gs), y1 = (u16)bmul(f2bf(acc[0][4 * g + 2 + i]), gs);
        const u16 y2 = (u16)bmul(f2bf(acc[1][4 * g + i]), gs), y3 = (u16)bmul(f2bf(acc[1][4 * g + 2 + i]), gs);
        if constexpr (VEC & 2) {
          const u32 rr = xsm + XSB + tk * 256 + r0 * 2;
          asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 0) ^ (tk & 7)) << 4)), "h"(y0) : "memory");
          asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 1) ^ (tk & 7)) << 4)), "h"(y1) : "memory");
          asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 2) ^ (tk & 7)) << 4)), "h"(y2) : "memory");
          asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 3) ^ (tk & 7)) << 4)), "h"(y3) : "memory");
        } else {
          u16* o = Y + (size_t)(start + tk) * KD + t0 * 16 + r0;  // y rounded to BF16 as in SGLang
          o[0] = y0; o[8] = y1; o[16] = y2; o[24] = y3;
        }
        const float z0 = bf2f(y0) * w1v[0], z1 = bf2f(y1) * w1v[1], z2 = bf2f(y2) * w1v[2], z3 = bf2f(y3) * w1v[3];
        ss = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      ss += __shfl_xor_sync(0xffffffffu, ss, 16);
      if (r0 == 0 && tk < len) atomicAdd(sumsq + start + tk, ss);
    }
  if constexpr (VEC & 2) {  // staged stores: buffers 1-2's X slots are free after the K loop (KR; the tail's ticket: smem[0])
    static_assert(KR && ST == 4, "staged stores use ring buffers 1-2, free after the K loop only in KR's ST-4 form");
    __syncthreads();
    for (int q = tid; q < len * 16; q += 128) {
      const int r = q >> 4, c = q & 15;
      uint4 v;  // the CTA's 128 columns start at ct * 128 = (t0 * 16) & ~127 (t0 is live; ct is not)
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "r"(xsm + XSB + r * 256 + ((c ^ (r & 7)) << 4)) : "memory");
      *(uint4*)(Y + (size_t)(start + r) * KD + ((t0 * 16) & ~127) + c * 8) = v;
    }
  }
  __syncthreads();
}

// Gate/up grid at 49+ tokens (after the head kernel)
template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false, bool GWS = false, int KLOOP = 0>
__global__ void __launch_bounds__(128, 5) moe_gwul1(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, const int* __restrict__ stok,
    u16* __restrict__ inter, int* __restrict__ done,
    const unsigned char* __restrict__ Sb) {
""" + _GW_KLOOP + r"""
  griddep_wait();  // routing tables from the head kernel
  griddep_launch();
  const int total = nunits[0] * 64;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int u = item / 64, ct = item % 64, ng = (units[3 * u + 2] + 7) >> 3;
""" + _gw_dispatch(_GU_TARGS, _GU_ARGS) + r"""
  }
}

// Down grid at 49..199 tokens
template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool GWS = false, int KLOOP = 0>
__global__ void __launch_bounds__(128, 5) moe_gw5rl1(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
""" + _GW_DOWN_PARAMS + r"""    const unsigned char* __restrict__ Sb) {
""" + _GW_KLOOP + r"""
  griddep_launch();
  const int total = nunits[0] * 32;
  bool first = true;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int u = item / 32, ng = (units[3 * u + 2] + 7) >> 3;
""" + _gw_dispatch(_DN_TARGS, _DN_ARGS, largest_first=True) + r"""
    first = false;
  }
  if (first && !done) griddep_wait();
}

// Down grid at 200+ tokens
template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool GWS = false, int KLOOP = 0>
__global__ void __launch_bounds__(128) moe_gwl1(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
""" + _GW_DOWN_PARAMS + r"""    const unsigned char* __restrict__ Sb) {
  constexpr int KG = KLOOP;
""" + _GW_HEAD + r"""
  const int total = nunits[0] * 32;
  bool first = true;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int u = item / 32, ng = (units[3 * u + 2] + 7) >> 3;
""" + _gw_dispatch(_DN_TARGS, _DN_ARGS) + r"""
    first = false;
  }
  if (first && !done) griddep_wait();
}

// Tail grid: the last ksl units' down items, each as two K halves (a CTA per half)
template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool GWS = false, int KLOOP = 0, bool KSV = false, int VEC = 0, bool PBDV = false, int PK = 0>
__global__ void __launch_bounds__(128) moe_gwsl1(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
""" + _GW_DOWN_PARAMS + r"""    int ksl, float* __restrict__ kpart, int* __restrict__ ktick,
    const unsigned char* __restrict__ Sb) {
  constexpr int KG = (D8 && GWS) ? KLOOP : (KLOOP & 7);
""" + _GW_HEAD + r"""
  const int nu = nunits[0], kl = min(ksl, nu), j = blockIdx.x;
  if (j < kl * 64) {
    const int u = nu - kl + j / 64, ct = (j % 64) >> 1, kh = j & 1, ts = (j / 64) * 32 + ct;
    const int ng = (units[3 * u + 2] + 7) >> 3;
""" + _gw_dispatch(_KH_TARGS, _KH_ARGS) + r"""
  }
  griddep_wait();  // complete only after the main down grid: moe_final's griddepcontrol.wait then covers every down item
}
""")
)

# moe_headl / moe_head5l (ROLES 0 / 1, 49+ tokens): CTA 0 builds routing tables, CTAs 1.. permute hidden states
_SRC_FH = ((r"""
typedef unsigned int u32;
#define N_LOCAL 32  // = host N_LOCAL
#define PREP2_PP 4
#if ROLES  // moe_head5l: also stores each unit's role (0 single, 1 pair head, 2 rider)
#define HEAD moe_head5l
#define ROLE_ARGS , int* __restrict__ role, int pmode
#else
#define HEAD moe_headl
#define ROLE_ARGS
#endif
__global__ void __launch_bounds__(1024) HEAD(const u32* __restrict__ X, u32* __restrict__ Xp, int nxp, const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, int tc,
    int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,
    float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl ROLE_ARGS) {
  if (blockIdx.x > 0) {
  const int lsl = lstart_ptr ? *lstart_ptr : lstart0;  // a token with no local expert is never read from Xp
  for (int i = 4 * ((blockIdx.x - 1) * 1024 + threadIdx.x); i < nxp; i += 4 * (gridDim.x - 1) * 1024) {
      const int4 ka = *(const int4*)(ids + 8 * (i >> 11)), kb = *(const int4*)(ids + 8 * (i >> 11) + 4);  // its token's 8 ids (2,048 u32 a token)
      if (((unsigned)(ka.x - lsl) >= 32u) & ((unsigned)(ka.y - lsl) >= 32u) & ((unsigned)(ka.z - lsl) >= 32u) & ((unsigned)(ka.w - lsl) >= 32u)
          & ((unsigned)(kb.x - lsl) >= 32u) & ((unsigned)(kb.y - lsl) >= 32u) & ((unsigned)(kb.z - lsl) >= 32u) & ((unsigned)(kb.w - lsl) >= 32u))
        continue;
      const uint4 v = *(const uint4*)(X + i);
      const u32 w[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int f = 2 * (i + j), p = f & 63;
        Xp[((f & ~63) + 16 * ((p >> 2) & 3) + 2 * (p >> 4) + 8 * ((p >> 1) & 1)) >> 1] = w[j];
      }
    }
    return;
  }
  __shared__ int cnt[32], off[32], order[32];
  const int tid = threadIdx.x;
""" + _ROUTE_LOAD_RANK + r"""  if (tid < 32) {  // one warp: order experts by count (largest first), offsets, unit table
""") + _ROUTE_ORDER_UNITS + r"""#if ROLES
    const int u0 = u, nt = __shfl_sync(F, ub, 31), lim = min(ub, pmode ? nt - ksl : 0);  // pairs stay inside the run and [0, nmain)
    for (int s = 0; s < ce; s += tc, ++u) {
      units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s);
      const int o = (u ^ u0) & 1;  // offset parity: even = a pair head, odd = a rider, when the pair's head index + 1 < lim
      role[u] = u - o + 1 < lim ? 1 + o : 0;
    }
#else
    for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }
#endif
  }
  __syncthreads();
""" + _PREP2_POS + r"""
}
""")

# Host: one launch plan per token band (1..8, 9..48, 49..512); launches after a band's first are PDL.
TOP_K = (
  8  # the kernels assume 8
)
MAX_T = 512  # routing ranks 4 pairs per thread (PREP2_PP) on 1,024 threads: 4,096 pairs
T_ROUTE_IN_GEMM = (
  8  # to here the gate/up grid routes itself: one launch fewer before the GEMMs
)
T_K8 = 2  # to here the down GEMM splits K 8 ways (8 warps an item) so its few items fill 2 CTAs per SM
T_G2 = 48  # to here moe_gemm on 16-token units; above, warpgroup kernels on 32-token units
T_KPL = 17  # from here to T_G2 the K loop is versioned on the unit's token-group count (KPL)
T_GWL = 200  # from here the down grid is moe_gwl1; below, moe_gw5rl1 holds 5 CTAs per SM
WARM_T = (
  1,
  2,
  3,
  9,
  17,
  49,
  200,
)  # first T of each kernel set: a call at each compiles every kernel here

STAGES = 4  # cp.async ring depth (ST)
GATE_SMEM = 2560  # bytes after a moe_gemm gate/up CTA's ring: scratch for its own routing (24 + 64 + 512 ints)
GUF_RMAX = 16  # = the CUDA define: items a gate/up CTA routes up front at 2..8 tokens (20 shared-memory ints each)
GATE_UP_CTAS = 5  # warpgroup gate/up CTAs per SM at most
DN_UNITS_3_8 = 16  # down grid at 3..8 tokens: CTAs for 16 units (more are rare; the item loop takes any overflow)
DN_SPLIT_L = 6  # = the CUDA define: at 9..48 tokens the last 6 units' down items run as halves on extra CTAs
TAIL_UNITS = 4  # units on the tail grid (49+ tokens)
# = R2_NSM_DEV: SM count of the 1-token gate/up's second-round form (H200; H100 has 132 too)
R2_NSM = 132
R2_NDONE = 230  # = CUDA R2_OR + 32: done words moe_final_d1 re-arms in that form

def _source(name: str):
  """CUDA text and compile options for kernel `name`."""
  if name in ("moe_headl", "moe_head5l"):
    return f"#define ROLES {int(name == 'moe_head5l')}\n" + _SRC_FH, {}
  if name.startswith("moe_gw"):
    return _SRC_W, {"compute_capability": "90a"}
  return (_SRC_D1 if name.startswith("moe_final_d1<") else _SRC), {}

_KERNELS = Kernels("muse_spark_nvfp4_moe_sm90_decode", _source)
_launch, _occupancy = _KERNELS.launch, _KERNELS.occupancy

def _gemm(
  mode: int,
  g: int,
  ks: int,
  fast: bool,
  syncw: bool = True,
  guf: bool = False,
  r2: int = 0,
  xpf: int = 0,
  unr: int = 0,
  kpl: int = 0,
  cf: int = 0,
  x1r: int = 0,
) -> str:
  """moe_gemm instance name: MODE 1 gate/up, 2 down; G 8-token groups; KS K split on max(4, KS) warps; R2 2 second-round
    items by SM rank, 9: the down waits for that grid's exit."""
  tail = [xpf, unr, kpl, cf, x1r]
  if mode == 1:
    tail += [1, 2]
  else:
    while tail and not tail[-1]:
      tail.pop()
  return ("moe_gemm<" + ", ".join(str(a).lower() for a in [mode, g, STAGES, ks, fast, syncw, max(4, ks), guf, r2, True] + tail) + ">")

def _gemm_smem(g: int, ks: int) -> int:
  """A moe_gemm CTA's dynamic shared memory: STAGES ring stages (x tiles + weights) + the K-split reduction."""
  nw = max(4, ks)
  return STAGES * (ks * 8 * g * 72 * 2 + nw * 1152) + (nw * 8 * g * 32 * 4 if ks > 1 else 0)

GW_SMEM = (
  STAGES * (4096 + 4608) + 1024
)  # a warpgroup CTA: ring stages (token tile + weight chunk) + alignment slack

def init_state(state: dict) -> None:
  """Adds this module's part to the prefill module's prepare() state (packed experts, scales, norm weight are shared)."""
  # 1..8 tokens: unit counters [0, 64), 1-token gate/up SM counts, tickets, slots [64, R2_NDONE); the final re-arms them
  state["guf_done"] = torch.zeros(256, dtype=torch.int32, device=state["gs13"].device)

def _tokens_1_8(x, ids, tw, local_start: int, state: dict) -> torch.Tensor:
  """Gate/up (leads the chain; its CTA 0 writes the routing tables) -> down -> final, on 8-token units."""
  m, dev, fast = x.shape[0], x.device, state["fast"]
  p = m * TOP_K
  sms = torch.cuda.get_device_properties(dev).multi_processor_count
  max_units = min(N_LOCAL, p) + (p + 7) // 8  # sum over experts of ceil(count / 8)
  units, nunits, stok, pos = torch.empty(3 * max_units + 1 + 2 * p, dtype=torch.int32, device=dev).split([3 * max_units, 1, p, p])
  sumsq = torch.empty(p, dtype=torch.float32, device=dev)
  inter = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
  y = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
  out = torch.empty((m, KD), dtype=torch.bfloat16, device=dev)
  done, nw1 = state["guf_done"], state["nw1"]
  need = 256  # gate/up CTA tiles per unit

  # Gate/up K split 4: named-barrier slices at 1 token (4 CTAs/SM), __syncwarp from 2 (5); CTAs/SM tuned without CF / X1R
  syncw = m >= 2
  smem = (
    _gemm_smem(1, 4) + GATE_SMEM + 4 * 48 * 4 + (GUF_RMAX * 20 * 4 if m > 1 else 0)
  )  # + each warp's rows and ranks, + the item slots
  per_sm = _occupancy(_gemm(1, 1, 4, fast, syncw, guf=True), smem)
  r2 = 0
  if (m == 1 and sms == R2_NSM and per_sm == 4 and _occupancy(_gemm(1, 1, 4, fast, syncw, guf=True, r2=2), smem) == 4):
    r2 = 2  # second-round offers need 132 SMs and exactly 4 CTAs on each
  ndone = R2_NDONE if r2 else max_units
  _launch(
    _gemm(1, 1, 4, fast, syncw, guf=True, r2=r2, cf=1, x1r=int(m == 1)),
    (min(max_units * need, sms * per_sm), 1, 1),
    (128, 1, 1),
    [
      state["w13p8"], state["s13p"], state["gs13"],
      x,
      units, nunits, stok,
      inter, y, sumsq, nw1,
      done, need,
      ids, p, local_start, None, pos,
    ],
    smem,
  )

  if m <= T_K8:  # the decode-ahead K loop exists on the integer scale path only
    name = _gemm(2, 1, 8, fast, guf=True, r2=9 if r2 else 0, unr=2 if fast else 0, x1r=int(fast and m == 1))
    smem, threads = _gemm_smem(1, 8), 256
    grid = min(max_units * 128, sms * _occupancy(name, smem, threads))
  else:
    name, smem, threads = _gemm(2, 1, 4, fast, guf=True), _gemm_smem(1, 4), 128
    grid = (
      min(max_units, DN_UNITS_3_8) * 128
    )  # one CTA per possible item: the hardware gives each freed slot the next
  _launch(
    name,
    (grid, 1, 1),
    (threads, 1, 1),
    [
      state["w2n8"], state["s2"], state["gs2"],
      inter,
      units, nunits, stok,
      inter, y, sumsq, nw1,
      done, need,
      None, p, local_start, None, pos,
    ],
    smem,
    pdl=True,
  )
  _launch(
    "moe_final_d1<true, true>" if m == 1 else "moe_final<true>",
    (m, 4, 1),
    (256, 1, 1),
    [y, pos, tw, sumsq, nw1, out, done, ndone],
    pdl=True,
  )
  return out

def _tables(m: int, unit_tokens: int, dev):
  """Routing tables for 9+ tokens in one int32 buffer: units (3 ints each), unit count, a done counter per unit, tail
    tickets (32 per tail unit), each pair's token and y row, the main down grid's unit count; + each pair's sum of z^2."""
  p = m * TOP_K
  max_units = (
    min(N_LOCAL, p) + (p + unit_tokens - 1) // unit_tokens
  )  # sum over experts of ceil(count / unit_tokens)
  iw = torch.empty(4 * max_units + 1 + 32 * TAIL_UNITS + 2 * p + 1, dtype=torch.int32, device=dev)
  return (max_units, *iw.split([3 * max_units, 1, max_units, 32 * TAIL_UNITS, p, p, 1]), torch.empty(p, dtype=torch.float32, device=dev))

def _tokens_9_48(x, ids, tw, local_start: int, state: dict) -> torch.Tensor:
  """moe_prep2 -> gate/up -> down -> final, on 16-token units (G 2), K split 2."""
  m, dev, fast = x.shape[0], x.device, state["fast"]
  p = m * TOP_K
  sms = torch.cuda.get_device_properties(dev).multi_processor_count
  max_units, units, nunits, done, ktick, stok, pos, nmain, sumsq = _tables(m, 16, dev)
  # early = 1: moe_prep2 releases the gate/up grid at once
  _launch(
    "moe_prep2",
    (1, 1, 1),
    (1024, 1, 1),
    [
      ids, p, local_start, None, 16,
      units, nunits, stok, pos, sumsq, done,
      max_units + 32 * TAIL_UNITS, 1, nmain, TAIL_UNITS,
    ],
  )
  inter = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
  y = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
  out = torch.empty((m, KD), dtype=torch.bfloat16, device=dev)
  nw1, kpl = state["nw1"], int(m >= T_KPL)
  need = 128  # gate/up CTA tiles per unit
  smem = _gemm_smem(2, 2)
  # CTAs per SM as tuned (no XPF / KPL, the ring's own shared memory)
  grid = min(max_units * need, sms * _occupancy(_gemm(1, 2, 2, fast), smem))
  _launch(
    _gemm(1, 2, 2, fast, xpf=1, kpl=kpl),
    (grid, 1, 1),
    (128, 1, 1),
    [
      state["w13p8"], state["s13p"], state["gs13"],
      x,
      units, nunits, stok,
      inter, y, sumsq, nw1,
      done, need,
      None, p, local_start, None, pos,
    ],
    smem + GATE_SMEM,
    pdl=True,
  )
  _launch(
    _gemm(2, 2, 2, fast, kpl=kpl),
    ((max_units + DN_SPLIT_L) * 64, 1, 1),
    (128, 1, 1),  # one CTA per possible item
    [
      state["w2n8"], state["s2"], state["gs2"],
      inter,
      units, nunits, stok,
      inter, y, sumsq, nw1,
      done, need,
      None, p, local_start, None, pos,
    ],
    smem,
    pdl=True,
  )
  _launch("moe_final<true>", (m, 4, 1), (256, 1, 1), [y, pos, tw, sumsq, nw1, out, None, 0], pdl=True)
  return out

def _tokens_49_512(x, ids, tw, local_start: int, state: dict) -> torch.Tensor:
  """Head (routing + hidden states in the warpgroup kernels' order) -> gate/up -> down + its K-split tail -> final, on 32-token units."""
  m, dev, fast = x.shape[0], x.device, str(state["fast"]).lower()
  p = m * TOP_K
  sms = torch.cuda.get_device_properties(dev).multi_processor_count
  max_units, units, nunits, done, ktick, stok, pos, nmain, sumsq = _tables(m, 32, dev)
  xp = torch.empty_like(x)
  # Head: at most one 1,024-thread CTA per SM in all
  head = [
    x, xp, m * KD // 2,
    ids, p, local_start, None, 32,
    units, nunits, stok, pos, sumsq, done,
    max_units + 32 * TAIL_UNITS, 0, nmain, TAIL_UNITS,
  ]
  if m >= T_GWL:
    head += [torch.empty(max_units, dtype=torch.int32, device=dev), 1]
  _launch("moe_head5l" if m >= T_GWL else "moe_headl", (1 + min(sms - 1, (m + 1) // 2), 1, 1), (1024, 1, 1), head)
  inter = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
  y = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
  out = torch.empty((m, KD), dtype=torch.bfloat16, device=dev)
  nw1 = state["nw1"]
  name = f"moe_gwul1<{STAGES}, {fast}, 2, 1, true, true, true, true, 7>"
  _launch(
    name,
    (min(max_units * 64, sms * min(GATE_UP_CTAS, _occupancy(name, GW_SMEM))), 1, 1),
    (128, 1, 1),
    [
      state["w13p8"], state["gs13"], xp,
      units, nunits, stok,
      inter, done, state["s13p"],
    ],
    GW_SMEM,
    pdl=True,
  )
  name = (
    f"moe_gwl1<{STAGES}, {fast}, 2, 1, true, true, true, 7>"
    if m >= T_GWL
    else f"moe_gw5rl1<{STAGES}, {fast}, 2, 1, true, true, false, 7>"
  )
  _launch(
    name,
    (max_units * 32, 1, 1),
    (128, 1, 1),  # one CTA per possible item of the units before the tail's
    [
      state["w2n8"], state["gs2"], inter,
      units, nmain,
      y, sumsq, nw1, done,
      64, state["s2"],
    ],
    GW_SMEM,
    pdl=True,
  )
  kpart = torch.empty(
    TAIL_UNITS * 32 * 2 * 128 * 32, dtype=torch.float32, device=dev
  )  # [tail item, K half, thread, 32] FP32 partials
  _launch(
    f"moe_gwsl1<{STAGES}, {fast}, 2, 1, true, true, true, 7, true, {0 if m >= T_GWL else 2}, true, 1>",
    (TAIL_UNITS * 64, 1, 1),
    (128, 1, 1),
    [
      state["w2n8"], state["gs2"], inter,
      units, nunits,
      y, sumsq, nw1, done, 64,
      TAIL_UNITS, kpart, ktick, state["s2"],
    ],
    GW_SMEM,
    pdl=True,
  )
  _launch("moe_final<false>", (m, 4, 1), (256, 1, 1), [y, pos, tw, sumsq, nw1, out, None, 0], pdl=True)
  return out

def kernel_fn(x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, local_start: int, state: dict) -> torch.Tensor:
  """bfloat16 [T, 4096]: each token's weighted sum over its local experts' normed outputs. x: bfloat16 [T, 4096]; topk_ids: int32
    [T, 8] global expert ids, local = [local_start, local_start + N_LOCAL); topk_weights: float32 [T, 8]; state: the layer's dict from
    prepare() + init_state()."""
  m = x.shape[0]
  if not (1 <= m <= MAX_T and x.shape == (m, KD) and x.dtype == torch.bfloat16 and topk_ids.shape == (m, TOP_K)):
    raise ValueError(
      f"kernel_fn takes bfloat16 [1..{MAX_T}, {KD}] and ids [T, {TOP_K}], got {x.dtype} {tuple(x.shape)} and {tuple(topk_ids.shape)}"
    )
  band = (_tokens_1_8 if m <= T_ROUTE_IN_GEMM else _tokens_9_48 if m <= T_G2 else _tokens_49_512)
  return band(x.contiguous(), topk_ids.contiguous(), topk_weights.contiguous(), int(local_start), state)
