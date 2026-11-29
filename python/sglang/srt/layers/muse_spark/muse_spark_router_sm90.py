"""Muse Spark's MoE router logits on sm_90a for the batches of forward_split2 that a CUDA graph captures: three WGMMA
kernels, each serving the token counts it runs in one wave of blocks (see _ROUTES). Same numerics class as
forward_split2: BF16 x times the FP32 weight split into BF16 hi + lo, FP32 accumulation. Each block's last K part sums
the split-K partials in a fixed order, so the logits do not depend on the order the blocks finish (each rank routes its
own EP experts from its own logits). build() packs and checks every layer once after loading: all ranks serve or none
do. SGLANG_ENABLE_MUSE_SPARK_ROUTER_GEMM_SM90=0 keeps stock's forward_split2."""

import functools
import logging
from typing import NamedTuple

import torch

from sglang.srt.layers.muse_spark.muse_spark_sm90_launch import Kernels, tensor_map

# fmt: off

_WG_FENCE = r"""    const unsigned long long d0 = sw128(sbase);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll"""
_WG_COMMIT = r"""      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (j > 0) mbar_arrive(smem_u32(&empty[(j - 1) % S]));  // every consumer thread (count 128)"""

_TMA_STAGE = r"""        const u32 st = sbase + s * SB, fb = smem_u32(&full[s]);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(SB) : "memory");
        bulk_g2s(st, wsrc + (size_t)j * 2 * AB, 2 * AB, fb);  // hi + lo images of these 64 columns are adjacent
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(st + 2 * AB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(kp * KC + j * 64), "r"(t0), "r"(fb)
                     : "memory");"""
_STAGE_WAIT = r"""      const int s = j % S;
      mbar_wait(smem_u32(&full[s]), (j / S) & 1);
      const unsigned long long da = d0 + ((u32)(s * SB) >> 4), db = da + ((2 * AB) >> 4);
#pragma unroll"""

def _wgmma_shared_shared(n: int) -> str:
  """Emit the PTX operands for an m64nNk16 MMA with two shared-memory descriptors."""
  count = n // 2
  registers = ", ".join(f"%{i}" for i in range(count))
  outputs = ", ".join(f'"+f"(d[{i}])' for i in range(count))
  return rf"""template <> struct WG<{n}> {{
  static __device__ __forceinline__ void mma(float* d, unsigned long long da, unsigned long long db) {{
    asm volatile("{{\n.reg .pred p;\nsetp.ne.b32 p, %{count + 2}, 0;\nwgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{registers}}}, %{count}, %{count + 1}, p, 1, 1, 0, 0;\n}}\n"
                 : {outputs}
                 : "l"(da), "l"(db), "r"(1));
  }}
}};"""

_P = (
  r"""typedef unsigned int u32;

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u32 a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_cg4(float4* p, float4 v) {  // K-part partials go to L2, never L1
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ float4 ld_cg4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ unsigned long long sw128(u32 saddr) {
  return (unsigned long long)((saddr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
template <int NN> struct WG;
"""
  + "\n".join(_wgmma_shared_shared(n) for n in (16, 32, 64))
  + r""";;

struct alignas(64) TMap { unsigned long long v[16]; };
__device__ __forceinline__ void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }

template <int T, int KP, int S>
"""
)
# block coordinates: tg = token group, kp = K part, rt = row tile
_RT_BLOCK_SETUP = r"""  constexpr int K = 8192, N = 256, KC = K / KP, NQ = KC / 64, HQ = NQ / 2, AB = 8192, XB = T * 128, SB = 2 * AB + XB, RPW = 68;

  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ __align__(8) unsigned long long full[S], empty[S];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tg = blockIdx.x % TGN, kp = (blockIdx.x / TGN) % KP, rt = blockIdx.x / (TGN * KP), cid = rt * TGN + tg;
  const int t0 = tg * T, mloc = min(T, M - t0), r0 = rt * 64;
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  unsigned char* sgen = smem_raw + (sbase - smem_u32(smem_raw));
  if (tid == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), 128); }

  }
  __syncthreads();
"""
# K part partials to the workspace; the block's last part sums all KP in fixed order and stores the FP32 logits
_RT_MERGE_STORE = r"""  __syncthreads();
  const float* P = reinterpret_cast<const float*>(sgen);
  float4* const ws4 = reinterpret_cast<float4*>(ws) + (size_t)cid * KP * (T * 16);
  for (int e = tid; e < mloc * 16; e += 192)
    st_cg4(ws4 + (size_t)kp * (T * 16) + e, *reinterpret_cast<const float4*>(P + (e >> 4) * RPW + (e & 15) * 4));
  __shared__ unsigned last;
  __syncthreads();
  if (tid == 0) {  // release/acquire via the ticket: the barrier orders the CTA's stores before thread 0's fence
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    last = atomicAdd(cnt + cid, 1u) % KP == KP - 1;  // each call adds exactly KP tickets to every block it covers
    if (last) asm volatile("fence.acq_rel.gpu;" ::: "memory");
  }
  __syncthreads();
  if (!last) return;
  constexpr int EPT = (T * 16 + 191) / 192;  // out float4s per thread
  float4 v[EPT][KP];
#pragma unroll
  for (int i = 0; i < EPT; ++i)
    if (tid + i * 192 < mloc * 16) {
#pragma unroll
      for (int k = 0; k < KP; ++k) v[i][k] = ld_cg4(ws4 + (size_t)k * (T * 16) + tid + i * 192);
    }
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    const int e = tid + i * 192;
    if (e < mloc * 16) {
#pragma unroll
      for (int k = 1; k < KP; ++k) { v[i][0].x += v[i][k].x; v[i][0].y += v[i][k].y; v[i][0].z += v[i][k].z; v[i][0].w += v[i][k].w; }  // fixed order
      *reinterpret_cast<float4*>(out + (size_t)(t0 + (e >> 4)) * N + r0 + (e & 15) * 4) = v[i][0];
    }
  }
"""
_RT_PAIR_SUM_TO_SMEM = r"""    asm volatile("bar.sync 1, 128;" ::: "memory");  // operands no longer read and every load landed: the ring holds the transpose
    float* P = reinterpret_cast<float*>(sgen);
    const int rw = warp * 16 + (lane >> 2), cb = 2 * (lane & 3);
#pragma unroll
    for (int jn = 0; jn < T / 8; ++jn) {
      float* p = P + (jn * 8 + cb) * RPW + rw;
      p[0] = d[4 * jn]; p[RPW] = d[4 * jn + 1]; p[8] = d[4 * jn + 2]; p[RPW + 8] = d[4 * jn + 3];
    }
"""
_SRC = {
  "wn": _P
  + (
    (r"""__global__ void __launch_bounds__(192, 1) rt_wn(const unsigned char* __restrict__ Wimg, float* __restrict__ out,
    unsigned* __restrict__ cnt, float* __restrict__ ws, int M, int TGN, const __grid_constant__ TMap tmx) {
""" + _RT_BLOCK_SETUP + (r"""  if (warp == 4) {
    if (lane == 0) {
      const unsigned char* wsrc = Wimg + ((size_t)rt * 128 + kp * NQ) * 2 * AB;
      for (int j = 0; j < NQ; ++j) {
        const int s = j % S;

""" + _TMA_STAGE + r"""
      }
    }
  } else if (warp == 5) {} else {
    float d[T / 2], e2[T / 2];
#pragma unroll
    for (int i = 0; i < T / 2; ++i) { d[i] = 0.f; e2[i] = 0.f; }
""" + _WG_FENCE + r"""
    for (int j = 0; j < NQ; ++j) {
""" + _STAGE_WAIT + r"""
      for (int k = 0; k < 4; ++k) {
        if (j < HQ) {  // first 256 columns = rt_wp's even K part
          WG<T>::mma(d, da + 2 * k, db + 2 * k);
          WG<T>::mma(d, da + (AB >> 4) + 2 * k, db + 2 * k);
        } else {       // second 256 columns = its odd partner
          WG<T>::mma(e2, da + 2 * k, db + 2 * k);
          WG<T>::mma(e2, da + (AB >> 4) + 2 * k, db + 2 * k);
        }
      }
""" + _WG_COMMIT + r"""
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int i = 0; i < T / 2; ++i) d[i] += e2[i];  // the pair sum (FP32 addition commutes: = rt_wp's own + partner)
""" + _RT_PAIR_SUM_TO_SMEM + r"""  }
""") + _RT_MERGE_STORE + r"""}
""")
  ),
  "wp4": _P
  + (
    (r"""__global__ void __launch_bounds__(192, 1) rt_wp4(const unsigned char* __restrict__ Wimg, const __grid_constant__ TMap tmx,
    float* __restrict__ out, unsigned* __restrict__ cnt, float* __restrict__ ws, int M, int TGN) {
""" + _RT_BLOCK_SETUP + (r"""  if (warp == 4) {
    if (lane == 0) {
      const unsigned char* wsrc = Wimg + ((size_t)rt * 128 + kp * NQ) * 2 * AB;
      for (int j = 0; j < NQ; ++j) {
        const int s = j % S;
        if (j >= S) mbar_wait(smem_u32(&empty[s]), ((j / S) & 1) ^ 1);
""" + _TMA_STAGE + r"""
      }
    }
  } else if (warp == 5) {} else {
    float d[T / 2], e2[T / 2], f[T / 2], g[T / 2];
#pragma unroll
    for (int i = 0; i < T / 2; ++i) { d[i] = 0.f; e2[i] = 0.f; f[i] = 0.f; g[i] = 0.f; }
""" + _WG_FENCE + r"""
    for (int j = 0; j < NQ; ++j) {
""" + _STAGE_WAIT + r"""
      for (int k = 0; k < 4; ++k) {
        if (j < NQ / 4) {             // columns 0-255: rt_wn's d of its K part 2 kp
          WG<T>::mma(d, da + 2 * k, db + 2 * k);
          WG<T>::mma(d, da + (AB >> 4) + 2 * k, db + 2 * k);
        } else if (j < HQ) {          // 256-511: its e2
          WG<T>::mma(e2, da + 2 * k, db + 2 * k);
          WG<T>::mma(e2, da + (AB >> 4) + 2 * k, db + 2 * k);
        } else if (j < 3 * NQ / 4) {  // 512-767: rt_wn's d of K part 2 kp + 1
          WG<T>::mma(f, da + 2 * k, db + 2 * k);
          WG<T>::mma(f, da + (AB >> 4) + 2 * k, db + 2 * k);
        } else {                      // 768-1023: its e2
          WG<T>::mma(g, da + 2 * k, db + 2 * k);
          WG<T>::mma(g, da + (AB >> 4) + 2 * k, db + 2 * k);
        }
      }
""" + _WG_COMMIT + r"""
      if (j == HQ) {  // this step's wait_group 1 retired groups 0 .. HQ - 1: e2 is final, fold it into d
#pragma unroll
        for (int i = 0; i < T / 2; ++i) d[i] += e2[i];
      }
      if (j == 3 * NQ / 4) {  // groups 0 .. 3 NQ / 4 - 1 retired, so f is final: fold it into d
#pragma unroll
        for (int i = 0; i < T / 2; ++i) d[i] += f[i];
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int i = 0; i < T / 2; ++i) d[i] += g[i];  // ((d + e2) + f) + g
""" + _RT_PAIR_SUM_TO_SMEM + r"""  }
""") + _RT_MERGE_STORE + r"""}
""")
  ),
}

_LOG = logging.getLogger(__name__)
_N, _K = 256, 8192  # experts x hidden: the only router shape the kernels serve
_TOL = 1e-4  # build check: relative L2 vs an FP64 product (measured: under 1e-5)
_THREADS = 192

class _Route(NamedTuple):
  kernel: str  # template arguments: token rows per CTA, K parts, ring stages
  src: str
  rows: int  # token rows per group (the wgmma N)
  ctas: int  # CTAs per token group: 4 expert-row tiles x K parts
  smem: int  # dynamic shared memory, bytes
  x_last: bool  # token tensor map: last kernel argument (rt_wn) or second (rt_wp4)

# By token rows per group; a kernel serves T up to one wave, `rows * (SMs // ctas)` tokens; the last to T 512.
_ROUTES = (
  _Route("rt_wn<16, 16, 8>", "wn", 16, 64, 148480, True),
  _Route("rt_wp4<32, 8, 8>", "wp4", 32, 32, 164864, False),
  _Route("rt_wp4<64, 8, 8>", "wp4", 64, 32, 197632, False),
)
# device -> K-part partial slots, shared by all layers (router calls run one at a time on one stream)
_WS: dict = {}

_KERNELS = Kernels(
  "muse_spark_router_sm90",
  lambda name: (
    _SRC[next(r.src for r in _ROUTES if r.kernel == name)],
    {"compute_capability": "90a"},
  ),
)

@functools.lru_cache(maxsize=None)
def _max_t(dev):
  """The most tokens each route serves on this device (see _ROUTES)."""
  sms = torch.cuda.get_device_properties(dev).multi_processor_count
  one = [r.rows * (sms // r.ctas) for r in _ROUTES]
  return (*one[:-1], 2 * one[-1])

def _tmap(x, rows):
  """Token tiles of the BF16 [T, 8192] input: `rows` rows x 64 columns per box, 128B swizzle (wgmma B
    layout)."""
  m, k = x.shape
  # data type 9 = BFLOAT16, swizzle 3 = 128B, L2 promotion 2 = 128 B
  return tensor_map(x, 9, (k, m), (k * 2,), (64, rows), 3, 2)

def _hilo(w):
  hi = w.to(torch.bfloat16)
  return hi, (w - hi.float()).to(torch.bfloat16)

def _img(w):  # the kernels' weight image: BF16 hi + lo, swizzled
  r = torch.arange(64, device=w.device)
  idx = (torch.arange(8, device=w.device)[None, :] ^ r[:, None] & 7)[None, None, :, :, None].expand(4, 128, 64, 8, 8)
  hl = [torch.gather(h.view(4, 64, 128, 8, 8).permute(0, 2, 1, 3, 4), 3, idx) for h in _hilo(w)]
  return torch.stack(hl, 2).contiguous().view(torch.uint8)

def state(w):
  """Per-weight state for run(): weight image, a ticket counter per kernel, the shared partial
    slots; ptr: the hook serves only while the weight is this tensor."""
  if w.device not in _WS:
    _WS[w.device] = torch.empty(
      max(
        r.ctas * -(-t // r.rows) * r.rows * 64
        for r, t in zip(_ROUTES, _max_t(w.device))
      ),
      dtype=torch.float32,
      device=w.device,
    )
  st = {"ptr": w.data_ptr(), "img": _img(w), "ws": _WS[w.device]}
  return st | {r.kernel: torch.zeros(4096, dtype=torch.int32, device=w.device) for r in _ROUTES}

def fits(x) -> bool:
  """x is a batch run() serves. Only in graph capture: an eager call spends more host time on the launch
    (78 us against 54 us for the two torch.mm) than it saves on the GPU."""
  return (
    torch.cuda.is_current_stream_capturing()
    and x.dim() == 2
    and 0 < x.shape[0] <= _max_t(x.device)[-1]
    and x.shape[1] == _K
    and x.dtype == torch.bfloat16
    and x.is_contiguous()
    and x.data_ptr() % 16 == 0
  )

def run(x, st):
  """Router logits [T, 256] FP32 for BF16 x [T, 8192] (fits(x)) on the current stream;
    graph-capturable."""
  m = x.shape[0]
  r = next(r for r, t in zip(_ROUTES, _max_t(x.device)) if m <= t)
  out = torch.empty((m, _N), dtype=torch.float32, device=x.device)
  tgn = -(-m // r.rows)
  xmap, args = _tmap(x, r.rows), [out, st[r.kernel], st["ws"], m, tgn]
  args = [st["img"]] + args + [xmap] if r.x_last else [st["img"], xmap] + args
  _KERNELS.launch(r.kernel, (r.ctas * tgn, 1, 1), (_THREADS, 1, 1), args, r.smem)
  return out

@torch.no_grad()
def build(routers, all_ranks_agree):
  """Pack every router's weight, compile the kernels and check every router at every T against FP64. Returns one
    state per router, or None when a rank could not build them: all_ranks_agree(built) is the caller's vote over the TP
    group (each rank routes its own EP experts from its own logits, so all must compute them alike). The caller has
    checked the device is sm_90."""
  sts = []
  try:
    dev = routers[0].weight.device
    top = _max_t(dev)[-1]
    x = torch.randn((top, _K), generator=torch.Generator(device=dev).manual_seed(0), device=dev).to(torch.bfloat16)
    for router in routers:
      w = router.weight.data
      if (w.dtype != torch.float32 or tuple(w.shape) != (_N, _K) or not w.is_contiguous()):
        raise ValueError(f"router weight {tuple(w.shape)} {w.dtype}")
      st = state(w)
      want = x.double() @ w.double().t()
      err = torch.stack([(run(x[:t], st).double() - want[:t]).norm() / want[:t].norm() for t in range(1, top + 1)])
      worst = int(err.argmax())
      if not float(err[worst]) <= _TOL:
        raise RuntimeError(f"T {1 + worst}: rel L2 {float(err[worst]):.2e} > {_TOL:g}")
      sts.append(st)
  except Exception as exc:  # noqa: BLE001 - this rank votes no; every rank then keeps forward_split2
    sts = []
    _LOG.warning("muse_spark_router_sm90 is unusable on this rank: %r", exc)
  return sts if all_ranks_agree(bool(sts)) else None
