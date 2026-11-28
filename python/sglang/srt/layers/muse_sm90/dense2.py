"""Small-M SM90 GEMM: TMA/WGMMA with weight rows as M; clusters sum FP32 split-K partials via DSMEM."""
import ctypes as C

import torch

from sglang.kernels.jit.utils.nvrtc import TMap, compile_module, launch, ptr
from sglang.srt.layers.muse_sm90.common import stock_path

_SRC = r"""
#define ST (8192 + NT * 128)  // stage: 64 weight rows, NT token rows (64 K columns)
#define LOAD(i, x)                       \
  tma3d(                                 \
      base + (i) % NS * ST + (x) * 8192, \
      (x) ? &xm : &wm,                   \
      (k0 + (i)) * 64,                   \
      (x) ? 0 : tile * 64,               \
      0,                                 \
      bar + (i) % NS * 8,                \
      pol)
extern "C" __global__ void __launch_bounds__(128, 1)
    dense2(const __grid_constant__ TMap wm, const __grid_constant__ TMap xm, unsigned short* y, int T, int N, int K) {
  extern __shared__ unsigned char sm[];
  u32 S, rk, tid = threadIdx.x;
  u64 pol;
  asm volatile(
      "mov.u32 %0, %%cluster_nctarank;\nmov.u32 %1, %%cluster_ctarank;\ncreatepolicy.fractional.L2::evict_first.b64 "
      "%2, 1.0;"
      : "=r"(S), "=r"(rk), "=l"(pol));
  const u32 s0 = smem_u32(sm), base = (s0 + 1023) & ~1023u, bar = base + RING, rbar = bar + 8 * NS;
  const int tile = blockIdx.x / S, k0 = rk * K / 64 / S, nk = (rk + 1) * K / 64 / S - k0, per = (T + S - 1) / S,
            t0 = rk * per;
  const int nt = T - t0 < per ? (T > t0 ? T - t0 : 0) : per;  // tokens this rank sums
  if (tid == 0) {
    for (int s = 0; s <= NS; s++)
      mbar_init(bar + 8 * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\ngriddepcontrol.launch_dependents;" ::: "memory");
#if PF
    for (int i = 0; i < nk && i < NS; i++)
      mbar_expect(bar + 8 * i, ST), LOAD(i, 0);
#endif
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = 0; i < nk && i < NS; i++) {
#if !PF
      mbar_expect(bar + 8 * i, ST), LOAD(i, 0);
#endif
      LOAD(i, 1);
    }
    if (nt) mbar_expect(rbar, (S - 1) * nt * 272);
  }
  __syncthreads();
  float acc[NT / 2];
  for (int i = 0; i < nk; i++) {
    const u32 s = base + i % NS * ST;
    mbar_wait(bar + i % NS * 8, i / NS & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; k++)
      MMA<NT / 8>::mma(acc, desc_sw128(s) + 2 * k, desc_sw128(s + 8192) + 2 * k, i | k);
    asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\nbar.sync 1, 128;" ::: "memory");
    if (tid == 0 && i && i + NS - 1 < nk)  // chunk i - 1 is consumed: refill its stage
      mbar_expect(bar + (i - 1) % NS * 8, ST), LOAD(i + NS - 1, 0), LOAD(i + NS - 1, 1);
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\nbar.sync 1, 128;" ::: "memory");
  float* part = (float*)(sm + (base - s0));  // partial rows [token][68] in the idle ring
#pragma unroll
  for (int j = 0, l = tid & 31; j < NT / 2; j++)
    part[(j / 4 * 8 + l % 4 * 2 + j % 2) * 68 + tid / 32 * 16 + l / 4 + j / 2 % 2 * 8] = acc[j];
  asm volatile(
      "fence.proxy.async.shared::cta;\nbarrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.aligned;" ::
          : "memory");
  for (int j = 1, d, n; tid == 0 && j < S; j++)     // send each rank its tokens' rows, into its slot for this rank
    if (d = (rk + j) % S,                           // the peer rank
        n = T - d * per < per ? T - d * per : per,  // its tokens (the last rank may have fewer)
        n > 0)
      asm volatile(
          "{.reg .b32 a, b; mapa.shared::cluster.u32 a, %0, %4; mapa.shared::cluster.u32 b, %3, %4;\n"
          "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [a], [%1], %2, [b];}" ::"r"(
              base + (NT + rk * per) * 272),
          "r"(base + d * per * 272),
          "r"(n * 272),
          "r"(rbar),
          "r"(d)
          : "memory");
  if (nt) mbar_wait(rbar, 0);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\ngriddepcontrol.wait;" ::: "memory");
  for (int e = tid; e < nt * 16; e += 128) {
    const int t = e / 16, g = e % 16 * 4;
    float a[4] = {};
    for (u32 s = 0; s < S; s++)
      for (int q = 0; q < 4; q++)
        a[q] += part[(s == rk ? t0 + t : NT + s * per + t) * 68 + g + q];
    *(u64*)(y + (u64)(t0 + t) * N + tile * 64 + g) = (u64)bf2pk(a[3], a[2]) << 32 | bf2pk(a[1], a[0]);
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // peers may still read this CTA's rows
}
"""
_FN, _WM, _PLAN = {}, {}, {}


def _kernel(nt):  # moe_cuda.cu's TMA / mbarrier / descriptor helpers and wgmma
    if nt not in _FN:
        from sglang.srt.layers.muse_sm90.experts_decode import _CU_SRC as _BF_SRC, _cu_mma_struct

        ns = min(16, 230000 // (8192 + nt * 128))
        ring = max(ns * (8192 + nt * 128), (2 * nt + 15) * 272)  # then: partial rows, received rows
        pf = int(not stock_path("prefetch"))
        src = f"#define NT {nt}\n#define NS {ns}\n#define RING {ring}\n#define NMAXR 8\n#define PF {pf}\n" + _BF_SRC[: _BF_SRC.index("__MMA_STRUCTS__")]
        _FN[nt] = compile_module(src + _cu_mma_struct(nt // 8, 1) + _SRC, "dense2.cu").function("dense2", smem=ring + 1040 + 8 * ns)
        _FN[nt].smem = ring + 1040 + 8 * ns
    return _FN[nt]


def plan(n, k, t):
    """(NT,S) for <=128 tokens and >=64 K columns/padded token; >=16 chunks/CTA within 7/8 SMs, else None."""
    if (n, k, t) not in _PLAN:
        nt, sms = (
            # NT: t padded to 8 (t <= 8), to a multiple of 16 (t <= 64), else to a multiple of 32
            8 if t <= 8 else -(-t // 16) * 16 if t <= 64 else -(-t // 32) * 32,
            torch.cuda.get_device_properties(0).multi_processor_count,
        )
        s = next((s for s in (8, 6, 4, 3, 2) if k >= 1024 * s and n // 64 * s <= sms * 7 // 8), 1)
        _PLAN[n, k, t] = (nt, s) if s > 1 and nt <= 128 and k >= 64 * nt else None
    return _PLAN[n, k, t]


def _map(t, rows):  # (K, rows, 1) boxes of 64 columns
    return TMap(t, (64, rows, 1), dims=(t.shape[1], t.shape[0], 1), strides=(t.shape[1] * 2, t.numel() * 2))


def dense2(x, w, out=None):
    """x [T, K] @ w[N, K].T as BF16, or None."""
    if not (x.dim() == w.dim() == 2 and x.dtype == w.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous()):
        return None
    (t, k), n = x.shape, w.shape[0]
    if not 0 < t <= 128 or w.shape[1] != k or k % 64 or n % 64 or not plan(n, k, t):
        return None
    nt, s = _PLAN[n, k, t]
    if nt not in _FN:
        if torch.cuda.is_current_stream_capturing():
            return None  # the kernel is built at the first call outside a capture
        _kernel(nt)
    y = torch.empty((t, n), dtype=torch.bfloat16, device=x.device) if out is None else out
    wm = _WM[w.data_ptr(), n, k] = _WM.get((w.data_ptr(), n, k)) or _map(w, 64)
    launch(_FN[nt], (s * n // 64,), (128,), _FN[nt].smem, [wm, _map(x, nt), ptr(y), C.c_int(t), C.c_int(n), C.c_int(k)], pdl=True, cluster=(s,))
    return y
