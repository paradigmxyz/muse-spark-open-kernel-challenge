"""Muse Spark prefill: QK norm, RoPE and FP8 K/V store in one kernel, the operations of
``FusedQKNorm`` and the FP8 casts in FP32; the sum of squares is fused and ordered
differently, divided by 64 with IEEE rounding, and rsqrtf does not flush to zero. Unlike
FusedQKNorm it returns no k: K/V go to the pool only, for a backend that reads them there."""

import ctypes
import functools

import torch

from sglang.kernels.jit.utils.nvrtc import NvrtcModule

_SRC = r"""
typedef unsigned short u16;
typedef unsigned long long u64;
struct P {
  const uint4* qkv; u64* q; unsigned char *k_cache, *v_cache;
  const long long *loc, *pos; const float* cos_sin;
  long long stride16, tokens; int nq, nkv; float eps;
};
__device__ float up(u16 h) { return __uint_as_float((unsigned)h << 16); }
__device__ u16 bf16(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
// A (token, head) row of 64 on 8 threads; a token's heads are q, then k, then v.
extern "C" __global__ void qk_norm_rope_store(const P p) {
  const int heads = p.nq + 2 * p.nkv, part = threadIdx.x & 7;
  const long long row = (blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 3, t = row / heads;
  const int h = row % heads;
  if (t >= p.tokens) return;
  uint4 raw = p.qkv[t * p.stride16 + h * 8 + part];
  u16* y = (u16*)&raw;
  if (h < p.nq + p.nkv) {  // v is stored as it is
    float x[8], s = 0.f;
    for (int i = 0; i < 8; ++i) {
      x[i] = up(y[i]);
      s = fmaf(x[i], x[i], s);
    }
    for (int o = 4; o; o >>= 1) s += __shfl_xor_sync(0xffu << (threadIdx.x & 24), s, o);
    const float r = rsqrtf(s / 64.f + p.eps);
    for (int i = 0; i < 8; ++i) x[i] = __fmul_rn(x[i], r);
    if (p.pos) {  // rotates the bf16-rounded pair
      const float* cs = p.cos_sin + p.pos[t] * 64 + part * 4;
      for (int j = 0; j < 4; ++j) {
        const float e = up(bf16(x[2 * j])), o = up(bf16(x[2 * j + 1]));
        x[2 * j] = __fmaf_rn(e, cs[j], -__fmul_rn(o, cs[32 + j]));
        x[2 * j + 1] = __fmaf_rn(o, cs[j], __fmul_rn(e, cs[32 + j]));
      }
    }
    for (int i = 0; i < 8; ++i) y[i] = bf16(x[i]);
  }
  u64 fp8 = 0;
  for (int j = 0; j < 4; ++j) {
    u16 v;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(v) : "f"(up(y[2 * j + 1])), "f"(up(y[2 * j])));
    fp8 |= (u64)v << (16 * j);
  }
  const long long kv = h - p.nq, slot = p.loc[t];
  if (kv < 0)
    p.q[(t * p.nq + h) * 8 + part] = fp8;
  else if (slot != 0)  // slot 0 takes CUDA-graph padding
    ((u64*)((kv < p.nkv ? p.k_cache : p.v_cache) + (slot * p.nkv + kv % p.nkv) * 64))[part] = fp8;
}
"""


class _Params(ctypes.Structure):  # _SRC's P
    _fields_ = [
        (n, ctypes.c_void_p) for n in ("qkv", "q", "k", "v", "loc", "pos", "cs")
    ]
    _fields_ += [("stride16", ctypes.c_int64), ("tokens", ctypes.c_int64)]
    _fields_ += [("nq", ctypes.c_int), ("nkv", ctypes.c_int), ("eps", ctypes.c_float)]


@functools.cache
def _kernels() -> NvrtcModule:
    return NvrtcModule([(_SRC, [], {"qk_norm_rope_store": 0})])


def qk_norm_rope_store_fp8(
    qkv, kv_store, positions, cos_sin_cache, *, eps, num_q_heads, num_kv_heads
) -> torch.Tensor:
    """FP8 q; FP8 k and v go to the rows of ``kv_store`` (k pool, v pool, int64 row per
    token) but row 0. ``qkv``: bf16 heads of 64 from column 0; rope if ``positions``."""
    k_cache, v_cache, loc = kv_store
    tensors = (k_cache, v_cache, loc, positions, cos_sin_cache)
    assert (
        all(t is None or t.is_contiguous() for t in tensors) and qkv.stride(0) % 8 == 0
    )
    assert qkv.dtype == torch.bfloat16
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    # Heads of 64: pool rows of num_kv_heads heads; rope rows of 32 cos, then 32 sin.
    assert k_cache.shape[1] == v_cache.shape[1] == num_kv_heads * 64
    assert cos_sin_cache is None or (
        cos_sin_cache.dtype == torch.float32 and cos_sin_cache.shape[-1] == 64
    )
    assert loc.dtype == torch.int64 and (
        positions is None or positions.dtype == loc.dtype
    )
    q = qkv.new_empty((qkv.shape[0], num_q_heads * 64), dtype=torch.float8_e4m3fn)
    ptrs = [None if t is None else t.data_ptr() for t in (qkv, q, *tensors)]
    sizes = (qkv.stride(0) // 8, qkv.shape[0], num_q_heads, num_kv_heads, eps)
    threads = qkv.shape[0] * (num_q_heads + 2 * num_kv_heads) * 8
    _kernels().launch(
        "qk_norm_rope_store", -(-threads // 256), 256, 0, _Params(*ptrs, *sizes)
    )
    return q
