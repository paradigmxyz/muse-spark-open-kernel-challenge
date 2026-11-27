# Apache-2.0); BF16 operands and FP32 accumulation are retained.
from functools import lru_cache
import torch
import triton
import triton.language as tl
@lru_cache(None)
def _hopper(device_index):
 return torch.cuda.get_device_capability(device_index)[0] == 9
def _supported(x, weight):
 return (
  x.is_cuda
  and x.dtype == torch.bfloat16
  and x.ndim == 2
  and x.is_contiguous()
  and 0 < x.shape[0] <= 256
  and (
  weight is None
  or (
  weight.device == x.device
  and weight.dtype == torch.bfloat16
  and weight.is_contiguous()
  )
  )
  and _hopper(x.device.index)
  )
@triton.jit
def _norm_kernel(
 X,
 W,
 Y,
 D: tl.constexpr,
 EPS: tl.constexpr,
 HAS_WEIGHT: tl.constexpr,
 INPUT_SCALE: tl.constexpr,
 BLOCK: tl.constexpr,
 ):
 row = tl.program_id(0)
 c = tl.arange(0, BLOCK)
 x = tl.load(X + row * D + c, c < D, other=0).to(tl.float32)
 if HAS_WEIGHT:
  w = tl.load(W + c, c < D, other=0).to(tl.float32)
  if INPUT_SCALE:
   x = (x * w).to(tl.bfloat16).to(tl.float32)
 r = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
 y = x * r
 if HAS_WEIGHT and not INPUT_SCALE:
  y = y * w
 tl.store(Y + row * D + c, y, c < D)
def try_norm(x, weight, eps, input_scale=False):
 if not _supported(x, weight) or x.shape[1] not in (4096, 8192):
  return None
 if weight is not None and weight.shape != (x.shape[1],):
  return None
 y = torch.empty_like(x)
 _norm_kernel[(x.shape[0],)](
  x,
  weight,
  y,
  x.shape[1],
  eps,
  weight is not None,
  input_scale,
  x.shape[1],
  num_warps=4,
  enable_fp_fusion=False,
  )
 return y
@triton.jit
def _o_kernel(X, W, Y, M: tl.constexpr, BM: tl.constexpr):
 n = tl.program_id(0) * 64 + tl.arange(0, 64)
 m = tl.program_id(1) * BM + tl.arange(0, BM)
 k = tl.arange(0, 128)
 acc = tl.zeros((64, BM), tl.float32)
 for off in range(0, 1024, 128):
  w = tl.load(W + n[:, None] * 1024 + (k + off)[None, :])
  x = tl.load(X + m[None, :] * 1024 + (k + off)[:, None], m[None, :] < M, other=0)
  acc = tl.dot(w, x, acc)
 tl.store(Y + m[None, :] * 8192 + n[:, None], acc, m[None, :] < M)
def try_projection(x, weight, bias=None, out=None):
 if (
  weight is None
  or bias is not None
  or not _supported(x, weight)
  or weight.shape != (8192, 1024)
  or x.shape[1] != 1024
  or x.shape[0] > 32
  ):
  return None
 m = x.shape[0]
 if out is not None and (out.shape != (m, 8192) or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous()):
  raise ValueError("K2 output must match the contiguous projection output")
 y = x.new_empty((m, 8192)) if out is None else out
 bm = 16 if m <= 16 else 32
 _o_kernel[(128, triton.cdiv(m, bm))](
  x,
  weight,
  y,
  m,
  bm,
  num_warps=4,
  num_stages=3,
  )
 return y
