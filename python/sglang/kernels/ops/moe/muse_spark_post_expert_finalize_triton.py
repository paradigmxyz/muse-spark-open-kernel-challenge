import ctypes
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils.nvrtc import compile_module, launch, nvrtc_supported, ptr
from sglang.srt.layers.muse_sm90.common import stock_path

_MIN_TOKENS_FOR_FUSED = 32
# pe_bs3_k once built; False where it cannot run (no SM90 NVRTC, or the stock path is requested).
_FN = None
# Below _MIN_TOKENS_FOR_FUSED, the BF16 top-8 / hidden-4096 case in one launch: per-slot RMS norm, inactive-slot
# masking and the weighted sum, in the FP32 summation and multiply order of the unfused PyTorch chain it replaces
# (whose reduction tree differs for a single token, hence T == 1).
_BS3_CU = """
// One CTA per token; warp k (threadIdx.y) owns top-k slot k, a lane 4 BF16 values (one uint2) per step.
enum { kTopK = 8, kHidden = 4096, kVecs = kHidden / 4 /* uint2 per row */, kThreads = 32 * kTopK };

// Rounds to BF16 and packs, lo in the low half.
__device__ __forceinline__ unsigned pack_bf16x2(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// 4 BF16 -> FP32 (a BF16 is the high half of an FP32).
__device__ __forceinline__ void unpack_bf16x4(uint2 u, float (&f)[4]) {
  f[0] = __uint_as_float(u.x << 16);
  f[1] = __uint_as_float(u.x & 0xffff0000u);
  f[2] = __uint_as_float(u.y << 16);
  f[3] = __uint_as_float(u.y & 0xffff0000u);
}

__device__ __forceinline__ float sum4(const float (&v)[4]) {
  return __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[1]), v[2]), v[3]);
}

// flags bits: 0 norm, 1 norm weight given, 2 weight before the norm, 3 ids given.
extern "C" __global__ void __launch_bounds__(kThreads) pe_bs3_k(
    const uint2* x, const uint2* weight, const float* scores, uint2* out, const int* ids, float eps, int T, int flags) {
  __shared__ float rstd[kTopK], score[kTopK];
  __shared__ int live[kTopK];
  const int t = blockIdx.x, lane = threadIdx.x, k = threadIdx.y;
  const int norm = flags & 1;
  const int has_w = (flags >> 1) & 1;
  const int w_first = (flags >> 2) & 1;
  const int has_ids = (flags >> 3) & 1;
  const int slot_live = (!has_ids) || (ids[t * kTopK + k] >= 0);
  if (!lane) {
    live[k] = slot_live;
    score[k] = scores[t * kTopK + k];
  }
  if (norm) {
    // The slot's sum of squares: 4 partials per lane, then a warp tree.
    float val = 0.f;
    if (slot_live) {
      const uint2* row = x + (t * kTopK + k) * kVecs;
      float v[4] = {}, u[4] = {};
      for (int s = 0; s < 32; ++s) {  // 32 steps x 32 lanes = kVecs
        const int c = lane + 32 * s;
        // T == 1: odd steps go to u (the unfused chain's reduction tree).
        const int b = (T == 1) & s;
        float f[4], w[4];
        unpack_bf16x4(row[c], f);
        if (has_w && w_first) {
          unpack_bf16x4(weight[c], w);
          for (int i = 0; i < 4; ++i)
            f[i] = __fmul_rn(f[i], w[i]);
        }
        for (int i = 0; i < 4; ++i) {
          const float q = __fmul_rn(f[i], f[i]);
          if (b)
            u[i] = __fadd_rn(u[i], q);
          else
            v[i] = __fadd_rn(v[i], q);
        }
      }
      val = sum4(v);
      if (T == 1) val = __fadd_rn(val, sum4(u));
      for (int o = 16; o > 0; o >>= 1)
        val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, o));
    }
    if (!lane) rstd[k] = rsqrtf(__fadd_rn(__fmul_rn(val, 1.f / kHidden), eps));
  }
  __syncthreads();
  // Weighted sum: thread tid writes uint2 tid + kThreads * m of the row; slot j adds into a[j % 4].
  for (int m = 0, tid = k * 32 + lane; m < kVecs / kThreads; ++m) {
    const int c = tid + kThreads * m;
    float w[4] = {1.f, 1.f, 1.f, 1.f}, a[4][4] = {}, s[4];
    if (norm && has_w) unpack_bf16x4(weight[c], w);
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      if (live[j]) {
        float f[4], r = rstd[j], sc = score[j];
        unpack_bf16x4(x[(t * kTopK + j) * kVecs + c], f);
        if (norm) {
          for (int i = 0; i < 4; ++i) {
            f[i] = (has_w && w_first) ? __fmul_rn(__fmul_rn(f[i], w[i]), r)
                   : has_w            ? __fmul_rn(__fmul_rn(f[i], r), w[i])
                                      : __fmul_rn(f[i], r);
          }
        }
        for (int i = 0; i < 4; ++i)
          a[j & 3][i] = __fadd_rn(a[j & 3][i], __fmul_rn(f[i], sc));
      }
    }
    for (int i = 0; i < 4; ++i)
      s[i] = __fadd_rn(__fadd_rn(__fadd_rn(a[0][i], a[1][i]), a[2][i]), a[3][i]);
    out[t * kVecs + c] = make_uint2(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]));
  }
}
"""


def _bs3_fn():
    """pe_bs3_k, built at the first call, or False where it cannot run. Never call it inside a graph capture."""
    global _FN
    if _FN is None:
        usable = not stock_path("finalize") and nvrtc_supported()
        _FN = usable and compile_module(_BS3_CU, "pe_bs3.cu").function("pe_bs3_k")
    return _FN


@triton.jit
def _post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    ROUND_PRODUCT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for k in tl.static_range(TOPK):
        base = (tok * TOPK + k) * H
        live = True
        if HAS_IDS:
            live = tl.load(ids_ptr + tok * TOPK + k) >= 0
        if live:
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)

            if APPLY_NORM:
                if HAS_WEIGHT and WEIGHT_FIRST:
                    y = x * w
                    var = tl.sum(y * y, axis=0) / H
                    y = y * tl.rsqrt(var + eps)
                elif HAS_WEIGHT:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps) * w
                else:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps)
            else:
                y = x

            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            product = y * s
            if ROUND_PRODUCT:
                product = product.to(x_ptr.dtype.element_ty).to(tl.float32)
            acc += product

    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def fused_post_expert_norm_weighted_sum(
    expert_output: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    weight_first: bool = True,
    apply_norm: bool = True,
    slot_expert_ids: Optional[torch.Tensor] = None,
    round_product: bool = False,
    unfused_ids: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor.
    unfused_ids keeps the unfused path below _MIN_TOKENS_FOR_FUSED with inactive
    slots (slot_expert_ids < 0) zeroed: the result of a caller whose stock path
    zeroes those slots and passes no ids.
    """
    x = expert_output.contiguous()
    tokens, topk, hidden = x.shape
    if out is None or out.shape != (tokens, hidden) or out.dtype != x.dtype:  # out: e.g. the all-reduce's input
        out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    if tokens == 0:
        return out
    if (
        _FN is None
        and x.is_cuda
        and (topk, hidden, x.dtype) == (8, 4096, torch.bfloat16)
        and not torch.cuda.is_current_stream_capturing()
    ):
        _bs3_fn()
    if tokens < _MIN_TOKENS_FOR_FUSED and (slot_expert_ids is None or unfused_ids) and not round_product:
        w = norm_weight.contiguous() if (apply_norm and norm_weight is not None) else None
        # A kernel not built yet (the first call is inside a graph capture) leaves the unfused path below.
        if _FN and (topk, hidden, x.dtype, x.is_cuda) == (8, 4096, torch.bfloat16, True) and (w is None or w.dtype == torch.bfloat16):
            s, ids = (
                topk_scores.float().contiguous(),
                slot_expert_ids.to(torch.int32).contiguous() if slot_expert_ids is not None else None,
            )
            # pe_bs3_k's flag bits: 0 norm, 1 norm weight, 2 weight before the norm, 3 ids
            flg = bool(apply_norm) | ((w is not None) << 1) | (bool(weight_first) << 2) | ((ids is not None) << 3)
            launch(
                _FN, (tokens,), (32, 8), 0,  # 8 warps: one per top-k slot
                [ptr(x), ptr(x if w is None else w), ptr(s), ptr(out), ptr(x if ids is None else ids),
                 ctypes.c_float(eps), ctypes.c_int(tokens), ctypes.c_int(flg)],
            )
            return out
        y = x
        scores = topk_scores.float()
        if slot_expert_ids is not None:
            # An inactive slot contributes nothing, whatever its output and score hold.
            live = slot_expert_ids.reshape(tokens, topk) >= 0
            y = torch.where(
                live.unsqueeze(-1),
                y,
                torch.zeros((), dtype=y.dtype, device=y.device),
            )
            scores = scores.masked_fill(~live, 0.0)
        if apply_norm:
            f = y.float()
            if norm_weight is not None and weight_first:
                f = f * norm_weight.float()
                f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
            elif norm_weight is not None:
                f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
                f = f * norm_weight.float()
            else:
                f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
            y = f
        else:
            y = y.float()
        y = y * scores.unsqueeze(-1)
        return y.sum(dim=1).to(x.dtype)

    block_h = triton.next_power_of_2(hidden)
    _post_expert_norm_weighted_sum_kernel[(tokens,)](
        x,
        norm_weight.contiguous() if norm_weight is not None else x,
        topk_scores.contiguous(),
        out,
        slot_expert_ids.contiguous() if slot_expert_ids is not None else x,
        TOPK=topk,
        H=hidden,
        eps=eps,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=slot_expert_ids is not None,
        ROUND_PRODUCT=round_product,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )
    return out


__all__ = ["fused_post_expert_norm_weighted_sum"]
