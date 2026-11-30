from typing import Optional
import torch
import triton
import triton.language as tl
@triton.jit
def _post_expert_rows_kernel(
 x_ptr,
 xb_ptr,
 row_ptr,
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
 ROUND_PRODUCT: tl.constexpr,
 BLOCK_H: tl.constexpr,
 split,
 HAS_B: tl.constexpr,
 ):
 tok = tl.program_id(0)
 offs = tl.arange(0, BLOCK_H)
 mask = offs < H
 if HAS_WEIGHT:
  w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
 acc = tl.zeros([BLOCK_H], dtype=tl.float32)
 for k in tl.static_range(TOPK):
  live = tl.load(ids_ptr + tok * TOPK + k) >= 0
  if live:
   row = tl.load(row_ptr + tok * TOPK + k).to(tl.int64)
   if HAS_B:
    in_b = row >= split
    xa = tl.load(x_ptr + row * H + offs, mask=mask & (row < split), other=0.0)
    xb = tl.load(xb_ptr + (row - split) * H + offs, mask=mask & in_b, other=0.0)
    x = tl.where(in_b, xb, xa).to(tl.float32)
   else:
    base = row * H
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
def finalize_expert_rows(
 expert_rows: torch.Tensor,
 route_rows: torch.Tensor,
 slot_expert_ids: torch.Tensor,
 topk_scores: torch.Tensor,
 norm_weight: Optional[torch.Tensor] = None,
 eps: float = 1e-8,
 weight_first: bool = True,
 apply_norm: bool = True,
 round_product: bool = False,
 expert_rows_b: Optional[torch.Tensor] = None,
 ) -> torch.Tensor:
 if expert_rows.ndim != 2 or expert_rows.shape[1] != 4096:
  raise ValueError("D2U expert rows require shape [capacity,4096]")
 if expert_rows.dtype != torch.bfloat16 or not expert_rows.is_cuda:
  raise ValueError("D2U expert rows require CUDA BF16")
 if route_rows.ndim != 2 or route_rows.shape[1] != 8:
  raise ValueError("D2U route rows require shape [tokens,8]")
 if slot_expert_ids.shape != route_rows.shape or topk_scores.shape != route_rows.shape:
  raise ValueError("D2U route IDs and scores must match route row shape")
 if route_rows.dtype != torch.int32 or slot_expert_ids.dtype != torch.int32:
  raise ValueError("D2U route rows and IDs require int32")
 for tensor in (route_rows, slot_expert_ids, topk_scores, norm_weight):
  if tensor is not None and tensor.device != expert_rows.device:
   raise ValueError("D2U finalizer tensors must use the same device")
 if norm_weight is not None and norm_weight.shape != (4096,):
  raise ValueError("D2U norm weight requires shape [4096]")
 x = expert_rows.contiguous()
 tokens, topk = route_rows.shape
 hidden = x.shape[1]
 from sglang.srt.runtime_context import get_forward
 out = None if torch.compiler.is_compiling() else get_forward().moe_output_buffer
 if out is None: out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
 if tokens == 0:
  return out
 split = 0
 xb = x
 if expert_rows_b is not None:
  if (
   expert_rows_b.ndim != 2
   or expert_rows_b.dtype != x.dtype
   or expert_rows_b.shape[1] != hidden
   or expert_rows_b.device != x.device
   ):
   raise ValueError("D2U shadow rows must match the primary row buffer")
  split = x.shape[0]
  xb = expert_rows_b.contiguous()
 _post_expert_rows_kernel[(tokens,)](
  x,
  xb,
  route_rows.contiguous(),
  norm_weight.contiguous() if norm_weight is not None else x,
  topk_scores.contiguous(),
  out,
  slot_expert_ids.contiguous(),
  TOPK=topk,
  H=hidden,
  eps=eps,
  APPLY_NORM=apply_norm,
  HAS_WEIGHT=norm_weight is not None,
  WEIGHT_FIRST=weight_first,
  ROUND_PRODUCT=round_product,
  BLOCK_H=4096,
  split=split,
  HAS_B=expert_rows_b is not None,
  num_warps=8,
  num_stages=2,
  )
 return out
