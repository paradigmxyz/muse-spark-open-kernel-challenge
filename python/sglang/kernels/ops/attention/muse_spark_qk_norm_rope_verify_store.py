from __future__ import annotations
from typing import TYPE_CHECKING,Optional
import torch
import triton
import triton.language as tl
from sglang.kernels.jit.utils import cache_once,is_arch_support_pdl,load_jit,make_cpp_args
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm,_triton_config
if TYPE_CHECKING:
  from tvm_ffi.module import Module
_FLAVOUR_PROBE_BITS=(0x43EB0000 ,0x461C4000 ,0x7F800000 ,-0x00800000 ,0x7FC00000 ,-0x00400000 )
_FP8_CAST_FLAVOUR: dict = {}
def _detect_fp8_cast_flavour_verify(device: torch.device) -> Optional[tuple[bool, bool]]:
  bits=torch.tensor(_FLAVOUR_PROBE_BITS,dtype=torch.int32)
  out = bits.to(device).view(torch.float32).to(torch.float8_e4m3fn)
  probe=tuple(out.view(torch.uint8).tolist())
  if probe[:5 ]==(0x7E ,0x7E ,0x7E ,0xFE ,0x7F ):
    saturates=True
  elif probe[:5 ]==(0x7F ,0x7F ,0x7F ,0xFF ,0x7F ):
    saturates=False
  else:
    return None
  if probe[5 ]not in(0x7F ,0xFF ):
    return None
  return saturates,probe[5 ]==0xFF
def fp8_cast_flavour_verify(device: torch.device) -> Optional[tuple[bool, bool]]:
  key=(device.type,device.index)
  if key not in _FP8_CAST_FLAVOUR:
    if torch.cuda.is_current_stream_capturing():
      return None
    _FP8_CAST_FLAVOUR[key] = _detect_fp8_cast_flavour_verify(device)
  return _FP8_CAST_FLAVOUR[key]
@triton.jit
def _fp8e4m3fn_bits_verify(x, SATURATE: tl.constexpr, NAN_KEEPS_SIGN: tl.constexpr):
    f_bits = x.to(tl.uint32, bitcast=True)
    sign = (f_bits >> 31) << 7
    f_bits = f_bits & 0x7FFFFFFF
    overflow = f_bits >= (1087 << 20)
    is_nan = f_bits > 0x7F800000
    denorm_mask = tl.full(f_bits.shape, 141 << 23, tl.uint32)
    denorm_sum = f_bits.to(tl.float32, bitcast=True) + denorm_mask.to(
        tl.float32, bitcast=True
    )
    denorm = (denorm_sum.to(tl.uint32, bitcast=True) - denorm_mask) & 0xFF
    mant_odd = (f_bits >> 20) & 1
    normal = ((f_bits - (120 << 23) + 0x7FFFF + mant_odd) >> 20) & 0xFF
    if SATURATE:
        normal = tl.where(normal == 0x7F, 0x7E, normal)
        big = tl.where(is_nan, 0x7F, 0x7E)
    else:
        big = tl.full(f_bits.shape, 0x7F, tl.uint32)
    result = tl.where(f_bits < (121 << 23), denorm, normal)
    result = tl.where(overflow, big, result) | sign
    if not NAN_KEEPS_SIGN:
        result = tl.where(is_nan, 0x7F, result)
    return result.to(tl.uint8)
@triton.jit
def _qk_norm_rope_verify_store_kernel(
    QKV,
    Q_OUT,
    K_OUT,
    POS,
    COS_SIN,
    K_CACHE,
    V_CACHE,
    CACHE_LOC,
    eps,
    stride_qkv,
    n_rows,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SATURATE: tl.constexpr,
    NAN_KEEPS_SIGN: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BD)
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]

    HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    token = rows // HEADS
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS

    src = token * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    x = raw.to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]

    if HAS_ROPE:
        x = x.to(QKV.dtype.element_ty).to(tl.float32)
        partner_cols = cols ^ 1
        xp = tl.load(
            QKV + src[:, None] + partner_cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cs_mask = row_mask[:, None] & (cols < D)[None, :]
        cos = tl.load(
            COS_SIN + pos[:, None] * D + freq[None, :], mask=cs_mask, other=1.0
        )
        sin = tl.load(
            COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=cs_mask, other=0.0
        )
        is_even = (cols % 2 == 0)[None, :]
        x = tl.where(is_even, x * cos - xp * sin, xp * sin + x * cos)

    x = x.to(QKV.dtype.element_ty)
    x8 = _fp8e4m3fn_bits_verify(
        tl.where(is_v[:, None], raw.to(tl.float32), x.to(tl.float32)),
        SATURATE,
        NAN_KEEPS_SIGN,
    )

    loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
    kv_mask = mask & (loc != 0)[:, None]
    kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
    kv_dst = loc * (NUM_KV_HEADS * D) + kv_head * D
    tl.store(K_CACHE + kv_dst[:, None] + cols[None, :], x8, mask=kv_mask & is_k[:, None])
    tl.store(V_CACHE + kv_dst[:, None] + cols[None, :], x8, mask=kv_mask & is_v[:, None])

    q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
    k_dst = tl.where(is_k, (token * NUM_KV_HEADS + head - NUM_Q_HEADS) * D, 0)
    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], x8, mask=mask & is_q[:, None])
    tl.store(K_OUT + k_dst[:, None] + cols[None, :], x, mask=mask & is_k[:, None])
_SPREAD_HEAD_DIM=64
@cache_once
def _spread_store_module_verify(has_rope:bool,saturate:bool,nan_keeps_sign:bool,use_pdl:bool)->Module:
  args=make_cpp_args(has_rope,saturate,nan_keeps_sign,use_pdl)
  return load_jit(
      "muse_spark_qk_norm_rope_store_verify",*args,cuda_files=[ "muse_spark/qk_norm_rope_store_verify.cuh"],
      cuda_wrappers=[("run", f"qk_norm_rope_store_verify<{args}>")],
  )
def qk_norm_rope_verify_store(
    op:FusedQKNorm,qkv:torch.Tensor,positions:Optional[torch.Tensor],cos_sin_cache:Optional[torch.Tensor],
    kv_store:tuple[torch.Tensor,torch.Tensor,torch.Tensor],
)->tuple[torch.Tensor,torch.Tensor]:
  flavour = fp8_cast_flavour_verify(qkv.device)
  tokens=qkv.shape[0 ]
  d=op._head_dim
  k_cache,v_cache,cache_loc=kv_store
  q_out = qkv.new_empty(tokens, op._num_q_heads * d, dtype=torch.float8_e4m3fn)
  k_out=qkv.new_empty(tokens,op._num_kv_heads*d,dtype=qkv.dtype)
  n_rows=tokens*(op._num_q_heads+2 *op._num_kv_heads)
  block_m,num_warps=_triton_config(tokens*(op._num_q_heads+op._num_kv_heads))
  has_rope=positions is not None
  if has_rope:
    assert cos_sin_cache.is_contiguous()and positions.is_contiguous()
  assert k_cache.is_contiguous()and v_cache.is_contiguous()
  cache_loc=cache_loc.contiguous()
  if(
      d==_SPREAD_HEAD_DIM
      and block_m==num_warps
      and qkv.stride(1 )==1
      and qkv.stride(0 )%2 ==0
      and qkv.data_ptr()%4 ==0
      and cache_loc.dtype==torch.int64
      and(positions is None or positions.dtype==torch.int64)
  ):
    _spread_store_module_verify(has_rope,flavour[0 ],flavour[1 ],is_arch_support_pdl()).run(
        qkv,
        q_out.view(torch.uint8),
        k_out,
        positions if has_rope else cache_loc,
        cos_sin_cache if has_rope else qkv,
        k_cache,
        v_cache,
        cache_loc,
        op._eps,
        op._num_q_heads,
        op._num_kv_heads,
        torch.cuda.get_device_properties(qkv.device).multi_processor_count,
    )
    return q_out,k_out
  pdl={ "USE_PDL":True, "launch_pdl":True}if is_arch_support_pdl()else{}
  _qk_norm_rope_verify_store_kernel[(triton.cdiv(n_rows,block_m),)](
      qkv,
      q_out.view(torch.uint8),
      k_out,
      positions if has_rope else qkv,
      cos_sin_cache if has_rope else qkv,
      k_cache,
      v_cache,
      cache_loc,
      op._eps,
      qkv.stride(0 ),
      n_rows,
      op._num_q_heads,
      op._num_kv_heads,
      d,
      triton.next_power_of_2(d),
      block_m,
      HAS_ROPE=has_rope,
      SATURATE=flavour[0 ],
      NAN_KEEPS_SIGN=flavour[1 ],
      num_warps=num_warps,
      **pdl,
  )
  return q_out,k_out