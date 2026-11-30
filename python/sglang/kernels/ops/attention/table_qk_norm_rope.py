from typing import Optional,Tuple
import torch
import triton
import triton.language as tl


@triton.jit
def _table_qk_norm_rope_kernel(
    qkv_ptr,
    q_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    pos_ptr,
    k_cache_ptr,
    v_cache_ptr,
    cache_loc_ptr,
    row_stride,
    q_out_stride,
    cache_row_stride,
    q_size,
    NHQ: tl.constexpr,
    NHK: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    STORE_KV: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    pos = tl.load(pos_ptr + t).to(tl.int64)

    HALF: tl.constexpr = D // 2
    half_ar = tl.arange(0, HALF)
    d_ar = tl.arange(0, D)
    cos = tl.load(cos_sin_ptr + pos * D + half_ar).to(tl.float32)
    sin = tl.load(cos_sin_ptr + pos * D + HALF + half_ar).to(tl.float32)

    is_q = h < NHQ
    col0 = tl.where(is_q, h * D, q_size + (h - NHQ) * D).to(tl.int64)
    w_ptr = tl.where(is_q, q_weight_ptr.to(tl.int64), k_weight_ptr.to(tl.int64)).to(
        tl.pointer_type(tl.bfloat16)
    )

    w1 = tl.load(w_ptr + half_ar).to(tl.float32)
    w2 = tl.load(w_ptr + HALF + half_ar).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    row = qkv_ptr + t * row_stride + col0
    x = tl.load(row + d_ar).to(tl.float32)
    ms = tl.sum(x * x, 0) / D
    inv = 1.0 / tl.sqrt(ms + EPS)
    x1 = tl.load(row + half_ar).to(tl.float32) * inv * w1
    x2 = tl.load(row + HALF + half_ar).to(tl.float32) * inv * w2
    x1 = x1.to(tl.bfloat16).to(tl.float32)
    x2 = x2.to(tl.bfloat16).to(tl.float32)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    q_dst = q_out_ptr + t * q_out_stride + h * D
    dst = tl.where(is_q, q_dst.to(tl.int64), row.to(tl.int64)).to(
        tl.pointer_type(tl.bfloat16)
    )
    tl.store(dst + half_ar, o1.to(tl.bfloat16))
    tl.store(dst + HALF + half_ar, o2.to(tl.bfloat16))
    if STORE_KV:
        if h >= NHQ:
            loc = tl.load(cache_loc_ptr + t).to(tl.int64)
            head_off = (h - NHQ).to(tl.int64) * D
            k_dst = k_cache_ptr + loc * cache_row_stride + head_off
            tl.store(k_dst + half_ar, o1.to(tl.bfloat16))
            tl.store(k_dst + HALF + half_ar, o2.to(tl.bfloat16))
            v_src = qkv_ptr + t * row_stride + q_size + NHK * D + head_off
            v_dst = v_cache_ptr + loc * cache_row_stride + head_off
            tl.store(v_dst + d_ar, tl.load(v_src + d_ar))


def table_qk_norm_rope_(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    head_dim: int,
    eps: float,
    q_out:torch.Tensor,
    kv_cache:Optional[Tuple[torch.Tensor,torch.Tensor,torch.Tensor]]=None,
) -> None:
    """In-place QK RMSNorm + table-lookup neox RoPE on the fused QKV tensor.

    Reads cos/sin from the SAME rotary table as the unfused path, so there is
    no large-position angle drift (unlike theta-recompute kernels). V columns
    are untouched. Normalized Q goes to q_out; with kv_cache, K and V are also stored in each token's slot.
    """
    T = qkv.shape[0]
    if T == 0:
        return
    if kv_cache is None:
      k_cache,v_cache,cache_loc,cache_row_stride=qkv,qkv,positions,0
    else:
      k_cache,v_cache,cache_loc=kv_cache
      cache_row_stride=k_cache.stride(0 )
    grid = (T, num_q_heads + num_k_heads)
    from sglang.kernels.jit.utils.arch import is_arch_support_pdl
    pdl=is_arch_support_pdl()
    _table_qk_norm_rope_kernel[grid](
        qkv,
        q_out,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        k_cache,
        v_cache,
        cache_loc,
        qkv.stride(0),
        q_out.stride(0 ),
        cache_row_stride,
        num_q_heads * head_dim,
        NHQ=num_q_heads,
        NHK=num_k_heads,
        D=head_dim,
        EPS=eps,
        STORE_KV=kv_cache is not None,
        USE_PDL=pdl,
        launch_pdl=pdl,
    )
