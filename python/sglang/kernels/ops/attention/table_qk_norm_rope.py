import torch
import triton
import triton.language as tl


@triton.jit
def _table_qk_norm_rope_kernel(
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    pos_ptr,
    row_stride,
    q_size,
    NHQ: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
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

    row = qkv_ptr + t * row_stride + col0
    x = tl.load(row + d_ar).to(tl.float32)
    ms = tl.sum(x * x, 0) / D
    inv = 1.0 / tl.sqrt(ms + EPS)
    w1 = tl.load(w_ptr + half_ar).to(tl.float32)
    w2 = tl.load(w_ptr + HALF + half_ar).to(tl.float32)
    x1 = tl.load(row + half_ar).to(tl.float32) * inv * w1
    x2 = tl.load(row + HALF + half_ar).to(tl.float32) * inv * w2
    x1 = x1.to(tl.bfloat16).to(tl.float32)
    x2 = x2.to(tl.bfloat16).to(tl.float32)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    tl.store(row + half_ar, o1.to(tl.bfloat16))
    tl.store(row + HALF + half_ar, o2.to(tl.bfloat16))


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
) -> None:
    """In-place QK RMSNorm + table-lookup neox RoPE on the fused QKV tensor.

    Reads cos/sin from the SAME rotary table as the unfused path, so there is
    no large-position angle drift (unlike theta-recompute kernels). V columns
    are untouched.
    """
    T = qkv.shape[0]
    if T == 0:
        return
    grid = (T, num_q_heads + num_k_heads)
    _table_qk_norm_rope_kernel[grid](
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        qkv.stride(0),
        num_q_heads * head_dim,
        NHQ=num_q_heads,
        D=head_dim,
        EPS=eps,
    )


# fmt: off
@triton.jit
def _qk_rope_kv_kernel(qkv, qw, kw, cs, pos, kc, vc, loc, rs, ks0, vs0, qs, kvs, vs, NHQ: tl.constexpr, NHKV: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr, VS: tl.constexpr):
    t, h, da = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.arange(0, D)
    if h >= NHQ + NHKV:
        s = tl.load(loc + t).to(tl.int64)
        if s > 0:
            v = tl.load(qkv + t * rs + qs + kvs + (h - NHQ - NHKV) * D + da)
            tl.store(vc + s * vs0 + (h - NHQ - NHKV) * D + da, (v.to(tl.float32) * vs).to(tl.bfloat16) if VS else v)
        return
    H2: tl.constexpr = D // 2
    p, ha = tl.load(pos + t).to(tl.int64), tl.arange(0, H2)
    c, sn = tl.load(cs + p * D + ha).to(tl.float32), tl.load(cs + p * D + H2 + ha).to(tl.float32)
    iq = h < NHQ
    wp = tl.where(iq, qw.to(tl.int64), kw.to(tl.int64)).to(tl.pointer_type(tl.bfloat16))
    r = qkv + t * rs + tl.where(iq, h * D, qs + (h - NHQ) * D).to(tl.int64)
    x = tl.load(r + da).to(tl.float32)
    iv = 1.0 / tl.sqrt(tl.sum(x * x, 0) / D + EPS)
    x1 = (tl.load(r + ha).to(tl.float32) * iv * tl.load(wp + ha).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    x2 = (tl.load(r + H2 + ha).to(tl.float32) * iv * tl.load(wp + H2 + ha).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    o1, o2 = (x1 * c - x2 * sn).to(tl.bfloat16), (x2 * c + x1 * sn).to(tl.bfloat16)
    if iq:
        tl.store(r + ha, o1)
        tl.store(r + H2 + ha, o2)
    else:
        s = tl.load(loc + t).to(tl.int64)
        if s > 0:
            d = kc + s * ks0 + (h - NHQ) * D
            tl.store(d + ha, o1)
            tl.store(d + H2 + ha, o2)
def try_table_qk_norm_rope_store(m, qkv, positions, fb, hidden_states):
    from sglang.srt.model_executor.forward_context import get_attn_backend, has_forward_context  # isort: skip
    from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_prefill_graph_scope  # isort: skip
    T, nhq, nhkv, d = qkv.shape[0], m.num_heads, m.num_kv_heads, m.head_dim
    ok = T > 0 and qkv.is_cuda and has_forward_context() and not (is_in_prefill_graph_scope() or torch.compiler.is_compiling())
    kt = get_attn_backend().get_fused_kv_write_buffers(m.attn, fb) if ok else None
    if kt is None or kt[2].shape[0] != T or d < 2 or (d & (d - 1)): return None
    kc, vc, loc = kt
    _qk_rope_kv_kernel[(T, nhq + 2 * nhkv)](
        qkv, m.q_norm.weight, m.k_norm.weight, m.rotary_emb.cos_sin_cache, positions, kc, vc, loc,
        qkv.stride(0), kc.stride(0), vc.stride(0), m.q_size, m.kv_size,
        1.0 if m.v_scale is None else float(m.v_scale),
        NHQ=nhq, NHKV=nhkv, D=d, EPS=m.q_norm.variance_epsilon, VS=m.v_scale is not None,
    )
    sk = {} if m.attention_sink_bias is None else {"sinks": m.attention_sink_bias}
    return m.o_proj(m.apply_attention_output(m.attn(qkv[:, : m.q_size], None, None, fb, save_kv_cache=False, **sk), hidden_states))[0]
# fmt: on
