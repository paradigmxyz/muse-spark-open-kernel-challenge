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
@triton.jit
def _qk_norm_rope_store(qkv_p, q_p, k_p, vc_p, loc_p, pos_p, qw_p, kw_p, cs_p, s_qkv, s_kc, s_vc, s_loc, s_pos, s_cs,
        n_cache, eps, v_scale, NQ: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, RD: tl.constexpr,
        BR: tl.constexpr, BD: tl.constexpr, IS_NEOX: tl.constexpr, KV_STORE: tl.constexpr, V_SCALE: tl.constexpr,
        USE_PDL: tl.constexpr,):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    m, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    QS: tl.constexpr = NQ * HD
    HR: tl.constexpr = RD // 2
    ND: tl.constexpr = HD - RD
    if KV_STORE and h >= NQ + NKV:
        kvh = h - (NQ + NKV)
        sl = tl.load(loc_p + m * s_loc).to(tl.int64)
        do = tl.arange(0, BD)
        dm = do < HD
        v = tl.load(qkv_p + m * s_qkv + QS + NKV * HD + kvh * HD + do, mask=dm, other=0.0)
        if V_SCALE:
            v = (v.to(tl.float32) * v_scale).to(vc_p.dtype.element_ty)
        tl.store(vc_p + sl * s_vc + kvh * HD + do, v, mask=dm & (sl > 0) & (sl < n_cache))
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    if h < NQ:
        col, wp, ok, op = h * HD, qw_p, True, q_p + m * QS + h * HD
    else:
        kvh = h - NQ
        col, wp = QS + kvh * HD, kw_p
        sl = tl.load(loc_p + m * s_loc).to(tl.int64) if KV_STORE else m
        ok = ((sl > 0) & (sl < n_cache)) if KV_STORE else True
        op = k_p + sl * s_kc + kvh * HD
    ib = qkv_p + m * s_qkv + col
    csb = cs_p + tl.load(pos_p + m * s_pos).to(tl.int64) * s_cs
    ro = tl.arange(0, BR)
    rm = ro < RD
    xr = tl.load(ib + ro, mask=rm, other=0.0).to(tl.float32)
    wr = tl.load(wp + ro, mask=rm, other=0.0).to(tl.float32)
    ss = tl.sum(xr * xr, axis=0)
    if ND > 0:
        no = tl.arange(0, BD)
        nm = no < ND
        xn = tl.load(ib + RD + no, mask=nm, other=0.0).to(tl.float32)
        wn = tl.load(wp + RD + no, mask=nm, other=0.0).to(tl.float32)
        ss = ss + tl.sum(xn * xn, axis=0)
    rs = tl.rsqrt(ss / HD + eps)
    xr = xr * rs * wr
    if IS_NEOX:
        ci, sg = ro % HR, tl.where(ro < HR, -1.0, 1.0)
        xf = tl.reshape(tl.flip(tl.reshape(xr, (2, BR // 2)), 0), (BR,))
    else:
        ci, sg = ro // 2, tl.where((ro % 2) == 0, -1.0, 1.0)
        xf = tl.reshape(tl.flip(tl.reshape(xr, (BR // 2, 2)), 1), (BR,))
    cos = tl.load(csb + ci, mask=rm, other=0.0).to(tl.float32)
    sin = tl.load(csb + HR + ci, mask=rm, other=0.0).to(tl.float32)
    tl.store(op + ro, (xr * cos + xf * sg * sin).to(op.dtype.element_ty), mask=rm & ok)
    if ND > 0:
        tl.store(op + RD + no, (xn * rs * wn).to(op.dtype.element_ty), mask=nm & ok)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
def table_qk_norm_rope_store(qkv, pos, qn, kn, rotary, attn, fb, v_scale: float | None = None):
    from sglang.kernels.jit.utils import is_arch_support_pdl
    nqh, nkvh, hd = attn.tp_q_head_num, attn.tp_k_head_num, attn.head_dim
    m, qs, kvs = len(qkv), nqh * hd, nkvh * hd
    qo = torch.empty((m, qs), dtype=qkv.dtype, device=qkv.device)
    vo = qkv[:, qs + kvs :]
    if m == 0:
        return qo, qkv[:, qs : qs + kvs], vo, True
    kv = None
    if attn and fb and attn.k_scale is None and attn.v_scale is None and (fb.forward_mode.is_decode() or fb.forward_mode.is_target_verify()):
        from sglang.srt.model_executor.forward_context import get_attn_backend
        be = get_attn_backend()
        be = be._select_backend(fb.forward_mode) if hasattr(be, "_select_backend") else be
        if getattr(be, "forward_metadata", None) and hasattr(be, "get_fused_kv_write_buffers") and not any(getattr(be, a, False) for a in ("use_mla", "kv_cache_is_mxfp8", "fa_skip_kv_cache")):
            c = be.get_fused_kv_write_buffers(attn, fb)
            if c and c[2].ndim == 1 and len(c[2]) >= m and c[0].dtype == qkv.dtype and c[0].shape == c[1].shape and c[0].stride(-1) == 1 == c[1].stride(-1):
                kv = c
    ko = qkv[:, qs : qs + kvs] if kv else torch.empty((m, kvs), dtype=qkv.dtype, device=qkv.device)
    kd, vc, loc = kv if kv else (ko, qo, pos)
    svc, sloc, nc = (vc.stride(0), loc.stride(0), kd.shape[0]) if kv else (0, 0, 0)
    rd, cs, vs, up = rotary.rotary_dim, rotary.cos_sin_cache, v_scale not in (None, 1.0), is_arch_support_pdl()
    _qk_norm_rope_store[(m, nqh + nkvh * (2 if kv else 1))](qkv, qo, kd, vc, loc, pos, qn.weight, kn.weight, cs,
        qkv.stride(0), kd.stride(0), svc, sloc, pos.stride(0), cs.stride(0), nc,
        float(qn.variance_epsilon), float(v_scale) if vs else 1.0,
        NQ=nqh, NKV=nkvh, HD=hd, RD=rd, BR=2 * triton.next_power_of_2(rd // 2),
        BD=triton.next_power_of_2(hd), IS_NEOX=rotary.is_neox_style,
        KV_STORE=bool(kv), V_SCALE=vs, num_warps=4 if hd > 128 else 2,
        USE_PDL=up, **({"launch_pdl": True} if up else {}))
    return qo, ko, vo, not kv
