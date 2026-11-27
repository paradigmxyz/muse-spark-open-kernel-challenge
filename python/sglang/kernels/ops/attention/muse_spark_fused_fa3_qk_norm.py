"""Muse FP8 FA3 preparation: QK norm/RoPE, query cast, and physical KV store.

FA3 still performs attention, including causal and sliding-window masking.
Contiguous NHD pools support either unscaled or device-scalar cache scales.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_kernel(
    QKV, Q, K, POS, CS, KC, VC, LOC,
    eps, stride_qkv, stride_pos, stride_loc, n_rows, capacity,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, HAS_ROPE: tl.constexpr,
    K_SCALE, V_SCALE, HAS_K_SCALE: tl.constexpr, HAS_V_SCALE: tl.constexpr,
):
    heads: tl.constexpr = HQ + 2 * HKV
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    live = rows < n_rows
    token, head = rows // heads, rows % heads
    is_q = head < HQ
    is_k = (head >= HQ) & (head < HQ + HKV)
    is_v = head >= HQ + HKV
    cols = tl.arange(0, D)
    mask = live[:, None] & (cols < D)[None, :]
    src = token * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask, other=0.0)
    x = raw.to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]
    if HAS_ROPE:
        # Preserve stock's BF16 boundary before the supplied-table rotation.
        x = x.to(tl.bfloat16).to(tl.float32)
        partner = tl.load(
            QKV + src[:, None] + (cols ^ 1)[None, :], mask, other=0.0
        ).to(tl.float32)
        partner = (partner * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
        pos = tl.load(POS + token * stride_pos, live, other=0).to(tl.int64)
        table_mask = mask & ~is_v[:, None]
        cos = tl.load(CS + pos[:, None] * D + (cols // 2)[None, :],
                      table_mask, other=1.0)
        sin = tl.load(CS + pos[:, None] * D + (D // 2 + cols // 2)[None, :],
                      table_mask, other=0.0)
        x = tl.where((cols % 2 == 0)[None, :], x * cos - partner * sin,
                     partner * sin + x * cos)
    # Stock writes BF16 norm/RoPE outputs before its separate FP8 conversion.
    x = x.to(tl.bfloat16).to(tl.float32)
    q_dst = tl.where(is_q, (token * HQ + head) * D, 0)
    k_dst = tl.where(is_k, (token * HKV + head - HQ) * D, 0)
    tl.store(Q + q_dst[:, None] + cols[None, :],
             x, mask & is_q[:, None])
    tl.store(K + k_dst[:, None] + cols[None, :],
             x, mask & is_k[:, None])
    loc = tl.load(LOC + token * stride_loc, live, other=0).to(tl.int64)
    # Zero is reserved for graph padding, but its query must remain unchanged.
    store = mask & (loc > 0)[:, None] & (loc < capacity)[:, None]
    cache_k, cache_v = x, raw
    if HAS_K_SCALE:
        # Torch BF16 div_(device scalar) casts the scalar to BF16 first and
        # rounds the quotient to BF16 before the pool's separate FP8 cast.
        divisor_k = tl.load(K_SCALE).to(tl.bfloat16).to(tl.float32)
        cache_k = tl.div_rn(x, divisor_k).to(tl.bfloat16).to(tl.float32)
    if HAS_V_SCALE:
        divisor_v = tl.load(V_SCALE).to(tl.bfloat16).to(tl.float32)
        cache_v = tl.div_rn(raw.to(tl.float32), divisor_v).to(tl.bfloat16).to(tl.float32)
    tl.store(KC + ((loc * HKV + head - HQ) * D)[:, None] + cols[None, :],
             cache_k, store & is_k[:, None])
    tl.store(VC + ((loc * HKV + head - HQ - HKV) * D)[:, None] + cols[None, :],
             cache_v, store & is_v[:, None])


def prepare_qkv_cache(data, *, return_k=True, num_warps=4):
    """Launch for validated BF16 projection and contiguous FP8 pools."""
    qkv = data["qkv"]
    ks, vs = data.get("k_scale"), data.get("v_scale")
    for scale in (ks, vs):
        if scale is not None and not (
            isinstance(scale, torch.Tensor) and scale.device == qkv.device
            and scale.dtype == torch.float32 and scale.numel() == 1
            and scale.ndim == 0 and scale.is_contiguous()
        ):
            raise ValueError("cache scales must be None or device FP32 scalars")
    hq, hkv, dim = data["num_q_heads"], data["num_kv_heads"], data["head_dim"]
    tokens = qkv.shape[0]
    q = torch.empty((tokens, hq * dim), device=qkv.device, dtype=torch.float8_e4m3fn)
    k = torch.empty((tokens, hkv * dim), device=qkv.device, dtype=torch.bfloat16)
    if tokens:
        n_rows = tokens * (hq + 2 * hkv)
        # Use four independent head rows per program.
        block_m = 4
        cs, pos = data["cos_sin_cache"], data["positions"]
        has_rope = cs is not None
        loc = data["cache_loc"]
        _prepare_kernel[(triton.cdiv(n_rows, block_m),)](
            qkv, q, k, pos if has_rope else qkv, cs if has_rope else qkv,
            data["k_cache"], data["v_cache"], loc,
            data["eps"], qkv.stride(0), pos.stride(0) if has_rope else 0,
            loc.stride(0), n_rows, data["k_cache"].shape[0],
            HQ=hq, HKV=hkv, D=dim, BLOCK_M=block_m, HAS_ROPE=has_rope,
            K_SCALE=qkv if ks is None else ks, V_SCALE=qkv if vs is None else vs,
            HAS_K_SCALE=ks is not None, HAS_V_SCALE=vs is not None,
            num_warps=num_warps,
        )
    return (q, k) if return_k else q


def try_fused_fa3_qk_norm(owner, positions, qkv, forward_batch):
    """Return prepared Q/K or None before any cache write on unsupported paths."""
    # These imports stay out of the standalone kernel module's import path.
    from sglang.kernels.fused_op import get_fused_op_backend
    from sglang.kernels.spec import KernelBackend
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang.srt.model_executor.forward_context import (
        get_attn_backend, get_token_to_kv_pool,
    )
    from sglang.srt.utils.async_probe import maybe_detect_oob

    backend = get_attn_backend()
    if not (
        type(backend) is FlashAttentionBackend
        and backend.fa_impl_ver == 3
        and not backend.use_mla
        and not backend.fa_skip_kv_cache
        and not backend.is_draft_runner
        and backend.page_size == 1
        and backend.kv_cache_dtype_str != "auto"
        and backend.kv_cache_dtype == torch.float8_e4m3fn
        and not backend.kv_cache_is_mxfp8
        and backend._kv_shard_pool is None
        and not backend.kv_index_translator.is_translating
        and (forward_batch.forward_mode.is_decode()
             or forward_batch.forward_mode.is_target_verify())
        and forward_batch.dcp_kv_mask is None
        and not is_cp_active(forward_batch)
        and owner._fused_qk_norm is not None
        and not owner._fused_qk_norm.is_torch_compile
        and get_fused_op_backend() in (None, KernelBackend.TRITON)
        and owner.attn.k_scale is None and owner.attn.v_scale is None
        and not owner.attn.is_cross_attention
        and (owner.num_heads, owner.num_kv_heads, owner.head_dim) == (16, 2, 64)
        and qkv.is_cuda and qkv.dtype == torch.bfloat16
        and qkv.ndim == 2 and 0 < qkv.shape[0] <= 256 and qkv.stride(1) == 1
        and qkv.shape[1] == owner.q_size * (2 if owner.use_o_gate else 1)
        + 2 * owner.kv_size
    ):
        return None
    cs = owner.rotary_emb.cos_sin_cache if owner.rotary_emb is not None else None
    if cs is not None and not (
        cs.device == qkv.device and cs.dtype == torch.float32
        and cs.ndim == 2 and cs.shape[1] == 64 and cs.is_contiguous()
        and positions.device == qkv.device and positions.ndim == 1
        and positions.shape[0] >= qkv.shape[0]
        and positions.dtype in (torch.int32, torch.int64)
    ):
        return None
    pool = get_token_to_kv_pool()
    if pool is not backend.token_to_kv_pool:
        return None
    is_swa = False
    child = pool
    if type(pool) is SWAKVPool:
        _, is_swa = pool.layers_mapping[owner.layer_idx]
        child = pool.swa_kv_pool if is_swa else pool.full_kv_pool
    if not (
        type(child) is MHATokenToKVPool
        and child.kv_cache_layout == "nhd" and child.page_size == 1
        and child.dtype == torch.float8_e4m3fn
        and not child.is_quantized_kv_cache and not child.use_hnd
    ):
        return None
    loc_info = KVWriteLoc.for_layer(
        forward_batch, owner.attn,
        swa_loc=backend.forward_metadata.swa_out_cache_loc,
    )
    loc = loc_info.swa_loc if is_swa else loc_info.loc
    if not (
        isinstance(loc, torch.Tensor) and loc.device == qkv.device
        and loc.ndim == 1 and loc.shape[0] >= qkv.shape[0]
        and loc.dtype in (torch.int32, torch.int64)
    ):
        return None
    # Public OUTER-pool getters retain HiCache layer-transfer waits. Use the
    # backend snapshot above, never a fresh gather of the mutable SWA map.
    kc = pool.get_key_buffer(owner.layer_idx)
    vc = pool.get_value_buffer(owner.layer_idx)
    if not all(
        cache.device == qkv.device and cache.dtype == torch.float8_e4m3fn
        and cache.ndim == 3 and cache.shape[1:] == (2, 64)
        and cache.shape[0] > 0 and cache.is_contiguous()
        for cache in (kc, vc)
    ) or kc.shape != vc.shape:
        return None
    maybe_detect_oob(loc, 0, child.size + child.page_size, "set_kv_buffer (MHA)")
    return prepare_qkv_cache({
        "qkv": qkv, "positions": positions, "cos_sin_cache": cs,
        "k_cache": kc, "v_cache": vc, "cache_loc": loc,
        "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64,
        "eps": owner.norm_eps,
    })
