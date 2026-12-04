"""FA3 QK norm, RoPE, FP8 conversion, and KV store for Muse Spark.

The caller supplies physical cache locations. This module does not select an
attention backend or translate full/SWA locations. Stock BF16 rounding remains
between normalization, RoPE, and FP8 conversion.
"""

import torch
import triton
import triton.language as tl


# Device casts can differ from CPU casts for signed NaNs. Preparation measures
# Torch's device policy once, before graph capture or timed execution.
FP8_CAST_POLICIES = {}


class UnsupportedFP8CastPolicy(ValueError):
    """The device conversion policy requires the stock implementation."""


def get_fp8_cast_policy(device):
    """Return a policy, False for unsupported, or None before preparation."""
    device = torch.device(device)
    return FP8_CAST_POLICIES.get((device.type, device.index))


def prepare_fp8_cast_policy(device):
    """Measure Torch conversion once per device, outside capture and timing."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Expected a CUDA device.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = (device.type, device.index)
    if key in FP8_CAST_POLICIES:
        if FP8_CAST_POLICIES[key] is False:
            raise UnsupportedFP8CastPolicy("The device FP8 policy is unsupported.")
        return FP8_CAST_POLICIES[key]
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare the FP8 conversion policy before graph capture.")
        bits = torch.tensor(
            [0x43F0, 0xC3F0, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x0000, 0x8000],
            dtype=torch.uint16, device="cpu",
        )
        encoded = bits.view(torch.bfloat16).to(device).to(torch.float8_e4m3fn)
        observed = encoded.view(torch.uint8).cpu().tolist()
    saturate = observed[0] == 0x7E
    positive_nan = observed[5] == 0x7F
    negative_nan = 0x7F if positive_nan else 0xFF
    overflow = [0x7E, 0xFE] if saturate else [0x7F, negative_nan]
    expected = overflow + overflow + [0x7F, negative_nan, 0x00, 0x80]
    if observed != expected:
        FP8_CAST_POLICIES[key] = False
        raise UnsupportedFP8CastPolicy(f"Unsupported Torch FP8 device policy: {observed}")
    policy = {"saturate": saturate, "positive_nan": positive_nan,
              "probe_bf16_bits": bits.tolist(), "probe_fp8_bytes": observed,
              "device": str(device)}
    FP8_CAST_POLICIES[key] = policy
    return policy


@triton.jit
def _torch_e4m3fn(value, SATFINITE: tl.constexpr, POSITIVE_NAN: tl.constexpr):
    raw = value.to(tl.uint32, bitcast=True)
    sign = (raw >> 24) & 0x80
    magnitude = raw & 0x7FFFFFFF
    encoded = value.to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.uint32)
    # CUDA FP8 conversion saturates. Restore Torch's NaN and overflow policy.
    if SATFINITE:
        nan = magnitude > 0x7F800000
    else:
        # RNE keeps 464 at 448; values above 464 round to the NaN encoding.
        nan = magnitude > 0x43E80000
    nan_bits = 0x7F if POSITIVE_NAN else 0x7F | sign
    encoded = tl.where(nan, nan_bits, (encoded & 0x7F) | sign)
    return encoded.to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _fused_fa3_kernel(
    QKV, Q_OUT, K_OUT, POS, COS_SIN, K_CACHE, V_CACHE, CACHE_LOC,
    eps, stride_qkv, stride_k_cache, stride_v_cache, stride_loc, n_rows,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr, BD: tl.constexpr, BLOCK_M: tl.constexpr,
    HAS_ROPE: tl.constexpr, SATFINITE: tl.constexpr, POSITIVE_NAN: tl.constexpr,
    LINEAR_STORES: tl.constexpr = False,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BD)
    mask = row_mask[:, None] & (cols < D)[None, :]
    HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    token = rows // HEADS
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS
    src = token * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask, other=0.0)
    x = raw.to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]
    if HAS_ROPE:
        x = x.to(QKV.dtype.element_ty).to(tl.float32)
        partner_cols = cols ^ 1
        xp = tl.load(
            QKV + src[:, None] + partner_cols[None, :], mask, other=0.0
        ).to(tl.float32)
        xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS + token, row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cos = tl.load(
            COS_SIN + pos[:, None] * D + freq[None, :], mask, other=1.0
        )
        sin = tl.load(
            COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask, other=0.0
        )
        is_even = (cols % 2 == 0)[None, :]
        x = tl.where(is_even, x * cos - xp * sin, xp * sin + x * cos)
    # Stock writes Q/K as BF16 before FA3 converts them to FP8.
    rounded = x.to(QKV.dtype.element_ty)
    kv_value = tl.where(is_v[:, None], raw.to(tl.float32), rounded.to(tl.float32))
    encoded = _torch_e4m3fn(kv_value, SATFINITE, POSITIVE_NAN)
    loc = tl.load(CACHE_LOC + token * stride_loc, row_mask, other=0).to(tl.int64)
    kv_mask = mask & (loc != 0)[:, None]
    kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
    tl.store(
        K_CACHE + loc[:, None] * stride_k_cache + kv_head[:, None] * D + cols[None, :],
        encoded, kv_mask & is_k[:, None],
    )
    tl.store(
        V_CACHE + loc[:, None] * stride_v_cache + kv_head[:, None] * D + cols[None, :],
        encoded, kv_mask & is_v[:, None],
    )
    if LINEAR_STORES:
        q_dst = (token * NUM_Q_HEADS + head) * D
        k_dst = (token * NUM_KV_HEADS + head - NUM_Q_HEADS) * D
    else:
        q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
        k_dst = tl.where(is_k, (token * NUM_KV_HEADS + head - NUM_Q_HEADS) * D, 0)
    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], encoded, mask & is_q[:, None])
    tl.store(K_OUT + k_dst[:, None] + cols[None, :], rounded, mask & is_k[:, None])


def fused_fa3_qk_norm_kv_store(
    qkv, positions, cos_sin_cache, k_cache, v_cache, cache_loc, *,
    num_q_heads, num_kv_heads, head_dim, eps,
):
    """Return FP8 Q and BF16 K; store FP8 K/V at pre-resolved locations.

    Cache views must be two-dimensional with contiguous head/dimension storage.
    Their row strides can differ. Slot zero remains the graph padding sink.
    Nonzero locations must be distinct and valid, as the stock writer requires.
    Call ``prepare_fp8_cast_policy`` before the first invocation.
    """
    if not (qkv.is_cuda and qkv.dtype == torch.bfloat16 and qkv.ndim == 2
            and qkv.shape[0] > 0 and qkv.stride(1) == 1):
        raise ValueError("Expected a nonempty CUDA BF16 matrix with contiguous columns.")
    if not (num_q_heads > 0 and num_kv_heads > 0 and 0 < head_dim <= 256
            and head_dim % 2 == 0
            and qkv.shape[1] >= (num_q_heads + 2 * num_kv_heads) * head_dim):
        raise ValueError("Unsupported head geometry or QKV width.")
    for cache in (k_cache, v_cache):
        if not (cache.device == qkv.device and cache.dtype == torch.float8_e4m3fn
                and cache.ndim == 2 and cache.stride(1) == 1
                and cache.shape[1] == num_kv_heads * head_dim
                and cache.stride(0) >= cache.shape[1]):
            raise ValueError("Expected an FP8 cache with contiguous head storage.")
    if k_cache.shape != v_cache.shape:
        raise ValueError("K and V cache capacities must match.")
    tokens = qkv.shape[0]
    if not (cache_loc.device == qkv.device and cache_loc.ndim == 1
            and cache_loc.dtype in (torch.int32, torch.int64)
            and cache_loc.shape[0] >= tokens and cache_loc.stride(0) > 0):
        raise ValueError("Expected CUDA int32/int64 locations for every token.")
    has_rope = positions is not None
    if has_rope != (cos_sin_cache is not None):
        raise ValueError("Positions and the RoPE table must be supplied together.")
    if has_rope and not (
        positions.device == qkv.device and positions.ndim == 1
        and positions.dtype in (torch.int32, torch.int64)
        and positions.shape[0] >= tokens and positions.is_contiguous()
        and cos_sin_cache.device == qkv.device and cos_sin_cache.ndim == 2
        and cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()
        and cos_sin_cache.shape[1] == head_dim
    ):
        raise ValueError("Expected contiguous positions and an FP32 interleaved RoPE table.")
    policy = FP8_CAST_POLICIES.get((qkv.device.type, qkv.device.index))
    if not policy:
        raise RuntimeError("Call prepare_fp8_cast_policy before invoking the fused kernel.")
    q_out = torch.empty(tokens, num_q_heads * head_dim,
                        dtype=torch.float8_e4m3fn, device=qkv.device)
    k_out = torch.empty(tokens, num_kv_heads * head_dim,
                        dtype=qkv.dtype, device=qkv.device)
    rows = tokens * (num_q_heads + 2 * num_kv_heads)
    # Match stock FA3 normalization. Its separate V store does not affect tiling.
    norm_rows = tokens * (num_q_heads + num_kv_heads)
    block_m = 4 if norm_rows < 1024 else 8 if norm_rows < 8192 else 16 if norm_rows < 65536 else 32
    # Pointer metadata requires no device read. Unmeasured layouts keep stock stores.
    linear_stores = (
        not torch.compiler.is_compiling()
        and torch.cuda.get_device_capability(qkv.device) == (12, 1)
        and cache_loc.dtype == torch.int64 and cache_loc.stride(0) in (1, 2)
        and (not has_rope or positions.dtype == torch.int64)
        and (num_q_heads, num_kv_heads, head_dim) == (16, 2, 64)
        and tokens <= 256 and block_m in (4, 8)
        and qkv.stride(0) % 16 == 0
        and k_cache.stride(0) % 16 == 0 and v_cache.stride(0) % 16 == 0
        and all(tensor.data_ptr() % 16 == 0 for tensor in (qkv, k_cache, v_cache, cache_loc))
        and (not has_rope or (
            positions.data_ptr() % 16 == 0 and cos_sin_cache.data_ptr() % 16 == 0
        ))
    )
    _fused_fa3_kernel[(triton.cdiv(rows, block_m),)](
        qkv, q_out, k_out, positions if has_rope else qkv,
        cos_sin_cache if has_rope else qkv, k_cache, v_cache, cache_loc,
        eps, qkv.stride(0), k_cache.stride(0), v_cache.stride(0), cache_loc.stride(0), rows,
        num_q_heads, num_kv_heads, head_dim, triton.next_power_of_2(head_dim), block_m,
        HAS_ROPE=has_rope, SATFINITE=policy["saturate"],
        POSITIVE_NAN=policy["positive_nan"], LINEAR_STORES=linear_stores, num_warps=4,
    )
    return q_out, k_out
