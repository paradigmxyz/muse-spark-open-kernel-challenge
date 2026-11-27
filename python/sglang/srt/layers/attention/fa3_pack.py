"""Fused QK-norm/RoPE/FP8 casts and whole-wave/TMA FA3 extend."""

import torch
import triton
import triton.language as tl

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func, flash_attn_with_kvcache
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm, _triton_config
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import get_attn_backend

MIN_ROWS_PER_KEY = 4096
CALL_COST_KEYS = 8192
MIN_AREA_PER_KEY = 640
MIN_AREA = 1 << 26
FP8 = torch.float8_e4m3fn
_HOPPER_SMS: dict[int, int] = {}


def _is_plain_fa3(backend, forward_batch) -> bool:
    return (
        type(backend) is FlashAttentionBackend and backend.fa_impl_ver == 3
        and not (backend.use_mla or backend.fa_skip_kv_cache or backend.kv_cache_is_mxfp8)
        and not (torch.compiler.is_compiling() or is_cp_active(forward_batch))
    )


@triton.jit
def _e4m3_pair(even, odd):
    # cvt puts its second source in the low byte, where the even channel belongs.
    return tl.inline_asm_elementwise(
        "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;", "=h,r,r", [even, odd], dtype=tl.uint16, is_pure=True, pack=1
    )


@triton.jit
def _fp8_qkv_kernel(
    QKV, Q, K, V, POS, COS_SIN, eps, stride, n_qk, n_v, qk_blocks,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, ROPE: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, D)
    pairs = tl.arange(0, D // 2)
    if pid < qk_blocks:
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        live = rows < n_qk
        token = (rows // (HQ + HKV)).to(tl.int64)
        head = rows % (HQ + HKV)
        x = tl.load(QKV + (token * stride + head * D)[:, None] + cols[None, :], mask=live[:, None], other=0.0)
        x = x.to(tl.float32)
        # FusedQKNorm rounds to BF16 after the norm and again after RoPE.
        x = (x * tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)[:, None]).to(tl.bfloat16).to(tl.float32)
        x0, x1 = tl.split(tl.reshape(x, [BLOCK_M, D // 2, 2]))
        if ROPE:
            cs = COS_SIN + tl.load(POS + token, mask=live, other=0).to(tl.int64)[:, None] * D + pairs[None, :]
            cos = tl.load(cs, mask=live[:, None], other=1.0)
            sin = tl.load(cs + D // 2, mask=live[:, None], other=0.0)
            y0 = (x0 * cos - x1 * sin).to(tl.bfloat16).to(tl.float32)
            x1 = (x0 * sin + x1 * cos).to(tl.bfloat16).to(tl.float32)
            x0 = y0
        out = _e4m3_pair(x0, x1)
        is_q = head < HQ
        dst = tl.where(is_q, token * HQ + head, token * HKV + head - HQ) * (D // 2)
        tl.store(Q + dst[:, None] + pairs[None, :], out, mask=(live & is_q)[:, None])
        tl.store(K + dst[:, None] + pairs[None, :], out, mask=(live & ~is_q)[:, None])
    else:
        rows = (pid - qk_blocks) * BLOCK_M + tl.arange(0, BLOCK_M)
        live = rows < n_v
        src = (rows // HKV).to(tl.int64) * stride + (HQ + HKV + rows % HKV) * D
        v = tl.load(QKV + src[:, None] + cols[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        v0, v1 = tl.split(tl.reshape(v, [BLOCK_M, D // 2, 2]))
        tl.store(V + rows.to(tl.int64)[:, None] * (D // 2) + pairs[None, :], _e4m3_pair(v0, v1), mask=live[:, None])


def pack_fp8_qkv(layer, qkv: torch.Tensor, positions: torch.Tensor, forward_batch):
    backend, norm, rope, d = get_attn_backend(), layer._fused_qk_norm, layer.rotary_emb, layer.head_dim
    # Direct packing bypasses norm module hooks and any fused-op backend.
    if not (
        forward_batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY)
        and _is_plain_fa3(backend, forward_batch)
        and backend.kv_cache_dtype == FP8 and backend.kv_cache_dtype_str != "auto"
        and layer.attn.k_scale is None and layer.attn.v_scale is None
        and type(norm) is FusedQKNorm and get_fused_op_backend() is None
        and not (norm.is_torch_compile or norm._forward_hooks or norm._forward_pre_hooks or qkv.requires_grad)
        and d in (32, 64, 128, 256) and qkv.dtype == torch.bfloat16 and qkv.dim() == 2 and qkv.stride(-1) == 1
        and (rope is None or (positions.is_contiguous() and rope.cos_sin_cache.is_contiguous()
                              and rope.cos_sin_cache.dtype == torch.float32 and rope.cos_sin_cache.shape[-1] == d))
    ):
        return None
    t, hq, hkv = qkv.shape[0], layer.num_heads, layer.num_kv_heads
    q, k = qkv.new_empty((t, hq * d), dtype=FP8), qkv.new_empty((t, hkv * d), dtype=FP8)
    v = torch.empty_like(k)
    n_qk, n_v = t * (hq + hkv), t * hkv
    block, warps = _triton_config(n_qk)
    qk_blocks = triton.cdiv(n_qk, block)
    _fp8_qkv_kernel[(qk_blocks + triton.cdiv(n_v, block),)](
        qkv, q.view(torch.uint16), k.view(torch.uint16), v.view(torch.uint16),
        qkv if rope is None else positions, qkv if rope is None else rope.cos_sin_cache,
        norm._eps, qkv.stride(0), n_qk, n_v, qk_blocks,
        HQ=hq, HKV=hkv, D=d, BLOCK_M=block, ROPE=rope is not None, num_warps=warps,
    )
    return q, k, v


@triton.jit
def _copy_kv_rows(
    K, V, PAGES, LENS, START, OUT_K, OUT_V, page_stride, row_stride,
    WIDTH: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_W: tl.constexpr,
):
    b = tl.program_id(1)
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    live = t < tl.load(LENS + b)
    src = tl.load(PAGES + b.to(tl.int64) * page_stride + t, mask=live, other=0).to(tl.int64) * row_stride
    dst = (tl.load(START + b) + t).to(tl.int64) * WIDTH
    col = tl.arange(0, BLOCK_W)
    keep = live[:, None] & (col < WIDTH)[None, :]
    tl.store(OUT_K + dst[:, None] + col[None, :], tl.load(K + src[:, None] + col[None, :], mask=keep), mask=keep)
    tl.store(OUT_V + dst[:, None] + col[None, :], tl.load(V + src[:, None] + col[None, :], mask=keep), mask=keep)


def _hopper_sms(index: int) -> int:
    if index not in _HOPPER_SMS:
        gpu = torch.cuda.get_device_properties(index)
        _HOPPER_SMS[index] = gpu.multi_processor_count if gpu.major == 9 else 0
    return _HOPPER_SMS[index]


def _passes(tiles, wave):
    return -(-tiles // wave) if tiles > wave else 1 / (wave // tiles)


def extend_fa3_waves(backend, q, k, v, layer, forward_batch, save_kv_cache: bool, extra_kw: dict):
    rows, lens, meta = forward_batch.extend_seq_lens_cpu, forward_batch.seq_lens_cpu, backend.forward_metadata
    if not (
        forward_batch.forward_mode == ForwardMode.EXTEND and not extra_kw
        and rows is not None and lens is not None and meta is not None and _is_plain_fa3(backend, forward_batch)
        and (layer.sliding_window_size is None or layer.sliding_window_size <= -1)
        and not (layer.is_cross_attention or layer.attn_type != AttentionType.DECODER)
        and meta.image_token_ranges is None
        and (backend.local_attn_builder is None or not backend.local_attn_builder.applies(layer, meta))
        and not (getattr(forward_batch, "mha_return_lse", False) or torch.cuda.is_current_stream_capturing())
    ):
        return None
    heads, out_w = layer.tp_k_head_num, layer.tp_q_head_num * layer.v_head_dim
    # FA3 packs query heads sharing a KV head into one tile.
    per = max(1, (192 if layer.head_dim <= 96 else 128) * heads // layer.tp_q_head_num)
    cuts = backend.num_splits == 0 and sum(rows) == q.shape[0]
    has_descale = backend.kv_cache_dtype_str != "auto" and layer.head_dim <= 256 and layer.k_scale is not None
    top_r = max(rows, default=0)
    if top_r <= per or top_r < MIN_ROWS_PER_KEY and (has_descale or not cuts or layer.head_dim > 96):
        return None
    rows, lens = list(rows), lens.tolist() if isinstance(lens, torch.Tensor) else list(lens)
    page_table, cache_seqlens = meta.page_table, meta.cache_seqlens_int32
    cu_q, cu_k, max_q = meta.cu_seqlens_q, meta.cu_seqlens_k, meta.max_seq_len_q
    wave = _hopper_sms(q.device.index) // heads
    if wave < 2 or not len(rows) == len(lens) == cache_seqlens.shape[0] == page_table.shape[0]:
        return None
    key_cache, value_cache = backend.get_paged_mha_kv_cache(layer)
    total_k = sum(lens)
    can_copy = (
        backend.page_size == 1 and key_cache.dtype == value_cache.dtype == FP8
        and value_cache.shape == key_cache.shape and key_cache.stride() == value_cache.stride()
        and key_cache.dim() == 4 and key_cache.shape[1] == 1 and key_cache.stride()[2:] == (key_cache.shape[3], 1)
        and cu_k is not None and cu_k.shape[0] == len(rows) + 1
    )
    # Prefix reuse or enough causal work can amortize the KV copy.
    copy_prefix = can_copy and top_r >= MIN_ROWS_PER_KEY and sum(r * (n - r) for r, n in zip(rows, lens)) >= MIN_ROWS_PER_KEY * total_k
    tiles = [-(-r // per) for r in rows]
    total = sum(tiles)
    whole = total // wave * wave or wave // -(-wave // total)
    head = total - whole
    if copy_prefix:
        least = lens[0] if len(rows) == 1 and total >= 2 and 4 * rows[0] <= lens[0] and 0 < rows[0] - whole * per < rows[0] else 0
    else:
        least = 0 if has_descale or layer.head_dim > 96 else min(n - r for r, n in zip(rows, lens))
    # KV splits fill a partial wave's idle SMs; CALL_COST_KEYS prices the second launch.
    two = cuts and head > 0 and (_passes(head, wave) + _passes(whole, wave)) * max(lens) + CALL_COST_KEYS < _passes(total, wave) * least
    copy_area = not (copy_prefix or two or has_descale) and can_copy and cuts and layer.head_dim <= 96 and (
        sum(r * (n - r / 2) for r, n in zip(rows, lens)) >= max(MIN_AREA, MIN_AREA_PER_KEY * total_k)
    )
    use_copy = copy_prefix or copy_area
    if not (use_copy or two):
        return None
    if k is not None:
        assert v is not None
        if save_kv_cache:
            loc = KVWriteLoc.for_layer(forward_batch, layer, swa_loc=meta.swa_out_cache_loc)
            backend.token_to_kv_pool.set_kv_buffer(layer, loc, k, v, layer.k_scale, layer.v_scale)
    q_out, _, _, kd, vd = backend.prepare_paged_mha_query(
        q, None, None, layer, logical_batch_size=forward_batch.batch_size, kv_head_num=heads, is_prefill=True
    )
    raw = getattr(forward_batch, "_attn_output", None)
    out = None if raw is None else raw.view(-1, layer.tp_q_head_num, layer.v_head_dim)
    q_in = q_out.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
    fa_kw = {} if kd is None else {"k_descale": kd, "v_descale": vd}
    if use_copy:
        width = key_cache.shape[2] * key_cache.shape[3]
        k_buf = key_cache.new_empty((total_k, *key_cache.shape[2:]))
        v_buf = torch.empty_like(k_buf)
        _copy_kv_rows[(triton.cdiv(max(lens), 64), len(lens))](
            key_cache, value_cache, page_table, cache_seqlens, cu_k, k_buf, v_buf,
            page_table.stride(0), key_cache.stride(0), WIDTH=width, BLOCK_T=64, BLOCK_W=triton.next_power_of_2(width), num_warps=4,
        )

    def attend(lo, hi, a, b, seqlens, sub_q, mq, splits, sub_k=cu_k, mk=0):
        dst = None if out is None else out[lo:hi]
        common = dict(q=q_in[lo:hi], cu_seqlens_q=sub_q, max_seqlen_q=mq, softmax_scale=layer.scaling,
                      causal=True, softcap=layer.logit_cap, num_splits=splits, out=dst, ver=3, **fa_kw)
        if use_copy:
            part = flash_attn_varlen_func(k=k_buf, v=v_buf, cu_seqlens_k=sub_k, max_seqlen_k=mk, **common)
        else:
            part = flash_attn_with_kvcache(k_cache=key_cache, v_cache=value_cache, page_table=page_table[a:b], cache_seqlens=seqlens, **common)
        if dst is not None and part.data_ptr() != dst.data_ptr():
            dst.copy_(part)
        return part

    if not two:
        return attend(0, q_in.shape[0], 0, len(rows), cache_seqlens, cu_q, max_q, backend.num_splits, cu_k, max(lens)).view(-1, out_w)
    i, left = 0, head
    while left > tiles[i]:
        left -= tiles[i]
        i += 1
    first = rows[0] - whole * per if use_copy else min(rows[i], left * per)
    cut, j, rest = sum(rows[:i]) + first, i + (first == rows[i]), rows[i] - first
    tail = attend(cut, q_in.shape[0], j, len(rows), cache_seqlens[j:], cu_q[j:].clamp(min=cut) - cut,
                  max([rest] + rows[i + 1 :]), max(1, wave // whole), cu_k, lens[0])
    # FA3 right-aligns causal queries. Trim the split request's KV length by
    # its trailing query count for the leading segment.
    ends = cu_q[: i + 2].clamp(max=cut)
    spill = attend(0, cut, 0, i + 1, cache_seqlens[: i + 1] - (cu_q[1 : i + 2] - ends[1:]), ends,
                   max(rows[:i] + [first]), max(1, wave // head), (cu_k - rest).clamp(min=0) if use_copy else cu_k, lens[0] - rest)
    return (torch.cat((spill, tail)) if out is None else out).view(-1, out_w)
