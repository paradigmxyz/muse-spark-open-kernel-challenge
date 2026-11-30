"""DFlash target-verify attention for Muse Spark on sm_90, hooked after qkv_proj in MuseSpark1xAttention.

Runs QK norm, RoPE, FP8 KV write, paged FP8 attention and the gated output norm in one kernel; unsupported cases fall back to stock.
"""

from __future__ import annotations

import logging

import torch

from sglang.kernels.ops.attention import muse_spark_verify_attn_sm90
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

logger = logging.getLogger(__name__)

Q_LEN, HQ, HKV, HD, QKV_W = 8, 16, 2, 64, 2304
# Largest batch whose split-KV workspace fits the buffer setup() preallocates, so no launch
# (including one under CUDA graph capture) has to grow it; larger batches take the stock path.
MAX_B = muse_spark_verify_attn_sm90.WORKSPACE_MIN_ROWS // (
    (HKV // 2)
    * muse_spark_verify_attn_sm90.MAX_WS_COPIES
    * Q_LEN
    * muse_spark_verify_attn_sm90.Q_HEADS_PER_PAIR
)
EPS = 1e-5
# The kernel merges split-KV partials in FP32 scaled by 2^logit (log2 units, clamped
# at 2^126), so it needs |logit| <= 88: then up to 2^24 keys of FP8 V (|v| <= 448) keep
# the sums below FP32 max, and lsum below 2^126, where __fdividef returns 0.
# Weightless QK norm keeps |q|, |k| <= sqrt(HD) before the BF16 and FP8 casts,
# which add at most a factor (1 + 2^-4) * (1 + 2^-5).
MAX_LOGIT_LOG2 = 88.0
MAX_QK_SCALE = MAX_LOGIT_LOG2 / (
    HD * ((1 + 2**-4) * (1 + 2**-5)) ** 2 * HD**-0.5 * muse_spark_verify_attn_sm90.LOG2E
)
# Keeps the FP32 log2 multiplier (scale * HD**-0.5 * LOG2E) a normal, nonzero float.
MIN_QK_SCALE = 2.0**-120

_AV = []
_ONES = {}


def _pool_kind(pool):
    def plain(p):
        return (
            type(p) is MHATokenToKVPool
            and not p.is_quantized_kv_cache
            and not p.use_hnd
            and p.kv_cache_layout == "nhd"
            and p.page_size == 1
        )

    if type(pool) is SWAKVPool and plain(pool.swa_kv_pool) and plain(pool.full_kv_pool):
        return "swa"
    if plain(pool):
        return "mha"
    return None


def supports(attn, positions, qkv, forward_batch, *, backend, pool, cp) -> bool:
    if not _AV or cp:
        return False
    if not forward_batch.forward_mode.is_target_verify():
        return False
    if (
        type(backend).__name__ != "FlashAttentionBackend"
        # FA4 keeps the verify query in BF16; this kernel casts it to FP8 as FA3 does.
        or backend.fa_impl_ver != 3
        or backend.use_mla
        or backend.topk > 1
        or backend.fa_skip_kv_cache
        # The kernel reads out_cache_loc and the page table as physical pool rows.
        or backend.kv_index_translator.is_translating
    ):
        return False
    if backend.speculative_num_draft_tokens != Q_LEN or backend.page_size != 1:
        return False
    spec = forward_batch.spec_info
    if spec is not None and spec.ragged_verify_layout is not None:
        return False
    if forward_batch.dcp_kv_mask is not None:
        return False
    if not (attn.use_qk_norm and attn.use_o_gate and attn.use_o_norm):
        return False
    if (
        attn.num_heads != HQ
        or attn.num_kv_heads != HKV
        or attn.head_dim != HD
        or attn.norm_eps != EPS
        # The kernel masks with -inf before scaling, so the scale must be positive and
        # stay nonzero in FP32; larger scales could overflow the FP32 split merge.
        # The chained comparison is False for NaN.
        or not (MIN_QK_SCALE <= float(attn.scale_query_by) <= MAX_QK_SCALE)
    ):
        return False
    ra = attn.attn
    if ra.k_scale is not None or ra.v_scale is not None or ra.is_cross_attention:
        return False
    if (
        attn.rotary_emb is not None
        and type(attn.rotary_emb).__name__ != "RotaryEmbedding"
    ):
        return False
    if (
        qkv.dtype != torch.bfloat16
        or not qkv.is_cuda
        or not qkv.is_contiguous()
        or qkv.dim() != 2
    ):
        return False
    T = qkv.shape[0]
    if qkv.shape[1] != QKV_W or T % Q_LEN:
        return False
    if not 1 <= T // Q_LEN <= MAX_B:
        # Above MAX_B the kernel would need a larger workspace; FA3 handles the batch.
        return False
    if pool.dtype != torch.float8_e4m3fn or _pool_kind(pool) is None:
        return False
    md = backend.forward_metadata
    if md is None or md.page_table is None or md.cache_seqlens_int32 is None:
        return False
    theta = float(attn.rotary_emb.base) if attn.rotary_emb is not None else 0.0
    if (
        torch.cuda.is_current_stream_capturing()
        and (theta, str(qkv.device), HD // 2) not in _AV[0]._INV_FREQ
    ):
        return False
    if (
        md.cache_seqlens_int32.shape[0] != T // Q_LEN
        or md.page_table.shape[0] != T // Q_LEN
    ):
        return False
    return True


def _write_target(layer_id, sliding, forward_batch, backend, pool):
    md = backend.forward_metadata
    loc = forward_batch.out_cache_loc
    page_table = md.page_table
    if _pool_kind(pool) == "swa":
        _, is_swa = pool.layers_mapping[layer_id]
        if is_swa:
            loc = md.swa_out_cache_loc
            if loc is None:
                raise RuntimeError(
                    "verify attention: SWA layer without swa_out_cache_loc"
                )
    if sliding and backend.use_sliding_window_kv_pool:
        page_table = md.swa_page_table
        if page_table is None:
            page_table = pool.translate_loc_from_full_to_swa(md.page_table).to(
                torch.int32
            )
    return loc, page_table


def run(attn, positions, qkv, forward_batch, *, backend, pool, cp):
    av = _AV[0]
    T = qkv.shape[0]
    B = T // Q_LEN
    ra = attn.attn
    layer_id = ra.layer_id
    sliding = ra.sliding_window_size is not None and ra.sliding_window_size > -1
    loc, page_table = _write_target(layer_id, sliding, forward_batch, backend, pool)
    loc = loc[:T]
    if loc.dtype != torch.int64:
        loc = loc.to(torch.int64)
    if page_table.dtype != torch.int32 or not page_table.is_contiguous():
        page_table = page_table.to(torch.int32).contiguous()
    k_cache = pool.get_key_buffer(layer_id)
    v_cache = pool.get_value_buffer(layer_id)
    seq_lens = (
        (backend.forward_metadata.cache_seqlens_int32 - Q_LEN)
        .to(torch.int32)
        .contiguous()
    )
    ones = _ONES[str(qkv.device)]
    theta = float(attn.rotary_emb.base) if attn.rotary_emb is not None else 0.0
    data = {
        "qkv": qkv,
        "seq_lens": seq_lens,
        "cache_loc": loc.contiguous(),
        "k_cache": k_cache,
        "v_cache": v_cache,
        "page_table": page_table,
        "k_scale": ones,
        "v_scale": ones,
        "config": {
            "batch": B,
            "q_len": Q_LEN,
            "num_q_heads": HQ,
            "num_kv_heads": HKV,
            "head_dim": HD,
            "page_size": 1,
            "window": int(ra.sliding_window_size) + 1 if sliding else 0,
            "rope_theta": theta,
            "qk_scale_factor": float(attn.scale_query_by),
            "sm_scale": HD**-0.5,
            "kv_scale": 1.0,
        },
    }
    return av._launch(data).view(T, HQ * HD)


def _reference(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    q_in, k_in, v_in, gate = (
        data["qkv"].float().split([HQ * HD, HKV * HD, HKV * HD, HQ * HD], -1)
    )
    pos = data["seq_lens"].long()[:, None] + torch.arange(L, device=q_in.device)

    def rms(x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)

    def rope(x, theta):
        inv = 1.0 / (theta ** (torch.arange(0, HD, 2, device=x.device).float() / HD))
        ang = pos.float()[..., None] * inv
        cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
        ev, od = x[..., 0::2], x[..., 1::2]
        return torch.stack([ev * cos - od * sin, ev * sin + od * cos], -1).flatten(-2)

    q = rms(q_in.view(B, L, HQ, HD))
    k = rms(k_in.view(B, L, HKV, HD))
    if cfg["rope_theta"]:
        q, k = rope(q, cfg["rope_theta"]), rope(k, cfg["rope_theta"])
    q = q.to(torch.float8_e4m3fn).float()
    kc = data["k_cache"].view(-1, HKV, HD).clone()
    vc = data["v_cache"].view(-1, HKV, HD).clone()
    slots = data["cache_loc"].view(B, L)
    kc[slots] = k.to(torch.float8_e4m3fn)
    vc[slots] = v_in.view(B, L, HKV, HD).to(torch.float8_e4m3fn)
    out = torch.empty((B, L, HQ, HD), device=q.device)
    table = data["page_table"].long()
    for b in range(B):
        n = int(pos[b, -1]) + 1
        rows = table[b, :n]
        keys, vals = kc[rows].float(), vc[rows].float()
        t = torch.arange(n, device=q.device)
        vis = t[None, :] <= pos[b][:, None]
        if cfg["window"]:
            vis &= t[None, :] > pos[b][:, None] - cfg["window"]
        att = torch.einsum("lkgd,skd->lkgs", q[b].view(L, HKV, HQ // HKV, HD), keys)
        att = att * cfg["sm_scale"] * cfg["qk_scale_factor"]
        att = att.masked_fill(~vis[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(L, HQ, HD)
    out = rms(out) * torch.sigmoid(gate.view(B, L, HQ, HD))
    return out.reshape(B * L, HQ * HD), kc, vc


def _selftest(av, dev):
    g = torch.Generator(device=dev).manual_seed(7)
    for B, window, theta, ctx in (
        (2, 2048, 500000.0, 3000),
        (5, 0, 0.0, 700),
        (3, 2048, 500000.0, 100),
    ):
        npages = B * (ctx + Q_LEN) + 64
        kc = (torch.randn((npages, HKV, HD), generator=g, device=dev)).to(
            torch.float8_e4m3fn
        )
        vc = (torch.randn((npages, HKV, HD), generator=g, device=dev)).to(
            torch.float8_e4m3fn
        )
        perm = (
            torch.randperm(npages - 1, generator=g, device=dev)[: B * (ctx + Q_LEN)] + 1
        )
        table = torch.zeros((B, ctx + Q_LEN + 64), dtype=torch.int32, device=dev)
        table[:, : ctx + Q_LEN] = perm.view(B, ctx + Q_LEN).to(torch.int32)
        seq = torch.randint(ctx // 2, ctx + 1, (B,), generator=g, device=dev).to(
            torch.int32
        )
        loc = (
            torch.stack([table[b, seq[b] : seq[b] + Q_LEN] for b in range(B)])
            .reshape(-1)
            .to(torch.int64)
        )
        qkv = torch.randn((B * Q_LEN, QKV_W), generator=g, device=dev).to(
            torch.bfloat16
        )
        data = {
            "qkv": qkv,
            "seq_lens": seq,
            "cache_loc": loc,
            "k_cache": kc,
            "v_cache": vc,
            "page_table": table,
            "k_scale": _ONES[str(dev)],
            "v_scale": _ONES[str(dev)],
            "config": {
                "batch": B,
                "q_len": Q_LEN,
                "num_q_heads": HQ,
                "num_kv_heads": HKV,
                "head_dim": HD,
                "page_size": 1,
                "window": window,
                "rope_theta": theta,
                "qk_scale_factor": 5.4730064863875,
                "sm_scale": HD**-0.5,
                "kv_scale": 1.0,
            },
        }
        ref, rk, rv = _reference(data)
        out = av._launch(data).view(B * Q_LEN, HQ * HD).float()
        err = float((out - ref).norm() / ref.norm())
        kerr = float(
            (kc[loc].float() - rk[loc].float()).norm() / rk[loc].float().norm()
        )
        if not (err < 0.05 and kerr < 0.08):
            raise RuntimeError(
                f"verify attention self-test B={B} window={window}: out err {err:.3e}, kv err {kerr:.3e}"
            )
        logger.info(
            "verify attention: self-test B=%d window=%d ok (err %.2e, kv %.2e)",
            B,
            window,
            err,
            kerr,
        )


def setup() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("verify attention needs an sm_90 GPU")
    dev = torch.device("cuda", torch.cuda.current_device())
    muse_spark_verify_attn_sm90._module()
    muse_spark_verify_attn_sm90._workspace(
        muse_spark_verify_attn_sm90.WORKSPACE_MIN_ROWS, dev
    )
    _ONES[str(dev)] = torch.ones((1,), dtype=torch.float32, device=dev)
    _selftest(muse_spark_verify_attn_sm90, dev)
    _AV[:] = [muse_spark_verify_attn_sm90]
