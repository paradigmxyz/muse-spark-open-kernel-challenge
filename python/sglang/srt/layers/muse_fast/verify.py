
from __future__ import annotations

from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl

from sglang.srt.layers.muse_fast.ops import ar2, glue
from sglang.srt.layers.muse_fast.ops.attn_verify import PAGE_SIZES, attn_verify
from sglang.srt.layers.muse_fast.ops.gemm import gemm, pool_router
from sglang.srt.layers.muse_fast.ops.moe import moe
from sglang.srt.layers.muse_fast.weights import model_weights

MAX_B = 32


class _Ctx(msgspec.Struct):

    comm: object
    pool: object
    md: object
    positions: torch.Tensor
    full_loc: torch.Tensor
    swa_loc: torch.Tensor
    n_valid: Optional[torch.Tensor]
    fb: object
    page_size: int


def supported(fb) -> bool:
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
    from sglang.srt.runtime_context import get_memory
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    if not fb.forward_mode.is_target_verify() or is_dp_attention_enabled() or get_global_experts_capturer() is not None:
        return False
    if get_memory().enable_unified_memory:
        return False
    t = fb.positions.shape[0]
    be = get_attn_backend()
    if not (t % 8 == 0 and 1 <= t // 8 <= MAX_B and fb.batch_size == t // 8 and isinstance(be, FlashAttentionBackend)):
        return False
    md = be.forward_metadata
    return (
        be.page_size in PAGE_SIZES
        and md is not None
        and md.page_table is not None
        and (not be.use_sliding_window_kv_pool or md.swa_page_table is not None)
        and get_token_to_kv_pool().dtype == torch.float8_e4m3fn
    )


def forward(lm, input_ids, positions, fb, input_embeds=None):
    from sglang.srt.layers.muse_fast.comm import MuseComm
    from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
    from sglang.srt.runtime_context import get_forward

    if lm._mf is None and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("muse_fast verify: run one eager forward before graph capture")
    mw = model_weights(lm)
    be = get_attn_backend()
    md = be.forward_metadata
    nv = fb.num_token_non_padded
    nv = nv.view(1) if isinstance(nv, torch.Tensor) and nv.dtype == torch.int32 and nv.numel() == 1 else None
    ctx = _Ctx(comm=MuseComm.get(), pool=get_token_to_kv_pool(), md=md, positions=positions, full_loc=fb.out_cache_loc,
               swa_loc=md.swa_out_cache_loc, n_valid=nv, fb=fb, page_size=be.page_size)
    hidden = _embed(lm, input_ids) if input_embeds is None else input_embeds
    get_forward().set("sp_active", False)
    stream = hidden.to(lm.residual_dtype)
    x = lm.layers[0].self_attn_input_norm(stream)
    aux = []
    for lw in mw.layers:
        stream, x = _layer(mw, lw, stream, x, ctx)
        if lw.idx in lm.layers_to_capture:
            aux.append(_aux_cast(stream))
    hidden = lm.norm(stream.to(lm.operator_dtype)).to(lm.operator_dtype)
    return (hidden, aux) if aux else hidden


def _embed(lm, input_ids):
    hidden = lm.embed_tokens(input_ids)
    return hidden if lm.embed_norm is None else lm.embed_norm(hidden)


def _layer(mw, lw, stream, x, ctx):
    a = _o_all_reduce(lw, _attention(lw, _qkv(lw, x), ctx), ctx)
    stream, h, h32 = glue.boundary_attn(stream, a, lw.attn_alpha, lw.attn_beta, lw.w_pre_ffn, x.shape[0] <= 8,
                                        s_out=stream)
    ids, tw, pn = _pool_route(mw, lw, h, h32, ctx)
    u = _unpool(mw, lw, _experts_all_reduce(mw, lw, pn, ids, tw, ctx), ctx)
    stream, x = glue.boundary_ffn(stream, u, lw.w_post_ffn, lw.ffn_alpha, lw.ffn_beta, lw.w_next, s_out=stream)
    return stream, x


@triton.jit
def _cast_bf16_kernel(src, dst, n, BLOCK: tl.constexpr):
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(dst + offs, tl.load(src + offs, mask=m).to(tl.bfloat16), mask=m)


def _aux_cast(stream):
    out = torch.empty(stream.shape, dtype=torch.bfloat16, device=stream.device)
    n = stream.numel()
    _cast_bf16_kernel[(triton.cdiv(n, 4096),)](stream, out, n, BLOCK=4096, launch_pdl=True)
    return out


def _qkv(lw, x):
    return gemm(x, lw.qkv_w)


def _attention(lw, qkv, ctx):
    md = ctx.md
    pt, loc = (md.swa_page_table, ctx.swa_loc) if lw.sliding else (md.page_table, ctx.full_loc)
    k_cache, v_cache = ctx.pool.get_key_buffer(lw.idx), ctx.pool.get_value_buffer(lw.idx)
    return attn_verify(qkv, k_cache, v_cache, pt, md.cache_seqlens_int32, loc, ctx.positions, lw.sliding, lw.cos_sin,
                       scale=lw.scaling, page_size=ctx.page_size)


def _o_all_reduce(lw, y, ctx):
    return ctx.comm.all_reduce(gemm(y, lw.o_w, out=ctx.comm.ar_input(y.shape[0], lw.o_w.shape[0])))


def _pool_route(mw, lw, h, h32, ctx):
    r, comm = mw.rank, ctx.comm
    if h32 is not None:
        p = comm.all_gather_cols(gemm(h, lw.pool_cat[512 * r : 512 * (r + 1)]))
        logits = glue.router_fp32(h32, lw.router_w, x_early=True)
    else:
        n_pool = lw.pool_cat.shape[0] - 512
        ps, logits = pool_router(h, lw.pool_cat, 512, 256, rows=(512 * r, n_pool, n_pool + 256))
        p = comm.all_gather_cols(ps)
    return glue.route(logits, lw.router_bias, p, lw.w_pre_exp, logits_early=h32 is None)


def _experts_all_reduce(mw, lw, pn, ids, tw, ctx):
    if lw.experts is not None:
        out = ctx.comm.ar_input(pn.shape[0], pn.shape[1])
        push = ar2.push_args(pn.shape[0])
        part = moe(pn, ids, tw, mw.local_start, lw.experts, lw.post_w, out=out, n_valid=ctx.n_valid, verify=True,
                   ar2=push)
        if push is not None:
            return ar2.reduce(pn.shape[0])
    else:
        ex = lw.layer.mlp.experts
        part = ex(pn, tw, ids, ex.post_expert_norm)
    return ctx.comm.all_reduce(part)


def _unpool(mw, lw, m, ctx):
    r = mw.rank
    return ctx.comm.all_gather_cols(gemm(m, lw.unpool_w[1024 * r : 1024 * (r + 1)]))
