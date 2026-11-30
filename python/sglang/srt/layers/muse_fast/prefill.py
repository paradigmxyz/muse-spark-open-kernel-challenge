
from __future__ import annotations

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.muse_fast import spx
from sglang.srt.layers.muse_fast.comm import MuseComm
from sglang.srt.layers.muse_fast.ops import attn_prefill as ap
from sglang.srt.layers.muse_fast.ops import gemm as gm
from sglang.srt.layers.muse_fast.ops import glue
from sglang.srt.layers.muse_fast.ops import spx as spx_ops
from sglang.srt.layers.muse_fast.ops.moe import moe
from sglang.srt.layers.muse_fast.weights import model_weights
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import eager_on_graph
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import is_in_breakable_cuda_graph
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.runtime_context import get_forward, get_memory
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

BF16, F32 = torch.bfloat16, torch.float32
SP_FLOOR = 64


def supported(fb) -> bool:
    return (
        fb.forward_mode == ForwardMode.EXTEND
        and not layernorm_sp.runs_sp(fb.forward_mode)
        and not is_dp_attention_enabled()
        and get_global_experts_capturer() is None
        and not get_memory().enable_unified_memory
        and fb.extend_seq_lens_cpu is not None
        and fb.extend_prefix_lens_cpu is not None
        and isinstance(get_attn_backend(), FlashAttentionBackend)
        and get_token_to_kv_pool().dtype == torch.float8_e4m3fn
        and fb.positions.shape[0] <= MuseComm.get().t_max
    )


def _attn_impl(lw, qkv, out, fb, owner=None):
    n = fb.global_num_token_non_padded_cpu
    be = get_attn_backend()
    md = be.forward_metadata
    k, v = get_token_to_kv_pool().get_kv_buffer(lw.idx)
    pt, loc = (md.swa_page_table, md.swa_out_cache_loc) if lw.sliding else (md.page_table, fb.out_cache_loc)
    csl, cu, el, pl = md.cache_seqlens_int32, md.cu_seqlens_q, fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu
    pn = len(el)
    plan = ap.get_plan(cu[: pn + 1], csl[:pn], lw.sliding, el, pl, qkv.device) if owner else None
    local = out
    if owner is not None and plan is None:
        local = torch.empty((n, 1024), dtype=BF16, device=qkv.device)
    if plan is not None:
        ap.attn_prefill_planned(qkv[:n], k, v, pt[:pn], loc[:n], fb.positions[:n], lw.cos_sin, plan, out=out,
                                scale=lw.scaling, norm_rows=qkv.shape[0], page_size=be.page_size, owner=owner)
    else:
        ap.attn_prefill(qkv[:n], k, v, pt[:pn], csl[:pn], cu[: pn + 1], loc[:n], fb.positions[:n], lw.sliding,
                        lw.cos_sin, el, pl, out=local, scale=lw.scaling, norm_rows=qkv.shape[0],
                        page_size=be.page_size)
    if owner is None:
        if n < out.shape[0]:
            out[n:].zero_()
    elif local is not out:
        spx_ops.scatter(local, 0, n, owner[0], owner[1], owner[2], out)


@eager_on_graph
def _attn_break(lw, qkv, out):
    _attn_impl(lw, qkv, out, get_tc_piecewise_forward_context().forward_batch)


@eager_on_graph(capture_stub=lambda *a, **k: None)
def _spx_attn_break(lw, qkv, layer_pos, next_idx, S):
    spx.attention_owners(_attn_impl, lw, qkv, get_tc_piecewise_forward_context().forward_batch, layer_pos, next_idx, S)


@eager_on_graph(capture_stub=lambda *a, **k: None)
def _spx_begin_break(first_idx):
    spx.begin(first_idx)


def _spx_attention(lw, qkv, fb, layer_pos, next_idx, S):
    if is_in_breakable_cuda_graph():
        _spx_attn_break(lw, qkv, layer_pos, next_idx, S)
    else:
        spx.attention_owners(_attn_impl, lw, qkv, fb, layer_pos, next_idx, S)


def _spx_begin(first_idx):
    if is_in_breakable_cuda_graph():
        _spx_begin_break(first_idx)
    else:
        spx.begin(first_idx)


def _attention(lw, qkv, fb):
    out = torch.empty((qkv.shape[0], 1024), dtype=BF16, device=qkv.device)
    if is_in_breakable_cuda_graph():
        _attn_break(lw, qkv, out)
    else:
        _attn_impl(lw, qkv, out, fb)
    return out


def _route(lw, h, h32):
    if h32 is None:
        p, lg = gm.pool_router(h, lw.pool_cat, 4096, 256)
    else:
        p = gm.gemm(h, lw.pool_cat[:4096])
        lg = glue.router_fp32(h32, lw.router_w, x_early=True)
    return glue.route(lg, lw.router_bias, p, lw.w_pre_exp)


def _experts(lw, pn, ids, tw, local_start, nv, out=None):
    if lw.experts is None:
        ex = lw.layer.mlp.experts
        y = ex(pn, tw, ids, ex.post_expert_norm)
        return y if out is None else out.copy_(y)
    return moe(pn, ids, tw, local_start, lw.experts, lw.post_w, out=out, n_valid=nv)


def _n_valid(fb, T, dev):
    nv = fb.num_token_non_padded if fb.num_token_non_padded is not None else fb.global_num_token_non_padded
    return nv if nv is not None else torch.full((1,), T, dtype=torch.int32, device=dev)


def forward(lm, input_ids, positions, fb, input_embeds=None):
    if input_embeds is None:
        hidden = lm.embed_tokens(input_ids)
        hidden = hidden if lm.embed_norm is None else lm.embed_norm(hidden)
    else:
        hidden = input_embeds
    T = hidden.shape[0]
    get_forward().set("sp_active", False)
    if T == 0:
        aux = [hidden] * len(lm.layers_to_capture)
        return (hidden, aux) if aux else hidden
    mw = model_weights(lm)
    comm = MuseComm.get()
    nv = _n_valid(fb, T, hidden.device)
    run = _forward_sp if T >= max(SP_FLOOR, envs.SGLANG_MUSE_FAST_SP_MIN_TOKENS.get()) else _forward_rep
    hidden, aux = run(lm, mw, comm, fb, hidden, nv)
    return (hidden, aux) if aux else hidden


def _final_norm(lm, stream):
    return lm.norm(stream.to(lm.operator_dtype)).to(lm.operator_dtype)


def _forward_rep(lm, mw, comm, fb, hidden, nv):
    T = hidden.shape[0]
    stream = hidden.to(F32)
    x = lm.layers[0].self_attn_input_norm(stream)
    aux = []
    for lw in mw.layers:
        qkv = gm.gemm(x, lw.qkv_w)
        a = comm.all_reduce(gm.gemm(_attention(lw, qkv, fb), lw.o_w))
        stream, h, h32 = glue.boundary_attn(stream, a, lw.attn_alpha, lw.attn_beta, lw.w_pre_ffn, T <= 8, s_out=stream)
        ids, tw, pn = _route(lw, h, h32)
        y = _experts(lw, pn, ids, tw, mw.local_start, nv)
        u = gm.gemm(comm.all_reduce(y), lw.unpool_w)
        stream, x = glue.boundary_ffn(stream, u, lw.w_post_ffn, lw.ffn_alpha, lw.ffn_beta, lw.w_next, s_out=stream)
        if lw.idx in lm.layers_to_capture:
            aux.append(stream.to(BF16))
    return _final_norm(lm, stream), aux


def _gather(comm, x, T):
    return comm.all_gather_tokens(x)[:T].clone()


def _moe_sp(lw, comm, local_start, pn, ids, tw, nv, Tp):
    pg = comm.all_gather_tokens(pn)
    ig = comm.all_gather_tokens(ids.view(BF16), out=comm.agb.view(BF16, (Tp, 16))).view(torch.int32)
    tg = comm.all_gather_tokens(tw.view(BF16), out=comm.agb.view(BF16, (Tp, 16), Tp * 32)).view(F32)
    y = _experts(lw, pg, ig, tg, local_start, nv, out=comm.rs_input(Tp, 4096))
    return comm.reduce_scatter_tokens(y)


def _forward_sp(lm, mw, comm, fb, hidden, nv):
    T, W, r = hidden.shape[0], comm.world, comm.rank
    Tp = -(-T // W) * W
    S = Tp // W
    lo, hi = r * S, min((r + 1) * S, T)
    if hi - lo == S:
        stream = hidden[lo:hi].to(F32)
    else:
        stream = torch.zeros((S, hidden.shape[1]), dtype=F32, device=hidden.device)
        stream[: hi - lo] = hidden[lo:hi]
    x = lm.layers[0].self_attn_input_norm(stream)
    use_spx = spx.active(Tp)
    if use_spx:
        spx.x_buffer(S).copy_(x)
        _spx_begin(mw.layers[0].idx)
    else:
        a_in = comm.rs_input(Tp, 8192)
        if Tp > T:
            a_in[T:].zero_()
    aux = []
    for j, lw in enumerate(mw.layers):
        if use_spx:
            qkv = spx.qkv(lw, T, S)
            nxt = mw.layers[j + 1].idx if j + 1 < len(mw.layers) else None
            _spx_attention(lw, qkv, fb, j, nxt, S)
            a = spx.o_proj(j, S)
        else:
            qkv = gm.gemm(comm.all_gather_tokens(x)[:T], lw.qkv_w)
            gm.gemm(_attention(lw, qkv, fb), lw.o_w, out=a_in[:T])
            a = comm.reduce_scatter_tokens(a_in)
        stream, h, _ = glue.boundary_attn(stream, a, lw.attn_alpha, lw.attn_beta, lw.w_pre_ffn, False, s_out=stream,
                                          stock_rows=T)
        ids, tw, pn = _route(lw, h, None)
        u = gm.gemm(_moe_sp(lw, comm, mw.local_start, pn, ids, tw, nv, Tp), lw.unpool_w)
        x_out = spx.x_buffer(S) if use_spx and lw.w_next is not None else None
        stream, x = glue.boundary_ffn(stream, u, lw.w_post_ffn, lw.ffn_alpha, lw.ffn_beta, lw.w_next, s_out=stream,
                                      stock_rows=T, x_out=x_out)
        if lw.idx in lm.layers_to_capture:
            aux.append(_gather(comm, stream.to(BF16), T))
    return _gather(comm, _final_norm(lm, stream), T), aux
