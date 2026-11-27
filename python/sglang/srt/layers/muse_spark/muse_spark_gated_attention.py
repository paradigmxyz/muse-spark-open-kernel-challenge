"""Fused SM90 gated FP8 attention adapter for Muse Spark speculative verification."""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention.muse_spark_gated_fp8_attention import (
    create_gated_fp8_attention_workspace,
    gated_fp8_attention_forward,
    gated_fp8_attention_supported,
    gated_fp8_attention_tree_supported,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import (  # fmt: skip
    get_buffer,
    get_exec,
    get_platform,
    get_schedule,
    get_spec,
)


# fmt: off
def _backend_supported(b):
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend  # isort: skip
    if not isinstance(b, FlashAttentionBackend):
        return False
    p = b.token_to_kv_pool
    swa = type(p) is SWAKVPool
    return (all(type(x) is MHATokenToKVPool and (x.dtype, x.kv_cache_layout) == (torch.float8_e4m3fn, "nhd") for x in ((p.full_kv_pool, p.swa_kv_pool) if swa else (p,)))
        and (swa or not b.use_sliding_window_kv_pool) and (b.fa_impl_ver, b.kv_cache_dtype, b.attn_cp_size, b._kv_shard_pool) == (3, torch.float8_e4m3fn, 1, None)
        and not (b.use_mla or b.kv_cache_is_mxfp8 or b.kv_index_translator.is_translating))


class MuseSparkFusedGatedAttention:
    def __init__(self, module, *, q_len, workspace, tree_q_lens=()):
        s = self
        s._layer, s._head_dim, s._q_len, s._tree_q_lens = module.attn, module.head_dim, q_len, tree_q_lens or (q_len,)
        s._softmax_scale, s._eps, s._workspace, s._rope = module.scaling, module.norm_eps, workspace, module.rotary_emb
        s._sliding = s._layer.sliding_window_size > -1
        s._window = s._layer.sliding_window_size + 1 if s._sliding else 0
        s._checked_backend, s._backend_ok = None, False

    @classmethod
    def create(cls, m):
        spec, sc, ex = get_spec(), get_schedule(), get_exec()
        dcfg = ex.graph.cuda_graph_config.decode
        ql, mbs, rp = spec.speculative_num_draft_tokens, max(sc.max_running_requests or 0, dcfg.max_bs or 0, *(getattr(dcfg, "bs", None) or ())), m.rotary_emb
        sh = dict(num_q_heads=m.num_heads, num_kv_heads=m.num_kv_heads, head_dim=m.head_dim, page_size=sc.page_size)
        if not (envs.SGLANG_ENABLE_MUSE_SPARK_SM90_GATED_FP8_ATTENTION.get() and get_platform().is_sm90 and spec.speculative_algorithm is not None
                and ql is not None and mbs and not ex.overlap.enable_two_batch_overlap and m.use_qk_norm and m.use_o_norm and m.use_o_gate
                and (rp is None or (not rp.is_neox_style and rp.rotary_dim == m.head_dim)) and gated_fp8_attention_supported(**sh, q_len=ql)):
            return None
        from sglang.srt.speculative.dflash_tree_verify import tree_verify_max_nodes  # isort: skip
        dev = torch.device("cuda", torch.cuda.current_device())
        ws = get_buffer(f"muse_spark_gated_fp8_attention_{mbs}_{m.num_kv_heads}", lambda: create_gated_fp8_attention_workspace(max_batch=mbs, num_kv_heads=m.num_kv_heads, device=dev))
        return cls(m, q_len=ql, workspace=ws, tree_q_lens=tuple(q for q in sorted({ql, tree_verify_max_nodes(ql)}) if gated_fp8_attention_tree_supported(**sh, q_len=q)))

    def __call__(self, qkv, fb):
        s, b = self, get_attn_backend()
        if b is not s._checked_backend:
            s._checked_backend, s._backend_ok = b, _backend_supported(b)
        lyr, md = s._layer, b.forward_metadata if s._backend_ok else None
        if md is None:
            return None
        bs, nt, rl = fb.batch_size, qkv.shape[0], getattr(getattr(fb, "spec_info", None), "ragged_verify_layout", None)
        tree, ql, swa = b.topk > 1, nt // bs if bs >= 1 else 0, s._sliding and b.use_sliding_window_kv_pool
        swa_ok = not swa or ((b.page_size == 1 if tree and rl is None else md.swa_spec_metadata is None) and None not in (md.swa_page_table, md.swa_out_cache_loc))
        if not (fb.forward_mode.is_target_verify() and 1 <= bs <= s._workspace.max_batch and swa_ok
                and (fb.dcp_kv_mask, lyr.k_scale, lyr.v_scale, md.local_attn_metadata, md.pa_swa_page_table) == (None,) * 5):
            return None
        hd = dict(num_q_heads=lyr.tp_q_head_num, num_kv_heads=lyr.tp_k_head_num, page_size=b.page_size)
        if rl is not None:
            if not (not tree and nt >= 1 and 1 <= (md.max_seq_len_q or 16) <= 16):
                return None
        elif not ((not tree or md.tree_attention_info is not None) and (nt, md.max_seq_len_q) == (bs * ql, ql)
                and (ql in s._tree_q_lens and gated_fp8_attention_tree_supported(**hd, head_dim=s._head_dim, q_len=ql) if tree else ql == s._q_len)):
            return None
        (loc, pt), (kc, vc) = (md.swa_out_cache_loc, md.swa_page_table) if swa else (fb.out_cache_loc, md.page_table), b.get_paged_mha_kv_cache(lyr)
        cs = None if s._rope is None else getattr(s._rope, "cos_sin_cache", None)
        if not (kc.is_contiguous() and vc.is_contiguous() and (s._rope is None or (
                cs is not None and (cs.dtype, cs.ndim, cs.shape[-1]) == (torch.float32, 2, 64) and cs.shape[0] >= 1 and cs.is_contiguous()))):
            return None
        return gated_fp8_attention_forward(
            qkv, cache_loc=loc[:nt].to(torch.int64), k_cache=kc.view(torch.float8_e4m3fn), v_cache=vc.view(torch.float8_e4m3fn),
            page_table=pt[:bs], cache_seqlens=md.cache_seqlens_int32[:bs], window=s._window, cos_sin_cache=cs,
            softmax_scale=s._softmax_scale, eps=s._eps, workspace=s._workspace, tree_attention_info=md.tree_attention_info[:nt] if tree else None,
            **hd, **({} if rl is None else {"ragged_layout": rl}),
        )
# fmt: on
