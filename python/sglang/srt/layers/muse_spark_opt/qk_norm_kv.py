import torch
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.srt.layers.muse_spark_opt.component import Component, run_in_cuda_graph
ENABLED = True
_D, _HKV = 64, 2
_FP8 = torch.float8_e4m3fn
def _none(attn, forward_batch):
    return None
def _target(attn, forward_batch):
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang.srt.model_executor.forward_context import get_attn_backend
    mode, fa = forward_batch.forward_mode, get_attn_backend()
    if not (isinstance(fa, FlashAttentionBackend) and (mode.is_decode() or (mode.is_target_verify() and fa.fa_impl_ver != 4))
            and fa.kv_cache_dtype == _FP8 and fa.kv_cache_dtype_str != "auto" and not fa.kv_cache_is_mxfp8 and not fa.use_mla
            and not fa.fa_skip_kv_cache and attn.k_scale is None and attn.v_scale is None and not attn.is_cross_attention
            and forward_batch.dcp_kv_mask is None and not is_cp_active(forward_batch)):
        return None
    pool = outer = fa.token_to_kv_pool
    where = KVWriteLoc.for_layer(forward_batch, attn, swa_loc=fa.forward_metadata.swa_out_cache_loc)
    loc = where.loc
    if type(pool) is SWAKVPool:
        is_swa = pool.layers_mapping[attn.layer_id][1]
        pool, loc = (pool.swa_kv_pool, where.swa_loc) if is_swa else (pool.full_kv_pool, where.loc)
    if not (type(pool) is MHATokenToKVPool and loc is not None and pool.dtype == _FP8 and pool.store_dtype == torch.uint8 and not pool.is_quantized_kv_cache
            and not pool.requires_physical_write_loc and not pool.use_hnd and pool.kv_cache_layout == "nhd" and pool.row_dim == pool.v_row_dim == _HKV * _D):
        return None
    k, v = outer.get_key_buffer(attn.layer_id), outer.get_value_buffer(attn.layer_id)
    return k.view(k.shape[0], -1), v.view(v.shape[0], -1), loc
def _build():
    if torch.cuda.get_device_capability()[0] < 9:
        raise RuntimeError("FP8 conversions need sm_90")
    return _target
def _self_test(run, **_) -> None:
    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(11)
    op = FusedQKNorm(head_dim=_D, num_q_heads=16, num_kv_heads=_HKV, eps=1e-6)
    angles = torch.rand(4096, _D // 2, generator=gen, device=dev) * 6.2831853
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()
    for tokens in (1, 8, 32, 129, 1000):
        qkv = (torch.randn(tokens, 36 * _D, generator=gen, device=dev) * 3.0).to(torch.bfloat16)
        rope = (torch.randint(0, 4096, (tokens,), generator=gen, device=dev), cos_sin)
        slots = 4 * tokens + 8
        loc = torch.randperm(slots, generator=gen, device=dev)[:tokens]
        loc[tokens // 2] = 0
        live = loc != 0
        base = torch.randint(0, 255, (2, slots, _HKV * _D), dtype=torch.uint8, generator=gen, device=dev)
        for pos, cs in (rope, (None, None)):
            q, k = op(qkv, pos, cs)
            want = base.clone()
            want[0][loc[live]] = k[live].to(_FP8).view(torch.uint8)
            want[1][loc[live]] = qkv[live, 18 * _D:20 * _D].to(_FP8).view(torch.uint8)
            for graph in (False, True):
                got = base.clone()
                fn = lambda: op(qkv, pos, cs, kv_store=(got[0].view(_FP8), got[1].view(_FP8), loc))
                got_q, got_k = run_in_cuda_graph(fn) if graph else fn()
                if not (got_q.dtype == _FP8 and torch.equal(got_q.view(torch.uint8), q.to(_FP8).view(torch.uint8)) and torch.equal(got_k, k) and torch.equal(got, want)):
                    raise AssertionError(f"qk_norm_kv T={tokens} rope={pos is not None} graph={graph}: differs from stock ({int((got != want).sum())} cache bytes)")
COMPONENT = Component(name="qk_norm_kv", enabled=ENABLED, build=_build, self_test=_self_test)
def fa3_kv_target(attn, forward_batch):
    return COMPONENT.call(_none, attn, forward_batch)
