"""Fused forward for Muse Spark on Hopper with TP8/EP8 and an NVFP4 checkpoint.

Replaces the transformer body's forward for target-verify, small extend and long prefill batches with fused
communication, attention and W4A16 MoE kernels (sources under sglang/kernels/jit/csrc/muse_spark, built with
load_jit). Every other batch, and any configuration the setup checks reject, runs the stock forward.
MuseSparkTextForCausalLM.prepare_fused_forward() installs it once, before CUDA graph capture.
"""
import contextlib
import sys
import hashlib
import os
import types
import tempfile
import traceback
from types import SimpleNamespace as _NS
import torch
import torch.distributed as dist
from sglang.srt.models import muse_spark as _ms
from sglang.srt.runtime_context import get_forward
from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as _fp4
from sglang.srt.layers.muse_spark import muse_spark_bf16_moe as _bf16
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
from sglang.srt.model_executor.runner_utils.forward_batch import _current_batch
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import break_graph, eager_on_graph
from sglang.srt.distributed import get_tp_group, tensor_model_parallel_all_reduce
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
_EXTEND = ForwardMode.EXTEND
_HIDDEN = 8192
_MOE_SHAPES = ((8192, 4096), (4096, 4096))
_STATE = _NS()
def _fork(side):
    side.wait_stream(torch.cuda.current_stream())
    return torch.cuda.stream(side)
def _w13(ex):
    return ex.w13_weight, ex.w13_weight_scale.view(torch.uint8), ex.w13_weight_scale_2
def _w2(ex):
    return ex.w2_weight, ex.w2_weight_scale.view(torch.uint8), ex.w2_weight_scale_2
def _small_expert_outputs(experts, prepped):
    y, ints = prepped
    ns = y.shape[0] * 8
    act = y.new_empty(ns, experts.intermediate_size_per_partition)
    out = y.new_empty(ns, y.shape[1])
    (_STATE.wide.fused_sm if y.shape[0] <= 8 else _STATE.wide.fused_sm2)(y, *_w13(experts), *_w2(experts), act, out,
                                                                         ints, _STATE.cnt, 8)
    return out.view(y.shape[0], 8, y.shape[1]), ints[:ns].view(-1, 8)
_QKV = _NS(attn_owned={})
def _jit(rel, name, macro, names, **kw):
    from sglang.kernels.jit.utils import load_jit
    rels = (rel,) if isinstance(rel, str) else rel
    data = asset("common.cuh") + b"".join(asset(r) for r in rels)
    digest = hashlib.sha1(data).hexdigest()[:10]
    root = os.path.join(tempfile.gettempdir(), "ms2_jit")
    os.makedirs(root, exist_ok=True)
    stem, ext = os.path.splitext(os.path.basename(rels[-1]))
    path = os.path.join(root, f"{stem}_{digest}{ext}")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    ns = f"{name}_{digest}"
    names = names if isinstance(names, dict) else {n: "{ns}::" + n for n in names}
    return load_jit(name, digest, cuda_files=[path], cuda_wrappers=[(n, v.format(ns=ns)) for n, v in names.items()],
                    extra_cuda_cflags=[f"-D{macro}={ns}"], **kw)
def _forward_experts(mlp, x, router_input, split2):
    """Per-slot expert outputs, top-k scores and local ids, or stock's output."""
    rows, ex = x.shape[0], mlp.experts
    own = _owns_moe(mlp)
    if rows <= _FRONT_MAX_T and (split2 or rows in _FRONT_TF32_TOKENS):
        _, scores, ids, _, prep = _moe_front(mlp, x, router_input, split2)
    elif split2 and _RR_MIN_T <= rows <= _RR_MAX_T:
        scores, ids, prep = _rr_prep(mlp, x, own)
    else:
        return mlp._forward_experts(x, router_input)
    if (capturer := get_global_experts_capturer()) is not None:
        capturer.capture(layer_id=mlp.layer_idx, topk_indices=ids)
    if not own:
        local = prep[1] if len(prep) > 2 else prep[1][:8 * rows].view(rows, 8)
        return _bf16_raw(ex, prep[0], scores, local), scores, local
    if len(prep) == 2:
        out, local = _small_expert_outputs(ex, prep)
        return out, scores, local
    x_g, units = prep[6], prep[2:6]
    act = x_g.new_empty(x_g.shape[0], ex.intermediate_size_per_partition)
    out = torch.empty_like(x_g)
    _STATE.wide.wide_fused(x_g, *_w13(ex), *_w2(ex), act, out, *units, _STATE.cnt, 0, 0, 0)
    return out.view(rows, 8, -1), scores, prep[1]
def _rr_prep(mlp, hidden_states, want_xg=True):
    main, side = torch.cuda.current_stream(), _RR.side
    side.wait_stream(main)
    local = _pre_local(mlp, hidden_states)
    with torch.cuda.stream(side):
        routed = _router_rank(mlp, hidden_states)
    main.wait_stream(side)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in routed:
            tensor.record_stream(main)
    return *routed[:2], _gather_prep(mlp, local, routed[1], want_xg)
def _owns_moe(mlp):
    return (mlp.nvfp4_checkpoint and getattr(mlp.experts, "use_marlin", False)
            and mlp.finalize_ar_workspace is None and not _ms.is_dp_attention_enabled())
def _kv_store(attn, loc, swa_loc=None):
    pool, lid = get_token_to_kv_pool(), attn.attn.layer_id
    kc, vc = pool.get_key_buffer(lid), pool.get_value_buffer(lid)
    if not (kc.is_contiguous() and vc.is_contiguous() and kc.shape == vc.shape and kc[0].nbytes == 128):
        return None
    if pool.layers_mapping[lid][1]:
        loc = (get_attn_backend().forward_metadata.swa_out_cache_loc if swa_loc is None else swa_loc)[:len(loc)]
    return kc, vc, loc
def _qk_store(attn, positions, qkv, kv_store, x=None, part=None):
    q8 = torch.empty(qkv.shape[0], attn.q_size, dtype=torch.uint8, device=qkv.device)
    cos_sin = attn.rotary_emb.cos_sin_cache if attn.rotary_emb is not None else _QKV.no_rope
    args = (positions, cos_sin, *kv_store, q8)
    eps = float(attn._fused_qk_norm._eps)
    if x is None:
        _QKV.qkv_mod.store(qkv, *args, eps, part)
    else:
        _QKV.qkv_mod.qkv_store(x, attn.qkv_proj.weight, *args, qkv, eps)
    return q8.view(torch.float8_e4m3fn)
_QKV_FUSED_MAX_T = 32
def _qk_store_ok(positions, qkv, kv_store):
    # bf16 qkv rows; int64 positions and slots (stock's dtypes)
    t, i64 = qkv.shape[0], torch.int64
    return (kv_store is not None and 1 <= t <= PFC_MAX_TOKENS and qkv.stride(1) == 1 and qkv.stride(0) % 2 == 0
            and qkv.dtype == torch.bfloat16 and qkv.dim() == 2 and positions.dtype == i64 and kv_store[2].dtype == i64
            and positions.shape == (t,) and positions.is_contiguous() and kv_store[2].shape[0] >= t
            and kv_store[2].is_contiguous())
def _owns_attention(attn):
    be = get_attn_backend()
    key = (be, attn.layer_idx)
    if key not in _QKV.attn_owned:
        _QKV.attn_owned[key] = _check_attention(attn)
    swa = _QKV.attn_owned[key]
    return swa is not None and (not swa or be.forward_metadata.swa_out_cache_loc is not None)
def _check_attention(attn):
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    pool = get_token_to_kv_pool()
    backend = get_attn_backend()
    if not (isinstance(backend, FlashAttentionBackend) and getattr(backend, "fa_impl_ver", 3) == 3
            and not getattr(backend, "use_mla", False) and hasattr(pool, "layers_mapping")):
        return None
    ra = attn.attn
    if ra.k_scale is not None or ra.v_scale is not None or ra.logit_cap:  # own kernels apply no descale or softcap
        return None
    lid, is_swa = pool.layers_mapping[ra.layer_id]
    sub = pool.swa_kv_pool if is_swa else pool.full_kv_pool
    kb, vb = sub.get_key_buffer(lid), sub.get_value_buffer(lid)
    row = attn.num_kv_heads * attn.head_dim
    ok = (getattr(sub, "dtype", None) == torch.float8_e4m3fn and kb.element_size() == vb.element_size() == 1
          and kb.is_contiguous() and vb.is_contiguous() and kb[0].numel() == vb[0].numel() == row
          and kb.shape[0] == vb.shape[0])
    return bool(is_swa) if ok else None
SP_MIN_TOKENS = 1024
SP_GRAPH_MIN_TOKENS = 256
def _qk_norm(attn, qkv, positions, kv_store):
    if attn.rotary_emb is None:
        return attn._fused_qk_norm(qkv, kv_store=kv_store)
    return attn._fused_qk_norm(qkv, positions, attn.rotary_emb.cos_sin_cache, kv_store=kv_store)
def _attn_gated(attn, positions, forward_batch, qkv):
    _, _, v, o_gate = qkv.split([attn.q_size, attn.kv_size, attn.kv_size, attn.q_size], dim=-1)
    kv_store = attn._fused_kv_store(forward_batch)
    pfc = _PFC.active and kv_store is None
    if pfc and _qk_store_ok(positions, qkv, st := _kv_store(attn, forward_batch.out_cache_loc, _PFC.bufs["swa_loc"])):
        out = _pfc_attention(attn, forward_batch, _qk_store(attn, positions, qkv, st))
    else:
        q, k = _qk_norm(attn, qkv, positions, kv_store)
        if pfc:
            out = _pfc_attention(attn, forward_batch, None, q, k, v)
        else:
            out = attn.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None)
    return attn._fused_o_norm_gate(out, o_gate)
_PC_TMAX = 16384
_PC_MOE = 4096
_PC_TOPK_COLS = 16
_PC_GRID = 16
_PC_SGRID = 16
_AG_SPLIT_MIN_TOKENS = 4096
_AG_QUARTER_MIN_TOKENS = 12288
_PC_ALIGN = 1 << 21
_PC = _NS(wo={})
def _pc_region(off, rows, cols, dtype=torch.bfloat16):
    return _PC.buf[off:off + rows * cols * dtype.itemsize].view(dtype).view(rows, cols)
def _pc_barrier():
    _PC.mod.barrier(_PC.epoch, _PC.fl_local, _PC.fl_mc, _PC.rank)
def _pc_reduce_scatter(x):
    _pc_barrier()
    out = x.new_empty((x.shape[0] // _PC.W, _HIDDEN))
    _PC.mod.reduce_scatter(out, _PC.peer_w, _PC.rank * out.shape[0], _HIDDEN, _PC_SGRID)
    return out
def _pc_all_gather(x_s, off, grid=_PC_GRID):
    Ts, N = x_s.shape
    _PC.mod.all_gather(x_s.contiguous().view(torch.bfloat16), _PC.mc + off, _PC.rank * Ts, N * x_s.element_size() // 2,
                       grid)
    return _pc_region(off, Ts * _PC.W, N, x_s.dtype)
_PUSH_MIN_TOKENS = 4096
_PUSH_GRID = 8
def _qkv_gathered(attn, x_s, T):
    Ts = x_s.shape[0]
    W, r, m = _PC.W, _PC.rank, _PC.mod
    w = attn.qkv_proj.weight
    if Ts * W < _PUSH_MIN_TOKENS:
        plan = _dg_plan(Ts * W)
        if plan is not None:
            return _qkv_fused(w, x_s, plan)[:T]
        if Ts * W >= _PIPE_QKV_MIN_TOKENS:
            return _qkv_halves(w, x_s)[:T]
        x = _pc_all_gather(x_s, _PC.offs[0])
        _pc_barrier()
        return attn.qkv_proj(x[:T])[0]
    plan = _dg_plan(Ts * W)
    if plan is not None:
        return _qkv_fused(w, x_s, plan)[:T]
    reg = _pc_region(_PC.offs[0], Ts * W, _HIDDEN)
    x_s = x_s.contiguous()
    m.ce_bump(_PC.ce_epoch)
    with _fork(_PC.ce_side):
        m.push_rows(x_s, _PC.peer_w, r * Ts * _HIDDEN * 2, _PC.flag_ptrs, _PC.ce_epoch, _PC.push_cnt, r, _PUSH_GRID)
    qkv = x_s.new_empty((Ts * W, w.shape[0]))
    for k in range(W):
        q = (r - k) % W
        if k:
            m.ce_wait(_PC.ce_epoch, _PC.ce_flags + 4 * q)
        _mm_rows(x_s if k == 0 else reg[q * Ts:(q + 1) * Ts], w, qkv[q * Ts:(q + 1) * Ts], _PUSH_GRID, 2)
    torch.cuda.current_stream().wait_stream(_PC.ce_side)
    return qkv[:T]
_PIPE_QKV_MIN_TOKENS = 1024
# One kernel gathers the attention input and runs the QKV GEMM on chunks as they land (dg_gemm.cuh). Its 132 CTAs
# must all become resident: no side-stream kernel that waits on another rank may run beside it.
_DG_BLOCK = 4096  # flag bytes per (row groups, chunks): each launch adds to exactly its block's first G * C flags
def _dg_plan(T):
    """(tile config, rows per group, chunk columns, full-width chunks, per-rank tiles) per token count, or None.
    Above 2048 tokens each rank's rows go in groups of whole 192- or 256-row tiles (<= 1/8 padding), so wave g runs
    while group g + 1 is in flight; above 4096 only without padding (the GEMM dominates there)."""
    Ts = T // 8
    if T < 768:
        return None
    if T <= 1280:
        return 0, Ts, 1024, 8 if T <= 1024 else 6, 0
    if T <= 2048:
        return 2, Ts, 1024, 4, 0
    for cfg, bm in ((2, 256), (1, 192)):
        pad = -Ts % bm
        if pad * 8 <= Ts + pad and (pad == 0 or T <= 4096):
            return (cfg, bm, 1024, 2, 1) if T <= 4096 else (cfg, bm, 2048, 2, 1)
    return None
def _dg_layout(plan, Ts):
    """(row groups, K chunks): the flags a launch adds to."""
    _, rows, chunk_k, n_big, _ = plan
    return -(-Ts // rows), n_big + (_HIDDEN - n_big * chunk_k) // (chunk_k // 2)
def _dg_block(plan, Ts):
    return _PC.dg_ids[_dg_layout(plan, Ts)]
def _qkv_fused(w, x_s, plan):
    Ts = x_s.shape[0]
    T = Ts * _PC.W
    cfg, rows, chunk_k, n_big, per_src = plan
    out = x_s.new_empty((T, w.shape[0]))
    i = _dg_block(plan, Ts)
    fl = _PC.dg_flags + i * _DG_BLOCK
    _PC.dg.dg_gemm(_pc_region(_PC.offs[0], T, _HIDDEN), w, out, x_s.contiguous(), _PC.mc + _PC.offs[0], _PC.base + fl,
                   _PC.mc + fl + _DG_BLOCK // 8 * _PC.rank, _PC.dg_epoch[2 * i:2 * i + 2], _PC.rank, rows, chunk_k,
                   n_big, per_src, cfg)
    return out
def _mm_rows(x, w, out, side_sms=0, mode=0):
    if _lt_gemm(x, w, out, 1, x.shape[0], mode, _SPG.sms - side_sms if side_sms else 0):
        torch.mm(x, w.t(), out=out)
def _qkv_halves(w, x_s):
    # side-stream gather (empty on half the ranks, so every rank captures the same ops) under the first half's GEMM
    Ts, lo = x_s.shape[0], _PC.rank < _PC.W // 2
    T2 = Ts * _PC.W // 2
    reg = _pc_region(_PC.offs[0], 2 * T2, _HIDDEN)
    _pc_all_gather(x_s[:Ts * lo], _PC.offs[0])
    _pc_barrier()
    main = torch.cuda.current_stream()
    with _fork(_PC.ce_side):
        _pc_all_gather(x_s[:Ts * (1 - lo)], _PC.offs[0], 2)
        _pc_barrier()
    out = x_s.new_empty((2 * T2, w.shape[0]))
    _mm_rows(reg[:T2], w, out[:T2], 2)
    main.wait_stream(_PC.ce_side)
    _mm_rows(reg[T2:], w, out[T2:])
    return out
def _o_proj_rs(g, wo, T, wf=None):
    o = _pc_region(_PC.offs[0], T, _HIDDEN)
    torch.mm(g, wo.t(), out=o)
    return _pc_reduce_scatter(o)
# o_proj: kept = own bf16 partial + one fp32 GEMM over peers' heads; gathered = one GEMM over all heads (one fp32
# sum: stock's per-rank partials are not rounded to bf16 before their reduction).
# Region 4: a peer's next a2a comes after the MoE barrier, which this rank's GEMM precedes.
_LWO_MIN_TOKENS = 768
def _o_proj_local(g, wo, T, wf):
    W, r = _PC.W, _PC.rank
    Ts = T // W
    out = g.new_empty((Ts, _HIDDEN))
    if wf.shape[1] == _HIDDEN:
        _PC.mod.a2a_rows(g, _PC.peer_o, r, _PC_GRID, W)
        _pc_barrier()
        rc = _lt_gemm(_pc_region(_PC.offs[4], Ts, _HIDDEN), wf, out, 0, Ts, _SPG_ACC & ~_SPG_ACC_BIT)
    else:
        with _fork(_PC.ce_side):
            _PC.mod.a2a_rows(g, _PC.peer_o, r, _PC_GRID, W - 1)
        own = g.new_empty((Ts, _HIDDEN))
        _mm_rows(g[r * Ts:(r + 1) * Ts], wo, own, _PC_GRID)
        torch.cuda.current_stream().wait_stream(_PC.ce_side)
        _pc_barrier()
        x = _pc_region(_PC.offs[4], Ts, (W - 1) * wo.shape[1])
        rc = _SPG.mod.gemm(x, wf, own, out, _SPG.ws, 1, Ts, _SPG_ACC, 0, 1)
    if int(rc):
        out.fill_(float("nan"))
    return out
_WOP_MIN_TOKENS = 1024
def _wo_copy(i):
    w = _PC.wo_src[i]
    n = w.numel() * w.element_size()
    return w.data_ptr(), _PC.wo_mc + _PC.rank * n, n
def _wo_pull(i):
    _PC.mod.all_gather(_PC.wo_src[i], _PC.wo_mc, _PC.rank * _PC.wo_src[i].shape[0], _HIDDEN, 4)
def _symmetric(nbytes):
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import _allocate_symmetric_memory
    tp = get_tp_group()
    buf, symm = _allocate_symmetric_memory(nbytes, torch.device("cuda", torch.cuda.current_device()), tp.cpu_group)
    peers = [symm.get_buffer(i, [nbytes], torch.uint8).data_ptr() for i in range(tp.world_size)]
    return buf, symm, int(symm.multicast_ptr), peers
PFC_WIDTH = 131072 + 1024
PFC_REQS = 32
PFC_MAX_TOKENS = 16384
_PFC = _NS(active=False, backend_ok={})
def _pfc_setup(lm):
    with _agree("PFC setup"):
        windows = {layer.self_attn.attn.sliding_window_size for layer in lm.layers if _is_swa(layer.self_attn)}
        assert len(windows) == 1, f"PFC expects one SWA window, engine has {sorted(windows)}"
        dev, i32 = lm.layers[0].self_attn.qkv_proj.weight.device, torch.int32
        _PFC.bufs = {k: torch.zeros(n, dtype=d, device=dev) for k, n, d in (
            ("cache_seqlens", PFC_REQS, i32), ("cu_q", PFC_REQS + 1, i32), ("cu_k", PFC_REQS + 1, i32), ("bs", 1, i32),
            ("pt", (PFC_REQS, PFC_WIDTH), i32), ("swa_pt", (PFC_REQS, PFC_WIDTH), i32),
            ("swa_loc", PFC_MAX_TOKENS, torch.int64), ("out", (PFC_MAX_TOKENS, 1024), torch.bfloat16),
            ("z", 2 * PFC_REQS, torch.int64))}
        _PFC.ar = torch.arange(PFC_MAX_TOKENS, device=dev)
        _PFC.owned = {}
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner as R
        _PFC.stock_meta = vars(R)["_prepare_forward_metadata_for_replay"]
        assert _PFC.stock_meta is not _replay_metadata
        R._prepare_forward_metadata_for_replay = _replay_metadata
        _PFC.stock_can = vars(R)["can_replay_locally"]
        assert _PFC.stock_can is not _can_replay
        R.can_replay_locally = _can_replay
def _own_meta(T, backend):
    # whether the prefill graph captured at T reads only _pfc_begin's metadata (every layer through _pfc_attention:
    # _pfc_backend_ok admits only FlashAttentionBackend, so no layer takes the fused KV-store path)
    if _sp_graph_scope():
        _PFC.owned[T] = backend if _PFC.owned.get(T, backend) is backend else None
def _can_replay(self, **kw):
    """Media batches run eager: the SP graph embeds input_ids in-graph and would drop the merged media embeddings
    (contains_mm_inputs is the same on every rank)."""
    return not kw.get("contains_mm_inputs") and _PFC.stock_can(self, **kw)
def _replay_metadata(self, forward_batch, static_forward_batch, shape_key):
    """Replaces PrefillCudaGraphRunner._prepare_forward_metadata_for_replay: a replay whose graph builds its attention
    metadata in-graph skips the backend's eager metadata, which no kernel of that graph reads; else stock's."""
    be = self.model_runner.attn_backend
    if (be is not None and _PFC.owned.get(shape_key.size) is be
            and shape_key == type(shape_key)(shape_key.size) and forward_batch.forward_mode == _EXTEND and not self._is_full_backend
            and not self.use_captured_attn_metadata):
        return be.resolve_prefill_shared_read_ends(forward_batch, num_qo_tokens=shape_key.size, build_snapshot=True)
    return _PFC.stock_meta(self, forward_batch, static_forward_batch, shape_key)
def _pfc_backend_ok(backend, pool):
    key = (id(backend), id(pool))
    ok = _PFC.backend_ok.get(key)
    if ok is not None:
        return ok
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    r2t = getattr(backend, "req_to_token", None)
    mapping = getattr(pool, "full_to_swa_index_mapping", None)
    ok = (type(backend) is FlashAttentionBackend and type(pool) is SWAKVPool and backend.fa_impl_ver == 3
          and backend.page_size == 1 and not backend.use_mla and backend.use_sliding_window_kv_pool
          and not backend.kv_index_translator.is_translating and backend.local_attn_builder is None
          and not getattr(backend, "is_prefill_aware_swa", False) and getattr(backend, "_kv_shard_pool", None) is None
          and not backend.fa_skip_kv_cache and not backend.kv_cache_is_mxfp8
          and backend.kv_cache_dtype == torch.float8_e4m3fn and backend.kv_cache_dtype_str != "auto"
          and getattr(backend, "num_splits", None) in (0, 1)
          and r2t is not None and r2t.dtype == torch.int32 and r2t.dim() == 2 and r2t.stride(1) == 1
          and r2t.shape[1] <= PFC_WIDTH
          and mapping is not None and mapping.dtype == torch.int64 and mapping.is_contiguous())
    _PFC.backend_ok[key] = ok
    return ok
def _static_view_ok(t, dtype):
    return (t is not None and t.dtype == dtype and t.dim() == 1 and t.stride(0) == 1
            and t.untyped_storage().nbytes() // t.element_size() - t.storage_offset() >= PFC_REQS)
def _pfc_begin(forward_batch, T, small=False):
    _PFC.active = False
    fb = forward_batch
    n_real, loc = fb.num_token_non_padded, fb.out_cache_loc
    if (T > PFC_MAX_TOKENS or (T < PFC_MIN_TOKENS and not small) or not _sp_graph_scope()
            or fb.forward_mode != _EXTEND or getattr(fb, "attn_tp_sequence_sharded", False)
            or n_real is None or n_real.dtype != torch.int32 or n_real.numel() != 1
            or loc is None or loc.dtype != torch.int64 or loc.shape != (T,) or not loc.is_contiguous()
            or not all(_static_view_ok(t, torch.int64) for t in (fb.seq_lens, fb.extend_seq_lens, fb.req_pool_indices))
            or fb.encoder_lens is not None):
        return
    backend = get_attn_backend()
    pool = backend.token_to_kv_pool
    if not _pfc_backend_ok(backend, pool):
        return
    counter = getattr(pool, "layer_transfer_counter", None)
    if counter is not None:
        eager_on_graph(counter.wait_until)(counter.num_layers - 1)
    from sglang.kernels.ops.attention.metadata import draft_extend_set_metadata
    # stock's in-graph metadata on the static 32-slot views; stale tails zeroed
    b, mp, R = _PFC.bufs, pool.full_to_swa_index_mapping, PFC_REQS
    sl, el, ri = (t.as_strided((R,), (1,)) for t in (fb.seq_lens, fb.extend_seq_lens, fb.req_pool_indices))
    live = el.cumsum(0) - el < n_real.clamp(max=T)
    torch.sum(live, 0, True, dtype=torch.int32, out=b["bs"])
    draft_extend_set_metadata(b["cache_seqlens"], b["cu_k"], b["cu_q"], b["pt"], backend.req_to_token, ri, sl * live,
                              el * live, 1, mp, b["swa_pt"], b["z"][:R], b["z"][R:])
    m = _PFC.ar[:T] < n_real
    torch.mul(mp[loc * m], m, out=b["swa_loc"][:T])
    _PFC.backend, _PFC.pool, _PFC.active = backend, pool, True
_SEGMENT_ENDS = (0, 3, 11)
def _pfc_end():
    _PFC.active, _PFC.backend, _PFC.pool = False, None, None
def _pfc_attention(attn, forward_batch, q8, q=None, k=None, v=None):
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    b, layer, backend = _PFC.bufs, attn.attn, _PFC.backend
    if q8 is None:
        loc = KVWriteLoc(forward_batch.out_cache_loc, swa_loc=b["swa_loc"][:q.shape[0]],
                         physical=forward_batch.out_cache_loc_is_physical)
        _PFC.pool.set_kv_buffer(layer, loc, k.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                                v.view(-1, layer.tp_v_head_num, layer.v_head_dim), layer.k_scale, layer.v_scale)
        q8 = q.to(backend.kv_cache_dtype).contiguous()
    q8 = q8.view(-1, layer.tp_q_head_num, layer.head_dim)
    T = q8.shape[0]
    kc, vc = backend.get_paged_mha_kv_cache(layer)
    swa = _is_swa(attn)
    out = b["out"][:T].view(T, layer.tp_q_head_num, layer.head_dim)
    if (not swa and PFC_MIN_TOKENS <= T <= PFC_MAX_TOKENS and kc.is_contiguous() and vc.is_contiguous()
            and max(kc.numel(), vc.numel()) < 1 << 32):  # pf_kernel's 32-bit K/V offsets
        cp = _ATTN.copy is not None
        _ATTN.mod.pf_attention(q8, kc.data_ptr(), vc.data_ptr(), b["pt"].data_ptr(), b["cache_seqlens"].data_ptr(),
                               b["cu_q"].data_ptr(), b["bs"].data_ptr(), out, *[x.data_ptr() for x in _ATTN.pf_bufs],
                               b["pt"].stride(0), layer.tp_k_head_num, layer.scaling, _ATTN.sms - cp,
                               *(_ATTN.copy or (0, 0, 0)), int(cp))
        _ATTN.copy = None
    else:
        out = flash_attn_with_kvcache(
            q=q8, k_cache=kc, v_cache=vc, page_table=b["swa_pt"] if swa else b["pt"], cache_seqlens=b["cache_seqlens"],
            cu_seqlens_q=b["cu_q"], cu_seqlens_k_new=b["cu_k"], max_seqlen_q=T, softmax_scale=layer.scaling,
            causal=True, window_size=(layer.sliding_window_size, 0) if swa else (-1, -1), softcap=layer.logit_cap,
            return_softmax_lse=False, num_splits=1 if swa and T >= 512 else backend.num_splits, ver=backend.fa_impl_ver,
            out=out)
    return out.view(T, -1)
PFC_MIN_TOKENS = 768
def _is_swa(attn):
    w = attn.attn.sliding_window_size
    return w is not None and w > -1
_SPG = _NS()
def _lt_gemm(x, w, out, nk, rows, mode, sms=0, splits=1):
    return int(_SPG.mod.gemm(x, w, out, out, _SPG.ws, nk, rows, mode, sms, splits))
_SPG_WS_LIMIT = 32 << 20
_SPG_NO_SPLIT = 0
_SPG_ANY = 7
_SPG_ROUTER = _SPG_ANY | 1 << 8
_SPG_ACC_BIT = 1 << 9
_SPG_ACC = 2 | _SPG_ACC_BIT
_SPG_SMALL_PRE_ROWS = 32
_KS_SPLITS = 4
_KS_QKV_MAX_T = 128
_KS_PRE_MAX_ROWS = 256  # max SP rows per rank for two K slices
def _ks(x, w, splits=_KS_SPLITS):
    # fp32 K-slice products; the consumer sums them in slice order and rounds once
    out = torch.empty(splits, x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    return None if _lt_gemm(x, w, out, 1, x.shape[0], 0, 0, splits) else out
def _sp_linear(x, w, T, rows=0, sms=0):
    # cuBLASLt (nonzero return: not launched), else stock
    out = x.new_empty(x.shape[0], w.shape[0])
    rows = rows or x.shape[0]
    plan = T if w.shape[1] == 8192 and rows <= _SPG_SMALL_PRE_ROWS else rows
    if _lt_gemm(x, w, out, 1, plan, _SPG_NO_SPLIT, sms) == 0:
        return out
    return bf16_gemm_dispatch(x, w, None)
def _sp_router_logits(gate, x, T):
    """Router halves on this rank's rows; the routing kernel adds them as stock's acc += lo."""
    gate._build_split2()
    hi, lo = gate._split2_hi, gate._split2_lo
    acc = torch.empty(x.shape[0], hi.shape[1], dtype=torch.float32, device=x.device)
    part = torch.empty_like(acc)
    with _fork(_PC.rside2):
        if int(_SPG.mod.gemm(x, lo, part, part, _PC.ws2, 0, T, _SPG_ROUTER, 0, 1)):
            part.copy_(torch.mm(x, lo, out_dtype=torch.float32))
    if _lt_gemm(x, hi, acc, 0, T, _SPG_ROUTER):
        acc.copy_(torch.mm(x, hi, out_dtype=torch.float32))
    torch.cuda.current_stream().wait_stream(_PC.rside2)
    return acc, part
def _sp_boundary(bnd, stream, branch, branch_dtype):
    if bnd.jit_selected() and bnd._triton_supported(stream, branch, branch_dtype, None, None):
        from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import fused_norm_residual
        return fused_norm_residual(branch, stream, **bnd.jit_kernel_kwargs(branch_dtype), want_router=False,
                                   pre_norm_bf16=False)
    return bnd(stream, branch, branch_dtype=branch_dtype, router_dtype=None)
def _moe_inputs(mlp, ffn_in_s, T):
    Ts = ffn_in_s.shape[0]
    nh = next((n for n, t in ((4, _AG_QUARTER_MIN_TOKENS), (2, _AG_SPLIT_MIN_TOKENS)) if T >= t and Ts % n == 0), 1)
    xs = []
    for j in range(nh):
        part = _ks(ffn_in_s, mlp.pre_expert_proj.weight, 2) if nh == 1 and Ts <= _KS_PRE_MAX_ROWS else None
        if part is not None:
            xs.append(ffn_in_s.new_empty(Ts, _PC_MOE))
            _PC.mod.pre_norm(part, *_FRONT.per_mlp[id(mlp)].norm, xs[j])
        else:
            xs.append(_sp_linear(ffn_in_s[j * Ts // nh:(j + 1) * Ts // nh], mlp.pre_expert_proj.weight, T,
                                 Ts if nh == 1 else 0, _SPG.sms - 2 if j else 0))
            xs[j] = mlp.pre_expert_norm(xs[j])
        with _fork(_PC.ce_side):
            _PC.mod.all_gather(xs[j], _PC.mc + _PC.offs[1], _PC.rank * Ts + j * Ts // nh, _PC_MOE, 1 if T < 4096 else 2)
    return xs
_SPARE = {}
def _stream():
    s = torch.cuda.Stream()
    _SPARE[s] = torch.cuda.Stream()
    return s
def _unalias():
    cur = torch.cuda.current_stream()
    for ns, k in ((_PC, "ce_side"), (_PC, "gside"), (_PC, "rside"), (_PC, "rside2"), (_EP, "side"), (_W4, "nar"),
                  (_W4, "cold"), (_RR, "side")):
        s = getattr(ns, k)
        if s == cur:
            _SPARE[_SPARE[s]] = s
            setattr(ns, k, _SPARE.pop(s))
def _sp_forward(lm, input_ids, positions, forward_batch, input_embeds):
    W, r = _PC.W, _PC.rank
    T = input_embeds.shape[0]
    Ts = T // W
    get_forward().set("sp_active", False)
    _pfc_begin(forward_batch, T)
    _own_meta(T, _PFC.backend if _PFC.active else None)
    x = input_embeds[r * Ts:(r + 1) * Ts]
    if input_ids is not None and input_ids.shape == (T,) and _sp_graph_scope():  # the replay's slot is empty
        x = _sp_embed(input_ids, Ts, r)
    stream, attn_in_s = _input_norm(lm, x)
    xa = ctx = None
    n_real = forward_batch.num_token_non_padded
    n_real = None if n_real is None else n_real.to(torch.int32).reshape(1)
    for i, layer in enumerate(lm.layers):
        attn = layer.self_attn
        qkv = _qkv_gathered(attn, attn_in_s, T)
        wop = T >= _WOP_MIN_TOKENS and i in _PC.wo_src
        _ATTN.copy = _wo_copy(i) if wop else None
        g = _attn_gated(attn, positions, forward_batch, qkv)
        if _ATTN.copy is not None:
            _wo_pull(i)
        _ATTN.copy = None
        wf = _PC.wo.get(i) if T >= _LWO_MIN_TOKENS else None
        if wf is None and wop:
            wf = _PC.wo_buf
        attn_out_s = (_o_proj_rs if wf is None else _o_proj_local)(g.contiguous(), attn.o_proj.weight, T, wf)
        ffn_in_s, stream, _ = _sp_boundary(layer._fused_attn_boundary, stream, attn_out_s, layer.operator_dtype)
        mlp = layer.mlp
        main, side = torch.cuda.current_stream(), _PC.ce_side
        xs = _moe_inputs(mlp, ffn_in_s, T)  # alive while the side stream gathers them
        x = _pc_region(_PC.offs[1], T, _PC_MOE)
        # rside's gather barrier follows the top-k barrier on its own stream.
        # rside's tensors freed on main: safe as every rside allocation is forked from main.
        with _fork(_PC.rside):
            f = _FRONT.per_mlp[id(mlp)]
            scores_s = torch.empty(Ts, 8, dtype=torch.float32, device=x.device)
            ids_m = torch.empty(Ts, 8, dtype=torch.int32, device=x.device)  # padded rows -1: finalize skips them
            _CB.mod.sp_route(*_sp_router_logits(mlp.gate, ffn_in_s, T), f.bias, *f.route, r * Ts, _ptr(n_real),
                             scores_s, ids_m, _PC.mc + _PC.offs[2])
            topk = _pc_region(_PC.offs[2], T, 16, torch.int32)
            _pc_barrier()
            topk_landed = _PC.rside.record_event()
            prep = _w4a16_prep(mlp.experts, T, x.device, topk, _ptr(n_real), side)
        side.wait_event(topk_landed)
        with torch.cuda.stream(side):
            _pc_barrier()
        main.wait_stream(side)
        main.wait_stream(_PC.rside)
        ffn_out_s = _sp_linear(_moe_push(mlp, x, ids_m, scores_s, n_real, i, prep), mlp.post_expert_proj.weight, T)
        if layer._fused_ffn_boundary is None:
            stream = layer.post_feedforward_residual_gate(stream, layer.post_feedforward_layernorm(ffn_out_s))
        else:
            attn_in_s, stream, _ = _sp_boundary(layer._fused_ffn_boundary, stream, ffn_out_s, layer.operator_dtype)
        j = _DRAFT.taps.get(i)
        if j is not None:  # stock's column order
            if xa is None:
                xa = stream.new_empty((Ts, len(_DRAFT.taps) * _HIDDEN), dtype=torch.bfloat16)
            xa[:, j * _HIDDEN:(j + 1) * _HIDDEN].copy_(stream)
            if j == len(_DRAFT.taps) - 1:
                ctx = xa.new_empty((Ts, _HIDDEN))
                with _fork(_PC.gside):
                    torch.mm(xa, _DRAFT.model.fc.weight.t(), out=ctx)
        if i in _SEGMENT_ENDS:
            break_graph()
    # output region: next written by the next SP step's last layer behind all its barriers
    out = [_pc_all_gather(lm.norm(stream.to(lm.operator_dtype)).to(lm.operator_dtype), _PC.offs[5])[:T]]
    if ctx is not None:
        torch.cuda.current_stream().wait_stream(_PC.gside)
        out.append(_pc_all_gather(_DRAFT.model.hidden_norm(ctx), _PC.offs[5] + _PC_TMAX * _HIDDEN * 2)[:T])
    _pc_barrier()
    _pfc_end()
    return out[0] if ctx is None else (out[0], out[1:])
_W4 = _NS(bf={})
EP_MIN_TOKENS = 640
EP_MIN_MOVE, EP_PULL_ROWS, EP_EXPERT_ROWS = 64, 96, 44  # an expert's weight stream costs ~44 rows of its compute
EP_FULL_GRID_TOKENS = 6144
_EP_SLOTS = 2
_EP = _NS(layers={})
_EMB = _NS()
def _embed_forward(self, input_):
    """Input embedding without the all-reduce (bitwise to stock's)."""
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    if self is not _EMB.module or not input_.is_cuda or get_attn_tp_context().input_scattered:
        return _EMB.stock(self, input_)
    ids = input_.reshape(-1).long()
    out = torch.empty(ids.shape[0], _HIDDEN, dtype=torch.bfloat16, device=ids.device)
    _CB.mod.embed_rows(ids, _EMB.bases, _EMB.rows, out)
    return out.view(*input_.shape, _HIDDEN)
def _ep_on(T):
    return EP_MIN_TOKENS <= T <= _PC_TMAX
_TWP_MIN_TOKENS = 64
_TWP_MAX_TOKENS = 4608
_TWP_COLD_ROWS = 64  # at most one 64-row twc unit per cold expert (the twc launch is sized for that)
def _ptr(t):
    return t.data_ptr() if t is not None else 0
def _w4a16_prep(experts, num_tokens, dev, topk_ids, nr, after=None):
    bf = _W4.bf.get(id(experts))
    topk = 8
    tw = bf is None and _TWP_MIN_TOKENS <= num_tokens <= _TWP_MAX_TOKENS
    mod = _W4.mod
    num_valid = num_tokens * topk
    ep = bf is None and _ep_on(num_tokens)  # NVFP4 layers only
    e_own = experts.num_local_experts
    e_tot = e_own + (_EP_SLOTS if ep else 0)
    cap = (num_valid + 63 * e_tot + 63) // 64 * 64
    units = cap // 64
    grid = max(1, min(4 * _W4.sms, (num_valid + 1023) // 1024))
    ids = topk_ids.to(torch.int32).contiguous()
    emap = bf[0] if bf else experts._expert_map
    i32 = dict(dtype=torch.int32, device=dev)
    local, counts, sorted_ids, expert_ids, num_post_pad, *tile_lists = (
        torch.empty(n, **i32) for n in ((num_tokens, topk), grid * 256, cap, units, 2, 1 + 2 * units, 1 + 2 * units))
    mod.ms3_moe_align_count(ids, nr, counts)
    plan, pulled_up, L = 0, None, None
    if ep:
        L = _EP.layers[id(experts)]
        mod.ms3_ep_plan(counts, _PC.rank, EP_MIN_MOVE, EP_PULL_ROWS, EP_EXPERT_ROWS, L[0], L[1], _EP.plan)
        with _fork(_EP.side):
            if after is not None:
                _EP.side.wait_stream(after)
            mod.ms3_ep_pull(_EP.plan, L[2], *L[3], 0, 2)
            pulled_up = _EP.side.record_event()
            mod.ms3_ep_pull(_EP.plan, L[2], *L[3], 2, 4)
        plan = _EP.plan.data_ptr()
    twl = torch.empty((2 * e_tot + 1 + units,), **i32) if tw else None
    mod.ms3_moe_align_scatter(ids, nr, emap, 0, local, counts, sorted_ids, expert_ids,
                              num_post_pad, *tile_lists, e_tot, plan, _ptr(twl), _TWP_COLD_ROWS, 0)
    return bf, tw, ep, e_own, e_tot, cap, sorted_ids, expert_ids, num_post_pad, tile_lists, plan, pulled_up, L, twl
def _w4a16_expert_outputs(experts, hidden_states, prep, push, ts):
    bf, tw, ep, e_own, e_tot, cap, sorted_ids, expert_ids, num_post_pad, tile_lists, plan, pulled_up, L, twl = prep
    topk, mod, main = 8, _W4.mod, torch.cuda.current_stream()
    hidden_states = hidden_states.contiguous()
    num_tokens, size_k = hidden_states.shape
    size_n = experts.intermediate_size if bf else experts.intermediate_size_per_partition
    num_valid = num_tokens * topk
    xs = hidden_states.new_empty((cap, size_k))
    act = hidden_states.new_empty((cap, size_n))
    mod.ms3_moe_gather(hidden_states, xs, sorted_ids, num_post_pad, num_valid, 4 * _W4.sms)
    down = xs[:num_valid]
    gathered = main.record_event()
    w13, w2 = (_w13(experts), _w2(experts)) if bf is None else ((experts.gate_up_proj,) * 3, (experts.down_proj,) * 3)
    _W4.nar.wait_stream(main)
    for q, narrow in ((0, 1), (0, 0), (1, 0), (1, 1)) if ep else ((0, 0), (0, 1), (1, 0), (1, 1)):
        x, y, w, ws, ws2, n, gated = (xs, act, *w13, 2 * size_n, 1) if q == 0 else (act, down, *w2, size_k, 0)
        w2nd = (L[3][2 * q], L[3][2 * q + 1], _EP.gs[q]) if ep else (w, ws.view(torch.uint8), ws2)
        if ep and not narrow:
            main.wait_event(pulled_up) if q == 0 else main.wait_stream(_EP.side)
        with torch.cuda.stream(_W4.nar if narrow else main):
            mod.ms3_moe_w4a16_var(x, y, w, ws.view(torch.uint8), ws2.view(torch.int16), *w2nd, sorted_ids, expert_ids,
                                  tile_lists[narrow], n, num_valid, _W4.sms, gated, narrow, e_own if ep else 1 << 30,
                                  int(bf is not None),
                                  plan if ep and gated and (narrow or num_tokens < EP_FULL_GRID_TOKENS) else 0,
                                  0 if gated else push, ts)
    if tw:
        _W4.cold.wait_event(gathered)
        with torch.cuda.stream(_W4.cold):
            _STATE.wide.wide_fused(xs, *w13, *w2, act, down, twl[:e_own + 1], sorted_ids, twl[2 * e_tot + 1:],
                                   twl[2 * e_tot:2 * e_tot + 1], _STATE.cnt, twl[e_tot:].data_ptr(), push, ts)
    main.wait_stream(_W4.nar)
    if tw:
        main.wait_stream(_W4.cold)
def _norm_args(ex):
    bf = _W4.bf.get(id(ex))
    return bf[1:] if bf is not None else (ex._post_expert_norm_weight, ex._post_expert_norm_eps,
                                          ex._post_expert_norm_weight_first)
_RECV_OFFS = (0, _PC_TMAX * _HIDDEN, _PC_TMAX * _HIDDEN * 3 // 2)
def _moe_push(mlp, x, ids, sc, nr, i, prep):
    ex, T, W = mlp.experts, x.shape[0], _PC.W
    Ts = T // W
    k = 1 + i % 2 if T <= _PC_TMAX // 2 else 0
    _w4a16_expert_outputs(ex, x, prep, _PC.peer_r[k].data_ptr(), Ts)
    _pc_barrier()
    recv = _pc_region(_PC.offs[0] + _RECV_OFFS[k], Ts * 8, _PC_MOE).view(Ts, 8, _PC_MOE)
    out = _fp4.fused_post_expert_norm_weighted_sum(recv, sc, *_norm_args(ex), True, ids)
    if k == 0:
        _pc_barrier()
    return out
_CHUNK = _HIDDEN // 8
_MAX_ROWS = 256
_MAX_ROWS_ONESHOT = 16
_MAX_ROWS_PROJ = 32
_RESIDENCY_MARGIN = 4
def _fused_boundary(op):
    kw = op.jit_kernel_kwargs(torch.bfloat16)
    alpha, beta = (kw[k].reshape(-1).contiguous() for k in ("alpha", "beta"))
    assert alpha.numel() == _HIDDEN and beta.numel() == _HIDDEN, "channel-wise residual gate expected"
    return _NS(args=(kw["post_weight"], kw["pre_weight"], alpha, beta, float(kw["post_eps"]), float(kw["pre_eps"]), 0),
               input_scale=kw["post_norm_is_input_scale"])
def _last_ffn_boundary(layer, final):
    # final norm on the bf16-rounded stream
    norm, gate = layer.post_feedforward_layernorm, layer.post_feedforward_residual_gate
    assert isinstance(norm, _ms.MuseSpark1xRMSNormWithInputScale) and norm.has_weight
    assert type(final) is _ms.MuseSpark1xRMSNorm and final.has_weight
    weight, fw = (n._get_effective_weight().contiguous() for n in (norm, final))
    alpha, beta = (t.reshape(-1).contiguous() for t in (gate._alpha, gate._beta))
    assert weight.dtype == fw.dtype == torch.bfloat16 and alpha.dtype == beta.dtype == torch.float32
    assert weight.numel() == fw.numel() == alpha.numel() == beta.numel() == _HIDDEN
    return _NS(args=(weight, fw, alpha, beta, float(norm.eps), float(final.eps), 1))
_CB = _NS(layer_of={})
def _boundary(st, b, x, w, stream, attn, want_router=False):
    rows = stream.shape[0]
    if attn:
        name = "reduce1" if w is not None and rows <= _MAX_ROWS_ONESHOT else "reduce2"
    else:
        name = "gather"
    out = torch.empty(rows, _HIDDEN, dtype=torch.bfloat16, device=x.device)
    router = torch.empty(rows, _HIDDEN, dtype=torch.float32, device=x.device) if want_router else None
    getattr(st.mod, name)(x, w, stream, stream, out, router, *b.args,
                          None if attn else _aux_take(rows, stream), None, None, None, 0.0, 0, None)
    return (out, router) if attn else out
_ATTN = _NS(copy=None)
def _attn_ng8(T, width):
    return int(T * width * 2 // 8 > _ATTN.sms * 256)
def _attn_own(attn, q8, o_gate):
    T, layer, be = q8.shape[0], attn.attn, get_attn_backend()
    B, meta = T // 8, be.forward_metadata
    if (T % 8 or not 1 <= B <= 32 or meta is None or meta.max_seq_len_q != 8
            or getattr(be, "topk", 1) > 1 or getattr(meta, "local_attn_metadata", None) is not None
            or getattr(be, "page_size", 0) != 1):
        return None
    swa = _is_swa(attn)
    pt, seq = meta.swa_page_table if swa else meta.page_table, meta.cache_seqlens_int32
    if (pt is None or seq is None or swa and getattr(meta, "swa_spec_metadata", None) is not None
            or pt.dtype != torch.int32 or pt.stride(1) != 1 or seq.shape != (B,) or not q8.is_contiguous()):
        return None
    pool, ng = get_token_to_kv_pool(), attn._fused_o_norm_gate
    out = torch.empty(T, q8.shape[1], dtype=torch.bfloat16, device=q8.device)
    fuse = (ng._use_o_gate and ng._use_o_norm and not ng._o_norm.has_weight and o_gate.stride(1) == 1
            and o_gate.shape == out.shape and o_gate.stride(0) % 4 == 0 and o_gate.data_ptr() % 8 == 0)
    grid = _ATTN.grid if B > 1 and not swa else _ATTN.grid1
    _ATTN.mod.attn_verify(q8, pool.get_key_buffer(layer.layer_id).data_ptr(),
                          pool.get_value_buffer(layer.layer_id).data_ptr(), pt.data_ptr(), seq.data_ptr(), out,
                          *[b.data_ptr() for b in _ATTN.bufs], B, pt.stride(0), layer.tp_k_head_num,
                          layer.sliding_window_size if swa else -1, layer.scaling, grid,
                          o_gate.data_ptr() if fuse else 0, o_gate.stride(0), ng._eps, _attn_ng8(T, q8.shape[1]))
    return out if fuse else ng(out, o_gate)
def _cb_attention_core(attn, positions, hidden_states, forward_batch):
    if not forward_batch.forward_mode.is_target_verify() or not _owns_attention(attn):
        return _attn_gated(attn, positions, forward_batch, attn.qkv_proj(hidden_states)[0])
    kv_store = _kv_store(attn, forward_batch.out_cache_loc)
    t = hidden_states.shape[0]
    fused = (t <= _QKV_FUSED_MAX_T and hidden_states.is_contiguous() and hidden_states.data_ptr() % 16 == 0
             and _qk_store_ok(positions, hidden_states, kv_store))
    w = attn.qkv_proj.weight
    qkv = hidden_states.new_empty(t, w.shape[0])
    part = (_ks(hidden_states, w) if not fused and t <= _KS_QKV_MAX_T and hidden_states.is_contiguous()
            and _qk_store_ok(positions, qkv, kv_store) else None)
    if not fused and part is None:
        qkv = attn.qkv_proj(hidden_states)[0]
    _, k, v, o_gate = qkv.split([attn.q_size, attn.kv_size, attn.kv_size, attn.q_size], dim=-1)
    if fused or part is not None or _qk_store_ok(positions, qkv, kv_store):
        q = _qk_store(attn, positions, qkv, kv_store, hidden_states if fused else None, part)
    else:
        q, k = _qk_norm(attn, qkv, positions, None)
        kv_store = None
    if kv_store is not None and (out := _attn_own(attn, q, o_gate)) is not None:
        return out
    return attn._fused_o_norm_gate(attn.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None), o_gate)
_AUX = _NS(want=False, out=None)
def _aux_take(rows, stream):
    if not _AUX.want:
        return None
    _AUX.out = torch.empty(rows, _HIDDEN, dtype=torch.bfloat16, device=stream.device)
    return _AUX.out
_BF16_UP_CFG = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=1, num_warps=4, num_stages=6)
def _bf16_raw(experts, x, scores, local_ids):
    from sglang.srt.layers.moe.moe_runner.triton_utils import fused_experts, override_config
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    with override_config(_BF16_UP_CFG if x.shape[0] <= 16 else None):
        topk = StandardTopKOutput(topk_weights=scores, topk_ids=local_ids, router_logits=None)
        return fused_experts(hidden_states=x, w1=experts.gate_up_proj, w2=experts.down_proj, topk_output=topk,
                             moe_runner_config=experts._triton_runner_config)
def _cb_layer_forward(layer, positions, stream, attn_input, forward_batch):
    st = _CB
    ab, fb, w_local = st.layer_of[id(layer)]
    rows = stream.shape[0]
    attn = layer.self_attn
    x = _cb_attention_core(attn, positions, attn_input, forward_batch).contiguous()
    split2 = _ms._use_split_bf16_router(rows)
    proj = rows <= _MAX_ROWS_PROJ
    # MoE routes in fp32: the boundary writes the fp32 router input
    ffn_input, router_input = _boundary(st, ab, *((x, attn.o_proj.weight) if proj else
                                                  (attn.o_proj(x, skip_all_reduce=True)[0], None)),
                                        stream, True, want_router=not split2)
    mlp = layer.mlp
    ex = mlp.experts
    expert_out = _forward_experts(mlp, ffn_input, router_input, split2)
    if isinstance(expert_out, tuple):
        if rows <= _FIN_MAX_ROWS:
            return stream, _ffn_fin_boundary(st, fb, expert_out, ex, w_local, stream, _aux_take(rows, stream))
        reduced = _moe_rs(st, expert_out, ex)
    else:
        reduced = tensor_model_parallel_all_reduce(expert_out).contiguous()
    if not proj:
        y = _ks(reduced, w_local) if reduced.is_contiguous() else None
        reduced = bf16_gemm_dispatch(reduced, w_local, None) if y is None else y
    return stream, _boundary(st, fb, reduced, w_local if proj else None, stream, False)
@contextlib.contextmanager
def _agree(what):
    err = None
    try:
        yield
    except BaseException as e:
        err = e
    flag = torch.tensor([err is not None], dtype=torch.int32)
    dist.all_reduce(flag, group=get_tp_group().cpu_group)
    if flag.item():
        raise RuntimeError(f"{what} failed: {err!r}" if err is not None else f"{what} failed on another rank") from err
# module path -> (shape, dtype); all contiguous
_LAYER_WEIGHTS = {
    "self_attn.qkv_proj": ((2304, _HIDDEN), torch.bfloat16),
    "self_attn.o_proj": ((_HIDDEN, _CHUNK), torch.bfloat16),
    "mlp.pre_expert_proj": ((4096, _HIDDEN), torch.bfloat16),
    "mlp.post_expert_proj": ((_HIDDEN, 4096), torch.bfloat16),
    "mlp.gate": ((256, _HIDDEN), torch.float32),
}
def _is(t, shape, dtype=torch.bfloat16):
    return tuple(t.shape) == shape and t.dtype == dtype and t.is_contiguous()
def _release():
    """Drops every buffer the holders keep: a failed setup or check must not pin them through a kept traceback."""
    for h in list(globals().values()):
        if isinstance(h, _NS):
            h.__dict__.clear()
def setup(self):
    try:
        _setup(self)
    except BaseException as e:
        _release()
        x = e
        while x is not None:
            traceback.clear_frames(x.__traceback__)
            x = x.__cause__ or x.__context__
        raise
def _setup(self):
    # each step raises on all ranks at once
    lm = self.language_model
    tp = get_tp_group()
    W, r, pc, cb = tp.world_size, tp.rank_in_group, _PC, _CB
    _EMB.body = self
    with _agree("local setup"):
        exs, ptrs, handles = _setup_local(lm, tp, W, r)
        _draft_setup(lm)
    _pfc_setup(lm)
    cb.buf, cb.symm, mc, peers = _symmetric(int(cb.mod.buf_bytes()))
    dev = cb.buf.device
    cb.buf.zero_()
    cb.counter = torch.zeros(128, dtype=torch.uint32, device=dev)  # kMaxBlocks
    _RR.side, _W4.cold, _W4.nar = _stream(), _stream(), _stream()
    pc.offs = [0]
    for n in (_PC_TMAX * _HIDDEN * 2, _PC_TMAX * _PC_MOE * 2, _PC_TMAX * _PC_TOPK_COLS * 4, _PC_ALIGN,
              _PC_TMAX * _HIDDEN // 8 * 2, 2 * _PC_TMAX * _HIDDEN * 2):
        pc.offs.append(pc.offs[-1] + n)
    pc.buf, pc.symm, pc.mc, bases = _symmetric(-(-pc.offs.pop() // _PC_ALIGN) * _PC_ALIGN)
    pc.ce_side, pc.gside, pc.rside, pc.rside2 = _stream(), _stream(), _stream(), _stream()
    swa = [_is_swa(layer.self_attn) for layer in lm.layers]
    odd = range(1, len(swa), 2)
    for i in sorted([*range(0, len(swa), 2), *[j for j in odd if swa[j]]]):
        wo = tp.all_gather(lm.layers[i].self_attn.o_proj.weight.reshape(1, -1), dim=0).view(W, _HIDDEN, -1)
        pc.wo[i] = wo[[(r + 1 + j) % W for j in range(W - 1)]].transpose(0, 1).reshape(_HIDDEN, -1)
        del wo
    pc.wo_src = {i: lm.layers[i].self_attn.o_proj.weight.t().contiguous() for i in odd if not swa[i]}
    assert pc.wo_src, "no full-attention odd layer"
    wb, pc.wb_symm, pc.wo_mc, _ = _symmetric(_HIDDEN * _HIDDEN // 8 * 2 * W)
    allh = [None] * W
    dist.all_gather_object(allh, handles, group=tp.cpu_group)
    nf = len(exs)
    gs = torch.stack([torch.stack([ex.w13_weight_scale_2, ex.w2_weight_scale_2]) for ex, _ in exs])
    gs = tp.all_gather(gs.view(1, -1), dim=0).view(W, nf, 2, 32).permute(1, 2, 0, 3).reshape(nf, 2, 256)
    _EP.side = _stream()
    with _agree("setup buffers"):
        ss = [_RR.side, _W4.cold, _W4.nar, pc.ce_side, pc.gside, pc.rside, pc.rside2, _EP.side]
        assert len({x.cuda_stream for x in ss + [_SPARE[x] for x in ss]}) == 16, "side streams alias each other"
        cb.mod.bind_transport(torch.tensor(peers + [cb.buf.data_ptr(), mc]), cb.counter, r)
        pc.base = pc.buf.data_ptr()
        assert pc.mc and pc.wo_mc and not any(a % 16 for a in (pc.base, pc.mc, pc.wo_mc, *bases, *map(_ptr, pc.wo_src.values()))), (
            "symmetric buffer without multicast or misaligned")
        i32 = dict(dtype=torch.int32, device=dev)
        pc.buf.zero_()
        fl = pc.offs[3]
        pc.fl_local, pc.fl_mc = pc.base + fl, pc.mc + fl
        pc.epoch = torch.zeros(1, **i32)
        pc.peer_w, pc.peer_o = (torch.tensor([b + pc.offs[j] for b in bases], dtype=torch.int64) for j in (0, 4))
        pc.peer_r = torch.stack([pc.peer_w + o for o in _RECV_OFFS]).to(dev)
        pc.ce_flags = pc.base + fl + 128
        pc.ce_epoch = torch.zeros(1, **i32)
        pc.dg_flags, pc.dg_epoch = fl + 4096, torch.zeros(2 * 17 * 16, **i32)  # [epoch, exits] per block
        assert torch.cuda.get_device_properties(dev).multi_processor_count == 132  # dg_gemm's grid, all resident
        pc.dg_ids = {}  # one flag block per layout: every launch of a block adds to the same flags
        for T in range(8, _PC_TMAX + 1, 8):
            if (p := _dg_plan(T)) is not None:
                pc.dg_ids.setdefault(_dg_layout(p, T // 8), len(pc.dg_ids))
        assert len(pc.dg_ids) <= 17 * 16 and all(g * c <= 128 for g, c in pc.dg_ids)
        pc.flag_ptrs = torch.tensor([b + fl + 128 + 4 * r for b in bases], dtype=torch.int64)
        pc.push_cnt = torch.zeros(W, **i32)
        pc.wo_buf = wb.view(torch.bfloat16).view(-1, _HIDDEN)
        slots = [torch.empty((_EP_SLOTS,) + t.shape[1:], dtype=t.dtype, device=dev) for t in exs[0][1]]
        peers = [ptrs if w == r else list(_EP.ipc.batch_open_handles(h)) for w, h in enumerate(allh)]
        _EMB.bases = torch.tensor([p[-1] for p in peers], dtype=torch.int64)
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding as V
        _EMB.stock = vars(V)["forward"]
        assert _EMB.stock is not _embed_forward
        V.forward = _embed_forward
        for i, (ex, _) in enumerate(exs):
            src = torch.tensor([p[4 * i + q] for p in peers for q in range(4)], dtype=torch.int64)
            g = gs[i].view(torch.int16)
            _EP.layers[id(ex)] = (g[0].contiguous(), g[1].contiguous(), src, slots)
        _EP.plan = torch.zeros(2048, dtype=torch.uint8, device=dev)
        _EP.gs = _EP.plan[0:8].view(torch.int16).view(2, _EP_SLOTS)
        tmax = _PC_TMAX // W
        d = torch.empty((tmax, _HIDDEN), dtype=torch.bfloat16, device=dev)
        for nk, wf, t0, m in ((1, next(iter(pc.wo.values())), _LWO_MIN_TOKENS, _SPG_ACC),
                              (0, pc.wo_buf, _WOP_MIN_TOKENS, _SPG_ACC & ~_SPG_ACC_BIT)):
            x = d.new_empty((tmax, wf.shape[nk]))
            for Ts in range(t0 // W, tmax + 1):
                rc = _lt_gemm(x[:Ts], wf, d[:Ts], nk, Ts, m | 1 << 10)
                assert rc == 0, f"no cuBLASLt plan for the local o_proj at {Ts} rows (nk {nk}): {rc}"
        _lg_setup(lm)
        torch.cuda.synchronize()  # zeroed before any rank leaves
_DRAFT = _NS()
_DRAFT_FC_ROWS = 256  # draft_gather slot rows
def _draft_project(self, target_hidden):
    if target_hidden.shape[-1] == self.config.hidden_size:  # projected by SP prefill
        return target_hidden
    w, nrm = self.fc.weight[_PC.rank * 1024:][:1024], self.hidden_norm
    out = target_hidden.new_empty(target_hidden.shape[0], _HIDDEN)
    for a in range(0, out.shape[0], _DRAFT_FC_ROWS):
        _CB.mod.draft_gather(torch.nn.functional.linear(target_hidden[a:a + _DRAFT_FC_ROWS], w), nrm.weight,
                             out[a:a + _DRAFT_FC_ROWS], nrm.variance_epsilon)
    return out
def _draft_kp(x, conv):
    return torch.nn.functional.linear(x, _DRAFT.kp[id(conv)])
def _dconv(h, coef, conv):
    y = torch.empty_like(h)
    _CB.mod.dconv(h, coef, conv.base_kernel[0], y)
    return y
def _draft_boundary(part, coef, conv, norm, residual):
    y, r = torch.empty_like(part), torch.empty_like(part)
    _CB.mod.draft_boundary(part, coef, conv.base_kernel[1], residual, r, norm.weight, y, norm.variance_epsilon)
    return y, r
def _draft_attn(layer, q, k, v, fb):
    """The backend's KV store, then FA3 straight on the strided q (the backend copies q and runs FA4 + a combine)."""
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    be = get_attn_backend()
    md = be.forward_metadata
    if not fb.forward_mode.is_target_verify() or md.swa_spec_metadata is not None or md.image_token_ranges is not None:
        return layer(q, k, v, fb)
    H, D, w = layer.tp_q_head_num, layer.head_dim, layer.sliding_window_size
    be.token_to_kv_pool.set_kv_buffer(layer, KVWriteLoc.for_layer(fb, layer, swa_loc=md.swa_out_cache_loc),
                                      k.view(-1, 1, D), v.view(-1, 1, D), None, None)
    kc, vc = be.get_paged_mha_kv_cache(layer)
    return _ATTN.fa(q=q.view(-1, H, D), k_cache=kc, v_cache=vc, page_table=md.page_table,
                    cache_seqlens=md.cache_seqlens_int32, cu_seqlens_q=md.cu_seqlens_q, max_seqlen_q=md.max_seq_len_q,
                    softmax_scale=layer.scaling, causal=False, window_size=(w, w), num_splits=be.num_splits,
                    ver=3).view(-1, H * D)
def _draft_forward(self, input_ids, positions, forward_batch, input_embeds=None, get_embedding=False,
                   pp_proxy_tensors=None):
    M = 0 if input_embeds is None else input_embeds.shape[0]
    if not (0 < M <= 256 and M % 8 == 0):
        return _DRAFT.fwd(self, input_ids, positions, forward_batch, input_embeds, get_embedding, pp_proxy_tensors)
    r = input_embeds
    h = self.layers[0].input_layernorm(r)
    for i, L in enumerate(self.layers):
        at, ac, mc, mlp = L.self_attn, L.attention_conv, L.mlp_conv, L.mlp
        ca = _draft_kp(h, ac)
        x = _dconv(h, ca, ac)
        qkv = at.qkv_proj(x)[0]
        _DRAFT.qk_norm_rope(qkv, positions, at.q_norm.weight, at.k_norm.weight, at.rotary_emb.cos_sin_cache,
                            at.num_heads, at.num_kv_heads, at.head_dim, at.q_norm.variance_epsilon)
        q, k, v = qkv.split([at.q_size, at.kv_size, at.kv_size], dim=-1)
        o = at.o_proj.quant_method.apply(at.o_proj, _draft_attn(at.attn, q, k, v, forward_batch))
        h, r = _draft_boundary(o, ca, ac, L.post_attention_layernorm, r)
        cm = _draft_kp(h, mc)
        x = _dconv(h, cm, mc)
        x = mlp.act_fn(mlp.gate_up_proj(x)[0])
        nrm = self.layers[i + 1].input_layernorm if i + 1 < len(self.layers) else self.norm
        h, r = _draft_boundary(mlp.down_proj.quant_method.apply(mlp.down_proj, x), cm, mc, nrm, r)
    return _DRAFT.lpo(next_token_logits=None, hidden_states=h)
def _draft_setup(lm):
    from sglang.srt.models import dflash as _df
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
    from sglang.kernels.ops.attention.table_qk_norm_rope import table_qk_norm_rope_
    cls = _df.DFlashDraftModel
    f, m, w = sys._getframe(1), None, None
    while f is not None and m is None:
        if "/sglang/srt/managers/" in f.f_code.co_filename and f.f_code.co_varnames[:1] == ("self",):
            w = getattr(f.f_locals["self"], "draft_worker", None)
            m = w.draft_model if isinstance(w, DFlashWorkerV2) else None
        f = f.f_back
    be = w.draft_model_runner.attn_backend
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.radix_attention import AttentionType
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
    _ATTN.fa = flash_attn_with_kvcache
    assert (type(be) is FlashAttentionBackend and be.page_size == 1 and be.topk <= 1 and not be.use_mla
            and not be.use_sliding_window_kv_pool and be.kv_cache_dtype_str == "auto" and not be.fa_skip_kv_cache
            and be.local_attn_builder is None and not getattr(w, "use_compact_draft_cache", True)), "draft attention"
    for L in m.layers:
        a = L.self_attn.attn
        assert (a.attn_type == AttentionType.ENCODER_ONLY and a.sliding_window_size >= 0 and not a.logit_cap
                and a.k_scale is None and a.v_scale is None and a.tp_k_head_num == 1 and not a.is_cross_attention
                and be.token_to_kv_pool.get_key_buffer(a.layer_id).dtype == torch.bfloat16), "draft attention layer"
    f = w = be = None
    _DRAFT.model = m
    _DRAFT.taps = {i: j for j, i in enumerate(sorted(lm.layers_to_capture))}
    assert len(_DRAFT.taps) > 1, "a context of one tap has the projected width: _draft_project would skip fc"
    assert (isinstance(m, cls) and not m.quantizable and m.fc.bias is None and m.num_context_features == len(_DRAFT.taps)
            and _is(m.fc.weight, (_HIDDEN, len(_DRAFT.taps) * _HIDDEN))), "DFlash draft with a bf16 fc over the taps"
    n = m.hidden_norm
    assert (type(n).__name__ == "RMSNorm" and not n.cast_x_before_out_mul and n.variance_size_override is None
            and _is(n.weight, (_HIDDEN,))), "the draft's hidden_norm is a plain bf16 RMSNorm (draft_gather's norm)"
    _DRAFT.stock = vars(cls)["project_target_hidden"]  # the original method, kept for reference
    cls.project_target_hidden = _draft_project
    from sglang.srt.layers.layernorm import GemmaRMSNorm
    assert not any(isinstance(n, GemmaRMSNorm) for n in m.modules()), "draft boundaries take plain RMSNorm weights"
    _DRAFT.qk_norm_rope = table_qk_norm_rope_
    _DRAFT.fwd, _DRAFT.lpo = vars(cls)["forward"], _df.LogitsProcessorOutput
    cls.forward = _draft_forward
    r, _DRAFT.kp = get_tp_group().rank_in_group, {}
    for L in m.layers:
        at = L.self_attn
        assert (at.use_table_qk_norm_rope and at.v_scale is None and at.attention_sink_bias is None
                and at.o_proj.bias is None and type(L.mlp.act_fn) is _df.SiluAndMul), "plain draft layer"
    for c in (c for L in m.layers for c in (L.attention_conv, L.mlp_conv)):
        w, g = c.kernel_projection.weight, c.num_groups
        assert w.shape == (4 * g, 8 * 1024) and (g, c.taps, c.group_size, c.block_size) == (512, 2, 16, 8), "draft conv"
        _DRAFT.kp[id(c)] = torch.cat([w[:2 * g], w[2 * g + 64 * r:][:64], w[3 * g + 64 * r:][:64]])
_LG = _NS()
def _xchg(x):
    n = x.numel() * x.element_size()
    src = x.contiguous().view(-1).view(torch.uint8)
    if n % 16:
        src = torch.nn.functional.pad(src, (0, 16 - n % 16))
    dst = torch.empty(8, src.numel(), dtype=torch.uint8, device=x.device)
    _CB.mod.xchg(src, dst)
    return dst[:, :n].contiguous().view(x.dtype).view(8, *x.shape)
def _tp_sync(self, site, values):
    """Replaces SpecTpSync.sync: rank 0's values on every rank."""
    if site in self._sites:
        if self._tp_group is not _LG.group or values.dtype not in (torch.int32, torch.int64):  # xchg: 0x80000000 -> 0
            self._tp_group.broadcast(values, src=0)
        else:
            values.copy_(_xchg(values)[0])
    return values
def _deferred_argmax(self, logits):
    """Replaces LogitsProcessor.deferred_argmax."""
    from sglang.kernels.ops.sampling.softcap_row_argmax import softcap_row_argmax
    num_tokens, shard_width = logits.shape
    col_offset = _PC.rank * shard_width
    valid_width = max(0, min(shard_width, self.vocab_size - col_offset))
    gathered = _xchg(softcap_row_argmax(logits, self.final_logit_softcapping, valid_width, col_offset))
    best_rank = gathered[..., 0].argmax(dim=0, keepdim=True)
    return gathered[..., 1].gather(0, best_rank).squeeze(0).long()
def _gather_softcap_fused(self, logits, logits_metadata, use_buffer):
    """Replaces LogitsProcessor._gather_softcap_fused."""
    from sglang.kernels.ops.activation.softcap import gathered_softcap_logits
    num_tokens, shard_width = logits.shape
    if num_tokens * _PC.W > _PC_TMAX * _HIDDEN // (2 * shard_width) or not logits.is_contiguous():
        return _LG.gather(self, logits, logits_metadata, use_buffer)
    _pc_barrier()  # peers done reading region 0
    gathered = _pc_all_gather(logits, _PC.offs[0]).view(_PC.W, num_tokens, shard_width)
    _pc_barrier()
    width = min(self.vocab_size, _PC.W * shard_width)
    output = logits_metadata.next_token_logits_buffer if use_buffer else None
    if output is None or tuple(output.shape) != (num_tokens, width):
        output = torch.empty((num_tokens, width), dtype=torch.float32, device=logits.device)
    output = gathered_softcap_logits(gathered, self.final_logit_softcapping, output)
    _pc_barrier()  # a peer's next prefill may write region 0
    return output
def _lg_setup(lm):
    from sglang.srt.distributed.parallel_state import get_parallel
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.speculative.spec_tp_sync import SpecTpSync
    group = _LG.group = get_parallel().tp_group
    assert group.world_size == _PC.W and group.rank_in_group == _PC.rank, "logits group = the TP group"
    _LG.argmax, _LG.gather = vars(LogitsProcessor)["deferred_argmax"], vars(LogitsProcessor)["_gather_softcap_fused"]
    LogitsProcessor.deferred_argmax, LogitsProcessor._gather_softcap_fused = _deferred_argmax, _gather_softcap_fused
    SpecTpSync.sync = _tp_sync
def _setup_local(lm, tp, W, r):
    assert W == 8 and tp.pynccl_comm is not None, f"TP{W} with pynccl expected"
    assert lm.config.hidden_size == _HIDDEN and torch.cuda.get_device_capability() == (9, 0), "sm_90a expected"
    assert _ms._use_split_bf16_router(SP_MIN_TOKENS), "split2 router expected on SM90"
    assert torch.get_float32_matmul_precision() == "high", "fp32 router matmul precision is not 'high'"
    dev = lm.layers[0].self_attn.qkv_proj.weight.device
    _SPG.sms = _W4.sms = _ATTN.sms = sms = torch.cuda.get_device_properties(dev).multi_processor_count
    _PC.W, _PC.rank = W, r
    _STATE.wide = _jit("moe_decode/moe_w4a16_wide.cuh", "ms6_moe", "MS6_NS",
                       {"fused_sm": "ms6_moe_fused_small<1>", "fused_sm2": "ms6_moe_fused_small<2>",
                        "wide_fused": "ms6_moe_wide_fused"}, extra_dependencies=["cutlass"])
    _QKV.qkv_mod = _jit("qkv_verify.cuh", "ms2_qkv", "MS2_NS", ("store", "qkv_store"))
    _CB.mod = _jit("comm_boundary.cuh", "ms_cb", "MS_CB_NS", {
        "reduce1": "{ns}::CommBoundary<{ns}::kReduce1, true>::run",
        "reduce2": "{ns}::CommBoundary<{ns}::kReduce2, true>::run",
        "draft_boundary": "{ns}::draft_boundary",
        "draft_gather": "{ns}::draft_gather",
        "gather": "{ns}::CommBoundary<{ns}::kGather, true>::run",
        "moe_rs": "{ns}::moe_rs_run",
        **{n: "{ns}::" + n for n in ("check_residency", "gather_prep", "moe_front", "router_rank", "buf_bytes",
                                     "bind_transport", "sp_route", "embed_rows", "xchg", "dconv")}})
    _CB.mod.check_residency(_RESIDENCY_MARGIN)
    mod = _W4.mod = _jit("moe_w4a16_ffi.cuh", "ms3_w4a16", "MS3_NS", {
        f"ms3_{n}": f"ms3_{n}" for n in ("moe_gather", "moe_align_count", "moe_align_scatter", "moe_check_maps",
                                         "moe_w4a16_var", "ep_plan", "ep_pull")},
                         extra_dependencies=["cutlass"])
    _PC.dg = _jit("dg_gemm.cuh", "ms_dg", "MS_DG_NS", ("dg_gemm",), extra_dependencies=["cutlass"])
    _PC.mod = _jit("prefill_comm.cuh", "ms8_pc", "MS8_PC_NS", (
        "a2a_rows", "all_gather", "barrier", "ce_bump", "ce_wait", "push_rows", "reduce_scatter", "pre_norm"))
    _ATTN.mod = _jit("attn_fp8.cuh", "ms_attn", "ATTN_NS", {n: n for n in ("attn_verify", "pf_attention")},
                     extra_dependencies=["cutlass"])
    libdir = os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cu13", "lib")
    _SPG.mod = _jit("sp_lt.cuh", "ms8_splt", "MS8_SPLT_NS", ("gemm",),
                    extra_ldflags=[f"-L{os.path.abspath(libdir)}", "-l:libcublasLt.so.13"])
    _SPG.ws, _PC.ws2 = (torch.empty(_SPG_WS_LIMIT, dtype=torch.uint8, device=dev) for _ in range(2))
    i32, f32, b16 = (dict(dtype=t, device=dev) for t in (torch.int32, torch.float32, torch.bfloat16))
    _STATE.cnt = torch.zeros(66, **i32)
    _QKV.comm = tp.ca_comm
    _QKV.no_rope = torch.empty(0, 64, **f32)
    _FRONT.logits = torch.zeros(_FRONT_MAX_T * 256, **f32)
    _FRONT.prep_ctr = torch.zeros(1, **i32)
    _RR.logits = torch.zeros(_RR_MAX_T * 256, **f32)
    _FIN.sync = torch.zeros(1, dtype=torch.int64, device=dev)
    _ATTN.grid = min(1024, 3 * sms)
    _ATTN.grid1 = 2 * sms
    _ATTN.bufs = (torch.empty(_ATTN.grid * 64 * 64, **f32), torch.empty(_ATTN.grid * 64, **f32), torch.empty(64, **i32))
    _ATTN.pf_bufs = (torch.empty(2 * sms * 192 * 64, **f32), torch.empty(2 * sms * 192, **f32))
    fp4s = []
    for i, layer in enumerate(lm.layers):
        attn, mlp = layer.self_attn, layer.mlp
        ex, a, op, last = mlp.experts, attn.attn, mlp._routing_op(), i + 1 == len(lm.layers)
        assert layer.is_moe_layer and mlp.pre_expert_proj is not None and mlp.post_expert_proj is not None, i
        assert mlp.router_in_fp32 and mlp.moe_tp_size == 1 and mlp.tp_size == W and mlp.top_k == 8, i
        for path, (shape, dtype) in _LAYER_WEIGHTS.items():
            assert _is(layer.get_submodule(path).weight, shape, dtype), (i, path)
        assert attn.qkv_proj.weight.data_ptr() % 16 == 0 and attn.use_o_gate and attn._fused_qk_norm is not None
        assert (attn.q_size, attn.kv_size, attn.head_dim) == (1024, 128, 64)
        for lin in (attn.o_proj, attn.qkv_proj):
            assert getattr(lin, "bias", None) is None and type(lin.quant_method).__name__ == "UnquantizedLinearMethod"
        if attn.rotary_emb is not None:
            cs = attn.rotary_emb.cos_sin_cache
            assert cs.dtype == torch.float32 and cs.dim() == 2 and cs.shape[1] == 64 and cs.is_contiguous()
            assert not attn.rotary_emb.is_neox_style
        assert (a.tp_q_head_num, a.tp_k_head_num, a.head_dim) == (8 * a.tp_k_head_num, a.tp_k_head_num, 64)
        assert a.logit_cap == 0 and a.k_scale is None and a.v_scale is None and not a.is_cross_attention, (
            "own attention: no softcap, unscaled FP8 K/V, self-attention only")
        ab = _fused_boundary(layer._fused_attn_boundary)
        assert not ab.input_scale and ab.args[0] is None is not ab.args[1]
        assert (layer._fused_ffn_boundary is None) == last
        fb = _last_ffn_boundary(layer, lm.norm) if last else _fused_boundary(layer._fused_ffn_boundary)
        assert last or fb.input_scale and fb.args[0] is not None is not fb.args[1]
        _CB.layer_of[id(layer)] = (ab, fb, mlp.post_expert_proj.weight[r * _CHUNK:(r + 1) * _CHUNK])
        assert op.router_score_normalization == "sigmoid" and op.local_expert_mapping is None
        assert op.num_valid_tokens is None and op.sol_topk_out is None
        assert op.expert_bias is not None and tuple(op.expert_bias.shape) == (256,)
        pn = mlp.pre_expert_norm
        assert pn is not None and ex.num_local_experts == 32 and ex.local_expert_offset == 32 * r, i
        f = _FRONT.per_mlp[id(mlp)] = _NS(wp=mlp.pre_expert_proj.weight[r * 512:(r + 1) * 512], off=32 * r,
                                          bias=op.expert_bias.float().contiguous(),
                                          norm=(pn._get_effective_weight(), float(pn.eps)))
        assert _is(f.norm[0], (4096,)) and f.norm[0].data_ptr() % 16 == 0
        m, e = op.router_output_multiplier, op.router_score_division_eps
        f.route = float(1.0 if m is None else m), float(op.route_scale), float(0.0 if e is None else e)
        _RR.wf[id(mlp)] = _rr_fragments(mlp.gate.weight.data, r)
        bf = isinstance(ex, _bf16.MuseSpark1xBf16Experts) and not ex.use_trtllm and ex.post_expert_norm is not None
        assert (bf or isinstance(ex, _fp4.MuseSpark1xFp4Experts)) and bf != bool(_owns_moe(mlp)), (
            "each MoE layer: NVFP4 experts we own, or BF16 experts on the W4A16 kernel")
        if bf:
            K, I = ex.expert_hidden_size, ex.intermediate_size
            for t, shp in ((ex.gate_up_proj, (32, 2 * I, K)), (ex.down_proj, (32, K, I))):
                assert _is(t, shp) and t.data_ptr() % 16 == 0, i
            assert I % 128 == 0 and K % 256 == 0 and ex.top_k == 8 and ex.num_experts == 256, i
            g = torch.arange(256, **i32)
            _W4.bf[id(ex)] = (torch.where((g >= 32 * r) & (g < 32 * r + 32), g - 32 * r, -1).to(torch.int32),
                              *ex._finalize_norm_params(ex.post_expert_norm))
            w4 = (ex.gate_up_proj,) * 2 + (ex.down_proj,) * 2
        else:
            K, I = ex.hidden_size, ex.intermediate_size_per_partition
            i4, f8 = torch.int32, torch.float8_e4m3fn
            for t, shp, dt in ((ex.w13_weight, (32, K // 16, 4 * I), i4), (ex.w2_weight, (32, I // 16, 2 * K), i4),
                               (ex.w13_weight_scale, (32, K // 16, 2 * I), f8),
                               (ex.w2_weight_scale, (32, I // 16, K), f8)):
                assert _is(t, shp, dt) and t.data_ptr() % 16 == 0, (i, shp)
            assert _is(ex.w13_weight_scale_2, (32,)) and _is(ex.w2_weight_scale_2, (32,)) and ex.top_k == 8, i
            assert ((2 * I, K), (K, I)) == _MOE_SHAPES and ex.global_num_experts == 256, i
            em = ex._expert_map
            ref = torch.full_like(em, -1)
            ref[32 * r:32 * r + 32] = torch.arange(32, dtype=ref.dtype, device=ref.device)
            assert torch.equal(em, ref) and em.numel() == 256 and em.dtype == torch.int32 and em.is_contiguous(), (
                "contiguous stock expert map")
            norm = ex.post_expert_norm
            assert norm is not None, "the Marlin path needs the post-expert norm"
            if ex._post_expert_norm is not norm:
                ex.set_post_expert_norm(norm)
            w4 = (*_w13(ex)[:2], *_w2(ex)[:2])
            fp4s.append((ex, w4))
        mod.ms3_moe_check_maps(torch.empty((64, K), **b16), *w4[:2], 2 * I, int(bf))  # raises on a bad map
        mod.ms3_moe_check_maps(torch.empty((64, I), **b16), *w4[2:], K, int(bf))
        w, eps, first = _norm_args(ex)
        assert first is True and _is(w, (4096,)), "weight-first bf16 post-expert norm"
        _FIN.norm[id(ex)] = (w, float(eps))
    assert fp4s, "no owned MoE layer"
    from sglang.kernels.ops.communication.all_reduce import IPCManager
    _EP.ipc = IPCManager()
    e = lm.embed_tokens
    si, rows = e.shard_indices, e.num_embeddings_per_partition
    assert (_is(e.weight, (rows, _HIDDEN)) and si.org_vocab_start_index == r * rows and si.num_org_vocab_padding == 0
            and si.org_vocab_end_index == (r + 1) * rows and si.added_vocab_start_index == si.added_vocab_end_index
            and e.output_dtype in (None, torch.bfloat16) and not e.use_attn_tp_group), "even vocab-parallel embedding"
    from sglang.srt.models.muse_spark_omni import _NormalizedEmbedding as NE
    _EMB.module, _EMB.rows, _EMB.fwd = e, rows, vars(NE)["forward"]
    assert _EMB.fwd is not _embed_rows
    NE.forward = _embed_rows
    ptrs = [t.data_ptr() for _, w in fp4s for t in w] + [e.weight.data_ptr()]
    return fp4s, ptrs, [(list(h), int(o)) for h, o in _EP.ipc.batch_get_handles(ptrs)]
_FRONT_MAX_T = 32
_FRONT_TF32_TOKENS = range(2, 9)  # stock's cuBLAS: TF32 GEMM at 2..8 fp32 rows
_FRONT = _NS(per_mlp={})
def _fin_norm(experts, rows):
    return (*_FIN.norm[id(experts)], int(rows < 32 and id(experts) in _W4.bf))
def _moe_rs(st, raw, experts):
    xo, scores, ids = raw
    out = xo.new_empty(xo.shape[0], 4096)
    st.mod.moe_rs(xo, scores.contiguous(), ids, *_fin_norm(experts, xo.shape[0]), out)
    return out
_FIN_MAX_ROWS = 8
_FIN = _NS(norm={})
def _ffn_fin_boundary(st, b, raw, experts, w, stream, aux=None):
    xo, scores, ids = raw
    out = xo.new_empty(xo.shape[0], _HIDDEN)
    st.mod.gather(xo, w, stream, stream, out, None, *b.args, aux, scores.contiguous(), ids,
                  *_fin_norm(experts, xo.shape[0]), _FIN.sync)
    return out
def _moe_front(mlp, hidden_states, router_input, use_split2):
    st, f = _CB, _FRONT.per_mlp[id(mlp)]
    t, dev = hidden_states.shape[0], hidden_states.device
    out = hidden_states.new_empty(t, 4096)
    weights, ids, packed = _topk_bufs(t, dev)
    prep = (hidden_states.new_empty(t, 4096), torch.empty(16 * t + 66 + t // 2, dtype=torch.int32, device=dev))
    st.mod.moe_front(hidden_states, None if use_split2 else router_input, f.wp, mlp.gate.weight, f.bias,
                     _FRONT.logits, out, weights, ids, packed, *f.route,
                     prep[0], *f.norm, f.off, prep[1], _FRONT.prep_ctr)
    return out, weights, ids, packed, prep
def _gather_prep(mlp, local, topk_ids, want_xg=True):
    st = _CB
    t = local.shape[0]
    i32 = dict(dtype=torch.int32, device=local.device)
    e = mlp.experts.num_local_experts
    ns = t * 8
    normed = local.new_empty(t, 4096)
    lids, offsets, slots, unit_info, num_units = (
        torch.empty(n, **i32) for n in ((t, 8), e + 1, ns, e + ns // 64, 1))
    x_g = local.new_empty(ns, 4096) if want_xg else None
    ids = topk_ids.to(torch.int32)
    f = _FRONT.per_mlp[id(mlp)]
    st.mod.gather_prep(local.contiguous(), ids.contiguous().view(-1), f.off, *f.norm, normed, x_g, lids.view(-1),
                       offsets, slots, unit_info, num_units)
    out = (normed, lids, offsets, slots, unit_info, num_units)
    return out + (x_g,) if want_xg else out
_RR = _NS(wf={})
_RR_MIN_T = 33
_RR_MAX_T = 256
def _router_rank(mlp, hidden_states):
    st, f = _CB, _FRONT.per_mlp[id(mlp)]
    weights, ids, packed = _topk_bufs(hidden_states.shape[0], hidden_states.device)
    st.mod.router_rank(hidden_states, mlp.gate.weight, _RR.wf[id(mlp)], f.bias, _RR.logits, weights, ids, packed,
                       *f.route)
    return weights, ids, packed
def _topk_bufs(t, dev):
    return (torch.empty(t, 8, dtype=torch.float32, device=dev),
            *(torch.empty(t, 8, dtype=torch.int32, device=dev) for _ in range(2)))
def _pre_local(mlp, hidden_states):
    wp = _FRONT.per_mlp[id(mlp)].wp
    t = hidden_states.shape[0]
    out = torch.empty(t, wp.shape[0], dtype=torch.bfloat16, device=hidden_states.device)
    if not _lt_gemm(hidden_states, wp, out, 1, t, 2, _SPG.sms - 48):
        return out
    from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_local
    return gemm_local(_QKV.comm, hidden_states, mlp.pre_expert_proj.weight)
def _rr_fragments(w, rank):
    wr = w[rank * 32:(rank + 1) * 32].float()
    hi = wr.to(torch.bfloat16)
    lo = (wr - hi.to(torch.float32)).to(torch.bfloat16)
    def order(t):
        return t.view(4, 8, 8, 2, 16, 4, 8).permute(2, 3, 4, 0, 1, 5, 6)
    return torch.stack([order(hi), order(lo)], dim=6).contiguous().view(-1)
def _input_norm(lm, x):
    # one bf16 rounding as F.rms_norm
    from sglang.kernels.ops.layernorm.rmsnorm_fp32 import rmsnorm_fp32
    n = lm.layers[0].input_layernorm
    w = n._get_effective_weight()
    stream = x.to(lm.residual_dtype, copy=True)
    if x.dtype != torch.bfloat16 or lm.operator_dtype != torch.bfloat16 or w is None or not x.is_contiguous():
        return stream, lm.layers[0].self_attn_input_norm(stream)
    return stream, rmsnorm_fp32(x, w, n.eps)
def _sp_graph_scope():
    from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_full_prefill_graph, is_in_prefill_graph_scope
    return is_in_prefill_graph_scope() and not is_in_full_prefill_graph()
def _sp_ok(fb, T):
    fm = fb.forward_mode
    return (fm.is_extend() and not fm.is_target_verify() and SP_GRAPH_MIN_TOKENS <= T <= _PC_TMAX and T % _PC.W == 0
            and get_global_experts_capturer() is None and not getattr(fb, "attn_tp_sequence_sharded", False))
def _embed_rows(self, input_ids):
    """SP prefill-graph replay: no rows (the captured SP forward embeds its own rows); else stock's."""
    fb = _current_batch.get()
    T = input_ids.shape[0]
    if not (self._embedding is _EMB.module and fb is not None and input_ids is fb.input_ids and _sp_graph_scope()
            and getattr(vars(_EMB.body).get("forward"), "__name__", "") == "replay_layer_forward"
            and fb.input_embeds is not None and fb.input_embeds.shape == (T, _HIDDEN) and input_ids.dtype == torch.int64
            and not _ms.layernorm_sp.runs_sp(fb.forward_mode) and _sp_ok(fb, T)):
        return _EMB.fwd(self, input_ids)
    return fb.input_embeds[:0]
def _sp_embed(input_ids, Ts, r):
    """This rank's rows of the normed text embedding (stock's VocabParallelEmbedding + embed_norm), in the graph."""
    g = torch.empty(Ts, _HIDDEN, dtype=torch.bfloat16, device=input_ids.device)
    _CB.mod.embed_rows(input_ids[r * Ts:(r + 1) * Ts], _EMB.bases, _EMB.rows, g)
    return _EMB.body.language_model.embed_norm(g)
def forward(self, input_ids, positions, forward_batch, input_embeds=None):
    lm, fm = self.language_model, forward_batch.forward_mode
    if input_embeds is None or _ms.layernorm_sp.runs_sp(fm):
        _own_meta(len(input_ids if input_embeds is None else input_embeds), None)
        return type(self).forward(self, input_ids, positions, forward_batch, input_embeds)
    T = input_embeds.shape[0]
    _unalias()
    if (T >= SP_MIN_TOKENS or _sp_graph_scope()) and input_embeds.dim() == 2 and _sp_ok(forward_batch, T):
        return _sp_forward(lm, input_ids, positions, forward_batch, input_embeds)
    small_extend = fm == _EXTEND and get_global_experts_capturer() is None
    if not ((fm.is_target_verify() or small_extend) and 1 <= T <= _MAX_ROWS):
        _own_meta(T, None)
        return type(self).forward(self, input_ids, positions, forward_batch, input_embeds)
    get_forward().set("sp_active", False)
    if small_extend:
        _pfc_begin(forward_batch, T, True)
    _own_meta(T, _PFC.backend if _PFC.active else None)
    stream, attn_input = _input_norm(lm, input_embeds)
    aux = []
    for i, layer in enumerate(lm.layers):
        _AUX.want, _AUX.out = i in lm.layers_to_capture and lm.operator_dtype == torch.bfloat16, None
        stream, attn_input = _cb_layer_forward(layer, positions, stream, attn_input, forward_batch)
        if i in lm.layers_to_capture:
            aux.append(_AUX.out if _AUX.out is not None else stream.to(lm.operator_dtype))
        if i in _SEGMENT_ENDS and small_extend:
            break_graph()
    _AUX.want, _AUX.out = False, None
    _pfc_end()
    if aux and small_extend:
        aux = [_draft_project(_DRAFT.model, torch.cat(aux, -1))]
    return (attn_input, aux) if aux else attn_input


_ASSET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                          "kernels", "jit", "csrc", "muse_spark")


def asset(rel):
    with open(os.path.join(_ASSET_DIR, rel), "rb") as f:
        return f.read()


def install(body):
    """Run setup on the transformer body (MuseSparkModel) and bind the fused forward on that instance."""
    with torch.no_grad():
        setup(body)
    torch.cuda.synchronize()
    body.forward = types.MethodType(forward, body)
