'Token-sharded prefill; stock tokens sp2/token_shard restore v1/TP; dflash_proj disables local fc/norm.'
import torch
import torch.nn.functional as F

from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import ar_input
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.muse_sm90.common import stock_path
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.srt.runtime_context import get_forward, get_parallel

TOKEN_SHARD = not stock_path("token_shard")
SP2 = TOKEN_SHARD and not stock_path("sp2")
DFLASH_PROJECTION = SP2 and not stock_path("dflash_proj")
REDUCE_SCATTER = SP2 or envs.SGLANG_MUSE_SPARK_TOKEN_SHARD_REDUCE_SCATTER.get()
MIN_ROWS = 512  # SP v1 threshold per rank
# Total-row floors (G_warm break-evens, 96 / 192 rows per rank): SP v2 + a2a + narrow waist / copy-engine QKV gather
WARM = not stock_path("warmsp")
SP_ROWS, CE_ROWS = (768, 1536) if WARM else (1024, 16384)
A2A = None  # (MoeAlltoAll, rows per rank, this rank's invalid slot id): SP v2 sparse expert dispatch (`a2a`)


CE_WS = None
CE_READY = False


def ce_init(layers):
    global CE_WS, CE_READY
    if (stock_path("ceag") and (stock_path("nwstream") or stock_path("nwaist"))) or not SP2 or len(layers) < 2:
        return
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.runtime_context import max_prefill_buffer_tokens

    g, qs, rows = get_parallel().tp_group, [x.self_attn.qkv_proj for x in layers], -(-max_prefill_buffer_tokens() // 8)
    w = qs[0].weight
    ok = (g.world_size == 8 and rows >= 2048 and w.is_cuda and torch.cuda.get_device_capability(w.device) == (9, 0)
          and torch.cuda.device_count() == 8
          and all(torch.cuda.can_device_access_peer(w.device.index, r) for r in range(8) if r != w.device.index)
          and all(type(p.quant_method) is UnquantizedLinearMethod and p.bias is None and p.weight.dtype == torch.bfloat16
                  and p.weight.is_contiguous() and p.weight.shape[1] == w.shape[1] for p in qs))
    try:
        import cuda.bindings.driver as cu
        from torch.distributed import _symmetric_memory as sm
        ok = ok and hasattr(sm, "rendezvous") and hasattr(cu, "cuMemcpyDtoDAsync")
        if ok:
            f, s = torch.zeros(1, dtype=torch.int32, device=w.device), torch.cuda.Stream(device=w.device)
            cs, fp = cu.CUstream(s.cuda_stream), cu.CUdeviceptr(f.data_ptr())
            eq, ok0 = cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ, cu.CUresult.CUDA_SUCCESS
            ok = cu.cuStreamWriteValue32(cs, fp, 1, 0)[0] == ok0 == cu.cuStreamWaitValue32(cs, fp, 1, eq)[0]
            if ok:
                s.synchronize()
                ok = f.item() == 1
    except (ImportError, AttributeError, RuntimeError):
        ok = False
    v = torch.tensor([int(ok)], device="cpu")
    torch.distributed.all_reduce(v, torch.distributed.ReduceOp.MIN, group=g.cpu_group)
    if v.item():
        CE_READY = True
        if stock_path("ceag"):
            return
        from sglang.srt.layers.communication.sp_collective_gemm_workspace import sp_collective_gemm_workspace
        CE_WS = sp_collective_gemm_workspace("ag", g.device_group, rows, w.shape[1], w, 1)
        for layer in layers[:-2]:
            layer.ce_next = True


def ce_local(layer, n):
    return bool(CE_WS and getattr(layer, "ce_next", 0) and CE_ROWS <= n <= CE_WS.capacity * CE_WS.world)


def ce_qkv(proj, x, n):
    from sglang.kernels.ops.communication.sp_collective_gemm import _all_gather_matmul_cublas
    out = x.new_empty((x.shape[0] * CE_WS.world, proj.weight.shape[0]))
    _all_gather_matmul_cublas(x, proj.weight, CE_WS, get_parallel().tp_group.rank_in_group, x.shape[0], out)
    return out[:n]


NW_ROWS = SP_ROWS if WARM and not stock_path("warmnw") else 4096


def nwaist_init(layers):
    global NWS
    if stock_path("nwstream") or stock_path("nwaist") or not SP2 or not CE_READY:
        return
    from torch.distributed import _symmetric_memory as sm
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.runtime_context import max_prefill_buffer_tokens

    group = get_parallel().tp_group
    weights, rows = [l.self_attn.o_proj for l in layers], -(-max_prefill_buffer_tokens() // group.world_size)
    w = weights[0].weight
    ok = rows * group.world_size >= NW_ROWS and layers[-1].shard_stream and all(
        type(p.quant_method) is UnquantizedLinearMethod and p.bias is None and p.weight.is_cuda
        and p.weight.dtype == torch.bfloat16 and p.weight.shape == w.shape for p in weights)
    ready = torch.tensor([int(ok)], device="cpu")
    torch.distributed.all_reduce(ready, torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    if not ready.item():
        return
    if NWS is None:
        mirror = sm.empty((len(layers), w.shape[1], w.shape[0]), dtype=w.dtype, device=w.device)
        hbuf = sm.empty((rows * group.world_size, w.shape[1]), dtype=w.dtype, device=w.device)
        NWS = (mirror, sm.rendezvous(mirror, group.device_group), w.new_empty((group.world_size * w.shape[1], w.shape[0])),
               torch.cuda.Stream(device=w.device), hbuf, sm.rendezvous(hbuf, group.device_group))
        NWS[5].barrier(channel=0)
        for i, layer in enumerate(layers[:-1]):
            layer.self_attn.o_stream = True
            layer.mlp.nws_next = (i + 1) % (len(layers) - 1)
    torch.cuda.synchronize()
    torch.distributed.barrier(group=group.cpu_group)
    for i, p in enumerate(weights):
        NWS[0][i].copy_(p.weight.t())
    torch.cuda.synchronize()
    torch.distributed.barrier(group=group.cpu_group)
    nws_pull(0)
    nws_wait()


NWS = None


def nws_ok(n):
    return NWS is not None and NW_ROWS <= n <= NWS[4].shape[0]


def nws_wait():
    main = torch.cuda.current_stream()
    NWS[3].wait_stream(main)
    main.wait_stream(NWS[3])


def peers():
    """Copy-engine gather order (stock path `cestag`): rank r pulls from r, r+1, ...; the 8 ranks read 8 distinct sources (no NVLink read incast)."""
    g = get_parallel().tp_group
    o = 0 if stock_path("cestag") else g.rank_in_group
    return [(o + i) % g.world_size for i in range(g.world_size)]


def nws_pull(index):
    import cuda.bindings.driver as cuda

    mirror, handle, replica, side = NWS[:4]
    size = mirror[0].numel() * mirror.element_size()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for peer in peers():
            (status,) = cuda.cuMemcpyDtoDAsync(replica.data_ptr() + peer * size,
                handle.buffer_ptrs[peer] + index * size, size, cuda.CUstream(side.cuda_stream))
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"nwstream copy failed: {status}")


def nws_mm(x, wt):
    old = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        return torch.mm(x, wt)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old


def nws_next(moe, n):
    index = getattr(moe, "nws_next", None)
    if index is not None and nws_ok(n):
        nws_pull(index)


def head_rows(attn, o, shard):
    if shard is None or not getattr(attn, "o_stream", False) or not nws_ok(o.shape[0]):
        return None
    import cuda.bindings.driver as cuda

    _, _, wt, _, hbuf, hh = NWS
    g, n, k = get_parallel().tp_group, o.shape[0], o.shape[1]
    w, me, sz = g.world_size, g.rank_in_group, shard * k * o.element_size()
    hh.barrier(channel=0)
    hbuf[:n].copy_(o)
    if shard * w > n:
        hbuf[n:shard * w].zero_()
    hh.barrier(channel=0)
    recv, cs = o.new_empty((w, shard, k)), cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for peer in peers():
        (status,) = cuda.cuMemcpyDtoDAsync(recv.data_ptr() + peer * sz, hh.buffer_ptrs[peer] + me * sz, sz, cs)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"nwstream head copy failed: {status}")
    nws_wait()
    return nws_mm(recv.transpose(0, 1).reshape(shard, -1), wt)


def a2a_init(moe):
    'Init-only FlashInfer workspace; distinct MNNVL key; rank-uniform NCCL fallback.'
    global A2A
    parallel = get_parallel()
    group, w = parallel.tp_group, parallel.tp_size
    me = group.rank_in_group
    if not SP2 or stock_path("a2a") or w != 8 or parallel.moe_ep_size != w or moe.num_experts != 32 * w:
        return
    from sglang.srt.runtime_context import max_prefill_buffer_tokens

    rows, a2a = -(-max_prefill_buffer_tokens() // w), None
    try:
        from flashinfer.comm import MoeAlltoAll, moe_a2a_get_workspace_size_per_rank
        from flashinfer.comm.mapping import Mapping
        from flashinfer.comm.mnnvl import MnnvlConfig
        from sglang.srt.layers.moe.token_dispatcher.flashinfer_utils import TorchDistributedCommBackend

        h = moe.expert_hidden_size
        ws = moe_a2a_get_workspace_size_per_rank(ep_size=w, max_num_tokens=rows, combine_payload_size_per_token=2 * h,
                                                 total_dispatch_payload_size_per_token=2 * h + 8 * moe.top_k)
        a2a = MoeAlltoAll(mapping=Mapping(rank=me, tp_size=w, moe_ep_size=w, world_size=w, pp_size=1, cp_size=1,
                                          gpus_per_node=torch.cuda.device_count()),
                          max_num_tokens=rows, top_k=moe.top_k, num_experts=moe.num_experts,
                          workspace_size_per_rank=ws + 384,
                          mnnvl_config=MnnvlConfig(comm_backend=TorchDistributedCommBackend(group.cpu_group)))
    except Exception as exc:  # no flashinfer.comm / MNNVL: the gather and reduce-scatter stay
        print(f"a2a off: {exc!r}"[:200])
    ok = torch.tensor([int(a2a is not None and rows > 0)])
    torch.distributed.all_reduce(ok, torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    A2A = (a2a, rows, (me + 1) % w * 32) if ok.item() else None


def a2a_bank(moe, shard, x):
    'Rank-uniform NVFP4 prefill eligibility; None selects NCCL.'
    from sglang.srt.layers.muse_sm90 import prefill_reader as pr

    ex, norm = moe.experts, moe.pre_expert_norm
    bank = (getattr(ex, "muse_banks", None) or {}).get("decode")
    if A2A is None or shard > A2A[1] or bank is None or norm is None or stock_path("prefill_experts"):
        return None
    if ex._post_expert_norm is not ex.post_expert_norm:
        ex.set_post_expert_norm(ex.post_expert_norm)
    ok = (x.dtype == torch.bfloat16 and ex.num_local_experts == pr.LOCAL and ex.global_num_experts == pr.N_EXPERTS
          and getattr(ex, "_post_expert_norm_weight_first", False) and ex._post_expert_norm_weight is not None
          and norm._get_effective_weight() is not None and abs(norm.eps - pr.RMS_EPS) <= 1e-12)
    return bank if ok else None


def a2a_experts(moe, bank, x, scores, ids, shard, num_tokens):
    'Dispatch local rows to experts once, run the prefill reader, and combine.'
    from sglang.srt.layers.muse_sm90 import prefill_reader as pr

    a2a, _, bad = A2A
    ex, table, v = moe.experts, bank["local_start"], ids.shape[0]
    epbal = table.numel() > 1
    slots = table[1:][ids.long()] if epbal else ids.int()
    xr, sr, wr = a2a.dispatch(slots, [x[:v].contiguous(), slots, scores.float().contiguous()], shard,
                              invalid_token_expert_id=bad, expert_id_payload_index=1)  # rows past a count -> bad
    nws_next(moe, num_tokens)
    sr, cache = sr.view(-1, ids.shape[1]), ex.__dict__.setdefault("_muse_pf_w", {})
    ls, out, n = table[:1], None, 1 + pr.N_EXPERTS
    if not stock_path("a2arecv"):  # _pf_count counts the loads (identity placement); outputs go to the payload
        out = a2a.get_combine_payload_tensor_in_workspace(shard, xr.shape[-1], xr.dtype).view(-1, xr.shape[-1])
        ls = bank.get("_a2a_ls") if epbal else ls
        if ls is None:
            ls = bank["_a2a_ls"] = torch.cat([table[:1], torch.arange(n - 1, dtype=table.dtype, device=table.device),
                                              table.new_zeros(pr.LOCAL)])
    elif epbal:
        lid = (sr.flatten() - table[0]) % pr.N_EXPERTS
        live = lid < pr.LOCAL
        table[n:][:pr.LOCAL].index_add_(0, torch.where(live, lid, 0).long(), live.int())
    y = pr.pf_experts(xr.view(-1, xr.shape[-1]), wr.view(sr.shape), sr, ls, pr._state(bank),
                      pr._fp32_weight(cache, "pre", moe.pre_expert_norm._get_effective_weight()),
                      pr._fp32_weight(cache, "post", ex._post_expert_norm_weight), post_eps=ex._post_expert_norm_eps,
                      out=out)
    if ls.numel() > 1:
        table[n:][:pr.LOCAL].add_(ls[n:])
        ls[n:].zero_()
    y = a2a.combine(y.view(xr.shape[0], shard, -1), shard, payload_in_workspace=out is not None)[:v]
    return F.pad(y, (0, 0, 0, shard - v)) if v < shard else y


def stream_shard_eligible(layers) -> bool:
    'Shard residuals only with sparse layers and DP attention disabled.'
    parallel = get_parallel()  # SP v2 reduces the attention partials over the TP group
    return (TOKEN_SHARD and all(layer.is_moe_layer for layer in layers) and not is_dp_attention_enabled()
            and (not SP2 or parallel.attn_tp_size == parallel.tp_size))


def token_shard(moe, x, forward_batch):
    """Rows per rank (the ceiling of rows / tp) for a prefill chunk, else None."""
    ok = (TOKEN_SHARD and x.shape[0] >= (SP_ROWS if SP2 else MIN_ROWS * moe.tp_size) and x.is_cuda and forward_batch is not None
          and forward_batch.forward_mode.is_extend_without_speculative() and moe.tp_size > 1 and moe.moe_tp_size == 1
          and moe.post_expert_proj is not None and not getattr(get_forward(), "sp_active", False))
    return -(-x.shape[0] // moe.tp_size) if ok else None


def shard_rows(x, shard):
    """This rank's `shard` rows of x; the last rank's short shard is zero-padded."""
    rows = x[get_parallel().tp_group.rank_in_group * shard:][:shard]
    return rows if rows.shape[0] == shard else F.pad(rows, (0, 0, 0, shard - rows.shape[0]))


def gather_rows(part, n):
    """Every rank's [shard, C] rows, all-gathered in rank order and cut to the first n (the padding dropped)."""
    group = get_parallel().tp_group
    out = part.new_empty((part.shape[0] * group.world_size, part.shape[1]))
    group.all_gather_into_tensor(out, part)
    return out[:n]


def full_rows(x, n):
    """x when it already has all n rows, else its gathered rows."""
    return x if x.shape[0] == n else gather_rows(x, n)


def router_rows(x, n):
    """Zero-extended to n rows: the router GEMM keeps the unsharded M, so its rows stay bit-identical."""
    if SP2 and n:
        shard = -(-n // get_parallel().tp_group.world_size)
        return x[:max(0, n - get_parallel().tp_group.rank_in_group * shard)]
    if not n:
        return x
    out = x.new_zeros((n, x.shape[1]))
    out[:x.shape[0]] = x
    return out


def gather_routes(scores, ids, n, top_k):
    'Gather FP32 score bits and expert ids together; return scores, ids, None.'
    routes = torch.cat((scores.view(torch.int32), ids), 1)
    pad = -(-n // get_parallel().tp_group.world_size) - routes.shape[0]  # SP v2 routes its valid rows only
    routes = gather_rows(F.pad(routes, (0, 0, 0, pad)) if pad else routes, n)
    return routes[:, :top_k].view(torch.float32).contiguous(), routes[:, top_k:].contiguous(), None


def pool_rows(x, weight, shard, n=None, local=None):
    """x is already this rank's rows when n is given; `local` (a2a) keeps them ungathered."""
    y = bf16_gemm_dispatch(x if n else shard_rows(x, shard), weight, None)
    return y if local else gather_rows(y, n or x.shape[0])


def unpool_rows(y, weight, shard, gather=True):
    'Unpool local reduced expert rows; gather only when requested.'
    n = y.shape[0]
    if REDUCE_SCATTER:  # y with `shard` rows (n >= 1,024 > shard otherwise) was reduced by the a2a combine
        part = y if n == shard else reduce_rows(y, shard)
    else:
        part = shard_rows(tensor_model_parallel_all_reduce(y), shard)
    part = bf16_gemm_dispatch(part, weight, None)
    return gather_rows(part, n) if gather else part


def reduce_rows(x, shard):
    """Reduce TP partials into equal rank-ordered row shards using NCCL on CUDA."""
    group, x = get_parallel().tp_group, x.contiguous()
    # Where stock sums peers in FP32 (custom all-reduce), use it and keep this rank's rows.
    ca = group.ca_comm
    if ca is not None and not ca.disabled and ca.should_custom_ar(x):
        return shard_rows(tensor_model_parallel_all_reduce(x), shard)
    part, pad = x.new_empty((shard, x.shape[1])), shard * group.world_size - x.shape[0]
    group.reduce_scatter_tensor(part, F.pad(x, (0, 0, 0, pad)) if pad else x)
    return part


def project_dflash(model, target_hidden, group, extend=True, rows=None):
    'Shard fc/norm only: output features below 1,024 rows, token rows above; draft KV/attention stay replicated.'
    from sglang.srt.models.dflash import DFlashDraftModel

    n, fc = target_hidden.shape[0], model.fc
    if rows is not None and n < rows:  # this rank's n rows of a `rows`-row extend (`taplocal` taps, muse_spark.py)
        x = target_hidden
        if (extend and DFLASH_PROJECTION and rows >= 1024 and x.is_cuda and group.world_size > 1
                and not is_dp_attention_enabled() and isinstance(fc, torch.nn.Linear)
                and type(model).project_target_hidden is DFlashDraftModel.project_target_hidden):
            x = model.project_target_hidden(x)  # the row branch below: project these rows, gather the projection
        out = x.new_empty((n * group.world_size, x.shape[1]))
        group.all_gather_into_tensor(out, x.contiguous())
        return out[:rows] if x is not target_hidden else project_dflash(model, out[:rows], group, extend)
    if (not stock_path("draftfast") and 0 < n < 1024 and target_hidden.is_cuda and group.world_size > 1
            and not is_dp_attention_enabled() and type(fc) is torch.nn.Linear and fc.bias is None
            and type(model).project_target_hidden is DFlashDraftModel.project_target_hidden
            and fc.out_features % group.world_size == 0 and target_hidden.shape[1] == fc.in_features
            and target_hidden.dtype == fc.weight.dtype):
        s = fc.out_features // group.world_size
        part = F.linear(target_hidden, fc.weight[group.rank_in_group * s:][:s])
        return model.hidden_norm(group.all_gather(part, dim=-1))
    if not (extend and DFLASH_PROJECTION and n >= 1024 and target_hidden.is_cuda
            and group.world_size > 1 and not is_dp_attention_enabled()
            and type(model).project_target_hidden is DFlashDraftModel.project_target_hidden
            and isinstance(model.fc, torch.nn.Linear)):
        return model.project_target_hidden(target_hidden)
    # The caller entered draft_tp_context: use the saved target group throughout.
    shard = -(-n // group.world_size)
    rows = target_hidden[group.rank_in_group * shard:][:shard]
    part = model.project_target_hidden(rows)
    part = F.pad(part, (0, 0, 0, shard - part.shape[0]))
    out = part.new_empty((shard * group.world_size, part.shape[1]))
    group.all_gather_into_tensor(out, part)
    return out[:n]


def warm_dflash(model, group, rows, kv=None):
    'Run each eager drafter GEMM shape at startup: cuBLAS syncs the device on the first call of a new shape.'
    w, n, rows = model.fc.weight, group.world_size, max(rows or 0, 0)
    if not stock_path("dwarm") and w.is_cuda and n > 1 and type(model.fc) is torch.nn.Linear:
        s = w.shape[0] // n
        with torch.inference_mode():
            for m in range(1, 1024):  # feature shards (`draftfast`)
                F.linear(w[:m], w[group.rank_in_group * s:][:s])
            for m in range(1, min(-(-rows // n), s * n) + 1):  # row shards (`dflash_proj`, `taplocal`)
                F.linear(w[:m], w)
            if kv is not None and w.shape[1] % kv.shape[0] == 0:  # fused draft KV projection of every extend row
                x = w.view(-1, kv.shape[0])
                for m in range(1, min(rows, x.shape[0]) + 1):
                    torch.mm(x[:m], kv)


def layer_rows(layer, stream, attn_output, shard, n=None):
    'Local sparse-layer tail, kept in sync with MuseSpark1xDecoderLayer.forward.'
    n, dtype = n or attn_output.shape[0], layer.operator_dtype
    if stream.shape[0] != shard:
        stream = shard_rows(stream, shard)
    if attn_output.shape[0] != shard:
        attn_output = shard_rows(attn_output, shard)
    x, stream, _ = layer._fused_attn_boundary(stream, attn_output, branch_dtype=dtype, router_dtype=None)
    if not stock_path("layerbound3"):  # reduce_rows reduces in place
        layer.mlp.experts.finalize_out = ar_input(get_parallel().tp_group.ca_comm, n, layer.mlp.expert_hidden_size)
    y = layer.mlp._forward_experts(x, shard=shard, num_tokens=n)
    if getattr(layer.mlp, "nws_next", None) == 0 and nws_ok(n):
        nws_wait()
    layer.mlp.experts.finalize_out = None
    f = unpool_rows(y, layer.mlp.post_expert_proj.weight, shard, False)
    if layer._fused_ffn_boundary is None:
        return layer.post_feedforward_residual_gate(stream, layer.post_feedforward_layernorm(f)), None
    nxt, stream, _ = layer._fused_ffn_boundary(stream, f, branch_dtype=dtype)
    return stream, nxt if ce_local(layer, n) else gather_rows(nxt, n)
