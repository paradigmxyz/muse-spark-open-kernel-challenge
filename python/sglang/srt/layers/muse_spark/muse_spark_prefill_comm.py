# SPDX-License-Identifier: Apache-2.0
"""Row-piece prefill with one ordered NCCL side stream and eager FA metadata."""
import copy
import os
from itertools import accumulate

import torch

from sglang.srt.layers.muse_spark.muse_spark_prefill_sp import TokenShard
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import eager_on_graph, is_in_breakable_cuda_graph
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch, set_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_prefill_graph_scope

_STREAMS = {}
_STATUS = dict(joined=0, calls=0, pieces=0, probe=False, ms="unmeasured", reason="no eligible prefill")
_ACTIVE = False


def pieces():
    from sglang.srt.utils.muse_stack import allowed
    if not allowed("comm"):
        return 0
    value = os.getenv("SGLANG_MUSE_COMM_PIECES", "4")
    return int(value) if value in ("2", "4") else 0


def configured_reserve():
    try:
        value = int(os.getenv("SGLANG_MUSE_COMM_RESERVE_SMS", "8"))
    except ValueError:
        value = 8
    return max(0, min(32, value))


def reserve_sms():
    return configured_reserve() if _ACTIVE else 0


def status_text():
    if not _STATUS["pieces"]:
        return "comm=off(" + _STATUS["reason"] + ")"
    return (f"comm=on(pieces={_STATUS['pieces']},reserve={configured_reserve()},"
            f"joined={_STATUS['joined']},calls={_STATUS['calls']},ms={_STATUS['ms']})")


def ranges(tokens, count):
    return [(tokens * p // count, tokens * (p + 1) // count) for p in range(count)]


def init_metadata(backend, batch, metadata, capacity):
    """Host geometry only; GPU lengths/tables retain their translated ID space."""
    backend.comm_metadata = None
    count = pieces()
    if (not count or capacity < 8192 or batch.forward_mode != ForwardMode.EXTEND
            or batch.spec_info is not None
            or getattr(batch, "logits_indices", None) is not None and not getattr(batch, "_muse_ltm", False)
            or batch.encoder_lens is not None
            or getattr(batch, "mha_return_lse", False)
            or getattr(batch, "attn_attend_prefix_cache", None) is not None
            or backend.use_mla or backend.fa_skip_kv_cache or backend.is_prefill_aware_swa
            or backend._kv_shard_pool is not None or metadata.local_attn_metadata is not None
            or batch.extend_seq_lens_cpu is None or batch.extend_prefix_lens_cpu is None):
        return
    lengths = batch.extend_seq_lens_cpu
    starts = [0, *accumulate(lengths)]
    result = []
    for lo, hi in ranges(capacity, count):
        spans = [(i, max(lo, starts[i]), min(hi, starts[i+1])) for i in range(len(lengths))
                 if max(lo, starts[i]) < min(hi, starts[i+1])]
        part = copy.copy(metadata)
        sizes = [b-a for _, a, b in spans]
        first, last = (spans[0][0], spans[-1][0]+1) if spans else (0, 0)
        select = slice(first, last) if last-first == len(spans) else [i for i, _, _ in spans]
        tails = [starts[i+1]-b for i, _, b in spans]
        part.cache_seqlens_int32 = metadata.cache_seqlens_int32[select] - metadata.cache_seqlens_int32.new_tensor(tails)
        part.cu_seqlens_q = metadata.cache_seqlens_int32.new_tensor([0, *accumulate(sizes)])
        part.cu_seqlens_k = torch.nn.functional.pad(part.cache_seqlens_int32.cumsum(0, dtype=torch.int32), (1, 0))
        part.max_seq_len_q = max(sizes, default=0)
        part.max_seq_len_k = max((batch.extend_prefix_lens_cpu[i]+b-starts[i] for i, _, b in spans), default=0)
        part.page_table = metadata.page_table[select]
        if metadata.swa_page_table is not None:
            part.swa_page_table = metadata.swa_page_table[select]
        if metadata.swa_out_cache_loc is not None:
            part.swa_out_cache_loc = metadata.swa_out_cache_loc[lo:hi]
        part.scheduler_metadata = None
        result.append((lo, sum(sizes), part))
    backend.comm_metadata = (capacity, result)
    _STATUS["joined"] += bool(getattr(batch, "_muse_ltm", False))


@eager_on_graph
def attention(q, k, v, out, layer, index):
    """Static piece index survives graph replay; the batch/metadata are live."""
    backend = get_attn_backend()
    batch = get_forward_batch()
    lo, n, meta = backend.comm_metadata[1][index]
    out.zero_()
    if not n:
        return
    old_meta, old_loc, old_bs = backend.forward_metadata, batch.out_cache_loc, batch.batch_size
    old_out = getattr(batch, "_attn_output", None)
    try:
        backend.forward_metadata = meta
        batch.out_cache_loc = old_loc[lo:lo+n]
        batch.batch_size = meta.cache_seqlens_int32.shape[0]
        batch._attn_output = out[:n]
        result = backend.forward_extend(
            q[:n], k[:n].view(n, layer.tp_k_head_num, layer.qk_head_dim),
            v[:n].view(n, layer.tp_v_head_num, layer.v_head_dim), layer, batch,
        )
        if result.data_ptr() != out.data_ptr():
            out[:n].view(result.shape).copy_(result)
    finally:
        backend.forward_metadata, batch.out_cache_loc, batch.batch_size = old_meta, old_loc, old_bs
        batch._attn_output = old_out


class Transport:
    def __init__(self, device, enabled=True):
        self.main = torch.cuda.current_stream(device)
        key = str(device)
        if key not in _STREAMS:
            _STREAMS[key] = torch.cuda.Stream(device=device)
        self.side = _STREAMS[key]
        self.enabled = enabled
        self.issued = self.joined = 0
        self.pending = []

    def issue(self, fn, x):
        _STATUS["calls"] += 1
        self.issued += 1
        if not self.enabled:
            return fn(x)
        self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side):
            out = fn(x)
        
        self.pending.append((x, out))
        return out

    def wait(self, ticket):
        if not self.enabled or ticket <= self.joined:
            return
        self.main.wait_stream(self.side)
        self.joined = self.issued
        if not torch.cuda.is_current_stream_capturing():
            for x, out in self.pending:
                x.record_stream(self.side)
                out.record_stream(self.main)
        self.pending.clear()


class Piece(TokenShard):
    comm = True

    def __init__(self, group, lo, hi, index, transport):
        super().__init__(group, hi-lo)
        self.lo, self.hi, self.index = lo, hi, index
        self.transport = transport
        self.ticket = 0

    def _issue(self, fn, x):
        out = self.transport.issue(fn, x)
        self.ticket = self.transport.issued
        return out

    def reduce(self, x):
        return self._issue(super().reduce, x)

    def gather(self, x, out=None):
        if out is None:
            return self._issue(super().gather, x)
        def collect(x):
            full = out if self.padded == len(out) else x.new_empty((self.padded, *x.shape[1:]))
            self.group.all_gather_into_tensor(full, x.contiguous())
            if full is not out:
                out.copy_(full[:self.tokens])
            return out
        return self._issue(collect, x)

    def wait(self):
        self.transport.wait(self.ticket)


def for_batch(shard, hidden):
    backend = get_attn_backend()
    meta = getattr(backend, "comm_metadata", None)
    if (meta is None or meta[0] != len(hidden)
            or is_in_prefill_graph_scope() and not is_in_breakable_cuda_graph()):
        return None
    
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
    if get_global_experts_capturer() is not None:
        return None
    _STATUS["pieces"] = len(meta[1])
    transport = Transport(hidden.device)
    return [Piece(shard.group, lo, hi, p, transport) for p, (lo, hi) in enumerate(ranges(len(hidden), len(meta[1])))]


def layer_forward(layer, positions, stream, attn_input, batch, piece):
    piece.wait()
    branch = layer.self_attn(positions[piece.lo:piece.hi], attn_input, batch, piece)
    yield
    piece.wait()
    router_dtype = layer._router_dtype
    from sglang.srt.models.muse_spark import _use_split_bf16_router, bf16_gemm_dispatch
    if router_dtype is not None and _use_split_bf16_router(branch.shape[0]):
        router_dtype = None
    ffn, stream, router = layer._fused_attn_boundary(stream, branch, branch_dtype=layer.operator_dtype, router_dtype=router_dtype)
    if layer.is_moe_layer:
        route = layer.mlp._forward_experts(ffn, router, token_shard=piece)
    else:
        route = piece.gather(ffn)
    yield
    piece.wait()
    if layer.is_moe_layer:
        x, scores, ids = route
        extra = dict(pre_expert_norm=None) if layer.mlp.nvfp4_checkpoint else {}
        branch = layer.mlp.experts(x, scores, ids, layer.mlp.experts.post_expert_norm, **extra)
        branch = piece.reduce(branch)
    else:
        branch = piece.shard(layer.mlp(route))
    yield
    piece.wait()
    if layer.is_moe_layer and layer.mlp.post_expert_proj is not None:
        branch = bf16_gemm_dispatch(branch, layer.mlp.post_expert_proj.weight, None)
    yield layer._tail_part(branch, stream, piece)


def run_layer(layer, positions, states, batch, parts):
    steps = [layer_forward(layer, positions, stream, inp, batch, p) for p, (stream, inp) in zip(parts, states)]
    for _ in range(3):
        for step in steps:
            next(step)
    return [next(step) for step in steps]


def forward(model, hidden, positions, batch, parts):
    global _ACTIVE
    _ACTIVE = True
    transport = parts[0].transport
    try:
        states = []
        for p in parts:
            stream = p.shard(hidden[p.lo:p.hi].to(model.residual_dtype))
            states.append((stream, p.gather(model.layers[0].self_attn_input_norm(stream))))
        aux = []
        for index, layer in enumerate(model.layers):
            inputs = states
            states = run_layer(layer, positions, inputs, batch, parts)
            if (not _STATUS["probe"] and len(hidden) == 16384 and layer.is_moe_layer
                    and not torch.cuda.is_current_stream_capturing()):
                _STATUS["probe"] = True
                transport.wait(transport.issued)
                states = None
                times = []
                for enabled in (False, True):
                    transport.wait(transport.issued)
                    transport.enabled = enabled
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    probe = run_layer(layer, positions, inputs, batch, parts)
                    transport.wait(transport.issued)
                    b.record()
                    b.synchronize()
                    times.append(a.elapsed_time(b))
                    if enabled:
                        states = probe
                    del probe
                _STATUS["ms"] = f"{times[0]:.3f}>{times[1]:.3f}"
            del inputs
            if index in model.layers_to_capture:
                tap = torch.empty_like(hidden, dtype=model.operator_dtype)
                for p, (s, _) in zip(parts, states):
                    p.gather(s.to(model.operator_dtype), out=tap[p.lo:p.hi])
                transport.wait(transport.issued)
                aux.append(tap)
        out = torch.empty_like(hidden, dtype=model.operator_dtype)
        for p, (s, _) in zip(parts, states):
            p.gather(model.norm(s.to(model.operator_dtype)).to(model.operator_dtype), out=out[p.lo:p.hi])
        transport.wait(transport.issued)
        return (out, aux) if aux else out
    finally:
        transport.wait(transport.issued)
        _ACTIVE = False
