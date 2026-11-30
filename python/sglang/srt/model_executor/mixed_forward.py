"""Mixed extend-and-verify forward batch construction and output splitting."""

from __future__ import annotations

import copy
from typing import Any

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch

from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (  # isort: skip
    eager_on_graph,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (  # isort: skip
    is_in_prefill_graph_scope,
    outside_prefill_graph,
)


# fmt: off
class AttentionSegment(msgspec.Struct, frozen=True):
    start: int
    end: int
    forward_batch: Any
    backend: Any
    metadata: Any


class MixedSegments(msgspec.Struct, frozen=True):
    segments: list[AttentionSegment]
    logit_rows: torch.Tensor

    def attention(self, attention, positions, qkv, *, out_dim):
        if not is_in_prefill_graph_scope(): return self.run_attention(attention, positions=positions, qkv=qkv)
        _attention_break(attention, positions, qkv, out := qkv.new_empty((qkv.shape[0], out_dim)))
        return out
    def run_attention(self, attention, *, positions, qkv):
        outs = []
        for s in self.segments:
            b, sv, r = s.backend, s.backend.forward_metadata, slice(s.start, s.end)
            b.forward_metadata = s.metadata
            try:
                with forward_context(ForwardContext(attn_backend=b)): outs.append(attention(positions[r], qkv[r], s.forward_batch))
            finally: b.forward_metadata = sv
        return torch.cat(outs)
MIXED_CAPTURE = MixedSegments([], None)
def mixed_cuda_graph_enabled():
    return (ev := getattr(envs, "SGLANG_ENABLE_DFLASH_MIXED_CUDA_GRAPH", None)) is None or ev.get()
def mixed_graph_num_tokens(mr, cnt):
    ok = (mixed_cuda_graph_enabled() and mr.spec_algorithm.is_dflash() and not mr.is_draft_worker
        and getattr(mr.model, "supports_mixed_extend_verify", False) and getattr(mr.attn_backend, "attn_backend_list", None) is None)
    if not ok or (m := min(envs.SGLANG_DFLASH_MIXED_EXTEND_VERIFY_MAX_ROWS.get(), 2048)) <= 0: return []
    lim = min((n for n in cnt if n >= m), default=m)
    return [n for n in cnt if n <= min(lim, 2048)]
@eager_on_graph(capture_stub=lambda *a: None)
def _attention_break(attn, pos, qkv, out):
    fb = get_forward_batch()
    sg = fb.mixed_segments
    if not sg.segments:
        fb = copy.copy(fb)
        fb.mixed_segments = None
        out.copy_(attn(pos, qkv, fb))
        return
    r = sg.segments[-1].end
    with outside_prefill_graph(): out[:r].copy_(sg.run_attention(attn, positions=pos[:r], qkv=qkv[:r]))
    out[r:].zero_()
def _seg(st, b, bk):
    if hasattr(bk, "_select_backend"): bk = bk._select_backend(b.forward_mode)
    bk.init_forward_metadata(b)
    return AttentionSegment(st, st + b.input_ids.shape[0], b, bk, bk.forward_metadata)
def build_mixed_forward_batch(*, verify_batch, verify_backend, extend_batch, extend_backend):
    vb, eb, m = verify_batch, extend_batch, copy.copy(verify_batch)
    vs = _seg(0, vb, verify_backend)
    es, dev = _seg(vs.end, eb, extend_backend), vb.input_ids.device
    m.forward_mode, m.mm_inputs, m.can_run_decode_cuda_graph, m.global_num_token_non_padded_cpu = ForwardMode.EXTEND, None, False, es.end
    for k in "input_ids positions out_cache_loc".split(): setattr(m, k, torch.cat([getattr(vb, k), getattr(eb, k)]))
    m.num_token_non_padded = m.global_num_token_non_padded = m.next_token_logits_buffer = m.aux_hidden_states_buffer = None
    m.mixed_segments = MixedSegments([vs, es], torch.cat([torch.arange(vs.end, device=dev), (vs.end + torch.cumsum(eb.extend_seq_lens, 0) - 1).to(dev)]))
    return m
def split_mixed_output(output, *, num_verify_rows):
    n, lg, hd, v = num_verify_rows, output.next_token_logits, output.hidden_states, copy.copy(output)
    v.next_token_logits, v.hidden_states = lg[:n], None if hd is None else hd[:n]
    return v, LogitsProcessorOutput(next_token_logits=lg[n:], hidden_states=None if hd is None else hd[n:])
# fmt: on
