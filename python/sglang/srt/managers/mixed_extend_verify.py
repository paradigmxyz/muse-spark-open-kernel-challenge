"""Scheduling policy for riding short extends alongside DFlash verify batches."""

from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from functools import partial

import msgspec

from sglang.srt.managers.overlap_utils import resolve_forward_inputs


# fmt: off
class RidePlan(msgspec.Struct, frozen=True):
    riders: list
    num_tokens: int


class MixedExtendVerifyPolicy(msgspec.Struct, frozen=True, kw_only=True):
    max_rows: int
    num_draft_tokens: int
    ride_tokens: int = 4096
    max_yield_passes: int = 8
    use_tree_verify: bool = False
    use_ragged_verify: bool = False

    def plan(self, *, waiting_queue, running_bs, forward_ct, chunked_req):
        vw = self.num_draft_tokens
        if self.use_tree_verify or (self.use_ragged_verify and vw > 2):
            from sglang.srt.environ import envs  # isort: skip
            from sglang.srt.speculative.dflash_tree_verify import ragged_verify_graph_width, tree_verify_num_nodes  # isort: skip
            if self.use_tree_verify:
                vw = max(vw, tree_verify_num_nodes(running_bs, vw))
            if self.use_ragged_verify and vw > 2 and envs.SGLANG_ENABLE_DFLASH_RAGGED_VERIFY.get():
                vw = max(vw, ragged_verify_graph_width(self.num_draft_tokens))
        if running_bs == 0 or (nt := self.max_rows - running_bs * vw) <= 0 or (chunked_req is not None and not self._rides(chunked_req)):
            return None
        if any(not self._rides(r) and forward_ct - r.queue_entry_forward_ct >= self.max_yield_passes for r in waiting_queue):
            return None
        return RidePlan([r for r in waiting_queue if self._rides(r)], nt)

    def _rides(self, r):
        return r.queue_entry_new_tokens <= self.ride_tokens and (getattr(r, "multimodal_inputs", None), getattr(r, "input_embeds", None)) == (None, None)


def can_ride(prefill, decode):
    p, d = prefill, decode
    mp, md = getattr(p, "multimodal_inputs", None) or (), getattr(d, "multimodal_inputs", None) or ()
    return not (getattr(p, "replace_embeds", None) is not None or any(m is not None for m in mp)
        or any(getattr(m, "mrope_positions", None) is not None for m in md)
        or any(b.return_logprob or b.return_hidden_states or b.has_grammar or b.input_embeds is not None for b in (p, d)))


@contextmanager
def ride_admission(s, plan):
    if plan is None:
        yield
        return
    wq, cs, rs = s.waiting_queue, s.chunked_prefill_size, plan.riders
    sv = {k: getattr(s, k) for k in ("min_free_slots_delayer", "prefill_coalescing_delayer") if hasattr(s, k)}
    s.waiting_queue, s.chunked_prefill_size = rs, plan.num_tokens
    for k in sv if rs else ():
        setattr(s, k, None)
    try:
        yield
    finally:
        for k, v in sv.items():
            setattr(s, k, v)
        adm = set(rs).difference(s.waiting_queue)
        s.waiting_queue, s.chunked_prefill_size = [r for r in wq if r not in adm] + [r for r in s.waiting_queue if r not in rs], cs


def run_mixed_batch(s, batch, *, on_publish, grammar_barrier=None):
    dec, fm = batch.mixed_decode_batch, s.future_map
    fm.resolve_seq_lens_cpu(dec)
    resolve_forward_inputs(dec, fm)
    fi, rec = dec.req_pool_indices, s.batch_record_buf[s.batch_record_ct]
    rec += [dec, [getattr(dec, f.name, None) for f in dataclasses.fields(dec)]]
    with s._forward_isolation(dec, overlap=False):
        res, dres = s.model_worker.forward_mixed_generation(batch, dec, extend_on_publish=on_publish, decode_on_publish=partial(fm.publish, fi))
        rec += dres.extra_keep_alive_refs or []
        dres.copy_done = s.device_module.Event()
        s._relay_forward_payload(dec, fi, dres)
        s.copy_stream.wait_stream(s.forward_stream)
        with s.copy_stream_ctx:
            dres.copy_to_cpu(return_logprob=False, return_hidden_states=False)
    dec.input_ids, dec.spec_info = None, (si := dres.next_draft_input)
    si.future_dsa_topk_indices_available, si.future_indices, res.mixed_decode = si.dsa_topk_indices is not None, fi, (dec.copy(), dres)
    return res
# fmt: on
