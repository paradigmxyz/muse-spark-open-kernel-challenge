# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): new file, patches D2a and D2b.
"""D2: an EXTEND forward that carries a verify step. Rows 0..p are later-turn rows, rows p..p+v the verify blocks of `verify` (a TARGET_VERIFY ForwardBatch, 8 rows a request), then padding."""

import copy
import dataclasses
import os
from dataclasses import dataclass
from typing import Any

import torch

ENABLED = os.environ.get("MSOKC_D2", "1") != "0"


@dataclass
class D2Verify:
    p_rows: int
    v_rows: int
    verify: Any


def d2_of(fb):
    d = getattr(fb, "msokc_d2", None)
    return d if ENABLED else None


def part(fb, out, loc=None):
    s = copy.copy(fb)
    s.msokc_d2 = None
    s._attn_output = out
    if loc is not None:
        s.out_cache_loc = loc
    return s


def p_view(fb, d):
    return part(fb, None, fb.out_cache_loc[: d.p_rows])


def put(out, o):
    o = o.view(out.shape)
    if o.data_ptr() != out.data_ptr():
        out.copy_(o)


def run_split(q, k, v, d, out, run_p, run_v):
    p, e = d.p_rows, d.p_rows + d.v_rows
    run_p(q[:p], None if k is None else k[:p], None if v is None else v[:p], out[:p])
    run_v(q[p:e], None if k is None else k[p:e], None if v is None else v[p:e], out[p:e])
    if out.shape[0] > e:
        out[e:].zero_()
    return out


def pick_rows(extend_seq_lens, d):
    last = torch.cumsum(extend_seq_lens, dim=0) - 1
    ver = torch.arange(d.p_rows, d.p_rows + d.v_rows, device=last.device, dtype=last.dtype)
    return torch.cat([last, ver])


def pick_for(fb, input_logprob):
    d = d2_of(fb)
    if d is None:
        return None
    if input_logprob:
        raise NotImplementedError("D2 with input logprobs")
    return pick_rows(fb.extend_seq_lens, d)


BLOCK = 8


def v_rows(fb):
    d = d2_of(fb)
    return 0 if d is None else d.v_rows


def merged_forward_batch(P, vfb, init):
    """P's EXTEND ForwardBatch with R's verify rows appended; the ids go in before init so the non-padded row count covers both parts."""
    pv = copy.copy(P)
    pv.input_ids = torch.cat([P.input_ids, vfb.input_ids.to(P.input_ids.dtype)])
    fb = init(pv)
    p, v = P.input_ids.shape[0], vfb.input_ids.shape[0]
    fb.positions = torch.cat([fb.positions[:p], vfb.positions.to(fb.positions.dtype)])
    fb.out_cache_loc = torch.cat([fb.out_cache_loc[:p], vfb.out_cache_loc.to(fb.out_cache_loc.dtype)])
    fb.msokc_d2 = d = D2Verify(p, v, vfb)
    return fb, d


def split_logits(lo, n_req, d):
    g, h, e = lo.next_token_logits, lo.hidden_states, d.p_rows + d.v_rows
    lp = dataclasses.replace(lo, next_token_logits=g[:n_req], hidden_states=None if h is None else h[: d.p_rows])
    lr = dataclasses.replace(
        lo, next_token_logits=g[n_req : n_req + d.v_rows], hidden_states=None if h is None else h[d.p_rows : e]
    )
    return lp, lr


def queued_reqs(result):
    d = getattr(result, "msokc_d2", None)
    return () if d is None else d[0].reqs


def refuse(P, R, ok, max_rows):
    """None if prefill batch P may carry decode batch R's verify step in one forward, else why not. Any later turn
    (or last chunk) that finishes its prompt in this forward qualifies; nothing depends on the load or the workload."""
    if not ok:
        return "path"  # overlap off, mixed chunks on, DP attention, or not DFlash
    if P.chunked_req is not None:
        return "chunk"
    if P.input_embeds is not None or P.is_prefill_only or P.return_hidden_states:
        return "other"
    if P.has_grammar or R.has_grammar:
        return "grammar"
    if not (P.sampling_info.is_all_greedy and R.sampling_info.is_all_greedy):
        return "sampling"
    if P.return_logprob and any(s < n for s, n in zip(P.extend_logprob_start_lens, P.extend_lens)):
        return "input_logprob"
    if any(r.beam_group is not None for r in P.reqs + R.reqs):
        return "other"
    if P.extend_num_tokens + BLOCK * len(R.reqs) > max_rows:
        return "rows"
    return None


class Stats:

    def __init__(self, every=64):
        self.seen, self.merges, self.why, self.every = 0, 0, {}, every

    def note(self, why, log=None):
        self.seen += 1
        if why is None:
            self.merges += 1
        else:
            self.why[why] = self.why.get(why, 0) + 1
        if log is not None and self.seen % self.every == 0:
            log(self.line())

    def line(self):
        return "MSOKC D2: merges %d of %d prefill forwards with decoders; fallbacks %s" % (
            self.merges, self.seen, dict(sorted(self.why.items())))


START = "MSOKC D2 on: a prefill batch that finishes its prompts carries the running batch's verify step (MSOKC_D2=0 turns it off)"
