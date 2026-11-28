import functools
from contextvars import ContextVar

import torch

from sglang.srt.layers.attention.graph_utils import attention_input_scope
from sglang.srt.model_executor.forward_batch_info import ForwardMode

_r = ContextVar("riding_verify", default=None)  # set for the extent of ride()


class Ride:
    def __init__(self, fb, backend):
        backend.init_forward_metadata(fb)
        self.forward_batch, self.backend = fb, backend
        self.metadata, self.num_tokens = backend.forward_metadata, len(fb.input_ids)
        self.split = self.logits_output = self.kv = None

    def attend(self, layer, q, k=None, v=None, save=True, out=None):
        b, fb = self.backend, self.forward_batch
        b.forward_metadata, saved = self.metadata, b.forward_metadata
        fb._attn_output, prev = out, fb._attn_output
        try:
            return b.forward(q, k, v, layer, fb, save and k is not None)
        finally:
            b.forward_metadata, fb._attn_output = saved, prev

    def store(self, layer, fb, k, v):
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc

        b, n, d = self.backend, self.split, self.forward_batch
        if self.kv is None:
            s, t = b.forward_metadata.swa_out_cache_loc, self.metadata.swa_out_cache_loc
            loc, phys = fb.out_cache_loc, fb.out_cache_loc_is_physical
            self.kv = (
                phys == d.out_cache_loc_is_physical
                and (s is None) == (t is None)
                and (
                    torch.cat([loc[:n], d.out_cache_loc.to(loc.dtype)]),
                    None if s is None else torch.cat([s[:n], t.to(s.dtype)]),
                    phys,
                )
            )
        if self.kv:
            b.token_to_kv_pool.set_kv_buffer(
                layer,
                KVWriteLoc(self.kv[0], self.kv[1], physical=self.kv[2]),
                k,
                v,
                layer.k_scale,
                layer.v_scale,
            )
        return bool(self.kv)


def ride(backend, fb, run_prefill):
    r = Ride(fb, backend)
    token = _r.set(r)
    try:
        run_prefill()
    finally:
        _r.reset(token)
    return None if r.split is None else r.logits_output


def in_rows():
    r = _r.get()
    return r if r and r.split is not None else None


def join(fb):
    r = _r.get()
    if r is None or r.split is not None or fb.forward_mode != ForwardMode.EXTEND:
        return
    r.split = len(fb.input_ids)
    for f in ("input_ids", "positions", "out_cache_loc"):
        s = getattr(fb, f)
        setattr(fb, f, torch.cat([s, getattr(r.forward_batch, f).to(s.dtype)]))
    fb.global_num_token_non_padded_cpu = n = r.split + r.num_tokens
    if fb.global_num_token_non_padded is not None:
        fb.global_num_token_non_padded.fill_(n)


def splits_riding_rows(forward_extend):
    @functools.wraps(forward_extend)
    def wrapper(b, q, k, v, layer, fb, save_kv_cache=True, **kw):
        r, meta = in_rows(), b.forward_metadata
        if r is None or b is not r.backend or len(q) < r.split + r.num_tokens:
            return forward_extend(b, q, k, v, layer, fb, save_kv_cache, **kw)
        n, m, out = r.split, r.split + r.num_tokens, fb._attn_output
        if out is None:
            out = v.new_empty((len(q), layer.tp_q_head_num * layer.v_head_dim))
        out = out.view(len(out), -1)
        one = k is not None and save_kv_cache and r.store(layer, fb, k[:m], v[:m])
        y = r.attend(layer, q[n:m], k[n:m], v[n:m], not one, out[n:m])
        if y.data_ptr() != out[n:m].data_ptr():
            out[n:m] = y.view(m - n, -1)
        swa = meta.swa_out_cache_loc
        meta.swa_out_cache_loc = None if swa is None else swa[:n]
        try:
            with attention_input_scope(fb, out, n, n, kw) as kw:
                ret = forward_extend(
                    b, q[:n], k[:n], v[:n], layer, fb, save_kv_cache and not one, **kw
                )
        finally:
            meta.swa_out_cache_loc = swa
        if ret.data_ptr() != out.data_ptr():
            out[:n] = ret.view(n, -1)
        out[m:].zero_()
        return out

    return wrapper
