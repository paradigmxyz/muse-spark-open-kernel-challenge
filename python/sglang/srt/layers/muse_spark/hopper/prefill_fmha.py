"""Hopper FP8 attention dispatch with an FA3 fallback."""

import contextlib
import functools
from contextvars import ContextVar
from typing import Optional

import torch

from sglang.srt.layers.muse_spark.hopper import (
    PFMHA_BLOCK_MIN_ROWS,
    PFMHA_MIN_TOKENS,
    PFMHA_SLIDING_MIN_TOKENS,
    cuda_ext,
)
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils.common import cdiv

LOG2E = 1.4426950408889634
HQ, HKV, D = 16, 2, 64  # per rank, fixed by the kernel
IT_US = 1.41
CTA_FIXED_IT = 20
_DEFER = ContextVar("fmha_row_blocks", default=None)


class DeferredRows:
    def __init__(self, rows, blocks):
        self.rows, self.blocks, self.pending = rows, blocks, None


@contextlib.contextmanager
def defer_row_blocks(rows: int, blocks: int):
    call = DeferredRows(rows, blocks)
    token = _DEFER.set(call)
    try:
        yield call
    finally:
        _DEFER.reset(token)


def take_deferred(call, output: torch.Tensor):
    d, call.pending = call.pending, None
    if d is None:
        return None
    if (
        output.data_ptr() == d[0].data_ptr() and output.numel() >= d[0].numel()
    ):  # >: a bucket over the real rows
        return d[2]
    d[2](0, d[1])
    return None


@functools.cache
def scale_tensor(value: float, device) -> torch.Tensor:
    return torch.full((), value, dtype=torch.float32, device=device)


@functools.cache
def sm_count(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.cache
def _ext():
    return cuda_ext.fmha_ext() if cuda_ext.built() else None


# Split cost: CTA waves at IT_US us a key block plus CTA_FIXED_IT blocks of fixed work (fmha7,
# one H200), against the combine: 264 B a row a split (fp32 D 64 + max, sum), written and read
# at ~3 TB/s, + 3 us.
def pick_split(L: int, ntf: int, sms: int) -> int:
    rows, units = L * 16, ((L + 23) // 24) * 2
    best = (float("inf"), 1)
    for s in range(1, 17):
        waves = cdiv(units * s, sms)
        # 0.75 is the H200 per-warpgroup factor in the wave/traffic cost model.
        cost = waves * (ntf / s + CTA_FIXED_IT) * IT_US * 0.75
        if s > 1:
            cost += s * rows * 264 * 2 / 3e12 * 1e6 + 3.0
        if cost < best[0] - 1e-9:
            best = (cost, s)
    return best[1]


def paged(backend, layer):
    md, pool = backend.forward_metadata, backend.token_to_kv_pool
    pt = md.page_table
    if layer.sliding_window_size > -1 and backend.use_sliding_window_kv_pool:
        pt = md.swa_page_table
        if pt is None:
            pt = pool.translate_loc_from_full_to_swa(md.page_table).to(torch.int32)
    return (pt, *backend.get_paged_mha_kv_cache(layer))


def try_extend(backend, q, layer, forward_batch, ks, vs) -> Optional[torch.Tensor]:
    tokens, wl, md = q.shape[0], layer.sliding_window_size, backend.forward_metadata
    is_swa = wl > -1
    threshold = PFMHA_SLIDING_MIN_TOKENS if is_swa else PFMHA_MIN_TOKENS
    if tokens < threshold:
        return None
    bs = forward_batch.batch_size
    win = wl + 1 if is_swa else 0
    page_table, key_cache, value_cache = paged(backend, layer)
    cu_seqlens_q, cache_seqlens = md.cu_seqlens_q, md.cache_seqlens_int32
    fp8 = torch.float8_e4m3fn
    if (
        torch.cuda.is_current_stream_capturing()
        or get_exec().deterministic.enable_deterministic_inference
        or backend.page_size != 1
        or cu_seqlens_q is None
        or cu_seqlens_q.numel() != bs + 1
        or page_table is None
        or cache_seqlens is None
        or cache_seqlens.numel() != bs
        or layer.logit_cap
        or (layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim, layer.v_head_dim)
        != (HQ, HKV, D, D)
        or q.dtype is not fp8
        or key_cache.dtype is not fp8
        or value_cache.dtype is not fp8
        or not (key_cache.is_contiguous() and value_cache.is_contiguous())
        or page_table.dtype is not torch.int32
        or page_table.stride(1) != 1
        or page_table.shape[0] != bs
        or cache_seqlens.dtype is not torch.int32
    ):
        return None
    seq_cpu = forward_batch.seq_lens_cpu
    if bs == 1:
        if int(md.max_seq_len_q) != tokens or seq_cpu is None:
            return None
        reqs = [(0, tokens, int(seq_cpu[0]))]
    else:
        q_lens = forward_batch.extend_seq_lens_cpu
        if (
            q_lens is None
            or seq_cpu is None
            or len(q_lens) != bs
            or sum(q_lens) != tokens
            or min(q_lens) <= 0
            or max(q_lens) < threshold
        ):
            return None
        reqs, off = [], 0
        for i, n in enumerate(q_lens):
            reqs.append((off, int(n), int(seq_cpu[i])))
            off += int(n)
        work = sum(cdiv(n, 24) * HKV * _key_blocks(n, m, win)[1] for _, n, m in reqs)
        if work < bs * CTA_FIXED_IT * sm_count(q.device):
            return None
    if any(max_len < n or max_len > page_table.shape[1] for _, n, max_len in reqs):
        return None
    device, out = q.device, getattr(forward_batch, "_attn_output", None)
    if ks is None or vs is None:
        ks = vs = scale_tensor(1.0, device)
    elif ks.dtype is not torch.float32 or vs.dtype is not torch.float32:
        return None
    ext = _ext()
    if ext is None:
        return None
    usable = (
        out is not None
        and out.dtype is torch.bfloat16
        and out.is_contiguous()
        and out.numel() == tokens * HQ * D
    )
    call = _DEFER.get()
    R, nb = (call.rows, call.blocks) if call is not None else (0, 0)
    R = R if 0 < tokens <= R * nb and (out is None or usable) else 0
    if not usable:
        out = torch.empty((tokens, HQ, D), dtype=torch.bfloat16, device=device)
    o = out.view(tokens, HQ, D)
    smqk = float(layer.scaling) * LOG2E
    q8 = q.contiguous().view(torch.uint8).view(tokens, HQ * D)
    kc, vc = key_cache.view(torch.uint8), value_cache.view(torch.uint8)

    def _run_req(i: int, off: int, L: int, max_len: int):
        capblks, ntf = _key_blocks(L, max_len, win)
        kvt = torch.empty((2 * capblks, 16384), dtype=torch.uint8, device=device)
        cl = cache_seqlens[i : i + 1]
        lens = lens_out = torch.empty_like(cl) if win else cl
        ext.gatherp(
            kc,
            vc,
            kvt,
            page_table[i : i + 1],
            cl,
            int(seq_cpu[i]) - L,
            lens_out if win else cl[:0],
            capblks,
            win,
        )
        split = pick_split(L, ntf, sm_count(device))
        qi, oi = q8[off : off + L], o[off : off + L]

        def attend(qa, oa, la, n):
            rows, po, pml = n * HQ, oa, oa
            if split > 1:
                po = torch.empty((split, rows, D), dtype=torch.float32, device=device)
                pml = torch.empty((split, rows, 2), dtype=torch.float32, device=device)
            ext.fmha4n_split(
                qa, kvt, oa, po, pml, la, ks, vs, smqk, n, capblks, split, win
            )
            if split > 1:
                ext.combine(po, pml, oa, rows, split)

        if R > PFMHA_BLOCK_MIN_ROWS and 2 * L >= R * nb:
            blens = lens - _block_tails(off + L, R, nb, device)

            def run(j, n):
                e0, e1 = max(0, j * R - off), min((j + n) * R - off, L)
                if e1 > e0:
                    attend(qi[e0:e1], oi[e0:e1], blens[j + n - 1 : j + n], e1 - e0)

            run.split = split
            return run
        if not R:
            attend(qi, oi, lens, L)
            return None
        todo = [True]

        def whole(j, n):
            if todo[0] and off < (j + n) * R and j * R < off + L:
                todo[0] = False
                attend(qi, oi, lens, L)

        whole.whole = True
        return whole

    runs = [r for i, req in enumerate(reqs) if (r := _run_req(i, *req)) is not None]
    if runs:
        call.pending = (o, nb, _join(runs))
    return o


def _join(runs):
    def run(j, n):
        for r in runs:
            r(j, n)

    run.whole = all(getattr(r, "whole", False) for r in runs)
    run.split = max(getattr(r, "split", 1) for r in runs)
    return run


@functools.lru_cache(maxsize=128)
def _block_tails(L, R, nb, device):
    ends = torch.arange(1, nb + 1, dtype=torch.int32, device=device) * R
    return (L - ends).clamp(min=0)


def _key_blocks(L, max_len, win):
    capblks = (((min(win - 1 + L, max_len) if win else max_len) + 255) & ~255) // 128
    return capblks, (min(capblks, (win + 23) // 128 + 2) if win else capblks)
