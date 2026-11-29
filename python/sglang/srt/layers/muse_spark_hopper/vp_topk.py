# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Vocab-parallel top-k sampling verify for DFlash on Muse Spark.

With top-k sampling, stock gathers the full-vocabulary verify logits from all
TP ranks, then applies the logit softcap, temperature and a softmax over the
top-k. Here each rank takes the top-k candidates of its own vocabulary shard
(Triton kernels below), the ranks all-gather only those keys instead of the vocabulary,
and the merged top-k gives the same target_probs, bit for bit, as
build_speculative_verify_target_probs. Calls the path does not cover (grammar,
logprobs, penalties, min-p, ...) fall back to stock (``why_not``).
"""
import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

# MAX_K: the largest top-k this path takes (larger k falls back to stock); CH: vocabulary
# columns per Triton program; NG: per-program group maxima (CH / NG columns each) used to find
# the k-th key; CAP: candidate keys buffered per program for the exact top-k (more than CAP
# candidates in a row: the row is rescanned in full, same result).
MAX_K, CAP, NG, CH = 256, 1024, 256, 2048
logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["S", "x_stride", "rpr", "K"])
def _keys_kernel(x_ptr, temp_ptr, hi_ptr, gpart_ptr, cnt_ptr, tau_ptr, S, x_stride, rpr, K, cap,
                 CH: tl.constexpr, NG: tl.constexpr, NCH: tl.constexpr, NCHP: tl.constexpr, KP: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ch = tl.program_id(1)
    cols = ch * CH + tl.arange(0, CH)
    m = cols < S
    x = tl.load(x_ptr + row * x_stride + cols, mask=m, other=0.0)
    x = x / cap
    x = libdevice.tanh(x)
    x = x * cap
    x = tl.math.div_rn(x, tl.load(temp_ptr + row // rpr))
    b = x.to(tl.int32, bitcast=True)
    hi = tl.where(b >= 0, b, b ^ 0x7FFFFFFF)
    hi = tl.where(m, tl.where(x != x, 0x7FFFFFFF, hi), -2147483648)
    tl.store(hi_ptr + row * S + cols, hi, mask=m)
    tl.store(gpart_ptr + (row * NCH + ch) * NG + tl.arange(0, NG), tl.max(tl.reshape(hi, [CH // NG, NG]), axis=0))
    tl.debug_barrier()
    if tl.atomic_add(cnt_ptr + row, 1) == NCH - 1:
        gi = tl.arange(0, NCHP)
        g = tl.load(gpart_ptr + (row * NCH + gi[:, None]) * NG + tl.arange(0, NG)[None, :], mask=gi[:, None] < NCH,
                    other=-2147483648, volatile=True)
        gk = tl.arange(0, KP)
        tl.store(tau_ptr + row, tl.min(tl.where(gk < K, tl.topk(tl.max(g, axis=0), KP), 2147483647), axis=0))
        tl.atomic_xchg(cnt_ptr + row, 0)


@triton.jit
def _gather(seg_ptr, base, pref, ci, cm, n, W: tl.constexpr, P: tl.constexpr, other):
    p = tl.arange(0, P)
    c = tl.sum(((pref[None, :] <= p[:, None]) & cm[None, :]).to(tl.int32), axis=1) - 1
    pc = tl.sum(tl.where(ci[None, :] == c[:, None], pref[None, :], 0), axis=1)
    return tl.load(seg_ptr + (base + c) * W + (p - pc), mask=p < n, other=other, volatile=True)


@triton.jit(do_not_specialize=["S", "col_offset", "K"])
def _select_kernel(hi_ptr, tau_ptr, seg_ptr, eqseg_ptr, cnts_ptr, cnt_ptr, out_ptr, S, col_offset, K,
                   CH: tl.constexpr, NCH: tl.constexpr, NCHP: tl.constexpr, KP: tl.constexpr, CAP: tl.constexpr,
                   KMAX: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ch = tl.program_id(1)
    tau = tl.load(tau_ptr + row)
    cols = ch * CH + tl.arange(0, CH)
    m = cols < S
    hi = tl.load(hi_ptr + row * S + cols, mask=m, other=-2147483648)
    gt = (hi > tau) & m
    eq = (hi == tau) & m
    pk = gt.to(tl.int32) + (eq.to(tl.int32) << 16)
    cs = tl.cumsum(pk, axis=0)
    key = (hi.to(tl.int64) << 32) | (0xFFFFFFFF - (cols.to(tl.int64) + col_offset))
    tl.store(seg_ptr + (row * NCH + ch) * CAP + (cs & 0xFFFF) - 1, key, mask=gt & ((cs & 0xFFFF) <= CAP))
    tl.store(eqseg_ptr + (row * NCH + ch) * KMAX + (cs >> 16) - 1, key, mask=eq & ((cs >> 16) <= KMAX))
    tot = tl.sum(pk, axis=0)
    tl.store(cnts_ptr + (row * NCH + ch) * 2, tot & 0xFFFF)
    tl.store(cnts_ptr + (row * NCH + ch) * 2 + 1, tot >> 16)
    tl.debug_barrier()
    if tl.atomic_add(cnt_ptr + row, 1) == NCH - 1:
        ci = tl.arange(0, NCHP)
        cm = ci < NCH
        ngt = tl.load(cnts_ptr + (row * NCH + ci) * 2, mask=cm, other=0, volatile=True)
        neq = tl.minimum(tl.load(cnts_ptr + (row * NCH + ci) * 2 + 1, mask=cm, other=0, volatile=True), KMAX)
        n_gt = tl.sum(ngt, axis=0)
        gk = tl.arange(0, KP)
        if n_gt > CAP:
            run = tl.full([KP], -9223372036854775807 - 1, tl.int64)
            for start in range(0, S, 1024):
                fc = start + tl.arange(0, 1024)
                fk = (tl.load(hi_ptr + row * S + fc, mask=fc < S, other=0).to(tl.int64) << 32) | (
                    0xFFFFFFFF - (fc.to(tl.int64) + col_offset))
                fk = tl.where(fc < S, fk, -9223372036854775807 - 1)
                run = tl.topk(tl.reshape(tl.join(run, tl.topk(fk, KP)), [2 * KP]), KP)
            tl.store(out_ptr + row * K + gk, run, mask=gk < K)
        elif n_gt >= K:
            pref = tl.cumsum(ngt, axis=0) - ngt
            if n_gt <= 256:
                top = tl.topk(_gather(seg_ptr, row * NCH, pref, ci, cm, n_gt, CAP, 256, -9223372036854775807 - 1), KP)
            else:
                top = tl.topk(_gather(seg_ptr, row * NCH, pref, ci, cm, n_gt, CAP, CAP, -9223372036854775807 - 1), KP)
            tl.store(out_ptr + row * K + gk, top, mask=gk < K)
        else:
            vg = _gather(seg_ptr, row * NCH, tl.cumsum(ngt, axis=0) - ngt, ci, cm, n_gt, CAP, KP, 0)
            e = gk - n_gt
            pe = tl.cumsum(neq, axis=0) - neq
            ce = tl.sum(((pe[None, :] <= e[:, None]) & cm[None, :]).to(tl.int32), axis=1) - 1
            pce = tl.sum(tl.where(ci[None, :] == ce[:, None], pe[None, :], 0), axis=1)
            ve = tl.load(eqseg_ptr + (row * NCH + ce) * KMAX + (e - pce), mask=(gk >= n_gt) & (gk < K), other=0,
                         volatile=True)
            tl.store(out_ptr + row * K + gk, tl.where(gk < n_gt, vg, ve), mask=gk < K)
        tl.atomic_xchg(cnt_ptr + row, 0)


@triton.jit(do_not_specialize=["T", "KN", "N", "K"])
def _merge_kernel(keys_ptr, val_ptr, idx_ptr, T, KN, N, K, KP: tl.constexpr, NP: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    o = tl.arange(0, NP)
    keys = tl.load(keys_ptr + ((o // KN).to(tl.int64) * T + row) * KN + (o % KN), mask=o < N,
                   other=-9223372036854775807 - 1)
    top = tl.topk(keys, KP)
    ok = tl.arange(0, KP)
    sel = ok < K
    kth_hi = tl.min(tl.where(sel, top, 9223372036854775807), axis=0) >> 32
    hi = top >> 32
    gid = 0xFFFFFFFF - (top & 0xFFFFFFFF)
    k2 = (tl.where(hi == -1, 0, hi) << 32) | ((hi > kth_hi).to(tl.int64) << 31) | ((0x3FFFFFFF - gid) << 1) | (
        hi == -1).to(tl.int64)
    s = tl.sort(tl.where(sel, k2, -9223372036854775807 - 1), descending=True)
    chi = s >> 32
    h = tl.where((chi == 0) & ((s & 1) == 1), -1, chi).to(tl.int32)
    tl.store(val_ptr + row * K + ok, tl.where(h >= 0, h, h ^ 0x7FFFFFFF).to(tl.float32, bitcast=True), mask=sel)
    tl.store(idx_ptr + row * K + ok, 0x3FFFFFFF - ((s >> 1) & 0x3FFFFFFF), mask=sel)


_SCR = {}


def local_topk_keys(x, cap, temps, rpr, k, col_offset, S):
    """[T, k] int64 keys (any order) of torch.topk(softcap(x) / T, k) over this rank's first S columns."""
    T = x.shape[0]
    nch = triton.cdiv(S, CH)
    key = (x.device, S)
    sc = _SCR.get(key)
    if sc is None or sc[0].shape[0] < T:
        n = max(T, 2 * (0 if sc is None else sc[0].shape[0]))
        e = lambda *s, d=torch.int32: torch.empty(s, dtype=d, device=x.device)  # noqa: E731
        sc = (e(n, S), e(n, nch, NG), e(n), e(n, nch, CAP, d=torch.int64), e(n, nch, MAX_K, d=torch.int64),
              e(n, nch, 2), torch.zeros(n, dtype=torch.int32, device=x.device),
              torch.zeros(n, dtype=torch.int32, device=x.device))
        _SCR[key] = sc
    out = torch.empty((T, k), dtype=torch.int64, device=x.device)
    if T:
        kp, nchp = triton.next_power_of_2(k), triton.next_power_of_2(nch)
        t = temps.reshape(-1).float().contiguous()
        _keys_kernel[(T, nch)](x, t, sc[0], sc[1], sc[6], sc[2], S, x.stride(0), rpr, k, float(cap), CH=CH, NG=NG,
                               NCH=nch, NCHP=nchp, KP=kp, num_warps=4)
        _select_kernel[(T, nch)](sc[0], sc[2], sc[3], sc[4], sc[5], sc[7], out, S, col_offset, k, CH=CH, NCH=nch,
                                 NCHP=nchp, KP=kp, CAP=CAP, KMAX=MAX_K, num_warps=4)
    return out


def merge_keys(g, k):
    """[W, T, kn] keys -> (values [T, k], ids [T, k]) as full-row torch.topk(k) returns them."""
    W, T, kn = g.shape
    v = torch.empty((T, k), dtype=torch.float32, device=g.device)
    i = torch.empty((T, k), dtype=torch.int64, device=g.device)
    if T:
        np2 = triton.next_power_of_2(W * kn)
        _merge_kernel[(T,)](g, v, i, T, kn, W * kn, k, KP=triton.next_power_of_2(k), NP=np2,
                            num_warps=4 if np2 <= 1024 else 8)
    return v, i


def why_not(batch, si, k, S, V, W, cap):
    """The first failed eligibility check, as text; None when the call is eligible (same checks, same order)."""
    if si is None:
        return "no sampling info"
    if k is None:
        return "no max_top_k"
    if not cap:
        return "no final logit softcapping"
    if not 0 < int(k) <= min(MAX_K, V - (W - 1) * S, V - 1):
        return (f"max_top_k {int(k)} outside 1..{min(MAX_K, V - (W - 1) * S, V - 1)}"
                + (" (no top-k: full-vocabulary sampling)" if int(k) >= V else ""))
    if getattr(batch, "has_grammar", False):
        return "grammar"
    if getattr(batch, "return_logprob", False):
        return "return_logprob"
    if not getattr(si, "need_top_k_sampling", False):
        return "need_top_k_sampling False"
    if getattr(si, "need_min_p_sampling", False):
        return "min_p sampling"
    if getattr(si, "has_custom_logit_processor", False):
        return "custom logit processor"
    if W * S < V:
        return f"shards {W} x {S} < vocab {V}"
    for a in ("acc_linear_penalties", "logit_bias", "grammar_mask", "sampling_mask_batch_indices"):
        if getattr(si, a, None) is not None:
            return f"{a} set"
    pen = getattr(si, "penalizer_orchestrator", None)
    if pen is not None and pen.is_required:
        return "penalties"
    return None


class VPTopKVerify:
    """Replaces finish_deferred_gather + build_speculative_verify_target_probs on the top-k path.

    Returns target_probs [bs, block, V], or None to fall back. ``top1`` keeps the
    merged top-1 id per row (highest value, lowest id on ties), which the accept
    step uses as the target argmax because the full logits are never gathered.
    """

    def __init__(self):
        self.buf = None
        self.dirty = None
        self.top1 = None
        self._fell_logged = set()

    def _note_fallback(self, reason):
        if reason not in self._fell_logged and not torch.cuda.is_current_stream_capturing():
            self._fell_logged.add(reason)
            logger.info("Muse Spark Hopper VP top-k verify: stock path for this call (%s)", reason)

    def __call__(self, lp, x, batch, si, di, dtn):
        if self.dirty is not None:
            self.buf[:self.dirty[0]].scatter_(1, self.dirty[1], 0.0)
            self.dirty = None
        from sglang.srt.distributed import get_tp_group

        g = get_tp_group()
        W, r = g.world_size, g.rank_in_group
        T, S = x.shape
        V, cap, k = int(lp.vocab_size), lp.final_logit_softcapping, getattr(di, "max_top_k", None)
        reason = (f"logits dtype {x.dtype}" if x.dtype != torch.float32 else
                  f"{T} rows not a multiple of {dtn}" if T % dtn else why_not(batch, si, k, S, V, W, cap))
        if reason is not None:
            self._note_fallback(reason)
            return None
        k = int(k)
        if self.buf is None or self.buf.shape[0] < T or self.buf.shape[1] != V:
            n = T if self.buf is None else max(T, 2 * self.buf.shape[0])
            self.buf = None
            self.buf = torch.zeros((n, V), dtype=torch.float32, device=x.device)
        keys = local_topk_keys(x, cap, si.temperatures, dtn, k, r * S, max(0, min(S, V - r * S)))
        gk = torch.empty((W, T, k), dtype=torch.int64, device=x.device)
        g.all_gather_into_tensor(gk.view(-1, k), keys)
        v, i = merge_keys(gk, k)
        self.top1 = i[:, 0]
        u = getattr(di, "uniform_top_k_value", None)
        if u is None or int(u) != k:
            rk = torch.repeat_interleave(si.top_ks, dtn, dim=0).to(dtype=torch.int64)
            rk.clamp_(min=1, max=V)
            v = v.masked_fill(~(torch.arange(k, device=x.device, dtype=torch.int64)[None, :] < rk.unsqueeze(1)),
                              float("-inf"))
        p = F.softmax(v, dim=-1)
        if bool(getattr(si, "need_top_p_sampling", False)):
            from sglang.srt.speculative.dflash_utils import _dflash_top_p_renorm_prob

            p = _dflash_top_p_renorm_prob(p, torch.repeat_interleave(si.top_ps, dtn, dim=0))
        out = self.buf[:T]
        out.scatter_(1, i, p)
        self.dirty = (T, i)
        return out.view(T // dtn, dtn, -1)


def precompile(device, world, S, cap, dtn, k=64):
    """Compile the Triton kernels at load time. ``k`` only picks the warm-up's power-of-two
    top-k bucket; other k compile on first use."""
    merge_keys(local_topk_keys(torch.zeros((dtn, S), device=device), cap, torch.ones(1, device=device), dtn, k, 0,
                               S).unsqueeze(0).expand(world, dtn, k).contiguous(), k)
    torch.cuda.synchronize(device)
