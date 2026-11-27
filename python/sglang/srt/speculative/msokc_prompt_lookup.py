# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
import logging
import os
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import triton
import triton.language as tl
logger = logging.getLogger(__name__)
MATCH_LEN = 8
SEG = 4096
BLOCK = 1024
STAGE_MIN = 1 << 20
TIER = 1 << 28
PL4 = os.environ.get("MSOKC_PL4", "1") != "0"
PL5 = os.environ.get("MSOKC_PL5") != "0"
_SCAN_ARGS = ("tok_ptr", "tok_stride", "pool_ptr", "prefix_ptr", "draft_ptr", "draft_stride", "best_ptr", "c3_ptr", "c3_stride")
_MERGE_ARGS = (
    "tok_ptr", "tok_stride", "tok_cap", "pool_ptr", "prefix_ptr", "best_ptr", "draft_ptr", "draft_stride", "cand_ptr",
    "q_ptr", "keep_ptr",
)
@triton.jit(do_not_specialize_on_alignment=_SCAN_ARGS)
def _pl_scan_kernel(
    tok_ptr,
    tok_stride,
    pool_ptr,
    prefix_ptr,
    draft_ptr,
    draft_stride,
    best_ptr,
    N: tl.constexpr,
    SEG: tl.constexpr,
    BLOCK: tl.constexpr,
    c3_ptr=None,
    c3_stride=0,
    C3: tl.constexpr = False,
):
    row = tl.program_id(0)
    lo = tl.program_id(1) * SEG
    lat = tl.full([BLOCK], -1, tl.int32)
    pool = tl.load(pool_ptr + row).to(tl.int64)
    prefix = tl.load(prefix_ptr + row).to(tl.int32)
    base = tok_ptr + pool * tok_stride
    bonus = tl.load(draft_ptr + row * draft_stride).to(tl.int32)
    hi = tl.where(prefix >= N, tl.minimum(lo + SEG, prefix), 0)
    best = tl.full([BLOCK], -1, tl.int32)
    for it in tl.static_range(0, SEG // BLOCK):
        offs = lo + it * BLOCK + tl.arange(0, BLOCK)
        ok = (offs < hi) & (offs >= N - 1)
        run = ok & (tl.load(base + offs, mask=ok, other=-1) == bonus)
        hit = run
        tier = tl.zeros([BLOCK], tl.int32)
        for k in tl.static_range(1, 4 * N):
            want = tl.load(base + prefix - k, mask=prefix >= k, other=-2)
            run = run & (tl.load(base + offs - k, mask=run & (offs >= k), other=-3) == want)
            if C3 and k == 2:
                lat = tl.where(run, offs, lat)
            if k == N - 1:
                hit = run
            if k == 2 * N - 1:
                tier += run.to(tl.int32)
            if k == 4 * N - 1:
                tier += run.to(tl.int32)
        best = tl.maximum(best, tl.where(hit, tier * (1 << 28) + offs, -1))
    tl.atomic_max(best_ptr + row, tl.max(best, axis=0))
    if C3:  # patch PL4: each segment's 4 latest 3-token matches (each lane's latest)
        for c in tl.static_range(4):
            v = tl.max(lat, axis=0); tl.store(c3_ptr + row * c3_stride + tl.program_id(1) * 4 + c, v); lat = tl.where(lat == v, -1, lat)
@triton.jit(do_not_specialize=("ts", "d_s", "c3_s", "NC"), do_not_specialize_on_alignment=("tp", "pp", "xp", "bp", "dp", "c3", "cp", "sp"))  # patch PL4S: one compile a run
def _pl4_kernel(tp, ts, pp, xp, bp, dp, d_s, c3, c3_s, cp, sp, NC, NM: tl.constexpr, S: tl.constexpr, K: tl.constexpr, T: tl.constexpr, G: tl.constexpr):
    r = tl.program_id(0); base = tp + tl.load(pp + r).to(tl.int64) * ts; n = tl.load(xp + r).to(tl.int32)
    bonus = tl.load(dp + r * d_s); k = tl.arange(0, K); cb = cp + r * S * K; sb = sp + r * S * K * K
    pd = 0; ud = 1.0; ds = 0.0
    for s in tl.static_range(S):
        xd = tl.load(sb + (s * K + pd) * K + k); ud = ud / tl.sum(tl.exp(xd - tl.max(xd, axis=0)), axis=0); ds += ud; pd = tl.argmax(xd, axis=0)
    bv = -1.0; bq = -1
    for t0 in range(0, NM, T):
        i = t0 + tl.arange(0, T); q = tl.load(c3 + r * c3_s + i, mask=i < NC, other=-1)
        ok = q >= 0; p = tl.zeros([T], tl.int32); u = tl.full([T], 1.0, tl.float32); v = tl.zeros([T], tl.float32); a = q
        for s in tl.static_range(S):
            j = q + 1 + s; ok = ok & (j <= n)
            t = tl.where(j == n, bonus, tl.load(base + j, mask=ok & (j < n), other=-1).to(tl.int64))
            if s < 2: a = (a << 32) + t if s else t
            e = t[:, None] == tl.load(cb + s * K + k)[None, :]; inc = tl.max(e.to(tl.int32), axis=1) > 0; c = tl.min(tl.where(e, k[None, :], K), axis=1)
            x = tl.load(sb + (s * K + tl.maximum(p, 0))[:, None] * K + k[None, :]); xc = tl.sum(tl.where(k[None, :] == c[:, None], x, 0.0), axis=1)
            rk = tl.sum(((x > xc[:, None]) | ((x == xc[:, None]) & (k[None, :] < c[:, None]))).to(tl.int32), axis=1)
            pr = tl.exp(xc - tl.max(x, axis=1)) / tl.sum(tl.exp(x - tl.max(x, axis=1)[:, None]), axis=1)
            u = u * tl.where(ok, tl.where(inc & (p >= 0) & (rk < 4), pr, tl.where(inc, 0.02, 0.002)), 0.0); v += u; p = tl.where(inc, c, -1)
        if G > -1.5: w = tl.sum((a[:, None] == a[None, :]).to(tl.int32), axis=1); v += tl.where(w == 1, -1.0, 0.35 * (w - 1))  # PL5
        v = tl.where(q >= 0, v, -1.0); tm = tl.max(v, axis=0); tq = tl.max(tl.where(v == tm, q, -1), axis=0)
        up = (tm > bv) | ((tm == bv) & (tq > bq)); bv = tl.where(up, tm, bv); bq = tl.where(up, tq, bq)
    sw = (tl.load(bp + r) < 0) & (bq >= 0) & (bv > ds + G)
    tl.store(bp + r, bq, mask=sw)  # the merge fills from it
@triton.jit(do_not_specialize_on_alignment=_MERGE_ARGS)
def _pl_merge_kernel(
    tok_ptr,
    tok_stride,
    tok_cap,
    pool_ptr,
    prefix_ptr,
    best_ptr,
    draft_ptr,
    draft_stride,
    cand_ptr,
    q_ptr,
    keep_ptr,
    B: tl.constexpr,
    BP: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    START: tl.constexpr,
    HAS_Q: tl.constexpr,
    HAS_KEEP: tl.constexpr = False,
):
    row = tl.program_id(0)
    pool = tl.load(pool_ptr + row).to(tl.int64)
    prefix = tl.load(prefix_ptr + row).to(tl.int32)
    base = tok_ptr + pool * tok_stride
    code = tl.load(best_ptr + row)
    tl.store(best_ptr + row, -1)
    has = code >= 0
    best = code % (1 << 28)
    j = tl.arange(0, BP)
    jin = j < B
    d = tl.load(draft_ptr + row * draft_stride + j, mask=jin, other=0)
    bonus = tl.sum(tl.where(j == 0, d, 0), axis=0)
    lpos = best + j
    good = has & jin & (j >= START) & (lpos <= prefix)
    look = tl.load(base + lpos, mask=good & (lpos < prefix), other=0).to(tl.int64)
    look = tl.where(lpos == prefix, bonus, look)
    good = good & (look >= 0)
    first_bad = tl.min(tl.where((j >= START) & jin & (good == 0), j, BP), axis=0)
    use = (j >= START) & (j < first_bad) & jin
    new = tl.where(use, look, d)
    tl.store(draft_ptr + row * draft_stride + j, new, mask=use)
    if HAS_Q:
        kk = tl.arange(0, KP)
        slot_k = (j - 1)[:, None] * K + kk[None, :]
        umask = use[:, None] & (kk < K)[None, :]
        tl.store(cand_ptr + row * (B - 1) * K + slot_k, look[:, None] + kk[None, :] * 0, mask=umask)
        tl.store(q_ptr + row * (B - 1) * K + slot_k, tl.full([BP, KP], 1.0, tl.float32), mask=umask)
    tl.store(base + prefix + j, new.to(tl.int32), mask=jin & (prefix + j < tok_cap))
    if HAS_KEEP:  # patch NARB: rows 0 .. first_bad - 1 verify the filled slots
        tl.store(keep_ptr + row, tl.maximum(tl.load(keep_ptr + row), tl.where(has & (first_bad > START), tl.minimum(first_bad, B), 0)))
def launch(tok, best, draft, pool, prefix, cand, q, *, width, n, start, seg=SEG, block=BLOCK, keep=None, pl4=None):
    bs, B = draft.shape
    width = max(1, min(int(width), tok.shape[1]))
    has_q = cand is not None and q is not None
    k = int(cand.shape[-1]) if has_q else 1
    ns = triton.cdiv(width, seg)
    _pl_scan_kernel[(bs, ns)](
        tok, tok.stride(0), pool, prefix, draft, draft.stride(0), best, N=n, SEG=seg, BLOCK=block,
        **({} if pl4 is None else dict(c3_ptr=pl4[0], c3_stride=pl4[0].stride(0), C3=True)),
    )
    if pl4 is not None:  # patch PL4
        c3, pc, sc = pl4
        _pl4_kernel[(bs,)](tok, tok.stride(0), pool, prefix, best, draft, draft.stride(0), c3, c3.stride(0), pc, sc, ns * 4, c3.shape[1],
                           S=B - 1, K=pc.shape[-1], T=64, G=-1.5 + PL5 / 4, num_warps=4)
    _pl_merge_kernel[(bs,)](
        tok, tok.stride(0), tok.shape[1], pool, prefix, best, draft, draft.stride(0),
        cand if has_q else draft, q if has_q else draft, draft if keep is None else keep,
        B=B, BP=triton.next_power_of_2(B), K=k, KP=triton.next_power_of_2(k), START=start, HAS_Q=has_q, HAS_KEEP=keep is not None,
        num_warps=1,
    )
class PromptLookup:
    def __init__(self, *, req_to_token: torch.Tensor, block_size: int, tp_rank: int, tp_group=None, cand_k: int = 16):
        device = req_to_token.device
        rows, cap = req_to_token.shape
        self.device = device
        self.block_size = int(block_size)
        self.tp_rank = int(tp_rank)
        self.tp_group = tp_group
        self.cand_k = max(1, int(cand_k))
        self._use_pin = device.type == "cuda"
        self._stage_buf: Optional[torch.Tensor] = None
        self._stage_event = None
        self.owner: Dict[int, Tuple[str, int]] = {}
        self.off = False
        built = self._build(rows, cap)
        if not self._all_ranks_ok(built):
            if built:
                logger.warning("MSOKC_PL prompt lookup off on rank %d: another rank could not build it", self.tp_rank)
            self.off = True
            self.tok = torch.empty((0, 0), dtype=torch.int32, device=device)
        if self.tp_rank == 0:
            logger.info(
                "MSOKC_PL %s: match tiers n=%d,%d,%d (longest tier, latest copy within it), full mode, no gate, token rows %d x %d (%.1f MB)",
                "off" if self.off else "on", 4 * MATCH_LEN, 2 * MATCH_LEN, MATCH_LEN, rows, cap, rows * cap * 4 / 2**20,
            )
    def _build(self, rows: int, cap: int) -> bool:
        try:
            if cap >= TIER:
                raise ValueError("token rows of %d exceed %d" % (cap, TIER))
            device = self.device
            self.tok = torch.zeros((rows, cap), dtype=torch.int32, device=device)
            self.best = torch.full((rows,), -1, dtype=torch.int32, device=device)
            self.c3 = torch.full((rows, triton.cdiv(cap, SEG) * 4), -1, dtype=torch.int32, device=device) if PL4 else None
            self._warm()
            if self._use_pin:
                self._stage_buf = self._pinned_empty(STAGE_MIN)
            return True
        except Exception as e:
            logger.warning("MSOKC_PL prompt lookup cannot build on rank %d: %s", self.tp_rank, e)
            return False
    def _pinned_empty(self, n: int) -> torch.Tensor:
        return torch.empty(n, dtype=torch.int32, pin_memory=True)
    def _new_event(self):
        return torch.cuda.Event()
    def _stage(self, values: np.ndarray) -> torch.Tensor:
        if self._stage_event is not None:
            self._stage_event.synchronize()
        if self._stage_buf is None or self._stage_buf.numel() < values.size:
            self._stage_buf = self._pinned_empty(max(values.size, STAGE_MIN))
        view = self._stage_buf[: values.size]
        view.copy_(torch.from_numpy(values))
        return view
    def _all_ranks_ok(self, ok: bool) -> bool:
        group = self.tp_group
        if group is None or getattr(group, "world_size", 1) <= 1:
            return ok
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
        return bool(flag.item())
    def _warm(self) -> None:
        dev, B, K = self.device, self.block_size, self.cand_k
        for has_q in (True, False):
            for start in (1, B):
              for w in range(4 if start == 1 and self.c3 is not None else 2):  # patch PL4S: keep and the PL4 pick too, so no kernel compiles while serving
                tok = torch.zeros((2, 64), dtype=torch.int32, device=dev)
                draft = torch.zeros((1, B), dtype=torch.int64, device=dev)
                cand = torch.zeros((1, B - 1, self.cand_k), dtype=torch.int64, device=dev) if has_q else None
                q = torch.zeros((1, B - 1, self.cand_k), dtype=torch.float32, device=dev) if has_q else None
                launch(
                    tok, torch.full((2,), -1, dtype=torch.int32, device=dev),
                    draft, torch.ones((1,), dtype=torch.int64, device=dev), torch.full((1,), 20, dtype=torch.int64, device=dev),
                    cand, q, width=64, n=MATCH_LEN, start=start, keep=torch.full((1,), 8, dtype=torch.int32, device=dev) if w & 1 else None,
                    pl4=(self.c3, torch.zeros((1, B - 1, K), dtype=torch.int64, device=dev), torch.zeros((1, B - 1, K, K), device=dev)) if w > 1 else None,
                )
    def on_extend(self, batch) -> None:
        if self.off:
            return
        if batch.prefix_lens is None or batch.extend_lens is None:
            return
        parts, spans = [], []
        for i, req in enumerate(batch.reqs):
            if i >= min(len(batch.prefix_lens), len(batch.extend_lens)):
                break
            pool = req.kv.req_pool_idx
            if pool is None:
                continue
            pool = int(pool)
            end = int(batch.prefix_lens[i]) + int(batch.extend_lens[i])
            rid, written = self.owner.get(pool, (None, 0))
            fresh = rid != req.rid
            if fresh:
                written = 0
            fill = req.full_untruncated_fill_ids
            if end > len(fill) or end > self.tok.shape[1] or (fresh and end <= 0):
                if fresh:
                    self.tok[pool].fill_(-1)
                    self.owner[pool] = (req.rid, 0)
                continue
            if end <= written:
                continue
            parts.append(np.frombuffer(fill[written:end], dtype=np.int64))
            spans.append((pool, written, end))
            self.owner[pool] = (req.rid, end)
        if not parts:
            return
        flat = np.concatenate(parts).astype(np.int32)
        if self._use_pin:
            values = self._stage(flat).to(self.device, non_blocking=True)
            self._stage_event = self._new_event()
            self._stage_event.record()
        else:
            values = torch.from_numpy(flat).to(self.device)
        offset = 0
        for pool, start, end in spans:
            self.tok[pool, start:end].copy_(values[offset : offset + end - start])
            offset += end - start
    def step(self, *, draft_tokens, req_pool_indices, prefix_lens, cand, q, len_bound: int, fill: bool = True, keep=None, lat=None) -> None:
        if self.off:
            return
        if lat and fill and not getattr(self, "l4", 0):  # patch PL4: once
            self.l4 = 1; logger.info("MSOKC_PL4 on, PL5 %d: pick kernel runs (first at %d requests, rank %d)", PL5, draft_tokens.shape[0], self.tp_rank)
        try:
            launch(
                self.tok, self.best, draft_tokens, req_pool_indices,
                prefix_lens, cand, q, width=len_bound, n=MATCH_LEN, start=1 if fill else draft_tokens.shape[1], keep=keep,
                pl4=(self.c3, *lat) if lat and fill and PL4 else None,
            )
        except Exception:
            logger.error("MSOKC_PL step failed on rank %d; the error stops the server", self.tp_rank)
            raise
