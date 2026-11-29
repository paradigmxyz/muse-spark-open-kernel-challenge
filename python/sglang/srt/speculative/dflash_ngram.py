from __future__ import annotations
import logging
from typing import List, Optional
import os
import time
import torch
import triton
import triton.language as tl
logger = logging.getLogger(__name__)
@triton.jit
def _ngram_scan_kernel(
    hist_ptr,
    hist_stride,
    rows_ptr,
    lens_ptr,
    found_ptr,
    found2_ptr,
    cap,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    KX: tl.constexpr,
    MIN_N: tl.constexpr,
    P2: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    row = hist_ptr + tl.load(rows_ptr + b).to(tl.int64) * hist_stride
    L = tl.load(lens_ptr + b).to(tl.int32)
    if (L >= 5) & (L <= cap):
        q0 = tl.load(row + L - 3)
        q1 = tl.load(row + L - 2)
        q2 = tl.load(row + L - 1)
        lo = s * CHUNK
        hi = tl.minimum(lo + CHUNK, L - 3)
        best = -1
        best2 = -1
        for start in range(lo, hi, BLOCK):
            p = start + tl.arange(0, BLOCK)
            ok = p < hi
            a0 = tl.load(row + p, mask=ok, other=-1)
            a1 = tl.load(row + p + 1, mask=ok, other=-1)
            a2 = tl.load(row + p + 2, mask=ok, other=-1)
            alive = ok & (a0 == q0) & (a1 == q1) & (a2 == q2)
            if tl.max(alive.to(tl.int32), axis=0) > 0:
                ln = alive.to(tl.int32) * 3
                for i in tl.static_range(KX):
                    pa = p - 1 - i
                    live = alive & (pa >= 0)
                    a = tl.load(row + pa, mask=live, other=-2)
                    qv = tl.load(row + tl.maximum(L - 4 - i, 0))
                    alive = live & (a == qv)
                    ln += alive.to(tl.int32)
                key = tl.where(ln >= 3, (ln << 24) | (p + 3), -1)
                best = tl.maximum(best, tl.max(key, axis=0))
                if P2:  # P2 (compile-time): the most recent site with a match >= MIN_N (continuation start)
                    best2 = tl.maximum(best2, tl.max(tl.where(ln >= MIN_N, p + 3, -1), axis=0))
        if best >= 0:
            tl.atomic_max(found_ptr + b, best)
        if P2:
            if best2 >= 0:
                tl.atomic_max(found2_ptr + b, best2)
@triton.jit
def _ngram_merge_kernel(
    hist_ptr,
    hist_stride,
    rows_ptr,
    lens_ptr,
    found_ptr,
    found2_ptr,
    draft_ptr,
    draft_stride,
    changed_ptr,
    rstat_ptr,
    cur_ptr,
    age_ptr,
    cap,
    wrap,
    resync,
    MIN_N: tl.constexpr,
    GATE_FIRST: tl.constexpr,
    GATE_WARMUP: tl.constexpr,
    D: tl.constexpr,
    DP: tl.constexpr,
    P2: tl.constexpr,
):
    b = tl.program_id(0)
    r = tl.load(rows_ptr + b).to(tl.int64)
    row = hist_ptr + r * hist_stride
    L = tl.load(lens_ptr + b).to(tl.int32)
    key = tl.load(found_ptr + b)
    n = tl.where(key >= 0, key >> 24, 0)
    pos = key & 0xFFFFFF
    use = (n >= MIN_N) & (L <= cap)
    if GATE_WARMUP > 0:
        k = tl.arange(0, 4)
        st = tl.load(rstat_ptr + r * 4 + k).to(tl.int64)
        ng_tok = tl.sum(tl.where(k == 0, st, 0), axis=0)
        ng_blk = tl.sum(tl.where(k == 1, st, 0), axis=0)
        df_tok = tl.sum(tl.where(k == 2, st, 0), axis=0)
        df_blk = tl.sum(tl.where(k == 3, st, 0), axis=0)
        use = use & ((ng_blk < GATE_WARMUP) | ((df_blk >= 2) & (10 * ng_tok * df_blk >= 9 * df_tok * ng_blk)))
    j = tl.arange(0, DP)
    jj = tl.where((wrap != 0) & (pos + j >= L), j % tl.maximum(L - pos, 1), j)  # P5: periodic continuation past the history end
    m = (j < D) & use & (pos + jj < L)
    cand = tl.load(row + pos + jj, mask=m, other=-1).to(tl.int64)
    dft = tl.load(draft_ptr + b * draft_stride + j, mask=j < D, other=0)
    first = tl.min(tl.where(m & (cand != dft), j, DP), axis=0)
    if P2:  # P2 (compile-time): the most recent >= MIN_N site; it wins only if its first disagreement with DFlash comes strictly later
        pos2 = tl.load(found2_ptr + b)
        jj2 = tl.where((wrap != 0) & (pos2 + j >= L), j % tl.maximum(L - pos2, 1), j)
        m2 = (j < D) & use & (pos2 >= 0) & (pos2 + jj2 < L)
        cand2 = tl.load(row + tl.maximum(pos2, 0) + jj2, mask=m2, other=-1).to(tl.int64)
        first2 = tl.min(tl.where(m2 & (cand2 != dft), j, DP), axis=0)
        take2 = (pos2 >= 0) & use & (first2 > first)
        cand = tl.where(take2, cand2, cand)
        m = tl.where(take2, m2, m)
        first = tl.where(take2, first2, first)
    changed = use & (first < D)
    if GATE_FIRST:
        m = m & (first > 0)
        changed = changed & (first > 0)
    tl.store(draft_ptr + b * draft_stride + j, cand, mask=m & (j >= first))
    if resync != 0:  # P3: no fresh match -> the aligned cursor spans (offsets 0, +1, -1), first one agreeing with DFlash on slots 0-1
        cb = tl.load(cur_ptr + r)
        rs = (~use) & (tl.load(age_ptr + r) < 3) & (L <= cap)
        done = rs & (~rs)
        for o in tl.static_range(3):
            src = cb + (o if o < 2 else -1)
            mm = (j < D) & (src + j < L) & (src + j >= 0)
            cc = tl.load(row + src + j, mask=mm & rs, other=-1).to(tl.int64)
            agree = tl.sum(tl.where((j < 2) & mm & (cc == dft), 1, 0), axis=0) == 2
            take = rs & agree & (~done)
            f2 = tl.min(tl.where(mm & (cc != dft), j, DP), axis=0)
            tl.store(draft_ptr + b * draft_stride + j, cc, mask=take & mm & (j >= f2))
            changed = changed | (take & (f2 < D))
            done = done | take
    bucket = tl.where(n >= 16, 5, tl.where(n >= 8, 4, tl.where(n >= 6, 3, tl.where(n >= 4, 2, 1))))
    tl.store(changed_ptr + b, tl.where(changed, bucket, 0).to(tl.int32))
@triton.jit
def _accept_stats_kernel(changed_ptr, commit_ptr, stats_ptr, rows_ptr, rstat_ptr, GATE_DECAY: tl.constexpr):
    b = tl.program_id(0)
    c = tl.load(changed_ptr + b)
    n = tl.load(commit_ptr + b).to(tl.int64)
    tl.atomic_add(stats_ptr + 2 * c, n)
    tl.atomic_add(stats_ptr + 2 * c + 1, n * 0 + 1)
    if GATE_DECAY > 0:
        r = tl.load(rows_ptr + b).to(tl.int64)
        k = tl.arange(0, 4)
        off = tl.where(c > 0, 0, 2)
        st = tl.load(rstat_ptr + r * 4 + k) + tl.where(k == off, n.to(tl.int32), tl.where(k == off + 1, 1, 0))
        blocks = tl.sum(tl.where((k % 2) == 1, st, 0), axis=0)
        st = tl.where(blocks >= GATE_DECAY, st // 2, st)
        tl.store(rstat_ptr + r * 4 + k, st)
@triton.jit
def _hist_write_kernel(
    hist_ptr, hist_stride, rows_ptr, start_ptr, toks_ptr, ntok_ptr, cap, W: tl.constexpr, WP: tl.constexpr
):
    b = tl.program_id(0)
    row = hist_ptr + tl.load(rows_ptr + b).to(tl.int64) * hist_stride
    st = tl.load(start_ptr + b).to(tl.int64)
    n = tl.load(ntok_ptr + b).to(tl.int64)
    j = tl.arange(0, WP)
    m = (j < W) & (j < n) & ((st + j) < cap)
    t = tl.load(toks_ptr + b * W + j, mask=j < W, other=0)
    tl.store(row + st + j, t.to(tl.int32), mask=m)
_PINNED_RING = os.environ.get("SGLANG_MUSE_NGRAM_PINNED_RING", "1") != "0"
WRAP = [0]  # P5 wrap: 0 = shipped merge; set once at boot by the tournament vote
P2OK = [0]  # P2SITE: every rank compiled + ran the P2 variants at creation (all-rank MIN); 0 -> no P2 recording, flags 4 / 6 masked
P0 = {"rid": {}, "s": []}
P0_REC_S, P0_REC_N = 60.0, 2048  # recording ends by itself (an aborted score request must not leak it into serving)


def _p0_live() -> bool:
    if P0["rid"] and (len(P0["s"]) >= P0_REC_N or time.monotonic() > P0.get("dl", float("inf"))):
        P0["rid"].clear(), P0["s"].clear(), P0.pop("dl", None)
    return bool(P0["rid"])  # boot-only acceptance tournament: rows of warmup requests with rid 'muse-p0-*' (never a serving rid)


def _p0_score():
    # Single pass: greedy verify is lossless, so each request's committed tokens ARE the truth; score every recorded block exactly.
    tr, g, wd = {}, {}, []
    for e in P0["s"]:
        for rid, st, toks, c in zip(*e[1:]) if e[0] == "c" else ():
            for k in range(c):
                tr.setdefault(rid, {})[st + 1 + k] = toks[k]
    for e in P0["s"]:
        for rid, st, d, m, cp, n, cw, rsp, ag, c2 in zip(*e[1:]) if e[0] == "r" else ():
            t = [tr.get(rid, {}).get(st + 1 + j) for j in range(len(d))]
            if None in t:
                continue
            a = [next((j for j, (x, y) in enumerate(zip(c, t)) if x != y), len(t)) for c in (d, m, cp)]
            base = _acc(_emu(d, cp, n), t)
            wd.append((rid, _acc(_emu(d, cw, n), t) - base, _acc(_emu_rs(_emu(d, cp, n), d, rsp, ag, n), t) - base,
                       _acc(_emu_rs(_emu(d, cw, n), d, rsp, ag, n), t) - base, _acc(_emu_p2(d, cp, c2, n), t) - base,
                       _acc(_emu_rs(_emu_p2(d, cp, c2, n), d, rsp, ag, n), t) - base,
                       _acc(_emu(d, cp, n, 16), t) - base, _acc(_emu(d, cp, n, 32), t) - base))  # wrap / rs / both / p2 / p2rs / n16 / n32
            g["fid"] = g.get("fid", 0) + (_emu(d, cp, n) == list(m))  # emulation fidelity vs the recorded shipped merge
            b = 0 if n < 12 else 1 if n < 32 else 2
            for k, v in (("n", 1), ("d", a[0]), ("s", a[1]), ("c", a[2]), ("o", max(a)), (f"b{b}", 1), (f"c{b}", a[2]), (f"d{b}", a[0])):
                g[k] = g.get(k, 0) + v
            for j in range(7):
                g[f"p{j}"] = g.get(f"p{j}", 0) + (a[0] > j)
    q = lambda k, n: g.get(k, 0) / max(n, 1)  # noqa: E731
    n = g.get("n", 0)
    out = [f"n{n} E df{1 + q('d', n):.2f} ship{1 + q('s', n):.2f} cp{1 + q('c', n):.2f} orc{1 + q('o', n):.2f}",
           "df r " + "/".join(f"{q(f'p{j}', g.get(f'p{j - 1}', 0) if j else n):.2f}" for j in range(7))]
    out += [f"m{('6-11', '12-31', '32')[b]}:{g.get(f'b{b}', 0)} cp{q(f'c{b}', g.get(f'b{b}', 0)):.2f}/df{q(f'd{b}', g.get(f'b{b}', 0)):.2f}" for b in range(3)]
    k, on, best, res = len(wd), 0, 0.0, []
    for flag, col in ((1, 1), (2, 2), (3, 3), (4, 4), (6, 5), (8, 6), (16, 7)):  # + 8 / 16: copy only from n >= 16 / 32 (Lever A)
        mu = sum(x[col] for x in wd) / max(k, 1)
        blk = {}
        for x in wd:  # steps of one turn are autocorrelated: the noise bar is the SE over per-turn blocks
            blk.setdefault(x[0], []).append(x[col])
        bm = [sum(v) / len(v) for v in blk.values()]
        nb = len(bm)
        se = (sum((y - mu) ** 2 for y in bm) / max(nb - 1, 1) / max(nb, 1)) ** 0.5 if nb > 1 else float("inf")
        res.append((flag, mu, se))
        if k >= 300 and nb >= 4 and mu >= max(5 * se, 0.01) and mu > best:  # 5 x SE: the best of 7 candidates
            on, best = flag, mu
    mu, se = next(((m_, s_) for f_, m_, s_ in res if f_ == on), res[0][1:])
    out.append(" ".join(f"{_NAMES[f_]} {m_:+.3f}+-{min(s_, 9.999):.3f}" for f_, m_, s_ in res)
               + f" n{k} b{nb} fid {g.get('fid', 0) / max(n, 1):.2f}")
    out.append(f"wrap dE {mu:+.3f}+-{min(se, 9.999):.3f} n{k} b{nb} fid {g.get('fid', 0) / max(n, 1):.2f} -> "
               + ("ON" if on else "off") + f" flags {on}")
    from sglang.srt.layers.muse_spark import muse_spark_xray
    muse_spark_xray.record("accept-tourney", " ".join(out))
    P0["s"].clear()
    return on


def _emu(d, c, n, min_n=6):  # the shipped merge (GATE_FIRST, copy wins from the first disagreement; the row gate not modeled)
    if n < min_n:
        return list(d)
    first = next((j for j, (x, y) in enumerate(zip(c, d)) if x != -1 and x != y), len(d))
    if first in (0, len(d)):
        return list(d)
    return [y if j < first or x == -1 else x for j, (x, y) in enumerate(zip(c, d))]


_NAMES = {1: "wrap", 2: "rs", 3: "both", 4: "p2", 6: "p2rs", 8: "n16", 16: "n32"}
P2WHY = ["-"]


def _emu_p2(d, c, c2, n, min_n=6):  # P2: the second site wins only if its first disagreement with DFlash comes strictly later
    if n < min_n or not c2 or c2[0] == -2:
        return _emu(d, c, n, min_n)
    f = lambda s: next((j for j, (x, y) in enumerate(zip(s, d)) if x != -1 and x != y), 8)  # noqa: E731 - the kernel's DP sentinel
    return _emu(d, c2 if f(c2) > f(c) else c, n, min_n)


def _emu_rs(b, d, rsp, age, n, min_n=6):  # P3 on top of merge result b: only when no fresh match, age < 3, first span agreeing on 0-1
    if n >= min_n or age >= 3:
        return b
    for c in rsp:
        if c[0] == d[0] and c[1] == d[1] and c[0] != -1 and c[1] != -1:
            f2 = next((j for j, (x, y) in enumerate(zip(c, d)) if x != -1 and x != y), len(d))
            return [y if j < f2 or x == -1 else x for j, (x, y) in enumerate(zip(c, d))]
    return b


def _acc(b, t):
    return next((j for j, (x, y) in enumerate(zip(b, t)) if x != y), len(t))


def _vote(on: int, op="bcast") -> int:  # rank 0's decision to every TP rank ('min': every rank must agree); outside every try
    if torch.distributed.is_initialized():
        from sglang.srt.distributed import get_tp_group
        grp = get_tp_group().cpu_group
        v = torch.tensor([on], dtype=torch.int32)
        if op == "min":
            torch.distributed.all_reduce(v, op=torch.distributed.ReduceOp.MIN, group=grp)
        else:
            torch.distributed.broadcast(v, src=torch.distributed.get_global_rank(grp, 0), group=grp)
        on = int(v.item())
    return on
_ASYNC_RESET = os.environ.get("SGLANG_MUSE_NGRAM_ASYNC_RESET", "1") != "0"
class DFlashNgramProposer:
    @property
    def MIN_N(self) -> int:  # Lever A (T5): the voted copy threshold (WRAP bit 16 -> 32 = KX-saturated match, bit 8 -> 16, else 6)
        return 32 if WRAP[0] & 16 else 16 if WRAP[0] & 8 else 6
    KX = 29
    GATE_FIRST = True
    MIN_BATCH = 1
    GATE_WARMUP = 4
    GATE_DECAY = 64
    CHUNK = 8192
    BLOCK = 1024
    def __init__(self, num_rows: int, max_context_len: int, device):
        self.device = device
        self.cap = int(max_context_len)
        self.hist = torch.zeros((num_rows, self.cap), dtype=torch.int32, device=device)
        self._ones = torch.ones(num_rows, dtype=torch.int32, device=device)
        self._found = torch.empty(num_rows, dtype=torch.int32, device=device)
        self._found2 = torch.full((num_rows,), -1, dtype=torch.int32, device=device)  # P2: the most recent >= MIN_N site
        self._filled = {}
        self._staging = []
        self._last_applied = False
        self._changed = torch.zeros(num_rows, dtype=torch.int32, device=device)
        self._stats = torch.zeros(12, dtype=torch.int64, device=device)
        self._row_stats = torch.zeros((num_rows, 4), dtype=torch.int32, device=device)
        self._cur = torch.zeros(num_rows, dtype=torch.int32, device=device)  # P3: aligned copy source of the next output token
        self._age = torch.full((num_rows,), 99, dtype=torch.int32, device=device)  # steps since the last fresh match (>= 3: expired)
        self._jit_warm = False
        self._stats_warm = False
    def _warm_merge(self, p2=None) -> None:  # one dummy merge on scratch buffers with the voted WRAP (no request state is touched)
        dev = self.hist.device
        z = lambda *s, d=torch.int32: torch.zeros(s, dtype=d, device=dev)  # noqa: E731
        draft, changed, rstat = z(1, 8, d=torch.int64)[:, 1:], z(1), z(1, 4)  # the serving tail: draft_tokens[:, 1:]
        _ngram_scan_kernel[(1, triton.cdiv(self.cap, self.CHUNK))](self.hist, self.hist.stride(0), z(1, d=torch.int64), z(1, d=torch.int64) + 1,
                                                                  z(1) - 1, z(1) - 1, self.cap, CHUNK=self.CHUNK, BLOCK=self.BLOCK, KX=self.KX,
                                                                  MIN_N=self.MIN_N, P2=False)  # the serving scan variant compiles here too
        _ngram_merge_kernel[(1,)](self.hist, self.hist.stride(0), z(1, d=torch.int64), z(1, d=torch.int64) + 1, z(1) - 1, z(1) - 1, draft,
                                  draft.stride(0), changed, rstat, z(1), z(1), self.cap, WRAP[0] & 1, (WRAP[0] >> 1) & 1,
                                  MIN_N=self.MIN_N, P2=bool(p2 if p2 is not None else (WRAP[0] >> 2) & 1),
                                  GATE_FIRST=self.GATE_FIRST, GATE_WARMUP=self.GATE_WARMUP, D=7, DP=8)  # = the serving variant
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    def _warm_p2(self) -> None:  # the P2 = True scan + merge variants (the scan on the serving launch shape), scratch only
        z = lambda *s, d=torch.int32: torch.zeros(s, dtype=d, device=self.hist.device)  # noqa: E731
        _ngram_scan_kernel[(1, triton.cdiv(self.cap, self.CHUNK))](self.hist, self.hist.stride(0), z(1, d=torch.int64),
                                                                  z(1, d=torch.int64) + 1, z(1) - 1, z(1) - 1, self.cap, CHUNK=self.CHUNK,
                                                                  BLOCK=self.BLOCK, KX=self.KX, MIN_N=self.MIN_N, P2=True)
        self._warm_merge(p2=1)
    def fill_prompts(self, reqs: List, prefix_lens: List[int], extend_lens: List[int]) -> None:
        reused = []
        for req, pre, ext in zip(reqs, prefix_lens, extend_lens):
            row = req.kv.req_pool_idx
            if str(req.rid).startswith("muse-p0-") or P0["rid"]:
                P0["rid"].pop(row, None)
                if str(req.rid).startswith("muse-p0-score"):
                    on = 0
                    try:
                        on = _p0_score()
                    except Exception:  # boot-only: never let the tournament touch serving
                        pass
                    WRAP[0] = _vote(on)
                    if not P2OK[0]:
                        WRAP[0] &= ~4  # P2 variants not proven on every rank: never serve them
                    if WRAP[0]:  # compile + run the wrap = 1 kernel variant now (Triton specializes int == 1), not on a serving call
                        ok = 0
                        try:
                            self._warm_merge()
                            ok = 1
                        except Exception:  # noqa: BLE001 - a rank that can't run it turns it off everywhere (MIN below)
                            pass
                        WRAP[0] = WRAP[0] if _vote(ok, "min") else 0  # keep the voted flags only if every rank warmed
                    P0["rid"].clear(), P0["s"].clear(), P0.pop("dl", None)  # over: serving never records
                elif str(req.rid).startswith("muse-p0-"):
                    P0.setdefault("dl", time.monotonic() + P0_REC_S)
                    P0["rid"][row] = req.rid
            fill_ids = req.get_fill_ids()
            end = min(int(pre) + int(ext), len(fill_ids), self.cap)
            rid, done = self._filled.get(row, (None, 0))
            if rid != req.rid:
                done = 0
                reused.append(row)
            if end > done:
                ids = torch.frombuffer(fill_ids[done:end], dtype=torch.int64)
                src = self._stage(ids) if _PINNED_RING else ids.to(torch.int32).pin_memory()
                self.hist[row, done:end].copy_(src, non_blocking=True)
                done_evt = torch.cuda.Event()
                done_evt.record()
                self._staging.append((done_evt, src))
            self._filled[row] = (req.rid, max(end, done))
        if reused:
            idx = torch.tensor(reused, dtype=torch.int64, pin_memory=_ASYNC_RESET)
            idx = idx.to(self.device, non_blocking=_ASYNC_RESET)
            self._row_stats[idx] = 0
            self._age[idx] = 99
        self._staging = [(e, t) for e, t in self._staging if not e.query()]
    def _stage(self, ids: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "_ring"):
            self._ring = [torch.empty(self.cap, dtype=torch.int32, pin_memory=True) for _ in range(32)]
            self._ring_i = 0
        slot, self._ring_i = self._ring[self._ring_i], (self._ring_i + 1) % 32
        for e, t in self._staging:
            if t.data_ptr() == slot.data_ptr():
                e.synchronize()
        buf = slot[: ids.numel()]
        buf.copy_(ids)
        return buf
    def write_tokens(self, rows: torch.Tensor, start: torch.Tensor, toks: torch.Tensor, ntok: torch.Tensor):
        bs = rows.shape[0]
        if bs == 0:
            return
        toks = toks.reshape(bs, -1).contiguous()
        w = toks.shape[1]
        _hist_write_kernel[(bs,)](
            self.hist, self.hist.stride(0), rows, start, toks, ntok, self.cap, W=w, WP=triton.next_power_of_2(w)
        )
    def refine_block(
        self,
        draft_tokens: torch.Tensor,
        prefix_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        apply: bool = True,
    ) -> None:
        bs, block = draft_tokens.shape
        if bs == 0:
            return
        self.write_tokens(req_pool_indices, prefix_lens, draft_tokens[:, :1], self._ones[:bs])
        apply = apply and bs >= self.MIN_BATCH
        self._last_applied = apply
        if not self._jit_warm:
            self._jit_warm = True
            self._scan_merge(draft_tokens, torch.zeros(bs, dtype=prefix_lens.dtype, device=prefix_lens.device),
                             req_pool_indices)
        if not apply:
            return
        rec = _p0_live()
        if rec:
            dft = draft_tokens[:, 1:].tolist()
        self._scan_merge(draft_tokens, prefix_lens + 1, req_pool_indices, rec=bool(rec))
        try:
            self._p0_rec(rec and dft, draft_tokens, prefix_lens, req_pool_indices, bs, block)
        except Exception:
            P0["rid"].clear()
    def _p0_rec(self, dft, draft_tokens, prefix_lens, req_pool_indices, bs, block):
        if dft:
            rows, key = req_pool_indices.long(), self._found[:bs].long()
            pos, j = key & 0xFFFFFF, torch.arange(block - 1, device=key.device)
            idx = (pos[:, None] + j).clamp(max=self.cap - 1)
            cp = torch.where((key[:, None] >= 0) & (idx < (prefix_lens + 1)[:, None]), self.hist[rows].gather(1, idx), -1)
            per = ((prefix_lens + 1) - pos).clamp(min=1)[:, None]
            iw = torch.where(pos[:, None] + j >= (prefix_lens + 1)[:, None], pos[:, None] + j % per, pos[:, None] + j).clamp(max=self.cap - 1)
            cw = torch.where((key[:, None] >= 0) & (iw < (prefix_lens + 1)[:, None]), self.hist[rows].gather(1, iw), -1)
            cb, L1 = self._cur[rows].long(), (prefix_lens + 1).long()
            rsp = []
            for off in (0, 1, -1):
                ir = cb[:, None] + off + j
                ok = (ir >= 0) & (ir < L1[:, None])
                rsp.append(torch.where(ok, self.hist[rows].gather(1, ir.clamp(0, self.cap - 1)), -1))
            rsp = torch.stack(rsp, 1)
            age = self._age[rows]
            k2 = self._found2[:bs].long() if P2OK[0] else torch.full((bs,), -1, dtype=torch.long, device=key.device)
            i2 = (k2.clamp(min=0)[:, None] + j).clamp(max=self.cap - 1)
            c2 = torch.where(k2[:, None] < 0, -2, torch.where(i2 < (prefix_lens + 1)[:, None], self.hist[rows].gather(1, i2), -1))
            rid = [P0["rid"].get(r) for r in rows.tolist()]
            k = [i for i, x in enumerate(rid) if x]
            pick = lambda v: [v[i] for i in k]  # noqa: E731
            P0["s"].append(("r", pick(rid), pick(prefix_lens.tolist()), pick(dft), pick(draft_tokens[:, 1:].tolist()), pick(cp.tolist()),
                            pick(torch.where(key >= 0, key >> 24, 0).tolist()), pick(cw.tolist()), pick(rsp.tolist()), pick(age.tolist()),
                            pick(c2.tolist())))
    def _scan_merge(self, draft_tokens: torch.Tensor, lens: torch.Tensor, req_pool_indices: torch.Tensor, rec: bool = False) -> None:
        bs, block = draft_tokens.shape
        found, found2, p2 = self._found[:bs], self._found2[:bs], bool((WRAP[0] >> 2) & 1)
        s2 = p2 or (rec and bool(P2OK[0]))
        found.fill_(-1)
        if s2:
            found2.fill_(-1)
        _ngram_scan_kernel[(bs, triton.cdiv(self.cap, self.CHUNK))](
            self.hist, self.hist.stride(0), req_pool_indices, lens, found, found2, self.cap,
            CHUNK=self.CHUNK, BLOCK=self.BLOCK, KX=self.KX, MIN_N=self.MIN_N, P2=s2,
        )
        tail = draft_tokens[:, 1:]
        d = block - 1
        _ngram_merge_kernel[(bs,)](
            self.hist, self.hist.stride(0), req_pool_indices, lens, found, found2, tail, tail.stride(0), self._changed,
            self._row_stats, self._cur, self._age, self.cap, WRAP[0] & 1, (WRAP[0] >> 1) & 1, MIN_N=self.MIN_N, P2=p2, GATE_FIRST=self.GATE_FIRST, GATE_WARMUP=self.GATE_WARMUP,
            D=d, DP=triton.next_power_of_2(d),
        )
    def commit(
        self,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> None:
        self.write_tokens(req_pool_indices, prefix_lens + 1, out_tokens, commit_lens)
        bs = commit_lens.shape[0]
        if bs and _p0_live():
            try:
                rid = [P0["rid"].get(r) for r in req_pool_indices.tolist()]
                k = [i for i, x in enumerate(rid) if x]
                pick = lambda v: [v[i] for i in k]  # noqa: E731
                P0["s"].append(("c", pick(rid), pick(prefix_lens.tolist()), pick(out_tokens.reshape(bs, -1).tolist()), pick(commit_lens.tolist())))
            except Exception:
                P0["rid"].clear()
        if self._last_applied and bs > 0 and (WRAP[0] & 2 or P0["rid"]):  # P3 cursor: GPU-only ops, no host sync
            rows, key = req_pool_indices.long(), self._found[:bs]
            fresh, c = (key >= 0) & ((key >> 24) >= self.MIN_N), commit_lens.to(torch.int32)
            self._cur[rows] = torch.where(fresh, (key & 0xFFFFFF) + c, self._cur[rows] + c)
            self._age[rows] = torch.where(fresh, torch.zeros_like(c), (self._age[rows] + 1).clamp(max=99))
        elif WRAP[0] & 2 and bs:  # a step without the n-gram pass (T2): its rows' cursors would go stale / misaligned -> expire them
            self._age[req_pool_indices.long()] = 99
        if not self._stats_warm and bs > 0:
            self._stats_warm = True
            _accept_stats_kernel[(bs,)](
                torch.zeros_like(self._changed), commit_lens.contiguous(), torch.zeros_like(self._stats),
                req_pool_indices, torch.zeros_like(self._row_stats), GATE_DECAY=self.GATE_DECAY,
            )
        if self._last_applied and bs > 0:
            _accept_stats_kernel[(bs,)](
                self._changed, commit_lens.contiguous(), self._stats, req_pool_indices, self._row_stats,
                GATE_DECAY=self.GATE_DECAY,
            )
def maybe_create_ngram_proposer(enabled: bool, req_to_token_pool, device) -> Optional[DFlashNgramProposer]:
    from sglang.srt.layers.muse_spark import muse_spark_xray
    if not enabled or req_to_token_pool is None:
        muse_spark_xray.record("ngram", "OFF")
        return None
    rt = req_to_token_pool.req_to_token
    try:
        proposer = DFlashNgramProposer(rt.shape[0], rt.shape[1], device)
        proposer._warm_merge()  # compile + launch the serving merge kernel now: an error here turns the n-gram off (all ranks: worker MIN)
        ok2 = 0
        try:
            proposer._warm_p2()
            ok2 = 1
        except Exception as e:  # noqa: BLE001 - P2 only: the shipped variants stay
            P2WHY[0] = type(e).__name__
        P2OK[0] = ok2
        logger.info(
            "DFLASH n-gram proposer active: %d rows x %d tokens of history.", rt.shape[0], rt.shape[1]
        )
        muse_spark_xray.record("ngram", f"on min_batch {DFlashNgramProposer.MIN_BATCH} gate {DFlashNgramProposer.GATE_WARMUP}/{DFlashNgramProposer.GATE_DECAY} hist {rt.shape[0]}x{rt.shape[1]}")
    except Exception as e:  # OOM for the history, or the merge kernel's compile / launch
        logger.warning("DFLASH n-gram proposer disabled: %s", type(e).__name__)
        muse_spark_xray.record("ngram", f"OFF: {type(e).__name__}")
        P2OK[0] = 0
        proposer = None
    finally:
        P2OK[0] = _vote(P2OK[0], "min")  # every rank reaches this (no return before it): P2 on only where every rank ran it
        try:
            from sglang.srt.layers.muse_spark import muse_spark_xray as _xr
            _xr.record("ngram-p2", f"p2ok {P2OK[0]} rank0 {P2WHY[0]}")
        except Exception:  # noqa: BLE001 - diagnostics only
            pass
    return proposer
