# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# Modified by team maxgrev, Nov 16 2026: new file (patch REPRT). The count hook and the stretch rules follow patch RTP
# (muse_spark_rtp.py); the copy idea and the start-up check follow upstream SGLang #49728 (ring-buddy replication, Apache-2.0).
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from datetime import timedelta
from types import SimpleNamespace
import numpy as np
import torch
import torch.distributed as dist
logger = logging.getLogger(__name__)
# Copies are allocated at setup, before SGLang sizes the KV pool, so at a fixed --mem-fraction-static the pool shrinks
# by these bytes and total device memory does not rise.
BUDGET_GB = 3.4
MIN_T = 4096
FIT_ROWS, CHECK_ROWS, REFIT_ROWS, REFIT2_ROWS, BLOCK = 16384, 16384, 131072, 1048576, 4096
MARGIN, MARGIN_LATER, Q, MAX_ROWS, SPREAD = 0.05, 0.02, 256, 32768, 64
FIT_LIMIT_S, GLOO_LIMIT_S = 300.0, 600.0
LOCAL, WORLD, MAXE, MAXH = 32, 8, 16, 4
TAB = 4 + MAXE * (2 + 2 * MAXH)
FIT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "muse_spark_reprt_fit.py")
COUNTS = None
_rt = None
def _bcast(t, g):
    dist.broadcast(t, src=g.ranks[0], group=g.cpu_group, async_op=True).wait(timeout=timedelta(seconds=GLOO_LIMIT_S))
def _all(g, ok):
    f = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(f, op=dist.ReduceOp.MIN, group=g.cpu_group, async_op=True).wait(timeout=timedelta(seconds=GLOO_LIMIT_S))
    return bool(f.item())
def _off(me, why, fail=True):
    (logger.error if fail else logger.warning)("Muse REPRT rank %d: %s (%s)", me, "OFF" if fail else "no copies", why)
    return 0
class Counts:
    def __init__(self, L, dev):
        self.na, self.nb = REFIT2_ROWS // BLOCK, CHECK_ROWS // BLOCK
        self.spare = self.na + self.nb
        self.c = torch.zeros((L, self.spare + SPREAD, 256), dtype=torch.int32, device=dev)
        self.ar = torch.arange(MAX_ROWS, device=dev)
        self.sp = ((self.spare + self.ar % SPREAD) * 256).view(MAX_ROWS, 1)
        self.base = self.sp.clone()
        self.ones = torch.ones(MAX_ROWS * 8, dtype=torch.int32, device=dev)
    def arm(self, st, start, rows, end):
        s = self.ar[:rows] + start
        cell = s // BLOCK + (0 if st == 0 else self.na)
        self.base[:rows, 0] = torch.where(s < end, cell * 256, self.sp[:rows, 0])
    def disarm(self, rows):
        self.base[:rows].copy_(self.sp[:rows])
def count(layer, ids):
    c = COUNTS
    if MIN_T <= ids.shape[0] <= c.base.shape[0]:
        c.c[layer].view(-1).index_add_(0, (c.base[: ids.shape[0]] + ids.clamp(0, 255)).view(-1), c.ones[: ids.numel()])
def check_pairs(pairs, me):
    hold, per = {}, [0] * WORLD
    for e, d in pairs:
        if not (0 <= e < WORLD * LOCAL and 0 <= d < WORLD) or d == e // LOCAL or d in hold.get(e, ()):
            raise ValueError("bad pair %r" % ((e, d),))
        hold.setdefault(e, [e // LOCAL]).append(d)
        per[d] += 1
    if max(per) > 2 or len(hold) > MAXE or any(len(h) > MAXH for h in hold.values()):
        raise ValueError("too many copies")
    return hold, [(e, d) for e, d in pairs if d == me]
def build_tab(hold, mine, me):
    tab = [0] * TAB
    tab[0], tab[1], tab[2] = len(hold), Q, me
    for i, (e, hs) in enumerate(hold.items()):
        b = 4 + i * (2 + 2 * MAXH)
        tab[b], tab[b + 1] = e, len(hs)
        for j in range(MAXH):
            tab[b + 2 + j] = hs[j] if j < len(hs) else -1
            tab[b + 2 + MAXH + j] = (e % LOCAL if j == 0 else LOCAL + mine.index((e, me))) if j < len(hs) and hs[j] == me else -1
    return tab
def _stop():
    global COUNTS
    COUNTS = None
def _free(dev):
    return torch.cuda.mem_get_info(dev)[0] / 1e9 if dev.type == "cuda" else 0.0
def _sum(t):
    return t.view(torch.int32).to(torch.int64).sum().view(1)
class Runtime:
    def __init__(self, layers, group, dev, L):
        self.layers, self.g, self.me, self.dev = layers, group, group.rank_in_group, dev
        g0 = next(iter(layers.values()))
        self.s1, self.s2 = g0.w1.numel() // LOCAL, g0.w2.numel() // LOCAL
        self.k = min(int(BUDGET_GB * 1e9 // (self.s1 + self.s2)), 2 * len(layers))
        self.pool1 = torch.empty(max(1, self.k) * self.s1, dtype=torch.uint8, device=dev)
        self.pool2 = torch.empty(max(1, self.k) * self.s2, dtype=torch.uint8, device=dev)
        for g in layers.values():
            tab = torch.zeros(TAB, dtype=torch.int32, device=dev)
            tab[1], tab[2] = Q, self.me
            g.rep = SimpleNamespace(tab=tab, w1r=torch.full((2,), self.pool1.data_ptr(), dtype=torch.int64, device=dev),
                                    w2r=torch.full((2,), self.pool2.data_ptr(), dtype=torch.int64, device=dev),
                                    gsk1x=torch.cat([g.gsk1, g.gsk1.new_zeros(2)]), gsk2x=torch.cat([g.gsk2, g.gsk2.new_zeros(2)]),
                                    zero=torch.zeros(1, dtype=torch.int32, device=dev), min_t=MIN_T, mine=[])
        self.now = np.full((L, MAXE, 2), -1, np.int64)
        self.c = Counts(L, dev) if self.me == 0 else None
        self.round, self.done, self.bad, self.pending, self.snap, self.armed, self.dropped = 0, False, False, None, False, 0, False
        self.rows, self.seen, self.counting = [0, 0], [set(), set()], self.c is not None
    def before(self, fb):
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        if self.armed:
            self.c.disarm(self.armed)
            self.armed = 0
        if self.snap:
            self.snap = False
            self._snapshot()
        rows = 0 if fb.input_ids is None else len(fb.input_ids)
        if not self.done and fb.rids and fb.forward_mode.name in ("EXTEND", "MIXED") and rows >= MIN_T:
            self.step(fb, rows)
    def step(self, fb, rows):
        head = torch.tensor([0 if self.pending is None else 1, 1 if self.bad else 0], dtype=torch.int64)
        _bcast(head, self.g)
        if int(head[1]):
            self.done = True
            _stop()
            return _off(self.me, "rank 0's count or fit failed")
        if int(head[0]):
            pairs = torch.from_numpy(self.pending) if self.me == 0 else torch.empty(self.now.shape, dtype=torch.int64)
            _bcast(pairs, self.g)
            self.pending = None
            if int((pairs >= 0).sum()):
                self.switch(pairs.numpy())
            elif self.round == 0:
                _off(self.me, "the guard found no gain on stretch B in round %d" % self.round, fail=False)
            self.round += 1
            self.done = self.round >= 3 or self.dropped
            if self.done:
                _stop()
            if self.c is not None and not self.done:
                self.c.c[:, self.c.na :].zero_()
                self.rows[1], self.seen[1], self.counting = 0, set(), True
            return
        if self.counting:
            try:
                self._arm(fb, rows)
            except Exception:
                logger.exception("Muse REPRT: the count failed")
                self.bad, self.counting = True, False
    def _arm(self, fb, rows):
        rids = list(fb.rids or ())
        if rows <= 0 or rows > MAX_ROWS or not rids:
            return
        a_end = (FIT_ROWS, REFIT_ROWS, REFIT2_ROWS)[self.round]
        st = 0 if self.rows[0] < a_end else 1
        if st == 1:
            pre, new = fb.extend_prefix_lens_cpu, fb.extend_seq_lens_cpu
            if self.seen[0].intersection(rids) or pre is None or new is None or len(pre) != len(rids):
                return
            if any(r not in self.seen[1] and p > q for r, p, q in zip(rids, pre, new)):
                return
        self.seen[st].update(rids)
        start, self.rows[st] = self.rows[st], self.rows[st] + rows
        self.c.arm(st, start, rows, a_end if st == 0 else CHECK_ROWS)
        self.armed = rows
        if st == 1 and self.rows[1] >= CHECK_ROWS:
            self.counting, self.snap = False, True
    def _snapshot(self):
        host = self.c.c.to("cpu", non_blocking=False).numpy()
        n_a = min(self.rows[0], REFIT2_ROWS) // BLOCK
        a, b = host[:, :max(1, n_a)].copy(), host[:, self.c.na : self.c.na + self.c.nb].copy()
        threading.Thread(target=self._fit, args=(a, b, self.now.copy()), name="muse-reprt-fit", daemon=True).start()
    def _fit(self, a, b, now):
        try:
            with tempfile.TemporaryDirectory() as d:
                np.savez(os.path.join(d, "in.npz"), a=a, b=b, now=now, layers=np.array(sorted(self.layers)), k=self.k, q=Q,
                         margin=MARGIN if self.round == 0 else MARGIN_LATER)
                subprocess.run([sys.executable, FIT_PATH, os.path.join(d, "in.npz"), os.path.join(d, "out.json")], check=True,
                               timeout=FIT_LIMIT_S, stdout=subprocess.DEVNULL)
                with open(os.path.join(d, "out.json")) as f:
                    out = json.load(f)
            p = np.full(now.shape, -1, np.int64)
            if out["switch"]:
                for l, prs in out["pairs"].items():
                    p[int(l), : len(prs)] = prs
            self.pending = p
        except Exception:
            logger.exception("Muse REPRT: the fit failed")
            self.bad = True
    def switch(self, pairs):
        t0, plan, ok, batches, got = time.perf_counter(), {}, True, [], []
        sl = lambda pool, n, j: pool[j * n : (j + 1) * n]
        try:
            if self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
            slot = 0
            for l in sorted(self.layers):
                prs = [(int(e), int(d)) for e, d in pairs[l] if e >= 0]
                if prs:
                    hold, mine = check_pairs(prs, self.me)
                    plan[l] = (prs, hold, mine)
                    slot += len(mine)
            ok = slot <= self.k
            slot = 0
            for l, (prs, hold, mine) in plan.items():
                g, ops = self.layers[l], []
                for e, d in prs:
                    o, s = e // LOCAL, e % LOCAL
                    if self.me == o:
                        a, b = sl(g.w1, self.s1, s), sl(g.w2, self.s2, s)
                        meta = torch.cat([torch.cat([g.gsk1[s : s + 1], g.gsk2[s : s + 1]]).view(torch.int32).to(torch.int64), _sum(a), _sum(b)])
                        ops += [dist.P2POp(dist.isend, t, self.g.ranks[d], self.g.device_group) for t in (a, b, meta)]
                    elif self.me == d:
                        j = slot + mine.index((e, d))
                        a, b = sl(self.pool1, self.s1, j), sl(self.pool2, self.s2, j)
                        meta = torch.empty(4, dtype=torch.int64, device=self.dev)
                        ops += [dist.P2POp(dist.irecv, t, self.g.ranks[o], self.g.device_group) for t in (a, b, meta)]
                        got.append((l, mine.index((e, d)), j, a, b, meta))
                batches.append(ops)
                slot += len(mine)
        except Exception:
            logger.exception("Muse REPRT: bad copies table, or no memory for the switch")
            ok = False
        if not _all(self.g, ok):
            return _off(self.me, "a rank refused the copies table")
        try:
            for ops in batches:
                for w in dist.batch_isend_irecv(ops) if ops else ():
                    w.wait()
            if self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
            for l, i, j, a, b, meta in got:
                m = meta.cpu()
                ok &= int(m[2]) == int(_sum(a)) and int(m[3]) == int(_sum(b))
        except Exception:
            logger.exception("Muse REPRT: the peer sends failed")
            ok = False
        if not _all(self.g, ok):
            for g in self.layers.values():
                g.rep.tab.copy_(torch.tensor(build_tab({}, [], self.me), dtype=torch.int32))
                g.rep.mine = []
            self.now[:] = -1
            self.dropped = True
            return _off(self.me, "a copy arrived changed; every rank runs without copies")
        f32 = lambda v: torch.tensor([int(v)], dtype=torch.int64).to(torch.int32).view(torch.float32)
        for l, g in self.layers.items():
            r = g.rep
            if l not in plan:
                r.tab.copy_(torch.tensor(build_tab({}, [], self.me), dtype=torch.int32))
                r.mine = []
                continue
            prs, hold, mine = plan[l]
            for (ll, i, j, a, b, meta) in [x for x in got if x[0] == l]:
                m = meta.cpu()
                r.w1r[i], r.w2r[i] = a.data_ptr(), b.data_ptr()
                r.gsk1x[LOCAL + i], r.gsk2x[LOCAL + i] = f32(m[0]).item(), f32(m[1]).item()
            r.tab.copy_(torch.tensor(build_tab(hold, mine, self.me), dtype=torch.int32))
            r.mine = mine
        self.now[:] = pairs
        n, out = sum(len(p[2]) for p in plan.values()), sum(1 for p in plan.values() for e, _ in p[0] if e // LOCAL == self.me)
        logger.warning("Muse REPRT rank %d: ON (round %d), %d copies on %d layers, %.3f GB in, %.3f GB out, pause %.3f s, GPU free %.2f GB",
                       self.me, self.round, n, len(plan), n * (self.s1 + self.s2) / 1e9, out * (self.s1 + self.s2) / 1e9,
                       time.perf_counter() - t0, _free(self.dev))
@torch.no_grad()
def setup(moes):
    global COUNTS, _rt
    from sglang.srt.runtime_context import get_parallel
    group = get_parallel().tp_group
    me = group.rank_in_group
    if not moes:
        return 0
    grouped = {l: getattr(m.experts, "grouped", None) for l, m in moes.items()}
    have = torch.zeros(max(moes) + 1, dtype=torch.int32)
    for l, g in grouped.items():
        have[l] = int(g is not None)
    dist.all_reduce(have, op=dist.ReduceOp.MIN, group=group.cpu_group)
    layers = {l: grouped[l] for l in sorted(grouped) if int(have[l])}
    if not _all(group, group.world_size == WORLD and bool(layers)):
        return _off(me, "a world size other than 8, or no layer grouped on every rank")
    try:
        dev = next(iter(layers.values())).w1.device
        free0 = _free(dev)
        for l, g in layers.items():
            assert int(g.local_start[0]) == me * LOCAL, "layer %d: experts %d.. on rank %d" % (l, int(g.local_start[0]), me)
        if dev.type == "cuda":
            from sglang.srt.layers.muse_spark import muse_spark_grouped_moe as gm
            assert gm._extension(rep=True).moe_init() > 0
        rt = Runtime(layers, group, dev, max(moes) + 1)
        ok = True
    except Exception:
        logger.exception("Muse REPRT: set-up failed")
        ok = False
    if not _all(group, ok):
        for g in layers.values():
            g.rep = None
        return _off(me, "set-up failed on some rank")
    try:
        dist.all_reduce(torch.zeros(1, device=dev), group=group.device_group)
        x, y = torch.zeros(WORLD, 1024, device=dev), torch.empty(WORLD, 1024, device=dev)
        ops = [dist.P2POp(f, t[r : r + 1], group.ranks[r], group.device_group) for r in range(WORLD) if r != me
               for f, t in ((dist.isend, x), (dist.irecv, y))]
        for w in dist.batch_isend_irecv(ops):
            w.wait()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        ok = True
    except Exception:
        logger.exception("Muse REPRT: set-up failed")
        ok = False
    if not _all(group, ok):
        for g in layers.values():
            g.rep = None
        return _off(me, "the NCCL warm-up failed on some rank")
    _rt, COUNTS = rt, rt.c
    logger.warning("Muse REPRT rank %d: armed, %d empty copy slots (%.3f GB), %d layers; rank 0 counts; GPU free %.2f -> %.2f GB", me,
                   rt.k, rt.k * (rt.s1 + rt.s2) / 1e9, len(layers), free0, _free(dev))
    return len(layers)
def before_forward(forward_batch):
    if _rt is not None:
        _rt.before(forward_batch)
