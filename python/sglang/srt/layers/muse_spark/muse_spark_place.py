# SPDX-License-Identifier: Apache-2.0
"""Muse Spark: whole routed experts change EP rank once at start-up (SM90 NVFP4 layers), before graph capture.

Routing counts come from a fixed text, never from requests: one agent episode over the .py files of each of four package
directories this patch leaves as pinned (digest checked), as plain text (text()); the four passages are pooled.
Each (token, expert) product is computed once by the same weights at the same precision; the cross-rank sum groups the
same terms differently. Routing stays in logical ids; the kernels map ids to slots (lmap). Organisers, Nov 18: allowed.
"""

import hashlib
import json
import os
import re
import time
from array import array

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_memory, get_model, get_parallel, get_serving

_DIRS = ("srt/entrypoints", "srt/function_call", "srt/parser", "test")
_DIGEST = "c745f264eafa690b"
_TOK, _CAP, _FLOOR = 16384, 4, 0.005  # tokens per passage; swaps per layer; least saving, of all layers' mean rank rows
_SYS = (
    "You are an autonomous software engineering agent working in a Python repository. Inspect files with the tools "
    "before you answer, change code only when asked, and keep replies short."
)


def text(root, enc):
    """(digest of the input files, the first _TOK ids of each directory's episode); the rule: serving/notes_p2-ll-x4.md"""
    h, out = hashlib.sha256(), []
    for d in _DIRS:
        fs = []
        for f in sorted(os.listdir(os.path.join(root, d))):
            if f.endswith(".py"):
                with open(os.path.join(root, d, f), encoding="utf-8", errors="ignore") as fh:
                    fs.append((f"{d}/{f}", fh.read()))
                h.update(f"{fs[-1][0]}\0{fs[-1][1]}".encode())
        nm = [re.findall(r"^(?:class|def|async def) (\w+)", t, re.M) for _, t in fs]
        x = [
            _SYS,
            f"Read through the {d} package of this repository and explain how it works. Start with "
            f"`{next((n[0] for n in nm if n), 'main')}`, then go file by file and tell me anything that looks wrong.",
            json.dumps({"path": d}),
            "\n".join(f for f, _ in fs).replace(f"{d}/", ""),
        ]
        for (p, t), ns in zip(fs, nm):
            if ns:
                pat = rf"\b{ns[0]}\b"
                hit = [f"{q}:{i}:{s}" for q, u in fs for i, s in enumerate(u.splitlines(), 1) if re.search(pat, s)]
                x += [json.dumps({"pattern": pat, "path": d}), "\n".join(hit[:20]) or "No matches."]
            v = t.splitlines()[:120]
            x += [
                json.dumps({"path": p, "start_line": 1, "end_line": len(v)}),
                "\n".join(f"{i:6}\t{s}" for i, s in enumerate(v, 1)),
                f"{p} defines {len(ns)} top-level names" + (f", among them `{'`, `'.join(ns[:3])}`." if ns else "."),
            ]
        out.append(enc("\n\n".join(y for y in x if y))[:_TOK])
    return h.hexdigest()[:16], out


def calib_text():
    import sglang
    from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer

    tok = get_tokenizer(get_serving().tokenizer_path, trust_remote_code=get_model().trust_remote_code)
    d, out = text(os.path.dirname(sglang.__file__), lambda s: tok.encode(s, add_special_tokens=False))
    if d != _DIGEST:
        return "text digest differs"
    return out if min(map(len, out)) == _TOK else "text too short"


def owners(kv):
    """Post-capture KV owners: the pool, its full and SWA sub-pools"""
    return [
        o
        for p in (kv, *(getattr(kv, f, None) for f in ("full_kv_pool", "swa_kv_pool")))
        if (o := getattr(p, "_post_capture_owner", None))
    ]


def prep(mr, moes, passages, experts):
    """Rank-local, before the first distributed forward: an error here gives identity on every rank."""
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    a, n = mr.token_to_kv_pool_allocator, moes[0].gs13.numel()
    mr.req_to_token_pool.clear()
    a.clear()  # fresh: each extend takes slots 1.._TOK
    av = [getattr(a, f)() for f in ("available_size", "full_available_size", "swa_available_size") if hasattr(a, f)]
    assert min(av) > 2 * _TOK, av  # no shortfall: the dummy tree cache is never asked to evict
    p0 = [y.view(n, -1) for y in (moes[0].w13, moes[0].w2, moes[0].gs13, moes[0].gs2)]
    for m in moes:
        assert [y.view(n, -1).shape for y in (m.w13, m.w2, m.gs13, m.gs2)] == [y.shape for y in p0]
        lm = m.lmap
        assert lm.dtype == torch.int32 and lm.is_contiguous() and lm.shape == (experts,) and lm.device == m.w13.device
        m.cnt = torch.zeros(experts, dtype=torch.int64, device=m.w13.device)
    reqs = []
    for ids in passages:
        r = Req("place", "", array("q", ids), SamplingParams(temperature=0, max_new_tokens=1))
        r.full_untruncated_fill_ids = r.origin_input_ids
        r.logprob_start_len, r.extend_end = -1, len(ids)
        reqs.append(r)
    return [[torch.empty_like(y[0]) for y in p0] for _ in "ab"], reqs


def back(mr):
    """Back the calibration slots in every post-capture KV owner. place() runs it on every rank after the preparation
    agreement, whatever it decided, so a rank-local failure still leaves the same committed backing on every rank."""
    for o in owners(mr.token_to_kv_pool):
        o.ensure_prefix(_TOK + 1)  # back slots 0.._TOK of every K / V buffer (post-capture sizing credits them)


def count_rows(mr, moes, reqs):
    """[layer][passage][expert] rows, an eager prefill per passage; an error is fatal (peers may be in a collective)"""
    from sglang.benchmark.one_batch import extend

    out = [[] for _ in moes]
    try:
        for r in reqs:
            for m in moes:
                m.cnt.zero_()
            extend([r], mr)
            mr.req_to_token_pool.clear()
            mr.token_to_kv_pool_allocator.clear()
            for o, m in zip(out, moes):
                o.append(m.cnt.tolist())
    except Exception as e:
        raise RuntimeError("Muse Spark expert placement: a calibration forward failed; the start stops") from e
    return out


def choose(c, ep, cap=_CAP):
    """Greedy swaps for one layer's pooled rows per expert c: busiest rank's expert with any other rank's, lowest
    (busiest rank rows, sum of squared rank rows, moved rows, ids), each lowering the first two; identity unless the
    busiest rank falls."""
    E = len(c)
    n = E // ep
    rank = [e // n for e in range(E)]
    load = [sum(c[r * n : (r + 1) * n]) for r in range(ep)]
    m0, sw = max(load), []
    while len(sw) < cap:
        h = max(range(ep), key=lambda r: (load[r], -r))
        sq = sum(x * x for x in load)
        om = [max([load[r] for r in range(ep) if r not in (h, j)] or [0]) for j in range(ep)]
        best = None
        for a in range(E):
            if rank[a] != h:
                continue
            for b in range(E):
                j, d = rank[b], c[a] - c[b]
                if j == h or d <= 0:
                    continue
                lh, lj = load[h] - d, load[j] + d
                k = (max(om[j], lh, lj), sq - load[h] ** 2 - load[j] ** 2 + lh * lh + lj * lj, d, min(a, b), max(a, b))
                if k[:2] < (max(load), sq) and (best is None or k < best[0]):
                    best = (k, a, b, j, d)
        if best is None:
            break
        _, a, b, j, d = best
        rank[a], rank[b] = j, h
        load[h] -= d
        load[j] += d
        sw.append((a, b))
    return sw if max(load) < m0 else []


def busiest(c, sw, ep):
    s = list(range(len(c)))
    for a, b in sw:
        s[a], s[b] = s[b], s[a]
    r = [0] * ep
    for e, x in enumerate(c):
        r[s[e] * ep // len(c)] += x
    return max(r)


def summary(pc, plan, ep):
    q, d = [], 0
    for c, sw in zip(pc, plan):
        m = sum(c) / ep or 1
        b = [busiest(c, s, ep) for s in ([], sw)]
        q.append((b[0] / m, b[1] / m))
        d += b[0] - b[1]
    out = ["/".join(f"{v[int(p * (len(v) - 1))]:.2f}" for p in (0, 0.5, 0.9, 1)) for v in map(sorted, zip(*q))]
    return f"{out[0]} -> {out[1]}, {d / len(_DIRS) * 1.3e-4:.1f} ms per chunk", d


def agree(g, item):
    w = g.all_gather_object(item)
    return item if all(x == w[0] for x in w) else None


def move(g, moes, plan, st):
    """Swap experts' slots (w13, w2, both global scales) in place by broadcasts on the TP group."""
    r, n, done = g.rank_in_group, moes[0].gs13.numel(), 0
    for moe, sw in zip(moes, plan):
        s = list(range(n * g.world_size))
        parts = [x.view(n, -1) for x in (moe.w13, moe.w2, moe.gs13, moe.gs2)]
        for a, b in sw:
            ia, ib = s[a], s[b]
            for p, s0, s1 in zip(parts, *st):
                for i, buf in ((ia, s0), (ib, s1)):
                    g.broadcast(p[i % n] if i // n == r else buf, src=i // n)
                if ia // n == r:
                    p[ia % n].copy_(s1)
                if ib // n == r:
                    p[ib % n].copy_(s0)
                done += 2 * s0.nbytes
            s[a], s[b] = ib, ia
        if sw:
            moe.lmap.copy_(torch.tensor([x % n if x // n == r else -1 for x in s], dtype=torch.int32))
    return done


def place(model, mr, layers):
    """Same collectives on every rank. Doubt up to the second agreement (text, rank-local preparation) gives identity on
    every rank; the calibration KV backing then runs on every rank whatever was decided, so the committed state stays
    identical (a backing failure stops the start); an error in a calibration forward or the move stops the start; the
    choice is agreed again before moving."""
    if getattr(model, "place_log", None) is not None:
        return
    model.place_log = []
    g = get_parallel().tp_group
    ep, t0, f0 = g.world_size, time.perf_counter(), 0
    el = [i for i, m in enumerate(layers) if getattr(m.experts, "_sm90_experts", None)]
    why = None if envs.SGLANG_MUSE_SPARK_EXPERT_PLACEMENT.get() else "switched off"
    if not why and (
        ep < 2
        or not el
        or get_parallel().attn_dp_size > 1
        or get_memory().enable_unified_memory
        or any(m.ep_size != ep or m.sp_dispatcher or m.use_megamoe for m in layers)
    ):
        why = "unsupported configuration"
    if agree(g, (why, el)) is None:
        why = "ranks differ"
    moes, plan, pc, st, note = [], [[] for _ in el], None, None, ""
    if why is None:
        x = None
        if g.rank_in_group == 0:
            try:
                x = calib_text()
            except Exception as e:
                x = repr(e)[:200]
        x = g.broadcast_object(x, src=0)
        why = x if isinstance(x, str) else None
    if why is None:
        moes = [layers[i].experts._sm90_experts for i in el]
        try:
            f0 = torch.cuda.mem_get_info()[0]
            st, reqs = prep(mr, moes, x, layers[el[0]].num_experts)
        except Exception as e:
            why = repr(e)[:200]
        why = next(filter(None, g.all_gather_object(why)), None)  # one rank's doubt is every rank's
        bk = None
        try:
            back(mr)  # every rank backs, whatever the agreement decided: the committed state stays identical
        except Exception as e:
            bk = repr(e)[:200]
        if next(filter(None, g.all_gather_object(bk)), None):
            raise RuntimeError(
                "Muse Spark expert placement: the calibration KV backing failed on a rank; the start stops"
            )
    if why is None:
        cnt = count_rows(mr, moes, reqs)
        model._sm90_kernels_logged = False  # print that line again at decode capture
        if any(sum(c) != len(p) * layers[el[0]].top_k for cl in cnt for c, p in zip(cl, x)):
            why = "rows differ from tokens x top-k"
        else:
            try:  # the four passages pooled; one whole-map floor, so a text that routes evenly gives identity
                pc = [[sum(x) for x in zip(*cl)] for cl in cnt]
                plan = [choose(c, ep) for c in pc]
                s, sv = summary(pc, plan, ep)
                note = f"saves {sv * ep / sum(map(sum, pc)):.2%} of mean rank rows"
                if sv <= _FLOOR * sum(map(sum, pc)) / ep:
                    plan, note = [[] for _ in el], note + " (below floor)"
            except Exception as e:
                why = repr(e)[:200]
    for m in moes:
        m.cnt = None
    torch.cuda.empty_cache()
    tc, t1 = time.perf_counter() - t0, time.perf_counter()
    if agree(g, (why, plan)) is None:
        why = "ranks differ"
    plan = plan if why is None else [[] for _ in el]
    moved = 0
    if any(plan):
        try:
            moved = move(g, moes, plan, st)
            torch.cuda.synchronize()
        except Exception as e:
            raise RuntimeError("Muse Spark expert placement failed mid-move; the start stops") from e
    st = None
    torch.cuda.empty_cache()
    for k, i in enumerate(el):  # every map in [-1, n); a moved one holds each local slot exactly once
        v, n = layers[i].experts._sm90_experts.lmap.tolist(), layers[i].num_local_experts
        if min(v) < -1 or max(v) >= n or plan[k] and sorted(v) != [-1] * (len(v) - n) + list(range(n)):
            raise RuntimeError(f"Muse Spark expert placement: layer {i} slot map is not a permutation")
    if g.rank_in_group == 0:
        h = hashlib.sha256(repr(plan).encode()).hexdigest()[:8]
        s = summary(pc, plan, ep)[0] if pc else "-"
        model.place_log += [
            f"Muse Spark expert placement: {'swaps' if any(plan) else 'identity'} ({why or 'chosen'}); text "
            f"agent episodes {_DIGEST[:8]}, {len(_DIRS)} x {_TOK} tokens pooled, {ep} ranks agree, layers {len(el)} "
            f"eligible / {sum(map(bool, plan))} changed, {sum(map(len, plan))} swaps, table {h}; {note}",
            f"Muse Spark expert placement: busiest / mean rank rows, min/median/p90/max: {s}",
            f"Muse Spark expert placement: calibration {tc:.1f} s, move {time.perf_counter() - t1:.1f} s, "
            f"{moved / 2**20:.0f} MiB broadcast, free {f0 / 2**30:.2f} -> {f0 and torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB",
        ]
