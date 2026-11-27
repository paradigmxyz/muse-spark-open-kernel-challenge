# SPDX-License-Identifier: Apache-2.0
"""Request-local lookup drafting for DFLASH on Muse Spark (kernels: muse_spark/lookup_draft.cuh).

A greedy row's 7 drafts become what followed the longest earlier match (>= MIN_MATCH) of its suffix in its own request.
Verify and accept are unchanged, so committed tokens are stock's. No host sync per decode step.
"""

from __future__ import annotations

import logging
from array import array
from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.layers import muse_spark_switches as sw

logger = logging.getLogger(__name__)

BLOCK, GAMMA = 8, 7
SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64)  # match lengths round down to these
COUNTERS = ("rows", "commit", "bad", "fired", "fired_commit", "dflash_lo", "dflash_hi", "lookup_better",
            "dflash_better", "len_sum")  # fmt: skip


@cache_once
def _module():
    return load_jit(
        "muse_spark_lookup_draft", cuda_files=["muse_spark/lookup_draft.cuh"], cuda_wrappers=[("run", "msp_lk::run")]
    )


def allowed(sampling_info, has_grammar: bool) -> bool:
    """Replacing drafts is exact for batch-wide greedy verify without penalizers or grammar."""
    if has_grammar:
        return False
    if sampling_info is None:
        return True
    pen = sampling_info.penalizer_orchestrator
    return sampling_info.is_all_greedy and not (pen is not None and pen.is_required)


def reference(hist, n: int, draft, min_match: int):
    """Host model of scan + apply for one row: ``hist[:n]`` committed, ``draft[0]`` the anchor at n."""
    best = (0, 0)
    for e in range(n):
        if hist[e] == draft[0]:
            k, lim = 1, min(e + 1, SIZES[-1])
            while k < lim and hist[e - k] == hist[n - k]:
                k += 1
            best = max(best, (max(s for s in SIZES if s <= k), e))
    k, e = best
    if k < min_match:
        return list(draft)
    m = min(GAMMA, n - e)
    return [draft[0]] + (list(hist[:n]) + [draft[0]])[e + 1 : e + 1 + m] + list(draft[1 + m :])


class LookupDraft:
    def __init__(self, req_to_token: torch.Tensor, rank: int):
        self.min_match, self.rank = int(sw.MUSE_SPARK_LOOKUP_MIN_MATCH), rank
        rows, self.width = req_to_token.shape
        z = lambda *s, dtype=torch.int64: torch.zeros(s, dtype=dtype, device=req_to_token.device)
        self.hist, self.expect, self.zero = z(rows, self.width, dtype=torch.int32), z(rows) - 1, z(rows, dtype=torch.int32)
        self.bufs = (z(rows), z(rows, GAMMA), z(rows, 3, dtype=torch.int32), self.expect, z(len(COUNTERS) + 2))
        self.mod, self.owner, self.args = _module(), {}, None

    def _run(self, rows, lens, draft, out, commit, phase):
        self.mod.run(self.hist, rows, lens, draft, out, commit, *self.bufs, self.min_match, phase)

    def self_test(self) -> bool:
        """Startup check of both phases against ``reference`` (planted-repeat row, repeat-free row)."""
        t = lambda v, dtype=torch.int64: torch.tensor(v, dtype=dtype, device=self.hist.device)
        seq = [(i * i * 7 + i // 3) % 11 for i in range(9100)]
        seqs = [seq[:8930] + seq[100:171] + seq[9001:], [(i * 7919 + i * i % 1013) % 1009 for i in range(9100)]]
        lens, commit, rows = [9000, 5003], [3, 8], t([0, 1])
        for i, n in enumerate(lens):
            self.hist[i, :n] = t(seqs[i][:n], torch.int32)
            self.expect[i] = n
        drafts = [[s[n]] + [(n + j) % 11 for j in range(GAMMA)] for s, n in zip(seqs, lens)]
        d, out = t(drafts), t([s[n + 1 : n + 1 + BLOCK] for s, n in zip(seqs, lens)])
        self._run(rows, t(lens), d, d, self.zero[:2], 1)
        ok = d.tolist() == [reference(s, n, x, self.min_match) for s, n, x in zip(seqs, lens, drafts)]
        self._run(rows, t(lens), out, out, t(commit, torch.int32), 2)
        ok &= self.expect[:2].tolist() == [n + c for n, c in zip(lens, commit)]
        ok &= all(self.hist[i, : n + c + 1].tolist() == seqs[i][: n + c + 1] for i, (n, c) in enumerate(zip(lens, commit)))
        ok &= self.bufs[-1][:3].tolist() == [2, 11, 0]
        self.expect.fill_(-1)
        self.bufs[-1].zero_()
        return bool(ok)

    def upload(self, reqs) -> None:
        """Once per request, at its first prefill chunk: its ids to ``hist`` (one pinned copy)."""
        for req in reqs:
            row, ids = req.kv.req_pool_idx, req.full_untruncated_fill_ids or req.origin_input_ids
            m = min(len(ids), self.width - BLOCK - 1)
            key = (req.rid, req.retraction_count, m)  # a retracted request is prefilled again from the start
            if row is None or m <= 0 or self.owner.get(row) == key:
                continue
            self.owner[row] = key
            # slicing copies: an exported scheduler array could not grow
            src = torch.frombuffer(ids[:m], dtype=torch.int64) if isinstance(ids, array) else torch.tensor(ids[:m])
            host = torch.empty(m, dtype=torch.int32, pin_memory=True)
            host.copy_(src)
            self.hist[row, :m].copy_(host, non_blocking=True)
            self.expect[row].fill_(m)

    def before_verify(self, rows, seq_lens, draft_tokens, on: bool) -> None:
        """Records the anchors; with ``on``, replaces ``draft_tokens[:, 1:]`` in place where a long match exists."""
        self.args = (rows.to(torch.int64), seq_lens.to(torch.int64))
        self._run(*self.args, draft_tokens, draft_tokens, self.zero[: len(rows)], int(on))

    def after_accept(self, out_tokens, commit_lens) -> None:
        self._run(*self.args, out_tokens, out_tokens, commit_lens.to(torch.int32), 2)


def create(req_to_token: torch.Tensor, rank: int, cpu_group=None) -> Optional[LookupDraft]:
    """This rank's drafter, or None; a failure on any rank of ``cpu_group`` disables all (same drafts everywhere)."""
    if not sw.MUSE_SPARK_LOOKUP_DRAFT:
        return None
    mib = req_to_token.numel() * 4 / 2**20
    lookup, ok = None, False
    if mib <= 1024 and sw.MUSE_SPARK_LOOKUP_MIN_MATCH >= 1:
        try:
            lookup = LookupDraft(req_to_token, rank)
            ok = lookup.self_test()
        except Exception:
            logger.exception("muse_spark lookup: rank %d setup raised", rank)
    if cpu_group is not None:
        flag = torch.tensor([int(ok)])
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=cpu_group)
        ok = bool(flag.item())
    logger.info(
        "muse_spark lookup: rank %d min_match=%d history %s int32 (%.1f MiB) %s",
        rank, sw.MUSE_SPARK_LOOKUP_MIN_MATCH, tuple(req_to_token.shape), mib,
        "self_test=ok on all ranks" if ok else "DISABLED: DFLASH drafts only",
    )  # fmt: skip
    return lookup if ok else None
