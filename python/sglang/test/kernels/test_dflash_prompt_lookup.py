"""DFLASH prompt lookup: off unless Muse Spark's hook (or the operator) turns it on; the
worker's hooks read base's own request, batch and pool objects; a row's history belongs
to one allocation of the row (its req_generation), across chunks, radix hits,
retraction and reuse; nothing at or past a row's known length is read; the matcher
equals a brute-force reference; and the proposal swaps only where it fires, on a batch
whose greedy output cannot depend on where verify blocks end.

The kernel class runs on a GPU, or on CPU tensors when TRITON_INTERPRET=1 is set."""

import os
import random
import types
import unittest
from array import array
from unittest import mock

import torch

from sglang.srt.arg_groups import muse_spark_hook as hook
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.sampling.penaltylib import (
    BatchedFrequencyPenalizer,
    BatchedPenalizerOrchestrator,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative import dflash_lookup as dl
from sglang.srt.speculative import dflash_worker_v2 as dw
from sglang.test.test_utils import CustomTestCase

W = 8
if torch.cuda.is_available():
    KERNEL_DEVICE = "cuda"
elif os.environ.get("TRITON_INTERPRET") == "1":
    KERNEL_DEVICE = "cpu"
else:
    KERNEL_DEVICE = None


def reference(seq, L, m=dl.MIN_MATCH, width=W):
    """Brute force on seq[:L]: the longest tried n (n <= L - 1) whose last n tokens
    occur ending at some e <= L - 2, the latest such e, and the proposal when n >= m and
    width - 1 tokens follow e below L. -> (n, e, fired, copy)."""
    for n in reversed(dl.MATCH_LENGTHS):
        if n > L - 1:
            continue
        suf = seq[L - n : L]
        for e in range(L - 2, n - 2, -1):
            if seq[e - n + 1 : e + 1] == suf:
                fired = n >= m and L - 1 - e >= width - 1
                return n, e, fired, (seq[e + 1 : e + width] if fired else None)
    return 0, -1, False, None


def toks(rng, n, vocab=50, base=0):
    return [base + rng.randrange(vocab) for _ in range(n)]


def sampling(n, greedy, **kw):
    return SamplingBatchInfo(
        temperatures=torch.ones(n, 1),
        top_ps=torch.ones(n),
        top_ks=torch.ones(n, dtype=torch.int32),
        min_ps=torch.zeros(n),
        is_all_greedy=greedy,
        is_any_greedy=greedy,
        need_top_p_sampling=False,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        vocab_size=100,
        device="cpu",
        **kw,
    )


class _Rows:
    """Base's request pool and a lookup table over it, on one device."""

    def __init__(self, device="cpu", size=4, max_len=512):
        self.device = device
        self.pool = ReqToTokenPool(
            size=size, max_context_len=max_len, device="cpu", enable_memory_saver=False
        )
        self.pl = dl.PromptLookup(
            pool_rows=int(self.pool.req_to_token.shape[0]),
            max_len=max_len,
            width=W,
            device=device,
            generation=self.pool.req_generation,
        )
        self.worker = object.__new__(dw.DFlashWorkerV2)
        self.worker._prompt_lookup = self.pl
        self.last = None

    def admit(self, ids, rid="r", prefix=0):
        """A real Req on a row the pool allocates, seeded through the worker's hook."""
        req = Req(rid, "", array("q", ids), SamplingParams())
        req.refresh_fill_ids()
        row = self.pool.alloc([req])[0]
        self.prefill(req, prefix, len(ids))
        return req, row

    def prefill(self, req, prefix, end):
        batch = ScheduleBatch(
            reqs=[req],
            prefix_lens=[prefix],
            extend_lens=[end - prefix],
            req_pool_indices=torch.tensor([req.kv.req_pool_idx]),
        )
        dw.DFlashWorkerV2._seed_prompt_lookup(self.worker, batch)

    def decode(self, reqs, seq_lens, anchors, info):
        """The worker's decode-side call on a real batch; returns (owners, draft) and
        keeps propose's outputs in self.last."""
        batch = ScheduleBatch(
            reqs=reqs,
            req_pool_indices=torch.tensor(
                [r.kv.req_pool_idx for r in reqs], device=self.device
            ),
            sampling_info=info,
        )
        draft = torch.full((len(reqs), W), 7, dtype=torch.int64, device=self.device)
        draft[:, 0] = torch.tensor(anchors, device=self.device)
        propose, outs = self.pl.propose, []
        with mock.patch.object(
            self.pl, "propose", side_effect=lambda **kw: outs.append(propose(**kw))
        ):
            owners = dw.DFlashWorkerV2._propose_prompt_lookup(
                self.worker, batch, torch.tensor(seq_lens, device=self.device), draft
            )
        self.last = outs[0]
        return owners, draft

    def append(self, req, owners, seq_len, out, commit):
        self.pl.append(
            rows=torch.tensor([req.kv.req_pool_idx], device=self.device),
            owners=owners,
            seq_lens=torch.tensor([seq_len], device=self.device),
            out_tokens=torch.tensor([out], device=self.device),
            commit_lens=torch.tensor([commit], device=self.device),
        )

    def row(self, row, n):
        return self.pl.hist[row, :n].tolist()


class TestTableCap(CustomTestCase):
    """The worker builds the table below MAX_TABLE_BYTES; above it, it builds none, logs
    one line, and the decode step runs as stock DFlash."""

    def _init(self, rows, max_len):
        worker = object.__new__(dw.DFlashWorkerV2)
        worker._prompt_lookup, worker.block_size, worker.device = None, W, "cpu"
        pool = types.SimpleNamespace(
            req_to_token=torch.empty((rows, max_len), dtype=torch.int32, device="meta"),
            req_generation=torch.zeros(rows, dtype=torch.int64),
        )
        rank0 = types.SimpleNamespace(tp_rank=0)
        state = torch.get_rng_state()
        with (
            mock.patch.object(dw, "get_parallel", return_value=rank0),
            self.assertLogs(dw.logger, level="INFO") as logs,
        ):
            dw.DFlashWorkerV2._init_prompt_lookup(worker, pool)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        return worker._prompt_lookup, logs.records

    def test_on_with_a_small_table(self):
        pl, records = self._init(8, 131072)
        self.assertEqual(tuple(pl.hist.shape), (8, 131072 + 2 * W + 1))
        self.assertEqual([r.levelname for r in records], ["INFO"])

    def test_on_at_the_largest_row_count_under_the_cap(self):
        rows = dl.MAX_TABLE_BYTES // dl.table_bytes(1, 131072, W)
        built = types.SimpleNamespace(cols=131072 + 2 * W + 1)
        with mock.patch.object(dl, "PromptLookup", return_value=built) as make:
            pl, records = self._init(rows, 131072)
        self.assertIs(pl, built)
        self.assertEqual(make.call_args.kwargs["pool_rows"], rows)
        self.assertEqual([r.levelname for r in records], ["INFO"])

    def test_off_above_the_cap_with_one_line_and_no_table(self):
        rows = dl.MAX_TABLE_BYTES // dl.table_bytes(1, 131072, W) + 1
        with mock.patch.object(dl, "PromptLookup", side_effect=AssertionError):
            pl, records = self._init(rows, 131072)
        self.assertIsNone(pl)
        self.assertEqual([r.levelname for r in records], ["WARNING"])

    def test_table_bytes_is_what_the_table_allocates(self):
        pool = ReqToTokenPool(
            size=4, max_context_len=300, device="cpu", enable_memory_saver=False
        )
        rows = int(pool.req_to_token.shape[0])
        pl = dl.PromptLookup(
            pool_rows=rows,
            max_len=300,
            width=W,
            device="cpu",
            generation=pool.req_generation,
        )
        held = [v for v in vars(pl).values() if isinstance(v, torch.Tensor)]
        device = sum(t.nbytes for t in held if t is not pl.generation)
        self.assertEqual(device, dl.table_bytes(rows, 300, W))


class TestSwitchRow(CustomTestCase):
    def test_the_switch_is_a_muse_spark_default(self):
        self.assertIn(
            "SGLANG_OPT_DFLASH_PROMPT_LOOKUP",
            [f.name for f, _ in hook.MUSE_SPARK_ENV_DEFAULTS],
        )


class TestSwapGate(CustomTestCase):
    """The swap needs a greedy batch with no grammar, penalty, logit bias or custom
    logit processor, read from base's SamplingBatchInfo."""

    def _may(self, info, **kw):
        return dw._lookup_may_swap(ScheduleBatch(reqs=[], sampling_info=info, **kw))

    def test_greedy_alone_swaps(self):
        self.assertTrue(self._may(sampling(1, True)))

    def test_sampled_grammar_bias_processor_do_not(self):
        self.assertFalse(self._may(sampling(1, False)))
        self.assertFalse(self._may(sampling(1, True), has_grammar=True))
        bias = sampling(1, True, logit_bias=torch.zeros(1, 100))
        self.assertFalse(self._may(bias))
        custom = sampling(1, True, has_custom_logit_processor=True)
        self.assertFalse(self._may(custom))

    def _penalty_batch(self, penalty):
        req = Req(
            "p", "", array("q", [1, 2, 3]), SamplingParams(frequency_penalty=penalty)
        )
        batch = ScheduleBatch(reqs=[req], sampling_info=sampling(1, True), device="cpu")
        batch.sampling_info.penalizer_orchestrator = BatchedPenalizerOrchestrator(
            vocab_size=100, batch=batch, penalizers={BatchedFrequencyPenalizer}
        )
        return batch

    def test_a_penalty_the_worker_sees_does_not(self):
        """The worker gets the scheduler's sampling info through copy_for_forward(),
        which folds the penalties into acc_* and drops the orchestrator."""
        for penalty, want in ((0.5, False), (0.0, True)):
            forward = self._penalty_batch(penalty).sampling_info.copy_for_forward()
            self.assertIsNone(forward.penalizer_orchestrator)
            self.assertEqual(self._may(forward), want)

    def test_a_required_penalty_does_not(self):
        for penalty, want in ((0.5, False), (0.0, True)):
            req = Req(
                "p",
                "",
                array("q", [1, 2, 3]),
                SamplingParams(frequency_penalty=penalty),
            )
            batch = ScheduleBatch(
                reqs=[req], sampling_info=sampling(1, True), device="cpu"
            )
            batch.sampling_info.penalizer_orchestrator = BatchedPenalizerOrchestrator(
                vocab_size=100, batch=batch, penalizers={BatchedFrequencyPenalizer}
            )
            self.assertEqual(dw._lookup_may_swap(batch), want)


class TestHooksWithBaseObjects(CustomTestCase):
    """The worker's hooks on real Req, ReqToTokenPool, ScheduleBatch and
    SamplingBatchInfo objects. CPU tensors; no kernel runs (a sampled batch)."""

    def test_prefill_seeds_each_row_under_its_generation(self):
        rows = _Rows()
        rng = random.Random(1)
        a_ids, b_ids = toks(rng, 300), toks(rng, 40)
        a, row_a = rows.admit(a_ids, "a")
        b, row_b = rows.admit(b_ids, "b")
        self.assertEqual(rows.row(row_a, 300), a_ids)
        self.assertEqual(rows.row(row_b, 40), b_ids)
        gens = rows.pool.req_generation
        self.assertEqual(int(rows.pl.owner[row_a]), int(gens[row_a]))

    def test_decode_call_reads_generations_and_writes_anchors(self):
        rows = _Rows()
        a, row_a = rows.admit(list(range(40)), "a")
        b, row_b = rows.admit(list(range(100, 120)), "b")
        owners, draft = rows.decode([a, b], [40, 20], [40, 120], sampling(2, False))
        gens = rows.pool.req_generation[[row_a, row_b]].tolist()
        self.assertEqual(owners.tolist(), gens)
        self.assertIsNone(rows.last)
        self.assertEqual(
            (int(rows.pl.hist[row_a, 40]), int(rows.pl.hist[row_b, 20])), (40, 120)
        )
        self.assertTrue(draft[:, 1:].eq(7).all())

    def test_chunked_prefill_copies_only_the_next_chunk(self):
        rows = _Rows()
        fill = toks(random.Random(2), 400)
        req = Req("c", "", array("q", fill), SamplingParams())
        req.refresh_fill_ids()
        row = rows.pool.alloc([req])[0]
        rows.prefill(req, 0, 150)
        rows.pl.hist[row, :150] = -5
        rows.prefill(req, 150, 400)
        self.assertTrue(rows.pl.hist[row, :150].eq(-5).all())
        self.assertEqual(rows.row(row, 400)[150:], fill[150:])
        self.assertEqual(int(rows.pl.written[row]), 400)

    def test_same_rid_same_row_shorter_after_longer(self):
        rows = _Rows(size=2)
        rng = random.Random(3)
        _, row_a = rows.admit(toks(rng, 300), "x")
        rows.pool.free_rows([row_a])
        b_ids = toks(rng, 90, base=100)
        _, row_b = rows.admit(b_ids, "x")
        self.assertEqual(row_b, row_a)
        self.assertEqual(rows.row(row_b, 90), b_ids)
        self.assertEqual(int(rows.pl.written[row_b]), 90)

    def test_equal_prefix_under_a_new_allocation_is_copied_whole(self):
        """Same rid, same row, prefix_len equal to what the row's previous request
        seeded, other tokens: the new request's own tokens, all of them."""
        rows = _Rows(size=2)
        rng = random.Random(4)
        _, row_a = rows.admit(toks(rng, 90), "x")
        rows.pool.free_rows([row_a])
        c_ids = toks(rng, 140, base=200)
        _, row_c = rows.admit(c_ids, "x", prefix=90)
        self.assertEqual(row_c, row_a)
        self.assertEqual(rows.row(row_c, 140), c_ids)

    def test_retracted_request_leaves_its_old_row(self):
        """Re-admitted on another row; the old row, reallocated to a request that has
        not seeded yet, takes no write from either."""
        rows = _Rows()
        base_ids = toks(random.Random(5), 100)
        req, old = rows.admit(base_ids, "r")
        rows.pool.free_rows([old])
        holder = Req("h", "", array("q", [1]), SamplingParams())
        holder.refresh_fill_ids()
        self.assertEqual(rows.pool.alloc([holder])[0], old)
        before = rows.pl.hist[old].clone()
        owners, _ = rows.decode([holder], [100], [9], sampling(1, False))
        rows.append(holder, owners, 100, [9] * W, 8)
        changed = (rows.pl.hist[old] != before).nonzero().flatten().tolist()
        self.assertTrue(set(changed) <= {rows.pl.spare})
        self.assertEqual(int(rows.pl.written[old]), 100)

    def test_append_writes_only_commit_len(self):
        rows = _Rows()
        a, row = rows.admit(list(range(30)) * 3, "a")
        owners, _ = rows.decode([a], [90], [0], sampling(1, False))
        before = rows.pl.hist.clone()
        rows.append(a, owners, 90, [1, 2, 3, 4, 5, 6, 7, 8], 3)
        self.assertEqual(rows.pl.hist[row, 91:94].tolist(), [1, 2, 3])
        changed = {tuple(x) for x in (rows.pl.hist != before).nonzero().tolist()}
        allowed = {(row, c) for c in range(91, 94)} | {(row, rows.pl.spare)}
        self.assertTrue(changed <= allowed)
        self.assertEqual(int(rows.pl.written[row]), 94)


@unittest.skipUnless(KERNEL_DEVICE, "needs a GPU, or TRITON_INTERPRET=1 on CPU")
class TestMatcher(CustomTestCase):
    """The Triton kernels through the worker's decode-side call on a greedy batch."""

    def _greedy(self, rows, reqs, seq_lens, anchors):
        info = sampling(len(reqs), True)
        return rows.decode(reqs, seq_lens, anchors, info)

    def test_matcher_equals_the_reference(self):
        rng = random.Random(11)
        for _ in range(20):
            motif = toks(rng, rng.randrange(5, 40), vocab=20)
            seq = []
            while len(seq) < 600:
                if rng.random() < 0.5:
                    seq += motif
                else:
                    seq += toks(rng, rng.randrange(1, 30), vocab=20)
            rows = _Rows(KERNEL_DEVICE, size=2, max_len=1024)
            req, row = rows.admit(seq, "s")
            for L in sorted(rng.sample(range(2, len(seq) - 1), 6)):
                _, draft = self._greedy(rows, [req], [L - 1], [seq[L - 1]])
                fired, n, src = (int(x[0]) for x in rows.last)
                nr, er, fr, copy = reference(seq, L)
                self.assertEqual((n, src, bool(fired)), (nr, er, fr), f"L {L}")
                self.assertEqual(draft[0, 1:].tolist(), copy if fr else [7] * 7)

    def test_a_longer_earlier_request_is_never_read(self):
        """A 2,000-token request, then a short one on the same row. The short one's
        answer is the same with the earlier tokens past its length, with them zeroed,
        and with a copy of its own last 64 tokens planted there, and it is the
        reference's on its own tokens."""
        rng = random.Random(7)
        a_ids = toks(rng, 2000)
        b_seq = toks(rng, 90) + toks(rng, 30, vocab=5) * 3
        L = len(b_seq)
        results = []
        for tail in ("earlier tokens", "zeroed", "planted"):
            rows = _Rows(KERNEL_DEVICE, size=1, max_len=4096)
            _, row = rows.admit(a_ids, "a")
            rows.pool.free_rows([row])
            req, row_b = rows.admit(b_seq[:-1], "b")
            self.assertEqual(row_b, row)
            if tail == "zeroed":
                rows.pl.hist[row, L:] = 0
            elif tail == "planted":
                plant = torch.tensor(b_seq[-64:] + [999] * 8, device=KERNEL_DEVICE)
                for off in range(L, 1500, len(plant)):
                    rows.pl.hist[row, off : off + len(plant)] = plant
            _, draft = self._greedy(rows, [req], [L - 1], [b_seq[-1]])
            fired, n, src = (int(x[0]) for x in rows.last)
            results.append((fired, n, src, draft[0].tolist()))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1], results[2])
        nr, er, fr, _ = reference(b_seq, L)
        self.assertEqual(results[1][:3], (int(fr), nr, er))

    def test_a_stale_row_is_not_read(self):
        """A row whose previous allocation wrote past this step's seq_len, with an 8+
        match in it, reallocated to a request that has not seeded: no proposal."""
        rows = _Rows(KERNEL_DEVICE, size=1)
        seq = list(range(20)) * 10
        _, row = rows.admit(seq, "old")
        rows.pool.free_rows([row])
        holder = Req("new", "", array("q", seq[:120]), SamplingParams())
        holder.refresh_fill_ids()
        self.assertEqual(rows.pool.alloc([holder])[0], row)
        self.assertGreater(int(rows.pl.written[row]), 121)
        _, draft = self._greedy(rows, [holder], [120], [seq[120]])
        self.assertEqual(int(rows.last[0][0]), 0)
        self.assertTrue(draft[0, 1:].eq(7).all())

    def test_a_copy_may_end_at_the_last_known_token_and_no_later(self):
        """A tail of period 7: the latest earlier copy ends 7 before the last known
        token, so its 7 followers end exactly at L - 1 and it fires. Period 6: 6
        followers only (the 7th would be the unknown token at L), no proposal."""
        for period, fires in ((7, True), (6, False)):
            seq = list(range(500, 520)) + list(range(100, 100 + period)) * 3
            L = len(seq)
            nr, er, fr, copy = reference(seq, L)
            self.assertEqual((nr >= 8, L - 1 - er, fr), (True, period, fires))
            rows = _Rows(KERNEL_DEVICE, size=1)
            req, _ = rows.admit(seq[:-1], "g")
            _, draft = self._greedy(rows, [req], [L - 1], [seq[-1]])
            fired, n, src = (int(x[0]) for x in rows.last)
            self.assertEqual((bool(fired), n, src), (fires, nr, er))
            self.assertEqual(draft[0, 1:].tolist(), copy if fires else [7] * 7)
            if fires:
                self.assertEqual(copy[-1], seq[L - 1])

    def test_a_match_does_not_run_past_the_row_start(self):
        """A copy of the row's own first h tokens ends the row (h the longest tried
        length under MIN_MATCH), and the row before it in the table ends with the
        tokens that precede that copy, so a run read past the row start would grow to
        MIN_MATCH and fire."""
        rows = _Rows(KERNEL_DEVICE, size=2)
        h = max(n for n in dl.MATCH_LENGTHS if n < dl.MIN_MATCH)
        pre = list(range(7001, 7001 + dl.MIN_MATCH - h))
        head = list(range(100, 100 + h))
        seq = head + list(range(200, 230)) + pre + head
        L = len(seq)
        self.assertEqual(reference(seq, L)[:3], (h, h - 1, False))
        req, row = rows.admit(seq[:-1], "r")
        rows.pl.hist[row - 1, -len(pre) :] = torch.tensor(pre, device=KERNEL_DEVICE)
        _, draft = self._greedy(rows, [req], [L - 1], [seq[-1]])
        fired, n, src = (int(x[0]) for x in rows.last)
        self.assertEqual((bool(fired), n, src), (False, h, h - 1))
        self.assertTrue(draft[0, 1:].eq(7).all())

    def test_swap_only_where_it_fires_and_only_on_greedy(self):
        rows = _Rows(KERNEL_DEVICE)
        seq = list(range(30)) * 4
        x, _ = rows.admit(seq[:100], "x")
        y, _ = rows.admit(list(range(500, 520)), "y")
        _, draft = self._greedy(rows, [x, y], [100, 20], [seq[100], 520])
        self.assertEqual(rows.last[0].tolist(), [1, 0])
        self.assertEqual(draft[0, 1:].tolist(), seq[101:108])
        self.assertTrue(draft[1, 1:].eq(7).all())
        _, kept = rows.decode([x], [100], [seq[100]], sampling(1, False))
        self.assertTrue(kept[:, 1:].eq(7).all())
        self.assertIsNone(rows.last)

    def test_the_random_stream_does_not_move(self):
        rows = _Rows(KERNEL_DEVICE)
        seq = list(range(25)) * 6
        req, _ = rows.admit(seq[:140], "n")
        cuda = KERNEL_DEVICE == "cuda"
        state = torch.cuda.get_rng_state() if cuda else torch.get_rng_state()
        owners, draft = self._greedy(rows, [req], [140], [seq[140]])
        rows.append(req, owners, 140, draft[0].tolist(), 4)
        if cuda:
            torch.cuda.synchronize()
        after = torch.cuda.get_rng_state() if cuda else torch.get_rng_state()
        self.assertTrue(torch.equal(state, after))


if __name__ == "__main__":
    unittest.main()
