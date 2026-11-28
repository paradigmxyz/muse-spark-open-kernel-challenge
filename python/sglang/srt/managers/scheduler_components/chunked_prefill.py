from dataclasses import dataclass, field

from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.runtime_context import get_disagg, get_parallel, get_schedule


class ChunkedPrefillAdder(PrefillAdder):
    chunk_cap = chunk_slots = chunk_caps = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.new_chunked_reqs = []

    def add_chunked_req(self, req):
        prev = self.chunked_req_limit
        if self.chunk_cap is not None:
            cap = (self.chunk_caps or {}).get(req.rid, self.chunk_cap)
            self.chunked_req_limit = cap if prev is None else min(prev, cap)
        try:
            return super().add_chunked_req(req)
        finally:
            self.chunked_req_limit = prev

    def _check_prefill_budget(self, req, **kwargs):
        can_admit, limit = super()._check_prefill_budget(req, **kwargs)
        if can_admit and self.chunk_cap is not None and limit is not None:
            limit = min(limit, (self.chunk_caps or {}).get(req.rid, self.chunk_cap))
        return can_admit, limit

    def _select_prefill_admission(self, req, *, has_chunked_req=False, **kwargs):
        if self.chunk_slots is not None:
            has_chunked_req = False
        adm = super()._select_prefill_admission(
            req, has_chunked_req=has_chunked_req, **kwargs
        )
        if (
            self.chunk_slots is not None
            and self.chunk_slots <= 0
            and not isinstance(adm, AddReqResult)
            and adm.is_chunked
        ):
            return AddReqResult.OTHER
        return adm

    def _commit_prefill_admission(self, req, admission, mamba_gap_reserve):
        super()._commit_prefill_admission(req, admission, mamba_gap_reserve)
        if admission.is_chunked:
            self.new_chunked_reqs.append(req)
            if self.chunk_slots is not None:
                self.chunk_slots -= 1


def chunked_reqs(s):
    if (c := getattr(s, "_chunked", None)) is not None:
        return c.active
    return () if s.chunked_req is None else (s.chunked_req,)


@dataclass
class ChunkedPrefillCoordinator:
    active: list = field(default_factory=list)
    aborts: list = field(default_factory=list)
    chunks_per_pass: int = 1
    chunk_cap: int | None = None
    chunk_hard_cap: int | None = None
    chunk_floor: int | None = None

    def requests(self):
        return list(self.active)

    def replace(self, reqs):
        self.active[:] = reqs

    def rotate_front(self):
        if len(self.active) > 1:
            self.active[0], self.active[1] = self.active[1], self.active[0]

    def mark_abort(self, req):
        if req not in self.aborts:
            self.aborts.append(req)

    def abort_matching(self, recv_req):
        for req in list(self.active):
            if recv_req.abort_all or req.rid.startswith(recv_req.rid):
                self.mark_abort(req)

    def abort_failed(self, failed):
        for req in self.active[1:]:
            if req in failed:
                self.mark_abort(req)

    def drain_aborts(self, s):
        for req in list(self.aborts):
            if req in self.active:
                self.active.remove(req)
                self.active.insert(0, req)
            s.process_pending_chunked_abort()

    def configure(self, s):
        self.active.clear()
        self.aborts.clear()
        self.chunks_per_pass = get_schedule().prefill_chunks_per_pass or 1
        self.chunk_cap = self.chunk_hard_cap = self.chunk_floor = None
        size = s.chunked_prefill_size
        if (
            size is not None
            and self.chunks_per_pass > 1
            and get_parallel().pp_size == 1
            and get_disagg().disaggregation_mode == "null"
            and s.kv_shard_widening == 1
            and getattr(s, "is_hybrid_swa", False)
            and not getattr(s.tree_cache, "disable", True)
            and s.max_prefill_tokens >= size * self.chunks_per_pass
        ):
            # Keep the per-request share here. The scheduler budgets for the whole pass.
            self.chunk_cap = size
            pass_size = size * self.chunks_per_pass
            self.chunk_hard_cap = min(
                pass_size, get_schedule().prefill_request_chunk_size or size
            )
            return pass_size, s.max_prefill_tokens
        return None

    def begin_step(self, s, last_batch):
        fm = s.followup_merge
        if (
            self.active
            and last_batch is not None
            and last_batch.forward_mode.is_extend()
            and getattr(s, "result_queue", None)
            and (
                (
                    len(self.active) == 1
                    and not s.waiting_queue
                    and self.active[0].prefix_len < (self.chunk_cap or 0)
                )
                or (fm is not None and fm.wait_for_chunk(s.waiting_queue))
            )
        ):
            s.ingest_requests(stop_at_pause=True)
        if fm is not None:
            fm.begin_pass(s.waiting_queue)

    def pass_chunk_caps(self, s, budget):
        share, hard = self.chunk_cap, self.chunk_hard_cap
        needs = [
            (r, len(r.full_untruncated_fill_ids) - r.prefix_len) for r in self.active
        ]
        for r in s.waiting_queue:
            if len(needs) >= 2:
                break
            if 4 * (work := s.policy._shortest_prefill_work(r)) > share:
                needs.append((r, work))
        caps = {}
        for i, (r, _) in enumerate(needs[:2]):
            other = needs[1 - i][1] if len(needs) > 1 else 0
            lp, n_in = r.logprob_start_len, len(r.origin_input_ids)
            one = 0 <= lp < n_in or not getattr(s.model_worker, "row_logprobs", 1)
            top = share if r.return_logprob and one else hard
            caps[r.rid] = min(top, max(share, budget - min(share, other)))
        return caps

    def prepare_pass(self, s, adder, running_batch, pass_budget):
        chunk_floor, self.chunk_floor = self.chunk_floor, None
        adder.chunk_cap = cap = self.chunk_cap
        for req in self.active:
            req.init_next_round_input()
        caps = None
        if cap is not None and (self.chunk_hard_cap or 0) > cap:
            adder.chunk_caps = caps = self.pass_chunk_caps(s, pass_budget)
        if self.active:
            lim, more, rt = 0, self.active[1:], adder.rem_chunk_tokens or 0
            if cap is not None and more:

                def rem(r):
                    return len(r.full_untruncated_fill_ids) - r.prefix_len

                if rem(self.active[0]) < cap <= rem(more[0]):
                    self.rotate_front()
                    more = self.active[1:]
                if (
                    s.waiting_queue
                    and s.get_num_allocatable_reqs(
                        len(running_batch.reqs) + 2, running_batch=running_batch
                    )
                    > 0
                    and rem(r1 := more[0])
                    < cap
                    <= rem(self.active[0])
                    < s.policy._shortest_prefill_work(s.waiting_queue[0])
                ):
                    ps = s.page_size
                    lim = max(0, (rt - rem(r1) - cap) // ps * ps)
            head = self.active[0]
            adder.chunked_req_limit = (
                lim
                or chunk_floor
                or s.policy.shortest_prefill_chunk_limit(
                    head,
                    s.waiting_queue,
                    min(rt, (caps.get(head.rid, cap) if caps else cap) or rt),
                    s.page_size,
                )
            )
            first = adder.add_chunked_req(head)
            adder.chunked_req_limit = chunk_floor
            rest = (adder.add_chunked_req(q) for q in more)
            self.replace([r for r in (first, *rest) if r is not None])
        if chunk_floor:
            adder.chunk_slots = 0
        elif cap is not None:
            adder.chunk_slots = self.chunks_per_pass - len(self.active)

    def align_shards(self, adder, tp=0):
        if self.chunk_cap is None:
            return
        tp = tp or get_parallel().tp_size
        odd = sum(r.extend_len for r in adder.can_run_list) % tp
        for r in adder.can_run_list if odd else ():
            if (
                r.extend_end < len(r.full_untruncated_fill_ids)
                and r.extend_len > 8 * tp
            ):
                r.extend_end -= odd
                adder.log_input_tokens -= odd
                return

    def commit_pass(self, adder, can_run_set, tp=0):
        self.align_shards(adder, tp)
        if self.chunk_cap is not None:
            chunked = self.requests() + adder.new_chunked_reqs
            assert len(chunked) <= self.chunks_per_pass
            self.replace(chunked)
        elif adder.new_chunked_req is not None:
            assert not self.active
            self.replace([adder.new_chunked_req])
        for req in self.active:
            if self.chunk_cap is None or req in can_run_set:
                req.inflight_middle_chunks += 1

    def stash_extra(self, reqs_to_exclude, stash_fn):
        for req in self.active[1:]:
            reqs_to_exclude.add(req)
            if req.extend_end > req.prefix_len:
                stash_fn(req)

    def extend_retract(self, retract_reqs):
        for req in self.active[1:]:
            if req not in retract_reqs:
                retract_reqs.append(req)
        del self.active[1:]
