import dataclasses
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from sglang.srt.managers.overlap_utils import resolve_forward_inputs
from sglang.srt.runtime_context import get_exec, get_parallel


def rider_rows(s, n: int) -> int:
    """The most verify rows n running requests join to a pass: each up to the flag's
    rows, all of them up to the decode graph's largest batch of verify units."""
    w, u = s.model_worker.speculative_num_draft_tokens, s.model_worker.block_size
    g = get_exec().graph.cuda_graph_config.decode
    return min(n * w, max(n, max(g.bs) if g.bs else g.max_bs or 32) * u)


def logprobs_ride(s, b, d) -> bool:
    if b.return_logprob and sum(b.extend_logprob_start_lens) < b.extend_num_tokens:
        return False
    return s.model_worker.row_logprobs or not (b.return_logprob or d.return_logprob)


@dataclass(slots=True)
class RidingPlan:
    prefill_batch: Any
    decode_batch: Any


@dataclass(slots=True)
class RidingDecodeResult:
    prefill_result: Any
    decode_batch: Any
    decode_result: Any


@dataclass
class RidingVerify:
    enabled: bool = False
    planned: RidingPlan | None = None
    inflight: list[RidingDecodeResult] = field(default_factory=list)

    def configure(self, s) -> None:
        self.planned = None
        self.inflight.clear()
        mr = s.tp_worker.model_runner
        self.enabled = bool(
            s.enable_overlap
            and s.chunked_prefill_size
            and s.spec_algorithm.is_dflash()
            and getattr(mr.model, "supports_riding_verify", lambda *_: False)(mr)
            and not (
                s.is_mixed_chunk
                or s.require_mlp_sync
                or s.enable_lora
                or s.enable_hisparse
                or s.enable_unified_memory
                or get_parallel().pp_size > 1
            )
        )

    def planned_decode(self, batch):
        p = self.planned
        return p.decode_batch if p is not None and p.prefill_batch is batch else None

    def plan(self, scheduler, prefill, decode):
        """Schedule eligible decode requests in the same pass as a short prefill."""
        self.planned = None
        if scheduler.followup_merge is not None:
            scheduler.followup_merge.only_small(prefill, scheduler._chunked.requests())
        if not (
            scheduler.followup_merge is not None
            and self.enabled
            and prefill.input_embeds is None
            and not (decode.is_empty() or decode.is_prefill_only)
            and not any(x.has_grammar for x in (prefill, decode))
            and logprobs_ride(scheduler, prefill, decode)
            and prefill.extend_num_tokens + rider_rows(scheduler, decode.batch_size())
            <= scheduler.chunked_prefill_size
        ):
            return
        if scheduler.update_running_batch(decode) is not None and not decode.is_empty():
            self.planned = RidingPlan(prefill, decode)

    @staticmethod
    def stage_lookup(s, batch) -> None:
        ev = s.future_map.publish_ready
        stage = getattr(s.model_worker, "stage_prompt_lookup", None)
        if (
            stage
            and ev is not None
            and batch.forward_mode.is_decode()
            and not ev.query()
        ):
            stage(batch, lambda: not ev.query())

    def add_queued_reqs(self, queued_reqs: set, result) -> None:
        for rec in self.inflight:
            if rec.prefill_result is result:
                queued_reqs.update(rec.decode_batch.reqs)

    def process_result(self, s, result) -> None:
        for idx, rec in enumerate(self.inflight):
            if rec.prefill_result is result:
                del self.inflight[idx]
                s.process_batch_result(rec.decode_batch, rec.decode_result)
                return

    def forward(self, s, batch, **kwargs):
        d = self.planned_decode(batch)
        self.planned = None
        if d is None:
            return s.model_worker.forward_batch_generation(batch, **kwargs)
        from sglang.srt.speculative import verify_corun

        out, fwd = [], s.model_worker.forward_batch_generation
        self.stage_lookup(s, d)
        s.future_map.resolve_seq_lens_cpu(d)
        resolve_forward_inputs(d, s.future_map)
        with s._forward_isolation(d, overlap=False):
            rec = s.batch_record_buf[s.batch_record_ct]
            rec += [d, [getattr(d, f.name) for f in dataclasses.fields(d)]]
            i, be = d.req_pool_indices, s.tp_worker.model_runner.attn_backend
            run = partial(
                verify_corun.ride,
                be,
                run_prefill=lambda: out.append(fwd(batch, **kwargs)),
            )
            r = fwd(d, on_publish=partial(s.future_map.publish, i), ride=run)
            rec.extend(r.extra_keep_alive_refs or ())
            r.copy_done = s.device_module.Event()
            s._relay_forward_payload(d, i, r)
            s._copy_result_to_cpu(r, d)
        d.input_ids, d.spec_info = None, r.next_draft_input
        d.spec_info.future_indices = i
        res = out[0]
        self.inflight.append(RidingDecodeResult(res, d.copy(), r))
        return res
