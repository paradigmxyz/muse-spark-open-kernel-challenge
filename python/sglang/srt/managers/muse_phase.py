"""Muse later-turn host phases (T2): stock per-request perf_counter stamps -> one warmup line (same clock across processes)."""
import torch

PH = []


def stamp(req) -> None:  # at prefill-finished; rank 0, first 64; read + cleared by the warmup via get_internal_state
    if len(PH) < 64 and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
        t = req.time_stats
        PH.append((req.rid, t.scheduler_recv_time, t.wait_queue_entry_time, t.forward_entry_time, t.prefill_finished_time,
                   len(req.origin_input_ids), req.cached_tokens))


def line(sent: dict, ph) -> str:  # sent: rid -> (t_send, t_out) taken by the warmup client; ms medians, later turns only
    rows = []
    for rid, rc, wq, fe, dn, n, c in ph:
        if rid in sent and c >= 0.9 * n and min(rc, wq, fe, dn) > 0:
            s, o = sent[rid]
            rows.append((rc - s, wq - rc, fe - wq, dn - fe, o - dn, o - s))
    if not rows:
        return "ph n/a"
    md = lambda v: sorted(v)[len(v) // 2] * 1e3  # noqa: E731
    return "ph n=%d send-recv %.1f recv-q %.1f q-admit %.1f admit-done %.1f done-out %.1f ttft %.1f" % (
        len(rows), *map(md, zip(*rows)))
