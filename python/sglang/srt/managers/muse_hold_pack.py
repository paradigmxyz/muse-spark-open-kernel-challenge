import os

import time

import torch

_ON = os.environ.get("SGLANG_MUSE_HOLD_PACK", "1") != "0"
_K = 8  # pack cap only when no chunk size is configured
_first = {}
_SAID = [False]
MIXED = [False]
MIXR = [False]  # a V1 spec-mixed step's target forward is in flight: replay its bucket's stock graph
V1LIVE, BLK = [False], [1]  # V1 may mix at this running batch (gate ON, bs <= its cap); the draft block size
FS = [False]  # FAILSAFE latch
LOGIC = (AttributeError, TypeError, KeyError, IndexError, ValueError, ZeroDivisionError, AssertionError)


def trip(site, e):  # one shared latch: from this step on every hook is stock (rank-symmetric: logic errors only, replicated inputs)
    import logging

    if not FS[0] and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
        logging.getLogger(__name__).warning("Muse failsafe: %s %s -> stock for the rest of the run", site, type(e).__name__)
    FS[0] = True
    MIXED[0] = V1LIVE[0] = MIXR[0] = False
    try:
        from sglang.srt.speculative.dflash_mixed_spec import STATS
        STATS.disabled, STATS.replay, STATS.mix_bs, STATS.deadline = True, (0, -1), 0, None
    except ImportError:  # a build without V1
        pass


def step_flags(running_bs, mixed_chunk, v1on, blk, v1):  # scheduler, once per prefill pass: stock under the latch
    BLK[0], MIXR[0], MIXED[0], V1LIVE[0] = blk, False, bool(mixed_chunk) and not v1on, False
    if FS[0]:
        return
    try:
        MIXED[0] = bool(mixed_chunk) and (not v1on or v1.mixing_live(running_bs))
        V1LIVE[0] = bool(v1on and MIXED[0])
    except LOGIC as e:
        trip("flags", e)
        MIXED[0] = bool(mixed_chunk) and not v1on


def _bound(bs):  # deeper holds pay at larger batches; continuous in bs (no step at 17), capped at bs // 2
    return max(1 if bs >= 2 else 0, min(bs * bs // 64, bs // 2))


def hold(waiting, running_bs, group, tree_cache=None, chunk=None):
    if FS[0] or not _ON or not waiting or tree_cache is None or (MIXED[0] and not V1LIVE[0]):  # plain mixed chunk / latched
        return False
    h, err = torch.zeros(4, dtype=torch.int32), None  # [hold, mix, close, trip]: one rank-0 decision for all four
    try:
        later, oldest, seen, tot, big = True, 0, {}, 0, 0
        for r in waiting:
            c = _first.get(r.rid)
            if c is None:
                from sglang.srt.mem_cache.common import match_kv_cache
                match_kv_cache(r, tree_cache)
                c = [r.num_matched_prefix_tokens >= 0.9 * len(r.origin_input_ids), 0, len(r.origin_input_ids) - int(r.num_matched_prefix_tokens)]
            c[1] += 1
            seen[r.rid] = c
            oldest, tot, big = max(oldest, c[1]), tot + c[2], max(big, c[2])
            if not c[0]:
                later = False
                break
        _first.clear()
        _first.update(seen)
        try:
            from sglang.srt.speculative.dflash_mixed_spec import STATS
            dl = getattr(STATS, "deadline", None)
        except ImportError:  # a build without V1: no watchdog, the hold works as before
            dl = None
        h[2] = int(dl is not None and time.monotonic() > dl)  # the gate opened V1 and never closed or confirmed it: close (rank 0 decides)
        bok = bool(getattr(STATS, "burst", 0)) if dl is not None or V1LIVE[0] else False
        mix = V1LIVE[0] and not h[2] and ((not later and bok) or (later and len(waiting) == 1 and _v1_fits(waiting[0], running_bs)))
        h[1] = int(mix if V1LIVE[0] else MIXED[0])
        fits = tot + big <= chunk if chunk and chunk > 0 else len(waiting) < _K  # one more turn of the largest size still fits the chunk
        h[0] = int(not mix and later and fits and oldest <= _bound(running_bs))
        if chunk and not _SAID[0]:
            _SAID[0] = True
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                import logging
                logging.getLogger(__name__).info("Muse hold: pack while sum(rows) + max(rows) <= chunk %d (was <%d turns), depth min(bs*bs//64, bs//2) |end", chunk, _K)
    except Exception as e:  # noqa: BLE001 - rank 0's decision wins at the broadcast; its logic error latches every rank (h[3])
        h[0], h[1], h[2], h[3], err = 0, 0, 0, int(isinstance(e, LOGIC)), e
    if group is not None and torch.distributed.get_world_size(group) > 1:
        torch.distributed.broadcast(h, src=torch.distributed.get_global_rank(group, 0), group=group)
    if int(h[2].item()):  # watchdog fired on rank 0: every rank closes V1 on this same step
        from sglang.srt.speculative.dflash_mixed_spec import STATS
        STATS.disabled, STATS.replay, STATS.mix_bs, STATS.deadline = True, (0, -1), 0, None
    MIXED[0] = bool(h[1].item())
    if int(h[3].item()):
        trip("hold", err or ValueError("rank 0"))
        return False
    return bool(h[0].item())


def _v1_fits(r, running_bs) -> bool:  # this later turn + the riders replays (its bucket is one the gate replayed)
    from sglang.srt.speculative.dflash_mixed_spec import STATS, _in_range
    return _in_range(len(r.origin_input_ids) - int(r.num_matched_prefix_tokens) + running_bs * BLK[0], STATS.caps)
