"""Tree-masked DFLASH target verify: rows 6-7 of a request may be a branch that
does not see chain rows e..5 (branch slot e, 0 = plain chain).

The prefix call attends every verify row over the old prefix only (non-causal over the p old
keys; sliding-window rows get window (w - 8, 7)) and returns FP32 split partials: the Muse FP8
prefix kernel (one split per non-empty key range) for e4m3 q and 2 x 64 KV, else FA3 forced to >= 2 splits. One
kernel per layer attends each row over its <= 8 remaining keys and merges them with those
partials in FP32 (muse_spark_verify_tree). Only the key partition (summation order) differs
from one causal FA3 call over the row's key set.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

from sglang.srt.layers.attention import fa3_verify_schedule
from sglang.srt.layers.attention.fa3_verify_schedule import FULL_WINDOW, VerifySchedule

ROWS = 8


class VerifyTree(NamedTuple):
    prefix_lens: torch.Tensor  # int32 [bs]
    table: torch.Tensor  # int32 [8 bs, 8] full-pool correction slots
    swa_table: Optional[torch.Tensor]
    schedules: dict  # keys: the tree windows this forward serves
    build: Optional[object] = None  # tree window -> its FA3 VerifySchedule, built at each FA3 call (captured with it)


def tree_window(window_size: tuple) -> tuple:
    """The prefix call's window for a layer's stock verify window."""
    return FULL_WINDOW if window_size[0] < 0 else (window_size[0] - ROWS, ROWS - 1)


class VerifyTreeBuffers:
    """Capture-stable tables and schedules of the tree verify, sized for max_bs."""

    def __init__(self, *, max_bs: int, windows: list, device):
        self.prefix_lens = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self.branch_slot = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self.loc = torch.zeros(max_bs * ROWS, dtype=torch.int64, device=device)
        self.table = torch.full((max_bs * ROWS, 8), -1, dtype=torch.int32, device=device)
        self.swa_table = torch.full_like(self.table, -1)
        self.schedule_bufs = fa3_verify_schedule.alloc_verify_schedule_bufs(
            windows=[tree_window(w) for w in windows], max_bs=max_bs, device=device
        )


def fill_verify_tree(
    *,
    bufs: VerifyTreeBuffers,
    bs: int,
    seq_lens: torch.Tensor,
    branch_slot: Optional[torch.Tensor],
    out_cache_loc: torch.Tensor,
    page_table: torch.Tensor,
    swa_page_table: Optional[torch.Tensor],
    swa_out_cache_loc: Optional[torch.Tensor],
    sliding_window: Optional[int],
    cu_seqlens_q: torch.Tensor,
    plans: Optional[dict],
    build_schedule,
    **fixed,
) -> VerifyTree:
    """Tables and split schedules of one verify forward (device-side, no sync)."""
    from sglang.kernels.ops.attention.muse_spark_verify_tree import build_tables

    prefix = bufs.prefix_lens[:bs]
    prefix.copy_(seq_lens[:bs])
    slot = bufs.branch_slot[:bs]
    if branch_slot is None:
        slot.zero_()
    else:
        n = min(bs, branch_slot.numel())
        slot[:n].copy_(branch_slot[:n])
        slot[n:].zero_()
    loc = bufs.loc[: bs * ROWS]
    n = min(loc.numel(), out_cache_loc.numel())
    loc[:n].copy_(out_cache_loc[:n])
    loc[n:].zero_()
    table = bufs.table[: bs * ROWS]
    swa_table = bufs.swa_table[: bs * ROWS] if swa_page_table is not None else None
    build_tables(
        seq_lens=prefix,
        branch_slot=slot,
        page_table=page_table[:bs],
        out_cache_loc=loc,
        table=table,
        window=sliding_window if sliding_window is not None else -1,
        swa_page_table=None if swa_page_table is None else swa_page_table[:bs],
        swa_out_cache_loc=(
            None if swa_page_table is None else swa_out_cache_loc[: bs * ROWS]
        ),
        swa_table=swa_table,
    )
    max_seqlen_k = page_table.shape[1]
    plans = {tree_window(w): plan for w, plan in (plans or {}).items()}
    schedules = dict.fromkeys(plans)

    def build(window):  # FA3's tree schedule, only for a layer the prefix kernel did not serve
        plan, buf = plans[window], bufs.schedule_bufs[window]
        splits = max(plan.num_splits, 2)
        schedule = build_schedule(
            batch_size=bs,
            max_seqlen_q=ROWS,
            max_seqlen_k=max_seqlen_k,
            cache_seqlens=prefix,
            cu_seqlens_q=cu_seqlens_q,
            causal=False,
            window_size=window,
            num_splits=splits,
            **fixed,
        )
        m = schedule.shape[0]
        buf[:m].copy_(schedule)
        # min 2: FA3 writes a one-split request straight to bf16 and leaves its partials stale.
        fa3_verify_schedule.write_splits(
            schedule=buf, cache_seqlens=prefix, plan=plan._replace(num_splits=splits), min_splits=2
        )
        return VerifySchedule(metadata=buf[:m], num_splits=splits)

    return VerifyTree(prefix_lens=prefix, table=table, swa_table=swa_table, schedules=schedules, build=build)


def tree_verify_attention(
    *,
    flash_attn_with_kvcache,
    tree: VerifyTree,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    page_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    window_size: tuple,
    softmax_scale: float,
    out: Optional[torch.Tensor],
    ver: int,
    descale: dict,
    k_scale: float,
    v_scale: float,
) -> Optional[torch.Tensor]:
    from sglang.kernels.ops.attention.muse_spark_verify_tree import correct

    window = tree_window(window_size)
    table = tree.table if window == FULL_WINDOW else tree.swa_table
    if window not in tree.schedules or table is None:
        return None  # a window the tree was not built for: the stock call serves the layer
    if (
        q.dtype == key_cache.dtype == torch.float8_e4m3fn
        and key_cache.shape[-2:] == (2, 64)
        and (window == FULL_WINDOW or window[0] > 0)  # the kernel reads window 0 as full attention
    ):
        from sglang.kernels.ops.attention.muse_spark_verify_tree import prefix_verify

        # Catches the JIT load and host-side shape / dtype checks, which run before any write to out: one path serves the layer.
        try:  # FA3 below serves the layer if the prefix kernel cannot
            return prefix_verify(q=q, k_cache=key_cache, v_cache=value_cache, page_table=page_table,
                                 prefix_lens=tree.prefix_lens, table=table, softmax_scale=softmax_scale, k_scale=k_scale,
                                 v_scale=v_scale, window=max(window[0], 0), out=torch.empty(q.shape, dtype=torch.bfloat16, device=q.device) if out is None else out)
        except Exception:  # noqa: BLE001
            pass
    schedule = tree.build(window)
    res = flash_attn_with_kvcache(
        q=q,
        k_cache=key_cache,
        v_cache=value_cache,
        page_table=page_table,
        cache_seqlens=tree.prefix_lens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=ROWS,
        softmax_scale=softmax_scale,
        causal=False,
        window_size=window,
        return_softmax_lse=True,
        num_splits=schedule.num_splits,
        scheduler_metadata=schedule.metadata,
        out=out,
        ver=ver,
        **descale,
    )
    o, out_partial, lse_partial = res[0], res[2], res[3]
    return correct(
        q=q,
        k_cache=key_cache,
        v_cache=value_cache,
        table=table,
        out_partial=out_partial,
        lse_partial=lse_partial,
        scheduler_metadata=schedule.metadata,
        sorted_batches=window == FULL_WINDOW,
        out=o,
        softmax_scale=softmax_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )
