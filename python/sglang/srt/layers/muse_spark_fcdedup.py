# SPDX-License-Identifier: Apache-2.0
"""DFLASH context FC on each rank's LayerNorm-SP shard, then an all-gather of its output (Muse Spark).

cuBLAS picks kernels by shape, so before capture each rank compares its shard GEMM bit for bit with the full GEMM at
stock's row counts per SP graph width; only widths every rank passed are used.

Small batches (verify blocks, short extends) split the FC by output columns instead: each rank reads 1/8 of the
weight, then a multicast all-gather. This feeds only the draft's KV, so target outputs do not change.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import torch

from sglang.srt.layers.muse_spark_switches import (
    MUSE_SPARK_FC_DEDUP,
    MUSE_SPARK_FC_SPLIT_MAX_TOKENS,
)

logger = logging.getLogger(__name__)

_STRIDE = 64  # full-GEMM row counts sampled per width
_BUDGET_S = 30.0  # widths not checked by then keep stock's path
_MEM_CAP = 2 << 30  # check buffers, bytes, unless the widest SP width needs more


class _State:
    def __init__(self, fc: torch.nn.Linear):
        self.fc = fc
        self.widths = frozenset()  # widths whose shard GEMM matched on every rank


class _Split:
    def __init__(self, fc: torch.nn.Linear, norm: Any):
        self.fc, self.norm, self.on = fc, norm, None  # None until prepare_split


_STATE: Optional[_State] = None
_SPLIT: Optional[_Split] = None
_PREPARED = False


def bind(draft: Any) -> Optional[int]:
    """Adopt the draft's FC when its projection is exactly hidden_norm(fc(x)); returns the FC output width or None."""
    global _STATE, _SPLIT
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.models.dflash import DFlashDraftModel

    fc = getattr(draft, "fc", None)
    if (
        getattr(type(draft), "project_target_hidden", None)
        is not DFlashDraftModel.project_target_hidden
        or getattr(draft, "quantizable", True)
        or type(fc) is not torch.nn.Linear
        or fc.bias is not None
        or fc.in_features == fc.out_features
    ):
        return None
    if MUSE_SPARK_FC_SPLIT_MAX_TOKENS > 0:
        _SPLIT = _Split(fc, draft.hidden_norm)
    if not MUSE_SPARK_FC_DEDUP or not layernorm_sp.layernorm_sp_enabled():
        return None
    _STATE = _State(fc)
    return fc.out_features


def split(x: torch.Tensor) -> Optional[torch.Tensor]:
    """hidden_norm(fc(x)) from 1/8 of fc's output columns per rank and an all-gather; None: the caller's full FC."""
    from sglang.srt.layers import muse_spark_proj

    sp = _SPLIT
    if (
        sp is None
        or not sp.on
        or x.dim() != 2
        or not 0 < x.shape[0] <= MUSE_SPARK_FC_SPLIT_MAX_TOKENS
        or x.shape[1] != sp.fc.in_features
    ):
        return None
    # Same on every rank: shapes and the multicast push capacity decide.
    y = muse_spark_proj._sliced(
        x, sp.fc.weight, ((1, MUSE_SPARK_FC_SPLIT_MAX_TOKENS, "mc"),)
    )
    return None if y is None else sp.norm(y)


@torch.no_grad()
def prepare_split() -> None:
    """Before capture, every TP rank: its column slice of the FC against the full FC's columns; on if all ranks agree."""
    from sglang.srt.runtime_context import get_parallel

    sp = _SPLIT
    if sp is None or sp.on is not None:
        return
    tp, err, ok = get_parallel().tp_group, 0.0, 0
    w, rank = sp.fc.weight, tp.rank_in_group
    try:
        n, ok = w.shape[0] // tp.world_size, int(tp.world_size == 8)
        g = torch.Generator(device=w.device)
        g.manual_seed(1116)
        for t in (1, 8, 64, 256, MUSE_SPARK_FC_SPLIT_MAX_TOKENS):
            x = torch.randn(
                (t, w.shape[1]), generator=g, device=w.device, dtype=w.dtype
            )
            ref = sp.fc(x)[:, rank * n : (rank + 1) * n].float()
            part = torch.mm(x, w[rank * n : (rank + 1) * n].t()).float()
            r = ((part - ref).abs().max() / ref.abs().max()).item()
            err, ok = max(err, r), ok & (r <= 2**-7)  # NaN fails
    except Exception as e:  # the same decision on every rank below
        ok = 0
        logger.warning("Muse Spark FC split check: %r", e)
    x = ref = part = None
    torch.cuda.empty_cache()
    flag = torch.tensor([ok], dtype=torch.int32)
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=tp.cpu_group
    )
    sp.on = bool(flag.item())
    logger.info(
        "Muse Spark FC split rank %d: %s (slice vs full max rel err %.1e)",
        rank,
        f"on for 1..{MUSE_SPARK_FC_SPLIT_MAX_TOKENS} rows" if sp.on else "off",
        err,
    )


def split_state() -> str:
    """For the startup line: on<max rows>, or off:<unbound|check>."""
    sp = _SPLIT
    if sp is None:
        return "off:unbound"
    return f"on{MUSE_SPARK_FC_SPLIT_MAX_TOKENS}" if sp.on else "off:check"


def shard(x: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """fc(x) of this rank's SP taps if every rank checked num_tokens, else x (stock)."""
    st = _STATE
    if (
        st is None
        or num_tokens not in st.widths
        or x.dim() != 2
        or x.shape[1] != st.fc.in_features
        or x.dtype != st.fc.weight.dtype
        or not x.is_contiguous()
    ):
        return x
    return st.fc(x)


def sp_widths() -> list:
    """(W, previous capture width) for each prefill graph width that runs SP."""
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        get_prefill_num_tokens_to_capture,
    )
    from sglang.srt.runtime_context import get_exec

    bs = get_exec().graph.cuda_graph_config.prefill.bs
    out, prev = [], 0
    for w in get_prefill_num_tokens_to_capture(bs) if bs else ():
        if layernorm_sp.shards_sequence(w):
            out.append((w, prev))
        prev = w
    return out


def check_bytes(fc, w: int, tp: int) -> int:
    """Buffers check() holds at width w: every rank's rows, the full GEMM's output, a shard and its GEMM's output."""
    k, n, ms = fc.in_features, fc.out_features, -(-w // tp)
    return (ms * tp * k + w * n + ms * (k + n)) * fc.weight.element_size()


def check(fc, widths, tp: int, rank: int, device, budget: int, deadline: float):
    """Per width 1 if this rank's shard GEMM rows equal the full GEMM's at every sampled row count."""
    k = fc.in_features
    ok, runs = [0] * len(widths), 0
    todo = [i for i, (w, _) in enumerate(widths) if check_bytes(fc, w, tp) <= budget]
    if not todo:
        return ok, runs
    g = torch.Generator(device=device)
    g.manual_seed(1113)
    rows = -(-max(widths[i][0] for i in todo) // tp) * tp
    x = torch.randn((rows, k), generator=g, device=device, dtype=fc.weight.dtype)
    for i in reversed(todo):  # widest first: the deadline drops tail widths, not full chunks
        if time.monotonic() > deadline:
            break
        w, prev = widths[i]
        ms = -(-w // tp)
        lo = rank * ms
        part = None
        part = fc(x[lo : lo + ms].clone())  # serving's shard GEMM, own buffer
        good = True
        for m in sorted({*range(prev + 1, w, _STRIDE), w}):
            v = min(max(m - lo, 0), ms)  # shard rows below m; the rest are padding
            if v and good:
                ref = fc(x[:m])  # stock's GEMM at m rows
                good = torch.equal(
                    part[:v].view(torch.int16), ref[lo : lo + v].view(torch.int16)
                )
                ref = None  # free before the next full GEMM
                runs += 1
        ok[i] = int(good)
    return ok, runs


@torch.no_grad()
def prepare() -> None:
    """Before graph capture, on every TP rank: keep the widths all ranks passed."""
    global _PREPARED
    from sglang.srt.runtime_context import get_parallel

    if _PREPARED:
        return
    _PREPARED = True
    tp, st, t0, widths = get_parallel().tp_group, _STATE, time.monotonic(), []
    if not MUSE_SPARK_FC_DEDUP:
        why = "off (switch)"
    elif st is None:
        why = "off (no LayerNorm SP or no DFLASH draft projecting hidden_norm(fc(x)))"
    elif tp.world_size < 2:
        why = "off (TP 1)"
    else:
        try:
            widths = sp_widths()
            why = "off (no SP prefill graph widths)"
        except Exception as e:  # the same on every rank, before any collective
            why = f"off (widths: {type(e).__name__})"
    if widths:
        err = ""
        device = torch.device("cuda", torch.cuda.current_device())
        try:
            free = torch.cuda.mem_get_info(device)[0]
            # a long prefill chunk's widest SP width can need more than _MEM_CAP
            need = max(check_bytes(st.fc, w, tp.world_size) for w, _ in widths)
            ok, runs = check(
                st.fc,
                widths,
                tp.world_size,
                tp.rank_in_group,
                device,
                min(max(_MEM_CAP, need), free - (1 << 30)),
                t0 + _BUDGET_S,
            )
        except Exception as e:
            ok, runs, err = [0] * len(widths), 0, f"; {type(e).__name__}: {e}"[:80]
        torch.cuda.empty_cache()
        flags = torch.tensor(ok, dtype=torch.int32)
        torch.distributed.all_reduce(
            flags, op=torch.distributed.ReduceOp.MIN, group=tp.cpu_group
        )
        st.widths = frozenset(w for (w, _), f in zip(widths, flags.tolist()) if f)
        mine = f"this rank {sum(ok)}/{len(widths)}, {runs} full GEMMs, {time.monotonic() - t0:.1f} s{err}"
        on = sorted(st.widths)
        stock = [str(w) for w, _ in widths if w not in st.widths]
        if not on:
            why = f"off (no width matched on every rank; {mine})"
        else:
            why = f"on for {len(on)}/{len(widths)} SP widths {on[0]}..{on[-1]}"
            if stock:
                why += f", stock for {','.join(stock[:6])}{'...' if len(stock) > 6 else ''}"
            why += f" ({mine})"
    logger.info("Muse Spark FC dedup rank %d: %s", tp.rank_in_group, why)
