"""Token-sharded replicated expert projections for Muse prefill (OKC component).

``pre_expert_proj`` (8192 -> 4096) and ``post_expert_proj`` (4096 -> 8192) are
replicated nn.Linear weights: every TP rank runs the identical full-token GEMM.
For large token counts (EXTEND / prefill) this module shards the *tokens*:

  pre  : x is already replicated -> rank r runs the GEMM on its token slice ->
         all-gather the 4096-wide result (== stock expert_input).
  post : experts output is a per-rank partial sum -> reduce-scatter (instead of
         all-reduce) -> rank r runs the GEMM on its reduced token slice ->
         all-gather the 8192-wide result (== stock post-proj output).

Math is the same per row; only the GEMM tile shape (M) and the bf16
reduction order of the collective can differ, i.e. within bf16 rounding.
Token counts that are not a multiple of the TP size are zero-padded to the
next multiple (padded rows are dropped after the gather).

This file has no top-level sglang imports so the index math is unit-testable
on CPU.  Everything GPU/distributed is imported lazily.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# Below this many tokens the extra collectives cost more than the GEMM saved
# (decode / verify / short extend stay on the stock path).
MIN_TOKENS = 2048

# Self-test tolerances: same order as stock kernel-to-kernel bf16 variance.
SELFTEST_REL_RMS = 1e-2
SELFTEST_MAX_ABS_FRAC = 5e-2

# Sharded collectives inside CUDA-graph capture are allowed only if the
# capture self-test passed; otherwise capture sees the stock path.
_CAPTURE_OK = False

_ENABLED = False
_STATUS = "disabled"
_REASON = "not_initialized"


def is_enabled() -> bool:
    return _ENABLED


# ---------------------------------------------------------------------------
# Pure index math
# ---------------------------------------------------------------------------
def shard_geometry(num_tokens: int, world: int) -> Tuple[int, int]:
    """Return (rows_per_rank, padded_tokens)."""
    if num_tokens < 0 or world < 1:
        raise ValueError("bad shard geometry arguments")
    rows = -(-num_tokens // world)
    return rows, rows * world


def local_slice(num_tokens: int, world: int, rank: int) -> Tuple[int, int]:
    """[start, end) of the *real* (unpadded) tokens rank owns; may be empty."""
    rows, _ = shard_geometry(num_tokens, world)
    start = min(rank * rows, num_tokens)
    end = min((rank + 1) * rows, num_tokens)
    return start, end


def eligible(
    num_tokens: int,
    world: int,
    dtype: torch.dtype,
    weight: torch.Tensor,
    in_features: int,
) -> bool:
    """Static, rank-independent eligibility (all ranks see identical inputs)."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        if not _CAPTURE_OK:
            return False
    return (
        _ENABLED
        and world > 1
        and num_tokens >= MIN_TOKENS
        and dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and weight.shape[1] == in_features
        and weight.is_contiguous()
    )


# ---------------------------------------------------------------------------
# Sharded forward paths.  ``group`` needs: world_size, rank_in_group,
# reduce_scatter_tensor(output, input), all_gather_into_tensor(output, input).
# ``gemm(x, w)`` returns x @ w.T.
# ---------------------------------------------------------------------------
def _default_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    return bf16_gemm_dispatch(x, w, None)


def _pad_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    """Return x with zero rows appended up to ``rows`` (x itself if equal)."""
    if x.shape[0] == rows:
        return x.contiguous()
    out = x.new_zeros((rows,) + tuple(x.shape[1:]))
    out[: x.shape[0]].copy_(x)
    return out


def pre_proj(
    x: torch.Tensor,
    weight: torch.Tensor,
    group,
    gemm: Optional[Callable] = None,
    lockstep: bool = False,
) -> torch.Tensor:
    """Sharded ``x @ weight.T`` for replicated ``x`` [M, K]; returns [M, N].

    ``lockstep`` (startup self-test only): a local failure before the collective is
    deferred, zeros are contributed, the all_gather is still issued, and the error
    is re-raised afterwards, so every rank issues the same collectives.
    """
    gemm = gemm or _default_gemm
    world = group.world_size
    rank = group.rank_in_group
    m_tok = x.shape[0]
    n = weight.shape[0]
    rows, padded = shard_geometry(m_tok, world)
    deferred = None
    try:
        start, end = local_slice(m_tok, world, rank)
        x_local = _pad_rows(x[start:end], rows)
        y_local = gemm(x_local, weight)
    except Exception as e:  # noqa: BLE001
        if not lockstep:
            raise
        deferred = e
        y_local = torch.zeros((rows, n), dtype=x.dtype, device=x.device)
    full = torch.empty((padded, n), dtype=y_local.dtype, device=y_local.device)
    group.all_gather_into_tensor(full, y_local.contiguous())
    if deferred is not None:
        raise deferred
    return full[:m_tok]


def post_proj(
    partial: torch.Tensor,
    weight: torch.Tensor,
    group,
    gemm: Optional[Callable] = None,
    lockstep: bool = False,
) -> torch.Tensor:
    """Sharded ``allreduce(partial) @ weight.T``; partial [M, K] -> [M, N] (``lockstep`` as in pre_proj)."""
    gemm = gemm or _default_gemm
    world = group.world_size
    m_tok = partial.shape[0]
    n = weight.shape[0]
    rows, padded = shard_geometry(m_tok, world)
    deferred = None
    try:
        send = _pad_rows(partial, padded)
    except Exception as e:  # noqa: BLE001
        if not lockstep:
            raise
        deferred = e
        send = torch.zeros((padded,) + tuple(partial.shape[1:]), dtype=partial.dtype, device=partial.device)
    reduced = torch.empty((rows,) + tuple(send.shape[1:]), dtype=send.dtype, device=send.device)
    group.reduce_scatter_tensor(reduced, send)
    try:
        y_local = gemm(reduced, weight)
    except Exception as e:  # noqa: BLE001
        if not lockstep:
            raise
        deferred = deferred or e
        y_local = torch.zeros((rows, n), dtype=reduced.dtype, device=reduced.device)
    full = torch.empty((padded, n), dtype=y_local.dtype, device=y_local.device)
    group.all_gather_into_tensor(full, y_local.contiguous())
    if deferred is not None:
        raise deferred
    return full[:m_tok]


# ---------------------------------------------------------------------------
# Startup self-test + enable decision (GPU, all ranks, lockstep)
# ---------------------------------------------------------------------------
def _compare(new: torch.Tensor, ref: torch.Tensor) -> Tuple[bool, float, float]:
    a = new.float()
    b = ref.float()
    if not bool(torch.isfinite(a).all()):
        return False, float("inf"), float("inf")
    diff = a - b
    denom = float(b.norm().clamp_min(1e-12))
    rel = float(diff.norm()) / denom
    max_abs = float(diff.abs().max())
    frac = max_abs / max(float(b.abs().max()), 1e-12)
    return (rel <= SELFTEST_REL_RMS and frac <= SELFTEST_MAX_ABS_FRAC), rel, frac


def _log(status: str, reason: str, selftest: str, err: str = "") -> None:
    global _STATUS, _REASON
    _STATUS, _REASON = status, reason
    logger.info(
        "OKC-COMPONENT token_shard_proj status=%s reason=%s selftest=%s err=%s",
        status,
        reason,
        selftest,
        err or "none",
    )


@torch.no_grad()
def _capture_selftest(group, pre_weight, post_weight, keep) -> Tuple[bool, str]:
    """Capture the sharded path in a real CUDA graph, replay, compare to stock.

    All ranks run the same sequence; replay (which executes collectives) only
    happens if every rank captured successfully (agreed via all-reduce).
    Returns (all ranks ok, error text).
    """
    from sglang.srt.distributed.parallel_state import graph_capture

    x, part, ref_pre, ref_post = keep
    ok, err, outs, graph = True, "", None, None
    try:
        with graph_capture() as ctx:
            # Warm up on the capture stream (eager collectives), as capture_one does.
            pre_proj(x, pre_weight, group, lockstep=True)
            post_proj(part, post_weight, group, lockstep=True)
            ctx.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=ctx.stream):
                outs = (
                    pre_proj(x, pre_weight, group, lockstep=True),
                    post_proj(part, post_weight, group, lockstep=True),
                )
    except Exception as e:  # noqa: BLE001
        ok, err = False, "capture:" + repr(e)[:200]
    try:
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device="cuda")
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group.device_group
        )
        all_captured = bool(flag.item())
    except Exception as e:  # noqa: BLE001
        return False, "capture_agree:" + repr(e)[:200]
    if not all_captured:
        return False, err or "capture_failed_on_other_rank"
    ok2 = True
    try:
        graph.replay()
        torch.cuda.synchronize()
        for new, ref in zip(outs, (ref_pre, ref_post)):
            good, rel, frac = _compare(new, ref)
            if not good:
                ok2, err = False, f"replay_mismatch rel={rel:.3g} maxfrac={frac:.3g}"
    except Exception as e:  # noqa: BLE001
        ok2, err = False, "replay:" + repr(e)[:200]
    try:
        flag = torch.tensor([1 if ok2 else 0], dtype=torch.int32, device="cuda")
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group.device_group
        )
        ok2 = bool(flag.item())
    except Exception as e:  # noqa: BLE001
        return False, "replay_agree:" + repr(e)[:200]
    del graph, outs
    return ok2, err


@torch.no_grad()
def initialize(pre_weight: torch.Tensor, post_weight: torch.Tensor) -> None:
    """Run the self-test and set the global enable flag identically on all ranks.

    Must be called by every TP rank, at the same point (model load), before
    any CUDA graph capture.  Every collective below is issued in a fixed
    order on all ranks even if a local stage failed (dummy data is used), so
    one rank's local exception cannot desynchronise the group.
    """
    global _ENABLED, _CAPTURE_OK
    _ENABLED = False
    _CAPTURE_OK = False
    local_ok = True
    err = ""
    group = None
    log0 = True
    try:
        from sglang.srt.runtime_context import get_parallel

        par = get_parallel()
        group = par.tp_group
        log0 = group.rank_in_group == 0
        if par.tp_size <= 1:
            _log("disabled", "tp_size_1", "skip")
            return
    except Exception as e:  # noqa: BLE001
        _log("fallback", "no_tp_group", "skip", repr(e)[:200])
        return

    try:
        if not (
            torch.cuda.is_available()
            and pre_weight.is_cuda
            and pre_weight.dtype == torch.bfloat16
            and post_weight.dtype == torch.bfloat16
            and pre_weight.is_contiguous()
            and post_weight.is_contiguous()
        ):
            local_ok = False
            err = "unsupported_weights"
    except Exception as e:  # noqa: BLE001
        local_ok = False
        err = repr(e)[:200]

    worst_rel = 0.0
    worst_frac = 0.0
    keep = None
    if local_ok:
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        dev = pre_weight.device
        k_pre = pre_weight.shape[1]
        k_post = post_weight.shape[1]
        world = group.world_size
        rank = group.rank_in_group
        # 2051 exercises the padded/uneven path; 2048 and 16384 the exact ones.
        for m_tok in (2048, 2051, 16384):
            try:
                gx = torch.Generator(device=dev)
                gx.manual_seed(1234 + m_tok)
                gp = torch.Generator(device=dev)
                gp.manual_seed(777 + 31 * rank + m_tok)
                x = torch.randn(m_tok, k_pre, device=dev, generator=gx).to(
                    torch.bfloat16
                )
                part = torch.randn(m_tok, k_post, device=dev, generator=gp).to(
                    torch.bfloat16
                )
            except Exception as e:  # noqa: BLE001
                local_ok, err = False, repr(e)[:200]
                x = torch.zeros(m_tok, k_pre, device=dev, dtype=torch.bfloat16)
                part = torch.zeros(m_tok, k_post, device=dev, dtype=torch.bfloat16)
            # --- pre (collective: all_gather) ---
            try:
                new_pre = pre_proj(x, pre_weight, group, lockstep=True)
            except Exception as e:  # noqa: BLE001
                local_ok, err = False, repr(e)[:200]
                new_pre = None
            # --- post (collectives: reduce_scatter, all_gather) ---
            try:
                new_post = post_proj(part, post_weight, group, lockstep=True)
            except Exception as e:  # noqa: BLE001
                local_ok, err = False, repr(e)[:200]
                new_post = None
            # --- stock reference (collective: all_reduce, always issued) ---
            ref_pre = ref_post = None
            reduced_part = None
            try:
                reduced_part = part.clone()
            except Exception as e:  # noqa: BLE001
                local_ok, err = False, repr(e)[:200]
                reduced_part = torch.zeros_like(part)
            try:
                reduced_part = tensor_model_parallel_all_reduce(reduced_part)
            except Exception as e:  # noqa: BLE001
                local_ok, err = False, repr(e)[:200]
                reduced_part = None
            try:
                if reduced_part is not None:
                    ref_pre = _default_gemm(x, pre_weight)
                    ref_post = _default_gemm(reduced_part, post_weight)
            except Exception as e:  # noqa: BLE001
                local_ok, err = False, repr(e)[:200]
                ref_pre = ref_post = None
            try:
                if None in (new_pre, new_post, ref_pre, ref_post):
                    local_ok = False
                else:
                    for new, ref in ((new_pre, ref_pre), (new_post, ref_post)):
                        ok, rel, frac = _compare(new, ref)
                        worst_rel = max(worst_rel, rel)
                        worst_frac = max(worst_frac, frac)
                        if not ok:
                            local_ok = False
                            err = f"mismatch M={m_tok} rel={rel:.3g} maxfrac={frac:.3g}"
            except Exception as e:  # noqa: BLE001
                local_ok, err = False, repr(e)[:200]
            if m_tok == 2051 and local_ok:
                keep = (x, part, ref_pre, ref_post)
            del x, part, new_pre, new_post, ref_pre, ref_post, reduced_part

    capture_ok = False
    cap_err = ""
    try:
        flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device="cuda")
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group.device_group
        )
        eager_all_ok = bool(flag.item())
    except Exception as e:  # noqa: BLE001
        eager_all_ok, err = False, err or repr(e)[:200]
    if eager_all_ok and keep is not None:
        capture_ok, cap_err = _capture_selftest(group, pre_weight, post_weight, keep)

    # Agree across ranks: enabled only if every rank passed.
    try:
        flag = torch.tensor(
            [1 if local_ok else 0],
            dtype=torch.int32,
            device=pre_weight.device if pre_weight.is_cuda else "cuda",
        )
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group.device_group
        )
        all_ok = bool(flag.item())
    except Exception as e:  # noqa: BLE001
        all_ok, err = False, err or repr(e)[:200]
    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    _CAPTURE_OK = bool(all_ok and capture_ok)
    if all_ok:
        _ENABLED = True
        if log0:
            _log(
                "enabled",
                f"min_tokens={MIN_TOKENS} worst_rel={worst_rel:.3g} "
                f"worst_maxfrac={worst_frac:.3g} in_graph_capture="
                f"{'yes' if _CAPTURE_OK else 'no(stock_in_capture)'}",
                "pass",
                cap_err,
            )
    else:
        _ENABLED = False
        if log0:
            _log("disabled", "selftest_failed_on_some_rank", "fail", err)
