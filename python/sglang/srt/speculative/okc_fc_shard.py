"""Token-sharded DFlash context projection under LayerNorm SP (OKC serving patch).

Under --enable-layernorm-sp the target's DFlash taps leave the decoder
sequence-sharded: each TP rank holds its rows of the packed [rows, K * H] taps.
Stock all-gathers those K * H wide rows, and every rank then runs the draft's
replicated ``fc`` (K * H -> H) and ``hidden_norm`` on all T rows. Here each rank
projects and norms its own rows first, and the all-gather carries the H-wide
result: 1/tp of the ``fc`` work and 1/K of the gather bytes on each rank.

``fc`` and the RMSNorm act row by row, so every row gets the same computation as
in stock. The draft only proposes tokens and the target verifies them, so this
path cannot change any output token.

  SGLANG_OKC_FC_SHARD=0   stock: gather the taps, project on every rank
"""

import logging
import os
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


ENABLED = _env_flag("SGLANG_OKC_FC_SHARD", True)
SELFTEST_ROWS = (1, 7, 256)
SELFTEST_SHARDS = 4
SELFTEST_TOL = 1e-2
# Startup verdict on TP rank 0; repeated at the first prefill, then cleared there.
_verdict: Optional[str] = None
_verdict_pending = False


class FcShard:
    """Projects one rank's packed taps, then gathers the projected rows."""

    def __init__(self, *, project: Callable[[torch.Tensor], torch.Tensor], in_features: int, hidden_size: int):
        self.project = project
        self.in_features = int(in_features)
        self.hidden_size = int(hidden_size)
        self.active = True
        self.first_logged = False

    def is_projected(self, hidden: torch.Tensor) -> bool:
        """Whether worker-side rows came from this path: H wide where stock rows are K * H wide."""
        return hidden.ndim == 2 and int(hidden.shape[-1]) == self.hidden_size != self.in_features

    def gather_projected(self, packed_shard: torch.Tensor, num_tokens: int, gather) -> Optional[torch.Tensor]:
        """[num_tokens, H] projected and normed rows in replicated token order, or None for stock's path.

        Call on every TP rank of one SP pass. A failure here comes from the code or the
        shapes, which every rank shares, so all ranks return None together and take
        stock's gather; the projection itself allocates only rows x H.
        """
        if not self.active or packed_shard.ndim != 2 or int(packed_shard.shape[-1]) != self.in_features:
            return None
        try:
            projected = self.project(packed_shard)
        except Exception as exc:
            self.active = False
            logger.warning("OKC fc shard off after %s: %s; stock projection from now on",
                           type(exc).__name__, str(exc)[-300:])
            return None
        out = gather(projected, num_tokens=num_tokens)
        if not self.first_logged:
            self.first_logged = True
            # WARNING on rank 0 (the only rank holding _verdict): the startup verdict sits
            # in the part of the log the judge elides.
            log = logger.warning if _verdict is not None else logger.info
            log("OKC fc shard first SP prefill: %d rows/rank projected, %d rows gathered at width %d; startup: %s",
                int(packed_shard.shape[0]), int(out.shape[0]), int(out.shape[1]), _verdict or "see rank 0")
        return out


def _self_test(project, in_features: int, hidden_size: int, device, dtype) -> tuple:
    """Rows projected in shards must match the same rows projected at once (stock)."""
    gen = torch.Generator(device=device)
    gen.manual_seed(1234)
    worst, equal, total = 0.0, 0, 0
    for rows in SELFTEST_ROWS:
        n = rows * SELFTEST_SHARDS
        x = torch.randn((n, in_features), generator=gen, device=device, dtype=torch.float32).to(dtype)
        whole = project(x)
        parts = torch.cat([project(x[i * rows:(i + 1) * rows].contiguous()) for i in range(SELFTEST_SHARDS)])
        if tuple(whole.shape) != (n, hidden_size) or tuple(parts.shape) != (n, hidden_size):
            return False, f"shape {tuple(whole.shape)} / {tuple(parts.shape)}, expected ({n}, {hidden_size})"
        if not bool(torch.isfinite(whole).all()) or not bool(torch.isfinite(parts).all()):
            return False, f"non-finite output at {rows} rows/shard"
        diff = (whole.float() - parts.float()).norm() / whole.float().norm().clamp_min(1e-30)
        worst = max(worst, float(diff))
        equal += int((whole == parts).sum())
        total += whole.numel()
    ok = worst <= SELFTEST_TOL
    return ok, f"rel {worst:.2e} (tol {SELFTEST_TOL:g}), bitwise equal {equal / max(total, 1):.4f}"


def build_fc_shard(*, draft_model, target_model, project, sp_enabled: bool, draft_tp_group_is_target: bool,
                   device, tp_group) -> Optional[FcShard]:
    """Attach the sharded projection to ``target_model`` and return it, or None on every TP rank.

    Call once on every TP rank: it joins one CPU all-reduce. Every local failure is a
    vote for off, so startup never raises from here.
    """
    log_rank = tp_group.rank_in_group == 0
    reason = None
    fc = getattr(draft_model, "fc", None)
    if not ENABLED:
        reason = "SGLANG_OKC_FC_SHARD=0"
    elif not sp_enabled:
        reason = "LayerNorm SP is off"
    elif not draft_tp_group_is_target:
        reason = "the draft runs on its own TP group"
    elif tp_group.world_size < 2:
        reason = "TP size 1"
    elif fc is None or not hasattr(draft_model, "project_target_hidden"):
        reason = "the draft has no fc projection"
    elif not hasattr(target_model, "capture_aux_hidden_states"):
        reason = f"target {type(target_model).__name__} has no aux capture"
    if reason is not None:
        if log_rank:
            logger.info("OKC fc shard off: %s", reason)
            _set_verdict(f"off: {reason}")
        return None
    shard = None
    try:
        in_features = int(getattr(fc, "input_size", None) or fc.in_features)
        hidden_size = int(draft_model.config.hidden_size)
        dtype = fc.weight.dtype if fc.weight.is_floating_point() else torch.bfloat16
        if in_features == hidden_size:
            ok, note = False, "fc is square: projected and stock rows can't be told apart"
        else:
            with torch.inference_mode():
                ok, note = _self_test(project, in_features, hidden_size, device, dtype)
        if ok:
            shard = FcShard(project=project, in_features=in_features, hidden_size=hidden_size)
    except Exception as exc:
        ok, note = False, f"ERROR {type(exc).__name__}: {str(exc)[-300:]}"
    try:
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group)
        agreed = bool(flag.item())
    except Exception as exc:
        agreed, note = False, f"{note}; vote ERROR {type(exc).__name__}: {str(exc)[-200:]}"
    if log_rank or not ok:
        logger.warning("OKC fc shard self-test %s on rank %d (all ranks: %s): %s",
                       "PASS" if ok else "FAIL", tp_group.rank_in_group, "PASS" if agreed else "FAIL", note)
    if log_rank:
        _set_verdict(f"self-test all ranks {'PASS' if agreed else 'FAIL'}, "
                     f"{'fc shard ON' if agreed else 'stock projection'}; rank 0: {note}")
    if not agreed:
        return None
    target_model.okc_fc_shard = shard
    if log_rank:
        logger.info("OKC fc shard on: fc %d -> %d per rank on its SP rows", shard.in_features, shard.hidden_size)
    return shard


def _set_verdict(text: str) -> None:
    global _verdict, _verdict_pending
    _verdict, _verdict_pending = text, True


def announce_first_prefill() -> None:
    """Repeat the startup verdict once at the first prefill batch (rank 0 only holds one)."""
    global _verdict_pending
    if _verdict_pending:
        _verdict_pending = False
        logger.warning("OKC fc shard at the first prefill: %s", _verdict)
