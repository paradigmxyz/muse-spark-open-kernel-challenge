"""Startup self-test of the row split (Megatron LayerNorm SP) for Muse Spark.

Before the prefill graphs are captured, run the first decoder layers on one
dummy prefill batch of distinct token ids twice, with the row split off and on,
and compare the outputs row by row. The two paths sum the TP partials in a
different order (reduce-scatter against all-reduce) and split each GEMM's rows,
so a few rows may differ where a router near-tie picks another expert; a data
movement bug instead corrupts at least the eighth of the rows one rank holds.
All ranks vote over the TP CPU group; any failure or mismatch on any rank
switches the row split off on every rank, so the replicated path runs.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Optional

import torch
from torch import nn

from sglang.srt.runtime_context import get_flags, get_forward, get_parallel

logger = logging.getLogger(__name__)

SELF_TEST_TOKENS = 4096
ROW_TOLERANCE = 0.05
MAX_BAD_ROW_SHARE = 0.02


def run_startup_self_test(runner) -> None:
    from sglang.srt.layers.layernorm_sp import disable_layernorm_sp

    tp_group = get_parallel().tp_group
    if not runner._uses_eager_prefill_tail():
        if tp_group.rank_in_group == 0:
            logger.info("Row split startup self-test: not run (no eager prefill tail)")
        return
    state: dict = {}
    reason = None
    try:
        for step, run in (
            ("setup", lambda: _prepare(runner, state)),
            ("comparison", lambda: _compare(runner, state)),
        ):
            failure = _attempt(run)
            votes = tp_group.all_gather_object(failure)
            bad = [(rank, f) for rank, f in enumerate(votes) if f is not None]
            if bad:
                rank, failure = bad[0]
                reason = f"startup self-test {step} failed on rank {rank}: {failure}"
                break
    finally:
        _restore(state)
    if reason is not None:
        disable_layernorm_sp(reason)
    if tp_group.rank_in_group == 0:
        logger.info(
            "Row split startup self-test: %s",
            reason or f"passed on {tp_group.world_size} ranks ({state['detail']})",
        )


def _attempt(run) -> Optional[str]:
    try:
        run()
    except Exception as e:  # any failure switches the row split off
        return f"{type(e).__name__}: {e}"
    return None


def _prepare(runner, state: dict) -> None:
    n = SELF_TEST_TOKENS
    forward_batch, attn_backend = runner.capture_prepare(n)
    attn_backend.init_forward_metadata(forward_batch)
    vocab = runner.model_runner.model_config.vocab_size
    ids = forward_batch.input_ids
    state["ids"] = ids
    ids.copy_((torch.arange(n, device=ids.device) * 7919 + 1) % vocab)
    holder, layers_ = _layer_holder(runner.layer_model)
    state["holder"], state["layers"] = holder, layers_
    holder.layers = nn.ModuleList(layers_[: _prefix_length(layers_)])
    state["forward_batch"] = forward_batch
    state["sp_enabled"] = get_flags().sp.enabled


def _compare(runner, state: dict) -> None:
    n = SELF_TEST_TOKENS
    want = _body(runner, state, sp=False)
    got = _body(runner, state, sp=True)
    from sglang.srt.layers.layernorm_sp import sp_exit_gather

    got = sp_exit_gather(got, num_tokens=n)
    passed, state["detail"] = row_split_agreement(got, want)
    if not passed:
        raise ValueError(f"outputs differ: {state['detail']}")


def _body(runner, state: dict, *, sp: bool) -> torch.Tensor:
    get_flags().sp.enabled = sp
    try:
        out = runner._run_forward(state["forward_batch"], SELF_TEST_TOKENS)
    finally:
        get_flags().sp.enabled = state["sp_enabled"]
        get_forward().set("sp_active", False)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out.clone()


def row_split_agreement(got: torch.Tensor, want: torch.Tensor) -> tuple[bool, str]:
    """INTEGRATION.md section 6 numbers plus the per-row pass rule."""
    got_f, want_f = got.float(), want.float()
    if got.shape != want.shape:
        return False, f"shape {tuple(got.shape)} against {tuple(want.shape)}"
    if not (torch.isfinite(got_f).all() and torch.isfinite(want_f).all()):
        return False, "non-finite values"
    diff = got_f - want_f
    row_error = diff.norm(dim=-1) / want_f.norm(dim=-1).clamp_min(1e-30)
    bad_share = float((row_error > ROW_TOLERANCE).float().mean())
    detail = (
        f"{float((got == want).float().mean()):.1%} of elements bit-identical, "
        f"largest difference {float(diff.abs().max()):.3g}, "
        f"{bad_share:.2%} of rows over {ROW_TOLERANCE}"
    )
    return bad_share <= MAX_BAD_ROW_SHARE, detail


def _layer_holder(layer_model: nn.Module) -> tuple[nn.Module, nn.ModuleList]:
    for module in layer_model.modules():
        child = module._modules.get("layers")
        if isinstance(child, nn.ModuleList):
            return module, child
    raise RuntimeError("no decoder layer list found")


def _prefix_length(layers_: nn.ModuleList) -> int:
    """Layers up to the first MoE and the first dense layer, at least two."""
    kinds = [bool(layer.is_moe_layer) for layer in layers_]
    firsts = [kinds.index(kind) for kind in (True, False) if kind in kinds]
    return min(len(layers_), max(2, max(firsts) + 1))


def _restore(state: dict) -> None:
    if "holder" in state:
        state["holder"].layers = state["layers"]
    if "ids" in state:
        state["ids"].zero_()
    if "sp_enabled" in state:
        get_flags().sp.enabled = state["sp_enabled"]
    with contextlib.suppress(Exception):
        get_forward().set("sp_active", False)
