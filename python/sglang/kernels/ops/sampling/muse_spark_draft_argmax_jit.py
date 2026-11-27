"""CUDA JIT wrapper for fused DFlash2 distributed vocab-shard argmax."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_draft_argmax_module() -> Module:
    return load_jit(
        "muse_spark_draft_argmax",
        cuda_files=["muse_spark/draft_argmax.cuh"],
        cuda_wrappers=[
            ("pack_target_softcap_ar", "sglang::MuseSparkDraftArgmax::pack_target_softcap_ar"),
            ("select_global_ar", "sglang::MuseSparkDraftArgmax::select_global_ar"),
            ("logits_topk16_pack_ar", "sglang::MuseSparkDraftArgmax::logits_topk16_pack_ar"),
            ("select_topk_global_fused", "sglang::MuseSparkDraftArgmax::select_topk_global_fused"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def precompile_draft_argmax() -> None:
    _jit_draft_argmax_module()


def candidate_topk_select_global(
    recv: torch.Tensor, out_vals: torch.Tensor, out_ids: torch.Tensor,
    out_lse: torch.Tensor | None, k: int, *, id_plus_one: bool = False,
    logit_scale: float | None = None, softcap: float | None = None,
) -> None:
    _jit_draft_argmax_module().select_topk_global_fused(
        recv, out_vals, out_ids, out_lse, int(k), bool(id_plus_one),
        float(1.0 if logit_scale is None else logit_scale),
        float(1.0 if softcap is None else softcap),
        logit_scale is not None, softcap is not None,
    )


def logits_topk16_pack_ar(
    logits: torch.Tensor, dst: torch.Tensor, valid_cols: int, k: int,
    start_idx: int, tp_size: int, rank: int, has_lse: bool, ar_mode: bool,
) -> None:
    _jit_draft_argmax_module().logits_topk16_pack_ar(
        logits, dst, int(valid_cols), int(k), int(start_idx),
        int(tp_size), int(rank), bool(has_lse), bool(ar_mode),
    )


def target_softcap_argmax_pack_local_ar(
    logits: torch.Tensor, ar_out: torch.Tensor, valid_cols: int, col_offset: int,
    tp_size: int, rank: int, logit_scale: float | None, softcap: float | None,
) -> None:
    _jit_draft_argmax_module().pack_target_softcap_ar(
        logits, ar_out, int(valid_cols), int(col_offset), int(tp_size), int(rank),
        float(1.0 if logit_scale is None else logit_scale),
        float(1.0 if softcap is None else softcap),
        logit_scale is not None, softcap is not None,
    )


def draft_argmax_select_global_ar(
    reduced: torch.Tensor, out_ids: torch.Tensor, tp_size: int, num_rows: int
) -> None:
    _jit_draft_argmax_module().select_global_ar(reduced, out_ids, int(tp_size), int(num_rows))
