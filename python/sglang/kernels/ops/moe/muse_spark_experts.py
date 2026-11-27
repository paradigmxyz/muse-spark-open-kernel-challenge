from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_EXPERTS = 256
_LOCAL_EXPERTS = 32
_WIDTH = 4096
_TOP_K = 8
_WIDE_MIN_TOKENS = 288
_CHECK_TOKENS = (8, 16, 24, 32, 64, 240, _WIDE_MIN_TOKENS, 2304, 2305, 4096)
_LAYER_CHECK_TOKENS = (8, 64, 240, _WIDE_MIN_TOKENS, 2305)
_CHECK_BOUND = 1e-2
_PRE_NORM_EPS = 1e-5
_shared: dict[Any, dict[str, Any]] = {}
_usable: bool | None = None
_mid_ruled_out = False
_mid_served: dict[tuple[Any, int], bool] = {}
_mid_shared: dict[Any, dict[str, Any]] = {}
_layers_on = 0
_layers_left = 0
_first_left: tuple[int, str] | None = None
_largest: tuple[float, int] = (0.0, 0)
_largest_row: tuple[float, int] = (0.0, 0)
_unreported = 0


def muse_spark_experts_supported(
    *,
    capability: tuple[int, int] | None,
    num_experts: int,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    dtype: torch.dtype,
) -> bool:
    import torch

    return (
        capability == (9, 0)
        and num_experts == _EXPERTS
        and num_local_experts == _LOCAL_EXPERTS
        and hidden_size == _WIDTH
        and intermediate_size == _WIDTH
        and top_k == _TOP_K
        and dtype == torch.bfloat16
    )


def muse_spark_experts_take_pre_norm(*, eps: float) -> bool:
    return eps == _PRE_NORM_EPS


def muse_spark_experts_status() -> bool | None:
    return _usable


def pack_muse_spark_experts(
    *,
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    gate_up_global_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    down_global_scale: torch.Tensor,
    local_expert_offset: int,
) -> dict[str, Any] | None:
    import torch

    if _usable is False:
        return None
    try:
        with torch.cuda.device(gate_up.device):
            return _pack(
                gate_up=gate_up,
                gate_up_scale=gate_up_scale,
                gate_up_global_scale=gate_up_global_scale,
                down=down,
                down_scale=down_scale,
                down_global_scale=down_global_scale,
                local_expert_offset=local_expert_offset,
            )
    except Exception as error:  # noqa: BLE001
        torch.cuda.synchronize(gate_up.device)
        if _usable is None:
            _rule_out(error)
        else:
            _layer_left(error)
        return None


def check_muse_spark_experts(
    state: dict[str, Any],
    reference: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> bool:
    import torch

    from sglang.kernels.kda_kernels.muse_spark_sm90 import ptx_runtime

    global _usable
    began = time.perf_counter()
    if _usable is False:
        return False
    first = _usable is None
    try:
        with torch.cuda.device(state["experts"]["codes13"].device):
            compared = _differences(state, reference)
    except Exception as error:  # noqa: BLE001
        torch.cuda.synchronize(state["experts"]["codes13"].device)
        if first:
            _rule_out(error)
        else:
            _layer_left(error)
        return False
    finally:
        torch.cuda.empty_cache()
    differences = [(tokens, value) for tokens, value, _ in compared]
    _layer_on(
        max(value for _, value in differences), max(row for _, _, row in compared)
    )
    if not first:
        return True
    _usable = True
    logger.info(
        "Muse Spark KDA experts: on (kernels built and checked in %.1f s, PTX "
        "loaded by the %s; relative difference from Marlin %s)",
        time.perf_counter() - began,
        ptx_runtime.loader_in_use(),
        ", ".join(f"{value:.1e} at {tokens} tokens" for tokens, value in differences),
    )
    return True


def _differences(
    state: dict[str, Any],
    reference: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> list[tuple[int, float, float]]:
    import torch

    device = state["experts"]["codes13"].device
    generator = torch.Generator(device=device).manual_seed(0)
    differences: dict[int, tuple[float, float]] = {}
    by_mid: list[int] = []
    first = _usable is None
    for tokens in _CHECK_TOKENS if first else _LAYER_CHECK_TOKENS:
        mid = _mid_answers(state, tokens)
        try:
            differences[tokens] = _difference(state, reference, tokens, generator)
        except Exception as error:  # noqa: BLE001
            torch.cuda.synchronize(device)
            if not (mid and first):
                raise
            _rule_out_mid(error)
            state["mid"] = state["mid_rows"] = None
            for again in (*by_mid, tokens):
                differences[again] = _difference(state, reference, again, generator)
        else:
            if mid:
                by_mid.append(tokens)
    return [(tokens, *values) for tokens, values in differences.items()]


def _difference(
    state: dict[str, Any],
    reference: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    tokens: int,
    generator: torch.Generator,
) -> tuple[float, float]:
    import torch
    import torch.nn.functional as F

    device = state["experts"]["codes13"].device
    unit = torch.ones(_WIDTH, device=device, dtype=torch.float32)
    first_local = state["experts"]["start"]
    hidden = torch.randn((tokens, _WIDTH), device=device, generator=generator)
    hidden = (hidden / 16).to(torch.bfloat16)
    others = torch.arange(tokens * (_TOP_K - 1), device=device, dtype=torch.int32)
    others = (others * 37 % (_EXPERTS - 1)).view(tokens, _TOP_K - 1)
    others = others + (others >= first_local)
    ids = torch.cat((torch.full_like(others[:, :1], first_local), others), dim=1)
    weights = torch.rand(
        (tokens, _TOP_K), device=device, generator=generator, dtype=torch.float32
    )
    normalized = F.rms_norm(hidden, (_WIDTH,), unit.to(hidden.dtype), _PRE_NORM_EPS).to(
        hidden.dtype
    )
    worst = worst_row = 0.0
    for pre_norm_weight, stock_input in ((None, hidden), (unit, normalized)):
        actual = _run(state, hidden, ids, weights, pre_norm_weight).float()
        expected = reference(stock_input, ids, weights).float()
        torch.cuda.synchronize(device)
        difference = float((actual - expected).norm() / expected.norm())
        if not difference < _CHECK_BOUND:
            raise RuntimeError(f"{difference:.3g} from Marlin at {tokens} tokens")
        worst = max(worst, difference)
        rows = (actual - expected).norm(dim=-1) / expected.norm(dim=-1)
        worst_row = max(worst_row, float(rows.max()))
    return worst, worst_row


def _rule_out(error: Exception) -> None:
    global _usable
    text = _plain(error)
    logger.warning("Muse Spark KDA experts: unavailable here, using Marlin (%s)", text)
    _usable = False


def _rule_out_mid(error: Exception) -> None:
    global _mid_ruled_out
    logger.warning(
        "Muse Spark KDA experts, mid sizes: unavailable here, using the sliced and "
        "the warpgroup kernels (%s)",
        _plain(error),
    )
    _mid_ruled_out = True
    _mid_shared.clear()


def _plain(error: Exception) -> str:
    return "refused"


def _layer_on(difference: float, row: float) -> None:
    global _layers_on, _largest, _largest_row, _unreported
    _layers_on += 1
    _unreported += 1
    if difference > _largest[0]:
        _largest = (difference, _layers_on + _layers_left)
    if row > _largest_row[0]:
        _largest_row = (row, _layers_on + _layers_left)


def _layer_left(error: Exception) -> None:
    global _layers_left, _first_left, _unreported
    _layers_left += 1
    _unreported += 1
    if _first_left is None:
        _first_left = (_layers_on + _layers_left, _plain(error))


def _report_layers() -> None:
    global _unreported
    _unreported = 0
    left = ""
    if _first_left is not None:
        left = " (the first: layer %d, %s)" % _first_left
    logger.info(
        "Muse Spark KDA experts: %d layers on the kernels, %d left on Marlin%s; "
        "largest relative difference from Marlin on the kernels %.1e, at layer %d; "
        "in one row %.1e, at layer %d (layers in load order)",
        _layers_on,
        _layers_left,
        left,
        *_largest,
        *_largest_row,
    )


def _pack(
    *,
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    gate_up_global_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    down_global_scale: torch.Tensor,
    local_expert_offset: int,
) -> dict[str, Any]:
    import torch

    from sglang.kernels.kda_kernels.muse_spark_sm90 import experts, experts_wide

    device = gate_up.device
    state = experts.prepare(
        {
            "gate_up_proj": gate_up,
            "gate_up_proj_weight_scale": gate_up_scale,
            "gate_up_proj_weight_scale_2": gate_up_global_scale,
            "down_proj": down,
            "down_proj_weight_scale": down_scale,
            "down_proj_weight_scale_2": down_global_scale,
        },
        start=0,
        count=_LOCAL_EXPERTS,
    )
    state["start_tensor"].fill_(local_expert_offset)
    state["start"] = local_expert_offset
    experts.set_post_norm(state, torch.ones(_WIDTH, device=device))
    if device not in _shared:
        _shared[device] = experts.workspace(device, _WIDE_MIN_TOKENS - 1, gathered=True)
    wide = experts_wide.prepare(None, share=state)
    mid = _pack_mid(state)
    return {
        "experts": state,
        "workspace": _shared[device],
        "wide": wide,
        "mid": mid,
        "mid_rows": None if mid is None else _mid_shared[device],
        "routed": None,
    }


def _pack_mid(state: dict[str, Any]) -> dict[str, Any] | None:
    from sglang.kernels.kda_kernels.muse_spark_sm90 import experts_grouped

    if _mid_ruled_out:
        return None
    device = state["codes13"].device
    try:
        if not _mid_serves(device, experts_grouped.MIN_TOKENS):
            return None
        mid = experts_grouped.prepare(None, share=state)
        if device not in _mid_shared:
            _mid_shared[device] = experts_grouped.scratch(device)
        return mid
    except Exception as error:  # noqa: BLE001
        import torch

        torch.cuda.synchronize(device)
        _rule_out_mid(error)
        return None


def _mid_answers(state: dict[str, Any], tokens: int) -> bool:
    if _mid_ruled_out or state["mid"] is None:
        return False
    return _mid_serves(state["experts"]["codes13"].device, tokens)


def _mid_serves(device: torch.device, tokens: int) -> bool:
    from sglang.kernels.kda_kernels.muse_spark_sm90 import experts_grouped

    key = (device, tokens)
    if key not in _mid_served:
        _mid_served[key] = (
            tokens <= experts_grouped.ROWS_TOKENS and experts_grouped.serves(tokens)
        )
    return _mid_served[key]


def set_muse_spark_experts_norm(
    state: dict[str, Any], weight: torch.Tensor, *, eps: float, weight_first: bool
) -> None:
    from sglang.kernels.kda_kernels.muse_spark_sm90 import experts

    experts.set_post_norm(state["experts"], weight, eps=eps, weight_first=weight_first)


def muse_spark_experts_route(
    state: dict[str, Any],
    *,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    pre_norm: bool,
) -> None:
    import torch

    from sglang.kernels.kda_kernels.muse_spark_sm90 import experts

    state["routed"] = None
    tokens = topk_ids.shape[0]
    if not 0 < tokens <= experts.LINK_MAX_TOKENS:
        return
    if tokens >= _WIDE_MIN_TOKENS or _mid_answers(state, tokens):
        return
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(torch.float32).contiguous()
    with torch.cuda.device(topk_ids.device):
        experts.route(
            state["experts"],
            topk_ids=ids,
            topk_weights=weights,
            workspace=state["workspace"],
            norm=pre_norm,
        )
    state["routed"] = (topk_ids, topk_weights, pre_norm, ids, weights)


def muse_spark_experts(
    state: dict[str, Any],
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    pre_norm_weight: torch.Tensor | None = None,
    before_second_pass=None,
) -> torch.Tensor:
    if _unreported:
        _report_layers()
    return _run(
        state,
        hidden_states,
        topk_ids,
        topk_weights,
        pre_norm_weight,
        before_second_pass,
    )


def _run(
    state: dict[str, Any],
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    pre_norm_weight: torch.Tensor | None,
    before_second_pass=None,
) -> torch.Tensor:
    import torch

    from sglang.kernels.kda_kernels.muse_spark_sm90 import (
        experts,
        experts_grouped,
        experts_wide,
    )

    tokens = hidden_states.shape[0]
    early = state["routed"]
    state["routed"] = None
    routed = (
        early is not None
        and early[0] is topk_ids
        and early[1] is topk_weights
        and early[2] == (pre_norm_weight is not None)
    )
    if tokens == 0:
        return hidden_states.new_zeros((0, _WIDTH))
    hidden_states = hidden_states.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    with torch.cuda.device(hidden_states.device):
        if _mid_answers(state, tokens):
            return experts_grouped.experts(
                state["mid"],
                x=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                pre_norm=pre_norm_weight,
                workspace=state["mid_rows"],
            )
        if tokens < _WIDE_MIN_TOKENS:
            return experts.experts(
                state["experts"],
                x=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                workspace=state["workspace"],
                pre_norm=pre_norm_weight,
                routed=routed,
            )
        return experts_wide.experts(
            state["wide"],
            x=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            pre_norm=pre_norm_weight,
            before_second_pass=before_second_pass,
        )
