from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module
_TOP_K = 8
_HIDDEN = 4096
_PLAN_WORDS = 32
_BN8_HALF_MAX_TOKENS = 4096
_BN8_HALF_UNITS = -32
_NUM_EXPERTS = 256
_ONE_CHAIN_MIN_MEAN_ROUTES = 32
_HOME_EXPERTS = 32
_ROUTE_PLAN_MAX = 8192
_TILE_KCYC = {
    128: (37.85, 41.88),
    112: (36.35, 40.14),
    96: (32.61, 38.72),
    80: (31.20, 35.59),
    64: (55.34, 57.37),
    48: (52.05, 56.67),
    32: (46.49, 49.40),
    16: (18.34, 19.56),
    8: (15.05, 15.94),
}
_TILE_KCYC_ONE_CHAIN = {
    256: (69.41, 71.34),
    224: (60.29, 62.92),
    192: (52.00, 53.45),
    160: (45.76, 55.14),
    128: (75.70, 83.77),
    112: (72.69, 80.27),
    96: (65.21, 77.43),
    80: (62.40, 71.18),
    64: (55.34, 57.37),
    48: (52.05, 56.67),
    32: (46.49, 49.40),
    16: (18.34, 19.56),
    8: (15.05, 15.94),
}


def _split_table(one_chain: bool) -> list[int]:
    kcyc = _TILE_KCYC_ONE_CHAIN if one_chain else _TILE_KCYC
    widths = tuple(kcyc)
    full = widths[0]

    def cost(k: int) -> float:
        w = widths[k]
        mt = 2 if 32 <= w <= full // 2 else 1
        return (64 * kcyc[w][0] + 32 * kcyc[w][1]) / mt

    combos = {
        n: sorted(
            (sum(cost(k) for k in c), c)
            for c in itertools.combinations_with_replacement(range(len(widths)), n)
        )
        for n in (2, 3, 4)
    }
    table = [0] * (4 * full)
    for tail in range(full + 1, 4 * full):
        best = next(
            c for _, c in combos[-(-tail // full)] if sum(widths[k] for k in c) >= tail
        )
        if one_chain:
            # mma.sync (width <= 16) and wgmma sum K in other orders: one expert mixing both would vary its output bits.
            ws = [widths[k] for k in best]
            assert min(ws) > 16 or max(ws) < 32, f"split table entry {tail} mixes {ws}"
        table[tail] = sum(k << (4 * j) for j, k in enumerate(best))
    return table


@cache_once
def _split_table_on(one_chain: bool, device: torch.device) -> torch.Tensor:
    return torch.tensor(_split_table(one_chain), dtype=torch.int32, device=device)


@cache_once
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@cache_once
def _jit_nvfp4_experts_module(one_chain: bool) -> Module:
    return load_jit(
        "muse_spark_nvfp4_experts_one_chain"
        if one_chain
        else "muse_spark_nvfp4_experts",
        cuda_files=["muse_spark/nvfp4_experts.cuh"],
        cuda_wrappers=[
            ("route", "nvfp4_experts::route"),
            ("route_replica", "nvfp4_experts::route_replica"),
            ("experts", "nvfp4_experts::experts"),
        ],
        extra_cuda_cflags=["-DNVFP4_EXPERTS_ONE_CHAIN=1"] if one_chain else None,
        extra_dependencies=["cutlass"],
    )


def muse_spark_nvfp4_experts(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    local_start: int,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    route_pos: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
    xs: Optional[torch.Tensor] = None,
    inter: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unserved route_pos=-1, out kept; out/xs/inter cannot alias inputs or each other; reuse serially on one stream."""
    tokens = hidden_states.shape[0]
    n_routes = tokens * _TOP_K
    device = hidden_states.device
    for name, buffer, shape in (
        ("out", out, (tokens, _TOP_K, _HIDDEN)),
        ("xs", xs, (n_routes, _HIDDEN)),
        ("inter", inter, (n_routes, _HIDDEN)),
    ):
        if buffer is not None and (
            buffer.shape != shape
            or buffer.dtype != torch.bfloat16
            or buffer.device != device
        ):
            raise ValueError(
                f"{name} must be bfloat16 {list(shape)} on {device}, "
                f"got {buffer.dtype} {list(buffer.shape)} on {buffer.device}"
            )
    # The kernel stores out's rows as 16-byte vectors; the C++ entry checks xs and inter only.
    if out is not None and out.data_ptr() % 16 != 0:
        raise ValueError(
            f"out must be 16-byte aligned, got data_ptr {out.data_ptr():#x}"
        )
    local_experts = w13_bank.shape[0]
    one_chain = n_routes >= _ONE_CHAIN_MIN_MEAN_ROUTES * _NUM_EXPERTS
    module = _jit_nvfp4_experts_module(one_chain)

    def int32(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.int32, device=device)

    plan = int32(_PLAN_WORDS)
    tiles = int32(n_routes // (256 if one_chain else 128) + 2 * local_experts, 4)
    if route_pos is None:
        route_pos = int32(n_routes)
    module.route(
        topk_ids.reshape(-1).to(torch.int32),
        local_start,
        _split_table_on(one_chain, device),
        int32(2 * local_experts),
        plan,
        tiles,
        route_pos,
    )
    return _expert_rows(
        module,
        hidden_states,
        route_pos,
        w13_bank,
        w2_bank,
        w13_scale,
        w2_scale,
        plan,
        tiles,
        out=out,
        xs=xs,
        inter=inter,
    )


def muse_spark_nvfp4_experts_replica(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    rank: int,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    rep_table: torch.Tensor,
    route_pos: Optional[torch.Tensor] = None,
    expert_counts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    tokens = hidden_states.shape[0]
    n_routes = tokens * _TOP_K
    if n_routes > _ROUTE_PLAN_MAX:
        home = slice(0, _HOME_EXPERTS)
        return muse_spark_nvfp4_experts(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            local_start=_HOME_EXPERTS * rank,
            w13_bank=w13_bank[home],
            w2_bank=w2_bank[home],
            w13_scale=w13_scale[home],
            w2_scale=w2_scale[home],
            route_pos=route_pos,
        )
    local_experts = w13_bank.shape[0]
    device = hidden_states.device
    one_chain = n_routes >= _ONE_CHAIN_MIN_MEAN_ROUTES * _NUM_EXPERTS
    module = _jit_nvfp4_experts_module(one_chain)

    def int32(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.int32, device=device)

    plan = int32(_PLAN_WORDS)
    tiles = int32(n_routes // (256 if one_chain else 128) + 2 * local_experts, 4)
    if route_pos is None:
        route_pos = int32(n_routes)
    module.route_replica(
        topk_ids.reshape(-1).to(torch.int32),
        rank,
        rep_table,
        local_experts,
        _split_table_on(one_chain, device),
        plan,
        tiles,
        route_pos,
        expert_counts,
    )
    return _expert_rows(
        module,
        hidden_states,
        route_pos,
        w13_bank,
        w2_bank,
        w13_scale,
        w2_scale,
        plan,
        tiles,
        out=None,
        xs=None,
        inter=None,
    )


def _expert_rows(
    module: Module,
    hidden_states: torch.Tensor,
    route_pos: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    plan: torch.Tensor,
    tiles: torch.Tensor,
    *,
    out: Optional[torch.Tensor],
    xs: Optional[torch.Tensor],
    inter: Optional[torch.Tensor],
) -> torch.Tensor:
    tokens = hidden_states.shape[0]
    n_routes = tokens * _TOP_K
    if out is None:
        out = hidden_states.new_empty((tokens, _TOP_K, _HIDDEN))
    module.experts(
        hidden_states,
        route_pos,
        w13_bank,
        w13_scale,
        w2_bank,
        w2_scale,
        plan,
        tiles,
        hidden_states.new_empty((n_routes, _HIDDEN)) if xs is None else xs,
        hidden_states.new_empty((n_routes, _HIDDEN)) if inter is None else inter,
        torch.empty(n_routes, dtype=torch.int32, device=hidden_states.device),
        out,
        _num_sms(hidden_states.device),
        _BN8_HALF_UNITS if tokens <= _BN8_HALF_MAX_TOKENS else 0,
    )
    return out
