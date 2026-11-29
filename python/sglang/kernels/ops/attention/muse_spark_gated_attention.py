from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 64
SUPPORTED_Q_LENS = (1, 8)
MAX_BATCH = 512
MAX_REQUEST_PAIRS = 4096
NORM_EPS = 1e-5
TILE_KEYS = 64
WORKSPACE_MIN_ROWS = 1 << 15
LOG2E = 1.4426950408889634
COOP_BIT = 1
PDL_BIT = 16
PLAN_HEADROOM_NUM = 21
PLAN_HEADROOM_DEN = 22
_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}


@cache_once
def _jit_module() -> Module:
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("the Muse Spark gated attention kernel is written for SM90 (wgmma, cp.async.bulk)")
    return load_jit(
        "muse_spark_gated_attention",
        cuda_files=["attention/muse_spark_gated_attn/muse_gated_attn.cuh"],
        cuda_wrappers=[("run", "muse_gated_attn_run")],
    )


def supports(*, num_q_heads: int, num_kv_heads: int, head_dim: int, q_len: int, batch: int, page_size: int) -> bool:
    return (
        head_dim == HEAD_DIM
        and num_q_heads == 8 * num_kv_heads
        and num_kv_heads % 2 == 0
        and q_len in SUPPORTED_Q_LENS
        and 0 < batch <= MAX_BATCH
        and batch * (num_kv_heads // 2) <= MAX_REQUEST_PAIRS
        and page_size > 0
        and (page_size & (page_size - 1)) == 0
    )


class _Workspace:

    def __init__(self, rows: int, device: torch.device):
        self.rows = rows
        self.acc = torch.zeros(rows * HEAD_DIM, dtype=torch.float32, device=device)
        self.l = torch.zeros(rows, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(rows, dtype=torch.int32, device=device)


_workspaces: Dict[torch.device, _Workspace] = {}
_unit_scales: Dict[torch.device, torch.Tensor] = {}
_no_rope_tables: Dict[torch.device, torch.Tensor] = {}


def _workspace(rows: int, device: torch.device) -> _Workspace:
    ws = _workspaces.get(device)
    if ws is None or ws.rows < rows:
        ws = _Workspace(max(rows, WORKSPACE_MIN_ROWS), device)
        _workspaces[device] = ws
    return ws


def _no_rope_table(device: torch.device) -> torch.Tensor:
    table = _no_rope_tables.get(device)
    if table is None:
        table = torch.zeros((1, HEAD_DIM), dtype=torch.float32, device=device)
        _no_rope_tables[device] = table
    return table


def rope_table_supported(cos_sin_cache: torch.Tensor) -> bool:
    return (
        cos_sin_cache.is_cuda
        and cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.dim() == 2
        and cos_sin_cache.shape[1] == HEAD_DIM
        and cos_sin_cache.is_contiguous()
    )


def _unit_scale(device: torch.device) -> torch.Tensor:
    scale = _unit_scales.get(device)
    if scale is None:
        scale = torch.ones(1, dtype=torch.float32, device=device)
        _unit_scales[device] = scale
    return scale


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _splits(tiles: int, quota: int) -> int:
    return max(1, min(tiles, quota))


def _copies(n: int, cap: int) -> int:
    return max(1, min(n, cap))


def _headroom(target: int) -> int:
    return (target * PLAN_HEADROOM_NUM) // PLAN_HEADROOM_DEN


def _plan(*, batch: int, pairs: int, q_len: int, window: int, max_pages: int, page_size: int, sms: int) -> dict:
    target = 2 * sms
    if not window and 1 < batch <= MAX_BATCH:
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + q_len - 1, max_pages * page_size) if window else max_pages * page_size
    tiles = max(1, (keys_max + TILE_KEYS - 1) // TILE_KEYS)
    reqs = batch * pairs
    if not window:
        if q_len == 8:
            n = _splits(tiles, _headroom(target) // reqs)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 8))
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 4), coop=0)
    if q_len == 1 and reqs < 24:
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if q_len == 8 and reqs < 16:
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if q_len == 8 and reqs >= 16:
        n = _splits(tiles, (target if reqs >= 24 else sms) // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    cs = 16
    limit = 2 * sms if q_len == 1 else sms
    if q_len == 8 and target == sms:
        limit = (sms * 15) // 16
    while cs > 4 and reqs * cs > limit:
        cs //= 2
    ncl = 1
    while cs * ncl > tiles and cs > 4:
        cs //= 2
    if cs * ncl > tiles or cs < 4:
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 4))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=_copies(ncl, 4))


def _resolve_plan(*, batch: int, pairs: int, q_len: int, window: int, max_pages: int, page_size: int, sms: int) -> dict:
    plan = _plan(batch=batch, pairs=pairs, q_len=q_len, window=window, max_pages=max_pages, page_size=page_size, sms=sms)
    tuned = _TUNED.get((batch, q_len, bool(window), pairs))
    if tuned:
        plan = dict(plan, **tuned)
    if plan["flat"]:
        coop = int(plan.get("coop", int(q_len == 8 and plan["n_splits"] * pairs <= 2 * sms)))
    else:
        coop = int(
            plan.get(
                "coop",
                0
                if (plan["cs"] > 1 or plan["n_splits"] < 64)
                else int(plan["n_splits"] * batch * pairs <= 2 * sms),
            )
        )
    if plan["flat"] or plan["cs"] <= 1:
        plan["cs"], plan["ncl"] = 0, 1
    plan["coop"] = coop
    return plan


_no_trees: Dict[torch.device, torch.Tensor] = {}


def _no_tree(device: torch.device) -> torch.Tensor:
    tree = _no_trees.get(device)
    if tree is None:
        tree = _no_trees[device] = torch.empty((0,), dtype=torch.uint8, device=device)
    return tree


def muse_gated_attention(
    qkv: torch.Tensor,
    seq_lens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    q_len: int,
    page_size: int,
    window: int,
    cos_sin_cache: Optional[torch.Tensor],
    qk_scale_factor: float,
    sm_scale: float,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    use_pdl: bool = False,
    tree: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    batch = seq_lens.shape[0]
    device = qkv.device
    pairs = num_kv_heads // 2
    plan = _resolve_plan(
        batch=batch,
        pairs=pairs,
        q_len=q_len,
        window=window,
        max_pages=page_table.shape[1],
        page_size=page_size,
        sms=_num_sms(device.index),
    )
    if out is None:
        out = torch.empty((batch * q_len, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=device)
    ws = _workspace(batch * pairs * plan["nc"] * q_len * 16, device)
    unit = _unit_scale(device)
    mode = (plan["coop"] << COOP_BIT) | (int(use_pdl) << PDL_BIT)
    _jit_module().run(
        qkv,
        seq_lens,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        unit if k_scale is None else k_scale,
        unit if v_scale is None else v_scale,
        _no_rope_table(device) if cos_sin_cache is None else cos_sin_cache,
        out,
        ws.acc,
        ws.l,
        ws.cnt,
        _no_tree(device) if tree is None else tree,
        batch,
        q_len,
        num_q_heads,
        num_kv_heads,
        page_size,
        window,
        0 if cos_sin_cache is None else 1,
        plan["n_splits"],
        plan["flat"],
        plan["nc"],
        sm_scale * qk_scale_factor * LOG2E,
        plan["cs"],
        plan["ncl"],
        mode,
    )
    return out


__all__ = ["HEAD_DIM", "NORM_EPS", "muse_gated_attention", "rope_table_supported", "supports"]
