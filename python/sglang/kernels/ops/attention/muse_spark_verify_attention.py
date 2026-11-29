"""Fused TARGET_VERIFY attention for MuseSpark v1.2 on SM90.

One launch per layer replaces stock's verify chain, with a grid planned for 8-row verify blocks: a lone request
spreads its keys over the SMs a batch would fill (H200, 80K context: 15.5 us per sliding layer against 31.6).

Lossless under RULES-SERVING.md "Lossless": rounding points are stock's, so stored cache rows are bit-identical;
only the grouping of keys before the fp32 sums differs (0.3-1% relative L2 against stock).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_REQUESTS = 32
ROWS_PER_REQUEST = 8
# A request's 16-row block runs in one launch as two concurrent 8-row virtual requests (halves).
MAX_ROWS_SINGLE_REQUEST = 2 * ROWS_PER_REQUEST
# The kernel's __launch_bounds__ minimum: a per-request grid waits in-kernel for all its CTAs, so it must fit in
# one wave of this many CTAs per SM.
CTAS_PER_SM = 2
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 64
# qkv row: q | k | v | gate.
QKV_WIDTH = (2 * NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
OUT_WIDTH = NUM_Q_HEADS * HEAD_DIM
CACHE_ROW_BYTES = NUM_KV_HEADS * HEAD_DIM

# Grid splits x requests with several or one 64-key tile per split; FLAT partitions all keys.
LAYOUT_SPLIT_TILES = 0
LAYOUT_ONE_TILE = 1
LAYOUT_FLAT = 2

_TILE = 64
# Mirrors kWorkspaceElems in verify_attention.cuh.
# fp32 numerator and denominator partials, then int32 arrival counters.
_PARTIAL_ROWS = MAX_REQUESTS * ROWS_PER_REQUEST * NUM_Q_HEADS
_WORKSPACE_ELEMS = _PARTIAL_ROWS * (HEAD_DIM + 1) + 3 * MAX_REQUESTS

_workspaces: dict[int, torch.Tensor] = {}


class VerifyPlan(msgspec.Struct, frozen=True):
    # copies: copies of a request's partials its splits spread atomic adds over (1 or 8).
    layout: int
    splits: int
    copies: int
    use_pdl: bool


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_verify_attention",
        cuda_files=["muse_spark/verify_attention.cuh"],
        cuda_wrappers=[("run", "MuseSparkVerifyAttention::run")],
        # The softmax follows the FA3 build it replaces: flush-to-zero fp32.
        extra_cuda_cflags=["--ftz=true"],
    )


@cache_once
def _device_info(index: int) -> tuple[int, int]:
    major, _ = torch.cuda.get_device_capability(index)
    return major, torch.cuda.get_device_properties(index).multi_processor_count


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _workspace(device: torch.device) -> torch.Tensor:
    index = _device_index(device)
    ws = _workspaces.get(index)
    if ws is None:
        ws = torch.zeros(_WORKSPACE_ELEMS, dtype=torch.float32, device=device)
        _workspaces[index] = ws
    return ws


def build() -> None:
    _jit_module()


def plan(
    *, batch: int, window: int, page_table_width: int, sm_count: int, halves: int = 1, tree: bool = False
) -> VerifyPlan:
    """The grid for one launch, from the work (requests, keys) and the device (SM count) alone.

    Reads no tensor, so graph capture and every replay choose the same plan. Per-request grids fit in one wave,
    so they may start under the previous kernel's tail (PDL).
    """
    assert 1 <= batch <= MAX_REQUESTS and halves in (1, 2)
    requests = batch * halves
    resident = CTAS_PER_SM * sm_count
    if not tree and not window and batch > 1 and halves == 1:
        # Full attention over several requests: one grid row partitions all their keys. (The flat layout has no
        # halves; 16-row blocks of several requests take the per-request path below, as a lone request's do.)
        return VerifyPlan(layout=LAYOUT_FLAT, splits=resident, copies=1, use_pdl=True)
    # Tree depths need not increase with physical row; the upper half can start near the root.
    span = ROWS_PER_REQUEST * halves if tree else ROWS_PER_REQUEST
    keys = min(window + span - 1, page_table_width) if window else page_table_width
    tiles = (keys + _TILE - 1) // _TILE
    if tiles * requests <= resident:
        # Every tile gets its own CTA in a single wave.
        splits = tiles
    elif window:
        # A CTA that streams several tiles gains nothing from sharing an SM: at most one per SM per request.
        splits = max(1, sm_count // requests)
    else:
        # A lone request's full attention streams its whole cache: fill the wave.
        splits = resident // requests
    layout = LAYOUT_ONE_TILE if splits >= tiles else LAYOUT_SPLIT_TILES
    # Many multi-tile splits of one request spread their atomic adds over 8 partial copies, while the launch's
    # (request, copy) groups fit the workspace's MAX_REQUESTS partial slots; otherwise one copy per request.
    copies = (
        8
        if not window and layout == LAYOUT_SPLIT_TILES and splits >= 8 and requests * 8 <= MAX_REQUESTS
        else 1
    )
    return VerifyPlan(layout=layout, splits=splits, copies=copies, use_pdl=True)


def is_supported(
    qkv: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cos_sin_cache: Optional[torch.Tensor],
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    rows_per_request: int,
) -> bool:
    # One shape: 16 q / 2 KV heads of dim 64, page-size-1 E4M3 cache. The kernel applies no KV scales (the caller
    # checks) and no o-norm weight (MuseSpark's o-norm has none).
    if not (qkv.is_cuda and qkv.dim() == 2 and qkv.dtype == torch.bfloat16):
        return False
    if _device_info(_device_index(qkv.device))[0] != 9:
        return False
    if (num_q_heads, num_kv_heads, head_dim) != (NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM):
        return False
    if page_size != 1 or rows_per_request % ROWS_PER_REQUEST:
        return False
    if not ROWS_PER_REQUEST <= rows_per_request <= MAX_ROWS_SINGLE_REQUEST:
        return False
    tokens = qkv.shape[0]
    batch = tokens // rows_per_request
    if qkv.shape[1] != QKV_WIDTH or tokens != batch * rows_per_request:
        return False
    if not 1 <= batch <= MAX_REQUESTS:
        return False
    # A 16-row block runs as two 8-row virtual requests, so a launch holds at most MAX_REQUESTS / 2 such requests.
    if batch * (rows_per_request // ROWS_PER_REQUEST) > MAX_REQUESTS:
        return False
    for cache in (k_cache, v_cache):
        if cache.dtype != torch.float8_e4m3fn or not cache.is_contiguous():
            return False
        if cache.numel() % CACHE_ROW_BYTES or cache.numel() >= 1 << 32:
            return False
    if cos_sin_cache is not None and not (
        cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.dim() == 2
        and cos_sin_cache.shape[1] == HEAD_DIM
        and cos_sin_cache.is_contiguous()
    ):
        return False
    # The kernel reads rows with 16-byte vector loads.
    vector_read = (qkv, k_cache, v_cache, page_table, cos_sin_cache)
    if any(t is not None and t.data_ptr() % 16 for t in vector_read):
        return False
    return (
        k_cache.numel() == v_cache.numel()
        and cache_seqlens.dtype == torch.int32
        and cache_seqlens.shape == (batch,)
        and cache_loc.dtype == torch.int64
        and cache_loc.shape == (tokens,)
        and page_table.dtype == torch.int32
        and page_table.dim() == 2
        and page_table.shape[0] == batch
        and page_table.is_contiguous()
        and qkv.is_contiguous()
    )


def run(
    qkv: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cos_sin_cache: Optional[torch.Tensor],
    softmax_scale: float,
    window: int,
    qk_norm_eps: float,
    o_norm_eps: float,
    rows_per_request: int = ROWS_PER_REQUEST,
    tree_ancestors: Optional[torch.Tensor] = None,
    tree_depth: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Attend a verify block and store its K/V rows; returns the gated output. CUDA-graph safe.

    Tree metadata, when supplied, contains parent-before-child node rows with each node's own ancestor bit
    included, root depth zero, and position cached_prefix + depth. The producer must keep both tensors valid
    through graph replay; this entry point validates shapes without reading device metadata on the host.

    Atomic split adds make outputs differ in the last bf16 bit between runs; stored cache rows are deterministic.
    A lone request's 16 rows run as two concurrent 8-row halves, the second computing the first's new K/V rows.
    """
    # cache_seqlens includes the block's rows, as FA3's.
    tokens = qkv.shape[0]
    batch = tokens // rows_per_request
    tree = tree_ancestors is not None
    if tree != (tree_depth is not None):
        raise ValueError("tree ancestors and depth must be supplied together")
    if tree:
        if rows_per_request not in (ROWS_PER_REQUEST, MAX_ROWS_SINGLE_REQUEST):
            raise ValueError("trees require one or two 8-row halves per request")
        for metadata in (tree_ancestors, tree_depth):
            if (
                metadata.dtype != torch.int32
                or metadata.shape != (batch, rows_per_request)
                or metadata.device != qkv.device
                or not metadata.is_contiguous()
            ):
                raise ValueError("tree metadata must be contiguous int32 [batch, rows] on the QKV device")
    out = torch.empty((tokens, OUT_WIDTH), dtype=qkv.dtype, device=qkv.device)
    halves = rows_per_request // ROWS_PER_REQUEST
    launch_plan = plan(
        batch=batch,
        window=window,
        page_table_width=page_table.shape[1],
        sm_count=_device_info(_device_index(qkv.device))[1],
        halves=halves,
        tree=tree,
    )
    _launch(
        qkv,
        cache_seqlens,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        cos_sin_cache,
        out,
        softmax_scale=softmax_scale,
        window=window,
        qk_norm_eps=qk_norm_eps,
        o_norm_eps=o_norm_eps,
        launch_plan=launch_plan,
        halves=halves,
        tree_ancestors=tree_ancestors,
        tree_depth=tree_depth,
    )
    return out


def _launch(
    qkv: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cos_sin_cache: Optional[torch.Tensor],
    out: torch.Tensor,
    *,
    softmax_scale: float,
    window: int,
    qk_norm_eps: float,
    o_norm_eps: float,
    launch_plan: VerifyPlan,
    halves: int,
    tree_ancestors: Optional[torch.Tensor] = None,
    tree_depth: Optional[torch.Tensor] = None,
) -> None:
    _jit_module().run(
        qkv,
        cache_seqlens,
        cache_loc,
        k_cache.view(torch.uint8).view(-1, CACHE_ROW_BYTES),
        v_cache.view(torch.uint8).view(-1, CACHE_ROW_BYTES),
        page_table,
        cos_sin_cache,
        out,
        _workspace(qkv.device),
        float(softmax_scale),
        float(qk_norm_eps),
        float(o_norm_eps),
        int(window),
        launch_plan.layout,
        launch_plan.splits,
        launch_plan.copies,
        launch_plan.use_pdl,
        halves,
        tree_ancestors,
        tree_depth,
    )
