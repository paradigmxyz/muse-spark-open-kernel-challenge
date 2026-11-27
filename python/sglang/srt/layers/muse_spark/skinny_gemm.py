"""BF16 ``x @ w.T`` for decode-sized token counts on Hopper.

The weight stays in its ``[N, K]`` row-major layout and is read once from HBM: each
program streams a ``[BLOCK_N, K / SPLIT_K]`` slab of it through a swap-AB MMA (weight
rows on the MMA's M side, the few tokens on its N side). Split-K partials are summed
in split order by the last program of each column tile, so results are deterministic.
"""

import json
import logging
import re
from typing import Dict, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


@triton.jit
def _skinny_gemm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    ws_ptr,
    count_ptr,
    M,
    N,
    stride_xm,
    stride_wn,
    stride_wk,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        # Programmatic dependent launch: wait for the producer of x before any load or
        # store, then let the next kernel launch while this one runs.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = pid_k * K_PER_SPLIT + tl.arange(0, BLOCK_K)
    n_ok = offs_n < N
    m_ok = offs_m < M
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(0, K_PER_SPLIT, BLOCK_K):
        w = tl.load(w_ptrs, mask=n_ok[:, None], other=0.0)
        x = tl.load(x_ptrs, mask=m_ok[:, None], other=0.0)
        acc = tl.dot(w, tl.trans(x), acc)
        w_ptrs += BLOCK_K * stride_wk
        x_ptrs += BLOCK_K
    mask = n_ok[:, None] & m_ok[None, :]
    out_offs = offs_m[None, :] * stride_om + offs_n[:, None]
    if SPLIT_K == 1:
        tl.store(out_ptr + out_offs, acc.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        # Workspace layout [SPLIT_K, BLOCK_M, N] fp32.
        ws_offs = offs_m[None, :] * N + offs_n[:, None]
        tl.store(ws_ptr + pid_k * BLOCK_M * N + ws_offs, acc, mask=mask)
        tl.debug_barrier()
        arrived = tl.atomic_add(count_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT_K - 1:
            total = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in range(SPLIT_K):
                total += tl.load(
                    ws_ptr + s * BLOCK_M * N + ws_offs,
                    mask=mask,
                    other=0.0,
                    cache_modifier=".cg",
                )
            tl.store(out_ptr + out_offs, total.to(out_ptr.dtype.element_ty), mask=mask)
            tl.atomic_xchg(count_ptr + pid_n, 0, sem="relaxed", scope="gpu")


class SkinnyGemmConfig:
    __slots__ = ("block_n", "block_k", "split_k", "num_warps", "num_stages")

    def __init__(self, *, block_n, block_k, split_k, num_warps, num_stages):
        self.block_n = block_n
        self.block_k = block_k
        self.split_k = split_k
        self.num_warps = num_warps
        self.num_stages = num_stages

    def __repr__(self):
        return (
            f"n{self.block_n}k{self.block_k}s{self.split_k}"
            f"w{self.num_warps}st{self.num_stages}"
        )


# Split-K workspace and arrival counters per (device, site). The model never issues two
# GEMMs of one shape concurrently (its side stream runs only the router), so a site's
# calls never overlap on a pair. Sized once, before graph capture records the addresses.
_buffers: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def _buffers_for(*, device, site, ws_elems, tiles):
    key = (device.index, site)
    ws, count = _buffers.get(key, (None, None))
    if ws is None or ws.numel() < ws_elems or count.numel() < tiles:
        assert (
            not torch.cuda.is_current_stream_capturing()
        ), "skinny_gemm buffers must exist before capture"
        ws = torch.empty(max(ws_elems, 1), dtype=torch.float32, device=device)
        count = torch.zeros(max(tiles, 1), dtype=torch.int32, device=device)
        _buffers[key] = (ws, count)
    return ws, count


# One program holds all tokens: the verify step of 32 requests x 8 draft tokens.
MAX_M = 256


def _block_m(m):
    return max(16, triton.next_power_of_2(m))


def skinny_gemm(
    *,
    x,
    weight,
    config,
    site="default",
    out=None,
    out_dtype=None,
    ws_elems=0,
    tiles=0,
    use_pdl=True,
):
    """``x [M, K] @ weight[N, K].T`` for M <= MAX_M (bf16 in, fp32 sums, ``out_dtype``
    out, default x's); ``weight`` may be any strided view, e.g. ``w_kn.t()``.

    ``ws_elems`` / ``tiles``: the least size of the site's buffers on first use."""
    m, k = x.shape
    n = weight.shape[0]
    block_m = _block_m(m)
    k_per_split = k // config.split_k
    assert k_per_split * config.split_k == k and k_per_split % config.block_k == 0
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype or x.dtype, device=x.device)
    tiles_needed = triton.cdiv(n, config.block_n)
    ws, count = _buffers_for(
        device=x.device,
        site=site,
        ws_elems=max(
            ws_elems, config.split_k * block_m * n if config.split_k > 1 else 0
        ),
        tiles=max(tiles, tiles_needed),
    )
    tiles = tiles_needed
    _skinny_gemm_kernel[(tiles, config.split_k)](
        x,
        weight,
        out,
        ws,
        count,
        m,
        n,
        x.stride(0),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=config.block_n,
        BLOCK_K=config.block_k,
        SPLIT_K=config.split_k,
        K_PER_SPLIT=k_per_split,
        USE_PDL=use_pdl,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        **({"launch_pdl": True} if use_pdl else {}),
    )
    return out


def _cfg(block_n, block_k, split_k, num_stages, num_warps=4):
    return SkinnyGemmConfig(
        block_n=block_n,
        block_k=block_k,
        split_k=split_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )


# (N, K, BLOCK_M) -> config, measured on H200 for a TP8 rank's projections, each GEMM
# after a PDL producer as in the decode graph; absent shapes stay on cuBLAS. The pooler
# (512, 8192) and router entries are tuned as a pair: the pre-MoE fork co-runs them.
_CONFIGS: Dict[Tuple[int, int, int], SkinnyGemmConfig] = {
    (512, 8192, 16): _cfg(32, 128, 8, 5),
    (2304, 8192, 16): _cfg(32, 128, 8, 3),
    (1024, 4096, 16): _cfg(32, 128, 4, 5),
    (1024, 4096, 32): _cfg(16, 128, 4, 5),
    (8192, 1024, 16): _cfg(64, 128, 1, 5),
    (8192, 1024, 32): _cfg(64, 128, 1, 5),
}


# [K, N] row-major weights, read as ``w_kn.t()``: the router's bf16 split pair; its own
# site, since the router runs on a side stream beside the pooler GEMM of the same N x K.
_CONFIGS_KN: Dict[Tuple[int, int, int], SkinnyGemmConfig] = {
    (512, 8192, 16): _cfg(32, 128, 8, 5),
    (512, 8192, 32): _cfg(64, 256, 8, 3),
}


def _site_sizes_of(configs):
    sizes: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for (n, k, block_m), c in configs.items():
        ws, tiles = sizes.get((n, k), (0, 0))
        ws = max(ws, c.split_k * block_m * n if c.split_k > 1 else 0)
        sizes[(n, k)] = (ws, max(tiles, triton.cdiv(n, c.block_n)))
    return sizes


_CONFIG_RE = re.compile(r"n(\d+)k(\d+)s(\d+)w(\d+)st(\d+)")


def _load_tables(path):
    """The [N, K] and [K, N] tables in the ``table`` of a skinny_gemm_bench.py JSON; a
    layout the JSON has no rows for keeps its built-in table."""
    with open(path) as f:
        rows = json.load(f)["table"]
    tables = ({}, {})
    layouts = {row.get("layout", "nk") for row in rows}
    for row in rows:
        if row["use"]:
            match = _CONFIG_RE.fullmatch(row["config"])
            bn, bk, sk, w, st = (int(v) for v in match.groups())
            table = tables[1] if row.get("layout") == "kn" else tables[0]
            table[(row["n"], row["k"], row["block_m"])] = SkinnyGemmConfig(
                block_n=bn, block_k=bk, split_k=sk, num_warps=w, num_stages=st
            )
    return (
        tables[0] if "nk" in layouts else _CONFIGS,
        tables[1] if "kn" in layouts else _CONFIGS_KN,
    )


def _any_shape_config(*, n, k, block_m):
    """Test-only config for shapes without a measured entry (e.g. a TP2 dev model)."""
    split_k = 8
    while split_k > 1 and k % (split_k * 128):
        split_k //= 2
    # Two stages above 64 tokens keep the x tiles within shared memory.
    stages = 3 if block_m <= 64 else 2
    warps = 4 if block_m <= 128 else 8
    return _cfg(64, 128, split_k, stages, warps) if k % (split_k * 128) == 0 else None


# Resolved on the first call: whether the kernel runs here, and its config tables.
_enabled = None
_router_enabled = None
_configs = _CONFIGS
_configs_kn = _CONFIGS_KN
_site_sizes = _site_sizes_of(_CONFIGS)
_site_sizes_kn = _site_sizes_of(_CONFIGS_KN)


def _resolve():
    global _enabled, _router_enabled, _configs, _configs_kn, _site_sizes, _site_sizes_kn
    _enabled = (
        envs.SGLANG_OPT_MUSE_SPARK_SKINNY_GEMM.get()
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
    )
    _router_enabled = _enabled and envs.SGLANG_OPT_MUSE_SPARK_SKINNY_ROUTER_GEMM.get()
    path = envs.SGLANG_TEST_MUSE_SPARK_SKINNY_GEMM_CONFIGS.get()
    if _enabled and path:
        try:
            _configs, _configs_kn = _load_tables(path)
        except (OSError, KeyError, ValueError, AttributeError) as e:
            logger.warning("skinny_gemm: cannot read %s (%r); built-in table", path, e)
        _site_sizes = _site_sizes_of(_configs)
        _site_sizes_kn = _site_sizes_of(_configs_kn)
        logger.info(
            "skinny_gemm configs: %s, kn: %s",
            sorted(_configs.items()),
            sorted(_configs_kn.items()),
        )


def _eligible(*, x, weight, k):
    return (
        x.shape[1] == k
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and not torch.compiler.is_compiling()
    )


def maybe_skinny_gemm(*, x, weight):
    """``x @ weight.T`` on the skinny kernel if (N, K, M) has a config, else None."""
    if x.dim() != 2 or not 0 < x.shape[0] <= MAX_M:
        return None
    if _enabled is None:
        _resolve()
    n, k = weight.shape
    block_m = _block_m(x.shape[0])
    config = _configs.get((n, k, block_m))
    if config is None and envs.SGLANG_TEST_MUSE_SPARK_SKINNY_GEMM_ANY_SHAPE.get():
        config = _any_shape_config(n=n, k=k, block_m=block_m)
    if not _enabled or config is None or not _eligible(x=x, weight=weight, k=k):
        return None
    # Shapes outside the table (test hook only): the largest any-shape split.
    ws_elems, tiles = _site_sizes.get((n, k), (8 * MAX_M * n, triton.cdiv(n, 16)))
    return skinny_gemm(
        x=x,
        weight=weight,
        config=config,
        site=f"{n}x{k}",
        ws_elems=ws_elems,
        tiles=tiles,
    )


def maybe_skinny_gemm_kn(*, x, weight_kn, out_dtype):
    """``x @ weight_kn`` (weight [K, N] row-major) in ``out_dtype``, else None."""
    if x.dim() != 2 or not 0 < x.shape[0] <= MAX_M:
        return None
    if _enabled is None:
        _resolve()
    k, n = weight_kn.shape
    config = _configs_kn.get((n, k, _block_m(x.shape[0])))
    if (
        not _router_enabled
        or config is None
        or not _eligible(x=x, weight=weight_kn, k=k)
    ):
        return None
    ws_elems, tiles = _site_sizes_kn[(n, k)]
    return skinny_gemm(
        x=x,
        weight=weight_kn.t(),
        config=config,
        site=f"kn{n}x{k}",
        out_dtype=out_dtype,
        ws_elems=ws_elems,
        tiles=tiles,
    )
