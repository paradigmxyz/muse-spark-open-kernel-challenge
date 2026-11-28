# SPDX-License-Identifier: Apache-2.0
"""Muse Spark routed NVFP4 experts on Hopper as one fused WGMMA kernel; see the notices in
``csrc/moe/muse_spark_wgmma_moe.cuh``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

HIDDEN = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32
MAX_TOKENS = 384  # MMAX in the kernel
_ENTRIES = MAX_TOKENS * TOP_K
_MAX_JOBS = MAX_LOCAL_EXPERTS + _ENTRIES // 64 + 8
_X_ROWS = _ENTRIES + 8 * _MAX_JOBS  # XROWS
_NUM_FLAGS = 384 + 2 * _MAX_JOBS * 16 + 32  # NUM_FLAGS

# Scale bytes the 6-bit stage format holds. A stored byte is a positive normal
_SCALE_MIN, _SCALE_MAX = 0x40, 0x7E


# GF(2) transform of the stored code words: the decode in the kernel takes 8
_CODE_TRANSFORM = (
    0x9, 0x12, 0x4000040, 0x4, 0x8, 0x10, 0x40, 0x80, 0x100, 0x10000010, 0x20000040,
    0x40000080, 0x800, 0x10000210, 0x400420, 0x8000, 0x90000, 0x120000, 0x400400,
    0x40000, 0x80000, 0x100000, 0x400000, 0x800000, 0x1000000, 0x101000, 0x402000,
    0x804000, 0x8000000, 0x2101000, 0x200000, 0x80000000,
)  # fmt: skip


def _word_bit(register: int, upper: bool, code_bit: int) -> int:
    """Word bit holding one code bit before the transform."""
    output_bit = (6, 7, 8, 15)[code_bit] + 16 * upper
    rotation = (0, 28, 22, 18 if code_bit == 2 else 26)[register]
    return (output_bit + rotation) % 32


def _transformed(word: int) -> int:
    return sum(
        (bin(word & row).count("1") & 1) << i for i, row in enumerate(_CODE_TRANSFORM)
    )


@cache_once
def _code_tables(device: torch.device) -> torch.Tensor:
    """[register, half, code] -> the code's bits in the stored word (XOR over the 8 codes: C is GF(2)-linear)."""
    tables = torch.zeros((4, 2, 16), dtype=torch.int64)
    for register in range(4):
        for upper in range(2):
            for code in range(16):
                word = 0
                for bit in range(4):
                    if (code >> bit) & 1:
                        word |= 1 << _word_bit(register, bool(upper), bit)
                tables[register, upper, code] = _transformed(word)
    return _as_int32(tables).to(device)


def _as_int32(words: torch.Tensor) -> torch.Tensor:
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


def _stage_k_order(device: torch.device) -> torch.Tensor:
    """Stage position p -> column k within 256 columns: lane t's columns of step j in all four"""
    p = torch.arange(256, device=device)
    s, c = p >> 4, p & 15
    lg, j, t = s >> 2, s & 3, (c >> 1) & 3
    i = (c & 1) | ((c >> 3) << 1)
    return 16 * (4 * t + j) + 4 * lg + i


def _pack_words(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """uint8 codes [R, K / 2], 2 per byte, into stored words [rb16][k16][lane]."""
    R, K = rows.numel(), codes.shape[1] * 2
    device = codes.device
    nibbles = torch.stack((codes & 0xF, codes >> 4), -1).reshape(-1, K // 256, 256)
    nibbles = nibbles.index_select(2, _stage_k_order(device)).reshape(-1, K)
    nibbles = nibbles.index_select(0, rows).to(torch.int64)
    # rb, h, g, w, c, s, q, t, e -> rb, w, c, g, t, s, h, q, e
    n = nibbles.view(R // 16, 2, 8, 8, 8, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8)
    tables = _code_tables(device)
    words = torch.zeros(n.shape[:-3], dtype=torch.int32, device=device)
    for register, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for upper in range(2):
            words ^= tables[register, upper][n[..., h, q, upper]]
    # rb, w, c, g, t, s -> rb, (w, c, s), (g, t)
    return words.permute(0, 1, 2, 5, 3, 4).reshape(R // 16, 256, 32)


def _pack_scales(scales: torch.Tensor) -> torch.Tensor:
    """[..., 128 threads, 8 scale bytes] -> [..., 768]: plane W, then plane H."""
    lead = scales.shape[:-2]
    v = scales.to(torch.int32) - 0x40
    v6, v7 = v[..., 6], v[..., 7]
    low = (v6 & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3)
    plane_w = torch.stack([(v[..., n] << 2) | low[n] for n in range(4)], -1)
    plane_h = torch.stack([(v[..., 4 + n] << 2) | low[4 + n] for n in range(2)], -1)
    return torch.cat(
        (
            plane_w.to(torch.uint8).reshape(*lead, 512),
            plane_h.to(torch.uint8).reshape(*lead, 256),
        ),
        -1,
    )


def _pack_expert(
    codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """One expert's matrix -> bytes [256-row unit][stage][warpgroup][8960]."""
    units = rows.numel() // 256
    words = _pack_words(codes, rows)
    # rb16 = (q, warp), k16 step = (stage, group, j)
    words = words.view(units, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5)
    words = words.contiguous().view(torch.uint8).view(units, 16, 4, 8192)
    # one byte per row per 16 K -> unit, stage, q, warp, g, t, j, h
    s = scales.index_select(0, rows).view(units, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).reshape(units, 16, 4, 128, 8)
    return torch.cat((words, _pack_scales(s)), dim=3).reshape(-1)


def _gate_up_rows(device: torch.device) -> torch.Tensor:
    """Row order of [gate; up]: units of 8 gate + 8 up rows, whose columns of the"""
    position = torch.arange(HIDDEN, device=device)
    column = (position >> 8) * 256 + _stage_k_order(device)[position & 255]
    return torch.stack((column.view(-1, 8), HIDDEN + column.view(-1, 8)), 1).reshape(-1)


def pack_experts(
    codes: torch.Tensor, scales: torch.Tensor, gate_up: bool
) -> torch.Tensor:
    """uint8 codes [E, R, K / 2] and E4M3 scales [E, R, K / 16] -> stage bytes."""
    device = codes.device
    rows = _gate_up_rows(device) if gate_up else torch.arange(HIDDEN, device=device)
    scale_bytes = scales.view(torch.uint8)
    return torch.cat(
        [_pack_expert(codes[e], scale_bytes[e], rows) for e in range(codes.shape[0])]
    )


def scales_fit(*scales: torch.Tensor) -> bool:
    """Every scale byte fits the 6-bit stage format."""
    for scale in scales:
        b = scale.contiguous().view(torch.uint8)
        if bool(((b < _SCALE_MIN) | (b > _SCALE_MAX)).any()):
            return False
    return True


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_wgmma_moe",
        cuda_files=["moe/muse_spark_wgmma_moe.cuh"],
        cuda_wrappers=[("run", "muse_spark_wgmma_moe")],
    )


@cache_once
def _jit_module_pf() -> Module:
    """The route-path build: 128-token jobs and 640 threads (MOE_PF in the CUDA source)."""
    return load_jit(
        "muse_spark_wgmma_moe_pf",
        cuda_files=["moe/muse_spark_wgmma_moe.cuh"],
        cuda_wrappers=[("run", "muse_spark_wgmma_moe_pf")],
        extra_cuda_cflags=["-DMOE_PF=1"],
    )


@cache_once
def _jit_module_small(max_ntiles: int) -> Module:
    """Token-launch build for M <= 8 * max_ntiles (MOE_MAXNT): the other n-tile bodies compiled out."""
    return load_jit(
        f"muse_spark_wgmma_moe_n{max_ntiles}",
        cuda_files=["moe/muse_spark_wgmma_moe.cuh"],
        cuda_wrappers=[("run", f"muse_spark_wgmma_moe_n{max_ntiles}")],
        extra_cuda_cflags=[f"-DMOE_MAXNT={max_ntiles}"],
    )


# The small-batch builds (n-tile bound, M limit), set once by build_wgmma_moe; empty: generic only.
_small_builds: tuple = ()


def _prepare_small_builds() -> tuple:
    try:
        for n in (1, 4):
            _jit_module_small(n)
        built = True
    except Exception:
        logger.exception("Muse Spark small-batch expert kernels failed to build; the generic build serves")
        built = False
    return ((1, 8), (4, 32)) if _all_ranks_agree(built) else ()


def _token_module(m: int) -> Module:
    for n, limit in _small_builds:
        if m <= limit:
            return _jit_module_small(n)
    return _jit_module()

# Whether route launches (prefill) take the PF build; set once by build_wgmma_moe.
_use_pf_build: Optional[bool] = None
# PF route launches after a layer's first run their routing and x gather before the PDL wait.
_pf_overlap = True


def _prepare_pf_build() -> bool:
    try:
        _jit_module_pf()
        built = True
    except Exception:
        logger.exception("Muse Spark PF expert kernel failed to build; route launches keep the decode build")
        built = False
    # Same output bits either way; agreement keeps every rank on one launch shape.
    return _all_ranks_agree(built)


@cache_once
def _scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(x rows [xA slot 0 | xB | xA slot 1], y rows, flags), shared by all layers."""
    return (
        torch.empty(3 * _X_ROWS * HIDDEN, dtype=torch.bfloat16, device=device),
        torch.empty(_ENTRIES * HIDDEN, dtype=torch.float32, device=device),
        torch.zeros(_NUM_FLAGS, dtype=torch.int32, device=device),
    )


_SORT_BLOCK = 256
_SORT_BINS = 64
_ROUTE_SLICE = 16384


@triton.jit
def _route_key(ids_ptr, offs, mask, lo, nloc, NONLOCAL: tl.constexpr, key_ptr, TABLE: tl.constexpr):
    """An entry's local slot, or NONLOCAL. TABLE: slot per global expert from the balance plan."""
    if TABLE:
        g = tl.load(ids_ptr + offs, mask=mask, other=-1)
        return tl.where(mask & (g >= 0), tl.load(key_ptr + g, mask=mask & (g >= 0), other=NONLOCAL), NONLOCAL)
    e = tl.load(ids_ptr + offs, mask=mask, other=-1) - lo
    return tl.where(mask & (e >= 0) & (e < nloc), e, NONLOCAL)


@triton.jit
def _route_hist_kernel(ids_ptr, hist_ptr, lo, nloc, E, key_ptr, NONLOCAL: tl.constexpr,
                       BLOCK: tl.constexpr, BINS: tl.constexpr, TABLE: tl.constexpr):
    """hist[block, key]: entries of each key in this block (padding counts as no key)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < E
    key = tl.where(mask, _route_key(ids_ptr, offs, mask, lo, nloc, NONLOCAL, key_ptr, TABLE), BINS)
    hit = (key[:, None] == tl.arange(0, BINS)[None, :]).to(tl.int32)
    tl.store(hist_ptr + pid * BINS + tl.arange(0, BINS), tl.sum(hit, axis=0))


@triton.jit
def _route_scan_kernel(hist_ptr, base_ptr, NBLK, NBLK_P2: tl.constexpr, BINS: tl.constexpr):
    """base[block, key] = entries of smaller keys + entries of this key in earlier blocks."""
    rows = tl.arange(0, NBLK_P2)
    cols = tl.arange(0, BINS)
    m = rows[:, None] < NBLK
    h = tl.load(hist_ptr + rows[:, None] * BINS + cols[None, :], mask=m, other=0)
    within = tl.cumsum(h, axis=0) - h
    totals = tl.sum(h, axis=0)
    key_base = tl.cumsum(totals, axis=0) - totals
    tl.store(base_ptr + rows[:, None] * BINS + cols[None, :], within + key_base[None, :], mask=m)


@triton.jit
def _route_scatter_kernel(ids_ptr, w_ptr, base_ptr, route_ids_ptr, route_w_ptr, route_tok_ptr,
                          route_of_ptr, lo, nloc, E, key_ptr, K: tl.constexpr, NONLOCAL: tl.constexpr,
                          BLOCK: tl.constexpr, BINS: tl.constexpr, TABLE: tl.constexpr):
    """Stable scatter: an entry's position is its key's base plus its rank among the"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < E
    key = _route_key(ids_ptr, offs, mask, lo, nloc, NONLOCAL, key_ptr, TABLE)
    hit = (key[:, None] == tl.arange(0, BINS)[None, :]).to(tl.int32)
    rank = tl.sum(tl.cumsum(hit, axis=0) * hit, axis=1) - 1
    pos = tl.load(base_ptr + pid * BINS + key, mask=mask, other=0) + rank
    local = key < NONLOCAL
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    # The kernel takes slot = id - lo; without a table key + lo is the expert id itself.
    tl.store(route_ids_ptr + pos, tl.where(local, key + lo, -1), mask=mask)
    tl.store(route_w_ptr + pos, tl.where(local, w, 0.0), mask=mask)
    tl.store(route_tok_ptr + pos, offs // K, mask=mask)
    tl.store(route_of_ptr + offs, tl.where(local, pos, -1), mask=mask)


# Expert balancing (gathered SP prefill): every rank plans the same swaps of a hot expert on the busiest
_BALANCE_SLOTS = 8
_BALANCE_MIN_TOKENS = 4096
_BALANCE_SWAPS = 16
_BALANCE_EXPERT_COST = 64
_BALANCE_MIN_GAIN = 512
_BALANCE_PLAN_WARPS = 1


@triton.jit
def _balance_count_kernel(ids_ptr, counts_ptr, E, BLOCK: tl.constexpr):
    """counts[g] += entries of global expert g in this block (counts zeroed before)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < E
    h = tl.histogram(tl.where(m, tl.load(ids_ptr + offs, mask=m, other=0), 0), 256)
    h = h - tl.where(tl.arange(0, 256) == 0, BLOCK - tl.sum(m.to(tl.int32), axis=0), 0)  # padding counted as 0
    tl.atomic_add(counts_ptr + tl.arange(0, 256), h)


@triton.jit
def _balance_plan_kernel(counts_ptr, gs_a_ptr, gs_b_ptr, key_ptr, stg_ptr, slot_gs_a_ptr, slot_gs_b_ptr,
                         push_rank_ptr, push_k_ptr, me, SWAPS: tl.constexpr, SLOTS: tl.constexpr,
                         COST: tl.constexpr, MIN_GAIN: tl.constexpr, NONLOCAL: tl.constexpr):
    """One program. counts: tokens per global expert (256 = 8 ranks x 32). Outputs for rank ``me``:"""
    R = tl.arange(0, 8)[:, None]
    S = tl.arange(0, 32)[None, :]
    pos = R * 32 + S
    cnt = tl.load(counts_ptr + pos)
    w = cnt + tl.where(cnt > 0, COST, 0)
    cur = pos  # expert at each (rank, slot)
    moved = tl.zeros([8, 32], dtype=tl.int32)
    i = 0
    go = True
    while go:
        load = tl.sum(w, axis=1)
        hi = tl.argmax(load, axis=0)
        lo = tl.argmin(load, axis=0)
        gap = tl.max(load, axis=0) - tl.min(load, axis=0)
        n_moved = tl.sum(moved, axis=1)
        room = (tl.sum(tl.where(tl.arange(0, 8) == hi, n_moved, 0), axis=0) < SLOTS) & (
            tl.sum(tl.where(tl.arange(0, 8) == lo, n_moved, 0), axis=0) < SLOTS)
        wa = tl.sum(tl.where(R == hi, w, 0), axis=0)  # [32] the busy rank's slots
        wb = tl.sum(tl.where(R == lo, w, 0), axis=0)
        fa = tl.sum(tl.where(R == hi, moved, 0), axis=0) == 0
        fb = tl.sum(tl.where(R == lo, moved, 0), axis=0) == 0
        d = wa[:, None] - wb[None, :]
        ok = (d > 0) & (d < gap) & fa[:, None] & fb[None, :]
        gain = tl.where(ok, tl.minimum(d, gap - d), -1)
        g_best = tl.max(tl.max(gain, axis=1), axis=0)
        # first (row-major) pair with the best gain; explicit indices (no reshape: it may reorder)
        lin = tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :]
        best = tl.min(tl.min(tl.where(gain == g_best, lin, 1 << 20), axis=1), axis=0)
        do = room & (g_best >= MIN_GAIN)
        sa = best // 32
        sb = best % 32
        at_a = (R == hi) & (S == sa) & do
        at_b = (R == lo) & (S == sb) & do
        w_a = tl.sum(tl.sum(tl.where(at_a, w, 0), axis=1), axis=0)
        w_b = tl.sum(tl.sum(tl.where(at_b, w, 0), axis=1), axis=0)
        e_a = tl.sum(tl.sum(tl.where(at_a, cur, 0), axis=1), axis=0)
        e_b = tl.sum(tl.sum(tl.where(at_b, cur, 0), axis=1), axis=0)
        w = tl.where(at_a, w_b, tl.where(at_b, w_a, w))
        cur = tl.where(at_a, e_b, tl.where(at_b, e_a, cur))
        moved = tl.where(at_a | at_b, 1, moved)
        i += 1
        go = do & (i < SWAPS)
    k = tl.cumsum(moved, axis=1) - moved
    stg = tl.where(moved == 1, k, -1)
    mine = R == me
    stg_me = tl.sum(tl.where(mine, stg, 0), axis=0)  # [32]
    cur_me = tl.sum(tl.where(mine, cur, 0), axis=0)
    tl.store(stg_ptr + tl.arange(0, 32), stg_me)
    tl.store(slot_gs_a_ptr + tl.arange(0, 32), tl.load(gs_a_ptr + cur_me))
    tl.store(slot_gs_b_ptr + tl.arange(0, 32), tl.load(gs_b_ptr + cur_me))
    G = tl.arange(0, 256)
    hit = cur_me[None, :] == G[:, None]  # [256, 32]
    key = tl.sum(tl.where(hit, tl.arange(0, 32)[None, :], 0), axis=1)
    tl.store(key_ptr + G, tl.where(tl.max(hit.to(tl.int32), axis=1) > 0, key, NONLOCAL))
    # own expert me * 32 + j: the rank and staging copy now holding it
    own = me * 32 + tl.arange(0, 32)
    dst = tl.full([32], -1, tl.int32)
    dk = tl.zeros([32], dtype=tl.int32)
    for r in tl.static_range(8):
        row = tl.sum(tl.where(R == r, cur, 0), axis=0)  # [32] experts on rank r
        row_stg = tl.sum(tl.where(R == r, stg, 0), axis=0)
        at = row[None, :] == own[:, None]  # [32 own, 32 slots]
        found = tl.max(at.to(tl.int32), axis=1) > 0
        dst = tl.where(found, r, dst)
        dk = tl.where(found, tl.sum(tl.where(at, row_stg[None, :], 0), axis=1), dk)
    tl.store(push_rank_ptr + tl.arange(0, 32), tl.where(dst == me, -1, dst))
    tl.store(push_k_ptr + tl.arange(0, 32), dk)


@triton.jit
def _balance_push_kernel(src_ptr, push_rank_ptr, push_k_ptr, d0, d1, d2, d3, d4, d5, d6, d7,
                         UNIT: tl.constexpr, BLOCK: tl.constexpr):
    """Copy own expert j (UNIT int64 words) into staging copy push_k[j] of rank push_rank[j]."""
    j = tl.program_id(0)
    t = tl.load(push_rank_ptr + j)
    if t >= 0:
        k = tl.load(push_k_ptr + j).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < UNIT
        v = tl.load(src_ptr + j.to(tl.int64) * UNIT + offs, mask=m)
        o = k * UNIT + offs
        if t == 0:
            tl.store(d0 + o, v, mask=m)
        if t == 1:
            tl.store(d1 + o, v, mask=m)
        if t == 2:
            tl.store(d2 + o, v, mask=m)
        if t == 3:
            tl.store(d3 + o, v, mask=m)
        if t == 4:
            tl.store(d4 + o, v, mask=m)
        if t == 5:
            tl.store(d5 + o, v, mask=m)
        if t == 6:
            tl.store(d6 + o, v, mask=m)
        if t == 7:
            tl.store(d7 + o, v, mask=m)


class _ExpertBalance:
    """Staging copies in symmetric memory (every rank can write every rank's), and the barrier that"""

    def __init__(self, unit_a: int, unit_b: int, device: torch.device) -> None:
        import torch.distributed._symmetric_memory as symm_mem

        from sglang.srt.runtime_context import get_parallel

        group = get_parallel().tp_group
        self.rank, self.world = group.rank_in_group, group.world_size
        self.unit_a, self.unit_b = unit_a, unit_b
        nbytes = _BALANCE_SLOTS * (unit_a + unit_b)
        self.buf = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
        self.handle = symm_mem.rendezvous(self.buf, group.device_group.group_name)
        split = _BALANCE_SLOTS * unit_a

        def view(r, off, n):
            return self.handle.get_buffer(r, (n // 8,), torch.int64, off // 8)

        self.peers_a = [view(r, 0, split) for r in range(self.world)]
        self.peers_b = [view(r, split, nbytes - split) for r in range(self.world)]
        self.stage_a, self.stage_b = self.buf[:split], self.buf[split:]
        z = lambda n, dt: torch.empty(n, dtype=dt, device=device)  # noqa: E731
        self.key, self.stg, self.push_rank, self.push_k = (z(256, torch.int32), z(32, torch.int32),
                                                           z(32, torch.int32), z(32, torch.int32))
        self.gs_a, self.gs_b = z(32, torch.float32), z(32, torch.float32)
        self.side = torch.cuda.Stream()

    def plan_and_push(self, layer: "MuseSparkWgmmaMoe", ids: torch.Tensor) -> None:
        flat = ids.view(-1)
        counts = torch.zeros(256, dtype=torch.int32, device=ids.device)
        _balance_count_kernel[(triton.cdiv(flat.numel(), 4096),)](flat, counts, flat.numel(), BLOCK=4096, num_warps=8)
        _balance_plan_kernel[(1,)](counts, layer.all_gate_up_global, layer.all_down_global, self.key, self.stg,
                                   self.gs_a, self.gs_b, self.push_rank, self.push_k, self.rank,
                                   SWAPS=_BALANCE_SWAPS, SLOTS=_BALANCE_SLOTS, COST=_BALANCE_EXPERT_COST,
                                   MIN_GAIN=_BALANCE_MIN_GAIN, NONLOCAL=MAX_LOCAL_EXPERTS, num_warps=_BALANCE_PLAN_WARPS)
        for src, peers, unit in ((layer.gate_up, self.peers_a, self.unit_a), (layer.down, self.peers_b, self.unit_b)):
            words, block = unit // 8, 8192
            _balance_push_kernel[(32, triton.cdiv(words, block))](
                src.view(torch.int64), self.push_rank, self.push_k, *peers, UNIT=words, BLOCK=block, num_warps=8)
        self.handle.barrier(channel=0)


_balance: Optional[_ExpertBalance] = None


@triton.jit
def _sum_routes_kernel(
    routes_ptr, route_of_ptr, w_ptr, s_ptr, out_ptr, eps,
    BLOCK: tl.constexpr, K: tl.constexpr,
):
    """Stock's finalize (muse_spark_post_expert_finalize_triton, weight first) over the token's"""
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    w = tl.load(w_ptr + offs).to(tl.float32)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(K):
        route = tl.load(route_of_ptr + tok * K + k).to(tl.int64)
        if route >= 0:
            x = tl.load(routes_ptr + route * BLOCK + offs).to(tl.float32)
            y = x * w
            var = tl.sum(y * y, axis=0) / BLOCK
            y = y * tl.rsqrt(var + eps)
            s = tl.load(s_ptr + tok * K + k).to(tl.float32)
            product = y * s
            acc += product
    tl.store(out_ptr + tok * BLOCK + offs, acc.to(out_ptr.dtype.element_ty))


def unsupported_reason(layer: torch.nn.Module) -> Optional[str]:
    """Why ``layer`` must stay on Marlin, or None. Needs the checkpoint tensors."""
    from sglang.srt.utils.common import get_device_capability, is_cuda

    if not is_cuda() or get_device_capability() != (9, 0):
        return "the kernel is Hopper only"
    if layer.num_local_experts > MAX_LOCAL_EXPERTS:
        return f"more than {MAX_LOCAL_EXPERTS} local experts"
    if (layer.hidden_size, layer.intermediate_size_per_partition) != (HIDDEN, HIDDEN):
        return f"expert sizes other than {HIDDEN}"
    if layer.top_k != TOP_K or not layer.moe_runner_config.is_gated:
        return f"needs a gated MoE with {TOP_K} routes per token"
    if layer.quant_config.group_size != 16:
        return "needs one scale per 16 weights"
    if not scales_fit(layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale):
        return "scales outside the 6-bit stage format"
    return None


def _global_scales(scales: torch.Tensor) -> torch.Tensor:
    """FP32, padded to the size the kernel always loads."""
    pad = (0, MAX_LOCAL_EXPERTS - scales.shape[0])
    return torch.nn.functional.pad(scales.to(torch.float32), pad).contiguous()


class MuseSparkWgmmaMoe(torch.nn.Module):
    """Repacked experts of one layer (non-persistent buffers) and the launch over them."""

    def __init__(self, layer: torch.nn.Module) -> None:
        super().__init__()
        self.local_expert_offset = layer.local_expert_offset
        self.num_local_experts = layer.num_local_experts
        gate_up_global = layer.gate_up_proj_weight_scale_2
        if gate_up_global.dim() == 2:
            # One global scale, the gate's, as on Marlin: the post-expert RMS
            gate_up_global = gate_up_global[:, 0]
        gate_up_scale = layer.gate_up_proj_weight_scale
        gate_up = pack_experts(layer.gate_up_proj, gate_up_scale, True)
        down = pack_experts(layer.down_proj, layer.down_proj_weight_scale, False)
        for name, tensor in (
            ("gate_up", gate_up),
            ("down", down),
            ("gate_up_global", _global_scales(gate_up_global)),
            ("down_global", _global_scales(layer.down_proj_weight_scale_2)),
        ):
            self.register_buffer(name, tensor, persistent=False)
        self.all_gate_up_global: Optional[torch.Tensor] = None  # [256] every rank's, for balancing
        self.all_down_global: Optional[torch.Tensor] = None
        self._planned: Optional[torch.cuda.Event] = None
        self.out_buf = None

    def _balances(self, M: int) -> bool:
        """Same answer on every rank: gathered SP prefill tokens (identical ids everywhere), eager."""
        from sglang.srt.runtime_context import get_forward

        return (_balance is not None and bool(_use_pf_build) and M >= _BALANCE_MIN_TOKENS
                and self.all_gate_up_global is not None and get_forward().sp_active
                and not torch.cuda.is_current_stream_capturing())

    def prebalance(self, ids: torch.Tensor, gather):
        """Issue the x all-gather (gather()) first, then plan and push from the gathered ids on a side"""
        if not self._balances(ids.shape[0]):
            return gather()
        side, ids_ready = _balance.side, torch.cuda.Event()
        ids_ready.record()
        x = gather()
        side.wait_event(ids_ready)
        with torch.cuda.stream(side):
            _balance.plan_and_push(self, ids)
            self._planned = torch.cuda.Event()
            self._planned.record(side)
        ids.record_stream(side)
        return x

    def _launch(self, x, ids, weights, out, norm_weight, norm_eps, route_tok=None, ar=None, bal=None) -> None:
        x_rows, y_rows, flags = _scratch(x.device)
        ar_args = ar.kernel_args(x.shape[0]) if ar is not None else (flags, flags, 0, 0, 0)
        route_rows = route_tok is not None
        overlap = route_rows and _use_pf_build and _pf_overlap
        if route_rows and _use_pf_build:
            run = _jit_module_pf().run
        else:
            run = _jit_module().run if route_rows else None
        per_row = TOP_K if route_rows else 1
        for launch, start in enumerate(range(0, ids.shape[0], MAX_TOKENS)):
            end = start + MAX_TOKENS
            (run or _token_module(min(end, ids.shape[0]) - start).run)(
                self.gate_up,
                self.down,
                bal.gs_a if bal is not None else self.gate_up_global,
                bal.gs_b if bal is not None else self.down_global,
                norm_weight,
                x_rows,
                y_rows,
                flags,
                # Route rows index all of x through route_tok.
                x if route_rows else x[start:end],
                ids[start:end],
                weights[start:end],
                out[start * per_row : end * per_row],
                route_tok[start * TOP_K : end * TOP_K] if route_rows else ids,
                self.local_expert_offset,
                self.num_local_experts,
                norm_eps,
                route_rows,
                *ar_args,
                launch & 1 if overlap else 0,
                overlap and launch > 0,
                *((bal.stage_a, bal.stage_b, bal.stg, True) if bal is not None else (flags, flags, flags, False)),
            )

    def _sort_routes(self, ids, weights, key_of=None):
        """Entries sorted by local expert, non-local last, stable: route ids (-1 if not"""
        flat_ids, flat_w = ids.view(-1), weights.view(-1)
        entries, device = flat_ids.numel(), ids.device
        nblk = triton.cdiv(entries, _SORT_BLOCK)
        hist = torch.empty((nblk, _SORT_BINS), dtype=torch.int32, device=device)
        base = torch.empty_like(hist)
        route_ids = torch.empty(entries, dtype=torch.int32, device=device)
        route_w = torch.empty(entries, dtype=torch.float32, device=device)
        route_tok = torch.empty(entries, dtype=torch.int32, device=device)
        route_of = torch.empty(entries, dtype=torch.int32, device=device)
        args = dict(lo=self.local_expert_offset, nloc=self.num_local_experts, E=entries,
                    key_ptr=key_of if key_of is not None else ids, TABLE=key_of is not None)
        _route_hist_kernel[(nblk,)](flat_ids, hist, **args, NONLOCAL=MAX_LOCAL_EXPERTS,
                                    BLOCK=_SORT_BLOCK, BINS=_SORT_BINS)
        _route_scan_kernel[(1,)](hist, base, nblk, NBLK_P2=triton.next_power_of_2(nblk),
                                 BINS=_SORT_BINS, num_warps=8)
        _route_scatter_kernel[(nblk,)](flat_ids, flat_w, base, route_ids, route_w, route_tok,
                                       route_of, **args, K=TOP_K, NONLOCAL=MAX_LOCAL_EXPERTS,
                                       BLOCK=_SORT_BLOCK, BINS=_SORT_BINS)
        return route_ids, route_w, route_tok, route_of

    def _forward_routes(self, x, ids, weights, norm_weight, norm_eps) -> torch.Tensor:
        """Run every local route as its own row, in expert order (the BF16 expert output, as Marlin's"""
        M = x.shape[0]
        bal, ready = None, self._planned
        self._planned = None
        if ready is not None:
            bal = _balance
            torch.cuda.current_stream().wait_event(ready)
        elif self._balances(M):
            bal = _balance
            bal.plan_and_push(self, ids)
        ob = self.out_buf
        out = ob if ob is not None and ob.shape == x.shape and ob.dtype == x.dtype else torch.empty_like(x)
        # [slice * TOP_K, HIDDEN] BF16, reused by every slice; only rows of local routes are written and read.
        rows = torch.empty((min(M, _ROUTE_SLICE) * TOP_K, HIDDEN), dtype=x.dtype, device=x.device)
        # Token slices of at most _ROUTE_SLICE (chunks above 16384): the sort's scan tile and route_out
        for s0 in range(0, M, _ROUTE_SLICE):
            s1 = min(s0 + _ROUTE_SLICE, M)
            xs, ids_s, w_s, n = x[s0:s1], ids[s0:s1], weights[s0:s1], s1 - s0
            route_ids, route_w, route_tok, route_of = self._sort_routes(ids_s, w_s, bal.key if bal else None)
            route_out = rows[: n * TOP_K]
            self._launch(
                xs, route_ids.view(n, TOP_K), route_w.view(n, TOP_K), route_out,
                norm_weight, norm_eps, route_tok, bal=bal,
            )
            # num_warps and num_stages as stock's finalize launch at this hidden size.
            _sum_routes_kernel[(n,)](
                route_out, route_of, norm_weight.contiguous(), w_s, out[s0:s1], norm_eps,
                BLOCK=HIDDEN, K=TOP_K, num_warps=8, num_stages=2,
            )
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_scores: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        ar: Optional["HopperMoeAllReduce"] = None,
    ) -> torch.Tensor:
        """Experts, post-expert norm and top-k sum: [M, HIDDEN] -> [M, HIDDEN]; with ``ar``, also"""
        x = hidden_states.to(torch.bfloat16).contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        weights = topk_scores.to(torch.float32).contiguous()
        # Same path eager and under graph capture: prefill graphs capture up to
        if x.shape[0] > MAX_TOKENS:
            assert ar is None, "the fused all-reduce takes token rows only"
            out = self._forward_routes(x, ids, weights, norm_weight, norm_eps)
        else:
            if ids.data_ptr() & 15:  # the kernel loads ids 16 B at a time
                ids = ids.clone()
            out = torch.empty_like(x)
            self._launch(x, ids, weights, out, norm_weight, norm_eps, ar=ar)
        return out.to(hidden_states.dtype)


class HopperMoeAllReduce:
    """The MoE output's TP all-reduce, done inside the kernel's final pass on custom all-reduce v2's"""

    def __init__(self, comm) -> None:
        self.comm = comm
        self.rank = comm.rank

    @staticmethod
    def supported(comm) -> bool:
        return (
            comm is not None
            and not comm.disabled
            and comm.world_size == TOP_K  # AR_WORLD in the kernel: 8 ranks
        )

    def mode(self, num_tokens: int) -> int:
        """1: one-shot push, where the communicator would pick it. 2: the kernel's"""
        nbytes = num_tokens * HIDDEN * 2
        if not 0 < num_tokens <= MAX_TOKENS:
            return 0
        if nbytes <= self.comm.max_push_size and self.comm.uses_one_shot_push(nbytes):
            return 1
        if (
            2 * nbytes // TOP_K <= self.comm.max_push_size
            and self.comm.should_custom_ar(
                torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device="meta")
            )
            and not self._stock_uses_multicast(nbytes)
        ):
            return 2
        return 0

    def _stock_uses_multicast(self, nbytes: int) -> bool:
        """Multicast pull sums in the switch, in an order the push kernel cannot"""
        config = self.comm._pick_config(nbytes, self.comm._can_use_graph())
        return config is not None and config.use_multicast

    def can_fuse(self, num_tokens: int) -> bool:
        return self.mode(num_tokens) != 0

    def kernel_args(self, num_tokens: int) -> tuple:
        # A CPU table the launch copies into the kernel's parameters: read each
        peers = torch.tensor(
            [w.data_ptr() for w in self.comm._push_workspaces], dtype=torch.int64
        )
        return (
            peers,
            self.comm._push_counter,
            self.comm.max_push_size,
            self.rank,
            self.mode(num_tokens),
        )


def _all_ranks_agree(ok: bool) -> bool:
    from sglang.kernels.ops.attention.muse_gated_verify import _all_ranks_agree as agree

    return agree(ok)


_logged_reasons: set[str] = set()


def build_wgmma_moe(layer: torch.nn.Module) -> Optional[MuseSparkWgmmaMoe]:
    """Repack ``layer``'s checkpoint tensors, or None to stay on Marlin."""
    reason = unsupported_reason(layer)
    if reason is None:
        try:
            _jit_module()
        except Exception as exc:  # nvcc missing, or the build failed
            reason = f"kernel build failed: {exc}"
    # Build results and per-layer scales are local, and one rank on Marlin
    if not _all_ranks_agree(reason is None) and reason is None:
        reason = "another rank cannot use the kernel"
    if reason is not None:
        if reason not in _logged_reasons:
            _logged_reasons.add(reason)
            logger.warning("Muse Spark experts stay on Marlin: %s", reason)
        return None
    global _use_pf_build, _small_builds
    if _use_pf_build is None:
        _use_pf_build = _prepare_pf_build()
        _small_builds = _prepare_small_builds()
    moe = MuseSparkWgmmaMoe(layer)
    _setup_balance(moe)
    return moe


_balance_state: Optional[bool] = None  # None: not decided yet


def _setup_balance(moe: MuseSparkWgmmaMoe) -> None:
    """Expert balancing at EP8 with 32 local experts per rank: the staging copies once (symmetric"""
    global _balance, _balance_state
    if _balance_state is False:
        return
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    if _balance_state is None:
        ok = (bool(_use_pf_build) and group.world_size == 8
              and moe.num_local_experts == MAX_LOCAL_EXPERTS
              and moe.local_expert_offset == group.rank_in_group * MAX_LOCAL_EXPERTS)
        if ok:
            try:
                _balance = _ExpertBalance(moe.gate_up.nbytes // MAX_LOCAL_EXPERTS,
                                          moe.down.nbytes // MAX_LOCAL_EXPERTS, moe.gate_up.device)
            except Exception:
                logger.exception("Muse moe balance unavailable")
                ok = False
        _balance_state = _all_ranks_agree(ok)
        if not _balance_state:
            _balance = None
            return
        logger.info("Muse moe balance on: %d staging copies per rank, route launches of >= %d tokens",
                    _BALANCE_SLOTS, _BALANCE_MIN_TOKENS)
    for name in ("gate_up_global", "down_global"):
        local = getattr(moe, name)
        every = local.new_empty(8 * MAX_LOCAL_EXPERTS)
        torch.distributed.all_gather_into_tensor(every, local.contiguous(), group=group.device_group)
        setattr(moe, "all_" + name, every)


