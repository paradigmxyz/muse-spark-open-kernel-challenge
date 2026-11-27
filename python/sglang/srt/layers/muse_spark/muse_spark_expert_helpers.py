"""Per-chunk helper experts for large Muse Spark prefill passes (EP ranks, SM90 grouped expert path).

Every rank holds all routes of a large pass, so every rank computes the same plan from the same counts: the busiest
rank's largest expert hands its last routes (in token order) to the least loaded rank, at most one helper expert per
receiver. The receiver copies that expert's packed weights from the owner's bank over P2P into a one-expert bank and
runs those routes itself; the owner drops them. Each route is still computed whole on exactly one rank.

Faster than stock because a prefill layer waits for its busiest expert rank (cost: one ~28 MB NVLink pull).
Lossless: every route keeps stock's math; only which rank's BF16 partial holds it changes (a summation-order
difference RULES-SERVING.md allows).

Each layer's bank lives in one torch symmetric-memory buffer mapped on every rank at load (legacy CUDA IPC cannot
address CUDA VMM allocations). If any rank fails, all ranks agree through the CPU group and run without helpers.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.gemm import sm90_nvfp4_moe as kernel
from sglang.srt.layers.communication.sp_collective_gemm_workspace import rendezvous_without_multicast
from sglang.srt.environ import envs
from sglang.srt.utils.common import print_info_once

logger = logging.getLogger(__name__)

# Tokens per pass below which helpers are off: below ~4K the savings (~42-71 us/layer) are within the plan and
# split kernels' own cost (~25-55 us/layer on H200).
MIN_TOKENS = 4096
# Route rows a receiver is charged per helper: hosting one costs ~0.3-0.4 ms on H200 (~2,048 grouped-kernel rows).
RECEIVER_COST_ROWS = 2048
# Smallest useful move: one 256-row tile.
MIN_MOVE_ROWS = 256

_disabled_reason: Optional[str] = None


class LayerHelpers:
    """Peer bank pointers and the owner map of one expert layer; same on every rank except `rank`."""

    def __init__(self, *, rank: int, ranks: int, table: torch.Tensor, owner: torch.Tensor,
                 slot: torch.Tensor, keep: List[torch.Tensor]) -> None:
        self.rank = rank
        self.ranks = ranks
        self.table = table  # int64 [ranks, 4]: gate, down, gate scale, down scale base addresses
        self.owner = owner  # int32 [experts]: rank that holds each global expert
        self.slot = slot  # int32 [experts]: its slot in that rank's bank
        self.keep = keep  # the symmetric buffer and its rendezvous handle; peer mappings live while these do


# The bank order the pointer table and _pull_kernel use: gate/up, down, gate scale, down scale.
_BANK_NAMES = ("_w4a16_gate", "_w4a16_down", "_w4a16_gate_scale", "_w4a16_down_scale")


def _bank(layer) -> Tuple[torch.Tensor, ...]:
    return tuple(getattr(layer, name) for name in _BANK_NAMES)


def _all_ok(ok: bool, cpu_group) -> bool:
    import torch.distributed as dist

    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
    return int(flag.item()) == 1


def _move_bank_to_symmetric(layer) -> torch.Tensor:
    """Copy the layer's bank (gate, down, gate scale, down scale) into one symmetric-memory buffer and rebind the
    layer's buffers as views of it, same dtypes and layout; returns the buffer."""
    import torch.distributed._symmetric_memory as symm_mem

    bank = _bank(layer)
    sizes = [t.numel() * t.element_size() for t in bank]
    # 16-byte aligned offsets: the kernels read the banks with vector loads.
    offsets = [0]
    for size in sizes[:-1]:
        offsets.append(offsets[-1] + (size + 15) // 16 * 16)
    total = offsets[-1] + sizes[-1]
    buffer = symm_mem.empty(total, dtype=torch.uint8, device=bank[0].device)
    for name, t, offset, size in zip(_BANK_NAMES, bank, offsets, sizes):
        view = buffer[offset:offset + size].view(t.dtype).view(t.shape)
        view.copy_(t)
        layer.register_buffer(name, view, persistent=False)
    torch.cuda.empty_cache()
    return buffer


def setup_layer(layer, *, tp_group) -> None:
    """Put this layer's bank in symmetric memory and map every rank's copy.

    Collective over the TP group, same order on every rank. Every step that can fail locally is agreed on through
    an all-reduce before the next collective, so one rank's failure turns helpers off everywhere."""
    global _disabled_reason
    layer._expert_helpers = None
    if (not envs.SGLANG_ENABLE_MUSE_SPARK_EXPERT_HELPERS.get() or tp_group is None
            or tp_group.world_size <= 1 or layer._expert_map is None or _disabled_reason is not None):
        return
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    cpu_group = tp_group.cpu_group
    rank, ranks = tp_group.rank_in_group, tp_group.world_size
    buffer, error = None, None
    try:
        if not layer._w4a16_ready:
            raise RuntimeError("layer is not on the SM90 grouped expert path")
        buffer = _move_bank_to_symmetric(layer)
    except Exception as e:  # noqa: BLE001 - any failure means no helpers
        error = f"symmetric bank failed on rank {rank}: {str(e)[:160]}"
    handle = None
    if _all_ok(error is None, cpu_group):
        try:
            # Peers pull point to point; a multicast mapping would span every layer's bank (~54 GB/rank).

            handle = rendezvous_without_multicast(buffer, tp_group.device_group.group_name)
            ptrs = [int(p) for p in handle.buffer_ptrs]
        except Exception as e:  # noqa: BLE001
            error = f"rendezvous failed on rank {rank}: {str(e)[:160]}"
    gathered = [None] * ranks
    dist.all_gather_object(gathered, (error, layer._expert_map.cpu().tolist()), group=cpu_group)
    errors = [g[0] for g in gathered if g[0] is not None]
    if errors or handle is None:
        if _disabled_reason is None:
            _disabled_reason = errors[0] if errors else "rendezvous failed"
            logger.warning("Muse expert helpers off on every rank: %s", _disabled_reason)
        return
    bank = _bank(layer)
    offsets = [t.data_ptr() - buffer.data_ptr() for t in bank]
    table = torch.tensor([[p + o for o in offsets] for p in ptrs], dtype=torch.int64)
    experts = len(gathered[0][1])
    owner = torch.full((experts,), -1, dtype=torch.int32)
    slot = torch.full((experts,), -1, dtype=torch.int32)
    for r, (_, expert_map) in enumerate(gathered):
        for e, s in enumerate(expert_map):
            if s >= 0:
                owner[e], slot[e] = r, s
    if bool((owner < 0).any()):
        return
    device = bank[0].device
    layer._expert_helpers = LayerHelpers(
        rank=rank, ranks=ranks, table=table.to(device), owner=owner.to(device), slot=slot.to(device),
        keep=[buffer, handle])


def enabled(layer, num_tokens: int) -> bool:
    return _disabled_reason is None and num_tokens >= MIN_TOKENS and layer._expert_helpers is not None


@triton.jit
def _plan_kernel(counts_ptr, owner_ptr, moves_ptr, E: tl.constexpr, R: tl.constexpr, MOVES: tl.constexpr,
                 COST, MIN_ROWS):
    e_offs = tl.arange(0, E)
    r_offs = tl.arange(0, R)
    counts = tl.load(counts_ptr + e_offs)
    owner = tl.load(owner_ptr + e_offs)
    load = tl.sum(tl.where(owner[None, :] == r_offs[:, None], counts[None, :], 0), axis=1)  # routes per rank
    left = counts  # routes each expert still has on its owner
    cut = counts  # end ordinal of each expert's not-yet-moved routes (moves take the last ones in token order)
    hosted = r_offs < 0  # ranks that already host a helper (at most one each)
    done = tl.sum(r_offs * 0, axis=0)  # set once a move no longer pays; later moves are no-ops
    # Greedy: the busiest rank's largest expert hands half the load gap (less the receiver's fixed cost) to the
    # least loaded rank that hosts nothing yet.
    for i in tl.static_range(MOVES):
        b = tl.argmax(load, axis=0)
        load_b = tl.max(load, axis=0)
        free = (r_offs != b) & (~hosted)
        t = tl.argmin(tl.where(free, load, 2147483647), axis=0)
        load_t = tl.min(tl.where(free, load, 2147483647), axis=0)
        mine = tl.where(owner == b, left, -1)
        e = tl.argmax(mine, axis=0)
        c = tl.max(mine, axis=0)
        x = tl.minimum(c, (load_b - load_t - COST) // 2)
        go = (done == 0) & (x >= MIN_ROWS) & (tl.sum(free.to(tl.int32), axis=0) > 0)
        hi = tl.sum(tl.where(e_offs == e, cut, 0), axis=0)
        x = tl.where(go, x, 0)
        cut = tl.where(e_offs == e, cut - x, cut)
        left = tl.where(e_offs == e, left - x, left)
        load = tl.where(r_offs == b, load - x, load)
        load = tl.where((r_offs == t) & go, load + x + COST, load)
        hosted = hosted | ((r_offs == t) & go)
        done = tl.where(go, done, 1)
        tl.store(moves_ptr + i * 4 + 0, tl.where(go, e, -1))
        tl.store(moves_ptr + i * 4 + 1, tl.where(go, t, -1))
        tl.store(moves_ptr + i * 4 + 2, hi - x)
        tl.store(moves_ptr + i * 4 + 3, hi)


@triton.jit
def _pull_kernel(moves_ptr, table_ptr, owner_ptr, slot_ptr, gate_dst, down_dst, gs_dst, ds_dst, rank,
                 GATE_WORDS: tl.constexpr, DOWN_WORDS: tl.constexpr, MOVES: tl.constexpr, BLOCK: tl.constexpr):
    """The receiver copies its helper expert's packed weights and scales from the owner's bank (P2P loads)."""
    pid = tl.program_id(0)
    progs = tl.num_programs(0)
    e = -1
    for m in tl.static_range(MOVES):
        t = tl.load(moves_ptr + m * 4 + 1)
        e = tl.where(t == rank, tl.load(moves_ptr + m * 4), e)
    if e >= 0:
        r = tl.load(owner_ptr + e).to(tl.int64)
        s = tl.load(slot_ptr + e).to(tl.int64)
        gate_src = tl.load(table_ptr + r * 4 + 0).to(tl.pointer_type(tl.int32)) + s * GATE_WORDS
        down_src = tl.load(table_ptr + r * 4 + 1).to(tl.pointer_type(tl.int32)) + s * DOWN_WORDS
        offs = tl.arange(0, BLOCK)
        for start in range(pid * BLOCK, GATE_WORDS, progs * BLOCK):
            tl.store(gate_dst + start + offs, tl.load(gate_src + start + offs))
        for start in range(pid * BLOCK, DOWN_WORDS, progs * BLOCK):
            tl.store(down_dst + start + offs, tl.load(down_src + start + offs))
        if pid == 0:
            gs_src = tl.load(table_ptr + r * 4 + 2).to(tl.pointer_type(tl.float32))
            ds_src = tl.load(table_ptr + r * 4 + 3).to(tl.pointer_type(tl.float32))
            tl.store(gs_dst, tl.load(gs_src + s))
            tl.store(ds_dst, tl.load(ds_src + s))


_helper_banks = {}


def _expert_bytes(layer) -> Tuple[int, int]:
    """Packed bytes of one expert's gate/up and down projections: the bank lays experts end to end."""
    experts = layer.num_local_experts
    return layer._w4a16_gate.numel() // experts, layer._w4a16_down.numel() // experts


def _helper_bank(layer, device: torch.device) -> Tuple[torch.Tensor, ...]:
    """One one-expert bank per device; layers run one at a time and share one expert size, so all layers share it."""
    index = device.index
    if index not in _helper_banks:
        gate_bytes, down_bytes = _expert_bytes(layer)
        _helper_banks[index] = (
            torch.zeros(gate_bytes, dtype=torch.uint8, device=device),
            torch.zeros(down_bytes, dtype=torch.uint8, device=device),
            torch.zeros(1, dtype=torch.float32, device=device),
            torch.zeros(1, dtype=torch.float32, device=device),
        )
    return _helper_banks[index]


def plan(topk_ids: torch.Tensor, helpers: LayerHelpers) -> torch.Tensor:
    """int32 [ranks, 4] of (expert, receiver, first ordinal, end ordinal); expert -1 marks no move. Each receiver
    hosts at most one helper, so a layer plans at most one move per EP rank."""
    experts = helpers.owner.numel()
    flat = topk_ids.reshape(-1).long()
    valid = flat >= 0
    counts = torch.zeros(experts, dtype=torch.int32, device=flat.device)
    counts.scatter_add_(0, torch.where(valid, flat, 0), valid.to(torch.int32))
    moves = torch.empty(helpers.ranks, 4, dtype=torch.int32, device=flat.device)
    _plan_kernel[(1,)](counts, helpers.owner, moves, E=experts, R=helpers.ranks, MOVES=helpers.ranks,
                       COST=RECEIVER_COST_ROWS, MIN_ROWS=MIN_MOVE_ROWS, num_warps=4)
    return moves


@triton.jit
def _count_kernel(ids_ptr, moves_ptr, counts_ptr, n, nblocks, MOVES: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + offs, mask=offs < n, other=-1)
    for m in tl.static_range(MOVES):
        e = tl.load(moves_ptr + m * 4)
        c = tl.sum(((ids == e) & (e >= 0)).to(tl.int32), axis=0)
        tl.store(counts_ptr + m * nblocks + pid, c)


@triton.jit
def _split_kernel(ids_ptr, map_ptr, moves_ptr, prefix_ptr, local_ptr, n, nblocks, rank,
                  HELPER_ID: tl.constexpr, MOVES: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    inside = offs < n
    ids = tl.load(ids_ptr + offs, mask=inside, other=-1)
    local = tl.load(map_ptr + ids + 1, mask=inside, other=-1)
    for m in tl.static_range(MOVES):
        e = tl.load(moves_ptr + m * 4)
        t = tl.load(moves_ptr + m * 4 + 1)
        lo = tl.load(moves_ptr + m * 4 + 2)
        hi = tl.load(moves_ptr + m * 4 + 3)
        match = (ids == e) & (e >= 0)
        ordinal = tl.load(prefix_ptr + m * nblocks + pid) + tl.cumsum(match.to(tl.int32), axis=0) - 1
        moved = match & (ordinal >= lo) & (ordinal < hi)
        local = tl.where(moved, tl.where(t == rank, HELPER_ID, -1), local)
    tl.store(local_ptr + offs, local, mask=inside)


_SPLIT_BLOCK = 1024


def split_routes(topk_ids: torch.Tensor, local_map: torch.Tensor, moves: torch.Tensor, rank: int) -> torch.Tensor:
    """This rank's local ids: moved routes leave their owner, and the receiver's helper routes get id 32.

    A move takes the routes of its expert whose ordinal (in flattened token-major order) is in [lo, hi)."""
    flat = topk_ids.reshape(-1)
    n = flat.numel()
    nblocks = triton.cdiv(n, _SPLIT_BLOCK)
    counts = torch.empty(moves.shape[0], nblocks, dtype=torch.int32, device=flat.device)
    _count_kernel[(nblocks,)](flat, moves, counts, n, nblocks, MOVES=moves.shape[0], BLOCK=_SPLIT_BLOCK, num_warps=4)
    prefix = (torch.cumsum(counts, dim=1, dtype=torch.int32) - counts).contiguous()
    local = torch.empty_like(flat)
    _split_kernel[(nblocks,)](flat, local_map, moves, prefix, local, n, nblocks, rank,
                              HELPER_ID=kernel.LOCAL_EXPERTS, MOVES=moves.shape[0], BLOCK=_SPLIT_BLOCK, num_warps=4)
    return local.view(topk_ids.shape)


# The pull streams ~28 MB over NVLink; 128 programs x 4,096-word blocks keep it bandwidth-bound. Arbitrary.
_PULL_PROGRAMS = 128
_PULL_BLOCK = 4096


def pull(layer, moves: torch.Tensor, helpers: LayerHelpers, device: torch.device) -> Tuple[torch.Tensor, ...]:
    bank = _helper_bank(layer, device)
    _pull_kernel[(_PULL_PROGRAMS,)](moves, helpers.table, helpers.owner, helpers.slot,
                                    bank[0].view(torch.int32), bank[1].view(torch.int32), bank[2], bank[3],
                                    helpers.rank, GATE_WORDS=bank[0].numel() // 4, DOWN_WORDS=bank[1].numel() // 4,
                                    MOVES=moves.shape[0], BLOCK=_PULL_BLOCK, num_warps=8)
    return bank


def expert_outputs(layer, x: torch.Tensor, topk_ids: torch.Tensor, bank):
    """(rows, local ids, slot rows) with this rank's helper expert, if it has one, run in the same launch."""
    helpers = layer._expert_helpers
    moves = plan(topk_ids, helpers)
    local = split_routes(topk_ids, layer._w4a16_local_map, moves, helpers.rank)
    helper_bank = pull(layer, moves, helpers, x.device)
    rows, slot_rows = kernel.expert_rows(x, local, *bank, helper=helper_bank)
    print_info_once(f"Muse expert helpers on for passes of >= {MIN_TOKENS} tokens")
    return rows, local, slot_rows


__all__ = ["setup_layer", "enabled", "expert_outputs", "plan", "split_routes", "MIN_TOKENS"]
