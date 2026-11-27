from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

MAX_STAGE_SLOTS = 32
MAX_WORLD = 32
MAX_EXPERTS = 1024
_BIG = tl.constexpr(2**31 - 1)
_UNIT = tl.constexpr(1 << 10)
_HIST_BLOCK = 4096


@triton.jit
def _hist_kernel(ids_ptr, counts_ptr, n, E: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + offs, mask=offs < n, other=-1)
    ok = (ids >= 0) & (ids < E)
    h = tl.histogram(tl.where(ok, ids, 0), E)
    bins = tl.arange(0, E)
    h = h - tl.where(bins == 0, tl.sum((~ok).to(tl.int32), 0), 0)
    tl.atomic_add(counts_ptr + bins, h)


@triton.jit(do_not_specialize_on_alignment=["times_ptr"])
def _plan_kernel(
    counts_ptr, owner_ptr, owner_slot_ptr, local_map_ptr, stage_src_ptr, dest_ptr, replicas_ptr, times_ptr, R, E,
    num_owned, rank, world, stage_slots, job_routes, copy_jobs, EP: tl.constexpr, WP: tl.constexpr, SP: tl.constexpr,
    RP: tl.constexpr):
    e = tl.arange(0, EP)
    e_ok = e < E
    r = tl.arange(0, WP)
    r_ok = r < world
    cnt = tl.load(counts_ptr + e, mask=e_ok, other=0)
    tl.debug_barrier()
    tl.store(counts_ptr + e, tl.zeros_like(cnt), mask=e_ok)
    jobs = (cnt + job_routes - 1) // job_routes
    own = tl.load(owner_ptr + e, mask=e_ok, other=-1)
    q = tl.arange(0, RP)
    q_ok = q < R
    rep_e = tl.load(replicas_ptr + 3 * q, mask=q_ok, other=-1)
    tl.store(dest_ptr + e, tl.full([EP], -1, tl.int32), mask=e_ok)
    tl.store(local_map_ptr + e, tl.full([EP], -1, tl.int32), mask=e_ok)
    tl.debug_barrier()
    rep_ok = q_ok & (rep_e >= 0) & (rep_e < E)
    tl.atomic_max(dest_ptr + rep_e, tl.load(replicas_ptr + 3 * q + 1, mask=q_ok, other=-1), mask=rep_ok)
    tl.atomic_max(local_map_ptr + rep_e, tl.load(replicas_ptr + 3 * q + 2, mask=q_ok, other=-1), mask=rep_ok)
    tl.debug_barrier()
    hold = tl.load(dest_ptr + e, mask=e_ok, other=-1, cache_modifier=".cg")
    rslot = tl.load(local_map_ptr + e, mask=e_ok, other=-1, cache_modifier=".cg")
    dest = own
    stage = tl.full([EP], -1, tl.int32)
    free = tl.zeros([EP], tl.int32)
    took = tl.load(times_ptr + r, mask=r_ok, other=0).to(tl.int64)
    speed = (took * _UNIT // tl.maximum(tl.sum(took, 0) // world, 1)).to(tl.int32)
    speed = tl.minimum(tl.maximum(speed, 3 * _UNIT // 4), 3 * _UNIT // 2)
    copy = copy_jobs * _UNIT
    load = tl.sum(tl.where(own[None, :] == r[:, None], jobs[None, :], 0), 1) * speed
    borrowed = tl.zeros([WP], tl.int32)
    lent = tl.zeros([WP], tl.int32)
    lends = tl.zeros([WP, WP], tl.int32)
    h = hold & (WP - 1)
    h_ok = (hold >= 0) & (hold < WP)
    active = tl.full([], 1, tl.int32)
    move = 0
    while (move < world * stage_slots + R) & (active != 0):
        move += 1
        busiest, a = tl.max(tl.where(r_ok, load, -_BIG), 0, return_indices=True, return_indices_tie_break_left=True)
        lb = tl.where(r_ok & (r != a) & (borrowed < stage_slots), load, _BIG)
        least, b = tl.min(lb, 0, return_indices=True, return_indices_tie_break_left=True)
        loans = tl.sum(tl.where(r == a, lent, 0), 0) + 1
        speed_a = tl.sum(tl.where(r == a, speed, 0), 0)
        speed_b = tl.sum(tl.where(r == b, speed, 0), 0)
        links = tl.sum(tl.where(r[:, None] == a, lends, 0), 0)
        bumped = tl.max(tl.where(links != 0, load + copy, -_BIG), 0)
        cand = e_ok & (own == a) & (dest == a) & (jobs != 0)
        after = tl.maximum(tl.maximum(busiest - jobs * speed_a, least + jobs * speed_b + loans * copy), bumped)
        av = tl.where(cand & (least != _BIG) & (after < busiest), after, _BIG)
        best = tl.min(av, 0)
        at_hold = tl.where(h_ok, tl.gather(load, h, 0) + jobs * tl.gather(speed, h, 0), 0)
        after0 = tl.maximum(busiest - jobs * speed_a, at_hold)
        av0 = tl.where(cand & (hold >= 0) & (after0 < busiest), after0, _BIG)
        best0 = tl.min(av0, 0)
        u0 = (best0 <= best).to(tl.int32)
        pick = tl.argmin(tl.where(u0 != 0, av0, av), 0, tie_break_left=True)
        go = active * (tl.minimum(best, best0) != _BIG).to(tl.int32)
        jobs_pick = tl.sum(tl.where(e == pick, jobs, 0), 0)
        recv = tl.where(u0 != 0, tl.sum(tl.where(e == pick, hold, 0), 0), b)
        inc = tl.where(u0 != 0, 0, links * copy)
        delta = inc - tl.where(r == a, jobs_pick * speed, 0)
        delta += tl.where(r == recv, jobs_pick * speed + tl.where(u0 != 0, 0, loans * copy), 0)
        borrowed_b = tl.sum(tl.where(r == b, borrowed, 0), 0)
        moved = (go != 0) & (e == pick)
        copied = (go != 0) & (u0 == 0)
        load = tl.where(go != 0, load + delta, load)
        dest = tl.where(moved, recv, dest)
        stage = tl.where(moved & copied, borrowed_b, stage)
        freed = tl.sum(tl.where(e == pick, free, 0), 0) != 0
        lends = tl.where((r[:, None] == a) & (r[None, :] == b) & copied & ~freed, lends + 1, lends)
        free = tl.where(moved & (u0 != 0), 1, free)
        borrowed = tl.where(copied & (r == b), borrowed + 1, borrowed)
        lent = tl.where(copied & (r == a), loans, lent)
        active = go
    oslot = tl.load(owner_slot_ptr + e, mask=e_ok, other=0)
    here = dest == rank
    slot = tl.where(free != 0, rslot, tl.where(stage < 0, oslot, num_owned + stage))
    tl.store(local_map_ptr + e, tl.where(here, slot, -1), mask=e_ok)
    tl.store(dest_ptr + e, dest, mask=e_ok)
    sv = tl.arange(0, SP)
    src = tl.max(tl.where(here[None, :] & e_ok[None, :] & (stage[None, :] == sv[:, None]), e[None, :], -1), 1)
    tl.store(stage_src_ptr + sv, src, mask=sv < stage_slots)


def expert_offload_supported(*, num_experts: int, world: int) -> bool:
    return 1 < world <= MAX_WORLD and 0 < num_experts <= MAX_EXPERTS


def copy_jobs_per_expert(
    *, expert_bytes: int, job_flops: float, copy_bytes_per_s: float, job_flops_per_s: float) -> int:
    return math.ceil((expert_bytes / copy_bytes_per_s) / (job_flops / job_flops_per_s))


def plan_expert_loans(
    topk_ids: torch.Tensor, counts: torch.Tensor, owner: torch.Tensor, owner_slot: torch.Tensor,
    local_map: torch.Tensor, stage_src: torch.Tensor, dest: torch.Tensor, times: torch.Tensor, *, num_owned: int,
    rank: int, world: int, job_routes: int, copy_jobs: int, replicas: Optional[torch.Tensor] = None) -> None:
    num_experts, slots = owner.shape[0], stage_src.shape[0]
    tensors = (topk_ids, counts, owner, owner_slot, local_map, stage_src, dest, times)
    if any(t.dtype != torch.int32 or not t.is_cuda for t in tensors) or times.shape != (world,) or any(
        t.shape != owner.shape for t in (counts, owner_slot, local_map, dest)):
        raise ValueError("tensors")
    if not (0 < num_experts <= MAX_EXPERTS and 0 <= rank < world <= MAX_WORLD and 0 < slots <= MAX_STAGE_SLOTS):
        raise ValueError(f"{num_experts} experts, rank {rank} / {world}, {slots} slots")
    if job_routes <= 0 or copy_jobs < 0:
        raise ValueError("costs")
    n = topk_ids.numel()
    if n:
        _hist_kernel[(triton.cdiv(n, _HIST_BLOCK),)](topk_ids, counts, n, E=num_experts, BLOCK=_HIST_BLOCK, num_warps=4)
    if replicas is not None and (replicas.dtype != torch.int32 or replicas.dim() != 2 or replicas.shape[1] != 3):
        raise ValueError("replicas")
    num_replicas = 0 if replicas is None else replicas.shape[0]
    _plan_kernel[(1,)](
        counts, owner, owner_slot, local_map, stage_src, dest, owner if replicas is None else replicas, times,
        num_replicas, num_experts, num_owned, rank, world, slots, job_routes, copy_jobs,
        EP=triton.next_power_of_2(num_experts),
        WP=max(2, triton.next_power_of_2(world)), SP=max(2, triton.next_power_of_2(slots)),
        RP=max(2, triton.next_power_of_2(num_replicas)), num_warps=4)
