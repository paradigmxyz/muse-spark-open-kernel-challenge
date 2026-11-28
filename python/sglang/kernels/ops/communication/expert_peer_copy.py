from __future__ import annotations

import torch
import triton
import triton.language as tl

MAX_TENSORS = 8


@triton.jit
def _copy_kernel(
    stage_src_ptr, owner_ptr, owner_slot_ptr, peer_ptr, bytes_ptr, stages_ptr, num_tensors, stage_slots, num_experts,
    SP: tl.constexpr, BLOCK: tl.constexpr, TRIGGER: tl.constexpr):
    if TRIGGER:  # a PDL primary: the dependent waits only where it reads the stages
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    sv = tl.arange(0, SP)
    src_e = tl.load(stage_src_ptr + sv, mask=sv < stage_slots, other=-1)
    src_e = tl.where(src_e < num_experts, src_e, -1)
    n = tl.sum((src_e >= 0).to(tl.int32), 0)
    if n > 0:
        group = pid % n
        rank_of = tl.cumsum((src_e >= 0).to(tl.int32), 0) - 1
        slot = tl.max(tl.where((src_e >= 0) & (rank_of == group), sv, -1), 0)
        e = tl.max(tl.where(sv == slot, src_e, -1), 0)
        ctas = nprog // n + (group < nprog % n).to(tl.int32)
        me = pid // n
        own = tl.load(owner_ptr + e)
        oslot = tl.load(owner_slot_ptr + e).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        for t in range(num_tensors):
            nbytes = tl.load(bytes_ptr + t)
            src_at = tl.load(peer_ptr + own * num_tensors + t) + oslot * nbytes
            dst_at = tl.load(stages_ptr + t) + slot.to(tl.int64) * nbytes
            words = tl.where(nbytes % 4 == 0, nbytes // 4, 0)
            src = src_at.to(tl.pointer_type(tl.int32))
            dst = dst_at.to(tl.pointer_type(tl.int32))
            for w0 in range(me * BLOCK, words, ctas * BLOCK):
                w = w0 + offs
                m = w < words
                tl.store(dst + w, tl.load(src + w, mask=m), mask=m)
            if me == 0:
                for b0 in range(words * 4, nbytes, BLOCK):
                    b = b0 + offs
                    m = b < nbytes
                    src_b = src_at.to(tl.pointer_type(tl.uint8))
                    tl.store(dst_at.to(tl.pointer_type(tl.uint8)) + b, tl.load(src_b + b, mask=m), mask=m)


def copy_lent_experts(
    stage_src: torch.Tensor, owner: torch.Tensor, owner_slot: torch.Tensor, peer_ptr: torch.Tensor,
    expert_bytes: torch.Tensor, stage_ptrs: torch.Tensor, *, num_blocks: int, trigger: bool = False) -> None:
    num_tensors, slots = peer_ptr.shape[1], stage_src.shape[0]
    if not 0 < num_tensors <= MAX_TENSORS or num_blocks < slots or not 0 < slots <= 32:
        raise ValueError(f"{num_tensors} tensors, {slots} slots, {num_blocks} blocks")
    _copy_kernel[(num_blocks,)](
        stage_src, owner, owner_slot, peer_ptr, expert_bytes, stage_ptrs, num_tensors, slots, owner.shape[0],
        SP=max(2, triton.next_power_of_2(slots)), BLOCK=16384 if trigger else 4096, num_warps=16 if trigger else 8,
        TRIGGER=trigger)
