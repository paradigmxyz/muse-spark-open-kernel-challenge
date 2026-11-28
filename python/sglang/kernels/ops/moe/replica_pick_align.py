import torch
import triton
import triton.language as tl
from sglang.kernels.jit.utils import is_arch_support_pdl
@triton.jit
def _replica_pick_align_kernel(topk_ids_ptr, slot_ptr, local_ptr, plan_ptr, scratch_ptr, local_ids_ptr, sorted_token_ids_ptr, expert_ids_ptr,
    num_tokens_post_pad_ptr, numel, num_experts, num_local, rank, block_size,
    NP: tl.constexpr, NE: tl.constexpr, NS: tl.constexpr, NR: tl.constexpr, RANKS: tl.constexpr, COPIES: tl.constexpr, USE_GDC: tl.constexpr = False):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    offs = tl.arange(0, NP)
    mask = offs < numel
    ids = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
    routed = mask & (ids >= 0)
    safe_ids = tl.where(routed, ids, 0)
    experts = tl.arange(0, NE)
    real = experts < num_experts
    slots = tl.arange(0, NS)
    used = slots < num_local + COPIES
    rows_ptr = scratch_ptr
    slot_of_ptr = rows_ptr + num_experts
    slot_rows_ptr = slot_of_ptr + num_experts
    slot_next_ptr = slot_rows_ptr + num_local + COPIES
    tl.store(rows_ptr + experts, tl.zeros([NE], tl.int32), mask=real)
    tl.store(slot_rows_ptr + slots, tl.zeros([NS], tl.int32), mask=used)
    tl.debug_barrier()
    tl.atomic_add(rows_ptr + safe_ids, 1, mask=routed)
    tl.debug_barrier()
    rows = tl.load(rows_ptr + experts, mask=real, other=0)
    blocks = (rows + block_size - 1) // block_size
    home = tl.load(slot_ptr + experts, mask=real, other=-1) // num_local
    slot_of = tl.load(local_ptr + experts, mask=real, other=-1)
    ranks = tl.arange(0, NR)
    owned = home[None, :] == ranks[:, None]
    passes = tl.sum(tl.where(owned, blocks[None, :], 0), axis=1)
    active = tl.sum(tl.where(owned & (rows[None, :] > 0), 1, 0), axis=1)
    for s in tl.static_range(RANKS * COPIES):
        holder = s // COPIES
        is_expert = real & (experts == tl.load(plan_ptr + 2 * s))
        n = tl.sum(tl.where(is_expert, blocks, 0), axis=0)
        owner = tl.sum(tl.where(is_expert, home, 0), axis=0)
        to_holder = (ranks == holder).to(tl.int32) - (ranks == owner).to(tl.int32)
        move = (n > 0) & (tl.sum(passes * to_holder, axis=0) + n < 0) & (tl.sum(active * to_holder, axis=0) < 0)
        passes += tl.where(move, n, 0) * to_holder
        active += tl.where(move, 1, 0) * to_holder
        slot_of = tl.where(is_expert & move, tl.where(holder == rank, num_local + s % COPIES, -1), slot_of)
    here = real & (slot_of >= 0)
    tl.store(slot_of_ptr + experts, slot_of, mask=real)
    tl.store(slot_rows_ptr + tl.where(here, slot_of, 0), rows, mask=here)
    tl.debug_barrier()
    local_ids = tl.where(routed, tl.load(slot_of_ptr + safe_ids, mask=routed, other=-1), -1)
    tl.store(local_ids_ptr + offs, local_ids, mask=mask)
    slot_rows = tl.load(slot_rows_ptr + slots, mask=used, other=0)
    padded = ((slot_rows + block_size - 1) // block_size) * block_size
    end = tl.cumsum(padded, axis=0)
    total = tl.sum(padded, axis=0)
    tl.store(num_tokens_post_pad_ptr, total)
    slot_blocks = padded // block_size
    first_block = (end - padded) // block_size
    for it in range(tl.max(slot_blocks, axis=0)):
        tl.store(expert_ids_ptr + first_block + it, slots, mask=it < slot_blocks)
    tl.store(slot_next_ptr + slots, end - padded, mask=used)
    for it in range((total + NP - 1) // NP):
        fill = it * NP + offs
        tl.store(sorted_token_ids_ptr + fill, tl.full([NP], 0, tl.int32) + numel, mask=fill < total)
    tl.debug_barrier()
    mine = local_ids >= 0
    position = tl.atomic_add(slot_next_ptr + tl.where(mine, local_ids, 0), 1, mask=mine)
    tl.store(sorted_token_ids_ptr + position, offs, mask=mine)
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()
def replica_pick_align(topk_ids, expert_slot, local, plan, *, rank, block_size):
    numel, num_experts = topk_ids.numel(), expert_slot.numel()
    ranks, copies = plan.shape[:2]
    num_local = num_experts // ranks
    num_slots = num_local + copies
    max_num_toks_padded = min(numel * block_size, numel + num_slots * (block_size - 1))
    max_num_m_blks = triton.cdiv(max_num_toks_padded, block_size)
    local_ids = torch.empty_like(topk_ids)
    sorted_tok_ids = topk_ids.new_empty(max_num_toks_padded)
    expert_ids = topk_ids.new_empty(max_num_m_blks)
    num_toks_post_pad = topk_ids.new_empty(1)
    pdl_kwargs = {"USE_GDC": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    _replica_pick_align_kernel[(1,)](topk_ids, expert_slot, local, plan, topk_ids.new_empty(2 * (num_experts + num_slots)), local_ids,
        sorted_tok_ids, expert_ids, num_toks_post_pad, numel, num_experts, num_local, rank, block_size, NP=triton.next_power_of_2(max(numel, 2)),
        NE=triton.next_power_of_2(max(num_experts, 2)), NS=triton.next_power_of_2(max(num_slots, 2)), NR=triton.next_power_of_2(max(ranks, 2)),
        RANKS=ranks, COPIES=copies, num_warps=8, **pdl_kwargs)
    return local_ids, sorted_tok_ids, expert_ids, num_toks_post_pad
