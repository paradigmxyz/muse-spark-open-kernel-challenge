"""SP prefill expert shipping: same moves on all ranks; helpers pull over IPC."""

import functools
import logging

import msgspec
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.layernorm.norm import rmsnorm
from sglang.kernels.ops.moe import muse_spark_fused_moe_prefill as fused_moe_prefill
from sglang.kernels.ops.moe import muse_spark_w4a16_moe as w4a16_moe
from sglang.srt.layers.moe.topk import is_power_of_two
from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import experts_of
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.srt.utils import (
    log_kernel_choice,
    multimem_all_gather,
    nvlink_peer_access,
    symmetric_buffer,
)
from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer
from sglang.srt.utils.offloader import NoopOffloader, get_offloader

logger = logging.getLogger(__name__)

FEATURE = "Expert weight shipping"
# Expert GEMMs' row tile.
BLOCK_M = tl.constexpr(64)
# Full token tile: whole-tile moves keep each row in its unshipped tile (same bits).
TILE_M = tl.constexpr(256)
# Guest call launches + weight read, in blocks (H200 SP extends: 77-108 us, 9-12).
GUEST_COST = tl.constexpr(10)
# A further guest's pull: its programs share the helper's SMs, +21 us measured (H200).
PULL_COST = tl.constexpr(3)
# Pull bytes per block (8.5 us): ~78 GB/s beside the experts call of 2-5K-token SP
# extends, which a pull can outlast (27 MiB in ~360 us, H200); longer calls hide it.
PULL_BYTES_PER_BLOCK = 660_000
MIN_MOVE = tl.constexpr(4)  # blocks a move must take off its owner
RATE_LAYERS = tl.constexpr(2)  # rates average over about this many layers
RATE_BLOCKS = tl.constexpr(128)  # fewer planned blocks: fixed costs skew the rate
GUESTS = 2  # experts a helper's one guest call runs
MOVE = tl.constexpr(8)  # plan ints per move
# Few split programs: each sums all earlier programs' histograms.
SLOTS_PER_PROGRAM = 2048
# Few: the copy runs beside the owner's SM-bound experts call.
PULL_PROGRAMS = 4
PULL_BLOCK_BYTES = 32768


@triton.jit
def _count_routed_slots(ids, hist, counts, S, E: tl.constexpr, BS: tl.constexpr):
    s = tl.program_id(0) * BS + tl.arange(0, BS)
    v = tl.load(ids + s, s < S, -1)
    h = tl.histogram(v, E, mask=v >= 0)  # -1: a row nothing reads routes nowhere
    tl.store(hist + tl.program_id(0) * E + tl.arange(0, E), h)
    tl.atomic_add(counts + tl.arange(0, E), h)


@triton.jit
def _finish(own, hosted, taken, pull):
    # A rank's own call, then its guest call once its guests' pulls have landed.
    wait = tl.maximum(own + PULL_COST * (hosted - 1), pull * hosted)
    return tl.where(hosted > 0, wait + GUEST_COST + taken, own)


@triton.jit
def _plan_moves(
    counts,
    plan,
    rates,
    clock,
    rank,
    cap,
    guests,
    pull,
    E: tl.constexpr,
    R: tl.constexpr,
    K: tl.constexpr,
):
    # K times, the rank that ends last (blocks x ns per block) gives whole tiles off the
    # end of its expert with the most rows left to the rank that takes the most blocks
    # and ends no later, up to cap guest rows. plan[MOVE j :] = move j: (expert or -1,
    # lo, end: its slots lo < n <= end by slot order n, helper, its first guest row,
    # guest index); plan[MOVE K]: this rank's guest rows.
    # clock = (start, this rank's planned blocks).
    tl.store(clock, tl.extra.cuda.globaltimer())
    e, r, i = tl.arange(0, E), tl.arange(0, R), tl.arange(0, MOVE)
    rate = tl.load(rates + r)
    rate = tl.where(tl.min(rate, 0) > 0, rate, 1.0)
    left = tl.load(counts + e)  # rows each expert's owner still runs
    home = e // (E // R)
    blocks = (left + BLOCK_M - 1) // BLOCK_M
    own = tl.sum(tl.where(home[None, :] == r[:, None], blocks[None, :], 0), 1)
    load = own
    hosted = r * 0  # moves per rank
    taken = r * 0  # guest blocks per rank
    rows = r * 0  # guest rows per rank
    tile = TILE_M // BLOCK_M
    for j in tl.static_range(K):
        t = load * rate
        owner = tl.min(tl.where(t == tl.max(t, 0), r, R), 0)
        top = tl.sum(tl.where(r == owner, load, 0), 0)
        rate_o = tl.sum(tl.where(r == owner, rate, 0.0), 0)
        key = tl.max(tl.where(home == owner, left * E + E - 1 - e, -1), 0)
        x, k = E - 1 - key % E, key // E
        kb = (k + BLOCK_M - 1) // BLOCK_M
        after = _finish(own, hosted + 1, taken, pull)
        # Tiles the owner keeps: the fewest that keep it at or above the helper.
        even = tl.maximum(top * rate_o - after * rate, 0) / (rate_o + rate)
        need = kb - even.to(tl.int32)
        tiles = (tl.maximum(need, 0) + tile - 1) // tile
        room = (tl.maximum(k - cap + rows, 0) + TILE_M - 1) // TILE_M
        tiles = tl.maximum(tiles, room)
        moved = kb - tiles * tile
        ok = (r != owner) & (hosted < guests) & (moved >= MIN_MOVE)
        most = tl.max(tl.where(ok, moved, 0), 0)
        fit = ok & (moved == most)
        low = tl.min(tl.where(fit, after * rate, float("inf")), 0)
        helper = tl.min(tl.where(fit & (after * rate == low), r, R), 0)
        to = r == helper
        lo = tl.sum(tl.where(to, tiles, 0), 0) * TILE_M
        x = tl.where(helper < R, x, -1)
        move = tl.where(i == 0, x, tl.where(i == 1, lo, tl.where(i == 2, k, helper)))
        move = tl.where(i == 4, tl.sum(tl.where(to, rows, 0), 0), move)
        move = tl.where(i == 5, tl.sum(tl.where(to, hosted, 0), 0), move)
        tl.store(plan + MOVE * j + i, move)
        own -= tl.where((r == owner) & (helper < R), most, 0)
        hosted += to.to(tl.int32)
        taken += tl.where(to, most, 0)
        load = _finish(own, hosted, taken, pull)
        rows += tl.where(to, k - lo, 0)
        left = tl.where(e == x, lo, left)
    tl.store(plan + MOVE * K, tl.sum(tl.where(r == rank, rows, 0), 0))
    tl.store(clock + 1, tl.sum(tl.where(r == rank, load, 0), 0).to(tl.int64))


@triton.jit
def _record_rate(clock, rates, rate_ptrs, row, rank, R: tl.constexpr):
    # Ns per planned block since the plan, averaged, into every rank's table row `row`;
    # `rates`: the row the plan read.
    took = (tl.extra.cuda.globaltimer() - tl.load(clock)).to(tl.float32)
    blocks = tl.load(clock + 1)
    sample = took / blocks.to(tl.float32)
    old = tl.load(rates + rank)
    new = tl.where(old > 0, old + (sample - old) / RATE_LAYERS, sample)
    new = tl.where(blocks < RATE_BLOCKS, old, new)
    tables = tl.load(rate_ptrs + tl.arange(0, R)).to(tl.pointer_type(tl.float32))
    tl.store(tables + row * R + rank, new)


@triton.jit
def _split_slots(
    topk_ids,
    hist,
    plan,
    own,
    guest_slots,
    guest_ids,
    S,
    rank,
    E: tl.constexpr,
    R: tl.constexpr,
    K: tl.constexpr,
    BS: tl.constexpr,
    NB: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.arange(0, NB)
    s = pid * BS + tl.arange(0, BS)
    v = tl.load(topk_ids + s, s < S, E)
    give = s < 0
    for j in tl.static_range(K):
        x, lo = tl.load(plan + MOVE * j), tl.load(plan + MOVE * j + 1)
        end, helper = tl.load(plan + MOVE * j + 2), tl.load(plan + MOVE * j + 3)
        row = tl.load(plan + MOVE * j + 4)
        if (x >= 0) & ((x // (E // R) == rank) | (helper == rank)):
            before = tl.sum(tl.load(hist + b * E + x, b < pid, 0), 0)
            n = before + tl.cumsum((v == x).to(tl.int32), 0)
            moved = (v == x) & (n > lo) & (n <= end)
            g = row + n - lo - 1
            give |= moved & (x // (E // R) == rank)
            tl.store(guest_slots + g, s, mask=moved & (helper == rank))
            index = tl.load(plan + MOVE * j + 5)
            tl.store(guest_ids + g, index, mask=moved & (helper == rank))
    # Given-away slots get an expert of the next rank: not local.
    tl.store(own + s, tl.where(give, (rank + 1) % R * (E // R), v), mask=s < S)


@triton.jit
def _pull_guest_weights(
    src,
    dst,
    plan,
    rank,
    SIZES: tl.constexpr,
    PER: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    o = tl.arange(0, BLOCK)
    for m in tl.static_range(K):
        x, index = tl.load(plan + MOVE * m), tl.load(plan + MOVE * m + 5)
        if (x >= 0) & (tl.load(plan + MOVE * m + 3) == rank):
            owner, local = x // PER, (x % PER).to(tl.int64)
            for j in tl.static_range(len(SIZES)):
                expert_ptr = tl.load(src + owner * len(SIZES) + j) + local * SIZES[j]
                a = expert_ptr.to(tl.pointer_type(tl.int8))
                b = (tl.load(dst + j) + index * SIZES[j]).to(tl.pointer_type(tl.int8))
                if SIZES[j] % 16 == 0:
                    a = tl.multiple_of(a, 16)
                    b = tl.multiple_of(b, 16)
                start = tl.program_id(0) * BLOCK
                for c in range(start, SIZES[j], tl.num_programs(0) * BLOCK):
                    mask = c + o < SIZES[j]
                    tl.store(b + c + o, tl.load(a + c + o, mask), mask)


class Bf16Bank(msgspec.Struct, frozen=True):
    """A rank's BF16 experts: w13 [E, 2I, H] ([gate; up]), w2 [E, H, I]."""

    w13: torch.Tensor
    w2: torch.Tensor
    num_experts: int
    local_start: int
    expert_tensors = w4a16_moe.W4A16Experts.expert_tensors


class GuestSlot:
    def __init__(self, experts, rank: int, world_size: int, guests: int = GUESTS):
        # experts: a rank's W4A16Experts or Bf16Bank.
        guest = {
            k: torch.empty_like(t[:guests]) for k, t in experts.expert_tensors().items()
        }
        # Guests: its call's only experts; guest rows name theirs, unused rows GUESTS.
        self.experts = msgspec.structs.replace(
            experts, **guest, num_experts=guests, local_start=0
        )
        self.rank, self.guests = rank, guests
        per = experts.num_experts
        self.num_experts = per * world_size
        # Every rank but the busiest can host `guests` moves.
        self.num_moves = guests * (world_size - 1)
        self.dims = dict(E=self.num_experts, R=world_size, K=self.num_moves)
        size = MOVE.value * self.num_moves + 1
        self.plan = torch.full((size,), -1, dtype=torch.int32, device="cuda")
        self.ptrs = torch.tensor([t.data_ptr() for t in guest.values()], device="cuda")
        sizes = tuple(t[0].nbytes for t in guest.values())
        self.pull = triton.cdiv(sum(sizes), PULL_BYTES_PER_BLOCK)
        self.pull_kw = dict(SIZES=sizes, PER=per, K=self.num_moves)
        self.copy_stream = torch.cuda.Stream()
        # [layer, rank] ns per block, 0: unmeasured; recorded once shared (rate_ptrs).
        self.rates, self.rate_ptrs = torch.zeros((1, world_size), device="cuda"), None
        self.clock = torch.zeros(2, dtype=torch.int64, device="cuda")


class ExpertShip:
    """Called like one MoE layer's experts, on SP prefill's gathered tokens."""

    def __init__(self, experts: nn.Module, slot: GuestSlot, peer_ptrs: torch.Tensor, row=0):
        self.experts, self.slot, self.peer_ptrs = experts, slot, peer_ptrs
        # Records its slot.rates row; plans with the previous layer's.
        self.row, self.rates = row, slot.rates[row - 1]
        self.owner = self.inputs = None  # SP slots, set by setup_expert_ship

    def split(self, topk_ids: torch.Tensor):
        """Plans moves, starts the weight copy; returns own ids, guest slots and ids."""
        slot = self.slot
        ids = topk_ids.int().contiguous()
        n = ids.numel()
        # Moves take at most half the tokens: bounds the guest rows.
        cap = triton.cdiv(len(topk_ids), 2)
        blocks = triton.cdiv(n, SLOTS_PER_PROGRAM)
        hist = ids.new_empty((blocks, slot.num_experts))
        counts = ids.new_zeros(slot.num_experts)
        own = torch.empty_like(ids)
        guest_slots = ids.new_empty(cap)
        guest_ids = ids.new_full((cap, 1), GUESTS)  # no guest's: unused rows idle
        _count_routed_slots[(blocks,)](
            ids, hist, counts, n, E=slot.num_experts, BS=SLOTS_PER_PROGRAM
        )
        plan_args = counts, slot.plan, self.rates, slot.clock, slot.rank, cap, slot.guests
        _plan_moves[(1,)](*plan_args, slot.pull, **slot.dims, num_warps=1)
        split_args = (ids, hist, slot.plan, own, guest_slots, guest_ids, n, slot.rank)
        nb = triton.next_power_of_2(blocks)
        _split_slots[(blocks,)](*split_args, **slot.dims, BS=SLOTS_PER_PROGRAM, NB=nb)
        wide = len(topk_ids) < RATE_BLOCKS.value * BLOCK_M.value
        # Copy needs the plan, overwrites the slot the last guest call reads.
        slot.copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(slot.copy_stream):
            _pull_guest_weights[(PULL_PROGRAMS,)](
                self.peer_ptrs, slot.ptrs, slot.plan, slot.rank, **slot.pull_kw,
                BLOCK=PULL_BLOCK_BYTES << wide, num_warps=8 << wide
            )
        return own, guest_slots, guest_ids

    def __call__(self, x, scores, topk_ids, norm, owner_slots, input_slots=None):
        experts, slot = self.experts, self.slot
        own, guest_slots, guest_ids = self.split(topk_ids)
        out = experts(
            x, scores, own, norm, owner_slots=owner_slots, input_slots=input_slots
        )
        # Guest calls use forward(), not __call__: layer hooks belong to the call above.
        # Guest rows read tokens in place and write their routes' slots;
        # the owner combines with its own scores.
        # A fused guest call runs beside the own call,
        # others (buffers not sized by the guest rows) after it.
        main = torch.cuda.current_stream()
        fused = isinstance(slot.experts, w4a16_moe.W4A16Experts)
        with torch.cuda.stream(slot.copy_stream if fused else main):
            torch.cuda.current_stream().wait_stream(slot.copy_stream)
            experts.forward(
                x, scores, guest_ids, norm, guest=slot, input_slots=input_slots,
                owner_slots=(*owner_slots[:2], guest_slots),
            )
        main.wait_stream(slot.copy_stream)  # before the owner barrier
        # The owner barrier lands the rate on every rank before the next plan.
        if slot.rate_ptrs is not None:
            args = slot.clock, self.rates, slot.rate_ptrs, self.row, slot.rank
            _record_rate[(1,)](*args, R=len(slot.rate_ptrs))
        return out


@functools.cache
def _ipc_manager():
    # One per process: it keeps the opened mappings alive.
    from sglang.kernels.ops.communication.all_reduce import IPCManager

    return IPCManager()


def _export(layers, tensors, group, per):
    """This rank's CUDA IPC handles, or why it cannot ship."""
    rank = group.rank_in_group
    num_names = len(tensors) // len(layers)
    ok = (
        isinstance(get_offloader(), NoopOffloader)
        and all(
            x.num_local_experts == per and x.local_expert_offset == rank * per
            for x in layers
        )
        and all(
            t.is_contiguous()
            and len(t) == per
            and t.shape == tensors[i % num_names].shape
            and t.data_ptr() % 16 == 0
            for i, t in enumerate(tensors)
        )
    )
    reason = None if ok else "needs experts laid out by rank, without offloading"
    if not nvlink_peer_access(group, FEATURE):
        reason = reason or "no NVLink peer access"
    elif not reason and any(is_vmm_pointer(t.data_ptr()) for t in tensors):
        reason = "CUDA IPC cannot export VMM memory"
    if reason:
        return None, reason
    pairs = _ipc_manager().batch_get_handles([t.data_ptr() for t in tensors])
    return [(list(handle), int(offset)) for handle, offset in pairs], None


def setup_expert_ship(
    moes: list[nn.Module], bf16_moes: list[nn.Module], rows: int
) -> None:
    """TP collective: ``expert_ship`` on all ``moes`` (and ``bf16_moes``) or none, with
    SP slots of ``rows``; after weight processing, before KV cache sizing."""
    if get_flags().sp.auto_min_tokens <= 0:
        return
    # No NVFP4 MoE layer: no W4A16 shipping and no owner slots (they read moes[0]).
    if moes and all(moe.experts.use_w4a16 for moe in moes):
        _ship(moes, [experts_of(moe.experts) for moe in moes], GUESTS, FEATURE)
    else:
        log_kernel_choice(logger, FEATURE, "needs the W4A16 MoE kernels on every layer")
    layers = [moe.experts for moe in bf16_moes]
    banks = [
        Bf16Bank(x.gate_up_proj, x.down_proj, len(x.down_proj), x.local_expert_offset)
        for x in layers
    ]
    feature = "BF16 " + FEATURE.lower()
    if all(x.use_grouped_prefill for x in layers):
        _ship(bf16_moes, banks, 1, feature)
    else:
        log_kernel_choice(logger, feature, "needs grouped GEMM experts on every layer")
    reason = None if moes and moes[0].expert_ship else "needs " + FEATURE.lower()
    log_kernel_choice(logger, "SP MoE owner combine", reason)
    if reason:
        return
    args = rows, fused_moe_prefill.HIDDEN, get_parallel().tp_group
    owner = OwnerSlots(*args)
    reason = "needs the pooler" if moes[0].pre_expert_proj is None else None
    log_kernel_choice(logger, "SP MoE input push", reason)
    inputs = None if reason else InputSlots(*args)
    for moe in moes + bf16_moes:
        if ship := moe.expert_ship:
            ship.owner, ship.inputs = owner, inputs


def _ship(moes, banks, guests, feature):
    if not moes:
        return
    group = get_parallel().tp_group
    rank, world_size = group.rank_in_group, group.world_size
    per = banks[0].num_experts
    # All ranks agree; tl.arange needs power-of-two ranks and experts.
    if not all(map(is_power_of_two, (world_size, per * world_size))):
        reason = "needs a power-of-two number of ranks and of experts"
        log_kernel_choice(logger, feature, reason)
        return
    tensors = [t for bank in banks for t in bank.expert_tensors().values()]
    try:
        exported, reason = _export([moe.experts for moe in moes], tensors, group, per)
    except RuntimeError as err:
        # A CUDA error here must not skip the exchange below.
        exported, reason = None, f"CUDA IPC export failed: {err}"
    peers = [None] * world_size
    dist.all_gather_object(peers, (exported, reason), group=group.cpu_group)
    reasons = [f"rank {peer}: {why}" for peer, (_, why) in enumerate(peers) if why]
    if reasons:
        log_kernel_choice(logger, feature, reasons[0])
        return
    pointers = [
        [t.data_ptr() for t in tensors]
        if peer == rank
        else list(_ipc_manager().batch_open_handles(handles))
        for peer, (handles, _) in enumerate(peers)
    ]
    # [layer, rank, tensor].
    table = torch.tensor(pointers, dtype=torch.int64)
    table = table.view(world_size, len(moes), -1).transpose(0, 1).cuda()
    slot = GuestSlot(banks[0], rank, world_size, guests)
    # FP32 [layer, rank] rates in a BF16 [layer, 2 rank] symmetric buffer.
    buf, handle, slot.rate_ptrs = symmetric_buffer((len(moes), 2 * world_size), group)
    slot.rates = buf.view(torch.float32).zero_()
    handle.barrier(channel=0)  # zeroed on every rank before any rank records
    for row, (moe, peer_ptrs) in enumerate(zip(moes, table)):
        moe.expert_ship = ExpertShip(moe.experts, slot, peer_ptrs.contiguous(), row)
    log_kernel_choice(logger, feature, None)


class OwnerSlots:
    """MoE output without a reduce-scatter: W2 rows to owners' slots, one FP32 sum."""

    def __init__(self, rows: int, hidden: int, group):
        k = fused_moe_prefill.TOP_K
        self.buf, self.handle, self.bases = symmetric_buffer((rows * k, hidden), group)
        self.slots = torch.arange(rows * k, dtype=torch.int32, device="cuda").view(rows, k)
        # Every rank's route ids, by one multimem store where the node has NVLS.
        shape = (rows * group.world_size, k)
        ids, handle, _ = symmetric_buffer(shape, group, torch.int32)
        self.ids = ids if handle.multicast_ptr else None

    def applies(self, n: int) -> bool:
        """n rows/rank fit; SP's token floor keeps all experts calls (guest: half) fused."""
        return n <= self.slots.shape[0]

    def gather_ids(self, topk_ids: torch.Tensor, group) -> torch.Tensor:
        """All ranks' ids in rank order. Read until combine's barrier, before the next call."""
        return multimem_all_gather(topk_ids.contiguous(), self.ids, group)

    def combine(self, experts, topk_ids, topk_scores) -> torch.Tensor:
        """On main after the experts call: this rank's tokens' output."""
        n = topk_ids.shape[0]
        # Every rank's rows land before an owner reads them.
        self.handle.barrier(channel=0)
        inv = self.slots[:n]  # a -1 route's slot is stale: only its unread row reads it
        norm = experts._post_expert_norm_weight, experts._post_expert_norm_eps
        return fused_moe_prefill.combine(
            self.buf, inv=inv, weights=topk_scores, norm=norm, maxnreg=40
        )


class InputSlots:
    """MoE input without an all-gather: each rank writes its rows to a symmetric buffer.
    A layer's writes follow the last layer's owner barrier, after all reads."""

    def __init__(self, rows: int, hidden: int, group):
        self.rank, self.world = group.rank_in_group, group.world_size
        shape = (rows * self.world, hidden)
        self.buf, self.handle, self.bases = symmetric_buffer(shape, group)

    def applies(self, n: int) -> bool:
        # Only the fused kernel reads input slots: it takes calls from its token floor.
        return fused_moe_prefill.MIN_TOKENS <= n * self.world <= len(self.buf)

    def push(self, rows: torch.Tensor, n: int, norm) -> torch.Tensor:
        own = self.buf[self.rank * n : (self.rank + 1) * n]
        # The pre-expert norm writes straight into the own rows.
        rmsnorm(rows, norm._get_effective_weight(), own, norm.eps)
        return own

    def gathered(self, n: int) -> torch.Tensor:
        """Buffer for input_slots reads, once every rank's rows are written."""
        self.handle.barrier(channel=0)
        return self.buf[: n * self.world]
