"""Token ownership and NCCL transport for Muse's Marlin and BF16 experts.

One model-scoped workspace is shared serially across layers. Buffers have a
fixed capacity; no per-layer / per-request / per-real-length cache is retained.
Capture buckets keep stable addresses and read a mask updated before replay.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class SPForwardPlan:
    sp_active: bool
    real_M: int
    layout_M: int
    padded_M: int
    local_M: int
    rank_offset: int
    world: int
    graph_variant: str
    valid_mask: Optional[torch.Tensor] = None
    workspace: Optional["MarlinSPWorkspace"] = None


def make_sp_plan(*, enabled, is_extend, real_m, layout_m, world, rank,
                 min_tokens, max_tokens, workspace=None):
    """Host-only policy. Inputs are replicated request/config metadata.

    layout_m is a capture bucket (or exact eager length), real_m is the live
    prefix. Never use rank-local route counts or available memory to select SP.
    """
    if not 0 <= real_m <= layout_m or not 0 <= rank < world:
        raise ValueError("Invalid SP token count or rank")
    active = bool(enabled and is_extend and min_tokens <= layout_m <= max_tokens)
    padded = ((layout_m + world - 1) // world) * world if active else layout_m
    local = padded // world if active else layout_m
    return SPForwardPlan(
        active, real_m, layout_m, padded, local, rank * local if active else 0,
        world, "marlin_sp" if active else "marlin_replicated",
        workspace=workspace,
    )


class MarlinSPWorkspace:
    def __init__(self, group, max_tokens, activation_width=None):
        self.group = group
        self.capacity = ((max_tokens + group.world_size - 1) // group.world_size
                         * group.world_size)
        self.buffers = {}
        self.activation_width = activation_width
        self.mask = None
        self.row_ids = None

    def buffer(self, role, rows, width, like):
        if rows > self.capacity:
            raise ValueError("SP buffer request exceeds the configured token budget")
        # Both activation gathers are consumed serially on the main stream.
        # GEMMs finish reading attention_input before expert_input is gathered;
        # experts finish before the next attention gather. Reserve once and
        # never grow storage after capture.
        shared = (self.activation_width is not None
                  and role in ("attention_input", "expert_input"))
        if shared and width > self.activation_width:
            raise ValueError("SP activation width exceeds the reserved layout")
        storage_width = self.activation_width if shared else width
        key = ("activation_input" if shared else role,
               storage_width, like.dtype, like.device)
        tensor = self.buffers.get(key)
        if tensor is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up Marlin SP buffers before capture")
            tensor = like.new_empty((self.capacity, storage_width))
            self.buffers[key] = tensor
        return tensor.view(-1)[:rows * width].view(rows, width)

    def prepare_mask(self, plan, device):
        """Called before capture/replay, never recorded in the captured body."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare the SP forward plan outside CUDA capture")
        if self.mask is None:
            rows = self.capacity // self.group.world_size
            self.mask = torch.empty(rows, dtype=torch.bool, device=device)
            self.row_ids = torch.arange(rows, dtype=torch.int64, device=device)
        view = self.mask[:plan.local_M]
        torch.lt(self.row_ids[:plan.local_M], plan.real_M - plan.rank_offset, out=view)
        return view

    def gather(self, role, local, plan):
        if local.shape[0] != plan.local_M:
            raise ValueError("SP all-gather received the wrong token layout")
        gathered = self.buffer(role, plan.padded_M, local.shape[1], local)
        self.group.all_gather_into_tensor(gathered, local.contiguous())
        return gathered

    def scatter_sum(self, contribution, plan):
        if contribution.shape[0] != plan.padded_M:
            raise ValueError("SP reduce-scatter received the wrong token layout")
        result = contribution.new_empty((plan.local_M, contribution.shape[1]))
        self.group.reduce_scatter_tensor(result, contribution.contiguous())
        return result


@triton.jit(do_not_specialize=["M"])
def _pack_routes(IDs, Scores, Valid, Packet, M, K: tl.constexpr,
                 ID_ROW: tl.constexpr, ID_COL: tl.constexpr,
                 SCORE_ROW: tl.constexpr, SCORE_COL: tl.constexpr,
                 BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offsets // K, offsets % K
    exists = row < M
    valid = tl.load(Valid + row, exists, other=False)
    ids = tl.load(IDs + row * ID_ROW + col * ID_COL, exists & valid, other=-1)
    scores = tl.load(Scores + row * SCORE_ROW + col * SCORE_COL,
                     exists & valid, other=0)
    tl.store(Packet + row * (2 * K) + col, ids, exists)
    tl.store(Packet + row * (2 * K) + K + col,
             scores.to(tl.int32, bitcast=True), exists)


def pack_sp_routes(ids, scores, plan):
    """Mask padding and pack full-precision routing metadata in one launch.

    Scores retain their FP32 bit patterns; the int32 carrier is only transport.
    The packet has token-major rows so one AG preserves global token order.
    """
    if (ids.dtype != torch.int32 or scores.dtype != torch.float32
            or ids.ndim != 2 or scores.shape != ids.shape
            or ids.shape[0] != plan.local_M):
        raise ValueError("SP routes require local int32 IDs and FP32 scores")
    m, k = ids.shape
    packet = ids.new_empty((m, 2 * k))
    if m:
        _pack_routes[(triton.cdiv(m * k, 256),)](
            ids, scores, plan.valid_mask, packet, m, k,
            *ids.stride(), *scores.stride(), BLOCK=256,
        )
    return packet


def unpack_sp_routes(packet):
    k = packet.shape[1] // 2
    return packet[:, :k], packet[:, k:].view(torch.float32)


def mask_sp_routes(ids, scores, plan):
    return unpack_sp_routes(pack_sp_routes(ids, scores, plan))


def marlin_sp_experts(experts, normalized_local_input, global_ids, scores, plan,
                      *, route_packet=None, gathered_input=None):
    """AG inputs/metadata -> stock Marlin or BF16 experts -> RS to owners.

    Pre-expert norm is already complete. The backend returns a per-rank
    contribution with each expert normalized BEFORE weighting and combining.
    Global IDs are mapped to this rank's experts only inside the backend.
    """
    ws = plan.workspace
    gathered = gathered_input
    if gathered is None:
        gathered = ws.gather("expert_input", normalized_local_input, plan)
    elif gathered.shape != (plan.padded_M, normalized_local_input.shape[1]):
        raise ValueError("Pre-gathered expert input has the wrong SP layout")
    if route_packet is None:
        route_packet = pack_sp_routes(global_ids, scores, plan)
    gathered_packet = ws.gather("routes", route_packet, plan)
    gathered_ids, gathered_scores = unpack_sp_routes(gathered_packet)
    # Both Marlin GEMMs and the finalizer consume these weights. Materialize
    # the strided packet view once so each backend call need not copy it.
    gathered_scores = gathered_scores.contiguous()
    contribution = experts.local_expert_forward(
        gathered, gathered_ids, gathered_scores, workspace=ws
    )
    return ws.scatter_sum(contribution, plan)
