"""Static expert-to-rank placement for Muse Spark's NVFP4 routed experts under expert parallelism.

A step waits for the slowest rank, and routing skew is stable per layer; a placement assigns experts to ranks to
lower the expected per-step maximum. It changes only where an expert lives:

* after loading and repacking, the ranks exchange whole expert slabs (codes, block scales, global scales;
  ``exchange_expert_tensors``), so rank r holds its 32 placed experts in ascending id order;
* the router's weight rows and score-correction bias are permuted the same way, so it emits the new ids directly
  (same dot products: routing, scores and outputs are unchanged).

``muse_spark_ep_placement.json`` holds the table: for each layer index the ranks (0-7) of its 256 experts, two per
base64 character (8 * rank of expert 2i + rank of expert 2i + 1); layers without an entry keep the default. Fitted
offline on recorded routing. Any table is exact; a poor fit only costs balance. ``SGLANG_MUSE_SPARK_EP_PLACEMENT=0`` disables it.

Replicas (EPLB-style): "hot" holds each layer's 16 most selected experts (bytes, base64), from the same recordings; the
first 8 * SGLANG_MUSE_SPARK_EP_REPLICAS (default 2) get an extra copy (allocated at load, before KV sizing). Small decode /
verify steps run each such expert on its least loaded holder (``ep_plan``); only the bf16 partial carrying it changes.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import string
from functools import lru_cache
from typing import Dict, List, Optional

import torch

from sglang.srt.utils import get_bool_env_var

logger = logging.getLogger(__name__)

NUM_EXPERTS = 256
_TABLE = os.path.join(os.path.dirname(__file__), "muse_spark_ep_placement.json")


@lru_cache(maxsize=1)
def _load_table() -> Dict[int, str]:
    if not os.path.exists(_TABLE):
        return {}
    with open(_TABLE) as f:
        layers = json.load(f)["layers"]
    b64 = string.ascii_uppercase + string.ascii_lowercase + string.digits + "+/"
    return {int(k): "".join(f"{i // 8}{i % 8}" for i in map(b64.index, v)) for k, v in layers.items()}


def placement_for_layer(layer_idx: int, ep_size: int, num_experts: int) -> Optional[List[int]]:
    """new_id[e] = rank * per_rank + slot for expert e of this layer, or None for the default blocks."""
    if not get_bool_env_var("SGLANG_MUSE_SPARK_EP_PLACEMENT", "true"):
        return None
    if ep_size != 8 or num_experts != NUM_EXPERTS:
        return None
    ranks = _load_table().get(layer_idx)
    if ranks is None:
        return None
    per_rank = num_experts // ep_size
    assert len(ranks) == num_experts, (layer_idx, len(ranks))
    counts = [0] * ep_size
    new_id = [0] * num_experts
    for e, ch in enumerate(ranks):
        r = int(ch)
        new_id[e] = r * per_rank + counts[r]
        counts[r] += 1
    assert all(c == per_rank for c in counts), (layer_idx, counts)
    return new_id


@lru_cache(maxsize=1)
def _hot() -> bytes:
    with open(_TABLE) as f:
        return b"".join(map(base64.b64decode, json.load(f).get("hot", [])))


def replicas_for_layer(layer_idx, new_id, copies):
    """Hot first, a copy goes to the non-owner rank with the fewest copies, then the least summed priority.
    Entries: placed id | holder mask << 8 (``ep_plan``)."""
    n, h, out = [0] * 8, [0] * 8, []
    for i, e in enumerate(_hot()[16 * layer_idx : 16 * layer_idx + 8 * copies]):
        e = new_id[e]
        r = min((r for r in range(8) if n[r] < copies and r != e // 32), key=lambda r: (n[r], h[r], r), default=-1)
        if r >= 0:
            n[r] += 1
            h[r] -= i
            out.append(e | 1 << 8 + r)
    return out


def _bcast(buf, src, group):
    import torch.distributed as dist

    if group.pynccl_comm is None:
        dist.broadcast(buf, src=group.ranks[src], group=group.device_group)
    else:
        with group.pynccl_comm.change_state(enable=True):
            group.pynccl_comm.broadcast(buf, src=src)


@torch.no_grad()
def replicate_experts_(tensors, ents, rank, group, n=32):
    """tensors: [n + copies, ...], own experts first. Owners broadcast; a holder's k-th entry lands in row n + k."""
    row = {x: n + i for i, x in enumerate(x for x in ents if x >> 8 + rank & 1)}
    for s in range(group.world_size):
        mine = [x for x in ents if (x & 255) // n == s]
        for t in tensors if mine else ():
            flat = t.view(t.shape[0], -1).view(torch.uint8)
            if s == rank:
                buf = flat[[(x & 255) - s * n for x in mine]]
            else:
                buf = flat.new_empty((len(mine), flat.shape[1]))
            _bcast(buf, s, group)
            for i, x in enumerate(mine):
                if x in row:
                    flat[row[x]] = buf[i]
    torch.cuda.empty_cache()


@torch.no_grad()
def exchange_expert_tensors(tensors: List[torch.Tensor], new_id: List[int], rank: int, group) -> None:
    """Move whole experts between ranks in place: expert e (now at rank e // n, slot e % n) goes to rank
    new_id[e] // n, slot new_id[e] % n. ``tensors``: this rank's [n, ...] per-expert tensors (any dtype).

    Each rank in turn broadcasts the experts it gives away; broadcast reuses the group's collective channels (an
    all-to-all would make NCCL allocate persistent point-to-point buffers). ``group``: a GroupCoordinator; its PyNccl
    communicator is used when present (a torch process-group collective would create another NCCL communicator)."""
    world = group.world_size
    n = tensors[0].shape[0]
    dev = tensors[0].device
    # per source rank: the experts it gives away, and which of them land here (position, destination slot)
    plans = []
    for s in range(world):
        out = [e for e in range(s * n, (s + 1) * n) if new_id[e] // n != s]
        keep = [(i, new_id[e] - rank * n) for i, e in enumerate(out) if new_id[e] // n == rank]
        plans.append((out, keep))
    mine = range(rank * n, (rank + 1) * n)
    stay = [e for e in mine if new_id[e] // n == rank]
    stay_src = torch.tensor([e - rank * n for e in stay], dtype=torch.long, device=dev)
    stay_dst = torch.tensor([new_id[e] - rank * n for e in stay], dtype=torch.long, device=dev)
    for t in tensors:
        assert t.shape[0] == n and t.is_contiguous()
        flat = t.view(n, -1).view(torch.uint8) if t.element_size() == 1 else t.view(n, -1)
        incoming, slots = [], []
        for s, (out, keep) in enumerate(plans):
            if not out:
                continue
            if s == rank:
                buf = flat.index_select(0, torch.tensor([e - rank * n for e in out], dtype=torch.long, device=dev))
            else:
                buf = torch.empty((len(out), flat.shape[1]), dtype=flat.dtype, device=dev)
            _bcast(buf, s, group)
            if keep:
                incoming.append(buf[[i for i, _ in keep]])
                slots += [d for _, d in keep]
            del buf
        staying = flat.index_select(0, stay_src)
        flat.index_copy_(0, stay_dst, staying)
        if incoming:
            flat.index_copy_(0, torch.tensor(slots, dtype=torch.long, device=dev), torch.cat(incoming))
        del incoming, staying
    torch.cuda.empty_cache()


@torch.no_grad()
def permute_router_(weight: torch.Tensor, bias: Optional[torch.Tensor], new_id: List[int]) -> None:
    """Router rows / bias entries follow their experts: row new_id[e] <- row e."""
    inv = [0] * len(new_id)
    for e, ne in enumerate(new_id):
        inv[ne] = e
    idx = torch.tensor(inv, dtype=torch.long, device=weight.device)
    weight.data.copy_(weight.data.index_select(0, idx))
    if bias is not None:
        bias.data.copy_(bias.data.index_select(0, idx.to(bias.device)))
