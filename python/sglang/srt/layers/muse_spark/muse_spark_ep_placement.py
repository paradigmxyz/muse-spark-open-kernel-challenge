# SPDX-License-Identifier: Apache-2.0
"""Spread experts with similar router rows across EP ranks.

These experts tend to receive the same tokens. Contiguous placement can put
them on one rank and delay the all-reduce. Static placement applies to
single-node Marlin NVFP4 layers with multiple EP ranks and an all-reduce.
Other dispatchers and deterministic inference use their configured placement.

The loader fills registered parameters in physical slot order. The router
selects logical top-k IDs as usual, and dispatch maps them to slots as SGLang's
static expert-location dispatch does. Each route runs once on the rank that
holds its expert. That rank sums in FP32 and rounds once to BF16 before the
all-reduce. Only the grouping of the sum changes. The map depends only on
router weights and EP size and persists across expert reloads.
"""

import logging
import re

import numpy as np
import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_LAYER = re.compile(r"layers\.(\d+)\.mlp\.")


def _slots(router_weight: torch.Tensor, ep_size: int) -> torch.Tensor:
    """Return logical expert IDs in rank order, then in ID order within each rank.

    With n experts per rank, slot p is local slot p % n on rank p // n.
    """
    w = router_weight.detach().double()
    # Centering shifts every logit for a token by the same amount and keeps the
    # top-k, so only the centered rows show which experts are picked together.
    w = w - w.mean(dim=0, keepdim=True)
    w = w / w.norm(dim=1, keepdim=True).clamp_min(1e-300)
    # Round positive FP64 cosines to a 2^-16 grid: integer costs give every rank
    # the same decisions.
    cos = torch.round((w @ w.t()).clamp_min(0) * 65536).to(torch.int64).cpu().numpy()
    np.fill_diagonal(cos, 0)
    E = cos.shape[0]
    n = E // ep_size
    acc = np.zeros((E, ep_size), dtype=np.int64)
    members = [[] for _ in range(ep_size)]
    # In ID order, place each expert on the rank with room whose experts have
    # the smallest total cosine similarity to it. The lower rank wins ties.
    for e in range(E):
        r = min((int(v), r) for r, v in enumerate(acc[e]) if len(members[r]) < n)[1]
        members[r].append(e)
        acc[:, r] += cos[:, e]
    owner = np.empty(E, dtype=np.int64)
    for r, m in enumerate(members):
        owner[m] = r
    acc = cos @ (owner[:, None] == np.arange(ep_size)[None, :]).astype(np.int64)
    idx = np.arange(E)
    # Take the swap that most reduces within-rank similarity, up to 4 * E times.
    # A strict decrease in integer cost prevents cycles. The two experts stay
    # on different ranks, so exclude their cosine from both destination costs.
    for _ in range(4 * E):
        own = acc[idx, owner]
        x = acc[:, owner]
        delta = x - cos + x.T - cos.T - own[:, None] - own[None, :]
        delta[owner[:, None] == owner[None, :]] = 0
        i, j = divmod(int(np.argmin(delta)), E)
        if delta[i, j] >= 0:
            break
        ri, rj = owner[i], owner[j]
        acc[:, ri] += cos[:, j] - cos[:, i]
        acc[:, rj] += cos[:, i] - cos[:, j]
        owner[i], owner[j] = rj, ri
    return torch.from_numpy(np.argsort(owner * E + idx, kind="stable")).to(torch.int64)


def _moe(model, name: str):
    """Return the MoE layer for checkpoint tensor ``name``, or None for default placement.

    Remap only Marlin NVFP4 experts on multiple EP ranks within one node.
    Sequence-parallel dispatchers, MegaMoE, all-to-all and expert-location
    metadata (including EPLB) use their own dispatch. Deterministic inference
    requires the original grouping of the all-reduce.
    """
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_resources, get_server_args

    m = _LAYER.search(name)
    moe = getattr(model.get_layers()[int(m.group(1))], "mlp", None) if m else None
    experts = getattr(moe, "experts", None)
    args = get_server_args()
    if (
        moe is None
        or not getattr(moe, "nvfp4_checkpoint", False)
        or not getattr(experts, "use_marlin", False)
        or getattr(moe, "ep_size", 1) <= 1
        or getattr(moe, "sp_dispatcher", None) is not None
        or getattr(moe, "use_megamoe", False)
        or not get_moe_a2a_backend().is_none()
        or get_resources().expert_location_metadata is not None
        or getattr(args, "enable_deterministic_inference", False)
        or getattr(args, "nnodes", 1) > 1
    ):
        return None
    return moe


def copy_expert_stack(
    model, param: torch.Tensor, loaded_weight: torch.Tensor, name: str
) -> None:
    """Copy this rank's experts from ``loaded_weight`` into ``param`` in slot order.

    Global expert IDs index a full checkpoint stack. If it precedes its router,
    defer the copy until the layer's placement is known.
    """
    moe = _moe(model, name)
    if (
        moe is None
        or param.shape == loaded_weight.shape
        or loaded_weight.shape[0] != moe.num_experts
        or moe.__dict__.get("_ep_stock")
    ):
        return model._copy_expert_stack(param, loaded_weight, name)
    slots = getattr(moe, "_ep_slots", None)
    if slots is None:
        moe.__dict__.setdefault("_ep_pending", []).append((param, loaded_weight, name))
        waiting = model.__dict__.setdefault("_ep_waiting", [])
        if moe not in waiting:
            waiting.append(moe)
        if len(waiting) > 2:
            # Limit host memory by buffering at most two layers. Load the oldest
            # with contiguous slots and no placement map.
            oldest = waiting.pop(0)
            oldest.__dict__["_ep_stock"] = True
            for args in oldest.__dict__.pop("_ep_pending", []):
                model._copy_expert_stack(*args)
        return None
    n = moe.num_local_experts
    mine = slots[moe.ep_rank * n : (moe.ep_rank + 1) * n].to(loaded_weight.device)
    return model._copy_expert_stack(param, loaded_weight.index_select(0, mine), name)


def router_loaded(model, name: str) -> None:
    """Set placement on the layer's first router load and copy any pending stacks."""
    moe = _moe(model, name) if name.endswith(".mlp.gate.weight") else None
    if moe is None or moe.__dict__.get("_ep_stock"):
        return
    waiting = model.__dict__.get("_ep_waiting", [])
    if moe in waiting:
        waiting.remove(moe)
    if getattr(moe, "_ep_slots", None) is None:
        slots = _slots(moe.gate.weight, moe.ep_size)
        # Loading looks up logical IDs by slot. Dispatch needs the inverse map.
        phys = torch.empty_like(slots)
        phys[slots] = torch.arange(slots.numel())
        moe._ep_slots = slots
        moe._ep_phys = phys.to(device=moe.gate.weight.device, dtype=torch.int32)
    for args in moe.__dict__.pop("_ep_pending", []):
        copy_expert_stack(model, *args)


def finish(model) -> None:
    """Load pending expert stacks with contiguous slots if their router weights are missing."""
    placed = 0
    for layer in model.get_layers():
        moe = getattr(layer, "mlp", None)
        for param, loaded_weight, name in (
            moe.__dict__.pop("_ep_pending", []) if moe is not None else []
        ):
            moe.__dict__["_ep_stock"] = True
            model._copy_expert_stack(param, loaded_weight, name)
        placed += getattr(moe, "_ep_phys", None) is not None
    model.__dict__.pop("_ep_waiting", None)
    if placed:
        logger.info(
            "Static EP placement from the router rows: %d MoE layers placed", placed
        )


@triton.jit
def _to_physical(ids, phys, out, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    e = tl.load(ids + offs, mask=live, other=-1)
    p = tl.load(phys + tl.maximum(e, 0), mask=live & (e >= 0), other=-1)
    tl.store(out + offs, tl.where(e >= 0, p, e), mask=live)


def physical_ids(moe, topk_ids: torch.Tensor, main_stream=None) -> torch.Tensor:
    """Return physical slot IDs for dispatch, preserving negative IDs.

    Return ``topk_ids`` itself for an empty input or a missing map. Otherwise
    the router stream writes a new tensor alongside the pooler GEMM. Outside
    capture, record it on ``main_stream`` if supplied to keep its storage live.
    """
    phys = getattr(moe, "_ep_phys", None)
    if phys is None or topk_ids.numel() == 0:
        return topk_ids
    ids = topk_ids.contiguous()
    out = torch.empty_like(ids)
    _to_physical[(triton.cdiv(ids.numel(), 1024),)](
        ids, phys, out, ids.numel(), BLOCK=1024
    )
    if main_stream is not None and not torch.cuda.is_current_stream_capturing():
        out.record_stream(main_stream)
    return out
