"""S8: fused MoE finalize + push all-reduce for the marlin path on SM90.

On the judge config (8xH200, marlin MoE backend) every MoE layer finishes with
``fused_post_expert_norm_weighted_sum`` writing a local [M, H] tensor and then a
separate ``tensor_model_parallel_all_reduce``; at M >= 64 the SM90 tuned table
(configs/custom_all_reduce_v2.py) picks 2shot_pull(+multicast). The Blackwell
finalize+push fusion (muse_spark.py) is wired only for the TRTLLM deferred path,
so the marlin path has no fusion on any arch. This module fuses the two with a
Triton finalize kernel that pushes each token's bf16 row straight into peer
inboxes and a drain kernel that polls, sums, and resets — no atomics, no flags,
no fences: ordering comes from the lamport pos-zero sentinel protocol (the same
idiom the stock push plane uses, custom_all_reduce_v2._init_workspace) plus
stream order between the two launches.

Gate: env SGLANG_MUSE_MARLIN_AR_FUSION (default 0 = off) AND ``_FusionState.ready``
(explicitly False in this committed revision — the Nov 5-6 in-image session flips
it after the smoke tests in RUNBOOK section 12). Every failure mode falls back to
the stock finalize + tensor_model_parallel_all_reduce, byte-identical to unpatched
behavior when inert.

Push protocol (encoded assumptions; VERIFIED = grounded in the pinned tree,
ASSUMED = needs the Nov 5-6 in-image confirmation):

- Peers write into per-rank symmetric inboxes we allocate ourselves via
  ``_allocate_symmetric_memory`` (VERIFIED: custom_all_reduce_v2.py:83-98,
  same helper the comm uses; peer slabs via ``symm_mem.get_buffer(i,...)``
  VERIFIED at :278-282). Inbox layout per rank (u32 words):
  ``[epoch(2)][src(world)][slot_words]`` with slot = _MAX_TOKENS * H * 2 bytes.
- Sentinels: inboxes start zeroed (VERIFIED idiom: "lamport pos-zero markers",
  custom_all_reduce_v2.py:269); the writer substitutes any all-zero u32 word with
  0x00008000 (bf16 pair (-0.0, +0.0), sum-neutral — mirrors the Blackwell
  push_token substitution, fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py:274-276);
  the drain kernel spins on ``word != 0`` (volatile loads) then reads, and resets
  its half to zero with plain stores for the next use of that epoch.
- Cross-GPU visibility: writer stores use cache_modifier=".wt", drain polls use
  volatile loads (ASSUMED sufficient for NVLink P2P visibility without
  .relaxed.sys; the in-image smoke test settles this — if polls livelock, the
  first candidate fix is cache_modifier=".cg" on stores).
- Epoch parity: host-side counter, passed as a kernel argument (each CUDA-graph
  node bakes its value; eager calls increment rank-uniformly). Double buffering
  is required and safe by induction: a writer at epoch e+2 implies (through the
  drain's dependency on all peers' epoch-e+1 pushes) that every rank's epoch-e
  drain has finished (VERIFIED reasoning; exercised by the smoke test).
- int64->pointer casts (``.to(tl.pointer_type(tl.uint32))``) and ``tl.split``
  are ASSUMED available on the image's Triton 3.8 (tl.interleave is already
  proven there by the S4 kernels).
- Numerics: finalize math mirrors fused_post_expert_norm_weighted_sum_triton.py
  line for line (VERIFIED against that file); the drain sums the 8 peer rows in
  ascending rank order in fp32, one bf16 round at the end — deterministic and
  identical on every rank. Accumulators are fp32; values are O(1)-O(10), 8
  rows per sum: overflow-free by construction.

Design + risk register: SERVING_PLAN.md "S8 (2026-10-25 design)".
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("SGLANG_MUSE_MARLIN_AR_FUSION", "0") == "1"
_BROKEN = False
_VERIFIED: set = set()
_REJECTED: set = set()
_REL_TOL = 5e-3
_ABS_TOL = 1e-2
_MAX_TOKENS = 256  # verify at C=32: 32 requests x 8 draft tokens
_EPOCHS = 2
_WORLD = 8
_HIDDEN = 4096

_STATE = None  # lazy _FusionState


class _FusionState:
    """Symmetric inbox plane + per-call envelope. Nothing here runs unless the
    env gate is on AND ``ready`` is True; otherwise the module stays inert."""

    def __init__(self):
        from sglang.srt.distributed import get_tp_group
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            _allocate_symmetric_memory,
        )

        grp = get_tp_group()
        if grp.world_size != _WORLD:
            raise RuntimeError(f"push fusion targets world=8, got {grp.world_size}")
        if torch.cuda.get_device_capability()[0] != 9:
            raise RuntimeError("push fusion targets SM90 (Hopper)")
        self.rank = grp.rank
        self.world = grp.world_size
        self.hidden = _HIDDEN
        self.slot_bytes = _MAX_TOKENS * self.hidden * 2
        self.slot_words = self.slot_bytes // 4
        total = _EPOCHS * self.world * self.slot_bytes

        import torch.distributed as dist

        device = torch.device("cuda", torch.cuda.current_device())
        self._slab, symm_mem = _allocate_symmetric_memory(total, device, grp.device_group)
        slabs = [
            symm_mem.get_buffer(i, [total], torch.uint8) for i in range(self.world)
        ]
        slabs[self.rank].zero_()
        torch.cuda.synchronize(device)
        dist.barrier(group=grp.device_group)
        self._keepalive = (self._slab, symm_mem, slabs)
        self.peer_ptrs = torch.tensor(
            [s.data_ptr() for s in slabs], dtype=torch.int64, device=device
        )
        self.max_tokens = _MAX_TOKENS
        self._epoch = 0
        # Absolute inert guarantee for the committed revision: the Nov 5-6
        # in-image session flips this after the RUNBOOK section-12 smoke tests.
        self.ready = False

    def next_epoch(self) -> int:
        e = self._epoch
        self._epoch += 1
        return e


def _state() -> Optional[_FusionState]:
    global _STATE, _BROKEN
    if not _ENABLED or _BROKEN:
        return None
    if _STATE is None:
        try:
            _STATE = _FusionState()
            logger.info(
                "Muse Spark marlin AR fusion: inbox plane reserved "
                "(slot=%dB x %d srcs x %d epochs; ready=%s)",
                _STATE.slot_bytes,
                _STATE.world,
                _EPOCHS,
                _STATE.ready,
            )
        except Exception as e:
            _BROKEN = True
            logger.warning("Muse Spark marlin AR fusion disabled at init: %s", e)
            return None
    return _STATE


_KERNELS = None


def _load_kernels():
    """Compile-gated Triton kernel pair; None when Triton is unavailable."""
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS if _KERNELS is not False else None
    try:
        import triton
        import triton.language as tl
    except Exception:
        _KERNELS = False
        return None

    @triton.jit
    def _finalize_push_kernel(
        X,
        W,
        S,
        IDS,
        PEERS,  # int64[world]: per-rank inbox base pointers
        EPOCH,
        SLOT_WORDS,
        RANK: tl.constexpr,
        WORLD: tl.constexpr,
        TOPK: tl.constexpr,
        H: tl.constexpr,
        eps,
        WEIGHT_FIRST: tl.constexpr,
        HAS_IDS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        tok = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)

        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for k in tl.static_range(TOPK):
            base = (tok * TOPK + k) * H
            live = True
            if HAS_IDS:
                live = tl.load(IDS + tok * TOPK + k) >= 0
            if live:
                x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
                if WEIGHT_FIRST:
                    y = x * w
                    var = tl.sum(y * y, axis=0) / H
                    y = y * tl.rsqrt(var + eps)
                else:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps) * w
                s = tl.load(S + tok * TOPK + k).to(tl.float32)
                acc += y * s

        # Pack bf16 pairs into u32 words; lamport pos-zero substitution so an
        # all-zero word can only mean "not yet written".
        b = acc.to(tl.bfloat16)
        u16 = tl.reshape(b.to(tl.uint16, bitcast=True), (BLOCK_H // 2, 2))
        even, odd = tl.split(u16)
        words = even.to(tl.uint32) | (odd.to(tl.uint32) << 16)
        words = tl.where(words == 0, 0x8000, words)

        offs2 = tl.arange(0, BLOCK_H // 2)
        mask2 = offs2 < H // 2
        row = tok * (H // 2)
        slot0 = ((EPOCH % 2) * WORLD + RANK) * SLOT_WORDS
        for dst in tl.static_range(WORLD):
            base_i64 = tl.load(PEERS + dst)
            ptr = base_i64.to(tl.pointer_type(tl.uint32))
            tl.store(ptr + slot0 + row + offs2, words, mask=mask2, cache_modifier=".wt")

    @triton.jit
    def _inbox_drain_kernel(
        PEERS,
        OUT,
        EPOCH,
        SLOT_WORDS,
        RANK: tl.constexpr,
        WORLD: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        tok = tl.program_id(0)
        offs2 = tl.arange(0, BLOCK_H // 2)
        mask2 = offs2 < H // 2
        row = tok * (H // 2)
        own_i64 = tl.load(PEERS + RANK)
        own = own_i64.to(tl.pointer_type(tl.uint32))
        acc_e = tl.zeros([BLOCK_H // 2], dtype=tl.float32)
        acc_o = tl.zeros([BLOCK_H // 2], dtype=tl.float32)
        for src in tl.static_range(WORLD):
            slot = ((EPOCH % 2) * WORLD + src) * SLOT_WORDS + row
            words = tl.load(own + slot + offs2, mask=mask2, other=0, volatile=True)
            while tl.min(tl.where(mask2, words, 1), axis=0) == 0:
                words = tl.load(own + slot + offs2, mask=mask2, other=0, volatile=True)
            acc_e += ((words & 0xFFFF) << 16).to(tl.float32, bitcast=True)
            acc_o += (((words >> 16) & 0xFFFF) << 16).to(tl.float32, bitcast=True)
            tl.store(own + slot + offs2, tl.zeros([BLOCK_H // 2], tl.uint32), mask=mask2)
        out = tl.reshape(
            tl.interleave(acc_e.to(tl.bfloat16), acc_o.to(tl.bfloat16)), (BLOCK_H,)
        )
        offs = tl.arange(0, BLOCK_H)
        tl.store(OUT + tok * H + offs, out, mask=offs < H)

    _KERNELS = (_finalize_push_kernel, _inbox_drain_kernel)
    return _KERNELS


class _ABPending:
    __slots__ = ("key", "fused_out")

    def __init__(self, key, fused_out):
        self.key = key
        self.fused_out = fused_out


def is_ab_marker(obj) -> bool:
    return isinstance(obj, _ABPending)


def eligible(output_tokens: int, hidden: int, dtype, norm_weight) -> Optional[int]:
    """Rank-uniform envelope. Returns the A/B key, or None to stay stock."""
    st = _state()
    if st is None or not st.ready:
        return None
    if (
        output_tokens < 32
        or output_tokens > st.max_tokens
        or hidden != st.hidden
        or dtype != torch.bfloat16
        or norm_weight is None
    ):
        return None
    from sglang.srt.runtime_context import get_forward, get_parallel

    par = get_parallel()
    if par.tp_group.world_size != _WORLD or par.moe_tp_size != 1:
        return None
    if getattr(get_forward(), "sp_active", False):
        return None
    return int(output_tokens)


def _run_fused(
    kernels,
    expert_outputs,
    topk_scores,
    local_topk_ids,
    norm_weight,
    eps,
    weight_first,
):
    fin, drain = kernels
    import triton

    st = _state()
    tokens, topk, hidden = expert_outputs.shape
    epoch = st.next_epoch()
    out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=expert_outputs.device)
    block_h = triton.next_power_of_2(hidden)
    num_warps = 8 if block_h >= 4096 else 4
    fin[(tokens,)](
        expert_outputs,
        norm_weight,
        topk_scores,
        local_topk_ids,
        st.peer_ptrs,
        epoch,
        st.slot_words,
        RANK=st.rank,
        WORLD=st.world,
        TOPK=topk,
        H=hidden,
        eps=eps,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=True,
        BLOCK_H=block_h,
        num_warps=num_warps,
        num_stages=2,
    )
    drain[(tokens,)](
        st.peer_ptrs,
        out,
        epoch,
        st.slot_words,
        RANK=st.rank,
        WORLD=st.world,
        H=hidden,
        BLOCK_H=block_h,
        num_warps=num_warps,
        num_stages=2,
    )
    return out


def try_fused_finalize(
    expert_outputs, topk_scores, local_topk_ids, norm_weight, eps, weight_first
):
    """Dispatch entry called from ``MuseSpark1xFp4Experts._forward_marlin``.

    Returns the AR-reduced [M, H] output, an A/B pending marker, or None. On any
    internal error the module latches broken and every later call returns None, so
    the caller's stock path is byte-identical to unpatched sglang.
    """
    global _BROKEN
    try:
        tokens = expert_outputs.shape[0]
        key = eligible(
            tokens, expert_outputs.shape[2], expert_outputs.dtype, norm_weight
        )
        if key is None:
            return None
        kernels = _load_kernels()
        if kernels is None:
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        if key in _REJECTED:
            return None
        if capturing:
            return (
                _run_fused(
                    kernels, expert_outputs, topk_scores, local_topk_ids,
                    norm_weight, eps, weight_first,
                )
                if key in _VERIFIED
                else None
            )
        if key in _VERIFIED:
            return _run_fused(
                kernels, expert_outputs, topk_scores, local_topk_ids,
                norm_weight, eps, weight_first,
            )
        fused_out = _run_fused(
            kernels, expert_outputs, topk_scores, local_topk_ids,
            norm_weight, eps, weight_first,
        )
        return _ABPending(key, fused_out)
    except Exception as e:
        _BROKEN = True
        logger.warning(
            "Muse Spark marlin AR fusion disabled after error: %s", e, exc_info=True
        )
        return None


def resolve_ab(marker: _ABPending, stock_out: torch.Tensor) -> torch.Tensor:
    """Compare fused vs stock on identical inputs; commit with TP-group consensus
    so every rank makes the same decision for the key."""
    key = marker.key
    try:
        fused = marker.fused_out.float()
        stock = stock_out.float()
        ok = bool(
            torch.isfinite(fused).all()
            and (fused - stock).norm() / stock.norm().clamp_min(1e-6) <= _REL_TOL
            and (fused - stock).abs().max() <= _ABS_TOL
        )
        from sglang.srt.distributed import get_tp_group

        t = torch.tensor([1 if ok else 0], dtype=torch.int32, device=stock.device)
        get_tp_group().all_reduce(t)
        if t.item() == 1:
            _VERIFIED.add(key)
            logger.info("Muse Spark marlin AR fusion verified for M=%d; enabled.", key)
            return marker.fused_out
        logger.warning(
            "Muse Spark marlin AR fusion rejected for M=%d (consensus); "
            "falling back to stock AR.",
            key,
        )
    except Exception as e:
        logger.warning("Muse Spark marlin AR fusion A/B error: %s", e)
    _REJECTED.add(key)
    return stock_out
