# SPDX-License-Identifier: Apache-2.0
"""Symmetric-memory ``multimem.st`` all-gather along the hidden (last) dim.

Each rank stores its ``[T, H/TP]`` shard into a multicast buffer in one NVLink
pass instead of an NCCL ring; ``create_state`` rendezvous once so launches are
CUDA-graph capturable.
"""

import logging
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_parallel,
    get_schedule,
    get_spec,
)

logger = logging.getLogger(__name__)

# Each thread moves one 128-bit multimem op: _NUMEL_PER_THREAD (8) bf16 or 4
# fp32 elements — see _NUMEL_PER_THREAD_BY_DTYPE; the grid-strided block count
# is tunable in [_MIN_BLOCKS, _MAX_BLOCKS].
_BLOCK_THREADS = 1024
_NUMEL_PER_THREAD = 8
_MIN_BLOCKS = 4
_MAX_BLOCKS = 32

# Elements moved per thread by one 128-bit multimem op, by dtype: bf16 moves
# 8 x 2 B, fp32 moves 4 x 4 B — the PTX payload is one v4.f32 register quad
# (16 B) either way, so the kernel and PTX helpers are dtype-agnostic and the
# bf16 path keeps NUMEL_PER_THREAD=8 exactly as before.
_NUMEL_PER_THREAD_BY_DTYPE = {torch.bfloat16: 8, torch.float32: 4}
_SUPPORTED_DTYPES = tuple(_NUMEL_PER_THREAD_BY_DTYPE)

def _numel_per_thread(dtype: torch.dtype) -> int:
    numel = _NUMEL_PER_THREAD_BY_DTYPE.get(dtype)
    assert numel is not None, (
        f"unsupported dtype {dtype}; supported: {_SUPPORTED_DTYPES}"
    )
    return numel


# ------------------------------------------------------------------------------
# Low-level PTX helpers
# ------------------------------------------------------------------------------


@triton.jit
def _multimem_st_128(multicast_ptrs, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $6, 1;
            @!%p0 bra end;
            multimem.st.relaxed.sys.global.v4.f32 [$1], {$2, $3, $4, $5};
            end:
        }
        """,
        "=r,l,r,r,r,r,r",
        args=[multicast_ptrs, x, y, z, w, mask.to(tl.int32)],
        dtype=(tl.uint32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _local_ld_128(in_ptr, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $5, 1;
            @!%p0 bra end;
            ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];
            end:
        }
        """,
        "=r,=r,=r,=r,l,r",
        args=[in_ptr, mask.to(tl.int32)],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_tid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %tid.x;
        mov.u32 $1, %tid.y;
        mov.u32 $2, %tid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_ntid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %ntid.x;
        mov.u32 $1, %ntid.y;
        mov.u32 $2, %ntid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_flat_tid():
    tid_x, tid_y, tid_z = _get_tid()
    ntid_x, ntid_y, _ = _get_ntid()
    return tid_z * ntid_y * ntid_x + tid_y * ntid_x + tid_x


@triton.jit
def _sync_threads():
    tl.inline_asm_elementwise(
        "bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _send_signal(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.relaxed.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _send_signal_release(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.release.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.relaxed.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal_acquire(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.acquire.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _blockwise_barrier(
    signal_pad_ptrs,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    sem: tl.constexpr,
):
    block_id = (
        tl.program_id(2) * tl.num_programs(1) * tl.num_programs(0)
        + tl.program_id(1) * tl.num_programs(0)
        + tl.program_id(0)
    )
    flat_tid = _get_flat_tid()

    remote_ranks = tl.arange(0, world_size)
    signal_pad_ptrs = signal_pad_ptrs.to(tl.pointer_type(tl.uint64))
    remote_signal_pad_addrs = tl.load(signal_pad_ptrs + remote_ranks).to(
        tl.pointer_type(tl.uint32)
    )
    send_addrs = remote_signal_pad_addrs + block_id * world_size + rank

    local_signal_pad_addr = tl.load(signal_pad_ptrs + rank).to(
        tl.pointer_type(tl.uint32)
    )
    wait_addrs = local_signal_pad_addr + block_id * world_size + remote_ranks

    if flat_tid < world_size:
        if sem == "relaxed":
            _send_signal(send_addrs)
            _wait_signal(wait_addrs)
        else:
            _send_signal_release(send_addrs)
            _wait_signal_acquire(wait_addrs)


@triton.jit
def _all_gather_kernel_inner(
    input_ptr,
    multicast_ptr,
    signal_pad_ptr,
    total_tokens,
    hidden_offset,
    LOCAL_HIDDEN: tl.constexpr,
    TOTAL_HIDDEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    SKIP_ENTRY_SYNC: tl.constexpr,
) -> None:
    if SKIP_ENTRY_SYNC == 0:
        _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="relaxed")
        _sync_threads()

    chunks_per_row: tl.constexpr = LOCAL_HIDDEN // NUMEL_PER_THREAD
    total_hidden_chunks: tl.constexpr = TOTAL_HIDDEN // NUMEL_PER_THREAD
    hidden_offset_chunks = hidden_offset // NUMEL_PER_THREAD
    total_chunks = total_tokens * chunks_per_row

    pid = tl.program_id(axis=0)
    tid = _get_flat_tid()
    block_start = pid * BLOCK_SIZE

    while block_start < total_chunks:
        chunk = block_start + tid
        mask = chunk < total_chunks
        row = chunk // chunks_per_row
        col_chunk = chunk % chunks_per_row

        in_ptr = input_ptr.to(tl.pointer_type(tl.uint64)) + chunk * 2
        out_chunk = row * total_hidden_chunks + hidden_offset_chunks + col_chunk
        out_ptr = (
            multicast_ptr.to(tl.int64).to(tl.pointer_type(tl.uint64)) + out_chunk * 2
        )
        x, y, z, w = _local_ld_128(in_ptr, mask)
        _multimem_st_128(out_ptr, x, y, z, w, mask)
        block_start += tl.num_programs(axis=0) * BLOCK_SIZE

    _sync_threads()
    _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="acq_rel")


# ------------------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------------------


@dataclass
class MultimemAllGatherState:
    group: dist.ProcessGroup
    rank_in_group: int
    world_size: int
    device: torch.device
    max_token_num: int
    hidden_dim: int
    dtype: torch.dtype
    comm_buff: torch.Tensor
    # Rendezvous handle; stable for the buffer's lifetime, resolved once.
    symm_mem_hdl: Any


def create_state(
    group: dist.ProcessGroup,
    rank_in_group: int,
    max_tokens: int,
    hidden_size: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> MultimemAllGatherState:
    """Allocate and rendezvous the symmetric-memory buffer. Collective: call
    once outside CUDA-graph capture with identical args on every rank."""
    assert type(group) is dist.ProcessGroup, f"Expected ProcessGroup, got {type(group)}"
    numel_per_thread = _numel_per_thread(dtype)
    assert hidden_size % numel_per_thread == 0, (
        f"hidden_size={hidden_size} must be a multiple of {numel_per_thread} "
        f"{dtype} elements for 16-byte multimem.st row alignment"
    )
    device = device or torch.device(f"cuda:{torch.cuda.current_device()}")

    # Pad holds _MAX_BLOCKS * world_size uint32 slots; max() never shrinks it.
    pad_bytes = _MAX_BLOCKS * group.size() * 4
    symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), pad_bytes))
    with torch.inference_mode(False), torch.no_grad():
        comm_buff = symm_mem.empty(
            (max_tokens, hidden_size), dtype=dtype, device=device
        )
    hdl = symm_mem.rendezvous(comm_buff, group=group)
    assert hdl.rank == rank_in_group, (
        f"symm_mem handle rank {hdl.rank} != rank_in_group {rank_in_group}; the "
        f"hidden-shard offset would be wrong"
    )
    return MultimemAllGatherState(
        group=group,
        rank_in_group=rank_in_group,
        world_size=group.size(),
        device=device,
        max_token_num=max_tokens,
        hidden_dim=hidden_size,
        dtype=dtype,
        comm_buff=comm_buff,
        symm_mem_hdl=hdl,
    )


def _launch_config(local_numel: int, numel_per_thread: int):
    assert local_numel % numel_per_thread == 0
    return _MIN_BLOCKS, _BLOCK_THREADS, _BLOCK_THREADS // 32, numel_per_thread


def all_gather_inner(
    state: MultimemAllGatherState,
    hidden_states: torch.Tensor,
    tp_hidden_dim: int,
    skip_entry_sync: bool = False,
    safe: bool = True,
) -> torch.Tensor:
    """Gather ``[T, H/TP]`` shards into ``[T, H]`` along the hidden dim.

    ``tp_hidden_dim`` is the gathered width ``H``. Returns a clone when ``safe``,
    else a view into the symmetric buffer (valid until the next collective)."""
    world_size = state.world_size
    numel_per_thread = _numel_per_thread(hidden_states.dtype)
    assert hidden_states.dtype == state.comm_buff.dtype, (
        f"input dtype {hidden_states.dtype} != comm buffer dtype "
        f"{state.comm_buff.dtype}; this gatherer was built for one dtype"
    )
    assert hidden_states.is_contiguous(), "hidden_states must be contiguous"
    assert hidden_states.data_ptr() % 16 == 0, (
        f"hidden_states.data_ptr()={hex(hidden_states.data_ptr())} must be "
        f"16-byte aligned for 128-bit multimem.st"
    )
    assert tp_hidden_dim % world_size == 0, (
        f"tp_hidden_dim={tp_hidden_dim} must be divisible by world_size={world_size}"
    )
    local_hidden = tp_hidden_dim // world_size
    assert local_hidden % numel_per_thread == 0, (
        f"per-rank hidden shard ({local_hidden}) must be a multiple of "
        f"{numel_per_thread} {hidden_states.dtype} elements"
    )
    assert tp_hidden_dim <= state.hidden_dim, (
        f"comm buffer too narrow: tp_hidden_dim={tp_hidden_dim} > "
        f"state.hidden_dim={state.hidden_dim}"
    )
    total_tokens, in_hidden = hidden_states.shape
    assert in_hidden == local_hidden, (
        f"input hidden ({in_hidden}) != this rank's shard ({local_hidden})"
    )
    assert total_tokens <= state.max_token_num, (
        f"total_tokens={total_tokens} exceeds max_token_num={state.max_token_num}"
    )

    hidden_offset = local_hidden * state.rank_in_group
    symm_mem_hdl = state.symm_mem_hdl
    num_blocks, block_size, num_warps, numel_per_thread = _launch_config(
        total_tokens * local_hidden, numel_per_thread
    )
    grid = (num_blocks, 1, 1)
    _all_gather_kernel_inner[grid](
        input_ptr=hidden_states,
        multicast_ptr=symm_mem_hdl.multicast_ptr,
        signal_pad_ptr=symm_mem_hdl.signal_pad_ptrs_dev,
        total_tokens=total_tokens,
        hidden_offset=hidden_offset,
        LOCAL_HIDDEN=local_hidden,
        TOTAL_HIDDEN=state.hidden_dim,
        BLOCK_SIZE=block_size,
        NUMEL_PER_THREAD=numel_per_thread,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        SKIP_ENTRY_SYNC=1 if skip_entry_sync else 0,
        num_warps=num_warps,
    )
    output = state.comm_buff[:total_tokens, :tp_hidden_dim]
    return output.clone() if safe else output


# ------------------------------------------------------------------------------
# Guarded wrapper
# ------------------------------------------------------------------------------


def recommended_max_tokens(include_prefill: bool, floor: int = 0) -> int:
    """Largest batch (tokens) to keep on the fast path; bigger falls back to
    NCCL. Covers the spec-decode batch plus, if ``include_prefill``, a prefill
    chunk. Returns ``floor`` if server args are unavailable."""
    try:

        def g(value) -> int:
            return value if isinstance(value, int) and value > 0 else 0

        schedule, spec = get_schedule(), get_spec()
        tokens = g(schedule.max_running_requests) * max(
            g(spec.speculative_num_draft_tokens), g(spec.speculative_eagle_topk), 1
        )
        if include_prefill:
            tokens = max(
                tokens, g(schedule.chunked_prefill_size), g(schedule.max_prefill_tokens)
            )
        return max(tokens, floor)
    except Exception:
        return floor


def recommended_verify_max_tokens(include_prefill: bool = False, floor: int = 0) -> int:
    """Largest deferred-verify gather batch (tokens) to keep on the fast path.

    ``recommended_max_tokens`` sizes the spec-decode batch at
    ``max_running_requests * draft_tokens`` and under-provisions the deferred
    verify gather, which sees one bonus token per request on top of the draft
    (e.g. 32 x (8+1) = 288, not 32 x 8 = 256). Callers that route the deferred
    verify gather through the multimem kernel must size their buffer with this
    helper, otherwise the ``T <= max_token_num`` guard silently drops every
    step back to NCCL.
    """
    try:

        def g(value) -> int:
            return value if isinstance(value, int) and value > 0 else 0

        schedule, spec = get_schedule(), get_spec()
        draft = max(
            g(spec.speculative_num_draft_tokens), g(spec.speculative_eagle_topk), 1
        )
        tokens = g(schedule.max_running_requests) * (draft + 1)
        if include_prefill:
            tokens = max(
                tokens, g(schedule.chunked_prefill_size), g(schedule.max_prefill_tokens)
            )
        return max(tokens, floor)
    except Exception:
        return floor


class MultimemAllGatherer:
    """Guarded multimem all-gather (last dim) with NCCL fallback; the single
    entry point for every caller. Owns one symmetric buffer built lazily on the
    first eager call, and uses the kernel only when the input fits its
    dtype/shape/alignment contract. Guards use TP-replicated quantities so all
    ranks pick the same path. ``skip_entry_sync=True`` drops the entry barrier;
    only safe when a cross-rank sync sits between consecutive calls.

    ``dtypes`` is the per-instance allow-list of input dtypes (subset of
    ``_SUPPORTED_DTYPES`` = {bf16, fp32}); the symmetric buffer is allocated
    with the first accepted input's dtype and later inputs must match it. The
    default stays bf16-only so existing bf16 callers keep byte-identical
    behaviour; fp32 callers (fp32 verify logits) must pass
    ``dtypes=(torch.float32,)`` explicitly.
    """

    _UNINIT = object()

    def __init__(
        self,
        max_tokens: int,
        *,
        enabled: bool = True,
        skip_entry_sync: bool = False,
        dtypes: tuple = (torch.bfloat16,),
    ):
        dtypes = tuple(dtypes)
        assert dtypes and set(dtypes) <= set(_SUPPORTED_DTYPES), (
            f"dtypes={dtypes} must be a non-empty subset of {_SUPPORTED_DTYPES}"
        )
        self._dtypes = dtypes
        self._max_tokens = int(max_tokens)
        self._skip_entry_sync = skip_entry_sync
        self._vote_group = None
        self._vote_world = 1
        # None => always NCCL; _UNINIT => build on first eager call.
        self._state = self._UNINIT if enabled else None
        if self._state is self._UNINIT:
            # Lazy import avoids a module-load dependency on the distributed facade.
            from sglang.srt.distributed.parallel_state import (
                get_tp_group,
                in_the_same_node_as,
            )

            tp_group = get_tp_group()
            self._vote_group = tp_group.cpu_group
            self._vote_world = tp_group.world_size
            # Only probe node topology when the deployment can actually span
            # nodes. Check world_size first so a TP=1 gatherer short-circuits
            # before reading the parallel config (which may be unpublished on
            # offline paths). On a single node every TP rank is co-located, so skip the
            # in_the_same_node_as() all-reduce, which can segfault under some
            # EP/mooncake setups, and keep multimem enabled.
            if (
                tp_group.world_size > 1
                and get_parallel().nnodes > 1
                and not all(in_the_same_node_as(tp_group.cpu_group, source_rank=0))
            ):
                logger.warning(
                    "multimem all-gather disabled because the TP group spans "
                    "across nodes."
                )
                self._state = None

    def try_all_gather(self, x: torch.Tensor) -> torch.Tensor | None:
        """Multimem fast path only: return the ``[T, W*S]`` gathered view, or
        ``None`` when any guard rejects the kernel. The caller picks its own
        fallback (``__call__`` uses NCCL; deferred-gather callers fall back to
        their existing ``all_gather_into_tensor`` line)."""
        state = self._state
        if state is self._UNINIT:
            state = self._build(x)
            if state is not self._UNINIT:
                self._state = state
        local_ok = (
            isinstance(state, MultimemAllGatherState)
            and x.dtype in self._dtypes
            and x.dtype == state.comm_buff.dtype
            and x.dim() == 2
            and x.is_contiguous()
            and 0 < x.shape[0] <= state.max_token_num
            and x.data_ptr() % 16 == 0
            and x.shape[-1] * state.world_size <= state.hidden_dim
        )
        if self._vote_world > 1:
            # ALWAYS vote over the CPU group -- every call, every rank. The
            # guards above read rank-LOCAL state that can diverge: the
            # data_ptr alignment follows each rank's allocator history, and
            # _state follows a per-rank build outcome. One rank taking the
            # NCCL fallback while peers launch the barrier kernel hangs the
            # scheduler forever with no traceback (d5 postmortem: the first
            # concurrency-16 burst deadlocked ~10 min until the watchdog
            # killed the server). A warmup-call budget was exactly the
            # failure mode: after it expired, the guards were merely TRUSTED
            # to be rank-invariant; the rank-symmetry oracle proves they are
            # not. _vote_world is a construction-time constant, so every
            # rank participates in every vote and the vote itself cannot
            # split. CPU-side and ~10-20 us, legal during CUDA-graph capture.
            local_ok = self._agree(local_ok)
        if local_ok:
            return all_gather_inner(
                state,
                x,
                tp_hidden_dim=x.shape[-1] * state.world_size,
                skip_entry_sync=self._skip_entry_sync,
                safe=False,
            )
        return None

    def _agree(self, local_ok: bool) -> bool:
        """All-rank AND over the TP CPU group bound at construction: everyone
        or nobody takes the multicast kernel."""
        try:
            if self._vote_group is None or self._vote_world <= 1:
                return local_ok
            flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32)
            dist.all_reduce(flag, group=self._vote_group)
            return int(flag.item()) == self._vote_world
        except Exception as e:
            logger.warning("multimem all-gather agreement failed (%s); using NCCL", e)
            return False

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        gathered = self.try_all_gather(x)
        if gathered is not None:
            return gathered
        # Lazy import avoids a module-load dependency on the distributed facade.
        from sglang.srt.distributed import tensor_model_parallel_all_gather

        return tensor_model_parallel_all_gather(x, dim=-1)

    def _build(self, x: torch.Tensor):
        if x.dim() != 2 or x.dtype not in self._dtypes:
            return None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            # Can't allocate under capture; retry later.
            return self._UNINIT
        if x.shape[-1] % _numel_per_thread(x.dtype) != 0:
            return None
        try:
            from sglang.srt.distributed.parallel_state import get_tp_group

            tp_group = get_tp_group()
            if tp_group.world_size <= 1:
                return None
            state = create_state(
                group=tp_group.device_group,
                rank_in_group=tp_group.rank_in_group,
                max_tokens=self._max_tokens,
                hidden_size=x.shape[-1] * tp_group.world_size,
                dtype=x.dtype,
            )
            if state.symm_mem_hdl.multicast_ptr == 0:
                # No multicast for this world size / arch; multimem.st would
                # write nowhere. Fall back to NCCL.
                logger.warning(
                    "multimem all-gather disabled (no multicast for world_size=%d)",
                    tp_group.world_size,
                )
                return None
            return state
        except Exception as e:
            logger.warning("multimem all-gather disabled (%s)", e)
            return None


# ------------------------------------------------------------------------------
# bit-exact multicast-push allreduce for the decode AR chain
# ------------------------------------------------------------------------------
#
# Push-based replacement for the CAR pull: each rank stores its input once with
# ``multimem.st`` into its own slot of a symmetric buffer (the NVSwitch
# replicates the write to every rank's local replica), a sys-scope blockwise
# barrier orders the pushes, then every rank reduces the 8 local replicas.
#
# Bit-exactness contract (gated soak; the NVLS multicast load-reduce path is
# deliberately NOT used — its reduction order is unspecified and bit-unsafe):
# the local reduction reproduces ``packed_reduce`` from
# ``custom_all_reduce.cuh`` element-by-element — bf16->fp32 upcast, sequential fp32 adds in exactly the
# rank order CAR uses, one RTNE fp32->bf16 downcast. The accumulator is
# *assigned* the first rank's upcast (not added to 0.0) so -0.0/NaN bit
# patterns match CAR too. Order selection mirrors the CAR dispatch for
# world_size=8 with full NVLink (custom_all_reduce.cuh REDUCE_CASE):
#   bytes <  256 KiB -> 1-stage semantics: absolute order 0,1,...,7
#   bytes >= 256 KiB -> 2-stage semantics: chunk ``idx`` is owned by
#       ``owner = min(idx // part, 7)`` (part = total_chunks // 8) and summed
#       in order ``(owner+0, owner+1, ..., owner+7) % 8``, matching
#       ``ptrs[i] = _dp->ptrs[(rank + i) % ngpus]`` in
#       ``cross_device_reduce_2stage``.
#   SGLANG_CUSTOM_ALLREDUCE_ALGO=1stage|2stage forces the emulation mode,
#   mirroring the same env override inside CustomAllreduce::allreduce.
#
# Fallback: any unmet guard returns None and the caller keeps the untouched
# CAR path (graceful, never a crash); if multicast init fails on any rank the
# collective agreement below disables the fast path on ALL ranks so nobody can
# launch the barrier kernel against peers that chose CAR (deadlock guard).

_MULTIMEM_AR_WORLD_SIZE = 8
_MULTIMEM_AR_MIN_BYTES = 64 * 1024
# Gate max = the largest decode-graph AR payload: o_proj at conc32 max-verify
# M=288: 288 x 8192 x 2 B = 4.5 MiB (stock CAR cap is 8 MiB; anything above
# this gate — e.g. an unexpected shape — stays on CAR, gracefully).
_MULTIMEM_AR_MAX_BYTES = 5242880  # 5 MiB = margin above 288*8192*2 = 4.5 MiB
_MULTIMEM_AR_2STAGE_BYTES = 256 * 1024  # kAllReduceLargeThreshold (ws=8)
_MULTIMEM_AR_SLOTS = 8
# One slot per contributing rank, sized for the largest tensor the gate lets
# through, so every gated tensor fits without per-shape sizing surprises.
# symmetric-memory footprint per rank: 8 slots x 5 MiB = 40 MiB + signal pad (~0.5 KiB),
# outside the torch allocator. An earlier pull-style estimate of ~8 MB counted
# own-shard only; push-AR materialises all 8 replicas locally by design
# (that IS the point of the switch-side replication), so the honest count is
# 8x that: 36 MiB = 0.17 % of the 21.1 GiB reserve — still conforming.
_MULTIMEM_AR_SLOT_BYTES = _MULTIMEM_AR_MAX_BYTES
_AR_CHUNK_BYTES = 16  # one 128-bit multimem.st / ld.relaxed.sys quad
_AR_BLOCKS = _MAX_BLOCKS  # signal pad is sized for _MAX_BLOCKS * world_size


def _car_emulated_rotation(nbytes: int) -> bool:
    """True when the reduction must use the 2-stage rotated (per chunk owner)
    rank order, False for the 1-stage absolute 0..7 order — mirroring the CAR
    dispatch (incl. the SGLANG_CUSTOM_ALLREDUCE_ALGO override) for ws=8."""
    algo = envs.SGLANG_CUSTOM_ALLREDUCE_ALGO.get()
    if algo in ("1stage", "oneshot"):
        return False
    if algo in ("2stage", "twoshot"):
        return True
    return nbytes >= _MULTIMEM_AR_2STAGE_BYTES


@triton.jit
def _unpack_bf16_pair(u):
    # uint32 holding two packed bf16 (little-endian: low half = element 0)
    # -> two fp32 lanes, exactly __bfloat162float semantics (bf16 is the top
    # 16 bits of fp32, so the upcast is exact).
    lo = (u & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    hi = (u >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    return lo, hi


@triton.jit
def _pack_bf16_pair(a, b):
    # two fp32 lanes -> uint32 with two bf16, RTNE like __float2bfloat16
    # (triton lowers fp32->bf16 to cvt.rn.bf16.f32).
    lo = a.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    hi = b.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    return lo | (hi << 16)


@triton.jit
def _car_reduce_from_slots(
    mc_u64,
    out_u64,
    chunk,
    part_chunks,
    SLOT_CHUNKS: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    ROTATE: tl.constexpr,
    mask,
) -> None:
    """Reduce one 16-byte chunk (8 packed bf16) from the WORLD_SIZE local
    replicas in exactly the CAR ``packed_reduce`` order and store it.

    Shared by the production push-AR kernel and the single-GPU bitwise soak
    harness (which fills the slots with plain stores and calls this directly),
    so the soak exercises the identical code path that serves production.
    """
    # Normalise signedness: _get_flat_tid yields uint32, runtime scalars are
    # int32; Triton rejects mixed-signedness // and %. Callers always pass
    # part_chunks as a runtime int (gate keeps it >= 512, so Triton's
    # Python-int-1 constexpr specialization never triggers).
    chunk = chunk.to(tl.int32)
    part_chunks = part_chunks.to(tl.int32)
    if ROTATE == 1:
        owner = tl.where(
            part_chunks > 0, tl.minimum(chunk // part_chunks, WORLD_SIZE - 1), 0
        )
    else:
        owner = tl.zeros_like(chunk)
    # First contributor is ASSIGNED, not added: tmp = upcast(ptrs[0][idx]) in
    # packed_reduce — preserves -0.0/NaN bits that 0.0 + x would lose.
    u0, u1, u2, u3 = _local_ld_128(mc_u64 + (owner * SLOT_CHUNKS + chunk) * 2, mask)
    a0, a1 = _unpack_bf16_pair(u0)
    a2, a3 = _unpack_bf16_pair(u1)
    a4, a5 = _unpack_bf16_pair(u2)
    a6, a7 = _unpack_bf16_pair(u3)
    for i in tl.static_range(1, WORLD_SIZE):
        r = (owner + i) % WORLD_SIZE
        u0, u1, u2, u3 = _local_ld_128(mc_u64 + (r * SLOT_CHUNKS + chunk) * 2, mask)
        e0, e1 = _unpack_bf16_pair(u0)
        e2, e3 = _unpack_bf16_pair(u1)
        e4, e5 = _unpack_bf16_pair(u2)
        e6, e7 = _unpack_bf16_pair(u3)
        a0 = a0 + e0
        a1 = a1 + e1
        a2 = a2 + e2
        a3 = a3 + e3
        a4 = a4 + e4
        a5 = a5 + e5
        a6 = a6 + e6
        a7 = a7 + e7
    p01 = _pack_bf16_pair(a0, a1)
    p23 = _pack_bf16_pair(a2, a3)
    p45 = _pack_bf16_pair(a4, a5)
    p67 = _pack_bf16_pair(a6, a7)
    tl.store(
        out_u64 + chunk * 2,
        p01.to(tl.uint64) | (p23.to(tl.uint64) << 32),
        mask=mask,
    )
    tl.store(
        out_u64 + chunk * 2 + 1,
        p45.to(tl.uint64) | (p67.to(tl.uint64) << 32),
        mask=mask,
    )


@triton.jit
def _multimem_push_allreduce_kernel(
    input_ptr,
    multicast_ptr,
    signal_pad_ptrs,
    output_ptr,
    total_chunks,
    part_chunks,
    SLOT_CHUNKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    ROTATE: tl.constexpr,
) -> None:
    # Entry barrier: every rank has finished the previous collective's reads on
    # this buffer before anyone pushes again (slot reuse across the 124 ARs in
    # one decode graph; same pattern as _all_gather_kernel_inner).
    _blockwise_barrier(signal_pad_ptrs, RANK, WORLD_SIZE, sem="relaxed")
    _sync_threads()

    pid = tl.program_id(axis=0)
    # NB: canonical tl.arange for the per-thread chunk index, NOT
    # _get_flat_tid(): Triton 3.3's uniformity analysis folds the pure
    # zero-arg inline-asm tid into a scalar when it flows into a tl.store
    # index (only lane 0 stores). The asm tid stays correct inside
    # _blockwise_barrier, which is where #4 uses it.
    tid = tl.arange(0, BLOCK_SIZE)
    nprog = tl.num_programs(axis=0)
    in_u64 = input_ptr.to(tl.pointer_type(tl.uint64))
    mc_u64 = multicast_ptr.to(tl.int64).to(tl.pointer_type(tl.uint64))

    # Push: one 128-bit multimem.st per thread per chunk into this rank's slot;
    # the switch fans the write out to all ranks' replicas (1xN wire traffic
    # instead of the 1.75xN pull).
    block_start = pid * BLOCK_SIZE
    while block_start < total_chunks:
        chunk = block_start + tid
        mask = chunk < total_chunks
        x, y, z, w = _local_ld_128(in_u64 + chunk * 2, mask)
        _multimem_st_128(mc_u64 + (RANK * SLOT_CHUNKS + chunk) * 2, x, y, z, w, mask)
        block_start += nprog * BLOCK_SIZE

    _sync_threads()
    # Exit barrier: all ranks' pushes are sys-visible before any rank reduces.
    _blockwise_barrier(signal_pad_ptrs, RANK, WORLD_SIZE, sem="acq_rel")

    # Local reduce: 8 local replicas, CAR packed_reduce order, one downcast.
    out_u64 = output_ptr.to(tl.pointer_type(tl.uint64))
    block_start = pid * BLOCK_SIZE
    while block_start < total_chunks:
        chunk = block_start + tid
        mask = chunk < total_chunks
        _car_reduce_from_slots(
            mc_u64,
            out_u64,
            chunk,
            part_chunks,
            SLOT_CHUNKS=SLOT_CHUNKS,
            WORLD_SIZE=WORLD_SIZE,
            ROTATE=ROTATE,
            mask=mask,
        )
        block_start += nprog * BLOCK_SIZE


@dataclass
class MultimemPushAllReduceState:
    group: dist.ProcessGroup
    rank_in_group: int
    world_size: int
    device: torch.device
    slot_bytes: int
    comm_buff: torch.Tensor
    # Rendezvous handle; stable for the buffer's lifetime, resolved once.
    symm_mem_hdl: Any


def create_push_ar_state(
    group: dist.ProcessGroup,
    rank_in_group: int,
    device: torch.device | None = None,
    slot_bytes: int = _MULTIMEM_AR_SLOT_BYTES,
) -> MultimemPushAllReduceState:
    """Allocate and rendezvous the push-AR symmetric buffer
    (world_size slots x slot_bytes). Collective: call once outside
    CUDA-graph capture with identical args on every rank."""
    assert type(group) is dist.ProcessGroup, f"Expected ProcessGroup, got {type(group)}"
    assert group.size() == _MULTIMEM_AR_WORLD_SIZE
    assert slot_bytes % _AR_CHUNK_BYTES == 0
    device = device or torch.device(f"cuda:{torch.cuda.current_device()}")

    # Pad holds _MAX_BLOCKS * world_size uint32 slots; max() never shrinks it.
    pad_bytes = _MAX_BLOCKS * group.size() * 4
    symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), pad_bytes))
    with torch.inference_mode(False), torch.no_grad():
        comm_buff = symm_mem.empty(
            (_MULTIMEM_AR_SLOTS * slot_bytes,), dtype=torch.uint8, device=device
        )
    hdl = symm_mem.rendezvous(comm_buff, group=group)
    assert hdl.rank == rank_in_group, (
        f"symm_mem handle rank {hdl.rank} != rank_in_group {rank_in_group}; the "
        f"push slot index would be wrong"
    )
    return MultimemPushAllReduceState(
        group=group,
        rank_in_group=rank_in_group,
        world_size=group.size(),
        device=device,
        slot_bytes=slot_bytes,
        comm_buff=comm_buff,
        symm_mem_hdl=hdl,
    )


class MultimemPushAllReduce:
    """Guarded multicast-push allreduce with deterministic CAR fallback.

    ``try_all_reduce`` returns the reduced tensor only when the full gate hits
    (world 8, bf16, contiguous, 16B aligned, 64 KiB <= nbytes <= 5 MiB,
    symmetric buffer rendezvoused with multicast on every rank); otherwise it
    returns None and the caller's untouched CAR path runs. The gate reads only
    TP-replicated quantities, and the build ends in a cpu-group agreement so
    all ranks either launch the barrier kernel together or none do — a
    half-multimem group would hang on the barrier and must never happen.

    Kill switch: ``SGLANG_DISABLE_MULTIMEM_PUSH_AR=1`` keeps the stock CAR
    behaviour without a rebuild.
    """

    _UNINIT = object()

    def __init__(
        self,
        group: dist.ProcessGroup,
        cpu_group: dist.ProcessGroup,
        rank_in_group: int,
        world_size: int,
        device: torch.device | None = None,
        *,
        enabled: bool = True,
    ):
        self._group = group
        self._cpu_group = cpu_group
        self._rank_in_group = rank_in_group
        self._world_size = world_size
        self._device = device
        self._warmed: set = set()  # rotation modes already JIT-launched eagerly
        ok = (
            enabled
            and world_size == _MULTIMEM_AR_WORLD_SIZE
            and not envs.SGLANG_DISABLE_MULTIMEM_PUSH_AR.get()
        )
        # None => CAR only; _UNINIT => build on first eligible eager call.
        self._state = self._UNINIT if ok else None

    def disable(self, reason: str) -> None:
        if self._state is not None:
            logger.warning("multimem push-AR disabled (%s); CAR path stays active", reason)
        self._state = None
        self._warmed.clear()

    def try_all_reduce(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        state = self._state
        if state is None:
            return None
        if x.dtype is not torch.bfloat16:
            return None
        nbytes = x.numel() * x.element_size()
        if nbytes < _MULTIMEM_AR_MIN_BYTES or nbytes > _MULTIMEM_AR_MAX_BYTES:
            return None
        if x.numel() % 8 != 0 or not x.is_contiguous():
            return None
        if x.data_ptr() % _AR_CHUNK_BYTES != 0:
            return None
        if state is self._UNINIT:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                # Collective rendezvous/agreement must never run under capture;
                # warmup eager steps build it before any graph is captured.
                return None
            state = self._build()
            self._state = state
            if state is None:
                return None
        if nbytes > state.slot_bytes:
            return None
        rotate = _car_emulated_rotation(nbytes)
        if (
            torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
            and rotate not in self._warmed
        ):
            # First launch of this specialization would JIT-compile under
            # capture; let CAR serve this one and compile on an eager step.
            return None
        out = torch.empty_like(x)
        total_chunks = nbytes // _AR_CHUNK_BYTES
        assert total_chunks >= _MULTIMEM_AR_SLOTS, (
            f"push-AR needs total_chunks >= { _MULTIMEM_AR_SLOTS }, got {total_chunks}"
        )
        hdl = state.symm_mem_hdl
        _multimem_push_allreduce_kernel[(_AR_BLOCKS, 1, 1)](
            input_ptr=x,
            multicast_ptr=hdl.multicast_ptr,
            signal_pad_ptrs=hdl.signal_pad_ptrs_dev,
            output_ptr=out,
            total_chunks=total_chunks,
            part_chunks=total_chunks // _MULTIMEM_AR_SLOTS,
            SLOT_CHUNKS=state.slot_bytes // _AR_CHUNK_BYTES,
            BLOCK_SIZE=_BLOCK_THREADS,
            RANK=hdl.rank,
            WORLD_SIZE=hdl.world_size,
            ROTATE=1 if rotate else 0,
            num_warps=_BLOCK_THREADS // 32,
        )
        self._warmed.add(rotate)
        return out

    def _agree(self, local_ok: bool) -> bool:
        """All-rank AND over the cpu group: everyone or nobody takes the
        multicast path (a split group would deadlock on the barrier)."""
        try:
            flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32)
            dist.all_reduce(flag, group=self._cpu_group)
            return int(flag.item()) == self._world_size
        except Exception as e:
            logger.warning("multimem push-AR agreement failed (%s); staying on CAR", e)
            return False

    def _build(self) -> Optional[MultimemPushAllReduceState]:
        local_ok = False
        state = None
        try:
            state = create_push_ar_state(
                group=self._group,
                rank_in_group=self._rank_in_group,
                device=self._device,
            )
            local_ok = (
                state.symm_mem_hdl.multicast_ptr != 0
                and state.symm_mem_hdl.world_size == self._world_size
            )
        except Exception as e:
            logger.warning("multimem push-AR build failed on rank %d (%s)", self._rank_in_group, e)
            local_ok = False
        if not self._agree(local_ok):
            return None
        logger.info(
            "multimem push-AR engaged: %d slots x %d B + %d B signal pad per rank "
            "(outside torch allocator; symm-mem footprint %d B/rank)",
            _MULTIMEM_AR_SLOTS,
            state.slot_bytes,
            _AR_BLOCKS * self._world_size * 4,
            _MULTIMEM_AR_SLOTS * state.slot_bytes + _AR_BLOCKS * self._world_size * 4,
        )
        return state
