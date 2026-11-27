# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Megatron-style LayerNorm sequence parallelism (SP, arXiv:2205.05198).

Under pure tensor parallelism the row-parallel ``all_reduce`` is algebraically a
``reduce_scatter`` (g-bar) followed by an ``all_gather`` (g). Splitting it that
way lets the LayerNorm / residual regions run on sequence-sharded activations --
each rank holds 1/tp of the tokens -- which cuts the transient activation memory
of long-context prefill with no extra communication volume (all_reduce and
reduce_scatter+all_gather move the same bytes).

Everything SP lives here so the feature stays decoupled from model code and from
``dp_attention.py``:

  - which models opt in (the Qwen3-dense allowlist) and config validation,
  - the per-forward ``sp_active`` flag (a ForwardFlags bool) read at depth by the
    participant linears and the layer-boundary batch selector,
  - the entry-scatter / exit-gather collectives, and
  - the fused matmul + collective fast-paths for the participant linears.

SP runs for prefill (EXTEND) only and is off by default; with the flag off,
nothing in this module executes.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional, Sequence

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
)
from sglang.srt.utils.common import ceil_align

logger = logging.getLogger(__name__)

# Architectures whose decoder layers route attention/MLP through
# layer boundaries with the standard participant linears, and for which SP
# has been validated. Other models reject --enable-layernorm-sp at construction.
# The mechanism is generic; extend the allowlist as families are validated.
MUSE_SP_ARCHITECTURES = frozenset({"MuseSparkForConditionalGeneration"})
SP_SUPPORTED_ARCHITECTURES = MUSE_SP_ARCHITECTURES | frozenset({"Qwen3ForCausalLM"})


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES


def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp.enabled``; runs once per worker after distributed
    setup, alongside ``initialize_dp_attention``."""
    architectures = model_config.hf_config.architectures
    get_flags().sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND


class _SPForwardState:
    """Real (unpadded) token count of the current SP forward.

    An instance attribute, not a ForwardFlags int slot: this is read inside
    torch.compile-traced linear code, where dynamo gives an attribute-source int
    automatic-dynamic, while a dict-slot int recompiles per sequence length.
    """

    num_tokens: int = 0


_sp_state = _SPForwardState()


def set_sp_num_tokens(num_tokens: int) -> None:
    _sp_state.num_tokens = num_tokens


def sp_num_tokens() -> int:
    return _sp_state.num_tokens


# --- entry scatter / exit gather (once per forward, at the boundary) ----------
def sp_entry_scatter(hidden_states: torch.Tensor) -> torch.Tensor:
    """Shard the replicated ``[M, h]`` hidden states along the token dim.

    Pads M up to a multiple of tp_size; the padding rows are dropped by the exit
    gather. The input is replicated across the TP group, so this is a local slice.
    """
    num_tokens = hidden_states.shape[0]
    set_sp_num_tokens(num_tokens)
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        hidden_states = torch.nn.functional.pad(
            hidden_states, (0, 0, 0, padded - num_tokens)
        )
    return hidden_states.tensor_split(tp_size)[tp_group.rank_in_group].contiguous()


def sp_exit_gather(hidden_states: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens`` (dropping the entry-scatter padding)."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states[:num_tokens]
    hidden_states = hidden_states.contiguous()
    if _push_rs.exit_gather and _push_ag_fits(hidden_states, comm=tp_group.ca_comm):
        return _push_all_gather(hidden_states)[:num_tokens]
    output = hidden_states.new_empty(
        (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
    )
    tp_group.all_gather_into_tensor(output, hidden_states)
    return output[:num_tokens]


def sp_all_gather_rows(shard: torch.Tensor) -> torch.Tensor:
    tp_group = get_parallel().tp_group
    if tp_group.world_size == 1:
        return shard
    shard = shard.contiguous()
    if _push_rs.all_gather and _push_ag_fits(shard, comm=tp_group.ca_comm):
        return _push_all_gather(shard)
    output = shard.new_empty((shard.shape[0] * tp_group.world_size, *shard.shape[1:]))
    tp_group.all_gather_into_tensor(output, shard)
    return output


def sp_rows_packable(shards: Sequence[torch.Tensor]) -> bool:
    rows = shards[0].shape[0]
    return all(s.dim() >= 2 and s.shape[0] == rows for s in shards)


def sp_all_gather_rows_packed(shards: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    tp_group = get_parallel().tp_group
    if tp_group.world_size == 1:
        return list(shards)
    if _push_rs.packed_gather and _push_packed_fits(shards, comm=tp_group.ca_comm):
        return _push_packed_all_gather(shards)
    rows = shards[0].shape[0]
    pieces = [s.contiguous().flatten(1).view(torch.uint8) for s in shards]
    pad = -sum(p.shape[1] for p in pieces) % 16
    if pad:
        pieces.append(pieces[0].new_zeros((rows, pad)))
    gathered = sp_all_gather_rows(torch.cat(pieces, dim=1).view(torch.int32)).view(
        torch.uint8
    )
    outputs, col = [], 0
    for shard, piece in zip(shards, pieces):
        out = gathered[:, col : col + piece.shape[1]].contiguous().view(shard.dtype)
        outputs.append(out.view(gathered.shape[0], *shard.shape[1:]))
        col += piece.shape[1]
    return outputs


def sp_reduce_scatter_rows(full: torch.Tensor) -> torch.Tensor:
    tp_group = get_parallel().tp_group
    if tp_group.world_size == 1:
        return full
    full = full.contiguous()
    rows = full.shape[0] // tp_group.world_size
    ca_comm = tp_group.ca_comm
    if ca_comm is not None and not ca_comm.disabled:
        custom_ar = ca_comm.should_custom_ar(full)
        if (
            (custom_ar or _push_rs.full_slot)
            and _push_rs.comm is ca_comm
            and _push_rs_fits(full=full, comm=ca_comm)
        ):
            return _push_reduce_scatter(full, rows=rows)
        if custom_ar:
            rank = tp_group.rank_in_group
            return tp_group.all_reduce(full)[rank * rows : (rank + 1) * rows]
    output = full.new_empty((rows, *full.shape[1:]))
    tp_group.reduce_scatter_tensor(output, full)
    return output


class _PushReduceScatterState:
    comm = obj = None
    full_slot = False
    all_gather = exit_gather = packed_gather = False


_push_rs = _PushReduceScatterState()
_PUSH_RS_BLOCKS, _PUSH_RS_THREADS = 128, 512
# Above this shard size the push all-gather gains < 5% over NCCL on 8 H200s (0.61 x at 2.3 MB, 0.95 x at 4.2 MB).
_PUSH_AG_MAX_BYTES = 3 << 20
_SELF_TEST_TIMEOUT_S = 120


def push_reduce_scatter_on() -> bool:
    return _push_rs.comm is not None


def sp_embed_rows(input_ids: torch.Tensor, *, embedding, norm) -> torch.Tensor:
    tp_group = get_parallel().tp_group
    num_tokens = input_ids.shape[0]
    rows = ceil_align(num_tokens, tp_group.world_size) // tp_group.world_size
    padded_ids = torch.nn.functional.pad(
        input_ids, (0, rows * tp_group.world_size - num_tokens)
    )
    partial = embedding.forward_partial(padded_ids)
    own = sp_reduce_scatter_rows(partial)
    start = tp_group.rank_in_group * rows
    partial[start : start + rows].copy_(norm(own))
    return partial[:num_tokens]


def _push_rs_fits(full: torch.Tensor, comm) -> bool:
    local_bytes = full.numel() * full.element_size() // comm.world_size
    return (
        comm.obj is _push_rs.obj
        and full.dtype == torch.bfloat16
        and full.shape[0] % comm.world_size == 0
        and local_bytes % 16 == 0
        and 0 < local_bytes <= comm.max_push_size
    )


def _push_ag_fits(shard: torch.Tensor, comm) -> bool:
    local_bytes = shard.numel() * shard.element_size()
    return (
        comm is _push_rs.comm
        and comm.obj is _push_rs.obj
        and shard.dtype == torch.bfloat16
        and shard.dim() == 2
        and local_bytes % 16 == 0
        and 0 < local_bytes <= min(comm.max_push_size, _PUSH_AG_MAX_BYTES)
    )


def _push_tuning(comm):
    from sglang.kernels.ops.communication import sp_collective

    return sp_collective.Tuning(
        num_blocks=min(_PUSH_RS_BLOCKS, comm.config.num_push_blocks - 1),
        block_size=_PUSH_RS_THREADS,
    )


def _push_reduce_scatter(full: torch.Tensor, *, rows: int) -> torch.Tensor:
    from sglang.kernels.ops.communication import sp_collective

    comm = _push_rs.comm
    output = full.new_empty((rows, *full.shape[1:]))
    return sp_collective.reduce_scatter_res(
        comm.world_size, full, output, tuning=_push_tuning(comm)
    )


def _push_all_gather(shard: torch.Tensor) -> torch.Tensor:
    from sglang.kernels.ops.communication import sp_collective

    comm = _push_rs.comm
    output = shard.new_empty((comm.world_size * shard.shape[0], *shard.shape[1:]))
    return sp_collective.all_gather(
        comm.world_size, shard, output, tuning=_push_tuning(comm)
    )


def _packed_layout(shards: Sequence[torch.Tensor]) -> tuple[int, list[int]]:
    raw = shards[0].dtype == torch.bfloat16
    coded = shards[1:] if raw else shards
    if not 1 <= len(coded) <= 2 or any(s.dim() != 2 for s in shards):
        return 0, []
    if raw and shards[0].shape[1] % 2:
        return 0, []
    if any(s.dtype == torch.bfloat16 or s.shape[1] * s.element_size() % 4 for s in coded):
        return 0, []
    words = [s.shape[1] * s.element_size() // 4 for s in coded]
    return (shards[0].shape[1] // 2 if raw else 0), words


def _packed_words(raw_words: int, coded_words: Sequence[int]) -> int:
    return -(-(raw_words + 2 * sum(coded_words)) // 4) * 4


def _push_packed_fits(shards: Sequence[torch.Tensor], comm) -> bool:
    raw_words, coded_words = _packed_layout(shards)
    if not coded_words or comm is not _push_rs.comm or comm.obj is not _push_rs.obj:
        return False
    local_bytes = shards[0].shape[0] * _packed_words(raw_words, coded_words) * 4
    return 0 < local_bytes <= min(comm.max_push_size, _PUSH_AG_MAX_BYTES)


def _push_packed_all_gather(shards: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    from sglang.kernels.ops.communication import muse_spark_push_codec as codec

    raw_words, coded_words = _packed_layout(shards)
    pieces = [s.contiguous().view(torch.int32) for s in shards]
    raw = pieces.pop(0) if raw_words else None
    packed = codec.encode(raw, pieces, words=_packed_words(raw_words, coded_words))
    gathered = _push_all_gather(packed.view(torch.bfloat16)).view(torch.int32)
    raw, coded = codec.decode(gathered, raw_words=raw_words, coded_words=coded_words)
    outputs = ([raw] if raw is not None else []) + coded
    return [o.view(s.dtype) for o, s in zip(outputs, shards)]


def _packed_test_shards(peer: int, rows: int, device) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator(device=device).manual_seed(peer + 101)
    words = torch.randint(-(2**31), 2**31 - 1, (rows, 16), generator=gen, device=device)
    special = torch.tensor(
        [0, -(2**31), 0x8000, -1, 2**31 - 1, -65536, 0xFFFF, 1], device=device
    )
    words[:, :8] = special.roll(peer)
    words = words.to(torch.int32)
    return (
        _self_test_part(peer, rows, device),
        words[:, :8].contiguous().view(torch.float32),
        words[:, 8:].contiguous(),
    )


def _push_packed_build(*, device) -> Optional[str]:
    from sglang.kernels.ops.communication import muse_spark_push_codec as codec

    shards = _packed_test_shards(0, 4, device)
    raw_words, coded_words = _packed_layout(shards)
    pieces = [s.view(torch.int32) for s in shards]
    packed = codec.encode(
        pieces[0], pieces[1:], words=_packed_words(raw_words, coded_words)
    )
    if not bool((packed[:, raw_words : raw_words + 2 * sum(coded_words)] != 0).all()):
        return "a coded word is zero"
    raw, coded = codec.decode(packed, raw_words=raw_words, coded_words=coded_words)
    outs = coded if raw is None else [raw, *coded]
    if not all(bool(torch.equal(x, y)) for x, y in zip(outs, pieces)):
        return "local round trip differs"
    return None


def _push_packed_self_test(*, tp_group, comm) -> Optional[str]:
    world, rank, dev = tp_group.world_size, tp_group.rank_in_group, comm.device
    outs = [_push_packed_all_gather(_packed_test_shards(rank, n, dev)) for n in (64, 2)]
    _wait_or_exit(rank)
    for n, out in zip((64, 2), outs):
        for p in range(world):
            ref = _packed_test_shards(p, n, dev)
            got = [o[p * n : (p + 1) * n] for o in out]
            rows, want = got[0].view(torch.int16), ref[0].view(torch.int16)
            if not bool(((rows == want) | (want == 0) & (rows == -32768)).all()):
                return f"rank {p}'s packed rows of {n} differ"
            if not all(
                bool(torch.equal(g.view(torch.int32), r.view(torch.int32)))
                for g, r in zip(got[1:], ref[1:])
            ):
                return f"rank {p}'s coded words of {n} differ"
    return None


def _self_test_part(peer: int, rows: int, device) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(peer + 1)
    part = torch.randn((rows, 8), generator=gen, device=device)
    part[: rows // 2] = 0
    return part.to(torch.bfloat16)


def _wait_or_exit(rank: int) -> None:
    done, deadline = torch.cuda.Event(), time.monotonic() + _SELF_TEST_TIMEOUT_S
    done.record()
    while not done.query():
        if time.monotonic() > deadline:
            logger.error(
                "Muse SP push reduce-scatter: self-test timed out on rank %d after %d s, exiting",
                rank,
                _SELF_TEST_TIMEOUT_S,
            )
            logging.shutdown()
            os._exit(1)
        time.sleep(0.01)


def _push_rs_self_test(*, tp_group, comm, full_slot: bool = False) -> Optional[str]:
    world, rank, dev = tp_group.world_size, tp_group.rank_in_group, comm.device
    largest = comm.max_push_size
    if not full_slot:
        largest = min(largest, comm.max_size // world)
    sizes, outs = (largest // 16, 2, 2), []
    for i, n in enumerate(sizes):
        if i == 2:
            ar = tp_group.all_reduce(torch.ones((4096, 8), dtype=torch.bfloat16, device=dev))
        outs.append(_push_reduce_scatter(_self_test_part(rank, world * n, dev), rows=n))
    _wait_or_exit(rank)
    if not bool((ar == world).all()):
        return "stock all-reduce differs"
    for n, out in zip(sizes, outs):
        part = (_self_test_part(p, world * n, dev)[rank * n : (rank + 1) * n] for p in range(world))
        ref = sum(x.float() for x in part).to(torch.bfloat16).view(torch.int16)
        out = out.view(torch.int16)
        if not bool(((out == ref) | ((out & 0x7FFF) == 0) & ((ref & 0x7FFF) == 0)).all()):
            return f"shard of {n * 16} B differs from the FP32 reference"
    return None


def _push_ag_self_test(*, tp_group, comm) -> Optional[str]:
    world, rank, dev = tp_group.world_size, tp_group.rank_in_group, comm.device
    sizes, outs = (comm.max_push_size // 16, 2, 2), []
    for i, n in enumerate(sizes):
        if i == 2:
            rs = _push_reduce_scatter(_self_test_part(rank, world * 2, dev), rows=2)
            ar = tp_group.all_reduce(torch.ones((4096, 8), dtype=torch.bfloat16, device=dev))
        outs.append(_push_all_gather(_self_test_part(rank, n, dev)))
    _wait_or_exit(rank)
    if not bool((ar == world).all()):
        return "stock all-reduce differs"
    part = (_self_test_part(p, world * 2, dev)[rank * 2 : rank * 2 + 2] for p in range(world))
    ref = sum(x.float() for x in part).to(torch.bfloat16).view(torch.int16)
    rs = rs.view(torch.int16)
    if not bool(((rs == ref) | ((rs & 0x7FFF) == 0) & ((ref & 0x7FFF) == 0)).all()):
        return "push reduce-scatter between the all-gathers differs"
    for n, out in zip(sizes, outs):
        for p, got in enumerate(out.view(torch.int16).split(n)):
            ref = _self_test_part(p, n, dev).view(torch.int16)
            if not bool(((got == ref) | (ref == 0) & (got == -32768)).all()):
                return f"rank {p}'s shard of {n * 16} B differs"
    return None


def setup_push_reduce_scatter() -> None:
    import torch.distributed as dist

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.layers.muse_spark.muse_spark_rank_agree import first_failed_step

    tp_group = get_parallel().tp_group
    comm, rank = tp_group.ca_comm, tp_group.rank_in_group
    if tp_group.world_size == 1:
        return
    full_slot = envs.SGLANG_ENABLE_MUSE_SPARK_SP_PUSH_REDUCE_SCATTER_FULL_SLOT.get()
    all_gather = envs.SGLANG_ENABLE_MUSE_SPARK_SP_PUSH_ALL_GATHER.get()
    packed = all_gather and envs.SGLANG_ENABLE_MUSE_SPARK_SP_PUSH_PACKED_GATHER.get()

    def build() -> Optional[str]:
        if not isinstance(comm, CustomAllReduceV2) or comm.disabled:
            return "no custom all-reduce"
        if comm.config.num_push_blocks < 2 or comm.max_push_size < 32:
            return "push grid below 2 blocks or push slot below 32 B"
        from sglang.kernels.ops.communication import sp_collective

        sp_collective._jit_module(comm.world_size)
        sp_collective.register_comm(comm.obj)
        _push_rs.comm, _push_rs.obj = comm, comm.obj
        return None

    def test(full: bool = False) -> Optional[str]:
        return _push_rs_self_test(tp_group=tp_group, comm=comm, full_slot=full)

    def all_gather_build() -> Optional[str]:
        from sglang.kernels.ops.communication.muse_spark_all_gather import multicast_ok

        return None if multicast_ok(comm) else "no multicast push plane"

    steps = [("build", build), ("self-test", test)]
    if full_slot:
        steps.append(("full-slot self-test", lambda: test(True)))
    if all_gather:
        steps.append(("all-gather build", all_gather_build))
        steps.append(
            (
                "all-gather self-test",
                lambda: _push_ag_self_test(tp_group=tp_group, comm=comm),
            )
        )
    if packed:
        steps.append(("packed build", lambda: _push_packed_build(device=comm.device)))
        steps.append(
            (
                "packed self-test",
                lambda: _push_packed_self_test(tp_group=tp_group, comm=comm),
            )
        )
    failed = first_failed_step(
        what="Muse SP push reduce-scatter",
        steps=steps,
        cpu_group=tp_group.cpu_group,
        rank=rank,
    )
    failed_step = None if failed is None else failed[0]
    packed_failed = failed_step in ("packed build", "packed self-test")
    rs_passed = failed_step in (None, "all-gather build") or packed_failed
    if failed_step in ("build", "self-test", "all-gather self-test"):
        _push_rs.comm = None
    _push_rs.full_slot = full_slot and rs_passed
    _push_rs.all_gather = all_gather and (failed is None or packed_failed)
    _push_rs.packed_gather = packed and failed is None
    _push_rs.exit_gather = (
        _push_rs.all_gather and envs.SGLANG_ENABLE_MUSE_SPARK_SP_PUSH_EXIT_GATHER.get()
    )
    if failed_step not in (None, "build", "all-gather build", "packed build"):
        torch.cuda.synchronize()
        dist.barrier(group=tp_group.cpu_group)
        comm._push_workspaces[comm.rank].zero_()
        torch.cuda.synchronize()
        dist.barrier(group=tp_group.cpu_group)
    if rank == 0:
        if rs_passed:
            logger.info(
                "Muse SP push reduce-scatter: on (self-test passed; shards <= %d KB%s)",
                comm.max_push_size // 1024,
                ", full slot" if _push_rs.full_slot else "",
            )
        elif _push_rs.comm is None:
            logger.warning("Muse SP push reduce-scatter: off (%s: %s)", *failed)
        if _push_rs.all_gather:
            logger.info(
                "Muse SP push all-gather: on (%d B max shard%s%s)",
                min(comm.max_push_size, _PUSH_AG_MAX_BYTES),
                ", exit gathers" if _push_rs.exit_gather else "",
                ", packed gathers" if _push_rs.packed_gather else "",
            )
        elif all_gather:
            logger.warning("Muse SP push all-gather: off (%s: %s)", *failed)
        if packed_failed:
            logger.warning("Muse SP push packed gathers: off (%s: %s)", *failed)


def maybe_exit_gather(
    *,
    hidden_states: torch.Tensor,
    hidden_states_before_norm: Optional[torch.Tensor],
    input_ids: Optional[torch.Tensor],
    forward_mode,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Undo the sequence sharding before the LM head, and leave the region.

    No-op unless this forward runs SP. The token count comes from ``input_ids``
    and the predicate from ``runs_sp``, so this stays correct on CUDA graph
    replay, where the writes made inside the captured region do not re-execute.
    """
    if not runs_sp(forward_mode) or input_ids is None:
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]
    hidden_states = sp_exit_gather(hidden_states, num_tokens=num_tokens)
    if hidden_states_before_norm is not None:
        hidden_states_before_norm = sp_exit_gather(
            hidden_states_before_norm, num_tokens=num_tokens
        )
    get_forward().set("sp_active", False)
    return hidden_states, hidden_states_before_norm


# --- fused matmul + collective fast-paths for the participant linears ---------
# Fused matmul+reduce-scatter (g-bar) and all-gather+matmul (g) overlap the
# collective with the GEMM. Availability is probed once at import; TP groups are
# registered for symmetric memory lazily by the fused ops on first use (the old
# enable_symm_mem_for_group is a deprecated no-op), so we only import the module
# to register the torch.ops.symm_mem namespace the probe checks. NVLink/NVSwitch.
try:
    import torch.distributed._symmetric_memory  # noqa: F401

    _HAS_TORCH_SYMM_MEM_FUSED = hasattr(
        torch.ops.symm_mem, "fused_matmul_reduce_scatter"
    ) and hasattr(torch.ops.symm_mem, "fused_all_gather_matmul")
except Exception:
    _HAS_TORCH_SYMM_MEM_FUSED = False


_FUSED_ALL_GATHER_MIN_TOKENS = 4096
_FUSED_REDUCE_SCATTER_MIN_TOKENS = 8192


def torch_fused_matmul_available() -> bool:
    return _HAS_TORCH_SYMM_MEM_FUSED


def reserve_fused_matmul_workspace(
    *, max_tokens: int, width: int, dtype: torch.dtype
) -> int:
    from torch.distributed._symmetric_memory import get_symm_mem_workspace

    tp_group = get_parallel().tp_group
    rows = ceil_align(max_tokens, tp_group.world_size) // tp_group.world_size
    get_symm_mem_workspace(
        tp_group.device_group.group_name, min_size=2 * rows * width * dtype.itemsize
    )
    return rows


def _fused_in_range(linear, rows: int, min_tokens: int) -> bool:
    max_rows = getattr(linear, "_sp_fused_max_rows", None)
    if max_rows is None:
        return True
    tokens = rows * get_parallel().tp_group.world_size
    return rows <= max_rows and tokens >= min_tokens


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    """
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
        or getattr(linear, "_sp_fused_max_rows", None) == 0
        or linear.bias is not None
    ):
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return False
    return linear.weight.dtype in (torch.bfloat16, torch.float16)


def column_parallel_g_matmul(
    linear, input_parallel: torch.Tensor, bias
) -> torch.Tensor:
    """Megatron SP g for a ColumnParallelLinear participant (qkv / gate_up).

    The input is this rank's sequence shard ``[M_pad/tp, K]``; all-gather it back
    to the full sequence, matmul, and narrow to the real token count (recorded at
    the entry scatter). Eligible Muse Spark layers use one CUTLASS GEMM with
    tile-gated all-gather; other models retain their existing implementation.
    """
    num_tokens = sp_num_tokens()
    if sp_fused_matmul_eligible(linear) and _fused_in_range(
        linear, input_parallel.shape[0], _FUSED_ALL_GATHER_MIN_TOKENS
    ):
        if getattr(linear, "_sp_use_cutlass", False):
            from sglang.kernels.ops.communication.sp_collective_gemm import (
                all_gather_matmul,
            )
            from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
                sp_collective_gemm_workspace,
            )

            return all_gather_matmul(
                input_parallel.contiguous(),
                linear.weight,
                get_parallel().tp_group.device_group,
                workspace=sp_collective_gemm_workspace,
            )[:num_tokens]
        group_name = get_parallel().tp_group.device_group.group_name
        _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            input_parallel.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
            return_A=getattr(linear, "_sp_fused_max_rows", None) is None,
        )
        return mm_outputs[0][:num_tokens]
    gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens)
    return linear.quant_method.apply(linear, gathered, bias)


def row_parallel_gbar_matmul(linear, input_: torch.Tensor, bias) -> torch.Tensor:
    """Megatron SP g-bar for a RowParallelLinear participant (o_proj / down).

    Computes ``input_ @ weight.T`` and reduce-scatters (sum) the result across the
    TP group along dim 0, leaving this rank's ``[M_pad/tp, h]`` shard. The token
    dim is padded to a multiple of tp_size (padding rows are zeros, dropped by the
    exit gather). Eligible Muse Spark layers use one CUTLASS GEMM with a
    multicast reduce-scatter epilogue; other models retain their existing path.
    """
    tp_size = linear.tp_group.world_size if linear.tp_group is not None else 1
    x = input_.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    wgo_res = getattr(linear, "_wgo_res", None)
    if wgo_res is not None and wgo_res[0].fits(padded):
        return wgo_res[0].matmul(x, wgo_res[1])
    if sp_fused_matmul_eligible(linear) and _fused_in_range(
        linear, padded // tp_size, _FUSED_REDUCE_SCATTER_MIN_TOKENS
    ):
        if getattr(linear, "_sp_use_cutlass", False):
            from sglang.kernels.ops.communication.sp_collective_gemm import (
                matmul_reduce_scatter,
            )
            from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
                sp_collective_gemm_workspace,
            )

            return matmul_reduce_scatter(
                x,
                linear.weight,
                get_parallel().tp_group.device_group,
                workspace=sp_collective_gemm_workspace,
            )
        group_name = get_parallel().tp_group.device_group.group_name
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x,
            linear.weight.t(),
            "sum",
            scatter_dim=0,
            group_name=group_name,
        )
    full = linear.quant_method.apply(linear, x, bias)
    if getattr(linear, "_sp_fused_max_rows", None) is not None:
        return sp_reduce_scatter_rows(full)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
