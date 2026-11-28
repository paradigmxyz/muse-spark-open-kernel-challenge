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

from typing import Optional

import torch

from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
)
from sglang.srt.utils.common import ceil_align

# Architectures whose decoder layers route attention/MLP through
# layer boundaries with the standard participant linears, and for which SP
# has been validated. Other models reject --enable-layernorm-sp at construction.
# The mechanism is generic; extend the allowlist as families are validated.
MUSE_SP_ARCHITECTURES = frozenset({"MuseSparkForConditionalGeneration"})
SP_SUPPORTED_ARCHITECTURES = MUSE_SP_ARCHITECTURES | frozenset({"Qwen3ForCausalLM"})


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES


MUSE_TP_EXPERTS_SP_MIN_TOKENS = 1024


def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp.enabled``; runs once per worker after distributed
    setup, alongside ``initialize_dp_attention``."""
    from sglang.srt.runtime_context import get_exec

    architectures = model_config.hf_config.architectures
    get_flags().sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )
    get_flags().sp.min_tokens = (
        MUSE_TP_EXPERTS_SP_MIN_TOKENS
        if get_flags().sp.enabled
        and is_muse_spark_architecture(architectures[0])
        and get_exec().moe.moe_a2a_backend == "none"
        and not getattr(get_parallel(), "enable_megamoe_for_layernorm_sp", False)
        else 0
    )


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    With ``flags.sp.min_tokens`` it also needs that many ``num_tokens``.
    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not layernorm_sp_enabled() or forward_mode != ForwardMode.EXTEND:
        return False
    min_tokens = get_flags().sp.min_tokens
    if min_tokens > 0:
        if num_tokens is None:
            raise ValueError("runs_sp needs num_tokens when SP has a token minimum")
        return num_tokens >= min_tokens
    return True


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


def sp_launch_rows() -> Optional[int]:
    """Under SP, the chunk's token count: per-row kernels size their launch for it."""
    return _sp_state.num_tokens if getattr(get_forward(), "sp_active", False) else None


# --- entry scatter / exit gather (once per forward, at the boundary) ----------
def sp_entry_scatter(hidden_states: torch.Tensor, reduce: bool = False) -> torch.Tensor:
    """Shard the replicated ``[M, h]`` hidden states along the token dim.

    Pads M up to a multiple of tp_size; the padding rows are dropped by the exit
    gather. The input is replicated across the TP group, so this is a local slice.
    With ``reduce`` it is this rank's addend of a TP sum, reduce-scattered instead.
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
    if reduce:
        output = hidden_states.new_empty((padded // tp_size, *hidden_states.shape[1:]))
        tp_group.reduce_scatter_tensor(output, hidden_states.contiguous())
        return output
    return hidden_states.tensor_split(tp_size)[tp_group.rank_in_group].contiguous()


def sp_exit_gather(hidden_states: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens`` (dropping the entry-scatter padding)."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states[:num_tokens]
    hidden_states = hidden_states.contiguous()
    output = hidden_states.new_empty(
        (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
    )
    tp_group.all_gather_into_tensor(output, hidden_states)
    return output[:num_tokens]


def sp_own_rows(shards: list, num_tokens: int) -> torch.Tensor:
    group, n = get_parallel().tp_group, shards[0].shape[0]
    out = shards[0].new_empty(n * group.world_size, sum(s.shape[1] for s in shards))
    torch.cat(shards, 1, out=out[n * group.rank_in_group :][:n])
    return out[:num_tokens]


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
    if input_ids is None or not runs_sp(forward_mode, input_ids.shape[0]):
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


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    It does not apply to linears marked ``_sp_plain_collectives`` or below their token minimum.
    """
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
        or getattr(linear, "_sp_plain_collectives", False)
        or linear.bias is not None
        or not (
            sp_num_tokens() >= getattr(linear, "_sp_fused_min_tokens", 0)
            or sp_num_tokens() in getattr(linear, "_sp_fused_extra_tokens", ())
        )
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
    if sp_fused_matmul_eligible(linear):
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
        if num_tokens >= getattr(linear, "_sp_fused_min_tokens", 0):
            direct = direct_all_gather_matmul(input_parallel.contiguous(), linear.weight.t(), group_name)
            if direct is not None:
                return direct[:num_tokens]
        _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            input_parallel.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
            return_A=False,
        )
        return mm_outputs[0][:num_tokens]
    gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens)
    return linear.quant_method.apply(linear, gathered, bias)


_direct_rs_mailboxes: dict = {}
DIRECT_RS_ONE_STREAM_MIN_ROWS = 11264


def reserve_direct_matmul_reduce_scatter(
    group_name: str, max_rows: int, hidden_size: int, dtype: torch.dtype
) -> None:
    """Allocate the reduce-scatter mailbox and the all-gather box at load (symmetric memory cannot grow in a graph)."""
    import torch.distributed._symmetric_memory as symm_mem

    device = torch.cuda.current_device()
    box = symm_mem.empty(max_rows * hidden_size, dtype=dtype, device=device)
    handle = symm_mem.rendezvous(box, group_name)
    shard = symm_mem.empty(max_rows // handle.world_size * hidden_size, dtype=dtype, device=device)
    _direct_rs_mailboxes[group_name] = (
        box, handle, torch.cuda.Stream(), shard, symm_mem.rendezvous(shard, group_name)
    )


def direct_matmul_reduce_scatter(
    x: torch.Tensor, weight_t: torch.Tensor, group_name: str
) -> Optional[torch.Tensor]:
    """``fused_matmul_reduce_scatter(x, weight_t, "sum", 0, group_name)`` without copies, between two barriers;
    None if no mailbox fits."""
    from torch.distributed._symmetric_memory import reduce_partials

    entry = _direct_rs_mailboxes.get(group_name)
    if entry is None:
        return None
    box, handle, side = entry[:3]
    world, rank = handle.world_size, handle.rank
    rows, n = x.shape[0] // world, weight_t.shape[1]
    if x.dtype != box.dtype or world * rows * n > box.numel():
        return None
    shards = x.chunk(world)
    main = torch.cuda.current_stream()
    streams = (main,) if x.shape[0] >= DIRECT_RS_ONE_STREAM_MIN_ROWS else (main, side)
    handle.barrier(channel=0)
    side.wait_stream(main)
    for step in range(world):
        dst = (rank + step) % world
        out = handle.get_buffer(dst, (rows, n), box.dtype, rank * rows * n)
        with torch.cuda.stream(streams[step % len(streams)]):
            torch.mm(shards[dst], weight_t, out=out)
    main.wait_stream(side)
    handle.barrier(channel=0)
    partials = box[: world * rows * n].view(world, rows, n)
    return reduce_partials(
        partials, dim=0, reduce_op="sum", output_dtype=x.dtype, group_size=world
    )


def direct_all_gather_matmul(
    x: torch.Tensor, weight_t: torch.Tensor, group_name: str
) -> Optional[torch.Tensor]:
    """``fused_all_gather_matmul(x, [weight_t], 0, group_name, return_A=False)[1][0]``; None if no box fits."""
    entry = _direct_rs_mailboxes.get(group_name)
    if entry is None:
        return None
    _, _, side, box, handle = entry
    world, rank = handle.world_size, handle.rank
    rows, k = x.shape
    if x.dtype != box.dtype or rows * k > box.numel():
        return None
    main = torch.cuda.current_stream()
    box[: rows * k].view(rows, k).copy_(x)
    handle.barrier(channel=0)
    out = x.new_empty((world * rows, weight_t.shape[1]), dtype=weight_t.dtype)
    outs, pulled = out.chunk(world), x.new_empty((world - 1, rows, k))
    side.wait_stream(main)
    torch.mm(x, weight_t, out=outs[rank])
    for step in range(1, world):
        src = (rank + step) % world
        with torch.cuda.stream(side):
            pulled[step - 1].copy_(handle.get_buffer(src, (rows, k), box.dtype))
        main.wait_stream(side)
        torch.mm(pulled[step - 1], weight_t, out=outs[src])
    handle.barrier(channel=0)
    return out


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
    if sp_fused_matmul_eligible(linear):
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
        direct = direct_matmul_reduce_scatter(x, linear.weight.t(), group_name)
        if direct is not None:
            return direct
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x,
            linear.weight.t(),
            "sum",
            scatter_dim=0,
            group_name=group_name,
        )
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
