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
from sglang.srt.utils.common import ceil_align, is_sm90_supported, is_sm100_supported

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


SP_FP32_MIN_ROWS = 1024


def runs_sp(forward_mode, num_tokens: int) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    SP's reduce sums in FP32 (``sp_reduce_scatter``), so its precision matches or
    exceeds stock's all-reduce. ``num_tokens`` counts rows before the entry scatter,
    as stock's all-reduce sees them (the captured size under a prefill CUDA graph).

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND):
        return False
    row_bytes = get_flags().sp.reduce_row_bytes
    if not row_bytes:
        return True
    form = _stock_all_reduce_form(get_parallel().tp_group, num_tokens * row_bytes)
    if form == "nccl":
        return True
    return (
        form == "fp32" and num_tokens >= SP_FP32_MIN_ROWS and not is_sm100_supported()
    )


def _stock_all_reduce_form(group, nbytes: int) -> Optional[str]:
    if group._fi_workspace_hint is not None or any(
        comm is not None and not comm.disabled
        for comm in (group.pymscclpp_comm, group.qr_comm, group.pcie_ipc_comm)
    ):
        return None
    ca_comm, symm_comm = group.ca_comm, group.torch_symm_mem_comm
    if (
        ca_comm is not None and not ca_comm.disabled and nbytes <= ca_comm.max_size
    ) or (
        symm_comm is not None and not symm_comm.disabled and nbytes < symm_comm.max_size
    ):
        return "fp32"
    return "nccl"


def _sp_reduces_in_fp32(row_bytes: int) -> bool:
    return (
        bool(get_flags().sp.reduce_row_bytes)
        and _stock_all_reduce_form(get_parallel().tp_group, sp_num_tokens() * row_bytes)
        == "fp32"
    )


def sp_reduce_scatter(full: torch.Tensor) -> torch.Tensor:
    # g-bar: sum ``full`` over the TP group into this rank's rows. BF16/FP16 partials sum in FP32 and round
    # once, as the TP all-reduce does; NCCL's reduce-scatter would add them in their dtype.
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    rest = full.shape[1:]
    if full.dtype in (torch.bfloat16, torch.float16):
        ca_comm = _k3_pull_comm(sp_num_tokens() * rest.numel() * full.itemsize)
        if ca_comm is not None and full.dtype == torch.bfloat16:
            return _k3_reduce_scatter(ca_comm=ca_comm, full=full)
        recv = full.new_empty(full.shape)
        tp_group.all_to_all_single(recv.view(-1), full.reshape(-1))
        return recv.view(tp_size, -1, *rest).sum(dim=0)
    output = full.new_empty((full.shape[0] // tp_size, *rest))
    tp_group.reduce_scatter_tensor(output, full)
    return output


# K3 reduce-scatter: stock's first-shot multimem.ld_reduce (FP32 sum, one cast), so each shard is stock's bits.
# Both K3 kernels run on the all-reduce pull plane's semaphores (kimi_k3/comm/sp_collective.cuh).
_K3_WORLD_SIZE = 8
# Fastest grids at the 1,024-row bucket on 8xH200; one-GEMM: its 8,192-wide gather.
_K3_GATHER_GRIDS = ((64, 256), (32, 1024), (16, 512))
_K3_ONE_GEMM_GATHER_GRID = (32, 512)
# o_proj's K3 rows above stock's FP32 form: under K3's crossover with torch's op.
_K3_OPROJ_MAX_ROWS = 4096
_k3_buffers: dict[str, tuple[torch.Tensor, int]] = {}


def _k3_pull_comm(nbytes: int):
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    group = get_parallel().tp_group
    ca_comm = group.ca_comm
    if (
        group.world_size != _K3_WORLD_SIZE
        or not is_sm90_supported()
        or _stock_all_reduce_form(group, nbytes) != "fp32"
        or not isinstance(ca_comm, CustomAllReduceV2)
        or ca_comm.disabled
        or ca_comm.override_algo is not None
    ):
        return None
    config = ca_comm._pick_config(nbytes, ca_comm._can_use_graph())
    if config is None or not config.use_multicast:
        return None
    return ca_comm


def k3_owns_o_proj(linear, num_tokens: int) -> bool:
    return (
        _k3_pull_comm(num_tokens * linear.weight.shape[0] * linear.weight.itemsize)
        is not None
    )


def _k3_buffer(ca_comm, name: str, max_rows: int, width: int):
    # Symmetric buffer and multicast address, made by a collective on first use: every rank makes them in the
    # same order (the same forwards), and the prefill graphs' eager warmups make them before any capture.
    if name not in _k3_buffers:
        from sglang.kernels.ops.communication import sp_collective
        from sglang.srt.distributed.device_communicators.vocab_gather import (
            _alloc_symm,
        )

        sp_collective.register_comm(ca_comm.obj)
        with torch.inference_mode(False):
            buf, mc_ptr = _alloc_symm(
                get_parallel().tp_group, (max_rows, width), torch.bfloat16
            )
        assert mc_ptr != 0, "K3 SP buffer has no multicast address"
        _k3_buffers[name] = (buf, mc_ptr)
    return _k3_buffers[name]


def _k3_max_rows(ca_comm, row_bytes: int) -> int:
    return ceil_align(ca_comm.max_pull_size // row_bytes, _K3_WORLD_SIZE)


def _k3_reduce_scatter(ca_comm, full: torch.Tensor) -> torch.Tensor:
    from sglang.kernels.ops.communication import sp_collective

    rows = full.shape[0]
    width = full[0].numel()
    staged, mc_ptr = _k3_buffer(
        ca_comm=ca_comm,
        name=f"sp_small_rs_{width}",
        max_rows=max(
            _k3_max_rows(ca_comm=ca_comm, row_bytes=width * 2), _K3_OPROJ_MAX_ROWS
        ),
        width=width,
    )
    # Peers read ``staged`` (multicast) until the kernel's closing barrier waits for every rank's reads;
    # the next write to it comes later on this stream, so it cannot race a peer's read.
    staged = staged[:rows]
    staged.copy_(full.view(rows, width))
    output = full.new_empty((rows // _K3_WORLD_SIZE, *full.shape[1:]))
    num_blocks = min(ca_comm.config.num_pull_blocks, max(1, staged.nbytes >> 18))
    return sp_collective.reduce_scatter_pull(
        _K3_WORLD_SIZE,
        staged,
        output,
        input_mc_ptr=mc_ptr,
        tuning=sp_collective.Tuning(num_blocks, 512),
    )


def sp_gather_moe_inputs(
    expert_input: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tensors = (expert_input, topk_scores, topk_ids)
    row_bytes = expert_input.shape[1] * expert_input.itemsize
    ca_comm = (
        _k3_pull_comm(sp_num_tokens() * row_bytes)
        if expert_input.dtype == torch.bfloat16
        else None
    )
    if ca_comm is None:
        return tuple(sp_exit_gather(t, num_tokens=num_tokens) for t in tensors)
    from sglang.kernels.ops.communication import sp_collective

    max_rows = _k3_max_rows(ca_comm=ca_comm, row_bytes=row_bytes)
    gathered = []
    for t, grid in zip(tensors, _K3_GATHER_GRIDS):
        shard = t.contiguous().view(torch.bfloat16)
        width = shard.shape[1]
        output, mc_ptr = _k3_buffer(
            ca_comm=ca_comm,
            name=f"sp_small_ag_{t.dtype}_{width}",
            max_rows=max_rows,
            width=width,
        )
        # The caller reads this view before the next gather into it, a layer later on this stream; a peer
        # stores into it only after this rank's next call reaches the kernel's opening barrier.
        output = output[: shard.shape[0] * _K3_WORLD_SIZE]
        sp_collective.all_gather_direct(
            _K3_WORLD_SIZE,
            shard,
            output,
            output_mc_ptr=mc_ptr,
            tuning=sp_collective.Tuning(*grid),
        )
        gathered.append(output.view(t.dtype)[:num_tokens])
    return tuple(gathered)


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
    output = hidden_states.new_empty(
        (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
    )
    tp_group.all_gather_into_tensor(output, hidden_states)
    return output[:num_tokens]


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
    """
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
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
    tile-gated all-gather; other models retain their existing implementation;
    at most ``linear.sp_one_gemm_max_rows`` rows gather first (through K3's direct
    gather where it takes the bytes), then one GEMM.
    """
    num_tokens = sp_num_tokens()
    if sp_fused_matmul_eligible(linear) and num_tokens > linear.sp_one_gemm_max_rows:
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
        )
        return mm_outputs[0][:num_tokens]
    row_bytes = input_parallel.shape[1] * input_parallel.itemsize
    ca_comm = (
        _k3_pull_comm(num_tokens * row_bytes)
        if num_tokens <= linear.sp_one_gemm_max_rows
        and input_parallel.dtype == torch.bfloat16
        else None
    )
    if ca_comm is None:
        gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens)
        return linear.quant_method.apply(linear, gathered, bias)
    from sglang.kernels.ops.communication import sp_collective

    shard = input_parallel.contiguous()
    output, mc_ptr = _k3_buffer(
        ca_comm=ca_comm,
        name="sp_small_ag_qkv",
        max_rows=_k3_max_rows(ca_comm=ca_comm, row_bytes=row_bytes),
        width=shard.shape[1],
    )
    # Read only by the GEMM below; a peer stores here only after our next gather's opening barrier.
    gathered = sp_collective.all_gather_direct(
        _K3_WORLD_SIZE,
        shard,
        output[: shard.shape[0] * _K3_WORLD_SIZE],
        output_mc_ptr=mc_ptr,
        tuning=sp_collective.Tuning(*_K3_ONE_GEMM_GATHER_GRID),
    )
    return linear.quant_method.apply(linear, gathered[:num_tokens], bias)


def row_parallel_gbar_matmul(linear, input_: torch.Tensor, bias) -> torch.Tensor:
    """Megatron SP g-bar for a RowParallelLinear participant (o_proj / down).

    Computes ``input_ @ weight.T`` and reduce-scatters (sum) the result across the
    TP group along dim 0, leaving this rank's ``[M_pad/tp, h]`` shard. The token
    dim is padded to a multiple of tp_size (padding rows are zeros, dropped by the
    exit gather). Eligible Muse Spark layers use one CUTLASS GEMM with a
    multicast reduce-scatter epilogue; other eligible layers use torch's fused
    op, ``sp_reduce_scatter`` where stock's all-reduce sums in FP32, or K3.
    """
    tp_size = linear.tp_group.world_size if linear.tp_group is not None else 1
    use_cutlass = getattr(linear, "_sp_use_cutlass", False)
    engine = linear.sp_o_proj_engine
    if (
        engine is not None
        and engine.o_proj_active
        and not k3_owns_o_proj(linear, sp_num_tokens())
    ):
        if (
            sp_fused_matmul_eligible(linear)
            and not use_cutlass
            and not _sp_reduces_in_fp32(linear.weight.shape[0] * linear.weight.itemsize)
        ):
            torch.distributed._symmetric_memory.get_symm_mem_workspace(
                get_parallel().tp_group.device_group.group_name,
                min_size=2
                * (ceil_align(input_.shape[0], tp_size) // tp_size)
                * linear.weight.shape[0]
                * input_.element_size(),
            )
        return engine.o_proj(input_, layer=linear.sp_o_proj_layer)
    x = input_.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    if sp_fused_matmul_eligible(linear):
        if use_cutlass:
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
        if not _sp_reduces_in_fp32(linear.weight.shape[0] * linear.weight.itemsize):
            if (
                x.dtype == torch.bfloat16
                and padded <= _K3_OPROJ_MAX_ROWS
                and k3_owns_o_proj(linear, SP_FP32_MIN_ROWS)
            ):
                return _k3_reduce_scatter(
                    ca_comm=get_parallel().tp_group.ca_comm,
                    full=linear.quant_method.apply(linear, x, bias),
                )
            group_name = get_parallel().tp_group.device_group.group_name
            return torch.ops.symm_mem.fused_matmul_reduce_scatter(
                x,
                linear.weight.t(),
                "sum",
                scatter_dim=0,
                group_name=group_name,
            )
    return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias))
