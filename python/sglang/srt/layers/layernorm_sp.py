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
from typing import Optional

import torch

from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
)
from sglang.srt.utils.common import ceil_align, print_info_once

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


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only, and more
    than --layernorm-sp-min-tokens tokens (0, the default, admits every pass).

    ``num_tokens`` is the pass's token count before the entry scatter; the entry and exit gathers must all
    pass it so they decide alike. In a captured prefill graph the entry sees the bucket size and the exit the
    real count; they agree because the threshold is a captured bucket (checked in ``handle_layernorm_sp``).
    Decode / verify callers may omit it (they never run SP); an extend pass without it raises.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND):
        return False
    if num_tokens is None:
        raise ValueError(
            "runs_sp needs num_tokens (the pass's token count) for an extend pass: "
            "without it the caller skips --layernorm-sp-min-tokens and, on a pass "
            "at or under the threshold, disagrees with the entry and exit gathers."
        )
    return num_tokens > get_parallel().layernorm_sp_min_tokens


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


class SideStreamExitGathers:
    """``sp_exit_gather`` calls on a side stream, overlapping independent work.

    ``start`` orders a gather after the current stream's queued work; ``join`` makes the current stream wait
    before any result is read. One stream keeps every rank's NCCL order. Buffers are held until ``join`` so the
    allocator cannot reuse them mid-gather (record_stream would defer frees to the end of graph capture).
    """

    def __init__(self, stream: torch.cuda.Stream):
        self.stream = stream
        self._buffers: list[torch.Tensor] = []

    def start(self, hidden_states: torch.Tensor, num_tokens: int) -> torch.Tensor:
        tp_group = get_parallel().tp_group
        hidden_states = hidden_states.contiguous()
        output = hidden_states.new_empty(
            (hidden_states.shape[0] * tp_group.world_size, *hidden_states.shape[1:])
        )
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            tp_group.all_gather_into_tensor(output, hidden_states)
        self._buffers += (hidden_states, output)
        return output[:num_tokens]

    def join(self) -> None:
        torch.cuda.current_stream().wait_stream(self.stream)
        self._buffers.clear()


class OProjWeightGather:
    """Pull mapped o_proj shards with copy engines, overlapping the experts.

    prepare replaces existing shard storage at load and retains peer mappings.
    start fills one row-major full weight in cyclic source order; wait rejoins
    before its consumer. Callers must issue that consumer before the next start.
    """

    def __init__(self, tp_group):
        self.group = tp_group
        self.world_size = tp_group.world_size
        self.rank = tp_group.rank_in_group
        self.stream = torch.cuda.Stream()
        self._done = torch.cuda.Event()
        self._peers = {}
        self._keep = []

    def _all_ok(self, ok: bool) -> bool:
        import torch.distributed as dist

        flag = torch.tensor([int(ok)], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        return bool(flag.item())

    def prepare(self, shards) -> bool:
        """Collective load-time replacement. On any failure, every rank falls back.

        Parameter identity survives the storage rebind: load_weights can retain
        its parameter dictionary without keeping another full set of old shards.
        """
        module = None
        try:
            import torch.distributed._symmetric_memory as symm
            from sglang.kernels.ops.communication.muse_spark_o_proj_copy import jit_module
            from sglang.srt.layers.communication.sp_collective_gemm_workspace import rendezvous_without_multicast

            shape = shards[0].shape
            valid = self.world_size > 1 and len(shape) == 2 and all(size > 0 for size in shape) and all(
                shard.dtype == torch.bfloat16 and shard.is_contiguous()
                and shard.shape == shape and shard.device == shards[0].device
                for shard in shards
            )
            api_available = hasattr(torch.ops.aten.mm, "dtype")
            if (valid and api_available and torch.version.hip is None
                    and torch.cuda.get_device_capability(shards[0].device) == (9, 0)):
                module = jit_module()
        except Exception:
            pass
        if not self._all_ok(module is not None):
            return False
        self._module = module
        for shard in shards:
            mapped = None
            try:
                mapped = symm.empty(shard.shape, dtype=shard.dtype, device=shard.device)
                mapped.copy_(shard)
                torch.cuda.current_stream(shard.device).synchronize()
            except Exception:
                mapped = None
            if not self._all_ok(mapped is not None):
                return False
            handle = peers = None
            try:
                handle = rendezvous_without_multicast(mapped, self.group.device_group.group_name)
                peers = [handle.get_buffer(rank, shard.shape, shard.dtype) for rank in range(self.world_size)]
            except Exception:
                pass
            if not self._all_ok(peers is not None):
                return False
            shard.data = mapped
            # Retain the mapping even if a later shard forces schedule fallback.
            shard._o_proj_symm_keep = (mapped, handle, peers)
            self._peers[shard.data_ptr()] = [peer.data_ptr() for peer in peers]
            self._keep.append((mapped, handle, peers))
        return True

    def start(self, shard: torch.Tensor, w_full: torch.Tensor) -> None:
        hidden, k_shard = shard.shape
        if w_full.shape != (hidden, self.world_size * k_shard) or w_full.dtype != shard.dtype:
            raise ValueError("full o_proj weight does not match the shard")
        peers = self._peers[shard.data_ptr()]
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self._module.run(peers, w_full, self.rank)
            self._done.record()

    def wait(self) -> None:
        torch.cuda.current_stream().wait_event(self._done)


def af_o_proj(x: torch.Tensor, w_full: torch.Tensor) -> torch.Tensor:
    """``reduce_scatter(x @ w_shard.T)`` along dim 0 from the unsharded weight.

    ``x`` is this rank's ``[M, k_shard]`` attention output for all M tokens (M a
    multiple of tp_size); an all-to-all gives each rank its own ``M / tp`` rows
    with every rank's heads, then one GEMM accumulates the full K in FP32,
    where the reduce-scatter path sums tp BF16 partials. Returns ``[M / tp, hidden]``.
    """
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    rows, k_shard = x.shape[0] // tp_size, x.shape[1]
    recv = torch.empty_like(x)
    # PyNCCL splits by element count but narrows dimension zero; flatten both
    # buffers so eager Torch and captured PyNCCL share the same chunk layout.
    tp_group.all_to_all_single(recv.view(-1), x.contiguous().view(-1))
    full = recv.view(tp_size, rows, k_shard).transpose(0, 1).reshape(rows, tp_size * k_shard)
    # FP32 output also keeps split-K partial storage in FP32. A final cast
    # restores the BF16 interface without changing process-wide matmul flags.
    return torch.mm(full, w_full.t(), out_dtype=torch.float32).to(full.dtype)


def sp_reduce_scatter(full: torch.Tensor) -> torch.Tensor:
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return full
    num_tokens = full.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        full = torch.nn.functional.pad(full, (0, 0, 0, padded - num_tokens))
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    tp_group.reduce_scatter_tensor(output, full.contiguous())
    return output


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


# A model picks each participant linear's SP matmul once with set_sp_matmul:
#   "cutlass"   CUTLASS AG-matmul / matmul-RS (Blackwell)
#   "per_shard" cuBLAS GEMM per gathered shard as its peer copy lands (Hopper qkv_proj)
#   "p2p_rs"    point-to-point matmul + reduce-scatter from _SP_P2P_RS_MIN_ROWS rows (Hopper o_proj)
#   "unfused"   gather + apply, apply + reduce-scatter
# None keeps torch's symmetric-memory fused ops where available. Anything else falls back to gather/apply + RS.
_SP_MATMULS = (None, "cutlass", "per_shard", "p2p_rs", "unfused")
# Padded tokens per pass from which o_proj's point-to-point matmul + reduce-scatter replaces GEMM + NCCL
# reduce-scatter (measured on 4xH200 in CUDA graphs for torch's fused op; not yet re-measured on 8xH200).
_SP_P2P_RS_MIN_ROWS = 4096


def _unquantized_without_bias(linear) -> bool:
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return linear.bias is None and isinstance(linear.quant_method, UnquantizedLinearMethod)


def set_sp_matmul(linear, mode) -> None:
    """Choose a participant linear's SP matmul at model setup. The static requirements of "per_shard" and
    "p2p_rs" are checked here once; a linear that misses them runs gather/apply + RS ("unfused")."""
    assert mode in _SP_MATMULS, f"unknown SP matmul {mode!r}"
    if mode == "per_shard" and not (
        _unquantized_without_bias(linear) and linear.weight.shape[1] % 8 == 0 and linear.weight.shape[0] % 128 == 0
    ):
        mode = "unfused"
    if mode == "p2p_rs" and not (
        _HAS_TORCH_SYMM_MEM_FUSED and _unquantized_without_bias(linear) and linear.weight.dtype == torch.bfloat16
    ):
        mode = "unfused"
    linear._sp_matmul = mode


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    """
    choice = linear._sp_matmul
    if (
        not (choice == "cutlass" or (choice is None and _HAS_TORCH_SYMM_MEM_FUSED))
        or linear.bias is not None
    ):
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return False
    return linear.weight.dtype in (torch.bfloat16, torch.float16)


def _sp_per_shard_gemm_applies(linear, input_parallel: torch.Tensor) -> bool:
    if linear._sp_matmul != "per_shard" or linear.weight.dtype != input_parallel.dtype:
        return False
    from sglang.kernels.ops.communication.sp_collective_gemm import _use_ag_cublas

    return _use_ag_cublas(input_parallel, get_parallel().tp_group.world_size)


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
    if _sp_per_shard_gemm_applies(linear, input_parallel):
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
            backend="cublas",
        )[:num_tokens]
    if sp_fused_matmul_eligible(linear):
        if linear._sp_matmul == "cutlass":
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
    gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens)
    return linear.quant_method.apply(linear, gathered, bias)


def _sp_p2p_rs_applies(linear, x: torch.Tensor) -> bool:
    """Whether g-bar runs as the point-to-point matmul + reduce-scatter; the layer's choice and the padded pass
    size decide it, so every TP rank takes the same path."""

    return linear._sp_matmul == "p2p_rs" and x.shape[0] >= _SP_P2P_RS_MIN_ROWS and x.dtype == torch.bfloat16


def _sp_rs_slots(linear, x: torch.Tensor):
    """Point-to-point reduce-scatter slots for this layer's output width (None: the stock path)."""
    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
        sp_reduce_scatter_slots,
    )
    from sglang.srt.runtime_context import get_schedule

    tp_group = get_parallel().tp_group
    max_tokens = get_schedule().chunked_prefill_size or x.shape[0]
    return sp_reduce_scatter_slots(
        tp_group.device_group, tp_group.cpu_group, x, linear.weight.shape[0], max_tokens
    )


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
    slots = _sp_rs_slots(linear, x) if _sp_p2p_rs_applies(linear, x) else None
    if slots is not None and x.shape[0] // tp_size <= slots.rows:
        from sglang.kernels.ops.communication.sp_collective_gemm import (
            matmul_reduce_scatter_p2p,
        )

        print_info_once(f"SP p2p reduce-scatter in use (from {_SP_P2P_RS_MIN_ROWS} rows)")
        return matmul_reduce_scatter_p2p(x, linear.weight, slots)
    if sp_fused_matmul_eligible(linear):
        if linear._sp_matmul == "cutlass":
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
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
