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
    get_exec,
    get_flags,
    get_forward,
    get_parallel,
    get_schedule,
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


def marlin_sp_min_tokens() -> int:
    """Token floor of the automatic Muse Marlin SP path (--layernorm-sp-min-tokens + 1), 0 when off."""
    from sglang.srt.environ import envs

    return envs.SGLANG_MUSE_SPARK_MARLIN_SP_MIN_TOKENS.get()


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

    ``num_tokens`` is the pass's token count, before the entry scatter; every caller
    of an extend pass must give it, so entry and exit take the same decision (the
    threshold is a captured bucket, checked in ``handle_layernorm_sp``).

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


def sp_exit_gather_packed(
    tensors: tuple[torch.Tensor, ...], num_tokens: int
) -> tuple[torch.Tensor, ...]:
    """``sp_exit_gather`` of several 2-D shards with 4-byte elements, as one all-gather"""
    if get_parallel().tp_group.world_size == 1 or any(
        t.dim() != 2 or t.element_size() != 4 or t.shape[0] != tensors[0].shape[0]
        for t in tensors
    ):
        return tuple(sp_exit_gather(t, num_tokens=num_tokens) for t in tensors)
    packed = torch.cat([t.contiguous().view(torch.int32) for t in tensors], dim=1)
    gathered = sp_exit_gather(packed, num_tokens=num_tokens)
    out, col = [], 0
    for t in tensors:
        out.append(gathered[:, col : col + t.shape[1]].contiguous().view(t.dtype))
        col += t.shape[1]
    return tuple(out)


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
    A linear marked ``_sp_unfused`` keeps the plain gather and reduce-scatter.
    """
    if (
        getattr(linear, "_sp_unfused", False)
        or not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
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


def reduced_shard(full: torch.Tensor, group) -> torch.Tensor:
    """This rank's padded token shard of the sum of ``full`` over ``group``, by one reduce-scatter."""
    tp_size = group.world_size
    num_rows = full.shape[0]
    padded = ceil_align(num_rows, tp_size)
    if padded != num_rows:
        full = torch.nn.functional.pad(full, (0, 0, 0, padded - num_rows))
    out = full.new_empty((padded // tp_size,) + tuple(full.shape[1:]))
    group.reduce_scatter_tensor(out, full.contiguous())
    return out


_nvls = None


def nvls_ok(rows: int, dtype) -> bool:
    # MoE x all-gather / output reduce-scatter by NVLS multicast (stock K3 all_gather_direct /
    global _nvls
    if _nvls is None:
        _nvls = False
        try:
            from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2

            c = get_parallel().tp_group.ca_comm
            if (isinstance(c, CustomAllReduceV2)
                    and c.world_size == 8 and not c.disabled and c.has_multicast and c.pull_enabled):
                from sglang.kernels.ops.communication import sp_collective as sc

                sc.register_comm(c.obj)
                for n in ("muse_sp_x", "muse_sp_rs"):
                    _nvls_buf(n, 8, 4096, torch.bfloat16)
                _nvls = (sc, sc.Tuning(c.config.num_pull_blocks, 1024))
        except Exception:  # same on every rank: NCCL serves
            _nvls = False
    if not _nvls or dtype != torch.bfloat16 or torch.cuda.is_current_stream_capturing():
        return False
    from sglang.srt.layers.communication import k3_ar_fusion as kf

    return rows <= kf._max_buffer_rows()


def _nvls_buf(name: str, rows: int, width: int, dtype):
    from sglang.srt.layers.communication import k3_ar_fusion as kf

    return kf.symm_buffer(name, rows, width, dtype)


def sp_exit_gather_nvls(hidden_states: torch.Tensor, num_tokens: int) -> torch.Tensor:
    # sp_exit_gather by multicast stores into a persistent symmetric buffer (same bits).
    from sglang.srt.layers.communication import k3_ar_fusion as kf

    h = hidden_states.contiguous()
    out = _nvls_buf("muse_sp_x", h.shape[0] * 8, h.shape[1], h.dtype)
    _nvls[0].all_gather_direct(8, h, out, output_mc_ptr=kf.get_mc_ptr(out), tuning=_nvls[1])
    return out[:num_tokens]


def nvls_rs_rows(num_tokens: int, width: int, dtype) -> torch.Tensor:
    # Symmetric storage for the experts' [num_tokens, width] output; padding rows zeroed.
    buf = _nvls_buf("muse_sp_rs", ceil_align(num_tokens, 8), width, dtype)
    buf[num_tokens:].zero_()
    return buf


def reduced_shard_nvls(buf: torch.Tensor, full: torch.Tensor, group) -> torch.Tensor:
    # reduced_shard by multicast ld_reduce (FP32 accumulate, one BF16 rounding) if full is buf.
    if full.data_ptr() != buf.data_ptr() or full.dtype != buf.dtype:
        return reduced_shard(full, group)
    from sglang.srt.layers.communication import k3_ar_fusion as kf

    out = buf.new_empty((buf.shape[0] // 8, buf.shape[1]))
    _nvls[0].reduce_scatter_pull(8, buf, out, input_mc_ptr=kf.get_mc_ptr(buf), tuning=_nvls[1])
    return out


# o_proj above this many rows without its reduce-scatter (Ulysses): an all-to-all gives each rank its token
_UL_MIN_ROWS = 8192
_ul = None


def _ul_ok(linear, x: torch.Tensor) -> bool:
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    w = linear.weight
    return (x.dtype == torch.bfloat16 and w.dtype == x.dtype and tuple(w.shape) == (8192, 1024)
            and isinstance(linear.quant_method, UnquantizedLinearMethod)
            and not torch.cuda.is_current_stream_capturing())


def _ul_state(x: torch.Tensor):
    """Two symmetric [8192 in, 8192 out] full-weight buffers (alternating per call), the peers' views of"""
    global _ul
    if _ul is None:
        import types

        import torch.distributed._symmetric_memory as symm_mem

        group = get_parallel().tp_group
        bufs = [symm_mem.empty((8192 * 8192,), dtype=torch.bfloat16, device=x.device) for _ in range(2)]
        hs = [symm_mem.rendezvous(b, group.device_group.group_name) for b in bufs]
        _ul = types.SimpleNamespace(
            me=group.rank_in_group, group=group.device_group, w=[b.view(8192, 8192) for b in bufs],
            peers=[[h.get_buffer(p, (8192, 8192), torch.bfloat16) for p in range(8)] for h in hs],
            owner=[None, None], done=[None, None], seq=[], k=0,
            copy=[torch.cuda.Stream() for _ in range(8)], join=torch.cuda.Stream())
    return _ul


def _ul_push(st, linear, k: int) -> None:
    """Copy this rank's transposed shard into rows me * 1024.. of buffer k on every rank (copy engines;"""
    wt = getattr(linear, "_ul_wt", None)
    if wt is None:
        wt = linear._ul_wt = linear.weight.t().contiguous()  # [1024 in, 8192 out], once per layer
    me = st.me
    ready = torch.cuda.Event()
    ready.record(torch.cuda.current_stream())
    for p in range(8):
        s = st.copy[p]
        s.wait_event(ready)
        with torch.cuda.stream(s):
            (st.peers[k][p] if p != me else st.w[k])[me * 1024 : (me + 1) * 1024].copy_(wt, non_blocking=True)
        st.join.wait_stream(s)
    done = torch.cuda.Event()
    done.record(st.join)
    st.owner[k], st.done[k] = linear, done


def matmul_ulysses(x: torch.Tensor, linear) -> torch.Tensor:
    """reduce_scatter(x @ weight.T) over 8 ranks as all_to_all(x) @ full_weight.T (one FP32-accumulated GEMM"""
    st = _ul_state(x)
    if linear not in st.seq:
        st.seq.append(linear)
    k = st.k
    if st.owner[k] is not linear:
        _ul_push(st, linear, k)
    main = torch.cuda.current_stream()
    main.wait_event(st.done[k])
    rows = x.shape[0]
    s_rows = rows // 8
    recv = torch.empty((8, s_rows, x.shape[1]), dtype=x.dtype, device=x.device)
    torch.distributed.all_to_all_single(recv, x.view(8, s_rows, x.shape[1]), group=st.group)
    x_full = recv.permute(1, 0, 2).reshape(s_rows, 8 * x.shape[1])  # token shard, heads in rank order
    out = torch.mm(x_full, st.w[k])
    st.k = k ^ 1
    nxt = st.seq[(st.seq.index(linear) + 1) % len(st.seq)]
    if nxt is not linear and len(st.seq) > 1:
        _ul_push(st, nxt, k ^ 1)  # beside the MoE that follows
    return out


def row_parallel_gbar_matmul(linear, input_: torch.Tensor, bias) -> torch.Tensor:
    """Megatron SP g-bar for a RowParallelLinear participant (o_proj / down).

    Computes ``input_ @ weight.T`` and reduce-scatters (sum) the result across the
    TP group along dim 0, leaving this rank's ``[M_pad/tp, h]`` shard. The token
    dim is padded to a multiple of tp_size (padding rows are zeros, dropped by the
    exit gather). Eligible Muse Spark layers use one CUTLASS GEMM with a
    multicast reduce-scatter epilogue; other models retain their existing path.
    """
    if getattr(linear, "_sp_unfused", False):
        parallel = get_parallel()
        group = (
            parallel.attn_tp_group if linear.use_dp_attention_reduce else parallel.tp_group
        )
        return reduced_shard(
            linear.quant_method.apply(linear, input_.contiguous(), bias), group
        )
    tp_size = linear.tp_group.world_size if linear.tp_group is not None else 1
    x = input_.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    if bias is None and tp_size == 8 and padded >= _UL_MIN_ROWS and _ul_ok(linear, x):
        return matmul_ulysses(x, linear)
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
