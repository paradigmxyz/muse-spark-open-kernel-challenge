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
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] != 10:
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
        )
        return mm_outputs[0][:num_tokens]
    gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens)
    return linear.quant_method.apply(linear, gathered, bias)




def wmov_route_fires(num_tokens: int, forward_mode) -> bool:
    """Single source of truth for whether the WMOV token-pull route will
    handle this o_proj call. The model forward uses it to skip its own
    (captured) norm-gate -- the consumer re-applies the op to the pulled
    rows -- and the route uses the same predicate, so the two can never
    drift. Extends-only: the consumer waits on the break hooks' publishes,
    which only run in SP prefill."""
    st = _wmov
    if st is None or not st.pull_ok:
        return False
    if not runs_sp(forward_mode) or _wmov_full_graph():
        return False
    padded = ceil_align(num_tokens, st.world)
    return _WMOV_MIN_TOKENS <= padded <= _WMOV_MAX_TOKENS


def _wmov_current_mode():
    try:
        from sglang.srt.model_executor.runner_utils.forward_batch import (
            get_forward_batch,
        )

        return get_forward_batch().forward_mode
    except Exception:
        return None


def wmov_stage_gate(layer_id: int, op, gate: torch.Tensor) -> None:
    st = _wmov
    n = gate.shape[0]
    if n > st.gate_buf.shape[0] or gate.shape[-1] != st.d:
        raise RuntimeError(f"wmov gate {tuple(gate.shape)} vs d={st.d}")
    st.gate_ops[layer_id] = op
    st.gate_buf[:n].copy_(gate)


def row_parallel_gbar_matmul(linear, input_: torch.Tensor, bias) -> torch.Tensor:
    tp_size = linear.tp_group.world_size if linear.tp_group is not None else 1
    x = input_.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    st = _wmov
    if (
        st is not None
        and bias is None
        and getattr(linear, "_wmov_layer", None) is not None
        and x.shape[1] == st.d
        and x.dtype is torch.bfloat16
        and wmov_route_fires(num_tokens, _wmov_current_mode())
    ):
        return _wmov_forward(linear, x, padded, st)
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



_WMOV_WORLDS = (4, 8)
_WMOV_MIN_TOKENS = 8192
_WMOV_MAX_TOKENS = 16384


class _Wmov:
    pass


_wmov: Optional[_Wmov] = None
_wmov_tried = False


def _wmov_cudart():
    try:
        import ctypes
        import glob as _glob
        import os as _os

        root = _os.path.dirname(_os.path.dirname(torch.__file__))
        cands = _glob.glob(
            _os.path.join(root, "nvidia/cuda_runtime/lib/libcudart.so*")
        ) + ["/usr/local/cuda/lib64/libcudart.so"]
        for _p in cands:
            try:
                lib = ctypes.CDLL(_p)
                break
            except OSError:
                continue
        else:
            return None
        lib.cudaMemcpy2DAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_void_p,
        ]
        lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_void_p,
        ]
        lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        lib.cudaGetErrorString.restype = ctypes.c_char_p
        return lib
    except Exception:
        return None


def _wmov_gather(st, layer, slot, stream):
    dst = st.full[slot].data_ptr()
    off = layer * st.slot_bytes
    for i in range(st.world):
        s = (st.rank + i) % st.world  # stagger ingress
        rc = st.lib.cudaMemcpy2DAsync(
            dst + s * st.row_b, st.dpitch, st.ptrs[s] + off, st.row_b,
            st.row_b, st.rows, 4, stream.cuda_stream,
        )
        if rc != 0:
            raise RuntimeError(  # rank-uniform: peers hit the same fault
                f"wmov CE pull rc={rc} "
                + st.lib.cudaGetErrorString(rc).decode()
            )


def init_wmov_gather(layers) -> None:
    global _wmov, _wmov_tried
    if _wmov_tried:
        logger.info("wmov gather init skipped: already tried")
        return
    _wmov_tried = True
    try:
        layers = list(layers)
        parallel = get_parallel()
        world = parallel.tp_size
        w = layers[0].weight if layers else None
        ok = bool(
            torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] != 10
            and world in _WMOV_WORLDS
            and layers
            and layers[0].bias is None
            and layers[0].tp_group is not None
            and layers[0].tp_group.world_size == world
            and w is not None
            and w.dim() == 2
            and w.dtype is torch.bfloat16
        )
        if not ok:
            logger.info(
                "wmov gather init parked: world=%s layers=%d bias=%s "
                "tp_group=%s tp_world=%s w=%s",
                world, len(layers),
                None if not layers else layers[0].bias,
                None if not layers else layers[0].tp_group,
                None if not layers or layers[0].tp_group is None
                else layers[0].tp_group.world_size,
                None if w is None else (tuple(w.shape), str(w.dtype)),
            )
        st = None
        if ok:
            try:
                st = _wmov_setup(layers, world, parallel)
            except Exception as e:
                logger.info("wmov gather setup failed: %s", e)
                st = None
        flag = torch.full(
            (1,), int(st is not None), dtype=torch.int32,
            device=torch.cuda.current_device(),
        )
        group = parallel.tp_group.device_group
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group
        )
        if not int(flag.item()):
            logger.info(
                "wmov gather init parked: setup failed on a peer (MIN=0)"
            )
            return
        torch.distributed.barrier(group=group)
        try:
            _wmov_gather(st, 0, 0, st.stream)
            st.stream.synchronize()
        except Exception as e:
            logger.info("wmov gather prefill failed: %s", e)
            flag.fill_(0)
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group
        )
        if not int(flag.item()):
            logger.info(
                "wmov gather init parked: pre-gather failed on a peer (MIN=0)"
            )
            return
        _wmov = st
        logger.info(
            "wmov gather engaged: world=%d layers=%d shard=[%d,%d] "
            "arena=%.2f GiB fullbuf=%.2f GiB token_plane=break_a2a",
            world, len(layers), st.rows, st.d,
            len(layers) * st.slot_bytes / 2**30,
            2 * st.full[0].numel() * 2 / 2**30,
        )
    except Exception as e:
        logger.warning("wmov gather init failed (%s); the gbar path stays", e)
        _wmov = None


def _wmov_setup(layers, world: int, parallel) -> _Wmov:
    from torch._C._distributed_c10d import _SymmetricMemory

    group = layers[0].tp_group
    dev = torch.device("cuda", torch.cuda.current_device())
    rows, d = layers[0].weight.shape
    slot_bytes = rows * d * 2
    raw8 = _SymmetricMemory.empty_strided_p2p(
        (len(layers) * slot_bytes,), (1,), torch.uint8, dev,
        parallel.tp_group.device_group.group_name,
    )
    symm = _SymmetricMemory.rendezvous(raw8.view(torch.bfloat16))
    arena = raw8.view(torch.bfloat16).view(len(layers), rows, d)
    for i, linear in enumerate(layers):
        old = linear.weight.data
        linear.weight.data = arena[i]
        arena[i].copy_(old)  # same shape/stride/values: decode stays bitwise
        del old
        linear._wmov_layer = i
    torch.cuda.empty_cache()
    st = _Wmov()
    st.group = group
    st.world = world
    st.rank = group.rank_in_group
    st.n = len(layers)
    st.d = d
    st.rows = rows
    st.row_b = d * 2
    st.dpitch = world * d * 2
    st.slot_bytes = slot_bytes
    st.ptrs = [int(p) for p in symm.buffer_ptrs]
    st.full = [
        torch.empty(rows, world * d, device=dev, dtype=torch.bfloat16)
        for _ in range(2)
    ]
    smax = _WMOV_MAX_TOKENS // world
    st.recv = torch.empty(_WMOV_MAX_TOKENS, d, device=dev,
                          dtype=torch.bfloat16)
    st.xbuf = torch.empty(smax, world * d, device=dev, dtype=torch.bfloat16)
    st.outbuf = torch.empty(smax, world * d, device=dev,
                            dtype=torch.bfloat16)
    st.dev = torch.cuda.current_device()
    st.stream = torch.cuda.Stream()
    st.lib = _wmov_cudart()
    if st.lib is None:
        raise RuntimeError("libcudart with cudaMemcpy2DAsync unavailable")
    st.gate_buf = torch.empty(
        _WMOV_MAX_TOKENS, d, device=dev, dtype=torch.bfloat16
    )
    st.gate_ops = {}
    st.pull_ok = True  # the break a2a needs no probe
    return st


def _wmov_forward(linear, x: torch.Tensor, padded: int, st: _Wmov):
    S = padded // st.world
    st.xbuf[:S].view(S, st.world, st.d).copy_(
        st.recv[:padded].view(st.world, S, st.d).permute(1, 0, 2)
    )
    out = st.outbuf[:S]
    torch.mm(st.xbuf[:S], st.full[linear._wmov_layer % 2].t(), out=out)
    return out


_wmov_pending = -1


def wmov_stream_capturing() -> bool:
    try:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            _is_stream_capturing,
        )

        return _is_stream_capturing(torch.cuda.current_stream())
    except Exception:
        return bool(torch.cuda.is_current_stream_capturing())


def _wmov_full_graph() -> bool:
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_full_prefill_graph,
    )

    return is_in_full_prefill_graph()


def wmov_attention_break(layer_id: int, num_tokens: int, forward_mode) -> None:
    st = _wmov
    if st is None:
        return
    if st.pull_ok and not getattr(st, "warmed", False):
        st.warmed = True
        st.group.all_to_all_single(st.recv.view(-1), st.gate_buf.view(-1))
    if num_tokens < _WMOV_MIN_TOKENS:
        return
    if not runs_sp(forward_mode) or _wmov_full_graph():
        return
    global _wmov_pending
    cur = torch.cuda.current_stream()
    if _wmov_pending == layer_id % st.n:
        cur.wait_stream(st.stream)  # W(L) ready; o_proj(L) follows this break
    nxt = (layer_id + 1) % st.n
    st.stream.wait_stream(cur)
    _wmov_gather(st, nxt, nxt % 2, st.stream)
    _wmov_pending = nxt
    _flip_attention_break(layer_id, cur)


def wmov_warmup() -> None:
    st = _wmov
    if st is None or not st.pull_ok or getattr(st, "warmed", False):
        return
    st.warmed = True
    st.group.all_to_all_single(st.recv.view(-1), st.gate_buf.view(-1))
    torch.cuda.synchronize()
    _init_flip_moe()


def _wmov_publish_rows(layer_id: int, output: torch.Tensor, forward_mode):
    st = _wmov
    op = st.gate_ops.get(layer_id)
    n = output.shape[0]
    if (
        op is None
        or forward_mode is None
        or not wmov_route_fires(n, forward_mode)
    ):
        return output
    return op(output.view(n, -1), st.gate_buf[:n])


def wmov_attention_publish(
    layer_id: int, output: torch.Tensor, forward_mode=None
) -> None:
    st = _wmov
    if st is None or not st.pull_ok:
        return
    if (
        output is None
        or output.shape[0] < _WMOV_MIN_TOKENS
        or _wmov_full_graph()
    ):
        return
    n = output.shape[0]
    rows = _wmov_publish_rows(layer_id, output, forward_mode)
    if rows is not output:
        if n % st.world:
            raise RuntimeError(f"wmov a2a rows {n} not divisible by {st.world}")
        st.group.all_to_all_single(st.recv[:n].view(-1), rows.reshape(-1))


class _FlipMoE:
    pass


_flip: Optional[_FlipMoE] = None
_flip_reg: list = []


def register_flip_moe(layer_experts) -> None:
    global _flip_reg
    _flip_reg = list(layer_experts)
    for lid, exp in _flip_reg:
        exp._flip_layer_id = lid


def _flip_plan_cap2(hist: list[int], world: int = 8, cap: int = 2):
    pl = [float(sum(hist[r * 32 : (r + 1) * 32])) for r in range(world)]
    if sum(pl) <= 0.0:
        return [-1] * 256, [-1] * 256
    used = [0] * world
    tgt = [-1] * 256
    slot = [-1] * 256
    for _ in range(cap * world):
        o = max(range(world), key=lambda r: pl[r])
        dst = -1
        best_l = 1e30
        for r in range(world):
            if r != o and used[r] < cap and pl[r] < best_l:
                best_l = pl[r]
                dst = r
        if dst < 0 or pl[o] <= pl[dst]:
            break
        best_e, best_obj = -1, pl[o]
        base = o * 32
        for e in range(base, base + 32):
            if tgt[e] >= 0 or hist[e] <= 0:
                continue
            mv = hist[e] * 0.5
            obj = pl[o] - mv if (pl[o] - mv) > (pl[dst] + mv) else (pl[dst] + mv)
            if obj < best_obj - 1e-6:
                best_obj = obj
                best_e = e
        if best_e < 0:
            break
        tgt[best_e] = dst
        slot[best_e] = used[dst]
        used[dst] += 1
        mv = hist[best_e] * 0.5
        pl[o] -= mv
        pl[dst] += mv
    return tgt, slot


def _init_flip_moe() -> None:
    global _flip
    if _flip is not None or not _flip_reg or _wmov is None:
        return
    try:
        from torch._C._distributed_c10d import _SymmetricMemory

        parallel = get_parallel()
        world = parallel.tp_size
        rank = parallel.tp_group.rank_in_group
        dev = torch.device("cuda", torch.cuda.current_device())
        group = parallel.tp_group.device_group
        lib = _wmov.lib
        ok = bool(world == 8 and lib is not None and _flip_reg)
        st = None
        if ok:
            try:
                st = _FlipMoE()
                st.world, st.rank, st.lib = world, rank, lib
                st.ptrs, st.raws, st.symms = {}, {}, {}
                st.gs13, st.gs2 = {}, {}
                st.hdev, st.hhost, st.hev, st.seen = {}, {}, {}, {}
                w13_sh = w2_sh = None
                for lid, exp in _flip_reg:
                    w13, w2 = exp.w13_w4a16.data, exp.w2_w4a16.data
                    n13, n2 = w13.numel(), w2.numel()
                    w13_sh, w2_sh = tuple(w13.shape), tuple(w2.shape)
                    st.w13_eb, st.w2_eb, st.w2_off = n13 // 32, n2 // 32, n13
                    raw = _SymmetricMemory.empty_strided_p2p(
                        (n13 + n2,), (1,), torch.uint8, dev, group.group_name
                    )
                    symm = _SymmetricMemory.rendezvous(raw)
                    raw[:n13].copy_(w13.reshape(-1))
                    raw[n13:].copy_(w2.reshape(-1))
                    exp.w13_w4a16.data = raw[:n13].view(w13_sh)
                    exp.w2_w4a16.data = raw[n13:].view(w2_sh)
                    del w13, w2
                    torch.cuda.current_stream().synchronize()
                    torch.cuda.empty_cache()
                    st.raws[lid], st.symms[lid] = raw, symm
                    st.ptrs[lid] = [int(p) for p in symm.buffer_ptrs]
                    g13 = torch.empty((world, 32), dtype=torch.float32, device=dev)
                    g2 = torch.empty((world, 32), dtype=torch.float32, device=dev)
                    torch.distributed.all_gather_into_tensor(g13, exp.w13_w4a16_scale_2.data.contiguous(), group=group)
                    torch.distributed.all_gather_into_tensor(g2, exp.w2_w4a16_scale_2.data.contiguous(), group=group)
                    st.gs13[lid] = g13.view(-1).cpu().tolist()
                    st.gs2[lid] = g2.view(-1).cpu().tolist()
                    st.hdev[lid] = torch.zeros(256, dtype=torch.int32, device=dev)
                    st.hhost[lid] = torch.zeros(256, dtype=torch.int32, pin_memory=True)
                    st.hev[lid] = torch.cuda.Event()
                    st.seen[lid] = 0
                torch.cuda.empty_cache()
                st.w13s = [torch.empty((2, *w13_sh[1:]), dtype=torch.uint8, device=dev) for _ in range(2)]
                st.w2s = [torch.empty((2, *w2_sh[1:]), dtype=torch.uint8, device=dev) for _ in range(2)]
                st.gs13s = [torch.ones((2,), dtype=torch.float32, device=dev) for _ in range(2)]
                st.gs2s = [torch.ones((2,), dtype=torch.float32, device=dev) for _ in range(2)]
                st.ptgt = [torch.full((256,), -1, dtype=torch.int32, device=dev) for _ in range(2)]
                st.pslot = [torch.full((256,), -1, dtype=torch.int32, device=dev) for _ in range(2)]
                st.ptgt_h = {lid: torch.full((256,), -1, dtype=torch.int32, pin_memory=True) for lid in st.ptrs}
                st.pslot_h = {lid: torch.full((256,), -1, dtype=torch.int32, pin_memory=True) for lid in st.ptrs}
                st.gs13_h = {lid: torch.ones((2,), dtype=torch.float32, pin_memory=True) for lid in st.ptrs}
                st.gs2_h = {lid: torch.ones((2,), dtype=torch.float32, pin_memory=True) for lid in st.ptrs}
                st.plan_ev = {lid: torch.cuda.Event() for lid in st.ptrs}
                st.plan_busy = {lid: False for lid in st.ptrs}
                st.last_plan = {lid: ([-1] * 256, [-1] * 256) for lid in st.ptrs}
                st.stream = torch.cuda.Stream(device=dev)
                st.pending = -1
                st.moves_issued = 0
                st.live_logged = False
            except Exception as e:
                logger.info("flip moe setup failed: %s", e)
                st = None
        flag = torch.full((1,), int(st is not None), dtype=torch.int32, device=dev)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group)
        if not int(flag.item()):
            logger.info("flip moe parked (MIN=0)")
            return
        torch.distributed.barrier(group=group)
        _flip = st
        stg_gb = 2 * (st.w13s[0].numel() + st.w2s[0].numel()) / 2**30
        logger.info("flip moe engaged: world=%d layers=%d cap=2 staging=%.3f GiB", world, len(st.ptrs), stg_gb)
    except Exception as e:
        logger.warning("flip moe init failed (%s)", e)
        _flip = None


def flip_get_ctx(layer_id: int, m: int):
    st = _flip
    if st is None or m < _WMOV_MIN_TOKENS or layer_id not in st.ptrs:
        return None
    if not getattr(get_forward(), "sp_active", False) or _wmov_full_graph():
        return None
    b = layer_id & 1
    return (
        st.w13s[b], st.w2s[b], st.gs13s[b], st.gs2s[b],
        st.ptgt[b], st.pslot[b], st.hdev[layer_id],
        st.hhost[layer_id].data_ptr(), st.rank,
    )


def _flip_attention_break(layer_id: int, cur: torch.cuda.Stream) -> None:
    st = _flip
    if st is None:
        return
    if st.pending == layer_id:
        cur.wait_stream(st.stream)
        st.pending = -1
    prev = layer_id - 1
    nxt = layer_id + 1
    if prev in st.ptrs or nxt in st.ptrs:
        st.stream.wait_stream(cur)
    if prev in st.ptrs:
        with torch.cuda.stream(st.stream):
            st.hhost[prev].copy_(st.hdev[prev], non_blocking=True)
            st.hdev[prev].zero_()
        st.hev[prev].record(st.stream)
        st.seen[prev] += 1
    if nxt not in st.ptrs:
        return
    b = nxt & 1
    can_write_h = (not st.plan_busy[nxt]) or st.plan_ev[nxt].query()
    if can_write_h and st.seen[nxt] > 0 and st.hev[nxt].query():
        tgt, slot = _flip_plan_cap2(st.hhost[nxt].tolist(), st.world, 2)
        st.last_plan[nxt] = (tgt, slot)
    else:
        tgt, slot = st.last_plan[nxt]
    if can_write_h:
        st.ptgt_h[nxt].copy_(torch.tensor(tgt, dtype=torch.int32))
        st.pslot_h[nxt].copy_(torch.tensor(slot, dtype=torch.int32))
    cs = st.stream.cuda_stream
    ptrs = st.ptrs[nxt]
    w13d, w2d = st.w13s[b].data_ptr(), st.w2s[b].data_ptr()
    gs13_all, gs2_all = st.gs13[nxt], st.gs2[nxt]
    nm = 0
    for e in range(256):
        if tgt[e] == st.rank:
            s = slot[e]
            o, le = e >> 5, e & 31
            src = ptrs[o]
            rc1 = st.lib.cudaMemcpyAsync(w13d + s * st.w13_eb, src + le * st.w13_eb, st.w13_eb, 4, cs)
            rc2 = st.lib.cudaMemcpyAsync(w2d + s * st.w2_eb, src + st.w2_off + le * st.w2_eb, st.w2_eb, 4, cs)
            if rc1 or rc2:
                raise RuntimeError(f"flip CE pull rc={rc1}/{rc2}")
            if can_write_h:
                st.gs13_h[nxt][s] = gs13_all[e]
                st.gs2_h[nxt][s] = gs2_all[e]
            nm += 1
    st.moves_issued += nm
    with torch.cuda.stream(st.stream):
        st.ptgt[b].copy_(st.ptgt_h[nxt], non_blocking=True)
        st.pslot[b].copy_(st.pslot_h[nxt], non_blocking=True)
        if nm:
            st.gs13s[b].copy_(st.gs13_h[nxt], non_blocking=True)
            st.gs2s[b].copy_(st.gs2_h[nxt], non_blocking=True)
    st.plan_ev[nxt].record(st.stream)
    st.plan_busy[nxt] = True
    st.pending = nxt
    if not st.live_logged and st.moves_issued > 0:
        st.live_logged = True
        logger.info("flip moe live rank=%d layer=%d cum_pulls=%d", st.rank, nxt, st.moves_issued)
