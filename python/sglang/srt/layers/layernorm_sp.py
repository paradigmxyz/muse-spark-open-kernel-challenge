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
    arch = architectures[0] if architectures else None
    get_flags().sp.enabled = bool(
        get_parallel().enable_layernorm_sp and arch in SP_SUPPORTED_ARCHITECTURES
    )
    if is_muse_spark_architecture(arch):
        from sglang.srt.layers.communication.muse_spark_gemm_ag import (
            _PREFILL_GEMM_AG_MIN_M,
        )

        _sp_state.min_tokens = _PREFILL_GEMM_AG_MIN_M
    else:
        _sp_state.min_tokens = 1


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND):
        return False
    return num_tokens is None or num_tokens >= _sp_state.min_tokens


class _SPForwardState:
    """Real (unpadded) token count of the current SP forward.

    An instance attribute, not a ForwardFlags int slot: this is read inside
    torch.compile-traced linear code, where dynamo gives an attribute-source int
    automatic-dynamic, while a dict-slot int recompiles per sequence length.
    """

    num_tokens: int = 0
    min_tokens: int = 1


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
    """wmov13: o_gate is this rank's head slice, so the PRODUCER applies the
    norm-gate in its break. Copy o_gate into a static buffer the break reads
    at every replay (captured in the qkv segment; no pool tensor retained)."""
    st = _wmov
    n = gate.shape[0]
    if n > st.gate_buf.shape[0] or gate.shape[-1] != st.d:
        raise RuntimeError(f"wmov gate {tuple(gate.shape)} vs d={st.d}")
    st.gate_ops[layer_id] = op
    st.gate_buf[:n].copy_(gate)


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
    # WMOV route (H200-class; CUTLASS keeps Blackwell). Rank-uniform
    # predicate; full prefill graphs excluded (no hook owner there).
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


# --- WMOV: o_proj weights-move route (CE gather, one layer ahead) -------
# SP prefill o_proj: all_to_all the [M_pad, d] token shards, permute, GEMM
# against the FULL weight pulled from the peers' symmetric arenas one layer
# ahead -- instead of a full GEMM + NCCL reduce-scatter. One fp32
# accumulation over K = H replaces tp bf16 partials summed by the ring.

_WMOV_WORLDS = (4, 8)
# Padded-token gate from the 8-rank crossover (ubench_wmov_smallm.log): the
# save is 43 us at M=2048 / 119 us at 4096 vs the gather's 400 us wire +
# 100-200 us interference per routed layer; 265 us at 8192. Below the gate
# no fork fires, so unrouted passes pay nothing.
_WMOV_MIN_TOKENS = 8192
# Largest padded chunk (the prefill capture ladder's max); static exchange
# buffers are sized once at init and sliced per shape (C211: per-shape
# pool pinning otherwise).
_WMOV_MAX_TOKENS = 16384


class _Wmov:
    pass


_wmov: Optional[_Wmov] = None
_wmov_tried = False
_WM_SHADOW = os.environ.get("WM_SHADOW", "0") == "1"


def _wmov_cudart():
    """ctypes cudart with cudaMemcpy{,2D}Async bound; None parks the route."""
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
        lib.cudaMemcpyPeerAsync.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ]
        lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        lib.cudaGetErrorString.restype = ctypes.c_char_p
        return lib
    except Exception:
        return None


def _wmov_gather(st, layer, slot, stream):
    """CE 2D pulls: peer s's shard lands in full[slot][:, s*d:]."""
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
    """Idempotent, rank-uniform: any failure parks EVERY rank on the gbar
    path (two consensus all_reduces). Moves the o_proj shards into one
    symmetric arena and points ``linear.weight`` at the arena view; decode
    reads the same shape, values, and stride, so it stays bitwise."""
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
            # C217 lesson: no early exit may be silent. Every field the
            # predicate read goes into the log so a parked boot names its
            # reason on the box, not on the dev box.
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
            # Layer 0 before the first o_proj segment.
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
        try:
            st.pull_ok = _wmov_probe_pull(st, world)
        except Exception as e:
            logger.info("wmov token-pull probe failed (%s); a2a stays", e)
            st.pull_ok = False
        flag.fill_(int(st.pull_ok))
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group
        )
        st.pull_ok = bool(int(flag.item()))
        if not st.pull_ok:
            logger.info(
                "wmov gather init: token-push probe failed on a peer; "
                "the a2a exchange stays"
            )
        if st.pull_ok:
            # Run the break a2a once here (rank-uniform) so NCCL's lazy P2P
            # setup lands before KV sizing, not inside the first prefill.
            st.group.all_to_all_single(
                st.recv.view(-1), st.recv_shadow.view(-1)
            )
            torch.cuda.synchronize()
        _wmov = st
        logger.info(
            "wmov gather engaged: world=%d layers=%d shard=[%d,%d] "
            "arena=%.2f GiB fullbuf=%.2f GiB token_plane=%s",
            world, len(layers), st.rows, st.d,
            len(layers) * st.slot_bytes / 2**30,
            2 * st.full[0].numel() * 2 / 2**30,
            "ce_push" if st.pull_ok else "a2a",
        )
    except Exception as e:
        logger.warning("wmov gather init failed (%s); the gbar path stays", e)
        _wmov = None


def _wmov_probe_pull(st, world: int) -> bool:
    """One eager round of the REAL token exchange: every rank writes its
    per-rank magic pattern into its OWN symmetric area (local write) and
    publishes; then each rank PULLS its rows from every peer's symmetric
    window with the production 1-D memcpy (peer MAPPED pointers -> my
    static recv, _wmov_gather's access class) and verifies the bytes.
    A pass at world N proves both the C219 class (non-symmetric deref)
    and the w8chk class (runtime refusing or dropping the copies) absent.
    Also warms the tvm-ffi flag kernels and the memcpy binding BEFORE any
    capture (a first cubin load host-syncs; under capture that deadlocks).
    Any failure parks the token exchange on the a2a (rank-uniform via the
    caller's consensus)."""
    if st.tok_mod is None:
        return False
    S = _WMOV_MAX_TOKENS // world
    nb = S * st.d * 2
    # per-sender cells are 2 + slot*W + sender (w9chk: this was typo'd
    # 2*world, which coincides with the correct value at world 1 -- where
    # the fixture runs -- and passed cells 16..23 into the 18-entry state
    # at world 8, tripping the cuh's RuntimeCheck "bad cell").
    slot, cell = 0, 2 + 0 * world
    dev = st.tok_flags.device
    pat = torch.arange(
        _WMOV_MAX_TOKENS * st.d, device=dev, dtype=torch.float32
    )
    xsim = ((pat % 4096) + 1000 + st.rank).bfloat16().reshape(
        _WMOV_MAX_TOKENS, st.d
    )
    # my pattern into my own area: a plain local write (no peer deref)
    st.tok_area[: st.tok_slot_bytes].view(torch.bfloat16).view(
        _WMOV_MAX_TOKENS, st.d
    ).copy_(xsim)
    _wmov_write_tokens(st, slot, xsim, _WMOV_MAX_TOKENS)
    st.stream.synchronize()
    # my rows for peer p now live in MY area at block p; each peer's area
    # holds my rows the same way. Nothing else to do on the write side.
    # Warm the flag kernels through one balanced consumer round.
    for i in range(world):
        st.tok_mod.ce_wait(st.tok_flags, st.tok_state, cell + i, 1, st.rank)
    torch.cuda.synchronize()
    # PULL verification with the production addressing: recv block i =
    # peer i's rows [rank*S, (rank+1)*S), copied from peer i's symmetric
    # window (mapped in my context).
    recv = torch.zeros(world * S, st.d, device=dev, dtype=torch.bfloat16)
    cur = torch.cuda.current_stream()
    for i in range(world):
        rc = st.lib.cudaMemcpyAsync(
            int(recv.data_ptr()) + i * S * st.d * 2,
            st.ptrs[i] + st.tok_off + slot * st.tok_slot_bytes
            + st.rank * nb,
            nb, 4, cur.cuda_stream,
        )
        if rc != 0:
            logger.info(
                "wmov probe pull rc=%d from peer %d: %s",
                rc, i, st.lib.cudaGetErrorString(rc).decode(),
            )
            return False
    torch.cuda.synchronize()
    ok = True
    for i in range(world):
        want = ((pat % 4096) + 1000 + i).bfloat16().reshape(
            _WMOV_MAX_TOKENS, st.d
        )[st.rank * S : (st.rank + 1) * S]
        if not torch.equal(recv[i * S : (i + 1) * S], want):
            ok = False
            got = recv[i * S : (i + 1) * S]
            bad = (got.float() - want.float()).abs()
            idx = int(bad.argmax())
            logger.info(
                "wmov probe mismatch: peer=%d nonzero=%d/%d first_bad="
                "[row %d col %d] got=%s want=%s allzero=%s",
                i, int((bad > 0).sum()), got.numel(), idx // st.d,
                idx % st.d, float(got.view(-1)[idx]),
                float(want.view(-1)[idx]), bool((got == 0).all()),
            )
    del xsim, recv
    return ok


def _wmov_write_tokens(st, slot: int, x: torch.Tensor, padded: int) -> None:
    """Eager (break region): copy MY x row blocks into MY OWN symmetric
    token area (a plain local write -- no peer dereference on the write
    side) and publish one flag per destination, so every peer's captured
    consumer can PULL my rows from my symmetric window (peer windows are
    readable from each context: the same rendezvous access class the
    weight CE gathers use, in production since C211).

    Why pull, not push (w8chk/w9 fix): the push form needs an ordinary
    local tensor copied INTO a remote window; the only runtime APIs for
    that (cudaMemcpyPeerAsync) return rc=101 invalid device ordinal in
    this environment even for same-device plain copies (measured
    directly, gpu.sh wcap_peermem), and the same-device cudaMemcpyAsync
    form silently moved zero bytes on the 8x (w8chk: every rank's probe
    failed with all-zero areas). The PULL form -- memcpy from a peer's
    MAPPED SYMMETRIC pointer into my own device memory -- is exactly
    _wmov_gather's proven pattern.

    The publish still needs to happen AFTER the local write is visible to
    peers: the ce_publish kernel runs on the CE stream ordered after the
    copy on the current stream (wait_stream below)."""
    S = padded // st.world
    cur = torch.cuda.current_stream()
    dst = (
        st.tok_area[
            slot * st.tok_slot_bytes : slot * st.tok_slot_bytes + padded * st.d * 2
        ]
        .view(torch.bfloat16)
        .view(padded, st.d)
    )
    # the FULL x goes into my area: every peer pulls ITS row range
    # [p*S, (p+1)*S) from my window (the a2a send semantics).
    # SLICE FIRST, then view: the area is max-size (C220: viewing the
    # full slot at M=15872 raised "shape '[15872, 1024]' is invalid for
    # input of size 16777216" on all 8 ranks; the ladder's second shape).
    dst.copy_(x[:padded])
    with torch.cuda.stream(st.stream):
        st.stream.wait_stream(cur)
        for p in range(st.world):
            st.tok_mod.ce_publish(st.tok_flags, slot, 1, p, st.rank)


def _wmov_setup(layers, world: int, parallel) -> _Wmov:
    from torch._C._distributed_c10d import _SymmetricMemory

    group = layers[0].tp_group
    dev = torch.device("cuda", torch.cuda.current_device())
    rows, d = layers[0].weight.shape
    slot_bytes = rows * d * 2
    # Token-exchange area (2 slots of the max padded shape) + 256 B flag
    # tail, all inside the ONE symmetric allocation: every peer-dereferenced
    # pointer in this route is rendezvous'd symmetric memory, exactly like
    # the weight CE gathers and the PPC push plane (C219: the v7 probe pulled
    # from peers' ORDINARY pool tensors, which are not P2P-accessible across
    # processes -> SIGSEGV at world 8; in-bounds only at world 1).
    tsb = _WMOV_MAX_TOKENS * d * 2
    total = len(layers) * slot_bytes + 2 * tsb + 256
    raw8 = _SymmetricMemory.empty_strided_p2p(
        (total,), (1,), torch.uint8, dev,
        parallel.tp_group.device_group.group_name,
    )
    symm = _SymmetricMemory.rendezvous(raw8.view(torch.bfloat16))
    raw8[len(layers) * slot_bytes :].view(torch.int64).zero_()
    # Host ints read ONCE: the CE route bakes peer pointers into the memcpy
    # calls; per-call reads would device-sync under graph capture. The flag
    # tail (256 B) stays OUT of the weight arena view (C217: the un-sliced
    # view made numel 520,093,824 != 62*8192*1024 and parked every rank).
    arena = (
        raw8[: len(layers) * slot_bytes]
        .view(torch.bfloat16)
        .view(len(layers), rows, d)
    )
    for i, linear in enumerate(layers):
        old = linear.weight.data
        linear.weight.data = arena[i]
        arena[i].copy_(old)  # same shape/stride/values: decode stays bitwise
        del old
        linear._wmov_layer = i
    # Return the freed shard storages before KV sizing.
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
    # Static exchange buffers, sliced per shape: a captured WMOV segment
    # allocates nothing on the graph pool (C211: v4 pinned ~100 MB/shape).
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
    # Token-exchange plane inside the same symmetric allocation: my pushed
    # rows land in each peer's area (slot parity by layer), peers' publishes
    # (per-copy, PPC pattern) gate my per-sender consumer waits. Flag cells
    # live in the 256 B tail (own cells; no interaction with the prefill
    # push plane's arena).
    st.tok_off = len(layers) * slot_bytes
    st.tok_slot_bytes = tsb
    st.tok_flags = torch.tensor(
        [int(p) + st.tok_off + 2 * tsb for p in symm.buffer_ptrs],
        dtype=torch.int64, device=dev,
    )
    st.tok_area = raw8[st.tok_off : st.tok_off + 2 * tsb]
    st.tok_state = torch.zeros(2 + 2 * world, dtype=torch.int64, device=dev)
    st.recv_shadow = torch.empty(
        _WMOV_MAX_TOKENS, d, device=dev, dtype=torch.bfloat16
    )
    st.gate_buf = torch.empty(
        _WMOV_MAX_TOKENS, d, device=dev, dtype=torch.bfloat16
    )
    st.gate_ops = {}
    st.shadow_buf = torch.zeros(2 * world, dtype=torch.int64, device=dev)
    st.shadow_row = torch.zeros(2 * world, dtype=torch.int64, device=dev)
    st.shadow_logged = set()
    st.shadow_fwd = 0
    st.tok_mod = None
    try:
        from sglang.kernels.ops.communication import (
            muse_spark_prefill_push as _mpp,
        )

        st.tok_mod = _mpp._jit_module(world)
    except Exception as e:  # noqa: BLE001 - the a2a path stays
        logger.info("wmov token-plane jit unavailable (%s); a2a stays", e)
    st.pull_ok = False
    return st


def _wmov_forward(linear, x: torch.Tensor, padded: int, st: _Wmov):
    """Token-shard exchange + full-weight GEMM; the weight was gathered one
    layer ahead by the attention-break hook. Static max-size slices: a
    captured segment allocates nothing (no per-shape pool pinning).

    wmov9: when the token pull plane is engaged, the exchange bytes are
    pulled from the peers' symmetric areas into my static recv -- one 1-D
    memcpy per sender, gated by that sender's per-copy publish (the break
    hook's local writes). The bytes are identical to the a2a exchange
    (bitwise); the memcpys are 1-D so they stay exec-updatable (C209's
    err=910 was 2-D only), and no NCCL op remains inside the captured
    segments. The eager fallback keeps the a2a."""
    S = padded // st.world
    nb = S * st.d * 2
    slot = linear._wmov_layer % 2
    if st.pull_ok:
        # wmov15: the attention break already exchanged this layer's
        # post-norm rows into the static recv (eager NCCL a2a, outside any
        # captured segment, so no graph-pool pin); permute + GEMM only.
        st.xbuf[:S].view(S, st.world, st.d).copy_(
            st.recv[:padded].view(st.world, S, st.d).permute(1, 0, 2)
        )
        out = st.outbuf[:S]
        torch.mm(st.xbuf[:S], st.full[linear._wmov_layer % 2].t(), out=out)
        return out
    else:
        recv = st.recv[:padded]
        # The pynccl a2a splits FLAT tensors (narrow on dim 0 by numel /
        # world), so hand it 1-D views; both are contiguous row-major, so
        # element chunk i is exactly the [i*S, (i+1)*S) row block
        # all_to_all_single means.
        st.group.all_to_all_single(recv.view(-1), x.view(-1))
        X = st.xbuf[:S]
        X.view(S, st.world, st.d).copy_(
            recv.view(st.world, S, st.d).permute(1, 0, 2)
        )
        out = st.outbuf[:S]
        torch.mm(X, st.full[linear._wmov_layer % 2].t(), out=out)
        return out


_wmov_pending = -1


def wmov_stream_capturing() -> bool:
    """Current stream mid-capture (the backend's own NVIDIA-trusted
    check; torch's own query is unreliable there)."""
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
    """Eager-region hook (break body + plain-eager site): join W(L), fork
    W(L+1) on the CE stream. No capture is active here, so the memcpys
    never become graph nodes (in-graph gathers died as dedup err=910,
    C209/C210). Overlaps attention(L) + o_proj(L)/MoE(L); the fork's slot's
    last reader ran before this break. Replay-safe: shapes/global state.
    """
    st = _wmov
    if st is None or num_tokens < _WMOV_MIN_TOKENS:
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


def _wmov_publish_rows(layer_id: int, output: torch.Tensor, forward_mode):
    """wmov13: under the model's route predicate (same rows, same mode), the
    staged o_gate is this layer's: publish op(x, gate), the a2a path's
    post-norm bytes. Otherwise the raw rows, as before."""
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
    """End-of-break hook (target layers only, via the _wmov_hook tag): this
    rank's attention has written x; write its row blocks into MY symmetric
    token area (a plain local write) and publish one flag per destination,
    so every peer's captured consumer can pull the same bytes the a2a
    would have delivered from my symmetric window. Replay-safe: re-executes
    from live state only. No peer-dereferenced pointer is ever outside the
    rendezvous'd symmetric allocation (C219), and no remote write is ever
    issued (the w8chk class: this environment's runtime moved zero bytes
    for local->remote window copies)."""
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
        # wmov15: the route fires (post-norm rows): exchange them here,
        # eagerly, into the static recv the captured consumer permutes.
        if n % st.world:
            raise RuntimeError(f"wmov a2a rows {n} not divisible by {st.world}")
        st.group.all_to_all_single(st.recv[:n].view(-1), rows.reshape(-1))
        return
    _wmov_write_tokens(st, layer_id % 2, rows, n)
    if _WM_SHADOW:
        # Read the transport counters from the PREVIOUS captured segment
        # (one-layer skew by construction); log the first mismatch once.
        tot = int(st.shadow_buf.sum().item())
        if tot > 0 and (layer_id - 1) % 2 not in st.shadow_logged:
            st.shadow_logged.add((layer_id - 1) % 2)
            logger.warning(
                "WM_SHADOW mismatch: near_layer=%d fwd=%d counts=%s "
                "first_rows=%s",
                layer_id, st.shadow_fwd,
                st.shadow_buf.tolist(), st.shadow_row.tolist(),
            )
        if layer_id == 0:
            st.shadow_fwd += 1
