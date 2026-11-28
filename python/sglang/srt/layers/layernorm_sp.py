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

import functools
import itertools
import logging
from typing import Optional

import torch
import torch.distributed as dist

from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
    get_schedule,
    get_server_args,
)
from sglang.srt.utils.common import ceil_align, get_device_capability, is_cuda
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


def runs_sp(forward_mode, num_tokens: int) -> bool:
    """Whether this forward runs SP: an enabled model, an EXTEND forward of at least ``sp.min_tokens`` rows.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    sp_flags = get_flags().sp
    return (
        sp_flags.enabled
        and forward_mode == ForwardMode.EXTEND
        and num_tokens >= sp_flags.min_tokens
    )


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


def chunk_rows(rows: int, k: int = 1) -> int:
    if torch.cuda.is_current_stream_capturing():
        return rows
    chunk = max(get_schedule().chunked_prefill_size or 0, 0)
    return max(rows, ceil_align(min(chunk, get_server_args().cuda_graph_max_bs_prefill or chunk), k))


def sp_exit_gather(hidden_states: torch.Tensor, num_tokens: int, cap=False) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens`` (dropping the entry-scatter padding)."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states[:num_tokens]
    hidden_states = hidden_states.contiguous()
    rows = hidden_states.shape[0] * tp_size
    cap = cap and hidden_states.is_cuda
    output = hidden_states.new_empty((chunk_rows(rows, tp_size) if cap else rows, *hidden_states.shape[1:]))[:rows]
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
    hidden_states = sp_exit_gather(hidden_states, num_tokens, True)
    if hidden_states_before_norm is not None:
        hidden_states_before_norm = sp_exit_gather(hidden_states_before_norm, num_tokens, True)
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
    use_symm_mem = _HAS_TORCH_SYMM_MEM_FUSED and getattr(
        linear, "_sp_use_symm_mem", True
    )
    if (
        not (use_symm_mem or getattr(linear, "_sp_use_cutlass", False))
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
    prev = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    if padded != num_tokens:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        full = _plane_matmul(linear, x, bias)
        if full is None:
            full = linear.quant_method.apply(linear, x, bias)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output


def _plane_matmul(linear, x: torch.Tensor, bias) -> Optional[torch.Tensor]:
    """``x @ weight.T`` written into the custom all-reduce's pull plane, which the reduce-scatter then reduces in
    place; None when the plane does not take it."""
    from sglang.srt.layers.quantization.unquant import (
        Bf16GemmBackend,
        UnquantizedLinearMethod,
        get_bf16_gemm_backend,
    )
    comm = getattr(get_parallel().tp_group, "ca_comm", None)
    if (
        bias is not None
        or x.dtype != torch.bfloat16
        or not hasattr(comm, "pull_plane_view")
        or type(linear.quant_method) is not UnquantizedLinearMethod
        or get_bf16_gemm_backend() != Bf16GemmBackend.AUTO
    ):
        return None
    full = comm.pull_plane_view(x.shape[0], linear.weight.shape[0])
    if full is not None:
        torch.mm(x, linear.weight.t(), out=full)
    return full


@functools.lru_cache(maxsize=None)
def _cuda_memcpy_2d_async():
    """``cudaMemcpy2DAsync`` from the CUDA runtime that the custom all-reduce
    already loads; torch has no pitched copy from a peer's IPC mapping."""
    import ctypes
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        CudaRTLibrary,
    )
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    fn = CudaRTLibrary().lib.cudaMemcpy2DAsync
    fn.argtypes = [ptr, size, ptr, size, size, size, ctypes.c_int, ptr]
    fn.restype = ctypes.c_int
    return fn


_CUDA_MEMCPY_DEVICE_TO_DEVICE = 3


def _copy2d(dst, dpitch, src, spitch, width, rows, stream, name="sliding-window halo"):
    err = _cuda_memcpy_2d_async()(
        dst, dpitch, src, spitch, width, rows, _CUDA_MEMCPY_DEVICE_TO_DEVICE, stream.cuda_stream
    )
    if err:
        raise RuntimeError(f"{name}: cudaMemcpy2DAsync error {err}")


class OProjHeadGather:
    """SP g-bar for the attention output projection of long prefill chunks. The FLOPs are the same and the K
    reduction happens inside one FP32-accumulating GEMM, where the tensor-parallel path adds BF16 partial sums
    across ranks."""

    def __init__(self, linears):
        self.linears = list(linears)
        self.max_rows = 0
        self.ready = False
        self._tried = False
        self._pending = False
        self._pulled = None
        self.eligible = self._validate()

    def _validate(self) -> bool:
        group = getattr(self.linears[0], "tp_group", None) if self.linears else None
        if group is None or group.world_size == 1:
            return False
        shape = self.linears[0].weight.shape
        for linear in self.linears:
            w = linear.weight
            if (
                linear.tp_group is not group
                or linear.bias is not None
                or not w.is_cuda
                or w.dtype != torch.bfloat16
                or w.ndim != 2
                or not w.is_contiguous()
                or w.shape != shape
                or w.device != self.linears[0].weight.device
            ):
                return False
        device = self.linears[0].weight.device
        if not is_cuda() or get_device_capability(device.index)[0] != 9:
            return False
        self.group = group
        self.tp_size = group.world_size
        self.rank = group.rank_in_group
        self.hidden, self.width = shape
        self.device = device
        self.min_rows = self.tp_size * self.width
        return True

    def applies(self, num_tokens: int) -> bool:
        """Whether this SP forward takes the gather."""
        return (
            self.ready
            and get_forward().sp_active
            and self.min_rows <= num_tokens <= self.max_rows
        )

    def prepare(self, max_rows: int) -> None:
        """Map the peers' weights and allocate exchange buffers for up to ``max_rows`` rows. Collective: every rank calls
        it after weight load, before the KV pool is sized (later calls change nothing)."""
        if self.eligible and not self._tried:
            self._tried = True
            self.max_rows = max_rows
            self._exchange()

    def _all_ranks_ok(self, ok: bool, ipc=None) -> bool:
        flag = torch.tensor([int(ok)], device="cpu")
        dist.all_reduce(flag, dist.ReduceOp.MIN, group=self.group.cpu_group)
        if flag.item():
            return True
        if ipc is not None:
            try:
                ipc.destroy()
            except Exception:
                pass
        return False
    _name = "o_proj head gather"
    _pull_own = True

    def _buffers(self, tp, h, w, shard):
        weight = torch.empty((h, tp * w), dtype=torch.bfloat16, device=self.device)
        return weight, weight.new_empty((2, tp, shard, w))

    def _share(self, alloc, name):
        """(IPC manager, every rank's pointers) for the pointers ``alloc()`` allocates or names on this rank, or
        None on every rank."""
        ipc = handles = mapped = None
        try:
            from sglang.kernels.ops.communication.all_reduce import IPCManager
            local = alloc()
            ipc = IPCManager()
            handles = [(list(h), int(o)) for h, o in ipc.batch_get_handles(local)]
        except Exception:
            logger.warning(f"{name} off: allocation or CUDA IPC export failed", exc_info=True)
        if not self._all_ranks_ok(handles is not None, ipc):
            return None
        peers = [None] * self.tp_size
        dist.all_gather_object(peers, handles, group=self.group.cpu_group)
        try:
            mapped = [local if p == self.rank else [int(x) for x in ipc.batch_open_handles(peers[p])] for p in range(self.tp_size)]
            torch.cuda.synchronize(self.device)
        except Exception:
            mapped = None
            logger.warning(f"{name} off: CUDA IPC open failed", exc_info=True)
        if not self._all_ranks_ok(mapped is not None, ipc):
            return None
        return ipc, mapped

    def _exchange(self) -> bool:
        tp, h, w = self.tp_size, self.hidden, self.width
        local, bufs = [linear.weight.data_ptr() for linear in self.linears], []
        def alloc():
            torch.cuda.synchronize(self.device)
            bufs[:] = self._buffers(tp, h, w, ceil_align(self.max_rows, tp) // tp)
            return local + [bufs[1].data_ptr()]
        got = self._share(alloc, self._name)
        if got is None:
            return False
        (self._ipc, mapped), self._local = got, local
        self._shards = [m[:-1] for m in mapped]
        self._peer_recv = [m[-1] for m in mapped]
        weight, recv = self.weight, self._recv = bufs
        self._arrived = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._all_arrived = torch.zeros(tp, dtype=torch.int32, device=self.device)
        self._copy_stream = torch.cuda.Stream(self.device)
        self._copied = torch.cuda.Event()
        self._order = [(self.rank + s) % tp for s in range(tp)]
        self.ready = True
        logger.info(
            "%s on from %d to %d rows: %d layers, %.0f MiB buffers per rank",
            self._name,
            self.min_rows,
            self.max_rows,
            len(self.linears),
            (weight.numel() + recv.numel()) * weight.element_size() / 2**20,
        )
        return True

    def expert_plane(self, moe) -> bool:
        """Shares the MoE input plane (a chunk's rows of the experts' width, then int32 flags[tp]) by its own
        exchange: a refusal or a failure on any rank leaves it off on all."""
        from cuda.bindings import runtime
        tp, width, bufs = self.tp_size, moe[0].expert_hidden_size, []
        def alloc():
            if tp > 8 or not all(m.ep_size == tp and m.expert_hidden_size == width for m in moe):
                raise ValueError("MoE layers not eligible")
            err, stream = runtime.cudaStreamCreateWithFlags(runtime.cudaStreamNonBlocking)
            if int(err) or stream is None:
                raise RuntimeError(f"feed stream: {err}")
            bufs.append(stream)
            bufs.append(self.weight.new_zeros(ceil_align(self.max_rows, tp) * width + 2 * tp))
            return [bufs[1].data_ptr()]
        got = self._share(alloc, "SP expert plane")
        if got is None:
            if bufs:
                runtime.cudaStreamDestroy(bufs[0])
            return False
        (self._plane_ipc, mapped), plane = got, bufs[1]
        self._peer_xin, self.first_moe = [m[0] for m in mapped], moe[0].layer_idx
        self.xin, self.flags = plane[: -2 * tp].view(-1, width), plane[-2 * tp :].view(torch.int32)
        self._feed_stream = torch.cuda.ExternalStream(int(bufs[0]), device=self.device)
        return True

    def expert_feed(self, x: torch.Tensor, experts, layer_idx: int) -> torch.Tensor:
        """This rank's rows to every peer's plane, then its flags[rank] = layer_idx + 1;
        run_experts waits for source rank - w before its w-th wave."""
        from cuda.bindings import driver as cu
        tp, r, n, k = self.tp_size, self.rank, x.shape[0], layer_idx + 1
        x, nbytes, st = x.contiguous(), x.numel() * x.element_size(), self._feed_stream
        st.wait_stream(torch.cuda.current_stream(self.device))
        flags, geq = self.xin.numel() * 2, cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ
        for s in range(1, tp):
            p = (r + s) % tp
            err = cu.cuMemcpyDtoDAsync(self._peer_xin[p] + r * nbytes, x.data_ptr(), nbytes, st.cuda_stream)[0]
            if err or cu.cuStreamWriteValue32(st.cuda_stream, self._peer_xin[p] + flags + 4 * r, k, 0)[0]:
                raise RuntimeError("expert plane: push failed")
        self.xin[r * n : (r + 1) * n].copy_(x)
        def wait(w):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            if cu.cuStreamWaitValue32(stream, self._peer_xin[r] + flags + 4 * ((r - w) % tp), k, geq)[0]:
                raise RuntimeError("expert plane: wait failed")
        experts._arrival = (r, n, wait)
        return self.xin[: tp * n]

    def expert_done(self, experts) -> None:
        experts._arrival = None
        torch.cuda.current_stream(self.device).wait_stream(self._feed_stream)

    def pull(self, layer: int) -> bool:
        """Start copying ``layer``'s full weight into the shared buffer."""
        if not self.ready:
            return False
        if self.linears[layer].weight.data_ptr() != self._local[layer]:
            raise RuntimeError(
                f"{self._name}: weight of layer {layer} moved after the IPC exchange"
            )
        stream = self._copy_stream
        stream.wait_stream(torch.cuda.current_stream(self.device))
        row_bytes = self.width * self.weight.element_size()
        step, pitch = self._pull_layout(row_bytes)
        for p in self._order[0 if self._pull_own else 1 :]:
            dst = self.weight.data_ptr() + p * step
            _copy2d(dst, pitch, self._shards[p][layer], row_bytes, row_bytes, self.hidden, stream, self._name)
        self._copied.record(stream)
        self._pending, self._pulled = True, layer
        return True

    def _pull_layout(self, row_bytes):
        return row_bytes, self.tp_size * row_bytes

    def wait(self) -> None:
        """Order the current stream after the last ``pull``."""
        if self._pending:
            torch.cuda.current_stream(self.device).wait_event(self._copied)
            self._pending = False

    def project(
        self, x: torch.Tensor, layer: int, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """``[M, K / tp]`` heads of all rows -> ``[ceil(M / tp), h]`` output of this
        rank's rows, the layout ``sp_entry_scatter`` gives the residual stream."""
        from sglang.srt.layers.communication.muse_spark_gemm_ag import bf16_projection
        x = x.contiguous()
        num_tokens = x.shape[0]
        padded = ceil_align(num_tokens, self.tp_size)
        if padded != num_tokens:
            x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
        shard = padded // self.tp_size
        send = x.view(self.tp_size, shard, self.width)
        recv = self._recv[layer % 2, :, :shard]
        stream = torch.cuda.current_stream(self.device)
        nbytes = shard * self.width * x.element_size()
        slot = self._recv[0, 0].numel() * x.element_size()
        offset = ((layer % 2) * self.tp_size + self.rank) * slot
        for p in self._order[1:]:
            _copy2d(self._peer_recv[p] + offset, nbytes, send[p].data_ptr(), nbytes, nbytes, 1, stream, self._name)
        recv[self.rank].copy_(send[self.rank])
        self.group.all_gather_into_tensor(self._all_arrived, self._arrived)
        self.wait()
        heads = recv.transpose(0, 1).reshape(shard, self.tp_size * self.width)
        return bf16_projection(heads, self.weight, out=out)


class QKVHeadScatter(OProjHeadGather):
    """SP g for the fused qkv (+ gate) projection of the full-attention layers: each rank projects its own rows with
    every rank's shard, so each element is the shard path's dot product over K (bitwise with cuBLAS on Hopper)."""
    _name = "qkv head scatter"
    _pull_own = False

    def _validate(self) -> bool:
        if not super()._validate() or self.width <= self.hidden:
            return False
        self.min_rows = self.tp_size * self.hidden
        return True

    def _buffers(self, tp, h, w, shard):
        weight = torch.empty((tp * h, w), dtype=torch.bfloat16, device=self.device)
        return weight, weight.new_empty((tp, shard, h))

    def _pull_layout(self, row_bytes):
        return self.hidden * row_bytes, row_bytes

    def pull_next(self, i: int) -> None:
        self.pull((i + 1) % len(self.linears))

    def on_flush(self) -> None:
        """At a successful /flush_cache (every rank at the same step): drop the layer-0 pull the last full layer
        started, so the first scatter after it pulls its own weights."""
        if self.ready:
            self._copy_stream.synchronize()
        self._pending, self._pulled = False, None

    def output(self, rows: int) -> torch.Tensor:
        """``[rows, N]`` that ``scatter`` fills, fixed across graph replays."""
        return self._recv.view(-1)[: rows * self.hidden].view(rows, self.hidden)

    def scatter(self, x: torch.Tensor, i: int) -> None:
        """Fill ``output(tp * shard)`` from this rank's ``[shard, K]`` rows ``x``."""
        from sglang.srt.layers.communication.muse_spark_gemm_ag import bf16_projection
        tp, n, es = self.tp_size, self.hidden, x.element_size()
        if self._pulled != i:
            self.pull(i)
        self.wait()
        x, shard, linear = x.contiguous(), x.shape[0], self.linears[i]
        offset = self.rank * shard * n * es
        stream = torch.cuda.current_stream(self.device)
        # pull() skips our own weight slot. Use it as two alternating send buffers.
        local = self.weight[self.rank * n : (self.rank + 1) * n].view(-1)
        pipeline = 2 * shard * n <= local.numel()
        copy = self._copy_stream
        if pipeline:
            stage = local[: 2 * shard * n].view(2, shard, n)
        for j, p in enumerate(self._order):
            if p == self.rank:
                y = bf16_projection(x, linear.weight)
                self.output(tp * shard)[p * shard :][:shard].copy_(y)
                continue
            weight = self.weight[p * n : (p + 1) * n]
            if pipeline:
                if j > 2:
                    stream.wait_event(previous)
                y = bf16_projection(x, weight, out=stage[j % 2])
                copy.wait_stream(stream)
            else:
                y = bf16_projection(x, weight)
            nbytes = shard * n * es
            _copy2d(self._peer_recv[p] + offset, nbytes, y.data_ptr(), nbytes, nbytes, 1,
                    copy if pipeline else stream, self._name)
            if pipeline:
                if j > 1:
                    previous = completed
                completed = copy.record_event()
        if pipeline:
            stream.wait_stream(copy)
        self.group.all_gather_into_tensor(self._all_arrived, self._arrived)


def halo_plan(lens, prefixes, tp, shard, window, tile, halo, max_caches):
    """Every rank's plan for ``SlidingWindowHalo``, or None where it does not apply: (segments, dummy query rows in
    front of the first segment, reads the last rows of rank - 1, caches) a rank; a segment is (request, first
    chunk row on this rank, end row, position of the first row, runs of (first position, end position, first
    slot)); a cache is (request, first position, end position, first slot)."""
    if shard < halo or window + tile - 1 > halo:
        return None
    starts = list(itertools.accumulate(lens, initial=0))
    if starts[-1] > tp * shard:
        return None
    plans = []
    for r in range(tp):
        lo, hi = r * shard, min((r + 1) * shard, starts[-1])
        segs, caches, dummies, prev = [], [], 0, False
        for i, (start, pre) in enumerate(zip(starts, prefixes)):
            a, b = max(start, lo), min(starts[i + 1], hi)
            if a >= b:
                continue
            pos0, d = pre + a - start, (a - start) % tile
            runs = [(pos0, pos0 + b - a, halo + a - lo)]
            first = pos0
            if a > start:
                dummies, prev = d, True
                r0 = max(start, lo - halo)
                first = pre + r0 - start
                runs.insert(0, (first, pos0, r0 - lo + halo))
            need = max(0, pos0 - d - window)
            if need < first:
                if len(caches) == max_caches:
                    return None
                slot = halo + shard + (len(caches) + 1) * halo - (pre - need)
                if a == lo == start:
                    slot = halo - (pre - need)
                caches.append((i, need, pre, slot))
                runs.insert(0, (need, pre, slot))
            segs.append((i, a, b, pos0, tuple(runs)))
        plans.append((tuple(segs), dummies, prev, tuple(caches)))
    return plans


def _halo_uses_sgl_fa3():
    from sglang.kernels.ops.attention.flash_attention_v3 import _load_fa3_kernels
    try:
        from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
    except ImportError:
        return False
    kernels = _load_fa3_kernels()
    return (kernels.get("flash_attn_with_kvcache") is flash_attn_with_kvcache
            and kernels.get("flash_attn_varlen_func") is flash_attn_varlen_func)


def _halo_kv_span(plan, window, q_tile, kv_heads, num_sms, splits):
    """Slice of the local KV plane usable by one packed, single-split FA3 call."""
    segs, dummies, _, _ = plan
    if len(segs) != 1:
        return None
    _, a, b, pos, runs = segs[0]
    q_rows = b - a + dummies
    if q_rows < q_tile:
        return None
    if splits != 1 and not (splits == 0 and -(-q_rows // q_tile) * kv_heads >= 0.8 * num_sms):
        return None
    offset = runs[-1][2] - pos
    if any(slot - first != offset for first, _, slot in runs):
        return None
    first = max(0, pos - dummies - window)
    return slice(offset + first, offset + pos + b - a)


def _pinned(values, device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32).pin_memory().to(device, non_blocking=True)


class SlidingWindowHalo:
    """Sliding-window attention of long SP prefill chunks, position-locally: rank r computes every head of its own
    rows from the keys inside its window, with no input all-gather and no head exchange."""
    TILE_ROWS = 192
    MAX_CACHES = 8

    def __init__(self, attns, head_gather):
        self.attns, self.gather = list(attns), head_gather
        self.index = {a.layer_idx: i for i, a in enumerate(self.attns)}
        self.ready = self._tried = False
        self._plan = self._pending = self._pushed = None
        self._o_ready = {}
        self._seq = 0
        a = self.attns[0] if self.attns else None
        self.eligible = bool(
            a is not None
            and head_gather.eligible
            and a.head_dim == 64
            and a.rotary_emb is not None
            and a.num_heads % a.num_kv_heads == 0
            and self.TILE_ROWS % (a.num_heads // a.num_kv_heads) == 0
            and all(
                x.qkv_proj.weight.shape == a.qkv_proj.weight.shape
                and x.qkv_proj.weight.dtype == torch.bfloat16
                and x.qkv_proj.bias is None
                and x.rotary_emb is not None
                and x.attn.sliding_window_size == a.attn.sliding_window_size > 0
                for x in self.attns
            )
        )
        if self.eligible:
            self.tp, self.rank = head_gather.tp_size, head_gather.rank
            self.n, self.k = a.qkv_proj.weight.shape
            self.window = a.attn.sliding_window_size
            self.tile = self.TILE_ROWS // (a.num_heads // a.num_kv_heads)
            self.halo = self.window + self.tile - 1
            self.min_rows = self.tp * self.n

    def applies(self, attn, num_tokens: int) -> bool:
        """Captured decision for an SP chunk of ``num_tokens`` rows a rank."""
        return (
            self.eligible
            and attn.layer_idx in self.index
            and get_forward().sp_active
            and self.gather.ready
            and self.min_rows <= num_tokens * self.tp <= self.gather.max_rows
            and num_tokens >= self.halo
        )

    def prepare(self) -> None:
        """Map the peers' qkv weights, allocate the buffers (before the KV pool is sized)."""
        if self.eligible and self.gather.ready and not self._tried:
            self._tried = True
            self._arm(ceil_align(self.gather.max_rows, self.tp) // self.tp)

    def _arm(self, shard: int) -> bool:
        tp, n, k, h, a = self.tp, self.n, self.k, self.halo, self.attns[0]
        dev = self.gather.device
        slots = h + shard + self.MAX_CACHES * h
        kv = a.kv_size * tp
        self._kv_bytes, self._wb_bytes = slots * kv, shard * kv
        recv = self.gather._recv.view(-1).view(torch.uint8)
        sizes = [(shard + self.tile) * tp * a.q_size, (shard + self.tile) * tp * a.q_size * 2, shard * tp * a.kv_size * 2]
        def alloc():
            if sum(sizes) > recv.numel():
                raise ValueError("the head gather's receive buffer is too small")
            size = 2 * self._kv_bytes + 2 * self._wb_bytes + 16 * tp
            self.plane = torch.zeros(size, dtype=torch.uint8, device=dev)
            self.pull = torch.empty((tp - 1, n, k), dtype=torch.bfloat16, device=dev)
            self.qkv = torch.empty((shard, tp * n), dtype=torch.bfloat16, device=dev)
            q, o, kk = torch.split(recv[: sum(sizes)], sizes)
            self.q = q.view(torch.float8_e4m3fn).view(shard + self.tile, tp * a.q_size)
            self.out = o.view(torch.bfloat16).view(shard + self.tile, tp * a.num_heads, a.head_dim)
            self.k_out = kk.view(torch.bfloat16).view(shard * tp, a.kv_size)
            self.stage = torch.empty((2, tp * self.MAX_CACHES * h, a.kv_size), dtype=torch.uint8, device=dev)
            self.o2 = torch.empty_like(self.gather.weight)
            return [x.qkv_proj.weight.data_ptr() for x in self.attns] + [self.plane.data_ptr()]
        got = self.gather._share(alloc, "sliding-window halo")
        if got is None:
            self.plane = self.pull = self.qkv = self.q = self.out = self.k_out = self.stage = self.o2 = None
            return False
        from cuda.bindings import driver
        (self._ipc, mapped), self._driver = got, driver
        self._weights, self._planes = [m[:-1] for m in mapped], [m[-1] for m in mapped]
        self._local = mapped[self.rank][:-1]
        self.shard, self.slots, self.kv = shard, slots, kv
        self._streams = [torch.cuda.Stream(dev) for _ in range(2)]
        self._pulled = torch.cuda.Event()
        rows = h + torch.arange(shard, device=dev)
        self._loc = (rows[:, None] * tp + torch.arange(tp, device=dev)).flatten()
        _prewarm_halo_kv_wb(kv // tp, dev)
        self.ready = True
        mib = sum(t.numel() * t.element_size() for t in (self.plane, self.pull, self.qkv, self.stage, self.o2)) >> 20
        logger.info("sliding-window halo on: %d layers from %d rows, %d MiB a rank", len(self.attns), self.min_rows, mib)
        return True

    def _flag_addr(self, rank: int, kind: int, src: int) -> int:
        return self._planes[rank] + 2 * self._kv_bytes + 2 * self._wb_bytes + 4 * (kind * self.tp + src)

    def _check(self, result) -> None:
        if result[0] != self._driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"sliding-window halo: stream memop failed: {result[0]}")

    def _flag(self, stream, rank: int, kind: int, value: int) -> None:
        addr = self._flag_addr(rank, kind, self.rank)
        self._check(self._driver.cuStreamWriteValue32(stream.cuda_stream, addr, value, 0))

    def _wait(self, kind: int, ranks, value: int) -> None:
        drv, ops = self._driver, []
        for p in ranks:
            op = drv.CUstreamBatchMemOpParams()
            op.operation = drv.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_WAIT_VALUE_32
            op.waitValue.address = self._flag_addr(self.rank, kind, p)
            op.waitValue.value = value
            op.waitValue.flags = drv.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ
            ops.append(op)
        if ops:
            stream = torch.cuda.current_stream(self.gather.device).cuda_stream
            self._check(drv.cuStreamBatchMemOp(stream, len(ops), ops, 0))

    def _issue_pull(self, i: int, stream=None) -> None:
        """Pull the peers' qkv shards of ``self.attns[i]`` after the GEMMs
        queued so far (or behind ``stream``, which waited for them)."""
        if self.attns[i].qkv_proj.weight.data_ptr() != self._local[i]:
            raise RuntimeError("qkv weight moved after the CUDA IPC exchange")
        if stream is None:
            stream = self._streams[0]
            stream.wait_stream(torch.cuda.current_stream(self.gather.device))
        size = self.n * self.k * 2
        for s in range(1, self.tp):
            p = (self.rank + s) % self.tp
            _copy2d(self.pull[p - (p > self.rank)].data_ptr(), size, self._weights[p][i], size, size, 1, stream)
        self._pulled.record(stream)
        self._pending = i

    def _forward_plan(self, batch, positions, shard, backend):
        from sglang.srt.environ import envs
        lens, pre = batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu
        if not lens or not pre:
            return None
        plans = halo_plan(lens, pre, self.tp, shard, self.window, self.tile, self.halo, self.MAX_CACHES)
        if plans is None:
            return None
        me = plans[self.rank]
        segs = me[0]
        lens_q = [b - a for _, a, b, _, _ in segs]
        if lens_q:
            lens_q[0] += me[1]
        span = None
        if (
            envs.SGLANG_USE_SGL_FA3_KERNEL.get() and getattr(backend, "fa_impl_ver", None) == 3
            and all(attn.head_dim == 64 and attn.attn.logit_cap == 0.0 for attn in self.attns)
            and _halo_uses_sgl_fa3()
        ):
            sms = torch.cuda.get_device_properties(self.gather.device).multi_processor_count
            span = _halo_kv_span(me, self.window, self.tile, self.kv // self.attns[0].head_dim, sms, backend.num_splits)
        table = seqlens = cu_q = None
        if span is None:
            lengths = [p + b - a for _, a, b, p, _ in segs] or [1]
            table = torch.zeros((max(1, len(segs)), max(lengths)), dtype=torch.int32, pin_memory=True)
            for j, seg in enumerate(segs):
                for p0, p1, slot in seg[4]:
                    table[j, p0:p1] = torch.arange(slot, slot + p1 - p0, dtype=torch.int32)
            table = table.to(self.gather.device, non_blocking=True)
            seqlens = _pinned(lengths, self.gather.device)
            cu_q = _pinned(list(itertools.accumulate(lens_q, initial=0)), self.gather.device)
        sends, src, staged = [], [], 0
        for q, plan in enumerate(plans):
            for req, p0, p1, slot in plan[3]:
                sends.append((q, staged, p1 - p0, slot))
                src.append((req, p0, p1))
                staged += p1 - p0
        own = positions[self.rank * shard : (self.rank + 1) * shard]
        return dict(
            plans=plans, me=me, rows=sum(b - a for _, a, b, _, _ in segs), sends=sends, src=src,
            span=span, table=table, seqlens=seqlens, cu_q=cu_q,
            max_q=max(lens_q, default=1),
            positions=own.repeat_interleave(self.tp).contiguous(),
            n=sum(lens),
        )

    def run(self, attn, hidden, positions, out, batch, backend) -> None:
        """``out`` = the attention output projection of this rank's rows."""
        shard = hidden.shape[0]
        i = self.index[attn.layer_idx]
        if i == 0:
            self._plan = self._forward_plan(batch, positions, shard, backend) if self.ready else None
        store = attn._fused_kv_store(batch) if self._plan is not None else None
        if store is None:
            if self._o_ready:
                torch.cuda.current_stream(self.gather.device).wait_stream(self._streams[1])
                self._o_ready.clear()
            self._head_sharded(attn, hidden, positions, out)
        else:
            self._position_local(attn, hidden, out, store, backend, i)
        if i == len(self.attns) - 1:
            self._plan = None

    def on_flush(self) -> None:
        """At a successful /flush_cache (every rank at the same step): forget the next layer-0 qkv pull, so the first
        forward after it pulls its own weights."""
        for stream in getattr(self, "_streams", ()):
            stream.synchronize()
        self._plan = self._pending = None
        self._o_ready.clear()

    def _head_sharded(self, attn, hidden, positions, out):
        """The path the captured graph takes without this class, in the break."""
        x = sp_exit_gather(hidden, hidden.shape[0] * self.tp)
        qkv = attn.qkv_proj.quant_method.apply(attn.qkv_proj, x, None)
        del x
        output = qkv.new_empty((qkv.shape[0], attn.q_size))
        attn._prefill_qk_attention.run_eager(qkv, positions, output, True)
        gate = qkv[:, attn.q_size + 2 * attn.kv_size :]
        self.gather.project(attn._fused_o_norm_gate(output, gate), attn.layer_idx, out=out)

    def _prefetch_o(self, nxt, dst, stream):
        g = self.gather
        if g.linears[nxt].weight.data_ptr() != g._local[nxt]:
            raise RuntimeError("o_proj weight moved after the CUDA IPC exchange")
        row = g.width * 2
        for p in g._order[1:]:
            _copy2d(dst.data_ptr() + p * row, self.tp * row, g._shards[p][nxt], row, row, g.hidden, stream)
        self._o_ready[nxt] = (dst, stream.record_event())

    def _position_local(self, attn, hidden, out, store, backend, i):
        from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
        from sglang.kernels.ops.attention.muse_spark_qkv_prep import _module as qkv_prep
        from sglang.srt.layers.communication.muse_spark_gemm_ag import bf16_projection
        plan, me = self._plan, self._plan["me"]
        tp, r, n, h, kv = self.tp, self.rank, self.n, self.halo, self.kv
        shard = hidden.shape[0]
        qkv = self.qkv[:shard]
        width = kv // tp
        value = self._seq + 1
        self._seq += 1
        main = torch.cuda.current_stream(self.gather.device)
        if self._pushed is not None:
            main.wait_event(self._pushed)
        if i == 0:
            self._o_ready.clear()
        if self._pending != i:
            self._issue_pull(i)
        main.wait_event(self._pulled)
        prev = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        try:
            for p in range(tp):
                w = attn.qkv_proj.weight if p == r else self.pull[p - (p > r)]
                torch.mm(hidden, w.t(), out=qkv[:, p * n : (p + 1) * n])
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev
        k_cache, v_cache, loc = store
        caches = [c.view(torch.uint8).view(c.shape[0], -1) for c in (k_cache, v_cache)]
        if plan["src"]:
            meta = backend.forward_metadata
            table = meta.swa_page_table if meta.swa_page_table is not None else meta.page_table
            idx = torch.cat([table[q, p0:p1] for q, p0, p1 in plan["src"]]).long()
            for c in range(2):
                torch.index_select(caches[c], 0, idx, out=self.stage[c, : idx.numel()])
        scratch_u8 = self.plane[: 2 * self._kv_bytes].view(2, self.slots, kv)
        scratch = scratch_u8.view(torch.float8_e4m3fn)
        rows, d = qkv.view(shard * tp, n), me[1]
        self.q[:d].zero_()
        heads = (-1, attn.num_kv_heads, attn.head_dim)
        q, cos_sin = self.q[d : d + shard].view(shard * tp, -1), attn.rotary_emb.cos_sin_cache
        qkv_prep().run(rows, q, self.k_out[: shard * tp], rows, plan["positions"], cos_sin, scratch[0].view(heads),
                       scratch[1].view(heads), self._loc[: shard * tp], attn.num_heads, attn.num_kv_heads, attn.norm_eps, True)
        stream = self._streams[1]
        stream.wait_stream(main)
        if r + 1 < tp and plan["plans"][r + 1][2]:
            for c in range(2):
                dst = self._planes[r + 1] + c * self._kv_bytes
                _copy2d(dst, h * kv, scratch[c, shard].data_ptr(), h * kv, h * kv, 1, stream)
            self._flag(stream, r + 1, 0, value)
        for q, offset, count, slot in plan["sends"]:
            for c in range(2):
                dst = self._planes[q] + c * self._kv_bytes + slot * kv + r * width
                _copy2d(dst, kv, self.stage[c, offset].data_ptr(), width, width, count, stream)
        for q in sorted({s[0] for s in plan["sends"]}):
            self._flag(stream, q, 1, value)
        wb = 2 * self._kv_bytes
        for s in range(1, tp):
            p = (r + s) % tp
            for c in range(2):
                dst = self._planes[p] + wb + c * self._wb_bytes + r * shard * width
                _copy2d(dst, width, scratch[c, h].data_ptr() + p * width, kv, width, shard, stream)
            self._flag(stream, p, 2, value)
        self._pushed = stream.record_event()
        self._issue_pull((i + 1) % len(self.attns), stream)
        ready, g = self._o_ready.pop(attn.layer_idx, None), self.gather
        wo = g.weight if ready is None else ready[0]
        nxt = self.attns[i + 1].layer_idx if i + 1 < len(self.attns) else -1
        dst = self.o2 if wo is g.weight else g.weight if nxt == attn.layer_idx + 1 else None
        if dst is not None and nxt >= 0:
            self._prefetch_o(nxt, dst, stream)
        wb_bufs = self.plane[2 * self._kv_bytes : 2 * self._kv_bytes + 2 * self._wb_bytes].view(2, -1)
        wb_bufs = wb_bufs[:, : tp * shard * width].view(2, tp, shard, width)
        for c in range(2):
            wb_bufs[c, r].copy_(scratch_u8[c, h : h + shard, r * width : (r + 1) * width])
        pulling = ready is None and self.gather.pull(attn.layer_idx)
        if me[2]:
            self._wait(0, [r - 1], value)
        if me[3]:
            self._wait(1, range(tp), value)
        q_rows = plan["rows"] + d
        o = self.out[: d + shard]
        if plan["span"] is not None:
            from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
            k, v = (scratch[c, plan["span"]].view(1, -1, kv // attn.head_dim, attn.head_dim) for c in range(2))
            q = self.q[:q_rows].view(1, q_rows, -1, attn.head_dim)
            flash_attn_varlen_func(q, k, v, None, None, max_seqlen_q=q_rows, max_seqlen_k=k.shape[1],
                                   softmax_scale=attn.attn.scaling, causal=True, window_size=(self.window, 0),
                                   softcap=attn.attn.logit_cap, num_splits=1, pack_gqa=True, out=o[None, :q_rows], ver=3)
        elif plan["rows"]:
            keys, values = (scratch[c].view(self.slots, 1, -1, attn.head_dim) for c in range(2))
            flash_attn_with_kvcache(
                self.q[:q_rows].view(q_rows, -1, attn.head_dim), keys, values, page_table=plan["table"],
                cache_seqlens=plan["seqlens"], cu_seqlens_q=plan["cu_q"], max_seqlen_q=plan["max_q"],
                softmax_scale=attn.attn.scaling, causal=True, window_size=(self.window, 0),
                softcap=attn.attn.logit_cap, num_splits=backend.num_splits, out=o[:q_rows], ver=3,
            )
        o[q_rows:].zero_()
        gate = rows[:, attn.q_size + 2 * attn.kv_size :]
        o = attn._fused_o_norm_gate(o[d:].view(shard * tp, -1), gate)
        if pulling:
            self.gather.wait()
        if ready is not None:
            wo[:, r * g.width : (r + 1) * g.width].copy_(g.linears[attn.layer_idx].weight)
            main.wait_event(ready[1])
        bf16_projection(o.view(shard, -1), wo, out=out)
        if dst is None and nxt >= 0:
            # The intervening head-sharded layer uses g.weight. Refill o2 once this GEMM releases it.
            stream.wait_stream(main)
            self._prefetch_o(nxt, self.o2, stream)
        self._wait(2, [p for p in range(tp) if p != r], value)
        wb_rows = wb_bufs.reshape(2, tp * shard, width)[:, : plan["n"]]
        if not _halo_kv_wb(wb_rows, caches, loc[: plan["n"]], width):
            dummy = (loc[: plan["n"]] == 0)[:, None]
            for c in range(2):
                rows_c = torch.where(dummy, caches[c][0], wb_rows[c])
                caches[c].index_copy_(0, loc[: plan["n"]].long(), rows_c)


_halo_wb_kernel = None
_halo_wb_warmed: set[tuple] = set()


def _get_halo_wb_kernel():
    global _halo_wb_kernel
    if _halo_wb_kernel is None:
        import triton
        import triton.language as tl

        # Skip n/align specialization: one cubin for all calls.
        @triton.jit(
            do_not_specialize=["n"],
            do_not_specialize_on_alignment=["k_src", "v_src", "k_dst", "v_dst", "loc_ptr"],
        )
        def _kernel(k_src, v_src, k_dst, v_dst, loc_ptr, n, W64: tl.constexpr, BR: tl.constexpr):
            row = tl.program_id(0) * BR + tl.arange(0, BR)
            mr = row < n
            dst = tl.load(loc_ptr + row, mask=mr, other=0).to(tl.int64)
            col = tl.arange(0, W64)
            # Skip dummy slot 0 (matches stock self-copy of caches[c][0]).
            m = (mr & (dst > 0))[:, None]
            s_off = row[:, None].to(tl.int64) * W64 + col[None, :]
            d_off = dst[:, None] * W64 + col[None, :]
            tl.store(k_dst + d_off, tl.load(k_src + s_off, mask=m, other=0), mask=m)
            tl.store(v_dst + d_off, tl.load(v_src + s_off, mask=m, other=0), mask=m)

        _halo_wb_kernel = _kernel
    return _halo_wb_kernel


def _halo_kv_wb(wb_rows, caches, loc, width: int) -> bool:
    w64 = width // 8
    # Pow2 int64 width (tl.arange); 1-D contiguous CUDA int32/64 loc.
    if ((width & 7) or w64 not in (8, 16, 32, 64) or len(wb_rows) != 2 or len(caches) != 2
            or loc.ndim != 1 or not (loc.is_cuda and loc.is_contiguous()) or loc.dtype not in (torch.int32, torch.int64)):
        return False
    ks, vs, kd, vd = wb_rows[0], wb_rows[1], caches[0], caches[1]
    n = loc.numel()
    # Contiguous 8B-aligned 2-D uint8 views on loc.device for view(int64).
    if ks.shape != (n, width) or vs.shape != (n, width) or any(
            t.ndim != 2 or t.shape[1] != width or t.dtype != torch.uint8 or t.device != loc.device
            or not t.is_contiguous() or (t.data_ptr() & 7) for t in (ks, vs, kd, vd)):
        return False
    if n == 0:
        return True
    br = 64 if w64 <= 8 else (32 if w64 <= 16 else 16)
    _get_halo_wb_kernel()[((n + br - 1) // br,)](
        ks.view(torch.int64), vs.view(torch.int64), kd.view(torch.int64), vd.view(torch.int64),
        loc, n, W64=w64, BR=br, num_warps=4,
    )
    return True


def _prewarm_halo_kv_wb(width: int, device: torch.device) -> None:
    d = torch.device(device)
    key = (d.index, width)
    if d.type != "cuda" or (width & 7) or (width // 8) not in (8, 16, 32, 64) or key in _halo_wb_warmed:
        return
    _halo_wb_warmed.add(key)
    # Warm int32/64 cubins before ready (0 post-ready compiles).
    with torch.cuda.device(d):
        wb = torch.zeros((2, 1, width), dtype=torch.uint8, device=d)
        caches = [torch.zeros((2, width), dtype=torch.uint8, device=d) for _ in range(2)]
        for dt in (torch.int32, torch.int64):
            _halo_kv_wb(wb, caches, torch.ones(1, dtype=dt, device=d), width)
