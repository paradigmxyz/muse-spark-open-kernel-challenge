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
    parallel = get_parallel()
    flags = get_flags().sp
    flags.enabled = bool(
        parallel.enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )
    flags.min_tokens = parallel.layernorm_sp_min_tokens
    flags.keep_all_reduce = parallel.layernorm_sp_reduce == "all-reduce"


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, a prefill of at least --layernorm-sp-min-tokens tokens.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not layernorm_sp_enabled() or forward_mode != ForwardMode.EXTEND:
        return False
    min_tokens = get_flags().sp.min_tokens
    if min_tokens <= 0:
        return True
    if num_tokens is None:
        raise ValueError("--layernorm-sp-min-tokens needs the forward's token count")
    return num_tokens >= min_tokens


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


def sp_shard_bounds(*, num_tokens: int, tp_size: int, tp_rank: int) -> tuple[int, int, int]:
    """``(start, end, shard_rows)`` of this rank's real rows in the entry-scatter layout."""
    shard_rows = ceil_align(num_tokens, tp_size) // tp_size
    start = min(tp_rank * shard_rows, num_tokens)
    return start, min(start + shard_rows, num_tokens), shard_rows


def sp_local_rows(full: torch.Tensor) -> torch.Tensor:
    """This rank's shard of a replicated ``[M, ...]`` tensor, padded like ``sp_entry_scatter``."""
    tp_group = get_parallel().tp_group
    if tp_group.world_size == 1:
        return full
    start, end, shard_rows = sp_shard_bounds(
        num_tokens=full.shape[0], tp_size=tp_group.world_size, tp_rank=tp_group.rank_in_group,
    )
    if end - start == shard_rows:
        return full[start:end].contiguous()
    shard = full.new_zeros((shard_rows, *full.shape[1:]))
    shard[: end - start].copy_(full[start:end])
    return shard


def sp_reduce_rows(partial: torch.Tensor) -> torch.Tensor:
    """Sum partial ``[M, ...]`` outputs over TP into this rank's shard (``--layernorm-sp-reduce``)."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return partial
    if get_flags().sp.keep_all_reduce:
        return sp_local_rows(tp_group.all_reduce(partial))
    x = partial.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    output = x.new_empty((padded // tp_size, *x.shape[1:]))
    tp_group.reduce_scatter_tensor(output, x)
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


def reserve_async_tp_workspace(width: int) -> int:
    """Reserve the largest prefill's async-TP workspace (bytes returned); collective, before graph capture."""
    from torch.distributed._symmetric_memory import get_symm_mem_workspace

    from sglang.srt.runtime_context import get_schedule, max_prefill_buffer_tokens

    tp_group = get_parallel().tp_group
    tokens = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
    nbytes = 2 * ceil_align(tokens, tp_group.world_size) // tp_group.world_size
    nbytes *= width * 2
    with torch.inference_mode(False):
        get_symm_mem_workspace(tp_group.device_group.group_name, min_size=nbytes)
    return nbytes


def sp_fused_matmul_eligible(linear, workspace_bytes: int = 0) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS on Blackwell, else NCCL or (async TP) the Torch path
    within its workspace; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends on layer properties and the shape, so TP ranks agree.
    """
    if getattr(linear, "_sp_use_nccl", False):
        return False
    # Larger forwards keep NCCL: regrowing would free the workspace captured graphs use.
    if workspace_bytes > getattr(linear, "_sp_async_tp_bytes", workspace_bytes):
        return False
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
    tile-gated all-gather; other models retain their existing implementation.
    """
    num_tokens = sp_num_tokens()
    shard_bytes = input_parallel.numel() * input_parallel.element_size()
    if sp_fused_matmul_eligible(linear, shard_bytes):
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
    if get_flags().sp.keep_all_reduce:
        return sp_reduce_rows(linear.quant_method.apply(linear, input_, bias))
    tp_size = linear.tp_group.world_size if linear.tp_group is not None else 1
    x = input_.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    # Two output shards: the pipelined reduce-scatter double-buffers them.
    out_shard_bytes = padded // tp_size * linear.weight.shape[0] * x.element_size()
    if sp_fused_matmul_eligible(linear, 2 * out_shard_bytes):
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


# --- MoE-side collectives without NCCL (--layernorm-sp-moe-comm) -------------
class SpMoeComm:
    """Reserved at model init; the expert op reads gathered rows once they land (``ready``), and shapes past
    ``fits`` (shape-only: ranks agree) use NCCL."""

    def __init__(self, width: int):
        from torch._C._distributed_c10d import _SymmetricMemory

        from sglang.srt.runtime_context import get_schedule, max_prefill_buffer_tokens

        tp = get_parallel().tp_group
        self.world, self.rank, self.width = tp.world_size, tp.rank_in_group, width
        tokens = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
        self.rows = ceil_align(tokens, self.world) // self.world
        self.off = self.rows * width  # combine area [rows, 8, width] after it
        n = 9 * self.off
        name = tp.device_group.group_name
        with torch.inference_mode(False):
            self.buf = _SymmetricMemory.empty_strided_p2p(
                (n,), [1], torch.bfloat16, torch.device("cuda", torch.cuda.current_device()), name
            )
            self.hdl = _SymmetricMemory.rendezvous(self.buf)
        self.peers = [self.hdl.get_buffer(r, (n,), torch.bfloat16).data_ptr() + 2 * self.off for r in range(self.world)]
        self.stream = torch.cuda.Stream(priority=-1)
        self.ready, self.local, self.held = [], None, None

    def fits(self, shard_rows: int) -> bool:
        return shard_rows <= self.rows

    def gather(self, shard: torch.Tensor) -> torch.Tensor:
        """``sp_exit_gather`` of the latent shard, pulled by copy engine."""
        num_tokens = sp_num_tokens()
        shard, n, hdl = shard.contiguous(), shard.shape[0], self.hdl
        out = shard.new_empty((self.world * n, self.width))
        self.stream.wait_stream(torch.cuda.current_stream())
        self.held = [shard]  # the copy stream reads it; events stay alive until the expert op
        with torch.cuda.stream(self.stream):
            for step in range(self.world):
                r = (self.rank + step) % self.world
                out[r * n : (r + 1) * n].copy_(shard if step == 0 else hdl.get_buffer(r, shard.shape, shard.dtype))
                ev = torch.cuda.Event()
                ev.record()
                self.held.append(ev)
                self.ready += [ev.cuda_event, min(r * n, num_tokens), min((r + 1) * n, num_tokens)]
                if step == 0:
                    hdl.barrier(channel=0)  # every peer is done reading the last layer's shard
                    hdl.get_buffer(r, shard.shape, shard.dtype).copy_(shard)
                    hdl.barrier(channel=1)
        return out[:num_tokens]

    def arm(self, topk_scores: torch.Tensor, topk_ids: torch.Tensor) -> None:
        """This rank's routing for the combine; padding rows get id -1 (no routes)."""
        n = topk_ids.shape[0]
        ids = topk_ids.to(torch.int32, copy=True)
        ids[max(0, min(n, sp_num_tokens() - self.rank * n)) :] = -1
        self.local = (topk_scores.float(), ids)

    def native_kwargs(self) -> dict:
        n = 0 if self.local is None else self.local[1].shape[0]
        return {"ready": self.ready, "peers": self.peers if n else (), "opairs": 8 * n}

    def receive(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """After the expert op: [rows, 8, width] route rows of this rank's tokens, scores, ids."""
        self.hdl.barrier(channel=2)  # every rank's rows landed (the NCCL routing gather before the
        # next layer's expert op orders this rank's reads before any peer's next stores)
        scores, ids = self.local
        n = ids.shape[0]
        return self.buf[self.off : self.off + 8 * n * self.width].view(n, 8, self.width), scores, ids

    def done(self) -> bool:
        """End of a call: whether it combined (output is this rank's reduced shard)."""
        combined = self.local is not None
        self.ready, self.local = [], None
        return combined


# --- sequence-parallel o_proj (--layernorm-sp-seq-o-proj) ---------------------
def _cuda_ms(fn, reps: int = 3) -> float:
    """Median of 5 means, after a warm call."""
    fn()
    times = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / reps)
    return sorted(times)[2]


class SpSeqOProj:
    """W.T comes from the peers' symmetric shards: ``prefetch`` (MoE) forks the pull, ``join`` (attention) waits."""

    def __init__(self, o_projs: list, nccl, wt: torch.Tensor, hdl):
        tp = get_parallel().tp_group
        self.world, self.rank, self.k = tp.world_size, tp.rank_in_group, wt.shape[1]
        self.o_projs, self.nccl, self.wt, self.hdl = o_projs, nccl, wt, hdl
        self.peers = [hdl.get_buffer(r, (wt.numel(),), wt.dtype).view(wt.shape) for r in range(self.world)]
        self.slot = wt.new_empty((self.world * self.k, wt.shape[2]))
        self.stream = torch.cuda.Stream()
        # Layer in ``slot`` once issued pulls land, layer to pull next, pull not joined yet.
        self.held, self.want, self.forked = -1, None, False
        self.floor = 1 << 62  # fewest padded tokens on this path, from the self-test
        self.note = "[mko] seq-o-proj: not tested"

    @classmethod
    def create(cls, o_projs: list) -> Optional[SpSeqOProj]:
        """Collective, before KV sizing; None on every rank if a rank cannot allocate or map the buffer."""
        from torch._C._distributed_c10d import _SymmetricMemory

        from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import all_tp_ranks

        tp = get_parallel().tp_group
        n, (h, k), dtype = len(o_projs), o_projs[0].weight.shape, o_projs[0].weight.dtype
        buf = seq = None
        for step in range(2):  # allocate, then rendezvous: agreed after each, so no rank skips the rendezvous
            try:
                with torch.inference_mode(False):  # forwards write ``slot``
                    if step == 0 and tp.pynccl_comm is not None:
                        device = torch.device("cuda", torch.cuda.current_device())
                        buf = _SymmetricMemory.empty_strided_p2p((n * k * h,), [1], dtype, device, tp.device_group.group_name)
                    elif step == 1:
                        seq = cls(o_projs, tp.pynccl_comm, buf.view(n, k, h), _SymmetricMemory.rendezvous(buf))
            except Exception:
                logger.exception("seq-o-proj")
            if not all_tp_ranks((seq if step else buf) is not None)[0]:
                if tp.rank_in_group == 0:
                    logger.info("[mko] seq-o-proj: no buffer -> off")
                return None
        return seq

    def load(self) -> None:
        """After the weights load, on every TP rank."""
        if self.slot is None:  # an earlier self-test turned the path off
            return
        for layer, o_proj in enumerate(self.o_projs):
            self.wt[layer].copy_(o_proj.weight.t())
        torch.cuda.synchronize()
        get_parallel().tp_group.barrier()
        self.join(0)
        self._self_test()

    def runs(self, num_tokens: int) -> bool:
        return ceil_align(num_tokens, self.world) >= self.floor

    def forward(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        """This rank's ``[M_pad / tp, h]`` rows of ``x @ W.T`` for its head shard ``x``."""
        self.join()
        if self.held != layer:  # the previous forward stopped early
            self.join(layer)
        self.want = (layer + 1) % len(self.o_projs)
        return self._mm(x)

    def prefetch(self, after: Optional[torch.cuda.Stream] = None) -> None:
        """Fork the pull of ``want`` after the GEMM that last read ``slot`` and after ``after``."""
        if self.want is None:
            return
        layer, self.want = self.want, None
        self.stream.wait_stream(torch.cuda.current_stream())
        if after is not None:
            self.stream.wait_stream(after)
        with torch.cuda.stream(self.stream):
            for step in range(self.world):
                r = (self.rank + step) % self.world
                self.slot[r * self.k : (r + 1) * self.k].copy_(self.peers[r][layer])
        self.held, self.forked = layer, True

    def join(self, layer: Optional[int] = None) -> None:
        if layer is not None:
            self.want = layer
        self.prefetch()
        if self.forked:
            torch.cuda.current_stream().wait_stream(self.stream)
            self.forked = False

    def _mm(self, x: torch.Tensor) -> torch.Tensor:
        rows = ceil_align(x.shape[0], self.world)
        if rows != x.shape[0]:
            x = torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))
        x, m = x.contiguous(), rows // self.world
        recv = torch.empty_like(x)
        with self.nccl.change_state(enable=True):  # flat: pynccl sends rows d*m.. to rank d
            self.nccl.all_to_all_single(recv.view(-1), x.view(-1))
        return torch.mm(recv.view(self.world, m, self.k).transpose(0, 1).reshape(m, -1), self.slot)

    def _self_test(self) -> None:
        """On the slowest rank's times, use this path from where it is 5% faster (10% at 4096, where eager launches
        flatter it; linear in between)."""
        from sglang.srt.runtime_context import get_schedule, max_prefill_buffer_tokens

        tp = get_parallel().tp_group
        top = ceil_align(max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens, self.world)
        sizes = sorted({min(4096, top), top})
        res = torch.zeros(4 * len(sizes) + 2, dtype=torch.float64)  # _measure per size, pull ms, failed
        for phase in range(2):  # allocate, then measure: no rank raises between two collectives
            try:
                if phase == 0:
                    gen = torch.Generator(device=self.slot.device).manual_seed(self.rank)
                    xs = [torch.randn((m, self.k), generator=gen, device=gen.device, dtype=self.slot.dtype) for m in sizes]
                    scratch = self.slot.new_empty((top, self.slot.shape[1]))
                    scratch.new_empty((2 * top, scratch.shape[1]))  # caches phase 1's temporaries: an OOM there hangs
                elif not res[-1]:
                    res[-2] = _cuda_ms(lambda: self.join(0))
                    for i, x in enumerate(xs):
                        res[4 * i : 4 * i + 4] = res.new_tensor(self._measure(x, scratch[: x.shape[0]]))
            except Exception:
                logger.exception("seq-o-proj")
                res[-1] = 1
            torch.distributed.all_reduce(res, op=torch.distributed.ReduceOp.MAX, group=tp.cpu_group)
        self.join()
        per, (pull, failed) = res[:-2].view(-1, 4).tolist(), res[-2:].tolist()
        gain = [(0.95 if i == len(per) - 1 else 0.9) * c - a - e for i, (c, a, e, _) in enumerate(per)]
        m0, m1, floor = sizes[0], sizes[-1], None
        if not failed and max(p[3] for p in per) <= 2**-6 and gain[-1] > 0:
            floor = m0 if gain[0] > 0 else ceil_align(int(m0 + (m1 - m0) * gain[0] / (gain[0] - gain[-1])) + 1, self.world)
            self.floor = floor
        else:
            self.slot = None  # off: no forward reads it; the symmetric shards stay mapped
        text = "; ".join(f"M={m} cur {c:.3f} new {a:.3f}+{e:.3f} ms err {r:.1e}" for m, (c, a, e, r) in zip(sizes, per))
        self.note = f"[mko] seq-o-proj: {text}; pull {pull:.3f} ms; failed {failed:.0f} -> " + (f"on M>={floor}" if floor else "off")
        if self.rank == 0:
            logger.info(self.note)

    def _measure(self, x: torch.Tensor, scratch: torch.Tensor) -> list:
        """Current ms, new ms, ms a pull adds beside 5 GEMMs (about an expert op), max row
        |new - current| / |current| (rounding alone: about 2**-8)."""
        o_proj = self.o_projs[0]
        old, new = row_parallel_gbar_matmul(o_proj, x, None), self._mm(x)
        err = (new - old).float().norm(dim=1) / old.float().norm(dim=1)

        def standin():
            for _ in range(5):
                torch.mm(x, self.wt[0], out=scratch)

        def overlapped():
            self.want = 0
            self.prefetch()
            standin()
            self.join()

        return [
            _cuda_ms(lambda: row_parallel_gbar_matmul(o_proj, x, None)),
            _cuda_ms(lambda: self._mm(x)),
            max(0.0, _cuda_ms(overlapped) - _cuda_ms(standin)),
            err.max().nan_to_num(float("inf")).item(),
        ]
