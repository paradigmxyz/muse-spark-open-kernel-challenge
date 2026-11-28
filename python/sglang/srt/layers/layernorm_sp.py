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
    get_flags().sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )
    _init_pull()
    _init_out_push()


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


SP_MIN_TOKENS = 512
def runs_sp(forward_mode, *, num_tokens: int) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND and num_tokens > SP_MIN_TOKENS)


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


SP_PULL = os.environ.get("SGLANG_SP_PULL", "1") == "1"
SP_PULL_XIN = os.environ.get("SGLANG_SP_PULL_XIN", "1") == "1"
SP_PULL_MIN_TOKENS = int(os.environ.get("SGLANG_SP_PULL_MIN_TOKENS", "8192"))
SP_PULL_MAX_TOKENS = int(os.environ.get("SGLANG_SP_PULL_MAX_TOKENS", "16384"))
SP_PULL_UNIT = 2048
SP_PULL_WIDTH = 8192
_pull: Optional[dict] = None
def _init_pull() -> None:
    global _pull
    _pull = None
    tp_group = get_parallel().tp_group
    n = tp_group.world_size
    if not (SP_PULL and get_flags().sp.enabled and n > 1 and torch.cuda.is_available()):
        return
    try:
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (_allocate_symmetric_memory,)
        device = getattr(tp_group, "device", None)
        if not isinstance(device, torch.device):
            device = torch.device("cuda", torch.cuda.current_device())
        cap = SP_PULL_MAX_TOKENS // n * SP_PULL_WIDTH * 2
        sizes = (cap, cap // 2)
        tensor, symm_mem = _allocate_symmetric_memory(sum(sizes), device=device, group=tp_group.cpu_group)
        _pull = {"keep": (tensor, symm_mem), "slabs": [symm_mem.get_buffer(i, [sum(sizes)], torch.uint8) for i in range(n)], "offset": (0, cap), "cap": sizes,
         "side": torch.cuda.Stream(device=device), "bar_in": torch.zeros(1, dtype=torch.float32, device=device), "bar_out": torch.zeros(n, dtype=torch.float32,
         device=device), "dirty": True,}
        logger.info("SP pull wire: %.0f MB of symmetric memory per rank", sum(sizes) / 1e6)
    except Exception as e:
        logger.warning("SP pull wire is off: %s: %s", type(e).__name__, e)
        _pull = None
_out_push: Optional[dict] = None
def _init_out_push() -> None:
    global _out_push
    _out_push = None
    tp_group = get_parallel().tp_group
    n = tp_group.world_size
    if not (get_flags().sp.enabled and n == 8 and torch.cuda.is_available()):
        return
    import torch.distributed as dist
    done = 0
    if _pull is not None:
        try:
            from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (_allocate_symmetric_memory,)
            from sglang.srt.layers.moe import muse_spark_hopper_moe as hopper_moe
            device = getattr(tp_group, "device", None)
            if not isinstance(device, torch.device):
                device = torch.device("cuda", torch.cuda.current_device())
            rows = SP_PULL_MAX_TOKENS // n
            land_bytes = rows * hopper_moe.TOPK * hopper_moe.H * 2
            total = land_bytes + 4096
            tensor, symm_mem = _allocate_symmetric_memory(total, device=device, group=tp_group.cpu_group)
            slabs = [symm_mem.get_buffer(i, [total], torch.uint8) for i in range(n)]
            slabs[tp_group.rank_in_group][land_bytes:].zero_()
            epoch = torch.zeros(1, dtype=torch.int32, device=device)
            torch.cuda.synchronize(device)
            handle = hopper_moe.make_out_push([s.data_ptr() for s in slabs], [s.data_ptr() + land_bytes for s in slabs], epoch.data_ptr(), tp_group.rank_in_group,)
            done = 1
        except Exception as e:
            logger.warning("MoE output push is off: %s: %s", type(e).__name__, e)
    flag = torch.tensor([done], dtype=torch.int32, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp_group.cpu_group)
    if flag.item():
        _out_push = {"keep": (tensor, symm_mem, slabs, epoch), "handle": handle, "rows": rows}
def sp_out_push_agree(state: dict) -> None:
    ok = False
    if _out_push is not None:
        import torch.distributed as dist
        from sglang.srt.layers.moe import muse_spark_hopper_moe as hopper_moe
        flag = torch.tensor([int(bool(hopper_moe.MD and state["s6"]))], dtype=torch.int32, device="cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
        ok = bool(flag[0].item())
    state["out_push"] = ok
def sp_out_push_ok(experts, num_rows: int) -> bool:
    from sglang.srt.layers.moe import muse_spark_hopper_moe as hopper_moe
    world = get_parallel().tp_group.world_size
    state = getattr(experts, "hopper_moe_state", None)
    return not (_out_push is None or state is None or not state.get("out_push") or num_rows % world or num_rows // world > _out_push["rows"] or num_rows <=
     hopper_moe.MAX_M or _is_push_range_batch(num_rows, world))
def sp_out_push_handle() -> dict:
    return _out_push["handle"]
def _pull_barrier() -> None:
    get_parallel().tp_group.all_gather_into_tensor(_pull["bar_out"], _pull["bar_in"])
class SPPull:
    def __init__(self, x: torch.Tensor, region: int):
        tp_group = get_parallel().tp_group
        self.x = x
        self.n = tp_group.world_size
        self.rank = tp_group.rank_in_group
        self.rows, self.width = x.shape
        nbytes = x.numel() * 2
        off = _pull["offset"][region]
        self.views = [s[off : off + nbytes].view(torch.bfloat16).view(self.rows, self.width) for s in _pull["slabs"]]
        self.unit = SP_PULL_UNIT
        self.events = []
        self.full = None
    def publish(self) -> None:
        self.views[self.rank].copy_(self.x)
    def start(self) -> None:
        main = torch.cuda.current_stream()
        side = _pull["side"]
        self.full = self.x.new_empty((self.rows * self.n, self.width))
        side.wait_stream(main)
        with torch.cuda.stream(side):
            for k in range(1, self.n):
                q = (self.rank + k) % self.n
                for j in range(0, self.rows, self.unit):
                    lo = q * self.rows + j
                    self.full[lo : lo + self.unit].copy_(self.views[q][j : j + self.unit])
                    arrived = torch.cuda.Event()
                    arrived.record(side)
                    self.events.append((lo, arrived))
    def units(self):
        main = torch.cuda.current_stream()
        base = self.rank * self.rows
        for j in range(0, self.rows, self.unit):
            yield base + j, base + j + self.unit, self.x[j : j + self.unit]
        for lo, arrived in self.events:
            main.wait_event(arrived)
            yield lo, lo + self.unit, self.full[lo : lo + self.unit]
def sp_pull(x: torch.Tensor, region: int) -> Optional[SPPull]:
    if (_pull is None or not _plain_collectives or x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[0] % SP_PULL_UNIT or _is_small_sp_batch(x.shape[0] *
     get_parallel().tp_group.world_size) or x.shape[0] * get_parallel().tp_group.world_size < SP_PULL_MIN_TOKENS or x.numel() * 2 > _pull["cap"][region]):
        return None
    return SPPull(x.contiguous(), region)
def _pull_g_matmul(linear, plan: SPPull) -> torch.Tensor:
    if _pull["dirty"]:
        _pull_barrier()
    plan.publish()
    _pull_barrier()
    _pull["dirty"] = True
    plan.start()
    out = plan.x.new_empty((plan.rows * plan.n, linear.weight.shape[0]))
    weight_t = linear.weight.t()
    for lo, hi, rows in plan.units():
        torch.mm(rows, weight_t, out=out[lo:hi])
    return out
class SPExpertWire:
    def __init__(self, x: torch.Tensor):
        tp_group = get_parallel().tp_group
        self.x = x
        self.n = tp_group.world_size
        self.rank = tp_group.rank_in_group
        self.rows, self.width = x.shape
        self.peers = [(self.rank + k) % self.n for k in range(1, self.n)]
        nbytes = x.numel() * 2
        shape = (self.rows, self.width)
        off = _pull["offset"][1]
        self.shards = [s[off : off + nbytes].view(torch.bfloat16).view(shape) for s in _pull["slabs"]]
        self.full = None
    def start(self) -> None:
        main = torch.cuda.current_stream()
        side = _pull["side"]
        rows = self.rows
        self.shards[self.rank].copy_(self.x)
        _pull_barrier()
        self.full = self.x.new_empty((self.n * rows, self.width))
        side.wait_stream(main)
        with torch.cuda.stream(side):
            for q in self.peers:
                self.full[q * rows : (q + 1) * rows].copy_(self.shards[q])
            self.full[self.rank * rows : (self.rank + 1) * rows].copy_(self.x)
    def input(self) -> torch.Tensor:
        torch.cuda.current_stream().wait_stream(_pull["side"])
        return self.full
def sp_expert_wire_fits(x: torch.Tensor) -> bool:
    return SP_PULL_XIN and sp_pull(x, 1) is not None
def sp_expert_wire(x: torch.Tensor) -> Optional[SPExpertWire]:
    if not sp_expert_wire_fits(x):
        return None
    wire = SPExpertWire(x.contiguous())
    wire.start()
    return wire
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


SP_PUSH_MAX_TOKENS = int(os.environ.get("SGLANG_SP_PUSH_MAX_TOKENS", "8192"))
_push_comm = None
def prepare_sp_push_collectives(*, hidden_size: int, side_width: int) -> None:
    global _push_comm
    from sglang.kernels.ops.communication.sp_row_gather import shard_bytes
    from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (CustomAllReduceV2,)
    if _push_comm is not None:
        return
    tp_comm = get_parallel().tp_group.ca_comm
    if (SP_PUSH_MAX_TOKENS <= SP_MIN_TOKENS or not isinstance(tp_comm, CustomAllReduceV2) or tp_comm.disabled or not tp_comm.has_multicast):
        logger.warning("SP push collectives are off (max tokens %d, communicator %s, " "disabled %s, multicast %s): small batches stay on NCCL",
         SP_PUSH_MAX_TOKENS, type(tp_comm).__name__, getattr(tp_comm, "disabled", None), getattr(tp_comm, "has_multicast", None),)
        return
    shard_rows = ceil_align(SP_PUSH_MAX_TOKENS, tp_comm.world_size) // (tp_comm.world_size)
    comm = CustomAllReduceV2(tp_comm.group, tp_comm.device, max_pull_size=0, max_pull_blocks=0, max_push_size=shard_bytes(shard_rows, hidden_size, side_width),)
    if comm.disabled or not comm.has_multicast:
        logger.warning("SP push collectives are off: no multicast push workspace")
        return
    register_comm_cleanup(comm)
    _push_comm = comm
    logger.info("SP push collectives: batches of %d to %d tokens, %.0f MB of symmetric " "memory per rank", SP_MIN_TOKENS + 1, SP_PUSH_MAX_TOKENS, 2 * comm.world_size
     * comm.max_push_size / 1e6,)
def _is_push_range_batch(padded_tokens: int, world_size: int) -> bool:
    return padded_tokens <= ceil_align(SP_PUSH_MAX_TOKENS, world_size)
def _is_small_sp_batch(padded_tokens: int) -> bool:
    return _push_comm is not None and (padded_tokens <= ceil_align(SP_PUSH_MAX_TOKENS, _push_comm.world_size))
def sp_exit_gather(hidden_states: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens`` (dropping the entry-scatter padding)."""
    from sglang.kernels.ops.communication.sp_row_gather import (row_gather, row_gather_supported,)
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states[:num_tokens]
    hidden_states = hidden_states.contiguous()
    if _is_small_sp_batch(hidden_states.shape[0] * tp_size) and row_gather_supported(_push_comm, hidden_states):
        return row_gather(_push_comm, hidden_states)[:num_tokens]
    output = hidden_states.new_empty(
        (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
    )
    tp_group.all_gather_into_tensor(output, hidden_states)
    if _pull is not None:
        _pull["dirty"] = False
    return output[:num_tokens]


def sp_reduce_scatter(full: torch.Tensor) -> torch.Tensor:
    from sglang.kernels.ops.communication.sp_row_exchange import (row_exchange_supported, row_reduce_scatter,)
    tp_group = get_parallel().tp_group
    full = full.contiguous()
    if (_is_small_sp_batch(full.shape[0]) and tp_group.world_size == _push_comm.world_size and row_exchange_supported(_push_comm, full)):
        return row_reduce_scatter(_push_comm, full)
    output = full.new_empty((full.shape[0] // tp_group.world_size, *full.shape[1:]))
    tp_group.reduce_scatter_tensor(output, full)
    return output
def sp_exit_gather_routed(hidden_states: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor, num_tokens: int,) -> tuple[torch.Tensor, torch.Tensor,
 torch.Tensor]:
    from sglang.kernels.ops.communication.sp_row_gather import (row_gather, row_gather_supported,)
    hidden_states = hidden_states.contiguous()
    topk_scores = topk_scores.contiguous()
    topk_ids = topk_ids.contiguous()
    tp_size = get_parallel().tp_group.world_size
    if _is_small_sp_batch(hidden_states.shape[0] * tp_size) and row_gather_supported(_push_comm, hidden_states, topk_scores, topk_ids):
        rows, scores, ids = row_gather(_push_comm, hidden_states, topk_scores, topk_ids)
        return rows[:num_tokens], scores[:num_tokens], ids[:num_tokens]
    return (sp_exit_gather(hidden_states, num_tokens=num_tokens), sp_exit_gather(topk_scores, num_tokens=num_tokens), sp_exit_gather(topk_ids, num_tokens=num_tokens),)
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
    if input_ids is None:
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]
    if not runs_sp(forward_mode, num_tokens=num_tokens):
        return hidden_states, hidden_states_before_norm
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

_plain_collectives = False
def use_plain_sp_collectives() -> None:
    global _plain_collectives
    _plain_collectives = True

def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    """
    if _plain_collectives:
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
    if (bias is None and input_parallel.dim() == 2 and input_parallel.shape[0] * get_parallel().tp_group.world_size == num_tokens and linear.weight.dtype ==
     torch.bfloat16 and type(linear.quant_method).__name__ == "UnquantizedLinearMethod"):
        plan = sp_pull(input_parallel, 0)
        if plan is not None:
            return _pull_g_matmul(linear, plan)
    gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens)
    return linear.quant_method.apply(linear, gathered, bias)


def build_row_parallel_full_weight(linear) -> None:
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    tp_group = linear.tp_group
    weight = linear.weight.data
    if (not _plain_collectives or tp_group.pynccl_comm is None or linear.bias is not None or weight.dtype != torch.bfloat16 or not isinstance(linear.quant_method,
     UnquantizedLinearMethod)):
        return
    tp_size = tp_group.world_size
    out_size, in_per_rank = weight.shape
    gathered = torch.empty((tp_size * out_size, in_per_rank), dtype=torch.bfloat16, device=weight.device)
    with tp_group.pynccl_comm.change_state(enable=True):
        tp_group.pynccl_comm.all_gather(output_tensor=gathered, input_tensor=weight.contiguous())
    by_rank = gathered.view(tp_size, out_size, in_per_rank).transpose(0, 1)
    linear.sp_full_weight = by_rank.reshape(out_size, tp_size * in_per_rank).contiguous()
    lo = tp_group.rank_in_group * in_per_rank
    linear.weight.data = linear.sp_full_weight[:, lo : lo + in_per_rank]
def _row_parallel_narrow_matmul(linear, x: torch.Tensor, tp_size: int) -> torch.Tensor:
    from sglang.kernels.ops.communication.sp_row_exchange import (row_exchange_supported, row_swap,)
    tp_group = linear.tp_group
    if (_is_small_sp_batch(x.shape[0]) and tp_size == _push_comm.world_size and row_exchange_supported(_push_comm, x)):
        return torch.nn.functional.linear(row_swap(_push_comm, x), linear.sp_full_weight)
    rows = x.shape[0] // tp_size
    received = torch.empty_like(x)
    with tp_group.pynccl_comm.change_state(enable=True):
        tp_group.all_to_all_single(output=received.view(-1), input=x.view(-1))
    local = torch.cat(received.view(tp_size, rows, x.shape[1]).unbind(0), dim=1)
    return torch.nn.functional.linear(local, linear.sp_full_weight)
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
    if linear.sp_full_weight is not None and x.dim() == 2:
        return _row_parallel_narrow_matmul(linear, x, tp_size=tp_size)
    return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias))
