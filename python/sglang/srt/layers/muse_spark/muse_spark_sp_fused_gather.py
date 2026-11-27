"""Cost-gated all-gather + matmul for the attention input projection in SP.

Local-expert sequence parallelism gathers every rank's token shard before the
column-parallel attention input projection (QKV and output gate). Torch's
``symm_mem.fused_all_gather_matmul`` overlaps that gather with one GEMM per
arriving shard. Only this gather direction is fused: each output row comes
from the same row of the same GEMM operands as the unfused path. The output
projection keeps its unfused reduce-scatter, whose fused form reorders the
sum across ranks.

Scope: breakable prefill graphs only; eager prefill keeps the unfused route.
A bucket's verdict is a pure function of its token count and of construction
state every rank agreed on, recorded by the bucket's eager warmup and read
back by its capture, like the sequence-parallel verdict itself.
"""

import math
from dataclasses import astuple, dataclass

import torch

# Activations are bf16: support requires bf16 weights and the hidden states
# entering the projection share their dtype.
_ACTIVATION_BYTES = 2


@dataclass(frozen=True)
class Cost:
    """Overlap cost priors for the gather direction on NVLink.

    Apply the formula to each projection shape and world size. These
    estimates are not hardware limits or a speedup guarantee.
    """

    overlap_flops_s: float = 800e12
    transport_bytes_s: float = 340e9
    peer_launch_s: float = 23e-6
    margin: float = 1.25

    def valid(self):
        values = astuple(self)
        return all(math.isfinite(v) and v > 0 for v in values) and self.margin >= 1


DEFAULT_COST = Cost()


def profitable(rows, world, weight_shape, cost=DEFAULT_COST):
    """Whether the hideable time beats the pipelined launches of one call.

    Overlap hides at most the shorter of the GEMM over all ``rows`` and the
    transfer of the remote shards; the pipeline adds one launch per remote
    peer. ``weight_shape`` is this rank's ``(out_features, in_features)``.
    """
    if cost is None or not cost.valid():
        return False
    if rows <= 0 or world <= 1 or rows % world:
        return False
    out_features, in_features = weight_shape
    if min(out_features, in_features) <= 0:
        return False
    flops = 2 * rows * out_features * in_features
    remote = rows * in_features * _ACTIVATION_BYTES * (world - 1) / world
    hideable = min(flops / cost.overlap_flops_s, remote / cost.transport_bytes_s)
    return hideable > cost.margin * (world - 1) * cost.peer_launch_s


class FusedGatherPlan:
    """Per-bucket verdicts and one fixed symmetric workspace for a model.

    Capacity is the server's prefill-buffer ceiling, a resource bound and not
    a token threshold; larger forwards keep the unfused route. Torch reserves
    one input shard of symmetric memory per call, so the workspace covers the
    largest admitted shard. It is reserved and rendezvoused once, by the first
    admitted warmup, and retained while the model lives: a capture, a graph
    destruction or a recapture never reserves again. Outputs and the gathered
    input are ordinary tensors, allocated like any other captured op.
    """

    def __init__(
        self, group_name, world, capacity, shapes, supported, cost=DEFAULT_COST
    ):
        from sglang.srt.layers.muse_spark.muse_spark_sp_reference import BucketPlan

        self.group_name = group_name
        self.world = world
        self.capacity = capacity
        self.shapes = shapes
        self.supported = supported
        self.cost = cost
        self.buckets = BucketPlan()
        self.workspace = None
        rows = -(-capacity // world) if capacity > 0 and world > 0 else 0
        self.workspace_bytes = max(
            (rows * in_features * _ACTIVATION_BYTES for _, in_features in shapes),
            default=0,
        )

    def allows(self, rows):
        from sglang.srt.layers.muse_spark.muse_spark_sp_reference import (
            BREAKABLE,
            graph_mode,
        )

        if graph_mode() != BREAKABLE:
            return False
        verdict = (
            self.supported
            and 0 < rows <= self.capacity
            and all(
                profitable(rows, self.world, shape, self.cost) for shape in self.shapes
            )
        )
        # Only sequence-parallel participant hooks call this: decode, context
        # parallel and TP buckets never reach it.
        return self.buckets.resolve(rows, verdict)

    def prepare(self):
        from sglang.srt.layers.muse_spark.muse_spark_sp_reference import _capturing

        if self.workspace is not None:
            return
        if _capturing():
            raise RuntimeError(
                "fused gather workspace must be reserved by an eager warmup"
            )
        from torch.distributed._symmetric_memory import get_symm_mem_workspace

        # A failed reservation is fatal: a rank-local fallback would leave the
        # other ranks waiting in a different collective.
        self.workspace = get_symm_mem_workspace(self.group_name, self.workspace_bytes)


def _gather_kernel_available():
    try:
        import torch.distributed._symmetric_memory  # noqa: F401

        return bool(
            torch._C._dispatch_has_kernel_for_dispatch_key(
                "symm_mem::fused_all_gather_matmul", "CUDA"
            )
        )
    except (ImportError, RuntimeError, AttributeError):
        return False


def attach_fused_gather(model):
    """Agree support and geometry once at construction; tag only QKV."""
    from sglang.srt.layers.quantization.unquant import (
        UnquantizedLinearMethod,
        get_bf16_gemm_backend,
    )
    from sglang.srt.runtime_context import get_parallel, max_prefill_buffer_tokens

    group = get_parallel().tp_group
    linears = [layer.self_attn.qkv_proj for layer in model.layers]
    shapes = tuple(sorted({tuple(linear.weight.shape) for linear in linears}))
    capacity = max_prefill_buffer_tokens()
    backend = get_bf16_gemm_backend()
    supported = bool(
        model._sp_reference_supported
        and _gather_kernel_available()
        and capacity > 0
        and group.world_size > 1
        # The unfused projection must be the plain cuBLAS GEMM the fused op runs.
        and not (backend.is_cutedsl() or backend.is_gemv())
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and all(
            linear.bias is None
            and linear.weight.dtype == torch.bfloat16
            and linear.weight.device.type == "cuda"
            and isinstance(linear.quant_method, UnquantizedLinearMethod)
            for linear in linears
        )
    )
    signature = (capacity, shapes, DEFAULT_COST)
    local = (supported, signature)
    votes = group.all_gather_object(local) if group.world_size > 1 else [local]
    supported = len(votes) == group.world_size and all(
        ok and theirs == signature for ok, theirs in votes
    )
    plan = FusedGatherPlan(
        group.device_group.group_name, group.world_size, capacity, shapes, supported
    )
    model._sp_fused_gather_plan = plan
    for linear in linears:
        linear._sp_fused_gather_plan = plan


def admits_fused_gather(linear, rows):
    """Whether this column-parallel participant runs the fused gather now."""
    plan = getattr(linear, "_sp_fused_gather_plan", None)
    if plan is None or not plan.allows(rows):
        return False
    plan.prepare()
    return True
