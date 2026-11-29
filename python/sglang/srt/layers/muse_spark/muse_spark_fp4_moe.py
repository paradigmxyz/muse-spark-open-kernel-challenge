"""Packed NVFP4 routed experts for Muse Spark, on public SGLang + FlashInfer.

Muse applies an RMSNorm to each expert's output *before* the top-k weighted sum.
The fused TRT-LLM MoE kernel folds GEMM2 and that combine together, so the norm
has nowhere to go. We therefore ask the kernel for its un-combined output
(``do_finalize=False``) and run a CuTeDSL unpermute -> norm -> weighted-sum
implementation built on public CUDA Python and CUTLASS APIs.

Weight allocation and scale processing come from the public ModelOpt quant
method, with Muse's gated TRT-LLM alignment substituted through an instance
hook; the GEMMs come from public FlashInfer. The Torch finalize below remains
as the no-post-norm fallback and reference.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

from sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce import (
    FusedPostExpertNormWeightedSumTRTLLM,
)
from sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant import (
    fused_norm_fp4_quant,
    fused_norm_fp4_quant_static,
)
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
    MuseSparkNvFp4FusedMoEMethod,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.utils.common import get_device_capability, is_cuda

if TYPE_CHECKING:
    from sglang.srt.layers.communication.muse_spark_finalize_workspace import (
        FinalizePushWorkspace,
    )
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
        FlashinferDispatchOutput,
    )

logger = logging.getLogger(__name__)

# 1 / (fp8_e4m3_max * 6)
_NVFP4_PER_TOKEN_SCALE_INV = 1.0 / (448.0 * 6.0)

_MARLIN_SHAPE_ALIGNMENT = 64
_MARLIN_BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
# The limits below are in the occupancy loop's own measure: the batch's routes
# (num_tokens * top_k, every rank's share included) per local expert. Under EP that
# is ep_size times the routes a local expert receives on average.
# Up to this value of the measure, 16-row blocks beat the occupancy choice in a
# Hopper Marlin sweep with uniform and moderately skewed routing.
_MARLIN_MID_DENSITY_BLOCK_SIZE_M = 16
_MARLIN_MID_DENSITY_MAX_ROUTES_PER_EXPERT = 64
# (limit in the same measure, block) for batches the occupancy loop gives 64 rows:
# faster than 64 rows in a Hopper sweep with uniform, skewed and EP-imbalanced routing.
_MARLIN_PREFILL_DENSITY_BLOCKS = ((128, 32), (256, 48))


def _select_marlin_block_size_m(
    num_tokens: int,
    top_k: int,
    num_local_experts: int,
    *,
    cap_mid_density: bool,
) -> int:
    """Marlin MoE row block for this batch; ``cap_mid_density`` only lowers it."""
    for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * top_k / num_local_experts / block_size_m < 0.9:
            break
    if (
        cap_mid_density
        and block_size_m > _MARLIN_MID_DENSITY_BLOCK_SIZE_M
        and num_tokens * top_k
        <= _MARLIN_MID_DENSITY_MAX_ROUTES_PER_EXPERT * num_local_experts
    ):
        return _MARLIN_MID_DENSITY_BLOCK_SIZE_M
    if cap_mid_density and block_size_m == 64:
        for max_routes, block in _MARLIN_PREFILL_DENSITY_BLOCKS:
            if num_tokens * top_k <= max_routes * num_local_experts:
                return block
    return block_size_m


_grouped_logged: set = set()


def _log_grouped_once(level: int, msg: str, *args) -> None:
    """Log a grouped route GEMM message once per process (it repeats per layer)."""
    key = (level, msg % args)
    if key not in _grouped_logged:
        _grouped_logged.add(key)
        logger.log(level, msg, *args)


# Zeroed Marlin lock buffers, one per device, shared by every Marlin route GEMM.
# Each Marlin call leaves its locks at zero again (the last slice releases with
# reset), which the two GEMMs of a layer already rely on when they share one
# workspace; the layers run in stream order, so they can share it as well.
_marlin_workspaces: dict = {}


def _marlin_workspace(device: torch.device) -> torch.Tensor:
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    workspace = _marlin_workspaces.get(device)
    if workspace is None:
        workspace = marlin_make_workspace(device, max_blocks_per_sm=4)
        # A buffer allocated under graph capture belongs to the graph's pool.
        if not torch.cuda.is_current_stream_capturing():
            _marlin_workspaces[device] = workspace
    return workspace


@functools.cache
def _cuda_sm_major() -> int:
    """SM major version of the CUDA device, or 0 off CUDA."""
    capability = get_device_capability() if is_cuda() else None
    return capability[0] if capability is not None else 0


def _pre_expert_rms_norm(hidden_states: torch.Tensor, norm: nn.Module) -> torch.Tensor:
    """``norm(hidden_states)``; BF16 rows run on ``sgl_kernel.rmsnorm``.

    Same FP32 formula and single BF16 rounding as ``F.rms_norm``; only the order
    of the sum of squares differs.
    """
    # Lazy import to avoid circular import at module load.
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

    # No row bound: the fused kernel was faster at every row count of a Hopper sweep.
    # Exact type: the input-scale subclass does more than the plain norm.
    weight = norm._get_effective_weight() if type(norm) is MuseSpark1xRMSNorm else None
    if (
        weight is not None
        and is_cuda()
        and hidden_states.is_cuda
        and hidden_states.dim() == 2
        and hidden_states.shape[0] > 0
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and weight.dtype == torch.bfloat16
        and weight.shape == (hidden_states.shape[1],)
    ):
        from sgl_kernel import rmsnorm

        return rmsnorm(hidden_states, weight.contiguous(), norm.eps)
    return norm(hidden_states)


def _resolve_moe_runner_backend():
    backend = get_moe_runner_backend()
    if not backend.is_auto():
        return backend
    if is_cuda() and (8, 0) <= get_device_capability() < (10, 0):
        return MoeRunnerBackend.MARLIN
    return MoeRunnerBackend.FLASHINFER_TRTLLM


# From this many routes per expert (averaged over all experts) the dense GEMMs beat
# Marlin's on Hopper (crossover of a batch-size sweep); re-tune if either changes.
_MARLIN_DENSE_MIN_ROUTES_PER_EXPERT = 160
# H and I must be multiples of this for the dense path: the GEMM's BLOCK_N divides
# N = 2I and N = H, and 16 * DEQUANT_K_TILES divides K = H and K = I.
_DENSE_NVFP4_SHAPE_MULTIPLE = 256


def _use_dense_nvfp4_route_gemm(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    block_size_m: int,
    *,
    sm_major: int,
    hidden_size: int,
    intermediate_size: int,
    activation_dtype: torch.dtype = torch.bfloat16,
) -> bool:
    """Whether the route GEMMs run on ``marlin_nvfp4_dense`` instead of Marlin.

    Reads Python ints only, so the choice is fixed per CUDA graph.
    """
    return (
        sm_major == 9
        and activation_dtype == torch.bfloat16
        and block_size_m == 64
        and hidden_size % _DENSE_NVFP4_SHAPE_MULTIPLE == 0
        and intermediate_size % _DENSE_NVFP4_SHAPE_MULTIPLE == 0
        and num_tokens * top_k >= _MARLIN_DENSE_MIN_ROUTES_PER_EXPERT * num_experts
    )


# The grouped kernel runs from the occupancy policy's 48-row block on
# (prefill-sized batches) up to the dense path's bound. In a Hopper sweep (EP8,
# top-8, 256 experts) it was ahead of Marlin at every size of that range with
# skewed routing, and with uniform random routing from the switch on (about 0.9
# of the stock kernel's time at 520 to 640 tokens); re-tune if either kernel
# changes.
_GROUPED_MIN_BLOCK_SIZE_M = 48


def _use_grouped_nvfp4_route_gemm(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    block_size_m: int,
    *,
    local_only: bool,
    kernel_ready: bool,
    activation_dtype: torch.dtype = torch.bfloat16,
) -> bool:
    """Whether Marlin's local-only route GEMMs run on ``marlin_nvfp4_grouped``.

    ``num_experts`` is the global expert count, as for the dense path. Batches
    at or above the dense path's bound keep Marlin when the dense kernels are
    not available. Reads Python values only, so the choice is fixed per CUDA
    graph.
    """
    return (
        kernel_ready
        and local_only
        and activation_dtype == torch.bfloat16
        and block_size_m >= _GROUPED_MIN_BLOCK_SIZE_M
        and num_tokens * top_k < _MARLIN_DENSE_MIN_ROUTES_PER_EXPERT * num_experts
    )


# Experts per prefetch expansion launch: a collective that becomes ready on the
# main stream waits for at most one expert's grid to drain (fastest of 1 to 32).
_PREFETCH_EXPERTS_PER_LAUNCH = 1


class DenseWeightPrefetch:
    """One NVFP4 layer's routed expert weights, expanded to BF16 before its GEMMs.

    One buffer per GPU for the process lifetime, sized before the KV pools (it
    comes out of KV capacity), shared by the model's Marlin NVFP4 layers. Layer
    L's MoE expands layer L + 1's weights on ``stream`` after its own route GEMMs,
    overlapping the collectives in between. Ordering is ``wait_stream`` only: the
    fork follows the buffers' previous readers, the reader joins before its first
    GEMM, and breakable graph capture joins forks still open at a segment end.
    """

    def __init__(
        self,
        *,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        device: torch.device,
        replica_slots: int = 0,
    ) -> None:
        from sglang.kernels.ops.moe.marlin_nvfp4_dense import all_expert_bounds

        self.stream = torch.cuda.Stream(device=device)
        self.expert_bounds = all_expert_bounds(num_experts, device)
        self.num_experts = num_experts
        self.replica_slots = replica_slots
        self.w13 = torch.empty(
            (num_experts + replica_slots, 2 * intermediate_size, hidden_size),
            dtype=torch.bfloat16,
            device=device,
        )
        self.w2 = torch.empty(
            (num_experts + replica_slots, hidden_size, intermediate_size),
            dtype=torch.bfloat16,
            device=device,
        )

    @property
    def nbytes(self) -> int:
        return self.w13.nbytes + self.w2.nbytes

    def drop_replica_slots(self) -> None:
        """Give the replica slots back (before the KV pool is sized)."""
        if self.replica_slots:
            n = self.num_experts
            try:  # a second copy exists briefly: keep the slots if it does not fit
                w13, w2 = torch.empty_like(self.w13[:n]), torch.empty_like(self.w2[:n])
            except torch.OutOfMemoryError:
                logger.warning("Replica slots kept (no room to release them).")
                return
            self.w13, self.w2 = w13, w2
            self.replica_slots = 0
            torch.cuda.empty_cache()


class _DirectDispatcher:
    """Stand-in for a FusedMoE token dispatcher.

    ``process_weights_after_loading`` hands the activation scales to
    ``layer.dispatcher`` so an all-to-all backend can quantize before dispatch.
    We invoke the kernel directly on a single node, so there is nothing to
    configure -- the scales are read straight off the layer in ``forward``.
    """

    local_expert_mapping = None

    def set_quant_config(self, quant_config: dict) -> None:
        self.quant_config = quant_config


class MuseSpark1xFp4Experts(nn.Module):
    """Routed experts held as packed NVFP4 and executed by the TRT-LLM kernel.

    Weight *preparation* is delegated to the public ModelOpt method with Muse's
    gated aligner; only the forward is hand-written, because of the
    post-expert norm.
    """

    # Defaults for a layer assembled without __init__ (the kernel tests set the
    # attributes they need one by one).
    local_expert_ids: Optional[tuple[int, ...]] = None
    dense_prefetch: Optional[DenseWeightPrefetch] = None
    _dense_weights_prefetched = False
    # Set after weight processing by enable_grouped_route_gemm.
    _grouped_route_gemm_ready = False
    _pull = None

    def __init__(
        self,
        *,
        num_experts: int,
        num_local_experts: int,
        local_expert_offset: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        quant_config: QuantizationConfig,
        params_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        # create_weights sizes the activation scales from ``num_experts``, so it
        # must be the LOCAL count; the kernel separately wants the global count.
        self.num_experts = num_local_experts
        self.global_num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size
        self.top_k = top_k
        self.params_dtype = params_dtype or torch.get_default_dtype()
        self.quant_config = quant_config
        self.moe_runner_backend = _resolve_moe_runner_backend()
        # SwiGLU, and no routed_scaling here -- Muse folds its route_scale into
        # the topk weights before they reach us.
        self.moe_runner_config = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            runner_backend=self.moe_runner_backend,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            top_k=top_k,
            num_fused_shared_experts=0,
            params_dtype=self.params_dtype,
            routing_method_type=1,
            activation="silu",
            is_gated=True,
            routed_scaling_factor=1.0,
            inplace=False,
        )
        self.dispatcher = _DirectDispatcher()

        capability = get_device_capability() if is_cuda() else None
        self.use_marlin = self.moe_runner_backend.is_marlin()
        self._sm_major = _cuda_sm_major()
        if not self.use_marlin and capability is not None and capability < (10, 0):
            raise ValueError(
                f"--moe-runner-backend {self.moe_runner_backend.value} needs a "
                f"Blackwell (SM100+) device for packed NVFP4 experts, but this "
                f"device reports SM{capability[0]}{capability[1]}. Launch with "
                "--moe-runner-backend marlin, or with auto, which selects marlin "
                "on SM80-SM90."
            )
        if self.use_marlin:
            assert hidden_size % _MARLIN_SHAPE_ALIGNMENT == 0, (
                f"NVFP4 Marlin MoE needs expert hidden_size divisible by "
                f"{_MARLIN_SHAPE_ALIGNMENT}, got {hidden_size}. Gated NVFP4 Marlin "
                "preparation asserts on the unpadded shape instead of padding."
            )
            assert intermediate_size % _MARLIN_SHAPE_ALIGNMENT == 0, (
                f"NVFP4 Marlin MoE needs moe_intermediate_size divisible by "
                f"{_MARLIN_SHAPE_ALIGNMENT}, got {intermediate_size}. Gated NVFP4 "
                "Marlin preparation asserts on the unpadded shape instead of "
                "padding."
            )

        # post_expert_norm is unknown until set_post_expert_norm; start with the
        # OSS default (standard, eps=1e-8) and rebuild when the real module arrives.
        self._post_expert_norm: Optional[nn.Module] = None
        self._post_expert_norm_eps = 1e-8
        self._post_expert_norm_weight_first = True
        self._fused_finalize_op = (
            None
            if self.use_marlin
            else FusedPostExpertNormWeightedSumTRTLLM(
                topk=top_k, hidden_dim=hidden_size, eps=1e-8, weight_first=False
            )
        )
        self.register_buffer("_post_expert_norm_weight", None, persistent=False)

        expert_map = None
        if num_local_experts != num_experts:
            start = local_expert_offset
            expert_map = torch.full((num_experts,), -1, dtype=torch.int32)
            expert_map[start : start + num_local_experts] = torch.arange(
                num_local_experts, dtype=torch.int32
            )
        self.register_buffer("_expert_map", expert_map, persistent=False)

        self.quant_method = MuseSparkNvFp4FusedMoEMethod(quant_config)
        if not self.use_marlin and not self.quant_method.enable_flashinfer_trtllm_moe:
            raise ValueError(
                "Packed NVFP4 experts need the FlashInfer TRT-LLM MoE backend, "
                "which prepares the shuffled FP4 weights this forward reads. "
                "Launch with --moe-runner-backend flashinfer_trtllm."
            )
        self.quant_method._moe_runner_backend = self.moe_runner_backend
        self.quant_method.create_weights(
            layer=self,
            num_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            params_dtype=self.params_dtype,
            extra_weight_attrs={},
        )
        if self.use_marlin:
            self.w13_blockscale_swizzled = None
            self.w2_blockscale_swizzled = None
        # Set by the model when the previous layer expands this one's weights.
        self.dense_prefetch: Optional[DenseWeightPrefetch] = None
        # Set by the previous layer's producer, cleared by this layer's reader,
        # within one forward.
        self._dense_weights_prefetched = False

    @torch.no_grad()
    def set_post_expert_norm(self, post_expert_norm: Optional[nn.Module]) -> None:
        """Cache the effective weight and norm form for the fused finalize.

        Which form applies is selected by ``use_ffn_learnable_scales`` in the
        model config (see ``models/muse_spark.py``): ``True`` selects
        ``MuseSpark1xRMSNormWithInputScale`` (weight-first,
        ``rms_norm(weight*x)``), ``False`` selects ``MuseSpark1xRMSNorm``
        (standard, ``rms_norm(x) * weight``). The released checkpoint sets
        ``True``, so deriving the form here is robustness rather than a
        behaviour change for it; a ``False`` export would previously have been
        mis-scaled by the hardcoded weight-first form.

        ``post_expert_norm`` is *not* registered as a submodule — it already
        belongs to the parent block, so registering it here would duplicate its
        weight in ``state_dict`` and create a reference cycle.
        """
        if post_expert_norm is None:
            # Bypass nn.Module.__setattr__ so None (and later the module) are
            # not treated as submodules.
            object.__setattr__(self, "_post_expert_norm", None)
            self._post_expert_norm_weight = None
            return
        # Lazy import to avoid circular import at module load.
        from sglang.srt.layers.muse_spark.muse_spark_layers import (
            MuseSpark1xRMSNormWithInputScale,
        )

        weight = post_expert_norm._get_effective_weight()
        if weight is None:
            weight = torch.ones(
                self.hidden_size,
                dtype=torch.bfloat16,
                device=self.gate_up_proj.device,
            )
        object.__setattr__(self, "_post_expert_norm", post_expert_norm)
        self._post_expert_norm_weight = weight.detach().to(torch.bfloat16)
        eps = float(getattr(post_expert_norm, "eps", 1e-8))
        weight_first = isinstance(post_expert_norm, MuseSpark1xRMSNormWithInputScale)
        self._post_expert_norm_eps = eps
        self._post_expert_norm_weight_first = weight_first
        # Rebuild the fused op with the correct eps/weight_first; the old
        # op (wrong form) is discarded so it cannot silently mis-scale.
        if self._fused_finalize_op is not None and (
            self._fused_finalize_op.eps != eps
            or self._fused_finalize_op.weight_first != weight_first
        ):
            self._fused_finalize_op = FusedPostExpertNormWeightedSumTRTLLM(
                topk=self.top_k,
                hidden_dim=self.hidden_size,
                eps=eps,
                weight_first=weight_first,
            )

    def build_dense_weight_prefetch(
        self, replica_slots: int = 0
    ) -> Optional[DenseWeightPrefetch]:
        """Prefetch buffers for layers of this shape, or None without the dense path."""
        hidden_size = self.hidden_size
        intermediate_size = self.intermediate_size_per_partition
        if not (
            self.use_marlin
            and self._sm_major == 9
            and self.params_dtype == torch.bfloat16
            and hidden_size % _DENSE_NVFP4_SHAPE_MULTIPLE == 0
            and intermediate_size % _DENSE_NVFP4_SHAPE_MULTIPLE == 0
        ):
            return None
        from sglang.kernels.ops.moe.marlin_nvfp4_dense import dense_moe_kernels_ready

        # Called after loading, before Marlin repacks (and renames) the weights.
        device = next(self.parameters()).device
        if not dense_moe_kernels_ready(
            device=device,
            top_k=self.top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ):
            return None
        return DenseWeightPrefetch(
            num_experts=self.num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            device=device,
            replica_slots=replica_slots,
        )

    def enable_grouped_route_gemm(self) -> bool:
        """Build the grouped route GEMM for this layer; False keeps Marlin.

        Called by the quant method right after the Marlin repack, before any
        CUDA graph capture, so the forward only reads the cached result. Never
        raises: an unexpected layout or a failed build keeps Marlin.
        """
        self._grouped_route_gemm_ready = False
        try:
            ready = self._grouped_route_gemm_supported()
        except Exception as exc:  # noqa: BLE001 - never fail a weight load
            _log_grouped_once(
                logging.WARNING,
                "Grouped NVFP4 route GEMM not used (%s: %s); keeping Marlin.",
                type(exc).__name__,
                exc,
            )
            return False
        self._grouped_route_gemm_ready = ready
        if ready:
            _log_grouped_once(
                logging.INFO,
                "Grouped NVFP4 route GEMM for local-only route GEMMs of %d to "
                "%d-row blocks: %d local experts, H=%d, I=%d, global scales %s.",
                _GROUPED_MIN_BLOCK_SIZE_M,
                _MARLIN_BLOCK_SIZE_M_CANDIDATES[-1],
                self.num_local_experts,
                self.hidden_size,
                self.intermediate_size_per_partition,
                self.w13_weight_scale_2.dtype,
            )
        return ready

    def _grouped_route_gemm_supported(self) -> bool:
        from sglang.srt.environ import envs

        if not (
            envs.SGLANG_ENABLE_MUSE_SPARK_GROUPED_ROUTE_GEMM.get()
            and self.use_marlin
            and self._sm_major == 9
            and self._expert_map is not None
            and self.params_dtype == torch.bfloat16
        ):
            return False
        from sglang.kernels.ops.moe.marlin_nvfp4_grouped import (
            grouped_moe_kernel_ready,
            grouped_shape_supported,
        )

        hidden_size = self.hidden_size
        intermediate_size = self.intermediate_size_per_partition
        tensors = [
            getattr(self, name, None)
            for name in (
                "w13_weight",
                "w13_weight_scale",
                "w13_weight_scale_2",
                "w2_weight",
                "w2_weight_scale",
                "w2_weight_scale_2",
            )
        ]
        if not all(isinstance(t, torch.Tensor) for t in tensors):
            return False
        if not (
            grouped_shape_supported(
                2 * intermediate_size, hidden_size, self.num_local_experts
            )
            and grouped_shape_supported(
                hidden_size, intermediate_size, self.num_local_experts
            )
            and tensors[2].dtype == torch.bfloat16
            and tensors[5].dtype == torch.bfloat16
        ):
            return False
        return grouped_moe_kernel_ready(tensors[0].device)

    def _uses_dense_route_gemm(
        self,
        num_tokens: int,
        top_k: int,
        activation_dtype: torch.dtype,
        device: torch.device,
        hidden_size: Optional[int] = None,
    ) -> bool:
        """Whether a forward of ``num_tokens`` runs the route GEMMs dense.

        Depends only on Python ints and shapes, so a prefetch decided before
        routing agrees with the forward that reads it. ``hidden_size`` is the
        layer's unless the forward passes its input width.
        """
        if hidden_size is None:
            hidden_size = self.hidden_size
        # The reader's single-token aligner branch never runs dense.
        if num_tokens == 1 and top_k <= 32 and self._expert_map is None:
            return False
        block_size_m = _select_marlin_block_size_m(
            num_tokens=num_tokens,
            top_k=top_k,
            num_local_experts=self.num_local_experts,
            cap_mid_density=_cuda_sm_major() == 9,
        )
        if not _use_dense_nvfp4_route_gemm(
            num_tokens=num_tokens,
            top_k=top_k,
            num_experts=self.global_num_experts,
            block_size_m=block_size_m,
            sm_major=_cuda_sm_major(),
            hidden_size=hidden_size,
            intermediate_size=self.intermediate_size_per_partition,
            activation_dtype=activation_dtype,
        ):
            return False
        from sglang.kernels.ops.moe.marlin_nvfp4_dense import dense_moe_kernels_ready

        return dense_moe_kernels_ready(
            device=device,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=self.intermediate_size_per_partition,
        )

    def prefetch_dense_weights(self, num_tokens: int) -> None:
        """Expand this layer's weights now if its forward of ``num_tokens`` runs dense.

        Called by the previous layer after its route GEMMs, which are the last
        readers of the shared buffers before this layer.
        """
        prefetch = self.dense_prefetch
        self._dense_weights_prefetched = prefetch is not None and (
            self._uses_dense_route_gemm(
                num_tokens, self.top_k, self.params_dtype, prefetch.w13.device
            )
        )
        if not self._dense_weights_prefetched:
            return
        from sglang.kernels.ops.moe.marlin_nvfp4_dense import (
            nvfp4_marlin_dense_dequant,
        )

        prefetch.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(prefetch.stream):
            n = prefetch.num_experts
            for weight, scales, out in (
                (self.w13_weight, self.w13_weight_scale, prefetch.w13[:n]),
                (self.w2_weight, self.w2_weight_scale, prefetch.w2[:n]),
            ):
                nvfp4_marlin_dense_dequant(
                    weight,
                    scales,
                    out,
                    prefetch.expert_bounds,
                    experts_per_launch=_PREFETCH_EXPERTS_PER_LAUNCH,
                )

    def pulls_replicas(self, num_tokens: int) -> bool:
        """Whether a forward of ``num_tokens`` plans per-forward replicas: dense
        prefetched forwards only (never decode or verify); Python state, the same
        on every rank and fixed per CUDA graph."""
        return (
            self._pull is not None
            and self._dense_weights_prefetched
            and self.dense_prefetch is not None
            and self.dense_prefetch.replica_slots > 0
            and self._uses_dense_route_gemm(
                num_tokens, self.top_k, self.params_dtype, self.dense_prefetch.w13.device
            )
        )

    def router_local_expert_map(self) -> Optional[torch.Tensor]:
        """EP map for the router to apply in-kernel; None keeps global IDs."""
        return self._expert_map if self.use_marlin else None

    def _pre_norm_weight(self, pre_expert_norm: nn.Module) -> Optional[torch.Tensor]:
        weight = pre_expert_norm._get_effective_weight()
        cached = getattr(self, "_pre_norm_weight_cache", (None, None))
        if cached[0] is not weight:
            cached = (
                weight,
                None if weight is None else weight.to(torch.bfloat16).contiguous(),
            )
            self._pre_norm_weight_cache = cached
        return cached[1]

    def forward_dispatched(
        self,
        dispatch_output: FlashinferDispatchOutput,
        post_expert_norm: Optional[nn.Module],
    ) -> FlashinferCombineInput:
        """Run expert-owned SP rows and build the BF16 A2A combine payload."""
        if self.use_marlin:
            raise ValueError(
                "Muse Spark sequence-parallel prefill dispatches the routed "
                "experts through the TRT-LLM FP4 MoE runner, which needs a "
                f"Blackwell (SM100+) device; this device reports SM{self._sm_major}x "
                "and resolved the Marlin W4A16 backend. Launch without "
                "sequence-parallel prefill on SM80-SM90."
            )
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmDeferredFinalizeOutput,
            FlashInferTrtllmFp4MoeQuantInfo,
            flashinfer_trtllm_deferred_finalize_context,
            fused_experts_none_to_flashinfer_trtllm_fp4,
        )
        from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
            FlashinferCombineInput,
        )

        quant_info = FlashInferTrtllmFp4MoeQuantInfo(
            w13_weight=self.gate_up_proj,
            w2_weight=self.down_proj,
            w13_weight_scale=self.gate_up_proj_weight_scale,
            w2_weight_scale=self.down_proj_weight_scale,
            g1_scale_c=self.g1_scale_c,
            g1_alphas=self.g1_alphas,
            g2_alphas=self.g2_alphas,
            w13_input_scale_quant=self.w13_input_scale_quant,
            global_num_experts=self.global_num_experts,
            local_expert_offset=self.local_expert_offset,
            local_num_experts=self.num_local_experts,
            intermediate_size_per_partition=self.intermediate_size_per_partition,
            routing_method_type=1,
            use_per_token_activation=self.quant_config.use_per_token_activation,
            gemm1_alpha=getattr(self, "gemm1_alpha", None),
            gemm1_beta=getattr(self, "gemm1_beta", None),
            gemm1_clamp_limit=getattr(self, "gemm1_clamp_limit", None),
        )
        with flashinfer_trtllm_deferred_finalize_context():
            runner_output = fused_experts_none_to_flashinfer_trtllm_fp4(
                dispatch_output,
                quant_info,
                self.moe_runner_config,
                use_routed_topk=True,
            )
        deferred_output = runner_output.hidden_states
        if not isinstance(deferred_output, FlashInferTrtllmDeferredFinalizeOutput):
            raise TypeError(
                "Muse Spark SP prefill requires deferred TRTLLM FP4 output, got "
                f"{type(deferred_output).__name__}."
            )
        combine_payload = self._finalize_deferred_output(
            deferred_output,
            num_tokens=dispatch_output.hidden_states.shape[0],
            post_expert_norm=post_expert_norm,
            out_dtype=torch.bfloat16,
        )
        return FlashinferCombineInput(combine_payload)

    def _finalize_deferred_output(
        self,
        deferred_output,
        *,
        num_tokens: int,
        post_expert_norm: Optional[nn.Module],
        out_dtype: torch.dtype,
        ar_workspace: FinalizePushWorkspace | None = None,
    ) -> torch.Tensor:
        use_fused = (
            self._post_expert_norm is not None
            and self._post_expert_norm is post_expert_norm
            and self._post_expert_norm_weight is not None
        )
        if not use_fused and post_expert_norm is not None:
            self.set_post_expert_norm(post_expert_norm)
            use_fused = self._post_expert_norm_weight is not None

        if not use_fused or post_expert_norm is None:
            output = finalize_with_post_expert_norm(
                gemm2_out=deferred_output.gemm2_out,
                expert_weights=deferred_output.expert_weights,
                expanded_idx_to_permuted_idx=(
                    deferred_output.expanded_idx_to_permuted_idx
                ),
                num_tokens=num_tokens,
                hidden_size=self.hidden_size,
                top_k=deferred_output.top_k,
                post_expert_norm=post_expert_norm,
                out_dtype=out_dtype,
            )

            if ar_workspace is not None:
                torch.distributed.all_reduce(output, group=ar_workspace.group)
            return output

        output = torch.empty(
            num_tokens,
            self.hidden_size,
            dtype=torch.bfloat16,
            device=deferred_output.gemm2_out.device,
        )
        self._fused_finalize_op(
            gemm2_output=deferred_output.gemm2_out,
            expert_weights=deferred_output.expert_weights,
            expanded_idx_to_permuted_idx=(deferred_output.expanded_idx_to_permuted_idx),
            rms_norm_weight=self._post_expert_norm_weight,
            output=output,
            ar_workspace=ar_workspace,
        )
        return output.to(out_dtype)

    def _marlin_expert_outputs(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        topk_ids_are_local: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project local routes; finalization skips undefined inactive slots.

        With ``topk_ids_are_local`` the router already applied ``_expert_map``.
        """
        from sgl_kernel.scalar_type import scalar_types

        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            _map_topk_ids_to_local_experts,
        )
        hidden_states = hidden_states.contiguous()
        num_tokens, size_k = hidden_states.shape
        topk = topk_ids.shape[1]
        size_n = self.intermediate_size_per_partition
        gemm1_n = 2 * size_n
        expert_map = self._expert_map

        # Decided once: the pull and the GEMMs must agree.
        dense_route = self._uses_dense_route_gemm(
            num_tokens, topk, hidden_states.dtype, hidden_states.device, size_k
        )
        pull = (
            self._pull
            if not topk_ids_are_local
            and dense_route
            and self._dense_weights_prefetched
            and self.pulls_replicas(num_tokens)
            else None
        )
        local_topk_ids = topk_ids.to(torch.int32)
        if pull is not None:
            local_topk_ids = pull.assign(
                local_topk_ids.contiguous(), self.w13_weight_scale_2, self.w2_weight_scale_2
            )
        elif expert_map is not None and not topk_ids_are_local:
            local_topk_ids = _map_topk_ids_to_local_experts(local_topk_ids, expert_map)
        local_topk_ids = local_topk_ids.contiguous()
        topk_weights = topk_scores.to(torch.float32).contiguous()

        block_size_m = _select_marlin_block_size_m(
            num_tokens=num_tokens,
            top_k=topk,
            num_local_experts=self.num_local_experts,
            # Tuned on Hopper only; other architectures keep the heuristic.
            cap_mid_density=_cuda_sm_major() == 9,
        )
        # Consume the previous layer's prefetch flag whatever path runs below.
        prefetched = self._dense_weights_prefetched
        self._dense_weights_prefetched = False

        # Router-local ids under EP are aligned over the local experts only: other
        # ranks' routes (-1) are dropped at alignment and the non-EP kernel runs.
        local_only = expert_map is not None and topk_ids_are_local
        is_ep = expert_map is not None
        dense = False
        if num_tokens == 1 and topk <= 32 and expert_map is None:
            from sglang.kernels.ops.moe.moe_align_single_token import (
                moe_align_single_token,
            )

            sorted_token_ids, expert_ids, num_tokens_post_padded = (
                moe_align_single_token(
                    local_topk_ids, block_size_m, return_inactive_prefix_count=True
                )
            )
            route_gemm = moe_wna16_marlin_gemm
        else:
            route_gemm = moe_wna16_marlin_gemm
            if dense_route:
                from sglang.kernels.ops.moe.marlin_nvfp4_dense import (
                    DENSE_BLOCK_SIZE_M,
                    nvfp4_marlin_dense_moe_gemm,
                )

                # The dense path's tiles take 128-row route blocks.
                route_gemm = nvfp4_marlin_dense_moe_gemm
                block_size_m = DENSE_BLOCK_SIZE_M
                dense = True
            if local_only and route_gemm is moe_wna16_marlin_gemm:
                # The dense path keeps the EP tables it was validated on.
                is_ep = False
                if _use_grouped_nvfp4_route_gemm(
                    num_tokens,
                    topk,
                    self.global_num_experts,
                    block_size_m,
                    local_only=local_only,
                    kernel_ready=self._grouped_route_gemm_ready,
                    activation_dtype=hidden_states.dtype,
                ):
                    from sglang.kernels.ops.moe.marlin_nvfp4_grouped import (
                        nvfp4_marlin_grouped_moe_gemm,
                    )

                    # Same aligner output and outputs as Marlin's local-only call.
                    route_gemm = nvfp4_marlin_grouped_moe_gemm
                sorted_token_ids, expert_ids, num_tokens_post_padded = (
                    moe_align_block_size(
                        local_topk_ids,
                        block_size_m,
                        self.num_local_experts,
                        ignore_invalid_expert=True,
                    )
                )
            elif dense:
                # Other ranks' routes are -1: align only the slots the dense GEMM
                # reads (local experts, then this forward's replica slots).
                slots = self.num_local_experts
                slots += self.dense_prefetch.replica_slots if pull is not None else 0
                _log_grouped_once(logging.INFO, "Dense route GEMMs aligned over %d slots.", slots)
                sorted_token_ids, expert_ids, num_tokens_post_padded = (
                    moe_align_block_size(
                        local_topk_ids, block_size_m, slots, ignore_invalid_expert=True
                    )
                )
            else:
                align_num_experts = (
                    self.global_num_experts
                    if expert_map is not None
                    else self.num_local_experts
                )
                sorted_token_ids, expert_ids, num_tokens_post_padded = (
                    moe_align_block_size(
                        local_topk_ids,
                        block_size_m,
                        align_num_experts,
                        return_inactive_prefix_count=expert_map is None,
                    )
                )

        # Both aligners emit ascending block IDs with inactive blocks first;
        # no expert remapping occurs after this ordering is established.
        workspace = _marlin_workspace(hidden_states.device)
        cache2 = torch.empty(
            (num_tokens * topk, size_n),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        cache13 = torch.empty(
            (num_tokens * topk * max(gemm1_n, size_k),),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        cache1 = cache13[: num_tokens * topk * gemm1_n].view(-1, gemm1_n)
        cache3 = cache13[: num_tokens * topk * size_k].view(-1, size_k)

        w13_kwargs, w2_kwargs = {}, {}
        w13_scale_2, w2_scale_2 = self.w13_weight_scale_2, self.w2_weight_scale_2
        if prefetched:
            prefetch = self.dense_prefetch
            torch.cuda.current_stream().wait_stream(prefetch.stream)
            if dense:
                n = prefetch.num_experts
                w13_kwargs = {"dequantized": prefetch.w13[:n]}
                w2_kwargs = {"dequantized": prefetch.w2[:n]}
            if dense and pull is not None:
                main = torch.cuda.current_stream()
                prefetch.stream.wait_stream(main)
                with torch.cuda.stream(prefetch.stream):
                    pull.pull(prefetch.w13[n:], prefetch.w2[n:])
                w13_kwargs = {
                    "dequantized": prefetch.w13,
                    "tail_experts": prefetch.replica_slots,
                    "before_tail": lambda: main.wait_stream(prefetch.stream),
                }
                w2_kwargs = {"dequantized": prefetch.w2}
                w13_scale_2, w2_scale_2 = pull.gs13_ext, pull.gs2_ext
        cache1 = route_gemm(
            hidden_states,
            cache1,
            self.w13_weight,
            None,
            self.w13_weight_scale,
            w13_scale_2,
            None,
            None,
            None,
            workspace,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            topk_weights,
            moe_block_size=block_size_m,
            top_k=topk,
            mul_topk_weights=False,
            is_ep=is_ep,
            b_q_type=scalar_types.float4_e2m1f,
            size_m=num_tokens,
            size_n=gemm1_n,
            size_k=size_k,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
            expert_ids_are_sorted=True,
            has_inactive_prefix_count=expert_map is None,
            **w13_kwargs,
        )
        silu_and_mul(
            cache1.view(-1, gemm1_n),
            cache2,
            expert_ids=local_topk_ids.view(-1),
            expert_step=1,
        )
        return route_gemm(
            cache2,
            cache3,
            self.w2_weight,
            None,
            self.w2_weight_scale,
            w2_scale_2,
            None,
            None,
            None,
            workspace,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            topk_weights,
            moe_block_size=block_size_m,
            top_k=1,
            mul_topk_weights=False,
            is_ep=is_ep,
            b_q_type=scalar_types.float4_e2m1f,
            size_m=num_tokens * topk,
            size_n=size_k,
            size_k=size_n,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
            expert_ids_are_sorted=True,
            has_inactive_prefix_count=expert_map is None,
            **w2_kwargs,
        ).view(num_tokens, topk, size_k), local_topk_ids

    def _forward_marlin(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
        pre_expert_norm: Optional[nn.Module] = None,
        *,
        topk_ids_are_local: bool = False,
    ) -> torch.Tensor:
        if post_expert_norm is None:
            raise ValueError(
                "The NVFP4 Marlin fallback requires moe_use_post_expert_norm=True. "
                "Marlin carries one NVFP4 global scale per expert, so "
                "w13_weight_scale_2 is collapsed to its gate column and every "
                "expert output picks up a constant gain 1/r with "
                "r = w3_weight_scale_2 / w1_weight_scale_2. The post-expert "
                "RMSNorm cancels that gain exactly; without it the expert "
                "outputs are mis-scaled per expert. Run this checkpoint on "
                "SM100+ with --moe-runner-backend flashinfer_trtllm instead."
            )
        if pre_expert_norm is not None:
            hidden_states = _pre_expert_rms_norm(hidden_states, pre_expert_norm)
        expert_outputs, local_topk_ids = self._marlin_expert_outputs(
            hidden_states,
            topk_scores,
            topk_ids,
            topk_ids_are_local=topk_ids_are_local,
        )
        if self._post_expert_norm is not post_expert_norm:
            self.set_post_expert_norm(post_expert_norm)
        if self._post_expert_norm_weight is not None:
            return fused_post_expert_norm_weighted_sum(
                expert_outputs,
                topk_scores,
                norm_weight=self._post_expert_norm_weight,
                eps=self._post_expert_norm_eps,
                weight_first=self._post_expert_norm_weight_first,
                slot_expert_ids=local_topk_ids,
            )
        return finalize_identity_with_post_expert_norm(
            expert_outputs=expert_outputs,
            topk_scores=topk_scores,
            post_expert_norm=post_expert_norm,
            out_dtype=hidden_states.dtype,
            slot_expert_ids=local_topk_ids,
        )

    def prepare_input(
        self,
        hidden_states: torch.Tensor,
        pre_expert_norm: Optional[nn.Module] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Normalize and FP4-quantize activations. Does not depend on routing."""
        seq_len, hidden_size = hidden_states.shape
        if pre_expert_norm is not None and self.quant_config.use_per_token_activation:
            hs_fp4, hs_scale_linear, per_token_scale, _ = fused_norm_fp4_quant(
                hidden_states,
                self._pre_norm_weight(pre_expert_norm),
                pre_expert_norm.eps,
                _NVFP4_PER_TOKEN_SCALE_INV,
            )
        elif self.quant_config.use_per_token_activation:
            # Calibration-free checkpoints ship activation scales of exactly 1.0,
            # so the scale has to be computed per token at runtime instead.
            from flashinfer import SfLayout, nvfp4_quantize

            global_scale_inv = torch.full(
                (1,),
                _NVFP4_PER_TOKEN_SCALE_INV,
                dtype=torch.float32,
                device=hidden_states.device,
            )
            hs_fp4_bytes, hs_sf_bytes, per_token_scale = nvfp4_quantize(
                hidden_states,
                global_scale_inv,
                sfLayout=SfLayout.layout_linear,
                per_token_activation=True,
                backend="cute-dsl",
            )
            seq_len, hidden_size = hidden_states.shape
            hs_fp4 = hs_fp4_bytes.reshape(seq_len, hidden_size // 2)
            hs_scale_linear = hs_sf_bytes.view(torch.float8_e4m3fn).reshape(
                seq_len, hidden_size // 16
            )
        elif pre_expert_norm is not None:
            per_token_scale = None
            hs_fp4, hs_scale_linear = fused_norm_fp4_quant_static(
                hidden_states,
                self._pre_norm_weight(pre_expert_norm),
                pre_expert_norm.eps,
                self.w13_input_scale_quant,
            )
        else:
            # Match the known-good public vLLM activation path. SGLang's
            # helper selects FlashInfer's experimental CuTeDSL quantizer on
            # SM100, while vLLM's scaled_fp4_quant uses the stable CUDA
            # implementation with a linear scale-factor layout.
            from flashinfer import fp4_quantize

            per_token_scale = None
            hs_fp4_bytes, hs_sf_bytes = fp4_quantize(
                hidden_states,
                self.w13_input_scale_quant,
                sf_vec_size=16,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=False,
                backend="cuda",
            )
            seq_len, hidden_size = hidden_states.shape
            hs_fp4 = hs_fp4_bytes.reshape(seq_len, hidden_size // 2)
            hs_scale_linear = hs_sf_bytes.view(torch.float8_e4m3fn).reshape(
                seq_len, hidden_size // 16
            )
        hs_scale = hs_scale_linear.view(torch.float8_e4m3fn).reshape(
            *hs_scale_linear.shape[:-1], -1
        )
        return hs_fp4, hs_scale, per_token_scale

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
        pre_expert_norm: Optional[nn.Module] = None,
        packed_topk_ids: Optional[torch.Tensor] = None,
        prepared_input: Optional[
            tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]
        ] = None,
        *,
        ar_workspace: FinalizePushWorkspace | None = None,
        topk_ids_are_local: bool = False,
    ) -> torch.Tensor:
        if self.use_marlin:
            return self._forward_marlin(
                hidden_states,
                topk_scores,
                topk_ids,
                post_expert_norm,
                pre_expert_norm=pre_expert_norm,
                topk_ids_are_local=topk_ids_are_local,
            )
        if topk_ids_are_local:
            raise ValueError("Only the Marlin path accepts router-local expert IDs.")

        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe

        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return hidden_states.new_zeros((0, self.hidden_size))
        if prepared_input is None:
            prepared_input = self.prepare_input(hidden_states, pre_expert_norm)
        hs_fp4, hs_scale, per_token_scale = prepared_input
        # Preserve Muse's packed fast path; the upstream FlashInfer API also
        # accepts materialized IDs and FP32 routing weights directly.
        routing = packed_topk_ids
        if routing is None:
            routing = (
                topk_ids.to(torch.int32).contiguous(),
                topk_scores.to(torch.float32).contiguous(),
            )

        gemm2_out, expert_weights, expanded_idx_to_permuted_idx = (
            trtllm_fp4_block_scale_routed_moe(
                topk_ids=routing,
                routing_bias=None,
                hidden_states=hs_fp4,
                hidden_states_scale=hs_scale,
                gemm1_weights=self.gate_up_proj,
                gemm1_weights_scale=self.gate_up_proj_weight_scale.view(
                    torch.float8_e4m3fn
                ),
                gemm1_bias=None,
                gemm1_alpha=getattr(self, "gemm1_alpha", None),
                gemm1_beta=getattr(self, "gemm1_beta", None),
                gemm1_clamp_limit=getattr(self, "gemm1_clamp_limit", None),
                gemm2_weights=self.down_proj,
                gemm2_weights_scale=self.down_proj_weight_scale.view(
                    torch.float8_e4m3fn
                ),
                gemm2_bias=None,
                output1_scale_scalar=self.g1_scale_c,
                output1_scale_gate_scalar=self.g1_alphas,
                output2_scale_scalar=self.g2_alphas,
                per_token_scale=per_token_scale,
                num_experts=self.global_num_experts,
                top_k=topk_ids.shape[1],
                n_group=0,
                topk_group=0,
                intermediate_size=self.intermediate_size_per_partition,
                local_expert_offset=self.local_expert_offset,
                local_num_experts=self.num_local_experts,
                # Muse folds its route_scale into the top-k weights, so the
                # kernel applies none of its own -- but it wants 1.0, not None.
                routed_scaling_factor=1.0,
                routing_method_type=1,  # unused on this path, must be 1
                do_finalize=False,  # we need the per-expert outputs
                activation_type=3,  # SwiGLU
            )[:3]
        )

        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmDeferredFinalizeOutput,
        )

        return self._finalize_deferred_output(
            FlashInferTrtllmDeferredFinalizeOutput(
                gemm2_out=gemm2_out,
                expert_weights=expert_weights,
                expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
                top_k=topk_ids.shape[1],
            ),
            num_tokens=num_tokens,
            post_expert_norm=post_expert_norm,
            out_dtype=hidden_states.dtype,
            ar_workspace=ar_workspace,
        )


def finalize_with_post_expert_norm(
    *,
    gemm2_out: torch.Tensor,
    expert_weights: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
    top_k: int,
    post_expert_norm: Optional[nn.Module],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Unpermute, apply the per-expert norm, then the top-k weighted sum.

    ``expanded_idx_to_permuted_idx`` maps each (token, slot) pair to its row in
    the permuted ``gemm2_out``; ``-1`` marks a padded or non-local slot, which
    must contribute nothing.
    """
    flat_map = expanded_idx_to_permuted_idx.reshape(-1)
    valid = flat_map >= 0

    gathered = gemm2_out.new_zeros((flat_map.numel(), hidden_size))
    if valid.any():
        gathered[valid] = gemm2_out[flat_map[valid]].to(gathered.dtype)

    # Norm is per expert output, i.e. before the weighted sum -- not after.
    if post_expert_norm is not None:
        gathered = post_expert_norm(gathered)

    gathered = gathered.view(num_tokens, top_k, hidden_size)
    weights = expert_weights.reshape(num_tokens, top_k).to(gathered.dtype)
    weights = weights * valid.view(num_tokens, top_k).to(gathered.dtype)
    return torch.einsum("tkh,tk->th", gathered, weights).to(out_dtype)


def finalize_identity_with_post_expert_norm(
    *,
    expert_outputs: torch.Tensor,
    topk_scores: torch.Tensor,
    post_expert_norm: nn.Module,
    out_dtype: torch.dtype,
    slot_expert_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply row-local expert normalization before combining live routes."""
    num_tokens, top_k = expert_outputs.shape[0], expert_outputs.shape[1]
    normed = post_expert_norm(expert_outputs)
    weights = topk_scores.reshape(num_tokens, top_k).to(normed.dtype)
    if slot_expert_ids is not None:
        return fused_post_expert_norm_weighted_sum(
            normed,
            weights,
            apply_norm=False,
            slot_expert_ids=slot_expert_ids,
            round_product=True,
        ).to(out_dtype)
    return (normed * weights.unsqueeze(-1)).sum(dim=1).to(out_dtype)


__all__ = [
    "MuseSpark1xFp4Experts",
    "finalize_with_post_expert_norm",
    "finalize_identity_with_post_expert_norm",
]
