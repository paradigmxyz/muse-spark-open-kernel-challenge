"""Hopper (SM90) MoE kernels for Muse Spark NVFP4 experts on the Marlin runner.

Two JIT kernels read the stock Marlin weight bank in place (no copy, no requant):

- the fused small-batch MoE (routing, w13, SiLU, w2, post-expert norm and the
  weighted top-k sum in one persistent launch) for decode and target-verify
  batches of 1-32 tokens;
- the wgmma large-M MoE for extend batches of 256 tokens up to the chunked
  prefill size, and for target-verify batches of 64 tokens or more.

Each kernel has one workspace per device, shared by every layer (so MoE calls
must be stream-ordered) and allocated at bind time, before KV-cache sizing: the
fused one is 6.3 MB, the large-M one holds LARGE_M_WORKSPACE_TOKENS tokens
(about 205 KB each). Online weight updates are refused while they are bound:
the states copy the global scales and the post-expert norm gain.

Everything else runs the stock path, and so does a whole component when a gate,
the JIT build or the startup self-check fails on any TP rank. The
fused kernel runs a persistent grid that is fast only when all of its CTAs are
resident at once (hence the SM-count gate in its supported()) and sums the
post-expert norm's squares with float atomics, so its last bits can vary run to
run. Neither kernel reproduces stock Marlin's FP32 summation order: both match
it to a relative L2 error near 1e-3.
"""

import logging
from typing import List, Optional

import torch
from torch import nn

from sglang.kernels.ops.moe import muse_spark_marlin_moe_large_m as large_m
from sglang.kernels.ops.moe import muse_spark_marlin_moe_small_batch as small_batch
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_forward,
    get_model,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils.common import is_cuda

logger = logging.getLogger(__name__)

FUSED_MAX_TOKENS = small_batch.MAX_TOKENS  # the fused kernel's hard limit
# Token-count crossovers, measured per MoE layer against stock Marlin on H200
# (TP8 / EP8, random routing); re-measure when either kernel changes.
# Large-M verify starts at 64 tokens, the measured crossover on H200 against stock
# Marlin with either scale decode (1.17x / 1.21x fast, 1.00x / 1.03x general at
# 64 / 96 tokens; 1.29x to 1.62x with hot routing).
# Extend keeps 256, the smallest extend it was validated at.
LARGE_M_EXTEND_MIN_TOKENS = 256
LARGE_M_VERIFY_MIN_TOKENS = 64
# Tokens the large-M workspace holds (about 205 KB each, 139 KB slim), a memory / speed
# trade-off: longer extends run in equal slices. 16K holds a whole 16K prefill chunk:
# on H200 two 8K-token calls take 1.09x one 16K call, for ~1.1 GB/GPU of KV pool.
LARGE_M_WORKSPACE_TOKENS = 16384
# Large-M 6.6e-4 measured; a wrong bank layout reads ~1.
_SELF_CHECK_MAX_REL_L2 = 2e-3
_SELF_CHECK_SEED = 1234
_WEIGHT_UPDATE_REFUSAL = (
    "Online weight updates are not supported while the Muse Spark SM90 MoE "
    "kernels are bound (they copy the global scales and norm gain): restart with "
    "SGLANG_OPT_MUSE_SPARK_FUSED_MOE=0 and SGLANG_OPT_MUSE_SPARK_LARGE_M_MOE=0."
)


def select_kernel(
    forward_mode: Optional[ForwardMode],
    num_tokens: int,
    *,
    fused: bool,
    large: bool,
    capacity: int,
) -> Optional[str]:
    """The kernel for this batch: "fused", "extend", "verify", or None (stock)."""
    if forward_mode is None or num_tokens == 0:
        return None
    verify = forward_mode.is_target_verify()
    if fused and num_tokens <= FUSED_MAX_TOKENS:
        if verify or forward_mode.is_decode():
            return "fused"
    if not large or num_tokens > capacity:
        return None
    if forward_mode.is_extend_without_speculative():
        return "extend" if num_tokens >= LARGE_M_EXTEND_MIN_TOKENS else None
    if verify:
        return "verify" if num_tokens >= LARGE_M_VERIFY_MIN_TOKENS else None
    return None


class HopperMoE:
    """One layer's SM90 kernel states. __call__ returns None to keep stock Marlin."""

    def __init__(self, *, post_expert_norm, fused, large, capacity: int):
        self.post_expert_norm = post_expert_norm
        self.fused = fused
        self.large = large
        self.capacity = capacity

    def __call__(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        forward_mode: Optional[ForwardMode],
        post_expert_norm: Optional[nn.Module],
        pre_expert_norm: Optional[nn.Module],
    ) -> Optional[torch.Tensor]:
        kernel = select_kernel(
            forward_mode,
            hidden_states.shape[0],
            fused=self.fused is not None,
            large=self.large is not None,
            capacity=self.capacity,
        )
        if kernel is None or post_expert_norm is not self.post_expert_norm:
            return None
        if get_forward().multi_stream:  # calls sharing a workspace must not overlap
            return None
        if hidden_states.dtype != torch.bfloat16 or hidden_states.dim() != 2:
            return None
        if pre_expert_norm is not None:
            hidden_states = pre_expert_norm(hidden_states)
        args = (
            hidden_states.contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            topk_scores.to(torch.float32).contiguous(),
        )
        if args[0].data_ptr() % 16:  # both kernels load 16-byte rows
            return None
        if kernel == "fused":
            return small_batch.forward(self.fused, *args)
        bank, workspace = self.large
        x, topk_ids, topk_weights = args
        return large_m.forward(x, topk_weights, topk_ids, bank, workspace)


def _common_refusal(experts_list: List[nn.Module]) -> Optional[str]:
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    if not is_cuda() or torch.cuda.get_device_capability() != (9, 0):
        return "requires an SM90 CUDA GPU"
    if is_dp_attention_enabled():
        return "DP attention"
    exec_config = get_exec()
    if exec_config.deterministic.enable_deterministic_inference:
        return "deterministic inference"
    # Calls share one workspace and must be stream-ordered; weights must be loaded.
    for active, reason in (
        (exec_config.overlap.enable_two_batch_overlap, "two-batch overlap"),
        (exec_config.overlap.enable_single_batch_overlap, "single-batch overlap"),
        (get_disagg().enable_pdmux, "PD multiplexing"),
        (get_model().is_startup_weight_load_overlap, "startup weight-load overlap"),
    ):
        if active:
            return reason
    if exec_config.moe.enable_eplb:
        return "EPLB moves experts at runtime"
    if not experts_list:
        return "requires NVFP4 experts"
    for experts in experts_list:
        config = experts.moe_runner_config
        if not experts.use_marlin:
            return "requires the Marlin MoE runner"
        if experts.params_dtype != torch.bfloat16:
            return "requires BF16 activations"
        if not config.is_gated or config.activation != "silu":
            return "requires gated SiLU experts"
        if config.routed_scaling_factor != 1.0:
            return "the routing scale must be folded into the top-k weights"
        norm = experts.post_expert_norm
        if not isinstance(norm, MuseSpark1xRMSNormWithInputScale) or norm.eps != 1e-8:
            return "requires the weight-first post-expert norm with eps 1e-8"
        if not _local_experts_contiguous(experts):
            return "the local experts are not one contiguous range"
    return None


def _shape(experts: nn.Module) -> tuple:
    return (
        experts.num_local_experts,
        experts.hidden_size,
        experts.intermediate_size_per_partition,
        experts.top_k,
    )


def _local_experts_contiguous(experts: nn.Module) -> bool:
    count, start = experts.num_local_experts, experts.local_expert_offset
    # The experts keep their global -> local map only as this buffer (no accessor).
    mapping = experts._expert_map
    if mapping is None:
        return count == experts.global_num_experts and start == 0
    expected = torch.full((experts.global_num_experts,), -1, dtype=torch.int32)
    expected[start : start + count] = torch.arange(count, dtype=torch.int32)
    return torch.equal(mapping.cpu(), expected)


def _bank(experts: nn.Module) -> tuple:
    """Stock Marlin's bank as both kernels read it, plus the post-expert norm gain."""
    experts.set_post_expert_norm(experts.post_expert_norm)
    return (
        experts.w13_weight,
        experts.w13_weight_scale,
        experts.w13_weight_scale_2,
        experts.w2_weight,
        experts.w2_weight_scale,
        experts.w2_weight_scale_2,
        experts._post_expert_norm_weight,
        experts.local_expert_offset,
    )


def _fast_scales(experts: nn.Module) -> bool:
    return large_m.fast_scales(experts.w13_weight_scale, experts.w2_weight_scale)


def _prepare_fused(experts_list: List[nn.Module]) -> list:
    _, hidden, intermediate, top_k = _shape(experts_list[0])
    device = experts_list[0].w13_weight.device
    workspace = small_batch.allocate_workspace(device, hidden, intermediate, top_k)
    states = []
    for experts in experts_list:
        num_local_experts, hidden, intermediate, top_k = _shape(experts)
        state = small_batch.prepare(
            workspace,
            *_bank(experts),
            num_local_experts=num_local_experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            top_k=top_k,
            fast_scales=_fast_scales(experts),
        )
        if state is None:
            raise RuntimeError("the persistent grid cannot be fully resident")
        states.append(state)
    return states


def _prepare_large_m(experts_list: List[nn.Module], capacity: int) -> list:
    num_local_experts, hidden, _, top_k = _shape(experts_list[0])
    workspace = large_m.Workspace(
        min(capacity, LARGE_M_WORKSPACE_TOKENS),
        experts_list[0].w13_weight.device,
        num_experts=num_local_experts,
        hidden=hidden,
        top_k=top_k,
        slim=envs.SGLANG_OPT_MUSE_SPARK_SLIM_MOE.get(),
    )
    return [
        (large_m.prepare(workspace, *_bank(e), fast=_fast_scales(e)), workspace)
        for e in experts_list
    ]


def _self_check(experts: nn.Module, handle: HopperMoE, forward_mode, tokens) -> bool:
    """A fixed-seed batch through the new kernel and through stock Marlin."""
    device = experts.w13_weight.device
    generator = torch.Generator(device=device)
    generator.manual_seed(_SELF_CHECK_SEED)
    shape = (tokens, experts.hidden_size)
    x = torch.randn(shape, generator=generator, device=device, dtype=torch.bfloat16)
    num_experts = experts.global_num_experts
    logits = torch.rand((tokens, num_experts), generator=generator, device=device)
    start = experts.local_expert_offset
    logits[:, start : start + experts.num_local_experts] += 0.5
    scores, ids = logits.topk(experts.top_k, dim=-1)
    scores = scores / scores.sum(dim=-1, keepdim=True)
    ids = ids.to(torch.int32)
    norm = experts.post_expert_norm
    out = handle(
        x,
        scores,
        ids,
        forward_mode=forward_mode,
        post_expert_norm=norm,
        pre_expert_norm=None,
    )
    if out is None:
        return False
    ref = experts(x, scores, ids, norm).float()
    error = (out.float() - ref).norm() / ref.norm().clamp_min(1e-30)
    return bool(torch.isfinite(out).all()) and error.item() <= _SELF_CHECK_MAX_REL_L2


def _large_m_capacity() -> Optional[int]:
    capacity = get_schedule().chunked_prefill_size
    if capacity is None or capacity < LARGE_M_EXTEND_MIN_TOKENS:
        return None
    return capacity


def _bind(name, *, group, why: Optional[str], prepare, check, total) -> Optional[list]:
    """Per-layer kernel states on every rank, or None on every rank."""
    if not all(group.all_gather_object(why is None)):
        logger.info("Muse Spark SM90 %s MoE off: %s", name, why or "refused on a peer")
        return None
    try:
        states = prepare()
        ok = check(states[0])
    except Exception as exc:
        logger.warning("Muse Spark SM90 %s MoE startup failed: %s", name, exc)
        states, ok = None, False
    if not all(group.all_gather_object(ok)):
        logger.warning("Muse Spark SM90 %s MoE off: startup check failed", name)
        return None
    logger.info(f"Muse Spark SM90 {name} MoE on for {len(states)} layers of {total}")
    return states


def _component_refusals(experts_list: List[nn.Module]):
    """(fused refusal, large-M refusal, large-M capacity); None means eligible.
    A component's own gate raising refuses only that component."""
    capacity = None
    try:
        common = _common_refusal(experts_list)
        if common is None:
            shape, device = _shape(experts_list[0]), experts_list[0].w13_weight.device
    except Exception as exc:
        common = f"startup gates raised {exc!r}"
    fused_why = large_why = common
    if common is None:
        try:
            if not small_batch.supported(*shape, device):
                fused_why = "shape or SM count"
        except Exception as exc:
            fused_why = f"startup gates raised {exc!r}"
        try:
            capacity = _large_m_capacity()
            if capacity is None or not large_m.supported(*shape, device):
                large_why = "shape or chunked prefill size"
        except Exception as exc:
            large_why = f"startup gates raised {exc!r}"
    if not envs.SGLANG_OPT_MUSE_SPARK_FUSED_MOE.get():
        fused_why = "disabled"
    if not envs.SGLANG_OPT_MUSE_SPARK_LARGE_M_MOE.get():
        large_why = "disabled"
    return fused_why, large_why, capacity or 0


def bind_hopper_moe(experts_list: List[nn.Module]) -> None:
    """Attach the SM90 kernels (`experts.hopper_moe`) to the NVFP4 experts, per
    component; other layers (BF16 experts) keep the stock path. A collective over
    the TP group (every rank has the same layers): every rank calls it once, after
    the Marlin repack and before KV-cache sizing and CUDA capture."""
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    if not experts_list:
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Muse Spark SM90 MoE must bind before CUDA capture")
    total = len(experts_list)
    experts_list = [e for e in experts_list if isinstance(e, MuseSpark1xFp4Experts)]
    group, first = get_parallel().tp_group, next(iter(experts_list), None)
    fused_why, large_why, capacity = _component_refusals(experts_list)

    def handle(fused=None, large=None):
        norm = first.post_expert_norm
        return HopperMoE(
            post_expert_norm=norm, fused=fused, large=large, capacity=capacity
        )

    fused = _bind(
        "fused",
        group=group,
        why=fused_why,
        prepare=lambda: _prepare_fused(experts_list),
        total=total,
        check=lambda state: _self_check(
            first, handle(fused=state), ForwardMode.DECODE, 8
        ),
    )
    large = _bind(
        "large-M",
        group=group,
        why=large_why,
        prepare=lambda: _prepare_large_m(experts_list, capacity),
        total=total,
        check=lambda state: _self_check(
            first, handle(large=state), ForwardMode.EXTEND, LARGE_M_EXTEND_MIN_TOKENS
        ),
    )
    if fused is None and large is None:
        return
    for i, experts in enumerate(experts_list):
        experts.hopper_moe = HopperMoE(
            post_expert_norm=experts.post_expert_norm,
            fused=fused[i] if fused is not None else None,
            large=large[i] if large is not None else None,
            capacity=capacity,
        )
        # Read by the online weight updaters, which then refuse on every rank.
        experts._derived_weight_cache_error = _WEIGHT_UPDATE_REFUSAL
