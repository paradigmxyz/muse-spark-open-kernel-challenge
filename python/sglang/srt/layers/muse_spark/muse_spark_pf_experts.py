"""Muse Spark NVFP4 routed experts on Hopper through pf (``sglang.kernels.ops.moe.muse_spark_pf``).

pf implements the Marlin backend's expert block on SM90: the same inputs (activations before the pre-expert norm,
global top-k ids and weights) and the same output (route-weighted sum of post-normed expert outputs). The first
eligible layer of a process loads the JIT module, packs its experts and checks them against an fp32 reference
built from the checkpoint tensors; any failure leaves every layer of the process on Marlin.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.moe import muse_spark_pf as pf
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# The norms the kernels compile in: pre-expert RMSNorm(x) * w and post-expert RMSNorm(w * z).
_PRE_NORM_EPS = 1e-5
_POST_NORM_EPS = 1e-8
_GROUP_SIZE = 16
# Local experts, global experts, top-k, hidden, intermediate, NVFP4 group size.
_SIZES = (
    pf.NUM_LOCAL_EXPERTS,
    pf.NUM_GLOBAL_EXPERTS,
    pf.TOP_K,
    pf.HIDDEN,
    pf.INTERMEDIATE,
    _GROUP_SIZE,
)
# Checkpoint-format tensors of MuseSparkNvFp4FusedMoEMethod.create_weights for the shapes pf is built for.
_NATIVE_TENSORS = (
    ("gate_up_proj", (32, 8192, 2048), torch.uint8),
    ("gate_up_proj_weight_scale", (32, 8192, 256), torch.float8_e4m3fn),
    ("gate_up_proj_weight_scale_2", (32, 2), torch.float32),
    ("down_proj", (32, 4096, 2048), torch.uint8),
    ("down_proj_weight_scale", (32, 4096, 256), torch.float8_e4m3fn),
    ("down_proj_weight_scale_2", (32,), torch.float32),
)
# Tokens the shared workspace holds: SGLang's default chunked prefill size and max prefill tokens.
_WORKSPACE_TOKENS = 16384
# Gross-error guard; BF16 rounding alone gives about 3e-3.
_SELF_TEST_MAX_REL_ERR = 2e-2
_SELF_TEST_TOKENS = (1, 8, 133)
_SELF_TEST_ZERO_ROUTE_TOKENS = (8, 133)
# Local experts the self-test routes to; each is decoded to fp32 for the reference.
_SELF_TEST_LOCAL_EXPERTS = 4


class _ProcessState:
    """What this process decided about pf; each TP rank is its own process."""

    def __init__(self) -> None:
        self.enabled = False
        # Set when pf was tried and failed; every layer then stays on Marlin.
        self.disabled_reason: Optional[str] = None
        # Set when a layer on SM90 does not match what the kernels are built for.
        self.ineligible_reason: Optional[str] = None
        self.device: Optional[torch.device] = None
        self.jit_seconds = 0.0
        self.pack_seconds = 0.0
        self.layers_packed = 0
        self.layers_failed = 0
        self.self_test_rel_err = 0.0
        self.status_logged = False
        # Tokens of the previous experts forward; the status line waits for the first larger one.
        self.last_num_tokens: Optional[int] = None
        # Per device, every workspace generation allocated; captured graphs keep pointing at older ones.
        self.workspaces: Dict[torch.device, List[pf.PfWorkspace]] = {}


_state = _ProcessState()


class PfExperts:
    """One experts layer on pf: its packed weights and the per-layer kernel inputs."""

    def __init__(self, *, weights: pf.PfWeights, local_start: torch.Tensor) -> None:
        self.weights = weights
        self._local_start = local_start  # int32 [1], the first local expert's global id
        # fp32 copies of the norms' effective weights, built once per norm module;
        # captured graphs keep their addresses, so they are never replaced in place.
        self._pre_norm: Optional[nn.Module] = None
        self._pre_norm_weight: Optional[torch.Tensor] = None
        self._post_norm: Optional[nn.Module] = None
        self._post_norm_weight: Optional[torch.Tensor] = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        pre_expert_norm: Optional[nn.Module],
        post_expert_norm: Optional[nn.Module],
    ) -> torch.Tensor:
        """hidden_states are the experts' input before the pre-expert norm, which pf applies itself."""
        if pre_expert_norm is None or post_expert_norm is None:
            raise ValueError("pf experts apply both expert norms and need both modules")
        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return hidden_states.new_zeros((0, pf.HIDDEN))
        return pf.forward(
            self.weights,
            _workspace(device=hidden_states.device, num_tokens=num_tokens),
            x=hidden_states.contiguous(),
            topk_ids=topk_ids.to(torch.int32).contiguous(),
            topk_weights=topk_scores.to(torch.float32).contiguous(),
            local_start=self._local_start,
            pre_norm_weight=self._pre_norm_weight_for(pre_expert_norm),
            post_norm_weight=self._post_norm_weight_for(post_expert_norm),
        )

    def _pre_norm_weight_for(self, pre_expert_norm: nn.Module) -> torch.Tensor:
        if self._pre_norm is not pre_expert_norm:
            if not _eps_matches(pre_expert_norm.eps, _PRE_NORM_EPS):
                raise ValueError("pf experts need the pre-expert norm with eps 1e-5")
            self._pre_norm_weight = _fp32_weight(
                pre_expert_norm._get_effective_weight(),
                device=self._local_start.device,
            )
            self._pre_norm = pre_expert_norm
        return self._pre_norm_weight

    def _post_norm_weight_for(self, post_expert_norm: nn.Module) -> torch.Tensor:
        if self._post_norm is not post_expert_norm:
            if not _post_norm_matches(post_expert_norm):
                raise ValueError(
                    "pf experts need the weight-first post-expert norm with eps 1e-8"
                )
            self._post_norm_weight = _fp32_weight(
                post_expert_norm._get_effective_weight(),
                device=self._local_start.device,
            )
            self._post_norm = post_expert_norm
        return self._post_norm_weight


def pack_layer(layer: nn.Module) -> Optional[PfExperts]:
    """pf for this experts layer, or None to keep it on Marlin. Never modifies the layer's tensors."""
    if _state.disabled_reason is not None or not _is_candidate(layer):
        return None
    reason = _mismatch(layer)
    if reason is not None:
        if _state.ineligible_reason is None:
            _state.ineligible_reason = reason
        return None
    if _state.enabled:
        try:
            weights = _pack(layer)
        except Exception as e:
            _state.layers_failed += 1
            logger.warning(
                "pf experts: packing a layer failed, it runs on Marlin: %s",
                _describe(e),
            )
            return None
    else:
        try:
            weights = _enable(layer)
        except Exception as e:
            _state.disabled_reason = _describe(e)
            logger.warning(
                "pf experts disabled, Marlin runs the experts: %s",
                _state.disabled_reason,
            )
            return None
    device = weights.w1.device
    local_start = torch.tensor(
        [layer.local_expert_offset], dtype=torch.int32, device=device
    )
    return PfExperts(weights=weights, local_start=local_start)


def log_pf_status_once(*, num_tokens: int) -> None:
    """One line per process, at the first batch larger than the one before; nothing when pf was never eligible.

    Startup captures CUDA graphs from the largest prefill shape down, then the decode shapes,
    so the line lands after the prefill sweep, beside the capture summary.
    """
    grew = _state.last_num_tokens is not None and num_tokens > _state.last_num_tokens
    _state.last_num_tokens = num_tokens
    if _state.status_logged or not grew:
        return
    _state.status_logged = True
    if _state.enabled:
        logger.info(
            "pf experts on %s: %d layers packed in %.1f s (JIT load %.1f s), %d left on Marlin; "
            "self-test max rel err %.2e",
            _state.device,
            _state.layers_packed,
            _state.pack_seconds,
            _state.jit_seconds,
            _state.layers_failed,
            _state.self_test_rel_err,
        )
    elif _state.disabled_reason is not None:
        logger.warning(
            "pf experts disabled, Marlin runs the experts: %s", _state.disabled_reason
        )
    elif _state.ineligible_reason is not None:
        logger.info(
            "pf experts not used, Marlin runs the experts: %s",
            _state.ineligible_reason,
        )


def _describe(error: Exception) -> str:
    return " ".join(f"{type(error).__name__}: {error}".split())[:500]


def _is_candidate(layer: nn.Module) -> bool:
    return envs.SGLANG_OPT_MUSE_SPARK_PF_EXPERTS.get() and _is_sm90(
        layer.gate_up_proj.device
    )


def _mismatch(layer: nn.Module) -> Optional[str]:
    """What keeps pf from running this layer's experts; None when nothing does."""
    sizes = (
        layer.num_local_experts,
        layer.global_num_experts,
        layer.top_k,
        layer.hidden_size,
        layer.intermediate_size_per_partition,
        layer.quant_config.group_size,
    )
    if sizes != _SIZES:
        return f"experts sizes {sizes}, the kernels are built for {_SIZES}"
    if not _eps_matches(layer.pre_expert_norm_eps, _PRE_NORM_EPS):
        return f"pre-expert norm eps {layer.pre_expert_norm_eps}"
    if not _post_norm_matches(layer.post_expert_norm):
        return "post-expert norm is not the weight-first form with eps 1e-8"
    for name, shape, dtype in _NATIVE_TENSORS:
        tensor = getattr(layer, name)
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            return f"{name} is {tensor.dtype} {tuple(tensor.shape)}"
    return None


def _eps_matches(eps: Optional[float], compiled: float) -> bool:
    # The kernels hold eps as an fp32 constant, and a config may carry an fp32-rounded value.
    return eps is not None and math.isclose(eps, compiled, rel_tol=1e-6)


def _is_sm90(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


def _post_norm_matches(post_expert_norm: Optional[nn.Module]) -> bool:
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    return isinstance(
        post_expert_norm, MuseSpark1xRMSNormWithInputScale
    ) and _eps_matches(post_expert_norm.eps, _POST_NORM_EPS)


def _fp32_weight(
    weight: Optional[torch.Tensor], *, device: torch.device
) -> torch.Tensor:
    if weight is None:
        return torch.ones((pf.HIDDEN,), dtype=torch.float32, device=device)
    return weight.detach().to(device=device, dtype=torch.float32).contiguous()


def _enable(layer: nn.Module) -> pf.PfWeights:
    """Load the module, pack this layer and self-test it; raises on any failure."""
    start = time.perf_counter()
    pf.load_module()
    jit_seconds = time.perf_counter() - start
    weights, pack_seconds = _timed_pack(layer)
    rel_err = _self_test(layer=layer, weights=weights)
    _state.enabled = True
    _state.device = weights.w1.device
    _state.jit_seconds = jit_seconds
    _state.self_test_rel_err = rel_err
    _record_pack(pack_seconds)
    return weights


def _pack(layer: nn.Module) -> pf.PfWeights:
    weights, seconds = _timed_pack(layer)
    _record_pack(seconds)
    return weights


def _record_pack(seconds: float) -> None:
    _state.layers_packed += 1
    _state.pack_seconds += seconds


def _timed_pack(layer: nn.Module) -> Tuple[pf.PfWeights, float]:
    # The loader keeps a layer's checkpoint tensors referenced until its post-load hook has returned,
    # so the previous layer's are freed only now and sit in the allocator's cache. Their sizes are not
    # pf's: a packed tensor carved out of one of those blocks pins the rest of it for good (224 MiB a
    # layer, 13 GiB a rank). Hand them back to the device before anything is allocated.
    torch.cuda.empty_cache()
    start = time.perf_counter()
    weights = pf.pack(
        w13=layer.gate_up_proj,
        w13_sf=layer.gate_up_proj_weight_scale,
        w13_gs=layer.gate_up_proj_weight_scale_2,
        w2=layer.down_proj,
        w2_sf=layer.down_proj_weight_scale,
        w2_gs=layer.down_proj_weight_scale_2,
    )
    torch.cuda.synchronize(weights.w1.device)
    return weights, time.perf_counter() - start


def _workspace(*, device: torch.device, num_tokens: int) -> pf.PfWorkspace:
    """The device's shared workspace, allocated at the first forward so that it is not part of the weights.

    All layers of a rank share it: their expert blocks run one after another on the forward stream.
    """
    generations = _state.workspaces.setdefault(device, [])
    if generations and num_tokens <= generations[-1].capacity:
        return generations[-1]
    if torch.cuda.is_current_stream_capturing():
        # A zero-fill recorded by a capture has not run when other graphs use the workspace;
        # every captured size runs eagerly first, so this is not reached in normal operation.
        raise RuntimeError(
            f"pf workspace for {num_tokens} tokens requested inside CUDA graph capture"
        )
    if generations:
        logger.warning(
            "pf experts: %d tokens exceed the workspace of %d; allocating a larger one",
            num_tokens,
            generations[-1].capacity,
        )
    capacity = max(num_tokens, _WORKSPACE_TOKENS)
    generations.append(pf.PfWorkspace.allocate(capacity=capacity, device=device))
    return generations[-1]


# ===== Self-test =====


@torch.inference_mode()
def _self_test(*, layer: nn.Module, weights: pf.PfWeights) -> float:
    """Worst relative L2 error of pf against the fp32 reference; raises when a case fails."""
    device = weights.w1.device
    gen = torch.Generator().manual_seed(0)
    workspace = pf.PfWorkspace.allocate(capacity=max(_SELF_TEST_TOKENS), device=device)
    kernel_inputs = {
        "local_start": torch.tensor(
            [layer.local_expert_offset], dtype=torch.int32, device=device
        ),
        "pre_norm_weight": 0.5 + _rand_fp32((pf.HIDDEN,), gen=gen, device=device),
        "post_norm_weight": 0.5 + _rand_fp32((pf.HIDDEN,), gen=gen, device=device),
    }
    cases = [(n, _SELF_TEST_LOCAL_EXPERTS) for n in _SELF_TEST_TOKENS]
    cases.extend((n, 0) for n in _SELF_TEST_ZERO_ROUTE_TOKENS)
    with torch.cuda.device(device):
        return max(
            _self_test_case(
                layer=layer,
                weights=weights,
                workspace=workspace,
                kernel_inputs=kernel_inputs,
                num_tokens=num_tokens,
                num_local=num_local,
                gen=gen,
            )
            for num_tokens, num_local in cases
        )


def _self_test_case(
    *,
    layer: nn.Module,
    weights: pf.PfWeights,
    workspace: pf.PfWorkspace,
    kernel_inputs: Dict[str, torch.Tensor],
    num_tokens: int,
    num_local: int,
    gen: torch.Generator,
) -> float:
    device = weights.w1.device
    ids = _self_test_ids(
        num_tokens=num_tokens,
        offset=layer.local_expert_offset,
        num_local=num_local,
        gen=gen,
    ).to(device)
    x = torch.randn((num_tokens, pf.HIDDEN), generator=gen, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    topk_weights = 0.1 + _rand_fp32((num_tokens, pf.TOP_K), gen=gen, device=device)
    got = pf.forward(
        weights,
        workspace,
        x=x,
        topk_ids=ids,
        topk_weights=topk_weights,
        **kernel_inputs,
    )
    flag = workspace.error_flag()
    finite = bool(torch.isfinite(got).all())
    if flag != 0 or not finite:
        raise RuntimeError(
            f"self-test T={num_tokens}: error flag {flag}, finite {finite}"
        )
    if num_local == 0:
        if bool(got.any()):
            raise RuntimeError("self-test: nonzero output without local routes")
        return 0.0
    want = _reference(
        layer=layer,
        x=x,
        topk_ids=ids,
        topk_weights=topk_weights,
        pre_norm_weight=kernel_inputs["pre_norm_weight"],
        post_norm_weight=kernel_inputs["post_norm_weight"],
    )
    rel_err = float((got.float() - want).norm() / want.norm().clamp(min=1e-30))
    if not rel_err <= _SELF_TEST_MAX_REL_ERR:
        raise RuntimeError(f"self-test T={num_tokens}: relative error {rel_err:.3e}")
    return rel_err


def _rand_fp32(
    shape: Tuple[int, ...], *, gen: torch.Generator, device: torch.device
) -> torch.Tensor:
    # The dtype is explicit: weights are processed under the model's default dtype, bf16 for Muse Spark.
    return torch.rand(shape, generator=gen, dtype=torch.float32).to(device)


def _self_test_ids(
    *, num_tokens: int, offset: int, num_local: int, gen: torch.Generator
) -> torch.Tensor:
    """int32 [T, 8] distinct global ids per token; local routes go to at most ``num_local`` local experts."""
    num_remote = pf.NUM_GLOBAL_EXPERTS - pf.NUM_LOCAL_EXPERTS
    local = offset + torch.randperm(pf.NUM_LOCAL_EXPERTS, generator=gen)[:num_local]
    remote = (
        offset + pf.NUM_LOCAL_EXPERTS + torch.arange(num_remote)
    ) % pf.NUM_GLOBAL_EXPERTS
    rows = []
    for token in range(num_tokens):
        # The first token always has a local route, so T = 1 exercises the GEMMs.
        low = min(1, num_local) if token == 0 else 0
        n = int(torch.randint(low, num_local + 1, (1,), generator=gen))
        row = torch.cat(
            (
                local[torch.randperm(num_local, generator=gen)[:n]],
                remote[torch.randperm(num_remote, generator=gen)[: pf.TOP_K - n]],
            )
        )
        rows.append(row[torch.randperm(pf.TOP_K, generator=gen)])
    return torch.stack(rows).to(torch.int32)


_E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _dequant(
    packed: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor
) -> torch.Tensor:
    """uint8 [n, k / 2] E2M1 pairs (low nibble first), e4m3 [n, k / 16] block scales -> fp32 [n, k]."""
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    codes = (
        torch.stack((packed & 0x0F, packed >> 4), dim=-1)
        .reshape(packed.shape[0], -1)
        .long()
    )
    return (
        lut[codes] * scale.float().repeat_interleave(_GROUP_SIZE, dim=1) * global_scale
    )


def _reference_expert(layer: nn.Module, expert: int, h: torch.Tensor) -> torch.Tensor:
    """fp32 expert e on rows h, with the true gate and up global scales."""
    inter_size = pf.INTERMEDIATE
    gs = layer.gate_up_proj_weight_scale_2[expert].float()
    gs13 = torch.cat((gs[0].expand(inter_size), gs[1].expand(inter_size)))[:, None]
    w13 = _dequant(
        layer.gate_up_proj[expert], layer.gate_up_proj_weight_scale[expert], gs13
    )
    gate_up = h @ w13.T
    del w13
    inter = F.silu(gate_up[:, :inter_size]) * gate_up[:, inter_size:]
    w2 = _dequant(
        layer.down_proj[expert],
        layer.down_proj_weight_scale[expert],
        layer.down_proj_weight_scale_2[expert].float(),
    )
    return inter @ w2.T


def _reference(
    *,
    layer: nn.Module,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    pre_norm_weight: torch.Tensor,
    post_norm_weight: torch.Tensor,
) -> torch.Tensor:
    """fp32 expert block from the checkpoint tensors, decoding only the local experts routed to."""
    xf = x.float()
    h = (
        xf
        * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + _PRE_NORM_EPS)
        * pre_norm_weight
    )
    local = topk_ids.long() - layer.local_expert_offset
    out = torch.zeros_like(h)
    for expert in torch.unique(local).tolist():
        if not 0 <= expert < pf.NUM_LOCAL_EXPERTS:
            continue
        tok, slot = (local == expert).nonzero(as_tuple=True)
        z = _reference_expert(layer, expert, h[tok]) * post_norm_weight
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + _POST_NORM_EPS)
        out.index_add_(0, tok, z * topk_weights[tok, slot, None])
    return out


__all__ = ["PfExperts", "log_pf_status_once", "pack_layer"]
