from __future__ import annotations
import importlib.util
from typing import TYPE_CHECKING, Optional
import torch
from torch import nn
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import muse_spark_fp4_moe_stream_kernel as _kernel
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils.common import get_device_capability, is_cuda
if TYPE_CHECKING:
    from sglang.srt.layers.communication.muse_spark_finalize_workspace import FinalizePushWorkspace
_POST_EXPERT_NORM_EPS = 1e-8
def _has_cuda_python() -> bool:
    """The kernels are compiled with NVRTC and launched through cuda-python's ``cuda.bindings``."""
    try:
        return importlib.util.find_spec("cuda.bindings") is not None
    except ImportError:
        return False
def stream_experts_supported(*, hidden_size: int, intermediate_size: int, top_k: int, num_experts: int,
    num_local_experts: int, post_expert_norm: Optional[nn.Module]) -> bool:
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
    if get_exec().deterministic.enable_deterministic_inference:
        return False  # the decode split-K sums FP32 partials with atomics: not bitwise reproducible
    # The kernel counts 256 experts over 8 EP ranks of NLOCAL (3-bit rank in the expert copy table).
    return (envs.SGLANG_ENABLE_MUSE_SPARK_FP4_MOE_STREAM.get() and is_cuda() and get_device_capability() == (9, 0)
        and hidden_size == _kernel.H and intermediate_size == _kernel.I and top_k == _kernel.TOPK
        and num_experts == 8 * _kernel.NLOCAL and num_local_experts == _kernel.NLOCAL
        and isinstance(post_expert_norm, MuseSpark1xRMSNormWithInputScale)
        and post_expert_norm.eps == _POST_EXPERT_NORM_EPS and _has_cuda_python())
@torch.no_grad()
def build_stream_experts_state(*, gate_up_proj: torch.Tensor, gate_up_proj_weight_scale: torch.Tensor,
    gate_up_proj_weight_scale_2: torch.Tensor, down_proj: torch.Tensor, down_proj_weight_scale: torch.Tensor,
    down_proj_weight_scale_2: torch.Tensor, post_expert_norm: nn.Module, local_expert_offset: int, rep=()) -> dict:
    if gate_up_proj_weight_scale_2.dim() == 2:
        gate_up_proj_weight_scale_2 = gate_up_proj_weight_scale_2[:, 0]
    norm_weight = post_expert_norm._get_effective_weight()
    if norm_weight is None:
        norm_weight = torch.ones(_kernel.H, device=gate_up_proj.device)
    weights = {"w13": gate_up_proj, "w13_sf": gate_up_proj_weight_scale, "w13_gs": gate_up_proj_weight_scale_2,
        "w2": down_proj, "w2_sf": down_proj_weight_scale, "w2_gs": down_proj_weight_scale_2,
        "post_norm_w": norm_weight.float() - 1.0,}
    del (gate_up_proj, gate_up_proj_weight_scale, gate_up_proj_weight_scale_2, down_proj, down_proj_weight_scale, down_proj_weight_scale_2,)
    return _kernel.prepare(weights, local_start=local_expert_offset, _consume=True, rep=rep)
def can_fuse_stream_ar(state: dict | None, num_tokens: int, ar_workspace: Optional[FinalizePushWorkspace]) -> bool:
    if state is None or ar_workspace is None or num_tokens <= 0:
        return False
    dev = ar_workspace.device
    if not is_cuda() or getattr(dev, "type", None) != "cuda":
        return False
    di = dev.index
    if state.get("_ar_cap_di") != di:
        state["_ar_cap_di"] = di
        state["_ar_cap_ok"] = get_device_capability(di) == (9, 0)
    if not state["_ar_cap_ok"]:
        return False
    eff = 2 if num_tokens == 1 else num_tokens
    max_eff = 64 if ar_workspace.world_size >= 8 else _kernel.MAX_M
    if eff > min(max_eff, ar_workspace.max_tokens) or not 1 < ar_workspace.world_size <= 8:
        return False
    if ar_workspace.hidden_dim != _kernel.H or ar_workspace.controller_count < state["sms"]:
        return False
    return len(ar_workspace.peers) >= ar_workspace.world_size
def forward_stream_experts(state: dict, hidden_states: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor,
    pre_expert_norm: Optional[nn.Module] = None, ar_workspace: Optional[FinalizePushWorkspace] = None,
    out: Optional[torch.Tensor] = None) -> torch.Tensor:
    # The caller passes ar_workspace only when can_fuse_stream_ar holds for this batch; the kernel then all-reduces.
    if pre_expert_norm is not None:
        return _kernel.kernel_fn_norm_and_run(hidden_states, topk_ids, topk_scores, state, pre_expert_norm, ar_workspace, out)
    return _kernel.kernel_fn_fast(hidden_states, topk_ids, topk_scores, state, ar_workspace, out)
