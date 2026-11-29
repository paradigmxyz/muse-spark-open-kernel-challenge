from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, load_jit
from sglang.kernels.ops.moe.muse_spark_s6_layout import HIDDEN, W2_BYTES

if TYPE_CHECKING:
 from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

LOCAL_EXPERTS = 32
TOP_K = 8
_workspace: Dict[torch.device, Tuple[torch.Tensor, ...]] = {}


@cache_once
def _jit_module() -> Module:
 if torch.cuda.get_device_capability() != (9, 0):
  raise RuntimeError("The Muse Spark S6 prefill MoE kernels require sm_90a")
 return load_jit(
  "muse_spark_moe_s6_prefill",
  cuda_files=["muse_spark/muse_spark_moe_s6_prefill.cuh"],
  cuda_wrappers=[
   ("group", "muse_spark_moe_s6_prefill_group"),
   ("gemm1", "muse_spark_moe_s6_prefill_gemm<1>"),
   ("gemm2", "muse_spark_moe_s6_prefill_gemm<2>"),
   ("gemm2_push", "muse_spark_moe_s6_prefill_gemm2_push"),
  ],
  extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
 )


def supports(
 *, hidden_size: int, intermediate_size: int, num_local_experts: int, top_k: int
) -> bool:
 return (
  top_k == TOP_K
  and hidden_size == HIDDEN
  and intermediate_size == HIDDEN
  and num_local_experts == LOCAL_EXPERTS
  and torch.cuda.get_device_capability() == (9, 0)
 )


def warm() -> None:
 _jit_module()


def _allocate(routes: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
 i32 = dict(dtype=torch.int32, device=device)
 bf16 = dict(dtype=torch.bfloat16, device=device)
 return (
  torch.empty((routes, HIDDEN), **bf16),
  torch.empty((routes, HIDDEN), **bf16),
  torch.empty((LOCAL_EXPERTS,), **i32),
  torch.empty((LOCAL_EXPERTS + 1,), **i32),
  torch.empty((routes,), **i32),
  torch.empty((routes,), **i32),
  torch.empty((-(-routes // 1024) * LOCAL_EXPERTS,), **i32),
 )


def make_workspace(device: torch.device, max_tokens: int) -> None:
 _workspace[device] = _allocate(max(max_tokens, 1) * TOP_K, device)


def release(device: torch.device) -> None:
 _workspace.pop(device, None)


def workspace_bytes(device: torch.device) -> int:
 return sum(t.nbytes for t in _workspace.get(device, ()))


_over_workspace_warned = False


def _warn_over_workspace(tokens: int, capacity: int) -> None:
 global _over_workspace_warned
 _over_workspace_warned = True
 logger.warning(
  "Muse S6 prefill MoE: a %d-token call is larger than the %d-token workspace; such calls "
  "allocate their buffers per call (this message is shown once)",
  tokens,
  capacity,
 )


def _buffers(routes: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
 ws = _workspace.get(device)
 if ws is None or ws[0].shape[0] < routes:
  if not _over_workspace_warned:
   _warn_over_workspace(
    routes // TOP_K, 0 if ws is None else ws[0].shape[0] // TOP_K
   )
  ws = _allocate(routes, device)
 xg, c2, counts, seg, slot_route, slot_expert, block_counts = ws
 return (
  xg[:routes],
  c2[:routes],
  (counts, seg, slot_route[:routes]),
  slot_expert[:routes],
  block_counts[: -(-routes // 1024) * LOCAL_EXPERTS],
 )


def _group_and_gemm1(
 hidden_states: torch.Tensor,
 local_topk_ids: torch.Tensor,
 w13: torch.Tensor,
 w13_global_scale: torch.Tensor,
):
 routes = hidden_states.shape[0] * TOP_K
 xg, c2, tables, slot_expert, block_counts = _buffers(routes, hidden_states.device)
 module = _jit_module()
 module.group(local_topk_ids, hidden_states, xg, *tables, slot_expert, block_counts)
 module.gemm1(xg, w13, w13_global_scale, *tables, c2)
 return xg, c2, tables


def expert_outputs(
 hidden_states: torch.Tensor,
 local_topk_ids: torch.Tensor,
 *,
 w13: torch.Tensor,
 w13_global_scale: torch.Tensor,
 w2: torch.Tensor,
 w2_global_scale: torch.Tensor,
) -> torch.Tensor:
 xg, c2, tables = _group_and_gemm1(
  hidden_states, local_topk_ids, w13, w13_global_scale
 )
 _jit_module().gemm2(c2, w2, w2_global_scale, *tables, xg)
 return xg.view(hidden_states.shape[0], TOP_K, HIDDEN)


def expert_outputs_push(
 hidden_states: torch.Tensor,
 local_topk_ids: torch.Tensor,
 *,
 w13: torch.Tensor,
 w13_global_scale: torch.Tensor,
 w2: torch.Tensor,
 w2_global_scale: torch.Tensor,
 dsts: torch.Tensor,
 tokens_per_owner: int,
) -> None:
 _, c2, tables = _group_and_gemm1(
  hidden_states, local_topk_ids, w13, w13_global_scale
 )
 _jit_module().gemm2_push(c2, w2, w2_global_scale, *tables, dsts, tokens_per_owner)


def push_self_test(
 *, dsts: torch.Tensor, rank: int, tokens_per_owner: int, device: torch.device
) -> None:
 num_tokens = 8 * tokens_per_owner
 routes = num_tokens * TOP_K
 i32 = dict(dtype=torch.int32, device=device)
 counts = torch.zeros((LOCAL_EXPERTS,), **i32)
 counts[0] = num_tokens
 seg = torch.full((LOCAL_EXPERTS + 1,), num_tokens, **i32)
 seg[0] = 0
 slot_route = torch.zeros((routes,), **i32)
 slot_route[:num_tokens] = torch.arange(num_tokens, **i32) * TOP_K + rank
 c2 = torch.zeros((routes, HIDDEN), dtype=torch.bfloat16, device=device)
 w2 = torch.zeros((1, W2_BYTES), dtype=torch.uint8, device=device)
 gs = torch.ones((1,), dtype=torch.bfloat16, device=device)
 _jit_module().gemm2_push(
  c2, w2, gs, counts, seg, slot_route, dsts, tokens_per_owner
 )
