from __future__ import annotations


import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum
from sglang.kernels.ops.moe.nvfp4_small_moe import TOP_K, finalize_routes


@cache_once
def _supported_arch():
	return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


@cache_once
def _gather_module(n, world_size, norm):
	args = make_cpp_args(n, world_size, min(512, n // 8), norm, is_arch_support_pdl())
	return load_jit(
		"muse_spark_all_gather_rmsnorm", *args, cuda_files=["muse_spark/boundary_comm_fused.cuh"],
		cuda_wrappers=[("run", f"MuseSparkAllGatherRMSNorm<{args}>::run")],
	)


def all_gather_wide(comm, local, out):
	_gather_module(out.shape[1], comm.world_size, False).run(comm.obj, local.contiguous(), None, out, 0.0, None, None, 0)
	return out


def all_gather_rmsnorm(
	comm, local, weight, out, eps,
	slot=None, xs=None, split=0,
):
	_gather_module(out.shape[1], comm.world_size, True).run(comm.obj, local.contiguous(), weight, out, float(eps), slot, xs, split)
	return out if xs is None else xs


_THREADS = 256
_PERSIST_MIN_TOKENS = 4096


@cache_once
def _finalize_module(hidden, top_k, weight_first, world=1):
	args = make_cpp_args(hidden, top_k, _THREADS, weight_first, world)
	return load_jit(
		"muse_moe_finalize", *args, cuda_files=["muse_spark/boundary_comm_fused.cuh"], cuda_wrappers=[("muse_moe_finalize", f"MuseMoeFinalize<{args}>::run")],
	)


def warmup_muse_moe_finalize(hidden, top_k, *, weight_first):
	_finalize_module(hidden, top_k, weight_first)


class FinalizeAllReduce:
	def __init__(self, comm, hidden):
		self.comm, self.hidden, self.fallback_logged = comm, hidden, False
		self.max_tokens = 2 * comm.config.num_push_blocks

	def can_fuse(self, tp_group, num_tokens):
		comm, nbytes = self.comm, num_tokens * self.hidden * 2
		return self.hidden % (_THREADS * 8) == 0 and (comm.uses_one_shot_push(nbytes) or comm.uses_two_shot_push(nbytes)) and num_tokens % comm.world_size == 0


@cache_once
def fused_finalize_supported():
	return torch.version.hip is None and _supported_arch()


def finalize_routed_experts(
	expert_outputs, topk_weights, slot_expert_ids, norm_weight, *,
	eps, weight_first, out=None, comm=None,
):
	num_tokens, top_k, hidden = expert_outputs.shape
	if (comm or num_tokens <= 128) and fused_finalize_supported() and hidden % (_THREADS * 8) == 0:
		fused = expert_outputs.new_empty((num_tokens, hidden))
		if num_tokens:
			_finalize_module(hidden, top_k, bool(weight_first), comm.world_size if comm else 1).muse_moe_finalize(
				comm and comm.obj, expert_outputs.contiguous(), topk_weights.to(torch.float32).contiguous(),
				slot_expert_ids.to(torch.int32).contiguous(), norm_weight.to(torch.bfloat16).contiguous(), fused, float(eps),
			)
		return fused
	if out is not None and num_tokens >= _PERSIST_MIN_TOKENS and weight_first and fused_finalize_supported() and (top_k, hidden) == (TOP_K, 4096):
		return finalize_routes(expert_outputs, topk_weights, slot_expert_ids, norm_weight, eps, out)
	return fused_post_expert_norm_weighted_sum(
		expert_outputs, topk_weights, norm_weight=norm_weight, eps=eps, weight_first=weight_first, slot_expert_ids=slot_expert_ids, out=out,
	)
