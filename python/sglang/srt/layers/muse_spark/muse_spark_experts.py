import torch
import triton.language as tl
from sglang.kernels.jit.utils import cache_once, empty_sentinel, load_jit
from sglang.srt.layers.muse_spark import muse_spark_ep as ep
from sglang.srt.layers.muse_spark import muse_spark_sp_dispatch as row_pull


@cache_once
def _fused_module():
	return load_jit(
		"muse_spark_moe_w4a16_sm90",
		cuda_files=["moe/muse_spark_moe_w4a16_sm90.cuh"],
		cuda_wrappers=[(n, f"sglang::muse_moe_w4a16::Api::{n}") for n in ("prepare_kernels", "run")],
		extra_cuda_cflags=["-O3", "--ftz=true"],
		extra_dependencies=["cutlass"],
	)


@cache_once
def _prefill_module():
	return load_jit(
		"nvfp4_w4a16_moe_sm90",
		cuda_files=["moe/nvfp4_w4a16_moe_sm90.cuh"],
		cuda_wrappers=[(n, f"sglang::nvfp4_moe_sm90::Api::{n}") for n in ("sort_routes", "gemm", "prepare_kernels")],
		extra_cuda_cflags=["-O3"],
		extra_dependencies=["cutlass"],
	)


_E2M1_BITS = ((15, 31, 18, 2, 21, 5, 1, 17), (8, 24, 11, 27, 14, 30, 0, 16), (7, 23, 10, 26, 13, 29, 4, 20), (6, 22, 9, 25, 12, 28, 3, 19))


@cache_once
def _repack_tables(device):
	word = torch.zeros(8, 16, dtype=torch.int64)
	nib = torch.arange(16)
	for el in range(8):
		for f, bits in enumerate(_E2M1_BITS):
			word[el] |= (nib >> 3 - f & 1) << bits[el]
	word = torch.where(word >= 1 << 31, word - (1 << 32), word).to(torch.int32)
	m = torch.arange(128)
	f = (m.to(torch.uint8).view(torch.float8_e4m3fn).float().view(torch.int32) >> 20) - 896
	scale = torch.where(m >= 8, m + 0x40, torch.where(m > 0, f, 0x48)).to(torch.uint8)
	return word.to(device), scale.to(device)


def _repack(weight, scale, down):
	word_of, scale_of = _repack_tables(weight.device)
	out = torch.empty((weight.shape[0], weight.shape[1] // 256, 32, 8, 2304), dtype=torch.uint8, device=weight.device)
	for we, s, o in zip(weight, scale.contiguous().view(torch.uint8), out):
		rows, nu = we.shape[0], we.shape[0] // 32
		x = torch.stack((we & 15, we >> 4), -1).view(rows, 256, 16) * (s & 0x7F != 0).unsqueeze(-1)
		if down:
			x = x.view(nu // 8, 8, 2, 2, 8, 32, 2, 4, 2, 4, 2).permute(0, 5, 1, 6, 2, 4, 9, 7, 8, 3, 10)
			s = s.view(nu // 8, 8, 2, 2, 8, 32, 4, 2).permute(0, 5, 1, 2, 4, 6, 3, 7)
		else:
			x = x.view(2, nu // 8, 8, 2, 8, 32, 2, 4, 2, 4, 2).permute(1, 5, 2, 6, 0, 4, 9, 7, 8, 3, 10)
			s = s.view(2, nu // 8, 8, 2, 8, 32, 4, 2).permute(1, 5, 2, 0, 4, 6, 3, 7)
		x = x.reshape(-1, 8).int()
		w = word_of[0][x[:, 0]]
		for el in range(1, 8):
			w |= word_of[el][x[:, el]]
		o[..., :2048] = w.view(nu // 8, 32, 8, 512).view(torch.uint8)
		o[..., 2048:] = scale_of[s.reshape(-1).int() & 0x7F].view(nu // 8, 32, 8, 256)
	torch.cuda.empty_cache()
	return out


def repack(layer, group_size):
	if torch.cuda.get_device_capability()[0] != 9 or group_size != 16 or layer.num_local_experts != 32:
		return False
	torch.cuda.empty_cache()
	_fused_module().prepare_kernels()
	_prefill_module().prepare_kernels()
	w13 = _repack(layer.w13_weight, layer.w13_weight_scale, False)
	w2 = _repack(layer.w2_weight, layer.w2_weight_scale, True)
	gs13 = layer.w13_weight_scale_2.reshape(32, -1)[:, 0].to(torch.bfloat16).float().contiguous()
	for name, value in (
		("w13_weight", w13),
		("w2_weight", w2),
		("w13_weight_scale_2", gs13),
		("w2_weight_scale_2", layer.w2_weight_scale_2.to(torch.bfloat16).float()),
	):
		setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
	del layer.w13_weight_scale, layer.w2_weight_scale
	scratch(layer.w13_weight.device.index)
	layer._moe_w4a16 = True
	return True


def _work(tokens, device):
	return [torch.empty((tokens * 8, n), dtype=d, device=device) for n, d in ((4096, torch.bfloat16), (4096, torch.bfloat16), (128, torch.float32))]


class _Scratch:
	def __init__(self, device_index):
		self.num_ctas = torch.cuda.get_device_properties(device_index).multi_processor_count
		self.work = _work(512, device_index)
		self.push_out = torch.empty((512, 4096), dtype=torch.bfloat16, device=device_index)
		self.ctr = torch.zeros(64 + 1024, dtype=torch.int32, device=device_index)
		self.ctr[0] = self.num_ctas


scratch = cache_once(_Scratch)


class HopperMoePushWorkspace:
	def __init__(self, communicator):
		self.communicator, self.max_tokens, self.fallback_logged = communicator, 384, False

	def push_mode(self, num_tokens):
		from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import two_shot_push_slot_bytes

		c, n = self.communicator, num_tokens * 8192
		return 1 if c.uses_one_shot_push(n) else 2 if c.uses_two_shot_push(n) and two_shot_push_slot_bytes(n, 8) <= c.max_push_size else 0

	def can_fuse(self, tp_group, num_tokens):
		c = self.communicator
		if c.disabled or not self.push_mode(num_tokens):
			return False
		probe = c._push_workspaces[c.rank].view(torch.bfloat16).view(-1)[: num_tokens * 4096].view(num_tokens, 4096)
		return not tp_group._can_use_flashinfer_allreduce(probe) and tp_group._resolve_outplace_all_reduce_method(probe) == "ca"


def forward(layer, x, topk_scores, topk_ids, post_expert_norm, ids_local, ar_workspace):
	if not layer._moe_w4a16:
		return None
	m = x.shape[0]
	if ids_local or m > 1024:
		from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts

		ids = topk_ids.to(torch.int32)
		ids = (ids if ids_local else _map_topk_ids_to_local_experts(ids, layer._expert_map)).contiguous()
		return expert_outputs(layer, x.contiguous(), ids), ids
	if layer._post_expert_norm is not post_expert_norm:
		layer.set_post_expert_norm(post_expert_norm)
	ids, gw, x = topk_ids.to(torch.int32).contiguous(), topk_scores.to(torch.float32).contiguous(), x.contiguous()
	h = layer._ep_help if not 257 <= m <= 384 else None
	buf = scratch(x.device.index)
	w = (layer.w13_weight, layer.w2_weight, layer.w13_weight_scale_2, layer.w2_weight_scale_2)
	rep = (h.tables, h.plan_out, *h.tensors[::2], *h.tensors[1::2], h.rank, 8, ep.SLOTS) if h else (None, buf.ctr, *w, 0, 1, 1)
	args = (x, ids, layer._expert_map, gw, *w, layer._post_expert_norm_weight_f32, *rep)
	if ar_workspace is not None:
		from sglang.kernels.ops.communication.all_reduce import get_all_reduce_module

		mode, comm, out = ar_workspace.push_mode(m), ar_workspace.communicator.obj, buf.push_out[:m]
		_fused_module().run(comm, *args, *buf.work, buf.ctr, out, layer._post_expert_norm_eps, buf.num_ctas, mode)
		out = get_all_reduce_module(out.dtype, 8).all_reduce(comm, out, f"{mode}shot_poll", None, False)
		return out if isinstance(out, torch.Tensor) else torch.from_dlpack(out)
	out = torch.empty_like(x)
	_fused_module().run(None, *args, *(buf.work if m <= 512 else _work(m, x.device)), buf.ctr, out, layer._post_expert_norm_eps, buf.num_ctas, 0)
	return out


def expert_outputs(layer, x, ids, owners=None):
	n, k = x.shape
	routes = n * 8
	st = ep.take(layer)
	w = [(getattr(layer, p + "_weight").flatten(1), getattr(layer, p + "_weight_scale_2")) for p in ("w13", "w2")]
	w = [a + ((r.flatten(1), g) if st else a) for a, (r, g) in zip(w, (st.tensors[:2], st.tensors[2:]) if st else w)]
	ne = 32 + (ep.SLOTS if st else 0)
	sms = scratch(x.device.index).num_ctas
	rows = (routes + (ne + 1) * 63 + 3) // 4 * 4
	nb, ctas = -(-rows // 64), max(1, min(sms, (routes + 511) // 512))
	out = torch.empty(rows + 2 * nb + 6 + ctas * ne, dtype=torch.int32, device=x.device).split((rows, nb, nb, 6, ctas * ne))
	_prefill_module().sort_routes(ids.view(-1), *out, ne)
	sort = out[:4]
	mid = torch.empty((rows, 4096), device=x.device, dtype=torch.bfloat16)

	def gemm(a, w, out, topk, swiglu, extra=None, owner_routes=0, ctas=None):
		_prefill_module().gemm(
			a, *w, *sort, out, routes, topk, swiglu, empty_sentinel(a.device, torch.int64) if extra is None else extra, owner_routes, ctas or sms
		)

	staged = row_pull.take(x)
	if staged is None:
		gemm(x, w[0], mid, 8, True)
	else:
		row_pull.gemm1(staged, sort[0], ids, ne, routes, 8, lambda ready, ctas: gemm(x, w[0], mid, 8, True, ready, 0, ctas))
	if owners is not None:
		gemm(mid, w[1], owners[2], 0, False, *owners[:2])
		return owners[2]
	out = torch.empty((n, 8, k), device=x.device, dtype=torch.bfloat16)
	gemm(mid, w[1], out.view(routes, k), 0, False)
	return out


def prepare_bf16_weights(layer):
	w13 = layer.gate_up_proj
	layer._bf16_weights_gemm_ready = torch.cuda.get_device_capability()[0] == 9
	if layer._bf16_weights_gemm_ready:
		for w in w13.data:
			w.copy_(w.view(2, -1, w.shape[1]).transpose(0, 1).reshape(w.shape))
		for n in (384, 385, 2048, 2049):
			bf16_weights_expert_outputs(layer, w13.new_zeros(n, w13.shape[2]), w13.new_full((n, layer.top_k), -1, dtype=torch.int32))


def bf16_weights_supported(layer, hidden_states):
	return hidden_states.shape[0] >= 384 and layer._bf16_weights_gemm_ready


def bf16_weights_expert_outputs(layer, hidden_states, local_topk_ids):
	from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
	from sglang.srt.layers.moe.moe_runner.triton_utils import moe_align_block_size

	num_tokens, topk = local_topk_ids.shape
	config = dict(BLOCK_SIZE_M=128 if num_tokens >= 1792 else 64, BLOCK_SIZE_N=256, BLOCK_SIZE_K=64, GROUP_SIZE_M=8, num_warps=8, num_stages=4)
	w13, w2 = layer.gate_up_proj, layer.down_proj
	ids = moe_align_block_size(local_topk_ids, config["BLOCK_SIZE_M"], w13.shape[0], ignore_invalid_expert=True)
	mid = hidden_states.new_empty((num_tokens * topk, w2.shape[2]))
	out = hidden_states.new_empty((num_tokens, topk, w2.shape[1]))
	for a, w, c, k, swiglu in ((hidden_states, w13, mid, topk, True), (mid, w2, out, 1, False)):
		invoke_fused_moe_kernel(
			a,
			w,
			None,
			c,
			None,
			None,
			None,
			local_topk_ids,
			local_topk_ids,
			*ids,
			False,
			k,
			config,
			compute_type=tl.bfloat16,
			b_use_tma=True,
			fuse_swiglu=swiglu,
			use_fp8_w8a8=False,
			use_int8_w8a8=False,
			use_int8_w8a16=False,
			use_int4_w4a16=False,
			per_channel_quant=False,
		)
	return out
