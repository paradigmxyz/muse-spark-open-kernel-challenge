import torch
from sglang.srt.distributed.parallel_state import all_ranks_ok
from sglang.srt.runtime_context import get_forward, get_parallel


class TpGemmMcAllReduce:
	def __init__(self, group, max_rows, width):
		import torch.distributed._symmetric_memory as symm_mem
		from sglang.kernels.ops.communication import all_reduce_residual

		device = torch.device("cuda", torch.cuda.current_device())
		self.pull_res = all_reduce_residual._jit_module(8).pull_res
		self.group, self.rank, self.max_rows, self.width = group, group.rank_in_group, max_rows, width
		self.buf = symm_mem.empty(max_rows * width, dtype=torch.bfloat16, device=device)
		self._handle = symm_mem.rendezvous(self.buf, group.device_group.group_name)
		self.mc = int(getattr(self._handle, "multicast_ptr", 0) or 0)
		self.side = torch.cuda.Stream(device)
		torch.cuda.synchronize(device)

	def reduce(self, rows, first_row):
		self.pull_res(self.group.ca_comm.obj, rows.view(-1), None, self.mc + first_row * self.width * 2, 16, 2)

	def rows(self, m, width):
		return self.buf[: m * width].view(m, width)

	def all_reduce_rows(self, x, target):
		if x.data_ptr() != target.data_ptr():
			target.copy_(x)
		self.reduce(target, 0)
		return target

	def __call__(self, x, weight):
		m = x.shape[0]
		out = self.rows(m, self.width)
		chunks = max(1, min(4, -(-m // 600)))
		bounds = [m * i // chunks for i in range(chunks + 1)]
		main = torch.cuda.current_stream()
		for b0, b1 in zip(bounds, bounds[1:]):
			torch.mm(x[b0:b1], weight.t(), out=out[b0:b1])
			self.side.wait_stream(main)
			with torch.cuda.stream(self.side):
				self.reduce(out[b0:b1], b0)
		main.wait_stream(self.side)
		return out


_OP = None


def install(layers):
	global _OP
	group = get_parallel().attn_tp_group
	if _OP or group.world_size != 8 or not getattr(group.ca_comm, "has_multicast", False) or torch.cuda.get_device_capability()[0] != 9:
		return
	op, width = None, layers[0].self_attn.o_proj.weight.shape[0]
	try:
		op = TpGemmMcAllReduce(group, group.ca_comm.max_size // (2 * width), width)
	except Exception:  # noqa: BLE001
		pass
	if all_ranks_ok(group.cpu_group, op is not None and op.mc != 0):
		_OP = op


def _select(group, width, x):
	from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import AllReduceAlgo

	ca, op, nbytes = group.ca_comm, _OP, x.shape[0] * width * 2
	if op is None or get_forward().sp_active or x.dtype != torch.bfloat16 or not 32 < x.shape[0] or nbytes > op.max_rows * op.width * 2:
		return None
	if ca.override_algo is not None:
		return None
	config = ca._pick_config(nbytes, ca._can_use_graph() if ca._graph_mode_allowed else False)
	return op if config is not None and config.algo == AllReduceAlgo.TWO_SHOT_PULL and config.use_multicast else None


def select_moe(moe, x):
	return _select(get_parallel().tp_group, moe.expert_hidden_size, x) if moe.tp_size > 1 and moe.moe_tp_size == 1 else None


def select_verify(linear, x):
	from sglang.srt.layers.quantization.unquant import get_bf16_gemm_backend

	return _OP if _OP is not None and 96 <= x.shape[0] < 192 and get_bf16_gemm_backend().is_auto() else None


def select(linear, x):
	from sglang.srt.layers.quantization.unquant import get_bf16_gemm_backend

	return None if not get_bf16_gemm_backend().is_auto() or _OP is None else _select(get_parallel().attn_tp_group, _OP.width, x)
