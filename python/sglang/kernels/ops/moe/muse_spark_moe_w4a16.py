# Hopper routed experts of an NVFP4 MoE layer in one launch for up to 1,024 tokens.
from __future__ import annotations
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
MAX_TOKENS = 1024
SCRATCH_TOKENS = 512
HELP_MAX_TOKENS = 1024
HELP_SKIP_TOKENS = (257, 384)
NUM_LOCAL_EXPERTS = 32
HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 4096
TOP_K = 8
_NUM_COUNTERS = 64 + 1024
@cache_once
def _module():
	from sglang.srt.environ import envs
	pair = int(envs.SGLANG_MUSE_SPARK_EP_HELP_PAIR_PLAN.get())
	return load_jit("muse_spark_moe_w4a16_sm90", *(() if pair else ("plan0",)), cuda_files=["moe/muse_spark_moe_w4a16_sm90.cuh"], cuda_wrappers=[("prepare_kernels", "sglang::MuseSparkMoeW4A16Sm90::prepare_kernels"), ("run", "sglang::MuseSparkMoeW4A16Sm90::run")], extra_cuda_cflags=["-O3", "--ftz=true", f"-DSGL_MUSE_P7_PAIR_PLAN={pair}"])
_FAILURE: list = []
def compile_module():
	if _FAILURE: raise _FAILURE[0]
	try: _module().prepare_kernels()
	except Exception as err:
		_FAILURE.append(err)
		raise
def shapes_supported(*, num_local_experts, hidden_size, intermediate_size, top_k):
	return (num_local_experts, hidden_size, intermediate_size, top_k) == (NUM_LOCAL_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE, TOP_K,)
_E2M1_BITS = ((15, 31, 18, 2, 21, 5, 1, 17), (8, 24, 11, 27, 14, 30, 0, 16), (7, 23, 10, 26, 13, 29, 4, 20), (6, 22, 9, 25, 12, 28, 3, 19),)
@cache_once
def _repack_tables(device):
	word = torch.zeros(8, 16, dtype=torch.int64)
	nib = torch.arange(16)
	for el in range(8):
		for f, bits in enumerate(_E2M1_BITS): word[el] |= (nib >> 3 - f & 1) << bits[el]
	word = torch.where(word >= 1 << 31, word - (1 << 32), word).to(torch.int32)
	m = torch.arange(128)
	f = (m.to(torch.uint8).view(torch.float8_e4m3fn).float().view(torch.int32) >> 20) - 896
	scale = torch.where(m >= 8, m + 0x40, torch.where(m > 0, f, 0x48)).to(torch.uint8)
	return word.to(device), scale.to(device)
def _repack_expert(out, weight, s, down):
	word_of, scale_of = _repack_tables(weight.device)
	rows, nu = weight.shape[0], weight.shape[0] // 32
	x = torch.stack((weight & 15, weight >> 4), -1).view(rows, 256, 16)
	x = x * (s & 0x7F != 0).unsqueeze(-1)
	if down:
		x = x.view(nu // 8, 8, 2, 2, 8, 32, 2, 4, 2, 4, 2)
		x = x.permute(0, 5, 1, 6, 2, 4, 9, 7, 8, 3, 10)
		s = s.view(nu // 8, 8, 2, 2, 8, 32, 4, 2).permute(0, 5, 1, 2, 4, 6, 3, 7)
	else:
		x = x.view(2, nu // 8, 8, 2, 8, 32, 2, 4, 2, 4, 2)
		x = x.permute(1, 5, 2, 6, 0, 4, 9, 7, 8, 3, 10)
		s = s.view(2, nu // 8, 8, 2, 8, 32, 4, 2).permute(1, 5, 2, 0, 4, 6, 3, 7)
	x = x.reshape(-1, 8).int()
	w = word_of[0][x[:, 0]]
	for el in range(1, 8): w |= word_of[el][x[:, el]]
	out[..., :2048] = w.view(nu // 8, 32, 8, 512).view(torch.uint8)
	out[..., 2048:] = scale_of[s.reshape(-1).int() & 0x7F].view(nu // 8, 32, 8, 256)
def repack(weight, scale, *, down):
	num_experts, rows = weight.shape[0], weight.shape[1]
	sf = scale.contiguous().view(torch.uint8)
	if bool((sf & 0x80).any()) or bool((sf & 0x7F == 0x7F).any()):
		raise ValueError("NVFP4 group scales must be non-negative and finite")
	out = torch.empty((num_experts, rows // 256, 32, 8, 2304), dtype=torch.uint8, device=weight.device)
	for e in range(num_experts): _repack_expert(out[e], weight[e], sf[e], down)
	torch.cuda.empty_cache()
	return out
def _work(tokens, device):
	rows = tokens * TOP_K
	return (torch.empty((rows, INTERMEDIATE_SIZE), dtype=torch.bfloat16, device=device), torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=device), torch.empty((rows, HIDDEN_SIZE // 32), dtype=torch.float32, device=device),)
class _Scratch:
	def __init__(self, device):
		self.num_ctas = torch.cuda.get_device_properties(device).multi_processor_count
		self.inter, self.z, self.sq = _work(SCRATCH_TOKENS, device)
		self.ctr = torch.zeros(_NUM_COUNTERS, dtype=torch.int32, device=device)
		self.ctr[0] = self.num_ctas
@cache_once
def scratch(device_index):
	return _Scratch(torch.device("cuda", device_index))
def experts(*, hidden_states, topk_ids, expert_map, topk_weights, w13, w2, w13_global_scale, w2_global_scale, norm_weight, eps, ep_help=None):
	m = hidden_states.shape[0]
	h = ep_help if not HELP_SKIP_TOKENS[0] <= m <= HELP_SKIP_TOKENS[1] else None
	tables = h.tables[: 2 * h.num_experts + h.world * h.slots] if h else None
	rep = (tables, h.plan_out, *h.tensors[::2], *h.tensors[1::2], h.rank, h.world, h.slots) if h else None
	buf = scratch(hidden_states.device.index or 0)
	out = torch.empty_like(hidden_states)
	inter, z, sq = (buf.inter, buf.z, buf.sq) if m <= SCRATCH_TOKENS else _work(m, out.device)
	_module().run(hidden_states, topk_ids, expert_map, topk_weights, w13, w2, w13_global_scale, w2_global_scale, norm_weight, *(rep or (None, buf.ctr, w13, w2, w13_global_scale, w2_global_scale, 0, 1, 1)), inter, z, sq, buf.ctr, out, eps, buf.num_ctas)
	return out
