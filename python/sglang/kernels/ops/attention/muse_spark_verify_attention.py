# Muse Spark verify attention on Hopper (CUDA JIT)
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
VERIFY_TOKENS, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 8, 16, 2, 64
NORM_EPS = 1e-5
def plan_verify_attention(batch, width, num_sms, window):
	gp = 2 * num_sms if 2 * num_sms <= 48 * batch else num_sms
	if window:
		width = min(width, window)
		gp = min(16, max(1, num_sms // batch)) * batch
	if batch > 128 or gp < batch or batch * width < 64 * gp: return None
	return gp
@cache_once
def available():
	try:
		return load_jit("muse_spark_verify_attention", cuda_files=["muse_spark/verify_attention.cuh"], cuda_wrappers=[("run", "sglang::MuseSparkVerifyAttention::run")], extra_cuda_cflags=["-O3"])
	except Exception: return None
@cache_once
def _scratch(device):
	sms = torch.cuda.get_device_properties(device).multi_processor_count
	f32 = dict(dtype=torch.float32, device=device)
	return sms, torch.empty(4 * sms * 64 * 64, **f32), torch.empty(4 * sms * 64 * 2, **f32)
def tree_masks(device):
	d = torch.device(device)
	return _tree_masks(torch.cuda.current_device() if d.index is None else d.index)
@cache_once
def _tree_masks(i):
	r = torch.arange(VERIFY_TOKENS, device=torch.device("cuda", i))
	return ((2 << r) - 1).to(torch.uint8).repeat(128, 1), r.to(torch.int8).repeat(128, 1)
def fixed_slice_keys(batch, gp, window, max_context):
	if batch != 1 or max_context <= 0: return 0
	cap = min(max_context, window + VERIFY_TOKENS) if window else max_context
	return 64 * -(-cap // (64 * gp))
def verify_attention(*, q8, qkv, cache_seqlens, page_table, k_cache, v_cache, sm_scale, window, max_context=0):
	sms, part_o, part_ml = _scratch(q8.device)
	gp = plan_verify_attention(cache_seqlens.shape[0], page_table.shape[1], sms, window)
	if gp is None: return None
	wfix = fixed_slice_keys(cache_seqlens.shape[0], gp, window, max_context)
	out = qkv.new_empty(qkv.shape[0], NUM_Q_HEADS * HEAD_DIM)
	available().run(qkv, q8, cache_seqlens, page_table, k_cache, v_cache, out, part_o, part_ml, gp, window, sm_scale, wfix, *tree_masks(q8.device))
	return out
