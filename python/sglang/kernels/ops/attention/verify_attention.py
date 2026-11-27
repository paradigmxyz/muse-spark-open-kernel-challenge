import struct
import torch
import triton
import triton.language as tl
from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args
Q_LEN = 8
HEAD_DIM = 64
MAX_BATCH = 128
_CTAS_PER_SM = 2
TREE_CHAIN = tuple((2 << i) - 1 for i in range(Q_LEN))
@cache_once
def _jit_module(use_pdl):
    args = make_cpp_args(use_pdl)
    return load_jit("verify_attention", *args, cuda_files=["attention/verify_attention.cuh"], cuda_wrappers=[("run", f"VerifyAttention<{args}>::run")],
        extra_cuda_cflags=["--use_fast_math"])
@cache_once
def _workspace(device):
    max_ctas = _CTAS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count
    rows = max_ctas * 128
    mid_o = torch.empty(rows * (HEAD_DIM + 1) + 2 * MAX_BATCH, dtype=torch.float32, device=device)
    mid_lse = mid_o[rows * HEAD_DIM :]
    return max_ctas, mid_o, mid_lse, mid_lse[rows:].view(torch.int32), torch.ones(1, dtype=torch.float32, device=device)
@triton.jit
def _merge_splits_kernel(MID_O, MID_LSE, PLAN, OUT, num_q_heads, ctas, Q_LEN: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr, USE_PDL: tl.constexpr):
    tok = tl.program_id(0)
    head = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    req = tok // Q_LEN
    first = tl.load(PLAN + 2 * req)
    count = tl.load(PLAN + 2 * req + 1)
    row0 = ((head // 16) * ctas + first) * 128 + (head % 16) * Q_LEN + tok % Q_LEN
    sp = tl.arange(0, CHUNK)
    cols = tl.arange(0, D)
    top = tl.full([], float("-inf"), tl.float32)
    for c in range(0, count, CHUNK):
        lse = tl.load(MID_LSE + row0 + (c + sp) * 128, mask=c + sp < count, other=float("-inf"))
        top = tl.maximum(top, tl.max(lse, 0))
    acc = tl.zeros([D], tl.float32)
    weight = tl.full([], 0.0, tl.float32)
    for c in range(0, count, CHUNK):
        valid = c + sp < count
        rows = row0 + (c + sp) * 128
        w = tl.exp2(tl.load(MID_LSE + rows, mask=valid, other=float("-inf")) - top)
        part = tl.load(MID_O + rows[:, None] * D + cols[None, :], mask=valid[:, None], other=0.0)
        acc += tl.sum(w[:, None] * part, 0)
        weight += tl.sum(w, 0)
    tl.store(OUT + (tok * num_q_heads + head) * D + cols, tl.div_rn(acc, weight).to(tl.bfloat16))
def verify_attention_supported(q, k_cache, page_size, q_len):
    if (not (q.is_cuda and torch.cuda.get_device_capability(q.device) == (9, 0))
        or q.dtype != torch.float8_e4m3fn or k_cache.dtype != torch.float8_e4m3fn or q.dim() != 3 or k_cache.dim() != 4):
        return False
    hq, hkv = q.shape[1], k_cache.shape[2]
    if (q.shape[2] != HEAD_DIM or k_cache.shape[3] != HEAD_DIM or hkv == 0 or hkv % 2 or hq % hkv
        or q_len != Q_LEN or (hq // hkv) * q_len != 64 or page_size < 1 or page_size & (page_size - 1)):
        return False
    batch = q.shape[0] // q_len
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    return k_cache.is_contiguous() and q.shape[0] % q_len == 0 and 1 <= batch <= MAX_BATCH and batch * (hkv // 2) <= _CTAS_PER_SM * sms
def verify_attention(
    q, k_cache, v_cache, page_table, cache_seqlens, softmax_scale, k_scale, v_scale, out, window_left,
    early_gather=False, tree_mask=None
):
    batch, hq, hkv = cache_seqlens.shape[0], q.shape[1], k_cache.shape[2]
    max_ctas, mid_o, mid_lse, plan, one = _workspace(q.device)
    max_kv_len = page_table.shape[1] * k_cache.shape[1]
    if window_left >= 0:
        max_kv_len = min(max_kv_len, window_left + Q_LEN)
    ctas = max(batch, min(max_ctas // (hkv // 2), batch * min(triton.cdiv(max(max_kv_len, 1), 128), 80)))
    use_pdl = is_arch_support_pdl()
    _jit_module(use_pdl).run(q, k_cache, v_cache, page_table, cache_seqlens, one if k_scale is None else k_scale.reshape(1),
        one if v_scale is None else v_scale.reshape(1), mid_o, mid_lse, plan, struct.unpack("f", struct.pack("f", softmax_scale))[0] * 1.4426950408889634, ctas,
        window_left, int(early_gather), tree_mask)
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    _merge_splits_kernel[(q.shape[0], hq)](mid_o, mid_lse, plan, out, hq, ctas, Q_LEN=Q_LEN, D=HEAD_DIM, CHUNK=16, USE_PDL=use_pdl, num_warps=1,
        launch_pdl=use_pdl)
    return out
