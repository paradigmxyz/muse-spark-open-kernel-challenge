import functools
import os
import torch
HEAD_DIM = 64
Q_HEADS = 16
KV_HEADS = 2
MIN_Q_LEN = 512
MIN_Q_LEN_WINDOWED = 4096
CTA_ROWS = 24
def supported(device):
    return torch.cuda.is_available() and torch.cuda.get_device_capability(device) == (9, 0)
@functools.cache
def load_ext():
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery
    return load_extension_with_recovery(
        name="fp8_prefill_sm90",
        sources=[os.path.dirname(os.path.abspath(__file__)) + "/../../jit/csrc/attention/fp8_prefill_sm90.cu"],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"],
        extra_cflags=["-O3"],
    )
@functools.cache
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count
def num_key_splits(q_len, keys_per_cta, num_sms):
    ctas = 2 * -(-q_len // CTA_ROWS)
    if ctas >= 4 * num_sms:
        return 1
    tiles = -(-keys_per_cta // 128)
    def efficiency(n):
        return ctas * n / (-(-ctas * n // num_sms) * num_sms)
    best, best_eff = 1, efficiency(1)
    for n in range(2, 5):
        if tiles < 16 * n:
            break
        if efficiency(n) > 1.05 * best_eff:
            best, best_eff = n, efficiency(n)
    return best
def leading_long_requests(q_lens, min_q_len=MIN_Q_LEN):
    n = 0
    while n < len(q_lens) and q_lens[n] >= min_q_len:
        n += 1
    return n
def fp8_prefill_attention(
    q, k_cache, v_cache, page_table, prefix_len, max_len, window, k_scale, v_scale, softmax_scale, out, first_row=0
):
    ext = load_ext()
    L = q.shape[0]
    keys = min(window + CTA_ROWS - 1, max_len) if window else max_len - L // 2
    nsplit = num_key_splits(L, keys, _num_sms(q.device.index))
    first_row = first_row - first_row % CTA_ROWS if nsplit == 1 else 0
    result = out
    if first_row:
        q, out = q[first_row:], out[first_row:]
        prefix_len = prefix_len + first_row
        L -= first_row
    span = min(window - 1 + L, max_len) if window else max_len
    capblks = ((span + 255) & ~255) // 128
    kvt = torch.empty((2 * capblks, 16384), dtype=torch.uint8, device=q.device)
    lens = torch.empty_like(prefix_len)
    part = torch.empty(nsplit * L * Q_HEADS * (HEAD_DIM + 2) if nsplit > 1 else 0, dtype=torch.float32, device=q.device)
    ext.gather_kv(
        k_cache.view(torch.uint8), v_cache.view(torch.uint8), kvt, page_table, prefix_len, lens,
        k_cache.shape[1].bit_length() - 1, capblks, L, window, max_len,
    )
    ext.fp8_prefill_attention(
        q.view(torch.uint8), kvt, out, lens, k_scale, v_scale, softmax_scale * 1.4426950408889634, L, capblks, window,
        nsplit,
        part,
    )
    return result
