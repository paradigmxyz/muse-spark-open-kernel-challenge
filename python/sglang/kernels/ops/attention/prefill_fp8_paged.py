from typing import List, Optional

import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, load_jit
from sglang.srt.utils import is_cuda

DECODE_MAX_Q_LEN = 8


@cache_once
def prefill_fp8_module():
    return load_jit(
        "prefill_fp8_paged", cuda_files=["attention/prefill_fp8_paged.cuh"],
        cuda_wrappers=[("run", "host::prefill_fp8::run"), ("run_decode", "host::prefill_fp8::run_decode")],
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"])


@cache_once
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@cache_once
def prefill_fp8_decode_supported(device_index: int, num_q_heads: int, num_kv_heads: int, head_dim: int) -> bool:
    return (
        is_cuda() and torch.cuda.get_device_capability(device_index) == (9, 0)
        and (num_q_heads, num_kv_heads, head_dim) == (16, 2, 64))


_decode_workspaces: dict = {}


def reserve_decode_workspace(device: torch.device, max_batch: int) -> None:
    sms = _sm_count(device.index)
    size = (sms + max_batch) * 128 * (64 * 4 + 8)
    _decode_workspaces[device.index] = torch.empty(size, dtype=torch.uint8, device=device)


def prefill_fp8_decode(
    q, k_cache, v_cache, page_table, seqlens, cu_seqlens_q, max_seqlen_q: int, softmax_scale: float,
    window_left: int, out: torch.Tensor, gate=None, gate_eps: float = 0.0, gate_tokens: int = 0) -> torch.Tensor:
    prefill_fp8_module().run_decode(
        q, k_cache, v_cache, page_table, seqlens, cu_seqlens_q, out, _decode_workspaces[q.device.index],
        int(max_seqlen_q), float(softmax_scale), int(window_left), gate, float(gate_eps), int(gate_tokens))
    return out


def _fa3_split_floor(tiles: int, keys: int, sms: int) -> int:
    blocks = -(-keys // 128)
    if tiles >= 0.8 * sms or blocks <= 4:
        return 1
    eff = [tiles * k / sms / -(-tiles * k // sms) for k in range(1, min(128, sms, blocks) + 1)]
    return next(k for k, e in enumerate(eff, 1) if e >= 0.85 * max(eff))


def _splits(extend_lens: Optional[List[int]], max_keys: int, window_left: int, kv_heads: int, keys=None) -> int:
    if not extend_lens:
        return 1
    tiles, sms = sum((x + 23) // 24 for x in extend_lens) * kv_heads, _sm_count(torch.cuda.current_device())
    if window_left >= 0:
        bound = window_left + 1 + max(extend_lens)
        max_keys = min(max_keys, bound) if max_keys > 0 else bound
    rows = sum(extend_lens) * 8 * kv_heads
    fa3_tiles = -(-sum(extend_lens) * 8 // (64 if max(extend_lens) <= 8 else 192)) * kv_heads
    floor = min(_fa3_split_floor(fa3_tiles, max_keys, sms), max(1, (1 << 19) // rows))
    if window_left >= 0:
        return floor
    if max(extend_lens) >= 2048:
        pre = -1 if keys is None else min(k - e for k, e in zip(keys.tolist(), extend_lens))
        if pre < 4 * max(extend_lens) or 2 * pre < max_keys:
            return floor
    over = 17 / 16 if max(extend_lens) >= 2048 else 1
    counts = [k for k in (floor, 2, 3, 4, 6, 8) if k == floor or (k > floor and k * rows <= 1 << 19)]
    return min(counts, key=lambda k: (-(-tiles * k // sms) / k * (over if k > floor else 1), k))


def prefill_fp8_paged(
    q, k_cache, v_cache, page_table, seqlens, cu_seqlens_q, max_seqlen_q: int, softmax_scale: float,
    window_left: int, out: Optional[torch.Tensor] = None, extend_lens: Optional[List[int]] = None, max_keys: int = 0,
    keys: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    part_o = part_ml = out
    splits = _splits(extend_lens, max_keys, window_left, k_cache.shape[1], keys)
    if splits > 1:
        part_o = torch.empty(splits, *q.shape, dtype=torch.float32, device=q.device)
        part_ml = torch.empty(splits, *q.shape[:2], 2, dtype=torch.float32, device=q.device)
    prefill_fp8_module().run(
        q, k_cache, v_cache, page_table, seqlens, cu_seqlens_q, out, part_o, part_ml,
        int(max_seqlen_q), float(softmax_scale), int(window_left), int(splits))
    return out
