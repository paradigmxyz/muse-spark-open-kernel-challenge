"""FA3's paged target-verify call on SM90 in two launches; the shape it serves and its
numerics against FA3's are at the top of csrc/muse_spark/verify_attention.cuh."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_MAX_ROWS = 32  # checked and timed at 1-32 rows on H200 only; sizes the scratch
_TOKENS = 8  # per row: x 8 query heads per KV head = the 64 rows of a wgmma operand
_KV_SHAPE = (1, 2, 64)  # page size 1 (a page-table entry per key), 2 KV heads of 64


@cache_once
def _jit_module():
    return load_jit(
        "muse_spark_verify_attention",
        cuda_files=["muse_spark/verify_attention.cuh"],
        cuda_wrappers=[("run", "verify_attention")],
    )


@cache_once
def _partials(device: torch.device) -> torch.Tensor:
    # Scratch of the device: [2 blocks per SM + rows, 2 heads, 64 queries, 68].
    blocks = 2 * torch.cuda.get_device_properties(device).multi_processor_count
    return torch.empty((blocks + _MAX_ROWS) * 8704, device=device)


def verify_attention_rows(num_sms: int) -> range:
    """Verify batch sizes for the kernel on SM90 with ``num_sms`` SMs; none for 0."""
    # A captured graph bakes the choice per batch bucket: it cannot follow key lengths.
    # Measured on H200, 80-120K keys per row: up to a row per 40 SMs FA3 is as fast.
    # FA3 -> this kernel, 32-row batches (a quarter of them 9-key rows): 5K keys 28.8 -> 39.8 us
    # per call, 33K 151.1 -> 96.9.
    return range(num_sms // 40 + 1, _MAX_ROWS + 1 if num_sms else 0)


def verify_attention_supported(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    q_len: int,
) -> bool:
    return (
        q_len == _TOKENS
        and q.dtype == k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and q.numel() == seq_lens.shape[0] * _TOKENS * 1024
        and k_cache.shape[1:] == v_cache.shape[1:] == _KV_SHAPE
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and q.device == k_cache.device == v_cache.device
        # The kernel loads and copies 16 bytes at a time; its launcher checks again.
        and (q.data_ptr() | k_cache.data_ptr() | v_cache.data_ptr()) % 16 == 0
    )


def verify_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """``out[rows * 8, 16, 64]`` (bf16) for e4m3 ``q`` and caches ``[slots, 1, 2, 64]``;
    ``page_table[rows, keys]`` and ``seq_lens`` (int32) include a row's 8 new keys."""
    if out is None:
        out = torch.empty((q.shape[0], 16, 64), dtype=torch.bfloat16, device=q.device)
    _jit_module().run(
        q.contiguous().view(torch.uint8).view(-1, 1024),
        k_cache.view(torch.uint8).view(-1, 128),
        v_cache.view(torch.uint8).view(-1, 128),
        page_table,
        seq_lens,
        _partials(q.device),
        out.view(-1, 1024),
        scale,
    )
    return out
