"""Eligibility, compilation and launch of the SM90 CuTe verify attention (``muse_spark_verify_attn_cutedsl``).

``verify_attn_or_none`` takes FA3's ``flash_attn_with_kvcache`` arguments for one paged FP8 attention call and
returns the output, or None when the call is not the shape the kernel serves (FA3 then runs as before):
SM90, FP8 e4m3 query and KV cache without descales, page size 1, 2 KV heads x 8 query heads of dimension 64,
8 query tokens per request (``max_seqlen_q`` = 8 and ``q`` holding exactly 8 per request), causal, no softcap,
no window or a left-only window, at most 256 requests. Measured gate (H200): only from
``SGLANG_MUSE_SPARK_CUTE_VERIFY_ATTN_MIN_BS`` requests (default 16) and, unless
``SGLANG_MUSE_SPARK_CUTE_VERIFY_ATTN_WINDOW``, only on full-attention layers; FA3 is faster elsewhere.
The grid is one CTA per SM whatever the lengths, so a captured CUDA graph replays it unchanged.
Switches read at every call (so at graph capture too).
"""

from __future__ import annotations

import logging
import math
from functools import cache
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_SOURCE = Path(__file__).with_name("muse_spark_verify_attn_cutedsl.py")
_Q_LEN, _HEADS, _KV_HEADS, _HEAD_DIM, _MAX_BATCH = 8, 16, 2, 64, 256
# The served variant of the kernel (VerifyAttnSm90 options): 4 stages, coupled warpgroups (the configuration measured
# correct on an H200). work/out_fa/fa_test.py --variants times the others.
VARIANT = (("stages", 4), ("decouple", False), ("vtx", 1))
_broken: set = set()  # compile keys whose build failed once: FA3 from then on


def switches() -> tuple[bool, int, bool]:
    """(on, smallest batch served, window layers served), read at every call (so at graph capture too)."""
    from sglang.srt.environ import envs

    return (
        bool(envs.SGLANG_MUSE_SPARK_CUTE_VERIFY_ATTN.get()),
        int(envs.SGLANG_MUSE_SPARK_CUTE_VERIFY_ATTN_MIN_BS.get()),
        bool(envs.SGLANG_MUSE_SPARK_CUTE_VERIFY_ATTN_WINDOW.get()),
    )


@cache
def _device_info(index: int) -> tuple[bool, int]:
    props = torch.cuda.get_device_properties(index)
    return (props.major, props.minor) == (9, 0), props.multi_processor_count


def _paged_fp8(cache_tensor: torch.Tensor) -> bool:
    """[slots, 1, 2, 64] (page size 1) or [slots, 2, 64], FP8 e4m3, contiguous."""
    shape = tuple(cache_tensor.shape)
    return (
        cache_tensor.dtype == torch.float8_e4m3fn
        and cache_tensor.is_contiguous()
        and shape[-2:] == (_KV_HEADS, _HEAD_DIM)
        and (cache_tensor.dim() == 3 or (cache_tensor.dim() == 4 and shape[1] == 1))
    )


def ineligible(q, k_cache, v_cache, page_table, cache_seqlens, max_seqlen_q, causal, window_size, softcap,
               k_descale, v_descale, out) -> Optional[str]:  # fmt: skip
    """Why this call is not served (a short reason), or None."""
    on, min_batch, window_on = switches()
    if not on:
        return "switch off"
    if cache_seqlens.shape[0] < min_batch:
        return "batch below SGLANG_MUSE_SPARK_CUTE_VERIFY_ATTN_MIN_BS (FA3 faster)"
    if window_size[0] >= 0 and not window_on:
        return "window layer (SGLANG_MUSE_SPARK_CUTE_VERIFY_ATTN_WINDOW off: FA3 faster)"
    if not q.is_cuda or not _device_info(q.device.index or 0)[0]:
        return "not SM90"
    if q.dtype != torch.float8_e4m3fn or not _paged_fp8(k_cache) or not _paged_fp8(v_cache):
        return "not an FP8 e4m3 query and page-size-1 FP8 cache with 2 KV heads of 64"
    if k_descale is not None or v_descale is not None or softcap or not causal:
        return "descale, softcap or non-causal"
    left, right = window_size
    if not ((left, right) == (-1, -1) or (left >= 0 and right == 0)):
        return "window"
    batch = cache_seqlens.shape[0]
    if max_seqlen_q != _Q_LEN or not 1 <= batch <= _MAX_BATCH or tuple(q.shape) != (batch * _Q_LEN, _HEADS, _HEAD_DIM):
        return "not 8 query tokens per request, 16 heads of 64"
    if not q.is_contiguous() or cache_seqlens.dtype != torch.int32 or not cache_seqlens.is_contiguous():
        return "layout"
    if page_table.dtype != torch.int32 or page_table.dim() != 2 or page_table.shape[0] != batch or page_table.stride(1) != 1:
        return "page table"
    if out is not None and (out.dtype != torch.bfloat16 or not out.is_contiguous() or out.shape != q.shape):
        return "out"
    return None


def verify_attn_or_none(q, k_cache, v_cache, page_table, cache_seqlens, *, max_seqlen_q, softmax_scale, causal,
                        window_size=(-1, -1), softcap=0.0, k_descale=None, v_descale=None, out=None):  # fmt: skip
    """The attention output ([tokens, 16, 64] BF16), or None to leave the call to FA3. Never synchronizes."""
    if ineligible(q, k_cache, v_cache, page_table, cache_seqlens, max_seqlen_q, causal, window_size, softcap,
                  k_descale, v_descale, out) is not None:  # fmt: skip
        return None
    window = window_size[0] >= 0
    try:
        fn = _compiled(window, _use_pdl())
    except Exception as error:  # a kernel that does not build must not cost the step: FA3 instead
        if window not in _broken:
            _broken.add(window)
            logger.warning("CuTe verify attention (window=%s) unavailable, using FA3: %s", window, error)
        return None
    if fn is None:
        return None
    return launch(fn, q, k_cache, v_cache, page_table, cache_seqlens, softmax_scale, window_size[0], out)


def launch(fn, q, k_cache, v_cache, page_table, cache_seqlens, softmax_scale, window_left, out=None, num_ctas=None):
    """Run a compiled variant (``_compiled`` / ``build``) on an eligible call: one CTA per SM (``num_ctas``: tests
    only), then the combine."""
    batch = cache_seqlens.shape[0]
    num_ctas = num_ctas or _device_info(q.device.index or 0)[1]
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    rows = (num_ctas + batch) * _KV_HEADS * 64  # partial slot (cta + request) x the 128 rows of a request
    partials = torch.empty((rows, _HEAD_DIM), dtype=torch.float32, device=q.device)
    lse = torch.empty((rows,), dtype=torch.float32, device=q.device)
    fn(
        q.view(batch * _Q_LEN, _HEADS * _HEAD_DIM).view(torch.uint8),
        k_cache.view(-1, _KV_HEADS * _HEAD_DIM).view(torch.uint8),
        v_cache.view(-1, _KV_HEADS * _HEAD_DIM).view(torch.uint8),
        page_table,
        cache_seqlens,
        out.view(batch * _Q_LEN, _HEADS * _HEAD_DIM),
        partials,
        lse,
        float(softmax_scale) * math.log2(math.e),
        int(window_left),
        num_ctas,
    )
    return out


def _use_pdl() -> bool:
    from sglang.kernels.jit.utils import is_arch_support_pdl

    return bool(is_arch_support_pdl())


@cache
def _jit_cache():
    from sglang.kernels.jit.cute_aot_cache import get_jit_cache

    # Both files: the kernel and the fake-tensor signature `build` compiles it with.
    return get_jit_cache("muse_spark_verify_attn", source_paths=(str(_SOURCE), __file__), enable_tvm_ffi=True)


@cache
def _compiled(window: bool, use_pdl: bool):
    if window in _broken:
        return None
    key = ("verify", window, use_pdl, VARIANT)
    try:
        jit_cache = _jit_cache()
        if key not in jit_cache:
            jit_cache[key] = build(window, use_pdl)
        return jit_cache[key]
    except Exception as error:  # a broken persistent cache must not cost the kernel
        logger.warning("CuTe verify attention: persistent JIT cache unavailable (%s); compiling in process", error)
        return build(window, use_pdl)


def build(window: bool, use_pdl: bool, p_offset: Optional[float] = None, variant=None):
    """Compile one variant for sm_90a with fake tensors (no CUDA context needed)."""
    import cutlass
    import cutlass.cute as cute

    from sglang.kernels.ops.attention.muse_spark_verify_attn_cutedsl import P_MAX_OFFSET, VerifyAttnSm90

    def fake(dtype, *shape, align=16):
        return cute.runtime.make_fake_compact_tensor(
            dtype, shape, stride_order=tuple(range(len(shape) - 1, -1, -1)), assumed_align=align
        )

    batch = cute.sym_int()
    page_table = cute.runtime.make_fake_tensor(
        cutlass.Int32, (batch, cute.sym_int()), (cute.sym_int64(), 1), assumed_align=4
    )
    options = dict(VARIANT if variant is None else variant)
    kernel = VerifyAttnSm90(window, use_pdl, p_offset=P_MAX_OFFSET if p_offset is None else p_offset, **options)
    return cute.compile(
        kernel,
        fake(cutlass.Uint8, cute.sym_int(), _HEADS * _HEAD_DIM),
        fake(cutlass.Uint8, cute.sym_int(), _KV_HEADS * _HEAD_DIM),
        fake(cutlass.Uint8, cute.sym_int(), _KV_HEADS * _HEAD_DIM),
        page_table,
        fake(cutlass.Int32, batch, align=4),
        fake(cutlass.BFloat16, cute.sym_int(), _HEADS * _HEAD_DIM),
        fake(cutlass.Float32, cute.sym_int(), _HEAD_DIM),
        fake(cutlass.Float32, cute.sym_int(), align=4),
        cutlass.Float32(1.0),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
