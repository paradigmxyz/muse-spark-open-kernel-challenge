"""FP8 prefill / extend attention for Muse Spark Open's full-attention layers over SGLang's paged FP8 KV cache, in
place of FA3 inside FlashAttentionBackend.forward_extend for pure EXTEND batches (prefill chunks, cached-prefix
extends, ragged batches).

PORTED CODE. prefill_attn.cu is the attention part of rohanarun/Auto-research-agent
benchmarks/data/candidates/gemini-3.8-flash-opencode/kernel-muse_prefill_layer/submission.py @
018b7a102348ea3b73701e8be52d24f82d8c91ee. Copyright (c) 2026 Rohan Arun, MIT License (the full text is in moe_grouped.cu
of this patch). That file includes code from vjeux/okc-2026 (Apache License, Version 2.0,
http://www.apache.org/licenses/LICENSE-2.0).

The kernel: K / V staged from the paged cache into 128-key tiles; per CTA 24 query tokens x the 8 query heads of one
KV head, one producer warpgroup and three consumer warpgroups (FP8 wgmma, fp32 accumulation, exact running maxima,
P rounded to e4m3 at FA3's 2^8 offset); key splits merge fp32 partials.
MODIFIED by kenryu42 (Nov 2026): ragged batches (cu_seqlens_q; FA3's cache_seqlens), output O / l rounded to BF16
(FA3's output grid), the split merge reads partials with ld.global.cg after the PDL wait, the softmax denominator is
FA3's (an fp32 sum of the unrounded P per row, quad-reduced at the end, inverted as 1 / l) instead of a ones row of V
in the FP8 tensor-core accumulator, the softmax scale is FA3's float(float(scale) * log2(e)), only the shipped
variant is kept (comments and dead code removed), new launchers check every CUDA call. Queries are FA3's own
(prepare_paged_mha_query); the cache bytes are stock's.
"""

import logging
import struct
import threading

import torch

from sglang.srt.layers.muse_spark.muse_spark_hopper import (
    hopper_enabled,
    hopper_unsupported,
)

PF_FLAGS = [
    "-O3",
    "-gencode=arch=compute_90a,code=sm_90a",
    "-std=c++20",
    "--use_fast_math",
    "-Xcompiler",
    "-fvisibility=hidden",
]
PF_SMEM = 1024 + 1024 + 4096 * 3 + 4 * (8192 + 64 * 128)
LOG2E = 1.4426950408889634
HOPPER_PFA_MIN_KEYS = 2560
HOPPER_PFA_MIN_Q = 384
HOPPER_PFA_MAX_STAGE = 1 << 30
_PF = {"mod": None, "thread": None, "err": None, "skips": {}, "nsm": 0}
_pf_logger = logging.getLogger(__name__)


def _pf_build(device):
    try:
        torch.cuda.set_device(device)  # a new thread starts on device 0
        from sglang.kernels.jit.utils import KERNEL_PATH
        from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

        src = KERNEL_PATH / "csrc" / "muse_spark_hopper"
        mod = load_extension_with_recovery(
            name="muse_spark_hopper_prefill_attn",
            sources=[str(src / "prefill_attn.cu"), str(src / "prefill_attn.cpp")],
            extra_cuda_cflags=PF_FLAGS,
        )
        mod.pf_init(PF_SMEM)
        at = list(mod.pf_attrs())
        # setmaxnreg 24 / 160 needs a launch pool of 128 regs x 512 threads
        if at[1] or at[3] or at[5] or at[0] != 128:
            raise RuntimeError(
                f"Muse Spark Hopper prefill attention: local memory or attn regs != 128; (regs, local) x 3 = {at}"
            )
        _PF["mod"] = mod
    except Exception as ex:  # noqa: BLE001 (raised by pf_module)
        _PF["err"] = ex


def hopper_prefill_attn_mark(layer):
    swa = layer.sliding_window_size
    if (swa is not None and swa > -1) or not hopper_enabled(
        "PFA", hopper_unsupported()
    ):
        return False
    if _PF["thread"] is None:
        _PF["thread"] = threading.Thread(
            target=_pf_build, args=(torch.cuda.current_device(),), daemon=True
        )
        _PF["thread"].start()
    return True


def pf_module():
    if _PF["mod"] is None:
        if _PF["thread"] is None:
            _pf_build(torch.cuda.current_device())
        else:
            _PF["thread"].join()
        if _PF["err"] is not None:
            raise RuntimeError(
                "Muse Spark Hopper prefill attention: the prefill attention module did not build"
            ) from _PF["err"]
    return _PF["mod"]


def pf_splits(work, keys, nsm):
    if work >= 2 * nsm:
        return 1
    nmax = max(1, min(16, (keys // 128) // 8))
    best = None
    for ns in range(1, nmax + 1):
        cost = -(-work * ns // nsm) / ns + (0.02 if ns > 1 else 0.0)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, ns)
    return best[1]


def pf_attention(
    q8,
    k_cache,
    v_cache,
    page_table,
    seq_lens,
    cu_q,
    lens,
    c,
    v_scale=1.0,
    window=0,
    out=None,
    nsplit=None,
):
    mod = pf_module()
    T, B = q8.shape[0], len(lens)
    dev = q8.device
    if not _PF["nsm"]:
        _PF["nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count
    width = page_table.shape[1]
    ntk = -(-width // 128)
    kt = torch.empty((B, 2, ntk, 128 * 64), dtype=torch.uint8, device=dev)
    vt = torch.empty((B, 2, ntk, 64 * 128), dtype=torch.uint8, device=dev)
    mod.pf_prep(k_cache, v_cache, page_table, seq_lens, cu_q, 1, window, kt, vt)
    if nsplit is None:
        nsplit = pf_splits(sum(-(-n // 24) for n in lens) * 2, width, _PF["nsm"])
    ws = torch.empty(
        (nsplit, T, 16, 66) if nsplit > 1 else (0,), dtype=torch.float32, device=dev
    )
    if out is None:
        out = torch.empty((T, 16, 64), dtype=torch.bfloat16, device=dev)
    mod.pf_attn(
        q8,
        kt,
        vt,
        seq_lens,
        cu_q,
        out,
        max(lens),
        window,
        c,
        v_scale,
        PF_SMEM,
        nsplit,
        ws,
    )
    return out


def _pf_skip(reason):
    _PF["skips"][reason] = _PF["skips"].get(reason, 0) + 1
    if _PF["skips"][reason] == 1:
        _pf_logger.info(
            "Muse Spark Hopper prefill attention: FA3 for an extend (%s)", reason
        )
    return None


def hopper_prefill_attention(
    backend, q, layer, forward_batch, return_lse=False, extras=False
):
    if not getattr(layer, "hopper_prefill_attn", False):
        return None
    if (
        return_lse
        or getattr(forward_batch, "mha_return_lse", False)
        or getattr(forward_batch, "dcp_kv_mask", None) is not None
    ):
        return _pf_skip("lse")
    if (
        extras
        or getattr(backend.forward_metadata, "image_token_ranges", None) is not None
    ):
        return _pf_skip("sinks, rope, bias or image masks")
    if (
        backend.fa_impl_ver != 3
        or backend.use_mla
        or backend.kv_cache_dtype != torch.float8_e4m3fn
        or backend.page_size != 1
        or backend.attn_cp_size != 1
        or getattr(backend, "kv_cache_is_mxfp8", False)
        or backend.kv_index_translator.is_translating
        or backend._kv_shard_pool is not None
        or backend.local_attn_builder is not None
        or getattr(backend, "fa_skip_kv_cache", False)
    ):
        return _pf_skip("backend mode")
    if (
        (layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim, layer.v_head_dim)
        != (16, 2, 64, 64)
        or layer.logit_cap
        or layer.is_cross_attention
        or layer.k_scale is not None
        or layer.v_scale is not None
        or (layer.sliding_window_size is not None and layer.sliding_window_size > -1)
    ):
        return _pf_skip("layer")
    md = backend.forward_metadata
    lens = forward_batch.extend_seq_lens_cpu
    table, seqlens, cu = md.page_table, md.cache_seqlens_int32, md.cu_seqlens_q
    if (
        lens is None
        or len(lens) != seqlens.shape[0]
        or table is None
        or table.dtype != torch.int32
        or not table.is_contiguous()
        or table.dim() != 2
        or table.shape[0] != len(lens)
        or cu.shape[0] != len(lens) + 1
        or q.shape[0] != sum(lens)
    ):
        return _pf_skip("metadata")
    if max(lens) < HOPPER_PFA_MIN_Q or table.shape[1] < HOPPER_PFA_MIN_KEYS:
        return None
    if (
        len(lens) * -(-table.shape[1] // 128) * 2 * (128 * 64 + 64 * 128)
        > HOPPER_PFA_MAX_STAGE
    ):
        return _pf_skip("staging above HOPPER_PFA_MAX_STAGE")
    k_cache, v_cache = backend.get_paged_mha_kv_cache(layer)
    if (
        k_cache.dtype != torch.float8_e4m3fn
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
        or tuple(k_cache.shape[1:]) != (1, 2, 64)
        or tuple(v_cache.shape[1:]) != (1, 2, 64)
    ):
        return _pf_skip("kv cache layout")
    q8 = backend.prepare_paged_mha_query(
        q,
        None,
        None,
        layer,
        logical_batch_size=forward_batch.batch_size,
        kv_head_num=layer.tp_k_head_num,
        is_prefill=True,
    )[0]
    if q8.dtype != torch.float8_e4m3fn:
        return _pf_skip("query not cast to the cache dtype")
    q8 = q8.contiguous().view(-1, 16, 64)
    fa_out = getattr(forward_batch, "_attn_output", None)
    out = (
        fa_out.view(-1, 16, 64)
        if fa_out is not None
        and fa_out.is_contiguous()
        and fa_out.numel() == q8.numel()
        else None
    )
    c = struct.unpack("f", struct.pack("f", layer.scaling))[0] * LOG2E  # as FA3's
    o = pf_attention(
        q8,
        k_cache,
        v_cache,
        table,
        seqlens,
        cu,
        lens,
        c,
        out=out,
    )
    return o.view(-1, 16 * 64)
