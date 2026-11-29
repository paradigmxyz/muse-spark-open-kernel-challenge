"""Fused speculative-verify attention for Muse Spark on Hopper.

Between the QKV projection and ``o_proj`` the stock path runs, per layer:
FusedQKNorm (+ interleaved RoPE on sliding-window layers), the FP8 KV-cache
store, the query cast to FP8, FA3 paged attention and the fused output
RMSNorm x sigmoid(gate). For target-verify (q_len 8 or 16)
steps this module runs all of it as one kernel per layer
(``kernels/jit/csrc/attention/muse_spark_fused_attention.cu``), reading the FA3
backend's per-step metadata (page tables, cache lengths, write locations) as
is, so CUDA-graph capture and replay work unchanged.

The kernel reads every key of the window or context and keeps the stock
arithmetic stage by stage (the header of the kernel source lists it): the same
cache bytes as the stock store, FP32 accumulators, FA3's online softmax and
FP8 probabilities, FP32 partials, a BF16 output before the norm. Only the key
tiling and the split into partials differ from FA3, as between two FA3 split
counts.

Scope (anything else keeps the stock path): target-verify steps on SM90 with
the FA3 backend, FP8 E4M3 KV cache without scales, page size 1, 16 query / 2
KV heads per rank, head dim 64, batch <= 32, a fixed-width verify of 8 or 16
tokens.
"""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

HEAD_DIM = 64
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
SLIDING_WINDOW = 2048
MAX_BATCH = 32
VERIFY_TOKENS = (8, 16)

_KERNEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "kernels"
    / "jit"
    / "csrc"
    / "attention"
    / "muse_spark_fused_attention.cu"
)
_CPP_DECL = (
    "void muse_fused_attention(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin,"
    " torch::Tensor cache_seqlens, torch::Tensor page_table, torch::Tensor cache_loc,"
    " torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor part_ml, torch::Tensor part_o,"
    " torch::Tensor counters, torch::Tensor out, int64_t q_len, int64_t window, double scale_log2);"
)

_module = None
_module_lock = threading.Lock()
_logged: set = set()


def _load_module():
    global _module
    with _module_lock:
        if _module is None:
            from torch.utils.cpp_extension import load_inline

            _module = load_inline(
                name="sglang_muse_spark_fused_attention",
                cpp_sources=_CPP_DECL,
                cuda_sources=_KERNEL_PATH.read_text(),
                functions=["muse_fused_attention"],
                # No --use_fast_math (FA3 is built with it): the softmax asks for the same
                # ex2.approx explicitly, and the norms must round like the stock kernels.
                extra_cuda_cflags=[
                    "-O3",
                    "-gencode=arch=compute_90a,code=sm_90a",
                    "--ftz=true",
                    "--prec-div=false",
                    "--prec-sqrt=false",
                ],
                verbose=False,
            )
    return _module


class _Workspace:
    """Split-KV partials (FP32) and the counters the full-layer kernel synchronizes on.
    """

    def __init__(self, device: torch.device):
        slots = 2 * (torch.cuda.get_device_properties(device).multi_processor_count + MAX_BATCH)
        self.part_ml = torch.zeros(slots * 128 * 2, dtype=torch.float32, device=device)
        self.part_o = torch.zeros(slots * 128 * 64, dtype=torch.float32, device=device)
        self.counters = torch.zeros(4096, dtype=torch.int32, device=device)


_workspaces: dict = {}


def _workspace(device: torch.device) -> _Workspace:
    device = torch.device(device)
    key = device.index if device.index is not None else torch.cuda.current_device()
    ws = _workspaces.get(key)
    if ws is None:
        ws = _workspaces[key] = _Workspace(torch.device("cuda", key))
    return ws


def fused_attention(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: Optional[torch.Tensor],
    cache_seqlens: torch.Tensor,
    page_table: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_len: int,
    sliding: bool,
    softmax_scale: float,
) -> torch.Tensor:
    """Gated attention output, BF16 [tokens, 16 * 64], for ``tokens = batch * q_len``.
    """
    out = torch.empty((qkv.shape[0], NUM_Q_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
    ws = _workspace(qkv.device)
    _load_module().muse_fused_attention(
        qkv,
        positions,
        cos_sin_cache if sliding else ws.part_ml.view(-1, HEAD_DIM),  # unused on full layers
        cache_seqlens,
        page_table,
        cache_loc,
        k_cache.view(torch.uint8).view(-1, NUM_KV_HEADS * HEAD_DIM),
        v_cache.view(torch.uint8).view(-1, NUM_KV_HEADS * HEAD_DIM),
        ws.part_ml,
        ws.part_o,
        ws.counters,
        out,
        q_len,
        SLIDING_WINDOW if sliding else 0,
        torch.tensor(softmax_scale, dtype=torch.float32).item() * math.log2(math.e),  # FP32 scale, as FA3
    )
    return out


def prepare(device: torch.device) -> None:
    """Build the extension and allocate the workspace (before CUDA-graph capture)."""
    _workspace(device)
    _load_module()


# SGLang integration


def _layer_supported(attn_module) -> bool:
    """Static checks on a MuseSpark1xAttention module (cached on it)."""
    cached = getattr(attn_module, "_fused_attn_supported", None)
    if cached is not None:
        return cached
    radix = attn_module.attn
    sliding = radix.sliding_window_size is not None and radix.sliding_window_size > -1
    ok = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and attn_module.head_dim == HEAD_DIM
        and attn_module.num_heads == NUM_Q_HEADS
        and attn_module.num_kv_heads == NUM_KV_HEADS
        and attn_module.use_o_gate
        and attn_module.use_o_norm
        and attn_module._fused_qk_norm is not None
        and abs(attn_module.norm_eps - 1e-5) < 1e-12
        and abs(getattr(attn_module._fused_qk_norm, "_eps", 1e-5) - 1e-5) < 1e-12
        and radix.logit_cap in (None, 0, 0.0)
        and not radix.is_cross_attention
        # Sliding-window layers are exactly the RoPE layers, with a 2048-token window.
        and (radix.sliding_window_size == SLIDING_WINDOW - 1 if sliding else True)
        and (attn_module.rotary_emb is not None) == sliding
        and (
            not sliding
            or (
                attn_module.rotary_emb.cos_sin_cache.dtype == torch.float32
                and attn_module.rotary_emb.cos_sin_cache.shape[-1] == HEAD_DIM
                and not attn_module.rotary_emb.is_neox_style
            )
        )
    )
    attn_module._fused_attn_supported = ok
    return ok


def prepare_layer(attn_module) -> None:
    """Called at layer construction: build the kernel and its workspace if the layer qualifies."""
    if _layer_supported(attn_module):
        prepare(torch.device("cuda", torch.cuda.current_device()))


def maybe_forward(attn_module, qkv: torch.Tensor, positions: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
    """The gated attention output of ``attn_module`` (a MuseSpark1xAttention), or
    None when this step must take the stock path."""
    if not _layer_supported(attn_module):
        return None
    radix = attn_module.attn
    # KV-cache scales (if a checkpoint brings them, they arrive at load) must be absent or exactly 1.
    if (radix.k_scale is not None or radix.v_scale is not None) and not (
        getattr(radix, "k_scale_float", None) == 1.0 and getattr(radix, "v_scale_float", None) == 1.0
    ):
        return None
    mode = forward_batch.forward_mode
    if not mode.is_target_verify():
        return None
    spec = forward_batch.spec_info
    if spec is None or getattr(spec, "ragged_verify_layout", None) is not None:
        return None
    batch = forward_batch.batch_size
    q_len = qkv.shape[0] // max(batch, 1)
    if not (1 <= batch <= MAX_BATCH) or qkv.shape[0] != batch * q_len:
        return None
    if qkv.dtype != torch.bfloat16 or qkv.dim() != 2 or qkv.stride(1) != 1:
        return None
    if positions.dtype != torch.int64 or not positions.is_contiguous():
        return None
    if forward_batch.encoder_lens is not None or getattr(forward_batch, "dcp_kv_mask", None) is not None:
        return None

    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_memory

    backend = get_attn_backend()
    if not (
        type(backend) is FlashAttentionBackend
        and backend.fa_impl_ver == 3
        # Deterministic inference pins FA3 to one split; this kernel always splits
        # the keys, so that mode keeps the stock path.
        and backend.num_splits == 0
        and not backend.use_mla
        and backend.page_size == 1
        and backend.kv_cache_dtype == torch.float8_e4m3fn
        and not backend.kv_cache_is_mxfp8
        and backend.topk <= 1
        and backend.local_attn_builder is None
        and not backend.kv_index_translator.is_translating
        and backend._kv_shard_pool is None
        and not backend.fa_skip_kv_cache
        and q_len == backend.speculative_num_draft_tokens in VERIFY_TOKENS
        and not get_memory().enable_unified_memory
        and not is_cp_active(forward_batch)
    ):
        return None
    metadata = backend.forward_metadata
    if metadata is None or metadata.cache_seqlens_int32 is None or metadata.page_table is None:
        return None

    sliding = attn_module.rotary_emb is not None
    page_table = metadata.page_table
    if sliding and backend.use_sliding_window_kv_pool:
        if metadata.swa_page_table is None:
            return None
        page_table = metadata.swa_page_table
    write_loc = KVWriteLoc.for_layer(forward_batch, radix, swa_loc=metadata.swa_out_cache_loc)
    cache_loc = write_loc.swa_loc if (sliding and backend.use_sliding_window_kv_pool) else write_loc.loc
    if cache_loc is None or cache_loc.dtype != torch.int64 or page_table.dtype != torch.int32:
        return None
    k_cache, v_cache = backend.get_paged_mha_kv_cache(radix)
    if k_cache.dtype not in (torch.float8_e4m3fn, torch.uint8) or not (k_cache.is_contiguous() and v_cache.is_contiguous()):
        return None
    if (q_len, sliding) not in _logged:
        _logged.add((q_len, sliding))
        logger.info(
            "Muse Spark fused attention: q_len %d, %s layers", q_len, "sliding-window" if sliding else "full"
        )
        if not sliding:
            from sglang.srt.layers.communication import muse_spark_gemm_ag

            if muse_spark_gemm_ag.ROWS_PROBE_NOTE:
                logger.info(muse_spark_gemm_ag.ROWS_PROBE_NOTE)
    return fused_attention(
        qkv,
        positions,
        attn_module.rotary_emb.cos_sin_cache if sliding else None,
        metadata.cache_seqlens_int32,
        page_table,
        cache_loc,
        k_cache,
        v_cache,
        q_len,
        sliding,
        radix.scaling,
    )


__all__ = ["fused_attention", "maybe_forward", "prepare", "prepare_layer"]
