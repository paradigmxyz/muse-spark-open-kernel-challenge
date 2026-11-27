"""Muse Spark's whole TARGET_VERIFY attention block on SM90 as one kernel (see the .cuh for the design).

Replaces, for one layer of MuseSpark1xAttention.gated_attention with the FA3 backend, an FP8 E4M3 KV cache (no k/v
scales), page size 1 and 8 draft tokens per request: FusedQKNorm (RMS norm of q and k, RoPE on sliding layers), the
K/V cache write, the FP8 cast of q, FA3's paged attention and FusedRMSNormGate. Per GPU: 16 query heads, 2 KV heads,
head_dim 64 (Muse Spark at TP 8).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

DRAFT_TOKENS = 8
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 64
QKV_WIDTH = (2 * NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
MAX_BATCH = 32  # the verify CUDA graphs go up to 32 requests; the q/k-norm and norm-gate replicas are checked there
_MAX_COPIES = 32  # merge copies: batch x copies per request
_COPY_FLOATS = 128 * 65


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_verify_attention",
        cuda_files=["attention/muse_spark_verify_attention.cuh"],
        cuda_wrappers=[
            ("run_sliding", "muse_spark_verify_attention<true>"),
            ("run_full", "muse_spark_verify_attention<false>"),
        ],
    )


@cache_once
def plan(batch: int, sliding: bool, device: torch.device) -> Optional[tuple[int, int, int, int, int]]:
    """(splits per request, merge copies per request, finalize items per CTA, q/k-norm tree, norm-gate vector) for a
    batch on this device, or None when there is none. A function of the batch size and the SM count only.

    Grid: sliding layers one CTA per SM (up to 33 splits: the 2047 window keys are 32 tiles plus the block's own),
    full layers two (252 splits at batch 1, else 256 // batch). Copies spread the fp32 merge adds of many splits.
    The tree and the vector replicate stock's own kernels for 8 x batch tokens: the Triton FusedQKNorm reduces with
    BLOCK_M 4 below 1024 rows (18 heads a token), else 8; rms_norm_gate (NormGateKernel::select_config) uses 8-byte
    vectors (4 elements a lane) up to one thread per SM x 256, else 16-byte vectors."""
    if not 1 <= batch <= MAX_BATCH:
        return None
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    if sliding:
        splits = max(2, min(33, 128 // batch))
    elif batch == 1:
        splits = 252
    else:
        splits = 256 // batch
    ctas = splits * batch
    if ctas > (1 if sliding else 2) * sms:  # every CTA must be resident (cooperative launch)
        return None
    copies = 1 if batch >= 8 else (2 if batch >= 4 else (4 if batch >= 2 else 8))
    items = batch * 128 * 8
    per_cta = -(-items // (8 * ctas)) * 8  # whole rows of 8 items
    tokens = DRAFT_TOKENS * batch
    qk_tree = 0 if tokens * (NUM_Q_HEADS + NUM_KV_HEADS) < 1024 else 1
    gate_vec = 4 if tokens * 256 <= sms * 256 else 8
    return splits, copies, per_cta, qk_tree, gate_vec


# One workspace per device, shared by every layer and both kernels: the launches of a forward pass run one after
# another on one stream, and each launch leaves the merge copies zero and the barrier counters consistent. It must
# start at zero, so it is made outside CUDA graph capture, on the first eager call (warm-up runs precede capture).
_WORKSPACES: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def workspace_ready(device: torch.device) -> bool:
    return device in _WORKSPACES


def _workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ws = _WORKSPACES.get(device)
    if ws is None:
        assert not torch.cuda.is_current_stream_capturing(), "make the workspace before graph capture"
        ws = (
            torch.zeros(_MAX_COPIES * _COPY_FLOATS, dtype=torch.float32, device=device),
            torch.zeros(4, dtype=torch.int32, device=device),
        )
        _WORKSPACES[device] = ws
    return ws


def muse_spark_verify_attention(
    qkv: torch.Tensor,
    positions: Optional[torch.Tensor],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    write_loc: torch.Tensor,
    cos_sin_cache: Optional[torch.Tensor],
    window: int,
    softmax_scale: float,
    eps: float,
    out: Optional[torch.Tensor] = None,
    q_fp8_out: Optional[torch.Tensor] = None,
    attn_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One layer's verify attention block. Writes the block's FP8 K/V rows at write_loc (row 0 is skipped, as
    store_cache does) and returns rmsnorm(attention) * sigmoid(gate), the o_proj input.

    qkv [8 B, 2304] bf16 (q | k | v | gate); positions [>= 8 B] int64 (sliding layers, else None);
    k_cache / v_cache [slots, 2, 64] fp8 e4m3 (or uint8) of this layer (the SWA sub-pool on sliding layers);
    page_table [B, W] int32 (row stride >= W), read only in [first window key, cache_seqlens - 8);
    cache_seqlens [B] int32 = cached tokens + 8; write_loc [>= 8 B] int64;
    cos_sin_cache [max_pos, 64] fp32 cos | sin (sliding layers, else None); window: sliding_window_size + 1 on
    sliding layers, 0 on full layers. q_fp8_out [8 B, 16, 64] and attn_out [8 B, 1024] (optional) receive the FP8
    query bytes and the attention output before the norm-gate, for parity checks."""
    sliding = window > 0
    pl = plan(cache_seqlens.shape[0], sliding, qkv.device)
    assert pl is not None, "muse_spark_verify_attention: no plan for this batch"
    if out is None:
        out = torch.empty((qkv.shape[0], NUM_Q_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
    acc, counters = _workspace(qkv.device)
    module = _jit_module()
    run = module.run_sliding if sliding else module.run_full
    run(
        qkv,
        positions,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        write_loc,
        cos_sin_cache,
        out,
        acc,
        counters,
        q_fp8_out,
        attn_out,
        *pl,
        window,
        softmax_scale,
        eps,
    )
    return out
