# Muse Spark Open gated attention for SGLang's target-verify steps: one fused CUDA kernel per layer.
#
# Adapted by Patrick White and Claude (Anthropic), 2026-11, from vjeux/okc-2026 muse_attention_decode.py
# (commit f35a41e), Apache-2.0.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e),
# licensed under the Apache License 2.0.
# Licensed under the Apache License 2.0.
"""Gated attention for MuseSpark1xAttention on DFlash target-verify steps (8-token blocks).

The block length is the Muse Spark drafter's: the released DFlash drafter (RadixArk/Muse-Spark-Open-DFlash2) sets
``dflash_config.block_size = 8``, which SGLang also takes as ``--speculative-num-draft-tokens`` when the flag is unset.
The kernel's tiling is built for it: each warp of a KV head's warpgroup holds one 16-row MMA tile, two tokens x the
eight query heads of that KV head. Other block lengths take the default attention path.

Replaces, for one layer: FusedQKNorm (+ RoPE on sliding layers), the FP8 KV store, FA3's paged attention over the
cache (causal inside the block, the 2,048-token window on sliding layers), and FusedRMSNormGate, i.e.

    q, k = rmsnorm(q), rmsnorm(k); q, k = rope(q, k) on sliding layers; cache[loc] = fp8(k), fp8(v)
    out = rmsnorm(softmax(q k^T * scaling) v) * sigmoid(gate)

QK^T runs on FP8 (queries rounded to E4M3, as FA3's FP8-KV path does) and PV on FP8 wgmma (P in E4M3, as FA3's FP8
path); norms, softmax and the epilogue are FP32. ``run`` returns None when the workspace can't hold the plan.
The SGLang integration (static checks, per-step dispatch, the switch) lives in
srt/layers/muse_spark/muse_spark_verify_attention.py.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

HEAD_DIM = 64
Q_HEADS_PER_PAIR = 16
MAX_BATCH = 512
MAX_REQUEST_PAIRS = 4096
FLAT_MAX_REQUESTS = 64  # MAXSEG in the kernel: requests one flat CTA can list
TILE_KEYS = 64
PLAN_HEADROOM_NUM = 21
PLAN_HEADROOM_DEN = 22
LOG2E = 1.4426950408889634
# The kernel merges its KV splits in FP32, each scaled to a common 2^0 reference by 2^(its max score - 8). The sums stay
# finite (up to 2^20 keys, |v| <= 448) while every score is within +-MAX_SCORE_LOG2 (log2 units, after the softmax
# scale); below that bound the references don't flush to zero either.
MAX_SCORE_LOG2 = 96.0
# After a weightless QK-norm |q . k| <= HEAD_DIM. The BF16 roundings (after the norm, after RoPE) and the E4M3 queries
# and keys can grow that by at most ((1 + 2^-8)^2 (1 + 2^-4))^2 = 1.1466.
QK_ROUNDING_GROWTH = 1.15
SEQ_OFF = 8  # the drafter's verify block length (see above); other block lengths take the default path
WORKSPACE_ROWS = (
    1 << 16
)  # fixed size: captured CUDA graphs must never see the workspace move

_WS = {}
_ONES = {}
_NUM_SMS = {}


@cache_once
def _jit_module():
    """The verify-attention kernel (kernels/jit/csrc/muse_spark/verify_attention.cuh), 8-token block build."""
    return load_jit(
        "muse_spark_verify_attention",
        cuda_files=["muse_spark/verify_attention.cuh"],
        cuda_wrappers=[("run", "muse_spark_verify_attention")],
    )


def _cached(cache, key, make):
    """Memoized builder for device properties and small derived tensors."""
    value = cache.get(key)
    if value is None:
        value = make()
        cache[key] = value
    return value


def _splits(tiles, quota):
    """Splits per (request, KV pair): at least 1, at most one per tile."""
    return max(1, min(tiles, quota))


def _copies(n, cap):
    """Workspace copies: at least 1, at most cap."""
    return max(1, min(n, cap))


def _headroom(target):
    """The per-request grids run slightly below the CTA target."""
    return (target * PLAN_HEADROOM_NUM) // PLAN_HEADROOM_DEN


def _plan(B, pairs, window, max_pages, P, device):
    """(n_splits, flat, nc) for one verify step: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    requests; nc workspace copies. These are the upstream kernel's plans for 8-token blocks without its cluster and
    cooperative-finalize variants: the cooperative finalize needs every CTA resident at once, which kernels on SGLang's
    side streams (HiCache copies) break, and no 8-token plan used clusters."""
    sms = _num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= MAX_BATCH:
        # Full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair.
        return max(1, target // pairs), 1, 1
    keys_max = min(window + SEQ_OFF - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + TILE_KEYS - 1) // TILE_KEYS)
    reqs = B * pairs
    if not window:
        # One long request: plain split-KV over 2 CTAs per SM. A single KV pair finalizes fastest from one workspace
        # copy (about 1.5x faster than eight on long contexts).
        n = _splits(tiles, _headroom(target) // reqs)
        return n, 0, 1 if reqs == 1 else _copies(n, 8)
    # Sliding window: few requests split their window over 2 CTAs per SM (one tile per CTA at the extreme); from 16
    # (request, KV pair) units up there is enough work for about one CTA per SM, and more splits only add merge traffic.
    quota = sms if reqs >= 16 else target
    return _splits(tiles, quota // reqs), 0, 1


def _num_sms(device):
    return _cached(
        _NUM_SMS,
        str(device),
        lambda: torch.cuda.get_device_properties(device).multi_processor_count,
    )


def _workspace(device):
    def make():
        return (
            torch.zeros(WORKSPACE_ROWS * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(WORKSPACE_ROWS, dtype=torch.float32, device=device),
            torch.zeros(WORKSPACE_ROWS, dtype=torch.int32, device=device),
        )

    return _cached(_WS, str(device), make)


def _ones(device):
    return _cached(
        _ONES, str(device), lambda: torch.ones((), dtype=torch.float32, device=device)
    )


def run(
    qkv,
    cache_seqlens,
    cache_loc,
    k_cache,
    v_cache,
    page_table,
    B,
    hq,
    hkv,
    P,
    window,
    cos_sin_cache,
    positions,
    scaling,
):
    """One verify step of one layer: bfloat16 [B * SEQ_OFF, hq * 64], or None if the workspace can't hold the plan."""
    device = qkv.device
    pairs = hkv // 2
    n_splits, flat, nc = _plan(B, pairs, window, page_table.shape[1], P, device)
    if B * pairs * nc * SEQ_OFF * Q_HEADS_PER_PAIR > WORKSPACE_ROWS or (
        flat and B > FLAT_MAX_REQUESTS
    ):
        return None
    out = torch.empty((B * SEQ_OFF, hq * HEAD_DIM), dtype=torch.bfloat16, device=device)
    ws_acc, ws_l, ws_cnt = _workspace(device)
    ones = _ones(device)
    _jit_module().run(
        qkv,
        cache_seqlens,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        ones,
        ones,
        # RoPE reads the model's cos/sin cache at the tokens' positions (None = a layer without RoPE: the kernel then
        # never reads these two, so any fp32 / int64 tensors stand in)
        ones if cos_sin_cache is None else cos_sin_cache,
        cache_loc if cos_sin_cache is None else positions,
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        B,
        SEQ_OFF,
        hq,
        hkv,
        P,
        window,
        0 if cos_sin_cache is None else 1,
        n_splits,
        flat,
        nc,
        scaling * LOG2E,
        SEQ_OFF,
    )
    return out
