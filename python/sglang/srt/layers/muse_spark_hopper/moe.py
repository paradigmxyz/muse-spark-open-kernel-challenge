"""The small-batch fused MoE on moe_v3 (csrc/moe_v3.cu): what MuseSpark1xFp4Experts._forward_marlin returns, from the
pre-expert-normed input, for calls of up to MAX_TOKENS tokens, on R3's bank (r3.py).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

LOCAL_EXPERTS = 32  # moe_v3 runs exactly 32 contiguous local experts
TOP_K = 8
WIDTH = 4096  # hidden and intermediate size of Muse Spark's experts
MAX_ROUTES = 2304  # the kernel's routing table
MAX_TOKENS = MAX_ROUTES // TOP_K
CTAS_PER_SM = 4  # every config is built for 4 CTAs an SM; the persistent grid is one wave
# moe_v3.cu's kCounters (laid out in its comment)
COUNTERS = (32 + MAX_ROUTES // 8) * (WIDTH // 16 + WIDTH // 32 + 2) + 16 + 4 + 548

# Config word bits. Every call sets QL1, V3 and LPT.
QL1 = 1 << 16  # the bank's code layout (layout 1)
LPT = 1 << 18  # work items in longest-first order
J2 = 2 << 26  # K1 prefetches its first two weight stages into L2 while it routes
V3 = 1 << 30  # K3 combines up to four of a token's local routes per pass
WORD = QL1 | LPT | V3

# The tuning table by call size, as fused_moe's per-batch-size configs: (last token count, kernel config, S1, S2,
# extra bits). A work item holds up to 8 (config 592), 16 (732) or 24 (746) rows of one expert; S1 / S2 split K1 /
# K2 along K (negative: only the last items).
CONFIGS = (
    (12, 592, 4, -4, J2),  # K1 in pieces and the L2 prefetch hide the start of the weight stream
    (28, 592, 1, -4, 0),  # the busiest expert's last K2 items in pieces, so it does not hold up the call
    (36, 592, 1, -8, 0),
    (228, 732, 1, 4, 0),  # 16-row items stream each weight tile once
    (MAX_TOKENS, 746, 1, 4, 0),  # the busiest experts' ~20 rows in one item
)
# K1's split-K partials (S1 > 1 only)
H1_FLOATS = max(
    s1 * last * TOP_K * 2 * WIDTH for last, _, s1, _, _ in CONFIGS if s1 > 1
)


def config(tokens: int) -> Optional[Tuple[int, int, int, int]]:
    """(kernel config, S1, S2, extra bits) for a call of `tokens` tokens, or None above MAX_TOKENS."""
    for last, *cfg in CONFIGS:
        if tokens <= last:
            return tuple(cfg)
    return None


def norm_ok(post_expert_norm: Any) -> bool:
    """K3 computes rms_norm((1 + raw) * y) with eps 1e-8, the weight applied first: exactly Muse's zero-centred
    MuseSpark1xRMSNormWithInputScale, else the layer stays on R3 and stock's finalize."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    return (
        type(post_expert_norm) is MuseSpark1xRMSNormWithInputScale
        and post_expert_norm.zero_centered_gamma
        and post_expert_norm.gain_center == 1.0
        and post_expert_norm.eps == 1e-8
        and post_expert_norm.weight is not None
    )


def post_raw(post_expert_norm: Any) -> Optional[torch.Tensor]:
    """The weight K3 scales by, as raw with 1 + raw in FP32: stock applies bf16(w + 1), and raw = bf16(w + 1) - 1
    makes 1 + raw that weight exactly (raw = w would be off by up to 2^-8); None if a channel is not exact."""
    eff = post_expert_norm.effective_weight().detach().to(torch.bfloat16).float()
    raw = (eff - 1.0).to(torch.bfloat16)
    return raw.contiguous() if torch.equal(raw.float() + 1.0, eff) else None


def layer_args(
    num_local_experts: int, first_expert: int, post_expert_norm: Any
) -> Optional[Dict[str, Any]]:
    """What moe_v3 needs of a layer: exactly 32 contiguous local experts (as stock's EP places them) and Muse's
    post-expert norm with an exact raw; None: the layer runs on R3."""
    if num_local_experts != LOCAL_EXPERTS or not norm_ok(post_expert_norm):
        return None
    raw = post_raw(post_expert_norm)
    return (
        None
        if raw is None
        else {
            "first_expert": first_expert,
            "post_norm": post_expert_norm,
            "post_raw": raw,
        }
    )


class Workspace:
    """Buffers every layer's calls share (one stream, calls in order; the kernels leave counters and y0 zero).
    Allocated once at load, before any capture."""

    def __init__(self, device: torch.device) -> None:
        self.counters = torch.zeros((COUNTERS,), dtype=torch.int32, device=device)
        self.y0 = torch.zeros(
            (MAX_ROUTES * WIDTH,), dtype=torch.float32, device=device
        )  # K2's split-K sums
        self.h1 = torch.empty((H1_FLOATS,), dtype=torch.float32, device=device)
        self.grid = (
            CTAS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count
        )


_WS: Dict[torch.device, Workspace] = {}


def workspace(device: torch.device) -> Workspace:
    if device not in _WS:
        _WS[device] = Workspace(device)
    return _WS[device]


def usable(
    bank: Dict[str, Any], x: torch.Tensor, topk_ids: torch.Tensor, post_expert_norm: Any
) -> bool:
    """Whether this call runs on moe_v3 (a layer it supports, with the post-expert norm it was checked for)."""
    layer = bank.get("moe_v3")
    return (
        layer is not None
        and post_expert_norm is layer["post_norm"]
        and x.dtype == torch.bfloat16
        and 0 < topk_ids.shape[0] <= MAX_TOKENS
        and topk_ids.shape[1] == TOP_K
    )


def expert_outputs(
    ext: Any,
    bank: Dict[str, Any],
    x: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """x [T, H] (pre-expert-normed), topk_scores / topk_ids [T, 8] (global ids) -> this rank's share of the
    finalized output [T, H]; only when usable()."""
    layer = bank["moe_v3"]
    tokens = x.shape[0]
    kind, s1, s2, extra = config(tokens)
    ws = workspace(x.device)
    routes = tokens * TOP_K
    out = torch.empty((tokens, WIDTH), dtype=torch.bfloat16, device=x.device)
    pos = torch.empty((routes,), dtype=torch.int32, device=x.device)
    inter = torch.empty((routes, WIDTH), dtype=torch.bfloat16, device=x.device)
    ext.moe3_forward_pf(
        x.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_scores.to(torch.float32).contiguous(),
        bank["w13"],
        bank["gs1"],
        bank["w2"],
        bank["gs2"],
        layer["post_raw"],
        ws.h1,
        ws.counters,
        inter,
        ws.y0[: routes * WIDTH],
        pos,
        out,
        layer["first_expert"],
        s1,
        s2,
        ws.grid,
        kind | WORD | extra,
        True,  # K3 launched as the GEMMs' programmatic dependent
    )
    return out
