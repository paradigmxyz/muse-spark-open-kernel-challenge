"""Weight-streaming W4A16 kernel for Muse Spark's NVFP4 routed experts on Hopper.

At decode and speculative-verify sizes (8 to 256 tokens on a rank holding 32
experts) the step is bound by streaming the 4-bit weights, so this path
repacks every expert once at load time into tiles that one warp decodes
straight into ``mma`` fragments, and runs gate/up, SwiGLU, down, the post-expert
RMSNorm and the top-k weighted sum in a single launch.

The repack is lossless: E2M1 codes are only bit-permuted, and every E4M3 block
scale is re-encoded to an 8-bit form that decodes to the same value, or to a
6-bit offset of it when every scale of the layer is zero or at least 2 (checked
on the weights at load time). Activations are BF16 and accumulation is FP32,
as in Marlin. Rounding differs from Marlin, which rounds each GEMM result to
BF16 and then multiplies it by a BF16 global scale: here the FP32 global scale
multiplies the FP32 accumulators, SwiGLU and the post-expert norm read those
FP32 values, and only the SwiGLU output and the final sum are rounded to BF16.

Scope: SM90, hidden and intermediate size 4096, 32 local experts, top-8, the
weight-first post-expert norm with eps 1e-8. Anything else keeps Marlin.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 4096
NUM_LOCAL_EXPERTS = 32
TOP_K = 8
POST_NORM_EPS = 1e-8
# Tokens per launch. Larger batches (prefill chunks) run in pieces of this size.
MAX_TOKENS_PER_LAUNCH = 1024
# Below this token count the small-batch (D2) kernel runs, from it the GD kernel.
_GD_MIN_TOKENS = 64
_GD_EXPERT_THRESHOLD = 8

_TILE_BYTES = 36864
_SC6_TILE_BYTES = 35840
_W13_TILES = 2 * INTERMEDIATE_SIZE // 16
_W2_TILES = HIDDEN_SIZE // 16

_KERNEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "kernels"
    / "jit"
    / "csrc"
    / "moe"
    / "muse_spark_w4a16_stream_moe.cu"
)
_CPP_DECL = (
    "void moe_fwd(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13p,"
    " torch::Tensor w2p, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw1,"
    " torch::Tensor inter, torch::Tensor z, torch::Tensor ss, torch::Tensor cnt,"
    " torch::Tensor out, int64_t lo, int64_t th,"
    " torch::Tensor xg, torch::Tensor cntg, torch::Tensor rt, torch::Tensor zl,"
    " torch::Tensor ssl);"
)

_modules = {}
_module_lock = threading.Lock()
_logged_scale_bits = set()


def _load_module(sc6: bool):
    """The kernels for 8-bit (``sc6=False``) or 6-bit block-scale tiles."""
    with _module_lock:
        if sc6 not in _modules:
            from torch.utils.cpp_extension import load_inline

            _modules[sc6] = load_inline(
                name="sglang_muse_spark_w4a16_stream_moe" + ("_sc6" if sc6 else ""),
                cpp_sources=_CPP_DECL,
                cuda_sources=_KERNEL_PATH.read_text(),
                functions=["moe_fwd"],
                extra_cuda_cflags=[
                    "-O3",
                    "-gencode=arch=compute_90a,code=sm_90a",
                    "--use_fast_math",
                    f"-DMUSE_SC6={int(sc6)}",
                ],
                verbose=False,
            )
    return _modules[sc6]


def uses_sc6(layer) -> bool:
    """Whether the layer's tiles carry 6-bit block scales (``_SC6_TILE_BYTES`` per tile)."""
    return layer.stream_w13.shape[-1] == _SC6_TILE_BYTES


def supports(layer) -> bool:
    """Whether ``layer`` (a MuseSpark1xFp4Experts on the Marlin backend) fits this kernel."""
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    norm = getattr(layer, "post_expert_norm", None)
    if norm is None:
        return False
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    return (
        layer.hidden_size == HIDDEN_SIZE
        and layer.intermediate_size_per_partition == INTERMEDIATE_SIZE
        and layer.num_local_experts == NUM_LOCAL_EXPERTS
        and layer.top_k == TOP_K
        and isinstance(norm, MuseSpark1xRMSNormWithInputScale)
        and float(getattr(norm, "eps", POST_NORM_EPS)) == POST_NORM_EPS
    )


# Lossless repack

# Bit placement of each lane's 8 E2M1 codes (sign, e1, e0, m) within one 32-bit
# word, chosen so that the word decodes into one m16n8k16 A fragment.
_CODE_BITS = {
    ("A", 0): (15, 8, 7, 6),
    ("A", 1): (31, 24, 23, 22),
    ("B", 0): (11, 4, 3, 2),
    ("B", 1): (27, 20, 19, 18),
    ("A", 2): (21, 14, 13, 12),
    ("A", 3): (5, 30, 29, 28),
    ("B", 2): (17, 10, 9, 0),
    ("B", 3): (1, 26, 25, 16),
}


def _canonical_scales(codes: torch.Tensor, scales: torch.Tensor):
    """Re-encode E4M3 block scales to a 5-bit-exponent (bias 9) byte of the same value.
    """
    rows = codes.shape[0]
    s = scales.view(torch.uint8).to(torch.int32)
    negative = ((s >> 7) & 1).bool()
    magnitude = s & 0x7F
    if bool((magnitude == 0x7F).any()):
        raise ValueError("NVFP4 expert weights carry a NaN block scale.")
    zero = magnitude == 0
    subnormal = (magnitude < 8) & ~zero
    lut = torch.tensor([0, 0, 8, 12, 16, 18, 20, 22], dtype=torch.int32, device=s.device)
    encoded = torch.where(subnormal, lut[magnitude & 7], magnitude + 16)
    encoded = torch.where(zero, torch.zeros_like(encoded), encoded).to(torch.uint8)
    blocks = codes.view(rows, -1, 8)
    blocks = torch.where(negative[..., None], blocks ^ 0x88, blocks)
    blocks = torch.where(zero[..., None], torch.zeros_like(blocks), blocks)
    return blocks.reshape(rows, -1), encoded


def _fits_6_bits(scales: torch.Tensor) -> bool:
    """Every canonical scale byte is 0 or in 0x50..0x8E: |E4M3 scale| is 0 or at least 2."""
    magnitude = scales.view(torch.uint8) & 0x7F
    return bool(((magnitude == 0) | (magnitude >= 0x40)).all())


def _sc6_planes(sc: torch.Tensor) -> torch.Tensor:
    """Canonical scales [tiles, 4096] ([slice w][lane][16]) -> [tiles, 3072]: per (tile, w), planes
    X, Y, Z of 32 lanes x 4 bytes, byte = (v << 2) | 2-bit piece of v of kk pair 3, v = b - 0x50."""
    n = sc.shape[0]
    v = sc.view(n, 8, 32, 16).to(torch.int32)
    v = torch.where(v == 0, v, v - 0x50)  # a zero scale's codes are zero: any v decodes it
    p = v[..., 12:16]
    planes = [(v[..., 4 * i : 4 * i + 4] << 2) | ((p >> (2 * i)) & 3) for i in range(3)]
    return torch.stack(planes, 2).to(torch.uint8).view(n, 3072)


def _pack_matrix(codes: torch.Tensor, scales: torch.Tensor, gate_up: bool, sc6: bool) -> torch.Tensor:
    """uint8 [R, 2048] packed E2M1 + E4M3 [R, 256] -> uint8 [R / 16, 36864] tiles (35840 with ``sc6``).
    """
    rows = codes.shape[0]
    codes, s = _canonical_scales(codes, scales)
    nib = torch.stack((codes & 0xF, codes >> 4), -1).view(rows, HIDDEN_SIZE).to(torch.int64)
    if gate_up:
        a, b = nib[: rows // 2], nib[rows // 2 :]
        sa, sb = s[: rows // 2], s[rows // 2 :]
    else:
        v = nib.view(rows // 16, 16, HIDDEN_SIZE)
        a, b = v[:, :8].reshape(-1, HIDDEN_SIZE), v[:, 8:].reshape(-1, HIDDEN_SIZE)
        vs = s.view(rows // 16, 16, HIDDEN_SIZE // 16)
        sa, sb = vs[:, :8].reshape(-1, 256), vs[:, 8:].reshape(-1, 256)
    a = a.reshape(-1, 8, 8, 8, 4, 4, 4)  # tile, g, w, kk, t, jj, q
    b = b.reshape(-1, 8, 8, 8, 4, 4, 4)
    word = torch.zeros(a.shape[:-1], dtype=torch.int64, device=codes.device)
    for (half, q), positions in _CODE_BITS.items():
        c = (a if half == "A" else b)[..., q]
        for bit, pos in zip((3, 2, 1, 0), positions):
            word |= ((c >> bit) & 1) << pos
    word = word.permute(0, 2, 3, 1, 4, 5).contiguous()  # tile, w, kk, g, t, jj
    code_bytes = word.view(torch.int32)[..., ::2].contiguous().view(torch.uint8).view(-1, 32768)
    sc = torch.stack((sa.reshape(-1, 8, 8, 8, 4), sb.reshape(-1, 8, 8, 8, 4)), -1)
    sc = sc.permute(0, 2, 1, 4, 3, 5).contiguous().view(-1, 4096)  # tile, w, g, t, kk, 2
    return torch.cat((code_bytes, _sc6_planes(sc) if sc6 else sc), 1)


@torch.no_grad()
def repack(layer) -> None:
    """Replace the layer's native NVFP4 expert tensors with streaming tiles.

    The native tensors are staged in host memory and freed before the tiles are
    allocated, and each expert is packed from its host copy. The tiles take the
    same bytes as the native tensors but one buffer instead of two, so packing
    in place on the device would leave the freed blocks stranded in the caching
    allocator, and the KV cache, sized from free memory after loading, would
    shrink by that much.
    """
    device = layer.gate_up_proj.device
    w13_gs = layer.gate_up_proj_weight_scale_2.data
    if w13_gs.dim() == 2:
        # One gate/up global scale per expert, as on the Marlin path; the
        # post-expert norm cancels the resulting per-expert gain.
        w13_gs = w13_gs[:, 0]
    gs13 = w13_gs.float().contiguous()
    gs2 = layer.down_proj_weight_scale_2.data.float().contiguous()
    w13 = layer.gate_up_proj.data.cpu()
    w2 = layer.down_proj.data.cpu()
    w13_sf = layer.gate_up_proj_weight_scale.data.cpu()
    w2_sf = layer.down_proj_weight_scale.data.cpu()
    for name in (
        "gate_up_proj",
        "down_proj",
        "gate_up_proj_weight_scale",
        "down_proj_weight_scale",
        "gate_up_proj_weight_scale_2",
        "down_proj_weight_scale_2",
    ):
        if name in layer._parameters:
            del layer._parameters[name]
    torch.cuda.empty_cache()

    num_experts = w13.shape[0]
    # 6-bit block scales (3 KB instead of 4 KB per tile) when every scale of the layer fits them losslessly
    sc6 = all(
        _fits_6_bits(s[e].to(device)) for s in (w13_sf, w2_sf) for e in range(num_experts)
    )
    if sc6 not in _logged_scale_bits:
        _logged_scale_bits.add(sc6)
        logger.info("Muse Spark stream MoE: layers with %d-bit block scales", 6 if sc6 else 8)
    tile_bytes = _SC6_TILE_BYTES if sc6 else _TILE_BYTES
    w13p = torch.empty((num_experts, _W13_TILES, tile_bytes), dtype=torch.uint8, device=device)
    w2p = torch.empty((num_experts, _W2_TILES, tile_bytes), dtype=torch.uint8, device=device)
    for e in range(num_experts):
        w13p[e] = _pack_matrix(w13[e].to(device), w13_sf[e].to(device), True, sc6)
        w2p[e] = _pack_matrix(w2[e].to(device), w2_sf[e].to(device), False, sc6)
    del w13, w2, w13_sf, w2_sf
    torch.cuda.empty_cache()
    layer.register_buffer("stream_w13", w13p, persistent=False)
    layer.register_buffer("stream_w2", w2p, persistent=False)
    layer.register_buffer("stream_gs13", gs13, persistent=False)
    layer.register_buffer("stream_gs2", gs2, persistent=False)
    layer.use_stream_moe = True
    _scratch(device)  # allocate the shared scratch before any CUDA graph capture
    _load_module(sc6)


# Scratch shared by all layers on a device


class _Scratch:
    """Per-device buffers reused by every layer's launch.

    Launches on one device run in stream order, so one set suffices. The
    kernels tag the words they publish with a call number drawn from ``cnt``;
    sharing ``cnt`` across layers keeps those numbers unique, so a stale word
    from an earlier layer is never taken for a fresh one.
    """

    def __init__(self, device: torch.device, max_tokens: int):
        routes = TOP_K * max_tokens
        small_routes = TOP_K * (_GD_MIN_TOKENS - 1)
        kw = dict(device=device)
        self.max_tokens = max_tokens
        self.inter = torch.empty((routes, INTERMEDIATE_SIZE), dtype=torch.bfloat16, **kw)
        self.z = torch.empty((routes, HIDDEN_SIZE), dtype=torch.float32, **kw)
        self.ss = torch.zeros((routes,), dtype=torch.float32, **kw)
        self.xg = torch.empty((2 * (routes + 256), HIDDEN_SIZE), dtype=torch.bfloat16, **kw)
        self.rt = torch.empty((routes,), dtype=torch.int32, **kw)
        self.zl = torch.zeros((small_routes, HIDDEN_SIZE), dtype=torch.int64, **kw)
        self.ssl = torch.zeros((small_routes, 256), dtype=torch.int64, **kw)
        self.cnt = torch.zeros((512,), dtype=torch.int32, **kw)
        self.cntg = torch.zeros((128,), dtype=torch.int32, **kw)


_scratch_by_device: dict = {}


def _scratch(device: torch.device) -> _Scratch:
    key = torch.device(device).index
    scratch = _scratch_by_device.get(key)
    if scratch is None:
        scratch = _Scratch(torch.device(device), MAX_TOKENS_PER_LAUNCH)
        _scratch_by_device[key] = scratch
    return scratch


# Forward


def forward(
    layer,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    norm_weight: torch.Tensor,
) -> torch.Tensor:
    """sum over local routes of weight * post_norm(expert(x)), BF16 [M, hidden].

    ``hidden_states`` is the pre-expert-normed BF16 input, ``topk_ids`` global
    expert ids and ``norm_weight`` the post-expert norm's effective weight.
    """
    num_tokens = hidden_states.shape[0]
    out = torch.empty((num_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=hidden_states.device)
    if num_tokens == 0:
        return out
    module = _load_module(uses_sc6(layer))
    scratch = _scratch(hidden_states.device)
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(torch.float32).contiguous()
    # The kernel reads the norm weight in FP32; convert once, not every step.
    cached = getattr(layer, "_stream_norm_weight", None)
    if cached is None or cached[0] is not norm_weight:
        cached = (norm_weight, norm_weight.float().contiguous())
        layer._stream_norm_weight = cached
    nw = cached[1]
    for start in range(0, num_tokens, scratch.max_tokens):
        m = min(scratch.max_tokens, num_tokens - start)
        routes = TOP_K * m
        small = m < _GD_MIN_TOKENS
        module.moe_fwd(
            x[start : start + m],
            ids[start : start + m],
            weights[start : start + m],
            layer.stream_w13,
            layer.stream_w2,
            layer.stream_gs13,
            layer.stream_gs2,
            nw,
            scratch.inter[:routes],
            scratch.z[:routes],
            scratch.ss[:routes],
            scratch.cnt,
            out[start : start + m],
            layer.local_expert_offset,
            (1 << 30) if small else _GD_EXPERT_THRESHOLD,
            scratch.xg[: 2 * (routes + 256)],
            scratch.cntg,
            scratch.rt[:routes],
            scratch.zl[:routes] if small else scratch.zl[:1],
            scratch.ssl[:routes] if small else scratch.ssl[:1],
        )
    return out


__all__ = ["forward", "repack", "supports"]
