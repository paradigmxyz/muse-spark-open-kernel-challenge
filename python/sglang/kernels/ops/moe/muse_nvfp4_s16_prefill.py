"""Muse Spark routed experts on Hopper for prefill / extend sizes, over the same S16 NVFP4 tensors as the decode op.

``muse_nvfp4_s16.py`` documents the S16 layout and runs the fused decode kernel (up to 384 tokens per launch). This op
serves larger calls with a grouped expert GEMM (``csrc/moe/muse_nvfp4_s16_prefill.cuh``):

- the tokens of each local expert are gathered into tiles of up to 256 rows (the activations in S16's K order)
- one persistent launch runs every (tile, 128-row weight n-tile) item of gate/up + SwiGLU, then of down; the weights
  stream from S16 by TMA and are dequantized in registers into RS-wgmma A fragments
- a combine applies the post-expert RMSNorm and the routing-weighted sum

It reads the same ``w13_s16`` / ``w2_s16`` / global scales (no second copy of the experts). Scratch is allocated per call
from the caching allocator: ``3 x (8 M + 8192) x 8 KB`` of BF16 (3.4 GB at 16384 tokens, about what Marlin's caches take).
Route positions are a deterministic rank in route order (the count kernel), so the same rows share a tile on every
run and each row's K reduction keeps its structure; the combine adds a token's routes in top-k slot order. Results
are meant to be bitwise run-to-run deterministic (GPU check pending: phase1/moe/test_s16_determinism.py).
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

TOP_K = 8
_HIDDEN = 4096
_LOCAL_EXPERTS = 32
_MIN_TILE_ROWS, _TILE_SLACK, _MAX_PAD_ROWS = 32, 64, 256

# Source of the kernel, relative to kernels/jit/csrc (tests may point it at a copy).
CUDA_FILE = "moe/muse_nvfp4_s16_prefill.cuh"


@cache_once
def _module(prmt_scales: bool):
    # MOE_FAST_SCALE: the two-op PRMT block-scale decode, exact for scale bytes 0x08..0x7E (scales_prmt_exact);
    # otherwise the cvt-based exact decode.
    flags = [f"-DMOE_FAST_SCALE={int(prmt_scales)}"]
    return load_jit(
        "muse_nvfp4_s16_prefill_moe",
        int(prmt_scales),
        cuda_files=[CUDA_FILE],
        cuda_wrappers=[("run", "sglang::MuseNvfp4S16PrefillMoe::run")],
        extra_cuda_cflags=flags,
    )


def prepare_s16_prefill(device: torch.device, prmt_scales: bool) -> None:
    """Compile at load time, before KV-cache sizing and graph capture."""
    del device
    _module(prmt_scales)


def _workspace_sizes(m: int) -> tuple[int, int]:
    max_tiles = m * TOP_K // _MIN_TILE_ROWS + _TILE_SLACK
    max_rows = m * TOP_K + _LOCAL_EXPERTS * _MAX_PAD_ROWS
    count_blocks = (m * TOP_K + 2047) // 2048  # the count kernel's blocks: per-block counts and offsets
    ints = (4 * max_tiles + (_LOCAL_EXPERTS + 2 + max_tiles) + 3 * m * TOP_K + 2 * _LOCAL_EXPERTS + 1
            + 2 * count_blocks * _LOCAL_EXPERTS)
    return ints, 3 * max_rows * _HIDDEN


def muse_nvfp4_s16_prefill_moe(
    x: torch.Tensor,
    local_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_s16: torch.Tensor,
    w2_s16: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    post_norm_weight: torch.Tensor,
    prmt_scales: bool,
    out: torch.Tensor,
) -> torch.Tensor:
    """Same arguments as ``muse_nvfp4_s16._decode_moe``, any token count.

    ``x`` BF16 [M, 4096] after the pre-expert norm; ``local_ids`` int32 [M, 8] (-1: another rank's expert);
    ``topk_weights`` FP32 [M, 8]; ``w13_s16`` [E, 512, 16, 2304]; ``w2_s16`` [E, 256, 16, 2304]; global scales
    FP32 [E]; ``post_norm_weight`` BF16 [4096], the effective (1 + w) gain; ``out`` BF16 [M, 4096].
    """
    m = x.shape[0]
    ints, halves = _workspace_sizes(m)
    ws_i32 = torch.empty(ints, dtype=torch.int32, device=x.device)
    ws_bf16 = torch.empty(halves, dtype=torch.bfloat16, device=x.device)
    _module(prmt_scales).run(
        w13_s16, w2_s16, w13_global_scale, w2_global_scale, post_norm_weight, x, local_ids, topk_weights, out,
        ws_i32, ws_bf16, True,
    )
    return out
