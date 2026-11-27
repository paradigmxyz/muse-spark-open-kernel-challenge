# Portions Copyright 2026 vjeux, https://github.com/vjeux/okc-2026, licensed under the Apache License,
# Version 2.0.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Origin: vjeux/okc-2026 commit f35a41ee1c13e316dabbf772830d47b23b453393,
# muse_prefill_layer.py, _repack.
# Modified for SGLang: chunked expert repacking and integer bit placement.

"""Grouped NVFP4 (W4A16) routed experts for sm_90 (`moe/nvfp4_grouped_sm90.cuh`).

The expert weights are the register A operand of wgmma (128 weight rows per work item,
tokens on N), decoded from FP4 in registers. Layout per expert: [N / 128 n-tiles,
64 k-stages, 4608 bytes]; each block holds 4096 code bytes (the bits of every code
pre-placed for a one-rotate decode) and the 512 E4M3 block scales of its 128 rows x 64
columns. GEMM1 n-tiles pair gate row c with up row c in the same thread.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_activation_cuda_cflags,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

LOCAL_EXPERTS = 32
TOP_K = 8
HIDDEN = 4096
# route_kernel's split (nvfp4_grouped_sm90.cuh): 1024 threads, 32 warps; each warp takes
# ceil(T / 128) blocks of 32 routes and walks them 4 blocks per iteration.
ROUTE_BLOCK_TOKENS = 1024 // TOP_K  # T that gives every warp one block
ROUTE_STEP_TOKENS = 4 * ROUTE_BLOCK_TOKENS  # T that gives every warp one full iteration
_K_STAGES, _BLOCK_BYTES = 64, 4608
# From this token count remainder tiles use the FINE instantiation (160/192-wide tiles);
# the crossover is the public kernel author's (vjeux/okc-2026 @f35a41e).
FINE_MIN_TOKENS = 2048
# Up to this token count remainder tiles may be 8 or 16 rows (the kernel's third
# instantiation): decode and verify batches, where a local expert holds T / 32 rows
# on average. Not a measured crossover; larger batches keep the plans above.
NARROW_MAX_TOKENS = 256
# Marlin's processed global scale bf16(gs) * 2^119, applied as Marlin applies it;
# the kernel's FP32 cs = scale * 128 stays finite for bf16(gs) < 4.
MARLIN_SCALE_SHIFT = 2.0**119
MAX_GLOBAL_SCALE = 4.0

# Nibble slot i -> bit positions of (m0, m1, m2, sign) in the 32-bit word (convert8).
_CODE_POS = {
    3: (6, 7, 8, 15), 7: (22, 23, 24, 31), 2: (2, 3, 4, 11), 6: (18, 19, 20, 27),
    1: (28, 29, 30, 5), 5: (12, 13, 14, 21), 0: (0, 1, 26, 9), 4: (16, 17, 10, 25),
}  # fmt: skip
# Word slot s = (half, hk, b) in that order -> nibble slot.
_SLOT_NIBBLE = (3, 7, 1, 5, 2, 6, 0, 4)


@cache_once
def _jit_module(with_experts: bool) -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    cls = f"sglang::nvfp4_grouped::GroupedExperts<{args}>"
    wrappers = [("plan", f"{cls}::plan")]
    if with_experts:
        wrappers.append(("experts", f"{cls}::experts"))
    # silu_and_mul's flags: the GEMM1 epilogue's expf and division equal its bits only with
    # --use_fast_math; FTZ elsewhere reaches no output (Marlin's carrier step is mul.rn).
    return load_jit(
        "nvfp4_grouped_sm90",
        *args,
        str(int(with_experts)),
        cuda_files=["moe/nvfp4_grouped_sm90.cuh"],
        cuda_wrappers=wrappers,
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


def decodes_like_marlin(weight: torch.Tensor, scale: torch.Tensor) -> bool:
    """True if every 16-code block decodes to Marlin's weights in the kernel's decode.

    That holds for any codes under positive normal E4M3 scale bytes 0x08..0x7E, and for
    +-0 codes under zero or positive subnormal bytes 0x00..0x07 (Marlin's processed
    scales round those weights to 0; the fast decode's scale is finite and positive).
    The fast decode turns 0x80 into infinity (0 x inf = NaN), 0x81..0x87 into NaN and
    other negative bytes into negative scales, so NaN and negative bytes never pass.
    """
    u8 = scale.view(torch.uint8)
    normal = (u8 >= 0x08) & (u8 <= 0x7E)
    if bool(normal.all()):
        return True
    if bool((u8 > 0x7E).any()):
        return False
    nonzero_codes = (weight.view(*u8.shape, 8) & 0x77).amax(-1) > 0
    return not bool((nonzero_codes & ~normal).any())


def kernel_global_scale(global_scale: torch.Tensor) -> Optional[torch.Tensor]:
    """Marlin's processed global scale, bf16(gs) * 2^119 in FP32; None out of range."""
    gs = global_scale.to(torch.bfloat16).float()
    if not bool(((gs >= 0) & (gs < MAX_GLOBAL_SCALE)).all()):
        return None  # negative, NaN, or past the kernel's FP32 range
    return (gs * MARLIN_SCALE_SHIFT).contiguous()


def _row_order(n: int, gated: bool, device) -> torch.Tensor:
    if not gated:
        return torch.arange(n, device=device)
    # n-tile t: gate rows 64t..64t+63 and up rows n/2+64t..; 8 of each per 16-row slice
    nt = torch.arange(n // 128, device=device).view(-1, 1, 1)
    q = torch.arange(8, device=device).view(1, 8, 1)
    lr = torch.arange(16, device=device).view(1, 1, 16)
    up = n // 2 + 64 * nt + 8 * q + lr - 8
    return torch.where(lr < 8, 64 * nt + 8 * q + lr, up).reshape(-1)


def repack_nvfp4_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    gated: bool,
    experts_per_chunk: int = 2,
) -> torch.Tensor:
    """uint8 [E, N, 2048] + E4M3 [E, N, 256] scales -> uint8 [E, N / 128, 64, 4608]."""
    num_experts, n, half_k = weight.shape
    assert half_k * 2 == HIDDEN and n % 128 == 0, weight.shape
    assert scale.shape == (num_experts, n, HIDDEN // 16), scale.shape
    nt, dev = n // 128, weight.device
    rows = _row_order(n, gated, dev)
    pos = [_CODE_POS[i] for i in _SLOT_NIBBLE]
    out = torch.empty(
        (num_experts, nt, _K_STAGES, _BLOCK_BYTES), dtype=torch.uint8, device=dev
    )
    for e0 in range(0, num_experts, experts_per_chunk):
        c = min(experts_per_chunk, num_experts - e0)
        w = weight[e0 : e0 + c].index_select(1, rows)
        # rows [nt, wg, w, half, g], k [ks, j, hk, t, b]
        # -> [nt, ks, wg, w, g, t, j, (half, hk, b)]
        codes = torch.stack((w & 15, w >> 4), dim=-1)
        codes = codes.view(c, nt, 2, 4, 2, 8, _K_STAGES, 4, 2, 4, 2)
        codes = codes.permute(0, 1, 6, 2, 3, 5, 9, 7, 4, 8, 10)
        codes = codes.reshape(c, nt, _K_STAGES, 2, 4, 8, 4, 4, 8)
        words = torch.zeros(codes.shape[:-1], dtype=torch.int64, device=dev)
        for s in range(8):
            slot = codes[..., s].to(torch.int64)
            for b in range(4):
                words |= ((slot >> b) & 1) << pos[s][b]
        del codes, slot
        word_bytes = torch.stack([(words >> 8 * i) & 0xFF for i in range(4)], dim=-1)
        out[e0 : e0 + c, :, :, :4096] = word_bytes.view(c, nt, _K_STAGES, 4096)
        del words, word_bytes
        sf = scale[e0 : e0 + c].view(torch.uint8).index_select(1, rows)
        sf = sf.view(c, nt, 2, 4, 2, 8, _K_STAGES, 4).permute(0, 1, 6, 2, 3, 5, 7, 4)
        out[e0 : e0 + c, :, :, 4096:] = sf.reshape(c, nt, _K_STAGES, 512)
    return out


def _max_padded_rows(num_routes: int, narrow: bool) -> int:
    active_experts = min(LOCAL_EXPERTS, num_routes)
    # Every plan pads each live expert by at most 63 rows.
    bound = num_routes + 63 * active_experts
    if narrow:
        # An expert with c live rows consumes at most min(8*c, 2*c + 6)
        # rows, including a possible split remainder. Empty experts use zero.
        bound = min(bound, 8 * num_routes, 2 * num_routes + 6 * active_experts)
    return bound


def grouped_expert_rows(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    expert_map: torch.Tensor,
    num_sms: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Local routes' expert outputs: (y [rows, H] BF16, row [T, 8], local id [T, 8]).

    w13_scale / w2_scale: kernel_global_scale of the per-expert global scales. Routes
    with local id -1 have row -1. Matches Marlin's rows up to FP32 accumulation order
    while the FP32 sums stay finite: |sum| < 2^135, true for RMS-normalized inputs.
    """
    num_tokens = hidden_states.shape[0]
    dev = hidden_states.device
    routes = num_tokens * TOP_K
    fine = num_tokens >= FINE_MIN_TOKENS
    narrow = num_tokens <= NARROW_MAX_TOKENS
    max_rows = _max_padded_rows(routes, narrow)
    max_tiles = routes // 32 + 64
    # One int32 arena: tiles (16-byte rows) first, then work counters and route maps.
    sizes = (4 * max_tiles, 1 + max_tiles, routes, routes, routes)
    sizes += (LOCAL_EXPERTS, LOCAL_EXPERTS, LOCAL_EXPERTS, 1)
    ints = torch.empty(sum(sizes), dtype=torch.int32, device=dev)
    split = torch.split(ints, sizes)
    tiles, zero, lid, pos, rrow, counts, offsets, rows, ntiles = split
    acts = torch.empty((3, max_rows, HIDDEN), dtype=torch.bfloat16, device=dev)
    lid, rrow = lid.view(num_tokens, TOP_K), rrow.view(num_tokens, TOP_K)
    module = _jit_module(True)
    tiles, pos = tiles.view(max_tiles, 4), pos.view(num_tokens, TOP_K)
    module.plan(
        topk_ids, expert_map, hidden_states, lid, pos, counts, zero,
        acts[0], rrow, offsets, tiles, ntiles, rows, fine, narrow,
    )  # fmt: skip
    module.experts(
        w13, w2, acts[0], acts[1], acts[2], tiles, ntiles,
        w13_scale, w2_scale, zero, num_sms, fine, narrow,
    )  # fmt: skip
    return acts[2], rrow, lid


__all__ = [
    "LOCAL_EXPERTS",
    "TOP_K",
    "HIDDEN",
    "ROUTE_BLOCK_TOKENS",
    "ROUTE_STEP_TOKENS",
    "FINE_MIN_TOKENS",
    "NARROW_MAX_TOKENS",
    "decodes_like_marlin",
    "kernel_global_scale",
    "repack_nvfp4_weight",
    "grouped_expert_rows",
]
