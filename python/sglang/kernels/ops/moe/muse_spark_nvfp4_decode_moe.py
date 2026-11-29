"""Decode / verify NVFP4 Muse experts on Hopper as one persistent kernel per launch.

``muse_spark/nvfp4_moe_k10.cuh`` runs, for up to 256 tokens and this rank's (at most 32) local experts, both
expert GEMMs, the SwiGLU, the post-expert RMS norm and the top-k weighted sum in one launch. Its weights are the
checkpoint's NVFP4 codes and block scales permuted into the kernel's layout by ``pack_experts`` (no requantization):

* per expert, 256-row units of 16 K stages; a stage holds four 64-row warpgroup pieces of 8 KB of codes (one 16 B
  chunk per lane and k16 step group, each 32-bit word the eight E2M1 codes of one MMA k-step re-coded so that four
  masks / shifts give the BF16 A-fragment registers, see ``dq4``) and 1 KB of block-scale bytes;
* block scales as Marlin's byte code (the E5M3 bits of scale * 2^7, ``nvfp4_marlin_process_scales``), which the
  kernel turns into BF16 exactly; a block whose scale is zero or subnormal gets zero codes: Marlin's BF16 operand
  for it underflows to zero (a subnormal scale's byte decodes below 2^-112), so both paths see zero weights;
* W13 rows reordered so that each 16-row block holds 8 gate rows and the matching 8 up rows (``_w13_rows``).

The prefill expansion (``expand_slab``) decodes the same layout into the BF16 operands of the grouped prefill GEMM,
bit for bit the values Marlin multiplies. Adapted from the OKC kernel-track MoE (vjeux/okc-2026, Apache-2.0).
"""

from __future__ import annotations

import functools

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

HIDDEN = 4096
MAX_TOKENS = 256  # tokens per launch of the decode build
# Larger batches run a large build, which reads each weight once per launch: K10_BIG 1 up to 1024 tokens, K10_BIG 2
# (its route-slot rows in global memory) above, in equal launches of up to 2048 tokens.
BIG_MAX_TOKENS = 1024
BIG2_MAX_TOKENS = 2048
# (tokens per launch, build name, entry struct suffix) by K10_BIG
_BUILDS = ((MAX_TOKENS, "decode", ""), (BIG_MAX_TOKENS, "big", "Big"), (BIG2_MAX_TOKENS, "big2", "Big2"))
TOP_K = 8
MAX_LOCAL_EXPERTS = 32
_UNIT_STAGE_BYTES = 36864  # 4 pieces x (8 KB codes + 1 KB scales)


def _scratch_sizes(max_tokens: int) -> tuple[int, int, int]:
    """The kernel's scratch for a build (mirrors k10::NFLAG / JMAX / EMAX / XROWS): flags, y rows, x / inter rows."""
    emax = max_tokens * TOP_K
    jmax = 32 + emax // 64 + 8
    xrows = emax + 8 * jmax + 24 * 32
    return 8 + 2 * 18 * jmax, emax * HIDDEN + 2 * emax, 2 * xrows * HIDDEN


# (h, j0) of the four A registers of a word: rows g + 8 h, k = 4 s + j0 (+ 1 in the upper BF16 half)
_REG_HJ = ((0, 0), (1, 0), (0, 2), (1, 2))


def supports(hidden_size: int, intermediate_size: int, num_local_experts: int, device: torch.device) -> bool:
    return (
        hidden_size == HIDDEN
        and intermediate_size == HIDDEN
        and 0 < num_local_experts <= MAX_LOCAL_EXPERTS
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


@cache_once
def _module(build: int = 0):
    _, name, suffix = _BUILDS[build]
    return load_jit(
        "muse_spark_nvfp4_moe_k10",
        name,
        cuda_files=["muse_spark/nvfp4_moe_k10.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::MuseSparkNvfp4MoeK10{suffix}::run"),
            ("expand", f"sglang::MuseSparkNvfp4MoeK10{suffix}::expand"),
            ("expand_window", f"sglang::MuseSparkNvfp4MoeK10{suffix}::expand_window"),
        ],
        extra_cuda_cflags=["-O3", f"-DK10_BIG={build}"],
    )


@functools.lru_cache(maxsize=None)
def _scratch(device_index: int) -> tuple[torch.Tensor, ...]:
    """One scratch per device, shared by every layer (launches are stream-ordered): each build's flags (zeroed once;
    each launch leaves them ready for the next one; K10_BIG 2's are followed by each CTA's 2 B route-slot rows), then
    the y / x rows the builds share (the large builds keep bf16 y rows only)."""
    device = torch.device("cuda", device_index)
    sizes = [_scratch_sizes(tokens) for tokens, _, _ in _BUILDS]
    tables = torch.cuda.get_device_properties(device).multi_processor_count * BIG2_MAX_TOKENS * TOP_K // 2
    return (
        *(torch.zeros(s[0] + (tables if b == 2 else 0), dtype=torch.int32, device=device) for b, s in enumerate(sizes)),
        torch.zeros(max(sizes[0][1], sizes[1][1] // 2, sizes[2][1] // 2), dtype=torch.float32, device=device),
        torch.zeros(max(s[2] for s in sizes), dtype=torch.bfloat16, device=device),
    )


@functools.lru_cache(maxsize=None)
def _code_masks() -> tuple[int, ...]:
    """XOR mask of each stored code bit, index (register * 2 + upper half) * 4 + bit: every 32-bit word is the XOR of
    its eight codes' bit masks, which ``dq4`` (r0 = q & M, r1 = q << 4 & M, r2 = rotl(q, 10) & M,
    r3 = (q << 6 ^ q >> 2) & M, M = 0x81C081C0) turns back into four BF16x2 registers of E2M1 * 2^-126."""
    mask = 0x81C081C0
    masks = []
    for reg in range(4):
        for up in range(2):
            for out in (6, 7, 8, 15):
                r = [0, 0, 0, 0]
                r[reg] = 1 << (out + 16 * up)
                q = r[0] | (r[1] >> 4) | ((r[2] >> 10) | (r[2] << 22)) & 0xFFFFFFFF
                for dst, src, other in ((25, 31, 33), (17, 23, 25), (9, 15, 17), (1, 7, 9),
                                        (0, 6, 8), (10, 8, 2), (16, 22, 24), (26, 24, 18)):
                    q |= (((r[3] >> src) ^ (q >> other)) & 1) << dst
                decoded = [q & mask, (q << 4) & mask, ((q << 10) | (q >> 22)) & mask, ((q << 6) ^ (q >> 2)) & mask]
                assert decoded == r
                masks.append(q - (1 << 32) if q >= 1 << 31 else q)
    return tuple(masks)


def _w13_rows(inter: int, device: torch.device) -> torch.Tensor:
    """Checkpoint row of each W13 copy row: 16-row block b holds gate rows f(8b + g) then up rows I + f(8b + g),
    f the inverse of the epilogue's column order within 64-column groups, so that the SwiGLU epilogue stores inter
    column f(c) at column c, where the W2 copy expects it."""
    lc = torch.arange(inter, device=device)
    f = (lc & ~63) | ((lc & 56) >> 2) | ((lc & 6) << 3) | (lc & 1)
    f = f.view(inter // 8, 8)
    return torch.stack((f, inter + f), 1).reshape(-1)


def _pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """uint8 [R, K / 2] (two E2M1 codes per byte, low nibble first) -> int32 words [R/16, K/512, 8, 8, 4, 4]:
    (16-row block, w, c, g, t, s) holds rows g, g + 8 at k = 512 w + 64 c + 16 t + 4 s + 0..3."""
    rows = codes.shape[0]
    nib = torch.stack((codes & 0xF, codes >> 4), -1).view(rows // 16, 2, 8, -1, 8, 4, 4, 4)  # rb h g w c t s j
    nib = nib.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int32)  # rb w c g t s h j
    masks = _code_masks()
    word = torch.zeros(nib.shape[:-2], dtype=torch.int32, device=codes.device)
    for reg, (h, j0) in enumerate(_REG_HJ):
        for up in range(2):
            code = nib[..., h, j0 + up]
            for bit in range(4):
                word ^= ((code >> bit) & 1) * masks[(reg * 2 + up) * 4 + bit]
    return word


def _marlin_scale_bytes(scales: torch.Tensor) -> torch.Tensor:
    """E4M3 block scales -> Marlin's byte code: bits 14..7 of the FP16 value of |scale| * 2^7 (lossless)."""
    half = (scales.to(torch.float16) * 128.0).view(torch.int16)
    return ((half >> 7) & 0xFF).to(torch.uint8)


def _unit_copy(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """One expert's [R, K / 2] codes and [R, K / 16] scales -> [R / 256 units][16 stages][4 pieces][9216 B]."""
    rows, k = codes.shape[0], codes.shape[1] * 2
    units = rows // 256
    sb = _marlin_scale_bytes(scales)
    zero = sb < 0x80  # zero / subnormal scales: zero weights on Marlin's path (see the module docstring)
    if bool(zero.any()):
        codes = codes.view(rows, k // 16, 8).masked_fill(zero.unsqueeze(-1), 0).view(rows, k // 2)
    w = _pack_codes(codes).view(rows // 16, 8, 8, 8, 4, 4)       # rb, w, c, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).reshape(units, 4, 4, 16, 4, 4, 32)  # ub, piece, warp, stage, grp, s, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()               # ub, stage, piece, grp, warp, lane, s
    cb = w.view(torch.uint8).view(units, 16, 4, 8192)
    s = sb.view(units, 4, 4, 2, 8, 16, 4, 4)                      # ub, piece, warp, h, g, stage, grp, t
    s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).reshape(units, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).view(-1)


@torch.no_grad()
def pack_experts(
    w13: torch.Tensor, w13_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint NVFP4 experts (w13 uint8 [E, 2I, H / 2] gate rows then up rows, w2 [E, H, I / 2], E4M3 scales
    [..., K / 16]) -> the kernel's W13 / W2 copies, uint8 [E, bytes]."""
    experts, inter = w13.shape[0], w13.shape[1] // 2
    rows13 = _w13_rows(inter, w13.device)
    out13 = torch.empty((experts, 2 * inter // 256 * 16 * _UNIT_STAGE_BYTES), dtype=torch.uint8, device=w13.device)
    out2 = torch.empty((experts, w2.shape[1] // 256 * 16 * _UNIT_STAGE_BYTES), dtype=torch.uint8, device=w2.device)
    for e in range(experts):
        out13[e] = _unit_copy(w13[e].index_select(0, rows13), w13_scale[e].view(torch.uint8).index_select(0, rows13)
                              .view(torch.float8_e4m3fn))
        out2[e] = _unit_copy(w2[e], w2_scale[e])
    return out13, out2


def experts_forward(
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Sum over each token's local routes of topk_weight * rmsnorm(expert(x) * norm_weight), BF16 [M, H].

    ``local_topk_ids``: int32 [M, 8], the local expert of each route, -1 for other ranks' experts; global scales
    FP32 [E]; ``norm_weight``: the post-expert norm's effective BF16 weight. Graph-capturable."""
    num_tokens = hidden_states.shape[0]
    out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=hidden_states.device)
    *flags, ybuf, xbuf = _scratch(hidden_states.device.index)
    # one decode launch up to 256 tokens, one K10_BIG 1 launch up to 1024, else equal K10_BIG 2 launches
    build = 0 if num_tokens <= MAX_TOKENS else 1 if num_tokens <= BIG_MAX_TOKENS else 2
    launches = -(-num_tokens // _BUILDS[build][0])
    chunk = -(-num_tokens // launches)
    module = _module(build)
    for m0 in range(0, num_tokens, chunk):
        m1 = min(num_tokens, m0 + chunk)
        module.run(w13, w2, w13_global_scale, w2_global_scale, norm_weight, hidden_states[m0:m1],
                   local_topk_ids[m0:m1], topk_weights[m0:m1], out[m0:m1], flags[build], ybuf, xbuf, eps)
    return out


def expand_slab(
    weights: torch.Tensor, gated: bool, slab: int, out: torch.Tensor, *, paired: bool = False, bounds=None
) -> None:
    """BF16 operands of slab ``slab`` in out [E, rows, K]: Marlin's exact E2M1 * block scale * 2^-119.
    W13 (``gated``): 4 slabs of 1024 inter columns, gate rows then up rows, or adjacent gate/up
    pairs with ``paired=True`` for the fused prefill epilogue. W2: 2 slabs of 2048 rows."""
    if bounds is None:
        _module().expand(weights, out, slab, gated, paired)
    else:
        _module().expand_window(weights, out, slab, gated, paired, bounds)
