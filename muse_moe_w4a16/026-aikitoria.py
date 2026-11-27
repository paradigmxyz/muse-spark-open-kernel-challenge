# okc: problem=muse_moe_w4a16
# Native source below: a "// name" line opens each part, a section label of this one file, not a file to open.
"""Routed experts (EP8, 32 local experts), NVFP4 weights x BF16 activations: one kernel launch per call up to 384 tokens,
one per chunk above that.

Three native extensions, built at import:
- static one-tile: StaticOneTile at 1..16 tokens (experts cut into contexts of <= 8 route rows, one 8-token n-tile per
  unit; static four-segment schedule, activation stager warp, tagged GEMM2 rows) and StaticTwoTile at 17..32 tokens
  (contexts of <= 16 rows, two n-tiles per unit from one read);
- stream: the mma.sync unit-stream kernel for 33..63 tokens and tails below 64, and the exact path for weights whose
  scale bytes rule out the PRMT scale build;
- wgmma-stream: the stream-K kernel with wgmma on the K-permuted weight copy with packed scale bytes, chunks of 64..384
  tokens.
Each kernel's source opens with its operating model, the _expert_layout_ host code with the weight layouts. prepare()
only relays out experts 0..31: codes and scale bytes reordered and, in the wgmma-stream copy, scale bytes stored as a
base + 5-bit offsets and on some weights an expert's SwiGLU units moved, all lossless; NVFP4 stays NVFP4, the FP32 global
scales and the BF16 norm weight are kept as given. prepare() gets no config, so like baseline.py's it packs that one ep8
slice, the only one with fast kernels. Any other expert split (another rank's slice, sharding "full") runs a plain
PyTorch path over the weights as given, every local expert on every token.

Terms across the kernels:
- GEMM1 = phase A = phase 0 = A units: x @ W13^T, then SwiGLU into inter. GEMM2 = phase B = phase 1 = B units: inter @ W2^T,
  then y * (1 + w). (Next to an MMA, A and B are its operands: weights and activations. G1 and G2 are unrelated: the
  static kernels' two groups of contexts.)
- unit: the weight rows x all of K a kernel loads and multiplies as one piece, 16 rows in the static and stream kernels,
  256 in wgmma-stream. stage: 256 K of a unit. n-tile: the 8 activation rows one m16n8k16 step multiplies. context: route
  rows of one expert that share one pass over its units. A route row: one (token, local expert) pair.
- inter: the SwiGLU rows, BF16. z, route_out: the y * (1 + w) rows per route. RMSNorm then needs only their sums of squares.
- PRMT scale build: one byte permute + one IMAD from an E4M3 byte to a BF16 value, exact only for positive normal bytes.
- stager: a helper warp bulk-copying activation rows into shared memory. tagged word: one 64-bit store of (value, launch
  tag), so a reader that sees the tag sees the value. stream-K: each CTA takes a contiguous stage range, so a unit can be
  cut along K between CTAs, its partial sums meeting in global memory.

The kernels' unit loops and epilogues look alike and stay apart: each has its own warp roles and register budget, and a
call or a merged path makes ptxas spill or serialize. Each embedded source opens with a // path line: a section label,
no such file ships. Names keep a prefix per source (_expert_layout_) so the sources can share one file.
"""

# Accuracy and determinism: where this file's arithmetic differs from the reference, and
# what a failed wait does. Routing is an input here, so nothing in this file selects
# experts.
#
# Allowed by a published rule:
# - Fast exp and divide in SwiGLU, rsqrtf in the RMSNorm: all kernels. "You can use
#   approximate math as long as it's accurate to BF16 precision. This permits the GPU's
#   fast exp, tanh, rsqrt and the like."
# - Values kept in FP32 where SGLang rounds to BF16: "Activations stay in BF16 or FP32
#   wherever SGLang's kernel keeps them in BF16". All kernels: gate and up (the SwiGLU
#   output is BF16, as in SGLang), 1 + w. StaticOneTile and the stream kernel: also
#   y * (1 + w).
# - Weights repacked: stream units; a K-permuted copy whose scale bytes are 5-bit offsets
#   from a base. "You can repack the weights and compress them losslessly".
#
# Allowed by a direct organizer answer:
# - Those two layouts at once, each for its own batch sizes. Third of three questions,
#   "may prepare keep several lossless layouts of the same weights at once, each used for
#   different shapes (e.g. one for small batches, one for large)?", answered in
#   #muse-open-kernel-challenge on Slack (Nov 4): "Yes, yes, and yes for the kernels
#   challenges".
# - y * (1 + w) rounded to BF16 before the weighted sum (SGLang's y is BF16, baseline.py):
#   StaticTwoTile, wgmma-stream. Answered in #muse-open-kernel-challenge on Slack, Nov 4,
#   to "SGLang rounds the expert output y to BF16 and then multiplies by the BF16 norm
#   weight (1+w) in FP32. May a kernel keep y in FP32 and round y*(1+w) to BF16 instead?
#   The path has the same number of BF16 roundings, and outputs stay within tolerance, but
#   that value is FP32 in SGLang.": "Yes".
# - Run-to-run differences from merge order. Stream kernel: a route's FP32 sum of squares
#   is added with atomics in completion order. wgmma-stream: a unit cut between CTAs
#   adds its FP32 partials with atomics in arrival order, which can change the sum only
#   with three or more shares. StaticOneTile and StaticTwoTile: none. Answered in
#   #muse-open-kernel-challenge on Slack (Nov 3), in these words: "run-to-run
#   nondeterminism as fine as long as calls are within the tolerances".
#
# Our reading, no rule or answer names these:
# - The repacking makes FP32 accumulation run in a different K order from SGLang's.
# - Global scales multiply a unit's FP32 sums, removing the kernels' 2^-62 bias in the same
#   step; the reference multiplies each weight by its global scale. The same numbers, FP32
#   rounding aside.
# - On weights whose scale bytes the wgmma-stream copy cannot hold in its order (some weights, more often when block
#   scales vary widely), that copy moves some SwiGLU intermediate units of an expert: W13's gate and up rows with W2's
#   columns, the same numbers. y is the same function of x; only FP32 summation orders change. We read that as lossless
#   repacking. If it finds no order, >= 33 tokens run the stream kernel, also exact.
# - The rounded kernels' sum of squares: StaticTwoTile from the unrounded values,
#   wgmma-stream from the rounded ones.
#
# Failed waits, on a protocol bug or a CTA that never runs (no launch requests
# co-residency: with grid <= SM count on an otherwise idle GPU every CTA is resident
# without it, and all the kernels rely on that):
# - Wrong output with no signal. Stream kernel: the GEMM2 sentinel polls and done2 waits
#   give up after about 0.5 s and go on. StaticOneTile, StaticTwoTile: the stager's
#   done-counter wait and the final's tag polls give up after SPIN_LIMIT polls and set
#   counters[ERROR_WORD], which nothing reads.
# - A hang until the caller's timeout. wgmma-stream: all its waits are unbounded. The
#   other kernels: mbarrier waits, and the stream kernel's slot tag polls.
#
# Measured relative L2 error against the FP32 reference, bound 1.5e-2 (any row 7.5e-2),
# worst of 20 checks per batch size:
#   tokens     1        8        16       32       128      256
#   error      2.73e-3  2.58e-3  2.58e-3  3.27e-3  3.25e-3  3.27e-3
#   worst row  2.73e-3  2.72e-3  2.76e-3  3.46e-3  3.81e-3  4.01e-3

from typing import TypedDict

import torch

from nvfp4 import dequantize


class Weights(TypedDict):
    w13: torch.Tensor  # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor  # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor  # float32 [256]
    w2: torch.Tensor  # uint8 [256, H, I/2]
    w2_sf: torch.Tensor  # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor  # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor  # int32 [M, 8]
    topk_weights: torch.Tensor  # float32 [M, 8]
    config: Config


# Extension building.
import concurrent.futures as _extension_futures

from torch.utils.cpp_extension import load_inline as _extension_load_inline

_extension_SM90A = "-gencode=arch=compute_90a,code=sm_90a"
# Host symbols of CUDA translation units stay private to their .so: an extern template's function-local static is
# STB_GNU_UNIQUE otherwise, one copy for every extension in the process, and a second module that builds the same
# launcher skips its once-only setup. Host-only flag: device code is unaffected.
_extension_HIDDEN = "-Xcompiler=-fvisibility=hidden"


def _extension_build(name, cpp, cuda=None, functions=None, nvcc=("-O3", _extension_SM90A), **kw):
    """One extension. `cpp` holds the declarations / bindings (g++), `cuda` the device code (nvcc with `nvcc` flags,
    which decide the generated code and so stay the caller's choice); any other load_inline keyword passes through.
    """
    if cuda:
        kw["cuda_sources"] = cuda
        kw["extra_cuda_cflags"] = [*nvcc, _extension_HIDDEN]

    # The g++ binding TUs include the same shared headers (inline launchers with function-local statics), so they are
    # hidden too; pybind11's module entry point is explicitly exported and stays visible.
    kw["extra_cflags"] = [*kw.get("extra_cflags", ()), "-fvisibility=hidden"]

    return _extension_load_inline(name=name, cpp_sources=cpp, functions=functions, verbose=False, **kw)


def _extension_build_all(problem, jobs):
    """{key: build callable taking the extension name} -> {key: module}, all built concurrently (each nvcc / g++ is
    its own process, so threads overlap them); called once at import, so no extension compiles later. The extension of
    `key` is named f"{problem}_{key}"."""
    with _extension_futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {key: pool.submit(job, f"{problem}_{key}") for key, job in jobs.items()}
        return {key: future.result() for key, future in futures.items()}


# Weight layouts and scratch of the NVFP4 MoE kernels, every name prefixed _expert_layout_.
#
# Each kernel multiplies in its own K and row order, so the layouts reorder codes and scale bytes to match it: stream
# units for the mma.sync kernels, the wgmma-stream copy for the wgmma kernel, one code word format for both.
#
# NVFP4 stays NVFP4: E2M1 codes and E4M3 block scale bytes, reordered; the FP32 global scales and the BF16 post-norm
# weight are used as given. Two things go beyond a reorder, both lossless. A packed copy stores a slice's scale bytes as
# a base byte + 5-bit offsets (byte = base + offset). Where one base cannot hold a slice, it may move an expert's SwiGLU
# intermediate units (W13's gate and up rows with W2's columns, the same y: _expert_layout_fit_scale_units).
# Expert e of a weights dict is local expert e of the kernels; every packer covers experts 0..31 of the dict it gets.
#
# Code words (every kernel): one int32 holds the 8 E2M1 codes one lane needs for one m16n8k16 step, placed for DQ7, the
# name of the decode ptx::DecodeE2m1 (7 ALU ops + 2 IMAD.SHL). The stream units and the wgmma-stream copy share the same
# words (_expert_layout_code_words). Word (w, c, g, t, s) of 16-row block rb:
#   rows    16 rb + g in registers R = 0, 2; 16 rb + g + 8 in R = 1, 3
#   K       512 w + 64 c + 16 t + 4 s + j, with j = 2 (R >> 1) + upper bf16 half
#   lane    (g, t), which thus owns 16-K scale block 4 (8 w + c) + t for a whole 64-K group
# _expert_layout_DQ7_POSITIONS[(R, upper half, code bit)] is the bit of a code in the word: DecodeE2m1 reads R0 = word,
# R1 = word << 4, R2 = rotl(word, 10), R3 = word << 6 (rotl 14 for the e1 bits), masking output bits 6, 7, 8, 15 (+16).
# The activations follow this K order (registers for mma.sync, the B tile for wgmma). Layouts:
#   stream units   [expert][16-row unit][16 stages][2048 B words (c4, lane, s) + 256 B scales (lane, c4, row g / g + 8)]
#                  W13 units are 8 gate + the matching 8 up rows (_expert_layout_gate_up_rows), W2 units 16 consecutive rows; read by
#                  the stream kernel, StaticOneTile and StaticTwoTile
#   wgmma-stream   [256-row unit][16 stages][4 warpgroups][8 KB words (grp, warp, lane, s) + 1 KB scales (grp, warp, g, t, h)],
#                  then _expert_layout_wgmma_pack_scales: each warp slice's scale bytes as 5-bit offsets, 8864 B per
#                  warpgroup, one 35,456 B bulk copy per stage. A slice too wide for one base byte gets one per half of its
#                  rows; a half still too wide moves that expert's intermediate units (_expert_layout_fit_scale_units)

_expert_layout_HIDDEN = 4096  # d_hidden = d_expert (the kernels are specialized for it)
_expert_layout_LOCAL_EXPERTS = 32  # local experts (the kernels' route bitmasks)
_expert_layout_STREAM_MAX_TOKENS = 512  # stream kernel: tokens per launch (its MAX_TOKENS; sizes its scratch)
_expert_layout_WGMMA_MIN_TOKENS = 64  # wgmma-stream kernel: okc::MIN_TOKENS <= M <= okc::MAX_TOKENS
_expert_layout_WGMMA_MAX_TOKENS = 384  # sizes its tables and scratch; a larger batch runs in chunks
_expert_layout_WGMMA_FIXUP_SLOTS = 160  # okc::FIXUP_SLOTS per phase: the kernel needs >= grid + 1
_expert_layout_STATIC_MAX_TOKENS = 32  # StaticOneTile and StaticTwoTile: the tokens their scratch holds
_expert_layout_SCALE_SPAN = 31  # the widest span of scale bytes a packed copy's 5-bit offsets hold


def _expert_layout_dq7_positions():
    pos = {}
    for register in range(4):
        for upper_half in range(2):
            for code_bit, output_bit in enumerate((6, 7, 8, 15)):
                rotation = (0, 28, 22, 18 if code_bit == 2 else 26)[register]
                pos[(register, upper_half, code_bit)] = (output_bit + 16 * upper_half + rotation) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_expert_layout_DQ7_POSITIONS = _expert_layout_dq7_positions()


def _expert_layout_words_from_codes(code):
    """int32 words from code(register, upper_half) -> int64 tensor of E2M1 codes (one per word), each placed at _expert_layout_DQ7_POSITIONS."""
    word = None
    for register in range(4):
        for upper_half in range(2):
            codes = code(register, upper_half)
            if word is None:
                word = torch.zeros(codes.shape, dtype=torch.int64, device=codes.device)
            for code_bit in range(4):
                word |= ((codes >> code_bit) & 1) << _expert_layout_DQ7_POSITIONS[
                    (register, upper_half, code_bit)
                ]
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)


def _expert_layout_code_words(codes, rows):
    """codes uint8 [R0, K/2] of one expert (two codes per byte, low first), rows: row order (R rows) -> int32
    [R/16, 8 (w), 8 (c), 8 (g), 4 (t), 4 (s)], the shared code words of the header comment."""
    row_codes = codes.index_select(0, rows)
    nibbles = torch.stack((row_codes & 0xF, row_codes >> 4), -1).reshape(row_codes.shape[0], -1)
    ordered = (
        nibbles.view(-1, 2, 8, 8, 8, 4, 4, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
    )  # rb, w, c, g, t, s, h, j
    return _expert_layout_words_from_codes(
        lambda register, upper_half: ordered[..., register & 1, 2 * (register >> 1) + upper_half]
    ).contiguous()


def _expert_layout_gate_up_rows(dev):
    """W13 row order of every layout: per 16-row block 8 gate rows then the matching 8 up rows."""
    row_block = torch.arange(_expert_layout_HIDDEN // 8, device=dev)
    row_in_block = torch.arange(8, device=dev)
    return torch.stack(
        (
            8 * row_block[:, None] + row_in_block[None, :],
            _expert_layout_HIDDEN + 8 * row_block[:, None] + row_in_block[None, :],
        ),
        1,
    ).reshape(-1)


def _expert_layout_scales_prmt_exact(*scale_tensors):
    """The PRMT scale build of a kernel's fast path (one byte permute + one IMAD from an E4M3 byte to a BF16 value) is
    exact only when every block-scale byte is a positive normal E4M3 value (0x08..0x7E); otherwise the weights need an
    exact scale decode."""
    for scale in scale_tensors:
        scale_bytes = scale.contiguous().view(torch.uint8)
        if bool(((scale_bytes < 0x08) | (scale_bytes > 0x7E)).any()):
            return False
    return True


def _expert_layout_pack_stream_units(codes, scales, rows):
    """One expert's matrix -> stream units uint8 [R/16, 36864]."""
    n_units = rows.numel() // 16
    code_bytes = _expert_layout_code_words(codes, rows).view(torch.uint8).view(n_units, 16, 2048)
    row_scales = scales.view(torch.uint8).index_select(0, rows)
    scale_bytes = (
        row_scales.reshape(n_units, 2, 8, 16, 4, 4)
        .permute(0, 3, 2, 5, 4, 1)
        .contiguous()
        .view(n_units, 16, 256)
    )  # U, st, g, t, c4, rho
    return torch.cat((code_bytes, scale_bytes), dim=2).contiguous().view(n_units, 36864)


def _expert_layout_pack_wgmma_units(codes, scales, rows):
    """One expert's matrix -> wgmma-stream copy uint8 [R/256 * 16 * 4 * 9216]: warpgroup q owns rows 64 q..64 q + 63 of a
    256-row unit; stage st holds k16 steps 16 st + 4 grp + s (lane (g, t) multiplies by one 16-K scale block in all 4
    steps of a 64-K group)."""
    n_rows = rows.numel()
    n_blocks, n_wgmma_units = n_rows // 16, n_rows // 256
    words = _expert_layout_code_words(codes, rows).view(n_blocks, 8, 8, 8, 4, 4)  # rb16, w8, c8, g, t, s
    words = (
        words.permute(0, 1, 2, 5, 3, 4).contiguous().view(n_blocks, 256, 32)
    )  # rb16, k16 step (w8, c8, s), lane (g, t)
    words = words.view(n_wgmma_units, 4, 4, 16, 4, 4, 32)  # ub, q, warp, st, grp, s, lane
    words = words.permute(0, 3, 1, 4, 2, 6, 5).contiguous()  # ub, st, q, grp, warp, lane, s
    code_bytes = words.view(torch.uint8).view(n_wgmma_units, 16, 4, 8192)
    scale_bytes = scales.view(torch.uint8).index_select(0, rows)  # [R, 256]: one byte per row per 16 K
    scale_bytes = scale_bytes.view(n_wgmma_units, 4, 4, 2, 8, 16, 4, 4)  # ub, q, warp, h, g, st, grp, t
    scale_bytes = (
        scale_bytes.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(n_wgmma_units, 16, 4, 1024)
    )  # ub, st, q, grp, warp, g, t, h
    return torch.cat([code_bytes, scale_bytes], dim=3).contiguous().view(-1)


def _expert_layout_stream_state(weights, exact, max_tokens=_expert_layout_STREAM_MAX_TOKENS):
    """The stream kernel's state for local experts 0..31: units w13 [32, 512, 36864] / w2 [32, 256, 36864], global
    scales and norm weight as given (indexed by local id), scratch, all valid for a first call. exact: the weights fail
    _expert_layout_scales_prmt_exact (launch the exact build). max_tokens: the caller's largest launch (<= the kernel's MAX_TOKENS);
    inter / expert_rows are only touched at route rows < 8 M and sized by it, the counters and sums of squares by MAX_TOKENS.
    """
    assert 0 < max_tokens <= _expert_layout_STREAM_MAX_TOKENS
    dev = weights["w13"].device
    rows13 = _expert_layout_gate_up_rows(dev)
    rows2 = torch.arange(_expert_layout_HIDDEN, device=dev)
    max_routes = _expert_layout_STREAM_MAX_TOKENS * 8
    max_contexts = 32 + max_routes // 16
    return {
        "w13": torch.stack(
            [
                _expert_layout_pack_stream_units(weights["w13"][e], weights["w13_sf"][e], rows13)
                for e in range(_expert_layout_LOCAL_EXPERTS)
            ]
        ),
        "w2": torch.stack(
            [
                _expert_layout_pack_stream_units(weights["w2"][e], weights["w2_sf"][e], rows2)
                for e in range(_expert_layout_LOCAL_EXPERTS)
            ]
        ),
        "w13_gs": weights["w13_gs"].float().contiguous(),
        "w2_gs": weights["w2_gs"].float().contiguous(),
        "norm_weight": weights["post_norm_w"].contiguous(),
        # NaN sentinel (0xFFFF): GEMM2 consumers poll for GEMM1 results; the kernel restores it after use
        "inter": torch.full((8 * max_tokens, _expert_layout_HIDDEN), -1, dtype=torch.int16, device=dev).view(
            torch.bfloat16
        ),
        "expert_rows": torch.empty((8 * max_tokens, _expert_layout_HIDDEN), dtype=torch.float32, device=dev),
        "sum_squares": torch.zeros(
            (2 * max_routes,), dtype=torch.float32, device=dev
        ),  # one copy per launch parity
        # [0] CTAs started, [1] launch parity, then from 128 two sets (one per launch parity) of done2[32] | ctr[2][max_contexts]
        "counters": torch.zeros((128 + 2 * (32 + 2 * max_contexts),), dtype=torch.int32, device=dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
        "exact": int(exact),
    }


def _expert_layout_stream_gemm1_loads(m):
    """Weight loads in flight per CTA in the stream kernel's GEMM1 at m tokens (a shape-only choice): at large m (compute-bound,
    many contexts) one load in flight is faster."""
    return 1 if m >= 128 else 2


def _expert_layout_fit_scale_units(row_low, row_high, w2_ranges):
    """One expert's scale bytes as int32 -> (units [4096], blocks [256]): the order of the SwiGLU's intermediate units and of
    W2's 16-column scale blocks after which every range of bytes that shares a base byte in a packed copy spans at most
    _expert_layout_SCALE_SPAN; None if no such order is found. A packed copy's slices hold 256 / n_slices scale blocks.
    row_low, row_high [ranges per warp, unit, n_slices]: each unit's smallest and largest byte of W13 in a range and slice.
    w2_ranges [range, row, block]: W2's bytes, rows grouped by the range that holds them.

    y = W2 (silu(gate) * up) does not care about the units' order: unit u moved to position p, in W13's gate and up rows and
    in W2's columns, gives the same y in other FP32 summation orders, from the same numbers. W2's 16 columns of a block share
    a scale, so a unit stays in its block. A slice of W13 changes when two units of a block change warps (W2's scale bytes
    do not move); a slice of W2 changes when two blocks change slices (W13's slices move whole). So the two searches do
    not disturb each other. Left without a fit: extremes in one unit's rows of a W13 range and slice, or in one W2 block
    and range."""
    dev = row_low.device
    n_slices = row_low.shape[2]
    slice_blocks = 256 // n_slices
    units = torch.arange(_expert_layout_HIDDEN, device=dev)
    warp_low = row_low.view(-1, 512, 8, n_slices).amin(2)
    warp_high = row_high.view(-1, 512, 8, n_slices).amax(2)
    wide_warps = (warp_high - warp_low > _expert_layout_SCALE_SPAN).any(dim=(0, 2)).nonzero().view(-1)
    for block in (wide_warps // 2).unique().tolist():
        first_unit = 16 * block
        low, high = row_low[:, first_unit : first_unit + 16], row_high[:, first_unit : first_unit + 16]
        clash = (high[:, :, None] - low[:, None, :] > _expert_layout_SCALE_SPAN).any(dim=(0, 3))
        clash = (clash | clash.T).tolist()
        for mask in range(65536):  # the first split of the block's 16 units into two warps of 8 with no clash
            warp0 = [u for u in range(16) if mask >> u & 1]
            warp1 = [u for u in range(16) if not mask >> u & 1]
            if len(warp0) == 8 and not any(
                clash[a][b] for warp in (warp0, warp1) for a in warp for b in warp
            ):
                units[first_unit : first_unit + 16] = first_unit + torch.tensor(warp0 + warp1, device=dev)
                break
        else:
            return None
    low, high = w2_ranges.amin(1), w2_ranges.amax(1)  # range, block

    def fits(members):
        return bool((high[:, members].amax(1) - low[:, members].amin(1) <= _expert_layout_SCALE_SPAN).all())

    def slice_members(index):
        return blocks[slice_blocks * index : slice_blocks * (index + 1)]

    blocks = torch.arange(256, device=dev)
    wide_slices = [index for index in range(n_slices) if not fits(slice_members(index))]
    while wide_slices:
        index = wide_slices.pop()
        members = slice_members(index).clone()
        swap = None
        # move one block of this slice out, in exchange for one of a slice it leaves fitting
        for i in range(slice_blocks):
            rest = torch.cat((members[:i], members[i + 1 :]))
            if not fits(rest):
                continue
            for other in range(256):
                if other // slice_blocks == index or not fits(torch.cat((rest, blocks[other : other + 1]))):
                    continue
                there = slice_members(other // slice_blocks).clone()
                there[other % slice_blocks] = members[i]
                if fits(there):
                    swap = slice_blocks * index + i, other
                    break
            if swap is not None:
                break
        if swap is None:
            return None
        blocks[list(swap)] = blocks[list(swap[::-1])]
        wide_slices = [other for other in wide_slices if other != swap[1] // slice_blocks]
    return units.view(256, 16)[blocks].view(-1), blocks


def _expert_layout_move_units(codes13, sf13, codes2, sf2, units, blocks):
    """One expert's W13 and W2 codes and scale bytes (uint8) in the order of _expert_layout_fit_scale_units."""
    rows = torch.cat((units, _expert_layout_HIDDEN + units))
    codes = torch.stack((codes2 & 0xF, codes2 >> 4), -1).flatten(1).index_select(1, units)
    return (
        codes13.index_select(0, rows),
        sf13.index_select(0, rows),
        codes[:, ::2] | (codes[:, 1::2] << 4),
        sf2.index_select(1, blocks),
    )


def _expert_layout_wgmma_expert(codes13, sf13, codes2, sf2):
    """One expert's W13 and W2 codes and scale bytes for the wgmma-stream copy: as given unless a half of a warp slice spans
    more than _expert_layout_SCALE_SPAN (and then in the order of _expert_layout_fit_scale_units, if it finds one). Slices:
    8 gate + 8 up rows of W13 and 16 rows of W2 x the 16 scale blocks of a stage, with one base per half of those rows.

    Weights with widely varying block scales get here. With no order found the expert stays as given, the packed copy
    then refuses (None) and the host runs the stream kernel: exact, slower."""
    sf13, sf2 = sf13.view(torch.uint8), sf2.view(torch.uint8)
    halves13 = sf13.int().view(2, 512, 8, 16, 16)
    halves2 = sf2.int().view(512, 8, 16, 16)
    if (halves13.amax(dim=(2, 4)) - halves13.amin(dim=(2, 4))).max() <= _expert_layout_SCALE_SPAN and (
        halves2.amax(dim=(1, 3)) - halves2.amin(dim=(1, 3))
    ).max() <= _expert_layout_SCALE_SPAN:
        return codes13, sf13, codes2, sf2
    row_scales = sf13.int().view(2, _expert_layout_HIDDEN, 16, 16)  # gate / up, unit, stage, block
    order = _expert_layout_fit_scale_units(
        row_scales.amin(3), row_scales.amax(3), sf2.int().view(512, 8, 256)
    )
    if order is None:
        return codes13, sf13, codes2, sf2
    return _expert_layout_move_units(codes13, sf13, codes2, sf2, *order)


def _expert_layout_wgmma_weights(weights):
    """The wgmma-stream copies of W13 / W2 for local experts 0..31 (both flat uint8)."""
    dev = weights["w13"].device
    rows13 = _expert_layout_gate_up_rows(dev)
    rows2 = torch.arange(_expert_layout_HIDDEN, device=dev)
    w13, w2 = [], []
    for e in range(_expert_layout_LOCAL_EXPERTS):
        codes13, sf13, codes2, sf2 = _expert_layout_wgmma_expert(
            weights["w13"][e], weights["w13_sf"][e], weights["w2"][e], weights["w2_sf"][e]
        )
        w13.append(_expert_layout_pack_wgmma_units(codes13, sf13, rows13))
        w2.append(_expert_layout_pack_wgmma_units(codes2, sf2, rows2))
    return torch.cat(w13), torch.cat(w2)


def _expert_layout_wgmma_pack_scales(w):
    """A flat wgmma-stream copy (pieces of 8192 B codes + 1024 B scales [grp][warp][g][t][h]) -> the kernel's copy (pieces of 8864 B),
    or None if a half (h) of a warp slice spans more than 31. Per warp slice: low words [lane] u32 (offsets of groups 0..2:
    h = 0 at bit 5 grp, h = 1 at bit 16 + 5 grp; bits 3, 4 of group 3's h = 1 offset at bits 15, 31), high bytes [lane] (group 3:
    h = 0 in bits 0..4, bits 0..2 of h = 1 in bits 5..7), then u32 {bf16x2(base byte -> scale * 2^64)}, 4 B pad. The base byte
    is the slice's smallest, or each half's smallest (low half of the u32: h = 0) if the slice spans more than 31. Lossless:
    byte = base + offset."""
    pieces = w.reshape(-1, 9216)
    n = pieces.shape[0]
    scale_bytes = (
        pieces[:, 8192:]
        .reshape(n, 4, 4, 8, 4, 2)
        .permute(0, 2, 3, 4, 1, 5)
        .reshape(n, 4, 32, 4, 2)
        .to(torch.int32)
    )  # warp, lane, grp, h
    base = scale_bytes.amin(dim=(2, 3, 4), keepdim=True)
    wide = scale_bytes.amax(dim=(2, 3, 4), keepdim=True) - base > _expert_layout_SCALE_SPAN
    base = torch.where(wide, scale_bytes.amin(dim=(2, 3), keepdim=True), base)
    offsets = (scale_bytes - base).to(torch.int64)
    if int(offsets.max()) > _expert_layout_SCALE_SPAN:
        return None
    low = ((offsets[..., 3, 1] >> 3 & 1) << 15) | ((offsets[..., 3, 1] >> 4 & 1) << 31)
    for grp in range(3):
        low |= (offsets[..., grp, 0] << (5 * grp)) | (offsets[..., grp, 1] << (16 + 5 * grp))
    low = torch.stack([(low >> (8 * i)) & 255 for i in range(4)], -1).to(torch.uint8).reshape(n, 4, 128)
    high = (offsets[..., 3, 0] | ((offsets[..., 3, 1] & 7) << 5)).to(torch.uint8)
    # a normal E4M3 byte b is the BF16 value scale * 2^64 with bits b * 16 + 0x5C00
    scale_base = base.view(n, 4, 2).to(torch.int64) * 16 + 0x5C00
    base0, base1 = scale_base[..., 0], scale_base[..., 1]
    zeros = torch.zeros_like(base0)
    tail = torch.stack([base0 & 255, base0 >> 8, base1 & 255, base1 >> 8, zeros, zeros, zeros, zeros], -1).to(
        torch.uint8
    )
    return torch.cat((pieces[:, :8192], torch.cat((low, high, tail), -1).reshape(n, 672)), 1).reshape(-1)


def _expert_layout_wgmma_scratch(dev):
    """The wgmma-stream kernel's scratch (okc::SCRATCH_INTS / FLOATS / BF16), zero: a valid first-call state. [0] int32 counters,
    gathered_rows; [1] fp32 route_out, stream-K fixups (_expert_layout_WGMMA_FIXUP_SLOTS per phase), gemm1_done; [2] bf16 gathered_x and inter (the SwiGLU
    output), wgmma B layout."""
    max_routes = _expert_layout_WGMMA_MAX_TOKENS * 8
    jobs = 32 + max_routes // 64 + 8  # okc::MAX_JOBS (jobs of okc::MAX_JOB_TOKENS = 64)
    fixup_floats = (
        2 * _expert_layout_WGMMA_FIXUP_SLOTS * 4 * 4096 + 2 * _expert_layout_WGMMA_FIXUP_SLOTS * 4 + jobs * 16
    )
    activation_rows = max_routes + 8 * jobs  # okc::MAX_PADDED_ROWS
    return [
        torch.zeros(8 + jobs, dtype=torch.int32, device=dev),
        torch.zeros(max_routes * _expert_layout_HIDDEN + fixup_floats, dtype=torch.float32, device=dev),
        torch.zeros(2 * activation_rows * _expert_layout_HIDDEN, dtype=torch.bfloat16, device=dev),
    ]


def _expert_layout_static_scratch(dev):
    """StaticOneTile's and StaticTwoTile's scratch, zero (clean counters, no valid tags: a valid first call; the kernel re-zeroes what it needs
    between launches): [0] int32 8 counters + 2 x MAX_CTX (64) done counters; [1] 64-bit (value, launch tag) words in an
    fp32 tensor: per-unit sums of squares (rows x 256 GEMM2 units), then the GEMM2 rows (rows x 4096); [2] bf16 inter
    (rows x 4096); rows = 8 x the largest launch."""
    rows = _expert_layout_STATIC_MAX_TOKENS * 8
    return [
        torch.zeros(8 + 2 * 64, dtype=torch.int32, device=dev),
        torch.zeros(2 * rows * (256 + _expert_layout_HIDDEN), dtype=torch.float32, device=dev),
        torch.zeros(rows * _expert_layout_HIDDEN, dtype=torch.bfloat16, device=dev),
    ]


_CORE_TYPES_H = r'''// core/types.h
// Integer aliases for host and device code, standalone: no project or
// third-party includes.

#include <cstdint>

using u8 = std::uint8_t;
using i8 = std::int8_t;
using u16 = std::uint16_t;
using i16 = std::int16_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

using f32 = float;

static_assert(sizeof(u64) == 8 && sizeof(i64) == 8 && sizeof(u32) == 4 && sizeof(u16) == 2);

'''
_CORE_CONVERT_CUH = r'''// core/convert.cuh
// Register-only conversions and bit manipulation, sm_90a. Plain asm (ptxas schedules, merges or drops it like ordinary
// arithmetic).

namespace okc::ptx
{
	__device__ __forceinline__ u32 MulBf16x2(u32 a, u32 b)
	{
		u32 result;
		asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
		return result;
	}

	// a * (b.lo, b.lo) / a * (b.hi, b.hi): one HMUL2 with a .H0_H0 / .H1_H1 operand.
	__device__ __forceinline__ u32 MulBf16x2Low(u32 a, u32 b)
	{
		__nv_bfloat162 product =
			__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
		return *reinterpret_cast<u32*>(&product);
	}

	__device__ __forceinline__ u32 MulBf16x2High(u32 a, u32 b)
	{
		__nv_bfloat162 product =
			__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
		return *reinterpret_cast<u32*>(&product);
	}

	// E2M1 code word decode (DQ7 is this code layout's name): one word of 8 E2M1 codes, at the
	// bit positions the weight repack chose so a few shifts and masks recover them, into the
	// 4 bf16x2 A-fragment registers. Values e2m1 * 2^-126, exact; the caller's scales undo
	// the bias. The x16 / x64 shifts are multiplies on purpose: IMAD.SHL issues on the FMA pipe.
	// ptx::ScalePair's 2^64 and 2^62 on the global scale undo it, or the caller's own pair.
	__device__ __forceinline__ void DecodeE2m1(
		u32 word, u32 multiplier16, u32 multiplier64, u32& frag0, u32& frag1, u32& frag2, u32& frag3)
	{
		constexpr u32 MASK = 0x81C081C0u;
		frag0 = word & MASK;
		frag1 = (word * multiplier16) & MASK;
		frag2 = __funnelshift_l(word, word, 10) & MASK;
		frag3 = ((word * multiplier64) & 0x80C080C0u) | (__funnelshift_l(word, word, 14) & 0x01000100u);
	}

	__device__ __forceinline__ void DecodeE2m1(u32 word, u32& frag0, u32& frag1, u32& frag2, u32& frag3)
	{
		DecodeE2m1(word, 16u, 64u, frag0, frag1, frag2, frag3);
	}

	// E4M3 scale bytes byte_index, byte_index + 1 of word -> bf16x2 {scale_lo, scale_hi} * 2^64.
	// !EXACT: one PRMT + one IMAD, exact for positive normal E4M3 bytes 0x08..0x7E only; multiplier must be 16 (pass
	// it opaque, e.g. 16 + a zero parameter, so it stays an IMAD). EXACT: any finite E4M3 byte (subnormals, sign).
	template<bool EXACT>
	__device__ __forceinline__ u32 ScalePair(u32 word, u32 byte_index, u32 multiplier)
	{
		const u32 pair = __byte_perm(word, 0u, 0x4040u | byte_index | ((byte_index + 1u) << 8));
		if constexpr (!EXACT)
		{
			return pair * multiplier + 0x5C005C00u;
		}
		else
		{
			const u32 bits = ((pair << 4) & 0x07F007F0u) | ((pair << 8) & 0x80008000u);
			return MulBf16x2(MulBf16x2(bits, 0x7F007F00u), 0x5C005C00u);
		}
	}
}

'''
_CORE_COPY_CUH = r'''// core/copy.cuh
// Asynchronous copies and L2 cache hints, sm_90a. Shared addresses are u32; completion of the mbarrier forms is
// counted in bytes on the barrier.

namespace okc::ptx
{
	// Bulk copies (contiguous, 16-byte aligned, size a multiple of 16).
	__device__ __forceinline__ void BulkLoad(u32 dst, const void* src, u32 bytes, u32 barrier)
	{
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src),
			"r"(bytes), "r"(barrier)
			: "memory");
	}

	__device__ __forceinline__ void BulkLoadHint(u32 dst, const void* src, u32 bytes, u32 barrier, u64 policy)
	{
		asm volatile(
			"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst),
			"l"(src), "r"(bytes), "r"(barrier), "l"(policy)
			: "memory");
	}

	// Fire-and-forget L2 prefetch of a global range.
	__device__ __forceinline__ void BulkPrefetchL2(const void* src, u32 bytes)
	{
		asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
	}

	// What createpolicy.fractional gives for L2 evict-first and evict-last at 1.0, as constants: no instruction to issue.
	constexpr u64 L2_POLICY_EVICT_FIRST = 0x12F0000000000000ull, L2_POLICY_EVICT_LAST = 0x14F0000000000000ull;

	// L2 cache policies for the *Hint forms. Volatile: ptxas keeps one per call site (Pure: it may CSE / hoist).
	__device__ __forceinline__ u64 EvictFirstPolicy()
	{
		u64 policy;
		asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
		return policy;
	}

	// Line prefetches (hints: no ordering).
	__device__ __forceinline__ void PrefetchL2(const void* address)
	{
		asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
	}

	// Global stores with an L2 cache policy (for example evict-last, for data the next kernel reads).
	__device__ __forceinline__ void StoreHint(u16* address, u16 value, u64 policy)
	{
		asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" ::"l"(address), "h"(value), "l"(policy) : "memory");
	}

	__device__ __forceinline__ void StoreHint(f32* address, f32 value, u64 policy)
	{
		asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(address), "f"(value), "l"(policy) : "memory");
	}
}

'''
_CORE_FATAL_H = r'''// core/fatal.h
// Host fatal-error macros: they abort the process.

#include <cstdio>
#include <cstdlib>

#define OKC_CUDA_CHECK(call)                                                                                           \
	do                                                                                                                 \
	{                                                                                                                  \
		const cudaError_t okc_status_ = (call);                                                                        \
		if (okc_status_ != cudaSuccess)                                                                                \
		{                                                                                                              \
			std::fprintf(stderr, "fatal: %s: %s at %s:%d\n", #call, cudaGetErrorString(okc_status_), __FILE__, __LINE__); \
			std::abort();                                                                                              \
		}                                                                                                              \
	} while (0)

'''
_CORE_LAUNCH_H = r'''// core/launch.h
// Host-side kernel launches through cudaLaunchKernelEx, plus the once-per-kernel function attributes. One place for the
// launch attributes, so every kernel launches the same way.
//   okc::Launch(Kernel, okc::LaunchSpec{ grid, block, smem, stream, true }, args...);
//   okc::Launch<Kernel>(okc::LaunchSpec{ ... }, args...);   // also sets the kernel's function attributes

namespace okc
{
	struct LaunchSpec
	{
		dim3 grid;
		dim3 block;
		u64 smem = 0;
		cudaStream_t stream = nullptr;
		bool pdl = false;           // cudaLaunchAttributeProgrammaticStreamSerialization: the kernel orders itself with
									// griddepcontrol.wait
	};

	// The arguments convert to the kernel's parameter types (e.g. non-const buffers into const pointer parameters).
	template<class... Params, class... Args>
	cudaError_t Launch(void (*kernel)(Params...), const LaunchSpec& spec, Args... args)
	{
		cudaLaunchConfig_t config = {};
		config.gridDim = spec.grid;
		config.blockDim = spec.block;
		config.dynamicSmemBytes = spec.smem;
		config.stream = spec.stream;
		cudaLaunchAttribute attributes[3];
		u32 count = 0;
		if (spec.pdl)
		{
			attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
			attributes[count].val.programmaticStreamSerializationAllowed = 1;
			++count;
		}

		config.attrs = attributes;
		config.numAttrs = count;
		return cudaLaunchKernelEx(&config, kernel, static_cast<Params>(args)...);
	}

	// cudaFuncAttributeMaxDynamicSharedMemorySize, set only when a launch needs more than any earlier one of this
	// kernel (one host thread launches; the setting is per device and one device is used). 48 KB is the limit without
	// the attribute.
	// Internal linkage on purpose: an extern template's function-local static is STB_GNU_UNIQUE, i.e. one copy for
	// every extension .so in the process, so a second module building the same kernel would skip its attribute call
	// and fail its launch with "invalid argument".
	template<auto KERNEL>
	static void ReserveDynamicSmem(u64 bytes)
	{
		static u64 reserved = 48 * 1024;
		if (bytes > reserved)
		{
			OKC_CUDA_CHECK(cudaFuncSetAttribute(KERNEL, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<i32>(bytes)));
			reserved = bytes;
		}
	}

	template<auto KERNEL, class... Args>
	cudaError_t Launch(const LaunchSpec& spec, Args... args)
	{
		ReserveDynamicSmem<KERNEL>(spec.smem);
		return Launch(KERNEL, spec, args...);
	}
}

'''
_CORE_SMEM_CUH = r'''// core/smem.cuh
// Shared memory and barrier primitives, sm_90a.
// Addresses are 32-bit shared-window addresses (SharedAddress).
// Memory wrappers here are asm volatile with a memory clobber; Unfenced means no clobber.

namespace okc::ptx
{
	__device__ __forceinline__ u32 SharedAddress(const void* ptr)
	{
		return static_cast<u32>(__cvta_generic_to_shared(ptr));
	}

	// Named barriers: id 0..15 (0 is __syncthreads), thread count a multiple of 32.
	// The template forms put the id and / or the count into the instruction as immediates.
	__device__ __forceinline__ void NamedBarrierSync(u32 id, u32 threads)
	{
		asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
	}

	template<u32 THREADS>
	__device__ __forceinline__ void NamedBarrierSync(u32 id)
	{
		asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(THREADS) : "memory");
	}

	template<u32 ID, u32 THREADS>
	__device__ __forceinline__ void NamedBarrierSync()
	{
		asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(THREADS) : "memory");
	}

	__device__ __forceinline__ void NamedBarrierArrive(u32 id, u32 threads)
	{
		asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
	}

	template<u32 ID, u32 THREADS>
	__device__ __forceinline__ void NamedBarrierArrive()
	{
		asm volatile("bar.arrive %0, %1;" ::"n"(ID), "n"(THREADS) : "memory");
	}

	// Local shared memory through asm: keeps the access in program order (volatile) where a plain C++ access
	// would be scheduled freely.

	// ld / st .volatile: re-read on every poll (tag handshakes between warps of one CTA).
	__device__ __forceinline__ u64 LoadVolatileShared(u32 address)
	{
		u64 value;
		asm volatile("ld.volatile.shared.u64 %0, [%1];" : "=l"(value) : "r"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ void StoreVolatileShared(u32 address, u64 value)
	{
		asm volatile("st.volatile.shared.u64 [%0], %1;" ::"r"(address), "l"(value) : "memory");
	}
}

'''
_CORE_MBARRIER_CUH = r'''// core/mbarrier.cuh
// mbarrier primitives, sm_90a: init, arrivals, try_wait probes and the wait loops built from them. Barrier arguments are
// shared-window addresses (u32).
//
// Wait forms (not interchangeable: ptxas schedules each differently, so a kernel's code depends on the form it uses):
//   MbarWait                     unbounded, the whole retry loop inside one asm block (branch in PTX, no C++ loop)
//   MbarTryWait*                 one probe returning bool; callers write their own loop, bounded or not
//   MbarWaitSpin                 unbounded C++ loop over the plain probe (consumers on the critical path)

namespace okc::ptx
{
	__device__ __forceinline__ void MbarInit(u32 barrier, u32 count)
	{
		asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(barrier), "r"(count) : "memory");
	}

	// Makes barrier initializations visible to the async proxy and to the other CTAs of the cluster.
	__device__ __forceinline__ void FenceMbarrierInit()
	{
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}

	__device__ __forceinline__ void MbarArrive(u32 barrier)
	{
		asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(barrier) : "memory");
	}

	__device__ __forceinline__ void MbarArriveExpectTx(u32 barrier, u32 bytes)
	{
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier), "r"(bytes) : "memory");
	}

	__device__ __forceinline__ bool MbarTryWait(u32 barrier, u32 parity)
	{
		u32 done;
		asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
			: "=r"(done)
			: "r"(barrier), "r"(parity)
			: "memory");
		return done != 0;
	}

	// Unbounded: the retry branch lives inside the asm block. Only for hand-offs whose producer always arrives.
	__device__ __forceinline__ void MbarWait(u32 barrier, u32 parity)
	{
		asm volatile(
			"{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}" ::"r"(barrier),
			"r"(parity)
			: "memory");
	}

	// Unbounded C++ loop over the plain probe (no suspend hint): for consumers on the critical path that must see a
	// completed phase at once.
	__device__ __forceinline__ void MbarWaitSpin(u32 barrier, u32 parity)
	{
		while (!MbarTryWait(barrier, parity))
		{
		}
	}

	// Generic-pointer overloads: they convert.

	__device__ __forceinline__ void MbarArrive(u64* barrier)
	{
		MbarArrive(SharedAddress(barrier));
	}

	__device__ __forceinline__ void MbarArriveExpectTx(u64* barrier, u32 bytes)
	{
		MbarArriveExpectTx(SharedAddress(barrier), bytes);
	}

	__device__ __forceinline__ void MbarWait(u64* barrier, u32 parity)
	{
		MbarWait(SharedAddress(barrier), parity);
	}
}

'''
_CORE_MEMORY_CUH = r'''// core/memory.cuh
// Global-memory loads / stores with explicit cache or ordering semantics, and other single instructions on memory order,
// launch order and special registers, sm_90a.
// The .s32 / .u32 / .b32 spellings of one access are the same instruction; overloads pick the type.

namespace okc::ptx
{
	// GPU-scope acquire loads.
	__device__ __forceinline__ i32 LoadAcquire(const i32* address)
	{
		i32 value;
		asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ u32 LoadAcquire(const u32* address)
	{
		u32 value;
		asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	// GPU-scope relaxed loads / stores (atomic, no ordering).

	__device__ __forceinline__ u32 LoadRelaxed(const u32* address)
	{
		u32 value;
		asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	// Two consecutive u64 words in one relaxed access (16-B aligned).
	__device__ __forceinline__ ulonglong2 LoadRelaxedV2(const u64* address)
	{
		ulonglong2 value;
		asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(value.x), "=l"(value.y) : "l"(address) : "memory");
		return value;
	}

	// A relaxed u64 store with an L2 cache-policy hint (createpolicy encodings).
	__device__ __forceinline__ void StoreRelaxedHint(u64* address, u64 value, u64 policy)
	{
		asm volatile("st.relaxed.gpu.global.L2::cache_hint.b64 [%0], %1, %2;" ::"l"(address), "l"(value), "l"(policy) : "memory");
	}

	__device__ __forceinline__ void StoreRelease(u32* address, u32 value)
	{
		asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
	}

	// Atomics returning the old value; the template forms take the addend as an immediate.
	__device__ __forceinline__ i32 AtomicAddAcqRel(i32* address, i32 value)
	{
		i32 old;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(value) : "memory");
		return old;
	}

	template<u32 VALUE>
	__device__ __forceinline__ u32 AtomicAddAcqRel(u32* address)
	{
		u32 old;
		asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(address), "n"(VALUE) : "memory");
		return old;
	}

	// Reductions (no return value).
	__device__ __forceinline__ void RedAddRelease(i32* address, i32 value)
	{
		asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
	}

	__device__ __forceinline__ void RedAdd(f32* address, float4 value)
	{
		asm volatile(
			"red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(address), "f"(value.x), "f"(value.y), "f"(value.z), "f"(value.w)
			: "memory");
	}

	// Fences.
	__device__ __forceinline__ void FenceAcqRelGpu()
	{
		asm volatile("fence.acq_rel.gpu;" ::: "memory");
	}

	// Orders generic-proxy shared accesses before later async-proxy (TMA / bulk / wgmma) accesses.
	__device__ __forceinline__ void FenceProxyAsync()
	{
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	}

	__device__ __forceinline__ void FenceProxyAsyncGlobal()
	{
		asm volatile("fence.proxy.async.global;" ::: "memory");
	}

	// PDL: wait for the predecessor grid (no-op without the launch attribute) / let the successor launch.
	__device__ __forceinline__ void PdlWait()
	{
		asm volatile("griddepcontrol.wait;" ::: "memory");
	}

	__device__ __forceinline__ void PdlLaunchDependents()
	{
		asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	}

	// Special registers.
	__device__ __forceinline__ u64 GlobalTimer()
	{
		u64 time;
		asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
		return time;
	}
}

'''
_CORE_MMA_CUH = r'''// core/mma.cuh
// Warp-level matrix primitives, sm_90a.
// mma.sync (m16n8k16) updates FP32 accumulators in place and is register-only: plain asm (ptxas schedules it freely).

namespace okc::ptx
{
	// D (4 x f32) += A (4 x bf16x2, row) * B (2 x bf16x2, col).
	__device__ __forceinline__ void MmaBf16(f32* acc, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
	{
		asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
	}
}

'''
_CORE_WARP_CUH = r'''// core/warp.cuh
// Warp-level reductions and warpgroup register reconfiguration, sm_90a.

namespace okc::ptx
{
	// Sum over the whole warp (every lane gets it).
	__device__ __forceinline__ f32 WarpSum(f32 v)
	{
#pragma unroll
		for (i32 offset = 16; offset > 0; offset >>= 1)
		{
			v += __shfl_xor_sync(0xffffffffu, v, offset);
		}
		return v;
	}

	// Running sum over the warp's lanes: lane l gets the sum of lanes 0 .. l.
	__device__ __forceinline__ i32 LanePrefixSum(i32 v, i32 lane)
	{
#pragma unroll
		for (i32 offset = 1; offset < 32; offset <<= 1)
		{
			const i32 lower = __shfl_up_sync(0xffffffffu, v, offset);
			if (lane >= offset)
			{
				v += lower;
			}
		}
		return v;
	}

	// setmaxnreg: the warpgroup's per-thread register budget (multiple of 8, 24..256). Warp-specialized kernels
	// shrink producers and grow consumers.
	template<u32 REGISTERS>
	__device__ __forceinline__ void SetMaxNRegInc()
	{
		asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REGISTERS));
	}

	template<u32 REGISTERS>
	__device__ __forceinline__ void SetMaxNRegDec()
	{
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REGISTERS));
	}

	// 32 x 32 bit transpose over the lanes of a warp (bit j of lane i <-> bit i of lane j) by recursive off-diagonal block
	// swaps: 5 shuffle rounds instead of 32 ballots, for one-shot code from a cold instruction cache.
	__device__ __forceinline__ u32 WarpBitTranspose(u32 value, i32 lane)
	{
		u32 low_mask = 0x0000FFFFu;
#pragma unroll
		for (i32 j = 16; j > 0; j >>= 1, low_mask ^= low_mask << j)
		{
			const u32 other = __shfl_xor_sync(0xffffffffu, value, j);
			value = (lane & j) ? ((value & ~low_mask) | ((other >> j) & low_mask)) : ((value & low_mask) | ((other << j) & ~low_mask));
		}
		return value;
	}
}

'''
_MOE_NVFP4_EXPERT_EPILOGUE_CUH = r'''// moe/nvfp4_expert_epilogue.cuh
// Epilogue arithmetic of every MoE kernel.

namespace okc
{
	// The bias still in a GEMM's FP32 accumulators: codes decode as e2m1 * 2^-126
	// and the scale pair multiplies by block scale * 2^64, which keeps every product
	// in BF16's range. The epilogue undoes it with the global scale.
	constexpr f32 TWO62 = 4.611686018427388e18f;

	// value summed over the warp's 8 row groups (lane = 4 row + t): one t's total
	// for a whole 16-row unit.
	__device__ __forceinline__ f32 SumOverRowGroups(f32 value)
	{
		value += __shfl_xor_sync(0xffffffffu, value, 4);
		value += __shfl_xor_sync(0xffffffffu, value, 8);
		value += __shfl_xor_sync(0xffffffffu, value, 16);
		return value;
	}

	// SwiGLU of one (gate, up) pair: silu(gate) * up, by the fast built-in divide
	// and exp, accurate to BF16 precision. Every caller rounds the result to BF16.
	__device__ __forceinline__ f32 SwiGlu(f32 gate, f32 up)
	{
		return __fdividef(gate, 1.f + __expf(-gate)) * up;
	}
}

'''
_MOE_NVFP4_EXPERT_UNIT_CUH = r'''// moe/nvfp4_expert_unit.cuh
// The stream-unit engine of the stream kernel and StaticTwoTile: the unit layout,
// the per-warp unit MMA, the GEMM epilogue stores, the slot-tag and item-info
// protocol and the bounded counter spin. Everything is __forceinline__ in an
// anonymous namespace: each kernel's translation unit gets its own copy, exactly as
// if it were written inline.
//
// An n-tile is the 8 activation rows (tokens) one m16n8k16 mma.sync step multiplies.

namespace
{
	namespace ptx = okc::ptx;

	constexpr i32 HIDDEN_DIM = 4096;           // d_hidden = d_expert
	constexpr i32 UNIT_BYTES = 36864;  // one unit: 16 rows x K 4096, codes + scales
	constexpr i32 W13_UNITS = 512, W2_UNITS = 256; // units per expert: W13 (8 gate + 8 up rows each), W2 (16 rows each)
	constexpr i32 MAX_TILES = 2;             // max n-tiles per context
	constexpr i32 CONTEXT_TOKENS = 8 * MAX_TILES;     // tokens per context

	// The stream unit layout (_expert_layout_pack_stream_units)
	// A 16-row block (W13: 8 gate rows + the matching 8 up rows; W2: 16 consecutive rows) over the full K = 4096 is one
	// 36,864 B unit, stored as 16 stage chunks of 256 K x 2304 B: 2048 B of code words [c4 (64-K chunk)][lane][4 words s]
	// then 256 B of raw E4M3 scale bytes [lane][c4][rho (row g / g + 8)]. Lane (g, t) of chunk c4 owns the 16-K block
	// c4 * 4 + t: word s holds rows g and g + 8 at K = 16 t + 4 s + {0, 1} (MMA k 2t, 2t+1) and + {2, 3} (MMA k 2t+8, 2t+9),
	// i.e. a fixed permutation of K inside each 64-K chunk that the activations follow (registers for mma.sync, the smem B
	// tile for wgmma). Code bits are placed for the DQ7 decode, 7 ALU ops + 2 IMAD.SHL per word: the fewest for a
	// shift, rotate and mask decode.
	constexpr i32 CHUNK_BYTES = 2304; // one 256-K stage chunk of a unit
	// Fragments: ptx::DecodeE2m1 (DQ7 decode, values e2m1 * 2^-126, exact; 0.5 is a bf16 subnormal that mul.bf16x2
	// keeps) and ptx::ScalePair<EXACT> (scale bytes of rows g, g + 8 -> bf16x2 scale * 2^64; the fast build is exact
	// for positive normal E4M3 bytes 0x08..0x7E only, EXACT for any finite byte).

	// One 16-row unit, this warp's 512-wide K slice (stage chunks 2 consumer_warp, 2 consumer_warp + 1), TILES n-tiles of tokens.
	template<i32 TILES, bool EXACT>
	__device__ __forceinline__ void ComputeUnit(
		const u8* slot, i32 consumer_warp, i32 lane, u32 k16, const u32 (&B)[MAX_TILES][8][8], f32 (&acc)[MAX_TILES][4])
	{
		f32 ac[TILES][4][4]; // independent accumulator chain per MMA step j
#pragma unroll
		for (i32 tile = 0; tile < TILES; ++tile)
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				ac[tile][j][0] = ac[tile][j][1] = ac[tile][j][2] = ac[tile][j][3] = 0.f;
			}
		const u8* code_base = slot + 2 * consumer_warp * CHUNK_BYTES + lane * 16;
		const uint2 scales0 = *reinterpret_cast<const uint2*>(slot + 2 * consumer_warp * CHUNK_BYTES + 2048 + lane * 8);
		const uint2 scales1 = *reinterpret_cast<const uint2*>(slot + (2 * consumer_warp + 1) * CHUNK_BYTES + 2048 + lane * 8);
		uint4 next_codes = *reinterpret_cast<const uint4*>(code_base);
#pragma unroll
		for (i32 c = 0; c < 8; ++c)
		{
			const uint4 codes = next_codes;
			if (c < 7)
			{
				next_codes = *reinterpret_cast<const uint4*>(code_base + ((c + 1) >> 2) * CHUNK_BYTES + ((c + 1) & 3) * 512);
			}
			const u32 scale_word = c < 2 ? scales0.x : c < 4 ? scales0.y : c < 6 ? scales1.x : scales1.y;
			const u32 scale_pair = ptx::ScalePair<EXACT>(scale_word, (u32)(c & 1) * 2u, k16);
			const u32 code_words[4] = { codes.x, codes.y, codes.z, codes.w };
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				u32 r0, r1, r2, r3;
				ptx::DecodeE2m1(code_words[j], r0, r1, r2, r3);
				const u32 a0 = ptx::MulBf16x2Low(r0, scale_pair), a1 = ptx::MulBf16x2High(r1, scale_pair), a2 = ptx::MulBf16x2Low(r2, scale_pair),
						  a3 = ptx::MulBf16x2High(r3, scale_pair);
#pragma unroll
				for (i32 tile = 0; tile < TILES; ++tile)
				{
					ptx::MmaBf16(ac[tile][j], a0, a1, a2, a3, B[tile][c][2 * j], B[tile][c][2 * j + 1]);
				}
			}
		}
#pragma unroll
		for (i32 tile = 0; tile < TILES; ++tile)
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				acc[tile][i] = (ac[tile][0][i] + ac[tile][1][i]) + (ac[tile][2][i] + ac[tile][3][i]);
			}
	}

	// Item info word: [31] end-of-stream sentinel (negative), [30] phase, [27:19] context, [15:0] unit. A run of items
	// with equal info >> 16 (phase, context) shares its activations.
	__device__ __forceinline__ i32 MakeInfo(i32 phase, i32 ctx, i32 unit)
	{
		return (phase << 30) | (ctx << 19) | unit;
	}

	__device__ __forceinline__ i32 InfoPhase(i32 info)
	{
		return (info >> 30) & 1;
	}

	__device__ __forceinline__ i32 InfoContext(i32 info)
	{
		return (info >> 19) & 511;
	}

	__device__ __forceinline__ i32 InfoUnit(i32 info)
	{
		return info & 0xFFFF;
	}

	// Slot tags: the producer publishes (item index k + 1) << 32 | info before the slot's bulk copy; consumers spin on it.
	__device__ __forceinline__ void StoreTag(u64* tag, i32 k, i32 info)
	{
		ptx::StoreVolatileShared(ptx::SharedAddress(tag), ((u64)(u32)(k + 1) << 32) | (u32)info);
	}

	__device__ __forceinline__ i32 LoadTag(const u64* tag, i32 k) // unbounded
	{
		u64 tag_word;
		do
		{
			tag_word = ptx::LoadVolatileShared(ptx::SharedAddress(tag));
		} while ((u32)(tag_word >> 32) != (u32)(k + 1));
		return (i32)(u32)tag_word;
	}

	// Acquire-poll a global counter until it reaches target; bounded (~0.5 s): on a bug it gives up and the result is
	// wrong, with no signal. This wait does not hang; LoadTag and the mbarrier waits can.
	__device__ __forceinline__ void SpinUntilCounterReaches(const u32* counter, u32 target)
	{
		const u64 start_time = ptx::GlobalTimer();
		while (ptx::LoadAcquire(counter) < target)
		{
			__nanosleep(64);
			if (ptx::GlobalTimer() - start_time > 500000000ull)
			{
				break;
			}
		}
	}

	// Sentinel handoff: the GEMM1 output buffer `inter` is pre-filled with a NaN sentinel (0xFFFF, never produced by
	// SwiGLU of finite values); GEMM2 consumers poll their own K-slice of it instead of waiting for counters (no fence on
	// the critical path), and the final pass restores the sentinel for the next call.

	// Epilogue math + stores for one 16-row unit and `rows` route rows from first_row. partials[tile] holds (row g, token 2 t),
	// (row g, 2 t + 1), (row g + 8, 2 t), (row g + 8, 2 t + 1). Phase 0: SwiGLU into inter. Phase 1: (1 + w) x global-scaled rows
	// into route_out, plus their sums of squares, added with FP32 atomics in completion order: a run-to-run difference in the
	// last bits of a route's norm.
	template<i32 TILE_CAPACITY>
	__device__ __forceinline__ void EpilogueStore(__nv_bfloat16* inter, f32* route_out, i32 phase, i32 unit, i32 rows, i32 first_row,
		const float4 (&partials)[TILE_CAPACITY], i32 tiles, i32 lane, f32 scale, f32 norm_low, f32 norm_high, f32* squares)
	{
		const i32 lane_row = lane >> 2, block = lane & 3;
		if (phase == 0)
		{
			const i32 column = 8 * unit + lane_row;
#pragma unroll
			for (i32 tile = 0; tile < TILE_CAPACITY; ++tile)
			{
				if (tile < tiles)
				{
					const i32 token0 = tile * 8 + 2 * block;
					const f32 gate0 = partials[tile].x * scale, gate1 = partials[tile].y * scale, up0 = partials[tile].z * scale, up1 = partials[tile].w * scale;
					const f32 swiglu0 = okc::SwiGlu(gate0, up0);
					const f32 swiglu1 = okc::SwiGlu(gate1, up1);
					if (token0 < rows)
					{
						inter[(size_t)(first_row + token0) * HIDDEN_DIM + column] = __float2bfloat16_rn(swiglu0);
					}
					if (token0 + 1 < rows)
					{
						inter[(size_t)(first_row + token0 + 1) * HIDDEN_DIM + column] = __float2bfloat16_rn(swiglu1);
					}
				}
			}
		}
		else
		{
			const i32 column_low = 16 * unit + lane_row, column_high = column_low + 8;
#pragma unroll
			for (i32 tile = 0; tile < TILE_CAPACITY; ++tile)
			{
				if (tile < tiles)
				{
					const i32 token0 = tile * 8 + 2 * block;
					const f32 z00 = partials[tile].x * scale * norm_low, z01 = partials[tile].y * scale * norm_low;
					const f32 z10 = partials[tile].z * scale * norm_high, z11 = partials[tile].w * scale * norm_high;
					f32 squares0 = z00 * z00 + z10 * z10, squares1 = z01 * z01 + z11 * z11;
					if (token0 < rows)
					{
						f32* out_row = route_out + (size_t)(first_row + token0) * HIDDEN_DIM;
						out_row[column_low] = z00;
						out_row[column_high] = z10;
					}
					if (token0 + 1 < rows)
					{
						f32* out_row = route_out + (size_t)(first_row + token0 + 1) * HIDDEN_DIM;
						out_row[column_low] = z01;
						out_row[column_high] = z11;
					}
					squares0 = okc::SumOverRowGroups(squares0);
					squares1 = okc::SumOverRowGroups(squares1);
					if (lane_row == 0)
					{
						if (token0 < rows)
						{
							atomicAdd(squares + first_row + token0, squares0);
						}
						if (token0 + 1 < rows)
						{
							atomicAdd(squares + first_row + token0 + 1, squares1);
						}
					}
				}
			}
		}
	}
} // namespace

'''
_CORE_TRACE_HANDLE_CUH = r'''// core/trace_handle.cuh
// The kernels' and launchers' trace parameters: empty types, nothing is recorded and no code reads them.

namespace okc
{
	struct TraceNone
	{
	};

	template<i32 LANES>
	using TraceRef = TraceNone;
}

#define OKC_TRACE_REF() okc::TraceNone{}

'''
_EXPERT_STREAM_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
'''
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + _CORE_WARP_CUH
    + _MOE_NVFP4_EXPERT_EPILOGUE_CUH
    + _MOE_NVFP4_EXPERT_UNIT_CUH
    + _CORE_TRACE_HANDLE_CUH
    + r'''// moe/nvfp4_expert_stream.cuh
// The stream MoE kernel: 32 local experts, NVFP4 weights, BF16 activations, SwiGLU,
// post-expert RMSNorm and weighted sum, any M <= MAX_TOKENS in one launch, on the
// stream units of _expert_layout_stream_state. It runs 33..63 tokens, a batch's tail
// of fewer than 64, and every M whose scale bytes rule out the PRMT scale build
// (EXACT), which the other kernels need. The unit engine (layout, unit MMA, epilogue
// stores, slot tags) is moe/nvfp4_expert_unit.cuh.
//
// Operating model
// - Shape: grid = SM count, one CTA per SM, 12 warps, 3 per SMSP. Warp 0 produces,
//   warps 1..3 are the epilogue (56 registers each during the stream), warps 4..11
//   the consumers (224 registers). All return to 168 registers for the final pass.
// - Routing: every CTA builds the same per-expert route lists (expert, then token
//   order), since the claim counters index the same context table everywhere.
//   Experts with > 16 tokens split into contexts of 16 full tokens first.
// - Producer, lane 0: dynamic claiming only, UNITS_PER_CLAIM units per atomic from a
//   home context chosen by cost (a two-tile context's unit weighs 1.5), then migration
//   to the context with the most unclaimed units; at most gemm1_loads (GEMM1) or 1
//   (GEMM2) weight loads in flight. Each unit is one 36,864 B bulk copy into a
//   SLOTS-slot ring, its slot tag published first.
// - Consumers: each its 512-wide K slice of every unit, activations in registers
//   while consecutive items share a context; partials go to the epilogue warps round
//   robin through RED_SLOTS shared-memory buffers.
// - Epilogue: cross-warp sum, then SwiGLU into inter (GEMM1), or y * (1 + w) rows into z
//   plus sums of squares (GEMM2); the final pass normalizes them.
// - GEMM1 -> GEMM2 handoff: inter is pre-filled with a NaN sentinel and GEMM2 consumers
//   poll their own K slice of it; the first attempt goes through L1, retries through
//   L2. No fence or counter on this path.
// - End: per-expert done2 counters, published once per CTA after a fence; only CTAs
//   < 32 run the final pass (each lane of a warp waits for its expert's done2), restore
//   the inter sentinel and re-arm the other parity's counters and sums.
// - Launch parity: the last CTA to start flips it, selecting the other counter and sum
//   set for the next launch. Barriers, parity and the epilogue constants come before
//   griddepcontrol.wait, launch_dependents right after it.
//   Every launch in this file is plain: the wait returns at once, nothing depends.
// - Invariants: the slot tag before its bulk copy; fence.proxy.async before a
//   slot is released (the next copy overwrites what the consumers read); the sentinel
//   restored only after every GEMM2 read and output store; identical routing tables in
//   every CTA.

namespace
{
	constexpr i32 CONSUMERS = 8;  // consumer warps (warpgroups 1, 2)
	constexpr i32 EPILOGUE_WARPS = 3; // epilogue warps (warpgroup 0, with the producer)
	constexpr i32 WARPS = 4 + CONSUMERS;
	constexpr i32 THREADS = WARPS * 32;
	constexpr i32 SLOTS = 4; // weight-unit ring slots
	constexpr i32 MAX_INFLIGHT = 2;  // max weight units in flight per CTA (limits HBM queueing latency)
	// claim depth (claimed but not yet consumed units) for phase-0 home, phase-1 home, and after migration
	constexpr i32 CLAIM_DEPTH_GEMM1 = 5, CLAIM_DEPTH_GEMM2 = 6, CLAIM_DEPTH_MIGRATED = 4;
	constexpr u32 MIN_MIGRATE_UNITS = 1;  // migrate only into contexts with at least this many unclaimed units
	constexpr i32 UNITS_PER_CLAIM = 2; // units claimed per atomic
	constexpr i32 RED_SLOTS = EPILOGUE_WARPS;
	constexpr i32 MAX_TOKENS = 512;
	constexpr i32 MAX_ROWS = MAX_TOKENS * 8;
	constexpr i32 MAX_TOKEN_WORDS = MAX_TOKENS / 32;
	constexpr i32 MAX_CTX = 32 + MAX_ROWS / CONTEXT_TOKENS;
	constexpr i32 PARITY_COUNTERS = 32 + 2 * MAX_CTX; // counters per launch parity: done2[32], claim_counters[2][MAX_CTX]

	struct Params
	{
		const u8* w13;
		const u8* w2;
		const f32* scale_w13;
		const f32* scale_w2;
		const __nv_bfloat16* norm_weight;
		const __nv_bfloat16* x;
		const i32* topk_ids;
		const f32* topk_w;
		__nv_bfloat16* inter;
		f32* z;
		f32* route_squares;
		u32* done2; // the two parities' counter sets start here
		u32* started_ctas;  // CTAs started in this launch (the last starter resets it and flips *launch_parity)
		u32* launch_parity;  // launch parity: selects one of two counter / sum-of-squares sets
		u32* claim_counters;
		__nv_bfloat16* out;
		i32 tokens;
		i32 gemm1_loads; // GEMM1 weight loads in flight per CTA, 1..MAX_INFLIGHT (GEMM2: 1, so that the handoff's reads do not queue)
		u32 zero;        // always 0 (opaque to the compiler)
	};

	struct __align__(128) Smem
	{
		u8 ring[SLOTS][UNIT_BYTES];
		float4 partials[RED_SLOTS][CONSUMERS][MAX_TILES][32];
		u64 slot_full[SLOTS], slot_empty[SLOTS], red_full[RED_SLOTS], red_empty[RED_SLOTS];
		u32 expert_tokens[32][MAX_TOKEN_WORDS];
		u16 tokens_before[32][MAX_TOKEN_WORDS];
		u32 masks[MAX_TOKENS];
		u16 row_to_token[MAX_ROWS];
		i32 expert_first_row[32], expert_ctx[32];
		i16 ctx_expert[MAX_CTX], ctx_rows[MAX_CTX], ctx_first_row[MAX_CTX];
		i32 num_ctx, num_route_rows, parity;
		u64 slot_tag[SLOTS]; // (item index + 1) << 32 | info, published before the slot's bulk copy
		i32 red_info[RED_SLOTS];
		__align__(16)
			__nv_bfloat16 norm_weight[HIDDEN_DIM]; // uint4-filled; epilogue constants: post-expert norm weight and the per-expert global scales
		f32 scales[2][32];
		i32 gemm2_units[32]; // GEMM2 units completed per expert (published to done2 once, at the end)
	};

	template<bool EXACT>
	__global__ void __launch_bounds__(THREADS, 1) ExpertStreamKernel(const Params params)
	{
		extern __shared__ __align__(128) u8 smem_raw[];
		Smem& smem = *reinterpret_cast<Smem*>(smem_raw);
		const i32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
		const i32 grid = gridDim.x, cta = blockIdx.x;
		const i32 tokens = params.tokens;
		const i32 num_words = (tokens + 31) >> 5;

		if (tid == 0)
		{
			for (i32 slot = 0; slot < SLOTS; ++slot)
			{
				ptx::MbarInit(ptx::SharedAddress(&smem.slot_full[slot]), 1);
				ptx::MbarInit(ptx::SharedAddress(&smem.slot_empty[slot]), CONSUMERS);
			}
			for (i32 red_slot = 0; red_slot < RED_SLOTS; ++red_slot)
			{
				ptx::MbarInit(ptx::SharedAddress(&smem.red_full[red_slot]), CONSUMERS);
				ptx::MbarInit(ptx::SharedAddress(&smem.red_empty[red_slot]), 1);
			}
			for (i32 expert = 0; expert < 32; ++expert)
			{
				smem.gemm2_units[expert] = 0;
			}
			for (i32 slot = 0; slot < SLOTS; ++slot)
			{
				smem.slot_tag[slot] = 0ull;
			}
			ptx::FenceMbarrierInit();
		}
		// Launch parity (no exit ticket): read the parity word, then count this CTA in; the last CTA to start resets the
		// count and flips the parity for the next launch (acq_rel orders every CTA's read before the flip).
		if (warp == 3 && lane == 0)
		{
			const u32 parity = *reinterpret_cast<volatile const u32*>(params.launch_parity) & 1u;
			const u32 old = ptx::AtomicAddAcqRel<1u>(params.started_ctas);
			if (old == (u32)grid - 1u)
			{
				*reinterpret_cast<volatile u32*>(params.started_ctas) = 0u;
				ptx::StoreRelease(params.launch_parity, parity ^ 1u);
			}
			smem.parity = (i32)parity;
		}
		// Everything above touches only this kernel's own state; the inputs (x, topk ids / weights) and the output are
		// touched only after griddepcontrol.wait below. With no programmatic dependency that wait returns at once.
		if (warp >= 1 && warp < 4)
		{ // epilogue constants (weights, not predecessor outputs) into shared memory before the dependency wait
			// (every load in flight before the first store: one DRAM round trip instead of one per iteration)
			const i32 epilogue_id = tid - 32;
			constexpr i32 LOADS_PER_THREAD = (HIDDEN_DIM / 8 + 32 * EPILOGUE_WARPS - 1) / (32 * EPILOGUE_WARPS);
			uint4 words[LOADS_PER_THREAD];
#pragma unroll
			for (i32 k = 0; k < LOADS_PER_THREAD; ++k)
			{
				const i32 i = epilogue_id + 32 * EPILOGUE_WARPS * k;
				words[k] = i < HIDDEN_DIM / 8 ? __ldg(reinterpret_cast<const uint4*>(params.norm_weight) + i) : make_uint4(0u, 0u, 0u, 0u);
			}
			const f32 scale = epilogue_id < 64 ? __ldg((epilogue_id < 32 ? params.scale_w13 : params.scale_w2) + (epilogue_id & 31)) : 0.f;
#pragma unroll
			for (i32 k = 0; k < LOADS_PER_THREAD; ++k)
			{
				const i32 i = epilogue_id + 32 * EPILOGUE_WARPS * k;
				if (i < HIDDEN_DIM / 8)
				{
					reinterpret_cast<uint4*>(smem.norm_weight)[i] = words[k];
				}
			}
			if (epilogue_id < 64)
			{
				smem.scales[epilogue_id >> 5][epilogue_id & 31] = scale;
			}
		}
		ptx::PdlWait();
		ptx::PdlLaunchDependents();
		// pull every token's activation row into L2 now (the consumers' first B loads then hit L2)
		if (warp == 1 && lane == 0)
		{
			for (i32 token = cta; token < tokens; token += grid)
			{
				ptx::BulkPrefetchL2(params.x + (size_t)token * HIDDEN_DIM, 8192);
			}
		}
		// routing: per-token local-expert masks, transposed into per-expert token bitmaps
		for (i32 word = (warp + WARPS - 4) % WARPS; word < num_words; word += WARPS)
		{ // consumer warps first
			const i32 token = word * 32 + lane;
			u32 mask = 0;
			if (token < tokens)
			{
				const int4* ids_ptr = reinterpret_cast<const int4*>(params.topk_ids + (size_t)token * 8);
				const int4 ids_low = __ldg(ids_ptr), ids_high = __ldg(ids_ptr + 1);
				const i32 route_ids[8] = { ids_low.x, ids_low.y, ids_low.z, ids_low.w, ids_high.x, ids_high.y, ids_high.z, ids_high.w };
#pragma unroll
				for (i32 route = 0; route < 8; ++route)
				{
					const i32 expert = route_ids[route];
					if ((u32)expert < 32u)
					{
						mask |= 1u << expert;
					}
				}
				smem.masks[token] = mask;
			}
			// lane t's expert mask -> lane e's token bitmap
			const u32 mine = ptx::WarpBitTranspose(mask, lane);
			smem.expert_tokens[lane][word] = mine;
		}
		__syncthreads();
		if (tid < 32)
		{
			i32 rows = 0;
			for (i32 word = 0; word < num_words; ++word)
			{
				smem.tokens_before[tid][word] = (u16)rows;
				rows += __popc(smem.expert_tokens[tid][word]);
			}
			const i32 expert_ctx = (rows + CONTEXT_TOKENS - 1) / CONTEXT_TOKENS;
			smem.expert_ctx[tid] = expert_ctx;
			const i32 rows_end = ptx::LanePrefixSum(rows, lane);
			smem.expert_first_row[tid] = rows_end - rows;
			if (tid == 31)
			{
				smem.num_route_rows = rows_end;
			}
			// contexts: expert tid gets expert_ctx consecutive entries of <= CONTEXT_TOKENS tokens
			const i32 ctx_end = ptx::LanePrefixSum(expert_ctx, lane);
			const i32 first_ctx = ctx_end - expert_ctx;
			for (i32 part = 0; part < expert_ctx; ++part)
			{
				// full groups first: an expert with 17-24 tokens runs as a two-tile + a cheaper one-tile context instead
				// of two balanced two-tile ones
				smem.ctx_expert[first_ctx + part] = (i16)tid;
				smem.ctx_rows[first_ctx + part] = (i16)(part < expert_ctx - 1 ? CONTEXT_TOKENS : rows - CONTEXT_TOKENS * (expert_ctx - 1));
				smem.ctx_first_row[first_ctx + part] = (i16)(rows_end - rows + part * CONTEXT_TOKENS);
			}
			if (tid == 31)
			{
				smem.num_ctx = ctx_end;
			}
		}
		__syncthreads();
		for (i32 token = tid; token < tokens; token += THREADS)
		{
			u32 mask = smem.masks[token];
			const i32 word = token >> 5;
			const u32 tokens_below = (1u << (token & 31)) - 1u;
			while (mask)
			{
				const i32 expert = __ffs(mask) - 1;
				mask &= mask - 1;
				const i32 route_row = smem.expert_first_row[expert] + smem.tokens_before[expert][word] + __popc(smem.expert_tokens[expert][word] & tokens_below);
				smem.row_to_token[route_row] = (u16)token;
			}
		}
		__syncthreads();

		const i32 num_ctx = smem.num_ctx;

		if (warp < 4)
		{
			ptx::SetMaxNRegDec<56>();
			if (warp == 0)
			{
				// producer: dynamic claiming (home context, then migrate to the busiest)
				const u64 policy = ptx::EvictFirstPolicy();
				i32 k = 0; // slots issued (meaningful in lane 0)
				// Items <= k-1-SLOTS are already consumed (issuing item k-1 required it), and waiting on their parity would
				// target a later phase of the slot barrier (deadlock), so only recent items are waited for.
				auto wait_consumed = [&](i32 j)
				{
					if (j >= 0 && j > k - 1 - SLOTS)
					{
						const u32 empty_bar = ptx::SharedAddress(&smem.slot_empty[j % SLOTS]), empty_parity = (u32)((j / SLOTS) & 1);
						ptx::MbarWaitSpin(empty_bar, empty_parity);
					}
				};
				i32 load_items[MAX_INFLIGHT]; // slot items of the last MAX_INFLIGHT weight loads (HBM streams)
				i32 num_loads = 0;
				auto prepare_slot = [&](i32 info) -> i32
				{
					if (k >= SLOTS)
					{
						wait_consumed(k - SLOTS);
					}
					const i32 load_limit = InfoPhase(info) ? 1 : params.gemm1_loads;
					if (num_loads >= load_limit)
					{ // at most load_limit weight loads in flight
						const i32 oldest_item = load_items[(num_loads - load_limit) % MAX_INFLIGHT];
						const u32 full_bar = ptx::SharedAddress(&smem.slot_full[oldest_item % SLOTS]), full_parity = (u32)((oldest_item / SLOTS) & 1);
						ptx::MbarWaitSpin(full_bar, full_parity);
					}
					load_items[num_loads % MAX_INFLIGHT] = k;
					++num_loads;
					const i32 ring_slot = k % SLOTS;
					StoreTag(&smem.slot_tag[ring_slot], k, info);
					ptx::MbarArriveExpectTx(ptx::SharedAddress(&smem.slot_full[ring_slot]), UNIT_BYTES);
					return ring_slot;
				};
				// home context: CTAs spread over the contexts by cost (a two-tile context's unit weighs 1.5 of a one-tile
				// unit's), so the slower two-tile contexts run out with the others instead of last (end skew)
				i32 home = -1;
				{
					i32 total_cost = 0;
					for (i32 ctx = 0; ctx < num_ctx; ++ctx)
					{
						total_cost += smem.ctx_rows[ctx] > 8 ? 3 : 2;
					}
					const i32 target = (2 * cta + 1) * total_cost; // the CTA's midpoint, in units of 1 / (2 G) of the total
					for (i32 ctx = 0, cost_sum = 0; ctx < num_ctx; ++ctx)
					{
						cost_sum += smem.ctx_rows[ctx] > 8 ? 3 : 2;
						if (cost_sum * 2 * grid > target)
						{
							home = ctx;
							break;
						}
					}
				}
				for (i32 phase = 0; phase < 2; ++phase)
				{
					u32* claims = params.claim_counters + smem.parity * PARITY_COUNTERS + phase * MAX_CTX;
					i32 ctx = home;
					i32 depth = phase == 0 ? CLAIM_DEPTH_GEMM1 : CLAIM_DEPTH_GEMM2;
					u32 pending = 0;
					const u32 phase_units = phase == 0 ? W13_UNITS : W2_UNITS;
					if (ctx >= 0 && lane == 0)
					{
						wait_consumed(k - depth);
						pending = atomicAdd(claims + ctx, (u32)UNITS_PER_CLAIM);
					}
					while (ctx >= 0)
					{
						const u32 claimed_unit = __shfl_sync(0xffffffffu, pending, 0);
						if (claimed_unit >= phase_units)
						{
							u32 best_left = 0;
							i32 best_ctx = 0x7fffffff;
							for (i32 candidate = lane; candidate < num_ctx; candidate += 32)
							{
								const u32 claimed = ptx::LoadRelaxed(claims + candidate);
								const u32 left = claimed < phase_units ? phase_units - claimed : 0u;
								if (left > best_left)
								{
									best_left = left;
									best_ctx = candidate;
								}
							}
#pragma unroll
							for (i32 distance = 16; distance; distance >>= 1)
							{
								const u32 peer_rem = __shfl_xor_sync(0xffffffffu, best_left, distance);
								const i32 peer_ctx = __shfl_xor_sync(0xffffffffu, best_ctx, distance);
								if (peer_rem > best_left || (peer_rem == best_left && peer_ctx < best_ctx))
								{
									best_left = peer_rem;
									best_ctx = peer_ctx;
								}
							}
							ctx = best_left >= MIN_MIGRATE_UNITS ? best_ctx : -1;
							depth = CLAIM_DEPTH_MIGRATED;
							if (ctx >= 0 && lane == 0)
							{
								wait_consumed(k - depth);
								pending = atomicAdd(claims + ctx, (u32)UNITS_PER_CLAIM);
							}
							continue;
						}
						if (lane == 0)
						{
							// next claim goes out first: its round trip (1-2 us under load) overlaps this chunk's issue
							wait_consumed(k + UNITS_PER_CLAIM - depth);
							const u32 next_claim = atomicAdd(claims + ctx, (u32)UNITS_PER_CLAIM);
							const i32 expert = smem.ctx_expert[ctx];
							for (i32 j = 0; j < UNITS_PER_CLAIM; ++j)
							{
								const u32 unit = claimed_unit + j;
								if (unit >= phase_units)
								{
									break;
								}
								const u8* src = phase == 0 ? params.w13 + ((size_t)expert * W13_UNITS + unit) * UNIT_BYTES
														   : params.w2 + ((size_t)expert * W2_UNITS + unit) * UNIT_BYTES;
								const i32 ring_slot = prepare_slot(MakeInfo(phase, ctx, (i32)unit));
								ptx::BulkLoadHint(
									ptx::SharedAddress(smem.ring[ring_slot]), src, UNIT_BYTES, ptx::SharedAddress(&smem.slot_full[ring_slot]), policy);
								++k;
							}
							pending = next_claim;
						}
						__syncwarp();
					}
				}
				if (lane == 0)
				{ // end-of-stream sentinel
					if (k >= SLOTS)
					{
						wait_consumed(k - SLOTS);
					}
					StoreTag(&smem.slot_tag[k % SLOTS], k, -1);
					ptx::MbarArrive(ptx::SharedAddress(&smem.slot_full[k % SLOTS]));
				}
				__syncwarp();
			}
			else
			{
				// epilogue (epilogue warp n owns reduction buffer n; items arrive round-robin)
				const i32 epilogue_warp = warp - 1;
				const i32 red_slot = epilogue_warp;
				u32 parity = 0;
				const i32 lane_row = lane >> 2;
				while (true)
				{
					ptx::MbarWaitSpin(ptx::SharedAddress(&smem.red_full[red_slot]), parity);
					const i32 info = smem.red_info[red_slot];
					if (info < 0)
					{
						break;
					}
					const i32 phase = InfoPhase(info), ctx = InfoContext(info), unit = InfoUnit(info);
					const i32 expert = smem.ctx_expert[ctx];
					const i32 rows = smem.ctx_rows[ctx], first_row = smem.ctx_first_row[ctx];
					const i32 tiles = (rows + 7) >> 3;
					f32 scale, norm_low = 0.f, norm_high = 0.f;
					scale = smem.scales[phase][expert] * okc::TWO62;
					if (phase == 1)
					{
						norm_low = 1.f + __bfloat162float(smem.norm_weight[16 * unit + lane_row]);
						norm_high = 1.f + __bfloat162float(smem.norm_weight[16 * unit + lane_row + 8]);
					}
					float4 partials[MAX_TILES];
#pragma unroll
					for (i32 tile = 0; tile < MAX_TILES; ++tile)
					{
						partials[tile] = make_float4(0.f, 0.f, 0.f, 0.f);
						if (tile < tiles)
						{
#pragma unroll
							for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
							{
								const float4 partial = smem.partials[red_slot][src_warp][tile][lane];
								partials[tile].x += partial.x;
								partials[tile].y += partial.y;
								partials[tile].z += partial.z;
								partials[tile].w += partial.w;
							}
						}
					}
					__syncwarp();
					if (lane == 0)
					{
						ptx::MbarArrive(ptx::SharedAddress(&smem.red_empty[red_slot]));
					}
					parity ^= 1;
					EpilogueStore<MAX_TILES>(params.inter, params.z, phase, unit, rows, first_row, partials, tiles, lane, scale, norm_low, norm_high, params.route_squares + smem.parity * MAX_ROWS);
					if (phase == 1)
					{
						if (lane == 0)
						{
							atomicAdd(&smem.gemm2_units[expert], 1);
						}
					}
				}
				// publish GEMM2 progress once: all 3 epilogue warps fence their stores, then warp 1 adds the per-expert counts
				__threadfence();
				ptx::NamedBarrierSync(1, 32 * EPILOGUE_WARPS);
				if (epilogue_warp == 0 && smem.gemm2_units[lane] > 0)
				{
					atomicAdd(params.done2 + smem.parity * PARITY_COUNTERS + lane, (u32)smem.gemm2_units[lane]);
				}
			}
			__syncwarp();
			ptx::SetMaxNRegInc<168>();
		}
		else
		{
			ptx::SetMaxNRegInc<224>();
			// consumers
			const i32 consumer_warp = warp - 4;
			const i32 lane_row = lane >> 2, block = lane & 3;
			const u32 k16 = 16u + params.zero; // opaque 16: the scale build's multiply stays an IMAD (FMA pipe)
			i32 k = 0, red_slot = 0, num_pushes = 0;
			u32 parity = 0;
			f32 acc[MAX_TILES][4];
			// reduction buffer handoff to the epilogue warps (one per item)
			auto push_reduction = [&](i32 info, i32 rows)
			{
				if (num_pushes >= RED_SLOTS)
				{
					ptx::MbarWaitSpin(ptx::SharedAddress(&smem.red_empty[red_slot]), parity ^ 1);
				}
				smem.partials[red_slot][consumer_warp][0][lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
				if (rows > 8)
				{
					smem.partials[red_slot][consumer_warp][1][lane] = make_float4(acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
				}
				if (consumer_warp == 0 && lane == 0)
				{
					smem.red_info[red_slot] = info;
				}
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(ptx::SharedAddress(&smem.red_full[red_slot]));
				}
				if (++red_slot == RED_SLOTS)
				{
					red_slot = 0;
					parity ^= 1;
				}
				++num_pushes;
			};
			while (true)
			{
				i32 info = LoadTag(&smem.slot_tag[k % SLOTS], k);
				if (info < 0)
				{
					break;
				}
				const i32 phase = InfoPhase(info), ctx = InfoContext(info);
				const i32 first_row = smem.ctx_first_row[ctx], rows = smem.ctx_rows[ctx];
				// regular run: consecutive units of one context share the activations in registers
				u32 B[MAX_TILES][8][8];
				{
					const u64 poll_start = ptx::GlobalTimer();
					bool missing, first = true;
					do
					{
						missing = false;
#pragma unroll
						for (i32 tile = 0; tile < MAX_TILES; ++tile)
						{
							const i32 context_row = tile * 8 + lane_row;
							const bool valid = context_row < rows;
							const __nv_bfloat16* row = nullptr;
							if (valid)
							{
								row = phase == 0 ? params.x + (size_t)smem.row_to_token[first_row + context_row] * HIDDEN_DIM : params.inter + (size_t)(first_row + context_row) * HIDDEN_DIM;
							}
#pragma unroll
							for (i32 c = 0; c < 8; ++c)
							{
								uint4 words0 = make_uint4(0, 0, 0, 0), words1 = words0;
								if (valid)
								{
									const uint4* src = reinterpret_cast<const uint4*>(row + consumer_warp * 512 + c * 64 + block * 16);
									// the first attempt through L1 (the two 16-B halves of each 32-B sector: one L2
									// request); a GEMM2 retry after a missing GEMM1 result (sentinel) must bypass it
									if (phase == 0 || first)
									{
										words0 = __ldca(src);
										words1 = __ldca(src + 1);
									}
									else
									{
										words0 = __ldcg(src);
										words1 = __ldcg(src + 1);
									}
								}
								B[tile][c][0] = words0.x;
								B[tile][c][1] = words0.y;
								B[tile][c][2] = words0.z;
								B[tile][c][3] = words0.w;
								B[tile][c][4] = words1.x;
								B[tile][c][5] = words1.y;
								B[tile][c][6] = words1.z;
								B[tile][c][7] = words1.w;
							}
						}
						if (phase == 1)
						{ // GEMM1 results still missing in this warp's K slice? (NaN sentinel: a 0xFFFF half)
							// a half equal to 0xFFFF is a zero half of ~w: (-(w + 0x10002)) & w & 0x80008000 is the exact
							// any-zero-half test, one IADD3 + one LOP3 per word
							u32 zero_halves = 0;
#pragma unroll
							for (i32 tile = 0; tile < MAX_TILES; ++tile)
#pragma unroll
								for (i32 c = 0; c < 8; ++c)
#pragma unroll
									for (i32 i = 0; i < 8; ++i)
									{
										const u32 word = B[tile][c][i];
										zero_halves |= (0u - (word + 0x10002u)) & word;
									}
							missing = __any_sync(0xffffffffu, (zero_halves & 0x80008000u) != 0u);
							first = false;
							if (missing)
							{
								__nanosleep(128);
								if (ptx::GlobalTimer() - poll_start > 500000000ull)
								{
									missing = false; // bounded: wrong result with no signal, no hang here
								}
							}
						}
					} while (missing);
				}
				const i32 key = info >> 16; // phase and context
				while (true)
				{
					const i32 slot = k % SLOTS;
					ptx::MbarWaitSpin(ptx::SharedAddress(&smem.slot_full[slot]), (u32)((k / SLOTS) & 1));
					if (rows <= 8)
					{
						ComputeUnit<1, EXACT>(smem.ring[slot], consumer_warp, lane, k16, B, acc);
					}
					else
					{
						ComputeUnit<2, EXACT>(smem.ring[slot], consumer_warp, lane, k16, B, acc);
					}
					ptx::FenceProxyAsync(); // write-after-read vs the next bulk copy into this slot
					__syncwarp();
					if (lane == 0)
					{
						ptx::MbarArrive(ptx::SharedAddress(&smem.slot_empty[slot]));
					}
					++k;
					push_reduction(info, rows);
					const i32 next_info = LoadTag(&smem.slot_tag[k % SLOTS], k); // next item: same context -> keep the activations
					if (next_info < 0 || (next_info >> 16) != key)
					{
						break;
					}
					info = next_info;
				}
			}
			// one end-of-stream sentinel per epilogue warp
			for (i32 i = 0; i < RED_SLOTS; ++i)
			{
				if (num_pushes >= RED_SLOTS)
				{
					ptx::MbarWaitSpin(ptx::SharedAddress(&smem.red_empty[red_slot]), parity ^ 1);
				}
				if (consumer_warp == 0 && lane == 0)
				{
					smem.red_info[red_slot] = -1;
				}
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(ptx::SharedAddress(&smem.red_full[red_slot]));
				}
				if (++red_slot == RED_SLOTS)
				{
					red_slot = 0;
					parity ^= 1;
				}
				++num_pushes;
			}
			ptx::SetMaxNRegDec<168>();
		}
		__syncthreads();
		if (cta >= 32)
		{
			return; // only CTAs < 32 run the final pass
		}

		// final pass: out[t] = sum_r weight_r * rmsnorm(z_r), an item being 1 / 16 of a token's row
		{
			constexpr i32 ITEMS_PER_TOKEN = 16, ITEM_VECS = 2, ITEM_COLUMNS = HIDDEN_DIM / ITEMS_PER_TOKEN;
			const i32 num_items = tokens * ITEMS_PER_TOKEN;
			i32 item = cta + 32 * warp;
			// prefetch this warp's first item's routing (input data, no dependency)
			i32 next_id = -1;
			f32 next_weight = 0.f;
			if (item < num_items && lane < 8)
			{
				next_id = __ldg(params.topk_ids + (size_t)(item / ITEMS_PER_TOKEN) * 8 + lane);
				next_weight = __ldg(params.topk_w + (size_t)(item / ITEMS_PER_TOKEN) * 8 + lane);
			}
			{ // one wait for all GEMM2 work (lane e polls expert e)
				if (smem.expert_ctx[lane] > 0)
				{
					SpinUntilCounterReaches(params.done2 + smem.parity * PARITY_COUNTERS + lane, (u32)(W2_UNITS * smem.expert_ctx[lane]));
				}
				__syncwarp();
			}
			for (; item < num_items; item += 32 * WARPS)
			{
				const i32 token = item / ITEMS_PER_TOKEN, first_column = (item % ITEMS_PER_TOKEN) * ITEM_COLUMNS;
				const i32 route_id = next_id;
				const f32 route_weight = next_weight;
				const i32 next_item = item + 32 * WARPS;
				if (next_item < num_items && lane < 8)
				{
					next_id = __ldg(params.topk_ids + (size_t)(next_item / ITEMS_PER_TOKEN) * 8 + lane);
					next_weight = __ldg(params.topk_w + (size_t)(next_item / ITEMS_PER_TOKEN) * 8 + lane);
				}
				const i32 word = token >> 5;
				const u32 tokens_below = (1u << (token & 31)) - 1u;
				i32 route_row = 0;
				bool is_local = false;
				const i32 expert = route_id;
				if (lane < 8 && (u32)expert < 32u)
				{
					is_local = true;
					route_row = smem.expert_first_row[expert] + smem.tokens_before[expert][word] + __popc(smem.expert_tokens[expert][word] & tokens_below);
				}
				const f32 squares = is_local ? __ldcg(params.route_squares + smem.parity * MAX_ROWS + route_row) : 0.f;
				const u32 local_lanes = __ballot_sync(0xffffffffu, is_local);
				float4 route_values[8][ITEM_VECS]; // all routes' loads issued together (one L2 round trip); absent routes read as 0
#pragma unroll
				for (i32 route = 0; route < 8; ++route)
				{
					const i32 peer_row = __shfl_sync(0xffffffffu, route_row, route);
					const float4* row_ptr = reinterpret_cast<const float4*>(params.z + (size_t)peer_row * HIDDEN_DIM + first_column + lane * 4 * ITEM_VECS);
#pragma unroll
					for (i32 vec = 0; vec < ITEM_VECS; ++vec)
					{
						route_values[route][vec] = make_float4(0.f, 0.f, 0.f, 0.f);
						if ((local_lanes >> route) & 1u)
						{
							route_values[route][vec] = __ldcg(row_ptr + vec);
						}
					}
				}
				const f32 coefficient = is_local ? route_weight * rsqrtf(squares * (1.f / 4096.f) + 1e-8f) : 0.f;
				f32 sums[4 * ITEM_VECS];
#pragma unroll
				for (i32 vec = 0; vec < 4 * ITEM_VECS; ++vec)
				{
					sums[vec] = 0.f;
				}
#pragma unroll
				for (i32 route = 0; route < 8; ++route)
				{
					const f32 peer_coef = __shfl_sync(0xffffffffu, coefficient, route); // 0 for absent routes (their v is 0 too)
#pragma unroll
					for (i32 vec = 0; vec < ITEM_VECS; ++vec)
					{
						sums[4 * vec] += peer_coef * route_values[route][vec].x;
						sums[4 * vec + 1] += peer_coef * route_values[route][vec].y;
						sums[4 * vec + 2] += peer_coef * route_values[route][vec].z;
						sums[4 * vec + 3] += peer_coef * route_values[route][vec].w;
					}
				}
				u32 packed[2 * ITEM_VECS];
#pragma unroll
				for (i32 vec = 0; vec < 2 * ITEM_VECS; ++vec)
				{
					__nv_bfloat162 pair = __floats2bfloat162_rn(sums[2 * vec], sums[2 * vec + 1]);
					packed[vec] = *reinterpret_cast<u32*>(&pair);
				}
				__nv_bfloat16* out_ptr = params.out + (size_t)token * HIDDEN_DIM + first_column + lane * 4 * ITEM_VECS;
#pragma unroll
				for (i32 vec = 0; vec < ITEM_VECS / 2; ++vec)
				{
					reinterpret_cast<uint4*>(out_ptr)[vec] = make_uint4(packed[4 * vec], packed[4 * vec + 1], packed[4 * vec + 2], packed[4 * vec + 3]);
				}
			}
		}

		{ // after the outputs: restore the inter sentinel for the next call (all GEMM2 reads are done)
			const uint4 ones = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
			for (i32 route_row = cta + 32 * warp; route_row < smem.num_route_rows; route_row += 32 * WARPS)
			{
				uint4* row = reinterpret_cast<uint4*>(params.inter + (size_t)route_row * HIDDEN_DIM);
#pragma unroll 4
				for (i32 i = lane; i < HIDDEN_DIM / 8; i += 32)
				{
					row[i] = ones;
				}
			}
		}

		// exit: re-arm the other parity's counters and sums (this CTA's share), then just leave
		{
			const i32 other_parity = smem.parity ^ 1;
			for (i32 i = cta * THREADS + tid; i < PARITY_COUNTERS; i += 32 * THREADS)
			{
				params.done2[other_parity * PARITY_COUNTERS + i] = 0u; // done2|claim_counters
			}
			for (i32 i = cta * THREADS + tid; i < MAX_ROWS; i += 32 * THREADS)
			{
				params.route_squares[other_parity * MAX_ROWS + i] = 0.f;
			}
		}
	}
} // namespace

// moe/nvfp4_expert_stream_binding.cu
// Torch binding of the stream kernel: expert_stream_run, one launch for
// M = x.size(0) <= MAX_TOKENS tokens. Host side: _expert_layout_stream_state,
// _expert_layout_stream_gemm1_loads.

// counters: [0] CTAs started, [1] launch parity, then from word 128 two sets of done2 and claim counters. pdl: programmatic
// dependent launch, the kernel may start while its predecessor runs (griddepcontrol.wait orders the input reads).
void expert_stream_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor scale_w13, torch::Tensor scale_w2, torch::Tensor norm_weight, torch::Tensor x,
	torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor inter, torch::Tensor z, torch::Tensor squares, torch::Tensor counters,
	torch::Tensor out, int64_t grid, bool exact, int64_t gemm1_loads, bool pdl)
{
	const int64_t tokens = x.size(0);
	TORCH_CHECK(
		tokens <= MAX_TOKENS && inter.size(0) >= 8 * tokens && z.size(0) >= 8 * tokens, "expert_stream_run: M <= ", MAX_TOKENS, ", inter / z rows >= 8 M");
	Params params;
	params.gemm1_loads = (i32)gemm1_loads;
	params.zero = 0;
	params.w13 = w13.data_ptr<u8>();
	params.w2 = w2.data_ptr<u8>();
	params.scale_w13 = scale_w13.data_ptr<f32>();
	params.scale_w2 = scale_w2.data_ptr<f32>();
	params.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
	params.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
	params.topk_ids = topk_ids.data_ptr<i32>();
	params.topk_w = topk_w.data_ptr<f32>();
	params.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
	params.z = z.data_ptr<f32>();
	params.route_squares = squares.data_ptr<f32>();
	u32* counter_base = reinterpret_cast<u32*>(counters.data_ptr<i32>());
	params.started_ctas = counter_base;
	params.launch_parity = counter_base + 1;
	params.done2 = counter_base + 128;
	params.claim_counters = counter_base + 128 + 32;
	params.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
	params.tokens = (i32)tokens;
	const okc::LaunchSpec spec{ dim3((u32)grid), dim3(THREADS), sizeof(Smem), at::cuda::getCurrentCUDAStream(), pdl };
	OKC_CUDA_CHECK(exact ? okc::Launch<ExpertStreamKernel<true>>(spec, params) : okc::Launch<ExpertStreamKernel<false>>(spec, params));
}

'''
)
_EXPERT_WGMMA_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>
'''
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_WARP_CUH
    + r'''// core/wgmma.cuh
// wgmma group control and shared-memory matrix descriptors, sm_90a. The mma_async wrappers themselves are in
// wgmma_ops.cuh.
//

namespace okc::ptx
{
	__device__ __forceinline__ void WgmmaFence()
	{
		asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
	}

	__device__ __forceinline__ void WgmmaCommit()
	{
		asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
	}

	// Waits until at most PENDING committed wgmma groups of this warpgroup are in flight.
	template<i32 PENDING>
	__device__ __forceinline__ void WgmmaWait()
	{
		asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(PENDING) : "memory");
	}

	enum class Swizzle : u32
	{
		None = 0,
		B128 = 1,
		B64 = 2,
		B32 = 3
	};

	// The descriptor fields computed shift-then-mask, not mask-then-shift: equal values, but for a run-time address
	// ptxas emits a different instruction sequence, so the callers that use this form keep it.
	template<Swizzle SWIZZLE>
	__device__ __forceinline__ u64 SmemDescriptorShiftMask(u32 address, u32 leading_bytes, u32 stride_bytes)
	{
		return static_cast<u64>((address >> 4) & 0x3FFF) | (static_cast<u64>((leading_bytes >> 4) & 0x3FFF) << 16)
			| (static_cast<u64>((stride_bytes >> 4) & 0x3FFF) << 32) | (static_cast<u64>(SWIZZLE) << 62);
	}
}

// core/wgmma_ops.cuh
// wgmma.mma_async wrappers, sm_90a: D[64 x N] (+)= A[64 x K] * B[K x N], one wrapper per (family, N). Every
// accumulator element is bound as its own asm operand, so the register allocator keeps the whole tile in registers
// across the asynchronous group.
//
// Families (Rs: A from registers; B always a descriptor):
//   WgmmaBf16Rs<N>          bf16, D += A * B (scale-d immediate 1)
//   WgmmaBf16RsOverwrite<N> bf16, D = A * B (immediate 0, "=f": the old accumulator values are dead)
// B operands are K-major unless noted. Accumulator layout: the PTX wgmma fragment order.
// One instantiation per OKC_WGMMA_* line below.

// Operand-string and operand-list tables: OKC_WG_L<n> = "%0, ..., %n-1", OKC_WG_OPS<n>(C, X) = C(X[0]), ...

#define OKC_WG_S0 "%0, %1, %2, %3"
#define OKC_WG_S4 "%4, %5, %6, %7"
#define OKC_WG_S8 "%8, %9, %10, %11"
#define OKC_WG_S12 "%12, %13, %14, %15"
#define OKC_WG_S16 "%16, %17, %18, %19"
#define OKC_WG_S20 "%20, %21, %22, %23"
#define OKC_WG_S24 "%24, %25, %26, %27"
#define OKC_WG_S28 "%28, %29, %30, %31"
#define OKC_WG_O4(C, X, I) C(X[I]), C(X[I + 1]), C(X[I + 2]), C(X[I + 3])
#define OKC_WG_L4 OKC_WG_S0
#define OKC_WG_OPS4(C, X) OKC_WG_O4(C, X, 0)
#define OKC_WG_L8 OKC_WG_L4 ", " OKC_WG_S4
#define OKC_WG_OPS8(C, X) OKC_WG_OPS4(C, X), OKC_WG_O4(C, X, 4)
#define OKC_WG_L12 OKC_WG_L8 ", " OKC_WG_S8
#define OKC_WG_OPS12(C, X) OKC_WG_OPS8(C, X), OKC_WG_O4(C, X, 8)
#define OKC_WG_L16 OKC_WG_L12 ", " OKC_WG_S12
#define OKC_WG_OPS16(C, X) OKC_WG_OPS12(C, X), OKC_WG_O4(C, X, 12)
#define OKC_WG_L20 OKC_WG_L16 ", " OKC_WG_S16
#define OKC_WG_OPS20(C, X) OKC_WG_OPS16(C, X), OKC_WG_O4(C, X, 16)
#define OKC_WG_L24 OKC_WG_L20 ", " OKC_WG_S20
#define OKC_WG_OPS24(C, X) OKC_WG_OPS20(C, X), OKC_WG_O4(C, X, 20)
#define OKC_WG_L28 OKC_WG_L24 ", " OKC_WG_S24
#define OKC_WG_OPS28(C, X) OKC_WG_OPS24(C, X), OKC_WG_O4(C, X, 24)
#define OKC_WG_L32 OKC_WG_L28 ", " OKC_WG_S28
#define OKC_WG_OPS32(C, X) OKC_WG_OPS28(C, X), OKC_WG_O4(C, X, 28)

namespace okc::ptx
{
	template<i32 N>
	__device__ __forceinline__ void WgmmaBf16Rs(f32* acc, const u32* a, u64 desc_b);

#define OKC_WGMMA_BF16_RS(N, COUNT, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaBf16Rs<N>(f32* acc, const u32* a, u64 desc_b) \
	{ \
		asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" OKC_WG_L##COUNT "}, " TAIL ";" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b)); \
	}
	OKC_WGMMA_BF16_RS(8, 4, "{%4, %5, %6, %7}, %8, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(16, 8, "{%8, %9, %10, %11}, %12, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(24, 12, "{%12, %13, %14, %15}, %16, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(32, 16, "{%16, %17, %18, %19}, %20, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(40, 20, "{%20, %21, %22, %23}, %24, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(48, 24, "{%24, %25, %26, %27}, %28, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(56, 28, "{%28, %29, %30, %31}, %32, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(64, 32, "{%32, %33, %34, %35}, %36, 1, 1, 1, 0")

	template<i32 N>
	__device__ __forceinline__ void WgmmaBf16RsOverwrite(f32* acc, const u32* a, u64 desc_b);

#define OKC_WGMMA_BF16_RS_OVERWRITE(N, COUNT, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaBf16RsOverwrite<N>(f32* acc, const u32* a, u64 desc_b) \
	{ \
		asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" OKC_WG_L##COUNT "}, " TAIL ";" \
			: OKC_WG_OPS##COUNT("=f", acc) \
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b)); \
	}
	OKC_WGMMA_BF16_RS_OVERWRITE(8, 4, "{%4, %5, %6, %7}, %8, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(16, 8, "{%8, %9, %10, %11}, %12, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(24, 12, "{%12, %13, %14, %15}, %16, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(32, 16, "{%16, %17, %18, %19}, %20, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(40, 20, "{%20, %21, %22, %23}, %24, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(48, 24, "{%24, %25, %26, %27}, %28, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(56, 28, "{%28, %29, %30, %31}, %32, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(64, 32, "{%32, %33, %34, %35}, %36, 0, 1, 1, 0")
}

'''
    + _MOE_NVFP4_EXPERT_EPILOGUE_CUH
    + _CORE_TRACE_HANDLE_CUH
    + r'''// moe/nvfp4_expert_wgmma_stream.cuh
// The wgmma-stream MoE kernel: 64..384 tokens, 32 local experts, NVFP4 weights, BF16
// activations, one launch per call (okc::ExpertWgmmaStreamKernel, launched by
// LaunchExpertWgmma at the end of this file). Host side:
// _expert_layout_wgmma_weights, _expert_layout_wgmma_pack_scales,
// _expert_layout_wgmma_scratch. Weights whose scale bytes fail
// _expert_layout_scales_prmt_exact or do not fit the packed copy run a stream kernel.
//
// Operating model
// - Shape: grid = SM count, one CTA per SM (co-residency is relied on, on an otherwise
//   idle GPU, not requested: its cross-CTA waits are unbounded), 640 threads = 20 warps,
//   5 per SMSP. Warps
//   0..15 are the consumers on 112 registers, 4 warpgroups of 128 threads. Warp 16
//   streams weights; warp 17 computes this CTA's stage ranges, then streams activations
//   (32 registers each). Warps 18 and 19 only give their registers back.
// - Terms. Job: up to MAX_JOB_TOKENS of one expert's tokens. An expert's jobs are chunks
//   of its sorted route entries; experts with > SMALL_JOB tokens come first, the small
//   ones (one job each) last. Unit: (job, 256 weight rows), 32 per job in phase A (W13,
//   then SwiGLU into inter), 16 in phase B (W2). Stage: 256 K of a unit, 16 per unit.
//   N-tile: 8 of a job's tokens.
// - Math: "RS-wgmma" = wgmma with A in registers (register source). Warpgroup q owns 64
//   of a unit's rows and accumulates them over K with wgmma m64nNk16, A dequantized from
//   the K-permuted weight copy, B from a shared-memory ring, N = 8 x n-tiles. It runs its
//   own epilogue; nothing passes between warpgroups.
// - Setup, in every CTA: x into L2, then BuildRoutes (same tables everywhere), then this
//   CTA's share of x rows gathered into gathered_x in wgmma B layout, finished before
//   the producers start so these reads do not queue behind every CTA's first weight
//   stages. Named barrier 7 hands the routing tables to warp 17, barrier 2 joins consumers
//   and producers.
// - Stream: each CTA runs a contiguous cost-weighted stage range of phase A, then of
//   phase B. Weight ring: 3 slots, one bulk copy per stage, a slot freed once the stage's
//   codes and scales are in registers. Activation ring: 3 slots, one bulk copy per stage
//   from gathered_x (A) or inter (B), a slot freed when the stage's last wgmma retired.
// - Stream-K: a unit cut between CTAs adds each share's partial sums to a fixup slot in
//   global memory, in FP32; one share then runs the epilogue. Phase A: the share whose
//   atomic count reaches 16 stages, the CTA running a range's trailing partial unit first
//   so that it completes early. Phase B: the designated finisher, the share holding stage
//   0, which waits for the others' counts.
// - Cross-CTA dependencies, both waited on by warp 17 alone: gathered_rows (a job's x rows
//   are all gathered), gemm1_done (both phase-A units behind a phase-B stage's columns are
//   done, 8 = 2 units x 4 warpgroups).
// - End: a grid barrier on counters[4 + generation parity], then the final pass: each CTA
//   writes the tokens with token mod grid = its index, y to RMSNorm, route weights and sum
//   over routes, then zeroes its share of the per-launch flags. The kernel issues
//   griddepcontrol.wait at entry and launch_dependents after phase B.
//   Every launch in this file is plain: the wait returns at once, nothing depends.
// - Invariants: no call and no merge of the consumer and helper paths (ptxas
//   would serialize every wgmma or spill: see RunPhase, CONSUMER_REGS); no zeroing of
//   the accumulators (RunSegment); weights and x slots released at the points above.

#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)

namespace okc
{
	constexpr i32 MIN_TOKENS = 64; // smallest M the kernel runs (the stream kernel measured faster below it)
	constexpr i32 LOCAL_EXPERTS = 32;  // local experts: route ids in [local_start, local_start + LOCAL_EXPERTS)

	// L2 policies (the SM90 cache-hint encodings): weights stream through once (evict first); inter and route_out are re-read
	// later in the same call (evict last). Hints only: results are unchanged.
	constexpr u64 L2_EVICT_FIRST = ptx::L2_POLICY_EVICT_FIRST;
	constexpr u64 L2_EVICT_LAST = ptx::L2_POLICY_EVICT_LAST;

	constexpr i32 HIDDEN_DIM = 4096;
	constexpr i32 CONSUMERS = 16, CONSUMER_THREADS = CONSUMERS * 32; // compute warps (4 consumer warpgroups)
	constexpr i32 THREADS = CONSUMER_THREADS + 64;         // CONSUMER_THREADS compute threads + the two producer warps (LAUNCH_THREADS adds two warps that only give registers back)
// CTA barrier over the CONSUMER_THREADS compute threads only (the producer warps sync with them through mbarriers and barrier 2)
#define CTA_SYNC() ptx::NamedBarrierSync<1, CONSUMER_THREADS>()
#define WS_JOIN() ptx::NamedBarrierSync<2, CONSUMER_THREADS + 64>()
#ifndef EXPERT_WGMMA_SMALL_EXPERT_TOKENS
#define EXPERT_WGMMA_SMALL_EXPERT_TOKENS 8
#endif
	constexpr i32 SMALL_JOB = EXPERT_WGMMA_SMALL_EXPERT_TOKENS; // jobs of experts with at most SMALL_JOB tokens go last
	constexpr i32 MAX_JOB_TOKENS = 64;      // max tokens of a fat job (longer jobs are split into chunks)
	constexpr i32 MAX_TOKENS = 384, MAX_ROWS = MAX_TOKENS * 8, MAX_JOBS = 32 + MAX_ROWS / MAX_JOB_TOKENS + 8;
	constexpr i32 Y_ROW_WORDS = HIDDEN_DIM / 2; // route_out words per route row (BF16 pairs)

	constexpr i32 TRACE_LANES = (THREADS + 64) / 32; // (it sizes okc::TraceRef, an empty type here)

	struct Params
	{
		const f32* scale_w13;
		const f32* scale_w2;
		const __nv_bfloat16* norm_weight; // post_norm_w as given (bf16); 1 + w is formed in FP32 here
		const u8* w13;
		const u8* w2; // the packed K-permuted copies: [256-row unit][stage][warpgroup][8864 B]
		__nv_bfloat16* gathered_x;
		__nv_bfloat16* inter; // gathered_x and inter: per job, per stage, wgmma B layout [stage][n8][k8][8][8]
		i32* gathered_rows;       // per job, rows of gathered_x written
		i32* gemm1_done;       // per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)
		u32 zero;          // always 0 (opaque to the compiler)
		const __nv_bfloat16* x;
		const i32* topk_ids;
		const f32* topk_w;
		i32 tokens, local_start;
		i32* counters;  // [8]: 3 launch generation, 4 / 5 grid barrier counters (by generation parity)
		f32* route_out; // [MAX_ROWS, HIDDEN_DIM]
		__nv_bfloat16* out;
	};

	struct Smem
	{
		u64 barriers[24];       // indexed by BAR_WEIGHTS_FULL, BAR_WEIGHTS_EMPTY, BAR_X_FULL, BAR_X_EMPTY
		i32 warpgroup_last[4];      // this warpgroup completed a split unit
		i32 cost_prefix_a[MAX_JOBS + 1];  // phase-A cost prefix per job
		i32 cost_prefix_b[MAX_JOBS + 1]; // phase-B cost prefix per job
		i32 job_first_row[MAX_JOBS + 1]; // first padded row of each job in gathered_x / inter (rows padded to 8 per job)
		u32 total_cost_a;           // phase-A total cost
		u32 total_cost_b;          // phase-B total cost
		i32 ranges[4];         // this CTA's phase A and phase B stage ranges
		i32 warp_rows[CONSUMERS][32];
		i32 job_expert[MAX_JOBS], job_first_entry[MAX_JOBS], job_tokens[MAX_JOBS]; // per job: expert, first sorted entry, tokens
		i32 fat_jobs, small_jobs;                     // jobs of experts with > SMALL_JOB / <= SMALL_JOB tokens
		i32 generation;  // the grid barrier's generation at launch start (+1 per launch): picks this launch's barrier counter
		i8 route_expert[MAX_ROWS];
		i16 row_to_route[MAX_ROWS]; // route row -> route (token * 8 + slot), sorted by expert
		i16 route_to_row[MAX_ROWS]; // route -> route row, -1 if not local
	};

	// floor(value * factor / grid) without an integer divide (per-launch code runs from a cold instruction cache, where the
	// divide subroutines cost ~1 us): value * factor < 2^24, inv_grid ~ 1 / grid, then an exact +-1 fix-up
	__device__ __forceinline__ i32 MulDivGrid(i32 value, i32 factor, i32 grid, f32 inv_grid)
	{
		const i32 product = value * factor;
		i32 quotient = __float2int_rz((f32)product * inv_grid);
		if (quotient * grid > product)
		{
			--quotient;
		}
		else if ((quotient + 1) * grid <= product)
		{
			++quotient;
		}
		return quotient;
	}
	extern __shared__ __align__(16) u8 smem_raw[];
	// routing prologue (every CTA, identical result)
	__device__ void BuildRoutes(const Params& params, Smem& smem)
	{
		const i32 tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
		const i32 num_routes = params.tokens * 8;
		const i32 warp_routes = ((num_routes + CONSUMERS * 32 - 1) / (CONSUMERS * 32)) * 32;
		const i32 first_route = warp * warp_routes, end_route = min(num_routes, first_route + warp_routes);
		if (tid < CONSUMERS * 32)
		{
			smem.warp_rows[tid >> 5][tid & 31] = 0;
		}
		{ // 16 B loads (the caller guarantees the alignment): one or two per thread, all issued before the stores
			constexpr i32 LOADS_PER_THREAD = (MAX_ROWS / 4 + CONSUMER_THREADS - 1) / CONSUMER_THREADS;
			int4 id_vectors[LOADS_PER_THREAD];
			const i32 num_vectors = num_routes >> 2;
#pragma unroll
			for (i32 k = 0; k < LOADS_PER_THREAD; ++k)
			{
				const i32 vector = tid + k * CONSUMER_THREADS;
				id_vectors[k] = vector < num_vectors ? __ldg(reinterpret_cast<const int4*>(params.topk_ids) + vector) : make_int4(0, 0, 0, 0);
			}
#pragma unroll
			for (i32 k = 0; k < LOADS_PER_THREAD; ++k)
			{
				const i32 vector = tid + k * CONSUMER_THREADS;
				if (vector < num_vectors)
				{
					const i32 ids[4] = { id_vectors[k].x - params.local_start, id_vectors[k].y - params.local_start, id_vectors[k].z - params.local_start, id_vectors[k].w - params.local_start };
					char4 local_ids;
					local_ids.x = (i8)((ids[0] >= 0 && ids[0] < LOCAL_EXPERTS) ? ids[0] : -1);
					local_ids.y = (i8)((ids[1] >= 0 && ids[1] < LOCAL_EXPERTS) ? ids[1] : -1);
					local_ids.z = (i8)((ids[2] >= 0 && ids[2] < LOCAL_EXPERTS) ? ids[2] : -1);
					local_ids.w = (i8)((ids[3] >= 0 && ids[3] < LOCAL_EXPERTS) ? ids[3] : -1);
					*reinterpret_cast<char4*>(&smem.route_expert[vector * 4]) = local_ids;
				}
			}
		}
		CTA_SYNC();
		for (i32 base = first_route; base < end_route; base += 32)
		{
			const i32 i = base + lane;
			const i32 expert = (i < end_route) ? (i32)smem.route_expert[i] : -1;
			const u32 peers = __match_any_sync(0xffffffffu, expert);
			if (expert >= 0 && lane == __ffs(peers) - 1)
			{
				smem.warp_rows[warp][expert] += __popc(peers);
			}
		}
		CTA_SYNC();
		if (warp == 0)
		{
			i32 warp_rows[CONSUMERS];
			i32 rows = 0;
#pragma unroll
			for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
			{
				warp_rows[src_warp] = (lane < LOCAL_EXPERTS) ? smem.warp_rows[src_warp][lane] : 0;
				rows += warp_rows[src_warp];
			}
			const i32 first_row = ptx::LanePrefixSum(rows, lane) - rows;
			i32 next_row = first_row;
#pragma unroll
			for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
			{
				smem.warp_rows[src_warp][lane] = next_row;
				next_row += warp_rows[src_warp];
			}
			// jobs: experts with > SMALL_JOB rows (chunks of MAX_JOB_TOKENS) first, then those with <= SMALL_JOB (one job); expert order within each
			const i32 fat_jobs = rows > SMALL_JOB ? (rows + MAX_JOB_TOKENS - 1) / MAX_JOB_TOKENS : 0;
			const i32 small_jobs = (rows > 0 && rows <= SMALL_JOB) ? 1 : 0;
			i32 fat_end = fat_jobs, small_end = small_jobs;
#pragma unroll
			for (i32 distance = 1; distance < 32; distance <<= 1)
			{
				i32 peer_fat = __shfl_up_sync(0xffffffffu, fat_end, distance), peer_small = __shfl_up_sync(0xffffffffu, small_end, distance);
				if (lane >= distance)
				{
					fat_end += peer_fat;
					small_end += peer_small;
				}
			}
			const i32 total_fat = __shfl_sync(0xffffffffu, fat_end, 31), total_small = __shfl_sync(0xffffffffu, small_end, 31);
			i32 first_fat = fat_end - fat_jobs, first_small = total_fat + small_end - small_jobs;
			for (i32 chunk = 0; chunk < fat_jobs; ++chunk)
			{
				smem.job_expert[first_fat + chunk] = lane;
				smem.job_first_entry[first_fat + chunk] = first_row + chunk * MAX_JOB_TOKENS;
				smem.job_tokens[first_fat + chunk] = min(MAX_JOB_TOKENS, rows - chunk * MAX_JOB_TOKENS);
			}
			if (small_jobs)
			{
				smem.job_expert[first_small] = lane;
				smem.job_first_entry[first_small] = first_row;
				smem.job_tokens[first_small] = rows;
			}
			if (lane == 0)
			{
				smem.fat_jobs = total_fat;
				smem.small_jobs = total_small;
			}
			__syncwarp();
		}
		CTA_SYNC();
		for (i32 base = first_route; base < end_route; base += 32)
		{
			const i32 i = base + lane;
			const i32 expert = (i < end_route) ? (i32)smem.route_expert[i] : -1;
			const u32 peers = __match_any_sync(0xffffffffu, expert);
			if (expert >= 0)
			{
				const i32 route_row = smem.warp_rows[warp][expert] + __popc(peers & ((1u << lane) - 1u));
				smem.row_to_route[route_row] = (i16)i;
				smem.route_to_row[i] = (i16)route_row;
			}
			else if (i < end_route)
			{
				smem.route_to_row[i] = -1;
			}
			__syncwarp();
			if (expert >= 0 && lane == __ffs(peers) - 1)
			{
				smem.warp_rows[warp][expert] += __popc(peers);
			}
			__syncwarp();
		}
		CTA_SYNC();
	}

	// the packed copy (_expert_layout_wgmma_pack_scales): per warp slice of a stage 128 B low words [lane], 32 B high bytes
	// [lane], 4 B {bf16x2 base} + 4 B pad (stages stay 128 B aligned: without the pad it costs 1%): the slice's 256 scale
	// bytes as 5-bit offsets from its smallest byte, or each half's (rows g, rows g + 8), 3.82% fewer bytes per stage
	constexpr i32 SCALE_BYTES_PER_WARP = 168;
	constexpr i32 STAGE_BYTES = 4 * (8192 + 4 * SCALE_BYTES_PER_WARP);

	// A stage's weights, for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 672 B
	// packed scales. The stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B core matrices
	// [n8][32 k8][8 rows][16 B]) sits in its own ring. In phase A, rows g / g + 8 of a warp's 16-row tile are gate / up.
	constexpr i32 WEIGHT_SLOTS = 3;                 // weight ring slots (35,456 B; freed as soon as the codes are in registers)
	constexpr i32 X_SLOTS = 3;                 // x ring slots (freed when the stage's last wgmma retired)
	constexpr i32 MAX_TILES = MAX_JOB_TOKENS / 8;          // max n-tiles of a job
	constexpr i32 PIECE_BYTES = STAGE_BYTES / 4; // one warpgroup's weights in a stage
	constexpr i32 WARPGROUPS = 4;                // consumer warpgroups = 64-row pieces per unit
	constexpr i32 ROW_TILES_PER_UNIT = 4 * WARPGROUPS;      // 16-row tiles per unit
	constexpr i32 X_SLOT_BYTES = MAX_TILES * 4096;     // an x slot: up to MAX_JOB_TOKENS rows x 256 K
	constexpr i32 BAR_WEIGHTS_FULL = 0, BAR_WEIGHTS_EMPTY = WEIGHT_SLOTS, BAR_X_FULL = 2 * WEIGHT_SLOTS,
				  BAR_X_EMPTY = BAR_X_FULL + X_SLOTS; // barrier indices (weights full / empty, x full / empty)
	static_assert(BAR_X_EMPTY + X_SLOTS <= 24, "expert wgmma barriers");
	constexpr i32 FIXUP_SLOTS = 160;         // fixup slots per phase (>= grid + 1, checked by the binding)
	constexpr i32 FIXUP_FLOATS = MAX_TILES * 512; // floats per (slot, warpgroup): [n-tile][128 threads][4]
	constexpr size_t FIXUP_TOTAL_FLOATS = (size_t)2 * FIXUP_SLOTS * WARPGROUPS * FIXUP_FLOATS + 2 * FIXUP_SLOTS * WARPGROUPS + MAX_JOBS * 16; // + gemm1_done
	__device__ __forceinline__ f32* FixupPartials(const Params& params, i32 phase)
	{
		return params.route_out + (size_t)MAX_ROWS * HIDDEN_DIM + (size_t)phase * FIXUP_SLOTS * WARPGROUPS * FIXUP_FLOATS;
	}
	__device__ __forceinline__ i32* FixupCounters(const Params& params, i32 phase)
	{
		return reinterpret_cast<i32*>(params.route_out + (size_t)MAX_ROWS * HIDDEN_DIM + (size_t)2 * FIXUP_SLOTS * WARPGROUPS * FIXUP_FLOATS)
			+ phase * FIXUP_SLOTS * WARPGROUPS;
	}
	// per-stage cost by n-tiles (1..8), phase A and phase B: cuts each phase into per-CTA stage ranges of equal cost
	// (relative units, <= 255; fitted to measured per-CTA phase times)
	constexpr u64 PackCosts(const i32 (&costs)[8])
	{
		u64 packed = 0;
		for (i32 i = 0; i < 8; ++i)
		{
			packed |= (u64)(costs[i] & 255) << (8 * i);
		}
		return packed;
	}
	constexpr i32 COST_A[8] = { 112, 135, 140, 158, 173, 185, 200, 207 };
	constexpr i32 COST_B[8] = { 100, 104, 115, 123, 132, 144, 156, 174 };
	constexpr u64 PACKED_COST_A = PackCosts(COST_A), PACKED_COST_B = PackCosts(COST_B);
	static_assert(COST_A[0] > 0 && COST_A[7] < 256 && COST_B[0] > 0 && COST_B[7] < 256, "expert wgmma cost tables: 1..255");
	__device__ __forceinline__ i32 StageCost(i32 phase, i32 tokens)
	{
		return (i32)(((phase ? PACKED_COST_B : PACKED_COST_A) >> (8 * (((tokens + 7) >> 3) - 1))) & 255ull);
	}
	// K-permuted layout. Inside every 64-K group of a stage, the weight copy gives lane (g, t) the same 16-K scale block t
	// in all four k16 steps of the group, so a lane builds its scale pair once per group instead of once per step (a scale
	// build per step would be about 2 of the loop's 16 instructions). In step js of group grp, A register
	// R = 2 q + h of lane (g, t) holds row g + 8 h at K = 64 grp + 16 t + 4 js + 2 q + e, where wgmma reads it as mma
	// column 8 q + 2 t + e. The B tiles (x in gathered_x, the SwiGLU output in inter) are permuted to match: stage column c lives in
	// core matrix KpermK8(c) at element KpermElement(c) of the per-stage layout [n8][k8 (32)][8 rows][8 bf16]. The
	// products and the descriptor stride per step are unchanged; only the order of K inside the FP32 accumulation changes.

	__device__ __forceinline__ i32 KpermK8(i32 column)
	{
		return 8 * (column >> 6) + 2 * ((column >> 2) & 3) + ((column >> 1) & 1);
	}

	__device__ __forceinline__ i32 KpermElement(i32 column)
	{
		return 2 * ((column >> 4) & 3) + (column & 1);
	}

	// The gather's 16-B chunk q of a stage (columns 8 q .. 8 q + 7, one chunk per lane) splits into four 4-B words that
	// all land in element pair t = (q >> 1) & 3 of the four core matrices 8 (q >> 3) + 4 (q & 1) + i, i = 0..3. The four
	// lanes sharing (q >> 3, q & 1) differ only in t (lane bits 1 and 2), so a 4 x 4 word transpose across them hands
	// lane t the whole 16-B row of core matrix 8 (q >> 3) + 4 (q & 1) + t: one 16-B store per lane instead of four 4-B
	// stores. Returns word t of lane i's input as word i. Every lane of the warp must call it (full-mask shuffles).
	__device__ __forceinline__ i32 KpermGatherK8(i32 chunk)
	{
		return 8 * (chunk >> 3) + 4 * (chunk & 1) + ((chunk >> 1) & 3);
	}

	__device__ __forceinline__ uint4 KpermGatherTranspose(const uint4& in, i32 chunk)
	{
		const i32 block = (chunk >> 1) & 3;
		const bool odd = (block & 1) != 0;
		const bool high = (block & 2) != 0;

		// round 1, with lane t ^ 1: keep own words t & 1 and 2 + (t & 1), receive the partner's same two words
		const u32 keep_lo = odd ? in.y : in.x;
		const u32 keep_hi = odd ? in.w : in.z;
		const u32 recv_lo = __shfl_xor_sync(0xffffffffu, odd ? in.x : in.y, 2);
		const u32 recv_hi = __shfl_xor_sync(0xffffffffu, odd ? in.z : in.w, 2);

		// round 2, with lane t ^ 2: keep word t of lanes t and t ^ 1, receive word t of lanes t ^ 2 and t ^ 3
		const u32 own = high ? keep_hi : keep_lo;
		const u32 pair = high ? recv_hi : recv_lo;
		const u32 far = __shfl_xor_sync(0xffffffffu, high ? keep_lo : keep_hi, 4);
		const u32 far_pair = __shfl_xor_sync(0xffffffffu, high ? recv_lo : recv_hi, 4);

		// word i comes from lane i = {own, pair, far, far_pair}[i ^ t]
		const u32 near_even = odd ? pair : own;
		const u32 near_odd = odd ? own : pair;
		const u32 far_even = odd ? far_pair : far;
		const u32 far_odd = odd ? far : far_pair;
		return uint4{ high ? far_even : near_even, high ? far_odd : near_odd, high ? near_even : far_even,
			high ? near_odd : far_odd };
	}

	// global-memory spin with a 32 ns backoff, UNBOUNDED: a protocol bug hangs here until the caller's timeout.
	template<class Ready>
	__device__ __forceinline__ void SpinUntilReady(Ready ready)
	{
		while (!ready())
		{
			__nanosleep(32);
		}
	}
	__device__ __forceinline__ i32 RangeSplitStage(i32 phase, i32 range0, i32 range1)
	{
		const i32 last_unit = ((range1 - 1) >> 4) << 4; // first stage of the unit holding the range's last stage
		return (phase == 0 && (range1 & 15) != 0 && last_unit > range0) ? last_unit : range0;
	}
	__device__ void BuildJobRanges(const Params& params, Smem& smem, i32 jobs); // below (needs the cost search)
	__device__ void WeightProducer(const Params& params, Smem& smem, u8* ring, okc::TraceRef<TRACE_LANES> trace)
	{
		WS_JOIN(); // routing tables and this CTA's stage ranges are ready
		if ((threadIdx.x & 31) != 0)
		{
			return;
		}
		{
			i32 w_slot = 0, stages = 0;
			u32 parity = 0;
#pragma unroll 1
			for (i32 phase = 0; phase < 2; ++phase)
			{
				const i32 range0 = smem.ranges[2 * phase], range1 = smem.ranges[2 * phase + 1], split_stage = RangeSplitStage(phase, range0, range1);
				const i32 units_log2 = (phase ? 4 : 5); // log2 of units per job
				const u8* base = phase ? params.w2 : params.w13;
#pragma unroll 1
				for (i32 i = 0, stage = split_stage; i < range1 - range0; ++i, ++stage, ++stages)
				{
					if (stage == range1)
					{
						stage = range0; // [split_stage, range1) done: then [range0, split_stage)
					}
					const i32 unit = stage >> 4, unit_stage = stage & 15;
					const i32 j = unit >> units_log2, job_unit = unit & ((1 << units_log2) - 1);
					if (stages >= WEIGHT_SLOTS)
					{
						ptx::MbarWait(smem.barriers + BAR_WEIGHTS_EMPTY + w_slot, parity ^ 1);
					}
					u64* barrier = smem.barriers + BAR_WEIGHTS_FULL + w_slot;
					const u8* src = base + ((size_t)(((smem.job_expert[j] << units_log2) + job_unit) * 16 + unit_stage)) * (size_t)STAGE_BYTES;
					ptx::MbarArriveExpectTx(barrier, STAGE_BYTES);
					ptx::BulkLoadHint(
						ptx::SharedAddress(ring + w_slot * STAGE_BYTES), src, STAGE_BYTES, ptx::SharedAddress(barrier), L2_EVICT_FIRST);
					if (++w_slot == WEIGHT_SLOTS)
					{
						w_slot = 0;
						parity ^= 1;
					}
				}
			}
		}
	}
	// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in gathered_x (phase A, written
	// by every CTA's gather pass at the start) or inter (phase B, written by the phase-A epilogues), padded rows x 512 B
	constexpr i32 MAX_PADDED_ROWS = MAX_ROWS + 8 * MAX_JOBS; // padded rows of all jobs, upper bound
	__device__ void XProducer(const Params& params, Smem& smem, u8* ring, okc::TraceRef<TRACE_LANES> trace)
	{
		// the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
		// stage ranges while the consumers gather phase A's x
		ptx::NamedBarrierSync<7, CONSUMER_THREADS + 32>();
		BuildJobRanges(params, smem, smem.fat_jobs + smem.small_jobs); // (the whole warp)
		WS_JOIN(); // routing tables and this CTA's stage ranges are ready
		if ((threadIdx.x & 31) != 0)
		{
			return;
		}
		{
			u8* x_ring = ring + WEIGHT_SLOTS * STAGE_BYTES;
			i32 x_slot = 0, stages = 0;
			u32 parity = 0;
#pragma unroll 1
			for (i32 phase = 0; phase < 2; ++phase)
			{
				const i32 range0 = smem.ranges[2 * phase], range1 = smem.ranges[2 * phase + 1], split_stage = RangeSplitStage(phase, range0, range1);
				const i32 units_log2 = (phase ? 4 : 5);
				const __nv_bfloat16* x_source = phase ? params.inter : params.gathered_x;
				i32 current_job = -1, padded_rows = 8;
				const __nv_bfloat16* job_base = x_source;
#pragma unroll 1
				for (i32 i = 0, stage = split_stage; i < range1 - range0; ++i, ++stage, ++stages)
				{
					if (stage == range1)
					{
						stage = range0; // [split_stage, range1) done: then [range0, split_stage)
					}
					const i32 unit = stage >> 4, unit_stage = stage & 15;
					const i32 j = unit >> units_log2;
					if (stages >= X_SLOTS)
					{
						ptx::MbarWait(smem.barriers + BAR_X_EMPTY + x_slot, parity ^ 1);
					}
					if (j != current_job)
					{
						current_job = j;
						padded_rows = ((smem.job_tokens[j] + 7) >> 3) << 3;
						job_base = x_source + (size_t)smem.job_first_row[j] * HIDDEN_DIM;
						if (!phase)
						{
							SpinUntilReady(
								[&]
								{
									return ptx::LoadAcquire(params.gathered_rows + j) >= padded_rows;
								}); // every row gathered
						}
					}
					// phase B stage unit_stage reads inter columns 256 unit_stage .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
					if (phase)
					{
						SpinUntilReady(
							[&]
							{
								return ptx::LoadAcquire(params.gemm1_done + j * 16 + unit_stage) >= 8;
							});
					}
					u64* barrier = smem.barriers + BAR_X_FULL + x_slot;
					const u32 bytes = (u32)padded_rows * 512u;
					ptx::MbarArriveExpectTx(barrier, bytes);
					ptx::BulkLoad(
						ptx::SharedAddress(x_ring + x_slot * X_SLOT_BYTES), job_base + (size_t)unit_stage * padded_rows * 256, bytes, ptx::SharedAddress(barrier));
					if (++x_slot == X_SLOTS)
					{
						x_slot = 0;
						parity ^= 1;
					}
				}
			}
		}
	}
	// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
	// copied into gathered_x's per-stage wgmma layout, then counted into gathered_rows (padding rows are counted, not written)
	__device__ void GatherX(const Params& params, Smem& smem)
	{
		const i32 tid = threadIdx.x, jobs = smem.fat_jobs + smem.small_jobs;
		const i32 padded_rows = smem.job_first_row[jobs]; // padded_rows * grid < 2^24: exact float muldiv, no divide routine
		const f32 inv_grid = __fdividef(1.f, (f32)gridDim.x);
		const i32 first_row = MulDivGrid(padded_rows, blockIdx.x, gridDim.x, inv_grid), end_row = MulDivGrid(padded_rows, blockIdx.x + 1, gridDim.x, inv_grid);
		i32 j = 0;
		// all of a batch's row loads first, then the stores: one x row at a time is one dependent HBM round trip per row
		// (the next row's load cannot move above the previous row's store: they may alias)
		static_assert(CONSUMER_THREADS * 8 == HIDDEN_DIM, "one 16 B chunk per thread per row");
		constexpr i32 GATHER_BATCH = 8; // x rows gathered per batch (loads first, then stores)
		for (i32 batch = first_row; batch < end_row; batch += GATHER_BATCH)
		{
			uint4 words[GATHER_BATCH];
			uint4* dests[GATHER_BATCH];
#pragma unroll
			for (i32 k = 0; k < GATHER_BATCH; ++k)
			{
				const i32 row = batch + k;
				dests[k] = nullptr;
				if (row < end_row)
				{
					while (smem.job_first_row[j + 1] <= row)
					{
						++j;
					}
					const i32 job_row = row - smem.job_first_row[j], tokens = smem.job_tokens[j];
					if (job_row < tokens)
					{
						const i32 tiles = (tokens + 7) >> 3;
						// row r of the stage's core matrices (the k8 index is added at the store, see KpermGatherK8)
						dests[k] = reinterpret_cast<uint4*>(params.gathered_x + (size_t)smem.job_first_row[j] * HIDDEN_DIM) + ((tid >> 5) * tiles + (job_row >> 3)) * 32 * 8
							+ (job_row & 7);
						words[k] = __ldg(reinterpret_cast<const uint4*>(params.x + (size_t)(smem.row_to_route[smem.job_first_entry[j] + job_row] >> 3) * HIDDEN_DIM) + tid);
					}
				}
			}
#pragma unroll
			for (i32 k = 0; k < GATHER_BATCH; ++k)
			{
				if (dests[k])
				{ // uniform over the CTA (rows are per CTA, chunks per thread): full warps reach the shuffles
					const i32 chunk = tid & 31;
					dests[k][KpermGatherK8(chunk) * 8] = KpermGatherTranspose(words[k], chunk);
				}
			}
		}
		CTA_SYNC();
		if (tid == 0)
		{ // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
			i32 job = 0;
			for (i32 row = first_row; row < end_row;)
			{
				while (smem.job_first_row[job + 1] <= row)
				{
					++job;
				}
				const i32 run_end = min(end_row, smem.job_first_row[job + 1]);
				ptx::RedAddRelease(params.gathered_rows + job, run_end - row);
				row = run_end;
			}
		}
	}
	// Work left from the previous segment, done after the next segment's first wgmma group (so the stores and atomics it
	// waits for have long completed): kind 1 = release gemm1_done for the job (phase A), kind 2 = add the stage count of a
	// split unit's share and, if that completes the unit, read the summed partials back and run its epilogue, kind 3 = the
	// designated finisher's wait and epilogue (phase B).
	struct PendingSegmentWork
	{
		i32 kind, unit, slot, num_stages;
	};
	template<bool PHASE_B>
	__device__ __forceinline__ void EpilogueTile(const Params& params, const Smem& smem, i32 j, i32 row_tile, i32 tile, const f32* partial)
	{
		const i32 lane = threadIdx.x & 31, lane_row = lane >> 2, block = lane & 3;
		const i32 tokens = smem.job_tokens[j], first_entry = smem.job_first_entry[j], expert = smem.job_expert[j];
		if (!PHASE_B)
		{
			// SwiGLU straight into inter, in phase B's per-stage, K-permuted wgmma B layout
			const i32 column = row_tile * 8 + lane_row, tiles = (tokens + 7) >> 3;
			const i32 col_k8 = KpermK8(column & 255), col_element = KpermElement(column & 255);
			const f32 scale = params.scale_w13[expert] * TWO62;
			__nv_bfloat16* inter_base = params.inter + (size_t)smem.job_first_row[j] * HIDDEN_DIM + col_element;
#pragma unroll
			for (i32 h = 0; h < 2; ++h)
			{
				const i32 token = tile * 8 + 2 * block + h;
				if (token < tokens)
				{
					const f32 gate = partial[h] * scale, up = partial[2 + h] * scale;
					const f32 swiglu = SwiGlu(gate, up);
					ptx::StoreHint(
						reinterpret_cast<u16*>(inter_base) + (size_t)((((column >> 8) * tiles + (token >> 3)) * 32 + col_k8) * 64 + (token & 7) * 8),
						__bfloat16_as_ushort(__float2bfloat16(swiglu)), L2_EVICT_LAST);
				}
			}
		}
		else
		{
			// y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)
			const i32 column = row_tile * 16 + lane_row, first_token = tile * 8 + 2 * block;
			const f32 scale = params.scale_w2[expert] * TWO62;
			const f32 norm_low = (1.f + __bfloat162float(__ldg(params.norm_weight + column))) * scale,
					  norm_high = (1.f + __bfloat162float(__ldg(params.norm_weight + column + 8))) * scale;
#pragma unroll
			for (i32 h = 0; h < 2; ++h)
			{
				const i32 token = first_token + h;
				if (token < tokens)
				{
					// rounded to BF16 (SGLang's y is BF16 too): word 8 row_tile + g holds columns 16 row_tile + g, + 8
					const __nv_bfloat162 pair = __floats2bfloat162_rn(partial[h] * norm_low, partial[2 + h] * norm_high);
					ptx::StoreHint(
						params.route_out + (size_t)(first_entry + token) * Y_ROW_WORDS + row_tile * 8 + lane_row, *reinterpret_cast<const f32*>(&pair), L2_EVICT_LAST);
				}
			}
		}
	}
	template<bool PHASE_B>
	__device__ __forceinline__ void FlushPending(const Params& params, Smem& smem, PendingSegmentWork& pending)
	{
		if (pending.kind == 0)
		{
			return;
		}
		const i32 tid = threadIdx.x, warp = WARP_IDX(tid), group = warp >> 2, group_warp = warp & 3, group_thread = tid & 127;
		constexpr i32 UNITS_LOG2 = (PHASE_B ? 4 : 5);
		const i32 j = pending.unit >> UNITS_LOG2, job_unit = pending.unit & ((1 << UNITS_LOG2) - 1);
		ptx::NamedBarrierSync<128>(3 + group);
		if (pending.kind == 1)
		{
			// release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
			// acquire. Unit job_unit wrote inter columns job_unit*128 .. +127: half of phase B stage job_unit / 2
			if (group_thread == 0)
			{
				ptx::RedAddRelease(params.gemm1_done + j * 16 + (job_unit >> 1), 1);
			}
			pending.kind = 0;
			return;
		}
		i32* fix_counter = FixupCounters(params, PHASE_B) + pending.slot * WARPGROUPS + group;
		if constexpr (PHASE_B) // designated finisher (phase B only)
		{
			// designated finisher (kind 3): the share holding stage 0, at its CTA's end, processed last in time by
			// construction. The others just count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts
			if (pending.kind == 2)
			{
				if (group_thread == 0)
				{
					ptx::RedAddRelease(fix_counter, pending.num_stages);
				}
				pending.kind = 0;
				return;
			}
			if (group_thread == 0)
			{
				SpinUntilReady(
					[&]
					{
						return ptx::LoadAcquire(fix_counter) >= 16 - pending.num_stages;
					});
			}
			ptx::NamedBarrierSync<128>(3 + group);
			pending.kind = 0;
		}
		else
		{
			if (group_thread == 0)
			{
				smem.warpgroup_last[group] = ptx::AtomicAddAcqRel(fix_counter, pending.num_stages) + pending.num_stages == 16;
			}
			ptx::NamedBarrierSync<128>(3 + group);
			const bool last = smem.warpgroup_last[group];
			pending.kind = 0;
			if (!last)
			{
				return;
			}
		}
		ptx::FenceAcqRelGpu();
		f32* fix_base = FixupPartials(params, PHASE_B) + (size_t)(pending.slot * WARPGROUPS + group) * FIXUP_FLOATS + group_thread * 4;
		const i32 tiles = (smem.job_tokens[j] + 7) >> 3, row_tile = job_unit * ROW_TILES_PER_UNIT + group * 4 + group_warp;
		// two n-tiles' loads in flight before their zeroing stores and epilogues: one at a time, each load waits behind the
		// previous tile's stores (they may alias), a serialized L2 round trip per tile under full HBM load
		for (i32 first_tile = 0; first_tile < tiles; first_tile += 2)
		{
			float4 partials[2];
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				if (first_tile + k < tiles)
				{
					partials[k] = __ldcg(reinterpret_cast<const float4*>(fix_base + (first_tile + k) * 512));
				}
			}
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				if (first_tile + k < tiles)
				{
					*reinterpret_cast<float4*>(fix_base + (first_tile + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
					const f32 partial[4] = { partials[k].x, partials[k].y, partials[k].z, partials[k].w };
					EpilogueTile<PHASE_B>(params, smem, j, row_tile, first_tile + k, partial);
				}
			}
		}
		if (group_thread == 0)
		{
			*fix_counter = 0;
		}
		if (!PHASE_B)
		{
			ptx::NamedBarrierSync<128>(3 + group);
			if (group_thread == 0)
			{
				ptx::RedAddRelease(params.gemm1_done + j * 16 + (job_unit >> 1), 1);
			}
		}
	}
	// one segment (stages [begin, end) of a unit) on TILES n-tiles: accumulate, then finish (whole unit) or hand off (split)
	template<bool PHASE_B, i32 TILES>
	__device__ __forceinline__ void RunSegment(const Params& params, Smem& smem, u8* ring, i32 unit, i32 begin, i32 end, i32 slot, i32& seq,
		PendingSegmentWork& pending, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 tid = threadIdx.x, lane = tid & 31;
		const i32 warp = WARP_IDX(tid);
		const i32 group = warp >> 2, group_warp = warp & 3, group_thread = tid & 127;
		constexpr i32 UNITS_LOG2 = (PHASE_B ? 4 : 5);
		const u32 k16c = 16u + params.zero; // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
		const u32 x_ring_addr = ptx::SharedAddress(ring + WEIGHT_SLOTS * STAGE_BYTES);
		// (C75xx below: ptxas's warnings that it serialized every wgmma of the kernel. C7510: a call. C7512: a pipeline that does
		// not fit the register budget. C7513: an accumulator written by anything but a wgmma.)
		f32 acc[MAX_TILES][4]; // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
		// k16 steps per commit group: the whole function shares one register budget (CONSUMER_REGS = 112) and ptxas
		// serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
		constexpr i32 COMMIT_STEPS = 2; // k16 steps per wgmma commit group
		constexpr i32 FRAGMENT_BUFS = 2; // A-fragment buffers: FRAGMENT_BUFS - 1 wgmma groups stay in flight (wait_group depth FRAGMENT_BUFS - 1)
		u32 fragments[FRAGMENT_BUFS][COMMIT_STEPS][4];
		i32 prev_x_slot = -1; // x slot the last committed group may still read
		// slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
		// carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
		const u64 x_desc0 = ptx::SmemDescriptorShiftMask<ptx::Swizzle::None>(x_ring_addr, 128, 4096);
		const u8* piece_base = ring + group * PIECE_BYTES;
		auto stage = [&](auto first)
		{
			constexpr bool FIRST = decltype(first)::value;
			const i32 w_slot = seq % WEIGHT_SLOTS, x_slot = seq % X_SLOTS;
			ptx::MbarWait(smem.barriers + BAR_WEIGHTS_FULL + w_slot, (u32)(seq / WEIGHT_SLOTS) & 1u);
			const u8* piece = piece_base + w_slot * STAGE_BYTES;
			ptx::MbarWait(smem.barriers + BAR_X_FULL + x_slot, (u32)(seq / X_SLOTS) & 1u);
			const u64 x_desc = x_desc0 + (u64)(u32)(x_slot * (X_SLOT_BYTES >> 4));
			// codes and scales one 4-step group at a time (fewer live registers)
			uint4 next_codes = *reinterpret_cast<const uint4*>(piece + (group_warp * 32 + lane) * 16);
			const u8* scales = piece + 8192 + group_warp * SCALE_BYTES_PER_WARP;
			const u32 scale_low = *reinterpret_cast<const u32*>(scales + lane * 4), scale_high = *reinterpret_cast<const u8*>(scales + 128 + lane);
			const u32 scale_base = *reinterpret_cast<const u32*>(scales + 160);
#pragma unroll
			for (i32 load_group = 0; load_group < 4; ++load_group)
			{
				const uint4 codes = next_codes;
				if (load_group < 3)
				{
					next_codes = *reinterpret_cast<const uint4*>(piece + (((load_group + 1) * 4 + group_warp) * 32 + lane) * 16);
				}
				else if (lane == 0)
				{
					ptx::MbarArrive(smem.barriers + BAR_WEIGHTS_EMPTY + w_slot); // every code and scale of this stage is in registers: weights slot free
				}
				// K-permuted copy: lane (g, t) multiplies by scale block t in all 4 steps of the group, so its scale pair is
				// built once per group: one IMAD turns both rows' 5-bit offsets (rows g, g + 8) into one bf16x2, and the
				// multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1).
				// Groups 0..2: fields in the low word's halves; group 3: the high byte + the word's two spare bits
				const u32 scale_fields = load_group < 3 ? (scale_low >> (5 * load_group)) & 0x001F001Fu
										: (scale_high & 31u) | (((scale_high >> 5) | ((scale_low >> 12) & 8u) | ((scale_low >> 27) & 16u)) << 16);
				const u32 scale_pair = scale_fields * k16c + scale_base;
#pragma unroll
				for (i32 commit = 0; commit < 4 / COMMIT_STEPS; ++commit)
				{
					const i32 commit_id = load_group * (4 / COMMIT_STEPS) + commit; // commit group index in the stage
#pragma unroll
					for (i32 step = 0; step < COMMIT_STEPS; ++step)
					{
						const i32 load_step = commit * COMMIT_STEPS + step; // k16 step within the 4-step load group
						const u32 code_word = load_step == 0 ? codes.x : load_step == 1 ? codes.y : load_step == 2 ? codes.z : codes.w;
						u32 r0, r1, r2, r3;
						ptx::DecodeE2m1(code_word, r0, r1, r2, r3);
						fragments[commit_id % FRAGMENT_BUFS][step][0] = ptx::MulBf16x2Low(r0, scale_pair);
						fragments[commit_id % FRAGMENT_BUFS][step][1] = ptx::MulBf16x2High(r1, scale_pair);
						fragments[commit_id % FRAGMENT_BUFS][step][2] = ptx::MulBf16x2Low(r2, scale_pair);
						fragments[commit_id % FRAGMENT_BUFS][step][3] = ptx::MulBf16x2High(r3, scale_pair);
					}
					ptx::WgmmaFence();
#pragma unroll
					for (i32 step = 0; step < COMMIT_STEPS; ++step)
					{
						if (FIRST && commit_id == 0 && step == 0)
							ptx::WgmmaBf16RsOverwrite<8 * TILES>(&acc[0][0], fragments[0][0], x_desc);
						else
							ptx::WgmmaBf16Rs<8 * TILES>(&acc[0][0], fragments[commit_id % FRAGMENT_BUFS][step], x_desc + (u64)((load_group * 4 + commit * COMMIT_STEPS + step) * 16));
					}
					ptx::WgmmaCommit();
					ptx::WgmmaWait<FRAGMENT_BUFS - 1>();
					if (commit_id == FRAGMENT_BUFS - 2)
					{ // the previous stage's last group has retired: its x slot is free
						if (prev_x_slot >= 0)
						{
							if (lane == 0)
								ptx::MbarArrive(smem.barriers + BAR_X_EMPTY + prev_x_slot);
							prev_x_slot = -1;
						}
					}
					// the previous segment's deferred work, behind commit group 3 of the first stage: this warpgroup's own
					// red.adds and epilogue stores drain a little longer before the count and release atomics
					if (FIRST && commit_id == 3 && pending.kind)
					{
						FlushPending<PHASE_B>(params, smem, pending);
					}
				}
			}
			prev_x_slot = x_slot;
			++seq;
		};
		stage(std::true_type{});
#pragma unroll 1
		for (i32 stage_index = begin + 1; stage_index < end; ++stage_index)
		{
			stage(std::false_type{});
		}
		ptx::WgmmaWait<0>();
		if (lane == 0)
		{
			ptx::MbarArrive(smem.barriers + BAR_X_EMPTY + prev_x_slot);
		}
		if (slot >= 0)
		{ // a share of a unit split between CTAs: add it now, count it later (deferred)
			f32* fix_base = FixupPartials(params, PHASE_B) + (size_t)(slot * WARPGROUPS + group) * FIXUP_FLOATS + group_thread * 4;
#pragma unroll
			for (i32 tile = 0; tile < TILES; ++tile)
			{
				ptx::RedAdd(fix_base + tile * 512, make_float4(acc[tile][0], acc[tile][1], acc[tile][2], acc[tile][3]));
			}
			// kind 3: this share finishes the unit (designated finisher, phase B only: the share holding stage 0, the
			// previous CTA's last piece); phase A counts with an atomic and the last share finishes
			pending = PendingSegmentWork{ (PHASE_B && begin == 0) ? 3 : 2, unit, slot, end - begin };
			return;
		}
		const i32 j = unit >> UNITS_LOG2, row_tile = (unit & ((1 << UNITS_LOG2) - 1)) * ROW_TILES_PER_UNIT + group * 4 + group_warp;
#pragma unroll
		for (i32 tile = 0; tile < TILES; ++tile)
		{
			EpilogueTile<PHASE_B>(params, smem, j, row_tile, tile, acc[tile]);
		}
		if (!PHASE_B)
		{
			pending = PendingSegmentWork{ 1, unit, -1, 0 }; // the gemm1_done release waits until the stores are done: deferred
		}
	}
	template<bool PHASE_B>
	__device__ __forceinline__ void RunPhase(
		const Params& params, Smem& smem, u8* ring, i32 range0, i32 range1, i32& seq, okc::TraceRef<TRACE_LANES> trace)
	{
		// (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
		constexpr i32 UNITS_LOG2 = (PHASE_B ? 4 : 5);
		PendingSegmentWork pending{ 0, 0, 0, 0 };
#pragma unroll 1
		for (i32 stage = RangeSplitStage(PHASE_B, range0, range1), stage_end = range1;;)
		{
			if (stage >= stage_end)
			{ // [split_stage, range1) done: then [range0, split_stage); the bounds come back from smem (no extra live state)
				const i32 phase_begin = smem.ranges[2 * PHASE_B], phase_end = smem.ranges[2 * PHASE_B + 1], split_stage = RangeSplitStage(PHASE_B, phase_begin, phase_end);
				if (stage_end == phase_end && split_stage > phase_begin)
				{
					stage = phase_begin;
					stage_end = split_stage;
				}
				else
				{
					break;
				}
			}
			const i32 unit = stage >> 4, begin = stage & 15, end = min(16, begin + (stage_end - stage));
			// a unit split between CTAs: its fixup slot is the CTA holding its first stage
			const i32 slot = (end - begin == 16) ? -1 : (begin == 0 ? (i32)blockIdx.x : CtaOfStage(smem, PHASE_B, unit << 4, gridDim.x));
			const i32 tiles = (smem.job_tokens[unit >> UNITS_LOG2] + 7) >> 3;
			switch (tiles)
			{
			case 1:
				RunSegment<PHASE_B, 1>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 2:
				RunSegment<PHASE_B, 2>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 3:
				RunSegment<PHASE_B, 3>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 4:
				RunSegment<PHASE_B, 4>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 5:
				RunSegment<PHASE_B, 5>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 6:
				RunSegment<PHASE_B, 6>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 7:
				RunSegment<PHASE_B, 7>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			default:
				RunSegment<PHASE_B, 8>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			}
			stage += end - begin;
		}
		FlushPending<PHASE_B>(params, smem, pending);
	}
	// the stage of a phase whose cost interval holds position cost
	__device__ __forceinline__ i32 StageAtCost(const Smem& smem, i32 jobs, i32 phase, u32 cost)
	{
		const i32* cost_prefix = phase ? smem.cost_prefix_b : smem.cost_prefix_a;
		i32 lo = 0, hi = jobs; // job: last j with prefix(j) <= cost
		while (hi - lo > 1)
		{
			const i32 mid = (lo + hi) >> 1;
			if ((u32)cost_prefix[mid] <= cost)
			{
				lo = mid;
			}
			else
			{
				hi = mid;
			}
		}
		const u32 stage_cost = (u32)StageCost(phase, smem.job_tokens[lo]);
		return (lo << (9 - phase)) + (i32)((cost - (u32)cost_prefix[lo]) / stage_cost);
	}
	// this CTA's cost-weighted stage ranges (stream-K over 256-row units x 16 stages; the producers stream the same), by
	// one warp (the x producer): the cost prefixes by a warp scan over the jobs, then lanes 0..3 search the four range
	// bounds (phase A start / end, phase B start / end) at once. One thread doing all of it is slower than the consumers'
	// gather beside it and holds up the producers' join.
	__device__ __noinline__ void BuildJobRanges(const Params& params, Smem& smem, i32 jobs)
	{
		const i32 lane = threadIdx.x & 31;
		u32 carry = 0, carry_b = 0;
		for (i32 job_block = 0; job_block < jobs; job_block += 32)
		{
			const i32 j = job_block + lane;
			const u32 cost_a = j < jobs ? (u32)StageCost(0, smem.job_tokens[j]) << 9 : 0u;
			const u32 cost_b = j < jobs ? (u32)StageCost(1, smem.job_tokens[j]) << 8 : 0u;
			u32 incl_a = cost_a, incl_b = cost_b;
#pragma unroll
			for (i32 distance = 1; distance < 32; distance <<= 1)
			{
				const u32 peer_a = __shfl_up_sync(0xffffffffu, incl_a, distance), peer_b = __shfl_up_sync(0xffffffffu, incl_b, distance);
				if (lane >= distance)
				{
					incl_a += peer_a;
					incl_b += peer_b;
				}
			}
			if (j < jobs)
			{
				smem.cost_prefix_a[j] = (i32)(carry + incl_a - cost_a);
				smem.cost_prefix_b[j] = (i32)(carry_b + incl_b - cost_b);
			}
			carry += __shfl_sync(0xffffffffu, incl_a, 31);
			carry_b += __shfl_sync(0xffffffffu, incl_b, 31);
		}
		if (lane == 0)
		{
			smem.cost_prefix_a[jobs] = (i32)carry;
			smem.cost_prefix_b[jobs] = (i32)carry_b;
			smem.total_cost_a = carry;
			smem.total_cost_b = carry_b;
		}
		__syncwarp();
		if (lane < 4)
		{ // smem.ranges[lane]: lane = 2 phase + (0 start | 1 end). All 32-bit (total * cta < 2^32): no 64-bit divide subroutine
			const i32 phase = lane >> 1, cta = (i32)blockIdx.x + (lane & 1), grid = (i32)gridDim.x;
			const u32 total = phase ? carry_b : carry;
			// (jobs == 0, no local route: job_tokens[0] is stale, its cost may be 0, and a stage range out of a divide by it hangs the kernel)
			smem.ranges[lane] = (cta == grid || jobs == 0) ? (jobs << (9 - phase)) : StageAtCost(smem, jobs, phase, total * (u32)cta / (u32)grid);
		}
		__syncwarp();
	}
	// padded-row base of every job in gathered_x / inter (one warp: lanes = jobs)
	__device__ __forceinline__ void BuildJobRows(Smem& smem)
	{
		const i32 tid = threadIdx.x;
		const i32 jobs = smem.fat_jobs + smem.small_jobs;
		i32 carry = 0;
		for (i32 job_block = 0; job_block < jobs; job_block += 32)
		{
			const i32 j = job_block + tid;
			const i32 padded_rows = j < jobs ? (((smem.job_tokens[j] + 7) >> 3) << 3) : 0;
			const i32 rows_end = ptx::LanePrefixSum(padded_rows, tid);
			if (j < jobs)
			{
				smem.job_first_row[j] = carry + rows_end - padded_rows;
			}
			carry += __shfl_sync(0xffffffffu, rows_end, 31);
		}
		if (tid == 0)
		{
			smem.job_first_row[jobs] = carry;
		}
	}
	// the CTA whose range holds a stage (the fixup slot of a split unit is the CTA holding its first stage)
	__device__ __forceinline__ i32 CtaOfStage(const Smem& smem, i32 phase, i32 stage, i32 grid)
	{
		const u32 total = phase ? smem.total_cost_b : smem.total_cost_a;
		const i32 j = stage >> (9 - phase);
		const u32 end_cost = (u32)(phase ? smem.cost_prefix_b : smem.cost_prefix_a)[j] + (u32)((stage & ((1 << (9 - phase)) - 1)) + 1) * (u32)StageCost(phase, smem.job_tokens[j]);
		// largest cta with floor(total * cta / grid) < end_cost
		i32 cta = (i32)(((end_cost - 1) * (u64)grid) / total);
		if (cta > grid - 1)
		{
			cta = grid - 1;
		}
		while (cta + 1 < grid && total * (u32)(cta + 1) / (u32)grid < end_cost)
		{
			++cta;
		}
		while (cta > 0 && total * (u32)cta / (u32)grid >= end_cost)
		{
			--cta;
		}
		return cta;
	}

	// Consumers on 112 registers: no register-starved schedule. An SMSP's budget is its warp
	// slots x the launch's per-warp registers, and an empty slot keeps its share (setmaxnreg.inc then hangs, an SMSP has no warp
	// to give it back): 5 slots x 96 = 480, so 20 warps: 4 consumers + 1 helper per SMSP, two of the helpers idle.
	constexpr i32 CONSUMER_REGS = 112;
	constexpr i32 LAUNCH_THREADS = THREADS + 64;
	__global__ void __launch_bounds__(LAUNCH_THREADS, 1) ExpertWgmmaStreamKernel(Params params)
	{
		Smem& smem = *reinterpret_cast<Smem*>(smem_raw);
		__nv_bfloat16* dynamic_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
		const i32 tid = threadIdx.x;
		// griddepcontrol.wait returns at once without the launch attribute.
		ptx::PdlWait();
		if (tid >= CONSUMER_THREADS)
		{
			ptx::SetMaxNRegDec<480 - 4 * CONSUMER_REGS>(); // (the two paths never merge)
			if (tid >= THREADS)
			{
				return;
			}
			if (tid < CONSUMER_THREADS + 32)
			{
				WeightProducer(params, smem, reinterpret_cast<u8*>(dynamic_smem), OKC_TRACE_REF());
			}
			else
			{
				XProducer(params, smem, reinterpret_cast<u8*>(dynamic_smem), OKC_TRACE_REF());
			}
			return;
		}
		ptx::SetMaxNRegInc<CONSUMER_REGS>();
		// pull every token row of x into L2 now (one 128 B line per thread-iteration); the gather reads them next
		for (i32 line = blockIdx.x * CONSUMER_THREADS + tid; line < params.tokens * (HIDDEN_DIM * 2 / 128); line += gridDim.x * CONSUMER_THREADS)
		{
			ptx::PrefetchL2(reinterpret_cast<const char*>(params.x) + (size_t)line * 128);
		}
		if (tid == 0)
		{
			// the final's route weights: otherwise its first touch of them is a DRAM miss at the very end
			for (i32 token = blockIdx.x; token < params.tokens; token += gridDim.x)
			{
				ptx::PrefetchL2(params.topk_w + token * 8);
			}
			// full slots (bulk-copy bytes on one arrival), empty slots (one arrival per consumer warp), for both rings
			for (i32 k = 0; k < BAR_X_EMPTY + X_SLOTS; ++k)
			{
				ptx::MbarInit(ptx::SharedAddress(smem.barriers + k), k < BAR_WEIGHTS_EMPTY ? 1 : k < BAR_X_FULL ? CONSUMERS : k < BAR_X_EMPTY ? 1 : CONSUMERS);
			}
			ptx::FenceMbarrierInit();
			// the generation can only change at this launch's grid barrier, which every CTA reaches after this point
			const i32 generation = *reinterpret_cast<volatile const i32*>(params.counters + 3); // launch generation (bumped at the barrier)
			smem.generation = generation;
		}
		BuildRoutes(params, smem);
		__threadfence_block();
		ptx::NamedBarrierArrive<7, CONSUMER_THREADS + 32>(); // the x producer computes the stage ranges
		// the previous launch's barrier counter is the next launch's
		if (blockIdx.x == 0 && tid == 0)
		{
			params.counters[4 + ((smem.generation + 1) & 1)] = 0;
		}
		if (tid < 32)
		{
			BuildJobRows(smem);
		}
		CTA_SYNC();
		// phase A's x into gathered_x (this CTA's share of the rows), before the producers start: its x reads do not queue behind
		// every CTA's first weight stages
		GatherX(params, smem);
		WS_JOIN();
		{
			u8* ring = reinterpret_cast<u8*>(dynamic_smem);
			i32 seq = 0;
			RunPhase<false>(params, smem, ring, smem.ranges[0], smem.ranges[1], seq, OKC_TRACE_REF());
			RunPhase<true>(params, smem, ring, smem.ranges[2], smem.ranges[3], seq, OKC_TRACE_REF());
		}
		ptx::PdlLaunchDependents();
		// grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
		// the last arriver bumps the generation, which no CTA of this launch reads again
		CTA_SYNC();
		if (tid == 0)
		{
			i32* barrier_ctr = params.counters + 4 + (smem.generation & 1);
			__threadfence();
			const i32 old = atomicAdd(barrier_ctr, 1);
			if (old == (i32)gridDim.x - 1)
			{
				atomicAdd(params.counters + 3, 1);
			}
			while (ptx::LoadAcquire(barrier_ctr) < (i32)gridDim.x)
			{
				__nanosleep(64);
			}
		}
		CTA_SYNC();
		// final: out[t] = sum_s w_s * rsqrt(squares_s / HIDDEN_DIM + eps) * route_out[route_to_row[s]]
		// item = one token's whole row (thread = 4 route_out words, columns c .. c + 3 and c + 8 .. c + 11, c = 16 (tid >> 1)
		// + 4 (tid & 1)).
		// The token's first two local routes stay in registers from
		// the sum-of-squares pass to the weighted sum (one L2 round trip); further routes (rare) are re-read. Each
		// route's y^2 sums over the row through warp shuffles, then the 16 warps' partials through smem (the ring is
		// free now). One-shot code from a cold instruction cache: kept compact (predicated, rolled rare paths).
		{
			static_assert(HIDDEN_DIM % (CONSUMER_THREADS * 8) == 0, "whole float4 pairs per thread");
			f32* partials = reinterpret_cast<f32*>(dynamic_smem);
			const i32 lane = tid & 31, warp = WARP_IDX(tid);
			const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
			auto row = [&](i32 row_id)
			{
				return reinterpret_cast<const uint4*>(params.route_out + (size_t)row_id * Y_ROW_WORDS) + tid;
			};
			auto low = [](u32 word)
			{
				return __bfloat162float(__ushort_as_bfloat16((u16)word));
			};
			auto high = [](u32 word)
			{
				return __bfloat162float(__ushort_as_bfloat16((u16)(word >> 16)));
			};
			auto sum_squares = [&](uint4 a)
			{
				const u32 words[4] = { a.x, a.y, a.z, a.w };
				f32 sum = 0.f;
#pragma unroll
				for (i32 i = 0; i < 4; ++i)
				{
					const f32 l = low(words[i]), h = high(words[i]);
					sum += l * l + h * h;
				}
				return sum;
			};
			for (i32 token = blockIdx.x; token < params.tokens; token += gridDim.x)
			{
				const i16* route_rows = smem.route_to_row + token * 8;
				u32 local_slots = 0; // local route slots (uniform over the CTA)
#pragma unroll
				for (i32 slot = 0; slot < 8; ++slot)
				{
					local_slots |= (route_rows[slot] >= 0 ? 1u : 0u) << slot;
				}
				const i32 slot0 = __ffs(local_slots) - 1, slot1 = __ffs(local_slots & (local_slots - 1)) - 1;
				const bool has0 = slot0 >= 0, has1 = slot1 >= 0;
				const uint4* row0 = row(has0 ? route_rows[slot0] : 0);
				const uint4* row1 = row(has1 ? route_rows[slot1] : 0);
				const uint4 a0 = has0 ? __ldcg(row0) : zero_vec, a1 = has1 ? __ldcg(row1) : zero_vec;
				const f32 weight0 = has0 ? params.topk_w[token * 8 + (has0 ? slot0 : 0)] : 0.f, weight1 = has1 ? params.topk_w[token * 8 + (has1 ? slot1 : 0)] : 0.f;
				const f32 squares0 = ptx::WarpSum(sum_squares(a0)), squares1 = ptx::WarpSum(sum_squares(a1));
				if (lane == 0)
				{
					partials[warp * 8] = squares0;
					partials[warp * 8 + 1] = squares1;
				}
				const u32 extra_slots = local_slots & (local_slots - 1) & ((local_slots & (local_slots - 1)) - 1); // routes beyond the first two
#pragma unroll 1
				for (u32 left = extra_slots, route = 2; left; left &= left - 1, ++route)
				{
					const f32 squares = ptx::WarpSum(sum_squares(__ldcg(row(route_rows[__ffs(left) - 1]))));
					if (lane == 0)
					{
						partials[warp * 8 + route] = squares;
					}
				}
				CTA_SYNC();
				if (tid < 8)
				{
					f32 total = 0.f;
					for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
					{
						total += partials[src_warp * 8 + tid];
					}
					partials[CONSUMERS * 8 + tid] = total;
				}
				CTA_SYNC();
				f32 acc[8];
#pragma unroll
				for (i32 i = 0; i < 8; ++i)
				{
					acc[i] = 0.f;
				}
				auto add_route = [&](f32 weight, f32 squares, uint4 a)
				{
					const f32 coef = weight * rsqrtf(squares * (1.f / HIDDEN_DIM) + 1e-8f);
					acc[0] += coef * low(a.x);
					acc[1] += coef * low(a.y);
					acc[2] += coef * low(a.z);
					acc[3] += coef * low(a.w);
					acc[4] += coef * high(a.x);
					acc[5] += coef * high(a.y);
					acc[6] += coef * high(a.z);
					acc[7] += coef * high(a.w);
				};
				if (has0)
				{
					add_route(weight0, partials[CONSUMERS * 8], a0);
				}
				if (has1)
				{
					add_route(weight1, partials[CONSUMERS * 8 + 1], a1);
				}
#pragma unroll 1
				for (u32 left = extra_slots, route = 2; left; left &= left - 1, ++route)
				{
					const i32 slot = __ffs(left) - 1;
					add_route(params.topk_w[token * 8 + slot], partials[CONSUMERS * 8 + route], __ldcg(row(route_rows[slot])));
				}
				const i32 column = 16 * (tid >> 1) + 4 * (tid & 1);
#pragma unroll
				for (i32 h = 0; h < 2; ++h)
				{
					const __nv_bfloat162 pair0 = __floats2bfloat162_rn(acc[4 * h], acc[4 * h + 1]);
					const __nv_bfloat162 pair1 = __floats2bfloat162_rn(acc[4 * h + 2], acc[4 * h + 3]);
					uint2 packed;
					packed.x = *reinterpret_cast<const u32*>(&pair0);
					packed.y = *reinterpret_cast<const u32*>(&pair1);
					*reinterpret_cast<uint2*>(params.out + (size_t)token * HIDDEN_DIM + column + 8 * h) = packed;
				}
			}
		}
		// phases A and B are over everywhere (grid barrier above): zero the per-launch flags for the next launch (this
		// CTA's share), after the outputs
		{
			const i32 grid = gridDim.x, first_index = blockIdx.x * CONSUMER_THREADS + tid;
#pragma unroll 1
			for (i32 i = first_index; i < MAX_JOBS; i += grid * CONSUMER_THREADS)
			{
				params.gathered_rows[i] = 0;
			}
#pragma unroll 1
			for (i32 i = first_index; i < MAX_JOBS * 16; i += grid * CONSUMER_THREADS)
			{
				params.gemm1_done[i] = 0;
			}
		}
	}

	// dynamic shared memory of one launch: the Smem struct (128-B aligned) + the weight ring + the x ring
	inline size_t SmemBytes()
	{
		const size_t base = ((sizeof(Smem) + 127) / 128) * 128;
		return base + (size_t)WEIGHT_SLOTS * STAGE_BYTES + (size_t)X_SLOTS * X_SLOT_BYTES;
	}

	// Scratch pointers from prepare()'s three scratch tensors: ints = int32 [8 + MAX_JOBS] (counters, gathered_rows), floats = fp32
	// [MAX_ROWS * HIDDEN_DIM + FIXUP_TOTAL_FLOATS] (route_out, stream-K fixups, gemm1_done), bf16 = [2 * MAX_PADDED_ROWS * HIDDEN_DIM] (gathered_x, then inter).
	constexpr size_t SCRATCH_INTS = 8 + MAX_JOBS;
	constexpr size_t SCRATCH_FLOATS = (size_t)MAX_ROWS * HIDDEN_DIM + FIXUP_TOTAL_FLOATS;
	constexpr size_t SCRATCH_BF16 = 2 * (size_t)MAX_PADDED_ROWS * HIDDEN_DIM;
	inline void BindScratch(Params& params, i32* ints, f32* floats, __nv_bfloat16* bf16)
	{
		params.counters = ints;
		params.route_out = floats;
		params.gathered_x = bf16;
		params.inter = params.gathered_x + (size_t)MAX_PADDED_ROWS * HIDDEN_DIM;
		params.gathered_rows = ints + 8;
		params.gemm1_done = reinterpret_cast<i32*>(params.route_out + (size_t)MAX_ROWS * HIDDEN_DIM + (size_t)2 * FIXUP_SLOTS * 4 * FIXUP_FLOATS) + 2 * FIXUP_SLOTS * 4;
	}

	// One launch of ExpertWgmmaStreamKernel on grid SMs (MIN_TOKENS <= M <= MAX_TOKENS). pdl: programmatic dependent launch (the kernel
	// waits at entry: griddepcontrol.wait is its first statement; it lets dependents launch after its two phases).
	// Returns the launch status.
	static cudaError_t LaunchExpertWgmma(const Params& params, i64 grid, bool pdl, cudaStream_t stream)
	{
		return Launch<ExpertWgmmaStreamKernel>(LaunchSpec{ dim3((u32)grid), dim3(LAUNCH_THREADS), SmemBytes(), stream, pdl }, params);
	}
}

// moe/nvfp4_expert_wgmma_stream_binding.cu
// Torch binding of the wgmma-stream kernel: expert_wgmma_run, one launch of
// okc::ExpertWgmmaStreamKernel for MIN_TOKENS <= M <= MAX_TOKENS tokens. Host side:
// _expert_layout_wgmma_weights, _expert_layout_wgmma_pack_scales,
// _expert_layout_wgmma_scratch.

// w13 / w2: the K-permuted packed copies of W13 / W2, scale_w13 / scale_w2 / norm_weight: global scales and the post-norm
// weight as given, scratch: the three tensors of _expert_layout_wgmma_scratch (okc::BindScratch). Routes whose id is outside
// [local_start, local_start + 32) belong to other ranks.
void expert_wgmma_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor scale_w13, torch::Tensor scale_w2, torch::Tensor norm_weight,
	std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor out,
	int64_t local_start, int64_t grid, bool pdl)
{
	TORCH_CHECK(x.size(0) >= okc::MIN_TOKENS && x.size(0) <= okc::MAX_TOKENS, "expert_wgmma_run: ", okc::MIN_TOKENS, " <= M <= ", okc::MAX_TOKENS);
	TORCH_CHECK(grid + 1 <= okc::FIXUP_SLOTS, "expert_wgmma_run: grid + 1 <= ", okc::FIXUP_SLOTS);
	TORCH_CHECK((size_t)scratch[0].numel() >= okc::SCRATCH_INTS && (size_t)scratch[1].numel() >= okc::SCRATCH_FLOATS
			&& (size_t)scratch[2].numel() >= okc::SCRATCH_BF16,
		"expert_wgmma_run: scratch too small");
	okc::Params params{};
	params.scale_w13 = (const f32*)scale_w13.data_ptr();
	params.scale_w2 = (const f32*)scale_w2.data_ptr();
	params.norm_weight = (const __nv_bfloat16*)norm_weight.data_ptr();
	params.w13 = (const u8*)w13.data_ptr();
	params.w2 = (const u8*)w2.data_ptr();
	params.zero = 0;
	params.x = (const __nv_bfloat16*)x.data_ptr();
	params.topk_ids = (const i32*)topk_ids.data_ptr(); // (16 B aligned, as the routing loads it: the caller's contract)
	params.topk_w = (const f32*)topk_w.data_ptr();
	params.tokens = (i32)x.size(0);
	params.local_start = (i32)local_start;
	okc::BindScratch(params, (i32*)scratch[0].data_ptr(), (f32*)scratch[1].data_ptr(), (__nv_bfloat16*)scratch[2].data_ptr());
	params.out = (__nv_bfloat16*)out.data_ptr();
	const cudaError_t status = okc::LaunchExpertWgmma(params, grid, pdl, at::cuda::getCurrentCUDAStream());
	TORCH_CHECK(status == cudaSuccess, "expert_wgmma_run failed: ", cudaGetErrorString(status));
}

'''
)
_EXPERT_STATIC_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cuda_runtime.h>
'''
    + _CORE_TYPES_H
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + r'''#include <cuda_bf16.h>
#include <stdint.h>
'''
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + _CORE_WARP_CUH
    + _MOE_NVFP4_EXPERT_EPILOGUE_CUH
    + r'''// moe/nvfp4_expert_tagged_output.cuh
// What StaticOneTile and StaticTwoTile share: the warp roles, slot counts and
// scratch layout (they may alternate on one state), launch generations, and the
// final pass.
//
// Tagged words: each GEMM2 result is a 64-bit store of (fp32 value, launch tag).
// A reader that sees this launch's tag also sees the value, so no fence, flag or
// barrier is needed between the last GEMM2 unit and the final pass, which polls
// the words until all of them carry the tag.
//
// Everything is __forceinline__: both kernels have paths that must not contain a
// call.

namespace okc::expert_tagged
{
	namespace ptx = okc::ptx;

	constexpr i32 GRID = 132;
	constexpr i32 CONSUMERS = 8;
	// warp roles: producer, epilogue, activation stager, StaticTwoTile's second epilogue
	constexpr i32 PRODUCER_WARP = CONSUMERS, EPILOGUE_WARP = CONSUMERS + 1, STAGER_WARP = CONSUMERS + 2, EPILOGUE_WARP2 = CONSUMERS + 3;
	constexpr i32 CONSUMER_THREADS = CONSUMERS * 32;
	constexpr i32 SLOTS = 3;      // weight ring slots
	constexpr i32 RED_SLOTS = 3;     // reduction buffers (2 or 4 gained nothing)
	constexpr i32 X_ROW_BYTES = 8192; // staged activation row (bf16 [4096]: source and destination of its bulk copy agree modulo 128 B for an x allocated on its own)
	constexpr i32 X_STAGE_BYTES = 8 * X_ROW_BYTES;
	constexpr i32 HIDDEN_DIM = 4096;
	constexpr i32 A_UNITS = 512, B_UNITS = 256; // units per expert: W13 (8 gate + 8 up rows each), W2 (16 rows each)
	constexpr i32 MAX_RUNS = 16;
	constexpr i32 MAX_TOKENS = 32;   // tokens the scratch's tables hold
	constexpr i32 MAX_CTX = 64; // done counter words per generation parity
	constexpr u32 SPIN_LIMIT = 1u << 26; // polls before a spin gives up: at least 2 s at SpinUntilCounterReaches's 32 ns backoff
	constexpr i32 ERROR_WORD = 7; // counters word set to 1 by a timed-out spin (sticky); nothing reads it, kernel or host: the bound only stops the spin

	// Run = consecutive units of one context in one phase: unit0 .. unit0 + units - 1
	struct Run
	{
		i16 phase, ctx, unit0, units;
	};

	__device__ __forceinline__ u32 Addr(const void* address)
	{
		return ptx::SharedAddress(address);
	}

	// one tagged word: fp32 value + launch tag in one 64-bit store
	__device__ __forceinline__ void StoreTagged(u64* address, f32 value, u32 tag)
	{
		ptx::StoreRelaxedHint(address, ((u64)tag << 32) | __float_as_uint(value), ptx::L2_POLICY_EVICT_LAST);
	}

	__device__ __forceinline__ bool IsTagged(ulonglong2 words, u32 tag)
	{
		return (u32)(words.x >> 32) == tag && (u32)(words.y >> 32) == tag;
	}

	__device__ __forceinline__ void SpinUntilCounterReaches(const i32* counter, i32 target, i32* error)
	{
		u32 spins = 0;
		while (ptx::LoadAcquire(counter) < target)
		{
			if (++spins == SPIN_LIMIT)
			{
				*error = 1;
				break;
			}
			__nanosleep(32);
		}
	}

	// one unit's bulk copy into its ring slot
	template<i32 UNIT_SIZE, class Shared>
	__device__ __forceinline__ void IssueUnit(u8* ring, Shared& smem, i32 seq, const u8* src)
	{
		const i32 ring_slot = seq % SLOTS;
		ptx::MbarArriveExpectTx(Addr(smem.slot_full + ring_slot), UNIT_SIZE);
		ptx::BulkLoadHint(Addr(ring + ring_slot * UNIT_SIZE), src, UNIT_SIZE, Addr(smem.slot_full + ring_slot), ptx::L2_POLICY_EVICT_FIRST);
	}

	// the ring and reduction barriers; the caller adds its own and fences
	template<class Shared>
	__device__ __forceinline__ void InitUnitBarriers(Shared& smem)
	{
		for (i32 slot = 0; slot < SLOTS; ++slot)
		{
			ptx::MbarInit(Addr(smem.slot_full + slot), 1);
			ptx::MbarInit(Addr(smem.slot_empty + slot), CONSUMERS);
		}
		for (i32 slot = 0; slot < RED_SLOTS; ++slot)
		{
			ptx::MbarInit(Addr(smem.red_full + slot), CONSUMERS);
			ptx::MbarInit(Addr(smem.red_empty + slot), 1);
		}
		ptx::MbarInit(Addr(&smem.x_full), 1);
		ptx::MbarInit(Addr(&smem.x_empty), CONSUMERS);
	}

	// the epilogue constants into shared memory (one warp): post-expert norm weight, per-expert global scales. Every load in
	// flight before the first store: one DRAM round trip. In groups of 4, the later groups queued behind the CTA's first-unit
	// burst and held barrier 1 past the producer.
	template<class Params, class Shared>
	__device__ __forceinline__ void LoadConstants(const Params& params, Shared& smem, i32 lane)
	{
		const uint4* src = reinterpret_cast<const uint4*>(params.norm_weight);
		uint4* dst = reinterpret_cast<uint4*>(smem.norm_weight);
		uint4 words[HIDDEN_DIM / 8 / 32];
#pragma unroll
		for (i32 k = 0; k < HIDDEN_DIM / 8 / 32; ++k)
		{
			words[k] = __ldg(src + lane + 32 * k);
		}
		const f32 scale_w13 = __ldg(params.scale_w13 + lane), scale_w2 = __ldg(params.scale_w2 + lane);
#pragma unroll
		for (i32 k = 0; k < HIDDEN_DIM / 8 / 32; ++k)
		{
			dst[lane + 32 * k] = words[k];
		}
		smem.scale_w13[lane] = scale_w13;
		smem.scale_w2[lane] = scale_w2;
	}

	// out[t, 1024-column segment] = sum_s w_s rsqrt(squares_s / HIDDEN_DIM + eps) y_s (thread = 4 columns) by the consumer warps
	// of the output CTA once their units are done: every value is polled until it carries this launch's tag; warp s
	// also sums route s's 256 unit partials (8 per lane, fixed order, so the sum is the same in every run). route_rows: route
	// s's route row (-1: not local), route_weights: its weight; pending: bits 0..15 = (route s, half h) of the y values,
	// 16..19 = the sum-of-squares partials. partials and y_words start zero. Y_HALVES: ulonglong2 y loads per route, 2 for
	// FP32 y values.
	// 1 in StaticTwoTile: a y word holds two BF16 values, so one ulonglong2 per route, 4 values.
	template<i32 Y_HALVES, class Shared>
	__device__ __forceinline__ void PollAndStoreOutput(const u64* unit_squares, const u64* route_out, __nv_bfloat16* out, i32* error, Shared& smem,
		const i32 (&route_rows)[8], const f32 (&route_weights)[8], i32 warp_route, u32 pending, ulonglong2 (&partials)[4], ulonglong2 (&y_words)[8][Y_HALVES],
		i32 lane, i32 warp, i32 token, i32 column, u32 tag)
	{
		u32 spins = 0;
		while (pending != 0u)
		{
			if (++spins == SPIN_LIMIT)
			{
				*error = 1;
				break;
			}
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				if (pending & (0x10000u << i))
				{
					partials[i] = ptx::LoadRelaxedV2(unit_squares + (size_t)warp_route * B_UNITS + lane * 8 + 2 * i);
				}
			}
#pragma unroll
			for (i32 route = 0; route < 8; ++route)
			{
#pragma unroll
				for (i32 h = 0; h < Y_HALVES; ++h)
				{
					if (pending & (1u << (Y_HALVES * route + h)))
					{
						y_words[route][h] = ptx::LoadRelaxedV2(
							Y_HALVES == 1 ? route_out + (size_t)route_rows[route] * (HIDDEN_DIM / 2) + column / 2 :
										  route_out + (size_t)route_rows[route] * HIDDEN_DIM + column + 2 * h);
					}
				}
			}
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				pending &= IsTagged(partials[i], tag) ? ~(0x10000u << i) : ~0u;
			}
#pragma unroll
			for (i32 route = 0; route < 8; ++route)
			{
#pragma unroll
				for (i32 h = 0; h < Y_HALVES; ++h)
				{
					pending &= IsTagged(y_words[route][h], tag) ? ~(1u << (Y_HALVES * route + h)) : ~0u;
				}
			}
		}
		f32 squares = 0.f;
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			squares += __uint_as_float((u32)partials[i].x) + __uint_as_float((u32)partials[i].y);
		}
		squares = ptx::WarpSum(squares);
		if (lane == 0)
		{
			smem.route_squares[warp] = squares;
		}
		ptx::NamedBarrierSync(2, CONSUMER_THREADS);
		float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			if (route_rows[route] >= 0)
			{
				const f32 coef = route_weights[route] * rsqrtf(smem.route_squares[route] * (1.f / HIDDEN_DIM) + 1e-8f);
				if constexpr (Y_HALVES == 1)
				{
					acc.x += coef * __bfloat162float(__ushort_as_bfloat16((u16)y_words[route][0].x));         // first column
					acc.y += coef * __bfloat162float(__ushort_as_bfloat16((u16)y_words[route][0].y));         // + 1
					acc.z += coef * __bfloat162float(__ushort_as_bfloat16((u16)(y_words[route][0].x >> 16))); // + 8
					acc.w += coef * __bfloat162float(__ushort_as_bfloat16((u16)(y_words[route][0].y >> 16))); // + 9
				}
				else
				{
					acc.x += coef * __uint_as_float((u32)y_words[route][0].x);
					acc.y += coef * __uint_as_float((u32)y_words[route][0].y);
					acc.z += coef * __uint_as_float((u32)y_words[route][1].x);
					acc.w += coef * __uint_as_float((u32)y_words[route][1].y);
				}
			}
		}
		__nv_bfloat162 packed0 = __floats2bfloat162_rn(acc.x, acc.y), packed1 = __floats2bfloat162_rn(acc.z, acc.w);
		if constexpr (Y_HALVES == 1)
		{ // y word = column / 2 = 8 u + g, g even: unit u's columns 16 u + g, 16 u + g + 1 and, 8 further, their second-half rows
			const i32 word = column / 2, first_column = ((word >> 3) << 4) + (word & 7);
			*reinterpret_cast<__nv_bfloat162*>(out + (size_t)token * HIDDEN_DIM + first_column) = packed0;
			*reinterpret_cast<__nv_bfloat162*>(out + (size_t)token * HIDDEN_DIM + first_column + 8) = packed1;
		}
		else
		{
			uint2 packed;
			packed.x = *reinterpret_cast<u32*>(&packed0);
			packed.y = *reinterpret_cast<u32*>(&packed1);
			*reinterpret_cast<uint2*>(out + (size_t)token * HIDDEN_DIM + column) = packed;
		}
	}
}

'''
    + _MOE_NVFP4_EXPERT_UNIT_CUH
    + _CORE_TRACE_HANDLE_CUH
    + r'''// moe/nvfp4_expert_static_two_tile.cuh
// StaticTwoTile, the MoE at T 17..32 tokens (PRMT-exact scales, >= 132 SMs; anything
// else runs a stream kernel): one launch on the stream units of
// _expert_layout_stream_state and StaticOneTile's scratch (tagged GEMM2 words,
// moe/nvfp4_expert_tagged_output.cuh).
// It runs as a plain launch.
//
// Operating model
// - Grid: 132 CTAs, one per SM. GEMM2 units wait for other CTAs' GEMM1 units, so all must
//   be co-resident: not requested (no cooperative attribute), relied on with 132 CTAs on
//   >= 132 SMs of an otherwise idle GPU. 384 threads: warps 0..7 consumers (224 registers), warp 8 producer,
//   warps 9 and 11 epilogue (units round-robin: the load of one epilogue warp slows its
//   SMSP's two consumer warps, and each unit waits for its slowest warp), warp 10
//   activation stager (56 registers each). The consumers' and the helpers' paths never
//   merge after the setmaxnreg: ptxas holds code behind a merge to the smaller budget
//   (spills, 2x slower). Same for function calls in this kernel: everything is inlined.
// - Unit = 16 weight rows x K 4096 of one expert; A units (W13, 8 gate + 8 up rows -> 8
//   inter columns), B units (W2, 16 rows). Each expert's route rows are cut into
//   contexts of <= 16 rows, so one decoded unit feeds up to two n-tiles of 8 rows each
//   (ComputeUnit): the rows of a context share one read of the weights.
// - Routing runs in the producer warp alone, before anyone else needs it: lane = token,
//   5 shuffle rounds transpose the local-expert masks into per-expert token bitmaps
//   (expert_tokens), from which everything else follows (a route's row =
//   expert_first_row[e] + tokens of e below it). This is one-shot code from a cold
//   instruction cache on the critical path: every instruction counts.
// - Schedule, static and identical in every CTA: contexts in table order, G2 = the last 1 / 8 (one-tile contexts, see the
//   producer) and G1 = the rest; four segments A(G1), A(G2), B(G1), B(G2), each cut into contiguous per-CTA ranges of equal
//   COST (a two-tile unit weighs W_TWO / 8 of a one-tile one). B(G1) needs all of A(G1), which every CTA finished one
//   whole segment earlier; B(G2) likewise trails A(G2) by the B(G1) segment.
// - Run table: the producer builds segment A(G1) before the first bulk copies (named barrier 1 publishes it), the stager
//   warp the other segments behind them (cold code behind the first DRAM burst takes ~4 us: on the producer it held
//   everyone's start). Nobody reads past run 0 before the table mbarrier (NextRun).
// - Per unit: consumers wait on slot_full[slot], compute, release slot_empty[slot], hand their partials to the epilogue warps through
//   RED_SLOTS smem buffers (no CTA barrier in the unit loop).
// - Activations: the stager's lane 0 bulk-copies a context's rows into one 8-row smem buffer, per n-tile (a two-tile
//   context takes two rounds), behind x_full / x_empty; consumers load them into registers. The GEMM1 -> GEMM2 wait (per
//   context done counter) lives in the stager, off the consumers' path.
// - Epilogue: cross-warp sum, then SwiGLU into inter (A) or (1 + w) x global-scaled rows
//   into route_out plus the per-route sum of squares partial into unit_squares (B), both
//   as tagged words.
//   y * (1 + w) is rounded to BF16 here (SGLang's y is BF16 too): a route_out word holds two
//   values, half the row reads and stores; the partials keep the unrounded values.
// - End: the consumer warps of CTAs 0 .. 4T - 1 poll their token's route_out words and route sums until every one carries this
//   launch's tag or the spin gives up (nvfp4_expert_tagged_output.cuh: SPIN_LIMIT, wrong result, no signal), then write 1024
//   columns of out[token]; every other CTA exits when its units are done.
// - Launch generations: counters[0] counts launches (bumped by the last CTA arriving on counters[1 + parity]; tag = counters[0] + 1); the
//   arrival and done counters come in two copies by generation parity, each launch zeroes the other copy for the next one.
//   Same scratch and protocol as StaticOneTile, so the two may alternate on one state.
// - Plain launch: no predecessor, so nothing but the barriers before the routing.
//   Invariants: the table barrier's two arrivals (the run table, the norm weight's copy),
//   every CTA waiting on it before it ends.
//
// Contexts stop at two n-tiles: a third from one read of the weights (17..24 rows)
// measured slower.

namespace expert_static_two_tile
{
	namespace expert_tagged = okc::expert_tagged;
	constexpr i32 TRACE_LANES = 12; // (sizes the trace parameter, empty here)
	using expert_tagged::ERROR_WORD, expert_tagged::EPILOGUE_WARP, expert_tagged::EPILOGUE_WARP2, expert_tagged::GRID, expert_tagged::InitUnitBarriers, expert_tagged::IssueUnit;
	using expert_tagged::LoadConstants, expert_tagged::MAX_RUNS, expert_tagged::MAX_CTX, expert_tagged::MAX_TOKENS, expert_tagged::CONSUMERS, expert_tagged::RED_SLOTS,
		expert_tagged::SLOTS;
	using expert_tagged::PollAndStoreOutput, expert_tagged::PRODUCER_WARP, expert_tagged::Run, expert_tagged::Addr, expert_tagged::SpinUntilCounterReaches,
		expert_tagged::StoreTagged;
	using expert_tagged::A_UNITS, expert_tagged::B_UNITS, expert_tagged::X_ROW_BYTES, expert_tagged::X_STAGE_BYTES, expert_tagged::STAGER_WARP;
	using okc::TWO62;
	// a two-tile unit's cost per phase, eighths of a one-tile unit's (fitted: the neighbouring pairs tried ran slower)
	constexpr i32 TWO_TILE_COST_A = 12, TWO_TILE_COST_B = 10;
	constexpr i32 G1_NUM = 7, G1_DEN = 8; // G1's share of the contexts
	constexpr i32 EPILOGUE_WARPS = 2; // epilogue warps (units round-robin), on SMSPs 1 and 3 (their load slows that SMSP's consumer warps)
	constexpr i32 THREADS = (CONSUMERS + 4) * 32;
	// y * (1 + w) rounded to BF16: tagged y words per route row, columns (16 u + g, 16 u + g + 8) at word 8 u + g
	constexpr i32 Y_ROW_WORDS = HIDDEN_DIM / 2;
	constexpr i32 Y_HALVES = 1; // ulonglong2 y loads per route: two words, 4 BF16 values

	struct Params
	{
		const f32* scale_w13;
		const f32* scale_w2;
		const __nv_bfloat16* norm_weight;
		const u8* w13;
		const u8* w2;
		const __nv_bfloat16* x;
		const i32* topk_ids;
		const f32* topk_w;
		i32 tokens;
		u32 zero;
		i32* counters; // [0] launch generation, [1 + parity] grid barrier, [ERROR_WORD], [8 + MAX_CTX parity + j] done counters
		u64* unit_squares; // [route row][B unit] tagged partial sums of squares
		__nv_bfloat16* inter;
		u64* route_out; // [route row][Y_ROW_WORDS] tagged GEMM2 outputs, two BF16 values per word
		__nv_bfloat16* out;
	};

	struct Smem
	{
		float4 partials[RED_SLOTS][CONSUMERS][MAX_TILES][32];
		u64 slot_full[SLOTS], slot_empty[SLOTS], red_full[RED_SLOTS], red_empty[RED_SLOTS], x_full, x_empty, table;
		__align__(16) __nv_bfloat16 norm_weight[HIDDEN_DIM];
		f32 scale_w13[32], scale_w2[32];
		Run runs[MAX_RUNS];
		i32 num_runs, preissued, num_ctx;
		i32 ctx_expert[MAX_CTX], ctx_rows[MAX_CTX], ctx_first_row[MAX_CTX]; // per context: local expert, route rows (<= 16), first route row
		u32 expert_tokens[32];                                // per local expert: its tokens (a route's row: expert_first_row + tokens below it)
		i32 expert_first_row[32];                                // per local expert: first route row
		f32 route_squares[CONSUMERS];
	};

	extern __shared__ __align__(128) u8 smem_raw[];

	__device__ __forceinline__ i32 G1Ctx(i32 num_ctx)
	{
		return num_ctx <= 1 ? num_ctx : max(1, (G1_NUM * num_ctx) / G1_DEN);
	}

	// CTA c's unit sequence as runs: unit u of context j belongs to CTA c iff ceil(c C / G) <= its cost position
	// < ceil((c + 1) C / G) in its segment's cost axis, so the CTAs partition every segment exactly. One thread.
	__device__ __forceinline__ i32 BuildRuns(i32 num_ctx, i32 cta, Run* runs, const i32* ctx_rows, i32 first_segment, i32 end_segment, i32 num_runs)
	{
		const i32 k = G1Ctx(num_ctx);
#pragma unroll 1
		for (i32 segment = first_segment; segment < end_segment; ++segment)
		{
			const i32 phase = segment >> 1;
			const i32 first_ctx = (segment & 1) ? k : 0, end_ctx = (segment & 1) ? num_ctx : k;
			const i32 units_log2 = phase ? 8 : 9; // log2 of the units per context
			const i32 tile_cost = phase ? TWO_TILE_COST_B : TWO_TILE_COST_A;
			i32 total = 0;
#pragma unroll 1
			for (i32 j = first_ctx; j < end_ctx; ++j)
			{
				total += (ctx_rows[j] > 8 ? tile_cost : 8) << units_log2;
			}
			const i32 lo = (cta * total + GRID - 1) / GRID, hi = ((cta + 1) * total + GRID - 1) / GRID;
			i32 cost_sum = 0;
#pragma unroll 1
			for (i32 j = first_ctx; j < end_ctx; ++j)
			{
				const bool two = ctx_rows[j] > 8;
				const i32 context_cost = two ? tile_cost : 8, cost = context_cost << units_log2, end = cost_sum + cost;
				if (cost_sum < hi && end > lo)
				{
					const i32 cut_begin = max(lo - cost_sum, 0), cut_end = min(hi - cost_sum, cost);
					const i32 unit0 = two ? (cut_begin + tile_cost - 1) / tile_cost : (cut_begin + 7) >> 3;
					const i32 end_unit = two ? (cut_end + tile_cost - 1) / tile_cost : (cut_end + 7) >> 3;
					if (end_unit > unit0)
					{
						runs[num_runs] = Run{ (i16)phase, (i16)j, (i16)unit0, (i16)(end_unit - unit0) };
						++num_runs;
					}
				}
				cost_sum = end;
			}
		}
		return num_runs;
	}

	// two rounded y values + launch tag in one 64-bit store
	__device__ __forceinline__ void StoreTaggedPair(u64* address, f32 value0, f32 value1, u32 tag)
	{
		const __nv_bfloat162 pair = __floats2bfloat162_rn(value0, value1);
		ptx::StoreRelaxedHint(address, ((u64)tag << 32) | *reinterpret_cast<const u32*>(&pair), ptx::L2_POLICY_EVICT_LAST);
	}

	// run r of this CTA, false past the last one. Named barrier 1 publishes only segment A(G1)'s runs; the stager warp
	// finishes the table behind the first units (cold code behind the first DRAM burst: ~4 us), which nobody may wait
	// for before the end of run 0.
	__device__ __forceinline__ bool NextRun(Smem& smem, i32 run_id)
	{
		if (run_id == 1)
		{
			ptx::MbarWaitSpin(Addr(&smem.table), 0u);
		}
		return run_id < *reinterpret_cast<volatile i32*>(&smem.num_runs);
	}

	// one run on TILES n-tiles: a loop per TILES, nothing of the second n-tile is live in the one-tile loop (with one loop and
	// a branch per unit, ptxas's allocation for the two-tile path slows every one-tile unit)
	template<i32 TILES>
	__device__ __forceinline__ void RunTiles(
		Smem& smem, const Run run, i32 rows, u8* ring, const u8* x_stage, u32 k16, i32& seq, i32& x_round, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		const i32 lane_row = lane >> 2, block = lane & 3;
		u32 B[MAX_TILES][8][8];
		f32 acc[MAX_TILES][4];
#pragma unroll
		for (i32 tile = 0; tile < TILES; ++tile)
		{
			ptx::MbarWaitSpin(Addr(&smem.x_full), (u32)(x_round & 1));
			const bool valid = tile * 8 + lane_row < rows;
			const u8* x_row = x_stage + lane_row * X_ROW_BYTES + (warp * 512 + 16 * block) * 2;
#pragma unroll
			for (i32 c = 0; c < 8; ++c)
			{
				uint4 words0 = make_uint4(0u, 0u, 0u, 0u), words1 = words0;
				if (valid)
				{
					words0 = *reinterpret_cast<const uint4*>(x_row + c * 128);
					words1 = *reinterpret_cast<const uint4*>(x_row + c * 128 + 16);
				}
				B[tile][c][0] = words0.x;
				B[tile][c][1] = words0.y;
				B[tile][c][2] = words0.z;
				B[tile][c][3] = words0.w;
				B[tile][c][4] = words1.x;
				B[tile][c][5] = words1.y;
				B[tile][c][6] = words1.z;
				B[tile][c][7] = words1.w;
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(&smem.x_empty));
			}
			++x_round;
		}
#pragma unroll 1
		for (i32 i = 0; i < run.units; ++i, ++seq)
		{
			const i32 ring_slot = seq % SLOTS;
			ptx::MbarWaitSpin(Addr(smem.slot_full + ring_slot), (u32)((seq / SLOTS) & 1));
			ComputeUnit<TILES, false>(ring + ring_slot * UNIT_BYTES, warp, lane, k16, B, acc);
			ptx::FenceProxyAsync(); // write-after-read vs the next bulk copy into this slot
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(smem.slot_empty + ring_slot));
			}
			const i32 red_slot = seq % RED_SLOTS;
			if (seq >= RED_SLOTS)
			{
				ptx::MbarWaitSpin(Addr(smem.red_empty + red_slot), (u32)(((seq / RED_SLOTS) - 1) & 1));
			}
			smem.partials[red_slot][warp][0][lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
			if constexpr (TILES > 1)
			{
				smem.partials[red_slot][warp][1][lane] = make_float4(acc[TILES - 1][0], acc[TILES - 1][1], acc[TILES - 1][2], acc[TILES - 1][3]);
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(smem.red_full + red_slot));
			}
		}
	}

	__device__ __forceinline__ void Consumers(
		const Params& params, Smem& smem, u8* ring, const u8* x_stage, okc::TraceRef<TRACE_LANES> trace)
	{
		const u32 k16 = 16u + params.zero;
		i32 seq = 0, x_round = 0;
#pragma unroll 1
		for (i32 run_id = 0; NextRun(smem, run_id); ++run_id)
		{
			const Run run = smem.runs[run_id];
			const i32 rows = smem.ctx_rows[run.ctx];
			if (rows > 8)
			{
				RunTiles<2>(smem, run, rows, ring, x_stage, k16, seq, x_round, OKC_TRACE_REF());
			}
			else
			{
				RunTiles<1>(smem, run, rows, ring, x_stage, k16, seq, x_round, OKC_TRACE_REF());
			}
		}
	}

	// the producer warp: routing -> the context table -> this CTA's runs -> the first n-tile of run 0's rows and the
	// first SLOTS units at once (rows first: the SM's bulk copies land in issue order, and the consumers need both) ->
	// named barrier 1 publishes the tables -> lane 0 streams the rest of the units
	__device__ __forceinline__ void Producer(
		const Params& params, Smem& smem, u8* ring, u8* x_stage, i32 cta, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31;
		// routing: lane = token: its local-expert mask, transposed into per-expert token bitmaps (lane = expert) by
		// recursive off-diagonal block swaps: 5 shuffle rounds, the cold prologue is the cost here
		u32 mask = 0;
		if (lane < params.tokens)
		{
			const int4* ids_ptr = reinterpret_cast<const int4*>(params.topk_ids + (size_t)lane * 8);
			const int4 ids_low = __ldg(ids_ptr), ids_high = __ldg(ids_ptr + 1);
			const i32 route_ids[8] = { ids_low.x, ids_low.y, ids_low.z, ids_low.w, ids_high.x, ids_high.y, ids_high.z, ids_high.w };
#pragma unroll
			for (i32 k = 0; k < 8; ++k)
			{
				if ((u32)route_ids[k] < 32u)
				{
					mask |= 1u << route_ids[k];
				}
			}
		}
		const u32 mine = ptx::WarpBitTranspose(mask, lane);
		smem.expert_tokens[lane] = mine;
		// the context table: expert = lane owns contexts [first_ctx, first_ctx + lane_ctx) over its route rows [first_row, first_row + ctx_rows), 16
		// rows per context. Experts ascending, except that the last G2 size one-tile experts go behind everything: every
		// CTA reloads G2's rows for very few units, two rounds at a two-tile context. One packed scan: contexts (front,
		// back), rows. (T <= 32: lane_ctx <= 2.)
		const i32 rows = __popc(mine);
		const i32 lane_ctx = (rows + 15) >> 4;
		const u32 present = __ballot_sync(0xffffffffu, rows > 0), small = __ballot_sync(0xffffffffu, rows > 0 && rows <= 8);
		const i32 num_ctx = __popc(present) + __popc(__ballot_sync(0xffffffffu, rows > 16)); // contexts
		u32 back = small;
#pragma unroll 1
		for (i32 i = __popc(small) - (num_ctx - G1Ctx(num_ctx)); i > 0; --i)
		{
			back &= back - 1u; // keep the G2 size highest one-tile experts
		}
		const bool is_back = (back >> lane) & 1u;
		const i32 scan = ptx::LanePrefixSum((is_back ? lane_ctx << 8 : lane_ctx) | (rows << 16), lane);
		const i32 front_total = __shfl_sync(0xffffffffu, scan, 31) & 255;
		const i32 first_ctx = (is_back ? front_total + ((scan >> 8) & 255) : scan & 255) - lane_ctx, first_row = (scan >> 16) - rows;
		smem.expert_first_row[lane] = first_row;
#pragma unroll 1
		for (i32 part = 0; part < lane_ctx; ++part)
		{
			smem.ctx_expert[first_ctx + part] = lane;
			smem.ctx_rows[first_ctx + part] = min(16, rows - 16 * part);
			smem.ctx_first_row[first_ctx + part] = first_row + 16 * part;
		}
		__syncwarp();
		if (lane == 0)
		{ // segment A(G1) only: the rest of the table overlaps the first units' DRAM trip
			smem.num_runs = BuildRuns(num_ctx, cta, smem.runs, smem.ctx_rows, 0, 1, 0);
		}
		__syncwarp();
		const i32 run0_ctx = num_ctx ? smem.runs[0].ctx : 0;
		const i32 run0_expert = num_ctx ? smem.ctx_expert[run0_ctx] : -2;
		const i32 run0_part = num_ctx ? run0_ctx - __shfl_sync(0xffffffffu, first_ctx, run0_expert & 31) : 0;
		u32 run0_tokens = __shfl_sync(0xffffffffu, mine, run0_expert & 31); // tokens routed to run0_expert
		if (lane == 0)
		{
			smem.preissued = 0;
			if (num_ctx)
			{
#pragma unroll 1
				for (i32 i = 0; i < 16 * run0_part; ++i)
				{
					run0_tokens &= run0_tokens - 1u;
				}
				u32 left = run0_tokens, keep = 0;
#pragma unroll 1
				for (i32 row = 0; row < 8 && left; ++row, left &= left - 1u)
				{
					keep |= left & (0u - left);
				}
				ptx::MbarArriveExpectTx(Addr(&smem.x_full), (u32)__popc(keep) * 8192u);
#pragma unroll 1
				for (i32 row = 0; keep; ++row, keep &= keep - 1)
				{
					ptx::BulkLoad(Addr(x_stage + row * X_ROW_BYTES), params.x + (size_t)(__ffs(keep) - 1) * HIDDEN_DIM, 8192u, Addr(&smem.x_full));
				}
				const Run run0 = smem.runs[0];
				const i32 preissued = min((i32)run0.units, SLOTS);
				for (i32 i = 0; i < preissued; ++i)
				{
					IssueUnit<UNIT_BYTES>(ring, smem, i, params.w13 + ((size_t)smem.ctx_expert[run0.ctx] * A_UNITS + run0.unit0 + i) * UNIT_BYTES);
				}
				smem.preissued = preissued;
				smem.num_ctx = num_ctx;
			}
		}
		__syncwarp();
		ptx::NamedBarrierArrive(1, THREADS);
		if (lane != 0)
		{
			return;
		}
		const i32 preissued = smem.preissued;
		i32 seq = 0;
#pragma unroll 1
		for (i32 run_id = 0; NextRun(smem, run_id); ++run_id)
		{
			const Run run = smem.runs[run_id];
			const u8* src =
				(run.phase ? params.w2 + (size_t)smem.ctx_expert[run.ctx] * B_UNITS * UNIT_BYTES : params.w13 + (size_t)smem.ctx_expert[run.ctx] * A_UNITS * UNIT_BYTES)
				+ (size_t)run.unit0 * UNIT_BYTES;
#pragma unroll 1
			for (i32 i = 0; i < run.units; ++i, ++seq, src += UNIT_BYTES)
			{
				if (seq < preissued)
				{
					continue;
				}
				if (seq >= SLOTS)
				{
					ptx::MbarWaitSpin(Addr(smem.slot_empty + seq % SLOTS), (u32)(((seq / SLOTS) - 1) & 1));
				}
				IssueUnit<UNIT_BYTES>(ring, smem, seq, src);
			}
		}
	}

	// activation stager (lane 0): every n-tile round of every run but the first (the producer stages it), once every
	// consumer warp copied the previous round into registers: the round's rows (A: x rows; B: inter rows, once the
	// context's GEMM1 is complete) by 8 KB bulk copies into the one staging buffer.
	__device__ __forceinline__ void Stager(const Params& params, Smem& smem, u8* x_stage, i32 parity, i32 cta, okc::TraceRef<TRACE_LANES> trace)
	{
		// the norm weight behind the table barrier: only phase B reads it, and nobody passes run 0 before that barrier
		ptx::MbarArriveExpectTx(Addr(&smem.table), HIDDEN_DIM * 2u);
		ptx::BulkLoad(Addr(smem.norm_weight), params.norm_weight, HIDDEN_DIM * 2u, Addr(&smem.table));
		if (smem.num_runs > 0)
		{
			const i32 num_runs = BuildRuns(smem.num_ctx, cta, smem.runs, smem.ctx_rows, 1, 4, smem.num_runs);
			*reinterpret_cast<volatile i32*>(&smem.num_runs) = num_runs;
		}
		__threadfence_block();
		ptx::MbarArrive(Addr(&smem.table));
		i32 x_round = 0;
#pragma unroll 1
		for (i32 run_id = 0; NextRun(smem, run_id); ++run_id)
		{
			const Run run = smem.runs[run_id];
			const i32 rows = smem.ctx_rows[run.ctx], first_row = smem.ctx_first_row[run.ctx], expert = smem.ctx_expert[run.ctx];
#pragma unroll 1
			for (i32 tile = 0; tile * 8 < rows; ++tile, ++x_round)
			{
				if (x_round == 0)
				{
					continue;
				}
				ptx::MbarWaitSpin(Addr(&smem.x_empty), (u32)((x_round - 1) & 1));
				if (run.phase && tile == 0)
				{
					SpinUntilCounterReaches(params.counters + 8 + MAX_CTX * parity + run.ctx, A_UNITS, params.counters + ERROR_WORD);
					ptx::FenceProxyAsyncGlobal();
				}
				const i32 round_rows = min(8, rows - 8 * tile);
				ptx::MbarArriveExpectTx(Addr(&smem.x_full), (u32)round_rows * 8192u);
				u32 left = smem.expert_tokens[expert];
				if (!run.phase)
				{
#pragma unroll 1
					for (i32 i = first_row - smem.expert_first_row[expert] + tile * 8; i > 0; --i)
					{
						left &= left - 1u;
					}
				}
#pragma unroll 1
				for (i32 stage_row = 0; stage_row < round_rows; ++stage_row, left &= left - 1u)
				{
					const __nv_bfloat16* src =
						run.phase ? params.inter + (size_t)(first_row + tile * 8 + stage_row) * HIDDEN_DIM : params.x + (size_t)(__ffs(left) - 1) * HIDDEN_DIM;
					ptx::BulkLoad(Addr(x_stage + stage_row * X_ROW_BYTES), src, 8192u, Addr(&smem.x_full));
				}
			}
		}
		// no local route, so no run reached the table barrier: the norm weight's copy must land before this CTA ends
		ptx::MbarWaitSpin(Addr(&smem.table), 0u);
	}

	__device__ __forceinline__ void Epilogue(
		const Params& params, Smem& smem, u32 tag, i32 parity, i32 epilogue_warp, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31, lane_row = lane >> 2, block = lane & 3;
		i32 seq = 0;
#pragma unroll 1
		for (i32 run_id = 0; NextRun(smem, run_id); ++run_id)
		{
			const Run run = smem.runs[run_id];
			const i32 expert = smem.ctx_expert[run.ctx], rows = smem.ctx_rows[run.ctx], first_row = smem.ctx_first_row[run.ctx];
			const i32 tiles = (rows + 7) >> 3;
			const f32 scale = (run.phase ? smem.scale_w2[expert] : smem.scale_w13[expert]) * TWO62;
			i32 mine = 0;
#pragma unroll 1
			for (i32 i = 0; i < run.units; ++i, ++seq)
			{
				if (seq % EPILOGUE_WARPS != epilogue_warp)
				{
					continue;
				}
				++mine;
				const i32 unit = run.unit0 + i;
				const i32 red_slot = seq % RED_SLOTS;
				ptx::MbarWaitSpin(Addr(smem.red_full + red_slot), (u32)((seq / RED_SLOTS) & 1));
				float4 sums[MAX_TILES];
#pragma unroll
				for (i32 tile = 0; tile < MAX_TILES; ++tile)
				{
					sums[tile] = make_float4(0.f, 0.f, 0.f, 0.f);
					if (tile < tiles)
					{
#pragma unroll
						for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
						{
							const float4 partial = smem.partials[red_slot][src_warp][tile][lane];
							sums[tile].x += partial.x;
							sums[tile].y += partial.y;
							sums[tile].z += partial.z;
							sums[tile].w += partial.w;
						}
					}
				}
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(Addr(smem.red_empty + red_slot));
				}
				// sums[n]: (row g, token 8 n + 2t), (row g, 8 n + 2t + 1), (row g + 8, 8 n + 2t), (row g + 8, 8 n + 2t + 1)
				if (!run.phase)
				{
#pragma unroll
					for (i32 tile = 0; tile < MAX_TILES; ++tile)
					{
						if (tile < tiles)
						{
#pragma unroll
							for (i32 h = 0; h < 2; ++h)
							{
								const i32 token = 8 * tile + 2 * block + h;
								if (token < rows)
								{
									const f32 gate = (h ? sums[tile].y : sums[tile].x) * scale, up = (h ? sums[tile].w : sums[tile].z) * scale;
									const __nv_bfloat16 swiglu = __float2bfloat16(okc::SwiGlu(gate, up));
									ptx::StoreHint(reinterpret_cast<u16*>(params.inter + (size_t)(first_row + token) * HIDDEN_DIM + unit * 8 + lane_row),
										*reinterpret_cast<const u16*>(&swiglu), ptx::L2_POLICY_EVICT_LAST);
								}
							}
						}
					}
				}
				else
				{
					const i32 column = unit * 16 + lane_row;
					const f32 norm_low = 1.f + __bfloat162float(smem.norm_weight[column]), norm_high = 1.f + __bfloat162float(smem.norm_weight[column + 8]);
#pragma unroll
					for (i32 tile = 0; tile < MAX_TILES; ++tile)
					{
						if (tile < tiles)
						{
#pragma unroll
							for (i32 h = 0; h < 2; ++h)
							{
								const i32 token = 8 * tile + 2 * block + h;
								const f32 value0 = (h ? sums[tile].y : sums[tile].x) * scale * norm_low, value1 = (h ? sums[tile].w : sums[tile].z) * scale * norm_high;
								f32 squares = value0 * value0 + value1 * value1;
								if (token < rows)
								{
									StoreTaggedPair(params.route_out + (size_t)(first_row + token) * Y_ROW_WORDS + unit * 8 + lane_row, value0, value1, tag);
								}
								squares = okc::SumOverRowGroups(squares);
								if (lane_row == 0 && token < rows)
								{
									StoreTagged(params.unit_squares + (size_t)(first_row + token) * B_UNITS + unit, squares, tag);
								}
							}
						}
					}
				}
			}
			if (!run.phase)
			{ // this run's inter columns are stored: credit them to the context's done counter
				__threadfence();
				__syncwarp();
				if (lane == 0 && mine > 0)
				{
					atomicAdd(params.counters + 8 + MAX_CTX * parity + run.ctx, mine);
				}
			}
		}
		if (epilogue_warp == 0 && lane == 0)
		{ // the launch generation advances once every CTA arrived (all of them read it at entry)
			const i32 old = atomicAdd(params.counters + 1 + parity, 1);
			if (old == GRID - 1)
			{
				atomicAdd(params.counters, 1);
			}
		}
	}

	// the final pass of the output CTA c
	__device__ __forceinline__ void WriteOutputs(
		const u64* unit_squares, const u64* route_out, const i32* topk_ids, const f32* topk_w, __nv_bfloat16* out, i32* error, Smem& smem, i32 cta, u32 tag)
	{
		const i32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
		const i32 token = cta >> 2, column = (cta & 3) * 1024 + tid * 4;
		i32 route_rows[8];
		f32 route_weights[8];
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			route_rows[route] = __ldcg(topk_ids + token * 8 + route);
			route_weights[route] = __ldcg(topk_w + token * 8 + route);
		}
		const u32 below = (1u << token) - 1u;
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			const i32 expert = route_rows[route];
			route_rows[route] = (u32)expert < 32u ? smem.expert_first_row[expert & 31] + __popc(smem.expert_tokens[expert & 31] & below) : -1;
		}
		const i32 warp_route = route_rows[warp];
		ulonglong2 partials[4], y_words[8][Y_HALVES];
		// pending items: bits 0..15 = (route s, half h) of the y values, 16..19 = the sum-of-squares partials
		u32 pending = warp_route >= 0 ? 0xF0000u : 0u;
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			pending |= route_rows[route] >= 0 ? ((1u << Y_HALVES) - 1u) << (Y_HALVES * route) : 0u;
#pragma unroll
			for (i32 h = 0; h < Y_HALVES; ++h)
			{
				y_words[route][h] = ulonglong2{ 0ull, 0ull };
			}
		}
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			partials[i] = ulonglong2{ 0ull, 0ull };
		}
		PollAndStoreOutput<Y_HALVES>(unit_squares, route_out, out, error, smem, route_rows, route_weights, warp_route, pending, partials, y_words, lane, warp, token, column, tag);
	}

	// A plain launch (no predecessor): nothing but the barriers before the routing; the global scales by the stager warp
	// beside it, the norm weight by a bulk copy behind the first units.
	__global__ void __launch_bounds__(THREADS, 1) ExpertStaticTwoTileKernel(const __grid_constant__ Params params)
	{
		Smem& smem = *reinterpret_cast<Smem*>(smem_raw + SLOTS * UNIT_BYTES + X_STAGE_BYTES);
		u8* ring = smem_raw;
		u8* x_stage = smem_raw + SLOTS * UNIT_BYTES;
		const i32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
		// before griddepcontrol.wait: barriers, the generation, the next launch's counters
		const i32 generation = *reinterpret_cast<volatile const i32*>(params.counters);
		const i32 parity = generation & 1;
		const u32 tag = (u32)generation + 1u;
		if (tid == 0)
		{
			InitUnitBarriers(smem);
			ptx::MbarInit(Addr(&smem.table), 2); // (the norm weight's copy is its own arrival)
			ptx::FenceMbarrierInit();
		}
		if (cta == 0 && warp == 1)
		{
			params.counters[8 + MAX_CTX * (parity ^ 1) + lane] = 0;
			params.counters[8 + MAX_CTX * (parity ^ 1) + 32 + lane] = 0;
			if (lane == 0)
			{
				params.counters[1 + (parity ^ 1)] = 0;
			}
		}
		__syncthreads();
		// the consumers' and the helpers' paths never merge: ptxas would hold the code behind a merge to the smaller
		// register budget (spills, 2x slower)
		if (warp < PRODUCER_WARP)
		{
			ptx::SetMaxNRegInc<224>();
			ptx::PdlWait();
			ptx::PdlLaunchDependents();
			ptx::NamedBarrierSync(1, THREADS);
			Consumers(params, smem, ring, x_stage, OKC_TRACE_REF());
			if (cta >= params.tokens * 4)
			{
				return;
			}
			WriteOutputs(params.unit_squares, params.route_out, params.topk_ids, params.topk_w, params.out, params.counters + ERROR_WORD, smem, cta, tag);
			return;
		}
		ptx::SetMaxNRegDec<56>();
		ptx::PdlWait();
		ptx::PdlLaunchDependents();
		if (warp == PRODUCER_WARP)
		{
			Producer(params, smem, ring, x_stage, cta, OKC_TRACE_REF());
			return;
		}
		if (warp == EPILOGUE_WARP)
		{
			if (lane == 0 && cta < params.tokens)
			{ // this CTA's token row into L2: every stager's later bulk copy of it then hits L2
				ptx::BulkPrefetchL2(params.x + (size_t)cta * HIDDEN_DIM, 8192);
			}
			ptx::NamedBarrierSync(1, THREADS);
			Epilogue(params, smem, tag, parity, 0, OKC_TRACE_REF());
			return;
		}
		if (warp == STAGER_WARP)
		{
			const f32 scale_w13 = __ldg(params.scale_w13 + lane), scale_w2 = __ldg(params.scale_w2 + lane);
			smem.scale_w13[lane] = scale_w13;
			smem.scale_w2[lane] = scale_w2;
		}
		ptx::NamedBarrierSync(1, THREADS);
		if (warp == EPILOGUE_WARP2)
		{
			Epilogue(params, smem, tag, parity, 1, OKC_TRACE_REF());
			return;
		}
		if (lane == 0)
		{
			Stager(params, smem, x_stage, parity, cta, OKC_TRACE_REF());
		}
	}

	constexpr size_t SMEM_BYTES = SLOTS * (size_t)UNIT_BYTES + X_STAGE_BYTES + sizeof(Smem);
} // namespace expert_static_two_tile

// moe/nvfp4_expert_static_one_tile.cuh
// StaticOneTile, the MoE at T <= 16 tokens (top-8 of 256 experts, 32 local, NVFP4
// weights, BF16 activations, SwiGLU, post-expert RMSNorm and weighted sum): one
// launch on the stream units of _expert_layout_stream_state and the scratch of
// _expert_layout_static_scratch.
// T 17..32 run StaticTwoTile on the same units and scratch.
//
// Operating model
// - Grid: 132 CTAs, one per SM. GEMM2 units wait for other CTAs' GEMM1 units, so all
//   must be co-resident: not requested (no cooperative attribute), relied on with 132
//   CTAs on >= 132 SMs of an otherwise idle GPU. 352 threads: 8 consumer warps, 1 producer warp (lane 0 issues
//   one 36,864 B bulk copy per unit into an SLOTS-slot ring), 1 epilogue warp, 1
//   activation stager warp.
// - Unit = 16 weight rows x K 4096 of one expert (16 stage chunks of 256 K: 2048 B
//   codes + 256 B E4M3 scales). A units: W13 (8 gate + the matching 8 up rows -> 8
//   inter columns), 512 per expert. B units: W2 (16 output rows), 256 per expert.
// - Context: at most 8 of an expert's route rows (an expert with 9..16 tokens runs
//   its units once per context), so a unit is one n-tile, the 8 activation rows of an
//   m16n8k16 mma.sync step. Consumer warp w multiplies its 512-K slice (stage chunks
//   2 w and 2 w + 1) with the context's activations held in registers (x rows for A,
//   inter rows for B; reloaded on a context switch).
// - Schedule, static and identical in every CTA: contexts in table order (experts
//   ascending), split into G1 = the first 2 / 3 (G1Ctx) and G2 = the rest; four
//   segments A(G1), A(G2), B(G1), B(G2), each split over all CTAs in contiguous ranges
//   (the +1 remainders rotate over the CTAs from segment to segment, so every CTA's
//   total is within one unit of the mean). B(G1) needs all of A(G1), which every CTA
//   finished one whole segment earlier; B(G2) likewise trails A(G2) by the B(G1)
//   segment: the GEMM1 -> GEMM2 dependency (per-context done counters) is normally met
//   before it is checked.
// - Per unit: consumers wait on slot_full[slot], compute, release slot_empty[slot]
//   (fence.proxy.async first: the next bulk copy overwrites what they read), hand
//   their partials to the epilogue warp through RED_SLOTS shared-memory buffers
//   (red_full: one arrival per consumer warp; red_empty: the epilogue warp's release).
//   No CTA-wide barrier in the unit loop.
// - Activations: the stager's lane 0 bulk-copies each run's rows into one 8-row
//   buffer behind x_full / x_empty, off the consumers' path; the producer stages run 0.
// - Epilogue warp: cross-warp sum (warp order 0..7), then SwiGLU into inter (A) or
//   (1 + w) x global-scaled rows into route_out plus the unit's per-route sum of squares
//   into unit_squares (B), both as tagged words (moe/nvfp4_expert_tagged_output.cuh).
//   After the last A unit of a run it publishes the run's units on the context's done
//   counter.
// - End: the consumer warps of CTAs 0 .. 4T - 1 poll their token's route_out words and
//   route sums until every one carries this launch's tag, then write out[token,
//   1024-column segment]; every other CTA exits when its units are done.
// - Bounded spins (the stager's done-counter wait, the final's tag polls) set
//   counters[ERROR_WORD] on timeout and go on: the result is then wrong, and nothing
//   reads the word, so nothing reports it. The mbarrier waits are unbounded.
// - Launch generations: counters[0] counts launches (bumped by the last CTA arriving
//   on counters[1 + parity]; the tag is counters[0] + 1); the arrival and done counters
//   come in two copies by generation parity, and each launch zeroes the other copy for
//   the next one. Every earlier launch on this scratch is complete when this one
//   starts, so the counters may be read and zeroed before griddepcontrol.wait.
//   Every launch in this file is plain: that wait returns at once, nothing depends.
// - Scales use the PRMT scale build, one byte permute + one IMAD from an E4M3 byte to a
//   BF16 value: exact only for positive normal E4M3 bytes (the host checks; otherwise
//   the caller runs the stream kernel).

namespace expert_static_one_tile
{
	namespace ptx = okc::ptx;

	constexpr i32 TRACE_LANES = 12; // (one per warp; it sizes okc::TraceRef, an empty type here)
	using namespace okc::expert_tagged;
	using okc::TWO62;
	using okc::expert_tagged::HIDDEN_DIM; // (hides the stream unit engine's, when StaticTwoTile shares the translation unit)
	constexpr i32 THREADS = (CONSUMERS + 3) * 32;
	constexpr i32 UNIT_BYTES = 36864, CHUNK_BYTES = 2304; // stream unit, one 256-K stage chunk of it
	// each expert's route rows (token order) are cut into contexts of <= 8 rows, so every unit is one m16n8k16 n-tile (an
	// expert with 9..16 tokens runs its units once per context). MAX_TOKENS: the capacity of the tables and of the scratch
	// shared with StaticTwoTile; launches run at most 16 tokens.
	constexpr i32 MAX_ROWS = MAX_TOKENS * 8; // route rows
	template<i32 ROUTES>
	inline constexpr i32 LAUNCH_THREADS = THREADS;

	struct Params
	{
		const f32* scale_w13;
		const f32* scale_w2;
		const __nv_bfloat16* norm_weight;
		const u8* w13;
		const u8* w2;
		const __nv_bfloat16* x;
		const i32* topk_ids;
		const f32* topk_w;
		i32 tokens;
		// (always 1 in this file)
		i32 plain_launch; // no PDL predecessor: the stager warp loads the epilogue constants beside the routing (PDL: the epilogue warp, before the wait)
		u32 zero;
		i32* counters; // [0] launch generation, [1 + parity] grid barrier, [ERROR_WORD], [8 + MAX_CTX parity + j] done counters
		u64* unit_squares; // [route row][B unit] tagged partial sums of squares
		__nv_bfloat16* inter;
		u64* route_out; // [route row][HIDDEN_DIM] tagged GEMM2 outputs
		__nv_bfloat16* out;
	};

	struct Smem
	{
		float4 partials[RED_SLOTS][CONSUMERS][32];
		u64 slot_full[SLOTS], slot_empty[SLOTS], red_full[RED_SLOTS], red_empty[RED_SLOTS], x_full, x_empty;
		__nv_bfloat16 norm_weight[HIDDEN_DIM];
		f32 scale_w13[32], scale_w2[32];
		Run runs[MAX_RUNS];
		i32 num_runs, preissued;
		i32 ctx_expert[MAX_CTX], ctx_rows[MAX_CTX], ctx_first_row[MAX_CTX]; // per context: local expert, route rows (<= 8), first route row
		i16 row_to_token[MAX_ROWS];                            // route row -> token
		i16 route_to_row[MAX_ROWS];                            // route (token * 8 + slot) -> route row (-1: not local)
		i32 route_counts[2][32];                             // per-expert route counters (producer, epilogue warp)
		f32 route_squares[CONSUMERS];
	};

	extern __shared__ __align__(128) u8 smem_raw[];

	// e4m3 scale byte b of word -> bf16x2(scale * 2^64), exact for bytes 0x08..0x7E; k16 = 16 opaque (IMAD, FMA pipe)
	__device__ __forceinline__ u32 ScaleDup(u32 word, u32 byte_index, u32 k16)
	{
		return __byte_perm(word, 0u, 0x4040u | (byte_index * 0x0101u)) * k16 + 0x5C005C00u;
	}

	// the lane's routes lane + 32 k (k < ROUTES: token (lane + 32 k) / 8) as local ids (-1: absent / not local: ids >= 32 or
	// negative are not on this rank), all loads in flight before the first use, and the warp's local expert mask
	template<i32 ROUTES>
	__device__ __forceinline__ void LoadRoutes(const Params& params, i32 lane, i32 (&experts)[ROUTES], u32& mask)
	{
		const i32 num_routes = params.tokens * 8;
#pragma unroll
		for (i32 k = 0; k < ROUTES; ++k)
		{
			experts[k] = lane + 32 * k < num_routes ? __ldcg(params.topk_ids + lane + 32 * k) : -1;
		}
		u32 local_mask = 0;
#pragma unroll
		for (i32 k = 0; k < ROUTES; ++k)
		{
			experts[k] = (u32)experts[k] < 32u ? experts[k] : -1;
			local_mask |= experts[k] >= 0 ? 1u << experts[k] : 0u;
		}
		mask = __reduce_or_sync(0xffffffffu, local_mask);
	}

	// the warp's routes per local expert (match groups: one shared add per group per k) -> returned for expert = lane
	template<i32 ROUTES>
	__device__ __forceinline__ i32 CountRoutes(const i32 (&experts)[ROUTES], i32 lane, i32* route_counts)
	{
		route_counts[lane] = 0;
		__syncwarp();
#pragma unroll
		for (i32 k = 0; k < ROUTES; ++k)
		{
			const u32 peers = __match_any_sync(0xffffffffu, experts[k]);
			if (experts[k] >= 0 && lane == __ffs(peers) - 1)
			{
				route_counts[experts[k]] += __popc(peers);
			}
			__syncwarp();
		}
		return route_counts[lane];
	}

	// cta's contiguous share of a segment: base_share + 1 units for the `extra` CTAs of the cyclic window
	// [rotation, rotation + extra) mod GRID, after which the window moves on
	__device__ __forceinline__ void Share(i32 units, i32 cta, i32& rotation, i32& start, i32& count)
	{
		const i32 base_share = units / GRID, extra = units - base_share * GRID;
		i32 before;
		if (rotation + extra <= GRID)
		{
			before = min(max(cta - rotation, 0), extra);
		}
		else
		{
			before = min(cta, rotation + extra - GRID) + max(cta - rotation, 0);
		}
		const i32 has_extra = (cta - rotation + GRID) % GRID < extra ? 1 : 0;
		start = cta * base_share + before;
		count = base_share + has_extra;
		rotation = (rotation + extra) % GRID;
	}

	// G1 = the first 2 / 3 of the contexts: their B segment then trails A(G2), and B(G2) trails B(G1)
	__device__ __forceinline__ i32 G1Ctx(i32 num_ctx)
	{
		return num_ctx <= 1 ? num_ctx : max(1, (2 * num_ctx) / 3);
	}

	// this CTA's unit sequence as runs (one thread)
	__device__ __noinline__ i32 BuildRuns(i32 num_ctx, i32 cta, Run* runs)
	{
		const i32 k = G1Ctx(num_ctx);
		i32 rotation = 0, num_runs = 0;
#pragma unroll 1
		for (i32 segment = 0; segment < 4; ++segment)
		{
			const i32 phase = segment >> 1;
			const i32 first_ctx = (segment & 1) ? k : 0, seg_ctx = (segment & 1) ? num_ctx - k : k;
			const i32 units_log2 = phase ? 8 : 9; // log2 of the units per expert
			i32 start, count;
			Share(seg_ctx << units_log2, cta, rotation, start, count);
#pragma unroll 1
			while (count > 0)
			{
				const i32 j = start >> units_log2, unit = start & ((1 << units_log2) - 1);
				const i32 run_units = min(count, (1 << units_log2) - unit);
				runs[num_runs] = Run{ (i16)phase, (i16)(first_ctx + j), (i16)unit, (i16)run_units };
				++num_runs;
				start += run_units;
				count -= run_units;
			}
		}
		return num_runs;
	}

	__device__ __forceinline__ void Consumers(const Params& params, Smem& smem, u8* ring, const u8* x_stage, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		const u32 k16 = 16u + params.zero;
		uint4 x[16]; // this run's activations
		i32 seq = 0;
		const i32 num_runs = smem.num_runs;
#pragma unroll 1
		for (i32 run_id = 0; run_id < num_runs; ++run_id)
		{
			const Run run = smem.runs[run_id];
// this run's rows from the stager (rows g >= ctx_rows are zero), then the buffer goes back to it
			ptx::MbarWaitSpin(Addr(&smem.x_full), (u32)(run_id & 1));
			{
				const i32 lane_row = lane >> 2, block = lane & 3;
				if (lane_row < smem.ctx_rows[run.ctx])
				{
					const u8* x_base = x_stage + lane_row * X_ROW_BYTES + (warp * 512 + 16 * block) * 2;
#pragma unroll
					for (i32 c = 0; c < 8; ++c)
					{
						x[2 * c] = *reinterpret_cast<const uint4*>(x_base + c * 128);
						x[2 * c + 1] = *reinterpret_cast<const uint4*>(x_base + c * 128 + 16);
					}
				}
				else
				{
#pragma unroll
					for (i32 c = 0; c < 16; ++c)
					{
						x[c] = make_uint4(0u, 0u, 0u, 0u);
					}
				}
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(&smem.x_empty));
			}
#pragma unroll 1
			for (i32 i = 0; i < run.units; ++i, ++seq)
			{
				const i32 ring_slot = seq % SLOTS;
				ptx::MbarWaitSpin(Addr(smem.slot_full + ring_slot), (u32)((seq / SLOTS) & 1));
				const u8* slot = ring + ring_slot * UNIT_BYTES;
				const uint2 scales0 = *reinterpret_cast<const uint2*>(slot + 2 * warp * CHUNK_BYTES + 2048 + lane * 8);
				const uint2 scales1 = *reinterpret_cast<const uint2*>(slot + (2 * warp + 1) * CHUNK_BYTES + 2048 + lane * 8);
				f32 acc[4] = { 0.f, 0.f, 0.f, 0.f }, acc2[4] = { 0.f, 0.f, 0.f, 0.f };
				f32 acc3[4] = { 0.f, 0.f, 0.f, 0.f }, acc4[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
				for (i32 c = 0; c < 8; ++c)
				{
					const uint4 codes = *reinterpret_cast<const uint4*>(slot + (2 * warp + (c >> 2)) * CHUNK_BYTES + (c & 3) * 512 + lane * 16);
					const u32 scale_word = c < 4 ? (c < 2 ? scales0.x : scales0.y) : (c < 6 ? scales1.x : scales1.y);
					const u32 scale_low = ScaleDup(scale_word, (c & 1) * 2, k16), scale_high = ScaleDup(scale_word, (c & 1) * 2 + 1, k16);
					const u32 code_words[4] = { codes.x, codes.y, codes.z, codes.w };
					const u32 b[8] = { x[2 * c].x, x[2 * c].y, x[2 * c].z, x[2 * c].w, x[2 * c + 1].x, x[2 * c + 1].y,
						x[2 * c + 1].z, x[2 * c + 1].w };
#pragma unroll
					for (i32 step = 0; step < 4; ++step)
					{
						u32 r0, r1, r2, r3;
						ptx::DecodeE2m1(code_words[step], r0, r1, r2, r3);
						ptx::MmaBf16(step == 0 ? acc
								: step == 1    ? acc2
								: step == 2    ? acc3
											 : acc4,
							ptx::MulBf16x2(r0, scale_low), ptx::MulBf16x2(r1, scale_high), ptx::MulBf16x2(r2, scale_low), ptx::MulBf16x2(r3, scale_high),
							b[2 * step], b[2 * step + 1]);
					}
				}
#pragma unroll
				for (i32 k = 0; k < 4; ++k)
				{
					acc[k] += acc2[k] + acc3[k] + acc4[k];
				}
				ptx::FenceProxyAsync();
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(Addr(smem.slot_empty + ring_slot));
				}
				const i32 red_slot = seq % RED_SLOTS;
				if (seq >= RED_SLOTS)
				{
					ptx::MbarWaitSpin(Addr(smem.red_empty + red_slot), (u32)(((seq / RED_SLOTS) - 1) & 1));
				}
				smem.partials[red_slot][warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(Addr(smem.red_full + red_slot));
				}
			}
		}
	}

	// the producer warp: routing mask -> the activation rows of the CTA's first run, then its first SLOTS units of segment
	// A(G1), issued at once straight from the mask (rows first: the SM's bulk copies land in issue order, and the
	// consumers need both) -> this CTA's runs (published on named barrier 1) -> lane 0 streams the rest of the units
	template<i32 ROUTES>
	__device__ __forceinline__ void Producer(const Params& params, Smem& smem, u8* ring, u8* x_stage, i32 cta, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31;
		i32 experts[ROUTES];
		u32 mask;
		LoadRoutes(params, lane, experts, mask);
		// the context table: expert = lane (ascending) owns contexts [first_ctx, first_ctx + lane_ctx) over its route rows
		// [first_row, first_row + ctx_rows), 8 rows per context (the epilogue warp assigns the same rows: experts ascending, token order)
		i32 num_ctx, first_ctx;
		if constexpr (ROUTES == 2)
		{ // T <= 8: every expert is one context; the epilogue warp writes its rows (ctx_rows, off) off this path
			const bool mine = (mask >> lane) & 1u;
			first_ctx = __popc(mask & ((1u << lane) - 1u));
			num_ctx = __popc(mask);
			if (mine)
			{
				smem.ctx_expert[first_ctx] = lane;
			}
		}
		else
		{
			const i32 rows = CountRoutes(experts, lane, smem.route_counts[0]);
			constexpr i32 CONTEXT_ROWS = 8; // route rows per context
			const i32 lane_ctx = (rows + 7) >> 3;
			const i32 ctx_end = ptx::LanePrefixSum(lane_ctx, lane), rows_end = ptx::LanePrefixSum(rows, lane);
			first_ctx = ctx_end - lane_ctx;
			const i32 first_row = rows_end - rows;
			num_ctx = __shfl_sync(0xffffffffu, ctx_end, 31); // contexts
#pragma unroll 1
			for (i32 part = 0; part < lane_ctx; ++part)
			{
				smem.ctx_expert[first_ctx + part] = lane;
				smem.ctx_rows[first_ctx + part] = min(CONTEXT_ROWS, rows - CONTEXT_ROWS * part);
				smem.ctx_first_row[first_ctx + part] = first_row + CONTEXT_ROWS * part;
			}
		}
		__syncwarp();
		i32 rotation = 0, start = 0, count = 0;
		{
			Share(G1Ctx(num_ctx) * A_UNITS, cta, rotation, start, count);
		}
		// run 0 = the first unit's context (expert run0_expert, its chunk run0_part): the x rows of its tokens (ascending, as the
		// stager would stage them)
		const i32 run0_ctx = num_ctx ? start >> 9 : 0;
		const bool any = num_ctx != 0;
		const i32 run0_expert = any ? smem.ctx_expert[run0_ctx] : -2;
		const i32 run0_part = any ? run0_ctx - __shfl_sync(0xffffffffu, first_ctx, run0_expert & 31) : 0;
		u32 run0_tokens = 0; // tokens routed to run0_expert (token = lane / 8 + 4 k)
#pragma unroll
		for (i32 k = 0; k < ROUTES; ++k)
		{
			const u32 matches = __ballot_sync(0xffffffffu, experts[k] == run0_expert);
#pragma unroll
			for (i32 token_group = 0; token_group < 4; ++token_group)
			{
				run0_tokens |= ((matches >> 8 * token_group) & 0xFFu) ? 1u << (4 * k + token_group) : 0u;
			}
		}
		if (lane == 0)
		{
			if (num_ctx)
			{
#pragma unroll 1
				for (i32 i = 0; i < 8 * run0_part; ++i)
				{
					run0_tokens &= run0_tokens - 1u;
				}
				u32 left = run0_tokens, keep = 0;
#pragma unroll 1
				for (i32 row = 0; row < 8 && left; ++row, left &= left - 1u)
				{
					keep |= left & (0u - left);
				}
				ptx::MbarArriveExpectTx(Addr(&smem.x_full), (u32)__popc(keep) * 8192u);
#pragma unroll 1
				for (i32 row = 0; keep; ++row, keep &= keep - 1)
				{
					ptx::BulkLoad(Addr(x_stage + row * X_ROW_BYTES), params.x + (size_t)(__ffs(keep) - 1) * HIDDEN_DIM, 8192u, Addr(&smem.x_full));
				}
			}
			const i32 preissued = min(count, SLOTS);
			for (i32 i = 0; i < preissued; ++i)
			{
				const i32 position = start + i;
				IssueUnit<UNIT_BYTES>(ring, smem, i, params.w13 + ((size_t)smem.ctx_expert[position >> 9] * A_UNITS + (position & (A_UNITS - 1))) * UNIT_BYTES);
			}
			// (the run table comes after the first bulk copies: before them it delays the burst, which costs more than its
			// code waiting behind that burst from a cold instruction cache)
			{
				smem.num_runs = BuildRuns(num_ctx, cta, smem.runs);
			}
			smem.preissued = preissued;
		}
		__syncwarp();
		ptx::NamedBarrierArrive(1, LAUNCH_THREADS<ROUTES>);
		if (lane != 0)
		{
			return;
		}
		const i32 num_runs = smem.num_runs, preissued = smem.preissued;
		i32 seq = 0;
#pragma unroll 1
		for (i32 run_id = 0; run_id < num_runs; ++run_id)
		{
			const Run run = smem.runs[run_id];
			const u8* src = (run.phase ? params.w2 + (size_t)smem.ctx_expert[run.ctx] * B_UNITS * UNIT_BYTES : params.w13 + (size_t)smem.ctx_expert[run.ctx] * A_UNITS * UNIT_BYTES)
				+ (size_t)run.unit0 * UNIT_BYTES;
#pragma unroll 1
			for (i32 i = 0; i < run.units; ++i, ++seq, src += UNIT_BYTES)
			{
				if (seq < preissued)
				{
					continue;
				}
				if (seq >= SLOTS)
				{
					ptx::MbarWaitSpin(Addr(smem.slot_empty + seq % SLOTS), (u32)(((seq / SLOTS) - 1) & 1));
				}
				IssueUnit<UNIT_BYTES>(ring, smem, seq, src);
			}
		}
	}

	// activation stager (lane 0): per run from run 1 on (the producer stages run 0), once every consumer warp copied the
	// previous run's rows into registers, the rows of this run's tokens (A: x rows; B: inter rows, once the expert's
	// GEMM1 is complete) by 8 KB bulk copies into the one staging buffer. Off the consumers' path: the done-counter poll
	// and the L2 latency of the next context overlap the current run's units.
	template<i32 ROUTES>
	__device__ __forceinline__ void Stager(const Params& params, Smem& smem, u8* x_stage, i32 parity, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 num_runs = smem.num_runs;
#pragma unroll 1
		for (i32 run_id = 1; run_id < num_runs; ++run_id)
		{
			const Run run = smem.runs[run_id];
			ptx::MbarWaitSpin(Addr(&smem.x_empty), (u32)((run_id - 1) & 1));
			if (run.phase)
			{
				SpinUntilCounterReaches(params.counters + 8 + MAX_CTX * parity + run.ctx, A_UNITS, params.counters + ERROR_WORD);
				ptx::FenceProxyAsyncGlobal();
			}
			const i32 rows = smem.ctx_rows[run.ctx], first_row = smem.ctx_first_row[run.ctx];
			ptx::MbarArriveExpectTx(Addr(&smem.x_full), (u32)rows * 8192u);
#pragma unroll 1
			for (i32 stage_row = 0; stage_row < rows; ++stage_row)
			{
				const __nv_bfloat16* src = run.phase ? params.inter + (size_t)(first_row + stage_row) * HIDDEN_DIM : params.x + (size_t)smem.row_to_token[first_row + stage_row] * HIDDEN_DIM;
				ptx::BulkLoad(Addr(x_stage + stage_row * X_ROW_BYTES), src, 8192u, Addr(&smem.x_full));
			}
		}
	}

	// one run's units on TILES n-tiles: a loop per TILES, as in RunTiles
	template<i32 TILES>
	__device__ __forceinline__ void EpilogueRun(
		const Params& params, Smem& smem, const Run run, i32 rows, i32 first_row, f32 scale, u32 tag, i32& seq, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31, lane_row = lane >> 2, block = lane & 3;
#pragma unroll 1
		for (i32 i = 0; i < run.units; ++i, ++seq)
		{
			const i32 unit = run.unit0 + i;
			const i32 red_slot = seq % RED_SLOTS;
			ptx::MbarWaitSpin(Addr(smem.red_full + red_slot), (u32)((seq / RED_SLOTS) & 1));
			float4 sums[TILES];
#pragma unroll
			for (i32 tile = 0; tile < TILES; ++tile)
			{
				sums[tile] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
				for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
				{
					const float4 partial = smem.partials[red_slot][src_warp][lane];
					sums[tile].x += partial.x;
					sums[tile].y += partial.y;
					sums[tile].z += partial.z;
					sums[tile].w += partial.w;
				}
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(smem.red_empty + red_slot));
			}
			// sums[n]: (row g, token 8 n + 2t), (row g, 8 n + 2t + 1), (row g + 8, 8 n + 2t), (row g + 8, 8 n + 2t + 1)
			if (!run.phase)
			{
#pragma unroll
				for (i32 tile = 0; tile < TILES; ++tile)
				{
#pragma unroll
					for (i32 h = 0; h < 2; ++h)
					{
						const i32 token = 8 * tile + 2 * block + h;
						if (token < rows)
						{
							const f32 gate = (h ? sums[tile].y : sums[tile].x) * scale, up = (h ? sums[tile].w : sums[tile].z) * scale;
							const __nv_bfloat16 swiglu = __float2bfloat16(okc::SwiGlu(gate, up));
							ptx::StoreHint(reinterpret_cast<u16*>(params.inter + (size_t)(first_row + token) * HIDDEN_DIM + unit * 8 + lane_row),
								*reinterpret_cast<const u16*>(&swiglu), ptx::L2_POLICY_EVICT_LAST);
						}
					}
				}
			}
			else
			{
				const i32 column = unit * 16 + lane_row;
				const f32 norm_low = 1.f + __bfloat162float(smem.norm_weight[column]), norm_high = 1.f + __bfloat162float(smem.norm_weight[column + 8]);
#pragma unroll
				for (i32 tile = 0; tile < TILES; ++tile)
				{
#pragma unroll
					for (i32 h = 0; h < 2; ++h)
					{
						const i32 token = 8 * tile + 2 * block + h;
						const f32 value0 = (h ? sums[tile].y : sums[tile].x) * scale * norm_low, value1 = (h ? sums[tile].w : sums[tile].z) * scale * norm_high;
						f32 squares = value0 * value0 + value1 * value1;
						if (token < rows)
						{
							StoreTagged(params.route_out + (size_t)(first_row + token) * HIDDEN_DIM + column, value0, tag);
							StoreTagged(params.route_out + (size_t)(first_row + token) * HIDDEN_DIM + column + 8, value1, tag);
						}
						squares = okc::SumOverRowGroups(squares);
						if (lane_row == 0 && token < rows)
						{
							StoreTagged(params.unit_squares + (size_t)(first_row + token) * B_UNITS + unit, squares, tag);
						}
					}
				}
			}
		}
	}

	template<i32 ROUTES>
	__device__ __forceinline__ void Epilogue(const Params& params, Smem& smem, u32 tag, i32 parity, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31;
		i32 seq = 0;
		const i32 num_runs = smem.num_runs;
#pragma unroll 1
		for (i32 run_id = 0; run_id < num_runs; ++run_id)
		{
			const Run run = smem.runs[run_id];
			const i32 expert = smem.ctx_expert[run.ctx], rows = smem.ctx_rows[run.ctx], first_row = smem.ctx_first_row[run.ctx];
			const f32 scale = (run.phase ? smem.scale_w2[expert] : smem.scale_w13[expert]) * TWO62;
			{
				EpilogueRun<1>(params, smem, run, rows, first_row, scale, tag, seq, OKC_TRACE_REF());
			}
			if (!run.phase)
			{ // this run's inter columns are stored: credit them to the expert's done counter
				__threadfence();
				__syncwarp();
				if (lane == 0)
				{
					atomicAdd(params.counters + 8 + MAX_CTX * parity + run.ctx, (i32)run.units);
				}
			}
		}
		if (lane == 0)
		{ // the launch generation advances once every CTA arrived (all of them read it at entry)
			const i32 old = atomicAdd(params.counters + 1 + parity, 1);
			if (old == GRID - 1)
			{
				atomicAdd(params.counters, 1);
			}
		}
	}

	// the final pass of the output CTA c. A call in the one-tile kernels (WriteOutputs): inlined, its registers would enter ptxas's schedule of the unit loop.
	__device__ __forceinline__ void WriteOutputsBody(
		const u64* unit_squares, const u64* route_out, const f32* topk_w, __nv_bfloat16* out, i32* error, Smem& smem, i32 cta, u32 tag)
	{
		const i32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
		const i32 token = cta >> 2, column = (cta & 3) * 1024 + tid * 4;
		i32 route_rows[8];
		f32 route_weights[8];
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			route_rows[route] = smem.route_to_row[token * 8 + route];
			route_weights[route] = route_rows[route] >= 0 ? __ldcg(topk_w + token * 8 + route) : 0.f;
		}
		const i32 warp_route = smem.route_to_row[token * 8 + warp];
		ulonglong2 partials[4], y_words[8][2];
		// pending items: bits 0..15 = (route s, half h) of the y values, 16..19 = the sum-of-squares partials
		u32 pending = warp_route >= 0 ? 0xF0000u : 0u;
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			pending |= route_rows[route] >= 0 ? 3u << (2 * route) : 0u;
			y_words[route][0] = y_words[route][1] = ulonglong2{ 0ull, 0ull };
		}
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			partials[i] = ulonglong2{ 0ull, 0ull };
		}
		PollAndStoreOutput<2>(unit_squares, route_out, out, error, smem, route_rows, route_weights, warp_route, pending, partials, y_words, lane, warp, token, column, tag);
	}

	__device__ __noinline__ void WriteOutputs(
		const u64* unit_squares, const u64* route_out, const f32* topk_w, __nv_bfloat16* out, i32* error, Smem& smem, i32 cta, u32 tag)
	{
		WriteOutputsBody(unit_squares, route_out, topk_w, out, error, smem, cta, tag);
	}

	// the epilogue warp's routing tables: route row -> token (experts ascending, tokens ascending), route -> route row
	template<i32 ROUTES>
	__device__ __forceinline__ void RoutingTables(const Params& params, Smem& smem)
	{
		const i32 lane = threadIdx.x & 31;
		i32 experts[ROUTES];
		u32 mask;
		LoadRoutes(params, lane, experts, mask);
		const i32 rows = CountRoutes(experts, lane, smem.route_counts[1]);
		const i32 first_row = ptx::LanePrefixSum(rows, lane) - rows;
		smem.route_counts[1][lane] = first_row; // expert lane's next route row
		if (ROUTES == 2 && ((mask >> lane) & 1u))
		{ // T <= 8: context = expert (the producer wrote only ctx_expert)
			const i32 j = __popc(mask & ((1u << lane) - 1u));
			smem.ctx_rows[j] = rows;
			smem.ctx_first_row[j] = first_row;
		}
		__syncwarp();
		const u32 lanes_below = (1u << lane) - 1u;
#pragma unroll
		for (i32 k = 0; k < ROUTES; ++k)
		{
			const u32 peers = __match_any_sync(0xffffffffu, experts[k]);
			const i32 i = lane + 32 * k;
			i32 route_row = -1;
			if (experts[k] >= 0)
			{
				route_row = smem.route_counts[1][experts[k]] + __popc(peers & lanes_below);
				smem.row_to_token[route_row] = (i16)(i >> 3);
			}
			smem.route_to_row[i] = (i16)route_row;
			__syncwarp();
			if (experts[k] >= 0 && lane == __ffs(peers) - 1)
			{
				smem.route_counts[1][experts[k]] += __popc(peers);
			}
			__syncwarp();
		}
	}

	// ROUTES: routing ids per lane, T <= 4 ROUTES (builds 2 / 4: the routing code is cold, so a small T runs only its rounds)
	template<i32 ROUTES>
	__global__ void __launch_bounds__(LAUNCH_THREADS<ROUTES>, 1) ExpertStaticOneTileKernel(const __grid_constant__ Params params)
	{
		Smem& smem = *reinterpret_cast<Smem*>(smem_raw + SLOTS * UNIT_BYTES + X_STAGE_BYTES);
		u8* ring = smem_raw;
		u8* x_stage = smem_raw + SLOTS * UNIT_BYTES;
		const i32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
		// before griddepcontrol.wait: barriers, the generation, the next launch's counters
		const i32 generation = *reinterpret_cast<volatile const i32*>(params.counters);
		const i32 parity = generation & 1;
		const u32 tag = (u32)generation + 1u;
		if (tid == 0)
		{
			InitUnitBarriers(smem);
			ptx::FenceMbarrierInit();
		}
		if (cta == 0 && warp == 1)
		{
			params.counters[8 + MAX_CTX * (parity ^ 1) + lane] = 0;
			params.counters[8 + MAX_CTX * (parity ^ 1) + 32 + lane] = 0;
			if (lane == 0)
			{
				params.counters[1 + (parity ^ 1)] = 0;
			}
		}
		if (!params.plain_launch && warp == EPILOGUE_WARP)
		{ // PDL: before the wait (under the predecessor kernel)
			LoadConstants(params, smem, lane);
		}
		__syncthreads();
		{
			ptx::PdlWait();
			ptx::PdlLaunchDependents();
			if (warp == PRODUCER_WARP)
			{
				Producer<ROUTES>(params, smem, ring, x_stage, cta, OKC_TRACE_REF());
				return;
			}
			if (warp == EPILOGUE_WARP)
			{
				RoutingTables<ROUTES>(params, smem);
				ptx::NamedBarrierSync(1, LAUNCH_THREADS<ROUTES>);
				Epilogue<ROUTES>(params, smem, tag, parity, OKC_TRACE_REF());
				return;
			}
			if (warp == STAGER_WARP)
			{
				// plain launch: the epilogue constants by the stager warp (idle until barrier 1), off the CTA barrier above,
				// which would otherwise hold the routing behind this 8 KB DRAM read
				if (params.plain_launch)
				{
					LoadConstants(params, smem, lane);
				}
				ptx::NamedBarrierSync(1, LAUNCH_THREADS<ROUTES>);
				if (lane == 0)
				{
					Stager<ROUTES>(params, smem, x_stage, parity, OKC_TRACE_REF());
				}
				return;
			}
			ptx::NamedBarrierSync(1, LAUNCH_THREADS<ROUTES>);
			Consumers(params, smem, ring, x_stage, OKC_TRACE_REF());
			const i32 items = params.tokens * 4;
			if (cta >= items)
			{
				return;
			}
			WriteOutputs(params.unit_squares, params.route_out, params.topk_w, params.out, params.counters + ERROR_WORD, smem, cta, tag);
		}
	}

	constexpr size_t SMEM_BYTES = SLOTS * (size_t)UNIT_BYTES + X_STAGE_BYTES + sizeof(Smem);

	// One launch of the routing build for params.tokens tokens. pdl: programmatic dependent launch (params.plain_launch = 0);
	// otherwise a plain launch (params.plain_launch = 1).
	inline cudaError_t LaunchExpertStatic(const Params& params, cudaStream_t stream, bool pdl)
	{
		const okc::LaunchSpec spec{ dim3(GRID), dim3(LAUNCH_THREADS<2>), SMEM_BYTES, stream, pdl };
		const okc::LaunchSpec spec4{ dim3(GRID), dim3(LAUNCH_THREADS<4>), SMEM_BYTES, stream, pdl };
		return params.tokens <= 8 ? okc::Launch<ExpertStaticOneTileKernel<2>>(spec, params) : okc::Launch<ExpertStaticOneTileKernel<4>>(spec4, params);
	}
} // namespace expert_static_one_tile

// moe/nvfp4_expert_static_one_tile_binding.cu
// Torch bindings of StaticOneTile and StaticTwoTile; the host's dispatch picks the token counts.
// Plain launches.
//
// weights: {gs13, gs2, norm_weight, w13, w2} (w13, w2: the stream units).
// scratch: _expert_layout_static_scratch, {int32 counters [8] | done [2 x MAX_CTX],
// 64-bit words in an fp32 tensor: unit_squares [rows x 256] | route_out [rows x 4096],
// bf16 inter [rows x 4096]} (zero-filled once; rows = the route-row capacity, >= 8 T).
// x [T, 4096] bf16, ids [T, 8] local ids (>= 32: not on this rank), topk_w [T, 8]
// fp32, out [T, 4096] bf16. Always 132 CTAs: the GEMM1 -> GEMM2 waits need every CTA
// resident, so the host passes grid = the SM count, checked here to be >= 132.

static constexpr bool PDL_LAUNCH = false;

void expert_static_run(std::vector<torch::Tensor> weights, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids,
	torch::Tensor topk_w, torch::Tensor out, int64_t grid)
{
	using namespace expert_static_one_tile;
	const int64_t rows = scratch[2].numel() / expert_static_one_tile::HIDDEN_DIM; // route-row capacity
	TORCH_CHECK(grid >= GRID && x.size(0) <= 16 && x.size(0) * 8 <= rows, "expert_static: T <= 16, 8 T <= scratch rows, >= 132 SMs");
	Params params = {};
	params.scale_w13 = (const f32*)weights[0].data_ptr();
	params.scale_w2 = (const f32*)weights[1].data_ptr();
	params.norm_weight = (const __nv_bfloat16*)weights[2].data_ptr();
	params.w13 = (const u8*)weights[3].data_ptr();
	params.w2 = (const u8*)weights[4].data_ptr();
	params.x = (const __nv_bfloat16*)x.data_ptr();
	params.topk_ids = (const i32*)topk_ids.data_ptr();
	params.topk_w = (const f32*)topk_w.data_ptr();
	params.tokens = (i32)x.size(0);
	params.plain_launch = PDL_LAUNCH ? 0 : 1;
	TORCH_CHECK(scratch[0].numel() >= 8 + 2 * MAX_CTX && scratch[1].numel() >= 2 * rows * (B_UNITS + expert_static_one_tile::HIDDEN_DIM), "expert_static: scratch");
	params.counters = (i32*)scratch[0].data_ptr();
	params.unit_squares = (u64*)scratch[1].data_ptr();
	params.route_out = params.unit_squares + rows * B_UNITS;
	params.inter = (__nv_bfloat16*)scratch[2].data_ptr();
	params.out = (__nv_bfloat16*)out.data_ptr();
	OKC_CUDA_CHECK(LaunchExpertStatic(params, at::cuda::getCurrentCUDAStream(), PDL_LAUNCH));
}

void expert_static_two_tile_run(std::vector<torch::Tensor> weights, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids,
	torch::Tensor topk_w, torch::Tensor out, int64_t grid)
{
	using namespace expert_static_two_tile;
	const int64_t rows = scratch[2].numel() / HIDDEN_DIM;
	const int64_t tokens = x.size(0);
	TORCH_CHECK(grid >= GRID && tokens <= MAX_TOKENS && tokens * 8 <= rows, "expert_static_two_tile: T <= 32, 8 T <= scratch rows, >= 132 SMs");
	TORCH_CHECK(scratch[0].numel() >= 8 + 2 * MAX_CTX && scratch[1].numel() >= 2 * rows * (W2_UNITS + HIDDEN_DIM), "expert_static_two_tile: scratch");
	Params params = {};
	params.scale_w13 = (const f32*)weights[0].data_ptr();
	params.scale_w2 = (const f32*)weights[1].data_ptr();
	params.norm_weight = (const __nv_bfloat16*)weights[2].data_ptr();
	params.w13 = (const u8*)weights[3].data_ptr();
	params.w2 = (const u8*)weights[4].data_ptr();
	params.x = (const __nv_bfloat16*)x.data_ptr();
	params.topk_ids = (const i32*)topk_ids.data_ptr();
	params.topk_w = (const f32*)topk_w.data_ptr();
	params.tokens = (i32)tokens;
	params.counters = (i32*)scratch[0].data_ptr();
	params.unit_squares = (u64*)scratch[1].data_ptr();
	params.route_out = params.unit_squares + rows * W2_UNITS;
	params.inter = (__nv_bfloat16*)scratch[2].data_ptr();
	params.out = (__nv_bfloat16*)out.data_ptr();
	const okc::LaunchSpec spec{ dim3(GRID), dim3(THREADS), SMEM_BYTES, at::cuda::getCurrentCUDAStream(), PDL_LAUNCH };
	OKC_CUDA_CHECK(okc::Launch<ExpertStaticTwoTileKernel>(spec, params));
}

'''
)
_EXPERT_DECLARATIONS = r'''// moe/nvfp4_expert_declarations.cpp
// Prototypes of the MoE torch bindings, the cpp_sources of each MoE extension. Each
// extension defines and exports its own: expert_stream_run, expert_wgmma_run,
// expert_static_run and expert_static_two_tile_run.

#include <torch/extension.h>

void expert_stream_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor scale_w13, torch::Tensor scale_w2, torch::Tensor norm_weight, torch::Tensor x,
	torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor inter, torch::Tensor z, torch::Tensor squares, torch::Tensor counters,
	torch::Tensor out, int64_t grid, bool exact, int64_t gemm1_loads, bool pdl);
void expert_wgmma_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor scale_w13, torch::Tensor scale_w2, torch::Tensor norm_weight,
	std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor out,
	int64_t local_start, int64_t grid, bool pdl);
void expert_static_two_tile_run(std::vector<torch::Tensor> weights, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids,
	torch::Tensor topk_w, torch::Tensor out, int64_t grid);
void expert_static_run(std::vector<torch::Tensor> weights, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids,
	torch::Tensor topk_w, torch::Tensor out, int64_t grid);

'''


def _torch_fallback(data, weights):
    """Any expert split but ep8's experts 0..31 (e.g. sharding "full"): the computation in plain PyTorch, straight from the
    weights as given (graph-safe: every local expert runs on every token, masked by its route weight)."""
    cfg = data["config"]
    x = data["hidden_states"].float()
    ids = data["topk_ids"].long()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(cfg["local_start"], cfg["local_start"] + cfg["local_count"]):
        route_weight = (data["topk_weights"] * (ids == e)).sum(-1)
        gate_up = x @ dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        inter = (
            torch.nn.functional.silu(gate_up[:, :_expert_layout_HIDDEN]) * gate_up[:, _expert_layout_HIDDEN:]
        )
        y = (inter @ dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T) * (
            1.0 + weights["post_norm_w"].float()
        )
        out += route_weight[:, None] * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
    return out.to(torch.bfloat16)


# Dispatch (ep8 experts 0..31 only; any other split runs _torch_fallback). Each boundary is where a kernel's form ends:
# - 1..16 tokens -> StaticOneTile: its builds read 2 or 4 rounds of 32 route ids.
# - 17..32 -> StaticTwoTile: one routing lane per token, four output CTAs per token of the 132. Both static kernels need
#   PRMT-exact scales and >= 132 SMs.
# - Other batches, in chunks of up to 384 tokens (the wgmma-stream kernel's tables): chunks of >= 64 tokens -> that kernel,
#   smaller ones (33..63 tokens, the tail of a larger batch) -> the stream kernel, which measured faster below 64. A tail
#   rides on the stream kernel because a second wgmma-stream launch re-reads nearly every expert's weights (385 tokens as
#   193 + 192 run at 0.72x the speed of 384 + 1).
# - Weights whose scale bytes rule out the PRMT scale build: every batch on the stream kernel's exact path (chunks of 512).
#   Weights whose scale span the packed wgmma-stream copy cannot hold, in any order of the intermediate units its search
#   finds: >= 33 tokens on the stream kernel's fast path (chunks of 512).
def prepare(weights):
    dev = weights["w13"].device
    grid = torch.cuda.get_device_properties(dev).multi_processor_count
    prmt_exact = _expert_layout_scales_prmt_exact(
        weights["w13_sf"][:_expert_layout_LOCAL_EXPERTS], weights["w2_sf"][:_expert_layout_LOCAL_EXPERTS]
    )
    wgmma_state = None
    # (more SMs than its fixup slots: >= 33 tokens run the stream kernel)
    if prmt_exact and grid < _expert_layout_WGMMA_FIXUP_SLOTS:
        # the K-permuted copies of W13 / W2 for the wgmma-stream kernel and its scratch; global scales, norm weight: the stream state's
        w13, w2 = _expert_layout_wgmma_weights(weights)
        # (a scale span the packed copy cannot hold, in any order of the units the search finds: no wgmma-stream kernel, >= 33 tokens run the stream kernel's fast build)
        w13, w2 = _expert_layout_wgmma_pack_scales(w13), _expert_layout_wgmma_pack_scales(w2)
        if w13 is not None and w2 is not None:
            wgmma_state = {"w13": w13, "w2": w2, "scratch": _expert_layout_wgmma_scratch(dev)}
    # the stream kernel runs chunks of < 64 tokens next to the wgmma-stream kernel; without it every chunk (<= 512)
    max_tokens = (
        _expert_layout_WGMMA_MIN_TOKENS - 1 if wgmma_state is not None else _expert_layout_STREAM_MAX_TOKENS
    )
    state = {
        "stream": _expert_layout_stream_state(weights, not prmt_exact, max_tokens),
        "wgmma": wgmma_state,
        # StaticOneTile and StaticTwoTile (1..32 tokens): their scratch; they read the stream state's units, scales and norm weight
        "static_scratch": _expert_layout_static_scratch(dev) if prmt_exact and grid >= 132 else None,
        # the weights as given, for _torch_fallback only
        "weights": {
            k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs", "post_norm_w")
        },
    }
    # StaticTwoTile bulk-copies the norm weight (an offset view gets an aligned copy)
    if state["stream"]["norm_weight"].data_ptr() & 15:
        state["stream"]["norm_weight"] = state["stream"]["norm_weight"].clone()
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    if cfg["local_start"] != 0 or cfg["local_count"] != _expert_layout_LOCAL_EXPERTS:
        return _torch_fallback(data, state["weights"])
    M = data["hidden_states"].shape[0]
    wgmma_state, stream_state = state["wgmma"], state["stream"]
    x = data["hidden_states"].contiguous()
    # every kernel reads x rows in aligned units of 16 B or more (an offset view gets an aligned copy)
    if x.data_ptr() & 15:
        x = x.clone()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    # the stream kernels' routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)
    if ids.data_ptr() & 15:
        ids = ids.clone()
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, _expert_layout_HIDDEN), dtype=torch.bfloat16, device=x.device)
    if M <= _expert_layout_STATIC_MAX_TOKENS and state["static_scratch"] is not None:
        launch = (
            _EXT["expert_static"].expert_static_run
            if M <= 16
            else _EXT["expert_static"].expert_static_two_tile_run
        )
        launch(
            [
                stream_state["w13_gs"],
                stream_state["w2_gs"],
                stream_state["norm_weight"],
                stream_state["w13"],
                stream_state["w2"],
            ],
            state["static_scratch"],
            x,
            ids,
            topk_weights,
            out,
            stream_state["grid"],
        )
        return out
    chunk_tokens = (
        _expert_layout_STREAM_MAX_TOKENS if wgmma_state is None else _expert_layout_WGMMA_MAX_TOKENS
    )
    for chunk_start in range(0, M, chunk_tokens):
        chunk_end = min(M, chunk_start + chunk_tokens)
        if wgmma_state is not None and chunk_end - chunk_start >= _expert_layout_WGMMA_MIN_TOKENS:
            _EXT["expert_wgmma"].expert_wgmma_run(
                wgmma_state["w13"],
                wgmma_state["w2"],
                stream_state["w13_gs"],
                stream_state["w2_gs"],
                stream_state["norm_weight"],
                wgmma_state["scratch"],
                x[chunk_start:chunk_end],
                ids[chunk_start:chunk_end],
                topk_weights[chunk_start:chunk_end],
                out[chunk_start:chunk_end],
                0,
                stream_state["grid"],
                False,
            )
        else:
            _EXT["expert_stream"].expert_stream_run(
                stream_state["w13"],
                stream_state["w2"],
                stream_state["w13_gs"],
                stream_state["w2_gs"],
                stream_state["norm_weight"],
                x[chunk_start:chunk_end],
                ids[chunk_start:chunk_end],
                topk_weights[chunk_start:chunk_end],
                stream_state["inter"],
                stream_state["expert_rows"],
                stream_state["sum_squares"],
                stream_state["counters"],
                out[chunk_start:chunk_end],
                stream_state["grid"],
                bool(stream_state["exact"]),
                _expert_layout_stream_gemm1_loads(chunk_end - chunk_start),
                False,
            )
    return out


# Every native extension, built at import (concurrently), so prepare() never compiles: stream (33..63 tokens + exact
# fallback), wgmma-stream (>= 64 tokens), static one-tile (StaticOneTile and StaticTwoTile, 1..32 tokens).
_EXT = _extension_build_all(
    "muse_moe_w4a16",
    {
        "expert_stream": lambda name: _extension_build(
            name, _EXPERT_DECLARATIONS, _EXPERT_STREAM_SOURCE, ["expert_stream_run"]
        ),
        "expert_wgmma": lambda name: _extension_build(
            name,
            _EXPERT_DECLARATIONS,
            _EXPERT_WGMMA_SOURCE,
            ["expert_wgmma_run"],
        ),
        "expert_static": lambda name: _extension_build(
            name,
            _EXPERT_DECLARATIONS,
            _EXPERT_STATIC_SOURCE,
            ["expert_static_run", "expert_static_two_tile_run"],
        ),
    },
)
####