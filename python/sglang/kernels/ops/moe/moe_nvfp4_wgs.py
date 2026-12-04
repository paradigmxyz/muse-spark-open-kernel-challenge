"""NVFP4 MoE experts on Hopper in one persistent kernel per launch (``gemm`` source: ``moe/nvfp4_wgs_moe.cuh``).

The kernel runs the routing, both expert GEMMs with SiLU, the post-expert RMSNorm and the top-k weighted sum for up
to ``CHUNK_TOKENS`` tokens per launch, and returns this rank's partial MoE output. It reads the experts in its own
layout, which ``prepare_nvfp4_wgs_weights`` writes from the checkpoint's NVFP4 tensors (a lossless permutation of
the codes and scales, the same size as the input), so it stands in for Marlin's repack rather than adding a copy.

Derived from vjeux/okc-2026 (commit f35a41e, Apache-2.0), with changes by the Open Kernel Challenge team pegasus1134.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.moe.moe_nvfp4_prefill import (
    LOCAL_EXPERTS as PREFILL_LOCAL_EXPERTS,
    PREFILL_MIN_TOKENS,
    disable_nvfp4_prefill,
    moe_nvfp4_prefill,
    nvfp4_prefill_ready,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096  # the kernel's MoE width and expert intermediate size (compiled in)
TOP_K = 8
CHUNK_TOKENS = 384  # tokens per launch (muse_wgs::MMAX)
# Workspace sizes, mirroring the kernel's EMAX, WGS_FIXF and an upper bound of WGS_XROWS (the launcher checks them).
_EMAX = CHUNK_TOKENS * TOP_K
_WGS_SLOTS = 160
_WGS_FIXW = 6144
_WGS_FIXF = 2 * _WGS_SLOTS * 4 * _WGS_FIXW + 2 * _WGS_SLOTS * 4 + 136 * 16
_WGS_XROWS = _EMAX + 8 * (32 + _EMAX // 32 + 8)

# torch's extension builds compiled these kernels with these flags; keep the same device code.
_TORCH_CUDA_FLAGS = [
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
    "-lineinfo",
]
# Variants by tokens per launch: <= 32 (<= 4 n-tiles per job), 33..128, >= 129 (one job per expert up to 96 tokens);
# exactly 256 tokens: the heavy build's streamed final (own scratch). The header documents the MUSE_WGS_* macros.
_MAIN = ("-DMUSE_WGS_PUBLISHER=1", "-DMUSE_WGS_OPTIONAL_FIXUP_FENCE=1", "-DMUSE_WGS_SHARED_FULL_BARRIER=1")
_VARIANTS: Dict[str, Tuple[str, ...]] = {
    "m32": ("-DMUSE_WGS_MAX_NTILES=4", "-DMUSE_WGS_FUSED_PHASES=1", "-DMUSE_WGS_UNBOUNDED_POLLS=1"),
    "main": _MAIN,
    "heavy": (*_MAIN, "-DMUSE_WGS_JOB_TOKENS=96", "-DMUSE_WGS_SETMAXNREG=1", "-DMUSE_WGS_X_HALVES=1",
              "-DMUSE_WGS_X_SLOTS=4", "-DMUSE_WGS_PHASE_A_PAD=128"),
}
_VARIANTS["heavy_s2"] = (*_VARIANTS["heavy"], "-DMUSE_WGS_STREAMED_FINAL=1")
# Launch flags (the launcher's `flags`): the 33..128 build sets switch bit 22 (the last 8 CTAs at the grid barrier skip
# the final pass's dry iteration); bit 24 selects the streamed final of the heavy_s2 build.
_FLAGS = {"m32": 0, "main": 4 << 20, "heavy": 0, "heavy_s2": 1 << 24}
M32_MAX_TOKENS = 32
HEAVY_MIN_TOKENS = 129
# Eager calls (prefill, graph warmups) launch on routes sorted by expert, one per launch row (_moe_by_expert); full
# top-k rows run only in captured graphs, on real routing (a warmup's dummy batch routes every token alike).
_BY_EXPERT_BLOCK_TOKENS = 8192  # tokens sorted together (bounds the FP32 accumulator)
_BY_EXPERT_GROUP_ROUTES = 8 * CHUNK_TOKENS  # sorted routes gathered and accumulated per step


_DEFAULT_EPS = 1e-8


@cache_once
def _jit_module(variant: str, eps: float = _DEFAULT_EPS) -> Module:
    # The post-expert RMSNorm epsilon is compiled in (MUSE_WGS_POST_EPS, 1e-8 by default).
    eps_flags = [] if eps == _DEFAULT_EPS else [f"-DMUSE_WGS_POST_EPS={float(eps)!r}f"]
    return load_jit(
        "moe_nvfp4_wgs",
        variant,
        *([f"eps{float(eps)!r}"] if eps_flags else []),
        cuda_files=["moe/nvfp4_wgs_moe.cuh"],
        cuda_wrappers=[("run", "moe_nvfp4_wgs_run")],
        extra_cuda_cflags=[*_TORCH_CUDA_FLAGS, *_VARIANTS[variant], *eps_flags],
    )


def build_nvfp4_wgs_modules(eps: float = _DEFAULT_EPS) -> None:
    """Compile every variant now (they are independent builds, so in parallel)."""
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(_VARIANTS)) as pool:
        for f in [pool.submit(_jit_module, v, eps) for v in _VARIANTS]:
            f.result()


def _variant(num_tokens: int, s2: bool = True) -> str:
    if num_tokens <= M32_MAX_TOKENS:
        return "m32"
    if num_tokens == 256 and s2:
        return "heavy_s2"
    if num_tokens >= HEAVY_MIN_TOKENS:
        return "heavy"
    return "main"


@cache_once
def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def scales_support_nvfp4_wgs(*scales: torch.Tensor) -> bool:
    """The kernel decodes E4M3 block scales with byte permutes, which is exact only for positive normal values."""
    for s in scales:
        b = s.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


# Startup-summary tally: layers on each path, layers with rewritten scales, (negative, zero, subnormal) blocks.
WGS_LAYER_STATS = {"wgs": 0, "stock": 0, "rewritten": 0, "blocks": [0, 0, 0]}


def normalize_nvfp4_block_scales(*pairs: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[int, int, int] | None:
    """Rewrite the E4M3 block scales of (uint8 codes [..., K/2], scales [..., K/16]) pairs in place to what Marlin
    computes with them in BF16: a negative scale loses its sign (nvfp4_marlin_process_scales), and a zero or
    subnormal block becomes zero codes under the smallest normal scale (Marlin's BF16 scale decode reads a subnormal
    scale as 2^-112 of its value, so every product of such a block underflows to zero). Returns the (negative,
    zero, subnormal) block counts, or None, changing nothing, on a NaN scale or another layout."""
    for w, s in pairs:
        b = s.view(torch.uint8)
        if not (w.element_size() == 1 and w.is_contiguous() and s.is_contiguous() and w.numel() == 8 * b.numel()):
            return None
        if bool(((b & 0x7F) == 0x7F).any()):
            return None
    counts = [0, 0, 0]
    for w, s in pairs:
        flat_s = s.view(torch.uint8).view(-1)
        counts[0] += int((flat_s >= 0x80).sum())
        flat_s.bitwise_and_(0x7F)
        counts[2] += int(((flat_s > 0) & (flat_s < 0x08)).sum())
        zero = (flat_s < 0x08).nonzero().squeeze(1)
        if zero.numel():
            w.view(torch.uint8).view(-1, 8)[zero] = 0
            flat_s[zero] = 0x08
        counts[1] += zero.numel()
    return counts[0], counts[1] - counts[2], counts[2]


def supports_nvfp4_wgs(hidden_size: int, intermediate_size: int, top_k: int) -> bool:
    return _is_sm90() and hidden_size == HIDDEN and intermediate_size == HIDDEN and top_k == TOP_K


# ------------------------------------------------------------------------------------------------- weight layout
def _decode_columns() -> Dict[Tuple[int, int, int], int]:
    """(register, upper half, code bit) -> the 32-bit column the packer XORs in for that set bit.

    The kernel decodes a word q into the four bf16x2 registers of one MMA k-step with u = rotl(q, 10);
    r0 = (q ^ q << 8) & M, r1 = (q << 4) & M, r2 = u & M, r3 = (u << 4) & M (M = 0x81C081C0), which puts code bit
    b of register R's half `up` at bit (6, 7, 8, 15)[b] + 16 up. The columns are that bit matrix's inverse."""
    mask, full = 0x81C081C0, 0xFFFFFFFF

    def dec(q):
        u = ((q << 10) | (q >> 22)) & full
        return [(q ^ (q << 8)) & mask, (q << 4) & mask, u & mask, (u << 4) & mask]

    rows = [0] * 32
    for j in range(32):
        r = dec(1 << j)
        for t in range(32):
            if (r[t >> 3] >> ((6, 7, 8, 15)[t & 3] + 16 * ((t >> 2) & 1))) & 1:
                rows[t] |= 1 << j
    a, inv = rows[:], [1 << t for t in range(32)]
    for c in range(32):  # Gauss-Jordan over GF(2)
        piv = next(t for t in range(c, 32) if (a[t] >> c) & 1)
        a[c], a[piv], inv[c], inv[piv] = a[piv], a[c], inv[piv], inv[c]
        for t in range(32):
            if t != c and (a[t] >> c) & 1:
                a[t] ^= a[c]
                inv[t] ^= inv[c]
    cols = {}
    for t in range(32):
        reg, up, b = t >> 3, (t >> 2) & 1, t & 3
        col = sum(1 << j for j in range(32) if (inv[j] >> t) & 1)
        want = [0, 0, 0, 0]
        want[reg] = 1 << ((6, 7, 8, 15)[b] + 16 * up)
        assert dec(col) == want, (reg, up, b)
        cols[(reg, up, b)] = col
    return cols


_DECODE_COLUMNS = _decode_columns()


def _pack_codes(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """One expert's packed E2M1 codes (uint8 [R0, K/2], two per byte, low nibble first) in `rows` order -> int32
    words [rb][w][c][g][t][s]. Inside each 64-K group c, k16 step s / lane t / register (h, q) / half e hold
    k = 64c + 16t + 4s + 2q + e, so lane t sees one 16-element block, and one scale, across the group's 4 steps."""
    c = codes.index_select(0, rows)
    num_rows = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(num_rows, -1)  # [R, K]
    n = nib.view(num_rows // 16, 2, 8, 8, 8, 4, 4, 2, 2)  # rb, h, g, w, c, t, s, q, e
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word ^= ((code >> b) & 1) * _DECODE_COLUMNS[(reg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _wgs_rows_a(rows_a: torch.Tensor) -> torch.Tensor:
    """Gate/up row order of the w13 layout: the gate/up epilogue stores intermediate pi(c) at slot c, where the
    down GEMM's permuted K order expects it (pi keeps element pairs together)."""
    inter = rows_a.numel() // 2
    c = torch.arange(inter, device=rows_a.device)
    p = (c & 63) >> 1
    pi = (c & ~63) | ((((p & 3) << 3) | (p >> 2)) << 1) | (c & 1)
    nat = rows_a.view(-1, 2, 8)[:, 0, :].reshape(-1)
    gate = nat[pi]
    return torch.stack((gate.view(-1, 8), inter + gate.view(-1, 8)), 1).reshape(-1)


def _wgs_expert(codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """One expert -> uint8 [256-row unit][stage (16)][warpgroup (4)][8 KB codes + 1 KB scales]."""
    words = _pack_codes(codes, rows)
    num_rows = rows.numel()
    nb, nub = num_rows // 16, num_rows // 256
    w = words.view(nb, 8, 8, 8, 4, 4)  # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)  # rb16, k16 step, lane
    w = w.view(nub, 4, 4, 16, 4, 4, 32)  # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()  # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = scales.view(torch.uint8).index_select(0, rows)  # [R, K/16]
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)  # ub, q, warp, h, g, st, grp, j
    s = s.permute(0, 5, 1, 2, 4, 7, 6, 3).contiguous().view(nub, 16, 4, 1024)  # ub, st, q, warp, g, t, grp, h
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def nvfp4_wgs_expert_bytes(rows: int, k: int) -> int:
    return rows * k // 2 + rows * k // 16


def prepare_nvfp4_wgs_weights(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    out_w13: torch.Tensor | None = None,
    out_w2: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The kernel's layout of NVFP4 experts: w13 uint8 [E, 2I, H/2] (gate rows, then up rows) with E4M3 scales
    [E, 2I, H/16], and w2 uint8 [E, H, I/2] with scales [E, H, I/16] -> (uint8 [E, bytes13], uint8 [E, bytes2]).

    Each expert is converted on its own, so the temporaries stay a few hundred MB; ``out_*`` may be preallocated
    (for example, views of storage being freed)."""
    num_experts = w13.shape[0]
    inter = w13.shape[1] // 2
    hidden = w2.shape[1]
    dev = w13.device
    rb = torch.arange(inter // 8, device=dev)
    g = torch.arange(8, device=dev)
    rows_a = torch.stack((8 * rb[:, None] + g[None, :], inter + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rows_a = _wgs_rows_a(rows_a)
    rows_b = torch.arange(hidden, device=dev)
    if out_w13 is None:
        out_w13 = torch.empty((num_experts, nvfp4_wgs_expert_bytes(2 * inter, hidden)), dtype=torch.uint8, device=dev)
    if out_w2 is None:
        out_w2 = torch.empty((num_experts, nvfp4_wgs_expert_bytes(hidden, inter)), dtype=torch.uint8, device=dev)
    for e in range(num_experts):
        out_w13[e].copy_(_wgs_expert(w13[e], w13_scale[e], rows_a))
        out_w2[e].copy_(_wgs_expert(w2[e], w2_scale[e], rows_b))
    return out_w13, out_w2


@cache_once
def _scale_lut(device_index: int) -> torch.Tensor:
    """E4M3 byte -> bf16x2 of (value * 2^64): the kernel's table-decode path (the variants here decode in registers)."""
    dev = torch.device("cuda", device_index)
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    return (lut | (lut << 16)).to(torch.int32).contiguous()


# --------------------------------------------------------------------------------------------------- workspace
def _scratch(dev: torch.device):
    return [
        torch.zeros(8 + 1024 + _EMAX, dtype=torch.int32, device=dev),
        torch.zeros(_EMAX + _EMAX * HIDDEN + _WGS_FIXF, dtype=torch.float32, device=dev),
        torch.zeros((_EMAX + 2 * _WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev),
    ]


@cache_once
def _workspace(device_index: int):
    """Launch state the kernel resets itself between launches: one set for every path, one for the streamed final.

    Launches must be serialized on one stream (layers run in order, so one workspace serves them all)."""
    dev = torch.device("cuda", device_index)
    s2 = _scratch(dev)
    s2[1][_EMAX:_EMAX + _EMAX * HIDDEN].fill_(float("nan"))
    return _scratch(dev), s2


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def moe_nvfp4_wgs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    post_norm_weight: torch.Tensor,
    local_start: int,
    num_local: int,
    out: torch.Tensor | None = None,
    eps: float = _DEFAULT_EPS,
    grouped_gemm: bool = False,
) -> torch.Tensor:
    """This rank's MoE output [M, H] BF16: sum over its routes of topk_weight * rmsnorm(expert(x) * w).

    ``topk_ids`` are global expert ids [M, 8] (int32); routes outside [local_start, local_start + num_local) are
    skipped. ``w13`` / ``w2`` come from ``prepare_nvfp4_wgs_weights``; the global scales are FP32 [E] and
    ``post_norm_weight`` is the post-expert RMSNorm's effective weight w (BF16 [H], applied before the
    normalization, in FP32) and ``eps`` its epsilon. With ``grouped_gemm``, an eager batch of PREFILL_MIN_TOKENS or
    more runs on moe_nvfp4_prefill (the prefill graph's eager break, on served batches)."""
    num_tokens = hidden_states.shape[0]
    dev = hidden_states.device
    if out is None:
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    if num_tokens == 0:
        return out
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    tw = topk_weights.to(torch.float32).contiguous()

    def launch(x_, ids_, tw_, out_, s2=True):
        scratch, scratch_s2 = _workspace(index)
        lut = _scale_lut(index)
        grid = _num_sms(index)
        for m0 in range(0, x_.shape[0], CHUNK_TOKENS):
            m1 = min(x_.shape[0], m0 + CHUNK_TOKENS)
            variant = _variant(m1 - m0, s2)
            ws = scratch_s2 if variant == "heavy_s2" else scratch
            _jit_module(variant, eps).run(
                w13, w2, w13_global_scale, w2_global_scale, lut, post_norm_weight,
                ws[0], ws[1], ws[2],
                x_[m0:m1], ids_[m0:m1], tw_[m0:m1], out_[m0:m1],
                local_start, num_local, grid, _FLAGS[variant],
            )

    eager = not torch.cuda.is_current_stream_capturing()
    if eager and grouped_gemm and num_tokens >= PREFILL_MIN_TOKENS and _prefill_ok(dev, num_local, eps):
        try:
            return moe_nvfp4_prefill(
                x, ids, tw, w13, w2, w13_global_scale, w2_global_scale, post_norm_weight, local_start, out
            )
        except Exception as exc:  # noqa: BLE001 - e.g. out of memory: this call and later ones take the sorted path
            disable_nvfp4_prefill(dev, exc)
    if eager:
        _moe_by_expert(x, ids, tw, out, local_start, num_local, launch)
    else:
        launch(x, ids, tw, out)
    return out


def _prefill_ok(dev: torch.device, num_local: int, eps: float) -> bool:
    """moe_nvfp4_prefill takes 32 local experts and eps 1e-8, once its self-test passed on this device."""
    return num_local == PREFILL_LOCAL_EXPERTS and eps == _DEFAULT_EPS and nvfp4_prefill_ready(dev)


def _moe_by_expert(x, ids, tw, out, local_start: int, num_local: int, launch) -> None:
    """``out`` for an eager batch from launches on this rank's routes sorted by expert.

    A launch of CHUNK_TOKENS tokens routes to nearly every local expert, so a long prefill would stream each
    expert's weights once per chunk. Here each launch row is one route (the other top-k slots are skipped as
    non-local), and sorting the routes by expert lets a launch read only one or two experts. Every route's
    weighted, normalized expert output (BF16, like Marlin's per-route outputs) is then summed into its token in
    FP32 and rounded once to BF16."""
    dev = x.device
    for b0 in range(0, x.shape[0], _BY_EXPERT_BLOCK_TOKENS):
        b1 = min(x.shape[0], b0 + _BY_EXPERT_BLOCK_TOKENS)
        block_ids = ids[b0:b1].reshape(-1)
        local = block_ids.to(torch.int64) - local_start
        is_local = (local >= 0) & (local < num_local)
        order = torch.sort(torch.where(is_local, local, num_local), stable=True).indices
        num_routes = int(is_local.sum())  # host sync: the launch count (eager calls only)
        acc = torch.zeros((b1 - b0, HIDDEN), dtype=torch.float32, device=dev)
        for r0 in range(0, num_routes, _BY_EXPERT_GROUP_ROUTES):
            route = order[r0:min(num_routes, r0 + _BY_EXPERT_GROUP_ROUTES)]
            token = torch.div(route, TOP_K, rounding_mode="floor")
            route_ids = torch.full((route.numel(), TOP_K), -1, dtype=torch.int32, device=dev)
            route_ids[:, 0] = block_ids[route]
            route_tw = torch.zeros((route.numel(), TOP_K), dtype=torch.float32, device=dev)
            route_tw[:, 0] = tw[b0:b1].reshape(-1)[route]
            route_out = torch.empty((route.numel(), HIDDEN), dtype=torch.bfloat16, device=dev)
            # The S2 build is tuned to 256 tokens spread over the experts; sorted routes use the plain builds.
            launch(x[b0:b1].index_select(0, token), route_ids, route_tw, route_out, s2=False)
            acc.index_add_(0, token, route_out.float())
        out[b0:b1].copy_(acc)
