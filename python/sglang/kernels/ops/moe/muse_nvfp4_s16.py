"""Muse Spark routed experts on Hopper over NVFP4 weights in the S16 layout.

S16 is the one resident layout of the expert weights (it replaces Marlin's): per expert matrix a uint8
tensor ``[rows / 16][K / 256][2304]``. For every 16-row strip and 256-wide K stage, one 2304 B piece
holds 2048 B of E2M1 codes followed by the 256 FP8 E4M3 block scales of the piece (values unchanged).

Within a piece, byte ``grp * 512 + lane * 16 + j * 4`` is the 32-bit word of lane ``lane = 4 g + t``
for k16 step ``4 grp + j``: rows g and g + 8 (h), k halves q and column pairs e of that step, with
code bit b of register ``R = h + 2 q``, half e at bit ``(base_b + 16 e + d_R) % 32`` (``_DQ7_SHIFTS``).
K is permuted inside each stage (``_stage_kperm``) so that lane t's columns of step j use scale block
``4 t + j``; the scales are stored ``[g][t][j][h]``. Gate/up matrices pair each strip's 8 gate rows with
the matching 8 up rows (``gated_row_order``). Global scales are kept separately.
"""

from __future__ import annotations

import concurrent.futures
import functools

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.moe.muse_nvfp4_s16_prefill import (
    muse_nvfp4_s16_prefill_moe as _prefill_moe,
)
from sglang.kernels.ops.moe.muse_nvfp4_s16_prefill import prepare_s16_prefill

MAX_TOKENS_PER_LAUNCH = 384
TOP_K = 8
_HIDDEN = 4096
_STAGE_K = 256
_PIECE_BYTES = 2304

# Source of the kernel, relative to kernels/jit/csrc (tests may point it at a copy).
CUDA_FILE = "moe/muse_nvfp4_s16.cuh"

_COMMON_DEFINES = ("-DOKC_NS=3", "-DOKC_FNST=4", "-DOKC_DQ7=1")
# Skinny mma.sync builds (OKC_MSRC=2) up to 16 tokens; RS-wgmma stream-K builds (OKC_MSRC=0) above.
_SKINNY = ("-DOKC_MSRC=2", "-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0", "-DOKC_FAST1=2",
           "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_FINPF=1")
_WGS = ("-DOKC_MSRC=0", "-DOKC_NSF=3", "-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")
# (max tokens, build name, defines), smallest first.
_BUILDS = (
    (8, "skinny8", _SKINNY + ("-DOKC_NSF=3", "-DOKC_WSBLK=3", "-DOKC_TINY2FIX=1")),
    (16, "skinny16", _SKINNY + ("-DOKC_SPLIT=1", "-DOKC_NSF=2", "-DOKC_WSBLK=4")),
    (32, "wgs32", _WGS + ("-DOKC_B4FIN=1",)),
    (MAX_TOKENS_PER_LAUNCH, "wgs", _WGS),
)


def _dq7_shifts() -> torch.Tensor:
    """int64 [4 registers R][2 halves e][4 code bits b] -> bit of the 32-bit word."""
    pos = torch.empty(4, 2, 4, dtype=torch.int64)
    for r in range(4):
        for e in range(2):
            for b, base in enumerate((6, 7, 8, 15)):
                d = (0, 28, 22, 18 if b == 2 else 26)[r]
                pos[r, e, b] = (base + 16 * e + d) % 32
    return pos


_DQ7_SHIFTS = _dq7_shifts()


@functools.cache
def _stage_kperm() -> torch.Tensor:
    """Stage position p = 16 (4 grp + j) + 8 q + 2 t + e -> column 16 (4 t + j) + 4 grp + (2 q + e)."""
    p = torch.arange(_STAGE_K)
    s, c = p >> 4, p & 15
    t, i = (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    return 16 * (4 * t + (s & 3)) + 4 * (s >> 2) + i


def gated_row_order(inter: int) -> torch.Tensor:
    """S16 row -> row of the stacked [gate; up] matrix: strip r16, lane g holds column
    ``256 (P // 256) + _stage_kperm()[P % 256]`` with P = 8 r16 + g, so the SwiGLU output lands
    where the down projection's permuted K reads it."""
    pos = torch.arange(inter)
    cols = (pos // _STAGE_K) * _STAGE_K + _stage_kperm()[pos % _STAGE_K]
    return torch.stack((cols.view(-1, 8), inter + cols.view(-1, 8)), 1).reshape(-1)


def pack_s16(codes: torch.Tensor, scales: torch.Tensor, row_order: torch.Tensor | None = None) -> torch.Tensor:
    """One matrix: codes uint8 [R, K/2] (low nibble = even k), scales fp8 [R, K/16] -> uint8 [R/16, K/256, 2304]."""
    rows, k = codes.shape[0], codes.shape[1] * 2
    assert rows % 16 == 0 and k % _STAGE_K == 0 and scales.shape == (rows, k // 16)
    dev = codes.device
    c8, s8 = codes.view(torch.uint8), scales.view(torch.uint8)
    if row_order is not None:
        c8, s8 = c8.index_select(0, row_order.to(dev)), s8.index_select(0, row_order.to(dev))
    nb, nst = rows // 16, k // _STAGE_K
    nib = torch.stack((c8 & 0xF, c8 >> 4), -1).view(rows, nst, _STAGE_K).index_select(2, _stage_kperm().to(dev))
    n = nib.view(nb, 2, 8, nst, 4, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 6, 1, 8)  # nb, st, grp, g, t, j, q, h, e
    n = n.reshape(nb, nst, 4, 8, 4, 4, 8)  # last: (h + 2 q) * 2 + e
    # one (nibble slot, bit) at a time: word-sized int64 temporaries, not a 64-bit tensor per code bit (GiBs at load)
    word = torch.zeros(n.shape[:-1], dtype=torch.int64, device=dev)
    for i, shift in enumerate(_DQ7_SHIFTS.view(32).tolist()):
        word |= ((n[..., i // 4].to(torch.int64) >> (i % 4)) & 1) << shift
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    code_bytes = word.contiguous().view(torch.uint8).view(nb, nst, 2048)
    s = s8.view(nb, 2, 8, nst, 4, 4).permute(0, 3, 2, 4, 5, 1).reshape(nb, nst, 256)  # nb, st, g, t, j, h
    return torch.cat((code_bytes, s), dim=2).contiguous()


def empty_experts_s16(codes: torch.Tensor) -> torch.Tensor:
    """The uninitialized S16 tensor for [E, R, K/2] codes: uint8 [E, R/16, K/256, 2304]."""
    return torch.empty((codes.shape[0], codes.shape[1] // 16, codes.shape[2] * 2 // _STAGE_K, _PIECE_BYTES),
                       dtype=torch.uint8, device=codes.device)


def pack_experts_s16(codes: torch.Tensor, scales: torch.Tensor, *, gated: bool, out: torch.Tensor | None = None
                     ) -> torch.Tensor:
    """[E, R, K/2] codes and [E, R, K/16] scales -> [E, R/16, K/256, 2304] (into ``out`` if given), one expert at a
    time."""
    order = gated_row_order(codes.shape[1] // 2) if gated else None
    if out is None:
        out = empty_experts_s16(codes)
    for e in range(codes.shape[0]):
        out[e] = pack_s16(codes[e], scales[e], order)
    return out


def _scale_lut(device: torch.device) -> torch.Tensor:
    """int32 [256]: FP8 E4M3 byte -> BF16x2 of its value * 2^64 (the kernel's scale decode)."""
    v = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8).view(torch.float8_e4m3fn).float()
    bits = (v * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    return (bits | (bits << 16)).contiguous()


def marlin_scale_bytes(scales: torch.Tensor) -> torch.Tensor:
    """E4M3 block scales as stock's Marlin decodes them: its packing drops the sign, and a subnormal (0x01-0x07)
    comes out 2^112 too small (sglang issue #48906): every BF16 weight product of it rounds to zero. NaN is refused."""
    b = scales.view(torch.uint8) & 0x7F
    if bool((b == 0x7F).any()):
        raise ValueError("NaN block scale")
    return b.masked_fill(b < 0x08, 0)


def scales_prmt_exact(*scales: torch.Tensor) -> bool:
    """Whether every block-scale byte is in [0x08, 0x7E], where the PRMT scale decode is exact
    (other weights use the shared-memory LUT decode)."""
    return all(not bool(((s.view(torch.uint8) < 0x08) | (s.view(torch.uint8) > 0x7E)).any()) for s in scales)


@cache_once
def _module(build: str, prmt_scales: bool):
    defines = dict((name, d) for _, name, d in _BUILDS)[build]
    flags = list(_COMMON_DEFINES) + list(defines) + (["-DOKC_PRMTSC=1"] if prmt_scales else [])
    return load_jit(
        "muse_nvfp4_s16_moe",
        build,
        int(prmt_scales),
        cuda_files=[CUDA_FILE],
        cuda_wrappers=[("run", "sglang::MuseNvfp4S16Moe::run")],
        extra_cuda_cflags=flags,
    )


def _build_for(num_tokens: int) -> str:
    for max_tokens, name, _ in _BUILDS:
        if num_tokens <= max_tokens:
            return name
    raise ValueError(num_tokens)


class MoeWorkspace:
    """Per-device scratch shared by every MoE layer (calls run one at a time on a stream).

    The kernel restores its counters and flags at exit, so the buffers are initialized once here.
    """

    _per_device: dict[torch.device, "MoeWorkspace"] = {}

    def __init__(self, device: torch.device):
        emax = MAX_TOKENS_PER_LAUNCH * TOP_K
        # Upper bounds of the kernel's JMAX / WGS_FIXF / WGS_XROWS (checked again in the C++ wrapper).
        wgs_fix_floats = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
        wgs_xrows = emax + 8 * (32 + emax // 32 + 8)
        self.i32 = torch.zeros(8 + 1024 + emax + 4096, dtype=torch.int32, device=device)
        self.f32 = torch.zeros(emax + emax * _HIDDEN + wgs_fix_floats, dtype=torch.float32, device=device)
        self.bf16 = torch.zeros((emax + 2 * wgs_xrows) * _HIDDEN, dtype=torch.bfloat16, device=device)
        # The skinny builds hand intermediate rows [128, 256) from phase A to phase B through
        # data flags: 0xFFFF means not written yet, and each launch restores it before exiting.
        self.bf16[128 * _HIDDEN : 256 * _HIDDEN].view(torch.int16).fill_(-1)
        self.lut = _scale_lut(device)

    @classmethod
    def get(cls, device: torch.device) -> "MoeWorkspace":
        if device not in cls._per_device:
            cls._per_device[device] = cls(device)
        return cls._per_device[device]


def prepare_s16_moe(device: torch.device, prmt_scales: bool) -> None:
    """Allocate the workspace and compile the builds at load time, before KV-cache sizing and graph capture."""
    MoeWorkspace.get(device)
    # The builds are independent nvcc runs: compile them concurrently (cold: 23 s instead of 78 s on H200).
    with concurrent.futures.ThreadPoolExecutor(len(_BUILDS)) as pool:
        list(pool.map(lambda build: _module(build[1], prmt_scales), _BUILDS))
    prepare_s16_prefill(device, prmt_scales)


_SELF_TESTED: set[bool] = set()  # scale modes whose builds have run once
# One token count per build (_BUILDS), then the grouped prefill kernel.
_SELF_TEST_TOKENS = (1, 12, 24, 48, MAX_TOKENS_PER_LAUNCH + 1)


def self_test_s16_moe(w13_s16, w2_s16, gs13, gs2, prmt_scales: bool, prefill_tokens: int = 0) -> None:
    """Run every build of this scale mode once on packed experts, before the caller frees the checkpoint tensors,
    and the largest prefill chunk once (its workspace is freed again before KV sizing: an OOM shows here).
    Raises on a build, launch or host-check error and on a non-finite output."""
    if prmt_scales in _SELF_TESTED:
        return
    torch.cuda.empty_cache()  # the packing temporaries go back before the prefill chunk's scratch is taken
    device, num_local = w13_s16.device, w13_s16.shape[0]
    gen = torch.Generator().manual_seed(0)
    post_norm_weight = torch.ones(_HIDDEN, dtype=torch.bfloat16, device=device)
    for m in _SELF_TEST_TOKENS + ((prefill_tokens,) if prefill_tokens > _SELF_TEST_TOKENS[-1] else ()):
        x = torch.randn(m, _HIDDEN, generator=gen).to(device=device, dtype=torch.bfloat16)
        # Distinct experts per token out of twice the local ones: about half of the routes are another rank's.
        ids = torch.rand(m, 2 * max(num_local, TOP_K), generator=gen).argsort(dim=1)[:, :TOP_K].to(device)
        weights = torch.rand(m, TOP_K, generator=gen).to(device)
        out = muse_nvfp4_s16_moe(x, ids, weights, w13_s16, w2_s16, gs13, gs2, post_norm_weight,
                                 local_expert_offset=0, prmt_scales=prmt_scales)
        torch.cuda.synchronize(device)
        if out.shape != x.shape or not bool(torch.isfinite(out.float()).all()):
            raise RuntimeError(f"S16 MoE self-test at {m} tokens: non-finite output")
    _SELF_TESTED.add(prmt_scales)
    # The prefill pass took its scratch from the caching allocator; hand it back before KV-cache sizing.
    torch.cuda.empty_cache()


def release_s16_moe(device: torch.device) -> None:
    """Drop the workspace of a device that will not run the S16 kernel after all."""
    MoeWorkspace._per_device.pop(device, None)


def kernel_ids_agree(w13_s16, w2_s16, gs13, gs2, prmt_scales: bool) -> bool:
    """Exact check that each decode build applies the offset it is handed: with offset F and E local experts, a
    token routed only to expert F - 1 or F + E gets a zero row, one routed to F or F + E - 1 a non-zero finite row."""
    device, num_local = w13_s16.device, w13_s16.shape[0]
    ones = torch.ones(48, _HIDDEN, dtype=torch.bfloat16, device=device)
    ids = torch.arange(TOP_K, device=device).repeat(48, 1)  # experts 1..7 are below every offset used
    probes = torch.tensor([-1, 0, num_local - 1, num_local], device=device).repeat(12)
    local = torch.tensor([False, True, True, False], device=device).repeat(12)
    for m in (4, 12, 24, 48):  # one token count per decode build, each with its own offset
        ids[:, 0] = probes + 16 + m
        rows = muse_nvfp4_s16_moe(ones[:m], ids[:m], ones[:m, :TOP_K].float(), w13_s16, w2_s16, gs13, gs2, ones[0],
                                  local_expert_offset=16 + m, prmt_scales=prmt_scales, kernel_ids=True).float().abs().sum(1)
        if not (bool(torch.isfinite(rows).all()) and torch.equal(rows > 0, local[:m])):
            return False
    return True


def _decode_moe(x, local_ids, weights, w13_s16, w2_s16, gs13, gs2, post_norm_weight, prmt_scales, out, offset, pdl):
    """The fused decode kernel, in launches of up to MAX_TOKENS_PER_LAUNCH tokens."""
    ws = MoeWorkspace.get(x.device)
    for start in range(0, x.shape[0], MAX_TOKENS_PER_LAUNCH):
        stop = min(start + MAX_TOKENS_PER_LAUNCH, x.shape[0])
        _module(_build_for(stop - start), prmt_scales).run(
            w13_s16, w2_s16, gs13, gs2, ws.lut, post_norm_weight, ws.i32, ws.f32, ws.bf16,
            x[start:stop], local_ids[start:stop], weights[start:stop], out[start:stop],
            w13_s16.shape[0], offset, pdl,
        )
    return out


def muse_nvfp4_s16_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_s16: torch.Tensor,
    w2_s16: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    post_norm_weight: torch.Tensor,
    *,
    local_expert_offset: int,
    prmt_scales: bool,
    kernel_ids: bool = False,
    pdl: bool = False,
) -> torch.Tensor:
    """Routed experts of the local ranks' experts with the post-expert norm and the weighted sum.

    ``x`` BF16 [M, 4096] after the pre-expert norm; ``topk_ids`` [M, 8] global expert ids;
    ``topk_weights`` FP32 [M, 8]; ``w13_s16`` [E, 512, 16, 2304] (gated rows); ``w2_s16``
    [E, 256, 16, 2304]; global scales FP32 [E]; ``post_norm_weight`` BF16 [4096], the effective
    (1 + w) gain. Returns BF16 [M, 4096].
    """
    num_local = w13_s16.shape[0]
    local_ids = topk_ids.to(torch.int32).contiguous()
    if kernel_ids and x.shape[0] <= MAX_TOKENS_PER_LAUNCH:
        # The decode kernel subtracts the offset and range-checks every id itself; it reads them four at a time.
        if local_ids.data_ptr() % 16:
            local_ids = local_ids.clone()
    else:
        local_ids = local_ids - local_expert_offset
        local_ids = torch.where((local_ids >= 0) & (local_ids < num_local), local_ids, -1)
        local_expert_offset = 0
    args = (x.contiguous(), local_ids, topk_weights.to(torch.float32).contiguous(), w13_s16, w2_s16,
            w13_global_scale, w2_global_scale, post_norm_weight, prmt_scales, torch.empty_like(x))
    if x.shape[0] > MAX_TOKENS_PER_LAUNCH:
        return _prefill_moe(*args)
    return _decode_moe(*args, local_expert_offset, pdl)
