"""Muse Spark NVFP4 routed experts on SM90 in the "wgs" weight layout.

Decode and verify batches run one persistent kernel per MoE layer (experts on register-A wgmma, post-expert
RMSNorm and the weighted sum; see jit/csrc/moe/muse_nvfp4_wgs_moe.cuh). Large prefill batches expand the
same layout to dense BF16 matrices for cuBLAS. The layout keeps one copy of the NVFP4 weights, per 256-row
unit ``[stage (16)][piece q (4)][9216 B]``: piece q holds rows 64q..64q+63 of the unit and stage st the
K range 256 st..256 st + 255, as 8 KB of int32 code words ``[grp (4)][warp (4)][lane (32)][j (4)]``
followed by 1 KB of FP8 group scales ``[grp][warp][g][j][row half]``. Word (grp, warp, lane, j) holds the
8 codes of rows ``16 warp + g`` / ``+ 8`` (lane ``= 4 g + t``) at ``k = 16 (16 st + 4 grp + j) + 8 q' + 2 t
+ e`` (q', e in {0, 1}), bit-scattered so that ``dq4`` rebuilds the wgmma A-fragment registers with a few
rotations and masks. w13 interleaves the gate and up projections in 8-row groups (packed rows 16b..16b+7
are gate rows 8b.., 16b+8.. are up rows I + 8b..), so one unit yields both inputs of the SwiGLU. Packing
only permutes bits and bytes.

The kernel decodes the FP8 scales with byte permutes, which is exact only for positive normal e4m3 values;
``scales_allow_wgs`` checks a layer's scales and the caller keeps other layers on Marlin.

Adapted from vjeux's kernel for the Muse Spark Open Kernel Challenge (https://github.com/vjeux/okc-2026,
muse_moe_w4a16.py, Apache License 2.0).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

PIECE_BYTES = 9216
MAX_TOKENS_PER_LAUNCH = 384
# A launch reads every routed expert's weights once, whatever its token count, so batches
# above MAX_TOKENS_PER_LAUNCH (prefill) go through a second build of the kernel that takes
# twice as many tokens per launch: half the launches, half the weight reads.
MAX_TOKENS_PER_LARGE_LAUNCH = 768
_LARGE_LAUNCH = envs.SGLANG_MUSE_WGS_LARGE_LAUNCH.get()
_HIDDEN = 4096
_FIX_FLOATS = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16


def _scratch_sizes(max_tokens: int) -> Tuple[int, int, int]:
    """Elements of the int32 / float32 / bfloat16 scratch of the build with this launch limit."""
    emax = max_tokens * 8
    xrows = emax + 8 * (32 + emax // 64 + 8)
    return 8 + 1024 + emax, emax + emax * _HIDDEN + _FIX_FLOATS, (emax + 2 * xrows) * _HIDDEN


# Compile-time switches of the wgmma build (as tuned by the original author on H200).
_DEFINES = (
    "-DOKC_NW=16",
    "-DOKC_FAST1=0",
    "-DOKC_EPI4=0",
    "-DOKC_WGS=1",
    "-DOKC_PRMTSC=1",
    "-DOKC_DQ7=1",
    "-DOKC_NS=3",
    "-DOKC_NSF=3",
)


@cache_once
def _jit_module(max_tokens: int = MAX_TOKENS_PER_LAUNCH) -> Module:
    # The larger build's routing tables take more of the CTA's shared memory; it keeps
    # two x ring slots instead of three to stay within the limit.
    large = max_tokens != MAX_TOKENS_PER_LAUNCH
    return load_jit(
        "muse_nvfp4_wgs_moe",
        *((str(max_tokens),) if large else ()),
        cuda_files=["moe/muse_nvfp4_wgs_moe.cuh"],
        cuda_wrappers=[
            ("run", "MuseNvfp4WgsMoe::run"),
            ("dequant", "MuseNvfp4WgsDequant::run"),
        ],
        extra_cuda_cflags=[
            "-O3",
            *_DEFINES,
            *((f"-DOKC_MMAX={max_tokens}", "-DOKC_WGSNX=2") if large else ()),
        ],
    )


def warm_up() -> None:
    """Build (or load) the kernels while the model loads."""
    _jit_module()
    if _LARGE_LAUNCH:
        _jit_module(MAX_TOKENS_PER_LARGE_LAUNCH)


# ---------------------------------------------------------------------------------------------- packing
def _stored_pos() -> Dict[Tuple[int, int, int], int]:
    """(register, upper half, code bit) -> bit of the packed word that dq4 reads it from."""
    pos = {}
    for reg in range(4):
        for up in range(2):
            out_bits = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for bit, out in out_bits.items():
                # register sources: r0 as stored, r1 = word << 4, r2 = rotl 10,
                # r3 = word << 6 except the e1 bits, which come from rotl 14
                shift = (0, 28, 22, 18 if bit == 2 else 26)[reg]
                pos[(reg, up, bit)] = (out + shift) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _pack_codes_natural(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """uint8 codes [R, K/2] of one expert (rows in `rows` order) -> int32 words [rb][w][c][g][t][s]; word
    (rb, w, c, g, t, s) holds k = 512 w + 64 c + 16 s + 8 q + 2 t + e of rows g (register h = 0) and g + 8."""
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)  # [R, K], low nibble first
    nb = nib.shape[0] // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for bit in range(4):
                word |= ((code >> bit) & 1) << _POS[(reg, up, bit)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _pack_one(codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """One expert -> uint8 [R / 256, 16, 4, PIECE_BYTES]."""
    num_rows = rows.numel()
    nb, nub = num_rows // 16, num_rows // 256
    w = _pack_codes_natural(codes, rows).view(nb, 8, 8, 8, 4, 4)  # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)  # rb16, k16 step, lane
    w = w.view(nub, 4, 4, 16, 4, 4, 32)  # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()  # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = scales.view(torch.uint8).index_select(0, rows)  # [R, K/16]
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)  # ub, q, warp, h, g, st, grp, j
    s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3)


def _packed_rows(num_rows: int, interleave_gate_up: bool, device: torch.device) -> torch.Tensor:
    if not interleave_gate_up:
        return torch.arange(num_rows, device=device)
    half = num_rows // 2
    rb = torch.arange(half // 8, device=device)
    g = torch.arange(8, device=device)
    return torch.stack((8 * rb[:, None] + g[None, :], half + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)


def pack_wgs_experts(
    codes: torch.Tensor, scales: torch.Tensor, *, interleave_gate_up: bool
) -> torch.Tensor:
    """Checkpoint NVFP4 experts -> wgs layout ``uint8 [E, R / 256, 16, 4, PIECE_BYTES]``.

    ``codes`` is ``uint8 [E, R, K / 2]`` (two E2M1 codes per byte, low nibble first) and ``scales``
    ``float8_e4m3fn [E, R, K / 16]``; K must be 4096. For w13 the rows are gate rows then up rows.
    """
    num_experts, num_rows, half_k = codes.shape
    if half_k * 2 != _HIDDEN or num_rows % 256 or scales.shape != (num_experts, num_rows, half_k // 8):
        raise ValueError(f"unexpected NVFP4 expert shapes {tuple(codes.shape)} / {tuple(scales.shape)}")
    rows = _packed_rows(num_rows, interleave_gate_up, codes.device)
    out = torch.empty(
        (num_experts, num_rows // 256, 16, 4, PIECE_BYTES), dtype=torch.uint8, device=codes.device
    )
    for e in range(num_experts):
        out[e] = _pack_one(codes[e], scales[e], rows)
    return out


def scales_allow_wgs(*scales: torch.Tensor) -> bool:
    """The kernel's scale decode is exact when every scale byte is a positive normal e4m3 value."""
    for s in scales:
        b = s.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


_LUTS: Dict[torch.device, torch.Tensor] = {}


def scale_lut(device: torch.device) -> torch.Tensor:
    """int32 [256]: e4m3 byte -> bf16x2(value * 2^64) (the dense expansion's scale decode)."""
    if device not in _LUTS:
        v = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8)
        v = v.view(torch.float8_e4m3fn).float() * 2.0**64
        bits = v.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        _LUTS[device] = (bits | (bits << 16)).contiguous()
    return _LUTS[device]


# ---------------------------------------------------------------------------------------------- running
_SCRATCH: Dict[Tuple[torch.device, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def scratch(
    device: torch.device, max_tokens: int = MAX_TOKENS_PER_LAUNCH
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-device scratch of one build, shared by every layer (the launches of one stream run in order):
    grid-barrier counters and flags; FP32 down outputs, norm sums and stream-K fixups; BF16 SwiGLU outputs
    and the jobs' activations in wgmma layout. Zeroed once; the kernel resets what it uses. Each build
    lays its scratch out by its own launch limit, so the two builds do not share one."""
    key = (device, max_tokens)
    if key not in _SCRATCH:
        num_i32, num_f32, num_bf16 = _scratch_sizes(max_tokens)
        _SCRATCH[key] = (
            torch.zeros(num_i32, dtype=torch.int32, device=device),
            torch.zeros(num_f32, dtype=torch.float32, device=device),
            torch.zeros(num_bf16, dtype=torch.bfloat16, device=device),
        )
    return _SCRATCH[key]


def reserve_scratch(device: torch.device) -> None:
    """Allocate the scratch of every build in use (at weight load, before the KV pool is sized)."""
    scratch(device)
    if _LARGE_LAUNCH:
        scratch(device, MAX_TOKENS_PER_LARGE_LAUNCH)


_NUM_SMS: Dict[int, int] = {}


def _num_sms(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _NUM_SMS:
        _NUM_SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _NUM_SMS[idx]


def wgs_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gs13: torch.Tensor,
    gs2: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    local_start: int,
) -> torch.Tensor:
    """Routed experts + post-expert norm + weighted sum for this rank's local experts.

    ``x`` BF16 [M, 4096] (after the pre-expert norm); ``topk_ids`` global expert ids [M, 8];
    ``topk_weights`` [M, 8]; ``gs13`` / ``gs2`` FP32 global scales per local expert;
    ``norm_weight`` the post-expert norm's effective weight (BF16 [4096]). Returns BF16 [M, 4096].
    """
    num_tokens = x.shape[0]
    out = torch.empty_like(x)
    if num_tokens == 0:
        return out
    device = x.device
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() % 16:  # the routing prologue loads topk_ids 16 bytes at a time
        ids = ids.clone()
    weights = topk_weights.to(torch.float32).contiguous()
    lut = scale_lut(device)
    grid = _num_sms(device)
    limit = step = MAX_TOKENS_PER_LAUNCH
    if _LARGE_LAUNCH and num_tokens > limit:
        limit = MAX_TOKENS_PER_LARGE_LAUNCH
        # Launches of equal size (e.g. 2 x 753 tokens for two 753-token prompts).
        step = -(-num_tokens // -(-num_tokens // limit))
    buf_i, buf_f, buf_h = scratch(device, limit)
    module = _jit_module(limit)
    for start in range(0, num_tokens, step):
        end = min(num_tokens, start + step)
        module.run(
            w13,
            w2,
            gs13,
            gs2,
            lut,
            norm_weight,
            x[start:end],
            ids[start:end],
            weights[start:end],
            out[start:end],
            buf_i,
            buf_f,
            buf_h,
            local_start,
            w13.shape[0],
            grid,
            float(eps),
        )
    return out


def wgs_dequant(
    units: torch.Tensor, experts: torch.Tensor, out: torch.Tensor, *, interleaved: bool
) -> torch.Tensor:
    """``out[i]`` (BF16 [R, 4096]) = expert ``experts[i]`` of ``units`` as e2m1 * e4m3 values, rows in
    checkpoint order (``interleaved`` for w13). Bitwise the values the kernel feeds its MMAs * 2^62."""
    _jit_module().dequant(units, scale_lut(units.device), experts.to(torch.int32), out, int(interleaved))
    return out
