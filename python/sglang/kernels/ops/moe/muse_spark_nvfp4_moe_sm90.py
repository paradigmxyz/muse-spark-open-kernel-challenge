"""Routed NVFP4 W4A16 experts on Hopper (SM90) in one persistent kernel.

Computes, for this rank's local experts, the same thing as the Marlin path of
``MuseSpark1xFp4Experts`` from the pre-expert-normed activations to the final
weighted sum::

    for every (token t, slot s) routed to a local expert e:
        h = x[t] @ dequant(w13[e]).T            # gate | up, NVFP4 weights, BF16 activations
        y = (silu(gate) * up) @ dequant(w2[e]).T
        out[t] += topk_weight[t, s] * rms_norm(weight * y)   # weight-first post-expert norm, eps 1e-8

One launch per <= 384 tokens: routing, gate/up GEMM + SwiGLU, down GEMM and the
normed weighted sum run in a single grid (stream-K over 64-row weight units on
RS-wgmma, with TMA producer warps). Weights are repacked once at load time into
the kernel's layout (bit and byte permutations of the NVFP4 codes and block
scales, never requantized); the native tensors can then be freed, so the
packed copy replaces them at about the same size.

Geometry is fixed: hidden 4096, intermediate 4096 per expert, top-8, 32 local
experts (expert parallelism with 8 ranks on a 256-expert model), SM90 only.
``supported`` tells the caller whether a layer qualifies; otherwise it keeps
the Marlin path.

Derived from the Apache-2.0 kernels in github.com/keell0renz/muse-open-kernel-challenge
(which build on github.com/vjeux/okc-2026 and github.com/alygg77/okc-muse-spark-kernels).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
# One launch handles at most this many tokens; the scratch below is sized for it.
CHUNK_TOKENS = 384

# Scratch geometry, mirrored from kernel.cuh (EMAX, WGS_SLOTS, WGS_FIXW, WGS_XROWS, MF_INTS).
_EMAX = CHUNK_TOKENS * TOP_K
_WGS_SLOTS = 160
_WGS_FIXW = 4096
_WGS_FIXF = 2 * _WGS_SLOTS * 4 * _WGS_FIXW + 2 * _WGS_SLOTS * 4 + 136 * 16
_WGS_XROWS = _EMAX + 8 * (32 + _EMAX // 32 + 8)
_MF_INTS = 4096


# --------------------------------------------------------------------------- eligibility


def scale_bits(*block_scales: torch.Tensor) -> Optional[int]:
    """How the kernel can store these E4M3 block scales losslessly.

    6: every byte is in 0x40..0x7F, so ``byte - 0x40`` fits in 6 bits (smaller copy, ~1% faster).
    8: every byte is a positive normal E4M3 value (0x08..0x7E), which the kernel's
       PRMT scale decode handles exactly.
    None: zeros, subnormals, negatives or NaN are present; the kernel can't run this layer.
    """
    lo, hi = 0xFF, 0x00
    for s in block_scales:
        b = s.view(torch.uint8)
        lo, hi = min(lo, int(b.min())), max(hi, int(b.max()))
    if lo >= 0x40 and hi <= 0x7F:
        return 6
    if lo >= 0x08 and hi <= 0x7E:
        return 8
    return None


def supported(
    device: torch.device,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
) -> bool:
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return False
    return (
        num_local_experts == LOCAL_EXPERTS
        and hidden_size == HIDDEN
        and intermediate_size == INTERMEDIATE
        and top_k == TOP_K
    )


# --------------------------------------------------------------------------- weight packing
#
# Each 32-bit word holds 8 E2M1 codes for one lane's mma k-step: register R (0..3) covers
# (h, q) in ((0,0), (1,0), (0,1), (1,1)) -- rows g + 8h and k pair q of the natural wgmma
# fragment order. Code bits (m, e0, e1, s) are scattered so the kernel's dq4() needs only
# shifts/rotates and two IMADs to rebuild bf16 pairs; _CODE_SHIFT gives each bit's position.


def _code_shift() -> torch.Tensor:
    shift = torch.empty((4, 2, 4), dtype=torch.int64)
    for reg in range(4):
        for up in range(2):
            out_bits = (6 + 16 * up, 7 + 16 * up, 8 + 16 * up, 15 + 16 * up)
            for b, o in enumerate(out_bits):
                d = (0, 28, 22, 18 if b == 2 else 26)[reg]
                shift[reg, up, b] = (o + d) % 32
    assert sorted(shift.flatten().tolist()) == list(range(32))
    return shift


_CODE_SHIFT = _code_shift()


def _kperm() -> torch.Tensor:
    """Stage position p -> k column inside each 256-wide k stage, so that lane t's columns of
    k16 step j in all four load groups form exactly scale block 4t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


_KPERM = _kperm()


def _gate_up_rows(intermediate: int, device) -> torch.Tensor:
    """Gate and up rows interleaved in 8-row groups, then reordered so 16-row block r16, lane g
    produces the inter column phase B reads at k position 8 r16 + g."""
    rb = torch.arange(intermediate // 8, device=device)
    g = torch.arange(8, device=device)
    rows = torch.stack(
        (8 * rb[:, None] + g, intermediate + 8 * rb[:, None] + g), 1
    ).reshape(-1)
    r = rows.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    pos = torch.arange(gate.numel(), device=device)
    col = (pos >> 8) * 256 + _KPERM.to(device)[pos & 255]
    return torch.stack((gate[col].view(-1, 8), up[col].view(-1, 8)), 1).reshape(-1)


def _pack_codes(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """uint8 [R0, K/2] codes of one expert (low nibble first) -> int32 words in natural wgmma k order,
    with K permuted by _KPERM inside every 256-wide stage. Word order: [rb16][w8][c8][g][t][s]."""
    R, K = rows.numel(), codes.shape[1] * 2
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _KPERM.to(codes.device)).reshape(R, K)
    n = nib.view(R // 16, 2, 8, 8, 8, 4, 2, 4, 2)  # rb16, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(
        torch.int64
    )  # rb16, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << int(_CODE_SHIFT[reg, up, b])
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).view(-1)


def _scales6(s: torch.Tensor) -> torch.Tensor:
    """[..., 1024] scale bytes (thread t: 8 bytes = [j][h]) -> [..., 768]: four 6-bit values + 2 spare bits
    per byte, the spare bits carrying values 6 and 7 of the thread (lossless; the kernel rebuilds them)."""
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    v6, v7 = v[..., 6], v[..., 7]
    piece = [
        (v6 >> 0) & 3,
        (v6 >> 2) & 3,
        (v6 >> 4) & 3,
        v7 & 3,
        (v7 >> 2) & 3,
        (v7 >> 4) & 3,
    ]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(
        torch.uint8
    )
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(
        torch.uint8
    )
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1)


def _pack_expert(
    codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor, six_bit: bool
) -> torch.Tensor:
    """One expert's matrix -> [256-row unit][k stage (16)][warpgroup (4)][codes 8192 B | scales 1024 B (768 B)].
    Warpgroup q owns rows 64q..64q+63 of the unit; stage st holds k16 steps 16 st .. 16 st + 15."""
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = _pack_codes(codes, rows).view(nb, 8, 8, 8, 4, 4)  # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).reshape(nb, 256, 32)  # rb16, k16 step, lane
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(
        0, 3, 1, 4, 2, 6, 5
    )  # ub, st, q, grp, warp, lane, j
    cb = w.contiguous().view(torch.uint8).view(nub, 16, 4, 8192)
    s = scales.view(torch.uint8).index_select(0, rows)  # [R, K/16]
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4).permute(
        0, 5, 1, 2, 4, 6, 7, 3
    )  # ub, st, q, warp, g, t, j, h
    s = s.reshape(nub, 16, 4, 1024)
    if six_bit:
        s = _scales6(s)
    return torch.cat([cb, s], dim=3).reshape(-1)


def pack_experts(
    codes: torch.Tensor, scales: torch.Tensor, gate_up: bool, six_bit: bool
) -> torch.Tensor:
    """codes uint8 [E, R, K/2], scales float8_e4m3fn [E, R, K/16] -> the kernel's uint8 copy.
    gate_up: rows are [gate; up] (w13), interleaved for the fused SwiGLU; else down (w2) rows in order."""
    E, R = codes.shape[0], codes.shape[1]
    dev = codes.device
    rows = _gate_up_rows(R // 2, dev) if gate_up else torch.arange(R, device=dev)
    per = R // 256 * 16 * 4 * (8192 + (768 if six_bit else 1024))
    out = torch.empty(E * per, dtype=torch.uint8, device=dev)
    for e in range(E):
        out[e * per : (e + 1) * per] = _pack_expert(codes[e], scales[e], rows, six_bit)
    return out


# --------------------------------------------------------------------------- launch


@cache_once
def _jit_module(six_bit: bool) -> Module:
    return load_jit(
        "muse_spark_nvfp4_moe_sm90",
        str(int(six_bit)),
        cuda_files=["muse_spark/nvfp4_moe_sm90/entry.cuh"],
        cuda_wrappers=[
            ("run", "muse_nvfp4_moe_sm90_run"),
            ("smem_bytes", "muse_nvfp4_moe_sm90_smem_bytes"),
        ],
        extra_cuda_cflags=["-O3", f"-DMOE_SC6W={int(six_bit)}"],
    )


_SCRATCH: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _scratch(device: torch.device):
    """Per-device scratch shared by every layer (launches on one stream are serialized). Zero-initialised:
    the kernel keeps its own launch-parity counters in it and resets what it uses."""
    key = (device.index, 0)
    s = _SCRATCH.get(key)
    if s is None:
        s = (
            torch.zeros(8 + 1024 + _EMAX + _MF_INTS, dtype=torch.int32, device=device),
            torch.zeros(
                _EMAX + _EMAX * HIDDEN + _WGS_FIXF, dtype=torch.float32, device=device
            ),
            torch.zeros(
                (_EMAX + 2 * _WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=device
            ),
        )
        _SCRATCH[key] = s
    return s


class Nvfp4MoeSm90:
    """Packed experts of one layer plus the launch. Build from the native NVFP4 tensors of the local experts:

    w13 uint8 [32, 2I, H/2] (gate rows then up rows), w13_scale e4m3 [32, 2I, H/16], w13_global fp32 [32];
    w2 uint8 [32, H, I/2], w2_scale e4m3 [32, H, I/16], w2_global fp32 [32].

    The global scales are the per-expert dequant multipliers (NVFP4 value = e2m1 * block scale * global).
    """

    def __init__(
        self,
        w13,
        w13_scale,
        w13_global,
        w2,
        w2_scale,
        w2_global,
        six_bit: bool,
        local_start: int,
    ):
        self.six_bit = six_bit
        self.local_start = int(local_start)
        self.w13 = pack_experts(w13, w13_scale, True, six_bit)
        self.w2 = pack_experts(w2, w2_scale, False, six_bit)
        self.w13_global = w13_global.to(torch.float32).contiguous()
        self.w2_global = w2_global.to(torch.float32).contiguous()
        self.grid = torch.cuda.get_device_properties(w13.device).multi_processor_count
        # compile and allocate at load time, before any CUDA graph capture
        _jit_module(six_bit)
        _scratch(w13.device)

    def __call__(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        norm_weight: torch.Tensor,
    ) -> torch.Tensor:
        """x bf16 [M, 4096] (already pre-expert-normed); topk_ids [M, 8] global expert ids; topk_weights [M, 8];
        norm_weight bf16 [4096], the effective weight of the weight-first post-expert RMSNorm."""
        M = x.shape[0]
        out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
        if M == 0:
            return out
        x = x.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        if (
            ids.data_ptr() % 16
        ):  # the routing prologue loads topk_ids 16 bytes at a time
            ids = ids.clone()
        tw = topk_weights.to(torch.float32).contiguous()
        s0, s1, s2 = _scratch(x.device)
        mod = _jit_module(self.six_bit)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        for m0 in range(0, M, CHUNK_TOKENS):
            m1 = min(M, m0 + CHUNK_TOKENS)
            mod.run(
                self.w13,
                self.w2,
                self.w13_global,
                self.w2_global,
                norm_weight,
                s0,
                s1,
                s2,
                x[m0:m1],
                ids[m0:m1],
                tw[m0:m1],
                out[m0:m1],
                self.local_start,
                LOCAL_EXPERTS,
                self.grid,
                stream,
            )
        return out
