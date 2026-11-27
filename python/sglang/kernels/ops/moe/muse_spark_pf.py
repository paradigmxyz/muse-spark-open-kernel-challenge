"""pf: the routed Muse Spark NVFP4 experts of one EP rank (CUDA JIT, sm_90a only).

One call covers the whole expert block: pre-expert RMSNorm (eps 1e-5) and the scatter to expert-sorted rows,
gemm 1 with silu(gate) * up, gemm 2 with the post-expert norm's weight and sum of squares, and the
route-weighted sum of the normalized expert outputs (eps 1e-8). Shapes are fixed by the kernel: 32 local experts
of 256, top-8, hidden 4096, intermediate 4096. See ``csrc/muse_spark/pf_moe.cuh``.

The weights are a lossless re-encoding of the checkpoint's NVFP4 tensors (E2M1 codes plus an exact 8-bit code of
each E4M3 block scale) in the order the kernel's register-A wgmma decode reads them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

NUM_LOCAL_EXPERTS = 32
NUM_GLOBAL_EXPERTS = 256
TOP_K = 8
HIDDEN = 4096
INTERMEDIATE = 4096
# Meta words written by the kernels: [250] is the sticky device error flag (a bounded wait gave up).
META_ERR = 250
_META_SIZE = 256
_DEP_SIZE = 8192
# A token tile may read a full 128-row TMA box past the last route.
_ROW_PAD = 128
# The decoded fragments are e2m1 * scale * 2^-20, so the global scales carry 2^20.
_GS_SHIFT = float(2**20)
# PDL on every launch: prep's first kernel is launched without it, so it still waits for all earlier work.
_PDL = True
# Up to one verify block the two GEMMs share one persistent launch: there a second launch is a fifth of the
# call (223 against 184 us at 8 tokens on H200). From 32 tokens up the forms are equal or two launches win.
_MERGED_GEMM_MAX_TOKENS = 8


@cache_once
def _jit_pf_module() -> Module:
    names = ("prep", "gemm", "gemm12", "combine", "smem_bytes")
    return load_jit(
        "muse_spark_pf",
        "v1",
        cuda_files=["muse_spark/pf_moe.cuh"],
        cuda_wrappers=[(name, f"PfMoe::{name}") for name in names],
    )


def load_module() -> Module:
    """Compile (or fetch from the JIT cache) and load the pf module."""
    return _jit_pf_module()


class PfWeights(msgspec.Struct, frozen=True, kw_only=True):
    """Packed experts of one layer on one rank; read-only after ``pack``."""

    w1: torch.Tensor  # uint8 [32, 32, 64, 2, 4608]
    w2: torch.Tensor  # uint8 [32, 16, 64, 2, 4608]
    gs1: torch.Tensor  # fp32 [32], gate global scale * 2^20
    gs2: torch.Tensor  # fp32 [32], down global scale * 2^20


class PfWorkspace(msgspec.Struct, frozen=True, kw_only=True):
    """Everything the kernels write, sized for ``capacity`` tokens; calls on one workspace must not overlap."""

    capacity: int
    # int32 [256]; the kernels reset their counters after each call, so it must start zeroed.
    meta: torch.Tensor
    dep: torch.Tensor  # int32 [8192]
    xg: torch.Tensor  # bf16 [8 * capacity + 128, 4096]
    inter: torch.Tensor  # bf16 [8 * capacity + 128, 4096]
    sq: torch.Tensor  # fp32 [8 * capacity + 128]
    pos: torch.Tensor  # int32 [capacity, 8]

    @classmethod
    def allocate(cls, *, capacity: int, device: torch.device) -> PfWorkspace:
        rows = TOP_K * capacity + _ROW_PAD
        return cls(
            capacity=capacity,
            meta=torch.zeros((_META_SIZE,), dtype=torch.int32, device=device),
            dep=torch.zeros((_DEP_SIZE,), dtype=torch.int32, device=device),
            xg=torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device),
            inter=torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device),
            sq=torch.zeros((rows,), dtype=torch.float32, device=device),
            pos=torch.empty((capacity, TOP_K), dtype=torch.int32, device=device),
        )

    def views(
        self, num_tokens: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(xg, inter, sq, pos) prefixes of the shapes the kernels were validated with for ``num_tokens``."""
        assert 0 < num_tokens <= self.capacity, (num_tokens, self.capacity)
        rows = TOP_K * num_tokens + _ROW_PAD
        return self.xg[:rows], self.inter[:rows], self.sq[:rows], self.pos[:num_tokens]

    def error_flag(self) -> int:
        """Reads the device error flag (synchronizes)."""
        return int(self.meta[META_ERR].item())


# Source bit in a packed word of (A-fragment register j, lo/hi half, code bit: sign, mag2, mag1, mag0), then the
# bit permutation into the kernel's code words, and the scale codes.
_POS = [
    [[7, 0, 31, 30], [23, 16, 15, 14]],
    [[9, 8, 1, 6], [25, 24, 17, 22]],
    [[10, 3, 2, 5], [26, 19, 18, 21]],
    [[4, 29, 28, 27], [20, 13, 12, 11]],
]
_PERM = (
    (-28, 0x30000000), (-24, 0xC0000000), (-23, 0x8000000), (-12, 0x200000), (-10, 0x1400000),
    (-8, 0x40C0400), (-4, 0x2020200), (-1, 0x100010), (4, 0x3000), (8, 0x81C081), (9, 0x800), (20, 0x20),
    (22, 0x140), (24, 0xC), (28, 0x2),
)  # fmt: skip


def _scale_lut() -> list:
    """E4M3 byte -> (exponent + 10) << 3 | 3-bit mantissa of its magnitude (subnormals normalized), 0 for zero."""
    lut = []
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        if (b & 0x7F) == 0 or (b & 0x7F) == 0x7F:
            lut.append(0)
            continue
        if e == 0:
            ex = m.bit_length() - 1
            exp, mant = ex - 9, (m << (3 - ex)) & 7
        else:
            exp, mant = e - 7, m
        lut.append(((exp + 10) << 3) | mant)
    return lut


def _rows(nb, w, r, n, interleave):
    if interleave:  # gemm 1: tile rows 0-7 are gate features 64 nb + 8 w + r, rows 8-15 the matching up rows
        f = 64 * nb + 8 * w + (r % 8)
        return f + (r >= 8).long() * (n // 2)
    return 128 * nb + 16 * w + r


def _code_index(n, interleave, device):
    nb_count = n // 128
    ar = lambda size, d: torch.arange(size, device=device).view(
        *([1] * d), size, *([1] * (7 - d))
    )
    nb, ch, w, kq, lane, i, j, h = (
        ar(nb_count, 0), ar(16, 1), ar(8, 2), ar(4, 3), ar(32, 4), ar(4, 5), ar(4, 6), ar(2, 7)
    )  # fmt: skip
    kk = 16 * ch + 4 * kq + i
    g, c = lane // 4, lane % 4
    r = g + 8 * (j % 2)
    k = 16 * kk + 2 * c + 8 * (j // 2) + h
    row = _rows(nb, w, r, n, interleave)
    return (row * 4096 + k).expand(nb_count, 16, 8, 4, 32, 4, 4, 2).reshape(-1)


def _scale_index(n, interleave, device):
    nb_count = n // 128
    ar = lambda size, d: torch.arange(size, device=device).view(
        *([1] * d), size, *([1] * (6 - d))
    )
    nb, ch, w, kh, g, kks, rr = (
        ar(nb_count, 0),
        ar(16, 1),
        ar(8, 2),
        ar(2, 3),
        ar(8, 4),
        ar(8, 5),
        ar(2, 6),
    )
    kk = 16 * ch + 8 * kh + kks
    row = _rows(nb, w, g + 8 * rr, n, interleave)
    return (row * 256 + kk).expand(nb_count, 16, 8, 2, 8, 8, 2).reshape(-1)


def _codes(packed, sf, flat, n):
    """uint8 [n, 2048] codes (zero-scale blocks zeroed, negative-scale blocks sign-flipped) -> [n/128, 16, 4096]."""
    device = packed.device
    b = sf.view(torch.uint8)
    zero = ((b & 0x7F) == 0).repeat_interleave(8, dim=1)
    neg = ((b & 0x80) != 0).repeat_interleave(8, dim=1)
    packed = torch.where(
        zero, torch.zeros_like(packed), torch.where(neg, packed ^ 0x88, packed)
    )
    codes = torch.empty((n, 4096), dtype=torch.uint8, device=device)
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = packed >> 4
    sel = codes.reshape(-1)[flat].view(n // 128, 16, 8, 4, 32, 4, 4, 2).to(torch.int64)
    pos = torch.tensor(_POS, dtype=torch.int64, device=device)
    word = torch.zeros(sel.shape[:-2], dtype=torch.int64, device=device)
    for bi, cb in enumerate((3, 2, 1, 0)):
        word += (((sel >> cb) & 1) << pos[:, :, bi].view(1, 1, 1, 1, 1, 1, 4, 2)).sum(
            dim=(-1, -2)
        )
    w = torch.zeros_like(word)
    for d, m in _PERM:
        w |= ((word & m) << d) if d > 0 else ((word & m) >> (-d))
    w = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)
    return w.view(n // 128, 16, 4096)


def _scales(sf, sidx, n, lut):
    """-> int32 [n/128, 16, 512] scale words."""
    s = lut[sf.view(torch.uint8).long()].reshape(-1)[sidx].view(n // 128, 16, 2048)
    c = (s.long() - 8).clamp(min=0).view(n // 128, 16, 512, 4)
    c0, c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    sw = (c0 << 4) | (c1 << 20) | (c3 << 12) | ((c2 & 15) << 28) | (c2 >> 4)
    return torch.where(sw >= 2**31, sw - 2**32, sw).to(torch.int32)


def _slabs(cw, sw, nb_count):
    """Code words + scale words -> uint8 [nb/2, 64 stages, 2, 4608]: per 256-row block and 64-k stage, two
    n-blocks of (code words [tile][lane][4 k-steps], scale words [tile][g][2 pairs])."""
    c = (
        cw.view(nb_count, 16, 8, 4, 32, 4)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(nb_count, 64, 1024)
    )
    s = (
        sw.view(nb_count, 16, 8, 2, 8, 2, 2)
        .permute(0, 1, 3, 5, 2, 4, 6)
        .reshape(nb_count, 64, 128)
    )
    slab = (
        torch.cat((c, s), dim=-1)
        .view(nb_count // 2, 2, 64, 1152)
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    return slab.view(torch.uint8)


@torch.no_grad()
def pack(
    *,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w13_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    w2_gs: torch.Tensor,
    device: Optional[torch.device] = None,
) -> PfWeights:
    """Checkpoint-format NVFP4 experts of one layer on one rank -> pf's weights on ``device``.

    w13 uint8 [E, 8192, 2048] (gate rows, then up rows; low nibble first), w13_sf e4m3 [E, 8192, 256],
    w13_gs fp32 [E] or [E, 2] (gate, up), w2 uint8 [E, 4096, 2048], w2_sf e4m3 [E, 4096, 256], w2_gs fp32 [E].
    The kernel takes one gemm-1 global scale per expert, the gate's, as SGLang's Marlin path does (the post-expert
    norm cancels the up half's gain). The kernel needs E = 32; the repack itself works for any E.
    """
    device = torch.device(device) if device is not None else w13.device
    num_experts = w13.shape[0]
    assert w13.shape[1:] == (2 * INTERMEDIATE, HIDDEN // 2) and w2.shape[1:] == (
        HIDDEN,
        INTERMEDIATE // 2,
    )
    assert w13_sf.shape[1:] == (2 * INTERMEDIATE, HIDDEN // 16) and w2_sf.shape[1:] == (
        HIDDEN,
        INTERMEDIATE // 16,
    )
    f1, f2 = _code_index(8192, True, device), _code_index(4096, False, device)
    i1, i2 = _scale_index(8192, True, device), _scale_index(4096, False, device)
    lut = torch.tensor(_scale_lut(), dtype=torch.uint8, device=device)
    w1_packed = torch.empty(
        (num_experts, 32, 64, 2, 4608), dtype=torch.uint8, device=device
    )
    w2_packed = torch.empty(
        (num_experts, 16, 64, 2, 4608), dtype=torch.uint8, device=device
    )
    for e in range(num_experts):
        a, s = w13[e].to(device), w13_sf[e].to(device)
        w1_packed[e] = _slabs(_codes(a, s, f1, 8192), _scales(s, i1, 8192, lut), 64)
        a, s = w2[e].to(device), w2_sf[e].to(device)
        w2_packed[e] = _slabs(_codes(a, s, f2, 4096), _scales(s, i2, 4096, lut), 32)
    gs1 = w13_gs[:, 0] if w13_gs.dim() == 2 else w13_gs
    return PfWeights(
        w1=w1_packed,
        w2=w2_packed,
        gs1=(gs1.to(device).float() * _GS_SHIFT).contiguous(),
        gs2=(w2_gs.to(device).float() * _GS_SHIFT).contiguous(),
    )


def forward(
    weights: PfWeights,
    workspace: PfWorkspace,
    *,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    local_start: torch.Tensor,
    pre_norm_weight: torch.Tensor,
    post_norm_weight: torch.Tensor,
) -> torch.Tensor:
    """x bf16 [T, 4096] (before the pre-expert norm), topk_ids int32 [T, 8] global expert ids, topk_weights fp32
    [T, 8], local_start int32 [1], pre_norm_weight and post_norm_weight fp32 [4096] (effective weights) -> a new
    bf16 [T, 4096]: the sum over this rank's routes of weight * post-norm(expert(pre-norm(x))). T > 0.

    Launches go to torch's current stream with no host synchronisation, so a call can be graph-captured once the
    module is loaded and the device set up (the first eager call of each GEMM form does both).
    """
    num_tokens = x.shape[0]
    module = _jit_pf_module()
    xg, inter, sq, pos = workspace.views(num_tokens)
    out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=x.device)
    module.prep(
        x,
        topk_ids,
        local_start,
        pre_norm_weight,
        workspace.meta,
        pos,
        sq,
        xg,
        workspace.dep,
        _PDL,
    )
    if num_tokens <= _MERGED_GEMM_MAX_TOKENS:
        module.gemm12(
            weights.w1,
            weights.gs1,
            weights.w2,
            weights.gs2,
            workspace.meta,
            xg,
            inter,
            post_norm_weight,
            sq,
            workspace.dep,
            _PDL,
        )
    else:
        module.gemm(
            1,
            weights.w1,
            weights.gs1,
            workspace.meta,
            xg,
            inter,
            post_norm_weight,
            sq,
            _PDL,
        )
        module.gemm(
            2,
            weights.w2,
            weights.gs2,
            workspace.meta,
            inter,
            xg,
            post_norm_weight,
            sq,
            _PDL,
        )
    module.combine(pos, topk_weights, sq, xg, out, _PDL)
    return out


__all__ = ["PfWeights", "PfWorkspace", "forward", "load_module", "pack"]
