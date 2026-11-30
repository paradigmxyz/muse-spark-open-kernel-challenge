"""Routed NVFP4 (W4A16) experts for Muse Spark as one persistent sm_90a kernel.

One launch does what the Marlin path spreads over a routing sort, two grouped GEMMs, SwiGLU and the
post-expert norm with its weighted sum, and it reads each active expert's weights once however the
routes fall. The weights are repacked (bit and byte permutations only) into the single layout the
kernel reads, which is smaller than Marlin's: block scales stay one FP8 byte each.

The packing helpers and the kernel derive from the Open Kernel Challenge muse_moe_w4a16 kernel by
keell0renz (Apache-2.0); see ``jit/csrc/muse_spark/w4a16_experts.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32
POST_NORM_EPS = 1e-8
# Tokens per launch; longer batches run as consecutive launches.
CHUNK_TOKENS = 384

# Scratch sizes, fixed by the kernel (EMAX, WGS_FIXF, WGS_XROWS and MF_INTS in the .cuh).
_EMAX = CHUNK_TOKENS * TOP_K
_WGS_SLOTS = 160
_WGS_FIXF = 2 * _WGS_SLOTS * 4 * HIDDEN + 2 * _WGS_SLOTS * 4 + 136 * 16
_WGS_XROWS = _EMAX + 8 * (32 + _EMAX // 32 + 8)
_MF_INTS = 4096
_NOT_LOCAL = 2**31 - 1


def _scales_prmt_exact(*sfs):
    """True if every scale byte is a positive normal e4m3 value (0x08..0x7E),
    which is what makes the PRMT scale decode exact."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def _stored_pos():
    """(register, upper-half, code-bit) -> source bit of the packed word.

    The packers scatter each 4-bit code's bits into a 32-bit word at these
    positions; the kernel's dq4() rotates them back. The positions must be
    a permutation of 0..31, which the assert checks.
    """
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}  # code bit -> output bit
            for b, o in outb.items():
                # register R reads source bit (o + d) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10,
                # r3 = word << 6 except the e1 bits (output 8 / 24), which come from rotl 14
                d = (0, 28, 22, 18 if b == 2 else 26)[R]
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _split_nibbles(codes, rows):
    """Packed uint8 codes (2 per byte) for the given rows -> (nibbles, R).

    nibbles is [R, K]: one 4-bit E2M1 code per entry, low nibble first.
    """
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _scatter_code_bits(word, code, reg, up):
    """OR one code's 4 bits into `word` at the positions for (reg, up)."""
    for b in range(4):
        word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    return word


def _sc6_ok(*sfs):
    """SC6: every scale byte is in 0x40..0x7F (bits 7:6 == 01), so byte - 0x40 is a lossless 6-bit value."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True


def _sc6_wgs(s):
    """Six-bit stage scales: [..., 1024] bytes (thread t = 8 bytes s0..s7 = [j][h]) -> [..., 768]: plane W
    (t * 4 B: bytes 4 v_n | piece_n, n = 0..3) then plane H (t * 2 B: bytes 4 v_(4+n) | piece_(4+n)), where
    v = byte - 0x40 and the two leftover scales v6, v7 ride in the 2-bit pieces (v6 = pieces 0..2, v7 = 3..5)."""
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()


def _pack_codes_nat(codes, rows):
    """FP4 codes of the given rows as 32-bit words in the natural mma k order inside each 16-k step:
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_src():
    """Stage position p -> stage column k. p = 16 s + c (k16 step s = 4 lg + j, fragment column c of lane
    t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg + i, so lane t's columns of step j in all
    four load groups are exactly scale block 4 t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    """codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rowsA):
    """Gate/up row order whose 16-row block r16, lane g holds inter column colmap(P), P = 8 r16 + g, where
    colmap(P) = 256 (P >> 8) + _kperm_src()[P & 255] is the column phase B reads at K position P (the phase-A
    epilogue then stores at its usual position)."""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _wgs_copy(codes, sf, rows, sc6=False):
    """The kernel's weight layout: [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q owns rows
    64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)][4 words]
    (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h]."""
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]: one byte per row per 16 K
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, t, j (block 16 st + 4 t + j)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)  # ub, st, q, warp, g, t, j, h (KPERM3)
    if sc6:
        s = _sc6_wgs(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


class PackedExperts(NamedTuple):
    """One rank's experts in the kernel's layout."""

    w13_units: torch.Tensor
    w2_units: torch.Tensor
    w13_global_scale: torch.Tensor
    w2_global_scale: torch.Tensor
    six_bit_scales: bool


def is_supported(
    w13: torch.Tensor, w13_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor
) -> bool:
    """Whether the kernel can run these experts on this GPU.

    It is written for sm_90a (wgmma), 4096-wide square experts, at most 32 experts per rank, and
    block scales that are positive normal FP8 values, which is what makes its scale decode exact.
    """
    if not w13.is_cuda or torch.cuda.get_device_capability(w13.device) != (9, 0):
        return False
    num_experts = w13.shape[0]
    if not 1 <= num_experts <= MAX_LOCAL_EXPERTS:
        return False
    if tuple(w13.shape) != (num_experts, 2 * HIDDEN, HIDDEN // 2):
        return False
    if tuple(w2.shape) != (num_experts, HIDDEN, HIDDEN // 2):
        return False
    if w13.dtype != torch.uint8 or w2.dtype != torch.uint8:
        return False
    if w13_scale.dtype != torch.float8_e4m3fn or w2_scale.dtype != torch.float8_e4m3fn:
        return False
    if tuple(w13_scale.shape) != (num_experts, 2 * HIDDEN, HIDDEN // 16):
        return False
    if tuple(w2_scale.shape) != (num_experts, HIDDEN, HIDDEN // 16):
        return False
    return _scales_prmt_exact(w13_scale, w2_scale)


@torch.no_grad()
def pack_experts(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
) -> PackedExperts:
    """Repack one rank's experts; call only when `is_supported` holds.

    w13 is [E, 2 * 4096, 2048] packed FP4 codes with the gate rows first, w2 is [E, 4096, 2048];
    the block scales are FP8 with one per 16 weights; the global scales are one per expert.
    """
    device = w13.device
    num_experts = w13.shape[0]
    # Gate and up rows interleaved in 8-row groups, then ordered so the down GEMM reads the
    # intermediate in the K order its stages use.
    block = torch.arange(HIDDEN // 8, device=device)
    lane = torch.arange(8, device=device)
    rows_gate_up = torch.stack(
        (8 * block[:, None] + lane[None, :], HIDDEN + 8 * block[:, None] + lane[None, :]), 1
    ).reshape(-1)
    rows_gate_up = _kperm_rows(rows_gate_up)
    rows_down = torch.arange(HIDDEN, device=device)
    six_bit = _sc6_ok(w13_scale, w2_scale)
    # The packed tensors must end up in blocks of exactly their own size: carved out of a larger
    # cached block (the previous layer's just-freed originals, or this call's temporaries), they
    # would keep the rest of that block from ever being returned to the device, and that memory
    # comes out of the KV cache. So release the cache first and allocate them before anything else.
    torch.cuda.empty_cache()
    unit_bytes = 16 * 4 * (8192 + (768 if six_bit else 1024))  # per 256 rows: 16 K stages x 4 warpgroups
    w13_units = torch.empty(
        (num_experts, 2 * HIDDEN // 256 * unit_bytes), dtype=torch.uint8, device=device
    )
    w2_units = torch.empty(
        (num_experts, HIDDEN // 256 * unit_bytes), dtype=torch.uint8, device=device
    )
    for e in range(num_experts):
        w13_units[e] = _wgs_copy(w13[e], w13_scale[e], rows_gate_up, six_bit)
        w2_units[e] = _wgs_copy(w2[e], w2_scale[e], rows_down, six_bit)
    # Build the kernel and its working buffers at load, not on the first request.
    _jit_module(six_bit)
    _scratch(device)
    return PackedExperts(
        w13_units=w13_units.view(-1),
        w2_units=w2_units.view(-1),
        w13_global_scale=w13_global_scale.reshape(num_experts).float().contiguous(),
        w2_global_scale=w2_global_scale.reshape(num_experts).float().contiguous(),
        six_bit_scales=six_bit,
    )


_SCRATCH: dict = {}


def _scratch(device: torch.device) -> tuple:
    """Per-GPU working buffers, shared by every layer: launches on a GPU never overlap.

    int32: counters, completion flags and the second sum-of-squares copy; fp32: sums of squares,
    the down GEMM's rows and stream-K fixups; bf16: the SwiGLU output and the staged inputs.
    """
    key = (device.type, device.index)
    if key not in _SCRATCH:
        ints = torch.zeros(8 + 1024 + _EMAX + _MF_INTS, dtype=torch.int32, device=device)
        floats = torch.zeros(_EMAX + _EMAX * HIDDEN + _WGS_FIXF, dtype=torch.float32, device=device)
        halves = torch.zeros(
            (_EMAX + 2 * _WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=device
        )
        # Rows the kernel treats as "not yet written" start, and end every launch, as 0xFFFF.
        halves[128 * HIDDEN : 256 * HIDDEN].view(torch.int16).fill_(-1)
        _SCRATCH[key] = (ints, floats, halves)
    return _SCRATCH[key]


@cache_once
def _jit_module(six_bit_scales: bool) -> Module:
    flag = int(six_bit_scales)
    return load_jit(
        "muse_spark_w4a16_experts",
        f"sc6_{flag}",
        cuda_files=["muse_spark/w4a16_experts.cuh"],
        cuda_wrappers=[("muse_spark_w4a16_experts", "muse_spark_w4a16_experts")],
        extra_cuda_cflags=["-O3", f"-DMUSE_W4A16_SIX_BIT_SCALES={flag}"],
    )


def w4a16_experts(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    packed: PackedExperts,
    post_norm_weight: torch.Tensor,
    local_start: int,
    num_local: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """sum over a token's local routes of topk_weight * rms_norm(post_norm_weight * expert(x)).

    hidden_states is [M, 4096] bf16 after the pre-expert norm; topk_ids [M, 8] holds global expert
    ids, and routes outside [local_start, local_start + num_local) contribute nothing.
    """
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the routing prologue loads the ids 16 bytes at a time
        ids = ids.clone()
    weights = topk_weights.to(torch.float32).contiguous()
    norm_weight = post_norm_weight.to(torch.bfloat16).contiguous()
    num_tokens = x.shape[0]
    if out is None:
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=x.device)
    ints, floats, halves = _scratch(x.device)
    module = _jit_module(packed.six_bit_scales)

    def launch(x, ids, weights, out):
        for start in range(0, num_tokens, CHUNK_TOKENS):
            end = min(num_tokens, start + CHUNK_TOKENS)
            module.muse_spark_w4a16_experts(
                packed.w13_units,
                packed.w2_units,
                packed.w13_global_scale,
                packed.w2_global_scale,
                norm_weight,
                ints,
                floats,
                halves,
                x[start:end],
                ids[start:end],
                weights[start:end],
                out[start:end],
                local_start,
                num_local,
            )

    if num_tokens <= 2 * CHUNK_TOKENS:
        launch(x, ids, weights, out)
        return out
    # Ordering the tokens by their lowest local expert gives each launch many rows of a few experts,
    # which fills its GEMM tiles better. Up to two launches the reordering costs what it saves.
    is_local = (ids >= local_start) & (ids < local_start + num_local)
    order = ids.masked_fill(~is_local, _NOT_LOCAL).amin(dim=1).argsort()
    ordered_out = torch.empty_like(out)
    launch(x[order], ids[order], weights[order], ordered_out)
    out.index_copy_(0, order, ordered_out)
    return out
