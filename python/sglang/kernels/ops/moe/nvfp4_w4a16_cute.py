"""Lossless NVFP4 repacking and exact BF16 decode for FP32-accumulated SM90 W4A16 GEMMs.

Codes become code*2^-126; E4M3 magnitudes, including subnormals, become scale*2^88.
Their product (at most six significant bits) is exact; signs and zero scales fold into codes.
W13 applies gs1 to both gate and up; W2 applies gs2. Align counts remain device-resident."""

from __future__ import annotations

import torch

try:
    import cutlass.cute as cute
    from cuda.bindings import driver  # noqa: F401
    from cutlass import Float32, Int32
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import from_dlpack
    from cutlass.cutlass_dsl import T, dsl_user_op

    CUTE_AVAILABLE = True
except ImportError:  # pragma: no cover
    CUTE_AVAILABLE = False

K_DIM = 4096
N_DIM = 4096
NCB = N_DIM // 32
NCHUNK = K_DIM // 512
NWARP = 16
EPI_SCALE = float(2**38)


def code_unit_bytes(nproj: int) -> int:
    return NWARP * 512 * nproj


def scale_unit_bytes(nproj: int) -> int:
    return NWARP * 64 * nproj


_PLACE = [
    (6, 15),
    (22, 31),
    (9, 18),
    (25, 2),
    (12, 21),
    (28, 5),
    (4, 0, 3),
    (20, 16, 19),
]


def _s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= (1 << 31) else v


M_DEC = _s32(0x81C081C0)  # sign + 3 magnitude bits (bf16 bits 15, 8..6) of both halves
M_O3 = _s32(0x001B001B)
MUL_O3 = 0x1084  # scatters codes 6 and 7 onto M_DEC (no carries, see _PLACE)
M_SCL = _s32(0x0FF00FF0)  # the 8-bit scale field at bf16 bits 4..11
C_SCL = _s32(0x60006000)  # exponent prefix 110: the field reads as scale x 2^88


def _scale_field(mag: int) -> int:
    """E4M3 magnitude (7 bits) -> 8-bit field (E5 << 3 | M) = 2^(E5 - 23) x (1 + M / 8)."""
    e, m = mag >> 3, mag & 7
    if e >= 1:
        return ((e + 16) << 3) | m
    if m == 0:
        return 0  # zero scale: codes zeroed at repack
    if m == 1:
        return 14 << 3
    if m <= 3:
        return (15 << 3) | (4 * (m - 2))
    return (16 << 3) | (2 * (m - 4))


def _axes(shape: tuple, device: torch.device) -> list:
    ndim = len(shape)
    return [
        torch.arange(n, device=device).view([-1 if e == d else 1 for e in range(ndim)])
        for d, n in enumerate(shape)
    ]


def _repack_index(device: torch.device, nproj: int):
    """(row, k) of each code and (row, k-block) of each scale field of one expert, in unit order."""
    shape = (NCB, NCHUNK, NWARP, nproj, 32, 4, 8)
    cb, c, w, mt, lane, j, i = _axes(shape, device)
    grp, kw, g, t = w // 8, w % 8, lane // 4, lane % 4
    row_hi = (i >> 1) & 1
    k_elem = (i & 1) + 2 * (i >> 2)
    row = cb * 32 + grp * 16 + g + 8 * row_hi + N_DIM * mt
    k = c * 512 + kw * 64 + t * 16 + 4 * j + k_elem
    sshape = (NCB, NCHUNK, NWARP, 32, 2 * nproj)
    cb5, c5, w5, lane5, b = _axes(sshape, device)
    srow = cb5 * 32 + (w5 // 8) * 16 + lane5 // 4 + 8 * (b & 1) + N_DIM * (b >> 1)
    skb = c5 * 32 + (w5 % 8) * 4 + lane5 % 4
    return (
        row.expand(shape).reshape(-1),
        k.expand(shape).reshape(-1),
        srow.expand(sshape).reshape(-1),
        skb.expand(sshape).reshape(-1),
    )


@torch.no_grad()
def repack(
    weight: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    E, rows_all = weight.shape[:2]
    nproj = rows_all // N_DIM
    assert nproj in (1, 2) and weight.shape[1:] == (nproj * N_DIM, K_DIM // 2), (
        weight.shape
    )
    assert weight_scale.shape[1:] == (nproj * N_DIM, K_DIM // 16), weight_scale.shape
    assert weight.is_contiguous() and weight_scale.is_contiguous()
    dev = weight.device
    rows, ks, srows, skbs = _repack_index(dev, nproj)
    field = torch.tensor(
        [_scale_field(b) for b in range(128)], dtype=torch.uint8, device=dev
    )
    scale_bytes = weight_scale.view(torch.uint8)
    for e in range(E):
        packed = weight[e]
        sfb = scale_bytes[e]
        nib = torch.stack(((packed & 0xF), (packed >> 4)), dim=-1).reshape(
            rows_all, K_DIM
        )
        neg = (sfb >> 7).repeat_interleave(16, dim=1)
        nib = nib ^ (neg << 3)  # (-s) * c == s * (-c)
        # 0 * c == s * 0
        nib = nib * ((sfb & 0x7F) != 0).repeat_interleave(16, dim=1).to(nib.dtype)
        n = nib[rows, ks].reshape(NCB, NCHUNK, NWARP, nproj, 32, 4, 8).to(torch.int32)
        del nib, neg
        word = torch.zeros(n.shape[:-1], dtype=torch.int32, device=dev)
        for i, place in enumerate(_PLACE):
            ni = n[..., i]
            word |= (ni >> 3) << place[-1]
            if len(place) == 2:
                word |= (ni & 7) << place[0]
            else:
                word |= ((ni & 1) << place[0]) | (((ni >> 1) & 3) << place[1])
        del n
        fields = field[(sfb & 0x7F).to(torch.int64)][srows, skbs]
        packed.view(-1).copy_(word.view(torch.uint8).reshape(-1))
        sfb.view(-1).copy_(fields.reshape(-1))
        del word, fields
    return (
        weight.view(E * NCB * NCHUNK, code_unit_bytes(nproj)),
        scale_bytes.view(E * NCB * NCHUNK, scale_unit_bytes(nproj)),
    )


if CUTE_AVAILABLE:

    def _asm(loc, ip, res, ptx, constraints, *args, volatile=True):
        """Inline ``ptx`` (``res``: result type or None); volatile asm keeps its order among volatile asm."""
        ops = [a.ir_value(loc=loc, ip=ip) for a in args]
        return llvm.inline_asm(
            res, ops, ptx, constraints, has_side_effects=volatile, loc=loc, ip=ip
        )

    def _words(loc, ip, res, n):
        return tuple(
            Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip))
            for i in range(n)
        )

    def _i32x(n):
        return llvm.StructType.get_literal([T.i32()] * n)

    @dsl_user_op
    def _hmul2(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
        """mul.rn.bf16x2 (exact for code x scale)."""
        ptx = "mul.rn.bf16x2 $0, $1, $2;"
        return Int32(
            _asm(loc, ip, T.i32(), ptx, "=r,r,r", Int32(a), Int32(b), volatile=False)
        )

    def decode_consts():
        return tuple(Int32(c) for c in (M_DEC, M_O3, MUL_O3, M_SCL, C_SCL, 0))

    def decode_codes(v, consts):
        """Word ``v``'s 8 codes as bf16x2 code x 2^-126: (g, k lo), (g + 8, k lo), (g, k hi), (g + 8, k hi)."""
        m_dec, m_o3, mul_o3 = consts[0], consts[1], consts[2]
        o0 = v & m_dec
        o1 = cute.arch.shf(v, v, 3, kind="r") & m_dec
        o2 = cute.arch.shf(v, v, 6, kind="r") & m_dec
        o3 = ((v & m_o3) * mul_o3) & m_dec
        return o0, o1, o2, o3

    def scale_multipliers(sw, consts):
        """bf16x2 multipliers (scale x 2^88) of the four fields in bytes 0..3 of ``sw``."""
        m_scl, c_scl, zero = consts[3], consts[4], consts[5]
        s_lo = cute.arch.lop3(sw << 4, m_scl, c_scl, 0xEA)
        s_hi = cute.arch.lop3(sw >> 4, m_scl, c_scl, 0xEA)
        return (
            Int32(cute.arch.prmt(s_lo, zero, Int32(0x1010))),
            Int32(cute.arch.prmt(s_hi, zero, Int32(0x1010))),
            Int32(cute.arch.prmt(s_lo, zero, Int32(0x3232))),
            Int32(cute.arch.prmt(s_hi, zero, Int32(0x3232))),
        )

    @dsl_user_op
    def _div_full(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        """a / b by div.full.f32 (<= 2 ulp, no IEEE special-case path)."""
        ptx = "div.full.f32 $0, $1, $2;"
        return Float32(
            _asm(
                loc, ip, T.f32(), ptx, "=f,f,f", Float32(a), Float32(b), volatile=False
            )
        )

    @dsl_user_op
    def _lds128(addr: Int32, imm: int, *, loc=None, ip=None):
        """ld.shared.v4.b32; volatile, so it stays after its ring wait."""
        ptx = "ld.shared.v4.b32 {$0,$1,$2,$3}, [$4+%d];" % imm
        res = _asm(loc, ip, _i32x(4), ptx, "=r,=r,=r,=r,r", Int32(addr))
        return _words(loc, ip, res, 4)

    @dsl_user_op
    def _stg128(addr, v, *, loc=None, ip=None) -> None:
        ptx = "st.global.v4.b32 [$0], {$1,$2,$3,$4};"
        _asm(loc, ip, None, ptx, "l,r,r,r,r", addr, *(Int32(x) for x in v))

    @dsl_user_op
    def _bar_sync(bar_id: Int32, nthreads: int, *, loc=None, ip=None) -> None:
        _asm(loc, ip, None, f"bar.sync $0, {nthreads};", "r,~{memory}", Int32(bar_id))

    @dsl_user_op
    def _bar_arrive(bar_id: Int32, nthreads: int, *, loc=None, ip=None) -> None:
        _asm(loc, ip, None, f"bar.arrive $0, {nthreads};", "r,~{memory}", Int32(bar_id))

    @dsl_user_op
    def _lds(addr: Int32, imm: int, ty: str = "b32", *, loc=None, ip=None) -> Int32:
        ptx = "ld.shared.%s $0, [$1+%d];" % (ty, imm)
        return Int32(_asm(loc, ip, T.i32(), ptx, "=r,r", Int32(addr)))


def _as_cute(t: torch.Tensor, align: int, leading_dim=None):
    ct = from_dlpack(t, assumed_align=align)
    if leading_dim is not None:
        ct = ct.mark_layout_dynamic(leading_dim=leading_dim)
    return ct


def no_routes(block_size: int, device: torch.device) -> tuple:
    return (
        torch.zeros((block_size, K_DIM), dtype=torch.bfloat16, device=device),
        torch.ones((block_size,), dtype=torch.int32, device=device),
        torch.zeros((1,), dtype=torch.int32, device=device),
        torch.zeros((1,), dtype=torch.int32, device=device),
    )


def _nproj(codes: torch.Tensor) -> int:
    assert codes.shape[1] in (code_unit_bytes(1), code_unit_bytes(2)), codes.shape
    return codes.shape[1] // code_unit_bytes(1)


__all__ = [
    "CUTE_AVAILABLE",
    "code_unit_bytes",
    "no_routes",
    "repack",
    "scale_unit_bytes",
]
