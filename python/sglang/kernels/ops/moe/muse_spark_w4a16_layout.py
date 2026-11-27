# SPDX-License-Identifier: Apache-2.0
# Adapted from keell0renz/muse-open-kernel-challenge, kernels/muse_moe_w4a16.py
# (Apache-2.0, commit 890809c), and alygg77/okc-muse-spark-kernels
# kernels/muse_moe_w4a16.py (Apache-2.0, commit 6cae49a).
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Portions Copyright vjeux, https://github.com/vjeux/okc-2026
# (Apache-2.0, commit f35a41e).
"""WGS weight permutation and load-time capability checks for NVFP4 experts."""

import msgspec

import torch

# Fixed on-chip capacities, independent of request length; longer inputs are sliced.
_lay_HD = _lay_ID = 4096
_lay_TOP_K, _lay_LOCAL_EXPERTS = 8, 32
_lay_MMAX = 384
_lay_EMAX = _lay_MMAX * _lay_TOP_K
_lay_FT_T, _lay_SK_T = 64, 8
_lay_JMAX = _lay_LOCAL_EXPERTS + _lay_EMAX // _lay_FT_T + 8
_lay_RB_A, _lay_RB_B = 2 * _lay_ID // 16, _lay_HD // 16
_lay_TWO62 = 4.611686018427388e18
_lay_WGS_NS, _lay_WGS_NX = 3, 3
_lay_WGS_NT = _lay_FT_T // 8
_lay_WGS_PIECE = 8960
_lay_WGS_STG = 4 * _lay_WGS_PIECE
_lay_WGS_XS = _lay_WGS_NT * 4096
_lay_WGS_SLOTS = 160
_lay_WGS_FIXW = _lay_WGS_NT * 512
_lay_WGS_FIXF = (
    2 * _lay_WGS_SLOTS * 4 * _lay_WGS_FIXW + 2 * _lay_WGS_SLOTS * 4 + 136 * 16
)
_lay_WGS_XROWS = _lay_EMAX + 8 * _lay_JMAX
_lay_MF_CE, _lay_MF_EXIT, _lay_MF_XR, _lay_MF_XRS, _lay_MF_DA, _lay_MF_INTS = (
    0,
    64,
    128,
    96,
    384,
    4096,
)
# Relative stage costs by 8-token tile count, retained from the adapted WGS
# scheduler. These balance stream-K work; they do not alter arithmetic.
_lay_WGS_COST = (
    (112, 135, 140, 158, 173, 185, 200, 207),
    (100, 104, 115, 123, 132, 144, 156, 174),
)
_lay_WGS_UNIT_COST = (80, 70)


class _lay_SMap:
    def __init__(self):
        self.size = 0

    def add(self, name, nbytes, align=16):
        self.size = (self.size + align - 1) // align * align
        setattr(self, name, self.size)
        self.size += nbytes
        return self


class _lay_StreamK:
    def __init__(self, cost=_lay_WGS_COST, unit=_lay_WGS_UNIT_COST):
        self.cost = tuple((tuple(c) for c in cost))
        self.unit = tuple(unit)
        assert (
            len(self.cost) == 2
            and all((len(c) == 8 for c in self.cost))
            and (len(self.unit) == 2)
        )
        assert all((0 < c < 256 for c in self.cost[0] + self.cost[1]))


_lay_STREAMK = _lay_StreamK()


class _lay_Dims:
    """Capacities that depend on MMAX (tokens per launch). The default is the original 384 layout."""

    def __init__(self, mmax=_lay_MMAX):
        self.mmax = mmax
        self.emax = mmax * _lay_TOP_K
        self.jmax = _lay_LOCAL_EXPERTS + self.emax // _lay_FT_T + 8
        self.xrows = self.emax + 8 * self.jmax
        # u = job * 32 + unit must fit its field of the segment word (12 bits, 13 for the wide layout).
        self.ub = 12 if self.jmax * 32 <= 4096 else 13
        assert self.jmax * 32 <= 1 << self.ub
        if mmax == _lay_MMAX:
            self.mf = (_lay_MF_CE, _lay_MF_EXIT, _lay_MF_XR, _lay_MF_XRS, _lay_MF_DA, _lay_MF_INTS)
        else:
            xrs = -(-self.jmax // 16) * 16
            da = _lay_MF_XR + 2 * xrs
            self.mf = (0, 64, _lay_MF_XR, xrs, da, da + 2 * self.jmax * 16)
        ce, ex, xr, xrs, da, ints = self.mf
        assert ce + 64 <= ex + 1 <= xr and xr + 2 * xrs <= da and da + 2 * self.jmax * 16 <= ints
        assert xrs >= self.jmax


_lay_MMAX_WIDE = 768
# Int32 stage-cost sums: tot * (grid - 1) < 2^31 for the wide layout (checked by test_b5_models.py).
_lay_WIDE_MAX_GRID = 150
_lay_DIMS = _lay_Dims()
_lay_DIMS_WIDE = _lay_Dims(_lay_MMAX_WIDE)


def _lay_pack_seg(u, n, slot, first, ub=12):
    return u | n << ub | slot + 1 << ub + 5 | first << ub + 13


def _lay_seg_u(sg, ub=12):
    return sg & (1 << ub) - 1


def _lay_seg_n(sg, ub=12):
    return sg >> ub & 31


def _lay_seg_slot(sg, ub=12):
    return (sg >> ub + 5 & 255) - 1


def _lay_seg_first(sg, ub=12):
    return sg >> ub + 13 & 1


def _lay_pack_pd(kind, n, ps, u):
    return kind | n << 3 | ps << 8 | u << 16


def _lay_pd_kind(pd):
    return pd & 7


def _lay_pd_n(pd):
    return pd >> 3 & 31


def _lay_pd_ps(pd):
    return pd >> 8 & 255


def _lay_pd_u(pd):
    return pd >> 16


def _lay_code_pos():
    # Each nibble's four bits land in the BF16 mantissa, exponent and sign
    # positions used by the register decoder; every stored bit is used once.
    pos = {}
    for R in range(4):
        for up in range(2):
            for b, o in enumerate(
                (6 + 16 * up, 7 + 16 * up, 8 + 16 * up, 15 + 16 * up)
            ):
                d = (0, 28, 22, 18 if b == 2 else 26)[R]
                pos[R, up, b] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


def _lay_kperm_list():
    # Reorder K within 256 elements so a lane reuses one scale per load group.
    # Applying the same permutation to activations preserves the dot product.
    out = []
    for p in range(256):
        s, c = (p >> 4, p & 15)
        lg, j, t, i = (s >> 2, s & 3, c >> 1 & 3, c & 1 | c >> 3 << 1)
        out.append(16 * (4 * t + j) + 4 * lg + i)
    assert sorted(out) == list(range(256))
    return out


def _lay_routing_fields(m, nw, d=None):
    d = d or _lay_DIMS
    m.add("wc", nw * 32 * 4).add("cnt", 32 * 4).add("off", 32 * 4)
    m.add("jE", d.jmax * 4).add("jS", d.jmax * 4).add("jC", d.jmax * 4).add("nj", 16)
    m.add("eid", d.emax, 16).add("ent", d.emax * 2, 16).add("pos", d.emax * 2, 16)
    return m


def _lay_wgs_map(nw=16, dims=None):
    d = dims or _lay_DIMS
    m = _lay_SMap()
    m.add("bars", 24 * 8, 8).add("wglast", 16).add("wcp", (d.jmax + 1) * 4).add(
        "wcpB", (d.jmax + 1) * 4
    )
    m.add("jrow", (d.jmax + 1) * 4).add("tot", 16).add("wgr", 16).add("misc", 16)
    _lay_routing_fields(m, nw, d)
    m.size = (m.size + 127) // 128 * 128
    return m


class Geometry(msgspec.Struct, frozen=True):
    hidden: int
    intermediate: int
    local_experts: int
    topk: int
    local_start: int

    def supported(self):
        return (
            self.hidden == _lay_HD
            and self.intermediate == _lay_ID
            and self.local_experts == _lay_LOCAL_EXPERTS
            and self.topk == _lay_TOP_K
        )


def scales_in_domain(scales):
    """SC6 and the register decode require finite bytes in the joint domain."""
    raw = scales.contiguous().view(torch.uint8)
    return bool(((raw >= 0x40) & (raw <= 0x7E)).all())


def eligibility_reason(
    geometry,
    *,
    capability,
    dtype,
    group_size,
    moe_tp_size,
    weight_first,
    has_norm,
    backend,
    capacity,
    wide=False,
):
    checks = (
        (capability != (9, 0), "architecture"),
        (backend not in ("auto", "marlin"), "backend"),
        (not geometry.supported(), "dimensions"),
        (dtype != torch.bfloat16, "activation dtype"),
        (group_size != 16, "scale group size"),
        (moe_tp_size != 1, "expert tensor parallelism"),
        (not has_norm or not weight_first, "post-expert norm type"),
        # Two billion bytes is the auxiliary-memory budget for shared scratch/output.
        # Check before repacking: published weights have no retained Marlin copy.
        (
            capacity <= 0
            or workspace_bytes(capacity, geometry.hidden, wide) > 2_000_000_000,
            "capacity",
        ),
    )
    return next((reason for rejected, reason in checks if rejected), None)


def eligible(geometry, **options):
    return eligibility_reason(geometry, **options) is None


def workspace_bytes(capacity, hidden, wide=False):
    # The wide kernel shares s1 (its y rows end where the fix-up region starts) and grows s2; it has its own flags.
    xrows = _lay_DIMS_WIDE.xrows if wide else _lay_WGS_XROWS
    flags = _lay_MF_INTS + (_lay_DIMS_WIDE.mf[5] if wide else 0)
    return (
        4 * flags
        + 4 * (_lay_EMAX * hidden + _lay_WGS_FIXF)
        + 4 * xrows * hidden
        + 2 * capacity * hidden
        + 2 * hidden
    )


def token_slices(tokens, mmax=_lay_MMAX):
    for start in range(0, tokens, mmax):
        yield start, min(tokens, start + mmax)


def slice_kernels(tokens, wide):
    """(start, end, wide) per launch: with the wide kernel, 768-token slices and a tail <= 384 tokens on the base kernel."""
    if not wide:
        return [(a, b, False) for a, b in token_slices(tokens)]
    return [(a, b, b - a > _lay_MMAX) for a, b in token_slices(tokens, _lay_MMAX_WIDE)]


def row_order(rows, gate_up, device):
    if not gate_up:
        return torch.arange(rows, device=device)
    intermediate = rows // 2
    p = torch.arange(intermediate, device=device)
    cm = (p >> 8) * 256 + torch.tensor(_lay_kperm_list(), device=device)[p & 255]
    return torch.stack((cm.view(-1, 8), intermediate + cm.view(-1, 8)), 1).reshape(-1)


def _pack_sc6(scales):
    lead = scales.shape[:-1]
    values = scales.view(*lead, 128, 8).to(torch.int32) - 0x40
    a, b = values[..., 6], values[..., 7]
    pieces = (a & 3, (a >> 2) & 3, (a >> 4) & 3, b & 3, (b >> 2) & 3, (b >> 4) & 3)
    low = torch.stack([(values[..., n] << 2) | pieces[n] for n in range(4)], -1)
    high = torch.stack(
        [(values[..., 4 + n] << 2) | pieces[4 + n] for n in range(2)], -1
    )
    return torch.cat(
        (
            low.to(torch.uint8).reshape(*lead, 512),
            high.to(torch.uint8).reshape(*lead, 256),
        ),
        -1,
    )


def _pack_units(codes, scales, sc6):
    """Vectorize unit, stage and expert axes; bound temporary storage in repack."""
    units = codes.shape[0]
    nib = torch.stack((codes & 15, codes >> 4), -1).reshape(units * 256, 16, 256)
    perm = torch.tensor(_lay_kperm_list(), device=codes.device)
    nib = nib.index_select(2, perm).to(torch.int32)
    n = nib.view(-1, 2, 8, 8, 8, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8)
    word = torch.zeros(n.shape[:-3], dtype=torch.int32, device=codes.device)
    positions = _lay_code_pos()
    for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            for bit in range(4):
                word |= ((n[..., h, q, up] >> bit) & 1) << positions[reg, up, bit]
    word = word.view(units * 16, 8, 8, 8, 4, 4).permute(0, 1, 2, 5, 3, 4)
    word = word.contiguous().view(units, 4, 4, 16, 4, 4, 32)
    word = word.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    packed_codes = word.view(torch.uint8).view(units, 16, 4, 8192)
    sf = scales.view(torch.uint8).view(units, 4, 4, 2, 8, 16, 4, 4)
    sf = sf.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(units, 16, 4, 1024)
    return torch.cat((packed_codes, _pack_sc6(sf) if sc6 else sf), -1)


def repack(codes, scales, *, gate_up, sc6=True):
    """Reversible WGS permutation; eight units per slab bound load-time memory."""
    experts, rows, half_k = codes.shape
    assert half_k * 2 == _lay_HD and rows % 256 == 0
    assert scales.shape == (experts, rows, half_k * 2 // 16)
    if sc6 and not scales_in_domain(scales):
        raise ValueError("WGS scales must be in 0x40..0x7e")
    count = rows // 256
    output = torch.empty(
        (experts * count, 16, 4, 8960 if sc6 else 9216),
        dtype=torch.uint8,
        device=codes.device,
    )
    order = row_order(rows, gate_up, codes.device)
    # Units span experts as well as row blocks; no Python loop per expert.
    for start in range(0, experts * count, 8):
        unit = torch.arange(start, min(start + 8, experts * count), device=codes.device)
        e = unit // count
        r = order[
            (unit % count)[:, None] * 256 + torch.arange(256, device=codes.device)
        ]
        packed = _pack_units(
            codes[e[:, None], r], scales.view(torch.uint8)[e[:, None], r], sc6
        )
        output[start : start + unit.numel()].copy_(packed)
    return output


def norm_source(norm):
    """Read the same source as _get_effective_weight without allocating a GPU tensor."""
    if norm.weight is None or not norm.zero_centered_gamma:
        return norm.weight, 0.0, False
    if norm._frozen_weight is not None:
        return norm._frozen_weight, 0.0, False
    return norm.weight, norm.gain_center, True
