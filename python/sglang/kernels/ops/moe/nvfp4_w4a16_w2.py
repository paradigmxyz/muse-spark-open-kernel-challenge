"""Small-batch SM90 NVFP4 W13/W2 GEMMs with per-warp weight rings.

K is reduced eight ways in fixed order; odd final units split by K halves. Every CTA waits
for its PDL predecessor. _vote_zero pins each next ring wait and shared load after its chunk."""

from __future__ import annotations

from types import SimpleNamespace

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.moe.nvfp4_w4a16_cute import (
    EPI_SCALE,
    K_DIM,
    N_DIM,
    NCB,
    NCHUNK,
    _as_cute,
    _asm,
    _bar_sync,
    _hmul2,
    _i32x,
    _nproj,
    _words,
    code_unit_bytes,
    decode_codes,
    decode_consts,
    scale_multipliers,
    scale_unit_bytes,
)

KW = 8
NW = 2 * KW
RING = 4  # ring slots per warp
HALF = NCHUNK // 2  # chunks per group of a coop unit
BS = 8  # routes per unit
PF = 3  # activation prefetch distance in chunks
assert NCHUNK % (PF + 1) == 0  # buffers rotate with the chunks
L2_EVICT_FIRST = "0x12F0000000000000"  # CUTLASS CacheHintSm90::EVICT_FIRST


@dsl_user_op
def _cp_async(dst: Int32, src: Int64, size: int, *, loc=None, ip=None) -> None:
    cache = "cg" if size == 16 else "ca"
    ptx = f"cp.async.{cache}.shared.global.L2::cache_hint [$0], [$1], {size}, {L2_EVICT_FIRST};"
    _asm(loc, ip, None, ptx, "r,l", Int32(dst), Int64(src))


@dsl_user_op
def _mbar_init(addr: Int32, count: int, *, loc=None, ip=None) -> None:
    ptx = f"mbarrier.init.shared::cta.b64 [$0], {count};"
    _asm(loc, ip, None, ptx, "r,~{memory}", Int32(addr))


@dsl_user_op
def _mbar_arrive_on_copies(addr: Int32, *, loc=None, ip=None) -> None:
    ptx = "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];"
    _asm(loc, ip, None, ptx, "r,~{memory}", Int32(addr))


@dsl_user_op
def _mbar_wait(addr: Int32, parity: int, *, loc=None, ip=None) -> None:
    ptx = (
        "{\n .reg .pred p;\n WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [$0], %d;\n @!p bra WAIT;\n}"
        % parity
    )
    _asm(loc, ip, None, ptx, "r,~{memory}", Int32(addr))


@dsl_user_op
def _cp_async_wait_all(*, loc=None, ip=None) -> None:
    _asm(loc, ip, None, "cp.async.wait_all;", "~{memory}")


@dsl_user_op
def _fence_cta(*, loc=None, ip=None) -> None:
    """Orders the mbarrier inits before any arrive / wait."""
    _asm(loc, ip, None, "membar.cta;", "~{memory}")


@dsl_user_op
def _ldg128(
    addr: Int64,
    live: Int32,
    dst: cute.Tensor,
    off: int,
    keep: bool = False,
    *,
    loc=None,
    ip=None,
) -> None:
    """16-byte load into dst[off:off + 4] if ``live``, else zeros (``keep``: unchanged). Coherent ("ca"): ptxas
    may hoist an "nc" load above griddepcontrol.wait."""
    args = [Int64(addr), Int32(live)]
    if keep:
        args += [Int32(dst[off + i]) for i in range(4)]
        zero, cons = "", "=r,=r,=r,=r,l,r,0,1,2,3"
    else:
        zero = " mov.b32 $0, 0;\n mov.b32 $1, 0;\n mov.b32 $2, 0;\n mov.b32 $3, 0;\n"
        cons = "=&r,=&r,=&r,=&r,l,r"
    ptx = (
        "{\n .reg .pred p;\n setp.ne.s32 p, $5, 0;\n%s @p ld.global.ca.v4.u32 {$0,$1,$2,$3}, [$4];\n}"
        % zero
    )
    res = _asm(loc, ip, _i32x(4), ptx, cons, *args)
    for i, word in enumerate(_words(loc, ip, res, 4)):
        dst[off + i] = word


@dsl_user_op
def _mma16816(acc: cute.Tensor, a0, a1, a2, a3, b0, b1, *, loc=None, ip=None) -> None:
    ptx = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};"
    ops = [Int32(v) for v in (a0, a1, a2, a3, b0, b1)] + [
        Float32(acc[i]) for i in range(4)
    ]
    f32x4 = llvm.StructType.get_literal([T.f32()] * 4)
    res = _asm(loc, ip, f32x4, ptx, "=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3", *ops)
    for i in range(4):
        acc[i] = Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip))


@dsl_user_op
def _vote_zero(x: Float32, *, loc=None, ip=None) -> Int32:
    """All ones for any x, NaN included (padding rows are uninitialised), + 1: a zero that ptxas cannot fold."""
    ptx = (
        "{\n .reg .pred p, q;\n .reg .b32 a, b;\n setp.eq.f32 p, $1, $1;\n setp.neu.f32 q, $1, $1;\n"
        " vote.sync.ballot.b32 a, p, 0xffffffff;\n vote.sync.ballot.b32 b, q, 0xffffffff;\n"
        " or.b32 a, a, b;\n add.s32 $0, a, 1;\n}"
    )
    return Int32(_asm(loc, ip, T.i32(), ptx, "=r,f", Float32(x)))


@dsl_user_op
def _warp_sync(*, loc=None, ip=None) -> None:
    """A scheduling fence between chunks."""
    ptx = "{\n .reg .b32 m;\n activemask.b32 m;\n bar.warp.sync m;\n}"
    _asm(loc, ip, None, ptx, "~{memory}")


def _unit_src(st, expert, chunk):
    if not st.LEAN:
        return expert, chunk
    unit = Int64(expert) * (NCB * NCHUNK) + Int64(chunk)
    return (
        st.code0 + unit * code_unit_bytes(st.NP),
        st.field0 + unit * scale_unit_bytes(st.NP),
    )


def _issue(st, slot, src, c):
    NP, CU, SU = st.NP, code_unit_bytes(st.NP), scale_unit_bytes(st.NP)
    dst = st.ring0 + slot * st.PIECE
    if st.LEAN:
        fsrc = src[1] + c * SU
        src = src[0] + c * CU
    else:
        expert, chunk = src[0], src[1] + c
        src = st.code0 + (Int64(expert) * (NCB * NCHUNK * CU) + chunk * CU)
        fsrc = st.field0 + (Int64(expert) * (NCB * NCHUNK * SU) + chunk * SU)
    for h in range(2):
        for p in range(NP):
            _cp_async(
                dst + (h * NP + p) * 512 + st.lane * 16,
                src + (h * 8 * NP + p) * 512,
                16,
            )
    if NP == 1:
        _cp_async(dst + 1024 + st.lane * 4, fsrc, 4)
    else:
        for h in range(2):
            _cp_async(dst + 2048 + h * 128 + st.lane * 4, fsrc + h * 1024, 4)
    _mbar_arrive_on_copies(st.bar0 + slot * 8)


def _load_h(st, buf, which, chunk):
    base = st.h_words + (st.rows[which] * (K_DIM // 2) + st.hq0 + chunk * 256)
    _ldg128(base.toint(), st.live[which], buf, 0, st.LEAN)
    _ldg128((base + 4).toint(), st.live[which], buf, 4, st.LEAN)


def _compute(st, cur, slot, parity):
    """One chunk from ring ``slot``; ``st.dep`` pins the chunk order."""
    _mbar_wait(st.bar0 + slot * 8 + st.dep[0], parity)
    cute.arch.sync_warp()
    lane_d = st.lane + st.dep[0]
    NP = st.NP
    for q in range(2 * NP):
        cute.autovec_copy(
            st.sCodes[None, lane_d, q % NP, q // NP, slot, st.w], st.cw[q]
        )
    consts = decode_consts()
    if NP == 1:
        pair = lane_d >> 1 if st.LEAN else lane_d // 2
        fws = [
            Int32(
                cute.arch.prmt(
                    st.sFields[pair, 0, slot, st.w],
                    st.sFields[pair, 1, slot, st.w],
                    st.sel_fields,
                )
            )
        ]
    else:
        fws = [st.sFields[lane_d, h, slot, st.w] for h in range(2)]
    bc = []
    for fw in fws:
        rows_g, rows_g8, next_g, next_g8 = scale_multipliers(fw, consts)
        bc += [(rows_g, rows_g8), (next_g, next_g8)]
    for j in range(4):
        frags = []
        for q in range(2 * NP):
            o0, o1, o2, o3 = decode_codes(st.cw[q][j], consts)
            frags.append(
                (
                    _hmul2(o0, bc[q][0]),
                    _hmul2(o1, bc[q][1]),
                    _hmul2(o2, bc[q][0]),
                    _hmul2(o3, bc[q][1]),
                )
            )
        for q in range(2 * NP):
            _mma16816(st.accs[q], *frags[q], cur[2 * j], cur[2 * j + 1])
    dsum = st.accs[0][0]
    for q in range(1, 2 * NP):
        dsum = dsum + st.accs[q][0]
    st.dep[0] = _vote_zero(dsum)
    _warp_sync()  # all lanes are done with the slot before its refill


def _stash(st, par):
    for q in range(2 * st.NP):
        for r in range(4):
            column = 16 * (q // st.NP) + st.g + 8 * (r // 2)
            st.sRed[column, 2 * st.t + r % 2, st.kw, st.grp, par, q % st.NP] = st.accs[
                q
            ][r]


def _k_sum(st, s, token, grp, par, proj):
    for k in range(KW):
        s = s + st.sRed[st.lane, token, k, grp, par, proj]
    return s


def _coop_sum(st, token, par0, par1, proj):
    return _k_sum(
        st, _k_sum(st, Float32(0.0), token, 0, par0, proj), token, 1, par1, proj
    )


def _silu_mul(gate, up):
    return gate / (Float32(1.0) + cute.arch.exp(-gate)) * up


class _RingGemmKernel:
    def __init__(self, gated: bool):
        self.NP = 2 if gated else 1
        # Same arithmetic/order; padding rows need no per-chunk re-zeroing.
        self.LEAN = not gated

    @cute.jit
    def __call__(
        self,
        mCodes: cute.Tensor,
        mScales: cute.Tensor,
        mH: cute.Tensor,  # bf16 [rows, 4096] by sorted position
        mSorted: cute.Tensor,  # int32: route per sorted position (numel = padding)
        mBlockE: cute.Tensor,  # int32: local expert per align block
        mNumPadded: cute.Tensor,
        mOut: cute.Tensor,  # bf16: W2 by route, W13 by sorted position
        mGs: cute.Tensor,  # fp32 [E]
        numel: Int32,
        stream: cuda.CUstream,
    ):
        # 512 threads at 1 CTA / SM: 128 registers
        self.kernel(
            mCodes, mScales, mH, mSorted, mBlockE, mNumPadded, mOut, mGs, numel
        ).launch(
            grid=[NCB, 1, 1],
            block=[NW * 32, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        mCodes: cute.Tensor,
        mScales: cute.Tensor,
        mH: cute.Tensor,
        mSorted: cute.Tensor,
        mBlockE: cute.Tensor,
        mNumPadded: cute.Tensor,
        mOut: cute.Tensor,
        mGs: cute.Tensor,
        numel: Int32,
    ):
        NP = self.NP
        PIECE = 2 * NP * (512 + 64)
        tidx, _, _ = cute.arch.thread_idx()
        w = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cb, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        g = lane // 4
        t = lane % 4
        grp = w // KW
        kw = w % KW

        smem = utils.SmemAllocator()
        sSlots = smem.allocate_tensor(Uint8, cute.make_layout((PIECE, RING, NW)), 128)
        sRed = smem.allocate_tensor(
            Float32, cute.make_layout((33, BS, KW, 2, 2, NP)), 16
        )
        sBar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((RING, NW)), 8)

        ring_words = cute.recast_ptr(sSlots.iterator, dtype=Int32)
        sCodes = cute.make_tensor(
            ring_words,
            cute.make_layout(
                (4, 32, NP, 2, RING, NW),
                stride=(1, 4, 128, 128 * NP, PIECE // 4, PIECE // 4 * RING),
            ),
        )
        sFields = cute.make_tensor(
            ring_words + 256 * NP,
            cute.make_layout(
                (16 * NP, 2, RING, NW),
                stride=(1, 16 * NP, PIECE // 4, PIECE // 4 * RING),
            ),
        )
        ring0 = sSlots.iterator.toint() + w * (RING * PIECE)
        bar0 = sBar.iterator.toint() + w * (RING * 8)
        if lane == 0:
            for slot in cutlass.range_constexpr(RING):
                _mbar_init(bar0 + slot * 8, 32)
        _fence_cta()
        cute.arch.sync_warp()

        code0 = mCodes.iterator.toint() + (
            cb * NCHUNK * code_unit_bytes(NP) + kw * 512 * NP + lane * 16
        )
        field0 = mScales.iterator.toint()
        if const_expr(NP == 1):
            cb_fields = cb * NCHUNK * scale_unit_bytes(1)
            field0 = field0 + (
                cb_fields + kw * 64 + (lane // 16) * 512 + (lane % 16) * 4
            )
        else:
            field0 = field0 + (cb * NCHUNK * scale_unit_bytes(2) + kw * 128 + lane * 4)
        h_words = cute.recast_ptr(mH.iterator, dtype=Int32)
        hq0 = kw * 32 + t * 8
        sel_fields = Int32(0x5410 + (lane % 2) * 0x2222)

        accs = [cute.make_rmem_tensor((4,), Float32) for _ in range(2 * NP)]
        xb = [cute.make_rmem_tensor((8,), Int32) for _ in range(PF + 1)]
        if const_expr(self.LEAN):
            for b in xb:
                b.fill(0)  # padding rows then hold zeros or an earlier row's values
        cw = [cute.make_rmem_tensor((4,), Int32) for _ in range(2 * NP)]
        rows = cute.make_rmem_tensor((2,), Int32)
        live = cute.make_rmem_tensor((2,), Int32)
        dep = cute.make_rmem_tensor((1,), Int32)
        dep[0] = Int32(0)
        col = cb * 32 + lane

        st = SimpleNamespace(
            lane=lane,
            g=g,
            t=t,
            w=w,
            kw=kw,
            grp=grp,
            NP=NP,
            PIECE=PIECE,
            ring0=ring0,
            bar0=bar0,
            code0=code0,
            field0=field0,
            h_words=h_words,
            hq0=hq0,
            sel_fields=sel_fields,
            accs=accs,
            cw=cw,
            rows=rows,
            live=live,
            dep=dep,
            sCodes=sCodes,
            sFields=sFields,
            sRed=sRed,
            LEAN=self.LEAN,
        )

        cute.arch.griddepcontrol_launch_dependents()
        # the align precedes the previous kernel: safe before the wait
        num_units = mNumPadded[0] // BS
        if num_units == 0:
            cute.arch.griddepcontrol_wait()  # every CTA waits
        else:
            coop = num_units % 2
            regular = num_units - coop
            mine = (regular - grp + 1) // 2
            last = num_units - 1
            in_reg = grp < regular
            first = cutlass.select_(in_reg, grp, last)
            first_chunk = cutlass.select_(in_reg, Int32(0), grp * HALF)
            src_first = _unit_src(st, mBlockE[first], first_chunk)
            for c in cutlass.range_constexpr(RING - 1):
                _issue(st, c, src_first, c)
            rows[0] = first * BS + g
            live[0] = Int32(mSorted[rows[0]] < numel)
            cute.arch.griddepcontrol_wait()
            for c in cutlass.range_constexpr(PF):
                _load_h(st, xb[c], 0, first_chunk + c)

            for i in cutlass.range(mine):
                unit = grp + 2 * i
                e = mBlockE[unit]
                has_next = unit + 2 < regular
                nxt = cutlass.select_(has_next, unit + 2, last)
                nxt_chunk = cutlass.select_(has_next, Int32(0), coop * (grp * HALF))
                refill_next = cutlass.select_(has_next, Int32(1), coop)
                e_next = mBlockE[nxt]
                src = _unit_src(st, e, 0)
                rows[1] = nxt * BS + g
                live[1] = Int32(mSorted[rows[1]] < numel)
                for q in cutlass.range_constexpr(2 * NP):
                    accs[q].fill(0.0)
                for c in cutlass.range_constexpr(NCHUNK):
                    if const_expr(c + PF < NCHUNK):
                        _load_h(st, xb[(c + PF) % (PF + 1)], 0, c + PF)
                    else:
                        _load_h(
                            st, xb[(c + PF) % (PF + 1)], 1, nxt_chunk + c + PF - NCHUNK
                        )
                    if const_expr(c + RING - 1 < NCHUNK):
                        _issue(st, (c + RING - 1) % RING, src, c + RING - 1)
                    else:
                        if const_expr(c + RING - 1 == NCHUNK):
                            src_next = _unit_src(st, e_next, nxt_chunk)
                        if refill_next != 0:
                            _issue(
                                st,
                                (c + RING - 1) % RING,
                                src_next,
                                c + RING - 1 - NCHUNK,
                            )
                    _compute(st, xb[c % (PF + 1)], c % RING, (c // RING) % 2)
                rows[0] = rows[1]
                live[0] = live[1]
                par = i % 2
                _stash(st, par)
                _bar_sync(1 + grp, KW * 32)
                gsc = mGs[e] * Float32(EPI_SCALE)
                route = mSorted[unit * BS + kw]
                if route < numel:
                    if const_expr(NP == 1):
                        s = _k_sum(st, Float32(0.0), kw, grp, par, 0)
                        mOut[route, col] = (s * gsc).to(BFloat16)
                    else:
                        s0 = _k_sum(st, Float32(0.0), kw, grp, par, 0)
                        s1 = _k_sum(st, Float32(0.0), kw, grp, par, 1)
                        mOut[unit * BS + kw, col] = _silu_mul(s0 * gsc, s1 * gsc).to(
                            BFloat16
                        )

            if coop != 0:
                e = mBlockE[last]
                src = _unit_src(st, e, grp * HALF)
                for q in cutlass.range_constexpr(2 * NP):
                    accs[q].fill(0.0)
                for c in cutlass.range_constexpr(HALF):
                    if const_expr(c + PF < HALF):
                        _load_h(st, xb[(c + PF) % (PF + 1)], 0, grp * HALF + c + PF)
                    if const_expr(c + RING - 1 < HALF):
                        _issue(st, (c + RING - 1) % RING, src, c + RING - 1)
                    _compute(st, xb[c % (PF + 1)], c % RING, 0)
                _stash(st, mine % 2)
                _bar_sync(3, NW * 32)
                par0 = ((regular + 1) // 2) % 2
                par1 = (regular // 2) % 2
                if w < BS:
                    route = mSorted[last * BS + w]
                    if route < numel:
                        if const_expr(NP == 1):
                            s = _coop_sum(st, w, par0, par1, 0)
                            mOut[route, col] = (s * mGs[e] * Float32(EPI_SCALE)).to(
                                BFloat16
                            )
                        else:
                            gsc = mGs[e] * Float32(EPI_SCALE)
                            s0 = _coop_sum(st, w, par0, par1, 0)
                            s1 = _coop_sum(st, w, par0, par1, 1)
                            mOut[last * BS + w, col] = _silu_mul(s0 * gsc, s1 * gsc).to(
                                BFloat16
                            )
            _cp_async_wait_all()


_COMPILED: dict = {}


def ring_gemm(
    weight: tuple[torch.Tensor, torch.Tensor],
    x_sorted: torch.Tensor,
    sorted_ids: torch.Tensor,
    block_expert_ids: torch.Tensor,
    num_padded: torch.Tensor,
    out: torch.Tensor,
    global_scale: torch.Tensor,
    block_size: int,
    numel: int,
) -> torch.Tensor:
    """Routed expert GEMM of 8-route align blocks (padding rows untouched); PDL dependent of the ``x_sorted`` writer."""
    codes, scales = weight
    gated = _nproj(codes) == 2
    assert scales.shape[1] == scale_unit_bytes(2 if gated else 1)
    assert (
        block_size == 8
        and x_sorted.shape[1] == K_DIM
        and x_sorted.shape[0] % block_size == 0
        and out.shape[1] == N_DIM
    )
    args = (
        *(_as_cute(t, 128) for t in weight),
        _as_cute(x_sorted, 16, 1),
        _as_cute(sorted_ids, 4, 0),
        _as_cute(block_expert_ids, 4, 0),
        _as_cute(num_padded, 4),
        _as_cute(out, 16, 1),
        _as_cute(global_scale, 4),
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (gated, tuple(codes.shape), tuple(global_scale.shape), codes.device.index)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(
            _RingGemmKernel(gated), *args, Int32(numel), stream
        )
    _COMPILED[key](*args, Int32(numel), stream)
    return out


__all__ = ["ring_gemm"]
