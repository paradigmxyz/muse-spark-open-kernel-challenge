# SPDX-License-Identifier: Apache-2.0
# Adapted from keell0renz/muse-open-kernel-challenge, kernels/muse_moe_w4a16.py
# (Apache-2.0, commit 890809c), and alygg77/okc-muse-spark-kernels
# kernels/muse_moe_w4a16.py (Apache-2.0, commit 6cae49a).
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Portions Copyright vjeux, https://github.com/vjeux/okc-2026
# (Apache-2.0, commit f35a41e).
"""SM90 WGS instruction wrappers used by the NVFP4 expert kernel."""

import cutlass
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_ptx_L2_EVICT_FIRST = 0x12F0000000000000
_ptx_L2_EVICT_LAST = 0x14F0000000000000


def _ptx_v(x, loc, ip):
    if isinstance(x, bool):
        x = cutlass.Int32(int(x))
    elif isinstance(x, int):
        x = cutlass.Int32(x)
    elif isinstance(x, float):
        x = cutlass.Float32(x)
    return x.ir_value(loc=loc, ip=ip)


def _ptx_asm(ret, args, ptx, cons, loc, ip, side=True):
    return llvm.inline_asm(
        ret,
        [_ptx_v(a, loc, ip) for a in args],
        ptx,
        cons,
        has_side_effects=side,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


def _ptx_struct(*types):
    return ir.Type.parse("!llvm.struct<(" + ",".join(types) + ")>")


def _ptx_ex(st, n, ty, cast):
    return tuple((cast(llvm.extractvalue(ty(), st, [i])) for i in range(n)))


@dsl_user_op
def _ptx_mbar_init(bar, count, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [bar, count],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ptx_mbar_wait(bar, parity, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [bar, parity],
        "{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n@!p bra WAIT;\n}",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ptx_mbar_arrive(bar, *, loc=None, ip=None):
    _ptx_asm(
        None, [bar], "mbarrier.arrive.shared::cta.b64 _, [$0];", "r,~{memory}", loc, ip
    )


@dsl_user_op
def _ptx_mbar_expect_tx(bar, nbytes, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [bar, nbytes],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ptx_bulk_g2s(dst, src, nbytes, bar, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [dst, src, nbytes, bar],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ptx_bulk_g2s_hint(dst, src, nbytes, bar, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [dst, src, nbytes, bar, cutlass.Int64(_ptx_L2_EVICT_FIRST)],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1], $2, [$3], $4;",
        "r,l,r,r,l,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ptx_fence_proxy_async_global(*, loc=None, ip=None):
    _ptx_asm(None, [], "fence.proxy.async.global;", "~{memory}", loc, ip)


@dsl_user_op
def _ptx_fence_mbar_init(*, loc=None, ip=None):
    _ptx_asm(None, [], "fence.mbarrier_init.release.cluster;", "~{memory}", loc, ip)


@dsl_user_op
def _ptx_fence_acq_rel_gpu(*, loc=None, ip=None):
    _ptx_asm(None, [], "fence.acq_rel.gpu;", "~{memory}", loc, ip)


@dsl_user_op
def _ptx_bar_sync(bar_id, nthreads, *, loc=None, ip=None):
    _ptx_asm(None, [bar_id, nthreads], "bar.sync $0, $1;", "r,r,~{memory}", loc, ip)


@dsl_user_op
def _ptx_prefetch_l2(ptr, *, loc=None, ip=None):
    _ptx_asm(None, [ptr], "prefetch.global.L2 [$0];", "l,~{memory}", loc, ip)


@dsl_user_op
def _ptx_nanosleep(ns, *, loc=None, ip=None):
    _ptx_asm(None, [ns], "nanosleep.u32 $0;", "r,~{memory}", loc, ip)


@dsl_user_op
def _ptx_ldg_u32(ptr, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(), [ptr], "ld.global.nc.u32 $0, [$1];", "=r,l", loc, ip, side=False
        )
    )


@dsl_user_op
def _ptx_ldg_u16(ptr, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(), [ptr], "ld.global.nc.u16 $0, [$1];", "=r,l", loc, ip, side=False
        )
    )


@dsl_user_op
def _ptx_ld_f32(ptr, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(T.f32(), [ptr], "ld.global.f32 $0, [$1];", "=f,l", loc, ip, side=True)
    )


@dsl_user_op
def _ptx_ldg_v4(ptr, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct("i32", "i32", "i32", "i32"),
        [ptr],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_ex(st, 4, T.i32, cutlass.Int32)


@dsl_user_op
def _ptx_ldcg_v4(ptr, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct("i32", "i32", "i32", "i32"),
        [ptr],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_ex(st, 4, T.i32, cutlass.Int32)


@dsl_user_op
def _ptx_ldcg_v4_f32(ptr, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct("f32", "f32", "f32", "f32"),
        [ptr],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_ex(st, 4, T.f32, cutlass.Float32)


@dsl_user_op
def _ptx_ld_acquire(ptr, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(),
            [ptr],
            "ld.acquire.gpu.global.b32 $0, [$1];",
            "=r,l,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ptx_stg_b16_keep(ptr, v, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [ptr, v, cutlass.Int64(_ptx_L2_EVICT_LAST)],
        "{\n.reg .b16 t;\ncvt.u16.u32 t, $1;\nst.global.L2::cache_hint.b16 [$0], t, $2;\n}",
        "l,r,l,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ptx_stg_b32(ptr, v, *, loc=None, ip=None):
    _ptx_asm(None, [ptr, v], "st.global.b32 [$0], $1;", "l,r,~{memory}", loc, ip)


@dsl_user_op
def _ptx_stg_v4(ptr, vals, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [ptr, *vals],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ptx_atom_acq_rel_add_s32(ptr, v, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(),
            [ptr, v],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ptx_atom_inc_u32(ptr, limit, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(),
            [ptr, limit],
            "atom.global.inc.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ptx_red_release_add_s32(ptr, v, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [ptr, v],
        "red.release.gpu.global.add.s32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ptx_red_add_v4_f32(ptr, vals, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [ptr, *vals],
        "red.global.add.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ptx_lds_s32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(T.i32(), [addr], "ld.shared.s32 $0, [$1];", "=r,r,~{memory}", loc, ip)
    )


@dsl_user_op
def _ptx_lds_s16(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(T.i32(), [addr], "ld.shared.s16 $0, [$1];", "=r,r,~{memory}", loc, ip)
    )


@dsl_user_op
def _ptx_lds_s8(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(T.i32(), [addr], "ld.shared.s8 $0, [$1];", "=r,r,~{memory}", loc, ip)
    )


@dsl_user_op
def _ptx_lds_f32(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(T.f32(), [addr], "ld.shared.f32 $0, [$1];", "=f,r,~{memory}", loc, ip)
    )


@dsl_user_op
def _ptx_lds_v4(addr, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct("i32", "i32", "i32", "i32"),
        [addr],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        loc,
        ip,
    )
    return _ptx_ex(st, 4, T.i32, cutlass.Int32)


@dsl_user_op
def _ptx_lds_u16(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(T.i32(), [addr], "ld.shared.u16 $0, [$1];", "=r,r,~{memory}", loc, ip)
    )


@dsl_user_op
def _ptx_lds_volatile(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(),
            [addr],
            "ld.volatile.shared.s32 $0, [$1];",
            "=r,r,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ptx_sts_b32(addr, v, *, loc=None, ip=None):
    _ptx_asm(None, [addr, v], "st.shared.b32 [$0], $1;", "r,r,~{memory}", loc, ip)


@dsl_user_op
def _ptx_sts_b16(addr, v, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [addr, v],
        "{\n.reg .b16 t;\ncvt.u16.u32 t, $1;\nst.shared.b16 [$0], t;\n}",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ptx_sts_f32(addr, v, *, loc=None, ip=None):
    _ptx_asm(None, [addr, v], "st.shared.f32 [$0], $1;", "r,f,~{memory}", loc, ip)


@dsl_user_op
def _ptx_sts_v4_b32_char4(addr, c0, c1, c2, c3, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [addr, c0, c1, c2, c3],
        "{\n.reg .b32 w, t;\nand.b32 w, $1, 0xFF;\nand.b32 t, $2, 0xFF;\nshl.b32 t, t, 8;\nor.b32 w, w, t;\nand.b32 t, $3, 0xFF;\nshl.b32 t, t, 16;\nor.b32 w, w, t;\nshl.b32 t, $4, 24;\nor.b32 w, w, t;\nst.shared.b32 [$0], w;\n}",
        "r,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ptx_match_any(v, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(), [v], "match.any.sync.b32 $0, $1, 0xffffffff;", "=r,r", loc, ip
        )
    )


@dsl_user_op
def _ptx_popc(v, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(T.i32(), [v], "popc.b32 $0, $1;", "=r,r", loc, ip, side=False)
    )


@dsl_user_op
def _ptx_ctz(v, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(),
            [v],
            "{\n.reg .b32 r;\nbrev.b32 r, $1;\nbfind.shiftamt.u32 $0, r;\n}",
            "=r,r",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _ptx_shfl_up(v, d, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(),
            [v, d],
            "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ptx_shfl_idx(v, lane, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(),
            [v, lane],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ptx_shfl_xor_f32(v, d, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(
            T.f32(),
            [v, d],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ptx_hmul2_bcast(r, s, hi: bool, *, loc=None, ip=None):
    half = "high,high" if hi else "low,low"
    return cutlass.Int32(
        _ptx_asm(
            T.i32(),
            [r, s],
            "{\n.reg .b16 low,high;\n.reg .b32 t;\nmov.b32 {low,high}, $2;\nmov.b32 t, {"
            + half
            + "};\nmul.bf16x2 $0, $1, t;\n}",
            "=r,r,r",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _ptx_fmul(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(T.f32(), [a, b], "mul.f32 $0, $1, $2;", "=f,f,f", loc, ip, side=False)
    )


@dsl_user_op
def _ptx_fadd(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(T.f32(), [a, b], "add.f32 $0, $1, $2;", "=f,f,f", loc, ip, side=False)
    )


@dsl_user_op
def _ptx_silu_div(gt, up, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(
            T.f32(),
            [gt, up],
            "{\n.reg .f32 t, e, d;\nmul.f32 t, $1, 0fBFB8AA3B;\nex2.approx.ftz.f32 e, t;\nadd.f32 d, e, 0f3F800000;\ndiv.approx.ftz.f32 t, $1, d;\nmul.f32 $0, t, $2;\n}",
            "=f,f,f",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _ptx_rsqrt_approx(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(T.f32(), [x], "rsqrt.approx.f32 $0, $1;", "=f,f", loc, ip, side=False)
    )


@dsl_user_op
def _ptx_cvt_bf16_rn(x, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(),
            [x],
            "{\n.reg .b16 t;\ncvt.rn.bf16.f32 t, $1;\ncvt.u32.u16 $0, t;\n}",
            "=r,f",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _ptx_cvt_bf16x2_rn(lo, hi, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(
            T.i32(),
            [hi, lo],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _ptx_f2i_rz(x, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(T.i32(), [x], "cvt.rzi.s32.f32 $0, $1;", "=r,f", loc, ip, side=False)
    )


@dsl_user_op
def _ptx_i2f(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(T.f32(), [x], "cvt.rn.f32.s32 $0, $1;", "=f,r", loc, ip, side=False)
    )


@dsl_user_op
def _ptx_fdiv_approx(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(
            T.f32(), [a, b], "div.approx.f32 $0, $1, $2;", "=f,f,f", loc, ip, side=False
        )
    )


@dsl_user_op
def _ptx_imin(a, b, *, loc=None, ip=None):
    return cutlass.Int32(
        _ptx_asm(T.i32(), [a, b], "min.s32 $0, $1, $2;", "=r,r,r", loc, ip, side=False)
    )


@dsl_user_op
def _ptx_bf16_to_f32(bits, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(
            T.f32(),
            [bits],
            "{\n.reg .b32 t;\nshl.b32 t, $1, 16;\nmov.b32 $0, t;\n}",
            "=f,r",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _ptx_threadfence_block(*, loc=None, ip=None):
    _ptx_asm(None, [], "fence.sc.cta;", "~{memory}", loc, ip)


@dsl_user_op
def _ptx_bf16_lo(word, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(
            T.f32(),
            [word],
            "{\n.reg .b32 t;\nshl.b32 t, $1, 16;\nmov.b32 $0, t;\n}",
            "=f,r",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _ptx_bf16_hi(word, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(
            T.f32(),
            [word],
            "{\n.reg .b32 t;\nand.b32 t, $1, 0xFFFF0000;\nmov.b32 $0, t;\n}",
            "=f,r",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _ptx_wgmma_rs(ntt: int, acc, a, desc, *, loc=None, ip=None):
    n = 4 * ntt
    outs = ", ".join((f"${i}" for i in range(n)))
    ins = ", ".join((f"${n + i}" for i in range(4)))
    ptx = f"wgmma.mma_async.sync.aligned.m64n{8 * ntt}k16.f32.bf16.bf16 {{{outs}}}, {{{ins}}}, ${n + 4}, {(0 if acc is None else 1)}, 1, 1, 0;"
    cons = (
        ",".join(["=f"] * n)
        + ",r,r,r,r,l"
        + ("" if acc is None else "," + ",".join((str(i) for i in range(n))))
    )
    args = [*a, desc] + ([] if acc is None else list(acc))
    st = _ptx_asm(_ptx_struct(*["f32"] * n), args, ptx, cons + ",~{memory}", loc, ip)
    return _ptx_ex(st, n, T.f32, cutlass.Float32)
