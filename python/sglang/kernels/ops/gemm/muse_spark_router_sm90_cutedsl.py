"""CuTe DSL SM90 router for MuseSpark: ``logits[m, E] = x[m, K] @ w[E, K]^T`` with the FP32 weight as two BF16 halves.

The weight is split in registers exactly as the stock ``forward_split2`` builds its copies (``hi = bf16(w)``,
``lo = bf16(w - hi)``), so no extra weight copy exists. Every ``mma.sync.m16n8k16`` multiplies 16 experts by 8 tokens:
``main += hi . x`` and ``corr += lo . x``, and ``logits = main + corr`` in FP32 as the stock sum of two GEMMs.
FP32 ``x`` (the router input the boundary kernel writes for m <= 8) is split the same way (``x = xh + xl``) and ``corr``
also takes ``hi . xl``: at least as precise as the stock TF32 GEMV; BF16 ``x`` (m > 8) matches the stock hi/lo GEMMs.

Reduction order is fixed, never an atomic: a CTA is 8 warps x 8 slabs of 16 k for 16 experts; warps are added in
order 0..7 in shared memory, then the 8 CTAs of a cluster (each 1/8 of K) are added in rank order through
distributed shared memory. A logit depends only on (w row, x row), not on m, on the padding or on the rank.

With PDL every weight load is issued before ``griddepcontrol.wait``; x is only read after it.

``SGLANG_MUSE_SPARK_ROUTER_SM90_PAD_SMEM`` (read at every call) selects a variant with the same sums in the same order
whose two shared buffers have a row stride of 20 floats instead of the column-major CuTe layout (16-way bank conflicts):
the fragment stores, the warp-sum loads, the partial stores and the cluster loads each touch 32 different banks. Only
which thread handles which (token, expert) output changes (the token bits are permuted), never the order of an add.
"""

import logging
from functools import cache
from typing import Optional

import torch

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Measured on an H200: with BF16 x the kernel gives the stock hi/lo top-8 on every token. In the layer, where the
# pooler runs beside it on the other stream, it saves 5-6 us at 32 tokens but costs 9 us at 128 (both kernels share
# the SMs), so it stops at 32. With FP32 x (m <= 8) it is slower than the stock TF32 GEMV and its top-8 differs from
# stock's on about 1 % of tokens, so that flavor is off (0).
MAX_TOKENS = 32  # tokens per call; above, the stock hi/lo GEMMs run
MAX_TOKENS_FP32 = 0  # FP32 x (router_input, m <= 8): stock
_ROWS = 16  # experts per CTA (the mma M)
_WARPS = 8
_CLUSTER = 8  # CTAs along K, reduced in rank order through DSMEM
_SLAB = 16  # k of one mma
# K is a multiple of this (one 16-k slab per warp of every CTA of a cluster)
_K_STEP = _CLUSTER * _WARPS * _SLAB
_MAX_SLABS = 8
_PAD_ROW = 20  # padded row stride (floats) of the shared buffers: 20 * 2 = 8 and 20 * 4 = 16 mod the 32 banks

# True only after every rank compiled the kernel and passed the self-check (see ``warm_up_sm90``).
_enabled = False


@cache
def _is_sm90(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (9, 0)


def _supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    """FP32 weight [E, K] with E % 16 == 0 and K % 1024 == 0; FP32 x (m <= 8) or BF16 x (m <= MAX_TOKENS)."""
    if not (
        x.is_cuda
        and w.is_cuda
        and x.device == w.device
        and x.dim() == 2
        and w.dim() == 2
    ):
        return False
    m, k = x.shape
    if (
        w.dtype != torch.float32
        or not w.is_contiguous()
        or w.data_ptr() % 16
        or k != w.shape[1]
    ):
        return False
    if w.shape[0] % _ROWS or k % _K_STEP or k // _K_STEP > _MAX_SLABS:
        return False
    if x.dtype == torch.float32:
        ok = m <= MAX_TOKENS_FP32 and x.stride(0) % 4 == 0
    else:
        ok = x.dtype == torch.bfloat16 and m <= MAX_TOKENS and x.stride(0) % 8 == 0
    return (
        ok
        and m >= 1
        and x.stride(1) == 1
        and x.data_ptr() % 16 == 0
        and _is_sm90(x.device.index)
    )


def router_sm90_or_none(x: torch.Tensor, w: torch.Tensor) -> Optional[torch.Tensor]:
    """``x @ w.T`` as FP32 ``[m, E]``, or None when the stock path must run (not enabled, ineligible, or failed)."""
    global _enabled
    # The switch is read at call time too, so the stock hi/lo GEMMs can be compared in one process.
    if not _enabled or not envs.SGLANG_ENABLE_MUSE_SPARK_ROUTER_SM90.get() or not _supported(x, w):
        return None
    try:
        return router_sm90(x, w)
    except Exception as exc:  # one line, then stock for good
        _enabled = False
        logger.warning("SM90 CuTe router disabled, using the stock router: %r", exc)
        return None


def router_sm90(
    x: torch.Tensor, w: torch.Tensor, use_pdl: Optional[bool] = None
) -> torch.Tensor:
    """``x @ w.T`` as a contiguous FP32 ``[m, E]`` tensor; ``x`` must pass ``_supported``."""
    if use_pdl is None:
        use_pdl = is_arch_support_pdl()
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    with torch.cuda.device(
        x.device
    ):  # the launching thread needs the device's context current
        _compile(x.dtype == torch.float32, w.shape[1], bool(use_pdl))(x, w, out)
    return out


def _compile(x_fp32: bool, hidden: int, use_pdl: bool):
    """The compiled kernel of the variant the env selects now (both variants give the same bits)."""
    return _compile_variant(
        x_fp32, hidden, use_pdl, envs.SGLANG_MUSE_SPARK_ROUTER_SM90_PAD_SMEM.get()
    )


def warm_up_sm90(w: torch.Tensor) -> bool:
    """Compile both x flavors and check them on the real weight (eager, before any CUDA graph capture).

    Checks against FP64 logits, that a second run gives the same bits, and that a logit does not depend on its row
    position, on m or on the chunk it falls in. Returns False (with one log line) instead of raising; the caller
    enables the kernel with ``set_enabled_sm90`` only if every rank returned True.
    """
    try:
        gen = torch.Generator(device=w.device).manual_seed(0)
        w64 = w.double()
        for dtype, tokens in ((torch.float32, 8), (torch.bfloat16, MAX_TOKENS)):
            if dtype == torch.float32 and MAX_TOKENS_FP32 == 0:
                continue
            x = (
                torch.randn(tokens, w.shape[1], device=w.device, generator=gen) * 4
            ).to(dtype)
            if not _supported(x, w):
                raise RuntimeError(f"weight {tuple(w.shape)} {w.dtype} not supported")
            out = router_sm90(x, w)
            ref = x.double() @ w64.T
            bound = x.double().abs() @ w64.abs().T
            if not ((out.double() - ref).abs() <= 1e-4 * bound).all():
                raise RuntimeError(
                    f"{dtype} logits differ from FP64 beyond 1e-4 of sum|x w|"
                )
            rev = torch.arange(tokens - 1, -1, -1, device=w.device)
            same = (
                torch.equal(router_sm90(x, w), out)
                and torch.equal(router_sm90(x[rev].contiguous(), w), out[rev])
                and torch.equal(
                    router_sm90(x[: tokens // 2 + 1].contiguous(), w),
                    out[: tokens // 2 + 1],
                )
            )
            if not same:
                raise RuntimeError(
                    f"{dtype} logits not bit-identical across runs, row positions or m"
                )
        torch.cuda.synchronize(w.device)
        return True
    except Exception as exc:
        logger.warning("SM90 CuTe router unavailable, using the stock router: %r", exc)
        return False


def set_enabled_sm90(enabled: bool) -> None:
    global _enabled
    _enabled = enabled


@cache
def _compile_variant(x_fp32: bool, hidden: int, use_pdl: bool, pad: bool = False):
    import cutlass
    import cutlass.cute as cute

    kernel = _kernel_type()(x_fp32, hidden, use_pdl, pad)
    x_type = cutlass.Float32 if x_fp32 else cutlass.BFloat16
    x = cute.runtime.make_fake_tensor(
        x_type,
        (cute.sym_int(), hidden),
        (cute.sym_int64(divisibility=16 // (x_type.width // 8)), 1),
        assumed_align=16,
    )
    w = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (cute.sym_int(divisibility=_ROWS), hidden),
        stride_order=(1, 0),
        assumed_align=16,
    )
    out = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (cute.sym_int(), cute.sym_int(divisibility=_ROWS)),
        stride_order=(1, 0),
        assumed_align=4,
    )
    return cute.compile(
        kernel,
        x,
        w,
        out,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cache
def _kernel_type():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    def asm(ret, args, ptx, cons, loc, ip, side=False):
        ops = [
            a.ir_value(loc=loc, ip=ip) if hasattr(a, "ir_value") else a for a in args
        ]
        return llvm.inline_asm(
            ret, ops, ptx, cons, has_side_effects=side, asm_dialect=0, loc=loc, ip=ip
        )

    def struct(*types):
        return ir.Type.parse("!llvm.struct<(" + ",".join(types) + ")>")

    # With PDL every load is a plain ``ld.global``: ptxas moves ``griddepcontrol.wait`` above ``.nc`` loads (the weight
    # loads would then follow the wait), while plain loads keep their order around it (weights before, x after).
    @dsl_user_op
    def ldg_f32x4(ptr, ordered=False, *, loc=None, ip=None):
        """16 B streaming load of the weight (read once, keep it out of L1)."""
        st = asm(
            struct("f32", "f32", "f32", "f32"),
            [ptr.toint(loc=loc, ip=ip)],
            f"ld.global{'' if ordered else '.nc'}.L1::no_allocate.v4.f32 {{$0, $1, $2, $3}}, [$4];",
            "=f,=f,=f,=f,l",
            loc,
            ip,
            side=True,
        )
        return tuple(Float32(llvm.extractvalue(T.f32(), st, [i])) for i in range(4))

    @dsl_user_op
    def ldg_b32x2(ptr, ordered=False, *, loc=None, ip=None):
        """8 B load of 4 BF16 of x."""
        st = asm(
            struct("i32", "i32"),
            [ptr.toint(loc=loc, ip=ip)],
            f"ld.global{'' if ordered else '.nc'}.L1::no_allocate.v2.u32 {{$0, $1}}, [$2];",
            "=r,=r,l",
            loc,
            ip,
            side=True,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), st, [i])) for i in range(2))

    @dsl_user_op
    def split_bf16x2(a, b, *, loc=None, ip=None):
        """(a, b) -> (hi, lo) words of two BF16 each, lower k in the low half: hi = bf16(v), lo = bf16(v - hi)."""
        st = asm(
            struct("i32", "i32"),
            [a, b],
            "{ .reg .b32 h, s0, s1; .reg .f32 f0, f1, r0, r1;\n"
            "cvt.rn.bf16x2.f32 h, $3, $2;\n"
            "shl.b32 s0, h, 16; and.b32 s1, h, 0xffff0000;\n"
            "mov.b32 f0, s0; mov.b32 f1, s1;\n"
            "sub.f32 r0, $2, f0; sub.f32 r1, $3, f1;\n"
            "cvt.rn.bf16x2.f32 $1, r1, r0;\n"
            "mov.b32 $0, h; }",
            "=r,=r,f,f",
            loc,
            ip,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), st, [i])) for i in range(2))

    @dsl_user_op
    def mma_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, *, loc=None, ip=None):
        """c += A[16 x 16] . B[16 x 8], BF16 inputs, FP32 accumulate (mma.sync.m16n8k16)."""
        st = asm(
            struct("f32", "f32", "f32", "f32"),
            [a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
            "{$10, $11, $12, $13};",
            "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
            loc,
            ip,
        )
        return tuple(Float32(llvm.extractvalue(T.f32(), st, [i])) for i in range(4))

    @dsl_user_op
    def lds_cluster_f32(ptr, rank, *, loc=None, ip=None):
        """Float at the shared address of ``ptr`` in the shared memory of CTA ``rank`` of the cluster."""
        return Float32(
            asm(
                T.f32(),
                [ptr.toint(loc=loc, ip=ip), Int32(rank)],
                "{ .reg .u32 r; mapa.shared::cluster.u32 r, $1, $2; ld.shared::cluster.f32 $0, [r]; }",
                "=f,r,r,~{memory}",
                loc,
                ip,
                side=True,
            )
        )

    class RouterSm90:
        def __init__(self, x_fp32, hidden, use_pdl, pad=False):
            self.pad = pad
            self.x_fp32 = x_fp32
            self.hidden = hidden
            self.slabs = hidden // _K_STEP
            self.tiles = 1 if x_fp32 else 4  # n8 token tiles per chunk
            self.chunk = 8 * self.tiles
            self.max_tokens = MAX_TOKENS_FP32 if x_fp32 else MAX_TOKENS
            self.use_pdl = use_pdl

        def layouts(self):
            """(red, part): column-major as before, or (pad) rows of _PAD_ROW floats, expert fastest."""
            if cutlass.const_expr(self.pad):
                return (
                    cute.make_layout(
                        (_WARPS, self.chunk, _ROWS),
                        stride=(self.chunk * _PAD_ROW, _PAD_ROW, 1),
                    ),
                    cute.make_layout((self.max_tokens, _ROWS), stride=(_PAD_ROW, 1)),
                )
            return (
                cute.make_layout((_WARPS, self.chunk, _ROWS)),
                cute.make_layout((self.max_tokens, _ROWS)),
            )

        @cute.jit
        def __call__(self, mX: cute.Tensor, mW: cute.Tensor, mOut: cute.Tensor, stream):
            red, part = self.layouts()
            smem = (
                cute.size_in_bytes(Float32, red)
                + cute.size_in_bytes(Float32, part)
                + 16
            )
            self.kernel(mX, mW, mOut).launch(
                grid=[_CLUSTER, mW.shape[0] // _ROWS, 1],
                block=[_WARPS * 32, 1, 1],
                cluster=[_CLUSTER, 1, 1],
                smem=smem,
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(self, mX: cute.Tensor, mW: cute.Tensor, mOut: cute.Tensor):
            tidx, _, _ = cute.arch.thread_idx()
            rank, row_block, _ = cute.arch.block_idx()
            warp = tidx // 32
            lane = tidx % 32
            g = lane // 4  # mma group: this lane's A row (and B column)
            q = lane % 4  # this lane's 4 consecutive k of a slab
            m = mX.shape[0]
            slabs, tiles, chunk = self.slabs, self.tiles, self.chunk
            smem = cutlass.utils.SmemAllocator()
            red_layout, part_layout = self.layouts()
            red = smem.allocate_tensor(Float32, red_layout, 16)
            part = smem.allocate_tensor(Float32, part_layout, 16)

            # (rank, warp) owns slabs * 16 consecutive k; slab u starts at k0 + 16 u (k0 includes this lane's 4 k)
            e0 = row_block * _ROWS
            k0 = (rank * _WARPS + warp) * (slabs * _SLAB) + 4 * q
            w_ptr = mW.iterator + ((e0 + g) * self.hidden + k0)

            # every weight load first: 2 rows (g, g + 8) x 16 B per slab
            wraw = cute.make_rmem_tensor(cute.make_layout((slabs, 2, 4)), Float32)
            for u in cutlass.range_constexpr(slabs):
                for h in cutlass.range_constexpr(2):
                    v = ldg_f32x4(w_ptr + (h * 8 * self.hidden + _SLAB * u), self.use_pdl)
                    for i in cutlass.range_constexpr(4):
                        wraw[(u, h, i)] = v[i]
            # The weight does not depend on the previous kernel: its loads are in flight before the wait. x does.
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            xf = cute.make_rmem_tensor(cute.make_layout((slabs, tiles, 4)), Float32)
            xb = cute.make_rmem_tensor(cute.make_layout((slabs, tiles, 2)), Int32)
            self.load_x(mX, xf, xb, 0, g, k0, m)

            # A fragments (a0..a3 = rows g, g + 8 x k pairs 0-1, 2-3): [u][hi, lo][4]
            a = cute.make_rmem_tensor(cute.make_layout((slabs, 2, 4)), Int32)
            for u in cutlass.range_constexpr(slabs):
                for p in cutlass.range_constexpr(2):  # k pair 0-1, 2-3
                    for h in cutlass.range_constexpr(2):  # row g, g + 8
                        hi, lo = split_bf16x2(
                            wraw[(u, h, 2 * p)], wraw[(u, h, 2 * p + 1)]
                        )
                        a[(u, 0, 2 * p + h)] = hi
                        a[(u, 1, 2 * p + h)] = lo

            main = cute.make_rmem_tensor(cute.make_layout((tiles, 4)), Float32)
            corr = cute.make_rmem_tensor(cute.make_layout((tiles, 4)), Float32)
            for c in cutlass.range((m + chunk - 1) // chunk, unroll=1):
                if c > 0:
                    self.load_x(mX, xf, xb, c * chunk, g, k0, m)
                main.fill(0.0)
                corr.fill(0.0)
                for j in cutlass.range_constexpr(tiles):
                    if (
                        c * chunk + 8 * j < m
                    ):  # warp-uniform: a tile past m is all zeros
                        self.mma_tile(main, corr, a, xf, xb, j)
                # warp partial -> red[warp][token][expert]: c0, c1 = row g, tokens 2q, 2q + 1; c2, c3 = row g + 8
                for j in cutlass.range_constexpr(tiles):
                    for i in cutlass.range_constexpr(4):
                        red[(warp, 8 * j + 2 * q + i % 2, g + 8 * (i // 2))] = (
                            main[(j, i)] + corr[(j, i)]
                        )
                cute.arch.sync_threads()
                # CTA partial: the 8 warps in order 0..7
                for i in cutlass.range_constexpr(
                    (chunk * _ROWS + _WARPS * 32 - 1) // (_WARPS * 32)
                ):
                    idx = tidx + i * _WARPS * 32
                    if idx < chunk * _ROWS:
                        tok = idx // _ROWS
                        if cutlass.const_expr(self.pad):
                            # swap bits 0 and 2 of the token: the two half-warps take tokens 4 apart (20 * 4 = 16 mod 32)
                            tok = (tok & ~5) | ((tok & 1) << 2) | ((tok >> 2) & 1)
                        s = red[(0, tok, idx % _ROWS)]
                        for w in cutlass.range_constexpr(1, _WARPS):
                            s = s + red[(w, tok, idx % _ROWS)]
                        part[(c * chunk + tok, idx % _ROWS)] = s
                cute.arch.sync_threads()

            # the 8 CTAs of the cluster add their partials in rank order; rank r writes tokens r, r + 8, ...
            cute.arch.cluster_arrive(aligned=True)
            cute.arch.cluster_wait()
            e = tidx % _ROWS
            tl = tidx // _ROWS
            step = _CLUSTER * (_WARPS * 32 // _ROWS)
            if cutlass.const_expr(self.pad):
                # rank r takes the tokens whose bits other than bit 2 give r + 8 k; the half-warps take bit 2 = 0 / 1,
                # so their tokens are 4 apart and their rows 80 = 16 mod 32 floats apart: no bank conflict
                for p in cutlass.range((m + step - 1) // step, unroll=1):
                    u = rank + _CLUSTER * ((tl >> 1) + (_WARPS * 32 // _ROWS // 2) * p)
                    t = (u & 3) | ((u >> 2) << 3) | ((tl & 1) << 2)
                    if t < m:
                        ptr = part.iterator + (t * _PAD_ROW + e)
                        s = lds_cluster_f32(ptr, 0)
                        for r in cutlass.range_constexpr(1, _CLUSTER):
                            s = s + lds_cluster_f32(ptr, r)
                        mOut[(t, e0 + e)] = s
            else:
                for p in cutlass.range((m - rank + step - 1) // step, unroll=1):
                    t = rank + _CLUSTER * (tl + (_WARPS * 32 // _ROWS) * p)
                    if t < m:
                        # `part` is a CuTe tensor: column-major, so (t, e) sits at t + max_tokens * e
                        ptr = part.iterator + (t + self.max_tokens * e)
                        s = lds_cluster_f32(ptr, 0)
                        for r in cutlass.range_constexpr(1, _CLUSTER):
                            s = s + lds_cluster_f32(ptr, r)
                        mOut[(t, e0 + e)] = s
            cute.arch.cluster_arrive(
                aligned=True
            )  # no CTA leaves while a peer still reads its shared memory
            cute.arch.cluster_wait()

        @cute.jit
        def load_x(self, mX, xf, xb, t0, g, k0, m):
            """x of tokens t0 + 8 j + g, columns k0 + 16 u .. + 3, for every slab and tile; zeros past m."""
            for u in cutlass.range_constexpr(self.slabs):
                for j in cutlass.range_constexpr(self.tiles):
                    t = t0 + 8 * j + g
                    if cutlass.const_expr(self.x_fp32):
                        v = (Float32(0.0),) * 4
                        if t < m:
                            v = ldg_f32x4(
                                mX.iterator + (t * mX.stride[0] + k0 + _SLAB * u),
                                self.use_pdl,
                            )
                        for i in cutlass.range_constexpr(4):
                            xf[(u, j, i)] = v[i]
                    else:
                        v = (Int32(0),) * 2
                        if t < m:
                            v = ldg_b32x2(
                                mX.iterator + (t * mX.stride[0] + k0 + _SLAB * u),
                                self.use_pdl,
                            )
                        for i in cutlass.range_constexpr(2):
                            xb[(u, j, i)] = v[i]

        @cute.jit
        def mma_tile(self, main, corr, a, xf, xb, j: cutlass.Constexpr):
            """The slabs of one n8 token tile: main += hi . x, corr += lo . x (and hi . xl for FP32 x)."""
            for u in cutlass.range_constexpr(self.slabs):
                if cutlass.const_expr(self.x_fp32):
                    xh0, xl0 = split_bf16x2(xf[(u, j, 0)], xf[(u, j, 1)])
                    xh1, xl1 = split_bf16x2(xf[(u, j, 2)], xf[(u, j, 3)])
                else:
                    xh0, xh1 = xb[(u, j, 0)], xb[(u, j, 1)]
                m4 = tuple(main[(j, i)] for i in range(4))
                c4 = tuple(corr[(j, i)] for i in range(4))
                hi = tuple(a[(u, 0, i)] for i in range(4))
                lo = tuple(a[(u, 1, i)] for i in range(4))
                m4 = mma_bf16(*m4, *hi, xh0, xh1)
                c4 = mma_bf16(*c4, *lo, xh0, xh1)
                if cutlass.const_expr(self.x_fp32):
                    c4 = mma_bf16(*c4, *hi, xl0, xl1)
                for i in cutlass.range_constexpr(4):
                    main[(j, i)] = m4[i]
                    corr[(j, i)] = c4[i]

    return RouterSm90
