"""Hopper skinny GEMM for decode-sized batches: ``out[M, N] = x[M, K] @ w[N, K].T``, M <= 32 (CuTe DSL).

BF16 on ``mma.m16n8k16``, FP32 on ``mma.m16n8k8.tf32`` with cvt.rna operands (cuBLAS's TF32 precision); FP32
accumulation. Swap-AB: 16 weight rows are MMA M, the padded tokens n8. Warps and cluster CTAs split K; partials are
summed in rank order (st.async), so a row's result does not depend on M within one M bucket. Weights stream into a
register ring before the PDL wait; activations after it. Packed tilings read pack_weight's lossless 12-bit copy.
"""

from __future__ import annotations

from functools import cache
from typing import NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import get_jit_cuda_arch, is_hip_runtime

MAX_M = 32


class SkinnyGemmConfig(NamedTuple):
    tiles: int  # 16-row MMA tiles per warp
    warps_n: int  # warps along N per CTA
    warps_k: int  # warps along K per CTA
    cluster: int  # CTAs along K per cluster
    depth: int  # K chunks in flight per warp
    min_blocks: int = 0  # CTAs per SM the register allocation must allow (0: no bound)


def m_blocks(m: int) -> int:
    """8-token MMA column blocks the kernel is compiled for at ``m`` rows."""
    return 1 if m <= 8 else (2 if m <= 16 else 4)


# (dtype, N, K, m_blocks): fastest tiling of an H200 sweep (cold weights, graph replay); unlisted shapes keep cuBLAS.
_TUNED = {k: SkinnyGemmConfig(*v) for k, v in {
    (torch.bfloat16, 1280, 8192, 1): (2, 2, 2, 8, 8, 2),
    (torch.bfloat16, 1280, 8192, 2): (1, 4, 2, 8, 4),
    (torch.bfloat16, 1280, 8192, 4): (2, 1, 4, 4, 4, 2),
    (torch.bfloat16, 2048, 8192, 1): (1, 1, 8, 2, 8, 2),
    (torch.bfloat16, 2048, 8192, 2): (1, 1, 8, 2, 4),
    (torch.bfloat16, 2048, 8192, 4): (2, 1, 8, 2, 2),
    (torch.bfloat16, 8192, 1024, 2): (1, 4, 2, 2, 4, 2),
    (torch.bfloat16, 2304, 8192, 2): (1, 3, 2, 4, 4),
    (torch.bfloat16, 512, 8192, 2): (1, 1, 4, 8, 4),
    (torch.bfloat16, 1024, 4096, 2): (2, 1, 4, 8, 2, 3),
    (torch.bfloat16, 2304, 8192, 1): (1, 3, 2, 4, 8, 2),
    (torch.bfloat16, 8192, 1024, 1): (2, 2, 8, 2, 1, 2),
    (torch.bfloat16, 512, 8192, 1): (1, 1, 8, 8, 2),
    (torch.bfloat16, 1024, 4096, 1): (2, 2, 2, 8, 4, 3),
    (torch.float32, 256, 8192, 1): (1, 1, 8, 8, 4, 2),
    (torch.bfloat16, 2304, 8192, 4): (2, 3, 2, 8, 4, 2),
    (torch.bfloat16, 8192, 1024, 4): (2, 2, 4, 2, 1, 2),
    (torch.bfloat16, 512, 8192, 4): (1, 1, 4, 8, 4),
    (torch.bfloat16, 1024, 4096, 4): (2, 1, 4, 8, 2, 3),
}.items()}


# (N, K, m_blocks) -> pack_weight tiling (depth in 64-K units), fastest of an H200 sweep; unlisted shapes keep BF16.
_TUNED_PACKED = {k: SkinnyGemmConfig(*v) for k, v in {
    (2304, 8192, 1): (1, 1, 8, 4, 1),
    (8192, 1024, 1): (2, 1, 8, 1, 1, 2),
    (512, 8192, 1): (1, 1, 8, 8, 1, 3),
    (1024, 4096, 1): (1, 2, 4, 8, 1, 3),
    (2304, 8192, 2): (1, 1, 4, 4, 1),
    (8192, 1024, 2): (2, 1, 8, 1, 1, 2),
    (1024, 4096, 2): (1, 2, 4, 8, 1, 3),
    (2304, 8192, 4): (2, 3, 2, 8, 1),
    (8192, 1024, 4): (1, 2, 4, 1, 1),
    (1024, 4096, 4): (2, 1, 4, 8, 1, 3),
    (1280, 8192, 1): (1, 1, 8, 4, 2, 3),
    (2048, 8192, 1): (1, 1, 8, 4, 1),
    (7168, 8192, 1): (1, 1, 8, 1, 1),
    (8192, 3584, 1): (1, 2, 2, 1, 4),
    (1280, 8192, 4): (2, 1, 4, 8, 1),
    (2048, 8192, 4): (2, 1, 8, 2, 1),
    (7168, 8192, 4): (2, 2, 4, 1, 2),
    (8192, 3584, 4): (1, 1, 2, 1, 4, 3),
    (256, 8192, 1): (1, 1, 8, 4, 2),  # DFlash2 conv kernel_projection row block (TP8): (2048, 8192)'s K split, so
    (256, 8192, 2): (1, 1, 8, 2, 2),  # its rows come out bitwise equal
    (256, 8192, 4): (1, 1, 8, 2, 2),
}.items()}


def get_config(dtype: torch.dtype, n: int, k: int, m: int = 1) -> Optional[SkinnyGemmConfig]:
    return _TUNED.get((dtype, n, k, m_blocks(m)))


@cache
def _arch_supported() -> bool:
    return not is_hip_runtime() and get_jit_cuda_arch().major == 9


@cache
def _ptx():
    """Inline-PTX building blocks (P.name); addresses are Int64 (global) or Int32 (shared window)."""
    from types import SimpleNamespace

    from cutlass import Float32, Int32, Int64
    from cutlass.cutlass_dsl import dsl_user_op

    from sglang.kernels.ops.attention.muse_spark_verify_attention_cutedsl import _asm_v, _ir, _op

    I32, F32, I64 = Int32, Float32, Int64
    P = SimpleNamespace(
        evict_first=_op(I64, "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l", se=True),
        # Weights are read once: skip L1 and leave L2 to the activations.
        ld_stream=_op((I32, 4), "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
                      "=r,=r,=r,=r,l,l", I64, I64, se=True),
        # Coherent 16-byte load when ok != 0, else zeros.
        ld_if=_op((I32, 4), "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                  "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t@p ld.global.v4.u32 {$0, $1, $2, $3}, [$4];\n\t}",
                  "=r,=r,=r,=r,l,r", I64, I32, se=True),
        to_tf32=_op(I32, "{\n\t.reg .f32 f;\n\tmov.b32 f, $1;\n\tcvt.rna.tf32.f32 $0, f;\n\t}", "=r,r", I32),
        # Explicit add.rn: the reduction order is part of the result.
        add=_op(F32, "add.rn.f32 $0, $1, $2;", "=f,f,f", F32, F32),
        sts=_op(None, "st.shared.f32 [$0], $1;", "r,f", I32, F32),
        lds2=_op((F32, 2), "ld.shared.v2.f32 {$0, $1}, [$2];", "=f,=f,r", I32, se=True),
        mapa=_op(I32, "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", I32, I32),
        # Store into a peer's shared memory and credit its mbarrier with the bytes.
        st_async=_op(None, "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [$0], {$1, $2}, [$3];",
                     "r,f,f,r", I32, F32, F32, I32),
        # Init with one arrival, publish to the cluster, then arrive expecting tx_bytes.
        mbar_arm=_op(None, "mbarrier.init.shared::cta.b64 [$0], 1;\n\tfence.mbarrier_init.release.cluster;\n\t"
                     "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r", I32, I32),
        mbar_wait0=_op(None, "{\n\t.reg .pred q;\n\tWAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 q, [$0], 0;"
                       "\n\t@!q bra WAIT;\n\t}", "r", I32),
        cluster_arrive_relaxed=_op(None, "barrier.cluster.arrive.relaxed.aligned;", ""),
        cluster_wait_acquire=_op(None, "barrier.cluster.wait.acquire.aligned;", ""),
        st_bf16x2=_op(None, "{\n\t.reg .b32 v;\n\tcvt.rn.bf16x2.f32 v, $2, $1;\n\tst.global.b32 [$0], v;\n\t}", "l,f,f",
                      I64, F32, F32),
        st_f32x2=_op(None, "st.global.v2.f32 [$0], {$1, $2};", "l,f,f", I64, F32, F32),
        # This lane's word and lane 0's.
        ld_nc=_op((I32, 2), "ld.global.nc.b32 $0, [$2]; shfl.sync.idx.b32 $1, $0, 0, 31, -1;", "=r,=r,l", I64, se=True),
        # 4 words of BF16 pairs from 8 low bytes and 8 nibbles (sign, exponent - window base).
        unpack12=_op((I32, 4), "{ .reg .b32 h, l; and.b32 h, $6, 0x87878787; add.u32 h, h, $7; "
                     "shf.l.wrap.b32 l, $6, $6, 4; and.b32 l, l, 0x87878787; add.u32 l, l, $7; "
                     "prmt.b32 $0, $4, h, 0x5140; prmt.b32 $1, $4, h, 0x7362; prmt.b32 $2, $5, l, 0x5140; "
                     "prmt.b32 $3, $5, l, 0x7362; }", "=r,=r,=r,=r,r,r,r,r", I32, I32, I32, I32))

    @dsl_user_op
    def mma(c, a, b, tf32, *, loc=None):
        """c (4 f32) += a (4 words, rows g / g + 8) x b (2 words), m16n8k16 BF16 or m16n8k8 TF32."""
        shape = "m16n8k8.row.col.f32.tf32.tf32.f32" if tf32 else "m16n8k16.row.col.f32.bf16.bf16.f32"
        return _asm_v(
            F32, 4, [_ir(v, I32) for v in (*a, *b)] + [_ir(v, F32) for v in c],
            f"mma.sync.aligned.{shape} {{$0, $1, $2, $3}}, {{$4, $5, $6, $7}}, {{$8, $9}}, {{$10, $11, $12, $13}};",
            "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")

    @dsl_user_op
    def patch(a, ep, nxt, me, u, *, loc=None):
        """XOR unit u's escapes into a; nxt entry bits: 17+ unit, 12-16 lane, 8-11 word, 7 half, 0-6 exponent xor."""
        sel = "".join(f" setp.eq.u32 p, l, {r}; @p xor.b32 ${r}, ${r}, x;" for r in range(16))
        code = ("{ .reg .pred p, q; .reg .b32 t, l, x; L${:uid}: shr.u32 t, $17, 17; setp.gt.u32 p, t, $19; "
                "@p bra D${:uid}; setp.eq.u32 q, t, $19; bfe.u32 t, $17, 12, 5; mov.u32 l, %laneid; "
                "setp.eq.and.u32 q, t, l, q; bfe.u32 l, $17, 8, 4; and.b32 x, $17, 127; shl.b32 x, x, 8; "
                "and.b32 t, $17, 128; setp.ne.u32 p, t, 0; @p shl.b32 x, x, 16; selp.b32 x, x, 0, q;" + sel +
                " add.u32 $16, $16, 1; setp.lt.u32 p, $16, 32; shfl.sync.idx.b32 $17, $18, $16, 31, -1; "
                "@!p mov.b32 $17, -1; bra L${:uid}; D${:uid}: }")
        v = _asm_v(I32, 18, [_ir(v, I32) for v in (me, u, *a, ep, nxt)], code,
                   ",".join(["=r"] * 18 + ["r", "r"] + [str(i) for i in range(18)]), True)
        return v[:16], v[16], v[17]

    P.mma, P.patch = mma, patch
    return P


class _Tiling(NamedTuple):
    fp32: bool
    n: int
    k: int
    cfg: SkinnyGemmConfig
    m_blocks: int
    packed: bool = False  # weights as pack_weight's 12-bit stream (BF16 only)

    esize = property(lambda self: 4 if self.fp32 else 2)
    vec = property(lambda self: 16 // self.esize)
    chunk = property(lambda self: 4 * self.vec)
    rows_cta = property(lambda self: 16 * self.cfg.tiles * self.cfg.warps_n)
    threads = property(lambda self: 32 * self.cfg.warps_n * self.cfg.warps_k)
    chunks_per_warp = property(lambda self: self.k // (self.chunk * self.cfg.warps_k * self.cfg.cluster))
    tokens = property(lambda self: 8 * self.m_blocks)
    # Padded token stride of the reduction buffer: 2t * stride + g hits 32 distinct banks.
    stride = property(lambda self: self.rows_cta + 4)
    red_bytes = property(lambda self: self.cfg.warps_k * self.tokens * self.stride * 4)
    inbox_bytes = property(lambda self: self.cfg.cluster * 2 * self.pairs_per_rank * 4 if self.cfg.cluster > 1 else 16)
    smem_bytes = property(lambda self: self.red_bytes + self.inbox_bytes + 64)

    @property
    def pairs_per_rank(self):
        return (self.tokens * self.rows_cta // 2 + self.cfg.cluster - 1) // self.cfg.cluster


@cache
def _kernel_type():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, const_expr

    P = _ptx()

    class SkinnyGemm:
        def __init__(self, tl: _Tiling):
            self.tl = tl

        @cute.jit
        def __call__(self, mX, mW, mOut, stream):
            tl = self.tl
            self.kernel(mX, mW, mOut).launch(
                grid=[tl.cfg.cluster, tl.n // tl.rows_cta, 1], block=[tl.threads, 1, 1], cluster=[tl.cfg.cluster, 1, 1],
                smem=tl.smem_bytes, stream=stream, use_pdl=True, min_blocks_per_mp=tl.cfg.min_blocks)

        # Trace-time helpers (no dynamic control flow): plain Python, unrolled while tracing.
        def operand(self, bits):
            return P.to_tf32(bits) if self.tl.fp32 else bits

        def load_w(self, w_lane, c, policy):
            tl = self.tl
            out = []
            for i in range(tl.cfg.tiles):
                ptr = w_lane + Int64((i * 16 * tl.k + c * tl.chunk) * tl.esize)
                out.append((P.ld_stream(ptr, policy), P.ld_stream(ptr + Int64(8 * tl.k * tl.esize), policy)))
            return out

        def load_packed(self, w_lane, u, policy):
            # Unit u (16 rows x 64 K, 1536 bytes) of each tile: low bytes of words 0-7, 8-15, then the nibbles.
            k64 = self.tl.k // 64
            return [[P.ld_stream(w_lane + Int64((i * k64 + u) * 1536 + h * 512), policy) for h in range(3)]
                    for i in range(self.tl.cfg.tiles)]

        def unpack_unit(self, raw, base4, esc, ep, nxt, u):
            """The BF16 words load_w gives for this unit's two K chunks, patched bit-exact."""
            w = [[], []]
            for i in range(self.tl.cfg.tiles):
                lo, code = raw[i][0] + raw[i][1], raw[i][2]
                a = [v for q in range(4) for v in P.unpack12(lo[2 * q], lo[2 * q + 1], code[q], base4)]
                a, ep[i], nxt[i] = P.patch(a, ep[i], nxt[i], esc[i], u)
                for c in range(2):
                    w[c].append([[a[8 * c + 4 * (j // 2) + 2 * (j % 2) + h] for j in range(4)] for h in range(2)])
            return w

        def load_x(self, x_ptrs, x_ok, c):
            return [
                P.ld_if(x_ptrs[b] + Int64(c * self.tl.chunk * self.tl.esize), x_ok[b]) for b in range(self.tl.m_blocks)]

        def mma_chunk(self, acc, w, x):
            """acc[i][b] += W[16 rows of tile i, one K chunk] x X[tokens of block b, same chunk]."""
            tl = self.tl
            wop = [[[self.operand(w[i][h][j]) for j in range(4)] for h in range(2)] for i in range(tl.cfg.tiles)]
            for b in range(tl.m_blocks):
                xw = [self.operand(x[b][j]) for j in range(4)]
                for i in range(tl.cfg.tiles):
                    a, a8 = wop[i]
                    for s in range(2):
                        acc[i][b] = P.mma(acc[i][b], (a[2 * s], a8[2 * s], a[2 * s + 1], a8[2 * s + 1]),
                                          (xw[2 * s], xw[2 * s + 1]), tl.fp32)
            return acc

        def cta_partial(self, red, e):
            tl = self.tl
            half = tl.rows_cta // 2
            off = ((e // half) * tl.stride + (e % half) * 2) * 4
            sx, sy = P.lds2(red + off)
            for w in range(1, tl.cfg.warps_k):
                u, v = P.lds2(red + off + w * tl.tokens * tl.stride * 4)
                sx = P.add(sx, u)
                sy = P.add(sy, v)
            return sx, sy

        def stash(self, red, acc, wk, warp_row, g, t):
            """acc[i][b] = {row g, tokens 2t, 2t+1; row g + 8, tokens 2t, 2t+1} of tile i, block b."""
            tl = self.tl
            my_red = red + wk * (tl.tokens * tl.stride * 4)
            for i in range(tl.cfg.tiles):
                for b in range(tl.m_blocks):
                    row = warp_row + i * 16 + g
                    token = b * 8 + 2 * t
                    c = acc[i][b]
                    P.sts(my_red + (token * tl.stride + row) * 4, c[0])
                    P.sts(my_red + ((token + 1) * tl.stride + row) * 4, c[1])
                    P.sts(my_red + (token * tl.stride + row + 8) * 4, c[2])
                    P.sts(my_red + ((token + 1) * tl.stride + row + 8) * 4, c[3])

        def store(self, out_base, by, e, x, y):
            tl = self.tl
            half = tl.rows_cta // 2
            idx = Int64(e // half) * tl.n + Int64(by * tl.rows_cta + (e % half) * 2)
            if tl.fp32:
                P.st_f32x2(out_base + idx * 4, x, y)
            else:
                P.st_bf16x2(out_base + idx * 2, x, y)

        @cute.kernel
        def kernel(self, mX, mW, mOut):
            tl = self.tl
            tidx, _, _ = cute.arch.thread_idx()
            rank, by, _ = cute.arch.block_idx()  # grid.x == cluster size, so x is the cluster rank
            lane = tidx % 32
            warp = tidx // 32
            g = lane // 4
            t = lane % 4
            wn = warp % tl.cfg.warps_n
            wk = warp // tl.cfg.warps_n
            warp_row = wn * (tl.cfg.tiles * 16)
            row0 = by * tl.rows_cta + warp_row
            k0 = (rank * tl.cfg.warps_k + wk) * (tl.chunks_per_warp * tl.chunk) + t * tl.vec
            m = mX.shape[0]

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_array(Float32, num_elems=tl.red_bytes // 4, byte_alignment=16).toint()
            inbox = smem.allocate_array(Float32, num_elems=tl.inbox_bytes // 4, byte_alignment=16).toint()
            bar = smem.allocate_array(Int64, num_elems=1, byte_alignment=8).toint()

            w_lane = mW.iterator.toint() + (Int64(row0 + g) * tl.k + Int64(k0)) * tl.esize
            policy = P.evict_first()
            # The weights do not depend on the previous kernel: start streaming them before the wait.
            if const_expr(tl.packed):  # pack_weight's buffer: units, escape lists, window base
                units = tl.chunks_per_warp // 2
                tile0 = by * (tl.cfg.tiles * tl.cfg.warps_n) + wn * tl.cfg.tiles
                u0 = (rank * tl.cfg.warps_k + wk) * units
                w_lane = mW.iterator.toint() + (Int64(tile0) * (tl.k // 64) + Int64(u0)) * 1536 + Int64(lane * 16)
                e_lane = mW.iterator.toint() + (Int64(tile0 * (tl.k // 256) + u0 // 4) * 32 + Int64(lane)) * 4
                e_lane += tl.n * tl.k * 3 // 2
                lists = [[P.ld_nc(e_lane + Int64((i * (tl.k // 256) + r) * 128)) for r in range(max(1, units // 4))]
                         for i in range(tl.cfg.tiles)]
                base4 = P.ld_nc(mW.iterator.toint() + Int64(tl.n * tl.k * 49 // 32))[1]
                wbuf = [self.load_packed(w_lane, d, policy) for d in range(tl.cfg.depth)]
            else:
                wbuf = [self.load_w(w_lane, d, policy) for d in range(tl.cfg.depth)]
            xdepth = tl.cfg.depth * (2 if tl.packed else 1)

            num_pairs = m * (tl.rows_cta // 2)
            per_rank = (num_pairs + (tl.cfg.cluster - 1)) // tl.cfg.cluster
            begin = cutlass.min(rank * per_rank, num_pairs)
            count = cutlass.min(per_rank, num_pairs - begin)
            if const_expr(tl.cfg.cluster > 1):
                # Every rank, this one included, pushes its partial of our share into inbox[sender].
                if tidx == 0:
                    P.mbar_arm(bar, Int32(tl.cfg.cluster * 8) * count)
                P.cluster_arrive_relaxed()

            cute.arch.griddepcontrol_wait()
            x_base = mX.iterator.toint()
            sx = Int64(mX.stride[0])
            x_ok = [Int32(b * 8 + g < m) for b in range(tl.m_blocks)]
            x_ptrs = [x_base + (Int64((b * 8 + g) * x_ok[b]) * sx + Int64(k0)) * tl.esize for b in range(tl.m_blocks)]
            xbuf = [self.load_x(x_ptrs, x_ok, d) for d in range(xdepth)]
            cute.arch.griddepcontrol_launch_dependents()

            zero = Float32(0.0)
            acc = [[(zero, zero, zero, zero) for _ in range(tl.m_blocks)] for _ in range(tl.cfg.tiles)]
            if const_expr(tl.packed):
                ep, nxt = [Int32(0)] * tl.cfg.tiles, [lists[i][0][1] for i in range(tl.cfg.tiles)]
                for unit in cutlass.range_constexpr(units):
                    slot, grp = unit % tl.cfg.depth, unit // 4 if units >= 4 else 0
                    if const_expr(unit > 0 and unit % 4 == 0 and units >= 4):  # next 4-unit escape list
                        ep, nxt = [Int32(0)] * tl.cfg.tiles, [lists[i][grp][1] for i in range(tl.cfg.tiles)]
                    wu = self.unpack_unit(
                        wbuf[slot], base4, [lists[i][grp][0] for i in range(tl.cfg.tiles)], ep, nxt, u0 + unit)
                    if const_expr(unit + tl.cfg.depth < units):
                        wbuf[slot] = self.load_packed(w_lane, unit + tl.cfg.depth, policy)
                    for c in cutlass.range_constexpr(2 * unit, 2 * unit + 2):
                        acc = self.mma_chunk(acc, wu[c % 2], xbuf[c % xdepth])
                        if const_expr(c + xdepth < tl.chunks_per_warp):
                            xbuf[c % xdepth] = self.load_x(x_ptrs, x_ok, c + xdepth)
            else:
                for c in cutlass.range_constexpr(tl.chunks_per_warp):
                    slot = c % tl.cfg.depth
                    acc = self.mma_chunk(acc, wbuf[slot], xbuf[slot])
                    if const_expr(c + tl.cfg.depth < tl.chunks_per_warp):
                        wbuf[slot] = self.load_w(w_lane, c + tl.cfg.depth, policy)
                        xbuf[slot] = self.load_x(x_ptrs, x_ok, c + tl.cfg.depth)

            self.stash(red, acc, wk, warp_row, g, t)
            cute.arch.sync_threads()

            out_base = mOut.iterator.toint()
            if const_expr(tl.cfg.cluster == 1):
                for e in cutlass.range(tidx, num_pairs, tl.threads):
                    px, py = self.cta_partial(red, e)
                    self.store(out_base, by, e, px, py)
            else:
                P.cluster_wait_acquire()  # every peer's inbox barrier is initialised
                my_inbox = inbox + rank * (2 * tl.pairs_per_rank * 4)
                for e in cutlass.range(tidx, num_pairs, tl.threads):
                    owner = e // per_rank
                    px, py = self.cta_partial(red, e)
                    P.st_async(P.mapa(my_inbox + (e - owner * per_rank) * 8, owner), px, py, P.mapa(bar, owner))
                # Also what keeps this CTA resident until every peer's push into it has landed.
                P.mbar_wait0(bar)
                for j in cutlass.range(tidx, count, tl.threads):
                    qx, qy = P.lds2(inbox + j * 8)
                    for r in cutlass.range_constexpr(1, tl.cfg.cluster):
                        u, v = P.lds2(inbox + (r * 2 * tl.pairs_per_rank + 2 * j) * 4)
                        qx = P.add(qx, u)
                        qy = P.add(qy, v)
                    self.store(out_base, by, begin + j, qx, qy)

    return SkinnyGemm


@cache
def _compile(tl: _Tiling):
    import cutlass
    import cutlass.cute as cute

    from sglang.kernels.ops.attention.muse_spark_verify_attention_cutedsl import _fake, _stream

    dt = cutlass.Float32 if tl.fp32 else cutlass.BFloat16
    x = _fake(dt, (cute.sym_int(), tl.k), (cute.sym_int64(divisibility=tl.vec), 1))
    w = _fake(dt, (tl.n, tl.k), (tl.k, 1))
    out = _fake(dt, (cute.sym_int(), tl.n), (tl.n, 1), 8)
    if tl.packed:
        w = _fake(cutlass.Uint8, (tl.n * tl.k * 49 // 32 + 16,), (1,))
    return cute.compile(_kernel_type()(tl), x, w, out, _stream(), options="--enable-tvm-ffi")


def pack_weight(w: torch.Tensor) -> Optional[torch.Tensor]:
    """A lossless 12-bit uint8 copy of a BF16 [N, K] weight (0.77x the bytes; None if it does not fit): low bytes and
    sign + exponent-offset nibbles in MMA fragment order, then XOR patches for the other exponents, then the base."""
    n, k = w.shape
    if w.dtype != torch.bfloat16 or n % 16 or k % 256 or k > 16384:
        return None
    v = (w.contiguous().view(torch.int16).int() & 0xFFFF).view(n // 16, 2, 8, k // 64, 2, 4, 2, 2, 2)
    v = v.permute(0, 3, 2, 5, 4, 6, 7, 1, 8).reshape(n // 16, k // 64, 32, 32)  # tile, unit, lane, word x half
    hi = (v >> 8) & 127
    hist = torch.bincount(hi.flatten(), minlength=128).unfold(0, 8, 1).sum(1)

    def per_group(b):  # escapes per 16 x 256 group: large weights cluster in rows / columns, tiny ones do not
        return ((hi < b) | (hi >= b + 8)).view(n * k // 4096, -1).sum(1)

    b0 = int(hist.argmax())
    base = min(range(max(0, b0 - 2), min(120, b0 + 2) + 1), key=lambda b: (int(per_group(b).max()), -int(hist[b])))
    ok = (hi >= base) & (hi < base + 8)
    f = (torch.where(ok, hi - base, 0) | (v >> 15 << 7)).view(n // 16, k // 64, 32, 4, 2, 4).long()
    f = (f << torch.arange(0, 32, 8, device=w.device)).sum(-1)
    code = f[..., 0] | f[..., 1] >> 4 | (f[..., 1] << 28 & 0xFFFFFFFF)  # unpack12's nibble order
    code = ((code + 2**31) % 2**32 - 2**31).int().view(torch.uint8).unsqueeze(2)
    lo = (v & 255).to(torch.uint8).view(n // 16, k // 64, 32, 2, 16).transpose(2, 3)
    stream = torch.cat([lo, code], 2).reshape(-1)
    t, u, lane, j = (~ok).nonzero().unbind(1)
    group = t * (k // 256) + u // 4
    count = torch.bincount(group, minlength=n * k // 4096)
    if int(count.max()) > 32:
        return None
    esc = torch.full((n * k // 4096, 32), -1, dtype=torch.int32, device=w.device)
    rank = torch.arange(len(group), device=w.device) - (count.cumsum(0) - count)[group]
    esc[group, rank] = (u << 17 | lane << 12 | j << 7 | (hi[t, u, lane, j] ^ base)).int()
    tail = torch.full((4,), base * 0x01010101, dtype=torch.int32, device=w.device)
    return torch.cat([stream, esc.view(torch.uint8).view(-1), tail.view(torch.uint8)])


def use_hopper_skinny_gemm(m: int, n: int, k: int, dtype: torch.dtype) -> bool:
    """Whether :func:`hopper_skinny_gemm` serves an ``[m, k] @ [n, k].T`` of ``dtype``."""
    return 1 <= m <= MAX_M and get_config(dtype, n, k, m) is not None and _arch_supported()


def hopper_skinny_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x @ w.T``, x [M <= 32, K] (16-byte aligned rows), w [N, K] contiguous: BF16 or FP32 (TF32 math); see use_*."""
    n, k = w.shape
    m = x.shape[0]
    config = get_config(w.dtype, n, k, m)
    out = torch.empty((m, n), dtype=w.dtype, device=x.device)
    if m:
        tl = _Tiling(w.dtype == torch.float32, n, k, config, m_blocks(m))
        _compile(tl)(x, w, out)
    return out


def use_hopper_skinny_gemm_packed(m: int, n: int, k: int) -> bool:
    return 1 <= m <= MAX_M and (n, k, m_blocks(m)) in _TUNED_PACKED and _arch_supported()


def hopper_skinny_gemm_packed(x: torch.Tensor, w: torch.Tensor, n: int) -> torch.Tensor:
    """:func:`hopper_skinny_gemm` (BF16) from a :func:`pack_weight` copy: same products, same order."""
    m, k = x.shape
    config = _TUNED_PACKED[(n, k, m_blocks(m))]
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m:
        _compile(_Tiling(False, n, k, config, m_blocks(m), True))(x, w, out)
    return out
