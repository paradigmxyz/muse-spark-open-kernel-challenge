"""CuTe DSL BF16 skinny GEMM for MuseSpark's dense projections on SM90: ``out[m, n] = x[m, K] @ w[n, K]^T``, m <= 16.

The weight is read in place, as stored: no packed or permuted copy. A warp owns ``rt`` tiles of 16 weight rows and a
slice of K. Every lane loads 16 bytes of two rows (``r`` and ``r + 8``) of each tile and of each 8-token tile of x
straight into registers, and feeds ``mma.sync.m16n8k16`` with the weights as the A operand and x as B, so that the
8 bf16 of a lane's load are the k slots of two consecutive MMAs. The sum over k does not care which k lands in which
MMA slot, so A and B only have to agree on that map, and no shared-memory staging of either operand is needed.
``rt`` > 1 reuses a lane's x registers for several weight tiles: it divides the L2 traffic of x (every CTA reads all
of x) by ``rt``.

Reduction order is fixed and the same on every rank and for every m: FP32 accumulation along k inside a warp
(steps of 32 k, two MMAs each), then the ``wk`` warps' partials added in warp order in shared memory, then one
round to nearest-even to BF16. No atomics, no split across CTAs. The token tiles are independent MMA columns, so
padding m up to a multiple of 8 (or up to ``nt * 8``) cannot change any output.

``griddepcontrol.wait`` sits between the weight loads and the first x load (when PDL is on): the weights do not
depend on the previous kernel, so they are already in flight while the predecessor drains. Right after it the CTA
lets its own dependent launch (``griddepcontrol.launch_dependents``): every CTA of the grid is already running when
the last one gets there, the dependent's wait still covers this kernel's completion and its stores, and the
dependent's own prologue (its weight loads, say) overlaps the compute below.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

TILE_ROWS = 16  # weight rows of one MMA M tile
STEP_K = 32  # k of one lane-step: 4 lanes x 8 bf16, two MMAs
WORDS_PER_STEP = STEP_K // 2


# 16-byte global loads as 4 words. ``.nc`` (read-only path) loads are scheduled freely by ptxas, which moves
# ``griddepcontrol.wait`` above them (checked in the SASS: the wait is the first instruction and every weight load
# follows it); plain loads keep their order around the wait. With PDL the weights of the first ``depth`` steps
# (read-only, independent of the previous kernel) and every x load (the previous kernel's output) are plain loads:
# the former really are in flight before the wait, the latter really come after it.
WEIGHT_NC = "ld.global.nc.L1::no_allocate.v4.u32"  # streamed weights, kept out of L1
WEIGHT_ORDERED = "ld.global.L1::no_allocate.v4.u32"
X_NC = "ld.global.nc.v4.u32"
X_ORDERED = "ld.global.v4.u32"


@dsl_user_op
def _ldg_v4(ptr, opcode, *, loc=None, ip=None):
    """16-byte global load as 4 words; ``opcode`` is one of the four strings above."""
    ptx = opcode + " {$0, $1, $2, $3}, [$4];"
    st = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        ptx,
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), st, [i])) for i in range(4)
    )


@dsl_user_op
def _mma_bf16(acc, a, b, *, loc=None, ip=None):
    """``mma.sync.m16n8k16`` bf16 -> f32: acc[4] += A[a0..a3] x B[b0, b1] in the PTX register order."""
    st = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(f32,f32,f32,f32)>"),
        [v.ir_value(loc=loc, ip=ip) for v in (*a, *b, *acc)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), st, [i])) for i in range(4)
    )


@dsl_user_op
def _cvt_bf16x2(lo, hi, *, loc=None, ip=None):
    """Two floats rounded to nearest-even into one word of two bf16, ``lo`` in the low half."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [hi.ir_value(loc=loc, ip=ip), lo.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_b32(ptr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


def _load_w(w_rows, step, opcode=WEIGHT_NC):
    """For each weight tile, rows ``r`` and ``r + 8`` of the lane's 16 bytes at ``step``; weights stream past L1."""
    return [
        (_ldg_v4(lo + step * WORDS_PER_STEP, opcode), _ldg_v4(hi + step * WORDS_PER_STEP, opcode))
        for lo, hi in w_rows
    ]


def _load_x(x_row, step, opcode=X_NC):
    """The lane's 16 bytes of x for each 8-token tile at ``step``."""
    return [_ldg_v4(row + step * WORDS_PER_STEP, opcode) for row in x_row]


class DenseGemv:
    """One CTA = ``16 rt`` weight rows x all of K, split over ``wk`` warps; ``nt`` 8-token tiles; ``depth`` steps in flight."""

    def __init__(self, k, wk, depth, rt, nt, use_pdl):
        if k % (STEP_K * wk) or (k // (STEP_K * wk)) % depth:
            raise ValueError(f"K={k} does not split into {wk} warps of whole x{depth} steps")
        self.k, self.wk, self.depth, self.rt, self.nt, self.use_pdl = k, wk, depth, rt, nt, use_pdl
        self.w_prologue = WEIGHT_ORDERED if use_pdl else WEIGHT_NC
        self.x_opcode = X_ORDERED if use_pdl else X_NC
        self.steps = k // (STEP_K * wk)
        self.threads = wk * 32
        self.rows = TILE_ROWS * rt

    @cute.jit
    def __call__(self, mX: cute.Tensor, mW: cute.Tensor, mOut: cute.Tensor, stream: cuda.CUstream):
        @cute.struct
        class Shared:
            part: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self.wk * self.rt * self.nt * 128], 16
            ]

        self.shared = Shared
        self.kernel(mX, mW, mOut).launch(
            grid=[mW.shape[0] // self.rows, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(self, mX: cute.Tensor, mW: cute.Tensor, mOut: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp, lane = tidx // 32, tidx % 32
        r, q = lane // 4, lane % 4  # weight row (and token) of the lane, k quad
        m = mX.shape[0]
        n = mW.shape[0]
        kw = self.k // 2  # words of a row

        w_words = cute.recast_ptr(mW.iterator, dtype=cutlass.Int32)
        x_words = cute.recast_ptr(mX.iterator, dtype=cutlass.Int32)
        k_off = warp * (self.k // self.wk // 2) + 4 * q
        w_rows = []
        for t in cutlass.range_constexpr(self.rt):
            lo = w_words + ((bidx * self.rows + t * TILE_ROWS + r) * kw + k_off)
            w_rows.append((lo, lo + 8 * kw))
        x_row = [x_words + (cutlass.min(j * 8 + r, m - 1) * kw + k_off) for j in range(self.nt)]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared)

        w_buf = [_load_w(w_rows, s, self.w_prologue) for s in range(self.depth)]
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        x_buf = [_load_x(x_row, s, self.x_opcode) for s in range(self.depth)]

        # ptxas sinks the later prologue loads behind the first MMA, which halves the bytes in flight. An opaque
        # zero (min(m, 0), m >= 1) that depends on one word of every prologue load keeps them all issued first.
        tie = cutlass.Int32(0)
        for s in cutlass.range_constexpr(self.depth):
            for tile in w_buf[s]:
                for v in tile:
                    tie = tie ^ v[0]
            for v in x_buf[s]:
                tie = tie ^ v[0]
        zero = cutlass.Float32(tie & cutlass.min(m, 0))
        acc = [
            [(cutlass.Float32(0.0),) * 4 for _ in range(self.nt)] for _ in range(self.rt)
        ]  # acc[tile][token tile] = the MMA's c0..c3
        acc[0][0] = (zero, cutlass.Float32(0.0), cutlass.Float32(0.0), cutlass.Float32(0.0))
        for s in cutlass.range_constexpr(self.steps):
            xs = x_buf[s % self.depth]
            for half in cutlass.range_constexpr(2):
                for t in cutlass.range_constexpr(self.rt):
                    lo, hi = w_buf[s % self.depth][t]
                    a = (lo[2 * half], hi[2 * half], lo[2 * half + 1], hi[2 * half + 1])
                    for j in cutlass.range_constexpr(self.nt):
                        acc[t][j] = _mma_bf16(acc[t][j], a, (xs[j][2 * half], xs[j][2 * half + 1]))
            if cutlass.const_expr(s + self.depth < self.steps):
                w_buf[s % self.depth] = _load_w(w_rows, s + self.depth)
                x_buf[s % self.depth] = _load_x(x_row, s + self.depth, self.x_opcode)

        # Partials of the wk warps: [warp][weight tile][token tile][lane][c0..c3], summed in warp order.
        tiles = self.rt * self.nt
        part = storage.part.get_tensor(cute.make_layout(self.wk * tiles * 128))
        for t in cutlass.range_constexpr(self.rt):
            for j in cutlass.range_constexpr(self.nt):
                for i in cutlass.range_constexpr(4):
                    part[(((warp * self.rt + t) * self.nt + j) * 32 + lane) * 4 + i] = acc[t][j][i]
        cute.arch.sync_threads()

        out_words = cute.recast_ptr(mOut.iterator, dtype=cutlass.Int32)
        pairs = tiles * 64  # (weight tile, token, feature pair) outputs of the CTA
        for base in cutlass.range_constexpr(0, pairs, self.threads):
            idx = base + tidx
            if idx < pairs:
                t, rem = idx // (self.nt * 64), idx % (self.nt * 64)
                tok, p = rem // 8, rem % 8
                j, col = tok // 8, tok % 8
                # c-fragment slot of feature 2p (and 2p + 1: the lane 4 higher) of token ``tok`` in tile (t, j)
                src0 = ((t * self.nt + j) * 32 + 4 * (2 * p % 8) + col // 2) * 4 + 2 * (2 * p // 8) + col % 2
                src1 = src0 + 16
                total0 = part[src0]
                total1 = part[src1]
                for w in cutlass.range_constexpr(1, self.wk):
                    total0 = total0 + part[w * tiles * 128 + src0]
                    total1 = total1 + part[w * tiles * 128 + src1]
                if tok < m:
                    word = tok * (n // 2) + (bidx * self.rows + t * TILE_ROWS) // 2 + p
                    _stg_b32(out_words + word, _cvt_bf16x2(total0, total1))
