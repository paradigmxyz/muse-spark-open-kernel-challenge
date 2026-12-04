"""CuTe DSL split-KV attention for the speculative verify step on SM90: FP8 query and paged FP8 KV cache.

Shape it serves (anything else stays on FA3, see ``muse_spark_verify_attn.py``): page size 1, two KV heads of
dimension 64 per GPU, 8 query heads per KV head, ``Q_LEN`` = 8 query tokens per request, causal inside the block,
optionally a left window. The 8 tokens x 8 heads of one KV head are the 64 rows of one wgmma M tile.

Work split. A CTA owns BOTH KV heads (one warpgroup each), so every cached slot is read as whole 128-byte rows
(the two heads' K, then V). The keys each request attends to (``[lo, seqlen)``, ``lo`` from the window) are cut
into tiles of 128 keys; all requests' tiles are concatenated and cut into ``num_ctas`` equal ranges (one wave on
the GPU's SMs, the grid depends only on the SM count). A CTA walks its range, crossing request boundaries; each
(CTA, request) piece is a "segment" whose FP32 output and log-sum-exp go to partial slot ``cta + request``
(unique: both indices only grow along the tile order). A request covered by one segment is written directly
(BF16); the others are combined by a second kernel in a fixed order (ascending CTA), so results are deterministic
and the grid is the same at every replay of a CUDA graph (the split is recomputed on the device from
``cache_seqlens``).

Numerics follow FA3's FP8 path step by step: S = Q K^T by an FP8 wgmma (FP32 accumulator); running row max;
P = exp2(S * scale_log2 - (max * scale_log2 - 8)) in FP32 (FA3's ``Max_offset`` of 8 for FP8, so P is in (0, 256]);
the FP32 row sum is taken before rounding; P rounded to e4m3 (``cvt.rn.satfinite``) and multiplied by V with an
FP8 wgmma. Each tile's P V goes to a fresh FP32 accumulator that is added to the running output in FP32
(``O = O * alpha + PV``), at least as accurate as FA3's chained accumulator. Partials and the combine are FP32.

Pipeline (no warp specialization): all 256 threads issue ``cp.async`` 16-byte copies of the K and V rows of the
tile ``STAGES - 1`` ahead, then compute the current one. V is transposed in shared memory by its warpgroup
(K-major V^T for the FP8 wgmma, keys in the order the P registers hold them, so no register shuffle). PDL: both
kernels wait for the previous grid before their first global read and release their dependents right after.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import Float32, Int32, const_expr
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op

Q_LEN = 8  # query tokens per request (verify width)
GROUP = 8  # query heads per KV head
ROWS = Q_LEN * GROUP  # 64: one wgmma M tile per KV head
KV_HEADS = 2  # one warpgroup each
HEAD_DIM = 64
ROW_BYTES = KV_HEADS * HEAD_DIM  # one cached slot of K (or V), both heads, FP8
BLOCK_N = 128  # keys per tile
THREADS = 128 * KV_HEADS
MAX_BATCH = 256  # requests per call (the schedule lives in shared memory)
P_MAX_OFFSET = 8.0  # FA3 FP8: P = exp2(s - max + 8), so P is in (0, 256] before its e4m3 rounding
K_TILE_BYTES = BLOCK_N * HEAD_DIM  # one head's K tile (FP8)
V_RAW_BYTES = BLOCK_N * ROW_BYTES  # both heads' V rows of a tile, as copied
COMBINE_THREADS = 128  # one token of one request: 16 heads x 8 groups of 8 dims


# ----------------------------------------------------------------------------- PTX helpers


def _v(x, loc, ip):
    if isinstance(x, int):
        x = Int32(x)
    elif isinstance(x, float):
        x = Float32(x)
    return x.ir_value(loc=loc, ip=ip)


def _asm(ret, args, ptx, cons, loc, ip, side=False):
    return llvm.inline_asm(
        ret, [_v(a, loc, ip) for a in args], ptx, cons, has_side_effects=side, asm_dialect=0, loc=loc, ip=ip
    )


def _struct(*types):
    return ir.Type.parse("!llvm.struct<(" + ",".join(types) + ")>")


@dsl_user_op
def _ldg_s32(addr, *, loc=None, ip=None):
    """Plain (coherent) 4-byte load: issued after ``griddepcontrol.wait``."""
    return Int32(_asm(T.i32(), [addr], "ld.global.s32 $0, [$1];", "=r,l", loc, ip, side=True))


@dsl_user_op
def _ldg_v4(addr, *, loc=None, ip=None):
    st = _asm(_struct("i32", "i32", "i32", "i32"), [addr], "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
              "=r,=r,=r,=r,l", loc, ip, side=True)  # fmt: skip
    return tuple(Int32(llvm.extractvalue(T.i32(), st, [i])) for i in range(4))


@dsl_user_op
def _ldcg_v4_f32(addr, *, loc=None, ip=None):
    """16-byte load at L2 (partials written by the previous grid)."""
    st = _asm(_struct("f32", "f32", "f32", "f32"), [addr], "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
              "=f,=f,=f,=f,l", loc, ip)  # fmt: skip
    return tuple(Float32(llvm.extractvalue(T.f32(), st, [i])) for i in range(4))


@dsl_user_op
def _ldcg_f32(addr, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [addr], "ld.global.cg.f32 $0, [$1];", "=f,l", loc, ip))


@dsl_user_op
def _cp_async_16(dst, src, *, loc=None, ip=None):
    """16 bytes global -> shared, through L2 only (``dst`` a shared address, ``src`` a global address)."""
    _asm(None, [dst, src], "cp.async.cg.shared.global [$0], [$1], 16;", "r,l,~{memory}", loc, ip, side=True)


@dsl_user_op
def _cp_async_16_hint(dst, src, policy, *, loc=None, ip=None):
    """``_cp_async_16`` with an L2 cache policy (``_evict_first_policy``)."""
    _asm(None, [dst, src, policy], "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2;", "r,l,l,~{memory}",
         loc, ip, side=True)  # fmt: skip


@dsl_user_op
def _evict_first_policy(*, loc=None, ip=None):
    """L2 policy marking the streamed K/V lines first to evict, so the page table, partials and code stay in L2."""
    return cutlass.Int64(_asm(T.i64(), [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l", loc, ip))


@dsl_user_op
def _cp_async_4(dst, src, *, loc=None, ip=None):
    """4 bytes global -> shared (a page-table entry)."""
    _asm(None, [dst, src], "cp.async.ca.shared.global [$0], [$1], 4;", "r,l,~{memory}", loc, ip, side=True)


@dsl_user_op
def _lds_s32(addr, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [addr], "ld.shared.b32 $0, [$1];", "=r,r,~{memory}", loc, ip, side=True))


@dsl_user_op
def _lds_v4(addr, *, loc=None, ip=None):
    st = _asm(_struct("i32", "i32", "i32", "i32"), [addr], "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
              "=r,=r,=r,=r,r,~{memory}", loc, ip, side=True)  # fmt: skip
    return tuple(Int32(llvm.extractvalue(T.i32(), st, [i])) for i in range(4))


@dsl_user_op
def _sts_v4(addr, w, *, loc=None, ip=None):
    _asm(None, [addr, *w], "st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r,~{memory}", loc, ip, side=True)


@dsl_user_op
def _sts_b32(addr, w, *, loc=None, ip=None):
    _asm(None, [addr, w], "st.shared.b32 [$0], $1;", "r,r,~{memory}", loc, ip, side=True)


@dsl_user_op
def _prmt(a, b, sel: int, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [a, b], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r", loc, ip))


@dsl_user_op
def _prmt_r(a, b, sel, *, loc=None, ip=None):
    """``_prmt`` with the selector in a register."""
    return Int32(_asm(T.i32(), [a, b, sel], "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r", loc, ip))


@dsl_user_op
def _ldsm_x4_trans(addr, *, loc=None, ip=None):
    """``ldmatrix .x4 .trans`` of four 8 x 8 b16 matrices (lane 8 m + r: address of row r of matrix m)."""
    st = _asm(_struct("i32", "i32", "i32", "i32"), [addr],
              "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
              "=r,=r,=r,=r,r,~{memory}", loc, ip, side=True)  # fmt: skip
    return tuple(Int32(llvm.extractvalue(T.i32(), st, [i])) for i in range(4))


@dsl_user_op
def _stsm_x4(addr, w, *, loc=None, ip=None):
    """``stmatrix .x4`` of four 8 x 8 b16 matrices (lane 8 m + r: address of row r of matrix m)."""
    _asm(None, [addr, *w], "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};",
         "r,r,r,r,r,~{memory}", loc, ip, side=True)  # fmt: skip


@dsl_user_op
def _ex2(x, *, loc=None, ip=None):
    """exp2 as FA3 computes it (``exp2f`` under fast math: MUFU.EX2)."""
    return Float32(_asm(T.f32(), [x], "ex2.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _lg2(x, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [x], "lg2.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _rcp(x, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [x], "rcp.rn.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _fmax(a, b, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [a, b], "max.f32 $0, $1, $2;", "=f,f,f", loc, ip))


@dsl_user_op
def _ffma(a, b, c, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [a, b, c], "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", loc, ip))


@dsl_user_op
def _sel_f32(cond, a, b, *, loc=None, ip=None):
    """``a if cond else b`` for floats."""
    return Float32(cutlass.select_(cond, a, b))


@dsl_user_op
def _bar_sync(bar_id, threads: int, *, loc=None, ip=None):
    """Named barrier over `threads` threads (one warpgroup)."""
    _asm(None, [bar_id], f"bar.sync $0, {threads};", "r,~{memory}", loc, ip, side=True)


@dsl_user_op
def _e4m3x4(a, b, c, d, *, loc=None, ip=None):
    """Four FP32 values rounded to e4m3 (RN, saturating, as FA3 converts P), packed low byte first: [a, b, c, d]."""
    return Int32(
        _asm(T.i32(), [a, b, c, d],
             "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; "
             "mov.b32 $0, {lo, hi}; }",
             "=r,f,f,f,f", loc, ip)  # fmt: skip
    )


@dsl_user_op
def _stg_bf16x2(addr, a, b, *, loc=None, ip=None):
    _asm(None, [addr, a, b], "{ .reg .b32 t; cvt.rn.bf16x2.f32 t, $2, $1; st.global.b32 [$0], t; }",
         "l,f,f,~{memory}", loc, ip, side=True)  # fmt: skip


@dsl_user_op
def _stg_bf16x8(addr, v, *, loc=None, ip=None):
    _asm(None, [addr, *v],
         "{ .reg .b32 a, b, c, d; cvt.rn.bf16x2.f32 a, $2, $1; cvt.rn.bf16x2.f32 b, $4, $3; "
         "cvt.rn.bf16x2.f32 c, $6, $5; cvt.rn.bf16x2.f32 d, $8, $7; st.global.v4.b32 [$0], {a, b, c, d}; }",
         "l,f,f,f,f,f,f,f,f,~{memory}", loc, ip, side=True)  # fmt: skip


@dsl_user_op
def _stg_f32x2(addr, a, b, *, loc=None, ip=None):
    _asm(None, [addr, a, b], "st.global.v2.f32 [$0], {$1, $2};", "l,f,f,~{memory}", loc, ip, side=True)


@dsl_user_op
def _stg_f32(addr, a, *, loc=None, ip=None):
    _asm(None, [addr, a], "st.global.f32 [$0], $1;", "l,f,~{memory}", loc, ip, side=True)


def _swz64(off):
    """64-byte swizzle of the K-major FP8 wgmma tiles (Q, K): 16-byte chunk ^= bits 7-8 of the offset."""
    return off ^ ((off >> 3) & 0x30)


def _swz128(off):
    """128-byte swizzle (V^T tile, and the raw V rows): 16-byte chunk ^= row % 8."""
    return off ^ ((off >> 3) & 0x70)


def _vt_key(p):
    """Key (within a 32-key block) whose P sits at position ``p`` of the FP8 wgmma A fragment.

    Thread (g, tq) of a warp holds A positions 4 tq + i and 16 + 4 tq + i (i < 4) and, from the QK^T accumulator,
    keys 8 m + 2 tq + e. Matching them (keys 2 tq, 2 tq + 1, 2 tq + 8, 2 tq + 9 in the low half) lets the P
    registers feed the PV wgmma as they are; V^T is stored with the same key order."""
    return 16 * (p // 16) + 8 * ((p % 4) // 2) + 2 * ((p % 16) // 4) + (p % 2)


# ----------------------------------------------------------------------------- kernels


class VerifyAttnSm90:
    def __init__(self, window: bool, use_pdl: bool, stages: int = 4, decouple: bool = False, overlap: bool = False,
                 p_offset: float = P_MAX_OFFSET, evict: int = 0, ptq: int = 0, vtx: int = 0):  # fmt: skip
        """``decouple``: each warpgroup copies its own head's half rows and syncs only with itself (named barrier),
        so the two heads drift apart instead of meeting at a CTA barrier every tile (their exp2 phases no longer
        coincide). Off: all 256 threads copy whole rows and meet at ``bar.sync 0`` every tile.
        ``overlap``: FA3's PV structure, O rescaled then accumulated by the wgmma itself (chained, as FA3), left in
        flight into the next tile (its copies, QK^T issue and V transpose; V^T double-buffered). Off: a fresh FP32
        accumulator per tile, waited, then O = O * alpha + PV.
        ``evict``: the K/V copies carry an ``L2::evict_first`` policy (the 0.65 GB stream stops evicting the page
        table and the partials the combine reads). ``ptq``: page-table entries ride in the cp.async ring (each
        thread copies its own 4 entries into shared memory ``STAGES - 1`` tiles before the K/V copies that use them)
        instead of ``ld.global`` into registers one tile ahead, so no tile waits on a page-table load.
        ``vtx``: V transposed by ``ldmatrix.trans`` + PRMT + ``stmatrix`` (4 + 16 + 4 instructions per thread and
        tile instead of 4 + 32 + 16). All three change no arithmetic."""
        self.window, self.use_pdl, self.stages, self.p_offset = window, use_pdl, stages, p_offset
        self.decouple, self.overlap = decouple, overlap
        self.evict, self.ptq, self.vtx = bool(evict), bool(ptq), bool(vtx)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,  # uint8 [B * Q_LEN, 16 * 64]: FP8 e4m3 query
        mK: cute.Tensor,  # uint8 [slots, 128]: FP8 K cache, both heads per slot
        mV: cute.Tensor,  # uint8 [slots, 128]
        mPT: cute.Tensor,  # int32 [B, width]: slot of each key
        mSeq: cute.Tensor,  # int32 [B]: keys per request (cache_seqlens, new tokens included)
        mO: cute.Tensor,  # bf16 [B * Q_LEN, 16 * 64]
        mOp: cute.Tensor,  # f32 [(num_ctas + B) * 128, 64]: partial outputs
        mLse: cute.Tensor,  # f32 [(num_ctas + B) * 128]: partial log2-sum-exp2
        scale_log2: Float32,
        window_left: Int32,
        num_ctas: Int32,
        stream: cuda.CUstream,
    ):
        k_major = warpgroup.OperandMajorMode.K
        f8 = cutlass.Float8E4M3FN
        tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(f8, f8, k_major, k_major, Float32, (1, 1, 1), (ROWS, BLOCK_N))
        tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(
            f8, f8, k_major, k_major, Float32, (1, 1, 1), (ROWS, HEAD_DIM), a_source=warpgroup.OperandSource.RMEM
        )
        row_major = utils.LayoutEnum.ROW_MAJOR
        sq_layout = sm90_utils.make_smem_layout_a(row_major, (ROWS, BLOCK_N, HEAD_DIM), f8, KV_HEADS)
        sk_layout = sm90_utils.make_smem_layout_b(row_major, (ROWS, BLOCK_N, HEAD_DIM), f8, KV_HEADS * self.stages)
        vt_buffers = KV_HEADS * (2 if self.overlap else 1)
        svt_layout = sm90_utils.make_smem_layout_b(row_major, (ROWS, HEAD_DIM, BLOCK_N), f8, vt_buffers)

        @cute.struct
        class Shared:
            start: cute.struct.MemRange[Int32, MAX_BATCH + 1]
            seq: cute.struct.MemRange[Int32, MAX_BATCH]
            sK: cute.struct.Align[cute.struct.MemRange[f8, cute.cosize(sk_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, V_RAW_BYTES * self.stages], 1024]
            sVt: cute.struct.Align[cute.struct.MemRange[f8, cute.cosize(svt_layout)], 1024]
            sQ: cute.struct.Align[cute.struct.MemRange[f8, cute.cosize(sq_layout)], 1024]
            if const_expr(self.ptq):  # [stage][j][thread]: page-table entries of the tile copied S - 1 tiles later
                pt: cute.struct.Align[cute.struct.MemRange[Int32, self.stages * 4 * THREADS], 16]

        @cute.struct
        class SharedPlan:
            start: cute.struct.MemRange[Int32, MAX_BATCH + 1]
            seq: cute.struct.MemRange[Int32, MAX_BATCH]

        self.shared, self.shared_plan = Shared, SharedPlan
        batch = mSeq.shape[0]
        self.attn_kernel(
            mQ, mK, mV, mPT, mSeq, mO, mOp, mLse, scale_log2, window_left, num_ctas,
            tiled_mma_qk, tiled_mma_pv, sq_layout, sk_layout, svt_layout,
        ).launch(grid=[num_ctas, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=self.use_pdl,
                 **({"min_blocks_per_mp": 1} if self.vtx else {}))  # fmt: skip
        # (vtx: ptxas otherwise aims at 128 registers, 2 CTAs per SM that the shared memory never allows, and
        # recomputes the copy addresses in the loop)
        self.combine_kernel(mSeq, mO, mOp, mLse, window_left, num_ctas).launch(
            grid=[batch * Q_LEN, 1, 1], block=[COMBINE_THREADS, 1, 1], stream=stream, use_pdl=self.use_pdl
        )

    # --- the schedule: tile ranges per request, recomputed by every CTA from cache_seqlens

    @cute.jit
    def _lo(self, seq: Int32, window_left: Int32) -> Int32:
        """First key any query token of the request attends to."""
        lo = Int32(0)
        if const_expr(self.window):
            lo = cutlass.max(seq - Q_LEN - window_left, Int32(0))
        return lo

    @cute.jit
    def _plan(self, mSeq: cute.Tensor, sStart: cute.Tensor, sSeq: cute.Tensor, window_left: Int32):
        """Warp 0: sStart[b] = first tile of request b in the concatenated tile list, sStart[B] = total; sSeq = lengths."""
        lane = cute.arch.lane_idx()
        batch = mSeq.shape[0]
        seq_base = mSeq.iterator.toint()
        carry = Int32(0)
        for base in cutlass.range(0, batch, 32, unroll=1):
            b = base + lane
            tiles = Int32(0)
            if b < batch:
                seq = _ldg_s32(seq_base + cutlass.Int64(b) * 4)
                sSeq[b] = seq
                tiles = (cutlass.max(seq - self._lo(seq, window_left), Int32(0)) + (BLOCK_N - 1)) // BLOCK_N
            incl = tiles
            for k in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(incl, 1 << k)
                if lane >= (1 << k):
                    incl = incl + up
            if b < batch:
                sStart[b] = carry + incl - tiles
            carry = carry + cute.arch.shuffle_sync(incl, 31)
        if lane == 0:
            sStart[batch] = carry

    # --- attention

    @cute.kernel
    def attn_kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mPT: cute.Tensor,
        mSeq: cute.Tensor,
        mO: cute.Tensor,
        mOp: cute.Tensor,
        mLse: cute.Tensor,
        scale_log2: Float32,
        window_left: Int32,
        num_ctas: Int32,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        sq_layout: cute.ComposedLayout,
        sk_layout: cute.ComposedLayout,
        svt_layout: cute.ComposedLayout,
    ):
        S = self.stages
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared)
        sStart = storage.start.get_tensor(cute.make_layout(MAX_BATCH + 1))
        sSeq = storage.seq.get_tensor(cute.make_layout(MAX_BATCH))
        sK = storage.sK.get_tensor(sk_layout.outer, swizzle=sk_layout.inner)
        sVt = storage.sVt.get_tensor(svt_layout.outer, swizzle=svt_layout.inner)
        sQ = storage.sQ.get_tensor(sq_layout.outer, swizzle=sq_layout.inner)
        k_smem = storage.sK.data_ptr().toint()
        v_smem = storage.sV.data_ptr().toint()
        vt_smem = storage.sVt.data_ptr().toint()
        q_smem = storage.sQ.data_ptr().toint()

        if warp_idx == 0:
            self._plan(mSeq, sStart, sSeq, window_left)
        cute.arch.sync_threads()

        batch = mSeq.shape[0]
        total = sStart[batch]
        chunk = (total + num_ctas - 1) // num_ctas
        t0 = cta * chunk
        t1 = cutlass.min(t0 + chunk, total)

        if t0 < t1:
            q_base = mQ.iterator.toint()
            k_base = mK.iterator.toint()
            v_base = mV.iterator.toint()
            pt_base = mPT.iterator.toint()
            pt_width = cutlass.Int64(mPT.stride[0])  # row stride (int32 entries)
            o_base = mO.iterator.toint()
            op_base = mOp.iterator.toint()
            lse_base = mLse.iterator.toint()

            # Copy roles: 16-byte chunk `pc` of the 128-byte slot rows of keys prow + 32 j (chunks 0-3: head 0, 4-7:
            # head 1). Coupled: all 256 threads, whole rows. Decoupled: warpgroup h copies its head's 4 chunks.
            pc = tidx % 8
            prow = tidx // 8
            if const_expr(self.decouple):
                pc = (tidx // 128) * 4 + tidx % 4
                prow = (tidx % 128) // 4
            k_dst = [k_smem + (pc // 4) * S * K_TILE_BYTES + _swz64((prow + 32 * j) * HEAD_DIM + (pc % 4) * 16)
                     for j in range(4)]  # fmt: skip
            v_dst = [v_smem + _swz128((prow + 32 * j) * ROW_BYTES + pc * 16) for j in range(4)]
            slots = cute.make_rmem_tensor((4,), Int32)  # the next tile to copy: its 4 slots
            cursor = cute.make_rmem_tensor((2,), Int32)  # request of the page-table tile, of the computed tile

            # Request of tile t0 (both cursors).
            b0 = Int32(0)
            nxt = sStart[1]
            while t0 >= nxt:
                b0 = b0 + 1
                nxt = sStart[b0 + 1]
            cursor[0] = b0
            cursor[1] = b0
            policy = _evict_first_policy() if const_expr(self.evict) else None
            pt_smem = storage.pt.data_ptr().toint() if const_expr(self.ptq) else None
            pt_args = (t1, cursor, sStart, sSeq, window_left, pt_base, pt_width, prow, pt_smem, tidx)

            # Prologue: page-table rows of the first STAGES - 1 tiles, then their copies. With `ptq`, copy group s
            # also carries the page-table entries of tile t0 + S - 1 + s (complete when group s is waited for).
            pre = []
            for s in cutlass.range_constexpr(S - 1):
                self._load_slots(cutlass.min(t0 + s, t1 - 1), cursor, sStart, sSeq, window_left, pt_base, pt_width,
                                 prow, slots)  # fmt: skip
                pre.append((slots[0], slots[1], slots[2], slots[3]))
            for s in cutlass.range_constexpr(S - 1):
                if t0 + s < t1:
                    self._issue(pre[s], s, k_base, v_base, pc, k_dst, v_dst, policy)
                if const_expr(self.ptq):
                    self._issue_pt(t0 + S - 1 + s, (S - 1 + s) % S, *pt_args)
                cute.arch.cp_async_commit_group()
            if const_expr(not self.ptq):
                self._load_slots(cutlass.min(t0 + S - 1, t1 - 1), cursor, sStart, sSeq, window_left, pt_base,
                                 pt_width, prow, slots)  # fmt: skip

            # Compute roles: warpgroup `h` = KV head h.
            h = tidx // 128
            t = tidx % 128
            w = t // 32
            lane = t % 32
            g = lane // 4
            tq = lane % 4
            thr_qk = tiled_mma_qk.get_slice(t)
            thr_pv = tiled_mma_pv.get_slice(t)
            tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
            tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
            tOrVt = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
            tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((ROWS, BLOCK_N)))
            tOrP_w = cute.recast_tensor(tOrP, Int32)
            acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((ROWS, BLOCK_N)), Float32)
            acc_T = cute.make_rmem_tensor(thr_pv.partition_shape_C((ROWS, HEAD_DIM)), Float32)
            acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((ROWS, HEAD_DIM)), Float32)
            tScS = thr_qk.partition_C(cute.make_identity_tensor((ROWS, BLOCK_N)))
            stat = cute.make_rmem_tensor((6,), Float32)  # row max (2), row sum (2), rescale (2): rows g, g + 8
            neg_inf = Float32(float("-inf"))
            vtx_args = None
            if const_expr(self.vtx):
                vtx_args = self._vtx_setup(h, w, lane)

            for n in cutlass.range(t0, t1, 1, unroll=1):
                j = n - t0
                stage = j % S
                cute.arch.cp_async_wait_group(S - 2)
                cute.arch.fence_view_async_shared()
                if const_expr(self.decouple):
                    _bar_sync(1 + h, 128)
                else:
                    cute.arch.sync_threads()

                # Producer: copies of tile n + S - 1 (the stage read at tile n - 1), then its successor's slots
                # (`ptq`: the slots were copied to shared memory with group j; the entries of tile n + 2 S - 2 go
                # with this group, in the ring place of tile n - 2 + S, read at the previous tile).
                if n + S - 1 < t1:
                    slot4 = (slots[0], slots[1], slots[2], slots[3])
                    if const_expr(self.ptq):
                        ring = pt_smem + (((j + S - 1) % S) * 4 * THREADS + tidx) * 4
                        slot4 = tuple(_lds_s32(ring + jj * THREADS * 4) for jj in range(4))
                    self._issue(slot4, (j + S - 1) % S, k_base, v_base, pc, k_dst, v_dst, policy)
                if const_expr(self.ptq):
                    self._issue_pt(n + 2 * S - 2, (j + 2 * S - 2) % S, *pt_args)
                cute.arch.cp_async_commit_group()
                if const_expr(not self.ptq):
                    self._load_slots(cutlass.min(n + S, t1 - 1), cursor, sStart, sSeq, window_left, pt_base,
                                     pt_width, prow, slots)  # fmt: skip

                # Request of tile n.
                cb = cursor[1]
                cend = sStart[cb + 1]
                while n >= cend:
                    cb = cb + 1
                    cend = sStart[cb + 1]
                cursor[1] = cb
                cstart = sStart[cb]
                seq = sSeq[cb]
                key0 = self._lo(seq, window_left) + (n - cstart) * BLOCK_N

                if cutlass.or_(n == t0, n == cstart):  # a segment starts: this request's queries, fresh state
                    self._load_q(q_base, q_smem, cb, h, t)
                    cute.arch.fence_view_async_shared()
                    _bar_sync(1 + h, 128)
                    stat[0] = neg_inf
                    stat[1] = neg_inf
                    stat[2] = Float32(0.0)
                    stat[3] = Float32(0.0)
                    acc_O.fill(0.0)

                # S = Q K^T (FP8 wgmma, FP32 accumulator), overlapped with the V transpose.
                warpgroup.fence()
                atom_qk = cute.make_mma_atom(tiled_mma_qk.op)
                atom_qk.set(warpgroup.Field.ACCUMULATE, False)
                for kb in cutlass.range_constexpr(cute.size(tSrQ.shape[2])):
                    cute.gemm(atom_qk, acc_S, tSrQ[None, None, kb, h], tSrK[None, None, kb, h * S + stage], acc_S)
                    atom_qk.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                vt = h
                if const_expr(self.overlap):  # PV(n - 1) may still read the other buffer
                    vt = 2 * h + j % 2
                if const_expr(self.vtx):
                    self._transpose_v_ldsm(v_smem + stage * V_RAW_BYTES, vt_smem + vt * K_TILE_BYTES, *vtx_args)
                else:
                    self._transpose_v(v_smem + stage * V_RAW_BYTES, vt_smem + vt * K_TILE_BYTES, h, w, lane)
                cute.arch.fence_view_async_shared()
                warpgroup.wait_group(0)

                # Masks: keys past each token's causal limit (last tile), keys before its window (first tiles).
                limit = seq - Q_LEN
                need = key0 + BLOCK_N > limit
                if const_expr(self.window):
                    need = cutlass.or_(need, key0 < limit + (Q_LEN - 1) - window_left)
                if need:
                    for i in cutlass.range_constexpr(cute.size(acc_S)):
                        row, col = tScS[i]
                        key = key0 + col
                        qpos = limit + row // GROUP
                        bad = key > qpos
                        if const_expr(self.window):
                            bad = cutlass.or_(bad, key < qpos - window_left)
                        acc_S[i] = _sel_f32(bad, neg_inf, acc_S[i])

                # Online softmax, FA3's order: row max, rescale, P = exp2(s * c - (max * c - 8)), FP32 row sum.
                for r in cutlass.range_constexpr(2):
                    idx = [i for i in range(cute.size(acc_S)) if (i // 2) % 2 == r]  # this row's 32 values
                    part = [acc_S[i] for i in idx[:4]]  # 4 independent chains (max is exact in any order)
                    for k in cutlass.range_constexpr(4, len(idx)):
                        part[k % 4] = _fmax(part[k % 4], acc_S[idx[k]])
                    mx = _fmax(_fmax(part[0], part[1]), _fmax(part[2], part[3]))
                    mx = _fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=2))
                    mx = _fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=1))
                    m_prev = stat[r]
                    m_new = _fmax(m_prev, mx)
                    stat[r] = m_new
                    is_inf = m_new == neg_inf
                    m_cur = _sel_f32(is_inf, Float32(0.0), m_new)
                    alpha = _ex2((m_prev - m_cur) * scale_log2)
                    stat[4 + r] = alpha
                    m_scaled = _sel_f32(is_inf, Float32(0.0), _ffma(m_new, scale_log2, Float32(-self.p_offset)))
                    sums = [Float32(0.0)] * 4  # 4 independent FP32 chains (a reordered FP32 sum)
                    for k in cutlass.range_constexpr(len(idx)):
                        p = _ex2(_ffma(acc_S[idx[k]], scale_log2, -m_scaled))
                        acc_S[idx[k]] = p
                        sums[k % 4] = p if k < 4 else sums[k % 4] + p
                    stat[2 + r] = stat[2 + r] * alpha + ((sums[0] + sums[1]) + (sums[2] + sums[3]))

                # P -> e4m3 A fragment (positions as _vt_key orders the keys of V^T).
                for kb in cutlass.range_constexpr(BLOCK_N // 32):
                    for reg in cutlass.range_constexpr(4):
                        i0 = 16 * kb + 2 * (reg % 2) + 8 * (reg // 2)
                        tOrP_w[4 * kb + reg] = _e4m3x4(acc_S[i0], acc_S[i0 + 1], acc_S[i0 + 4], acc_S[i0 + 5])

                if const_expr(self.overlap):
                    # FA3: O *= alpha (PV(n - 1) completed at the wait above), then O += P V in the wgmma, not waited.
                    for i in cutlass.range_constexpr(cute.size(acc_O)):
                        acc_O[i] = acc_O[i] * stat[4 + (i // 2) % 2]
                    _bar_sync(1 + h, 128)  # V^T complete
                    warpgroup.fence()
                    atom_pv = cute.make_mma_atom(tiled_mma_pv.op)
                    atom_pv.set(warpgroup.Field.ACCUMULATE, True)
                    for kb in cutlass.range_constexpr(cute.size(tOrP.shape[2])):
                        cute.gemm(atom_pv, acc_O, tOrP[None, None, kb], tOrVt[None, None, kb, vt], acc_O)
                    warpgroup.commit_group()
                else:
                    # PV (FP8 wgmma from registers, fresh FP32 accumulator), then O = O * alpha + PV in FP32.
                    _bar_sync(1 + h, 128)  # V^T complete
                    warpgroup.fence()
                    atom_pv = cute.make_mma_atom(tiled_mma_pv.op)
                    atom_pv.set(warpgroup.Field.ACCUMULATE, False)
                    for kb in cutlass.range_constexpr(cute.size(tOrP.shape[2])):
                        cute.gemm(atom_pv, acc_T, tOrP[None, None, kb], tOrVt[None, None, kb, vt], acc_T)
                        atom_pv.set(warpgroup.Field.ACCUMULATE, True)
                    warpgroup.commit_group()
                    warpgroup.wait_group(0)
                    for i in cutlass.range_constexpr(cute.size(acc_O)):
                        acc_O[i] = _ffma(acc_O[i], stat[4 + (i // 2) % 2], acc_T[i])

                if cutlass.or_(n == t1 - 1, n == cend - 1):  # the segment ends
                    if const_expr(self.overlap):
                        warpgroup.wait_group(0)
                    single = cstart // chunk == (cend - 1) // chunk
                    self._finish(acc_O, stat, scale_log2, single, cb, cta + cb, h, w, g, tq,
                                 o_base, op_base, lse_base)  # fmt: skip

    @cute.jit
    def _load_slots(self, n: Int32, cursor, sStart, sSeq, window_left: Int32, pt_base, pt_width, prow: Int32, slots):
        """Slots of this thread's 4 keys of tile n (keys past the request's end read its last key: masked)."""
        b = cursor[0]
        nxt = sStart[b + 1]
        while n >= nxt:
            b = b + 1
            nxt = sStart[b + 1]
        cursor[0] = b
        seq = sSeq[b]
        key0 = self._lo(seq, window_left) + (n - sStart[b]) * BLOCK_N
        row = pt_base + cutlass.Int64(b) * pt_width * 4
        for j in cutlass.range_constexpr(4):
            key = cutlass.min(key0 + prow + 32 * j, seq - 1)
            slots[j] = _ldg_s32(row + cutlass.Int64(key) * 4)

    @cute.jit
    def _issue_pt(self, n: Int32, place: Int32, t1: Int32, cursor, sStart, sSeq, window_left: Int32, pt_base,
                  pt_width, prow: Int32, pt_smem, tidx: Int32):  # fmt: skip
        """`ptq`: cp.async of the page-table entries of this thread's 4 keys of tile n (if n < t1) into ring place
        `place` (same keys and clamping as `_load_slots`)."""
        if n < t1:
            b = cursor[0]
            nxt = sStart[b + 1]
            while n >= nxt:
                b = b + 1
                nxt = sStart[b + 1]
            cursor[0] = b
            seq = sSeq[b]
            key0 = self._lo(seq, window_left) + (n - sStart[b]) * BLOCK_N
            row = pt_base + cutlass.Int64(b) * pt_width * 4
            ring = pt_smem + (place * 4 * THREADS + tidx) * 4
            for j in cutlass.range_constexpr(4):
                key = cutlass.min(key0 + prow + 32 * j, seq - 1)
                _cp_async_4(ring + j * THREADS * 4, row + cutlass.Int64(key) * 4)

    @cute.jit
    def _issue(self, slot4, stage: Int32, k_base, v_base, pc: Int32, k_dst, v_dst, policy=None):
        """cp.async of this thread's 4 K and 4 V chunks of one tile into `stage` (`policy`: L2 cache policy)."""
        k_off = stage * K_TILE_BYTES
        v_off = stage * V_RAW_BYTES
        for j in cutlass.range_constexpr(4):
            src = cutlass.Int64(slot4[j]) * ROW_BYTES + pc * 16
            if const_expr(policy is None):
                _cp_async_16(k_dst[j] + k_off, k_base + src)
                _cp_async_16(v_dst[j] + v_off, v_base + src)
            else:
                _cp_async_16_hint(k_dst[j] + k_off, k_base + src, policy)
                _cp_async_16_hint(v_dst[j] + v_off, v_base + src, policy)

    @cute.jit
    def _load_q(self, q_base, q_smem, b: Int32, h: Int32, t: Int32):
        """Head h's 64 query rows of request b (row = token * 8 + head in group) -> sQ[h] (K-major, 64 B swizzle)."""
        row = t // 2
        token = row // GROUP
        qh = h * GROUP + row % GROUP
        src = q_base + ((cutlass.Int64(b) * Q_LEN + token) * KV_HEADS * GROUP + qh) * HEAD_DIM
        for c2 in cutlass.range_constexpr(2):
            c = (t % 2) * 2 + c2
            words = _ldg_v4(src + c * 16)
            _sts_v4(q_smem + h * (ROWS * HEAD_DIM) + _swz64(row * HEAD_DIM + c * 16), words)

    @cute.jit
    def _transpose_v(self, v_tile, vt_tile, h: Int32, w: Int32, lane: Int32):
        """Head h's V (128 keys x 64 dims, rows of the raw stage) -> V^T (64 dims x 128 positions, K-major, 128 B
        swizzle). Warp w: dims 16 w .. 16 w + 15; lane l: positions 4 l .. 4 l + 3 (keys from _vt_key)."""
        kbase = 32 * (lane // 8) + 16 * ((lane % 8) // 4) + 2 * (lane % 4)
        rows = []
        for i in cutlass.range_constexpr(4):
            key = kbase + 8 * (i // 2) + i % 2
            rows.append(_lds_v4(v_tile + _swz128(key * ROW_BYTES + (h * 4 + w) * 16)))
        for q in cutlass.range_constexpr(4):
            t0 = _prmt(rows[0][q], rows[1][q], 0x5140)
            t1 = _prmt(rows[0][q], rows[1][q], 0x7362)
            t2 = _prmt(rows[2][q], rows[3][q], 0x5140)
            t3 = _prmt(rows[2][q], rows[3][q], 0x7362)
            cols = (_prmt(t0, t2, 0x5410), _prmt(t0, t2, 0x7632), _prmt(t1, t3, 0x5410), _prmt(t1, t3, 0x7632))
            for d in cutlass.range_constexpr(4):
                dim = 16 * w + 4 * q + d
                _sts_b32(vt_tile + _swz128(dim * BLOCK_N + 4 * lane), cols[d])

    @cute.jit
    def _vtx_setup(self, h: Int32, w: Int32, lane: Int32):
        """Per-thread constants of ``_transpose_v_ldsm``: the ldmatrix row offset, the 4 stmatrix row offsets
        (one per 32-key block c) and the two PRMT selectors.

        ldmatrix (call c): lane 8 m + r gives key 32 c + 8 m + r of head h's 16-byte chunk w (dims 16 w .. + 15);
        with .trans, thread (p = lane // 4, q = lane % 4) gets, from matrix m, dims 16 w + 2 p, + 1 of keys
        32 c + 8 m + 2 q, + 1. PRMT 0x6420 / 0x7531 of matrices (0, 1) and (2, 3) give dims 16 w + 2 p (even) and
        + 1 (odd) at positions 4 q .. 4 q + 3 of 16-key groups 2 c and 2 c + 1 (keys 2 q, 2 q + 1, 8 + 2 q, 9 + 2 q:
        the _vt_key order). stmatrix writes register m to row p of matrix m. Threads p >= 4 swap the two selectors, so
        each stored matrix holds 8 dims with distinct dim % 8 (8 different 16-byte chunks of the 128-byte swizzle:
        no bank conflict): matrix m, row r = dim 16 w + 2 r + ((m % 2) ^ (r >= 4)), group 2 c + m // 2."""
        r = lane % 8
        m = lane // 8
        ld_off = _swz128((8 * m + r) * ROW_BYTES + (h * 4 + w) * 16)
        dim = 16 * w + 2 * r + ((m % 2) ^ (r // 4))
        st_offs = tuple(_swz128(dim * BLOCK_N + (2 * c + m // 2) * 16) for c in range(BLOCK_N // 32))
        odd_first = lane // 4 >= 4
        sel_a = cutlass.select_(odd_first, Int32(0x7531), Int32(0x6420))
        sel_b = cutlass.select_(odd_first, Int32(0x6420), Int32(0x7531))
        return ld_off, st_offs, sel_a, sel_b

    @cute.jit
    def _transpose_v_ldsm(self, v_tile, vt_tile, ld_off, st_offs, sel_a, sel_b):
        """``_transpose_v`` by ldmatrix.trans + PRMT + stmatrix: same V^T bytes (CPU-proved in fa_compile.py)."""
        for c in cutlass.range_constexpr(BLOCK_N // 32):
            x = _ldsm_x4_trans(v_tile + ld_off + c * 32 * ROW_BYTES)
            _stsm_x4(vt_tile + st_offs[c], (_prmt_r(x[0], x[1], sel_a), _prmt_r(x[0], x[1], sel_b),
                                            _prmt_r(x[2], x[3], sel_a), _prmt_r(x[2], x[3], sel_b)))  # fmt: skip

    @cute.jit
    def _finish(self, acc_O, stat, scale_log2: Float32, single, b: Int32, slot: Int32, h: Int32, w: Int32, g: Int32,
                tq: Int32, o_base, op_base, lse_base):  # fmt: skip
        """Normalize the segment: BF16 output when it is the request's only one, else FP32 partial + log2-sum-exp2."""
        for r in cutlass.range_constexpr(2):
            total = stat[2 + r]
            total = total + cute.arch.shuffle_sync_bfly(total, offset=2)
            total = total + cute.arch.shuffle_sync_bfly(total, offset=1)
            bad = cutlass.or_(total == Float32(0.0), total != total)
            inv = _sel_f32(bad, Float32(0.0), _rcp(total))
            lse = _sel_f32(bad, Float32(float("-inf")), stat[r] * scale_log2 + _lg2(total) - Float32(self.p_offset))
            row = 16 * w + 8 * r + g  # row in head h's tile: token row // 8, query head h * 8 + g
            token = row // GROUP
            if single:
                dst = o_base + ((cutlass.Int64(b) * Q_LEN + token) * KV_HEADS * GROUP + h * GROUP + g) * HEAD_DIM * 2
                for nb in cutlass.range_constexpr(HEAD_DIM // 8):
                    i = 2 * r + 4 * nb
                    _stg_bf16x2(dst + (8 * nb + 2 * tq) * 2, acc_O[i] * inv, acc_O[i + 1] * inv)
            else:
                prow = cutlass.Int64(slot) * (KV_HEADS * ROWS) + h * ROWS + row
                dst = op_base + prow * HEAD_DIM * 4
                for nb in cutlass.range_constexpr(HEAD_DIM // 8):
                    i = 2 * r + 4 * nb
                    _stg_f32x2(dst + (8 * nb + 2 * tq) * 4, acc_O[i] * inv, acc_O[i + 1] * inv)
                if tq == 0:
                    _stg_f32(lse_base + prow * 4, lse)

    # --- combine: requests split over several CTAs

    @cute.kernel
    def combine_kernel(self, mSeq: cute.Tensor, mO: cute.Tensor, mOp: cute.Tensor, mLse: cute.Tensor,
                       window_left: Int32, num_ctas: Int32):  # fmt: skip
        """One CTA per (request, token); thread: query head t // 8, dims 8 (t % 8) .. + 7. Fixed order (ascending
        CTA): out = sum_s 2^(lse_s - max) O_s / sum_s 2^(lse_s - max), FP32, rounded once to BF16."""
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_plan)
        sStart = storage.start.get_tensor(cute.make_layout(MAX_BATCH + 1))
        sSeq = storage.seq.get_tensor(cute.make_layout(MAX_BATCH))
        if warp_idx == 0:
            self._plan(mSeq, sStart, sSeq, window_left)
        cute.arch.sync_threads()

        batch = mSeq.shape[0]
        b = bid // Q_LEN
        token = bid % Q_LEN
        total = sStart[batch]
        chunk = cutlass.max((total + num_ctas - 1) // num_ctas, Int32(1))
        start = sStart[b]
        end = sStart[b + 1]
        qh = tidx // 8
        d0 = (tidx % 8) * 8
        dst = mO.iterator.toint() + ((cutlass.Int64(b) * Q_LEN + token) * KV_HEADS * GROUP + qh) * HEAD_DIM * 2 + d0 * 2
        zero = Float32(0.0)
        if end == start:  # no key at all (a padded request): zeros, as FA3
            _stg_bf16x8(dst, (zero,) * 8)
        else:
            first = start // chunk
            last = (end - 1) // chunk
            if first != last:
                row = (qh // GROUP) * ROWS + token * GROUP + qh % GROUP
                lse_base = mLse.iterator.toint()
                op_base = mOp.iterator.toint()
                # One pass, running max (FP32): acc = sum_s 2^(lse_s - m) O_s, rescaled when m grows.
                m = Float32(float("-inf"))
                acc = cute.make_rmem_tensor((8,), Float32)
                acc.fill(0.0)
                wsum = zero
                for c in cutlass.range(first, last + 1, 1, unroll=4):
                    prow = cutlass.Int64(c + b) * (KV_HEADS * ROWS) + row
                    lse = _ldcg_f32(lse_base + prow * 4)
                    src = op_base + (prow * HEAD_DIM + d0) * 4
                    lo = _ldcg_v4_f32(src)
                    hi = _ldcg_v4_f32(src + 16)
                    m_new = _fmax(m, lse)
                    m_cur = _sel_f32(m_new == Float32(float("-inf")), zero, m_new)
                    keep = _ex2(m - m_cur)
                    wgt = _ex2(lse - m_cur)
                    m = m_new
                    wsum = _ffma(wsum, keep, wgt)
                    for k in cutlass.range_constexpr(4):
                        acc[k] = _ffma(wgt, lo[k], acc[k] * keep)
                        acc[4 + k] = _ffma(wgt, hi[k], acc[4 + k] * keep)
                inv = _sel_f32(wsum == zero, zero, _rcp(wsum))
                _stg_bf16x8(dst, tuple(acc[k] * inv for k in range(8)))
