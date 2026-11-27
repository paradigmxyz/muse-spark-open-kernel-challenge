# okc: problem=muse_bf16_proj
"""B8 (b8/b8_k256.py): the B6 kernel plus cluster-free split-K (red=2/3): the cluster only spans the W/x multicast
CTAs; split-K partners exchange bf16 partials through an L2 workspace and meet at per-tile global counters,
so pooler m=256 runs 128-row x 128-col tiles on 128 CTAs (clusters of 2) instead of 116 CTAs in clusters of 8.

B6 path (m = 128 / 256, b6/b6_kernel3.py): normal-orientation CuTe GEMM, 128-row token tiles, W pre-tiled so
every TMA box is contiguous, cluster split-K with a DSMEM reduce-scatter by warp (bf16 partials, fp32 for the
router), W multicast across the two 128-row M tiles at m=256, smem-staged coalesced epilogue.

C12 path (m <= 32 on the big layers): weights stored losslessly in 12 bits (lo byte + 4-bit sign|exponent code
against a per-layer window; out-of-window weights carried as exact per-chunk corrections), decoded in registers
straight into the RS-wgmma A fragment by a CuTe DSL kernel; a dedicated warp applies the corrections in parallel.

Hybrid: per-(layer, m-bucket) dispatch to a Gluon swap-AB split-K kernel, a Triton twin, or cuBLAS.

Kernel (both Gluon and Triton versions compute the same thing):

  out[m, n] = x[m, k] @ W[n, k]^T   computed as   acc[BN, MP] = W_tile[BN, BK] @ x_tile[MP, BK]^T

      W (big, streamed once) ---TMA ring (STAGES)---> smem ---wgmma A--+
      x (tiny, L2 resident)  ---TMA ring (STAGES)---> smem ---wgmma B--+--> acc[BN, MP] fp32

  grid = (N/BN, SPLIT, m_tiles). SPLIT > 1: every CTA red.add's its fp32 tile into ws_acc[tile]
  (kept all-zero between calls); the CTA whose counter increment returns SPLIT-1 reads the
  tile once, writes bf16/fp32 out, re-zeros the tile and resets the counter (graph-replay safe).

Router: FP32 weights split in prepare() into BF16 hi + lo; both MMA'd into one FP32 accumulator.

prepare() compiles and checks every table entry on random data; an entry whose kernel fails
to compile or mismatches falls back gluon -> triton -> cuBLAS (logged), so an API difference
in the judge's Triton cannot break correctness.
"""

from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TlDesc
except Exception:  # pragma: no cover
    _TlDesc = None

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as _GlDesc
    from triton.experimental.gluon.language.nvidia.hopper import (
        tma, mbarrier, warpgroup_mma, warpgroup_mma_wait)
    _gl_barrier = gl.barrier if hasattr(gl, "barrier") else gl.thread_barrier
    _GLUON = True
except Exception as _e:  # pragma: no cover
    _GLUON = False
    _GLUON_ERR = repr(_e)


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


# ----------------------------------------------------------------------------------------------
# Gluon kernel
# ----------------------------------------------------------------------------------------------
if _GLUON:
    @gluon.jit
    def _gl_pdl_wait(PDL: gl.constexpr):
        """PDL: wait for the previous grid (its writes visible) before touching its outputs."""
        if PDL:
            gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False,
                                      pack=1)

    @gluon.jit
    def _gl_pdl_trigger(PDL: gl.constexpr):
        """PDL trigger: intentionally a no-op. These GEMMs fill every SM (registers), so any early trigger makes the
        dependent grid's CTAs get placed onto the few SMs with room and run serially (topk: 24 CTAs/SM on 6 SMs,
        +10us; E30). Without a trigger the dependents launch as our CTAs exit, still saving launch latency."""
        pass

    @gluon.jit
    def _gl_skinny(w_desc, w2_desc, x_desc, ws_ptr, cnt_ptr, out_ptr, M, N, K,
                   SPLIT: gl.constexpr, KB_PER: gl.constexpr, STAGES: gl.constexpr,
                   HILO: gl.constexpr, OUT_F32: gl.constexpr, num_warps: gl.constexpr, PDL: gl.constexpr = False):
        _gl_pdl_wait(PDL)
        BN: gl.constexpr = w_desc.block_type.shape[0]
        BK: gl.constexpr = w_desc.block_type.shape[1]
        MP: gl.constexpr = x_desc.block_type.shape[0]
        pid_n = gl.program_id(0)
        pid_k = gl.program_id(1)
        pid_m = gl.program_id(2)
        off_n = pid_n * BN
        off_m = pid_m * MP
        nkb = gl.cdiv(K, BK)
        kb0 = pid_k * KB_PER
        n_iter = gl.minimum(KB_PER, nkb - kb0)

        w_s = gl.allocate_shared_memory(w_desc.dtype, [STAGES, BN, BK], w_desc.layout)
        w2_s = gl.allocate_shared_memory(w_desc.dtype, [STAGES if HILO else 1, BN, BK], w_desc.layout)
        x_s = gl.allocate_shared_memory(x_desc.dtype, [STAGES, MP, BK], x_desc.layout)
        bars = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
        for i in gl.static_range(STAGES):
            mbarrier.init(bars.index(i), count=1)
        if HILO:
            nbytes: gl.constexpr = 2 * w_desc.block_type.nbytes + x_desc.block_type.nbytes
        else:
            nbytes: gl.constexpr = w_desc.block_type.nbytes + x_desc.block_type.nbytes

        for i in gl.static_range(STAGES):
            pred = i < n_iter
            kk = (kb0 + i) * BK
            mbarrier.expect(bars.index(i), nbytes, pred=pred)
            tma.async_load(w_desc, [off_n, kk], bars.index(i), w_s.index(i), pred=pred)
            if HILO:
                tma.async_load(w2_desc, [off_n, kk], bars.index(i), w2_s.index(i), pred=pred)
            tma.async_load(x_desc, [off_m, kk], bars.index(i), x_s.index(i), pred=pred)

        mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, MP, 16])
        acc = gl.zeros([BN, MP], gl.float32, mma_layout)
        for i in range(n_iter):
            s = i % STAGES
            mbarrier.wait(bars.index(s), (i // STAGES) & 1)
            xt = x_s.index(s).permute((1, 0))
            acc = warpgroup_mma(w_s.index(s), xt, acc, is_async=True)
            if HILO:
                acc = warpgroup_mma(w2_s.index(s), xt, acc, is_async=True)
            # MMA i-1 has retired once <= 1 group is outstanding: refill its stage
            acc = warpgroup_mma_wait(num_outstanding=1, deps=[acc])
            j = i - 1 + STAGES
            sp = (i + STAGES - 1) % STAGES
            pred = (i > 0) & (j < n_iter)
            kk = (kb0 + j) * BK
            mbarrier.expect(bars.index(sp), nbytes, pred=pred)
            tma.async_load(w_desc, [off_n, kk], bars.index(sp), w_s.index(sp), pred=pred)
            if HILO:
                tma.async_load(w2_desc, [off_n, kk], bars.index(sp), w2_s.index(sp), pred=pred)
            tma.async_load(x_desc, [off_m, kk], bars.index(sp), x_s.index(sp), pred=pred)
        acc = warpgroup_mma_wait(num_outstanding=0, deps=[acc])
        _gl_pdl_trigger(PDL)
        for i in gl.static_range(STAGES):
            mbarrier.invalidate(bars.index(i))

        offs_n = off_n + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_layout))
        offs_r = off_m + gl.arange(0, MP, layout=gl.SliceLayout(0, mma_layout))
        omask = (offs_n[:, None] < N) & (offs_r[None, :] < M)
        optrs = out_ptr + offs_r[None, :] * N + offs_n[:, None]
        if SPLIT == 1:
            if OUT_F32:
                gl.store(optrs, acc, mask=omask)
            else:
                gl.store(optrs, acc.to(gl.bfloat16), mask=omask)
        else:
            tile_id = pid_m * gl.num_programs(0) + pid_n
            lin = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_layout))[:, None] * MP + \
                gl.arange(0, MP, layout=gl.SliceLayout(0, mma_layout))[None, :]
            base = ws_ptr + tile_id * (BN * MP)
            gl.atomic_add(base + lin, acc, sem="relaxed", scope="gpu")
            _gl_barrier()
            prev = gl.atomic_add(cnt_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
            if prev == SPLIT - 1:
                tot = gl.load(base + lin, cache_modifier=".cg")
                gl.store(base + lin, gl.zeros([BN, MP], gl.float32, mma_layout), cache_modifier=".cg")
                if OUT_F32:
                    gl.store(optrs, tot, mask=omask)
                else:
                    gl.store(optrs, tot.to(gl.bfloat16), mask=omask)
                gl.atomic_xchg(cnt_ptr + tile_id, 0, sem="relaxed", scope="gpu")


if _GLUON:
    # Warp-specialized normal-orientation GEMM for m >= 64 (from b5_ws):
    #   acc[MP tokens, BN W-rows]; 1 TMA producer warp + consumer warpgroup(s); ready/empty mbarrier ring.
    @gluon.jit
    def _producer(x_desc, w_desc, w2_desc, x_s, w_s, w2_s, ready, empty, off_m, off_n, kb0, n_iter,
                  STAGES: gl.constexpr, HILO: gl.constexpr):
        BK: gl.constexpr = x_desc.block_type.shape[1]
        if HILO:
            nbytes: gl.constexpr = x_desc.block_type.nbytes + 2 * w_desc.block_type.nbytes
        else:
            nbytes: gl.constexpr = x_desc.block_type.nbytes + w_desc.block_type.nbytes
        for i in range(n_iter):
            s = i % STAGES
            # first pass over the ring: parity-1 wait on a fresh barrier returns immediately
            mbarrier.wait(empty.index(s), ((i // STAGES) & 1) ^ 1)
            mbarrier.expect(ready.index(s), nbytes)
            kk = (kb0 + i) * BK
            tma.async_load(x_desc, [off_m, kk], ready.index(s), x_s.index(s))
            tma.async_load(w_desc, [off_n, kk], ready.index(s), w_s.index(s))
            if HILO:
                tma.async_load(w2_desc, [off_n, kk], ready.index(s), w2_s.index(s))


    @gluon.jit
    def _consumer(x_desc, w_desc, w2_desc, x_s, w_s, w2_s, ready, empty, off_m, off_n, kb0, n_iter,
                  STAGES: gl.constexpr, HILO: gl.constexpr, NW: gl.constexpr):
        MP: gl.constexpr = x_desc.block_type.shape[0]
        BN: gl.constexpr = w_desc.block_type.shape[0]
        layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1],
                                                         instr_shape=[16, BN, 16])
        acc = gl.zeros([MP, BN], gl.float32, layout)
        for i in range(n_iter):
            s = i % STAGES
            mbarrier.wait(ready.index(s), (i // STAGES) & 1)
            acc = warpgroup_mma(x_s.index(s), w_s.index(s).permute((1, 0)), acc, is_async=True)
            if HILO:
                acc = warpgroup_mma(x_s.index(s), w2_s.index(s).permute((1, 0)), acc, is_async=True)
            acc = warpgroup_mma_wait(num_outstanding=1, deps=[acc])      # wgmma i-1 retired
            mbarrier.arrive(empty.index((i + STAGES - 1) % STAGES), pred=i > 0)
        acc = warpgroup_mma_wait(num_outstanding=0, deps=[acc])
        return acc


    @gluon.jit
    def _ws_gemm(x_desc, w_desc, w2_desc, ws_ptr, cnt_ptr, out_ptr, M, N, K,
                 SPLIT: gl.constexpr, KB_PER: gl.constexpr, STAGES: gl.constexpr,
                 HILO: gl.constexpr, OUT_F32: gl.constexpr, LOAD_REGS: gl.constexpr,
                 num_warps: gl.constexpr, PDL: gl.constexpr = False):
        _gl_pdl_wait(PDL)
        MP: gl.constexpr = x_desc.block_type.shape[0]
        BK: gl.constexpr = x_desc.block_type.shape[1]
        BN: gl.constexpr = w_desc.block_type.shape[0]
        pid_m = gl.program_id(0)
        pid_n = gl.program_id(1)
        pid_k = gl.program_id(2)
        off_m = pid_m * MP
        off_n = pid_n * BN
        kb0 = pid_k * KB_PER
        n_iter = gl.minimum(KB_PER, gl.cdiv(K, BK) - kb0)

        x_s = gl.allocate_shared_memory(x_desc.dtype, [STAGES, MP, BK], x_desc.layout)
        w_s = gl.allocate_shared_memory(w_desc.dtype, [STAGES, BN, BK], w_desc.layout)
        w2_s = gl.allocate_shared_memory(w_desc.dtype, [STAGES if HILO else 1, BN, BK], w_desc.layout)
        ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
        empty = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
        for i in gl.static_range(STAGES):
            mbarrier.init(ready.index(i), count=1)
            mbarrier.init(empty.index(i), count=1)

        acc = gl.warp_specialize(
            [(_consumer, (x_desc, w_desc, w2_desc, x_s, w_s, w2_s, ready, empty, off_m, off_n, kb0, n_iter,
                          STAGES, HILO, num_warps)),
             (_producer, (x_desc, w_desc, w2_desc, x_s, w_s, w2_s, ready, empty, off_m, off_n, kb0, n_iter,
                          STAGES, HILO))],
            [1], [LOAD_REGS])
        _gl_pdl_trigger(PDL)

        blk: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [num_warps, 1], [1, 0])
        res = gl.convert_layout(acc, blk)
        rows = off_m + gl.arange(0, MP, layout=gl.SliceLayout(1, blk))
        cols = off_n + gl.arange(0, BN, layout=gl.SliceLayout(0, blk))
        omask = (rows[:, None] < M) & (cols[None, :] < N)
        optr = out_ptr + rows[:, None] * N + cols[None, :]
        if SPLIT == 1:
            if OUT_F32:
                gl.store(optr, res, mask=omask)
            else:
                gl.store(optr, res.to(gl.bfloat16), mask=omask)
        else:
            wptr = ws_ptr + rows[:, None] * N + cols[None, :]   # ws [M, N] fp32, zero between calls
            gl.atomic_add(wptr, res, mask=omask, sem="relaxed", scope="gpu")
            _gl_barrier()
            tile = pid_n * gl.num_programs(0) + pid_m
            prev = gl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
            if prev == SPLIT - 1:
                tot = gl.load(wptr, mask=omask, cache_modifier=".cg")
                if OUT_F32:
                    gl.store(optr, tot, mask=omask)
                else:
                    gl.store(optr, tot.to(gl.bfloat16), mask=omask)
                gl.store(wptr, gl.zeros([MP, BN], gl.float32, blk), mask=omask, cache_modifier=".cg")
                gl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")


# ----------------------------------------------------------------------------------------------
# Triton twin (fallback when Gluon is unavailable or fails its check)
# ----------------------------------------------------------------------------------------------
@triton.jit
def _tl_skinny(w_desc, w2_desc, x_desc, ws_ptr, cnt_ptr, out_ptr, M, N, K,
               BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr,
               SPLIT: tl.constexpr, KB_PER: tl.constexpr, HILO: tl.constexpr,
               OUT_F32: tl.constexpr, STAGES: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    off_n = pid_n * BN
    off_m = pid_m * MP
    kb0 = pid_k * KB_PER
    kb1 = tl.minimum(kb0 + KB_PER, tl.cdiv(K, BK))
    acc = tl.zeros((BN, MP), dtype=tl.float32)
    for kb in tl.range(kb0, kb1, num_stages=STAGES):
        kk = kb * BK
        xt = x_desc.load([off_m, kk])
        acc = tl.dot(w_desc.load([off_n, kk]), xt.T, acc)
        if HILO:
            acc = tl.dot(w2_desc.load([off_n, kk]), xt.T, acc)
    offs_n = off_n + tl.arange(0, BN)
    offs_r = off_m + tl.arange(0, MP)
    omask = (offs_n[:, None] < N) & (offs_r[None, :] < M)
    optrs = out_ptr + offs_r[None, :] * N + offs_n[:, None]
    if SPLIT == 1:
        if OUT_F32:
            tl.store(optrs, acc, mask=omask)
        else:
            tl.store(optrs, acc.to(tl.bfloat16), mask=omask)
    else:
        tile_id = pid_m * tl.num_programs(0) + pid_n
        lin = tl.arange(0, BN)[:, None] * MP + tl.arange(0, MP)[None, :]
        base = ws_ptr + tile_id * (BN * MP)
        tl.atomic_add(base + lin, acc, sem="relaxed", scope="gpu")
        tl.debug_barrier()
        prev = tl.atomic_add(cnt_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
        if prev == SPLIT - 1:
            tot = tl.load(base + lin, cache_modifier=".cg")
            tl.store(base + lin, tl.zeros((BN, MP), dtype=tl.float32), cache_modifier=".cg")
            if OUT_F32:
                tl.store(optrs, tot, mask=omask)
            else:
                tl.store(optrs, tot.to(tl.bfloat16), mask=omask)
            tl.atomic_xchg(cnt_ptr + tile_id, 0, sem="relaxed", scope="gpu")


# ----------------------------------------------------------------------------------------------
# C12 kernel (CuTe DSL)
# ----------------------------------------------------------------------------------------------
try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.hopper_helpers as sm90_utils
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.nvgpu.warpgroup import OperandSource
    import cuda.bindings.driver as cuda
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import from_dlpack
    _CUTE = True
except Exception as _e:  # pragma: no cover
    _CUTE = False
    _CUTE_ERR = repr(_e)

if _CUTE:


    @dsl_user_op
    def st_async_f32(addr, val, mbar, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Float32(val).ir_value(loc=loc, ip=ip),
             cutlass.Int32(mbar).ir_value(loc=loc, ip=ip)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [$0], $1, [$2];", "r,f,r",
            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


    @dsl_user_op
    def decode8(lo_a, lo_b, nb, brep, *, loc=None, ip=None):
        """8 weights (one k16 fragment of one thread) -> 4 b32 words of packed bf16 pairs.
        M9C layout (c12 encoder): nib byte j = s(e_j)<<7 | c3(e_{j+4})<<4 | s(e_{4+(j-1)%4})<<3 | c3(e_j), brep = Bv
        replicated with Bv a multiple of 8 -> hi byte = (byte & 0x87) | Bv: 1 LOP3 (+ SHF.W rotate for e4..e7)."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
            [cutlass.Int32(lo_a).ir_value(loc=loc, ip=ip), cutlass.Int32(lo_b).ir_value(loc=loc, ip=ip),
             cutlass.Int32(nb).ir_value(loc=loc, ip=ip), cutlass.Int32(brep).ir_value(loc=loc, ip=ip)],
            """{
            .reg .b32 r, t0, t1;
            lop3.b32 t0, $6, 0x87878787, $7, 0xEA;
            shf.r.wrap.b32 r, $6, $6, 4;
            lop3.b32 t1, r, 0x87878787, $7, 0xEA;
            prmt.b32 $0, $4, t0, 0x5140;
            prmt.b32 $1, $4, t0, 0x7362;
            prmt.b32 $2, $5, t1, 0x5140;
            prmt.b32 $3, $5, t1, 0x7362;
            }""",
            "=r,=r,=r,=r,r,r,r,r", has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT)
        return tuple(cutlass.Int32(llvm.extractvalue(T.i32(), res, [i])) for i in range(4))


    class C12SplitKGemm:
        """out[n_tok, m_w] (+)= decode(W)[m_w, K] @ x[n_tok, K]^T, swap-AB, TM = 64 weight rows per CTA."""

        EK = 16  # escape slots per (row-tile, k-tile) chunk; 2 int32 each

        def __init__(self, tile_n: int, tile_k: int, ck: int, stages: int, out_f32: bool = False, pdl: bool = False,
                     acc_scale: float = 1.0):
            self.acc_scale = acc_scale   # M9C: decoded weights are W * 2^(2(Bv-B)) -> scale the MMA result back (exact)
            self.pdl = pdl     # programmatic dependent launch: weights prefetched before griddepcontrol.wait, x after
            self.tile_m = 64
            self.tile_n = tile_n
            self.tile_k = tile_k
            self.ck = ck
            self.stages = stages
            self.out_f32 = out_f32
            self.mma_threads = 128
            self.threads = 160          # warps 0-3: decode + wgmma (warp 0 also issues TMA); warp 4: escape corrections
            self.per = self.tile_m * tile_n // ck
            self.lo_rows = tile_k // 4      # lo chunk = 64*TK bytes = TK/4 rows of 64 int32
            self.nib_rows = tile_k // 8     # nib chunk = 32*TK bytes = TK/8 rows of 64 int32

        @cute.jit
        def __call__(self, lo: cute.Tensor, nib: cute.Tensor, b: cute.Tensor, out: cute.Tensor,
                     esc: cute.Tensor,
                     m_rows: cutlass.Int32, k_tiles: cutlass.Int32, brep: cutlass.Int32, stream: cuda.CUstream):
            self.b_dtype = b.element_type
            self.b_layout = utils.LayoutEnum.from_tensor(b)
            tile_mnk = (self.tile_m, self.tile_n, self.tile_k)
            self.tiled_mma = sm90_utils.make_trivial_tiled_mma(
                cutlass.BFloat16, self.b_dtype, OperandMajorMode.K, self.b_layout.sm90_mma_major_mode(),
                cutlass.Float32, (1, 1, 1), tiler_mn=(64, self.tile_n), a_source=OperandSource.RMEM)
            self.b_smem_staged = sm90_utils.make_smem_layout_b(self.b_layout, tile_mnk, self.b_dtype, self.stages)
            b_smem = cute.slice_(self.b_smem_staged, (None, None, 0))
            lo_smem = cute.make_layout((self.lo_rows, 64), stride=(64, 1))
            nib_smem = cute.make_layout((self.nib_rows, 64), stride=(64, 1))
            g2s = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
            tma_lo, tma_tlo = cute.nvgpu.cpasync.make_tiled_tma_atom(g2s, lo, lo_smem, (self.lo_rows, 64))
            tma_nib, tma_tnib = cute.nvgpu.cpasync.make_tiled_tma_atom(g2s, nib, nib_smem, (self.nib_rows, 64))
            tma_b, tma_tb = cute.nvgpu.cpasync.make_tiled_tma_atom(g2s, b, b_smem, (self.tile_n, self.tile_k))
            esc_smem = cute.make_layout((1, 2 * self.EK), stride=(2 * self.EK, 1))
            tma_esc, tma_tesc = cute.nvgpu.cpasync.make_tiled_tma_atom(g2s, esc, esc_smem, (1, 2 * self.EK))

            @cute.struct
            class SharedStorage:
                mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
                red_mbar: cute.struct.MemRange[cutlass.Int64, 1]
                recv: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.tile_m * self.tile_n], 16]
                corr: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.tile_m * self.tile_n], 16]
                sEsc: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2 * self.EK * self.stages], 128]
                sLo: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.lo_rows * 64 * self.stages], 128]
                sNib: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.nib_rows * 64 * self.stages], 128]
                sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_staged)], 1024]

            self.shared_storage = SharedStorage
            N = cute.size(b, mode=[0])
            grid = ((m_rows + 63) // 64, (N + self.tile_n - 1) // self.tile_n, self.ck)
            self.kernel(tma_lo, tma_tlo, tma_nib, tma_tnib, tma_b, tma_tb, tma_esc, tma_tesc, out, self.tiled_mma,
                        self.b_smem_staged, m_rows, k_tiles, brep).launch(
                grid=grid, block=[self.threads, 1, 1], cluster=(1, 1, self.ck), stream=stream, use_pdl=self.pdl)

        @cute.kernel
        def kernel(self, tma_lo: cute.CopyAtom, mLo: cute.Tensor, tma_nib: cute.CopyAtom, mNib: cute.Tensor,
                   tma_b: cute.CopyAtom, mB: cute.Tensor, tma_esc: cute.CopyAtom, mEsc: cute.Tensor,
                   mOut: cute.Tensor, tiled_mma: cute.TiledMma,
                   b_smem_staged: cute.ComposedLayout, m_rows: cutlass.Int32, k_tiles: cutlass.Int32,
                   brep: cutlass.Int32):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx, _, _ = cute.arch.thread_idx()
            pid_m, pid_n, _ = cute.arch.block_idx()
            rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_lo)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_nib)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_esc)

            b_smem = cute.slice_(b_smem_staged, (None, None, 0))
            tx_bytes = self.lo_rows * 256 + self.nib_rows * 256 + cute.size_in_bytes(self.b_dtype, b_smem) + 8 * self.EK

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            red_mbar = storage.red_mbar.data_ptr()
            recv = storage.recv.get_tensor(cute.make_layout(self.tile_m * self.tile_n))
            corr = storage.corr.get_tensor(cute.make_layout(self.tile_m * self.tile_n))
            for e in cutlass.range(tidx, self.tile_m * self.tile_n, self.threads, unroll=1):
                corr[e] = cutlass.Float32(0.0)
            if tidx == 0:
                cute.arch.mbarrier_init(red_mbar, 1)
                cute.arch.mbarrier_init_fence()
                if cutlass.const_expr(self.ck > 1):
                    cute.arch.mbarrier_arrive_and_expect_tx(red_mbar, (self.ck - 1) * self.per * 4)
            mainloop = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar.data_ptr(), num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads // 32),
                tx_count=tx_bytes, cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)), defer_sync=True)
            cute.arch.cluster_arrive()
            cute.arch.sync_threads()

            sLo = storage.sLo.get_tensor(cute.make_layout((self.lo_rows, 64, self.stages),
                                                          stride=(64, 1, self.lo_rows * 64)))
            sNib = storage.sNib.get_tensor(cute.make_layout((self.nib_rows, 64, self.stages),
                                                            stride=(64, 1, self.nib_rows * 64)))
            sB = storage.sB.get_tensor(b_smem_staged.outer, swizzle=b_smem_staged.inner)
            sLo_flat = storage.sLo.get_tensor(cute.make_layout(self.lo_rows * 64 * self.stages))
            sNib_flat = storage.sNib.get_tensor(cute.make_layout(self.nib_rows * 64 * self.stages))
            sEsc = storage.sEsc.get_tensor(cute.make_layout((1, 2 * self.EK, self.stages),
                                                            stride=(2 * self.EK, 1, 2 * self.EK)))
            sEsc_flat = storage.sEsc.get_tensor(cute.make_layout(2 * self.EK * self.stages))
            # flat view of the swizzled x tile: element (t, k, stage) of make_smem_layout_b (K-major, SW128) sits at
            #   lin = (t%8)*64 + (t//8)*512 + (k%64) + (k//64)*TN*64 + stage*TN*TK ;  off = lin ^ ((lin >> 3) & 0x38)   (128B swizzle: 16-B chunk ^= row in atom; C12X fix)
            sB_flat = storage.sB.get_tensor(cute.make_layout(cute.cosize(b_smem_staged.outer)))

            gLo = cute.local_tile(mLo, (self.lo_rows, 64), (None, 0))       # (rows, 64, chunks)
            gNib = cute.local_tile(mNib, (self.nib_rows, 64), (None, 0))
            gEsc = cute.local_tile(mEsc, (1, 2 * self.EK), (None, 0))
            gB = cute.local_tile(mB, (self.tile_n, self.tile_k), (pid_n, None))
            kt0 = (rank * k_tiles) // self.ck
            kcnt = ((rank + 1) * k_tiles) // self.ck - kt0
            chunk0 = pid_m * k_tiles + kt0

            one = cute.make_layout(1)
            tLs, tLg = cute.nvgpu.cpasync.tma_partition(tma_lo, 0, one, cute.group_modes(sLo, 0, 2),
                                                        cute.group_modes(gLo, 0, 2))
            tNs, tNg = cute.nvgpu.cpasync.tma_partition(tma_nib, 0, one, cute.group_modes(sNib, 0, 2),
                                                        cute.group_modes(gNib, 0, 2))
            tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(tma_b, 0, one, cute.group_modes(sB, 0, 2),
                                                          cute.group_modes(gB, 0, 2))
            tEs, tEg = cute.nvgpu.cpasync.tma_partition(tma_esc, 0, one, cute.group_modes(sEsc, 0, 2),
                                                        cute.group_modes(gEsc, 0, 2))

            thr_mma = tiled_mma.get_slice(tidx)
            tCsB = thr_mma.partition_B(sB)
            tCrB = tiled_mma.make_fragment_B(tCsB)
            tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(
                cute.make_rmem_tensor((self.tile_m, self.tile_k), cutlass.BFloat16)))
            tCrA32 = cute.recast_tensor(tCrA, cutlass.Int32)                 # (4, 1, TK/16) words
            tCcC = thr_mma.partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n)))
            acc = cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
            acc.fill(0.0)

            prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            rel_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)

            if warp_idx < 4:
                if warp_idx == 0:
                    npre = cutlass.min(self.stages, kcnt)
                    for _ in cutlass.range(npre, unroll=1):
                        mainloop.producer_acquire(prod_state)
                        bar = mainloop.producer_get_barrier(prod_state)
                        c = chunk0 + prod_state.count
                        cute.copy(tma_lo, tLg[(None, c)], tLs[(None, prod_state.index)], tma_bar_ptr=bar)
                        cute.copy(tma_nib, tNg[(None, c)], tNs[(None, prod_state.index)], tma_bar_ptr=bar)
                        if cutlass.const_expr(not self.pdl):
                            cute.copy(tma_b, tBgB[(None, kt0 + prod_state.count)], tBsB[(None, prod_state.index)], tma_bar_ptr=bar)
                        cute.copy(tma_esc, tEg[(None, c)], tEs[(None, prod_state.index)], tma_bar_ptr=bar)
                        mainloop.producer_commit(prod_state)
                        prod_state.advance()
                    if cutlass.const_expr(self.pdl):
                        # x is the previous kernel's output: load it only after that grid completed. The stage barriers
                        # already expect x's bytes (tx count set at acquire), so the stages complete when x lands.
                        cute.arch.griddepcontrol_wait()
                        b_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                        for _ in cutlass.range(npre, unroll=1):
                            bar = mainloop.producer_get_barrier(b_state)
                            cute.copy(tma_b, tBgB[(None, kt0 + b_state.count)], tBsB[(None, b_state.index)], tma_bar_ptr=bar)
                            b_state.advance()

                num_kb = self.tile_k // 16
                lo_stage = self.lo_rows * 64
                nib_stage = self.nib_rows * 64
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                for i in cutlass.range(kcnt, unroll=1):
                    mainloop.consumer_wait(cons_state)
                    lo_base = cons_state.index * lo_stage
                    nib_base = cons_state.index * nib_stage
                    for kb in cutlass.range_constexpr(num_kb):
                        lw = lo_base + ((kb // 2) * 128 + tidx) * 4 + (kb % 2) * 2
                        nw = nib_base + ((kb // 4) * 128 + tidx) * 4 + (kb % 4)
                        w0, w1, w2, w3 = decode8(sLo_flat[lw], sLo_flat[lw + 1], sNib_flat[nw], brep)
                        tCrA32[0, 0, kb] = w0
                        tCrA32[1, 0, kb] = w1
                        tCrA32[2, 0, kb] = w2
                        tCrA32[3, 0, kb] = w3
                    cute.nvgpu.warpgroup.fence()
                    for kb in cutlass.range_constexpr(num_kb):
                        cute.gemm(tiled_mma, acc, tCrA[(None, None, kb)], tCrB[(None, None, kb, cons_state.index)], acc)
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(0)
                    mainloop.consumer_release(rel_state)
                    rel_state.advance()
                    cons_state.advance()
                    if warp_idx == 0 and prod_state.count < kcnt:
                        mainloop.producer_acquire(prod_state)
                        bar = mainloop.producer_get_barrier(prod_state)
                        c = chunk0 + prod_state.count
                        cute.copy(tma_lo, tLg[(None, c)], tLs[(None, prod_state.index)], tma_bar_ptr=bar)
                        cute.copy(tma_nib, tNg[(None, c)], tNs[(None, prod_state.index)], tma_bar_ptr=bar)
                        cute.copy(tma_b, tBgB[(None, kt0 + prod_state.count)], tBsB[(None, prod_state.index)], tma_bar_ptr=bar)
                        cute.copy(tma_esc, tEg[(None, c)], tEs[(None, prod_state.index)], tma_bar_ptr=bar)
                        mainloop.producer_commit(prod_state)
                        prod_state.advance()

            else:
                # correction warp: lane t owns output column t of the correction tile (single writer, no atomics)
                #   slot word 0 = count, slot s >= 1 at words (2s, 2s+1) = (r | k_local << 6, fp32 delta)
                lane = tidx - self.mma_threads
                sEsc_f32 = cute.recast_tensor(sEsc_flat, cutlass.Float32)
                for i in cutlass.range(kcnt, unroll=1):
                    mainloop.consumer_wait(cons_state)
                    ebase = cons_state.index * (2 * self.EK)
                    for s_ in cutlass.range(sEsc_flat[ebase], unroll=1):
                        ei = sEsc_flat[ebase + 2 * s_ + 2]
                        ev = sEsc_f32[ebase + 2 * s_ + 3]
                        ekl = ei >> 6
                        for tt in cutlass.range_constexpr((self.tile_n + 31) // 32):   # lane owns columns lane + 32*tt
                            t = lane + 32 * tt
                            if t < self.tile_n:
                                lin = (t % 8) * 64 + (t // 8) * 512 + (ekl % 64) + (ekl // 64) * (self.tile_n * 64) \
                                    + cons_state.index * (self.tile_n * self.tile_k)
                                cidx = (ei & 63) + t * self.tile_m
                                corr[cidx] = corr[cidx] + ev * sB_flat[lin ^ ((lin >> 3) & 0x38)].to(cutlass.Float32)
                    mainloop.consumer_release(rel_state)
                    rel_state.advance()
                    cons_state.advance()

            cute.arch.sync_threads()                          # correction tile complete
            if cutlass.const_expr(self.pdl):
                # trigger after the mainloop (CUTLASS sm90 placement). At entry, dependents' CTAs were placed early onto
                # whatever SMs had room and never moved (E30: packing / uneven placement of the next grid)
                cute.arch.griddepcontrol_launch_dependents()
            if warp_idx < 4:
                for i in cutlass.range_constexpr(cute.size(acc)):
                    mi, ni = tCcC[i]
                    if cutlass.const_expr(self.acc_scale != 1.0):
                        acc[i] = acc[i] * cutlass.Float32(self.acc_scale) + corr[mi + ni * self.tile_m]
                    else:
                        acc[i] = acc[i] + corr[mi + ni * self.tile_m]

            # ---------------- epilogue: push reduce-scatter through DSMEM ----------------------
            cute.arch.cluster_wait()
            recv_base = recv.iterator
            if warp_idx < 4:
                for i in cutlass.range(cute.size(acc), unroll_full=True):
                    mi, ni = tCcC[i]
                    off = mi + ni * self.tile_m
                    p = off // self.per
                    dst = rank * self.per + off % self.per
                    if p == rank:
                        recv[dst] = acc[i]
                    else:
                        st_async_f32(cute.arch.map_dsmem_ptr(recv_base + dst, p).toint(), acc[i],
                                     cute.arch.map_dsmem_ptr(red_mbar, p).toint())
            if cutlass.const_expr(self.ck > 1):
                cute.arch.mbarrier_wait(red_mbar, 0)
            cute.arch.sync_threads()
            N = cute.size(mB, mode=[0])
            for e in cutlass.range(tidx, self.per, self.threads, unroll=1):
                s = cutlass.Float32(0.0)
                for q in cutlass.range_constexpr(self.ck):
                    s = s + recv[q * self.per + e]
                off = rank * self.per + e
                gm = pid_m * self.tile_m + off % self.tile_m
                gn = pid_n * self.tile_n + off // self.tile_m
                if gm < m_rows and gn < N:
                    if cutlass.const_expr(self.out_f32):
                        mOut[gn, gm] = s
                    else:
                        mOut[gn, gm] = s.to(cutlass.BFloat16)


# ----------------------------------------------------------------------------------------------
# B6 kernel (CuTe DSL): verify-regime GEMM, normal orientation, cluster split-K (b6/b6_kernel3.py)
# ----------------------------------------------------------------------------------------------
if _CUTE:
    @dsl_user_op
    def st_async_v4(addr, v0, v1, v2, v3, mbar, *, loc=None, ip=None):
        """16 B st.async into a peer CTA's smem; completes 16 tx bytes on the peer's mbarrier."""
        llvm.inline_asm(
            None,
            [cutlass.Int32(addr).ir_value(loc=loc, ip=ip),
             cutlass.Float32(v0).ir_value(loc=loc, ip=ip), cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
             cutlass.Float32(v2).ir_value(loc=loc, ip=ip), cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
             cutlass.Int32(mbar).ir_value(loc=loc, ip=ip)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$1, $2, $3, $4}, [$5];",
            "r,f,f,f,f,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


    @dsl_user_op
    def ld_shared_v4(addr, *, loc=None, ip=None):
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
            [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
        return tuple(cutlass.Float32(llvm.extractvalue(T.f32(), res, [i])) for i in range(4))


    @dsl_user_op
    def st_async_bf16x4(addr, v0, v1, v2, v3, mbar, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [cutlass.Int32(addr).ir_value(loc=loc, ip=ip),
             cutlass.Float32(v0).ir_value(loc=loc, ip=ip), cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
             cutlass.Float32(v2).ir_value(loc=loc, ip=ip), cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
             cutlass.Int32(mbar).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 p, q; cvt.rn.bf16x2.f32 p, $2, $1; cvt.rn.bf16x2.f32 q, $4, $3; "
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [$0], {p, q}, [$5]; }",
            "r,f,f,f,f,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


    @dsl_user_op
    def ld_shared_bf16x4(addr, *, loc=None, ip=None):
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
            [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 p, q; ld.shared.v2.b32 {p, q}, [$4]; shl.b32 $0, p, 16; and.b32 $1, p, 0xFFFF0000; "
            "shl.b32 $2, q, 16; and.b32 $3, q, 0xFFFF0000; }",
            "=f,=f,=f,=f,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
        return tuple(cutlass.Float32(llvm.extractvalue(T.f32(), res, [i])) for i in range(4))


    def _asm(ret_types, args, code, cons):
        res = llvm.inline_asm(llvm.StructType.get_literal(ret_types) if len(ret_types) > 1 else
                              (ret_types[0] if ret_types else None), args, code, cons, has_side_effects=True,
                              is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
        return res


    @dsl_user_op
    def mbar_spin(addr, phase, *, loc=None, ip=None):
        """mbarrier wait as a plain try_wait spin loop (CUTLASS ClusterBarrier::wait)."""
        _asm([], [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(phase).ir_value(loc=loc, ip=ip)],
             "{ .reg .pred p; LAB_WAIT_${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; "
             "@!p bra.uni LAB_WAIT_${:uid}; }", "r,r")


    @dsl_user_op
    def st_global_v4f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        _asm([], [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)] +
             [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
             "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f")


    @dsl_user_op
    def fence_gpu(*, loc=None, ip=None):
        _asm([], [], "fence.acq_rel.gpu;", "")


    @dsl_user_op
    def tile_meet(arr_addr, ck, *, loc=None, ip=None):
        """Arrive on the tile's counter, spin until all CK split-K CTAs arrived, then count departures; the last CTA out
        resets both counters (arr at arr_addr, dep at arr_addr + 4)."""
        _asm([], [cutlass.Int64(arr_addr).ir_value(loc=loc, ip=ip), cutlass.Int32(ck).ir_value(loc=loc, ip=ip)],
             "{ .reg .s32 v, o, c1; .reg .pred p; .reg .b64 d;\n"
             " add.s64 d, $0, 4;\n"
             " sub.s32 c1, $1, 1;\n"
             " red.release.gpu.global.add.s32 [$0], 1;\n"
             " LAB_SPIN_${:uid}: ld.acquire.gpu.global.s32 v, [$0]; setp.lt.s32 p, v, $1; @p bra LAB_SPIN_${:uid};\n"
             " atom.relaxed.gpu.global.add.s32 o, [d], 1;\n"
             " setp.eq.s32 p, o, c1;\n"
             " @p st.relaxed.gpu.global.s32 [$0], 0;\n"
             " @p st.relaxed.gpu.global.s32 [d], 0;\n}", "l,r")


    @dsl_user_op
    def red_release_add(addr, v, *, loc=None, ip=None):
        _asm([], [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(v).ir_value(loc=loc, ip=ip)],
             "red.release.gpu.global.add.s32 [$0], $1;", "l,r")


    @dsl_user_op
    def spin_reset(addr, target, *, loc=None, ip=None):
        """Spin until the counter reaches target (acquire), then reset it to 0 (only this CTA reads it)."""
        _asm([], [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(target).ir_value(loc=loc, ip=ip)],
             "{ .reg .s32 v; .reg .pred p;\n"
             " LAB_SPIN_${:uid}: ld.acquire.gpu.global.s32 v, [$0]; setp.lt.s32 p, v, $1; @p bra LAB_SPIN_${:uid};\n"
             " st.relaxed.gpu.global.s32 [$0], 0;\n}", "l,r")


    @dsl_user_op
    def st_global_bf16x4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        _asm([], [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)] +
             [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
             "{ .reg .b32 p, q; cvt.rn.bf16x2.f32 p, $2, $1; cvt.rn.bf16x2.f32 q, $4, $3; "
             "st.global.v2.b32 [$0], {p, q}; }", "l,f,f,f,f")


    @dsl_user_op
    def ld_global_cg_v4f32(addr, *, loc=None, ip=None):
        res = _asm([T.f32()] * 4, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                   "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l")
        return tuple(cutlass.Float32(llvm.extractvalue(T.f32(), res, [i])) for i in range(4))


    @dsl_user_op
    def ld_global_cg_bf16x4(addr, *, loc=None, ip=None):
        res = _asm([T.f32()] * 4, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                   "{ .reg .b32 p, q; ld.global.cg.v2.b32 {p, q}, [$4]; shl.b32 $0, p, 16; and.b32 $1, p, 0xFFFF0000; "
                   "shl.b32 $2, q, 16; and.b32 $3, q, 0xFFFF0000; }", "=f,=f,=f,=f,l")
        return tuple(cutlass.Float32(llvm.extractvalue(T.f32(), res, [i])) for i in range(4))


    @dsl_user_op
    def st_shared_bf16x2(addr, lo, hi, *, loc=None, ip=None):
        _asm([], [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
                  cutlass.Float32(hi).ir_value(loc=loc, ip=ip)],
             "{ .reg .b32 p; cvt.rn.bf16x2.f32 p, $2, $1; st.shared.b32 [$0], p; }", "r,f,f")


    @dsl_user_op
    def st_shared_f32x2(addr, lo, hi, *, loc=None, ip=None):
        _asm([], [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
                  cutlass.Float32(hi).ir_value(loc=loc, ip=ip)],
             "st.shared.v2.f32 [$0], {$1, $2};", "r,f,f")


    @dsl_user_op
    def copy_s2g_16(saddr, gaddr, *, loc=None, ip=None):
        """16 B: shared -> registers -> global."""
        _asm([], [cutlass.Int32(saddr).ir_value(loc=loc, ip=ip), cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip)],
             "{ .reg .b32 a, b, c, d; ld.shared.v4.b32 {a, b, c, d}, [$0]; st.global.v4.b32 [$1], {a, b, c, d}; }",
             "r,l")


    @dsl_user_op
    def red_s2g_16(saddr, gaddr, *, loc=None, ip=None):
        """16 B: shared -> registers -> fp32 red.add into global (B12-R red=4)."""
        _asm([], [cutlass.Int32(saddr).ir_value(loc=loc, ip=ip), cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip)],
             "{ .reg .f32 a, b, c, d; ld.shared.v4.f32 {a, b, c, d}, [$0]; red.global.add.v4.f32 [$1], {a, b, c, d}; }",
             "r,l")


    @dsl_user_op
    def zero_g16(gaddr, *, loc=None, ip=None):
        _asm([], [cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip)],
             "{ .reg .b32 z; mov.b32 z, 0; st.global.v4.b32 [$0], {z, z, z, z}; }", "l")


    @dsl_user_op
    def gen_wait(arr_addr, zgen_addr, ckm1, *, loc=None, ip=None):
        """non-owner: arrive on arr (relaxed atom), generation = arrivals / (CK-1) + 1, spin until zgen >= generation."""
        _asm([], [cutlass.Int64(arr_addr).ir_value(loc=loc, ip=ip), cutlass.Int64(zgen_addr).ir_value(loc=loc, ip=ip),
                  cutlass.Int32(ckm1).ir_value(loc=loc, ip=ip)],
             "{ .reg .u32 c, g, z; .reg .s32 d; .reg .pred p;\n"
             " atom.relaxed.gpu.global.add.u32 c, [$0], 1;\n"
             " div.u32 g, c, $2;\n"
             " add.u32 g, g, 1;\n"
             " LAB_GW_${:uid}: ld.acquire.gpu.global.u32 z, [$1]; sub.s32 d, z, g; setp.lt.s32 p, d, 0;"
             " @p bra LAB_GW_${:uid};\n}", "l,l,r")


    class B6Gemm4:
        def __init__(self, tile_m: int, tile_n: int, ck: int, cm: int, stages: int, hilo: bool = False,
                     out_f32: bool = False, pb16: bool = True, tile_k: int = 64, prod_regs: int = 40,
                     mma_regs: int = 232, dbg: int = 0, red: int = 1, wt: bool = False, cn: int = 1, ox: int = 0,
                     rov: int = 0):
            self.ox = ox        # red=3: extra k-tiles for the single owner CTA (k rank 0); the others finish early
            self.cn = cn        # CTAs along N sharing the x tile (TMA multicast of x)
            self.wt = wt        # W pre-tiled in prepare(): [(N/TN) * (K/TK) * TN, TK], each TMA box contiguous
            self.red = red      # 2 = L2 workspace + global counter (cluster-free CK); 1 = + cluster barrier; 0 = DSMEM
            assert tile_m in (64, 128) and tile_n % 16 == 0 and tile_n <= 256   # N % 16 != 0 aborts in CuTe
            self.tile_m, self.tile_n, self.tile_k = tile_m, tile_n, tile_k
            self.ck, self.cm, self.stages = ck, cm, stages
            self.hilo, self.out_f32 = hilo, out_f32
            self.pb16 = pb16 and not out_f32   # bf16 partials for bf16 outputs; the fp32 router keeps fp32 partials
            self.prod_regs, self.mma_regs = prod_regs, mma_regs
            self.dbg = dbg      # ablation only: 1 = no x loads, 2 = no W loads, 4 = no reduction, 8 = no stores, 32 = no MMA
            self.n_wg = tile_m // 64
            self.nw = 4 * self.n_wg                                # consumer warps (16 tile rows each)
            self.mma_threads = 128 * self.n_wg
            self.threads = 128 + self.mma_threads
            self.R = tile_m * tile_n // self.mma_threads          # fp32 accumulators per consumer thread
            assert self.R % 4 == 0
            self.eo = 4 if out_f32 else 2
            self.pitch = tile_n * self.eo + 16
            nb = 2 if hilo else 1
            self.pipe_bytes = stages * (tile_m + nb * tile_n) * tile_k * 2
            assert tile_m * self.pitch <= stages * (tile_m + tile_n) * tile_k * 2, "staged out tile must fit sA+sB"
            assert self.pipe_bytes + 2048 <= 227 * 1024, f"smem {self.pipe_bytes}"
            assert (cm * cn if red >= 2 else cm * cn * ck) <= 16 and (ck <= self.nw or red >= 3)
            self.kz = 1 if red >= 2 else ck      # cluster extent along the split-K dimension
            self.ub = 8 if self.pb16 else 16                       # ws bytes per 4-accumulator unit
            self.bt_max = -(-self.nw // ck) * 32                   # max threads in one CTA's row band
            self.recv_bytes = (ck - 1) * (self.R // 4) * self.bt_max * self.ub if red == 0 else 16
            self.rov = rov      # B12: recv slots overlay the pipeline smem (after the staged-out region), cluster barrier first
            if rov:
                assert red == 0 and ck > 1, "rov needs the DSMEM reduce"
                self.recv_real = self.recv_bytes
                self.recv_bytes = 16
                self.recv_off = -(-(tile_m * self.pitch) // 1024) * 1024
                assert self.recv_off + self.recv_real <= stages * tile_m * tile_k * 2, "rov recv must fit in sA"
            assert self.pipe_bytes + self.recv_bytes + 2048 <= 227 * 1024, "smem with recv"

        def ws_bytes(self, m: int, n: int) -> int:
            if self.red == 4:      # B12-R: per-tile zgen (offset 0) + arrival (offset 32 KB) counters only
                return 65536
            mt = -(-(-(-m // self.tile_m)) // self.cm) * self.cm
            tiles = mt * -(-(-(-n // self.tile_n)) // self.cn) * self.cn
            return tiles * max(self.ck - 1, 0) * (self.R // 4) * self.mma_threads * self.ub + (65536 if self.red >= 2 else 0)

        @cute.jit
        def __call__(self, a: cute.Tensor, b: cute.Tensor, b2: cute.Tensor, out: cute.Tensor, ws: cute.Tensor,
                     stream: cuda.CUstream):
            self.a_dtype = a.element_type
            self.b_dtype = b.element_type
            a_layout = utils.LayoutEnum.from_tensor(a)
            b_layout = utils.LayoutEnum.from_tensor(b)
            tile_mnk = (self.tile_m, self.tile_n, self.tile_k)
            tiled_mma = sm90_utils.make_trivial_tiled_mma(
                self.a_dtype, self.b_dtype, a_layout.sm90_mma_major_mode(), b_layout.sm90_mma_major_mode(),
                cutlass.Float32, (self.n_wg, 1, 1), tiler_mn=(64, self.tile_n))
            a_smem_staged = sm90_utils.make_smem_layout_a(a_layout, tile_mnk, self.a_dtype, self.stages)
            b_smem_staged = sm90_utils.make_smem_layout_b(b_layout, tile_mnk, self.b_dtype, self.stages)
            a_smem = cute.slice_(a_smem_staged, (None, None, 0))
            b_smem = cute.slice_(b_smem_staged, (None, None, 0))
            g2s = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
            if cutlass.const_expr(self.cn > 1):
                tma_a, tma_ta = cute.nvgpu.cpasync.make_tiled_tma_atom(
                    cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp(), a, a_smem, (self.tile_m, self.tile_k),
                    num_multicast=self.cn)
            else:
                tma_a, tma_ta = cute.nvgpu.cpasync.make_tiled_tma_atom(g2s, a, a_smem, (self.tile_m, self.tile_k))
            if cutlass.const_expr(self.cm > 1):
                g2s_b = cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
                tma_b, tma_tb = cute.nvgpu.cpasync.make_tiled_tma_atom(g2s_b, b, b_smem, (self.tile_n, self.tile_k),
                                                                        num_multicast=self.cm)
                tma_b2, tma_tb2 = cute.nvgpu.cpasync.make_tiled_tma_atom(g2s_b, b2, b_smem, (self.tile_n, self.tile_k),
                                                                          num_multicast=self.cm)
            else:
                tma_b, tma_tb = cute.nvgpu.cpasync.make_tiled_tma_atom(g2s, b, b_smem, (self.tile_n, self.tile_k))
                tma_b2, tma_tb2 = cute.nvgpu.cpasync.make_tiled_tma_atom(g2s, b2, b_smem, (self.tile_n, self.tile_k))
            n_b2 = cute.cosize(b_smem) * self.stages if self.hilo else 64

            @cute.struct
            class SharedStorage:
                mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
                sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(a_smem_staged)], 1024]
                sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(b_smem_staged)], 1024]
                sB2: cute.struct.Align[cute.struct.MemRange[self.b_dtype, n_b2], 1024]
                red_mbar: cute.struct.MemRange[cutlass.Int64, 1]
                recv: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.recv_bytes // 4], 16]

            self.shared_storage = SharedStorage
            M = cute.size(a, mode=[0])
            N = cute.size(out, mode=[1])
            m_tiles = (M + self.tile_m - 1) // self.tile_m
            m_tiles = (m_tiles + self.cm - 1) // self.cm * self.cm
            n_tiles = (N + self.tile_n - 1) // self.tile_n
            n_tiles = (n_tiles + self.cn - 1) // self.cn * self.cn
            grid = (m_tiles, n_tiles, self.ck)
            self.kernel(tma_a, tma_ta, tma_b, tma_tb, tma_b2, tma_tb2, out, ws, tiled_mma, a_smem_staged,
                        b_smem_staged).launch(grid=grid, block=[self.threads, 1, 1], cluster=(self.cm, self.cn, self.kz),
                                              stream=stream)

        @cute.kernel
        def kernel(self, tma_a: cute.CopyAtom, mA: cute.Tensor, tma_b: cute.CopyAtom, mB: cute.Tensor,
                   tma_b2: cute.CopyAtom, mB2: cute.Tensor, mOut: cute.Tensor, mWs: cute.Tensor,
                   tiled_mma: cute.TiledMma, a_smem_staged: cute.ComposedLayout, b_smem_staged: cute.ComposedLayout):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx, _, _ = cute.arch.thread_idx()
            pid_m, pid_n, _ = cute.arch.block_idx()
            gdim_m, _, _ = cute.arch.grid_dim()
            rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            m_in = rank % self.cm
            n_in = (rank // self.cm) % self.cn
            k_in = rank // (self.cm * self.cn)
            if cutlass.const_expr(self.red >= 2):
                _, _, k_in = cute.arch.block_idx()
            csize = self.cm * self.cn * self.kz
            mcast = self.cm * self.cn > 1
            do_red = self.ck > 1 and not (self.dbg & 4)

            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_a)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b)
                if cutlass.const_expr(self.hilo):
                    cute.nvgpu.cpasync.prefetch_descriptor(tma_b2)

            a_smem = cute.slice_(a_smem_staged, (None, None, 0))
            b_smem = cute.slice_(b_smem_staged, (None, None, 0))
            tx_bytes = 0
            if cutlass.const_expr(not (self.dbg & 1)):
                tx_bytes = tx_bytes + cute.size_in_bytes(self.a_dtype, a_smem)
            if cutlass.const_expr(not (self.dbg & 2)):
                tx_bytes = tx_bytes + cute.size_in_bytes(self.b_dtype, b_smem)
                if cutlass.const_expr(self.hilo):
                    tx_bytes = tx_bytes + cute.size_in_bytes(self.b_dtype, b_smem)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            red_mbar = storage.red_mbar.data_ptr()
            w_lo = (k_in * self.nw) // self.ck                     # my row band: consumer warps [w_lo, w_hi)
            w_hi = ((k_in + 1) * self.nw) // self.ck
            if cutlass.const_expr(do_red and self.red == 0):
                if tidx == 0:
                    cute.arch.mbarrier_init(red_mbar, 1)
                    cute.arch.mbarrier_init_fence()
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        red_mbar, (self.ck - 1) * (self.R // 4) * (w_hi - w_lo) * 32 * self.ub)
            mainloop = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar.data_ptr(), num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, (self.cm + self.cn - 1) * self.nw),
                tx_count=tx_bytes, cta_layout_vmnk=cute.make_layout((1, self.cm, self.cn, self.kz)), defer_sync=True)
            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(csize > 1):
                cute.arch.cluster_arrive_relaxed()
            else:
                cute.arch.sync_threads()

            sA = storage.sA.get_tensor(a_smem_staged.outer, swizzle=a_smem_staged.inner)
            sB = storage.sB.get_tensor(b_smem_staged.outer, swizzle=b_smem_staged.inner)
            sB2 = storage.sB2.get_tensor(b_smem_staged.outer, swizzle=b_smem_staged.inner) \
                if cutlass.const_expr(self.hilo) else sB
            sout_addr = storage.sA.data_ptr().toint()          # staged output tile aliases the pipeline buffers

            gA = cute.local_tile(mA, (self.tile_m, self.tile_k), (pid_m, None))     # (TM, TK, k_tiles)
            k_tiles = cute.size(gA, mode=[2])
            if cutlass.const_expr(self.wt):
                gB = cute.local_tile(mB, (self.tile_n, self.tile_k), (None, 0))     # (TN, TK, blocks)
                gB2 = cute.local_tile(mB2, (self.tile_n, self.tile_k), (None, 0))
                kb_base = pid_n * k_tiles
            else:
                gB = cute.local_tile(mB, (self.tile_n, self.tile_k), (pid_n, None))     # (TN, TK, k_tiles)
                gB2 = cute.local_tile(mB2, (self.tile_n, self.tile_k), (pid_n, None))
                kb_base = 0
            kt0 = (k_in * k_tiles) // self.ck
            kcnt = ((k_in + 1) * k_tiles) // self.ck - kt0
            if cutlass.const_expr(self.red == 3):
                k_own = k_tiles // self.ck + self.ox
                rem = k_tiles - k_own
                kt0 = k_own + ((k_in - 1) * rem) // (self.ck - 1)
                kcnt = k_own + (k_in * rem) // (self.ck - 1) - kt0
                if k_in == 0:
                    kt0 = 0
                    kcnt = k_own

            tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(tma_a, n_in, cute.make_layout(self.cn), cute.group_modes(sA, 0, 2),
                                                          cute.group_modes(gA, 0, 2))
            b_cta_layout = cute.make_layout(self.cm)
            tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(tma_b, m_in, b_cta_layout, cute.group_modes(sB, 0, 2),
                                                          cute.group_modes(gB, 0, 2))
            tBsB2, tBgB2 = cute.nvgpu.cpasync.tma_partition(tma_b2, m_in, b_cta_layout, cute.group_modes(sB2, 0, 2),
                                                            cute.group_modes(gB2, 0, 2))
            b_mask = None
            a_mask = None
            clay = cute.make_layout((self.cm, self.cn, self.kz))
            if cutlass.const_expr(self.cm > 1):
                b_mask = cute.make_layout_image_mask(clay, (m_in, n_in, k_in), mode=0)
            if cutlass.const_expr(self.cn > 1):
                a_mask = cute.make_layout_image_mask(clay, (m_in, n_in, k_in), mode=1)

            if cutlass.const_expr(csize > 1):
                cute.arch.cluster_wait()
            else:
                cute.arch.sync_threads()

            if warp_idx < 4:
                # ------------------------------- producer warpgroup -------------------------------
                cute.arch.setmaxregister_decrease(self.prod_regs)
                if warp_idx == 0:
                    prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                    for _ in cutlass.range(kcnt, unroll=1):
                        mbar_spin(mainloop.sync_object_empty.get_barrier(prod_state.index).toint(), prod_state.phase)
                        mainloop.producer_acquire(prod_state, try_acquire_token=cutlass.Boolean(True))
                        bar = mainloop.producer_get_barrier(prod_state)
                        kt = kt0 + prod_state.count
                        if cutlass.const_expr(not (self.dbg & 1)):
                            cute.copy(tma_a, tAgA[(None, kt)], tAsA[(None, prod_state.index)], tma_bar_ptr=bar,
                                      mcast_mask=a_mask)
                        if cutlass.const_expr(not (self.dbg & 2)):
                            cute.copy(tma_b, tBgB[(None, kb_base + kt)], tBsB[(None, prod_state.index)], tma_bar_ptr=bar,
                                      mcast_mask=b_mask)
                            if cutlass.const_expr(self.hilo):
                                cute.copy(tma_b2, tBgB2[(None, kb_base + kt)], tBsB2[(None, prod_state.index)], tma_bar_ptr=bar,
                                          mcast_mask=b_mask)
                        mainloop.producer_commit(prod_state)
                        prod_state.advance()
                if cutlass.const_expr(self.red == 4):
                    # B12-R: owner zero-fills the fp32 output tile at entry; non-owners wait for its generation
                    tile4 = pid_m + pid_n * gdim_m
                    ws4 = mWs.iterator.toint()
                    zgen = ws4 + cutlass.Int64(tile4) * 4
                    arr4 = ws4 + 32768 + cutlass.Int64(tile4) * 4
                    gbar = pipeline.NamedBarrier(barrier_id=3, num_threads=self.mma_threads + 32)
                    if warp_idx >= 1:
                        t96 = tidx - 32
                        if k_in == 0:
                            Mz = cute.size(mA, mode=[0])
                            Nz = cute.size(mOut, mode=[1])
                            obz = mOut.iterator.toint()
                            cprz = self.tile_n * 4 // 16
                            for j in cutlass.range(t96, self.tile_m * cprz, 96, unroll=1):
                                gm = pid_m * self.tile_m + j // cprz
                                gn = pid_n * self.tile_n + (j % cprz) * 4
                                if gm < Mz and gn < Nz:
                                    zero_g16(obz + (cutlass.Int64(gm) * Nz + gn) * 4)
                            pipeline.NamedBarrier(barrier_id=4, num_threads=96).arrive_and_wait()
                            if warp_idx == 1:
                                if t96 == 0:
                                    fence_gpu()
                                    red_release_add(zgen, 1)
                                gbar.arrive()
                        else:
                            if warp_idx == 1:
                                if t96 == 0:
                                    gen_wait(arr4, zgen, self.ck - 1)
                                gbar.arrive()
                if cutlass.const_expr(self.rov):
                    cute.arch.cluster_arrive()                   # B12 rov: pairs with the consumers' pre-push barrier
                    cute.arch.cluster_wait()
                if cutlass.const_expr(csize > 1 and not (self.dbg & 4) and ((self.red == 1 and self.ck > 1) or mcast)):
                    cute.arch.cluster_arrive()                   # pairs with the consumers' single cluster barrier
                    cute.arch.cluster_wait()
            else:
                # ------------------------------- consumer warpgroups ------------------------------
                cute.arch.setmaxregister_increase(self.mma_regs)
                ct = tidx - 128
                cw = cute.arch.make_warp_uniform(ct // 32)
                wg = cute.arch.make_warp_uniform(ct // 128)
                thr_mma = tiled_mma.get_slice(cute.make_layout(self.n_wg, stride=128)(wg))
                tCsA = thr_mma.partition_A(sA)
                tCsB = thr_mma.partition_B(sB)
                tCsB2 = thr_mma.partition_B(sB2)
                tCrA = tiled_mma.make_fragment_A(tCsA)
                tCrB = tiled_mma.make_fragment_B(tCsB)
                tCrB2 = tiled_mma.make_fragment_B(tCsB2)
                tCcC = tiled_mma.get_slice(ct).partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n)))
                acc = cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
                acc.fill(0.0)

                cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                rel_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                num_kb = cute.size(tCrA, mode=[2])
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                for i in cutlass.range(kcnt, unroll=1):
                    mbar_spin(mainloop.sync_object_full.get_barrier(cons_state.index).toint(), cons_state.phase)
                    cute.nvgpu.warpgroup.fence()
                    if cutlass.const_expr(not (self.dbg & 32)):        # dbg 32: math stubbed (Gate-A skeleton)
                        for kb in cutlass.range(num_kb, unroll_full=True):
                            crd = (None, None, kb, cons_state.index)
                            cute.gemm(tiled_mma, acc, tCrA[crd], tCrB[crd], acc)
                            if cutlass.const_expr(self.hilo):
                                cute.gemm(tiled_mma, acc, tCrA[crd], tCrB2[crd], acc)
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(1)          # wgmma i-1 retired -> release its stage
                    if i > 0:
                        mainloop.consumer_release(rel_state)
                        rel_state.advance()
                    cons_state.advance()
                cute.nvgpu.warpgroup.wait_group(0)

                # ------------------------------- split-K reduce-scatter (by warp) ------------------
                p_own = ((cw + 1) * self.ck - 1) // self.nw        # owner CTA (k rank) of this warp's rows
                mine = p_own == k_in
                nu = self.R // 4
                tile_id = pid_m + pid_n * gdim_m
                ws_base = mWs.iterator.toint()
                slab = cutlass.Int64(nu * self.mma_threads * self.ub)          # bytes per (tile, slot)
                if cutlass.const_expr(do_red and self.red == 0):
                    recv_ptr = storage.recv.data_ptr()
                    if cutlass.const_expr(self.rov):
                        cute.arch.cluster_arrive()               # B12 rov: every CTA of the cluster left its mainloop
                        cute.arch.cluster_wait()
                        recv_ptr = cute.make_ptr(cutlass.Float32, sout_addr + self.recv_off, cute.AddressSpace.smem,
                                                 assumed_align=16)
                    if p_own != k_in:
                        slot = k_in - (k_in > p_own).to(cutlass.Int32)
                        dst = m_in + n_in * self.cm + p_own * (self.cm * self.cn)
                        bt = ct - ((p_own * self.nw) // self.ck) * 32
                        rb = cute.arch.map_dsmem_ptr(recv_ptr, dst).toint() + (slot * nu * self.bt_max + bt) * self.ub
                        rbar = cute.arch.map_dsmem_ptr(red_mbar, dst).toint()
                        for u in cutlass.range_constexpr(nu):
                            addr = rb + u * (self.bt_max * self.ub)
                            if cutlass.const_expr(self.pb16):
                                st_async_bf16x4(addr, acc[4 * u], acc[4 * u + 1], acc[4 * u + 2], acc[4 * u + 3], rbar)
                            else:
                                st_async_v4(addr, acc[4 * u], acc[4 * u + 1], acc[4 * u + 2], acc[4 * u + 3], rbar)
                    if mine:
                        mbar_spin(red_mbar.toint(), 0)
                        lb = recv_ptr.toint() + (ct - w_lo * 32) * self.ub
                        for q in cutlass.range_constexpr(self.ck - 1):
                            for u in cutlass.range_constexpr(nu):
                                addr = lb + (q * nu + u) * (self.bt_max * self.ub)
                                if cutlass.const_expr(self.pb16):
                                    r0, r1, r2, r3 = ld_shared_bf16x4(addr)
                                else:
                                    r0, r1, r2, r3 = ld_shared_v4(addr)
                                acc[4 * u] = acc[4 * u] + r0
                                acc[4 * u + 1] = acc[4 * u + 1] + r1
                                acc[4 * u + 2] = acc[4 * u + 2] + r2
                                acc[4 * u + 3] = acc[4 * u + 3] + r3
                    if cutlass.const_expr(mcast):
                        cute.arch.cluster_arrive()               # multicast peers: no remote arrive after exit
                        cute.arch.cluster_wait()
                elif cutlass.const_expr(do_red and self.red == 3):
                    # single owner (k rank 0) keeps every row; the CK-1 others (fewer k-tiles) write all partials + signal
                    ws_base2 = ws_base + 65536
                    arr = ws_base + cutlass.Int64(tile_id) * 8
                    red_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.mma_threads)
                    if k_in > 0:
                        gb = ws_base2 + (cutlass.Int64(tile_id * (self.ck - 1) + k_in - 1) * slab) + ct * self.ub
                        for u in cutlass.range_constexpr(nu):
                            addr = gb + u * (self.mma_threads * self.ub)
                            if cutlass.const_expr(self.pb16):
                                st_global_bf16x4(addr, acc[4 * u], acc[4 * u + 1], acc[4 * u + 2], acc[4 * u + 3])
                            else:
                                st_global_v4f32(addr, acc[4 * u], acc[4 * u + 1], acc[4 * u + 2], acc[4 * u + 3])
                        fence_gpu()
                        red_bar.arrive_and_wait()
                        if ct == 0:
                            red_release_add(arr, 1)
                    else:
                        if ct == 0:
                            spin_reset(arr, self.ck - 1)
                        red_bar.arrive_and_wait()
                        fence_gpu()
                        for q in cutlass.range_constexpr(self.ck - 1):
                            gb = ws_base2 + (cutlass.Int64(tile_id * (self.ck - 1) + q) * slab) + ct * self.ub
                            for u in cutlass.range_constexpr(nu):
                                addr = gb + u * (self.mma_threads * self.ub)
                                if cutlass.const_expr(self.pb16):
                                    r0, r1, r2, r3 = ld_global_cg_bf16x4(addr)
                                else:
                                    r0, r1, r2, r3 = ld_global_cg_v4f32(addr)
                                acc[4 * u] = acc[4 * u] + r0
                                acc[4 * u + 1] = acc[4 * u + 1] + r1
                                acc[4 * u + 2] = acc[4 * u + 2] + r2
                                acc[4 * u + 3] = acc[4 * u + 3] + r3
                    if cutlass.const_expr(mcast):
                        cute.arch.cluster_arrive()               # multicast peers: no remote arrive after exit
                        cute.arch.cluster_wait()
                elif cutlass.const_expr(do_red and self.red == 2):
                    ws_base2 = ws_base + 65536                        # first 64 KB: per-tile (arr, dep) counters
                    if p_own != k_in:
                        slot = k_in - (k_in > p_own).to(cutlass.Int32)
                        gb = ws_base2 + (cutlass.Int64(tile_id * (self.ck - 1) + slot) * slab) + ct * self.ub
                        for u in cutlass.range_constexpr(nu):
                            addr = gb + u * (self.mma_threads * self.ub)
                            if cutlass.const_expr(self.pb16):
                                st_global_bf16x4(addr, acc[4 * u], acc[4 * u + 1], acc[4 * u + 2], acc[4 * u + 3])
                            else:
                                st_global_v4f32(addr, acc[4 * u], acc[4 * u + 1], acc[4 * u + 2], acc[4 * u + 3])
                        fence_gpu()
                    red_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.mma_threads)
                    red_bar.arrive_and_wait()
                    if ct == 0:
                        tile_meet(ws_base + cutlass.Int64(tile_id) * 8, self.ck)
                    red_bar.arrive_and_wait()
                    if mine:
                        fence_gpu()
                        for q in cutlass.range_constexpr(self.ck - 1):
                            gb = ws_base2 + (cutlass.Int64(tile_id * (self.ck - 1) + q) * slab) + ct * self.ub
                            for u in cutlass.range_constexpr(nu):
                                addr = gb + u * (self.mma_threads * self.ub)
                                if cutlass.const_expr(self.pb16):
                                    r0, r1, r2, r3 = ld_global_cg_bf16x4(addr)
                                else:
                                    r0, r1, r2, r3 = ld_global_cg_v4f32(addr)
                                acc[4 * u] = acc[4 * u] + r0
                                acc[4 * u + 1] = acc[4 * u + 1] + r1
                                acc[4 * u + 2] = acc[4 * u + 2] + r2
                                acc[4 * u + 3] = acc[4 * u + 3] + r3
                    if cutlass.const_expr(mcast):
                        cute.arch.cluster_arrive()               # multicast peers: no remote arrive after exit
                        cute.arch.cluster_wait()
                elif cutlass.const_expr(do_red and self.red == 4):
                    if cutlass.const_expr(mcast):
                        cute.arch.cluster_arrive()               # multicast peers: no remote arrive after exit
                        cute.arch.cluster_wait()
                elif cutlass.const_expr(do_red):
                    if p_own != k_in:
                        slot = k_in - (k_in > p_own).to(cutlass.Int32)
                        gb = ws_base + (cutlass.Int64(tile_id * (self.ck - 1) + slot) * slab) + ct * self.ub
                        for u in cutlass.range_constexpr(nu):
                            addr = gb + u * (self.mma_threads * self.ub)
                            if cutlass.const_expr(self.pb16):
                                st_global_bf16x4(addr, acc[4 * u], acc[4 * u + 1], acc[4 * u + 2], acc[4 * u + 3])
                            else:
                                st_global_v4f32(addr, acc[4 * u], acc[4 * u + 1], acc[4 * u + 2], acc[4 * u + 3])
                    cute.arch.cluster_arrive()                   # release: partials visible to the cluster
                    cute.arch.cluster_wait()
                    if mine:
                        for q in cutlass.range_constexpr(self.ck - 1):
                            gb = ws_base + (cutlass.Int64(tile_id * (self.ck - 1) + q) * slab) + ct * self.ub
                            for u in cutlass.range_constexpr(nu):
                                addr = gb + u * (self.mma_threads * self.ub)
                                if cutlass.const_expr(self.pb16):
                                    r0, r1, r2, r3 = ld_global_cg_bf16x4(addr)
                                else:
                                    r0, r1, r2, r3 = ld_global_cg_v4f32(addr)
                                acc[4 * u] = acc[4 * u] + r0
                                acc[4 * u + 1] = acc[4 * u + 1] + r1
                                acc[4 * u + 2] = acc[4 * u + 2] + r2
                                acc[4 * u + 3] = acc[4 * u + 3] + r3
                elif cutlass.const_expr(csize > 1 and not (self.dbg & 4)):
                    cute.arch.cluster_arrive()                   # multicast peers: no remote arrive after exit
                    cute.arch.cluster_wait()
                if cutlass.const_expr(not do_red):
                    mine = cw >= 0
                    w_lo = 0
                    w_hi = self.nw
                if cutlass.const_expr(do_red and self.red == 3):
                    mine = k_in == 0
                    w_lo = 0
                    w_hi = self.nw
                    if k_in > 0:
                        w_hi = 0
                if cutlass.const_expr(do_red and self.red == 4):
                    mine = cw >= 0
                    w_lo = 0
                    w_hi = self.nw

                # ------------------------------- staged epilogue -----------------------------------
                ep_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=self.mma_threads)
                ep_bar.arrive_and_wait()                         # all wgmma reads of the pipeline smem are done
                if mine:
                    for e2 in cutlass.range_constexpr(self.R // 2):
                        mi, ni = tCcC[2 * e2]
                        sa = sout_addr + mi * self.pitch + ni * self.eo
                        if cutlass.const_expr(self.out_f32):
                            st_shared_f32x2(sa, acc[2 * e2], acc[2 * e2 + 1])
                        else:
                            st_shared_bf16x2(sa, acc[2 * e2], acc[2 * e2 + 1])
                ep_bar.arrive_and_wait()
                M = cute.size(mA, mode=[0])
                N = cute.size(mOut, mode=[1])
                out_base = mOut.iterator.toint()
                cpr = self.tile_n * self.eo // 16                # 16 B chunks per tile row
                epc = 16 // self.eo                              # elements per chunk
                r0 = w_lo * 16
                nchunks = (w_hi - w_lo) * 16 * cpr
                if cutlass.const_expr(do_red and self.red == 4):
                    pipeline.NamedBarrier(barrier_id=3, num_threads=self.mma_threads + 32).arrive_and_wait()
                for j in cutlass.range(ct, nchunks, self.mma_threads, unroll=1):
                    row = r0 + j // cpr
                    cc = j % cpr
                    gm = pid_m * self.tile_m + row
                    gn = pid_n * self.tile_n + cc * epc
                    if gm < M and gn < N and not (self.dbg & 8):
                        if cutlass.const_expr(do_red and self.red == 4):
                            red_s2g_16(sout_addr + row * self.pitch + cc * 16,
                                       out_base + (cutlass.Int64(gm) * N + gn) * self.eo)
                        else:
                            copy_s2g_16(sout_addr + row * self.pitch + cc * 16,
                                        out_base + (cutlass.Int64(gm) * N + gn) * self.eo)

# ----------------------------------------------------------------------------------------------
# B6 host side (m = 128 / 256): pre-tiled weights, one-wave cluster check, dispatch
# ----------------------------------------------------------------------------------------------
_B6_CAP = {}
_B6_OCC_PTX = """.version 8.0
.target sm_90a
.address_size 64
.visible .entry _b6_occ() .maxntid 384, 1, 1 { ret; }
"""


def _b6_capacity(cm, ck, smem):
    """Clusters of (cm, 1, ck) CTAs (1 CTA/SM, `smem` bytes) that fit at once on THIS GPU (GPC floorsweeping differs
    per chip: on the dev GH200, clusters of 4/8 fit only 120 CTAs, 16 -> 112, 2 -> 132).  None if unknown."""
    key = (cm, ck, smem)
    if key in _B6_CAP:
        return _B6_CAP[key]
    cap = None
    try:
        import cuda.bindings.driver as cu
        err, mod = cu.cuModuleLoadData(_B6_OCC_PTX.encode() + b"\0")
        err2, f = cu.cuModuleGetFunction(mod, b"_b6_occ")
        if int(err) == 0 and int(err2) == 0:
            smem = max(smem, 120 * 1024)          # force 1 CTA/SM like the real kernel (registers)
            cu.cuFuncSetAttribute(f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
            cu.cuFuncSetAttribute(f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
            cfg = cu.CUlaunchConfig()
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = cm, 64, ck
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 384, 1, 1
            cfg.sharedMemBytes = smem
            attr = cu.CUlaunchAttribute()
            attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = cm, 1, ck
            cfg.attrs = [attr]
            cfg.numAttrs = 1
            err3, nc = cu.cuOccupancyMaxActiveClusters(f, cfg)
            if int(err3) == 0:
                cap = int(nc) * cm * ck
    except Exception as e:  # pragma: no cover
        print(f"b6: occupancy query failed: {repr(e)[:120]}", flush=True)
    _B6_CAP[key] = cap
    return cap


def _b6_tile_w(w, tn, tk=64):
    """W [N, K] -> [(N/TN) * (K/TK) * TN, TK]: every (TN x TK) TMA box is one contiguous block (lossless repack)."""
    n, k = w.shape
    npad = -(-n // tn) * tn
    if npad != n:
        w = torch.cat([w, w.new_zeros(npad - n, k)])
    return w.view(npad // tn, tn, k // tk, tk).permute(0, 2, 1, 3).contiguous().view(-1, tk)


def _b6_prepare(state, weights, layer, m, cfg):
    """Tile W, check the grid fits one wave of clusters on this GPU, compile.  False -> next cfg / fallback."""
    tm, tn, ck, cm, st = cfg[:5]
    cn = cfg[5] if len(cfg) > 5 else 1
    red = cfg[6] if len(cfg) > 6 else 0
    ox = cfg[7] if len(cfg) > 7 else 0
    rov = cfg[8] if len(cfg) > 8 else 0
    router = layer == "router"
    n, k = weights[layer].shape
    try:
        kern = B6Gemm4(tm, tn, ck, cm, st, hilo=router, out_f32=router, pb16=False, red=red, wt=True,   # B12: fp32 partials
                       cn=cn, ox=ox, rov=rov)
        mt = -(-(-(-m // tm)) // cm) * cm
        ctas = mt * (-(-(-(-n // tn)) // cn) * cn) * ck
        cap = _b6_capacity(cm * cn, 1 if red >= 2 else ck, kern.pipe_bytes + kern.recv_bytes + 2048)
        if red >= 2 and (cap is None or ctas > cap):   # split-K partners spin on each other: all must be resident
            print(f"b8: {layer} m={m} {cfg}: {ctas} CTAs, capacity {cap} -> skip (spin-wait needs one wave)", flush=True)
            return False
        if red >= 2:
            state.setdefault("b8_cap", {})[(layer, tuple(cfg))] = cap
        if cap is not None and ctas > cap:
            print(f"b6: {layer} m={m} {cfg}: {ctas} CTAs > {cap} co-resident clusters -> skip", flush=True)
            return False
        tiles = state.setdefault("b6_tiled", {})
        if router:
            for nm in ("router_hi", "router_lo"):
                if (nm, tn) not in tiles:
                    tiles[(nm, tn)] = _b6_tile_w(state[nm], tn)
            w, w2 = tiles[("router_hi", tn)], tiles[("router_lo", tn)]
        else:
            if (layer, tn) not in tiles:
                tiles[(layer, tn)] = _b6_tile_w(state[layer], tn)
            w = w2 = tiles[(layer, tn)]
        x = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((m, n), dtype=torch.float32 if router else torch.bfloat16, device="cuda")
        if red >= 2:   # per-config workspace: 64 KB of per-tile counters (zero between calls) + bf16/fp32 partials
            ws = torch.zeros(max(kern.ws_bytes(m, n) // 4, 64), dtype=torch.float32, device="cuda")
            state.setdefault("_keep", []).append(ws)
        else:
            ws = state.setdefault("b6_ws", torch.empty(64, dtype=torch.float32, device="cuda"))   # unused (red=0)
        tw, tw2, tws = (from_dlpack(t, assumed_align=16) for t in (w, w2, ws))
        tx = from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=1)
        to = from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1)
        f = cute.compile(kern, tx, tw, tw2, to, tws, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        state.setdefault("b6", {})[(layer, tuple(cfg))] = (f, tw, tw2, tws, router)
        return True
    except Exception as e:  # compile / launch problem -> next cfg / fallback
        print(f"b6: {layer} {cfg} failed: {repr(e)[:200]}", flush=True)
        return False


def _run_b6(cfg, state, layer, x, n):
    if len(cfg) > 6 and cfg[6] >= 2:   # spin-wait split-K: a grid larger than one wave (m beyond the bucket) -> cuBLAS
        tm, tn, ck, cm, _st, cn = cfg[:6]
        ctas = (-(-(-(-x.shape[0] // tm)) // cm) * cm) * (-(-(-(-n // tn)) // cn) * cn) * ck
        if ctas > state["b8_cap"][(layer, tuple(cfg))]:
            return _cublas(state, layer, x, n)
    f, tw, tw2, tws, router = state["b6"][(layer, tuple(cfg))]
    out = torch.empty((x.shape[0], n), dtype=torch.float32 if router else torch.bfloat16, device=x.device)
    tx = from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    to = from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    f(tx, tw, tw2, to, tws, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    return out



# ----------------------------------------------------------------------------------------------
# B8 m = 1 GEMV (b8/gemv.py): CUDA C++ compiled in-process with NVRTC (cuda.bindings), launched with cuLaunchKernel
# on torch's current stream (graph-capture safe).  CUDA-core FMAs only: no tensor cores, so the SM clock stays at
# its 1980 MHz boost (any wgmma drops it to ~1730-1800 MHz and slows the HBM stream).  Each CTA owns RPC rows x the
# full K (no split-K, no cross-CTA reduction); one producer warp streams the weights (C12 12-bit, or the router's
# fp32 as given) through a TMA bulk ring; C12 escapes are applied per row from an exact fp32 delta list.
# ----------------------------------------------------------------------------------------------
try:
    import ctypes as _gv_ctypes
    import os as _gv_os
    from cuda.bindings import nvrtc as _gv_nvrtc
    from cuda.bindings import driver as _gv_cu
    try:
        import nvidia.cu13 as _gv_cu13
        _GV_INC = _gv_os.path.join(list(_gv_cu13.__path__)[0], "include")
    except Exception:
        _GV_INC = "/usr/local/cuda/include"
    _GV = True
except Exception as _e:  # pragma: no cover
    _GV = False

_GV_COMMON = '\n#ifndef B8_NO_BF16H\n#include <cuda_bf16.h>\n#endif\ntypedef unsigned char uint8_t;\ntypedef unsigned short uint16_t;\ntypedef unsigned int uint32_t;\ntypedef unsigned long long uint64_t;\ntypedef int int32_t;\ntypedef unsigned long long uintptr_t;\nstruct alignas(64) CUtensorMap_st { unsigned long long opaque[16]; };\ntypedef CUtensorMap_st CUtensorMap;\n\n#define DEVI __device__ __forceinline__\n\nDEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nDEVI void mbar_init(uint32_t bar, uint32_t cnt) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory"); }\nDEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }\nDEVI void mbar_arrive(uint32_t bar) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }\nDEVI void mbar_arrive_cluster(uint32_t bar, uint32_t cta) {   // arrive on the barrier at the same offset in CTA `cta`\n  asm volatile("{\\n .reg .b32 ra;\\n mapa.shared::cluster.u32 ra, %0, %1;\\n"\n               " mbarrier.arrive.release.cluster.shared::cluster.b64 _, [ra];\\n}" :: "r"(bar), "r"(cta) : "memory"); }\n#ifndef MBAR_SPIN\n#define MBAR_SPIN 0\n#endif\nDEVI void mbar_wait(uint32_t bar, uint32_t par) {\n#if MBAR_SPIN == 1\n  asm volatile("{\\n .reg .pred p;\\n LAB_WAIT:\\n"\n               " mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\\n"\n               " @!p bra LAB_WAIT;\\n}" :: "r"(bar), "r"(par) : "memory");\n#elif MBAR_SPIN == 2\n  asm volatile("{\\n .reg .pred p;\\n LAB_WAIT:\\n"\n               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 1000;\\n"\n               " @!p bra LAB_WAIT;\\n}" :: "r"(bar), "r"(par) : "memory");\n#else\n  asm volatile("{\\n .reg .pred p;\\n LAB_WAIT:\\n"\n               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n"\n               " @!p bra LAB_WAIT;\\n}" :: "r"(bar), "r"(par) : "memory");\n#endif\n}\nDEVI void mbar_wait_cluster(uint32_t bar, uint32_t par) {\n  asm volatile("{\\n .reg .pred p;\\n LAB_WAIT:\\n"\n               " mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\\n"\n               " @!p bra LAB_WAIT;\\n}" :: "r"(bar), "r"(par) : "memory"); }\nDEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }\nDEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\nDEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }\nDEVI void tma_2d(uint32_t dst, const void* tm, int c0, int c1, uint32_t bar) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar) : "memory"); }\nDEVI void tma_2d_hint(uint32_t dst, const void* tm, int c0, int c1, uint32_t bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"\n               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory"); }\nDEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }\nDEVI void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory"); }\nDEVI uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }\nDEVI uint64_t pol_evict_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }\nDEVI void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }            // no-op without PDL\nDEVI void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }\nDEVI void prefetch_tmap(const void* tm) { asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory"); }\n\nDEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\nDEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\nDEVI void reg_fence(float& r) { asm volatile("" : "+f"(r) :: "memory"); }\nDEVI void reg_fence_u(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }\n\n// K-major operand tile, 128 B swizzle, 8-row groups 1024 B apart (canonical TMA SWIZZLE_128B layout)\nDEVI uint64_t desc_sw128(uint32_t saddr) {\n  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);\n}\n\nDEVI void setmaxnreg_dec40() { asm volatile("setmaxnreg.dec.sync.aligned.u32 40;"); }\nDEVI void setmaxnreg_inc232() { asm volatile("setmaxnreg.inc.sync.aligned.u32 232;"); }\nDEVI void setmaxnreg_dec24() { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;"); }\nDEVI void setmaxnreg_inc240() { asm volatile("setmaxnreg.inc.sync.aligned.u32 240;"); }\n\n// C12 decode: 8 weights -> 4 packed bf16x2 words.\n//   lo = 8 low bytes (elements 0-3 in lo.x, 4-7 in lo.y); nb byte j = code(e_j) | code(e_{j+4}) << 4,\n//   code = s << 3 | (eh - B); brep = B * 0x01010101.\nDEVI void c12_decode8(uint32_t lox, uint32_t loy, uint32_t nb, uint32_t brep, uint32_t& w0, uint32_t& w1,\n                      uint32_t& w2, uint32_t& w3) {\n  uint32_t t0 = ((nb & 0x07070707u) + brep) | ((nb << 4) & 0x80808080u);\n  uint32_t t1 = (((nb >> 4) & 0x07070707u) + brep) | (nb & 0x80808080u);\n  w0 = __byte_perm(lox, t0, 0x5140);\n  w1 = __byte_perm(lox, t0, 0x7362);\n  w2 = __byte_perm(loy, t1, 0x5140);\n  w3 = __byte_perm(loy, t1, 0x7362);\n}\n'
_GV_SRC = '\n// defines: R RG KW ST FMT(0=C12,1=F32) EMAX [TSTAMP]\n#ifndef TSTAMP\n#define TSTAMP 0\n#endif\n#if TSTAMP\n#define TS_PARAM , unsigned long long* __restrict__ ts\n#define TS(slot) do { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); ts[blockIdx.x * 8 + (slot)] = t_; } while (0)\n#else\n#define TS_PARAM\n#define TS(slot) do { } while (0)\n#endif\n#define NW (RG * KW)\n#define RPC (RG * R)\n#define TK (KW * 512)\n#if FMT == 0\n#define WB 24                      // bytes per thread per row per stage (16 weights x 12 bit)\n#define WCH ((R * 24 + 15) / 16)   // 16-B chunks per thread\n#else\n#define WB 64\n#define WCH (R * 4)\n#endif\n#define SBYTES (NW * WCH * 512)    // stage bytes per CTA\n\nextern "C" __global__ void __launch_bounds__((NW + 2) * 32, 1)\ngemv(const uint8_t* __restrict__ wq, const unsigned short* __restrict__ x, void* __restrict__ out,\n     const int* __restrict__ esc, int N, int K, uint32_t brep, int pdl TS_PARAM)\n{\n  if (threadIdx.x == 0) {\n    TS(0);\n#if TSTAMP\n    uint32_t smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_)); ts[blockIdx.x * 8 + 7] = smid_;\n#endif\n  }\n  extern __shared__ uint8_t smem_raw[];\n  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 127) & ~(uintptr_t)127);\n  uint8_t* sw = smem;                                   // ST stages\n  unsigned short* sx = (unsigned short*)(sw + ST * SBYTES);   // K bf16 (raw bits: no cuda_bf16.h needed)\n  float* sred = (float*)(sx + K);                       // [KW][RPC]\n  float* scorr = sred + KW * RPC;                       // [RPC]\n  uint64_t* bars = (uint64_t*)(((uintptr_t)(scorr + RPC) + 15) & ~(uintptr_t)15);   // full[ST], empty[ST], xbar\n  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;\n  const int nst = K / TK;\n  const int cta = blockIdx.x;\n  if (tid == 0) {\n    for (int s = 0; s < ST; s++) { mbar_init(smem_u32(&bars[s]), 1); mbar_init(smem_u32(&bars[ST + s]), NW); }\n    mbar_init(smem_u32(&bars[2 * ST]), 1);\n    fence_barrier_init();\n  }\n  for (int i = tid; i < RPC; i += blockDim.x) scorr[i] = 0.f;\n  __syncthreads();\n\n  if (warp == NW) {\n    // producer warp: lane 0 streams the weights, then the warp exits (it takes no part in the final barrier)\n    if (lane == 0) {\n      const uint64_t pol = pol_evict_first();\n      const uint8_t* wb = wq + (unsigned long long)cta * nst * SBYTES;\n      int i0 = 0;\n      if (pdl) {\n        // PDL: the weights do not depend on the previous kernel -> fill the ring before griddepcontrol.wait;\n        // x is the previous kernel\'s output -> only after it.\n        i0 = nst < ST ? nst : ST;\n        for (int i = 0; i < i0; i++) {\n          mbar_expect_tx(smem_u32(&bars[i]), SBYTES);\n          bulk_g2s_hint(smem_u32(sw + i * SBYTES), wb + (unsigned long long)i * SBYTES, SBYTES, smem_u32(&bars[i]), pol);\n        }\n        griddep_wait();\n      }\n      mbar_expect_tx(smem_u32(&bars[2 * ST]), K * 2);\n      bulk_g2s(smem_u32(sx), x, K * 2, smem_u32(&bars[2 * ST]));\n      for (int i = i0; i < nst; i++) {\n        const int s = i % ST;\n        if (i >= ST) mbar_wait(smem_u32(&bars[ST + s]), ((i / ST) - 1) & 1);\n        mbar_expect_tx(smem_u32(&bars[s]), SBYTES);\n        bulk_g2s_hint(smem_u32(sw + s * SBYTES), wb + (unsigned long long)i * SBYTES, SBYTES, smem_u32(&bars[s]), pol);\n      }\n    }\n    return;\n  } else if (warp == NW + 1) {\n    {\n#if FMT == 0\n      if (pdl) griddep_wait();                 // reads x from global\n      const int* e = esc + (unsigned long long)cta * (1 + 2 * EMAX);\n      const int cnt = e[0];\n      for (int j = lane; j < cnt; j += 32) {\n        const int rk = e[1 + 2 * j];\n        const float d = __int_as_float(e[2 + 2 * j]);\n        const int r = rk & 1023, k = rk >> 10;\n        atomicAdd(&scorr[r], d * __uint_as_float((uint32_t)x[k] << 16));\n      }\n#endif\n    }\n  } else {\n    const int rg = warp % RG, kw = warp / RG;\n    float acc[R];\n#pragma unroll\n    for (int r = 0; r < R; r++) acc[r] = 0.f;\n    mbar_wait(smem_u32(&bars[2 * ST]), 0);\n    if (warp == 0 && lane == 0) TS(1);\n    for (int i = 0; i < nst; i++) {\n      const int s = i % ST;\n      mbar_wait(smem_u32(&bars[s]), (i / ST) & 1);\n      if (warp == 0 && lane == 0) { if (i == 0) TS(2); if (i == nst - 1) TS(3); }\n      const uint8_t* wp = sw + s * SBYTES + (kw * RG + rg) * (WCH * 512) + lane * 16;\n      uint4 c[WCH];\n#pragma unroll\n      for (int j = 0; j < WCH; j++) c[j] = *(const uint4*)(wp + j * 512);\n      __syncwarp();\n      if (lane == 0) mbar_arrive(smem_u32(&bars[ST + s]));\n      // x[k0 .. k0+15] as fp32\n      const int k0 = i * TK + kw * 512 + lane * 16;\n      const uint4 xa = *(const uint4*)(sx + k0);\n      const uint4 xb = *(const uint4*)(sx + k0 + 8);\n      float xf[16];\n      const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};\n#pragma unroll\n      for (int q = 0; q < 8; q++) { xf[2 * q] = __uint_as_float(xw[q] << 16); xf[2 * q + 1] = __uint_as_float(xw[q] & 0xFFFF0000u); }\n#if NOMATH\n      acc[0] += __uint_as_float(c[0].x ^ c[WCH - 1].w) * xf[3];\n      continue;\n#endif\n#pragma unroll\n      for (int r = 0; r < R; r++) {\n#if FMT == 0\n        // row r: lo 16 B at byte r*16, nibbles 8 B at byte R*16 + r*8 of this thread\'s chunk sequence\n        const uint32_t* cw = (const uint32_t*)c;\n        const uint32_t l0 = cw[r * 4], l1 = cw[r * 4 + 1], l2 = cw[r * 4 + 2], l3 = cw[r * 4 + 3];\n        const uint32_t n0 = cw[R * 4 + r * 2], n1 = cw[R * 4 + r * 2 + 1];\n        uint32_t w[8];\n        c12_decode8(l0, l1, n0, brep, w[0], w[1], w[2], w[3]);\n        c12_decode8(l2, l3, n1, brep, w[4], w[5], w[6], w[7]);\n        float a = acc[r];\n#pragma unroll\n        for (int q = 0; q < 8; q++) {\n          a = fmaf(__uint_as_float(w[q] << 16), xf[2 * q], a);\n          a = fmaf(__uint_as_float(w[q] & 0xFFFF0000u), xf[2 * q + 1], a);\n        }\n        acc[r] = a;\n#else\n        const float* f = (const float*)&c[r * 4];\n        float a = acc[r];\n#pragma unroll\n        for (int q = 0; q < 16; q++) a = fmaf(f[q], xf[q], a);\n        acc[r] = a;\n#endif\n      }\n    }\n    if (warp == 0 && lane == 0) { TS(4); griddep_launch(); }   // after the mainloop (all of this CTA\'s loads have landed)\n#pragma unroll\n    for (int r = 0; r < R; r++) {\n      float v = acc[r];\n#pragma unroll\n      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n      if (lane == 0) sred[kw * RPC + rg * R + r] = v;\n    }\n  }\n  named_bar(1, (NW + 1) * 32);      // consumers + correction warp (the producer warp has exited)\n  for (int r = tid; r < RPC; r += blockDim.x) {\n    float v = scorr[r];\n#pragma unroll\n    for (int q = 0; q < KW; q++) v += sred[q * RPC + r];\n    const int row = cta * RPC + r;\n    if (row < N) {\n#if FMT == 0\n      uint32_t u = __float_as_uint(v);\n      u += 0x7FFFu + ((u >> 16) & 1u);              // round to nearest even (finite values)\n      ((unsigned short*)out)[row] = (unsigned short)(u >> 16);\n#else\n      ((float*)out)[row] = v;\n#endif\n    }\n  }\n  if (threadIdx.x == 0) TS(5);\n}\n'
# ---- M9C: GV (m=1) decode diet: layout-R12 nibbles + virtual base, weights straight to fp32 (no bf16 unpack) ----
_M9C_GV_DECODE = r"""
// M9C C12 decode, 8 weights -> 8 fp32 (= bf16 << 16) for the FMA GEMV.  nib byte j = s(e_j)<<7 | c3(e_{j+4})<<4 |
// s(e_{4+(j-1)%4})<<3 | c3(e_j); bvh / bvl = Bv*0x01010101 & 0xFF00FF00 / 0x00FF00FF (Bv multiple of 8: OR, no ADD).
// 1 SHF + 4 LOP3 + 8 PRMT (the zero bytes of the hi registers become the fp32 low halves).
DEVI void c12_decode8_f32(uint32_t lox, uint32_t loy, uint32_t nb, uint32_t bvh, uint32_t bvl, float* f) {
  uint32_t a, b, c, d, r;
  asm("lop3.b32 %0, %1, 0x00870087, %2, 0xEA;" : "=r"(a) : "r"(nb), "r"(bvl));
  asm("lop3.b32 %0, %1, 0x87008700, %2, 0xEA;" : "=r"(b) : "r"(nb), "r"(bvh));
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(nb));
  asm("lop3.b32 %0, %1, 0x00870087, %2, 0xEA;" : "=r"(c) : "r"(r), "r"(bvl));
  asm("lop3.b32 %0, %1, 0x87008700, %2, 0xEA;" : "=r"(d) : "r"(r), "r"(bvh));
  f[0] = __uint_as_float(__byte_perm(lox, a, 0x4055));
  f[1] = __uint_as_float(__byte_perm(lox, b, 0x5144));
  f[2] = __uint_as_float(__byte_perm(lox, a, 0x6255));
  f[3] = __uint_as_float(__byte_perm(lox, b, 0x7344));
  f[4] = __uint_as_float(__byte_perm(loy, c, 0x4055));
  f[5] = __uint_as_float(__byte_perm(loy, d, 0x5144));
  f[6] = __uint_as_float(__byte_perm(loy, c, 0x6255));
  f[7] = __uint_as_float(__byte_perm(loy, d, 0x7344));
}
"""
_GV_COMMON = _GV_COMMON + _M9C_GV_DECODE
_m9c_sigs = [("const int* __restrict__ esc, int N, int K, uint32_t brep, int pdl TS_PARAM)",
              "const int* __restrict__ esc, int N, int K, uint32_t brep, int pdl, float acc_scale TS_PARAM)"),
             ("const int* __restrict__ esc, int N, int K, uint32_t brep, int pdl)",
              "const int* __restrict__ esc, int N, int K, uint32_t brep, int pdl, float acc_scale)")]
_m9c_old_fma = """        uint32_t w[8];
        c12_decode8(l0, l1, n0, brep, w[0], w[1], w[2], w[3]);
        c12_decode8(l2, l3, n1, brep, w[4], w[5], w[6], w[7]);
        float a = acc[r];
#pragma unroll
        for (int q = 0; q < 8; q++) {
          a = fmaf(__uint_as_float(w[q] << 16), xf[2 * q], a);
          a = fmaf(__uint_as_float(w[q] & 0xFFFF0000u), xf[2 * q + 1], a);
        }
        acc[r] = a;"""
_m9c_new_fma = """        float f[8];
        float a = acc[r];
        c12_decode8_f32(l0, l1, n0, brep & 0xFF00FF00u, brep & 0x00FF00FFu, f);
#pragma unroll
        for (int q = 0; q < 8; q++) a = fmaf(f[q], xf[q], a);
        c12_decode8_f32(l2, l3, n1, brep & 0xFF00FF00u, brep & 0x00FF00FFu, f);
#pragma unroll
        for (int q = 0; q < 8; q++) a = fmaf(f[q], xf[8 + q], a);
        acc[r] = a;"""
_m9c_old_red = """    for (int q = 0; q < KW; q++) v += sred[q * RPC + r];"""
_m9c_new_red = """    for (int q = 0; q < KW; q++) v += sred[q * RPC + r] * acc_scale;   // exact power of 2: same fp32 add sequence"""
for _o, _n in _m9c_sigs:
    if _o in _GV_SRC:
        _GV_SRC = _GV_SRC.replace(_o, _n, 1)
        break
else:
    raise AssertionError("M9C: GV kernel signature anchor not found")
for _o, _n in ((_m9c_old_fma, _m9c_new_fma), (_m9c_old_red, _m9c_new_red)):
    assert _o in _GV_SRC, _o[:60]
    _GV_SRC = _GV_SRC.replace(_o, _n, 1)
_GV_MODS = {}


def _gv_compile(R, RG, KW, ST, FMT, EMAX):
    key = (R, RG, KW, ST, FMT, EMAX)
    if key in _GV_MODS:
        return _GV_MODS[key]
    src = "#define B8_NO_BF16H\n" + _GV_COMMON + (f"\n#define NOMATH 0\n#define R {R}\n#define RG {RG}\n#define KW {KW}\n#define ST {ST}\n"
                        f"#define FMT {FMT}\n#define EMAX {EMAX}\n") + _GV_SRC
    err, prog = _gv_nvrtc.nvrtcCreateProgram(src.encode(), b"gemv.cu", 0, [], [])
    opts = [b"--gpu-architecture=sm_90a", b"-default-device", b"-std=c++17"]    # no headers needed
    res = _gv_nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if int(res[0]) != 0:
        err, n = _gv_nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * n
        _gv_nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("nvrtc: " + log.decode(errors="replace")[-800:])
    err, sz = _gv_nvrtc.nvrtcGetCUBINSize(prog)
    cub = b" " * sz
    _gv_nvrtc.nvrtcGetCUBIN(prog, cub)
    err, mod = _gv_cu.cuModuleLoadData(cub)
    if int(err) != 0:
        raise RuntimeError(f"cuModuleLoadData: {err}")
    err, fn = _gv_cu.cuModuleGetFunction(mod, b"gemv")
    if int(err) != 0:
        raise RuntimeError(f"cuModuleGetFunction: {err}")
    _GV_MODS[key] = (mod, fn)
    return _GV_MODS[key]


def _gv_encode(w, R, RG, KW, FMT, EMAX=64):
    """W [N, K] -> stage-tiled weight stream (+ escape lists for C12).  Returns (wq uint8, esc int32, B) or None."""
    n, k = w.shape
    RPC, TK = RG * R, KW * 512
    assert n % RPC == 0 and k % TK == 0, (n, k, RPC, TK)
    ncta, nst = n // RPC, k // TK
    if FMT == 1:
        wf = w.float().contiguous()
        # [cta, rg, r, st, kw, lane, 16] -> [cta][st][kw][rg][chunk c = r*4+q][lane][4 floats]
        t = wf.view(ncta, RG, R, nst, KW, 32, 4, 4)            # (.., lane, q, 4)
        t = t.permute(0, 3, 4, 1, 2, 6, 5, 7).contiguous()      # cta st kw rg r q lane 4
        return t.view(torch.uint8).view(-1), torch.zeros(1, dtype=torch.int32, device=w.device), 0
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo = bits & 0xFF
    eh = (bits >> 8) & 0x7F
    s = (bits >> 15) & 1
    B = int(eh.max()) - 7
    esc = eh < B
    code = (s << 3) | (eh - B).clamp(min=0)
    # 16 weights per (row, lane): lo bytes in k order; nibbles: byte j of word h = code(e_{8h+j}) | code(e_{8h+j+4}) << 4
    lo_t = lo.view(ncta, RG, R, nst, KW, 32, 16)
    cd = code.view(ncta, RG, R, nst, KW, 32, 2, 8)               # (.., h, e) : e = 8h + e
    # M9C byte j of word h: s(e_j)<<7 | c3(e_{j+4})<<4 | s(e_{4+(j-1)%4})<<3 | c3(e_j)
    c3, sg = cd & 7, cd >> 3
    nb = c3[..., :4] | (c3[..., 4:] << 4) | (sg[..., :4] << 7) | (sg[..., [7, 4, 5, 6]] << 3)   # (.., h, j) bytes
    nb = nb.reshape(ncta, RG, R, nst, KW, 32, 8)
    # per thread byte stream: [r][16 lo bytes] for r < R, then [r][8 nib bytes], padded to WCH*16
    lo_p = lo_t.permute(0, 3, 4, 1, 5, 2, 6).reshape(ncta, nst, KW, RG, 32, R * 16)
    nb_p = nb.permute(0, 3, 4, 1, 5, 2, 6).reshape(ncta, nst, KW, RG, 32, R * 8)
    wch = (R * 24 + 15) // 16
    pad = wch * 16 - R * 24
    parts = [lo_p, nb_p] + ([torch.zeros(ncta, nst, KW, RG, 32, pad, dtype=lo_p.dtype, device=w.device)] if pad else [])
    th = torch.cat(parts, dim=-1)                               # (cta, st, kw, rg, lane, wch*16)
    th = th.view(ncta, nst, KW, RG, 32, wch, 16).permute(0, 1, 2, 3, 5, 4, 6).contiguous()   # chunk-major per warp
    wq = th.to(torch.uint8).view(-1)
    # escapes: exact fp32 delta to what the kernel decodes; per CTA list [count, (r | k << 10, delta) ...]
    dec_bits = (bits & 0x80FF) | ((code & 7) + B) << 8
    w_dec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    ok = (w_dec.view(torch.int32) == w.float().view(torch.int32)) | esc
    if not bool(ok.all()):
        return None
    delta = (w.double() - w_dec.double()).float()
    rr, kk = esc.nonzero(as_tuple=True)
    e = torch.zeros(ncta, 1 + 2 * EMAX, dtype=torch.int32, device=w.device)
    if rr.numel():
        c = rr // RPC
        counts = torch.bincount(c, minlength=ncta)
        if int(counts.max()) > EMAX or RPC > 1024:
            return None
        order = torch.argsort(c, stable=True)
        rr, kk, c = rr[order], kk[order], c[order]
        slot = torch.arange(rr.numel(), device=w.device) - (torch.cumsum(counts, 0) - counts)[c]
        e[:, 0] = counts.to(torch.int32)
        e[c, 1 + 2 * slot] = ((rr % RPC) | (kk << 10)).to(torch.int32)
        e[c, 2 + 2 * slot] = delta[rr, kk].view(torch.int32)
    Bv = (B + 7) // 8 * 8          # M9C virtual base (decode ORs Bv; the kernel scales the sums by 2^(2(B-Bv)))
    if Bv + 7 > 126 or B < 1:
        return None
    return wq, e.view(-1).contiguous(), B, Bv


def _gv_prepare(state, weights, layer, m, cfg):
    """Encode W for this (layer, cfg), compile, set smem.  False -> fall back to the previous table entry."""
    if not _GV or m != 1:
        return False
    R, RG, KW, ST = cfg
    n = 1024 if layer == "unpooler" else weights[layer].shape[0]
    w = weights[layer][:n].contiguous()
    k = w.shape[1]
    fmt = 1 if layer == "router" else 0
    EMAX = 64
    try:
        enc = _gv_encode(w, R, RG, KW, fmt, EMAX)
        if enc is None:
            print(f"gv: {layer} {cfg} not encodable -> fallback", flush=True)
            return False
        if fmt == 1:
            wq, esc, B = enc
            Bv = B
        else:
            wq, esc, B, Bv = enc
        mod, fn = _gv_compile(R, RG, KW, ST, fmt, EMAX)
        nw = RG * KW
        wch = (R * 24 + 15) // 16 if fmt == 0 else R * 4
        sbytes = nw * wch * 512
        smem = 128 + ST * sbytes + k * 2 + 4 * (KW * RG * R + RG * R) + 16 + 8 * (2 * ST + 1) + 64
        if smem > 48 * 1024:
            err, = _gv_cu.cuFuncSetAttribute(fn, _gv_cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
            if int(err) != 0:
                raise RuntimeError(f"smem attribute: {err}")
        state.setdefault("gv", {})[(layer, tuple(cfg))] = (fn, wq, esc, Bv, n, k, n // (RG * R), (nw + 2) * 32, smem, fmt,
                                                         2.0 ** (2 * (B - Bv)))
        return True
    except Exception as e:  # compile / encode problem -> fall back
        print(f"gv: {layer} {cfg} failed: {repr(e)[:200]}", flush=True)
        return False


def _run_gv(cfg, state, layer, x, n):
    fn, wq, esc, B, nn, k, grid, threads, smem, fmt, acc_scale = state["gv"][(layer, tuple(cfg))]
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous()
    out = torch.empty((1, n), dtype=torch.float32 if fmt == 1 else torch.bfloat16, device=x.device)
    vals = [_gv_ctypes.c_uint64(wq.data_ptr()), _gv_ctypes.c_uint64(x.data_ptr()), _gv_ctypes.c_uint64(out.data_ptr()),
            _gv_ctypes.c_uint64(esc.data_ptr()), _gv_ctypes.c_int32(nn), _gv_ctypes.c_int32(k),
            _gv_ctypes.c_uint32((B * 0x01010101) & 0xFFFFFFFF), _gv_ctypes.c_int32(1 if _PDL else 0),
            _gv_ctypes.c_float(acc_scale)]
    arr = (_gv_ctypes.c_void_p * len(vals))(*[_gv_ctypes.addressof(v) for v in vals])
    stream = torch.cuda.current_stream().cuda_stream
    if _PDL:   # programmatic dependent launch (D1 chains): weights prefetched before griddepcontrol.wait, x after
        lc = _gv_cu.CUlaunchConfig()
        lc.gridDimX, lc.gridDimY, lc.gridDimZ = grid, 1, 1
        lc.blockDimX, lc.blockDimY, lc.blockDimZ = threads, 1, 1
        lc.sharedMemBytes = smem
        lc.hStream = stream
        at = _gv_cu.CUlaunchAttribute()
        at.id = _gv_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        lc.attrs = [at]
        lc.numAttrs = 1
        err, = _gv_cu.cuLaunchKernelEx(lc, fn, _gv_ctypes.addressof(arr), 0)
    else:
        err, = _gv_cu.cuLaunchKernel(fn, grid, 1, 1, threads, 1, 1, smem, stream, _gv_ctypes.addressof(arr), 0)
    if int(err) != 0:
        raise RuntimeError(f"gv launch: {err}")
    return out



# ----------------------------------------------------------------------------------------------
# B12: ldg1 (B9) -- m=1 small layers, all loads at kernel entry (b8/ldg1.py)
# ----------------------------------------------------------------------------------------------
_LDG_SRC = r"""
// defines: FMT (0 C12, 1 F32) WPR (warps per row = K/1024) RG (row groups per CTA) R (rows per warp) EPR
#define NW (WPR * RG)
#define RPC (RG * R)
#if FMT == 0
#define NCH 3
#else
#define NCH 8
#endif
extern "C" __global__ void __launch_bounds__(NW * 32)
ldg1(const uint4* __restrict__ wq, const unsigned short* __restrict__ x, void* __restrict__ out,
     const int* __restrict__ esc, int N, uint32_t brep, int pdl)
{
  __shared__ float sred[WPR > 1 ? NW * R : 1];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int rg = warp / WPR, wk = warp % WPR;
  const int row0 = blockIdx.x * RPC + rg * R;
  uint4 c[R][NCH];
#pragma unroll
  for (int r = 0; r < R; r++) {
    const uint4* wp = wq + ((unsigned long long)(row0 + r) * WPR + wk) * (NCH * 32) + lane;
#pragma unroll
    for (int j = 0; j < NCH; j++) c[r][j] = __ldg(wp + j * 32);
  }
  if (pdl) griddep_wait();          // x is the previous kernel's output (no-op without PDL)
  const int k0 = wk * 1024 + lane * 32;
  const uint4* xp = (const uint4*)(x + k0);
  uint4 xv[4];
#pragma unroll
  for (int j = 0; j < 4; j++) xv[j] = __ldg(xp + j);
#if FMT == 0
  float corr = 0.f;
  if (wk == 0 && lane < R * EPR) {
    const int* e = esc + (unsigned long long)(row0 + lane / EPR) * (1 + 2 * EPR) + 1 + 2 * (lane % EPR);
    const int k = __ldg(e);
    const float d = __int_as_float(__ldg(e + 1));
    corr = d * __uint_as_float((uint32_t)__ldg(x + k) << 16);
  }
#endif
  const uint32_t* xw = (const uint32_t*)xv;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    float a = 0.f;
#if FMT == 0
    const uint32_t* cw = (const uint32_t*)c[r];
#pragma unroll
    for (int h = 0; h < 4; h++) {
      uint32_t w0, w1, w2, w3;
      c12_decode8(cw[2 * h], cw[2 * h + 1], cw[8 + h], brep, w0, w1, w2, w3);
      const uint32_t ww[4] = {w0, w1, w2, w3};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const uint32_t xx = xw[4 * h + q];
        a = fmaf(__uint_as_float(ww[q] << 16), __uint_as_float(xx << 16), a);
        a = fmaf(__uint_as_float(ww[q] & 0xFFFF0000u), __uint_as_float(xx & 0xFFFF0000u), a);
      }
    }
#else
    const float* f = (const float*)c[r];
#pragma unroll
    for (int q = 0; q < 16; q++) {
      const uint32_t xx = xw[q];
      a = fmaf(f[2 * q], __uint_as_float(xx << 16), a);
      a = fmaf(f[2 * q + 1], __uint_as_float(xx & 0xFFFF0000u), a);
    }
#endif
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    acc[r] = a;
  }
  if (pdl && tid == 0) griddep_launch();   // every load of this CTA has landed
#if FMT == 0
#pragma unroll
  for (int r = 0; r < R; r++) {
    float cs = (lane / EPR == r) ? corr : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
    if (wk == 0) acc[r] += cs;
  }
#endif
  if (WPR == 1) {
    if (lane < R) {
      float v = acc[0];
#pragma unroll
      for (int r = 1; r < R; r++) if (lane == r) v = acc[r];
      const int row = row0 + lane;
      if (row < N) {
#if FMT == 0
        uint32_t u = __float_as_uint(v); u += 0x7FFFu + ((u >> 16) & 1u);
        ((unsigned short*)out)[row] = (unsigned short)(u >> 16);
#else
        ((float*)out)[row] = v;
#endif
      }
    }
  } else {
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; r++) sred[warp * R + r] = acc[r];
    }
    __syncthreads();
    if (tid < RPC) {
      const int g = tid / R, r = tid % R;
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < WPR; q++) v += sred[(g * WPR + q) * R + r];
      const int row = blockIdx.x * RPC + tid;
      if (row < N) {
#if FMT == 0
        uint32_t u = __float_as_uint(v); u += 0x7FFFu + ((u >> 16) & 1u);
        ((unsigned short*)out)[row] = (unsigned short)(u >> 16);
#else
        ((float*)out)[row] = v;
#endif
      }
    }
  }
}
"""
_LDG_MODS = {}


def _ldg_compile(FMT, WPR, RG, R, EPR):
    key = (FMT, WPR, RG, R, EPR)
    if key in _LDG_MODS:
        return _LDG_MODS[key]
    src = "#define B8_NO_BF16H\n" + _GV_COMMON + (f"\n#define FMT {FMT}\n#define WPR {WPR}\n#define RG {RG}\n#define R {R}\n"
                                                 f"#define EPR {EPR}\n") + _LDG_SRC
    err, prog = _gv_nvrtc.nvrtcCreateProgram(src.encode(), b"ldg1.cu", 0, [], [])
    opts = [b"--gpu-architecture=sm_90a", b"-default-device", b"-std=c++17"]
    res = _gv_nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if int(res[0]) != 0:
        err, n = _gv_nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * n
        _gv_nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("nvrtc: " + log.decode(errors="replace")[-800:])
    err, sz = _gv_nvrtc.nvrtcGetCUBINSize(prog)
    cub = b" " * sz
    _gv_nvrtc.nvrtcGetCUBIN(prog, cub)
    err, mod = _gv_cu.cuModuleLoadData(cub)
    if int(err) != 0:
        raise RuntimeError(f"cuModuleLoadData: {err}")
    err, fn = _gv_cu.cuModuleGetFunction(mod, b"ldg1")
    if int(err) != 0:
        raise RuntimeError(f"cuModuleGetFunction: {err}")
    _LDG_MODS[key] = (mod, fn)
    return _LDG_MODS[key]


def _ldg_encode(w, FMT, EPR=8):
    """W [N, K] -> per-thread contiguous stream [row][warp][chunk][lane][16 B]; C12 escapes per row (EPR slots)."""
    n, k = w.shape
    if k % 1024:
        return None
    wpr = k // 1024
    if FMT == 1:
        wf = w.float().contiguous().view(n, wpr, 32, 8, 4)
        t = wf.permute(0, 1, 3, 2, 4).contiguous()
        return t.view(torch.uint8).view(-1), torch.zeros(1, dtype=torch.int32, device=w.device), 0
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo = bits & 0xFF
    eh = (bits >> 8) & 0x7F
    s = (bits >> 15) & 1
    B = int(eh.max()) - 7
    if B < 0:
        return None
    esc = eh < B
    code = (s << 3) | (eh - B).clamp(min=0)
    lo_t = lo.view(n, wpr, 32, 32)
    cd = code.view(n, wpr, 32, 4, 2, 4)
    nb = (cd[..., 0, :] | (cd[..., 1, :] << 4)).reshape(n, wpr, 32, 16)
    th = torch.cat([lo_t, nb], dim=-1)
    th = th.view(n, wpr, 32, 3, 16).permute(0, 1, 3, 2, 4).contiguous()
    wq = th.to(torch.uint8).view(-1)
    dec_bits = (bits & 0x80FF) | ((code & 7) + B) << 8
    w_dec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    ok = (w_dec.view(torch.int32) == w.float().view(torch.int32)) | esc
    if not bool(ok.all()):
        return None
    delta = (w.double() - w_dec.double()).float()
    rr, kk = esc.nonzero(as_tuple=True)
    e = torch.zeros(n, 1 + 2 * EPR, dtype=torch.int32, device=w.device)
    if rr.numel():
        counts = torch.bincount(rr, minlength=n)
        if int(counts.max()) > EPR:
            return None
        order = torch.argsort(rr, stable=True)
        rr, kk = rr[order], kk[order]
        slot = torch.arange(rr.numel(), device=w.device) - (torch.cumsum(counts, 0) - counts)[rr]
        e[:, 0] = counts.to(torch.int32)
        e[rr, 1 + 2 * slot] = kk.to(torch.int32)
        e[rr, 2 + 2 * slot] = delta[rr, kk].view(torch.int32)
    return wq, e.view(-1).contiguous(), B


def _ldg_prepare(state, weights, layer, m, cfg):
    """Encode + compile the ldg1 kernel for (layer, m=1); False -> fall back to the gv entry of this bucket."""
    if not _GV or m != 1:
        return False
    RG, R = cfg
    n = 1024 if layer == "unpooler" else weights[layer].shape[0]
    w = weights[layer][:n].contiguous()
    k = w.shape[1]
    fmt = 1 if layer == "router" else 0
    EPR = min(8, 32 // R)
    try:
        if n % (RG * R) or k % 1024:
            return False
        enc = _ldg_encode(w, fmt, EPR)
        if enc is None:
            print(f"ldg: {layer} {cfg} not encodable -> fallback", flush=True)
            return False
        wq, esc, B = enc
        mod, fn = _ldg_compile(fmt, k // 1024, RG, R, EPR)
        state.setdefault("ldg", {})[(layer, tuple(cfg))] = (fn, wq, esc, B, n, n // (RG * R), (k // 1024) * RG * 32, fmt)
        return True
    except Exception as e:  # compile / encode problem -> fall back
        print(f"ldg: {layer} {cfg} failed: {repr(e)[:200]}", flush=True)
        return False


def _run_ldg(cfg, state, layer, x, n):
    fn, wq, esc, B, nn, grid, threads, fmt = state["ldg"][(layer, tuple(cfg))]
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous()
    out = torch.empty((1, n), dtype=torch.float32 if fmt == 1 else torch.bfloat16, device=x.device)
    vals = [_gv_ctypes.c_uint64(wq.data_ptr()), _gv_ctypes.c_uint64(x.data_ptr()), _gv_ctypes.c_uint64(out.data_ptr()),
            _gv_ctypes.c_uint64(esc.data_ptr()), _gv_ctypes.c_int32(nn),
            _gv_ctypes.c_uint32((B * 0x01010101) & 0xFFFFFFFF), _gv_ctypes.c_int32(1 if _PDL else 0)]
    arr = (_gv_ctypes.c_void_p * len(vals))(*[_gv_ctypes.addressof(v) for v in vals])
    stream = torch.cuda.current_stream().cuda_stream
    if _PDL:
        lc = _gv_cu.CUlaunchConfig()
        lc.gridDimX, lc.gridDimY, lc.gridDimZ = grid, 1, 1
        lc.blockDimX, lc.blockDimY, lc.blockDimZ = threads, 1, 1
        lc.sharedMemBytes = 0
        lc.hStream = stream
        at = _gv_cu.CUlaunchAttribute()
        at.id = _gv_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        lc.attrs = [at]
        lc.numAttrs = 1
        err, = _gv_cu.cuLaunchKernelEx(lc, fn, _gv_ctypes.addressof(arr), 0)
    else:
        err, = _gv_cu.cuLaunchKernel(fn, grid, 1, 1, threads, 1, 1, 0, stream, _gv_ctypes.addressof(arr), 0)
    if int(err) != 0:
        raise RuntimeError(f"ldg launch: {err}")
    return out


# ----------------------------------------------------------------------------------------------
# B12-R: single-kernel router for 2 <= m <= 32 (impl "rtr"; b12/scripts/apply_router.py)
# ----------------------------------------------------------------------------------------------
_RTR_SRC = r"""
// defines: NT (n8 token tiles), S (k splits = cluster size), WARPS, RH (16-row halves per CTA); K = 8192, N = 256
#define KR 8192
#define NR 256
#define RG (16 * RH)
#define NKC (WARPS / RH)
#define KC (KR / S)
#define KW (KC / NKC)
#define J (KW / 16)
#define TOK (NT * 8)
#define XS (KC + 8)
#define WPART (16 * TOK)
#define PART (RG * TOK)
#define CH (PART / S)
#ifndef XLOAD
#define XLOAD 1
#endif
#ifndef DOMMA
#define DOMMA 1
#endif
DEVI void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
extern "C" __global__ void __launch_bounds__(WARPS * 32) __attribute__((cluster_dims(1, S, 1)))
rtr(const uint4* __restrict__ wq, const unsigned short* __restrict__ x, float* __restrict__ out, int M, int pdl)
{
  extern __shared__ __align__(128) uint8_t smem_raw[];
  unsigned short* sx = (unsigned short*)smem_raw;            // [TOK][XS]
  float* sred = (float*)(sx + TOK * XS);                      // [WARPS][WPART]
  float* srecv = sred + WARPS * WPART;                        // [S][CH]
  uint64_t* bars = (uint64_t*)(srecv + PART);                 // [0] x landed, [1] remote partials landed
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = blockIdx.x, s = blockIdx.y;
  const int rh = warp % RH, kc = warp / RH;
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int mm = M < TOK ? M : TOK;
  // 1. barriers; without PDL the x slice is requested FIRST (it gates every MMA), then the W fragments
  if (tid == 0) {
    mbar_init(smem_u32(&bars[0]), 1);
    mbar_init(smem_u32(&bars[1]), 1);
    fence_barrier_init();
    if (S > 1) mbar_expect_tx(smem_u32(&bars[1]), (S - 1) * CH * 4);
    if (!pdl) {
      mbar_expect_tx(smem_u32(&bars[0]), XLOAD ? mm * KC * 2 : 0);
      for (int t = 0; t < (XLOAD ? mm : 0); t++)
        bulk_g2s(smem_u32(sx + t * XS), x + (unsigned long long)t * KR + s * KC, KC * 2, smem_u32(&bars[0]));
    }
  }
  // 2. this CTA's W hi/lo fragments -> registers, all issued at entry
  const uint4* wp = wq + (((unsigned long long)(g * S + s) * WARPS + warp) * (2 * J)) * 32 + lane;
  uint4 wf[2 * J];
#pragma unroll
  for (int c = 0; c < 2 * J; c++) wf[c] = __ldg(wp + c * 32);
  for (int i = mm * (KC / 8) + tid; i < TOK * (KC / 8); i += WARPS * 32) {       // zero the padded token rows
    const int t = i / (KC / 8), c = i % (KC / 8);
    uint4 z; z.x = 0u; z.y = 0u; z.z = 0u; z.w = 0u;
    *(uint4*)(sx + t * XS + c * 8) = z;
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (pdl) {
    griddep_wait();                                           // x is the previous kernel's output
    if (tid == 0) {
      mbar_expect_tx(smem_u32(&bars[0]), XLOAD ? mm * KC * 2 : 0);
      for (int t = 0; t < (XLOAD ? mm : 0); t++)
        bulk_g2s(smem_u32(sx + t * XS), x + (unsigned long long)t * KR + s * KC, KC * 2, smem_u32(&bars[0]));
    }
  }
  mbar_wait(smem_u32(&bars[0]), 0);
  // 2. MMA: A = W rows (hi, lo), B = x^T from smem
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f; }
  const int lr = lane & 7, lh = (lane >> 3) & 1, lq = (lane >> 4) & 1;
#pragma unroll
  for (int j = 0; j < J; j++) {
    const int k0 = kc * KW + j * 16;
#pragma unroll
    for (int nt = 0; nt < NT; nt += 2) {
      uint32_t b0, b1, b2 = 0u, b3 = 0u;
      if (nt + 1 < NT) {
        const uint32_t addr = smem_u32(sx + ((nt + lq) * 8 + lr) * XS + k0 + lh * 8);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
      } else {
        const uint32_t addr = smem_u32(sx + (nt * 8 + lr) * XS + k0 + lh * 8);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
      }
      const uint4 h = wf[2 * j], l = wf[2 * j + 1];
      if (!DOMMA) { acc[nt][0] += __uint_as_float(h.x ^ l.y ^ b0 ^ b3); continue; }
      mma_bf16(acc[nt], h.x, h.y, h.z, h.w, b0, b1);
      mma_bf16(acc[nt], l.x, l.y, l.z, l.w, b0, b1);
      if (nt + 1 < NT) {
        mma_bf16(acc[nt + 1], h.x, h.y, h.z, h.w, b2, b3);
        mma_bf16(acc[nt + 1], l.x, l.y, l.z, l.w, b2, b3);
      }
    }
  }
  if (pdl && tid == 0) griddep_launch();
  // 3. warps -> smem, fixed-order sum
  {
    const int r0 = lane >> 2;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int c0 = nt * 8 + (lane & 3) * 2;
      float* d = sred + warp * WPART;
      d[r0 * TOK + c0] = acc[nt][0];
      d[r0 * TOK + c0 + 1] = acc[nt][1];
      d[(r0 + 8) * TOK + c0] = acc[nt][2];
      d[(r0 + 8) * TOK + c0 + 1] = acc[nt][3];
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every CTA's barriers are initialised
  // 4. reduce-scatter over the cluster: CTA o owns elements [o*CH, (o+1)*CH); 16-B st.async pushes, fixed-order sums
  for (int e = tid * 4; e < PART; e += WARPS * 32 * 4) {
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    const int erh = e / WPART, el0 = e % WPART;
#pragma unroll
    for (int w = 0; w < NKC; w++) {
      const float* q = sred + (w * RH + erh) * WPART + el0;
      v0 += q[0]; v1 += q[1]; v2 += q[2]; v3 += q[3];
    }
    const int o = e / CH, el = e % CH;
    float* d = srecv + rank * CH + el;
    if (o == (int)rank) {
      d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
    } else {
      const uint32_t la = smem_u32(d), lb = smem_u32(&bars[1]);
      asm volatile("{\n .reg .b32 ra, rb;\n mapa.shared::cluster.u32 ra, %0, %6;\n mapa.shared::cluster.u32 rb, %1, %6;\n"
                   " st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [ra], {%2, %3, %4, %5}, [rb];\n}"
                   :: "r"(la), "r"(lb), "f"(v0), "f"(v1), "f"(v2), "f"(v3), "r"(o) : "memory");
    }
  }
  if (S > 1) mbar_wait(smem_u32(&bars[1]), 0);
  __syncthreads();
  for (int el = tid; el < CH; el += WARPS * 32) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < S; q++) v += srecv[q * CH + el];
    const int e = rank * CH + el, row = e / TOK, t = e % TOK;
    if (t < M) out[(unsigned long long)t * NR + g * RG + row] = v;
  }
}
"""
_RTR_MODS = {}
_RTR_DEV_DEFS = ""   # dev only (skeleton variants); empty in a submission


def _rtr_compile(NT, S, WARPS, RH=1):
    key = (NT, S, WARPS, RH, _RTR_DEV_DEFS)
    if key in _RTR_MODS:
        return _RTR_MODS[key]
    src = "#define B8_NO_BF16H\n" + _GV_COMMON + f"\n#define NT {NT}\n#define S {S}\n#define WARPS {WARPS}\n#define RH {RH}\n" + _RTR_DEV_DEFS + _RTR_SRC
    err, prog = _gv_nvrtc.nvrtcCreateProgram(src.encode(), b"rtr.cu", 0, [], [])
    opts = [b"--gpu-architecture=sm_90a", b"-default-device", b"-std=c++17"]
    res = _gv_nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if int(res[0]) != 0:
        err, n = _gv_nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * n
        _gv_nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("nvrtc: " + log.decode(errors="replace")[-800:])
    err, sz = _gv_nvrtc.nvrtcGetCUBINSize(prog)
    cub = b" " * sz
    _gv_nvrtc.nvrtcGetCUBIN(prog, cub)
    err, mod = _gv_cu.cuModuleLoadData(cub)
    if int(err) != 0:
        raise RuntimeError(f"cuModuleLoadData: {err}")
    err, fn = _gv_cu.cuModuleGetFunction(mod, b"rtr")
    if int(err) != 0:
        raise RuntimeError(f"cuModuleGetFunction: {err}")
    _RTR_MODS[key] = (mod, fn)
    return _RTR_MODS[key]


def _rtr_encode(hi, lo, S, WARPS, RH=1):
    """hi/lo [256, 8192] bf16 -> [g][s][warp = kc*RH + rh][j][hl][lane][8 x bf16] in mma.sync m16n8k16 A-fragment order
    (CTA g = rows 16*RH*g.., row half rh, k-chunk kc): lane l, k16 block kb: R0 = (r0, c), (r0, c+1); R1 = (r0+8, c),
    (r0+8, c+1); R2 = (r0, c+8), (r0, c+9); R3 = (r0+8, c+8), (r0+8, c+9) with r0 = l // 4, c = 16 kb + 2 (l % 4)."""
    n, k = hi.shape
    G2, NKB, NKC = n // (16 * RH), k // 16, WARPS // RH
    J = k // S // NKC // 16
    lane = torch.arange(32, device=hi.device)
    r0, cc = lane // 4, (lane % 4) * 2
    rows = torch.stack([r0, r0, r0 + 8, r0 + 8, r0, r0, r0 + 8, r0 + 8], dim=1)            # [32, 8]
    cols = torch.stack([cc, cc + 1, cc, cc + 1, cc + 8, cc + 9, cc + 8, cc + 9], dim=1)    # [32, 8]
    outs = []
    for w_ in (hi, lo):
        t = w_.contiguous().view(torch.int16).view(G2, RH, 16, NKB, 16)                    # [g, rh, r, kb, kk]
        f = t[:, :, rows, :, cols]                                                          # [32, 8, g, rh, kb]
        f = f.permute(2, 4, 3, 0, 1).reshape(G2, S, NKC, J, RH, 32, 8)                      # kb = (s, kc, j)
        outs.append(f.permute(0, 1, 2, 4, 3, 5, 6))                                         # [g, s, kc, rh, j, lane, 8]
    both = torch.stack(outs, dim=5)                                                         # [g, s, kc, rh, j, hl, lane, 8]
    return both.contiguous().view(torch.uint8).view(-1)


def _rtr_prepare(state, weights, layer, m, cfg):
    if not _GV or layer != "router" or m < 2:
        return False
    NT, S, WARPS = cfg[:3]
    RH = cfg[3] if len(cfg) > 3 else 1
    try:
        if WARPS % RH or 8192 % (S * (WARPS // RH) * 16) or m > NT * 8:
            return False
        r = weights["router"].float()
        hi = r.to(torch.bfloat16)
        lo = (r - hi.float()).to(torch.bfloat16)
        key = ("rtr_wq", S, WARPS, RH)
        if key not in state:
            state[key] = _rtr_encode(hi, lo, S, WARPS, RH)
        mod, fn = _rtr_compile(NT, S, WARPS, RH)
        kc = 8192 // S
        smem = NT * 8 * (kc + 8) * 2 + WARPS * 16 * NT * 8 * 4 + 16 * RH * NT * 8 * 4 + 16 + 128
        if smem > 48 * 1024:
            err, = _gv_cu.cuFuncSetAttribute(fn, _gv_cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
            if int(err) != 0:
                raise RuntimeError(f"smem attribute: {err}")
        state.setdefault("rtr", {})[tuple(cfg)] = (fn, state[key], 256 // (16 * RH), S, WARPS * 32, smem)
        return True
    except Exception as e:  # compile / encode problem -> fall back
        print(f"rtr: {cfg} failed: {repr(e)[:200]}", flush=True)
        return False


def _run_rtr(cfg, state, layer, x, n):
    fn, wq, G, S, threads, smem = state["rtr"][tuple(cfg)]
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous()
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    vals = [_gv_ctypes.c_uint64(wq.data_ptr()), _gv_ctypes.c_uint64(x.data_ptr()), _gv_ctypes.c_uint64(out.data_ptr()),
            _gv_ctypes.c_int32(m), _gv_ctypes.c_int32(1 if _PDL else 0)]
    arr = (_gv_ctypes.c_void_p * len(vals))(*[_gv_ctypes.addressof(v) for v in vals])
    stream = torch.cuda.current_stream().cuda_stream
    if _PDL:
        lc = _gv_cu.CUlaunchConfig()
        lc.gridDimX, lc.gridDimY, lc.gridDimZ = G, S, 1
        lc.blockDimX, lc.blockDimY, lc.blockDimZ = threads, 1, 1
        lc.sharedMemBytes = smem
        lc.hStream = stream
        at = _gv_cu.CUlaunchAttribute()
        at.id = _gv_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        lc.attrs = [at]
        lc.numAttrs = 1
        err, = _gv_cu.cuLaunchKernelEx(lc, fn, _gv_ctypes.addressof(arr), 0)
    else:
        err, = _gv_cu.cuLaunchKernel(fn, G, S, 1, threads, 1, 1, smem, stream, _gv_ctypes.addressof(arr), 0)
    if int(err) != 0:
        raise RuntimeError(f"rtr launch: {err}")
    return out

# ----------------------------------------------------------------------------------------------
# C12 host side: lossless 12-bit encoding (built once in prepare(), untimed)
# ----------------------------------------------------------------------------------------------
def _c12_frag_map(device):
    """RS-wgmma m64nNk16 A fragment: thread t holds rows r0, r0+8 and cols {2c, 2c+1, 2c+8, 2c+9}."""
    t = torch.arange(128, device=device)
    r0 = 16 * (t // 32) + (t % 32) // 4
    c = t % 4
    rows = torch.stack([r0, r0, r0 + 8, r0 + 8, r0, r0, r0 + 8, r0 + 8], 1)
    cols = torch.stack([2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c + 8, 2 * c + 9, 2 * c + 8, 2 * c + 9], 1)
    return rows, cols


def _c12_encode(w, TK, EK=16):
    """bf16 [N, K] -> (lo plane, nib plane, B, escape chunks) or None if not encodable (falls back to bf16).

    lossless: every weight is recovered bit-exactly from (lo, nib, B) or, outside the exponent window,
    from its escape slot (exact fp32 delta to what the kernel decodes)."""
    n, k = w.shape
    if n % 64 or k % TK or TK % 64:
        return None
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo = bits & 0xFF
    eh = (bits >> 8) & 0x7F
    s = (bits >> 15) & 1
    B = int(eh.max()) - 7
    if B < 0:
        return None
    esc = eh < B
    code = (s << 3) | (eh - B).clamp(min=0)
    # round-trip check of the non-escaped weights
    dec = ((s << 15) | ((code & 7) + B) << 8 | lo)
    if not bool(((dec == bits) | esc).all()):
        return None
    r_idx, k_idx = _c12_frag_map(w.device)
    nrt, nkt, nkb = n // 64, k // TK, TK // 16
    rows = torch.arange(nrt, device=w.device)[:, None, None, None, None] * 64 + r_idx[None, None, None]
    cols = (torch.arange(nkt, device=w.device)[None, :, None, None, None] * TK
            + torch.arange(nkb, device=w.device)[None, None, :, None, None] * 16 + k_idx[None, None, None])
    rows, cols = torch.broadcast_tensors(rows, cols)
    lo_g, cd_g = lo[rows, cols], code[rows, cols]
    lo_p = lo_g.view(nrt, nkt, nkb // 2, 2, 128, 8).permute(0, 1, 2, 4, 3, 5).contiguous()
    # M9C nibble byte j: s(e_j)<<7 | c3(e_{j+4})<<4 | s(e_{4+(j-1)%4})<<3 | c3(e_j)   (decode8: 1 LOP3 + rotr 4)
    c3, sg = cd_g & 7, cd_g >> 3
    nb = c3[..., :4] | (c3[..., 4:] << 4) | (sg[..., :4] << 7) | (sg[..., [7, 4, 5, 6]] << 3)
    nb_p = nb.view(nrt, nkt, nkb // 4, 4, 128, 4).permute(0, 1, 2, 4, 3, 5).contiguous()
    lo_perm = lo_p.to(torch.uint8).view(-1).view(torch.int32).view(-1, 64).contiguous()
    nib_perm = nb_p.to(torch.uint8).view(-1).view(torch.int32).view(-1, 64).contiguous()
    # escape chunks: per (row tile, k tile): word 0 = count, slot s>=1 at (2s, 2s+1) = (r | k_local << 6, delta)
    dec_bits = (bits & 0x80FF) | (B << 8)
    w_dec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    delta = (w.double() - w_dec.double()).float()
    ec = torch.zeros(nrt * nkt, 2 * EK, dtype=torch.int32, device=w.device)
    rr, kk = esc.nonzero(as_tuple=True)
    if rr.numel():
        chunk = (rr // 64) * nkt + kk // TK
        counts = torch.bincount(chunk, minlength=ec.shape[0])
        if int(counts.max()) > EK - 1:
            return None
        order = torch.argsort(chunk, stable=True)
        rr, kk, chunk = rr[order], kk[order], chunk[order]
        slot = torch.arange(rr.numel(), device=w.device) - (torch.cumsum(counts, 0) - counts)[chunk]
        dv = delta[rr, kk]
        if not bool((dv != 0).all()):
            return None
        ec[:, 0] = counts.to(torch.int32)
        ec[chunk, 2 * slot + 2] = ((rr % 64) | ((kk % TK) << 6)).to(torch.int32)
        ec[chunk, 2 * slot + 3] = dv.view(torch.int32)
    Bv = (B + 7) // 8 * 8          # M9C virtual base: hi byte = (nib & 0x87) | Bv (OR); result scaled by 2^(2(Bv-B))
    if Bv + 7 > 126:
        return None
    return lo_perm, nib_perm, B, ec, Bv


# ----------------------------------------------------------------------------------------------
# R-BF16 GV2 (m=1): pipelined-LDG GEMV, no TMA / tensormap / cluster / mbarrier / producer warp
# (muse_bf16_proj/research/rbf16/gv2.py; H200 RB1 E1032)
# ----------------------------------------------------------------------------------------------
_GV2_SRC = r"""
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#define DEVI __device__ __forceinline__
// defines: NW R WPR NST D KTOT EPR LDH (0: nc.L1::no_allocate, 1: + L2::256B, 2: plain nc)
#define RG (NW / WPR)
#define RPC (RG * R)
#define CPS (3 * R)
#define SL (D + 1)
#define STEP (NW * CPS * 32)                 // uint4 per CTA step
#define XU4 (KTOT / 8)                       // x in uint4
#define XPT ((XU4 + NW * 32 - 1) / (NW * 32))

DEVI uint4 ldw(const uint4* p) {
  uint4 v;
#if LDH == 0
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#elif LDH == 1
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
  return v;
}
DEVI uint4 ldx(const uint4* p) {   // x: plain coherent load (in-layer x is the previous kernel's output, C78)
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI int ldi(const int* p) { int v; asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }

// M9C C12 decode (b12g): 8 weights -> 8 fp32 (bf16 bits << 16) with the virtual base Bv (OR, no ADD).
DEVI void dec8(uint32_t lox, uint32_t loy, uint32_t nb, uint32_t bvh, uint32_t bvl, float* f) {
  uint32_t a, b, c, d, r;
  asm("lop3.b32 %0, %1, 0x00870087, %2, 0xEA;" : "=r"(a) : "r"(nb), "r"(bvl));
  asm("lop3.b32 %0, %1, 0x87008700, %2, 0xEA;" : "=r"(b) : "r"(nb), "r"(bvh));
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(nb));
  asm("lop3.b32 %0, %1, 0x00870087, %2, 0xEA;" : "=r"(c) : "r"(r), "r"(bvl));
  asm("lop3.b32 %0, %1, 0x87008700, %2, 0xEA;" : "=r"(d) : "r"(r), "r"(bvh));
  f[0] = __uint_as_float(__byte_perm(lox, a, 0x4055));
  f[1] = __uint_as_float(__byte_perm(lox, b, 0x5144));
  f[2] = __uint_as_float(__byte_perm(lox, a, 0x6255));
  f[3] = __uint_as_float(__byte_perm(lox, b, 0x7344));
  f[4] = __uint_as_float(__byte_perm(loy, c, 0x4055));
  f[5] = __uint_as_float(__byte_perm(loy, d, 0x5144));
  f[6] = __uint_as_float(__byte_perm(loy, c, 0x6255));
  f[7] = __uint_as_float(__byte_perm(loy, d, 0x7344));
}

#ifndef PATH
#define PATH 0          // 0: register ring (LDG.128 -> registers), 1: per-warp cp.async smem ring (LDGSTS, wait_group)
#endif
#ifndef MODE
#define MODE 0          // 0 full; 1 empty body; 2 stream only (no decode / FMA: loads folded by XOR)
#endif
DEVI void cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEVI void cpa_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

#ifndef MINB
#define MINB 1
#endif
#ifndef TRIG0
#define TRIG0 0
#endif
#ifndef TS
#define TS 0
#endif
extern "C" __global__ void __launch_bounds__(NW * 32, MINB)
gv2(const uint4* __restrict__ wq, const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
    const int* __restrict__ esc, float acc_scale, uint32_t bvh, uint32_t bvl, int pdl
#if TS
    , unsigned long long* __restrict__ ts
#endif
    )
{
#if TS
  if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); ts[blockIdx.x * 4] = t_;
    uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); ts[blockIdx.x * 4 + 3] = sm_; }
#endif
#if MODE == 1
  return;
#endif
#if PATH == 1
  extern __shared__ __align__(128) uint8_t dsm[];
  uint16_t* sx = (uint16_t*)dsm;                                  // KTOT bf16
  uint4* ring = (uint4*)(dsm + KTOT * 2);                          // [warp][SL][CPS][32] uint4
#else
  __shared__ __align__(16) uint16_t sx[KTOT];
#endif
  __shared__ float sred[WPR > 1 ? NW * R : 1];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = warp / WPR, wk = warp % WPR;
  const int row0 = blockIdx.x * RPC + g * R;
  const uint4* wp = wq + (unsigned long long)blockIdx.x * NST * STEP + warp * CPS * 32 + lane;
#if TRIG0
  if (pdl && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // decode qkv: dependents launch at entry
#endif
#if PATH == 1
  uint4* myring = ring + warp * (SL * CPS * 32) + lane;
  const uint32_t ring_s = smem_u32(myring);
#define ISSUE(st) do { _Pragma("unroll") for (int c_ = 0; c_ < CPS; c_++)                                   \
      cpa16(ring_s + (((st) % SL) * CPS + c_) * 512, wp + (st) * STEP + c_ * 32); } while (0)
#else
  uint4 buf[SL][CPS];
#define ISSUE(st) do { _Pragma("unroll") for (int c_ = 0; c_ < CPS; c_++)                                   \
      buf[(st) % SL][c_] = ldw(wp + (st) * STEP + c_ * 32); } while (0)
#endif

  // (1) weights do not depend on the previous kernel: under PDL the first D steps go before griddepcontrol.wait
  if (pdl) {
#pragma unroll
    for (int s = 0; s < D; s++) {
      ISSUE(s);
#if PATH == 1
      cpa_commit();
#endif
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  // (2) x first (without PDL it sits ahead of every weight request in the DRAM queues)
  uint4 xv[XPT];
#pragma unroll
  for (int i = 0; i < XPT; i++) {
    const int j = tid + i * NW * 32;
    if (j < XU4) xv[i] = ldx((const uint4*)x + j);
  }
  if (!pdl) {
#pragma unroll
    for (int s = 0; s < D; s++) {
      ISSUE(s);
#if PATH == 1
      cpa_commit();
#endif
    }
  }
  // (3) escape slots of this warp's rows (first K-warp of the row group only): lanes r * EPR + e
  int ek = 0, ed = 0;
  const bool has_esc = (wk == 0) && (lane < R * EPR);
  if (has_esc) {
    const int* e = esc + (unsigned long long)(row0 + lane / EPR) * (2 * EPR) + 2 * (lane % EPR);
    ek = ldi(e);
    ed = ldi(e + 1);
  }
  // (4) x -> smem
#pragma unroll
  for (int i = 0; i < XPT; i++) {
    const int j = tid + i * NW * 32;
    if (j < XU4) ((uint4*)sx)[j] = xv[i];
  }
  __syncthreads();
#if TS
  if (tid == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); ts[blockIdx.x * 4 + 1] = t_; }
#endif

  float acc[R][2];
#pragma unroll
  for (int r = 0; r < R; r++) { acc[r][0] = 0.f; acc[r][1] = 0.f; }
  // (5) stream
#pragma unroll
  for (int s = 0; s < NST; s++) {
    if (s + D < NST) ISSUE(s + D);
    uint4 c[CPS];
#if PATH == 1
    cpa_commit();                 // one group per step (empty past the end) keeps the wait count uniform
    cpa_wait<D>();                // step s landed (this lane's own chunks: no cross-lane sync needed)
#pragma unroll
    for (int cc = 0; cc < CPS; cc++) c[cc] = myring[((s % SL) * CPS + cc) * 32];
#else
#pragma unroll
    for (int cc = 0; cc < CPS; cc++) c[cc] = buf[s % SL][cc];
#endif
#if MODE == 2
#pragma unroll
    for (int cc = 0; cc < CPS; cc++) acc[0][0] += __uint_as_float((c[cc].x ^ c[cc].y ^ c[cc].z ^ c[cc].w) & 0x3F800000u);
    continue;
#endif
#if MODE == 4
    {
      uint32_t fx = 0u;
#pragma unroll
      for (int q = 0; q < 4; q++) {
#pragma unroll
        for (int r = 0; r < R; r++) {
          const uint4 L = c[3 * r + (q >> 1)];
          const uint32_t lox = (q & 1) ? L.z : L.x, loy = (q & 1) ? L.w : L.y;
          const uint4 Nb = c[3 * r + 2];
          const uint32_t nb = q == 0 ? Nb.x : q == 1 ? Nb.y : q == 2 ? Nb.z : Nb.w;
          float f[8];
          dec8(lox, loy, nb, bvh, bvl, f);
          fx ^= __float_as_uint(f[0]) ^ __float_as_uint(f[1]) ^ __float_as_uint(f[2]) ^ __float_as_uint(f[3])
              ^ __float_as_uint(f[4]) ^ __float_as_uint(f[5]) ^ __float_as_uint(f[6]) ^ __float_as_uint(f[7]);
        }
      }
      acc[0][0] += __uint_as_float(fx & 0x3F800000u);
      continue;
    }
#endif
    const int kb = (wk * NST + s) * 1024 + lane * 8;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint4 xr = *(const uint4*)&sx[kb + 256 * q];
      float xf[8];
      xf[0] = __uint_as_float(xr.x << 16); xf[1] = __uint_as_float(xr.x & 0xFFFF0000u);
      xf[2] = __uint_as_float(xr.y << 16); xf[3] = __uint_as_float(xr.y & 0xFFFF0000u);
      xf[4] = __uint_as_float(xr.z << 16); xf[5] = __uint_as_float(xr.z & 0xFFFF0000u);
      xf[6] = __uint_as_float(xr.w << 16); xf[7] = __uint_as_float(xr.w & 0xFFFF0000u);
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint4 L = c[3 * r + (q >> 1)];
        const uint32_t lox = (q & 1) ? L.z : L.x, loy = (q & 1) ? L.w : L.y;
        const uint4 Nb = c[3 * r + 2];
        const uint32_t nb = q == 0 ? Nb.x : q == 1 ? Nb.y : q == 2 ? Nb.z : Nb.w;
        float f[8];
        dec8(lox, loy, nb, bvh, bvl, f);
        float a = acc[r][q & 1];
#pragma unroll
        for (int e = 0; e < 8; e++) a = fmaf(f[e], xf[e], a);
        acc[r][q & 1] = a;
      }
    }
  }
#if TS
  if (lane == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); atomicMax(&ts[blockIdx.x * 4 + 2], t_); }
#endif
  if (pdl && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // (6) escapes (exact deltas against the true-base decode; pre-divided by acc_scale, a power of 2)
  float corr = 0.f;
  if (has_esc) corr = __int_as_float(ed) * __uint_as_float((uint32_t)sx[ek] << 16) / acc_scale;
  float v[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    float a = acc[r][0] + acc[r][1] + ((lane / EPR == r) ? corr : 0.f);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    v[r] = a;
  }
  if (WPR == 1) {
    if (lane < R) {
      float a = v[0];
#pragma unroll
      for (int r = 1; r < R; r++) if (lane == r) a = v[r];
      uint32_t u = __float_as_uint(a * acc_scale);
      u += 0x7FFFu + ((u >> 16) & 1u);
      out[row0 + lane] = (uint16_t)(u >> 16);
    }
  } else {
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; r++) sred[warp * R + r] = v[r];
    }
    __syncthreads();
    if (tid < RPC) {
      const int gg = tid / R, r = tid % R;
      float a = 0.f;
#pragma unroll
      for (int q = 0; q < WPR; q++) a += sred[(gg * WPR + q) * R + r];
      uint32_t u = __float_as_uint(a * acc_scale);
      u += 0x7FFFu + ((u >> 16) & 1u);
      out[blockIdx.x * RPC + tid] = (uint16_t)(u >> 16);
    }
  }
}
"""

def _gv2_encode(w, NW, R, WPR, EPR=8):
    """W [N, K] bf16 -> (wq uint8 stream, esc int32 [N][2 EPR], Bv, acc_scale, ncta) or None if not encodable.
    Stream layout [cta][s][warp][c][lane][16 B]; warp = g * WPR + wk covers rows g R .. g R + R - 1 and K steps
    wk NST .. wk NST + NST - 1 (NST = K / 1024 / WPR)."""
    n, k = w.shape
    if k % (1024 * WPR):
        return None
    RG = NW // WPR
    RPC = RG * R
    if n % RPC:
        return None
    ncta = n // RPC
    nst = k // 1024 // WPR
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo = bits & 0xFF
    eh = (bits >> 8) & 0x7F
    s = (bits >> 15) & 1
    B = int(eh.max()) - 7
    if B < 1:
        return None
    esc = eh < B
    code = (s << 3) | (eh - B).clamp(min=0)
    c3, sg = code & 7, code >> 3
    # per 8 consecutive K: M9C nibble byte j = s(e_j)<<7 | c3(e_{j+4})<<4 | s(e_{4+(j-1)%4})<<3 | c3(e_j)
    c3g = c3.view(n, k // 8, 8)
    sgg = sg.view(n, k // 8, 8)
    nb = c3g[..., :4] | (c3g[..., 4:] << 4) | (sgg[..., :4] << 7) | (sgg[..., [7, 4, 5, 6]] << 3)  # (n, k/8, 4)
    log8 = lo.view(n, k // 8, 8)
    # index the 8-groups: K = step*1024 + q*256 + lane*8 + e  ->  group index = step*128 + q*32 + lane
    S = k // 1024
    log8 = log8.view(n, S, 4, 32, 8)        # (n, step, q, lane, 8)
    nbg = nb.view(n, S, 4, 32, 4)           # (n, step, q, lane, 4)
    # per (row, step, lane): chunk0 = lo q0 | lo q1 (16 B), chunk1 = lo q2 | lo q3, chunk2 = nib q0..q3 (16 B)
    ch0 = torch.cat([log8[:, :, 0], log8[:, :, 1]], dim=-1)        # (n, S, 32, 16)
    ch1 = torch.cat([log8[:, :, 2], log8[:, :, 3]], dim=-1)
    ch2 = nbg.permute(0, 1, 3, 2, 4).reshape(n, S, 32, 16)          # (n, S, lane, q*4)
    rowch = torch.stack([ch0, ch1, ch2], dim=2)                     # (n, S, 3, 32, 16)
    # rows -> (cta, g, r); steps -> (wk, s)
    t = rowch.view(ncta, RG, R, WPR, nst, 3, 32, 16)               # (cta, g, r, wk, s, c3, lane, 16)
    t = t.permute(0, 4, 1, 3, 2, 5, 6, 7).contiguous()             # (cta, s, g, wk, r, c3, lane, 16)
    wq = t.to(torch.uint8).view(-1)
    # losslessness check of the non-escape weights against the true-base decode
    dec_bits = (bits & 0x80FF) | ((code & 7) + B) << 8
    w_dec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    ok = (w_dec.view(torch.int32) == w.float().view(torch.int32)) | esc
    if not bool(ok.all()):
        return None
    delta = (w.double() - w_dec.double()).float()
    rr, kk = esc.nonzero(as_tuple=True)
    e = torch.zeros(n, 2 * EPR, dtype=torch.int32, device=w.device)
    if rr.numel():
        counts = torch.bincount(rr, minlength=n)
        if int(counts.max()) > EPR:
            return None
        order = torch.argsort(rr, stable=True)
        rr, kk = rr[order], kk[order]
        slot = torch.arange(rr.numel(), device=w.device) - (torch.cumsum(counts, 0) - counts)[rr]
        e[rr, 2 * slot] = kk.to(torch.int32)
        e[rr, 2 * slot + 1] = delta[rr, kk].view(torch.int32)
    Bv = (B + 7) // 8 * 8
    if Bv + 7 > 126:
        return None
    return wq, e.view(-1).contiguous(), Bv, 2.0 ** (2 * (B - Bv)), ncta




_GV2_TABLE = {'qkv_gate': {'NW': 18, 'R': 1, 'WPR': 1, 'D': 1, 'PATH': 1}, 'pooler': {'NW': 32, 'R': 1, 'WPR': 1, 'D': 1, 'PATH': 0}, 'unpooler': {'NW': 8, 'R': 1, 'WPR': 1, 'D': 4, 'PATH': 1}}
_GV2_MODS = {}


def _gv2_compile(cfg):
    key = tuple(sorted(cfg.items()))
    if key in _GV2_MODS:
        return _GV2_MODS[key]
    srcx = "".join(f"#define {k_} {v_}\n" for k_, v_ in cfg.items()) + _GV2_SRC
    err, prog = _gv_nvrtc.nvrtcCreateProgram(srcx.encode(), b"gv2.cu", 0, [], [])
    opts = [b"--gpu-architecture=sm_90a", b"-default-device", b"-std=c++17"]
    res = _gv_nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    err, nlog = _gv_nvrtc.nvrtcGetProgramLogSize(prog)
    logb = bytearray(max(int(nlog), 1))       # writable buffer (never the b' ' singleton, C155)
    _gv_nvrtc.nvrtcGetProgramLog(prog, logb)
    if int(res[0]) != 0:
        raise RuntimeError("nvrtc: " + bytes(logb).decode(errors="replace")[-600:])
    err, sz = _gv_nvrtc.nvrtcGetCUBINSize(prog)
    cub = bytearray(int(sz))
    _gv_nvrtc.nvrtcGetCUBIN(prog, cub)
    err, mod = _gv_cu.cuModuleLoadData(bytes(cub))
    if int(err) != 0:
        raise RuntimeError(f"cuModuleLoadData: {err}")
    err, fn = _gv_cu.cuModuleGetFunction(mod, b"gv2")
    if int(err) != 0:
        raise RuntimeError(f"cuModuleGetFunction: {err}")
    _GV2_MODS[key] = (mod, fn)
    return _GV2_MODS[key]


def _gv2_prepare(state, weights, layer, c):
    n = 1024 if layer == "unpooler" else weights[layer].shape[0]
    w = weights[layer][:n].contiguous()
    k = w.shape[1]
    e = _gv2_encode(w, c["NW"], c["R"], c["WPR"])
    if e is None:
        return False
    wq, esc, Bv, acc_scale, ncta = e
    nst = k // 1024 // c["WPR"]
    D = min(c["D"], nst)
    cfg = dict(NW=c["NW"], R=c["R"], WPR=c["WPR"], NST=nst, D=D, KTOT=k, EPR=8, LDH=0, PATH=c.get("PATH", 0), MODE=0)
    mod, fn = _gv2_compile(cfg)
    smem = (k * 2 + c["NW"] * (D + 1) * 3 * c["R"] * 512) if c.get("PATH", 0) == 1 else 0
    if smem > 232448 - 1024:
        return False
    if smem > 48 * 1024:
        err, = _gv_cu.cuFuncSetAttribute(fn, _gv_cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
        if int(err) != 0:
            return False
    bv = (Bv * 0x01010101) & 0xFFFFFFFF
    state.setdefault("gv2", {})[layer] = (fn, wq, esc, float(acc_scale), bv & 0xFF00FF00, bv & 0x00FF00FF, n, ncta,
                                          c["NW"] * 32, smem)
    return True


def _run_gv2(cfg, state, layer, x, n):
    fn, wq, esc, acc_scale, bvh, bvl, nn, grid, threads, smem = state["gv2"][layer]
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous()
    out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    vals = [_gv_ctypes.c_uint64(wq.data_ptr()), _gv_ctypes.c_uint64(x.data_ptr()), _gv_ctypes.c_uint64(out.data_ptr()),
            _gv_ctypes.c_uint64(esc.data_ptr()), _gv_ctypes.c_float(acc_scale), _gv_ctypes.c_uint32(bvh),
            _gv_ctypes.c_uint32(bvl), _gv_ctypes.c_int32(1 if _PDL else 0)]
    arr = (_gv_ctypes.c_void_p * len(vals))(*[_gv_ctypes.addressof(v_) for v_ in vals])
    stream = torch.cuda.current_stream().cuda_stream
    if _PDL:
        lc = _gv_cu.CUlaunchConfig()
        lc.gridDimX, lc.gridDimY, lc.gridDimZ = grid, 1, 1
        lc.blockDimX, lc.blockDimY, lc.blockDimZ = threads, 1, 1
        lc.sharedMemBytes = smem
        lc.hStream = stream
        at = _gv_cu.CUlaunchAttribute()
        at.id = _gv_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        lc.attrs = [at]
        lc.numAttrs = 1
        err, = _gv_cu.cuLaunchKernelEx(lc, fn, _gv_ctypes.addressof(arr), 0)
    else:
        err, = _gv_cu.cuLaunchKernel(fn, grid, 1, 1, threads, 1, 1, smem, stream, _gv_ctypes.addressof(arr), 0)
    if int(err) != 0:
        raise RuntimeError(f"gv2 launch: {err}")
    return out


# ----------------------------------------------------------------------------------------------
# Dispatch
# ----------------------------------------------------------------------------------------------
def _bucket(m):
    if m == 1:
        return 1
    for b in (8, 16, 32, 64, 128):
        if m <= b:
            return b
    return 256


def _mp(bucket):
    return 8 if bucket == 1 else bucket


# (layer, bucket) -> (impl, cfg); missing -> cuBLAS.
#   gl/tl cfg: (BN, BK, SPLIT, STAGES, num_warps)        swap-AB, m <= 32
#   ws    cfg: (MP_TILE, BN, BK, SPLIT, STAGES, num_warps)  warp-specialized, m >= 64
# Times: local GH200 graph replay, cold L2 (tune.py).
TABLE = {
    ("router", 1): ("gl", (64, 128, 22, 3, 4)),     # 4.64us vs cublas 8.51us
    ("router", 8): ("gl", (64, 128, 16, 4, 4)),     # 5.02us vs cublas 23.49us
    ("router", 16): ("gl", (64, 128, 16, 4, 4)),    # 5.09us vs cublas 15.84us
    ("router", 32): ("gl", (64, 128, 16, 4, 4)),    # 5.86us vs cublas 16.35us
    ("router", 128): ("ws", (64, 64, 64, 16, 6, 4)),  # 6.98us vs cublas 16.51us (b5 warp-specialized)
    ("router", 256): ("ws", (64, 64, 64, 8, 6, 4)),   # 8.26us vs cublas 17.76us
    ("unpooler", 1): ("gl", (64, 64, 22, 3, 4)),    # 4.86us vs cublas 6.72us
    ("unpooler", 8): ("gl", (64, 128, 32, 2, 4)),   # 4.70us vs cublas 7.10us
    ("unpooler", 16): ("gl", (64, 256, 1, 4, 4)),   # 19.14us vs cublas 19.81us
    ("unpooler", 32): ("gl", (64, 256, 1, 4, 4)),   # 19.36us vs cublas 20.00us
    ("o", 1): ("gl", (64, 256, 1, 3, 4)),           # 5.60us vs cublas 6.27us
    ("o", 8): ("gl", (64, 256, 1, 3, 4)),           # 5.63us vs cublas 6.21us
    ("o", 16): ("gl", (64, 256, 1, 3, 4)),          # 5.63us vs cublas 6.18us
    ("o", 32): ("gl", (64, 256, 1, 3, 4)),          # 5.86us vs cublas 6.30us
    ("qkv_gate", 1): ("gl", (64, 256, 1, 6, 4)),    # 12.51us vs cublas 14.43us
    ("qkv_gate", 8): ("gl", (64, 256, 1, 6, 4)),    # 12.42us vs cublas 14.24us
    ("qkv_gate", 16): ("gl", (64, 128, 8, 3, 4)),   # 13.02us vs cublas 14.46us
    ("qkv_gate", 32): ("gl", (64, 256, 3, 4, 4)),   # 13.66us vs cublas 14.72us
    ("pooler", 1): ("gl", (64, 256, 1, 6, 4)),      # 19.33us vs cublas 22.14us
    ("pooler", 8): ("gl", (64, 256, 1, 6, 4)),      # 19.52us vs cublas 21.76us
    ("pooler", 16): ("gl", (64, 128, 1, 8, 4)),     # 20.06us vs cublas 22.14us
    ("pooler", 32): ("gl", (64, 128, 1, 8, 4)),     # 20.13us vs cublas 22.27us
}
_FALLBACK = dict(TABLE)
TABLE = dict(TABLE)
TABLE.update({
    ("o", 1): ("c12", (8, 64, 2, 4)),
    ("o", 8): ("c12", (8, 64, 2, 4)),
    ("pooler", 1): ("c12", (8, 256, 2, 3)),
    ("pooler", 8): ("c12", (8, 256, 2, 3)),
    ("pooler", 16): ("c12", (16, 256, 2, 3)),
    ("pooler", 32): ("c12", (32, 256, 2, 3)),
    ("qkv_gate", 1): ("c12", (8, 128, 8, 3)),
    ("qkv_gate", 8): ("c12", (8, 128, 8, 3)),
    ("qkv_gate", 16): ("c12", (16, 128, 8, 3)),
    ("qkv_gate", 32): ("c12", (32, 64, 8, 4)),
    ("unpooler", 1): ("c12", (8, 128, 16, 4)),
    ("unpooler", 8): ("c12", (8, 64, 16, 3)),
    ("unpooler", 16): ("c12", (16, 128, 2, 3)),
    ("unpooler", 32): ("c12", (32, 128, 2, 3)),
})
_B6_FALLBACK = dict(TABLE)
TABLE.update({
    ("qkv_gate", 128): ("b6", (128, 64, 3, 1, 8)),
    ("pooler", 128): ("b6", (128, 64, 2, 1, 8)),
    ("unpooler", 128): ("b6", (128, 64, 1, 1, 6)),
    ("o", 128): ("b6", (128, 64, 1, 1, 8)),
    ("router", 128): ("b6", (128, 16, 8, 1, 6, 1, 4)),   # B12-R red=4 (fallbacks: _B6_ALT)
    ("qkv_gate", 256): ("b6", (128, 80, 2, 2, 8)),
    ("pooler", 256): ("b6", (128, 144, 2, 2, 6, 2)),
    ("unpooler", 256): ("b6", (128, 128, 1, 2, 6)),
    ("router", 256): ("b6", (128, 32, 8, 1, 6, 2, 4)),   # B12-R red=4 (fallbacks: _B6_ALT)
})
_B6_ALT = {
    ("qkv_gate", 128): [(128, 64, 2, 1, 9)],
    ("pooler", 128): [],
    ("unpooler", 128): [],
    ("o", 128): [],
    ("router", 128): [(128, 32, 8, 1, 6), (64, 32, 4, 1, 8)],
    ("qkv_gate", 256): [(128, 80, 2, 1, 6)],
    ("pooler", 256): [(128, 144, 2, 2, 6), (128, 64, 1, 2, 9)],
    ("unpooler", 256): [],
    ("router", 256): [(64, 64, 4, 1, 6), (128, 32, 6, 1, 6)],
}

# B8 overrides (b8/b8_table.json, gv table)
_GV_FALLBACK = dict(TABLE)
TABLE.update({
    ("pooler", 1): ("gv", (2, 4, 1, 3)),
    ("qkv_gate", 1): ("gv", (2, 9, 1, 3)),
    ("unpooler", 1): ("gv", (2, 2, 2, 4)),
    ("o", 1): ("gv", (2, 8, 1, 2)),
    ("router", 1): ("gv", (1, 1, 4, 4)),
})
TABLE.update({
    ("pooler", 256): ("b6", (128, 128, 2, 2, 6, 1, 3, 3)),
})
# B12: B9's ldg1 for the small m=1 layers (fallback: the gv entry above)
_LDG_FALLBACK = dict(TABLE)
# B12-R: single-kernel router for 2 <= m <= 32 (fallback: the entry above)
_RTR_FALLBACK = dict(TABLE)
TABLE.update({
    ("router", 8): ("rtr", (1, 4, 16)),
    ("router", 16): ("rtr", (2, 8, 8, 2)),
    ("router", 32): ("rtr", (4, 8, 8, 2)),
})
TABLE.update({
    ("unpooler", 1): ("ldg", (1, 1)),
    ("o", 1): ("ldg", (8, 4)),
    ("router", 1): ("ldg", (1, 1)),
})
_B6_ALT[("pooler", 256)] = [(128, 144, 2, 2, 6, 2), (128, 144, 2, 2, 6), (128, 64, 1, 2, 9)]

# B12: o m=8 on gl (H200 model, b12/logs/impl_ab_o8.log)
TABLE[("o", 8)] = ("gl", (64, 256, 1, 3, 4))

# B12 (pb32): configs for fp32 split-K partials (b12/logs/impl_ab_qkv256_pb32.log, impl_ab_pool256_pb32.log)
TABLE[("qkv_gate", 256)] = ("b6", (128, 80, 2, 2, 7))
TABLE[("pooler", 256)] = ("b6", (128, 64, 1, 2, 9))
_B6_ALT[("qkv_gate", 256)] = [(128, 80, 2, 2, 6), (128, 80, 2, 1, 6)]
_B6_ALT[("pooler", 256)] = [(128, 128, 2, 2, 6, 1, 3, 3), (128, 144, 2, 2, 6, 2)]

# B12: m=128 configs by the H200 model
TABLE[("qkv_gate", 128)] = ("b6", (128, 80, 4, 1, 6))
TABLE[("unpooler", 128)] = ("b6", (128, 64, 1, 1, 8))
_B6_ALT[("qkv_gate", 128)] = [(128, 64, 3, 1, 8)] + list(_B6_ALT.get(("qkv_gate", 128), []))
_B6_ALT[("unpooler", 128)] = [(128, 64, 1, 1, 6)] + list(_B6_ALT.get(("unpooler", 128), []))

# B12: qkv m=256 8 stages with the recv overlay (fp32 partials)
TABLE[("qkv_gate", 256)] = ("b6", (128, 80, 2, 2, 8, 1, 0, 0, 1))
_B6_ALT[("qkv_gate", 256)] = [(128, 80, 2, 2, 7)] + list(_B6_ALT.get(("qkv_gate", 256), []))

_DESC = {}
_PDL = False   # set True by a caller that chains these kernels with programmatic dependent launch


def _set_pdl(on):
    global _PDL
    _PDL = bool(on)

_ACTIVE = {}  # (layer, bucket) -> impl after prepare()'s checks


def _gl_wdesc(t, bn, bk):
    key = ("gl", t.data_ptr(), tuple(t.shape), bn, bk)
    d = _DESC.get(key)
    if d is None:
        d = _GlDesc.from_tensor(t, [bn, bk], gl.NVMMASharedLayout.get_default_for([bn, bk], gl.bfloat16))
        _DESC[key] = d
    return d


def _tl_wdesc(t, bn, bk):
    key = ("tl", t.data_ptr(), tuple(t.shape), bn, bk)
    d = _DESC.get(key)
    if d is None:
        d = _TlDesc(t, list(t.shape), [t.shape[1], 1], [bn, bk])
        _DESC[key] = d
    return d


def _run_c12(cfg, state, layer, x, n):
    f, lo, nib, ec, B, k_tiles = state["c12"][(layer, n, tuple(cfg))]
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    tx = from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    to = from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    f(lo, nib, tx, to, ec, cutlass.Int32(n), cutlass.Int32(k_tiles), cutlass.Int32(B * 0x01010101),
      cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    return out


def _run(impl, cfg, state, layer, x, n):
    if impl == "gv2":
        return _run_gv2(cfg, state, layer, x, n)
    if impl == "rtr":
        return _run_rtr(cfg, state, layer, x, n)
    if impl == "ldg":
        return _run_ldg(cfg, state, layer, x, n)
    if impl == "gv":
        return _run_gv(cfg, state, layer, x, n)
    if impl == "b6":
        return _run_b6(cfg, state, layer, x, n)
    if impl == "c12":
        return _run_c12(cfg, state, layer, x, n)
    if impl == "ws":
        return _run_ws(cfg, state, layer, x, n)
    m, k = x.shape
    bn, bk, split, stages, warps = cfg
    hilo = layer == "router"
    mp = _mp(_bucket(m))
    m_tiles = triton.cdiv(m, mp)
    nkb = triton.cdiv(k, bk)
    kb_per = triton.cdiv(nkb, split)
    split = triton.cdiv(nkb, kb_per)
    n_tiles = triton.cdiv(n, bn)
    if hilo:
        w, w2 = state["router_hi"], state["router_lo"]
    else:
        w = state[layer] if n == state[layer].shape[0] else state[layer + "_slice"]
        w2 = w
    out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
    grid = (n_tiles, split, m_tiles)
    if impl == "gl":
        x_desc = _GlDesc.from_tensor(x, [mp, bk], gl.NVMMASharedLayout.get_default_for([mp, bk], gl.bfloat16))
        _gl_skinny[grid](_gl_wdesc(w, bn, bk), _gl_wdesc(w2, bn, bk), x_desc, state["ws_acc"], state["cnt"],
                         out, m, n, k, SPLIT=split, KB_PER=kb_per, STAGES=stages, HILO=hilo,
                         OUT_F32=hilo, num_warps=warps, PDL=_PDL, launch_pdl=_PDL)
    else:
        x_desc = _TlDesc(x, [m, k], [k, 1], [mp, bk])
        _tl_skinny[grid](_tl_wdesc(w, bn, bk), _tl_wdesc(w2, bn, bk), x_desc, state["ws_acc"], state["cnt"],
                         out, m, n, k, BN=bn, BK=bk, MP=mp, SPLIT=split, KB_PER=kb_per, HILO=hilo,
                         OUT_F32=hilo, STAGES=stages, num_warps=warps)
    return out


def _run_ws(cfg, state, layer, x, n):
    m, k = x.shape
    mpt, bn, bk, split, stages, warps = cfg
    hilo = layer == "router"
    nkb = triton.cdiv(k, bk)
    kb_per = triton.cdiv(nkb, split)
    split = triton.cdiv(nkb, kb_per)
    if hilo:
        w, w2 = state["router_hi"], state["router_lo"]
    else:
        w = state[layer] if n == state[layer].shape[0] else state[layer + "_slice"]
        w2 = w
    out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
    x_desc = _GlDesc.from_tensor(x, [mpt, bk], gl.NVMMASharedLayout.get_default_for([mpt, bk], gl.bfloat16))
    grid = (triton.cdiv(m, mpt), triton.cdiv(n, bn), split)
    _ws_gemm[grid](x_desc, _gl_wdesc(w, bn, bk), _gl_wdesc(w2, bn, bk), state["ws_acc"], state["cnt"], out,
                   m, n, k, SPLIT=split, KB_PER=kb_per, STAGES=stages, HILO=hilo, OUT_F32=hilo,
                   LOAD_REGS=40, num_warps=warps, PDL=_PDL, launch_pdl=_PDL)
    return out


_C12_ENC = {}


def _c12_prepare(state, weights, layer, m, cfg):
    """Encode (once per layer/TK) and compile the C12 kernel for this config; False -> fall back."""
    tn, TK, ck, stages = cfg
    n = weights[layer].shape[0] if not (layer == "unpooler" and m <= 8) else 1024
    w = weights[layer][:n].contiguous()
    try:
        key = (layer, n, TK)
        if key not in _C12_ENC:
            _C12_ENC[key] = _c12_encode(w, TK)
        enc = _C12_ENC[key]
        if enc is None:
            print(f"c12: {layer} n={n} TK={TK} not encodable -> fallback", flush=True)
            return False
        lo, nib, B, ec, Bv = enc
        k = w.shape[1]
        x = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        tlo, tnib, tec = (from_dlpack(t, assumed_align=16) for t in (lo, nib, ec))
        tx = from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=1)
        to = from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1)
        f = cute.compile(C12SplitKGemm(tn, TK, ck, stages, pdl=_PDL, acc_scale=2.0 ** (2 * (B - Bv))), tlo, tnib, tx, to,
                         tec, cutlass.Int32(n), cutlass.Int32(k // TK), cutlass.Int32(Bv * 0x01010101),
                         cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        state.setdefault("c12", {})[(layer, n, tuple(cfg))] = (f, tlo, tnib, tec, Bv, k // TK)
        state.setdefault("_keep", []).extend([lo, nib, ec])
        return True
    except Exception as e:  # compile / launch problem -> fall back
        print(f"c12: {layer} {cfg} failed: {repr(e)[:200]}", flush=True)
        return False


def _cublas(state, layer, x, n):
    if layer != "router":
        return F.linear(x, state[layer][:n])
    if x.shape[0] <= 8:
        return F.linear(x.float(), state["router"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc


def _alloc(size, align, stream):
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _check(state, weights, layer, m, impl, cfg):
    k = weights[layer].shape[1]
    n = weights[layer].shape[0] if not (layer == "unpooler" and m <= 8) else 1024
    g = torch.Generator(device="cuda").manual_seed(1000 + m)
    x = torch.randn((m, k), generator=g, device="cuda").to(torch.bfloat16)
    ref = x.double() @ weights[layer][:n].double().T
    for _ in range(2):  # twice: the second call proves ws/counters were restored
        out = _run(impl, cfg, state, layer, x, n)
    torch.cuda.synchronize()
    err = float((out.double() - ref).norm() / ref.norm())
    return err < (1e-5 if layer == "router" else 5e-3), err


def prepare(weights):
    try:
        triton.set_allocator(_alloc)
    except Exception:
        pass
    state = {name: w.contiguous() for name, w in weights.items()}
    state["unpooler_slice"] = state["unpooler"][:1024]  # contiguous view, no copy
    r = weights["router"].float()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    state["router_hi"], state["router_lo"] = hi.contiguous(), lo.contiguous()
    state["router_hi_t"], state["router_lo_t"] = hi.t().contiguous(), lo.t().contiguous()
    state["ws_acc"] = torch.zeros(8 << 20, dtype=torch.float32, device="cuda")
    state["cnt"] = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")
    print(f"versions: torch {torch.__version__} triton {triton.__version__} gluon={_GLUON} "
          f"cute={_CUTE} cutlass={getattr(cutlass, '__version__', '?') if _CUTE else '-'}", flush=True)
    if not _GLUON:
        print(f"gluon import failed: {_GLUON_ERR[:300]}", flush=True)
    for (layer, b), (impl, cfg) in TABLE.items():
        m = 1 if b == 1 else b
        if impl == "rtr":
            ok = False
            if _rtr_prepare(state, weights, layer, m, cfg):
                try:
                    ok, err = _check(state, weights, layer, m, "rtr", cfg)
                except Exception as e:  # launch failure
                    ok, err = False, repr(e)[:200]
                if not ok:
                    print(f"fallback: {layer} b={b} rtr {cfg} failed ({err})", flush=True)
            if ok:
                _ACTIVE[(layer, b)] = ("rtr", cfg)
                continue
            impl, cfg = _RTR_FALLBACK.get((layer, b), (None, None))
            if impl is None:
                _ACTIVE[(layer, b)] = None
                continue
        if impl == "ldg":
            ok = False
            if _ldg_prepare(state, weights, layer, m, cfg):
                try:
                    ok, err = _check(state, weights, layer, m, "ldg", cfg)
                except Exception as e:  # launch failure
                    ok, err = False, repr(e)[:200]
                if not ok:
                    print(f"fallback: {layer} b={b} ldg {cfg} failed ({err})", flush=True)
            if ok:
                _ACTIVE[(layer, b)] = ("ldg", cfg)
                continue
            impl, cfg = _LDG_FALLBACK.get((layer, b), (None, None))
            if impl is None:
                _ACTIVE[(layer, b)] = None
                continue
        if impl == "gv":
            ok = False
            if _gv_prepare(state, weights, layer, m, cfg):
                try:
                    ok, err = _check(state, weights, layer, m, "gv", cfg)
                except Exception as e:  # launch failure
                    ok, err = False, repr(e)[:200]
                if not ok:
                    print(f"fallback: {layer} b={b} gv {cfg} failed ({err})", flush=True)
            if ok:
                _ACTIVE[(layer, b)] = ("gv", cfg)
                continue
            impl, cfg = _GV_FALLBACK.get((layer, b), (None, None))
            if impl is None:
                _ACTIVE[(layer, b)] = None
                continue
        if impl == "b6":
            done = False
            for c in [cfg] + _B6_ALT.get((layer, b), []):
                if _CUTE and _b6_prepare(state, weights, layer, m, c):
                    try:
                        ok, err = _check(state, weights, layer, m, "b6", c)
                    except Exception as e:  # launch failure
                        ok, err = False, repr(e)[:200]
                    if ok:
                        _ACTIVE[(layer, b)] = ("b6", c)
                        done = True
                        break
                    print(f"fallback: {layer} b={b} b6 {c} failed ({err})", flush=True)
            if done:
                continue
            impl, cfg = _B6_FALLBACK.get((layer, b), (None, None))
            if impl is None:
                _ACTIVE[(layer, b)] = None
                continue
        if impl == "c12":
            if _CUTE and _c12_prepare(state, weights, layer, m, cfg):
                chain = ["c12"]
            else:   # fall back to the uncompressed table entry for this bucket
                impl, cfg = _FALLBACK.get((layer, b), (None, None))
                chain = ((["gl"] if _GLUON else []) + ["tl"]) if impl in ("gl", "tl") else (["ws"] if impl == "ws" and _GLUON else [])
        elif impl == "ws":
            chain = ["ws"] if _GLUON else []
        else:
            chain = (["gl"] if _GLUON and impl == "gl" else []) + ["tl"]
        _ACTIVE[(layer, b)] = None
        for cand in chain:
            try:
                ok, err = _check(state, weights, layer, m, cand, cfg)
            except Exception as e:  # compile/launch failure
                ok, err = False, repr(e)[:200]
            if ok:
                _ACTIVE[(layer, b)] = (cand, cfg)
                break
            print(f"fallback: {layer} b={b} {cand} failed ({err})", flush=True)
    if _GV:
        for _layer, _c in _GV2_TABLE.items():
            try:
                if _gv2_prepare(state, weights, _layer, _c):
                    _ok, _err = _check(state, weights, _layer, 1, "gv2", _c)
                    if _ok:
                        _ACTIVE[(_layer, 1)] = ("gv2", _c)
                    else:
                        print(f"gv2: {_layer} check failed ({_err}) -> keep {_ACTIVE.get((_layer, 1))}", flush=True)
            except Exception as _e:   # compile / encode / launch problem -> keep b12g's choice
                print(f"gv2: {_layer} failed: {repr(_e)[:160]}", flush=True)
    print("active:", {f"{l}:{b}": (v[0] if v else "cublas") for (l, b), v in _ACTIVE.items()}, flush=True)
    return state


def _no_oob(impl, cfg, m):
    """True when the kernel's x tile grid covers exactly m rows (no TMA out-of-bounds rows), or the kernel does
    not tile x by rows.  B6 tiles TM rows x CM clusters: any padded row there costs ~0.15 us x k-tiles (QA)."""
    if impl == "b6":
        tm, cm = cfg[0], cfg[3]
        rows = -(-(-(-m // tm)) // cm) * cm * tm
        return rows == m
    return True


def kernel_fn(data, state):
    cfg = data["config"]
    layer, x, n = cfg["layer"], data["x"], cfg["n"]
    m = x.shape[0]
    choice = _ACTIVE.get((layer, _bucket(m)))
    if choice is None or m > 256 or not _no_oob(choice[0], choice[1], m):
        return _cublas(state, layer, x, n)
    return _run(choice[0], choice[1], state, layer, x, n)
