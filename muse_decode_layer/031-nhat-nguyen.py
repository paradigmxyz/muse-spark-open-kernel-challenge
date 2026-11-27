# okc: problem=muse_decode_layer
# M8X CL states (mk_cl.py on d5261fd9, arms 638ba6b6): m8 48=mrr96+fastc 54=mrr72+fastc+dlcm (flags default 0 = base)


import os
from typing import TypedDict
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import math
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.hopper import (fence_async_shared, mbarrier, warpgroup_mma,
                  warpgroup_mma_wait)
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
from triton.experimental.gluon.language.nvidia.hopper import async_store, cluster
import ctypes
import hashlib
import site
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc
from triton.language.extra.cuda import gdc_wait, gdc_launch_dependents
from cuda.bindings import driver as _cu
from cuda.bindings import nvrtc as _nvrtc
import ctypes as _m10_ctypes
import hashlib as _m10_hashlib
import os as _m10_os
import site as _m10_site
from cuda.bindings import driver as _m10_cu
from cuda.bindings import nvrtc as _m10_nvrtc
import os, sys
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
try:
 from triton.tools.tensor_descriptor import TensorDescriptor as _TlDesc
except Exception:
 _TlDesc = None
try:
 from triton.experimental import gluon
 from triton.experimental.gluon import language as gl
 from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as _GlDesc
 from triton.experimental.gluon.language.nvidia.hopper import (
  tma, mbarrier, warpgroup_mma, warpgroup_mma_wait)
 _gl_barrier = gl.barrier if hasattr(gl, "barrier") else gl.thread_barrier
 _GLUON = True
except Exception as _e:
 _GLUON = False
 _GLUON_ERR = repr(_e)
if _GLUON:
    @gluon.jit
    def _gl_pdl_wait(PDL: gl.constexpr):
        if PDL:
            gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False,
                                      pack=1)
    @gluon.jit
    def _gl_pdl_trigger(PDL: gl.constexpr):
        pass
    @gluon.jit
    def _gl_skinny(w_desc, w2_desc, x_desc, ws_ptr, cnt_ptr, out_ptr, M, N, K,
                   SPLIT: gl.constexpr, KB_PER: gl.constexpr, STAGES: gl.constexpr,
                   HILO: gl.constexpr, OUT_F32: gl.constexpr, num_warps: gl.constexpr, PDL: gl.constexpr = False,
                   PREW: gl.constexpr = False, TRIG: gl.constexpr = False, TRIGW: gl.constexpr = False):
        if not PREW:
            _gl_pdl_wait(PDL)
            if TRIGW:
                gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)   # DL TRIGW: after the wait (C78b)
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
        if PREW:
            for i in gl.static_range(STAGES):
                pred = i < n_iter
                kk = (kb0 + i) * BK
                mbarrier.expect(bars.index(i), nbytes, pred=pred)
                tma.async_load(w_desc, [off_n, kk], bars.index(i), w_s.index(i), pred=pred)
                if HILO:
                    tma.async_load(w2_desc, [off_n, kk], bars.index(i), w2_s.index(i), pred=pred)
            if TRIG:
                gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // $0", "=r", [], dtype=gl.int32,
                                          is_pure=False, pack=1)
            _gl_pdl_wait(PDL)
            if TRIGW:
                gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)   # DL TRIGW: after the wait (C78b)
            for i in gl.static_range(STAGES):
                pred = i < n_iter
                kk = (kb0 + i) * BK
                tma.async_load(x_desc, [off_m, kk], bars.index(i), x_s.index(i), pred=pred)
        else:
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
            acc = warpgroup_mma_wait(num_outstanding=1, deps=[acc])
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
            wptr = ws_ptr + rows[:, None] * N + cols[None, :]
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
def _tl_skinny(*a, **k):
 raise RuntimeError('trimmed')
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
except Exception as _e:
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
        EK = 16
        def __init__(self, tile_n: int, tile_k: int, ck: int, stages: int, out_f32: bool = False, pdl: bool = False,
                     acc_scale: float = 1.0, trig0: bool = False, trigw: bool = False, prenorm: bool = False,
                     xpre: bool = False, xvar: bool = False, epv=None):
            self.epv = bool(_C12EPV_CUR[0]) if epv is None else bool(epv)
            self.xpre = xpre
            self.xvar = xvar
            self.prenorm = prenorm
            assert not prenorm or (tile_n * 64 // ck) % 32 == 0, "M8X PRENORM: whole-warp epilogue iterations"
            self.trigw = trigw
            self.trig0 = trig0
            self.acc_scale = acc_scale
            self.pdl = pdl
            self.tile_m = 64
            self.tile_n = tile_n
            self.tile_k = tile_k
            self.ck = ck
            self.stages = stages
            self.out_f32 = out_f32
            self.mma_threads = 128
            self.threads = 160
            self.per = self.tile_m * tile_n // ck
            self.lo_rows = tile_k // 4
            self.nib_rows = tile_k // 8
        def _epv_go(self):
            return (bool(getattr(self, "epv", False)) and not self.out_f32 and self.ck >= 2 and self.per >= 256
                    and self.per % (128 if self.prenorm else 4) == 0)
        @cute.jit
        def __call__(self, lo: cute.Tensor, nib: cute.Tensor, b: cute.Tensor, out: cute.Tensor,
                     esc: cute.Tensor, g: cute.Tensor, ssq: cute.Tensor,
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
            self.kernel(tma_lo, tma_tlo, tma_nib, tma_tnib, tma_b, tma_tb, tma_esc, tma_tesc, out, g, ssq, self.tiled_mma,
                        self.b_smem_staged, m_rows, k_tiles, brep).launch(
                grid=grid, block=[self.threads, 1, 1], cluster=(1, 1, self.ck), stream=stream, use_pdl=self.pdl)
        @cute.kernel
        def kernel(self, tma_lo: cute.CopyAtom, mLo: cute.Tensor, tma_nib: cute.CopyAtom, mNib: cute.Tensor,
                   tma_b: cute.CopyAtom, mB: cute.Tensor, tma_esc: cute.CopyAtom, mEsc: cute.Tensor,
                   mOut: cute.Tensor, mG: cute.Tensor, mSsq: cute.Tensor, tiled_mma: cute.TiledMma,
                   b_smem_staged: cute.ComposedLayout, m_rows: cutlass.Int32, k_tiles: cutlass.Int32,
                   brep: cutlass.Int32):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx, _, _ = cute.arch.thread_idx()
            pid_m, pid_n, _ = cute.arch.block_idx()
            rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            if cutlass.const_expr(self.pdl and self.trig0):
                cute.arch.griddepcontrol_launch_dependents()   # MK2 C1: dependents resident during the whole kernel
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
            if cutlass.const_expr(self.prenorm):   # M8X PRENORM: a weight, read in the prologue (latency under the mainloop):
                # the epilogue's e = tidx + 160 k has e % 64 = (tidx + 32 k) % 64 -> two (1 + g) values per thread
                g_lo = cutlass.Float32(1.0) + mG[pid_m * self.tile_m + tidx % self.tile_m].to(cutlass.Float32)
                g_hi = cutlass.Float32(1.0) + mG[pid_m * self.tile_m + (tidx + 32) % self.tile_m].to(cutlass.Float32)
            if cutlass.const_expr(self.prenorm and self._epv_go()):   # MK2 C12EPV: (1 + g) of this thread's 4 fixed features
                gq_ = pid_m * self.tile_m + (4 * tidx) % self.tile_m
                g4_0 = cutlass.Float32(1.0) + mG[gq_].to(cutlass.Float32)
                g4_1 = cutlass.Float32(1.0) + mG[gq_ + 1].to(cutlass.Float32)
                g4_2 = cutlass.Float32(1.0) + mG[gq_ + 2].to(cutlass.Float32)
                g4_3 = cutlass.Float32(1.0) + mG[gq_ + 3].to(cutlass.Float32)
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
            sB_flat = storage.sB.get_tensor(cute.make_layout(cute.cosize(b_smem_staged.outer)))
            gLo = cute.local_tile(mLo, (self.lo_rows, 64), (None, 0))
            gNib = cute.local_tile(mNib, (self.nib_rows, 64), (None, 0))
            gEsc = cute.local_tile(mEsc, (1, 2 * self.EK), (None, 0))
            gB = cute.local_tile(mB, (self.tile_n, self.tile_k), (pid_n, None))
            if cutlass.const_expr(self.xvar):   # MK2 DB2.a: k_tiles carries the pre-wait weight-stage count in bits 16+
                xw = k_tiles >> 16
                k_tiles = k_tiles & 0xFFFF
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
            tCrA32 = cute.recast_tensor(tCrA, cutlass.Int32)
            tCcC = thr_mma.partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n)))
            acc = cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
            acc.fill(0.0)
            prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            rel_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            if warp_idx < 4:
                if warp_idx == 0:
                    npre = cutlass.min(self.stages, kcnt)
                    nwp = npre
                    if cutlass.const_expr(self.pdl and self.xvar):   # MK2 DB2.a: fewer weight stages pre-wait (runtime)
                        nwp = cutlass.min(xw, npre)
                    for _ in cutlass.range(nwp, unroll=1):
                        mainloop.producer_acquire(prod_state)
                        bar = mainloop.producer_get_barrier(prod_state)
                        c = chunk0 + prod_state.count
                        cute.copy(tma_lo, tLg[(None, c)], tLs[(None, prod_state.index)], tma_bar_ptr=bar)
                        cute.copy(tma_nib, tNg[(None, c)], tNs[(None, prod_state.index)], tma_bar_ptr=bar)
                        if cutlass.const_expr((not self.pdl) or self.xpre):
                            cute.copy(tma_b, tBgB[(None, kt0 + prod_state.count)], tBsB[(None, prod_state.index)], tma_bar_ptr=bar)
                        cute.copy(tma_esc, tEg[(None, c)], tEs[(None, prod_state.index)], tma_bar_ptr=bar)
                        mainloop.producer_commit(prod_state)
                        prod_state.advance()
                    if cutlass.const_expr(self.pdl):
                        cute.arch.griddepcontrol_wait()
                        if cutlass.const_expr(self.trigw):
                            cute.arch.griddepcontrol_launch_dependents()   # DL TRIGW: after this CTA's own wait (C78b)
                        if cutlass.const_expr(not self.xpre):   # MK1 D7_QKVXF: x already issued with the stages
                            b_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                            for _ in cutlass.range(nwp, unroll=1):
                                bar = mainloop.producer_get_barrier(b_state)
                                cute.copy(tma_b, tBgB[(None, kt0 + b_state.count)], tBsB[(None, b_state.index)], tma_bar_ptr=bar)
                                b_state.advance()
                        if cutlass.const_expr(self.xvar):   # MK2 DB2.a: the rest of the ring after the wait, x tile first
                            for _ in cutlass.range(npre - nwp, unroll=1):
                                mainloop.producer_acquire(prod_state)
                                bar = mainloop.producer_get_barrier(prod_state)
                                c = chunk0 + prod_state.count
                                cute.copy(tma_b, tBgB[(None, kt0 + prod_state.count)], tBsB[(None, prod_state.index)], tma_bar_ptr=bar)
                                cute.copy(tma_lo, tLg[(None, c)], tLs[(None, prod_state.index)], tma_bar_ptr=bar)
                                cute.copy(tma_nib, tNg[(None, c)], tNs[(None, prod_state.index)], tma_bar_ptr=bar)
                                cute.copy(tma_esc, tEg[(None, c)], tEs[(None, prod_state.index)], tma_bar_ptr=bar)
                                mainloop.producer_commit(prod_state)
                                prod_state.advance()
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
                lane = tidx - self.mma_threads
                sEsc_f32 = cute.recast_tensor(sEsc_flat, cutlass.Float32)
                for i in cutlass.range(kcnt, unroll=1):
                    mainloop.consumer_wait(cons_state)
                    ebase = cons_state.index * (2 * self.EK)
                    for s_ in cutlass.range(sEsc_flat[ebase], unroll=1):
                        ei = sEsc_flat[ebase + 2 * s_ + 2]
                        ev = sEsc_f32[ebase + 2 * s_ + 3]
                        ekl = ei >> 6
                        for tt in cutlass.range_constexpr((self.tile_n + 31) // 32):
                            t = lane + 32 * tt
                            if t < self.tile_n:
                                lin = (t % 8) * 64 + (t // 8) * 512 + (ekl % 64) + (ekl // 64) * (self.tile_n * 64) \
                                    + cons_state.index * (self.tile_n * self.tile_k)
                                cidx = (ei & 63) + t * self.tile_m
                                corr[cidx] = corr[cidx] + ev * sB_flat[lin ^ ((lin >> 3) & 0x38)].to(cutlass.Float32)
                    mainloop.consumer_release(rel_state)
                    rel_state.advance()
                    cons_state.advance()
            cute.arch.sync_threads()
            if cutlass.const_expr(self.pdl and not self.trig0 and not self.trigw):
                cute.arch.griddepcontrol_launch_dependents()
            if warp_idx < 4:
                for i in cutlass.range_constexpr(cute.size(acc)):
                    mi, ni = tCcC[i]
                    if cutlass.const_expr(self.acc_scale != 1.0):
                        acc[i] = acc[i] * cutlass.Float32(self.acc_scale) + corr[mi + ni * self.tile_m]
                    else:
                        acc[i] = acc[i] + corr[mi + ni * self.tile_m]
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
            if cutlass.const_expr(self._epv_go()):   # MK2 C12EPV: 4 features / thread / step; same adds in the same order -> bitwise
                recv_a = recv.iterator.toint()
                out_a = mOut.iterator.toint()
                for e4 in cutlass.range(tidx * 4, self.per, self.threads * 4, unroll=1):
                    v0 = cutlass.Float32(0.0)
                    v1 = cutlass.Float32(0.0)
                    v2 = cutlass.Float32(0.0)
                    v3 = cutlass.Float32(0.0)
                    for q in cutlass.range_constexpr(self.ck):
                        a0, a1, a2, a3 = ld_shared_v4(recv_a + (q * self.per + e4) * 4)
                        v0 = v0 + a0
                        v1 = v1 + a1
                        v2 = v2 + a2
                        v3 = v3 + a3
                    off = rank * self.per + e4
                    gm = pid_m * self.tile_m + off % self.tile_m
                    gn = pid_n * self.tile_n + off // self.tile_m
                    if cutlass.const_expr(self.prenorm):
                        p0 = v0.to(cutlass.BFloat16).to(cutlass.Float32)
                        p1 = v1.to(cutlass.BFloat16).to(cutlass.Float32)
                        p2 = v2.to(cutlass.BFloat16).to(cutlass.Float32)
                        p3 = v3.to(cutlass.BFloat16).to(cutlass.Float32)
                        s0 = cutlass.Float32(0.0)
                        s1 = cutlass.Float32(0.0)
                        s2 = cutlass.Float32(0.0)
                        s3 = cutlass.Float32(0.0)
                        if gm < m_rows and gn < N:
                            st_global_bf16x4(out_a + (cutlass.Int64(gn) * m_rows + gm) * 2, p0 * g4_0, p1 * g4_1, p2 * g4_2, p3 * g4_3)
                            s0 = p0 * p0
                            s1 = p1 * p1
                            s2 = p2 * p2
                            s3 = p3 * p3
                        for o_ in cutlass.range_constexpr(3):   # feature xor 16 / 8 / 4 = lane xor 4 / 2 / 1 (ship's butterfly)
                            s0 = s0 + cute.arch.shuffle_sync_bfly(s0, offset=4 >> o_, mask=-1, mask_and_clamp=31)
                            s1 = s1 + cute.arch.shuffle_sync_bfly(s1, offset=4 >> o_, mask=-1, mask_and_clamp=31)
                            s2 = s2 + cute.arch.shuffle_sync_bfly(s2, offset=4 >> o_, mask=-1, mask_and_clamp=31)
                            s3 = s3 + cute.arch.shuffle_sync_bfly(s3, offset=4 >> o_, mask=-1, mask_and_clamp=31)
                        sq = (s0 + s2) + (s1 + s3)   # feature xor 2, then xor 1
                        if cute.arch.lane_idx() % 8 == 0 and gn < N:
                            mSsq[gn, 2 * pid_m + (off % self.tile_m) // 32] = sq
                    else:
                        if gm < m_rows and gn < N:
                            st_global_bf16x4(out_a + (cutlass.Int64(gn) * m_rows + gm) * 2, v0, v1, v2, v3)
            for e in cutlass.range(tidx, self.per * int(not self._epv_go()), self.threads, unroll=1):
                s = cutlass.Float32(0.0)
                for q in cutlass.range_constexpr(self.ck):
                    s = s + recv[q * self.per + e]
                off = rank * self.per + e
                gm = pid_m * self.tile_m + off % self.tile_m
                gn = pid_n * self.tile_n + off // self.tile_m
                if cutlass.const_expr(self.prenorm):   # M8X PRENORM (corr is free after the accumulator correction)
                    pf = s.to(cutlass.BFloat16).to(cutlass.Float32)
                    sq = cutlass.Float32(0.0)
                    if gm < m_rows and gn < N:
                        gsel = g_hi
                        if ((e - tidx) // self.threads) % 2 == 0:
                            gsel = g_lo
                        mOut[gn, gm] = (pf * gsel).to(cutlass.BFloat16)
                        sq = pf * pf
                    sq = cute.arch.warp_reduction_sum(sq)   # whole warps: per % 32 == 0, threads % 32 == 0 -> 32 features of 1 token
                    if cute.arch.lane_idx() == 0 and gn < N:   # half-block slot: 2 per (token, 64-feature block)
                        mSsq[gn, 2 * pid_m + (off % self.tile_m) // 32] = sq
                elif gm < m_rows and gn < N:
                    if cutlass.const_expr(self.out_f32):
                        mOut[gn, gm] = s
                    else:
                        mOut[gn, gm] = s.to(cutlass.BFloat16)
if _CUTE:
    @dsl_user_op
    def st_async_v4(addr, v0, v1, v2, v3, mbar, *, loc=None, ip=None):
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
        _asm([], [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(phase).ir_value(loc=loc, ip=ip)],
             "{ .reg .pred p; LAB_WAIT_${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; "
             "@!p bra.uni LAB_WAIT_${:uid}; }", "r,r")
    @dsl_user_op
    def st_global_v4f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        _asm([], [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)] +
             [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
             "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f")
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
        _asm([], [cutlass.Int32(saddr).ir_value(loc=loc, ip=ip), cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip)],
             "{ .reg .b32 a, b, c, d; ld.shared.v4.b32 {a, b, c, d}, [$0]; st.global.v4.b32 [$1], {a, b, c, d}; }",
             "r,l")
    class B6Gemm4:
        def __init__(self, tile_m: int, tile_n: int, ck: int, cm: int, stages: int, hilo: bool = False,
                     out_f32: bool = False, pb16: bool = True, tile_k: int = 64, prod_regs: int = 40,
                     mma_regs: int = 232, dbg: int = 0, red: int = 1, wt: bool = False, cn: int = 1, pdl: bool = False,
                     ef: int = 0, trigw: bool = False, trigl: bool = False, ar: bool = False):
            self.pdl = pdl
            self.trigw, self.trigl = trigw, trigl
            self.ar = ar
            self.ef = ef
            self.cn = cn
            self.wt = wt
            self.red = red
            assert tile_m in (64, 128) and tile_n % 16 == 0 and tile_n <= 256
            self.tile_m, self.tile_n, self.tile_k = tile_m, tile_n, tile_k
            self.ck, self.cm, self.stages = ck, cm, stages
            self.hilo, self.out_f32 = hilo, out_f32
            self.pb16 = pb16 and not out_f32
            self.prod_regs, self.mma_regs = prod_regs, mma_regs
            self.dbg = dbg
            self.n_wg = tile_m // 64
            self.nw = 4 * self.n_wg
            self.mma_threads = 128 * self.n_wg
            self.threads = 128 + self.mma_threads
            self.R = tile_m * tile_n // self.mma_threads
            assert self.R % 4 == 0
            self.eo = 4 if out_f32 else 2
            self.pitch = tile_n * self.eo + 16
            nb = 2 if hilo else 1
            self.pipe_bytes = stages * (tile_m + nb * tile_n) * tile_k * 2
            assert tile_m * self.pitch <= stages * (tile_m + tile_n) * tile_k * 2, "staged out tile must fit sA+sB"
            assert self.pipe_bytes + 2048 <= 227 * 1024, f"smem {self.pipe_bytes}"
            assert cm * cn * ck <= 16 and ck <= self.nw
            self.ub = 8 if self.pb16 else 16
            self.bt_max = -(-self.nw // ck) * 32
            self.recv_bytes = (ck - 1) * (self.R // 4) * self.bt_max * self.ub if red == 0 else 16
            if ar:
                assert red == 0 and ck > 1 and cm * cn == 1 and self.recv_bytes <= stages * tile_n * tile_k * 2, "ar"
                self.recv_bytes = 16
            assert self.pipe_bytes + self.recv_bytes + 2048 <= 227 * 1024, "smem with recv"
        def ws_bytes(self, m: int, n: int) -> int:
            mt = -(-(-(-m // self.tile_m)) // self.cm) * self.cm
            tiles = mt * -(-(-(-n // self.tile_n)) // self.cn) * self.cn
            return tiles * max(self.ck - 1, 0) * (self.R // 4) * self.mma_threads * self.ub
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
                        b_smem_staged).launch(grid=grid, block=[self.threads, 1, 1], cluster=(self.cm, self.cn, self.ck),
                                              stream=stream, use_pdl=self.pdl)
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
            csize = self.cm * self.cn * self.ck
            mcast = self.cm * self.cn > 1
            do_red = self.ck > 1 and not (self.dbg & 4)
            cpol = None
            if cutlass.const_expr(self.ef):
                cpol = cutlass.Int64(0x12F0000000000000)   # CacheHintSm90::EVICT_FIRST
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
            w_lo = (k_in * self.nw) // self.ck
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
                tx_count=tx_bytes, cta_layout_vmnk=cute.make_layout((1, self.cm, self.cn, self.ck)), defer_sync=True)
            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(csize > 1):
                cute.arch.cluster_arrive_relaxed()
            else:
                cute.arch.sync_threads()
            sA = storage.sA.get_tensor(a_smem_staged.outer, swizzle=a_smem_staged.inner)
            sB = storage.sB.get_tensor(b_smem_staged.outer, swizzle=b_smem_staged.inner)
            sB2 = storage.sB2.get_tensor(b_smem_staged.outer, swizzle=b_smem_staged.inner) \
                if cutlass.const_expr(self.hilo) else sB
            sout_addr = storage.sA.data_ptr().toint()
            gA = cute.local_tile(mA, (self.tile_m, self.tile_k), (pid_m, None))
            k_tiles = cute.size(gA, mode=[2])
            if cutlass.const_expr(self.wt):
                gB = cute.local_tile(mB, (self.tile_n, self.tile_k), (None, 0))
                gB2 = cute.local_tile(mB2, (self.tile_n, self.tile_k), (None, 0))
                kb_base = pid_n * k_tiles
            else:
                gB = cute.local_tile(mB, (self.tile_n, self.tile_k), (pid_n, None))
                gB2 = cute.local_tile(mB2, (self.tile_n, self.tile_k), (pid_n, None))
                kb_base = 0
            kt0 = (k_in * k_tiles) // self.ck
            kcnt = ((k_in + 1) * k_tiles) // self.ck - kt0
            tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(tma_a, n_in, cute.make_layout(self.cn), cute.group_modes(sA, 0, 2),
                                                          cute.group_modes(gA, 0, 2))
            b_cta_layout = cute.make_layout(self.cm)
            tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(tma_b, m_in, b_cta_layout, cute.group_modes(sB, 0, 2),
                                                          cute.group_modes(gB, 0, 2))
            tBsB2, tBgB2 = cute.nvgpu.cpasync.tma_partition(tma_b2, m_in, b_cta_layout, cute.group_modes(sB2, 0, 2),
                                                            cute.group_modes(gB2, 0, 2))
            b_mask = None
            a_mask = None
            clay = cute.make_layout((self.cm, self.cn, self.ck))
            if cutlass.const_expr(self.cm > 1):
                b_mask = cute.make_layout_image_mask(clay, (m_in, n_in, k_in), mode=0)
            if cutlass.const_expr(self.cn > 1):
                a_mask = cute.make_layout_image_mask(clay, (m_in, n_in, k_in), mode=1)
            if cutlass.const_expr(csize > 1):
                cute.arch.cluster_wait()
            else:
                cute.arch.sync_threads()
            if warp_idx < 4:
                cute.arch.setmaxregister_decrease(self.prod_regs)
                if warp_idx == 0:
                    prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                    npre = 0
                    if cutlass.const_expr(self.pdl):
                        npre = cutlass.min(self.stages, kcnt)
                        for _ in cutlass.range(npre, unroll=1):
                            mbar_spin(mainloop.sync_object_empty.get_barrier(prod_state.index).toint(), prod_state.phase)
                            mainloop.producer_acquire(prod_state, try_acquire_token=cutlass.Boolean(True))
                            bar = mainloop.producer_get_barrier(prod_state)
                            kt = kt0 + prod_state.count
                            if cutlass.const_expr(not (self.dbg & 2)):
                                cute.copy(tma_b, tBgB[(None, kb_base + kt)], tBsB[(None, prod_state.index)], tma_bar_ptr=bar,
                                          mcast_mask=b_mask, cache_policy=cpol)
                                if cutlass.const_expr(self.hilo):
                                    cute.copy(tma_b2, tBgB2[(None, kb_base + kt)], tBsB2[(None, prod_state.index)],
                                              tma_bar_ptr=bar, mcast_mask=b_mask, cache_policy=cpol)
                            mainloop.producer_commit(prod_state)
                            prod_state.advance()
                        cute.arch.griddepcontrol_wait()
                        if cutlass.const_expr(self.trigw):
                            cute.arch.griddepcontrol_launch_dependents()   # A5 TRIG-SWEEP: after warp 0's wait
                        a_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                        for _ in cutlass.range(npre, unroll=1):
                            bar = mainloop.producer_get_barrier(a_state)
                            if cutlass.const_expr(not (self.dbg & 1)):
                                cute.copy(tma_a, tAgA[(None, kt0 + a_state.count)], tAsA[(None, a_state.index)],
                                          tma_bar_ptr=bar, mcast_mask=a_mask)
                            a_state.advance()
                    for _ in cutlass.range(kcnt - npre, unroll=1):
                        mbar_spin(mainloop.sync_object_empty.get_barrier(prod_state.index).toint(), prod_state.phase)
                        mainloop.producer_acquire(prod_state, try_acquire_token=cutlass.Boolean(True))
                        bar = mainloop.producer_get_barrier(prod_state)
                        kt = kt0 + prod_state.count
                        if cutlass.const_expr(not (self.dbg & 1)):
                            cute.copy(tma_a, tAgA[(None, kt)], tAsA[(None, prod_state.index)], tma_bar_ptr=bar,
                                      mcast_mask=a_mask)
                        if cutlass.const_expr(not (self.dbg & 2)):
                            cute.copy(tma_b, tBgB[(None, kb_base + kt)], tBsB[(None, prod_state.index)], tma_bar_ptr=bar,
                                      mcast_mask=b_mask, cache_policy=cpol)
                            if cutlass.const_expr(self.hilo):
                                cute.copy(tma_b2, tBgB2[(None, kb_base + kt)], tBsB2[(None, prod_state.index)], tma_bar_ptr=bar,
                                          mcast_mask=b_mask, cache_policy=cpol)
                        mainloop.producer_commit(prod_state)
                        prod_state.advance()
                    if cutlass.const_expr(self.pdl and self.trigl):
                        cute.arch.griddepcontrol_launch_dependents()   # A5 TRIG-SWEEP: after warp 0's last load issue
                if cutlass.const_expr(csize > 1 and not (self.dbg & 4) and (self.red == 1 or mcast)):
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                if cutlass.const_expr(self.ar):   # R-BF16 RELAR: producer side of the post-mainloop cluster barrier
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
            else:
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
                    if cutlass.const_expr(not (self.dbg & 32)):
                        for kb in cutlass.range(num_kb, unroll_full=True):
                            crd = (None, None, kb, cons_state.index)
                            cute.gemm(tiled_mma, acc, tCrA[crd], tCrB[crd], acc)
                            if cutlass.const_expr(self.hilo):
                                cute.gemm(tiled_mma, acc, tCrA[crd], tCrB2[crd], acc)
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(1)
                    if i > 0:
                        mainloop.consumer_release(rel_state)
                        rel_state.advance()
                    cons_state.advance()
                cute.nvgpu.warpgroup.wait_group(0)
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(self.ar):   # R-BF16 RELAR: no peer writes into sB before every CTA left its mainloop
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                p_own = ((cw + 1) * self.ck - 1) // self.nw
                mine = p_own == k_in
                nu = self.R // 4
                tile_id = pid_m + pid_n * gdim_m
                ws_base = mWs.iterator.toint()
                slab = cutlass.Int64(nu * self.mma_threads * self.ub)
                if cutlass.const_expr(do_red and self.red == 0):
                    if cutlass.const_expr(self.ar):   # R-BF16 RELAR
                        recv_ptr = storage.sB.data_ptr()
                    else:
                        recv_ptr = storage.recv.data_ptr()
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
                        cute.arch.cluster_arrive()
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
                    cute.arch.cluster_arrive()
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
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                if cutlass.const_expr(not do_red):
                    mine = cw >= 0
                    w_lo = 0
                    w_hi = self.nw
                ep_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=self.mma_threads)
                ep_bar.arrive_and_wait()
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
                cpr = self.tile_n * self.eo // 16
                epc = 16 // self.eo
                r0 = w_lo * 16
                nchunks = (w_hi - w_lo) * 16 * cpr
                for j in cutlass.range(ct, nchunks, self.mma_threads, unroll=1):
                    row = r0 + j // cpr
                    cc = j % cpr
                    gm = pid_m * self.tile_m + row
                    gn = pid_n * self.tile_n + cc * epc
                    if gm < M and gn < N and not (self.dbg & 8):
                        copy_s2g_16(sout_addr + row * self.pitch + cc * 16,
                                    out_base + (cutlass.Int64(gm) * N + gn) * self.eo)
_B6_CAP = {}
_B6_OCC_PTX = """.version 8.0
.target sm_90a
.address_size 64
.visible .entry _b6_occ() .maxntid 384, 1, 1 { ret; }
"""
def _b6_capacity(cm, ck, smem):
 key = (cm, ck, smem)
 if key in _B6_CAP:
  return _B6_CAP[key]
 cap = None
 try:
  import cuda.bindings.driver as cu
  err, mod = cu.cuModuleLoadData(_B6_OCC_PTX.encode() + b"\0")
  err2, f = cu.cuModuleGetFunction(mod, b"_b6_occ")
  if int(err) == 0 and int(err2) == 0:
   smem = max(smem, 120 * 1024)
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
 except Exception as e:
  print(f"b6: occupancy query failed: {repr(e)[:120]}", flush=True)
 _B6_CAP[key] = cap
 return cap
def _b6_tile_w(w, tn, tk=64):
 n, k = w.shape
 npad = -(-n // tn) * tn
 if npad != n:
  w = torch.cat([w, w.new_zeros(npad - n, k)])
 return w.view(npad // tn, tn, k // tk, tk).permute(0, 2, 1, 3).contiguous().view(-1, tk)
def _b6_prepare(state, weights, layer, m, cfg):
 tm, tn, ck, cm, st = cfg[:5]
 cn = cfg[5] if len(cfg) > 5 else 1
 router = layer == "router"
 n, k = weights[layer].shape
 try:
  kern = B6Gemm4(tm, tn, ck, cm, st, hilo=router, out_f32=router, pb16=False, red=0, wt=True,
        cn=cn, pdl=_PDL and _B6PDL, ef=(layer == "unpooler"), trigw=_B6X == 1, trigl=_B6X == 2, ar=((layer, m) in _B6_AR), **_B6KW)
  mt = -(-(-(-m // tm)) // cm) * cm
  ctas = mt * (-(-(-(-n // tn)) // cn) * cn) * ck
  cap = _b6_capacity(cm * cn, ck, kern.pipe_bytes + kern.recv_bytes + 2048)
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
  ws = (state.setdefault("b6_ws_tsw", {}).setdefault((layer, tuple(cfg), _B6X), torch.zeros(64, dtype=torch.float32, device="cuda"))
     if _B6X else state.setdefault("b6_ws", torch.empty(64, dtype=torch.float32, device="cuda")))
  tw, tw2, tws = (from_dlpack(t, assumed_align=16) for t in (w, w2, ws))
  tx = from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=1)
  to = from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1)
  f = cute.compile(kern, tx, tw, tw2, to, tws, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
  state.setdefault("b6tsw" if _B6X else "b6", {})[(layer, tuple(cfg)) + ((("tsw", _B6X),) if _B6X else ())] = (f, tw, tw2, tws, router)
  if _CAPFIX & 1:
   state.setdefault("_keep", []).append(f)
  return True
 except Exception as e:
  print(f"b6: {layer} {cfg} failed: {repr(e)[:200]}", flush=True)
  return False
def _run_b6(cfg, state, layer, x, n):
 f, tw, tw2, tws, router = state["b6"][(layer, tuple(cfg))]
 alt = state.get("b6tsw", {}).get((layer, tuple(cfg)) + _tsw_b6tag(layer, x.shape[0])) if _TSW else None
 if alt is not None:
  f, tws = alt[0], alt[3]
 out = torch.empty((x.shape[0], n), dtype=torch.float32 if router else torch.bfloat16, device=x.device)
 tx = from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=1)
 to = from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1)
 f(tx, tw, tw2, to, tws, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
 return out


_CL_BF = 1
_CL_BF_STATES = {1: {'gl': [{'L': ('o',), 'T': (16,), 'st': 5, 'W': 0}, {'L': ('o',), 'T': (32,), 'st': 4, 'W': 0}]}}
_CL_BF_NAMES = {1: 'GLF', 2: 'GLA'}
_CL_WIN = -1
def _cl_knobs(s, fam, layer, m, call=False):
 for k in _CL_BF_STATES.get(s, {}).get(fam, ()):
  if layer in k.get("L", (layer,)) and m in k.get("T", (m,)) and not (call and k.get("W", _CL_WIN) != _CL_WIN):
   return k
 return None
def _c12_frag_map(device):
 t = torch.arange(128, device=device)
 r0 = 16 * (t // 32) + (t % 32) // 4
 c = t % 4
 rows = torch.stack([r0, r0, r0 + 8, r0 + 8, r0, r0, r0 + 8, r0 + 8], 1)
 cols = torch.stack([2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c + 8, 2 * c + 9, 2 * c + 8, 2 * c + 9], 1)
 return rows, cols
def _c12_encode(w, TK, EK=16):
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
 c3, sg = cd_g & 7, cd_g >> 3
 nb = c3[..., :4] | (c3[..., 4:] << 4) | (sg[..., :4] << 7) | (sg[..., [7, 4, 5, 6]] << 3)
 nb_p = nb.view(nrt, nkt, nkb // 4, 4, 128, 4).permute(0, 1, 2, 4, 3, 5).contiguous()
 lo_perm = lo_p.to(torch.uint8).view(-1).view(torch.int32).view(-1, 64).contiguous()
 nib_perm = nb_p.to(torch.uint8).view(-1).view(torch.int32).view(-1, 64).contiguous()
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
 Bv = (B + 7) // 8 * 8
 if Bv + 7 > 126:
  return None
 return lo_perm, nib_perm, B, ec, Bv
def _bucket(m):
 if m == 1:
  return 1
 for b in (8, 16, 32, 64, 128):
  if m <= b:
   return b
 return 256
def _mp(bucket):
 return 8 if bucket == 1 else bucket
TABLE = {
 ("router", 1): ("gl", (64, 128, 22, 3, 4)),
 ("router", 8): ("gl", (64, 128, 16, 4, 4)),
 ("router", 16): ("gl", (64, 128, 16, 4, 4)),
 ("router", 32): ("gl", (64, 128, 16, 4, 4)),
 ("router", 128): ("ws", (64, 64, 64, 16, 6, 4)),
 ("router", 256): ("ws", (64, 64, 64, 8, 6, 4)),
 ("unpooler", 1): ("gl", (64, 64, 22, 3, 4)),
 ("unpooler", 8): ("gl", (64, 128, 32, 2, 4)),
 ("unpooler", 16): ("gl", (64, 256, 1, 4, 4)),
 ("unpooler", 32): ("gl", (64, 256, 1, 4, 4)),
 ("o", 1): ("gl", (64, 256, 1, 3, 4)),
 ("o", 8): ("gl", (64, 256, 1, 3, 4)),
 ("o", 16): ("gl", (64, 256, 1, 5, 4)),
 ("o", 32): ("gl", (64, 256, 1, 3, 4)),
 ("qkv_gate", 1): ("gl", (64, 256, 1, 6, 4)),
 ("qkv_gate", 8): ("gl", (64, 256, 1, 6, 4)),
 ("qkv_gate", 16): ("gl", (64, 128, 8, 3, 4)),
 ("qkv_gate", 32): ("gl", (64, 256, 3, 4, 4)),
 ("pooler", 1): ("gl", (64, 256, 1, 6, 4)),
 ("pooler", 8): ("gl", (64, 256, 1, 6, 4)),
 ("pooler", 16): ("gl", (64, 128, 1, 8, 4)),
 ("pooler", 32): ("gl", (64, 128, 1, 8, 4)),
}
_RT32 = os.environ.get("D7_RT32", "1") == "1"
if _RT32:
 TABLE[("router", 32)] = ("gl", (64, 128, 32, 2, 4))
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
 ("unpooler", 8): ("c12", (8, 128, 8, 3)),
 ("unpooler", 16): ("c12", (16, 128, 2, 6)),
 ("unpooler", 32): ("c12", (32, 128, 2, 4)),
})
_B6_FALLBACK = dict(TABLE)
_B6_AR = {("pooler", 128)}
TABLE.update({
 ("qkv_gate", 128): ("b6", (128, 64, 3, 1, 7)),
 ("pooler", 128): ("b6", (128, 128, 2, 1, 7)),
 ("unpooler", 128): ("b6", (128, 64, 1, 1, 8)),
 ("o", 128): ("b6", (128, 64, 1, 1, 8)),
 ("router", 128): ("b6", (64, 32, 4, 1, 8)),
 ("qkv_gate", 256): ("b6", (128, 80, 2, 2, 7)),
 ("pooler", 256): ("b6", (128, 64, 1, 2, 9)),
 ("unpooler", 256): ("b6", (128, 128, 1, 2, 6)),
 **({("o", 256): ("b6", tuple(int(v) for v in os.environ["D7_O256"].split(",")))}
    if os.environ.get("D7_O256") else {}),
 ("router", 256): ("b6", (128, 32, 6, 1, 6)),
})
if os.environ.get("D7_B6S", "1") == "1":
 TABLE[("o", 256)] = ("b6s", (256, 5, 2))
_B6_ALT = {
 ("qkv_gate", 128): [(128, 64, 3, 1, 8), (128, 64, 2, 1, 9)],
 ("pooler", 128): [],
 ("unpooler", 128): [],
 ("o", 128): [],
 ("router", 128): [(64, 32, 4, 1, 8)],
 ("qkv_gate", 256): [(128, 80, 2, 2, 6), (128, 80, 2, 1, 6)],
 ("pooler", 256): [(128, 144, 2, 2, 6, 2), (128, 144, 2, 2, 6)],
 ("unpooler", 256): [],
 ("router", 256): [(128, 32, 6, 1, 6)],
}
_CAPFIX = int(os.environ.get("D7_CAPFIX", "3"))
_DESC = {}
_PDL = False
_PRENORM = os.environ.get("D7_PRENORM", "1") == "1"
_PN_TS = tuple(int(v) for v in os.environ.get("D7_PRENORM_T", "8,16").split(",") if v)
_PREW = os.environ.get("D6_PREW", "1") == "1"
_B6PDL = os.environ.get("D7_B6PDL", "1") == "1"
_TRIG_LAYERS = set(x for x in os.environ.get("D6_GLTRIG", "").split(",") if x)
_TRIGW_LAYERS = set(x for x in os.environ.get("D7_TRIGW", "o,pooler").split(",") if x)
def _set_pdl(on):
 global _PDL
 _PDL = bool(on)
_ACTIVE = {}
def _gl_wdesc(t, bn, bk):
 key = ("gl", t.data_ptr(), tuple(t.shape), bn, bk)
 d = _DESC.get(key)
 if d is None:
  d = _GlDesc.from_tensor(t, [bn, bk], gl.NVMMASharedLayout.get_default_for([bn, bk], gl.bfloat16))
  _DESC[key] = d
 return d
def _tl_wdesc(*a, **k):
 raise RuntimeError('trimmed')
def _run_c12(cfg, state, layer, x, n):
 f, lo, nib, ec, B, k_tiles, tg, tss, ssb = state["c12"][(layer, n, tuple(cfg))]
 if layer == "unpooler" and _TSW & _TSW_OK[0] & {16: 1, 32: 2}.get(_bucket(x.shape[0]), 0):
  f = state.get("c12tsw", {}).get((layer, n, tuple(cfg), _bucket(x.shape[0])), f)
 m = x.shape[0]
 out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 tx = from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=1)
 to = from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=1)
 f(lo, nib, tx, to, ec, tg, tss, cutlass.Int32(n), cutlass.Int32(k_tiles), cutlass.Int32(B * 0x01010101),
   cuda.CUstream(torch.cuda.current_stream().cuda_stream))
 state["pn_last"] = (m, ssb) if ssb is not None else None
 return out
def _run(impl, cfg, state, layer, x, n):
 if impl == "b6s":
  return _run_b6s(cfg, state, layer, x, n)
 if impl == "b6":
  return _run_b6(cfg, state, layer, x, n)
 if impl == "c12":
  return _run_c12(_stw_cfg(state, layer, x.shape[0], n, cfg), state, layer, x, n)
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
  if _CL_BF:
   kc = _cl_knobs(_CL_BF, "gl", layer, _bucket(m), True)
   stages = kc["st"] if kc is not None else stages
  x_desc = _GlDesc.from_tensor(x, [mp, bk], gl.NVMMASharedLayout.get_default_for([mp, bk], gl.bfloat16))
  if warps != 4:
   raise RuntimeError(f"gl: num_warps={warps} != 4 (_gl_skinny ring is single-warpgroup)")
  _gl_skinny[grid](_gl_wdesc(w, bn, bk), _gl_wdesc(w2, bn, bk), x_desc, state["ws_acc"], state["cnt"],
       out, m, n, k, SPLIT=split, KB_PER=kb_per, STAGES=stages, HILO=hilo,
       OUT_F32=hilo, num_warps=warps, PDL=_PDL, launch_pdl=_PDL, PREW=_PDL and _PREW,
       TRIG=_PDL and _PREW and layer in _TRIG_LAYERS, TRIGW=_PDL and layer in _TRIGW_LAYERS)
 else:
  x_desc = _TlDesc(x, [m, k], [k, 1], [mp, bk])
  _tl_skinny[grid](_tl_wdesc(w, bn, bk), _tl_wdesc(w2, bn, bk), x_desc, state["ws_acc"], state["cnt"],
       out, m, n, k, BN=bn, BK=bk, MP=mp, SPLIT=split, KB_PER=kb_per, HILO=hilo,
       OUT_F32=hilo, STAGES=stages, num_warps=warps)
 return out
def _run_ws(*a, **k):
 raise RuntimeError('trimmed')
_C12_ENC = {}
_C12XVAR = os.environ.get("D7_C12XVAR", "1") == "1"
_C12XPRE = int(os.environ.get("D7_C12XPRE", "1"))
_C12XNW = 255 if _C12XPRE == 0 else max(_C12XPRE, 0)
_C12XPRE_L = set(x for x in os.environ.get("D7_C12XPRE_L", "unpooler").split(",") if x)
_C12XPRE_T = set(int(x) for x in os.environ.get("D7_C12XPRE_T", "8").split(",") if x)
_C12EPV_SET = {("pooler", 8), ("pooler", 16), ("o", 8)}
_C12EPV_CUR = [False]
_C12EPV_OFF = set()
def _c12_prepare(state, weights, layer, m, cfg):
 tn, TK, ck, stages = cfg
 _C12EPV_CUR[0] = (layer, _bucket(m)) in _C12EPV_SET and (layer, _bucket(m)) not in _C12EPV_OFF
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
  pn = _PRENORM and layer == "pooler" and m in _PN_TS and n == 4096 and weights.get("pre_expert_norm") is not None
  if pn:
   gw = weights["pre_expert_norm"].to(torch.bfloat16).contiguous()
   ssb = torch.zeros((m, n // 32), dtype=torch.float32, device="cuda")
   tg, tss = from_dlpack(gw, assumed_align=16), from_dlpack(ssb, assumed_align=16)
   state.setdefault("_keep", []).extend([gw, ssb])
  else:
   tg = tss = tec
   ssb = None
  _xv = _C12XVAR and layer in _C12XPRE_L and m in _C12XPRE_T
  f = cute.compile(C12SplitKGemm(tn, TK, ck, stages, pdl=_PDL, acc_scale=2.0 ** (2 * (B - Bv)),
            trig0=(layer == "qkv_gate" and _QKVTRIG0), trigw=(layer in _TRIGW_LAYERS), prenorm=pn,
            xpre=(layer == "qkv_gate" and _QKVXF), xvar=_xv, **_C12KW),
       tlo, tnib, tx, to, tec, tg, tss, cutlass.Int32(n), cutlass.Int32(k // TK), cutlass.Int32(Bv * 0x01010101),
       cuda.CUstream(torch.cuda.current_stream().cuda_stream))
  state.setdefault("c12", {})[(layer, n, tuple(cfg))] = (f, tlo, tnib, tec, Bv, (k // TK) | ((_C12XNW << 16) if _xv else 0),
                  tg, tss, ssb)
  if _CAPFIX & 1:
   state.setdefault("_keep", []).append(f)
  state.setdefault("_keep", []).extend([lo, nib, ec])
  if _C12EPV_CUR[0]:
   state.setdefault("c12epv_on", set()).add((layer, _bucket(m)))
  _C12EPV_CUR[0] = False
  return True
 except Exception as e:
  if _C12EPV_CUR[0]:
   _C12EPV_CUR[0] = False
   _C12EPV_OFF.add((layer, _bucket(m)))
   print(f"c12: {layer} m={m} EPV epilogue off -> scalar epilogue ({type(e).__name__})", flush=True)
   return _c12_prepare(state, weights, layer, m, cfg)
  _C12EPV_CUR[0] = False
  print(f"c12: {layer} {cfg} failed: {repr(e)[:200]}", flush=True)
  return False
_STW_REL = {("qkv_gate", 32): (5, 1)}
def _stw_cfg(state, layer, m, n, cfg):
 a = _STW_REL.get((layer, _bucket(m)))
 if a is None or globals().get("_CL_WIN", -1) != a[1]:
  return cfg
 alt = tuple(cfg[:3]) + (a[0],)
 return alt if (layer, n, alt) in state.get("c12", {}) else cfg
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
 if impl == "c12" and state.get("c12", {}).get((layer, n, tuple(cfg)), (None,) * 9)[8] is not None:
  ref = ref * (1.0 + weights["pre_expert_norm"].double())
 for _ in range(2):
  out = _run(impl, cfg, state, layer, x, n)
 torch.cuda.synchronize()
 err = float((out.double() - ref).norm() / ref.norm())
 return err < (1e-5 if layer == "router" else 5e-3), err





_B6S_SRC = r"""
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;
struct alignas(64) CUtensorMap_st { unsigned long long opaque[16]; };
typedef CUtensorMap_st CUtensorMap;
#define TNW (TT / NWG)
#define W_BYTES 8192
#define STAGE_BYTES (W_BYTES + TT * 128)
#define RACC (TNW / 2)
#define CTH (128 * NWG)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t ph) {
  uint32_t ok = 0;
  while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                           : "=r"(ok) : "r"(b), "r"(ph) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi)); return r; }
WGMMA_FN
extern "C" __global__ void __launch_bounds__(128 * (NWG + 1), 1)
b6s_gemm(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW, uint16_t* __restrict__ out,
         int M, int N, int KT)
{
  extern __shared__ uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t bar_full = sbase + ST * STAGE_BYTES, bar_empty = bar_full + 8 * ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, pid_m = blockIdx.x, pid_n = blockIdx.y;
  if (tid == 0) {
    for (int s = 0; s < ST; s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar_full + 8 * s) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar_empty + 8 * s), "r"(4 * NWG) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (warp == 0) {
      uint32_t elect;
      asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }" : "=r"(elect));
      if (elect) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tmX) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tmW) : "memory");
        const int npre = PDL ? (KT < ST ? KT : ST) : 0, wrow0 = pid_n * KT * 64, xrow = pid_m * TT;
        int s = 0; uint32_t eph = 0;
        for (int kt = 0; kt < KT; kt++) {
          const uint32_t fb = bar_full + 8 * s, sw = sbase + s * STAGE_BYTES;
          if (kt >= ST) mbar_wait(bar_empty + 8 * s, eph);
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(STAGE_BYTES) : "memory");
          if (kt >= npre) tma_load(sw + W_BYTES, &tmX, fb, kt * 64, xrow);
          tma_load(sw, &tmW, fb, 0, wrow0 + kt * 64);
          if (PDL && kt == npre - 1) {      // W of the first stages is in flight: now the dependency
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            for (int j = 0; j <= kt; j++) tma_load(sbase + j * STAGE_BYTES + W_BYTES, &tmX, bar_full + 8 * j, j * 64, xrow);
          }
          if (++s == ST) { s = 0; if (kt >= 2 * ST - 1) eph ^= 1u; }
        }
      }
      __syncwarp();
    }
  } else {                 // consumer warpgroups: warpgroup g owns tokens [g * TNW, +TNW)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const int ct = tid - 128, cw = __shfl_sync(0xffffffffu, (ct >> 5) & 3, 0), cwg = __shfl_sync(0xffffffffu, ct >> 7, 0);
    float acc[RACC];
#pragma unroll
    for (int i = 0; i < RACC; i++) acc[i] = 0.f;
    const uint64_t da0 = desc_sw128(sbase), db0 = desc_sw128(sbase + W_BYTES + cwg * (TNW * 128));
    uint32_t fph = 0;
    for (int kb = 0; kb < KT; kb += ST) {
#pragma unroll
      for (int ss = 0; ss < ST; ss++) {
        const int kt = kb + ss;
        if (kt < KT) {
          mbar_wait(bar_full + 8 * ss, fph);
          asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
          for (int kk = 0; kk < 4; kk++)
            wgmma_ws(acc, da0 + (uint64_t)((ss * STAGE_BYTES) >> 4) + 2 * kk, db0 + (uint64_t)((ss * STAGE_BYTES) >> 4) + 2 * kk,
                     (kt > 0 || kk > 0) ? 1 : 0);
          asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
          asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
          if (kt > 0 && lane == 0)
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar_empty + 8 * ((ss + ST - 1) % ST)) : "memory");
          __syncwarp();
        }
      }
      fph ^= 1u;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("bar.sync 1, %0;" :: "n"(CTH) : "memory");        // every warpgroup is past its last smem read
    const int l8 = lane >> 3, lr = lane & 7;
#pragma unroll
    for (int j = 0; j < TNW / 8; j += 2) {   // D[64 W][TNW tok] -> stmatrix.trans -> smem [TT tok][64 W], 144 B rows
      const uint32_t a = sbase + (uint32_t)((cwg * TNW + 8 * (j + (l8 >> 1)) + lr) * 144 + (cw * 16 + (l8 & 1) * 8) * 2);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(a), "r"(pack_bf16(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf16(acc[4 * j + 2], acc[4 * j + 3])),
                      "r"(pack_bf16(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf16(acc[4 * j + 6], acc[4 * j + 7]))
                   : "memory");
    }
    asm volatile("bar.sync 1, %0;" :: "n"(CTH) : "memory");
    for (int c = ct; c < TT * 8; c += CTH) {
      const int r = c >> 3, ch = c & 7, t = pid_m * TT + r, n = pid_n * 64 + ch * 8;
      if (t < M && n < N) {
        uint32_t a, b, d, e;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(d), "=r"(e)
                     : "r"(sbase + (uint32_t)(r * 144 + ch * 16)) : "memory");
        asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)t * N + n), "r"(a), "r"(b), "r"(d), "r"(e)
                     : "memory");
      }
    }
  }
}
"""


def _b6s_wgmma(n):
 r = ", ".join(f"%{i}" for i in range(n // 2))
 o = ", ".join(f'"+f"(d[{i}])' for i in range(n // 2))
 return (f"__device__ __forceinline__ void wgmma_ws(float* d, uint64_t da, uint64_t db, int sc) {{\n"
   f"  asm volatile(\"{{ .reg .pred p; setp.ne.b32 p, %{n // 2 + 2}, 0; wgmma.mma_async.sync.aligned.m64n{n}k16"
   f".f32.bf16.bf16 {{{r}}}, %{n // 2}, %{n // 2 + 1}, p, 1, 1, 0, 0; }}\"\n    : {o}\n    : \"l\"(da), \"l\"(db), \"r\"(sc));\n}}\n")


def _b6s_tm(t, rows):
 """bf16 [R, C] row-major -> (CUtensorMap with box [rows, 64], 128B swizzle, OOB zero; ctypes view of it as a kernel arg)."""
 tm = _a4rt_check(cu.cuTensorMapEncodeTiled(
  cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), [cu.cuuint64_t(t.shape[1]), cu.cuuint64_t(t.shape[0])],
  [cu.cuuint64_t(t.stride(0) * 2)], [cu.cuuint32_t(64), cu.cuuint32_t(rows)], [cu.cuuint32_t(1), cu.cuuint32_t(1)],
  cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
  cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B, cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
  "cuTensorMapEncodeTiled")[0]
 return tm, (ctypes.c_uint8 * 128).from_address(tm.getPtr())


def _b6s_prepare(state, weights, layer, m, cfg):
 """cfg = (TT, ST, NWG). Always built with PDL=1: griddepcontrol.wait is a no-op without a programmatic launch."""
 tt, st, nwg = cfg
 try:
  w = state[layer]
  n, k = w.shape
  if n % 64 or k % 64 or tt % (16 * nwg):
   return False
  wt = w.view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)
  kern = _a4rt_build(_B6S_SRC.replace("WGMMA_FN", _b6s_wgmma(tt // nwg)), "b6s_gemm", dict(TT=tt, ST=st, NWG=nwg, PDL=1))
  state.setdefault("b6s", {})[(layer, tuple(cfg))] = (kern, wt, _b6s_tm(wt, 64), {}, st * (64 + tt) * 128 + 1024 + 16 * st)
  return True
 except Exception as e:
  print(f"b6s: {layer} {cfg} failed: {repr(e)[:200]}", flush=True)
  return False


def _run_b6s(cfg, state, layer, x, n):
 kern, wt, tmw, xmaps, smem = state["b6s"][(layer, tuple(cfg))]
 tt, st, nwg = cfg
 m, k = x.shape
 tmx = xmaps.get((x.data_ptr(), m))
 if tmx is None:
  tmx = xmaps[(x.data_ptr(), m)] = _b6s_tm(x, tt)
 out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 kern.launch((-(-m // tt), n // 64, 1), (128 * (nwg + 1),), smem, [tmx[1], tmw[1], out, m, n, k // 64], pdl=_PDL)
 return out

def _proj_prepare(weights):
 try:
  triton.set_allocator(_alloc)
 except Exception:
  pass
 state = {name: w.contiguous() for name, w in weights.items()}
 state["unpooler_slice"] = state["unpooler"][:1024]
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
  if impl == "b6s":
   ok = False
   if _b6s_prepare(state, weights, layer, m, cfg):
    try:
     ok, err = _check(state, weights, layer, m, "b6s", cfg)
    except Exception as e:
     ok, err = False, repr(e)[:200]
    if not ok:
     print(f"fallback: {layer} b={b} b6s {cfg} failed ({err})", flush=True)
   _ACTIVE[(layer, b)] = ("b6s", cfg) if ok else None
   continue
  if impl == "b6":
   done = False
   for c in [cfg] + _B6_ALT.get((layer, b), []):
    if _CUTE and _b6_prepare(state, weights, layer, m, c):
     try:
      ok, err = _check(state, weights, layer, m, "b6", c)
     except Exception as e:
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
   else:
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
   except Exception as e:
    ok, err = False, repr(e)[:200]
   if ok:
    _ACTIVE[(layer, b)] = (cand, cfg)
    break
   print(f"fallback: {layer} b={b} {cand} failed ({err})", flush=True)
 global _CL_BF, _CL_WIN
 _cl_prev = (_CL_BF, _CL_WIN)
 for s in _CL_BF_STATES:
  for (layer, b), act in list(_ACTIVE.items()):
   kg = _cl_knobs(s, "gl", layer, b) if act and act[0] == "gl" else None
   if kg is not None:
    try:
     _CL_BF, _CL_WIN = s, kg.get("W", -1)
     _check(state, weights, layer, 1 if b == 1 else b, "gl", act[1])
    except Exception as e:
     print(f"cl: gl {layer} b={b} state {s} warm-up failed: {repr(e)[:120]}", flush=True)
    finally:
     _CL_BF, _CL_WIN = _cl_prev
 if _C12XVAR:
  print(f"c12 xvar on {sorted(_C12XPRE_L)} at m {sorted(_C12XPRE_T)}: pre-wait weight stages {_C12XNW}", flush=True)
 print("active:", {f"{l}:{b}": (v[0] if v else "cublas") for (l, b), v in _ACTIVE.items()}, flush=True)
 return state
def _no_oob(impl, cfg, m):
 if impl == "b6":
  tm, cm = cfg[0], cfg[3]
  rows = -(-(-(-m // tm)) // cm) * cm * tm
  return rows == m
 return True
_GUARD = os.environ.get("D7_B6GUARD", "1") == "1"
def _proj_kernel_fn(data, state):
 cfg = data["config"]
 layer, x, n = cfg["layer"], data["x"], cfg["n"]
 m = x.shape[0]
 choice = _ACTIVE.get((layer, _bucket(m)))
 if choice is None or (_GUARD and (m > 256 or not _no_oob(choice[0], choice[1], m))):
  return _cublas(state, layer, x, n)
 return _run(choice[0], choice[1], state, layer, x, n)
LOG2E = 1.4426950408889634
P_OFFSET = 8.0
class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float
class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config
@triton.jit
def _online_update(sc, v8, m_i, l_i, acc):
    m_new = tl.maximum(m_i, tl.max(sc, axis=1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.math.exp2(m_i - m_use)
    p = tl.math.exp2(sc - m_use[:, None] + 8.0)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v8.to(tl.float16))
    return m_new, l_i, acc
def _attn_split_kernel(*a, **k):
 raise RuntimeError('trimmed')
def _combine_kernel(*a, **k):
 raise RuntimeError('trimmed')
@gluon.jit
def _g_idx(pt_row, t0, t_end, n, PAGE: gl.constexpr):
    t = t0 + n
    m = t < t_end
    if PAGE == 1:
        row = gl.load(pt_row + t, mask=m, other=0).to(gl.int64)
    else:
        row = gl.load(pt_row + t // PAGE, mask=m, other=0).to(gl.int64) * PAGE + (t % PAGE)
    return row
@gluon.jit
def _g_loader(pt_row, kc_ptr, vc_ptr, k0, k1, v0, v1, ready, empty, hp, t_begin, t_end, n_tiles,
              ROWB: gl.constexpr, PAGE: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr,
              LW: gl.constexpr):
    blk: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [LW, 1], [1, 0])
    n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, blk))
    c = gl.arange(0, 64, layout=gl.SliceLayout(0, blk))
    col0 = gl.expand_dims((hp * 128 + c).to(gl.int64), 0)
    col1 = col0 + 64
    idx0 = _g_idx(pt_row, t_begin, t_end, n, PAGE)
    idx1 = _g_idx(pt_row, t_begin + BLOCK_N, t_end, n, PAGE)
    for i in range(n_tiles):
        s = i % STAGES
        ph = (i // STAGES) & 1
        idx2 = _g_idx(pt_row, t_begin + (i + 2) * BLOCK_N, t_end, n, PAGE)
        tm = gl.expand_dims(t_begin + i * BLOCK_N + n < t_end, 1)
        base = gl.expand_dims(idx0 * ROWB, 1)
        mbarrier.wait(empty.index(s), ph ^ 1)
        async_copy.async_load(k0.index(s), kc_ptr + (base + col0), mask=tm)
        async_copy.async_load(k1.index(s), kc_ptr + (base + col1), mask=tm)
        async_copy.async_load(v0.index(s), vc_ptr + (base + col0), mask=tm)
        async_copy.async_load(v1.index(s), vc_ptr + (base + col1), mask=tm)
        async_copy.mbarrier_arrive(ready.index(s), increment_count=False)
        idx0 = idx1
        idx1 = idx2
@gluon.jit
def _g_consumer(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                t_begin, t_end, n_tiles, qk2, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, LIVE: gl.constexpr,
                FENCE_REL: gl.constexpr = True):
    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BLOCK_N, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    p_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2)
    v_l: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    m_i = gl.full([64], float("-inf"), gl.float32, layout=gl.SliceLayout(1, s_l))
    l_i = gl.zeros([64], gl.float32, layout=gl.SliceLayout(1, s_l))
    o = gl.zeros([64, 64], gl.float32, layout=o_l)
    s0 = gl.zeros([64, BLOCK_N], gl.float32, layout=s_l)
    ncol = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, s_l))
    for i in range(n_tiles):
        s = i % STAGES
        mbarrier.wait(ready.index(s), (i // STAGES) & 1)
        fence_async_shared()
        sacc = warpgroup_mma(q_smem, k_ring.index(s).permute((1, 0)), s0, use_acc=False, is_async=True)
        vh = vh_ring.index(i % 2)
        vh.store(v_ring.index(s).load(v_l).to(gl.float16))
        sacc = warpgroup_mma_wait(num_outstanding=0, deps=(sacc, ))
        if FENCE_REL:
            fence_async_shared()
        mbarrier.arrive(empty.index(s), count=1)
        if t_begin + (i + 1) * BLOCK_N <= t_end:
            sc = sacc
        else:
            tpos = t_begin + i * BLOCK_N + ncol
            sc = gl.where(gl.expand_dims(tpos < t_end, 0), sacc, float("-inf"))
        m_new = gl.maximum(m_i, gl.max(sc, axis=1) * qk2)
        m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = gl.exp2(m_i - m_use)
        p = gl.exp2(gl.fma(sc, gl.full_like(sc, qk2), gl.expand_dims(8.0 - m_use, 1)))
        l_i = l_i * alpha + gl.sum(p, axis=1)
        o = o * gl.expand_dims(gl.convert_layout(alpha, gl.SliceLayout(1, o_l)), 1)
        m_i = m_new
        if not FENCE_REL:
            fence_async_shared()
        o = warpgroup_mma(gl.convert_layout(p.to(gl.float16), p_l), vh, o, is_async=True)
        o = warpgroup_mma_wait(num_outstanding=0, deps=(o, ))
    rs = gl.arange(0, 64, layout=gl.SliceLayout(1, s_l))
    gl.store(ws_m_ptr + ws_base + rs, m_i, mask=rs < LIVE)
    gl.store(ws_l_ptr + ws_base + rs, l_i, mask=rs < LIVE)
    ro = gl.arange(0, 64, layout=gl.SliceLayout(1, o_l))
    co = gl.arange(0, 64, layout=gl.SliceLayout(0, o_l))
    gl.store(ws_o_ptr + gl.expand_dims((ws_base + ro) * 64, 1) + gl.expand_dims(co, 0), o,
             mask=gl.expand_dims(ro < LIVE, 1))
@gluon.jit
def _g_consumer1(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                 t_begin, t_end, n_tiles, qk2, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, LIVE: gl.constexpr,
                 FENCE_REL: gl.constexpr = True):
    _g_consumer(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                t_begin, t_end, n_tiles, qk2, BLOCK_N, STAGES, LIVE, FENCE_REL)
@gluon.jit
def _g_consumer_par(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                    t_begin, t_end, n_tiles, qk2, PAR: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr,
                    LIVE: gl.constexpr):
    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BLOCK_N, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    p_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2)
    v_l: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    m_i = gl.full([64], float("-inf"), gl.float32, layout=gl.SliceLayout(1, s_l))
    l_i = gl.zeros([64], gl.float32, layout=gl.SliceLayout(1, s_l))
    o = gl.zeros([64, 64], gl.float32, layout=o_l)
    s0 = gl.zeros([64, BLOCK_N], gl.float32, layout=s_l)
    ncol = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, s_l))
    it = 0
    for i in range(PAR, n_tiles, 2):
        s = i % STAGES
        mbarrier.wait(ready.index(s), (i // STAGES) & 1)
        fence_async_shared()
        sacc = warpgroup_mma(q_smem, k_ring.index(s).permute((1, 0)), s0, use_acc=False, is_async=True)
        vh = vh_ring.index(it % 2)
        vh.store(v_ring.index(s).load(v_l).to(gl.float16))
        sacc = warpgroup_mma_wait(num_outstanding=0, deps=(sacc, ))
        fence_async_shared()
        mbarrier.arrive(empty.index(s), count=1)
        if t_begin + (i + 1) * BLOCK_N <= t_end:
            sc = sacc
        else:
            tpos = t_begin + i * BLOCK_N + ncol
            sc = gl.where(gl.expand_dims(tpos < t_end, 0), sacc, float("-inf"))
        m_new = gl.maximum(m_i, gl.max(sc, axis=1) * qk2)
        m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = gl.exp2(m_i - m_use)
        p = gl.exp2(gl.fma(sc, gl.full_like(sc, qk2), gl.expand_dims(8.0 - m_use, 1)))
        l_i = l_i * alpha + gl.sum(p, axis=1)
        o = o * gl.expand_dims(gl.convert_layout(alpha, gl.SliceLayout(1, o_l)), 1)
        m_i = m_new
        o = warpgroup_mma(gl.convert_layout(p.to(gl.float16), p_l), vh, o, is_async=True)
        o = warpgroup_mma_wait(num_outstanding=0, deps=(o, ))
        it += 1
    rs = gl.arange(0, 64, layout=gl.SliceLayout(1, s_l))
    gl.store(ws_m_ptr + ws_base + rs, m_i, mask=rs < LIVE)
    gl.store(ws_l_ptr + ws_base + rs, l_i, mask=rs < LIVE)
    ro = gl.arange(0, 64, layout=gl.SliceLayout(1, o_l))
    co = gl.arange(0, 64, layout=gl.SliceLayout(0, o_l))
    gl.store(ws_o_ptr + gl.expand_dims((ws_base + ro) * 64, 1) + gl.expand_dims(co, 0), o,
             mask=gl.expand_dims(ro < LIVE, 1))
@gluon.jit
def _g_consumer_par1(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                     t_begin, t_end, n_tiles, qk2, PAR: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr,
                     LIVE: gl.constexpr):
    _g_consumer_par(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                    t_begin, t_end, n_tiles, qk2, PAR, BLOCK_N, STAGES, LIVE)
@gluon.jit
def _g_consumer_par2(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                     t_begin, t_end, n_tiles, qk2, PAR: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr,
                     LIVE: gl.constexpr):
    _g_consumer_par(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                    t_begin, t_end, n_tiles, qk2, PAR, BLOCK_N, STAGES, LIVE)
@gluon.jit
def _g_consumer_par3(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                     t_begin, t_end, n_tiles, qk2, PAR: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr,
                     LIVE: gl.constexpr):
    _g_consumer_par(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                    t_begin, t_end, n_tiles, qk2, PAR, BLOCK_N, STAGES, LIVE)
@gluon.jit
def _g_new_partial_mma(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, q_smem, kvh, b, k_scale, v_scale, qk2, eps, qkv_stride,
                       ws_m_ptr, ws_l_ptr, ws_o_ptr, slot,
                       HQ: gl.constexpr, HKV: gl.constexpr, L: gl.constexpr, ql: gl.constexpr):
    NP: gl.constexpr = 16
    jn = gl.arange(0, NP, layout=gl.SliceLayout(1, ql))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, ql))
    nm = gl.expand_dims(jn < L, 1)
    tok = gl.expand_dims((b * L + jn).to(gl.int64) * qkv_stride, 1) + gl.expand_dims(d, 0)
    kx = gl.load(qkv_ptr + tok + HQ * 64 + kvh * 64, mask=nm, other=0.0).to(gl.float32)
    vx = gl.load(qkv_ptr + tok + (HQ + HKV) * 64 + kvh * 64, mask=nm, other=0.0).to(gl.float32)
    loc = gl.load(loc_ptr + b * L + jn, mask=jn < L, other=0).to(gl.int64)
    k8 = (kx * gl.expand_dims(gl.rsqrt(gl.sum(kx * kx, axis=1) / 64 + eps), 1) / k_scale).to(gl.float8e4nv)
    v8 = (vx / v_scale).to(gl.float8e4nv)
    dst = gl.expand_dims(loc * (HKV * 64) + kvh * 64, 1) + gl.expand_dims(d, 0)
    gl.store(kc_ptr + dst, k8, mask=nm)
    gl.store(vc_ptr + dst, v8, mask=nm)
    kn_smem = gl.allocate_shared_memory(gl.float8e4nv, [NP, 64],
                                        gl.NVMMASharedLayout.get_default_for([NP, 64], gl.float8e4nv), k8)
    vn_smem = gl.allocate_shared_memory(gl.float16, [NP, 64],
                                        gl.NVMMASharedLayout.get_default_for([NP, 64], gl.float16), v8.to(gl.float16))
    fence_async_shared()
    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, NP, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    p_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2)
    sacc = warpgroup_mma(q_smem, kn_smem.permute((1, 0)), gl.zeros([64, NP], gl.float32, layout=s_l), use_acc=False)
    rs = gl.arange(0, 64, layout=gl.SliceLayout(1, s_l))
    cs = gl.arange(0, NP, layout=gl.SliceLayout(0, s_l))
    vis = (gl.expand_dims(cs, 0) <= gl.expand_dims(rs // 8, 1)) & gl.expand_dims(cs < L, 0)
    sc = gl.where(vis, sacc * qk2, float("-inf"))
    m = gl.max(sc, axis=1)
    p = gl.exp2(sc - gl.expand_dims(m, 1) + 8.0)
    l = gl.sum(p, axis=1)
    o = warpgroup_mma(gl.convert_layout(p.to(gl.float16), p_l), vn_smem, gl.zeros([64, 64], gl.float32, layout=o_l),
                      use_acc=False)
    live = rs < 8 * L
    gl.store(ws_m_ptr + slot + rs, m, mask=live)
    gl.store(ws_l_ptr + slot + rs, l, mask=live)
    ro = gl.arange(0, 64, layout=gl.SliceLayout(1, o_l))
    co = gl.arange(0, 64, layout=gl.SliceLayout(0, o_l))
    gl.store(ws_o_ptr + gl.expand_dims((slot + ro) * 64, 1) + gl.expand_dims(co, 0), o,
             mask=gl.expand_dims(ro < 8 * L, 1))
@gluon.jit
def _g_verify_full_kernel(qkv_ptr, seq_ptr, pt_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, ws_m_ptr, ws_l_ptr,
                          ws_o_ptr, pt_stride, qkv_stride, qk_scale, eps,
                          S: gl.constexpr, HP: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, L: gl.constexpr,
                          PAGE: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, LW: gl.constexpr,
                          num_warps: gl.constexpr, FENCE_REL: gl.constexpr = True, QUAD: gl.constexpr = False,
                          REGC: gl.constexpr = 120, REGL: gl.constexpr = 24):
    b = gl.program_id(0)
    s = gl.program_id(1)
    hp = gl.program_id(2)
    ROWB: gl.constexpr = HKV * 64
    LIVE: gl.constexpr = 8 * L
    seq = gl.load(seq_ptr + b)
    qk2 = qk_scale * gl.load(ksc_ptr)
    chunk = gl.cdiv(gl.cdiv(seq, S), BLOCK_N) * BLOCK_N
    t_begin = s * chunk
    t_end = gl.minimum(t_begin + chunk, seq)
    n_tiles = gl.cdiv(gl.maximum(t_end - t_begin, 0), BLOCK_N)
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    r = gl.arange(0, 64, layout=gl.SliceLayout(1, ql))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, ql))
    live = gl.expand_dims(r < LIVE, 1)
    off0 = gl.expand_dims((b * L + r // 8).to(gl.int64) * qkv_stride + (hp * 16 + r % 8) * 64, 1) + gl.expand_dims(d, 0)
    x0 = gl.load(qkv_ptr + off0, mask=live, other=0.0).to(gl.float32)
    x1 = gl.load(qkv_ptr + off0 + 512, mask=live, other=0.0).to(gl.float32)
    q_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 64], gl.float8e4nv)
    q0 = (x0 * gl.expand_dims(gl.rsqrt(gl.sum(x0 * x0, axis=1) / 64 + eps), 1)).to(gl.float8e4nv)
    q1 = (x1 * gl.expand_dims(gl.rsqrt(gl.sum(x1 * x1, axis=1) / 64 + eps), 1)).to(gl.float8e4nv)
    q0_smem = gl.allocate_shared_memory(gl.float8e4nv, [64, 64], q_layout, q0)
    q1_smem = gl.allocate_shared_memory(gl.float8e4nv, [64, 64], q_layout, q1)
    NSL: gl.constexpr = 2 * S + 1 if QUAD else S + 1
    slots = ((b * HP + hp) * NSL).to(gl.int64) * 128
    fence_async_shared()
    if s == S - 1:
        k_scale = gl.load(ksc_ptr)
        v_scale = gl.load(vsc_ptr)
        _g_new_partial_mma(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, q0_smem, hp * 2, b, k_scale, v_scale, qk2, eps,
                           qkv_stride, ws_m_ptr, ws_l_ptr, ws_o_ptr, slots + (NSL - 1) * 128, HQ, HKV, L, ql)
        _g_new_partial_mma(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, q1_smem, hp * 2 + 1, b, k_scale, v_scale, qk2, eps,
                           qkv_stride, ws_m_ptr, ws_l_ptr, ws_o_ptr, slots + (NSL - 1) * 128 + 64, HQ, HKV, L, ql)
    kv_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, 64], gl.float8e4nv)
    vh_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, 64], gl.float16)
    k0 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    k1 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    v0 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    v1 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    vh0 = gl.allocate_shared_memory(gl.float16, [2, BLOCK_N, 64], vh_layout)
    vh1 = gl.allocate_shared_memory(gl.float16, [2, BLOCK_N, 64], vh_layout)
    ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(ready.index(i), count=LW * 32)
        mbarrier.init(empty.index(i), count=2)
    fence_async_shared()
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    if QUAD:
        vh2 = gl.allocate_shared_memory(gl.float16, [2, BLOCK_N, 64], vh_layout)
        vh3 = gl.allocate_shared_memory(gl.float16, [2, BLOCK_N, 64], vh_layout)
        w0 = slots + (2 * s) * 128
        w1 = slots + (2 * s + 1) * 128
        gl.warp_specialize([
            (_g_consumer_par, (q0_smem, k0, v0, vh0, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, w0, t_begin, t_end,
                               n_tiles, qk2, 0, BLOCK_N, STAGES, LIVE)),
            (_g_consumer_par1, (q0_smem, k0, v0, vh1, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, w1, t_begin, t_end,
                                n_tiles, qk2, 1, BLOCK_N, STAGES, LIVE)),
            (_g_consumer_par2, (q1_smem, k1, v1, vh2, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, w0 + 64, t_begin,
                                t_end, n_tiles, qk2, 0, BLOCK_N, STAGES, LIVE)),
            (_g_consumer_par3, (q1_smem, k1, v1, vh3, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, w1 + 64, t_begin,
                                t_end, n_tiles, qk2, 1, BLOCK_N, STAGES, LIVE)),
            (_g_loader, (pt_row, kc_ptr, vc_ptr, k0, k1, v0, v1, ready, empty, hp, t_begin, t_end, n_tiles, ROWB,
                         PAGE, BLOCK_N, STAGES, LW)),
        ], [4, 4, 4, LW], [REGC, REGC, REGC, REGL])
    else:
        wsb = slots + s * 128
        gl.warp_specialize([
            (_g_consumer, (q0_smem, k0, v0, vh0, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, wsb, t_begin, t_end,
                           n_tiles, qk2, BLOCK_N, STAGES, LIVE, FENCE_REL)),
            (_g_consumer1, (q1_smem, k1, v1, vh1, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, wsb + 64, t_begin, t_end,
                            n_tiles, qk2, BLOCK_N, STAGES, LIVE, FENCE_REL)),
            (_g_loader, (pt_row, kc_ptr, vc_ptr, k0, k1, v0, v1, ready, empty, hp, t_begin, t_end, n_tiles, ROWB, PAGE,
                         BLOCK_N, STAGES, LW)),
        ], [4, LW], [232, 80])
def _g_decode_full_kernel(*a, **k):
 raise RuntimeError('trimmed')
@triton.jit
def _g_merge_kernel(ws_m_ptr, ws_l_ptr, ws_o_ptr, qkv_ptr, out_ptr, vsc_ptr, qkv_stride, eps,
                    NS: tl.constexpr, SP2: tl.constexpr, SB: tl.constexpr, HP: tl.constexpr, HQ: tl.constexpr,
                    HKV: tl.constexpr, L: tl.constexpr):
    b = tl.program_id(0)
    hp = tl.program_id(1)
    rr = tl.program_id(2)
    j = rr // 16
    kvl = (rr // 8) % 2
    g = rr % 8
    head = hp * 16 + kvl * 8 + g
    r = kvl * 64 + j * 8 + g
    d = tl.arange(0, 64)
    tok = (b * L + j).to(tl.int64)
    gt = tl.load(qkv_ptr + tok * qkv_stride + (HQ + 2 * HKV) * 64 + head * 64 + d).to(tl.float32)
    base = ((b * HP + hp) * NS).to(tl.int64)
    si = tl.arange(0, SP2)
    smk = si < NS
    ms = tl.load(ws_m_ptr + (base + si) * 128 + r, mask=smk, other=float("-inf"))
    ls = tl.load(ws_l_ptr + (base + si) * 128 + r, mask=smk, other=0.0)
    mx = tl.max(ms, axis=0)
    l = tl.sum(tl.where(smk, tl.math.exp2(ms - mx), 0.0) * ls, axis=0)
    o = tl.zeros([64], tl.float32)
    for s0 in tl.static_range(0, NS, SB):
        sc = s0 + tl.arange(0, SB)
        cm = sc < NS
        wc = tl.where(cm, tl.math.exp2(tl.load(ws_m_ptr + (base + sc) * 128 + r, mask=cm, other=float("-inf")) - mx), 0.0)
        oc = tl.load(ws_o_ptr + ((base + sc) * 128 + r)[:, None] * 64 + d[None, :], mask=cm[:, None], other=0.0)
        o += tl.sum(wc[:, None] * oc, axis=0)
    o = o / l * tl.load(vsc_ptr)
    ro = tl.rsqrt(tl.sum(o * o, axis=0) / 64 + eps)
    tl.store(out_ptr + tok * (HQ * 64) + head * 64 + d, (o * ro * tl.sigmoid(gt)).to(tl.bfloat16))
VERIFY_FULL = {"block_n": 128, "stages": 3, "lw": 4, "ctas": 132, "fence_rel": 1}
VERIFY_QUAD = {"min_work": 16, "block_n": 64, "stages": 6, "regc": 120, "regl": 24}
DECODE_FULL = {"block_n": 128, "stages": 3, "lw": 2, "ctas": 132}
def _full_gluon(data, swap_ab):
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 HQ, HKV = cfg["num_q_heads"], cfg["num_kv_heads"]
 HP = HKV // 2
 tune = DECODE_FULL if swap_ab else VERIFY_FULL
 qkv = data["qkv"]
 dev = qkv.device
 S = max(1, min(256, tune["ctas"] // (B * HP)))
 quad = (not swap_ab) and B * HP >= VERIFY_QUAD["min_work"]
 if quad:
  tune = dict(tune, **VERIFY_QUAD)
 NSL = 2 * S + 1 if quad else S + 1
 ws_m = torch.empty(B * HP * NSL * 128, dtype=torch.float32, device=dev)
 ws_l = torch.empty_like(ws_m)
 ws_o = torch.empty(B * HP * NSL * 128 * 64, dtype=torch.float32, device=dev)
 out = torch.empty((B, L, HQ * 64), dtype=torch.bfloat16, device=dev)
 qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
 qkv_stride = qkv.shape[-1]
 if swap_ab:
  _g_decode_full_kernel[(B, S, HP)](
   qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
   data["k_scale"], data["v_scale"], ws_m, ws_l, ws_o, data["page_table"].stride(0), qkv_stride, qk_scale,
   1e-5, S=S, HP=HP, HQ=HQ, HKV=HKV, L=L, PAGE=cfg["page_size"], BLOCK_N=tune["block_n"],
   STAGES=tune["stages"], LW=tune["lw"], num_warps=4)
 else:
  _g_verify_full_kernel[(B, S, HP)](
   qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
   data["k_scale"], data["v_scale"], ws_m, ws_l, ws_o, data["page_table"].stride(0), qkv_stride, qk_scale,
   1e-5, S=S, HP=HP, HQ=HQ, HKV=HKV, L=L, PAGE=cfg["page_size"], BLOCK_N=tune["block_n"],
   STAGES=tune["stages"], LW=tune["lw"], num_warps=4, FENCE_REL=bool(tune["fence_rel"]), QUAD=quad,
   REGC=tune.get("regc", 120), REGL=tune.get("regl", 24))
 sp2 = triton.next_power_of_2(NSL)
 _g_merge_kernel[(B, HP, 16 * L)](
  ws_m, ws_l, ws_o, qkv, out, data["v_scale"], qkv_stride, 1e-5,
  NS=NSL, SP2=sp2, SB=min(32, sp2), HP=HP, HQ=HQ, HKV=HKV, L=L, num_warps=1)
 return out
@gluon.jit
def _v1f_ld_acquire_s(p):
    return gl.inline_asm_elementwise("ld.acquire.gpu.global.b32 $0, [$1];", "=r,l", [p], dtype=gl.int32,
                                     is_pure=False, pack=1)
@gluon.jit
def _v1f_arrive_rel(cnt_ptr, lead):
    return gl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0;\n"
        "  @p atom.release.gpu.global.add.u32 $0, [$1], 1; }",
        "=r,l,r", [cnt_ptr + gl.zeros_like(lead.to(gl.int32)), lead.to(gl.int32)], dtype=gl.int32,
        is_pure=False, pack=1)
@gluon.jit
def _v1f_exit_add(cnt_ptr, lead):
    return gl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, -1;\n"
        "  @p atom.relaxed.gpu.global.add.u32 $0, [$1], 1; }",
        "=r,l,r", [cnt_ptr + 32 + gl.zeros_like(lead.to(gl.int32)), lead.to(gl.int32)], dtype=gl.int32,
        is_pure=False, pack=1)
@gluon.jit
def _v1f_exit_reset(cnt_ptr, old, S: gl.constexpr):
    last = (old == S - 1).to(gl.int32)
    return gl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0;\n"
        "  @p st.relaxed.gpu.global.u32 [$1], 0; @p st.relaxed.gpu.global.u32 [$1+128], 0; }",
        "=r,l,r", [cnt_ptr + gl.zeros_like(old), last], dtype=gl.int32, is_pure=False, pack=1)
@gluon.jit
def _v1f_hs_loader(pt_ptr, seq_ptr, kc_ptr, vc_ptr, kr, vr, ready, empty, k, h, seq_guess,
                   SH: gl.constexpr, ROWB: gl.constexpr, PAGE: gl.constexpr, BLOCK_N: gl.constexpr,
                   STAGES: gl.constexpr, LW: gl.constexpr, SPEC: gl.constexpr):
    blk: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [LW, 1], [1, 0])
    n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, blk))
    c = gl.arange(0, 64, layout=gl.SliceLayout(0, blk))
    col = gl.expand_dims((h * 64 + c).to(gl.int64), 0)
    if SPEC:
        chunk_g = gl.cdiv(gl.cdiv(seq_guess, SH), BLOCK_N) * BLOCK_N
        tb_g = k * chunk_g
        te_g = gl.minimum(tb_g + chunk_g, seq_guess)
        idx0 = _g_idx(pt_ptr, tb_g, te_g, n, PAGE)
        idx1 = _g_idx(pt_ptr, tb_g + BLOCK_N, te_g, n, PAGE)
        seq = gl.load(seq_ptr)
        chunk = gl.cdiv(gl.cdiv(seq, SH), BLOCK_N) * BLOCK_N
        t_begin = k * chunk
        t_end = gl.minimum(t_begin + chunk, seq)
        if seq != seq_guess:
            idx0 = _g_idx(pt_ptr, t_begin, t_end, n, PAGE)
            idx1 = _g_idx(pt_ptr, t_begin + BLOCK_N, t_end, n, PAGE)
    else:
        seq = gl.load(seq_ptr)
        chunk = gl.cdiv(gl.cdiv(seq, SH), BLOCK_N) * BLOCK_N
        t_begin = k * chunk
        t_end = gl.minimum(t_begin + chunk, seq)
        idx0 = _g_idx(pt_ptr, t_begin, t_end, n, PAGE)
        idx1 = _g_idx(pt_ptr, t_begin + BLOCK_N, t_end, n, PAGE)
    n_tiles = gl.cdiv(gl.maximum(t_end - t_begin, 0), BLOCK_N)
    for i in range(n_tiles):
        st = i % STAGES
        ph = (i // STAGES) & 1
        idx2 = _g_idx(pt_ptr, t_begin + (i + 2) * BLOCK_N, t_end, n, PAGE)
        tm = gl.expand_dims(t_begin + i * BLOCK_N + n < t_end, 1)
        base = gl.expand_dims(idx0 * ROWB, 1)
        mbarrier.wait(empty.index(st), ph ^ 1)
        async_copy.async_load(kr.index(st), kc_ptr + (base + col), mask=tm)
        async_copy.async_load(vr.index(st), vc_ptr + (base + col), mask=tm)
        async_copy.mbarrier_arrive(ready.index(st), increment_count=False)
        idx0 = idx1
        idx1 = idx2
@gluon.jit
def _v1f_t4x4w(x):
    return gl.inline_asm_elementwise(
        "{ .reg .b32 t0, t1, t2, t3;\n"
        "  prmt.b32 t0, $4, $5, 0x5140; prmt.b32 t1, $4, $5, 0x7362;\n"
        "  prmt.b32 t2, $6, $7, 0x5140; prmt.b32 t3, $6, $7, 0x7362;\n"
        "  prmt.b32 $0, t0, t2, 0x5410; prmt.b32 $1, t0, t2, 0x7632;\n"
        "  prmt.b32 $2, t1, t3, 0x5410; prmt.b32 $3, t1, t3, 0x7632; }",
        "=r,=r,=r,=r,r,r,r,r", [x], dtype=gl.int32, is_pure=True, pack=4)
@gluon.jit
def _v1f_vt_part(seq_ptr, vr, vt_ring, ready, empty, vh_ready, vh_empty, k,
                 SH: gl.constexpr, STAGES: gl.constexpr, NVH: gl.constexpr):
    seq = gl.load(seq_ptr)
    chunk = gl.cdiv(gl.cdiv(seq, SH), 128) * 128
    t_begin = k * chunk
    t_end = gl.minimum(t_begin + chunk, seq)
    n_tiles = gl.cdiv(gl.maximum(t_end - t_begin, 0), 128)
    cl: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [8, 0], [0, 8], [64, 0], [32, 0]], lane_bases=[[2, 0], [4, 0], [0, 1], [0, 2], [0, 4]],
        warp_bases=[[16, 0]], block_bases=[], shape=[128, 16])
    for j in range(n_tiles):
        st = j % STAGES
        sl = j % NVH
        mbarrier.wait(ready.index(st), (j // STAGES) & 1)
        mbarrier.wait(vh_empty.index(sl), ((j // NVH) & 1) ^ 1)
        vw = vr.index(st)._reinterpret(gl.int32, [128, 16], gl.NVMMASharedLayout(64, 32))
        vtx = _v1f_t4x4w(vw.load(cl))
        vty = gl.reshape(gl.permute(gl.reshape(vtx, [4, 2, 2, 4, 2, 16]), (2, 4, 5, 0, 1, 3)), [64, 32])
        vt_ring.index(sl)._reinterpret(gl.int32, [64, 32], gl.NVMMASharedLayout(128, 32)).store(vty)
        fence_async_shared()
        mbarrier.arrive(vh_ready.index(sl), count=1)
        mbarrier.arrive(empty.index(st), count=1)
@gluon.jit
def _v1f_h2(x):
    return gl.inline_asm_elementwise("cvt.rn.f16x2.f32 $0, $1, $1;", "=r,f", [x], dtype=gl.int32, is_pure=True,
                                     pack=1)
@gluon.jit
def _v1f_iexp8(s, c8, bh):
    return gl.inline_asm_elementwise(
        "{ .reg .b32 h0, h1, h2, h3, z;\n"
        "  mov.b32 z, 0x66006600;\n"
        "  cvt.rn.f16x2.f32 h0, $3, $2; cvt.rn.f16x2.f32 h1, $5, $4;\n"
        "  cvt.rn.f16x2.f32 h2, $7, $6; cvt.rn.f16x2.f32 h3, $9, $8;\n"
        "  fma.rn.f16x2 h0, h0, $10, $18; fma.rn.f16x2 h1, h1, $12, $20;\n"
        "  fma.rn.f16x2 h2, h2, $14, $22; fma.rn.f16x2 h3, h3, $16, $24;\n"
        "  max.f16x2 h0, h0, z; max.f16x2 h1, h1, z; max.f16x2 h2, h2, z; max.f16x2 h3, h3, z;\n"
        "  prmt.b32 $0, h0, h2, 0x6420; prmt.b32 $1, h1, h3, 0x6420; }",
        "=r,=r,f,f,f,f,f,f,f,f,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r", [s, c8, bh], dtype=gl.int8, is_pure=True, pack=8)
@gluon.jit
def _v1f_hs_cons(qkv_ptr, seq_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, q_smem, kn_smem, vn_smem, kr, vr,
                 cnt_ptr, vt_ring, vh_ready, vh_empty, ones8, xo, xm, xl, xbar, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, k,
                 h, qkv_stride, qk_scale,
                 eps, P: gl.constexpr, SH: gl.constexpr, NSH: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr,
                 L: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, NVH: gl.constexpr, PW: gl.constexpr = False):
    LIVE: gl.constexpr = 8 * L
    seq = gl.load(seq_ptr)
    k_scale = gl.load(ksc_ptr)
    qk2 = qk_scale * k_scale
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    r = gl.arange(0, 64, layout=gl.SliceLayout(1, ql))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, ql))
    offq = gl.expand_dims((r // 8).to(gl.int64) * qkv_stride + (h * 8 + r % 8) * 64, 1) + gl.expand_dims(d, 0)
    if PW:   # AT2 V1FPW
        gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)
    x = gl.load(qkv_ptr + offq, mask=gl.expand_dims(r < LIVE, 1), other=0.0).to(gl.float32)
    q_smem.store((x * gl.expand_dims(gl.rsqrt(gl.sum(x * x, axis=1) / 64 + eps), 1)).to(gl.float8e4nv))
    fence_async_shared()
    chunk = gl.cdiv(gl.cdiv(seq, SH), BLOCK_N) * BLOCK_N
    t_begin = k * chunk
    t_end = gl.minimum(t_begin + chunk, seq)
    n_tiles = gl.cdiv(gl.maximum(t_end - t_begin, 0), BLOCK_N)
    if P == 0:
        if k == SH - 1:
            v_scale = gl.load(vsc_ptr)
            NP: gl.constexpr = 16
            jn = gl.arange(0, NP, layout=gl.SliceLayout(1, ql))
            nm = gl.expand_dims(jn < L, 1)
            tok = gl.expand_dims(jn.to(gl.int64) * qkv_stride, 1) + gl.expand_dims(d, 0)
            kx = gl.load(qkv_ptr + tok + HQ * 64 + h * 64, mask=nm, other=0.0).to(gl.float32)
            vx = gl.load(qkv_ptr + tok + (HQ + HKV) * 64 + h * 64, mask=nm, other=0.0).to(gl.float32)
            loc = gl.load(loc_ptr + jn, mask=jn < L, other=0).to(gl.int64)
            k8 = (kx * gl.expand_dims(gl.rsqrt(gl.sum(kx * kx, axis=1) / 64 + eps), 1) / k_scale).to(gl.float8e4nv)
            v8 = (vx / v_scale).to(gl.float8e4nv)
            dst = gl.expand_dims(loc * (HKV * 64) + h * 64, 1) + gl.expand_dims(d, 0)
            gl.store(kc_ptr + dst, k8, mask=nm)
            gl.store(vc_ptr + dst, v8, mask=nm)
            kn_smem.store(k8)
            vn_smem.store(v8.to(gl.float16))
            fence_async_shared()
            sn_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1],
                                                           instr_shape=[16, NP, 32])
            on_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1],
                                                           instr_shape=[16, 64, 16])
            pn_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=on_l, k_width=2)
            sn = warpgroup_mma(q_smem, kn_smem.permute((1, 0)), gl.zeros([64, NP], gl.float32, layout=sn_l),
                               use_acc=False)
            rn = gl.arange(0, 64, layout=gl.SliceLayout(1, sn_l))
            cn = gl.arange(0, NP, layout=gl.SliceLayout(0, sn_l))
            vis = (gl.expand_dims(cn, 0) <= gl.expand_dims(rn // 8, 1)) & gl.expand_dims(cn < L, 0)
            scn = gl.where(vis, sn * qk2, float("-inf"))
            mn = gl.max(scn, axis=1)
            pn = gl.exp2(scn - gl.expand_dims(mn, 1) + 8.0)
            ln = gl.sum(pn, axis=1)
            on = warpgroup_mma(gl.convert_layout(pn.to(gl.float16), pn_l), vn_smem,
                               gl.zeros([64, 64], gl.float32, layout=on_l), use_acc=False)
            gl.store(ws_m_ptr + (h * 64 + rn) * NSH + SH, mn, mask=rn < LIVE)
            gl.store(ws_l_ptr + (h * 64 + rn) * NSH + SH, ln, mask=rn < LIVE)
            ron = gl.arange(0, 64, layout=gl.SliceLayout(1, on_l))
            con = gl.arange(0, 64, layout=gl.SliceLayout(0, on_l))
            gl.store(ws_o_ptr + gl.expand_dims((SH * 128 + h * 64 + ron) * 64, 1)
                     + gl.expand_dims((con % 4) * 16 + con // 4, 0), on, mask=gl.expand_dims(ron < LIVE, 1))
    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BLOCK_N, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
    p_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=4)
    o8_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 32])
    p8_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o8_l, k_width=4)
    gl.static_assert(BLOCK_N == 128)
    m_i = gl.full([64], float("-inf"), gl.float32, layout=gl.SliceLayout(1, s_l))
    l_i = gl.zeros([64], gl.float32, layout=gl.SliceLayout(1, s_l))
    o = gl.zeros([64, 64], gl.float32, layout=o_l)
    s0 = gl.zeros([64, BLOCK_N], gl.float32, layout=s_l)
    ncol = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, s_l))
    qa = q_smem.load(gl.DotOperandLayout(operand_index=0, parent=s_l, k_width=4))
    c8 = gl.expand_dims(_v1f_h2(gl.full([64], 8.0, gl.float32, layout=gl.SliceLayout(1, s_l)) * qk2), 1)
    z8 = gl.zeros([64, 8], gl.float32, layout=o8_l)
    for i in range(P, n_tiles, 2):
        st = i % STAGES
        mbarrier.wait(ready.index(st), (i // STAGES) & 1)
        fence_async_shared()
        sacc = warpgroup_mma(qa, kr.index(st).permute((1, 0)), s0, use_acc=False, is_async=True)
        sacc = warpgroup_mma_wait(num_outstanding=0, deps=(sacc, ))
        fence_async_shared()
        mbarrier.arrive(empty.index(st), count=1)
        if t_begin + (i + 1) * BLOCK_N <= t_end:
            sc = sacc
        else:
            tpos = t_begin + i * BLOCK_N + ncol
            sc = gl.where(gl.expand_dims(tpos < t_end, 0), sacc, float("-inf"))
        m_new = gl.maximum(m_i, gl.max(sc, axis=1) * qk2)
        m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = gl.exp2(m_i - m_use)
        bh = gl.expand_dims(_v1f_h2(8.0 * (8.0 - m_use) + 1591.5), 1)
        t8 = _v1f_iexp8(sc, c8, bh)
        t8 = gl.reshape(gl.permute(gl.reshape(t8, [4, 2, 8, 8, 2, 8]), (0, 4, 2, 3, 1, 5)), [64, BLOCK_N])
        p8 = t8.to(gl.float8e4nv, bitcast=True)
        o = o * gl.expand_dims(gl.convert_layout(alpha, gl.SliceLayout(1, o_l)), 1)
        m_i = m_new
        pp = gl.reshape(gl.permute(gl.reshape(p8, [64, 4, 2, 2, 4, 2]), (0, 1, 2, 4, 3, 5)), [64, 128])
        vt = vt_ring.index(i % NVH)
        mbarrier.wait(vh_ready.index(i % NVH), (i // NVH) & 1)
        o = warpgroup_mma(gl.convert_layout(pp, p_l), vt.permute((1, 0)), o, is_async=True)
        lt = warpgroup_mma(gl.convert_layout(pp, p8_l), ones8.permute((1, 0)), z8, use_acc=False, is_async=True)
        o, lt = warpgroup_mma_wait(num_outstanding=0, deps=(o, lt))
        l_i = l_i * alpha + gl.convert_layout(gl.max(lt, axis=1), gl.SliceLayout(1, s_l))
        mbarrier.arrive(vh_empty.index(i % NVH), count=1)
    if P == 0:
        xm.store(m_i)
        xl.store(l_i)
        xo.store(o)
        mbarrier.arrive(xbar, count=1)
    else:
        mbarrier.wait(xbar, 0)
        m1 = xm.load(gl.SliceLayout(1, s_l))
        l1 = xl.load(gl.SliceLayout(1, s_l))
        o1 = xo.load(o_l)
        mm = gl.maximum(m_i, m1)
        mu = gl.where(mm == float("-inf"), 0.0, mm)
        a0 = gl.exp2(m_i - mu)
        a1 = gl.exp2(m1 - mu)
        l_i = l_i * a0 + l1 * a1
        o = o * gl.expand_dims(gl.convert_layout(a0, gl.SliceLayout(1, o_l)), 1) \
            + o1 * gl.expand_dims(gl.convert_layout(a1, gl.SliceLayout(1, o_l)), 1)
        rs = gl.arange(0, 64, layout=gl.SliceLayout(1, s_l))
        ro = gl.arange(0, 64, layout=gl.SliceLayout(1, o_l))
        co = gl.arange(0, 64, layout=gl.SliceLayout(0, o_l))
        gl.store(ws_o_ptr + gl.expand_dims((k * 128 + h * 64 + ro) * 64, 1) + gl.expand_dims(co, 0), o,
                 mask=gl.expand_dims(ro < LIVE, 1))
        gl.store(ws_m_ptr + (h * 64 + rs) * NSH + k, mm, mask=rs < LIVE)
        gl.store(ws_l_ptr + (h * 64 + rs) * NSH + k, l_i, mask=rs < LIVE)
        gl.barrier()
        tl1: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
        _v1f_arrive_rel(cnt_ptr, gl.arange(0, 128, layout=tl1) == 0)
@gluon.jit
def _v1f_hs_cons1(qkv_ptr, seq_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, q_smem, kn_smem, vn_smem, kr, vr,
                  cnt_ptr, vt_ring, vh_ready, vh_empty, ones8, xo, xm, xl, xbar, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, k,
                  h, qkv_stride, qk_scale,
                  eps, P: gl.constexpr, SH: gl.constexpr, NSH: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr,
                  L: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, NVH: gl.constexpr, PW: gl.constexpr = False):
    _v1f_hs_cons(qkv_ptr, seq_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, q_smem, kn_smem, vn_smem, kr, vr,
                 cnt_ptr, vt_ring, vh_ready, vh_empty, ones8, xo, xm, xl, xbar, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, k,
                 h, qkv_stride, qk_scale,
                 eps, P, SH, NSH, HQ, HKV, L, BLOCK_N, STAGES, NVH, PW)
@gluon.jit
def _v1f_merge_row_hs(ws_m_ptr, ws_l_ptr, ws_o_ptr, out_ptr, sg, v_scale, eps, r, dout,
                      NS: gl.constexpr, HQ: gl.constexpr, ol: gl.constexpr):
    NA: gl.constexpr = 64
    NB: gl.constexpr = 8
    gl.static_assert(NS <= NA + NB)
    sa = gl.arange(0, NA, layout=gl.SliceLayout(1, ol))
    sb = NA + gl.arange(0, NB, layout=gl.SliceLayout(1, ol))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, ol))
    ra = sa.to(gl.int64) * 128 + r
    rb = sb.to(gl.int64) * 128 + r
    mkb = sb < NS
    oa = gl.load(ws_o_ptr + gl.expand_dims(ra * 64, 1) + gl.expand_dims(d, 0), cache_modifier=".cg")
    ob = gl.load(ws_o_ptr + gl.expand_dims(rb * 64, 1) + gl.expand_dims(d, 0), mask=gl.expand_dims(mkb, 1),
                 other=0.0, cache_modifier=".cg")
    ma = gl.load(ws_m_ptr + r * NS + sa, cache_modifier=".cg")
    la = gl.load(ws_l_ptr + r * NS + sa, cache_modifier=".cg")
    mb = gl.load(ws_m_ptr + r * NS + sb, mask=mkb, other=float("-inf"), cache_modifier=".cg")
    lb = gl.load(ws_l_ptr + r * NS + sb, mask=mkb, other=0.0, cache_modifier=".cg")
    mx = gl.maximum(gl.max(ma, axis=0), gl.max(mb, axis=0))
    wa = gl.exp2(ma - mx)
    wb = gl.where(mkb, gl.exp2(mb - mx), 0.0)
    lt = gl.sum(wa * la, axis=0) + gl.sum(wb * lb, axis=0)
    o = gl.sum(oa * gl.expand_dims(wa, 1), axis=0) + gl.sum(ob * gl.expand_dims(wb, 1), axis=0)
    o = o * (v_scale / lt)
    ro = gl.rsqrt(gl.sum(o * o, axis=0) / 64 + eps)
    j = (r % 64) // 8
    head = (r // 64) * 8 + r % 8
    gl.store(out_ptr + j * (HQ * 64) + head * 64 + dout, (o * ro * sg).to(gl.bfloat16))
@gluon.jit
def _v1f_hs_kernel(qkv_ptr, seq_ptr, pt_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, ws_m_ptr, ws_l_ptr,
                   ws_o_ptr, cnt_ptr, out_ptr, seq_guess, qkv_stride, qk_scale, eps,
                   S: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, L: gl.constexpr,
                   PAGE: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, LW: gl.constexpr,
                   num_warps: gl.constexpr, SPEC: gl.constexpr = False, NVH: gl.constexpr = 4, PDL: gl.constexpr = False, PDLW: gl.constexpr = 0):
    if PDL:
        if PDLW == 0:   # AT2 V1FPW / V1FPN: the consumer partitions wait instead
            gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)
        if PDLW < 2:   # AT2 V1FPN (PDLW 2): no trigger, o-proj launches at V1F's end as in v49fix2
            gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
                                      is_pure=False, pack=1)
    s = gl.program_id(1)
    SH: gl.constexpr = S // 2
    NSH: gl.constexpr = SH + 1
    h = s // SH
    k = s % SH
    ROWB: gl.constexpr = HKV * 64
    q_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 64], gl.float8e4nv)
    q0_smem = gl.allocate_shared_memory(gl.float8e4nv, [64, 64], q_layout)
    q1_smem = gl.allocate_shared_memory(gl.float8e4nv, [64, 64], q_layout)
    kn_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([16, 64], gl.float8e4nv)
    vn_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([16, 64], gl.float16)
    kn = gl.allocate_shared_memory(gl.float8e4nv, [16, 64], kn_layout)
    vn = gl.allocate_shared_memory(gl.float16, [16, 64], vn_layout)
    kv_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, 64], gl.float8e4nv)
    kr = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    vr = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    vt_ring = gl.allocate_shared_memory(gl.float8e4nv, [NVH, 64, BLOCK_N],
                                        gl.NVMMASharedLayout.get_default_for([64, BLOCK_N], gl.float8e4nv))
    vh_ready = gl.allocate_shared_memory(gl.int64, [NVH, 1], mbarrier.MBarrierLayout())
    vh_empty = gl.allocate_shared_memory(gl.int64, [NVH, 1], mbarrier.MBarrierLayout())
    ones8 = gl.allocate_shared_memory(gl.float8e4nv, [8, BLOCK_N],
                                      gl.NVMMASharedLayout.get_default_for([8, BLOCK_N], gl.float8e4nv))
    ones8.store(gl.full([8, BLOCK_N], 1.0, gl.float8e4nv, layout=gl.BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])))
    x_layout: gl.constexpr = gl.SwizzledSharedLayout(2, 1, 8, order=[1, 0])
    x1_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    xo = gl.allocate_shared_memory(gl.float32, [64, 64], x_layout)
    xm = gl.allocate_shared_memory(gl.float32, [64], x1_layout)
    xl = gl.allocate_shared_memory(gl.float32, [64], x1_layout)
    ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    xbar = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(ready.index(i), count=LW * 32)
        mbarrier.init(empty.index(i), count=2)
    for i in gl.static_range(NVH):
        mbarrier.init(vh_ready.index(i), count=1)
        mbarrier.init(vh_empty.index(i), count=1)
    mbarrier.init(xbar.index(0), count=1)
    fence_async_shared()
    gl.warp_specialize([
        (_v1f_hs_cons, (qkv_ptr, seq_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, q0_smem, kn, vn, kr, vr, cnt_ptr,
                        vt_ring, vh_ready, vh_empty, ones8, xo, xm, xl, xbar.index(0), ready, empty, ws_m_ptr, ws_l_ptr,
                        ws_o_ptr, k, h, qkv_stride, qk_scale, eps, 0, SH, NSH, HQ, HKV, L, BLOCK_N, STAGES, NVH, PDLW)),
        (_v1f_hs_cons1, (qkv_ptr, seq_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, q1_smem, kn, vn, kr, vr, cnt_ptr,
                         vt_ring, vh_ready, vh_empty, ones8, xo, xm, xl, xbar.index(0), ready, empty, ws_m_ptr, ws_l_ptr,
                         ws_o_ptr, k, h, qkv_stride, qk_scale, eps, 1, SH, NSH, HQ, HKV, L, BLOCK_N, STAGES, NVH, PDLW)),
        (_v1f_hs_loader, (pt_ptr, seq_ptr, kc_ptr, vc_ptr, kr, vr, ready, empty, k, h, seq_guess, SH, ROWB, PAGE,
                          BLOCK_N, STAGES, LW, SPEC)),
        (_v1f_vt_part, (seq_ptr, vr, vt_ring, ready, empty, vh_ready, vh_empty, k, SH, STAGES, NVH)),
    ], [4, LW, 2], [208, 40, 96])
    ol: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [1, 4], [1, 0])
    tl1: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    lead = gl.arange(0, 128, layout=tl1) == 0
    if s < 16 * L:
        v_scale = gl.load(vsc_ptr)
        dd = gl.arange(0, 64, layout=gl.SliceLayout(0, ol))
        dd = (dd % 16) * 4 + dd // 16
        j = (s % 64) // 8
        head = (s // 64) * 8 + s % 8
        gt = gl.load(qkv_ptr + j * qkv_stride + (HQ + 2 * HKV) * 64 + head * 64 + dd).to(gl.float32)
        sg = 1.0 / (1.0 + gl.exp(-gt))
        c = _v1f_ld_acquire_s(cnt_ptr)
        while c < S:
            c = _v1f_ld_acquire_s(cnt_ptr)
        old = _v1f_exit_add(cnt_ptr, lead)
        _v1f_merge_row_hs(ws_m_ptr, ws_l_ptr, ws_o_ptr, out_ptr, sg, v_scale, eps, s, dd, NSH, HQ, ol)
        _v1f_exit_reset(cnt_ptr, old, S)
    else:
        old = _v1f_exit_add(cnt_ptr, lead)
        _v1f_exit_reset(cnt_ptr, old, S)
_V1F_CNT = {}
_V1F_OK = {}
V1F = {"block_n": 128, "stages": 6, "lw": 4, "spec": 1}
def _v1f_counter(dev):
 key = str(dev)
 if key not in _V1F_CNT:
  _V1F_CNT[key] = torch.zeros(64, dtype=torch.int32, device=dev)
 return _V1F_CNT[key]
def _v1f_ok(cfg, dev):
 if not (cfg["batch"] == 1 and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16 and cfg["q_len"] == 8
   and cfg["window"] == 0 and cfg["head_dim"] == 64):
  return 0
 key = str(dev)
 if key not in _V1F_OK:
  nsm = torch.cuda.get_device_properties(dev).multi_processor_count
  S = min(132, nsm)
  S -= S % 2
  _V1F_OK[key] = S if S >= 128 else 0
 return _V1F_OK[key]
def _v1f_full_bs1(data, S):
 cfg = data["config"]
 L, HQ, HKV = cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
 qkv = data["qkv"]
 dev = qkv.device
 NSH = S // 2 + 1
 ws_m = torch.empty(128 * NSH, dtype=torch.float32, device=dev)
 ws_l = torch.empty_like(ws_m)
 ws_o = torch.empty(NSH * 128 * 64, dtype=torch.float32, device=dev)
 out = torch.empty((1, L, HQ * 64), dtype=torch.bfloat16, device=dev)
 pt = data["page_table"]
 spec = cfg["page_size"] == 1 and V1F["spec"]
 _v1f_hs_kernel[(1, S, 1)](
  qkv, data["seq_lens"], pt, data["cache_loc"], data["k_cache"], data["v_cache"],
  data["k_scale"], data["v_scale"], ws_m, ws_l, ws_o, _v1f_counter(dev), out,
  pt.shape[1] - L if spec else 0, qkv.shape[-1], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, 1e-5,
  S=S, HQ=HQ, HKV=HKV, L=L, PAGE=cfg["page_size"], BLOCK_N=V1F["block_n"], STAGES=V1F["stages"],
  LW=V1F["lw"], num_warps=4, SPEC=bool(spec), PDL=_ATTN_PDL, launch_pdl=_ATTN_PDL,
  **({'PDLW': 2 if _AT_SMALL & 16 else 1} if _ATTN_PDL and _AT_SMALL & 20 else {}))
 return out
_V1F_FAILED = set()
def _v1f_or_base(data):
 cfg = data["config"]
 dev = data["qkv"].device
 S = _v1f_ok(cfg, dev)
 key = (str(dev), cfg["page_size"])
 if S and key not in _V1F_FAILED:
  try:
   return _v1f_full_bs1(data, S)
  except Exception as e:
   print(f"[v1f] fused bs1 verify-full kernel unavailable ({str(e).splitlines()[0][:160]!r}); base path")
   _V1F_FAILED.add(key)
 return _full_gluon(data, False)
_INV_FREQ = {}
_TICKETS = {}
TICKETS = 1 << 16
ROPE_POS = 1 << 21
def _inv_freq(theta, device):
 key = (theta, str(device))
 if key not in _INV_FREQ:
  inv = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
  ang = torch.arange(ROPE_POS, device=device).float()[:, None] * inv
  _INV_FREQ[key] = torch.cat([ang.cos(), ang.sin()], -1).contiguous()
 return _INV_FREQ[key]
def _tickets(*a, **k):
 raise RuntimeError('trimmed')
@triton.jit
def _slide_v_kernel(qkv_ptr, seq_ptr, pt_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, cs_ptr,
                    ws_m_ptr, ws_l_ptr, ws_o_ptr, out_ptr,
                    pt_stride, qkv_stride, qk_scale, eps,
                    S: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr,
                    SPAN: tl.constexpr, WINDOW: tl.constexpr, PAGE: tl.constexpr, ROPE_POS: tl.constexpr = 1 << 21):
    b = tl.program_id(0)
    s = tl.program_id(1)
    kvh = tl.program_id(2)
    D: tl.constexpr = 64
    ROWB: tl.constexpr = HKV * D
    seq = tl.load(seq_ptr + b)
    d = tl.arange(0, 64)
    partner = 1 - 2 * (d % 2)
    even = (d % 2 == 0)[None, :]
    lo = tl.maximum(seq - WINDOW + 1, 0)
    t_begin = lo + s * SPAN
    t_end = tl.minimum(t_begin + SPAN, seq)
    n = tl.arange(0, SPAN)
    t = t_begin + n
    tm = t < t_end
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    if PAGE == 1:
        row = tl.load(pt_row + t, mask=tm, other=0).to(tl.int64)
    else:
        row = tl.load(pt_row + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + (t % PAGE)
    off = row[:, None] * ROWB + (kvh * 64 + d)[None, :]
    k8 = tl.load(kc_ptr + off, mask=tm[:, None], other=0.0)
    v8 = tl.load(vc_ptr + off, mask=tm[:, None], other=0.0)
    k_scale = tl.load(ksc_ptr)
    v_scale = tl.load(vsc_ptr)
    qk2 = qk_scale * k_scale
    r = tl.arange(0, 64)
    j_r = r // 8
    head_r = kvh * 8 + r % 8
    q_off = ((b * L + j_r).to(tl.int64) * qkv_stride + head_r * D)[:, None] + d[None, :]
    pos_r = seq + j_r
    prow = tl.minimum(pos_r, ROPE_POS - 1).to(tl.int64) * 64
    x = tl.load(qkv_ptr + q_off).to(tl.float32)
    xp = tl.load(qkv_ptr + q_off + partner[None, :]).to(tl.float32)
    cs = tl.load(cs_ptr + prow[:, None] + (d // 2)[None, :])
    sn = tl.load(cs_ptr + prow[:, None] + 32 + (d // 2)[None, :])
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    x = x * rstd[:, None]
    xp = xp * rstd[:, None]
    q8 = tl.where(even, x * cs - xp * sn, xp * sn + x * cs).to(tl.float8e4nv)
    rn = tl.arange(0, 16)
    jn = rn // 2
    nm = (rn % 2) == 0
    tok_n = (b * L + jn).to(tl.int64) * qkv_stride
    k_off = tok_n[:, None] + (HQ * D + kvh * D + d)[None, :]
    kx = tl.load(qkv_ptr + k_off, mask=nm[:, None], other=0.0).to(tl.float32)
    kxp = tl.load(qkv_ptr + k_off + partner[None, :], mask=nm[:, None], other=0.0).to(tl.float32)
    krow = tl.minimum(seq + jn, ROPE_POS - 1).to(tl.int64) * 64
    csk = tl.load(cs_ptr + krow[:, None] + (d // 2)[None, :], mask=nm[:, None], other=1.0)
    snk = tl.load(cs_ptr + krow[:, None] + 32 + (d // 2)[None, :], mask=nm[:, None], other=0.0)
    vx = tl.load(qkv_ptr + tok_n[:, None] + ((HQ + HKV) * D + kvh * D + d)[None, :], mask=nm[:, None],
                 other=0.0).to(tl.float32)
    krs = tl.rsqrt(tl.sum(kx * kx, axis=1) / D + eps)
    kx = kx * krs[:, None]
    kxp = kxp * krs[:, None]
    k8n = (tl.where(even, kx * csk - kxp * snk, kxp * snk + kx * csk) / k_scale).to(tl.float8e4nv)
    v8n = (vx / v_scale).to(tl.float8e4nv)
    m_i = tl.full([64], float("-inf"), tl.float32)
    l_i = tl.zeros([64], tl.float32)
    acc = tl.zeros([64, 64], tl.float32)
    sc = tl.dot(q8, tl.trans(k8)) * qk2
    sc = tl.where(tm[None, :] & (t[None, :] >= (pos_r - WINDOW + 1)[:, None]), sc, float("-inf"))
    m_i, l_i, acc = _online_update(sc, v8, m_i, l_i, acc)
    if s == S - 1:
        loc = tl.load(loc_ptr + b * L + jn, mask=nm, other=0).to(tl.int64)
        dst = loc[:, None] * ROWB + (kvh * 64 + d)[None, :]
        tl.store(kc_ptr + dst, k8n, mask=nm[:, None])
        tl.store(vc_ptr + dst, v8n, mask=nm[:, None])
        scn = tl.dot(q8, tl.trans(k8n)) * qk2
        scn = tl.where(nm[None, :] & (jn[None, :] <= j_r[:, None]), scn, float("-inf"))
        m_i, l_i, acc = _online_update(scn, v8n, m_i, l_i, acc)
    if S == 1:
        o = acc / l_i[:, None] * v_scale
        rstd_o = tl.rsqrt(tl.sum(o * o, axis=1) / 64 + eps)
        tok = (b * L + j_r).to(tl.int64)
        gt = tl.load(qkv_ptr + tok[:, None] * qkv_stride + (HQ + 2 * HKV) * 64 + head_r[:, None] * 64 + d[None, :])
        y = o * rstd_o[:, None] * tl.sigmoid(gt.to(tl.float32))
        tl.store(out_ptr + tok[:, None] * (HQ * 64) + head_r[:, None] * 64 + d[None, :], y.to(tl.bfloat16))
    else:
        base = ((b * HKV + kvh) * S + s).to(tl.int64) * 64
        tl.store(ws_m_ptr + base + r, m_i)
        tl.store(ws_l_ptr + base + r, l_i)
        tl.store(ws_o_ptr + (base + r)[:, None] * 64 + d[None, :], acc)
@triton.jit
def _combine_v_kernel(ws_m_ptr, ws_l_ptr, ws_o_ptr, qkv_ptr, out_ptr, vsc_ptr, qkv_stride, eps,
                      S: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, RB: tl.constexpr):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    rb = tl.program_id(2)
    r = rb * RB + tl.arange(0, RB)
    d = tl.arange(0, 64)
    base = ((b * HKV + kvh) * S).to(tl.int64)
    si = tl.arange(0, S)
    ms = tl.load(ws_m_ptr + (base + si)[:, None] * 64 + r[None, :])
    ls = tl.load(ws_l_ptr + (base + si)[:, None] * 64 + r[None, :])
    mx = tl.max(ms, axis=0)
    w = tl.math.exp2(ms - mx[None, :])
    l = tl.sum(w * ls, axis=0)
    o = tl.zeros([RB, 64], tl.float32)
    for s2 in tl.static_range(S):
        w2 = tl.math.exp2(tl.load(ws_m_ptr + (base + s2) * 64 + r) - mx)
        o += tl.load(ws_o_ptr + ((base + s2) * 64 + r)[:, None] * 64 + d[None, :]) * w2[:, None]
    o = o / l[:, None] * tl.load(vsc_ptr)
    rstd = tl.rsqrt(tl.sum(o * o, axis=1) / 64 + eps)
    head = kvh * 8 + r % 8
    tok = (b * L + r // 8).to(tl.int64)
    gt = tl.load(qkv_ptr + tok[:, None] * qkv_stride + (HQ + 2 * HKV) * 64 + head[:, None] * 64 + d[None, :])
    y = o * rstd[:, None] * tl.sigmoid(gt.to(tl.float32))
    tl.store(out_ptr + tok[:, None] * (HQ * 64) + head[:, None] * 64 + d[None, :], y.to(tl.bfloat16))
VERIFY_SLIDING = {"splits": 0, "warps": 4, "rb": 0, "cwarps": 4}
def _verify_sliding(data):
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 HQ, HKV = cfg["num_q_heads"], cfg["num_kv_heads"]
 W = cfg["window"]
 assert W == 2048 and L == 8 and HQ == 8 * HKV
 qkv = data["qkv"]
 dev = qkv.device
 S = VERIFY_SLIDING["splits"] or (16 if B * HKV <= 8 else 8)
 SPAN = W // S
 n_ws = B * HKV * S * 64 if S > 1 else 1
 ws_m = torch.empty(n_ws, dtype=torch.float32, device=dev)
 ws_l = torch.empty_like(ws_m)
 ws_o = torch.empty(n_ws * 64, dtype=torch.float32, device=dev)
 out = torch.empty((B, L, HQ * 64), dtype=torch.bfloat16, device=dev)
 qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
 qkv_stride = qkv.shape[-1]
 _slide_v_kernel[(B, S, HKV)](
  qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
  data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], dev), ws_m, ws_l, ws_o, out,
  data["page_table"].stride(0), qkv_stride, qk_scale, 1e-5,
  S=S, HQ=HQ, HKV=HKV, L=L, SPAN=SPAN, WINDOW=W, PAGE=cfg["page_size"], num_warps=VERIFY_SLIDING["warps"])
 if S > 1:
  rb = VERIFY_SLIDING["rb"] or (1 if B * HKV <= 2 else 4)
  _combine_v_kernel[(B, HKV, 64 // rb)](ws_m, ws_l, ws_o, qkv, out, data["v_scale"], qkv_stride, 1e-5,
            S=S, HQ=HQ, HKV=HKV, L=L, RB=rb, num_warps=VERIFY_SLIDING["cwarps"])
 return out
def _plan(*a, **k):
 raise RuntimeError('trimmed')
def _a1_kernel_fn(data: Inputs) -> torch.Tensor:
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 assert D == 64 and HQ == 8 * HKV and HKV % 2 == 0 and L in (1, 2, 4, 8)
 HP = HKV // 2
 P, W, theta = cfg["page_size"], cfg["window"], cfg["rope_theta"]
 if L == 8 and HQ == 8 * HKV:
  return _v1f_or_base(data) if W == 0 else _verify_sliding(data)
 if L == 1 and W == 0 and HQ == 8 * HKV:
  return _full_gluon(data, True)
 qkv = data["qkv"]
 dev = qkv.device
 M = 64 if 16 * L <= 64 else 128
 S, fuse = _plan(B, HP, L, W)
 assert B * HP <= TICKETS
 inv = _inv_freq(theta, dev) if theta else data["k_scale"]
 tick = _tickets(dev)
 n_ws = B * HP * S * M if S > 1 else 1
 ws_m = torch.empty(n_ws, dtype=torch.float32, device=dev)
 ws_l = torch.empty_like(ws_m)
 ws_o = torch.empty(n_ws * 64, dtype=torch.float32, device=dev)
 out = torch.empty((B, L, HQ * D), dtype=torch.bfloat16, device=dev)
 qkv_stride = qkv.shape[-1]
 qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
 _attn_split_kernel[(B, S, HP)](
  qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
  data["k_scale"], data["v_scale"], inv, ws_m, ws_l, ws_o, out, tick,
  data["page_table"].stride(0), qkv_stride, qk_scale, 1e-5,
  S=S, HP=HP, HQ=HQ, HKV=HKV, L=L, M=M, WINDOW=W, ROPE=bool(theta), PAGE=P,
  BLOCK_N=64, NEWN=16, STAGES=4, FUSE=fuse, num_warps=4 if M == 64 else 8,
 )
 if S > 1 and not fuse:
  _combine_kernel[(B, HP, 16 * L)](
   ws_m, ws_l, ws_o, qkv, out, data["v_scale"], qkv_stride, 1e-5,
   S=S, SP2=triton.next_power_of_2(S), SB=min(32, triton.next_power_of_2(S)), HP=HP, HQ=HQ, HKV=HKV,
   L=L, M=M, num_warps=2,
  )
 return out
@gluon.jit
def _a3_cta_rank(x):
    return gl.inline_asm_elementwise("mov.u32 $0, %cluster_ctarank; // $1", "=r,r", [x], dtype=gl.int32,
                                     is_pure=True, pack=1)
@gluon.jit
def _a3_prefetch(ptrs):
    return gl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l", [ptrs], dtype=gl.int32,
                                     is_pure=False, pack=1)
@gluon.jit
def _a3_sincos(a):
    a64 = a.to(gl.float64)
    k = gl.floor(a64 * 0.15915494309189535 + 0.5)
    r = (a64 - k * 6.283185307179586).to(gl.float32)
    c = gl.inline_asm_elementwise("cos.approx.f32 $0, $1;", "=f,f", [r], dtype=gl.float32, is_pure=True, pack=1)
    s = gl.inline_asm_elementwise("sin.approx.f32 $0, $1;", "=f,f", [r], dtype=gl.float32, is_pure=True, pack=1)
    return c, s
@gluon.jit
def _a3_dec_kernel(qkv_ptr, seq_ptr, pt_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, invf_ptr, out_ptr,
                pt_stride, qkv_stride, qk_scale, eps,
                S: gl.constexpr, HP: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr,
                SPAN: gl.constexpr, WINDOW: gl.constexpr, PAGE: gl.constexpr,
                L_KV: gl.constexpr, L_Q: gl.constexpr, L_R: gl.constexpr, MMA: gl.constexpr,
                SMEM8: gl.constexpr, L_1D: gl.constexpr,
                SP0: gl.constexpr, SP1: gl.constexpr, DST3: gl.constexpr,
                CL: gl.constexpr, SPL0: gl.constexpr, SPL1: gl.constexpr,
                cache_bytes, PF: gl.constexpr):
    D: gl.constexpr = 64
    M: gl.constexpr = 16
    ROWB: gl.constexpr = HKV * D
    pid = gl.program_id(0)
    b = pid // HP
    hp = pid % HP
    if PF:
        i2p = gl.arange(0, 2, layout=L_1D)
        rkp = gl.max(_a3_cta_rank(i2p), axis=0)
        _a3_prefetch(pt_ptr + b.to(gl.int64) * pt_stride + i2p * (pt_stride - 1))
        pg = ((pid * S + rkp).to(gl.int64) * (2 << 20) + i2p * (1 << 20)) % cache_bytes
        _a3_prefetch(kc_ptr + pg)
        _a3_prefetch(vc_ptr + pg)
    bar = mbarrier.allocate_mbarrier()
    dst_o = gl.allocate_shared_memory(gl.bfloat16, [S, M, D], DST3)
    dst_l = gl.allocate_shared_memory(gl.float32, [S, M, CL], DST3)
    mbarrier.init(bar, count=1)
    mbarrier.fence_init_release_cluster()
    cluster.arrive(relaxed=True)
    r = gl.arange(0, M, layout=gl.SliceLayout(1, L_Q))
    c = gl.arange(0, 128, layout=gl.SliceLayout(0, L_Q))
    dcol = c % 64
    kvl_r = r // 8
    diag = gl.expand_dims(c // 64, 0) == gl.expand_dims(kvl_r, 1)
    q_off = gl.expand_dims(b.to(gl.int64) * qkv_stride + (hp * 16 + r) * D, 1) + gl.expand_dims(dcol, 0)
    partner = gl.expand_dims(1 - 2 * (dcol % 2), 0)
    even = gl.expand_dims(dcol % 2 == 0, 0)
    x = gl.load(qkv_ptr + q_off, mask=diag, other=0.0).to(gl.float32)
    xp = gl.load(qkv_ptr + q_off + partner, mask=diag, other=0.0).to(gl.float32)
    invf = gl.expand_dims(gl.load(invf_ptr + dcol // 2), 0)
    cr = gl.arange(0, 128, layout=gl.SliceLayout(0, L_R))
    kbase = b.to(gl.int64) * qkv_stride + HQ * D + hp * 128
    kx = gl.load(qkv_ptr + kbase + cr).to(gl.float32)
    kxp = gl.load(qkv_ptr + kbase + cr + 1 - 2 * (cr % 2)).to(gl.float32)
    vx = gl.load(qkv_ptr + kbase + HKV * D + cr).to(gl.float32)
    invr = gl.load(invf_ptr + (cr % 64) // 2)
    loc = gl.load(loc_ptr + b).to(gl.int64)
    OL: gl.constexpr = gl.SliceLayout(0, SP1)
    ro = gl.arange(0, M, layout=gl.SliceLayout(1, OL))
    do = gl.arange(0, D, layout=gl.SliceLayout(0, OL))
    head_o = hp * 16 + ro
    gate = gl.load(qkv_ptr + gl.expand_dims(b.to(gl.int64) * qkv_stride + (HQ + 2 * HKV) * D + head_o * D, 1)
                   + gl.expand_dims(do, 0))
    k_scale = gl.load(ksc_ptr)
    v_scale = gl.load(vsc_ptr)
    qk2 = qk_scale * k_scale
    rank = gl.max(_a3_cta_rank(gl.arange(0, 2, layout=L_1D)), axis=0)
    seq = gl.load(seq_ptr + b)
    lo = gl.maximum(seq - WINDOW + 1, 0)
    t_begin = lo + rank * SPAN
    t_end = gl.minimum(t_begin + SPAN, seq)
    k_smem = gl.allocate_shared_memory(gl.float8e4nv, [SPAN, 128], SMEM8)
    v_smem = gl.allocate_shared_memory(gl.float8e4nv, [SPAN, 128], SMEM8)
    nk = gl.arange(0, SPAN, layout=gl.SliceLayout(1, L_KV))
    ck = gl.expand_dims((hp * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, L_KV))).to(gl.int64), 0)
    t = t_begin + nk
    tm = t < t_end
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    tc = gl.minimum(t, seq - 1)
    if PAGE == 1:
        row = gl.load(pt_row + tc).to(gl.int64)
    else:
        row = gl.load(pt_row + tc // PAGE).to(gl.int64) * PAGE + (tc % PAGE)
    off = gl.expand_dims(row * ROWB, 1) + ck
    async_copy.async_load(k_smem, kc_ptr + off, mask=gl.expand_dims(tm, 1))
    async_copy.async_load(v_smem, vc_ptr + off, mask=gl.expand_dims(tm, 1))
    async_copy.commit_group()
    cs, sn = _a3_sincos(seq.to(gl.float32) * invf)
    rstd = gl.expand_dims(gl.rsqrt(gl.sum(x * x, axis=1) / D + eps), 1)
    q8 = (gl.where(even, x * cs - xp * sn, xp * sn + x * cs) * rstd).to(gl.float8e4nv)
    q_dot = gl.convert_layout(q8, gl.DotOperandLayout(0, MMA, 4))
    sq = kx * kx
    lo_h = cr < 64
    ss0 = gl.sum(gl.where(lo_h, sq, 0.0), axis=0)
    ss1 = gl.sum(gl.where(lo_h, 0.0, sq), axis=0)
    krs = gl.where(lo_h, gl.rsqrt(ss0 / D + eps), gl.rsqrt(ss1 / D + eps))
    csk, snk = _a3_sincos(seq.to(gl.float32) * invr)
    kr = gl.where(cr % 2 == 0, kx * csk - kxp * snk, kxp * snk + kx * csk) * krs
    k8n = (kr / k_scale).to(gl.float8e4nv)
    v8n = (vx / v_scale).to(gl.float8e4nv)
    gl.store(kc_ptr + loc * ROWB + hp * 128 + cr, k8n)
    gl.store(vc_ptr + loc * ROWB + hp * 128 + cr, v8n)
    async_copy.wait_group(0)
    slot = seq - t_begin
    if (slot >= 0) & (slot < SPAN):
        gl.barrier()
        sidx = gl.expand_dims(cr * 0 + slot, 0)
        k_smem.scatter(gl.expand_dims(k8n, 0), sidx, 0)
        v_smem.scatter(gl.expand_dims(v8n, 0), sidx, 0)
    kT = k_smem.permute((1, 0)).load(gl.DotOperandLayout(1, MMA, 4))
    s = mma_v2(q_dot, kT, gl.zeros([M, SPAN], gl.float32, layout=MMA)) * qk2
    tt = t_begin + gl.expand_dims(gl.arange(0, SPAN, layout=gl.SliceLayout(0, MMA)), 0)
    s = gl.where(tt <= seq, s, float("-inf"))
    m = gl.max(s, axis=1)
    m_use = gl.where(m == float("-inf"), 0.0, m)
    p = gl.exp2(s - gl.expand_dims(m_use, 1))
    l = gl.sum(p, axis=1)
    v16 = v_smem.load(L_KV).to(gl.float16)
    acc = mma_v2(gl.convert_layout(p.to(gl.float16), gl.DotOperandLayout(0, MMA, 2)),
                 gl.convert_layout(v16, gl.DotOperandLayout(1, MMA, 2)),
                 gl.zeros([M, 128], gl.float32, layout=MMA))
    sc = gl.exp2(m)
    acc = acc * gl.expand_dims(sc, 1)
    l = l * sc
    lo_acc, hi_acc = gl.split(gl.permute(gl.reshape(acc, [M, 2, 64]), (0, 2, 1)))
    kvl_m = gl.convert_layout(gl.expand_dims(gl.arange(0, M, layout=gl.SliceLayout(1, MMA)) // 8, 1),
                              lo_acc.type.layout)
    o = gl.where(kvl_m == 0, lo_acc, hi_acc)
    o3 = (gl.expand_dims(gl.convert_layout(o, gl.SliceLayout(0, SP0)), 0) +
          gl.zeros([S, M, D], gl.float32, layout=SP0)).to(gl.bfloat16)
    l1 = gl.convert_layout(l, gl.SliceLayout(0, gl.SliceLayout(2, SPL0)))
    l3 = gl.expand_dims(gl.expand_dims(l1, 0), 2) + gl.zeros([S, M, CL], gl.float32, layout=SPL0)
    cluster.wait()
    mbarrier.expect(bar, S * (M // S) * (D * 2 + CL * 4))
    async_store(dst_o, o3, bar)
    async_store(dst_l, l3, bar)
    mbarrier.wait(bar, 0)
    o_tot = gl.sum(dst_o.load(SP1).to(gl.float32), axis=0)
    l_tot = gl.sum(gl.sum(dst_l.load(SPL1), axis=0), axis=1) * (1.0 / CL)
    l_tot = gl.convert_layout(l_tot, gl.SliceLayout(1, OL))
    y = o_tot / gl.expand_dims(l_tot, 1) * v_scale
    yr = gl.rsqrt(gl.sum(y * y, axis=1) / D + eps)
    y = y * gl.expand_dims(yr, 1) / (1.0 + gl.exp(-gate.to(gl.float32)))
    gl.store(out_ptr + gl.expand_dims(b.to(gl.int64) * (HQ * D) + head_o * D, 1) + gl.expand_dims(do, 0),
             y.to(gl.bfloat16))
_A3_CACHE = {}
A3_TUNE = {"NW": 0, "PF": 0, "MAXR": 0}
def _a3_layouts(S, NW):
 nb = S.bit_length() - 1
 rep = lambda rank: [[0] * rank for _ in range(nb)]
 M = 16
 CL = max(1, 32 * NW // M)
 return dict(
  L_KV=gl.BlockedLayout([1, 16], [4, 8], [NW, 1], [1, 0], cga_layout=rep(2)),
  L_Q=gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0], cga_layout=rep(2)),
  L_R=gl.BlockedLayout([1, 1], [1, 32], [1, NW], [1, 0], cga_layout=rep(2)),
  MMA=gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, NW], instr_shape=[16, 8], cga_layout=rep(2)),
  SMEM8=gl.SwizzledSharedLayout(16, 1, 8, [1, 0], cga_layout=rep(2)),
  L_1D=gl.BlockedLayout([2], [32], [NW], [0], cga_layout=rep(1)),
  SP0=gl.BlockedLayout([1, 1, 4], [1, 2, 16], [1, NW, 1] if 2 * NW <= M else [1, M // 2, NW * 2 // M],
        [2, 1, 0], cga_layout=[[1 << i, 0, 0] for i in range(nb)]),
  SP1=gl.BlockedLayout([1, 1, 4], [1, 2, 16], [1, 1, NW], [2, 1, 0],
        cga_layout=[[0, 1 << i, 0] for i in range(nb)]),
  DST3=gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0], cga_layout=[[0, 1 << i, 0] for i in range(nb)]),
  CL=CL,
  SPL0=gl.BlockedLayout([1, 1, 1], [1, 32 // CL, CL], [1, NW, 1], [2, 1, 0],
         cga_layout=[[1 << i, 0, 0] for i in range(nb)]),
  SPL1=gl.BlockedLayout([1, 1, 1], [1, 32 // CL, CL], [1, NW, 1], [2, 1, 0],
         cga_layout=[[0, 1 << i, 0] for i in range(nb)]),
 )
def _a3_invf(theta, device):
 key = (theta, str(device))
 if key not in _A3_CACHE:
  _A3_CACHE[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
 return _A3_CACHE[key]
def _a3_sliding_decode(data):
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 HQ, HKV, W = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["window"]
 assert cfg["head_dim"] == 64 and HQ == 8 * HKV and HKV % 2 == 0 and W == 2048
 HP = HKV // 2
 S = 16
 NW = A3_TUNE["NW"] or 4
 qkv = data["qkv"]
 dev = qkv.device
 out = torch.empty((B, 1, HQ * 64), dtype=torch.bfloat16, device=dev)
 _a3_dec_kernel[(B * HP,)](
  qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
  data["k_scale"], data["v_scale"], _a3_invf(cfg["rope_theta"], dev), out,
  data["page_table"].stride(0), qkv.shape[-1], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, 1e-5,
  S=S, HP=HP, HQ=HQ, HKV=HKV, SPAN=W // S, WINDOW=W, PAGE=cfg["page_size"],
  cache_bytes=data["k_cache"].numel(), PF=A3_TUNE["PF"], maxnreg=A3_TUNE["MAXR"] or (96 if B * HP > 16 else None),
  num_warps=NW, num_ctas=S, **_a3_layouts(S, NW))
 return out
try:
 from cuda.bindings import driver as cu
 from cuda.bindings import nvrtc
 _A4_IMPORT_OK = True
except Exception as _e:
 print(f"[a4] cuda.bindings unavailable ({_e!r}); full layers use the Triton/Gluon path")
 _A4_IMPORT_OK = False
def _a4rt_inc_dir():
 for p in site.getsitepackages():
  d = os.path.join(p, "nvidia", "cu13", "include")
  if os.path.exists(os.path.join(d, "cuda_fp8.h")):
   return d
 import nvidia
 return os.path.join(os.path.dirname(nvidia.__file__), "cu13", "include")
def _a4rt_check(res, what):
 err = res[0] if isinstance(res, tuple) else res
 if int(err) != 0:
  raise RuntimeError(f"{what} failed: {err}")
 return res[1:] if isinstance(res, tuple) and len(res) > 1 else None
_a4rt_CACHE = {}
_a4rt_LAST_LOG = {}
class _a4rt_Kernel:
    def __init__(self, cubin, name, log):
        self.cubin = cubin
        self.log = log
        torch.empty(1, device="cuda")
        (self.mod,) = _a4rt_check(cu.cuModuleLoadData(cubin), "cuModuleLoadData")
        (self.fn,) = _a4rt_check(cu.cuModuleGetFunction(self.mod, name.encode()), "cuModuleGetFunction")
        self._smem_set = 0
    def set_smem(self, nbytes):
        if nbytes > self._smem_set:
            _a4rt_check(cu.cuFuncSetAttribute(self.fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                         nbytes), "cuFuncSetAttribute")
            self._smem_set = nbytes
    def launch(self, grid, block, smem, args, pdl=False):
        self.set_smem(smem)
        holders = []
        for a in args:
            if isinstance(a, torch.Tensor):
                holders.append(ctypes.c_uint64(a.data_ptr()))
            elif isinstance(a, bool):
                holders.append(ctypes.c_int32(int(a)))
            elif isinstance(a, int):
                holders.append(ctypes.c_int32(a))
            elif isinstance(a, float):
                holders.append(ctypes.c_float(a))
            else:
                holders.append(a)
        ptrs = (ctypes.c_void_p * len(holders))(*[ctypes.addressof(h) for h in holders])
        stream = torch.cuda.current_stream().cuda_stream
        g = tuple(grid) + (1,) * (3 - len(grid))
        b = tuple(block) + (1,) * (3 - len(block))
        if not pdl:
            _a4rt_check(cu.cuLaunchKernel(self.fn, g[0], g[1], g[2], b[0], b[1], b[2], smem, stream, ctypes.addressof(ptrs), 0),
                   "cuLaunchKernel")
            return
        lc = cu.CUlaunchConfig()
        lc.gridDimX, lc.gridDimY, lc.gridDimZ = g
        lc.blockDimX, lc.blockDimY, lc.blockDimZ = b
        lc.sharedMemBytes = smem
        lc.hStream = stream
        at = cu.CUlaunchAttribute()
        at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        lc.attrs = [at]
        lc.numAttrs = 1
        _a4rt_check(cu.cuLaunchKernelEx(lc, self.fn, ctypes.addressof(ptrs), 0), "cuLaunchKernelEx")
def _a4rt_build(src, name, defines=None, verbose=False, extra_opts=()):
 defines = defines or {}
 key = hashlib.sha1((src + repr(sorted(defines.items())) + name + repr(extra_opts)).encode()).hexdigest()
 if key in _a4rt_CACHE:
  return _a4rt_CACHE[key]
 hdr = "".join(f"#define {k} {v}\n" for k, v in defines.items())
 full = (hdr + src).encode()
 (prog,) = _a4rt_check(nvrtc.nvrtcCreateProgram(full, b"a4.cu", 0, [], []), "nvrtcCreateProgram")
 opts = [b"--gpu-architecture=sm_90a", b"-default-device", b"-std=c++17", b"-I" + _a4rt_inc_dir().encode(),
   b"--ptxas-options=-v", b"-DNDEBUG", b"--use_fast_math"] + [o.encode() for o in extra_opts]
 res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
 (n,) = _a4rt_check(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
 log = bytearray(n)
 nvrtc.nvrtcGetProgramLog(prog, log)
 log = log.decode(errors="replace").rstrip("\x00")
 _a4rt_LAST_LOG[name] = log
 if int(res[0]) != 0:
  raise RuntimeError("NVRTC compile failed:\n" + log)
 if verbose:
  print(log)
 (n,) = _a4rt_check(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
 cub = b" " * n
 _a4rt_check(nvrtc.nvrtcGetCUBIN(prog, cub), "get cubin")
 k = _a4rt_Kernel(cub, name, log)
 _a4rt_CACHE[key] = k
 return k
def _a4rt_wgmma_ss(name, shape, nreg):
 outs = ", ".join(f"%{i}" for i in range(nreg))
 cons = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
 return f"""
__device__ __forceinline__ void {name}(float* d, uint64_t da, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {{{outs}}}, %{nreg}, %{nreg + 1}, p, 1, 1;\\n}}\\n"
    : {cons} : "l"(da), "l"(db), "r"(scale_d));
}}
"""
def _a4rt_wgmma_rs(name, shape, nreg):
 outs = ", ".join(f"%{i}" for i in range(nreg))
 cons = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
 return f"""
__device__ __forceinline__ void {name}(float* d, const uint32_t* a, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {{{outs}}}, {{%{nreg}, %{nreg + 1}, %{nreg + 2}, %{nreg + 3}}}, %{nreg + 4}, p, 1, 1;\\n}}\\n"
    : {cons} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}}
"""
def _a4rt_wgmma_ss_z(name, shape, nreg):
 outs = ", ".join(f"%{i}" for i in range(nreg))
 cons = ", ".join(f'"=f"(d[{i}])' for i in range(nreg))
 return f"""
__device__ __forceinline__ void {name}(float* d, uint64_t da, uint64_t db) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {{{outs}}}, %{nreg}, %{nreg + 1}, p, 1, 1;\\n}}\\n"
    : {cons} : "l"(da), "l"(db), "r"(0));
}}
"""
def _a4rt_wgmma_rs_z(name, shape, nreg):
 outs = ", ".join(f"%{i}" for i in range(nreg))
 cons = ", ".join(f'"=f"(d[{i}])' for i in range(nreg))
 return f"""
__device__ __forceinline__ void {name}(float* d, const uint32_t* a, uint64_t db) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {{{outs}}}, {{%{nreg}, %{nreg + 1}, %{nreg + 2}, %{nreg + 3}}}, %{nreg + 4}, p, 1, 1;\\n}}\\n"
    : {cons} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(0));
}}
"""
def _a4rt_fence_regs(name, nreg):
 body = "".join(f'  asm volatile("" : "+f"(d[{i}]) :: "memory");\n' for i in range(nreg))
 return f"__device__ __forceinline__ void {name}(float* d) {{\n{body}}}\n"
def _a4rt_fence_uregs(name, nreg):
 body = "".join(f'  asm volatile("" : "+r"(a[{i}]) :: "memory");\n' for i in range(nreg))
 return f"__device__ __forceinline__ void {name}(uint32_t* a) {{\n{body}}}\n"
_a4rt_HELPERS = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t;
typedef unsigned long long uint64_t; typedef long long int64_t; typedef int int32_t;
#define DEVI __device__ __forceinline__
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint64_t desc_sw128_mn(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) | ((uint64_t)1 << 62);
}
DEVI uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEVI void mbar_init(uint32_t a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt)); }
DEVI void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
#ifndef WATCHDOG
#ifndef MBAR_HINT
#define MBAR_HINT 0x989680
#endif
DEVI void mbar_wait(uint32_t a, uint32_t parity) {
#if MBAR_HINT
asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, %2;\n"
"@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity), "r"(MBAR_HINT) : "memory");
#else
asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
"@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
#endif
}
#else
DEVI uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void mbar_wait(uint32_t a, uint32_t parity) {
uint64_t t0 = gtimer();
for (;;) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(a), "r"(parity) : "memory");
if (ok) return;
if (gtimer() - t0 > 500000000ull) {
printf("WATCHDOG block %d thread %d bar@%u parity %u\n", blockIdx.x, threadIdx.x, a, parity);
__trap();
}
}
}
#endif
DEVI void cp_async_arrive_noinc(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
DEVI void cp_async16(uint32_t dst, const void* src, int src_size) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_size) : "memory");
}
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI void named_sync(int id, int cnt) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(cnt) : "memory"); }
template <int N> DEVI void reg_dealloc() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> DEVI void reg_alloc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma_e4m3_16832(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
"{%0, %1, %2, %3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t pack_e4m3x2(float lo, float hi) {
uint16_t r;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
return (uint32_t)r;
}
DEVI uint32_t pack_e4m3x4(float b0, float b1, float b2, float b3) {
return pack_e4m3x2(b0, b1) | (pack_e4m3x2(b2, b3) << 16);
}
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }
DEVI void bulk_reduce_add_f32(void* gdst, uint32_t ssrc, uint32_t bytes) {
asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n" :: "l"(gdst), "r"(ssrc), "r"(bytes) : "memory");
}
DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
DEVI void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
DEVI void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
DEVI void red_add_v4(float* p, float a, float b, float c, float d) {
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEVI void red_add_v2(float* p, float a, float b) {
asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b) : "memory");
}
DEVI void red_add_f32(float* p, float a) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(a) : "memory"); }
DEVI int atom_add_acqrel(int* p, int v) {
int old; asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory"); return old;
}
DEVI float4 ld_cg_f4(const float* p) {
float4 v; asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
return v;
}
DEVI float ld_cg_f(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p) : "memory"); return v; }
DEVI float e4m3_to_f(uint32_t b) {
__nv_fp8_e4m3 x; x.__x = (__nv_fp8_storage_t)b; return (float)x;
}
"""
def _a4rt_wgmma_ss_h(name, shape, nreg):
 outs = ", ".join(f"%{i}" for i in range(nreg))
 cons = ", ".join(f'"+r"(d[{i}])' for i in range(nreg))
 return f"""
__device__ __forceinline__ void {name}(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f16.e4m3.e4m3 {{{outs}}}, %{nreg}, %{nreg + 1}, p, 1, 1;\\n}}\\n"
    : {cons} : "l"(da), "l"(db), "r"(scale_d));
}}
"""
_a4rt_HELPERS += _a4rt_wgmma_ss_h("wgmma_m64n128k32_ss_h", "m64n128k32", 32)
_a4rt_HELPERS += _a4rt_wgmma_ss("wgmma_m64n128k32_ss", "m64n128k32", 64)
_a4rt_HELPERS += _a4rt_wgmma_ss("wgmma_m64n64k32_ss", "m64n64k32", 32)
_a4rt_HELPERS += _a4rt_wgmma_rs("wgmma_m64n64k32_rs", "m64n64k32", 32)
_a4rt_HELPERS += _a4rt_wgmma_rs("wgmma_m64n72k32_rs", "m64n72k32", 36)
_a4rt_HELPERS += _a4rt_fence_regs("fence_regs36", 36)
_a4rt_HELPERS += _a4rt_fence_regs("fence_regs64", 64)
_a4rt_HELPERS += _a4rt_fence_regs("fence_regs32", 32)
_a4rt_HELPERS += _a4rt_fence_uregs("fence_uregs16", 16)
_a4rt_HELPERS += _a4rt_fence_uregs("fence_uregs8", 8)
_a4rt_HELPERS += _a4rt_wgmma_ss_z("wgmma_m64n64k32_ss_z", "m64n64k32", 32)
_a4rt_HELPERS += _a4rt_wgmma_rs_z("wgmma_m64n64k32_rs_z", "m64n64k32", 32)
def _a4rt_wgmma_rs_f16(name, shape, nreg):
 outs = ", ".join(f"%{i}" for i in range(nreg))
 cons = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
 return f"""
__device__ __forceinline__ void {name}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f32.f16.f16 {{{outs}}}, {{%{nreg}, %{nreg + 1}, %{nreg + 2}, %{nreg + 3}}}, %{nreg + 4}, p, 1, 1, 1;\\n}}\\n"
    : {cons} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(scale_d));
}}
"""
_a4rt_HELPERS += _a4rt_wgmma_rs_f16("wgmma_m64n64k16_rs_f16", "m64n64k16", 32)
_a4rt_HELPERS += _a4rt_fence_uregs("fence_uregs32", 32)
_a4_RREF = 24.0
_a4_TUNE = {'stages': 4, 'nvt': 2, 'lag': 2, 'skel': 0, 'ctas': 0, 'preg': 56, 'creg': 224, 'dbgp': 0, 'dbgc': 0, 'gw': 4, 'tbatch': 0, 'coldni': 0, 'tpf': 0, 'vplain': 0, 'newearly': 1, 'gpre': 1, 'vbulk': 0, 'wpad': -1, 'dbgx': 0, 'phases': 0, 'pingpong': 0, 'vtcons': 2, 'trldsm': 1, 'f16s': 0, 'onesum': 0, 'hint': 0, 'f16pv': 0, 'polyx': 0, 'leanp': 1, 'quad': 0, 'nosum': 1, 'iexp16': 1, 'pre': 0, 'pace': 0, 'pfirst': 0, 'smallnt': 1, 'sched1': 1, 'warm': 0, 'vtpos': 1, 'qkbias': 0, 'dinc': 1, 'hconst': 2, 'stages8': 3, 'l2pol': 2, 'finsync': 0, 'vtail': 2, 'earlypt': 1, 'vtr': 8, 'ntend': 0}
_a4_KERNEL = r"""
#define BN 128
#define HP (HKV / 2)
#define ROWB (HKV * 64)
#define R (8 * L)
#define QKV_STRIDE ((2 * HQ + 2 * HKV) * 64)
#define RAW_BYTES 32768
#if F16PV
#define VT_HEAD 16384
#elif ONESUM
#define VT_HEAD 9216
#else
#define VT_HEAD 8192
#endif
#define VT_BYTES (2 * VT_HEAD)
#define OFF_RAW 0
#define OFF_VT (OFF_RAW + STAGES * RAW_BYTES)
#if L == 8
#define OFF_Q (OFF_VT + NVT * VT_BYTES)
#else
#define OFF_Q OFF_VT
#endif
#define Q_BYTES 17408
#if L == 8 && VBULK
#define STG_BYTES 33792
#else
#define STG_BYTES 0
#endif
#define OFF_STG (OFF_Q + Q_BYTES)
#define OFF_NEW (OFF_STG + STG_BYTES)
#define OFF_BAR (OFF_NEW + 2048)
#define OFF_FIN (OFF_BAR + 512)
#define OFF_SCHED (OFF_FIN + 256)
#define MAX_SEG 1024
#define OFF_SCHED2 (OFF_SCHED + 16 + 4 * (MAX_SEG + 1))
#define SMEM_TOTAL (OFF_SCHED2 + 16 * (SPLITK - 1))
#define OFF_ONES ((SMEM_TOTAL + 1023) & ~1023)
#ifndef PRE
#define PRE 0
#endif
#ifndef VTPOS
#define VTPOS 0
#endif
#ifndef NTEND
#define NTEND 0
#endif
#define WP0 (NTEND ? 1 : 0)
#if NTEND && (!VTAIL || !SCHED1)
#error NTEND needs VTAIL and SCHED1
#endif
#ifndef EARLYPT
#define EARLYPT 0
#endif
#ifndef VTAIL
#define VTAIL 0
#endif
#if VTAIL && (L != 8 || QUAD || VBULK || TBATCH || VPLAIN || ONESUM || SKEL || DBGC)
#error VTAIL: verify, per-piece partials only
#endif
#if VTAIL
#undef GPRE
#define GPRE 0
#endif
#ifndef SPLITK
#define SPLITK 1
#endif
#ifndef SPLITKI
#define SPLITKI 1
#endif
#ifndef SPLITKU
#define SPLITKU 1
#endif
#define VCTA(c, r) (SPLITKI ? (c) + (r) * (int)gridDim.x : SPLITK * (c) + (r))
#ifndef FINSYNC
#define FINSYNC 0
#endif
#ifndef L2POL
#define L2POL 0
#endif
#ifndef HCONST
#define HCONST 0
#endif
#ifndef DINC
#define DINC 0
#endif
#ifndef QKBIAS
#define QKBIAS 0
#endif
#ifndef PACE
#define PACE 0
#endif
#define R_T 8
#define OFF_ROWS (OFF_SCHED + 4128)
#if SPLITK > 1 && (L != 8 || PRE || !VTCONS || GW != 4 || QUAD || !SCHED1 || VBULK || TBATCH || WARM || DBGP == 3 || HCONST == 1 || VTAIL)
#error SPLITK > 1: verify, VTCONS, GW 4, SCHED1, per-piece tickets only
#endif
#define FULLMASK 0xffffffffu
#ifndef QUAD
#define QUAD 0
#endif
#if QUAD && L != 8
#error QUAD is verify-only
#endif
#define NCW (QUAD ? 4 : 2)
#ifndef WARM
#define WARM 0
#endif
#if WARM
#define NDRY (!dry)
#else
#define NDRY true
#endif
#ifndef PADQ
#define PADQ 0
#endif
#if PADQ
#define LVQ (a.lv)
#define ROWQ(j) ((j) < a.lv)
#define JQ(j) min((j), a.lv - 1)
#else
#define LVQ L
#define ROWQ(j) true
#define JQ(j) (j)
#endif
#define NTHR (128 * (1 + NCW))
#define BAR_PAIR(h) (9 + (h))
#if COLDNI
#define COLD __device__ __noinline__
#else
#define COLD DEVI
#endif
struct Args {
const __nv_bfloat16* qkv; const int* seq_lens; const int* pt; const long long* loc;
uint8_t* kc; uint8_t* vc; const float* ksc; const float* vsc; __nv_bfloat16* out;
float* acc_o; float* acc_l; int* cnt;
int pt_stride; int nseg; float qk_scale; float eps; int* dbg; int ncopy; float* part_o; float* part_l;
int lv;
};
DEVI float* part_o_of(const Args& a, int sl, int h) { return a.part_o + ((size_t)sl * 2 + h) * R * 64; }
DEVI float* part_l_of(const Args& a, int sl, int h) { return a.part_l + ((size_t)sl * 2 + h) * R; }
DEVI float* acc_o_of(const Args& a, int slot) { return a.acc_o + ((size_t)(blockIdx.x % a.ncopy) * a.nseg * 2 + slot) * R * 64; }
DEVI float* acc_l_of(const Args& a, int slot) { return a.acc_l + ((size_t)(blockIdx.x % a.ncopy) * a.nseg * 2 + slot) * R; }
#ifdef TIMELINE
__device__ int* tl_dbg;
DEVI uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define STAMP(a, h, k) do { if ((threadIdx.x & 127) == 0) ((unsigned long long*)(a).dbg)[(blockIdx.x * 3 + (h)) * 16 + (k)] = gtime(); } while (0)
#define TSTAMP(a, h, k) do { if ((threadIdx.x & 127) == 0 && (k) < 32) ((unsigned long long*)(a).dbg)[132 * 3 * 16 + (blockIdx.x * 3 + (h)) * 32 + (k)] = gtime(); } while (0)
#else
#define STAMP(a, h, k) do {} while (0)
#define TSTAMP(a, h, k) do {} while (0)
#endif
#ifdef WATCHDOG
#define PROG(a, v) do { if ((a).dbg) { asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"((a).dbg + blockIdx.x * 12 + (threadIdx.x >> 5)), "r"((int)(v)) : "memory"); } } while (0)
#else
#define PROG(a, v) do {} while (0)
#endif
DEVI int ceil_div(int a, int b) { return (a + b - 1) / b; }
DEVI int seg_tiles(const int* seq_lens, int seg) { return max(1, ceil_div(seq_lens[seg / HP], BN)); }
DEVI uint32_t bar_addr(uint8_t* smem, int idx) { return smem_u32(smem + OFF_BAR + 8 * idx); }
#define B_KFULL(s) (s)
#if L == 8
#define mbar_wait_kf(a_, p_) do { mbar_wait((a_), (p_)); fence_async_smem(); } while (0)
#else
#define mbar_wait_kf(a_, p_) mbar_wait((a_), (p_))
#endif
#define B_EMPTY(s) (STAGES + (s))
#define B_VFULL(v) (2 * STAGES + (v))
#define B_VTEMPTY(v) (2 * STAGES + NVT + (v))
#define B_VTRDY(v, h) (2 * STAGES + 2 * NVT + 2 * (v) + (h))
DEVI float warp_quad_max(float x) {
x = fmaxf(x, __shfl_xor_sync(FULLMASK, x, 1));
return fmaxf(x, __shfl_xor_sync(FULLMASK, x, 2));
}
DEVI float quad_sum(float x) {
x += __shfl_xor_sync(FULLMASK, x, 1);
return x + __shfl_xor_sync(FULLMASK, x, 2);
}
DEVI int page_row(const int* pt_b, int tok, int seq) {
int tc = min(tok, max(seq - 1, 0));
#if PAGE == 1
return pt_b[tc];
#else
return pt_b[tc / PAGE] * PAGE + (tc % PAGE);
#endif
}
struct TileIt {
int seg, t, ntl, b, hp, seq;
DEVI void load(const Args& a, const int* seg_start, int s, int t0) {
seg = s; t = t0; ntl = seg_start[s + 1] - seg_start[s]; b = s / HP; hp = s % HP; seq = a.seq_lens[b];
}
DEVI void next(const Args& a, const int* seg_start) {
if (++t == ntl) {
if (seg + 1 < a.nseg) load(a, seg_start, seg + 1, 0);
else { seg++; t = 0; }
}
}
};
DEVI uint32_t lds32(uint32_t addr) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr)); return v; }
DEVI void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }
#if L == 8
struct Tr {
int P[4], S[4];
uint32_t sel0, sel1;
DEVI void init(int h, int lane) {
const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
const int C = (4 * h + (xl >> 2)) ^ (2 * t);
const int lbase = 2 * t * 128 + 4 * (xl & 3);
#pragma unroll
for (int K = 0; K < 4; K++) P[K] = lbase + ((C ^ K) << 4);
#pragma unroll
for (int k = 0; k < 4; k++) {
const int dd = 4 * xl + ((k + rot) & 3);
S[k] = h * VT_HEAD + dd * 128 + 4 * t + ((dd & 7) << 4);
}
const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
}
template <int NTW>
DEVI void run(uint8_t* smem, int sj, int vj, int tw) const {
const uint32_t vraw = smem_u32(smem + OFF_RAW + sj * RAW_BYTES + 16384);
const uint32_t vtb = smem_u32(smem + OFF_VT + vj * VT_BYTES);
uint32_t PP[4], SS[4];
#pragma unroll
for (int K = 0; K < 4; K++) PP[K] = vraw + P[K];
const uint32_t PX0 = (NTW == 4 && (tw >> 1)) ? PP[2] : PP[0], PX1 = (NTW == 4 && (tw >> 1)) ? PP[3] : PP[1];
#pragma unroll
for (int k = 0; k < 4; k++) SS[k] = vtb + S[k];
constexpr int NIT = 32 / NTW;
#pragma unroll
for (int it = 0; it < NIT; it++) {
const int item = NTW == 2 ? it : (it << 1);
const int xh = NTW == 2 ? (item & 1) : (tw >> 1);
const int kb = (item >> 1) & 3, half = item >> 3;
uint32_t r[4];
#pragma unroll
for (int i = 0; i < 4; i++)
r[i] = lds32((NTW == 4 ? ((i & 1) ? PX1 : PX0) : PP[2 * xh + (i & 1)]) + (32 * kb + 16 * half + 8 * (i >> 1) + (i & 1)) * 128);
const uint32_t x0 = prmt(r[0], r[1], sel0), x1 = prmt(r[0], r[1], sel1);
const uint32_t y0 = prmt(r[2], r[3], sel0), y1 = prmt(r[2], r[3], sel1);
const uint32_t q[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
const uint32_t kc16 = (2 * kb + half) << 4;
#pragma unroll
for (int k = 0; k < 4; k++) sts32((SS[k] ^ kc16) + 4096 * xh, q[k]);
}
}
};
DEVI void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
:: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEVI void transpose_v_wg(uint32_t vraw, uint32_t vt, int h, int w, int lane) {
const int m = lane >> 3, rr = lane & 7;
const int tok = 32 * w + 8 * m + rr;
const uint32_t lrow = vraw + tok * 128;
#if LEANP
const int dr = 2 * rr + (m & 1), chunk = 2 * w + (m >> 1);
const uint32_t srow = vt + dr * 128 + ((chunk ^ (dr & 7)) << 4);
#pragma unroll
for (int c = 0; c < 4; c++) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(lrow + (((4 * h + c) ^ rr) << 4), r0, r1, r2, r3);
stsm_x4(srow + c * 2048, prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420), prmt(r2, r3, 0x7531));
}
#else
#pragma unroll
for (int c = 0; c < 4; c++) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(lrow + (((4 * h + c) ^ (tok & 7)) << 4), r0, r1, r2, r3);
const int d = 16 * c + 2 * rr + (m & 1);
const int chunk = 2 * w + (m >> 1);
stsm_x4(vt + d * 128 + ((chunk ^ (d & 7)) << 4), prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420),
prmt(r2, r3, 0x7531));
}
#endif
}
DEVI void tr_step(uint8_t* smem, const Tr& tr, int j, int w, int lane) {
const int sj = j % STAGES, vj = j % NVT;
mbar_wait(bar_addr(smem, B_KFULL(sj)), (j / STAGES) & 1);
#ifdef TIMELINE
if (j == 0 && (threadIdx.x & 127) == 0) ((unsigned long long*)tl_dbg)[(blockIdx.x * 3) * 16 + 14] = gtime();
#endif
mbar_wait(bar_addr(smem, B_VTEMPTY(vj)), ((j / NVT) & 1) ^ 1);
#if DBGP != 1 && F16PV
{
const uint8_t* vraw = smem + OFF_RAW + sj * RAW_BYTES + 16384;
uint8_t* v16 = smem + OFF_VT + vj * VT_BYTES;
const int tid = threadIdx.x & 127;
#pragma unroll 4
for (int it2 = 0; it2 < 8; it2++) {
const int idx = it2 * 128 + tid, tok = idx >> 3, c = idx & 7, hh = c >> 2, cq = c & 3;
const uint4 x = *(const uint4*)(vraw + tok * 128 + ((c ^ (tok & 7)) << 4));
uint32_t hv[8];
const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
for (int q = 0; q < 4; q++) {
asm("{.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.rn.f16x2.e4m3x2 %0, lo;\ncvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
: "=r"(hv[2 * q]), "=r"(hv[2 * q + 1]) : "r"(xw[q]));
}
uint8_t* row = v16 + hh * VT_HEAD + tok * 128;
*(uint4*)(row + (((2 * cq) ^ (tok & 7)) << 4)) = make_uint4(hv[0], hv[1], hv[2], hv[3]);
*(uint4*)(row + (((2 * cq + 1) ^ (tok & 7)) << 4)) = make_uint4(hv[4], hv[5], hv[6], hv[7]);
}
}
#elif DBGP != 1
#if TRLDSM
{
const uint32_t vraw = smem_u32(smem + OFF_RAW + sj * RAW_BYTES + 16384);
const uint32_t vtb = smem_u32(smem + OFF_VT + vj * VT_BYTES);
transpose_v_wg(vraw, vtb, 0, w, lane);
transpose_v_wg(vraw, vtb + VT_HEAD, 1, w, lane);
}
#else
tr.run<4>(smem, sj, vj, w);
#endif
#endif
fence_async_smem();
__syncwarp();
if (lane == 0) {
mbar_arrive(bar_addr(smem, B_VFULL(vj)));
mbar_arrive(bar_addr(smem, B_EMPTY(sj)));
}
}
DEVI void transposer(const Args& a, uint8_t* smem, int n, int tw, int lane) {
Tr tr; tr.init(tw & 1, lane);
for (int j = 0; j < n; j++) {
const int sj = j % STAGES, vj = j % NVT;
mbar_wait(bar_addr(smem, B_KFULL(sj)), (j / STAGES) & 1);
mbar_wait(bar_addr(smem, B_VTEMPTY(vj)), ((j / NVT) & 1) ^ 1);
#if DBGP != 1
tr.run<2>(smem, sj, vj, tw);
#endif
fence_async_smem();
__syncwarp();
if (lane == 0) {
mbar_arrive(bar_addr(smem, B_VFULL(vj)));
mbar_arrive(bar_addr(smem, B_EMPTY(sj)));
}
}
}
#endif
DEVI void cp_async4(uint32_t dst, const void* src, int src_size) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_size) : "memory");
}
DEVI void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
DEVI uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI uint64_t pol_evict_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI void cp_async16_pol(uint32_t dst, const void* src, int src_size, uint64_t pol) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
DEVI void red_add_v4_pol(float* p, float a, float b, float c, float d, uint64_t pol) {
asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d), "l"(pol) : "memory");
}
DEVI void red_add_f32_pol(float* p, float a, uint64_t pol) {
asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.f32 [%0], %1, %2;\n" :: "l"(p), "f"(a), "l"(pol) : "memory");
}
DEVI void st_v4_pol(float* p, float a, float b, float c, float d, uint64_t pol) {
asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d), "l"(pol) : "memory");
}
DEVI void st_f32_pol(float* p, float a, uint64_t pol) {
asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;\n" :: "l"(p), "f"(a), "l"(pol) : "memory");
}
DEVI void red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory"); }
DEVI int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI int atom_add_relaxed(int* p, int v) { int o; asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;\n" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEVI void st_relaxed(int* p, int v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory"); }
#if L2POL & 1
#define GATHER16(d, s_, z) cp_async16_pol((d), (s_), (z), gpol)
#else
#define GATHER16(d, s_, z) cp_async16((d), (s_), (z))
#endif
template <int N> DEVI void cp_async_wait_group() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
#ifndef GW
#if L == 8
#define GW 2
#else
#define GW 4
#endif
#endif
#define TPW (BN / GW)
#define NTRW (GW == 4 ? 4 : 2)
#define RPL (TPW / 32)
#define PRE_ON (PRE && RPL == 1 && PAGE == 1)
DEVI const int* srec(uint8_t* smem, int r) {
return r == 0 ? (const int*)(smem + OFF_SCHED) : (const int*)(smem + OFF_SCHED2) + 4 * (r - 1);
}
DEVI int srec_n(uint8_t* smem, int r) { const int* rc = srec(smem, r); return rc[1] - rc[0]; }
DEVI void gather(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int w, int lane) {
#if SPLITK > 1
int kr = 0;
while (srec_n(smem, kr) <= 0) kr++;
int kend = srec_n(smem, kr), kbeg = 0;
TileIt it; it.load(a, seg_start, srec(smem, kr)[2], srec(smem, kr)[3]);
#else
TileIt it; it.load(a, seg_start, seg0, t0);
#endif
#if L2POL & 1
const uint64_t gpol = pol_evict_first();
#endif
#if L == 8 && GW == 4
Tr tr; tr.init(w & 1, lane);
#endif
int rv[RPL];
#define FETCH()                                                                         \
{                                                                                     \
const int* ptb = a.pt + (size_t)it.b * a.pt_stride;                                 \
_Pragma("unroll") for (int q = 0; q < RPL; q++) {                                   \
const int tok = it.t * BN + TPW * w + 32 * q + lane;                              \
const int row = page_row(ptb, tok, it.seq);                                       \
rv[q] = tok < it.seq ? row : (row | (int)0x80000000);                             \
}                                                                                   \
}
#if PRE_ON
TileIt itp = it;
const int* rows = (const int*)(smem + OFF_ROWS);
const uint32_t rows_s = smem_u32(smem + OFF_ROWS);
#define ROWFETCH(slot, ok)                                                                                \
{                                                                                                       \
const int tok_ = itp.t * BN + TPW * w + lane;                                                         \
const bool v_ = (ok) && tok_ < itp.seq;                                                               \
cp_async4(rows_s + 4 * ((slot) * BN + TPW * w + lane), a.pt + (size_t)itp.b * a.pt_stride + (v_ ? tok_ : 0), v_ ? 4 : 0); \
cp_async_commit();                                                                                    \
if (ok) itp.next(a, seg_start);                                                                       \
}
#pragma unroll 1
for (int k = 0; k < R_T; k++) ROWFETCH(k, k < n);
#else
FETCH();
#endif
STAMP(a, 0, 6);
int hp = it.hp;
const int c = lane & 7;
#if LEANP
const int rl = lane >> 3;
const uint32_t dst_e = (TPW * w + rl) * 128 + ((c ^ rl) << 4), dst_o = (TPW * w + rl) * 128 + ((c ^ (rl + 4)) << 4);
const long long vdelta = a.vc - a.kc;
#endif
for (int i = 0; i < n; i++) {
const int s = i % STAGES;
int cur[RPL];
#if PRE_ON
cp_async_wait_group<R_T - 1>();
if (i < 4) TSTAMP(a, 0, 16 + i);
__syncwarp();
{
const int rr = rows[(i % R_T) * BN + TPW * w + lane];
cur[0] = (it.t * BN + TPW * w + lane < it.seq) ? rr : (rr | (int)0x80000000);
}
const int cur_hp = it.hp;
it.next(a, seg_start);
#else
#pragma unroll
for (int q = 0; q < RPL; q++) cur[q] = rv[q];
if (i == 0) STAMP(a, 0, 7);
const int cur_hp = hp;
#if SPLITK > 1
if (i + 1 == kend && i + 1 < n) {
STAMP(a, 0, 14);
kbeg = i + 1;
do kr++; while (srec_n(smem, kr) <= 0);
kend += srec_n(smem, kr);
it.load(a, seg_start, srec(smem, kr)[2], srec(smem, kr)[3]);
} else
#endif
it.next(a, seg_start);
if (i + 1 < n) { FETCH(); hp = it.hp; }
#endif
#if PACE
if (i >= PACE) mbar_wait(bar_addr(smem, B_KFULL((i - PACE) % STAGES)), ((i - PACE) / STAGES) & 1);
#endif
PROG(a, 1000 + i * 10);
if (i < 4) TSTAMP(a, 0, 20 + i);
mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
if (i < 4) TSTAMP(a, 0, 24 + i);
PROG(a, 1001 + i * 10);
const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#if LEANP
const uint8_t* kbase = a.kc + cur_hp * 128 + c * 16;
#pragma unroll
for (int q = 0; q < RPL; q++) {
#pragma unroll
for (int j = 0; j < 8; j++) {
const int rr = __shfl_sync(FULLMASK, cur[q], 4 * j + (lane >> 3));
const uint8_t* src = kbase + (size_t)(rr & 0x7fffffff) * ROWB;
const uint32_t off = (j & 1 ? dst_o : dst_e) + q * 32 * 128 + j * 512;
const int sz = rr >= 0 ? 16 : 0;
GATHER16(kdst + off, src, sz);
GATHER16(kdst + 16384 + off, src + vdelta, sz);
}
}
#else
#pragma unroll
for (int q = 0; q < RPL; q++) {
#pragma unroll
for (int j = 0; j < 8; j++) {
const int tw = 4 * j + (lane >> 3);
const int rr = __shfl_sync(FULLMASK, cur[q], tw);
const int r = TPW * w + 32 * q + tw;
const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + cur_hp * 128 + c * 16;
const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
const int sz = rr >= 0 ? 16 : 0;
GATHER16(kdst + off, a.kc + src, sz);
GATHER16(kdst + 16384 + off, a.vc + src, sz);
}
}
#endif
cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
if (i == 0) STAMP(a, 0, 13);
#if SPLITK > 1
if (kbeg > 0 && i == kbeg) STAMP(a, 0, 12);
#endif
if (i < 16) TSTAMP(a, 0, i);
#if PRE_ON
__syncwarp();
ROWFETCH(i % R_T, i + R_T < n);
#endif
#if L == 8 && GW == 4 && !VTCONS
if (i >= LAG) tr_step(smem, tr, i - LAG, w, lane);
#endif
}
#if PRE_ON
#undef ROWFETCH
#endif
#if L == 8 && GW == 4 && !VTCONS
for (int j = max(n - LAG, 0); j < n; j++) tr_step(smem, tr, j, w, lane);
#endif
#undef FETCH
}
DEVI void e4m3x4_to_f(uint32_t w, float* f) {
uint32_t lo, hi;
asm("{.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
float2 x = __half22float2(*(__half2*)&lo), y = __half22float2(*(__half2*)&hi);
f[0] = x.x; f[1] = x.y; f[2] = y.x; f[3] = y.y;
}
DEVI void ld_bf16x8(const __nv_bfloat16* p, float* f) {
uint4 u = *(const uint4*)p;
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
for (int e = 0; e < 4; e++) { float2 x = __bfloat1622float2(p2[e]); f[2 * e] = x.x; f[2 * e + 1] = x.y; }
}
constexpr int TPR = 128 / R;
constexpr int DPT = 64 / TPR;
COLD void newtok_partial(const Args& a, uint8_t* smem, int seg, int h, int tid, float qk2, float ksc, float vsc) {
const int b = seg / HP, hp = seg % HP, kvh = hp * 2 + h;
const int slot = seg * 2 + h;
const int r = tid / TPR, dq = (tid % TPR) * DPT;
const int j = r / 8, g = r % 8;
uint8_t* nk = smem + OFF_NEW + h * 1024;
uint8_t* nv = nk + 512;
float q[DPT];
const bool rv = ROWQ(j);
const __nv_bfloat16* qp = a.qkv + (size_t)(b * LVQ + JQ(j)) * QKV_STRIDE + (kvh * 8 + g) * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT; k += 8) {
if (DPT >= 8) ld_bf16x8(qp + k, q + k);
}
if (DPT == 4) {
uint2 u = *(const uint2*)qp;
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
float2 x = __bfloat1622float2(p2[0]), y = __bfloat1622float2(p2[1]);
q[0] = x.x; q[1] = x.y; q[2] = y.x; q[3] = y.y;
}
const int jn = tid / 16, d4 = (tid % 16) * 4;
const bool act = jn < LVQ;
const int jc = act ? jn : 0;
const __nv_bfloat16* kp = a.qkv + (size_t)(b * LVQ + jc) * QKV_STRIDE + (HQ + kvh) * 64 + d4;
uint2 ku = *(const uint2*)kp, vu = *(const uint2*)(kp + HKV * 64);
const long long crow = a.loc[b * LVQ + jc];
float kx[4], vx[4];
{
const __nv_bfloat162* k2 = (const __nv_bfloat162*)&ku;
const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vu;
float2 x = __bfloat1622float2(k2[0]), y = __bfloat1622float2(k2[1]);
kx[0] = x.x; kx[1] = x.y; kx[2] = y.x; kx[3] = y.y;
x = __bfloat1622float2(v2[0]); y = __bfloat1622float2(v2[1]);
vx[0] = x.x; vx[1] = x.y; vx[2] = y.x; vx[3] = y.y;
}
float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(FULLMASK, ss, m);
#if PADQ
if (!act && jn < L) {
*(uint32_t*)(nk + jn * 64 + d4) = 0u;
*(uint32_t*)(nv + jn * 64 + d4) = 0u;
}
#endif
if (act) {
const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
const float ik = 1.f / ksc, iv = 1.f / vsc;
const uint32_t k8 = pack_e4m3x4(kx[0] * inv * ik, kx[1] * inv * ik, kx[2] * inv * ik, kx[3] * inv * ik);
const uint32_t v8 = pack_e4m3x4(vx[0] * iv, vx[1] * iv, vx[2] * iv, vx[3] * iv);
*(uint32_t*)(nk + jn * 64 + d4) = k8;
*(uint32_t*)(nv + jn * 64 + d4) = v8;
*(uint32_t*)(a.kc + crow * ROWB + kvh * 64 + d4) = k8;
*(uint32_t*)(a.vc + crow * ROWB + kvh * 64 + d4) = v8;
}
if (!rv) {
#pragma unroll
for (int k = 0; k < DPT; k++) q[k] = 0.f;
}
float qs = 0.f;
#pragma unroll
for (int k = 0; k < DPT; k++) qs += q[k] * q[k];
#pragma unroll
for (int m = 1; m < TPR; m <<= 1) qs += __shfl_xor_sync(FULLMASK, qs, m);
const float qinv = rsqrtf(qs * (1.f / 64.f) + a.eps);
#pragma unroll
for (int k = 0; k < DPT; k += 4) e4m3x4_to_f(pack_e4m3x4(q[k] * qinv, q[k + 1] * qinv, q[k + 2] * qinv, q[k + 3] * qinv), q + k);
named_sync(1 + h, 128);
float o[DPT], l = 0.f;
#pragma unroll
for (int k = 0; k < DPT; k++) o[k] = 0.f;
#if SMALLNT
#pragma unroll 1
#else
#pragma unroll
#endif
for (int jj = 0; jj < L; jj++) {
float s = 0.f;
#pragma unroll
for (int k = 0; k < DPT; k += 4) {
float kf[4];
e4m3x4_to_f(*(const uint32_t*)(nk + jj * 64 + dq + k), kf);
s += q[k] * kf[0] + q[k + 1] * kf[1] + q[k + 2] * kf[2] + q[k + 3] * kf[3];
}
#pragma unroll
for (int m = 1; m < TPR; m <<= 1) s += __shfl_xor_sync(FULLMASK, s, m);
const float p = (jj <= j && ROWQ(jj)) ? ex2(s * qk2 - RREF_C) : 0.f;
l += p;
#pragma unroll
for (int k = 0; k < DPT; k += 4) {
float vf[4];
e4m3x4_to_f(*(const uint32_t*)(nv + jj * 64 + dq + k), vf);
o[k] += p * vf[0]; o[k + 1] += p * vf[1]; o[k + 2] += p * vf[2]; o[k + 3] += p * vf[3];
}
}
#if VPLAIN || VTAIL == 1
float* ao = part_o_of(a, gridDim.x + a.nseg + seg, h) + r * 64 + dq;
#if L2POL & 2
const uint64_t spol = pol_evict_last();
#pragma unroll
for (int k = 0; k < DPT; k += 4) st_v4_pol(ao + k, o[k], o[k + 1], o[k + 2], o[k + 3], spol);
if ((tid % TPR) == 0) st_f32_pol(part_l_of(a, gridDim.x + a.nseg + seg, h) + r, l, spol);
#else
#pragma unroll
for (int k = 0; k < DPT; k += 4) *(float4*)(ao + k) = make_float4(o[k], o[k + 1], o[k + 2], o[k + 3]);
if ((tid % TPR) == 0) part_l_of(a, gridDim.x + a.nseg + seg, h)[r] = l;
#endif
#else
if (rv) {
float* ao = acc_o_of(a, slot) + r * 64 + dq;
#pragma unroll
#if L2POL & 2
const uint64_t apol = pol_evict_last();
for (int k = 0; k < DPT; k += 4) red_add_v4_pol(ao + k, o[k], o[k + 1], o[k + 2], o[k + 3], apol);
if ((tid % TPR) == 0) red_add_f32_pol(acc_l_of(a, slot) + r, l, apol);
#else
for (int k = 0; k < DPT; k += 4) red_add_v4(ao + k, o[k], o[k + 1], o[k + 2], o[k + 3]);
if ((tid % TPR) == 0) red_add_f32(acc_l_of(a, slot) + r, l);
#endif
}
#endif
}
struct GatePre { uint32_t s[DPT / 2]; int seg; };
DEVI void gate_sigmoid(const Args& a, int seg, int h, int tid, float* sg) {
const int b = seg / HP, kvh = (seg % HP) * 2 + h;
const int r = tid / TPR, dq = (tid % TPR) * DPT;
const __nv_bfloat16* gp = a.qkv + (size_t)(b * LVQ + JQ(r / 8)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + r % 8) * 64 + dq;
if (DPT >= 8) {
#pragma unroll
for (int k = 0; k < DPT; k += 8) ld_bf16x8(gp + k, sg + k);
} else {
uint2 u = *(const uint2*)gp;
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
float2 x = __bfloat1622float2(p2[0]), y = __bfloat1622float2(p2[1]);
sg[0] = x.x; sg[1] = x.y; sg[2] = y.x; sg[3] = y.y;
}
#pragma unroll
for (int k = 0; k < DPT; k++) sg[k] = __fdividef(1.f, 1.f + ex2(-sg[k] * 1.4426950408889634f));
}
struct GateRaw { uint4 u[DPT / 8 > 0 ? DPT / 8 : 1]; };
DEVI void gate_raw_issue(const Args& a, int seg, int h, int tid, GateRaw& gr) {
const int b = seg / HP, kvh = (seg % HP) * 2 + h;
const int r = tid / TPR, dq = (tid % TPR) * DPT;
const __nv_bfloat16* gp = a.qkv + (size_t)(b * LVQ + JQ(r / 8)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + r % 8) * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT / 8; k++) gr.u[k] = *(const uint4*)(gp + 8 * k);
}
DEVI void gate_raw_finalize(const GateRaw& gr, int seg, GatePre& gp) {
#pragma unroll
for (int k = 0; k < DPT / 8; k++) {
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&gr.u[k];
#pragma unroll
for (int e = 0; e < 4; e++) {
float2 x = __bfloat1622float2(p2[e]);
x.x = __fdividef(1.f, 1.f + ex2(-x.x * 1.4426950408889634f));
x.y = __fdividef(1.f, 1.f + ex2(-x.y * 1.4426950408889634f));
__half2 v = __floats2half2_rn(x.x, x.y);
gp.s[4 * k + e] = *(uint32_t*)&v;
}
}
gp.seg = seg;
}
DEVI void gate_pre_load(const Args& a, int seg, int h, int tid, GatePre& gp) {
float sg[DPT];
gate_sigmoid(a, seg, h, tid, sg);
#pragma unroll
for (int k = 0; k < DPT / 2; k++) { __half2 v = __floats2half2_rn(sg[2 * k], sg[2 * k + 1]); gp.s[k] = *(uint32_t*)&v; }
gp.seg = seg;
}
COLD void finish(const Args& a, uint8_t* smem, int seg, int h, int tid, float vsc, const GatePre& gpre) {
const int b = seg / HP, hp = seg % HP, kvh = hp * 2 + h;
const int slot = seg * 2 + h;
const int r = tid / TPR, dq = (tid % TPR) * DPT;
const int j = r / 8, g = r % 8;
const bool rv = ROWQ(j);
const int tokq = b * LVQ + JQ(j), head = kvh * 8 + g;
float o[DPT], gt[DPT];
float* ao = a.acc_o + (size_t)slot * R * 64 + r * 64 + dq;
float* al = a.acc_l + (size_t)slot * R + r;
#if VPLAIN
float l;
{
const int* sst = (const int*)(smem + OFF_SCHED) + 4;
const int NT = sst[a.nseg], G = gridDim.x;
const int c0 = (int)((unsigned)((sst[seg] + 1) * G - 1) / (unsigned)NT);
const int c1 = (int)((unsigned)(sst[seg + 1] * G - 1) / (unsigned)NT);
const float* p0 = part_o_of(a, G + a.nseg + seg, h) + r * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(p0 + k)); o[k] = v.x; o[k + 1] = v.y; o[k + 2] = v.z; o[k + 3] = v.w; }
l = __ldcg(part_l_of(a, G + a.nseg + seg, h) + r);
#pragma unroll 2
for (int cc = c0; cc <= c1; cc++) {
if ((unsigned)(cc * NT) / (unsigned)G == (unsigned)((cc + 1) * NT) / (unsigned)G) continue;
const float* pp = part_o_of(a, cc + seg, h) + r * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(pp + k)); o[k] += v.x; o[k + 1] += v.y; o[k + 2] += v.z; o[k + 3] += v.w; }
l += __ldcg(part_l_of(a, cc + seg, h) + r);
}
}
#else
#pragma unroll
for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(ao + k)); o[k] = v.x; o[k + 1] = v.y; o[k + 2] = v.z; o[k + 3] = v.w; }
const float l = __ldcg(al);
#endif
if (gpre.seg == seg) {
#pragma unroll
for (int k = 0; k < DPT / 2; k++) { float2 v = __half22float2(*(const __half2*)&gpre.s[k]); gt[2 * k] = v.x; gt[2 * k + 1] = v.y; }
} else {
gate_sigmoid(a, seg, h, tid, gt);
}
STAMP(a, 1 + h, 6);
#if FINSYNC && !VPLAIN
static_assert(32 % TPR == 0, "a row's threads must sit in one warp");
__syncwarp();
#else
named_sync(1 + h, 128);
#endif
STAMP(a, 1 + h, 7);
#if !VPLAIN
#pragma unroll
for (int k = 0; k < DPT; k += 4) *(float4*)(ao + k) = make_float4(0.f, 0.f, 0.f, 0.f);
if ((tid % TPR) == 0) *al = 0.f;
#endif
if (tid == 0) a.cnt[slot] = 0;
const float sc = vsc * __fdividef(1.f, rv ? l : 1.f);
float s2 = 0.f;
#pragma unroll
for (int k = 0; k < DPT; k++) { o[k] *= sc; s2 += o[k] * o[k]; }
#pragma unroll
for (int m = 1; m < TPR; m <<= 1) s2 += __shfl_xor_sync(FULLMASK, s2, m);
const float oinv = rsqrtf(s2 * (1.f / 64.f) + a.eps);
STAMP(a, 1 + h, 8);
__nv_bfloat16* op = a.out + (size_t)tokq * (HQ * 64) + head * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT; k += 8) {
uint4 u;
__nv_bfloat162* p2 = (__nv_bfloat162*)&u;
#pragma unroll
for (int e = 0; e < 4; e++) {
const float y0 = o[k + 2 * e] * oinv * gt[k + 2 * e];
const float y1 = o[k + 2 * e + 1] * oinv * gt[k + 2 * e + 1];
p2[e] = __floats2bfloat162_rn(y0, y1);
}
if (DPT >= 8 && rv) *(uint4*)(op + k) = u;
}
if (DPT == 4) {
__nv_bfloat162 p0 = __floats2bfloat162_rn(o[0] * oinv * gt[0], o[1] * oinv * gt[1]);
__nv_bfloat162 p1 = __floats2bfloat162_rn(o[2] * oinv * gt[2], o[3] * oinv * gt[3]);
uint2 u; *(__nv_bfloat162*)&u.x = p0; *(__nv_bfloat162*)&u.y = p1;
if (rv) *(uint2*)op = u;
}
STAMP(a, 1 + h, 9);
}
#if VTAIL
#define VTC 4000
#define VTX 4032
#ifndef VTR
#define VTR 8
#endif
#define VD (64 / VTR)
struct VtGate { uint32_t u[VD / 2]; };
DEVI void vt_gate_raw(const Args& a, int q, int d0, VtGate& g) {
const int sh = q / R, r = q % R, seg = sh >> 1, hh = sh & 1;
const int b = seg / HP, kvh = (seg % HP) * 2 + hh;
const __nv_bfloat16* gp = a.qkv + (size_t)(b * LVQ + JQ(r >> 3)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + (r & 7)) * 64 + d0;
if (VD == 4) {
const uint2 v = *(const uint2*)gp;
g.u[0] = v.x; g.u[1] = v.y;
} else {
#pragma unroll
for (int k = 0; k < VD / 8; k++) {
const uint4 v = *(const uint4*)(gp + 8 * k);
g.u[4 * k] = v.x; g.u[4 * k + 1] = v.y; g.u[4 * k + 2] = v.z; g.u[4 * k + 3] = v.w;
}
}
}
DEVI void vt_gate(const VtGate& g, float* gt) {
#pragma unroll
for (int k = 0; k < VD / 2; k++) {
const float2 x = __bfloat1622float2(*(const __nv_bfloat162*)&g.u[k]);
gt[2 * k] = __fdividef(1.f, 1.f + ex2(-x.x * 1.4426950408889634f));
gt[2 * k + 1] = __fdividef(1.f, 1.f + ex2(-x.y * 1.4426950408889634f));
}
}
COLD void vtail_finish(const Args& a, uint8_t* smem, const int* seg_start, int h, int tid, float vsc) {
const int ct = 128 * h + tid;
const int G = gridDim.x, c = blockIdx.x;
const int TOT = a.nseg * 2 * R;
const int q0 = (int)(((long long)c * TOT) / G), q1 = (int)(((long long)(c + 1) * TOT) / G);
constexpr int RPP = 256 / VTR;
const int rl = ct / VTR, d0 = (ct % VTR) * VD;
VtGate g0, g1;
vt_gate_raw(a, min(q0 + rl, TOT - 1), d0, g0);
vt_gate_raw(a, min(q0 + RPP + rl, TOT - 1), d0, g1);
named_sync(7, 256);
if (ct == 0) {
red_release_add(a.cnt + VTC, 1);
#ifdef WATCHDOG
long long spin = 0;
while (ld_acquire(a.cnt + VTC) < G) { if (++spin > (1ll << 26)) { printf("VTAIL barrier stuck: block %d\n", c); __trap(); } }
#else
while (ld_acquire(a.cnt + VTC) < G) {}
#endif
if (atom_add_relaxed(a.cnt + VTX, 1) == G - 1) { st_relaxed(a.cnt + VTC, 0); st_relaxed(a.cnt + VTX, 0); }
}
named_sync(7, 256);
STAMP(a, 1 + h, 12);
#if VTAIL == 1
const int NT = seg_start[a.nseg], NTV = NT + WPAD * max(a.nseg - 1 + WP0, 0);
#endif
#pragma unroll 1
for (int qb = q0; qb < q1; qb += RPP) {
const int q = qb + rl;
const bool act = q < q1;
const int qq = act ? q : q1 - 1;
const int sh = qq / R, r = qq % R, seg = sh >> 1, hh = sh & 1;
VtGate gg;
if (qb == q0) gg = g0;
else if (qb == q0 + RPP) gg = g1;
else vt_gate_raw(a, qq, d0, gg);
float o[VD], l = 0.f;
#pragma unroll
for (int k = 0; k < VD; k++) o[k] = 0.f;
#if VTAIL == 1
const int vf = seg_start[seg] + WPAD * (seg + WP0), vl = seg_start[seg + 1] - 1 + WPAD * (seg + WP0);
const int ca = (int)((unsigned)((vf + 1) * G - 1) / (unsigned)NTV);
const int cb = min((int)((unsigned)((vl + 1) * G - 1) / (unsigned)NTV), G - 1);
#pragma unroll 8
for (int cc = ca; cc <= cb; cc++) {
const bool ok = cc == ca || cc == cb || NTV >= G ||
(unsigned)(cc * NTV) / (unsigned)G != (unsigned)((cc + 1) * NTV) / (unsigned)G;
const float* po = part_o_of(a, cc + seg, hh) + r * 64 + d0;
float4 v[VD / 4];
#pragma unroll
for (int k = 0; k < VD / 4; k++) v[k] = __ldcg((const float4*)(po + 4 * k));
const float lv = __ldcg(part_l_of(a, cc + seg, hh) + r);
if (ok) {
#pragma unroll
for (int k = 0; k < VD / 4; k++) { o[4 * k] += v[k].x; o[4 * k + 1] += v[k].y; o[4 * k + 2] += v[k].z; o[4 * k + 3] += v[k].w; }
l += lv;
}
}
{
const float* po = part_o_of(a, G + a.nseg + seg, hh) + r * 64 + d0;
#pragma unroll
for (int k = 0; k < VD / 4; k++) {
const float4 v = __ldcg((const float4*)(po + 4 * k));
o[4 * k] += v.x; o[4 * k + 1] += v.y; o[4 * k + 2] += v.z; o[4 * k + 3] += v.w;
}
l += __ldcg(part_l_of(a, G + a.nseg + seg, hh) + r);
}
#else
{
float* ao = a.acc_o + (size_t)sh * R * 64 + r * 64 + d0;
float* al = a.acc_l + (size_t)sh * R + r;
#pragma unroll
for (int k = 0; k < VD / 4; k++) {
const float4 v = __ldcg((const float4*)(ao + 4 * k));
o[4 * k] = v.x; o[4 * k + 1] = v.y; o[4 * k + 2] = v.z; o[4 * k + 3] = v.w;
}
l = __ldcg(al);
if (act) {
#pragma unroll
for (int k = 0; k < VD / 4; k++) *(float4*)(ao + 4 * k) = make_float4(0.f, 0.f, 0.f, 0.f);
if (d0 == 0) *al = 0.f;
}
}
#endif
float gt[VD];
vt_gate(gg, gt);
const int j = r >> 3, g = r & 7;
const bool rv = ROWQ(j);
const float sc = vsc * __fdividef(1.f, rv ? l : 1.f);
float s2 = 0.f;
#pragma unroll
for (int k = 0; k < VD; k++) { o[k] *= sc; s2 += o[k] * o[k]; }
#pragma unroll
for (int m = 1; m < VTR; m <<= 1) s2 += __shfl_xor_sync(FULLMASK, s2, m);
const float oinv = rsqrtf(s2 * (1.f / 64.f) + a.eps);
if (act && rv) {
const int b = seg / HP, kvh = (seg % HP) * 2 + hh;
__nv_bfloat16* op = a.out + (size_t)(b * LVQ + JQ(j)) * (HQ * 64) + (kvh * 8 + g) * 64 + d0;
uint32_t w[VD / 2];
#pragma unroll
for (int k = 0; k < VD / 2; k++) {
__nv_bfloat162 pk = __floats2bfloat162_rn(o[2 * k] * oinv * gt[2 * k], o[2 * k + 1] * oinv * gt[2 * k + 1]);
w[k] = *(uint32_t*)&pk;
}
if (VD == 4) *(uint2*)op = make_uint2(w[0], w[1]);
else {
#pragma unroll
for (int k = 0; k < VD / 8; k++) *(uint4*)(op + 8 * k) = make_uint4(w[4 * k], w[4 * k + 1], w[4 * k + 2], w[4 * k + 3]);
}
}
}
STAMP(a, 1 + h, 4);
}
#endif
DEVI bool ticket(const Args& a, uint8_t* smem, int seg, int h, int tid, int npiece, int ntl) {
__threadfence();
named_sync(1 + h, 128);
volatile int* flag = (volatile int*)(smem + OFF_BAR + 256 + 4 * h);
if (tid == 0) {
const int old = atom_add_acqrel(a.cnt + seg * 2 + h, npiece);
*flag = (old + npiece == ntl);
}
named_sync(1 + h, 128);
const bool last = *flag;
if (last) __threadfence();
return last;
}
#if L == 8
DEVI void load_q_verify(const Args& a, uint8_t* smem, const TileIt& it, int h, int tid, int qb) {
const int r = tid >> 1, half = tid & 1;
const int kvh = it.hp * 2 + h;
const bool rv = ROWQ(r >> 3);
const __nv_bfloat16* qp = a.qkv + (size_t)(it.b * LVQ + JQ(r >> 3)) * QKV_STRIDE + (kvh * 8 + (r & 7)) * 64 + 32 * half;
float x[32];
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 32; k += 8) {
uint4 u = rv ? *(const uint4*)(qp + k) : make_uint4(0u, 0u, 0u, 0u);
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
for (int e = 0; e < 4; e++) { float2 f = __bfloat1622float2(p2[e]); x[k + 2 * e] = f.x; x[k + 2 * e + 1] = f.y; }
}
#pragma unroll
for (int k = 0; k < 32; k++) ss += x[k] * x[k];
ss += __shfl_xor_sync(FULLMASK, ss, 1);
#if QKBIAS && VTCONS == 2 && VTPOS && !IEXP16 && !F16S && !F16PV && !ONESUM && !SKEL && !POLYX && !DBGX && !QUAD && !PINGPONG
const float inv = rsqrtf(ss / 64.f + a.eps) * (a.qk_scale * *a.ksc);
#else
const float inv = rsqrtf(ss / 64.f + a.eps);
#endif
uint8_t* q = smem + OFF_Q + qb * 8192;
#pragma unroll
for (int c = 0; c < 2; c++) {
uint4 u;
u.x = pack_e4m3x4(x[16 * c + 0] * inv, x[16 * c + 1] * inv, x[16 * c + 2] * inv, x[16 * c + 3] * inv);
u.y = pack_e4m3x4(x[16 * c + 4] * inv, x[16 * c + 5] * inv, x[16 * c + 6] * inv, x[16 * c + 7] * inv);
u.z = pack_e4m3x4(x[16 * c + 8] * inv, x[16 * c + 9] * inv, x[16 * c + 10] * inv, x[16 * c + 11] * inv);
u.w = pack_e4m3x4(x[16 * c + 12] * inv, x[16 * c + 13] * inv, x[16 * c + 14] * inv, x[16 * c + 15] * inv);
const int chunk = 4 * h + 2 * half + c;
*(uint4*)(q + r * 128 + ((chunk ^ (r & 7)) << 4)) = u;
}
}
DEVI void pack_p(const float* s, uint32_t* pa) {
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const float* x = s + 16 * kb;
pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
}
}
DEVI uint32_t h2max(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t h2fma(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI uint32_t h2add(uint32_t a, uint32_t b) { uint32_t r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t h2ex2(uint32_t a) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DEVI uint32_t f2h2(float x) { __half2 v = __float2half2_rn(x); return *(uint32_t*)&v; }
DEVI float h2maxf(uint32_t a) { __half2 v = *(__half2*)&a; return fmaxf(__low2float(v), __high2float(v)); }
DEVI float h2sumf(uint32_t a) { __half2 v = *(__half2*)&a; return __low2float(v) + __high2float(v); }
DEVI uint32_t e4m3x2_from_h2(uint32_t a) {
uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(a)); return (uint32_t)r;
}
DEVI void softmax_tile_h(uint32_t* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
bool ragged, int kbase, int seq, int t) {
if (ragged) {
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
const int k0 = kbase + 8 * jb + 2 * t;
const uint32_t keep = (k0 >= seq ? 0u : 0xffffu) | (k0 + 1 >= seq ? 0u : 0xffff0000u);
const uint32_t ninf = 0xfc00fc00u & ~keep;
s[2 * jb] = (s[2 * jb] & keep) | ninf;
s[2 * jb + 1] = (s[2 * jb + 1] & keep) | ninf;
}
}
uint32_t xa[4], xb[4];
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = s[8 * q]; xb[q] = s[8 * q + 1]; }
#pragma unroll
for (int jb = 1; jb < 4; jb++) {
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = h2max(xa[q], s[8 * q + 2 * jb]); xb[q] = h2max(xb[q], s[8 * q + 2 * jb + 1]); }
}
float x0 = h2maxf(h2max(h2max(xa[0], xa[1]), h2max(xa[2], xa[3])));
float x1 = h2maxf(h2max(h2max(xb[0], xb[1]), h2max(xb[2], xb[3])));
x0 = warp_quad_max(x0) * c;
x1 = warp_quad_max(x1) * c;
const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
m0 = n0; m1 = n1;
const uint32_t c2 = f2h2(c), b0 = f2h2(8.f - u0), b1 = f2h2(8.f - u1);
uint32_t ra[2] = {0u, 0u}, rb[2] = {0u, 0u};
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
s[2 * jb] = h2ex2(h2fma(s[2 * jb], c2, b0));
s[2 * jb + 1] = h2ex2(h2fma(s[2 * jb + 1], c2, b1));
ra[jb & 1] = h2add(ra[jb & 1], s[2 * jb]);
rb[jb & 1] = h2add(rb[jb & 1], s[2 * jb + 1]);
}
l0 = fmaf(l0, al0, h2sumf(ra[0]) + h2sumf(ra[1]));
l1 = fmaf(l1, al1, h2sumf(rb[0]) + h2sumf(rb[1]));
}
DEVI void pack_p_h(const uint32_t* s, uint32_t* pa) {
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const uint32_t* x = s + 8 * kb;
pa[4 * kb + 0] = e4m3x2_from_h2(x[0]) | (e4m3x2_from_h2(x[2]) << 16);
pa[4 * kb + 1] = e4m3x2_from_h2(x[1]) | (e4m3x2_from_h2(x[3]) << 16);
pa[4 * kb + 2] = e4m3x2_from_h2(x[4]) | (e4m3x2_from_h2(x[6]) << 16);
pa[4 * kb + 3] = e4m3x2_from_h2(x[5]) | (e4m3x2_from_h2(x[7]) << 16);
}
}
DEVI float ex2_poly(float x) {
x = fmaxf(x, -24.f);
const float t = x + 12582912.f;
const float f = x - (t - 12582912.f);
const float p = fmaf(fmaf(0.23841005f, f, 0.70342261f), f, 1.00044302f);
return __int_as_float(__float_as_int(t) * 8388608 + __float_as_int(p));
}
DEVI void softmax_tile(float* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
bool ragged, int kbase, int seq, int t) {
if (ragged) {
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
const int k0 = kbase + 8 * jb + 2 * t;
if (k0 >= seq) { s[4 * jb] = -INFINITY; s[4 * jb + 2] = -INFINITY; }
if (k0 + 1 >= seq) { s[4 * jb + 1] = -INFINITY; s[4 * jb + 3] = -INFINITY; }
}
}
float xa[4], xb[4];
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
for (int jb = 1; jb < 4; jb++) {
#pragma unroll
for (int q = 0; q < 4; q++) {
xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
}
}
float x0 = fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]));
float x1 = fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]));
#if DBGX == 3 || DBGX == 5
x0 = 4.f; x1 = 4.f;
#else
x0 = warp_quad_max(x0) * c;
x1 = warp_quad_max(x1) * c;
#endif
const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
m0 = n0; m1 = n1;
const float b0 = 8.f - u0, b1 = 8.f - u1;
float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
#if DBGX == 1 || DBGX == 5
s[4 * jb] = fmaf(s[4 * jb], c, b0) * 0.01f + 1.f;
s[4 * jb + 1] = fmaf(s[4 * jb + 1], c, b0) * 0.01f + 1.f;
s[4 * jb + 2] = fmaf(s[4 * jb + 2], c, b1) * 0.01f + 1.f;
s[4 * jb + 3] = fmaf(s[4 * jb + 3], c, b1) * 0.01f + 1.f;
#elif DBGX == 2
s[4 * jb] = ex2(ex2(fmaf(s[4 * jb], c, b0)) * 1e-30f + fmaf(s[4 * jb], c, b0));
s[4 * jb + 1] = ex2(ex2(fmaf(s[4 * jb + 1], c, b0)) * 1e-30f + fmaf(s[4 * jb + 1], c, b0));
s[4 * jb + 2] = ex2(ex2(fmaf(s[4 * jb + 2], c, b1)) * 1e-30f + fmaf(s[4 * jb + 2], c, b1));
s[4 * jb + 3] = ex2(ex2(fmaf(s[4 * jb + 3], c, b1)) * 1e-30f + fmaf(s[4 * jb + 3], c, b1));
#elif POLYX
s[4 * jb] = ((jb * 4 + 0) % 8 < POLYX) ? ex2_poly(fmaf(s[4 * jb], c, b0)) : ex2(fmaf(s[4 * jb], c, b0));
s[4 * jb + 1] = ((jb * 4 + 1) % 8 < POLYX) ? ex2_poly(fmaf(s[4 * jb + 1], c, b0)) : ex2(fmaf(s[4 * jb + 1], c, b0));
s[4 * jb + 2] = ((jb * 4 + 2) % 8 < POLYX) ? ex2_poly(fmaf(s[4 * jb + 2], c, b1)) : ex2(fmaf(s[4 * jb + 2], c, b1));
s[4 * jb + 3] = ((jb * 4 + 3) % 8 < POLYX) ? ex2_poly(fmaf(s[4 * jb + 3], c, b1)) : ex2(fmaf(s[4 * jb + 3], c, b1));
#elif defined(NOFMA)
s[4 * jb] = ex2(s[4 * jb]); s[4 * jb + 1] = ex2(s[4 * jb + 1]);
s[4 * jb + 2] = ex2(s[4 * jb + 2]); s[4 * jb + 3] = ex2(s[4 * jb + 3]);
#else
s[4 * jb] = ex2(fmaf(s[4 * jb], c, b0));
s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], c, b0));
s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], c, b1));
s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], c, b1));
#endif
#if !ONESUM && !NOSUM
ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
#endif
}
#if !ONESUM && !NOSUM
l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
#endif
}
#if L == 8
#define QKB_ON (QKBIAS && VTCONS == 2 && VTPOS && !IEXP16 && !F16S && !F16PV && !ONESUM && !SKEL && !POLYX && !DBGX && !QUAD && !PINGPONG)
#else
#define QKB_ON 0
#endif
#if QKB_ON
__device__ __forceinline__ void wgmma_m64n128k32_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
#ifndef QKB_HEAD
#define QKB_HEAD 2.f
#endif
DEVI uint32_t qkb_code(float x) { return pack_e4m3x2(x, 0.f) & 0xffu; }
DEVI float qkb_val(uint32_t code) { float f[4]; e4m3x4_to_f(code, f); return f[0]; }
DEVI void qkb_parts(float b, uint32_t& code, float& used) {
const uint32_t hi = qkb_code(b);
const float fh = qkb_val(hi);
const uint32_t lo = qkb_code(b - fh);
used = fh + qkb_val(lo);
code = hi | (lo << 8);
}
DEVI void softmax_qkb(float* s, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1, uint32_t* bf,
float& bu0, float& bu1, bool ragged, int kbase, int seq, int t, uint32_t vraw, uint32_t vtd, int h,
int w, int lane, uint32_t empty_bar, bool rel, int* dbgc = nullptr) {
if (ragged) {
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
const int k0 = kbase + 8 * jb + 2 * t;
if (k0 >= seq) { s[4 * jb] = -INFINITY; s[4 * jb + 2] = -INFINITY; }
if (k0 + 1 >= seq) { s[4 * jb + 1] = -INFINITY; s[4 * jb + 3] = -INFINITY; }
}
}
float xa[4], xb[4];
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
for (int jb = 1; jb < 4; jb++) {
#pragma unroll
for (int q = 0; q < 4; q++) {
xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
}
}
float x0 = fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]));
float x1 = fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]));
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
s[4 * jb] = ex2(s[4 * jb]); s[4 * jb + 1] = ex2(s[4 * jb + 1]);
s[4 * jb + 2] = ex2(s[4 * jb + 2]); s[4 * jb + 3] = ex2(s[4 * jb + 3]);
}
transpose_v_wg(vraw, vtd, h, w, lane);
__syncwarp();
if (lane == 0 && rel) mbar_arrive(empty_bar);
x0 = warp_quad_max(x0); x1 = warp_quad_max(x1);
const bool first = m0 == -INFINITY;
#if defined(QKBV) && QKBV == 1
const bool moved = first;
#else
const bool moved = first || __any_sync(FULLMASK, x0 > 8.75f || x1 > 8.75f);
#endif
float d0 = 0.f, d1 = 0.f;
if (moved) {
#ifdef QKBDBG
if (lane == 0 && dbgc) atomicAdd(dbgc + (first ? 1 : 2), 1);
#endif
d0 = x0 == -INFINITY ? 0.f : x0 - (8.f - QKB_HEAD);
d1 = x1 == -INFINITY ? 0.f : x1 - (8.f - QKB_HEAD);
if (!first) { d0 = fmaxf(d0, 0.f); d1 = fmaxf(d1, 0.f); }
const float f0 = ex2(-d0), f1 = ex2(-d1);
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
s[4 * jb] *= f0; s[4 * jb + 1] *= f0; s[4 * jb + 2] *= f1; s[4 * jb + 3] *= f1;
}
}
#ifdef QKBDBG
if (lane == 0 && dbgc) atomicAdd(dbgc, 1);
#endif
const float n0 = 8.f - bu0 + d0, n1 = 8.f - bu1 + d1;
al0 = ex2(m0 - n0); al1 = ex2(m1 - n1);
m0 = n0; m1 = n1;
if (moved) {
uint32_t c0, c1;
qkb_parts(8.f - n0, c0, bu0);
qkb_parts(8.f - n1, c1, bu1);
bf[0] = t == 0 ? c0 : 0u;
bf[1] = t == 0 ? c1 : 0u;
}
#if !NOSUM
float ra = 0.f, rb = 0.f;
#pragma unroll
for (int jb = 0; jb < 16; jb++) { ra += s[4 * jb] + s[4 * jb + 1]; rb += s[4 * jb + 2] + s[4 * jb + 3]; }
l0 = fmaf(l0, al0, ra);
l1 = fmaf(l1, al1, rb);
#endif
}
#endif
#if IEXP16
DEVI uint32_t f2h2p(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEVI void softmax_iexp(const float* s, uint32_t* hs, float c, float& m0, float& m1, float& al0, float& al1,
bool ragged, int kbase, int seq, int t) {
#pragma unroll
for (int jb = 0; jb < 16; jb++) { hs[2 * jb] = f2h2p(s[4 * jb], s[4 * jb + 1]); hs[2 * jb + 1] = f2h2p(s[4 * jb + 2], s[4 * jb + 3]); }
if (ragged) {
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
const int k0 = kbase + 8 * jb + 2 * t;
const uint32_t keep = (k0 >= seq ? 0u : 0xffffu) | (k0 + 1 >= seq ? 0u : 0xffff0000u);
const uint32_t ninf = 0xfc00fc00u & ~keep;
hs[2 * jb] = (hs[2 * jb] & keep) | ninf;
hs[2 * jb + 1] = (hs[2 * jb + 1] & keep) | ninf;
}
}
uint32_t xa[4], xb[4];
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = hs[2 * q]; xb[q] = hs[2 * q + 1]; }
#pragma unroll
for (int jb = 4; jb < 16; jb += 4) {
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = h2max(xa[q], hs[2 * (jb + q)]); xb[q] = h2max(xb[q], hs[2 * (jb + q) + 1]); }
}
float x0 = h2maxf(h2max(h2max(xa[0], xa[1]), h2max(xa[2], xa[3])));
float x1 = h2maxf(h2max(h2max(xb[0], xb[1]), h2max(xb[2], xb[3])));
x0 = warp_quad_max(x0) * c;
x1 = warp_quad_max(x1) * c;
const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
m0 = n0; m1 = n1;
const uint32_t c8 = f2h2(8.f * c), lo = 0x66006600u;
const uint32_t b0 = f2h2(8.f * (8.f - u0) + 56.f + 1536.f - 0.5f), b1 = f2h2(8.f * (8.f - u1) + 56.f + 1536.f - 0.5f);
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
#ifdef IEXPNF
hs[2 * jb] = h2max(hs[2 * jb], lo);
hs[2 * jb + 1] = h2max(hs[2 * jb + 1], lo);
#else
hs[2 * jb] = h2max(h2fma(hs[2 * jb], c8, b0), lo);
hs[2 * jb + 1] = h2max(h2fma(hs[2 * jb + 1], c8, b1), lo);
#endif
}
}
DEVI void pack_p_iexp(const uint32_t* hs, uint32_t* pa) {
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const uint32_t* x = hs + 8 * kb;
pa[4 * kb + 0] = prmt(x[0], x[2], 0x6420u);
pa[4 * kb + 1] = prmt(x[1], x[3], 0x6420u);
pa[4 * kb + 2] = prmt(x[4], x[6], 0x6420u);
pa[4 * kb + 3] = prmt(x[5], x[7], 0x6420u);
}
}
#endif
COLD void verify_tail(const Args& a, uint8_t* smem, const int* seg_start, int h, int tid, int seg0, int seg_last,
int lo, int hi, float vsc, const GatePre& gpre, bool first_range = true) {
volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;
volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;
#if TBATCH || VBULK
for (int k = tid; k < 32; k += 128) fin[k] = 0u;
#endif
#if !NEWEARLY
if (tid < 2 && first_range) finn[tid] = 0u;
#endif
const int nmine = seg_last - seg0 + 1;
if (TPF) {
const int nnew0 = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
for (int k = tid / R; k < nmine + max(nnew0, 0); k += 128 / R) {
const int sg = k < nmine ? seg0 + k : blockIdx.x + (k - nmine) * gridDim.x;
const int rr = tid % R, kvh = (sg % HP) * 2 + h;
asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)((sg / HP) * LVQ + JQ(rr / 8)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + rr % 8) * 64));
}
}
#if VBULK
if (tid == 0) {
bulk_wait0();
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
#endif
__threadfence();
named_sync(1 + h, 128);
const int kfirst = (TBATCH || VBULK) ? 0 : nmine;
const int nnew = (NEWEARLY || !first_range) ? 0 : (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
for (int k = kfirst + tid; k < nmine + max(nnew, 0); k += 128) {
int sg, cntv;
if (k < nmine) {
sg = seg0 + k;
cntv = min(hi, seg_start[sg + 1]) - max(lo, seg_start[sg]);
} else {
sg = blockIdx.x + (k - nmine) * gridDim.x;
cntv = 1;
}
const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
const int old = atom_add_acqrel(a.cnt + sg * 2 + h, cntv);
if (old + cntv == tot) {
if (k < nmine) atomicOr((uint32_t*)&fin[k >> 5], 1u << (k & 31));
else atomicOr((uint32_t*)&finn[(k - nmine) >> 5], 1u << ((k - nmine) & 31));
}
}
named_sync(1 + h, 128);
__threadfence();
STAMP(a, 1 + h, 12);
for (int wi = 0; wi * 32 < nmine && wi < 32; wi++) {
uint32_t bits = fin[wi];
while (bits) {
const int bpos = __ffs(bits) - 1;
bits &= bits - 1;
STAMP(a, 1 + h, 3);
if (DBGC != 5) finish(a, smem, seg0 + 32 * wi + bpos, h, tid, vsc, gpre);
STAMP(a, 1 + h, 4);
}
}
for (int wi = 0; wi < 2 && first_range; wi++) {
uint32_t bits = finn[wi];
while (bits) {
const int bpos = __ffs(bits) - 1;
bits &= bits - 1;
if (DBGC != 5) finish(a, smem, blockIdx.x + (32 * wi + bpos) * gridDim.x, h, tid, vsc, gpre);
}
}
}
template <int N> struct HCt { static constexpr int v = N; };
DEVI int hval(int x) { return x; }
template <int N> DEVI constexpr int hval(HCt<N>) { return N; }
template <int HC>
DEVI void consumer_verify(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h_rt, int lo_tile,
int ibase = 0, bool first_range = true) {
const int h = HC >= 0 ? HC : h_rt;
const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
#if L2POL & 2
const uint64_t apol = pol_evict_last();
#endif
const float ksc = *a.ksc, vsc = *a.vsc;
#if QKB_ON
const float c = 1.f;
#else
const float c = a.qk_scale * ksc;
#endif
#if NEWEARLY && !VTAIL
if (first_range) {
volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;
if (tid < 2) finn[tid] = 0u;
#if !SKEL && DBGC == 0
__threadfence();
named_sync(1 + h, 128);
const int nnew = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
for (int k = tid; k < nnew; k += 128) {
const int sg = blockIdx.x + k * gridDim.x;
const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
if (atom_add_acqrel(a.cnt + sg * 2 + h, 1) + 1 == tot) atomicOr((uint32_t*)&finn[k >> 5], 1u << (k & 31));
}
#endif
named_sync(1 + h, 128);
}
#endif
#if PHASES
unsigned long long ph_t = clock64(), ph_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
int ph_last = 0;
#define PH(k) PHD(k, 0.f)
#define PHD(k, dep) do { unsigned long long _t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_t) : "f"(dep) : "memory"); ph_acc[ph_last] += _t - ph_t; ph_t = _t; ph_last = (k); } while (0)
#else
#define PH(k) do {} while (0)
#define PHD(k, dep) do {} while (0)
#endif
GatePre gpre;
gpre.seg = -1;
if (n <= 0) {
#if VTAIL
vtail_finish(a, smem, seg_start, h, tid, vsc);
#else
if (first_range) verify_tail(a, smem, seg_start, h, tid, 0, -1, 0, 0, vsc, gpre);
#endif
return;
}
TileIt it; it.load(a, seg_start, seg0, t0);
int seg_last = seg0;
if (!first_range) named_sync(1 + h, 128);
for (int k = tid; k < 32; k += 128) ((volatile uint32_t*)(smem + OFF_FIN))[32 * h + k] = 0u;
#if QKB_ON
{
uint8_t* ones = smem + OFF_ONES + tid * 128;
*(uint4*)(ones + ((0 ^ (tid & 7)) << 4)) = make_uint4(0x3838u, 0u, 0u, 0u);
*(uint4*)(ones + ((1 ^ (tid & 7)) << 4)) = make_uint4(0u, 0u, 0u, 0u);
}
fence_async_smem();
#endif
named_sync(1 + h, 128);
load_q_verify(a, smem, it, h, tid, 0);
if (n > it.ntl - it.t) {
TileIt it2; it2.load(a, seg_start, it.seg + 1, 0);
load_q_verify(a, smem, it2, h, tid, 1);
}
#if DBGP == 3
for (int gi = 0; gi < n; gi++) {
mbar_wait_kf(bar_addr(smem, B_KFULL(gi % STAGES)), (gi / STAGES) & 1);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(gi % STAGES)));
mbar_wait(bar_addr(smem, B_VFULL(gi % NVT)), (gi / NVT) & 1);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(gi % NVT)));
}
return;
#endif
#if PINGPONG
if (h == 1) asm volatile("bar.arrive 5, 256;\n" ::: "memory");
#define TURN_WAIT() asm volatile("bar.sync %0, 256;\n" :: "r"(5 + h) : "memory")
#define TURN_PASS() asm volatile("bar.arrive %0, 256;\n" :: "r"(6 - h) : "memory")
#else
#define TURN_WAIT() do {} while (0)
#define TURN_PASS() do {} while (0)
#endif
int i = ibase, pk = 0;
const int iend = ibase + n;
while (i < iend) {
const int npiece = min(it.ntl - it.t, iend - i);
const uint32_t qa = smem_u32(smem + OFF_Q + (pk & 1) * 8192) + 64 * h;
#ifdef WATCHDOG
if (npiece <= 0) { printf("BAD PIECE block %d tid %d seg %d t %d ntl %d i %d n %d\n", blockIdx.x, threadIdx.x, it.seg, it.t, it.ntl, i, n); __trap(); }
#endif
const int seg = it.seg, ntl = it.ntl, seq = it.seq;
if (pk >= 2) load_q_verify(a, smem, it, h, tid, pk & 1);
pk++;
#if GPRE
GateRaw graw;
const bool lastp = i + npiece == iend;
if (lastp) gate_raw_issue(a, seg, h, tid, graw);
#endif
if (tid < R) {
const int kvh = it.hp * 2 + h;
asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)(it.b * LVQ + JQ(tid / 8)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid % 8) * 64));
}
fence_async_smem();
named_sync(1 + h, 128);
if (i == 0) STAMP(a, 1 + h, 15);
#if F16S || F16PV == 1
uint32_t s[32];
#define QK_MMA wgmma_m64n128k32_ss_h
#define FENCE_S(x) fence_uregs32(x)
#define SOFTMAX softmax_tile_h
#define PACKP pack_p_h
#define SDEP0 __uint_as_float(s[0] | s[31])
#else
float s[64];
#define QK_MMA wgmma_m64n128k32_ss
#define FENCE_S(x) fence_regs64(x)
#define SOFTMAX softmax_tile
#define PACKP pack_p
#define SDEP0 (s[0] + s[63])
#endif
#if ONESUM
#define NO 36
#define PV_MMA wgmma_m64n72k32_rs
#define FENCE_O(x) fence_regs36(x)
#else
#define NO 32
#define PV_MMA wgmma_m64n64k32_rs
#define FENCE_O(x) fence_regs32(x)
#endif
#if F16PV
uint32_t p16[32];
float o[32];
#define OT_UNUSED
#else
float o[NO], ot[NO];
#endif
uint32_t pa[16];
float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f, al0 = 1.f, al1 = 1.f, ap0 = 1.f, ap1 = 1.f;
#if QKB_ON
uint32_t bf[4] = {0u, 0u, 0u, 0u};
float bu0 = 0.f, bu1 = 0.f;
const uint32_t ones = smem_u32(smem + OFF_ONES);
#endif
#if F16PV == 2
#pragma unroll
for (int k = 0; k < 32; k++) o[k] = 0.f;
#define CVT_P16()                                                                                                     \
_Pragma("unroll") for (int e = 0; e < 32; e++) {                                                                 \
__half2 v_ = __floats2half2_rn(s[2 * e], s[2 * e + 1]); p16[e] = *(uint32_t*)&v_;                              \
}
{
const int s0 = i % STAGES;
mbar_wait_kf(bar_addr(smem, B_KFULL(s0)), (i / STAGES) & 1);
const uint32_t ka = smem_u32(smem + OFF_RAW + s0 * RAW_BYTES) + 64 * h;
wg_fence();
wgmma_m64n128k32_ss(s, desc_sw128(qa), desc_sw128(ka), 0);
wgmma_m64n128k32_ss(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
wg_commit(); wg_wait<0>(); fence_regs64(s);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
if (!SKEL) softmax_tile(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
CVT_P16();
it.next(a, seg_start);
}
for (int k = 1; k < npiece; k++) {
const int gi = i + k;
const int sk = gi % STAGES, vp = (gi - 1) % NVT;
mbar_wait_kf(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
mbar_wait(bar_addr(smem, B_VFULL(vp)), ((gi - 1) / NVT) & 1);
const uint32_t ka = smem_u32(smem + OFF_RAW + sk * RAW_BYTES) + 64 * h;
wg_fence();
wgmma_m64n128k32_ss(s, desc_sw128(qa), desc_sw128(ka), 0);
wgmma_m64n128k32_ss(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
wg_commit();
const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * VT_HEAD);
#pragma unroll
for (int kb = 0; kb < 8; kb++)
wgmma_m64n64k16_rs_f16(o, p16[4 * kb], p16[4 * kb + 1], p16[4 * kb + 2], p16[4 * kb + 3],
desc_sw128_mn(va + kb * 2048, 0, 1024), 1);
wg_commit();
wg_wait<1>(); fence_regs64(s);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
if (!SKEL) softmax_tile(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
wg_wait<0>(); fence_regs32(o); fence_uregs32(p16);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
if (!SKEL) {
#pragma unroll
for (int e = 0; e < 32; e += 4) { o[e] *= al0; o[e + 1] *= al0; o[e + 2] *= al1; o[e + 3] *= al1; }
}
CVT_P16();
it.next(a, seg_start);
}
{
const int gl = i + npiece - 1;
const int vp = gl % NVT;
mbar_wait(bar_addr(smem, B_VFULL(vp)), (gl / NVT) & 1);
const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * VT_HEAD);
wg_fence();
#pragma unroll
for (int kb = 0; kb < 8; kb++)
wgmma_m64n64k16_rs_f16(o, p16[4 * kb], p16[4 * kb + 1], p16[4 * kb + 2], p16[4 * kb + 3],
desc_sw128_mn(va + kb * 2048, 0, 1024), 1);
wg_commit(); wg_wait<0>(); fence_regs32(o); fence_uregs32(p16);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
}
#undef CVT_P16
#elif F16PV
#pragma unroll
for (int k = 0; k < 32; k++) o[k] = 0.f;
uint32_t sB[32];
#define F16_STEP(SC, SP, GI)                                                                                          \
{                                                                                                                 \
const int gi_ = (GI);                                                                                           \
const int sk_ = gi_ % STAGES, vp_ = (gi_ - 1) % NVT;                                                            \
mbar_wait_kf(bar_addr(smem, B_KFULL(sk_)), (gi_ / STAGES) & 1);                                                    \
mbar_wait(bar_addr(smem, B_VFULL(vp_)), ((gi_ - 1) / NVT) & 1);                                                 \
const uint32_t ka_ = smem_u32(smem + OFF_RAW + sk_ * RAW_BYTES) + 64 * h;                                       \
wg_fence();                                                                                                     \
wgmma_m64n128k32_ss_h(SC, desc_sw128(qa), desc_sw128(ka_), 0);                                                  \
wgmma_m64n128k32_ss_h(SC, desc_sw128(qa + 32), desc_sw128(ka_ + 32), 1);                                        \
wg_commit();                                                                                                    \
const uint32_t va_ = smem_u32(smem + OFF_VT + vp_ * VT_BYTES + h * VT_HEAD);                                    \
_Pragma("unroll") for (int kb = 0; kb < 8; kb++)                                                               \
wgmma_m64n64k16_rs_f16(o, SP[4 * kb], SP[4 * kb + 1], SP[4 * kb + 2], SP[4 * kb + 3],                       \
desc_sw128_mn(va_ + kb * 2048, 0, 1024), 1);                                           \
wg_commit();                                                                                                    \
wg_wait<1>(); fence_uregs32(SC);                                                                                \
__syncwarp();                                                                                                   \
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk_)));                                                       \
if (!SKEL) softmax_tile_h(SC, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);           \
wg_wait<0>(); fence_regs32(o); fence_uregs32(SP);                                                               \
__syncwarp();                                                                                                   \
if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp_)));                                                     \
if (!SKEL) {                                                                                                    \
_Pragma("unroll") for (int e = 0; e < 32; e += 4) {                                                          \
o[e] *= al0; o[e + 1] *= al0; o[e + 2] *= al1; o[e + 3] *= al1;                                             \
}                                                                                                             \
}                                                                                                               \
it.next(a, seg_start);                                                                                          \
}
#define F16_DRAIN(SP)                                                                                                 \
{                                                                                                                 \
const int gl_ = i + npiece - 1;                                                                                 \
const int vp_ = gl_ % NVT;                                                                                      \
mbar_wait(bar_addr(smem, B_VFULL(vp_)), (gl_ / NVT) & 1);                                                       \
const uint32_t va_ = smem_u32(smem + OFF_VT + vp_ * VT_BYTES + h * VT_HEAD);                                    \
wg_fence();                                                                                                     \
_Pragma("unroll") for (int kb = 0; kb < 8; kb++)                                                               \
wgmma_m64n64k16_rs_f16(o, SP[4 * kb], SP[4 * kb + 1], SP[4 * kb + 2], SP[4 * kb + 3],                       \
desc_sw128_mn(va_ + kb * 2048, 0, 1024), 1);                                           \
wg_commit(); wg_wait<0>(); fence_regs32(o); fence_uregs32(SP);                                                  \
__syncwarp();                                                                                                   \
if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp_)));                                                     \
}
{
const int s0 = i % STAGES;
mbar_wait_kf(bar_addr(smem, B_KFULL(s0)), (i / STAGES) & 1);
if (i == 0) STAMP(a, 1 + h, 11);
const uint32_t ka = smem_u32(smem + OFF_RAW + s0 * RAW_BYTES) + 64 * h;
wg_fence();
wgmma_m64n128k32_ss_h(s, desc_sw128(qa), desc_sw128(ka), 0);
wgmma_m64n128k32_ss_h(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
wg_commit(); wg_wait<0>(); fence_uregs32(s);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
if (!SKEL) softmax_tile_h(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
it.next(a, seg_start);
}
int kk = 1;
for (; kk + 1 < npiece; kk += 2) {
F16_STEP(sB, s, i + kk);
F16_STEP(s, sB, i + kk + 1);
}
if (kk < npiece) {
F16_STEP(sB, s, i + kk);
F16_DRAIN(sB);
} else {
F16_DRAIN(s);
}
#undef F16_STEP
#undef F16_DRAIN
#else
#pragma unroll
for (int k = 0; k < NO; k++) o[k] = 0.f;
#if WARM
#pragma unroll 1
for (int wph = (i == 0 ? 0 : 1); wph < 2; wph++) {
const bool dry = wph == 0;
#endif
#if DINC
const uint64_t dq0 = desc_sw128(qa), dq1 = desc_sw128(qa + 32);
const uint64_t dk0 = desc_sw128(smem_u32(smem + OFF_RAW) + 64 * h);
const uint64_t dv0 = desc_sw128(smem_u32(smem + OFF_VT + h * VT_HEAD));
#endif
{
#if DINC
const int s0 = (int)((uint32_t)i % STAGES);
if (NDRY) mbar_wait_kf(bar_addr(smem, B_KFULL(s0)), ((uint32_t)i / STAGES) & 1);
#else
const int s0 = i % STAGES;
if (NDRY) mbar_wait_kf(bar_addr(smem, B_KFULL(s0)), (i / STAGES) & 1);
#endif
if (i == 0 && NDRY) STAMP(a, 1 + h, 11);
if (SPLITK > 1 && i == ibase && !first_range) STAMP(a, 1 + h, 1);
const uint32_t ka = smem_u32(smem + OFF_RAW + s0 * RAW_BYTES) + 64 * h;
TURN_WAIT();
wg_fence();
#if DINC
{
const uint64_t dk = dk0 + (uint64_t)(s0 * (RAW_BYTES >> 4));
QK_MMA(s, dq0, dk, 0);
QK_MMA(s, dq1, dk + 2, 1);
}
#else
QK_MMA(s, desc_sw128(qa), desc_sw128(ka), 0);
QK_MMA(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
#endif
#if QKB_ON
wgmma_m64n128k32_rs(s, bf, desc_sw128(ones), 1);
#endif
wg_commit();
TURN_PASS();
#if VTCONS && !VTPOS
transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (i % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane);
#if VTCONS == 1
fence_async_smem();
mbar_arrive(bar_addr(smem, B_VTRDY(i % NVT, h)));
#endif
#endif
wg_wait<0>(); FENCE_S(s);
#if !(VTCONS && VTPOS)
__syncwarp();
if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
#endif
#if IEXP16
{
uint32_t hs[32];
softmax_iexp(s, hs, c, m0, m1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
ap0 = al0; ap1 = al1;
pack_p_iexp(hs, pa);
}
#if VTCONS && VTPOS
transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (i % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane);
__syncwarp();
if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
#endif
#else
#if QKB_ON && !defined(QKBX)
softmax_qkb(s, m0, m1, l0, l1, al0, al1, bf, bu0, bu1, (it.t + 1) * BN > seq, it.t * BN, seq, t,
ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (i % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane,
bar_addr(smem, B_EMPTY(s0)), NDRY
#ifdef QKBDBG
, a.dbg
#endif
);
ap0 = al0; ap1 = al1;
#else
#if SKEL
ap0 = ap1 = 1.f;
#else
SOFTMAX(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
ap0 = al0; ap1 = al1;
#endif
#if VTCONS && VTPOS
transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (i % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane);
__syncwarp();
if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
#endif
#endif
PACKP(s, pa);
#endif
#if VTCONS == 2
fence_async_smem();
named_sync(1 + h, 128);
#endif
if (NDRY) it.next(a, seg_start);
}
#if HCONST == 2 && !WARM
const int qbuf_ = (pk - 1) & 1;
auto tile_loop = [&](auto hcv) {
const int h = hval(hcv);
const uint32_t qa = smem_u32(smem + OFF_Q + qbuf_ * 8192) + 64 * h;
#if DINC
const uint64_t dq0 = desc_sw128(qa), dq1 = desc_sw128(qa + 32);
const uint64_t dk0 = desc_sw128(smem_u32(smem + OFF_RAW) + 64 * h);
const uint64_t dv0 = desc_sw128(smem_u32(smem + OFF_VT + h * VT_HEAD));
#endif
#endif
for (int k = 1; k < (NDRY ? npiece : 2); k++) {
const int gi = i + k;
#if DINC
const int sk = (int)((uint32_t)gi % STAGES), vp = (int)((uint32_t)(gi - 1) % NVT);
PH(0);
if (NDRY) mbar_wait_kf(bar_addr(smem, B_KFULL(sk)), ((uint32_t)gi / STAGES) & 1);
#else
const int sk = gi % STAGES, vp = (gi - 1) % NVT;
PH(0);
if (NDRY) mbar_wait_kf(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
#endif
if (gi < 16 && NDRY) TSTAMP(a, 1 + h, gi);
PH(1);
const uint32_t ka = smem_u32(smem + OFF_RAW + sk * RAW_BYTES) + 64 * h;
#if !VTCONS
if (NDRY) mbar_wait(bar_addr(smem, B_VFULL(vp)), ((gi - 1) / NVT) & 1);
#elif VTCONS == 1
mbar_wait(bar_addr(smem, B_VTRDY(vp, h)), ((gi - 1) / NVT) & 1);
#endif
TURN_WAIT();
wg_fence();
#if DINC
const uint64_t dk = dk0 + (uint64_t)(sk * (RAW_BYTES >> 4));
QK_MMA(s, dq0, dk, 0);
QK_MMA(s, dq1, dk + 2, 1);
#else
QK_MMA(s, desc_sw128(qa), desc_sw128(ka), 0);
QK_MMA(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
#endif
#if QKB_ON
wgmma_m64n128k32_rs(s, bf, desc_sw128(ones), 1);
#endif
wg_commit();
PH(2);
#if DINC
const uint64_t dv = dv0 + (uint64_t)(vp * (VT_BYTES >> 4));
#pragma unroll
for (int kb = 0; kb < 4; kb++) PV_MMA(ot, pa + 4 * kb, dv + 2 * kb, kb > 0);
#else
const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * VT_HEAD);
#pragma unroll
for (int kb = 0; kb < 4; kb++) PV_MMA(ot, pa + 4 * kb, desc_sw128(va + 32 * kb), kb > 0);
#endif
wg_commit();
TURN_PASS();
#if VTCONS && !VTPOS
transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (gi % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane);
#if VTCONS == 1
fence_async_smem();
mbar_arrive(bar_addr(smem, B_VTRDY(gi % NVT, h)));
#endif
#endif
wg_wait<1>(); FENCE_S(s);
PHD(3, SDEP0);
#if !(VTCONS && VTPOS)
__syncwarp();
if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
#endif
#if DBGX == 6
wg_wait<0>(); FENCE_O(ot); fence_uregs16(pa);
#endif
#if QKB_ON && !defined(QKBX)
softmax_qkb(s, m0, m1, l0, l1, al0, al1, bf, bu0, bu1, (it.t + 1) * BN > seq, it.t * BN, seq, t,
ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (gi % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane,
bar_addr(smem, B_EMPTY(sk)), NDRY
#ifdef QKBDBG
, a.dbg
#endif
);
#else
#if IEXP16
uint32_t hs[32];
softmax_iexp(s, hs, c, m0, m1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
#elif !SKEL
SOFTMAX(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
#endif
#if VTCONS && VTPOS
transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (gi % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane);
__syncwarp();
if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
#endif
#endif
PHD(4, l0 + l1 + SDEP0);
#if DBGX != 6
wg_wait<0>(); FENCE_O(ot); fence_uregs16(pa);
#endif
PHD(5, ot[0] + ot[31]);
#if !VTCONS
__syncwarp();
if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#endif
#pragma unroll
for (int e = 0; e < NO; e += 4) {
o[e] = fmaf(o[e], ap0, ot[e]); o[e + 1] = fmaf(o[e + 1], ap0, ot[e + 1]);
o[e + 2] = fmaf(o[e + 2], ap1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], ap1, ot[e + 3]);
}
#if !SKEL
ap0 = al0; ap1 = al1;
#endif
#if IEXP16
pack_p_iexp(hs, pa);
#else
PACKP(s, pa);
#endif
#if PHASES == 2
PH(7);
#endif
#if VTCONS == 2
fence_async_smem();
named_sync(1 + h, 128);
#endif
#if PHASES == 2
PH(6);
#endif
if (gi - 1 < 16 && NDRY) TSTAMP(a, 1 + h, 16 + gi - 1);
if (NDRY) it.next(a, seg_start);
}
#if HCONST == 2 && !WARM
};
if (h == 0) tile_loop(HCt<0>{}); else tile_loop(HCt<1>{});
#endif
#if WARM
if (dry) {
#pragma unroll
for (int e = 0; e < NO; e++) o[e] = 0.f;
m0 = m1 = -INFINITY; l0 = l1 = 0.f; al0 = al1 = ap0 = ap1 = 1.f;
#if QKB_ON
bf[0] = bf[1] = 0u; bu0 = bu1 = 0.f;
#endif
}
}
#endif
{
const int gl = i + npiece - 1;
const int vp = gl % NVT;
#if !VTCONS
mbar_wait(bar_addr(smem, B_VFULL(vp)), (gl / NVT) & 1);
#elif VTCONS == 1
mbar_wait(bar_addr(smem, B_VTRDY(vp, h)), (gl / NVT) & 1);
#endif
const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * VT_HEAD);
TURN_WAIT();
wg_fence();
#pragma unroll
for (int kb = 0; kb < 4; kb++) PV_MMA(ot, pa + 4 * kb, desc_sw128(va + 32 * kb), kb > 0);
wg_commit();
TURN_PASS();
wg_wait<0>(); FENCE_O(ot); fence_uregs16(pa);
#if !VTCONS
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#endif
#pragma unroll
for (int e = 0; e < NO; e += 4) {
o[e] = fmaf(o[e], ap0, ot[e]); o[e + 1] = fmaf(o[e + 1], ap0, ot[e + 1]);
o[e + 2] = fmaf(o[e + 2], ap1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], ap1, ot[e + 3]);
}
}
#endif
#if GPRE
if (lastp) gate_raw_finalize(graw, seg, gpre);
#endif
i += npiece;
#if SKEL
if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1];
#else
#if DBGC == 1
if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1] + m0 + m1 + l1;
continue;
#endif
#if ONESUM
l0 = o[32]; l1 = o[34];
#elif NOSUM || IEXP16
l0 = 1.f; l1 = 1.f;
#else
l0 = quad_sum(l0); l1 = quad_sum(l1);
#endif
const float sc0 = ex2(m0 - 8.f - RREF_C), sc1 = ex2(m1 - 8.f - RREF_C);
const int slot = seg * 2 + h;
#if VBULK
{
float* so = (float*)(smem + OFF_STG + h * 16896);
if (tid == 0) bulk_wait_read0();
named_sync(1 + h, 128);
const int r0 = 16 * w + g;
#pragma unroll
for (int nb = 0; nb < 8; nb++) {
*(float2*)(so + r0 * 64 + 8 * nb + 2 * t) = make_float2(o[4 * nb] * sc0, o[4 * nb + 1] * sc0);
*(float2*)(so + (r0 + 8) * 64 + 8 * nb + 2 * t) = make_float2(o[4 * nb + 2] * sc1, o[4 * nb + 3] * sc1);
}
if (t == 0) { so[4096 + r0] = l0 * sc0; so[4096 + r0 + 8] = l1 * sc1; }
fence_async_smem();
named_sync(1 + h, 128);
if (tid == 0) {
bulk_reduce_add_f32(acc_o_of(a, slot), smem_u32(so), 16384);
bulk_reduce_add_f32(acc_l_of(a, slot), smem_u32(so + 4096), 256);
bulk_commit();
}
seg_last = seg;
continue;
}
#endif
#if VPLAIN || VTAIL == 1
float* ao = part_o_of(a, blockIdx.x + seg, h);
#else
float* ao = acc_o_of(a, slot);
#endif
const int r0 = 16 * w + g;
const bool odd = t & 1;
float* dst = ao + (odd ? (r0 + 8) * 64 + 2 * (t - 1) : r0 * 64 + 2 * t);
#pragma unroll
for (int nb = 0; nb < 8; nb++) {
const float a0 = o[4 * nb] * sc0, a1 = o[4 * nb + 1] * sc0, c0 = o[4 * nb + 2] * sc1, c1 = o[4 * nb + 3] * sc1;
const float x0 = __shfl_xor_sync(FULLMASK, odd ? a0 : c0, 1), x1 = __shfl_xor_sync(FULLMASK, odd ? a1 : c1, 1);
if (DBGC == 6) { if (x0 == 1234.f) dst[0] = x1; continue; }
if (DBGC == 7) { *(float4*)(dst + 8 * nb) = odd ? make_float4(x0, x1, c0, c1) : make_float4(a0, a1, x0, x1); continue; }
if (DBGC == 8) { if (odd) { red_add_f32(dst + 8 * nb, x0); red_add_f32(dst + 8 * nb + 1, x1); red_add_f32(dst + 8 * nb + 2, c0); red_add_f32(dst + 8 * nb + 3, c1); }
else { red_add_f32(dst + 8 * nb, a0); red_add_f32(dst + 8 * nb + 1, a1); red_add_f32(dst + 8 * nb + 2, x0); red_add_f32(dst + 8 * nb + 3, x1); } continue; }
#if VTAIL == 1 && (L2POL & 2)
if (odd) st_v4_pol(dst + 8 * nb, x0, x1, c0, c1, apol);
else st_v4_pol(dst + 8 * nb, a0, a1, x0, x1, apol);
#elif VPLAIN || VTAIL == 1
*(float4*)(dst + 8 * nb) = odd ? make_float4(x0, x1, c0, c1) : make_float4(a0, a1, x0, x1);
#elif L2POL & 2
if (odd) { if (ROWQ(2 * w + 1)) red_add_v4_pol(dst + 8 * nb, x0, x1, c0, c1, apol); }
else { if (ROWQ(2 * w)) red_add_v4_pol(dst + 8 * nb, a0, a1, x0, x1, apol); }
#else
if (odd) { if (ROWQ(2 * w + 1)) red_add_v4(dst + 8 * nb, x0, x1, c0, c1); }
else { if (ROWQ(2 * w)) red_add_v4(dst + 8 * nb, a0, a1, x0, x1); }
#endif
}
if (t == 0) {
#if VTAIL == 1 && (L2POL & 2)
st_f32_pol(part_l_of(a, blockIdx.x + seg, h) + r0, l0 * sc0, apol);
st_f32_pol(part_l_of(a, blockIdx.x + seg, h) + r0 + 8, l1 * sc1, apol);
#elif VPLAIN || VTAIL == 1
part_l_of(a, blockIdx.x + seg, h)[r0] = l0 * sc0;
part_l_of(a, blockIdx.x + seg, h)[r0 + 8] = l1 * sc1;
#elif L2POL & 2
if (ROWQ(2 * w)) red_add_f32_pol(acc_l_of(a, slot) + r0, l0 * sc0, apol);
if (ROWQ(2 * w + 1)) red_add_f32_pol(acc_l_of(a, slot) + r0 + 8, l1 * sc1, apol);
#else
if (ROWQ(2 * w)) red_add_f32(acc_l_of(a, slot) + r0, l0 * sc0);
if (ROWQ(2 * w + 1)) red_add_f32(acc_l_of(a, slot) + r0 + 8, l1 * sc1);
#endif
}
seg_last = seg;
#if TBATCH == 0 && !VBULK && !VTAIL
if (ticket(a, smem, seg, h, tid, npiece, ntl + 1) && tid == 0) {
volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;
fin[(seg - seg0) >> 5] |= 1u << ((seg - seg0) & 31);
}
#endif
#endif
}
#if PHASES
PH(0);
if (tid == 0 && a.dbg) {
#if PHASES == 2
unsigned long long* d = (unsigned long long*)a.dbg + (blockIdx.x * 2 + h) * 10;
for (int k = 0; k < 8; k++) d[k] = ph_acc[k];
d[8] = n;
#else
unsigned long long* d = (unsigned long long*)a.dbg + (blockIdx.x * 2 + h) * 8;
for (int k = 0; k < 6; k++) d[k] = ph_acc[k];
d[6] = n;
#endif
}
#endif
#if !SKEL
STAMP(a, 1 + h, (SPLITK > 1 && first_range) ? 14 : 2);
#if VTAIL
#if NTEND
#pragma unroll 1
for (int s = seg0 + (t0 > 0 ? 1 : 0); s <= seg_last; s++) newtok_partial(a, smem, s, h, tid, a.qk_scale * ksc, ksc, vsc);
STAMP(a, 1 + h, 3);
#endif
vtail_finish(a, smem, seg_start, h, tid, vsc);
#else
verify_tail(a, smem, seg_start, h, tid, seg0, seg_last, lo_tile, lo_tile + n, vsc, gpre, first_range);
#endif
#endif
STAMP(a, 1 + h, (SPLITK > 1 && first_range) ? 13 : 5);
}
#if QUAD
DEVI void softmax_tile32(float* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
bool ragged, int kbase, int seq, int t) {
if (ragged) {
#pragma unroll
for (int jb = 0; jb < 8; jb++) {
const int k0 = kbase + 8 * jb + 2 * t;
if (k0 >= seq) { s[4 * jb] = -INFINITY; s[4 * jb + 2] = -INFINITY; }
if (k0 + 1 >= seq) { s[4 * jb + 1] = -INFINITY; s[4 * jb + 3] = -INFINITY; }
}
}
float xa[4], xb[4];
#pragma unroll
for (int q = 0; q < 4; q++) {
xa[q] = fmaxf(fmaxf(s[4 * q], s[4 * q + 1]), fmaxf(s[4 * q + 16], s[4 * q + 17]));
xb[q] = fmaxf(fmaxf(s[4 * q + 2], s[4 * q + 3]), fmaxf(s[4 * q + 18], s[4 * q + 19]));
}
float x0 = fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]));
float x1 = fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]));
x0 = warp_quad_max(x0) * c;
x1 = warp_quad_max(x1) * c;
const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
m0 = n0; m1 = n1;
const float b0 = 8.f - u0, b1 = 8.f - u1;
float ra[2] = {0.f, 0.f}, rb[2] = {0.f, 0.f};
#pragma unroll
for (int jb = 0; jb < 8; jb++) {
s[4 * jb] = ex2(fmaf(s[4 * jb], c, b0));
s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], c, b0));
s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], c, b1));
s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], c, b1));
ra[jb & 1] += s[4 * jb] + s[4 * jb + 1];
rb[jb & 1] += s[4 * jb + 2] + s[4 * jb + 3];
}
l0 = fmaf(l0, al0, ra[0] + ra[1]);
l1 = fmaf(l1, al1, rb[0] + rb[1]);
}
DEVI void pack_p32(const float* s, uint32_t* pa) {
#pragma unroll
for (int kb = 0; kb < 2; kb++) {
const float* x = s + 16 * kb;
pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
}
}
DEVI void load_q_quad(const Args& a, uint8_t* smem, const TileIt& it, int h, int half, int tid, int qb) {
const int r = 32 * half + (tid >> 2), dc = tid & 3;
const int kvh = it.hp * 2 + h;
const bool rv = ROWQ(r >> 3);
const __nv_bfloat16* qp = a.qkv + (size_t)(it.b * LVQ + JQ(r >> 3)) * QKV_STRIDE + (kvh * 8 + (r & 7)) * 64 + 16 * dc;
float x[16];
#pragma unroll
for (int k = 0; k < 16; k += 8) {
uint4 u = rv ? *(const uint4*)(qp + k) : make_uint4(0u, 0u, 0u, 0u);
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
for (int e = 0; e < 4; e++) { float2 f = __bfloat1622float2(p2[e]); x[k + 2 * e] = f.x; x[k + 2 * e + 1] = f.y; }
}
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 16; k++) ss += x[k] * x[k];
ss = quad_sum(ss);
const float inv = rsqrtf(ss / 64.f + a.eps);
uint4 u;
u.x = pack_e4m3x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
u.y = pack_e4m3x4(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
u.z = pack_e4m3x4(x[8] * inv, x[9] * inv, x[10] * inv, x[11] * inv);
u.w = pack_e4m3x4(x[12] * inv, x[13] * inv, x[14] * inv, x[15] * inv);
const int chunk = 4 * h + dc;
*(uint4*)(smem + OFF_Q + qb * 8192 + r * 128 + ((chunk ^ (r & 7)) << 4)) = u;
}
DEVI bool ticket_pair(const Args& a, uint8_t* smem, int seg, int h, int half, int tid, int npiece, int ntl) {
__threadfence();
named_sync(BAR_PAIR(h), 256);
volatile int* flag = (volatile int*)(smem + OFF_BAR + 256 + 4 * h);
if (half == 0 && tid == 0) {
const int old = atom_add_acqrel(a.cnt + seg * 2 + h, npiece);
*flag = (old + npiece == ntl);
}
named_sync(BAR_PAIR(h), 256);
const bool last = *flag;
if (last && half == 0) __threadfence();
return last;
}
DEVI void consumer_quad(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h, int half,
int lo_tile) {
const int tid = threadIdx.x & 127, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const float ksc = *a.ksc, vsc = *a.vsc;
const float c = a.qk_scale * ksc;
if (half == 0) {
volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;
if (tid < 2) finn[tid] = 0u;
__threadfence();
named_sync(1 + h, 128);
const int nnew = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
for (int k = tid; k < nnew; k += 128) {
const int sg = blockIdx.x + k * gridDim.x;
const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
if (atom_add_acqrel(a.cnt + sg * 2 + h, 1) + 1 == tot) atomicOr((uint32_t*)&finn[k >> 5], 1u << (k & 31));
}
for (int k = tid; k < 32; k += 128) ((volatile uint32_t*)(smem + OFF_FIN))[32 * h + k] = 0u;
named_sync(1 + h, 128);
}
GatePre gpre;
gpre.seg = -1;
if (n <= 0) {
if (half == 0) verify_tail(a, smem, seg_start, h, tid, 0, -1, 0, 0, vsc, gpre);
return;
}
TileIt it; it.load(a, seg_start, seg0, t0);
int seg_last = seg0;
load_q_quad(a, smem, it, h, half, tid, 0);
if (n > it.ntl - it.t) {
TileIt it2; it2.load(a, seg_start, it.seg + 1, 0);
load_q_quad(a, smem, it2, h, half, tid, 1);
}
int i = 0, pk = 0;
while (i < n) {
const int npiece = min(it.ntl - it.t, n - i);
const uint32_t qa = smem_u32(smem + OFF_Q + (pk & 1) * 8192) + 64 * h;
const int seg = it.seg, ntl = it.ntl, seq = it.seq;
if (pk >= 2) load_q_quad(a, smem, it, h, half, tid, pk & 1);
pk++;
if (half == 0 && tid < R) {
const int kvh = it.hp * 2 + h;
asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)(it.b * LVQ + JQ(tid / 8)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid % 8) * 64));
}
fence_async_smem();
named_sync(BAR_PAIR(h), 256);
float o[32], s[32], ot[32];
uint32_t pa[8];
#pragma unroll
for (int e = 0; e < 32; e++) o[e] = 0.f;
float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
for (int k = 0; k < npiece; k++) {
const int gi = i + k;
const int sk = gi % STAGES, vp = gi % NVT;
mbar_wait_kf(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
const uint32_t ka = smem_u32(smem + OFF_RAW + sk * RAW_BYTES) + 64 * h + 8192 * half;
wg_fence();
wgmma_m64n64k32_ss_z(s, desc_sw128(qa), desc_sw128(ka));
wgmma_m64n64k32_ss(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
wg_commit();
wg_wait<0>(); fence_regs32(s);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
float al0, al1;
#if SKEL
al0 = al1 = 1.f;
#else
softmax_tile32(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN + 64 * half, seq, t);
#endif
pack_p32(s, pa);
mbar_wait(bar_addr(smem, B_VFULL(vp)), (gi / NVT) & 1);
const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * VT_HEAD) + 64 * half;
wg_fence();
wgmma_m64n64k32_rs_z(ot, pa, desc_sw128(va));
wgmma_m64n64k32_rs(ot, pa + 4, desc_sw128(va + 32), 1);
wg_commit();
wg_wait<0>(); fence_regs32(ot); fence_uregs8(pa);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#pragma unroll
for (int e = 0; e < 32; e += 4) {
o[e] = fmaf(o[e], al0, ot[e]); o[e + 1] = fmaf(o[e + 1], al0, ot[e + 1]);
o[e + 2] = fmaf(o[e + 2], al1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], al1, ot[e + 3]);
}
it.next(a, seg_start);
}
i += npiece;
#if SKEL
if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1];
#else
l0 = quad_sum(l0); l1 = quad_sum(l1);
const float sc0 = ex2(m0 - 8.f - RREF_C), sc1 = ex2(m1 - 8.f - RREF_C);
const int slot = seg * 2 + h;
float* ao = acc_o_of(a, slot);
const int r0 = 16 * w + g;
const bool odd = t & 1;
float* dst = ao + (odd ? (r0 + 8) * 64 + 2 * (t - 1) : r0 * 64 + 2 * t);
#pragma unroll
for (int nb = 0; nb < 8; nb++) {
const float a0 = o[4 * nb] * sc0, a1 = o[4 * nb + 1] * sc0, c0 = o[4 * nb + 2] * sc1, c1 = o[4 * nb + 3] * sc1;
const float x0 = __shfl_xor_sync(FULLMASK, odd ? a0 : c0, 1), x1 = __shfl_xor_sync(FULLMASK, odd ? a1 : c1, 1);
if (odd) { if (ROWQ(2 * w + 1)) red_add_v4(dst + 8 * nb, x0, x1, c0, c1); }
else { if (ROWQ(2 * w)) red_add_v4(dst + 8 * nb, a0, a1, x0, x1); }
}
if (t == 0) {
if (ROWQ(2 * w)) red_add_f32(acc_l_of(a, slot) + r0, l0 * sc0);
if (ROWQ(2 * w + 1)) red_add_f32(acc_l_of(a, slot) + r0 + 8, l1 * sc1);
}
seg_last = seg;
if (ticket_pair(a, smem, seg, h, half, tid, npiece, ntl + 1) && half == 0 && tid == 0) {
volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;
fin[(seg - seg0) >> 5] |= 1u << ((seg - seg0) & 31);
}
#endif
}
#if !SKEL
if (half == 0) verify_tail(a, smem, seg_start, h, tid, seg0, seg_last, lo_tile, lo_tile + n, vsc, gpre);
#endif
}
#endif
#endif
#if L == 1
DEVI void consumer_decode(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h) {
const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const float ksc = *a.ksc, vsc = *a.vsc;
const float c = a.qk_scale * ksc;
GatePre nogate;
nogate.seg = -1;
#if !SKEL
for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x)
if (ticket(a, smem, sg, h, tid, 1, seg_start[sg + 1] - seg_start[sg] + 1)) finish(a, smem, sg, h, tid, vsc, nogate);
#endif
if (n <= 0) return;
TileIt it; it.load(a, seg_start, seg0, t0);
int i = 0;
while (i < n) {
const int npiece = min(it.ntl - it.t, n - i);
#ifdef WATCHDOG
if (npiece <= 0) { printf("BAD PIECE block %d tid %d seg %d t %d ntl %d i %d n %d\n", blockIdx.x, threadIdx.x, it.seg, it.t, it.ntl, i, n); __trap(); }
#endif
const int seg = it.seg, ntl = it.ntl, seq = it.seq;
const int kvh = it.hp * 2 + h;
if (tid < R) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)it.b * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid) * 64));
uint32_t qa[4];
{
const __nv_bfloat16* qp = a.qkv + (size_t)it.b * QKV_STRIDE + (kvh * 8 + g) * 64 + 4 * t;
float x[16];
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 4; k++) {
uint2 u = *(const uint2*)(qp + 16 * k);
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
}
#pragma unroll
for (int k = 0; k < 16; k++) ss += x[k] * x[k];
ss = quad_sum(ss);
const float inv = rsqrtf(ss / 64.f + a.eps);
#pragma unroll
for (int k = 0; k < 4; k++) qa[k] = pack_e4m3x4(x[4 * k] * inv, x[4 * k + 1] * inv, x[4 * k + 2] * inv, x[4 * k + 3] * inv);
}
float m = -INFINITY, l = 0.f;
float o[8][4];
#pragma unroll
for (int nb = 0; nb < 8; nb++) { o[nb][0] = o[nb][1] = o[nb][2] = o[nb][3] = 0.f; }
for (int k = 0; k < npiece; k++) {
const int gi = i + k;
const int sk = gi % STAGES;
PROG(a, 100000 + gi * 10);
mbar_wait_kf(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
PROG(a, 100001 + gi * 10);
const uint32_t kbase = smem_u32(smem + OFF_RAW + sk * RAW_BYTES);
float sc[4][4];
#pragma unroll
for (int j = 0; j < 4; j++) {
sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
const int tok = 32 * w + 8 * j + (lane & 7);
const int chunk = 4 * h + (lane >> 3);
uint32_t r0, r1, r2, r3;
ldsm_x4(kbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
mma_e4m3_16832(sc[j], qa[0], 0u, qa[1], 0u, r0, r1);
mma_e4m3_16832(sc[j], qa[2], 0u, qa[3], 0u, r2, r3);
}
float p[8];
#if SKEL
#pragma unroll
for (int j = 0; j < 4; j++) { p[2 * j] = sc[j][0]; p[2 * j + 1] = sc[j][1]; }
#else
const int kb0 = it.t * BN + 32 * w + 2 * t;
const bool ragged = (it.t + 1) * BN > seq;
#pragma unroll
for (int j = 0; j < 4; j++) {
p[2 * j] = (ragged && kb0 + 8 * j >= seq) ? -INFINITY : sc[j][0];
p[2 * j + 1] = (ragged && kb0 + 8 * j + 1 >= seq) ? -INFINITY : sc[j][1];
}
float mx = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])), fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7]))) * c;
if (__any_sync(FULLMASK, mx > m)) {
mx = warp_quad_max(mx);
const float mn = fmaxf(m, mx);
const float al = ex2(m - ((mn == -INFINITY) ? 0.f : mn));
l *= al;
#pragma unroll
for (int nb = 0; nb < 8; nb++) { o[nb][0] *= al; o[nb][1] *= al; }
m = mn;
}
const float bb = 8.f - ((m == -INFINITY) ? 0.f : m);
#pragma unroll
#if NOSUM
for (int e = 0; e < 8; e++) p[e] = ex2(fmaf(p[e], c, bb));
#else
for (int e = 0; e < 8; e++) { p[e] = ex2(fmaf(p[e], c, bb)); l += p[e]; }
#endif
#endif
const uint32_t pa0 = pack_e4m3x4(p[0], p[1], p[2], p[3]);
const uint32_t pa2 = pack_e4m3x4(p[4], p[5], p[6], p[7]);
const uint32_t vbase = kbase + 16384;
#pragma unroll
for (int dc = 0; dc < 4; dc++) {
const int tok = 32 * w + 8 * (lane >> 3) + (lane & 7);
const int chunk = 4 * h + dc;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
mma_e4m3_16832(o[2 * dc], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x6420), prmt(r2, r3, 0x6420));
mma_e4m3_16832(o[2 * dc + 1], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x7531), prmt(r2, r3, 0x7531));
}
{   // C112 (A4 E521, DL port): release the stage only after the PV HMMAs: arrive address + (dep & 0)
uint32_t zlt, zgt;
asm("mov.u32 %0, %%lanemask_lt;" : "=r"(zlt));
asm("mov.u32 %0, %%lanemask_gt;" : "=r"(zgt));
const uint32_t dep = (__float_as_uint(o[0][0]) ^ __float_as_uint(o[2][0]) ^ __float_as_uint(o[4][0]) ^
__float_as_uint(o[6][0])) & zlt & zgt;
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)) + dep);
}
it.next(a, seg_start);
}
i += npiece;
#if SKEL
if (o[0][0] == 1234.5f && l == 77.f) a.acc_o[tid] = o[1][1];
#else
#if NOSUM
l = 1.f;
#else
l = quad_sum(l);
#endif
const float sc = ex2(m - 8.f - RREF_C);
float* sw = (float*)(smem + OFF_Q) + h * (4 * 8 * 64 + 32);
#pragma unroll
for (int dc = 0; dc < 4; dc++)
*(float4*)(sw + (w * 8 + g) * 64 + 16 * dc + 4 * t) =
make_float4(o[2 * dc][0] * sc, o[2 * dc + 1][0] * sc, o[2 * dc][1] * sc, o[2 * dc + 1][1] * sc);
if (t == 0) sw[4 * 8 * 64 + w * 8 + g] = l * sc;
named_sync(1 + h, 128);
const int slot = seg * 2 + h;
{
const int e = tid * 4;
float4 v0 = *(float4*)(sw + e), v1 = *(float4*)(sw + 512 + e), v2 = *(float4*)(sw + 1024 + e), v3 = *(float4*)(sw + 1536 + e);
float* dst = acc_o_of(a, slot) + e;
red_add_v4(dst, v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y, v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
if (tid < 8) {
const float* sl = sw + 4 * 8 * 64;
red_add_f32(acc_l_of(a, slot) + tid, sl[tid] + sl[8 + tid] + sl[16 + tid] + sl[24 + tid]);
}
}
PROG(a, 200000 + seg);
if (ticket(a, smem, seg, h, tid, npiece, ntl + 1)) { PROG(a, 300000 + seg); finish(a, smem, seg, h, tid, vsc, nogate); }
PROG(a, 400000 + seg);
named_sync(1 + h, 128);
#endif
}
}
#endif
extern "C" __global__ void __launch_bounds__(NTHR, 1) a4_full(Args a) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
#if defined(D1PDL) && D1PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
int* sched = (int*)(smem + OFF_SCHED);
int* seg_start = sched + 4;
const int tid = threadIdx.x;
#ifdef TIMELINE
if (tid == 0) tl_dbg = a.dbg;
#endif
STAMP(a, tid >> 7, 0);
const int wg = tid >> 7;
#ifndef PFIRST
#define PFIRST 0
#endif
#if PFIRST
if (__builtin_expect(wg == 0, 1)) {
#else
if (wg == 0) {
#endif
if (tid < 32) {
int carry = 0;
if (tid == 0) seg_start[0] = 0;
for (int base = 0; base < a.nseg; base += 32) {
const int sgi = base + tid;
int v = sgi < a.nseg ? seg_tiles(a.seq_lens, sgi) : 0;
#pragma unroll
for (int m = 1; m < 32; m <<= 1) { int u = __shfl_up_sync(FULLMASK, v, m); if (tid >= m) v += u; }
if (sgi < a.nseg) seg_start[sgi + 1] = carry + v;
carry += __shfl_sync(FULLMASK, v, 31);
}
STAMP(a, 0, 2);
const int NT = carry, G = gridDim.x, cta = blockIdx.x;
__syncwarp();
#if SCHED1
const int NTV = NT + WPAD * max(a.nseg - 1 + WP0, 0), GV = SPLITK * G;
const int vc0 = SPLITK > 1 ? VCTA(cta, 0) : cta;
const int vlo = (int)((unsigned)(vc0 * NTV) / (unsigned)GV), vhi = (int)((unsigned)((vc0 + 1) * NTV) / (unsigned)GV);
int sl = 0, sh = 0;
for (int base = 0; base < a.nseg; base += 32) {
const int sgi = base + tid;
const int e = sgi < a.nseg ? seg_start[sgi + 1] + WPAD * (sgi + WP0) : 0x7fffffff;
sl += __popc(__ballot_sync(FULLMASK, e <= vlo));
sh += __popc(__ballot_sync(FULLMASK, e <= vhi));
}
auto rof = [&](int v, int sg) -> int {
if (sg >= a.nseg) return NT;
const int vs = seg_start[sg] + WPAD * max(sg - 1 + WP0, 0);
return seg_start[sg] + max(0, v - vs - ((sg > 0 || WP0) ? WPAD : 0));
};
const int lo = rof(vlo, sl);
const int hi = vc0 + 1 == GV ? NT : rof(vhi, sh);
const int seg0 = min(sl, a.nseg);
#if EARLYPT
if (lo < hi && tid < 4 * EARLYPT) {
const int b = seg0 / HP, seqb = a.seq_lens[b];
const int tok = min((lo - seg_start[seg0] + (tid >> 2)) * BN + (tid & 3) * (32 * PAGE), max(seqb - 1, 0));
asm volatile("prefetch.global.L2 [%0];" :: "l"(a.pt + (size_t)b * a.pt_stride + tok / PAGE));
}
#endif
#if SPLITK > 1
#pragma unroll 1
for (int r = 1; r < SPLITK; r++) {
const int vc = VCTA(cta, r);
const int vlo2 = (int)((unsigned)(vc * NTV) / (unsigned)GV), vhi2 = (int)((unsigned)((vc + 1) * NTV) / (unsigned)GV);
int sl2 = 0, sh2 = 0;
for (int base = 0; base < a.nseg; base += 32) {
const int sgi = base + tid;
const int e = sgi < a.nseg ? seg_start[sgi + 1] + WPAD * (sgi + WP0) : 0x7fffffff;
sl2 += __popc(__ballot_sync(FULLMASK, e <= vlo2));
sh2 += __popc(__ballot_sync(FULLMASK, e <= vhi2));
}
const int lo2 = rof(vlo2, sl2), hi2 = vc + 1 == GV ? NT : rof(vhi2, sh2), sg2 = min(sl2, a.nseg);
if (tid == 0) {
int* rc = (int*)(smem + OFF_SCHED2) + 4 * (r - 1);
rc[0] = lo2; rc[1] = hi2; rc[2] = sg2; rc[3] = lo2 - seg_start[sg2];
}
}
#endif
STAMP(a, 0, 3);
#else
auto real_of = [&](int v) -> int {
if (WPAD == 0) return v;
int sg = 0;
for (int base = 0; base < a.nseg; base += 32) {
const int sgi = base + tid;
sg += __popc(__ballot_sync(FULLMASK, sgi < a.nseg && seg_start[sgi + 1] + WPAD * sgi <= v));
}
if (sg >= a.nseg) return NT;
const int vs = seg_start[sg] + WPAD * max(sg - 1, 0);
return seg_start[sg] + max(0, v - vs - (sg > 0 ? WPAD : 0));
};
const int NTV = NT + WPAD * max(a.nseg - 1, 0);
const int lo = real_of((int)((unsigned)(cta * NTV) / (unsigned)G));
const int hi = cta + 1 == G ? NT : real_of((int)((unsigned)((cta + 1) * NTV) / (unsigned)G));
STAMP(a, 0, 3);
int seg0 = 0;
for (int base = 0; base < a.nseg; base += 32) {
const int sgi = base + tid;
const bool before = sgi < a.nseg && seg_start[sgi + 1] <= lo;
seg0 += __popc(__ballot_sync(FULLMASK, before));
}
#endif
if (tid == 0) {
sched[0] = lo; sched[1] = hi; sched[2] = seg0; sched[3] = lo - seg_start[min(seg0, a.nseg)];
for (int s = 0; s < STAGES; s++) {
mbar_init(bar_addr(smem, B_KFULL(s)), 32 * GW);
mbar_init(bar_addr(smem, B_EMPTY(s)), (L == 8 && !VTCONS) ? NTRW + 4 * NCW : 4 * NCW);
}
for (int v = 0; v < NVT; v++) {
mbar_init(bar_addr(smem, B_VFULL(v)), NTRW);
mbar_init(bar_addr(smem, B_VTEMPTY(v)), 4 * NCW);
mbar_init(bar_addr(smem, B_VTRDY(v, 0)), 128);
mbar_init(bar_addr(smem, B_VTRDY(v, 1)), 128);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
STAMP(a, 0, 4);
}
named_sync(3, 128);
STAMP(a, 0, 15);
asm volatile("bar.arrive 4, %0;\n" :: "n"(NTHR) : "memory");
reg_dealloc<PREG>();
STAMP(a, 0, 5);
const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
#if SPLITK > 1
int n = 0;
for (int r = 0; r < SPLITK; r++) n += max(srec_n(smem, r), 0);
#else
const int n = hi - lo;
#endif
PROG(a, 2);
#if L == 8 && ONESUM
for (int e = tid; e < NVT * 2 * 64; e += 128) {
const int v = e / 128, hh = (e / 64) & 1, wd = e & 63;
uint4* p = (uint4*)(smem + OFF_VT + v * VT_BYTES + hh * VT_HEAD + 64 * 128) + wd;
const uint32_t x = wd < 8 ? 0x38383838u : 0u;
*p = make_uint4(x, x, x, x);
}
fence_async_smem();
#endif
if (n > 0) {
const int w = tid >> 5, lane = tid & 31;
#if L == 8
if (w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
else if (GW == 2) transposer(a, smem, n, w - GW, lane);
STAMP(a, 0, 1);
#else
if (w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
#endif
}
PROG(a, 999);
} else {
#if QUAD
const int cw = wg - 1, h = cw & 1, half = cw >> 1, ctid = tid - 128 * wg;
#else
const int h = wg - 1, ctid = tid - 128 * wg;
constexpr int half = 0;
#endif
#if !SKEL && DBGC != 4 && DBGC != 1
if (half == 0 && !NTEND) {
const float ksc = *a.ksc, vsc = *a.vsc;
for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x) newtok_partial(a, smem, sg, h, ctid, a.qk_scale * ksc, ksc, vsc);
}
#endif
STAMP(a, 1 + h, 10);
named_sync(4, NTHR);
reg_alloc<CREG>();
const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
const int n = hi - lo;
PROG(a, 3);
#if L == 8 && QUAD
consumer_quad(a, smem, seg_start, seg0, t0, n, h, half, lo);
#elif L == 8 && HCONST == 1
if (h == 0) consumer_verify<0>(a, smem, seg_start, seg0, t0, n, 0, lo);
else consumer_verify<1>(a, smem, seg_start, seg0, t0, n, 1, lo);
#elif L == 8 && SPLITK > 1
{
int ib = 0;
#if SPLITKU
#pragma unroll
#else
#pragma unroll 1
#endif
for (int r = 0; r < SPLITK; r++) {
const int* rc = srec(smem, r);
const int rn = rc[1] - rc[0];
consumer_verify<-1>(a, smem, seg_start, rc[2], rc[3], rn, h, rc[0], ib, r == 0);
ib += max(rn, 0);
}
}
#elif L == 8
consumer_verify<-1>(a, smem, seg_start, seg0, t0, n, h, lo);
#else
consumer_decode(a, smem, seg_start, seg0, t0, n, h);
#endif
PROG(a, 999);
}
}
"""
_a4_SRC = _a4rt_HELPERS + _a4_KERNEL
_a4_SRC_ATW = _a4_SRC.replace('__launch_bounds__(NTHR, 1) a4_full(Args a) {\nextern __shared__ __align__(1024) uint8_t smem_raw[];\n#if defined(D1PDL) && D1PDL\nasm volatile("griddepcontrol.wait;" ::: "memory");\nasm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n', '__launch_bounds__(NTHR, 1) a4_full(Args a) {\nextern __shared__ __align__(1024) uint8_t smem_raw[];\n#if D1PDL == 2\nasm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#elif D1PDL == 4\nasm volatile("griddepcontrol.wait;" ::: "memory");\n#elif D1PDL == 5\n#elif defined(D1PDL) && D1PDL\nasm volatile("griddepcontrol.wait;" ::: "memory");\nasm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n').replace('PROG(a, 999);\n} else {\n#if QUAD\nconst int cw = wg - 1, h = cw & 1, half = cw >> 1, ctid = tid - 128 * wg;', 'PROG(a, 999);\n} else {\n#if D1PDL == 2 || D1PDL == 5\nasm volatile("griddepcontrol.wait;" ::: "memory");   // AT2 A4W\n#endif\n#if QUAD\nconst int cw = wg - 1, h = cw & 1, half = cw >> 1, ctid = tid - 128 * wg;')
_a4_WS = {}
_a4_NSM = {}
def _a4_num_sms(dev):
 key = str(dev)
 if key not in _a4_NSM:
  _a4_NSM[key] = torch.cuda.get_device_properties(dev).multi_processor_count
 return _a4_NSM[key]
def _a4_workspace(dev, nseg, R, ncopy=1):
 key = str(dev)
 need_o, need_s = ncopy * nseg * 2 * R * 64, ncopy * nseg * 2
 ws = _a4_WS.get(key)
 if ws is None or ws[0].numel() < need_o or ws[2].numel() < need_s:
  n_o = max(need_o, 64 * 2 * 64 * 64)
  n_s = max(need_s, 4096)
  ws = (torch.zeros(n_o, dtype=torch.float32, device=dev), torch.zeros(n_s * 64, dtype=torch.float32, device=dev),
     torch.zeros(n_s, dtype=torch.int32, device=dev))
  _a4_WS[key] = ws
 return ws
def _a4_smem_bytes(stages, nvt, L=8, vbulk=0, onesum=0, f16pv=0, pre=0, splitk=1):
 vt = (32768 if f16pv else (18432 if onesum else 16384)) if L == 8 else 0
 off_sched = stages * 32768 + nvt * vt + 17408 + (33792 if (L == 8 and vbulk) else 0) + 2048 + 512 + 256
 if pre:
  return off_sched + 4128 + 8 * 128 * 4 + 1024
 return off_sched + 16 + 4 * 1025 + 16 * (splitk - 1) + 1024
def _a4_get_kernel(L, HQ, HKV, PAGE, tune=None, padq=0, pdl=False):
 tune = dict(_a4_TUNE, **(tune or {}))
 defines = dict(L=L, HQ=HQ, HKV=HKV, PAGE=PAGE, STAGES=(tune.get("stages8", tune["stages"]) if L == 8 else tune["stages"]), NVT=tune["nvt"], LAG=tune["lag"],
       SKEL=tune["skel"], DBGP=tune["dbgp"], DBGC=tune["dbgc"], TBATCH=tune["tbatch"], COLDNI=tune["coldni"], TPF=tune["tpf"], NEWEARLY=tune["newearly"], GPRE=tune["gpre"], VBULK=(tune["vbulk"] if L == 8 else 0), DBGX=tune["dbgx"], PHASES=tune["phases"], PINGPONG=tune["pingpong"], VTCONS=(tune["vtcons"] if L == 8 else 0), TRLDSM=tune["trldsm"], F16S=tune["f16s"], ONESUM=(tune["onesum"] if L == 8 else 0), F16PV=(tune["f16pv"] if L == 8 else 0), POLYX=tune["polyx"], LEANP=(tune["leanp"] if L == 8 else 0), QUAD=(tune["quad"] if L == 8 else 0), PADQ=(padq if L == 8 else 0), NOSUM=(tune["nosum"] if L == 8 else 0), PRE=tune["pre"], PACE=tune["pace"], PFIRST=tune["pfirst"], SMALLNT=(tune["smallnt"] if L == 8 else 0), SCHED1=(tune["sched1"] if L == 8 else 0), WARM=(tune["warm"] if L == 8 else 0), IEXP16=(tune["iexp16"] if L == 8 else 0), WPAD=(tune["wpad"] if tune["wpad"] >= 0 else (4 if L == 8 else 0)), VPLAIN=(tune["vplain"] if L == 8 else 0), PREG=tune["preg"], CREG=tune["creg"], RREF_C=f"{_a4_RREF}f", L2POL=(tune.get("l2pol", 0) if L == 8 else 0), FINSYNC=(tune.get("finsync", 0) if L == 8 else 0), SPLITK=(tune.get("splitk", 1) if L == 8 else 1), SPLITKI=tune.get("splitki", 1), SPLITKU=tune.get("splitku", 1), VTAIL=(tune.get("vtail", 0) if L == 8 else 0), EARLYPT=(tune.get("earlypt", 0) if L == 8 else 0), VTR=tune.get("vtr", 8), NTEND=(tune.get("ntend", 0) if L == 8 else 0), QKBIAS=(tune.get("qkbias", 0) if L == 8 else 0), VTPOS=(tune.get("vtpos", 0) if L == 8 else 0), DINC=(tune.get("dinc", 0) if L == 8 else 0), HCONST=(tune.get("hconst", 0) if L == 8 else 0))
 if pdl:
  defines["D1PDL"] = 1
  if _AT_SMALL & 640:
   defines["D1PDL"] = (5 if _AT_SMALL & 512 else 2) if (_AT_SMALL & 128 and L == 1) else 4 if _AT_SMALL & 512 else 1
 if tune.get("gw"):
  defines["GW"] = tune["gw"]
 if not tune.get("hint", 1) or L != 8:
  defines["MBAR_HINT"] = 0
 if tune.get("tl"):
  defines["TIMELINE"] = 1
 if tune.get("wd") or os.environ.get("A4_WD", "0") not in ("", "0"):
  defines["WATCHDOG"] = 1
 return _a4rt_build(_a4_SRC_ATW if defines.get("D1PDL", 0) > 1 else _a4_SRC, "a4_full", defines), tune
class _a4_Args:
    pass
def _a4_full_attn_a4(data, tune=None):
    import ctypes
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV = cfg["num_q_heads"], cfg["num_kv_heads"]
    assert cfg["window"] == 0 and cfg["head_dim"] == 64 and HQ == 8 * HKV and HKV % 2 == 0 and 1 <= L <= 8
    LV = L
    L = 1 if LV == 1 else 8
    HP = HKV // 2
    NSEG = B * HP
    assert NSEG <= 1024
    R = 8 * L
    qkv = data["qkv"]
    dev = qkv.device
    if cfg.get("kv_scale", 1.0) != 1.0:
        tune = dict(tune or {}, qkbias=0)
    k, tune = _a4_get_kernel(L, HQ, HKV, cfg["page_size"], tune, padq=int(LV != L), pdl=_ATTN_PDL)
    G = tune["ctas"] or _a4_num_sms(dev)
    if L == 8 and tune.get("vtail"):
        assert G <= _a4_num_sms(dev), "VTAIL grid barrier: every CTA must be resident (1 CTA / SM)"
    ncopy = 1
    acc_o, acc_l, cnt = _a4_workspace(dev, NSEG, R, ncopy)
    nslot = (G + 2 * NSEG) * 2 if L == 8 else 1
    part_o = torch.empty(nslot * R * 64, dtype=torch.float32, device=dev)
    part_l = torch.empty(nslot * R, dtype=torch.float32, device=dev)
    out = torch.empty((B, LV, HQ * 64), dtype=torch.bfloat16, device=dev)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    class A(ctypes.Structure):
        _fields_ = [("qkv", ctypes.c_uint64), ("seq", ctypes.c_uint64), ("pt", ctypes.c_uint64), ("loc", ctypes.c_uint64),
                    ("kc", ctypes.c_uint64), ("vc", ctypes.c_uint64), ("ksc", ctypes.c_uint64), ("vsc", ctypes.c_uint64),
                    ("out", ctypes.c_uint64), ("acc_o", ctypes.c_uint64), ("acc_l", ctypes.c_uint64),
                    ("cnt", ctypes.c_uint64), ("pt_stride", ctypes.c_int32), ("nseg", ctypes.c_int32),
                    ("qk_scale", ctypes.c_float), ("eps", ctypes.c_float), ("dbg", ctypes.c_uint64),
                    ("ncopy", ctypes.c_int32), ("part_o", ctypes.c_uint64), ("part_l", ctypes.c_uint64),
                    ("lv", ctypes.c_int32)]
    args = A(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["page_table"].data_ptr(), data["cache_loc"].data_ptr(),
             data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
             data["v_scale"].data_ptr(), out.data_ptr(), acc_o.data_ptr(), acc_l.data_ptr(), cnt.data_ptr(),
             data["page_table"].stride(0), NSEG, qk_scale, 1e-5, tune.get("dbg_ptr", 0), ncopy, part_o.data_ptr(),
             part_l.data_ptr(), LV)
    k.launch((G,), (640 if (L == 8 and tune["quad"]) else 384,), _a4_smem_bytes((tune.get("stages8", tune["stages"]) if L == 8 else tune["stages"]), tune["nvt"], L, tune["vbulk"], tune["onesum"], tune["f16pv"], tune["pre"], (tune.get("splitk", 1) if L == 8 else 1)) + (17408 if (L == 8 and tune.get("qkbias")) else 0), [args], pdl=_ATTN_PDL)
    return out
A4_VERIFY_MIN_WORK = 8
_A4_READY = {}
def _a4_ready(cfg, padq=0):
 key = (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], padq)
 if key not in _A4_READY:
  ok = _A4_IMPORT_OK
  if ok:
   try:
    for L in ((8,) if padq else (1, 8)):
     _a4_get_kernel(L, *key[:3], padq=padq)
   except Exception as e:
    print(f"[a4] NVRTC build/load failed ({str(e).splitlines()[0][:160]!r}); full layers use the Triton/Gluon path")
    ok = False
  _A4_READY[key] = ok
 return _A4_READY[key]
def _a4_eligible(cfg):
 if cfg["window"] != 0 or cfg["head_dim"] != 64:
  return False
 hq, hkv, L = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["q_len"]
 if hq != 8 * hkv or hkv % 2 or not 1 <= L <= 8:
  return False
 work = cfg["batch"] * (hkv // 2)
 if work > 1024 or (L == 8 and work < A4_VERIFY_MIN_WORK):
  return False
 return _a4_ready(cfg, int(1 < L < 8))
_NATIVE_L = (1, 2, 4, 8)
def _chunked_q(*a, **k):
 raise RuntimeError('trimmed')
_A5_KERNEL = r"""
#define HQ 16
#define HKV 2
#define ROWB 128
#define WIN 2048
#define SPAN (WIN / CL)
#define NW (NT / 32)
#define PROD (L == 8 && HG == 1 && (NT == 288 || NT == 320 || NT == 384))
#define NPW (PROD ? (NT - 256) / 32 : 0)
#define NWC (PROD ? 8 : NW)
#define TPW (SPAN / (WSP ? 2 : NWC))
#define RPL ((TPW + 31) / 32)
#define CPR (8 * HG / 2)
#define RPI (32 / CPR)
#ifndef VH
#define VH 0
#endif
#ifndef WSP
#define WSP 0
#endif
#if WSP && !VH
#error "WSP needs VH"
#endif
#if VH && (L != 8 || HG != 1 || (NT != 128 && NT != 256))
#error "VH: verify one-tile CTAs only (L=8, HG=1, NT=128 or 256)"
#endif
#define HLP (VH && WSP && NT == 256)
#define NSUB (VH ? 2 : 1)
#define LQ (VH ? L / 2 : L)
#define R (8 * LQ * HG)
#define ROWJ(r) (jh * LQ + ((r) / 8) % LQ)
#define ROWH(r) ((r) / (8 * LQ))
#define ROWS_OWN (R / CL)
#define NREC (CL + 1)
#define REC 144
#ifndef QFIRST
#define QFIRST 1
#endif
#ifndef ABL
#define ABL 0
#endif
#ifndef FM
#define FM (L == 8)
#endif
#ifndef PD
#define PD 2
#endif
#define FM8 (FM && !GCOMB && NREC <= 4 && ROWS_OWN >= 8)
#ifndef FMS
#define FMS HLP
#endif
#ifndef SCB
#define SCB BULK
#endif
#ifndef HTR_DEF
#define HTR_DEF 0
#endif
#ifndef IEXP
#define IEXP (L == 8 && !VH)
#endif
#if FMS && !(HLP && ROWS_OWN == 2 && NW == 8)
#error "FMS: HLP (2 owned rows, 8 warps) only"
#endif
#define NRI8 ((ROWS_OWN + 4 * NW - 1) / (4 * NW))
#define QKV_STRIDE ((2 * HQ + 2 * HKV) * 64)
#define FULL 0xffffffffu
#define NTILE (SPAN / 128)
#define TSPL (L == 8 && HG == 1 && (NT == 256 || PROD) && NTILE >= 2)
#if PROD && !TSPL
#error "PROD needs TSPL (>= 2 tiles per CTA)"
#endif
#define RB (HG == 2 ? 128 : 64)
#define TILEB (128 * RB)
#define NH64 (SPAN / 64)
#ifndef SHQV
#define SHQV 0
#endif
#define SHQV_ON (SHQV && L == 8 && HG == 1 && !VH && !TSPL && !GCOMB && !PDL && QFIRST && !WSP && CL >= 8 && CL <= 16)
#define QPC (64 / CL)
#define OFF_K 0
#define OFF_V (OFF_K + SPAN * RB)
#define OFF_Q (OFF_V + SPAN * RB)
#if L == 1
#define Q_BYTES 1024
#define OFF_P (OFF_Q + Q_BYTES)
#define P_BYTES (2 * NTILE * 1024)
#define OFF_VT (OFF_P + P_BYTES)
#define VT_BYTES 0
#else
#define Q_BYTES (64 * RB)
#define OFF_P (OFF_Q + Q_BYTES)
#define P_BYTES 0
#define OFF_VT (OFF_P)
#define VT_BYTES (TSPL ? 4 * 8192 : (NTILE > 1 ? 2 : 1) * HG * 8192)
#endif
#define VT_HEAD 8192
#define OFF_RED (OFF_VT + VT_BYTES)
#define RED_BYTES (L == 1 ? NW * 2 * 8 * 4 : 0)
#define X_BYTES (TSPL ? 128 * 36 * 4 : 0)
#define OFF_X (OFF_RED + RED_BYTES)
#define OFF_CS (OFF_X + X_BYTES)
#define OFF_NEW (OFF_CS + L * 32 * 8)
#if L == 8
#define OFF_STG OFF_K
#define OFF_RECV (OFF_NEW + 2 * L * 128)
#else
#define OFF_STG (OFF_NEW + 2 * L * 128)
#define OFF_RECV (OFF_STG + R * REC)
#endif
#define OFF_BAR (OFF_RECV + NREC * ROWS_OWN * REC)
#define GSLOT_OFF (OFF_STG + ((R * REC + 127) & ~127))
#define GGATE_OFF (GSLOT_OFF + CL * (R + ROWS_OWN) * REC)
#if GCOMB == 2
static_assert(GGATE_OFF + R * 128 <= OFF_V + SPAN * RB, "GFIN slots + gates must fit in the K/V tiles");
#endif
#define OFF_WS (OFF_BAR + 16)
#define OFF_PIDX (OFF_WS + (FM ? NW * 128 : 0))
#define OFF_FULL (OFF_PIDX + (PROD ? SPAN * 4 : 0))
#define OFF_MS (OFF_FULL + (PROD ? NTILE * 8 : 0))
#define SMEM_BYTES (OFF_MS + (FMS ? 8 * 66 * 4 : 0))
struct Args {
const __nv_bfloat16* qkv; const int* seq_lens; const int* pt; const long long* loc;
uint8_t* kc; uint8_t* vc; const float* ksc; const float* vsc; const float* invf;
__nv_bfloat16* out; int pt_stride; float qk_scale; float eps; unsigned long long* ts; int seq_guess;
uint8_t* ws; int* cnt;
};
DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEVI void bulk_s2c(uint32_t rdst, uint32_t lsrc, uint32_t bytes, uint32_t rbar) {
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(rdst), "r"(lsrc), "r"(bytes), "r"(rbar) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_wait_cl(uint32_t a, uint32_t parity) {
asm volatile("{\n.reg .pred p;\nW_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
"@!p bra W_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
DEVI void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
DEVI uint32_t lds32(uint32_t addr) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr)); return v; }
DEVI void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }
DEVI void sts8(uint32_t addr, uint32_t v) { asm volatile("st.shared.u8 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }
#ifdef TIMELINE
DEVI uint64_t gtd(float dep) { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : "f"(dep)); return t; }
#define STAMP(k, dep) do { if (tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd(dep); } while (0)
#else
#define STAMP(k, dep) do {} while (0)
#endif
DEVI int swzc(int c, int row) { return HG == 2 ? (c ^ (row & 7)) : (c ^ ((row >> 1) & 3)); }
DEVI uint64_t desc_sw64(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEVI uint64_t desc_kv(uint32_t saddr) { return HG == 2 ? desc_sw128(saddr) : desc_sw64(saddr); }
#if HG == 1
#define VSYNC(hl) asm volatile("bar.sync 1, 128;\n" ::: "memory")
#else
#define VSYNC(hl) named_sync(1 + (hl), 128)
#endif
DEVI uint32_t ie_f2h2p(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEVI uint32_t ie_h2fma(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI uint32_t ie_h2max(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t ie_f2h2(float x) { __half2 v = __float2half2_rn(x); return *(uint32_t*)&v; }
DEVI uint32_t ie_code(uint32_t sh, uint32_t c8, uint32_t bh) { return ie_h2max(ie_h2fma(sh, c8, bh), 0x66006600u); }
DEVI float quad_sum(float x) { x += __shfl_xor_sync(FULL, x, 1); return x + __shfl_xor_sync(FULL, x, 2); }
DEVI float quad_max(float x) { x = fmaxf(x, __shfl_xor_sync(FULL, x, 1)); return fmaxf(x, __shfl_xor_sync(FULL, x, 2)); }
DEVI int page_row(const int* ptb, int tok) {
#if PAGE == 1
return ptb[tok];
#else
return ptb[tok / PAGE] * PAGE + (tok % PAGE);
#endif
}
DEVI float2 rope_cs(int pos, float f) {
const float ang = __fmul_rn((float)pos, f);
const float k = rintf(ang * 0.15915494309189535f);
float r = fmaf(-k, 6.28125f, ang);
r = fmaf(-k, 1.9353071795864769e-3f, r);
float c, s;
asm("cos.approx.f32 %0, %1;" : "=f"(c) : "f"(r));
asm("sin.approx.f32 %0, %1;" : "=f"(s) : "f"(r));
return make_float2(c, s);
}
DEVI void bf16x8_to_f(uint4 u, float* f) {
const __nv_bfloat162* p = (const __nv_bfloat162*)&u;
#pragma unroll
for (int e = 0; e < 4; e++) { const float2 x = __bfloat1622float2(p[e]); f[2 * e] = x.x; f[2 * e + 1] = x.y; }
}
DEVI void e4m3x4_to_f(uint32_t w, float* f) {
uint32_t lo, hi;
asm("{.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
const float2 x = __half22float2(*(__half2*)&lo), y = __half22float2(*(__half2*)&hi);
f[0] = x.x; f[1] = x.y; f[2] = y.x; f[3] = y.y;
}
DEVI uint32_t h2u(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }
#if TSPL
#define TPT 32
#else
#define TPT (128 / (WSP ? 2 : NW))
#endif
DEVI int rmap(int w, int i) {
#if TSPL
return 128 * (2 * (i / 32) + (w >> 2)) + 32 * (w & 3) + (i % 32);
#elif L == 8
return 128 * (i / TPT) + TPT * w + (i % TPT);
#else
return w * TPW + i;
#endif
}
DEVI int slot_of(int tau) {
const int u = tau & 15;
return (tau & 16) | (4 * ((u & 7) >> 1)) | (2 * (u >> 3)) | (u & 1);
}
#if L == 8
struct Tr {
int P[4], S[4];
uint32_t sel0, sel1;
DEVI void init(int h, int lane) {
const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
const int C = (4 * h + (xl >> 2)) ^ (2 * t);
const int lbase = 2 * t * 128 + 4 * (xl & 3);
#pragma unroll
for (int K = 0; K < 4; K++) P[K] = lbase + ((C ^ K) << 4);
#pragma unroll
for (int k = 0; k < 4; k++) {
const int dd = 4 * xl + ((k + rot) & 3);
S[k] = h * VT_HEAD + dd * 128 + 4 * t + ((dd & 7) << 4);
}
const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
}
DEVI void init64(int lane) {
const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
const int C = xl >> 2;
const int lbase = 2 * t * 64 + 4 * (xl & 3);
P[0] = lbase + ((C ^ t) << 4); P[1] = P[0];
P[2] = lbase + (((C + 2) ^ t) << 4); P[3] = P[2];
#pragma unroll
for (int k = 0; k < 4; k++) {
const int dd = 4 * xl + ((k + rot) & 3);
S[k] = dd * 128 + 4 * t + ((dd & 7) << 4);
}
const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
}
DEVI void run_half(uint32_t vraw, uint32_t vtb, int wi, int hw) const {
const int xh = wi & 1;
const uint32_t PX0 = vraw + (xh ? P[2] : P[0]), PX1 = vraw + (xh ? P[3] : P[1]);
uint32_t SS[4];
#pragma unroll
for (int k = 0; k < 4; k++) SS[k] = vtb + S[k] + 4096 * xh;
const int kb = 2 * hw + (wi >> 1);
#pragma unroll
for (int half = 0; half < 2; half++) {
uint32_t r[4];
#pragma unroll
for (int i = 0; i < 4; i++) r[i] = lds32(((i & 1) ? PX1 : PX0) + (32 * kb + 16 * half + 8 * (i >> 1) + (i & 1)) * RB);
const uint32_t x0 = prmt(r[0], r[1], sel0), x1 = prmt(r[0], r[1], sel1);
const uint32_t y0 = prmt(r[2], r[3], sel0), y1 = prmt(r[2], r[3], sel1);
const uint32_t q[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
const uint32_t kc16 = (2 * kb + half) << 4;
#pragma unroll
for (int k = 0; k < 4; k++) sts32(SS[k] ^ kc16, q[k]);
}
}
DEVI void run_head(uint32_t vraw, uint32_t vtb, int wi) const {
const int xh = wi & 1;
const uint32_t PX0 = vraw + (xh ? P[2] : P[0]), PX1 = vraw + (xh ? P[3] : P[1]);
uint32_t SS[4];
#pragma unroll
for (int k = 0; k < 4; k++) SS[k] = vtb + S[k] + 4096 * xh;
#pragma unroll
for (int it = 0; it < 4; it++) {
const int kb = 2 * (wi >> 1) + (it & 1), half = it >> 1;
uint32_t r[4];
#pragma unroll
for (int i = 0; i < 4; i++) r[i] = lds32(((i & 1) ? PX1 : PX0) + (32 * kb + 16 * half + 8 * (i >> 1) + (i & 1)) * RB);
const uint32_t x0 = prmt(r[0], r[1], sel0), x1 = prmt(r[0], r[1], sel1);
const uint32_t y0 = prmt(r[2], r[3], sel0), y1 = prmt(r[2], r[3], sel1);
const uint32_t q[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
const uint32_t kc16 = (2 * kb + half) << 4;
#pragma unroll
for (int k = 0; k < 4; k++) sts32(SS[k] ^ kc16, q[k]);
}
}
};
DEVI void pack_p(const float* s, uint32_t* pa) {
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const float* x = s + 16 * kb;
pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
}
}
#endif
extern "C" __global__ void __launch_bounds__(NT) a5_slide(Args a) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
#if defined(D1PDL) && D1PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int clid = blockIdx.x / CL;
#if GCOMB
const int rank = blockIdx.x % CL;
#else
const int rank = (int)cluster_rank();
#endif
const int b = clid / ((2 / HG) * NSUB);
const int hsel = (HG == 2) ? 0 : (clid % 2);
const int jh = VH ? (clid / (2 / HG)) % NSUB : 0;
const bool lastcta = rank == CL - 1;
const int* ptb = a.pt + (size_t)b * a.pt_stride;
#if SPEC
int rv[RPL];
{
const int lo = max(a.seq_guess - (WIN - 1), 0), t0 = lo + rank * SPAN;
#pragma unroll
for (int q = 0; q < RPL; q++) rv[q] = page_row(ptb, min(t0 + rmap(w, 32 * q + lane), max(a.seq_guess - 1, 0)));
}
#endif
const int seq = a.seq_lens[b];
const float invf_l = a.invf[lane];
const float ksc = *a.ksc, vsc = *a.vsc;
STAMP(0, 0.f);
#if !PDL
#define QKV_EARLY 1
#else
#define QKV_EARLY 0
#endif
#if L == 1
constexpr int QPT = 8;
const int qrow = tid >> 3, qd0 = (tid & 7) * 8;
const int qh = qrow >> 3;
#else
constexpr int QPT = 32;
const int qwg = tid >> 7, qr = WSP ? 16 * (((tid - 64) >> 1) >> 3) + (((tid - 64) >> 1) & 7) : (tid & 127) >> 1, qd0 = (tid & 1) * 32;
const int qh = hsel + qwg;
#endif
uint4 qraw[QPT / 8];
auto load_q = [&]() {
#if L == 1
qraw[0] = *(const uint4*)(a.qkv + (size_t)b * QKV_STRIDE + qrow * 64 + qd0);
#else
#pragma unroll
for (int k = 0; k < 4; k++) {
#if VH
qraw[k] = ((qr >> 3) & 1) ? make_uint4(0u, 0u, 0u, 0u)
: *(const uint4*)(a.qkv + (size_t)(b * L + jh * LQ + (qr >> 4)) * QKV_STRIDE + (qh * 8 + (qr & 7)) * 64 + qd0 + 8 * k);
#else
qraw[k] = *(const uint4*)(a.qkv + (size_t)(b * L + (qr >> 3)) * QKV_STRIDE + (qh * 8 + (qr & 7)) * 64 + qd0 + 8 * k);
#endif
}
#endif
};
uint32_t graw[(ROWS_OWN + NW - 1) / NW];
#if FM8
uint4 graw8[NRI8];
#endif
auto load_gate = [&]() {
#if FMS
if ((w & 3) == 0) {
const int lr = w >> 2;
const int r = rank * ROWS_OWN + lr;
const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
graw[0] = *(const uint32_t*)(a.qkv + ((size_t)b * L + j) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + ((hsel + hh) * 8 + gg) * 64 + 2 * lane);
}
return;
#endif
#if FM8
#pragma unroll
for (int i = 0; i < NRI8; i++) {
const int lr = 4 * w + (lane >> 3) + 4 * NW * i;
graw8[i] = make_uint4(0u, 0u, 0u, 0u);
if (lr < ROWS_OWN) {
const int r = rank * ROWS_OWN + lr;
const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
graw8[i] = *(const uint4*)(a.qkv + ((size_t)b * L + j) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + ((hsel + hh) * 8 + gg) * 64 + 8 * (lane & 7));
}
}
return;
#endif
#pragma unroll
for (int i = 0; i < (ROWS_OWN + NW - 1) / NW; i++) {
const int lr = w + i * NW;
if (lr < ROWS_OWN) {
const int r = rank * ROWS_OWN + lr;
const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
graw[i] = *(const uint32_t*)(a.qkv + ((size_t)b * L + j) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + ((hsel + hh) * 8 + gg) * 64 + 2 * lane);
}
}
};
uint2 kraw = make_uint2(0u, 0u), vraw2 = make_uint2(0u, 0u);
long long crow = 0;
const int ntid = HLP ? tid - 128 : tid;
const int njn = ntid / (HG * 16), nhh = (ntid / 16) % HG, nq4 = ntid % 16;
const bool nact = HLP ? (tid >= 128) : (tid < L * HG * 16);
auto load_new = [&]() {
if (nact) {
const __nv_bfloat16* kp = a.qkv + (size_t)(b * L + njn) * QKV_STRIDE + (HQ + hsel + nhh) * 64 + 4 * nq4;
kraw = *(const uint2*)kp;
vraw2 = *(const uint2*)(kp + HKV * 64);
crow = a.loc[b * L + njn];
}
};
const bool qthr = WSP ? (tid >= 64 && tid < 128) : (L == 8) ? (NT <= 128 * HG || tid < 128 * HG) : (NT <= 128 || tid < 128);
#if SHQV_ON
const int sq_row = rank * QPC + ((lane >> 2) & (QPC - 1)), sq_c = lane & 3;
const bool sq_act = w == 0 && lane < 4 * QPC;
float4 sq_f0 = make_float4(0.f, 0.f, 0.f, 0.f), sq_f1 = sq_f0;
qraw[0] = make_uint4(0u, 0u, 0u, 0u); qraw[1] = qraw[0];
if (sq_act) {
const __nv_bfloat16* qp = a.qkv + (size_t)(b * L + (sq_row >> 3)) * QKV_STRIDE + (hsel * 8 + (sq_row & 7)) * 64 + 16 * sq_c;
qraw[0] = *(const uint4*)qp; qraw[1] = *(const uint4*)(qp + 8);
sq_f0 = *(const float4*)(a.invf + 8 * sq_c); sq_f1 = *(const float4*)(a.invf + 8 * sq_c + 4);
}
load_gate(); load_new();
#else
if (QKV_EARLY) { if (qthr) load_q(); load_gate(); load_new(); }
#endif
const int lo = max(seq - (WIN - 1), 0);
const int t0 = lo + rank * SPAN;
#if SPEC
if (__any_sync(FULL, seq != a.seq_guess)) {
#pragma unroll
for (int q = 0; q < RPL; q++) rv[q] = page_row(ptb, min(t0 + rmap(w, 32 * q + lane), max(seq - 1, 0)));
}
#else
int rv[RPL];
#pragma unroll
for (int q = 0; q < RPL; q++) rv[q] = page_row(ptb, min(t0 + rmap(w, 32 * q + lane), max(seq - 1, 0)));
#endif
#pragma unroll
for (int q = 0; q < RPL; q++) {
const int r = rmap(w, 32 * q + lane);
if (!(t0 + r < seq && (32 * q + lane) < TPW)) rv[q] |= (int)0x80000000;
}
STAMP(1, (float)rv[0]);
#if PROD
if (w < NWC) {
#pragma unroll
for (int q = 0; q < RPL; q++)
if (32 * q + lane < TPW) ((int*)(smem + OFF_PIDX))[rmap(w, 32 * q + lane)] = rv[q];
}
#endif
#if PROD
auto produce_all = [&]() {
const uint32_t kb = smem_u32(smem + OFF_K), vb = smem_u32(smem + OFF_V);
const int c = lane & 3;
const int* pidx = (const int*)(smem + OFF_PIDX);
#pragma unroll 1
for (int tt = w - NWC; tt < NTILE; tt += NPW) {
#pragma unroll 4
for (int jj = 0; jj < 16; jj++) {
const int r = 128 * tt + 8 * jj + (lane >> 2);
const int rr = pidx[r];
const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + hsel * 64 + c * 16;
const uint32_t off = r * RB + (swzc(c, r) << 4);
const int sz = rr >= 0 ? 16 : 0;
cp_async16(kb + off, a.kc + src, sz);
cp_async16(vb + off, a.vc + src, sz);
}
cp_async_arrive_noinc(smem_u32(smem + OFF_FULL) + 8 * tt);
}
};
#endif
auto issue_q = [&](const int q, const int rvq) {
const uint32_t kb = smem_u32(smem + OFF_K), vb = smem_u32(smem + OFF_V);
const int c = lane % CPR;
#pragma unroll
for (int j = 0; j < 32 / RPI; j++) {
const int tw = RPI * j + lane / CPR;
const int rr = __shfl_sync(FULL, rvq, tw);
if (32 * q + tw < TPW) {
const int r = rmap(w, 32 * q + tw);
const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + hsel * 64 * (HG == 1) + c * 16;
const uint32_t off = r * RB + (swzc(c, r) << 4);
const int sz = rr >= 0 ? 16 : 0;
cp_async16(kb + off, a.kc + src, sz);
cp_async16(vb + off, a.vc + src, sz);
}
#if L == 8
if ((32 * q + RPI * (j + 1)) % TPT == 0) asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
};
#if !PDL && QFIRST
const uint32_t bar = smem_u32(smem + OFF_BAR);
#if !GCOMB
if (tid == 0) {
mbar_init(bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(bar, CL * ROWS_OWN * REC);
#if SHQV_ON
mbar_init(bar + 8, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(bar + 8, 64 * RB);
#endif
}
#endif
#if PROD
if (tid == 0) {
for (int tt = 0; tt < NTILE; tt++) mbar_init(smem_u32(smem + OFF_FULL) + 8 * tt, 32);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
#endif
#if SHQV_ON
__syncthreads();
cl_arrive();
const float cs = a.qk_scale * ksc;
float qf[QPT];
qf[0] = 0.f;
if (w == 0) {
#if SHQV == 2
#pragma unroll
for (int q = 0; q < RPL; q++) issue_q(q, rv[q]);
#endif
uint32_t q8[4];
{
float x[16];
bf16x8_to_f(qraw[0], x); bf16x8_to_f(qraw[1], x + 8);
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 16; k++) ss += x[k] * x[k];
ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2);
const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
const int pos = seq + (sq_row >> 3);
const float fq[8] = {sq_f0.x, sq_f0.y, sq_f0.z, sq_f0.w, sq_f1.x, sq_f1.y, sq_f1.z, sq_f1.w};
#pragma unroll
for (int k = 0; k < 4; k++) {
float y[4];
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const float2 c2 = rope_cs(pos, fq[2 * k + e2]);
const float x0 = x[4 * k + 2 * e2] * inv, x1 = x[4 * k + 2 * e2 + 1] * inv;
y[2 * e2] = x0 * c2.x - x1 * c2.y;
y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
}
q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
}
}
cl_wait();
if (sq_act) {
const uint32_t laddr = smem_u32(smem + OFF_Q) + sq_row * RB + (swzc(sq_c, sq_row) << 4);
#pragma unroll 1
for (int dst = 0; dst < CL; dst++)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];"
:: "r"(mapa(laddr, dst)), "r"(mapa(bar + 8, dst)), "r"(q8[0]), "r"(q8[1]), "r"(q8[2]), "r"(q8[3]) : "memory");
}
#if SHQV != 2
#pragma unroll
for (int q = 0; q < RPL; q++) issue_q(q, rv[q]);
#endif
} else {
#pragma unroll
for (int q = 0; q < RPL; q++) issue_q(q, rv[q]);
}
for (int i = tid; i < L * 32; i += NT) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
__syncthreads();
STAMP(2, 0.f);
#elif WSP
if (w < 2) {
#pragma unroll
for (int q = 0; q < RPL; q++) issue_q(q, rv[q]);
} else if (w < 4) {
for (int i = tid - 64; i < L * 32; i += 64) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
named_sync(3, 64);
}
const float cs = a.qk_scale * ksc;
float qf[QPT];
if (qthr) {
#pragma unroll
for (int k = 0; k < QPT / 8; k++) bf16x8_to_f(qraw[k], qf + 8 * k);
float ss = 0.f;
#pragma unroll
for (int k = 0; k < QPT; k++) ss += qf[k] * qf[k];
#if L == 1
ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2); ss += __shfl_xor_sync(FULL, ss, 4);
const int jq = 0;
#else
ss += __shfl_xor_sync(FULL, ss, 1);
const int jq = VH ? jh * LQ + (qr >> 4) : (qr >> 3);
#endif
const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
const float2* cst = (const float2*)(smem + OFF_CS) + jq * 32;
uint32_t q8[QPT / 4];
#pragma unroll
for (int k = 0; k < QPT / 4; k++) {
float y[4];
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const float2 c2 = cst[(qd0 + 4 * k + 2 * e2) >> 1];
const float x0 = qf[4 * k + 2 * e2] * inv, x1 = qf[4 * k + 2 * e2 + 1] * inv;
y[2 * e2] = x0 * c2.x - x1 * c2.y;
y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
}
q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
e4m3x4_to_f(q8[k], qf + 4 * k);
}
#if L == 1
{
const int row = qrow & 7, chunk = 4 * qh + (qd0 >> 4);
const uint32_t addr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(addr), "r"(q8[0]), "r"(q8[1]) : "memory");
}
#else
{
const int row = qr;
#pragma unroll
for (int k = 0; k < 2; k++) {
const int chunk = 4 * qh * (HG == 2 ? 1 : 0) + (qd0 >> 4) + k;
const uint32_t addr = smem_u32(smem + OFF_Q) + row * RB + (swzc(chunk, row) << 4);
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(q8[4 * k]), "r"(q8[4 * k + 1]), "r"(q8[4 * k + 2]), "r"(q8[4 * k + 3]) : "memory");
}
}
#endif
}
__syncthreads();
#if !GCOMB
cl_arrive();
#endif
STAMP(2, 0.f);
#else
for (int i = tid; i < L * 32; i += NT) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
const float cs = a.qk_scale * ksc;
__syncthreads();
#if !GCOMB
cl_arrive();
#endif
float qf[QPT];
if (qthr) {
#pragma unroll
for (int k = 0; k < QPT / 8; k++) bf16x8_to_f(qraw[k], qf + 8 * k);
float ss = 0.f;
#pragma unroll
for (int k = 0; k < QPT; k++) ss += qf[k] * qf[k];
#if L == 1
ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2); ss += __shfl_xor_sync(FULL, ss, 4);
const int jq = 0;
#else
ss += __shfl_xor_sync(FULL, ss, 1);
const int jq = VH ? jh * LQ + (qr >> 4) : (qr >> 3);
#endif
const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
const float2* cst = (const float2*)(smem + OFF_CS) + jq * 32;
uint32_t q8[QPT / 4];
#pragma unroll
for (int k = 0; k < QPT / 4; k++) {
float y[4];
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const float2 c2 = cst[(qd0 + 4 * k + 2 * e2) >> 1];
const float x0 = qf[4 * k + 2 * e2] * inv, x1 = qf[4 * k + 2 * e2 + 1] * inv;
y[2 * e2] = x0 * c2.x - x1 * c2.y;
y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
}
q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
e4m3x4_to_f(q8[k], qf + 4 * k);
}
#if L == 1
{
const int row = qrow & 7, chunk = 4 * qh + (qd0 >> 4);
const uint32_t addr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(addr), "r"(q8[0]), "r"(q8[1]) : "memory");
}
#else
{
const int row = qr;
#pragma unroll
for (int k = 0; k < 2; k++) {
const int chunk = 4 * qh * (HG == 2 ? 1 : 0) + (qd0 >> 4) + k;
const uint32_t addr = smem_u32(smem + OFF_Q) + row * RB + (swzc(chunk, row) << 4);
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(q8[4 * k]), "r"(q8[4 * k + 1]), "r"(q8[4 * k + 2]), "r"(q8[4 * k + 3]) : "memory");
}
}
#endif
}
{
#if PROD
if (w >= NWC) produce_all();
#else
#pragma unroll
for (int q = 0; q < RPL; q++) {
if (TSPL && q >= PD) break;
if (WSP && w >= 2) break;
issue_q(q, rv[q]);
}
#endif
#if L == 1
asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
STAMP(2, 0.f);
#endif
#else
{
#if PROD
#else
#pragma unroll
for (int q = 0; q < RPL; q++) {
if (TSPL && q >= PD) break;
if (WSP && w >= 2) break;
issue_q(q, rv[q]);
}
#endif
#if L == 1
asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
STAMP(2, 0.f);
const uint32_t bar = smem_u32(smem + OFF_BAR);
#if !GCOMB
if (tid == 0) {
mbar_init(bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(bar, CL * ROWS_OWN * REC);
}
#endif
#if PROD
if (tid == 0) {
for (int tt = 0; tt < NTILE; tt++) mbar_init(smem_u32(smem + OFF_FULL) + 8 * tt, 32);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
#endif
for (int i = tid; i < L * 32; i += NT) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
#if PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
if (qthr) load_q();
load_gate(); load_new();
#endif
const float cs = a.qk_scale * ksc;
__syncthreads();
#if !GCOMB
cl_arrive();
#endif
#if PROD
if (w >= NWC) produce_all();
#endif
float qf[QPT];
if (qthr) {
#pragma unroll
for (int k = 0; k < QPT / 8; k++) bf16x8_to_f(qraw[k], qf + 8 * k);
float ss = 0.f;
#pragma unroll
for (int k = 0; k < QPT; k++) ss += qf[k] * qf[k];
#if L == 1
ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2); ss += __shfl_xor_sync(FULL, ss, 4);
const int jq = 0;
#else
ss += __shfl_xor_sync(FULL, ss, 1);
const int jq = VH ? jh * LQ + (qr >> 4) : (qr >> 3);
#endif
const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
const float2* cst = (const float2*)(smem + OFF_CS) + jq * 32;
uint32_t q8[QPT / 4];
#pragma unroll
for (int k = 0; k < QPT / 4; k++) {
float y[4];
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const float2 c2 = cst[(qd0 + 4 * k + 2 * e2) >> 1];
const float x0 = qf[4 * k + 2 * e2] * inv, x1 = qf[4 * k + 2 * e2 + 1] * inv;
y[2 * e2] = x0 * c2.x - x1 * c2.y;
y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
}
q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
e4m3x4_to_f(q8[k], qf + 4 * k);
}
#if L == 1
{
const int row = qrow & 7, chunk = 4 * qh + (qd0 >> 4);
const uint32_t addr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(addr), "r"(q8[0]), "r"(q8[1]) : "memory");
}
#else
{
const int row = qr;
#pragma unroll
for (int k = 0; k < 2; k++) {
const int chunk = 4 * qh * (HG == 2 ? 1 : 0) + (qd0 >> 4) + k;
const uint32_t addr = smem_u32(smem + OFF_Q) + row * RB + (swzc(chunk, row) << 4);
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(q8[4 * k]), "r"(q8[4 * k + 1]), "r"(q8[4 * k + 2]), "r"(q8[4 * k + 3]) : "memory");
}
}
#endif
}
#endif
{
if (nact) {
float kx[4], vx[4];
{
const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kraw;
const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vraw2;
float2 x = __bfloat1622float2(k2[0]), y = __bfloat1622float2(k2[1]);
kx[0] = x.x; kx[1] = x.y; kx[2] = y.x; kx[3] = y.y;
x = __bfloat1622float2(v2[0]); y = __bfloat1622float2(v2[1]);
vx[0] = x.x; vx[1] = x.y; vx[2] = y.x; vx[3] = y.y;
}
float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2);
ss += __shfl_xor_sync(FULL, ss, 4); ss += __shfl_xor_sync(FULL, ss, 8);
const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
const float ik = 1.f / ksc, iv = 1.f / vsc;
const float2* cst = (const float2*)(smem + OFF_CS) + njn * 32;
float y[4];
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const float2 c2 = cst[2 * nq4 + e2];
const float x0 = kx[2 * e2] * inv, x1 = kx[2 * e2 + 1] * inv;
y[2 * e2] = (x0 * c2.x - x1 * c2.y) * ik;
y[2 * e2 + 1] = (x0 * c2.y + x1 * c2.x) * ik;
}
const uint32_t k8 = pack_e4m3x4(y[0], y[1], y[2], y[3]);
const uint32_t v8 = pack_e4m3x4(vx[0] * iv, vx[1] * iv, vx[2] * iv, vx[3] * iv);
const int kvh = hsel + nhh;
if (lastcta && jh == 0) {
*(uint32_t*)(a.kc + crow * ROWB + kvh * 64 + 4 * nq4) = k8;
*(uint32_t*)(a.vc + crow * ROWB + kvh * 64 + 4 * nq4) = v8;
}
*(uint32_t*)(smem + OFF_NEW + njn * 128 + kvh * 64 + 4 * nq4) = k8;
*(uint32_t*)(smem + OFF_NEW + L * 128 + njn * 128 + kvh * 64 + 4 * nq4) = v8;
}
}
fence_async_smem();
#if PROD
if (w < NWC) named_sync(3, NWC * 32);
#elif HLP
if (w >= 4) named_sync(4, 128);
#else
__syncthreads();
#endif
STAMP(3, qf[0]);
#if IEXP && L == 8
static_assert((OFF_CS & 1023) == 0 && L * 32 * 8 >= 2048, "IEXP ones tiles need a 1024-aligned 2 KB RoPE table");
#endif
#if IEXP && L == 8 && !HLP
#if TSPL
if (w < NWC && (tid & 127) < 64) *(uint4*)(smem + OFF_CS + 1024 * (w >> 2) + 16 * (tid & 127)) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
#else
if (tid < 64) *(uint4*)(smem + OFF_CS + 16 * tid) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
#endif
fence_async_smem();
#endif
#if SHQV_ON
mbar_wait_cl(smem_u32(smem + OFF_BAR) + 8, 0);
fence_async_smem();
#endif
#if !HLP
{
constexpr int TPR0 = NT / ROWS_OWN;
constexpr int TPRN = TPR0 >= 32 ? 32 : (TPR0 >= 16 ? 16 : (TPR0 >= 8 ? 8 : (TPR0 >= 4 ? 4 : 2)));
constexpr int DPT = 64 / TPRN;
#pragma unroll 1
for (int it0 = 0; it0 < ROWS_OWN * TPRN; it0 += NT) {
const int it = it0 + tid;
const bool act = it < ROWS_OWN * TPRN;
const int lr = act ? it / TPRN : 0, sub = it % TPRN, d0 = sub * DPT;
const int r = rank * ROWS_OWN + lr;
const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
const int kvh = hsel + hh;
const int qrow_s = (L == 1) ? gg : (VH ? 16 * ((r / 8) % LQ) + gg : j * 8 + gg);
const int qrb = (L == 1) ? 128 : RB;
float qv[DPT];
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2) {
const int d = d0 + c4;
const int ch = (L == 1 ? 4 * kvh : 4 * kvh * (HG == 2 ? 1 : 0)) + (d >> 4);
const uint32_t qw = *(const uint16_t*)(smem + OFF_Q + qrow_s * qrb + (((L == 1) ? (ch ^ (qrow_s & 7)) : swzc(ch, qrow_s)) << 4) + (d & 15));
float f4[4];
e4m3x4_to_f(qw, f4);
qv[c4] = f4[0]; qv[c4 + 1] = f4[1];
}
float sk[L];
#pragma unroll
for (int jn = 0; jn < L; jn++) {
float acc = 0.f;
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2) {
float kf[4];
e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + jn * 128 + kvh * 64 + d0 + c4), kf);
acc += qv[c4] * kf[0] + qv[c4 + 1] * kf[1];
}
sk[jn] = acc;
}
#pragma unroll
for (int off = 1; off < TPRN; off <<= 1)
#pragma unroll
for (int jn = 0; jn < L; jn++) sk[jn] += __shfl_xor_sync(FULL, sk[jn], off);
float mx = -INFINITY;
#pragma unroll
for (int jn = 0; jn < L; jn++) { sk[jn] = (jn <= j) ? sk[jn] * cs : -INFINITY; mx = fmaxf(mx, sk[jn]); }
float lsum = 0.f, o[DPT];
#pragma unroll
for (int e = 0; e < DPT; e++) o[e] = 0.f;
#pragma unroll
for (int jn = 0; jn < L; jn++) {
const float pp = ex2(sk[jn] - mx);
lsum += pp;
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2) {
float vf[4];
e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + L * 128 + jn * 128 + kvh * 64 + d0 + c4), vf);
o[c4] = fmaf(pp, vf[0], o[c4]); o[c4 + 1] = fmaf(pp, vf[1], o[c4 + 1]);
}
}
if (act) {
const float il = 1.f / lsum;
uint8_t* rec = smem + OFF_RECV + (CL * ROWS_OWN + lr) * REC;
#if GCOMB == 2
uint8_t* grec = a.ws + (((size_t)clid * CL + rank) * (R + ROWS_OWN) + R + lr) * REC;
#endif
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2) {
const uint32_t hv = h2u(o[c4] * il, o[c4 + 1] * il);
*(uint32_t*)(rec + 2 * (d0 + c4)) = hv;
#if GCOMB == 2
*(uint32_t*)(grec + 2 * (d0 + c4)) = hv;
#endif
}
if (sub == 0) {
*(float4*)(rec + 128) = make_float4(mx, lsum, 0.f, 0.f);
#if GCOMB == 2
*(float4*)(grec + 128) = make_float4(mx, lsum, 0.f, 0.f);
#endif
}
}
}
}
#endif
#if L == 1
asm volatile("cp.async.wait_all;\n" ::: "memory");
fence_async_smem();
__syncthreads();
#endif
STAMP(4, 0.f);
#if L == 1
{
const int h = w >> 2, wi = w & 3;
float st[NH64][4];
wg_fence();
#pragma unroll
for (int th = 0; th < NH64; th++) {
const uint32_t ka = smem_u32(smem + OFF_K) + th * 8192 + 64 * h;
const uint32_t qa = smem_u32(smem + OFF_Q) + 64 * h;
wgmma_m64n8k32_ss(st[th], desc_sw128(ka), desc_sw128(qa), 0);
wgmma_m64n8k32_ss(st[th], desc_sw128(ka + 32), desc_sw128(qa + 32), 1);
}
wg_commit();
uint32_t va[SPAN / 32][4];
#pragma unroll
for (int kb = 0; kb < SPAN / 32; kb++) {
const int tok = 32 * kb + 8 * (lane >> 3) + (lane & 7);
const int ci = 4 * h + wi;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(smem_u32(smem + OFF_V) + tok * 128 + ((ci ^ (tok & 7)) << 4), r0, r1, r2, r3);
va[kb][0] = prmt(r0, r1, 0x6420); va[kb][1] = prmt(r0, r1, 0x7531);
va[kb][2] = prmt(r2, r3, 0x6420); va[kb][3] = prmt(r2, r3, 0x7531);
}
wg_wait<0>();
#pragma unroll
for (int th = 0; th < NH64; th++) fence_regs4(st[th]);
STAMP(8, st[0][0] + st[NH64 - 1][3]);
if (t0 + SPAN > seq) {
#pragma unroll
for (int th = 0; th < NH64; th++) {
const int p = t0 + 64 * th + 16 * wi + g;
if (p >= seq) { st[th][0] = -INFINITY; st[th][1] = -INFINITY; }
if (p + 8 >= seq) { st[th][2] = -INFINITY; st[th][3] = -INFINITY; }
}
}
float* rmax = (float*)(smem + OFF_RED);
float* rsum = rmax + NW * 8;
float mh[2];
#pragma unroll
for (int e = 0; e < 2; e++) {
float x = -INFINITY;
#pragma unroll
for (int th = 0; th < NH64; th++) x = fmaxf(x, fmaxf(st[th][e], st[th][2 + e]));
x = fmaxf(x, __shfl_xor_sync(FULL, x, 4)); x = fmaxf(x, __shfl_xor_sync(FULL, x, 8));
x = fmaxf(x, __shfl_xor_sync(FULL, x, 16));
mh[e] = x;
}
if (g == 0) { rmax[w * 8 + 2 * t] = mh[0]; rmax[w * 8 + 2 * t + 1] = mh[1]; }
named_sync(1 + h, 128);
#pragma unroll
for (int e = 0; e < 2; e++) {
float x = rmax[(4 * h) * 8 + 2 * t + e];
#pragma unroll
for (int ww = 1; ww < 4; ww++) x = fmaxf(x, rmax[(4 * h + ww) * 8 + 2 * t + e]);
mh[e] = x * cs;
}
STAMP(9, mh[0] + mh[1]);
float lh[2] = {0.f, 0.f};
#pragma unroll
for (int th = 0; th < NH64; th++)
#pragma unroll
for (int e = 0; e < 4; e++) {
const int j = 2 * t + (e & 1);
const float mu = mh[e & 1] == -INFINITY ? 0.f : mh[e & 1];
const float p = ex2(fmaf(st[th][e], cs, 8.f - mu));
lh[e & 1] += p;
const int tok = 64 * th + 16 * wi + g + 8 * (e >> 1);
const int kt = tok >> 7, tl = tok & 127;
const int slot = (tl & ~31) | slot_of(tl & 31);
const uint32_t pb = smem_u32(smem + OFF_P) + (h * NTILE + kt) * 1024;
sts8(pb + j * 128 + ((((slot >> 4) ^ (j & 7)) << 4) | (slot & 15)), pack_e4m3x2(p, 0.f) & 0xffu);
}
#pragma unroll
for (int e = 0; e < 2; e++) {
float x = lh[e];
x += __shfl_xor_sync(FULL, x, 4); x += __shfl_xor_sync(FULL, x, 8); x += __shfl_xor_sync(FULL, x, 16);
if (g == 0) rsum[w * 8 + 2 * t + e] = x;
}
fence_async_smem();
named_sync(1 + h, 128);
float lsum[2];
#pragma unroll
for (int e = 0; e < 2; e++) {
float x = 0.f;
#pragma unroll
for (int ww = 0; ww < 4; ww++) x += rsum[(4 * h + ww) * 8 + 2 * t + e];
lsum[e] = x;
}
STAMP(10, lsum[0] + lsum[1]);
float o[4] = {0.f, 0.f, 0.f, 0.f};
wg_fence();
#pragma unroll
for (int kb = 0; kb < SPAN / 32; kb++) {
const uint32_t pb = smem_u32(smem + OFF_P) + (h * NTILE + (kb >> 2)) * 1024 + 32 * (kb & 3);
wgmma_m64n8k32_rs(o, va[kb], desc_sw128(pb), kb > 0);
}
wg_commit();
wg_wait<0>();
fence_regs4(o);
STAMP(5, o[0]);
#pragma unroll
for (int e = 0; e < 2; e++) {
const int j = 2 * t + e;
const float il = lsum[e] > 0.f ? 1.f / lsum[e] : 0.f;
uint8_t* rec = smem + OFF_STG + (8 * h + j) * REC;
*(uint32_t*)(rec + 2 * (16 * wi + 2 * g)) = h2u(o[e] * il, o[2 + e] * il);
if (wi == 0 && g == 0) *(float4*)(rec + 128) = make_float4(mh[e], lsum[e] * (1.f / 256.f), 0.f, 0.f);
}
}
#else
#if TSPL
{
const int wg = w >> 2, wi = w & 3;
const uint32_t qa = smem_u32(smem + OFF_Q);
const int j0 = 2 * wi, j1 = 2 * wi + 1;
const int lim0 = seq + j0 - (WIN - 1), lim1 = seq + j1 - (WIN - 1);
Tr tr;
tr.init64(lane);
float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
float o[32];
#pragma unroll
for (int e = 0; e < 32; e++) o[e] = 0.f;
constexpr int NK = NTILE / 2;
#pragma unroll 1
for (int k = 0; k < ((PROD && w >= NWC) ? 0 : NK); k++) {
const int tile = 2 * k + wg;
#if PROD
mbar_wait(smem_u32(smem + OFF_FULL) + 8 * tile, 0);
#else
if (k + PD < NK) {
int rq = rv[0];
#pragma unroll
for (int i = 1; i < RPL; i++) if (i == k + PD) rq = rv[i];
issue_q(k + PD, rq);
}
switch (min(NK - 1 - k, PD)) {
case 0: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
case 1: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
case 2: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
default: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
}
#endif
fence_async_smem();
named_sync(1 + wg, 128);
float s[64];
const uint32_t ka = smem_u32(smem + OFF_K) + tile * TILEB;
wg_fence();
wgmma_m64n128k32_ss(s, desc_kv(qa), desc_kv(ka), 0);
wgmma_m64n128k32_ss(s, desc_kv(qa + 32), desc_kv(ka + 32), 1);
wg_commit();
const uint32_t vtb = smem_u32(smem + OFF_VT) + (wg * 2 + (k & 1)) * VT_HEAD;
tr.run_head(smem_u32(smem + OFF_V) + tile * TILEB, vtb, wi);
fence_async_smem();
named_sync(1 + wg, 128);
wg_wait<0>();
fence_regs64(s);
const int pos0 = t0 + 128 * tile;
if (pos0 + 128 > seq || pos0 < seq + (L - 1) - (WIN - 1)) {
#pragma unroll
for (int jb = 0; jb < 16; jb++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int p = pos0 + 8 * jb + 2 * t + e;
if (p >= seq || p < lim0) s[4 * jb + e] = -INFINITY;
if (p >= seq || p < lim1) s[4 * jb + 2 + e] = -INFINITY;
}
}
float xa[4], xb[4];
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
for (int jb = 1; jb < 4; jb++)
#pragma unroll
for (int q = 0; q < 4; q++) {
xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
}
const float x0 = quad_max(fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]))) * cs;
const float x1 = quad_max(fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]))) * cs;
const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
const float al0 = ex2(m0 - u0), al1 = ex2(m1 - u1);
m0 = n0; m1 = n1;
const float b0 = 8.f - u0, b1 = 8.f - u1;
uint32_t pa[16];
#if IEXP
{
const uint32_t c8 = ie_f2h2(8.f * cs);
const uint32_t bh0 = ie_f2h2(8.f * b0 + 56.f + 1536.f - 0.5f), bh1 = ie_f2h2(8.f * b1 + 56.f + 1536.f - 0.5f);
uint32_t hs[32];
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
hs[2 * jb] = ie_code(ie_f2h2p(s[4 * jb], s[4 * jb + 1]), c8, bh0);
hs[2 * jb + 1] = ie_code(ie_f2h2p(s[4 * jb + 2], s[4 * jb + 3]), c8, bh1);
}
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const uint32_t* x = hs + 8 * kb;
pa[4 * kb + 0] = prmt(x[0], x[2], 0x6420u); pa[4 * kb + 1] = prmt(x[1], x[3], 0x6420u);
pa[4 * kb + 2] = prmt(x[4], x[6], 0x6420u); pa[4 * kb + 3] = prmt(x[5], x[7], 0x6420u);
}
}
#else
float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], cs, b1));
s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], cs, b1));
ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
}
l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
pack_p(s, pa);
#endif
float ot[32];
wg_fence();
#pragma unroll
for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(vtb + 32 * kb), kb > 0);
#if IEXP
float lt[4];
#pragma unroll
for (int kb = 0; kb < 4; kb++) wgmma_m64n8k32_rs(lt, pa + 4 * kb, desc_sw128(smem_u32(smem + OFF_CS) + 1024 * wg), kb > 0);
#endif
wg_commit();
wg_wait<0>();
fence_regs32(ot);
fence_uregs16(pa);
#if IEXP
fence_regs4(lt);
l0 = fmaf(l0, al0, lt[0]); l1 = fmaf(l1, al1, lt[2]);
#endif
#pragma unroll
for (int e = 0; e < 32; e += 4) {
o[e] = fmaf(o[e], al0, ot[e]); o[e + 1] = fmaf(o[e + 1], al0, ot[e + 1]);
o[e + 2] = fmaf(o[e + 2], al1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], al1, ot[e + 3]);
}
}
#if !IEXP
l0 = quad_sum(l0); l1 = quad_sum(l1);
#endif
STAMP(5, o[0]);
__syncthreads();
float* xp = (float*)(smem + OFF_X) + (tid & 127) * 36;
if (wg == 1) {
#pragma unroll
for (int e = 0; e < 32; e += 4) *(float4*)(xp + e) = make_float4(o[e], o[e + 1], o[e + 2], o[e + 3]);
*(float4*)(xp + 32) = make_float4(m0, m1, l0, l1);
}
__syncthreads();
if (wg == 0) {
const float4 ml = *(const float4*)(xp + 32);
const float M0 = fmaxf(m0, ml.x), M1 = fmaxf(m1, ml.y);
const float V0 = M0 == -INFINITY ? 0.f : M0, V1 = M1 == -INFINITY ? 0.f : M1;
const float a0 = ex2(m0 - V0), c0 = ex2(ml.x - V0), a1 = ex2(m1 - V1), c1 = ex2(ml.y - V1);
#pragma unroll
for (int e = 0; e < 32; e += 4) {
const float4 x = *(const float4*)(xp + e);
o[e] = o[e] * a0 + x.x * c0; o[e + 1] = o[e + 1] * a0 + x.y * c0;
o[e + 2] = o[e + 2] * a1 + x.z * c1; o[e + 3] = o[e + 3] * a1 + x.w * c1;
}
const float L0 = l0 * a0 + ml.z * c0, L1 = l1 * a1 + ml.w * c1;
const float i0 = L0 > 0.f ? 1.f / L0 : 0.f, i1 = L1 > 0.f ? 1.f / L1 : 0.f;
uint8_t* recA = smem + OFF_STG + (j0 * 8 + g) * REC;
uint8_t* recB = smem + OFF_STG + (j1 * 8 + g) * REC;
#pragma unroll
for (int nb = 0; nb < 8; nb++) {
*(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
*(uint32_t*)(recB + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb + 2] * i1, o[4 * nb + 3] * i1);
}
if (t == 0) {
*(float4*)(recA + 128) = make_float4(M0, L0 * (1.f / 256.f), 0.f, 0.f);
*(float4*)(recB + 128) = make_float4(M1, L1 * (1.f / 256.f), 0.f, 0.f);
}
}
}
#elif HLP
{
const int wi = w & 3;
const uint32_t vtb = smem_u32(smem + OFF_VT);
float o[32], m0 = -INFINITY, l0 = 0.f;
if (w < 4) {
const uint32_t qa = smem_u32(smem + OFF_Q);
const int j0 = jh * LQ + wi;
const int lim0 = seq + j0 - (WIN - 1);
asm volatile("cp.async.wait_group 0;\n" ::: "memory");
fence_async_smem();
VSYNC(0);
asm volatile("bar.arrive 5, 256;" ::: "memory");
float s[64];
const uint32_t ka = smem_u32(smem + OFF_K);
wg_fence();
wgmma_m64n128k32_ss(s, desc_kv(qa), desc_kv(ka), 0);
wgmma_m64n128k32_ss(s, desc_kv(qa + 32), desc_kv(ka + 32), 1);
wg_commit();
#if IEXP && HTR_DEF
{
Tr tr0;
tr0.init64(lane);
tr0.run_half(smem_u32(smem + OFF_V), vtb, wi, 0);
fence_async_smem();
}
#endif
wg_wait<0>();
fence_regs64(s);
const int pos0 = t0;
if (pos0 + 128 > seq || pos0 < seq + (L - 1) - (WIN - 1)) {
#pragma unroll
for (int jb = 0; jb < 16; jb++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int p = pos0 + 8 * jb + 2 * t + e;
if (p >= seq || p < lim0) s[4 * jb + e] = -INFINITY;
}
}
float xa[4];
#pragma unroll
for (int q = 0; q < 4; q++) xa[q] = fmaxf(s[16 * q], s[16 * q + 1]);
#pragma unroll
for (int jb = 1; jb < 4; jb++)
#pragma unroll
for (int q = 0; q < 4; q++) xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
m0 = quad_max(fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]))) * cs;
const float u0 = m0 == -INFINITY ? 0.f : m0;
const float b0 = 8.f - u0;
uint32_t pa[16];
#if IEXP
{
const uint32_t c8 = ie_f2h2(8.f * cs), bh0 = ie_f2h2(8.f * b0 + 56.f + 1536.f - 0.5f);
uint32_t hs[16];
#pragma unroll
for (int jb = 0; jb < 16; jb++) hs[jb] = ie_code(ie_f2h2p(s[4 * jb], s[4 * jb + 1]), c8, bh0);
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
pa[4 * kb + 0] = prmt(hs[4 * kb], hs[4 * kb + 1], 0x6420u); pa[4 * kb + 1] = 0u;
pa[4 * kb + 2] = prmt(hs[4 * kb + 2], hs[4 * kb + 3], 0x6420u); pa[4 * kb + 3] = 0u;
}
}
#else
float ra[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
}
l0 = (ra[0] + ra[1]) + (ra[2] + ra[3]);
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const float* x = s + 16 * kb;
pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
pa[4 * kb + 1] = 0u;
pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
pa[4 * kb + 3] = 0u;
}
#endif
asm volatile("bar.sync 6, 256;" ::: "memory");
wg_fence();
#pragma unroll
for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(o, pa + 4 * kb, desc_sw128(vtb + 32 * kb), kb > 0);
#if IEXP
float lt[4];
#pragma unroll
for (int kb = 0; kb < 4; kb++) wgmma_m64n8k32_rs(lt, pa + 4 * kb, desc_sw128(smem_u32(smem + OFF_CS)), kb > 0);
#endif
wg_commit();
wg_wait<0>();
fence_regs32(o);
fence_uregs16(pa);
#if IEXP
fence_regs4(lt);
l0 = lt[0];
#endif
} else {
Tr tr;
tr.init64(lane);
asm volatile("bar.sync 5, 256;" ::: "memory");
#if IEXP
*(uint2*)(smem + OFF_CS + 8 * (tid - 128)) = make_uint2(0x38383838u, 0x38383838u);
#endif
#if IEXP && HTR_DEF
tr.run_half(smem_u32(smem + OFF_V), vtb, wi, 1);
#else
tr.run_head(smem_u32(smem + OFF_V), vtb, wi);
#endif
fence_async_smem();
asm volatile("bar.arrive 6, 256;" ::: "memory");
{
constexpr int TPR0 = 128 / ROWS_OWN;
constexpr int TPRN = TPR0 >= 32 ? 32 : (TPR0 >= 16 ? 16 : (TPR0 >= 8 ? 8 : (TPR0 >= 4 ? 4 : 2)));
constexpr int DPT = 64 / TPRN;
#pragma unroll 1
for (int it0 = 0; it0 < ROWS_OWN * TPRN; it0 += 128) {
const int it = it0 + (tid - 128);
const bool act = it < ROWS_OWN * TPRN;
const int lr = act ? it / TPRN : 0, sub = it % TPRN, d0 = sub * DPT;
const int r = rank * ROWS_OWN + lr;
const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
const int kvh = hsel + hh;
const int qrow_s = (L == 1) ? gg : (VH ? 16 * ((r / 8) % LQ) + gg : j * 8 + gg);
const int qrb = (L == 1) ? 128 : RB;
float qv[DPT];
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2) {
const int d = d0 + c4;
const int ch = (L == 1 ? 4 * kvh : 4 * kvh * (HG == 2 ? 1 : 0)) + (d >> 4);
const uint32_t qw = *(const uint16_t*)(smem + OFF_Q + qrow_s * qrb + (((L == 1) ? (ch ^ (qrow_s & 7)) : swzc(ch, qrow_s)) << 4) + (d & 15));
float f4[4];
e4m3x4_to_f(qw, f4);
qv[c4] = f4[0]; qv[c4 + 1] = f4[1];
}
float sk[L];
#pragma unroll
for (int jn = 0; jn < L; jn++) {
float acc = 0.f;
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2) {
float kf[4];
e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + jn * 128 + kvh * 64 + d0 + c4), kf);
acc += qv[c4] * kf[0] + qv[c4 + 1] * kf[1];
}
sk[jn] = acc;
}
#pragma unroll
for (int off = 1; off < TPRN; off <<= 1)
#pragma unroll
for (int jn = 0; jn < L; jn++) sk[jn] += __shfl_xor_sync(FULL, sk[jn], off);
float mx = -INFINITY;
#pragma unroll
for (int jn = 0; jn < L; jn++) { sk[jn] = (jn <= j) ? sk[jn] * cs : -INFINITY; mx = fmaxf(mx, sk[jn]); }
float lsum = 0.f, o[DPT];
#pragma unroll
for (int e = 0; e < DPT; e++) o[e] = 0.f;
#pragma unroll
for (int jn = 0; jn < L; jn++) {
const float pp = ex2(sk[jn] - mx);
lsum += pp;
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2) {
float vf[4];
e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + L * 128 + jn * 128 + kvh * 64 + d0 + c4), vf);
o[c4] = fmaf(pp, vf[0], o[c4]); o[c4 + 1] = fmaf(pp, vf[1], o[c4 + 1]);
}
}
if (act) {
const float il = 1.f / lsum;
uint8_t* rec = smem + OFF_RECV + (CL * ROWS_OWN + lr) * REC;
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2) *(uint32_t*)(rec + 2 * (d0 + c4)) = h2u(o[c4] * il, o[c4 + 1] * il);
if (sub == 0) *(float4*)(rec + 128) = make_float4(mx, lsum, 0.f, 0.f);
}
}
}
}
STAMP(5, o[0]);
__syncthreads();
if (w < 4) {
#if !IEXP
l0 = quad_sum(l0);
#endif
const float i0 = l0 > 0.f ? 1.f / l0 : 0.f;
uint8_t* recA = smem + OFF_STG + (wi * 8 + g) * REC;
#pragma unroll
for (int nb = 0; nb < 8; nb++) *(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
if (t == 0) *(float4*)(recA + 128) = make_float4(m0, l0 * (1.f / 256.f), 0.f, 0.f);
}
}
#else
{
const int hl = w >> 2, wi = w & 3;
const int kvh = hsel + hl;
const uint32_t qa = smem_u32(smem + OFF_Q) + 64 * kvh * (HG == 2 ? 1 : 0);
const int j0 = VH ? jh * LQ + wi : 2 * wi, j1 = VH ? j0 : 2 * wi + 1;
const int lim0 = seq + j0 - (WIN - 1), lim1 = seq + j1 - (WIN - 1);
Tr tr;
if (HG == 2) tr.init(kvh, lane); else tr.init64(lane);
float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
float o[32];
#pragma unroll
for (int k = 0; k < 32; k++) o[k] = 0.f;
#pragma unroll 1
for (int tile = 0; tile < NTILE; tile++) {
switch (NTILE - 1 - tile) {
case 0: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
case 1: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
case 2: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
default: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
}
fence_async_smem();
__syncthreads();
float s[64];
const uint32_t ka = smem_u32(smem + OFF_K) + tile * TILEB + 64 * kvh * (HG == 2 ? 1 : 0);
wg_fence();
wgmma_m64n128k32_ss(s, desc_kv(qa), desc_kv(ka), 0);
wgmma_m64n128k32_ss(s, desc_kv(qa + 32), desc_kv(ka + 32), 1);
wg_commit();
const uint32_t vtb = smem_u32(smem + OFF_VT) + (tile & 1) * HG * VT_HEAD;
tr.run_head(smem_u32(smem + OFF_V) + tile * TILEB, vtb, wi);
fence_async_smem();
VSYNC(hl);
wg_wait<0>();
fence_regs64(s);
const int pos0 = t0 + 128 * tile;
if (pos0 + 128 > seq || pos0 < seq + (L - 1) - (WIN - 1)) {
#pragma unroll
for (int jb = 0; jb < 16; jb++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int p = pos0 + 8 * jb + 2 * t + e;
if (p >= seq || p < lim0) s[4 * jb + e] = -INFINITY;
if (p >= seq || p < lim1) s[4 * jb + 2 + e] = -INFINITY;
}
}
float xa[4], xb[4];
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
for (int jb = 1; jb < 4; jb++)
#pragma unroll
for (int q = 0; q < 4; q++) {
xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
}
const float x0 = quad_max(fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]))) * cs;
const float x1 = quad_max(fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]))) * cs;
const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
const float al0 = ex2(m0 - u0), al1 = ex2(m1 - u1);
m0 = n0; m1 = n1;
const float b0 = 8.f - u0, b1 = 8.f - u1;
float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
uint32_t pa[16];
#if IEXP
{
const uint32_t c8 = ie_f2h2(8.f * cs);
const uint32_t bh0 = ie_f2h2(8.f * b0 + 56.f + 1536.f - 0.5f), bh1 = ie_f2h2(8.f * b1 + 56.f + 1536.f - 0.5f);
uint32_t hs[32];
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
hs[2 * jb] = ie_code(ie_f2h2p(s[4 * jb], s[4 * jb + 1]), c8, bh0);
hs[2 * jb + 1] = VH ? 0u : ie_code(ie_f2h2p(s[4 * jb + 2], s[4 * jb + 3]), c8, bh1);
}
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const uint32_t* x = hs + 8 * kb;
pa[4 * kb + 0] = prmt(x[0], x[2], 0x6420u); pa[4 * kb + 1] = VH ? 0u : prmt(x[1], x[3], 0x6420u);
pa[4 * kb + 2] = prmt(x[4], x[6], 0x6420u); pa[4 * kb + 3] = VH ? 0u : prmt(x[5], x[7], 0x6420u);
}
}
#elif VH
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
}
l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const float* x = s + 16 * kb;
pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
pa[4 * kb + 1] = 0u;
pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
pa[4 * kb + 3] = 0u;
}
#else
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], cs, b1));
s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], cs, b1));
ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
}
l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
pack_p(s, pa);
#endif
float ot[32];
wg_fence();
#pragma unroll
for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(vtb + VT_HEAD * kvh * (HG == 2 ? 1 : 0) + 32 * kb), kb > 0);
#if IEXP
float lt[4];
#pragma unroll
for (int kb = 0; kb < 4; kb++) wgmma_m64n8k32_rs(lt, pa + 4 * kb, desc_sw128(smem_u32(smem + OFF_CS)), kb > 0);
#endif
wg_commit();
wg_wait<0>();
fence_regs32(ot);
fence_uregs16(pa);
#if IEXP
fence_regs4(lt);
l0 = fmaf(l0, al0, lt[0]); l1 = fmaf(l1, al1, lt[2]);
#endif
#pragma unroll
for (int e = 0; e < 32; e += 4) {
o[e] = fmaf(o[e], al0, ot[e]); o[e + 1] = fmaf(o[e + 1], al0, ot[e + 1]);
o[e + 2] = fmaf(o[e + 2], al1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], al1, ot[e + 3]);
}
}
STAMP(5, o[0]);
__syncthreads();
#if !IEXP
l0 = quad_sum(l0); l1 = quad_sum(l1);
#endif
const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
#if VH
uint8_t* recA = smem + OFF_STG + (wi * 8 + g) * REC;
#pragma unroll
for (int nb = 0; nb < 8; nb++) *(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
if (t == 0) *(float4*)(recA + 128) = make_float4(m0, l0 * (1.f / 256.f), 0.f, 0.f);
#else
uint8_t* recA = smem + OFF_STG + (hl * 64 + j0 * 8 + g) * REC;
uint8_t* recB = smem + OFF_STG + (hl * 64 + j1 * 8 + g) * REC;
#pragma unroll
for (int nb = 0; nb < 8; nb++) {
*(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
*(uint32_t*)(recB + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb + 2] * i1, o[4 * nb + 3] * i1);
}
if (t == 0) { *(float4*)(recA + 128) = make_float4(m0, l0 * (1.f / 256.f), 0.f, 0.f); *(float4*)(recB + 128) = make_float4(m1, l1 * (1.f / 256.f), 0.f, 0.f); }
#endif
}
#endif
#endif
fence_async_smem();
__syncthreads();
#if ABL == 1
if (tid < 32) a.out[(size_t)b * L * HQ * 64 + rank * 32 + tid] = __float2bfloat16(*(const float*)(smem + OFF_STG + 4 * tid));
return;
#endif
#if GCOMB == 2
{
uint8_t* gw = a.ws + ((size_t)clid * CL + rank) * (R + ROWS_OWN) * REC;
for (int i = tid; i < R * 8; i += NT) {
const int r = i >> 3, c = i & 7;
const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
cp_async16(smem_u32(smem + GGATE_OFF) + 16 * i,
a.qkv + ((size_t)b * L + j) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + ((hsel + hh) * 8 + gg) * 64 + 8 * c, 16);
}
asm volatile("cp.async.commit_group;\n" ::: "memory");
for (int i = tid; i < R * 9; i += NT) *(uint4*)(gw + 16 * i) = *(const uint4*)(smem + OFF_STG + 16 * i);
STAMP(13, 0.f);
__syncthreads();
STAMP(14, 0.f);
volatile int* sfin = (volatile int*)(smem + OFF_BAR);
if (tid == 0) {
int* cp = a.cnt + (31 - __clz(CL)) * 4096 + clid;
int old;
asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cp) : "memory");
*sfin = (old % CL) == CL - 1;
}
__syncthreads();
if (!*sfin) return;
const uint32_t gbar = smem_u32(smem + OFF_BAR) + 8;
if (tid == 0) {
mbar_init(gbar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("fence.proxy.async.global;" ::: "memory");
mbar_expect_tx(gbar, (CL - 1) * (R + ROWS_OWN) * REC);
const uint8_t* gb = a.ws + (size_t)clid * CL * (R + ROWS_OWN) * REC;
#pragma unroll 1
for (int k = 0; k < CL; k++) {
if (k == rank) continue;
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(smem_u32(smem + GSLOT_OFF + k * (R + ROWS_OWN) * REC)), "l"(gb + (size_t)k * (R + ROWS_OWN) * REC),
"r"((R + ROWS_OWN) * REC), "r"(gbar) : "memory");
}
}
__syncthreads();
asm volatile("cp.async.wait_group 0;\n" ::: "memory");
mbar_wait_cl(gbar, 0);
__syncthreads();
}
STAMP(6, 0.f);
#elif GCOMB
{
uint8_t* gw = a.ws + ((size_t)clid * CL + rank) * R * REC;
for (int i = tid; i < R * 9; i += NT) *(uint4*)(gw + 16 * i) = *(const uint4*)(smem + OFF_STG + 16 * i);
__syncthreads();
if (tid == 0) {
int* cp = a.cnt + (31 - __clz(CL)) * 4096 + clid;
__threadfence();
int old;
asm volatile("atom.add.release.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cp) : "memory");
const int target = (old / CL + 1) * CL;
int cur;
do { asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(cur) : "l"(cp) : "memory"); } while (cur - target < 0);
}
__syncthreads();
}
STAMP(6, 0.f);
#else
#if SHQV_ON
if (w != 0) cl_wait();
#else
cl_wait();
#endif
STAMP(6, 0.f);
#endif
#if GCOMB
#elif BULK
if (lane == 0) {
#pragma unroll 1
for (int o = w; o < CL; o += NW)
bulk_s2c(mapa(smem_u32(smem + OFF_RECV) + rank * ROWS_OWN * REC, o),
smem_u32(smem + OFF_STG) + o * ROWS_OWN * REC, ROWS_OWN * REC, mapa(bar, o));
}
#else
{
constexpr int NIT = R * 9;
const uint32_t stg = smem_u32(smem + OFF_STG), recv = smem_u32(smem + OFF_RECV);
for (int i = tid; i < NIT; i += NT) {
const int nw = 0, ii = i;
const int r = ii / 9, c = ii - 9 * (ii / 9);
const int owner = r / ROWS_OWN, lr = r - owner * ROWS_OWN;
const uint4 v = *(const uint4*)(smem + OFF_STG + (nw * R + r) * REC + 16 * c);
const uint32_t dst = mapa(recv + ((nw ? CL : rank) * ROWS_OWN + lr) * REC + 16 * c, owner);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];"
:: "r"(dst), "r"(mapa(bar, owner)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
}
#endif
#if SCB && !GCOMB
mbar_wait_cl(bar, 0);
cl_arrive();
#endif
#if GCOMB == 2
{
constexpr int NPI = (R + 4 * NW - 1) / (4 * NW);
const uint8_t* gbase = a.ws + (size_t)clid * CL * (R + ROWS_OWN) * REC;
const int c8 = lane & 7;
float mk[NPI][NREC], lk[NPI][NREC];
uint4 ov[NPI][NREC], gr[NPI];
#pragma unroll
for (int i = 0; i < NPI; i++) {
const int r0 = 4 * w + (lane >> 3) + 4 * NW * i;
const int r = r0 < R ? r0 : 0;
#pragma unroll
for (int k = 0; k < NREC; k++) {
const int src = k < CL ? k : r / ROWS_OWN;
const int slot = k < CL ? r : R + (r % ROWS_OWN);
const uint8_t* p;
if (src == rank) p = k < CL ? smem + OFF_STG + r * REC : smem + OFF_RECV + (CL * ROWS_OWN + (r % ROWS_OWN)) * REC;
else p = smem + GSLOT_OFF + ((size_t)src * (R + ROWS_OWN) + slot) * REC;
(void)gbase;
const float2 ml = *(const float2*)(p + 128);
const uint4 v = *(const uint4*)(p + 16 * c8);
mk[i][k] = ml.x; lk[i][k] = ml.y; ov[i][k] = v;
}
gr[i] = *(const uint4*)(smem + GGATE_OFF + r * 128 + 16 * c8);
}
STAMP(12, 0.f);
#pragma unroll
for (int i = 0; i < NPI; i++) {
const int r = 4 * w + (lane >> 3) + 4 * NW * i;
float M = mk[i][0];
#pragma unroll
for (int k = 1; k < NREC; k++) M = fmaxf(M, mk[i][k]);
const float Mu = M == -INFINITY ? 0.f : M;
float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, Ls = 0.f;
#pragma unroll
for (int k = 0; k < NREC; k++) {
const float wkk = lk[i][k] * ex2(mk[i][k] - Mu);
Ls += wkk;
const uint32_t hw[4] = {ov[i][k].x, ov[i][k].y, ov[i][k].z, ov[i][k].w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 f = __half22float2(*(const __half2*)&hw[e]);
o[2 * e] = fmaf(wkk, f.x, o[2 * e]); o[2 * e + 1] = fmaf(wkk, f.y, o[2 * e + 1]);
}
}
float S = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) S = fmaf(o[e], o[e], S);
S += __shfl_xor_sync(FULL, S, 1); S += __shfl_xor_sync(FULL, S, 2); S += __shfl_xor_sync(FULL, S, 4);
const float sc = vsc / Ls;
const float f = sc * rsqrtf(S * (sc * sc) * (1.f / 64.f) + a.eps);
if (i == 0) STAMP(15, f);
if (r < R) {
const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
const int head = (hsel + hh) * 8 + gg;
const uint32_t gw4[4] = {gr[i].x, gr[i].y, gr[i].z, gr[i].w};
uint32_t ob[4];
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 gf = __bfloat1622float2(*(const __nv_bfloat162*)&gw4[e]);
const float s0 = __fdividef(1.f, 1.f + ex2(-gf.x * 1.4426950408889634f));
const float s1 = __fdividef(1.f, 1.f + ex2(-gf.y * 1.4426950408889634f));
const __nv_bfloat162 v = __floats2bfloat162_rn(o[2 * e] * f * s0, o[2 * e + 1] * f * s1);
ob[e] = *(const uint32_t*)&v;
}
*(uint4*)(a.out + ((size_t)b * L + j) * (HQ * 64) + head * 64 + 8 * c8) = make_uint4(ob[0], ob[1], ob[2], ob[3]);
}
}
}
#elif FM8
{
const float g8 = 1.4426950408889634f;
float gt[NRI8][8];
#pragma unroll
for (int i = 0; i < NRI8; i++) {
const uint32_t gw[4] = {graw8[i].x, graw8[i].y, graw8[i].z, graw8[i].w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 gf = __bfloat1622float2(*(const __nv_bfloat162*)&gw[e]);
gt[i][2 * e] = __fdividef(1.f, 1.f + ex2(-gf.x * g8));
gt[i][2 * e + 1] = __fdividef(1.f, 1.f + ex2(-gf.y * g8));
}
}
if (4 * w < ROWS_OWN) mbar_wait_cl(bar, 0);
STAMP(12, 0.f);
#pragma unroll
for (int i = 0; i < NRI8; i++) {
const int lr = 4 * w + (lane >> 3) + 4 * NW * i;
const bool act = lr < ROWS_OWN;
const int lrc = act ? lr : 0;
const uint8_t* rb0 = smem + OFF_RECV + lrc * REC + 16 * (lane & 7);
float mk[NREC], lk[NREC];
uint4 ov[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) {
const float2 ml = *(const float2*)(smem + OFF_RECV + (k * ROWS_OWN + lrc) * REC + 128);
mk[k] = ml.x; lk[k] = ml.y;
ov[k] = *(const uint4*)(rb0 + k * ROWS_OWN * REC);
}
float M = mk[0];
#pragma unroll
for (int k = 1; k < NREC; k++) M = fmaxf(M, mk[k]);
const float Mu = M == -INFINITY ? 0.f : M;
float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, Ls = 0.f;
#pragma unroll
for (int k = 0; k < NREC; k++) {
const float wkk = lk[k] * ex2(mk[k] - Mu);
Ls += wkk;
const uint32_t hw[4] = {ov[k].x, ov[k].y, ov[k].z, ov[k].w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 f = __half22float2(*(const __half2*)&hw[e]);
o[2 * e] = fmaf(wkk, f.x, o[2 * e]); o[2 * e + 1] = fmaf(wkk, f.y, o[2 * e + 1]);
}
}
float S = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) S = fmaf(o[e], o[e], S);
S += __shfl_xor_sync(FULL, S, 1); S += __shfl_xor_sync(FULL, S, 2); S += __shfl_xor_sync(FULL, S, 4);
const float sc = vsc / Ls;
const float f = sc * rsqrtf(S * (sc * sc) * (1.f / 64.f) + a.eps);
if (act) {
const int r = rank * ROWS_OWN + lr;
const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
const int head = (hsel + hh) * 8 + gg;
uint32_t ob[4];
#pragma unroll
for (int e = 0; e < 4; e++) {
const __nv_bfloat162 v = __floats2bfloat162_rn(o[2 * e] * f * gt[i][2 * e], o[2 * e + 1] * f * gt[i][2 * e + 1]);
ob[e] = *(const uint32_t*)&v;
}
*(uint4*)(a.out + ((size_t)b * L + j) * (HQ * 64) + head * 64 + 8 * (lane & 7)) = make_uint4(ob[0], ob[1], ob[2], ob[3]);
}
}
}
#elif FMS
{
const int lr = w >> 2, q = w & 3;
const int r = rank * ROWS_OWN + lr;
const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
const int head = (hsel + hh) * 8 + gg;
float g0 = 0.f, g1 = 0.f;
if (q == 0) {
const float2 gfm = __bfloat1622float2(*(const __nv_bfloat162*)&graw[0]);
g0 = __fdividef(1.f, 1.f + ex2(-gfm.x * 1.4426950408889634f));
g1 = __fdividef(1.f, 1.f + ex2(-gfm.y * 1.4426950408889634f));
}
mbar_wait_cl(bar, 0);
STAMP(12, 0.f);
const uint8_t* recs = smem + OFF_RECV + lr * REC;
float mk[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) mk[k] = *(const float*)(recs + k * ROWS_OWN * REC + 128);
#pragma unroll
for (int st = 1; st < NREC; st <<= 1)
#pragma unroll
for (int k = 0; k + st < NREC; k += 2 * st) mk[k] = fmaxf(mk[k], mk[k + st]);
const float Mu = mk[0] == -INFINITY ? 0.f : mk[0];
float o0 = 0.f, o1 = 0.f, Ls = 0.f;
#pragma unroll
for (int kk = 0; kk < (NREC + 3) / 4; kk++) {
const int k = q + 4 * kk;
if (k < NREC) {
const float2 ml = *(const float2*)(recs + k * ROWS_OWN * REC + 128);
const uint32_t hv = *(const uint32_t*)(recs + k * ROWS_OWN * REC + 4 * lane);
const float wkk = ml.y * ex2(ml.x - Mu);
const float2 f = __half22float2(*(const __half2*)&hv);
o0 = fmaf(wkk, f.x, o0); o1 = fmaf(wkk, f.y, o1); Ls += wkk;
}
}
float* ms = (float*)(smem + OFF_MS) + w * 66;
if (q != 0) { *(float2*)(ms + 2 * lane) = make_float2(o0, o1); if (lane == 0) ms[64] = Ls; }
named_sync(7 + lr, 128);
if (q == 0) {
#pragma unroll
for (int qq = 1; qq < 4; qq++) {
const float* mq = (const float*)(smem + OFF_MS) + (w + qq) * 66;
const float2 v = *(const float2*)(mq + 2 * lane);
o0 += v.x; o1 += v.y; Ls += mq[64];
}
float S = o0 * o0 + o1 * o1;
#pragma unroll
for (int off = 16; off; off >>= 1) S += __shfl_xor_sync(FULL, S, off);
const float sc = vsc / Ls;
const float f = sc * rsqrtf(S * (sc * sc) * (1.f / 64.f) + a.eps);
*(__nv_bfloat162*)(a.out + ((size_t)b * L + j) * (HQ * 64) + head * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1);
}
}
#else
#pragma unroll
for (int i = 0; i < (ROWS_OWN + NW - 1) / NW; i++) {
const int lr = w + i * NW;
if (lr < ROWS_OWN) {
const int r = rank * ROWS_OWN + lr;
const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
const int head = (hsel + hh) * 8 + gg;
const size_t tokq = (size_t)b * L + j;
#if FM && !GCOMB
const float2 gfm = __bfloat1622float2(*(const __nv_bfloat162*)&graw[i]);
const float g0 = __fdividef(1.f, 1.f + ex2(-gfm.x * 1.4426950408889634f));
const float g1 = __fdividef(1.f, 1.f + ex2(-gfm.y * 1.4426950408889634f));
__nv_bfloat162* const optr = (__nv_bfloat162*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane);
#endif
#if !GCOMB
mbar_wait_cl(bar, 0);
#endif
if (i == 0) STAMP(12, 0.f);
const uint8_t* recs = smem + OFF_RECV + lr * REC;
#if ABL == 2
*(uint32_t*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane) = *(const uint32_t*)(recs + 4 * lane);
continue;
#endif
#if GCOMB
const uint8_t* grec = a.ws + ((size_t)clid * CL * R + r) * REC;
#define RECP(k) ((k) < CL ? grec + (size_t)(k) * R * REC : recs + (k) * ROWS_OWN * REC)
#define LD2(p, k) ((k) < CL ? __ldcg((const float2*)(p)) : *(const float2*)(p))
#define LDH(p, k) ((k) < CL ? __ldcg((const unsigned int*)(p)) : *(const unsigned int*)(p))
#else
#define RECP(k) (recs + (k) * ROWS_OWN * REC)
#define LD2(p, k) (*(const float2*)(p))
#define LDH(p, k) (*(const unsigned int*)(p))
#endif
#if FM && !GCOMB
{
float mk[NREC];
uint32_t hv[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) {
mk[k] = *(const float*)(recs + k * ROWS_OWN * REC + 128);
hv[k] = *(const uint32_t*)(recs + k * ROWS_OWN * REC + 4 * lane);
}
float2 mlo = make_float2(-INFINITY, 0.f);
if (lane < NREC) mlo = *(const float2*)(recs + lane * ROWS_OWN * REC + 128);
#pragma unroll
for (int st = 1; st < NREC; st <<= 1)
#pragma unroll
for (int k = 0; k + st < NREC; k += 2 * st) mk[k] = fmaxf(mk[k], mk[k + st]);
const float Mu = mk[0] == -INFINITY ? 0.f : mk[0];
float* wsc = (float*)(smem + OFF_WS) + w * 32;
wsc[lane] = lane < NREC ? mlo.y * ex2(mlo.x - Mu) : 0.f;
__syncwarp();
float wk[(NREC + 3) & ~3];
#pragma unroll
for (int q = 0; q < (NREC + 3) / 4; q++) {
const float4 v = *(const float4*)(wsc + 4 * q);
wk[4 * q] = v.x; wk[4 * q + 1] = v.y; wk[4 * q + 2] = v.z; wk[4 * q + 3] = v.w;
}
float oa[4] = {0.f, 0.f, 0.f, 0.f}, ob[4] = {0.f, 0.f, 0.f, 0.f}, la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int k = 0; k < NREC; k++) {
const float2 f = __half22float2(*(const __half2*)&hv[k]);
oa[k & 3] = fmaf(wk[k], f.x, oa[k & 3]);
ob[k & 3] = fmaf(wk[k], f.y, ob[k & 3]);
la[k & 3] += wk[k];
}
const float o0 = (oa[0] + oa[1]) + (oa[2] + oa[3]), o1 = (ob[0] + ob[1]) + (ob[2] + ob[3]);
const float Ls = (la[0] + la[1]) + (la[2] + la[3]);
float S = o0 * o0 + o1 * o1;
#pragma unroll
for (int off = 16; off; off >>= 1) S += __shfl_xor_sync(FULL, S, off);
const float sc = vsc / Ls;
const float f = sc * rsqrtf(S * (sc * sc) * (1.f / 64.f) + a.eps);
*optr = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1);
}
continue;
#endif
float mk[NREC], lk[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) { const float2 ml = LD2(RECP(k) + 128, k); mk[k] = ml.x; lk[k] = ml.y; }
float M = mk[0];
#pragma unroll
for (int k = 1; k < NREC; k++) M = fmaxf(M, mk[k]);
const float Mu = M == -INFINITY ? 0.f : M;
float Ls = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
for (int k = 0; k < NREC; k++) {
const float wkk = lk[k] * ex2(mk[k] - Mu);
Ls += wkk;
const unsigned int hv = LDH(RECP(k) + 4 * lane, k);
const float2 f = __half22float2(*(const __half2*)&hv);
o0 = fmaf(wkk, f.x, o0); o1 = fmaf(wkk, f.y, o1);
}
const float sc = vsc / Ls;
o0 *= sc; o1 *= sc;
float s2 = o0 * o0 + o1 * o1;
#pragma unroll
for (int off = 16; off; off >>= 1) s2 += __shfl_xor_sync(FULL, s2, off);
const float rs = rsqrtf(s2 * (1.f / 64.f) + a.eps);
const float2 gf = __bfloat1622float2(*(const __nv_bfloat162*)&graw[i]);
const float s0 = __fdividef(1.f, 1.f + ex2(-gf.x * 1.4426950408889634f));
const float s1 = __fdividef(1.f, 1.f + ex2(-gf.y * 1.4426950408889634f));
const __nv_bfloat162 ov = __floats2bfloat162_rn(o0 * rs * s0, o1 * rs * s1);
*(__nv_bfloat162*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane) = ov;
}
}
#endif
STAMP(7, 0.f);
#if SCB && !GCOMB
cl_wait();
#endif
#if PDL
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
"""
_A5_SRC = (_a4rt_HELPERS + _a4rt_wgmma_ss("wgmma_m64n8k32_ss", "m64n8k32", 4) + _a4rt_wgmma_rs("wgmma_m64n8k32_rs", "m64n8k32", 4)
     + _a4rt_fence_regs("fence_regs4", 4) + _A5_KERNEL)
_A5_ROUTES = {(1, '1'): (16, 2, 256), (1, '2'): (16, 2, 256), (1, '3'): (16, 2, 256), (1, '4'): (16, 2, 256), (1, '5'): (16, 2, 256), (1, '6'): (16, 2, 256), (1, '7'): (16, 2, 256), (1, '8'): (16, 2, 256), (1, '9'): (16, 2, 256), (1, '10'): (16, 2, 256), (1, '11'): (16, 2, 256), (1, '12'): (16, 2, 256), (1, '13'): (16, 2, 256), (1, '14'): (16, 2, 256), (1, '15'): (16, 2, 256), (1, '16'): (16, 2, 256), (1, '17'): (16, 2, 256), (1, '18'): (16, 2, 256), (1, '19'): (16, 2, 256), (1, '20'): (16, 2, 256), (1, '21'): (16, 2, 256), (1, '22'): (16, 2, 256), (1, '23'): (16, 2, 256), (1, '24'): (16, 2, 256), (1, '25'): (16, 2, 256), (1, '26'): (16, 2, 256), (1, '27'): (16, 2, 256), (1, '28'): (16, 2, 256), (1, '29'): (16, 2, 256), (1, '30'): (16, 2, 256), (1, '31'): (16, 2, 256), (1, '32'): (16, 2, 256), (8, '1'): (16, 1, 256, 1, 2, 1, 1), (8, '2'): (16, 1, 256, 1, 2, 1, 1), (8, '3'): (16, 1, 128, 0, 2, 1, 1), (8, '4'): (16, 1, 128, 0, 2, 1, 1), (8, '5'): (16, 1, 128, 0, 2, 1, 1), (8, '6'): (16, 1, 128, 1), (8, '7'): (16, 1, 128, 1), (8, '8'): (16, 1, 128, 1), (8, '9'): (16, 1, 128, 1), (8, '10'): (16, 1, 128, 1), (8, '11'): (16, 1, 128, 1), (8, '12'): (16, 1, 128, 1), (8, '13'): (16, 1, 128, 1), (8, '14'): (16, 1, 128, 1), (8, '15'): (4, 1, 256, 0, 2, 0, 0, 2), (8, '16'): (4, 1, 256, 0, 2, 0, 0, 2), (8, '17'): (8, 1, 128, 0), (8, '18'): (8, 1, 128, 0), (8, '19'): (8, 1, 128, 0), (8, '20'): (8, 1, 128, 0), (8, '21'): (8, 1, 128, 0), (8, '22'): (2, 1, 320, 0), (8, '23'): (2, 1, 320, 0), (8, '24'): (2, 1, 320, 0), (8, '25'): (2, 1, 320, 0), (8, '26'): (2, 1, 320, 0), (8, '27'): (2, 1, 320, 0), (8, '28'): (2, 1, 320, 0), (8, '29'): (2, 1, 320, 0), (8, '30'): (2, 1, 320, 0), (8, '31'): (2, 1, 320, 0), (8, '32'): (2, 1, 320, 0), (8, '33'): (2, 1, 320, 0), (8, '34'): (16, 1, 128, 1), (8, '35'): (16, 1, 128, 1), (8, '36'): (16, 1, 128, 1), (8, '37'): (16, 1, 128, 1), (8, '38'): (16, 1, 128, 1), (8, '39'): (16, 1, 128, 1), (8, '40'): (16, 1, 128, 1), (8, '41'): (2, 1, 320, 0), (8, '42'): (2, 1, 320, 0), (8, '43'): (2, 1, 320, 0), (8, '44'): (2, 1, 320, 0), (8, '45'): (2, 1, 320, 0), (8, '46'): (2, 1, 320, 0), (8, '47'): (2, 1, 320, 0), (8, '48'): (2, 1, 320, 0), (8, '49'): (2, 1, 320, 0), (8, '50'): (2, 1, 320, 0), (8, '51'): (2, 1, 320, 0), (8, '52'): (2, 1, 320, 0), (8, '53'): (2, 1, 320, 0), (8, '54'): (2, 1, 320, 0), (8, '55'): (2, 1, 320, 0), (8, '56'): (2, 1, 320, 0), (8, '57'): (2, 1, 320, 0), (8, '58'): (2, 1, 320, 0), (8, '59'): (2, 1, 320, 0), (8, '60'): (2, 1, 320, 0), (8, '61'): (2, 1, 320, 0), (8, '62'): (2, 1, 320, 0), (8, '63'): (2, 1, 320, 0), (8, '64'): (2, 1, 320, 0)}
_A5_SPEC = True
_A5_READY = {}
_A5_INVF = {}
_A5_NONPORT = set()
def _a5_smem_bytes(L, CL, HG, NT):
 span = 2048 // CL
 ntile = max(span // 128, 1)
 nw = NT // 32
 R = 8 * L * HG
 rb = 128 if HG == 2 else 64
 q = 1024 if L == 1 else 64 * rb
 p = 2 * ntile * 1024 if L == 1 else 0
 vt = (2 if ntile > 1 else 1) * HG * 8192 if L == 8 else 0
 red = nw * 2 * 8 * 4 if L == 1 else 0
 stg = R * 144 if L == 1 else 0
 tspl = L == 8 and HG == 1 and NT in (256, 288, 320, 384) and ntile >= 2
 prod = L == 8 and HG == 1 and NT in (288, 320, 384)
 if tspl:
  vt = 4 * 8192
 x = 128 * 36 * 4 if tspl else 0
 tot = 2 * span * rb + q + p + vt + red + x + L * 32 * 8 + 2 * L * 128 + stg + (CL + 1) * (R // CL) * 144 + 16 + (nw * 128 if L == 8 else 0)
 if prod:
  tot += span * 4 + ntile * 8
 return tot + 1024 + (8 * 66 * 4 if (L == 8 and NT == 256) else 0)
_A5_SRC_ATW = _A5_SRC.replace('a5_slide(Args a) {\nextern __shared__ __align__(1024) uint8_t smem_raw[];\n#if defined(D1PDL) && D1PDL\nasm volatile("griddepcontrol.wait;" ::: "memory");\nasm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#endif\n', 'a5_slide(Args a) {\nextern __shared__ __align__(1024) uint8_t smem_raw[];\n#if defined(D1PDL) && (D1PDL == 1 || D1PDL == 4)\nasm volatile("griddepcontrol.wait;" ::: "memory");\n#if D1PDL == 1\nasm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#endif\n#endif\n').replace('#if PDL\nasm volatile("griddepcontrol.wait;" ::: "memory");\nif (qthr) load_q();\n', '#if PDL\nasm volatile("griddepcontrol.wait;" ::: "memory");\n#if D1PDL == 3\nasm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // AT2 A5W: trigger right after the wait, as D1PDL=1\n#endif\nif (qthr) load_q();\n')
def _a5_get_kernel(L, CL, HG, NT, PAGE, pdl, spec, bulk=0, pd=2, vh=0, wsp=0, gcomb=0):
 d = dict(L=L, CL=CL, HG=HG, NT=NT, PAGE=PAGE, PDL=0, D1PDL=int(bool(pdl)), SPEC=int(bool(spec)), BULK=int(bulk), PD=int(pd))
 if vh:
  d["VH"] = 1
 if wsp:
  d["WSP"] = 1
 if gcomb:
  d["GCOMB"] = int(gcomb)
 if pdl and _AT_SMALL & 288 and L == 8 and vh and wsp:
  return _a4rt_build(_A5_SRC_ATW, "a5_slide", dict(d, PDL=1, D1PDL=5 if _AT_SMALL & 256 else 3) if _AT_SMALL & 32 else dict(d, D1PDL=4))
 return _a4rt_build(_A5_SRC, "a5_slide", d)
def _a5_invf(theta, dev):
 key = (theta, str(dev))
 if key not in _A5_INVF:
  _A5_INVF[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
 return _A5_INVF[key]
def _a5_conf(cfg):
 if not (_A4_IMPORT_OK and cfg["window"] == 2048 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16
   and cfg["num_kv_heads"] == 2 and cfg["q_len"] in (1, 8)):
  return None
 L, B = cfg["q_len"], cfg["batch"]
 conf = _A5_ROUTES.get((L, str(B)), _A5_ROUTES.get((L, "*")))
 if conf is None:
  return None
 key = (conf, L, cfg["page_size"])
 if key not in _A5_READY:
  ok = True
  try:
   for pdl in (_ATTN_PDL,):
    for spec in (False, True):
     _a5_get_kernel(L, *conf[:3], cfg["page_size"], pdl, spec, *conf[3:])
  except Exception as e:
   print(f"[a5] NVRTC build/load failed ({str(e).splitlines()[0][:160]!r}); sliding layers use the base path")
   ok = False
  _A5_READY[key] = ok
 return conf if _A5_READY[key] else None
class _a5_Args(ctypes.Structure):
    _fields_ = [("qkv", ctypes.c_uint64), ("seq", ctypes.c_uint64), ("pt", ctypes.c_uint64), ("loc", ctypes.c_uint64),
                ("kc", ctypes.c_uint64), ("vc", ctypes.c_uint64), ("ksc", ctypes.c_uint64), ("vsc", ctypes.c_uint64),
                ("invf", ctypes.c_uint64), ("out", ctypes.c_uint64), ("pt_stride", ctypes.c_int32),
                ("qk_scale", ctypes.c_float), ("eps", ctypes.c_float), ("ts", ctypes.c_uint64), ("seq_guess", ctypes.c_int32),
                ("ws", ctypes.c_uint64), ("cnt", ctypes.c_uint64)]
def _a5_launch(k, grid, block, smem, args, cluster, pdl):
 k.set_smem(smem)
 if cluster > 8 and id(k) not in _A5_NONPORT:
  _a4rt_check(cu.cuFuncSetAttribute(k.fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
     "non-portable cluster")
  _A5_NONPORT.add(id(k))
 holder = args
 ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(holder))
 cfg = cu.CUlaunchConfig()
 cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
 cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
 cfg.sharedMemBytes = smem
 cfg.hStream = torch.cuda.current_stream().cuda_stream
 attrs = []
 if cluster > 1:
  at = cu.CUlaunchAttribute()
  at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
  at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = cluster, 1, 1
  attrs.append(at)
 if pdl:
  at2 = cu.CUlaunchAttribute()
  at2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
  at2.value.programmaticStreamSerializationAllowed = 1
  attrs.append(at2)
 cfg.attrs = attrs
 cfg.numAttrs = len(attrs)
 _a4rt_check(cu.cuLaunchKernelEx(cfg, k.fn, ctypes.addressof(ptrs), 0), "cuLaunchKernelEx")
def _a5_sliding(data, conf, pdl=False):
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 CL, HG, NT = conf[:3]
 pt = data["page_table"]
 spec = _A5_SPEC and B == 1 and cfg["page_size"] == 1
 k = _a5_get_kernel(L, CL, HG, NT, cfg["page_size"], pdl, spec, *conf[3:])
 qkv = data["qkv"]
 dev = qkv.device
 out = torch.empty((B, L, 16 * 64), dtype=torch.bfloat16, device=dev)
 args = _a5_Args(qkv.data_ptr(), data["seq_lens"].data_ptr(), pt.data_ptr(), data["cache_loc"].data_ptr(),
     data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
     data["v_scale"].data_ptr(), _a5_invf(cfg["rope_theta"], dev).data_ptr(), out.data_ptr(),
     pt.stride(0), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, 1e-5, 0, pt.shape[1] - L, 0, 0)
 vh = conf[5] if len(conf) > 5 else 0
 gcomb = conf[7] if len(conf) > 7 else 0
 if gcomb:
  G = B * (2 // HG) * CL
  smem = _a5_smem_bytes(L, CL, HG, NT)
  if not _a5_gfin_ok(k, NT, smem, G, dev):
   return _a5_sliding(data, _A5_GFIN_FALLBACK, pdl)
  R = 8 * L * HG
  ws = torch.empty(G * (R + R // CL) * 144, dtype=torch.uint8, device=dev)
  args.ws, args.cnt = ws.data_ptr(), _a5_gcnt(dev).data_ptr()
  _a5_launch(k, G, NT, smem, args, 1, pdl)
  return out
 _a5_launch(k, B * (2 // HG) * (2 if vh else 1) * CL, NT, _a5_smem_bytes(L, CL, HG, NT), args, CL, pdl)
 return out
_A5_GFIN_FALLBACK = (16, 1, 128, 1)
_A5_GCNT = {}
_A5_OCC = {}
def _a5_gcnt(dev):
 key = str(dev)
 if key not in _A5_GCNT:
  _A5_GCNT[key] = torch.zeros(5 * 4096, dtype=torch.int32, device=dev)
 return _A5_GCNT[key]
def _a5_gfin_ok(k, NT, smem, G, dev):
 key = (id(k), G)
 if key not in _A5_OCC:
  k.set_smem(smem)
  occ = int(_a4rt_check(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(k.fn, NT, smem), "occupancy")[0])
  _A5_OCC[key] = occ * torch.cuda.get_device_properties(dev).multi_processor_count >= G
 return _A5_OCC[key]
def _fb_rms(x, eps=1e-5):
 x = x.float()
 return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
def _fb_rope(x, pos, theta):
 inv_freq = 1.0 / (theta ** (torch.arange(0, x.shape[-1], 2, device=x.device).float() / x.shape[-1]))
 ang = pos.float()[..., None] * inv_freq
 cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
 even, odd = x[..., 0::2], x[..., 1::2]
 return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)
def _torch_fallback(data):
 cfg = data["config"]
 batch, length = cfg["batch"], cfg["q_len"]
 hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
 q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
 pos = data["positions"].view(batch, length)
 q = _fb_rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
 k = _fb_rms(k_in.reshape(batch, length, hkv, d))
 if cfg["rope_theta"]:
  q, k = _fb_rope(q, pos, cfg["rope_theta"]), _fb_rope(k, pos, cfg["rope_theta"])
 q = q.to(torch.bfloat16)
 table = data["page_table"].long()
 slots = data["cache_loc"].view(batch, length)
 k_cache = data["k_cache"].view(-1, hkv, d)
 v_cache = data["v_cache"].view(-1, hkv, d)
 k_scale, v_scale = data["k_scale"], data["v_scale"]
 k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)
 v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)
 t = torch.arange(table.shape[1] * page, device=q.device)
 out = torch.empty((batch, length, hq, d), dtype=torch.bfloat16, device=q.device)
 for b in range(batch):
  rows = table[b].clamp(min=0)[t // page] * page + t % page
  keys = k_cache[rows].float() * k_scale
  vals = v_cache[rows].float() * v_scale
  visible = t[None, :] <= pos[b][:, None]
  if cfg["window"]:
   visible &= t[None, :] > pos[b][:, None] - cfg["window"]
  att = torch.einsum("lkgd,skd->lkgs", q[b].view(length, hkv, hq // hkv, d).float(), keys) * cfg["sm_scale"]
  att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
  out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, hq, d)
 out = _fb_rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
 return out.reshape(batch, length, hq * d).to(torch.bfloat16)
def _fast_ok(cfg):
 hq, hkv, L, W = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["q_len"], cfg["window"]
 if cfg["head_dim"] != 64 or hq != 8 * hkv or hkv % 2 or L not in (1, 2, 4, 8):
  return False
 if W not in (0, 2048) and L in (1, 8):
  return False
 return True
_A4D_KERNEL = r"""
#define HQ 16
#define HKV 2
#define ROWB 128
#define WIN 2048
#define SPAN (WIN / CL)
#define NW (NT / 32)
#define TPW (SPAN / NW)
#define RPL ((TPW + 31) / 32)
#define CPR (8 * HG / 2)
#define RPI (32 / CPR)
#define R (8 * L * HG)
#define ROWS_OWN (R / CL)
#define NREC (CL + 1)
#define REC 144
#ifndef QFIRST
#define QFIRST 1
#endif
#ifndef ABL
#define ABL 0
#endif
#ifndef FM
#define FM (L == 8)
#endif
#ifndef PD
#define PD 2
#endif
#define QKV_STRIDE ((2 * HQ + 2 * HKV) * 64)
#define FULL 0xffffffffu
#define NTILE (SPAN / 128)
#define TSPL (L == 8 && HG == 1 && NT == 256 && NTILE >= 2)
#define RB (HG == 2 ? 128 : 64)
#define TILEB (128 * RB)
#define NH64 (SPAN / 64)
#define OFF_K 0
#define OFF_V (OFF_K + SPAN * RB)
#define OFF_Q (OFF_V + SPAN * RB)
#if L == 1
#if DMATH == 2
#define Q_BYTES 8192
#else
#define Q_BYTES 1024
#endif
#define OFF_P (OFF_Q + Q_BYTES)
#define P_BYTES (2 * NTILE * 1024)
#define OFF_VT (OFF_P + P_BYTES)
#if DMATH == 2
#define VT_BYTES 16384
#else
#define VT_BYTES 0
#endif
#else
#define Q_BYTES (64 * RB)
#define OFF_P (OFF_Q + Q_BYTES)
#define P_BYTES 0
#define OFF_VT (OFF_P)
#define VT_BYTES (TSPL ? 4 * 8192 : (NTILE > 1 ? 2 : 1) * HG * 8192)
#endif
#define VT_HEAD 8192
#define OFF_RED (OFF_VT + VT_BYTES)
#define RED_BYTES (L == 1 ? NW * 2 * 8 * 4 : 0)
#define X_BYTES (TSPL ? 128 * 36 * 4 : 0)
#define OFF_X (OFF_RED + RED_BYTES)
#define HX_BYTES ((L == 1 && DMATH == 3) ? 4352 : 0)
#define OFF_HX (OFF_X + X_BYTES)
#define OFF_CS (OFF_HX + HX_BYTES)
#define OFF_NEW (OFF_CS + L * 32 * 8)
#if L == 8
#define OFF_STG OFF_K
#define OFF_RECV (OFF_NEW + 2 * L * 128)
#else
#define OFF_STG (OFF_NEW + 2 * L * 128)
#define OFF_RECV (OFF_STG + R * REC)
#endif
#define OFF_BAR (OFF_RECV + NREC * ROWS_OWN * REC)
#define OFF_WS (OFF_BAR + 16)
#define SMEM_BYTES (OFF_WS + (FM ? NW * 128 : 0))
struct Args {
const __nv_bfloat16* qkv; const int* seq_lens; const int* pt; const long long* loc;
uint8_t* kc; uint8_t* vc; const float* ksc; const float* vsc; const float* invf;
__nv_bfloat16* out; int pt_stride; float qk_scale; float eps; unsigned long long* ts; int seq_guess;
uint8_t* ws; int* cnt;
};
DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEVI void bulk_s2c(uint32_t rdst, uint32_t lsrc, uint32_t bytes, uint32_t rbar) {
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(rdst), "r"(lsrc), "r"(bytes), "r"(rbar) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_wait_cl(uint32_t a, uint32_t parity) {
asm volatile("{\n.reg .pred p;\nW_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
"@!p bra W_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
DEVI void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
DEVI uint32_t lds32(uint32_t addr) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr)); return v; }
DEVI void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }
DEVI void sts8(uint32_t addr, uint32_t v) { asm volatile("st.shared.u8 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }
#if defined(TIMELINE) && (TIMELINE == 3 || TIMELINE == 4 || TIMELINE == 5)
#if TIMELINE == 3
DEVI uint64_t gtd0() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define STAMP(k, dep) do { if (((k) == 0 || (k) == 7) && tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd0(); } while (0)
#else
DEVI uint64_t gtd0() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
#if TIMELINE == 5
#define STAMP(k, dep) do { if (tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd0(); } while (0)
DEVI uint64_t gtdd(uint32_t dep) { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : "r"(dep)); return t; }
#define STAMPD(k, dep) do { if (tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtdd((uint32_t)(dep)); } while (0)
#else
#define STAMP(k, dep) do { if (((k) == 0 || (k) == 7 || (k) == 12 || (k) == 6 || (k) == 4 || (k) == 2) && tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd0(); } while (0)
#endif
#endif
#elif defined(TIMELINE) && TIMELINE == 2
DEVI uint64_t gtd(float dep) { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : "f"(dep)); return t; }
#define STAMP(k, dep) do { if (tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd(dep); } while (0)
#elif defined(TIMELINE)
DEVI uint64_t gtd(float dep) { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : "f"(dep)); return t; }
#define STAMP(k, dep) do { if (tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd(dep); } while (0)
#else
#define STAMP(k, dep) do {} while (0)
#endif
#ifndef STAMPD
#define STAMPD(k, dep) do {} while (0)
#endif
DEVI int swzc(int c, int row) { return HG == 2 ? (c ^ (row & 7)) : (c ^ ((row >> 1) & 3)); }
DEVI uint64_t desc_sw64(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEVI uint64_t desc_kv(uint32_t saddr) { return HG == 2 ? desc_sw128(saddr) : desc_sw64(saddr); }
#if HG == 1
#define VSYNC(hl) asm volatile("bar.sync 1, 128;\n" ::: "memory")
#else
#define VSYNC(hl) named_sync(1 + (hl), 128)
#endif
DEVI float quad_sum(float x) { x += __shfl_xor_sync(FULL, x, 1); return x + __shfl_xor_sync(FULL, x, 2); }
DEVI float quad_max(float x) { x = fmaxf(x, __shfl_xor_sync(FULL, x, 1)); return fmaxf(x, __shfl_xor_sync(FULL, x, 2)); }
DEVI int page_row(const int* ptb, int tok) {
#if PAGE == 1
return ptb[tok];
#else
return ptb[tok / PAGE] * PAGE + (tok % PAGE);
#endif
}
#ifndef EARLYLD
#define EARLYLD 0
#endif
DEVI int ldv_s32(const int* p) { int v; asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI float ldv_f32(const float* p) { float v; asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
DEVI uint32_t ldv_u32(const void* p) { uint32_t v; asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI long long ldv_s64(const long long* p) { long long v; asm volatile("ld.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
DEVI uint2 ldv_u2(const void* p) {
uint2 v; asm volatile("ld.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory"); return v;
}
DEVI uint4 ldv_u4(const void* p) {
uint4 v;
asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
return v;
}
DEVI int page_row_v(const int* ptb, int tok) {
#if PAGE == 1
return ldv_s32(ptb + tok);
#else
return ldv_s32(ptb + tok / PAGE) * PAGE + (tok % PAGE);
#endif
}
DEVI float2 rope_cs(int pos, float f) {
const float ang = __fmul_rn((float)pos, f);
const float k = rintf(ang * 0.15915494309189535f);
float r = fmaf(-k, 6.28125f, ang);
r = fmaf(-k, 1.9353071795864769e-3f, r);
float c, s;
asm("cos.approx.f32 %0, %1;" : "=f"(c) : "f"(r));
asm("sin.approx.f32 %0, %1;" : "=f"(s) : "f"(r));
return make_float2(c, s);
}
DEVI void bf16x8_to_f(uint4 u, float* f) {
const __nv_bfloat162* p = (const __nv_bfloat162*)&u;
#pragma unroll
for (int e = 0; e < 4; e++) { const float2 x = __bfloat1622float2(p[e]); f[2 * e] = x.x; f[2 * e + 1] = x.y; }
}
DEVI void e4m3x4_to_f(uint32_t w, float* f) {
uint32_t lo, hi;
asm("{.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
const float2 x = __half22float2(*(__half2*)&lo), y = __half22float2(*(__half2*)&hi);
f[0] = x.x; f[1] = x.y; f[2] = y.x; f[3] = y.y;
}
DEVI uint32_t h2u(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }
#if TSPL
#define TPT 32
#else
#define TPT (128 / NW)
#endif
DEVI int rmap(int w, int i) {
#if TSPL
return 128 * (2 * (i / 32) + (w >> 2)) + 32 * (w & 3) + (i % 32);
#elif L == 8
return 128 * (i / TPT) + TPT * w + (i % TPT);
#else
return w * TPW + i;
#endif
}
DEVI int slot_of(int tau) {
const int u = tau & 15;
return (tau & 16) | (4 * ((u & 7) >> 1)) | (2 * (u >> 3)) | (u & 1);
}
#if L == 8
struct Tr {
int P[4], S[4];
uint32_t sel0, sel1;
DEVI void init(int h, int lane) {
const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
const int C = (4 * h + (xl >> 2)) ^ (2 * t);
const int lbase = 2 * t * 128 + 4 * (xl & 3);
#pragma unroll
for (int K = 0; K < 4; K++) P[K] = lbase + ((C ^ K) << 4);
#pragma unroll
for (int k = 0; k < 4; k++) {
const int dd = 4 * xl + ((k + rot) & 3);
S[k] = h * VT_HEAD + dd * 128 + 4 * t + ((dd & 7) << 4);
}
const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
}
DEVI void init64(int lane) {
const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
const int C = xl >> 2;
const int lbase = 2 * t * 64 + 4 * (xl & 3);
P[0] = lbase + ((C ^ t) << 4); P[1] = P[0];
P[2] = lbase + (((C + 2) ^ t) << 4); P[3] = P[2];
#pragma unroll
for (int k = 0; k < 4; k++) {
const int dd = 4 * xl + ((k + rot) & 3);
S[k] = dd * 128 + 4 * t + ((dd & 7) << 4);
}
const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
}
DEVI void run_head(uint32_t vraw, uint32_t vtb, int wi) const {
const int xh = wi & 1;
const uint32_t PX0 = vraw + (xh ? P[2] : P[0]), PX1 = vraw + (xh ? P[3] : P[1]);
uint32_t SS[4];
#pragma unroll
for (int k = 0; k < 4; k++) SS[k] = vtb + S[k] + 4096 * xh;
#pragma unroll
for (int it = 0; it < 4; it++) {
const int kb = 2 * (wi >> 1) + (it & 1), half = it >> 1;
uint32_t r[4];
#pragma unroll
for (int i = 0; i < 4; i++) r[i] = lds32(((i & 1) ? PX1 : PX0) + (32 * kb + 16 * half + 8 * (i >> 1) + (i & 1)) * RB);
const uint32_t x0 = prmt(r[0], r[1], sel0), x1 = prmt(r[0], r[1], sel1);
const uint32_t y0 = prmt(r[2], r[3], sel0), y1 = prmt(r[2], r[3], sel1);
const uint32_t q[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
const uint32_t kc16 = (2 * kb + half) << 4;
#pragma unroll
for (int k = 0; k < 4; k++) sts32(SS[k] ^ kc16, q[k]);
}
}
};
DEVI void pack_p(const float* s, uint32_t* pa) {
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const float* x = s + 16 * kb;
pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
}
}
#endif
#if L == 1 && DMATH == 2
DEVI void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
:: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEVI void transpose_v_wgn(uint32_t vraw, uint32_t vt, int h, int w, int lane) {
const int m = lane >> 3, rr = lane & 7;
const int tok = 32 * w + 8 * m + rr;
const uint32_t lrow = vraw + tok * 128;
const int dr = 2 * rr + (m & 1), chunk = 2 * w + (m >> 1);
const uint32_t srow = vt + dr * 128 + ((chunk ^ (dr & 7)) << 4);
#pragma unroll
for (int c = 0; c < 4; c++) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(lrow + (((4 * h + c) ^ rr) << 4), r0, r1, r2, r3);
stsm_x4(srow + c * 2048, prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420), prmt(r2, r3, 0x7531));
}
}
DEVI void pack_pn(const float* s, uint32_t* pa) {
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const float* x = s + 16 * kb;
pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
}
}
#endif
#if L == 1 && DMATH == 3
DEVI void hmma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void cvt4h(uint32_t w, uint32_t& lo, uint32_t& hi) {
asm("{.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
}
DEVI uint32_t movt(uint32_t x) { uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r; }
DEVI uint32_t f2h2lh(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
#endif
#ifndef MINB
#define MINB 0
#endif
#ifndef DNOSUM
#define DNOSUM 0
#endif
#ifndef XMATH
#define XMATH 0
#endif
#ifndef DMATH
#define DMATH 1
#endif
#ifndef DMERGE
#define DMERGE 0
#endif
#ifndef WSPLIT
#define WSPLIT 0
#endif
#ifndef SHQ
#define SHQ 0
#endif
#define SHQ_ON (SHQ && L == 1 && !PDL && !GCOMB && HG == 2 && CL == 16)
#ifndef DPRE
#define DPRE 0
#endif
#ifndef DPUSH
#define DPUSH 0
#endif
#define DPRE_ON (DPRE && DNOSUM && L == 1)
#define DPUSH_ON (DPUSH && (SHQ_ON || (L == 1 && DMATH == 1 && CL == 16 && HG == 2 && !GCOMB && !BULK && !TSPL)))
#ifndef KFIRST
#define KFIRST 0
#endif
#define KFIRST_ON (KFIRST && L == 1 && DMATH == 1 && !TSPL)
#ifndef NEWLATE
#define NEWLATE 0
#endif
#define NEWLATE_ON (NEWLATE && L == 1 && DNOSUM && DMATH == 1 && ROWS_OWN == 1 && !GCOMB && !TSPL)
#ifndef WMAX
#define WMAX 0
#endif
#define WMAX_ON (WMAX && L == 1 && DMATH == 1 && SPAN == 128 && HG == 2 && DNOSUM && !WSPLIT && !TSPL)
DEVI uint32_t bf2u(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *(uint32_t*)&h; }
#ifndef XNEW
#define XNEW 0
#endif
#ifndef BARC
#define BARC 0
#endif
#if BARC
#define DSYNC(hh) do { if ((hh) == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory"); else asm volatile("bar.sync 2, 128;\n" ::: "memory"); } while (0)
#else
#define DSYNC(hh) named_sync(1 + (hh), 128)
#endif
#if MINB
extern "C" __global__ void __launch_bounds__(NT, MINB) a4d_slide(Args a) {
#else
extern "C" __global__ void __launch_bounds__(NT) a4d_slide(Args a) {
#endif
extern __shared__ __align__(1024) uint8_t smem_raw[];
#if defined(D1PDL) && D1PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int clid = blockIdx.x / CL;
#if GCOMB
const int rank = blockIdx.x % CL;
#else
const int rank = (int)cluster_rank();
#endif
const int b = clid / (2 / HG);
const int hsel = (HG == 2) ? 0 : (clid % 2);
const bool lastcta = rank == CL - 1;
const int* ptb = a.pt + (size_t)b * a.pt_stride;
#if SPEC
int rv[RPL];
{
const int lo = max(a.seq_guess - (WIN - 1), 0), t0 = lo + rank * SPAN;
#pragma unroll
for (int q = 0; q < RPL; q++) rv[q] = (EARLYLD ? page_row_v : page_row)(ptb, min(t0 + rmap(w, 32 * q + lane), max(a.seq_guess - 1, 0)));
}
#endif
#if EARLYLD
const int seq = ldv_s32(a.seq_lens + b);
const float invf_l = ldv_f32(a.invf + lane);
const float ksc = ldv_f32(a.ksc), vsc = ldv_f32(a.vsc);
#else
const int seq = a.seq_lens[b];
const float invf_l = a.invf[lane];
const float ksc = *a.ksc, vsc = *a.vsc;
#endif
STAMP(0, 0.f);
#if !PDL
#define QKV_EARLY 1
#else
#define QKV_EARLY 0
#endif
#if L == 1
constexpr int QPT = 8;
const int qrow = tid >> 3, qd0 = (tid & 7) * 8;
const int qh = qrow >> 3;
#else
constexpr int QPT = 32;
const int qwg = tid >> 7, qr = (tid & 127) >> 1, qd0 = (tid & 1) * 32;
const int qh = hsel + qwg;
#endif
uint4 qraw[QPT / 8];
#if EARLYLD
qraw[0] = make_uint4(0u, 0u, 0u, 0u);
#endif
auto load_q = [&]() {
#if L == 1
qraw[0] = EARLYLD ? ldv_u4(a.qkv + (size_t)b * QKV_STRIDE + qrow * 64 + qd0) : *(const uint4*)(a.qkv + (size_t)b * QKV_STRIDE + qrow * 64 + qd0);
#else
#pragma unroll
for (int k = 0; k < 4; k++)
qraw[k] = *(const uint4*)(a.qkv + (size_t)(b * L + (qr >> 3)) * QKV_STRIDE + (qh * 8 + (qr & 7)) * 64 + qd0 + 8 * k);
#endif
};
uint32_t graw[(ROWS_OWN + NW - 1) / NW];
#if EARLYLD
graw[0] = 0u;
#endif
auto load_gate = [&]() {
#pragma unroll
for (int i = 0; i < (ROWS_OWN + NW - 1) / NW; i++) {
const int lr = w + i * NW;
if (lr < ROWS_OWN) {
const int r = rank * ROWS_OWN + lr;
const int hh = r / (8 * L), j = (r / 8) % L, gg = r & 7;
const __nv_bfloat16* gp = a.qkv + ((size_t)b * L + j) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + ((hsel + hh) * 8 + gg) * 64 + 2 * lane;
graw[i] = EARLYLD ? ldv_u32(gp) : *(const uint32_t*)gp;
}
}
};
uint2 kraw = make_uint2(0u, 0u), vraw2 = make_uint2(0u, 0u);
long long crow = 0;
const int njn = tid / (HG * 16), nhh = (tid / 16) % HG, nq4 = tid % 16;
const bool nact = tid < L * HG * 16;
auto load_new = [&]() {
if (nact) {
const __nv_bfloat16* kp = a.qkv + (size_t)(b * L + njn) * QKV_STRIDE + (HQ + hsel + nhh) * 64 + 4 * nq4;
#if EARLYLD
kraw = ldv_u2(kp);
vraw2 = ldv_u2(kp + HKV * 64);
crow = ldv_s64(a.loc + b * L + njn);
#else
kraw = *(const uint2*)kp;
vraw2 = *(const uint2*)(kp + HKV * 64);
crow = a.loc[b * L + njn];
#endif
}
};
const bool qthr = (L == 8) ? (NT <= 128 * HG || tid < 128 * HG) : (NT <= 128 || tid < 128);
#if SHQ_ON
if (tid < 8) qraw[0] = EARLYLD ? ldv_u4(a.qkv + (size_t)b * QKV_STRIDE + rank * 64 + 8 * tid) : *(const uint4*)(a.qkv + (size_t)b * QKV_STRIDE + rank * 64 + 8 * tid);
load_gate(); load_new();
#else
if (QKV_EARLY) { if (qthr) load_q(); load_gate(); load_new(); }
#endif
const int lo = max(seq - (WIN - 1), 0);
const int t0 = lo + rank * SPAN;
STAMPD(11, seq);
#if SPEC
#if EARLYLD && !PDL
const uint32_t pin = (uint32_t)seq ^ __float_as_uint(invf_l) ^ __float_as_uint(ksc) ^ __float_as_uint(vsc) ^ qraw[0].x ^
kraw.x ^ vraw2.x ^ (uint32_t)crow ^ graw[0];
if (__any_sync(FULL, seq != a.seq_guess || pin == 0x5bd1e995u)) {
#else
if (__any_sync(FULL, seq != a.seq_guess)) {
#endif
#pragma unroll
for (int q = 0; q < RPL; q++) rv[q] = page_row(ptb, min(t0 + rmap(w, 32 * q + lane), max(seq - 1, 0)));
}
#else
int rv[RPL];
#pragma unroll
for (int q = 0; q < RPL; q++) rv[q] = page_row(ptb, min(t0 + rmap(w, 32 * q + lane), max(seq - 1, 0)));
#endif
#pragma unroll
for (int q = 0; q < RPL; q++) {
const int r = rmap(w, 32 * q + lane);
if (!(t0 + r < seq && (32 * q + lane) < TPW)) rv[q] |= (int)0x80000000;
}
STAMPD(15, rv[0]);
STAMP(1, (float)rv[0]);
auto issue_q = [&](const int q, const int rvq) {
const uint32_t kb = smem_u32(smem + OFF_K), vb = smem_u32(smem + OFF_V);
const int c = lane % CPR;
#pragma unroll
for (int j = 0; j < 32 / RPI; j++) {
const int tw = RPI * j + lane / CPR;
const int rr = __shfl_sync(FULL, rvq, tw);
if (32 * q + tw < TPW) {
const int r = rmap(w, 32 * q + tw);
const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + hsel * 64 * (HG == 1) + c * 16;
const uint32_t off = r * RB + (swzc(c, r) << 4);
const int sz = rr >= 0 ? 16 : 0;
cp_async16(kb + off, a.kc + src, sz);
cp_async16(vb + off, a.vc + src, sz);
}
#if L == 8
if ((32 * q + RPI * (j + 1)) % TPT == 0) asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
};
#if KFIRST_ON
auto issue_kv = [&](const int q, const int rvq, const int which) {
const uint32_t tb = smem_u32(smem + (which == 0 ? OFF_K : OFF_V));
const uint8_t* gb = which == 0 ? a.kc : a.vc;
const int c = lane % CPR;
#pragma unroll
for (int j = 0; j < 32 / RPI; j++) {
const int tw = RPI * j + lane / CPR;
const int rr = __shfl_sync(FULL, rvq, tw);
if (32 * q + tw < TPW) {
const int r = rmap(w, 32 * q + tw);
const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + c * 16;
cp_async16(tb + r * RB + (swzc(c, r) << 4), gb + src, rr >= 0 ? 16 : 0);
}
}
};
#define DEC_ISSUE() do { \
_Pragma("unroll") for (int q = 0; q < RPL; q++) issue_kv(q, rv[q], 0); \
asm volatile("cp.async.commit_group;\n" ::: "memory"); \
if (!XV) { _Pragma("unroll") for (int q = 0; q < RPL; q++) issue_kv(q, rv[q], 1); } \
asm volatile("cp.async.commit_group;\n" ::: "memory"); } while (0)
#ifndef XV
#define XV 0
#endif
#endif
#if SHQ_ON
const uint32_t bar = smem_u32(smem + OFF_BAR), qbar = bar + 8;
if (tid == 0) {
mbar_init(bar, 1);
mbar_init(qbar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(bar, CL * ROWS_OWN * REC);
mbar_expect_tx(qbar, 16 * 64);
}
cl_arrive();
const float cs = a.qk_scale * ksc;
#if KFIRST_ON
DEC_ISSUE();
#else
{
#pragma unroll
for (int q = 0; q < RPL; q++) issue_q(q, rv[q]);
asm volatile("cp.async.commit_group;\n" ::: "memory");
}
#endif
STAMP(2, 0.f);
if (w == 0) {
*(float2*)(smem + OFF_CS + 8 * lane) = rope_cs(seq, invf_l);
__syncwarp();
}
float qf[QPT];
#pragma unroll
for (int k = 0; k < QPT; k++) qf[k] = 0.f;
uint32_t q8s0 = 0u, q8s1 = 0u;
STAMPD(13, qraw[0].x);
if (tid < 8) {
float xq[8];
bf16x8_to_f(qraw[0], xq);
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) ss += xq[k] * xq[k];
ss += __shfl_xor_sync(0xffu, ss, 1); ss += __shfl_xor_sync(0xffu, ss, 2); ss += __shfl_xor_sync(0xffu, ss, 4);
const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
const float2* cst = (const float2*)(smem + OFF_CS);
uint32_t q8[2];
#pragma unroll
for (int k = 0; k < 2; k++) {
float y[4];
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const float2 c2 = cst[(8 * tid + 4 * k + 2 * e2) >> 1];
const float x0 = xq[4 * k + 2 * e2] * inv, x1 = xq[4 * k + 2 * e2 + 1] * inv;
y[2 * e2] = x0 * c2.x - x1 * c2.y;
y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
}
q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
}
q8s0 = q8[0]; q8s1 = q8[1];
}
cl_wait();
if (tid < 8) {
const int row = rank & 7, qh = rank >> 3, qd0 = 8 * tid, chunk = 4 * qh + (qd0 >> 4);
const uint32_t laddr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
#pragma unroll
for (int dst = 0; dst < CL; dst++)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%2, %3}, [%1];"
:: "r"(mapa(laddr, dst)), "r"(mapa(qbar, dst)), "r"(q8s0), "r"(q8s1) : "memory");
}
#elif !PDL && QFIRST
const uint32_t bar = smem_u32(smem + OFF_BAR);
#if !GCOMB
if (tid == 0) {
mbar_init(bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(bar, CL * ROWS_OWN * REC);
}
#endif
for (int i = tid; i < L * 32; i += NT) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
const float cs = a.qk_scale * ksc;
__syncthreads();
#if !GCOMB
cl_arrive();
#endif
float qf[QPT];
#ifndef XQ
#define XQ 0
#endif
#if XQ
for (int k = 0; k < QPT; k++) qf[k] = 0.f;
if (false) {
#else
if (qthr) {
#endif
STAMPD(13, qraw[0].x);
#pragma unroll
for (int k = 0; k < QPT / 8; k++) bf16x8_to_f(qraw[k], qf + 8 * k);
float ss = 0.f;
#pragma unroll
for (int k = 0; k < QPT; k++) ss += qf[k] * qf[k];
#if L == 1
ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2); ss += __shfl_xor_sync(FULL, ss, 4);
const int jq = 0;
#else
ss += __shfl_xor_sync(FULL, ss, 1);
const int jq = qr >> 3;
#endif
const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
const float2* cst = (const float2*)(smem + OFF_CS) + jq * 32;
uint32_t q8[QPT / 4];
#pragma unroll
for (int k = 0; k < QPT / 4; k++) {
float y[4];
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const float2 c2 = cst[(qd0 + 4 * k + 2 * e2) >> 1];
const float x0 = qf[4 * k + 2 * e2] * inv, x1 = qf[4 * k + 2 * e2 + 1] * inv;
y[2 * e2] = x0 * c2.x - x1 * c2.y;
y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
}
q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
e4m3x4_to_f(q8[k], qf + 4 * k);
}
#if L == 1
{
const int row = (qrow & 7) + (DMATH == 2 ? 16 * qh : 0), chunk = 4 * qh + (qd0 >> 4);
const uint32_t addr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(addr), "r"(q8[0]), "r"(q8[1]) : "memory");
}
#else
{
const int row = qr;
#pragma unroll
for (int k = 0; k < 2; k++) {
const int chunk = 4 * qh * (HG == 2 ? 1 : 0) + (qd0 >> 4) + k;
const uint32_t addr = smem_u32(smem + OFF_Q) + row * RB + (swzc(chunk, row) << 4);
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(q8[4 * k]), "r"(q8[4 * k + 1]), "r"(q8[4 * k + 2]), "r"(q8[4 * k + 3]) : "memory");
}
}
#endif
}
#if KFIRST_ON
DEC_ISSUE();
#else
{
#pragma unroll
for (int q = 0; q < RPL; q++) {
if (TSPL && q >= PD) break;
issue_q(q, rv[q]);
}
#if L == 1
asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
#endif
STAMP(2, 0.f);
#else
#if KFIRST_ON
DEC_ISSUE();
#else
{
#pragma unroll
for (int q = 0; q < RPL; q++) {
if (TSPL && q >= PD) break;
issue_q(q, rv[q]);
}
#if L == 1
asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
#endif
STAMP(2, 0.f);
const uint32_t bar = smem_u32(smem + OFF_BAR);
#if !GCOMB
if (tid == 0) {
mbar_init(bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(bar, CL * ROWS_OWN * REC);
}
#endif
for (int i = tid; i < L * 32; i += NT) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
#if PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
if (qthr) load_q();
load_gate(); load_new();
#endif
const float cs = a.qk_scale * ksc;
__syncthreads();
#if !GCOMB
cl_arrive();
#endif
float qf[QPT];
#ifndef XQ
#define XQ 0
#endif
#if XQ
for (int k = 0; k < QPT; k++) qf[k] = 0.f;
if (false) {
#else
if (qthr) {
#endif
STAMPD(13, qraw[0].x);
#pragma unroll
for (int k = 0; k < QPT / 8; k++) bf16x8_to_f(qraw[k], qf + 8 * k);
float ss = 0.f;
#pragma unroll
for (int k = 0; k < QPT; k++) ss += qf[k] * qf[k];
#if L == 1
ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2); ss += __shfl_xor_sync(FULL, ss, 4);
const int jq = 0;
#else
ss += __shfl_xor_sync(FULL, ss, 1);
const int jq = qr >> 3;
#endif
const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
const float2* cst = (const float2*)(smem + OFF_CS) + jq * 32;
uint32_t q8[QPT / 4];
#pragma unroll
for (int k = 0; k < QPT / 4; k++) {
float y[4];
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const float2 c2 = cst[(qd0 + 4 * k + 2 * e2) >> 1];
const float x0 = qf[4 * k + 2 * e2] * inv, x1 = qf[4 * k + 2 * e2 + 1] * inv;
y[2 * e2] = x0 * c2.x - x1 * c2.y;
y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
}
q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
e4m3x4_to_f(q8[k], qf + 4 * k);
}
#if L == 1
{
const int row = (qrow & 7) + (DMATH == 2 ? 16 * qh : 0), chunk = 4 * qh + (qd0 >> 4);
const uint32_t addr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(addr), "r"(q8[0]), "r"(q8[1]) : "memory");
}
#else
{
const int row = qr;
#pragma unroll
for (int k = 0; k < 2; k++) {
const int chunk = 4 * qh * (HG == 2 ? 1 : 0) + (qd0 >> 4) + k;
const uint32_t addr = smem_u32(smem + OFF_Q) + row * RB + (swzc(chunk, row) << 4);
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(q8[4 * k]), "r"(q8[4 * k + 1]), "r"(q8[4 * k + 2]), "r"(q8[4 * k + 3]) : "memory");
}
}
#endif
}
#endif
{
STAMPD(14, kraw.x ^ vraw2.x ^ (uint32_t)crow);
if (nact) {
float kx[4], vx[4];
{
const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kraw;
const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vraw2;
float2 x = __bfloat1622float2(k2[0]), y = __bfloat1622float2(k2[1]);
kx[0] = x.x; kx[1] = x.y; kx[2] = y.x; kx[3] = y.y;
x = __bfloat1622float2(v2[0]); y = __bfloat1622float2(v2[1]);
vx[0] = x.x; vx[1] = x.y; vx[2] = y.x; vx[3] = y.y;
}
float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2);
ss += __shfl_xor_sync(FULL, ss, 4); ss += __shfl_xor_sync(FULL, ss, 8);
const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
const float ik = 1.f / ksc, iv = 1.f / vsc;
const float2* cst = (const float2*)(smem + OFF_CS) + njn * 32;
float y[4];
#pragma unroll
for (int e2 = 0; e2 < 2; e2++) {
const float2 c2 = cst[2 * nq4 + e2];
const float x0 = kx[2 * e2] * inv, x1 = kx[2 * e2 + 1] * inv;
y[2 * e2] = (x0 * c2.x - x1 * c2.y) * ik;
y[2 * e2 + 1] = (x0 * c2.y + x1 * c2.x) * ik;
}
const uint32_t k8 = pack_e4m3x4(y[0], y[1], y[2], y[3]);
const uint32_t v8 = pack_e4m3x4(vx[0] * iv, vx[1] * iv, vx[2] * iv, vx[3] * iv);
const int kvh = hsel + nhh;
if (lastcta) {
*(uint32_t*)(a.kc + crow * ROWB + kvh * 64 + 4 * nq4) = k8;
*(uint32_t*)(a.vc + crow * ROWB + kvh * 64 + 4 * nq4) = v8;
}
*(uint32_t*)(smem + OFF_NEW + njn * 128 + kvh * 64 + 4 * nq4) = k8;
*(uint32_t*)(smem + OFF_NEW + L * 128 + njn * 128 + kvh * 64 + 4 * nq4) = v8;
}
}
fence_async_smem();
__syncthreads();
#if SHQ_ON
mbar_wait_cl(qbar, 0);
fence_async_smem();
#endif
STAMP(3, qf[0]);
#if NEWLATE_ON
#elif XNEW
for (int i = tid; i < ROWS_OWN * 9; i += NT) *(uint4*)(smem + OFF_RECV + CL * ROWS_OWN * REC + 16 * i) = make_uint4(0u, 0u, 0u, 0u);
#else
{
constexpr int TPR0 = NT / ROWS_OWN;
constexpr int TPRN = TPR0 >= 32 ? 32 : (TPR0 >= 16 ? 16 : (TPR0 >= 8 ? 8 : (TPR0 >= 4 ? 4 : 2)));
constexpr int DPT = 64 / TPRN;
#pragma unroll 1
for (int it0 = 0; it0 < ROWS_OWN * TPRN; it0 += NT) {
const int it = it0 + tid;
const bool act = it < ROWS_OWN * TPRN;
const int lr = act ? it / TPRN : 0, sub = it % TPRN, d0 = sub * DPT;
const int r = rank * ROWS_OWN + lr;
const int hh = r / (8 * L), j = (r / 8) % L, gg = r & 7;
const int kvh = hsel + hh;
const int qrow_s = (L == 1) ? (gg + (DMATH == 2 ? 16 * hh : 0)) : (j * 8 + gg);
const int qrb = (L == 1) ? 128 : RB;
float qv[DPT];
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2) {
const int d = d0 + c4;
const int ch = (L == 1 ? 4 * kvh : 4 * kvh * (HG == 2 ? 1 : 0)) + (d >> 4);
const uint32_t qw = *(const uint16_t*)(smem + OFF_Q + qrow_s * qrb + (((L == 1) ? (ch ^ (qrow_s & 7)) : swzc(ch, qrow_s)) << 4) + (d & 15));
float f4[4];
e4m3x4_to_f(qw, f4);
qv[c4] = f4[0]; qv[c4 + 1] = f4[1];
}
float sk[L];
#pragma unroll
for (int jn = 0; jn < L; jn++) {
float acc = 0.f;
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2) {
float kf[4];
e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + jn * 128 + kvh * 64 + d0 + c4), kf);
acc += qv[c4] * kf[0] + qv[c4 + 1] * kf[1];
}
sk[jn] = acc;
}
#pragma unroll
for (int off = 1; off < TPRN; off <<= 1)
#pragma unroll
for (int jn = 0; jn < L; jn++) sk[jn] += __shfl_xor_sync(FULL, sk[jn], off);
float mx = -INFINITY;
#pragma unroll
for (int jn = 0; jn < L; jn++) { sk[jn] = (jn <= j) ? sk[jn] * cs : -INFINITY; mx = fmaxf(mx, sk[jn]); }
float lsum = 0.f, o[DPT];
#pragma unroll
for (int e = 0; e < DPT; e++) o[e] = 0.f;
#pragma unroll
for (int jn = 0; jn < L; jn++) {
const float pp = ex2(sk[jn] - mx);
lsum += pp;
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2) {
float vf[4];
e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + L * 128 + jn * 128 + kvh * 64 + d0 + c4), vf);
o[c4] = fmaf(pp, vf[0], o[c4]); o[c4 + 1] = fmaf(pp, vf[1], o[c4 + 1]);
}
}
if (act) {
#if DNOSUM && L == 1
const float il = DPRE_ON ? ex2(mx) : 1.f;
#else
const float il = 1.f / lsum;
#endif
uint8_t* rec = smem + OFF_RECV + (CL * ROWS_OWN + lr) * REC;
#pragma unroll
for (int c4 = 0; c4 < DPT; c4 += 2)
*(uint32_t*)(rec + 2 * (d0 + c4)) = DPRE_ON ? bf2u(o[c4] * il, o[c4 + 1] * il) : h2u(o[c4] * il, o[c4 + 1] * il);
if (sub == 0) *(float4*)(rec + 128) = make_float4(mx, lsum, 0.f, 0.f);
}
}
}
#endif
#if L == 1
#if KFIRST_ON
asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#else
asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
__syncthreads();
#endif
STAMP(4, 0.f);
#if L == 1
#if XMATH
for (int i = tid; i < R * 9; i += NT) *(uint4*)(smem + OFF_STG + 16 * i) = make_uint4(0u, 0u, 0u, 0u);
#else
#if DMATH == 3
{
const int h = w >> 2, wi = w & 3;
const uint32_t kbase = smem_u32(smem + OFF_K), vbase = smem_u32(smem + OFF_V), qbase = smem_u32(smem + OFF_Q);
uint32_t bq[4][2];
#pragma unroll
for (int ks = 0; ks < 4; ks++)
cvt4h(lds32(qbase + g * 128 + (((4 * h + ks) ^ g) << 4) + 4 * t), bq[ks][0], bq[ks][1]);
float sc[2][4];
#pragma unroll
for (int mt = 0; mt < 2; mt++) {
uint32_t ak[4][4];
#pragma unroll
for (int kp = 0; kp < 2; kp++) {
const int j = lane >> 3, tok = 32 * wi + 16 * mt + 8 * (j & 1) + (lane & 7), chunk = 4 * h + 2 * kp + (j >> 1);
uint32_t r0, r1, r2, r3;
ldsm_x4(kbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
cvt4h(r0, ak[2 * kp][0], ak[2 * kp][2]);
cvt4h(r1, ak[2 * kp][1], ak[2 * kp][3]);
cvt4h(r2, ak[2 * kp + 1][0], ak[2 * kp + 1][2]);
cvt4h(r3, ak[2 * kp + 1][1], ak[2 * kp + 1][3]);
}
sc[mt][0] = sc[mt][1] = sc[mt][2] = sc[mt][3] = 0.f;
#pragma unroll
for (int ks = 0; ks < 4; ks++) hmma16816(sc[mt], ak[ks], bq[ks][0], bq[ks][1]);
}
STAMP(8, sc[0][0] + sc[1][3]);
if (t0 + SPAN > seq) {
#pragma unroll
for (int mt = 0; mt < 2; mt++) {
const int p = t0 + 32 * wi + 16 * mt + g;
if (p >= seq) { sc[mt][0] = -INFINITY; sc[mt][1] = -INFINITY; }
if (p + 8 >= seq) { sc[mt][2] = -INFINITY; sc[mt][3] = -INFINITY; }
}
}
float mw[2];
#pragma unroll
for (int e = 0; e < 2; e++) {
float x = fmaxf(fmaxf(sc[0][e], sc[0][2 + e]), fmaxf(sc[1][e], sc[1][2 + e]));
x = fmaxf(x, __shfl_xor_sync(FULL, x, 4)); x = fmaxf(x, __shfl_xor_sync(FULL, x, 8));
x = fmaxf(x, __shfl_xor_sync(FULL, x, 16));
mw[e] = x * cs;
}
uint32_t bp[2][2];
#pragma unroll
for (int mt = 0; mt < 2; mt++) {
float pv[4];
#pragma unroll
for (int q = 0; q < 4; q++) {
const float mu = mw[q & 1] == -INFINITY ? 0.f : mw[q & 1];
pv[q] = ex2(fmaf(sc[mt][q], cs, 8.f - mu));
}
bp[mt][0] = movt(f2h2lh(pv[0], pv[1]));
bp[mt][1] = movt(f2h2lh(pv[2], pv[3]));
}
STAMP(9, mw[0] + mw[1]);
{
uint8_t* hx = smem + OFF_HX;
*(uint4*)(hx + ((h * 4 + wi) * 32 + lane) * 16) = make_uint4(bp[0][0], bp[0][1], bp[1][0], bp[1][1]);
if (g == 0) { float* mx = (float*)(hx + 4096) + (h * 4 + wi) * 8; mx[2 * t] = mw[0]; mx[2 * t + 1] = mw[1]; }
}
DSYNC(h);
float mws[4][2];
float acc[4][4];
#pragma unroll
for (int s4 = 0; s4 < 4; s4++) {
const uint4 pb = *(const uint4*)(smem + OFF_HX + ((h * 4 + s4) * 32 + lane) * 16);
const float* mx = (const float*)(smem + OFF_HX + 4096) + (h * 4 + s4) * 8;
mws[s4][0] = mx[2 * t]; mws[s4][1] = mx[2 * t + 1];
uint32_t av[2][4];
{
const int j = lane >> 3, tok = 32 * s4 + 8 * j + (lane & 7), chunk = 4 * h + wi;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
cvt4h(prmt(r0, r1, 0x6420), av[0][0], av[0][2]);
cvt4h(prmt(r0, r1, 0x7531), av[0][1], av[0][3]);
cvt4h(prmt(r2, r3, 0x6420), av[1][0], av[1][2]);
cvt4h(prmt(r2, r3, 0x7531), av[1][1], av[1][3]);
}
acc[s4][0] = acc[s4][1] = acc[s4][2] = acc[s4][3] = 0.f;
hmma16816(acc[s4], av[0], pb.x, pb.y);
hmma16816(acc[s4], av[1], pb.z, pb.w);
}
float mh[2], o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int e = 0; e < 2; e++) mh[e] = fmaxf(fmaxf(mws[0][e], mws[1][e]), fmaxf(mws[2][e], mws[3][e]));
#pragma unroll
for (int s4 = 0; s4 < 4; s4++) {
#pragma unroll
for (int e = 0; e < 2; e++) {
const float Mu = mh[e] == -INFINITY ? 0.f : mh[e];
const float c = ex2(mws[s4][e] - Mu);
o[e] = fmaf(c, acc[s4][e], o[e]);
o[2 + e] = fmaf(c, acc[s4][2 + e], o[2 + e]);
}
}
STAMP(5, o[0]);
#pragma unroll
for (int e = 0; e < 2; e++) {
const int j = 2 * t + e;
#if DPRE_ON
const float il = mh[e] == -INFINITY ? 0.f : ex2(mh[e] - 8.f);
#else
const float il = 1.f / 256.f;
#endif
uint8_t* rec = smem + OFF_STG + (8 * h + j) * REC;
*(uint32_t*)(rec + 2 * (16 * wi + 2 * g)) = DPRE_ON ? bf2u(o[e] * il, o[2 + e] * il) : h2u(o[e] * il, o[2 + e] * il);
if (wi == 0 && g == 0) *(float4*)(rec + 128) = make_float4(mh[e], 0.f, 0.f, 0.f);
}
#if DPUSH_ON
DSYNC(h);
{
const uint32_t recv = smem_u32(smem + OFF_RECV), wtid = tid & 127;
if (wtid < 72) {
const int r = 8 * h + wtid / 9, c = wtid % 9;
const uint4 v = *(const uint4*)(smem + OFF_STG + r * REC + 16 * c);
const uint32_t dst = mapa(recv + rank * REC + 16 * c, r);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];"
:: "r"(dst), "r"(mapa(bar, r)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
}
#endif
}
#elif DMATH == 2
{
const int h = w >> 2, wi = w & 3;
const bool real = (wi == h);
float s[64];
const uint32_t qa = smem_u32(smem + OFF_Q) + 64 * h, ka = smem_u32(smem + OFF_K) + 64 * h;
wg_fence();
wgmma_m64n128k32_ss(s, desc_sw128(qa), desc_sw128(ka), 0);
wgmma_m64n128k32_ss(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
wg_commit();
const uint32_t vt = smem_u32(smem + OFF_VT) + h * 8192;
transpose_v_wgn(smem_u32(smem + OFF_V), vt, h, wi, lane);
fence_async_smem();
wg_wait<0>();
fence_regs64(s);
STAMP(8, s[0] + s[63]);
uint32_t pa[16];
float mrow = -INFINITY, lrow = 0.f;
if (real) {
if (t0 + SPAN > seq) {
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
const int p0 = t0 + 8 * jb + 2 * t;
if (p0 >= seq) s[4 * jb] = -INFINITY;
if (p0 + 1 >= seq) s[4 * jb + 1] = -INFINITY;
}
}
float xa[4];
#pragma unroll
for (int q = 0; q < 4; q++) xa[q] = fmaxf(s[4 * q], s[4 * q + 1]);
#pragma unroll
for (int jb = 4; jb < 16; jb++) xa[jb & 3] = fmaxf(xa[jb & 3], fmaxf(s[4 * jb], s[4 * jb + 1]));
float x = fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]));
x = quad_max(x);
mrow = x * cs;
const float mu = mrow == -INFINITY ? 0.f : mrow, bb = 8.f - mu;
float la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
s[4 * jb] = ex2(fmaf(s[4 * jb], cs, bb));
s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, bb));
s[4 * jb + 2] = 0.f; s[4 * jb + 3] = 0.f;
#if !DNOSUM
la[jb & 3] += s[4 * jb] + s[4 * jb + 1];
#endif
}
#if !DNOSUM
lrow = quad_sum((la[0] + la[1]) + (la[2] + la[3]));
#endif
pack_pn(s, pa);
} else {
#pragma unroll
for (int k = 0; k < 16; k++) pa[k] = 0u;
}
STAMP(9, mrow);
DSYNC(h);
float o[32];
wg_fence();
#pragma unroll
for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(o, pa + 4 * kb, desc_sw128(vt + 32 * kb), kb > 0);
wg_commit();
wg_wait<0>();
fence_regs32(o);
fence_uregs16(pa);
STAMP(5, o[0]);
if (real) {
#if DNOSUM
const float il = 1.f / 256.f;
#else
const float il = lrow > 0.f ? 1.f / lrow : 0.f;
#endif
uint8_t* rec = smem + OFF_STG + (8 * h + g) * REC;
#pragma unroll
for (int nb = 0; nb < 8; nb++) *(uint32_t*)(rec + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * il, o[4 * nb + 1] * il);
#if DNOSUM
if (t == 0) *(float4*)(rec + 128) = make_float4(mrow, 0.f, 0.f, 0.f);
#else
if (t == 0) *(float4*)(rec + 128) = make_float4(mrow, lrow * (1.f / 256.f), 0.f, 0.f);
#endif
}
}
#else
{
const int h = w >> 2, wi = w & 3;
float st[NH64][4];
#if WSPLIT
float st2[NH64][4];
#pragma unroll
for (int th = 0; th < NH64; th++) st2[th][0] = st2[th][1] = st2[th][2] = st2[th][3] = 0.f;
#endif
wg_fence();
#pragma unroll
for (int th = 0; th < NH64; th++) {
const uint32_t ka = smem_u32(smem + OFF_K) + th * 8192 + 64 * h;
const uint32_t qa = smem_u32(smem + OFF_Q) + 64 * h;
#if WSPLIT
wgmma_m64n8k32_ss(st[th], desc_sw128(ka), desc_sw128(qa), 0);
wgmma_m64n8k32_ss(st2[th], desc_sw128(ka + 32), desc_sw128(qa + 32), 0);
#else
wgmma_m64n8k32_ss(st[th], desc_sw128(ka), desc_sw128(qa), 0);
wgmma_m64n8k32_ss(st[th], desc_sw128(ka + 32), desc_sw128(qa + 32), 1);
#endif
}
wg_commit();
uint32_t va[SPAN / 32][4];
#define LOAD_VA() do { \
_Pragma("unroll") for (int kb = 0; kb < SPAN / 32; kb++) { \
const int tok = WMAX_ON ? 16 * kb + 8 * ((lane >> 3) & 1) + 64 * (lane >> 4) + (lane & 7) : 32 * kb + 8 * (lane >> 3) + (lane & 7); \
const int ci = 4 * h + wi; \
uint32_t r0, r1, r2, r3; \
ldsm_x4_t(smem_u32(smem + OFF_V) + tok * 128 + ((ci ^ (tok & 7)) << 4), r0, r1, r2, r3); \
va[kb][0] = prmt(r0, r1, 0x6420); va[kb][1] = prmt(r0, r1, 0x7531); \
va[kb][2] = prmt(r2, r3, 0x6420); va[kb][3] = prmt(r2, r3, 0x7531); \
} } while (0)
#if !KFIRST_ON
#pragma unroll
for (int kb = 0; kb < SPAN / 32; kb++) {
const int tok = WMAX_ON ? 16 * kb + 8 * ((lane >> 3) & 1) + 64 * (lane >> 4) + (lane & 7) : 32 * kb + 8 * (lane >> 3) + (lane & 7);
const int ci = 4 * h + wi;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(smem_u32(smem + OFF_V) + tok * 128 + ((ci ^ (tok & 7)) << 4), r0, r1, r2, r3);
va[kb][0] = prmt(r0, r1, 0x6420); va[kb][1] = prmt(r0, r1, 0x7531);
va[kb][2] = prmt(r2, r3, 0x6420); va[kb][3] = prmt(r2, r3, 0x7531);
}
#endif
wg_wait<0>();
#pragma unroll
for (int th = 0; th < NH64; th++) fence_regs4(st[th]);
#if WSPLIT
#pragma unroll
for (int th = 0; th < NH64; th++) {
fence_regs4(st2[th]);
#pragma unroll
for (int e = 0; e < 4; e++) st[th][e] += st2[th][e];
}
#endif
STAMP(8, st[0][0] + st[NH64 - 1][3]);
if (t0 + SPAN > seq) {
#pragma unroll
for (int th = 0; th < NH64; th++) {
const int p = t0 + 64 * th + 16 * wi + g;
if (p >= seq) { st[th][0] = -INFINITY; st[th][1] = -INFINITY; }
if (p + 8 >= seq) { st[th][2] = -INFINITY; st[th][3] = -INFINITY; }
}
}
float* rmax = (float*)(smem + OFF_RED);
float* rsum = rmax + NW * 8;
float mh[2];
#pragma unroll
for (int e = 0; e < 2; e++) {
float x = -INFINITY;
#pragma unroll
for (int th = 0; th < NH64; th++) x = fmaxf(x, fmaxf(st[th][e], st[th][2 + e]));
x = fmaxf(x, __shfl_xor_sync(FULL, x, 4)); x = fmaxf(x, __shfl_xor_sync(FULL, x, 8));
x = fmaxf(x, __shfl_xor_sync(FULL, x, 16));
mh[e] = x;
}
if (g == 0) { rmax[w * 8 + 2 * t] = mh[0]; rmax[w * 8 + 2 * t + 1] = mh[1]; }
#if WMAX_ON
mh[0] *= cs; mh[1] *= cs;
#else
DSYNC(h);
#pragma unroll
for (int e = 0; e < 2; e++) {
float x = rmax[(4 * h) * 8 + 2 * t + e];
#pragma unroll
for (int ww = 1; ww < 4; ww++) x = fmaxf(x, rmax[(4 * h + ww) * 8 + 2 * t + e]);
mh[e] = x * cs;
}
#endif
STAMP(9, mh[0] + mh[1]);
float lh[2] = {0.f, 0.f};
#pragma unroll
for (int th = 0; th < NH64; th++)
#pragma unroll
for (int e = 0; e < 4; e++) {
const int j = 2 * t + (e & 1);
const float mu = mh[e & 1] == -INFINITY ? 0.f : mh[e & 1];
const float p = ex2(fmaf(st[th][e], cs, 8.f - mu));
#if !DNOSUM
lh[e & 1] += p;
#endif
#if WMAX_ON
const int slot = 32 * wi + slot_of(16 * th + g + 8 * (e >> 1));
const uint32_t pb = smem_u32(smem + OFF_P) + h * NTILE * 1024;
#else
const int tok = 64 * th + 16 * wi + g + 8 * (e >> 1);
const int kt = tok >> 7, tl = tok & 127;
const int slot = (tl & ~31) | slot_of(tl & 31);
const uint32_t pb = smem_u32(smem + OFF_P) + (h * NTILE + kt) * 1024;
#endif
sts8(pb + j * 128 + ((((slot >> 4) ^ (j & 7)) << 4) | (slot & 15)), pack_e4m3x2(p, 0.f) & 0xffu);
}
#if !DNOSUM
#pragma unroll
for (int e = 0; e < 2; e++) {
float x = lh[e];
x += __shfl_xor_sync(FULL, x, 4); x += __shfl_xor_sync(FULL, x, 8); x += __shfl_xor_sync(FULL, x, 16);
if (g == 0) rsum[w * 8 + 2 * t + e] = x;
}
#endif
#if KFIRST_ON
asm volatile("cp.async.wait_group 0;\n" ::: "memory");
fence_async_smem();
__syncthreads();
LOAD_VA();
#else
fence_async_smem();
DSYNC(h);
#endif
float lsum[2];
#if DNOSUM
lsum[0] = lsum[1] = 256.f;
#else
#pragma unroll
for (int e = 0; e < 2; e++) {
float x = 0.f;
#pragma unroll
for (int ww = 0; ww < 4; ww++) x += rsum[(4 * h + ww) * 8 + 2 * t + e];
lsum[e] = x;
}
#endif
STAMP(10, lsum[0] + lsum[1]);
float o[4] = {0.f, 0.f, 0.f, 0.f};
#if WMAX_ON
{
float o4[4][4];
wg_fence();
#pragma unroll
for (int kb = 0; kb < 4; kb++)
wgmma_m64n8k32_rs_z(o4[kb], va[kb], desc_sw128(smem_u32(smem + OFF_P) + h * NTILE * 1024 + 32 * kb));
wg_commit();
float c4[4][2];
#pragma unroll
for (int e = 0; e < 2; e++) {
float m4[4], M = -INFINITY;
#pragma unroll
for (int kb = 0; kb < 4; kb++) { m4[kb] = rmax[(4 * h + kb) * 8 + 2 * t + e] * cs; M = fmaxf(M, m4[kb]); }
const float Mu = M == -INFINITY ? 0.f : M;
#pragma unroll
for (int kb = 0; kb < 4; kb++) c4[kb][e] = ex2(m4[kb] - Mu);
mh[e] = M;
}
wg_wait<0>();
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
fence_regs4(o4[kb]);
#pragma unroll
for (int e = 0; e < 4; e++) o[e] = fmaf(c4[kb][e & 1], o4[kb][e], o[e]);
}
}
#elif WSPLIT
float ok4[SPAN / 32][4];
#pragma unroll
for (int kb = 0; kb < SPAN / 32; kb++) ok4[kb][0] = ok4[kb][1] = ok4[kb][2] = ok4[kb][3] = 0.f;
wg_fence();
#pragma unroll
for (int kb = 0; kb < SPAN / 32; kb++) {
const uint32_t pb = smem_u32(smem + OFF_P) + (h * NTILE + (kb >> 2)) * 1024 + 32 * (kb & 3);
wgmma_m64n8k32_rs(ok4[kb], va[kb], desc_sw128(pb), 0);
}
wg_commit();
wg_wait<0>();
#pragma unroll
for (int kb = 0; kb < SPAN / 32; kb++) {
fence_regs4(ok4[kb]);
#pragma unroll
for (int e = 0; e < 4; e++) o[e] += ok4[kb][e];
}
#else
wg_fence();
#pragma unroll
for (int kb = 0; kb < SPAN / 32; kb++) {
const uint32_t pb = smem_u32(smem + OFF_P) + (h * NTILE + (kb >> 2)) * 1024 + 32 * (kb & 3);
wgmma_m64n8k32_rs(o, va[kb], desc_sw128(pb), kb > 0);
}
wg_commit();
wg_wait<0>();
fence_regs4(o);
#endif
STAMP(5, o[0]);
#pragma unroll
for (int e = 0; e < 2; e++) {
const int j = 2 * t + e;
#if DPRE_ON
const float il = mh[e] == -INFINITY ? 0.f : ex2(mh[e] - 8.f);
#elif DNOSUM
const float il = 1.f / 256.f;
#else
const float il = lsum[e] > 0.f ? 1.f / lsum[e] : 0.f;
#endif
uint8_t* rec = smem + OFF_STG + (8 * h + j) * REC;
*(uint32_t*)(rec + 2 * (16 * wi + 2 * g)) = DPRE_ON ? bf2u(o[e] * il, o[2 + e] * il) : h2u(o[e] * il, o[2 + e] * il);
if (wi == 0 && g == 0) *(float4*)(rec + 128) = make_float4(mh[e], lsum[e] * (1.f / 256.f), 0.f, 0.f);
}
#if DPUSH_ON
#if !SHQ_ON
cl_wait();
#endif
DSYNC(h);
{
const uint32_t recv = smem_u32(smem + OFF_RECV), wtid = tid & 127;
if (wtid < 72) {
const int r = 8 * h + wtid / 9, c = wtid % 9;
const uint4 v = *(const uint4*)(smem + OFF_STG + r * REC + 16 * c);
const uint32_t dst = mapa(recv + rank * REC + 16 * c, r);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];"
:: "r"(dst), "r"(mapa(bar, r)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
}
#endif
}
#endif
#endif
#else
#if TSPL
{
const int wg = w >> 2, wi = w & 3;
const uint32_t qa = smem_u32(smem + OFF_Q);
const int j0 = 2 * wi, j1 = 2 * wi + 1;
const int lim0 = seq + j0 - (WIN - 1), lim1 = seq + j1 - (WIN - 1);
Tr tr;
tr.init64(lane);
float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
float o[32];
#pragma unroll
for (int e = 0; e < 32; e++) o[e] = 0.f;
constexpr int NK = NTILE / 2;
#pragma unroll 1
for (int k = 0; k < NK; k++) {
const int tile = 2 * k + wg;
if (k + PD < NK) {
int rq = rv[0];
#pragma unroll
for (int i = 1; i < RPL; i++) if (i == k + PD) rq = rv[i];
issue_q(k + PD, rq);
}
switch (min(NK - 1 - k, PD)) {
case 0: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
case 1: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
case 2: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
default: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
}
fence_async_smem();
named_sync(1 + wg, 128);
float s[64];
const uint32_t ka = smem_u32(smem + OFF_K) + tile * TILEB;
wg_fence();
wgmma_m64n128k32_ss(s, desc_kv(qa), desc_kv(ka), 0);
wgmma_m64n128k32_ss(s, desc_kv(qa + 32), desc_kv(ka + 32), 1);
wg_commit();
const uint32_t vtb = smem_u32(smem + OFF_VT) + (wg * 2 + (k & 1)) * VT_HEAD;
tr.run_head(smem_u32(smem + OFF_V) + tile * TILEB, vtb, wi);
fence_async_smem();
named_sync(1 + wg, 128);
wg_wait<0>();
fence_regs64(s);
const int pos0 = t0 + 128 * tile;
if (pos0 + 128 > seq || pos0 < seq + (L - 1) - (WIN - 1)) {
#pragma unroll
for (int jb = 0; jb < 16; jb++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int p = pos0 + 8 * jb + 2 * t + e;
if (p >= seq || p < lim0) s[4 * jb + e] = -INFINITY;
if (p >= seq || p < lim1) s[4 * jb + 2 + e] = -INFINITY;
}
}
float xa[4], xb[4];
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
for (int jb = 1; jb < 4; jb++)
#pragma unroll
for (int q = 0; q < 4; q++) {
xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
}
const float x0 = quad_max(fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]))) * cs;
const float x1 = quad_max(fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]))) * cs;
const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
const float al0 = ex2(m0 - u0), al1 = ex2(m1 - u1);
m0 = n0; m1 = n1;
const float b0 = 8.f - u0, b1 = 8.f - u1;
float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], cs, b1));
s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], cs, b1));
ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
}
l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
uint32_t pa[16];
pack_p(s, pa);
float ot[32];
wg_fence();
#pragma unroll
for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(vtb + 32 * kb), kb > 0);
wg_commit();
wg_wait<0>();
fence_regs32(ot);
fence_uregs16(pa);
#pragma unroll
for (int e = 0; e < 32; e += 4) {
o[e] = fmaf(o[e], al0, ot[e]); o[e + 1] = fmaf(o[e + 1], al0, ot[e + 1]);
o[e + 2] = fmaf(o[e + 2], al1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], al1, ot[e + 3]);
}
}
l0 = quad_sum(l0); l1 = quad_sum(l1);
STAMP(5, o[0]);
__syncthreads();
float* xp = (float*)(smem + OFF_X) + (tid & 127) * 36;
if (wg == 1) {
#pragma unroll
for (int e = 0; e < 32; e += 4) *(float4*)(xp + e) = make_float4(o[e], o[e + 1], o[e + 2], o[e + 3]);
*(float4*)(xp + 32) = make_float4(m0, m1, l0, l1);
}
__syncthreads();
if (wg == 0) {
const float4 ml = *(const float4*)(xp + 32);
const float M0 = fmaxf(m0, ml.x), M1 = fmaxf(m1, ml.y);
const float V0 = M0 == -INFINITY ? 0.f : M0, V1 = M1 == -INFINITY ? 0.f : M1;
const float a0 = ex2(m0 - V0), c0 = ex2(ml.x - V0), a1 = ex2(m1 - V1), c1 = ex2(ml.y - V1);
#pragma unroll
for (int e = 0; e < 32; e += 4) {
const float4 x = *(const float4*)(xp + e);
o[e] = o[e] * a0 + x.x * c0; o[e + 1] = o[e + 1] * a0 + x.y * c0;
o[e + 2] = o[e + 2] * a1 + x.z * c1; o[e + 3] = o[e + 3] * a1 + x.w * c1;
}
const float L0 = l0 * a0 + ml.z * c0, L1 = l1 * a1 + ml.w * c1;
const float i0 = L0 > 0.f ? 1.f / L0 : 0.f, i1 = L1 > 0.f ? 1.f / L1 : 0.f;
uint8_t* recA = smem + OFF_STG + (j0 * 8 + g) * REC;
uint8_t* recB = smem + OFF_STG + (j1 * 8 + g) * REC;
#pragma unroll
for (int nb = 0; nb < 8; nb++) {
*(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
*(uint32_t*)(recB + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb + 2] * i1, o[4 * nb + 3] * i1);
}
if (t == 0) {
*(float4*)(recA + 128) = make_float4(M0, L0 * (1.f / 256.f), 0.f, 0.f);
*(float4*)(recB + 128) = make_float4(M1, L1 * (1.f / 256.f), 0.f, 0.f);
}
}
}
#else
{
const int hl = w >> 2, wi = w & 3;
const int kvh = hsel + hl;
const uint32_t qa = smem_u32(smem + OFF_Q) + 64 * kvh * (HG == 2 ? 1 : 0);
const int j0 = 2 * wi, j1 = 2 * wi + 1;
const int lim0 = seq + j0 - (WIN - 1), lim1 = seq + j1 - (WIN - 1);
Tr tr;
if (HG == 2) tr.init(kvh, lane); else tr.init64(lane);
float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
float o[32];
#pragma unroll
for (int k = 0; k < 32; k++) o[k] = 0.f;
#pragma unroll 1
for (int tile = 0; tile < NTILE; tile++) {
switch (NTILE - 1 - tile) {
case 0: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
case 1: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
case 2: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
default: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
}
__syncthreads();
float s[64];
const uint32_t ka = smem_u32(smem + OFF_K) + tile * TILEB + 64 * kvh * (HG == 2 ? 1 : 0);
wg_fence();
wgmma_m64n128k32_ss(s, desc_kv(qa), desc_kv(ka), 0);
wgmma_m64n128k32_ss(s, desc_kv(qa + 32), desc_kv(ka + 32), 1);
wg_commit();
const uint32_t vtb = smem_u32(smem + OFF_VT) + (tile & 1) * HG * VT_HEAD;
tr.run_head(smem_u32(smem + OFF_V) + tile * TILEB, vtb, wi);
fence_async_smem();
VSYNC(hl);
wg_wait<0>();
fence_regs64(s);
const int pos0 = t0 + 128 * tile;
if (pos0 + 128 > seq || pos0 < seq + (L - 1) - (WIN - 1)) {
#pragma unroll
for (int jb = 0; jb < 16; jb++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int p = pos0 + 8 * jb + 2 * t + e;
if (p >= seq || p < lim0) s[4 * jb + e] = -INFINITY;
if (p >= seq || p < lim1) s[4 * jb + 2 + e] = -INFINITY;
}
}
float xa[4], xb[4];
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
for (int jb = 1; jb < 4; jb++)
#pragma unroll
for (int q = 0; q < 4; q++) {
xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
}
const float x0 = quad_max(fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]))) * cs;
const float x1 = quad_max(fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]))) * cs;
const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
const float al0 = ex2(m0 - u0), al1 = ex2(m1 - u1);
m0 = n0; m1 = n1;
const float b0 = 8.f - u0, b1 = 8.f - u1;
float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], cs, b1));
s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], cs, b1));
ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
}
l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
uint32_t pa[16];
pack_p(s, pa);
float ot[32];
wg_fence();
#pragma unroll
for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(vtb + VT_HEAD * kvh * (HG == 2 ? 1 : 0) + 32 * kb), kb > 0);
wg_commit();
wg_wait<0>();
fence_regs32(ot);
fence_uregs16(pa);
#pragma unroll
for (int e = 0; e < 32; e += 4) {
o[e] = fmaf(o[e], al0, ot[e]); o[e + 1] = fmaf(o[e + 1], al0, ot[e + 1]);
o[e + 2] = fmaf(o[e + 2], al1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], al1, ot[e + 3]);
}
}
STAMP(5, o[0]);
__syncthreads();
l0 = quad_sum(l0); l1 = quad_sum(l1);
const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
uint8_t* recA = smem + OFF_STG + (hl * 64 + j0 * 8 + g) * REC;
uint8_t* recB = smem + OFF_STG + (hl * 64 + j1 * 8 + g) * REC;
#pragma unroll
for (int nb = 0; nb < 8; nb++) {
*(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
*(uint32_t*)(recB + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb + 2] * i1, o[4 * nb + 3] * i1);
}
if (t == 0) { *(float4*)(recA + 128) = make_float4(m0, l0 * (1.f / 256.f), 0.f, 0.f); *(float4*)(recB + 128) = make_float4(m1, l1 * (1.f / 256.f), 0.f, 0.f); }
}
#endif
#endif
fence_async_smem();
__syncthreads();
#if ABL == 1
if (tid < 32) a.out[(size_t)b * L * HQ * 64 + rank * 32 + tid] = __float2bfloat16(*(const float*)(smem + OFF_STG + 4 * tid));
return;
#endif
#if GCOMB
{
uint8_t* gw = a.ws + ((size_t)clid * CL + rank) * R * REC;
for (int i = tid; i < R * 9; i += NT) *(uint4*)(gw + 16 * i) = *(const uint4*)(smem + OFF_STG + 16 * i);
__syncthreads();
if (tid == 0) {
int* cp = a.cnt + (31 - __clz(CL)) * 4096 + clid;
__threadfence();
int old;
asm volatile("atom.add.release.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cp) : "memory");
const int target = (old / CL + 1) * CL;
int cur;
do { asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(cur) : "l"(cp) : "memory"); } while (cur - target < 0);
}
__syncthreads();
}
STAMP(6, 0.f);
#else
#if !SHQ_ON && !DPUSH_ON
cl_wait();
#endif
STAMP(6, 0.f);
#endif
#if GCOMB
#elif BULK
if (lane == 0) {
#pragma unroll 1
for (int o = w; o < CL; o += NW)
bulk_s2c(mapa(smem_u32(smem + OFF_RECV) + rank * ROWS_OWN * REC, o),
smem_u32(smem + OFF_STG) + o * ROWS_OWN * REC, ROWS_OWN * REC, mapa(bar, o));
}
#elif DPUSH_ON
#else
{
constexpr int NIT = R * 9;
const uint32_t stg = smem_u32(smem + OFF_STG), recv = smem_u32(smem + OFF_RECV);
for (int i = tid; i < NIT; i += NT) {
const int nw = 0, ii = i;
const int r = ii / 9, c = ii - 9 * (ii / 9);
const int owner = r / ROWS_OWN, lr = r - owner * ROWS_OWN;
const uint4 v = *(const uint4*)(smem + OFF_STG + (nw * R + r) * REC + 16 * c);
const uint32_t dst = mapa(recv + ((nw ? CL : rank) * ROWS_OWN + lr) * REC + 16 * c, owner);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];"
:: "r"(dst), "r"(mapa(bar, owner)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
}
#endif
#pragma unroll
for (int i = 0; i < (ROWS_OWN + NW - 1) / NW; i++) {
const int lr = w + i * NW;
if (lr < ROWS_OWN) {
const int r = rank * ROWS_OWN + lr;
const int hh = r / (8 * L), j = (r / 8) % L, gg = r & 7;
const int head = (hsel + hh) * 8 + gg;
const size_t tokq = (size_t)b * L + j;
#if (FM || (DMERGE && DNOSUM && L == 1) || DPRE_ON) && !GCOMB
const float2 gfm = __bfloat1622float2(*(const __nv_bfloat162*)&graw[i]);
const float g0 = __fdividef(1.f, 1.f + ex2(-gfm.x * 1.4426950408889634f));
const float g1 = __fdividef(1.f, 1.f + ex2(-gfm.y * 1.4426950408889634f));
__nv_bfloat162* const optr = (__nv_bfloat162*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane);
#endif
#if NEWLATE_ON
{
const int kvh = hsel + hh, d0 = 2 * lane, ch = 4 * kvh + (d0 >> 4);
float qv[4], kf[4], vf[4];
e4m3x4_to_f(*(const uint16_t*)(smem + OFF_Q + gg * 128 + ((ch ^ (gg & 7)) << 4) + (d0 & 15)), qv);
e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + kvh * 64 + d0), kf);
e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + 128 + kvh * 64 + d0), vf);
float sk = qv[0] * kf[0] + qv[1] * kf[1];
#pragma unroll
for (int off = 1; off < 32; off <<= 1) sk += __shfl_xor_sync(FULL, sk, off);
const float mx = sk * cs;
const float il = DPRE_ON ? ex2(mx) : 1.f;
uint8_t* rec = smem + OFF_RECV + (CL * ROWS_OWN + lr) * REC;
*(uint32_t*)(rec + 2 * d0) = DPRE_ON ? bf2u(vf[0] * il, vf[1] * il) : h2u(vf[0] * il, vf[1] * il);
if (lane == 0) *(float4*)(rec + 128) = make_float4(mx, 1.f, 0.f, 0.f);
__syncwarp();
}
#endif
#if !GCOMB
mbar_wait_cl(bar, 0);
#endif
if (i == 0) STAMP(12, 0.f);
const uint8_t* recs = smem + OFF_RECV + lr * REC;
#if ABL == 2
*(uint32_t*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane) = *(const uint32_t*)(recs + 4 * lane);
continue;
#endif
#if GCOMB
const uint8_t* grec = a.ws + ((size_t)clid * CL * R + r) * REC;
#define RECP(k) ((k) < CL ? grec + (size_t)(k) * R * REC : recs + (k) * ROWS_OWN * REC)
#define LD2(p, k) ((k) < CL ? __ldcg((const float2*)(p)) : *(const float2*)(p))
#define LDH(p, k) ((k) < CL ? __ldcg((const unsigned int*)(p)) : *(const unsigned int*)(p))
#else
#define RECP(k) (recs + (k) * ROWS_OWN * REC)
#define LD2(p, k) (*(const float2*)(p))
#define LDH(p, k) (*(const unsigned int*)(p))
#endif
#if FM && !GCOMB
{
float mk[NREC];
uint32_t hv[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) {
mk[k] = *(const float*)(recs + k * ROWS_OWN * REC + 128);
hv[k] = *(const uint32_t*)(recs + k * ROWS_OWN * REC + 4 * lane);
}
float2 mlo = make_float2(-INFINITY, 0.f);
if (lane < NREC) mlo = *(const float2*)(recs + lane * ROWS_OWN * REC + 128);
#pragma unroll
for (int st = 1; st < NREC; st <<= 1)
#pragma unroll
for (int k = 0; k + st < NREC; k += 2 * st) mk[k] = fmaxf(mk[k], mk[k + st]);
const float Mu = mk[0] == -INFINITY ? 0.f : mk[0];
float* wsc = (float*)(smem + OFF_WS) + w * 32;
wsc[lane] = lane < NREC ? mlo.y * ex2(mlo.x - Mu) : 0.f;
__syncwarp();
float wk[(NREC + 3) & ~3];
#pragma unroll
for (int q = 0; q < (NREC + 3) / 4; q++) {
const float4 v = *(const float4*)(wsc + 4 * q);
wk[4 * q] = v.x; wk[4 * q + 1] = v.y; wk[4 * q + 2] = v.z; wk[4 * q + 3] = v.w;
}
float oa[4] = {0.f, 0.f, 0.f, 0.f}, ob[4] = {0.f, 0.f, 0.f, 0.f}, la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int k = 0; k < NREC; k++) {
const float2 f = __half22float2(*(const __half2*)&hv[k]);
oa[k & 3] = fmaf(wk[k], f.x, oa[k & 3]);
ob[k & 3] = fmaf(wk[k], f.y, ob[k & 3]);
la[k & 3] += wk[k];
}
const float o0 = (oa[0] + oa[1]) + (oa[2] + oa[3]), o1 = (ob[0] + ob[1]) + (ob[2] + ob[3]);
const float Ls = (la[0] + la[1]) + (la[2] + la[3]);
float S = o0 * o0 + o1 * o1;
#pragma unroll
for (int off = 16; off; off >>= 1) S += __shfl_xor_sync(FULL, S, off);
const float sc = vsc / Ls;
const float f = sc * rsqrtf(S * (sc * sc) * (1.f / 64.f) + a.eps);
*optr = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1);
}
continue;
#endif
#if DPRE_ON && !GCOMB
{
float mt[NREC];
uint32_t hv[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) {
mt[k] = *(const float*)(recs + k * ROWS_OWN * REC + 128);
hv[k] = *(const uint32_t*)(recs + k * ROWS_OWN * REC + 4 * lane);
}
float oa[4] = {0.f, 0.f, 0.f, 0.f}, ob[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int k = 0; k < NREC; k++) {
oa[k & 3] += __uint_as_float(hv[k] << 16);
ob[k & 3] += __uint_as_float(hv[k] & 0xffff0000u);
}
#pragma unroll
for (int st = 1; st < NREC; st <<= 1)
#pragma unroll
for (int k = 0; k + st < NREC; k += 2 * st) mt[k] = fmaxf(mt[k], mt[k + st]);
const float Mu = mt[0] == -INFINITY ? 0.f : mt[0];
const float rsc = ex2(8.f - Mu);
const float o0 = ((oa[0] + oa[1]) + (oa[2] + oa[3])) * rsc, o1 = ((ob[0] + ob[1]) + (ob[2] + ob[3])) * rsc;
float S = o0 * o0 + o1 * o1;
#pragma unroll
for (int off = 16; off; off >>= 1) S += __shfl_xor_sync(FULL, S, off);
const float f = vsc * rsqrtf(S * (vsc * vsc) * (1.f / 64.f) + a.eps);
*optr = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1);
}
continue;
#elif DMERGE && DNOSUM && L == 1 && !GCOMB
{
float mk[NREC];
uint32_t hv[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) {
mk[k] = *(const float*)(recs + k * ROWS_OWN * REC + 128);
hv[k] = *(const uint32_t*)(recs + k * ROWS_OWN * REC + 4 * lane);
}
#if DMERGE == 3
const float mown = lane < NREC ? *(const float*)(recs + lane * ROWS_OWN * REC + 128) : -INFINITY;
#endif
float mt[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) mt[k] = mk[k];
#pragma unroll
for (int st = 1; st < NREC; st <<= 1)
#pragma unroll
for (int k = 0; k + st < NREC; k += 2 * st) mt[k] = fmaxf(mt[k], mt[k + st]);
const float Mu = mt[0] == -INFINITY ? 0.f : mt[0];
#if DMERGE == 3
const float wown = ex2(mown - Mu);
#endif
float oa[4] = {0.f, 0.f, 0.f, 0.f}, ob[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int k = 0; k < NREC; k++) {
#if DMERGE == 3
const float wkk = __shfl_sync(FULL, wown, k);
#else
const float wkk = ex2(mk[k] - Mu);
#endif
const float2 f = __half22float2(*(const __half2*)&hv[k]);
oa[k & 3] = fmaf(wkk, f.x, oa[k & 3]);
ob[k & 3] = fmaf(wkk, f.y, ob[k & 3]);
}
const float o0 = (oa[0] + oa[1]) + (oa[2] + oa[3]), o1 = (ob[0] + ob[1]) + (ob[2] + ob[3]);
float S = o0 * o0 + o1 * o1;
#pragma unroll
for (int off = 16; off; off >>= 1) S += __shfl_xor_sync(FULL, S, off);
const float f = vsc * rsqrtf(S * (vsc * vsc) * (1.f / 64.f) + a.eps);
*optr = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1);
}
continue;
#endif
float mk[NREC], lk[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) { const float2 ml = LD2(RECP(k) + 128, k); mk[k] = ml.x; lk[k] = ml.y; }
float M = mk[0];
#pragma unroll
for (int k = 1; k < NREC; k++) M = fmaxf(M, mk[k]);
const float Mu = M == -INFINITY ? 0.f : M;
float Ls = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
for (int k = 0; k < NREC; k++) {
#if DNOSUM && L == 1
const float wkk = ex2(mk[k] - Mu);
#else
const float wkk = lk[k] * ex2(mk[k] - Mu);
#endif
Ls += wkk;
const unsigned int hv = LDH(RECP(k) + 4 * lane, k);
const float2 f = __half22float2(*(const __half2*)&hv);
o0 = fmaf(wkk, f.x, o0); o1 = fmaf(wkk, f.y, o1);
}
#if DNOSUM && L == 1
const float sc = vsc;
#else
const float sc = vsc / Ls;
#endif
o0 *= sc; o1 *= sc;
float s2 = o0 * o0 + o1 * o1;
#pragma unroll
for (int off = 16; off; off >>= 1) s2 += __shfl_xor_sync(FULL, s2, off);
const float rs = rsqrtf(s2 * (1.f / 64.f) + a.eps);
const float2 gf = __bfloat1622float2(*(const __nv_bfloat162*)&graw[i]);
const float s0 = __fdividef(1.f, 1.f + ex2(-gf.x * 1.4426950408889634f));
const float s1 = __fdividef(1.f, 1.f + ex2(-gf.y * 1.4426950408889634f));
const __nv_bfloat162 ov = __floats2bfloat162_rn(o0 * rs * s0, o1 * rs * s1);
*(__nv_bfloat162*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane) = ov;
}
}
STAMP(7, 0.f);
#if PDL
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
"""


_ATTNPRE = os.environ.get("D7_ATTNPRE", "1") == "1"
_QKVTRIG0 = os.environ.get("D7_QKVTRIG0", "1") == "1"
_QKVXF = os.environ.get("D7_QKVXF", "1") == "1"
_A4D_TL = os.environ.get("MK2_A4D_TL", "0") == "1"
_A4DTRIG = int(os.environ.get("D7_A4DTRIG", "2"))
_A4D_TS = [0]
def _mk2_suba(src, a, b):
 assert src.count(a) == 1, ("a4d anchor", a[:80])
 return src.replace(a, b)
_A4D_KERNEL = _mk2_suba(_A4D_KERNEL, "#if defined(TIMELINE) && (TIMELINE == 3 || TIMELINE == 4 || TIMELINE == 5)\n",
      "#ifndef TRIG0\n#define TRIG0 0\n#endif\n#if defined(TIMELINE) && (TIMELINE == 3 || TIMELINE == 4 || TIMELINE == 5)\n")
_A4D_KERNEL = _mk2_suba(_A4D_KERNEL, """extern __shared__ __align__(1024) uint8_t smem_raw[];
#if defined(D1PDL) && D1PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif""", """extern __shared__ __align__(1024) uint8_t smem_raw[];
#if defined(TIMELINE) && TIMELINE == 1
if (threadIdx.x == 0) { uint64_t t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); a.ts[(size_t)blockIdx.x * 16 + 13] = t_; }
#endif
#if PDL && TRIG0 == 1
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // MK2 C1: dependents resident at entry
#endif
#if defined(D1PDL) && D1PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif""")
_A4D_KERNEL = _mk2_suba(_A4D_KERNEL, """#if PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
if (qthr) load_q();
load_gate(); load_new();
#endif""", """#if PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
STAMP(14, 0.f);
#if TRIG0 == 2
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // MK2 C1: o-proj after the QKV grid completed
#endif
if (qthr) load_q();
load_gate(); load_new();
#endif""")
_A4D_KERNEL = _mk2_suba(_A4D_KERNEL, """STAMP(7, 0.f);
#if PDL
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif""", """STAMP(7, 0.f);
#if PDL && !TRIG0
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif""")



def _a5_subn(src, a, b, n):
 assert src.count(a) == n, ("a4d anchor", src.count(a), a[:80])
 return src.replace(a, b)
_A4D_KERNEL = _a5_subn(_A4D_KERNEL, "__nv_bfloat16* out; int pt_stride; float qk_scale; float eps; unsigned long long* ts; int seq_guess;\nuint8_t* ws; int* cnt;\n};",
        "__nv_bfloat16* out; int pt_stride; float qk_scale; float eps; unsigned long long* ts; int seq_guess;\nuint8_t* ws; int* cnt;\n"
        "unsigned long long* llatt; const int* llcnt;   // A5 FRONT: LL att units (0: off) + the consumer's call counter\n};", 1)
_A4D_KERNEL = _a5_subn(_A4D_KERNEL, "*optr = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1);\n",
        "{ const __nv_bfloat162 ov_ = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1); *optr = ov_;\n"
        "  if (a.llatt) { const unsigned lt_ = (unsigned)ld_rlx_s32(a.llcnt) + 1u;   // A5 FRONT: LL unit {bf16x2, C + 1}\n"
        "    asm volatile(\"st.relaxed.gpu.global.b64 [%0], %1;\" :: \"l\"(a.llatt + (optr - (__nv_bfloat162*)a.out)),\n"
        "                 \"l\"(((unsigned long long)lt_ << 32) | *(const uint32_t*)&ov_) : \"memory\"); } }\n", 3)
_A4D_KERNEL = _a5_subn(_A4D_KERNEL, "*(__nv_bfloat162*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane) = ov;\n",
        "*(__nv_bfloat162*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane) = ov;\n"
        "if (a.llatt) { const unsigned lt_ = (unsigned)ld_rlx_s32(a.llcnt) + 1u;   // A5 FRONT: LL unit {bf16x2, C + 1}\n"
        "  asm volatile(\"st.relaxed.gpu.global.b64 [%0], %1;\" :: \"l\"(a.llatt + ((tokq * (HQ * 64) + head * 64 + 2 * lane) >> 1)),\n"
        "               \"l\"(((unsigned long long)lt_ << 32) | *(const uint32_t*)&ov) : \"memory\"); }\n", 1)
_A4D_KERNEL = _a5_subn(_A4D_KERNEL, "DEVI uint32_t cluster_rank() {",
        "DEVI int ld_rlx_s32(const int* p) { int v; asm volatile(\"ld.relaxed.gpu.global.b32 %0, [%1];\" : \"=r\"(v) : \"l\"(p) : \"memory\"); return v; }\n"
        "DEVI uint32_t cluster_rank() {", 1)
_A4D_SRC = (_a4rt_HELPERS + _a4rt_wgmma_ss("wgmma_m64n8k32_ss", "m64n8k32", 4) + _a4rt_wgmma_rs("wgmma_m64n8k32_rs", "m64n8k32", 4)
   + _a4rt_fence_regs("fence_regs4", 4) + _A4D_KERNEL)
_A4DKF_A = '#endif\n__syncthreads();\n#endif\nSTAMP(4, 0.f);\n'
assert _A4D_SRC.count(_A4DKF_A) == 1, 'A4D_KFENCE anchor'
_A4D_SRC = _A4D_SRC.replace(_A4DKF_A, '#endif\nfence_async_smem();   // AT2 A4D_KFENCE: cp.async K (generic proxy) -> QK wgmma (async proxy)\n'
       '__syncthreads();\n#endif\nSTAMP(4, 0.f);\n')
_A4D_READY = {}
_AT_A4D32 = 1
_AT_A4D32_OK, _AT_A4D32_K, _AT_A4D32_SMEM = [False], [None], [0]
def _pbuf_at2c8(st=None):
 return []
_AT_C8_PROBE = ("extern \"C\" __global__ void a4dc8_probe(unsigned* o) { extern __shared__ __align__(1024) unsigned char s[];\n"
    "if (threadIdx.x == 0) { unsigned a; asm volatile(\"{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }\" : \"=r\"(a) : \"l\"(s));\n"
    "o[blockIdx.x] = a; s[0] = 1; } }\n")
def _at_a4d32_prepare():
 if not PDL:
  raise RuntimeError('PDL off')
 rec = {}
 def grab(src, name, defines=None, verbose=False, extra_opts=()):
  rec['a'] = (src, dict(defines or {}), tuple(extra_opts))
 real = globals()['_a4rt_build']
 globals()['_a4rt_build'] = grab
 try:
  _a4d_get_kernel(32, 1, True, False, xd={'CL': 8})
 finally:
  globals()['_a4rt_build'] = real
 src, d, eo = rec['a']
 full = (''.join(f'#define {a_} {b_}\n' for a_, b_ in d.items()) + src + '\n__device__ int a4dc8_smem = SMEM_BYTES;\n').encode()
 (prog,) = _a4rt_check(nvrtc.nvrtcCreateProgram(full, b'a4.cu', 0, [], []), 'nvrtcCreateProgram')
 opts = [b'--gpu-architecture=compute_90a', b'-default-device', b'-std=c++17', b'-I' + _a4rt_inc_dir().encode(), b'-DNDEBUG', b'--use_fast_math']
 if int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) != 0:
  raise RuntimeError('SMEM_BYTES probe compile')
 (n,) = _a4rt_check(nvrtc.nvrtcGetPTXSize(prog), 'ptx size')
 ptx = bytearray(n)
 nvrtc.nvrtcGetPTX(prog, ptx)
 import re as _re9
 mm = _re9.search(rb'a4dc8_smem = (\d+)', bytes(ptx))
 if mm is None:
  raise RuntimeError('SMEM_BYTES probe')
 sm = int(mm.group(1))
 pk = _a4rt_build(_AT_C8_PROBE, 'a4dc8_probe', {})
 pb = torch.zeros(4, dtype=torch.int32, device='cuda')
 pk.set_smem(sm)
 pk.launch((4,), (32,), sm, [pb])
 torch.cuda.synchronize()
 if any(int(x) % 1024 for x in pb.tolist()):
  raise RuntimeError(f'dynamic smem base not 1 KB aligned {pb.tolist()}')
 k = _a4d_get_kernel(32, 1, True, False, xd={'CL': 8})
 if _s1cc_clusters(k, 256, sm, 8) < 32:
  raise RuntimeError('fewer than 32 x 8-CTA clusters')
 _a4rt_check(cu.cuFuncSetAttribute(k.fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1), 'non-portable')
 _A4D_NONPORT.add(id(k))
 z = lambda n, t: torch.zeros(n, dtype=t, device='cuda')
 qkv, out, kc, vc = z((32, 2304), torch.bfloat16), z((32, 1, 1024), torch.bfloat16), z(64 * 128, torch.uint8), z(64 * 128, torch.uint8)
 sl, pt, loc, one = torch.ones(32, dtype=torch.int32, device='cuda'), z((32, 1), torch.int32), torch.arange(32, 64, dtype=torch.int64, device='cuda'), torch.ones(1, dtype=torch.float32, device='cuda')
 args = _a4d_Args(qkv.data_ptr(), sl.data_ptr(), pt.data_ptr(), loc.data_ptr(), kc.data_ptr(), vc.data_ptr(), one.data_ptr(), one.data_ptr(),
      _a4d_invf(10000.0, torch.device('cuda')).data_ptr(), out.data_ptr(), 1, 1.0, 1e-5, 0, 0, 0, 0, 0, 0)
 _a4d_launch(k, 32 * 8, 256, sm, args, 8, False)
 torch.cuda.synchronize()
 if not bool(torch.isfinite(out.float()).all()):
  raise RuntimeError('test launch output not finite')
 _AT_A4D32_K[0], _AT_A4D32_SMEM[0], _AT_A4D32_OK[0] = k, sm, True
_A4D_INVF = {}
_AT_LLH_E = 'const float ksc = *a.ksc, vsc = *a.vsc;\n#endif\nSTAMP(0, 0.f);\n'
_AT_LLH_L = 'const unsigned lt_ = (unsigned)ld_rlx_s32(a.llcnt) + 1u;'
_AT_LLH_CNT = (_A4D_SRC.count(_AT_LLH_E), _A4D_SRC.count(_AT_LLH_L))
_A4D_SRC_LLH = _A4D_SRC.replace(_AT_LLH_E, _AT_LLH_E.replace('STAMP(0, 0.f);\n', '')
        + 'const unsigned at2_tag = a.llatt ? (unsigned)ld_rlx_s32(a.llcnt) + 1u : 0u;   // AT2 A4DLLH: LL tag at entry\n'
        + 'STAMP(0, 0.f);\n').replace(_AT_LLH_L, 'const unsigned lt_ = at2_tag;')
_AT_LLH = 1
_AT_LLH_OK, _AT_LLH_BLD = [False], [False]
def _pbuf_at2llh(st=None):
 return []
def _at_llh_prepare():
 if _AT_LLH_CNT != (1, 4):
  raise RuntimeError(f'anchor counts {_AT_LLH_CNT}')
 if not PDL:
  raise RuntimeError('PDL off')
 _AT_LLH_BLD[0] = True
 try:
  _a4d_get_kernel(1, 1, True, True)
 finally:
  _AT_LLH_BLD[0] = False
 _AT_LLH_OK[0] = True
_A4D_NONPORT = set()
def _a4d_extra(B):
 d = {"DNOSUM": 1, "SHQ": 1, "DPRE": 1, "DPUSH": 1}
 if B >= 2:
  d["KFIRST"] = 1
 return d
def _a4d_smem_bytes(fm=0):
 span, nw, R = 128, 8, 16
 tot = 2 * span * 128 + 1024 + 2 * 1024 + nw * 2 * 8 * 4 + 32 * 8 + 2 * 128 + R * 144 + 17 * 1 * 144 + 16 + (nw * 128 if fm else 0)
 return tot + 1024
def _a4d_get_kernel(B, PAGE, pdl, spec, *, xd=None):
 d = dict(L=1, CL=16, HG=2, NT=256, PAGE=PAGE, PDL=int(bool(pdl) and _ATTNPRE), D1PDL=int(bool(pdl) and not _ATTNPRE),
    SPEC=int(bool(spec)), BULK=0, GCOMB=0, QFIRST=1, ABL=0, PD=2,
    TRIG0=((1 if B == 1 else _A4DTRIG) if _ATTNPRE else 0))
 if _A4D_TL:
  d["TIMELINE"] = 1
 if ((_AT_LLH == 1 and _AT_LLH_OK[0]) or _AT_LLH_BLD[0]) and B == 1 and PAGE == 1 and spec and pdl and not globals().get("_CLA", 0):
  d.update(_a4d_extra(B))
  return _a4rt_build(_A4D_SRC_LLH, "a4d_slide", d)
 d.update(_a4d_extra(B))
 if xd:
  d.update(xd)
 return _a4rt_build(_A4D_SRC, "a4d_slide", d)
def _a4d_invf(theta, dev):
 key = (theta, str(dev))
 if key not in _A4D_INVF:
  _A4D_INVF[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
 return _A4D_INVF[key]
def _a4d_eligible(cfg):
 if not (_A4_IMPORT_OK and cfg["window"] == 2048 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16
   and cfg["num_kv_heads"] == 2 and cfg["q_len"] == 1 and 1 <= cfg["batch"] <= 32):
  return False
 B = cfg["batch"]
 key = (tuple(sorted(_a4d_extra(B).items())), B == 1, cfg["page_size"])
 if key not in _A4D_READY:
  ok = True
  try:
   for pdl in (_ATTN_PDL,):
    _a4d_get_kernel(B, cfg["page_size"], pdl, False)
    if B == 1 and cfg["page_size"] == 1:
     _a4d_get_kernel(B, cfg["page_size"], pdl, True)
  except Exception as e:
   print(f"[a4d] NVRTC build/load failed ({str(e).splitlines()[0][:160]!r}); decode sliding uses the A5 path")
   ok = False
  _A4D_READY[key] = ok
 return _A4D_READY[key]
class _a4d_Args(ctypes.Structure):
    _fields_ = [("qkv", ctypes.c_uint64), ("seq", ctypes.c_uint64), ("pt", ctypes.c_uint64), ("loc", ctypes.c_uint64),
                ("kc", ctypes.c_uint64), ("vc", ctypes.c_uint64), ("ksc", ctypes.c_uint64), ("vsc", ctypes.c_uint64),
                ("invf", ctypes.c_uint64), ("out", ctypes.c_uint64), ("pt_stride", ctypes.c_int32),
                ("qk_scale", ctypes.c_float), ("eps", ctypes.c_float), ("ts", ctypes.c_uint64), ("seq_guess", ctypes.c_int32),
                ("ws", ctypes.c_uint64), ("cnt", ctypes.c_uint64), ("llatt", ctypes.c_uint64), ("llcnt", ctypes.c_uint64)]
def _a4d_launch(k, grid, block, smem, args, cluster, pdl):
 k.set_smem(smem)
 if id(k) not in _A4D_NONPORT:
  _a4rt_check(cu.cuFuncSetAttribute(k.fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
     "non-portable cluster")
  _A4D_NONPORT.add(id(k))
 ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(args))
 lc = cu.CUlaunchConfig()
 lc.gridDimX, lc.gridDimY, lc.gridDimZ = grid, 1, 1
 lc.blockDimX, lc.blockDimY, lc.blockDimZ = block, 1, 1
 lc.sharedMemBytes = smem
 lc.hStream = torch.cuda.current_stream().cuda_stream
 attrs = []
 at = cu.CUlaunchAttribute()
 at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
 at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = cluster, 1, 1
 attrs.append(at)
 if pdl:
  at2 = cu.CUlaunchAttribute()
  at2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
  at2.value.programmaticStreamSerializationAllowed = 1
  attrs.append(at2)
 lc.attrs = attrs
 lc.numAttrs = len(attrs)
 _a4rt_check(cu.cuLaunchKernelEx(lc, k.fn, ctypes.addressof(ptrs), 0), "cuLaunchKernelEx")
def _a4d_sliding(data, pdl=False):
 cfg = data["config"]
 B = cfg["batch"]
 pt = data["page_table"]
 spec = B == 1 and cfg["page_size"] == 1
 k = _a4d_get_kernel(B, cfg["page_size"], pdl, spec)
 cl_, smem_c8 = 16, None
 if _AT_A4D32 and _AT_A4D32_OK[0] and B >= 29 and cfg["page_size"] == 1 and pdl and not spec and not globals().get("_CLA", 0):
  k, cl_, smem_c8 = _AT_A4D32_K[0], 8, _AT_A4D32_SMEM[0]
 qkv = data["qkv"]
 dev = qkv.device
 out = torch.empty((B, 1, 16 * 64), dtype=torch.bfloat16, device=dev)
 args = _a4d_Args(qkv.data_ptr(), data["seq_lens"].data_ptr(), pt.data_ptr(), data["cache_loc"].data_ptr(),
      data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
      data["v_scale"].data_ptr(), _a4d_invf(cfg["rope_theta"], dev).data_ptr(), out.data_ptr(),
      pt.stride(0), cfg["sm_scale"] * cfg["qk_scale_factor"] * _a4d_LOG2E, 1e-5,
      _A4D_TS[0] if _A4D_TL else 0, pt.shape[1] - 1, 0, 0,
      data["llatt"].data_ptr() if data.get("llatt") is not None else 0,
      data["llcnt"].data_ptr() if data.get("llatt") is not None else 0)
 _a4d_launch(k, B * cl_, 256, smem_c8 or _a4d_smem_bytes(), args, cl_, pdl)
 return out
_a4d_LOG2E = 1.4426950408889634
_ATTN_PDL = False
def _ie_kf0(data, pdl=False):
 global _ATTN_PDL
 _ATTN_PDL = bool(pdl)
 cfg = data["config"]
 if cfg["q_len"] > 8:
  return _chunked_q(data)
 if _a4_eligible(cfg):
  return _a4_full_attn_a4(data)
 if cfg["q_len"] == 1 and _a4d_eligible(cfg):
  return _a4d_sliding(data, _ATTN_PDL)
 conf = _a5_conf(cfg)
 if conf is not None:
  return _a5_sliding(data, conf, _ATTN_PDL)
 if cfg["q_len"] not in _NATIVE_L:
  return _chunked_q(data)
 if not _fast_ok(cfg):
  return _torch_fallback(data)
 sliding = cfg["window"] == 2048 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] \
  and cfg["num_kv_heads"] % 2 == 0
 if sliding and cfg["q_len"] == 1:
  return _a3_sliding_decode(data)
 return _a1_kernel_fn(data)
_s1d_HELPERS = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t;
typedef unsigned long long uint64_t; typedef long long int64_t; typedef int int32_t;
#define DEVI __device__ __forceinline__
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEVI void mbar_init(uint32_t a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt)); }
DEVI void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
#ifndef WATCHDOG
DEVI void mbar_wait(uint32_t a, uint32_t parity) {
asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
"@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
#else
DEVI uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void mbar_wait(uint32_t a, uint32_t parity) {
uint64_t t0 = gtimer();
for (;;) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(a), "r"(parity) : "memory");
if (ok) return;
if (gtimer() - t0 > 500000000ull) {
printf("WATCHDOG block %d thread %d bar@%u parity %u\n", blockIdx.x, threadIdx.x, a, parity);
__trap();
}
}
}
#endif
DEVI void cp_async_arrive_noinc(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
DEVI void cp_async16(uint32_t dst, const void* src, int src_size) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_size) : "memory");
}
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI void named_sync(int id, int cnt) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(cnt) : "memory"); }
template <int N> DEVI void reg_dealloc() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> DEVI void reg_alloc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma_e4m3_16832(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
"{%0, %1, %2, %3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t pack_e4m3x2(float lo, float hi) {
uint16_t r;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
return (uint32_t)r;
}
DEVI uint32_t pack_e4m3x4(float b0, float b1, float b2, float b3) {
return pack_e4m3x2(b0, b1) | (pack_e4m3x2(b2, b3) << 16);
}
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }
DEVI void bulk_reduce_add_f32(void* gdst, uint32_t ssrc, uint32_t bytes) {
asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n" :: "l"(gdst), "r"(ssrc), "r"(bytes) : "memory");
}
DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
DEVI void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
DEVI void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
DEVI void red_add_v4(float* p, float a, float b, float c, float d) {
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEVI void red_add_v2(float* p, float a, float b) {
asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b) : "memory");
}
DEVI void red_add_f32(float* p, float a) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(a) : "memory"); }
DEVI int atom_add_acqrel(int* p, int v) {
int old; asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory"); return old;
}
DEVI float4 ld_cg_f4(const float* p) {
float4 v; asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
return v;
}
DEVI float ld_cg_f(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p) : "memory"); return v; }
DEVI float e4m3_to_f(uint32_t b) {
__nv_fp8_e4m3 x; x.__x = (__nv_fp8_storage_t)b; return (float)x;
}
__device__ __forceinline__ void wgmma_m64n128k32_ss_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_m64n128k32_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_m64n64k32_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_m64n64k32_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void fence_regs64(float* d) {
asm volatile("" : "+f"(d[0]) :: "memory");
asm volatile("" : "+f"(d[1]) :: "memory");
asm volatile("" : "+f"(d[2]) :: "memory");
asm volatile("" : "+f"(d[3]) :: "memory");
asm volatile("" : "+f"(d[4]) :: "memory");
asm volatile("" : "+f"(d[5]) :: "memory");
asm volatile("" : "+f"(d[6]) :: "memory");
asm volatile("" : "+f"(d[7]) :: "memory");
asm volatile("" : "+f"(d[8]) :: "memory");
asm volatile("" : "+f"(d[9]) :: "memory");
asm volatile("" : "+f"(d[10]) :: "memory");
asm volatile("" : "+f"(d[11]) :: "memory");
asm volatile("" : "+f"(d[12]) :: "memory");
asm volatile("" : "+f"(d[13]) :: "memory");
asm volatile("" : "+f"(d[14]) :: "memory");
asm volatile("" : "+f"(d[15]) :: "memory");
asm volatile("" : "+f"(d[16]) :: "memory");
asm volatile("" : "+f"(d[17]) :: "memory");
asm volatile("" : "+f"(d[18]) :: "memory");
asm volatile("" : "+f"(d[19]) :: "memory");
asm volatile("" : "+f"(d[20]) :: "memory");
asm volatile("" : "+f"(d[21]) :: "memory");
asm volatile("" : "+f"(d[22]) :: "memory");
asm volatile("" : "+f"(d[23]) :: "memory");
asm volatile("" : "+f"(d[24]) :: "memory");
asm volatile("" : "+f"(d[25]) :: "memory");
asm volatile("" : "+f"(d[26]) :: "memory");
asm volatile("" : "+f"(d[27]) :: "memory");
asm volatile("" : "+f"(d[28]) :: "memory");
asm volatile("" : "+f"(d[29]) :: "memory");
asm volatile("" : "+f"(d[30]) :: "memory");
asm volatile("" : "+f"(d[31]) :: "memory");
asm volatile("" : "+f"(d[32]) :: "memory");
asm volatile("" : "+f"(d[33]) :: "memory");
asm volatile("" : "+f"(d[34]) :: "memory");
asm volatile("" : "+f"(d[35]) :: "memory");
asm volatile("" : "+f"(d[36]) :: "memory");
asm volatile("" : "+f"(d[37]) :: "memory");
asm volatile("" : "+f"(d[38]) :: "memory");
asm volatile("" : "+f"(d[39]) :: "memory");
asm volatile("" : "+f"(d[40]) :: "memory");
asm volatile("" : "+f"(d[41]) :: "memory");
asm volatile("" : "+f"(d[42]) :: "memory");
asm volatile("" : "+f"(d[43]) :: "memory");
asm volatile("" : "+f"(d[44]) :: "memory");
asm volatile("" : "+f"(d[45]) :: "memory");
asm volatile("" : "+f"(d[46]) :: "memory");
asm volatile("" : "+f"(d[47]) :: "memory");
asm volatile("" : "+f"(d[48]) :: "memory");
asm volatile("" : "+f"(d[49]) :: "memory");
asm volatile("" : "+f"(d[50]) :: "memory");
asm volatile("" : "+f"(d[51]) :: "memory");
asm volatile("" : "+f"(d[52]) :: "memory");
asm volatile("" : "+f"(d[53]) :: "memory");
asm volatile("" : "+f"(d[54]) :: "memory");
asm volatile("" : "+f"(d[55]) :: "memory");
asm volatile("" : "+f"(d[56]) :: "memory");
asm volatile("" : "+f"(d[57]) :: "memory");
asm volatile("" : "+f"(d[58]) :: "memory");
asm volatile("" : "+f"(d[59]) :: "memory");
asm volatile("" : "+f"(d[60]) :: "memory");
asm volatile("" : "+f"(d[61]) :: "memory");
asm volatile("" : "+f"(d[62]) :: "memory");
asm volatile("" : "+f"(d[63]) :: "memory");
}
__device__ __forceinline__ void fence_regs32(float* d) {
asm volatile("" : "+f"(d[0]) :: "memory");
asm volatile("" : "+f"(d[1]) :: "memory");
asm volatile("" : "+f"(d[2]) :: "memory");
asm volatile("" : "+f"(d[3]) :: "memory");
asm volatile("" : "+f"(d[4]) :: "memory");
asm volatile("" : "+f"(d[5]) :: "memory");
asm volatile("" : "+f"(d[6]) :: "memory");
asm volatile("" : "+f"(d[7]) :: "memory");
asm volatile("" : "+f"(d[8]) :: "memory");
asm volatile("" : "+f"(d[9]) :: "memory");
asm volatile("" : "+f"(d[10]) :: "memory");
asm volatile("" : "+f"(d[11]) :: "memory");
asm volatile("" : "+f"(d[12]) :: "memory");
asm volatile("" : "+f"(d[13]) :: "memory");
asm volatile("" : "+f"(d[14]) :: "memory");
asm volatile("" : "+f"(d[15]) :: "memory");
asm volatile("" : "+f"(d[16]) :: "memory");
asm volatile("" : "+f"(d[17]) :: "memory");
asm volatile("" : "+f"(d[18]) :: "memory");
asm volatile("" : "+f"(d[19]) :: "memory");
asm volatile("" : "+f"(d[20]) :: "memory");
asm volatile("" : "+f"(d[21]) :: "memory");
asm volatile("" : "+f"(d[22]) :: "memory");
asm volatile("" : "+f"(d[23]) :: "memory");
asm volatile("" : "+f"(d[24]) :: "memory");
asm volatile("" : "+f"(d[25]) :: "memory");
asm volatile("" : "+f"(d[26]) :: "memory");
asm volatile("" : "+f"(d[27]) :: "memory");
asm volatile("" : "+f"(d[28]) :: "memory");
asm volatile("" : "+f"(d[29]) :: "memory");
asm volatile("" : "+f"(d[30]) :: "memory");
asm volatile("" : "+f"(d[31]) :: "memory");
}
__device__ __forceinline__ void fence_uregs16(uint32_t* a) {
asm volatile("" : "+r"(a[0]) :: "memory");
asm volatile("" : "+r"(a[1]) :: "memory");
asm volatile("" : "+r"(a[2]) :: "memory");
asm volatile("" : "+r"(a[3]) :: "memory");
asm volatile("" : "+r"(a[4]) :: "memory");
asm volatile("" : "+r"(a[5]) :: "memory");
asm volatile("" : "+r"(a[6]) :: "memory");
asm volatile("" : "+r"(a[7]) :: "memory");
asm volatile("" : "+r"(a[8]) :: "memory");
asm volatile("" : "+r"(a[9]) :: "memory");
asm volatile("" : "+r"(a[10]) :: "memory");
asm volatile("" : "+r"(a[11]) :: "memory");
asm volatile("" : "+r"(a[12]) :: "memory");
asm volatile("" : "+r"(a[13]) :: "memory");
asm volatile("" : "+r"(a[14]) :: "memory");
asm volatile("" : "+r"(a[15]) :: "memory");
}
__device__ __forceinline__ void fence_uregs32(uint32_t* a) {
asm volatile("" : "+r"(a[0]) :: "memory");
asm volatile("" : "+r"(a[1]) :: "memory");
asm volatile("" : "+r"(a[2]) :: "memory");
asm volatile("" : "+r"(a[3]) :: "memory");
asm volatile("" : "+r"(a[4]) :: "memory");
asm volatile("" : "+r"(a[5]) :: "memory");
asm volatile("" : "+r"(a[6]) :: "memory");
asm volatile("" : "+r"(a[7]) :: "memory");
asm volatile("" : "+r"(a[8]) :: "memory");
asm volatile("" : "+r"(a[9]) :: "memory");
asm volatile("" : "+r"(a[10]) :: "memory");
asm volatile("" : "+r"(a[11]) :: "memory");
asm volatile("" : "+r"(a[12]) :: "memory");
asm volatile("" : "+r"(a[13]) :: "memory");
asm volatile("" : "+r"(a[14]) :: "memory");
asm volatile("" : "+r"(a[15]) :: "memory");
asm volatile("" : "+r"(a[16]) :: "memory");
asm volatile("" : "+r"(a[17]) :: "memory");
asm volatile("" : "+r"(a[18]) :: "memory");
asm volatile("" : "+r"(a[19]) :: "memory");
asm volatile("" : "+r"(a[20]) :: "memory");
asm volatile("" : "+r"(a[21]) :: "memory");
asm volatile("" : "+r"(a[22]) :: "memory");
asm volatile("" : "+r"(a[23]) :: "memory");
asm volatile("" : "+r"(a[24]) :: "memory");
asm volatile("" : "+r"(a[25]) :: "memory");
asm volatile("" : "+r"(a[26]) :: "memory");
asm volatile("" : "+r"(a[27]) :: "memory");
asm volatile("" : "+r"(a[28]) :: "memory");
asm volatile("" : "+r"(a[29]) :: "memory");
asm volatile("" : "+r"(a[30]) :: "memory");
asm volatile("" : "+r"(a[31]) :: "memory");
}
"""
_s1d_KERNEL = r"""
#define BN 128
#define HP (HKV / 2)
#define ROWB (HKV * 64)
#define R (8 * L)
#define QKV_STRIDE ((2 * HQ + 2 * HKV) * 64)
#define RAW_BYTES 32768
#define VT_BYTES 16384
#define OFF_RAW 0
#define OFF_VT (OFF_RAW + STAGES * RAW_BYTES)
#if L == 8
#define OFF_Q (OFF_VT + NVT * VT_BYTES)
#else
#define OFF_Q OFF_VT
#endif
#define Q_BYTES 17408
#if L == 8 && VBULK
#define STG_BYTES 33792
#else
#define STG_BYTES 0
#endif
#define OFF_STG (OFF_Q + Q_BYTES)
#define OFF_NEW (OFF_STG + STG_BYTES)
#define OFF_BAR (OFF_NEW + 2048)
#define OFF_FIN (OFF_BAR + 512)
#define OFF_SCHED (OFF_FIN + 256)
#define MAX_SEG 1024
#define SMEM_TOTAL (OFF_SCHED + 16 + 4 * (MAX_SEG + 1))
#define FULLMASK 0xffffffffu
#ifndef BSORT
#define BSORT 0
#endif
#ifndef D1F
#define D1F 0
#endif
#ifndef KCOPY
#define KCOPY 0
#endif
#ifndef FENCEK
#define FENCEK 0
#endif
#ifndef NTFOLD
#define NTFOLD 0
#endif
#ifndef NTPAD
#define NTPAD 0
#endif
#ifndef ETK
#define ETK 0
#endif
#ifndef TSPLIT
#define TSPLIT 0
#endif
#if TSPLIT && !NTFOLD
#error TSPLIT needs NTFOLD (the new-token unit is counted in CTA 0's piece ticket)
#endif
#ifndef PACE
#define PACE 0
#endif
#ifndef KVSPLIT
#define KVSPLIT 0                // L = 1: separate landing barrier for V (B_VLAND): consumers start QK when K has landed
#endif
#ifndef D1NT
#define D1NT 8
#endif
#ifndef DYN
#define DYN 0
#endif
#ifndef DYNSKEL
#define DYNSKEL 0
#endif
#ifndef XARR
#define XARR 0
#endif
#ifndef DYNSTAT
#define DYNSTAT 0
#endif
#ifndef DYNP
#define DYNP 0
#endif
#ifndef FEARLY
#define FEARLY 1
#endif
#ifndef NOATOM
#define NOATOM 0
#endif
#ifndef DYNBASEG
#define DYNBASEG 0
#endif
#ifndef PPH
#define PPH 0
#endif
#ifndef FDEPTH
#define FDEPTH 1
#endif
#ifndef FLATE
#define FLATE 0
#endif
#ifndef FHEAD
#define FHEAD 75
#endif
#ifndef CHA
#define CHA 4
#endif
#ifndef TAIL1
#define TAIL1 2
#endif
#if L == 1 && BSORT == 2


#ifndef NATT
#define NATT 1
#endif
#ifndef SORTCAP
#define SORTCAP 19456
#endif
#define NBMAX 64
#define OFF_SORT ((SMEM_TOTAL + 15) & ~15)
#define OFF_SCNT (OFF_SORT + 2 * SORTCAP)
#define OFF_SMETA (OFF_SCNT + 4 * 256 * 33)
#define SMETA_INTS (160 + 2 * 65)
#define NTHR 384
#define B_SORTED (2 * STAGES + 4 * NVT)
#define B_KEYS (2 * STAGES + 4 * NVT + 1)
#ifndef KWAIT
#define KWAIT 0
#endif
#if STAGES < 4 || 4 * (SORTCAP + 8) > (4 - NATT) * RAW_BYTES
#error "BSORT 2: the staged keys must fit in ring stages NATT..3"
#endif
#elif L == 1 && BSORT
#ifndef NATT
#define NATT 8
#endif
#ifndef SPREF
#define SPREF 1
#endif
#ifndef SDELAY
#define SDELAY 0
#endif
#ifndef SREG
#define SREG 56
#endif
#ifndef SORTCAP
#define SORTCAP 20480
#endif
#define NBMAX 64
#define SCNT_STRIDE 66
#define OFF_SORT ((SMEM_TOTAL + 15) & ~15)
#define OFF_SCNT (OFF_SORT + 2 * SORTCAP)
#define OFF_SMETA (OFF_SCNT + 2 * 128 * SCNT_STRIDE)
#define SMETA_INTS (80 + 2 * 65)
#define NTHR 512
#define B_SORTED (2 * STAGES + 4 * NVT)
#else
#define NTHR 384
#endif
#if COLDNI
#define COLD __device__ __noinline__
#else
#define COLD DEVI
#endif
struct Args {
const __nv_bfloat16* qkv; const int* seq_lens; const int* pt; const long long* loc;
uint8_t* kc; uint8_t* vc; const float* ksc; const float* vsc; __nv_bfloat16* out;
float* acc_o; float* acc_l; int* cnt;
int pt_stride; int nseg; float qk_scale; float eps; int* dbg; int ncopy; float* part_o; float* part_l;
int nbands; int seq_guess;
};
DEVI float* part_o_of(const Args& a, int sl, int h) { return a.part_o + ((size_t)sl * 2 + h) * R * 64; }
DEVI float* part_l_of(const Args& a, int sl, int h) { return a.part_l + ((size_t)sl * 2 + h) * R; }
#if KCOPY > 1
DEVI float* acc_o_of(const Args& a, int slot) { return a.acc_o + ((size_t)(blockIdx.x % KCOPY) * a.nseg * 2 + slot) * R * 64; }
DEVI float* acc_l_of(const Args& a, int slot) { return a.acc_l + ((size_t)(blockIdx.x % KCOPY) * a.nseg * 2 + slot) * R; }
#else
DEVI float* acc_o_of(const Args& a, int slot) { return a.acc_o + ((size_t)(blockIdx.x % a.ncopy) * a.nseg * 2 + slot) * R * 64; }
DEVI float* acc_l_of(const Args& a, int slot) { return a.acc_l + ((size_t)(blockIdx.x % a.ncopy) * a.nseg * 2 + slot) * R; }
#endif
#ifdef TIMELINE
DEVI uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define STAMP(a, h, k) do { if ((threadIdx.x & 127) == 0) ((unsigned long long*)(a).dbg)[(blockIdx.x * 3 + (h)) * 16 + (k)] = gtime(); } while (0)
#else
#define STAMP(a, h, k) do {} while (0)
#endif
#ifdef WATCHDOG
#define PROG(a, v) do { if ((a).dbg) { asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"((a).dbg + blockIdx.x * 12 + (threadIdx.x >> 5)), "r"((int)(v)) : "memory"); } } while (0)
#else
#define PROG(a, v) do {} while (0)
#endif
DEVI int ceil_div(int a, int b) { return (a + b - 1) / b; }
DEVI int seg_tiles(const int* seq_lens, int seg) { return max(1, ceil_div(seq_lens[seg / HP], BN)); }
DEVI uint32_t bar_addr(uint8_t* smem, int idx) { return smem_u32(smem + OFF_BAR + 8 * idx); }
#define B_KFULL(s) (s)
#if L == 8
#define mbar_wait_kf(a_, p_) do { mbar_wait((a_), (p_)); fence_async_smem(); } while (0)
#else
#define mbar_wait_kf(a_, p_) mbar_wait((a_), (p_))
#endif
#define B_EMPTY(s) (STAGES + (s))
#define B_VFULL(v) (2 * STAGES + (v))
#define B_VTEMPTY(v) (2 * STAGES + NVT + (v))
#define B_VTRDY(v, h) (2 * STAGES + 2 * NVT + 2 * (v) + (h))
#define B_VLAND(s) (2 * STAGES + 2 * NVT + (s))
DEVI float warp_quad_max(float x) {
x = fmaxf(x, __shfl_xor_sync(FULLMASK, x, 1));
return fmaxf(x, __shfl_xor_sync(FULLMASK, x, 2));
}
DEVI float quad_sum(float x) {
x += __shfl_xor_sync(FULLMASK, x, 1);
return x + __shfl_xor_sync(FULLMASK, x, 2);
}
DEVI int page_row(const int* pt_b, int tok, int seq) {
int tc = min(tok, max(seq - 1, 0));
#if PAGE == 1
return pt_b[tc];
#else
return pt_b[tc / PAGE] * PAGE + (tc % PAGE);
#endif
}
struct TileIt {
int seg, t, ntl, b, hp, seq;
DEVI void load(const Args& a, const int* seg_start, int s, int t0) {
seg = s; t = t0; ntl = seg_start[s + 1] - seg_start[s]; b = s / HP; hp = s % HP; seq = a.seq_lens[b];
}
DEVI void next(const Args& a, const int* seg_start) {
if (++t == ntl) {
if (seg + 1 < a.nseg) load(a, seg_start, seg + 1, 0);
else { seg++; t = 0; }
}
}
};
DEVI uint32_t lds32(uint32_t addr) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr)); return v; }
DEVI void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }
#if L == 8
struct Tr {
int P[4], S[4];
uint32_t sel0, sel1;
DEVI void init(int h, int lane) {
const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
const int C = (4 * h + (xl >> 2)) ^ (2 * t);
const int lbase = 2 * t * 128 + 4 * (xl & 3);
#pragma unroll
for (int K = 0; K < 4; K++) P[K] = lbase + ((C ^ K) << 4);
#pragma unroll
for (int k = 0; k < 4; k++) {
const int dd = 4 * xl + ((k + rot) & 3);
S[k] = h * 8192 + dd * 128 + 4 * t + ((dd & 7) << 4);
}
const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
}
template <int NTW>
DEVI void run(uint8_t* smem, int sj, int vj, int tw) const {
const uint32_t vraw = smem_u32(smem + OFF_RAW + sj * RAW_BYTES + 16384);
const uint32_t vtb = smem_u32(smem + OFF_VT + vj * VT_BYTES);
uint32_t PP[4], SS[4];
#pragma unroll
for (int K = 0; K < 4; K++) PP[K] = vraw + P[K];
const uint32_t PX0 = (NTW == 4 && (tw >> 1)) ? PP[2] : PP[0], PX1 = (NTW == 4 && (tw >> 1)) ? PP[3] : PP[1];
#pragma unroll
for (int k = 0; k < 4; k++) SS[k] = vtb + S[k];
constexpr int NIT = 32 / NTW;
#pragma unroll
for (int it = 0; it < NIT; it++) {
const int item = NTW == 2 ? it : (it << 1);
const int xh = NTW == 2 ? (item & 1) : (tw >> 1);
const int kb = (item >> 1) & 3, half = item >> 3;
uint32_t r[4];
#pragma unroll
for (int i = 0; i < 4; i++)
r[i] = lds32((NTW == 4 ? ((i & 1) ? PX1 : PX0) : PP[2 * xh + (i & 1)]) + (32 * kb + 16 * half + 8 * (i >> 1) + (i & 1)) * 128);
const uint32_t x0 = prmt(r[0], r[1], sel0), x1 = prmt(r[0], r[1], sel1);
const uint32_t y0 = prmt(r[2], r[3], sel0), y1 = prmt(r[2], r[3], sel1);
const uint32_t q[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
const uint32_t kc16 = (2 * kb + half) << 4;
#pragma unroll
for (int k = 0; k < 4; k++) sts32((SS[k] ^ kc16) + 4096 * xh, q[k]);
}
}
};
DEVI void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
:: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEVI void transpose_v_wg(uint32_t vraw, uint32_t vt, int h, int w, int lane) {
const int m = lane >> 3, rr = lane & 7;
const int tok = 32 * w + 8 * m + rr;
const uint32_t lrow = vraw + tok * 128;
#pragma unroll
for (int c = 0; c < 4; c++) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(lrow + (((4 * h + c) ^ (tok & 7)) << 4), r0, r1, r2, r3);
const int d = 16 * c + 2 * rr + (m & 1);
const int chunk = 2 * w + (m >> 1);
stsm_x4(vt + d * 128 + ((chunk ^ (d & 7)) << 4), prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420),
prmt(r2, r3, 0x7531));
}
}
DEVI void tr_step(uint8_t* smem, const Tr& tr, int j, int w, int lane) {
const int sj = j % STAGES, vj = j % NVT;
mbar_wait(bar_addr(smem, B_KFULL(sj)), (j / STAGES) & 1);
mbar_wait(bar_addr(smem, B_VTEMPTY(vj)), ((j / NVT) & 1) ^ 1);
#if DBGP != 1
#if TRLDSM
{
const uint32_t vraw = smem_u32(smem + OFF_RAW + sj * RAW_BYTES + 16384);
const uint32_t vtb = smem_u32(smem + OFF_VT + vj * VT_BYTES);
transpose_v_wg(vraw, vtb, 0, w, lane);
transpose_v_wg(vraw, vtb + 8192, 1, w, lane);
}
#else
tr.run<4>(smem, sj, vj, w);
#endif
#endif
fence_async_smem();
__syncwarp();
if (lane == 0) {
mbar_arrive(bar_addr(smem, B_VFULL(vj)));
mbar_arrive(bar_addr(smem, B_EMPTY(sj)));
}
}
DEVI void transposer(const Args& a, uint8_t* smem, int n, int tw, int lane) {
Tr tr; tr.init(tw & 1, lane);
for (int j = 0; j < n; j++) {
const int sj = j % STAGES, vj = j % NVT;
mbar_wait(bar_addr(smem, B_KFULL(sj)), (j / STAGES) & 1);
mbar_wait(bar_addr(smem, B_VTEMPTY(vj)), ((j / NVT) & 1) ^ 1);
#if DBGP != 1
tr.run<2>(smem, sj, vj, tw);
#endif
fence_async_smem();
__syncwarp();
if (lane == 0) {
mbar_arrive(bar_addr(smem, B_VFULL(vj)));
mbar_arrive(bar_addr(smem, B_EMPTY(sj)));
}
}
}
#endif
#ifndef GW
#if L == 8
#define GW 2
#else
#define GW 4
#endif
#endif
#define TPW (BN / GW)
#define NTRW (GW == 4 ? 4 : 2)
#define RPL (TPW / 32)
DEVI void gather(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int w, int lane) {
#if PPH
unsigned long long pph_wait = 0; const unsigned long long pph_t0 = clock64();
#endif
TileIt it; it.load(a, seg_start, seg0, t0);
#if L == 8 && GW == 4
Tr tr; tr.init(w & 1, lane);
#endif
int rv[RPL];
#define FETCH()                                                                         \
{                                                                                     \
const int* ptb = a.pt + (size_t)it.b * a.pt_stride;                                 \
_Pragma("unroll") for (int q = 0; q < RPL; q++) {                                   \
const int tok = it.t * BN + TPW * w + 32 * q + lane;                              \
const int row = page_row(ptb, tok, it.seq);                                       \
rv[q] = tok < it.seq ? row : (row | (int)0x80000000);                             \
}                                                                                   \
}
#if L == 1 && FDEPTH > 1
int rq[FDEPTH], hq[FDEPTH];
#pragma unroll
for (int k = 0; k < FDEPTH; k++) {
rq[k] = (int)0x80000000; hq[k] = 0;
if (k < n) { FETCH(); rq[k] = rv[0]; hq[k] = it.hp; it.next(a, seg_start); }
}
const int c = lane & 7;
for (int i = 0; i < n; i++) {
const int s = i % STAGES;
#define cur rq
const int cur_hp = hq[0];
#else
FETCH();
int hp = it.hp;
const int c = lane & 7;
for (int i = 0; i < n; i++) {
const int s = i % STAGES;
int cur[RPL];
#pragma unroll
for (int q = 0; q < RPL; q++) cur[q] = rv[q];
const int cur_hp = hp;
#if XARR == 2
const int cur_seg = it.seg, cur_t = it.t, cur_ntl = it.ntl;
#endif
it.next(a, seg_start);
#if !FLATE
if (i + 1 < n) { FETCH(); hp = it.hp; }
#endif
#endif
PROG(a, 1000 + i * 10);
#if PPH
const unsigned long long ph0 = clock64();
#endif
mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
#if PPH
pph_wait += clock64() - ph0;
#endif
PROG(a, 1001 + i * 10);
const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#pragma unroll
for (int q = 0; q < RPL; q++) {
#pragma unroll
for (int j = 0; j < 8; j++) {
const int tw = 4 * j + (lane >> 3);
const int rr = __shfl_sync(FULLMASK, cur[q], tw);
const int r = TPW * w + 32 * q + tw;
const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + cur_hp * 128 + c * 16;
const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
const int sz = rr >= 0 ? 16 : 0;
cp_async16(kdst + off, a.kc + src, sz);
cp_async16(kdst + 16384 + off, a.vc + src, sz);
}
}
cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
#if L == 1 && KVSPLIT
cp_async_arrive_noinc(bar_addr(smem, B_VLAND(s)));
#endif
#if FLATE && !(L == 1 && FDEPTH > 1)
if (i + 1 < n) { FETCH(); hp = it.hp; }
#endif
#if L == 1 && FDEPTH > 1
#undef cur
#pragma unroll
for (int k = 0; k + 1 < FDEPTH; k++) { rq[k] = rq[k + 1]; hq[k] = hq[k + 1]; }
if (i + FDEPTH < n) { FETCH(); rq[FDEPTH - 1] = rv[0]; hq[FDEPTH - 1] = it.hp; it.next(a, seg_start); }
#endif
#if XARR == 1
if (w == 0 && lane == 0) { *(volatile int*)(smem + OFF_FIN + 8 * s) = it.seg; mbar_arrive(bar_addr(smem, B_KFULL(s))); }
#elif XARR == 2
if (w == 0 && lane == 0) {
const bool ps_ = (i == 0) || (cur_t == 0), pe_ = (i == n - 1) || (cur_t == cur_ntl - 1);
*(volatile int*)(smem + OFF_FIN + 8 * s) = cur_seg;
*(volatile int*)(smem + OFF_FIN + 8 * s + 4) = cur_t | (ps_ ? (1 << 24) : 0) | (pe_ ? (1 << 25) : 0);
mbar_arrive(bar_addr(smem, B_KFULL(s)));
}
#endif
if (i == 0) STAMP(a, 0, 14);
#if L == 8 && GW == 4 && !VTCONS
if (i >= LAG) tr_step(smem, tr, i - LAG, w, lane);
#endif
}
#if XARR == 2
{
const int s = n % STAGES;
mbar_wait(bar_addr(smem, B_EMPTY(s)), ((n / STAGES) & 1) ^ 1);
if (w == 0 && lane == 0) { *(volatile int*)(smem + OFF_FIN + 8 * s) = 0; *(volatile int*)(smem + OFF_FIN + 8 * s + 4) = (1 << 26); }
__syncwarp();
mbar_arrive(bar_addr(smem, B_KFULL(s)));
if (w == 0 && lane == 0) mbar_arrive(bar_addr(smem, B_KFULL(s)));
}
#endif
#if L == 1
STAMP(a, 0, 1);
#endif
#if PPH
if (w == 0 && lane == 0 && a.dbg) { ((unsigned long long*)a.dbg)[blockIdx.x * 4] = pph_wait; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 1] = clock64() - pph_t0; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 2] = n; }
#endif
#if L == 8 && GW == 4 && !VTCONS
for (int j = max(n - LAG, 0); j < n; j++) tr_step(smem, tr, j, w, lane);
#endif
#undef FETCH
}
#if L == 1 && BSORT
DEVI void lds_u16(uint32_t addr, uint32_t& v) { uint16_t x; asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(x) : "r"(addr)); v = x; }
DEVI void sts_u16(uint32_t addr, uint32_t v) { asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(addr), "h"((uint16_t)v) : "memory"); }
DEVI void cnt_inc(uint32_t mycnt, int band) {
asm volatile("red.shared.add.u32 [%0], %1;\n" :: "r"(mycnt + 4 * (band >> 1)), "r"(1u << (16 * (band & 1))) : "memory");
}
DEVI uint32_t cnt_fetch_inc(uint32_t mycnt, int band) {
uint32_t old;
asm volatile("atom.shared.add.u32 %0, [%1], %2;\n" : "=r"(old) : "r"(mycnt + 4 * (band >> 1)), "r"(1u << (16 * (band & 1))) : "memory");
return (old >> (16 * (band & 1))) & 0xffffu;
}
#if BSORT == 1
DEVI void bulk_prefetch_l2(const void* p, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p), "r"(bytes) : "memory");
}
DEVI void sorter(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int tid) {
int* meta = (int*)(smem + OFF_SMETA);
const uint32_t cnt0 = smem_u32(smem + OFF_SCNT);
const uint32_t srt0 = smem_u32(smem + OFF_SORT);
const int nb = a.nbands;
const int w = tid >> 5, lane = tid & 31;
int np = 0, cap = SORTCAP;
int ps0 = 0, pa0 = 0, pe0 = 0, pb0 = 0, ps1 = 0, pa1 = 0, pe1 = 0, pb1 = 0;
{
int seg = seg0, t = t0, i = 0;
while (i < n && seg < a.nseg) {
const int ntl = seg_start[seg + 1] - seg_start[seg];
const int npiece = min(ntl - t, n - i);
const int seq = a.seq_lens[seg / HP];
if (tid == 0 && SPREF) {
const int lo_t = t * BN, hi_t = min((t + npiece) * BN, seq);
if (hi_t > lo_t) {
const int* base = a.pt + (size_t)(seg / HP) * a.pt_stride + lo_t;
const unsigned long long s0 = (unsigned long long)base & ~15ull;
const unsigned long long s1 = ((unsigned long long)(base + (hi_t - lo_t)) + 15ull) & ~15ull;
for (unsigned long long x = s0; x < s1; x += 65536ull)
bulk_prefetch_l2((const void*)x, (uint32_t)min(65536ull, s1 - x));
}
}
if (nb > 0 && nb <= NBMAX && np < 2) {
const int tf = t + max(0, NATT - i);
if (tf < t + npiece) {
const int a0 = tf * BN, e0 = min(min((t + npiece) * BN, seq), a0 + cap);
if (e0 > a0) {
if (np == 0) { ps0 = seg; pa0 = a0; pe0 = e0; pb0 = SORTCAP - cap; }
else { ps1 = seg; pa1 = a0; pe1 = e0; pb1 = SORTCAP - cap; }
cap -= e0 - a0; np++;
}
}
}
i += npiece; seg++; t = 0;
}
}
#if SDELAY
mbar_wait(bar_addr(smem, B_KFULL(0)), 0);
#endif
for (int p = 0; p < np; p++) {
const int pseg_ = p ? ps1 : ps0, pa_ = p ? pa1 : pa0, pe_ = p ? pe1 : pe0, pb_ = p ? pb1 : pb0;
const int K = pe_ - pa_;
const long long gb = (long long)(pseg_ / HP) * a.pt_stride;
const int4* pt4 = (const int4*)a.pt;
const long long q0 = (gb + pa_) >> 2, q1 = (gb + pe_ + 3) >> 2;
const uint32_t mycnt = cnt0 + tid * SCNT_STRIDE * 2;
for (int k = 0; k < nb; k += 2) asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(mycnt + 2 * k), "r"(0u) : "memory");
for (long long qb = q0 + tid; qb < q1; qb += 8 * 128) {
int4 v[8];
#pragma unroll
for (int j = 0; j < 8; j++) {
const long long qq = qb + 128 * j;
v[j] = qq < q1 ? __ldcg(pt4 + qq) : make_int4(-1, -1, -1, -1);
}
#pragma unroll
for (int j = 0; j < 8; j++) {
const int base = (int)(4 * (qb + 128 * j) - gb);
const int rr[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
for (int e = 0; e < 4; e++)
if (base + e >= pa_ && base + e < pe_) cnt_inc(mycnt, rr[e] >> 16);
}
}
named_sync(5, 128);
for (int b = w; b < nb; b += 4) {
uint32_t v[4], sum = 0;
#pragma unroll
for (int j = 0; j < 4; j++) { lds_u16(cnt0 + ((4 * lane + j) * SCNT_STRIDE + b) * 2, v[j]); sum += v[j]; }
uint32_t inc = sum;
#pragma unroll
for (int m = 1; m < 32; m <<= 1) { const uint32_t u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
uint32_t ex = inc - sum;
#pragma unroll
for (int j = 0; j < 4; j++) { sts_u16(cnt0 + ((4 * lane + j) * SCNT_STRIDE + b) * 2, ex); ex += v[j]; }
if (lane == 31) meta[16 + b] = (int)inc;
}
named_sync(5, 128);
if (w == 0) {
const int b0 = 2 * lane;
const int x0 = b0 < nb ? meta[16 + b0] : 0, x1 = b0 + 1 < nb ? meta[16 + b0 + 1] : 0;
int inc = x0 + x1;
#pragma unroll
for (int m = 1; m < 32; m <<= 1) { const int u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
const int ex = inc - x0 - x1;
int* bt = meta + 80 + 65 * p;
if (b0 < nb) bt[b0] = ex;
if (b0 + 1 < nb) bt[b0 + 1] = ex + x0;
if (lane == 0) bt[nb] = K;
}
named_sync(5, 128);
const int* bt = meta + 80 + 65 * p;
const uint32_t sbase = srt0 + 2 * pb_;
for (long long qb = q0 + tid; qb < q1; qb += 8 * 128) {
int4 v[8];
#pragma unroll
for (int j = 0; j < 8; j++) {
const long long qq = qb + 128 * j;
v[j] = qq < q1 ? __ldcg(pt4 + qq) : make_int4(-1, -1, -1, -1);
}
#pragma unroll
for (int j = 0; j < 8; j++) {
const int base = (int)(4 * (qb + 128 * j) - gb);
const int rr[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
for (int e = 0; e < 4; e++) {
if (base + e >= pa_ && base + e < pe_) {
const int band = rr[e] >> 16;
const uint32_t c = cnt_fetch_inc(mycnt, band);
sts_u16(sbase + 2 * (bt[band] + (int)c), (uint32_t)rr[e] & 0xffffu);
}
}
}
}
named_sync(5, 128);
}
if (tid == 0) {
meta[0] = np;
meta[4] = ps0; meta[5] = pa0; meta[6] = pe0; meta[7] = pb0;
meta[8] = ps1; meta[9] = pa1; meta[10] = pe1; meta[11] = pb1;
}
named_sync(5, 128);
STAMP(a, 0, 2);
mbar_arrive(bar_addr(smem, B_SORTED));
}
#endif
#endif
#if L == 1 && BSORT == 2
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void csort(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int ct) {
int* meta = (int*)(smem + OFF_SMETA);
const uint32_t srt0 = smem_u32(smem + OFF_SORT);
const uint32_t cnt0 = smem_u32(smem + OFF_SCNT);
uint32_t* cntw = (uint32_t*)(smem + OFF_SCNT);
const int* kst = (const int*)(smem + OFF_RAW + NATT * RAW_BYTES);
const uint32_t kst0 = smem_u32(smem + OFF_RAW + NATT * RAW_BYTES);
const int nb = a.nbands;
const int gw = ct >> 5, lane = ct & 31;
int np = 0, cap = SORTCAP;
int ps0 = 0, pa0 = 0, pe0 = 0, ps1 = 0, pa1 = 0, pe1 = 0;
if (nb > 0 && nb <= NBMAX) {
int seg = seg0, t = t0, i = 0;
while (i < n && np < 2 && seg < a.nseg) {
const int ntl = seg_start[seg + 1] - seg_start[seg];
const int npiece = min(ntl - t, n - i);
const int seq = a.seq_lens[seg / HP];
const int tf = t + max(0, NATT - i);
if (tf < t + npiece) {
const int a0 = tf * BN, e0 = min(min((t + npiece) * BN, seq), a0 + cap);
if (e0 > a0) {
if (np == 0) { ps0 = seg; pa0 = a0; pe0 = e0; } else { ps1 = seg; pa1 = a0; pe1 = e0; }
cap -= e0 - a0; np++;
}
}
i += npiece; seg++; t = 0;
}
}
const int K0 = np > 0 ? pe0 - pa0 : 0, K1 = np > 1 ? pe1 - pa1 : 0;
const int* g0 = a.pt + (size_t)(ps0 / HP) * a.pt_stride + pa0;
const int* g1 = a.pt + (size_t)(ps1 / HP) * a.pt_stride + pa1;
const int sk0 = (int)(((unsigned long long)g0 & 15ull) >> 2), sk1 = (int)(((unsigned long long)g1 & 15ull) >> 2);
const int n0 = (sk0 + K0 + 3) & ~3, n1 = (sk1 + K1 + 3) & ~3;
const int kofs1 = n0;
const uint32_t kbar = bar_addr(smem, B_KEYS);
if (ct == 0) {
const uint32_t bytes = 4u * (uint32_t)((np > 0 ? n0 : 0) + (np > 1 ? n1 : 0));
mbar_expect_tx(kbar, bytes);
for (int p = 0; p < np; p++) {
const int* gs = (p ? g1 : g0) - (p ? sk1 : sk0);
const int nn = p ? n1 : n0;
const uint32_t dst = kst0 + 4u * (uint32_t)(p ? kofs1 : 0);
for (int o = 0; o < nn; o += 8192) bulk_g2s(dst + 4u * o, gs + o, 4u * (uint32_t)min(8192, nn - o), kbar);
}
}
#pragma unroll
for (int k = 0; k < 33; k++) cntw[ct * 33 + k] = 0u;
mbar_wait(kbar, 0);
#ifdef TIMELINE
if (ct == 0) ((unsigned long long*)a.dbg)[(blockIdx.x * 3 + 1) * 16 + 6] = gtime();
#endif
int* bt_all = meta + 160;
for (int p = 0; p < np; p++) {
const int K = p ? K1 : K0;
const int* kp = kst + (p ? kofs1 + sk1 : sk0);
if (p) {
#pragma unroll
for (int k = 0; k < 33; k++) cntw[ct * 33 + k] = 0u;
}
for (int idx = ct; idx < K; idx += 256) {
const int bd = kp[idx] >> 16;
asm volatile("red.shared.add.u32 [%0], %1;\n" :: "r"(cnt0 + 4 * (ct * 33 + (bd >> 1))), "r"(1u << (16 * (bd & 1))) : "memory");
}
named_sync(6, 256);
for (int bd = gw; bd < nb; bd += 8) {
const int wd = bd >> 1, sh = 16 * (bd & 1);
uint32_t run = 0;
#pragma unroll
for (int r = 0; r < 8; r++) {
const int t = 32 * r + lane;
const uint32_t wv = cntw[t * 33 + wd];
const uint32_t c = (wv >> sh) & 0xffffu;
uint32_t inc = c;
#pragma unroll
for (int m = 1; m < 32; m <<= 1) { const uint32_t u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
const uint32_t ex = run + inc - c;
cntw[t * 33 + wd] = (wv & ~(0xffffu << sh)) | (ex << sh);
run += __shfl_sync(FULLMASK, inc, 31);
}
if (lane == 0) meta[16 + bd] = (int)run;
}
named_sync(6, 256);
int* bt = bt_all + 65 * p;
if (gw == 0) {
const int b0 = 2 * lane;
const int x0 = b0 < nb ? meta[16 + b0] : 0, x1 = b0 + 1 < nb ? meta[16 + b0 + 1] : 0;
int inc = x0 + x1;
#pragma unroll
for (int m = 1; m < 32; m <<= 1) { const int u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
const int ex = inc - x0 - x1;
if (b0 < nb) bt[b0] = ex;
if (b0 + 1 < nb) bt[b0 + 1] = ex + x0;
if (lane == 0) bt[nb] = K;
}
named_sync(6, 256);
const uint32_t sbase = srt0 + 2 * (p ? K0 : 0);
for (int i0 = ct; i0 < K; i0 += 256 * 8) {
uint32_t pos[8];
int kv[8];
#pragma unroll
for (int jj = 0; jj < 8; jj++) {
const int idx = i0 + 256 * jj;
pos[jj] = 0xffffffffu; kv[jj] = 0;
if (idx < K) {
kv[jj] = kp[idx];
const int bd = kv[jj] >> 16;
uint32_t old;
asm volatile("atom.shared.add.u32 %0, [%1], %2;\n" : "=r"(old) : "r"(cnt0 + 4 * (ct * 33 + (bd >> 1))), "r"(1u << (16 * (bd & 1))) : "memory");
pos[jj] = ((old >> (16 * (bd & 1))) & 0xffffu) + (uint32_t)bt[bd];
}
}
#pragma unroll
for (int jj = 0; jj < 8; jj++)
if (pos[jj] != 0xffffffffu) sts_u16(sbase + 2 * pos[jj], (uint32_t)kv[jj] & 0xffffu);
}
named_sync(6, 256);
}
if (ct == 0) {
meta[0] = np;
meta[4] = ps0; meta[5] = pa0; meta[6] = pe0; meta[7] = 0;
meta[8] = ps1; meta[9] = pa1; meta[10] = pe1; meta[11] = K0;
}
named_sync(6, 256);
if (ct == 0) STAMP(a, 0, 2);
mbar_arrive(bar_addr(smem, B_SORTED));
}
#endif
#if L == 1 && BSORT
#if BSORT == 2
#define BT_OFF 160
#else
#define BT_OFF 80
#endif
DEVI void gather_sorted(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int w, int lane) {
TileIt it; it.load(a, seg_start, seg0, t0);
const int* meta = (const int*)(smem + OFF_SMETA);
const uint32_t srt0 = smem_u32(smem + OFF_SORT);
int np = 0, ps0 = -1, pa0 = 0, pe0 = 0, pb0 = 0, ps1 = -1, pa1 = 0, pe1 = 0, pb1 = 0;
int lastp = -1, kb = 0;
int rv;
#define FETCH_NAT()                                                                       \
{                                                                                       \
const int tok = it.t * BN + 32 * w + lane;                                            \
const int row = page_row(a.pt + (size_t)it.b * a.pt_stride, tok, it.seq);             \
rv = tok < it.seq ? row : (row | (int)0x80000000);                                    \
}
#define FETCH_SRT()                                                                       \
{                                                                                       \
const int tok = it.t * BN + 32 * w + lane;                                            \
const int p = (it.seg == ps0) ? 0 : ((it.seg == ps1) ? 1 : -1);                       \
const int pa_ = p == 0 ? pa0 : pa1, pe_ = p == 0 ? pe0 : pe1, pb_ = p == 0 ? pb0 : pb1; \
if (tok >= it.seq) rv = (int)0x80000000;                                              \
else if (p >= 0 && tok >= pa_ && tok < pe_) {                                         \
if (p != lastp) { kb = 0; lastp = p; }                                              \
const int q = tok - pa_;                                                            \
const int* bt = meta + BT_OFF + 65 * p;                                             \
while (bt[kb + 1] <= q) kb++;                                                       \
uint32_t lo16; lds_u16(srt0 + 2 * (pb_ + q), lo16);                                 \
rv = (kb << 16) | (int)lo16;                                                        \
} else FETCH_NAT();                                                                   \
}
#if BSORT == 2
int rn[4] = {(int)0x80000000, (int)0x80000000, (int)0x80000000, (int)0x80000000};
int hn[4] = {0, 0, 0, 0};
{
TileIt itp = it;
#pragma unroll
for (int t = 0; t < 4; t++) {
if (t < NATT && t < n) {
const int tok = itp.t * BN + 32 * w + lane;
const int row = page_row(a.pt + (size_t)itp.b * a.pt_stride, tok, itp.seq);
rn[t] = tok < itp.seq ? row : (row | (int)0x80000000);
hn[t] = itp.hp;
itp.next(a, seg_start);
}
}
}
#if KWAIT
mbar_wait(bar_addr(smem, B_KEYS), 0);
#endif
rv = rn[0];
#else
FETCH_NAT();
#endif
int hp = it.hp;
const int c = lane & 7;
for (int i = 0; i < n; i++) {
const int s = i % STAGES;
#if BSORT == 2
const int cur = i < NATT ? (i == 0 ? rn[0] : i == 1 ? rn[1] : i == 2 ? rn[2] : rn[3]) : rv;
const int cur_hp = i < NATT ? (i == 0 ? hn[0] : i == 1 ? hn[1] : i == 2 ? hn[2] : hn[3]) : hp;
#else
const int cur = rv;
const int cur_hp = hp;
#endif
it.next(a, seg_start);
if (i + 1 < n) {
if (i + 1 == NATT) {
mbar_wait(bar_addr(smem, B_SORTED), 0);
np = meta[0];
if (np > 0) { ps0 = meta[4]; pa0 = meta[5]; pe0 = meta[6]; pb0 = meta[7]; }
if (np > 1) { ps1 = meta[8]; pa1 = meta[9]; pe1 = meta[10]; pb1 = meta[11]; }
}
#if BSORT == 2
if (i + 1 >= NATT) { FETCH_SRT(); }
#else
if (i + 1 >= NATT) FETCH_SRT() else FETCH_NAT();
#endif
hp = it.hp;
}
mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#pragma unroll
for (int j = 0; j < 8; j++) {
const int tw = 4 * j + (lane >> 3);
const int rr = __shfl_sync(FULLMASK, cur, tw);
const int r = 32 * w + tw;
const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + cur_hp * 128 + c * 16;
const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
const int sz = rr >= 0 ? 16 : 0;
cp_async16(kdst + off, a.kc + src, sz);
cp_async16(kdst + 16384 + off, a.vc + src, sz);
}
cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
if (i == 0) STAMP(a, 0, 14);
}
if (n <= NATT) mbar_wait(bar_addr(smem, B_SORTED), 0);
STAMP(a, 0, 1);
#undef FETCH_NAT
#undef FETCH_SRT
}
#endif
DEVI void e4m3x4_to_f(uint32_t w, float* f) {
uint32_t lo, hi;
asm("{.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
float2 x = __half22float2(*(__half2*)&lo), y = __half22float2(*(__half2*)&hi);
f[0] = x.x; f[1] = x.y; f[2] = y.x; f[3] = y.y;
}
DEVI void ld_bf16x8(const __nv_bfloat16* p, float* f) {
uint4 u = *(const uint4*)p;
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
for (int e = 0; e < 4; e++) { float2 x = __bfloat1622float2(p2[e]); f[2 * e] = x.x; f[2 * e + 1] = x.y; }
}
constexpr int TPR = 128 / R;
constexpr int DPT = 64 / TPR;
COLD void newtok_partial(const Args& a, uint8_t* smem, int seg, int h, int tid, float qk2, float ksc, float vsc) {
const int b = seg / HP, hp = seg % HP, kvh = hp * 2 + h;
const int slot = seg * 2 + h;
const int r = tid / TPR, dq = (tid % TPR) * DPT;
const int j = r / 8, g = r % 8;
uint8_t* nk = smem + OFF_NEW + h * 1024;
uint8_t* nv = nk + 512;
float q[DPT];
const __nv_bfloat16* qp = a.qkv + (size_t)(b * L + j) * QKV_STRIDE + (kvh * 8 + g) * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT; k += 8) {
if (DPT >= 8) ld_bf16x8(qp + k, q + k);
}
if (DPT == 4) {
uint2 u = *(const uint2*)qp;
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
float2 x = __bfloat1622float2(p2[0]), y = __bfloat1622float2(p2[1]);
q[0] = x.x; q[1] = x.y; q[2] = y.x; q[3] = y.y;
}
const int jn = tid / 16, d4 = (tid % 16) * 4;
const bool act = jn < L;
const int jc = act ? jn : 0;
const __nv_bfloat16* kp = a.qkv + (size_t)(b * L + jc) * QKV_STRIDE + (HQ + kvh) * 64 + d4;
uint2 ku = *(const uint2*)kp, vu = *(const uint2*)(kp + HKV * 64);
const long long crow = a.loc[b * L + jc];
float kx[4], vx[4];
{
const __nv_bfloat162* k2 = (const __nv_bfloat162*)&ku;
const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vu;
float2 x = __bfloat1622float2(k2[0]), y = __bfloat1622float2(k2[1]);
kx[0] = x.x; kx[1] = x.y; kx[2] = y.x; kx[3] = y.y;
x = __bfloat1622float2(v2[0]); y = __bfloat1622float2(v2[1]);
vx[0] = x.x; vx[1] = x.y; vx[2] = y.x; vx[3] = y.y;
}
float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(FULLMASK, ss, m);
if (act) {
const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
const float ik = 1.f / ksc, iv = 1.f / vsc;
const uint32_t k8 = pack_e4m3x4(kx[0] * inv * ik, kx[1] * inv * ik, kx[2] * inv * ik, kx[3] * inv * ik);
const uint32_t v8 = pack_e4m3x4(vx[0] * iv, vx[1] * iv, vx[2] * iv, vx[3] * iv);
*(uint32_t*)(nk + jn * 64 + d4) = k8;
*(uint32_t*)(nv + jn * 64 + d4) = v8;
*(uint32_t*)(a.kc + crow * ROWB + kvh * 64 + d4) = k8;
*(uint32_t*)(a.vc + crow * ROWB + kvh * 64 + d4) = v8;
}
float qs = 0.f;
#pragma unroll
for (int k = 0; k < DPT; k++) qs += q[k] * q[k];
#pragma unroll
for (int m = 1; m < TPR; m <<= 1) qs += __shfl_xor_sync(FULLMASK, qs, m);
const float qinv = rsqrtf(qs * (1.f / 64.f) + a.eps);
#pragma unroll
for (int k = 0; k < DPT; k += 4) e4m3x4_to_f(pack_e4m3x4(q[k] * qinv, q[k + 1] * qinv, q[k + 2] * qinv, q[k + 3] * qinv), q + k);
named_sync(1 + h, 128);
float o[DPT], l = 0.f;
#pragma unroll
for (int k = 0; k < DPT; k++) o[k] = 0.f;
#pragma unroll
for (int jj = 0; jj < L; jj++) {
float s = 0.f;
#pragma unroll
for (int k = 0; k < DPT; k += 4) {
float kf[4];
e4m3x4_to_f(*(const uint32_t*)(nk + jj * 64 + dq + k), kf);
s += q[k] * kf[0] + q[k + 1] * kf[1] + q[k + 2] * kf[2] + q[k + 3] * kf[3];
}
#pragma unroll
for (int m = 1; m < TPR; m <<= 1) s += __shfl_xor_sync(FULLMASK, s, m);
const float p = (jj <= j) ? ex2(s * qk2 - RREF_C) : 0.f;
l += p;
#pragma unroll
for (int k = 0; k < DPT; k += 4) {
float vf[4];
e4m3x4_to_f(*(const uint32_t*)(nv + jj * 64 + dq + k), vf);
o[k] += p * vf[0]; o[k + 1] += p * vf[1]; o[k + 2] += p * vf[2]; o[k + 3] += p * vf[3];
}
}
#if VPLAIN
float* ao = part_o_of(a, gridDim.x + a.nseg + seg, h) + r * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT; k += 4) *(float4*)(ao + k) = make_float4(o[k], o[k + 1], o[k + 2], o[k + 3]);
if ((tid % TPR) == 0) part_l_of(a, gridDim.x + a.nseg + seg, h)[r] = l;
#else
float* ao = acc_o_of(a, slot) + r * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT; k += 4) red_add_v4(ao + k, o[k], o[k + 1], o[k + 2], o[k + 3]);
if ((tid % TPR) == 0) red_add_f32(acc_l_of(a, slot) + r, l);
#endif
}
struct GatePre { uint32_t s[DPT / 2]; int seg; };
DEVI void gate_sigmoid(const Args& a, int seg, int h, int tid, float* sg) {
const int b = seg / HP, kvh = (seg % HP) * 2 + h;
const int r = tid / TPR, dq = (tid % TPR) * DPT;
const __nv_bfloat16* gp = a.qkv + (size_t)(b * L + r / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + r % 8) * 64 + dq;
if (DPT >= 8) {
#pragma unroll
for (int k = 0; k < DPT; k += 8) ld_bf16x8(gp + k, sg + k);
} else {
uint2 u = *(const uint2*)gp;
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
float2 x = __bfloat1622float2(p2[0]), y = __bfloat1622float2(p2[1]);
sg[0] = x.x; sg[1] = x.y; sg[2] = y.x; sg[3] = y.y;
}
#pragma unroll
for (int k = 0; k < DPT; k++) sg[k] = __fdividef(1.f, 1.f + ex2(-sg[k] * 1.4426950408889634f));
}
struct GateRaw { uint4 u[DPT / 8 > 0 ? DPT / 8 : 1]; };
DEVI void gate_raw_issue(const Args& a, int seg, int h, int tid, GateRaw& gr) {
const int b = seg / HP, kvh = (seg % HP) * 2 + h;
const int r = tid / TPR, dq = (tid % TPR) * DPT;
const __nv_bfloat16* gp = a.qkv + (size_t)(b * L + r / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + r % 8) * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT / 8; k++) gr.u[k] = *(const uint4*)(gp + 8 * k);
}
DEVI void gate_raw_finalize(const GateRaw& gr, int seg, GatePre& gp) {
#pragma unroll
for (int k = 0; k < DPT / 8; k++) {
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&gr.u[k];
#pragma unroll
for (int e = 0; e < 4; e++) {
float2 x = __bfloat1622float2(p2[e]);
x.x = __fdividef(1.f, 1.f + ex2(-x.x * 1.4426950408889634f));
x.y = __fdividef(1.f, 1.f + ex2(-x.y * 1.4426950408889634f));
__half2 v = __floats2half2_rn(x.x, x.y);
gp.s[4 * k + e] = *(uint32_t*)&v;
}
}
gp.seg = seg;
}
DEVI void gate_pre_load(const Args& a, int seg, int h, int tid, GatePre& gp) {
float sg[DPT];
gate_sigmoid(a, seg, h, tid, sg);
#pragma unroll
for (int k = 0; k < DPT / 2; k++) { __half2 v = __floats2half2_rn(sg[2 * k], sg[2 * k + 1]); gp.s[k] = *(uint32_t*)&v; }
gp.seg = seg;
}
COLD void finish(const Args& a, uint8_t* smem, int seg, int h, int tid, float vsc, const GatePre& gpre) {
const int b = seg / HP, hp = seg % HP, kvh = hp * 2 + h;
const int slot = seg * 2 + h;
const int r = tid / TPR, dq = (tid % TPR) * DPT;
const int j = r / 8, g = r % 8;
const int tokq = b * L + j, head = kvh * 8 + g;
float o[DPT], gt[DPT];
float* ao = a.acc_o + (size_t)slot * R * 64 + r * 64 + dq;
float* al = a.acc_l + (size_t)slot * R + r;
#if VPLAIN
float l;
{
const int* sst = (const int*)(smem + OFF_SCHED) + 4;
const int NT = sst[a.nseg], G = gridDim.x;
const int c0 = (int)((unsigned)((sst[seg] + 1) * G - 1) / (unsigned)NT);
const int c1 = (int)((unsigned)(sst[seg + 1] * G - 1) / (unsigned)NT);
const float* p0 = part_o_of(a, G + a.nseg + seg, h) + r * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(p0 + k)); o[k] = v.x; o[k + 1] = v.y; o[k + 2] = v.z; o[k + 3] = v.w; }
l = __ldcg(part_l_of(a, G + a.nseg + seg, h) + r);
#pragma unroll 2
for (int cc = c0; cc <= c1; cc++) {
if ((unsigned)(cc * NT) / (unsigned)G == (unsigned)((cc + 1) * NT) / (unsigned)G) continue;
const float* pp = part_o_of(a, cc + seg, h) + r * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(pp + k)); o[k] += v.x; o[k + 1] += v.y; o[k + 2] += v.z; o[k + 3] += v.w; }
l += __ldcg(part_l_of(a, cc + seg, h) + r);
}
}
#else
#if KCOPY > 1
const size_t cso = (size_t)a.nseg * 2 * R * 64, csl = (size_t)a.nseg * 2 * R;
float l = 0.f;
#pragma unroll
for (int k = 0; k < DPT; k++) o[k] = 0.f;
#pragma unroll
for (int cp = 0; cp < KCOPY; cp++) {
#pragma unroll
for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(ao + cp * cso + k)); o[k] += v.x; o[k + 1] += v.y; o[k + 2] += v.z; o[k + 3] += v.w; }
l += __ldcg(al + cp * csl);
}
#else
#pragma unroll
for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(ao + k)); o[k] = v.x; o[k + 1] = v.y; o[k + 2] = v.z; o[k + 3] = v.w; }
const float l = __ldcg(al);
#endif
#endif
if (gpre.seg == seg) {
#pragma unroll
for (int k = 0; k < DPT / 2; k++) { float2 v = __half22float2(*(const __half2*)&gpre.s[k]); gt[2 * k] = v.x; gt[2 * k + 1] = v.y; }
} else {
gate_sigmoid(a, seg, h, tid, gt);
}
STAMP(a, 1 + h, 6);
named_sync(1 + h, 128);
STAMP(a, 1 + h, 7);
#if KCOPY > 1
#pragma unroll
for (int cp = 0; cp < KCOPY; cp++) {
#pragma unroll
for (int k = 0; k < DPT; k += 4) *(float4*)(ao + cp * cso + k) = make_float4(0.f, 0.f, 0.f, 0.f);
if ((tid % TPR) == 0) al[cp * csl] = 0.f;
}
#elif !VPLAIN
#pragma unroll
for (int k = 0; k < DPT; k += 4) *(float4*)(ao + k) = make_float4(0.f, 0.f, 0.f, 0.f);
if ((tid % TPR) == 0) *al = 0.f;
#endif
if (tid == 0) a.cnt[slot] = 0;
#if ETK
if (tid == 0 && a.nseg == 1) ((unsigned long long*)(a.cnt + 2048))[slot] = 0ull;
#endif
const float sc = vsc * __fdividef(1.f, l);
float s2 = 0.f;
#pragma unroll
for (int k = 0; k < DPT; k++) { o[k] *= sc; s2 += o[k] * o[k]; }
#pragma unroll
for (int m = 1; m < TPR; m <<= 1) s2 += __shfl_xor_sync(FULLMASK, s2, m);
const float oinv = rsqrtf(s2 * (1.f / 64.f) + a.eps);
STAMP(a, 1 + h, 8);
__nv_bfloat16* op = a.out + (size_t)tokq * (HQ * 64) + head * 64 + dq;
#pragma unroll
for (int k = 0; k < DPT; k += 8) {
uint4 u;
__nv_bfloat162* p2 = (__nv_bfloat162*)&u;
#pragma unroll
for (int e = 0; e < 4; e++) {
const float y0 = o[k + 2 * e] * oinv * gt[k + 2 * e];
const float y1 = o[k + 2 * e + 1] * oinv * gt[k + 2 * e + 1];
p2[e] = __floats2bfloat162_rn(y0, y1);
}
if (DPT >= 8) *(uint4*)(op + k) = u;
}
if (DPT == 4) {
__nv_bfloat162 p0 = __floats2bfloat162_rn(o[0] * oinv * gt[0], o[1] * oinv * gt[1]);
__nv_bfloat162 p1 = __floats2bfloat162_rn(o[2] * oinv * gt[2], o[3] * oinv * gt[3]);
uint2 u; *(__nv_bfloat162*)&u.x = p0; *(__nv_bfloat162*)&u.y = p1;
*(uint2*)op = u;
}
}
DEVI bool ticket(const Args& a, uint8_t* smem, int seg, int h, int tid, int npiece, int ntl) {
#if FENCEK & 1
asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
__threadfence();
#endif
STAMP(a, 1 + h, 13);
named_sync(1 + h, 128);
volatile int* flag = (volatile int*)(smem + OFF_BAR + 256 + 4 * h);
if (tid == 0) {
#if FENCEK & 16
int old;
asm volatile("atom.acquire.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(a.cnt + seg * 2 + h), "r"(npiece) : "memory");
#elif FENCEK & 4
int old;
asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(a.cnt + seg * 2 + h), "r"(npiece) : "memory");
#else
const int old = atom_add_acqrel(a.cnt + seg * 2 + h, npiece);
#endif
*flag = (old + npiece == ntl);
}
named_sync(1 + h, 128);
const bool last = *flag;
STAMP(a, 1 + h, 14);
#if !(FENCEK & 2)
#if FENCEK & 8
if (last) asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
if (last) __threadfence();
#endif
#endif
return last;
}
#if L == 8
DEVI void load_q_verify(const Args& a, uint8_t* smem, const TileIt& it, int h, int tid, int qb) {
const int r = tid >> 1, half = tid & 1;
const int kvh = it.hp * 2 + h;
const __nv_bfloat16* qp = a.qkv + (size_t)(it.b * L + (r >> 3)) * QKV_STRIDE + (kvh * 8 + (r & 7)) * 64 + 32 * half;
float x[32];
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 32; k += 8) {
uint4 u = *(const uint4*)(qp + k);
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
for (int e = 0; e < 4; e++) { float2 f = __bfloat1622float2(p2[e]); x[k + 2 * e] = f.x; x[k + 2 * e + 1] = f.y; }
}
#pragma unroll
for (int k = 0; k < 32; k++) ss += x[k] * x[k];
ss += __shfl_xor_sync(FULLMASK, ss, 1);
const float inv = rsqrtf(ss / 64.f + a.eps);
uint8_t* q = smem + OFF_Q + qb * 8192;
#pragma unroll
for (int c = 0; c < 2; c++) {
uint4 u;
u.x = pack_e4m3x4(x[16 * c + 0] * inv, x[16 * c + 1] * inv, x[16 * c + 2] * inv, x[16 * c + 3] * inv);
u.y = pack_e4m3x4(x[16 * c + 4] * inv, x[16 * c + 5] * inv, x[16 * c + 6] * inv, x[16 * c + 7] * inv);
u.z = pack_e4m3x4(x[16 * c + 8] * inv, x[16 * c + 9] * inv, x[16 * c + 10] * inv, x[16 * c + 11] * inv);
u.w = pack_e4m3x4(x[16 * c + 12] * inv, x[16 * c + 13] * inv, x[16 * c + 14] * inv, x[16 * c + 15] * inv);
const int chunk = 4 * h + 2 * half + c;
*(uint4*)(q + r * 128 + ((chunk ^ (r & 7)) << 4)) = u;
}
}
DEVI void pack_p(const float* s, uint32_t* pa) {
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const float* x = s + 16 * kb;
pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
}
}
DEVI uint32_t h2max(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t h2fma(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI uint32_t h2add(uint32_t a, uint32_t b) { uint32_t r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t h2ex2(uint32_t a) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DEVI uint32_t f2h2(float x) { __half2 v = __float2half2_rn(x); return *(uint32_t*)&v; }
DEVI float h2maxf(uint32_t a) { __half2 v = *(__half2*)&a; return fmaxf(__low2float(v), __high2float(v)); }
DEVI float h2sumf(uint32_t a) { __half2 v = *(__half2*)&a; return __low2float(v) + __high2float(v); }
DEVI uint32_t e4m3x2_from_h2(uint32_t a) {
uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(a)); return (uint32_t)r;
}
DEVI void softmax_tile_h(uint32_t* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
bool ragged, int kbase, int seq, int t) {
if (ragged) {
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
const int k0 = kbase + 8 * jb + 2 * t;
const uint32_t keep = (k0 >= seq ? 0u : 0xffffu) | (k0 + 1 >= seq ? 0u : 0xffff0000u);
const uint32_t ninf = 0xfc00fc00u & ~keep;
s[2 * jb] = (s[2 * jb] & keep) | ninf;
s[2 * jb + 1] = (s[2 * jb + 1] & keep) | ninf;
}
}
uint32_t xa[4], xb[4];
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = s[8 * q]; xb[q] = s[8 * q + 1]; }
#pragma unroll
for (int jb = 1; jb < 4; jb++) {
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = h2max(xa[q], s[8 * q + 2 * jb]); xb[q] = h2max(xb[q], s[8 * q + 2 * jb + 1]); }
}
float x0 = h2maxf(h2max(h2max(xa[0], xa[1]), h2max(xa[2], xa[3])));
float x1 = h2maxf(h2max(h2max(xb[0], xb[1]), h2max(xb[2], xb[3])));
x0 = warp_quad_max(x0) * c;
x1 = warp_quad_max(x1) * c;
const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
m0 = n0; m1 = n1;
const uint32_t c2 = f2h2(c), b0 = f2h2(8.f - u0), b1 = f2h2(8.f - u1);
uint32_t ra[2] = {0u, 0u}, rb[2] = {0u, 0u};
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
s[2 * jb] = h2ex2(h2fma(s[2 * jb], c2, b0));
s[2 * jb + 1] = h2ex2(h2fma(s[2 * jb + 1], c2, b1));
ra[jb & 1] = h2add(ra[jb & 1], s[2 * jb]);
rb[jb & 1] = h2add(rb[jb & 1], s[2 * jb + 1]);
}
l0 = fmaf(l0, al0, h2sumf(ra[0]) + h2sumf(ra[1]));
l1 = fmaf(l1, al1, h2sumf(rb[0]) + h2sumf(rb[1]));
}
DEVI void pack_p_h(const uint32_t* s, uint32_t* pa) {
#pragma unroll
for (int kb = 0; kb < 4; kb++) {
const uint32_t* x = s + 8 * kb;
pa[4 * kb + 0] = e4m3x2_from_h2(x[0]) | (e4m3x2_from_h2(x[2]) << 16);
pa[4 * kb + 1] = e4m3x2_from_h2(x[1]) | (e4m3x2_from_h2(x[3]) << 16);
pa[4 * kb + 2] = e4m3x2_from_h2(x[4]) | (e4m3x2_from_h2(x[6]) << 16);
pa[4 * kb + 3] = e4m3x2_from_h2(x[5]) | (e4m3x2_from_h2(x[7]) << 16);
}
}
DEVI void softmax_tile(float* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
bool ragged, int kbase, int seq, int t) {
if (ragged) {
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
const int k0 = kbase + 8 * jb + 2 * t;
if (k0 >= seq) { s[4 * jb] = -INFINITY; s[4 * jb + 2] = -INFINITY; }
if (k0 + 1 >= seq) { s[4 * jb + 1] = -INFINITY; s[4 * jb + 3] = -INFINITY; }
}
}
float xa[4], xb[4];
#pragma unroll
for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
for (int jb = 1; jb < 4; jb++) {
#pragma unroll
for (int q = 0; q < 4; q++) {
xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
}
}
float x0 = fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]));
float x1 = fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]));
x0 = warp_quad_max(x0) * c;
x1 = warp_quad_max(x1) * c;
const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
m0 = n0; m1 = n1;
const float b0 = 8.f - u0, b1 = 8.f - u1;
float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int jb = 0; jb < 16; jb++) {
#if DBGX == 1
s[4 * jb] = fmaf(s[4 * jb], c, b0) * 0.01f + 1.f;
s[4 * jb + 1] = fmaf(s[4 * jb + 1], c, b0) * 0.01f + 1.f;
s[4 * jb + 2] = fmaf(s[4 * jb + 2], c, b1) * 0.01f + 1.f;
s[4 * jb + 3] = fmaf(s[4 * jb + 3], c, b1) * 0.01f + 1.f;
#elif DBGX == 2
s[4 * jb] = ex2(ex2(fmaf(s[4 * jb], c, b0)) * 1e-30f + fmaf(s[4 * jb], c, b0));
s[4 * jb + 1] = ex2(ex2(fmaf(s[4 * jb + 1], c, b0)) * 1e-30f + fmaf(s[4 * jb + 1], c, b0));
s[4 * jb + 2] = ex2(ex2(fmaf(s[4 * jb + 2], c, b1)) * 1e-30f + fmaf(s[4 * jb + 2], c, b1));
s[4 * jb + 3] = ex2(ex2(fmaf(s[4 * jb + 3], c, b1)) * 1e-30f + fmaf(s[4 * jb + 3], c, b1));
#else
s[4 * jb] = ex2(fmaf(s[4 * jb], c, b0));
s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], c, b0));
s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], c, b1));
s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], c, b1));
#endif
ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
}
l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
}
COLD void verify_tail(const Args& a, uint8_t* smem, const int* seg_start, int h, int tid, int seg0, int seg_last,
int lo, int hi, float vsc, const GatePre& gpre) {
volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;
volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;
#if TBATCH || VBULK
for (int k = tid; k < 32; k += 128) fin[k] = 0u;
#endif
#if !NEWEARLY
if (tid < 2) finn[tid] = 0u;
#endif
const int nmine = seg_last - seg0 + 1;
if (TPF) {
const int nnew0 = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
for (int k = tid / R; k < nmine + max(nnew0, 0); k += 128 / R) {
const int sg = k < nmine ? seg0 + k : blockIdx.x + (k - nmine) * gridDim.x;
const int rr = tid % R, kvh = (sg % HP) * 2 + h;
asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)((sg / HP) * L + rr / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + rr % 8) * 64));
}
}
#if VBULK
if (tid == 0) {
bulk_wait0();
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
#endif
__threadfence();
named_sync(1 + h, 128);
const int kfirst = (TBATCH || VBULK) ? 0 : nmine;
const int nnew = NEWEARLY ? 0 : (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
for (int k = kfirst + tid; k < nmine + max(nnew, 0); k += 128) {
int sg, cntv;
if (k < nmine) {
sg = seg0 + k;
cntv = min(hi, seg_start[sg + 1]) - max(lo, seg_start[sg]);
} else {
sg = blockIdx.x + (k - nmine) * gridDim.x;
cntv = 1;
}
const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
const int old = atom_add_acqrel(a.cnt + sg * 2 + h, cntv);
if (old + cntv == tot) {
if (k < nmine) atomicOr((uint32_t*)&fin[k >> 5], 1u << (k & 31));
else atomicOr((uint32_t*)&finn[(k - nmine) >> 5], 1u << ((k - nmine) & 31));
}
}
named_sync(1 + h, 128);
__threadfence();
STAMP(a, 1 + h, 12);
for (int wi = 0; wi * 32 < nmine && wi < 32; wi++) {
uint32_t bits = fin[wi];
while (bits) {
const int bpos = __ffs(bits) - 1;
bits &= bits - 1;
STAMP(a, 1 + h, 3);
if (DBGC != 5) finish(a, smem, seg0 + 32 * wi + bpos, h, tid, vsc, gpre);
STAMP(a, 1 + h, 4);
}
}
for (int wi = 0; wi < 2; wi++) {
uint32_t bits = finn[wi];
while (bits) {
const int bpos = __ffs(bits) - 1;
bits &= bits - 1;
if (DBGC != 5) finish(a, smem, blockIdx.x + (32 * wi + bpos) * gridDim.x, h, tid, vsc, gpre);
}
}
}
DEVI void consumer_verify(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h, int lo_tile) {
const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const float ksc = *a.ksc, vsc = *a.vsc;
const float c = a.qk_scale * ksc;
#if NEWEARLY
{
volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;
if (tid < 2) finn[tid] = 0u;
#if !SKEL && DBGC == 0
__threadfence();
named_sync(1 + h, 128);
const int nnew = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
for (int k = tid; k < nnew; k += 128) {
const int sg = blockIdx.x + k * gridDim.x;
const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
if (atom_add_acqrel(a.cnt + sg * 2 + h, 1) + 1 == tot) atomicOr((uint32_t*)&finn[k >> 5], 1u << (k & 31));
}
#endif
named_sync(1 + h, 128);
}
#endif
#if PHASES
unsigned long long ph_t = clock64(), ph_acc[6] = {0, 0, 0, 0, 0, 0};
int ph_last = 0;
#define PH(k) PHD(k, 0.f)
#define PHD(k, dep) do { unsigned long long _t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_t) : "f"(dep) : "memory"); ph_acc[ph_last] += _t - ph_t; ph_t = _t; ph_last = (k); } while (0)
#else
#define PH(k) do {} while (0)
#define PHD(k, dep) do {} while (0)
#endif
GatePre gpre;
gpre.seg = -1;
if (n <= 0) {
verify_tail(a, smem, seg_start, h, tid, 0, -1, 0, 0, vsc, gpre);
return;
}
TileIt it; it.load(a, seg_start, seg0, t0);
int seg_last = seg0;
for (int k = tid; k < 32; k += 128) ((volatile uint32_t*)(smem + OFF_FIN))[32 * h + k] = 0u;
named_sync(1 + h, 128);
load_q_verify(a, smem, it, h, tid, 0);
if (n > it.ntl - it.t) {
TileIt it2; it2.load(a, seg_start, it.seg + 1, 0);
load_q_verify(a, smem, it2, h, tid, 1);
}
#if DBGP == 3
for (int gi = 0; gi < n; gi++) {
mbar_wait_kf(bar_addr(smem, B_KFULL(gi % STAGES)), (gi / STAGES) & 1);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(gi % STAGES)));
mbar_wait(bar_addr(smem, B_VFULL(gi % NVT)), (gi / NVT) & 1);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(gi % NVT)));
}
return;
#endif
#if PINGPONG
if (h == 1) asm volatile("bar.arrive 5, 256;\n" ::: "memory");
#define TURN_WAIT() asm volatile("bar.sync %0, 256;\n" :: "r"(5 + h) : "memory")
#define TURN_PASS() asm volatile("bar.arrive %0, 256;\n" :: "r"(6 - h) : "memory")
#else
#define TURN_WAIT() do {} while (0)
#define TURN_PASS() do {} while (0)
#endif
int i = 0, pk = 0;
while (i < n) {
const int npiece = min(it.ntl - it.t, n - i);
const uint32_t qa = smem_u32(smem + OFF_Q + (pk & 1) * 8192) + 64 * h;
#ifdef WATCHDOG
if (npiece <= 0) { printf("BAD PIECE block %d tid %d seg %d t %d ntl %d i %d n %d\n", blockIdx.x, threadIdx.x, it.seg, it.t, it.ntl, i, n); __trap(); }
#endif
const int seg = it.seg, ntl = it.ntl, seq = it.seq;
if (pk >= 2) load_q_verify(a, smem, it, h, tid, pk & 1);
pk++;
#if GPRE
GateRaw graw;
const bool lastp = i + npiece == n;
if (lastp) gate_raw_issue(a, seg, h, tid, graw);
#endif
if (tid < R) {
const int kvh = it.hp * 2 + h;
asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)(it.b * L + tid / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid % 8) * 64));
}
fence_async_smem();
named_sync(1 + h, 128);
#if F16S
uint32_t s[32];
#define QK_MMA wgmma_m64n128k32_ss_h
#define FENCE_S(x) fence_uregs32(x)
#define SOFTMAX softmax_tile_h
#define PACKP pack_p_h
#define SDEP0 __uint_as_float(s[0] | s[31])
#else
float s[64];
#define QK_MMA wgmma_m64n128k32_ss
#define FENCE_S(x) fence_regs64(x)
#define SOFTMAX softmax_tile
#define PACKP pack_p
#define SDEP0 (s[0] + s[63])
#endif
float o[32], ot[32];
uint32_t pa[16];
float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f, al0 = 1.f, al1 = 1.f, ap0 = 1.f, ap1 = 1.f;
#pragma unroll
for (int k = 0; k < 32; k++) o[k] = 0.f;
{
const int s0 = i % STAGES;
mbar_wait_kf(bar_addr(smem, B_KFULL(s0)), (i / STAGES) & 1);
if (i == 0) STAMP(a, 1 + h, 11);
const uint32_t ka = smem_u32(smem + OFF_RAW + s0 * RAW_BYTES) + 64 * h;
TURN_WAIT();
wg_fence();
QK_MMA(s, desc_sw128(qa), desc_sw128(ka), 0);
QK_MMA(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
wg_commit();
TURN_PASS();
#if VTCONS
transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (i % NVT) * VT_BYTES + h * 8192), h, w, lane);
fence_async_smem();
mbar_arrive(bar_addr(smem, B_VTRDY(i % NVT, h)));
#endif
wg_wait<0>(); FENCE_S(s);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
#if SKEL
ap0 = ap1 = 1.f;
#else
SOFTMAX(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
ap0 = al0; ap1 = al1;
#endif
PACKP(s, pa);
it.next(a, seg_start);
}
for (int k = 1; k < npiece; k++) {
const int gi = i + k;
const int sk = gi % STAGES, vp = (gi - 1) % NVT;
PH(0);
mbar_wait_kf(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
PH(1);
const uint32_t ka = smem_u32(smem + OFF_RAW + sk * RAW_BYTES) + 64 * h;
#if !VTCONS
mbar_wait(bar_addr(smem, B_VFULL(vp)), ((gi - 1) / NVT) & 1);
#else
mbar_wait(bar_addr(smem, B_VTRDY(vp, h)), ((gi - 1) / NVT) & 1);
#endif
TURN_WAIT();
wg_fence();
QK_MMA(s, desc_sw128(qa), desc_sw128(ka), 0);
QK_MMA(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
wg_commit();
PH(2);
const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * 8192);
#pragma unroll
for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(va + 32 * kb), kb > 0);
wg_commit();
TURN_PASS();
#if VTCONS
transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (gi % NVT) * VT_BYTES + h * 8192), h, w, lane);
fence_async_smem();
mbar_arrive(bar_addr(smem, B_VTRDY(gi % NVT, h)));
#endif
wg_wait<1>(); FENCE_S(s);
PHD(3, SDEP0);
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
#if !SKEL
SOFTMAX(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
#endif
PHD(4, l0 + l1 + SDEP0);
wg_wait<0>(); fence_regs32(ot); fence_uregs16(pa);
PHD(5, ot[0] + ot[31]);
#if !VTCONS
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#endif
#pragma unroll
for (int e = 0; e < 32; e += 4) {
o[e] = fmaf(o[e], ap0, ot[e]); o[e + 1] = fmaf(o[e + 1], ap0, ot[e + 1]);
o[e + 2] = fmaf(o[e + 2], ap1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], ap1, ot[e + 3]);
}
#if !SKEL
ap0 = al0; ap1 = al1;
#endif
PACKP(s, pa);
it.next(a, seg_start);
}
{
const int gl = i + npiece - 1;
const int vp = gl % NVT;
#if !VTCONS
mbar_wait(bar_addr(smem, B_VFULL(vp)), (gl / NVT) & 1);
#else
mbar_wait(bar_addr(smem, B_VTRDY(vp, h)), (gl / NVT) & 1);
#endif
const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * 8192);
TURN_WAIT();
wg_fence();
#pragma unroll
for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(va + 32 * kb), kb > 0);
wg_commit();
TURN_PASS();
wg_wait<0>(); fence_regs32(ot); fence_uregs16(pa);
#if !VTCONS
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#endif
#pragma unroll
for (int e = 0; e < 32; e += 4) {
o[e] = fmaf(o[e], ap0, ot[e]); o[e + 1] = fmaf(o[e + 1], ap0, ot[e + 1]);
o[e + 2] = fmaf(o[e + 2], ap1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], ap1, ot[e + 3]);
}
}
#if GPRE
if (lastp) gate_raw_finalize(graw, seg, gpre);
#endif
i += npiece;
#if SKEL
if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1];
#else
#if DBGC == 1
if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1] + m0 + m1 + l1;
continue;
#endif
l0 = quad_sum(l0); l1 = quad_sum(l1);
const float sc0 = ex2(m0 - 8.f - RREF_C), sc1 = ex2(m1 - 8.f - RREF_C);
const int slot = seg * 2 + h;
#if VBULK
{
float* so = (float*)(smem + OFF_STG + h * 16896);
if (tid == 0) bulk_wait_read0();
named_sync(1 + h, 128);
const int r0 = 16 * w + g;
#pragma unroll
for (int nb = 0; nb < 8; nb++) {
*(float2*)(so + r0 * 64 + 8 * nb + 2 * t) = make_float2(o[4 * nb] * sc0, o[4 * nb + 1] * sc0);
*(float2*)(so + (r0 + 8) * 64 + 8 * nb + 2 * t) = make_float2(o[4 * nb + 2] * sc1, o[4 * nb + 3] * sc1);
}
if (t == 0) { so[4096 + r0] = l0 * sc0; so[4096 + r0 + 8] = l1 * sc1; }
fence_async_smem();
named_sync(1 + h, 128);
if (tid == 0) {
bulk_reduce_add_f32(acc_o_of(a, slot), smem_u32(so), 16384);
bulk_reduce_add_f32(acc_l_of(a, slot), smem_u32(so + 4096), 256);
bulk_commit();
}
seg_last = seg;
continue;
}
#endif
#if VPLAIN
float* ao = part_o_of(a, blockIdx.x + seg, h);
#else
float* ao = acc_o_of(a, slot);
#endif
const int r0 = 16 * w + g;
const bool odd = t & 1;
float* dst = ao + (odd ? (r0 + 8) * 64 + 2 * (t - 1) : r0 * 64 + 2 * t);
#pragma unroll
for (int nb = 0; nb < 8; nb++) {
const float a0 = o[4 * nb] * sc0, a1 = o[4 * nb + 1] * sc0, c0 = o[4 * nb + 2] * sc1, c1 = o[4 * nb + 3] * sc1;
const float x0 = __shfl_xor_sync(FULLMASK, odd ? a0 : c0, 1), x1 = __shfl_xor_sync(FULLMASK, odd ? a1 : c1, 1);
if (DBGC == 6) { if (x0 == 1234.f) dst[0] = x1; continue; }
if (DBGC == 7) { *(float4*)(dst + 8 * nb) = odd ? make_float4(x0, x1, c0, c1) : make_float4(a0, a1, x0, x1); continue; }
if (DBGC == 8) { if (odd) { red_add_f32(dst + 8 * nb, x0); red_add_f32(dst + 8 * nb + 1, x1); red_add_f32(dst + 8 * nb + 2, c0); red_add_f32(dst + 8 * nb + 3, c1); }
else { red_add_f32(dst + 8 * nb, a0); red_add_f32(dst + 8 * nb + 1, a1); red_add_f32(dst + 8 * nb + 2, x0); red_add_f32(dst + 8 * nb + 3, x1); } continue; }
#if VPLAIN
*(float4*)(dst + 8 * nb) = odd ? make_float4(x0, x1, c0, c1) : make_float4(a0, a1, x0, x1);
#else
if (odd) red_add_v4(dst + 8 * nb, x0, x1, c0, c1);
else red_add_v4(dst + 8 * nb, a0, a1, x0, x1);
#endif
}
if (t == 0) {
#if VPLAIN
part_l_of(a, blockIdx.x + seg, h)[r0] = l0 * sc0;
part_l_of(a, blockIdx.x + seg, h)[r0 + 8] = l1 * sc1;
#else
red_add_f32(acc_l_of(a, slot) + r0, l0 * sc0);
red_add_f32(acc_l_of(a, slot) + r0 + 8, l1 * sc1);
#endif
}
seg_last = seg;
#if TBATCH == 0 && !VBULK
if (ticket(a, smem, seg, h, tid, npiece, ntl + 1) && tid == 0) {
volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;
fin[(seg - seg0) >> 5] |= 1u << ((seg - seg0) & 31);
}
#endif
#endif
}
#if PHASES
PH(0);
if (tid == 0 && a.dbg) {
unsigned long long* d = (unsigned long long*)a.dbg + (blockIdx.x * 2 + h) * 8;
for (int k = 0; k < 6; k++) d[k] = ph_acc[k];
d[6] = n;
}
#endif
#if !SKEL
STAMP(a, 1 + h, 2);
verify_tail(a, smem, seg_start, h, tid, seg0, seg_last, lo_tile, lo_tile + n, vsc, gpre);
#endif
STAMP(a, 1 + h, 5);
}
#endif
#if L == 1
DEVI void consumer_decode(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h, int tlen = 0) {
const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const float ksc = *a.ksc, vsc = *a.vsc;
const float c = a.qk_scale * ksc;
GatePre nogate;
nogate.seg = -1;
const int fold = (NTFOLD && a.nseg == 1 && blockIdx.x == 0 && n > 0) ? 1 : 0;
#if !SKEL
#if ETK
if (a.nseg == 1) {
if (!fold && blockIdx.x == 0) {
asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
named_sync(1 + h, 128);
if (tid == 0) asm volatile("red.release.gpu.global.add.u64 [%0], %1;\n" :: "l"((unsigned long long*)(a.cnt + 2048) + h), "l"(1ull) : "memory");
}
} else
#endif
if (!fold)
for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x)
if (ticket(a, smem, sg, h, tid, 1, seg_start[sg + 1] - seg_start[sg] + 1)) finish(a, smem, sg, h, tid, vsc, nogate);
#endif
STAMP(a, 1 + h, 15);
if (n <= 0) { STAMP(a, 1 + h, 5); return; }
TileIt it; it.load(a, seg_start, seg0, t0);
if (tlen > 0) { it.t = 0; it.ntl = 1 << 24; it.seq = tlen; }
int i = 0;
while (i < n) {
const int npiece = min(it.ntl - it.t, n - i);
#ifdef WATCHDOG
if (npiece <= 0) { printf("BAD PIECE block %d tid %d seg %d t %d ntl %d i %d n %d\n", blockIdx.x, threadIdx.x, it.seg, it.t, it.ntl, i, n); __trap(); }
#endif
const int seg = it.seg, ntl = it.ntl, seq = it.seq;
const int kvh = it.hp * 2 + h;
if (tid < R) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)it.b * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid) * 64));
uint32_t qa[4];
{
const __nv_bfloat16* qp = a.qkv + (size_t)it.b * QKV_STRIDE + (kvh * 8 + g) * 64 + 4 * t;
float x[16];
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 4; k++) {
uint2 u = *(const uint2*)(qp + 16 * k);
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
}
#pragma unroll
for (int k = 0; k < 16; k++) ss += x[k] * x[k];
ss = quad_sum(ss);
const float inv = rsqrtf(ss / 64.f + a.eps);
#pragma unroll
for (int k = 0; k < 4; k++) qa[k] = pack_e4m3x4(x[4 * k] * inv, x[4 * k + 1] * inv, x[4 * k + 2] * inv, x[4 * k + 3] * inv);
}
float m = -INFINITY, l = 0.f;
float o[8][4];
#pragma unroll
for (int nb = 0; nb < 8; nb++) { o[nb][0] = o[nb][1] = o[nb][2] = o[nb][3] = 0.f; }
for (int k = 0; k < npiece; k++) {
const int gi = i + k;
const int sk = gi % STAGES;
PROG(a, 100000 + gi * 10);
mbar_wait_kf(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
if (gi == 0) STAMP(a, 1 + h, 11);
if (gi == n - 1) STAMP(a, 1 + h, 9);
if (gi == n - 2) STAMP(a, 1 + h, 7);
PROG(a, 100001 + gi * 10);
const uint32_t kbase = smem_u32(smem + OFF_RAW + sk * RAW_BYTES);
float sc[4][4];
#pragma unroll
for (int j = 0; j < 4; j++) {
sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
const int tok = 32 * w + 8 * j + (lane & 7);
const int chunk = 4 * h + (lane >> 3);
uint32_t r0, r1, r2, r3;
ldsm_x4(kbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
mma_e4m3_16832(sc[j], qa[0], 0u, qa[1], 0u, r0, r1);
mma_e4m3_16832(sc[j], qa[2], 0u, qa[3], 0u, r2, r3);
}
float p[8];
#if SKEL
#pragma unroll
for (int j = 0; j < 4; j++) { p[2 * j] = sc[j][0]; p[2 * j + 1] = sc[j][1]; }
#else
const int kb0 = it.t * BN + 32 * w + 2 * t;
const bool ragged = (it.t + 1) * BN > seq;
#pragma unroll
for (int j = 0; j < 4; j++) {
p[2 * j] = (ragged && kb0 + 8 * j >= seq) ? -INFINITY : sc[j][0];
p[2 * j + 1] = (ragged && kb0 + 8 * j + 1 >= seq) ? -INFINITY : sc[j][1];
}
float mx = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])), fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7]))) * c;
if (__any_sync(FULLMASK, mx > m)) {
mx = warp_quad_max(mx);
const float mn = fmaxf(m, mx);
const float al = ex2(m - ((mn == -INFINITY) ? 0.f : mn));
l *= al;
#pragma unroll
for (int nb = 0; nb < 8; nb++) { o[nb][0] *= al; o[nb][1] *= al; }
m = mn;
}
const float bb = 8.f - ((m == -INFINITY) ? 0.f : m);
#pragma unroll
for (int e = 0; e < 8; e++) { p[e] = ex2(fmaf(p[e], c, bb)); l += p[e]; }
#endif
const uint32_t pa0 = pack_e4m3x4(p[0], p[1], p[2], p[3]);
const uint32_t pa2 = pack_e4m3x4(p[4], p[5], p[6], p[7]);
const uint32_t vbase = kbase + 16384;
#if KVSPLIT
mbar_wait(bar_addr(smem, B_VLAND(sk)), (gi / STAGES) & 1);
#endif
#pragma unroll
for (int dc = 0; dc < 4; dc++) {
const int tok = 32 * w + 8 * (lane >> 3) + (lane & 7);
const int chunk = 4 * h + dc;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
mma_e4m3_16832(o[2 * dc], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x6420), prmt(r2, r3, 0x6420));
mma_e4m3_16832(o[2 * dc + 1], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x7531), prmt(r2, r3, 0x7531));
}
{   // C112 (A4 E521, DL port): release the stage only after the PV HMMAs: arrive address + (dep & 0)
uint32_t zlt, zgt;
asm("mov.u32 %0, %%lanemask_lt;" : "=r"(zlt));
asm("mov.u32 %0, %%lanemask_gt;" : "=r"(zgt));
const uint32_t dep = (__float_as_uint(o[0][0]) ^ __float_as_uint(o[2][0]) ^ __float_as_uint(o[4][0]) ^
__float_as_uint(o[6][0])) & zlt & zgt;
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)) + dep);
}
it.next(a, seg_start);
}
i += npiece;
if (i == n) STAMP(a, 1 + h, 2);
#if SKEL
if (o[0][0] == 1234.5f && l == 77.f) a.acc_o[tid] = o[1][1];
#else
l = quad_sum(l);
const float sc = ex2(m - 8.f - RREF_C);
float* sw = (float*)(smem + OFF_Q) + h * (4 * 8 * 64 + 32);
#pragma unroll
for (int dc = 0; dc < 4; dc++)
*(float4*)(sw + (w * 8 + g) * 64 + 16 * dc + 4 * t) =
make_float4(o[2 * dc][0] * sc, o[2 * dc + 1][0] * sc, o[2 * dc][1] * sc, o[2 * dc + 1][1] * sc);
if (t == 0) sw[4 * 8 * 64 + w * 8 + g] = l * sc;
named_sync(1 + h, 128);
const int slot = seg * 2 + h;
#if ETK
unsigned long long* c64 = (unsigned long long*)(a.cnt + 2048) + slot;
const bool etk = (a.nseg == 1);
unsigned long long t_old = 0;
if (etk && tid == 0)
asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;\n" : "=l"(t_old) : "l"(c64), "l"((unsigned long long)npiece << 32) : "memory");
#endif
{
const int e = tid * 4;
float4 v0 = *(float4*)(sw + e), v1 = *(float4*)(sw + 512 + e), v2 = *(float4*)(sw + 1024 + e), v3 = *(float4*)(sw + 1536 + e);
float* dst = acc_o_of(a, slot) + e;
red_add_v4(dst, v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y, v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
if (tid < 8) {
const float* sl = sw + 4 * 8 * 64;
red_add_f32(acc_l_of(a, slot) + tid, sl[tid] + sl[8 + tid] + sl[16 + tid] + sl[24 + tid]);
}
}
PROG(a, 200000 + seg);
if (i == n) STAMP(a, 1 + h, 12);
#if ETK
if (etk) {
asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
STAMP(a, 1 + h, 13);
named_sync(1 + h, 128);
volatile int* flag = (volatile int*)(smem + OFF_BAR + 256 + 4 * h);
if (tid == 0) {
const int units = npiece + fold;
const bool lw = (int)(t_old >> 32) + npiece == ntl;
if (!lw) {
#if ETK == 2
asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;\n" :: "l"(c64), "l"((unsigned long long)units) : "memory");
#else
asm volatile("red.release.gpu.global.add.u64 [%0], %1;\n" :: "l"(c64), "l"((unsigned long long)units) : "memory");
#endif
STAMP(a, 1 + h, 1);
} else {
const unsigned need = (unsigned)(ntl + 1 - units);
unsigned long long cur = t_old;
int polls = 0;
while ((unsigned)(cur & 0xffffffffull) < need) {
#if ETK == 2
asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(cur) : "l"(c64) : "memory");
#else
asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(cur) : "l"(c64) : "memory");
#endif
polls++;
}
asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
STAMP(a, 1 + h, 1);
#ifdef TIMELINE
((unsigned long long*)a.dbg)[(blockIdx.x * 3) * 16 + 2 + h * 10] = 1000000000000ull + polls;
#endif
}
*flag = lw;
}
named_sync(1 + h, 128);
STAMP(a, 1 + h, 14);
if (*flag) { STAMP(a, 1 + h, 3); finish(a, smem, seg, h, tid, vsc, nogate); STAMP(a, 1 + h, 4); }
} else
#endif
if (ticket(a, smem, seg, h, tid, (tlen > 0 ? 1 : npiece) + ((i == n) ? fold : 0), tlen > 0 ? (int)gridDim.x + 1 : ntl + 1)) { PROG(a, 300000 + seg); if (i == n) STAMP(a, 1 + h, 3); finish(a, smem, seg, h, tid, vsc, nogate); if (i == n) STAMP(a, 1 + h, 4); }
PROG(a, 400000 + seg);
named_sync(1 + h, 128);
#endif
}
STAMP(a, 1 + h, 5);
}
#endif
#if L == 1 && (DYN || XARR == 2)
#define DESC_X(s) (*(volatile int*)(smem + OFF_FIN + 8 * (s)))
#define DESC_Y(s) (*(volatile int*)(smem + OFF_FIN + 8 * (s) + 4))
#define DF_PS (1 << 24)
#define DF_PE (1 << 25)
#define DF_EXIT (1 << 26)
DEVI int seg_of_tile(const int* seg_start, int nseg, int g) {
int lo = 0, hi = nseg - 1;
while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (seg_start[mid] <= g) lo = mid; else hi = mid - 1; }
return lo;
}
DEVI void gather_dyn(const Args& a, uint8_t* smem, const int* seg_start, int w, int lane) {
const int G = gridDim.x, cta = blockIdx.x;
#if PPH
unsigned long long pph_wait = 0; const unsigned long long pph_t0 = clock64();
#endif
const int NT = seg_start[a.nseg];
const int F = (int)(((long long)NT * FHEAD) / (100LL * G));
const int PBASE = G * F, P = NT - PBASE;
const int LT = min(P, TAIL1 * G);
const int PA = P - LT;
const int NA = (PA + CHA - 1) / CHA;
int* gnext = a.cnt + 4094;
int* gdone = a.cnt + 4095;
const bool leader = (w == 0 && lane == 0);
volatile int* bc = (volatile int*)(smem + OFF_FIN + 128);
int pend1 = 0, pend2 = 0;
bool grabbing = true;
if (leader && !NOATOM) {
asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(pend1) : "l"(gnext) : "memory");
asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(pend2) : "l"(gnext) : "memory");
}
int cs = cta * F, ce = cs + F, par = 0;
int cseg = (F > 0) ? seg_of_tile(seg_start, a.nseg, cs) : 0;
int sb0 = seg_start[cseg], sb1 = seg_start[cseg + 1];
bool newchunk = true;
#if DYNSTAT
cs = (int)(((long long)cta * NT) / G); ce = (int)(((long long)(cta + 1) * NT) / G);
cseg = seg_of_tile(seg_start, a.nseg, min(cs, NT - 1));
sb0 = seg_start[cseg]; sb1 = seg_start[cseg + 1];
auto next_tile = [&](bool& ps, bool& cend) -> int {
if (cs >= ce) return -1;
const int g = cs++;
while (g >= sb1) { cseg++; sb0 = sb1; sb1 = seg_start[cseg + 1]; }
ps = newchunk || g == sb0;
newchunk = false;
cend = (cs == ce);
return g;
};
#else
auto next_tile = [&](bool& ps, bool& cend) -> int {
if (cs >= ce) {
if (leader) {
int s0 = -1, e0 = -1;
if (grabbing) {
const int k = pend1;
pend1 = pend2;
if (k < NA) { s0 = PBASE + k * CHA; e0 = min(s0 + CHA, PBASE + PA); }
else if (k - NA < LT) { s0 = PBASE + PA + (k - NA); e0 = s0 + 1; }
if (s0 >= 0) asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(pend2) : "l"(gnext) : "memory");
else grabbing = false;
}
bc[2 * par] = s0; bc[2 * par + 1] = e0;
}
named_sync(3, 128);
const int s0 = bc[2 * par], e0 = bc[2 * par + 1];
par ^= 1;
if (s0 < 0) return -1;
cs = s0; ce = e0;
cseg = seg_of_tile(seg_start, a.nseg, cs);
sb0 = seg_start[cseg]; sb1 = seg_start[cseg + 1];
newchunk = true;
}
const int g = cs++;
while (g >= sb1) { cseg++; sb0 = sb1; sb1 = seg_start[cseg + 1]; }
ps = newchunk || g == sb0;
newchunk = false;
cend = (cs == ce);
return g;
};
#endif
bool ps_n, ce_n;
int g_n = next_tile(ps_n, ce_n);
int rvA = 0, rvB = 0, seg_n = 0, t_n = 0, ntl_n = 1;
int seqc_seg = -1, seqc = 0;
#define FETCH_DYN(RV)                                                                       \
if (g_n >= 0) {                                                                           \
seg_n = cseg; t_n = g_n - sb0; ntl_n = sb1 - sb0;                                       \
const int b_ = seg_n / HP;                                                              \
if (seg_n != seqc_seg) { seqc = a.seq_lens[b_]; seqc_seg = seg_n; }                     \
const int tok = t_n * BN + 32 * w + lane;                                               \
const int row = page_row(a.pt + (size_t)b_ * a.pt_stride, tok, seqc);                   \
RV = tok < seqc ? row : (row | (int)0x80000000);                                        \
}
#define ISSUE_DYN(CUR)                                                                      \
{                                                                                         \
const int s = i % STAGES;                                                               \
const int seg = seg_n, t = t_n, ntl = ntl_n;                                            \
const bool ps = ps_n, pe = ce_n || (t == ntl - 1);                                      \
g_n = next_tile(ps_n, ce_n);                                                            \
FETCH_DYN(NEXTRV);                                                                      \
mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);                          \
const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);                         \
const int hp = seg % HP;                                                                \
_Pragma("unroll") for (int j = 0; j < 8; j++) {                                         \
const int tw = 4 * j + (lane >> 3);                                                   \
const int rr = __shfl_sync(FULLMASK, CUR, tw);                                        \
const int r = 32 * w + tw;                                                            \
const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + hp * 128 + c * 16;              \
const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);                                  \
const int sz = rr >= 0 ? 16 : 0;                                                      \
cp_async16(kdst + off, a.kc + src, sz);                                               \
cp_async16(kdst + 16384 + off, a.vc + src, sz);                                       \
}                                                                                       \
cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));                                      \
if (!DYNP && leader) {                                                                  \
DESC_X(s) = seg;                                                                      \
DESC_Y(s) = t | (ps ? DF_PS : 0) | (pe ? DF_PE : 0);                                  \
mbar_arrive(bar_addr(smem, B_KFULL(s)));                                              \
}                                                                                       \
if (i == 0) STAMP(a, 0, 14);                                                            \
i++;                                                                                    \
}
int cur_seg_dummy = 0; (void)cur_seg_dummy;
FETCH_DYN(rvA);
const int c = lane & 7;
int i = 0;
for (;;) {
if (g_n < 0) break;
#define NEXTRV rvB
ISSUE_DYN(rvA)
#undef NEXTRV
if (g_n < 0) break;
#define NEXTRV rvA
ISSUE_DYN(rvB)
#undef NEXTRV
}
#undef ISSUE_DYN
#undef FETCH_DYN
if (!DYNP) {
const int s = i % STAGES;
mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
if (leader) { DESC_X(s) = 0; DESC_Y(s) = DF_EXIT; }
__syncwarp();
mbar_arrive(bar_addr(smem, B_KFULL(s)));
if (leader) mbar_arrive(bar_addr(smem, B_KFULL(s)));
}
STAMP(a, 0, 1);
#if PPH
if (leader && a.dbg) { ((unsigned long long*)a.dbg)[blockIdx.x * 4] = pph_wait; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 1] = clock64() - pph_t0; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 2] = i; }
#endif
if (leader && !NOATOM) {
int sink = pend2;
asm volatile("" :: "r"(sink));
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(gdone) : "memory");
if (old == G - 1) {
asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(gnext) : "memory");
asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(gdone) : "memory");
}
}
}
DEVI void consumer_decode_dyn(const Args& a, uint8_t* smem, const int* seg_start, int h) {
const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const float ksc = *a.ksc, vsc = *a.vsc;
const float c = a.qk_scale * ksc;
GatePre nogate;
nogate.seg = -1;
for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x)
if (ticket(a, smem, sg, h, tid, 1, seg_start[sg + 1] - seg_start[sg] + 1)) finish(a, smem, sg, h, tid, vsc, nogate);
STAMP(a, 1 + h, 15);
int gi = 0;
for (;;) {
{
const int sk = gi % STAGES;
mbar_wait_kf(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
}
const int dx0 = DESC_X(gi % STAGES), dy0 = DESC_Y(gi % STAGES);
if (dy0 & DF_EXIT) break;
if (gi == 0) STAMP(a, 1 + h, 11);
const int seg = dx0;
const int b = seg / HP, kvh = (seg % HP) * 2 + h;
const int seq = a.seq_lens[b];
const int ntl = seg_start[seg + 1] - seg_start[seg];
if (tid < R) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)b * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid) * 64));
uint32_t qa[4];
{
const __nv_bfloat16* qp = a.qkv + (size_t)b * QKV_STRIDE + (kvh * 8 + g) * 64 + 4 * t;
float x[16];
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 4; k++) {
uint2 u = *(const uint2*)(qp + 16 * k);
const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
}
#pragma unroll
for (int k = 0; k < 16; k++) ss += x[k] * x[k];
ss = quad_sum(ss);
const float inv = rsqrtf(ss / 64.f + a.eps);
#pragma unroll
for (int k = 0; k < 4; k++) qa[k] = pack_e4m3x4(x[4 * k] * inv, x[4 * k + 1] * inv, x[4 * k + 2] * inv, x[4 * k + 3] * inv);
}
float m = -INFINITY, l = 0.f;
float o[8][4];
#pragma unroll
for (int nb = 0; nb < 8; nb++) { o[nb][0] = o[nb][1] = o[nb][2] = o[nb][3] = 0.f; }
int npiece = 0, dy = dy0;
for (;;) {
const int sk = gi % STAGES;
if (npiece > 0) {
mbar_wait_kf(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
dy = DESC_Y(sk);
}
const int tt = dy & 0xffffff;
const uint32_t kbase = smem_u32(smem + OFF_RAW + sk * RAW_BYTES);
#if DYNSKEL
if (tt == -5) l += 1.f;
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
npiece++;
gi++;
if (dy & DF_PE) break;
continue;
#endif
float sc[4][4];
#pragma unroll
for (int j = 0; j < 4; j++) {
sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
const int tok = 32 * w + 8 * j + (lane & 7);
const int chunk = 4 * h + (lane >> 3);
uint32_t r0, r1, r2, r3;
ldsm_x4(kbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
mma_e4m3_16832(sc[j], qa[0], 0u, qa[1], 0u, r0, r1);
mma_e4m3_16832(sc[j], qa[2], 0u, qa[3], 0u, r2, r3);
}
float p[8];
const int kb0 = tt * BN + 32 * w + 2 * t;
const bool ragged = (tt + 1) * BN > seq;
#pragma unroll
for (int j = 0; j < 4; j++) {
p[2 * j] = (ragged && kb0 + 8 * j >= seq) ? -INFINITY : sc[j][0];
p[2 * j + 1] = (ragged && kb0 + 8 * j + 1 >= seq) ? -INFINITY : sc[j][1];
}
float mx = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])), fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7]))) * c;
if (__any_sync(FULLMASK, mx > m)) {
mx = warp_quad_max(mx);
const float mn = fmaxf(m, mx);
const float al = ex2(m - ((mn == -INFINITY) ? 0.f : mn));
l *= al;
#pragma unroll
for (int nb = 0; nb < 8; nb++) { o[nb][0] *= al; o[nb][1] *= al; }
m = mn;
}
const float bb = 8.f - ((m == -INFINITY) ? 0.f : m);
#pragma unroll
for (int e = 0; e < 8; e++) { p[e] = ex2(fmaf(p[e], c, bb)); l += p[e]; }
const uint32_t pa0 = pack_e4m3x4(p[0], p[1], p[2], p[3]);
const uint32_t pa2 = pack_e4m3x4(p[4], p[5], p[6], p[7]);
const uint32_t vbase = kbase + 16384;
#pragma unroll
for (int dc = 0; dc < 4; dc++) {
const int tok = 32 * w + 8 * (lane >> 3) + (lane & 7);
const int chunk = 4 * h + dc;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
mma_e4m3_16832(o[2 * dc], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x6420), prmt(r2, r3, 0x6420));
mma_e4m3_16832(o[2 * dc + 1], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x7531), prmt(r2, r3, 0x7531));
}
{   // C112 (A4 E521, DL port): release the stage only after the PV HMMAs: arrive address + (dep & 0)
uint32_t zlt, zgt;
asm("mov.u32 %0, %%lanemask_lt;" : "=r"(zlt));
asm("mov.u32 %0, %%lanemask_gt;" : "=r"(zgt));
const uint32_t dep = (__float_as_uint(o[0][0]) ^ __float_as_uint(o[2][0]) ^ __float_as_uint(o[4][0]) ^
__float_as_uint(o[6][0])) & zlt & zgt;
__syncwarp();
if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)) + dep);
}
npiece++;
gi++;
if (dy & DF_PE) break;
}
l = quad_sum(l);
const float scl = ex2(m - 8.f - RREF_C);
float* sw = (float*)(smem + OFF_Q) + h * (4 * 8 * 64 + 32);
#pragma unroll
for (int dc = 0; dc < 4; dc++)
*(float4*)(sw + (w * 8 + g) * 64 + 16 * dc + 4 * t) =
make_float4(o[2 * dc][0] * scl, o[2 * dc + 1][0] * scl, o[2 * dc][1] * scl, o[2 * dc + 1][1] * scl);
if (t == 0) sw[4 * 8 * 64 + w * 8 + g] = l * scl;
named_sync(1 + h, 128);
const int slot = seg * 2 + h;
{
const int e = tid * 4;
float4 v0 = *(float4*)(sw + e), v1 = *(float4*)(sw + 512 + e), v2 = *(float4*)(sw + 1024 + e), v3 = *(float4*)(sw + 1536 + e);
float* dst = acc_o_of(a, slot) + e;
red_add_v4(dst, v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y, v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
if (tid < 8) {
const float* sl = sw + 4 * 8 * 64;
red_add_f32(acc_l_of(a, slot) + tid, sl[tid] + sl[8 + tid] + sl[16 + tid] + sl[24 + tid]);
}
}
if (ticket(a, smem, seg, h, tid, npiece, ntl + 1)) finish(a, smem, seg, h, tid, vsc, nogate);
named_sync(1 + h, 128);
}
STAMP(a, 1 + h, 2);
STAMP(a, 1 + h, 5);
}
#endif
#if L == 1 && D1F == 2
DEVI void d1f_schedule(const Args& a, int* sched, int* seg_start, int tid) {
int carry = 0;
if (tid == 0) seg_start[0] = 0;
for (int base = 0; base < a.nseg; base += 32) {
const int sgi = base + tid;
int v = sgi < a.nseg ? seg_tiles(a.seq_lens, sgi) : 0;
#pragma unroll
for (int m = 1; m < 32; m <<= 1) { int u = __shfl_up_sync(FULLMASK, v, m); if (tid >= m) v += u; }
if (sgi < a.nseg) seg_start[sgi + 1] = carry + v;
carry += __shfl_sync(FULLMASK, v, 31);
}
const int NT = carry, G = gridDim.x, cta = blockIdx.x;
__syncwarp();
auto real_of = [&](int v) -> int {
if (WPAD == 0) return v;
int sg = 0;
for (int base = 0; base < a.nseg; base += 32) {
const int sgi = base + tid;
sg += __popc(__ballot_sync(FULLMASK, sgi < a.nseg && seg_start[sgi + 1] + WPAD * sgi <= v));
}
if (sg >= a.nseg) return NT;
const int vs = seg_start[sg] + WPAD * max(sg - 1, 0);
return seg_start[sg] + max(0, v - vs - (sg > 0 ? WPAD : 0));
};
const int padn = (L == 1 && NTPAD && a.nseg == 1) ? NTPAD : 0;
const int NTV = NT + WPAD * max(a.nseg - 1, 0) + padn;
const int lo = max(0, real_of((int)((unsigned)(cta * NTV) / (unsigned)G)) - padn);
const int hi = cta + 1 == G ? NT : max(0, real_of((int)((unsigned)((cta + 1) * NTV) / (unsigned)G)) - padn);
int seg0 = 0;
for (int base = 0; base < a.nseg; base += 32) {
const int sgi = base + tid;
const bool before = sgi < a.nseg && seg_start[sgi + 1] <= lo;
seg0 += __popc(__ballot_sync(FULLMASK, before));
}
if (tid == 0) {
sched[0] = lo; sched[1] = hi; sched[2] = seg0; sched[3] = lo - seg_start[min(seg0, a.nseg)];
if (a.nseg == 1) seg_start[2] = a.seq_lens[0];
}
}
extern "C" __global__ void __launch_bounds__(384, 1) a4_full(Args a) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
#if defined(D1PDL) && D1PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
int* sched = (int*)(smem + OFF_SCHED);
int* seg_start = sched + 4;
const int tid = threadIdx.x;
STAMP(a, tid >> 7, 0);
const int wg = tid >> 7;
if (tid == 0) {
for (int s = 0; s < STAGES; s++) {
mbar_init(bar_addr(smem, B_KFULL(s)), 32 * GW);
mbar_init(bar_addr(smem, B_EMPTY(s)), 8);
#if KVSPLIT
mbar_init(bar_addr(smem, B_VLAND(s)), 32 * GW);
#endif
}
mbar_init(bar_addr(smem, B_VFULL(0)), 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
if (wg == 0) {
const int sq_real = __ldcg(a.seq_lens);
int rg[D1NT];
const int sqg = a.seq_guess;
const int ntg = max(1, ceil_div(max(sqg, 1), BN));
const int padg = (NTPAD && a.nseg == 1) ? NTPAD : 0;
int lo_g = max(0, (int)((unsigned)(blockIdx.x * (ntg + padg)) / (unsigned)gridDim.x) - padg);
int n_g = max(0, (int)((unsigned)((blockIdx.x + 1) * (ntg + padg)) / (unsigned)gridDim.x) - padg) - lo_g;
int tok0 = lo_g * BN, tend = sqg;
#if TSPLIT
if (a.nseg == 1 && sqg >= (int)gridDim.x) {
tok0 = (int)((unsigned)(blockIdx.x * sqg) / gridDim.x);
tend = (int)((unsigned)((blockIdx.x + 1) * sqg) / gridDim.x);
n_g = ceil_div(tend - tok0, BN);
}
#endif
const int w = tid >> 5, lane = tid & 31;
#pragma unroll
for (int k = 0; k < D1NT; k++) {
const int tok = tok0 + k * BN + 32 * w + lane;
rg[k] = (int)0x80000000;
if (k < n_g && sqg > 0) {
const int row = a.pt[min(tok, tend - 1)];
rg[k] = tok < tend ? row : (row | (int)0x80000000);
}
}
reg_dealloc<PREG>();
const bool fast = (PAGE == 1) && (a.nseg == 1) && (sq_real == sqg) && (sqg > 0) && (n_g <= D1NT);
if (fast) {
const int c = lane & 7;
#pragma unroll
for (int i = 0; i < D1NT; i++) {
if (i < n_g) {
const int s = i % STAGES;
if (PACE && i >= PACE) mbar_wait(bar_addr(smem, B_KFULL((i - PACE) % STAGES)), ((i - PACE) / STAGES) & 1);
mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#if KVSPLIT
#pragma unroll
for (int j = 0; j < 8; j++) {
const int tw = 4 * j + (lane >> 3);
const int rr = __shfl_sync(FULLMASK, rg[i], tw);
const int r = 32 * w + tw;
cp_async16(kdst + r * 128 + ((c ^ (r & 7)) << 4), a.kc + (size_t)(rr & 0x7fffffff) * ROWB + c * 16, rr >= 0 ? 16 : 0);
}
cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
#pragma unroll
for (int j = 0; j < 8; j++) {
const int tw = 4 * j + (lane >> 3);
const int rr = __shfl_sync(FULLMASK, rg[i], tw);
const int r = 32 * w + tw;
cp_async16(kdst + 16384 + r * 128 + ((c ^ (r & 7)) << 4), a.vc + (size_t)(rr & 0x7fffffff) * ROWB + c * 16, rr >= 0 ? 16 : 0);
}
cp_async_arrive_noinc(bar_addr(smem, B_VLAND(s)));
#else
#pragma unroll
for (int j = 0; j < 8; j++) {
const int tw = 4 * j + (lane >> 3);
const int rr = __shfl_sync(FULLMASK, rg[i], tw);
const int r = 32 * w + tw;
const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + c * 16;
const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
const int sz = rr >= 0 ? 16 : 0;
cp_async16(kdst + off, a.kc + src, sz);
cp_async16(kdst + 16384 + off, a.vc + src, sz);
}
cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
#endif
if (i == 0) STAMP(a, 0, 14);
}
}
STAMP(a, 0, 1);
} else {
mbar_wait(bar_addr(smem, B_VFULL(0)), 0);
const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
const int n = hi - lo;
if (n > 0 && w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
}
} else {
const int h = wg - 1, ctid = tid - 128 * wg;
if (wg == 2 && ctid < 32) {
d1f_schedule(a, sched, seg_start, ctid);
STAMP(a, 0, 13);
__syncwarp();
if (ctid == 0) mbar_arrive(bar_addr(smem, B_VFULL(0)));
}
{
const float ksc = *a.ksc, vsc = *a.vsc;
for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x) newtok_partial(a, smem, sg, h, ctid, a.qk_scale * ksc, ksc, vsc);
}
STAMP(a, 1 + h, 10);
named_sync(4, 256);
reg_alloc<CREG>();
const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
const int n = hi - lo;
(void)lo;
#if TSPLIT
{
const int sq = a.nseg == 1 ? seg_start[2] : -1, sqg = a.seq_guess;
const int tok0 = (int)((unsigned)(blockIdx.x * sqg) / gridDim.x);
const int tend = (int)((unsigned)((blockIdx.x + 1) * sqg) / gridDim.x);
if (PAGE == 1 && a.nseg == 1 && sq == sqg && sqg >= (int)gridDim.x && ceil_div(tend - tok0, BN) <= D1NT) {
consumer_decode(a, smem, seg_start, 0, 0, ceil_div(tend - tok0, BN), h, tend - tok0);
return;
}
}
#endif
consumer_decode(a, smem, seg_start, seg0, t0, n, h);
}
}
#else
extern "C" __global__ void __launch_bounds__(NTHR, 1) a4_full(Args a) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
#if defined(D1PDL) && D1PDL
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
int* sched = (int*)(smem + OFF_SCHED);
int* seg_start = sched + 4;
const int tid = threadIdx.x;
STAMP(a, tid >> 7, 0);
const int wg = tid >> 7;
if (wg == 0) {
#if L == 1 && D1F
int rg[D1NT];
const int sqg = a.seq_guess;
const int ntg = max(1, ceil_div(sqg, BN));
const int padg = (NTPAD && a.nseg == 1) ? NTPAD : 0;
const int lo_g = max(0, (int)((unsigned)(blockIdx.x * (ntg + padg)) / (unsigned)gridDim.x) - padg);
const int n_g = max(0, (int)((unsigned)((blockIdx.x + 1) * (ntg + padg)) / (unsigned)gridDim.x) - padg) - lo_g;
#pragma unroll
for (int k = 0; k < D1NT; k++) {
const int tok = (lo_g + k) * BN + (tid >> 5) * 32 + (tid & 31);
rg[k] = (int)0x80000000;
if (k < n_g && sqg > 0) {
const int row = a.pt[min(tok, sqg - 1)];
rg[k] = tok < sqg ? row : (row | (int)0x80000000);
}
}
#endif
if (tid < 32) {
int carry = 0;
if (tid == 0) seg_start[0] = 0;
for (int base = 0; base < a.nseg; base += 32) {
const int sgi = base + tid;
int v = sgi < a.nseg ? seg_tiles(a.seq_lens, sgi) : 0;
#pragma unroll
for (int m = 1; m < 32; m <<= 1) { int u = __shfl_up_sync(FULLMASK, v, m); if (tid >= m) v += u; }
if (sgi < a.nseg) seg_start[sgi + 1] = carry + v;
carry += __shfl_sync(FULLMASK, v, 31);
}
const int NT = carry, G = gridDim.x, cta = blockIdx.x;
__syncwarp();
auto real_of = [&](int v) -> int {
if (WPAD == 0) return v;
int sg = 0;
for (int base = 0; base < a.nseg; base += 32) {
const int sgi = base + tid;
sg += __popc(__ballot_sync(FULLMASK, sgi < a.nseg && seg_start[sgi + 1] + WPAD * sgi <= v));
}
if (sg >= a.nseg) return NT;
const int vs = seg_start[sg] + WPAD * max(sg - 1, 0);
return seg_start[sg] + max(0, v - vs - (sg > 0 ? WPAD : 0));
};
const int padn = (L == 1 && NTPAD && a.nseg == 1) ? NTPAD : 0;
const int NTV = NT + WPAD * max(a.nseg - 1, 0) + padn;
const int lo = max(0, real_of((int)((unsigned)(cta * NTV) / (unsigned)G)) - padn);
const int hi = cta + 1 == G ? NT : max(0, real_of((int)((unsigned)((cta + 1) * NTV) / (unsigned)G)) - padn);
int seg0 = 0;
for (int base = 0; base < a.nseg; base += 32) {
const int sgi = base + tid;
const bool before = sgi < a.nseg && seg_start[sgi + 1] <= lo;
seg0 += __popc(__ballot_sync(FULLMASK, before));
}
if (tid == 0) {
sched[0] = lo; sched[1] = hi; sched[2] = seg0; sched[3] = lo - seg_start[min(seg0, a.nseg)];
for (int s = 0; s < STAGES; s++) {
mbar_init(bar_addr(smem, B_KFULL(s)), 32 * GW + ((L == 1 && ((DYN && !DYNP) || XARR)) ? 1 : 0));
mbar_init(bar_addr(smem, B_EMPTY(s)), (L == 8 && !VTCONS) ? NTRW + 8 : 8);
}
for (int v = 0; v < NVT; v++) {
mbar_init(bar_addr(smem, B_VFULL(v)), NTRW);
mbar_init(bar_addr(smem, B_VTEMPTY(v)), 8);
mbar_init(bar_addr(smem, B_VTRDY(v, 0)), 128);
mbar_init(bar_addr(smem, B_VTRDY(v, 1)), 128);
}
#if L == 1 && BSORT
mbar_init(bar_addr(smem, B_SORTED), BSORT == 2 ? 256 : 128);
#if BSORT == 2
mbar_init(bar_addr(smem, B_KEYS), 1);
#endif
#endif
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
}
named_sync(3, 128);
STAMP(a, 0, 13);
#ifdef TIMELINE
if (tid == 0) { uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); ((unsigned long long*)a.dbg)[(blockIdx.x * 3) * 16 + 15] = sm + 1; }
#endif
asm volatile("bar.arrive 4, %0;\n" :: "n"(NTHR) : "memory");
reg_dealloc<PREG>();
const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
const int n = hi - lo;
PROG(a, 2);
if (n > 0) {
const int w = tid >> 5, lane = tid & 31;
#if L == 8
if (w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
else if (GW == 2) transposer(a, smem, n, w - GW, lane);
STAMP(a, 0, 1);
#elif DYN
(void)n;
#elif BSORT
if (w < GW) gather_sorted(a, smem, seg_start, seg0, t0, n, w, lane);
#elif D1F
const bool ok = (a.nseg == 1) && (__ldcg(a.seq_lens) == sqg) && (n == n_g) && (n <= D1NT) && (seg0 == 0) && (t0 == lo_g);
if (ok) {
const int c = lane & 7;
#pragma unroll
for (int i = 0; i < D1NT; i++) {
if (i < n) {
const int s = i % STAGES;
mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#pragma unroll
for (int j = 0; j < 8; j++) {
const int tw = 4 * j + (lane >> 3);
const int rr = __shfl_sync(FULLMASK, rg[i], tw);
const int r = 32 * w + tw;
const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + c * 16;
const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
const int sz = rr >= 0 ? 16 : 0;
cp_async16(kdst + off, a.kc + src, sz);
cp_async16(kdst + 16384 + off, a.vc + src, sz);
}
cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
if (i == 0) STAMP(a, 0, 14);
}
}
STAMP(a, 0, 1);
} else if (w < GW) {
gather(a, smem, seg_start, seg0, t0, n, w, lane);
}
#else
if (w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
#endif
}
#if L == 1 && DYN
#if DYNBASEG
if (n > 0) gather(a, smem, seg_start, seg0, t0, n, tid >> 5, tid & 31);
#else
gather_dyn(a, smem, seg_start, tid >> 5, tid & 31);
#endif
#endif
PROG(a, 999);
#if L == 1 && BSORT == 1
} else if (wg == 3) {
named_sync(4, NTHR);
#if SREG < 128
reg_dealloc<SREG>();
#elif SREG > 128
reg_alloc<SREG>();
#endif
const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
sorter(a, smem, seg_start, seg0, t0, hi - lo, tid - 384);
#endif
} else {
const int h = wg - 1, ctid = tid - 128 * wg;
#if !SKEL && DBGC != 4 && DBGC != 1
{
const float ksc = *a.ksc, vsc = *a.vsc;
for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x) newtok_partial(a, smem, sg, h, ctid, a.qk_scale * ksc, ksc, vsc);
}
#endif
STAMP(a, 1 + h, 10);
named_sync(4, NTHR);
reg_alloc<CREG>();
const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
const int n = hi - lo;
#if L == 1 && BSORT == 2
csort(a, smem, seg_start, seg0, t0, n, tid - 128);
#endif
PROG(a, 3);
#if L == 8
consumer_verify(a, smem, seg_start, seg0, t0, n, h, lo);
#elif (DYN && !DYNP) || XARR == 2
(void)lo; (void)seg0; (void)t0; (void)n;
consumer_decode_dyn(a, smem, seg_start, h);
#else
consumer_decode(a, smem, seg_start, seg0, t0, n, h);
#endif
PROG(a, 999);
}
}
#endif
"""
_s1d_SRC = _s1d_HELPERS + _s1d_KERNEL
_s1d_SRC_ATW = _s1d_SRC.replace('__launch_bounds__(384, 1) a4_full(Args a) {\nextern __shared__ __align__(1024) uint8_t smem_raw[];\n#if defined(D1PDL) && D1PDL\nasm volatile("griddepcontrol.wait;" ::: "memory");\nasm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n', '__launch_bounds__(384, 1) a4_full(Args a) {\nextern __shared__ __align__(1024) uint8_t smem_raw[];\n#if D1PDL == 2\nasm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#elif defined(D1PDL) && D1PDL\nasm volatile("griddepcontrol.wait;" ::: "memory");\nasm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n').replace('mbar_arrive(bar_addr(smem, B_VFULL(0)));\n}\n{\nconst float ksc', 'mbar_arrive(bar_addr(smem, B_VFULL(0)));\n}\n#if D1PDL == 2\nasm volatile("griddepcontrol.wait;" ::: "memory");   // AT2 D1W\n#endif\n{\nconst float ksc')
_s1d_SRC_ATN = _s1d_SRC_ATW.replace('int nbands; int seq_guess;\n};', 'int nbands; int seq_guess;\nconst int* d1c; int* d1par;   // AT2 D1NF\n};').replace('#endif\nuint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);\nint* sched = (int*)(smem + OFF_SCHED);\nint* seg_start = sched + 4;\nconst int tid = threadIdx.x;\nSTAMP(a, tid >> 7, 0);\nconst int wg = tid >> 7;\nif (tid == 0) {\nfor (int s = 0; s < STAGES; s++) {\nmbar_init(bar_addr(smem, B_KFULL(s)), 32 * GW);', "#endif\nuint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);\n{   // AT2 D1NF: this call's parity region 2 + par of the acc workspace; CTA 0 publishes par for fp_k\nconst int par_ = (*a.d1c) & 1;\na.acc_o += (size_t)(2 + par_) * a.nseg * 2 * R * 64;\na.acc_l += (size_t)(2 + par_) * a.nseg * 2 * R;\nif (blockIdx.x == 0 && threadIdx.x == 0) *a.d1par = par_;\n}\nint* sched = (int*)(smem + OFF_SCHED);\nint* seg_start = sched + 4;\nconst int tid = threadIdx.x;\nSTAMP(a, tid >> 7, 0);\nconst int wg = tid >> 7;\nif (tid == 0) {\nfor (int s = 0; s < STAGES; s++) {\nmbar_init(bar_addr(smem, B_KFULL(s)), 32 * GW);").replace('if (!fold)\nfor (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x)\nif (ticket(a, smem, sg, h, tid, 1, seg_start[sg + 1] - seg_start[sg] + 1)) finish(a, smem, sg, h, tid, vsc, nogate);', '(void)fold;   // AT2 D1NF: no newtok ticket (its partial was red.added by newtok_partial)').replace('if (ticket(a, smem, seg, h, tid, (tlen > 0 ? 1 : npiece) + ((i == n) ? fold : 0), tlen > 0 ? (int)gridDim.x + 1 : ntl + 1)) { PROG(a, 300000 + seg); if (i == n) STAMP(a, 1 + h, 3); finish(a, smem, seg, h, tid, vsc, nogate); if (i == n) STAMP(a, 1 + h, 4); }', '/* AT2 D1NF: no ticket / finisher: fp_k finalizes att from the acc sums */')
_S1D_STAGES = 3
_S1D_DEFS = {'D1F': 2, 'PACE': 2, 'FENCEK': 2, 'NTFOLD': 1, 'KVSPLIT': 1}
_s1d_WS = {}
_S1D_READY = {}
def _s1d_kernel(HQ, HKV, PAGE, pdl=False):
 defines = dict(L=1, HQ=HQ, HKV=HKV, PAGE=PAGE, STAGES=_S1D_STAGES, NVT=2, LAG=2, SKEL=0, DBGP=0, DBGC=0, TBATCH=0,
       COLDNI=0, TPF=0, NEWEARLY=1, GPRE=1, VBULK=0, DBGX=0, PHASES=0, PINGPONG=0, VTCONS=0, TRLDSM=1, F16S=0,
       WPAD=0, VPLAIN=0, PREG=56, CREG=224, RREF_C=f"{_a4_RREF}f", GW=4)
 defines.update(_S1D_DEFS)
 if pdl:
  defines["D1PDL"] = 1
  if _AT_SMALL & 1:
   return _a4rt_build(_s1d_SRC_ATN if _AT_D1NF_ST["on"] else _s1d_SRC_ATW, "a4_full", dict(defines, D1PDL=2, STAGES=_at_s1d_st(pdl)))
 return _a4rt_build(_s1d_SRC, "a4_full", defines)
def _at_s1d_st(pdl):
 return 5 if pdl and (_AT_SMALL & 9) == 9 else _S1D_STAGES
def _at_d1nf_ws(dev, acc_o, acc_l):
 if not _AT_D1NF_ST["on"]:
  return 0, 0
 assert acc_o.numel() >= 4 * 1024 and acc_l.numel() >= 4 * 16
 w = _AT_D1NF_WS.get(str(dev))
 if w is None:
  w = _AT_D1NF_WS[str(dev)] = torch.zeros(4, dtype=torch.int32, device=dev)
 _AT_D1NF_ST["ws"] = (acc_o, acc_l, w)
 return w.data_ptr(), w.data_ptr() + 4
def _at_d1nf_prepare(stamp):
 global _AT_SMALL
 _fp_compile(False, d1nf=True)
 if stamp:
  _fp_compile(True, d1nf=True)
 sv = (_AT_SMALL, _AT_D1NF_ST["on"])
 try:
  _AT_SMALL, _AT_D1NF_ST["on"] = 1025, True
  _s1d_kernel(16, 2, 1, True)
 finally:
  _AT_SMALL, _AT_D1NF_ST["on"] = sv
def _s1d_eligible(cfg):
 if not (cfg["q_len"] == 1 and cfg["batch"] == 1 and cfg["window"] == 0 and cfg["head_dim"] == 64
   and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["page_size"] == 1):
  return False
 key = (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"])
 if key not in _S1D_READY:
  ok = _A4_IMPORT_OK
  if ok:
   try:
    _s1d_kernel(*key)
   except Exception as e:
    print(f"[s1d] NVRTC build/load failed ({str(e).splitlines()[0][:160]!r}); decode-1 full keeps the A4 path")
    ok = False
  _S1D_READY[key] = ok
 return _S1D_READY[key]
def _s1d_decode1(data):
    import ctypes
    cfg = data["config"]
    HQ, HKV = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    dev = qkv.device
    k = _s1d_kernel(HQ, HKV, cfg["page_size"], _ATTN_PDL)
    G = _a4_num_sms(dev)
    key = str(dev)
    ws = _s1d_WS.get(key)
    if ws is None:
        ws = (torch.zeros(64 * 2 * 64 * 64, dtype=torch.float32, device=dev), torch.zeros(4096 * 64, dtype=torch.float32, device=dev),
              torch.zeros(4096, dtype=torch.int32, device=dev))
        _s1d_WS[key] = ws
    acc_o, acc_l, cnt = ws
    out = torch.empty((1, 1, HQ * 64), dtype=torch.bfloat16, device=dev)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    class A(ctypes.Structure):
        _fields_ = [("qkv", ctypes.c_uint64), ("seq", ctypes.c_uint64), ("pt", ctypes.c_uint64), ("loc", ctypes.c_uint64),
                    ("kc", ctypes.c_uint64), ("vc", ctypes.c_uint64), ("ksc", ctypes.c_uint64), ("vsc", ctypes.c_uint64),
                    ("out", ctypes.c_uint64), ("acc_o", ctypes.c_uint64), ("acc_l", ctypes.c_uint64),
                    ("cnt", ctypes.c_uint64), ("pt_stride", ctypes.c_int32), ("nseg", ctypes.c_int32),
                    ("qk_scale", ctypes.c_float), ("eps", ctypes.c_float), ("dbg", ctypes.c_uint64),
                    ("ncopy", ctypes.c_int32), ("part_o", ctypes.c_uint64), ("part_l", ctypes.c_uint64),
                    ("nbands", ctypes.c_int32), ("seq_guess", ctypes.c_int32), ("d1c", ctypes.c_uint64), ("d1par", ctypes.c_uint64)]
    args = A(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["page_table"].data_ptr(), data["cache_loc"].data_ptr(),
             data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
             data["v_scale"].data_ptr(), out.data_ptr(), acc_o.data_ptr(), acc_l.data_ptr(), cnt.data_ptr(),
             data["page_table"].stride(0), HKV // 2, qk_scale, 1e-5, 0, 1, 0, 0, 0,
             data["page_table"].shape[1] * cfg["page_size"] - 1, *_at_d1nf_ws(dev, acc_o, acc_l))
    smem = _at_s1d_st(_ATTN_PDL) * 32768 + 17408 + 2048 + 512 + 256 + 16 + 4 * 1025 + 1024
    k.launch((G,), (384,), smem, [args], pdl=_ATTN_PDL)
    return out
_s1d_base_kernel_fn = _ie_kf0
def _ie_kf1(data, pdl=False):
 if _s1d_eligible(data["config"]):
  return _s1d_decode1(data)
 return _s1d_base_kernel_fn(data, pdl)
def _ie_kf2(data, pdl=False):
 return _ie_kf1(data, pdl)
_S1CC = {"done": False, "cap": {}, "ready": {}}
_S1CC_CL4 = (4, 1, 320, 1)
_S1CC_VB = (13,16)
def _s1cc_clusters(k, block, smem, cluster):
 k.set_smem(smem)
 if cluster > 8:
  _a4rt_check(cu.cuFuncSetAttribute(k.fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
     "non-portable cluster")
 c = cu.CUlaunchConfig()
 c.gridDimX, c.gridDimY, c.gridDimZ = cluster * 256, 1, 1
 c.blockDimX, c.blockDimY, c.blockDimZ = block, 1, 1
 c.sharedMemBytes = smem
 at = cu.CUlaunchAttribute()
 at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
 at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = cluster, 1, 1
 c.attrs = [at]
 c.numAttrs = 1
 res = cu.cuOccupancyMaxActiveClusters(k.fn, c)
 if int(res[0]) != 0:
  raise RuntimeError(f"cuOccupancyMaxActiveClusters failed: {res[0]}")
 return int(res[1])
def _s1cc_probe(dev):
 import time
 t0 = time.time()
 props = torch.cuda.get_device_properties(dev)
 parts = []
 for name, L, conf in (("v-CL16x128b", 8, (16, 1, 128, 1)), ("v-CL8x128", 8, (8, 1, 128, 0)), ("v-CL4x320b", 8, _S1CC_CL4),
        ("v-CL2x320b", 8, (2, 1, 320, 1))):
  try:
   CL, HG, NT = conf[:3]
   k = _a5_get_kernel(L, CL, HG, NT, 1, False, False, *conf[3:])
   n = _s1cc_clusters(k, NT, _a5_smem_bytes(L, CL, HG, NT), CL)
   _S1CC["cap"][conf] = n
   parts.append(f"{name} {n}")
  except Exception as e:
   parts.append(f"{name} ERR {str(e).splitlines()[0][:60]!r}")
 try:
  k = _a4d_get_kernel(32, 1, False, False)
  n = _s1cc_clusters(k, 256, _a4d_smem_bytes(), 16)
  _S1CC["cap"]["a4d"] = n
  parts.append(f"d-A4D-CL16x256 {n}")
 except Exception as e:
  parts.append(f"d-A4D ERR {str(e).splitlines()[0][:60]!r}")
 cap4 = _S1CC["cap"].get(_S1CC_CL4, 0)
 routed = [b for b in range(_S1CC_VB[0], _S1CC_VB[1] + 1) if cap4 >= 2 * b]
 print(f"[s1cc] {props.name} {props.multi_processor_count} SMs, max co-resident clusters: " + " | ".join(parts)
    + f" | needs: v16 32 (CL4/16) d32 32 (A4D) | verify sliding to CL4 for B {routed if routed else 'none'}"
    + f" ({time.time() - t0:.1f} s)", flush=True)
def _s1cc_maybe_probe(dev):
 try:
  if torch.cuda.is_current_stream_capturing():
   return
 except Exception:
  return
 _S1CC["done"] = True
 try:
  if _A4_IMPORT_OK:
   _s1cc_probe(dev)
 except Exception as e:
  _S1CC["cap"].clear()
  print(f"[s1cc] capacity probe failed ({str(e).splitlines()[0][:160]!r}); today's routes kept", flush=True)
def _s1cc_ready(page):
 if page not in _S1CC["ready"]:
  ok = True
  try:
   for pdl in (False, True):
    _a5_get_kernel(8, *_S1CC_CL4[:3], page, pdl, False, *_S1CC_CL4[3:])
  except Exception as e:
   print(f"[s1cc] CL4 build failed ({str(e).splitlines()[0][:160]!r}); today's route kept", flush=True)
   ok = False
  _S1CC["ready"][page] = ok
 return _S1CC["ready"][page]
_s1cc_base_kernel_fn = _ie_kf2
def _ie_dispatch(data, pdl=False):
 global _ATTN_PDL
 _ATTN_PDL = bool(pdl)
 if not _S1CC["done"]:
  _s1cc_maybe_probe(data["qkv"].device)
 cfg = data["config"]
 B = cfg["batch"]
 if (cfg["q_len"] == 8 and cfg["window"] == 2048 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16
   and cfg["num_kv_heads"] == 2 and _S1CC_VB[0] <= B <= _S1CC_VB[1]
   and _S1CC["cap"].get(_S1CC_CL4, 0) >= 2 * B and _s1cc_ready(cfg["page_size"])):
  return _a5_sliding(data, _S1CC_CL4, bool(pdl))
 return _s1cc_base_kernel_fn(data, pdl)
def _attn_kernel_fn(data, pdl=False):
 return _ie_dispatch(data, pdl)
_cg_SRC = r"""
typedef unsigned short bf16_t;
typedef unsigned int u32;
__device__ __forceinline__ float bf2f(bf16_t v) { return __uint_as_float(((u32)v) << 16); }
__device__ __forceinline__ bf16_t f2bf(float f) {
u32 u = __float_as_uint(f);
u += 0x7fffu + ((u >> 16) & 1u);
return (bf16_t)(u >> 16);
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ u32 cl_rank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ u32 smem_addr(const void* p) {
u32 a; asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p)); return a;
}
__device__ __forceinline__ float ld_cluster(u32 local_addr, u32 rank) {
u32 ra; float v;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(local_addr), "r"(rank));
asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(ra) : "memory");
return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
return v;
}
__device__ __forceinline__ void ld8bf(const bf16_t* p, float* o) {
uint4 v = *reinterpret_cast<const uint4*>(p);
u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int i = 0; i < 4; ++i) { o[2 * i] = __uint_as_float(w[i] << 16); o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
}
__device__ __forceinline__ void st8bf(bf16_t* p, const float* f) {
u32 w[4];
#pragma unroll
for (int i = 0; i < 4; ++i) w[i] = (u32)f2bf(f[2 * i]) | ((u32)f2bf(f[2 * i + 1]) << 16);
*reinterpret_cast<uint4*>(p) = make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ void ld8bf_cg(const bf16_t* p, float* o) {
uint4 v = __ldcg(reinterpret_cast<const uint4*>(p));
u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int i = 0; i < 4; ++i) { o[2 * i] = __uint_as_float(w[i] << 16); o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
}
__device__ __forceinline__ void ld4f_cg(const float* p, float* o) {
float4 v = __ldcg(reinterpret_cast<const float4*>(p)); o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
}
__device__ __forceinline__ void ld4f(const float* p, float* o) {
float4 v = *reinterpret_cast<const float4*>(p); o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
}
__device__ __forceinline__ void st4f(float* p, const float* f) {
*reinterpret_cast<float4*>(p) = make_float4(f[0], f[1], f[2], f[3]);
}
extern "C" __global__ void __launch_bounds__(RNT) resid_k(
const bf16_t* __restrict__ br, const float* __restrict__ s, const float* __restrict__ al,
const float* __restrict__ be, const bf16_t* __restrict__ bw, const bf16_t* __restrict__ ow,
float* __restrict__ s_out, bf16_t* __restrict__ h_out, int nu, float eps, float eps_post, int pdl, int has_bw)
{
constexpr int H = RH, NT = RNT, C = RC, PER = 8;
__shared__ float red[NT / 32][4];
__shared__ float tot[4];
const int row = blockIdx.x / C;
const u32 rk = cl_rank();
const int c0 = (int)rk * (NT * PER) + threadIdx.x * PER;
const long rb = (long)row * H;
float sv[PER], alv[PER], bev[PER], owv[PER], bwv[PER];
ld4f(s + rb + c0, sv); ld4f(s + rb + c0 + 4, sv + 4);
ld4f(al + c0, alv); ld4f(al + c0 + 4, alv + 4);
ld4f(be + c0, bev); ld4f(be + c0 + 4, bev + 4);
ld8bf(ow + c0, owv);
if (has_bw) ld8bf(bw + c0, bwv);
if (pdl) { pdl_wait(); pdl_trigger(); }
float x[PER];
if (c0 < nu) {
ld8bf_cg(br + (long)row * nu + c0, x);
if (has_bw) {
#pragma unroll
for (int i = 0; i < PER; ++i) x[i] *= 1.0f + bwv[i];
}
} else {
#pragma unroll
for (int i = 0; i < PER; ++i) x[i] = 0.0f;
}
float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
for (int i = 0; i < PER; ++i) {
float a = alv[i] * sv[i], b = bev[i] * x[i];
p0 += x[i] * x[i]; p1 += a * a; p2 += a * b; p3 += b * b;
}
p0 = warp_sum(p0); p1 = warp_sum(p1); p2 = warp_sum(p2); p3 = warp_sum(p3);
const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
if (lane == 0) { red[wid][0] = p0; red[wid][1] = p1; red[wid][2] = p2; red[wid][3] = p3; }
__syncthreads();
if (threadIdx.x < 4) {
float v = 0.f;
#pragma unroll
for (int w = 0; w < NT / 32; ++w) v += red[w][threadIdx.x];
tot[threadIdx.x] = v;
}
cl_arrive(); cl_wait();
float S[4];
{
float v = 0.f;
if (wid == 0 && lane < 4 * C) v = ld_cluster(smem_addr(&tot[lane & 3]), (u32)(lane >> 2));
#pragma unroll
for (int o = 4; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (wid == 0 && lane < 4) red[0][lane] = v;
}
cl_arrive();
__syncthreads();
S[0] = red[0][0]; S[1] = red[0][1]; S[2] = red[0][2]; S[3] = red[0][3];
const float rx = rsqrtf(S[0] * (1.0f / H) + eps_post);
const float ss = S[1] + 2.0f * rx * S[2] + rx * rx * S[3];
const float rs = rsqrtf(ss * (1.0f / H) + eps);
float sn[PER], hv[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) {
sn[i] = alv[i] * sv[i] + bev[i] * x[i] * rx;
hv[i] = sn[i] * rs * (1.0f + owv[i]);
}
st4f(s_out + rb + c0, sn); st4f(s_out + rb + c0 + 4, sn + 4);
st8bf(h_out + rb + c0, hv);
cl_wait();
}
extern "C" __global__ void __launch_bounds__(FNT) fin_k(
const float* __restrict__ y, const int* __restrict__ pos, const float* __restrict__ w,
const bf16_t* __restrict__ pw, bf16_t* __restrict__ out, float eps, int pdl)
{
constexpr int H = 4096, NT = FNT, C = FC, PER = FPER;
__shared__ float red[NT / 32][8];
__shared__ float tot[8];
const int t = blockIdx.x / C;
const u32 rk = cl_rank();
const int c0 = (int)rk * (NT * PER) + threadIdx.x * PER;
float pwv[PER];
#pragma unroll
for (int i = 0; i < PER; i += 8) ld8bf(pw + c0 + i, pwv + i);
if (pdl) { pdl_wait(); pdl_trigger(); }
int ps[8]; float ws[8];
#pragma unroll
for (int k = 0; k < 8; ++k) { ps[k] = __ldcg(pos + t * 8 + k); ws[k] = __ldcg(w + t * 8 + k); }
float yv[8][PER];
float pss[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
pss[k] = 0.f;
if (ps[k] >= 0) {
const float* yp = y + (long)ps[k] * H + c0;
#pragma unroll
for (int i = 0; i < PER; i += 4) ld4f_cg(yp + i, &yv[k][i]);
} else {
#pragma unroll
for (int i = 0; i < PER; ++i) yv[k][i] = 0.f;
}
}
#pragma unroll
for (int k = 0; k < 8; ++k) {
#pragma unroll
for (int i = 0; i < PER; ++i) { yv[k][i] *= 1.0f + pwv[i]; pss[k] += yv[k][i] * yv[k][i]; }
pss[k] = warp_sum(pss[k]);
}
const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
if (lane == 0) {
#pragma unroll
for (int k = 0; k < 8; ++k) red[wid][k] = pss[k];
}
__syncthreads();
if (threadIdx.x < 8) {
float v = 0.f;
#pragma unroll
for (int q = 0; q < NT / 32; ++q) v += red[q][threadIdx.x];
tot[threadIdx.x] = v;
}
cl_arrive(); cl_wait();
{
float v = 0.f;
#pragma unroll
for (int r0 = 0; r0 < C; r0 += 4) {
const int rr = r0 + (lane >> 3);
if (wid == 0 && rr < C) v += ld_cluster(smem_addr(&tot[lane & 7]), (u32)rr);
}
#pragma unroll
for (int o = 8; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (wid == 0 && lane < 8) red[0][lane] = v;
}
cl_arrive();
__syncthreads();
float acc[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float sc = (ps[k] >= 0) ? ws[k] * rsqrtf(red[0][k] * (1.0f / H) + eps) : 0.f;
#pragma unroll
for (int i = 0; i < PER; ++i) acc[i] += sc * yv[k][i];
}
#pragma unroll
for (int i = 0; i < PER; i += 8) st8bf(out + (long)t * H + c0 + i, acc + i);
cl_wait();
}
__device__ __forceinline__ int kperm(int k) { return (k & ~0x36) | ((k >> 3) & 0x6) | ((k & 0x6) << 3); }
extern "C" __global__ void __launch_bounds__(GNT) gat_k(
const bf16_t* __restrict__ x, const int* __restrict__ pos, const bf16_t* __restrict__ g,
bf16_t* __restrict__ xg, float eps, int pdl, int kp)
{
constexpr int H = 4096, NT = GNT, C = GC, PER = 8;
__shared__ float red[NT / 32];
__shared__ float tot;
const int t = blockIdx.x / C;
const u32 rk = cl_rank();
const int c0 = (int)rk * (NT * PER) + threadIdx.x * PER;
float gv[PER];
int src[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) src[i] = kp ? kperm(c0 + i) : (c0 + i);
if (kp) {
#pragma unroll
for (int i = 0; i < PER; ++i) gv[i] = bf2f(g[src[i]]);
} else {
ld8bf(g + c0, gv);
}
if (pdl) { pdl_wait(); pdl_trigger(); }
int ps[8];
#pragma unroll
for (int k = 0; k < 8; ++k) ps[k] = __ldcg(pos + t * 8 + k);
float xv[PER];
const bf16_t* xr = x + (long)t * H;
if (kp) {
#pragma unroll
for (int i = 0; i < PER; ++i) xv[i] = bf2f(__ldcg(xr + src[i]));
} else {
ld8bf_cg(xr + c0, xv);
}
float p = 0.f;
#pragma unroll
for (int i = 0; i < PER; ++i) p += xv[i] * xv[i];
p = warp_sum(p);
const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
if (lane == 0) red[wid] = p;
__syncthreads();
if (threadIdx.x == 0) {
float v = 0.f;
#pragma unroll
for (int q = 0; q < NT / 32; ++q) v += red[q];
tot = v;
}
cl_arrive(); cl_wait();
{
float v = 0.f;
if (wid == 0 && lane < C) v = ld_cluster(smem_addr(&tot), (u32)lane);
#pragma unroll
for (int o = 1; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (wid == 0 && lane == 0) red[0] = v;
}
cl_arrive();
__syncthreads();
const float r = rsqrtf(red[0] * (1.0f / H) + eps);
float o[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) o[i] = xv[i] * r * (1.0f + gv[i]);
#pragma unroll
for (int k = 0; k < 8; ++k)
if (ps[k] >= 0) st8bf(xg + (long)ps[k] * H + c0, o);
cl_wait();
}
"""
_cg_MODS = {}
def _cg_ok(err, what):
 if int(err) != 0:
  raise RuntimeError(f"{what} failed: {err}")
def _cg_compile(defs):
 src = "".join(f"#define {k} {v}\n" for k, v in sorted(defs.items())) + _cg_SRC
 key = hashlib.sha1(src.encode()).hexdigest()
 if key in _cg_MODS:
  return _cg_MODS[key]
 torch.cuda.init()
 torch.cuda.current_stream()
 err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"d6glue.cu", 0, [], [])
 opts = [b"--gpu-architecture=sm_90a", b"-default-device", b"-std=c++17", b"--use_fast_math"]
 res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
 err_l, n = nvrtc.nvrtcGetProgramLogSize(prog)
 log = bytearray(n)
 nvrtc.nvrtcGetProgramLog(prog, log)
 if int(res[0]) != 0:
  raise RuntimeError("nvrtc (d6 glue) failed:\n" + log.decode(errors="replace")[-4000:])
 err, sz = nvrtc.nvrtcGetCUBINSize(prog)
 cub = b" " * sz
 nvrtc.nvrtcGetCUBIN(prog, cub)
 err, mod = cu.cuModuleLoadData(cub)
 _cg_ok(err, "cuModuleLoadData")
 fns = {}
 for nm in ("resid_k", "fin_k", "gat_k"):
  err, fn = cu.cuModuleGetFunction(mod, nm.encode())
  _cg_ok(err, f"cuModuleGetFunction({nm})")
  fns[nm] = fn
 _cg_MODS[key] = (mod, fns)
 return _cg_MODS[key]
class _cg_Args:
    def __init__(self, *vals):
        self.keep, ptrs = [], []
        for v in vals:
            if isinstance(v, torch.Tensor):
                c = ctypes.c_uint64(v.data_ptr())
            elif isinstance(v, float):
                c = ctypes.c_float(v)
            else:
                c = ctypes.c_int32(int(v))
            self.keep.append(c)
            ptrs.append(ctypes.addressof(c))
        self.arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        self.ptr = ctypes.addressof(self.arr)
def _cg_launch(fn, grid, block, args, cluster, pdl):
 cfg = cu.CUlaunchConfig()
 cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
 cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
 cfg.sharedMemBytes = 0
 cfg.hStream = torch.cuda.current_stream().cuda_stream
 attrs = []
 a = cu.CUlaunchAttribute()
 a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
 a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = cluster, 1, 1
 attrs.append(a)
 if pdl:
  b = cu.CUlaunchAttribute()
  b.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
  b.value.programmaticStreamSerializationAllowed = 1
  attrs.append(b)
 cfg.attrs = attrs
 cfg.numAttrs = len(attrs)
 a_ = _cg_Args(*args)
 err, = cu.cuLaunchKernelEx(cfg, fn, a_.ptr, 0)
 _cg_ok(err, "cuLaunchKernelEx")
RC, RNT = 8, 128
FC, FNT, FPER = 4, 128, 8
GC, GNT = 4, 128
def _cg_defs():
 return dict(RH=RC * RNT * 8, RNT=RNT, RC=RC, FNT=FNT, FC=FC, FPER=FPER, GNT=GNT, GC=GC)
def _cg_resid(br, s, al, be, bw, ow, s_out, h_out, nu, eps, eps_post, pdl):
 t = s.shape[0]
 fns = _cg_compile(_cg_defs())[1]
 _cg_launch(fns["resid_k"], t * RC, RNT, (br, s, al, be, bw if bw is not None else ow, ow, s_out, h_out, nu,
            float(eps), float(eps_post), int(pdl), int(bw is not None)), RC, pdl)
_GGR = {32: (8, 128)}
_GGR_OK = {}
def _cg_resid_gg(br, s, al, be, bw, ow, s_out, h_out, nu, eps, eps_post, pdl, rc, rnt):
 fns = _cg_compile(dict(_cg_defs(), RH=rc * rnt * 8, RNT=rnt, RC=rc))[1]
 _cg_launch(fns['resid_k'], s.shape[0] * rc, rnt, (br, s, al, be, bw if bw is not None else ow, ow, s_out, h_out, nu,
               float(eps), float(eps_post), int(pdl), int(bw is not None)), rc, pdl)
def _ggr_prepare(st):
 for t, (rc, rnt) in sorted(_GGR.items()):
  try:
   _cg_compile(dict(_cg_defs(), RH=rc * rnt * 8, RNT=rnt, RC=rc))
   _GGR_OK[t] = True
  except Exception as e:
   _GGR_OK.pop(t, None)
   print(f'[gg] resid1 resid_k {rc}x{rnt} at T={t} unavailable ({repr(e)[:160]}): resid1 runs resid1_v2', flush=True)
@triton.jit
def _pdl_enter(PDL: tl.constexpr):
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
def resid1_kernel(*a, **k):
 raise RuntimeError('trimmed')
@triton.jit
def topk_kernel(lg_ptr, bias_ptr, ids_ptr, w_ptr, NE: tl.constexpr, K: tl.constexpr, MULT: tl.constexpr, PDL: tl.constexpr = False,
                PUB: tl.constexpr = False, done_ptr=None, flag_ptr=None, step_ptr=None, NCTA=0, PUBC: tl.constexpr = False):
    _pdl_enter(PDL)
    t = tl.program_id(0)
    e = tl.arange(0, NE)
    sc = tl.sigmoid(tl.load(lg_ptr + t * NE + e) * MULT)
    b = sc + tl.load(bias_ptr + e)
    key = (b.to(tl.int32, bitcast=True).to(tl.int64) << 8) | (NE - 1 - e).to(tl.int64)
    sk = tl.sort(key, descending=True)
    top = e < K
    idx = (NE - 1 - (sk & 0xFF)).to(tl.int32)
    psc = tl.sigmoid(tl.load(lg_ptr + t * NE + idx) * MULT)
    tot = tl.sum(tl.where(top, psc, 0.0), 0)
    tl.store(ids_ptr + t * K + e, idx, mask=top)
    tl.store(w_ptr + t * K + e, psc / (tot + 1e-15), mask=top)
    if PUB:
        tl.debug_barrier()
        old = tl.atomic_add(done_ptr, 1, sem="acq_rel", scope="gpu")
        if old == NCTA - 1:
            sv = tl.atomic_add(step_ptr, 0, sem="relaxed", scope="gpu")
            tl.store(done_ptr, 0)
            tl.atomic_xchg(flag_ptr, sv, sem="release", scope="gpu")
    if PUBC:   # DL S2: M8-path publication, consumer-owned counter (pflag += 1 after every CTA's ids / tw stores)
        tl.debug_barrier()
        old = tl.atomic_add(done_ptr, 1, sem="acq_rel", scope="gpu")
        if old == NCTA - 1:
            tl.store(done_ptr, 0)
            tl.atomic_add(flag_ptr, 1, sem="release", scope="gpu")
@triton.jit(do_not_specialize=["ETRIG", "DLY"])
def topk_kernel_t8e(lg_ptr, bias_ptr, ids_ptr, w_ptr, NE: tl.constexpr, K: tl.constexpr, MULT: tl.constexpr, PDL: tl.constexpr = False,
                    PUB: tl.constexpr = False, done_ptr=None, flag_ptr=None, step_ptr=None, NCTA=0, PUBC: tl.constexpr = False,
                    T8E: tl.constexpr = False, ETRIG=0, DLY=0):   # RL6 T8E (E931 / E974): renamed copy of topk_kernel + T8E logic
    _pdl_enter(PDL)
    dd = tl.program_id(0) * 0
    if T8E:   # RL6 T8E: gdc_wait = no-op unless PDL-launched (then: router complete); ETRIG 1 -> M8 launches at topk's entry
        gdc_wait()
        if ETRIG == 1:
            gdc_launch_dependents()
        if DLY != 0:   # C146 forced window (gate runs only): hold the ids / tw stores and the publication ~DLY us
            for _i in range(DLY):
                dd += tl.inline_asm_elementwise("nanosleep.u32 1000;\n mov.u32 $0, 0;", "=r,r", [dd], dtype=tl.int32,
                                                is_pure=False, pack=1)
    t = tl.program_id(0) + dd
    e = tl.arange(0, NE)
    sc = tl.sigmoid(tl.load(lg_ptr + t * NE + e) * MULT)
    b = sc + tl.load(bias_ptr + e)
    key = (b.to(tl.int32, bitcast=True).to(tl.int64) << 8) | (NE - 1 - e).to(tl.int64)
    sk = tl.sort(key, descending=True)
    if T8E:
        if ETRIG == 2:   # RL6 T8E late form: launch M8 after the sort
            gdc_launch_dependents()
    top = e < K
    idx = (NE - 1 - (sk & 0xFF)).to(tl.int32)
    psc = tl.sigmoid(tl.load(lg_ptr + t * NE + idx) * MULT)
    tot = tl.sum(tl.where(top, psc, 0.0), 0)
    tl.store(ids_ptr + t * K + e, idx, mask=top)
    tl.store(w_ptr + t * K + e, psc / (tot + 1e-15), mask=top)
    if PUB:
        tl.debug_barrier()
        old = tl.atomic_add(done_ptr, 1, sem="acq_rel", scope="gpu")
        if old == NCTA - 1:
            sv = tl.atomic_add(step_ptr, 0, sem="relaxed", scope="gpu")
            tl.store(done_ptr, 0)
            tl.atomic_xchg(flag_ptr, sv, sem="release", scope="gpu")
    if PUBC:   # DL S2: M8-path publication, consumer-owned counter (pflag += 1 after every CTA's ids / tw stores)
        tl.debug_barrier()
        old = tl.atomic_add(done_ptr, 1, sem="acq_rel", scope="gpu")
        if old == NCTA - 1:
            tl.store(done_ptr, 0)
            tl.atomic_add(flag_ptr, 1, sem="release", scope="gpu")
_T8E_ON = 1
_T8E_DLY = 0
_T8E_T = frozenset({8})
def _t8e_kw():
 return dict(T8E=True, ETRIG=_T8E_ON if _T8E_ON in (1, 2) else 0, DLY=int(_T8E_DLY), launch_pdl=_T8E_ON in (1, 2))
def _t8e_prep_rel(st):
 st["t8e_ok"] = False
 try:
  _t8e_warm(st)
  st["t8e_ok"] = True
 except Exception as _e8:
  print(f"[t8e] warm-up failed ({repr(_e8)[:160]})", flush=True)
 if _T8E_ON and not (st.get("t8e_ok") and st.get("m8") is not None and st.get("m8_t8e") is not None):
  print("[t8e] T8E-B unavailable (M8, its T8E copy or topk_kernel_t8e not prepared): ship topk", flush=True)
def _t8e_warm(st):
 for t in (8, 16):
  lg = torch.zeros(t, 256, dtype=torch.float32, device="cuda")
  ids = torch.empty(t, 8, dtype=torch.int32, device="cuda")
  tw = torch.empty(t, 8, dtype=torch.float32, device="cuda")
  dn, fl = torch.zeros(1, dtype=torch.int32, device="cuda"), torch.zeros(1, dtype=torch.int32, device="cuda")
  for pdl in (True, False):
   topk_kernel_t8e[(t,)](lg, st["router_bias"], ids, tw, NE=256, K=8, MULT=0.1767766952966369, num_warps=2,
          PUBC=True, done_ptr=dn, flag_ptr=fl, NCTA=t, T8E=True, ETRIG=1 if pdl else 0, DLY=0,
          launch_pdl=pdl)
 torch.cuda.synchronize()
def resid2_kernel(*a, **k):
 raise RuntimeError('trimmed')

_GT_RESID = 1
_GT_T = frozenset({128})
def _gt_early(t):
 return bool(_GT_RESID) and t in _GT_T
def _gt_warm(st):
 if _GT_RESID != 1:
  return
 hh = 8192
 a0 = torch.zeros(1, hh, dtype=torch.bfloat16, device="cuda")
 s0 = torch.zeros(1, hh, dtype=torch.float32, device="cuda")
 s10, h0 = torch.empty_like(s0), torch.empty_like(a0)
 k0 = torch.zeros(1, dtype=torch.int32, device="cuda")
 for t in sorted(_GT_T & frozenset({128})):
  for gen in (False, True):
   resid1_v2[(1,)](a0, s0, st["al1"], st["be1"], st["pre_ffn_norm"], s10, h0, H=hh, EPS=1e-5, EPS_POST=1e-8,
       num_warps=32 if t <= 32 else 16, PDL=_PG, launch_pdl=_PG, EARLY=True,
       **(dict(GEN=True, step_ptr=k0) if gen else {}))
   if t >= 64 and "_dd_ok" in globals() and gen == bool(
     _PREROUTE and st.get("rmv") is not None and st["rmv"].get("pre_flag") is not None and RMV_MIN <= t <= 512
     and not (CUG & 1 and t <= CUG_TMAX) and GLUE2):
    resid1_v2[(1,)](a0, s0, st["al1"], st["be1"], st["pre_ffn_norm"], s10, h0, H=hh, EPS=1e-5, EPS_POST=1e-8,
        num_warps=16, PDL=_PG, launch_pdl=_PG, EARLY=True, **(dict(GEN=True, step_ptr=k0) if gen else {}),
        q_ptr=torch.zeros(1, 2304, dtype=torch.bfloat16, device="cuda"),
        at_ptr=torch.zeros(1, 1024, dtype=torch.bfloat16, device="cuda"), DD=1, NTH=512)
@triton.jit
def _dd_rows(ptr, row, W: tl.constexpr, NL: tl.constexpr, EPL: tl.constexpr, NTH: tl.constexpr):
    # R-BF16 DISCARD-DEAD: row `row` of a contiguous [*, W] tensor = NL 128-B lines of EPL elements; one thread per line (NTH = the
    # kernel's thread count >= NL), each issues one discard.global.L2 (a dead dirty line is dropped instead of written back)
    tl.static_assert(NTH >= NL)
    ii = tl.arange(0, NTH)
    li = tl.minimum(ii, NL - 1)
    tl.inline_asm_elementwise("{ .reg .pred p; setp.ne.s32 p, $2, 0; @p discard.global.L2 [$1], 128; }\n\tmov.u32 $0, 0;", "=r,l,r",
                              [ptr + row * W + li * EPL, (ii < NL).to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1)
def _dd_ok(*ts):
 return all(t.is_contiguous() and t.data_ptr() % 128 == 0 and (t.shape[-1] * t.element_size()) % 128 == 0 for t in ts)
@triton.jit
def resid1_v2(a_ptr, s_ptr, al_ptr, be_ptr, g_ptr, s1_ptr, h_ptr, H: tl.constexpr, EPS: tl.constexpr,
              EPS_POST: tl.constexpr, PDL: tl.constexpr = False, EARLY: tl.constexpr = False,
              GEN: tl.constexpr = False, step_ptr=None, q_ptr=None, at_ptr=None, DD: tl.constexpr = 0, NTH: tl.constexpr = 512):
    t = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, H)
    if PDL and EARLY:
        gdc_launch_dependents()
    s = tl.load(s_ptr + t * H + c)
    al = tl.load(al_ptr + c)
    be = tl.load(be_ptr + c)
    g1 = 1.0 + tl.load(g_ptr + c).to(tl.float32)
    if PDL:
        gdc_wait()
        if not EARLY:
            gdc_launch_dependents()
    a = tl.load(a_ptr + t * H + c).to(tl.float32)
    a = a * tl.rsqrt(tl.sum(a * a, 0) / H + EPS_POST)
    s1 = al * s + be * a
    tl.store(s1_ptr + t * H + c, s1)
    h = s1 * tl.rsqrt(tl.sum(s1 * s1, 0) / H + EPS) * g1
    tl.store(h_ptr + t * H + c, h.to(tl.bfloat16))
    if DD:   # R-BF16 DISCARD-DEAD: a (read above, behind two row reductions), att (o's input), qkv-out (the attention's input) are dead
        _dd_rows(a_ptr, t, H, H // 64, 64, NTH)
        _dd_rows(at_ptr, t, 1024, 16, 64, NTH)
        _dd_rows(q_ptr, t, 2304, 36, 64, NTH)
    if GEN:
        if t == 0:
            tl.atomic_add(step_ptr, 1, sem="relaxed", scope="gpu")
@triton.jit
def resid2_v2(u_ptr, s1_ptr, al_ptr, be_ptr, pf_ptr, nw_ptr, s2_ptr, h_ptr, NU: tl.constexpr,
              H: tl.constexpr, EPS: tl.constexpr, EPS_POST: tl.constexpr, PDL: tl.constexpr = False,
              m_ptr=None, DD: tl.constexpr = 0, NTH: tl.constexpr = 512):
    t = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, H)
    s1 = tl.load(s1_ptr + t * H + c)
    al = tl.load(al_ptr + c)
    be = tl.load(be_ptr + c)
    pf1 = 1.0 + tl.load(pf_ptr + c).to(tl.float32)
    nw1 = 1.0 + tl.load(nw_ptr + c).to(tl.float32)
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    f = tl.load(u_ptr + t * NU + c, mask=c < NU, other=0.0).to(tl.float32) * pf1
    f = f * tl.rsqrt(tl.sum(f * f, 0) / H + EPS_POST)
    s2 = al * s1 + be * f
    tl.store(s2_ptr + t * H + c, s2)
    h = s2 * tl.rsqrt(tl.sum(s2 * s2, 0) / H + EPS) * nw1
    tl.store(h_ptr + t * H + c, h.to(tl.bfloat16))
    if DD:   # R-BF16 DISCARD-DEAD: u (read above, behind two row reductions) and m (the finished unpooler's x) are dead
        _dd_rows(u_ptr, t, NU, NU // 64, 64, NTH)
        _dd_rows(m_ptr, t, 4096, 64, 64, NTH)
_TRIGW8 = 1
_TW8_PREP = os.environ.get("D7_TRIGW8_PREP", "0") == "1"
def _tw8_key():
 ch = _ACTIVE.get(("unpooler", 8))
 return ("unpooler", 1024, tuple(ch[1])) if ch and ch[0] == "c12" else None
def _tw8_prepare(st, weights):
 ps, key = st["proj"], _tw8_key()
 ship = ps.get("c12", {}).get(key) if key else None
 if ship is None:
  return
 had = "unpooler" in _TRIGW_LAYERS
 _TRIGW_LAYERS.add("unpooler")
 try:
  ok = _c12_prepare(ps, weights, "unpooler", 8, key[2])
 finally:
  if not had:
   _TRIGW_LAYERS.discard("unpooler")
 if ok:
  ps["c12"][key + ("tw8",)] = ps["c12"][key]
 ps["c12"][key] = ship
def _tw8_unpooler(st, x, nu):
 ps, key = st["proj"], _tw8_key()
 alt = ps.get("c12", {}).get(key + ("tw8",)) if key and nu == 1024 else None
 if alt is None:
  return _proj(st, "unpooler", x, nu)
 ship = ps["c12"][key]
 ps["c12"][key] = alt
 try:
  return _proj(st, "unpooler", x, nu)
 finally:
  ps["c12"][key] = ship
_TSW = 12
_TSW_PREP = os.environ.get("D7_TSW_PREP", "0") == "1"
_TSW_BUILD = 12
_B6X, _B6KW, _C12KW = 0, {}, {}
_TSW_B6 = {4: ("unpooler", (128, 256), 1), 8: ("o", (128,), 1), 16: ("unpooler", (128, 256), 2), 32: ("o", (128,), 2)}
_TSW_OK = [0]
def _tsw_b6tag(layer, m):
 for bit, (ly, bs, mode) in _TSW_B6.items():
  if _TSW & _TSW_OK[0] & bit and ly == layer and _bucket(m) in bs:
   return (("tsw", mode),)
 return ()
def _tsw_knobs(fam, layer, b):
 g = globals()
 k = g["_bn_knobs"](g["_BN"], fam, layer, b) if g.get("_BN") and "_bn_knobs" in g else None
 return ({"ef": k["ef"]} if k and k.get("ef") else {}), (k.get("st") if k else None)
def _tsw_prepare(st, weights):
 global _B6X, _B6KW, _C12KW
 ps, ok, g = st["proj"], 0, globals()
 prev = (_B6X, _B6KW, _C12KW)
 jobs = []
 for bit, b in ((1, 16), (2, 32)):
  ch = _ACTIVE.get(("unpooler", b))
  if _TSW_BUILD & bit and ch and ch[0] == "c12":
   jobs.append(("c12", bit, "unpooler", b, 0, tuple(ch[1])) + _tsw_knobs("c12", "unpooler", b))
 for bit, (ly, bs, mode) in _TSW_B6.items():
  for b in bs:
   ch = _ACTIVE.get((ly, b))
   if _TSW_BUILD & bit and ch and ch[0] == "b6":
    jobs.append(("b6", bit, ly, b, mode, tuple(ch[1])) + _tsw_knobs("b6", ly, b))
 sv = g.get("_BN_STATES")
 if sv is not None:
  g["_BN_STATES"] = {}
 built = {}
 try:
  for fam, bit, ly, b, mode, cfg, kw, stv in jobs:
   c = list(cfg)
   if fam == "c12":
    if stv:
     c[3] = stv
    key, key2 = (ly, H, cfg), (ly, H, tuple(c))
    ship = ps["c12"].get(key)
    had = ly in _TRIGW_LAYERS
    _TRIGW_LAYERS.add(ly)
    _C12KW = kw
    try:
     if ship is not None and _c12_prepare(ps, weights, ly, b, tuple(c)):
      ps.setdefault("c12tsw", {})[key + (b,)] = ps["c12"][key2][0]
      built[bit] = built.get(bit, True)
     else:
      built[bit] = False
    finally:
     _C12KW = prev[2]
     if not had:
      _TRIGW_LAYERS.discard(ly)
     if key2 != key:
      ps["c12"].pop(key2, None)
     if ship is not None:
      ps["c12"][key] = ship
   else:
    if stv:
     c[4] = stv
    _B6X, _B6KW = mode, kw
    try:
     good = bool(_b6_prepare(ps, weights, ly, b, tuple(c)))
     if good and tuple(c) != cfg:
      ps["b6tsw"][(ly, cfg, ("tsw", mode))] = ps["b6tsw"].pop((ly, tuple(c), ("tsw", mode)))
     built[bit] = built.get(bit, True) and good
    finally:
     _B6X, _B6KW = prev[0], prev[1]
 finally:
  if sv is not None:
   g["_BN_STATES"] = sv
 for bit, good in built.items():
  ok |= bit if good else 0
 st["tsw_ok"] = ok
 _TSW_OK[0] = ok
 if _TSW & ~ok:
  print(f"tsw: alternate unavailable: _TSW {_TSW} built {ok} -> base trigger form for bits {_TSW & ~ok}", flush=True)
 print(f"[d7] TRIG-SWEEP alternates built: bits {ok} (live knobs {[j[2:4] + (j[6], j[7]) for j in jobs if j[6] or j[7]]})", flush=True)
def _pbuf_a5(st):
 ps, out = st["proj"], []
 for ly, b in (("unpooler", 128), ("unpooler", 256), ("o", 128)):
  ch = _ACTIVE.get((ly, b))
  if not ch or ch[0] != "b6":
   continue
  cfg, node = tuple(ch[1]), f"b6:{ly}:{b}"
  if (ly, cfg) in ps.get("b6", {}):
   out.append((node, "ship", "ws", ps["b6_ws"].data_ptr()))
  for mode, nm in ((1, "trigw"), (2, "trigl")):
   t = ps.get("b6_ws_tsw", {}).get((ly, cfg, mode))
   if t is not None and (ly, cfg, ("tsw", mode)) in ps.get("b6tsw", {}):
    out.append((node, nm, "ws", t.data_ptr()))
 return out
@triton.jit
def prenorm_kernel(p_ptr, g_ptr, x_ptr, K: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr = False,
                   PRETRIG: tl.constexpr = False):
    t = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, K)
    g1 = 1.0 + tl.load(g_ptr + k).to(tl.float32)
    if PDL:
        if PRETRIG:   # MK2 item A: let the MoE kernel launch (and stage its weights) while the pooler drains
            gdc_launch_dependents()
            gdc_wait()
        else:
            gdc_wait()
            gdc_launch_dependents()
    xv = tl.load(p_ptr + t * K + k).to(tl.float32)
    xv = (xv * tl.rsqrt(tl.sum(xv * xv, 0) / K + EPS) * g1).to(tl.bfloat16)
    tl.store(x_ptr + t * K + k, xv)
"""R-MOE-DEC (A5): one-launch NVFP4 W4A16 MoE for bs <= 4 (bucket 1 of the S1 tuner), single file.

    st  = prepare_tensors(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w)   # local experts at index 0..31 (untimed)
    out = run(st, x, ids, w, local_start)                                       # bf16 [bs, 4096], ONE kernel launch

One persistent kernel (grid = #SMs, 640 threads: 16 consumer warps, each decoding the same k-step of the 2 groups of
a 36 KB stage with one shared activation fragment, + 4 role warps): in-kernel routing (deterministic token order),
dynamically claimed W13 / W2 work over every touched expert, async per-(expert, K-slice) readiness between W13 and W2
(bulk-store publication, the writer reads every chunk back with strong loads before its relaxed counter increment; a
watcher warp polls the counters), mma.sync consumers with M9's dec=2 NVFP4 decode, and an in-kernel END (post-expert
RMSNorm combine) without a grid barrier: y values and per-group sum-of-squares partials are stored as 64-bit
(value, launch generation) pairs and the readers spin until the tags match (no fences; deterministic sums).
Every CTA must be co-resident (the build checks the occupancy). Lossless repack: the same e2m1 codes / e4m3 scales,
bit-permuted into 16 x 128 atoms.
prepare_tensors(..., lmode=1): L2-resident timing mode (weights re-read from an 8 MB window: consumer-only time; output
wrong by design). Inputs ids / tw are read through the coherent path (.cg), no PDL.
"""
_rmd_D = 4096
_rmd_NE = 32
_rmd_ATOM = 1152
_rmd_MAXBS = 4
_rmd__SRC = '// M8 device helpers (raw PTX; sm_90a). Embedded verbatim into the submission.\n#pragma once\n#define LS_PARAM const int* __restrict__ lsp\ntypedef unsigned char uint8_t;\ntypedef unsigned short uint16_t;\ntypedef unsigned int uint32_t;\ntypedef int int32_t;\ntypedef unsigned long long uint64_t;\ntypedef long long int64_t;\n\n#define DI __device__ __forceinline__\n\nDI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n\n// ---------------- mbarrier ----------------\nDI void mbar_init(uint32_t bar, uint32_t count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");\n}\nDI void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }\nDI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");\n}\nDI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }\nDI bool mbar_try(uint32_t bar, uint32_t parity) {\n  uint32_t done;\n  asm volatile(\n      "{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n      : "=r"(done)\n      : "r"(bar), "r"(parity)\n      : "memory");\n  return done;\n}\nDI void mbar_wait(uint32_t bar, uint32_t parity) {\n  while (!mbar_try(bar, parity)) {\n  }\n}\n// cp.async (LDGSTS) completion -> mbarrier arrive (pending count NOT incremented: init count must include it)\nDI void cpasync_mbar_arrive_noinc(uint32_t bar) {\n  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");\n}\nDI void cp_async16(uint32_t dst, const void* src) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");\n}\nDI void cp_async16_zfill(uint32_t dst, const void* src, uint32_t srcbytes) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(srcbytes) : "memory");\n}\n\n// ---------------- TMA 1D bulk copy global -> shared (completes tx bytes on an mbarrier) ----------------\nDI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),\n               "l"(src), "r"(bytes), "r"(bar)\n               : "memory");\n}\nDI void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {\n  asm volatile(\n      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(\n          dst),\n      "l"(src), "r"(bytes), "r"(bar), "l"(pol)\n      : "memory");\n}\nDI uint64_t policy_evict_first() {\n  uint64_t p;\n  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));\n  return p;\n}\nDI void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n\n\nDI uint4 ldg128(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"\n               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)\n               : "l"(p));\n  return v;\n}\nDI uint4 lds128(uint32_t a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));\n  return v;\n}\nDI uint2 lds64(uint32_t a) {\n  uint2 v;\n  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));\n  return v;\n}\nDI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"\n               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)\n               : "r"(addr));\n}\nDI void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));\n}\nDI void fence_acqrel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }\nDI int ld_acquire(const int* p) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\nDI void red_release_add(int* p, int v) {\n  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");\n}\nDI int atom_acqrel_add(int* p, int v) {\n  int old;\n  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");\n  return old;\n}\nDI void red_add_f32(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory"); }\nDI void red_add_v2f32(float* p, float a, float b) {\n  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory");\n}\n\n\nDI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }\nDI void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }\n\n\nDI void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {\n  asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n\n\n\n\n\nDI void dec_v2(uint32_t q, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {\n  asm(\n      "{\\n .reg .b32 t, u;\\n"\n      " and.b32 %0, %4, 0x81C081C0;\\n"\n      " shl.b32 t, %4, 1;\\n shl.b32 u, %4, 6;\\n and.b32 u, u, 0x01C001C0;\\n lop3.b32 %1, t, 0x80008000, u, 0xEA;\\n"\n      " shl.b32 t, %4, 2;\\n shr.b32 u, %4, 3;\\n and.b32 u, u, 0x01C001C0;\\n lop3.b32 %2, t, 0x80008000, u, 0xEA;\\n"\n      " shl.b32 t, %4, 3;\\n and.b32 %3, t, 0x81C081C0;\\n}\\n"\n      : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)\n      : "r"(q));\n}\n\nDI void dec_v2m(uint32_t q, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {\n  asm(\n      "{\\n .reg .b32 t, u;\\n"\n      " and.b32 %0, %4, 0x81C081C0;\\n"\n      " mul.lo.u32 t, %4, 2;\\n mul.lo.u32 u, %4, 64;\\n and.b32 u, u, 0x01C001C0;\\n lop3.b32 %1, t, 0x80008000, u, 0xEA;\\n"\n      " mul.lo.u32 t, %4, 4;\\n mul.hi.u32 u, %4, 0x20000000;\\n and.b32 u, u, 0x01C001C0;\\n lop3.b32 %2, t, 0x80008000, u, 0xEA;\\n"\n      " mul.lo.u32 t, %4, 8;\\n and.b32 %3, t, 0x81C081C0;\\n}\\n"\n      : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)\n      : "r"(q));\n}\n\n\nDI uint32_t scale_sp(uint32_t sw, int h) {\n  uint32_t p;\n  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(p) : "r"(sw), "r"(h ? 0x4342 : 0x4140));\n  uint32_t r;\n  asm("mad.lo.u32 %0, %1, 16, 0x5B805B80;" : "=r"(r) : "r"(p));\n  return r;\n}\n\nDI void hmul2x4_bc(uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, uint32_t sp) {\n  asm("{\\n .reg .b16 h0, h1;\\n .reg .b32 s0, s8;\\n mov.b32 {h0, h1}, %4;\\n mov.b32 s0, {h0, h0};\\n mov.b32 s8, {h1, h1};\\n"\n      " mul.rn.bf16x2 %0, %0, s0;\\n mul.rn.bf16x2 %1, %1, s8;\\n mul.rn.bf16x2 %2, %2, s0;\\n mul.rn.bf16x2 %3, %3, s8;\\n}\\n"\n      : "+r"(w0), "+r"(w1), "+r"(w2), "+r"(w3)\n      : "r"(sp));\n}\nDI uint32_t comp4(const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }\n\n\n\nDI void dec_r_place(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {\n  asm("{\\n .reg .b32 v, t, p, g;\\n"\n      " and.b32 %0, %4, 0x81C081C0;\\n"\n      " shf.r.wrap.b32 v, %4, %4, 6;\\n"\n      " and.b32 %1, v, 0x81C081C0;\\n"\n      " shl.b32 t, v, 3;\\n"\n      " and.b32 %2, t, 0x81C081C0;\\n"\n      " and.b32 p, %4, 0x001B001B;\\n"\n      " mul.lo.u32 g, p, 0x4108;\\n"\n      " and.b32 %3, g, 0x81C081C0;\\n}"\n      : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)\n      : "r"(q));\n}\n\nDI uint32_t dec_r_scale(uint32_t sw, int which) {\n  uint32_t sp;\n  if (which)\n    asm("{\\n .reg .b32 x;\\n prmt.b32 x, %1, %1, 0x2301;\\n lop3.b32 %0, x, 0x0FF00FF0, 0x58005800, 0xEA;\\n}"\n        : "=r"(sp)\n        : "r"(sw));\n  else\n    asm("lop3.b32 %0, %1, 0x0FF00FF0, 0x58005800, 0xEA;" : "=r"(sp) : "r"(sw));\n  return sp;\n}\n\n\nDI uint32_t lds32(uint32_t a) {\n  uint32_t v;\n  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));\n  return v;\n}\nDI void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }\nDI void sts128(uint32_t a, uint4 v) {\n  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");\n}\nDI int ld_relaxed(const int* p) {\n  int v;\n  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\nDI void red_relaxed_add(int* p, int v) {\n  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");\n}\nDI int atom_relaxed_add(int* p, int v) {\n  int old;\n  asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");\n  return old;\n}\nDI float ld_cg_f32(const float* p) {\n  float v;\n  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));\n  return v;\n}\n// TMA bulk store shared -> global (bulk async-group); publish: commit + wait_group 0, then a relaxed arrive (no\n// gpu-scope release: a release waits for the SM\'s in-flight TMA loads, MK1 E178)\nDI void bulk_s2g(void* gdst, uint32_t smem_src, uint32_t bytes) {\n  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(gdst), "r"(smem_src), "r"(bytes)\n               : "memory");\n}\nDI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }\nDI void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }\nDI void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }\nDI void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }\nDI void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }\nDI uint64_t gtimer() {\n  uint64_t t;\n  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n  return t;\n}\nDI void bulk_prefetch_l2(const void* p, uint32_t bytes) {\n  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");\n}\n\nDI void m9_place_r(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {\n  asm("{\\n .reg .b32 v, t, p, g;\\n"\n      " and.b32 %0, %4, 0x81C081C0;\\n"\n      " shf.r.wrap.b32 v, %4, %4, 6;\\n"\n      " and.b32 %1, v, 0x81C081C0;\\n"\n      " shl.b32 t, v, 3;\\n"\n      " and.b32 %2, t, 0x81C081C0;\\n"\n      " and.b32 p, %4, 0x001B001B;\\n"\n      " mul.lo.u32 g, p, 0x4108;\\n"\n      " and.b32 %3, g, 0x81C081C0;\\n}"\n      : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)\n      : "r"(q));\n}\nDI uint32_t m9_scale_pair(uint32_t sw, int which) {\n  uint32_t sp;\n  if (which)\n    asm("{\\n .reg .b32 x;\\n prmt.b32 x, %1, %1, 0x2301;\\n lop3.b32 %0, x, 0x0FF00FF0, 0x58005800, 0xEA;\\n}"\n        : "=r"(sp)\n        : "r"(sw));\n  else\n    asm("lop3.b32 %0, %1, 0x0FF00FF0, 0x58005800, 0xEA;" : "=r"(sp) : "r"(sw));\n  return sp;\n}\nDI void m9_apply_scale(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t sp) {\n  asm("{\\n .reg .b16 h0, h1;\\n .reg .b32 s0, s8;\\n mov.b32 {h0, h1}, %4;\\n mov.b32 s0, {h0, h0};\\n mov.b32 s8, {h1, h1};\\n"\n      " mul.rn.bf16x2 %0, %0, s0;\\n mul.rn.bf16x2 %1, %1, s8;\\n mul.rn.bf16x2 %2, %2, s0;\\n mul.rn.bf16x2 %3, %3, s8;\\n}"\n      : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n      : "r"(sp));\n}\nDI void sts16(uint32_t a, uint16_t v) { asm volatile("st.shared.u16 [%0], %1;" ::"r"(a), "h"(v)); }\nDI uint32_t bf16x2_pack(float lo, float hi) {\n  uint32_t r;\n  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));\n  return r;\n}\nDI float silu_mul_f(float g, float u) {\n  float r;\n  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + __expf(-g)));\n  return g * r * u;\n}\nDI uint64_t policy_evict_last() {\n  uint64_t p;\n  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));\n  return p;\n}\nDI void bulk_wait_read1() { asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory"); }\nDI void bulk_wait1() { asm volatile("cp.async.bulk.wait_group 1;" ::: "memory"); }\nDI bool mbar_test(uint32_t bar, uint32_t parity) {\n  uint32_t done;\n  asm volatile(\n      "{\\n .reg .pred p;\\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n      : "=r"(done)\n      : "r"(bar), "r"(parity)\n      : "memory");\n  return done;\n}\nDI void mbar_spin(uint32_t bar, uint32_t parity) {\n  while (!mbar_test(bar, parity)) {\n  }\n}\nDI void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }\nDI bool mbar_try_hint(uint32_t bar, uint32_t parity, uint32_t ns) {\n  uint32_t done;\n  asm volatile(\n      "{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n      : "=r"(done)\n      : "r"(bar), "r"(parity), "r"(ns)\n      : "memory");\n  return done;\n}\n\n//   v4: the claim end is asynchronous: consumers drop their split-K partials into one of 2 smem buffers and go on;\n\n//   MODE 0: skeleton (real routing / streams / claiming / readiness / publication / END; decode + MMA stubbed)\n\n\n\n//   (W13 group = 8 gate + 8 up rows of 8 inter columns; W2 group = 16 output rows), streamed as NSPC stages of\n\n\n\n\n//   warp P  (NCW)    : bs1 routing (one warp, before the CTA barrier), then the W producer: claims (2 static, then a\n\n\n\n\n//   warp PUB (NCW+2) : xs tiling at entry (hot experts only), then W13 claim outputs: smem staging -> bulk store ->\n//                      wait_group 0 -> relaxed rdy[k][slice] += groups\n//   warp WAT (NCW+3) : watcher: relaxed polls of every expert\'s slice counters (+ the xs counter) -> smem bits\n//   consumers        : per stage: LDS atom + B rows, release, decode + MMA (split-K over KS warps); per claim:\n//                      smem reduction -> W13: SwiGLU -> staging -> PUB; W2: y rows (fp32, global) + ss partials\n//   END              : ss red.add, release + grid barrier, acquire poll, each CTA stores its column slice of out\n#include <cuda_bf16.h>\n\n#define XPF 1\n#define WSLEEP 128\n#define TH (1 << 20)\n#define WACQ 1         // 1: an ld.acquire when the watcher\'s view advances / before warp A\'s copy (one more L2 round trip;\n\n#define ACC2 1\n#define PIPE 0         // NTM == 1 builds: stage-level software pipeline (stage it+1 loaded + released before stage it\'s math)\n#define PINTER 0       // W2 stages: warp P issues the inter copy itself (ahead of the weights in the TMA queue) when the\n\n#define NOLOAD 0       // timing probe: no weight / activation copies at all (barriers complete without tx)\n#define CLA 1\n#ifndef LLEG\n#define LLEG 16\n#endif\n#ifndef LLESLEEP\n#define LLESLEEP 128\n#endif\n#define LLEO 1\n#define LLSLEEP 64\n#define TRACE 0\n#define TRCTA 7\n#define WMODE 0        // mbarrier waits: 0 try_wait loop (may suspend), 1 test_wait spin (consumers + producers)\n#ifndef RCLEAN\n#define RCLEAN 0       // A5 RCLEAN (R1X CLEAN + CLEAN2): bs1 consumer constants in claim_run (on, T, e, hot)\n#endif\n#ifndef DRU\n#define DRU 0\n#endif\n#ifndef DRP\n#define DRP 0   // A5 / M8X rmd diet (E878): slot release as one predicated mbarrier.arrive\n#endif\nDI uint32_t c112_zero() {\n  uint32_t lt, gt;\n  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));\n  asm("mov.u32 %0, %%lanemask_gt;" : "=r"(gt));\n  return lt & gt;\n}\n#define NBAR 0         // slot release = hardware named barrier (consumer threads bar.arrive, warp P bar.sync) instead\n                       // of 16 mbarrier arrivals per stage (ids 3 .. 3 + NS - 1)\n#define CL2 0          // NSPC == 2, NTM == 1 (bs1): load both stages of a claim, release both, then ONE interleaved\n\n#define SB1 1          // one mbarrier per stage: the weights AND the activation slice complete tx on wfull (warp P\'s\n\n#define DEFERPUB 1\n#define DBGA 0\n#define RBCHK 1        // publisher: read inter chunks back (strong loads) until visible before bumping rdy\n#define ACONF 0\n#define APOLL 100\n#define ACC4 0\n#define NODEP 0\n\n#define WPIPE 1\n#define EFENCE 0\n#define ESPLIT 0\n#define YEARLY 0\n#define SDLY 0         // ns between the first stage\'s copies and the next stages\' (startup ordering probe)\n#define PSELF 0\n#define RELPUB 0       // 1: W13 inter published with plain stores + red.release.gpu (no bulk store / read-back record)\n#define COLL 0\n\n#define CLATE 1\n#define CPOLL 64\n#define CFSLEEP 32\n#define LWIN (8 << 20)\n#define KS (SATOMS / NG)\n#define NSPC (32 / KS)               // stages per claim = readiness slices per expert\n#define ATOM 1152\n#define WST (SATOMS * ATOM)\n#define APW (SATOMS / NCW)\n\n#define SHB (APW == 2 && NG >= 2 && KS * NG == 2 * NCW)\n#define WPG (SHB ? KS : NCW / NG)\n#define APITCH (KS * 256 + 16)       // activation row pitch in smem / xs / inter (16 B pad)\n#define AST (((XR * APITCH) + 127) / 128 * 128)\n#define STG (XR * 16 * NG)\n#define PB 4\n#define NTM ((XR + 7) / 8)           // n8 tiles (tokens) per claim, max\n#define RT (8 * NTM)                 // reduction rows (tokens) per warp\n#define REDB ((SHB ? NG * KS : NCW) * RT * 16 * 4)\n#define PWSB (HD * 2)\n#define RMAXR (8 * BSMAX)\n#define RCH ((RMAXR + 31) / 32)      // 32-route chunks\n#define KMAX (32 + RMAXR / XR)\n#define CONF 0\n#define NTHR ((NCW + 4 + CONF) * 32)\n#define NCT (NCW * 32)\n#define G13 512\n#define G2 256\n#define SLG (G13 / NSPC)\n#define HD 4096\n#define END_PH 3\n#define WP NCW\n#define WA (NCW + 1)\n#define WPUB (NCW + 2)\n#define WWAT (NCW + 3)\n#define WCF (NCW + 4)\n#define TWO70 1.1805916207174113e21f\nstatic_assert(NG * NG <= 256 && (256 % (NG * NG)) == 0, "a W13 claim\'s inter columns lie in one slice");\nstatic_assert(RMAXR <= NCT, "routing: one consumer thread per route");\nstatic_assert(APW == 1 || (APW == 2 && NG == 1) || SHB, "two atoms per warp: one group, or the same k-step of a "\n              "group pair");\nstatic_assert(!(SHB && (CL2 || PIPE)), "shared-B mode: claim_run only");\nstatic_assert(!PSELF || XR * NG <= 32, "PSELF: one inter chunk per publisher lane");\nstatic_assert(KS <= 32 && NSPC >= 1, "stage geometry");\nstatic_assert(NBAR == 0, "slot release: warp A arrives on the wempty mbarrier (lane 0)");\nstatic_assert(NG * XR * 16 <= 4 * NCT, "W2 claim end: <= 4 reducer tasks per thread");\n\nstruct Smem {\n  unsigned long long wfull[NS], wempty[NS], afull[NS], sinf[NS], redfull[2], redempty[2], pdone, rdone, gready, tmb;\n  unsigned long long llbar[NS];\n  int4 sinfo[NS];\n  int4 rinfo[2];\n  int vk_e[KMAX], vk_T[KMAX];\n  unsigned char vk_h[KMAX];\n  short vk_r[KMAX][XR];\n  short r_k[RMAXR];\n  signed char r_t[RMAXR];\n  float tw[RMAXR];\n  int wcnt[RCH][32], vbase[32];\n  __align__(16) float ssacc[KMAX * XR];\n  float spw[32];\n  int wrdy[KMAX];\n  float gsc[2][32];\n  int rq_idx[PB], rq_nt[PB];\n  unsigned long long rq_g[PB];\n  int rq_tail, rq_head;\n  unsigned long long rq_t[PB];\n  int ph2;\n  int pubdone;\n  int xsok;\n  int K, gen, nhot;\n  unsigned c112w[NCW + 4];   // A5 C112: per-consumer-warp dependency word (stored before each slot release, never read)\n  unsigned long long bk_bar, bk_bar2;\n};\n\nstruct Ctl {\n  int bar;          // END barrier: monotonic, + G per launch (gen = bar / G at entry)\n  int pad[7];\n  int q[2][2];\n  int xsr[2];\n  int pad2[2];\n  int rdy[2][KMAX * NSPC];\n};\n\nDI int lds_vol(const int* p) { return *(volatile const int*)p; }\n#define WHINT 10000\nDI void mwait(uint32_t bar, uint32_t parity) {\n  if (WMODE == 1) mbar_spin(bar, parity);\n  else if (WMODE == 2) {\n    while (!mbar_try_hint(bar, parity, WHINT)) {\n    }\n  } else mbar_wait(bar, parity);\n}\nDI void sts_rel(int* p, int v) {\n  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(p)), "r"(v) : "memory");\n}\nDI int lds_acq(const int* p) {\n  int v;\n  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");\n  return v;\n}\nDI int4 ld_relaxed_v4(const int* p) {\n  int4 v;\n  asm volatile("ld.relaxed.gpu.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)\n               : "memory");\n  return v;\n}\nDI int2 ld_relaxed_v2(const int* p) {\n  int2 v;\n  asm volatile("ld.relaxed.gpu.global.v2.s32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");\n  return v;\n}\nDI int ldg_s32(const int* p) {   // volatile: issued where written (not sunk past the CTA barrier); .cg, not .nc:\n  int v;\n  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p));\n  return v;\n}\nDI float ldg_f32(const float* p) {\n  float v;\n  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));\n  return v;\n}\nDI uint16_t ldg_u16(const uint16_t* p) {\n  uint16_t v;\n  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));\n  return v;\n}\nDI uint4 ld_relaxed_v4u(const void* p) {\n  uint4 v;\n  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)\n               : "memory");\n  return v;\n}\nDI void st_relaxed_u64(unsigned long long* p, unsigned long long v) {\n  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");\n}\nDI unsigned long long ld_relaxed_u64(const unsigned long long* p) {\n  unsigned long long v;\n  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");\n  return v;\n}\nDI unsigned long long tagf(float v, unsigned tag) { return ((unsigned long long)tag << 32) | __float_as_uint(v); }\nDI bool bar_red_and(int id, int n, bool c) {   // bar.red.and.pred over n threads of named barrier id\n  uint32_t r;\n  asm volatile("{\\n .reg .pred p, q;\\n setp.ne.u32 q, %3, 0;\\n bar.red.and.pred p, %1, %2, q;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n               : "=r"(r) : "r"(id), "r"(n), "r"((uint32_t)c) : "memory");\n  return r;\n}\nDI void fence_acqrel_cta() { asm volatile("fence.acq_rel.cta;" ::: "memory"); }\nDI void sts_v2(uint32_t a, uint32_t x, uint32_t y) {\n  asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(x), "r"(y) : "memory");\n}\nDI void mbar_complete_tx(uint32_t bar, uint32_t bytes) {   // relaxed: precede with a fence (release pattern)\n  asm volatile("mbarrier.complete_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");\n}\n\n// single-copy atomic, a reader spins until the tag matches -> no fences, no grid barrier (the counter is a hint)\nDI int local_e(int id, int ls) { return (id < 0) ? -1 : (((id - ls) & 255) < 32 ? ((id - ls) & 255) : -1); }\nDI float bf2f(uint16_t h) { return __bfloat162float(__ushort_as_bfloat16(h)); }\n\n#define CP 0\n__device__ unsigned long long g_cp[512][32];\nDI void cpst(int slot) {\n  if (CP) g_cp[blockIdx.x][slot] = gtimer();\n}\nDI void cpadd(int slot, int v) {\n  if (CP) g_cp[blockIdx.x][slot] += v;\n}\n__device__ unsigned long long g_cyc[8][160];\n__device__ int g_dbg[4096];   // [0] = count, then (cta, it, k, sb, word, smem value, global value, 0) records\n__device__ unsigned long long g_trace[20][512];\n__device__ int g_trn[20];\n__shared__ int s_trn[20];\nDI void trc(int code, int arg) {\n  if (TRACE && blockIdx.x == TRCTA && (threadIdx.x & 31) == 0) {\n    const int w = threadIdx.x >> 5;\n    const int i = s_trn[w];\n    if (i < 512) {\n      g_trace[w][i] = ((unsigned long long)code << 56) | ((unsigned long long)(arg & 0xffff) << 40) |\n                      (clock64() & 0xffffffffffull);\n      s_trn[w] = i + 1;\n      g_trn[w] = i + 1;\n    }\n  }\n}\nstruct Env {\n  uint32_t wring, aring, stgb, red;\n  const float* gs13;\n  const float* gs2;\n  const uint16_t* pw;\n  unsigned long long* yg;\n  const uint8_t* inter;\n  int bs, tid, lane, warp;\n#if PNFC\n  uint32_t xnb;   // A5 H1c: smem address of xn\n#endif\n};\n\n\n// one claim (NSPC stages): stage 0\'s wfull was waited for by the caller (it read the claim\'s stage info)\n\ntemplate <int NT>\nDI void claim_run(Smem& S, const Env& V, int& it, int& ncl, const int4 inf0, uint32_t& sink,\n                  unsigned long long (&cy)[8]) {\n  const int lane = V.lane, warp = V.warp, tid = V.tid, g = lane >> 2, c4 = lane & 3;\n  const int ph = inf0.x, k = inf0.y, g0 = inf0.z, ngc = (inf0.w >> 16) & 0xff;\n  const int T = (RCLEAN && BSMAX == 1) ? 1 : S.vk_T[k], e = (RCLEAN && BSMAX == 1) ? 0 : S.vk_e[k];   // A5 RCLEAN (CLEAN2)\n  const bool hot = (RCLEAN && BSMAX == 1) ? false : (ph == 1 && S.vk_h[k]);\n\n  const int gi = SHB ? 2 * (warp / KS) : warp / KS, ks = warp % KS;\n  const bool on = (RCLEAN && BSMAX == 1) ? true : gi < ngc;   // A5 RCLEAN (CLEAN): bs1 claims are always full, ngc == NG\n  uint32_t boff[NT];\n#pragma unroll\n  for (int n = 0; n < NT; ++n) {\n    const int t = min(8 * n + g, T - 1);\n    const int row = hot ? (S.vk_r[k][t] >> 3) : t;\n    boff[n] = row * APITCH + ks * 256 + c4 * 32;\n  }\n  static_assert(APW <= 2, "");\n  (void)e;\n  float acc[NT][4], acb[NT][4], acc2[ACC4 ? NT : 1][4], acb2[ACC4 ? NT : 1][4];\n#pragma unroll\n  for (int n = 0; n < NT; ++n)\n#pragma unroll\n    for (int i = 0; i < 4; ++i) acc[n][i] = acb[n][i] = 0.f;\n#pragma unroll\n  for (int n = 0; n < (ACC4 ? NT : 1); ++n)\n#pragma unroll\n    for (int i = 0; i < 4; ++i) acc2[n][i] = acb2[n][i] = 0.f;\n#if PNFC\n  const uint32_t pnf_xb = ph == 1 ? V.xnb : V.aring, pnf_xs = ph == 1 ? 0u : (uint32_t)AST,\n                 pnf_xsb = ph == 1 ? (uint32_t)(KS * 256) : 0u;\n#endif\n#if DRU\n#pragma unroll\n#endif\n  for (int sb = 0; sb < NSPC; ++sb, ++it) {\n    const int s = it % NS;\n    const uint32_t par = (it / NS) & 1;\n    unsigned long long q0 = TL ? clock64() : 0ull;\n    if (sb) mwait(smem_u32(&S.wfull[s]), par);\n    unsigned long long qa = TL ? clock64() : 0ull;\n    if (!SB1) mwait(smem_u32(&S.afull[s]), par);\n    unsigned long long q1 = TL ? clock64() : 0ull;\n    if (CP && tid == 0) cpst(5);\n    trc(1, it);\n    if (DBGA && ph == 2 && warp == 0) {\n      const uint32_t* gsrc = reinterpret_cast<const uint32_t*>(V.inter + ((size_t)(k * NSPC + sb) * XR) * APITCH);\n      for (int i = lane; i < T * (APITCH / 4); i += 32) {\n        if ((i % (APITCH / 4)) >= KS * 64) continue;\n        const uint32_t sv = lds32(V.aring + s * AST + i * 4);\n        uint32_t gv;\n        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(gv) : "l"(gsrc + i));\n        if (sv != gv) {\n          const int n = atomicAdd(&g_dbg[0], 1);\n          if (n < 500) {\n            int* r = g_dbg + 8 + n * 8;\n            r[0] = blockIdx.x; r[1] = it; r[2] = k; r[3] = sb; r[4] = i; r[5] = (int)sv; r[6] = (int)gv; r[7] = 0;\n          }\n          break;\n        }\n      }\n      __syncwarp();\n    }\n    if (TL) {\n      cy[0] += q1 - q0;\n      cy[ph == 1 ? 4 : 5] += qa - q0;\n      cy[ph == 1 ? 6 : 7] += q1 - qa;\n    }\n    uint4 c0 = make_uint4(0, 0, 0, 0), c1 = c0, d0 = c0, d1 = c0;\n    uint32_t sw = 0, sw2 = 0;\n    uint4 bx[NT][4], by[APW == 2 ? NT : 1][4];\n    if (on) {\n      const uint32_t ab = V.wring + s * WST + (gi * KS + ks) * ATOM;\n      c0 = lds128(ab + lane * 16);\n      c1 = lds128(ab + 512 + lane * 16);\n      sw = lds32(ab + 1024 + lane * 4);\n#if PNFC\n      const uint32_t xs0 = pnf_xb + (uint32_t)s * pnf_xs + (uint32_t)sb * pnf_xsb;\n#else\n      const uint32_t xs0 = V.aring + s * AST;\n#endif\n#pragma unroll\n      for (int n = 0; n < NT; ++n) {\n        bx[n][0] = lds128(xs0 + boff[n]);\n        bx[n][1] = lds128(xs0 + boff[n] + 16);\n        bx[n][2] = lds128(xs0 + boff[n] + 128);\n        bx[n][3] = lds128(xs0 + boff[n] + 144);\n      }\n      if (APW == 2) {\n        const uint32_t ab2 = SHB ? ab + KS * ATOM : ab + NCW * ATOM;\n        d0 = lds128(ab2 + lane * 16);\n        d1 = lds128(ab2 + 512 + lane * 16);\n        sw2 = lds32(ab2 + 1024 + lane * 4);\n#pragma unroll\n        for (int n = 0; n < (APW == 2 ? NT : 0); ++n) {\n          if (SHB) {\n#pragma unroll\n            for (int h = 0; h < 4; ++h) by[n][h] = bx[n][h];\n          } else {\n            by[n][0] = lds128(xs0 + boff[n] + NCW * 256);\n            by[n][1] = lds128(xs0 + boff[n] + NCW * 256 + 16);\n            by[n][2] = lds128(xs0 + boff[n] + NCW * 256 + 128);\n            by[n][3] = lds128(xs0 + boff[n] + NCW * 256 + 144);\n          }\n        }\n      }\n    }\n    __syncwarp();\n    uint32_t c112a = 0u;\n    {   // A5 C112: the release must not issue before every LDS of the slot has landed -> store a value that needs them all\n      uint32_t c112d = 0u;\n      if (on) {\n        c112d = c0.x ^ c1.x ^ sw;\n        if (APW == 2) c112d ^= d0.x ^ d1.x ^ sw2;\n#pragma unroll\n        for (int n = 0; n < NT; ++n) c112d ^= bx[n][0].x ^ bx[n][1].x ^ bx[n][2].x ^ bx[n][3].x;\n#pragma unroll\n        for (int n = 0; n < ((APW == 2 && !SHB) ? NT : 0); ++n) c112d ^= by[n][0].x ^ by[n][1].x ^ by[n][2].x ^ by[n][3].x;\n      }\n      static_assert(!NBAR, "A5 C112F 7: the named-barrier release (NBAR) has no address to carry the dependency");\n      c112a = c112d & c112_zero();\n    }\n    if (NBAR) bar_arrive_n(3 + s, NCT + 64);\n#if DRP\n    else asm volatile("{\\n .reg .pred p;\\n setp.eq.u32 p, %1, 0;\\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\\n}\\n"\n                      ::"r"(smem_u32(&S.wempty[s]) + c112a), "r"(lane) : "memory");\n#else\n    else if (lane == 0) mbar_arrive(smem_u32(&S.wempty[s]) + c112a);\n#endif\n    trc(2, it);\n    if (on) {\n      if (MODE == 1 && APW == 2) {\n        const uint32_t sp0 = m9_scale_pair(sw, 0), sp1 = m9_scale_pair(sw, 1);\n        const uint32_t sq0 = m9_scale_pair(sw2, 0), sq1 = m9_scale_pair(sw2, 1);\n#pragma unroll\n        for (int kb = 0; kb < 8; ++kb) {\n          uint32_t a0, a1, a2, a3, b0, b1, b2, b3;\n          m9_place_r(comp4(kb < 4 ? c0 : c1, kb & 3), a0, a1, a2, a3);\n          m9_place_r(comp4(kb < 4 ? d0 : d1, kb & 3), b0, b1, b2, b3);\n          m9_apply_scale(a0, a1, a2, a3, kb < 4 ? sp0 : sp1);\n          m9_apply_scale(b0, b1, b2, b3, kb < 4 ? sq0 : sq1);\n          const int v = (kb < 4 ? 0 : 2) + ((kb & 3) >> 1), w0 = 2 * (kb & 1);\n#pragma unroll\n          for (int n = 0; n < NT; ++n) {\n            if (ACC4 && (kb & 1)) {\n              mma16816(acc2[ACC4 ? n : 0], a0, a1, a2, a3, comp4(bx[n][v], w0), comp4(bx[n][v], w0 + 1));\n              mma16816(acb2[ACC4 ? n : 0], b0, b1, b2, b3, comp4(by[APW == 2 ? n : 0][v], w0),\n                       comp4(by[APW == 2 ? n : 0][v], w0 + 1));\n            } else {\n              mma16816(acc[n], a0, a1, a2, a3, comp4(bx[n][v], w0), comp4(bx[n][v], w0 + 1));\n              mma16816(acb[n], b0, b1, b2, b3, comp4(by[APW == 2 ? n : 0][v], w0), comp4(by[APW == 2 ? n : 0][v], w0 + 1));\n            }\n          }\n        }\n      } else if (MODE == 1) {\n        const uint32_t sp0 = m9_scale_pair(sw, 0), sp1 = m9_scale_pair(sw, 1);\n#pragma unroll\n        for (int kb = 0; kb < 8; ++kb) {\n          uint32_t a0, a1, a2, a3;\n          m9_place_r(comp4(kb < 4 ? c0 : c1, kb & 3), a0, a1, a2, a3);\n          m9_apply_scale(a0, a1, a2, a3, kb < 4 ? sp0 : sp1);\n          const int v = (kb < 4 ? 0 : 2) + ((kb & 3) >> 1), w0 = 2 * (kb & 1);\n#pragma unroll\n          for (int n = 0; n < NT; ++n) {\n            if (ACC2 && (kb & 1)) mma16816(acb[n], a0, a1, a2, a3, comp4(bx[n][v], w0), comp4(bx[n][v], w0 + 1));\n            else mma16816(acc[n], a0, a1, a2, a3, comp4(bx[n][v], w0), comp4(bx[n][v], w0 + 1));\n          }\n        }\n      } else {\n        sink += d0.x ^ d1.y ^ sw2;\n        sink += c0.x ^ c0.y ^ c0.z ^ c0.w ^ c1.x ^ c1.y ^ c1.z ^ c1.w ^ sw;\n#pragma unroll\n        for (int n = 0; n < NT; ++n)\n#pragma unroll\n          for (int h = 0; h < 4; ++h) sink += bx[n][h].x ^ bx[n][h].y ^ bx[n][h].z ^ bx[n][h].w;\n      }\n    }\n    if (TL) {\n      float tsum = 0.f;\n#pragma unroll\n      for (int n = 0; n < NT; ++n) tsum += acc[n][0];\n      if (tsum != 1.2345e-30f) cy[1] += clock64() - q1;\n    }\n  }\n  unsigned long long q2 = TL ? clock64() : 0ull;\n  trc(3, it);\n  if ((ACC2 || APW == 2) && !SHB) {\n#pragma unroll\n    for (int n = 0; n < NT; ++n)\n#pragma unroll\n      for (int i = 0; i < 4; ++i) acc[n][i] += acb[n][i];\n  }\n  if (ACC4 && !SHB) {\n#pragma unroll\n    for (int n = 0; n < NT; ++n)\n#pragma unroll\n      for (int i = 0; i < 4; ++i) acc[n][i] += acc2[ACC4 ? n : 0][i] + acb2[ACC4 ? n : 0][i];\n  }\n  if (MODE != 1) {\n#pragma unroll\n    for (int n = 0; n < NT; ++n)\n#pragma unroll\n      for (int i = 0; i < 4; ++i) acc[n][i] = __uint_as_float((sink & 0x007fffffu) | 0x30000000u);\n  }\n  // ---------------- claim end: split-K partials -> smem buffer p (2 buffers), handed to the publisher warp ----------\n  const int p = ncl & 1;\n  mwait(smem_u32(&S.redempty[p]), ((ncl >> 1) & 1) ^ 1);\n  float* const red = reinterpret_cast<float*>(__cvta_shared_to_generic(V.red + p * REDB));\n  if (on) {\n#pragma unroll\n    for (int n = 0; n < NT; ++n)\n#pragma unroll\n      for (int i = 0; i < 2; ++i) {\n        const int tk = 8 * n + 2 * c4 + i;\n        if (tk < T) {\n          if (SHB) {\n            red[((gi * KS + ks) * RT + tk) * 16 + g] = acc[n][i];\n            red[((gi * KS + ks) * RT + tk) * 16 + g + 8] = acc[n][2 + i];\n            red[(((gi + 1) * KS + ks) * RT + tk) * 16 + g] = acb[n][i];\n            red[(((gi + 1) * KS + ks) * RT + tk) * 16 + g + 8] = acb[n][2 + i];\n          } else {\n            red[(warp * RT + tk) * 16 + g] = acc[n][i];\n            red[(warp * RT + tk) * 16 + g + 8] = acc[n][2 + i];\n          }\n        }\n      }\n  }\n  if (warp == 0 && lane == 0) S.rinfo[p] = make_int4(ph, k, g0, T | (ngc << 16));\n  __syncwarp();\n  if (lane == 0) mbar_arrive(smem_u32(&S.redfull[p]));\n  trc(4, ncl);\n  ++ncl;\n  if (TL) { cy[2] += clock64() - q2; cy[3] += 1; }\n}\n\n\n\n// B rows into registers and releases its slot, THEN runs stage it\'s decode + MMA (one more stage of slack for the\n\n\nstruct Stg {\n  uint4 c0, c1, b0, b1, b2, b3;\n  uint32_t sw;\n  int4 inf;\n  bool on;\n};\nDI bool stage_load(Smem& S, const Env& V, int itk, Stg& r) {\n  const int lane = V.lane, warp = V.warp, g = lane >> 2, c4 = lane & 3;\n  const int s = itk % NS;\n  const uint32_t par = (itk / NS) & 1;\n  mwait(smem_u32(&S.wfull[s]), par);\n  r.inf = S.sinfo[s];\n  if (r.inf.x == END_PH) return false;\n  if (!SB1) mwait(smem_u32(&S.afull[s]), par);\n  const int k = r.inf.y, T = S.vk_T[k], ngc = (r.inf.w >> 16) & 0xff;\n  const bool hot = r.inf.x == 1 && S.vk_h[k];\n  const int gi = warp / KS, ks = warp % KS;\n  r.on = gi < ngc;\n  if (r.on) {\n    const int t = min(g, T - 1);\n    const int row = hot ? (S.vk_r[k][t] >> 3) : t;\n    const uint32_t ab = V.wring + s * WST + (gi * KS + ks) * ATOM;\n    const uint32_t xb = V.aring + s * AST + row * APITCH + ks * 256 + c4 * 32;\n    r.c0 = lds128(ab + lane * 16);\n    r.c1 = lds128(ab + 512 + lane * 16);\n    r.sw = lds32(ab + 1024 + lane * 4);\n    r.b0 = lds128(xb);\n    r.b1 = lds128(xb + 16);\n    r.b2 = lds128(xb + 128);\n    r.b3 = lds128(xb + 144);\n  }\n  __syncwarp();\n  uint32_t c112a = 0u;\n  {   // A5 C112 (as in claim_run): dependency on every slot LDS before the release\n    uint32_t c112d = 0u;\n    if (r.on) c112d = r.c0.x ^ r.c1.x ^ r.sw ^ r.b0.x ^ r.b1.x ^ r.b2.x ^ r.b3.x;\n    c112a = c112d & c112_zero();\n  }\n  if (NBAR) bar_arrive_n(3 + s, NCT + 64);\n  else if (lane == 0) mbar_arrive(smem_u32(&S.wempty[s]) + c112a);\n  return true;\n}\nDI void stage_math(const Stg& r, float (&acc)[4], float (&acb)[4], uint32_t& sink) {\n  if (!r.on) return;\n  if (MODE == 1) {\n    const uint32_t sp0 = m9_scale_pair(r.sw, 0), sp1 = m9_scale_pair(r.sw, 1);\n#pragma unroll\n    for (int kb = 0; kb < 8; ++kb) {\n      uint32_t a0, a1, a2, a3;\n      m9_place_r(comp4(kb < 4 ? r.c0 : r.c1, kb & 3), a0, a1, a2, a3);\n      m9_apply_scale(a0, a1, a2, a3, kb < 4 ? sp0 : sp1);\n      const uint4& bv = kb < 2 ? r.b0 : kb < 4 ? r.b1 : kb < 6 ? r.b2 : r.b3;\n      const int w0 = 2 * (kb & 1);\n      if (ACC2 && (kb & 1)) mma16816(acb, a0, a1, a2, a3, comp4(bv, w0), comp4(bv, w0 + 1));\n      else mma16816(acc, a0, a1, a2, a3, comp4(bv, w0), comp4(bv, w0 + 1));\n    }\n  } else {\n    sink += r.c0.x ^ r.c0.y ^ r.c0.z ^ r.c0.w ^ r.c1.x ^ r.c1.y ^ r.c1.z ^ r.c1.w ^ r.sw ^ r.b0.x ^ r.b1.y ^ r.b2.z ^\n            r.b3.w;\n  }\n}\nDI void claim_handoff(Smem& S, const Env& V, int& ncl, const int4 inf, const float (&acc)[4], uint32_t sink) {\n  const int lane = V.lane, warp = V.warp, g = lane >> 2, c4 = lane & 3;\n  const int k = inf.y, T = S.vk_T[k], ngc = (inf.w >> 16) & 0xff;\n  const bool on = warp / KS < ngc;\n  const int p = ncl & 1;\n  mwait(smem_u32(&S.redempty[p]), ((ncl >> 1) & 1) ^ 1);\n  float* const red = reinterpret_cast<float*>(__cvta_shared_to_generic(V.red + p * REDB));\n  if (on) {\n#pragma unroll\n    for (int i = 0; i < 2; ++i) {\n      const int tk = 2 * c4 + i;\n      if (tk < T) {\n        const float fake = __uint_as_float((sink & 0x007fffffu) | 0x30000000u);\n        red[(warp * RT + tk) * 16 + g] = MODE == 1 ? acc[i] : fake;\n        red[(warp * RT + tk) * 16 + g + 8] = MODE == 1 ? acc[2 + i] : fake;\n      }\n    }\n  }\n  if (warp == 0 && lane == 0) S.rinfo[p] = make_int4(inf.x, k, inf.z, T | (ngc << 16));\n  __syncwarp();\n  if (lane == 0) mbar_arrive(smem_u32(&S.redfull[p]));\n  ++ncl;\n}\n\n// both stages of a claim (NSPC == 2): stage 0\'s wfull was waited for by the caller\nDI void claim2_run(Smem& S, const Env& V, int& it, int& ncl, const int4 inf0, uint32_t& sink) {\n  Stg ra, rb;\n\n  stage_load(S, V, it, ra);\n  stage_load(S, V, it + 1, rb);\n  it += 2;\n  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acb[4] = {0.f, 0.f, 0.f, 0.f};\n  if (ra.on) {\n    if (MODE == 1) {\n      const uint32_t pa0 = m9_scale_pair(ra.sw, 0), pa1 = m9_scale_pair(ra.sw, 1);\n      const uint32_t pb0 = m9_scale_pair(rb.sw, 0), pb1 = m9_scale_pair(rb.sw, 1);\n#pragma unroll\n      for (int kb = 0; kb < 8; ++kb) {\n        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;\n        m9_place_r(comp4(kb < 4 ? ra.c0 : ra.c1, kb & 3), a0, a1, a2, a3);\n        m9_place_r(comp4(kb < 4 ? rb.c0 : rb.c1, kb & 3), b0, b1, b2, b3);\n        m9_apply_scale(a0, a1, a2, a3, kb < 4 ? pa0 : pa1);\n        m9_apply_scale(b0, b1, b2, b3, kb < 4 ? pb0 : pb1);\n        const uint4& va = kb < 2 ? ra.b0 : kb < 4 ? ra.b1 : kb < 6 ? ra.b2 : ra.b3;\n        const uint4& vb = kb < 2 ? rb.b0 : kb < 4 ? rb.b1 : kb < 6 ? rb.b2 : rb.b3;\n        const int w0 = 2 * (kb & 1);\n        mma16816(acc, a0, a1, a2, a3, comp4(va, w0), comp4(va, w0 + 1));\n        mma16816(acb, b0, b1, b2, b3, comp4(vb, w0), comp4(vb, w0 + 1));\n      }\n    } else {\n      stage_math(ra, acc, acb, sink);\n      stage_math(rb, acc, acb, sink);\n    }\n  }\n#pragma unroll\n  for (int i = 0; i < 4; ++i) acc[i] += acb[i];\n  claim_handoff(S, V, ncl, inf0, acc, sink);\n}\n\n#if BACK\n// ====================== A5 BACK v2 (T = 1): unpooler slice + resid2 folded into rmd\'s END ======================\n#define BK_RPC 8          // unpooler rows per CTA: rows [8c, 8c + 8) of unpooler[:1024] (CTAs c >= 128 have none)\n#define BK_H 8192\n#define BK_NU 1024\n#define BK_GMAX 160\n#ifndef BKPOLL\n#define BKPOLL (1 << 20)\n#endif\n#ifndef BKSLEEP\n#define BKSLEEP 32\n#endif\n#ifndef BKTRAP\n#define BKTRAP 1\n#endif\n#if BKTRAP\n#define BK_TRAP() __trap()\n#else\n#define BK_TRAP() ((void)0)\n#endif\n#ifndef BKWARM\n#define BKWARM 0\n#endif\n#ifndef BKDRYG\n#define BKDRYG 64\n#endif\n#ifndef BKTMA\n#define BKTMA 1\n#endif\n#ifndef BKPF\n#define BKPF 6\n#endif\n#ifndef BKMUG\n#define BKMUG 1\n#endif\n#ifndef BKGATHER\n#define BKGATHER 2\n#endif\n#ifndef BKSL\n#define BKSL 0            // slice copy: 0 all at claims done, 1 all after the END hint barrier, 2 half / half\n#endif\n#ifndef BKCYC\n#define BKCYC 0\n#endif\n#define BK_DMY 640        // bk_mom layout: [0, 640) moments (4 per CTA), [640, 768) dry-run dummy stores, [768, +16 G) cycles\n#define BK_CYO 768\n#define BK_PARAMS , int bk_on, const uint16_t* __restrict__ bk_up, const float* __restrict__ bk_s1, \\\n    const float* __restrict__ bk_al, const float* __restrict__ bk_be, const uint16_t* __restrict__ bk_bw, \\\n    const uint16_t* __restrict__ bk_ow, float* __restrict__ bk_s2, uint16_t* __restrict__ bk_h, unsigned* bk_mu, \\\n    unsigned long long* bk_mom\nDI void bk_st_u32(unsigned* p, unsigned v) { asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }\nDI ulonglong2 bk_ld_v2u64(const unsigned long long* p) {\n  ulonglong2 v;\n  asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p) : "memory");\n  return v;\n}\nDI float bk_lo(uint32_t w) { return __uint_as_float(w << 16); }\nDI float bk_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }\nDI bool bk_fresh4(const uint4& u, unsigned t16) {\n  return (u.x & 0xffffu) == t16 && (u.y & 0xffffu) == t16 && (u.z & 0xffffu) == t16 && (u.w & 0xffffu) == t16;\n}\nDI float bk_dot8(const uint4& ma, const uint4& mb, const uint4& w) {\n  float a = bk_hi(ma.x) * bk_lo(w.x);\n  a = fmaf(bk_hi(ma.y), bk_hi(w.x), a);\n  a = fmaf(bk_hi(ma.z), bk_lo(w.y), a);\n  a = fmaf(bk_hi(ma.w), bk_hi(w.y), a);\n  a = fmaf(bk_hi(mb.x), bk_lo(w.z), a);\n  a = fmaf(bk_hi(mb.y), bk_hi(w.z), a);\n  a = fmaf(bk_hi(mb.z), bk_lo(w.w), a);\n  a = fmaf(bk_hi(mb.w), bk_hi(w.w), a);\n  return a;\n}\n\nDI float bk_wsum8(const float (&a)[8], int lane) {\n  const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;\n  float s4[4], s2[2], s1;\n#pragma unroll\n  for (int i = 0; i < 4; ++i) s4[i] = (b4 ? a[i + 4] : a[i]) + __shfl_xor_sync(0xffffffffu, b4 ? a[i] : a[i + 4], 16);\n#pragma unroll\n  for (int i = 0; i < 2; ++i) s2[i] = (b3 ? s4[i + 2] : s4[i]) + __shfl_xor_sync(0xffffffffu, b3 ? s4[i] : s4[i + 2], 8);\n  s1 = (b2 ? s2[1] : s2[0]) + __shfl_xor_sync(0xffffffffu, b2 ? s2[0] : s2[1], 4);\n  s1 += __shfl_xor_sync(0xffffffffu, s1, 2);\n  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);\n  return s1;\n}\n\nDI float bk_wsum4(const float (&a)[4], int lane) {\n  const bool b4 = lane & 16, b3 = lane & 8;\n  float s2[2], s1;\n#pragma unroll\n  for (int i = 0; i < 2; ++i) s2[i] = (b4 ? a[i + 2] : a[i]) + __shfl_xor_sync(0xffffffffu, b4 ? a[i] : a[i + 2], 16);\n  s1 = (b3 ? s2[1] : s2[0]) + __shfl_xor_sync(0xffffffffu, b3 ? s2[0] : s2[1], 8);\n  s1 += __shfl_xor_sync(0xffffffffu, s1, 4);\n  s1 += __shfl_xor_sync(0xffffffffu, s1, 2);\n  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);\n  return s1;\n}\n// dry (BKWARM): same instruction stream, no TMA / mbarrier waits, every poll fresh, stores to bk_mom[BK_DMY ..]\n__device__ __noinline__ void bk_tail(const int c, const int G, const int tid, const unsigned tag, const unsigned t16,\n                                     const uint32_t wring, const uint32_t bkbar, const uint32_t gbar, const float* __restrict__ s1,\n                                     const float* __restrict__ al, const float* __restrict__ be,\n                                     const uint16_t* __restrict__ bw, const uint16_t* __restrict__ ow,\n                                     float* __restrict__ s2, uint16_t* __restrict__ ho, const unsigned* mu,\n                                     unsigned long long* mom, unsigned long long* st, const int dry,\n                                     const uint32_t r0b, const uint32_t r4b, const uint32_t osmb) {\n  __shared__ float bk_red[NCW][BK_RPC];\n  __shared__ float bk_p[4];\n  __shared__ float bk_tot[4];\n#if !BKTMA\n  __shared__ float bk_mo[4][BK_GMAX];\n#endif\n  static_assert(NCT * 8 == HD, "BACK: 8 m columns per consumer thread");\n  const int lane = tid & 31, warp = tid >> 5;\n  const bool rows = c * BK_RPC < BK_NU;\n#if BKCYC\n  long long cy[8];\n#define BKC(k) if (tid == 0 && !dry) cy[k] = clock64()\n#else\n#define BKC(k)\n#endif\n  BKC(0);\n  if (st && tid == 0 && !dry) st[8] = gtimer();\n#if !ETRIG\n  if (!dry) pdl_wait();\n#endif\n\n  const int q0 = BK_NU + (c * (BK_H - BK_NU)) / G, q1 = BK_NU + ((c + 1) * (BK_H - BK_NU)) / G;\n  const int nr = rows ? BK_RPC : 0, ncol = nr + q1 - q0;\n  const int j = tid < nr ? c * BK_RPC + tid : q0 + tid - nr;\n  float sv = 0.f, alv = 0.f, bev = 0.f, owv = 0.f, bwv = 0.f;\n  if (tid < ncol) {\n    sv = ld_cg_f32(s1 + j);\n    alv = __ldg(al + j);\n    bev = __ldg(be + j);\n    owv = bf2f(__ldg(ow + j));\n    if (tid < nr) bwv = bf2f(__ldg(bw + j));\n  }\n  const uint32_t msm = wring + BK_RPC * HD * 2, osm = osmb;\n  int ph = 0;   // gbar phases used (one per bulk-copy round)\n\n  uint4 ua, ub;\n  float acc[BK_RPC];\n#pragma unroll\n  for (int r = 0; r < BK_RPC; ++r) acc[r] = 0.f;\n#if BKGATHER == 2\n  if (rows && !dry) {\n#pragma unroll 1\n    for (int n = 0; !mbar_try(bkbar, 0); ++n)\n      if (n >= BKPOLL) BK_TRAP();\n  }\n  BKC(1);\n  if (st && tid == 0 && !dry) st[14] = gtimer();\n#if BKMUG\n  if (!dry) {   // A5 sweep BKMUG: light gate before the full mu poll (one u32 per publishing CTA, tight spin, one barrier)\n    if (tid < G) {\n      const int* const q = reinterpret_cast<const int*>(mu + (tid * HD) / G);\n#pragma unroll 1\n      for (int n = 0; ((unsigned)ld_relaxed(q) & 0xffffu) != t16; ++n)\n        if (n >= BKPOLL * 64) BK_TRAP();\n    }\n    bar_named(1, NCT);\n  }\n#endif\n  ua = ld_relaxed_v4u(mu + 8 * tid);\n  ub = ld_relaxed_v4u(mu + 8 * tid + 4);\n#pragma unroll 1\n  for (int n = 0;; ++n) {\n    const bool fa = dry || bk_fresh4(ua, t16), fb = dry || bk_fresh4(ub, t16);\n    if (fa && fb) break;\n    if (n >= BKPOLL) BK_TRAP();\n    __nanosleep(BKSLEEP);\n    if (!fa) ua = ld_relaxed_v4u(mu + 8 * tid);\n    if (!fb) ub = ld_relaxed_v4u(mu + 8 * tid + 4);\n  }\n  if (rows) {\n    const uint32_t sb0 = dry ? wring + BK_RPC * HD * 2 : r0b, sb4 = dry ? wring + BK_RPC * HD * 2 + 4 * (HD * 2) : r4b;\n#pragma unroll\n    for (int r = 0; r < BK_RPC; ++r) acc[r] = bk_dot8(ua, ub, lds128((r < 4 ? sb0 : sb4) + (r & 3) * (HD * 2) + tid * 16));\n  }\n  BKC(2);\n  if (st && tid == 0 && !dry) st[9] = gtimer();\n#elif BKTMA\n#pragma unroll 1\n  for (int round = 0;; ++round) {\n    if (!dry) {\n      if (tid == 0) {\n        fence_proxy_async_global();\n        mbar_expect_tx(gbar, HD * 4);\n#pragma unroll\n        for (int i = 0; i < 4; ++i)\n          bulk_g2s(msm + i * 4096, reinterpret_cast<const uint8_t*>(mu) + i * 4096, 4096, gbar);\n      }\n#pragma unroll 1\n      for (int n = 0; !mbar_try(gbar, ph & 1); ++n)\n        if (n >= BKPOLL) BK_TRAP();\n      ++ph;\n    }\n    ua = lds128(msm + tid * 32);\n    ub = lds128(msm + tid * 32 + 16);\n    const bool fr = dry || (bk_fresh4(ua, t16) && bk_fresh4(ub, t16));\n    fence_proxy_async_smem();\n    if (bar_red_and(1, NCT, fr)) break;\n    if (round >= BKPOLL) BK_TRAP();\n    __nanosleep(BKSLEEP);\n  }\n#else\n  ua = ld_relaxed_v4u(mu + 8 * tid);\n  ub = ld_relaxed_v4u(mu + 8 * tid + 4);\n#pragma unroll 1\n  for (int round = 0;; ++round) {\n    const bool fa = dry || bk_fresh4(ua, t16), fb = dry || bk_fresh4(ub, t16);\n    if (bar_red_and(1, NCT, fa && fb)) break;\n    if (round >= BKPOLL) BK_TRAP();\n    __nanosleep(BKSLEEP);\n    if (!fa) ua = ld_relaxed_v4u(mu + 8 * tid);\n    if (!fb) ub = ld_relaxed_v4u(mu + 8 * tid + 4);\n  }\n#endif\n#if BKGATHER != 2\n  BKC(1);\n  if (st && tid == 0 && !dry) st[9] = gtimer();\n  // (2) the CTA\'s 8 unpooler outputs: row r of the slice sits at wring + r * 8 KB (dry: read elsewhere, results discarded)\n  if (rows) {\n    if (!dry) {\n#pragma unroll 1\n      for (int n = 0; !mbar_try(bkbar, 0); ++n)\n        if (n >= BKPOLL) BK_TRAP();\n    }\n    BKC(2);\n    if (st && tid == 0 && !dry) st[14] = gtimer();\n    const uint32_t sb0 = dry ? wring + BK_RPC * HD * 2 : r0b, sb4 = dry ? wring + BK_RPC * HD * 2 + 4 * (HD * 2) : r4b;\n#pragma unroll\n    for (int r = 0; r < BK_RPC; ++r) acc[r] = bk_dot8(ua, ub, lds128((r < 4 ? sb0 : sb4) + (r & 3) * (HD * 2) + tid * 16));\n  }\n#endif\n  {\n    const float wv = bk_wsum8(acc, lane);\n    if ((lane & 3) == 0) bk_red[warp][((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1)] = wv;\n  }\n  bar_named(1, NCT);\n  BKC(3);\n  if (st && tid == 0 && !dry) st[10] = gtimer();\n  // (3) resid_k moments of this CTA\'s columns (x = 0 past column 1024). x (tid < nr: unpooler row tid) = the fixed-order sum\n  //     of the warps\' partials, bf16-rounded like the GEMV output, times (1 + post_ffn_norm)\n  float a = 0.f, b = 0.f, x = 0.f;\n  if (tid < ncol) {\n    if (tid < nr) {\n      float f = 0.f;\n#pragma unroll\n      for (int w = 0; w < NCW; ++w) f += bk_red[w][tid];\n      x = __bfloat162float(__float2bfloat16(f)) * (1.f + bwv);\n    }\n    a = alv * sv;\n    b = bev * x;\n  }\n  unsigned long long* const mp = dry ? mom + BK_DMY : mom + (size_t)c * 4;\n  if (warp < 2) {\n    const float p4[4] = {x * x, a * a, a * b, b * b};\n    const float pv = bk_wsum4(p4, lane);\n    const int k = ((lane >> 4) & 1) * 2 + ((lane >> 3) & 1);\n    if (warp == 1) {   // warp 1\'s 4 sums -> smem, then arrive (named barrier 3: warps 0-1 only, NBAR == 0 leaves it free)\n      if ((lane & 7) == 0) bk_p[k] = pv;\n      bar_arrive_n(3, 64);\n    } else {\n      bar_named(3, 64);\n      if ((lane & 7) == 0) st_relaxed_u64(mp + k, tagf(pv + bk_p[k], tag));\n    }\n  }\n  BKC(4);\n  if (st && tid == 0 && !dry) st[11] = gtimer();\n\n#if BKTMA\n#pragma unroll 1\n  for (int round = 0;; ++round) {\n    if (!dry) {\n      if (tid == 0) {\n        fence_proxy_async_global();\n        mbar_expect_tx(gbar, G * 32);\n        bulk_g2s(osm, reinterpret_cast<const uint8_t*>(mom), G * 32, gbar);\n      }\n#pragma unroll 1\n      for (int n = 0; !mbar_try(gbar, ph & 1); ++n)\n        if (n >= BKPOLL) BK_TRAP();\n      ++ph;\n    }\n    bool fr = true;\n    if (!dry && tid < G) {\n      const uint4 va = lds128(osm + tid * 32), vb = lds128(osm + tid * 32 + 16);\n      fr = va.y == tag && va.w == tag && vb.y == tag && vb.w == tag;\n    }\n    fence_proxy_async_smem();\n    if (bar_red_and(1, NCT, fr)) break;\n    if (round >= BKPOLL) BK_TRAP();\n    __nanosleep(BKSLEEP);\n  }\n  BKC(5);\n  if (warp < 4) {\n    float v = 0.f;\n#pragma unroll 1\n    for (int i = lane; i < G; i += 32) v += __uint_as_float(lds32(osm + i * 32 + warp * 8));\n#pragma unroll\n    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n    if (lane == 0) bk_tot[warp] = v;\n  }\n#else\n#ifndef BKSPIN\n#define BKSPIN 0\n#endif\n#if BKSPIN   // M8X x3: each watcher thread spins on ITS CTA\'s moments (no per-round block reduction / sleep); one barrier after\n  ulonglong2 va = make_ulonglong2(0ull, 0ull), vb = va;\n#if BKSPIN == 2\n  if (tid < G) {\n    va = bk_ld_v2u64(mom + (size_t)tid * 4);\n    vb = bk_ld_v2u64(mom + (size_t)tid * 4 + 2);\n    if (!dry) {\n#pragma unroll 1\n      for (int n = 0;; ++n) {\n        const ulonglong2 va2 = bk_ld_v2u64(mom + (size_t)tid * 4), vb2 = bk_ld_v2u64(mom + (size_t)tid * 4 + 2);\n        if ((unsigned)(va.x >> 32) == tag && (unsigned)(va.y >> 32) == tag && (unsigned)(vb.x >> 32) == tag && (unsigned)(vb.y >> 32) == tag) break;\n        va = va2;\n        vb = vb2;\n        if (n >= BKPOLL * 64) BK_TRAP();\n      }\n    }\n  }\n#else\n  if (tid < G) {\n#pragma unroll 1\n    for (int n = 0;; ++n) {\n      va = bk_ld_v2u64(mom + (size_t)tid * 4);\n      vb = bk_ld_v2u64(mom + (size_t)tid * 4 + 2);\n      if (dry) break;\n      if ((unsigned)(va.x >> 32) == tag && (unsigned)(va.y >> 32) == tag && (unsigned)(vb.x >> 32) == tag && (unsigned)(vb.y >> 32) == tag) break;\n      if (n >= BKPOLL * 64) BK_TRAP();\n    }\n  }\n#endif\n#else\n  ulonglong2 va = make_ulonglong2(0ull, 0ull), vb = va;\n  if (tid < G) {\n    va = bk_ld_v2u64(mom + (size_t)tid * 4);\n    vb = bk_ld_v2u64(mom + (size_t)tid * 4 + 2);\n  }\n#pragma unroll 1\n  for (int round = 0;; ++round) {\n    const bool fr = dry || tid >= G || ((unsigned)(va.x >> 32) == tag && (unsigned)(va.y >> 32) == tag &&\n                                        (unsigned)(vb.x >> 32) == tag && (unsigned)(vb.y >> 32) == tag);\n    if (bar_red_and(1, NCT, fr)) break;\n    if (round >= BKPOLL) BK_TRAP();\n    __nanosleep(BKSLEEP);\n    if (!fr) {\n      va = bk_ld_v2u64(mom + (size_t)tid * 4);\n      vb = bk_ld_v2u64(mom + (size_t)tid * 4 + 2);\n    }\n  }\n#endif\n  BKC(5);\n  if (tid < G) {\n    bk_mo[0][tid] = __uint_as_float((unsigned)va.x);\n    bk_mo[1][tid] = __uint_as_float((unsigned)va.y);\n    bk_mo[2][tid] = __uint_as_float((unsigned)vb.x);\n    bk_mo[3][tid] = __uint_as_float((unsigned)vb.y);\n  }\n  bar_named(1, NCT);\n  if (warp < 4) {\n    float v = 0.f;\n#pragma unroll 1\n    for (int i = lane; i < G; i += 32) v += bk_mo[warp][i];\n#pragma unroll\n    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n    if (lane == 0) bk_tot[warp] = v;\n  }\n#endif\n  bar_named(1, NCT);\n  BKC(6);\n  if (st && tid == 0 && !dry) st[12] = gtimer();\n  const float rx = rsqrtf(bk_tot[0] * (1.f / BK_H) + 1e-8f);\n  const float ss = bk_tot[1] + 2.f * rx * bk_tot[2] + rx * rx * bk_tot[3];\n  const float rs = rsqrtf(ss * (1.f / BK_H) + 1e-5f);\n  if (tid < ncol) {\n    const float sn = a + b * rx;\n    const int jw = dry ? tid : j;\n    (dry ? reinterpret_cast<float*>(mom + BK_DMY + 4) : s2)[jw] = sn;\n    (dry ? reinterpret_cast<uint16_t*>(mom + BK_DMY + 40) : ho)[jw] = __bfloat16_as_ushort(__float2bfloat16(sn * rs * (1.f + owv)));\n  }\n  BKC(7);\n  if (st && tid == 0 && !dry) st[13] = gtimer();\n#if BKCYC\n  if (tid == 0 && !dry) {\n#pragma unroll\n    for (int k = 0; k < 7; ++k) mom[BK_CYO + (size_t)c * 16 + k] = (unsigned long long)(cy[k + 1] - cy[k]);\n  }\n#endif\n#undef BKC\n}\n#else\n#define BK_PARAMS\n#endif\nextern "C" __global__ void __launch_bounds__(NTHR, CPB)\n    rmd_moe(const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w2, const float* __restrict__ gs13,\n            const float* __restrict__ gs2, const uint16_t* __restrict__ x, const int* __restrict__ ids,\n            const float* __restrict__ tw, const uint16_t* __restrict__ pw, int bs, LS_PARAM, Ctl* ctl,\n            unsigned long long* ssp, uint8_t* inter, uint8_t* xs, unsigned long long* yg, uint16_t* __restrict__ out,\n            unsigned long long* stamps BK_PARAMS, int rfl, int* __restrict__ s1pf, int* __restrict__ s1pg\n#if PNFC\n            , const uint16_t* __restrict__ pnfg   // A5 H1c: pre_expert_norm (compile-time prenorm fold, T = 1)\n#endif\n            ) {\n  extern __shared__ __align__(1024) uint8_t smraw[];\n  __shared__ Smem S;\n#if PNFC\n  __shared__ __align__(16) uint16_t s_xn[HD];\n  __shared__ float s_pnfp[NCW];\n#endif\n  const int ls = __ldg(lsp);  // DL: local_start = graph input (device tensor)\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int G = gridDim.x, c = blockIdx.x;\n  const int R = bs * 8;\n  const uint32_t wring = smem_u32(smraw), aring = wring + NS * WST, stgb = aring + NS * AST, tstg = stgb + PB * STG,\n                 redb = tstg + XSB, pwsb = redb + 2 * REDB;\n  const uint32_t llb = pwsb + PWSB;   // LLI 6: raw LL units of the W2 stages\' slices [NS][XR][1024] x 8 B\n  unsigned long long ts[8] = {0, 0, 0, 0, 0, 0, 0, 0};\n  if (TL) ts[0] = gtimer();\n  if (CP && tid == 0) {\n#pragma unroll\n    for (int i = 9; i < 32; ++i) g_cp[blockIdx.x][i] = 0;\n    cpst(0);\n  }\n\n#if PDLW == 2\n  pdl_wait();\n#endif\n  if (PDLW == 1 && (rfl & 2)) pdl_wait();\n\n#if PNFC\n  uint4 pnf_g = make_uint4(0u, 0u, 0u, 0u);   // A5 H1c: 8 bf16 of pre_expert_norm per consumer thread (a weight: pre-wait)\n  if (tid < NCT) pnf_g = __ldg(reinterpret_cast<const uint4*>(pnfg) + tid);\n#endif\n  int pid0 = -1;\n  float ptw0 = 0.f;\n  int idr = -1;\n  float twr = 0.f;\n  if (BSMAX > 1 && tid < R) {\n    idr = ldg_s32(ids + tid);\n    twr = ldg_f32(tw + tid);\n  }\n  if (BSMAX == 1 && warp == WP && lane < R) {\n    if (rfl & 8) {   // A5 RMD-EARLY: fp_k\'s early-topk publication (MK1 PUBC: release-add after its ids / tw stores)\n      const int e1 = ld_relaxed(s1pg) + 1;\n      const unsigned long long tq = gtimer();\n      while (ld_acquire(s1pf) < e1) {   // every routing lane acquires for its own ids / tw loads below\n        if (gtimer() - tq > 50000000ull) {\n          printf("RMD-EARLY: no publication after 50 ms (block %d lane %d flag %d want %d)\\n", blockIdx.x, lane,\n                 ld_relaxed(s1pf), e1);\n          __trap();\n        }\n        __nanosleep(32);\n      }\n    }\n    pid0 = ldg_s32(ids + lane);\n    ptw0 = ldg_f32(tw + lane);\n  }\n#if XPF && !PDLW\n  if (warp == WA && lane == 0) {\n    const int xb = bs * HD * 2, chunk = ((xb + G - 1) / G + 15) & ~15, o = c * chunk;\n    if (o < xb) bulk_prefetch_l2(reinterpret_cast<const uint8_t*>(x) + o, (uint32_t)min(chunk, xb - o));\n  }\n#endif\n  const int pc0 = (c * HD) / G, pnc = ((c + 1) * HD) / G - pc0;\n  uint4 pw_r[(HD / 8 + NCT - 1) / NCT];   // pw -> smem (16 B chunks per consumer thread; stored once loaded)\n#pragma unroll\n  for (int i = 0; i < (HD / 8 + NCT - 1) / NCT; ++i) {\n    pw_r[i] = make_uint4(0, 0, 0, 0);\n    const int ch = tid + i * NCT;\n    if (tid < NCT && ch < HD / 8) {\n      asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"\n                   : "=r"(pw_r[i].x), "=r"(pw_r[i].y), "=r"(pw_r[i].z), "=r"(pw_r[i].w)\n                   : "l"(pw + ch * 8));\n    }\n  }\n  int bar0 = 0;\n  if (tid == 0) bar0 = ld_relaxed(&ctl->bar);   // issued with the other entry loads, consumed after the barrier\n  if (tid == 0) {\n    for (int s = 0; s < NS; ++s) {\n      mbar_init(smem_u32(&S.wfull[s]), 1);\n      if (LLI == 6) mbar_init(smem_u32(&S.llbar[s]), 1);\n      mbar_init(smem_u32(&S.wempty[s]), NCW + 1);\n\n                                                      // stages and read the NEXT use\'s stage info)\n      mbar_init(smem_u32(&S.afull[s]), 1);\n      mbar_init(smem_u32(&S.sinf[s]), 1);\n    }\n    for (int b = 0; b < 2; ++b) {\n      mbar_init(smem_u32(&S.redfull[b]), NCW);\n      mbar_init(smem_u32(&S.redempty[b]), 1);\n    }\n    mbar_init(smem_u32(&S.pdone), 1);\n    mbar_init(smem_u32(&S.rdone), 1);\n    mbar_init(smem_u32(&S.gready), 1);\n    mbar_init(smem_u32(&S.tmb), 1);\n    if (BACK) { mbar_init(smem_u32(&S.bk_bar), 1); mbar_init(smem_u32(&S.bk_bar2), 1); }\n    fence_mbar_init();\n    S.xsok = 0;\n    S.ph2 = 0;\n    S.pubdone = 0;\n    S.rq_tail = 0;\n    S.rq_head = 0;\n  }\n  for (int i = tid; i < KMAX * XR; i += NTHR) S.ssacc[i] = 0.f;\n  for (int i = tid; i < KMAX; i += NTHR) S.wrdy[i] = 0;\n  if (TRACE && tid < 20) s_trn[tid] = 0;\n  if (MODE == 1 && warp == WWAT) {   // global scales -> smem (read at every claim end by the publisher)\n    S.gsc[0][lane] = __ldg(gs13 + lane) * TWO70;\n    S.gsc[1][lane] = __ldg(gs2 + lane) * TWO70;\n  }\n  // ---------------- routing, BEFORE the CTA barrier (tables read after it) ----------------\n  if (warp == WP) {\n    const int el = lane < R ? local_e(pid0, ls) : -1;\n    const unsigned msk = __reduce_or_sync(0xffffffffu, el >= 0 ? 1u << el : 0u);\n    if (CP && lane == 0) cpst(24);\n    if (lane < R) {\n      const int k = __popc(msk & ((1u << (el & 31)) - 1u));\n      S.r_k[lane] = el >= 0 ? (short)k : (short)-1;\n      S.r_t[lane] = el >= 0 ? 0 : -1;\n      S.tw[lane] = ptw0;\n      if (el >= 0) {\n        S.vk_e[k] = el;\n        S.vk_T[k] = 1;\n        S.vk_h[k] = 0;\n        S.vk_r[k][0] = (short)lane;\n      }\n    }\n    if (lane == 0) { S.K = __popc(msk); S.nhot = 0; }\n    // startup L2 prefetch: the weights of this CTA\'s first SPF W13 stages (static claims c, c + G; stage = 16 atoms of\n\n    // first weight TMA (~0.8 us later, after the CTA barrier)\n    {\n      constexpr int nsb = SPF >= 2 ? 2 : 1, ncl = SPF >= 4 ? 2 : 1;\n      static_assert(SC1 >= ncl, "SPF: the prefetched claims are static");\n      if (lane < ncl * NG && !(rfl & 4)) {\n        const int ci = lane / NG, gl = lane % NG, u = c + ci * G;\n        if (u < __popc(msk) * G13 / NG) {\n          const int gidx = u * NG, k = gidx / G13, g0 = gidx % G13;\n          unsigned mm = msk;\n          for (int i = 0; i < k; ++i) mm &= mm - 1u;\n          long long off = (long long)(__ffs(mm) - 1) * (G13 * 32 * ATOM) + (long long)(g0 + gl) * 32 * ATOM;\n          if (LMODE) off %= (long long)LWIN;\n          bulk_prefetch_l2(w13 + off, nsb * KS * ATOM);\n        }\n      }\n    }\n  }\n  __syncthreads();   // the only CTA-wide barrier (mbarrier inits, routing tables)\n  if (CP && tid == 0) cpst(25);\n  if (tid == 0) {   // the generation is only waited for here, off the barrier path\n    S.gen = bar0 / G;\n    mbar_arrive(smem_u32(&S.gready));\n  }\n\n\n  if (warp == WP) {\n    const int Kp = S.K;\n    if (lane == 0) mbar_arrive(smem_u32(&S.rdone) + ((unsigned)Kp & c112_zero()));\n    if (TL && lane == 0 && S.K != -12345) ts[1] = gtimer();\n    int par = -1;\n    const uint64_t pol = LMODE ? policy_evict_last() : policy_evict_first();\n    const uint8_t* const xb = reinterpret_cast<const uint8_t*>(x);\n    int it = 0;\n#if PDLW\n    bool pdl_done = false;   // MK2 PDLW: x copies of the first NS stages deferred until griddepcontrol.wait\n    int ndx = 0;\n    uint32_t dx_d[NS], dx_b[NS];\n    const uint8_t* dx_s[NS];\n#endif\n    for (int ph = 1; ph <= 2; ++ph) {\n      const int gpg = ph == 1 ? G13 : G2;\n      const int U = Kp * gpg / NG;\n      const int SC = ph == 1 ? SC1 : SC2;\n      auto qp = [&]() -> int* {\n        if (par < 0) {\n          mbar_wait(smem_u32(&S.gready), 0);\n          par = S.gen & 1;\n        }\n        return &ctl->q[par][ph - 1];\n      };\n      const uint8_t* const wb = ph == 1 ? w13 : w2;\n      const long long epb = (long long)gpg * 32 * ATOM;\n\n\n      int ns = 0, nt = -1;\n      const int Ud = (ph == 2 && LASTST && U > 0) ? U - gpg / NG : U;\n      auto fetch = [&]() -> int {\n        if (ns < SC && c + ns * G < Ud) return c + G * ns++;\n        ns = SC;\n        if (nt < 0) {\n          const int v = Ud > SC * G ? SC * G + atom_relaxed_add(qp(), 1) : Ud;\n          if (v < Ud) return v;\n          nt = 0;\n        }\n        const int v = Ud + c + G * nt++;\n        return v < U ? v : U;\n      };\n      int fq[CLA];\n      if (lane == 0) {\n#pragma unroll\n        for (int i = 0; i < CLA; ++i) fq[i] = fetch();\n        if (ph == 2) { sts_rel(&S.ph2, 1); cpst(12); }\n      }\n      for (;;) {\n        const int u = __shfl_sync(0xffffffffu, lane == 0 ? fq[0] : 0, 0);\n        trc(12, u);\n        if (u >= U) break;\n        if (lane == 0) {\n#pragma unroll\n          for (int i = 0; i + 1 < CLA; ++i) fq[i] = fq[i + 1];\n          fq[CLA - 1] = fetch();\n        }\n        const int gidx = u * NG, k = gidx / gpg, g0 = gidx % gpg;\n        const int e = S.vk_e[k], T = S.vk_T[k];\n        const bool hotx = ph == 1 && S.vk_h[k];\n        const uint8_t* xrow = xb + (size_t)((ph == 1 && lane < T) ? (S.vk_r[k][lane] >> 3) : 0) * (HD * 2);\n        for (int sb = 0; sb < NSPC; ++sb, ++it) {\n          const int s = it % NS;\n          const uint32_t fb = smem_u32(&S.wfull[s]), ab = smem_u32(&S.afull[s]);\n          if (NBAR && it >= NS) bar_named(3 + s, NCT + 64);   // the consumers released stage it - NS\n          if (lane == 0) {\n            if (!NBAR) mwait(smem_u32(&S.wempty[s]), ((it / NS) & 1) ^ 1);\n            trc(10, it);\n\n            const bool pin = !NOLOAD && PINTER && ph == 2 && ((lds_acq(&S.wrdy[k]) >> sb) & 1);\n            const bool llp = LLI == 6 && ph == 2 && !NOLOAD && (!LLPR || ((lds_acq(&S.wrdy[k]) >> sb) & 1));\n            S.sinfo[s] = make_int4(ph, k, g0, sb | ((sb == NSPC - 1) << 8) | (NG << 16) | (pin || llp ? 1 << 24 : 0));\n            const uint32_t fbd = fb + (((unsigned)(e ^ T)) & c112_zero());\n            if (SB1) {\n#if PNFC\n              const int abytes = ph == 1 ? (hotx ? bs * APITCH : 0) : T * APITCH;   // (A5 H1c: W13 x = smem xn)\n#else\n              const int abytes = ph == 1 ? (hotx ? bs * APITCH : T * KS * 256) : T * APITCH;\n#endif\n              if (NOLOAD) mbar_arrive(fbd);\n              else mbar_expect_tx(fbd, NG * KS * ATOM + abytes);\n              if (llp) {\n                mbar_expect_tx(smem_u32(&S.llbar[s]), T * 8192);   // them while the weights stream\n                bulk_g2s(llb + s * (XR * 8192), inter + ((size_t)(k * NSPC + sb) * XR) * 8192, T * 8192, smem_u32(&S.llbar[s]));\n              }\n              mbar_arrive(smem_u32(&S.sinf[s]));\n              if (pin) {\n                fence_proxy_async_global();\n                bulk_g2s(aring + s * AST, inter + ((size_t)(k * NSPC + sb) * XR) * APITCH, T * APITCH, fb);\n              }\n            } else {\n              mbar_arrive(smem_u32(&S.sinf[s]));\n              if (NOLOAD) {\n                if (ph == 1) mbar_arrive(ab);\n                mbar_arrive(fb);\n              } else if (ph == 1 && !hotx) mbar_expect_tx(ab, T * KS * 256);\n              if (pin) {\n                fence_proxy_async_global();\n                mbar_expect_tx(ab, T * APITCH);\n                bulk_g2s(aring + s * AST, inter + ((size_t)(k * NSPC + sb) * XR) * APITCH, T * APITCH, ab);\n              }\n              if (!NOLOAD) mbar_expect_tx(fb, NG * KS * ATOM);\n            }\n          }\n          __syncwarp();\n          trc(11, it);\n          if (NOLOAD) continue;\n#if PDLW\n          if (!pdl_done && (rfl & 4)) {\n            pdl_wait();\n            pdl_done = true;\n          }\n          if (lane < NG) {\n            long long off = e * epb + ((long long)(g0 + lane) * 32 + sb * KS) * ATOM;\n            if (LMODE) off %= (long long)LWIN;\n            bulk_g2s_hint(wring + s * WST + lane * (KS * ATOM), wb + off, KS * ATOM, fb, pol);\n          }\n#if PNFC\n          if (false) {\n#else\n          if (ph == 1 && !hotx && lane < T) {\n#endif\n            if (pdl_done) {\n              bulk_g2s(aring + s * AST + lane * APITCH, xrow + sb * (KS * 256), KS * 256, SB1 ? fb : ab);\n            } else {\n              dx_d[ndx] = aring + s * AST + lane * APITCH;\n              dx_s[ndx] = xrow + sb * (KS * 256);\n              dx_b[ndx] = SB1 ? fb : ab;\n              ++ndx;\n            }\n          }\n          if (!pdl_done && it + 1 >= NS) {   // ring full: the next stage needs a released slot, i.e. x -> wait now\n            pdl_wait();\n            pdl_done = true;\n            for (int i = 0; i < ndx; ++i) bulk_g2s(dx_d[i], dx_s[i], KS * 256, dx_b[i]);\n            ndx = 0;\n          }\n#else\n          if (ph == 1 && !hotx && lane < T)\n            bulk_g2s(aring + s * AST + lane * APITCH, xrow + sb * (KS * 256), KS * 256, SB1 ? fb : ab);\n          if (lane < NG) {\n            long long off = e * epb + ((long long)(g0 + lane) * 32 + sb * KS) * ATOM;\n            if (LMODE) off %= (long long)LWIN;\n            bulk_g2s_hint(wring + s * WST + lane * (KS * ATOM), wb + off, KS * ATOM, fb, pol);\n          }\n#endif\n          if (CP && it == 0 && lane == 0) cpst(14);\n          if (SDLY && it == 0) __nanosleep(SDLY);\n        }\n      }\n    }\n#if PDLW\n    if (!pdl_done) {   // fewer than NS stages in total: wait + deferred x copies here\n      pdl_wait();\n      pdl_done = true;\n      for (int i = 0; i < ndx; ++i) bulk_g2s(dx_d[i], dx_s[i], KS * 256, dx_b[i]);\n      ndx = 0;\n    }\n#endif\n    if (NBAR && it >= NS) bar_named(3 + it % NS, NCT + 64);\n    if (lane == 0) {\n      const int s = it % NS;\n      if (!NBAR) mwait(smem_u32(&S.wempty[s]), ((it / NS) & 1) ^ 1);\n      S.sinfo[s] = make_int4(END_PH, 0, 0, 0);\n      mbar_arrive(smem_u32(&S.sinf[s]));\n      mbar_arrive(smem_u32(&S.wfull[s]));\n#if BACK\n      if ((rfl & 4096) && bk_on && c * BK_RPC < BK_NU) {\n        const uint8_t* const up = reinterpret_cast<const uint8_t*>(bk_up) + (size_t)c * (BK_RPC * HD * 2);\n        if (it > 0) mwait(smem_u32(&S.wfull[(it - 1) % NS]), ((it - 1) / NS) & 1);\n        mbar_expect_tx(smem_u32(&S.bk_bar), BK_RPC * HD * 2);\n        bulk_g2s(wring + s * WST, up, 16384, smem_u32(&S.bk_bar));\n        bulk_g2s(wring + s * WST + 16384, up + 16384, 16384, smem_u32(&S.bk_bar));   // rows 2-3 / (released above)\n        const int s2 = (it + 1) % NS;\n        mwait(smem_u32(&S.wempty[s2]), (((it + 1) / NS) & 1) ^ 1);   // the slot of stage it - NS + 1 released (ring protocol)\n        bulk_g2s(wring + s2 * WST, up + 32768, 16384, smem_u32(&S.bk_bar));\n        bulk_g2s(wring + s2 * WST + 16384, up + 49152, 16384, smem_u32(&S.bk_bar));\n      }\n#endif\n    }\n    if (TL && lane == 0 && stamps) stamps[(size_t)c * 32 + 1] = ts[1];\n    return;\n  }\n\n  if (warp == WA) {\n    if (PDLW) pdl_wait();\n    mbar_wait(smem_u32(&S.rdone), 0);\n    mbar_wait(smem_u32(&S.gready), 0);\n    int* const rdyg = ctl->rdy[S.gen & 1];\n    int rhead = 0, n13 = 0;\n    auto confirm = [&]() {};\n\n    auto ready = [&](int k, int sb) -> bool { return __shfl_sync(0xffffffffu, (lds_acq(&S.wrdy[k]) >> sb) & 1, 0); };\n\n    auto wait_slice = [&](int k, int sb) {\n      const int* const pc = rdyg + k * NSPC + sb;\n      int v[4] = {0, 0, 0, 0};\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        if (lane == 0) v[i] = ld_relaxed(pc);\n        __nanosleep(APOLL);\n      }\n      for (bool go = true; go;) {\n#pragma unroll\n        for (int i = 0; i < 4; ++i) {\n          if (__shfl_sync(0xffffffffu, v[i], 0) >= SLG || ready(k, sb)) { go = false; break; }\n          confirm();\n          if (lane == 0) v[i] = ld_relaxed(pc);\n          __nanosleep(APOLL);\n        }\n      }\n      if (WACQ && lane == 0) (void)ld_acquire(pc);\n      __syncwarp();\n    };\n    auto done_stage = [&](int s_) {\n      __syncwarp();\n      if (lane == 0) mbar_arrive(smem_u32(&S.wempty[s_]));\n    };\n    // LL W2 stages: warp P\'s copy of a ready slice\'s units (issued ahead of the stage\'s weights) is waited for on\n    // llbar (the TMA completion wakes warp A), the tags are checked (batched 16 B smem loads), the payloads go to the\n\n    // transfer. No warp-P copy (slice not marked ready yet) or a stale one: the slice\'s counter (v4\'s wait_slice), then\n    // warp A copies the units itself. W13 stages as in v4.\n    static_assert(!ACONF && !PINTER && XR == 1, "LLI 6: plain warp A, bs1 bucket");\n    {\n      const unsigned lltag = (unsigned)S.gen + 1u;\n      unsigned llpar = 0;\n      for (int it = 0;; ++it) {\n        const int s = it % NS;\n        const uint32_t par = (it / NS) & 1;\n        mwait(smem_u32(&S.sinf[s]), par);\n        const int4 inf = S.sinfo[s];\n        if (inf.x == END_PH) break;\n        trc(20, it);\n        const int k = inf.y, sb = inf.w & 255, T = S.vk_T[k];\n        if (inf.x == 1) {\n          if (S.vk_h[k]) {\n            while (!__shfl_sync(0xffffffffu, lds_acq(&S.xsok), 0)) __nanosleep(32);\n            if (lane == 0) {\n              fence_proxy_async_global();\n              bulk_g2s(aring + s * AST, xs + (size_t)sb * bs * APITCH, bs * APITCH, smem_u32(&S.wfull[s]));\n            }\n          }\n          done_stage(s);\n          continue;\n        }\n        if (NOLOAD) { done_stage(s); continue; }\n        const uint32_t raw = llb + s * (XR * 8192), dst = aring + s * AST;\n        bool pc = (inf.w >> 24) & 1;\n        for (int round = 0;; ++round) {\n          if (!pc) {\n            if (!NODEP && !ready(k, sb)) wait_slice(k, sb);\n            else if (round) __nanosleep(LLSLEEP);\n            if (lane == 0) {\n              mbar_expect_tx(smem_u32(&S.llbar[s]), T * 8192);\n              bulk_g2s(raw, inter + ((size_t)(k * NSPC + sb) * XR) * 8192, T * 8192, smem_u32(&S.llbar[s]));\n            }\n          }\n          mwait(smem_u32(&S.llbar[s]), (llpar >> s) & 1);\n          llpar ^= 1u << s;\n          bool ok = true;\n#pragma unroll 1\n          for (int t = 0; t < T; ++t)\n#pragma unroll 1\n            for (int h = 0; h < 2; ++h) {\n              uint4 u[8];\n#pragma unroll\n              for (int q = 0; q < 8; ++q) u[q] = lds128(raw + t * 8192 + (8 * h + q) * 512 + lane * 16);\n#pragma unroll\n              for (int q = 0; q < 8; ++q) {\n                ok &= (u[q].y == lltag) & (u[q].w == lltag);\n                sts_v2(dst + t * APITCH + (8 * h + q) * 256 + lane * 8, u[q].x, u[q].z);\n              }\n            }\n          if (__all_sync(0xffffffffu, ok)) break;\n          pc = false;\n        }\n        __syncwarp();\n        if (lane == 0) {\n          fence_acqrel_cta();   // the warp\'s smem stores (ordered by __syncwarp) before the relaxed complete_tx\n          mbar_complete_tx(smem_u32(&S.wfull[s]), T * APITCH);\n          cpst(4);\n        }\n        done_stage(s);\n      }\n    }\n    if (false)\n    for (int it = 0;; ++it) {\n      const int s = it % NS;\n      const uint32_t par = (it / NS) & 1;\n      if (ACONF) {\n        while (!__shfl_sync(0xffffffffu, (int)mbar_test(smem_u32(&S.sinf[s]), par), 0)) {\n          confirm();\n          __nanosleep(32);\n        }\n      } else mwait(smem_u32(&S.sinf[s]), par);\n      const int4 inf = S.sinfo[s];\n      if (inf.x == END_PH) break;\n      trc(20, it);\n      const int k = inf.y, sb = inf.w & 255, T = S.vk_T[k];\n      const uint32_t ab = SB1 ? smem_u32(&S.wfull[s]) : smem_u32(&S.afull[s]);\n      if (inf.x == 1) {\n        n13 += (inf.w >> 8) & 1;\n        if (!S.vk_h[k]) { done_stage(s); continue; }\n        while (!__shfl_sync(0xffffffffu, lds_acq(&S.xsok), 0)) {\n          confirm();\n          __nanosleep(32);\n        }\n        if (lane == 0) {\n          fence_proxy_async_global();\n          if (!SB1) mbar_expect_tx(ab, bs * APITCH);\n          bulk_g2s(aring + s * AST, xs + (size_t)sb * bs * APITCH, bs * APITCH, ab);\n        }\n        done_stage(s);\n        continue;\n      }\n      if ((inf.w >> 24) & 1) { done_stage(s); continue; }\n      if (NOLOAD) {\n        if (!SB1 && lane == 0) mbar_arrive(ab);\n        done_stage(s);\n        continue;\n      }\n      if (!NODEP && !ready(k, sb)) wait_slice(k, sb);\n      if (lane == 0) {\n        fence_proxy_async_global();\n        if (!SB1) mbar_expect_tx(ab, T * APITCH);\n        bulk_g2s(aring + s * AST, inter + ((size_t)(k * NSPC + sb) * XR) * APITCH, T * APITCH, ab);\n        cpst(4);\n      }\n      done_stage(s);\n    }\n    if (ACONF)\n      while (rhead < n13) {\n        confirm();\n        __nanosleep(32);\n      }\n    return;\n  }\n\n  if (warp == WPUB) {\n    if (PDLW) pdl_wait();\n    mbar_wait(smem_u32(&S.gready), 0);\n    if (lane == 0) {\n      if (S.nhot > 0) {\n        constexpr int BB = KS * 256, PERB = XSB / BB;\n        const int nb = bs * NSPC;\n        int nmine = 0, tph = 0;\n        for (int j0 = c; j0 < nb; j0 += G * PERB) {\n          int n = 0;\n          for (int j = j0; j < nb && n < PERB; j += G, ++n) {}\n          mbar_expect_tx(smem_u32(&S.tmb), n * BB);\n          for (int i = 0, j = j0; i < n; ++i, j += G) {\n            const int tok = j / NSPC, sbj = j % NSPC;\n            bulk_g2s(tstg + i * BB, reinterpret_cast<const uint8_t*>(x) + (size_t)tok * (HD * 2) + sbj * BB, BB,\n                     smem_u32(&S.tmb));\n          }\n          mbar_wait(smem_u32(&S.tmb), tph);\n          tph ^= 1;\n          for (int i = 0, j = j0; i < n; ++i, j += G) {\n            const int tok = j / NSPC, sbj = j % NSPC;\n            bulk_s2g(xs + ((size_t)sbj * bs + tok) * APITCH, tstg + i * BB, BB);\n          }\n          bulk_commit();\n          bulk_wait0();\n          fence_proxy_async_global();\n          for (int i = 0, j = j0; i < n; ++i, j += G) {\n            const int tok = j / NSPC, sbj = j % NSPC;\n            const uint8_t* gb = xs + ((size_t)sbj * bs + tok) * APITCH;\n            for (int o = 0; o < BB; o += 16) {\n              const uint4 want = lds128(tstg + i * BB + o);\n              uint4 got = ld_relaxed_v4u(gb + o);\n              while (got.x != want.x || got.y != want.y || got.z != want.z || got.w != want.w) got = ld_relaxed_v4u(gb + o);\n            }\n          }\n          nmine += n;\n        }\n        if (nmine) {\n          bulk_wait0();\n          fence_proxy_async_global();\n          red_relaxed_add(&ctl->xsr[S.gen & 1], nmine);\n        }\n      }\n    }\n    __syncwarp();\n\n    int* const rdy = ctl->rdy[S.gen & 1];\n    const uint16_t* const pws = reinterpret_cast<const uint16_t*>(__cvta_shared_to_generic(pwsb));\n    int n13 = 0;\n    for (int n = 0;; ++n) {\n      const int p = n & 1;\n      mwait(smem_u32(&S.redfull[p]), (n >> 1) & 1);\n      const int4 ri = S.rinfo[p];\n      if (ri.x == END_PH) break;\n      trc(30, n);\n      const int k = ri.y, g0 = ri.z, T = ri.w & 0xffff, ngc = ri.w >> 16, e = S.vk_e[k];\n      const float* const red = reinterpret_cast<const float*>(__cvta_shared_to_generic(redb + p * REDB));\n      const float gsc = MODE == 1 ? S.gsc[ri.x == 1 ? 0 : 1][e] : 0.f;\n      if (ri.x == 1) {\n        {\n          const int col0 = g0 * 8, sbi = col0 / (KS * 128), pr0 = (col0 % (KS * 128)) / 2;\n          unsigned long long* const llu = reinterpret_cast<unsigned long long*>(inter) + ((size_t)(k * NSPC + sbi) * XR) * 1024 + pr0;\n          const unsigned tag = (unsigned)S.gen + 1u;\n          const int Tq = BSMAX == 1 ? 1 : T;\n          for (int task = lane; task < ngc * Tq * 4; task += 32) {\n            const int gq = task / (Tq * 4), t = (task / 4) % Tq, jp = task % 4;\n            float v2[2];\n#pragma unroll\n            for (int h = 0; h < 2; ++h) {\n              const int j = 2 * jp + h;\n              float gt = 0.f, up = 0.f;\n#pragma unroll\n              for (int q = 0; q < WPG; ++q) {\n                gt += red[((gq * WPG + q) * RT + t) * 16 + j];\n                up += red[((gq * WPG + q) * RT + t) * 16 + j + 8];\n              }\n              v2[h] = MODE == 1 ? silu_mul_f(gsc * gt, gsc * up) : gt + up;\n            }\n            st_relaxed_u64(llu + (size_t)t * 1024 + gq * 4 + jp, ((unsigned long long)tag << 32) | bf16x2_pack(v2[0], v2[1]));\n          }\n          __syncwarp();\n          if (lane == 0) {\n            mbar_arrive(smem_u32(&S.redempty[p]));\n            red_relaxed_add(rdy + k * NSPC + sbi, ngc);\n            cpst(1);\n            cpst(2);\n          }\n          ++n13;\n          continue;\n        }\n        const int b = n13 % PB;\n        if (lane == 0) {\n          while (!RELPUB && !PSELF && n13 >= PB && lds_acq(&S.rq_head) <= n13 - PB) __nanosleep(20);\n          bulk_wait_read0();\n        }\n        __syncwarp();\n        const uint32_t sbuf = stgb + b * STG;\n        for (int task = lane; task < ngc * T * 8; task += 32) {\n          const int gq = task / (T * 8), t = (task / 8) % T, j = task % 8;\n          float gt = 0.f, up = 0.f;\n#pragma unroll\n          for (int q = 0; q < WPG; ++q) {\n            gt += red[((gq * WPG + q) * RT + t) * 16 + j];\n            up += red[((gq * WPG + q) * RT + t) * 16 + j + 8];\n          }\n          const float v = MODE == 1 ? silu_mul_f(gsc * gt, gsc * up) : gt + up;\n          sts16(sbuf + t * (16 * NG) + gq * 16 + j * 2, (uint16_t)(bf16x2_pack(v, 0.f) & 0xffffu));\n        }\n        fence_proxy_async_smem();\n        __syncwarp();\n\n        const int col0 = g0 * 8, sbi = col0 / (KS * 128), co = (col0 % (KS * 128)) * 2;\n        uint8_t* const g0p = inter + ((size_t)(k * NSPC + sbi) * XR) * APITCH + co;\n        if (NODEP >= 2) {\n          if (lane == 0) mbar_arrive(smem_u32(&S.redempty[p]));\n          continue;\n        }\n        if (PSELF) {   // generic-proxy stores, read back by the SAME lanes (strong loads) until visible, then relaxed rdy\n          if (lane == 0) mbar_arrive(smem_u32(&S.redempty[p]));\n          uint4 v = make_uint4(0, 0, 0, 0);\n          uint8_t* gp = g0p;\n          const bool mine = lane < T * ngc;\n          if (mine) {\n            const int t = lane / ngc, pc = lane % ngc;\n            v = lds128(sbuf + t * (16 * NG) + pc * 16);\n            gp = g0p + (size_t)t * APITCH + pc * 16;\n            *reinterpret_cast<uint4*>(gp) = v;\n          }\n          if (mine) {\n            uint4 got = ld_relaxed_v4u(gp);\n            while (got.x != v.x || got.y != v.y || got.z != v.z || got.w != v.w) got = ld_relaxed_v4u(gp);\n          }\n          __syncwarp();\n          if (lane == 0) {\n            red_relaxed_add(ctl->rdy[S.gen & 1] + k * NSPC + sbi, ngc);\n            cpst(1);\n            cpst(2);\n          }\n          ++n13;\n          continue;\n        }\n        if (RELPUB) {   // generic-proxy publication: plain 16-B stores of the chunks, then ONE gpu-scope release\n          for (int i = lane; i < T * ngc; i += 32) {\n            const int t = i / ngc, pc = i % ngc;\n            const uint4 v = lds128(sbuf + t * (16 * NG) + pc * 16);\n            *reinterpret_cast<uint4*>(g0p + (size_t)t * APITCH + pc * 16) = v;\n          }\n          __syncwarp();\n          if (lane == 0) {\n            mbar_arrive(smem_u32(&S.redempty[p]));\n            red_release_add(ctl->rdy[S.gen & 1] + k * NSPC + sbi, ngc);\n            cpst(1);\n          }\n          ++n13;\n          continue;\n        }\n        if (lane == 0) {\n          mbar_arrive(smem_u32(&S.redempty[p]));\n          for (int t = 0; t < T; ++t) bulk_s2g(g0p + (size_t)t * APITCH, sbuf + t * (16 * NG), 16 * ngc);\n          bulk_commit();\n          // publication record: the watcher reads the chunks back until visible, then bumps rdy (the counter must not\n          // become visible before the data: bulk store + wait_group + relaxed red is NOT enough across SMs)\n          S.rq_idx[b] = k * NSPC + sbi;\n          S.rq_nt[b] = ngc | (T << 8);\n          S.rq_g[b] = (unsigned long long)g0p;\n          if (CP) S.rq_t[b] = gtimer();\n          sts_rel(&S.rq_tail, n13 + 1);\n          cpst(1);\n          trc(31, n13);\n        }\n        ++n13;\n      } else {   // W2: y rows (fp32, global; only the END reads them, after its barrier) + ss partials of y (1 + pw)\n        if (CP && lane == 0 && g_cp[blockIdx.x][11] == 0) cpst(11);\n        const unsigned tag = (unsigned)S.gen + 1u;\n        const int Tq = BSMAX == 1 ? 1 : T;\n        for (int task0 = 0; task0 < ngc * Tq * 16; task0 += 32) {\n          const int task = task0 + lane;\n          const bool on = task < ngc * Tq * 16;\n          const int gq = task / (Tq * 16), t = (task / 16) % Tq, r = task % 16;\n          float yp2 = 0.f;\n          if (on) {\n            float y = 0.f;\n#pragma unroll\n            for (int q = 0; q < WPG; ++q) y += red[((gq * WPG + q) * RT + t) * 16 + r];\n            if (MODE == 1) y *= gsc;\n            const int col = (g0 + gq) * 16 + r;\n            st_relaxed_u64(yg + (size_t)(k * XR + t) * HD + col, tagf(y, tag));\n            const float yp = y * (1.f + bf2f(pws[col]));\n            yp2 = yp * yp;\n          }\n#pragma unroll\n          for (int o = 8; o; o >>= 1) yp2 += __shfl_xor_sync(0xffffffffu, yp2, o);\n          if (on && r == 0) st_relaxed_u64(ssp + (size_t)(k * XR + t) * G2 + g0 + gq, tagf(yp2, tag));\n        }\n        __syncwarp();\n        if (lane == 0) mbar_arrive(smem_u32(&S.redempty[p]));\n      }\n    }\n    if (EFENCE) __threadfence();\n    __syncwarp();\n    if (lane == 0) {\n      sts_rel(&S.pubdone, 1);\n      red_relaxed_add(&ctl->bar, 1);\n    }\n#if BACK && BKPF == 6\n    if (bk_on) {\n        const int u = lane / 3, ln = lane % 3;\n            const int q0 = BK_NU + (c * (BK_H - BK_NU)) / G, q1 = BK_NU + ((c + 1) * (BK_H - BK_NU)) / G;\n            const bool lo = u >= 4;\n            if (u < 9 && (!lo || c * BK_RPC < BK_NU)) {\n              const int k = lo ? u - 4 : u;\n              const uint8_t* base = k == 0 ? reinterpret_cast<const uint8_t*>(bk_s1) : k == 1 ? reinterpret_cast<const uint8_t*>(bk_al)\n                                  : k == 2 ? reinterpret_cast<const uint8_t*>(bk_be) : k == 3 ? reinterpret_cast<const uint8_t*>(bk_ow)\n                                  : reinterpret_cast<const uint8_t*>(bk_bw);\n              const int es = k <= 2 ? 4 : 2;\n              const int b0 = (lo ? c * BK_RPC : q0) * es, b1 = (lo ? c * BK_RPC + BK_RPC : q1) * es;\n              const long long l0 = ((long long)(size_t)(base + b0) & ~127ll) + 128ll * ln;\n              if (l0 < (long long)(size_t)(base + b1)) asm volatile("prefetch.global.L2 [%0];" ::"l"(l0));\n            }\n        }\n#endif\n    return;\n  }\n\n  if (CONF && warp == WCF) {\n    mbar_wait(smem_u32(&S.gready), 0);\n    int* const rdyg = ctl->rdy[S.gen & 1];\n    for (int rhead = 0;;) {\n      const int rtail = __shfl_sync(0xffffffffu, lane == 0 ? lds_acq(&S.rq_tail) : 0, 0);\n      if (rhead >= rtail) {\n        if (__shfl_sync(0xffffffffu, lane == 0 ? lds_acq(&S.pubdone) : 0, 0) &&\n            rhead >= __shfl_sync(0xffffffffu, lane == 0 ? lds_acq(&S.rq_tail) : 0, 0))\n          break;\n        __nanosleep(CFSLEEP);\n        continue;\n      }\n      // record rhead: its chunks read back (strong loads) until equal to the staging copy, then rdy += groups\n      const int b = rhead % PB, nt = S.rq_nt[b], ngc = nt & 255, T = nt >> 8;\n      const uint8_t* const g = reinterpret_cast<const uint8_t*>(S.rq_g[b]);\n      fence_proxy_async_global();\n      for (;;) {\n        bool ok = true;\n        for (int i = lane; i < T * ngc; i += 32) {\n          const int t = i / ngc, pc = i % ngc;\n          const uint4 want = lds128(stgb + b * STG + t * (16 * NG) + pc * 16);\n          const uint4 got = ld_relaxed_v4u(g + (size_t)t * APITCH + pc * 16);\n          ok &= got.x == want.x && got.y == want.y && got.z == want.z && got.w == want.w;\n        }\n        if (__all_sync(0xffffffffu, ok)) break;\n        if (lane == 0) cpadd(9, 1);\n      }\n      if (lane == 0) { red_relaxed_add(rdyg + S.rq_idx[b], ngc); cpst(2); cpadd(10, 1); }\n      ++rhead;\n      __syncwarp();\n      if (lane == 0) sts_rel(&S.rq_head, rhead);\n    }\n    return;\n  }\n\n  if (warp == WWAT) {\n    if (NODEP >= 2 && !COLL) return;\n    mbar_wait(smem_u32(&S.gready), 0);\n    const int* const rdy = ctl->rdy[S.gen & 1];\n    const int K = S.K;\n    constexpr int KW = (KMAX + 31) / 32;\n    constexpr unsigned FULL = (1u << NSPC) - 1u;\n    unsigned have[KW];\n#pragma unroll\n    for (int j = 0; j < KW; ++j) have[j] = (lane + 32 * j < K) ? 0u : FULL;\n    bool xsdone = S.nhot == 0;\n    int rhead = 0;\n    constexpr int NV4 = NSPC >= 4 ? NSPC / 4 : 1;\n    for (; NODEP < 2;) {\n\n\n      int4 cv[KW][NV4];\n#pragma unroll\n      for (int j = 0; j < KW; ++j)\n#pragma unroll\n        for (int i = 0; i < NV4; ++i) cv[j][i] = make_int4(0, 0, 0, 0);\n      if (WPIPE) {\n#pragma unroll\n        for (int j = 0; j < KW; ++j) {\n          const int* p = rdy + (lane + 32 * j) * NSPC;\n          if (have[j] != FULL) {\n            const int2 v = ld_relaxed_v2(p);\n            cv[j][0].x = v.x;\n            cv[j][0].y = v.y;\n          }\n        }\n      }\n      // ---- publication records of this CTA\'s W13 claims: chunks visible in global -> relaxed rdy increment ----\n      for (; !ACONF && !CONF;) {\n        const int rtail = __shfl_sync(0xffffffffu, lane == 0 ? lds_acq(&S.rq_tail) : 0, 0);\n        if (rhead >= rtail) break;\n        const int b = rhead % PB, nt = S.rq_nt[b], ngc = nt & 255, T = nt >> 8;\n        const uint8_t* const g = reinterpret_cast<const uint8_t*>(S.rq_g[b]);\n        fence_proxy_async_global();\n        bool ok = true;\n        for (int i = lane; i < T * ngc; i += 32) {\n          const int t = i / ngc, pc = i % ngc;\n          const uint4 want = lds128(stgb + b * STG + t * (16 * NG) + pc * 16);\n          const uint4 got = ld_relaxed_v4u(g + (size_t)t * APITCH + pc * 16);\n          ok &= got.x == want.x && got.y == want.y && got.z == want.z && got.w == want.w;\n        }\n        if (!__all_sync(0xffffffffu, ok)) {\n          if (lane == 0) cpadd(9, 1);\n          break;\n        }\n        if (lane == 0) {\n          red_relaxed_add(const_cast<int*>(rdy) + S.rq_idx[b], ngc);\n          cpst(2);\n          cpadd(10, 1);\n          if (CP) {\n            const unsigned long long lat = gtimer() - S.rq_t[b];\n            g_cp[blockIdx.x][16] += lat;\n            if (lat > g_cp[blockIdx.x][17]) g_cp[blockIdx.x][17] = lat;\n          }\n        }\n        ++rhead;\n        __syncwarp();\n        if (lane == 0) sts_rel(&S.rq_head, rhead);\n      }\n      bool chg = false, alldone = xsdone;\n      if (!xsdone && lane == 0) {\n        if (ld_relaxed(&ctl->xsr[S.gen & 1]) >= bs * NSPC) {\n          if (WACQ) (void)ld_acquire(&ctl->xsr[S.gen & 1]);\n          sts_rel(&S.xsok, 1);\n        }\n      }\n      xsdone = __shfl_sync(0xffffffffu, xsdone || lds_vol(&S.xsok), 0);\n#pragma unroll\n      for (int j = 0; j < KW; ++j) {\n        const int k = lane + 32 * j;\n        if (have[j] != FULL) {\n          const int* p = rdy + k * NSPC;\n          unsigned nb = 0;\n          int2 v;\n          if (WPIPE) v = make_int2(cv[j][0].x, cv[j][0].y);\n          else v = ld_relaxed_v2(p);\n          nb = (v.x >= SLG ? 1u : 0u) | (v.y >= SLG ? 2u : 0u);\n          if (nb != have[j]) { have[j] = nb | 0x80000000u; chg = true; }\n          if (nb != FULL) alldone = false;\n        }\n      }\n      if (__any_sync(0xffffffffu, chg)) {\n        if (WACQ && lane == 0) (void)ld_acquire(rdy);   // formal gpu-scope acquire before publishing to warp A\n        __syncwarp();\n#pragma unroll\n        for (int j = 0; j < KW; ++j)\n          if (have[j] & 0x80000000u) {\n            have[j] &= ~0x80000000u;\n            sts_rel(&S.wrdy[lane + 32 * j], (int)have[j]);\n          }\n        if (lane == 0) cpst(13);\n      }\n      if (__all_sync(0xffffffffu, alldone)) {\n        if (lane == 0) cpst(3);\n        break;\n      }\n\n      const bool rpend = !ACONF && !CONF && rhead < __shfl_sync(0xffffffffu, lane == 0 ? lds_acq(&S.rq_tail) : 0, 0);\n      __nanosleep(rpend ? 32 : (lds_vol(&S.ph2) ? WSLEEP : 1000));\n    }\n\n\n    if (COLL) {\n      const unsigned tag = (unsigned)S.gen + 1u;\n      unsigned long long* const ssf = ssp + (size_t)KMAX * XR * G2;\n      for (int sl = c; sl < K * XR; sl += G) {\n        if (sl % XR >= S.vk_T[sl / XR]) continue;\n        unsigned long long v[G2 / 32];\n#pragma unroll\n        for (int i = 0; i < G2 / 32; ++i) v[i] = ld_relaxed_u64(ssp + (size_t)sl * G2 + lane + 32 * i);\n        float a = 0.f;\n#pragma unroll\n        for (int i = 0; i < G2 / 32; ++i) {\n          while ((unsigned)(v[i] >> 32) != tag) {\n            if (CPOLL) __nanosleep(CPOLL);\n            v[i] = ld_relaxed_u64(ssp + (size_t)sl * G2 + lane + 32 * i);\n          }\n          a += __uint_as_float((unsigned)v[i]);\n        }\n#pragma unroll\n        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);\n        if (lane == 0) st_relaxed_u64(ssf + sl, tagf(a, tag));\n      }\n    }\n    return;\n  }\n\n  if (c == 0) {\n    mbar_wait(smem_u32(&S.gready), 0);\n    const int np = (S.gen & 1) ^ 1;\n    for (int i = tid; i < KMAX * NSPC; i += NCT) ctl->rdy[np][i] = 0;\n    if (tid < 2) ctl->q[np][tid] = 0;\n    if (tid == 2) ctl->xsr[np] = 0;\n  }\n  Env V;\n  V.wring = wring;\n  V.aring = aring;\n  V.stgb = stgb;\n  V.red = redb;\n  V.gs13 = gs13;\n  V.gs2 = gs2;\n  V.pw = pw;\n  V.yg = yg;\n  V.inter = inter;\n  V.bs = bs;\n  V.tid = tid;\n  V.lane = lane;\n  V.warp = warp;\n#if PNFC\n  V.xnb = smem_u32(s_xn);\n#endif\n#pragma unroll\n  for (int i = 0; i < (HD / 8 + NCT - 1) / NCT; ++i)   // pw -> smem (read by the publisher\'s W2 claim ends, END)\n    if (tid + i * NCT < HD / 8) sts128(pwsb + (tid + i * NCT) * 16, pw_r[i]);\n  uint32_t sink = 0;\n  int ncl = 0, it = 0;\n  bool first = true;\n  unsigned long long cy[8] = {0, 0, 0, 0, 0, 0, 0, 0};\n#if PNFC\n  {\n    pdl_wait();\n    const uint4 pv = ld_relaxed_v4u(x + 8 * tid);\n    const uint32_t pw4[4] = {pv.x, pv.y, pv.z, pv.w}, gw4[4] = {pnf_g.x, pnf_g.y, pnf_g.z, pnf_g.w};\n    float pf[8];\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      pf[2 * i] = __uint_as_float(pw4[i] << 16);\n      pf[2 * i + 1] = __uint_as_float(pw4[i] & 0xffff0000u);\n    }\n    float sq = 0.f;\n#pragma unroll\n    for (int i = 0; i < 8; ++i) sq = fmaf(pf[i], pf[i], sq);\n#pragma unroll\n    for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);\n    if (lane == 0) s_pnfp[warp] = sq;\n    bar_named(5, NCT);\n    float tot = 0.f;\n#pragma unroll\n    for (int w = 0; w < NCW; ++w) tot += s_pnfp[w];\n    const float rstd = rsqrtf(tot * (1.f / HD) + 1e-5f);\n    uint32_t xo[4];\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float g0 = 1.f + __uint_as_float(gw4[i] << 16), g1 = 1.f + __uint_as_float(gw4[i] & 0xffff0000u);\n      const uint32_t lo = __bfloat16_as_ushort(__float2bfloat16((pf[2 * i] * rstd) * g0));\n      const uint32_t hi = __bfloat16_as_ushort(__float2bfloat16((pf[2 * i + 1] * rstd) * g1));\n      xo[i] = lo | (hi << 16);\n    }\n    sts128(smem_u32(s_xn) + tid * 16, make_uint4(xo[0], xo[1], xo[2], xo[3]));\n    bar_named(5, NCT);\n  }\n#endif\n  for (;;) {\n    const int s = it % NS;\n    const unsigned long long w0 = TL ? clock64() : 0ull;\n    mwait(smem_u32(&S.wfull[s]), (it / NS) & 1);\n    const int4 inf = S.sinfo[s];\n    if (TL) {\n      cy[0] += clock64() - w0;\n      if (inf.x != END_PH) cy[inf.x == 1 ? 4 : 5] += clock64() - w0;\n    }\n    if (inf.x == END_PH) break;\n    if (TL && tid == 0 && first) { ts[2] = gtimer(); first = false; }\n    if (CP && tid == 0 && it == 0) cpst(15);\n    const int nt = (S.vk_T[inf.y] + 7) >> 3;\n    if (CL2 && NSPC == 2 && NTM == 1) claim2_run(S, V, it, ncl, inf, sink);\n    else if (NTM == 1 || nt <= 1) claim_run<1>(S, V, it, ncl, inf, sink, cy);\n  }\n  if (TL && tid == 0 && c < 160) {\n#pragma unroll\n    for (int i = 0; i < 8; ++i) g_cyc[i][c] = cy[i];\n  }\n  if (TL && tid == 0) ts[5] = gtimer();\n  if (CP && tid == 0) cpst(6);\n#if ETRIG\n  if (tid == 0) {   // A5 ETRIG: no more claims -> let the unpooler launch during the END (C78b: own wait first)\n    pdl_wait();\n    pdl_trigger();\n  }\n#endif\n#if BACK\n  __shared__ int bk_warm;   // (BKWARM: dry-pass decision, broadcast by the consumer barrier below)\n  if (bk_on) {\n    if (tid == 0)\n      bk_warm = BKWARM == 1 ? ld_relaxed(&ctl->bar) < (S.gen + 1) * G - BKDRYG\n              : BKWARM >= 2 ? ld_relaxed(&ctl->bar) <= S.gen * G : 0;\n    fence_proxy_async_smem();\n    bar_named(2, NCT);\n    if (tid == 0 && c * BK_RPC < BK_NU && !(rfl & 4096)) {\n      if (TL) ts[3] = gtimer();\n      mbar_expect_tx(smem_u32(&S.bk_bar), BK_RPC * HD * 2);\n      if (BKSL != 1) {\n#pragma unroll\n        for (int i = 0; i < (BKSL == 2 ? 2 : 4); ++i)\n          bulk_g2s(wring + i * 16384, reinterpret_cast<const uint8_t*>(bk_up) + (size_t)c * (BK_RPC * HD * 2) + i * 16384,\n                   16384, smem_u32(&S.bk_bar));\n      }\n    }\n#if BKPF == 1\n    if (tid >= 32 && tid < 41) {\n#else\n    if (false) {\n#endif\n      const int q0 = BK_NU + (c * (BK_H - BK_NU)) / G, q1 = BK_NU + ((c + 1) * (BK_H - BK_NU)) / G;\n      const int u = tid - 32;\n      const bool lo = u >= 4;\n      if (!lo || c * BK_RPC < BK_NU) {\n        const int k = lo ? u - 4 : u;\n        const uint8_t* base = k == 0 ? reinterpret_cast<const uint8_t*>(bk_s1) : k == 1 ? reinterpret_cast<const uint8_t*>(bk_al)\n                            : k == 2 ? reinterpret_cast<const uint8_t*>(bk_be) : k == 3 ? reinterpret_cast<const uint8_t*>(bk_ow)\n                            : reinterpret_cast<const uint8_t*>(bk_bw);\n        const int es = k <= 2 ? 4 : 2;\n        const int b0 = (lo ? c * BK_RPC : q0) * es, b1 = (lo ? c * BK_RPC + BK_RPC : q1) * es;\n        const int a0 = b0 & ~15, a1 = (b1 + 15) & ~15;\n        bulk_prefetch_l2(base + a0, (uint32_t)(a1 - a0));\n      }\n    }\n#if BKWARM == 1 || BKWARM == 2\n    if (bk_warm)\n      bk_tail(c, G, tid, (unsigned)S.gen + 1u, (unsigned)(S.gen % 65535) + 1u, wring, smem_u32(&S.bk_bar),\n              smem_u32(&S.bk_bar2), bk_s1, bk_al, bk_be, bk_bw, bk_ow, bk_s2, bk_h, bk_mu, bk_mom, nullptr, 1,\n              wring, wring + 4 * (HD * 2), wring + BK_RPC * HD * 2 + HD * 4);\n#endif\n  }\n#endif\n\n#if BACK && BKPF == 3\n  if (bk_on && warp == 1) {\n      const int u = lane / 3, ln = lane % 3;\n          const int q0 = BK_NU + (c * (BK_H - BK_NU)) / G, q1 = BK_NU + ((c + 1) * (BK_H - BK_NU)) / G;\n          const bool lo = u >= 4;\n          if (u < 9 && (!lo || c * BK_RPC < BK_NU)) {\n            const int k = lo ? u - 4 : u;\n            const uint8_t* base = k == 0 ? reinterpret_cast<const uint8_t*>(bk_s1) : k == 1 ? reinterpret_cast<const uint8_t*>(bk_al)\n                                : k == 2 ? reinterpret_cast<const uint8_t*>(bk_be) : k == 3 ? reinterpret_cast<const uint8_t*>(bk_ow)\n                                : reinterpret_cast<const uint8_t*>(bk_bw);\n            const int es = k <= 2 ? 4 : 2;\n            const int b0 = (lo ? c * BK_RPC : q0) * es, b1 = (lo ? c * BK_RPC + BK_RPC : q1) * es;\n            const long long l0 = ((long long)(size_t)(base + b0) & ~127ll) + 128ll * ln;\n            if (l0 < (long long)(size_t)(base + b1)) asm volatile("prefetch.global.L2 [%0];" ::"l"(l0));\n          }\n      }\n#endif\n  {\n    const int p = ncl & 1;\n    mwait(smem_u32(&S.redempty[p]), ((ncl >> 1) & 1) ^ 1);\n    if (tid == 0) S.rinfo[p] = make_int4(END_PH, 0, 0, 0);\n    __syncwarp();\n    if (lane == 0) mbar_arrive(smem_u32(&S.redfull[p]));\n  }\n  mbar_wait(smem_u32(&S.gready), 0);\n#if BACK && BKWARM == 3\n  if (bk_on && bk_warm)\n    bk_tail(c, G, tid, (unsigned)S.gen + 1u, (unsigned)(S.gen % 65535) + 1u, wring, smem_u32(&S.bk_bar), smem_u32(&S.bk_bar2),\n            bk_s1, bk_al, bk_be, bk_bw, bk_ow, bk_s2, bk_h, bk_mu, bk_mom, nullptr, 1,\n            wring, wring + 4 * (HD * 2), wring + BK_RPC * HD * 2 + HD * 4);\n#endif\n  const int K = S.K, gen = S.gen;\n  const unsigned tag = (unsigned)gen + 1u;\n  if (tid < pnc) S.spw[tid] = 1.f + bf2f(reinterpret_cast<const uint16_t*>(__cvta_shared_to_generic(pwsb))[pc0 + tid]);\n\n  // weights computed BEFORE the hint wait (divisions, smem lookups) -> after it: loads + register math only\n  constexpr int OPT = (BSMAX * 32 + NCT - 1) / NCT;\n  int ysl[OPT][8], yt[OPT], yc[OPT];\n  float yw[OPT][8];\n  auto ytab = [&](int idx0) {\n#pragma unroll\n    for (int h = 0; h < OPT; ++h) {\n      const int idx = idx0 + h * NCT;\n      const bool on = idx < bs * pnc;\n      const int t = on ? idx / pnc : -1;\n      yt[h] = t;\n      yc[h] = pc0 + (on ? idx - t * pnc : 0);\n#pragma unroll\n      for (int j = 0; j < 8; ++j) {\n        const int r = (on ? t : 0) * 8 + j, k = on ? S.r_k[r] : -1;\n        ysl[h][j] = k >= 0 ? k * XR + S.r_t[r] : -1;\n        yw[h][j] = k >= 0 ? S.tw[r] : 0.f;\n      }\n    }\n  };\n  unsigned long long yv[OPT][8];\n  auto yload = [&]() {\n#pragma unroll\n    for (int h = 0; h < OPT; ++h)\n#pragma unroll\n      for (int j = 0; j < 8; ++j)\n        yv[h][j] = ysl[h][j] >= 0 ? ld_relaxed_u64(yg + (size_t)ysl[h][j] * HD + yc[h]) : tagf(0.f, tag);\n  };\n  ytab(tid);\n  // LL END: no hint barrier. The tagged ss partials and this thread\'s tagged y values ARE the flags: rounds re-load every\n  // stale value (strong relaxed loads) until all of the CTA\'s values are fresh (bar.red.and over the consumer threads).\n\n\n  static_assert(!COLL && !ESPLIT, "LLE: plain END");\n  if (LLEG >= 0) {\n    if (tid == 0) {\n      const int tgt = (gen + 1) * G - LLEG;\n      while (ld_relaxed(&ctl->bar) < tgt) {\n      }\n    }\n    bar_named(1, NCT);\n  }\n  if (TL && tid == 0) ts[6] = gtimer();\n  if (CP && tid == 0) cpst(7);\n#if BACK\n  if (BKSL != 0 && bk_on && tid == 0 && c * BK_RPC < BK_NU) {   // A5 BACK v2 (BKSL 1 / 2): slice copies after the hint barrier\n#pragma unroll\n    for (int i = (BKSL == 2 ? 2 : 0); i < 4; ++i)\n      bulk_g2s(wring + i * 16384, reinterpret_cast<const uint8_t*>(bk_up) + (size_t)c * (BK_RPC * HD * 2) + i * 16384, 16384,\n               smem_u32(&S.bk_bar));\n  }\n#endif\n  yload();\n  {\n    unsigned sdone = 0;\n    for (int round = 0;; ++round) {\n      bool fresh = true;\n      int i = 0;\n      for (int sl = warp; sl < K * XR; sl += NCW, ++i) {\n        if ((sdone >> i) & 1) continue;\n        if (sl % XR >= S.vk_T[sl / XR]) { sdone |= 1u << i; continue; }\n        unsigned long long v[G2 / 32];\n#pragma unroll\n        for (int j = 0; j < G2 / 32; ++j) v[j] = ld_relaxed_u64(ssp + (size_t)sl * G2 + lane + 32 * j);\n        bool ok = true;\n        float a = 0.f;\n#pragma unroll\n        for (int j = 0; j < G2 / 32; ++j) {\n          ok &= (unsigned)(v[j] >> 32) == tag;\n          a += __uint_as_float((unsigned)v[j]);\n        }\n        if (__all_sync(0xffffffffu, ok)) {\n#pragma unroll\n          for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);\n          if (lane == 0) S.ssacc[sl] = rsqrtf(a * (1.f / HD) + 1e-8f);\n          sdone |= 1u << i;\n        } else {\n          fresh = false;\n          if (CP && lane == 0) atomicAdd(&g_cp[blockIdx.x][20], 1ull);\n        }\n      }\n#pragma unroll\n      for (int h = 0; h < OPT; ++h)\n#pragma unroll\n        for (int j = 0; j < 8; ++j)\n          if (ysl[h][j] >= 0 && (unsigned)(yv[h][j] >> 32) != tag) {\n            yv[h][j] = ld_relaxed_u64(yg + (size_t)ysl[h][j] * HD + yc[h]);\n            fresh = false;\n          }\n      if (bar_red_and(1, NCT, fresh)) break;\n      __nanosleep(LLESLEEP);\n    }\n  }\n  if (CP && tid == 0) cpst(18);\n  if (COLL && CLATE) yload();\n  const unsigned long long c0 = CP ? clock64() : 0ull;\n\n  for (int idx0 = tid; idx0 < bs * pnc; idx0 += OPT * NCT) {\n    if (idx0 != tid) {\n      ytab(idx0);\n      yload();\n    }\n#pragma unroll\n    for (int h = 0; h < OPT; ++h) {\n      if (yt[h] >= 0) {\n        float acc = 0.f;\n        // LLE: every yv was checked fresh in the rounds and every ssacc is stored -> branch-free, all smem loads at once\n\n        static_assert(OPT * NCT >= BSMAX * 32, "LLEO: one output pass (yv loaded by the rounds)");\n#pragma unroll\n        for (int j = 0; j < 8; ++j) {\n          const float sc = ysl[h][j] >= 0 ? S.ssacc[ysl[h][j]] : 0.f;\n          acc += yw[h][j] * __uint_as_float((unsigned)yv[h][j]) * sc;\n        }\n        {\n          const uint16_t ob = __bfloat16_as_ushort(__float2bfloat16(acc * S.spw[yc[h] - pc0]));\n          out[(size_t)yt[h] * HD + yc[h]] = ob;\n#if BACK\n          if (bk_on) bk_st_u32(bk_mu + yc[h], ((unsigned)ob << 16) | ((unsigned)(gen % 65535) + 1u));\n#endif\n        }\n      }\n    }\n  }\n  if (CP && tid == 0) { g_cp[blockIdx.x][21] = clock64() - c0; cpst(26); }\n#if BACK\n  const bool sle = (rfl & 4096) != 0;   // A5 RMD-SLICE-EARLY: rows 0-3 / 4-7 in the slots of stages it - NS / it - NS + 1\n  const uint32_t sle_r0 = sle ? wring + (it % NS) * WST : wring, sle_r4 = sle ? wring + ((it + 1) % NS) * WST : wring + 4 * (HD * 2),\n                 sle_os = sle ? wring + NS * WST : wring + BK_RPC * HD * 2 + HD * 4;\n  if (bk_on)   // A5 BACK v2: unpooler slice + resid2 (T = 1 only: BSMAX == 1 builds)\n    bk_tail(c, G, tid, (unsigned)S.gen + 1u, (unsigned)(S.gen % 65535) + 1u, wring, smem_u32(&S.bk_bar), smem_u32(&S.bk_bar2),\n            bk_s1, bk_al, bk_be, bk_bw, bk_ow, bk_s2, bk_h, bk_mu, bk_mom, (TL && stamps) ? stamps + (size_t)c * 32 : nullptr, 0,\n            sle_r0, sle_r4, sle_os);\n#endif\n  if ((rfl & 8) && c == 0 && tid == 0) red_relaxed_add(s1pg, 1);\n\n  if (sink == 0x9e3779b9u) out[0] = 1;\n  if (CP && tid == 0) cpst(8);\n  if (TL && tid == 0 && stamps) {\n    ts[7] = gtimer();\n    unsigned long long* st = stamps + (size_t)c * 32;\n    st[0] = ts[0];\n#pragma unroll\n    for (int i = 2; i < 8; ++i) st[i] = ts[i];\n  }\n}\n\nextern "C" __global__ void k_empty() {}\n'
_RMD_REL = ('RMDS7_BKPF6_BKMUG', {'BKPF': 6, 'BKMUG': 1})


_MOEPRE = os.environ.get("D7_MOEPRE", "1") == "1"
_MOEPRE8 = os.environ.get("D7_MOEPRE8", "0") == "1"


_PRETRIG = os.environ.get("D7_MOEPRE_PRETRIG", "0") == "1"
_EARLYIDS = os.environ.get("D7_MOEPRE_EARLYIDS", "1") == "1"
assert not (_PRETRIG and _EARLYIDS), "PRETRIG with pre-wait ids/tw is unsafe (C78b): set D7_MOEPRE_EARLYIDS=0"
_RMD_TL = os.environ.get("MK2_RMD_TL", "0") == "1"
_RMDE = int(os.environ.get("D7_RMDE", "0")) & 6
_SLE = os.environ.get("D7_SLE", "1") == "1"
_RMDE_PRETRIG = os.environ.get("D7_RMDE_PRETRIG", "1") == "1"
_RMD_STAMPS = [0]
def _mk2_sub(src, a, b):
 assert src.count(a) == 1, ("rmd anchor", a[:80])
 return src.replace(a, b)


_RMDETRIG = os.environ.get("D7_RMDETRIG", "1") == "1"


_RMDBACK = os.environ.get("D7_RMDBACK", "1") == "1"




def _rmd__back_args(b, back, st):

 if back is None:
  z = ctypes.c_uint64(0)
  return [0, z, z, z, z, z, z, z, z, b["bk_mu"], b["bk_mom"]]
 s1, al, be, bw, ow, s2, h = back
 return [1, st["bk_up"], s1, al, be, bw, ow, s2, h, b["bk_mu"], b["bk_mom"]]
_RMDBK_DEFS = {k[3:]: int(v) for k, v in os.environ.items() if k.startswith("D7_BK")}

def _rmd__inc_dir():
 for p in site.getsitepackages():
  d = os.path.join(p, "nvidia", "cu13", "include")
  if os.path.exists(os.path.join(d, "cuda_bf16.h")):
   return d
 import nvidia
 return os.path.join(list(nvidia.__path__)[0], "cu13", "include")
def _rmd__ok(res, what):
 err = res[0] if isinstance(res, tuple) else res
 if int(err) != 0:
  raise RuntimeError(f"rmd: {what} failed: {err}")
 if isinstance(res, tuple):
  return res[1] if len(res) == 2 else res[1:]
 return None
class _rmd__Mod:
    def __init__(self, defines):
        torch.cuda.init()
        hdr = "".join(f"#define {k} {v}\n" for k, v in sorted(defines.items()))
        prog = _rmd__ok(_nvrtc.nvrtcCreateProgram((hdr + _rmd__SRC).encode(), b"rmd.cu", 0, [], []), "nvrtcCreateProgram")
        opts = [b"--gpu-architecture=sm_90a", b"-default-device", b"-std=c++17", b"-I" + _rmd__inc_dir().encode()]
        res = _nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(res[0]) != 0:
            n = _rmd__ok(_nvrtc.nvrtcGetProgramLogSize(prog), "log size")
            log = bytearray(n)
            _nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("rmd: nvrtc compile failed:\n" + log.decode(errors="replace")[-6000:])
        sz = _rmd__ok(_nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
        cub = b" " * sz
        _rmd__ok(_nvrtc.nvrtcGetCUBIN(prog, cub), "get cubin")
        self.mod = _rmd__ok(_cu.cuModuleLoadData(cub), "cuModuleLoadData")
        self.fn = _rmd__ok(_cu.cuModuleGetFunction(self.mod, b"rmd_moe"), "cuModuleGetFunction")
        self.smem = 0
    def occupancy(self, nthr, smem):
        _rmd__ok(_cu.cuFuncSetAttribute(self.fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                   smem), "smem attribute")
        self.smem = smem
        return int(_rmd__ok(_cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(self.fn, nthr, smem), "occupancy"))
    def launch(self, grid, block, smem, args, pdl=False):
        if smem > self.smem:
            _rmd__ok(_cu.cuFuncSetAttribute(self.fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                       smem), "smem attribute")
            self.smem = smem
        holders = []
        for a in args:
            if isinstance(a, torch.Tensor):
                holders.append(ctypes.c_uint64(a.data_ptr()))
            elif isinstance(a, int):
                holders.append(ctypes.c_int32(a))
            else:
                holders.append(a)
        ptrs = (ctypes.c_void_p * len(holders))(*[ctypes.addressof(h) for h in holders])
        stream = torch.cuda.current_stream().cuda_stream
        if not pdl:
            _rmd__ok(_cu.cuLaunchKernel(self.fn, grid, 1, 1, block, 1, 1, smem, stream, ctypes.addressof(ptrs), 0),
                "cuLaunchKernel")
            return
        lc = _cu.CUlaunchConfig()
        lc.gridDimX, lc.gridDimY, lc.gridDimZ = grid, 1, 1
        lc.blockDimX, lc.blockDimY, lc.blockDimZ = block, 1, 1
        lc.sharedMemBytes = smem
        lc.hStream = stream
        at = _cu.CUlaunchAttribute()
        at.id = _cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        lc.attrs = [at]
        lc.numAttrs = 1
        _rmd__ok(_cu.cuLaunchKernelEx(lc, self.fn, ctypes.addressof(ptrs), 0), "cuLaunchKernelEx")
_rmd__TGT = [[15, 8, 7, 6], [31, 24, 23, 22]]
_rmd_POS_R = [[[_rmd__TGT[l][f] for f in range(4)] for l in range(2)],
   [[(_rmd__TGT[l][f] + 6) % 32 for f in range(4)] for l in range(2)],
   [[(_rmd__TGT[l][f] + 3) % 32 for f in range(4)] for l in range(2)],
   [[b + 16 * l for b in (1, 0, 4, 3)] for l in range(2)]]
def _rmd_kperm_col(p):
 j = p & 63
 c, h, kb, b = (j >> 1) & 3, (j >> 3) & 1, (j >> 4) & 3, j & 1
 return (p & ~63) | (c << 4) | (kb << 2) | (h << 1) | b
def _rmd_w13_perm(dev):
 R = torch.arange(2 * _rmd_D, device=dev)
 G, i = R // 16, R % 16
 return torch.where(i < 8, 8 * G + i, _rmd_D + 8 * G + (i - 8))
def _rmd__frag(dev):
 lane = torch.arange(32, device=dev)
 g, c = lane // 4, lane % 4
 rows = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
 cols = torch.stack([2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c + 8, 2 * c + 9, 2 * c + 8, 2 * c + 9], 1)
 return rows, cols
def _rmd__words_r(sel):
 w = torch.zeros(sel.shape[:-1], dtype=torch.int64, device=sel.device)
 for j in range(4):
  for l in range(2):
   cc = sel[..., 2 * j + l]
   for f, sh in enumerate((3, 2, 1, 0)):
    w |= ((cc >> sh) & 1) << _rmd_POS_R[j][l][f]
 return w
def _rmd__bytes(w, n):
 return torch.stack([(w >> (8 * i)) & 0xFF for i in range(4)], -1).to(torch.uint8).reshape(*w.shape[:-1], 4 * n)
def _rmd__half(sa, sb):
 return (sa << 4) | (sb >> 4) | ((sb & 15) << 12)
def _rmd_scales_ok(sf):
 b = sf.view(torch.uint8).to(torch.int32)
 return bool(((((b >> 3) & 0xF) != 0) & ((b & 0x80) == 0) & (b != 0x7F)).all())
def _rmd_enc_atoms(packed, sf, perm):
 dev = packed.device
 rows_n = packed.shape[0]
 ng = rows_n // 16
 p = packed[perm].contiguous().to(torch.int64)
 s = sf[perm].contiguous().view(torch.uint8).to(torch.int64)
 codes = torch.stack((p & 0xF, p >> 4), -1).reshape(rows_n, _rmd_D)
 codes = codes[:, _rmd_kperm_col(torch.arange(_rmd_D, device=dev))]
 cgp = codes.view(ng, 16, 32, 8, 16).permute(0, 2, 3, 1, 4)
 rows, cols = _rmd__frag(dev)
 sel = cgp[:, :, :, rows, cols]
 w = _rmd__words_r(sel)
 w = w.view(ng, 32, 2, 4, 32).permute(0, 1, 2, 4, 3).contiguous()
 cbytes = _rmd__bytes(w.view(ng, 32, 256), 256)
 sv = s.view(ng, 16, 32, 8)
 lane = torch.arange(32, device=dev)
 g, c = lane // 4, lane % 4
 hw = torch.zeros(ng, 32, 32, dtype=torch.int64, device=dev)
 k_idx = torch.arange(32, device=dev)[None, :].expand(32, 32)
 for l in range(2):
  r_idx = (g + 8 * l)[:, None].expand(32, 32)
  sa = sv[:, r_idx, k_idx, c[:, None].expand(32, 32)]
  sb = sv[:, r_idx, k_idx, (4 + c)[:, None].expand(32, 32)]
  hw |= _rmd__half(sa, sb) << (16 * l)
 sbytes = _rmd__bytes(hw.permute(0, 2, 1).contiguous(), 32)
 return torch.cat([cbytes, sbytes], -1).contiguous()
_rmd__CFG = {1: dict(NG=2, XR=1, BSMAX=1, NS=3, CPB=1, LASTST=1, SATOMS=32, NCW=16, LLI=6, LLPR=1, LLE=1, SPF=2, SC2=2, C112F=7)}
_rmd__PB = 4
def _rmd__derived(d):
 _SATOMS = d["SATOMS"]
 ks = _SATOMS // d["NG"]
 nspc = 32 // ks
 apitch = ks * 256 + 16
 ast = (d["XR"] * apitch + 127) // 128 * 128
 stg = d["XR"] * 16 * d["NG"]
 ntm = (d["XR"] + 7) // 8
 shb = _SATOMS // d["NCW"] == 2 and d["NG"] == 2
 redb = d["NCW"] * 8 * ntm * 16 * 4 * (2 if shb else 1)
 xsb = max(4096, ks * 256)
 smem = d["NS"] * (_SATOMS * _rmd_ATOM + ast) + _rmd__PB * stg + xsb + 2 * redb + 8192
 if d.get("LLI", 0) == 6:
  smem += d["NS"] * d["XR"] * 8192
 kmax = 32 + 8 * d["BSMAX"] // d["XR"]
 return ks, nspc, apitch, smem, kmax, xsb
_RMD_RCLEAN = os.environ.get("RMD_CLEAN", "0") == "1"
_RMD_DIET = os.environ.get("RMD_DIET", "1") == "1"
_PNF = os.environ.get("D7_PNF", "1") == "1"
def _rmd__make_build(cfg, lmode, dev, lsdev=0):
 d = dict({"SC1": 2, "SC2": 0, **cfg}, MODE=1, LMODE=int(lmode), LSDEV=int(lsdev), PDLW=(0 if not _MOEPRE else (1 if _EARLYIDS else 2)), TL=int(_RMD_TL),
    ETRIG=int(_RMDETRIG), BACK=int(_RMDBACK and cfg.get("BSMAX", 1) == 1),
    **(_RMDBK_DEFS if (_RMDBACK and cfg.get("BSMAX", 1) == 1) else {}))
 if _RMD_RCLEAN and cfg.get("BSMAX", 1) == 1:
  d["RCLEAN"] = 1
 if _RMD_DIET and cfg.get("BSMAX", 1) == 1:
  d["RCLEAN"] = 1
  d["DRU"] = 1
  d["DRP"] = 1
 ks, nspc, ap, smem, km, xsb = _rmd__derived(d)
 d["XSB"] = xsb
 xr = d["XR"]
 nthr = (d["NCW"] + 4) * 32
 mod = _rmd__Mod(d)
 occ = mod.occupancy(nthr, smem)
 if occ < d["CPB"]:
  raise RuntimeError(f"rmd: occupancy {occ} < {d['CPB']} CTAs/SM (smem {smem})")
 return {"d": d, "smem": smem, "mod": mod, "nthr": nthr,
   "ctl": torch.zeros(16 + 2 * km * nspc, dtype=torch.int32, device=dev),
   "ss": torch.zeros(km * xr * 256, dtype=torch.int64, device=dev),
   "inter": torch.zeros(km * nspc * xr * (8192 if d.get("LLI", 0) else ap), dtype=torch.uint8, device=dev),
   "xs": torch.zeros(nspc * d["BSMAX"] * ap, dtype=torch.uint8, device=dev),
   "y": torch.zeros(km * xr * _rmd_D, dtype=torch.int64, device=dev),
   "bk_mu": torch.zeros(_rmd_D, dtype=torch.int32, device=dev),
   "bk_mom": torch.zeros(768 + 16 * 160, dtype=torch.int64, device=dev)}
def _rmd_prepare_tensors(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, lmode=0, lsdev=0):
 dev = "cuda"
 st = {}
 p13 = _rmd_w13_perm(dev)
 p2 = torch.arange(_rmd_D, device=dev)
 a13, a2 = [], []
 for e in range(_rmd_NE):
  s13, s2 = w13_sf[e].to(dev), w2_sf[e].to(dev)
  if not (_rmd_scales_ok(s13) and _rmd_scales_ok(s2)):
   raise RuntimeError("rmd: an e4m3 block scale is not positive normal (the decode assumes it)")
  a13.append(_rmd_enc_atoms(w13[e].to(dev), s13, p13))
  a2.append(_rmd_enc_atoms(w2[e].to(dev), s2, p2))
 st["w13"] = torch.stack(a13).contiguous()
 st["w2"] = torch.stack(a2).contiguous()
 del a13, a2
 st["gs13"] = w13_gs[:_rmd_NE].float().contiguous().to(dev)
 st["gs2"] = w2_gs[:_rmd_NE].float().contiguous().to(dev)
 st["pw"] = post_norm_w.contiguous().to(dev)
 st["builds"] = {bk: _rmd__make_build(cfg, lmode, dev, lsdev) for bk, cfg in _rmd__CFG.items() if bk <= max(1, _rmd_MAXBS)}
 if _PNF and lsdev:
  st["builds"]["1p"] = _rmd__make_build(dict(_rmd__CFG[1], PNFC=1), lmode, dev, lsdev)
 st["lsdev"] = int(lsdev)
 st["G"] = torch.cuda.get_device_properties(dev).multi_processor_count
 return st
def _rmd_run(*a, **k):
 raise RuntimeError('trimmed')
_rmd__run = _rmd_run
def _rmd_d7_run(st, x, ids, w, ls_dev, back=None, early=None, pnf=None):
 assert st.get("lsdev") == 1, "rmd: prepare_tensors(..., lsdev=1) for the layer"
 bs = x.shape[0]
 if bs < 1 or bs > _rmd_MAXBS:
  raise ValueError(f"rmd: bs={bs} outside 1..{_rmd_MAXBS}")
 b = st["builds"]["1p"] if (pnf is not None and bs == 1) else st["builds"][1 if bs == 1 else 4]
 out = torch.empty(bs, _rmd_D, dtype=torch.bfloat16, device=x.device)
 args = [st["w13"], st["w2"], st["gs13"], st["gs2"], x.contiguous(), ids.contiguous(), w.contiguous(), st["pw"], bs,
   ls_dev, b["ctl"], b["ss"], b["inter"], b["xs"], b["y"], out, ctypes.c_uint64(_RMD_STAMPS[0] if _RMD_TL else 0)]
 if b["d"].get("BACK"):
  args += _rmd__back_args(b, back if bs == 1 else None, st)

 args += [(8 if early is not None else 0) | _RMDE | (4096 if _SLE else 0), early[0] if early is not None else b["ctl"],
    early[1] if early is not None else b["ctl"]]
 if b["d"].get("PNFC"):
  args += [pnf]
 b["mod"].launch(st["G"] * b["d"]["CPB"], b["nthr"], b["smem"], args, pdl=_MOEPRE)
 return out
def rmd_prepare(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
 return _rmd_prepare_tensors(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, 0, 1)
def rmd_d7_run(st, x, ids, w, ls_dev, back=None, early=None, pnf=None):
 return _rmd_d7_run(st, x, ids, w, ls_dev, back, early, pnf)
"""MoE w4a16 M8: raw CUDA C++ (compiled in-process with NVRTC, no subprocess), mma.sync m16n8k16 NVFP4 MoE.

  K1 m8_moe (persistent, 1 CTA/SM): per-CTA routing prologue (deterministic counting sort), dynamic chunk queue over
     (gemm, virtual expert, 256-row block, k-steps); weights streamed by a TMA-bulk producer warp into an smem ring
     (L2 evict-first), activations by a cp.async producer warp; 8-16 consumer warps decode NVFP4 in registers
     (code layout R + OR-bias e4m3 scales) and run mma.sync with all tokens of the expert on N; register
     double-buffered stages. GEMM1 -> SwiGLU -> inter (full-K chunks) or fp32 split-K sums in h (small batches,
     GEMM2 applies SwiGLU while staging); a sync warp publishes GEMM1 completion (release) for the GEMM2 consumers.
  K2 m8_finalize (PDL): out[t] = sum_r w_r * rmsnorm(y_r * (1 + post_norm_w)).
NVFP4 weights stay NVFP4: lossless repack (bit permutation of the codes, scale bytes regrouped) in prepare().
"""
_m8__CUDA_SRC = r'''#pragma once
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
#define DI __device__ __forceinline__
DI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DI void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DI void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
DI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
DI bool mbar_try(uint32_t bar, uint32_t parity) {
uint32_t done;
asm volatile(
"{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(done)
: "r"(bar), "r"(parity)
: "memory");
return done;
}
DI void mbar_wait_uni(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra.uni LAB_WAIT;\n}\n"
::"r"(bar), "r"(parity)
: "memory");
}
DI void mbar_wait(uint32_t bar, uint32_t parity) {
while (!mbar_try(bar, parity)) {
}
}
DI void cpasync_mbar_arrive_noinc(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
DI void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
DI void cp_async16_zfill(uint32_t dst, const void* src, uint32_t srcbytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(srcbytes) : "memory");
}
DI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
"l"(src), "r"(bytes), "r"(bar)
: "memory");
}
DI void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
dst),
"l"(src), "r"(bytes), "r"(bar), "l"(pol)
: "memory");
}
DI uint64_t policy_evict_first() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
return p;
}
DI void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DI uint4 ldg128(const void* p) {
uint4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
: "l"(p));
return v;
}
DI uint4 lds128(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
DI uint2 lds64(uint32_t a) {
uint2 v;
asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
return v;
}
DI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
: "r"(addr));
}
DI void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}
DI void fence_acqrel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DI int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
DI void red_release_add(int* p, int v) {
asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DI void red_relaxed_add(int* p, int v) {
asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DI void st_release_cta_s32(uint32_t a, int v) { asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
DI int ld_acquire_cta_s32(uint32_t a) {
int v;
asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
return v;
}
DI int atom_acqrel_add(int* p, int v) {
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
return old;
}
DI void red_add_f32(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory"); }
DI void red_add_v2f32(float* p, float a, float b) {
asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory");
}
DI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DI void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DI void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DI void dec_v2(uint32_t q, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
asm(
"{\n .reg .b32 t, u;\n"
" and.b32 %0, %4, 0x81C081C0;\n"
" shl.b32 t, %4, 1;\n shl.b32 u, %4, 6;\n and.b32 u, u, 0x01C001C0;\n lop3.b32 %1, t, 0x80008000, u, 0xEA;\n"
" shl.b32 t, %4, 2;\n shr.b32 u, %4, 3;\n and.b32 u, u, 0x01C001C0;\n lop3.b32 %2, t, 0x80008000, u, 0xEA;\n"
" shl.b32 t, %4, 3;\n and.b32 %3, t, 0x81C081C0;\n}\n"
: "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
: "r"(q));
}
DI void dec_v2m(uint32_t q, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
asm(
"{\n .reg .b32 t, u;\n"
" and.b32 %0, %4, 0x81C081C0;\n"
" mul.lo.u32 t, %4, 2;\n mul.lo.u32 u, %4, 64;\n and.b32 u, u, 0x01C001C0;\n lop3.b32 %1, t, 0x80008000, u, 0xEA;\n"
" mul.lo.u32 t, %4, 4;\n mul.hi.u32 u, %4, 0x20000000;\n and.b32 u, u, 0x01C001C0;\n lop3.b32 %2, t, 0x80008000, u, 0xEA;\n"
" mul.lo.u32 t, %4, 8;\n and.b32 %3, t, 0x81C081C0;\n}\n"
: "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
: "r"(q));
}
DI uint32_t scale_sp(uint32_t sw, int h) {
uint32_t p;
asm("prmt.b32 %0, %1, 0, %2;" : "=r"(p) : "r"(sw), "r"(h ? 0x4342 : 0x4140));
uint32_t r;
asm("mad.lo.u32 %0, %1, 16, 0x5B805B80;" : "=r"(r) : "r"(p));
return r;
}
DI void hmul2x4_bc(uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, uint32_t sp) {
asm("{\n .reg .b16 h0, h1;\n .reg .b32 s0, s8;\n mov.b32 {h0, h1}, %4;\n mov.b32 s0, {h0, h0};\n mov.b32 s8, {h1, h1};\n"
" mul.rn.bf16x2 %0, %0, s0;\n mul.rn.bf16x2 %1, %1, s8;\n mul.rn.bf16x2 %2, %2, s0;\n mul.rn.bf16x2 %3, %3, s8;\n}\n"
: "+r"(w0), "+r"(w1), "+r"(w2), "+r"(w3)
: "r"(sp));
}
DI uint32_t comp4(const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }
DI void dec_r_place(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
asm("{\n .reg .b32 v, t, p, g;\n"
" and.b32 %0, %4, 0x81C081C0;\n"
" shf.r.wrap.b32 v, %4, %4, 6;\n"
" and.b32 %1, v, 0x81C081C0;\n"
" shl.b32 t, v, 3;\n"
" and.b32 %2, t, 0x81C081C0;\n"
" and.b32 p, %4, 0x001B001B;\n"
" mul.lo.u32 g, p, 0x4108;\n"
" and.b32 %3, g, 0x81C081C0;\n}"
: "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
: "r"(q));
}
DI uint32_t dec_r_scale(uint32_t sw, int which) {
uint32_t sp;
if (which)
asm("{\n .reg .b32 x;\n prmt.b32 x, %1, %1, 0x2301;\n lop3.b32 %0, x, 0x0FF00FF0, 0x58005800, 0xEA;\n}"
: "=r"(sp)
: "r"(sw));
else
asm("lop3.b32 %0, %1, 0x0FF00FF0, 0x58005800, 0xEA;" : "=r"(sp) : "r"(sw));
return sp;
}
DI void c5_scale_pairs(uint32_t w, uint32_t b, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm("{\n .reg .b32 t, u, v, x;\n"
" lop3.b32 %0, %4, 0x01F001F0, 0x58005800, 0xEA;\n"
" shf.r.wrap.b32 t, %4, %4, 5;\n"
" lop3.b32 %1, t, 0x01F001F0, 0x58005800, 0xEA;\n"
" shf.r.wrap.b32 u, %4, %4, 10;\n"
" lop3.b32 %2, u, 0x01F001F0, 0x58005800, 0xEA;\n"
" shl.b32 v, %4, 5;\n"
" lop3.b32 v, v, 0x01000100, 0x58005800, 0xEA;\n"
" mul.lo.u32 x, %5, 0x10010;\n"
" lop3.b32 %3, x, 0x00F000F0, v, 0xEA;\n}"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
: "r"(w), "r"(b));
}
DI uint32_t lds_u8(uint32_t a) {
uint32_t v;
asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
return v;
}
#ifndef NTMAX
#define NTMAX 1
#endif
#ifndef NSTAGE
#define NSTAGE 8
#endif
#ifndef MODE
#define MODE 1
#endif
#ifndef MAXR
#define MAXR 64
#endif
#ifndef RSTD
#define RSTD 0
#endif
#ifndef NSLOT
#define NSLOT 128
#endif
#if RSTD
#define RSTD_AT(a, pt) ((a) * S.rstd[S.tok[pt]])
#define RSTD_PARAM , const float* __restrict__ ssq
#else
#define RSTD_AT(a, pt) (a)
#define RSTD_PARAM
#endif
#ifndef KC2
#define KC2 KC
#endif
#ifndef KC
#define KC 8
#endif
#ifndef M8_TL
#define M8_TL 0
#endif
#ifndef EVF
#define EVF 1
#endif
#ifndef DECR
#define DECR 1
#endif
#if DECR
#define SCALE_BIAS 1.180591620717411e21f
#else
#define SCALE_BIAS 9.223372036854775808e18f
#endif
#ifndef CWTRY
#define CWTRY 1
#endif
#ifndef LSDEV
#define LSDEV 0
#endif
#ifndef PDLW
#define PDLW 0
#endif
#if LSDEV
#define LS_PARAM const int* __restrict__ lsp
#else
#define LS_PARAM int ls
#endif
#ifndef FTRIG
#define FTRIG 0
#endif
#ifndef GATEC
#define GATEC 0
#endif
#ifndef L2M
#define L2M 0
#endif
#if M8_TL
DI long long gtime() {
long long t;
asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
return t;
}
#define TL(i) tl[blockIdx.x * 16 + (i)] = gtime()
#define TL1(i) if (tl[blockIdx.x * 16 + (i)] == 0) tl[blockIdx.x * 16 + (i)] = gtime()
#else
#define TL(i)
#define TL1(i)
#endif
#ifndef ROWS
#define ROWS 256
#endif
#ifndef HTOK
#define HTOK NTOK
#endif
constexpr int HD = 4096;
constexpr int ROWG = ROWS / 16;
#ifndef KAX
#define KAX 0
#endif
constexpr int KA = KAX ? KAX : 16 / ROWG;
constexpr int KSTG = 128 * KA;
constexpr int NKS = 32 / KA;
constexpr int RB1 = 8192 / ROWS, RB2 = 4096 / ROWS;
constexpr int ATOM = 1152, WSTAGE = ROWG * KA * ATOM;
constexpr int NTOK = NTMAX * 8, APITCH = KSTG * 2 + 16;
constexpr bool HPATH = KC < NKS;
constexpr int HPITCH = KSTG * 8 + 16;
constexpr int ASTAGE = NTOK * APITCH + (HPATH ? HTOK * HPITCH : 0);
constexpr int STAGE = (WSTAGE + ASTAGE + 127) / 128 * 128;
#ifndef C5
#define C5 0
#endif
constexpr int ATOMC = C5 ? 1024 : ATOM;
constexpr int CODEB = KA * ROWG * 1024;
constexpr int WSTAGE_C5 = CODEB + ROWG * 160;
constexpr int NCH = (MAXR + 31) / 32;
constexpr int MAXV = 32 + MAXR / NTOK;
#ifndef CW
#define CW 8
#endif
constexpr int NCW = CW;
constexpr int RW = ROWG / CW;
constexpr int NKC = NKS / KC;
constexpr int NKC2 = NKS / KC2;
constexpr int NC1 = RB1 * NKC, NC2 = RB2 * NKC2;
static_assert(!RSTD || (KC == NKS && PDLW && NSLOT == 128), "M8X PRENORM: full-K GEMM1, entry PDL wait, 128 slots (float4 / lane)");
DI int kc_of(int g) { return g == 0 ? KC : KC2; }
constexpr int GRB = 256 * KA / ROWS;
constexpr int EPIS = 8;
constexpr int NTHREADS = (NCW + 3) * 32;
#if DECR == 2
static_assert(!HPATH, "dec=2: full-K GEMM1 only");
#endif
DI uint32_t lds32(uint32_t a) {
uint32_t v;
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
return v;
}
DI void cp_async4(uint32_t dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
DI int kperm64(int p) { return (p & ~0x36) | ((p >> 3) & 0x6) | ((p & 0x6) << 3); }
struct Smem {
int cnt[32], base[32], order[32];
#if C5
uint4 pofs[CW * 32];
#endif
int nv, np;
int g1all;
int vpb[MAXV];
short ve[MAXV], vn[MAXV];
short tok[MAXR + 256];
int meta[NSTAGE];
int epq[EPIS];
unsigned long long full[NSTAGE], afull[NSTAGE], empty[NSTAGE], metaf[NSTAGE];
unsigned long long epf[EPIS], epe[EPIS];
float c112[CW];
#if C5
float c5f[64];
unsigned char fmt[32 * (RB1 + RB2)];
#endif
#if RSTD
float rstd[64];
#endif
};
DI uint32_t bf16x2_rn(float lo, float hi) {
uint32_t r;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
return r;
}
DI float silu_mul(float g, float u) {
float r;
asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + __expf(-g)));
return g * r * u;
}
DI void red_add_v2(float* p, float a, float b) {
asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory");
}
DI bool mbar_test(uint32_t bar, uint32_t parity) {
uint32_t done;
asm volatile(
"{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(done)
: "r"(bar), "r"(parity)
: "memory");
return done;
}
struct Chunk {
int g, v, rb, kc;
};
DI Chunk chunk_of(int q, int nv) {
Chunk c;
int r;
if (q < nv * NC1) {
c.g = 0;
c.v = q / NC1;
r = q - c.v * NC1;
c.rb = r / NKC;
c.kc = r - c.rb * NKC;
} else {
const int q2 = q - nv * NC1;
c.g = 1;
c.v = q2 / NC2;
r = q2 - c.v * NC2;
c.kc = r / RB2;
c.rb = r - c.kc * RB2;
}
return c;
}
DI void routing(Smem& S, short* cc , int* sid ,
const int* __restrict__ ids, int R, int ls, int* __restrict__ posg) {
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
const int nch = (R + 31) >> 5;
if (tid < 32) S.cnt[tid] = 0;
for (int i = tid; i < nch * 32; i += blockDim.x) {
cc[i] = 0;
int e = -1;
if (i < R) {
const int t = __ldg(ids + i) - ls;
e = (t >= 0 && t < 32) ? t : -1;
}
sid[i] = e;
}
__syncthreads();
for (int ch = warp; ch < nch; ch += nwarps) {
const int e = sid[ch * 32 + lane];
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e >= 0 && (peers & ((1u << lane) - 1)) == 0) {
cc[ch * 32 + e] = (short)__popc(peers);
atomicAdd(&S.cnt[e], __popc(peers));
}
}
__syncthreads();
if (warp == 0) {
const int c = S.cnt[lane];
int rank = 0;
for (int j = 0; j < 32; ++j) {
const int cj = __shfl_sync(0xffffffffu, c, j);
rank += (cj > c) || (cj == c && j < lane);
}
S.order[rank] = lane;
__syncwarp();
const int e = S.order[lane];
const int ce = S.cnt[e];
const int cpad = (ce + 7) & ~7;
int incl = cpad;
for (int o = 1; o < 32; o <<= 1) {
const int t = __shfl_up_sync(0xffffffffu, incl, o);
if (lane >= o) incl += t;
}
const int base = incl - cpad;
S.base[e] = base;
const int ng = (ce + NTOK - 1) / NTOK;
int vincl = ng;
for (int o = 1; o < 32; o <<= 1) {
const int t = __shfl_up_sync(0xffffffffu, vincl, o);
if (lane >= o) vincl += t;
}
const int vs = vincl - ng;
for (int g = 0; g < ng; ++g) {
const int v = vs + g;
S.ve[v] = (short)e;
S.vpb[v] = base + g * NTOK;
S.vn[v] = (short)min(NTOK, ce - g * NTOK);
}
if (lane == 31) {
S.nv = vincl;
S.np = incl;
}
} else {
for (int e = warp - 1; e < 32; e += nwarps - 1) {
int carry = 0;
for (int c0 = 0; c0 < nch; c0 += 32) {
const int ch = c0 + lane;
const int v = ch < nch ? cc[ch * 32 + e] : 0;
int incl = v;
for (int o = 1; o < 32; o <<= 1) {
const int t = __shfl_up_sync(0xffffffffu, incl, o);
if (lane >= o) incl += t;
}
if (ch < nch) cc[ch * 32 + e] = (short)(carry + incl - v);
carry += __shfl_sync(0xffffffffu, incl, 31);
}
}
}
__syncthreads();
for (int ch = warp; ch < nch; ch += nwarps) {
const int r = ch * 32 + lane;
const int e = sid[r];
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e >= 0) {
const int pos = S.base[e] + cc[ch * 32 + e] + __popc(peers & ((1u << lane) - 1));
S.tok[pos] = (short)(r >> 3);
if (blockIdx.x == 0) posg[r] = pos;
} else if (r < R && blockIdx.x == 0) {
posg[r] = -1;
}
}
__syncthreads();
}
struct CArgs {
uint32_t ring_s;
uint32_t wofs, sofs, xofs;
uint32_t bofs;
const float* c5f;
uint8_t* ring;
const int* zcnt;
int warp, lane, tid;
uint16_t* inter;
float* hbuf;
float* ybuf;
const float* gs13;
const float* gs2;
long long* tl;
};
DI uint32_t c112_zero() {
uint32_t lt, gt;
asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));
asm("mov.u32 %0, %%lanemask_gt;" : "=r"(gt));
return lt & gt;
}
template <int NT>
DI void slot_release(Smem& S, const CArgs& A, uint32_t bar, const float (&acc)[RW][NT][4]) {
if (A.lane == 0) {
uint32_t x = 0u;
#pragma unroll
for (int r = 0; r < RW; ++r)
#pragma unroll
for (int n = 0; n < NT; ++n) x ^= __float_as_uint(acc[r][n][0]);
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar + (x & c112_zero())) : "memory");
}
}
#ifndef UWAIT
#define UWAIT 1
#endif
DI void cwait(Smem& S, uint32_t bar, uint32_t parity) {
#if UWAIT
mbar_wait_uni(bar, parity);
#elif CWTRY
while (!mbar_try(bar, parity)) {
}
#else
while (!mbar_test(bar, parity)) {
}
#endif
}
DI void epi_push(Smem& S, const CArgs& A, int& ec, int q) {
const int slot = ec % EPIS;
cwait(S, smem_u32(&S.epe[slot]), ((ec / EPIS) & 1) ^ 1);
if (A.warp == 0 && A.lane == 0) S.epq[slot] = q;
__syncwarp();
if (A.lane == 0) mbar_arrive(smem_u32(&S.epf[slot]));
++ec;
}
#ifndef SBUF
#define SBUF 0
#endif
#ifndef UNRS
#define UNRS ((KC % NSTAGE == 0) && (KC2 % NSTAGE == 0))
#endif
#ifndef UNRSN
#define UNRSN (C5 ? 2 : 4)
#endif
#ifndef MERGEB
#define MERGEB 0
#endif
#ifndef PREBMAX
#define PREBMAX 2
#endif
static_assert(!C5 || (DECR == 2 && KA == 2 && RW == 1 && UNRS && SBUF && !HPATH), "C5: dec=2, 2 atoms per stage, SBUF unrolled");
template <int NT>
struct StageRegs {
static constexpr bool PREB = NT * KA <= PREBMAX;
uint4 c[RW][KA][2];
#if C5
uint32_t rp[RW][KA * 2];
#elif DECR == 2
uint32_t scw[RW][KA];
#else
uint4 scw[RW][KA];
#endif
uint32_t b[PREB ? 4 * KA : 1][NT][4];
};
template <int NT, bool F5 = false>
DI void load_stage(Smem& S, const CArgs& A, int s, uint32_t par, const Chunk& ch, int ntok, int e, StageRegs<NT>& R) {
const int lane = A.lane;
#if M8_TL
const long long w0 = clock64();
cwait(S, smem_u32(&S.full[s]), par);
const long long w1 = clock64();
#if !MERGEB
cwait(S, smem_u32(&S.afull[s]), par);
#endif
if (A.tid == 0) {
A.tl[blockIdx.x * 16 + 7] += w1 - w0;
A.tl[blockIdx.x * 16 + (ch.g == 0 ? 8 : 11)] += clock64() - w1;
}
#else
cwait(S, smem_u32(&S.full[s]), par);
#if !MERGEB
cwait(S, smem_u32(&S.afull[s]), par);
#endif
#endif
if (HPATH && ch.g == 1) {
const float alpha = __ldg(A.gs13 + e) * SCALE_BIAS;
uint8_t* stg = A.ring + s * STAGE + WSTAGE;
for (int idx = A.tid; idx < ntok * KSTG; idx += NCW * 32) {
const int t = idx / KSTG, col = idx % KSTG;
const float* hs = reinterpret_cast<const float*>(stg + NTOK * APITCH + t * HPITCH);
const int hr = (col >> 3) * 16 + (col & 7);
const float hv = silu_mul(hs[hr] * alpha, hs[hr + 8] * alpha);
reinterpret_cast<uint16_t*>(stg + t * APITCH)[col] = (uint16_t)(bf16x2_rn(hv, 0.f) & 0xffffu);
}
asm volatile("bar.sync 1, %0;" ::"n"(CW * 32) : "memory");
}
#pragma unroll
for (int r = 0; r < RW; ++r)
#pragma unroll
for (int ka = 0; ka < KA; ++ka) {
const uint32_t o = s * STAGE + (ka * ROWG + r) * ATOMC;
R.c[r][ka][0] = lds128(A.wofs + o);
R.c[r][ka][1] = lds128(A.wofs + o + 512);
#if C5
#elif DECR == 2
R.scw[r][ka] = lds32(A.sofs + o);
#else
R.scw[r][ka] = lds128(A.sofs + o);
#endif
}
#if C5
if (F5) {
const uint32_t w = lds32(A.sofs + s * STAGE), b = lds_u8(A.bofs + s * STAGE);
c5_scale_pairs(w, b, R.rp[0][0], R.rp[0][1], R.rp[0][2], R.rp[0][3]);
} else {
const uint32_t w0 = lds32(A.sofs + s * STAGE), w1 = lds32(A.sofs + s * STAGE + ROWG * 128);
R.rp[0][0] = dec_r_scale(w0, 0);
R.rp[0][1] = dec_r_scale(w0, 1);
R.rp[0][2] = dec_r_scale(w1, 0);
R.rp[0][3] = dec_r_scale(w1, 1);
}
#endif
if (StageRegs<NT>::PREB) {
#if DECR == 2
const uint32_t ab = A.xofs + s * STAGE;
#pragma unroll
for (int p = 0; p < (StageRegs<NT>::PREB ? 4 * KA : 1); ++p)
#pragma unroll
for (int n = 0; n < NT; ++n) {
const uint4 v = lds128(ab + n * 8 * APITCH + (p >> 1) * 128 + (p & 1) * 16);
R.b[p][n][0] = v.x; R.b[p][n][1] = v.y; R.b[p][n][2] = v.z; R.b[p][n][3] = v.w;
}
#else
const uint32_t ab = A.xofs + s * STAGE;
#pragma unroll
for (int p = 0; p < (StageRegs<NT>::PREB ? 4 * KA : 1); ++p)
#pragma unroll
for (int n = 0; n < NT; ++n) ldsm_x4(ab + n * 8 * APITCH + p * 64, R.b[p][n][0], R.b[p][n][1], R.b[p][n][2], R.b[p][n][3]);
#endif
}
}
template <int NT>
DI void compute_stage(const CArgs& A, int s, const StageRegs<NT>& R, float (&acc)[RW][NT][4], uint32_t& sink) {
const int lane = A.lane;
#if DECR == 2
const uint32_t ab = A.xofs + s * STAGE;
#define BLD(n, pp, d) { const uint4 v_ = lds128(ab + (n) * 8 * APITCH + ((pp) >> 1) * 128 + ((pp) & 1) * 16); \
d[0] = v_.x; d[1] = v_.y; d[2] = v_.z; d[3] = v_.w; }
#else
const uint32_t ab = A.xofs + s * STAGE;
#define BLD(n, pp, d) ldsm_x4(ab + (n) * 8 * APITCH + (pp) * 64, d[0], d[1], d[2], d[3]);
#endif
uint32_t bfr[2][NT][4];
if (!StageRegs<NT>::PREB) {
#pragma unroll
for (int n = 0; n < NT; ++n) BLD(n, 0, bfr[0][n])
}
#pragma unroll
for (int ka = 0; ka < KA; ++ka)
#pragma unroll
for (int p = 0; p < 4; ++p) {
const int pp = ka * 4 + p;
uint32_t (&bl)[NT][4] = bfr[pp & 1];
if (!StageRegs<NT>::PREB && pp + 1 < 4 * KA) {
#pragma unroll
for (int n = 0; n < NT; ++n) BLD(n, pp + 1, bfr[(pp + 1) & 1][n])
}
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int kb = 2 * p + h;
#pragma unroll
for (int r = 0; r < RW; ++r) {
const uint32_t q = comp4(R.c[r][ka][kb >> 2], kb & 3);
if (MODE == 0) {
#if C5
sink ^= q + R.rp[r][ka * 2];
#elif DECR == 2
sink ^= q + R.scw[r][ka];
#else
sink ^= q + comp4(R.scw[r][ka], p);
#endif
#pragma unroll
for (int n = 0; n < NT; ++n) {
const uint32_t* bb = StageRegs<NT>::PREB ? R.b[StageRegs<NT>::PREB ? pp : 0][n] : bl[n];
sink += bb[2 * h] ^ bb[2 * h + 1];
}
} else {
uint32_t a0 = q, a1 = q ^ 0x1u, a2 = q ^ 0x2u, a3 = q ^ 0x3u;
if (MODE != 3) {
#if DECR
dec_r_place(q, a0, a1, a2, a3);
#if C5
hmul2x4_bc(a0, a1, a2, a3, R.rp[r][ka * 2 + (kb >> 2)]);
#elif DECR == 2
hmul2x4_bc(a0, a1, a2, a3, dec_r_scale(R.scw[r][ka], kb >> 2));
#else
hmul2x4_bc(a0, a1, a2, a3, dec_r_scale(comp4(R.scw[r][ka], p), h));
#endif
#else
dec_v2(q, a0, a1, a2, a3);
hmul2x4_bc(a0, a1, a2, a3, scale_sp(comp4(R.scw[r][ka], p), h));
#endif
}
if (MODE == 2) {
sink ^= (a0 ^ a1) + (a2 ^ a3);
} else {
#pragma unroll
for (int n = 0; n < NT; ++n) {
const uint32_t* bb = StageRegs<NT>::PREB ? R.b[StageRegs<NT>::PREB ? pp : 0][n] : bl[n];
mma16816(acc[r][n], a0, a1, a2, a3, bb[2 * h], bb[2 * h + 1]);
}
}
}
}
}
}
}
#undef BLD
template <int NT>
DI void run_chunk(Smem& S, const CArgs& A, int kst, const Chunk& ch, uint32_t& sink, bool& zok, int cfb) {
const int lane = A.lane, warp = A.warp;
const int g8 = lane >> 2, c4 = lane & 3;
const int v = ch.v, ntok = S.vn[v], pb = S.vpb[v], e = S.ve[v];
float acc[RW][NT][4];
#pragma unroll
for (int r = 0; r < RW; ++r)
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[r][n][i] = 0.f;
int s = kst % NSTAGE;
uint32_t ph = (kst / NSTAGE) & 1;
const int kcn = kc_of(ch.g);
#if SBUF
#if UNRS
#define UNRS_LOOP(F5V)                                                  \
for (int it = 0; it < kcn; it += UNRSN) {                            \
const int sb = it & (NSTAGE - 1);                                   \
_Pragma("unroll") for (int su = 0; su < UNRSN; ++su) {             \
StageRegs<NT> RA;                                                 \
load_stage<NT, F5V>(S, A, sb + su, ph, ch, ntok, e, RA);          \
compute_stage<NT>(A, sb + su, RA, acc, sink);                     \
__syncwarp();                                                     \
slot_release<NT>(S, A, smem_u32(&S.empty[sb + su]), acc);         \
}                                                                   \
if (sb + UNRSN == NSTAGE) ph ^= 1;                                  \
}
#if C5
if (!cfb) {
UNRS_LOOP(true)
} else {
UNRS_LOOP(false)
}
#else
UNRS_LOOP(false)
#endif
#undef UNRS_LOOP
(void)s;
#else
for (int it = 0; it < kcn; ++it) {
StageRegs<NT> RA;
load_stage<NT>(S, A, s, ph, ch, ntok, e, RA);
compute_stage<NT>(A, s, RA, acc, sink);
__syncwarp();
slot_release<NT>(S, A, smem_u32(&S.empty[s]), acc);
if (++s == NSTAGE) {
s = 0;
ph ^= 1;
}
}
#endif
if (false) {
#else
if (true) {
#endif
StageRegs<NT> RA, RB;
load_stage<NT>(S, A, s, ph, ch, ntok, e, RA);
for (int it = 0; it < kcn; it += 2) {
int s1 = s + 1;
uint32_t ph1 = ph;
if (s1 == NSTAGE) {
s1 = 0;
ph1 ^= 1;
}
compute_stage<NT>(A, s, RA, acc, sink);
__syncwarp();
slot_release<NT>(S, A, smem_u32(&S.empty[s]), acc);
load_stage<NT>(S, A, s1, ph1, ch, ntok, e, RB);
s = s1 + 1;
ph = ph1;
if (s == NSTAGE) {
s = 0;
ph ^= 1;
}
compute_stage<NT>(A, s1, RB, acc, sink);
__syncwarp();
slot_release<NT>(S, A, smem_u32(&S.empty[s1]), acc);
if (it + 2 < kcn) load_stage<NT>(S, A, s, ph, ch, ntok, e, RA);
}
}
if (MODE == 0 || MODE == 2) acc[0][0][0] = __uint_as_float(sink & 0x3fffffffu) * 1e-30f;
if (!zok && !(ch.g == 0 && KC == NKS)) {
if (lane == 0)
while (ld_acquire(A.zcnt) < (int)gridDim.x) __nanosleep(32);
__syncwarp();
zok = true;
}
const int R0w = ch.rb * ROWS + warp * (16 * RW);
#if C5
const float c5s = !cfb ? S.c5f[ch.g * 32 + e] : 1.f;
#else
const float c5s = 1.f;
#endif
if (ch.g == 0) {
if (KC == NKS) {
const float alpha = __ldg(A.gs13 + e) * SCALE_BIAS * c5s;
#pragma unroll
for (int r = 0; r < RW; ++r) {
const int j = (R0w + r * 16) / 2 + g8;
#pragma unroll
for (int n = 0; n < NT; ++n) {
#pragma unroll
for (int i = 0; i < 2; ++i) {
const int t = n * 8 + 2 * c4 + i;
if (t < ntok) {
const float at = RSTD_AT(alpha, pb + t);
const float hv = silu_mul(acc[r][n][i] * at, acc[r][n][2 + i] * at);
A.inter[(size_t)(pb + t) * HD + j] = (uint16_t)(bf16x2_rn(hv, 0.f) & 0xffffu);
}
}
}
}
} else {
#pragma unroll
for (int r = 0; r < RW; ++r)
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int i = 0; i < 2; ++i) {
const int t = n * 8 + 2 * c4 + i;
if (t < ntok) {
float* hp = A.hbuf + (size_t)(pb + t) * (2 * HD) + R0w + r * 16 + g8;
red_add_f32(hp, acc[r][n][i]);
red_add_f32(hp + 8, acc[r][n][2 + i]);
}
}
}
} else {
const float beta = __ldg(A.gs2 + e) * SCALE_BIAS * c5s;
#pragma unroll
for (int r = 0; r < RW; ++r)
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int i = 0; i < 2; ++i) {
const int t = n * 8 + 2 * c4 + i;
if (t < ntok) {
float* yp = A.ybuf + (size_t)(pb + t) * HD + R0w + r * 16 + g8;
red_add_f32(yp, acc[r][n][i] * beta);
red_add_f32(yp + 8, acc[r][n][2 + i] * beta);
}
}
}
}
#ifndef PREW_MAXIT
#define PREW_MAXIT (1 << 18)   // M8X S2: poll bound in iterations (ld.acquire.gpu + nanosleep(32) each; GPU-calibrated in E-log)
#endif

//   topk CTAs : st ids / tw -> bar.sync -> atom.acq_rel.gpu pdone += 1 -> last CTA: red.release.gpu pflag += 1
//   this CTA  : e = pgen + 1 -> ld.acquire.gpu pflag == e -> bar.sync -> routing (ld.cg ids) -> prestage -> trigger
// pgen is bumped by m8_finalize block 0 after its griddepcontrol.wait (all m8_moe CTAs done reading it).



DI void m8_prew_gate(const int* pflag, const int* pgen, int* pstat) {
if (threadIdx.x == 0) {
const int e = __ldcg(pgen) + 1;
int it = 0;
while (ld_acquire(pflag) != e) {
if (++it == PREW_MAXIT) asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(0ull), "r"(e) : "memory");
__nanosleep(32);
}
if (pstat) {
atomicMax(pstat, it);
atomicAdd(pstat + 2, 1);
if (it) atomicAdd(pstat + 3, 1);
}
}
__syncthreads();
}
extern "C" __global__ void __launch_bounds__(NTHREADS, 1)
m8_moe(const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w2, const float* __restrict__ gs13,
const float* __restrict__ gs2, const uint16_t* __restrict__ x, const int* __restrict__ ids, int bs, LS_PARAM,
uint16_t* inter, float* hbuf, float* ybuf, int* qhead, int* cnt1, int* posg, long long* tl,
const int* fmt, const float* c5f RSTD_PARAM, int prew, const int* pflag, const int* pgen, int* pstat) {
extern __shared__ __align__(1024) uint8_t smraw[];
uint8_t* ring = smraw;
Smem& S = *reinterpret_cast<Smem*>(smraw + NSTAGE * STAGE);
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int R = bs * 8;
#if LSDEV
const int ls = __ldg(lsp);
#endif
#if PDLW
pdl_wait();
#endif
if (tid == 0) {
TL(0);
#if M8_TL
unsigned sm_id;
asm volatile("mov.u32 %0, %smid;" : "=r"(sm_id));
tl[blockIdx.x * 16 + 14] = sm_id;
#endif
}
#if C5
constexpr int NFMT = 32 * (RB1 + RB2), NFJ = (NFMT + NTHREADS - 1) / NTHREADS;
int fv[NFJ];
float cv = 1.f;
#pragma unroll
for (int j = 0; j < NFJ; ++j) fv[j] = tid + j * NTHREADS < NFMT ? __ldg(fmt + tid + j * NTHREADS) : 0;
if (tid < 64) cv = __ldg(c5f + tid);
#endif
routing(S, reinterpret_cast<short*>(ring), reinterpret_cast<int*>(ring + NCH * 64), ids, R, ls, posg);
#if C5
#pragma unroll
for (int j = 0; j < NFJ; ++j)
if (tid + j * NTHREADS < NFMT) S.fmt[tid + j * NTHREADS] = (unsigned char)fv[j];
if (tid < 64) S.c5f[tid] = cv;
#endif
if (tid == 0) {
for (int s = 0; s < NSTAGE; ++s) {
#if MERGEB
mbar_init(smem_u32(&S.full[s]), 33);
#else
mbar_init(smem_u32(&S.full[s]), 1);
#endif
mbar_init(smem_u32(&S.afull[s]), 32);
mbar_init(smem_u32(&S.empty[s]), NCW);
mbar_init(smem_u32(&S.metaf[s]), 1);
}
for (int s = 0; s < EPIS; ++s) {
mbar_init(smem_u32(&S.epf[s]), NCW);
mbar_init(smem_u32(&S.epe[s]), 1);
}
S.g1all = 0;
#if RSTD
asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], 4;" ::"r"(smem_u32(&S.full[NSTAGE - 1])) : "memory");
#endif
fence_mbar_init();
TL(1);
}
__syncthreads();
#ifndef NO_TRIGGER
pdl_trigger();
#endif
{
const int np = S.np;
for (int p = blockIdx.x; p < np; p += gridDim.x) {
float4* yp = reinterpret_cast<float4*>(ybuf + (size_t)p * HD);
for (int i = tid; i < HD / 4; i += NTHREADS) __stcg(yp + i, make_float4(0.f, 0.f, 0.f, 0.f));
if (HPATH) {
float4* hp = reinterpret_cast<float4*>(hbuf + (size_t)p * (2 * HD));
for (int i = tid; i < 2 * HD / 4; i += NTHREADS) __stcg(hp + i, make_float4(0.f, 0.f, 0.f, 0.f));
}
}
__syncthreads();
if (tid == 0) red_release_add(qhead + 1, 1);
}
const int nv = S.nv;
const int Q = nv * (NC1 + NC2);
const uint32_t ring_s = smem_u32(ring);
if (warp == NCW) {
#if EVF
const uint64_t pol = policy_evict_first();
#endif
int i = 0;
int q = blockIdx.x, qn = 0;
#ifndef CLAIML
#define CLAIML 1
#endif
#if !CLAIML
if (lane == 0 && q < Q) qn = (int)gridDim.x + atomicAdd(qhead, 1);
#endif
if (lane == 0) { TL(2); }
while (q < Q) {
const Chunk c = chunk_of(q, nv);
const int e = S.ve[c.v];
const int kcn = kc_of(c.g);
#if L2M
const uint8_t* src = c.g == 0 ? w13 + (size_t)(c.kc * KC) * WSTAGE : w2 + (size_t)(c.kc * KC2) * WSTAGE;
(void)e;
#else
const uint8_t* src = c.g == 0 ? w13 + ((size_t)(e * RB1 + c.rb) * NKS + c.kc * KC) * WSTAGE
: w2 + ((size_t)(e * RB2 + c.rb) * NKS + c.kc * KC2) * WSTAGE;
#endif
#if C5
const int cfb = S.fmt[c.g == 0 ? e * RB1 + c.rb : 32 * RB1 + e * RB2 + c.rb];
const int nbytes = cfb ? WSTAGE : WSTAGE_C5;
#else
const int cfb = 0, nbytes = WSTAGE;
#endif
for (int j = 0; j < kcn; ++j, ++i) {
const int s = i % NSTAGE;
#if CLAIML
if (j == (kcn > CLAIML ? kcn - CLAIML : 0) && lane == 0) qn = (int)gridDim.x + atomicAdd(qhead, 1);
#endif
#if M8_TL
const long long w0 = clock64();
#endif
mbar_wait(smem_u32(&S.empty[s]), ((i / NSTAGE) & 1) ^ 1);
#if M8_TL
if (lane == 0) tl[blockIdx.x * 16 + 9] += clock64() - w0;
#endif
if (lane == 0) {
S.meta[s] = (q << 8) | j | (cfb << 30);
mbar_arrive(smem_u32(&S.metaf[s]));
const uint32_t fb = smem_u32(&S.full[s]);
#if GATEC
mbar_arrive(fb);
#else
mbar_expect_tx(fb, nbytes);
#if EVF
bulk_g2s_hint(ring_s + s * STAGE, src + (size_t)j * WSTAGE, nbytes, fb, pol);
#else
bulk_g2s(ring_s + s * STAGE, src + (size_t)j * WSTAGE, nbytes, fb);
#endif
#endif
}
__syncwarp();
}
q = __shfl_sync(0xffffffffu, qn, 0);
#if !CLAIML
if (lane == 0 && q < Q) qn = (int)gridDim.x + atomicAdd(qhead, 1);
#endif
}
{
const int s = i % NSTAGE;
mbar_wait(smem_u32(&S.empty[s]), ((i / NSTAGE) & 1) ^ 1);
if (lane == 0) {
S.meta[s] = -1;
mbar_arrive(smem_u32(&S.metaf[s]));
mbar_arrive(smem_u32(&S.full[s]));
}
__syncwarp();
}
#if M8_TL
if (lane == 0) { TL(4); }
#endif
return;
}
if (warp == NCW + 1) {
int rv = -1;
unsigned long long rmask = 0ull;
bool g1all = false;
for (int j = 0;; ++j) {
const int s = j % NSTAGE;
mbar_wait(smem_u32(&S.metaf[s]), (j / NSTAGE) & 1);
const int m = S.meta[s];
if (m < 0) {
#if MERGEB
cpasync_mbar_arrive_noinc(smem_u32(&S.full[s]));
#endif
break;
}
const Chunk c = chunk_of((m >> 8) & 0x3FFFFF, nv);
const int ks = c.kc * kc_of(c.g) + (m & 0xff);
const int n = S.vn[c.v], pb = S.vpb[c.v];
const uint32_t ab = ring_s + s * STAGE + WSTAGE;
constexpr int CPR = KSTG / 8;
if (GATEC) {
} else if (c.g == 0) {
for (int chn = lane; chn < n * CPR; chn += 32) {
const int row = chn / CPR, col = chn % CPR;
cp_async16(ab + row * APITCH + col * 16, x + (size_t)S.tok[pb + row] * HD + ks * KSTG + col * 8);
}
} else {
if (c.v != rv) {
rv = c.v;
if (!g1all) g1all = ld_acquire_cta_s32(smem_u32(&S.g1all)) != 0;
rmask = g1all ? ~0ull : 0ull;
}
const unsigned long long need = ((1ull << GRB) - 1ull) << (ks * GRB);
while ((rmask & need) != need) {
const unsigned lo = __ballot_sync(0xffffffffu, ld_acquire(cnt1 + c.v * RB1 + lane) >= NKS);
const unsigned hi = RB1 > 32 ? __ballot_sync(0xffffffffu, ld_acquire(cnt1 + c.v * RB1 + 32 + lane) >= NKS) : 0u;
rmask |= (unsigned long long)lo | ((unsigned long long)hi << 32);
if ((rmask & need) != need) __nanosleep(64);
}
#if M8_TL
if (lane == 0) { TL1(3); }
#endif
if (HPATH) {
constexpr int HPR = KSTG / 2;
for (int chn = lane; chn < n * HPR; chn += 32) {
const int row = chn / HPR, col = chn % HPR;
cp_async16(ab + NTOK * APITCH + row * HPITCH + col * 16,
hbuf + (size_t)(pb + row) * (2 * HD) + ks * (2 * KSTG) + col * 4);
}
} else {
for (int chn = lane; chn < n * CPR; chn += 32) {
const int row = chn / CPR, col = chn % CPR;
cp_async16(ab + row * APITCH + col * 16, inter + (size_t)(pb + row) * HD + ks * KSTG + col * 8);
}
}
}
#if MERGEB
cpasync_mbar_arrive_noinc(smem_u32(&S.full[s]));
#else
cpasync_mbar_arrive_noinc(smem_u32(&S.afull[s]));
#endif
}
asm volatile("cp.async.wait_all;" ::: "memory");
#if M8_TL
if (lane == 0) { TL(5); }
#endif
return;
}
if (warp == NCW + 2) {
#if PDLW
if (prew) pdl_wait();
#endif
#if RSTD
#pragma unroll 1
for (int t0 = 0; t0 < bs; t0 += 4) {
float4 v[4];
#pragma unroll
for (int u = 0; u < 4; ++u)
v[u] = t0 + u < bs ? __ldcg(reinterpret_cast<const float4*>(ssq + (t0 + u) * NSLOT) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int u = 0; u < 4; ++u) {
float q = ((v[u].x + v[u].y) + v[u].z) + v[u].w;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
if (lane == 0 && t0 + u < bs) S.rstd[t0 + u] = rsqrtf(q * (1.f / 4096.f) + 1e-5f);
}
}
if (lane == 0) {
__threadfence_block();
asm volatile("mbarrier.complete_tx.relaxed.cta.shared::cta.b64 [%0], 4;" ::"r"(smem_u32(&S.full[NSTAGE - 1])) : "memory");
}
#endif
bool g1seen = false;
for (int ec = 0;; ++ec) {
const int slot = ec % EPIS;
while (!mbar_try(smem_u32(&S.epf[slot]), (ec / EPIS) & 1)) {
if (!g1seen) {
int gv = 0;
if (lane == 0) gv = ld_acquire(cnt1 + MAXV * RB1);
gv = __shfl_sync(0xffffffffu, gv, 0);
if (gv >= nv * NC1) {
g1seen = true;
if (lane == 0) st_release_cta_s32(smem_u32(&S.g1all), 1);
} else {
__nanosleep(256);
}
}
}
const int q = S.epq[slot];
__syncwarp();
if (lane == 0) mbar_arrive(smem_u32(&S.epe[slot]));
if (q < 0) break;
const Chunk c = chunk_of(q, nv);
if (lane == 0) {
red_release_add(cnt1 + c.v * RB1 + c.rb, KC);
red_relaxed_add(cnt1 + MAXV * RB1, 1);
}
}
return;
}
CArgs A;
A.ring_s = ring_s;
A.wofs = ring_s + warp * RW * ATOMC + lane * 16;
A.c5f = c5f;
#if C5
A.sofs = ring_s + CODEB + warp * 128 + lane * 4;
A.bofs = ring_s + CODEB + ROWG * 128 + warp * 32 + lane;
A.xofs = ring_s + WSTAGE + (lane >> 2) * APITCH + (lane & 3) * 32;
{
const uint32_t pa = smem_u32(&S.pofs[tid]);
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(pa), "r"(A.wofs), "r"(A.sofs), "r"(A.bofs), "r"(A.xofs)
: "memory");
asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
: "=r"(A.wofs), "=r"(A.sofs), "=r"(A.bofs), "=r"(A.xofs) : "r"(pa) : "memory");
}
#elif DECR == 2
A.sofs = ring_s + warp * RW * ATOM + 1024 + lane * 4;
A.xofs = ring_s + WSTAGE + (lane >> 2) * APITCH + (lane & 3) * 32;
#else
A.sofs = ring_s + warp * RW * ATOM + 1024 + (lane >> 2) * 16;
A.xofs = ring_s + WSTAGE + (lane & 7) * APITCH + (lane >> 3) * 16;
#endif
A.ring = ring;
A.zcnt = qhead + 1;
A.warp = warp;
A.lane = lane;
A.tid = tid;
A.inter = inter;
A.hbuf = hbuf;
A.ybuf = ybuf;
A.gs13 = gs13;
A.gs2 = gs2;
A.tl = tl;
uint32_t sink = 0;
int kst = 0, nch = 0, ec = 0;
bool zok = false;
while (true) {
const int s = kst % NSTAGE;
cwait(S, smem_u32(&S.full[s]), (kst / NSTAGE) & 1);
const int m = S.meta[s];
if (m < 0) break;
if (tid == 0 && nch == 0) { TL(6); }
const Chunk c = chunk_of((m >> 8) & 0x3FFFFF, nv);
const int cfb = (m >> 30) & 1;
const int nt = (S.vn[c.v] + 7) >> 3;
switch (nt) {
case 1: run_chunk<1>(S, A, kst, c, sink, zok, cfb); break;
#if NTMAX >= 2
case 2: run_chunk<2>(S, A, kst, c, sink, zok, cfb); break;
#endif
#if NTMAX >= 3
case 3: run_chunk<3>(S, A, kst, c, sink, zok, cfb); break;
#endif
#if NTMAX >= 4
case 4: run_chunk<4>(S, A, kst, c, sink, zok, cfb); break;
#endif
#if NTMAX >= 5
case 5: run_chunk<5>(S, A, kst, c, sink, zok, cfb); break;
#endif
#if NTMAX >= 6
case 6: run_chunk<6>(S, A, kst, c, sink, zok, cfb); break;
#endif
#if NTMAX >= 7
case 7: run_chunk<7>(S, A, kst, c, sink, zok, cfb); break;
#endif
#if NTMAX >= 8
case 8: run_chunk<8>(S, A, kst, c, sink, zok, cfb); break;
#endif
default: break;
}
if (c.g == 0) epi_push(S, A, ec, (m >> 8) & 0x3FFFFF);
kst += kc_of(c.g);
++nch;
}
epi_push(S, A, ec, -1);
#if M8_TL
if (tid == 0) { TL(10); tl[blockIdx.x * 16 + 12] = nch; }
#endif
}
#ifndef FTMA
#define FTMA 0
#endif
DI void fence_proxy_async_gl() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DI float4 rot4sel(const float4& a, const float4& b, bool p) {
return make_float4(p ? b.x : a.x, p ? b.y : a.y, p ? b.z : a.z, p ? b.w : a.w);
}
extern "C" __global__ void __launch_bounds__(256)
m8_finalize(float* ybuf, float* hbuf, const int* posg, const float* __restrict__ tw,
const uint16_t* __restrict__ pw, uint16_t* __restrict__ out, int* cnt, int ncnt, int pdl, int hz,
const int* ids, LS_PARAM, int R, int ftrige, int* pgen, const int* pflag, int* parr) {
if (pdl && ftrige) pdl_trigger();   // DL v40b / CSD LOX S3: unpooler triggered at FIN's ENTRY (host sets ftrige at T = 16..32); C78b: its pre-wait reads are weights only
#if LSDEV
const int ls = __ldg(lsp);
#endif
__shared__ float red[8][8];
#ifndef FPOS
#define FPOS 1
#endif
#if FPOS
__shared__ int fcnt[32], fbase[32], fpos[8];
#endif
const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
float pw1[16];
{
const uint4* pp = reinterpret_cast<const uint4*>(pw + tid * 16);
const uint4 a = __ldcg(pp), b = __ldcg(pp + 1);
const uint32_t wds[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
for (int i = 0; i < 8; ++i) {
pw1[2 * i] = 1.f + __uint_as_float(wds[i] << 16);
pw1[2 * i + 1] = 1.f + __uint_as_float(wds[i] & 0xffff0000u);
}
}
int fin_last = 0;
if (pgen) {
m8_prew_gate(pflag, pgen, nullptr);
if (tid == 0) fin_last = atom_acqrel_add(parr, 1) == (int)gridDim.x - 1;
}
float wt[8];
#pragma unroll
for (int s = 0; s < 8; ++s) wt[s] = __ldcg(tw + t * 8 + s);
#if FPOS
{
if (tid < 32) fcnt[tid] = 0;
__syncthreads();
for (int r = tid; r < R; r += 256) {
const int e = __ldcg(ids + r) - ls;
if (e >= 0 && e < 32) atomicAdd(&fcnt[e], 1);
}
__syncthreads();
if (warp == 0) {
const int c = fcnt[lane];
int rank = 0;
for (int j = 0; j < 32; ++j) {
const int cj = __shfl_sync(0xffffffffu, c, j);
rank += (cj > c) || (cj == c && j < lane);
}
int base = 0;
for (int j = 0; j < 32; ++j) {
const int cj = __shfl_sync(0xffffffffu, c, j), rj = __shfl_sync(0xffffffffu, rank, j);
base += rj < rank ? ((cj + 7) & ~7) : 0;
}
fbase[lane] = base;
}
__syncthreads();
{
const int sr = warp, r = t * 8 + sr;
const int e = __ldcg(ids + r) - ls;
if (e >= 0 && e < 32) {
int before = 0;
for (int c0 = 0; c0 < r; c0 += 32) {
const int rr = c0 + lane;
const int er = rr < r ? __ldcg(ids + rr) - ls : -1;
before += __popc(__ballot_sync(0xffffffffu, er == e));
}
if (lane == 0) fpos[sr] = fbase[e] + before;
} else if (lane == 0) {
fpos[sr] = -1;
}
}
__syncthreads();
}
#endif
#if FTMA
extern __shared__ __align__(1024) uint8_t fsm[];
__shared__ uint64_t fbar[8];
__shared__ float swt[8];
if (tid < 8) swt[tid] = __ldcg(tw + t * 8 + tid);
if (tid == 0) {
for (int j = 0; j < 8; ++j) mbar_init(smem_u32(&fbar[j]), 1);
fence_mbar_init();
}
__syncthreads();
#if FTMA == 3
float4 pwn4[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
const uint2 a = __ldcg(reinterpret_cast<const uint2*>(pw) + tid + 256 * k);
pwn4[k] = make_float4(1.f + __uint_as_float(a.x << 16), 1.f + __uint_as_float(a.x & 0xffff0000u),
1.f + __uint_as_float(a.y << 16), 1.f + __uint_as_float(a.y & 0xffff0000u));
}
#endif
const int rot = (lane >> 1) & 3;
float4 pwr[4];
{
const float4 p0 = make_float4(pw1[0], pw1[1], pw1[2], pw1[3]), p1 = make_float4(pw1[4], pw1[5], pw1[6], pw1[7]);
const float4 p2 = make_float4(pw1[8], pw1[9], pw1[10], pw1[11]), p3 = make_float4(pw1[12], pw1[13], pw1[14], pw1[15]);
const float4 pc[4] = {p0, p1, p2, p3};
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float4 a = rot4sel(pc[k], pc[(k + 2) & 3], (rot & 2) != 0);
const float4 b = rot4sel(pc[(k + 1) & 3], pc[(k + 3) & 3], (rot & 2) != 0);
pwr[k] = rot4sel(a, b, (rot & 1) != 0);
}
}
#endif
if (pdl) pdl_wait();
#if FTRIG
if (pdl && !ftrige) pdl_trigger();
#endif
if (fin_last) {   // M8X S2 v7: the last arriver, past its wait (every m8_moe CTA has read pgen): next generation
*parr = 0;
*pgen += 1;
}
#if FTMA
int lm = 0;
#pragma unroll
for (int s = 0; s < 8; ++s) lm |= (fpos[s] >= 0) << s;
if (tid == 0) {
fence_proxy_async_gl();
int j = 0;
for (int mm = lm; mm; mm &= mm - 1, ++j) {
const int s = __ffs(mm) - 1;
mbar_expect_tx(smem_u32(&fbar[j]), 16384u);
bulk_g2s(smem_u32(fsm + j * 16384), ybuf + (size_t)fpos[s] * HD, 16384u, smem_u32(&fbar[j]));
}
}
__syncwarp();
#if FTMA == 3
float* red3 = &red[0][0];
#pragma unroll 1
for (int mm = lm, j = 0; mm; mm &= mm - 1, ++j) {
mbar_wait(smem_u32(&fbar[j]), 0);
const float4* row = reinterpret_cast<const float4*>(fsm + j * 16384) + tid;
float a = 0.f;
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float4 q = row[256 * k];
const float x0 = q.x * pwn4[k].x, x1 = q.y * pwn4[k].y, x2 = q.z * pwn4[k].z, x3 = q.w * pwn4[k].w;
a += x0 * x0; a += x1 * x1; a += x2 * x2; a += x3 * x3;
}
#pragma unroll
for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
if (lane == 0) red3[j * 8 + warp] = a;
}
__syncthreads();
float4 acc4[4];
#pragma unroll
for (int k = 0; k < 4; ++k) acc4[k] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int mm = lm, j = 0; mm; mm &= mm - 1, ++j) {
const int s = __ffs(mm) - 1;
const float4 r0 = *reinterpret_cast<const float4*>(red3 + j * 8), r1 = *reinterpret_cast<const float4*>(red3 + j * 8 + 4);
const float tot = ((r0.x + r0.y) + (r0.z + r0.w)) + ((r1.x + r1.y) + (r1.z + r1.w));
const float sc = swt[s] * rsqrtf(tot * (1.f / HD) + 1e-8f);
const float4* row = reinterpret_cast<const float4*>(fsm + j * 16384) + tid;
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float4 q = row[256 * k];
acc4[k].x += sc * q.x; acc4[k].y += sc * q.y; acc4[k].z += sc * q.z; acc4[k].w += sc * q.w;
}
}
#pragma unroll
for (int k = 0; k < 4; ++k)
reinterpret_cast<uint2*>(out + (size_t)t * HD)[tid + 256 * k] =
make_uint2(bf16x2_rn(acc4[k].x * pwn4[k].x, acc4[k].y * pwn4[k].y), bf16x2_rn(acc4[k].z * pwn4[k].z, acc4[k].w * pwn4[k].w));
#else
#pragma unroll 1
for (int mm = lm, j = 0; mm; mm &= mm - 1, ++j) {
const int s = __ffs(mm) - 1;
mbar_wait(smem_u32(&fbar[j]), 0);
const float4* row = reinterpret_cast<const float4*>(fsm + j * 16384) + tid * 4;
float4 q[4];
#pragma unroll
for (int k = 0; k < 4; ++k) q[k] = row[(k + rot) & 3];
#if FTMA == 1
float4 c[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float4 a = rot4sel(q[i], q[(i + 2) & 3], (rot & 2) != 0);
const float4 b = rot4sel(q[(i + 3) & 3], q[(i + 1) & 3], (rot & 2) != 0);
c[i] = rot4sel(a, b, (rot & 1) != 0);
}
const float vv[16] = {c[0].x, c[0].y, c[0].z, c[0].w, c[1].x, c[1].y, c[1].z, c[1].w,
c[2].x, c[2].y, c[2].z, c[2].w, c[3].x, c[3].y, c[3].z, c[3].w};
float a = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) {
const float xi = vv[i] * pw1[i];
a += xi * xi;
}
#else
float a = 0.f;
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float x0 = q[k].x * pwr[k].x, x1 = q[k].y * pwr[k].y, x2 = q[k].z * pwr[k].z, x3 = q[k].w * pwr[k].w;
a += x0 * x0; a += x1 * x1; a += x2 * x2; a += x3 * x3;
}
#endif
#pragma unroll
for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
if (lane == 0) red[warp][s] = a;
}
__syncthreads();
float4 accr[4];
#pragma unroll
for (int k = 0; k < 4; ++k) accr[k] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int mm = lm, j = 0; mm; mm &= mm - 1, ++j) {
const int s = __ffs(mm) - 1;
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 8; ++w) tot += red[w][s];
const float sc = swt[s] * rsqrtf(tot * (1.f / HD) + 1e-8f);
const float4* row = reinterpret_cast<const float4*>(fsm + j * 16384) + tid * 4;
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float4 q = row[(k + rot) & 3];
accr[k].x += sc * (q.x * pwr[k].x);
accr[k].y += sc * (q.y * pwr[k].y);
accr[k].z += sc * (q.z * pwr[k].z);
accr[k].w += sc * (q.w * pwr[k].w);
}
}
float acc[16];
{
float4 c[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float4 a = rot4sel(accr[i], accr[(i + 2) & 3], (rot & 2) != 0);
const float4 b = rot4sel(accr[(i + 3) & 3], accr[(i + 1) & 3], (rot & 2) != 0);
c[i] = rot4sel(a, b, (rot & 1) != 0);
}
#pragma unroll
for (int i = 0; i < 4; ++i) { acc[4 * i] = c[i].x; acc[4 * i + 1] = c[i].y; acc[4 * i + 2] = c[i].z; acc[4 * i + 3] = c[i].w; }
}
uint32_t o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) o[i] = bf16x2_rn(acc[2 * i], acc[2 * i + 1]);
uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * HD + tid * 16);
op[0] = make_uint4(o[0], o[1], o[2], o[3]);
op[1] = make_uint4(o[4], o[5], o[6], o[7]);
#endif
#else
int pos[8];
#pragma unroll
#if FPOS
for (int s = 0; s < 8; ++s) pos[s] = fpos[s];
#else
for (int s = 0; s < 8; ++s) pos[s] = __ldcg(posg + t * 8 + s);
#endif
float v[8][16];
#pragma unroll
for (int s = 0; s < 8; ++s) {
if (pos[s] >= 0) {
const float4* yp = reinterpret_cast<const float4*>(ybuf + (size_t)pos[s] * HD + tid * 16);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float4 q = __ldcg(yp + i);
v[s][4 * i] = q.x;
v[s][4 * i + 1] = q.y;
v[s][4 * i + 2] = q.z;
v[s][4 * i + 3] = q.w;
}
} else {
#pragma unroll
for (int i = 0; i < 16; ++i) v[s][i] = 0.f;
}
}
float ss[8];
#pragma unroll
for (int s = 0; s < 8; ++s) {
float a = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) {
v[s][i] *= pw1[i];
a += v[s][i] * v[s][i];
}
#pragma unroll
for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
ss[s] = a;
}
if (lane < 8) {
float mine = ss[0];
#pragma unroll
for (int s = 1; s < 8; ++s) mine = lane == s ? ss[s] : mine;
red[warp][lane] = mine;
}
__syncthreads();
float acc[16];
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
for (int s = 0; s < 8; ++s) {
if (pos[s] >= 0) {
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 8; ++w) tot += red[w][s];
const float sc = wt[s] * rsqrtf(tot * (1.f / HD) + 1e-8f);
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] += sc * v[s][i];
}
}
uint32_t o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) o[i] = bf16x2_rn(acc[2 * i], acc[2 * i + 1]);
uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * HD + tid * 16);
op[0] = make_uint4(o[0], o[1], o[2], o[3]);
op[1] = make_uint4(o[4], o[5], o[6], o[7]);
#endif
if (t == 0)
for (int i = tid; i < ncnt; i += 256) cnt[i] = 0;
}
#ifndef CLP
#define CLP 8
#endif
#ifndef LS_PARAM
#define LS_PARAM int ls
#endif
#ifndef LSDEV
#define LSDEV 0
#endif
#ifndef FTRIG
#define FTRIG 0
#endif
#ifndef M8DLY
#define M8DLY(s)
#endif
DI uint32_t cl_rank() {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return r;
}
DI void cl_sync() {
asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
extern "C" __global__ void __cluster_dims__(CLP, 1, 1) __launch_bounds__(HD / CLP / 4)
m8_finalize_c(const float* ybuf, const float* __restrict__ tw, const uint16_t* __restrict__ pw,
uint16_t* __restrict__ out, int* cnt, int ncnt, int pdl, const int* ids, LS_PARAM, int R) {
#if LSDEV
const int ls = __ldg(lsp);
#endif
constexpr int W = HD / CLP;
constexpr int NTH = W / 4;
constexpr int NW = NTH / 32;
const int b = blockIdx.x, t = b / CLP;
const uint32_t rk = cl_rank();
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
__shared__ int fcnt[32], fbase[32], fpos[8];
__shared__ float wred[8][NW];
__shared__ float part[8];
__shared__ float allp[8][CLP];
const int col = (int)rk * W + tid * 4;
float pw4[4];
{
const uint2 a = __ldcg(reinterpret_cast<const uint2*>(pw + col));
pw4[0] = 1.f + __uint_as_float(a.x << 16);
pw4[1] = 1.f + __uint_as_float(a.x & 0xffff0000u);
pw4[2] = 1.f + __uint_as_float(a.y << 16);
pw4[3] = 1.f + __uint_as_float(a.y & 0xffff0000u);
}
float wt[8];
#pragma unroll
for (int s = 0; s < 8; ++s) wt[s] = __ldcg(tw + t * 8 + s);
{
if (tid < 32) fcnt[tid] = 0;
__syncthreads();
for (int r = tid; r < R; r += NTH) {
const int e = __ldcg(ids + r) - ls;
if (e >= 0 && e < 32) atomicAdd(&fcnt[e], 1);
}
__syncthreads();
if (warp == 0) {
const int c = fcnt[lane];
int rank = 0;
for (int j = 0; j < 32; ++j) {
const int cj = __shfl_sync(0xffffffffu, c, j);
rank += (cj > c) || (cj == c && j < lane);
}
int base = 0;
for (int j = 0; j < 32; ++j) {
const int cj = __shfl_sync(0xffffffffu, c, j), rj = __shfl_sync(0xffffffffu, rank, j);
base += rj < rank ? ((cj + 7) & ~7) : 0;
}
fbase[lane] = base;
}
__syncthreads();
for (int sr = warp; sr < 8; sr += NW) {
const int r = t * 8 + sr;
const int e = __ldcg(ids + r) - ls;
if (e >= 0 && e < 32) {
int before = 0;
for (int c0 = 0; c0 < r; c0 += 32) {
const int rr = c0 + lane;
const int er = rr < r ? __ldcg(ids + rr) - ls : -1;
before += __popc(__ballot_sync(0xffffffffu, er == e));
}
if (lane == 0) fpos[sr] = fbase[e] + before;
} else if (lane == 0) {
fpos[sr] = -1;
}
}
__syncthreads();
}
if (pdl) pdl_wait();
#if FTRIG
if (pdl) pdl_trigger();
#endif
M8DLY(3);
int pos[8];
#pragma unroll
for (int s = 0; s < 8; ++s) pos[s] = fpos[s];
float4 v[8];
#pragma unroll
for (int s = 0; s < 8; ++s) {
v[s] = make_float4(0.f, 0.f, 0.f, 0.f);
if (pos[s] >= 0) v[s] = __ldcg(reinterpret_cast<const float4*>(ybuf + (size_t)pos[s] * HD + col));
}
#pragma unroll
for (int s = 0; s < 8; ++s) {
v[s].x *= pw4[0];
v[s].y *= pw4[1];
v[s].z *= pw4[2];
v[s].w *= pw4[3];
float a = v[s].x * v[s].x;
a += v[s].y * v[s].y;
a += v[s].z * v[s].z;
a += v[s].w * v[s].w;
#pragma unroll
for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
if (lane == 0) wred[s][warp] = a;
}
__syncthreads();
if (tid < 8) {
float p = 0.f;
#pragma unroll
for (int w = 0; w < NW; ++w) p += wred[tid][w];
part[tid] = p;
}
__syncthreads();
M8DLY(4);
if (tid < 8 * CLP) {
const int ss = tid / CLP, rr = tid - ss * CLP;
uint32_t ra;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(&allp[ss][rk])), "r"((uint32_t)rr));
asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(ra), "f"(part[ss]) : "memory");
}
cl_sync();
float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int s = 0; s < 8; ++s) {
if (pos[s] >= 0) {
float tot = 0.f;
#pragma unroll
for (int r = 0; r < CLP; ++r) tot += allp[s][r];
const float sc = wt[s] * rsqrtf(tot * (1.f / HD) + 1e-8f);
acc[0] += sc * v[s].x;
acc[1] += sc * v[s].y;
acc[2] += sc * v[s].z;
acc[3] += sc * v[s].w;
}
}
*reinterpret_cast<uint2*>(out + (size_t)t * HD + col) = make_uint2(bf16x2_rn(acc[0], acc[1]), bf16x2_rn(acc[2], acc[3]));
if (b == 0)
for (int i = tid; i < ncnt; i += NTH) cnt[i] = 0;
}
'''


def _mk2_sub8(src, a, b):
 assert src.count(a) == 1, ("m8 anchor", a[:80])
 return src.replace(a, b)
_m8__CUDA_SRC = _mk2_sub8(_m8__CUDA_SRC, "#ifndef PDLW\n#define PDLW 0\n#endif\n",
        "#ifndef PDLW\n#define PDLW 0\n#endif\n#ifndef PDLWL\n#define PDLWL 0   // MK2: late PDL wait (activation producer only)\n#endif\n")
_m8__CUDA_SRC = _mk2_sub8(_m8__CUDA_SRC, "#if PDLW\npdl_wait();\n#endif\nif (tid == 0) {\nTL(0);",
        "#if PDLW\nif (!prew) pdl_wait();\nelse m8_prew_gate(pflag, pgen, pstat);   // M8X S2: pre-wait prologue\n#endif\nif (tid == 0) {\nTL(0);")
_m8__CUDA_SRC = _mk2_sub8(_m8__CUDA_SRC, "const int t = __ldg(ids + i) - ls;",
        "const int t = __ldcg(ids + i) - ls;   // M8X S2: .cg (published by topk; read before the wait when prew)")
_m8__CUDA_SRC = _mk2_sub8(_m8__CUDA_SRC, "if (warp == NCW + 1) {\nint rv = -1;",
        "if (warp == NCW + 1) {\n#if PDLW\nif (prew) pdl_wait();   // M8X S2: x only after the wait\n#endif\nint rv = -1;")

def _m8_inc_dir():
 for p in site.getsitepackages():
  d = os.path.join(p, "nvidia", "cu13", "include")
  if os.path.exists(os.path.join(d, "cuda_bf16.h")):
   return d
 import nvidia
 return os.path.join(list(nvidia.__path__)[0], "cu13", "include")
def _m8__ok(res, what):
 err = res[0] if isinstance(res, tuple) else res
 if int(err) != 0:
  raise RuntimeError(f"{what} failed: {err}")
 if isinstance(res, tuple):
  return res[1] if len(res) == 2 else res[1:]
 return None
_m8__CACHE = {}
class _m8_Module:
    def __init__(self, cubin, names, log, tag):
        torch.cuda.init()
        torch.empty(1, device="cuda")
        self.cubin, self.log, self.tag = cubin, log, tag
        self.mod = _m8__ok(cu.cuModuleLoadData(cubin), "cuModuleLoadData")
        self.fns = {n: _m8__ok(cu.cuModuleGetFunction(self.mod, n.encode()), f"cuModuleGetFunction({n})") for n in names}
        self._smem = {}
    def regs(self, name):
        return _m8__ok(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fns[name]), "attr")
    def set_smem(self, name, nbytes):
        if nbytes > self._smem.get(name, 48 * 1024 - 1):
            _m8__ok(cu.cuFuncSetAttribute(self.fns[name],
                                      cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, nbytes),
                "cuFuncSetAttribute")
            self._smem[name] = nbytes
    def occupancy(self, name, block, smem):
        self.set_smem(name, smem)
        return _m8__ok(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(self.fns[name], block, smem), "occupancy")
    @staticmethod
    def pack(args):
        holders = []
        for a in args:
            if isinstance(a, torch.Tensor):
                holders.append(ctypes.c_uint64(a.data_ptr()))
            elif isinstance(a, bool):
                holders.append(ctypes.c_int32(int(a)))
            elif isinstance(a, int):
                holders.append(ctypes.c_int32(a))
            elif isinstance(a, float):
                holders.append(ctypes.c_float(a))
            else:
                holders.append(a)
        ptrs = (ctypes.c_void_p * len(holders))(*[ctypes.addressof(h) for h in holders])
        return holders, ptrs
    def launch(self, name, grid, block, smem, args, pdl=False):
        fn = self.fns[name]
        self.set_smem(name, smem)
        holders, ptrs = self.pack(args)
        stream = torch.cuda.current_stream().cuda_stream
        g = tuple(grid) + (1,) * (3 - len(grid))
        b = tuple(block) + (1,) * (3 - len(block))
        if not pdl:
            _m8__ok(cu.cuLaunchKernel(fn, g[0], g[1], g[2], b[0], b[1], b[2], smem, stream, ctypes.addressof(ptrs), 0),
                "cuLaunchKernel")
            return
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = g
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = b
        cfg.sharedMemBytes = smem
        cfg.hStream = stream
        at = cu.CUlaunchAttribute()
        at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [at]
        cfg.numAttrs = 1
        _m8__ok(cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(ptrs), 0), "cuLaunchKernelEx")
def _m8_build(src, names, tag="k", opts=(), defines=None):
 defines = defines or {}
 hdr = "".join(f"#define {k} {v}\n" for k, v in sorted(defines.items()))
 full = hdr + src
 key = hashlib.sha1((full + "|".join(opts) + "|".join(names)).encode()).hexdigest()
 if key in _m8__CACHE:
  return _m8__CACHE[key]
 prog = _m8__ok(nvrtc.nvrtcCreateProgram(full.encode(), f"{tag}.cu".encode(), 0, [], []), "nvrtcCreateProgram")
 base = [b"--gpu-architecture=sm_90a", b"-default-device", b"-std=c++17", b"-I" + _m8_inc_dir().encode(),
   b"-lineinfo", b"--ptxas-options=-v"]
 allo = base + [o.encode() for o in opts]
 res = nvrtc.nvrtcCompileProgram(prog, len(allo), allo)
 n = _m8__ok(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
 log = bytearray(n)
 nvrtc.nvrtcGetProgramLog(prog, log)
 log = log.decode(errors="replace").rstrip("\x00 \n")
 if int(res[0]) != 0:
  raise RuntimeError(f"nvrtc compile failed ({tag}):\n{log[-8000:]}")
 sz = _m8__ok(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
 cub = b" " * sz
 _m8__ok(nvrtc.nvrtcGetCUBIN(prog, cub), "get cubin")
 if os.environ.get("M8_DUMP"):
  d = os.path.join(HERE, "build")
  os.makedirs(d, exist_ok=True)
  with open(os.path.join(d, f"{tag}.cubin"), "wb") as f:
   f.write(cub)
  with open(os.path.join(d, f"{tag}.log"), "w") as f:
   f.write(log)
 m = _m8_Module(cub, names, log, tag)
 _m8__CACHE[key] = m
 return m
_m8_D = 4096
_m8_NE = 32
_m8_NKS = 32
_m8_ATOM = 1152
_m8_BSMAX = 512
_m8_PMAX = _m8_BSMAX * 8
_m8_PMAXP = _m8_PMAX + 256
_m8_SMEM_MAX = 227 * 1024
_m8__POS = [(6, 15), (0, 14), (9, 13), (3, 12)]
_m8_LAYOUTS = tuple(int(v) for v in os.environ.get("M8_LAYOUTS", "256").split(","))
_m8_DECR = int(os.environ.get("M8_DECR", "1"))
_m8__TGT = [[15, 8, 7, 6], [31, 24, 23, 22]]
_m8__G3 = [1, 0, 4, 3]
def _m8__pos_r(j, l, f):
 if j == 0:
  return _m8__TGT[l][f]
 if j == 1:
  return (_m8__TGT[l][f] + 6) % 32
 if j == 2:
  return (_m8__TGT[l][f] + 3) % 32
 return _m8__G3[f] + 16 * l
def _m8_kernel_src():
 return _m8__CUDA_SRC
def _m8__lane(*a, **k):
 raise RuntimeError('trimmed')
def _m8_w13_perm(device):
 R = torch.arange(2 * _m8_D, device=device)
 G, i = R // 16, R % 16
 return torch.where(i < 8, 8 * G + i, _m8_D + 8 * G + (i - 8))
def _m8__maps(device):
 lane = torch.arange(32, device=device)
 g, c = lane // 4, lane % 4
 rows = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
 cols = torch.stack([2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c + 8, 2 * c + 9, 2 * c + 8, 2 * c + 9], 1)
 return rows, cols
def _m8_encode_expert(packed, sf, blk=256, decr=None):
 DECR_ = _m8_DECR if decr is None else decr
 n = packed.shape[0]
 ng = n // 16
 dev = packed.device
 p = packed.to(torch.int32)
 codes = torch.stack((p & 0xF, p >> 4), -1).reshape(n, _m8_D)
 cg = codes.view(ng, 16, _m8_NKS, 128).permute(0, 2, 1, 3)
 rows, cols = _m8__maps(dev)
 f = torch.arange(8, device=dev)
 rr = rows[:, None, :].expand(32, 8, 8)
 cc = cols[:, None, :] + 16 * f[None, :, None]
 if DECR_ == 2:
  lo = cc & 63
  cc = (cc & 64) | (lo & 1) | (((lo >> 3) & 1) << 1) | (((lo >> 4) & 3) << 2) | (((lo >> 1) & 3) << 4)
 sel = cg[:, :, rr, cc].to(torch.int64)
 word = torch.zeros(sel.shape[:-1], dtype=torch.int64, device=dev)
 if DECR_:
  for j in range(4):
   for l in range(2):
    cde = sel[..., 2 * j + l]
    for f in range(4):
     word |= ((cde >> (3 - f)) & 1) << _m8__pos_r(j, l, f)
 else:
  for j in range(4):
   word |= _m8__lane(sel[..., 2 * j], j) | (_m8__lane(sel[..., 2 * j + 1], j) << 16)
 word = word.view(ng, _m8_NKS, 32, 2, 4).permute(0, 1, 3, 2, 4).contiguous()
 cbytes = torch.stack([(word >> (8 * i)) & 0xFF for i in range(4)], -1).to(torch.uint8).view(ng, _m8_NKS, 1024)
 sb = sf.view(torch.uint8).view(ng, 16, _m8_NKS, 8).permute(0, 2, 1, 3)
 g = torch.arange(8, device=dev)
 pp = torch.arange(4, device=dev)
 b0 = sb[:, :, g[:, None], (2 * pp)[None, :]]
 b1 = sb[:, :, (g + 8)[:, None], (2 * pp)[None, :]]
 b2 = sb[:, :, g[:, None], (2 * pp + 1)[None, :]]
 b3 = sb[:, :, (g + 8)[:, None], (2 * pp + 1)[None, :]]
 if DECR_ == 2:
  lane = torch.arange(32, device=dev)
  gl, cl = lane // 4, lane % 4
  sa0 = sb[:, :, gl, cl].to(torch.int32)
  sb0 = sb[:, :, gl, cl + 4].to(torch.int32)
  sa1 = sb[:, :, gl + 8, cl].to(torch.int32)
  sb1 = sb[:, :, gl + 8, cl + 4].to(torch.int32)
  h0 = (sa0 << 4) | (sb0 >> 4) | ((sb0 & 15) << 12)
  h1 = (sa1 << 4) | (sb1 >> 4) | ((sb1 & 15) << 12)
  sbytes = torch.stack([h0 & 0xFF, h0 >> 8, h1 & 0xFF, h1 >> 8], -1).to(torch.uint8).contiguous().view(ng, _m8_NKS, 128)
 elif DECR_:
  h0 = (b0.to(torch.int32) << 4) | (b2.to(torch.int32) >> 4) | ((b2.to(torch.int32) & 15) << 12)
  h1 = (b1.to(torch.int32) << 4) | (b3.to(torch.int32) >> 4) | ((b3.to(torch.int32) & 15) << 12)
  sbytes = torch.stack([h0 & 0xFF, h0 >> 8, h1 & 0xFF, h1 >> 8], -1).to(torch.uint8).contiguous().view(ng, _m8_NKS, 128)
 else:
  sbytes = torch.stack([b0, b1, b2, b3], -1).contiguous().view(ng, _m8_NKS, 128)
 atom = torch.cat([cbytes, sbytes], -1)
 rg = blk // 16
 return atom.view(ng // rg, rg, _m8_NKS, _m8_ATOM).permute(0, 2, 1, 3).contiguous()
def _m8_encode_expert_c5(*a, **k):
 raise RuntimeError('trimmed')
def _m8_scales_ok(sf):
 b = sf.view(torch.uint8).to(torch.int32)
 return bool(((((b >> 3) & 0xF) != 0) & ((b & 0x80) == 0) & (b != 0x7F)).all())
def _m8_prepare_tensors(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
 dev = w13.device
 assert _m8_scales_ok(w13_sf[:_m8_NE]) and _m8_scales_ok(w2_sf[:_m8_NE]), "non-normal e4m3 block scale: M8 decode assumes normal"
 perm = _m8_w13_perm(dev)
 lay = {}
 for rows in _m8_LAYOUTS:
  t13 = torch.empty(_m8_NE, 2 * _m8_D // rows, _m8_NKS, rows // 16, _m8_ATOM, dtype=torch.uint8, device=dev)
  t2 = torch.empty(_m8_NE, _m8_D // rows, _m8_NKS, rows // 16, _m8_ATOM, dtype=torch.uint8, device=dev)
  for e in range(_m8_NE):
   t13[e] = _m8_encode_expert(w13[e][perm].contiguous(), w13_sf[e][perm].contiguous(), rows)
   t2[e] = _m8_encode_expert(w2[e].contiguous(), w2_sf[e].contiguous(), rows)
  lay[rows] = (t13, t2)
 fmt = torch.ones(_m8_NE * (2 * _m8_D // 256) + _m8_NE * (_m8_D // 256), dtype=torch.int32, device=dev)
 c5f = torch.ones(2 * 32, dtype=torch.float32, device=dev)
 if _m8_DEC2 and _m8_C5_ON:
  rb1, rb2 = 2 * _m8_D // 256, _m8_D // 256
  t13 = torch.empty(_m8_NE, rb1, _m8_NKS // 2, 2 * 16 * _m8_ATOM, dtype=torch.uint8, device=dev)
  t2 = torch.empty(_m8_NE, rb2, _m8_NKS // 2, 2 * 16 * _m8_ATOM, dtype=torch.uint8, device=dev)
  for e in range(_m8_NE):
   t13[e], f1, k1 = _m8_encode_expert_c5(w13[e][perm].contiguous(), w13_sf[e][perm].contiguous(), 256)
   t2[e], f2, k2 = _m8_encode_expert_c5(w2[e].contiguous(), w2_sf[e].contiguous(), 256)
   fmt[e * rb1:(e + 1) * rb1] = f1
   fmt[_m8_NE * rb1 + e * rb2:_m8_NE * rb1 + (e + 1) * rb2] = f2
   c5f[e] = 2.0 ** k1
   c5f[32 + e] = 2.0 ** k2
  lay["d2c5"] = (t13, t2)
 if _m8_DEC2:
  t13 = torch.empty(_m8_NE, 2 * _m8_D // 256, _m8_NKS, 16, _m8_ATOM, dtype=torch.uint8, device=dev)
  t2 = torch.empty(_m8_NE, _m8_D // 256, _m8_NKS, 16, _m8_ATOM, dtype=torch.uint8, device=dev)
  for e in range(_m8_NE):
   t13[e] = _m8_encode_expert(w13[e][perm].contiguous(), w13_sf[e][perm].contiguous(), 256, decr=2)
   t2[e] = _m8_encode_expert(w2[e].contiguous(), w2_sf[e].contiguous(), 256, decr=2)
  lay["d2"] = (t13, t2)
 st = {
  "w13": lay[_m8_LAYOUTS[0]][0], "w2": lay[_m8_LAYOUTS[0]][1], "lay": lay,
  "gs13": w13_gs[:_m8_NE].float().contiguous(), "gs2": w2_gs[:_m8_NE].float().contiguous(),
  "pw": post_norm_w.contiguous(), "fmt": fmt, "c5f": c5f,
  "inter": torch.zeros(_m8_PMAXP, _m8_D, dtype=torch.bfloat16, device=dev),
  "h": torch.zeros(_m8_PMAXP, 2 * _m8_D, dtype=torch.float32, device=dev),
  "y": torch.zeros(_m8_PMAXP, _m8_D, dtype=torch.float32, device=dev),
  "posg": torch.full((_m8_PMAX,), -1, dtype=torch.int32, device=dev),
  "tl": torch.zeros(1024 * 16 + 1024 * 32, dtype=torch.int64, device=dev),
  "mods": {},
  "nsm": torch.cuda.get_device_properties(dev).multi_processor_count,
 }
 return st
def _m8_cfg_for(bs):
 env = os.environ.get("M8_CFG")
 if bs <= 4:
  c = [1, 4, 2, 16, 256, 4, 2, 2]
 elif bs <= 8:
  c = [2, 4, 16, 16, 256, 16, 4, 2]
 elif bs <= 40:
  c = [2, 4, 16, 16, 256, 16, 8, 2]
 else:
  c = [8, 6, 32, 8, 256, 64, 8, 1]
 if env:
  c = [int(v) for v in env.split(",")] + c[len(env.split(",")):]
 maxr = 64 if bs <= 8 else 128 if bs <= 16 else 320 if bs <= 40 else _m8_PMAX
 return tuple(c[:7]) + (maxr, c[7] if len(c) > 7 else 1)
def _m8_smem_bytes(ntmax, nst, maxr, kc=32, rows=256, htok=8, ka=None, c5=False):
 ntok = ntmax * 8
 ka = ka or (256 // rows)
 kstg = 128 * ka
 nks = 32 // ka
 stage = ((rows // 16) * ka * 1152 + ntok * (2 * kstg + 16) + (htok * (8 * kstg + 16) if kc < nks else 0) + 127) // 128 * 128
 maxv = 32 + maxr // ntok
 sm = 3 * 32 * 4 + 16 + maxv * 4 + 2 * maxv * 2 + (maxr + 256) * 2 + nst * 4 + 8 * 4 + 4 * nst * 8 + 16 * 8 + 16 * 4
 if c5:
  sm += 64 * 4 + 32 * (8192 // rows + 4096 // rows) + 16
  sm += 16 * 32 * 16 + 16
 return nst * stage + sm + 512, maxv
_m8_TL = int(os.environ.get("M8_TL", "0"))
_m8_DEC2 = int(os.environ.get("M8X_DEC2", "1"))
_m8_C5_ON = int(os.environ.get("M8X_C5", "0"))
_m8_GATEC = int(os.environ.get("M8_GATEC", "0"))
_m8_L2M = int(os.environ.get("M8_L2M", "0"))
_m8_EVF_OVR = os.environ.get("M8_EVF")
_m8_FTMA_ON = int(os.environ.get("M8_FTMA", "3"))
_CL_M8 = 48
_CL_M8_STATES = {48: {(128, 1): (('-maxrregcount=96', '--ptxas-options=--fast-compile'), {}), (320, 0): (('-maxrregcount=96', '--ptxas-options=--fast-compile'), {}), (64, 1): (('-maxrregcount=96', '--ptxas-options=--fast-compile'), {})}}
_CL_M8_NAMES = {48: 'mrr96+fastc', 54: 'mrr72+fastc+dlcm'}
def _m8_get_mod(st, bs, mode=None, c5=False, d7=0, rstd=0):
 mode = int(os.environ.get("M8_MODE", "1")) if mode is None else mode
 if rstd and bs <= 4:
  bs = 5
 ntmax, nst, kc, cw, rows, htok, kc2, maxr, kax = _m8_cfg_for(bs)
 decr = 2 if (_m8_DEC2 and 4 < bs <= 40 and rows == 256 and kc == 32 // kax) else _m8_DECR
 c5 = bool(c5) and decr == 2
 if _CL_M8 and _CL_M8 not in _CL_M8_STATES:
  raise RuntimeError(f"m8: _CL_M8={_CL_M8} not in {sorted(_CL_M8_STATES)}")
 _cl = _CL_M8_STATES[_CL_M8].get((maxr, rstd)) if _CL_M8 else None
 key = (ntmax, nst, kc, cw, rows, htok, kc2, maxr, mode, _m8_TL, _m8_GATEC, decr, _m8_L2M, _m8_EVF_OVR, kax, c5, d7, _m8_FTMA_ON, rstd) + ((("cl", _CL_M8),) if _cl else ())
 if key not in st["mods"]:
  sm, maxv = _m8_smem_bytes(ntmax, nst, maxr, kc, rows, htok, kax, c5)
  sm += 256 * rstd
  assert sm <= _m8_SMEM_MAX, (key, sm)
  mod = _m8_build(_m8_kernel_src(), ["m8_moe", "m8_finalize", "m8_finalize_c"], tag=f"m8_{ntmax}_{nst}_{kc}_{cw}_{rows}_{mode}_{d7}",
       defines={"NTMAX": ntmax, "NSTAGE": nst, "MODE": mode, "MAXR": maxr, "KC": kc, "CW": cw,
          "ROWS": rows, "HTOK": htok, "KC2": kc2, "CLP": 8 if maxr <= 128 else 4, "M8_TL": _m8_TL, "GATEC": _m8_GATEC, "DECR": decr,
          "PREBMAX": 1 if cw >= 16 else 2, "KAX": kax,
          "LSDEV": d7, "PDLW": d7 and _m8__D7_PDL, "FTRIG": d7 and _m8__D7_FTRIG,
          "PDLWL": int(d7 and _m8__D7_PDL and _MOEPRE8),
          "SBUF": int(os.environ.get("M8X_SBUF", "1" if cw >= 16 else "0")),
          "MERGEB": int(os.environ.get("M8X_MERGEB", "1")),
          "C5": int(c5), "FTMA": _m8_FTMA_ON, **({"RSTD": 1} if rstd else {}),
          **({"L2M": 1} if _m8_L2M else {}), **({"EVF": int(_m8_EVF_OVR)} if _m8_EVF_OVR is not None else {}), **(_cl[1] if _cl else {})},
       opts=_cl[0] if _cl else ())
  occ = mod.occupancy("m8_moe", (cw + 3) * 32, sm)
  assert occ >= 1, f"m8_moe does not fit: {key} smem {sm}"
  ncnt = 3 + maxv * (8192 // rows)
  cnt = torch.zeros(ncnt + 1, dtype=torch.int32, device=st["w13"].device)
  st["mods"][key] = (mod, sm, cnt, ncnt, maxv, kc, cw, rows if decr != 2 else ("d2c5" if c5 else "d2"))
 return st["mods"][key]
_m8_TUNE_CANDIDATES = {}
_m8__D7_PDL = int(os.environ.get("D7_M8_PDL", "1"))
_m8__D7_FTRIG = int(os.environ.get("D7_M8_FTRIG", "1"))
_m8__D7_CFIN = int(os.environ.get("D7_M8_CFIN", "0"))
_DL_FINTRIGE = os.environ.get("D7_FINTRIGE", "1") == "1"
_m8_NULL = ctypes.c_uint64(0)
_m8_PSTAT = None
def _m8_prew_args(prew, pflag, pgen):
 if not prew:
  return [0, _m8_NULL, _m8_NULL, _m8_NULL]
 assert pflag is not None and pgen is not None, "M8X S2: prew needs the topk publication counter and m8's generation"
 return [1, pflag, pgen, _m8_PSTAT if _m8_PSTAT is not None else _m8_NULL]
def _t8e_m8_copy(st8):
 c = dict(st8)
 for k in ("inter", "h", "y", "tl"):
  c[k] = torch.zeros_like(st8[k])
 c["posg"] = torch.full_like(st8["posg"], -1)
 c["mods"] = {}
 for k in ("pflag", "pgen", "pdone"):
  c[k] = torch.zeros(1, dtype=torch.int32, device=st8["posg"].device)
 return c
def _pbuf_mk1t8(st):
 out = []
 for var, s8 in (("ship", st.get("m8")), ("t8e", st.get("m8_t8e"))):
  if s8 is None:
   continue
  for node, maxr in (("m8@8", 64), ("m8@16", 128)):
   out += [(node, var, k, s8[k].data_ptr()) for k in ("inter", "h", "y", "posg", "tl", "pflag", "pgen", "pdone")]
   out += [(node, var, f"cnt{(key[7], key[18])}{key[19:]}", v[2].data_ptr()) for key, v in s8["mods"].items() if key[7] == maxr]
  out += [(node, var, k, s8[k].data_ptr()) for node in ("topk@8", "topk@16") for k in ("pflag", "pdone")]
 return out
def _m8_d7_run(st, x, ids, w, ls_dev, ssq=None, prew=0, pflag=None, pgen=None):
 cfg = None
 bs = x.shape[0]
 assert bs <= _m8_BSMAX
 c5 = cfg == "c5" or (cfg is None and _m8_C5_ON)
 mod, sm, cnt, ncnt, maxv, kc, cw, lkey = _m8_get_mod(st, bs, None, c5, d7=1, rstd=int(ssq is not None))
 rows = 256 if lkey in ("d2", "d2c5") else lkey
 g = st["nsm"]
 out = torch.empty(bs, _m8_D, dtype=torch.bfloat16, device=x.device)
 w13t, w2t = st["lay"][lkey]
 mod.launch("m8_moe", (g,), ((cw + 3) * 32,), sm,
      [w13t, w2t, st["gs13"], st["gs2"], x, ids, bs, ls_dev, st["inter"], st["h"],
    st["y"], cnt, cnt[2:], st["posg"], st["tl"], st["fmt"], st["c5f"]] + ([ssq] if ssq is not None else [])
      + _m8_prew_args(prew, pflag, pgen), pdl=bool(_m8__D7_PDL))
 if _m8__D7_CFIN and bs <= 40 and not prew:
  clp = 8 if bs <= 16 else 4
  mod.launch("m8_finalize_c", (bs * clp,), (_m8_D // clp // 4,), 0,
       [st["y"], w, st["pw"], out, cnt, ncnt, 1, ids, ls_dev, bs * 8], pdl=True)
 else:
  mod.launch("m8_finalize", (bs,), (256,), (8 * 16384 + 64) if _m8_FTMA_ON else 0, [st["y"], st["h"], st["posg"], w, st["pw"], out, cnt, ncnt, 1,
              0, ids, ls_dev, bs * 8, int(_DL_FINTRIGE and 16 <= bs <= 32),
              pgen if prew else _m8_NULL, pflag if prew else _m8_NULL,
              cnt[ncnt:] if prew else _m8_NULL], pdl=True)
 return out
def m8_d7_run(st, x, ids, w, ls_dev, ssq=None, prew=0, pflag=None, pgen=None):
 return _m8_d7_run(st, x, ids, w, ls_dev, ssq, prew, pflag, pgen)
M10_D = 4096
M10_NE = 32
M10_TK = 128
M10_WB = 18432
M10_ROWS_MAX = 512 * 8 + 64
M10_ROWS_T = 512 * 8 + 16 * 128 + 128
M10_SMS = torch.cuda.get_device_properties(0).multi_processor_count
M10_MIN_BS = 34
M10_NS = (8, 16, 24, 32, 40, 48, 56, 64, 72, 80)
M10_DEFINES = {"KS2": 4, "MSN": 16, "BTILE": 1, "KRDY": 1, "PUB": 0, "KSS": 2, "KSN": 4, "YZ": 3, "MSL": 1,
      "ALLARR": 1, "KSNRT": 1, "KSSN": 56, "PUBH": 1, "PUBRB": 2, "C112F": 7, "PUBRBB": 1}
M10_KSPLIT_MAX_BS = 512
M10_RING = 200 * 1024
M10_KERNEL_SRC = ('// M10 device helpers (raw PTX; sm_90a). Base: m8/m8dev.h (mbarrier, TMA bulk, loads, atomics, PDL, mma.sync)\n\n// + wgmma helpers (fence / commit / wait, SW128 K-major smem descriptors, setmaxnreg).\n\n#pragma once\ntypedef unsigned char uint8_t;\ntypedef unsigned short uint16_t;\ntypedef unsigned int uint32_t;\ntypedef int int32_t;\ntypedef unsigned long long uint64_t;\ntypedef long long int64_t;\n\n#define DI __device__ __forceinline__\n\nDI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n\n// ---------------- mbarrier ----------------\nDI void mbar_init(uint32_t bar, uint32_t count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");\n}\nDI void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }\nDI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");\n}\nDI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }\nDI bool mbar_try(uint32_t bar, uint32_t parity) {\n  uint32_t done;\n  asm volatile(\n      "{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n      : "=r"(done)\n      : "r"(bar), "r"(parity)\n      : "memory");\n  return done;\n}\nDI void mbar_wait(uint32_t bar, uint32_t parity) {\n  while (!mbar_try(bar, parity)) {\n  }\n}\nDI void cpasync_mbar_arrive_noinc(uint32_t bar) {\n  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");\n}\nDI void cp_async16(uint32_t dst, const void* src) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");\n}\nDI void cp_async16_zfill(uint32_t dst, const void* src, uint32_t srcbytes) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(srcbytes) : "memory");\n}\n\n// ---------------- TMA 1D bulk copy global -> shared (completes tx bytes on an mbarrier) ----------------\nDI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),\n               "l"(src), "r"(bytes), "r"(bar)\n               : "memory");\n}\nDI void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {\n  asm volatile(\n      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(\n          dst),\n      "l"(src), "r"(bytes), "r"(bar), "l"(pol)\n      : "memory");\n}\nDI uint64_t policy_evict_first() {\n  uint64_t p;\n  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));\n  return p;\n}\nDI uint64_t policy_evict_last() {\n  uint64_t p;\n  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));\n  return p;\n}\nDI void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n\n\nDI uint4 ldg128(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"\n               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)\n               : "l"(p));\n  return v;\n}\nDI uint4 lds128(uint32_t a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));\n  return v;\n}\nDI uint2 lds64(uint32_t a) {\n  uint2 v;\n  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));\n  return v;\n}\nDI uint32_t lds32(uint32_t a) {\n  uint32_t v;\n  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));\n  return v;\n}\nDI void sts128(uint32_t a, uint4 v) {\n  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");\n}\nDI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"\n               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)\n               : "r"(addr));\n}\nDI void fence_acqrel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }\nDI int ld_acquire(const int* p) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\nDI int ld_relaxed(const int* p) {\n  int v;\n  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\nDI void red_release_add(int* p, int v) {\n  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");\n}\nDI int atom_add_relaxed(int* p, int v) {\n  int old;\n  asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");\n  return old;\n}\nDI int atom_acqrel_add(int* p, int v) {\n  int old;\n  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");\n  return old;\n}\nDI void red_add_f32(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory"); }\nDI void red_add_v2f32(float* p, float a, float b) {\n  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory");\n}\nDI void nanosleep(uint32_t ns) { asm volatile("nanosleep.u32 %0;" ::"r"(ns)); }\n\n\nDI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }\nDI void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }\n\n// ---------------- named barriers / setmaxnreg ----------------\nDI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }\nDI void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }\ntemplate <int R> DI void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(R)); }\ntemplate <int R> DI void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(R)); }\n\n\nDI void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {\n  asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n\n\nDI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\nDI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> DI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }\n\nDI uint64_t desc_sw128(uint32_t saddr) {\n  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);\n}\n\n\n\nDI void m9_place_r(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {\n  asm("{\\n .reg .b32 v, t, p, g;\\n"\n      " and.b32 %0, %4, 0x81C081C0;\\n"\n      " shf.r.wrap.b32 v, %4, %4, 6;\\n"\n      " and.b32 %1, v, 0x81C081C0;\\n"\n      " shl.b32 t, v, 3;\\n"\n      " and.b32 %2, t, 0x81C081C0;\\n"\n      " and.b32 p, %4, 0x001B001B;\\n"\n      " mul.lo.u32 g, p, 0x4108;\\n"\n      " and.b32 %3, g, 0x81C081C0;\\n}"\n      : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)\n      : "r"(q));\n}\n\nDI uint32_t m9_scale_pair(uint32_t sw, int which) {\n  uint32_t sp;\n  if (which)\n    asm("{\\n .reg .b32 x;\\n prmt.b32 x, %1, %1, 0x2301;\\n lop3.b32 %0, x, 0x0FF00FF0, 0x58005800, 0xEA;\\n}"\n        : "=r"(sp)\n        : "r"(sw));\n  else\n    asm("lop3.b32 %0, %1, 0x0FF00FF0, 0x58005800, 0xEA;" : "=r"(sp) : "r"(sw));\n  return sp;\n}\n\nDI void m9_apply_scale(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t sp) {\n  asm("{\\n .reg .b16 h0, h1;\\n .reg .b32 s0, s8;\\n mov.b32 {h0, h1}, %4;\\n mov.b32 s0, {h0, h0};\\n mov.b32 s8, {h1, h1};\\n"\n      " mul.rn.bf16x2 %0, %0, s0;\\n mul.rn.bf16x2 %1, %1, s8;\\n mul.rn.bf16x2 %2, %2, s0;\\n mul.rn.bf16x2 %3, %3, s8;\\n}"\n      : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n      : "r"(sp));\n}\nDI void m9_decode(uint32_t q, uint32_t sp, uint32_t (&a)[4]) {\n  m9_place_r(q, a[0], a[1], a[2], a[3]);\n  m9_apply_scale(a[0], a[1], a[2], a[3], sp);\n}\nDI uint32_t comp4(const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }\n\n//@@WGMMA@@\n',
      '\n\n\n\n\n\n//   chunk = (expert, first slot, ntok <= 128): experts hottest first, t > 128 split into 128-token chunks.\n//   One unit = all tokens of its chunk (N = pad8(ntok) <= 128) x full K (32 stages of 128 k): every weight is\n//   decoded ONCE per chunk.  K2 producers wait (acquire) until all 32 K1 units of their chunk are done.\n\n\n//   copy of a pre-tiled blob) + B tile (N tokens x 128 k bf16, two 64-k SW128 halves via 8-row TMA boxes).\n//   Stages live in a variable-size byte ring (RING bytes) with SD descriptor slots (full / empty mbarriers).\n\n\n//   double-buffered A, fence -> wgmma -> commit -> wait_group(1) -> decode(kb+1); stage s is released after\n\n//   MODE 0 = Gate-A skeleton (consumers only wait/touch/release; epilogue stores zeros), MODE 1 = full.\n#include "m10dev_gen.h"\n\nstruct __align__(64) TmapT {\n  unsigned long long v[16];\n};\n\n#define NCW 16\n#define NCT 512\n#define NTH 640\n#ifndef CREG\n#define CREG 112\n#endif\n#ifndef PREG\n#define PREG 32\n#endif\n#define SD 16\n#define WB 18432\n#define CB 16384\n#define NKC 32\n#ifndef RING\n#define RING (200 * 1024)\n#endif\n#ifndef MODE\n#define MODE 1\n#endif\n#ifndef LMODE\n#define LMODE 0      // 1: every unit streams expert 0 / row block 0 (L2-resident) -> consumer-bound timing (Gate C)\n                     // 2: each CTA streams its own row block (blockIdx & 31) of expert 0: L2-resident, no hot slices\n#endif\n#ifndef KS2\n#define KS2 1        // K2 split-K: K2 units cover 32/KS2 stages, partials red.add into y (zeroed by the K1 units)\n#endif\n#define NK2 (NKC / KS2)\n#ifndef MSN\n#define MSN 16\n#endif\n#ifndef BTILE\n#define BTILE 0\n#endif\n#ifndef KRDY\n#define KRDY 0\n#endif\n#ifndef PUB\n#define PUB 0        // 1 (BTILE + KRDY, KS2 1): K1 publishes its inter tile MK1-style: smem staging -> bulk store ->\n#endif               //    wait_group 0 -> RELAXED red.or (a gpu-scope release waits for the SM\'s in-flight TMA loads)\n#ifndef PUBH\n#define PUBH 0       // 1 (BTILE + KRDY, PUB 0): K1 inter tiles are staged in smem by the consumers (no bar.sync) and\n#endif               //    published by an idle producer-group warp: st.global copy -> __syncwarp -> fence.acq_rel.gpu ->\n                     //    red.or (the proven "st + release" recipe; the release\'s wait for in-flight TMA loads is off the\n                     //    consumer path). PUB\'s bulk store + wait_group + relaxed red is not a safe cross-SM publication.\n#if PUBH && (PUB || !BTILE || !KRDY)\n#error PUBH needs BTILE, KRDY and PUB 0\n#endif\n#ifndef PUBRB\n#define PUBRB 0      // PUBH helper variant: no gpu fence; the helper re-reads the stored tile with ld.relaxed.gpu (L2) until it\n#endif               // matches the staged copy, then a relaxed red.or (A5\'s read-back confirmation; no wait for TMA loads)\n                     // 1: one helper warp, serial per-chunk polls (v6: up to 40 sequential L2 round trips per lane at N=80)\n                     // 2: the 3 idle producer-group warps (96 lanes), read-back loads issued PUBRBB per lane at a time\n#ifndef PUBRBB\n#define PUBRBB 2\n#endif\n#ifndef PUBH_NOHELPER\n#define PUBH_NOHELPER 0\n#endif\n#ifndef PUBH_NOWAIT\n#define PUBH_NOWAIT 0\n#endif\n#ifndef PUBH_BAR\n#define PUBH_BAR 0\n#endif\n#ifndef PUBH_NOARRIVE\n#define PUBH_NOARRIVE 0\n#endif\n#ifndef PUBH_NOEXIT\n#define PUBH_NOEXIT 0\n#endif\n#ifndef PUBH_NOINIT\n#define PUBH_NOINIT 0\n#endif\n#ifndef PUBH_LATEW\n#define PUBH_LATEW 1 // PUBH: wait for the free staging tile right before epi_k1 (not at the K1 unit start: the helper\'s\n#endif\n#ifndef PUBH_ALLW\n#define PUBH_ALLW 1  // PUBH unit-info words stored by every consumer thread: a thread-0-only smem store in the consumer\n#endif\n#ifndef PUBH_NOPINFO\n#define PUBH_NOPINFO 0\n#endif\n#ifndef KSN\n#define KSN 0        // > 0: K2 split-K (KS2 parts, fp32 red.add into y) only for the LAST KSN chunks of the claim order\n#endif\n#ifndef YZ\n#define YZ 0\n#endif\n#if PUB && (!BTILE || !KRDY || (KS2 != 1 && !YZ))\n#error PUB needs BTILE, KRDY and (KS2 == 1 or YZ: the relaxed K1 publication does not order K1\'s y zeroing)\n#endif\n#define STG_BYTES (96 * 256)\n#ifndef RTE\n#define RTE 0        // 1: routing (counting sort, chunk table, x gather into tiles) and END (grid barrier + distributed\n#endif\n#if RTE && (!BTILE || KS2 != 1)\n#error RTE needs BTILE and KS2 == 1\n#endif\n#define MAXR 64      // RTE: routes per CTA (8 x tokens; bs <= 8 * grid)\n#ifndef GPROBE\n#define GPROBE 0\n#endif\n#ifndef PGB\n#define PGB 1        // RTE: grid barrier after the prologue: no CTA streams weights while others still gather x rows\n#endif               //      (early streams slowed the late gathers + their fences to 15-20 us)\n#ifndef M10_CH\n#define M10_CH 96\n#endif\n#define NE 32\n#define TBL_OFF (RING + 2048 + STG_BYTES)\n#ifndef KSS\n#define KSS 1        // 128-k stages per ring slot (2: one 36 KB weight copy + one 2-stage B copy per slot; half the\n#endif               //    producer bookkeeping and consumer barrier/descriptor work per weight)\n#if (KSS != 1 || KSS4) && ((KSS != 1 && KSS != 2) || !BTILE || (NK2 % 4) || BPROBE)\n#error KSS 2 needs BTILE and an even split-K stage count\n#endif\n#ifndef KSSN\n#define KSSN 48\n#endif\n#ifndef KSS4\n#define KSS4 0       // 1: mma.sync units (N <= MSN) use 4-stage slots (they release a slot before waiting for the next)\n#endif\n#define KS_OF(n) ((KSS4 && (n) <= MSN) ? 4 : ((KSS == 2 && (n) <= KSSN) ? 2 : 1))\ntemplate <int V> struct ICst { static constexpr int value = V; };\n#ifndef BFRAG2\n#define BFRAG2 0\n#endif\n#ifndef WGD\n#define WGD 0\n#endif\n#ifndef ACC2\n#define ACC2 0\n#endif\n#ifndef ACC2N\n#define ACC2N 8\n#endif\n#ifndef WGQ\n#define WGQ 1\n#endif\n#ifndef WGQN\n#define WGQN 48\n#endif\n#ifndef KSNRT\n#define KSNRT 0      // 1: the number of split tail chunks comes from Params.ksn at run time (host: by batch size; 0 = none)\n#endif\n#ifndef ALLARR\n#define ALLARR 0     // 1: every consumer lane arrives on the empty barriers (count 32 x NCW): no lane test / __syncwarp\n#endif\n#ifndef C112F\n#define C112F 7      // C112 (RADICAL C112, A4 E514): mma.sync ring-slot releases only after an instruction depending on every load\n\n\n                     // (default), 1 = after the slot\'s last HMMAs, 0 = old early release (UNSAFE: arrive with LDS / LDSM in flight)\n#endif\n#define C112S (RING + 1600)   // C112F: per-consumer-warp scratch words [16] for the release dependency store (never read)\n#ifndef MSL\n#define MSL 0        // 1: lean mma.sync slot loop (2-stage slots, fixed stage register roles, per-slot barrier work only)\n#endif\n#ifndef PROT\n#define PROT 0       // 1: the producer role rotates over the 4 producer warps (one per SMSP) unit by unit: ring state is\n#endif               //    handed over in smem + a turn mbarrier, so no SMSP carries all of the producer\'s issue/ALU load\n#ifndef ZZ\n#define ZZ 0\n#endif\n                     //    (bandwidth-bound) units run concurrently instead of in separate phases\n#ifndef WDRAIN\n#define WDRAIN 0     // 1 (RS-wgmma path): drain the wgmma pipeline (wait 0) at the end of each slot and release it there.\n#endif\n#if WDRAIN\n#error WDRAIN: the next-slot wait precedes the release (needs the wait moved after kb 7); do not use\n#endif\n#ifndef WGG\n#define WGG 1\n#endif\n#ifndef WPROBE\n#define WPROBE 0\n#endif\n#ifndef PBURN\n#define PBURN 0\n#endif\n#ifndef BPROBE\n#define BPROBE 0\n#endif\n#ifndef DONEREL\n#define DONEREL 0    // K1 done publication: 0 fence.acq_rel + red.release (waits for the SM\'s in-flight TMA loads),\n#endif               // 1 relaxed red.add, no fence (TIMING PROBE ONLY: K2 may read stale inter)\n#ifndef TL\n#define TL 0\n#endif\n#define TL_MAX 64\n\nstruct Params {\n  const uint8_t* w13;\n  const uint8_t* w2;\n  const float* gs13;\n  const float* gs2;\n  uint16_t* inter;\n  float* y;\n  const int4* chunks;   // [nchunks] (e, slot0, ntok, 0), hottest first\n  const int* nchunks;\n  int* ctr;\n  int* done;\n  long long* tl;\n  const uint16_t* xt;   // BTILE: x tiles   [chunk][kc][half][n_c rows][64] bf16, 16-B chunks swizzled by (row & 7)\n  uint16_t* it;\n  const int* ids;\n  const uint16_t* x;\n  const float* w;\n  const uint16_t* pw;\n  uint16_t* out;\n  int* gbar;            // RTE: [64] grid barrier arrive ([0]) / exit ([32]) counters, reset by the last CTA out\n  int* ccnt;\n  int R, bs, local_start;\n  int ksn;              // KSNRT: K2 split-K for the last ksn chunks with ntok <= MSN (0: none)\n};\n#ifndef CHKSM\n#define CHKSM 1      // RTE 0 (DL E598, A4): the chunk table is copied into smem right after the PDL wait (128 entries, one parallel\n\n                     // (ZZ 0). 0 = the d7v10 path (CHK = p.chunks[c] from global memory, serial setup loop)\n#endif\n#if RTE\nDI const int4* sch() {\n  extern __shared__ __align__(1024) uint8_t sm[];\n  return reinterpret_cast<const int4*>(sm + TBL_OFF);\n}\n#define CHK(c) (sch()[c])\n#elif CHKSM\nconstexpr int m10_ncls_h[17] = {M10_NCLS};\nconstexpr int m10_nmax() {\n  int m = 0;\n  for (int k = 0; k < 17; ++k) m = m10_ncls_h[k] > m ? m10_ncls_h[k] : m;\n  return m;\n}\n#define CHT_OFF (RING + 2048 + m10_nmax() * 256)\nstatic_assert((PUB || PUBH) && m10_nmax() * 256 + 128 * 16 <= STG_BYTES, "CHKSM: no room for the chunk table in the staging tile");\nDI const int4* cht() {\n  extern __shared__ __align__(1024) uint8_t sm[];\n  return reinterpret_cast<const int4*>(sm + CHT_OFF);\n}\n#define CHK(c) (cht()[c])\n#else\n#define CHK(c) (p.chunks[c])\n#endif\nDI long long gtime() {\n  long long t;\n  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n  return t;\n}\n\n__constant__ int c_ncls[17] = {M10_NCLS};\n\nstruct __align__(16) Desc {\n  int off, unit, n, kc;\n};\n\nDI void tma_load_2d(uint32_t dst, const TmapT* map, int c0, int c1, uint32_t bar) {\n  asm volatile(\n      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(\n          dst),\n      "l"(map), "r"(c0), "r"(c1), "r"(bar)\n      : "memory");\n}\nDI void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }\nDI void red_or_release(int* p, int v) { asm volatile("red.release.gpu.global.or.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }\nDI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {\n  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");\n}\nDI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }\nDI void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }\nDI void st_relaxed_i(int* p, int v) { asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }\nDI void red_or_relaxed(int* p, int v) { asm volatile("red.relaxed.gpu.global.or.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }\nDI int kperm64(int j) { return (j & ~0x36) | ((j >> 3) & 0x6) | ((j & 0x6) << 3); }\nDI uint16_t f2bf(float f) {\n  uint16_t r;\n  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));\n  return r;\n}\n\n\nDI uint4 ld_relaxed_gpu_v4(const uint4* a) {\n  uint4 v;\n  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a)\n               : "memory");\n  return v;\n}\n// PUBH helper warp: publishes each K1 inter tile staged by the consumers (st.global copy + gpu release + red.or;\n// PUBRB: st.global copy + read-back confirmation at L2 + relaxed red.or)\nDI void publisher(const Params& p, const uint16_t* stg, uint64_t* pubb, const int* pinfo, int lane) {\n  uint32_t par = 0;\n  for (;;) {\n    mbar_wait(smem_u32(pubb), par);\n    par ^= 1;\n    const int c = pinfo[0];\n    if (c < 0) break;\n    const int rb = pinfo[1], n = pinfo[2];\n    const uint4* src = reinterpret_cast<const uint4*>(stg);\n    uint4* dst = reinterpret_cast<uint4*>(p.it + (size_t)128 * (32 * CHK(c).w + rb * n));\n    for (int k = lane; k < n * 16; k += 32) dst[k] = src[k];\n    if (PUBRB) {\n      for (int k = lane; k < n * 16; k += 32) {\n        const uint4 want = src[k];\n        for (;;) {\n          const uint4 got = ld_relaxed_gpu_v4(dst + k);\n          if (got.x == want.x && got.y == want.y && got.z == want.z && got.w == want.w) break;\n          nanosleep(16);\n        }\n      }\n    }\n    __syncwarp();\n    if (lane == 0) {\n      if (PUBRB) {\n        red_or_relaxed(p.done + c, 1 << rb);\n      } else {\n        fence_acqrel_gpu();                         // the warp\'s stores (ordered by the warp barrier) -> gpu scope\n        red_or_release(p.done + c, 1 << rb);\n      }\n      mbar_arrive(smem_u32(pubb + 1));\n    }\n    __syncwarp();\n  }\n}\n// PUBRB 2: 3 helper warps (hw 0..2, 96 lanes): copy staged tile -> st.global.v4, then read it back from L2 in batches\n// (4 loads in flight per lane), re-polling mismatches; a named barrier over the 96 threads, then one relaxed red.or\nDI void publisher3(const Params& p, const uint16_t* stg, uint64_t* pubb, const int* pinfo, int hw, int lane) {\n  const int hl = hw * 32 + lane;\n  uint32_t par = 0;\n  for (;;) {\n    mbar_wait(smem_u32(pubb), par);\n    par ^= 1;\n    const int c = pinfo[0];\n    if (c < 0) break;\n    const int rb = pinfo[1], n = pinfo[2];\n    const uint4* src = reinterpret_cast<const uint4*>(stg);\n    uint4* dst = reinterpret_cast<uint4*>(p.it + (size_t)128 * (32 * CHK(c).w + rb * n));\n    const int nch = n * 16;\n    for (int k = hl; k < nch; k += 96) dst[k] = src[k];\n    for (int k0 = hl; k0 < nch; k0 += PUBRBB * 96) {\n      uint4 g[PUBRBB];\n#pragma unroll\n      for (int b = 0; b < PUBRBB; ++b)\n        if (k0 + b * 96 < nch) g[b] = ld_relaxed_gpu_v4(dst + k0 + b * 96);\n#pragma unroll\n      for (int b = 0; b < PUBRBB; ++b) {\n        const int k = k0 + b * 96;\n        if (k < nch) {\n          const uint4 want = src[k];\n          while (g[b].x != want.x || g[b].y != want.y || g[b].z != want.z || g[b].w != want.w) {\n            nanosleep(16);\n            g[b] = ld_relaxed_gpu_v4(dst + k);\n          }\n        }\n      }\n    }\n    bar_sync(3, 96);                                // every helper lane saw all its chunks at L2\n    if (hl == 0) {\n      red_or_relaxed(p.done + c, 1 << rb);\n      mbar_arrive(smem_u32(pubb + 1));\n    }\n  }\n}\nDI void producer(const Params& p, const TmapT* tx, const TmapT* ti, uint32_t ring, Desc* desc, uint64_t* full,\n                 uint64_t* empty, int* szs, const int* k2off, int nunits, int nc, uint64_t* turn = nullptr,\n                 int* pst = nullptr, int pw = 0, int u_first = -1) {\n  int head = 0, used = 0, i = 0, tail = 0, nprod = -1;\n  uint32_t tpar = 0;\n#if RTE && !PGB\n  int xrdy_c = -1;\n#endif\n  long long pw_cyc = 0, p_t0 = clock64();\n  const uint64_t pol_w = policy_evict_first();\n  for (;;) {\n#if PROT\n    mbar_wait(smem_u32(&turn[pw]), tpar);\n    tpar ^= 1;\n    if (pst[4]) {\n      mbar_arrive(smem_u32(&turn[(pw + 1) & 3]));\n      return;\n    }\n    head = pst[0]; used = pst[1]; i = pst[2]; tail = pst[3];\n#endif\n    const int u = u_first >= 0 ? u_first : atomicAdd(p.ctr, 1);\n    u_first = -1;\n    if (u >= nunits) break;\n    ++nprod;\n    int phase, c, rb, kp = 0, split = 0;\n    const uint8_t* k1ord = reinterpret_cast<const uint8_t*>(k2off + 130);\n    if (u < 32 * nc) {\n      phase = 0; c = ZZ ? (int)k1ord[u >> 5] : (u >> 5); rb = u & 31;\n    } else {\n      // K2 units in chunk (ZZ: k2 order) order; chunks with ntok <= MSN are split in KS2 k-parts (red.add), others whole\n      const int v = u - 32 * nc;\n      phase = 1;\n      int j = 0;\n      while (j + 1 < nc && k2off[j + 1] <= v) ++j;\n      const int r = v - k2off[j];\n      split = (KS2 > 1) && (k2off[j + 1] - k2off[j] > 16);\n      c = ZZ ? (int)k1ord[128 + j] : j;\n      if (split) { rb = r / KS2; kp = r - rb * KS2; } else { rb = r; }\n    }\n    const int4 ch = CHK(c);\n    const int n = c_ncls[(ch.z + 7) >> 3];\n    const int ks = KS_OF(n);\n    const int sz = ks * (WB + n * 256);         // one ring slot = ks 128-k stages\n    const uint8_t* wsrc = phase ? p.w2 + (size_t)((ch.x * 16 + rb) * NKC) * WB\n                                : p.w13 + (size_t)((ch.x * 32 + rb) * NKC) * WB;\n    if (LMODE == 1) wsrc = p.w13;\n    if (LMODE == 2) wsrc = p.w13 + (size_t)((blockIdx.x & 31) * NKC) * WB;\n    const TmapT* tm = phase ? ti : tx;\n    const int ucode = (phase << 30) | (split << 29) | (kp << 26) | (c << 8) | rb;\n    const int kc0 = split ? kp * NK2 : 0, kc1 = split ? kc0 + NK2 : NKC;\n#if KRDY\n    int kmask = 0;\n    if (TL && phase && nprod < TL_MAX) p.tl[((size_t)blockIdx.x * TL_MAX + nprod) * 4 + 3] = 0;\n#endif\n    for (int kc = kc0; kc < kc1; kc += ks) {\n      const bool wrap = head + sz > RING;\n      const int need = (wrap ? RING - head : 0) + sz;\n      const long long pw0 = TL ? clock64() : 0;\n      while (used + need > RING || i - tail >= SD) {\n        const int dt = tail % SD;\n        mbar_wait(smem_u32(&empty[dt]), (tail / SD) & 1);\n        used -= szs[dt];\n        ++tail;\n      }\n      if (TL) pw_cyc += clock64() - pw0;\n      if (wrap) head = 0;\n      const int d = i % SD;\n      szs[d] = need;\n      used += need;\n      desc[d] = Desc{head, ucode, n, kc};\n      const uint32_t fb = smem_u32(&full[d]);\n      mbar_expect_tx(fb, BPROBE == 1 ? WB : sz);\n      bulk_g2s_hint(ring + head, wsrc + (size_t)kc * WB, ks * WB, fb, pol_w);\n#if KRDY\n      if (phase) {\n        // K2 stage kc reads the inter tile written by K1 unit (c, kc): wait for its bit (relaxed polls, one acquire)\n        const int need_bits = ((1 << ks) - 1) << kc;\n        if ((kmask & need_bits) != need_bits) {\n          const long long tw0 = TL ? gtime() : 0;\n          do {\n            kmask = ld_relaxed(p.done + c);\n            if ((kmask & need_bits) != need_bits) nanosleep(32);\n          } while ((kmask & need_bits) != need_bits);\n          kmask = ld_acquire(p.done + c);\n          fence_proxy_async_global();\n          if (TL && nprod < TL_MAX) p.tl[((size_t)blockIdx.x * TL_MAX + nprod) * 4 + 3] += gtime() - tw0;\n        }\n      }\n#else\n      if (phase && kc == kc0) {\n\n\n        const long long tw0 = TL ? gtime() : 0;\n        while (ld_acquire(p.done + c) < 32) nanosleep(64);\n        fence_proxy_async_global();\n        if (TL && nprod < TL_MAX) p.tl[((size_t)blockIdx.x * TL_MAX + nprod) * 4 + 3] = gtime() - tw0;\n      }\n#endif\n      const uint32_t bt = ring + head + ks * WB;\n#if RTE && !PGB\n      if (!phase && kc == kc0 && c != xrdy_c) {\n        // K1: the chunk\'s x rows are gathered by the CTAs owning their tokens (prologue) -> wait for all ntok\n        while (ld_relaxed(p.ccnt + c) < ch.z) nanosleep(32);\n        (void)ld_acquire(p.ccnt + c);\n        fence_proxy_async_global();\n        xrdy_c = c;\n      }\n#endif\n      if (BTILE) {\n        const uint16_t* bsrc = (phase ? (const uint16_t*)p.it : p.xt) + (size_t)128 * (32 * ch.w + kc * n);\n        bulk_g2s(bt, bsrc, ks * n * 256, fb);\n      } else if (BPROBE != 1) {\n        for (int h = 0; h < 2; ++h)\n          for (int r = 0; r < n; r += 8) tma_load_2d(bt + h * n * 128 + r * 128, tm, kc * 128 + h * 64, ch.y + r, fb);\n      }\n      if (PBURN) {\n        uint32_t b0 = head, b1 = i, b2 = kc, b3 = used;\n#pragma unroll 1\n        for (int j = 0; j < PBURN; ++j)\n          asm volatile("add.u32 %0, %0, %4;\\n xor.b32 %1, %1, %4;\\n add.u32 %2, %2, %4;\\n xor.b32 %3, %3, %4;"\n                       : "+r"(b0), "+r"(b1), "+r"(b2), "+r"(b3) : "r"(j));\n        if ((b0 ^ b1 ^ b2 ^ b3) == 0x9e3779b9u) p.ctr[1] = 1;\n      }\n      head += sz;\n      ++i;\n    }\n#if PROT\n    pst[0] = head; pst[1] = used; pst[2] = i; pst[3] = tail;\n    mbar_arrive(smem_u32(&turn[(pw + 1) & 3]));     // release: the next warp sees the state written above\n#endif\n  }\n  while (i - tail >= SD) {\n    const int dt = tail % SD;\n    mbar_wait(smem_u32(&empty[dt]), (tail / SD) & 1);\n    ++tail;\n  }\n  desc[i % SD] = Desc{0, -1, 0, 0};\n  mbar_arrive(smem_u32(&full[i % SD]));\n#if PROT\n  pst[4] = 1;\n  mbar_arrive(smem_u32(&turn[(pw + 1) & 3]));\n#endif\n  if (TL && !PROT) {\n    p.tl[((size_t)blockIdx.x * TL_MAX + TL_MAX - 1) * 4 + 0] = pw_cyc;\n    p.tl[((size_t)blockIdx.x * TL_MAX + TL_MAX - 1) * 4 + 1] = clock64() - p_t0;\n  }\n}\n\n\ntemplate <int N>\nDI void epi_k1(const Params& p, const float (&acc)[N / 2], int c, int rb, int wg, int ltid, uint16_t* stg) {\n  const int4 ch = CHK(c);\n  const float alpha = ldexpf(p.gs13[ch.x], 70);\n  const int s = ltid >> 5, g = (ltid & 31) >> 2, cc = ltid & 3;\n  const int j = 128 * rb + 32 * wg + 8 * s + g;\n  const int scol = (j & ~63) | kperm64(j & 63);\n#if BTILE\n\n  const int lc = scol - 128 * rb, hh = lc >> 6, q = (lc & 63) >> 3, e8 = lc & 7;\n#if PUB || PUBH\n  uint16_t* tb = stg + hh * N * 64 + e8;                  // staged in smem (PUB: bulk-stored by thread 0; PUBH: helper)\n#else\n  uint16_t* tb = p.it + (size_t)128 * (32 * ch.w + rb * N) + hh * N * 64 + e8;\n#endif\n#else\n  uint16_t* base = p.inter + (size_t)ch.y * 4096 + scol;\n#endif\n#pragma unroll\n  for (int jb = 0; jb < N / 8; ++jb) {\n    const int t0 = 8 * jb + 2 * cc;\n    const float g0 = acc[4 * jb + 0] * alpha, g1 = acc[4 * jb + 1] * alpha;\n    const float u0 = acc[4 * jb + 2] * alpha, u1 = acc[4 * jb + 3] * alpha;\n    const float h0 = __fdividef(g0, 1.f + __expf(-g0)) * u0;\n    const float h1 = __fdividef(g1, 1.f + __expf(-g1)) * u1;\n#if BTILE\n    if (t0 < ch.z) tb[t0 * 64 + ((q ^ (t0 & 7)) << 3)] = f2bf(h0);\n    if (t0 + 1 < ch.z) tb[(t0 + 1) * 64 + ((q ^ ((t0 + 1) & 7)) << 3)] = f2bf(h1);\n#else\n    if (t0 < ch.z) base[(size_t)t0 * 4096] = f2bf(h0);\n    if (t0 + 1 < ch.z) base[(size_t)(t0 + 1) * 4096] = f2bf(h1);\n#endif\n  }\n}\ntemplate <int N>\nDI void epi_k2(const Params& p, const float (&acc)[N / 2], int c, int rb, int wg, int ltid, int split) {\n  const int4 ch = CHK(c);\n  const float alpha = ldexpf(p.gs2[ch.x], 70);\n  const int s = ltid >> 5, g = (ltid & 31) >> 2, cc = ltid & 3;\n  const int col = 256 * rb + 64 * wg + 16 * s + g;\n  float* base = p.y + (size_t)ch.y * 4096 + col;\n#pragma unroll\n  for (int jb = 0; jb < N / 8; ++jb) {\n    const int t0 = 8 * jb + 2 * cc;\n    if (KS2 == 1 || !split) {\n      if (t0 < ch.z) {\n        base[(size_t)t0 * 4096] = acc[4 * jb + 0] * alpha;\n        base[(size_t)t0 * 4096 + 8] = acc[4 * jb + 2] * alpha;\n      }\n      if (t0 + 1 < ch.z) {\n        base[(size_t)(t0 + 1) * 4096] = acc[4 * jb + 1] * alpha;\n        base[(size_t)(t0 + 1) * 4096 + 8] = acc[4 * jb + 3] * alpha;\n      }\n    } else {\n      if (t0 < ch.z) {\n        red_add_f32(base + (size_t)t0 * 4096, acc[4 * jb + 0] * alpha);\n        red_add_f32(base + (size_t)t0 * 4096 + 8, acc[4 * jb + 2] * alpha);\n      }\n      if (t0 + 1 < ch.z) {\n        red_add_f32(base + (size_t)(t0 + 1) * 4096, acc[4 * jb + 1] * alpha);\n        red_add_f32(base + (size_t)(t0 + 1) * 4096 + 8, acc[4 * jb + 3] * alpha);\n      }\n    }\n  }\n}\n\nDI void empty_arrive(uint32_t a, int lane);\n// C112F: release a ring slot only after an instruction that depends on the slot\'s last HMMAs (d = a sum over one accumulator\n// register per HMMA chain). The st.shared cannot issue before its data operand; the mbarrier.arrive is ordered after the store.\nDI void empty_arrive_dep(uint32_t a, float d, int lane) {\n  extern __shared__ __align__(1024) uint8_t sm[];\n  asm volatile("st.shared.f32 [%0], %1;" ::"r"(smem_u32(sm + C112S + 4 * ((threadIdx.x >> 5) & 15))), "f"(d) : "memory");\n  empty_arrive(a, lane);\n}\n\nDI uint32_t c112_zero() {\n  uint32_t lt, gt;\n  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));\n  asm("mov.u32 %0, %%lanemask_gt;" : "=r"(gt));\n  return lt & gt;\n}\nDI void empty_arrive(uint32_t a, int lane) {   // consumer release of a ring slot (after its last smem reads)\n#if ALLARR\n  (void)lane;\n  mbar_arrive(a);\n#else\n  __syncwarp();\n  if (lane == 0) mbar_arrive(a);\n#endif\n}\n// ------------------------------------------------------------------ consumer: one unit (32 stages) --------------\n__device__ long long g_cw_dummy;\ntemplate <int N, int NST>\nDI void unit_loop(const Params& p, int i0, int ucode, uint32_t ring, const Desc* desc, uint64_t* full,\n                  uint64_t* empty, int wg, int ltid, int lane, long long& g_cw, uint16_t* stg, int nu, int k1n) {\n  float acc[N / 2];\n#pragma unroll\n  for (int q = 0; q < N / 2; ++q) acc[q] = 0.f;\n  const int phase = ucode >> 30, split = (ucode >> 29) & 1, c = (ucode >> 8) & 0x3FFFF, rb = ucode & 0xFF;\n  constexpr int nst = NST;\n  constexpr int KS = KS_OF(N);      // 128-k stages per ring slot for this width\n  if constexpr (MODE == 0) {\n    uint32_t sink = 0;\n    for (int s = 0; s < nst / KS; ++s) {\n      const int d = (i0 + s) % SD;\n      mbar_wait(smem_u32(&full[d]), ((i0 + s) / SD) & 1);\n      const int off = desc[d].off;\n      sink += lds32(ring + off + wg * 4096 + ltid * 16) + lds32(ring + off + KS * WB + ltid * 4);\n      empty_arrive(smem_u32(&empty[d]), lane);\n    }\n    if (sink == 0x9e3779b9u) acc[0] = 1.f;\n  } else if constexpr (N <= MSN && MSL && KS == 2) {\n    // ---- lean mma.sync slot loop: a slot = 2 stages; stage 0 codes in ra, stage 1 codes in rb (fixed roles: no\n\n    constexpr int NT = N / 8;\n    float (&acc4)[NT][4] = *reinterpret_cast<float(*)[NT][4]>(&acc[0]);\n    constexpr bool A2 = ACC2 && N <= ACC2N;\n    float acc4b[A2 ? NT : 1][4];\n#pragma unroll\n    for (int t = 0; t < (A2 ? NT : 1); ++t) acc4b[t][0] = acc4b[t][1] = acc4b[t][2] = acc4b[t][3] = 0.f;\n    const uint32_t cofs = wg * 4096 + ltid * 16, sofs = CB + wg * 512 + ltid * 4;\n    const int lm = lane >> 3, ln = lane & 7;\n    uint32_t lofs[2];\n#pragma unroll\n    for (int j = 0; j < 2; ++j) {\n      const int q = 2 * (2 * j + (lm >> 1)) + (lm & 1);\n      lofs[j] = ln * 128 + ((q ^ ln) << 4);\n    }\n    struct SR { uint4 c0, c1; uint32_t sw; };\n    SR ra, rb;\n    uint32_t off = desc[i0 & (SD - 1)].off;\n    ra.c0 = lds128(ring + off + cofs);\n    ra.c1 = lds128(ring + off + cofs + 2048);\n    ra.sw = lds32(ring + off + sofs);\n    constexpr int nsl = nst / 2;\n#pragma unroll 1\n    for (int j = 0; j < nsl; ++j) {\n      const int gi = i0 + j;\n      uint32_t noff = off;\n#pragma unroll\n      for (int sub = 0; sub < 2; ++sub) {\n        SR& cur = sub ? rb : ra;\n        const uint32_t bb = ring + off + 2 * WB + sub * (N * 256);\n        uint32_t b[NT][8][2];\n#pragma unroll\n        for (int t = 0; t < NT; ++t)\n#pragma unroll\n          for (int jp = 0; jp < 4; ++jp)\n            ldsm_x4(bb + (jp >> 1) * (N * 128) + t * 1024 + lofs[jp & 1], b[t][2 * jp][0], b[t][2 * jp][1],\n                    b[t][2 * jp + 1][0], b[t][2 * jp + 1][1]);\n        if (!C112F && sub == 1) empty_arrive(smem_u32(&empty[gi & (SD - 1)]), lane);   // the slot\'s last smem reads\n        const uint32_t sp0 = m9_scale_pair(cur.sw, 0), sp1 = m9_scale_pair(cur.sw, 1);\n#pragma unroll\n        for (int kb = 0; kb < 8; ++kb) {\n          if (kb == 1) {\n            if (sub == 0) {\n              rb.c0 = lds128(ring + off + WB + cofs);\n              rb.c1 = lds128(ring + off + WB + cofs + 2048);\n              rb.sw = lds32(ring + off + WB + sofs);\n            } else if (j + 1 < nsl) {               // stage 0 of the next slot\n              const int gn = gi + 1;\n              mbar_wait(smem_u32(&full[gn & (SD - 1)]), (gn >> 4) & 1);\n              noff = desc[gn & (SD - 1)].off;\n              ra.c0 = lds128(ring + noff + cofs);\n              ra.c1 = lds128(ring + noff + cofs + 2048);\n              ra.sw = lds32(ring + noff + sofs);\n            }\n          }\n          uint32_t w[4];\n          m9_decode(comp4(kb < 4 ? cur.c0 : cur.c1, kb & 3), kb < 4 ? sp0 : sp1, w);\n#pragma unroll\n          for (int t = 0; t < NT; ++t) {\n            if (A2 && (kb & 1)) mma16816(acc4b[A2 ? t : 0], w[0], w[1], w[2], w[3], b[t][kb][0], b[t][kb][1]);\n            else mma16816(acc4[t], w[0], w[1], w[2], w[3], b[t][kb][0], b[t][kb][1]);\n          }\n#if C112F == 7\n          if (sub == 1 && kb == 6) {\n            uint32_t x = 0u;\n#pragma unroll\n            for (int t = 0; t < NT; ++t) x ^= __float_as_uint(acc4[t][0]) ^ (A2 ? __float_as_uint(acc4b[A2 ? t : 0][0]) : 0u);\n            empty_arrive(smem_u32(&empty[gi & (SD - 1)]) + (x & c112_zero()), lane);\n          }\n#endif\n#if C112F == 4\n          if (sub == 1 && kb == 6) {\n            float d = 0.f;\n#pragma unroll\n            for (int t = 0; t < NT; ++t) d += acc4[t][0] + (A2 ? acc4b[A2 ? t : 0][0] : 0.f);\n            empty_arrive_dep(smem_u32(&empty[gi & (SD - 1)]), d, lane);\n          }\n#endif\n        }\n#if C112F == 1\n        if (sub == 1) {                             // C112F 1: release after the slot\'s last HMMAs (they waited on all its loads)\n          float d = 0.f;\n#pragma unroll\n          for (int t = 0; t < NT; ++t) d += acc4[t][0] + (A2 ? acc4b[A2 ? t : 0][0] : 0.f);\n          empty_arrive_dep(smem_u32(&empty[gi & (SD - 1)]), d, lane);\n        }\n#endif\n      }\n      off = noff;\n    }\n    if constexpr (A2) {\n#pragma unroll\n      for (int t = 0; t < NT; ++t)\n#pragma unroll\n        for (int e = 0; e < 4; ++e) acc4[t][e] += acc4b[t][e];\n    }\n  } else if constexpr (N <= MSN) {\n    // ---- mma.sync path (small N): per warp 16 rows x N tokens, B fragments by ldmatrix from the SW128 tile ----\n\n    constexpr int NT = N / 8;\n    float (&acc4)[NT][4] = *reinterpret_cast<float(*)[NT][4]>(&acc[0]);\n    constexpr bool A2 = ACC2 && N <= ACC2N;\n    float acc4b[A2 ? NT : 1][4];\n#pragma unroll\n    for (int t = 0; t < (A2 ? NT : 1); ++t) acc4b[t][0] = acc4b[t][1] = acc4b[t][2] = acc4b[t][3] = 0.f;\n    const uint32_t cofs = wg * 4096 + ltid * 16, sofs = CB + wg * 512 + ltid * 4;\n    const int lm = lane >> 3, ln = lane & 7;\n    uint32_t lofs[2];\n#pragma unroll\n    for (int j = 0; j < 2; ++j) {\n      const int q = 2 * (2 * j + (lm >> 1)) + (lm & 1);\n      lofs[j] = ln * 128 + ((q ^ ln) << 4);\n    }\n    struct SR { uint4 c0, c1; uint32_t sw, off; };\n    SR ra, rb2;\n    ra.off = desc[i0 & (SD - 1)].off;\n    ra.c0 = lds128(ring + ra.off + cofs);\n    ra.c1 = lds128(ring + ra.off + cofs + 2048);\n    ra.sw = lds32(ring + ra.off + sofs);\n    rb2 = ra;\n    auto stage = [&](SR& cur, SR& nxt, int s, auto subc) {\n      constexpr int sub = decltype(subc)::value;\n      const int gi = i0 + s / KS;\n      const uint32_t bb = ring + cur.off + KS * WB + sub * (N * 256);\n#if BFRAG2\n      uint32_t b[NT][2][2];\n#else\n      uint32_t b[NT][8][2];\n#pragma unroll\n      for (int t = 0; t < NT; ++t)\n#pragma unroll\n        for (int jp = 0; jp < 4; ++jp)\n          ldsm_x4(bb + (jp >> 1) * (N * 128) + t * 1024 + lofs[jp & 1], b[t][2 * jp][0], b[t][2 * jp][1],\n                  b[t][2 * jp + 1][0], b[t][2 * jp + 1][1]);\n      if (!C112F && sub == KS - 1) empty_arrive(smem_u32(&empty[gi & (SD - 1)]), lane);\n#endif\n      const uint32_t sp0 = m9_scale_pair(cur.sw, 0), sp1 = m9_scale_pair(cur.sw, 1);\n#pragma unroll\n      for (int kb = 0; kb < 8; ++kb) {\n        if (kb == 1 && s + 1 < nst) {\n          if (sub < KS - 1) {\n            nxt.off = cur.off;\n            nxt.c0 = lds128(ring + cur.off + (sub + 1) * WB + cofs);\n            nxt.c1 = lds128(ring + cur.off + (sub + 1) * WB + cofs + 2048);\n            nxt.sw = lds32(ring + cur.off + (sub + 1) * WB + sofs);\n          } else {\n            const int gn = gi + 1;\n            const long long cw0 = TL ? clock64() : 0;\n            mbar_wait(smem_u32(&full[gn & (SD - 1)]), (gn >> 4) & 1);\n            if (TL) g_cw += clock64() - cw0;\n            nxt.off = desc[gn & (SD - 1)].off;\n            nxt.c0 = lds128(ring + nxt.off + cofs);\n            nxt.c1 = lds128(ring + nxt.off + cofs + 2048);\n            nxt.sw = lds32(ring + nxt.off + sofs);\n          }\n        }\n#if BFRAG2\n        if ((kb & 1) == 0) {\n          const int jp = kb >> 1;\n#pragma unroll\n          for (int t = 0; t < NT; ++t)\n            ldsm_x4(bb + (jp >> 1) * (N * 128) + t * 1024 + lofs[jp & 1], b[t][0][0], b[t][0][1], b[t][1][0], b[t][1][1]);\n          if (!C112F && jp == 3 && sub == KS - 1) empty_arrive(smem_u32(&empty[gi & (SD - 1)]), lane);  // last smem reads done\n        }\n#endif\n        uint32_t w[4];\n        m9_decode(comp4(kb < 4 ? cur.c0 : cur.c1, kb & 3), kb < 4 ? sp0 : sp1, w);\n#pragma unroll\n        for (int t = 0; t < NT; ++t) {\n#if BFRAG2\n          mma16816(acc4[t], w[0], w[1], w[2], w[3], b[t][kb & 1][0], b[t][kb & 1][1]);\n#else\n          if (A2 && (kb & 1)) mma16816(acc4b[A2 ? t : 0], w[0], w[1], w[2], w[3], b[t][kb][0], b[t][kb][1]);\n          else mma16816(acc4[t], w[0], w[1], w[2], w[3], b[t][kb][0], b[t][kb][1]);\n#endif\n        }\n      }\n#if C112F\n      if (sub == KS - 1) {                          // C112: release after the slot\'s last HMMAs (they waited on all its loads)\n        float d = 0.f;\n#pragma unroll\n        for (int t = 0; t < NT; ++t) d += acc4[t][0] + (A2 ? acc4b[A2 ? t : 0][0] : 0.f);\n        empty_arrive_dep(smem_u32(&empty[gi & (SD - 1)]), d, lane);\n      }\n#endif\n    };\n    if constexpr (KS == 4) {\n      for (int s = 0; s < nst; s += 4) {\n        stage(ra, rb2, s, ICst<0>{});\n        stage(rb2, ra, s + 1, ICst<1>{});\n        stage(ra, rb2, s + 2, ICst<2>{});\n        stage(rb2, ra, s + 3, ICst<3>{});\n      }\n    } else {\n      for (int s = 0; s < nst; s += 2) {\n        stage(ra, rb2, s, ICst<0>{});\n        stage(rb2, ra, s + 1, ICst<KS == 2 ? 1 : 0>{});\n      }\n    }\n    if constexpr (A2) {\n#pragma unroll\n      for (int t = 0; t < NT; ++t)\n#pragma unroll\n        for (int e = 0; e < 4; ++e) acc4[t][e] += acc4b[t][e];\n    }\n  } else if constexpr (WGG == 2) {\n\n    const uint32_t cofs = wg * 4096 + ltid * 16, sofs = CB + wg * 512 + ltid * 4;\n    struct SR { uint4 c0, c1; uint32_t sw, off; };\n    SR ra, rb2;\n    uint32_t a[2][2][4];\n    ra.off = desc[i0 & (SD - 1)].off;\n    ra.c0 = lds128(ring + ra.off + cofs);\n    ra.c1 = lds128(ring + ra.off + cofs + 2048);\n    ra.sw = lds32(ring + ra.off + sofs);\n    rb2 = ra;\n    {\n      const uint32_t sp = m9_scale_pair(ra.sw, 0);\n      m9_decode(ra.c0.x, sp, a[0][0]);\n      m9_decode(ra.c0.y, sp, a[0][1]);\n    }\n    auto stage = [&](SR& cur, SR& nxt, int s, auto subc) {\n      constexpr int sub = decltype(subc)::value;\n      const int gi = i0 + (KS == 2 ? (s >> 1) : s);\n      const uint32_t dlo = (((ring + cur.off + KS * WB + sub * (N * 256)) & 0x3FFFF) >> 4) | 0x10000u;\n      const uint32_t sp0 = m9_scale_pair(cur.sw, 0), sp1 = m9_scale_pair(cur.sw, 1);\n#pragma unroll\n      for (int kp = 0; kp < 4; ++kp) {\n        const int pb = kp & 1;\n        wg_fence();\n        wgmma_rs_lo<N>(acc, a[pb][0][0], a[pb][0][1], a[pb][0][2], a[pb][0][3],\n                       dlo + (kp >> 1) * (N * 8) + (kp & 1) * 4, (s | kp) != 0);\n        wgmma_rs_lo<N>(acc, a[pb][1][0], a[pb][1][1], a[pb][1][2], a[pb][1][3],\n                       dlo + (kp >> 1) * (N * 8) + (kp & 1) * 4 + 2, 1);\n        wg_commit();\n        if (kp == 0 && s + 1 < nst) {\n          if (KS == 2 && sub == 0) {\n            nxt.off = cur.off;\n            nxt.c0 = lds128(ring + cur.off + WB + cofs);\n            nxt.c1 = lds128(ring + cur.off + WB + cofs + 2048);\n            nxt.sw = lds32(ring + cur.off + WB + sofs);\n          } else {\n            const int gn = gi + 1;\n            mbar_wait(smem_u32(&full[gn & (SD - 1)]), (gn >> 4) & 1);\n            nxt.off = desc[gn & (SD - 1)].off;\n            nxt.c0 = lds128(ring + nxt.off + cofs);\n            nxt.c1 = lds128(ring + nxt.off + cofs + 2048);\n            nxt.sw = lds32(ring + nxt.off + sofs);\n          }\n        }\n        wg_wait<1>();\n        if (kp == 0 && s > 0 && sub == 0)\n          empty_arrive(smem_u32(&empty[(gi - 1) & (SD - 1)]), lane);\n        if (kp < 3) {\n          const int k0 = 2 * kp + 2;\n          m9_decode(comp4(k0 < 4 ? cur.c0 : cur.c1, k0 & 3), k0 < 4 ? sp0 : sp1, a[pb ^ 1][0]);\n          m9_decode(comp4(k0 < 4 ? cur.c0 : cur.c1, (k0 + 1) & 3), k0 < 4 ? sp0 : sp1, a[pb ^ 1][1]);\n        } else if (s + 1 < nst) {\n          const uint32_t sp = m9_scale_pair(nxt.sw, 0);\n          m9_decode(nxt.c0.x, sp, a[pb ^ 1][0]);\n          m9_decode(nxt.c0.y, sp, a[pb ^ 1][1]);\n        }\n      }\n    };\n    for (int s = 0; s < nst; s += 2) {\n      stage(ra, rb2, s, ICst<0>{});\n      stage(rb2, ra, s + 1, ICst<KS == 2 ? 1 : 0>{});\n    }\n    wg_wait<0>();\n    empty_arrive(smem_u32(&empty[(i0 + (nst - 1) / KS) & (SD - 1)]), lane);\n  } else {\n\n    const uint32_t cofs = wg * 4096 + ltid * 16, sofs = CB + wg * 512 + ltid * 4;\n    struct SR { uint4 c0, c1; uint32_t sw, off; };\n    SR ra, rb2;\n    constexpr int WQ = (WGQ > 1 && N <= WGQN) ? WGQ : 1;\n    constexpr int NAB = WQ > 1 ? 4 : 2;\n    uint32_t a[NAB][4];\n    uint32_t wsink = 0;\n    ra.off = desc[i0 & (SD - 1)].off;\n    ra.c0 = lds128(ring + ra.off + cofs);\n    ra.c1 = lds128(ring + ra.off + cofs + 2048);\n    ra.sw = lds32(ring + ra.off + sofs);\n    rb2 = ra;\n    m9_decode(ra.c0.x, m9_scale_pair(ra.sw, 0), a[0]);\n    if (WPROBE == 1) m9_decode(ra.c0.y, m9_scale_pair(ra.sw, 1), a[1]);\n    auto stage = [&](SR& cur, SR& nxt, int s, auto subc) {\n      constexpr int sub = decltype(subc)::value;\n      const int gi = i0 + (KS == 2 ? (s >> 1) : s);\n      const uint32_t dlo = (((ring + cur.off + KS * WB + sub * (N * 256)) & 0x3FFFF) >> 4) | 0x10000u;\n      const uint32_t sp0 = m9_scale_pair(cur.sw, 0), sp1 = m9_scale_pair(cur.sw, 1);\n#pragma unroll\n      for (int kb = 0; kb < 8; ++kb) {\n        if (kb == 1 && s + 1 < nst) {\n          if (KS == 2 && sub == 0) {\n            nxt.off = cur.off;\n            nxt.c0 = lds128(ring + cur.off + WB + cofs);\n            nxt.c1 = lds128(ring + cur.off + WB + cofs + 2048);\n            nxt.sw = lds32(ring + cur.off + WB + sofs);\n          } else {\n            const int gn = gi + 1;\n            const long long cw0 = TL ? clock64() : 0;\n            mbar_wait(smem_u32(&full[gn & (SD - 1)]), (gn >> 4) & 1);\n            if (TL) g_cw += clock64() - cw0;\n            nxt.off = desc[gn & (SD - 1)].off;\n            nxt.c0 = lds128(ring + nxt.off + cofs);\n            nxt.c1 = lds128(ring + nxt.off + cofs + 2048);\n            nxt.sw = lds32(ring + nxt.off + sofs);\n          }\n        }\n        wg_fence();\n#if WGD\n        wgmma_rs<N>(acc, a[kb & (NAB - 1)][0], a[kb & (NAB - 1)][1], a[kb & (NAB - 1)][2], a[kb & (NAB - 1)][3],\n                    (0x40000040ull << 32) | (uint32_t)(dlo + (kb >> 2) * (N * 8) + (kb & 3) * 2), (s | kb) != 0);\n#else\n        if (WPROBE == 2) wsink ^= a[kb & (NAB - 1)][0] ^ a[kb & (NAB - 1)][1] ^ a[kb & (NAB - 1)][2] ^ a[kb & (NAB - 1)][3];\n        else\n          wgmma_rs_lo<N>(acc, a[kb & (NAB - 1)][0], a[kb & (NAB - 1)][1], a[kb & (NAB - 1)][2], a[kb & (NAB - 1)][3],\n                         dlo + (kb >> 2) * (N * 8) + (kb & 3) * 2, (s | kb) != 0);\n#endif\n        wg_commit();\n        if (WDRAIN && kb == 7 && sub == KS - 1) {   // the slot\'s last wgmma: drain, then release the slot\n          wg_wait<0>();\n          empty_arrive(smem_u32(&empty[gi & (SD - 1)]), lane);\n        } else {\n          wg_wait<WQ>();\n        }\n        if (!WDRAIN && kb == WQ - 1 && s > 0 && sub == 0)   // the previous slot\'s last wgmma has completed\n          empty_arrive(smem_u32(&empty[(gi - 1) & (SD - 1)]), lane);\n        if (WPROBE == 1) {\n        } else if (kb < 7) {\n          const int nk = kb + 1;\n          m9_decode(comp4(nk < 4 ? cur.c0 : cur.c1, nk & 3), nk < 4 ? sp0 : sp1, a[nk & (NAB - 1)]);\n        } else if (s + 1 < nst) {\n          m9_decode(nxt.c0.x, m9_scale_pair(nxt.sw, 0), a[0]);\n        }\n      }\n    };\n    for (int s = 0; s < nst; s += 2) {\n      stage(ra, rb2, s, ICst<0>{});\n      stage(rb2, ra, s + 1, ICst<KS == 2 ? 1 : 0>{});\n    }\n    wg_wait<0>();\n    if (!WDRAIN) empty_arrive(smem_u32(&empty[(i0 + (nst - 1) / KS) & (SD - 1)]), lane);\n    if (WPROBE == 2 && wsink == 0x9e3779b9u) acc[0] = 1.f;\n  }\n  if (TL && threadIdx.x == 0 && nu < 28) p.tl[((size_t)blockIdx.x * TL_MAX + 32 + nu) * 4 + 0] = gtime();\n  if (phase == 0) {\n#if PUBH && PUBH_LATEW\n    // the staging tile is free once the helper published the previous K1 tile (a whole mainloop ago)\n    mbar_wait(smem_u32(reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(stg) - 128) + 1), (uint32_t)k1n & 1);\n#endif\n    epi_k1<N>(p, acc, c, rb, wg, ltid, stg);       // (PUBH && !PUBH_LATEW: the main loop waited at the unit start)\n#if PUB\n    fence_proxy_async_smem();\n#endif\n    const int4 chz = CHK(c);\n    if (KS2 > 1 && !YZ && chz.z <= MSN) {\n      // zero y[chunk rows][128 rb .. 128 rb + 127] for the K2 split-K red.add (ordered before the done release)\n      const int4 ch = chz;\n      const int tid = threadIdx.x;\n      for (int idx = tid; idx < ch.z * 32; idx += NCT) {\n        float4* q = reinterpret_cast<float4*>(p.y + (size_t)(ch.y + (idx >> 5)) * 4096 + 128 * rb) + (idx & 31);\n        *q = make_float4(0.f, 0.f, 0.f, 0.f);\n      }\n    }\n#if PUBH\n    // (the main loop writes the unit info and arrives on the helper\'s barrier: a store through a pointer derived from\n\n    if (PUBH_BAR) bar_sync(1, NCT);\n#else\n    bar_sync(1, NCT);\n#endif\n    if (!PUBH && threadIdx.x == 0) {\n#if PUB\n      bulk_s2g(p.it + (size_t)128 * (32 * CHK(c).w + rb * N), smem_u32(stg), N * 256);\n      bulk_commit();\n      bulk_wait0();\n      red_or_relaxed(p.done + c, 1 << rb);\n#elif KRDY && DONEREL == 1\n      red_or_relaxed(p.done + c, 1 << rb);\n#elif KRDY\n      fence_acqrel_gpu();\n      red_or_release(p.done + c, 1 << rb);\n#elif DONEREL == 1\n      atom_add_relaxed(p.done + c, 1);\n#else\n      fence_acqrel_gpu();\n      red_release_add(p.done + c, 1);\n#endif\n    }\n  } else {\n    epi_k2<N>(p, acc, c, rb, wg, ltid, split);\n  }\n}\n\n#if RTE\n\n// smem (identical in every CTA); this CTA\'s tokens [t0, t1): slots of their local routes, x rows -> tiles (xt), one\n// count per row into ccnt[chunk]. Runs before the producer starts streaming: the publication fence then has no\n\nDI int rt_local(const Params& p, int r) { return (p.ids[r] - p.local_start + 512) & 255; }\nDI constexpr int kperm_src(int q, int e8) {\n  return (e8 & 1) | (((q >> 1) & 3) << 1) | ((q & 1) << 3) | (((e8 >> 1) & 3) << 4);\n}\nDI uint32_t bf_pick(const uint4 (&v)[8], int src) {\n  const uint4 u = v[src >> 3];\n  const int e = src & 7;\n  const uint32_t w = (e >> 1) == 0 ? u.x : (e >> 1) == 1 ? u.y : (e >> 1) == 2 ? u.z : u.w;\n  return (e & 1) ? (w >> 16) : (w & 0xFFFFu);\n}\nDI void rt_prologue(const Params& p, uint8_t* sm, int tid, int warp, int lane) {\n  int4* s_ch = reinterpret_cast<int4*>(sm + TBL_OFF);\n  int* s_cnt = reinterpret_cast<int*>(sm + TBL_OFF + 2048);\n  int* s_seg = s_cnt + 32;\n  int* s_ce = s_seg + 32;\n  int* s_nc = s_ce + 32;\n  int* s_me = s_nc + 4;\n  int* s_rank = s_me + MAXR;\n  int* s_mslot = s_rank + MAXR;\n  int* s_mch = s_mslot + MAXR;\n  int* s_mrow = s_mch + MAXR;\n  int* s_pre = s_rank;\n  if (tid < 32) { s_cnt[tid] = 0; s_pre[tid] = 0; }\n  const int t0 = (int)(((long long)blockIdx.x * p.bs) / gridDim.x), t1 = (int)(((long long)(blockIdx.x + 1) * p.bs) / gridDim.x);\n  const int r0 = 8 * t0, nmr = 8 * (t1 - t0);\n  if (tid < nmr) { const int e = rt_local(p, r0 + tid); s_me[tid] = e < NE ? e : NE; }\n  __syncthreads();\n  for (int r = tid; r < p.R; r += NTH) {\n    const int e = rt_local(p, r);\n    const bool pre = r < r0;\n    const int key = e < NE ? e + (pre ? 32 : 0) : -1;\n    const unsigned am = __activemask();\n    const unsigned g = __match_any_sync(am, key);          // warp-aggregated smem atomics (one per (expert, pre) group)\n    if (key >= 0 && (lane == __ffs(g) - 1)) {\n      atomicAdd(&s_cnt[e], __popc(g));\n      if (pre) atomicAdd(&s_pre[e], __popc(g));\n    }\n  }\n  __syncthreads();\n  if (TL && tid == 0) p.tl[((size_t)blockIdx.x * TL_MAX + 60) * 4 + 0] = gtime();\n  int myrank = 0;\n  if (tid < nmr) {\n    const int e = s_me[tid];\n    if (e < NE) {\n      myrank = s_pre[e];\n      for (int k = 0; k < tid; ++k) myrank += (s_me[k] == e);\n    }\n  }\n  __syncthreads();\n  if (tid < nmr) s_rank[tid] = myrank;\n  if (warp == 0) {\n    const int cn = s_cnt[lane];\n    int incl = cn;\n#pragma unroll\n    for (int m = 1; m < 32; m <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, m); if (lane >= m) incl += v; }\n    const int seg = incl - cn;\n    const int key = cn > 0 ? cn * 64 + (63 - lane) : 0;\n    const int tiles = (cn + M10_CH - 1) / M10_CH;\n    const int nfull = cn / M10_CH, rem = cn - nfull * M10_CH;\n    const int prow = nfull * M10_CH + c_ncls[(rem + 7) >> 3];\n    int tstart = 0, pstart = 0, ntot = 0;\n#pragma unroll 4\n    for (int j = 0; j < 32; ++j) {\n      const int kj = __shfl_sync(0xffffffffu, key, j), tj = __shfl_sync(0xffffffffu, tiles, j);\n      const int pj = __shfl_sync(0xffffffffu, prow, j);\n      if (kj > key) { tstart += tj; pstart += pj; }\n      ntot += tj;\n    }\n    s_seg[lane] = seg;\n    s_ce[lane] = tstart;\n    for (int g = 0; g < tiles; ++g) s_ch[tstart + g] = make_int4(lane, seg + g * M10_CH, min(cn - g * M10_CH, M10_CH), pstart + g * M10_CH);\n    if (lane == 0) *s_nc = ntot;\n  }\n  __syncthreads();\n  if (TL && tid == 0) p.tl[((size_t)blockIdx.x * TL_MAX + 60) * 4 + 1] = gtime();\n  if (tid < nmr) {\n    const int e = s_me[tid];\n    if (e < NE) {\n      const int rk = s_rank[tid], g = rk / M10_CH;\n      s_mslot[tid] = s_seg[e] + rk;\n      s_mch[tid] = s_ce[e] + g;\n      s_mrow[tid] = rk - g * M10_CH;\n    } else {\n      s_mslot[tid] = -1;\n    }\n  }\n  __syncthreads();\n  // x rows -> tiles, warp-cooperative: 8 lanes write the 8 16-B chunks of one 128-B tile row in ONE store instruction\n\n\n  {\n    const int jr = lane >> 3, q = lane & 7, wsel = (q >> 1) & 3;\n    for (int it = warp; it * 4 < nmr * 64; it += NTH / 32) {\n      const int idx = it * 4 + jr, k = idx >> 6, grp = idx & 63;\n      if (idx < nmr * 64 && s_mslot[k] >= 0) {\n        const int t = (r0 + k) >> 3, c = s_mch[k], row = s_mrow[k];\n        const int4 ch = s_ch[c];\n        const int n = c_ncls[(ch.z + 7) >> 3];\n        const uint16_t* src = p.x + (size_t)t * 4096 + 64 * grp + 8 * (q & 1);\n        uint32_t wv[4];\n#pragma unroll\n        for (int m = 0; m < 4; ++m) {\n          const uint4 sv = GPROBE == 2 ? make_uint4(m, k, grp, q) : ldg128(src + 16 * m);\n          wv[m] = wsel == 0 ? sv.x : wsel == 1 ? sv.y : wsel == 2 ? sv.z : sv.w;\n        }\n        uint16_t* dst = const_cast<uint16_t*>(p.xt) + (size_t)128 * (32 * ch.w + (grp >> 1) * n) + (grp & 1) * n * 64 + row * 64;\n        const uint4 o = make_uint4(wv[0], wv[1], wv[2], wv[3]);\n        if (GPROBE != 1) *reinterpret_cast<uint4*>(dst + ((q ^ (row & 7)) << 3)) = o;\n        else if (o.x == 0x12345678u) p.tl[0] = o.y;\n      }\n    }\n  }\n  __syncthreads();\n  if (TL && tid == 0) {\n    p.tl[((size_t)blockIdx.x * TL_MAX + 60) * 4 + 2] = gtime();\n    int nl = 0;\n    for (int k = 0; k < nmr; ++k) nl += s_mslot[k] >= 0;\n    p.tl[((size_t)blockIdx.x * TL_MAX + 60) * 4 + 3] = nl * 1000 + nmr;\n  }\n  if (tid < nmr && s_mslot[tid] >= 0) {\n    fence_acqrel_gpu();                        // every thread\'s tile writes (ordered by the CTA barrier) -> gpu scope\n    red_release_add(p.ccnt + s_mch[tid], 1);\n  }\n#if PGB\n  __syncthreads();\n  if (tid == 0) {\n    red_release_add(p.gbar + 16, 1);\n    while (ld_relaxed(p.gbar + 16) < (int)gridDim.x) nanosleep(32);\n    (void)ld_acquire(p.gbar + 16);\n  }\n  __syncthreads();\n#endif\n}\n\n// ---- END: grid barrier (all y rows written), then this CTA\'s tokens: out[t] = sum_s w * rmsnorm(y[slot] * (1 + pw))\n\n\nDI void rt_end(const Params& p) {\n  extern __shared__ __align__(1024) uint8_t sm[];\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  int* s_mslot = reinterpret_cast<int*>(sm + TBL_OFF + 2048) + 32 * 3 + 4 + 2 * MAXR;\n  float* s_ss = reinterpret_cast<float*>(s_mslot + 3 * MAXR);\n  bar_sync(1, NCT);\n  if (TL && tid == 0) p.tl[((size_t)blockIdx.x * TL_MAX + 62) * 4 + 2] = gtime();\n  if (tid == 0) {\n    fence_acqrel_gpu();\n    red_release_add(p.gbar, 1);\n    while (ld_relaxed(p.gbar) < (int)gridDim.x) nanosleep(64);\n    (void)ld_acquire(p.gbar);\n  }\n  bar_sync(1, NCT);\n  if (TL && tid == 0) p.tl[((size_t)blockIdx.x * TL_MAX + 62) * 4 + 3] = gtime();\n  const int t0 = (int)(((long long)blockIdx.x * p.bs) / gridDim.x), t1 = (int)(((long long)(blockIdx.x + 1) * p.bs) / gridDim.x);\n  const int ntk = t1 - t0;\n\n  for (int pi = warp; pi < ntk * 8; pi += NCW) {\n    const int slot = s_mslot[pi];\n    float part = 0.f;\n    if (slot >= 0) {\n      const float4* yr = reinterpret_cast<const float4*>(p.y + (size_t)slot * 4096);\n      const uint2* pr = reinterpret_cast<const uint2*>(p.pw);\n#pragma unroll 8\n      for (int q = 0; q < 32; ++q) {\n        const float4 v = __ldcg(yr + lane + 32 * q);\n        const uint2 u = pr[lane + 32 * q];\n        const float a = v.x * (1.f + __uint_as_float(u.x << 16)), b = v.y * (1.f + __uint_as_float(u.x & 0xFFFF0000u));\n        const float c2 = v.z * (1.f + __uint_as_float(u.y << 16)), d = v.w * (1.f + __uint_as_float(u.y & 0xFFFF0000u));\n        part += a * a + b * b + c2 * c2 + d * d;\n      }\n    }\n#pragma unroll\n    for (int m = 16; m >= 1; m >>= 1) part += __shfl_xor_sync(0xffffffffu, part, m);\n    if (lane == 0) s_ss[pi] = part;\n  }\n  bar_sync(1, NCT);\n\n  const int tg = warp >> 2, lw = warp & 3, d0 = (lw * 32 + lane) * 32;\n  float pw1[32];\n#pragma unroll\n  for (int q = 0; q < 4; ++q) {\n    const uint4 u = *reinterpret_cast<const uint4*>(p.pw + d0 + 8 * q);\n    const uint32_t ww[4] = {u.x, u.y, u.z, u.w};\n#pragma unroll\n    for (int e = 0; e < 4; ++e) {\n      pw1[8 * q + 2 * e] = 1.f + __uint_as_float(ww[e] << 16);\n      pw1[8 * q + 2 * e + 1] = 1.f + __uint_as_float(ww[e] & 0xFFFF0000u);\n    }\n  }\n  for (int tb = 0; tb < ntk; tb += 4) {\n    const int j = tb + tg;\n    if (j < ntk) {\n      const int t = t0 + j;\n      float acc[32];\n#pragma unroll\n      for (int q = 0; q < 32; ++q) acc[q] = 0.f;\n#pragma unroll\n      for (int s = 0; s < 8; ++s) {\n        const int slot = s_mslot[8 * j + s];\n        if (slot >= 0) {\n          const float sc = p.w[t * 8 + s] * rsqrtf(s_ss[8 * j + s] * (1.f / 4096.f) + 1e-8f);\n          const float4* yr = reinterpret_cast<const float4*>(p.y + (size_t)slot * 4096 + d0);\n#pragma unroll\n          for (int q = 0; q < 8; ++q) {\n            const float4 v = __ldcg(yr + q);\n            acc[4 * q] += sc * v.x * pw1[4 * q];\n            acc[4 * q + 1] += sc * v.y * pw1[4 * q + 1];\n            acc[4 * q + 2] += sc * v.z * pw1[4 * q + 2];\n            acc[4 * q + 3] += sc * v.w * pw1[4 * q + 3];\n          }\n        }\n      }\n      uint16_t* o = p.out + (size_t)t * 4096 + d0;\n#pragma unroll\n      for (int q = 0; q < 4; ++q) {\n        uint4 u;\n        u.x = f2bf(acc[8 * q]) | ((uint32_t)f2bf(acc[8 * q + 1]) << 16);\n        u.y = f2bf(acc[8 * q + 2]) | ((uint32_t)f2bf(acc[8 * q + 3]) << 16);\n        u.z = f2bf(acc[8 * q + 4]) | ((uint32_t)f2bf(acc[8 * q + 5]) << 16);\n        u.w = f2bf(acc[8 * q + 6]) | ((uint32_t)f2bf(acc[8 * q + 7]) << 16);\n        *reinterpret_cast<uint4*>(o + 8 * q) = u;\n      }\n    }\n  }\n  if (TL && tid == 0) p.tl[((size_t)blockIdx.x * TL_MAX + 61) * 4 + 0] = gtime();\n  const int nc = *reinterpret_cast<const volatile int*>(sm + TBL_OFF + 2048 + 96 * 4);\n  if (tid == 0 && atom_add_relaxed(p.gbar + 32, 1) == (int)gridDim.x - 1) {\n    // last CTA out: every CTA passed the barrier and finished its units -> reset the call state for the next call\n    st_relaxed_i(p.gbar, 0);\n    st_relaxed_i(p.gbar + 16, 0);\n    st_relaxed_i(p.gbar + 32, 0);\n    st_relaxed_i(p.ctr, 0);\n    for (int c = 0; c < nc; ++c) { st_relaxed_i(p.done + c, 0); st_relaxed_i(p.ccnt + c, 0); }\n  }\n}\n#endif\n\nextern "C" __global__ void __launch_bounds__(NTH, 1)\n    m10_moe(const Params p, const __grid_constant__ TmapT tx, const __grid_constant__ TmapT ti) {\n  extern __shared__ __align__(1024) uint8_t sm[];\n  Desc* desc = reinterpret_cast<Desc*>(sm + RING);\n  uint64_t* full = reinterpret_cast<uint64_t*>(sm + RING + SD * 16);\n  uint64_t* empty = full + SD;\n  int* szs = reinterpret_cast<int*>(empty + SD);\n  int* k2off = szs + SD;\n  uint16_t* stg = reinterpret_cast<uint16_t*>(sm + RING + 2048);\n  uint64_t* turn = reinterpret_cast<uint64_t*>(sm + RING + 1984);    // PROT: producer turn barriers [4] + state [8]\n  int* pst = reinterpret_cast<int*>(sm + RING + 2016);\n  uint64_t* pubb = reinterpret_cast<uint64_t*>(sm + RING + 2048 - 128);\n  int* pinfo = reinterpret_cast<int*>(sm + RING + 2048 - 112);\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  int u_first = -1;\n  if (tid == 0) {\n    for (int d = 0; d < SD; ++d) {\n      mbar_init(smem_u32(&full[d]), 1);\n      mbar_init(smem_u32(&empty[d]), NCW * (ALLARR ? 32 : 1));\n    }\n    if (PROT) {\n      for (int w = 0; w < 4; ++w) mbar_init(smem_u32(&turn[w]), 1);\n      for (int k = 0; k < 8; ++k) pst[k] = 0;\n    }\n    if (PUBH && !PUBH_NOINIT) {\n      mbar_init(smem_u32(pubb), NCT);\n      mbar_init(smem_u32(pubb + 1), 1);            // empty: the helper arrives\n    }\n    fence_mbar_init();\n    if (PUBH && !PUBH_NOINIT) mbar_arrive(smem_u32(pubb + 1));\n    if (PROT) mbar_arrive(smem_u32(&turn[0]));\n  }\n  __syncthreads();\n  pdl_wait();\n#if RTE\n  if (TL && tid == 0) p.tl[((size_t)blockIdx.x * TL_MAX + 62) * 4 + 0] = gtime();\n  rt_prologue(p, sm, tid, warp, lane);\n  if (TL && tid == 0) p.tl[((size_t)blockIdx.x * TL_MAX + 62) * 4 + 1] = gtime();\n  const int nc = *reinterpret_cast<const int*>(sm + TBL_OFF + 2048 + 96 * 4);\n#else\n  const int nc = *p.nchunks;\n#if CHKSM\n  if (tid < 128) reinterpret_cast<int4*>(sm + CHT_OFF)[tid] = p.chunks[tid];\n  if (!PROT && warp == NCW && lane == 0) u_first = atomicAdd(p.ctr, 1);\n  __syncthreads();\n#endif\n#endif\n  const uint32_t ring = smem_u32(sm);\n  if (warp >= NCW) {\n    setmaxnreg_dec<PREG>();\n#if CHKSM && !RTE && !ZZ\n    if (warp == NCW) {                              // CHKSM: warp-parallel k2off scan over the smem chunk table\n      int base = 0;\n      for (int c0 = 0; c0 < nc; c0 += 32) {\n        const int c = c0 + lane;\n        const int own = c < nc ? ((KS2 > 1 && CHK(c).z <= MSN && (KSNRT ? c >= nc - p.ksn : (KSN == 0 || c >= nc - KSN)))\n                                  ? 16 * KS2 : 16) : 0;\n        int v = own;\n#pragma unroll\n        for (int o = 1; o < 32; o <<= 1) {\n          const int t = __shfl_up_sync(0xffffffffu, v, o);\n          if (lane >= o) v += t;\n        }\n        if (c < nc) k2off[c] = base + v - own;\n        base += __shfl_sync(0xffffffffu, v, 31);\n      }\n      if (lane == 0) k2off[nc] = base;\n      __syncwarp();\n    }\n#endif\n    if (warp == NCW && lane == 0) {\n      int acc2 = 0;\n#if ZZ\n      uint8_t* k1o = reinterpret_cast<uint8_t*>(k2off + 130);\n      uint8_t* lst = k1o + 256;                                 // [128] temp: non-split chunks in chunk order\n      for (int j = 0; j < nc; ++j) k1o[j] = (j & 1) ? nc - 1 - (j >> 1) : (j >> 1);\n      int m = 0;\n      for (int c = 0; c < nc; ++c) {\n        const bool spl = KS2 > 1 && CHK(c).z <= MSN && (KSNRT ? c >= nc - p.ksn : (KSN == 0 || c >= nc - KSN));\n        if (!spl) lst[m++] = (uint8_t)c;\n      }\n      for (int j = 0; j < m; ++j) k1o[128 + j] = (j & 1) ? lst[m - 1 - (j >> 1)] : lst[j >> 1];\n      for (int c = 0, j = m; c < nc; ++c) {\n        const bool spl = KS2 > 1 && CHK(c).z <= MSN && (KSNRT ? c >= nc - p.ksn : (KSN == 0 || c >= nc - KSN));\n        if (spl) k1o[128 + j++] = (uint8_t)c;\n      }\n      for (int j = 0; j < nc; ++j) {\n        const int c = k1o[128 + j];\n        k2off[j] = acc2;\n        acc2 += (KS2 > 1 && CHK(c).z <= MSN && (KSNRT ? c >= nc - p.ksn : (KSN == 0 || c >= nc - KSN))) ? 16 * KS2 : 16;\n      }\n#elif CHKSM && !RTE\n      acc2 = k2off[nc];\n#else\n      for (int c = 0; c < nc; ++c) {\n        k2off[c] = acc2;\n        acc2 += (KS2 > 1 && CHK(c).z <= MSN && (KSNRT ? c >= nc - p.ksn : (KSN == 0 || c >= nc - KSN))) ? 16 * KS2 : 16;\n      }\n#endif\n      k2off[nc] = acc2;\n      if (!PROT) producer(p, &tx, &ti, ring, desc, full, empty, szs, k2off, 32 * nc + acc2, nc, nullptr, nullptr, 0, u_first);\n    }\n#if PUBH && !PUBH_NOHELPER\n    if (PUBRB == 2) {\n      if (warp >= NCW + 1) publisher3(p, stg, pubb, pinfo, warp - NCW - 1, lane);\n    } else if (warp == NCW + 1) {\n      publisher(p, stg, pubb, pinfo, lane);\n    }\n#endif\n#if PROT\n    bar_sync(2, 128);\n    if (lane == 0) producer(p, &tx, &ti, ring, desc, full, empty, szs, k2off, 32 * nc + k2off[nc], nc, turn, pst, warp - NCW);\n#endif\n    return;\n  }\n  setmaxnreg_inc<CREG>();\n  const int wg = warp >> 2, ltid = tid & 127;\n  int i = 0, nu = 0;\n  uint32_t pubpar = 0;\n  long long cw_cyc = 0, c_t0 = clock64();\n  for (;;) {\n    const int d = i % SD;\n    mbar_wait(smem_u32(&full[d]), (i / SD) & 1);\n    const Desc ds = desc[d];\n    if (ds.unit < 0) break;\n    long long* tlp = (TL && nu < TL_MAX) ? p.tl + ((size_t)blockIdx.x * TL_MAX + nu) * 4 : nullptr;\n    if (TL && tid == 0 && tlp) { tlp[0] = ds.unit; tlp[1] = gtime(); }\n    const int split = (ds.unit >> 29) & 1;\n    const bool k1u = (ds.unit >> 30) == 0;\n    if (PUBH && !PUBH_LATEW && !PUBH_NOWAIT && k1u) mbar_wait(smem_u32(pubb + 1), pubpar);\n    if (KS2 > 1 && split) {\n      switch (ds.n) {\n#define M10_CASE(NN) \\\n  case NN: unit_loop<NN, NK2>(p, i, ds.unit, ring, desc, full, empty, wg, ltid, lane, cw_cyc, stg, nu, (int)pubpar); break;\n        M10_CASES_MS\n        default: break;\n      }\n#undef M10_CASE\n    } else {\n      switch (ds.n) {\n#define M10_CASE(NN) \\\n  case NN: unit_loop<NN, NKC>(p, i, ds.unit, ring, desc, full, empty, wg, ltid, lane, cw_cyc, stg, nu, (int)pubpar); break;\n        M10_CASES\n        default: break;\n      }\n#undef M10_CASE\n    }\n    if (PUBH && !PUBH_NOARRIVE && k1u) {          // every consumer thread: its staged inter values -> the helper\n      if (PUBH_ALLW || tid == 0) {\n        pinfo[0] = (ds.unit >> 8) & 0x3FFFF; pinfo[1] = ds.unit & 0xFF; pinfo[2] = ds.n;\n      }\n      mbar_arrive(smem_u32(pubb));\n      pubpar ^= 1;\n    }\n    if (TL && tid == 0 && tlp) tlp[2] = gtime();\n    ++nu;\n    i += (split ? NK2 : NKC) / KS_OF(ds.n);\n  }\n#if PUBH && !PUBH_NOEXIT\n  mbar_wait(smem_u32(pubb + 1), pubpar);          // the helper is idle -> tell it to stop\n  if (PUBH_ALLW || tid == 0) pinfo[0] = -1;\n  mbar_arrive(smem_u32(pubb));\n#endif\n  if (TL && tid == 0) {\n    p.tl[((size_t)blockIdx.x * TL_MAX + TL_MAX - 1) * 4 + 2] = cw_cyc;\n    p.tl[((size_t)blockIdx.x * TL_MAX + TL_MAX - 1) * 4 + 3] = clock64() - c_t0;\n  }\n#if RTE\n  rt_end(p);\n#endif\n  pdl_trigger();\n}\n')
def _m10_ok(res, what):
 err = res[0] if isinstance(res, tuple) else res
 if int(err) != 0:
  raise RuntimeError(f"{what} failed: {err}")
 if isinstance(res, tuple):
  return res[1] if len(res) == 2 else res[1:]
 return None
def _m10_inc_dir():
 for p in _m10_site.getsitepackages():
  d = _m10_os.path.join(p, "nvidia", "cu13", "include")
  if _m10_os.path.exists(d):
   return d
 return None
def m10_compile(src, names):
 prog = _m10_ok(_m10_nvrtc.nvrtcCreateProgram(src.encode(), b"m10.cu", 0, [], []), "nvrtcCreateProgram")
 opts = [b"--gpu-architecture=sm_90a", b"-default-device", b"-std=c++17", b"--ptxas-options=-v"]
 inc = _m10_inc_dir()
 if inc:
  opts.append(b"-I" + inc.encode())
 res = _m10_nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
 n = _m10_ok(_m10_nvrtc.nvrtcGetProgramLogSize(prog), "log size")
 log = bytearray(n)
 _m10_nvrtc.nvrtcGetProgramLog(prog, log)
 log = log.decode(errors="replace").rstrip("\x00 \n")
 if int(res[0]) != 0:
  raise RuntimeError(f"m10 nvrtc compile failed:\n{log[-6000:]}")
 sz = _m10_ok(_m10_nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
 cub = b" " * sz
 _m10_ok(_m10_nvrtc.nvrtcGetCUBIN(prog, cub), "get cubin")
 torch.cuda.init()
 mod = _m10_ok(_m10_cu.cuModuleLoadData(cub), "cuModuleLoadData")
 fns = {nm: _m10_ok(_m10_cu.cuModuleGetFunction(mod, nm.encode()), "cuModuleGetFunction") for nm in names}
 return fns, mod, log
def m10_frag_map(device):
 t = torch.arange(128, device=device)
 r0 = 16 * (t // 32) + (t % 32) // 4
 c = t % 4
 rows = torch.stack([r0, r0, r0 + 8, r0 + 8, r0, r0, r0 + 8, r0 + 8], 1)
 cols = torch.stack([2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c + 8, 2 * c + 9, 2 * c + 8, 2 * c + 9], 1)
 return rows, cols
def m10_w13_perm(D, device):
 rt = torch.arange(D // 32, device=device)[:, None, None]
 s = torch.arange(4, device=device)[None, :, None]
 w = torch.arange(16, device=device)[None, None, :]
 j = 32 * rt + 8 * s + (w % 8)
 return torch.where(w < 8, j, D + j).reshape(-1)
_M10_TGT = [[15, 8, 7, 6], [31, 24, 23, 22]]
M10_POS_R = [[[_M10_TGT[l][f] for f in range(4)] for l in range(2)],
    [[(_M10_TGT[l][f] + 6) % 32 for f in range(4)] for l in range(2)],
    [[(_M10_TGT[l][f] + 3) % 32 for f in range(4)] for l in range(2)],
    [[b + 16 * l for b in (1, 0, 4, 3)] for l in range(2)]]
def m10_codes_r(packed):
 n = packed.shape[0]
 k = packed.shape[1] * 2
 dev = packed.device
 p = packed.to(torch.int32)
 codes = torch.stack((p & 0xF, p >> 4), -1).reshape(n, k)
 rows_t, cols_t = m10_frag_map(dev)
 nrt, nkt, nkb = n // 64, k // M10_TK, M10_TK // 16
 rows = torch.arange(nrt, device=dev)[:, None, None, None, None] * 64 + rows_t[None, None, None]
 cols = (torch.arange(nkt, device=dev)[None, :, None, None, None] * M10_TK
   + torch.arange(nkb, device=dev)[None, None, :, None, None] * 16 + cols_t[None, None, None])
 rows, cols = torch.broadcast_tensors(rows, cols)
 cg = codes[rows, cols].to(torch.int64)
 word = torch.zeros(cg.shape[:-1], dtype=torch.int64, device=dev)
 for j in range(4):
  for l in range(2):
   c = cg[..., 2 * j + l]
   for f, sh in enumerate((3, 2, 1, 0)):
    word |= ((c >> sh) & 1) << M10_POS_R[j][l][f]
 return word.view(nrt, nkt, nkb // 4, 4, 128).permute(0, 1, 2, 4, 3).contiguous().view(-1)
def m10_kperm_bytes(packed):
 i = torch.arange(packed.shape[1], device=packed.device)
 q = i & 31
 src = (i & ~31) | (q & ~0x1B) | ((q >> 3) & 0x3) | ((q & 0x3) << 3)
 return packed[:, src].contiguous()
def m10_scales_rk(sf):
 n = sf.shape[0]
 k = sf.shape[1] * 16
 dev = sf.device
 sfb = sf.view(torch.uint8).to(torch.int64)
 nrt, nkt = n // 64, k // M10_TK
 lt = torch.arange(128, device=dev)
 p, c = lt // 4, lt % 4
 r0p = 16 * (p // 8) + p % 8
 rows = torch.arange(nrt, device=dev)[:, None, None, None] * 64 + torch.stack([r0p, r0p + 8], -1)[None, None]
 g0 = 2 * torch.arange(nkt, device=dev)[None, :, None, None]
 s0 = sfb[rows, 4 * g0 + c[None, None, :, None]]
 s1 = sfb[rows, 4 * (g0 + 1) + c[None, None, :, None]]
 half = (s0 << 4) | (s1 >> 4) | ((s1 & 15) << 12)
 return half[..., 0] | (half[..., 1] << 16)
def m10_scales_ok(sf):
 sfb = sf.view(torch.uint8).to(torch.int32)
 return bool((((sfb >> 3) & 0xF) != 0).all() and ((sfb & 0x80) == 0).all() and (sfb != 0x7F).all())
def m10_stage_blobs(packed, sf):
 n = packed.shape[0]
 nrb, nkt = n // 256, M10_D // M10_TK
 codes = m10_codes_r(m10_kperm_bytes(packed)).view(nrb, 4, nkt, 1024).permute(0, 2, 1, 3).reshape(nrb, nkt, 4096)
 sc = m10_scales_rk(sf).view(nrb, 4, nkt, 128).permute(0, 2, 1, 3).reshape(nrb, nkt, 512)
 blob = torch.cat([codes, sc], -1).to(torch.int64)
 blob = torch.where(blob >= 2 ** 31, blob - 2 ** 32, blob).to(torch.int32)
 return blob.view(torch.uint8).view(nrb, nkt, M10_WB)
def m10_route_bt(*a, **k):
 raise RuntimeError('trimmed')
def m10_route_tok(*a, **k):
 raise RuntimeError('trimmed')
@triton.jit
def m10_route_bt3(ids_ptr, x_ptr, pos_ptr, chunks_ptr, nch_ptr, done_ptr, ctr_ptr, xt_ptr, ncls_ptr, R, ls_ptr, g_ptr,
                  RMAX: tl.constexpr, NE: tl.constexpr, CH: tl.constexpr, MAXC: tl.constexpr, K: tl.constexpr,
                  PDL: tl.constexpr = False, NTOT: tl.constexpr = 256, EPS: tl.constexpr = 1e-5,
                  LATE: tl.constexpr = False, y_ptr=None, YZ3: tl.constexpr = False, ksn=0, KS2: tl.constexpr = 1,
                  MSN: tl.constexpr = 16, FLOOR: tl.constexpr = False):
    if PDL:
        gdc_wait()
        if not LATE:
            gdc_launch_dependents()
    pid = tl.program_id(0)
    ls = tl.load(ls_ptr)
    eb = tl.arange(0, 64)
    if pid == 0:
        if not FLOOR:
            j = tl.arange(0, RMAX)
            gid = tl.load(ids_ptr + j, mask=j < R, other=0)
            nclsv = tl.load(ncls_ptr + eb, mask=eb < 32, other=0)
            e = (gid - ls + NTOT) % NTOT
            e = tl.where((j < R) & (e < NE), e, NE)
            cnt = tl.histogram(e, 64)
            cnt = tl.where(eb < NE, cnt, 0)
            seg = tl.cumsum(cnt, 0) - cnt
            key = tl.where(cnt > 0, cnt * 64 + (63 - eb), 0)
            skey = tl.sort(key, descending=True)
            se = 63 - (skey % 64)
            scnt = skey // 64
            stiles = (scnt + CH - 1) // CH
            tstart = tl.cumsum(stiles, 0) - stiles
            snf = scnt // CH
            sprow = snf * CH + tl.gather(nclsv, (scnt - snf * CH + 7) // 8, 0)
            pstart = tl.cumsum(sprow, 0) - sprow
            nit = tl.sum(stiles, 0)
            tl.store(nch_ptr, nit)
            tl.store(ctr_ptr, 0)
            w = tl.arange(0, MAXC)
            tend = tstart + stiles
            jj = tl.sum((tend[None, :] <= w[:, None]).to(tl.int32), axis=1)
            jc = tl.minimum(jj, 63)
            ex = tl.gather(se, jc, 0)
            gg = w - tl.gather(tstart, jc, 0)
            c = tl.gather(scnt, jc, 0)
            exc = tl.minimum(tl.maximum(ex, 0), 63)
            row0 = tl.gather(seg, exc, 0) + gg * CH
            ntok = tl.minimum(c - gg * CH, CH)
            brow = tl.gather(pstart, jc, 0) + gg * CH
            m = w < nit
            tl.store(done_ptr + w, tl.zeros_like(w))
            tl.store(chunks_ptr + 4 * w, ex, mask=m)
            tl.store(chunks_ptr + 4 * w + 1, row0, mask=m)
            tl.store(chunks_ptr + 4 * w + 2, ntok, mask=m)
            tl.store(chunks_ptr + 4 * w + 3, brow, mask=m)
    else:
        r = pid - 1
        er = (tl.load(ids_ptr + r) - ls + NTOT) % NTOT
        if FLOOR:
            er = er + NE
        if er < NE:
            t = r // 8
            j = tl.arange(0, RMAX)
            kk = tl.arange(0, K)
            gid = tl.load(ids_ptr + j, mask=j < R, other=0)
            xb = tl.load(x_ptr + t.to(tl.int64) * K + kk, cache_modifier=".cg")
            gw = tl.load(g_ptr + kk)
            nclsv = tl.load(ncls_ptr + eb, mask=eb < 32, other=0)
            e = (gid - ls + NTOT) % NTOT
            e = tl.where((j < R) & (e < NE), e, NE)
            cnt = tl.histogram(e, 64)
            cnt = tl.where(eb < NE, cnt, 0)
            seg = tl.cumsum(cnt, 0) - cnt
            tiles = (cnt + CH - 1) // CH
            nfull = cnt // CH
            rem = cnt - nfull * CH
            prow = nfull * CH + tl.gather(nclsv, (rem + 7) // 8, 0)
            key = tl.where(cnt > 0, cnt * 64 + (63 - eb), 0)
            rank = tl.sum(((j < r) & (e == er)).to(tl.int32), 0)
            dst = tl.sum(tl.where(eb == er, seg, 0), 0) + rank
            kr = tl.sum(tl.where(eb == er, key, 0), 0)
            before = key > kr
            g = rank // CH
            row = rank - g * CH
            base_rows = tl.sum(tl.where(before, prow, 0), 0) + g * CH
            cnte = tl.sum(tl.where(eb == er, cnt, 0), 0)
            ntc = tl.minimum(cnte - g * CH, CH)
            nc = tl.sum(tl.where(eb == (ntc + 7) // 8, nclsv, 0), 0)
            xr = xb.to(tl.float32)
            inv = tl.rsqrt(tl.sum(xr * xr, 0) / K + EPS)
            v = (xr * inv * (1.0 + gw.to(tl.float32))).to(tl.bfloat16)
            k = (kk & ~0x36) | ((kk >> 3) & 0x6) | ((kk & 0x6) << 3)
            kc = k // 128
            h = (k // 64) % 2
            cl = k % 64
            q = cl // 8
            off = ((32 * base_rows + kc * nc) * 128 + h * nc * 64 + row * 64 + ((q ^ (row % 8)) * 8) + (cl % 8))
            tl.store(xt_ptr + off.to(tl.int64), v)
            tl.store(pos_ptr + r, dst)
            if YZ3:
                ci = tl.sum(tl.where(before, tiles, 0), 0) + g
                split = (KS2 > 1) & (ntc <= MSN) & (ci >= tl.sum(tiles, 0) - ksn)
                if split:
                    tl.store(y_ptr + dst.to(tl.int64) * K + kk, tl.zeros((K,), tl.float32))
        else:
            tl.store(pos_ptr + r, -1)
@triton.jit
def m10_finalize(y_ptr, pos_ptr, w_ptr, pw_ptr, out_ptr, H: tl.constexpr, EPS: tl.constexpr,
                 PDL: tl.constexpr = False):
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    t = tl.program_id(0)
    h = tl.arange(0, H)
    pw1 = 1.0 + tl.load(pw_ptr + h).to(tl.float32)
    acc = tl.zeros((H,), tl.float32)
    for s in tl.static_range(8):
        p = tl.load(pos_ptr + t * 8 + s)
        if p >= 0:
            y = tl.load(y_ptr + p.to(tl.int64) * H + h) * pw1
            inv = tl.rsqrt(tl.sum(y * y, 0) / H + EPS)
            acc += tl.load(w_ptr + t * 8 + s) * y * inv
    tl.store(out_ptr + t * H + h, acc.to(tl.bfloat16))
@triton.jit
def topk_route_v5(lg_ptr, bias_ptr, ids_ptr, w_ptr, ls_ptr, cnt_ptr, arr_ptr, rank_ptr, ncls_ptr, tab_ptr, nch_ptr, T,
                  NE: tl.constexpr, K: tl.constexpr, MULT: tl.constexpr, NLOC: tl.constexpr, CH: tl.constexpr,
                  NTOT: tl.constexpr = 256, DLG: tl.constexpr = False):   # MK2 RF2: topk + packed ranks; the last arriver only sorts + writes the expert table
    t = tl.program_id(0)
    e = tl.arange(0, NE)
    sc = tl.sigmoid(tl.load(lg_ptr + t * NE + e) * MULT)
    b = sc + tl.load(bias_ptr + e)
    key = (b.to(tl.int32, bitcast=True).to(tl.int64) << 8) | (NE - 1 - e).to(tl.int64)
    sk = tl.sort(key, descending=True)
    top = e < K
    idx = (NE - 1 - (sk & 0xFF)).to(tl.int32)
    psc = tl.sigmoid(tl.load(lg_ptr + t * NE + idx) * MULT)
    tot = tl.sum(tl.where(top, psc, 0.0), 0)
    tl.store(ids_ptr + t * K + e, idx, mask=top)
    tl.store(w_ptr + t * K + e, psc / (tot + 1e-15), mask=top)
    ls = tl.load(ls_ptr)
    el = (idx - ls + NTOT) % NTOT
    loc = top & (el < NLOC)
    rk = tl.atomic_add(cnt_ptr + tl.where(loc, el, 0), 1, mask=loc, sem="relaxed", scope="gpu")
    tl.store(rank_ptr + t * K + e, tl.where(loc, (el << 16) | rk, -1), mask=top)
    tl.debug_barrier()
    if DLG:   # MK2 GT_FIN 5: the logits row (8 lines) is dead once both its loads were consumed (barrier above)
        lq = tl.arange(0, 64)
        _gt_dsc(lg_ptr + t * NE + (lq % 8) * 32, (lq < 8).to(tl.int32))
    old = tl.atomic_add(arr_ptr, 1, sem="acq_rel", scope="gpu")
    if old == T - 1:
        eb = tl.arange(0, 64)
        cnt = tl.atomic_add(cnt_ptr + eb, 0, mask=eb < NLOC, sem="acquire", scope="gpu")
        cnt = tl.where(eb < NLOC, cnt, 0)
        nclsv = tl.load(ncls_ptr + eb, mask=eb < 32, other=0)
        skey = tl.sort(tl.where(cnt > 0, cnt * 64 + (63 - eb), 0), descending=True)
        se = 63 - (skey % 64)
        scnt = skey // 64
        stiles = (scnt + CH - 1) // CH
        tstart = tl.cumsum(stiles, 0) - stiles
        snf = scnt // CH
        snl = tl.gather(nclsv, (scnt - snf * CH + 7) // 8, 0)
        sprow = snf * CH + snl
        pstart = tl.cumsum(sprow, 0) - sprow
        tl.store(nch_ptr, tl.sum(stiles, 0))
        pos_ = scnt > 0
        tl.store(tab_ptr + se * 8, tstart, mask=pos_)
        tl.store(tab_ptr + se * 8 + 1, pstart, mask=pos_)
        tl.store(tab_ptr + se * 8 + 4, tl.where(scnt - snf * CH > 0, snl, tl.gather(nclsv, (CH + 7) // 8 + eb * 0, 0)), mask=pos_)
        tl.store(tab_ptr + eb * 8 + 2, tl.cumsum(cnt, 0) - cnt, mask=eb < NLOC)
        tl.store(tab_ptr + eb * 8 + 3, cnt, mask=eb < NLOC)
        tl.store(cnt_ptr + eb, tl.zeros_like(eb), mask=eb < NLOC)
        tl.store(arr_ptr, 0)
@triton.jit
def m10_rf_gather_v5(x_ptr, g_ptr, rank_ptr, tab_ptr, ncls_ptr, nch_ptr, chunks_ptr, pos_ptr, xt_ptr, y_ptr, done_ptr, ctr_ptr, R,
                     ksn, K: tl.constexpr, CH: tl.constexpr, MAXC: tl.constexpr, KS2: tl.constexpr, MSN: tl.constexpr,
                     YZ3: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr = False, V7: tl.constexpr = False):   # MK2 RF2 (+V7: GT item 2)
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    pid = tl.program_id(0)
    if pid == 0:
        w = tl.arange(0, MAXC)
        tl.store(done_ptr + w, tl.zeros_like(w))
        tl.store(ctr_ptr, 0)
    else:
        r = pid - 1
        pk = tl.load(rank_ptr + r)
        if pk >= 0:
            kk = tl.arange(0, K)
            xr = tl.load(x_ptr + (r // 8).to(tl.int64) * K + kk, cache_modifier=".cg").to(tl.float32)
            gw = tl.load(g_ptr + kk).to(tl.float32)
            ex = pk >> 16
            rk = pk & 0xFFFF
            j8 = tl.arange(0, 8)
            tb = tl.load(tab_ptr + ex * 8 + j8)
            ts = tl.sum(tl.where(j8 == 0, tb, 0), 0)
            ps = tl.sum(tl.where(j8 == 1, tb, 0), 0)
            sg = tl.sum(tl.where(j8 == 2, tb, 0), 0)
            ce = tl.sum(tl.where(j8 == 3, tb, 0), 0)
            ncl = tl.sum(tl.where(j8 == 4, tb, 0), 0)
            gq = rk // CH
            row = rk - gq * CH
            base_rows = ps + gq * CH
            ntc = tl.minimum(ce - gq * CH, CH)
            nc = tl.where(ntc == CH, tl.load(ncls_ptr + (CH + 7) // 8), ncl)
            dst = sg + rk
            tl.store(pos_ptr + r, dst)
            if row == 0:   # the first row of chunk ts + gq writes its table entry
                cw = ts + gq
                tl.store(chunks_ptr + 4 * cw, ex)
                tl.store(chunks_ptr + 4 * cw + 1, sg + gq * CH)
                tl.store(chunks_ptr + 4 * cw + 2, ntc)
                tl.store(chunks_ptr + 4 * cw + 3, base_rows)
            v = (xr * tl.rsqrt(tl.sum(xr * xr, 0) / K + EPS) * (1.0 + gw)).to(tl.bfloat16)
            if V7:   # GT item 2: k <-> kk swaps bit pairs (1,2) / (4,5): group G = 8 rest + 4 b2 + 2 b1 + b3, lane = 4 b5 + 2 b4 + b0
                vg = tl.reshape(tl.permute(tl.reshape(v, (K // 64, 2, 2, 2, 2, 2, 2)), (0, 4, 5, 3, 1, 2, 6)), (K // 8, 8))
                G = tl.arange(0, K // 8)
                offg = tl.multiple_of((32 * base_rows + (G // 16) * nc) * 128 + ((G // 8) % 2) * nc * 64 + row * 64 + (((G % 8) ^ (row % 8)) * 8), 8)
                tl.store(xt_ptr + offg.to(tl.int64)[:, None] + tl.arange(0, 8)[None, :], vg)
            else:
                k = (kk & ~0x36) | ((kk >> 3) & 0x6) | ((kk & 0x6) << 3)
                kc = k // 128
                h = (k // 64) % 2
                cl = k % 64
                q = cl // 8
                off = ((32 * base_rows + kc * nc) * 128 + h * nc * 64 + row * 64 + ((q ^ (row % 8)) * 8) + (cl % 8))
                tl.store(xt_ptr + off.to(tl.int64), v)
            if YZ3:
                nit = tl.load(nch_ptr)
                if (KS2 > 1) & (ntc <= MSN) & (ts + gq >= nit - ksn):
                    tl.store(y_ptr + dst.to(tl.int64) * K + kk, tl.zeros((K,), tl.float32))
        else:
            tl.store(pos_ptr + r, -1)
@triton.jit
def _gt_dsc(a, k):   # MK2 GT_FIN: discard.global.L2 of the 128-B line at a where k != 0 (one lane per line)
    return tl.inline_asm_elementwise("{ .reg .pred p; setp.ne.s32 p, $2, 0; @p discard.global.L2 [$1], 128; mov.u32 $0, 0; }", "=r,l,r",
                                     [a, k], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def m10_finalize_p(y_ptr, pos_ptr, w_ptr, pw_ptr, out_ptr, H: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr = False, DO: tl.constexpr = False,
                   p_ptr=None, rk_ptr=None, tab_ptr=None, xt_ptr=None, ncls_ptr=None, CH: tl.constexpr = 128, DPX: tl.constexpr = False,
                   h_ptr=None, DH: tl.constexpr = False, HH: tl.constexpr = 8192):
    if PDL:   # MK2 GT_FIN
        gdc_wait()
        gdc_launch_dependents()
    t = tl.program_id(0)
    h = tl.arange(0, H)
    pw1 = 1.0 + tl.load(pw_ptr + h).to(tl.float32)
    acc = tl.zeros((H,), tl.float32)
    m = 0
    for s in tl.static_range(8):
        m = m | ((tl.load(pos_ptr + t * 8 + s) >= 0).to(tl.int32) << s)
    for b0 in tl.static_range(0, 8, 4):
        mm = m
        for _ in tl.static_range(b0):
            mm = mm & (mm - 1)
        if mm != 0:
            ys = ()
            ws = ()
            ok = ()
            ps = ()
            for j in tl.static_range(4):
                sj = tl.extra.cuda.libdevice.popc((mm & -mm) - 1)
                on = mm != 0
                pj = tl.load(pos_ptr + t * 8 + tl.where(on, sj, 0))
                ys = ys + (tl.load(y_ptr + tl.maximum(pj, 0).to(tl.int64) * H + h, mask=(h < H) & on, other=0.0) * pw1,)
                ws = ws + (tl.load(w_ptr + t * 8 + tl.where(on, sj, 0)),)
                ok = ok + (on,)
                ps = ps + (tl.maximum(pj, 0),)
                mm = mm & (mm - 1)
            for j in tl.static_range(4):
                if ok[j]:
                    acc += ws[j] * ys[j] * tl.rsqrt(tl.sum(ys[j] * ys[j], 0) / H + EPS)
            if DO:   # every y load of the CTA is done (barrier); 256 lanes = 2 rows x 128 lines
                tl.debug_barrier()
                li = tl.arange(0, 256)
                for j in tl.static_range(0, 4, 2):
                    if ok[j]:
                        _gt_dsc(y_ptr + tl.where(li < 128, ps[j], ps[j + 1]).to(tl.int64) * H + (li % 128) * 32, ((li < 128) | ok[j + 1]).to(tl.int32))
    tl.store(out_ptr + t * H + h, acc.to(tl.bfloat16))
    if DPX:   # p row t (64 lines) + the local slots' xt rows (64 lines each)
        li = tl.arange(0, 256)
        if DH:   # p row t (64 lines) + h row t (128 lines) in one call
            _gt_dsc(tl.where(li < 64, p_ptr + t.to(tl.int64) * H + li * 64, h_ptr + t.to(tl.int64) * HH + (li - 64) * 64), (li < 192).to(tl.int32))
        else:
            _gt_dsc(p_ptr + t.to(tl.int64) * H + (li % 64) * 64, (li < 64).to(tl.int32))
        q = li // 64
        G = li % 64
        for s0 in tl.static_range(0, 8, 4):
            pk = tl.load(rk_ptr + t * 8 + s0 + q)
            ex = tl.maximum(pk, 0) >> 16
            rk = tl.maximum(pk, 0) & 0xFFFF
            gq = rk // CH
            ce = tl.load(tab_ptr + ex * 8 + 3)
            nc = tl.where(tl.minimum(ce - gq * CH, CH) == CH, tl.load(ncls_ptr + (CH + 7) // 8), tl.load(tab_ptr + ex * 8 + 4))
            off = (32 * (tl.load(tab_ptr + ex * 8 + 1) + gq * CH) + (G // 2) * nc) * 128 + (G % 2) * nc * 64 + (rk - gq * CH) * 64
            _gt_dsc(xt_ptr + off.to(tl.int64), (pk >= 0).to(tl.int32))
def m10_wgmma_defs(ns):
 out = []
 for kind in ("rs", "rs_lo"):
  lo = kind == "rs_lo"
  dtype = "uint32_t dlo" if lo else "uint64_t db"
  out.append(f"template <int N> DI void wgmma_{kind}(float (&d)[N / 2], uint32_t a0, uint32_t a1, uint32_t a2, "
       f"uint32_t a3, {dtype}, int acc);\n")
  for n in sorted(set(ns)):
   na = n // 2
   regs = ", ".join(f"%{i}" for i in range(na))
   outs = ", ".join(f'"+f"(d[{i}])' for i in range(na))
   if lo:
    body = (f'"{{\\n .reg .pred p;\\n .reg .b32 hi;\\n .reg .b64 dd;\\n setp.ne.b32 p, %{na + 5}, 0;\\n"\n'
      f'    " mov.b32 hi, 0x40000040;\\n mov.b64 dd, {{%{na + 4}, hi}};\\n"\n'
      f'    " wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
      f'{{%{na}, %{na + 1}, %{na + 2}, %{na + 3}}}, dd, p, 1, 1, 0;\\n}}"')
    cons = '"r"(dlo)'
   else:
    body = (f'"{{\\n .reg .pred p;\\n setp.ne.b32 p, %{na + 5}, 0;\\n"\n'
      f'    " wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
      f'{{%{na}, %{na + 1}, %{na + 2}, %{na + 3}}}, %{na + 4}, p, 1, 1, 0;\\n}}"')
    cons = '"l"(db)'
   out.append(f"template <> DI void wgmma_{kind}<{n}>(float (&d)[{na}], uint32_t a0, uint32_t a1, uint32_t a2, "
        f"uint32_t a3, {dtype}, int acc) {{\n  asm volatile({body}\n    : {outs}\n"
        f'    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), {cons}, "r"(acc));\n}}\n')
 return "".join(out)
def m10_kernel_source(ns=M10_NS, mode=1, ring=M10_RING, extra=None, dev_dir=None):
 if M10_KERNEL_SRC is not None and dev_dir is None:
  dev, ker = M10_KERNEL_SRC
 else:
  d = dev_dir or _m10_os.path.dirname(_m10_os.path.abspath(__file__))
  dev = open(_m10_os.path.join(d, "m10dev.h")).read()
  ker = open(_m10_os.path.join(d, "m10_kernel.cu")).read()
 extra = dict(M10_DEFINES if extra is None else extra)
 msn = int(extra.get("MSN", 16))
 hdr = dev.replace("//@@WGMMA@@", m10_wgmma_defs([n for n in ns if n > msn] or [24]))
 cases = " ".join(f"M10_CASE({n})" for n in ns)
 cases_ms = " ".join(f"M10_CASE({n})" for n in ns if n <= msn)
 ncls = [0] + [min((n for n in ns if n >= 8 * k), default=0) for k in range(1, 17)]
 defs = (f"#define MODE {mode}\n#define RING ({ring})\n#define M10_CASES {cases}\n#define M10_CASES_MS {cases_ms}\n"
   f"#define M10_NCLS {', '.join(str(v) for v in ncls)}\n"
   + "".join(f"#define {k} {v}\n" for k, v in extra.items()))
 return defs + ker.replace('#include "m10dev_gen.h"', hdr)
def m10_tmap_2d(t, box_rows, box_cols):
 rows, cols = t.shape
 err, tm = _m10_cu.cuTensorMapEncodeTiled(
  _m10_cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(),
  [_m10_cu.cuuint64_t(cols), _m10_cu.cuuint64_t(rows)], [_m10_cu.cuuint64_t(t.stride(0) * t.element_size())],
  [_m10_cu.cuuint32_t(box_cols), _m10_cu.cuuint32_t(box_rows)], [_m10_cu.cuuint32_t(1), _m10_cu.cuuint32_t(1)],
  _m10_cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
  _m10_cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
  _m10_cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
  _m10_cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
 if int(err) != 0:
  raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
 return tm
class M10Params(_m10_ctypes.Structure):
    _fields_ = ([(nm, _m10_ctypes.c_uint64) for nm in
                 ("w13", "w2", "gs13", "gs2", "inter", "y", "chunks", "nchunks", "ctr", "done", "tl", "xt", "it",
                  "ids", "x", "w", "pw", "out", "gbar", "ccnt")]
                + [(nm, _m10_ctypes.c_int32) for nm in ("R", "bs", "local_start", "ksn")])
def rmv_prepare(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, ns=M10_NS, mode=1, ring=M10_RING, extra=None,
    dev_dir=None):
 dev = "cuda"
 st = {"ns": tuple(ns)}
 perm = m10_w13_perm(M10_D, dev)
 b13, b2 = [], []
 for e in range(M10_NE):
  a13 = w13[e].to(dev)[perm].contiguous()
  s13 = w13_sf[e].to(dev)[perm].contiguous()
  a2 = w2[e].to(dev).contiguous()
  s2 = w2_sf[e].to(dev).contiguous()
  if not (m10_scales_ok(s13) and m10_scales_ok(s2)):
   raise RuntimeError("rmv: an e4m3 block scale is not positive normal (decode assumes it)")
  b13.append(m10_stage_blobs(a13, s13))
  b2.append(m10_stage_blobs(a2, s2))
 st["w13b"] = torch.stack(b13).contiguous()
 st["w2b"] = torch.stack(b2).contiguous()
 del b13, b2
 st["gs13"] = w13_gs[:M10_NE].float().contiguous().to(dev)
 st["gs2"] = w2_gs[:M10_NE].float().contiguous().to(dev)
 st["pw"] = post_norm_w.contiguous().to(dev)
 st["xg"] = torch.zeros(64, M10_D, dtype=torch.bfloat16, device=dev)
 st["inter"] = torch.zeros(64, M10_D, dtype=torch.bfloat16, device=dev)
 st["y"] = torch.zeros(M10_ROWS_MAX, M10_D, dtype=torch.float32, device=dev)
 st["xt"] = torch.zeros(M10_ROWS_T * 32 * 128, dtype=torch.bfloat16, device=dev)
 st["it"] = torch.zeros(M10_ROWS_T * 32 * 128, dtype=torch.bfloat16, device=dev)
 st["chunks"] = torch.zeros(4 * 128, dtype=torch.int32, device=dev)
 st["nch"] = torch.zeros(1, dtype=torch.int32, device=dev)
 st["ctr"] = torch.zeros(1, dtype=torch.int32, device=dev)
 st["done"] = torch.zeros(128, dtype=torch.int32, device=dev)
 st["tl"] = torch.zeros(M10_SMS * 64 * 4, dtype=torch.int64, device=dev)
 st["tm_x"] = m10_tmap_2d(st["xg"], 8, 64)
 st["tm_i"] = m10_tmap_2d(st["inter"], 8, 64)
 ex = dict(M10_DEFINES if extra is None else extra)
 if int(ex.get("KS2", 1)) > 1 and int(ex.get("YZ", 0)) != 3:
  raise RuntimeError("rmv: K2 split-K needs YZ=3 (y rows of split chunks zeroed by the route kernel)")
 st["yz"], st["ksn"] = int(ex.get("YZ", 0)), int(ex.get("KSN", 0))
 st["ks2"], st["msn"] = int(ex.get("KS2", 1)), int(ex.get("MSN", 16))
 fns, mod, log = m10_compile(m10_kernel_source(ns, mode, ring, ex, dev_dir), ["m10_moe"])
 st["fn"], st["mod"], st["log"] = fns["m10_moe"], mod, log
 st["smem"] = ring + (2048 + 96 * 256 if (int(ex.get("PUB", 0)) or int(ex.get("PUBH", 0))) else 2048)
 _m10_ok(_m10_cu.cuFuncSetAttribute(st["fn"], _m10_cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            st["smem"]), "smem attr")
 _urb_src0 = m10_kernel_source(ns, mode, ring, ex, dev_dir) if _M10_URB_STATES else None
 for _uk, _ud in _M10_URB_STATES.items():
  try:
   fc, mc, lc = m10_compile(_m10e_rel_src(_m10_urb_src(_urb_src0, _ud), _uk), ["m10_moe"])
   _m10_ok(_m10_cu.cuFuncSetAttribute(fc["m10_moe"], _m10_cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
              st["smem"]), "smem attr (URB)")
   st[f"fn_urb{_uk}"], st[f"mod_urb{_uk}"], st[f"log_urb{_uk}"] = fc["m10_moe"], mc, lc
  except Exception as e:
   print(f"[d7] m10 URB{_uk} unavailable ({str(e).splitlines()[0][:160]!r}): URB{_uk} runs the base m10_moe", flush=True)
 st["ch"] = max(ns)
 ncls = [0] + [min((n for n in ns if n >= 8 * k), default=0) for k in range(1, 17)]
 st["ncls"] = torch.tensor(ncls + [0] * (32 - len(ncls)), dtype=torch.int32, device=dev)
 st["params"] = M10Params(*(st[k].data_ptr() for k in ("w13b", "w2b", "gs13", "gs2", "inter", "y", "chunks",
                "nch", "ctr", "done", "tl", "xt", "it")))
 st["params"].ksn = st["ksn"]
 st["argv"] = (_m10_ctypes.c_void_p * 3)(_m10_ctypes.addressof(st["params"]), st["tm_x"].getPtr(),
           st["tm_i"].getPtr())
 return st

_M10_URB = 1
_M10_URB_STATES = {1: {'URB': 1, 'URB_CMP': 1, 'URB_D0': 1, 'URB_RP': 1, 'URB_CZ': 1}}
_M10_URB_NAMES = {1: 'allcz'}
_M10E_REL = 1
_M10E_EDITS = (('DI void producer(const Params& p, const TmapT* tx, const TmapT* ti, uint32_t ring, Desc* desc, uint64_t* full,\n', '#ifndef M10E_N\n#define M10E_N(z) c_ncls[((z) + 7) >> 3]\n#endif\nDI void producer(const Params& p, const TmapT* tx, const TmapT* ti, uint32_t ring, Desc* desc, uint64_t* full,\n'), ('    const int4 ch = CHK(c);\n    const int n = c_ncls[(ch.z + 7) >> 3];\n    const int ks = KS_OF(n);\n    const int sz = ks * (WB + n * 256);', '    const int4 ch = CHK(c);\n    const int n = M10E_N(ch.z);\n    const int ks = KS_OF(n);\n    const int sz = ks * (WB + n * 256);'), ('                 int* pst = nullptr, int pw = 0, int u_first = -1) {\n  int head = 0, used = 0, i = 0, tail = 0, nprod = -1;\n', '                 int* pst = nullptr, int pw = 0, int u_first = -1, int pre_sz = 0) {\n  int head = pre_sz, used = pre_sz, i = pre_sz ? 1 : 0, tail = 0, nprod = -1;\n  int kskip = pre_sz;\n'), ('    const int kc0 = split ? kp * NK2 : 0, kc1 = split ? kc0 + NK2 : NKC;\n', '    const int kc0 = split ? kp * NK2 : 0, kc1 = split ? kc0 + NK2 : NKC;\n    const int kcs = kc0 + (kskip ? KS_OF(n) : 0);\n    kskip = 0;\n'), ('    for (int kc = kc0; kc < kc1; kc += ks) {\n', '    for (int kc = kcs; kc < kc1; kc += ks) {\n'), ('  if (!PROT && warp == NCW && lane == 0) u_first = atomicAdd(p.ctr, 1);\n  __syncthreads();\n#endif\n#endif\n', '  if (!PROT && warp == NCW && lane == 0) u_first = atomicAdd(p.ctr, 1);\n  __syncthreads();\n#endif\n#endif\n  int m10e_sz = 0;\n#if CHKSM && !RTE && !PROT && BTILE && !ZZ && !LMODE && BPROBE != 1\n  if (warp == NCW && lane == 0 && u_first >= 0 && u_first < 32 * nc) {\n    const int c = u_first >> 5, rb = u_first & 31;\n    const int4 ch = CHK(c);\n    const int n = M10E_N(ch.z);\n    const int ks = KS_OF(n);\n    const int sz = ks * (WB + n * 256);\n    const uint8_t* wsrc = p.w13 + (size_t)((ch.x * 32 + rb) * NKC) * WB;\n    szs[0] = sz;\n    desc[0] = Desc{0, (c << 8) | rb, n, 0};\n    const uint32_t fb = smem_u32(&full[0]);\n    mbar_expect_tx(fb, sz);\n    bulk_g2s_hint(smem_u32(sm), wsrc, ks * WB, fb, policy_evict_first());\n    bulk_g2s(smem_u32(sm) + ks * WB, p.xt + (size_t)128 * (32 * ch.w), ks * n * 256, fb);\n    m10e_sz = sz;\n  }\n#endif\n'), ('      if (!PROT) producer(p, &tx, &ti, ring, desc, full, empty, szs, k2off, 32 * nc + acc2, nc, nullptr, nullptr, 0, u_first);\n', '      if (!PROT) producer(p, &tx, &ti, ring, desc, full, empty, szs, k2off, 32 * nc + acc2, nc, nullptr, nullptr, 0, u_first, m10e_sz);\n'), ('    uint4* dst = reinterpret_cast<uint4*>(p.it + (size_t)128 * (32 * CHK(c).w + rb * n));\n    const int nch = n * 16;\n', '    uint4* dst = reinterpret_cast<uint4*>(p.it + (size_t)128 * (32 * CHK(c).w + rb * n));\nasm volatile("");\n    const int nch = n * 16;\n'), ('    SR ra, rb2;\n    constexpr int WQ = (WGQ > 1 && N <= WGQN) ? WGQ : 1;\n', '    SR ra, rb2;\nasm volatile("");\n    constexpr int WQ = (WGQ > 1 && N <= WGQN) ? WGQ : 1;\n'), ('            if ((kmask & need_bits) != need_bits) nanosleep(32);\n', '            if ((kmask & need_bits) != need_bits) nanosleep(32);\nasm volatile("" ::: "memory");\n'))
_M10E_NCONTIG = '#define M10_NCLS 0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 0, 0, 0, 0, 0, 0\n'

def _m10e_code_lines(src):
 out, cur, i, n, blk, q = [], [], 0, len(src), False, None
 while i < n:
  c = src[i]
  if blk:
   if c == "*" and i + 1 < n and src[i + 1] == "/":
    blk, i = False, i + 2
    continue
   if c == "\n":
    out.append("".join(cur))
    cur = []
   i += 1
   continue
  if q:
   cur.append(c)
   if c == "\\" and i + 1 < n:
    cur.append(src[i + 1])
    i += 2
    continue
   if c == q:
    q = None
   elif c == "\n":
    out.append("".join(cur[:-1]))
    cur, q = [], None
   i += 1
   continue
  if c == "/" and i + 1 < n and src[i + 1] == "/":
   j = src.find("\n", i)
   i = n if j < 0 else j
   continue
  if c == "/" and i + 1 < n and src[i + 1] == "*":
   blk, i = True, i + 2
   continue
  if c in "\"'":
   q = c
  if c == "\n":
   out.append("".join(cur))
   cur = []
  else:
   cur.append(c)
  i += 1
 out.append("".join(cur))
 return [x.strip() for x in out]
def _m10e_src(src):
 for old, new in _M10E_EDITS:
  lines = src.split("\n")
  code = _m10e_code_lines(src)
  nz = [k for k, c in enumerate(code) if c]
  want = [c for c in _m10e_code_lines(old) if c]
  hits = [j for j in range(len(nz) - len(want) + 1) if all(code[nz[j + t]] == want[t] for t in range(len(want)))]
  assert len(hits) == 1, ("m10e anchor", len(hits), old[:60])
  a, b = nz[hits[0]], nz[hits[0] + len(want) - 1]
  rep = new[:-1] if new.endswith("\n") else new
  src = "\n".join(lines[:a] + [rep] + lines[b + 1:])
 if any(c == _M10E_NCONTIG.strip() for c in _m10e_code_lines(src)):
  src = src.replace("#ifndef M10E_N\n", "#define M10E_N(z) ((((z) + 7) >> 3) << 3)\n#ifndef M10E_N\n", 1)
 return src
def _m10e_rel_src(s, uk):
 if not _M10E_REL:
  return s
 try:
  return _m10e_src(s)
 except Exception as e:
  print(f"[d7] M10EARLY unavailable ({str(e).splitlines()[0][:160]!r}): URB{uk} runs WITHOUT M10EARLY", flush=True)
  return s

_URB_DEFS_ANCHOR = "#ifndef WGD\n"
_URB_DEFS_NEW = r"""#ifndef URB
#define URB 0
#endif
#ifndef URB_CMP
#define URB_CMP 0
#endif
#ifndef URB_D0
#define URB_D0 0
#endif
#ifndef URB_RP
#define URB_RP 0     // URB: running mbarrier offsets / parity across slots
#endif
#ifndef URB_U2
#define URB_U2 0     // URB: lean mma.sync slot loop unrolled by slot PAIRS with compile-time barrier offsets (i0 % 4 == 0)
#endif
#ifndef URB_U2N
#define URB_U2N 16
#endif
#ifndef URB_U2L
#define URB_U2L 0    // URB_U2: compute the next pair's barrier base / parity where used (fewer live registers in slot A)
#endif
#ifndef URB_CZ
#define URB_CZ 0
#endif
#ifndef URB_EZ
#define URB_EZ 0
#endif
#ifndef URB_D0L
#define URB_D0L 0    // URB_D0: per-stage descriptor = constant high word | (32-bit D0L + (off >> 4)) (no 64-bit carry adds)
#endif
#ifndef URB_CHECK
#define URB_CHECK 0  // URB gate builds: trap if a unit's first slot index breaks the i0 % 4 == 0 invariant U2 relies on
#endif
#ifndef WGD
"""

_URB_HELPER_ANCHOR = "template <int N, int NST>\nDI void unit_loop("
_URB_HELPER_NEW = r"""#if URB
// M8X URB U1: the producer's allocation rule for the next ring slot of the same unit (slots of one unit are allocated
// back to back by one producer turn; a slot that would cross RING starts at 0)
template <int N> DI uint32_t urb_next_off(uint32_t off) {
  constexpr uint32_t SZ = (uint32_t)(KS_OF(N) * (WB + N * 256));
  const uint32_t nx = off + SZ;
#if URB_CMP
  return nx > (uint32_t)RING - SZ ? 0u : nx;
#else
  return nx + SZ > (uint32_t)RING ? 0u : nx;
#endif
}
#define URB_M ((uint32_t)((SD - 1) << 3))   // barrier byte-offset mask (SD 8-byte mbarriers per array)
#endif
template <int N, int NST>
DI void unit_loop("""


_URB_MSL_OFF_OLD = "    uint32_t off = desc[i0 & (SD - 1)].off;\n"
_URB_MSL_OFF_NEW = r"""    uint32_t off = desc[i0 & (SD - 1)].off;
#if URB && C112F == 7
#if URB_CZ

    // ucode = (phase << 30) | (split << 29) | (kp << 26) | (c << 8) | rb has bit 31 clear, but it is read from smem (desc)
    const uint32_t urb_cz = (uint32_t)ucode >> 31;
#else
    const uint32_t urb_cz = c112_zero();
#endif
#endif
#if URB && (URB_RP || URB_U2)
    const uint32_t urb_fb = smem_u32(&full[0]), urb_eb = smem_u32(&empty[0]);
#endif
#if URB && URB_RP && !URB_U2
    uint32_t urb_go = (uint32_t)(i0 & (SD - 1)) << 3;    // current slot's barrier byte offset
    uint32_t urb_par = (uint32_t)((i0 + 1) / SD) & 1u;   // parity of the next slot's full barrier
#endif
#if URB && URB_U2

    // slots of a pair (j even, j + 1) share one 16-entry barrier block: offsets pa / pa + 8, same parity
#if URB_CHECK
    if (i0 & 3) __trap();
#endif
    uint32_t urb_pa = (uint32_t)(i0 & (SD - 1)) << 3;    // barrier byte offset of the pair's first slot
    uint32_t urb_pp = (uint32_t)(i0 / SD) & 1u;
#endif
"""
_URB_MSL_WAIT_OLD = r"""              const int gn = gi + 1;
              mbar_wait(smem_u32(&full[gn & (SD - 1)]), (gn >> 4) & 1);
              noff = desc[gn & (SD - 1)].off;
"""
_URB_MSL_WAIT_NEW = r"""#if URB && URB_RP && !URB_U2
              mbar_wait(urb_fb + ((urb_go + 8u) & URB_M), urb_par);   // M8X URB RP
#else
              const int gn = gi + 1;
              mbar_wait(smem_u32(&full[gn & (SD - 1)]), (gn >> 4) & 1);
#endif
#if URB
              noff = urb_next_off<N>(off);            // M8X URB U1
#else
              noff = desc[gn & (SD - 1)].off;
#endif
"""
_URB_MSL_REL_OLD = "            empty_arrive(smem_u32(&empty[gi & (SD - 1)]) + (x & c112_zero()), lane);\n"
_URB_MSL_REL_NEW = r"""#if URB && URB_RP && !URB_U2
            empty_arrive(urb_eb + urb_go + (x & urb_cz), lane);
#elif URB
            empty_arrive(smem_u32(&empty[gi & (SD - 1)]) + (x & urb_cz), lane);
#else
            empty_arrive(smem_u32(&empty[gi & (SD - 1)]) + (x & c112_zero()), lane);
#endif
"""
_URB_MSL_END_OLD = "      off = noff;\n    }\n#if URB && URB_U2\n    }\n#endif\n"
_URB_MSL_END_NEW = r"""      off = noff;
#if URB && URB_RP && !URB_U2
      urb_go = (urb_go + 8u) & URB_M;               // next slot becomes current
      if (urb_go == URB_M) urb_par ^= 1u;           // the slot after it starts a new phase
#endif
    }
#if URB && URB_U2
    }
#endif
"""


_URB_RS_INIT_OLD = "    uint32_t wsink = 0;\n"
_URB_RS_INIT_NEW = r"""    uint32_t wsink = 0;
#if URB && URB_D0
    // M8X URB U2 (D0 form): descriptor of (ring + KS * WB + off + sub * N * 256) = D0 + ((off + sub * N * 256) >> 4)
    const uint64_t urb_D0 = (0x40000040ull << 32) + 0x10000u + (uint64_t)((ring + KS * WB) >> 4);
    const uint32_t urb_D0L = 0x10000u + ((ring + KS * WB) >> 4);   // (D0L form: 32-bit low word, constant high word)
#endif
#if URB && URB_RP
    const uint32_t urb_fb = smem_u32(&full[0]), urb_eb = smem_u32(&empty[0]);
    uint32_t urb_go = (uint32_t)(i0 & (SD - 1)) << 3;    // current slot's barrier byte offset
    uint32_t urb_par = (uint32_t)((i0 + 1) / SD) & 1u;   // parity of the next slot's full barrier
#endif
"""
_URB_RS_DLO_OLD = r"""      const uint32_t dlo = (((ring + cur.off + KS * WB + sub * (N * 256)) & 0x3FFFF) >> 4) | 0x10000u;
      const uint32_t sp0 = m9_scale_pair(cur.sw, 0), sp1 = m9_scale_pair(cur.sw, 1);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
"""
_URB_RS_DLO_NEW = r"""#if URB && URB_RP
      if (sub == 0 && s > 0) {                      // M8X URB RP: a new slot becomes current
        urb_go = (urb_go + 8u) & URB_M;
        if (urb_go == URB_M) urb_par ^= 1u;
      }
#endif
#if URB && URB_D0 && URB_D0L
      const uint64_t urb_d64 = (0x40000040ull << 32) | (uint64_t)(urb_D0L + ((cur.off + sub * (N * 256)) >> 4));   // D0L
#elif URB && URB_D0
      const uint64_t urb_d64 = urb_D0 + (uint64_t)((cur.off + sub * (N * 256)) >> 4);   // M8X URB U2 (D0 form)
#elif URB
      const uint64_t urb_d64 = (0x40000040ull << 32) |
                               ((((ring + cur.off + KS * WB + sub * (N * 256)) & 0x3FFFF) >> 4) | 0x10000u);   // M8X URB U2
#else
      const uint32_t dlo = (((ring + cur.off + KS * WB + sub * (N * 256)) & 0x3FFFF) >> 4) | 0x10000u;
#endif
      const uint32_t sp0 = m9_scale_pair(cur.sw, 0), sp1 = m9_scale_pair(cur.sw, 1);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
"""


_URB_RS_WAIT_OLD = r"""            const int gn = gi + 1;
            const long long cw0 = TL ? clock64() : 0;
            mbar_wait(smem_u32(&full[gn & (SD - 1)]), (gn >> 4) & 1);
            if (TL) g_cw += clock64() - cw0;
"""
_URB_RS_WAIT_NEW = r"""#if URB && URB_RP && URB_RS_SITE
            const long long cw0 = TL ? clock64() : 0;
            mbar_wait(urb_fb + ((urb_go + 8u) & URB_M), urb_par);   // M8X URB RP
            if (TL) g_cw += clock64() - cw0;
#else
            const int gn = gi + 1;
            const long long cw0 = TL ? clock64() : 0;
            mbar_wait(smem_u32(&full[gn & (SD - 1)]), (gn >> 4) & 1);
            if (TL) g_cw += clock64() - cw0;
#endif
"""
_URB_RS_REL_OLD = r"""        if (!WDRAIN && kb == WQ - 1 && s > 0 && sub == 0)   // the previous slot's last wgmma has completed
          empty_arrive(smem_u32(&empty[(gi - 1) & (SD - 1)]), lane);
"""
_URB_RS_REL_NEW = r"""        if (!WDRAIN && kb == WQ - 1 && s > 0 && sub == 0)   // the previous slot's last wgmma has completed
#if URB && URB_RP
          empty_arrive(urb_eb + ((urb_go - 8u) & URB_M), lane);   // M8X URB RP
#else
          empty_arrive(smem_u32(&empty[(gi - 1) & (SD - 1)]), lane);
#endif
"""
_URB_RS_FIN_OLD = "    if (!WDRAIN) empty_arrive(smem_u32(&empty[(i0 + (nst - 1) / KS) & (SD - 1)]), lane);\n"
_URB_RS_FIN_NEW = r"""#if URB && URB_RP
    if (!WDRAIN) empty_arrive(urb_eb + urb_go, lane);   // M8X URB RP: the unit's last slot is current
#else
    if (!WDRAIN) empty_arrive(smem_u32(&empty[(i0 + (nst - 1) / KS) & (SD - 1)]), lane);
#endif
"""
_URB_NXT_OLD = "            nxt.off = desc[gn & (SD - 1)].off;\n"
_URB_NXT_NEW = r"""#if URB
            nxt.off = urb_next_off<N>(cur.off);     // M8X URB U1
#else
            nxt.off = desc[gn & (SD - 1)].off;
#endif
"""
_URB_RS_CALL_OLD = r"""          wgmma_rs_lo<N>(acc, a[kb & (NAB - 1)][0], a[kb & (NAB - 1)][1], a[kb & (NAB - 1)][2], a[kb & (NAB - 1)][3],
                         dlo + (kb >> 2) * (N * 8) + (kb & 3) * 2, (s | kb) != 0);
"""
_URB_RS_CALL_NEW = r"""#if URB
          wgmma_rs<N>(acc, a[kb & (NAB - 1)][0], a[kb & (NAB - 1)][1], a[kb & (NAB - 1)][2], a[kb & (NAB - 1)][3],
                      urb_d64 + (uint64_t)((kb >> 2) * (N * 8) + (kb & 3) * 2), (s | kb) != 0);   // M8X URB U2
#else
          wgmma_rs_lo<N>(acc, a[kb & (NAB - 1)][0], a[kb & (NAB - 1)][1], a[kb & (NAB - 1)][2], a[kb & (NAB - 1)][3],
                         dlo + (kb >> 2) * (N * 8) + (kb & 3) * 2, (s | kb) != 0);
#endif
"""
_URB_RS_WGD_OLD = "                    (0x40000040ull << 32) | (uint32_t)(dlo + (kb >> 2) * (N * 8) + (kb & 3) * 2), (s | kb) != 0);\n"
_URB_RS_WGD_NEW = r"""#if URB
                    urb_d64 + (uint64_t)((kb >> 2) * (N * 8) + (kb & 3) * 2), (s | kb) != 0);
#else
                    (0x40000040ull << 32) | (uint32_t)(dlo + (kb >> 2) * (N * 8) + (kb & 3) * 2), (s | kb) != 0);
#endif
"""


def _URB_rs_wait_sites(src):
 i_ws = src.index("    uint32_t wsink = 0;\n")
 j = src.index(_URB_RS_WAIT_OLD, i_ws)
 assert src.count(_URB_RS_WAIT_OLD) == 2, src.count(_URB_RS_WAIT_OLD)
 head, tail = src[:j], src[j:]
 head = head.replace(_URB_RS_WAIT_OLD, _URB_RS_WAIT_NEW.replace("URB_RS_SITE", "0"))
 tail = tail.replace(_URB_RS_WAIT_OLD, _URB_RS_WAIT_NEW.replace("URB_RS_SITE", "1"), 1)
 return head + tail


_URB_EPI1_OLD = "    epi_k1<N>(p, acc, c, rb, wg, ltid, stg);       // (PUBH && !PUBH_LATEW: the main loop waited at the unit start)\n"
_URB_EPI1_NEW = r"""#if URB && URB_EZ
    epi_k1<N>(p, acc, c, rb, wg ^ (int)((uint32_t)ucode >> 31), ltid ^ (int)((uint32_t)ucode >> 31), stg);   // M8X URB EZ
#else
    epi_k1<N>(p, acc, c, rb, wg, ltid, stg);       // (PUBH && !PUBH_LATEW: the main loop waited at the unit start)
#endif
"""
_URB_EPI2_OLD = "    epi_k2<N>(p, acc, c, rb, wg, ltid, split);\n"
_URB_EPI2_NEW = r"""#if URB && URB_EZ
    epi_k2<N>(p, acc, c, rb, wg ^ (int)((uint32_t)ucode >> 31), ltid ^ (int)((uint32_t)ucode >> 31), split);   // M8X URB EZ
#else
    epi_k2<N>(p, acc, c, rb, wg, ltid, split);
#endif
"""
_URB_EDITS = [
 ("defs", _URB_DEFS_ANCHOR, _URB_DEFS_NEW, 1),
 ("helper", _URB_HELPER_ANCHOR, _URB_HELPER_NEW, 1),
 ("msl_off", _URB_MSL_OFF_OLD, _URB_MSL_OFF_NEW, 1),
 ("msl_wait", _URB_MSL_WAIT_OLD, _URB_MSL_WAIT_NEW, 1),
 ("msl_rel", _URB_MSL_REL_OLD, _URB_MSL_REL_NEW, 1),
 ("msl_end", _URB_MSL_END_OLD, _URB_MSL_END_NEW, 1),
 ("rs_init", _URB_RS_INIT_OLD, _URB_RS_INIT_NEW, 1),
 ("rs_dlo", _URB_RS_DLO_OLD, _URB_RS_DLO_NEW, 1),
 ("rs_rel", _URB_RS_REL_OLD, _URB_RS_REL_NEW, 1),
 ("rs_fin", _URB_RS_FIN_OLD, _URB_RS_FIN_NEW, 1),
 ("rs_call", _URB_RS_CALL_OLD, _URB_RS_CALL_NEW, 1),
 ("rs_wgd", _URB_RS_WGD_OLD, _URB_RS_WGD_NEW, 1),
 ("nxt", _URB_NXT_OLD, _URB_NXT_NEW, 3),
 ("epi1", _URB_EPI1_OLD, _URB_EPI1_NEW, 1),
 ("epi2", _URB_EPI2_OLD, _URB_EPI2_NEW, 1),
]


_URB_MSL_LOOP_HEAD = "#pragma unroll 1\n    for (int j = 0; j < nsl; ++j) {\n      const int gi = i0 + j;\n      uint32_t noff = off;\n"
_URB_MSL_LOOP_TAIL = "      off = noff;\n    }\n"
_URB_MSL_NEXT_OLD = "            } else if (j + 1 < nsl) {               // stage 0 of the next slot\n"
_URB_MSL_NEXT_NEW = "            } else if (h == 0 || jj + 2 < nsl) {    // stage 0 of the next slot (M8X URB U2: h 0 always)\n"
_URB_MSL_WAIT_U2 = ("#if URB_U2L\n"
      "              {                                           // M8X URB U2 (late form: no pair-top values)\n"
      "                const uint32_t wo = h ? ((urb_pa + 16u) & URB_M) : urb_pa + 8u;\n"
      "                mbar_wait(urb_fb + wo, h ? (urb_pp ^ (wo == 0u ? 1u : 0u)) : urb_pp);\n"
      "              }\n"
      "#else\n"
      "              mbar_wait(urb_fb + (h ? urb_pn : urb_pa + 8u), h ? urb_pnp : urb_pp);   // M8X URB U2\n"
      "#endif\n"
      "              noff = urb_next_off<N>(off);\n")
_URB_MSL_REL_U2 = "            empty_arrive(urb_eb + urb_pa + 8u * h + (x & urb_cz), lane);   // M8X URB U2\n"


def _URB_msl_u2(src):
 i = src.index("    constexpr int nsl = nst / 2;\n")
 a = src.index(_URB_MSL_LOOP_HEAD, i)
 b = src.index(_URB_MSL_LOOP_TAIL, a) + len(_URB_MSL_LOOP_TAIL)
 loop = src[a:b]
 body = loop[len(_URB_MSL_LOOP_HEAD):-len(_URB_MSL_LOOP_TAIL)]
 for old, new in ((_URB_MSL_NEXT_OLD, _URB_MSL_NEXT_NEW), (_URB_MSL_WAIT_OLD, _URB_MSL_WAIT_U2), (_URB_MSL_REL_OLD, _URB_MSL_REL_U2)):
  assert body.count(old) == 1, old[:60]
  body = body.replace(old, new)
 u2 = ("#if URB && URB_U2\n"
    "    if constexpr (N <= URB_U2N) {\n"
    "#pragma unroll 1\n"
    "    for (int jj = 0; jj < nsl; jj += 2) {           // M8X URB U2: one iteration = a slot pair\n"
    "#if !URB_U2L\n"
    "      const uint32_t urb_pn = (urb_pa + 16u) & URB_M;              // next pair's barrier base\n"
    "      const uint32_t urb_pnp = urb_pp ^ (urb_pn == 0u ? 1u : 0u);  // its parity\n"
    "#endif\n"
    "#pragma unroll\n"
    "      for (int h = 0; h < 2; ++h) {\n"
    "      const int j = jj + h;\n"
    "      const int gi = i0 + j;\n"
    "      (void)gi;\n"
    "      uint32_t noff = off;\n"
    + body +
    "      off = noff;\n"
    "      }\n"
    "#if URB_U2L\n"
    "      urb_pa = (urb_pa + 16u) & URB_M;\n"
    "      urb_pp ^= (urb_pa == 0u ? 1u : 0u);\n"
    "#else\n"
    "      urb_pa = urb_pn;\n"
    "      urb_pp = urb_pnp;\n"
    "#endif\n"
    "    }\n"
    "    } else {\n"
    "#endif\n")

 return src[:a] + u2 + loop + "#if URB && URB_U2\n    }\n#endif\n" + src[b:]


def _URB_m10_urb_src(src):
 src = _URB_msl_u2(src)
 src = _URB_rs_wait_sites(src)
 for name, old, new, cnt in _URB_EDITS:
  n = src.count(old)
  assert n == cnt, f"URB anchor {name}: found {n}, expected {cnt}"
  src = src.replace(old, new)
 return src


def _URB_with_urb(src, defs):
 if isinstance(defs, int):
  defs = {"URB": defs}
 return "".join(f"#define {k} {int(v)}\n" for k, v in defs.items()) + _URB_m10_urb_src(src)
def _m10_urb_src(src, defs):
 return _URB_with_urb(src, defs)

def m10_launch(st, pdl):
 cfg = _m10_cu.CUlaunchConfig()
 cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = M10_SMS, 1, 1
 cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 640, 1, 1
 cfg.sharedMemBytes = st["smem"]
 cfg.hStream = torch.cuda.current_stream().cuda_stream
 if pdl:
  at = _m10_cu.CUlaunchAttribute()
  at.id = _m10_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
  at.value.programmaticStreamSerializationAllowed = 1
  cfg.attrs = [at]
  cfg.numAttrs = 1
 else:
  cfg.numAttrs = 0
 fn = st["fn"]
 if _M10_URB:
  if _M10_URB not in _M10_URB_STATES:
   raise RuntimeError(f"m10_launch: _M10_URB={_M10_URB} not in {sorted(_M10_URB_STATES)}")
  fn = st.get(f"fn_urb{_M10_URB}", st["fn"])
 _m10_ok(_m10_cu.cuLaunchKernelEx(cfg, fn, _m10_ctypes.addressof(st["argv"]), 0), "cuLaunchKernelEx(m10)")
_RMV_ROUTE = _m10_os.environ.get("D7_RMV_ROUTE", "bt3")
_RMV_ROUTE_TOK = _RMV_ROUTE == "tok"
_M10_RF = 5
_M10_RF_WARPS = 2
_GT_FIN = 5
def _pbuf_mk2(st):




 r = st.get("rmv") if isinstance(st, dict) else None
 if r is None:
  return []
 out = []
 for v in ("ship", "finp", "finp16", "finpd", "finpd3", "finpd4"):
  out.append(("m10:finalize", v, "y", r["y"].data_ptr()))
  if v in ("finpd3", "finpd4"):
   out += [("m10:finalize", v, f, r[k].data_ptr()) for f, k in (("xt", "xt"), ("rf_rank", "rf_rank"), ("rf_tab", "rf_tab"))]
 return out
def rmv_run_d7(st, p, ids, w, ls_dev, g, hd=None, pdl=True, late=False, rf=False):
 bs = p.shape[0]
 R = bs * 8
 dev = p.device
 pos = torch.empty(R, dtype=torch.int32, device=dev)
 ksn = st["ksn"] if bs <= M10_KSPLIT_MAX_BS else 0
 st["params"].ksn = ksn
 if rf and not st.pop("rf_fresh", False):
  raise RuntimeError("RF2: topk_route_v5 did not run for this call")
 st.pop("rf_fresh", None)
 if rf:
  m10_rf_gather_v5[(R + 1,)](p, g, st["rf_rank"], st["rf_tab"], st["ncls"], st["nch"], st["chunks"], pos, st["xt"], st["y"],
           st["done"], st["ctr"], R, ksn, K=M10_D, CH=st["ch"], MAXC=128, KS2=st["ks2"], MSN=st["msn"],
           YZ3=(st["yz"] == 3), EPS=1e-5, PDL=pdl, launch_pdl=pdl, V7=_M10_RF == 5, num_warps=4)
 elif _RMV_ROUTE == "bt3":
  m10_route_bt3[(R + 1,)](ids, p, pos, st["chunks"], st["nch"], st["done"], st["ctr"], st["xt"], st["ncls"], R,
        ls_dev, g, RMAX=max(64, triton.next_power_of_2(R)), NE=M10_NE, CH=st["ch"], MAXC=128,
        K=M10_D, PDL=pdl, launch_pdl=pdl, EPS=1e-5, LATE=late, num_warps=4, y_ptr=st["y"],
        YZ3=(st["yz"] == 3), ksn=ksn, KS2=st["ks2"], MSN=st["msn"])
 elif _RMV_ROUTE_TOK and st["yz"] != 3:
  m10_route_tok[(bs,)](ids, p, pos, st["chunks"], st["nch"], st["done"], st["ctr"], st["xt"], st["ncls"], R,
        ls_dev, g, RMAX=max(64, triton.next_power_of_2(R)), NE=M10_NE, CH=st["ch"], MAXC=128,
        K=M10_D, PDL=pdl, launch_pdl=pdl, EPS=1e-5, num_warps=8)
 else:
  m10_route_bt[(R,)](ids, p, pos, st["chunks"], st["nch"], st["done"], st["ctr"], st["xt"], st["ncls"], R,
         0, RMAX=max(64, triton.next_power_of_2(R)), NE=M10_NE, CH=st["ch"], MAXC=128,
         K=M10_D, BK=1024, PDL=pdl, launch_pdl=pdl, ls_ptr=ls_dev, g_ptr=g, LS_DEV=True,
         PRENORM=True, EPS=1e-5, LATE=late, num_warps=4, y_ptr=st["y"],
         YZ3=(st["yz"] == 3), ksn=ksn, KS2=st["ks2"], MSN=st["msn"])
 m10_launch(st, pdl)
 out = torch.empty(bs, M10_D, dtype=torch.bfloat16, device=dev)
 if _GT_FIN:
  m10_finalize_p[(bs,)](st["y"], pos, w, st["pw"], out, H=M10_D, EPS=1e-8, PDL=pdl, launch_pdl=pdl, num_warps=(8, 8, 16, 8, 8, 8)[_GT_FIN],
         DO=_GT_FIN >= 3, p_ptr=p, rk_ptr=st["rf_rank"], tab_ptr=st["rf_tab"], xt_ptr=st["xt"], ncls_ptr=st["ncls"],
         CH=st["ch"], DPX=_GT_FIN >= 4 and rf, h_ptr=hd if hd is not None else p, DH=_GT_FIN == 5 and rf and hd is not None,
         HH=hd.shape[1] if hd is not None else 8192)
 else:
  m10_finalize[(bs,)](st["y"], pos, w, st["pw"], out, H=M10_D, EPS=1e-8, PDL=pdl, launch_pdl=pdl, num_warps=8)
 return out
def _m10_rf_topk(st, logits, bias, ids, tw, ls_dev, T):
 topk_route_v5[(T,)](logits, bias, ids, tw, ls_dev, st["rf_cnt"], st["rf_arr"], st["rf_rank"], st["ncls"], st["rf_tab"],
      st["nch"], T, NE=256, K=8, MULT=0.1767766952966369, NLOC=M10_NE, CH=st["ch"], num_warps=_M10_RF_WARPS, DLG=_GT_FIN == 5)
 st["rf_fresh"] = True
_MOE_PKG = os.environ.get("D1_MOE_PKG", "m9")
_MOE_DIR = os.environ.get("D1_MOE_DIR", {"m9": "m9f"}.get(_MOE_PKG, _MOE_PKG))
if _MOE_PKG == "m9":
 os.environ.setdefault("M2D_CFG", "1:8,1,4,3,2,0,0,0,0,1,0,1,2;8:8,1,4,3,1,0,0,0,0,1,0,1,2;"
          "16:8,2,4,3,1,0,0,0,0,1,0,1,2;"
          "64:8,2,4,3,1,0,0,0,0,1,0,1,2;999:16,2,4,2,1,0,0,0,0,1,0,1,2")
else:
 os.environ.setdefault("M2D_CFG", "8:8,1,6,3;16:8,2,6,3;64:8,2,6,3;999:16,3,6,2")
H = 8192
D = 4096
NE = 32
TK = 128
PROJ = ("qkv_gate", "o", "router", "pooler", "unpooler")
PDL = os.environ.get("D1_PDL", "1") == "1"
_PG = PDL and os.environ.get("D1_PDL_GLUE", "1") == "1"
_PP = PDL and os.environ.get("D1_PDL_PROJ", "1") == "1"
_PM = PDL and os.environ.get("D1_PDL_MOE", "1") == "1"
_PK = PDL and os.environ.get("D1_PDL_TOPK", "0") == "1"
MOE_IMPL = os.environ.get("D1_MOE", "m2")
M9_ON = MOE_IMPL == "m2" and os.environ.get("D7_M9", "0") == "1"
FORK = os.environ.get("D1_FORK", "1") == "1"
GLUE2 = os.environ.get("D6_GLUE", "2") == "2"
CUG = int(os.environ.get("D6_CUGLUE", "2"))
CUG_TMAX = int(os.environ.get("D6_CUG_TMAX", "32"))
PDL_FULL_T = set(int(x) for x in os.environ.get("D1_PDL_ATTN_FULLT", "32").split(",") if x)
R1EARLY = set(int(x) for x in os.environ.get("D6_R1EARLY", "").split(",") if x)
SPLIT = os.environ.get("D6_SPLIT", "1") == "1"
RCFG = {int(k): tuple(int(x) for x in v.split(",")) for k, v in
  (item.split(":") for item in os.environ.get("D6_RCFG", "16:64,128,22,3,4").split(";") if item)}
_M8R = os.environ.get("D7_M8", "1-512")
M8_LO, M8_HI = (int(_M8R.split("-")[0]), int(_M8R.split("-")[1])) if "-" in _M8R else (1, 0)
JT = os.environ.get("D7_JT", "0") == "1"
RMD_ON = os.environ.get("D7_RMD", "1") == "1"
RMV_MIN = int(os.environ.get("D7_RMV", "64"))
RMV_LATE = os.environ.get("D7_RMV_LATE", "0") == "1"
_RMV_PLAN = os.environ.get("D7_RMV_PLAN", "1") == "1"
_PREROUTE = os.environ.get("D7_PREROUTE", "1") == "1"
def _rmv_has_plan():
 try:
  rmv_plan_d7
  return True
 except (NameError, AttributeError):
  return False
JT_MARGIN = float(os.environ.get("D7_JT_MARGIN", "0.03"))
def _jt_bucket(*a, **k):
 raise RuntimeError('trimmed')
def _coef(gate):
 w = gate.float() / 0.3
 beta = torch.sigmoid(w)
 return torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3)).contiguous(), beta.contiguous()
def prepare(weights):
 _C12_ENC.clear()
 _set_pdl(_PP)
 if os.environ.get("D1_OFULL", "0") == "1":
  for b in (1, 8):
   if TABLE.get(("o", b), (None,))[0] == "c12":
    TABLE[("o", b)] = ("c12", (8, 64, 2, 8))
 st = {"proj": _proj_prepare({k: weights[k] for k in PROJ + (("pre_expert_norm",) if _PRENORM else ())})}
 for b, cfg in RCFG.items():
  if _ACTIVE.get(("router", b)) and _ACTIVE[("router", b)][0] == "gl":
   _ACTIVE[("router", b)] = ("gl", cfg)
 for (_sl, _st), (_ss, _sw) in _STW_REL.items():
  _sa = _ACTIVE.get((_sl, _st))
  if _sa and _sa[0] == "c12" and int(_sa[1][3]) != _ss:
   if not _c12_prepare(st["proj"], weights, _sl, _st, tuple(_sa[1][:3]) + (_ss,)):
    print(f"[d7] RELW c12:{_sl}:T{_st} alternate unavailable -> ship at every window", flush=True)
 if MOE_IMPL == "m1":
  perm = torch.cat([torch.cat([torch.arange(32 * j, 32 * j + 32), D + torch.arange(32 * j, 32 * j + 32)])
        for j in range(2 * D // 64)]).cuda()
  c13, s13, c2, s2 = [], [], [], []
  for e in range(NE):
   a = encode_fp4(weights["w13"][e][perm].contiguous(), weights["w13_sf"][e][perm].contiguous(), TK)
   b = encode_fp4(weights["w2"][e].contiguous(), weights["w2_sf"][e].contiguous(), TK)
   assert a is not None and b is not None
   c13.append(a[0]); s13.append(a[1]); c2.append(b[0]); s2.append(b[1])
  st["c13"], st["s13"] = torch.cat(c13).contiguous(), torch.cat(s13).contiguous()
  st["c2"], st["s2"] = torch.cat(c2).contiguous(), torch.cat(s2).contiguous()
  st["gs13"] = weights["w13_gs"].float().contiguous()
  st["gs2"] = weights["w2_gs"].float().contiguous()
 st["al1"], st["be1"] = _coef(weights["attn_residual_gate"])
 try:
  st["front"] = _fp_fp_prepare(weights["o"], weights["pooler"], weights["router"], weights["router_bias"])
  if st["front"] is not None:
   global _fp_NSX_PRE
   _fp_NSX_PRE = int(os.environ.get("D7_FP_NSX", "5"))
   _fp_compile(os.environ.get("D7_FP_TS", "0") == "1")
   if os.environ.get("D7_FP_TS", "0") == "1":
    st["front_ts"] = torch.zeros(132 * 16, dtype=torch.int64, device="cuda")
 except Exception as _e:
  print(f"fp: disabled ({repr(_e)[:200]})", flush=True)
  st["front"] = None
 if st["front"] is not None and _AT_D1NF_PREP:
  try:
   _at_d1nf_prepare(os.environ.get("D7_FP_TS", "0") == "1")
   _AT_D1NF_ST["ok"] = True
  except Exception as _e3:
   print(f"at2 d1nf: off ({repr(_e3)[:160]})", flush=True)
 print(f"fp: {'on' if st['front'] is not None else 'off'} (llatt {_FP_LLATT})", flush=True)
 st["s1pub_flag"] = torch.zeros(1, dtype=torch.int32, device="cuda")
 st["s1pub_gen"] = torch.zeros(1, dtype=torch.int32, device="cuda")
 _fpcl_prepare(st)
 st["al2"], st["be2"] = _coef(weights["ffn_residual_gate"])
 try:
  _at_a4d32_prepare()
 except Exception as _e9c:
  print(f"[a4d] CL8 unavailable ({repr(_e9c)[:120]}); d32s keeps the ship a4d", flush=True)
 for k in ("pre_ffn_norm", "router_bias", "pre_expert_norm", "post_expert_norm", "post_ffn_norm",
     "next_pre_attn_norm"):
  st[k] = weights[k].contiguous()
 try:
  _at_llh_prepare()
 except Exception as _e9l:
  print(f"[a4d] LLH unavailable ({repr(_e9l)[:120]}); d1s keeps the ship a4d", flush=True)
 if M9_ON:
  st["m2"] = m2_prepare(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"],
          weights["w2_sf"], weights["w2_gs"], weights["post_expert_norm"])
 if CUG:
  _cg_compile(_cg_defs())
 st["m8"] = None
 if M8_LO <= M8_HI:
  try:
   st["m8"] = _m8_prepare_tensors(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"],
             weights["w2_sf"], weights["w2_gs"], weights["post_expert_norm"])
   for _k in ("pflag", "pgen", "pdone"):
    st["m8"][_k] = torch.zeros(1, dtype=torch.int32, device="cuda")
   ls0 = torch.zeros(1, dtype=torch.int32, device="cuda")
   for t in sorted({M8_LO, M8_HI} | {t for t in (1, 2, 4, 8, 9, 16, 24, 32, 33, 40, 48, 63, 64, 128, 256)
             if M8_LO <= t <= M8_HI}):
    x0 = torch.zeros(t, D, dtype=torch.bfloat16, device="cuda")
    ids0 = torch.arange(t * 8, device="cuda").view(t, 8).remainder(NE).to(torch.int32)
    m8_d7_run(st["m8"], x0, ids0, torch.full((t, 8), 0.125, device="cuda"), ls0)
   st["m8_t8e"] = None
   _t8ts = [t for t in (8, 16) if M8_LO <= t <= M8_HI]
   if _t8ts:
    try:
     _c8 = _t8e_m8_copy(st["m8"])
     for _t in _t8ts:
      _x8 = torch.zeros(_t, D, dtype=torch.bfloat16, device="cuda")
      _i8 = torch.arange(_t * 8, device="cuda").view(_t, 8).remainder(NE).to(torch.int32)
      for _sq in (None, torch.zeros(_t, D // 32, device="cuda")):
       m8_d7_run(_c8, _x8, _i8, torch.full((_t, 8), 0.125, device="cuda"), ls0, ssq=_sq)
     torch.cuda.synchronize()
     st["m8_t8e"] = _c8
    except Exception as _e8c:
     st["m8_t8e"] = None
     print(f"[t8e] T8E-B unavailable (own m8 copy failed: {repr(_e8c)[:120]}): ship topk", flush=True)
   torch.cuda.synchronize()
  except Exception as e:
   print(f"[d7] M8 unavailable ({str(e).splitlines()[0][:160]!r}): M9 serves every token count", flush=True)
   st["m8"] = None
 st["rmv"] = None
 st["dl_step"] = torch.zeros(1, dtype=torch.int32, device="cuda")
 if RMV_MIN > 0:
  try:
   st["rmv"] = rmv_prepare(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"],
          weights["w2_sf"], weights["w2_gs"], weights["post_expert_norm"])
   ls0 = torch.zeros(1, dtype=torch.int32, device="cuda")
   _r = st["rmv"]
   _r["rf_cnt"] = torch.zeros(64, dtype=torch.int32, device="cuda")
   _r["rf_arr"] = torch.zeros(1, dtype=torch.int32, device="cuda")
   _r["rf_rank"] = torch.full((M10_ROWS_MAX,), -1, dtype=torch.int32, device="cuda")
   _r["rf_tab"] = torch.zeros(64 * 8, dtype=torch.int32, device="cuda")
   for t in sorted({max(RMV_MIN, 34), 64, 128, 256} - {t for t in (64, 128, 256) if t < RMV_MIN}):
    x0 = torch.zeros(t, D, dtype=torch.bfloat16, device="cuda")
    ids0 = torch.arange(t * 8, device="cuda").view(t, 8).remainder(NE).to(torch.int32)
    w0, rf0 = torch.full((t, 8), 0.125, device="cuda"), False
    if _M10_RF in (2, 4, 5) and FORK:
     lg0 = torch.full((t, 256), -60.0, device="cuda")
     lg0.scatter_(1, ids0.long(), (60.0 - 0.5 * torch.arange(8, device="cuda", dtype=torch.float32)).expand(t, 8).contiguous())
     ids0, w0 = torch.empty_like(ids0), torch.empty(t, 8, dtype=torch.float32, device="cuda")
     _m10_rf_topk(_r, lg0, st["router_bias"], ids0, w0, ls0, t)
     rf0 = _M10_RF in (4, 5)
    rmv_run_d7(st["rmv"], x0, ids0, w0, ls0, st["pre_expert_norm"], pdl=_PG, late=RMV_LATE, rf=rf0,
         hd=torch.zeros(t, 8192, dtype=torch.bfloat16, device="cuda") if rf0 else None)
   torch.cuda.synchronize()
  except Exception as e:
   print(f"[d7] rmv unavailable ({str(e).splitlines()[0][:160]!r}): M9 serves every token count", flush=True)
   st["rmv"] = None
 if _RF1 and not (FORK and _M10_RF in (2, 4, 5) and st.get("rmv") is not None):
  print("mk2 rf1: off -> side-stream router (RF2 route not live)", flush=True)
 st["rmd"] = None
 if RMD_ON:
  try:
   st["rmd"] = rmd_prepare(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"],
          weights["w2_sf"], weights["w2_gs"], weights["post_expert_norm"])
   ls0 = torch.zeros(1, dtype=torch.int32, device="cuda")
   x0 = torch.zeros(1, D, dtype=torch.bfloat16, device="cuda")
   ids0 = torch.arange(8, device="cuda").view(1, 8).to(torch.int32)
   rmd_d7_run(st["rmd"], x0, ids0, torch.full((1, 8), 0.125, device="cuda"), ls0)
   if _RMDBACK and 128 <= st["rmd"]["G"] <= 160 and st["rmd"]["builds"][1]["d"].get("BACK"):
    st["rmd"]["bk_up"] = weights["unpooler"][:1024].contiguous()
   torch.cuda.synchronize()
  except Exception as e:
   print(f"[d7] rmd unavailable ({str(e).splitlines()[0][:160]!r}): M9 serves T=1", flush=True)
   st["rmd"] = None
 st["jt_pick"] = {}
 if JT and st["m8"] is not None:
  try:
   st["jt_pick"] = _jt_moe(st)
  except Exception as e:
   print(f"[d7-jt] tuner failed ({str(e).splitlines()[0][:160]!r}): M9 everywhere", flush=True)
   st["jt_pick"] = {}
  if not any(v == "m8" for v in st["jt_pick"].values()):
   st["m8"] = None
   torch.cuda.empty_cache()
 _ggr_prepare(st)
 _t8e_prep_rel(st)
 if _GT_RESID:
  _gt_warm(st)
 st["compiled"] = {}
 for t in ((1, 8, 16, 32, 128, 256, 257) if MOE_IMPL == "m1" else ()):
  p = torch.zeros(t, D, dtype=torch.bfloat16, device="cuda")
  ids = torch.arange(t * 8, device="cuda").view(t, 8).remainder(NE).to(torch.int32)
  w = torch.full((t, 8), 0.125, device="cuda")
  _moe(st, p, ids, w, torch.zeros(1, dtype=torch.int32, device="cuda"))
 torch.cuda.synchronize()
 if _TRIGW8 or _TW8_PREP:
  _tw8_prepare(st, weights)
  if _TSW or _TSW_PREP:
   _tsw_prepare(st, weights)
 if _CAPFIX & 2:
  import gc as _gc
  _gc.collect()
 if st.get("m8") is None:
  print("[d7] M8FB: M8 unavailable -> T < RMV_MIN served by rmv (padded to RMV_MIN rows)" if st.get("rmv") is not None
     else "[d7] M8FB: M8 and rmv unavailable -> no MoE path below RMV_MIN", flush=True)
 return st
def _moe_chunked(st, p, ids, tw, ls, T, dev):
 n = -(-T // 512)
 bounds = [(i * T) // n for i in range(n + 1)]
 outs = []
 for a, b in zip(bounds[:-1], bounds[1:]):
  pc, ic, wc = p[a:b], ids[a:b].contiguous(), tw[a:b].contiguous()
  if st.get("rmv") is not None and RMV_MIN <= b - a:
   outs.append(rmv_run_d7(st["rmv"], pc, ic, wc, ls, st["pre_expert_norm"], pdl=_PG, late=RMV_LATE))
  else:
   xn = torch.empty(b - a, D, dtype=torch.bfloat16, device=dev)
   prenorm_kernel[(b - a,)](pc, st["pre_expert_norm"], xn, K=D, EPS=1e-5, PDL=_PG, launch_pdl=_PG, num_warps=8)
   outs.append(m8_d7_run(st["m8"], xn, ic, wc, ls))
 return torch.cat(outs)
def _proj(st, layer, x, n):
 return _proj_kernel_fn({"x": x, "config": {"layer": layer, "n": n}}, st["proj"])
def _moe(*a, **k):
 raise RuntimeError('trimmed')
_JT_SCALE = {8: 0.045, 16: 0.085, 32: 0.08}
def _jt_moe(*a, **k):
 raise RuntimeError('trimmed')





import ctypes as _fp_ctypes
from cuda.bindings import driver as _fp_cu
from cuda.bindings import nvrtc as _fp_nvrtc
ctypes = _fp_ctypes
_fp_C12M_B0 = 56
_fp_ESC_N = 16
_fp_NCTA = 132

_fp_FP_SRC = r"""
typedef unsigned short bf16_t;
typedef unsigned int u32;
typedef unsigned long long u64;
#define NCTA 132
#define NST 2                       /* o: stages per row block (K = 1024) */
#define SB 12288
#define SLOT 12416                   
#define NSX 5                        
#ifndef NSX_PRE
#define NSX_PRE 5                   /* pooler stages prefetched pre-wait (<= NSX) */
#endif
#define NSLOT 15
#ifndef REL_MODE
#define REL_MODE 6
#endif
#define NGRP 103                     
#define PRB 256                    /* pooler row blocks */
#define RRB 32                      /* router row blocks (hi 16 + lo 16) */
#define GRB (RRB + PRB)
#define PSPR 16                     /* pooler stages per row block (K = 8192) */
#define TST (GRB * PSPR)              /* global stage list: router 512 then pooler 4096 */
#define H 8192
#define D 4096
#define KD 1024
#define B0 56
#define OFF_X0 (10 * SLOT)                       
#define NRBO 5                       
#define OFF_U1 (OFF_X0 + NSX * SLOT)             
#define OFF_U2 (OFF_U1 + 16384 + 16)             
#define OFF_AT (OFF_U1 + 32768 + 128)            
#define OFF_XS (OFF_AT + 2048)                   
#define OFF_MB (OFF_XS + 256)                   /* mbarriers: full[15] empty[15] obar ow pre */
#define OFF_SC (OFF_MB + 512)                   /* scalars (mbarrier area 512 B: 33 barriers) */
#define OFF_RD (OFF_SC + 512)                    
#define OFF_PS (OFF_RD + 1024)                  /* stash: P1 / P2 of up to 3 pooler segments [3][16][2] + router [32] */
#define OFF_TK (OFF_PS + 512)                    
#define OFF_E1 (OFF_TK + 2048)                   
#define SMEM_BYTES (OFF_E1 + 1088)

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mma_bf16(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void st_ll(u64* p, u32 payload, u32 gen) {
  const u64 w = ((u64)gen << 32) | (u64)payload;
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ u64 ld_ll(const u64* p) {
  u64 w;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w) : "l"(p) : "memory");
  return w;
}
__device__ __forceinline__ float bf2f(bf16_t v) { return __uint_as_float(((u32)v) << 16); }
__device__ __forceinline__ bf16_t f2bf(float f) { u32 u = __float_as_uint(f); u += 0x7FFFu + ((u >> 16) & 1u); return (bf16_t)(u >> 16); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void mbar_init(u32 a, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 a, u32 tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 a, u32 ph) {
  u32 done = 0;
  while (!done)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(done) : "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma1d_ef(u32 dst, const void* src, u32 n, u32 mbar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(n), "r"(mbar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma1d(u32 dst, const void* src, u32 n, u32 mbar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(n), "r"(mbar) : "memory");
}
#ifdef CL_XD
#define FPK_CPAR , u32 C
#define FPK_CARG , Cr
#else
#define FPK_CPAR
#define FPK_CARG
#endif
__device__ __forceinline__ void dec_a(const uint4& c0, const uint4& c1, const uint4& c2, int s, u32 M FPK_CPAR, u32 (&a)[4]) {
  const u32 L = s == 0 ? c0.x : s == 1 ? c0.z : s == 2 ? c1.x : c1.z;
  const u32 Lp = s == 0 ? c0.y : s == 1 ? c0.w : s == 2 ? c1.y : c1.w;
  const u32 F = s == 0 ? c2.x : s == 1 ? c2.y : s == 2 ? c2.z : c2.w;
#ifndef CL_XD
  const u32 C = 0x01010101u * B0;
#endif
  const u32 ha = (F & M) | C, hb = (__funnelshift_r(F, F, 4) & M) | C;
  a[0] = __byte_perm(L, ha, 0x5140); a[1] = __byte_perm(L, ha, 0x7362);
  a[2] = __byte_perm(Lp, hb, 0x5140); a[3] = __byte_perm(Lp, hb, 0x7362);
}
__device__ __forceinline__ u32 slot_off(int s) { return s < NSX ? OFF_X0 + s * SLOT : (s - NSX) * SLOT; }


__device__ void get_moments(const u64* mom, u32 gen, float* scal, int tid, int warp, int lane) {
  u64 wv[2];
#pragma unroll
  for (int q = 0; q < 2; ++q) wv[q] = (tid + 256 * q < NGRP * 4) ? ld_ll(mom + tid + 256 * q) : ((u64)gen << 32);
  int polls = 0;
  while (true) {
    bool all = true;
#pragma unroll
    for (int q = 0; q < 2; ++q) if ((u32)(wv[q] >> 32) != gen) all = false;
    if (all) break;
    if (++polls > (1 << 22)) asm volatile("trap;");
    __nanosleep(64);
#pragma unroll
    for (int q = 0; q < 2; ++q) if ((u32)(wv[q] >> 32) != gen) wv[q] = ld_ll(mom + tid + 256 * q);
  }
  float v = 0.f;
#pragma unroll
  for (int q = 0; q < 2; ++q) if (tid + 256 * q < NGRP * 4) v += __uint_as_float((u32)wv[q]);
  v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 8); v += __shfl_xor_sync(0xffffffffu, v, 16);
  if (lane < 4) scal[24 + warp * 4 + lane] = v;
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (tid < 4) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) acc += scal[24 + w * 4 + tid];
    scal[16 + tid] = acc;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
}

extern "C" __global__ void __launch_bounds__(320, 1) fp_k(
    const unsigned char* __restrict__ owq, const int* __restrict__ oesc, const unsigned char* __restrict__ pwq,
    const int* __restrict__ pesc, const unsigned char* __restrict__ rwq, const int* __restrict__ resc,
    const bf16_t* att, const float* __restrict__ x, const float* __restrict__ al1,
    const float* __restrict__ be1, const bf16_t* __restrict__ wpf, const float* __restrict__ rbias, u64* u2ll, u64* mom,
    u64* fix, u32* fpc, int* ocl, u64* attll, u64* lgll, float* s1_out, bf16_t* h_out, bf16_t* p_out, int* ids_out, float* tw_out,
    int oB, int pB, int rBh, int rBl, int pdl, int llatt, u64* ts, int s1e, int* pflag) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x;
  const u32 s0 = smem_u32(sm);
  const u32 mb_full = s0 + OFF_MB, mb_empty = mb_full + NSLOT * 8, mb_obar = mb_empty + NSLOT * 8, mb_ow = mb_obar + 8;
  const u32 mb_pre = mb_ow + 8;
  const u32 mb_att = mb_pre + 8;
  float* scal = (float*)(sm + OFF_SC);
  u32* gsh = (u32*)(sm + OFF_SC + 504);
  const int nr = cta < RRB ? PSPR : 0;                                             // router stages: whole row block cta
  const int pa = 2 * (((TST / 2) * cta) / NCTA) - PSPR * min(cta, RRB);            // pooler stage range [pa, pb), in PAIRS
  const int pbe = 2 * (((TST / 2) * (cta + 1)) / NCTA) - PSPR * min(cta + 1, RRB);
  const int nps = nr + (pbe - pa);
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { mbar_init(mb_full + s * 8, 1); mbar_init(mb_empty + s * 8, 8); }
    mbar_init(mb_obar, 8);
#ifdef CL_XD
    *(u32*)(sm + OFF_SC + 448) = 0x01010101u * B0;
    *(int*)(sm + OFF_SC + 452) = nr;
#endif
    mbar_init(mb_ow, 1);
    mbar_init(mb_pre, 8);
    mbar_init(mb_att, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    { u32 c0; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(c0) : "l"(fpc) : "memory"); gsh[0] = c0 + 1u; }
    if (cta == 0) ocl[(gsh[0] + 1u) & 1u] = 0;
    gsh[1] = ((s1e & 32) && cta >= 116) ? 512u
           : (u32)atomicAdd(ocl + (gsh[0] & 1u), NRBO);
#ifdef STAMP
    ts[cta * 16 + 0] = gtime();
#endif
  }
  __syncthreads();
  const u32 gen = gsh[0];
  const int orb0 = (int)gsh[1];
  const int onrb = orb0 >= 512 ? 0 : (512 - orb0 < NRBO ? 512 - orb0 : NRBO);
  if (warp == 8) {
    // ================= producer warp (lane 0 issues): o weights, then the pooler ring =================
    if (lane == 0) {
      u64 pol_ef;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
      mbar_wait(mb_pre, 0);
      const bool opcap = (s1e & 128) != 0;
      const int capo = opcap ? min(onrb, (s1e >> 24) & 7) : onrb, capp = opcap ? min((s1e >> 27) & 7, NSX_PRE) : nps;
      if (onrb > 0) mbar_expect(mb_ow, onrb * (NST * SB + NST * 128));
      const u64 tpace0 = gtime();
      const u32 pace = (s1e & 65536) ? (u32)(((s1e >> 17) & 7) + 1) * 256u : 0u;
#pragma unroll 1
      for (int q = 0; q < capo; ++q) {
        if (pace) { int sp = 0; while (gtime() - tpace0 < (u64)q * pace) { __nanosleep(64); if (++sp > (1 << 20)) break; } }
        tma1d(s0 + q * (NST * SB), owq + (size_t)(orb0 + q) * (NST * SB), NST * SB, mb_ow);
      }
      if (onrb > 0) tma1d(s0 + NRBO * NST * SB, (const unsigned char*)oesc + (size_t)orb0 * (NST * 128), onrb * NST * 128, mb_ow);
      for (int i = 0; i < nps; ++i) {
        const int s = i % NSLOT, use = i / NSLOT;
        if (i == 0 && (s1e & 0x800000) && onrb > 0) mbar_wait(mb_ow, 0);
        if (opcap && i == capp) {                     // v47 OPCAP: att ready -> the deferred o row blocks first, then the stages
          mbar_wait(mb_att, 0);
          for (int q = capo; q < onrb; ++q) tma1d(s0 + q * (NST * SB), owq + (size_t)(orb0 + q) * (NST * SB), NST * SB, mb_ow);
        }
        if (use > 0) mbar_wait(mb_empty + s * 8, (use - 1) & 1);
        else if (s >= NSX_PRE) mbar_wait(mb_obar, 0);
        const bool rt = i < nr;
        const int lg = rt ? cta * PSPR + i : pa + (i - nr);
        mbar_expect(mb_full + s * 8, SLOT);
        tma1d_ef(s0 + slot_off(s), (rt ? rwq : pwq) + (size_t)lg * SB, SB, mb_full + s * 8, pol_ef);
        tma1d_ef(s0 + slot_off(s) + SB, (const unsigned char*)(rt ? resc : pesc) + (size_t)lg * 128, 128, mb_full + s * 8, pol_ef);
      }
      if (pdl && (s1e & 16)) {   // v43 LATE TRIGGER: when the consumers release stage nps - L (L 1..14: not released yet here)
        const int Lt = min(max((s1e >> 8) & 255, 1), 14);
        const int st = max(nps - Lt, 0);
        mbar_wait(mb_empty + (st % NSLOT) * 8, (st / NSLOT) & 1);
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
    }
    return;
  }
  if (warp == 9) {

    // v37 (fp_v36 published 10 us after the last router logits, s1e10.log: the hint poll ran ~1.8 us rounds, and scores /



    //  - one counter word (ocl[3]: each router CTA adds 1 after its 32 logit units, s1e & 1 only; target 32 (pflag + 1))

    if (cta != 0 || !(s1e & 1)) return;
#ifdef PSTAMP
    u64* pt = ts + 132 * 16;
    const long long c0 = clock64();
    if (lane == 0) pt[0] = gtime();
#endif
    int pubs;
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(pubs) : "l"(pflag) : "memory");
    const int tgt = 32 * (pubs + 1);                // this call's router publications complete the count
    float rb8[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) rb8[q] = rbias[lane * 8 + q];
    float* tb = (float*)(sm + OFF_TK);
    float* tsc = tb + 256;
    int* cand = (int*)(sm + OFF_E1);
    int* selw = cand + 256;
    float rf = 0.f, rs = 0.f;
    u64 w[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) w[j] = (u64)gen << 32;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      int real;
      asm volatile("mov.b32 %0, %1;" : "=r"(real) : "r"(pass));
      if (real) {
        {
          u64 wv[16];
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            const int u = (j >> 1) * 32 + lane + 256 * (j & 1);
            wv[j] = u < NGRP * 4 ? ld_ll(mom + u) : ((u64)gen << 32);
          }
          int polls = 0;
          while (true) {
            bool all = true;
#pragma unroll
            for (int j = 0; j < 16; ++j) if ((u32)(wv[j] >> 32) != gen) all = false;
            if (__all_sync(0xffffffffu, all)) break;
            if (++polls > (1 << 22)) asm volatile("trap;");
            __nanosleep(512);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
              const int u = (j >> 1) * 32 + lane + 256 * (j & 1);
              if ((u32)(wv[j] >> 32) != gen) wv[j] = ld_ll(mom + u);
            }
          }
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int vw = 0; vw < 8; ++vw) {
            const int u0 = vw * 32 + lane;
            float v = 0.f;
            if (u0 < NGRP * 4) v += __uint_as_float((u32)wv[2 * vw]);
            if (u0 + 256 < NGRP * 4) v += __uint_as_float((u32)wv[2 * vw + 1]);
            v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 8); v += __shfl_xor_sync(0xffffffffu, v, 16);
            const float p0 = __shfl_sync(0xffffffffu, v, 0), p1 = __shfl_sync(0xffffffffu, v, 1);
            const float p2 = __shfl_sync(0xffffffffu, v, 2), p3 = __shfl_sync(0xffffffffu, v, 3);
            acc[0] += p0; acc[1] += p1; acc[2] += p2; acc[3] += p3;
          }
          rf = rsqrtf(acc[0] * (1.0f / H) + 1e-8f);
          rs = rsqrtf((acc[1] + 2.0f * rf * acc[2] + rf * rf * acc[3]) * (1.0f / H) + 1e-5f);
        }
#ifdef PSTAMP
        if (lane == 0) pt[1] = clock64() - c0;
#endif
        {
          const int* cnt = ocl + 3;
          int k0, k1, k2, k3, polls = 0;
          asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(k0) : "l"(cnt) : "memory"); __nanosleep(128);
          asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(k1) : "l"(cnt) : "memory"); __nanosleep(128);
          asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(k2) : "l"(cnt) : "memory"); __nanosleep(128);
          asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(k3) : "l"(cnt) : "memory");
          while (true) {
            if (k0 - tgt >= 0) break;
            __nanosleep(128); asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(k0) : "l"(cnt) : "memory");
            if (k1 - tgt >= 0) break;
            __nanosleep(128); asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(k1) : "l"(cnt) : "memory");
            if (k2 - tgt >= 0) break;
            __nanosleep(128); asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(k2) : "l"(cnt) : "memory");
            if (k3 - tgt >= 0) break;
            __nanosleep(128); asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(k3) : "l"(cnt) : "memory");
            if (++polls > (1 << 22)) asm volatile("trap;");
          }
        }
#ifdef PSTAMP
        if (lane == 0) pt[2] = clock64() - c0;
#endif
#pragma unroll
        for (int j = 0; j < 32; ++j) w[j] = ld_ll(lgll + j * 32 + lane);
        int polls = 0;
        while (true) {
          bool all = true;
#pragma unroll
          for (int j = 0; j < 32; ++j) if ((u32)(w[j] >> 32) != gen) all = false;
          if (__all_sync(0xffffffffu, all)) break;
          if (++polls > (1 << 22)) asm volatile("trap;");
          __nanosleep(64);
#pragma unroll
          for (int j = 0; j < 32; ++j) if ((u32)(w[j] >> 32) != gen) w[j] = ld_ll(lgll + j * 32 + lane);
        }
#ifdef PSTAMP
        if (lane == 0) { pt[3] = clock64() - c0; pt[10] = polls; }
#endif
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float vh = __uint_as_float((u32)w[j]), vl = __uint_as_float((u32)w[j + 16]);
        const float p2h = __shfl_down_sync(0xffffffffu, vh, 1), p2l = __shfl_down_sync(0xffffffffu, vl, 1);


        const float ah = __fmaf_rn(rf, p2h, vh);
        const float al = __fmaf_rn(rf, p2l, vl);
        const float lg = __fmaf_rn(rs, al, __fmul_rn(rs, ah));
        const float sc = 1.0f / (1.0f + __expf(-lg * 0.1767766952966369f));
        if (!(lane & 1)) tsc[16 * j + (lane >> 1)] = sc;
      }
      __syncwarp();
#ifdef PSTAMP
      if (real && lane == 0) pt[4] = clock64() - c0;
#endif

      float bv[8];
#pragma unroll
      for (int q = 0; q < 8; ++q) { bv[q] = tsc[lane * 8 + q] + rb8[q]; tb[lane * 8 + q] = bv[q]; }
      float mx = bv[0];
#pragma unroll
      for (int q = 1; q < 8; ++q) mx = fmaxf(mx, bv[q]);
      int rk = 0;
#pragma unroll
      for (int o = 0; o < 32; ++o) {
        const float m2 = __shfl_sync(0xffffffffu, mx, o);
        rk += (m2 > mx) | ((m2 == mx) & (o < lane));
      }
      const float T8 = __shfl_sync(0xffffffffu, mx, __ffs(__ballot_sync(0xffffffffu, rk == 7)) - 1);
      int C = 0;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const bool c = bv[q] >= T8;
        const unsigned bal = __ballot_sync(0xffffffffu, c);
        if (c) cand[C + __popc(bal & ((1u << lane) - 1u))] = lane * 8 + q;
        C += __popc(bal);
      }
      __syncwarp();
      if (C <= 32) {
        const int e = lane < C ? cand[lane] : 0;
        const float ve = lane < C ? tb[e] : 0.f;
        int r = 0;
#pragma unroll 4
        for (int cj = 0; cj < C; ++cj) {
          const int f = __shfl_sync(0xffffffffu, e, cj);
          const float vf = __shfl_sync(0xffffffffu, ve, cj);
          r += (vf > ve) | ((vf == ve) & (f < e));
        }
        if (lane < C && r < 8) selw[r] = e;
      } else {
        for (int ci = lane; ci < C; ci += 32) {
          const int e = cand[ci];
          const float ve = tb[e];
          int r = 0;
          for (int cj = 0; cj < C; ++cj) {
            const int f = cand[cj];
            const float vf = tb[f];
            r += (vf > ve) | ((vf == ve) & (f < e));
          }
          if (r < 8) selw[r] = e;
        }
      }
      __syncwarp();
#ifdef PSTAMP
      if (real && lane == 0) pt[5] = clock64() - c0;
#endif
      float tot = 0.f;
#pragma unroll
      for (int r = 0; r < 8; ++r) tot += tsc[selw[r]];
      const int idk = selw[lane & 7];
      const float twk = tsc[idk] / (tot + 1e-15f);
      if (real) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {                 // lane 0 stores all 16 words: its release below covers them
          const int ir = __shfl_sync(0xffffffffu, idk, r);
          const float wr = __shfl_sync(0xffffffffu, twk, r);
          if (lane == 0) { ids_out[r] = ir; tw_out[r] = wr; }
        }
#ifdef PSTAMP
        if (lane == 0) pt[6] = clock64() - c0;
#endif
        if (lane == 0) {
          asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(pflag) : "memory");
          atomicAdd(fpc, 1u);
#ifdef STAMP
          ts[cta * 16 + 13] = gtime();
#endif
#ifdef PSTAMP
          pt[7] = clock64() - c0;                     // DEBUG: release issued
#endif
        }
      }
      __syncwarp();
    }
    return;
  }

  #if defined(CL_OZ)
  u32 cl_oz; asm volatile("mov.u32 %0, 0;" : "=r"(cl_oz));
#endif
  bf16_t* u1s = (bf16_t*)(sm + OFF_U1);
  bf16_t* u2s = (bf16_t*)(sm + OFF_U2);
  // pre-wait: al1 x of the claimed o rows (u1 is built after the o phase: off the pre-wait path)
  const int r = tid;
  const bool rok = r < onrb * 16;
  const int orow = orb0 * 16 + r;
  float ax = 0.f, b1v = 0.f, g1v = 1.f;
  if (rok) { ax = al1[orow] * x[orow]; b1v = be1[orow]; g1v = 1.0f + bf2f(wpf[orow]); }
  asm volatile("" :: "f"(ax), "f"(b1v), "f"(g1v));
  __syncwarp();
  if (lane == 0) mbar_arrive(mb_pre);
#ifdef STAMP
  if (tid == 0) ts[cta * 16 + 7] = gtime();
#endif
#ifdef U1P
  {

    u64* u1ll = u2ll + 4096;
    if (orb0 < 8 * NRBO) {
      const int e4 = (orb0 / NRBO) * 256 + tid;
      const float4 xv = ((const float4*)x)[e4], av = ((const float4*)al1)[e4];
      const uint2 wv = ((const uint2*)wpf)[e4];
      const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xFFFF0000u);
      const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xFFFF0000u);
      const u32 p0 = (u32)f2bf(av.x * (1.0f + w0) * xv.x) | ((u32)f2bf(av.y * (1.0f + w1) * xv.y) << 16);
      const u32 p1 = (u32)f2bf(av.z * (1.0f + w2) * xv.z) | ((u32)f2bf(av.w * (1.0f + w3) * xv.w) << 16);
      st_ll(u1ll + 2 * e4, p0, gen);
      st_ll(u1ll + 2 * e4 + 1, p1, gen);
    }
    u64 w1u[16];
#pragma unroll
    for (int q = 0; q < 16; ++q) w1u[q] = ld_ll(u1ll + tid + 256 * q);
    int polls = 0;
    while (true) {
      bool all = true;
#pragma unroll
      for (int q = 0; q < 16; ++q) if ((u32)(w1u[q] >> 32) != gen) all = false;
      if (all) break;
      if (++polls > (1 << 22)) asm volatile("trap;");
      __nanosleep(64);
#pragma unroll
      for (int q = 0; q < 16; ++q) if ((u32)(w1u[q] >> 32) != gen) w1u[q] = ld_ll(u1ll + tid + 256 * q);
    }
#pragma unroll
    for (int q = 0; q < 16; ++q) ((u32*)u1s)[tid + 256 * q] = (u32)w1u[q];
  }
#else
  {
    float4 xv[8], av[8];
    uint2 wv[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      xv[q] = ((const float4*)x)[tid + 256 * q];
      av[q] = ((const float4*)al1)[tid + 256 * q];
      wv[q] = ((const uint2*)wpf)[tid + 256 * q];
    }
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float w0 = __uint_as_float(wv[q].x << 16), w1 = __uint_as_float(wv[q].x & 0xFFFF0000u);
      const float w2 = __uint_as_float(wv[q].y << 16), w3 = __uint_as_float(wv[q].y & 0xFFFF0000u);
      const u32 p0 = (u32)f2bf(av[q].x * (1.0f + w0) * xv[q].x) | ((u32)f2bf(av[q].y * (1.0f + w1) * xv[q].y) << 16);
      const u32 p1 = (u32)f2bf(av[q].z * (1.0f + w2) * xv[q].z) | ((u32)f2bf(av[q].w * (1.0f + w3) * xv[q].w) << 16);
      *(uint2*)((u32*)u1s + 2 * (tid + 256 * q)) = make_uint2(p0, p1);
    }
  }
#endif
#ifdef STAMP
  if (tid == 0) ts[cta * 16 + 12] = gtime();
#endif
  if (llatt) {
    u64 w0 = ld_ll(attll + tid), w1 = ld_ll(attll + 256 + tid);
    int polls = 0;
    while ((u32)(w0 >> 32) != gen || (u32)(w1 >> 32) != gen) {
      if (++polls > (1 << 22)) asm volatile("trap;");
      __nanosleep(64);
      if ((u32)(w0 >> 32) != gen) w0 = ld_ll(attll + tid);
      if ((u32)(w1 >> 32) != gen) w1 = ld_ll(attll + 256 + tid);
    }
    ((u32*)(sm + OFF_AT))[tid] = (u32)w0;
    ((u32*)(sm + OFF_AT))[256 + tid] = (u32)w1;
#ifdef STAMP
    if (tid == 0) ts[cta * 16 + 1] = gtime();
#endif
  } else {
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
#ifdef STAMP
    if (tid == 0) ts[cta * 16 + 1] = gtime();
#endif
    if (tid < 128) {
      uint4 v;
      asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(att + tid * 8));
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(s0 + OFF_AT + tid * 16), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    }
  }
  if (pdl > (s1e & 16) && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if ((s1e & 128) && tid == 0) mbar_arrive(mb_att);   // v47 OPCAP: att is in smem -> the producer may stream the rest of o
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (onrb > 0) mbar_wait(mb_ow, 0);
#ifdef STAMP
  if (tid == 0) ts[cta * 16 + 9] = gtime();
#endif
  u32 M;
  asm volatile("mov.b32 %0, 0x87878787;" : "=r"(M));
#ifdef CL_XD
  u32 Cr;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(Cr) : "r"(s0 + OFF_SC + 448));
#endif
  const int g = lane >> 2, cq = lane & 3;

  float oacc[NRBO][4];
#pragma unroll
  for (int rb = 0; rb < NRBO; ++rb)
#pragma unroll
    for (int q = 0; q < 4; ++q) oacc[rb][q] = 0.f;
  if (!((s1e & 32) && onrb == 0)) {
#ifdef CL_OUNROLL1
#pragma unroll 1
#else
#pragma unroll
#endif
  for (int i = 0; i < NST; ++i) {
    u32 bf[8];
    const u32 ad = s0 + OFF_AT + (i * 512 + warp * 64 + 8 * (lane >> 3)) * 2;
    ldsm4(ad, bf[0], bf[1], bf[2], bf[3]);
    ldsm4(ad + 64, bf[4], bf[5], bf[6], bf[7]);
    uint4 c0[NRBO], c1[NRBO], c2[NRBO];
#pragma unroll
    for (int rb = 0; rb < NRBO; ++rb) {
      const u32 base = s0 + (rb * NST + i) * SB + warp * 1536 + lane * 16;
      c0[rb] = lds128(base); c1[rb] = lds128(base + 512); c2[rb] = lds128(base + 1024);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      u32 A[NRBO][4];
#pragma unroll
      for (int rb = 0; rb < NRBO; ++rb) dec_a(c0[rb], c1[rb], c2[rb], s, M FPK_CARG, A[rb]);
#pragma unroll
      for (int rb = 0; rb < NRBO; ++rb) mma_bf16(oacc[rb], A[rb][0], A[rb][1], A[rb][2], A[rb][3], bf[2 * s], bf[2 * s + 1]);
    }
  }
  uint4 oe[NRBO * NST];
#pragma unroll
  for (int st = 0; st < NRBO * NST; ++st) oe[st] = lds128(s0 + NRBO * NST * SB + st * 128 + warp * 16);
#pragma unroll
  for (int st = 0; st < NRBO * NST; ++st) {
    const uint4 e = st < onrb * NST ? oe[st] : make_uint4(0, 0, 0, 0);
    if ((e.y | e.w) != 0u) {
      const int rb = st / NST, i = st % NST;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const u32 ew = q ? e.z : e.x;
        const float dl = __uint_as_float(q ? e.w : e.y);
        const int rr = (int)(ew & 255u), kk = i * 512 + (int)((ew >> 8) & 511u);
        if (dl != 0.f && g == (rr & 7) && cq == 0) {
          const float v0 = dl * bf2f(((const bf16_t*)(sm + OFF_AT))[kk]);
          if (rr >= 8) oacc[rb][2] += v0; else oacc[rb][0] += v0;
        }
      }
    }
  }
  }
#ifdef STAMP
  if (tid == 0) ts[cta * 16 + 10] = gtime();
#endif

  float* ored = (float*)(sm + OFF_RD);
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (lane == 0) mbar_arrive(mb_obar);              // o region -> pooler ring (producer may refill slots 7..14)
  float* ored2 = (float*)(sm + OFF_X0 - 2048);
  ored2 = (float*)(sm + OFF_U2);
  if (cq == 0) {
#pragma unroll
    for (int rb = 0; rb < NRBO; ++rb) {
      ored2[warp * 80 + rb * 16 + g] = oacc[rb][0];
      ored2[warp * 80 + rb * 16 + g + 8] = oacc[rb][2];
    }
  }
  (void)ored;
  asm volatile("bar.sync 1, 256;" ::: "memory");
  const float oscl = __uint_as_float((u32)(127 + 2 * (oB - B0)) << 23);
  float a = 0.f;
  if (tid < 80) {
#pragma unroll
    for (int w = 0; w < 8; ++w) a += ored2[w * 80 + tid];
    a = bf2f(f2bf(a * oscl));
  }

  {
    const float uv = b1v * g1v * a;
    const u32 ub = (u32)f2bf(uv);
    const u32 pb = __shfl_xor_sync(0xffffffffu, ub, 1);
    if (rok && (lane & 1) == 0) st_ll(u2ll + (orow >> 1), ub | (pb << 16), gen);
    float m0 = rok ? a * a : 0.f, m1 = rok ? ax * ax : 0.f, m2 = rok ? ax * b1v * a : 0.f, m3 = rok ? b1v * b1v * a * a : 0.f;
    if (warp < 3) {
      m0 = warp_sum(m0); m1 = warp_sum(m1); m2 = warp_sum(m2); m3 = warp_sum(m3);
      if (lane == 0) { scal[warp * 4 + 0] = m0; scal[warp * 4 + 1] = m1; scal[warp * 4 + 2] = m2; scal[warp * 4 + 3] = m3; }
    }
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (tid < 4 && onrb > 0)
    st_ll(mom + (orb0 / NRBO) * 4 + tid, __float_as_uint((scal[tid] + scal[4 + tid]) + scal[8 + tid]), gen);
#ifdef STAMP
  if (tid == 0) ts[cta * 16 + 11] = gtime();
#endif
#ifdef STAMP
  if (tid == 0) ts[cta * 16 + 2] = gtime();
#endif

  {
    u64 w[16];
#pragma unroll
    for (int q = 0; q < 16; ++q) w[q] = ld_ll(u2ll + tid + 256 * q);
    int polls = 0;
    while (true) {
      bool all = true;
#pragma unroll
      for (int q = 0; q < 16; ++q) if ((u32)(w[q] >> 32) != gen) all = false;
      if (all) break;
      if (++polls > (1 << 22)) asm volatile("trap;");
      __nanosleep(100);
#pragma unroll
      for (int q = 0; q < 16; ++q) if ((u32)(w[q] >> 32) != gen) w[q] = ld_ll(u2ll + tid + 256 * q);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (int q = 0; q < 16; ++q) ((u32*)u2s)[tid + 256 * q] = (u32)w[q];
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
#ifdef STAMP
  if (tid == 0) ts[cta * 16 + 3] = gtime();
#endif
  // ---- pooler stream-K: stages g0..g1 from the ring; B columns: n = 0 -> u1, n = 1 -> u2, others -> u1 (ignored)
  const u32 bsrc = ((lane & 7) == 1) ? s0 + OFF_U2 : s0 + OFF_U1;
  float qa[4][4], qb[4][4], ea[4];
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int q = 0; q < 4; ++q) { qa[s][q] = 0.f; qb[s][q] = 0.f; }
#pragma unroll
  for (int q = 0; q < 4; ++q) ea[q] = 0.f;
  float* prd = (float*)(sm + OFF_RD);
  float* pst = (float*)(sm + OFF_PS);
  int seg = 0, momok = 0;
#ifdef STAMP
  long long tw_cyc = 0;
  const long long tl0 = clock64();
#endif
#ifdef CL_XD
  int nrr;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(nrr) : "r"(s0 + OFF_SC + 452));
#endif
  for (int i = 0; i < nps; i += 2) {                // stages i, i + 1: same segment, ks even
#ifdef CL_XD
    const bool rt = i < nrr;
    const u32 gp = rt ? 0u : (u32)(pa + (i - nrr));
    const int prb = rt ? cta : (int)(gp >> 4), ks = rt ? i : (int)(gp & 15u);   // router rb cta / pooler rb (PSPR 16)
#else
    const bool rt = i < nr;
    const int gp = rt ? 0 : pa + (i - nr);
    const int prb = rt ? cta : gp / PSPR, ks = rt ? i : gp % PSPR;   // router rb cta / pooler rb, first stage of the pair
#endif
    const int sl0 = i % NSLOT, sl1 = (i + 1) % NSLOT;
#ifdef STAMP
    long long tw0 = clock64();
#endif
    mbar_wait(mb_full + sl0 * 8, (i / NSLOT) & 1);
#ifdef STAMP
    tw_cyc += clock64() - tw0;
#endif
    #ifdef CL_OZ
    const u32 ba = s0 + slot_off(sl0) + warp * 1536 + (lane ^ cl_oz) * 16;
#else
    const u32 ba = s0 + slot_off(sl0) + warp * 1536 + lane * 16;
#endif
#ifdef CL_EFIRST
    const uint4 e0 = lds128(s0 + slot_off(sl0) + SB + warp * 16);
    const uint4 c0 = lds128(ba), c1 = lds128(ba + 512), c2 = lds128(ba + 1024);
#else
    const uint4 c0 = lds128(ba), c1 = lds128(ba + 512), c2 = lds128(ba + 1024);
    const uint4 e0 = lds128(s0 + slot_off(sl0) + SB + warp * 16);
#endif
#if REL_MODE == 0
    __syncwarp();
    if (lane == 0) mbar_arrive(mb_empty + sl0 * 8);
#endif
    u32 bf0[8], bf1[8];
    const u32 ad = bsrc + (ks * 512 + warp * 64 + 8 * (lane >> 3)) * 2;
    ldsm4(ad, bf0[0], bf0[1], bf0[2], bf0[3]);
    ldsm4(ad + 64, bf0[4], bf0[5], bf0[6], bf0[7]);
#ifdef CL_BEARLY
    ldsm4(ad + 1024, bf1[0], bf1[1], bf1[2], bf1[3]);
    ldsm4(ad + 1024 + 64, bf1[4], bf1[5], bf1[6], bf1[7]);
#endif
#ifdef STAMP
    tw0 = clock64();
#endif
    mbar_wait(mb_full + sl1 * 8, ((i + 1) / NSLOT) & 1);
#ifdef STAMP
    tw_cyc += clock64() - tw0;
#endif
    #ifdef CL_OZ
    const u32 bb = s0 + slot_off(sl1) + warp * 1536 + (lane ^ cl_oz) * 16;
#else
    const u32 bb = s0 + slot_off(sl1) + warp * 1536 + lane * 16;
#endif
#ifdef CL_EFIRST
    const uint4 e1 = lds128(s0 + slot_off(sl1) + SB + warp * 16);
    const uint4 d0 = lds128(bb), d1 = lds128(bb + 512), d2 = lds128(bb + 1024);
#else
    const uint4 d0 = lds128(bb), d1 = lds128(bb + 512), d2 = lds128(bb + 1024);
    const uint4 e1 = lds128(s0 + slot_off(sl1) + SB + warp * 16);
#endif
#if REL_MODE == 0
    __syncwarp();
    if (lane == 0) mbar_arrive(mb_empty + sl1 * 8);
#endif
    #ifndef CL_BEARLY
    ldsm4(ad + 1024, bf1[0], bf1[1], bf1[2], bf1[3]);
    ldsm4(ad + 1024 + 64, bf1[4], bf1[5], bf1[6], bf1[7]);
#endif
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int s = 0; s < 4; ++s) dec_a(c0, c1, c2, s, M FPK_CARG, A0[s]);
#pragma unroll
    for (int s = 0; s < 4; ++s) dec_a(d0, d1, d2, s, M FPK_CARG, A1[s]);
#if REL_MODE == 6
    {
        // window are complete, per-instruction scoreboards = the whole warp), the arrives are ordered after it
#if defined(CL_XD)
      const u32 dep = (A0[0][0] ^ A0[2][0] ^ e0.x) ^ (A1[0][0] ^ A1[2][0] ^ e1.x) ^ ((bf0[0] ^ bf0[7]) ^ (bf1[0] ^ bf1[7]));
#elif defined(CL_XTREE)
      const u32 dep = ((c0.x ^ c1.x) ^ (c2.x ^ e0.x)) ^ ((d0.x ^ d1.x) ^ (d2.x ^ e1.x)) ^ ((bf0[0] ^ bf0[7]) ^ (bf1[0] ^ bf1[7]));
#else
      const u32 dep = c0.x ^ c0.y ^ c0.z ^ c0.w ^ c1.x ^ c1.y ^ c1.z ^ c1.w ^ c2.x ^ c2.y ^ c2.z ^ c2.w ^ e0.x ^ e0.y ^ e0.z ^ e0.w ^
                      d0.x ^ d0.y ^ d0.z ^ d0.w ^ d1.x ^ d1.y ^ d1.z ^ d1.w ^ d2.x ^ d2.y ^ d2.z ^ d2.w ^ e1.x ^ e1.y ^ e1.z ^ e1.w ^
                      bf0[0] ^ bf0[7] ^ bf1[0] ^ bf1[7];
#endif
      if (lane == 0) {
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(s0 + OFF_SC + 400 + warp * 4), "r"(dep) : "memory");
        mbar_arrive(mb_empty + sl0 * 8);
        mbar_arrive(mb_empty + sl1 * 8);
      }
    }
#endif
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      mma_bf16(qa[s], A0[s][0], A0[s][1], A0[s][2], A0[s][3], bf0[2 * s], bf0[2 * s + 1]);
      mma_bf16(qb[s], A1[s][0], A1[s][1], A1[s][2], A1[s][3], bf1[2 * s], bf1[2 * s + 1]);
    }
#ifdef CL_XD
    if (((e0.y | e0.w) | (e1.y | e1.w)) != 0u)
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 e = h ? e1 : e0;
      if ((e.y | e.w) != 0u) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const u32 ew = q ? e.z : e.x;
          const float dl = __uint_as_float(q ? e.w : e.y);
          const int rr = (int)(ew & 255u), kk = (ks + h) * 512 + (int)((ew >> 8) & 511u);
          if (dl != 0.f && g == (rr & 7) && cq == 0) {
            const float v1 = dl * bf2f(u1s[kk]), v2 = dl * bf2f(u2s[kk]);
            if (rr >= 8) { ea[2] += v1; ea[3] += v2; } else { ea[0] += v1; ea[1] += v2; }
          }
        }
      }
    }
#ifdef CL_XD
    const bool segend = rt ? (i + 2 == nrr) : ((ks + 1 == PSPR - 1) || (i + 2 >= nps));
#else
    const bool segend = rt ? (i + 2 == nr) : ((ks + 1 == PSPR - 1) || (i + 2 >= nps));
#endif
    if (segend) {
      if (cq == 0) {
        float d0 = ea[0], d1 = ea[1], d2 = ea[2], d3 = ea[3];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          d0 += qa[s][0] + qb[s][0]; d1 += qa[s][1] + qb[s][1]; d2 += qa[s][2] + qb[s][2]; d3 += qa[s][3] + qb[s][3];
        }
        prd[(warp * 16 + g) * 2 + 0] = d0; prd[(warp * 16 + g) * 2 + 1] = d1;
        prd[(warp * 16 + g + 8) * 2 + 0] = d2; prd[(warp * 16 + g + 8) * 2 + 1] = d3;
      }
#pragma unroll
      for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int q = 0; q < 4; ++q) { qa[s][q] = 0.f; qb[s][q] = 0.f; }
#pragma unroll
      for (int q = 0; q < 4; ++q) ea[q] = 0.f;
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (rt) {                                       // router row block (whole): raw scaled {P1, P2} units, no wait
        if (tid < 32) {
          float v = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) v += prd[w * 32 + tid];
          v *= __uint_as_float((u32)(127 + 2 * ((cta < RRB / 2 ? rBh : rBl) - B0)) << 23);
          st_ll(lgll + cta * 32 + tid, __float_as_uint(v), gen);
          if ((s1e & 1) && tid == 0)                  // RMD-EARLY v38: logits-published count, relaxed (a hint: the poller verifies
            asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(ocl + 3) : "memory");   // tags; v37's release stalled warp 0)
        }
      } else {
        if (tid < 32) {
          float v = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) v += prd[w * 32 + tid];
          const bool own = (ks + 1 == PSPR - 1);
          if (!own) st_ll(fix + (size_t)prb * 32 + tid, __float_as_uint(v), gen);
          else pst[seg * 32 + tid] = v;
        }
      }
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (!rt && ks + 1 == PSPR - 1) ++seg;
    }
  }
#ifdef STAMP
  if (tid == 0) { ts[cta * 16 + 4] = gtime(); ts[cta * 16 + 8] = tw_cyc; ts[cta * 16 + 14] = clock64() - tl0; ts[cta * 16 + 15] = nps; }
#endif
  // ---- epilogue: moments -> rf, rs; owned pooler row blocks -> p; o rows -> s1, h
  if (!momok) get_moments(mom, gen, scal, tid, warp, lane);
  const float rf = rsqrtf(scal[16] * (1.0f / H) + 1e-8f);
  const float rs = rsqrtf((scal[17] + 2.0f * rf * scal[18] + rf * rf * scal[19]) * (1.0f / H) + 1e-5f);
  {

    const int nown = seg;
    const int prb_first_own = pa / PSPR;               // first pooler segment's row block (owned iff it ends in this range)
    for (int j = 0; j < nown; ++j) {
      const int prb = prb_first_own + j;
      if (tid < 32) {
        float v = pst[j * 32 + tid];
        if (prb * PSPR < pa) {
          u64 wv = ld_ll(fix + (size_t)prb * 32 + tid);
          int polls = 0;
          while ((u32)(wv >> 32) != gen) { if (++polls > (1 << 22)) asm volatile("trap;"); __nanosleep(64); wv = ld_ll(fix + (size_t)prb * 32 + tid); }
          v += __uint_as_float((u32)wv);
        }
        pst[j * 32 + tid] = v * __uint_as_float((u32)(127 + 2 * (pB - B0)) << 23);
      }
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (tid < 16) {
        const float P1 = pst[j * 32 + 2 * tid], P2 = pst[j * 32 + 2 * tid + 1];
        const float val = rs * (P1 + rf * P2);
        p_out[prb * 16 + tid] = f2bf(val);
      }
    }
  }
  if (rok) {
    const float s1 = ax + b1v * rf * a;
    s1_out[orow] = s1;
    h_out[orow] = f2bf(s1 * rs * g1v);
  }
#ifdef STAMP
  if (tid == 0) ts[cta * 16 + 5] = gtime();
#endif
  if (cta == 0 && !(s1e & 1)) {
    float* tb = (float*)(sm + OFF_TK);
    float* tsc = tb + 256;
    const int hu = (tid >> 4) * 32 + (tid & 15) * 2, lu = (16 + (tid >> 4)) * 32 + (tid & 15) * 2;
    u64 w[4] = {ld_ll(lgll + hu), ld_ll(lgll + hu + 1), ld_ll(lgll + lu), ld_ll(lgll + lu + 1)};
    int polls = 0;
    while ((u32)(w[0] >> 32) != gen || (u32)(w[1] >> 32) != gen || (u32)(w[2] >> 32) != gen || (u32)(w[3] >> 32) != gen) {
      if (++polls > (1 << 22)) asm volatile("trap;");
      __nanosleep(64);
      w[0] = ld_ll(lgll + hu); w[1] = ld_ll(lgll + hu + 1); w[2] = ld_ll(lgll + lu); w[3] = ld_ll(lgll + lu + 1);
    }


    const float ah = __fmaf_rn(rf, __uint_as_float((u32)w[1]), __uint_as_float((u32)w[0]));
    const float al = __fmaf_rn(rf, __uint_as_float((u32)w[3]), __uint_as_float((u32)w[2]));
    const float lg = __fmaf_rn(rs, al, __fmul_rn(rs, ah));
    const float sc = 1.0f / (1.0f + __expf(-lg * 0.1767766952966369f));
    tsc[tid] = sc;
    tb[tid] = sc + rbias[tid];
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (warp == 0) {
      float bv[8];
#pragma unroll
      for (int q = 0; q < 8; ++q) bv[q] = tb[lane * 8 + q];
      float tot = 0.f;
      int idk = 0;
#pragma unroll 1
      for (int kk = 0; kk < 8; ++kk) {
        float best = -3.0e38f; int bi = 1 << 30;
#pragma unroll
        for (int q = 0; q < 8; ++q) if (bv[q] > best) { best = bv[q]; bi = lane * 8 + q; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ob = __shfl_xor_sync(0xffffffffu, best, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
          if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) if ((bi >> 3) == lane && (bi & 7) == q) bv[q] = -3.0e38f;
        if (lane == kk) idk = bi;
        tot += tsc[bi];
      }
      if (lane < 8) { ids_out[lane] = idk; tw_out[lane] = tsc[idk] / (tot + 1e-15f); }
    }
    if (tid == 0) atomicAdd(fpc, 1u);
  }
#ifdef STAMP
  if (tid == 0) ts[cta * 16 + 6] = gtime();
#endif
}
"""


def _fp_frag(t, nrb, nst):
 v = t.view(nrb, 2, 8, nst, 8, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 6, 1, 8)
 return v.reshape(nrb, nst, 8, 32, 4, 8)


def _fp_pack_c12m(w, window="max"):
 """MK2 pack.pack_gemv2m(w, RU=16, window), lossless: W [N, K] bf16 -> (wq, esc, B) or None."""
 n, k = w.shape
 TK, RU = 512, 16
 nrb, nst = n // RU, k // TK
 dev = w.device
 bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 lo = bits & 0xFF
 eh = (bits >> 8) & 0x7F
 s = (bits >> 15) & 1
 if window == "max":
  B = int(eh.max()) - 7
 else:
  hist = torch.bincount(eh.flatten(), minlength=128).cpu()
  cov = torch.stack([hist[b:b + 8].sum() for b in range(121)])
  B = int(120 - torch.argmax(cov.flip(0)))
 if B < 0 or abs(2 * (B - _fp_C12M_B0)) > 126:
  return None
 esc = (eh < B) | (eh > B + 7)
 e3 = (eh - B).clamp(min=0, max=7)
 LO, S, E = _fp_frag(lo, nrb, nst), _fp_frag(s, nrb, nst), _fp_frag(e3, nrb, nst)
 i4 = torch.arange(4, device=dev)
 F = (S[..., :4] << 7) | E[..., :4] | (E[..., 4:] << 4) | (S[..., 4 + (i4 - 1) % 4] << 3)
 lane_bytes = torch.cat([LO.reshape(nrb, nst, 8, 32, 32), F.reshape(nrb, nst, 8, 32, 16)], -1)
 wq = lane_bytes.view(nrb, nst, 8, 32, 3, 16).permute(0, 1, 2, 4, 3, 5).contiguous().to(torch.uint8).view(-1)
 dec_bits = (bits & 0x80FF) | ((e3 + B) << 8)
 w_dec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
 if not bool((w_dec.view(torch.int32) == w.float().view(torch.int32))[~esc].all()):
  return None
 exact = w.double() - w_dec.double()
 delta = exact.float()
 sc = 2.0 ** (2 * (_fp_C12M_B0 - B))
 dt = (delta.double() * sc).float()
 ok = (delta.double() == exact) & ((w_dec.double() + delta.double()) == w.double()) & (dt.double() == delta.double() * sc)
 if not bool(ok[esc].all()):
  return None
 E_ = torch.zeros(nrb * nst, _fp_ESC_N, 2, dtype=torch.int32)
 rr, kk = esc.nonzero(as_tuple=True)
 if rr.numel():
  d = dt[rr, kk].contiguous().view(torch.int32).cpu()
  rr, kk = rr.cpu(), kk.cpu()
  slot = (rr // RU) * nst + kk // TK
  cnt = torch.bincount(slot, minlength=nrb * nst)
  if int(cnt.max()) > _fp_ESC_N:
   return None
  order = torch.argsort(slot, stable=True)
  rr, kk, d, slot = rr[order], kk[order], d[order], slot[order]
  pos = torch.arange(rr.numel()) - (torch.cumsum(cnt, 0) - cnt)[slot]
  pos = 2 * ((slot % 8 + pos // 2) % 8) + pos % 2
  E_[slot, pos, 0] = ((rr % RU) | ((kk % TK) << 8)).to(torch.int32)
  E_[slot, pos, 1] = d
 return wq, E_.view(-1).to(dev).contiguous(), B


_fp_MODS = {}


def _fp_ok(err, what):
 if int(err) != 0:
  raise RuntimeError(f"{what} failed: {err}")


def _fp_smem_bytes():
 off_x0 = 10 * 12416
 off_u1 = off_x0 + 5 * 12416
 return off_u1 + 16384 * 2 + 128 + 2048 + 256 + 512 + 512 + 1024 + 512 + 2048 + 1088


_fp_NSX_PRE = 5
_fp_REL = 6
_FPK_CL = 11
_FPK_CL_STATES = {10: (("CL_XTREE",), ()), 11: (('CL_XD', 'U1P', 'CL_EFIRST',), ())}
_FPK_CL_PREP = (11,)
_FPCL_CUR = [0]
_FPCL_OWN = [None]
_FPCL_F = ("fpc", "ocl", "u2ll", "mom", "att_ll", "lgll", "fix")


def _fpcl_prepare(st):
 _FPCL_CUR[0] = 0
 st["_fpcl_tok"] = object()
 st["fpcl"] = {}
 if st.get("front") is None:
  print(f"fpcl: state {_FPK_CL} unavailable (fp_k front off at prepare): FRONT-off path", flush=True)
  return
 ts, f0 = os.environ.get("D7_FP_TS", "0") == "1", st["front"]
 z = lambda n, t: torch.zeros(n, dtype=t, device=f0["fpc"].device)
 for v in sorted(_FPK_CL_PREP):
  try:
   _fp_compile(ts, cl=v)
   if _AT_D1NF_ST["ok"]:
    _fp_compile(False, d1nf=True, cl=v)
    if ts:
     _fp_compile(True, d1nf=True, cl=v)
   st["fpcl"][v] = dict(front={**f0, **{k: torch.zeros_like(f0[k]) for k in _FPCL_F}, **({"u2ll": torch.zeros(2 * f0["u2ll"].numel(), dtype=f0["u2ll"].dtype, device=f0["u2ll"].device)} if "U1P" in _FPK_CL_STATES[v][0] else {})}, s1pub_flag=z(1, torch.int32),
         s1pub_gen=z(1, torch.int32), s1d=(z(64 * 2 * 64 * 64, torch.float32), z(4096 * 64, torch.float32),
         z(4096, torch.int32)), d1nf=z(4, torch.int32))
  except Exception as e:
   print(f"fpcl: state {v} off ({repr(e)[:160]})", flush=True)
 print(f"fpcl: states {sorted(st['fpcl'])} prepared", flush=True)
 if _FPK_CL and _FPK_CL not in st["fpcl"]:
  print(f"fpcl: state {_FPK_CL} unavailable (state {_FPK_CL} not prepared): FRONT-off path", flush=True)
  st["front"] = None


def _fpcl_sel(st, dev):
 v, k = int(_FPK_CL), str(dev)
 tok = st.get("_fpcl_tok")
 if v == _FPCL_CUR[0] and _FPCL_OWN[0] is tok:
  return
 ch = st["fpcl"]
 if 0 not in ch:
  ch[0] = dict(front=st["front"], s1pub_flag=st["s1pub_flag"], s1pub_gen=st["s1pub_gen"], s1d=_s1d_WS.get(k) if _FPCL_OWN[0] is None else None, d1nf=_AT_D1NF_WS.get(k) if _FPCL_OWN[0] is None else None)
 elif _FPCL_CUR[0] == 0 and _FPCL_OWN[0] is tok:
  ch[0]["s1d"], ch[0]["d1nf"] = _s1d_WS.get(k), _AT_D1NF_WS.get(k)
 c = ch[v]
 st["front"], st["s1pub_flag"], st["s1pub_gen"] = c["front"], c["s1pub_flag"], c["s1pub_gen"]
 for d_, n_ in ((_s1d_WS, "s1d"), (_AT_D1NF_WS, "d1nf")):
  if c[n_] is None:
   d_.pop(k, None)
  else:
   d_[k] = c[n_]
 _FPCL_CUR[0] = v
 _FPCL_OWN[0] = tok


def _fpcl_bad(st, data):
 v = _FPK_CL
 if type(v) is not int or (v and (v not in _FPK_CL_STATES or v not in _FPK_CL_PREP)):
  return True
 if v and v not in st.get("fpcl", {}):
  st["front"] = None
  return False
 _fpcl_sel(st, data["stream"].device)
 return False


_pbuf_mk1_prev = globals().get("_pbuf_mk1")


def _pbuf_mk1(st):
 rows = list(_pbuf_mk1_prev(st)) if _pbuf_mk1_prev is not None else []
 ch = st.get("fpcl") or {}
 if st.get("front") is None:
  return rows
 k = str(st["front"]["fpc"].device)
 cur = dict(front=st["front"], s1pub_flag=st["s1pub_flag"], s1pub_gen=st["s1pub_gen"], s1d=_s1d_WS.get(k), d1nf=_AT_D1NF_WS.get(k))
 for var, v in [("ship", 0)] + [({9: "fpktl", 10: "fpkx", 11: "fpkxd"}.get(u, "fpcl" + chr(64 + u)), u) for u in sorted(ch) if u]:
  c = cur if v == _FPCL_CUR[0] else ch.get(v)
  if c:
   rows += [("fp_k@1", var, f, c["front"][f].data_ptr()) for f in _FPCL_F]
   rows += [("fp_k@1", var, f, c[f].data_ptr()) for f in ("s1pub_flag", "s1pub_gen")]
   rows += [("fp_k@1", var, f, t.data_ptr()) for f, t in zip(("s1d_acc_o", "s1d_acc_l", "s1d_cnt"), c["s1d"] or ())]
   rows += [("fp_k@1", var, "d1nf_w", c["d1nf"].data_ptr())] if c["d1nf"] is not None else []
 return rows


_fp_FP_SRC_D1NF = _fp_FP_SRC.replace('int oB, int pB, int rBh, int rBl, int pdl, int llatt, u64* ts, int s1e, int* pflag) {', 'int oB, int pB, int rBh, int rBl, int pdl, int llatt, u64* ts, int s1e, int* pflag,\n    float* accd, float* accl, const bf16_t* qkvg, const float* vscp, int* d1c, const int* d1par) {   // AT2 D1NF').replace('    if (tid < 128) {\n      uint4 v;\n      asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(att + tid * 8));\n      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(s0 + OFF_AT + tid * 16), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));\n    }', '    if (tid < 256) {   // AT2 D1NF: the d1f a4_full finish() (DPT 4 / TPR 16, same math and order) from its acc sums\n      const int par = __ldcg(d1par);\n      const int hh = tid >> 7, t = tid & 127, r = t >> 4, dq = (t & 15) * 4, hd = hh * 8 + r;\n      const float4 v = __ldcg((const float4*)(accd + (size_t)(2 + par) * 1024 + hh * 512 + r * 64 + dq));\n      const float l = __ldcg(accl + (2 + par) * 16 + hh * 8 + r);\n      const uint2 gu = __ldcg((const uint2*)(qkvg + 1280 + hd * 64 + dq));\n      float o[4] = {v.x, v.y, v.z, v.w}, gt[4];\n      gt[0] = __uint_as_float(gu.x << 16); gt[1] = __uint_as_float(gu.x & 0xFFFF0000u);\n      gt[2] = __uint_as_float(gu.y << 16); gt[3] = __uint_as_float(gu.y & 0xFFFF0000u);\n#pragma unroll\n      for (int k = 0; k < 4; k++) { float e; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-gt[k] * 1.4426950408889634f)); gt[k] = __fdividef(1.f, 1.f + e); }\n      const float sc = (*vscp) * __fdividef(1.f, l);\n      float s2 = 0.f;\n#pragma unroll\n      for (int k = 0; k < 4; k++) { o[k] *= sc; s2 += o[k] * o[k]; }\n#pragma unroll\n      for (int m = 1; m < 16; m <<= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, m);\n      const float oinv = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);\n      const u32 w0 = (u32)f2bf(o[0] * oinv * gt[0]) | ((u32)f2bf(o[1] * oinv * gt[1]) << 16);\n      const u32 w1 = (u32)f2bf(o[2] * oinv * gt[2]) | ((u32)f2bf(o[3] * oinv * gt[3]) << 16);\n      asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s0 + OFF_AT + (hd * 64 + dq) * 2), "r"(w0), "r"(w1));\n      if (cta == 0) {   // zero the OTHER parity region (last used one D1NF call back, quiet) and step the D1NF counter\n        *(float4*)(accd + (size_t)(2 + (par ^ 1)) * 1024 + tid * 4) = make_float4(0.f, 0.f, 0.f, 0.f);\n        if (tid < 16) accl[(2 + (par ^ 1)) * 16 + tid] = 0.f;\n        if (tid == 0) *d1c = *d1c + 1;\n      }\n    }')
def _fp_compile(stamp=False, rel=None, d1nf=False, cl=None):
 rel = _fp_REL if rel is None else rel
 cl = int(_FPK_CL) if cl is None else int(cl)
 if cl and cl not in _FPK_CL_STATES:
  raise RuntimeError(f"fpcl: fp_k state {cl} not in {sorted(_FPK_CL_STATES)}")
 cdefs, copts = _FPK_CL_STATES[cl] if cl else ((), ())
 key = (stamp, _fp_NSX_PRE, rel) + (("d1nf",) if d1nf else ()) + (("cl", cl) if cl else ())
 if key in _fp_MODS:
  return _fp_MODS[key]
 src = ("#define STAMP 1\n" if stamp else "") + "".join(f"#define {d}\n" for d in cdefs) + f"#define NSX_PRE {_fp_NSX_PRE}\n#define REL_MODE {rel}\n" + (_fp_FP_SRC_D1NF if d1nf else _fp_FP_SRC)
 torch.cuda.init()
 err, prog = _fp_nvrtc.nvrtcCreateProgram(src.encode(), b"fp_v48.cu", 0, [], [])
 opts = [b"--gpu-architecture=sm_90a", b"-default-device", b"-std=c++17", b"--use_fast_math"] + [o.encode() for o in copts]
 res = _fp_nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
 err_l, n = _fp_nvrtc.nvrtcGetProgramLogSize(prog)
 log = bytearray(n)
 _fp_nvrtc.nvrtcGetProgramLog(prog, log)
 if int(res[0]) != 0:
  raise RuntimeError("nvrtc (fp v43) failed:\n" + log.decode(errors="replace")[-4000:])
 err, sz = _fp_nvrtc.nvrtcGetCUBINSize(prog)
 cub = b" " * sz
 _fp_nvrtc.nvrtcGetCUBIN(prog, cub)
 err, mod = _fp_cu.cuModuleLoadData(cub)
 _fp_ok(err, "cuModuleLoadData")
 err, fn = _fp_cu.cuModuleGetFunction(mod, b"fp_k")
 _fp_ok(err, "cuModuleGetFunction")
 _fp_ok(_fp_cu.cuFuncSetAttribute(fn, _fp_cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _fp_smem_bytes())[0],
  "smem attr")
 _fp_ok(_fp_cu.cuFuncSetAttribute(fn, _fp_cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)[0],
  "carveout")
 _fp_MODS[key] = (mod, fn, log.decode(errors="replace"))
 return _fp_MODS[key]


def _fp_fp_prepare(wo, wp, wr, rbias, dev="cuda"):
 """wo [8192, 1024], wp (pooler) [4096, 8192] bf16, wr (router) [256, 8192] fp32, rbias [256] -> state or None.
    Router = MK2 pack_router_hilo layout in R16: rows [hi = bf16(W) | lo = bf16(W - hi)] (lo: best-coverage window)."""
 if tuple(wo.shape) != (8192, 1024) or tuple(wp.shape) != (4096, 8192) or tuple(wr.shape) != (256, 8192):
  return None
 hi = wr.float().to(torch.bfloat16)
 lo = (wr.float() - hi.float()).to(torch.bfloat16)
 po, pp, ph, pl = _fp_pack_c12m(wo), _fp_pack_c12m(wp), _fp_pack_c12m(hi.contiguous()), _fp_pack_c12m(lo.contiguous(), window="best")
 if po is None or pp is None or ph is None or pl is None:
  return None
 return dict(owq=po[0].to(dev), oesc=po[1].to(dev), oB=po[2], pwq=pp[0].to(dev), pesc=pp[1].to(dev), pB=pp[2],
    rwq=torch.cat([ph[0], pl[0]]).to(dev).contiguous(), resc=torch.cat([ph[1], pl[1]]).to(dev).contiguous(),
    rBh=ph[2], rBl=pl[2], rbias=rbias.float().contiguous().to(dev),
    fpc=torch.zeros(1, dtype=torch.int32, device=dev), ocl=torch.zeros(4, dtype=torch.int32, device=dev), u2ll=torch.zeros(4096, dtype=torch.int64, device=dev),
    mom=torch.zeros(_fp_NCTA * 4, dtype=torch.int64, device=dev), att_ll=torch.zeros(8 * 512, dtype=torch.int64, device=dev),
    lgll=torch.zeros(1024, dtype=torch.int64, device=dev), fix=torch.zeros(288 * 32, dtype=torch.int64, device=dev))


class _fp_Args:
    def __init__(self, *vals):
        self.keep, ptrs = [], []
        for v in vals:
            c = ctypes.c_uint64(v.data_ptr()) if isinstance(v, torch.Tensor) else ctypes.c_int32(int(v))
            self.keep.append(c)
            ptrs.append(ctypes.addressof(c))
        self.arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        self.ptr = ctypes.addressof(self.arr)


def _fp_fp_run(st, att, x, al1, be1, wpf, s1, h, p, ids, tw, pdl, llatt=False, ts=None, s1e=0, pflag=None):
 """T = 1: att [1, 1024] bf16, x [1, 8192] fp32 -> s1 [1, 8192] fp32, h [1, 8192] bf16, p [1, 4096] bf16,
    ids [1, 8] int32, tw [1, 8] fp32 (topk). llatt: poll st['att_ll'] (a4d LL units) instead of griddepcontrol.wait."""
 assert att.shape[0] == 1
 mod, fn, _ = _fp_compile(ts is not None, d1nf=_AT_D1NF_ST["fp"] is not None)
 cfg = _fp_cu.CUlaunchConfig()
 cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = _fp_NCTA, 1, 1
 cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 320, 1, 1
 cfg.sharedMemBytes = _fp_smem_bytes()
 cfg.hStream = torch.cuda.current_stream().cuda_stream
 attrs = []
 if pdl:
  b = _fp_cu.CUlaunchAttribute()
  b.id = _fp_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
  b.value.programmaticStreamSerializationAllowed = 1
  attrs.append(b)
 cfg.attrs = attrs
 cfg.numAttrs = len(attrs)
 a = _fp_Args(st["owq"], st["oesc"], st["pwq"], st["pesc"], st["rwq"], st["resc"], att, x, al1, be1, wpf, st["rbias"],
     st["u2ll"], st["mom"], st["fix"], st["fpc"], st["ocl"], st["att_ll"], st["lgll"], s1, h, p, ids, tw, st["oB"], st["pB"],
     st["rBh"], st["rBl"], int(pdl), int(llatt), ts if ts is not None else st["mom"],
     (int(s1e) & (1 if pflag is not None else 0)) | (int(s1e) & 0x3f8fffb0), pflag if pflag is not None else st["ocl"], *(_AT_D1NF_ST["fp"] or ()))
 err, = _fp_cu.cuLaunchKernelEx(cfg, fn, a.ptr, 0)
 _fp_ok(err, "cuLaunchKernelEx(fp v43)")


_FP_ON = os.environ.get('D7_FP', '1') == '1'
_FP_LLATT = os.environ.get('D7_FP_LLATT', '1') == '1' and True
_S1E_TOPK = os.environ.get('D7_S1E_TOPK', '1') == '1'
_OPCAP = os.environ.get('D7_OPCAP', '0') == '1'
_OPCAP_O = int(os.environ.get('D7_OPCAP_O', '2'))
_OPCAP_P = int(os.environ.get('D7_OPCAP_P', '5'))
_FPLT = os.environ.get('D7_FPLT', '1') == '1'
_FPLT_L = int(os.environ.get('D7_FPLT_L', '6'))
_PD = True
_OP116 = os.environ.get('D7_OP116', '1') == '1'
_OPACE = int(os.environ.get('D7_OPACE', '0'))


_AT_OK = 1 | 2 | 4 | 8 | 16 | 32 | 128 | 256 | 512 | 1024
_AT_D1NF_ST = {'on': False, 'fp': None, 'ws': None, 'ok': False}
_AT_D1NF_PREP = os.environ.get('D7_AT_D1NF_PREP', '1') == '1'
_AT_D1NF_WS = {}
_AT_SMALL = 1171 & _AT_OK
_S2PUB = os.environ.get("D7_S2PUB", "1") == "1"
def _m8fb_moe(st, p, ids, tw, ls, T, dev):
 tp = max(RMV_MIN, T)
 pp = torch.zeros(tp, p.shape[1], dtype=p.dtype, device=dev)
 pp[:T].copy_(p)
 ip = ((ls.to(ids.dtype) + 32) % 256).expand(tp, 8).contiguous()
 ip[:T].copy_(ids)
 wp = torch.zeros(tp, 8, dtype=tw.dtype, device=dev)
 wp[:T].copy_(tw)
 return rmv_run_d7(st["rmv"], pp, ip, wp, ls, st["pre_expert_norm"], pdl=_PG, late=RMV_LATE)[:T]
_RF1 = 1
def _cl_check():
 if _CL_M8 and _CL_M8 not in _CL_M8_STATES:
  raise RuntimeError(f"_CL_M8={_CL_M8} not in {sorted(_CL_M8_STATES)}")
def kernel_fn(data, st):
 if _fpcl_bad(st, data):
  raise RuntimeError(f"fpcl: _FPK_CL={_FPK_CL!r} not in {{0, {sorted(_FPK_CL_STATES)}}} or its fp_k chain is not prepared")
 if _TSW & ~63 or (_TSW & 20) == 20 or (_TSW & 40) == 40:
  raise RuntimeError(f"kernel_fn: _TSW {_TSW!r} not allowed or its alternate is not built (D7_TSW_PREP=1)")
 if _RF1 not in (0, 1):
  raise RuntimeError(f"MK2 RF1: _RF1 {_RF1!r} not in (0, 1)")
 if _T8E_ON not in (0, 1, 2, 3) or _T8E_DLY < 0:
  raise RuntimeError(f"_T8E_ON {_T8E_ON!r} / _T8E_DLY {_T8E_DLY!r} not allowed")
 if not (type(_T8E_T) is frozenset and _T8E_T <= frozenset({8, 16})) or (_T8E_ON and not (
   _T8E_T and _S2PUB and FORK)) or (_T8E_ON and (
   (16 in _T8E_T and globals().get("_DM8", 0)) or globals().get("_P8_M8", 0))):
  raise RuntimeError(f"T8E-B: _T8E_T {_T8E_T!r} / _T8E_ON {_T8E_ON!r}: not allowed, T8E without S2 / M8 / its own m8 buffers, "
         f"or with DM8 at T 16 / an M8X probe-8 m8 arm")
 if _M10_RF not in (0, 2, 4, 5):
  raise RuntimeError(f"kernel_fn: _M10_RF {_M10_RF!r} not allowed")
 if _CL_BF and _CL_BF not in _CL_BF_STATES:
  raise RuntimeError(f"cl: _CL_BF={_CL_BF} not in {sorted(_CL_BF_STATES)}")
 _cl_check()
 if _GT_RESID and (_GT_RESID != 1 or not _GT_T <= frozenset({128})):
  raise RuntimeError(f"GT_RESID: _GT_RESID {_GT_RESID} / _GT_T {sorted(_GT_T)}: only 1 / a subset of {{128}} is reviewed (RL6 E1176)")
 cfg = data["config"]
 T = cfg["tokens"]
 dev = data["stream"].device
 global _CL_WIN
 _CL_WIN = 1 if data["config"]["window"] else 0
 qkv = _proj(st, "qkv_gate", data["attn_input"], 2304)
 apol = os.environ.get("D1_PDL_ATTN", "v29")
 attn_pdl = PDL and (apol == "1" or ((apol in (None, "dec", "v15f", "e30")) and cfg["window"] > 0 and T <= 16)
      or (apol == "dec" and cfg["q_len"] == 1)
      or (apol == "v15f" and cfg["window"] > 0 and cfg["q_len"] == 1)
      or (T == 1 and os.environ.get("D1_PDL_ATTN_T1F", "1") == "1")
      or (cfg["window"] == 0 and cfg["q_len"] == 1 and T in PDL_FULL_T)
      or (apol == "v29" and not (cfg["window"] == 0 and cfg["q_len"] > 1 and T <= 8)))
 if _AT_SMALL & 22 and cfg["window"] == 0 and cfg["q_len"] > 1 and T <= 8:
  attn_pdl = PDL
 _fr = (_FP_ON and T == 1 and st.get("front") is not None and st.get("rmd") is not None
     and data["attn_input"].dtype == torch.bfloat16)
 _fll = _fr and _FP_LLATT and cfg["window"] > 0 and cfg["q_len"] == 1
 _AT_D1NF_ST["ws"] = None
 _AT_D1NF_ST["on"] = bool((_AT_SMALL & 1025) == 1025 and _fr and _AT_D1NF_ST["ok"] and cfg["window"] == 0 and cfg["q_len"] == 1
        and attn_pdl and _s1d_eligible(cfg))
 att = _attn_kernel_fn({**data, "qkv": qkv, **({"llatt": st["front"]["att_ll"], "llcnt": st["front"]["fpc"]}
              if _fll else {})}, pdl=attn_pdl).view(T, 1024)
 if _fr:
  s1 = torch.empty(T, H, dtype=torch.float32, device=dev)
  h = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
  p = torch.empty(T, D, dtype=torch.bfloat16, device=dev)
  ids = torch.empty(T, 8, dtype=torch.int32, device=dev)
  tw = torch.empty(T, 8, dtype=torch.float32, device=dev)
  assert not _AT_D1NF_ST["on"] or _AT_D1NF_ST["ws"] is not None
  _AT_D1NF_ST["fp"] = ((_AT_D1NF_ST["ws"][0], _AT_D1NF_ST["ws"][1], qkv, data["v_scale"], _AT_D1NF_ST["ws"][2][0:1],
         _AT_D1NF_ST["ws"][2][1:2]) if _AT_D1NF_ST["on"] else None)
  _fp_fp_run(st["front"], att.contiguous(), data["stream"], st["al1"], st["be1"], st["pre_ffn_norm"], s1, h, p,
       ids, tw, PDL, llatt=_fll, ts=st.get("front_ts"),
       s1e=(1 if _S1E_TOPK else 0) | (32 if _OP116 else 0) | (0x800000 if _PD else 0) | ((128 | (_OPCAP_O << 24) | (_OPCAP_P << 27)) if _OPCAP else 0)
        | ((65536 | ((_OPACE - 1) << 17)) if _OPACE else 0)
        | ((16 | (_FPLT_L << 8)) if (_FPLT and _PNF and _S1E_TOPK) else 0),
       pflag=st["s1pub_flag"])
  _AT_D1NF_ST["fp"] = None
  pre, use_rmv, use_rmd, use_m8, split, rmv_plan = False, False, True, False, False, False
 else:
  a = _proj(st, "o", att, H)
  s1 = torch.empty(T, H, dtype=torch.float32, device=dev)
  h = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
  pre = (_PREROUTE and st.get("rmv") is not None and st["rmv"].get("pre_flag") is not None and RMV_MIN <= T <= 512
      and not (CUG & 1 and T <= CUG_TMAX) and GLUE2)
  pre_kw = (dict(PUB=True, done_ptr=st["rmv"]["pre_done"], flag_ptr=st["rmv"]["pre_flag"], step_ptr=st["dl_step"], NCTA=T)
      if pre else {})
  if CUG & 1 and T <= CUG_TMAX:
   _cg_resid(a, data["stream"], st["al1"], st["be1"], None, st["pre_ffn_norm"], s1, h, H, 1e-5, 1e-8, _PG)
  elif T in _GGR and not pre and _GGR_OK.get(T):
   _cg_resid_gg(a, data["stream"], st["al1"], st["be1"], None, st["pre_ffn_norm"], s1, h, H, 1e-5, 1e-8, _PG, *_GGR[T])
  else:
   if GLUE2:
    resid1_v2[(T,)](a, data["stream"], st["al1"], st["be1"], st["pre_ffn_norm"], s1, h, H=H, EPS=1e-5,
        **(dict(q_ptr=qkv, at_ptr=att, DD=1, NTH=512) if (T >= 64 and _dd_ok(qkv, att, a)) else {}),
        EPS_POST=1e-8, num_warps=32 if T <= 32 else 16, PDL=_PG, launch_pdl=_PG,
        EARLY=T in R1EARLY or _gt_early(T),
        **(dict(GEN=True, step_ptr=st["dl_step"]) if pre else {}))
   else:
    resid1_kernel[(T,)](a, data["stream"], st["al1"], st["be1"], st["pre_ffn_norm"], s1, h, H=H, EPS=1e-5,
         EPS_POST=1e-8, num_warps=32 if T <= 32 else 16, PDL=_PG, launch_pdl=_PG)
  ids = torch.empty(T, 8, dtype=torch.int32, device=dev)
  tw = torch.empty(T, 8, dtype=torch.float32, device=dev)
  use_m8 = (st.get("m8") is not None and M8_LO <= T <= M8_HI
      and (not JT or st.get("jt_pick", {}).get(_jt_bucket(T)) == "m8"))
  use_rmv = st.get("rmv") is not None and RMV_MIN <= T <= 512
  use_rmd = st.get("rmd") is not None and T == 1
  s2pub = _S2PUB and FORK and use_m8 and not use_rmv and not use_rmd and T in (8, 16)
  _t8e_on = bool(s2pub and _T8E_ON and T in _T8E_T and st.get("m8_t8e") is not None and st.get("t8e_ok"))

  m8s = (st["m8_t8e"] if (_t8e_on)
      else st.get("m8"))
  split = SPLIT and FORK and M9_ON and not use_m8 and not use_rmv and not use_rmd
  rmv_plan = False
  use_rf = use_rmv and FORK and _M10_RF in (2, 4, 5) and not pre_kw and not s2pub and not split
  if split:
   mb = m2_alloc(st["m2"], T, dev)
  if FORK:
   main = torch.cuda.current_stream()
   side = st.setdefault("side_stream", torch.cuda.Stream())
   _rf1 = bool(_RF1) and use_rf and T >= 256
   if _rf1:
    logits = _proj(st, "router", h, 256)
   side.wait_stream(main)
   with torch.cuda.stream(side):
    if not _rf1:
     logits = _proj(st, "router", h, 256)
    if use_rf:
     _m10_rf_topk(st["rmv"], logits, st["router_bias"], ids, tw, data["local_start"], T)
    else:
     (topk_kernel_t8e if (_t8e_on) else topk_kernel)[(T,)](logits, st["router_bias"], ids, tw, NE=256, K=8, MULT=0.1767766952966369,
           num_warps=2, **pre_kw, **(dict(PUBC=True, done_ptr=m8s["pdone"],
           flag_ptr=m8s["pflag"], NCTA=T) if s2pub else {}),
           **(_t8e_kw() if (_t8e_on) else {}))
    if split:
     m2_route(st["m2"], mb, ids, data["local_start"])
    if use_rmv and _RMV_PLAN and _rmv_has_plan():
     rmv_plan_d7(st["rmv"], ids, data["local_start"], pdl=_PG)
     rmv_plan = True
   p = _proj(st, "pooler", h, D)
   main.wait_stream(side)
  else:
   logits = _proj(st, "router", h, 256)
   topk_kernel[(T,)](logits, st["router_bias"], ids, tw, NE=256, K=8, MULT=0.1767766952966369, num_warps=2,
         PDL=_PK, launch_pdl=_PK, **pre_kw)
   p = _proj(st, "pooler", h, D)
 if use_rmv:
  m = rmv_run_d7(st["rmv"], p, ids, tw, data["local_start"], st["pre_expert_norm"], hd=h, pdl=_PG, late=RMV_LATE,
        rf=use_rf and _M10_RF in (4, 5),
         **({"plan": True} if rmv_plan else {}),
         **(dict(preroute=True, step=st["dl_step"]) if pre else {}))
 elif use_rmd and (_fr or (st["proj"].get("pn_last") or (0,))[0] != T):
  xn = torch.empty(T, D, dtype=torch.bfloat16, device=dev)
  _rmde = (_fr and _S1E_TOPK and st.get("s1pub_flag") is not None) if T == 1 else False
  _rmde_c = (st["s1pub_flag"], st["s1pub_gen"]) if _rmde else None
  _pnf = (st["pre_expert_norm"] if (_PNF and _rmde and T == 1 and st["rmd"]["builds"].get("1p") is not None)
    else None)
  if _pnf is not None:
   xn = p
  else:
   prenorm_kernel[(T,)](p, st["pre_expert_norm"], xn, K=D, EPS=1e-5, PDL=_PG, launch_pdl=_PG, num_warps=8,
         PRETRIG=(_MOEPRE and _PRETRIG and _PG) or bool(_rmde and _RMDE_PRETRIG and _MOEPRE and _PG))
  if _RMDBACK and st["rmd"].get("bk_up") is not None:
   s2 = torch.empty(T, H, dtype=torch.float32, device=dev)
   hid = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
   rmd_d7_run(st["rmd"], xn, ids, tw, data["local_start"],
        back=(s1, st["al2"], st["be2"], st["post_ffn_norm"], st["next_pre_attn_norm"], s2, hid),
        early=_rmde_c, pnf=_pnf)
   return hid, s2, ids
  m = rmd_d7_run(st["rmd"], xn, ids, tw, data["local_start"], early=_rmde_c, pnf=_pnf)
 elif use_m8 and _PRENORM and (st["proj"].get("pn_last") or (0,))[0] == T:
  m = m8_d7_run(m8s, p, ids, tw, data["local_start"], ssq=st["proj"]["pn_last"][1],
       **(dict(prew=1, pflag=m8s["pflag"], pgen=m8s["pgen"]) if s2pub else {}))
 elif use_m8:
  xn = torch.empty(T, D, dtype=torch.bfloat16, device=dev)
  prenorm_kernel[(T,)](p, st["pre_expert_norm"], xn, K=D, EPS=1e-5, PDL=_PG, launch_pdl=_PG, num_warps=8,
        PRETRIG=False)
  m = m8_d7_run(m8s, xn, ids, tw, data["local_start"],
       **(dict(prew=1, pflag=m8s["pflag"], pgen=m8s["pgen"]) if s2pub else {}))
 elif split:
  m = m2_main(st["m2"], mb, p, tw, st["pre_expert_norm"])
 elif M9_ON:
  m = m2_forward(st["m2"], p, ids, tw, data["local_start"], pre_norm_w=st["pre_expert_norm"])
 elif st.get("m8") is None and st.get("rmv") is not None and 0 < T < RMV_MIN and (T > 1 or st.get("rmd") is None):
  m = _m8fb_moe(st, p, ids, tw, data["local_start"], T, dev)
 elif MOE_IMPL == "m1":
  m = _moe(st, p, ids, tw, data["local_start"])
 elif T > 512 and (st.get("rmv") is not None or st.get("m8") is not None):
  m = _moe_chunked(st, p, ids, tw, data["local_start"], T, dev)
 else:
  raise RuntimeError(f"d7: no MoE path for T={T} (rmd {st.get('rmd') is not None}, M8 {st.get('m8') is not None}, "
         f"rmv {st.get('rmv') is not None})")
 nu = 1024 if T <= 8 else H
 u = _tw8_unpooler(st, m, nu) if (_TRIGW8 and T <= 8) else _proj(st, "unpooler", m, nu)
 s2 = torch.empty(T, H, dtype=torch.float32, device=dev)
 hid = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
 if CUG & 2 and T <= CUG_TMAX:
  _cg_resid(u, s1, st["al2"], st["be2"], st["post_ffn_norm"], st["next_pre_attn_norm"], s2, hid, nu, 1e-5,
     1e-8, _PG)
 else:
  (resid2_v2 if GLUE2 else resid2_kernel)[(T,)](u, s1, st["al2"], st["be2"], st["post_ffn_norm"],
               st["next_pre_attn_norm"], s2, hid, NU=nu, H=H, EPS=1e-5,
               **(dict(m_ptr=m, DD=1, NTH=512) if (T >= 64 and nu == H and GLUE2 and _dd_ok(u, m)) else {}),
               EPS_POST=1e-8, num_warps=32 if T <= 32 else 16, PDL=_PG,
               launch_pdl=_PG)
 return hid, s2, ids
