"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Fused Add + RMSNorm CuTe DSL Kernels
====================================

Includes:
- ConvFinishRMSNormKernel: Fused residual add + RMSNorm
- FusedAddRMSNormQuantKernel: Fused residual add + RMSNorm + FP8 quantization
"""

import functools
import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from flashinfer.norm.utils import (
    COPY_BITS,
    get_fp8_max,
    rcp_approx_ftz,
    cvt_and_store_f32_to_fp8_hw,
    cvt_and_store_f32_to_fp8_sw,
    cvt_and_store_8xf32_to_fp8_hw,
    cvt_and_store_4xf32_to_fp8_hw,
    cvt_and_store_2xf32_to_fp8_hw,
    has_hw_fp8_cvt,
    get_ptr_as_int64,
    get_sm_version,
    row_reduce_sum_multirow,
    predicate_k,
    _torch_dtype_to_str,
    get_cutlass_dtype,
)

from flashinfer.norm.kernels.rmsnorm import RMSNormKernel


# =============================================================================
# ConvFinishRMSNormKernel
# =============================================================================


class ConvFinishRMSNormKernel:
    """
    Fused Residual Add + RMSNorm Kernel using CuTe-DSL.

    Computes:
    1. residual = input + residual (in-place update)
    2. input = residual / sqrt(mean(residual^2) + eps) * (weight + weight_bias)
    """

    def __init__(
        self,
        dtype: cutlass.Numeric,
        H: int,
        weight_bias: float = 0.0,
        sm_version: int | None = None,
        block_size: int = 8,
    ):
        self.dtype = dtype
        self.H = H
        self.block_size = block_size
        self.weight_bias = weight_bias
        self.sm_version = sm_version if sm_version is not None else get_sm_version()

        self.cluster_n = self._compute_cluster_n(H, dtype, self.sm_version)
        self.H_per_cta = H // self.cluster_n

        elem_bytes = dtype.width // 8
        max_vec_size = COPY_BITS // 8 // elem_bytes

        h_align = self.H_per_cta & (-self.H_per_cta)
        self.vec_size = min(h_align, max_vec_size)
        self.copy_bits = self.vec_size * dtype.width

        self.threads_per_row = RMSNormKernel._compute_threads_per_row(self.H_per_cta)
        self.num_threads = RMSNormKernel._compute_num_threads(self.H_per_cta)
        self.rows_per_block = self.num_threads // self.threads_per_row
        self.warps_per_row = max(self.threads_per_row // 32, 1)

        self.num_vec_blocks = max(
            1,
            (self.H_per_cta // self.vec_size + self.threads_per_row - 1)
            // self.threads_per_row,
        )
        self.cols_per_tile = self.vec_size * self.num_vec_blocks * self.threads_per_row

        if self.copy_bits >= 32:
            tile_bytes_2 = 2 * self.rows_per_block * self.cols_per_tile * elem_bytes
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            self.use_async_copy = (
                tile_bytes_2 <= props.shared_memory_per_block_optin // 2
            )
        else:
            self.use_async_copy = False

    @staticmethod
    def _compute_cluster_n(H: int, dtype: cutlass.Numeric, sm_version: int) -> int:
        """Compute optimal cluster size for fused-add kernel (2 shared tiles).

        Because fused-add needs 2 tiles (input + residual) in shared memory,
        we target smem <= max_smem // 2 so that at least 2 blocks can
        co-schedule per SM for good occupancy.  If no cluster_n achieves
        that, fall back to the first cluster_n that fits at all.
        """
        if sm_version < 90:
            return 1

        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        max_smem_bytes = props.shared_memory_per_block_optin
        elem_size = dtype.width // 8
        occupancy_target = max_smem_bytes // 2

        best_fit = 1
        for cluster_n in [1, 2, 4, 8, 16]:
            if H % cluster_n != 0:
                continue
            smem_needed = ConvFinishRMSNormKernel._estimate_smem_bytes(H, cluster_n, elem_size)
            if smem_needed <= occupancy_target:
                return cluster_n
            if smem_needed <= max_smem_bytes and best_fit == 1:
                best_fit = cluster_n

        return best_fit

    @staticmethod
    def _estimate_smem_bytes(H: int, cluster_n: int, elem_size: int) -> int:
        """Estimate shared memory bytes (2 tiles for input + residual)."""
        H_per_cta = H // cluster_n
        threads_per_row = RMSNormKernel._compute_threads_per_row(H_per_cta)
        num_threads = RMSNormKernel._compute_num_threads(H_per_cta)
        rows_per_block = num_threads // threads_per_row
        warps_per_row = max(threads_per_row // 32, 1)

        max_vec_size = COPY_BITS // 8 // elem_size
        h_align = H_per_cta & (-H_per_cta)
        vec_size = min(h_align, max_vec_size)
        num_vec_blocks = max(1, (H_per_cta // vec_size + threads_per_row - 1) // threads_per_row)
        cols_per_tile = vec_size * num_vec_blocks * threads_per_row

        tile_bytes = 2 * rows_per_block * cols_per_tile * elem_size

        if cluster_n == 1:
            return tile_bytes + rows_per_block * warps_per_row * 4
        else:
            return (
                tile_bytes
                + rows_per_block * warps_per_row * cluster_n * 4
                + 8  # mbarrier
            )

    def _smem_size_in_bytes(self) -> int:
        if self.use_async_copy:
            tile_bytes = (
                2 * self.rows_per_block * self.cols_per_tile * (self.dtype.width // 8)
            )
        else:
            tile_bytes = 0

        if self.cluster_n == 1:
            reduction_bytes = self.rows_per_block * self.warps_per_row * 4
        else:
            reduction_bytes = (
                self.rows_per_block * self.warps_per_row * self.cluster_n * 4
            )

        mbar_bytes = 8 if self.cluster_n > 1 else 0
        return tile_bytes + reduction_bytes + mbar_bytes

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mY: cute.Tensor,
        mD: cute.Tensor,
        mB0: cute.Tensor,
        mB1: cute.Tensor,
        M: Int64,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        tv_shape, tv_stride = RMSNormKernel._make_tv_layout(
            self.threads_per_row,
            self.rows_per_block,
            self.vec_size,
            self.num_vec_blocks,
        )
        tv_layout = cute.make_layout(tv_shape, stride=tv_stride)
        tiler_mn = (self.rows_per_block, self.cols_per_tile)

        cluster_n = self.cluster_n

        self.kernel(mX, mR, mW, mY, mD, mB0, mB1, M, eps, enable_pdl, tv_layout, tiler_mn).launch(
            grid=[cute.ceil_div(M, self.rows_per_block), cluster_n, 1],
            block=[self.num_threads, 1, 1],
            cluster=[1, cluster_n, 1] if cutlass.const_expr(cluster_n > 1) else None,
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mY: cute.Tensor,
        mD: cute.Tensor,
        mB0: cute.Tensor,
        mB1: cute.Tensor,
        M: Int64,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        tv_layout: cute.Layout,
        tiler_mn: cute.Shape,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        # PDL: Wait for previous kernel (SM90+ only)
        if enable_pdl:
            cute.arch.griddepcontrol_wait()

        H = self.H
        cluster_n = self.cluster_n
        weight_bias = self.weight_bias
        copy_bits = self.copy_bits
        threads_per_row = tv_layout.shape[0][0]
        rows_per_block = tiler_mn[0]
        warps_per_row = max(threads_per_row // 32, 1)

        if cutlass.const_expr(cluster_n > 1):
            cluster_y = cute.arch.block_idx()[1]
        else:
            cluster_y = cutlass.const_expr(0)

        # ===== Allocate shared memory =====
        smem = cutlass.utils.SmemAllocator()

        if cutlass.const_expr(self.use_async_copy):
            sX = smem.allocate_tensor(
                mX.element_type,
                cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                byte_alignment=16,
            )
            sR = smem.allocate_tensor(
                mR.element_type,
                cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                byte_alignment=16,
            )

        if cutlass.const_expr(cluster_n == 1):
            reduction_buffer = smem.allocate_tensor(
                Float32,
                cute.make_layout((rows_per_block, warps_per_row)),
                byte_alignment=4,
            )
            mbar_ptr = None
        else:
            reduction_buffer = smem.allocate_tensor(
                Float32,
                cute.make_layout((rows_per_block, (warps_per_row, cluster_n))),
                byte_alignment=4,
            )
            mbar_ptr = smem.allocate_array(cutlass.Int64, num_elems=1)

        # ===== Initialize cluster =====
        if cutlass.const_expr(cluster_n > 1):
            if tidx == 0:
                cute.arch.mbarrier_init(mbar_ptr, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

        # ===== Coordinate tracking and tiling =====
        idX = cute.make_identity_tensor(mX.shape)

        gX = cute.local_tile(mX, tiler_mn, (bidx, cluster_y))
        gR = cute.local_tile(mR, tiler_mn, (bidx, cluster_y))
        gY = cute.local_tile(mY, tiler_mn, (bidx, cluster_y))
        gP = cute.local_tile(mX, tiler_mn, (bidx - 1, cluster_y))
        cX = cute.local_tile(idX, tiler_mn, (bidx, cluster_y))

        mW_expanded_layout = cute.prepend(mW.layout, cute.make_layout((tiler_mn[0],), stride=(0,)))
        mW_2d = cute.make_tensor(mW.iterator, mW_expanded_layout)
        gW = cute.local_tile(mW_2d, tiler_mn, (0, cluster_y))
        mB0_2d = cute.make_tensor(mB0.iterator, mW_expanded_layout)
        mB1_2d = cute.make_tensor(mB1.iterator, mW_expanded_layout)
        gB0 = cute.local_tile(mB0_2d, tiler_mn, (0, cluster_y))
        gB1 = cute.local_tile(mB1_2d, tiler_mn, (0, cluster_y))

        # ===== Create TiledCopy atoms =====
        copy_atom_sync = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mX.element_type, num_bits_per_copy=copy_bits)
        copy_atom_store = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            mX.element_type,
            num_bits_per_copy=copy_bits,
        )

        if cutlass.const_expr(self.use_async_copy):
            copy_atom_async = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(),
                mX.element_type,
                num_bits_per_copy=copy_bits,
            )
            tiled_copy_load = cute.make_tiled_copy(copy_atom_async, tv_layout, tiler_mn)
        else:
            tiled_copy_load = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)

        tiled_copy_W = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
        tiled_copy_store = cute.make_tiled_copy(copy_atom_store, tv_layout, tiler_mn)

        thr_copy_X = tiled_copy_load.get_slice(tidx)
        thr_copy_W = tiled_copy_W.get_slice(tidx)
        thr_copy_O = tiled_copy_store.get_slice(tidx)

        # Partition input
        tXgX = thr_copy_X.partition_S(gX)
        tXcX = thr_copy_X.partition_S(cX)
        tXrX = cute.make_fragment_like(tXgX)

        # Partition residual (same load tiled copy)
        tRgR = thr_copy_X.partition_S(gR)
        tRrR = cute.make_fragment_like(tRgR)

        if cutlass.const_expr(self.use_async_copy):
            tXsX = thr_copy_X.partition_D(sX)
            tRsR = thr_copy_X.partition_D(sR)

        # Partition weight (sync, separate tiled copy)
        tWgW = thr_copy_W.partition_S(gW)
        tWrW = cute.make_fragment_like(tWgW)
        tXrW = thr_copy_X.retile(tWrW)
        tPgP = thr_copy_X.partition_S(gP)
        tPrP = cute.make_fragment_like(tPgP)
        tBgB0 = thr_copy_W.partition_S(gB0)
        tBgB1 = thr_copy_W.partition_S(gB1)
        tBrB0 = cute.make_fragment_like(tBgB0)
        tBrB1 = cute.make_fragment_like(tBgB1)

        # Partition output destinations
        tXgO = thr_copy_O.partition_D(gY)
        tRgO = thr_copy_O.partition_D(gR)
        tXrO = cute.make_fragment_like(tXgO)

        # ===== Bounds checking =====
        tXpX = predicate_k(tXcX, limit=H)
        tWpW = predicate_k(thr_copy_W.partition_S(cX), limit=H)
        row_coord = tXcX[(0, 0), 0, 0]
        row_in_bounds = row_coord[0] < M

        # ===== Pass 1: Load input + residual, compute h, reduce =====
        if cutlass.const_expr(self.use_async_copy):
            if row_in_bounds:
                cute.copy(copy_atom_async, tXgX, tXsX, pred=tXpX)
                cute.copy(copy_atom_async, tRgR, tRsR, pred=tXpX)
            cute.arch.cp_async_commit_group()

            cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)

            cute.arch.cp_async_wait_group(0)

            cute.autovec_copy(tXsX, tXrX)
            cute.autovec_copy(tRsR, tRrR)
        else:
            tXrX.store(cute.zeros_like(tXrX, dtype=mX.element_type))
            tRrR.store(cute.zeros_like(tRrR, dtype=mR.element_type))
            if row_in_bounds:
                cute.copy(copy_atom_sync, tXgX, tXrX, pred=tXpX)
                cute.copy(copy_atom_sync, tRgR, tRrR, pred=tXpX)

            cute.copy(copy_atom_sync, tWgW, tWrW, pred=tWpW)

        # Read the prior draft token without changing the source activation.
        # H=8192 uses one row per CTA. Block boundaries have zero previous input.
        tPrP.store(cute.zeros_like(tPrP, dtype=mX.element_type))
        if row_in_bounds:
            if cutlass.const_expr(self.block_size & (self.block_size - 1) == 0):
                position = bidx & (self.block_size - 1)
            else:
                position = bidx % self.block_size
            if position != 0:
                cute.copy(copy_atom_sync, tPgP, tPrP, pred=tXpX)
        cute.copy(copy_atom_sync, tBgB0, tBrB0, pred=tWpW)
        cute.copy(copy_atom_sync, tBgB1, tBrB1, pred=tWpW)
        d0 = cute.make_rmem_tensor(tXrX.shape, Float32)
        d1 = cute.make_rmem_tensor(tXrX.shape, Float32)
        d0.store(cute.zeros_like(d0, dtype=Float32))
        d1.store(cute.zeros_like(d1, dtype=Float32))
        if row_in_bounds:
            for i in cutlass.range_constexpr(cute.size(tXrX.shape)):
                coord = tXcX[i]
                d0[i] = mD[(coord[0], 0, coord[1] // 16)].to(Float32)
                d1[i] = mD[(coord[0], 1, coord[1] // 16)].to(Float32)
        a = tBrB0.load().to(Float32) + d0.load()
        b = tBrB1.load().to(Float32) + d1.load()
        convolved = a * tXrX.load().to(Float32) + b * tPrP.load().to(Float32)
        # Match the materialized BF16 result of the stock compiled convolution.
        x_in = convolved.to(mX.element_type).to(Float32)
        r_in = tRrR.load().to(Float32)
        h = x_in + r_in

        # Write h to residual (global)
        tXrO.store(h.to(mR.element_type))
        if row_in_bounds:
            cute.copy(copy_atom_store, tXrO, tRgO, pred=tXpX)

        h_sq = h * h
        sum_sq = row_reduce_sum_multirow(h_sq, threads_per_row, reduction_buffer, mbar_ptr, cluster_n)

        mean_sq = sum_sq / Float32(H)
        rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)

        if cutlass.const_expr(cluster_n > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        else:
            cute.arch.barrier()

        # ===== Pass 2: Normalize and store output =====
        w = tXrW.load().to(Float32)
        y = h * rstd * (w + Float32(weight_bias))

        tXrO.store(y.to(mX.element_type))

        if row_in_bounds:
            cute.copy(copy_atom_store, tXrO, tXgO, pred=tXpX)

        # PDL: Signal dependent kernels (SM90+ only)
        if enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()




@functools.cache
def _compiled(ds0, ds1, ds2, sm_version, block_size):
    dtype = cutlass.BFloat16
    H = 8192
    kernel_obj = ConvFinishRMSNormKernel(dtype, H, 0.0, sm_version=sm_version, block_size=block_size)
    assert block_size > 0 and kernel_obj.rows_per_block == 1
    sym_m = cute.sym_int(64)
    x = cute.runtime.make_fake_compact_tensor(dtype, (sym_m,H), stride_order=(1,0), assumed_align=128)
    r = cute.runtime.make_fake_compact_tensor(dtype, (sym_m,H), stride_order=(1,0), assumed_align=128)
    y = cute.runtime.make_fake_compact_tensor(dtype, (sym_m,H), stride_order=(1,0), assumed_align=128)
    w = cute.runtime.make_fake_compact_tensor(dtype, (H,), assumed_align=16)
    b0 = cute.runtime.make_fake_compact_tensor(dtype, (H,), assumed_align=16)
    b1 = cute.runtime.make_fake_compact_tensor(dtype, (H,), assumed_align=16)
    d = cute.runtime.make_fake_tensor(dtype, (sym_m,2,512), (ds0,ds1,ds2), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(kernel_obj, x, r, w, y, d, b0, b1, Int64(1), Float32(1e-5), False, stream,
                        options="--enable-tvm-ffi")


def finish_norm(x, delta, base, residual, weight, eps, num_warps=8, block_size=8):
    output = torch.empty_like(x)
    if x.numel():
        kernel = _compiled(*delta.stride(), get_sm_version(x.device), block_size)
        kernel(x, residual, weight, output, delta, base[0], base[1], x.shape[0], eps)
    return output, residual
