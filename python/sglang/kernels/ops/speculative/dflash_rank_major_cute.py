# SPDX-License-Identifier: Apache-2.0
"""Normalize the TP8 draft context directly from the rank-major gather."""

from functools import lru_cache

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int64
from flashinfer.norm.kernels.rmsnorm import RMSNormKernel
from flashinfer.norm.utils import predicate_k, row_reduce_sum_multirow


class RankMajorRMSNorm(RMSNormKernel):
    # Adapted from FlashInfer v0.7.2, flashinfer/norm/kernels/rmsnorm.py
    # (Apache-2.0). The TP8 layout changes the input addresses. Use the
    # flat output layout for the reference column coordinates.
    @cute.jit
    def __call__(self, x, weight, out, rows: Int64, eps: Float32, pdl: cutlass.Constexpr[bool], stream):
        layout = cute.make_layout((rows, (1024, 8)), stride=(1024, (1, rows * 1024)))
        rank_major = cute.make_tensor(x.iterator, layout)
        shape, stride = self._make_tv_layout(
            self.threads_per_row, self.rows_per_block, self.vec_size, self.num_vec_blocks
        )
        tv_layout = cute.make_layout(shape, stride=stride)
        tiler = (self.rows_per_block, self.cols_per_tile)
        self.kernel(rank_major, weight, out, rows, eps, pdl, tv_layout, tiler).launch(
            grid=[rows, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=pdl,
        )

    @cute.kernel
    def kernel(
        self, x: cute.Tensor, weight: cute.Tensor, out: cute.Tensor, rows: Int64, eps: Float32,
        pdl: cutlass.Constexpr[bool], tv_layout: cute.Layout, tiler: cute.Shape,
    ):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        if pdl:
            cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()
        staged = smem.allocate_tensor(x.element_type, cute.make_ordered_layout(tiler, order=(1, 0)),
                                      byte_alignment=16)
        warps = self.threads_per_row // 32
        reduction = smem.allocate_tensor(Float32, cute.make_layout((1, warps)), byte_alignment=4)

        coord = cute.local_tile(cute.make_identity_tensor(out.shape), tiler, (block, 0))
        source = cute.local_tile(x, tiler, (block, 0))
        dest = cute.local_tile(out, tiler, (block, 0))
        weight_layout = cute.prepend(weight.layout, cute.make_layout((1,), stride=(0,)))
        weights = cute.local_tile(cute.make_tensor(weight.iterator, weight_layout), tiler, (0, 0))
        async_load = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), x.element_type,
                                         num_bits_per_copy=self.copy_bits)
        sync_copy = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), x.element_type,
                                        num_bits_per_copy=self.copy_bits)
        load = cute.make_tiled_copy(async_load, tv_layout, tiler).get_slice(thread)
        copy = cute.make_tiled_copy(sync_copy, tv_layout, tiler).get_slice(thread)
        source_lanes = load.partition_S(source)
        coords = load.partition_S(coord)
        staged_lanes = load.partition_D(staged)
        weights_lanes = copy.partition_S(weights)
        dest_lanes = copy.partition_D(dest)
        x_reg = cute.make_fragment_like(source_lanes)
        w_reg = cute.make_fragment_like(weights_lanes)
        y_reg = cute.make_fragment_like(dest_lanes)
        x_pred = predicate_k(coords, limit=self.H)
        w_pred = predicate_k(copy.partition_S(coord), limit=self.H)
        in_bounds = coords[(0, 0), 0, 0][0] < rows

        if in_bounds:
            cute.copy(async_load, source_lanes, staged_lanes, pred=x_pred)
        cute.arch.cp_async_commit_group()
        cute.copy(sync_copy, weights_lanes, w_reg, pred=w_pred)
        cute.arch.cp_async_wait_group(0)
        cute.autovec_copy(staged_lanes, x_reg)

        values = x_reg.load().to(Float32)
        sum_sq = row_reduce_sum_multirow(values * values, self.threads_per_row, reduction, None, 1)
        mean_sq = sum_sq / Float32(self.H)
        rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
        cute.arch.barrier()
        cute.autovec_copy(staged_lanes, x_reg)
        values = x_reg.load().to(Float32)
        w = load.retile(w_reg).load().to(Float32)
        normalized = values * rstd * (w + Float32(self.weight_bias))
        y_reg.store(normalized.to(out.element_type))
        if in_bounds:
            cute.copy(sync_copy, y_reg, dest_lanes, pred=x_pred)
        if pdl:
            cute.arch.griddepcontrol_launch_dependents()


@lru_cache(maxsize=2)
def compile_rank_major(pdl):
    kernel = RankMajorRMSNorm(cutlass.BFloat16, 8192, sm_version=90)
    if not (kernel.cluster_n == kernel.rows_per_block == 1 and kernel.use_async_copy):
        raise RuntimeError("Unsupported CuTe RMSNorm tile for this device")
    rows = cute.sym_int(64)
    dtype = cutlass.BFloat16
    x = cute.runtime.make_fake_compact_tensor(dtype, (8, rows, 1024), stride_order=(2, 1, 0),
                                              assumed_align=16)
    y = cute.runtime.make_fake_compact_tensor(dtype, (rows, 8192), stride_order=(1, 0), assumed_align=16)
    w = cute.runtime.make_fake_compact_tensor(dtype, (8192,), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(kernel, x, w, y, Int64(1), Float32(1e-6), pdl, stream, options="--enable-tvm-ffi")
